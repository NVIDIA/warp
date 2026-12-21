# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""APIC capture helper — manages recording state and builds APICLaunchInfo structs."""

from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING, Literal

import numpy as np

import warp._src.types
from warp._src.apic.types import (
    APIC_RELOC_DATA_PTR,
    APIC_RELOC_HANDLE,
    APIC_RELOC_NULL,
    APICLaunchInfo,
    APICLaunchParamRecord,
    APICLaunchPtrLocation,
)

if TYPE_CHECKING:
    from warp._src.context import KernelHooks, ModuleExec, Runtime

_RegionKey = tuple[Literal["warp", "external"], int]


class APICapture:
    """Manages APIC recording state for a single capture session.

    Created by ``capture_begin()``, attached to the ``Graph`` by ``capture_end()``.
    Handles memory region registration, ``APICLaunchInfo`` construction, and
    metadata collection for serialization.
    """

    def __init__(self, device, runtime: Runtime, apic_savable: bool):
        self.device = device
        self.runtime = runtime
        self.apic_savable = apic_savable  # Whether capture_save() is allowed

        # C++ APICState*
        self.apic_state: ctypes.c_void_p = runtime.core.wp_apic_create_state()
        if device.is_cuda:
            runtime.core.wp_apic_set_cuda_context(self.apic_state, device.context)

        # Handle of the CUDA stream the capture runs on, set by begin_recording().
        # None for a CPU capture.
        self.capture_cuda_stream = None

        # Set once after CUDA capture begins. Conditional callbacks temporarily
        # replace Graph.capture_id while recording their own body graphs.
        self._cuda_capture_id: int | None = None

        # Region tracking: region key -> (region_id, base_ptr, capacity, base_array).
        # The base array is retained so Python cannot recycle its id() (which would
        # otherwise alias unrelated allocations to the same region_id) and so that
        # capture_save still has a valid base_ptr to read from.
        self._regions: dict[_RegionKey, tuple[int, int, int, object]] = {}

        # Typed handle runs within each region: (byte offset, stride, count).
        # Keep view bounds independently of the backing allocation's dtype.
        # Partial overlaps are safe: loading reads IDs from the original snapshot.
        self._handle_locations: dict[int, set[tuple[int, int, int]]] = {}

        # Region ids whose backing was allocated by this capture's CUDA allocation
        # nodes. Their memory is gone once the capture ends, so capture_save
        # serializes their size only -- the content is regenerated when the
        # recorded ops replay -- and must not attempt a device-to-host copy
        # (which would fail and poison the CUDA context for the rebuild).
        # Conditional callback allocations use persistent backing instead and must
        # be snapshotted with their current contents.
        self._transient_regions: set[int] = set()

        # Metadata collected during capture. build_launch_info() adds modules and
        # kernels on a kernel's first launch, and meshes on every launch.
        # capture_save() consumes it to register modules, kernels, and meshes
        # with the C++ state before writing the .wrp file.
        self.collected_modules: dict[str, dict] = {}  # module_hash -> info
        self.collected_kernels: dict[tuple[str, str], dict] = {}  # (module_hash, kernel_key) -> info
        self.collected_mesh_ids: set[int] = set()  # mesh IDs seen during capture
        # Memos of work that depends only on a kernel or on a parameter type, so
        # that only a kernel's first launch in the capture does it.
        # Hooks of the kernels launched so far -> their (kernel_key, module_hash)
        # bytes. An executable holds one hooks object per kernel symbol, which is the key.
        self._launch_keys: dict[KernelHooks, tuple[bytes, bytes]] = {}
        # ctypes type of a packed parameter -> its (size, alignment).
        self._ctype_layouts: dict[type, tuple[int, int]] = {}
        # Parameter types whose values hold no pointers.
        self._pointer_free_types: set[type] = set()

    def begin_recording(self, stream=None):
        """Make this capture the thread's active APIC recording.

        Args:
            stream: The CUDA stream the capture runs on, or ``None`` for a CPU capture.
        """
        self.capture_cuda_stream = stream.cuda_stream if stream is not None else None
        self.runtime.core.wp_apic_begin_recording(
            self.apic_state, 1 if self.device.is_cpu else 0, self.capture_cuda_stream
        )

    def end_recording(self):
        self.runtime.core.wp_apic_end_recording(self.apic_state)

    def destroy(self):
        if self.apic_state:
            self.runtime.core.wp_apic_destroy_state(self.apic_state)
            self.apic_state = None

    @property
    def operation_count(self) -> int:
        if self.apic_state:
            return self.runtime.core.wp_apic_get_operation_count(self.apic_state)
        return 0

    # ---- Memory region tracking ----

    def _find_base(self, arr) -> tuple:
        """Follow the chain of Warp arrays that ``_ref`` links to find the base allocation.

        ``_ref`` can also hold the object whose memory an array wraps, such as a NumPy array.
        That object ends the chain, even when it has a ``ptr`` attribute, as a record array
        with a ``ptr`` field does.

        Returns:
            (base_array, base_ptr, base_capacity, byte_offset) where base_array
            is the root array, and byte_offset is the offset of arr.ptr within
            the backing allocation.
        """
        base = arr
        while isinstance(getattr(base, "_ref", None), warp._src.types.array):
            base = base._ref

        base_ptr = base._storage_base_ptr if base._storage_base_ptr is not None else base.ptr
        base_capacity = base._storage_nbytes if base._storage_nbytes is not None else base.capacity

        # Empty arrays (shape=(0,)) have arr.ptr == None; treat as zero offset.
        if arr.ptr is None or base_ptr is None:
            return base, base_ptr, base_capacity, 0
        byte_offset = arr.ptr - base_ptr
        return base, base_ptr, base_capacity, byte_offset

    @staticmethod
    def _region_key(base, base_ptr: int) -> _RegionKey:
        if base._storage_base_ptr is not None:
            return "external", base_ptr
        return "warp", id(base)

    def _find_handle_offsets(self, dtype, base_offset: int = 0) -> list[int]:
        """Recursively find byte offsets of ``wp.handle`` fields in a type.

        Returns a list of byte offsets where handle pointers are located,
        which APIC uses to remap object handles (Mesh, Volume, BVH) after
        loading a serialized graph.
        """
        import warp._src.codegen  # noqa: PLC0415

        # Relocation is opt-in: uint64 payloads may be ordinary integers.
        offsets = []
        if dtype is warp._src.types.handle:
            offsets.append(base_offset)
        elif isinstance(dtype, warp._src.codegen.Struct):
            for field_name, var in dtype.vars.items():
                field_offset = getattr(dtype.ctype, field_name).offset
                offsets.extend(self._find_handle_offsets(var.type, base_offset + field_offset))
        return offsets

    def track_array(self, arr: warp.array | None) -> tuple[int, int]:
        """Register an array's base allocation as a memory region.

        ``None`` and zero-``ptr`` arrays are accepted and return ``(-1, 0)``
        without registering anything, so callers do not need to guard the call.
        Arrays on a device other than the capture's device are likewise ignored,
        so a capture cannot register (and later serialize) regions belonging to
        another device's allocations.

        Returns:
            (region_id, byte_offset) for this array within its base region.
        """
        if arr is None or not arr.ptr:
            return -1, 0

        if self.device is not None and arr.device != self.device:
            return -1, 0

        base, base_ptr, base_capacity, byte_offset = self._find_base(arr)
        region_key = self._region_key(base, base_ptr)

        if region_key in self._regions:
            region_id, _, registered_capacity, _ = self._regions[region_key]
            if base._storage_base_ptr is not None and registered_capacity != base_capacity:
                raise RuntimeError(
                    f"APIC external allocation at 0x{base_ptr:x} has conflicting capacities "
                    f"({registered_capacity} and {base_capacity})"
                )
            self._track_handle_locations(arr, region_id, byte_offset, base_capacity)
            return region_id, byte_offset

        # Register new region in C++
        region_id = self.runtime.core.wp_apic_register_memory_region_by_ptr(
            self.apic_state,
            ctypes.c_uint64(base_ptr),
            ctypes.c_uint64(base_capacity),
            ctypes.c_uint32(warp._src.types.type_size_in_bytes(base.dtype)),
        )
        if region_id == 0:
            raise RuntimeError(
                f"APIC region registration failed "
                f"(apic_state={self.apic_state}, region_key={region_key}, "
                f"ptr=0x{base_ptr:x}, capacity={base_capacity})"
            )
        self._regions[region_key] = (region_id, base_ptr, base_capacity, base)

        # Mark the region transient only if its base was allocated by *this* APIC
        # capture's CUDA allocation nodes (matching apic_state). Such memory is
        # graph-scoped: capture_save serializes it size-only and the rebuild
        # regenerates it from this capture's recorded ops. The origin is recorded
        # at allocation time in array._init_new; comparing capture identity -- not
        # a bare is_capturing flag -- avoids marking
        # an allocation from a different/non-APIC capture, or one merely first tracked
        # here, whose backing is persistent or not regenerated by this byte stream.
        origin = getattr(base, "_apic_capture_origin", None)
        if origin is not None and origin == self.apic_state:
            self._transient_regions.add(region_id)

        self._track_handle_locations(arr, region_id, byte_offset, base_capacity)

        return region_id, byte_offset

    def _track_handle_locations(self, arr, region_id: int, byte_offset: int, capacity: int) -> None:
        """Register only handle fields addressed by this typed array view."""
        # Live CPU graphs replay the original handles. Relocation metadata and
        # its backing-allocation bounds checks are only needed for serialization.
        if not self.apic_savable:
            return

        fields = self._find_handle_offsets(arr.dtype)
        if not fields or not arr.size:
            return

        if arr.is_contiguous:
            rows = ((),)
            count = arr.size
            stride = warp._src.types.type_size_in_bytes(arr.dtype)
        else:
            rows = np.ndindex(arr.shape[:-1])
            count = arr.shape[-1]
            stride = arr.strides[-1]
        if stride == 0:
            count = 1

        handle_size = ctypes.sizeof(ctypes.c_uint64)
        locations = self._handle_locations.setdefault(region_id, set())
        for row in rows:
            row_offset = byte_offset + sum(i * s for i, s in zip(row, arr.strides, strict=False))
            for field in fields:
                offset = row_offset + field
                last = offset + (count - 1) * stride
                if min(offset, last) < 0 or max(offset, last) + handle_size > capacity:
                    raise RuntimeError("APIC handle view extends outside its backing allocation")
                run = (min(offset, last), abs(stride) or 1, count)
                if run not in locations:
                    locations.add(run)
                    self.runtime.core.wp_apic_register_ptr_location(self.apic_state, region_id, *run)

    def get_region_id(self, arr) -> int:
        """Get the region_id for an array (must have been tracked already)."""
        region_id, _ = self.track_array(arr)
        return region_id

    def collect_region_mesh_ids(self, region_id: int, data_ptr: int, capacity: int) -> set[int]:
        """Find live meshes in the typed handle slots of a region snapshot.

        Outputs can contain arbitrary bytes before their first write. A nonzero
        handle is therefore only a candidate, never an address safe to dereference.

        Args:
            region_id: The region whose handle views were tracked.
            data_ptr: Host address of the region's snapshot.
            capacity: Size of the snapshot in bytes.
        """
        locations = self._handle_locations.get(region_id)
        if not locations:
            return set()

        data = (ctypes.c_uint8 * capacity).from_address(data_ptr)
        candidates = set()
        for offset, stride, count in locations:
            handles = np.ndarray((count,), dtype=np.uint64, buffer=data, offset=offset, strides=(stride,))
            candidates.update(np.unique(handles[handles != 0]).tolist())
        # Other resource kinds need their own serializers; only meshes are supported here.
        return {mesh_id for mesh_id in candidates if self.runtime.core.wp_apic_is_mesh(mesh_id)}

    # ---- APICLaunchInfo construction ----

    def _walk_value_pointers(self, arg_type, original_value, packed_value, base_offset: int, out: list) -> None:
        """Append one relocation per pointer field inside a value blob.

        Each is a tuple in APICLaunchPtrLocation field order:
        ``(value_byte_offset, region_id, region_offset, kind)``.

        The blob's bytes come from the live ``packed_value`` (the same struct
        the kernel would receive in a non-captured launch). The walker
        recurses through the Warp type tree to discover pointer-typed fields
        and emits relocations that the replay path uses to patch each 8-byte
        slot with a live process-local pointer (or remapped handle id).
        """
        if arg_type in self._pointer_free_types:
            return

        import warp._src.codegen  # noqa: PLC0415

        array_cls = warp._src.types.array
        indexedarray_cls = warp._src.types.indexedarray
        array_t = warp._src.types.array_t
        indexedarray_t = warp._src.types.indexedarray_t

        if warp._src.types.matches_array_class(arg_type, array_cls):
            if isinstance(original_value, array_t):
                raise NotImplementedError(
                    "APIC capture cannot record raw array ctype launch parameters; "
                    "use set_param_at_index() with a Warp array object or None instead."
                )
            original_ptr = original_value.ptr if original_value is not None else None
            grad = getattr(original_value, "grad", None) if original_value is not None else None
            grad_ptr = grad.ptr if grad is not None else None
            if packed_value is not None and (
                (packed_value.data or 0) != (original_ptr or 0) or (packed_value.grad or 0) != (grad_ptr or 0)
            ):
                raise RuntimeError(
                    "APIC capture requires array descriptors to reference the array's own storage and gradient"
                )
            data_offset = base_offset + array_t.data.offset
            grad_offset = base_offset + array_t.grad.offset
            if original_ptr:
                region_id, byte_offset = self.track_array(original_value)
                out.append((data_offset, region_id, byte_offset, APIC_RELOC_DATA_PTR))
            else:
                out.append((data_offset, -1, 0, APIC_RELOC_NULL))
            if grad_ptr:
                grad_region_id, grad_byte_offset = self.track_array(grad)
                out.append((grad_offset, grad_region_id, grad_byte_offset, APIC_RELOC_DATA_PTR))
            else:
                out.append((grad_offset, -1, 0, APIC_RELOC_NULL))

        elif warp._src.types.matches_array_class(arg_type, indexedarray_cls):
            if isinstance(original_value, indexedarray_t):
                raise NotImplementedError(
                    "APIC capture cannot record raw indexedarray ctype launch parameters; "
                    "use set_param_at_index() with a Warp indexedarray object or None instead."
                )
            # indexedarray_t lays out a nested array_t at offset 0, then
            # ARRAY_MAX_DIMS indices pointers. Recurse into the nested array_t
            # for data + grad, then emit one DATA_PTR / NULL reloc per indices
            # slot.
            inner_array_type = arg_type if isinstance(arg_type, array_cls) else array_cls(dtype=arg_type.dtype)
            inner_value = original_value.data if original_value is not None else None
            inner_packed = packed_value.data if packed_value is not None else None
            self._walk_value_pointers(
                inner_array_type, inner_value, inner_packed, base_offset + indexedarray_t.data.offset, out
            )
            indices_base = base_offset + indexedarray_t.indices.offset
            ptr_size = ctypes.sizeof(ctypes.c_void_p)
            for d in range(warp._src.types.ARRAY_MAX_DIMS):
                slot_offset = indices_base + d * ptr_size
                idx_arr = None
                if original_value is not None and d < len(original_value.indices):
                    idx_arr = original_value.indices[d]
                if idx_arr is not None and idx_arr.ptr:
                    idx_rid, idx_off = self.track_array(idx_arr)
                    out.append((slot_offset, idx_rid, idx_off, APIC_RELOC_DATA_PTR))
                else:
                    out.append((slot_offset, -1, 0, APIC_RELOC_NULL))

        elif arg_type is warp._src.types.handle:
            handle_value = int(original_value) if original_value else 0
            out.append((base_offset, -1, handle_value, APIC_RELOC_HANDLE))
            if original_value:
                # TODO(apic): APIC_RELOC_HANDLE is generic but the save path only
                # registers meshes. Volume, BVH, and HashGrid references flow
                # through this branch as wp.handle values with 64-bit storage,
                # and capture_save rejects them during mesh registration.
                # Add kind-aware serialization so non-mesh handles round-trip too.
                self.collected_mesh_ids.add(handle_value)

        elif isinstance(arg_type, warp._src.codegen.Struct):
            # Recurse into each declared field at its ctypes offset. The
            # codegen contract is that nested array_t / indexedarray_t /
            # @wp.struct fields are embedded by value (not by pointer), so
            # offsets via ``getattr(ctype, name).offset`` match the on-device
            # struct layout.
            for field_name, var in arg_type.vars.items():
                field_offset = base_offset + getattr(arg_type.ctype, field_name).offset
                sub_value = getattr(original_value, field_name, None) if original_value is not None else None
                sub_packed = getattr(packed_value, field_name) if packed_value is not None else None
                self._walk_value_pointers(var.type, sub_value, sub_packed, field_offset, out)

        else:
            # Unsupported array kinds — refuse rather than silently producing
            # a wrong byte stream (the walker would otherwise emit zero
            # relocations and leave stale pointers inside the value blob).
            try:
                fixedarray_cls = warp._src.types.fixedarray
            except AttributeError:
                fixedarray_cls = None
            if fixedarray_cls is not None and warp._src.types.matches_array_class(arg_type, fixedarray_cls):
                raise NotImplementedError("APIC capture does not yet support wp.fixedarray launch params")
            try:
                from warp._src.fabric import fabricarray, indexedfabricarray  # noqa: PLC0415
            except ImportError:
                fabricarray = None
                indexedfabricarray = None
            if fabricarray is not None and warp._src.types.matches_array_class(arg_type, fabricarray):
                raise NotImplementedError("APIC capture does not yet support wp.fabricarray launch params")
            if indexedfabricarray is not None and warp._src.types.matches_array_class(arg_type, indexedfabricarray):
                raise NotImplementedError("APIC capture does not yet support wp.indexedfabricarray launch params")
            # Plain scalars / vec / mat / ctypes Arrays: no relocations.
            if isinstance(arg_type, type):
                self._pointer_free_types.add(arg_type)

    @staticmethod
    def _adjoint_blob_type(arg_type):
        """Return the type whose layout matches the *adjoint* value blob.

        For most argument kinds the adjoint pack uses the same ctype as the
        forward pack (scalar, vec/mat, plain ``wp.array``, ``wp.handle``,
        ``@wp.struct``). The one exception is ``wp.indexedarray``: its
        adjoint is the underlying gradient buffer, packed as a plain
        ``array_t`` rather than an ``indexedarray_t``. Walking that blob
        with the forward (indexedarray) type would try to read ``.data`` /
        ``.indices`` slots that don't exist.
        """
        indexedarray_cls = warp._src.types.indexedarray
        array_cls = warp._src.types.array
        if warp._src.types.matches_array_class(arg_type, indexedarray_cls):
            return array_cls(dtype=arg_type.dtype)
        return arg_type

    def _pack_param_record(
        self, rec, arg, original_value, packed_value, value_data_buf, relocs_buf, adjoint: bool = False
    ) -> None:
        """Populate a single APICLaunchParamRecord and append its relocations.

        Every kernel argument is serialized as a value blob — the exact bytes
        the live launch would pass — copied verbatim from ``packed_value``.
        Pointer fields inside the blob (array data / grad, indexedarray
        indices, wp.handle ids, fields inside ``@wp.struct``) are emitted
        as relocation entries that the replay path patches at run time.

        ``adjoint=True`` selects the adjoint-side layout for the walker
        (see ``_adjoint_blob_type``); the forward ``arg.type`` doesn't
        always match the bytes Warp packs for the corresponding adj_arg.
        """
        ctype = type(packed_value)
        layout = self._ctype_layouts.get(ctype)
        if layout is None:
            layout = self._ctype_layouts[ctype] = (ctypes.sizeof(ctype), max(ctypes.alignment(ctype), 1))
        value_size, align = layout
        pad = (-len(value_data_buf)) % align
        if pad:
            value_data_buf.extend(b"\x00" * pad)

        rec.value_offset = len(value_data_buf)
        rec.value_size = value_size
        rec.value_align = align

        if value_size > 0:
            try:
                value_bytes = bytes(packed_value)
            except BufferError:
                # bfloat16 composites refuse to export a buffer on Python 3.12 and later.
                value_bytes = ctypes.string_at(ctypes.addressof(packed_value), value_size)
            value_data_buf.extend(value_bytes)

        walk_type = self._adjoint_blob_type(arg.type) if adjoint else arg.type
        start = len(relocs_buf)
        self._walk_value_pointers(walk_type, original_value, packed_value, 0, relocs_buf)
        rec.num_relocs = len(relocs_buf) - start

    def build_launch_info(
        self,
        kernel,
        module_exec: ModuleExec,
        hooks: KernelHooks,
        params: list,
        fwd_args: list,
        adjoint: bool,
        adj_args: list | None = None,
    ) -> APICLaunchInfo:
        """Build an APICLaunchInfo ctypes struct for a kernel launch.

        On a CPU capture, also registers the kernel's entry points for replay, once per kernel.

        Args:
            kernel: The warp kernel object.
            module_exec: The ModuleExec for this kernel.
            hooks: The kernel's KernelHooks (forward/backward function pointers), as
                ``module_exec.get_kernel_hooks(kernel)`` returns them. They also identify
                the kernel for the per-capture memos, so they must not be shared with
                another kernel.
            params: The packed parameter list (params[0] is launch_bounds, then
                forward args, then adjoint args when adjoint=True).
            fwd_args: The original forward arguments (warp.array objects, scalars) before packing.
            adjoint: Whether this is a backward pass.
            adj_args: The original adjoint arguments (only used when adjoint=True).

        Returns:
            An APICLaunchInfo ctypes struct ready to pass to C++.
        """
        launch_keys = self._launch_keys.get(hooks)
        if launch_keys is None:
            # First launch of this kernel in the capture: collect module/kernel
            # metadata for later serialization.
            self._collect_metadata(kernel, module_exec)
            key_str = module_exec.get_kernel_mangled_name(kernel)
            hash_str = self._hash_to_str(module_exec.module_hash)
            launch_keys = self._launch_keys[hooks] = (key_str.encode("utf-8"), hash_str.encode("utf-8"))
            if self.device.is_cpu:
                # CPU replay calls each recorded kernel through these entry points,
                # looked up by the launch record's (module_hash, kernel_key). The
                # graph retains the executable, so they stay valid for its lifetime.
                self.runtime.core.wp_apic_register_cpu_kernel(
                    self.apic_state,
                    launch_keys[0],
                    launch_keys[1],
                    ctypes.cast(hooks.forward, ctypes.c_void_p) if hooks.forward else None,
                    ctypes.cast(hooks.backward, ctypes.c_void_p) if hooks.backward else None,
                )

        kernel_args = kernel.adj.args
        num_params = len(kernel_args)
        # APICLaunchRecord.num_params is uint16_t on the wire; refuse anything that
        # would truncate at serialization rather than producing a misaligned record.
        if num_params > 0xFFFF:
            raise ValueError(
                f"APIC capture cannot serialize kernel '{kernel.key}': "
                f"{num_params} parameters exceeds the {0xFFFF}-parameter limit."
            )
        if adjoint:
            actual_adj = 0 if adj_args is None else len(adj_args)
            if actual_adj != num_params:
                raise ValueError(
                    f"APIC capture of backward kernel '{kernel.key}' expects {num_params} adj_args, got {actual_adj}."
                )
        param_array = (APICLaunchParamRecord * num_params)() if num_params > 0 else None

        # Per-launch value-data section + flat reloc table. The same buffers
        # are shared between forward and adjoint param records; each record's
        # ``value_offset`` and ``num_relocs`` slice them.
        value_data_buf = bytearray()
        relocs_buf: list = []

        for i, arg in enumerate(kernel_args):
            rec = param_array[i] if param_array else None
            if rec is None:
                break
            rec.param_index = i + 1  # 1-based (0 is launch_bounds)
            original_value = fwd_args[i]  # Original warp.array or scalar
            packed_value = params[1 + i]  # Packed ctypes value
            self._pack_param_record(rec, arg, original_value, packed_value, value_data_buf, relocs_buf)

        # For backward kernels, also pack the adjoint param records. The
        # validate-at-entry block above guarantees adj_args has exactly
        # num_params entries when we get here.
        adj_param_array = None
        if adjoint and num_params > 0:
            adj_param_array = (APICLaunchParamRecord * num_params)()
            adj_offset = 1 + num_params  # adj args follow fwd in `params`
            for i, arg in enumerate(kernel_args):
                rec = adj_param_array[i]
                rec.param_index = num_params + i + 1
                original_value = adj_args[i]
                packed_value = params[adj_offset + i]
                self._pack_param_record(
                    rec, arg, original_value, packed_value, value_data_buf, relocs_buf, adjoint=True
                )

        # Materialise the value_data buffer for the C++ side.
        if value_data_buf:
            value_buf = (ctypes.c_uint8 * len(value_data_buf)).from_buffer(value_data_buf)
        else:
            value_buf = None

        # Materialise the reloc table for the C++ side, as a contiguous array of
        # packed APICLaunchPtrLocation structs.
        reloc_array = (APICLaunchPtrLocation * len(relocs_buf))(*relocs_buf) if relocs_buf else None

        # Keep references so the buffers outlive the launch info struct
        # (which holds raw pointers into them).
        self._last_value_data = value_buf
        self._last_param_array = param_array
        self._last_adj_param_array = adj_param_array
        self._last_relocs = reloc_array

        # Build APICLaunchInfo
        info = APICLaunchInfo()
        info.kernel_key, info.module_hash = launch_keys
        info.is_forward = 0 if adjoint else 1
        info.params = param_array
        info.num_params = num_params
        info.kernel_dim = kernel.adj.kernel_dim
        info.value_data_size = len(value_data_buf)
        # Pointer fields left unset stay null.
        if value_buf is not None:
            info.value_data = value_buf
        if adj_param_array is not None:
            info.adj_params = adj_param_array
        info.num_relocs = len(relocs_buf)
        if reloc_array is not None:
            info.relocs = reloc_array

        return info

    @staticmethod
    def _hash_to_str(h) -> str:
        """Convert a module hash to a hex string (safe for filenames and C strings)."""
        if isinstance(h, bytes):
            return h.hex()
        return str(h)

    def _collect_metadata(self, kernel, module_exec: ModuleExec):
        """Collect module and kernel metadata for later serialization."""
        import os  # noqa: PLC0415

        module_hash = self._hash_to_str(module_exec.module_hash)
        if module_hash not in self.collected_modules:
            # ModuleExec retains the exact artifact selected by Module.load().
            # Recomputing paths or recipes here from mutable module/global
            # configuration can pair the capture with a different variant.
            binary_path = module_exec.binary_path
            output_name = os.path.basename(binary_path) if binary_path else ""

            self.collected_modules[module_hash] = {
                "module_hash": module_hash,
                "module_name": kernel.module.name,
                "module_exec": module_exec,
                "binary_path": binary_path,
                "binary_filename": output_name,
                "cuda_compile_artifact": module_exec.cuda_compile_artifact,
            }

        # Key kernels by this executable's symbol: overloads of a generic kernel share
        # kernel.key and can share a module, and another block-size variant may have
        # changed the kernel's current hash (so not kernel.get_mangled_name()).
        kernel_key = name = module_exec.get_kernel_mangled_name(kernel)
        kernel_id = (module_hash, kernel_key)
        if kernel_id not in self.collected_kernels:
            options = kernel.module.options | kernel.options

            if self.device.is_cuda:
                forward_name = name + "_cuda_kernel_forward"
                backward_name = (name + "_cuda_kernel_backward") if options.get("enable_backward", True) else ""
            else:
                forward_name = name + "_cpu_forward"
                backward_name = (name + "_cpu_backward") if options.get("enable_backward", True) else ""

            hooks = module_exec.get_kernel_hooks(kernel)
            self.collected_kernels[kernel_id] = {
                "kernel_key": kernel_key,
                "module_hash": module_hash,
                "forward_name": forward_name,
                "backward_name": backward_name,
                "forward_smem_bytes": hooks.forward_smem_bytes,
                "backward_smem_bytes": hooks.backward_smem_bytes,
                "block_dim": module_exec.block_dim,
            }
