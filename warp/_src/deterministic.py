# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic execution mode helpers for Warp codegen and launch.

This module implements the scatter-sort-reduce, exact superaccumulator, and
two-pass strategies for making atomic operations produce bit-exact reproducible
results.

Two forms of atomic usage are supported:

Scatter/reduce and exact-accumulation atomics (return value unused):
    ``wp.atomic_add(arr, idx, value)`` or ``arr[idx] += value``
    Strategy: in ``RUN_TO_RUN`` and ``GPU_TO_GPU`` modes, scatter records to a
    temporary buffer during kernel execution, then sort by
    ``(dest_index, thread_id)`` and reduce in fixed order. In ``EXACT_ACCUM``
    mode, supported floating-point additions accumulate directly into a
    scale-free multi-limb ``int64`` superaccumulator that is finalized to a
    single-rounded IEEE 754 result after the kernel; other operations fall back
    to ``GPU_TO_GPU`` scatter-sort-reduce.

Consumed-return counter atomics (return value used):
    ``slot = wp.atomic_add(counter, index, value)``
    Strategy: two-pass execution. Phase 0 records each reservation with all
    side effects suppressed. A deterministic sort/scan computes per-target
    offsets. Phase 1 re-executes with deterministic slot assignments.

See ``warp.config.deterministic`` for the user-facing configuration modes.
"""

from __future__ import annotations

import ast
import ctypes
import itertools
import math
import re
import threading
import weakref
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from warp._src.types import (
    array_t,
    float_types,
    indexedarray,
    int32,
    is_array,
    type_is_int,
    type_repr,
    type_size_in_bytes,
)
from warp.config import DeterministicMode

if TYPE_CHECKING:
    from warp._src.codegen import Var
    from warp._src.context import Device, KernelHooks, Stream
    from warp._src.types import launch_bounds_t


class WarpDeterminismError(RuntimeError):
    """Error raised when Warp cannot safely provide the requested determinism."""


def _internal_error(context: str, cause: str) -> WarpDeterminismError:
    """Return an error for a broken invariant in Warp's deterministic implementation."""
    return WarpDeterminismError(
        f"Internal Warp error while {context}. Cause: {cause}. Fix: please report this as a Warp bug and include "
        "the kernel source and complete exception."
    )


def _direct_access_error(target_label: str, operation: str) -> WarpDeterminismError:
    """Return the error for an array that is both a deferred atomic target and accessed directly."""
    return WarpDeterminismError(
        f"Deterministic mode cannot compile this kernel. Cause: array {target_label!r} receives deterministic atomic "
        f"updates and is also {operation}. Warp would change the operation order. Fix: use separate input and output "
        "arrays, or split the direct access and atomic update into separate kernel launches."
    )


def _counter_side_effect_conflict_error(target_label: str) -> WarpDeterminismError:
    """Return the error for an array used both as a slot counter and by an untransformed atomic."""
    return WarpDeterminismError(
        f"Deterministic mode cannot compile this kernel. Cause: array {target_label!r} is used both to assign slots "
        "from the return value of atomic_add() and by another atomic operation. Fix: use separate arrays or split the "
        "operations into separate kernel launches."
    )


# Dedicated non-capturing allocation streams, one per device. Used to keep
# deterministic buffer allocations out of captured CUDA graphs so that
# deterministic kernels can run inside conditional body graphs
# (wp.capture_while / wp.capture_if), where allocation nodes are illegal.
_det_alloc_streams = {}


def _det_capture_alloc_stream(device):
    """Return (creating on first use) the dedicated allocation stream for ``device``."""
    import warp  # noqa: PLC0415

    stream = _det_alloc_streams.get(device.alias)
    if stream is None:
        stream = warp.Stream(device)
        _det_alloc_streams[device.alias] = stream
    return stream


@contextmanager
def det_buffer_allocation_scope(device, stream_is_capturing):
    """Allocation scope for temporary deterministic buffers.

    Outside graph capture this is a no-op. During capture, allocations made
    inside the scope are redirected to a dedicated non-capturing stream so no
    memory-allocation nodes are recorded into the graph. CUDA forbids
    allocation nodes inside conditional body graphs (``wp.capture_while`` /
    ``wp.capture_if``), so this is required for deterministic kernels launched
    there.

    The thread's stream capture mode is temporarily switched to relaxed
    (``cudaThreadExchangeStreamCaptureMode``) because thread-local captures
    forbid this thread from touching non-capturing streams. The allocation
    stream is synchronized on scope exit so the memory is valid before any
    captured work uses it; relaxed mode also permits that synchronization.

    Note that buffer *initialization* performed inside this scope runs on the
    allocation stream exactly once (it is not captured). Buffers whose
    contents must be reset on every graph replay need explicit captured
    ``zero_()`` / ``fill_()`` calls on the capturing stream after the scope.
    """
    import warp  # noqa: PLC0415
    from warp._src import context as warp_context  # noqa: PLC0415
    from warp._src.context import CaptureMode  # noqa: PLC0415

    if not stream_is_capturing or not device.is_cuda:
        yield
        return

    runtime = warp_context.runtime
    alloc_stream = _det_capture_alloc_stream(device)
    previous_mode = runtime.core.wp_cuda_thread_exchange_capture_mode(int(CaptureMode.RELAXED))
    if previous_mode < 0:
        raise WarpDeterminismError(
            "Internal Warp error while preparing deterministic CUDA graph capture. Cause: CUDA rejected the "
            f"temporary capture-mode change: {runtime.get_error_string()}. Fix: retry outside graph capture; if "
            "the error remains, report it as a Warp bug.",
        )
    try:
        with warp.ScopedStream(alloc_stream, sync_enter=False):
            yield
        # Ensure allocations/initialization on the allocation stream complete
        # before captured work can use the memory. Call the native sync
        # directly: warp.synchronize_stream() refuses to run while any capture
        # is active, but synchronizing a non-capturing stream is legal under
        # the relaxed thread capture mode we hold here.
        if not runtime.core.wp_cuda_stream_synchronize(alloc_stream.cuda_stream):
            raise RuntimeError(
                f"Failed to synchronize stream on device {alloc_stream.device}: {runtime.get_error_string()}"
            )
    finally:
        if runtime.core.wp_cuda_thread_exchange_capture_mode(previous_mode) < 0:
            raise WarpDeterminismError(
                "Internal Warp error after deterministic CUDA graph capture. Cause: CUDA rejected restoring the "
                f"thread capture mode: {runtime.get_error_string()}. Fix: stop using the current capture and retry; "
                "if the error remains, report it as a Warp bug.",
            )


def _det_dest_size_elements(arr) -> int:
    """Upper bound on element offsets reachable from ``arr.ptr`` for any stride layout.

    ``arr.capacity`` underestimates the span for transposed/non-row-major views.
    Compute the byte offset of the last reachable element from the view pointer
    instead.  Fully broadcast zero-stride views still address one physical
    element.
    """
    if arr.ndim == 0 or arr.size == 0:
        return 0

    element_size = type_size_in_bytes(arr.dtype)
    max_offset_bytes = 0
    for k in range(arr.ndim):
        stride = arr.strides[k]
        if stride > 0:
            max_offset_bytes += (arr.shape[k] - 1) * stride

    if max_offset_bytes == 0:
        return 1
    return int(max_offset_bytes // element_size) + 1


def _det_dest_size_scalars(arr, scalar_dtype, components: int, target_label: str = "") -> int:
    """Upper bound on scalar-slot offsets reachable from ``arr.ptr`` for any stride layout.

    Each element starts at ``byte_offset // sizeof(scalar)`` and spans
    ``components`` contiguous scalars, so padded composite views (for example,
    a ``wp.vec3`` array with a 16-byte stride) address their exact scalar slots
    while leaving padding slots untouched.
    """
    if arr.ndim == 0 or arr.size == 0:
        return 0

    scalar_size = type_size_in_bytes(scalar_dtype)
    max_offset_bytes = 0
    for k in range(arr.ndim):
        stride = arr.strides[k]
        if stride % scalar_size != 0:
            raise WarpDeterminismError(
                f"Deterministic mode cannot use EXACT_ACCUM for array {target_label!r}. "
                f"Cause: dimension {k} has byte stride {stride}, which is not a multiple of the "
                f"scalar size ({scalar_size} bytes). Fix: pass a scalar-aligned view or use another "
                "deterministic mode.",
            )
        if stride > 0:
            max_offset_bytes += (arr.shape[k] - 1) * stride

    return int(max_offset_bytes // scalar_size) + components


def _det_array_byte_bounds(arr) -> tuple[int, int] | None:
    """Return a conservative storage interval for a possibly strided array."""
    if arr is None or not getattr(arr, "ptr", None) or not getattr(arr, "size", 0):
        return None
    offsets = [(size - 1) * stride for size, stride in zip(arr.shape, arr.strides, strict=True)]
    return (
        arr.ptr + sum(min(offset, 0) for offset in offsets),
        arr.ptr + sum(max(offset, 0) for offset in offsets) + type_size_in_bytes(arr.dtype),
    )


# Reduction operation constants (must match C++ ReduceOp enum in deterministic.cu).
REDUCE_OP_ADD = 0
REDUCE_OP_MIN = 1
REDUCE_OP_MAX = 2

# Status written when the execution pass changes a consumed-return counter
# reservation recorded by the counting pass. Keep this synchronized with the
# native replay-divergence error codes in deterministic.h and deterministic.cu.
DETERMINISTIC_ERROR_COUNTER_REPLAY_DIVERGENCE = 2


def unsupported_consumed_counter_backward_error(kernel_key: str | None = None) -> WarpDeterminismError:
    """Return the error for generated backward replay of a consumed-return counter."""
    kernel = "this kernel" if kernel_key is None else f"kernel {kernel_key!r}"
    return WarpDeterminismError(
        f"Deterministic mode cannot differentiate {kernel} automatically. Cause: the forward kernel uses the value "
        "returned by atomic_add() as a slot, but the counter has changed by the time the backward kernel runs. Fix: "
        "save the forward slot mapping and return it from @wp.func_replay, set enable_backward=False when the kernel "
        "is not differentiable, or disable deterministic mode for this kernel."
    )


DETERMINISTIC_NOT_GUARANTEED = DeterministicMode.NOT_GUARANTEED
DETERMINISTIC_RUN_TO_RUN = DeterministicMode.RUN_TO_RUN
DETERMINISTIC_GPU_TO_GPU = DeterministicMode.GPU_TO_GPU
DETERMINISTIC_EXACT_ACCUM = DeterministicMode.EXACT_ACCUM

# Superaccumulator flag bits and limb counts per scalar element (must match deterministic.h and deterministic.cu).
DETERMINISTIC_ACCUM_FLAG_POS_INF = 1
DETERMINISTIC_ACCUM_FLAG_NEG_INF = 2
DETERMINISTIC_ACCUM_FLAG_NAN = 4
DETERMINISTIC_ACCUM_FLAG_OVERFLOW = 8
DETERMINISTIC_ACCUM_FLAG_LIMB_BASE = 4
DETERMINISTIC_ACCUM_LIMBS_F32 = 9
DETERMINISTIC_ACCUM_LIMBS_F16 = 2

DETERMINISTIC_FAMILY_ADD = "add"
DETERMINISTIC_FAMILY_MIN = "min"
DETERMINISTIC_FAMILY_MAX = "max"
DETERMINISTIC_FAMILY_COUNTER = "counter"


def _accum_num_limbs_for_scalar_dtype(scalar_dtype) -> int | None:
    """Return the superaccumulator limb count for ``scalar_dtype``, or ``None`` if unsupported."""
    import warp  # noqa: PLC0415

    if scalar_dtype in (warp.float32, warp.bfloat16):
        return DETERMINISTIC_ACCUM_LIMBS_F32
    if scalar_dtype == warp.float16:
        return DETERMINISTIC_ACCUM_LIMBS_F16
    return None


def _target_uses_accum(determinism_mode: DeterministicMode, reduce_op: int, scalar_dtype) -> bool:
    """Return whether ``(determinism_mode, reduce_op, scalar_dtype)`` uses the exact superaccumulator."""
    return (
        determinism_mode == DeterministicMode.EXACT_ACCUM
        and reduce_op == REDUCE_OP_ADD
        and _accum_num_limbs_for_scalar_dtype(scalar_dtype) is not None
    )


def reduce_op_to_family(reduce_op: int) -> str:
    """Map a deterministic reduce op to its normalized family name."""
    if reduce_op == REDUCE_OP_ADD:
        return DETERMINISTIC_FAMILY_ADD
    if reduce_op == REDUCE_OP_MIN:
        return DETERMINISTIC_FAMILY_MIN
    if reduce_op == REDUCE_OP_MAX:
        return DETERMINISTIC_FAMILY_MAX
    raise ValueError(f"Unsupported deterministic reduce op: {reduce_op}")


def sanitize_det_name(name: str) -> str:
    """Sanitize a source array label for deterministic helper names."""
    sanitized = re.sub(r"\W+", "_", name)
    sanitized = sanitized.strip("_")
    if not sanitized:
        sanitized = "target"
    return sanitized


def scatter_helper_name(array_var_label: str, index: int) -> str:
    """Return the deterministic scatter helper name for an array."""
    return f"det_scatter_{index}_{sanitize_det_name(array_var_label)}"


def counter_helper_name(array_var_label: str, index: int) -> str:
    """Return the deterministic counter helper name for an array."""
    return f"det_counter_{index}_{sanitize_det_name(array_var_label)}"


def target_label(array_var_label: str, attr_path=()) -> str:
    """Return a stable display/helper label for a deterministic target."""
    attr_path = tuple(attr_path)
    if not attr_path:
        return array_var_label
    return ".".join((array_var_label, *attr_path))


def scatter_cpp_type(target: ScatterTarget) -> str:
    """Return the C++ helper type for a scatter or superaccumulator target."""
    if target.use_accum:
        return "wp::det_accum_buf_t"
    return f"wp::det_scatter_buf_t<{target.value_ctype}>"


def counter_cpp_type(_target: CounterTarget) -> str:
    """Return the C++ helper type for a counter target."""
    return "wp::det_counter_buf_t"


def kernel_raw_scatter_param_names(target: ScatterTarget) -> dict[str, str]:
    """Return raw kernel-entry parameter names for a scatter target."""
    return {"buf": f"_wp_{target.helper_name}"}


def kernel_raw_counter_param_names(target: CounterTarget) -> dict[str, str]:
    """Return raw kernel-entry parameter names for a counter target."""
    return {"buf": f"_wp_{target.helper_name}"}


@dataclass(eq=False)
class ScatterTarget:
    """Canonical scatter/reduce target identity for one module build.

    A target is the destination array, or struct-field array, whose atomics are
    scattered and later reduced (or accumulated directly into a scale-free
    integer superaccumulator when ``use_accum`` is set). The registry owns the
    stable helper name. ``adjoint`` marks reductions into the argument's adjoint
    buffer during a generated backward pass.
    """

    array_var_label: str
    helper_name: str
    family: str
    value_dtype: type
    value_ctype: str
    scalar_dtype: type
    reduce_op: int
    index: int = 0
    attr_path: tuple[str, ...] = ()
    adjoint: bool = False
    use_forward: bool = True
    use_backward: bool = False
    has_component_slot_scatter: bool = False
    use_accum: bool = False

    @property
    def target_label(self) -> str:
        label = target_label(self.array_var_label, self.attr_path)
        return f"adjoint({label})" if self.adjoint else label


@dataclass(eq=False)
class CounterTarget:
    """Canonical consumed-return counter identity for one module build."""

    array_var_label: str
    helper_name: str
    value_ctype: str
    index: int = 0
    attr_path: tuple[str, ...] = ()
    adjoint: bool = False
    use_forward: bool = True
    use_backward: bool = False

    @property
    def target_label(self) -> str:
        label = target_label(self.array_var_label, self.attr_path)
        return f"adjoint({label})" if self.adjoint else label


@dataclass(frozen=True)
class ArrayStoreTarget:
    """Array target that has already been written in the current body."""

    array_var_label: str
    attr_path: tuple[str, ...] = ()
    adjoint: bool = False

    @property
    def target_label(self) -> str:
        label = target_label(self.array_var_label, self.attr_path)
        return f"adjoint({label})" if self.adjoint else label


@dataclass(frozen=True)
class ArrayLoadTarget:
    """Array target read directly in the current body."""

    array_var_label: str
    attr_path: tuple[str, ...] = ()
    adjoint: bool = False

    @property
    def target_label(self) -> str:
        label = target_label(self.array_var_label, self.attr_path)
        return f"adjoint({label})" if self.adjoint else label


@dataclass(frozen=True)
class SideEffectAtomicTarget:
    """Target of an ordinary atomic that may conflict with deferred updates."""

    array_var_label: str
    attr_path: tuple[str, ...] = ()
    adjoint: bool = False

    @property
    def target_label(self) -> str:
        label = target_label(self.array_var_label, self.attr_path)
        return f"adjoint({label})" if self.adjoint else label


@dataclass
class DeterministicMeta:
    """Per-adjoint deterministic requirements discovered during codegen.

    Nested ``@wp.func`` adjoints each collect local requirements here; callers
    remap and merge those requirements when emitting the call site.
    """

    determinism_mode: DeterministicMode = DeterministicMode.NOT_GUARANTEED
    max_records: int = 0
    scatter_targets: list[ScatterTarget] = field(default_factory=list)
    counter_targets: list[CounterTarget] = field(default_factory=list)
    scatter_records_per_thread: dict[ScatterTarget, int] = field(default_factory=dict)
    counter_records_per_thread: dict[CounterTarget, int] = field(default_factory=dict)
    counter_replay_targets: set[CounterTarget] = field(default_factory=set)
    load_targets_seen: set[ArrayLoadTarget] = field(default_factory=set)
    store_targets_seen: set[ArrayStoreTarget] = field(default_factory=set)
    # Stores from custom adjoints run only in backward launches. They order
    # backward reductions but cannot conflict with deferred forward updates.
    backward_store_targets_seen: set[ArrayStoreTarget] = field(default_factory=set)
    side_effect_atomic_targets: set[SideEffectAtomicTarget] = field(default_factory=set)
    needs_context: bool = False
    # Set by Adjoint.build() once the body has been pre-scanned.
    has_consumed_atomic: bool = False
    has_side_effect_store: bool = False
    has_unsupported_consumed_counter_backward: bool = False
    # First untransformed side effect whose return value is used, e.g. ``"wp.atomic_cas() in claim() at f.py:6"``,
    # and the source line in this function that uses it, so a rejection points at that call.
    consumed_side_effect_return: str | None = None
    consumed_side_effect_lineno: int | None = None

    def add_scatter_target(self, target: ScatterTarget, records_per_thread: int = 1):
        """Record a scatter target requirement for this function or kernel."""
        if target not in self.scatter_records_per_thread:
            self.scatter_targets.append(target)
            self.scatter_targets.sort(key=lambda x: x.index)
            self.scatter_records_per_thread[target] = 0
        self.scatter_records_per_thread[target] += records_per_thread

    def add_counter_target(self, target: CounterTarget, records_per_thread: int = 1):
        """Record a counter target requirement for this function or kernel."""
        if target not in self.counter_records_per_thread:
            self.counter_targets.append(target)
            self.counter_targets.sort(key=lambda x: x.index)
            self.counter_records_per_thread[target] = 0
        self.counter_records_per_thread[target] += records_per_thread

    @property
    def has_scatter(self):
        return len(self.scatter_targets) > 0

    @property
    def has_counter(self):
        return len(self.counter_targets) > 0

    @property
    def needs_deterministic(self):
        return self.needs_context or self.has_scatter or self.has_counter

    @property
    def backward_store_targets(self) -> set[ArrayStoreTarget]:
        """Return stores that can execute during a backward launch."""
        return self.store_targets_seen | self.backward_store_targets_seen

    @property
    def ordered_backward_targets(self) -> list[ScatterTarget]:
        """Return backward reductions that cannot be deferred past an array mutation.

        Compute this from completed lowering metadata, including called functions.
        A primal store can clear its destination adjoint; custom adjoints can also
        overwrite gradients directly. Both require updates in program order.
        Target identity is conservative: indices and composite slots are ignored.
        """
        stores = self.backward_store_targets
        return [
            target
            for target in self.scatter_targets
            if target.use_backward
            and (
                ArrayStoreTarget(target.array_var_label, target.attr_path, target.adjoint) in stores
                or (target.adjoint and ArrayStoreTarget(target.array_var_label, target.attr_path, False) in stores)
            )
        ]


@dataclass
class DeterministicRegistry:
    """Build-wide registry that assigns stable helper names to targets."""

    scatter_targets: list[ScatterTarget] = field(default_factory=list)
    counter_targets: list[CounterTarget] = field(default_factory=list)
    _scatter_targets_by_array: dict[tuple[str, tuple[str, ...], bool], ScatterTarget] = field(default_factory=dict)
    _counter_targets_by_array: dict[tuple[str, tuple[str, ...], bool], CounterTarget] = field(default_factory=dict)
    # Scatter and counter helpers share one namespace in generated C++.
    _next_target_index: int = 0


class DeterministicCodegen:
    """Deliberate integration surface between core codegen and deterministic lowering.

    The deterministic transform needs to participate in a few core codegen
    events: build setup, function-call argument threading, store emission, and
    atomic return-use classification. Keep those touch points behind this small
    object so ``codegen.py`` does not need to coordinate deterministic internals
    directly.
    """

    def __init__(self, adj):
        self.adj = adj
        adj.det_meta = None
        adj.det_registry = None

    @property
    def enabled(self) -> bool:
        return self.adj.det_meta is not None

    def begin_build(self, builder_options) -> None:
        """Initialize deterministic metadata for one ``Adjoint.build()`` pass."""
        deterministic_mode = builder_options.get("deterministic")
        if deterministic_mode != DeterministicMode.NOT_GUARANTEED:
            self.adj.det_meta = DeterministicMeta(
                determinism_mode=deterministic_mode,
                max_records=builder_options.get("deterministic_max_records", 0),
                has_consumed_atomic=_deterministic_has_consumed_atomic_impl(self.adj.tree, self.adj, seen=None),
                has_side_effect_store=self.adj.is_user_function
                and _deterministic_has_propagating_side_effect(self.adj.tree),
            )
            self.adj.det_registry = DeterministicRegistry()
        else:
            self.adj.det_meta = None
            self.adj.det_registry = None

    def include_function_call(self, func, bound_args) -> None:
        """Merge deterministic requirements for a resolved user function call."""
        if not self.enabled:
            return

        func_det_meta = getattr(func.adj, "det_meta", None)
        if func_det_meta is not None:
            try:
                _include_deterministic_call_meta(
                    self.adj, func_det_meta, bound_args, include_replay_targets=func.custom_replay_func is None
                )
            except ValueError as e:
                raise WarpDeterminismError(str(e)) from e

        if func.custom_grad_func is None:
            return

        custom_grad_det_meta = getattr(func.custom_grad_func.adj, "det_meta", None)
        if (
            not hasattr(func.custom_grad_func.adj, "return_var")
            or custom_grad_det_meta is None
            or custom_grad_det_meta.determinism_mode != self.adj.det_meta.determinism_mode
        ):
            func.custom_grad_func.build(None, self.adj.builder_options)
        custom_grad_det_meta = getattr(func.custom_grad_func.adj, "det_meta", None)
        if custom_grad_det_meta is None:
            return

        if getattr(custom_grad_det_meta, "has_unsupported_consumed_counter_backward", False):
            raise unsupported_consumed_counter_backward_error()
        try:
            _include_deterministic_call_meta(self.adj, custom_grad_det_meta, bound_args, backward_only=True)
        except ValueError as e:
            raise WarpDeterminismError(str(e)) from e

    def emit_atomic_call(self, func, bound_args, return_type, output, output_list, *, return_value_used: bool):
        """Emit deterministic atomic lowering when ``func`` is intercepted."""
        if self.enabled and func.is_builtin() and func.key in _DET_INTERCEPTABLE_ATOMICS:
            return emit_deterministic_atomic(
                self.adj,
                func,
                bound_args,
                return_type,
                output,
                output_list,
                return_value_used=return_value_used,
            )
        return None

    def call_args(self, func, bound_args):
        if func.is_builtin():
            return []
        return self.helper_args_for_meta(getattr(func.adj, "det_meta", None), bound_args)

    def replay_call_args(self, func, bound_args, default_args):
        if func.custom_replay_func is None:
            return default_args
        return self.helper_args_for_meta(getattr(func.custom_replay_func.adj, "det_meta", None), bound_args)

    def reverse_call_args(self, func, bound_args, default_args):
        if func.custom_grad_func is None:
            return default_args
        return self.helper_args_for_meta(getattr(func.custom_grad_func.adj, "det_meta", None), bound_args)

    def helper_args_for_meta(self, meta, bound_args):
        """Return helper arguments to pass into a deterministic ``@wp.func``."""
        if self.adj.det_meta is None or meta is None or not meta.needs_deterministic:
            return []

        det_args = ["det_ctx"]
        for target in meta.counter_targets:
            mapped_label, mapped_attr_path = _deterministic_map_target(target, bound_args)
            mapped_target = _deterministic_find_target(
                self.adj.det_meta.counter_targets,
                mapped_label,
                mapped_attr_path,
                adjoint=getattr(target, "adjoint", False),
            )
            if mapped_target is None and self.adj.det_registry is not None:
                mapped_target = get_or_create_counter_target(
                    self.adj.det_registry,
                    self.adj.det_meta,
                    mapped_label,
                    target.value_ctype,
                    attr_path=mapped_attr_path,
                    adjoint=getattr(target, "adjoint", False),
                    use_forward=getattr(target, "use_forward", True),
                    use_backward=getattr(target, "use_backward", False),
                )
                self.adj.det_meta.counter_records_per_thread[mapped_target] += (
                    meta.counter_records_per_thread.get(target, 1) - 1
                )
            det_args.append(mapped_target.helper_name if mapped_target is not None else target.helper_name)

        for target in meta.scatter_targets:
            mapped_label, mapped_attr_path = _deterministic_map_target(target, bound_args)
            mapped_target = _deterministic_find_target(
                self.adj.det_meta.scatter_targets,
                mapped_label,
                mapped_attr_path,
                adjoint=getattr(target, "adjoint", False),
            )
            if mapped_target is None and self.adj.det_registry is not None:
                mapped_target = get_or_create_scatter_target(
                    self.adj.det_registry,
                    self.adj.det_meta,
                    mapped_label,
                    target.value_dtype,
                    target.value_ctype,
                    target.scalar_dtype,
                    target.reduce_op,
                    attr_path=mapped_attr_path,
                    adjoint=getattr(target, "adjoint", False),
                    use_forward=getattr(target, "use_forward", True),
                    use_backward=getattr(target, "use_backward", False),
                )
                self.adj.det_meta.scatter_records_per_thread[mapped_target] += (
                    meta.scatter_records_per_thread.get(target, 1) - 1
                )
            det_args.append(mapped_target.helper_name if mapped_target is not None else target.helper_name)

        return det_args

    def track_array_access(self, func, bound_args) -> None:
        """Record array accesses that can conflict with deferred updates."""
        # Custom reverse bodies read incoming adjoints while codegen also builds
        # backward-only target metadata; those accesses do not share an
        # executable phase with the generated target operation.
        if self.adj.custom_reverse_mode or not (self.enabled and func.is_builtin()):
            return

        args = list(bound_args.values())
        if not args:
            return

        if func.key in _DET_UNINTERCEPTED_SIDE_EFFECT_ATOMICS or func.key in (
            "tile_atomic_add",
            "tile_atomic_add_indexed",
        ):
            self.mark_side_effect_atomic(args[0])
            return
        if func.key in ("tile_store", "tile_store_indexed"):
            self.mark_store_target(args[0])
            return
        if func.key not in ("load", "tile_load", "tile_load_indexed"):
            return

        from warp._src.codegen import strip_reference  # noqa: PLC0415

        # Loading an array descriptor from a struct field does not access the
        # array's elements. Element references carry the enclosing array type
        # separately through ``track_array_reference()``.
        if func.key == "load" and is_array(strip_reference(args[0].type)):
            return

        target_info = _deterministic_target_info(args[0])
        if target_info is None:
            return

        target_root_label, target_attr_path, target_type, target_is_adjoint = target_info
        if not is_array(target_type):
            return

        load_target = ArrayLoadTarget(target_root_label, tuple(target_attr_path), bool(target_is_adjoint))
        _reject_deterministic_target_access(self.adj.det_meta, load_target, "read directly")
        self.adj.det_meta.load_targets_seen.add(load_target)

    def mark_side_effect_atomic(self, array_var) -> None:
        """Track an atomic that executes directly instead of through a deferred helper."""
        if self.adj.custom_reverse_mode:
            return
        target_info = _deterministic_target_info(array_var)
        if target_info is None:
            return
        root_label, attr_path, _, is_adjoint = target_info
        target = SideEffectAtomicTarget(root_label, tuple(attr_path), bool(is_adjoint))
        _reject_side_effect_atomic_target(self.adj.det_meta, target)
        self.adj.det_meta.side_effect_atomic_targets.add(target)

    def wrap_unintercepted_side_effect_atomic(
        self,
        func,
        forward_call: str,
        replay_call: str,
        *,
        return_value_used: bool,
    ) -> tuple[str, str]:
        """Phase-guard non-intercepted side effects in two-pass kernels."""
        if not (func.is_builtin() and func.key in _DET_UNINTERCEPTED_SIDE_EFFECT_BUILTINS):
            return forward_call, replay_call

        if self.enabled and self.adj.is_user_function:
            # Resolve aliases here as well as in the source pre-scan: a helper
            # can call an atomic or store through a local function alias.
            self.adj.det_meta.has_side_effect_store = True

        if self.enabled and return_value_used and self.adj.det_meta.consumed_side_effect_return is None:
            # Only a kernel's completed build shows whether it runs a counting pass; see ``end_build()``.
            description = f"wp.{func.key}()"
            if self.adj.is_user_function:
                line = self.adj.fun_lineno + self.adj.lineno
                description += f" in {self.adj.fun_name}() at {self.adj.filename}:{line}"
            self.adj.det_meta.consumed_side_effect_return = description
            self.adj.det_meta.consumed_side_effect_lineno = self.adj.lineno

        return self.wrap_side_effect_call(forward_call), self.wrap_side_effect_call(replay_call)

    def end_build(self) -> None:
        """Reject side-effect return values that a kernel's counting pass cannot reproduce."""
        meta = self.adj.det_meta
        if meta is None or self.adj.is_user_function or not meta.has_counter or not meta.consumed_side_effect_return:
            return
        if meta.consumed_side_effect_lineno is not None:
            # Report the statement that uses the return value, not the last statement parsed.
            self.adj.lineno = meta.consumed_side_effect_lineno
        raise WarpDeterminismError(
            "Deterministic mode cannot compile this kernel. Cause: the kernel uses the value returned by "
            f"{meta.consumed_side_effect_return} while also using atomic_add() to assign stable slots; Warp "
            "cannot reproduce that return value when it determines the slots. Fix: move the operation to a separate "
            "kernel, do not use its return value, or disable deterministic mode for this kernel.",
        )

    def wrap_side_effect_call(self, statement: str) -> str:
        """Phase-guard a non-counter side effect emitted inside a two-pass body."""
        if self.needs_store_guard():
            self.adj.det_meta.needs_context = True
            return f"WP_DET_SIDE_EFFECT_IF_ACTIVE(det_ctx, {statement});"
        return statement

    def adjoint_address_call(self, fwd_args, output_list, fallback_call):
        """Return a deterministic reverse ``address`` call when needed.

        Reverse-mode array reads accumulate into ``adj_arr[index]`` (or
        ``arr.grad[index]``) with native floating-point atomics. Under
        deterministic mode, route those updates through the same
        scatter/sort/reduce helper used by forward scatter atomics so tape
        backward passes get a fixed reduction order.
        """
        from warp._src.codegen import Var  # noqa: PLC0415

        # A custom adjoint executes its forward statements during backward;
        # its own reverse statements are never called or reduced.
        if self.adj.custom_reverse_mode or not fwd_args or not output_list:
            return fallback_call

        arr_var = fwd_args[0]
        view_prefix_vars = []
        while getattr(arr_var, "deterministic_view_reduction_parent", None) is not None:
            view_prefix_vars = list(arr_var.deterministic_view_indices) + view_prefix_vars
            arr_var = arr_var.deterministic_view_reduction_parent

        try:
            target_info = _deterministic_target_info(arr_var)
            if target_info is None:
                return fallback_call

            target_root_label, target_attr_path, arr_type, _target_is_adjoint = target_info
            if not is_array(arr_type):
                return fallback_call

            value_dtype = arr_type.dtype
            scalar_dtype = value_dtype
            if hasattr(scalar_dtype, "_wp_scalar_type_"):
                scalar_dtype = scalar_dtype._wp_scalar_type_
            if scalar_dtype not in float_types:
                return fallback_call

            if not any(arg.label == target_root_label for arg in self.adj.args):
                return fallback_call

            value_ctype = Var.dtype_to_ctype(value_dtype)
            target = get_or_create_scatter_target(
                self.adj.det_registry,
                self.adj.det_meta,
                target_root_label,
                value_dtype,
                value_ctype,
                scalar_dtype,
                REDUCE_OP_ADD,
                attr_path=target_attr_path,
                adjoint=True,
                use_forward=False,
                use_backward=True,
            )
            # Validate that the scalar value has a deterministic reducer. The
            # result is used by launch-time post-reduce, but checking here gives
            # a source-adjacent error if an unsupported gradient type appears.
            warp_scalar_type_to_id(scalar_dtype)
        except (AttributeError, KeyError, TypeError, ValueError) as e:
            raise _internal_error("compiling deterministic gradient accumulation", str(e)) from e

        loaded_prefix = [self.adj.load(var) for var in view_prefix_vars]
        idx_loaded_list = loaded_prefix + list(fwd_args[1:])
        target_expr = _deterministic_array_expr(self.adj, target_root_label, target_attr_path, adjoint=True)
        if target_expr is None:
            return fallback_call

        divisor_ctype = Var.dtype_to_ctype(target.scalar_dtype) if target.use_accum else target.value_ctype
        flat_idx_expr = _deterministic_flat_index_expr(
            self.adj, target_expr, idx_loaded_list, "address", divisor_ctype, wide=target.use_accum
        )
        adj_output = output_list[0].emit_adj()
        macro = "WP_DET_ACCUM_OR_FALLBACK" if target.use_accum else "WP_DET_SCATTER_OR_FALLBACK"
        return f"{macro}(det_ctx, {target.helper_name}, {flat_idx_expr}, {adj_output}, {fallback_call});"

    def emit_adjoint_slot_scatter(
        self,
        slot_root: Var,
        slot_indices: Sequence[Var],
        slot_access: str,
        update_value: Var,
        operation: str,
        fallback_statement: str,
    ) -> bool:
        """Emit a deterministic scatter for a composite adjoint-array slot.

        Resolve views back to a kernel argument, register that argument as a
        reduction target, and encode the selected component or row as a sparse
        value for the existing scatter-sort-reduce path. Unsupported targets
        are left to the caller's normal atomic lowering.

        Args:
            slot_root: Array variable containing the selected composite slot.
            slot_indices: Indices selecting an element of ``slot_root``.
            slot_access: C++ suffix selecting a component, row, or field.
            update_value: Value added to or subtracted from the slot.
            operation: Augmented-assignment operation name.
            fallback_statement: Native atomic statement used when deterministic
                scattering is inactive at runtime.

        Returns:
            ``True`` when deterministic scatter code was emitted, or ``False``
            when the caller should use its normal atomic lowering.
        """
        if not self.enabled or operation not in ("add", "sub"):
            return False

        from warp._src.codegen import Var  # noqa: PLC0415

        # Follow integer-index views and prepend their reduction indices.
        # Sliced views do not provide this reduction mapping.
        view_indices: list[Var] = []
        target_root = slot_root
        while getattr(target_root, "deterministic_view_reduction_parent", None) is not None:
            view_indices = list(target_root.deterministic_view_indices) + view_indices
            target_root = target_root.deterministic_view_reduction_parent

        # Accept only floating-point adjoint arrays whose destination can be
        # represented by a launch-time scatter target.
        try:
            target_metadata = _deterministic_target_info(target_root)
            if target_metadata is None:
                return False

            target_root_label, target_attr_path, array_type, is_adjoint_target = target_metadata
            if not is_adjoint_target or not is_array(array_type):
                return False

            value_dtype = array_type.dtype
            scalar_dtype = getattr(value_dtype, "_wp_scalar_type_", value_dtype)
            if scalar_dtype not in float_types:
                return False

            if not any(arg.label == target_root_label for arg in self.adj.args):
                raise _internal_error(
                    "compiling deterministic component gradient accumulation",
                    f"array {target_root_label!r} could not be mapped to a kernel argument",
                )

            value_ctype = Var.dtype_to_ctype(value_dtype)
            scatter_target = get_or_create_scatter_target(
                self.adj.det_registry,
                self.adj.det_meta,
                target_root_label,
                value_dtype,
                value_ctype,
                scalar_dtype,
                REDUCE_OP_ADD,
                attr_path=target_attr_path,
                adjoint=True,
                use_forward=False,
                use_backward=True,
                has_component_slot_scatter=True,
            )
            warp_scalar_type_to_id(scalar_dtype)
        except WarpDeterminismError:
            raise
        except (AttributeError, KeyError, TypeError, ValueError) as e:
            raise _internal_error("compiling deterministic component gradient accumulation", str(e)) from e

        # Convert the complete view-plus-element index into the flat destination
        # used by deterministic reduction buffers.
        target_array_expr = _deterministic_array_expr(self.adj, target_root_label, target_attr_path, adjoint=True)
        if target_array_expr is None:
            return False

        loaded_indices = [self.adj.load(index) for index in view_indices]
        loaded_indices.extend(self.adj.load(index) for index in slot_indices)
        divisor_ctype = Var.dtype_to_ctype(scatter_target.scalar_dtype) if scatter_target.use_accum else value_ctype
        flat_index_expr = _deterministic_flat_index_expr(
            self.adj,
            target_array_expr,
            loaded_indices,
            f"array_atomic_{operation}_slot",
            divisor_ctype,
            wide=scatter_target.use_accum,
        )

        # Pack the slot update into a zero-initialized aggregate so the normal
        # whole-value reducer changes only the selected component or row.
        scatter_value = self.adj.add_var(value_dtype)
        update_expression = update_value.emit()
        if operation == "sub":
            update_expression = f"-({update_expression})"
        self.adj.add_forward(f"{scatter_value.emit()} = {value_ctype}{{}};")
        self.adj.add_forward(f"{scatter_value.emit()}{slot_access} = {update_expression};")
        macro = "WP_DET_ACCUM_OR_FALLBACK" if scatter_target.use_accum else "WP_DET_SCATTER_OR_FALLBACK"
        self.adj.add_forward(
            f"{macro}(det_ctx, {scatter_target.helper_name}, {flat_index_expr}, "
            f"{scatter_value.emit()}, {fallback_statement});",
            replay="// deterministic scatter replay (skipped)",
        )
        return True

    def function_args(self):
        """Return hidden deterministic parameters for generated ``@wp.func`` calls."""
        if self.adj.det_meta is None or not self.adj.det_meta.needs_deterministic:
            return []

        det_args = ["wp::det_ctx det_ctx"]
        for target in self.adj.det_meta.counter_targets:
            det_args.append(f"{counter_cpp_type(target)} {target.helper_name}")
        for target in self.adj.det_meta.scatter_targets:
            det_args.append(f"{scatter_cpp_type(target)} {target.helper_name}")
        return det_args

    def kernel_args(self):
        """Return raw deterministic launch parameters for generated CUDA kernels."""
        if self.adj.det_meta is None or not self.adj.det_meta.needs_deterministic:
            return []

        det_args = [
            "int _wp_det_phase",
            "int _wp_det_debug",
            "int* _wp_det_overflow",
        ]
        for target in self.adj.det_meta.counter_targets:
            names = kernel_raw_counter_param_names(target)
            det_args.append(f"wp::det_counter_buf_t {names['buf']}")
        for target in self.adj.det_meta.scatter_targets:
            names = kernel_raw_scatter_param_names(target)
            det_args.append(f"{scatter_cpp_type(target)} {names['buf']}")
        return det_args

    def kernel_locals(self, device):
        """Declare ``det_ctx`` plus helper aliases inside generated kernels."""
        if self.adj.det_meta is None or not self.adj.det_meta.needs_deterministic:
            return ""

        if device == "cuda":
            decls = []
            n_counter_targets = len(self.adj.det_meta.counter_targets)
            if n_counter_targets > 0:
                counter_buf_names = [
                    kernel_raw_counter_param_names(target)["buf"] for target in self.adj.det_meta.counter_targets
                ]
                target_inits = ", ".join(f"{name}.target" for name in counter_buf_names)
                decls.append(f"wp::array_t<int> _wp_det_counter_targets[{n_counter_targets}] = {{{target_inits}}};")
                decls.append(
                    "wp::det_ctx det_ctx{_wp_det_phase, _wp_det_debug, _idx, _wp_det_overflow, "
                    f"_wp_det_counter_targets, {n_counter_targets}}};"
                )
            else:
                decls.append("wp::det_ctx det_ctx{_wp_det_phase, _wp_det_debug, _idx, _wp_det_overflow, nullptr, 0};")
            for target in self.adj.det_meta.counter_targets:
                names = kernel_raw_counter_param_names(target)
                decls.append(f"auto& {target.helper_name} = {names['buf']};")
            for target in self.adj.det_meta.scatter_targets:
                names = kernel_raw_scatter_param_names(target)
                decls.append(f"auto& {target.helper_name} = {names['buf']};")
        else:
            decls = [
                "wp::det_ctx det_ctx{1, 0, 0, nullptr, nullptr, 0};",
            ]
            for target in self.adj.det_meta.counter_targets:
                decls.append(
                    f"wp::det_counter_buf_t {target.helper_name}{{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, wp::array_t<int>{{}}, 0}};"
                )
            for target in self.adj.det_meta.scatter_targets:
                if target.use_accum:
                    decls.append(f"wp::det_accum_buf_t {target.helper_name}{{nullptr, nullptr, 0}};")
                else:
                    decls.append(
                        f"wp::det_scatter_buf_t<{target.value_ctype}> {target.helper_name}{{nullptr, nullptr, nullptr, 0}};"
                    )
        return "".join(f"    {line}\n" for line in decls)

    def needs_store_guard(self) -> bool:
        if self.adj.det_meta is None:
            return False
        return (
            self.adj.det_meta.has_counter
            or self.adj.det_meta.has_consumed_atomic
            or self.adj.det_meta.has_side_effect_store
        )

    def wrap_slot_store(self, slot_lvalue: str, value_expr: str) -> str:
        """Return a deterministic-context guarded slot-store statement."""
        if self.needs_store_guard():
            self.adj.det_meta.needs_context = True
            return f"WP_DET_SLOT_STORE_IF_ACTIVE(det_ctx, {slot_lvalue}, {value_expr});"
        return f"wp::store(&({slot_lvalue}), {value_expr});"

    def mark_store_target(self, target) -> None:
        """Record a direct array store.

        Stores order backward reductions (see
        :attr:`DeterministicMeta.ordered_backward_targets`) and must not touch
        memory that receives deferred forward atomic updates.
        """
        if self.adj.det_meta is None:
            return

        # Mutation checks must follow all view aliases, including slices whose
        # offsets cannot be represented by the reduction mapping.
        store_target_var = target
        while getattr(store_target_var, "deterministic_view_alias_source", None) is not None:
            store_target_var = store_target_var.deterministic_view_alias_source

        store_target_info = _deterministic_target_info(store_target_var)
        if store_target_info is None:
            return

        target_root_label, target_attr_path, target_type, target_is_adjoint = store_target_info
        if not is_array(target_type):
            return

        store_target = ArrayStoreTarget(target_root_label, tuple(target_attr_path), bool(target_is_adjoint))
        # See ``track_array_access()`` for why custom reverse bodies are exempt.
        if not self.adj.custom_reverse_mode:
            _reject_deterministic_target_access(self.adj.det_meta, store_target, "written directly")
        self.adj.det_meta.store_targets_seen.add(store_target)

    def add_array_store(self, target, indices, rhs) -> None:
        """Emit a deterministic guarded whole-array store."""
        self.adj.det_meta.needs_context = True
        _add_deterministic_array_store(self.adj, target, indices, rhs)

    def propagate_attribute_reference(self, attr, aggregate, attr_var, attr_type) -> None:
        """Carry deterministic reference origin through struct-field references."""
        from warp._src.codegen import Var, strip_reference  # noqa: PLC0415

        if not isinstance(aggregate, Var):
            return

        root_label = getattr(aggregate, "deterministic_ref_root_label", aggregate.label)
        attr_path = (*getattr(aggregate, "deterministic_ref_attr_path", ()), attr_var.label)
        attr.deterministic_ref_root_label = root_label
        attr.deterministic_ref_attr_path = attr_path
        if is_array(strip_reference(attr_type)):
            attr.deterministic_ref_array_type = strip_reference(attr_type)

    def track_view(self, out: Var, target: Var, indices: Sequence[Var]) -> None:
        """Record view aliases separately from supported reduction offsets.

        ``deterministic_view_alias_source`` links every view, including slices,
        to its source for mutation checks and adjoint descriptor reconstruction.

        ``deterministic_view_reduction_parent`` links only integer-index views,
        such as a row view ``a[i]``. Reductions prepend these views' indices to
        recover the destination in the parent array; this cannot represent the
        offset and stride changes of a slice such as ``a[::2]``.

        ``deterministic_view_indices`` stores the original selectors for either
        kind of view. Treat them as a reduction prefix only when the reduction
        parent exists.
        """
        from warp._src.codegen import strip_reference  # noqa: PLC0415

        out.deterministic_view_alias_source = target
        out.deterministic_view_indices = tuple(indices)
        if not all(type_is_int(strip_reference(index.type)) for index in indices):
            return

        out.deterministic_view_reduction_parent = target
        if getattr(target, "deterministic_adjoint_target", False):
            out.deterministic_adjoint_target = True
            out.deterministic_adjoint_root_label = getattr(target, "deterministic_adjoint_root_label", None)

    def track_array_reference(self, out, target) -> None:
        """Carry a deterministic array identity onto an element reference."""
        if not self.enabled:
            return

        from warp._src.codegen import strip_reference  # noqa: PLC0415

        while getattr(target, "deterministic_view_alias_source", None) is not None:
            target = target.deterministic_view_alias_source

        target_info = _deterministic_target_info(target)
        if target_info is None:
            return

        root_label, attr_path, target_type, target_is_adjoint = target_info
        if not is_array(strip_reference(target_type)):
            return

        out.deterministic_ref_root_label = root_label
        out.deterministic_ref_attr_path = tuple(attr_path)
        out.deterministic_ref_array_type = strip_reference(target_type)
        if target_is_adjoint:
            out.deterministic_adjoint_target = True
            out.deterministic_adjoint_root_label = root_label

    def mark_adjoint_target(self, var, root_label: str) -> None:
        """Mark ``var`` as an adjoint view of the array named by ``root_label``."""
        var.deterministic_adjoint_target = True
        var.deterministic_adjoint_root_label = root_label


def get_or_create_scatter_target(
    registry,
    meta,
    array_var_label,
    value_dtype,
    value_ctype,
    scalar_dtype,
    reduce_op,
    attr_path=(),
    *,
    adjoint=False,
    use_forward=True,
    use_backward=False,
    has_component_slot_scatter=False,
):
    """Get or create a stable scatter target and attach it to ``meta``.

    Deterministic mode currently supports only one normalized reduction family
    per target array. ``atomic_add`` and ``atomic_sub`` share the same family.
    Mixing families such as ``atomic_add`` and ``atomic_max`` on the same array
    is rejected as a first-pass limitation.
    """
    family = reduce_op_to_family(reduce_op)
    attr_path = tuple(attr_path)
    key = (array_var_label, attr_path, bool(adjoint))
    label = target_label(array_var_label, attr_path)
    helper_label = f"adj_{label}" if adjoint else label
    if use_forward:
        _reject_seen_direct_access(meta, array_var_label, attr_path, adjoint, helper_label)
        if SideEffectAtomicTarget(array_var_label, attr_path, bool(adjoint)) in meta.side_effect_atomic_targets:
            raise _direct_access_error(helper_label, "updated by another atomic operation")
    if key in registry._counter_targets_by_array:
        raise WarpDeterminismError(
            f"Deterministic mode cannot compile this kernel. Cause: array {helper_label!r} is used both for "
            "deterministic accumulation and for atomic_add() slot assignment. Fix: use separate arrays or split the "
            "operations into separate kernel launches.",
        )
    target = registry._scatter_targets_by_array.get(key)

    if target is not None:
        if target.family != family:
            raise WarpDeterminismError(
                f"Deterministic mode cannot compile this kernel. Cause: array {helper_label!r} receives both "
                f"{target.family!r} and {family!r} atomic operations. Fix: write each operation to a separate array, "
                "or split them into separate kernel launches.",
            )
        if (
            target.value_dtype != value_dtype
            or target.value_ctype != value_ctype
            or target.scalar_dtype != scalar_dtype
            or target.reduce_op != reduce_op
        ):
            raise WarpDeterminismError(
                f"Deterministic mode cannot compile this kernel. Cause: atomic operations treat array {label!r} as "
                "different value layouts. Fix: use one value type for that array, or pass separate arrays for the "
                "different layouts.",
            )
        target.use_forward |= bool(use_forward)
        target.use_backward |= bool(use_backward)
        target.has_component_slot_scatter |= bool(has_component_slot_scatter)
    else:
        index = registry._next_target_index
        registry._next_target_index += 1
        use_accum = _target_uses_accum(meta.determinism_mode, reduce_op, scalar_dtype)
        target = ScatterTarget(
            array_var_label=array_var_label,
            helper_name=scatter_helper_name(helper_label, index),
            family=family,
            value_dtype=value_dtype,
            value_ctype=value_ctype,
            scalar_dtype=scalar_dtype,
            reduce_op=reduce_op,
            index=index,
            attr_path=attr_path,
            adjoint=bool(adjoint),
            use_forward=bool(use_forward),
            use_backward=bool(use_backward),
            has_component_slot_scatter=bool(has_component_slot_scatter),
            use_accum=use_accum,
        )
        registry.scatter_targets.append(target)
        registry._scatter_targets_by_array[key] = target

    meta.add_scatter_target(target)
    return target


def get_or_create_counter_target(
    registry, meta, array_var_label, value_ctype, attr_path=(), *, adjoint=False, use_forward=True, use_backward=False
):
    """Get or create a stable counter target and attach it to ``meta``."""
    attr_path = tuple(attr_path)
    key = (array_var_label, attr_path, bool(adjoint))
    label = target_label(array_var_label, attr_path)
    helper_label = f"adj_{label}" if adjoint else label
    if use_forward:
        _reject_seen_direct_access(meta, array_var_label, attr_path, adjoint, helper_label)
    if key in registry._scatter_targets_by_array:
        raise WarpDeterminismError(
            f"Deterministic mode cannot compile this kernel. Cause: array {helper_label!r} is used both for "
            "deterministic accumulation and for atomic_add() slot assignment. Fix: use separate arrays or split the "
            "operations into separate kernel launches.",
        )
    side_effect_target = SideEffectAtomicTarget(array_var_label, attr_path, bool(adjoint))
    if side_effect_target in meta.side_effect_atomic_targets:
        raise _counter_side_effect_conflict_error(side_effect_target.target_label)
    target = registry._counter_targets_by_array.get(key)
    if target is None:
        index = registry._next_target_index
        registry._next_target_index += 1
        target = CounterTarget(
            array_var_label=array_var_label,
            helper_name=counter_helper_name(helper_label, index),
            value_ctype=value_ctype,
            index=index,
            attr_path=attr_path,
            adjoint=bool(adjoint),
            use_forward=bool(use_forward),
            use_backward=bool(use_backward),
        )
        registry.counter_targets.append(target)
        registry._counter_targets_by_array[key] = target
    else:
        target.use_forward |= bool(use_forward)
        target.use_backward |= bool(use_backward)
    meta.add_counter_target(target)
    return target


DETERMINISTIC_SCATTER_MAX_CAPACITY = (1 << 31) - 1

# Largest byte stride that the kernel array descriptor (``array_t``) can represent.
DETERMINISTIC_MAX_ARRAY_STRIDE = (1 << 31) - 1


class _ScalarTypeIds:
    def _data(self):
        import warp  # noqa: PLC0415

        return {
            warp.float16: 0,
            warp.float32: 1,
            warp.float64: 2,
            warp.int32: 3,
            warp.uint32: 4,
            warp.int64: 5,
            warp.uint64: 6,
            warp.bfloat16: 7,
        }

    def __getitem__(self, dtype):
        return self._data()[dtype]

    def get(self, dtype, default=None):
        return self._data().get(dtype, default)


_SCALAR_TYPE_IDS = _ScalarTypeIds()


def warp_scalar_type_to_id(dtype) -> int:
    """Map a Warp scalar type to the native deterministic reducer enum."""
    type_id = _SCALAR_TYPE_IDS.get(dtype)
    if type_id is None:
        raise ValueError(f"Unsupported scalar type for deterministic atomic: {dtype}")
    return type_id


# ---------------------------------------------------------------------------
# Codegen-time helpers
# ---------------------------------------------------------------------------

# Atomic builtins that can be intercepted by deterministic mode.
_DET_INTERCEPTABLE_ATOMICS = frozenset(
    {
        "atomic_add",
        "atomic_sub",
        "atomic_min",
        "atomic_max",
    }
)

# Atomic builtins that deterministic mode does not intercept, but which still
# mutate user state and must not double-execute under two-pass counter replay.
_DET_UNINTERCEPTED_SIDE_EFFECT_ATOMICS = frozenset(
    {
        "atomic_cas",
        "atomic_exch",
        "atomic_xor",
        "atomic_and",
        "atomic_or",
    }
)

# Builtins that mutate externally visible state but are not transformed into a
# deterministic scatter or counter operation. Two-pass counter kernels execute
# them only during the execution pass.
_DET_UNINTERCEPTED_SIDE_EFFECT_BUILTINS = _DET_UNINTERCEPTED_SIDE_EFFECT_ATOMICS | frozenset(
    {
        "printf",
        "tile_atomic_add",
        "tile_atomic_add_indexed",
        "tile_store",
        "tile_store_indexed",
        "volume_store",
        "volume_store_f",
        "volume_store_i",
        "volume_store_v",
    }
)


def _deterministic_call_name(node):
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def _deterministic_contains_subscript_target(node):
    if isinstance(node, ast.Subscript):
        return True
    if isinstance(node, ast.Attribute):
        return _deterministic_contains_subscript_target(node.value)
    if isinstance(node, (ast.Tuple, ast.List)):
        return any(_deterministic_contains_subscript_target(element) for element in node.elts)
    return False


def _deterministic_has_propagating_side_effect(tree):
    """Return whether ``tree`` contains a side effect that needs a phase guard."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            if any(_deterministic_contains_subscript_target(target) for target in node.targets):
                return True
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            if _deterministic_contains_subscript_target(node.target):
                return True
        elif isinstance(node, ast.Call):
            if _deterministic_call_name(node.func) in _DET_UNINTERCEPTED_SIDE_EFFECT_BUILTINS:
                return True

    return False


def _deterministic_collect_target_names(target, names):
    """Collect local names introduced by assignment-like targets."""
    if isinstance(target, ast.Name):
        names.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            _deterministic_collect_target_names(element, names)


def _deterministic_local_names(tree):
    """Return local names that should shadow external function lookup."""
    names = set()

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            args = node.args
            for arg in itertools.chain(args.posonlyargs, args.args, args.kwonlyargs):
                names.add(arg.arg)
            if args.vararg is not None:
                names.add(args.vararg.arg)
            if args.kwarg is not None:
                names.add(args.kwarg.arg)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                _deterministic_collect_target_names(target, names)
        elif isinstance(node, ast.AnnAssign):
            _deterministic_collect_target_names(node.target, names)
        elif isinstance(node, ast.NamedExpr):
            _deterministic_collect_target_names(node.target, names)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            _deterministic_collect_target_names(node.target, names)
        elif isinstance(node, ast.With):
            for item in node.items:
                if item.optional_vars is not None:
                    _deterministic_collect_target_names(item.optional_vars, names)
        elif isinstance(node, ast.ExceptHandler) and isinstance(node.name, str):
            names.add(node.name)

    return names


def _deterministic_call_path(node):
    """Return the dotted call path represented by ``node``."""
    path = []

    while isinstance(node, ast.Attribute):
        path.append(node.attr)
        node = node.value

    if isinstance(node, ast.Name):
        path.append(node.id)
        path.reverse()
        return path

    return None


def _deterministic_resolve_static_call(adj, node, local_names, local_aliases=None):
    """Resolve statically-known Python call targets used by deterministic scans."""
    if adj is None:
        return None

    path = _deterministic_call_path(node)
    if not path:
        return None

    local_aliases = {} if local_aliases is None else local_aliases
    if path[0] in local_aliases:
        obj = local_aliases[path[0]]
    else:
        if path[0] in local_names:
            return None

        obj = adj.resolve_external_reference(path[0])

        if obj is None:
            import warp  # noqa: PLC0415

            obj = getattr(warp, path[0], None)

        if obj is None:
            builtins_obj = __builtins__
            if isinstance(builtins_obj, dict):
                obj = builtins_obj.get(path[0])
            else:
                obj = getattr(builtins_obj, path[0], None)

    if obj is None:
        return None

    for attr in path[1:]:
        if not hasattr(obj, attr):
            return None
        obj = getattr(obj, attr)

    return obj


def _deterministic_function_aliases(adj, tree, local_names):
    """Return local aliases that bind directly to Warp functions."""
    aliases = {}
    if adj is None:
        return aliases

    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue

        target_nodes = node.targets[0].elts if isinstance(node.targets[0], (ast.Tuple, ast.List)) else [node.targets[0]]
        value_nodes = node.value.elts if isinstance(node.value, (ast.Tuple, ast.List)) else [node.value]
        if len(target_nodes) != len(value_nodes):
            continue

        for target_node, value_node in zip(target_nodes, value_nodes, strict=True):
            if not isinstance(target_node, ast.Name):
                continue

            func = _deterministic_resolve_static_call(adj, value_node, local_names, aliases)
            is_warp_func = getattr(func, "adj", None) is not None and callable(getattr(func, "is_builtin", None))
            if is_warp_func and not func.is_builtin():
                aliases[target_node.id] = func

    return aliases


def _deterministic_has_consumed_atomic_impl(tree, adj, seen):
    """Return whether this AST or any statically called Warp function consumes an atomic return."""
    if seen is None:
        seen = set()

    local_names = _deterministic_local_names(tree)
    local_aliases = _deterministic_function_aliases(adj, tree, local_names)

    stack = [(tree, None)]
    while stack:
        node, parent = stack.pop()

        if isinstance(node, ast.Call):
            if _deterministic_call_name(node.func) in _DET_INTERCEPTABLE_ATOMICS:
                if not (isinstance(parent, ast.Expr) and parent.value is node):
                    return True
            else:
                func = _deterministic_resolve_static_call(adj, node.func, local_names, local_aliases)
                is_warp_func = getattr(func, "adj", None) is not None and callable(getattr(func, "is_builtin", None))
                if is_warp_func and not func.is_builtin():
                    func_id = id(func)
                    if func_id not in seen:
                        seen.add(func_id)
                        if _deterministic_has_consumed_atomic_impl(func.adj.tree, func.adj, seen):
                            return True

        for child in ast.iter_child_nodes(node):
            stack.append((child, node))

    return False


def emit_deterministic_atomic(adj, func, bound_args, return_type, output, output_list, *, return_value_used: bool):
    """Emit deterministic scatter or two-pass code for an atomic builtin.

    Returns the output Var if the atomic was handled, or None only for
    atomic operations whose ordinary implementation is already
    deterministic.
    """
    from warp._src.codegen import Var  # noqa: PLC0415

    args_list = list(bound_args.values())
    arr_var = args_list[0]  # the target array, possibly a view such as arr[i]
    view_prefix_vars = []

    while getattr(arr_var, "deterministic_view_reduction_parent", None) is not None:
        view_prefix_vars = list(arr_var.deterministic_view_indices) + view_prefix_vars
        arr_var = arr_var.deterministic_view_reduction_parent

    try:
        target_info = _deterministic_target_info(arr_var)
        if target_info is None:
            raise _internal_error(f"compiling wp.{func.key}()", "Warp could not identify the target array")

        target_root_label, target_attr_path, arr_type, target_is_adjoint = target_info
        if not is_array(arr_type):
            raise _internal_error(
                f"compiling wp.{func.key}()", f"the atomic target resolved to {type_repr(arr_type)}, not an array"
            )

        value_dtype = arr_type.dtype
        scalar_dtype = value_dtype
        if hasattr(scalar_dtype, "_wp_scalar_type_"):
            scalar_dtype = scalar_dtype._wp_scalar_type_

        if not any(arg.label == target_root_label for arg in adj.args):
            raise _internal_error(
                f"compiling wp.{func.key}() for array {target_root_label!r}",
                "Warp could not map the atomic target to a kernel argument",
            )
    except WarpDeterminismError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError) as e:
        raise _internal_error(f"compiling wp.{func.key}()", str(e)) from e

    # Determine if the return value is actually consumed by the caller.
    # When called from emit_AugAssign (arr[i] += val) or a bare expression,
    # the return is discarded and the atomic can be handled by scatter/reduce.
    # Any other expression context consumes the return value.
    return_is_discarded = not return_value_used
    return_is_consumed = not return_is_discarded

    value_ctype = Var.dtype_to_ctype(value_dtype)
    scalar_ctype = Var.dtype_to_ctype(scalar_dtype)

    zero_expr = _cinit_expr(return_type)

    # Map from builtin name to reduction op
    op_map = {
        "atomic_add": REDUCE_OP_ADD,
        "atomic_sub": REDUCE_OP_ADD,  # value is negated before scatter
        "atomic_min": REDUCE_OP_MIN,
        "atomic_max": REDUCE_OP_MAX,
    }
    reduce_op = op_map.get(func.key, REDUCE_OP_ADD)

    # Classify whether this atomic needs deterministic slot assignment or
    # can be deferred into the post-kernel scatter/reduce pass.
    # All deterministic codegen is wrapped in #ifdef __CUDA_ARCH__ so that
    # CPU compilation falls through to normal atomic calls (CPU execution
    # is already sequential/deterministic).
    # We return None for the #else branch, telling add_call to emit the
    # normal atomic call below. However, since we can only return once,
    # we handle both CUDA and CPU paths here: emit the CUDA path as
    # raw C++ with #ifdef, then return output to skip the normal codegen.

    # Build the fallback normal atomic call string.
    # This is used outside CUDA deterministic interception.
    loaded_args = [adj.load(a) for a in args_list]
    fallback_args_str = ", ".join(a.emit() for a in loaded_args)
    if output is not None:
        fallback_call = f"var_{output} = wp::{func.native_func}({fallback_args_str});"
    else:
        fallback_call = f"wp::{func.native_func}({fallback_args_str});"

    # Integer accumulation atomics are deterministic in a single pass, but
    # in two-pass counter kernels they are side effects and must not run
    # during phase 0.  The pre-scan handles atomics that appear before the
    # counter atomic in source order.
    if scalar_dtype not in float_types and not return_is_consumed:
        adj.deterministic.mark_side_effect_atomic(arr_var)
        # A helper may be called by a two-pass kernel even when it has no
        # consumed atomic of its own. Thread the caller's phase through it.
        if adj.deterministic.needs_store_guard() or adj.is_user_function:
            adj.det_meta.needs_context = True
            adj.add_forward(f"WP_DET_SIDE_EFFECT_IF_ACTIVE(det_ctx, {fallback_call});")
            return output
        return None  # fall through to normal codegen

    if return_is_consumed:
        # Consumed-return counter: assign slots by replaying after a prefix sum.
        if func.key != "atomic_add":
            raise WarpDeterminismError(
                f"Deterministic mode cannot compile this kernel. Cause: the kernel uses the value returned by "
                f"wp.{func.key}(), but stable slot assignment supports only the return value of wp.atomic_add(). "
                "Fix: do not use this atomic return value, replace the algorithm with atomic_add() slot assignment, "
                "or disable deterministic mode for this kernel.",
            )

        if scalar_dtype != int32:
            raise WarpDeterminismError(
                "Deterministic mode cannot compile this kernel. Cause: the kernel uses the return value of "
                "atomic_add() as a slot, but the counter is not an int32 array. Fix: use an int32 counter, do not "
                "use the atomic return value, or disable deterministic mode for this kernel.",
            )

        if adj.custom_reverse_mode or target_is_adjoint:
            adj.det_meta.has_unsupported_consumed_counter_backward = True
            raise unsupported_consumed_counter_backward_error()

        try:
            target = get_or_create_counter_target(
                adj.det_registry,
                adj.det_meta,
                target_root_label,
                scalar_ctype,
                attr_path=target_attr_path,
                adjoint=target_is_adjoint,
                use_forward=not adj.custom_reverse_mode and not target_is_adjoint,
                use_backward=adj.custom_reverse_mode or target_is_adjoint,
            )
        except ValueError as e:
            raise WarpDeterminismError(str(e)) from e
        helper_name = target.helper_name
        adj.det_meta.counter_replay_targets.add(target)

        val_loaded = loaded_args[-1]  # already loaded above
        loaded_prefix = [adj.load(var) for var in view_prefix_vars]
        idx_loaded_list = loaded_prefix + list(loaded_args[1:-1])
        target_expr = _deterministic_array_expr(adj, target_root_label, target_attr_path)
        if target_expr is None:
            raise _internal_error(
                f"compiling wp.{func.key}() for array {target_root_label!r}",
                "Warp could not generate the target address",
            )
        flat_idx_expr = _deterministic_flat_index_expr(adj, target_expr, idx_loaded_list, func.key, target.value_ctype)

        counter_call = (
            f"WP_DET_COUNTER_OR_FALLBACK(var_{output}, det_ctx, {helper_name}, {flat_idx_expr}, "
            f"{val_loaded.emit()}, {fallback_call});"
        )
        adj.add_forward(counter_call, replay=counter_call)
        return output

    # Return value unused: record the update and reduce it after the kernel.
    try:
        target = get_or_create_scatter_target(
            adj.det_registry,
            adj.det_meta,
            target_root_label,
            value_dtype,
            value_ctype,
            scalar_dtype,
            reduce_op,
            attr_path=target_attr_path,
            adjoint=target_is_adjoint,
            use_forward=not adj.custom_reverse_mode and not target_is_adjoint,
            use_backward=adj.custom_reverse_mode or target_is_adjoint,
        )
    except ValueError as e:
        raise WarpDeterminismError(str(e)) from e
    helper_name = target.helper_name

    val_loaded = loaded_args[-1]
    loaded_prefix = [adj.load(var) for var in view_prefix_vars]
    idx_loaded_list = loaded_prefix + list(loaded_args[1:-1])

    target_expr = _deterministic_array_expr(adj, target_root_label, target_attr_path)
    if target_expr is None:
        raise _internal_error(
            f"compiling wp.{func.key}() for array {target_root_label!r}", "Warp could not generate the target address"
        )

    divisor_ctype = scalar_ctype if target.use_accum else target.value_ctype
    flat_idx_expr = _deterministic_flat_index_expr(
        adj, target_expr, idx_loaded_list, func.key, divisor_ctype, wide=target.use_accum
    )

    val_expr = val_loaded.emit()
    if func.key == "atomic_sub":
        val_expr = f"(-{val_expr})"

    macro = "WP_DET_ACCUM_OR_FALLBACK" if target.use_accum else "WP_DET_SCATTER_OR_FALLBACK"
    adj.add_forward(
        f"{macro}(det_ctx, {helper_name}, {flat_idx_expr}, {val_expr}, {fallback_call});",
        replay="// deterministic scatter replay (skipped)",
    )
    if output is not None:
        adj.add_forward(f"var_{output} = {zero_expr};")

    if target_is_adjoint:
        return output

    target_adj_expr = _deterministic_array_expr(adj, target_root_label, target_attr_path, adjoint=True)
    if target_adj_expr is None:
        return output

    original_val_arg = args_list[-1]
    fwd_parts = [target_expr] + [var.emit() for var in idx_loaded_list] + [val_loaded.emit()]
    adj_ret_str = f"adj_{output}" if output is not None else zero_expr
    adj_parts = (
        [target_adj_expr] + [var.emit_adj() for var in idx_loaded_list] + [original_val_arg.emit_adj(), adj_ret_str]
    )
    adj.add_reverse(f"wp::adj_{func.native_func}({', '.join(fwd_parts + adj_parts)});")
    return output


def _deterministic_reference_origin(var):
    """Return the root argument and field path for a tracked array reference."""
    root_label = getattr(var, "deterministic_ref_root_label", None)
    if root_label is None:
        return None
    return root_label, tuple(getattr(var, "deterministic_ref_attr_path", ()))


def _deterministic_array_expr(adj, root_label, attr_path, adjoint=False):
    """Build a generated C++ expression for a direct or struct-field array."""
    root = None
    for arg in adj.args:
        if arg.label == root_label:
            root = arg
            break

    if root is None:
        return None

    expr = root.emit_adj() if adjoint else root.emit()
    for attr in attr_path:
        expr = f"{expr}.{attr}"
    return expr


def _deterministic_target_info(var):
    """Return ``(root_arg, attr_path, array_type, adjoint)`` for a deterministic target."""
    from warp._src.codegen import is_reference, strip_reference  # noqa: PLC0415

    var_type = getattr(var, "type", None)
    if var_type is None:
        return None

    if getattr(var, "deterministic_adjoint_target", False):
        root_label = getattr(var, "deterministic_adjoint_root_label", None)
        if root_label is None:
            return None
        attr_path = tuple(getattr(var, "deterministic_ref_attr_path", ()))
        array_type = getattr(var, "deterministic_ref_array_type", strip_reference(var_type))
        return root_label, attr_path, array_type, True

    origin = _deterministic_reference_origin(var)
    if origin is not None:
        root_label, attr_path = origin
        array_type = getattr(var, "deterministic_ref_array_type", strip_reference(var_type))
        return root_label, attr_path, array_type, False

    if is_reference(var_type):
        return None

    return var.label, (), var_type, False


def _add_deterministic_array_store(adj, target, indices, rhs):
    """Emit ``array_store`` guarded so counter phase 0 has no side effects."""
    from warp._src.codegen import (  # noqa: PLC0415
        Reference,
        compute_type_str,
        get_arg_type,
        get_arg_value,
        strip_reference,
    )
    from warp._src.context import Function, builtin_functions  # noqa: PLC0415

    store_args_raw = (target, *indices, rhs)
    store_func = adj.resolve_func(
        builtin_functions["array_store"],
        tuple(get_arg_type(x) for x in store_args_raw),
        {},
        min_outputs=None,
    )
    bound_args = store_func.signature.bind(*store_args_raw)
    bound_arg_types = {k: get_arg_type(v) for k, v in bound_args.arguments.items()}
    bound_arg_values = {k: get_arg_value(v) for k, v in bound_args.arguments.items()}
    return_type = store_func.value_func(
        {k: strip_reference(v) for k, v in bound_arg_types.items()},
        bound_arg_values,
    )

    if store_func.dispatch_func is not None:
        func_args, template_args = store_func.dispatch_func(store_func.input_types, return_type, bound_args)
    else:
        func_args = tuple(bound_args.arguments.values())
        template_args = ()

    func_args = tuple(adj.register_var(x) for x in func_args)
    func_name = compute_type_str(store_func.native_func, template_args)
    use_initializer_list = store_func.initializer_list_func(bound_args, return_type)

    # Reuse normal array_store dispatch/loading so references, views, and
    # adjoint code match the non-deterministic path exactly.
    fwd_args = []
    for func_arg in func_args:
        loaded_arg = func_arg
        if not isinstance(func_arg, (Reference, Function)):
            loaded_arg = adj.load(func_arg)
        fwd_args.append(strip_reference(loaded_arg))

    adj.deterministic.mark_store_target(target)

    store_args = adj.format_forward_call_args(fwd_args, use_initializer_list)
    guarded_store_call = f"WP_DET_STORE_IF_ACTIVE(det_ctx, {store_args});"
    replay_store_call = f"{store_func.namespace}{func_name}({store_args});"
    adj.add_forward(guarded_store_call, replay=replay_store_call)

    if store_func.is_differentiable and not adj.type_contains_native_value(rhs.type):
        adj_args = tuple(strip_reference(x) for x in func_args)
        arg_str = adj.format_reverse_call_args(
            fwd_args,
            adj_args,
            [],
            use_initializer_list,
            has_output_args=False,
        )
        if arg_str is not None:
            adj.add_reverse(f"{store_func.namespace}adj_{func_name}({arg_str});")


def _deterministic_flat_index_expr(adj, target_expr, idx_loaded_list, func_key, divisor_ctype, *, wide: bool = False):
    """Element or scalar offset from ``ptr`` via ``strides``, widened to 64-bit before multiplying."""
    del adj

    ndim = len(idx_loaded_list)
    if ndim < 1 or ndim > 4:
        raise WarpDeterminismError(
            f"Deterministic mode cannot compile wp.{func_key}() with {ndim} array indices. Cause: transformed "
            "atomics currently support one- through four-dimensional indexing. Fix: flatten or reshape the array, "
            "or disable deterministic mode for this kernel.",
        )

    terms = " + ".join(
        f"(static_cast<wp::int64>((var_{idx_loaded_list[k]} < 0) ? (var_{idx_loaded_list[k]} + {target_expr}.shape[{k}]) : "
        f"var_{idx_loaded_list[k]}) * static_cast<wp::int64>({target_expr}.strides[{k}]))"
        for k in range(ndim)
    )
    wide_expr = f"(({terms}) / static_cast<wp::int64>(sizeof({divisor_ctype})))"
    if wide:
        return wide_expr
    return f"static_cast<int>({wide_expr})"


def _deterministic_bound_target(bound_var, extra_attr_path=()):
    """Map a formal target to the actual bound argument at a call site."""
    from warp._src.codegen import is_reference  # noqa: PLC0415

    bound_type = getattr(bound_var, "type", None)
    if bound_type is None:
        return None

    extra_attr_path = tuple(extra_attr_path)
    origin = _deterministic_reference_origin(bound_var)
    if origin is not None:
        root_label, attr_path = origin
        return root_label, attr_path + extra_attr_path

    if is_reference(bound_type):
        return None

    return bound_var.label, extra_attr_path


def _deterministic_map_target(target, bound_args):
    """Remap callee metadata targets into the caller's argument namespace."""
    from warp._src.codegen import strip_reference  # noqa: PLC0415

    attr_path = tuple(getattr(target, "attr_path", ()))
    actual = bound_args.get(target.array_var_label)
    if actual is None:
        return target.array_var_label, attr_path

    mapped = _deterministic_bound_target(strip_reference(actual), attr_path)
    if mapped is None:
        return target.array_var_label, attr_path

    return mapped


def _deterministic_find_target(targets, array_var_label, attr_path, *, adjoint=False):
    attr_path = tuple(attr_path)
    for target in targets:
        if (
            target.array_var_label == array_var_label
            and tuple(getattr(target, "attr_path", ())) == attr_path
            and bool(getattr(target, "adjoint", False)) == bool(adjoint)
        ):
            return target
    return None


def _reject_deterministic_target_access(meta, access_target, operation):
    """Reject a direct access to an existing deferred forward target."""
    targets = [target for target in (*meta.scatter_targets, *meta.counter_targets) if target.use_forward]
    if _deterministic_find_target(
        targets,
        access_target.array_var_label,
        access_target.attr_path,
        adjoint=access_target.adjoint,
    ):
        raise _direct_access_error(access_target.target_label, operation)


def _reject_seen_direct_access(meta, array_var_label, attr_path, adjoint, helper_label):
    """Reject a new deferred forward target that was already accessed directly."""
    if ArrayLoadTarget(array_var_label, attr_path, bool(adjoint)) in meta.load_targets_seen:
        raise _direct_access_error(helper_label, "read directly")
    if ArrayStoreTarget(array_var_label, attr_path, bool(adjoint)) in meta.store_targets_seen:
        raise _direct_access_error(helper_label, "written directly")


def _reject_side_effect_atomic_target(meta, target):
    """Reject an ordinary atomic operation on a deferred forward target."""
    if _deterministic_find_target(
        meta.counter_targets, target.array_var_label, target.attr_path, adjoint=target.adjoint
    ):
        raise _counter_side_effect_conflict_error(target.target_label)
    _reject_deterministic_target_access(meta, target, "updated by another atomic operation")


def _include_deterministic_call_meta(adj, meta, bound_args, *, include_replay_targets=True, backward_only=False):
    """Merge deterministic requirements from a called ``@wp.func`` into ``adj``.

    ``backward_only`` marks custom-adjoint metadata, whose accesses never run in
    a forward launch. Only its stores are kept, to order backward reductions.
    """
    if adj.det_meta is None or adj.det_registry is None or meta is None:
        return
    if (
        not meta.needs_deterministic
        and not meta.load_targets_seen
        and not meta.backward_store_targets
        and not meta.side_effect_atomic_targets
    ):
        return

    adj.det_meta.needs_context |= meta.needs_context

    def map_access(target_type, target):
        mapped_label, mapped_attr_path = _deterministic_map_target(target, bound_args)
        return target_type(mapped_label, tuple(mapped_attr_path), bool(getattr(target, "adjoint", False)))

    if not backward_only:
        if meta.consumed_side_effect_return and adj.det_meta.consumed_side_effect_return is None:
            adj.det_meta.consumed_side_effect_return = meta.consumed_side_effect_return
            adj.det_meta.consumed_side_effect_lineno = adj.lineno  # The helper call site.
        for target in meta.load_targets_seen:
            mapped_target = map_access(ArrayLoadTarget, target)
            _reject_deterministic_target_access(adj.det_meta, mapped_target, "read directly")
            adj.det_meta.load_targets_seen.add(mapped_target)

        for target in meta.store_targets_seen:
            mapped_target = map_access(ArrayStoreTarget, target)
            _reject_deterministic_target_access(adj.det_meta, mapped_target, "written directly")
            adj.det_meta.store_targets_seen.add(mapped_target)

    backward_stores = meta.backward_store_targets if backward_only else meta.backward_store_targets_seen
    adj.det_meta.backward_store_targets_seen.update(map_access(ArrayStoreTarget, target) for target in backward_stores)

    for target, count in meta.scatter_records_per_thread.items():
        mapped_label, mapped_attr_path = _deterministic_map_target(target, bound_args)
        mapped_target = get_or_create_scatter_target(
            adj.det_registry,
            adj.det_meta,
            mapped_label,
            target.value_dtype,
            target.value_ctype,
            target.scalar_dtype,
            target.reduce_op,
            attr_path=mapped_attr_path,
            adjoint=getattr(target, "adjoint", False),
            use_forward=getattr(target, "use_forward", True),
            use_backward=getattr(target, "use_backward", False),
            has_component_slot_scatter=getattr(target, "has_component_slot_scatter", False),
        )
        adj.det_meta.scatter_records_per_thread[mapped_target] += count - 1

    for target, count in meta.counter_records_per_thread.items():
        mapped_label, mapped_attr_path = _deterministic_map_target(target, bound_args)
        side_effect_target = SideEffectAtomicTarget(
            mapped_label, tuple(mapped_attr_path), bool(getattr(target, "adjoint", False))
        )
        if side_effect_target in adj.det_meta.side_effect_atomic_targets:
            raise _counter_side_effect_conflict_error(side_effect_target.target_label)
        mapped_target = get_or_create_counter_target(
            adj.det_registry,
            adj.det_meta,
            mapped_label,
            target.value_ctype,
            attr_path=mapped_attr_path,
            adjoint=getattr(target, "adjoint", False),
            use_forward=getattr(target, "use_forward", True),
            use_backward=getattr(target, "use_backward", False),
        )
        adj.det_meta.counter_records_per_thread[mapped_target] += count - 1
        if include_replay_targets and target in meta.counter_replay_targets:
            adj.det_meta.counter_replay_targets.add(mapped_target)

    if backward_only:
        return

    for target in meta.side_effect_atomic_targets:
        mapped_label, mapped_attr_path = _deterministic_map_target(target, bound_args)
        mapped_target = SideEffectAtomicTarget(
            mapped_label, tuple(mapped_attr_path), bool(getattr(target, "adjoint", False))
        )
        _reject_side_effect_atomic_target(adj.det_meta, mapped_target)
        adj.det_meta.side_effect_atomic_targets.add(mapped_target)


def _cinit_expr(dtype):
    from warp._src.codegen import Var  # noqa: PLC0415

    if hasattr(dtype, "cinit"):
        return dtype.cinit(requires_grad=False)
    return f"{Var.type_to_ctype(dtype)}{{}}"


# ---------------------------------------------------------------------------
# Launch-time helpers
# ---------------------------------------------------------------------------


@dataclass
class CounterBuffer:
    """Temporary arrays for one deterministic consumed-return counter target."""

    keys: Any
    values: Any
    destinations: Any  # Phase-0 destinations by record ordinal; keys are reordered during the scan.
    prefixes: Any
    record_slots: Any
    phase0_cursors: Any  # Per-thread reservation counts from the counting pass.
    phase1_cursors: Any  # Per-thread reservation counts from the execution pass.
    count: Any
    capacity: int
    records_per_thread: int


@dataclass
class AccumBuffer:
    """Temporary superaccumulator arrays for one exact-accumulation target."""

    limbs: Any
    flags: Any
    num_scalars: int
    num_limbs: int


# Maximum total device bytes retained per Stream object in the superaccumulator
# free-list pool (counting retained pooled bytes only; no eviction policy).
# Entries exceeding this cap are dropped after enqueuing finalization and
# returned to the CUDA allocator immediately.
_DET_ACCUM_POOL_MAX_BYTES = 256 * 1024 * 1024
_det_accum_pool_lock = threading.RLock()
_det_pending_frees: list[tuple[Any, Any, list[Any]]] = []


class _CudaEventHandle:
    """Refcounted non-timing CUevent wrapper for stream-ordered deterministic scratch teardown."""

    __slots__ = ("context", "handle")

    def __init__(self, context, handle):
        self.context = context
        self.handle = handle

    def __del__(self):
        handle = self.handle
        if not handle:
            return
        self.handle = None
        try:
            from warp._src.context import runtime  # noqa: PLC0415

            if runtime is not None and getattr(runtime, "core", None) is not None:
                runtime.core.wp_cuda_event_destroy(handle)
        except (TypeError, AttributeError, ImportError):
            pass


def _accum_pool_entry_bytes(limbs, flags) -> int:
    """Return the device byte footprint of one pooled ``(limbs, flags)`` pair."""
    return int(limbs.size) * 8 + int(flags.size) * 4


def _acquire_accum_pool_entry(stream, needed_limbs: int, needed_flags: int):
    """Atomically pop the smallest pooled ``(limbs, flags)`` pair on ``stream`` that fits."""
    if stream is None:
        return None
    with _det_accum_pool_lock:
        pool = getattr(stream, "_det_accum_pool", None)
        if not pool:
            return None
        best_idx = -1
        best_bytes = -1
        for i, (limbs, flags) in enumerate(pool):
            if limbs.size >= needed_limbs and flags.size >= needed_flags:
                entry_bytes = _accum_pool_entry_bytes(limbs, flags)
                if best_idx < 0 or entry_bytes < best_bytes:
                    best_idx = i
                    best_bytes = entry_bytes
        if best_idx >= 0:
            return pool.pop(best_idx)
        return None


def _free_mempool_after_events(runtime, device, arr, event_handles) -> bool:
    """Free a ``CudaMempoolAllocator`` array ordered after ``event_handles``."""
    raw_handles = [ev.handle for ev in event_handles if ev is not None and ev.handle]
    if not raw_handles:
        return False
    c_events = (ctypes.c_void_p * len(raw_handles))(*raw_handles)
    with device.context_guard:
        freed = bool(runtime.core.wp_free_device_after_events(device.context, arr.ptr, c_events, len(raw_handles)))
    if freed:
        arr.deleter = None
        arr.ptr = None
    return freed


def _events_all_complete(runtime, event_handles) -> bool:
    """Return True if every CUDA event handle has completed on the device."""
    for ev in event_handles:
        if ev is None or not ev.handle:
            continue
        # CUDA_SUCCESS == 0; CUDA_ERROR_NOT_READY == 600.
        if runtime.core.wp_cuda_event_query(ev.handle) != 0:
            return False
    return True


def _retry_pending_frees(synchronized_device=None) -> None:
    """Retry deferred deterministic scratch frees.

    An entry is released once its event-ordered native free succeeds or its
    completion events have finished. ``synchronized_device`` names a device
    whose outstanding work has just been synchronized outside graph capture;
    that completes every entry on the device, including entries that have no
    completion event.
    """
    from warp._src.context import CudaMempoolAllocator, runtime  # noqa: PLC0415

    if runtime is None or getattr(runtime, "core", None) is None:
        return

    with _det_accum_pool_lock:
        if not _det_pending_frees:
            return
        pending = list(_det_pending_frees)
        _det_pending_frees.clear()

    still_pending = []
    for device, arr, event_handles in pending:
        if arr is None or not getattr(arr, "ptr", None) or getattr(arr, "deleter", None) is None:
            continue
        if synchronized_device is not None and device is synchronized_device:
            # No work that uses this scratch is still running, so dropping the
            # reference lets the allocator release it.
            continue
        is_cuda = device is not None and getattr(device, "is_cuda", False)
        if (
            is_cuda
            and isinstance(getattr(arr, "_allocator", None), CudaMempoolAllocator)
            and event_handles
            and _free_mempool_after_events(runtime, device, arr, event_handles)
        ):
            continue
        if event_handles and _events_all_complete(runtime, event_handles) and is_cuda and not runtime.captures:
            continue
        still_pending.append((device, arr, event_handles))

    if still_pending:
        with _det_accum_pool_lock:
            _det_pending_frees.extend(still_pending)


def _discard_accum_entries(device, stream, entries, *, ready_events=None) -> None:
    """Free discarded deterministic scratch without racing an active non-blocking stream."""
    if not entries:
        return

    from warp._src.context import CaptureMode, CudaMempoolAllocator, runtime  # noqa: PLC0415

    if runtime is None or getattr(runtime, "core", None) is None:
        return

    cuda_stream = getattr(stream, "cuda_stream", None) if stream is not None else None
    if device is None and stream is not None:
        device = getattr(stream, "device", None)

    events = [ev for ev in (ready_events or ()) if ev is not None and ev.handle]
    is_cuda = device is not None and getattr(device, "is_cuda", False)

    stream_capturing = False
    if cuda_stream and is_cuda and int(cuda_stream) != 1:
        with device.context_guard:
            stream_capturing = bool(runtime.core.wp_cuda_stream_is_capturing(cuda_stream))

    if not stream_capturing:
        _retry_pending_frees()

    needs_wait = False
    deferred_drop = []
    for limbs, flags in entries:
        for arr in (limbs, flags):
            if arr is None or not getattr(arr, "ptr", None):
                continue
            if (
                is_cuda
                and isinstance(getattr(arr, "_allocator", None), CudaMempoolAllocator)
                and getattr(arr, "deleter", None) is not None
            ):
                if cuda_stream and not stream_capturing:
                    with device.context_guard:
                        freed = bool(runtime.core.wp_free_device_on_stream(device.context, arr.ptr, cuda_stream))
                    if freed:
                        arr.deleter = None
                        arr.ptr = None
                        continue
                if events and _free_mempool_after_events(runtime, device, arr, events):
                    continue
                # Native stream-ordered / event-ordered free was rejected or unavailable;
                # preserve arr.ptr and arr.deleter so cleanup can be retried rather than leaked.
                needs_wait = True
                deferred_drop.append(arr)
            elif (cuda_stream or events) and getattr(arr, "deleter", None) is not None:
                needs_wait = True
                deferred_drop.append(arr)

    if not deferred_drop:
        return

    if needs_wait:
        if stream_capturing or not cuda_stream:
            can_drop_now = False
            if events and not stream_capturing and not runtime.captures:
                prev_mode = runtime.core.wp_cuda_thread_exchange_capture_mode(int(CaptureMode.RELAXED))
                try:
                    synced = True
                    with device.context_guard:
                        for ev in events:
                            if not runtime.core.wp_cuda_event_synchronize(ev.handle):
                                synced = False
                                break
                    can_drop_now = synced
                finally:
                    if prev_mode >= 0:
                        runtime.core.wp_cuda_thread_exchange_capture_mode(prev_mode)
            if not can_drop_now:
                with _det_accum_pool_lock:
                    for arr in deferred_drop:
                        _det_pending_frees.append((device, arr, list(events)))
                return
        else:
            with device.context_guard:
                synced = bool(runtime.core.wp_cuda_stream_synchronize(cuda_stream))
            if not synced:
                with _det_accum_pool_lock:
                    for arr in deferred_drop:
                        _det_pending_frees.append((device, arr, list(events)))
                return
    deferred_drop.clear()


def _release_scratch_after_device_sync(device, entries) -> None:
    """Release scratch whose in-flight consumers cannot be ordered by a stream or an event.

    Synchronizes the device when no graph capture is active; otherwise the
    arrays stay in ``_det_pending_frees`` until the device is next synchronized.
    """
    from warp._src.context import runtime  # noqa: PLC0415

    arrays = [
        arr
        for entry in entries
        for arr in entry
        if arr is not None and getattr(arr, "ptr", None) and getattr(arr, "deleter", None) is not None
    ]
    if not arrays or runtime is None or getattr(runtime, "core", None) is None:
        return

    if not runtime.captures and not device.is_capturing and runtime.core.wp_cuda_context_synchronize(device.context):
        return

    with _det_accum_pool_lock:
        _det_pending_frees.extend((device, arr, []) for arr in arrays)


def _drain_accum_pool(device, stream) -> None:
    """Drain and free all pooled superaccumulator buffers ordered on ``stream`` during stream teardown."""
    if stream is None:
        return
    with _det_accum_pool_lock:
        pool = getattr(stream, "_det_accum_pool", None)
        ready_event = getattr(stream, "_det_accum_ready_event", None)
        if hasattr(stream, "_det_accum_ready_event"):
            stream._det_accum_ready_event = None
        if not pool:
            return
        entries = list(pool)
        pool.clear()
    ready_events = [ready_event] if ready_event is not None else None
    _discard_accum_entries(device, stream, entries, ready_events=ready_events)


def _iter_deterministic_arrays(refs):
    """Yield every device array retained directly or inside scatter/counter containers."""
    for item in refs:
        if item is None:
            continue
        if isinstance(item, CounterBuffer):
            for arr in (
                item.keys,
                item.values,
                item.destinations,
                item.prefixes,
                item.record_slots,
                item.phase0_cursors,
                item.phase1_cursors,
                item.count,
            ):
                if arr is not None:
                    yield arr
        elif isinstance(item, tuple):
            for elem in item:
                if getattr(elem, "ptr", None):
                    yield elem
        elif getattr(item, "ptr", None):
            yield item


def _record_graph_replay_stream(graph, stream) -> None:
    """Record the replay stream and a completion event for deterministic graph scratch teardown."""
    from warp._src.context import runtime  # noqa: PLC0415

    if runtime is None or getattr(runtime, "core", None) is None:
        return

    # ``cuda_stream`` is ``None`` for the CUDA legacy default stream (``device.null_stream``).
    # It is a replay stream like any other and is tracked under key 0.
    cuda_stream = getattr(stream, "cuda_stream", None)
    stream_key = int(cuda_stream) if cuda_stream else 0
    prev_ref = graph._deterministic_replay_streams.get(stream_key)
    if prev_ref is not None and prev_ref() is not stream:
        old_ev = graph._deterministic_replay_events.pop(stream_key, None)
        if old_ev is not None and old_ev.handle:
            graph._deterministic_retired_replay_events.append(old_ev)
        # Prune already-completed retired events to keep bookkeeping bounded.
        graph._deterministic_retired_replay_events = [
            retired
            for retired in graph._deterministic_retired_replay_events
            if retired.handle and runtime.core.wp_cuda_event_query(retired.handle) != 0
        ]

    graph._deterministic_replay_streams[stream_key] = weakref.ref(stream)
    ev = graph._deterministic_replay_events.get(stream_key)
    if ev is None or not ev.handle:
        raw_ev = runtime.core.wp_cuda_event_create(graph.device.context, 0x2)  # CU_EVENT_DISABLE_TIMING
        ev = _CudaEventHandle(graph.device.context, raw_ev) if raw_ev else None
    recorded = False
    if ev is not None:
        with graph.device.context_guard:
            recorded = bool(runtime.core.wp_cuda_event_record(ev.handle, cuda_stream, False))
    if recorded:
        graph._deterministic_replay_events[stream_key] = ev
    else:
        # This replay has no completion event, so teardown cannot order a free after it.
        graph._deterministic_replay_untracked = True


def _release_graph_deterministic_buffers(graph) -> None:
    """Release deterministic scratch retained on ``graph`` ordered after its recorded replays."""
    refs = getattr(graph, "_deterministic_buffer_refs", None)
    if not refs:
        return

    replay_streams = getattr(graph, "_deterministic_replay_streams", None) or {}
    replay_events_map = getattr(graph, "_deterministic_replay_events", None) or {}
    retired_events = getattr(graph, "_deterministic_retired_replay_events", None) or []
    all_events = [ev for ev in (*replay_events_map.values(), *retired_events) if ev is not None and ev.handle]

    if not replay_streams and not all_events:
        # Never launched via wp.capture_launch (e.g. unlaunched or external=True graph).
        refs.clear()
        return

    entries = [(arr, None) for arr in _iter_deterministic_arrays(refs)]
    refs.clear()

    # A non-empty event list does not prove that every replay is covered: each
    # replay stream needs its own recorded completion event.
    replays_covered = not getattr(graph, "_deterministic_replay_untracked", False) and all(
        getattr(replay_events_map.get(stream_key), "handle", None) for stream_key in replay_streams
    )

    live_stream = None
    if len(replay_streams) == 1 and not retired_events:
        stream_ref = next(iter(replay_streams.values()))
        candidate = stream_ref()
        if candidate is not None and getattr(candidate, "cuda_stream", None):
            live_stream = candidate

    if entries:
        if not replays_covered:
            _release_scratch_after_device_sync(graph.device, entries)
        elif live_stream is not None and len(all_events) <= 1:
            _discard_accum_entries(graph.device, live_stream, entries, ready_events=all_events)
        else:
            _discard_accum_entries(graph.device, None, entries, ready_events=all_events)

    replay_streams.clear()
    replay_events_map.clear()
    retired_events.clear()


def _release_accum_pool_entries(stream, entries, device=None) -> None:
    """Return clean ``(limbs, flags)`` pairs to ``stream``'s pool within ``_DET_ACCUM_POOL_MAX_BYTES``."""
    if stream is None or not entries:
        return
    from warp._src.context import runtime  # noqa: PLC0415

    dev = device if device is not None else getattr(stream, "device", None)
    cuda_stream = getattr(stream, "cuda_stream", None)
    discarded = []
    with _det_accum_pool_lock:
        pool = getattr(stream, "_det_accum_pool", None)
        if pool is None:
            pool = []
            stream._det_accum_pool = pool
        retained_bytes = sum(_accum_pool_entry_bytes(limbs, flags) for limbs, flags in pool)
        retained_any = False
        for limbs, flags in entries:
            entry_bytes = _accum_pool_entry_bytes(limbs, flags)
            if retained_bytes + entry_bytes <= _DET_ACCUM_POOL_MAX_BYTES:
                pool.append((limbs, flags))
                retained_bytes += entry_bytes
                retained_any = True
            else:
                discarded.append((limbs, flags))
        if (
            retained_any
            and cuda_stream
            and dev is not None
            and getattr(dev, "is_cuda", False)
            and runtime is not None
            and getattr(runtime, "core", None) is not None
        ):
            ev = getattr(stream, "_det_accum_ready_event", None)
            if ev is None or not ev.handle:
                raw_ev = runtime.core.wp_cuda_event_create(dev.context, 0x2)  # CU_EVENT_DISABLE_TIMING
                ev = _CudaEventHandle(dev.context, raw_ev) if raw_ev else None
            recorded = False
            if ev is not None:
                with dev.context_guard:
                    recorded = bool(runtime.core.wp_cuda_event_record(ev.handle, cuda_stream, False))
            # An event that was not recorded says nothing about the finalizer just enqueued,
            # so teardown must not use it to order a free.
            stream._det_accum_ready_event = ev if recorded else None
    if discarded:
        _discard_accum_entries(dev, stream, discarded)
    else:
        _retry_pending_frees()


def allocate_accum_buffers(accum_targets, dest_arrays, device, stream, stream_is_capturing=False):
    """Acquire pre-zeroed scale-free superaccumulator buffers for each target.

    ``deterministic_accum_finalize_kernel`` clears every touched limb and flag
    entry in place, so buffers remain zeroed after each launch or graph replay:

    - During CUDA graph capture, fresh zeroed buffers are allocated once on the
      non-capturing allocation stream and retained by the graph, so no memset
      nodes are recorded in the captured graph.
    - During eager execution, buffers are popped from ``stream._det_accum_pool``
      before launch (choosing the smallest pooled pair that fits) and returned
      only after enqueuing finalization without error and while total retained
      pooled bytes on ``stream`` stay within ``_DET_ACCUM_POOL_MAX_BYTES``.
      Entries exceeding the pool cap are freed ordered on ``stream``.

    Returns ``(buffers, acquired_entries)`` where ``acquired_entries`` lists the
    eager ``(limbs, flags)`` pairs owned by this launch for post-finalize return.
    """
    import warp  # noqa: PLC0415

    use_pool = not stream_is_capturing and stream is not None
    buffers: list[AccumBuffer | None] = []
    acquired: list[tuple[Any, Any]] = []
    try:
        for target, dest_arr in zip(accum_targets, dest_arrays, strict=True):
            if dest_arr is None:
                buffers.append(None)
                continue

            components = getattr(target.value_dtype, "_length_", 1)
            num_scalars = _det_dest_size_scalars(
                dest_arr, target.scalar_dtype, components, target_label=target.target_label
            )
            if num_scalars <= 0:
                buffers.append(None)
                continue

            if num_scalars > DETERMINISTIC_SCATTER_MAX_CAPACITY:
                raise WarpDeterminismError(
                    f"Deterministic mode cannot allocate superaccumulator storage for array {target.target_label!r}. "
                    f"Cause: this output needs {num_scalars} scalar accumulators, but Warp supports at most "
                    f"{DETERMINISTIC_SCATTER_MAX_CAPACITY}. Fix: reduce the output array size or use another "
                    "deterministic mode.",
                )

            num_limbs = _accum_num_limbs_for_scalar_dtype(target.scalar_dtype)
            if num_limbs is None:
                raise _internal_error(
                    "allocating deterministic superaccumulator storage",
                    f"array {target.target_label!r} uses unsupported scalar type {target.scalar_dtype!r}",
                )

            needed_limbs = num_scalars * num_limbs
            needed_flags = num_scalars
            pooled = _acquire_accum_pool_entry(stream, needed_limbs, needed_flags) if use_pool else None
            if pooled is not None:
                limbs, flags = pooled
            elif use_pool:
                partial_limbs = None
                partial_flags = None
                try:
                    with warp.ScopedStream(stream, sync_enter=False):
                        # 2D SoA shape keeps each axis within Warp's signed 32-bit shape limit.
                        # Track each partial allocation immediately so any failure frees it
                        # stream-ordered after its queued memset rather than on the legacy stream.
                        partial_limbs = warp.empty(shape=(num_limbs, num_scalars), dtype=warp.uint64, device=device)
                        partial_limbs.zero_()
                        partial_flags = warp.empty(shape=(num_scalars,), dtype=warp.uint32, device=device)
                        partial_flags.zero_()
                    limbs = partial_limbs
                    flags = partial_flags
                    partial_limbs = None
                    partial_flags = None
                except BaseException:
                    if partial_limbs is not None or partial_flags is not None:
                        _discard_accum_entries(device, stream, [(partial_limbs, partial_flags)])
                    raise
            else:
                # Inside det_buffer_allocation_scope for graph capture: allocates and
                # zeroes once on the dedicated allocation stream before capture resumes.
                limbs = warp.zeros(shape=(num_limbs, num_scalars), dtype=warp.uint64, device=device)
                flags = warp.zeros(shape=(num_scalars,), dtype=warp.uint32, device=device)

            if use_pool:
                acquired.append((limbs, flags))

            buffers.append(
                AccumBuffer(
                    limbs=limbs,
                    flags=flags,
                    num_scalars=num_scalars,
                    num_limbs=num_limbs,
                )
            )
    except BaseException:
        # Allocation failed before any kernel launched, so completed pairs are still clean.
        if acquired:
            _release_accum_pool_entries(stream, acquired, device=device)
        raise

    return buffers, acquired


def run_accum_finalize(runtime, accum_targets, accum_buffers, dest_arrays, stream=None):
    """Finalize exact multi-limb superaccumulators into their destination arrays."""
    cuda_stream = stream.cuda_stream if stream is not None else None
    for target, accum_buf, dest_arr in zip(accum_targets, accum_buffers, dest_arrays, strict=True):
        if accum_buf is None or dest_arr is None or accum_buf.num_scalars <= 0:
            continue

        try:
            scalar_type_id = warp_scalar_type_to_id(target.scalar_dtype)
        except ValueError as e:
            raise _internal_error(
                "finalizing deterministic superaccumulator updates",
                f"array {target.target_label!r} uses unsupported scalar type {target.scalar_dtype!r}",
            ) from e

        if not runtime.core.wp_deterministic_accum_finalize_device(
            accum_buf.limbs.ptr,
            accum_buf.flags.ptr,
            accum_buf.num_scalars,
            accum_buf.num_limbs,
            dest_arr.ptr,
            scalar_type_id,
            cuda_stream,
        ):
            raise RuntimeError(f"Failed to finalize deterministic superaccumulator for array {target.target_label!r}.")


def allocate_scatter_buffers(scatter_targets, meta, dim_size, device, max_records=0, initialize_unused=False):
    """Allocate buffers for atomics reduced after the kernel finishes.

    Returns a list of ``(keys, values, counter, capacity)`` tuples, one per
    scatter target in ``scatter_targets``.
    """
    import warp  # noqa: PLC0415

    buffers = []
    for target in scatter_targets:
        records_per_thread = max(meta.scatter_records_per_thread.get(target, 0), max_records)
        capacity = max(dim_size * records_per_thread, 1024)
        if capacity > DETERMINISTIC_SCATTER_MAX_CAPACITY:
            raise WarpDeterminismError(
                f"Deterministic mode cannot allocate temporary storage for array {target.target_label!r}. Cause: "
                f"this launch needs {capacity} atomic-update slots, but Warp supports at most "
                f"{DETERMINISTIC_SCATTER_MAX_CAPACITY}. Fix: reduce the launch size or "
                "deterministic_max_records.",
            )
        if initialize_unused:
            keys = warp.full(shape=(capacity,), value=-1, dtype=warp.int64, device=device)
            values = warp.zeros(shape=(capacity,), dtype=target.value_dtype, device=device)
        else:
            keys = warp.empty(shape=(capacity,), dtype=warp.int64, device=device)
            values = warp.empty(shape=(capacity,), dtype=target.value_dtype, device=device)
        counter = warp.zeros(shape=(1,), dtype=warp.int32, device=device)
        buffers.append((keys, values, counter, capacity))
    return buffers


def get_scatter_record_count(scatter_buffer, stream_is_capturing=False):
    """Return the number of scatter records that should be sorted.

    Outside CUDA graph capture, the emitted-record counter can be read back
    after the scatter kernel completes, so the postpass only needs to sort the
    valid prefix of the buffer. During capture, host readbacks are illegal, so
    replay still sorts the full sentinel-initialized capacity.
    """
    _keys, _values, counter, capacity = scatter_buffer
    if stream_is_capturing:
        return capacity

    emitted_count = int(counter.numpy()[0])
    if emitted_count < 0:
        return capacity
    return min(emitted_count, capacity)


def get_counter_record_count(counter_buffer, stream_is_capturing=False):
    """Return the number of counter records that should be sorted/scanned."""
    if stream_is_capturing:
        return counter_buffer.capacity

    emitted_count = int(counter_buffer.count.numpy()[0])
    if emitted_count < 0:
        return counter_buffer.capacity
    return min(emitted_count, counter_buffer.capacity)


def allocate_counter_state_buffers(runtime, counter_arrays, device, stream, stream_is_capturing=False):
    """Snapshot raw counter spans and allocate delayed writeback totals."""
    import warp  # noqa: PLC0415

    buffers = []
    element_size = type_size_in_bytes(warp.int32)

    for counter_arr in counter_arrays:
        if counter_arr is None:
            buffers.append((None, None, 0))
            continue

        counter_size_elements = _det_dest_size_elements(counter_arr)
        if counter_size_elements <= 0:
            buffers.append((None, None, 0))
            continue

        with det_buffer_allocation_scope(device, stream_is_capturing):
            bases = warp.empty(shape=(counter_size_elements,), dtype=warp.int32, device=device)
            totals = warp.empty(shape=(counter_size_elements,), dtype=warp.int32, device=device)
        bytes_to_copy = counter_size_elements * element_size
        if not runtime.core.wp_memcpy_d2d(
            device.context, bases.ptr, counter_arr.ptr, bytes_to_copy, stream.cuda_stream
        ):
            raise WarpDeterminismError(
                "Internal Warp error while preparing deterministic slot assignment. Cause: copying the initial "
                f"counter values failed: {runtime.get_error_string()}. Fix: retry after checking the CUDA error; "
                "if the error remains, report it as a Warp bug.",
            )

        buffers.append((bases, totals, counter_size_elements))

    return buffers


def allocate_counter_buffers(counter_targets, meta, dim_size, device, max_records=0, initialize_unused=False):
    """Allocate record buffers for deterministic consumed-return counters."""
    import warp  # noqa: PLC0415

    buffers = []
    for target in counter_targets:
        records_per_thread = max(meta.counter_records_per_thread.get(target, 0), max_records, 1)
        capacity = dim_size * records_per_thread
        if capacity > DETERMINISTIC_SCATTER_MAX_CAPACITY:
            raise WarpDeterminismError(
                f"Deterministic mode cannot allocate temporary storage for array {target.target_label!r}. Cause: "
                f"this launch needs {capacity} atomic-call slots, but Warp supports at most "
                f"{DETERMINISTIC_SCATTER_MAX_CAPACITY}. Fix: reduce the launch size or "
                "deterministic_max_records.",
            )
        if initialize_unused:
            keys = warp.full(shape=(capacity,), value=-1, dtype=warp.int64, device=device)
            values = warp.zeros(shape=(capacity,), dtype=warp.int32, device=device)
        else:
            keys = warp.empty(shape=(capacity,), dtype=warp.int64, device=device)
            values = warp.empty(shape=(capacity,), dtype=warp.int32, device=device)
        destinations = warp.empty(shape=(capacity,), dtype=warp.int32, device=device)
        prefixes = warp.empty(shape=(capacity,), dtype=warp.int32, device=device)
        record_slots = warp.full(shape=(capacity,), value=-1, dtype=warp.int32, device=device)
        # Separate cursors allow one linear validation kernel after replay instead of
        # adding another contended global atomic to every counter reservation.
        phase0_cursors = warp.zeros(shape=(dim_size,), dtype=warp.int32, device=device)
        phase1_cursors = warp.zeros(shape=(dim_size,), dtype=warp.int32, device=device)
        count = warp.zeros(shape=(1,), dtype=warp.int32, device=device)
        buffers.append(
            CounterBuffer(
                keys=keys,
                values=values,
                destinations=destinations,
                prefixes=prefixes,
                record_slots=record_slots,
                phase0_cursors=phase0_cursors,
                phase1_cursors=phase1_cursors,
                count=count,
                capacity=capacity,
                records_per_thread=records_per_thread,
            )
        )
    return buffers


def run_sort_reduce(
    runtime,
    scatter_targets,
    scatter_buffers,
    dest_arrays,
    device,
    determinism_mode,
    record_counts=None,
    stream_is_capturing=False,
):
    """Execute post-kernel sort-reduce for all scatter targets."""
    import warp  # noqa: PLC0415

    workspaces = []
    # EXACT_ACCUM fallback targets (float64, min/max) use GPU_TO_GPU semantics
    # so mixed kernels preserve cross-architecture determinism.
    effective_mode = (
        DeterministicMode.GPU_TO_GPU if determinism_mode == DeterministicMode.EXACT_ACCUM else determinism_mode
    )
    determinism_mode_id = int(effective_mode)

    for i, target in enumerate(scatter_targets):
        keys, values, _counter, capacity = scatter_buffers[i]
        record_count = capacity if record_counts is None else record_counts[i]
        dest_arr = dest_arrays[i]

        # Optional route-specific outputs may be passed as ``None``. Their
        # guarded kernel paths must remain inactive, so there is no destination
        # buffer to reduce into.
        if dest_arr is None:
            continue
        if record_count <= 0:
            continue

        try:
            scalar_type_id = warp_scalar_type_to_id(target.scalar_dtype)
        except ValueError as e:
            raise _internal_error(
                "applying deterministic atomic updates",
                f"array {target.target_label!r} uses unsupported value type {target.value_ctype!r}",
            ) from e

        components = getattr(target.value_dtype, "_length_", 1)
        workspace_size = runtime.core.wp_deterministic_sort_reduce_workspace_size(
            record_count,
            target.reduce_op,
            scalar_type_id,
            components,
            determinism_mode_id,
        )
        with det_buffer_allocation_scope(device, stream_is_capturing):
            workspace = warp.empty(shape=(workspace_size,), dtype=warp.uint8, device=device)
        workspaces.append(workspace)

        dest_size_elements = _det_dest_size_elements(dest_arr)
        runtime.core.wp_deterministic_sort_reduce_device(
            keys.ptr,
            values.ptr,
            record_count,
            dest_arr.ptr,
            dest_size_elements,
            target.reduce_op,
            scalar_type_id,
            components,
            determinism_mode_id,
            workspace.ptr,
            workspace_size,
        )

    return workspaces


def run_counter_scan(
    runtime,
    counter_buffers,
    counter_arrays,
    counter_state_buffers,
    device,
    record_counts=None,
    stream_is_capturing=False,
):
    """Compute deterministic consumed-return prefixes for counter records."""
    import warp  # noqa: PLC0415

    workspaces = []

    for i, counter_buffer in enumerate(counter_buffers):
        counter_arr = counter_arrays[i]
        counter_bases, counter_totals, counter_size_elements = counter_state_buffers[i]
        record_count = counter_buffer.capacity if record_counts is None else record_counts[i]

        if counter_arr is None:
            continue
        if counter_bases is None or counter_totals is None:
            continue
        if record_count <= 0:
            continue

        workspace_size = runtime.core.wp_deterministic_counter_scan_workspace_size(record_count)
        with det_buffer_allocation_scope(device, stream_is_capturing):
            workspace = warp.empty(shape=(workspace_size,), dtype=warp.uint8, device=device)
        workspaces.append(workspace)

        runtime.core.wp_deterministic_counter_scan_device(
            counter_buffer.keys.ptr,
            counter_buffer.values.ptr,
            record_count,
            counter_buffer.prefixes.ptr,
            counter_bases.ptr,
            counter_totals.ptr,
            counter_size_elements,
            workspace.ptr,
            workspace_size,
        )

    return workspaces


def run_counter_replay_validation(runtime, counter_buffers, dim_size, error_buffer, debug):
    """Flag counter reservation sequences that changed between deterministic passes."""
    for counter_buffer in counter_buffers:
        runtime.core.wp_deterministic_counter_validate_replay_device(
            counter_buffer.phase0_cursors.ptr,
            counter_buffer.phase1_cursors.ptr,
            dim_size,
            error_buffer.ptr,
            debug,
        )


def run_counter_writeback(runtime, counter_buffers, counter_arrays, counter_state_buffers, record_counts=None):
    """Publish deterministic counter totals after phase 1 replay."""
    for i, counter_buffer in enumerate(counter_buffers):
        counter_arr = counter_arrays[i]
        _counter_bases, counter_totals, counter_size_elements = counter_state_buffers[i]
        record_count = counter_buffer.capacity if record_counts is None else record_counts[i]

        if counter_arr is None or counter_totals is None:
            continue
        if record_count <= 0:
            continue

        runtime.core.wp_deterministic_counter_writeback_device(
            counter_buffer.keys.ptr,
            record_count,
            counter_totals.ptr,
            counter_arr.ptr,
            counter_size_elements,
        )


_DeterministicLaunchClass = None


def _deterministic_launch_class():
    global _DeterministicLaunchClass
    if _DeterministicLaunchClass is not None:
        return _DeterministicLaunchClass

    from warp._src.context import Launch  # noqa: PLC0415

    class DeterministicLaunch(Launch):
        """Recorded launch wrapper that replays through the deterministic launcher."""

        def __init__(
            self,
            kernel,
            device: Device,
            det_meta,
            fwd_args: Sequence[Any],
            adj_args: Sequence[Any] | None = None,
            hooks: KernelHooks | None = None,
            params: Sequence[Any] | None = None,
            bounds: launch_bounds_t | None = None,
            max_blocks: int = 0,
            block_dim: int = 256,
            adjoint: bool = False,
        ):
            super().__init__(
                kernel=kernel,
                device=device,
                hooks=hooks,
                params=params,
                params_addr=None,
                bounds=bounds,
                max_blocks=max_blocks,
                block_dim=block_dim,
                adjoint=adjoint,
            )
            self.det_meta = det_meta
            self.fwd_args = list(fwd_args)
            self.adj_args = list(adj_args) if adj_args is not None else []

        def _is_deterministic_target_arg(self, index: int) -> bool:
            if index < 0 or index >= len(self.kernel.adj.args):
                return False

            arg_label = self.kernel.adj.args[index].label
            targets = (
                *self.det_meta.scatter_targets,
                *self.det_meta.counter_targets,
                *self.det_meta.load_targets_seen,
                *self.det_meta.backward_store_targets,
                *self.det_meta.side_effect_atomic_targets,
            )
            return any(target.array_var_label == arg_label for target in targets)

        def set_param_at_index(self, index: int, value: Any, adjoint: bool = False):
            super().set_param_at_index(index, value, adjoint)
            if adjoint and index < len(self.adj_args):
                self.adj_args[index] = value
            elif not adjoint and index < len(self.fwd_args):
                self.fwd_args[index] = value

        def set_param_at_index_from_ctype(
            self, index: int, value: ctypes.Structure | int | float, adjoint: bool = False
        ):
            if self._is_deterministic_target_arg(index):
                arg_label = self.kernel.adj.args[index].label
                raise WarpDeterminismError(
                    f"Cannot update argument {arg_label!r} of deterministic kernel {self.kernel.key!r} from a raw "
                    "ctypes value. Cause: Warp needs the Python array or struct object to validate memory overlap. "
                    "Fix: call set_param_at_index() with a Warp array or struct object.",
                )

            super().set_param_at_index_from_ctype(index, value, adjoint)
            if adjoint and index < len(self.adj_args):
                self.adj_args[index] = value
            elif not adjoint and index < len(self.fwd_args):
                self.fwd_args[index] = value

        def launch(self, stream: Stream | None = None) -> None:
            if stream is None:
                stream = self.device.stream

            launch_deterministic(
                self.kernel,
                self.hooks,
                self.params,
                self.bounds,
                self.device,
                stream,
                self.max_blocks,
                self.block_dim,
                self.det_meta,
                self.fwd_args,
                adj_args=self.adj_args,
                adjoint=self.adjoint,
                module_exec=self.module_exec,
            )

    DeterministicLaunch.__module__ = __name__
    _DeterministicLaunchClass = DeterministicLaunch
    return DeterministicLaunch


def create_deterministic_launch(*args, **kwargs):
    return _deterministic_launch_class()(*args, **kwargs)


def _same_stride_views_overlap(array_a, array_b, max_candidates=4096):
    """Decide overlap exactly for views with equal positive strides, such as blocks of one matrix.

    Elements ``i`` of ``array_a`` and ``j`` of ``array_b`` share bytes when
    ``sum(strides * (i - j))`` lies strictly between ``delta - size_a`` and ``delta + size_b``,
    where ``delta = array_b.ptr - array_a.ptr``. Search the index differences from the largest
    stride down, pruning by what the remaining dimensions can reach. Return ``None`` if undecided.
    """
    strides = tuple(int(stride) for stride in array_a.strides)
    if strides != tuple(int(stride) for stride in array_b.strides) or min(strides) <= 0:
        return None

    dims = sorted(zip(strides, array_a.shape, array_b.shape, strict=True), reverse=True)
    delta = int(array_b.ptr) - int(array_a.ptr)
    pending = [(0, delta - type_size_in_bytes(array_a.dtype), delta + type_size_in_bytes(array_b.dtype))]
    candidates = 0
    while pending:
        k, lo, hi = pending.pop()
        if k == len(dims):
            if lo < 0 < hi:
                return True
            continue
        stride, size_a, size_b = dims[k]
        reach_up = sum(s * (n_a - 1) for s, n_a, _ in dims[k + 1 :])
        reach_down = sum(s * (n_b - 1) for s, _, n_b in dims[k + 1 :])
        first = max(-(size_b - 1), (lo - reach_up) // stride + 1)
        last = min(size_a - 1, -((-hi - reach_down) // stride) - 1)
        candidates += max(0, last - first + 1)
        if candidates > max_candidates:
            return None
        pending.extend((k + 1, lo - stride * d, hi - stride * d) for d in range(first, last + 1))
    return False


def _deterministic_arrays_overlap(array_a, array_b):
    """Return whether two arrays may refer to any of the same device memory."""
    # An indexed array can reach any element of its underlying array.
    array_a, array_b = (arr.data if isinstance(arr, indexedarray) else arr for arr in (array_a, array_b))
    if getattr(array_a, "device", None) != getattr(array_b, "device", None):
        return False

    interval_a = _det_array_byte_bounds(array_a)
    interval_b = _det_array_byte_bounds(array_b)
    if interval_a is None or interval_b is None:
        return False

    if not (interval_a[0] < interval_b[1] and interval_b[0] < interval_a[1]):
        return False

    same_stride_overlap = _same_stride_views_overlap(array_a, array_b)
    if same_stride_overlap is not None:
        return same_stride_overlap

    # Overlapping enclosing intervals do not imply that interleaved views touch
    # the same elements. Prove common strided layouts disjoint by comparing the
    # byte-address residue classes each array can reach. Fall back to the
    # conservative interval result when the residue classes overlap.
    stride_gcd = 0
    for stride in (*array_a.strides, *array_b.strides):
        stride_gcd = math.gcd(stride_gcd, abs(int(stride)))

    if stride_gcd:
        element_size_a = type_size_in_bytes(array_a.dtype)
        element_size_b = type_size_in_bytes(array_b.dtype)
        if element_size_a < stride_gcd and element_size_b < stride_gcd:
            residues_a = {(int(array_a.ptr) + offset) % stride_gcd for offset in range(element_size_a)}
            residues_b = {(int(array_b.ptr) + offset) % stride_gcd for offset in range(element_size_b)}
            if residues_a.isdisjoint(residues_b):
                return False

    return True


def _validate_nonoverlapping_deterministic_targets(kernel_key, target_arrays):
    """Reject separate deterministic helpers backed by overlapping storage."""
    for i, (target_a, array_a) in enumerate(target_arrays):
        for target_b, array_b in target_arrays[i + 1 :]:
            if _deterministic_arrays_overlap(array_a, array_b):
                raise WarpDeterminismError(
                    f"Deterministic mode cannot run kernel {kernel_key!r}. Cause: arguments "
                    f"{target_a.target_label!r} and {target_b.target_label!r} overlap in memory, but both receive "
                    "deterministic atomic updates. Fix: pass non-overlapping arrays, or perform all updates to this "
                    "memory through one kernel argument.",
                )


def _validate_deterministic_target_access_aliases(kernel_key, target_arrays, access_arrays):
    """Reject an atomic target aliased through a directly accessed argument."""
    for atomic_target, atomic_array in target_arrays:
        for access_target, access_array, operation in access_arrays:
            if not _deterministic_arrays_overlap(atomic_array, access_array):
                continue

            raise WarpDeterminismError(
                f"Deterministic mode cannot run kernel {kernel_key!r}. Cause: argument "
                f"{atomic_target.target_label!r} receives deterministic atomic updates, but it overlaps argument "
                f"{access_target.target_label!r}, which is {operation} by the kernel. Warp would change the "
                "operation order. Fix: pass non-overlapping arrays, or split the direct access and atomic update "
                "into separate kernel launches.",
            )


def launch_deterministic(
    kernel,
    hooks,
    user_params,
    bounds,
    device,
    stream,
    max_blocks,
    block_dim,
    det_meta,
    fwd_args,
    *,
    adj_args=None,
    adjoint=False,
    module_exec=None,
):
    """Orchestrate a deterministic kernel launch with scatter-sort-reduce, superaccumulator, and/or two-pass execution.

    This is called from launch() when deterministic mode is active and the
    kernel has atomic operations that require deterministic treatment.
    Scatter/reduce atomics use one kernel pass plus sort-reduce; ``EXACT_ACCUM``
    floating-point additions accumulate directly into multi-limb integer
    superaccumulators finalized after the kernel; consumed-return counter atomics
    add a counting pass.
    """
    import warp  # noqa: PLC0415
    from warp._src import context as warp_context  # noqa: PLC0415
    from warp._src.context import (  # noqa: PLC0415
        _build_cuda_kernel_params,
        _raise_cuda_launch_error,
        det_accum_buf_t,
        det_counter_buf_t,
        det_scatter_buf_t,
    )

    runtime = warp_context.runtime

    launch_kind = "backward" if adjoint else "forward"

    launch_hook = None if hooks is None else (hooks.backward if adjoint else hooks.forward)
    if launch_hook is None:
        raise RuntimeError(
            f"Failed to find {launch_kind} kernel '{kernel.key}' from module '{kernel.module.name}' for device '{device}'"
        )
    shared_memory_bytes = hooks.backward_smem_bytes if adjoint else hooks.forward_smem_bytes

    if runtime._apic_capture is not None:
        raise WarpDeterminismError(
            f"Deterministic mode cannot serialize kernel {kernel.key!r} with APIC. Cause: APIC does not preserve "
            "the temporary work needed for deterministic atomic updates. Fix: capture with apic=False, or disable "
            "deterministic mode for this kernel.",
        )

    adj_args = [] if adj_args is None else list(adj_args)

    def resolve_det_target_array(target):
        resolved = None
        for j, arg in enumerate(kernel.adj.args):
            if arg.label == target.array_var_label:
                if getattr(target, "adjoint", False):
                    resolved = adj_args[j] if j < len(adj_args) else None
                else:
                    resolved = fwd_args[j]
                break

        if resolved is None:
            if not getattr(target, "adjoint", False):
                return None

            # Manual adjoint launches may rely on the forward array's embedded
            # grad pointer instead of passing an explicit adjoint array. The
            # deterministic post-pass needs the Python array object, so recover
            # the same fallback here when possible.
            primal = None
            for j, arg in enumerate(kernel.adj.args):
                if arg.label == target.array_var_label:
                    primal = fwd_args[j]
                    break
            for attr in getattr(target, "attr_path", ()):
                if primal is None or not hasattr(primal, attr):
                    primal = None
                    break
                primal = getattr(primal, attr)
            return getattr(primal, "grad", None)

        for attr in getattr(target, "attr_path", ()):
            if resolved is None:
                return None
            if not hasattr(resolved, attr):
                raise _internal_error(
                    f"launching deterministic kernel {kernel.key!r}",
                    f"array {target.target_label!r} could not be read from {type(resolved).__name__}",
                )
            resolved = getattr(resolved, attr)

        if getattr(target, "adjoint", False) and resolved is None:
            primal = None
            for j, arg in enumerate(kernel.adj.args):
                if arg.label == target.array_var_label:
                    primal = fwd_args[j]
                    break
            for attr in getattr(target, "attr_path", ()):
                if primal is None or not hasattr(primal, attr):
                    primal = None
                    break
                primal = getattr(primal, attr)
            resolved = getattr(primal, "grad", None)

        return resolved

    def resolve_nonempty_det_target_array(target):
        array = resolve_det_target_array(target)
        if array is None:
            return None
        if not hasattr(array, "ptr"):
            raise _internal_error(
                f"launching deterministic kernel {kernel.key!r}",
                f"{target.target_label!r} resolved to {type(array).__name__}, not a Warp array",
            )
        if getattr(array, "ptr", None) is None or getattr(array, "size", 0) <= 0:
            return None
        return array

    def target_has_resolvable_destination(target):
        return resolve_nonempty_det_target_array(target) is not None

    # Distinct argument labels can alias the same storage at launch time. A
    # primal store may execute in replay or clear its adjoint, while an explicit
    # adjoint store writes the gradient directly. Include both possible storage
    # intervals without reading device memory or assuming contiguous layouts.
    # A gradient target without storage, e.g. an array without requires_grad, has no reduction to order.
    ordered_backward_targets = (
        [target for target in det_meta.ordered_backward_targets if target_has_resolvable_destination(target)]
        if adjoint
        else []
    )
    if adjoint:
        stored_arrays = []
        for store in det_meta.backward_store_targets:
            for is_adjoint in (True,) if store.adjoint else (False, True):
                storage = ArrayStoreTarget(store.array_var_label, store.attr_path, is_adjoint)
                array = resolve_det_target_array(storage)
                if array is not None:
                    stored_arrays.append(array)
        for target in det_meta.scatter_targets:
            if not target.use_backward or target in ordered_backward_targets:
                continue
            array = resolve_det_target_array(target)
            if any(_deterministic_arrays_overlap(array, stored) for stored in stored_arrays):
                ordered_backward_targets.append(target)

    # Mutation-dependent reductions cannot be postponed to a post-kernel pass.
    # A single CUDA thread can use native updates in program order; parallel
    # launches must fail before execution rather than silently using atomics.
    serial_backward = bool(ordered_backward_targets)
    if serial_backward and bounds.size > 1:
        target_names = ", ".join(target.target_label for target in ordered_backward_targets)
        raise WarpDeterminismError(
            f"Deterministic mode cannot run the backward pass of kernel {kernel.key!r} in parallel. Cause: the kernel "
            f"both mutates and accumulates gradients into {target_names}, so Warp cannot defer the gradient "
            "reduction. Fix: use separate mutation and reduction kernels, use a single-thread launch, or disable "
            "deterministic mode for this kernel."
        )

    active_scatter_targets = []
    for target in det_meta.scatter_targets:
        if serial_backward:
            continue
        if not (target.use_backward if adjoint else target.use_forward):
            continue
        if adjoint and not target_has_resolvable_destination(target):
            continue
        active_scatter_targets.append(target)

    active_accum_targets = [target for target in active_scatter_targets if target.use_accum]
    active_sort_scatter_targets = [target for target in active_scatter_targets if not target.use_accum]

    active_counter_targets = []
    for target in det_meta.counter_targets:
        if not (target.use_backward if adjoint else target.use_forward):
            continue
        active_counter_targets.append(target)

    for target in (*active_scatter_targets, *active_counter_targets):
        destination = resolve_det_target_array(target)
        if destination is None:
            continue
        if any(stride < 0 for stride in destination.strides):
            raise WarpDeterminismError(
                f"Deterministic mode cannot run kernel {kernel.key!r}. Cause: array {target.target_label!r} "
                "receives deferred atomic updates through a negative-stride view. Fix: pass a view with "
                "non-negative strides, or disable deterministic mode for this kernel."
            )
        if any(stride > DETERMINISTIC_MAX_ARRAY_STRIDE for stride in destination.strides):
            # The kernel would read a truncated stride and index the wrong elements,
            # while the host sizes temporary storage from the real one.
            raise WarpDeterminismError(
                f"Deterministic mode cannot run kernel {kernel.key!r}. Cause: array {target.target_label!r} "
                "receives deferred atomic updates through a view with a byte stride larger than "
                f"{DETERMINISTIC_MAX_ARRAY_STRIDE}, which kernels cannot represent. Fix: pass a view with smaller "
                "strides, or disable deterministic mode for this kernel."
            )

    dim_size = bounds.size
    if active_sort_scatter_targets and dim_size > (1 << 32):
        raise WarpDeterminismError(
            f"Deterministic mode cannot run kernel {kernel.key!r} with {dim_size} threads. Cause: deterministic "
            "accumulation supports at most 2^32 threads in one launch. Fix: split the work into smaller launches.",
        )
    if active_counter_targets and dim_size > ((1 << 31) - 1):
        raise WarpDeterminismError(
            f"Deterministic mode cannot run kernel {kernel.key!r} with {dim_size} threads. Cause: deterministic "
            "slot assignment supports at most 2^31 - 1 threads in one launch. Fix: split the work into smaller "
            "launches.",
        )

    determinism_mode = det_meta.determinism_mode
    max_records = det_meta.max_records
    det_debug = int(warp.config.deterministic_debug)
    cuda_stream_capturing = bool(runtime.core.wp_cuda_stream_is_capturing(stream.cuda_stream))
    capture_graph = None
    if cuda_stream_capturing and len(runtime.captures) > 0:
        capture_id = runtime.core.wp_cuda_stream_get_capture_id(stream.cuda_stream)
        capture_graph = runtime.captures.get(capture_id)
    stream_is_capturing = capture_graph is not None
    has_active_det_targets = bool(active_accum_targets or active_sort_scatter_targets or active_counter_targets)
    if cuda_stream_capturing and not stream_is_capturing and has_active_det_targets:
        raise WarpDeterminismError(
            f"Deterministic mode cannot run kernel {kernel.key!r} during an untracked external CUDA graph capture. "
            "Cause: the CUDA stream is capturing a graph that Warp is not tracking, so Warp cannot safely retain "
            "temporary deterministic buffers or avoid reusing eager stream-pool buffers inside the graph. Fix: wrap "
            "the external capture (for example, torch.cuda.graph) with wp.capture_begin(external=True) / "
            "wp.capture_end() or wp.ScopedCapture(external=True).",
        )

    # A forward launch may need deterministic context for backward reductions
    # or phase guards without having any deferred forward updates to validate.
    if not adjoint and (active_scatter_targets or active_counter_targets):
        target_arrays = [
            (target, resolve_det_target_array(target)) for target in (*active_scatter_targets, *active_counter_targets)
        ]
        target_arrays = [(target, array) for target, array in target_arrays if array is not None]
        _validate_nonoverlapping_deterministic_targets(kernel.key, target_arrays)

        # Forward launches do not execute generated adjoint accesses.
        access_arrays = []
        for access_targets, operation in (
            (det_meta.load_targets_seen, "read directly"),
            (det_meta.store_targets_seen, "written directly"),
            (det_meta.side_effect_atomic_targets, "updated by another atomic operation"),
        ):
            for access_target in access_targets:
                access_array = None if access_target.adjoint else resolve_det_target_array(access_target)
                if access_array is not None:
                    access_arrays.append((access_target, access_array, operation))
        _validate_deterministic_target_access_aliases(kernel.key, target_arrays, access_arrays)

    accum_dest_arrays = [resolve_nonempty_det_target_array(accum_target) for accum_target in active_accum_targets]

    # Allocate buffers. During graph capture, allocations are redirected to a
    # dedicated non-capturing stream (see det_buffer_allocation_scope) so the
    # captured graph contains no allocation nodes. This keeps deterministic
    # kernels legal inside conditional body graphs (wp.capture_while /
    # wp.capture_if), where CUDA forbids memory allocation. Buffer lifetime is
    # tied to the graph via _deterministic_buffer_refs below.
    acquired_accum_entries = []
    accum_dirty = False
    captured_postpass_pending = False
    try:
        with det_buffer_allocation_scope(device, stream_is_capturing):
            scatter_bufs = (
                allocate_scatter_buffers(
                    active_sort_scatter_targets,
                    det_meta,
                    dim_size,
                    device,
                    max_records=max_records,
                    initialize_unused=stream_is_capturing,
                )
                if active_sort_scatter_targets
                else []
            )
            counter_bufs = (
                allocate_counter_buffers(
                    active_counter_targets,
                    det_meta,
                    dim_size,
                    device,
                    max_records=max_records,
                    initialize_unused=stream_is_capturing,
                )
                if active_counter_targets
                else []
            )
            # This legacy overflow buffer is the shared status word for capacity overflow
            # and counter replay divergence, avoiding another launch parameter.
            overflow_buf = (
                warp.zeros(shape=(1,), dtype=warp.int32, device=device) if scatter_bufs or counter_bufs else None
            )
            accum_bufs, acquired_accum_entries = (
                allocate_accum_buffers(
                    active_accum_targets,
                    accum_dest_arrays,
                    device,
                    stream,
                    stream_is_capturing=stream_is_capturing,
                )
                if active_accum_targets
                else ([], [])
            )

        if capture_graph is not None:
            # Retain captured scratch buffers before recording any reset or kernel
            # node that references their device pointers.
            capture_graph._deterministic_buffer_refs.extend(
                buffer
                for buffer in (
                    *scatter_bufs,
                    *(
                        array
                        for accum_buf in accum_bufs
                        if accum_buf is not None
                        for array in (accum_buf.limbs, accum_buf.flags)
                    ),
                    *counter_bufs,
                    overflow_buf,
                )
                if buffer is not None
            )

        if stream_is_capturing and (scatter_bufs or overflow_buf is not None):
            # Allocation-time initialization ran on the non-capturing allocation
            # stream and is not part of the graph. Record explicit resets on the
            # capturing stream so every graph replay starts from clean buffers.
            # (Superaccumulator buffers self-clear in place during finalize; the
            # two-pass counter path below performs its own captured resets.)
            with warp.ScopedStream(stream, sync_enter=False):
                for scatter_buf in scatter_bufs:
                    keys, values, counter, _capacity = scatter_buf
                    keys.fill_(-1)
                    values.zero_()
                    counter.zero_()
                if overflow_buf is not None:
                    overflow_buf.zero_()

        scatter_bufs_by_target = dict(zip(active_sort_scatter_targets, scatter_bufs, strict=True))
        accum_bufs_by_target = dict(zip(active_accum_targets, accum_bufs, strict=True))
        counter_bufs_by_target = dict(zip(active_counter_targets, counter_bufs, strict=True))
        counter_arr_by_target = {}

        # Build the extra deterministic parameters (must match codegen_kernel order).
        def build_det_params(phase, use_scatter):
            det_params = [
                ctypes.c_int(phase),
                ctypes.c_int(det_debug),
                ctypes.c_void_p(overflow_buf.ptr if overflow_buf is not None else 0),
            ]
            for ct in det_meta.counter_targets:
                counter_buf = counter_bufs_by_target.get(ct)
                counter_arr = counter_arr_by_target.get(ct)
                target_desc = counter_arr.__ctype__() if counter_arr is not None else array_t()
                target_size = _det_dest_size_elements(counter_arr) if counter_arr is not None else 0
                if counter_buf is None:
                    det_params.append(det_counter_buf_t(0, 0, 0, 0, 0, 0, 0, 0, 0, target_desc, target_size))
                    continue

                cursors = counter_buf.phase0_cursors if phase == 0 else counter_buf.phase1_cursors
                det_params.append(
                    det_counter_buf_t(
                        counter_buf.keys.ptr,
                        counter_buf.values.ptr,
                        counter_buf.destinations.ptr,
                        counter_buf.prefixes.ptr,
                        counter_buf.record_slots.ptr,
                        cursors.ptr,
                        counter_buf.count.ptr,
                        counter_buf.capacity,
                        counter_buf.records_per_thread,
                        target_desc,
                        target_size,
                    )
                )
            for st in det_meta.scatter_targets:
                if st.use_accum:
                    accum_buf = accum_bufs_by_target.get(st)
                    if use_scatter and accum_buf is not None:
                        det_params.append(
                            det_accum_buf_t(
                                accum_buf.limbs.ptr,
                                accum_buf.flags.ptr,
                                accum_buf.num_scalars,
                            )
                        )
                    else:
                        det_params.append(det_accum_buf_t(0, 0, 0))
                else:
                    scatter_buf = scatter_bufs_by_target.get(st)
                    if use_scatter and scatter_buf is not None:
                        keys, values, counter, capacity = scatter_buf
                        det_params.append(det_scatter_buf_t(keys.ptr, values.ptr, counter.ptr, capacity))
                    else:
                        # Null scatter buffers (phase 0 doesn't scatter).
                        det_params.append(det_scatter_buf_t(0, 0, 0, 0))
            return det_params

        warp_context._validate_cluster_launch(hooks.cluster_dim, bounds.size, block_dim, max_blocks)

        def do_cuda_launch(hook, params_list, uses_accum=False):
            nonlocal accum_dirty, captured_postpass_pending
            if (
                module_exec is not None
                and len(runtime.captures) > 0
                and runtime.core.wp_cuda_stream_is_capturing(stream.cuda_stream)
            ):
                capture_id = runtime.core.wp_cuda_stream_get_capture_id(stream.cuda_stream)
                graph = runtime.captures.get(capture_id)
                if graph is not None:
                    graph._retain_module_exec(module_exec)

            cuda_params = _build_cuda_kernel_params(params_list)
            if uses_accum and acquired_accum_entries:
                accum_dirty = True
            if capture_graph is not None and (
                (uses_accum and (active_accum_targets or active_sort_scatter_targets)) or active_counter_targets
            ):
                captured_postpass_pending = True
            if runtime.core.wp_cuda_launch_kernel(
                device.context,
                hook,
                bounds.size,
                max_blocks,
                block_dim,
                int(kernel.grid_stride),
                hooks.cluster_dim,
                shared_memory_bytes,
                cuda_params,
                stream.cuda_stream,
                None,
            ):
                _raise_cuda_launch_error(kernel, device, hooks, adjoint)

        if active_counter_targets:
            # === Two-pass execution ===

            counter_arrays = [resolve_nonempty_det_target_array(ct) for ct in active_counter_targets]

            for ct, counter_arr in zip(active_counter_targets, counter_arrays, strict=True):
                counter_arr_by_target[ct] = counter_arr

            with warp.ScopedStream(stream, sync_enter=False):
                for counter_buf in counter_bufs:
                    counter_buf.count.zero_()
                    counter_buf.phase0_cursors.zero_()
                    counter_buf.phase1_cursors.zero_()
                    counter_buf.record_slots.fill_(-1)
                    if stream_is_capturing:
                        counter_buf.keys.fill_(-1)
                        counter_buf.values.zero_()

            # Phase 0: counting pass (side effects suppressed, scatter disabled).
            det_params_p0 = build_det_params(phase=0, use_scatter=False)
            # Append det params after all user args (matches codegen_kernel order:
            # dim, user_args..., det_params...).
            params_p0 = [*user_params, *det_params_p0]
            do_cuda_launch(launch_hook, params_p0)

            with warp.ScopedStream(stream, sync_enter=False):
                counter_state_buffers = allocate_counter_state_buffers(
                    runtime, counter_arrays, device, stream, stream_is_capturing=stream_is_capturing
                )
            if capture_graph is not None:
                capture_graph._deterministic_buffer_refs.extend(
                    array for state_buffer in counter_state_buffers for array in state_buffer[:2] if array is not None
                )

            # Sort counter records by destination and deterministic record order,
            # then compute the exclusive prefix each atomic should return.
            counter_record_counts = []
            for i, counter_arr in enumerate(counter_arrays):
                ct = active_counter_targets[i]
                if counter_arr is None:
                    if not stream_is_capturing:
                        emitted_count = int(counter_bufs[i].count.numpy()[0])
                        if emitted_count != 0:
                            raise _internal_error(
                                f"running deterministic kernel {kernel.key!r}",
                                f"array {ct.target_label!r} was unavailable after the kernel recorded {emitted_count} "
                                "atomic_add() calls",
                            )
                    counter_record_counts.append(0)
                    continue
                if stream_is_capturing:
                    record_count = get_counter_record_count(counter_bufs[i], stream_is_capturing=True)
                else:
                    counter_buf = counter_bufs[i]
                    emitted_count = int(counter_buf.count.numpy()[0])
                    if emitted_count < 0 or emitted_count > counter_buf.capacity:
                        raise WarpDeterminismError(
                            f"Deterministic mode cannot run kernel {kernel.key!r}. Cause: array {ct.target_label!r} "
                            f"recorded {emitted_count} atomic_add() calls, but temporary storage has room for "
                            f"{counter_buf.capacity}. Fix: set deterministic_max_records to a safe upper bound for the "
                            "number of calls each thread can make, or reduce that number.",
                        )
                    record_count = emitted_count
                counter_record_counts.append(record_count)

            if overflow_buf is not None and not stream_is_capturing and int(overflow_buf.numpy()[0]) != 0:
                raise WarpDeterminismError(
                    f"Deterministic mode cannot run kernel {kernel.key!r}. Cause: at least one thread made more "
                    "atomic_add() calls than the temporary per-thread limit. Fix: set deterministic_max_records to a "
                    "safe upper bound for the number of calls each thread can make, or reduce that number.",
                )

            with warp.ScopedStream(stream, sync_enter=False):
                counter_scan_workspaces = run_counter_scan(
                    runtime,
                    counter_bufs,
                    counter_arrays,
                    counter_state_buffers,
                    device,
                    record_counts=counter_record_counts,
                    stream_is_capturing=stream_is_capturing,
                )
            if capture_graph is not None:
                capture_graph._deterministic_buffer_refs.extend(ws for ws in counter_scan_workspaces if ws is not None)

            # Phase 1: execution pass with deterministic slots.
            det_params_p1 = build_det_params(phase=1, use_scatter=True)
            params_p1 = [*user_params, *det_params_p1]
            do_cuda_launch(launch_hook, params_p1, uses_accum=True)

            with warp.ScopedStream(stream, sync_enter=False):
                run_counter_replay_validation(runtime, counter_bufs, dim_size, overflow_buf, det_debug)
                run_counter_writeback(
                    runtime,
                    counter_bufs,
                    counter_arrays,
                    counter_state_buffers,
                    record_counts=counter_record_counts,
                )

        else:
            # === Single-pass (scatter only, or inactive deterministic params only) ===
            det_params = build_det_params(phase=1, use_scatter=True)
            params_all = [*user_params, *det_params]
            do_cuda_launch(launch_hook, params_all, uses_accum=True)

        # Post-kernel: finalize superaccumulators and/or reduce scatter records.
        if active_accum_targets:
            if stream.cuda_stream:
                with device.context_guard:
                    run_accum_finalize(
                        runtime,
                        active_accum_targets,
                        accum_bufs,
                        accum_dest_arrays,
                        stream=stream,
                    )
            else:
                with warp.ScopedStream(stream, sync_enter=False):
                    run_accum_finalize(
                        runtime,
                        active_accum_targets,
                        accum_bufs,
                        accum_dest_arrays,
                        stream=stream,
                    )

        if active_sort_scatter_targets:
            # Identify the destination arrays from fwd_args.
            scatter_targets = []
            scatter_buffers = []
            dest_arrays = []
            record_counts = []
            for scatter_target, scatter_buffer in zip(active_sort_scatter_targets, scatter_bufs, strict=True):
                dest_array = resolve_nonempty_det_target_array(scatter_target)
                if dest_array is None:
                    continue
                scatter_targets.append(scatter_target)
                scatter_buffers.append(scatter_buffer)
                dest_arrays.append(dest_array)
                record_counts.append(get_scatter_record_count(scatter_buffer, stream_is_capturing=stream_is_capturing))

            with warp.ScopedStream(stream, sync_enter=False):
                sort_reduce_workspaces = run_sort_reduce(
                    runtime,
                    scatter_targets,
                    scatter_buffers,
                    dest_arrays,
                    device,
                    determinism_mode,
                    record_counts=record_counts,
                    stream_is_capturing=stream_is_capturing,
                )
            if capture_graph is not None:
                capture_graph._deterministic_buffer_refs.extend(ws for ws in sort_reduce_workspaces if ws is not None)

        captured_postpass_pending = False
        runtime.verify_cuda_device(device)
    except BaseException:
        if capture_graph is not None and captured_postpass_pending:
            capture_graph._deterministic_capture_error = (
                f"Deterministic CUDA graph capture for kernel {kernel.key!r} was interrupted before "
                "post-kernel finalization could be recorded. Fix: discard this capture and retry without "
                "interrupting the launch."
            )
        if acquired_accum_entries:
            if not accum_dirty:
                # Failed before launching any kernel that writes to the
                # superaccumulator buffers, so the popped entries are still clean.
                _release_accum_pool_entries(stream, acquired_accum_entries, device=device)
            else:
                # Any interruption or error after launch may leave limbs or flags
                # non-zero; free dirty buffers ordered on the launch stream.
                _discard_accum_entries(device, stream, acquired_accum_entries)
            acquired_accum_entries.clear()
        raise

    if acquired_accum_entries:
        _release_accum_pool_entries(stream, acquired_accum_entries, device=device)
        acquired_accum_entries.clear()

    error_code = int(overflow_buf.numpy()[0]) if overflow_buf is not None and not stream_is_capturing else 0
    if error_code == DETERMINISTIC_ERROR_COUNTER_REPLAY_DIVERGENCE:
        raise WarpDeterminismError(
            f"Deterministic mode cannot safely run kernel {kernel.key!r}. Cause: a thread called atomic_add() "
            "differently when Warp repeated the kernel to assign stable slot numbers. The call, array index, or "
            "increment probably depends on an array value written earlier in the same kernel. Fix: move that write "
            "to an earlier kernel, use local or read-only input state to decide the atomic_add() calls, or disable "
            "deterministic mode for this kernel. State: this failed launch may have modified its outputs; discard or "
            "reset them before continuing.",
        )
    if error_code != 0:
        raise WarpDeterminismError(
            f"Deterministic mode cannot safely finish kernel {kernel.key!r}. Cause: at least one thread made more "
            "transformed atomic calls than the temporary per-thread limit. Fix: set deterministic_max_records to a "
            "safe upper bound for the number of calls each thread can make, or reduce that number. State: this "
            "failed launch may have modified its outputs; discard or reset them before continuing.",
        )
