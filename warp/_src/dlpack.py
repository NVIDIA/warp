# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Python specification for DLpack:
# https://dmlc.github.io/dlpack/latest/python_spec.html

import ctypes
import struct

import warp
from warp._src.function_dispatch import warp_function
from warp._src.thirdparty.dlpack import (
    DLDataType,
    DLDataTypeCode,
    DLDevice,
    DLDeviceType,
    DLManagedTensor,
    DLTensor,
    _c_str_dltensor,
)
from warp._src.types import ARRAY_MAX_DIMS

_c_str_used_dltensor = b"used_dltensor"

# The fields of a DLTensor, read in one call: data, device type, device id, ndim, type code, bits, lanes, shape,
# strides, and byte offset.
_tensor_struct = struct.Struct("=QiiiBBHQQQ")
if _tensor_struct.size != ctypes.sizeof(DLTensor):
    raise RuntimeError(
        f"DLPack import expects a {_tensor_struct.size}-byte DLTensor, "
        f"got {ctypes.sizeof(DLTensor)} bytes on this platform"
    )

# The shape or strides of a tensor of each supported number of dimensions.
_int64_structs = tuple(struct.Struct(f"={ndim}q") for ndim in range(ARRAY_MAX_DIMS + 1))

# The Warp scalar type of each DLPack (type code, bits) pair that Warp supports.
_dtypes_from_dlpack = {
    (DLDataTypeCode.kDLBool, 8): warp._src.types.bool,
    (DLDataTypeCode.kDLInt, 8): warp._src.types.int8,
    (DLDataTypeCode.kDLInt, 16): warp._src.types.int16,
    (DLDataTypeCode.kDLInt, 32): warp._src.types.int32,
    (DLDataTypeCode.kDLInt, 64): warp._src.types.int64,
    (DLDataTypeCode.kDLUInt, 8): warp._src.types.uint8,
    (DLDataTypeCode.kDLUInt, 16): warp._src.types.uint16,
    (DLDataTypeCode.kDLUInt, 32): warp._src.types.uint32,
    (DLDataTypeCode.kDLUInt, 64): warp._src.types.uint64,
    (DLDataTypeCode.kDLFloat, 16): warp._src.types.float16,
    (DLDataTypeCode.kDLBfloat, 16): warp._src.types.bfloat16,
    (DLDataTypeCode.kDLFloat, 32): warp._src.types.float32,
    (DLDataTypeCode.kDLFloat, 64): warp._src.types.float64,
}

_wrap_ptr = warp._src.types.array._wrap_ptr

PyMem_RawMalloc = ctypes.pythonapi.PyMem_RawMalloc
PyMem_RawMalloc.argtypes = [ctypes.c_size_t]
PyMem_RawMalloc.restype = ctypes.c_void_p

PyMem_RawFree = ctypes.pythonapi.PyMem_RawFree
PyMem_RawFree.argtypes = [ctypes.c_void_p]
PyMem_RawFree.restype = None

Py_IncRef = ctypes.pythonapi.Py_IncRef
Py_IncRef.argtypes = [ctypes.py_object]
Py_IncRef.restype = None

Py_DecRef = ctypes.pythonapi.Py_DecRef
Py_DecRef.argtypes = [ctypes.py_object]
Py_DecRef.restype = None

PyCapsule_Destructor = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

PyCapsule_IsValid = ctypes.pythonapi.PyCapsule_IsValid
PyCapsule_IsValid.argtypes = [ctypes.py_object, ctypes.c_char_p]
PyCapsule_IsValid.restype = ctypes.c_int

PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
PyCapsule_GetPointer.restype = ctypes.c_void_p

PyCapsule_SetName = ctypes.pythonapi.PyCapsule_SetName
PyCapsule_SetName.argtypes = [ctypes.py_object, ctypes.c_char_p]
PyCapsule_SetName.restype = ctypes.c_int


# Read the deleter of a DLManagedTensor as an address, without building a ctypes structure.
_read_pointer = ctypes.c_void_p.from_address
_deleter_offset = DLManagedTensor.deleter.offset

# The type of a DLManagedTensor deleter. Like the deleter field of DLManagedTensor, it releases the GIL during the call.
_DLManagedTensorDeleter = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


class _DLPackTensorHolder:
    """Class responsible for deleting DLManagedTensor memory after ownership is transferred from a capsule."""

    # __del__() also runs when __init__() raised, so mem_ptr needs a default: a class attribute gives one without the
    # per-import cost of a __new__() method
    mem_ptr = None

    def __init__(self, mem_ptr):
        self.mem_ptr = mem_ptr

    def __del__(self):
        mem_ptr = self.mem_ptr
        if not mem_ptr:
            return

        deleter_ptr = _read_pointer(mem_ptr + _deleter_offset).value
        if deleter_ptr:
            _DLManagedTensorDeleter(deleter_ptr)(mem_ptr)


@ctypes.CFUNCTYPE(None, ctypes.c_void_p)
def _dlpack_tensor_deleter(managed_ptr) -> None:
    """A function to deallocate a DLManagedTensor."""

    managed_tensor = DLManagedTensor.from_address(managed_ptr)

    # unreference the source array
    manager = ctypes.cast(managed_tensor.manager_ctx, ctypes.py_object)
    ctypes.pythonapi.Py_DecRef(manager)

    # free the DLManagedTensor memory, including shape and strides
    PyMem_RawFree(ctypes.c_void_p(managed_ptr))


@PyCapsule_Destructor
def _dlpack_capsule_deleter(ptr) -> None:
    """Destructor for a capsule holding a DLManagedTensor."""

    capsule = ctypes.cast(ptr, ctypes.py_object)

    if PyCapsule_IsValid(capsule, _c_str_dltensor):
        managed_ptr = PyCapsule_GetPointer(capsule, _c_str_dltensor)
        managed_tensor = DLManagedTensor.from_address(managed_ptr)
        if managed_tensor.deleter:
            managed_tensor.deleter(managed_ptr)


def _device_to_dlpack(wp_device: warp._src.context.Device) -> DLDevice:
    dl_device = DLDevice()

    if wp_device.is_cpu:
        dl_device.device_type = DLDeviceType.kDLCPU
        dl_device.device_id = 0
    elif wp_device.is_cuda:
        dl_device.device_type = DLDeviceType.kDLCUDA
        dl_device.device_id = wp_device.ordinal
    else:
        raise RuntimeError(f"Invalid device type converting to DLPack: {wp_device}")

    return dl_device


def dtype_to_dlpack(wp_dtype) -> DLDataType:
    if wp_dtype == warp.bool:
        return (DLDataTypeCode.kDLBool, 8, 1)
    if wp_dtype == warp.int8:
        return (DLDataTypeCode.kDLInt, 8, 1)
    elif wp_dtype == warp.uint8:
        return (DLDataTypeCode.kDLUInt, 8, 1)
    elif wp_dtype == warp.int16:
        return (DLDataTypeCode.kDLInt, 16, 1)
    elif wp_dtype == warp.uint16:
        return (DLDataTypeCode.kDLUInt, 16, 1)
    elif wp_dtype == warp.int32:
        return (DLDataTypeCode.kDLInt, 32, 1)
    elif wp_dtype == warp.uint32:
        return (DLDataTypeCode.kDLUInt, 32, 1)
    elif wp_dtype == warp.int64:
        return (DLDataTypeCode.kDLInt, 64, 1)
    elif wp_dtype == warp.uint64:
        return (DLDataTypeCode.kDLUInt, 64, 1)
    elif wp_dtype == warp.float16:
        return (DLDataTypeCode.kDLFloat, 16, 1)
    elif wp_dtype == warp.bfloat16:
        return (DLDataTypeCode.kDLBfloat, 16, 1)
    elif wp_dtype == warp.float32:
        return (DLDataTypeCode.kDLFloat, 32, 1)
    elif wp_dtype == warp.float64:
        return (DLDataTypeCode.kDLFloat, 64, 1)
    else:
        raise RuntimeError(f"No conversion from Warp type {wp_dtype} to DLPack type")


def dtype_from_dlpack(dl_dtype):
    # unpack to tuple for easier comparison
    dl_dtype = (dl_dtype.type_code.value, dl_dtype.bits)

    wp_dtype = _dtypes_from_dlpack.get(dl_dtype)
    if wp_dtype is not None:
        return wp_dtype
    elif dl_dtype == (DLDataTypeCode.kDLUInt, 1):
        raise RuntimeError("Warp does not support bit boolean types")
    elif dl_dtype in ((DLDataTypeCode.kDLComplex, 64), (DLDataTypeCode.kDLComplex, 128)):
        raise RuntimeError("Warp does not support complex types")
    else:
        raise RuntimeError(f"Unknown DLPack datatype {dl_dtype}")


def device_from_dlpack(dl_device):
    if warp._src.context.runtime is None:
        raise RuntimeError(
            "DLPack device conversion requires an initialized Warp runtime, got runtime=None. Call wp.init() first"
        )

    if dl_device.device_type.value == DLDeviceType.kDLCPU or dl_device.device_type.value == DLDeviceType.kDLCUDAHost:
        return warp._src.context.runtime.cpu_device
    elif (
        dl_device.device_type.value == DLDeviceType.kDLCUDA
        or dl_device.device_type.value == DLDeviceType.kDLCUDAManaged
    ):
        return warp._src.context.runtime.cuda_devices[dl_device.device_id]
    else:
        raise RuntimeError(f"Unknown device type from DLPack: {dl_device.device_type.value}")


@warp_function
def to_dlpack(wp_array: warp.array):
    """Return a DLPack capsule sharing a Warp array's storage.

    For arrays on a CUDA device, callers must order dependent accesses to
    the shared storage. Queue those accesses on the same CUDA stream or
    use a stream wait to order them across streams.

    Pass the Warp array directly to a DLPack import function to enable a
    stream handoff. Use ``torch.from_dlpack(wp_array)`` in PyTorch or
    ``jax.dlpack.from_dlpack(wp_array)`` in JAX.

    The importing library can pass its CUDA stream to ``wp_array.__dlpack__()``.
    Warp uses its current stream on the array's device for the handoff.
    Use ``wp.ScopedStream`` around the import call to select the Warp stream
    with the earlier work on the array.

    Work queued on the importing library's stream after the handoff waits
    for work already queued on the current Warp stream.

    Warp uses a CUDA event when the streams differ. Warp records
    the event on its current stream and queues a wait for that event on the
    importing library's stream. See :ref:`DLPack` for more examples.

    Args:
        wp_array: The Warp array to export. Arrays with a dtype defined by
            ``@wp.struct`` are unsupported.

    Returns:
        A single-use capsule that keeps the source array alive until the consumer
        releases the managed tensor or the unused capsule is discarded. For vector
        and matrix dtypes, the capsule represents the components as trailing scalar
        dimensions and preserves the outer array strides.

    Example:
        Generate points with a Warp kernel and compute their centroid on a
        separate PyTorch stream::

            import torch
            import warp as wp


            @wp.kernel
            def sample_parabola(points: wp.array[wp.vec3]):
                i = wp.tid()
                x = wp.float32(i)
                points[i] = wp.vec3(x, x * x, 0.0)


            device = "cuda:0"
            warp_stream = wp.Stream(wp.get_device(device))
            torch_stream = torch.cuda.Stream(device=device)

            with wp.ScopedStream(warp_stream), torch.cuda.stream(torch_stream):
                points = wp.empty(4, dtype=wp.vec3, device=device)
                wp.launch(sample_parabola, dim=len(points), outputs=[points], device=device)
                tensor = torch.from_dlpack(points)
                centroid = tensor.mean(dim=0)

        If the PyTorch read could still be pending when the last reference to
        the exported buffer is dropped, keep ``points`` or ``tensor`` alive
        until the read completes, or queue a wait for ``torch_stream`` on a
        blocking Warp stream before dropping that reference
        (see :ref:`nonblocking_streams`).
    """

    # DLPack does not support structured arrays
    if isinstance(wp_array.dtype, warp._src.codegen.Struct):
        raise RuntimeError("Cannot convert structured Warp arrays to DLPack.")

    # Append the component dimensions of vector and matrix dtypes.
    # An (N,) array of wp.vec3 becomes an (N, 3) scalar tensor.
    if hasattr(wp_array.dtype, "_wp_scalar_type_"):
        target_dtype = wp_array.dtype._wp_scalar_type_
        target_ndim = wp_array.ndim + len(wp_array.dtype._shape_)
        target_shape = (*wp_array.shape, *wp_array.dtype._shape_)
        dtype_strides = warp._src.types.strides_from_shape(wp_array.dtype._shape_, wp_array.dtype._wp_scalar_type_)
        target_strides = (*wp_array.strides, *dtype_strides)
    else:
        # scalar type
        target_dtype = wp_array.dtype
        target_ndim = wp_array.ndim
        target_shape = wp_array.shape
        target_strides = wp_array.strides

    if wp_array.pinned:
        dl_device = DLDevice()
        dl_device.device_type = DLDeviceType.kDLCUDAHost
        dl_device.device_id = 0
    else:
        dl_device = _device_to_dlpack(wp_array.device)

    # allocate DLManagedTensor, shape, and strides together
    managed_tensor_size = ctypes.sizeof(DLManagedTensor)
    padding = managed_tensor_size & 7
    shape_size = target_ndim * 8
    mem_size = managed_tensor_size + padding + 2 * shape_size
    mem_ptr = PyMem_RawMalloc(mem_size)
    if not mem_ptr:
        raise MemoryError(
            f"DLManagedTensor allocation requires {mem_size} bytes, got a null pointer from PyMem_RawMalloc()"
        )

    # set managed tensor attributes
    managed_tensor = DLManagedTensor.from_address(mem_ptr)
    managed_tensor.dl_tensor.data = wp_array.ptr
    managed_tensor.dl_tensor.device = dl_device
    managed_tensor.dl_tensor.ndim = target_ndim
    managed_tensor.dl_tensor.dtype = dtype_to_dlpack(target_dtype)
    managed_tensor.dl_tensor.byte_offset = 0

    # shape
    shape_offset = managed_tensor_size + padding
    shape_ptr = ctypes.cast(mem_ptr + shape_offset, ctypes.POINTER(ctypes.c_int64))
    for i in range(target_ndim):
        shape_ptr[i] = target_shape[i]
    managed_tensor.dl_tensor.shape = shape_ptr

    # strides, if not contiguous
    if wp_array.is_contiguous:
        managed_tensor.dl_tensor.strides = None
    else:
        stride_offset = shape_offset + shape_size
        stride_ptr = ctypes.cast(mem_ptr + stride_offset, ctypes.POINTER(ctypes.c_int64))
        dtype_size = warp._src.types.type_size_in_bytes(target_dtype)
        for i in range(target_ndim):
            stride_ptr[i] = target_strides[i] // dtype_size
        managed_tensor.dl_tensor.strides = stride_ptr

    # DLManagedTensor holds a reference to the source array
    managed_tensor.manager_ctx = id(wp_array)
    Py_IncRef(wp_array)

    managed_tensor.deleter = _dlpack_tensor_deleter

    # NOTE: jax.ffi.pycapsule() defines the PyCapsule_New() argtypes incorrectly, which causes problems.
    # Here we make sure that the PyCapsule_Destructor callback is correctly defined.
    PyCapsule_New = ctypes.pythonapi.PyCapsule_New
    PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, PyCapsule_Destructor]
    PyCapsule_New.restype = ctypes.py_object

    capsule = PyCapsule_New(
        ctypes.byref(managed_tensor),
        _c_str_dltensor,
        _dlpack_capsule_deleter,
    )

    return capsule


def dtype_is_compatible(dl_dtype, wp_dtype):
    if dl_dtype.bits % 8 != 0:
        raise RuntimeError("Data types with less than 8 bits are not supported")

    if dl_dtype.type_code.value == DLDataTypeCode.kDLBool:
        return dl_dtype.bits == 8 and wp_dtype in (warp.bool, warp.int8, warp.uint8)
    elif dl_dtype.type_code.value == DLDataTypeCode.kDLFloat:
        if dl_dtype.bits == 16:
            return wp_dtype == warp.float16
        elif dl_dtype.bits == 32:
            return wp_dtype == warp.float32
        elif dl_dtype.bits == 64:
            return wp_dtype == warp.float64
    elif dl_dtype.type_code.value == DLDataTypeCode.kDLInt or dl_dtype.type_code.value == DLDataTypeCode.kDLUInt:
        if dl_dtype.bits == 8:
            return wp_dtype == warp.int8 or wp_dtype == warp.uint8
        elif dl_dtype.bits == 16:
            return wp_dtype == warp.int16 or wp_dtype == warp.uint16
        elif dl_dtype.bits == 32:
            return wp_dtype == warp.int32 or wp_dtype == warp.uint32
        elif dl_dtype.bits == 64:
            return wp_dtype == warp.int64 or wp_dtype == warp.uint64
    elif dl_dtype.type_code.value == DLDataTypeCode.kDLBfloat:
        if dl_dtype.bits == 16:
            return wp_dtype == warp.bfloat16
        return False
    elif dl_dtype.type_code.value == DLDataTypeCode.kDLComplex:
        raise RuntimeError("Complex data types are not supported")
    else:
        raise RuntimeError(f"Unsupported DLPack dtype {(str(dl_dtype.type_code), dl_dtype.bits)}")


def _dtype_name(dl_dtype: DLDataType) -> str:
    """Format a DLPack dtype as a readable ``<type_code><bits>[xlanes]`` string for error messages."""
    name = f"{dl_dtype.type_code}{dl_dtype.bits}"
    if dl_dtype.lanes > 1:
        name += f"x{dl_dtype.lanes}"
    return name


def _unpack_array(dlt: DLTensor, dtype=None):
    # _unpack_scalar_array() builds the same array for the tensors it accepts: keep the two in sync
    device = device_from_dlpack(dlt.device)
    pinned = dlt.device.device_type.value == DLDeviceType.kDLCUDAHost
    shape = tuple(dlt.shape[dim] for dim in range(dlt.ndim))

    # strides, if not contiguous
    itemsize = dlt.dtype.bits // 8
    if dlt.strides:
        strides = tuple(dlt.strides[dim] * itemsize * dlt.dtype.lanes for dim in range(dlt.ndim))
    else:
        strides = None

    # handle multi-lane dtypes as another dimension
    if dlt.dtype.lanes > 1:
        shape = (*shape, dlt.dtype.lanes)
        if strides is not None:
            strides = (*strides, itemsize)

    if dtype is None:
        # automatically detect dtype
        dtype = dtype_from_dlpack(dlt.dtype)

    elif hasattr(dtype, "_wp_scalar_type_"):
        # handle vector/matrix types

        if not dtype_is_compatible(dlt.dtype, dtype._wp_scalar_type_):
            raise RuntimeError(
                f"Incompatible data types: DLPack {_dtype_name(dlt.dtype)} and Warp {warp._src.types.type_repr(dtype)}"
            )

        dtype_shape = dtype._shape_
        dtype_dims = len(dtype._shape_)
        if dtype_dims > len(shape) or dtype_shape != shape[-dtype_dims:]:
            raise RuntimeError(
                f"Could not convert DLPack tensor with shape {shape} to Warp array with dtype={dtype}, ensure that source inner shape is {dtype_shape}"
            )

        if strides is not None:
            # ensure the inner strides are contiguous
            stride = itemsize
            for i in range(dtype_dims):
                if strides[-i - 1] != stride:
                    raise RuntimeError(
                        f"Could not convert DLPack tensor with shape {shape} to Warp array with dtype={dtype}, because the source inner strides are not contiguous"
                    )
                stride *= dtype_shape[-i - 1]
            strides = tuple(strides[:-dtype_dims]) or (itemsize,)

        shape = tuple(shape[:-dtype_dims]) or (1,)

    elif not dtype_is_compatible(dlt.dtype, dtype):
        # incompatible dtype requested
        raise RuntimeError(
            f"Incompatible data types: DLPack {_dtype_name(dlt.dtype)} and Warp {warp._src.types.type_repr(dtype)}"
        )

    # DLPack places element (0, ..., 0) at data + byte_offset; a null data pointer stays null
    ptr = dlt.data
    if ptr is not None:
        ptr += dlt.byte_offset

    a = warp._src.types.array(
        ptr=ptr, dtype=dtype, shape=shape, strides=strides, copy=False, device=device, pinned=pinned
    )

    return a


def _unpack_scalar_array(tensor_ptr: int) -> warp.array | None:
    """Convert a plain tensor of a Warp scalar type into a Warp array, or return ``None``.

    Builds the array that ``_unpack_array()`` builds when no dtype is requested, but reads the DLTensor at
    ``tensor_ptr`` in one call instead of field by field through ctypes, and skips the array constructor. Returns
    ``None`` for every tensor that ``_unpack_array()`` might handle differently or reject, to leave it to that
    function: a lane count other than one, an unsupported dtype, device, or number of dimensions, a null data or shape
    pointer, or a dimension outside ``[0, 2**31)``.
    """
    data, device_type, device_id, ndim, type_code, bits, lanes, shape_ptr, strides_ptr, byte_offset = (
        _tensor_struct.unpack(ctypes.string_at(tensor_ptr, _tensor_struct.size))
    )
    if not data or not shape_ptr or lanes != 1 or not 0 < ndim <= ARRAY_MAX_DIMS:
        return None

    dtype = _dtypes_from_dlpack.get((type_code, bits))
    runtime = warp._src.context.runtime
    if dtype is None or runtime is None:
        return None

    if device_type == DLDeviceType.kDLCPU:
        device = runtime.cpu_device
        pinned = False
    elif device_type == DLDeviceType.kDLCUDAHost:
        device = runtime.cpu_device
        pinned = True
    elif device_type == DLDeviceType.kDLCUDA or device_type == DLDeviceType.kDLCUDAManaged:
        if not 0 <= device_id < len(runtime.cuda_devices):
            return None
        device = runtime.cuda_devices[device_id]
        pinned = False
    else:
        return None

    int64s = _int64_structs[ndim]
    shape = int64s.unpack(ctypes.string_at(shape_ptr, int64s.size))
    for dim_size in shape:
        if not 0 <= dim_size < 2**31:
            return None

    if strides_ptr:
        # DLPack strides count elements, Warp strides count bytes
        itemsize = bits // 8
        strides = tuple([stride * itemsize for stride in int64s.unpack(ctypes.string_at(strides_ptr, int64s.size))])
    else:
        strides = None

    return _wrap_ptr(data + byte_offset, dtype, shape, strides, device, pinned)


def _unpack_texture(dlt: DLTensor, TextureClass: type):
    # assumes that dlt.data is a cudaArray_t
    device = device_from_dlpack(dlt.device)
    return TextureClass(cuda_array=dlt.data, device=device)


def _from_dlpack(capsule, dtype=None, hint=None) -> warp.array | warp.Texture:
    """Convert a DLPack capsule into a Warp array without copying.

    Args:
        capsule: A DLPack capsule wrapping an external array or tensor.
        dtype: An optional Warp data type to interpret the source data.
        hint: A hint that helps to interpret opaque pointers. Currently supported hints are
            ``wp.Texture1D``, ``wp.Texture2D``, and ``wp.Texture3D`` when the opaque
            pointer is a ``cudaArray_t`` handle. Hints are ignored when the data type
            is not ``kDLOpaquePointer``.

    Returns:
        A new Warp array or texture that uses the same underlying memory as the input capsule.
    """

    # PyCapsule_GetPointer() fails exactly when PyCapsule_IsValid() does: on an object that is not a capsule, and on a
    # capsule of another kind or one already consumed, whose name differs
    try:
        mem_ptr = PyCapsule_GetPointer(capsule, _c_str_dltensor)
    except ValueError:
        mem_ptr = None
    if not mem_ptr:
        raise TypeError(f"Expected a valid DLPack capsule, got {type(capsule).__name__}")

    # the DLTensor is the first field of the DLManagedTensor
    obj = _unpack_scalar_array(mem_ptr) if dtype is None else None
    if obj is None:
        dlt = DLManagedTensor.from_address(mem_ptr).dl_tensor

        if dlt.dtype.type_code.value != DLDataTypeCode.kDLOpaquePointer:
            # regular array
            obj = _unpack_array(dlt, dtype=dtype)
        else:
            # opaque pointers need a hint to interpret them correctly
            if hint in (warp.Texture1D, warp.Texture2D, warp.Texture3D):
                obj = _unpack_texture(dlt, hint)
            else:
                raise ValueError(f"Unable to interpret opaque pointer (hint={hint})")

    # take ownership of the DLManagedTensor
    obj._dlpack_tensor_holder = _DLPackTensorHolder(mem_ptr)

    # rename the capsule so that it no longer owns the DLManagedTensor
    PyCapsule_SetName(capsule, _c_str_used_dltensor)

    return obj


@warp_function
def from_dlpack(source, dtype=None, hint=None) -> warp.array | warp.Texture:
    """Return a Warp array or texture sharing storage with a DLPack source.

    For source objects with data on a CUDA device, Warp calls the object's
    ``__dlpack__()`` method with the current Warp stream on that device.
    Use ``wp.ScopedStream`` around the import and the Warp operations that
    access the shared data.

    The source library must ensure its earlier work on the data finishes
    before new work on the Warp stream accesses it. The source library
    can record a CUDA event after its work and queue a wait for that event
    on the Warp stream.

    For a raw capsule you must order dependent CUDA accesses to the exported
    buffer. Queue those accesses on the same stream or use a stream wait.
    Before using a different Warp stream after importing a source
    object, make that stream wait for the Warp stream used for the import.
    See :ref:`DLPack` for more examples.

    Args:
        source: An object implementing ``__dlpack__()`` and ``__dlpack_device__()``
            or an unused DLPack capsule. A successful import consumes the capsule.
        dtype: Warp dtype used to interpret the source elements. Warp infers a scalar
            dtype from the source by default. For a vector or matrix dtype the source
            must have a compatible scalar dtype and matching trailing dimensions
            that are contiguous in row-major order.
        hint: Texture type to use for a ``cudaArray_t`` handle exported as
            ``kDLOpaquePointer``. Supported hints are ``wp.Texture1D``,
            ``wp.Texture2D``, and ``wp.Texture3D``.

    Returns:
        A view that keeps the exported buffer alive after the source object
        goes out of scope.

        If the exporting library allows external writes to the exported buffer,
        in-place changes are visible through both views once the accesses are
        ordered. Otherwise, treat the imported view as read-only and use
        :func:`wp.clone() <warp.clone>` if you need a writable copy of an imported
        array.

        For vector and matrix dtypes the trailing component dimensions become
        part of each Warp element. Array imports preserve the outer strides.
        Import gradient buffers separately when needed.

    Example:
        Import a PyTorch CUDA tensor as a Warp array of 3D points and launch
        a kernel on the Warp stream used for the import::

            import torch
            import warp as wp


            @wp.kernel
            def translate_points(points: wp.array[wp.vec3], translated: wp.array[wp.vec3]):
                i = wp.tid()
                translated[i] = points[i] + wp.vec3(0.0, 0.0, 1.0)


            device = "cuda:0"
            torch_stream = torch.cuda.Stream(device=device)
            warp_stream = wp.Stream(wp.get_device(device))

            with torch.cuda.stream(torch_stream), wp.ScopedStream(warp_stream):
                tensor = torch.arange(12, dtype=torch.float32, device=device).reshape(4, 3)
                points = wp.from_dlpack(tensor, dtype=wp.vec3)
                translated = wp.empty_like(points)
                wp.launch(
                    translate_points,
                    dim=len(points),
                    inputs=[points],
                    outputs=[translated],
                    device=device,
                )

        If the last reference to the imported buffer could be dropped before
        the Warp kernel completes, keep ``tensor`` or ``points`` alive until
        the kernel completes, or call
        ``tensor.record_stream(wp.stream_to_torch(warp_stream))`` before dropping
        that reference.
    """

    # See https://data-apis.org/array-api/2022.12/API_specification/generated/array_api.array.__dlpack__.html

    if hasattr(source, "__dlpack__"):
        device_type, device_id = source.__dlpack_device__()
        # Check if the source lives on a CUDA device
        if device_type in (DLDeviceType.kDLCUDA, DLDeviceType.kDLCUDAManaged):
            # Assume that the caller will use the array on its device's current stream.
            # Note that we pass 1 for the null stream, per DLPack spec.
            cuda_stream = warp.get_cuda_device(device_id).stream.cuda_stream or 1
        elif device_type == DLDeviceType.kDLCPU or device_type == DLDeviceType.kDLCUDAHost:
            # Host memory, pinned included, has no stream: the DLPack spec only allows None.
            cuda_stream = None
        else:
            raise TypeError(f"Unsupported source device for DLPack: device_type={device_type}, device_id={device_id}")

        capsule = source.__dlpack__(stream=cuda_stream)

    else:
        # legacy behaviour, assume source is a capsule
        capsule = source

    return _from_dlpack(capsule, dtype=dtype, hint=hint)
