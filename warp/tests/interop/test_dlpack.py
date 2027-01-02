# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import gc
import os
import subprocess
import sys
import unittest
from functools import cache
from unittest import mock

import numpy as np

import warp as wp
from warp._src.thirdparty.dlpack import DLDataTypeCode, DLDeviceType, DLManagedTensor
from warp.tests.unittest_utils import *

# Configure JAX memory behavior before any module-level JAX version checks.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")

N = 1024 * 1024


def _jax_version():
    try:
        jax = _import_jax()
    except Exception:
        return (0, 0, 0)

    try:
        return jax.__version_info__
    except AttributeError:
        return (0, 0, 0)


def _import_torch_with_dlpack():
    import torch.utils.dlpack  # noqa: PLC0415

    return torch


def _import_paddle_with_dlpack():
    import paddle.utils.dlpack  # noqa: PLC0415

    return paddle


def _import_jax():
    import jax  # noqa: PLC0415

    return jax


def _import_jax_with_dlpack():
    import jax.dlpack  # noqa: PLC0415

    return jax


def _import_jax_numpy():
    import jax.numpy as jnp  # noqa: PLC0415

    return jnp


@wp.kernel
def inc(a: wp.array[float]):
    tid = wp.tid()
    a[tid] = a[tid] + 1.0


def test_dlpack_warp_to_warp(test, device):
    a1 = wp.array(data=np.arange(N, dtype=np.float32), device=device)

    a2 = wp.from_dlpack(wp.to_dlpack(a1))

    test.assertEqual(a1.ptr, a2.ptr)
    test.assertEqual(a1.device, a2.device)
    test.assertEqual(a1.dtype, a2.dtype)
    test.assertEqual(a1.shape, a2.shape)
    test.assertEqual(a1.strides, a2.strides)

    assert_np_equal(a1.numpy(), a2.numpy())

    wp.launch(inc, dim=a2.size, inputs=[a2], device=device)

    assert_np_equal(a1.numpy(), a2.numpy())


def test_dlpack_byte_offset(test, device):
    """Verify that imported tensors start at the DLPack data pointer plus byte offset."""
    from warp._src.dlpack import PyCapsule_GetPointer  # noqa: PLC0415
    from warp._src.thirdparty.dlpack import DLManagedTensor, _c_str_dltensor  # noqa: PLC0415

    a1 = wp.array(data=np.arange(N, dtype=np.float32), device=device)

    def export_with_byte_offset():
        # describe a1[2:] as the allocation base plus a byte offset
        capsule = wp.to_dlpack(a1[2:])
        dlt = DLManagedTensor.from_address(PyCapsule_GetPointer(capsule, _c_str_dltensor)).dl_tensor
        dlt.data = a1.ptr
        dlt.byte_offset = 2 * 4
        return capsule

    a2 = wp.from_dlpack(export_with_byte_offset())

    test.assertEqual(a2.ptr, a1.ptr + 2 * 4)
    assert_np_equal(a2.numpy(), np.arange(2, N, dtype=np.float32))

    # a requested dtype takes another import path
    a3 = wp.from_dlpack(export_with_byte_offset(), dtype=wp.float32)

    test.assertEqual(a3.ptr, a1.ptr + 2 * 4)
    assert_np_equal(a3.numpy(), np.arange(2, N, dtype=np.float32))


def test_dlpack_bool_round_trip(test, device):
    values = np.array([True, False, True, True, False], dtype=np.bool_)
    source = wp.array(values, dtype=wp.bool, device=device)

    for explicit_dtype in (False, True):
        with test.subTest(explicit_dtype=explicit_dtype):
            capsule = wp.to_dlpack(source)
            if explicit_dtype:
                result = wp.from_dlpack(capsule, dtype=wp.bool)
            else:
                result = wp.from_dlpack(capsule)

            test.assertEqual(result.ptr, source.ptr)
            test.assertEqual(result.device, source.device)
            test.assertEqual(result.dtype, wp.bool)
            test.assertEqual(result.shape, source.shape)
            test.assertEqual(result.strides, source.strides)
            np.testing.assert_array_equal(result.numpy(), values)


def test_dlpack_bool_aliases(test, device):
    values = np.array([True, False, True, True, False], dtype=np.bool_)
    source = wp.array(values, dtype=wp.bool, device=device)

    for target_dtype in (wp.int8, wp.uint8):
        with test.subTest(target_dtype=target_dtype):
            result = wp.from_dlpack(wp.to_dlpack(source), dtype=target_dtype)

            test.assertEqual(result.ptr, source.ptr)
            test.assertEqual(result.device, source.device)
            test.assertEqual(result.dtype, target_dtype)
            test.assertEqual(result.shape, source.shape)
            test.assertEqual(result.strides, source.strides)
            np.testing.assert_array_equal(result.numpy(), values.astype(wp.dtype_to_numpy(target_dtype)))


def test_dlpack_incompatible_dtype_error(test, device):
    source = wp.zeros(1, dtype=wp.bool, device=device)

    expected_error = r"Incompatible data types: DLPack bool8 and Warp float32"
    with test.assertRaisesRegex(RuntimeError, expected_error):
        wp.from_dlpack(wp.to_dlpack(source), dtype=wp.float32)


def test_dlpack_unsupported_source_device_error(test, _device):
    class UnsupportedDLPackSource:
        def __dlpack_device__(self):
            return (123, 7)

        def __dlpack__(self, stream=None):
            raise AssertionError("__dlpack__ should not be called for unsupported devices")

    with test.assertRaisesRegex(TypeError, "Unsupported source device for DLPack: device_type=123, device_id=7"):
        wp.from_dlpack(UnsupportedDLPackSource())


def test_dlpack_dtypes_and_shapes(test, device):
    # automatically determine scalar dtype
    def wrap_scalar_tensor_implicit(dtype):
        a1 = wp.zeros(N, dtype=dtype, device=device)
        a2 = wp.from_dlpack(wp.to_dlpack(a1))

        test.assertEqual(a1.ptr, a2.ptr)
        test.assertEqual(a1.device, a2.device)
        test.assertEqual(a1.dtype, a2.dtype)
        test.assertEqual(a1.shape, a2.shape)
        test.assertEqual(a1.strides, a2.strides)

    # explicitly specify scalar dtype
    def wrap_scalar_tensor_explicit(dtype, target_dtype):
        a1 = wp.zeros(N, dtype=dtype, device=device)
        a2 = wp.from_dlpack(wp.to_dlpack(a1), dtype=target_dtype)

        test.assertEqual(a1.ptr, a2.ptr)
        test.assertEqual(a1.device, a2.device)
        test.assertEqual(a1.dtype, dtype)
        test.assertEqual(a2.dtype, target_dtype)
        test.assertEqual(a1.shape, a2.shape)
        test.assertEqual(a1.strides, a2.strides)

    # convert vector arrays to scalar arrays
    def wrap_vector_to_scalar_tensor(vec_dtype):
        scalar_type = vec_dtype._wp_scalar_type_
        scalar_size = ctypes.sizeof(vec_dtype._type_)

        a1 = wp.zeros(N, dtype=vec_dtype, device=device)
        a2 = wp.from_dlpack(wp.to_dlpack(a1), dtype=scalar_type)

        test.assertEqual(a1.ptr, a2.ptr)
        test.assertEqual(a1.device, a2.device)
        test.assertEqual(a2.ndim, a1.ndim + 1)
        test.assertEqual(a1.dtype, vec_dtype)
        test.assertEqual(a2.dtype, scalar_type)
        test.assertEqual(a2.shape, (*a1.shape, vec_dtype._length_))
        test.assertEqual(a2.strides, (*a1.strides, scalar_size))

    # convert scalar arrays to vector arrays
    def wrap_scalar_to_vector_tensor(vec_dtype):
        scalar_type = vec_dtype._wp_scalar_type_
        scalar_size = ctypes.sizeof(vec_dtype._type_)

        a1 = wp.zeros((N, vec_dtype._length_), dtype=scalar_type, device=device)
        a2 = wp.from_dlpack(wp.to_dlpack(a1), dtype=vec_dtype)

        test.assertEqual(a1.ptr, a2.ptr)
        test.assertEqual(a1.device, a2.device)
        test.assertEqual(a2.ndim, a1.ndim - 1)
        test.assertEqual(a1.dtype, scalar_type)
        test.assertEqual(a2.dtype, vec_dtype)
        test.assertEqual(a1.shape, (*a2.shape, vec_dtype._length_))
        test.assertEqual(a1.strides, (*a2.strides, scalar_size))

    # convert matrix arrays to scalar arrays
    def wrap_matrix_to_scalar_tensor(mat_dtype):
        scalar_type = mat_dtype._wp_scalar_type_
        scalar_size = ctypes.sizeof(mat_dtype._type_)

        a1 = wp.zeros(N, dtype=mat_dtype, device=device)
        a2 = wp.from_dlpack(wp.to_dlpack(a1), dtype=scalar_type)

        test.assertEqual(a1.ptr, a2.ptr)
        test.assertEqual(a1.device, a2.device)
        test.assertEqual(a2.ndim, a1.ndim + 2)
        test.assertEqual(a1.dtype, mat_dtype)
        test.assertEqual(a2.dtype, scalar_type)
        test.assertEqual(a2.shape, (*a1.shape, *mat_dtype._shape_))
        test.assertEqual(a2.strides, (*a1.strides, scalar_size * mat_dtype._shape_[1], scalar_size))

    # convert scalar arrays to matrix arrays
    def wrap_scalar_to_matrix_tensor(mat_dtype):
        scalar_type = mat_dtype._wp_scalar_type_
        scalar_size = ctypes.sizeof(mat_dtype._type_)

        a1 = wp.zeros((N, *mat_dtype._shape_), dtype=scalar_type, device=device)
        a2 = wp.from_dlpack(wp.to_dlpack(a1), dtype=mat_dtype)

        test.assertEqual(a1.ptr, a2.ptr)
        test.assertEqual(a1.device, a2.device)
        test.assertEqual(a2.ndim, a1.ndim - 2)
        test.assertEqual(a1.dtype, scalar_type)
        test.assertEqual(a2.dtype, mat_dtype)
        test.assertEqual(a1.shape, (*a2.shape, *mat_dtype._shape_))
        test.assertEqual(a1.strides, (*a2.strides, scalar_size * mat_dtype._shape_[1], scalar_size))

    for t in wp._src.types.scalar_types:
        wrap_scalar_tensor_implicit(t)

    for t in wp._src.types.scalar_types:
        wrap_scalar_tensor_explicit(t, t)

    # test signed/unsigned conversions
    wrap_scalar_tensor_explicit(wp.int8, wp.uint8)
    wrap_scalar_tensor_explicit(wp.uint8, wp.int8)
    wrap_scalar_tensor_explicit(wp.int16, wp.uint16)
    wrap_scalar_tensor_explicit(wp.uint16, wp.int16)
    wrap_scalar_tensor_explicit(wp.int32, wp.uint32)
    wrap_scalar_tensor_explicit(wp.uint32, wp.int32)
    wrap_scalar_tensor_explicit(wp.int64, wp.uint64)
    wrap_scalar_tensor_explicit(wp.uint64, wp.int64)

    vec_types = []
    for t in wp._src.types.scalar_types:
        for vec_len in [2, 3, 4, 5]:
            vec_types.append(wp.types.vector(vec_len, t))

    vec_types.append(wp.quath)
    vec_types.append(wp.quatf)
    vec_types.append(wp.quatd)
    vec_types.append(wp.transformh)
    vec_types.append(wp.transformf)
    vec_types.append(wp.transformd)
    vec_types.append(wp.spatial_vectorh)
    vec_types.append(wp.spatial_vectorf)
    vec_types.append(wp.spatial_vectord)

    for vec_type in vec_types:
        wrap_vector_to_scalar_tensor(vec_type)
        wrap_scalar_to_vector_tensor(vec_type)

    mat_shapes = [(2, 2), (3, 3), (4, 4), (5, 5), (2, 3), (3, 2), (3, 4), (4, 3)]
    mat_types = []
    for t in wp._src.types.scalar_types:
        for mat_shape in mat_shapes:
            mat_types.append(wp.types.matrix(mat_shape, t))

    mat_types.append(wp.spatial_matrixh)
    mat_types.append(wp.spatial_matrixf)
    mat_types.append(wp.spatial_matrixd)

    for mat_type in mat_types:
        wrap_matrix_to_scalar_tensor(mat_type)
        wrap_scalar_to_matrix_tensor(mat_type)


def test_dlpack_stream_arg(test, device):
    """Test valid stream arguments for ``array.__dlpack__()``."""

    data = np.arange(10)

    def check_result(capsule):
        result = wp._src.dlpack._from_dlpack(capsule)
        assert_np_equal(result.numpy(), data)

    with wp.ScopedDevice(device):
        a = wp.array(data=data)

        # stream arguments supported for all devices
        check_result(a.__dlpack__())
        check_result(a.__dlpack__(stream=None))
        check_result(a.__dlpack__(stream=-1))

        # device-specific stream arguments
        if device.is_cuda:
            check_result(a.__dlpack__(stream=0))  # default stream
            check_result(a.__dlpack__(stream=1))  # legacy default stream
            check_result(a.__dlpack__(stream=2))  # per thread default stream

            # custom stream
            stream = wp.Stream(device)
            check_result(a.__dlpack__(stream=stream.cuda_stream))

            # unsupported stream arguments
            expected_error = r"DLPack stream must None or an integer >= -1"
            with test.assertRaisesRegex(TypeError, expected_error):
                check_result(a.__dlpack__(stream=-2))
            with test.assertRaisesRegex(TypeError, expected_error):
                check_result(a.__dlpack__(stream="nope"))
        else:
            expected_error = r"DLPack stream must be None or -1 for CPU device"

            with test.assertRaisesRegex(TypeError, expected_error):
                check_result(a.__dlpack__(stream=0))
            with test.assertRaisesRegex(TypeError, expected_error):
                check_result(a.__dlpack__(stream=1))
            with test.assertRaisesRegex(TypeError, expected_error):
                check_result(a.__dlpack__(stream=2))
            with test.assertRaisesRegex(TypeError, expected_error):
                check_result(a.__dlpack__(stream=1742))

            with test.assertRaisesRegex(TypeError, expected_error):
                check_result(a.__dlpack__(stream=-2))
            with test.assertRaisesRegex(TypeError, expected_error):
                check_result(a.__dlpack__(stream="nope"))


# PyCapsule_New() with its own prototype, so that tests do not change the one that wp.to_dlpack() configures
_PyCapsule_New = ctypes.PYFUNCTYPE(ctypes.py_object, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p)(
    ("PyCapsule_New", ctypes.pythonapi)
)

# A DLManagedTensor deleter implemented in Python
_DLPackDeleter = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

# The tensors that _make_dlpack_capsule() built. A consumer reads its tensor when it deletes the imported array,
# whenever that is, so they are kept for the life of the test process.
_dlpack_tensors = []


def _make_dlpack_capsule(
    memory,
    shape,
    strides=None,
    code=DLDataTypeCode.kDLFloat,
    bits=32,
    lanes=1,
    device_type=DLDeviceType.kDLCPU,
    device_id=0,
    data=True,
    byte_offset=0,
    deleter=None,
):
    """Return a capsule holding a DLManagedTensor with the given fields, then the tensor and the objects it points to.

    The tensor's data is the start of ``memory``, a NumPy or Warp array, or null if ``data`` is false. ``deleter`` is
    a ``_DLPackDeleter`` or ``None``. The capsule has no destructor, so the tensor is only deleted if a consumer calls
    its deleter. The tensor itself is never freed, so it outlives every array imported from it.
    """
    managed = DLManagedTensor()
    shape_array = (ctypes.c_int64 * max(1, len(shape)))(*shape)
    strides_array = None if strides is None else (ctypes.c_int64 * len(strides))(*strides)

    dlt = managed.dl_tensor
    if data:
        dlt.data = memory.ptr if isinstance(memory, wp.array) else memory.ctypes.data
    dlt.device.device_type = device_type
    dlt.device.device_id = device_id
    dlt.ndim = len(shape)
    dlt.dtype.type_code = code
    dlt.dtype.bits = bits
    dlt.dtype.lanes = lanes
    dlt.shape = ctypes.cast(shape_array, ctypes.POINTER(ctypes.c_int64))
    if strides_array is not None:
        dlt.strides = ctypes.cast(strides_array, ctypes.POINTER(ctypes.c_int64))
    dlt.byte_offset = byte_offset
    if deleter is not None:
        managed.deleter = deleter

    _dlpack_tensors.append((managed, shape_array, strides_array, deleter))
    capsule = _PyCapsule_New(ctypes.addressof(managed), b"dltensor", None)
    return capsule, (managed, shape_array, strides_array, memory, deleter)


def test_dlpack_import_layouts(test, device):
    """Verify that imports keep the pointer, shape, strides, and data of 2-D, 3-D, transposed, and empty arrays."""

    def check(source, expected_values):
        a = wp.from_dlpack(wp.to_dlpack(source))
        test.assertEqual(a.ptr, source.ptr)
        test.assertEqual(a.dtype, source.dtype)
        test.assertEqual(a.shape, source.shape)
        test.assertEqual(a.strides, source.strides)
        test.assertEqual(a.device, device)
        assert_np_equal(a.numpy(), expected_values)

    values = np.arange(48, dtype=np.float32)
    check(wp.array(values.reshape(4, 12), device=device), values.reshape(4, 12))
    check(wp.array(values.reshape(2, 4, 6), device=device), values.reshape(2, 4, 6))
    check(wp.array(values.reshape(4, 12), device=device).transpose(), values.reshape(4, 12).T)
    check(wp.array(values.reshape(4, 12), device=device)[:, 0:0], np.zeros((4, 0), dtype=np.float32))


def test_dlpack_import_matches_constructor(test, device):
    """Verify that an imported array has the attributes, in the same order, of one built by ``wp.array(ptr=...)``."""

    def check(source):
        a = wp.from_dlpack(wp.to_dlpack(source))
        expected = wp.array(
            ptr=source.ptr,
            dtype=source.dtype,
            shape=source.shape,
            strides=source.strides,
            copy=False,
            device=source.device,
            pinned=source.pinned,
        )
        attributes = list(vars(a).items())
        test.assertEqual(attributes[-1][0], "_dlpack_tensor_holder")
        test.assertEqual(attributes[:-1], list(vars(expected).items()))

    scalar_types = (
        wp.bool,
        wp.int8,
        wp.uint8,
        wp.int16,
        wp.uint16,
        wp.int32,
        wp.uint32,
        wp.int64,
        wp.uint64,
        wp.float16,
        wp.bfloat16,
        wp.float32,
        wp.float64,
    )
    for dtype in scalar_types:
        with test.subTest(dtype=dtype):
            a = wp.zeros((4, 6), dtype=dtype, device=device)
            check(a)
            check(a[::2, 1:])
            if device.is_cpu and wp.is_cuda_available():
                check(wp.zeros((4, 6), dtype=dtype, device=device, pinned=True))


def test_dlpack_managed_import(test, device):
    """Verify that a CUDA managed tensor is imported on its CUDA device."""
    values = np.arange(16, dtype=np.float32)
    source = wp.array(values, device=device)
    capsule, _keep = _make_dlpack_capsule(
        source, (4, 4), device_type=DLDeviceType.kDLCUDAManaged, device_id=device.ordinal
    )

    a = wp.from_dlpack(capsule)

    test.assertEqual(a.device, device)
    test.assertEqual(a.ptr, source.ptr)
    test.assertEqual(a.shape, (4, 4))
    test.assertEqual(a.strides, (16, 4))
    test.assertFalse(a.pinned)
    assert_np_equal(a.numpy(), values.reshape(4, 4))


def test_dlpack_warp_to_torch(test, device):
    torch = _import_torch_with_dlpack()

    a = wp.array(data=np.arange(N, dtype=np.float32), device=device)

    t = torch.utils.dlpack.from_dlpack(wp.to_dlpack(a))

    item_size = wp.types.type_size_in_bytes(a.dtype)

    test.assertEqual(a.ptr, t.data_ptr())
    test.assertEqual(a.device, wp.device_from_torch(t.device))
    test.assertEqual(a.dtype, wp.dtype_from_torch(t.dtype))
    test.assertEqual(a.shape, tuple(t.shape))
    test.assertEqual(a.strides, tuple(s * item_size for s in t.stride()))

    assert_np_equal(a.numpy(), t.cpu().numpy())

    wp.launch(inc, dim=a.size, inputs=[a], device=device)

    assert_np_equal(a.numpy(), t.cpu().numpy())

    t += 1

    assert_np_equal(a.numpy(), t.cpu().numpy())


def test_dlpack_warp_to_torch_v2(test, device):
    """Convert Warp arrays to Torch with the DLPack protocol."""
    torch = _import_torch_with_dlpack()

    a = wp.array(data=np.arange(N, dtype=np.float32), device=device)

    # pass the array directly
    t = torch.utils.dlpack.from_dlpack(a)

    item_size = wp.types.type_size_in_bytes(a.dtype)

    test.assertEqual(a.ptr, t.data_ptr())
    test.assertEqual(a.device, wp.device_from_torch(t.device))
    test.assertEqual(a.dtype, wp.dtype_from_torch(t.dtype))
    test.assertEqual(a.shape, tuple(t.shape))
    test.assertEqual(a.strides, tuple(s * item_size for s in t.stride()))

    assert_np_equal(a.numpy(), t.cpu().numpy())

    wp.launch(inc, dim=a.size, inputs=[a], device=device)

    assert_np_equal(a.numpy(), t.cpu().numpy())

    t += 1

    assert_np_equal(a.numpy(), t.cpu().numpy())


def test_dlpack_torch_to_warp(test, device):
    torch = _import_torch_with_dlpack()

    t = torch.arange(N, dtype=torch.float32, device=wp.device_to_torch(device))

    a = wp.from_dlpack(torch.utils.dlpack.to_dlpack(t))

    item_size = wp.types.type_size_in_bytes(a.dtype)

    test.assertEqual(a.ptr, t.data_ptr())
    test.assertEqual(a.device, wp.device_from_torch(t.device))
    test.assertEqual(a.dtype, wp.dtype_from_torch(t.dtype))
    test.assertEqual(a.shape, tuple(t.shape))
    test.assertEqual(a.strides, tuple(s * item_size for s in t.stride()))

    assert_np_equal(a.numpy(), t.cpu().numpy())

    wp.launch(inc, dim=a.size, inputs=[a], device=device)

    assert_np_equal(a.numpy(), t.cpu().numpy())

    t += 1

    assert_np_equal(a.numpy(), t.cpu().numpy())


def test_dlpack_torch_to_warp_v2(test, device):
    """Convert Torch tensors to Warp with the DLPack protocol."""
    torch = _import_torch_with_dlpack()

    torch_device = torch.device(wp.device_to_torch(device))
    t = torch.arange(N, dtype=torch.float32, device=torch_device)

    if torch_device.type == "cuda":
        with torch.cuda.device(torch_device):
            # pass tensor directly
            a = wp.from_dlpack(t)
    else:
        a = wp.from_dlpack(t)

    item_size = wp.types.type_size_in_bytes(a.dtype)

    test.assertEqual(a.ptr, t.data_ptr())
    test.assertEqual(a.device, wp.device_from_torch(t.device))
    test.assertEqual(a.dtype, wp.dtype_from_torch(t.dtype))
    test.assertEqual(a.shape, tuple(t.shape))
    test.assertEqual(a.strides, tuple(s * item_size for s in t.stride()))

    assert_np_equal(a.numpy(), t.cpu().numpy())

    wp.launch(inc, dim=a.size, inputs=[a], device=device)

    assert_np_equal(a.numpy(), t.cpu().numpy())

    t += 1

    assert_np_equal(a.numpy(), t.cpu().numpy())


def test_dlpack_paddle_to_warp(test, device):
    paddle = _import_paddle_with_dlpack()

    t = paddle.arange(N, dtype=paddle.float32).to(device=wp.device_to_paddle(device))

    # paddle do not implement __dlpack__ yet, so only test to_dlpack here
    a = wp.from_dlpack(paddle.utils.dlpack.to_dlpack(t))

    item_size = wp.types.type_size_in_bytes(a.dtype)

    test.assertEqual(a.ptr, t.data_ptr())
    test.assertEqual(a.device, wp.device_from_paddle(t.place))
    test.assertEqual(a.dtype, wp.dtype_from_paddle(t.dtype))
    test.assertEqual(a.shape, tuple(t.shape))
    test.assertEqual(a.strides, tuple(s * item_size for s in t.strides))

    assert_np_equal(a.numpy(), t.numpy())

    wp.launch(inc, dim=a.size, inputs=[a], device=device)

    assert_np_equal(a.numpy(), t.numpy())

    paddle.assign(t + 1, t)

    assert_np_equal(a.numpy(), t.numpy())


def test_dlpack_warp_to_jax(test, device):
    jax = _import_jax_with_dlpack()
    jnp = _import_jax_numpy()

    cpu_device = jax.devices("cpu")[0]

    # Create a numpy array from a JAX array to respect XLA alignment needs
    with jax.default_device(cpu_device):
        x_jax = jnp.arange(N, dtype=jnp.float32)
        x_numpy = np.asarray(x_jax)
        test.assertEqual(x_jax.unsafe_buffer_pointer(), np.lib.array_utils.byte_bounds(x_numpy)[0])

    a = wp.array(x_numpy, device=device, dtype=wp.float32, copy=False)

    if device.is_cpu:
        test.assertEqual(a.ptr, np.lib.array_utils.byte_bounds(x_numpy)[0])

    # use generic dlpack conversion
    j1 = jax.dlpack.from_dlpack(a, copy=False)

    # use jax wrapper
    j2 = wp.to_jax(a)

    test.assertEqual(a.ptr, j1.unsafe_buffer_pointer())
    test.assertEqual(a.ptr, j2.unsafe_buffer_pointer())
    test.assertEqual(a.device, wp.device_from_jax(next(iter(j1.devices()))))
    test.assertEqual(a.device, wp.device_from_jax(next(iter(j2.devices()))))
    test.assertEqual(a.shape, j1.shape)
    test.assertEqual(a.shape, j2.shape)

    assert_np_equal(a.numpy(), np.asarray(j1))
    assert_np_equal(a.numpy(), np.asarray(j2))

    wp.launch(inc, dim=a.size, inputs=[a], device=device)
    wp.synchronize_device(device)

    # HACK? Run a no-op operation so that Jax flags the arrays as dirty
    # and gets the latest values, which were modified by Warp.
    j1 += 0
    j2 += 0

    assert_np_equal(a.numpy(), np.asarray(j1))
    assert_np_equal(a.numpy(), np.asarray(j2))


@unittest.skipUnless(_jax_version() >= (0, 4, 15), "Jax version too old")
def test_dlpack_warp_to_jax_v2(test, device):
    """Convert Warp arrays to JAX with the DLPack protocol."""
    jax = _import_jax_with_dlpack()
    jnp = _import_jax_numpy()

    cpu_device = jax.devices("cpu")[0]

    # Create a numpy array from a JAX array to respect XLA alignment needs
    with jax.default_device(cpu_device):
        x_jax = jnp.arange(N, dtype=jnp.float32)
        x_numpy = np.asarray(x_jax)
        test.assertEqual(x_jax.unsafe_buffer_pointer(), np.lib.array_utils.byte_bounds(x_numpy)[0])

    a = wp.array(x_numpy, device=device, dtype=wp.float32, copy=False)

    if device.is_cpu:
        test.assertEqual(a.ptr, np.lib.array_utils.byte_bounds(x_numpy)[0])

    # pass warp array directly
    j1 = jax.dlpack.from_dlpack(a, copy=False)

    # use jax wrapper
    j2 = wp.to_jax(a)

    test.assertEqual(a.ptr, j1.unsafe_buffer_pointer())
    test.assertEqual(a.ptr, j2.unsafe_buffer_pointer())
    test.assertEqual(a.device, wp.device_from_jax(next(iter(j1.devices()))))
    test.assertEqual(a.device, wp.device_from_jax(next(iter(j2.devices()))))
    test.assertEqual(a.shape, j1.shape)
    test.assertEqual(a.shape, j2.shape)

    assert_np_equal(a.numpy(), np.asarray(j1))
    assert_np_equal(a.numpy(), np.asarray(j2))

    wp.launch(inc, dim=a.size, inputs=[a], device=device)
    wp.synchronize_device(device)

    # HACK? Run a no-op operation so that Jax flags the arrays as dirty
    # and gets the latest values, which were modified by Warp.
    j1 += 0
    j2 += 0

    assert_np_equal(a.numpy(), np.asarray(j1))
    assert_np_equal(a.numpy(), np.asarray(j2))


def test_dlpack_warp_to_paddle(test, device):
    paddle = _import_paddle_with_dlpack()

    a = wp.array(data=np.arange(N, dtype=np.float32), device=device)

    t = paddle.utils.dlpack.from_dlpack(wp.to_dlpack(a))

    item_size = wp.types.type_size_in_bytes(a.dtype)

    test.assertEqual(a.ptr, t.data_ptr())
    test.assertEqual(a.device, wp.device_from_paddle(t.place))
    test.assertEqual(a.dtype, wp.dtype_from_paddle(t.dtype))
    test.assertEqual(a.shape, tuple(t.shape))
    test.assertEqual(a.strides, tuple(s * item_size for s in t.strides))

    assert_np_equal(a.numpy(), t.cpu().numpy())

    wp.launch(inc, dim=a.size, inputs=[a], device=device)

    assert_np_equal(a.numpy(), t.cpu().numpy())

    paddle.assign(t + 1, t)

    assert_np_equal(a.numpy(), t.cpu().numpy())


def test_dlpack_warp_to_paddle_v2(test, device):
    """Convert Warp arrays to Paddle with the DLPack protocol."""

    paddle = _import_paddle_with_dlpack()

    a = wp.array(data=np.arange(N, dtype=np.float32), device=device)

    # pass the array directly
    t = paddle.utils.dlpack.from_dlpack(a)

    item_size = wp.types.type_size_in_bytes(a.dtype)

    test.assertEqual(a.ptr, t.data_ptr())
    test.assertEqual(a.device, wp.device_from_paddle(t.place))
    test.assertEqual(a.dtype, wp.dtype_from_paddle(t.dtype))
    test.assertEqual(a.shape, tuple(t.shape))
    test.assertEqual(a.strides, tuple(s * item_size for s in t.strides))

    assert_np_equal(a.numpy(), t.numpy())

    wp.launch(inc, dim=a.size, inputs=[a], device=device)

    assert_np_equal(a.numpy(), t.numpy())

    paddle.assign(t + 1, t)

    assert_np_equal(a.numpy(), t.numpy())


def test_dlpack_jax_to_warp(test, device):
    jax = _import_jax()

    with jax.default_device(wp.device_to_jax(device)):
        j = jax.numpy.arange(N, dtype=jax.numpy.float32)

        # use generic dlpack conversion
        a1 = wp.from_dlpack(j)

        # use jax wrapper
        a2 = wp.from_jax(j)

        test.assertEqual(a1.ptr, j.unsafe_buffer_pointer())
        test.assertEqual(a2.ptr, j.unsafe_buffer_pointer())
        test.assertEqual(a1.device, wp.device_from_jax(next(iter(j.devices()))))
        test.assertEqual(a2.device, wp.device_from_jax(next(iter(j.devices()))))
        test.assertEqual(a1.shape, j.shape)
        test.assertEqual(a2.shape, j.shape)

        assert_np_equal(a1.numpy(), np.asarray(j))
        assert_np_equal(a2.numpy(), np.asarray(j))

        wp.launch(inc, dim=a1.size, inputs=[a1], device=device)
        wp.synchronize_device(device)

        # HACK? Run a no-op operation so that Jax flags the array as dirty
        # and gets the latest values, which were modified by Warp.
        j += 0

        assert_np_equal(a1.numpy(), np.asarray(j))
        assert_np_equal(a2.numpy(), np.asarray(j))


@unittest.skipUnless(_jax_version() >= (0, 4, 15), "Jax version too old")
def test_dlpack_jax_to_warp_v2(test, device):
    """Convert JAX arrays to Warp with the DLPack protocol."""

    jax = _import_jax()

    with jax.default_device(wp.device_to_jax(device)):
        j = jax.numpy.arange(N, dtype=jax.numpy.float32)

        # pass jax array directly
        a1 = wp.from_dlpack(j)

        # use jax wrapper
        a2 = wp.from_jax(j)

        test.assertEqual(a1.ptr, j.unsafe_buffer_pointer())
        test.assertEqual(a2.ptr, j.unsafe_buffer_pointer())
        test.assertEqual(a1.device, wp.device_from_jax(next(iter(j.devices()))))
        test.assertEqual(a2.device, wp.device_from_jax(next(iter(j.devices()))))
        test.assertEqual(a1.shape, j.shape)
        test.assertEqual(a2.shape, j.shape)

        assert_np_equal(a1.numpy(), np.asarray(j))
        assert_np_equal(a2.numpy(), np.asarray(j))

        wp.launch(inc, dim=a1.size, inputs=[a1], device=device)
        wp.synchronize_device(device)

        # HACK? Run a no-op operation so that Jax flags the array as dirty
        # and gets the latest values, which were modified by Warp.
        j += 0

        assert_np_equal(a1.numpy(), np.asarray(j))
        assert_np_equal(a2.numpy(), np.asarray(j))


@wp.kernel
def bf16_to_f32_kernel(input: wp.array[wp.bfloat16], output: wp.array[wp.float32]):
    tid = wp.tid()
    output[tid] = wp.float32(input[tid])


def test_dlpack_bf16_round_trip(test, device):
    n = 4
    input_data = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    arr = wp.array(input_data, dtype=wp.bfloat16, device=device)

    # Round-trip through DLPack
    dl = wp.to_dlpack(arr)
    arr2 = wp.from_dlpack(dl)
    test.assertEqual(arr2.dtype, wp.bfloat16)
    test.assertEqual(arr2.shape, (n,))

    # Verify values survived
    result = wp.zeros(n, dtype=wp.float32, device=device)
    wp.launch(bf16_to_f32_kernel, dim=n, inputs=[arr2, result], device=device)
    np.testing.assert_allclose(result.numpy(), input_data, rtol=1e-2)


class TestDLPack(unittest.TestCase):
    def test_invalid_capsule_error(self):
        class InvalidDLPackSource:
            def __dlpack_device__(self):
                return (1, 0)

            def __dlpack__(self, stream=None):
                return object()

        with self.assertRaisesRegex(TypeError, "Expected a valid DLPack capsule, got object"):
            wp.from_dlpack(InvalidDLPackSource())

    def test_dlpack_pinned_import(self):
        """Verify that pinned memory imports from a producer that accepts only ``stream=None``, as DLPack requires."""
        if not wp.is_cuda_available():
            self.skipTest("Pinned memory needs CUDA")

        values = np.arange(10, dtype=np.float32)
        a1 = wp.array(data=values, device="cpu", pinned=True)

        class PinnedSource:
            # Like PyTorch 2.9 or later, which follows the DLPack spec and rejects a stream for pinned tensors.
            def __dlpack_device__(self):
                return (DLDeviceType.kDLCUDAHost, 0)

            def __dlpack__(self, stream=None):
                if stream is not None:
                    raise ValueError(f"Expected stream=None for pinned memory, got {stream!r}")
                return wp.to_dlpack(a1)

        a2 = wp.from_dlpack(PinnedSource())

        self.assertEqual(a2.ptr, a1.ptr)
        self.assertEqual(a2.device, a1.device)
        self.assertTrue(a2.pinned)
        assert_np_equal(a2.numpy(), values)

    def test_dlpack_import_edge_cases(self):
        """Verify imports of tensors with two lanes or null data, and the errors for tensors that Warp cannot import."""
        wp.init()
        memory = np.arange(16, dtype=np.float32)

        def import_capsule(*args, **kwargs):
            capsule, keep = _make_dlpack_capsule(memory, *args, **kwargs)
            return wp.from_dlpack(capsule), keep

        # two lanes become an inner dimension
        a, _keep = import_capsule((8,), lanes=2)
        self.assertEqual(a.dtype, wp.float32)
        self.assertEqual(a.shape, (8, 2))
        self.assertEqual(a.ptr, memory.ctypes.data)

        a, _keep = import_capsule((4,), strides=(2,), lanes=2)
        self.assertEqual(a.strides, (16, 4))
        assert_np_equal(a.numpy(), memory.reshape(-1, 2)[::2])

        # a null data pointer with no elements
        a, _keep = import_capsule((3, 0), data=False)
        self.assertIsNone(a.ptr)
        self.assertEqual(a.shape, (3, 0))

        # a null data pointer stays null whatever the byte offset
        a, _keep = import_capsule((3, 0), data=False, byte_offset=8)
        self.assertIsNone(a.ptr)
        self.assertEqual(a.shape, (3, 0))

        with self.assertRaisesRegex(RuntimeError, "the maximum number of dimensions is 4"):
            import_capsule((1, 1, 1, 1, 16))
        with self.assertRaisesRegex(ValueError, "Array shapes must be non-negative, got -2 in dimension 1"):
            import_capsule((2, -2))
        with self.assertRaisesRegex(ValueError, "must not exceed the maximum representable value"):
            import_capsule((2, 2**31))
        with self.assertRaisesRegex(RuntimeError, "Unknown device type from DLPack: 4"):
            import_capsule((16,), device_type=DLDeviceType.kDLOpenCL)
        with self.assertRaisesRegex(RuntimeError, "Warp does not support complex types"):
            import_capsule((8,), code=DLDataTypeCode.kDLComplex, bits=64)
        with self.assertRaisesRegex(RuntimeError, r"Unknown DLPack datatype \(2, 8\)"):
            import_capsule((16,), bits=8)

    def test_dlpack_import_calls_deleter_once(self):
        """Verify that Warp calls the deleter of an imported tensor once, after the array and its views are gone."""
        wp.init()
        calls = []
        deleter = _DLPackDeleter(calls.append)
        capsule, keep = _make_dlpack_capsule(np.arange(16, dtype=np.float32), (16,), deleter=deleter)
        managed_address = ctypes.addressof(keep[0])

        a = wp.from_dlpack(capsule)
        self.assertTrue(wp._src.dlpack.PyCapsule_IsValid(capsule, b"used_dltensor"))
        self.assertEqual(calls, [])

        view = a[1:]
        del a
        gc.collect()
        self.assertEqual(calls, [])

        del view
        gc.collect()
        self.assertEqual(calls, [managed_address])

        del capsule
        gc.collect()
        self.assertEqual(calls, [managed_address])

    def test_dlpack_import_without_deleter(self):
        """Verify that a tensor whose producer sets no deleter is imported and released without error."""
        wp.init()
        values = np.arange(16, dtype=np.float32)
        capsule, _keep = _make_dlpack_capsule(values, (16,))
        unraisable = []

        with mock.patch.object(sys, "unraisablehook", unraisable.append):
            a = wp.from_dlpack(capsule)
            assert_np_equal(a.numpy(), values)
            del a
            gc.collect()

        self.assertEqual(unraisable, [])

    def test_dlpack_import_keeps_source_alive(self):
        """Verify that an imported NumPy array stays referenced until the array and its views are gone."""
        wp.init()
        source = np.arange(16, dtype=np.float32)
        gc.collect()
        baseline = sys.getrefcount(source)

        a = wp.from_dlpack(source)
        self.assertGreater(sys.getrefcount(source), baseline)

        view = a[1:]
        del a
        gc.collect()
        self.assertGreater(sys.getrefcount(source), baseline)

        del view
        gc.collect()
        self.assertEqual(sys.getrefcount(source), baseline)

    def test_dlpack_failed_import_keeps_capsule(self):
        """Verify that a tensor that cannot be imported stays owned by its capsule."""
        wp.init()
        calls = []
        deleter = _DLPackDeleter(calls.append)
        capsule, _keep = _make_dlpack_capsule(
            np.arange(16, dtype=np.float32), (8,), code=DLDataTypeCode.kDLComplex, bits=64, deleter=deleter
        )

        with self.assertRaisesRegex(RuntimeError, "Warp does not support complex types"):
            wp.from_dlpack(capsule)
        gc.collect()

        self.assertTrue(wp._src.dlpack.PyCapsule_IsValid(capsule, b"dltensor"))
        self.assertEqual(calls, [])

    def test_dlpack_reused_capsule_raises(self):
        """Verify that a capsule can be imported only once."""
        capsule = wp.to_dlpack(wp.zeros(16, dtype=wp.float32, device="cpu"))
        a = wp.from_dlpack(capsule)
        self.assertEqual(a.shape, (16,))

        with self.assertRaisesRegex(TypeError, "Expected a valid DLPack capsule, got PyCapsule"):
            wp.from_dlpack(capsule)

    def test_dlpack_import_without_runtime_raises(self):
        """Verify that an import before ``wp.init()`` raises a clear error and leaves the capsule unused."""
        script = (
            "import ctypes\n"
            "import numpy as np\n"
            "import warp as wp\n"
            "capsule = np.arange(16, dtype=np.float32).__dlpack__()\n"
            "try:\n"
            "    wp.from_dlpack(capsule)\n"
            "except RuntimeError as error:\n"
            "    print(error)\n"
            "is_valid = ctypes.pythonapi.PyCapsule_IsValid\n"
            "is_valid.argtypes = (ctypes.py_object, ctypes.c_char_p)\n"
            "print(is_valid(capsule, b'dltensor'))\n"
        )

        result = subprocess.run(
            [sys.executable, "-c", script], check=False, capture_output=True, text=True, timeout=120
        )

        self.assertEqual(result.returncode, 0, msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}")
        self.assertEqual(
            result.stdout.splitlines(),
            [
                "DLPack device conversion requires an initialized Warp runtime, got runtime=None. Call wp.init() first",
                "1",
            ],
        )


devices = get_test_devices()

add_function_test(TestDLPack, "test_dlpack_warp_to_warp", test_dlpack_warp_to_warp, devices=devices)
add_function_test(TestDLPack, "test_dlpack_byte_offset", test_dlpack_byte_offset, devices=devices)
add_function_test(TestDLPack, "test_dlpack_bool_round_trip", test_dlpack_bool_round_trip, devices=devices)
add_function_test(TestDLPack, "test_dlpack_bool_aliases", test_dlpack_bool_aliases, devices=devices)
add_function_test(
    TestDLPack, "test_dlpack_incompatible_dtype_error", test_dlpack_incompatible_dtype_error, devices=devices
)
add_function_test(
    TestDLPack, "test_dlpack_unsupported_source_device_error", test_dlpack_unsupported_source_device_error, devices=None
)
add_function_test(TestDLPack, "test_dlpack_dtypes_and_shapes", test_dlpack_dtypes_and_shapes, devices=devices)
add_function_test(TestDLPack, "test_dlpack_stream_arg", test_dlpack_stream_arg, devices=devices)
add_function_test(TestDLPack, "test_dlpack_import_layouts", test_dlpack_import_layouts, devices=devices)
add_function_test(
    TestDLPack, "test_dlpack_import_matches_constructor", test_dlpack_import_matches_constructor, devices=devices
)
add_function_test(
    TestDLPack,
    "test_dlpack_managed_import",
    test_dlpack_managed_import,
    devices=get_cuda_test_devices(),
)

# bfloat16 tests require arch >= 80
bf16_devices = [d for d in devices if d.is_cpu or (d.is_cuda and d.arch >= 80)]
if bf16_devices:
    add_function_test(TestDLPack, "test_dlpack_bf16_round_trip", test_dlpack_bf16_round_trip, devices=bf16_devices)

# torch interop via dlpack
try:
    import torch
    import torch.utils.dlpack
except Exception as error:
    print(f"Skipping Torch DLPack tests due to exception: {error}")
else:
    torch_candidate_devices = get_test_devices()

    @cache
    def _torch_device_error(device_alias):
        device = wp.get_device(device_alias)
        try:
            tensor = torch.arange(10, device=wp.device_to_torch(device))
            tensor += 1
        except Exception as error:
            return f"{type(error).__name__}: {error}"
        return None

    def _check_torch_device(test, device):
        device = wp.get_device(device)
        error = _torch_device_error(device.alias)
        if error is not None:
            test.skipTest(f"Torch is unavailable on Warp device '{device}': {error}")

    if torch_candidate_devices:
        add_function_test(
            TestDLPack,
            "test_dlpack_warp_to_torch",
            test_dlpack_warp_to_torch,
            devices=torch_candidate_devices,
            device_check=_check_torch_device,
        )
        add_function_test(
            TestDLPack,
            "test_dlpack_warp_to_torch_v2",
            test_dlpack_warp_to_torch_v2,
            devices=torch_candidate_devices,
            device_check=_check_torch_device,
        )
        add_function_test(
            TestDLPack,
            "test_dlpack_torch_to_warp",
            test_dlpack_torch_to_warp,
            devices=torch_candidate_devices,
            device_check=_check_torch_device,
        )
        add_function_test(
            TestDLPack,
            "test_dlpack_torch_to_warp_v2",
            test_dlpack_torch_to_warp_v2,
            devices=torch_candidate_devices,
            device_check=_check_torch_device,
        )

# jax interop via dlpack
try:
    _import_jax_with_dlpack()
except Exception as error:
    print(f"Skipping JAX DLPack tests due to exception: {error}")
else:
    jax_candidate_devices = get_test_devices()

    @cache
    def _jax_device_error(device_alias):
        try:
            result = subprocess.run(
                [sys.executable, os.path.join(os.path.dirname(__file__), "aux_test_jax_device.py"), device_alias],
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )
        except subprocess.TimeoutExpired:
            return "JAX device probe timed out"

        if result.returncode == 0:
            return None

        output = "\n".join(part.strip() for part in (result.stdout, result.stderr) if part.strip())
        message = f"JAX device probe exited with code {result.returncode}"
        if output:
            message = f"{message}:\n{output}"

        return message

    def _check_jax_device(test, device):
        device = wp.get_device(device)
        error = _jax_device_error(device.alias)
        if error is not None:
            test.skipTest(f"JAX is unavailable on Warp device '{device}': {error}")

    if jax_candidate_devices:
        add_function_test(
            TestDLPack,
            "test_dlpack_warp_to_jax",
            test_dlpack_warp_to_jax,
            devices=jax_candidate_devices,
            device_check=_check_jax_device,
        )
        add_function_test(
            TestDLPack,
            "test_dlpack_warp_to_jax_v2",
            test_dlpack_warp_to_jax_v2,
            devices=jax_candidate_devices,
            device_check=_check_jax_device,
        )
        add_function_test(
            TestDLPack,
            "test_dlpack_jax_to_warp",
            test_dlpack_jax_to_warp,
            devices=jax_candidate_devices,
            device_check=_check_jax_device,
        )
        add_function_test(
            TestDLPack,
            "test_dlpack_jax_to_warp_v2",
            test_dlpack_jax_to_warp_v2,
            devices=jax_candidate_devices,
            device_check=_check_jax_device,
        )

# paddle interop via dlpack
try:
    import paddle
    import paddle.utils.dlpack
except Exception as error:
    print(f"Skipping Paddle DLPack tests due to exception: {error}")
else:
    paddle_candidate_devices = get_test_devices()

    @cache
    def _paddle_device_error(device_alias):
        device = wp.get_device(device_alias)
        try:
            tensor = paddle.arange(10).to(device=wp.device_to_paddle(device))
            paddle.assign(tensor + 1, tensor)
        except Exception as error:
            return f"{type(error).__name__}: {error}"
        return None

    def _check_paddle_device(test, device):
        device = wp.get_device(device)
        error = _paddle_device_error(device.alias)
        if error is not None:
            test.skipTest(f"Paddle is unavailable on Warp device '{device}': {error}")

    if paddle_candidate_devices:
        add_function_test(
            TestDLPack,
            "test_dlpack_warp_to_paddle",
            test_dlpack_warp_to_paddle,
            devices=paddle_candidate_devices,
            device_check=_check_paddle_device,
        )
        add_function_test(
            TestDLPack,
            "test_dlpack_warp_to_paddle_v2",
            test_dlpack_warp_to_paddle_v2,
            devices=paddle_candidate_devices,
            device_check=_check_paddle_device,
        )
        add_function_test(
            TestDLPack,
            "test_dlpack_paddle_to_warp",
            test_dlpack_paddle_to_warp,
            devices=paddle_candidate_devices,
            device_check=_check_paddle_device,
        )

if __name__ == "__main__":
    unittest.main(verbosity=2)
