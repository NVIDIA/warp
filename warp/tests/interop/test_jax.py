# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import concurrent.futures
import contextlib
import ctypes
import io
import os
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
import warnings
import weakref
from functools import cache, partial
from typing import Any
from unittest import mock

import numpy as np

import warp as wp
from warp.tests.interop.jax_ffi_utils import cuda_stream_callback
from warp.tests.unittest_utils import *

# Prevent JAX from preallocating GPU memory before any module-level version checks import it.
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

# default array size for tests
ARRAY_SIZE = 1024 * 1024
TILE_STORE_SIZE = 64
JAX_TILE_BLOCK_DIM = 64
JAX_SCALAR_TID_DISABLED = False
JAX_SHARD_MAP_LOCAL_DIM = 8
JAX_SHARD_MAP_MIN_VERSION = (0, 6, 1)


# Keep test kernels at module scope. Function-local @wp.kernel definitions mark
# the shared module modified during the run and trigger expensive recompilation.
# Use module="unique" when a test intentionally requires different module options.


# basic kernel with one input and output
@wp.kernel
def triple_kernel(inp: wp.array[float], output: wp.array[float]):
    tid = wp.tid()
    output[tid] = 3.0 * inp[tid]


# generic kernel with one scalar input and output
@wp.kernel(enable_backward=False)
def triple_kernel_scalar(inp: wp.array[Any], output: wp.array[Any]):
    tid = wp.tid()
    output[tid] = inp.dtype(3) * inp[tid]


# generic kernel with one vector/matrix input and output
@wp.kernel(enable_backward=False)
def triple_kernel_vecmat(inp: wp.array[Any], output: wp.array[Any]):
    tid = wp.tid()
    output[tid] = inp.dtype.dtype(3) * inp[tid]


@wp.kernel
def scale_mat_kernel(a: wp.array[wp.mat22], s: float, out: wp.array[wp.mat22]):
    tid = wp.tid()
    out[tid] = a[tid] * s


@wp.kernel
def noop_kernel(a: wp.array1d[wp.float32], b: wp.array1d[wp.float32]):
    i = wp.tid()
    b[i] = a[i]


@wp.kernel
def flatten_2d_kernel(a: wp.array2d[wp.float32], b: wp.array1d[wp.float32]):
    i = wp.tid()
    b[i] = a[i // JAX_SHARD_MAP_LOCAL_DIM, i % JAX_SHARD_MAP_LOCAL_DIM]


@wp.kernel
def inc_1d_kernel(x: wp.array[float], y: wp.array[float]):
    tid = wp.tid()
    y[tid] = x[tid] + 1.0


@wp.kernel
def inc_2d_kernel(x: wp.array2d[float], y: wp.array2d[float]):
    i, j = wp.tid()
    y[i, j] = x[i, j] + 1.0


@wp.kernel
def compile_time_dead_scalar_tid_kernel(x: wp.array[float], y: wp.array[float]):
    if JAX_SCALAR_TID_DISABLED:
        i = wp.tid()
        y[i] = x[i]


@wp.kernel
def shaped_tile_store_kernel(output: wp.array[float]):
    tile = wp.tile_ones(dtype=float, shape=TILE_STORE_SIZE)
    wp.tile_store(output, tile)


@wp.kernel(module="unique")
def ffi_tile_block_sum_kernel(output: wp.array[int]):
    i = wp.tid()
    output[i] = 0
    values = wp.tile(i)
    block_sum = wp.tile_sum(values)
    wp.tile_store(output, block_sum, offset=i)


# kernel with multiple inputs and outputs
@wp.kernel
def multiarg_kernel(
    # inputs
    a: wp.array[float],
    b: wp.array[float],
    c: wp.array[float],
    # outputs
    ab: wp.array[float],
    bc: wp.array[float],
):
    tid = wp.tid()
    ab[tid] = a[tid] + b[tid]
    bc[tid] = b[tid] + c[tid]


# various types for testing
scalar_types = wp._src.types.scalar_types
vector_types = []
matrix_types = []
for dim in [2, 3, 4]:
    for T in scalar_types:
        vector_types.append(wp.types.vector(dim, T))
        matrix_types.append(wp.types.matrix((dim, dim), T))

# explicitly overload generic kernels to avoid module reloading during tests
for T in scalar_types:
    wp.overload(triple_kernel_scalar, [wp.array[T], wp.array[T]])
for T in [*vector_types, *matrix_types]:
    wp.overload(triple_kernel_vecmat, [wp.array[T], wp.array[T]])


def _jax_version():
    try:
        jax = _import_jax()
    except Exception:
        return (0, 0, 0)

    return jax.__version_info__


def _import_jax():
    import jax  # noqa: PLC0415

    return jax


def _import_jax_numpy():
    import jax.numpy as jp  # noqa: PLC0415

    return jp


class _RecordingFfiModule:
    """Minimal Warp module stand-in that records ``load()`` calls and returns a canned result."""

    def __init__(self, load_error=None, load_result=mock.sentinel.module_exec):
        self.name = "recording_module"
        self.loaded_devices = []
        self.load_calls = []
        self.load_error = load_error
        self.load_result = load_result

    def load(self, device, block_dim=None):
        self.loaded_devices.append(device)
        self.load_calls.append((device, block_dim))
        if self.load_error is not None:
            raise self.load_error
        return self.load_result


def test_dtype_from_jax(test, device):
    jp = _import_jax_numpy()

    def test_conversions(jax_type, warp_type):
        test.assertEqual(wp.dtype_from_jax(jax_type), warp_type)
        test.assertEqual(wp.dtype_from_jax(jp.dtype(jax_type)), warp_type)

    test_conversions(jp.float16, wp.float16)
    test_conversions(jp.float32, wp.float32)
    test_conversions(jp.float64, wp.float64)
    test_conversions(jp.int8, wp.int8)
    test_conversions(jp.int16, wp.int16)
    test_conversions(jp.int32, wp.int32)
    test_conversions(jp.int64, wp.int64)
    test_conversions(jp.uint8, wp.uint8)
    test_conversions(jp.uint16, wp.uint16)
    test_conversions(jp.uint32, wp.uint32)
    test_conversions(jp.uint64, wp.uint64)
    test_conversions(jp.bool_, wp.bool)


def test_dtype_to_jax(test, device):
    jp = _import_jax_numpy()

    def test_conversions(warp_type, jax_type):
        test.assertEqual(wp.dtype_to_jax(warp_type), jax_type)

    test_conversions(wp.float16, jp.float16)
    test_conversions(wp.float32, jp.float32)
    test_conversions(wp.float64, jp.float64)
    test_conversions(wp.int8, jp.int8)
    test_conversions(wp.int16, jp.int16)
    test_conversions(wp.int32, jp.int32)
    test_conversions(wp.int64, jp.int64)
    test_conversions(wp.uint8, jp.uint8)
    test_conversions(wp.uint16, jp.uint16)
    test_conversions(wp.uint32, jp.uint32)
    test_conversions(wp.uint64, jp.uint64)
    test_conversions(wp.bool, jp.bool_)


def test_device_conversion(test, device):
    jax_device = wp.device_to_jax(device)
    warp_device = wp.device_from_jax(jax_device)
    test.assertEqual(warp_device, device)


def test_jax_kernel_basic(test, device):
    jp = _import_jax_numpy()
    jax_triple = wp.jax_kernel(triple_kernel)

    n = ARRAY_SIZE

    @jax.jit
    def f():
        x = jp.arange(n, dtype=jp.float32)
        return jax_triple(x)

    # run on the given device
    with jax.default_device(wp.device_to_jax(device)):
        y = f()

    jax.block_until_ready(y)

    result = np.asarray(y).reshape((n,))
    expected = 3 * np.arange(n, dtype=np.float32)

    assert_np_equal(result, expected)


def test_jax_kernel_scalar(test, device):
    jp = _import_jax_numpy()

    # use a smallish size to ensure arange * 3 doesn't overflow
    n = 64

    cases = []
    for T in scalar_types:
        jp_dtype = wp.dtype_to_jax(T)
        np_dtype = wp.dtype_to_numpy(T)

        kernel_instance = triple_kernel_scalar.add_overload([wp.array[T], wp.array[T]])
        jax_triple = wp.jax_kernel(kernel_instance)
        cases.append((T, jp_dtype, np_dtype, jax_triple))

    # Compile the complete type matrix together instead of once per type.
    @jax.jit
    def run_cases():
        return tuple(jax_triple(jp.arange(n, dtype=jp_dtype)) for _, jp_dtype, _, jax_triple in cases)

    with jax.default_device(wp.device_to_jax(device)):
        results = run_cases()

    jax.block_until_ready(results)

    for (T, _, np_dtype, _), jax_result in zip(cases, results, strict=True):
        with test.subTest(msg=T.__name__):
            result = np.asarray(jax_result).reshape((n,))
            expected = 3 * np.arange(n, dtype=np_dtype)

            assert_np_equal(result, expected)


def test_jax_kernel_vecmat(test, device):
    jp = _import_jax_numpy()

    cases = []
    for T in [*vector_types, *matrix_types]:
        jp_dtype = wp.dtype_to_jax(T._wp_scalar_type_)
        np_dtype = wp.dtype_to_numpy(T._wp_scalar_type_)

        # use a smallish size to ensure arange * 3 doesn't overflow
        n = 64 // T._length_
        scalar_shape = (n, *T._shape_)
        scalar_len = n * T._length_

        kernel_instance = triple_kernel_vecmat.add_overload([wp.array[T], wp.array[T]])
        jax_triple = wp.jax_kernel(kernel_instance)
        cases.append((T, jp_dtype, np_dtype, scalar_len, scalar_shape, jax_triple))

    # Compile the complete type matrix together instead of once per type.
    @jax.jit
    def run_cases():
        return tuple(
            jax_triple(jp.arange(scalar_len, dtype=jp_dtype).reshape(scalar_shape))
            for _, jp_dtype, _, scalar_len, scalar_shape, jax_triple in cases
        )

    with jax.default_device(wp.device_to_jax(device)):
        results = run_cases()

    jax.block_until_ready(results)

    for (T, _, np_dtype, scalar_len, scalar_shape, _), jax_result in zip(cases, results, strict=True):
        with test.subTest(msg=T.__name__):
            result = np.asarray(jax_result).reshape(scalar_shape)
            expected = 3 * np.arange(scalar_len, dtype=np_dtype).reshape(scalar_shape)

            assert_np_equal(result, expected)


def test_jax_kernel_multiarg(test, device):
    jp = _import_jax_numpy()
    jax_multiarg = wp.jax_kernel(multiarg_kernel, num_outputs=2)

    n = ARRAY_SIZE

    @jax.jit
    def f():
        a = jp.full(n, 1, dtype=jp.float32)
        b = jp.full(n, 2, dtype=jp.float32)
        c = jp.full(n, 3, dtype=jp.float32)
        return jax_multiarg(a, b, c)

    # run on the given device
    with jax.default_device(wp.device_to_jax(device)):
        x, y = f()

    jax.block_until_ready([x, y])

    result_x, result_y = np.asarray(x), np.asarray(y)
    expected_x = np.full(n, 3, dtype=np.float32)
    expected_y = np.full(n, 5, dtype=np.float32)

    assert_np_equal(result_x, expected_x)
    assert_np_equal(result_y, expected_y)


def test_jax_kernel_launch_dims(test, device):
    jp = _import_jax_numpy()

    n = 64
    m = 32

    # Test with 1D launch dims
    jax_inc_1d = wp.jax_kernel(
        inc_1d_kernel, launch_dims=(n - 2,)
    )  # Intentionally not the same as the first dimension of the input

    @jax.jit
    def f_1d():
        x = jp.arange(n, dtype=jp.float32)
        return jax_inc_1d(x)

    # Test with 2D launch dims
    jax_inc_2d = wp.jax_kernel(
        inc_2d_kernel, launch_dims=(n - 2, m - 2)
    )  # Intentionally not the same as the first dimension of the input

    @jax.jit
    def f_2d():
        x = jp.zeros((n, m), dtype=jp.float32) + 3.0
        return jax_inc_2d(x)

    # run on the given device
    with jax.default_device(wp.device_to_jax(device)):
        y_1d = f_1d()
        y_2d = f_2d()

    jax.block_until_ready([y_1d, y_2d])

    result_1d = np.asarray(y_1d).reshape((n - 2,))
    expected_1d = np.arange(n - 2, dtype=np.float32) + 1.0

    result_2d = np.asarray(y_2d).reshape((n - 2, m - 2))
    expected_2d = np.full((n - 2, m - 2), 4.0, dtype=np.float32)

    assert_np_equal(result_1d, expected_1d)
    assert_np_equal(result_2d, expected_2d)


def test_ffi_jax_kernel_rejects_oversized_explicit_scalar_tid_launch_dims(test, device):
    """Reject explicit oversized scalar ``wp.tid()`` dimensions during tracing."""
    jp = _import_jax_numpy()
    # Keep output allocation small so it cannot mask the launch-dimension error.
    jax_inc = wp.jax_kernel(
        inc_1d_kernel,
        launch_dims=(2**31 + 1,),
        output_dims=1,
    )

    @jax.jit
    def run():
        return jax_inc(jp.ones(1, dtype=jp.float32))

    with jax.default_device(wp.device_to_jax(device)):
        with test.assertRaisesRegex(
            ValueError, r"Warp cannot launch a kernel using wp\.tid\(\) with extent 2147483649 in dimension 0"
        ):
            run.lower()


def test_ffi_jax_kernel_rejects_oversized_explicit_tuple_tid_launch_dims(test, device):
    """Reject an explicit oversized tuple-valued ``wp.tid()`` dimension during tracing."""
    jp = _import_jax_numpy()
    jax_inc = wp.jax_kernel(
        inc_2d_kernel,
        launch_dims=(1, 2**31 + 1),
        output_dims=(1, 1),
    )

    @jax.jit
    def run():
        return jax_inc(jp.ones((1, 1), dtype=jp.float32))

    with jax.default_device(wp.device_to_jax(device)):
        with test.assertRaisesRegex(
            ValueError, r"Warp cannot launch a kernel using wp\.tid\(\) with extent 2147483649 in dimension 1"
        ):
            run.lower()


def test_ffi_jax_kernel_rejects_oversized_inferred_scalar_tid_launch_dims(test, device):
    """Reject inferred oversized scalar ``wp.tid()`` dimensions during tracing."""
    jp = _import_jax_numpy()
    # Keep output allocation small so it cannot mask the launch-dimension error.
    jax_inc = wp.jax_kernel(inc_1d_kernel, output_dims=1)

    @jax.jit
    def run(x):
        return jax_inc(x)

    # Trace the oversized input shape without allocating its storage.
    abstract_input = jax.ShapeDtypeStruct((2**31 + 1,), jp.float32)
    with jax.default_device(wp.device_to_jax(device)):
        with test.assertRaisesRegex(
            ValueError, r"Warp cannot launch a kernel using wp\.tid\(\) with extent 2147483649 in dimension 0"
        ):
            run.lower(abstract_input)


def test_ffi_jax_kernel_rejects_oversized_inferred_tuple_tid_launch_dims(test, device):
    """Reject an inferred oversized tuple-valued ``wp.tid()`` dimension during tracing."""
    jp = _import_jax_numpy()
    jax_inc = wp.jax_kernel(inc_2d_kernel, output_dims=(1, 1))

    @jax.jit
    def run(x):
        return jax_inc(x)

    abstract_input = jax.ShapeDtypeStruct((1, 2**31 + 1), jp.float32)
    with jax.default_device(wp.device_to_jax(device)):
        with test.assertRaisesRegex(
            ValueError, r"Warp cannot launch a kernel using wp\.tid\(\) with extent 2147483649 in dimension 1"
        ):
            run.lower(abstract_input)


def test_jax_kernel_accepts_oversized_compile_time_dead_scalar_tid_launch_dims(test, device):
    """Accept oversized launches when codegen removes scalar ``wp.tid()``."""
    jp = _import_jax_numpy()
    jax_noop = wp.jax_kernel(
        compile_time_dead_scalar_tid_kernel,
        launch_dims=(2**31 + 1,),
        output_dims=1,
        module_preload_mode=wp.JaxModulePreloadMode.NONE,
    )

    @jax.jit
    def run():
        return jax_noop(jp.ones(1, dtype=jp.float32))

    with jax.default_device(wp.device_to_jax(device)):
        test.assertIsNotNone(run.lower())


def test_ffi_jax_kernel_validates_all_target_block_dims_during_tracing(test, device):
    """Validate platform-neutral tracing against CPU and CUDA block sizes."""
    from warp._src.jax import ffi as ffi_module  # noqa: PLC0415

    jp = _import_jax_numpy()
    configured_block_dim = 64
    jax_noop = wp.jax_kernel(
        compile_time_dead_scalar_tid_kernel,
        launch_dims=(2**31 + 1,),
        output_dims=1,
        block_dim=configured_block_dim,
        module_preload_mode=wp.JaxModulePreloadMode.NONE,
    )

    def run():
        return jax_noop(jp.ones(1, dtype=jp.float32))

    with (
        warnings.catch_warnings(),
        mock.patch.object(
            ffi_module,
            "_build_kernel_launch_bounds",
            wraps=ffi_module._build_kernel_launch_bounds,
        ) as build_bounds,
    ):
        warnings.simplefilter("ignore", DeprecationWarning)
        lowered = jax.jit(run, device=wp.device_to_jax(device)).lower()

    test.assertIsNotNone(lowered)
    observed_block_dims = {call.args[2] for call in build_bounds.call_args_list}
    test.assertEqual(observed_block_dims, {1, configured_block_dim})


# =========================================================================================================
# JAX FFI
# =========================================================================================================


@wp.kernel
def add_kernel(a: wp.array[float], b: wp.array[float], output: wp.array[float]):
    tid = wp.tid()
    output[tid] = a[tid] + b[tid]


@wp.kernel
def add2d_kernel(a: wp.array2d[float], b: wp.array2d[float], output: wp.array2d[float]):
    i, j = wp.tid()
    output[i, j] = a[i, j] + b[i, j]


@wp.kernel
def axpy_kernel(x: wp.array[float], y: wp.array[float], alpha: float, out: wp.array[float]):
    tid = wp.tid()
    out[tid] = alpha * x[tid] + y[tid]


@wp.kernel
def sincos_kernel(angle: wp.array[float], sin_out: wp.array[float], cos_out: wp.array[float]):
    tid = wp.tid()
    sin_out[tid] = wp.sin(angle[tid])
    cos_out[tid] = wp.cos(angle[tid])


@wp.kernel
def diagonal_kernel(output: wp.array[wp.mat33]):
    tid = wp.tid()
    d = float(tid + 1)
    output[tid] = wp.mat33(d, 0.0, 0.0, 0.0, d * 2.0, 0.0, 0.0, 0.0, d * 3.0)


@wp.kernel
def scale_kernel(a: wp.array[float], s: float, output: wp.array[float]):
    tid = wp.tid()
    output[tid] = a[tid] * s


@wp.kernel
def scale_vec_kernel(a: wp.array[wp.vec2], s: float, output: wp.array[wp.vec2]):
    tid = wp.tid()
    output[tid] = a[tid] * s


@wp.kernel
def accum_kernel(a: wp.array[float], b: wp.array[float]):
    tid = wp.tid()
    b[tid] += a[tid]


@wp.kernel
def matmul_kernel(
    a: wp.array2d[float],  # NxK
    b: wp.array2d[float],  # KxM
    c: wp.array2d[float],  # NxM
):
    # launch dims should be (N, M)
    i, j = wp.tid()
    N = a.shape[0]
    K = a.shape[1]
    M = b.shape[1]
    if i < N and j < M:
        s = wp.float32(0)
        for k in range(K):
            s += a[i, k] * b[k, j]
        c[i, j] = s


@wp.kernel
def in_out_kernel(
    a: wp.array[float],  # input only
    b: wp.array[float],  # input and output
    c: wp.array[float],  # output only
):
    tid = wp.tid()
    b[tid] += a[tid]
    c[tid] = 2.0 * a[tid]


@wp.kernel
def multi_out_kernel(a: wp.array[float], b: wp.array[float], s: float, c: wp.array[float], d: wp.array[float]):
    tid = wp.tid()
    c[tid] = a[tid] + b[tid]
    d[tid] = s * a[tid]


@wp.kernel
def multi_out_kernel_v2(a: wp.array[float], b: wp.array[float], s: float, c: wp.array[float], d: wp.array[float]):
    tid = wp.tid()
    c[tid] = a[tid] * a[tid]
    d[tid] = a[tid] * b[tid] * s


@wp.kernel
def multi_out_kernel_v3(a: wp.array[float], b: wp.array[float], s: float, c: wp.array[float], d: wp.array[float]):
    tid = wp.tid()
    c[tid] = a[tid] ** 2.0
    d[tid] = a[tid] * b[tid] * s


@wp.kernel
def scale_sum_square_kernel(a: wp.array[float], b: wp.array[float], s: float, c: wp.array[float]):
    tid = wp.tid()
    c[tid] = (a[tid] * s + b[tid]) ** 2.0


@wp.kernel(module="unique")
def block_dim_scale_kernel(a: wp.array[float], b: wp.array[float]):
    tid = wp.tid()
    b[tid] = a[tid] * float(wp.block_dim())


# Kernels using subscript-style type hints (wp.array[dtype] syntax)
@wp.kernel
def add_kernel_subscript(a: wp.array[float], b: wp.array[float], output: wp.array[float]):
    tid = wp.tid()
    output[tid] = a[tid] + b[tid]


@wp.kernel
def scale_vec_kernel_subscript(a: wp.array[wp.vec2], s: float, output: wp.array[wp.vec2]):
    tid = wp.tid()
    output[tid] = a[tid] * s


@wp.kernel
def scale_sum_square_kernel_subscript(a: wp.array[float], b: wp.array[float], s: float, c: wp.array[float]):
    tid = wp.tid()
    c[tid] = (a[tid] * s + b[tid]) ** 2.0


# The Python function to call.
# Note the argument annotations, just like Warp kernels.
def scale_func(
    # inputs
    a: wp.array[float],
    b: wp.array[wp.vec2],
    s: float,
    # outputs
    c: wp.array[float],
    d: wp.array[wp.vec2],
):
    wp.launch(scale_kernel, dim=a.shape, inputs=[a, s], outputs=[c])
    wp.launch(scale_vec_kernel, dim=b.shape, inputs=[b, s], outputs=[d])


def in_out_func(
    a: wp.array[float],  # input only
    b: wp.array[float],  # input and output
    c: wp.array[float],  # output only
):
    wp.launch(scale_kernel, dim=a.size, inputs=[a, 2.0], outputs=[c])
    wp.launch(accum_kernel, dim=a.size, inputs=[a, b])  # modifies `b`


def cache_key_output_first_func(
    inp: wp.array[float],
    output: wp.array[float],
):
    """Write three times ``inp`` to ``output`` for cache-key tests."""
    wp.launch(triple_kernel, dim=inp.shape, inputs=[inp], outputs=[output])


def cache_key_in_out_first_func(
    a: wp.array1d[wp.float32],
    b: wp.array1d[wp.float32],
):
    """Copy ``a`` to ``b`` for input-output-first cache-key tests."""
    wp.launch(noop_kernel, dim=a.shape, inputs=[a], outputs=[b])


def cache_key_staging_func(
    a: wp.array[float],
    b: wp.array[float],
    c: wp.array[float],
    d: wp.array[float],
):
    """Copy two inputs into separate outputs for staging cache-key tests."""
    wp.copy(c, a)
    wp.copy(d, b)


def cache_key_two_in_out_func(
    a: wp.array[float],
    b: wp.array[float],
    c: wp.array[float],
):
    """Copy ``a`` to ``c`` while exposing ``a`` and ``b`` as cache-key candidates."""
    wp.copy(c, a)


def double_func(
    # inputs
    a: wp.array[float],
    # outputs
    b: wp.array[float],
):
    wp.launch(scale_kernel, dim=a.shape, inputs=[a, 2.0], outputs=[b])


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_add(test, device):
    """Call an FFI kernel with two inputs and one output."""
    jp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    jax_add = jax_kernel(add_kernel)

    @jax.jit
    def f():
        n = ARRAY_SIZE
        a = jp.arange(n, dtype=jp.float32)
        b = jp.ones(n, dtype=jp.float32)
        return jax_add(a, b)

    with jax.default_device(wp.device_to_jax(device)):
        (y,) = f()

    jax.block_until_ready(y)

    result = np.asarray(y)
    expected = np.arange(1, ARRAY_SIZE + 1, dtype=np.float32)

    assert_np_equal(result, expected)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_sincos(test, device):
    """Call an FFI kernel with one input and two outputs."""
    jp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    jax_sincos = jax_kernel(sincos_kernel, num_outputs=2)

    n = ARRAY_SIZE

    @jax.jit
    def f():
        a = jp.linspace(0, 2 * jp.pi, n, dtype=jp.float32)
        return jax_sincos(a)

    with jax.default_device(wp.device_to_jax(device)):
        s, c = f()

    jax.block_until_ready([s, c])

    result_s = np.asarray(s)
    result_c = np.asarray(c)

    a = np.linspace(0, 2 * np.pi, n, dtype=np.float32)
    expected_s = np.sin(a)
    expected_c = np.cos(a)

    assert_np_equal(result_s, expected_s, tol=1e-4)
    assert_np_equal(result_c, expected_c, tol=1e-4)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_diagonal(test, device):
    """Call an FFI kernel with no inputs and one output."""
    jax_kernel = wp.jax_kernel

    jax_diagonal = jax_kernel(diagonal_kernel)

    @jax.jit
    def f():
        # launch dimensions determine output size
        return jax_diagonal(launch_dims=4)

    with jax.default_device(wp.device_to_jax(device)):
        (d,) = f()

    jax.block_until_ready(d)

    result = np.asarray(d)
    expected = np.array(
        [
            [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]],
            [[2.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 6.0]],
            [[3.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 9.0]],
            [[4.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 12.0]],
        ],
        dtype=np.float32,
    )

    assert_np_equal(result, expected)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_in_out(test, device):
    """Call an FFI kernel with input-output arguments."""
    jp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    jax_func = jax_kernel(in_out_kernel, num_outputs=2, in_out_argnames=["b"])

    f = jax.jit(jax_func)

    with jax.default_device(wp.device_to_jax(device)):
        a = jp.ones(ARRAY_SIZE, dtype=jp.float32)
        b = jp.arange(ARRAY_SIZE, dtype=jp.float32)
        b, c = f(a, b)

    jax.block_until_ready([b, c])

    assert_np_equal(b, np.arange(1, ARRAY_SIZE + 1, dtype=np.float32))
    assert_np_equal(c, np.full(ARRAY_SIZE, 2, dtype=np.float32))


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_cache_argnames(test, device):
    """Verify kernel cache identity includes input-output argument names."""
    jax = _import_jax()
    jp = _import_jax_numpy()
    size = 8

    # Use distinct existing kernels to isolate both registry construction orders
    # without adding kernels to the shared module's cold compilation.
    cases = (
        (triple_kernel, "output", 3.0, False),
        (noop_kernel, "b", 1.0, True),
    )

    with jax.default_device(wp.device_to_jax(device)):
        for kernel, in_out_argname, expected_scale, in_out_first in cases:
            with test.subTest(kernel=kernel.key, in_out_first=in_out_first):
                if in_out_first:
                    in_out = wp.jax_kernel(kernel, num_outputs=1, in_out_argnames=[in_out_argname])
                    output_only = wp.jax_kernel(kernel, num_outputs=1)
                else:
                    output_only = wp.jax_kernel(kernel, num_outputs=1)
                    in_out = wp.jax_kernel(kernel, num_outputs=1, in_out_argnames=[in_out_argname])

                # Different ABI selections need distinct wrappers, while repeated
                # and empty/default configurations must reuse existing wrappers.
                test.assertIsNot(output_only, in_out)
                test.assertIs(output_only, wp.jax_kernel(kernel, num_outputs=1))
                test.assertIs(output_only, wp.jax_kernel(kernel, num_outputs=1, in_out_argnames=[]))
                test.assertIs(
                    in_out,
                    wp.jax_kernel(kernel, num_outputs=1, in_out_argnames=[in_out_argname]),
                )

                # Execute both ABIs because object identity alone cannot expose a
                # stale input count retained from the first cached wrapper.
                a = jp.arange(size, dtype=jp.float32)
                output_buffer = jp.full(size, -1.0, dtype=jp.float32)
                (output_result,) = jax.jit(output_only)(a)
                (in_out_result,) = jax.jit(in_out)(a, output_buffer)
                jax.block_until_ready((output_result, in_out_result))

                expected = np.arange(size, dtype=np.float32) * expected_scale
                np.testing.assert_allclose(np.asarray(output_result), expected)
                np.testing.assert_allclose(np.asarray(in_out_result), expected)

        # A valid cached wrapper must not hide validation errors in later
        # configurations.
        with test.assertRaisesRegex(ValueError, "must not contain duplicate names"):
            wp.jax_kernel(
                triple_kernel,
                num_outputs=1,
                in_out_argnames=["output", "output"],
            )

        with test.assertRaisesRegex(ValueError, "in_out arguments should be placed before output-only arguments"):
            wp.jax_kernel(
                multiarg_kernel,
                num_outputs=2,
                in_out_argnames=["bc"],
            )

        with test.assertRaisesRegex(ValueError, "did not match any function argument names"):
            wp.jax_kernel(
                triple_kernel,
                num_outputs=1,
                in_out_argnames=["missing"],
            )


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_scale_vec_constant(test, device):
    """Scale vectors in an FFI kernel with a constant scalar."""
    jp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    jax_scale_vec = jax_kernel(scale_vec_kernel)

    @jax.jit
    def f():
        a = jp.arange(ARRAY_SIZE, dtype=jp.float32).reshape((ARRAY_SIZE // 2, 2))  # array of vec2
        s = 2.0
        return jax_scale_vec(a, s)

    with jax.default_device(wp.device_to_jax(device)):
        (b,) = f()

    jax.block_until_ready(b)

    expected = 2 * np.arange(ARRAY_SIZE, dtype=np.float32).reshape((ARRAY_SIZE // 2, 2))

    assert_np_equal(b, expected)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_scale_vec_static(test, device):
    # multiply vectors by scalar (static arg)
    jp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    jax_scale_vec = jax_kernel(scale_vec_kernel)

    # NOTE: scalar arguments must be static compile-time constants
    @partial(jax.jit, static_argnames=["s"])
    def f(a, s):
        return jax_scale_vec(a, s)

    a = jp.arange(ARRAY_SIZE, dtype=jp.float32).reshape((ARRAY_SIZE // 2, 2))  # array of vec2
    s = 3.0

    with jax.default_device(wp.device_to_jax(device)):
        (b,) = f(a, s)

    jax.block_until_ready(b)

    expected = 3 * np.arange(ARRAY_SIZE, dtype=np.float32).reshape((ARRAY_SIZE // 2, 2))

    assert_np_equal(b, expected)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_launch_dims_default(test, device):
    """Specify default FFI kernel launch dimensions."""
    jp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    N, M, K = 3, 4, 2

    jax_matmul = jax_kernel(matmul_kernel, launch_dims=(N, M))

    @jax.jit
    def f():
        a = jp.full((N, K), 2, dtype=jp.float32)
        b = jp.full((K, M), 3, dtype=jp.float32)

        # use default launch dims
        return jax_matmul(a, b)

    with jax.default_device(wp.device_to_jax(device)):
        (result,) = f()

    jax.block_until_ready(result)

    expected = np.full((3, 4), 12, dtype=np.float32)

    test.assertEqual(result.shape, expected.shape)
    assert_np_equal(result, expected)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_launch_dims_custom(test, device):
    """Specify FFI kernel launch dimensions per call."""
    jp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    jax_matmul = jax_kernel(matmul_kernel)

    @jax.jit
    def f():
        N1, M1, K1 = 3, 4, 2
        a1 = jp.full((N1, K1), 2, dtype=jp.float32)
        b1 = jp.full((K1, M1), 3, dtype=jp.float32)

        # use custom launch dims
        result1 = jax_matmul(a1, b1, launch_dims=(N1, M1))

        N2, M2, K2 = 4, 3, 2
        a2 = jp.full((N2, K2), 2, dtype=jp.float32)
        b2 = jp.full((K2, M2), 3, dtype=jp.float32)

        # use different custom launch dims
        result2 = jax_matmul(a2, b2, launch_dims=(N2, M2))

        return result1[0], result2[0]

    with jax.default_device(wp.device_to_jax(device)):
        result1, result2 = f()

    jax.block_until_ready([result1, result2])

    expected1 = np.full((3, 4), 12, dtype=np.float32)
    expected2 = np.full((4, 3), 12, dtype=np.float32)

    test.assertEqual(result1.shape, expected1.shape)
    test.assertEqual(result2.shape, expected2.shape)
    assert_np_equal(result1, expected1)
    assert_np_equal(result2, expected2)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
def test_ffi_jax_kernel_block_dim_tile(test, device):
    jax = _import_jax()

    thread_count = 256
    for block_dim in (JAX_TILE_BLOCK_DIM, 2 * JAX_TILE_BLOCK_DIM):
        with test.subTest(block_dim=block_dim):
            jax_block_sum = wp.jax_kernel(
                ffi_tile_block_sum_kernel,
                launch_dims=thread_count,
                output_dims=thread_count,
                block_dim=block_dim,
            )

            with jax.default_device(wp.device_to_jax(device)):
                (result,) = jax.jit(jax_block_sum)()

            jax.block_until_ready(result)
            expected = np.zeros(thread_count, dtype=np.int32)
            for offset in range(0, thread_count, block_dim):
                expected[offset] = np.arange(offset, offset + block_dim, dtype=np.int32).sum()
            assert_np_equal(np.asarray(result), expected)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_callable_scale_constant(test, device):
    """Scale two arrays in an FFI callable with a constant."""
    jp = _import_jax_numpy()

    jax_callable = wp.jax_callable

    jax_func = jax_callable(scale_func, num_outputs=2)

    @jax.jit
    def f():
        # inputs
        a = jp.arange(ARRAY_SIZE, dtype=jp.float32)
        b = jp.arange(ARRAY_SIZE, dtype=jp.float32).reshape((ARRAY_SIZE // 2, 2))  # wp.vec2
        s = 2.0

        # output shapes
        output_dims = {"c": a.shape, "d": b.shape}

        c, d = jax_func(a, b, s, output_dims=output_dims)

        return c, d

    with jax.default_device(wp.device_to_jax(device)):
        result1, result2 = f()

    jax.block_until_ready([result1, result2])

    expected1 = 2 * np.arange(ARRAY_SIZE, dtype=np.float32)
    expected2 = 2 * np.arange(ARRAY_SIZE, dtype=np.float32).reshape((ARRAY_SIZE // 2, 2))

    assert_np_equal(result1, expected1)
    assert_np_equal(result2, expected2)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_callable_scale_static(test, device):
    """Scale two arrays in an FFI callable with a static argument."""
    jp = _import_jax_numpy()

    jax_callable = wp.jax_callable

    jax_func = jax_callable(scale_func, num_outputs=2)

    # NOTE: scalar arguments must be static compile-time constants
    @partial(jax.jit, static_argnames=["s"])
    def f(a, b, s):
        # output shapes
        output_dims = {"c": a.shape, "d": b.shape}

        c, d = jax_func(a, b, s, output_dims=output_dims)

        return c, d

    with jax.default_device(wp.device_to_jax(device)):
        # inputs
        a = jp.arange(ARRAY_SIZE, dtype=jp.float32)
        b = jp.arange(ARRAY_SIZE, dtype=jp.float32).reshape((ARRAY_SIZE // 2, 2))  # wp.vec2
        s = 3.0
        result1, result2 = f(a, b, s)

    jax.block_until_ready([result1, result2])

    expected1 = 3 * np.arange(ARRAY_SIZE, dtype=np.float32)
    expected2 = 3 * np.arange(ARRAY_SIZE, dtype=np.float32).reshape((ARRAY_SIZE // 2, 2))

    assert_np_equal(result1, expected1)
    assert_np_equal(result2, expected2)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_callable_in_out(test, device):
    """Call an FFI callable with input-output arguments."""
    jp = _import_jax_numpy()

    jax_callable = wp.jax_callable

    jax_func = jax_callable(in_out_func, num_outputs=2, in_out_argnames=["b"])

    f = jax.jit(jax_func)

    with jax.default_device(wp.device_to_jax(device)):
        a = jp.ones(ARRAY_SIZE, dtype=jp.float32)
        b = jp.arange(ARRAY_SIZE, dtype=jp.float32)
        b, c = f(a, b)

    jax.block_until_ready([b, c])

    assert_np_equal(b, np.arange(1, ARRAY_SIZE + 1, dtype=np.float32))
    assert_np_equal(c, np.full(ARRAY_SIZE, 2, dtype=np.float32))


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_callable_cache_argnames(test, device):
    """Verify callable cache identity includes input-output argument names."""
    jax = _import_jax()
    jp = _import_jax_numpy()
    size = 8

    # Use distinct callables to isolate both registry construction orders. Each
    # launches an existing kernel to avoid extra shared-module cold compilation.
    cases = (
        (cache_key_output_first_func, "output", 3.0, False),
        (cache_key_in_out_first_func, "b", 1.0, True),
    )

    with jax.default_device(wp.device_to_jax(device)):
        for func, in_out_argname, expected_scale, in_out_first in cases:
            with test.subTest(func=func.__name__, in_out_first=in_out_first):
                if in_out_first:
                    in_out = wp.jax_callable(func, num_outputs=1, in_out_argnames=[in_out_argname])
                    output_only = wp.jax_callable(func, num_outputs=1)
                else:
                    output_only = wp.jax_callable(func, num_outputs=1)
                    in_out = wp.jax_callable(func, num_outputs=1, in_out_argnames=[in_out_argname])

                # Different ABI selections need distinct wrappers, while repeated
                # and empty/default configurations must reuse existing wrappers.
                test.assertIsNot(output_only, in_out)
                test.assertIs(output_only, wp.jax_callable(func, num_outputs=1))
                test.assertIs(output_only, wp.jax_callable(func, num_outputs=1, in_out_argnames=[]))
                test.assertIs(
                    in_out,
                    wp.jax_callable(func, num_outputs=1, in_out_argnames=[in_out_argname]),
                )

                # Execute both ABIs because object identity alone cannot expose a
                # stale input count retained from the first cached wrapper.
                a = jp.arange(size, dtype=jp.float32)
                output_buffer = jp.full(size, -1.0, dtype=jp.float32)
                (output_result,) = jax.jit(output_only)(a)
                (in_out_result,) = jax.jit(in_out)(a, output_buffer)
                jax.block_until_ready((output_result, in_out_result))

                expected = np.arange(size, dtype=np.float32) * expected_scale
                np.testing.assert_allclose(np.asarray(output_result), expected)
                np.testing.assert_allclose(np.asarray(in_out_result), expected)

        # A valid cached wrapper must not hide validation errors in later
        # configurations.
        with test.assertRaisesRegex(ValueError, "must not contain duplicate names"):
            wp.jax_callable(
                cache_key_output_first_func,
                num_outputs=1,
                in_out_argnames=["output", "output"],
            )

        with test.assertRaisesRegex(ValueError, "in_out arguments should be placed before output-only arguments"):
            wp.jax_callable(
                cache_key_staging_func,
                num_outputs=2,
                in_out_argnames=["d"],
            )

        with test.assertRaisesRegex(ValueError, "did not match any function argument names"):
            wp.jax_callable(
                cache_key_output_first_func,
                num_outputs=1,
                in_out_argnames=["missing"],
            )


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_callable_cache_stage_argnames(test, device):
    """Verify callable cache identity includes staging and ordered input-output names."""
    jax = _import_jax()

    with jax.default_device(wp.device_to_jax(device)):
        # Staging selections are wrapper state, so only identical selections may
        # reuse a cache entry.
        first = wp.jax_callable(
            cache_key_staging_func,
            num_outputs=2,
            graph_mode=wp.JaxCallableGraphMode.WARP_STAGED,
            stage_in_argnames=["a"],
            stage_out_argnames=["c"],
        )
        repeated = wp.jax_callable(
            cache_key_staging_func,
            num_outputs=2,
            graph_mode=wp.JaxCallableGraphMode.WARP_STAGED,
            stage_in_argnames=["a"],
            stage_out_argnames=["c"],
        )
        second = wp.jax_callable(
            cache_key_staging_func,
            num_outputs=2,
            graph_mode=wp.JaxCallableGraphMode.WARP_STAGED,
            stage_in_argnames=["b"],
            stage_out_argnames=["d"],
        )

        test.assertIs(first, repeated)
        test.assertIsNot(first, second)
        test.assertEqual(first.stage_in_argnames, {"a"})
        test.assertEqual(first.stage_out_argnames, {"c"})
        test.assertEqual(second.stage_in_argnames, {"b"})
        test.assertEqual(second.stage_out_argnames, {"d"})

        # Empty staging selections intentionally normalize to the absent/default
        # selection.
        absent = wp.jax_callable(
            cache_key_staging_func,
            num_outputs=2,
            graph_mode=wp.JaxCallableGraphMode.WARP_STAGED,
        )
        empty = wp.jax_callable(
            cache_key_staging_func,
            num_outputs=2,
            graph_mode=wp.JaxCallableGraphMode.WARP_STAGED,
            stage_in_argnames=[],
            stage_out_argnames=[],
        )
        test.assertIs(absent, empty)

        # Preserve caller order in the cache key even though current wrapper
        # behavior uses set membership for these names.
        ordered = wp.jax_callable(
            cache_key_two_in_out_func,
            num_outputs=3,
            in_out_argnames=["a", "b"],
        )
        permuted = wp.jax_callable(
            cache_key_two_in_out_func,
            num_outputs=3,
            in_out_argnames=["b", "a"],
        )
        test.assertIsNot(ordered, permuted)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
def test_ffi_jax_callable_clear_staged_cache(test, device):
    """Clearing per-stream staging releases the buffers and refreshes setup-time inputs."""
    jax = _import_jax()
    jax_device = wp.device_to_jax(device)
    buffers = []

    def copy_inputs(a: wp.array[float], b: wp.array[float], c: wp.array[float], d: wp.array[float]):
        buffers.append(weakref.ref(b))
        cache_key_staging_func(a, b, c, d)

    callback = wp.jax_callable(
        copy_inputs, num_outputs=2, stage_in_argnames=["a"], graph_mode=wp.JaxCallableGraphMode.WARP_STAGED_EX
    )
    run = jax.jit(callback)
    values = jax.device_put(np.arange(8, dtype=np.float32), jax_device)
    np.testing.assert_array_equal(run(values, values + 1)[1], values + 1)
    wp.clear_jax_callable_graph_cache(callback)
    np.testing.assert_array_equal(run(values, values + 2)[1], values + 1)
    test.assertEqual(len(buffers), 1)

    current = next((other for other in jax_cuda_candidate_devices if other != device), device)
    with wp.ScopedDevice(current):
        wp.clear_jax_callable_graph_cache(callback, include_staged=True)
        test.assertEqual(wp.get_cuda_device(), current)
    test.assertIsNone(buffers[0]())
    np.testing.assert_array_equal(run(values, values + 3)[1], values + 3)
    test.assertEqual(len(buffers), 2)
    wp.clear_jax_callable_graph_cache(include_staged=True)
    test.assertIsNone(buffers[1]())


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
def test_ffi_jax_callable_graph_cache(test, device):
    """Test FFI callable graph-cache limits."""
    jax = _import_jax()
    jp = _import_jax_numpy()

    default_graph_cache_max = wp._src.jax.ffi.JAX_CALLABLE_DEFAULT_GRAPH_CACHE_MAX
    wp.load_module(module=scale_kernel.module, device=device)
    old_force_module_load = wp.config.enable_graph_capture_module_load_by_default
    wp.config.enable_graph_capture_module_load_by_default = False
    try:
        JaxCallableGraphMode = wp.JaxCallableGraphMode
        clear_jax_callable_graph_cache = wp.clear_jax_callable_graph_cache
        jax_callable = wp.jax_callable

        # --- test with default cache settings ---

        jax_double = jax_callable(double_func, graph_mode=JaxCallableGraphMode.WARP)
        f = jax.jit(jax_double)
        arrays = []

        test.assertEqual(jax_double.graph_cache_max, default_graph_cache_max)

        with jax.default_device(wp.device_to_jax(device)):
            for i in range(10):
                n = 10 + i
                a = jp.arange(n, dtype=jp.float32)
                (b,) = f(a)

                assert_np_equal(b, 2 * np.arange(n, dtype=np.float32))

                # ensure graph cache is always growing
                test.assertEqual(jax_double.graph_cache_size, i + 1)

                # keep JAX array alive to prevent the memory from being reused, thus forcing a new graph capture each time
                arrays.append(a)

        jax_double_none = jax_callable(double_func, graph_mode=JaxCallableGraphMode.WARP, graph_cache_max=None)
        test.assertIsNone(jax_double_none.graph_cache_max)

        # --- test clearing one callable's cache ---

        clear_jax_callable_graph_cache(jax_double)

        test.assertEqual(jax_double.graph_cache_size, 0)

        # --- test with a custom cache limit ---

        graph_cache_max = 5
        jax_double = jax_callable(double_func, graph_mode=JaxCallableGraphMode.WARP, graph_cache_max=graph_cache_max)
        f = jax.jit(jax_double)
        arrays = []

        test.assertEqual(jax_double.graph_cache_max, graph_cache_max)

        with jax.default_device(wp.device_to_jax(device)):
            for i in range(10):
                n = 10 + i
                a = jp.arange(n, dtype=jp.float32)
                (b,) = f(a)

                assert_np_equal(b, 2 * np.arange(n, dtype=np.float32))

                # ensure graph cache size is capped
                test.assertEqual(jax_double.graph_cache_size, min(i + 1, graph_cache_max))

                # keep JAX array alive to prevent the memory from being reused, thus forcing a new graph capture
                arrays.append(a)

        # --- test clearing all callables' caches ---

        clear_jax_callable_graph_cache()

        with wp._src.jax.ffi._FFI_REGISTRY_LOCK:
            for c in wp._src.jax.ffi._FFI_CALLABLE_REGISTRY.values():
                test.assertEqual(c.graph_cache_size, 0)

    finally:
        wp.config.enable_graph_capture_module_load_by_default = old_force_module_load


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
def test_ffi_jax_callable_staged_setup_retry(test, device):
    """Retry on the same stream with fresh inputs and the original staging buffers."""
    jax = _import_jax()
    jax_device = wp.device_to_jax(device)
    captures = []

    def copy_inputs(a: wp.array[float], b: wp.array[float], c: wp.array[float], d: wp.array[float]):
        captures.append((a.ptr, b.ptr, c.ptr, d.ptr))
        cache_key_staging_func(a, b, c, d)

    callback = wp.jax_callable(
        copy_inputs,
        num_outputs=2,
        stage_in_argnames=["a"],
        graph_mode=wp.JaxCallableGraphMode.WARP_STAGED_EX,
        vmap_method="broadcast_all",
    )
    run = jax.jit(callback)
    values = np.arange(8, dtype=np.float32)

    def inputs(offset):
        return jax.device_put(values + offset, jax_device), jax.device_put(values + 10 * offset, jax_device)

    with (
        mock.patch.object(wp._src.context.runtime.core, "wp_cuda_graph_create_exec", return_value=False),
        contextlib.redirect_stdout(io.StringIO()),
        test.assertRaisesRegex(Exception, "Graph creation error"),
    ):
        jax.block_until_ready(run(*inputs(1)))

    # Batching the jitted call preserves the call ID and changes the buffer shapes.
    batched = jax.device_put(np.stack([values, values + 1]), jax_device)
    dynamic, initial = jax.vmap(run)(batched, batched + 10)
    np.testing.assert_array_equal(dynamic, batched)
    np.testing.assert_array_equal(initial, batched + 10)

    for offset in (2, 3):
        dynamic, initial = run(*inputs(offset))
        np.testing.assert_array_equal(dynamic, values + offset)
        np.testing.assert_array_equal(initial, values + 20)
    test.assertEqual(len(captures), 3)
    test.assertEqual(captures[0], captures[2])


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
def test_ffi_jax_callable_selective_staged_inputs(test, device):
    jax = _import_jax()
    jnp = _import_jax_numpy()
    jax_device = wp.device_to_jax(device)
    for mode in (wp.JaxCallableGraphMode.WARP_STAGED, wp.JaxCallableGraphMode.WARP_STAGED_EX):
        with test.subTest(graph_mode=mode):
            callback = wp.jax_callable(cache_key_staging_func, num_outputs=2, stage_in_argnames=["a"], graph_mode=mode)
            run = jax.jit(callback)
            values = np.arange(8, dtype=np.float32)
            for offset in (0, 10):
                a = jax.device_put(values + offset, jax_device)
                b = jax.device_put(values + 100 + offset, jax_device)
                dynamic, initial = run(a, b)
                np.testing.assert_array_equal(dynamic, values + offset)
                np.testing.assert_array_equal(initial, values + 100)

            # An FFI error aborts execution before the XLA stream can run an end-capture hook.
            # Report an active capture without leaving that stream in capture mode on error.
            with (
                mock.patch.object(wp._src.context.runtime.core, "wp_cuda_stream_is_capturing", return_value=1),
                test.assertRaisesRegex(Exception, "not supported during an active CUDA stream capture"),
            ):
                jax.block_until_ready(run(a, b))

    # An un-staged in_out argument must only enqueue one initial copy (avoiding overlapping
    # destinations in cuMemcpyBatchAsync).
    in_out_cb = wp.jax_callable(
        in_out_func,
        num_outputs=2,
        in_out_argnames=["b"],
        stage_in_argnames=["a"],
        stage_out_argnames=["c"],
        graph_mode=wp.JaxCallableGraphMode.WARP_STAGED_EX,
    )
    run_in_out = jax.jit(in_out_cb)
    core = wp._src.context.runtime.core
    batch_counts = []
    orig_memcpy_batch = core.wp_memcpy_batch

    def _record_memcpy_batch(context, dsts, srcs, sizes, count, stream):
        batch_counts.append(count)
        return orig_memcpy_batch(context, dsts, srcs, sizes, count, stream)

    values = np.arange(8, dtype=np.float32)
    with mock.patch.object(core, "wp_memcpy_batch", side_effect=_record_memcpy_batch):
        a = jax.device_put(values + 1.0, jax_device)
        b = jax.device_put(values + 10.0, jax_device)
        _, out_c = run_in_out(a, b)
        np.testing.assert_array_equal(out_c, (values + 1.0) * 2.0)
    # Initial copy (1 for un-staged b), input copy (1 for a), output copy (1 for c).
    test.assertEqual(batch_counts, [1, 1, 1])

    # A failed first capture in WARP_STAGED_EX must not leave desc.stream unregistered on retry.
    fail_once = True

    def flaky_double(a: wp.array[float], b: wp.array[float]):
        nonlocal fail_once
        if fail_once:
            fail_once = False
            raise RuntimeError("injected capture failure")
        double_func(a, b)

    flaky_cb = wp.jax_callable(flaky_double, graph_mode=wp.JaxCallableGraphMode.WARP_STAGED_EX)
    run_flaky = jax.jit(lambda x, flaky_cb=flaky_cb: flaky_cb(x)[0])
    sample = jax.device_put(values + 2.0, jax_device)
    with contextlib.redirect_stdout(io.StringIO()), test.assertRaisesRegex(Exception, "injected capture failure"):
        run_flaky(sample).block_until_ready()
    np.testing.assert_array_equal(np.asarray(run_flaky(sample)), (values + 2.0) * 2.0)
    sample2 = jax.device_put(values + 5.0, jax_device)
    np.testing.assert_array_equal(np.asarray(run_flaky(sample2)), (values + 5.0) * 2.0)

    # An intervening external CUDA capture must run under ScopedCapture(external=True) and
    # preserve the cached WARP_STAGED_EX capture for subsequent replays.
    try:
        cuda_driver = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
    except OSError:
        cuda_driver = None
    if cuda_driver is not None:
        cuda_driver.cuStreamBeginCapture_v2.argtypes = [ctypes.c_void_p, ctypes.c_int]
        cuda_driver.cuStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        cuda_driver.cuGraphInstantiateWithFlags.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_ulonglong,
        ]
        cuda_driver.cuGraphLaunch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cuda_driver.cuGraphExecDestroy.argtypes = [ctypes.c_void_p]
        cuda_driver.cuGraphDestroy.argtypes = [ctypes.c_void_p]

        ext_active = False
        ext_stream = None
        ext_graph = ctypes.c_void_p()
        ext_graph_exec = ctypes.c_void_p()
        capture_count = 0

        def counted_double(a: wp.array[float], b: wp.array[float]):
            nonlocal capture_count
            capture_count += 1
            double_func(a, b)

        def _begin_ext(cuda_stream):
            nonlocal ext_stream
            if ext_active:
                with wp.ScopedDevice(device):
                    ext_stream = ctypes.c_void_p(cuda_stream)
                    # CU_STREAM_CAPTURE_MODE_RELAXED = 2 so cleanup can end an aborted capture from the test thread
                    test.assertEqual(cuda_driver.cuStreamBeginCapture_v2(ext_stream, 2), 0)

        def _end_ext(cuda_stream):
            if ext_active:
                with wp.ScopedDevice(device):
                    stream_ptr = ctypes.c_void_p(cuda_stream)
                    test.assertEqual(cuda_driver.cuStreamEndCapture(stream_ptr, ctypes.byref(ext_graph)), 0)
                    test.assertEqual(
                        cuda_driver.cuGraphInstantiateWithFlags(ctypes.byref(ext_graph_exec), ext_graph, 0), 0
                    )
                    test.assertEqual(cuda_driver.cuGraphLaunch(ext_graph_exec, stream_ptr), 0)

        shape_spec = jax.ShapeDtypeStruct((8,), jnp.float32)
        begin_call = cuda_stream_callback(_begin_ext, shape_spec)
        end_call = cuda_stream_callback(_end_ext, shape_spec)
        ext_cb = wp.jax_callable(counted_double, graph_mode=wp.JaxCallableGraphMode.WARP_STAGED_EX)
        run_ext = jax.jit(lambda x: end_call(ext_cb(begin_call(x))[0]))

        try:
            with jax.default_device(jax_device):
                out0 = run_ext(jax.device_put(values + 1.0, jax_device))
                np.testing.assert_array_equal(np.asarray(out0), (values + 1.0) * 2.0)
                test.assertEqual(capture_count, 1)

                ext_active = True
                out1 = run_ext(jax.device_put(values + 20.0, jax_device))
                np.testing.assert_array_equal(np.asarray(out1), (values + 20.0) * 2.0)
                test.assertEqual(capture_count, 2)

                ext_active = False
                out2 = run_ext(jax.device_put(values + 40.0, jax_device))
                np.testing.assert_array_equal(np.asarray(out2), (values + 40.0) * 2.0)
                test.assertEqual(capture_count, 2)
        finally:
            with wp.ScopedDevice(device):
                try:
                    if ext_stream is not None and wp._src.context.runtime.core.wp_cuda_stream_is_capturing(
                        ext_stream.value
                    ):
                        aborted_graph = ctypes.c_void_p()
                        cuda_driver.cuStreamEndCapture(ext_stream, ctypes.byref(aborted_graph))
                        if aborted_graph:
                            cuda_driver.cuGraphDestroy(aborted_graph)
                    wp.synchronize_device(device)
                finally:
                    if ext_graph_exec:
                        cuda_driver.cuGraphExecDestroy(ext_graph_exec)
                    if ext_graph:
                        cuda_driver.cuGraphDestroy(ext_graph)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
def test_ffi_jax_callable_graph_replay_skips_module_load(test, device):
    """Test that FFI graph capture loads no extra modules and graph replay loads none.

    Emulates drivers that cannot compile modules during graph capture by pinning the reported
    driver version below 12.3. With the required module loaded up front, capture must not
    force-load every registered module, and replaying the cached graph must not reload the
    module.
    """
    jax = _import_jax()
    jp = _import_jax_numpy()

    module = wp.get_module(double_func.__module__)
    wp.load_module(module=module, device=device)

    with (
        mock.patch.object(wp._src.context.runtime, "driver_version", (12, 2)),
        mock.patch.object(wp.config, "enable_graph_capture_module_load_by_default", False),
        mock.patch.object(wp._src.context, "force_load", side_effect=AssertionError("capture loaded modules")),
    ):
        for graph_mode in (wp.JaxCallableGraphMode.WARP_STAGED, wp.JaxCallableGraphMode.WARP_STAGED_EX):
            with test.subTest(graph_mode=graph_mode):
                jax_double = wp.jax_callable(
                    double_func,
                    graph_mode=graph_mode,
                    module_preload_mode=wp.JaxModulePreloadMode.NONE,
                )
                run = jax.jit(lambda value, jax_double=jax_double: jax_double(value)[0])

                with jax.default_device(wp.device_to_jax(device)):
                    x = jp.arange(32, dtype=jp.float32)
                    y = run(x)
                    jax.block_until_ready(y)

                    with mock.patch.object(module, "load", side_effect=AssertionError("replay reloaded the module")):
                        y = run(x)
                        jax.block_until_ready(y)

                assert_np_equal(np.asarray(y), 2.0 * np.arange(32, dtype=np.float32))


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
def test_ffi_jax_mixed_devices(test, device):
    """Test dispatching the same jitted FFI wrappers alternately to CPU and CUDA inputs."""
    jax = _import_jax()
    test.assertTrue(device.is_cuda)

    cpu = wp.get_device("cpu")
    jax_triple = wp.jax_kernel(triple_kernel)
    jax_double = wp.jax_callable(double_func)

    @jax.jit
    def run(x):
        (tripled,) = jax_triple(x)
        (doubled,) = jax_double(x)
        return tripled, doubled

    expected = np.arange(32, dtype=np.float32)
    for target in (cpu, device, cpu, device):
        with test.subTest(target=target):
            x = jax.device_put(expected, wp.device_to_jax(target))
            tripled, doubled = run(x)
            jax.block_until_ready((tripled, doubled))
            assert_np_equal(np.asarray(tripled), 3.0 * expected)
            assert_np_equal(np.asarray(doubled), 2.0 * expected)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
def test_ffi_jax_cuda_requires_cuda_support(test, device):
    """Test that FFI calls on CUDA arrays report a clear error when Warp lacks CUDA support."""
    jax = _import_jax()
    test.assertTrue(device.is_cuda)

    x = jax.device_put(np.arange(32, dtype=np.float32), wp.device_to_jax(device))
    wrappers = (
        ("jax_kernel", lambda: wp.jax_kernel(triple_kernel)),
        ("jax_callable", lambda: wp.jax_callable(double_func)),
    )

    for name, make_wrapper in wrappers:
        with test.subTest(wrapper=name):
            with mock.patch.object(wp._src.context.runtime, "is_cuda_enabled", False):
                wrapper = make_wrapper()
                run = jax.jit(lambda value, wrapper=wrapper: wrapper(value)[0])
                with test.assertRaisesRegex(Exception, "does not include CUDA support"):
                    jax.block_until_ready(run(x))


def _run_ffi_jax_cpu_subprocess(test):
    """Run CPU FFI checks with two host platform devices and assert that they succeed."""
    test_dir = os.path.dirname(__file__)
    commands = (
        ("FFI smoke checks", [sys.executable, os.path.join(test_dir, "aux_test_jax_cpu_ffi.py")]),
        (
            "shard-map VMA checks",
            [
                sys.executable,
                os.path.abspath(__file__),
                "TestJax.test_ffi_shard_map_preserves_vma",
                "TestJax.test_ffi_shard_map_aggregates_input_vma",
                "TestJax.test_ffi_shard_map_vma_rank_change",
            ],
        ),
    )
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"

    with tempfile.TemporaryDirectory(prefix="warp-jax-cpu-ffi-") as cache_dir:
        env["WARP_CACHE_PATH"] = cache_dir
        for description, command in commands:
            with test.subTest(subprocess=description):
                result = subprocess.run(
                    command,
                    check=False,
                    capture_output=True,
                    env=env,
                    text=True,
                    timeout=300,
                )
                test.assertEqual(result.returncode, 0, msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}")


def _run_jax_distributed_device_lookup(test, process_envs, require_gpu=False):
    """Run ``aux_test_jax_distributed_devices.py`` as two ``jax.distributed`` processes and check that both pass."""
    with socket.socket() as s:  # a free port for the JAX coordinator
        s.bind(("127.0.0.1", 0))
        coordinator = f"127.0.0.1:{s.getsockname()[1]}"
    script = os.path.join(os.path.dirname(__file__), "aux_test_jax_distributed_devices.py")

    def run(process_id):
        command = [sys.executable, script, coordinator, str(process_id)]
        if require_gpu:
            command.append("--require-gpu")
        return subprocess.run(
            command, env=process_envs[process_id], capture_output=True, text=True, timeout=120, check=False
        )

    # Both processes wait for each other in jax.distributed.initialize(), so they must run at the same time.
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        results = list(pool.map(run, (0, 1)))
    for process_id, result in enumerate(results):
        test.assertEqual(result.returncode, 0, msg=f"process {process_id}:\n{result.stdout}\n{result.stderr}")


def _get_two_device_jax_cpu_mesh(test):
    jax = _import_jax()
    try:
        devices = jax.local_devices(backend="cpu")
    except RuntimeError as error:
        test.skipTest(f"JAX CPU devices are unavailable: {error}")
    if len(devices) < 2:
        test.skipTest("At least two JAX CPU devices are required")
    return jax.sharding.Mesh(np.array(devices[:2]), ("replicas",))


@unittest.skipUnless(_jax_version() >= JAX_SHARD_MAP_MIN_VERSION, "JAX version too old")
def test_ffi_shard_map_preserves_vma(test, _device):
    """Verify that JAX FFI outputs preserve VMA metadata through ``lax.scan``."""
    jax = _import_jax()
    jp = _import_jax_numpy()
    jax_mesh = _get_two_device_jax_cpu_mesh(test)
    source = jp.arange(128, dtype=jp.float32)
    expected = np.arange(128, dtype=np.float32)

    ffi_copies = (
        ("jax_kernel", wp.jax_kernel(noop_kernel, num_outputs=1)),
        ("jax_callable", wp.jax_callable(cache_key_in_out_first_func, num_outputs=1)),
    )

    def make_scan_copy(ffi_copy):
        @jax.shard_map(
            mesh=jax_mesh,
            in_specs=jax.sharding.PartitionSpec("replicas"),
            out_specs=jax.sharding.PartitionSpec("replicas"),
            check_vma=True,
        )
        def scan_copy(x):
            def body(carry, _):
                return ffi_copy(carry)[0], None

            return jax.lax.scan(body, x, None, length=2)[0]

        return scan_copy

    for name, ffi_copy in ffi_copies:
        with test.subTest(wrapper=name):
            scan_copy = make_scan_copy(ffi_copy)
            result = scan_copy(source)
            np.testing.assert_array_equal(np.asarray(result), expected)


@unittest.skipUnless(_jax_version() >= JAX_SHARD_MAP_MIN_VERSION, "JAX version too old")
def test_ffi_shard_map_aggregates_input_vma(test, _device):
    """Verify that JAX FFI outputs aggregate VMA metadata from all array inputs.

    Exercise kernel and callable wrappers with pure outputs and input-output
    aliases when only a later input varies across a manual JAX mesh axis.
    """
    jax = _import_jax()
    jp = _import_jax_numpy()
    jax_mesh = _get_two_device_jax_cpu_mesh(test)
    invariant = jp.ones(64, dtype=jp.float32)
    varying = jp.arange(128, dtype=jp.float32)

    ffi_kernel = wp.jax_kernel(multiarg_kernel, num_outputs=2)
    ffi_callable = wp.jax_callable(cache_key_staging_func, num_outputs=2)
    ffi_kernel_in_out = wp.jax_kernel(multiarg_kernel, num_outputs=3, in_out_argnames=["b"])
    ffi_callable_in_out = wp.jax_callable(cache_key_two_in_out_func, num_outputs=2, in_out_argnames=["b"])

    def kernel_copy(invariant, carry):
        return ffi_kernel(invariant, carry, invariant)[1]

    def callable_copy(invariant, carry):
        return ffi_callable(invariant, carry)[1]

    def kernel_in_out_copy(invariant, carry):
        return ffi_kernel_in_out(invariant, carry, carry)[0]

    def callable_in_out_copy(invariant, carry):
        return ffi_callable_in_out(invariant, carry)[0]

    ffi_copies = (
        ("jax_kernel", kernel_copy, np.arange(128, dtype=np.float32) + 2.0),
        ("jax_callable", callable_copy, np.arange(128, dtype=np.float32)),
        ("jax_kernel_in_out", kernel_in_out_copy, np.arange(128, dtype=np.float32)),
        ("jax_callable_in_out", callable_in_out_copy, np.arange(128, dtype=np.float32)),
    )

    def make_scan_copy(ffi_copy):
        @jax.shard_map(
            mesh=jax_mesh,
            in_specs=(jax.sharding.PartitionSpec(), jax.sharding.PartitionSpec("replicas")),
            out_specs=jax.sharding.PartitionSpec("replicas"),
            check_vma=True,
        )
        def scan_copy(invariant, varying):
            def body(carry, _):
                return ffi_copy(invariant, carry), None

            return jax.lax.scan(body, varying, None, length=2)[0]

        return scan_copy

    for name, ffi_copy, expected in ffi_copies:
        with test.subTest(wrapper=name):
            scan_copy = make_scan_copy(ffi_copy)
            result = scan_copy(invariant, varying)
            np.testing.assert_array_equal(np.asarray(result), expected)


@unittest.skipUnless(_jax_version() >= JAX_SHARD_MAP_MIN_VERSION, "JAX version too old")
def test_ffi_shard_map_vma_rank_change(test, _device):
    """Verify that JAX FFI preserves VMA metadata for rank-changing outputs.

    Reshape the scan carry to two dimensions before the FFI call and return a
    one-dimensional output as the next carry.
    """
    jax = _import_jax()
    jp = _import_jax_numpy()
    jax_mesh = _get_two_device_jax_cpu_mesh(test)
    local_size = JAX_SHARD_MAP_LOCAL_DIM * JAX_SHARD_MAP_LOCAL_DIM
    source = jp.arange(2 * local_size, dtype=jp.float32).reshape((2 * JAX_SHARD_MAP_LOCAL_DIM, -1))
    ffi_flatten = wp.jax_kernel(flatten_2d_kernel, launch_dims=local_size, output_dims=local_size)

    @jax.shard_map(
        mesh=jax_mesh,
        in_specs=jax.sharding.PartitionSpec("replicas", None),
        out_specs=jax.sharding.PartitionSpec("replicas"),
        check_vma=True,
    )
    def scan_flatten(x):
        def body(carry, _):
            matrix = carry.reshape((JAX_SHARD_MAP_LOCAL_DIM, JAX_SHARD_MAP_LOCAL_DIM))
            return ffi_flatten(matrix)[0], None

        return jax.lax.scan(body, x.reshape((local_size,)), None, length=2)[0]

    result = scan_flatten(source)
    np.testing.assert_array_equal(np.asarray(result), np.arange(2 * local_size, dtype=np.float32))


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_callable_pmap_mul(test, device):
    jax = _import_jax()
    jp = _import_jax_numpy()

    jax_callable = wp.jax_callable

    j = jax_callable(double_func, num_outputs=1)

    ndev = jax.local_device_count()
    per_device = max(ARRAY_SIZE // ndev, 64)
    x = jp.arange(ndev * per_device, dtype=jp.float32).reshape((ndev, per_device))

    def per_device_func(v):
        (y,) = j(v)
        return y

    y = jax.pmap(per_device_func)(x)

    jax.block_until_ready(y)

    assert_np_equal(np.asarray(y), 2 * np.asarray(x))


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_callable_pmap_multi_output(test, device):
    jax = _import_jax()
    jp = _import_jax_numpy()

    jax_callable = wp.jax_callable

    def multi_out_py(
        a: wp.array[float],
        b: wp.array[float],
        s: float,
        c: wp.array[float],
        d: wp.array[float],
    ):
        wp.launch(multi_out_kernel, dim=a.shape, inputs=[a, b, s], outputs=[c, d])

    j = jax_callable(multi_out_py, num_outputs=2)

    ndev = jax.local_device_count()
    per_device = max(ARRAY_SIZE // ndev, 64)
    a = jp.arange(ndev * per_device, dtype=jp.float32).reshape((ndev, per_device))
    b = jp.ones((ndev, per_device), dtype=jp.float32)
    s = 3.0

    def per_device_func(aa, bb):
        c, d = j(aa, bb, s)
        return c + d  # simple combine to exercise both outputs

    out = jax.pmap(per_device_func)(a, b)

    jax.block_until_ready(out)

    a_np = np.arange(ndev * per_device, dtype=np.float32).reshape((ndev, per_device))
    b_np = np.ones((ndev, per_device), dtype=np.float32)
    ref = (a_np + b_np) + s * a_np
    assert_np_equal(np.asarray(out), ref)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_callable_pmap_multi_stage(test, device):
    jax = _import_jax()
    jp = _import_jax_numpy()

    jax_callable = wp.jax_callable

    def multi_stage_py(
        a: wp.array[float],
        b: wp.array[float],
        alpha: float,
        tmp: wp.array[float],
        out: wp.array[float],
    ):
        wp.launch(add_kernel, dim=a.shape, inputs=[a, b], outputs=[tmp])
        wp.launch(axpy_kernel, dim=a.shape, inputs=[tmp, b, alpha], outputs=[out])

    j = jax_callable(multi_stage_py, num_outputs=2)

    ndev = jax.local_device_count()
    per_device = max(ARRAY_SIZE // ndev, 64)
    a = jp.arange(ndev * per_device, dtype=jp.float32).reshape((ndev, per_device))
    b = jp.ones((ndev, per_device), dtype=jp.float32)
    alpha = 2.5

    def per_device_func(aa, bb):
        tmp, out = j(aa, bb, alpha)
        return tmp + out

    combined = jax.pmap(per_device_func)(a, b)

    jax.block_until_ready(combined)

    a_np = np.arange(ndev * per_device, dtype=np.float32).reshape((ndev, per_device))
    b_np = np.ones((ndev, per_device), dtype=np.float32)
    tmp_ref = a_np + b_np
    out_ref = alpha * (a_np + b_np) + b_np
    ref = tmp_ref + out_ref
    assert_np_equal(np.asarray(combined), ref)


@unittest.skipUnless(_jax_version() >= JAX_SHARD_MAP_MIN_VERSION, "JAX version too old")
def test_ffi_jax_callable_shard_map_graph_modes(test, device):
    """Capture and replay Warp graphs for the same call on every device of one process."""
    jax = _import_jax()
    jp = _import_jax_numpy()

    devices = jax.local_devices()
    if len(devices) < 2:
        test.skipTest("At least two local JAX devices are required")

    mesh = jax.sharding.Mesh(np.array(devices), ("devices",))
    spec = jax.sharding.PartitionSpec("devices")
    per_device = 64
    x = jp.arange(len(devices) * per_device, dtype=jp.float32)

    def on_each_device(jax_double):
        return jax.jit(jax.shard_map(lambda v: jax_double(v)[0], mesh=mesh, in_specs=spec, out_specs=spec))

    for graph_mode in (
        wp.JaxCallableGraphMode.WARP,
        wp.JaxCallableGraphMode.WARP_STAGED,
        wp.JaxCallableGraphMode.WARP_STAGED_EX,
    ):
        with test.subTest(graph_mode=graph_mode):
            double = on_each_device(wp.jax_callable(double_func, graph_mode=graph_mode))

            # the first call captures a graph on each device, the second replays them
            for scale in (1.0, 3.0):
                y = double(scale * x)
                assert_np_equal(np.asarray(y), 2.0 * scale * np.asarray(x))


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_autodiff_simple(test, device):
    jax = _import_jax()
    jp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    jax_func = jax_kernel(
        scale_sum_square_kernel,
        num_outputs=1,
        enable_backward=True,
    )

    @partial(jax.jit, static_argnames=["s"])
    def loss(a, b, s):
        out = jax_func(a, b, s)[0]
        return jp.sum(out)

    n = ARRAY_SIZE
    a = jp.arange(n, dtype=jp.float32)
    b = jp.ones(n, dtype=jp.float32)
    s = 2.0

    with jax.default_device(wp.device_to_jax(device)):
        da, db = jax.grad(loss, argnums=(0, 1))(a, b, s)

    jax.block_until_ready([da, db])

    # reference gradients
    # d/da sum((a*s + b)^2) = sum(2*(a*s + b) * s)
    # d/db sum((a*s + b)^2) = sum(2*(a*s + b))
    a_np = np.arange(n, dtype=np.float32)
    b_np = np.ones(n, dtype=np.float32)
    ref_da = 2.0 * (a_np * s + b_np) * s
    ref_db = 2.0 * (a_np * s + b_np)

    assert_np_equal(np.asarray(da), ref_da)
    assert_np_equal(np.asarray(db), ref_db)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
def test_ffi_jax_kernel_block_dim_autodiff(test, device):
    jax = _import_jax()
    jnp = _import_jax_numpy()

    thread_count = 256
    input_data = np.arange(thread_count, dtype=np.float32)

    with jax.default_device(wp.device_to_jax(device)):
        for block_dim in (None, 64, 128):
            with test.subTest(block_dim=block_dim):
                wrapper = wp.jax_kernel(
                    block_dim_scale_kernel,
                    num_outputs=1,
                    block_dim=block_dim,
                    enable_backward=True,
                )

                values = jnp.asarray(input_data)
                output = wrapper(values)[0]
                gradient = jax.grad(lambda x, wrapper=wrapper: jnp.sum(wrapper(x)[0]))(values)
                jax.block_until_ready((output, gradient))

                if block_dim is None:
                    multiplier = 256.0 if device.is_cuda or wp.config.enable_cpu_blocks else 1.0
                else:
                    multiplier = float(block_dim) if device.is_cuda or wp.config.enable_cpu_blocks else 1.0
                np.testing.assert_allclose(np.asarray(output), input_data * multiplier)
                np.testing.assert_allclose(
                    np.asarray(gradient),
                    np.full(thread_count, multiplier, dtype=np.float32),
                )


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_autodiff_jit_of_grad_simple(test, device):
    jax = _import_jax()
    jp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    jax_func = jax_kernel(scale_sum_square_kernel, num_outputs=1, enable_backward=True)

    def loss(a, b, s):
        out = jax_func(a, b, s)[0]
        return jp.sum(out)

    grad_fn = jax.grad(loss, argnums=(0, 1))

    # more typical: jit(grad(...)) with static scalar
    jitted_grad = jax.jit(grad_fn, static_argnames=("s",))

    n = ARRAY_SIZE
    a = jp.arange(n, dtype=jp.float32)
    b = jp.ones(n, dtype=jp.float32)
    s = 2.0

    with jax.default_device(wp.device_to_jax(device)):
        da, db = jitted_grad(a, b, s)

    jax.block_until_ready([da, db])

    a_np = np.arange(n, dtype=np.float32)
    b_np = np.ones(n, dtype=np.float32)
    ref_da = 2.0 * (a_np * s + b_np) * s
    ref_db = 2.0 * (a_np * s + b_np)

    assert_np_equal(np.asarray(da), ref_da)
    assert_np_equal(np.asarray(db), ref_db)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_autodiff_multi_output(test, device):
    jax = _import_jax()
    jp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    jax_func = jax_kernel(multi_out_kernel_v3, num_outputs=2, enable_backward=True)

    def caller(fn, a, b, s):
        c, d = fn(a, b, s)
        return jp.sum(c + d)

    @jax.jit
    def grads(a, b, s):
        # mark s as static in the inner call via partial to avoid hashing
        def _inner(a, b, s):
            return caller(jax_func, a, b, s)

        return jax.grad(lambda a, b: _inner(a, b, 2.0), argnums=(0, 1))(a, b)

    n = ARRAY_SIZE
    a = jp.arange(n, dtype=jp.float32)
    b = jp.ones(n, dtype=jp.float32)
    s = 2.0

    with jax.default_device(wp.device_to_jax(device)):
        da, db = grads(a, b, s)

    jax.block_until_ready([da, db])

    a_np = np.arange(n, dtype=np.float32)
    b_np = np.ones(n, dtype=np.float32)
    # d/da sum(c+d) = 2*a + b*s
    ref_da = 2.0 * a_np + b_np * s
    # d/db sum(c+d) = a*s
    ref_db = a_np * s

    assert_np_equal(np.asarray(da), ref_da)
    assert_np_equal(np.asarray(db), ref_db)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_autodiff_jit_of_grad_multi_output(test, device):
    jax = _import_jax()
    jp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    jax_func = jax_kernel(multi_out_kernel_v3, num_outputs=2, enable_backward=True)

    def loss(a, b, s):
        c, d = jax_func(a, b, s)
        return jp.sum(c + d)

    grad_fn = jax.grad(loss, argnums=(0, 1))
    jitted_grad = jax.jit(grad_fn, static_argnames=("s",))

    n = ARRAY_SIZE
    a = jp.arange(n, dtype=jp.float32)
    b = jp.ones(n, dtype=jp.float32)
    s = 2.0

    with jax.default_device(wp.device_to_jax(device)):
        da, db = jitted_grad(a, b, s)

    jax.block_until_ready([da, db])

    a_np = np.arange(n, dtype=np.float32)
    b_np = np.ones(n, dtype=np.float32)
    ref_da = 2.0 * a_np + b_np * s
    ref_db = a_np * s

    assert_np_equal(np.asarray(da), ref_da)
    assert_np_equal(np.asarray(db), ref_db)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_autodiff_2d(test, device):
    jax = _import_jax()
    jp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    jax_func = jax_kernel(inc_2d_kernel, num_outputs=1, enable_backward=True)

    @jax.jit
    def loss(a):
        out = jax_func(a)[0]
        return jp.sum(out)

    n, m = 8, 6
    a = jp.arange(n * m, dtype=jp.float32).reshape((n, m))

    with jax.default_device(wp.device_to_jax(device)):
        (da,) = jax.grad(loss, argnums=(0,))(a)

    jax.block_until_ready(da)

    ref = np.ones((n, m), dtype=np.float32)
    assert_np_equal(np.asarray(da), ref)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_autodiff_vec2(test, device):
    jax = _import_jax()
    jp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    jax_func = jax_kernel(scale_vec_kernel, num_outputs=1, enable_backward=True)

    @partial(jax.jit, static_argnames=("s",))
    def loss(a, s):
        out = jax_func(a, s)[0]
        return jp.sum(out)

    n = ARRAY_SIZE
    a = jp.arange(n, dtype=jp.float32).reshape((n // 2, 2))
    s = 3.0

    with jax.default_device(wp.device_to_jax(device)):
        (da,) = jax.grad(loss, argnums=(0,))(a, s)

    jax.block_until_ready(da)

    # d/da sum(a*s) = s
    ref = np.full_like(np.asarray(a), s)
    assert_np_equal(np.asarray(da), ref)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_autodiff_mat22(test, device):
    jax = _import_jax()
    jp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    jax_func = jax_kernel(scale_mat_kernel, num_outputs=1, enable_backward=True)

    @partial(jax.jit, static_argnames=("s",))
    def loss(a, s):
        out = jax_func(a, s)[0]
        return jp.sum(out)

    n = 12  # must be divisible by 4 for 2x2 matrices
    a = jp.arange(n, dtype=jp.float32).reshape((n // 4, 2, 2))
    s = 2.5

    with jax.default_device(wp.device_to_jax(device)):
        (da,) = jax.grad(loss, argnums=(0,))(a, s)

    jax.block_until_ready(da)

    ref = np.full((n // 4, 2, 2), s, dtype=np.float32)
    assert_np_equal(np.asarray(da), ref)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_autodiff_static_required(test, device):
    jax = _import_jax()
    jp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    # Require explicit static_argnames for scalar s
    jax_func = jax_kernel(scale_sum_square_kernel, num_outputs=1, enable_backward=True)

    def loss(a, b, s):
        out = jax_func(a, b, s)[0]
        return jp.sum(out)

    n = ARRAY_SIZE
    a = jp.arange(n, dtype=jp.float32)
    b = jp.ones(n, dtype=jp.float32)
    s = 1.5

    with jax.default_device(wp.device_to_jax(device)):
        da, db = jax.grad(loss, argnums=(0, 1))(a, b, s)

    jax.block_until_ready([da, db])

    a_np = np.arange(n, dtype=np.float32)
    b_np = np.ones(n, dtype=np.float32)
    ref_da = 2.0 * (a_np * s + b_np) * s
    ref_db = 2.0 * (a_np * s + b_np)

    assert_np_equal(np.asarray(da), ref_da)
    assert_np_equal(np.asarray(db), ref_db)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_autodiff_pmap_triple(test, device):
    jax = _import_jax()
    jp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    jax_mul = jax_kernel(triple_kernel, num_outputs=1, enable_backward=True)

    ndev = jax.local_device_count()
    per_device = ARRAY_SIZE // ndev
    x = jp.arange(ndev * per_device, dtype=jp.float32).reshape((ndev, per_device))

    def per_device_loss(x):
        y = jax_mul(x)[0]
        return jp.sum(y)

    grads = jax.pmap(jax.grad(per_device_loss))(x)

    jax.block_until_ready(grads)

    assert_np_equal(np.asarray(grads), np.full((ndev, per_device), 3.0, dtype=np.float32))


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_autodiff_pmap_multi_output(test, device):
    jax = _import_jax()
    jp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    jax_mo = jax_kernel(multi_out_kernel_v2, num_outputs=2, enable_backward=True)

    ndev = jax.local_device_count()
    per_device = ARRAY_SIZE // ndev
    a = jp.arange(ndev * per_device, dtype=jp.float32).reshape((ndev, per_device))
    b = jp.arange(ndev * per_device, dtype=jp.float32).reshape((ndev, per_device))
    s = 2.0

    def per_dev_loss(aa, bb):
        c, d = jax_mo(aa, bb, s)
        return jp.sum(c + d)

    da, db = jax.pmap(jax.grad(per_dev_loss, argnums=(0, 1)))(a, b)

    jax.block_until_ready([da, db])

    a_np = np.arange(ndev * per_device, dtype=np.float32).reshape((ndev, per_device))
    b_np = np.arange(ndev * per_device, dtype=np.float32).reshape((ndev, per_device))
    ref_da = 2.0 * a_np + b_np * s
    ref_db = a_np * s
    assert_np_equal(np.asarray(da), ref_da)
    assert_np_equal(np.asarray(db), ref_db)


# --- launch_dims + enable_backward=True tests --------------------


@wp.kernel
def scale_extra_axis_kernel(
    a: wp.array4d[wp.float32],
    b: wp.array4d[wp.float32],
):
    """3-D tid but 4-D array; outer axis iterated inside the kernel body."""
    i, j, k = wp.tid()
    for m in range(a.shape[0]):
        b[m, i, j, k] = a[m, i, j, k] * 2.0


@wp.kernel
def scale_outer_2d_kernel(
    a: wp.array3d[wp.float32],
    b: wp.array3d[wp.float32],
):
    """2-D tid with an outer axis iterated inside; used for the vmap test."""
    i, j = wp.tid()
    for m in range(a.shape[0]):
        b[m, i, j] = a[m, i, j] * 2.0


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_launch_dims_autodiff_basic(test, device):
    """Verify that launch_dims is accepted with enable_backward=True."""
    jax = _import_jax()
    jnp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    N = 8
    with jax.default_device(wp.device_to_jax(device)):
        jax_func = jax_kernel(
            scale_extra_axis_kernel,
            num_outputs=1,
            launch_dims=(N, N, N),
            enable_backward=True,
        )

        a = jnp.ones((4, N, N, N), dtype=jnp.float32)
        out = jax_func(a)
        if isinstance(out, (list, tuple)):
            out = out[0]

        expected = 2.0 * np.ones((4, N, N, N), dtype=np.float32)
        assert_np_equal(np.asarray(out), expected)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_launch_dims_autodiff_gradient(test, device):
    """Verify that gradient matches the analytical value when launch_dims is explicit.

    Without this fix, auto-inference returns the full 4-D shape and the
    adjoint kernel over-accumulates by a factor equal to the outer axis
    size via atomic_add. Explicit launch_dims, shared between forward and
    adjoint via the enclosing closure, prevents this.
    """
    jax = _import_jax()
    jnp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    BATCH, N = 4, 8
    with jax.default_device(wp.device_to_jax(device)):
        jax_func = jax_kernel(
            scale_extra_axis_kernel,
            num_outputs=1,
            launch_dims=(N, N, N),
            enable_backward=True,
        )

        a = jnp.ones((BATCH, N, N, N), dtype=jnp.float32)

        def loss(x):
            """Sum of the kernel's output; analytical gradient is 2.0 everywhere."""
            y = jax_func(x)
            if isinstance(y, (list, tuple)):
                y = y[0]
            return jnp.sum(y)

        grad = jax.grad(loss)(a)

        expected = 2.0 * np.ones((BATCH, N, N, N), dtype=np.float32)
        assert_np_equal(np.asarray(grad), expected)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_launch_dims_autodiff_separate_cache(test, device):
    """Keep autodiff wrapper caches distinct across launch dimensions.

    Without ``launch_dims`` in the ``_FFI_DIFF_KERNEL_REGISTRY`` cache key, the
    second wrapper silently reuses the first wrapper's closure, so the launch
    dimensions passed to the second call are ignored at runtime.
    """
    jax = _import_jax()
    jnp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    with jax.default_device(wp.device_to_jax(device)):
        ffi_small = jax_kernel(
            scale_extra_axis_kernel,
            num_outputs=1,
            launch_dims=(4, 4, 4),
            enable_backward=True,
        )
        ffi_large = jax_kernel(
            scale_extra_axis_kernel,
            num_outputs=1,
            launch_dims=(8, 8, 8),
            enable_backward=True,
        )

        a_small = jnp.ones((2, 4, 4, 4), dtype=jnp.float32)
        a_large = jnp.ones((2, 8, 8, 8), dtype=jnp.float32)

        out_small = ffi_small(a_small)
        out_large = ffi_large(a_large)
        if isinstance(out_small, (list, tuple)):
            out_small = out_small[0]
        if isinstance(out_large, (list, tuple)):
            out_large = out_large[0]

        test.assertEqual(out_small.shape, (2, 4, 4, 4))
        test.assertEqual(out_large.shape, (2, 8, 8, 8))
        assert_np_equal(
            np.asarray(out_small),
            2.0 * np.ones((2, 4, 4, 4), dtype=np.float32),
        )
        assert_np_equal(
            np.asarray(out_large),
            2.0 * np.ones((2, 8, 8, 8), dtype=np.float32),
        )

        # Also exercise the adjoint path: if the cache key were missing
        # launch_dims, the second wrapper would silently reuse the first
        # wrapper's closure and the gradient would be computed with the
        # wrong launch dimensions (atomic_add over-accumulation).
        def loss_small(x):
            """Sum; analytical gradient is 2.0 everywhere."""
            y = ffi_small(x)
            if isinstance(y, (list, tuple)):
                y = y[0]
            return jnp.sum(y)

        grad_small = jax.grad(loss_small)(a_small)
        assert_np_equal(
            np.asarray(grad_small),
            2.0 * np.ones((2, 4, 4, 4), dtype=np.float32),
        )

        def loss_large(x):
            """Sum; analytical gradient is 2.0 everywhere."""
            y = ffi_large(x)
            if isinstance(y, (list, tuple)):
                y = y[0]
            return jnp.sum(y)

        grad_large = jax.grad(loss_large)(a_large)
        assert_np_equal(
            np.asarray(grad_large),
            2.0 * np.ones((2, 8, 8, 8), dtype=np.float32),
        )


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_autodiff_per_call_override_rejected(test, device):
    """Verify that passing FfiKernel-style per-call kwargs to a differentiable wrapper raises TypeError."""
    jnp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    N = 8
    jax_func = jax_kernel(noop_kernel, num_outputs=1, launch_dims=(N,), enable_backward=True)
    a = jnp.ones((N,), dtype=jnp.float32)

    with test.assertRaisesRegex(TypeError, "launch_dims cannot be overridden per-call"):
        jax_func(a, launch_dims=(N,))

    with test.assertRaisesRegex(TypeError, "output_dims is not supported"):
        jax_func(a, output_dims={"b": (N,)})

    with test.assertRaisesRegex(TypeError, "vmap_method cannot be overridden per-call"):
        jax_func(a, vmap_method="sequential")


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_output_dims_autodiff_still_blocked(test, device):
    """Reject output dimensions on differentiable FFI kernel wrappers."""
    jax_kernel = wp.jax_kernel

    with test.assertRaises(NotImplementedError):
        jax_kernel(
            noop_kernel,
            num_outputs=1,
            output_dims={"b": (8,)},
            enable_backward=True,
        )


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_launch_dims_autodiff_vmap(test, device):
    """Verify that launch_dims + enable_backward=True composes with jax.vmap.

    The user-supplied launch_dims fixes the inner (kernel tid) iteration
    space, and jax.vmap prefixes an additional outer axis which the FFI
    layer handles via collapse_batch_dims/compute_batch_size. The two
    operate on disjoint axes, so forward values and gradients remain
    correct under vmap.
    """
    jax = _import_jax()
    jnp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    OUTER, INNER, N = 3, 4, 8
    with jax.default_device(wp.device_to_jax(device)):
        jax_func = jax_kernel(
            scale_outer_2d_kernel,
            num_outputs=1,
            launch_dims=(N, N),
            enable_backward=True,
        )
        batched = jax.vmap(jax_func)

        a = jnp.ones((OUTER, INNER, N, N), dtype=jnp.float32)
        out = batched(a)
        if isinstance(out, (list, tuple)):
            out = out[0]

        expected = 2.0 * np.ones((OUTER, INNER, N, N), dtype=np.float32)
        assert_np_equal(np.asarray(out), expected)

        def loss(x):
            """Sum over all axes; analytical gradient is 2.0 everywhere."""
            y = batched(x)
            if isinstance(y, (list, tuple)):
                y = y[0]
            return jnp.sum(y)

        grad = jax.grad(loss)(a)
        assert_np_equal(np.asarray(grad), expected)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_vmap_add(test, device, vmap_method):
    """Test basic batching over different input and output axes."""
    jax = _import_jax()
    jp = _import_jax_numpy()

    jax_callable = wp.jax_callable

    jax_kernel = wp.jax_kernel

    # jax reference implementation
    def jax_add(a, b):
        return a + b

    # warp callable 1d
    def warp_add1d(a: wp.array[float], b: wp.array[float], output: wp.array[float]):
        wp.launch(add_kernel, dim=a.shape, inputs=[a, b, output])

    # warp callable 2d
    def warp_add2d(a: wp.array2d[float], b: wp.array2d[float], output: wp.array2d[float]):
        wp.launch(add2d_kernel, dim=a.shape, inputs=[a, b, output])

    jk_add1d = jax_kernel(add_kernel, vmap_method=vmap_method)
    jk_add2d = jax_kernel(add2d_kernel, vmap_method=vmap_method)
    jc_add1d = jax_callable(warp_add1d, vmap_method=vmap_method)
    jc_add2d = jax_callable(warp_add2d, vmap_method=vmap_method)

    def check_vmap_cases(a, b, jax_kernel_add, jax_callable_add):
        axis_pairs = tuple((in_axis, out_axis) for in_axis in range(a.ndim) for out_axis in range(a.ndim))

        # Compile all axis combinations together instead of once per case.
        @jax.jit
        def run_cases(a, b):
            return tuple(
                (
                    jax.vmap(jax_add, in_axes=in_axis, out_axes=out_axis)(a, b),
                    jax.vmap(jax_kernel_add, in_axes=in_axis, out_axes=out_axis)(a, b),
                    jax.vmap(jax_callable_add, in_axes=in_axis, out_axes=out_axis)(a, b),
                )
                for in_axis, out_axis in axis_pairs
            )

        results = run_cases(a, b)
        for (in_axis, out_axis), (expected, kernel_result, callable_result) in zip(axis_pairs, results, strict=True):
            with test.subTest(ndim=a.ndim, in_axis=in_axis, out_axis=out_axis):
                (output,) = kernel_result
                test.assertEqual(output.shape, expected.shape)
                assert_np_equal(np.asarray(output), np.asarray(expected))

                (output,) = callable_result
                test.assertEqual(output.shape, expected.shape)
                assert_np_equal(np.asarray(output), np.asarray(expected))

    with jax.default_device(wp.device_to_jax(device)):
        # test 1d batching
        a = jp.arange(3 * 4, dtype=jp.float32).reshape((3, 4))
        b = jp.ones(3 * 4, dtype=jp.float32).reshape((3, 4))
        check_vmap_cases(a, b, jk_add1d, jc_add1d)

        # test 2d batching
        a = jp.arange(2 * 3 * 4, dtype=jp.float32).reshape((2, 3, 4))
        b = jp.ones(2 * 3 * 4, dtype=jp.float32).reshape((2, 3, 4))
        check_vmap_cases(a, b, jk_add2d, jc_add2d)


@wp.kernel
def rowsum_kernel(matrix: wp.array2d[float], sums: wp.array1d[float]):
    i, j = wp.tid()
    wp.atomic_add(sums, i, matrix[i, j])


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_vmap_rowsum(test, device, vmap_method):
    """Test in-out arguments with vmap."""
    jax = _import_jax()
    jp = _import_jax_numpy()

    jax_callable = wp.jax_callable

    jax_kernel = wp.jax_kernel

    # jax reference implementation
    def jax_rowsum(matrix):
        return jp.sum(matrix, axis=1)

    # warp callable
    def warp_rowsum(matrix: wp.array2d[float], sums: wp.array1d[float]):
        wp.launch(rowsum_kernel, dim=matrix.shape, inputs=[matrix, sums])

    jk_rowsum = jax_kernel(rowsum_kernel, in_out_argnames=["sums"], vmap_method=vmap_method)
    jc_rowsum = jax_callable(warp_rowsum, in_out_argnames=["sums"], vmap_method=vmap_method)

    with jax.default_device(wp.device_to_jax(device)):
        # batched input with shape (2, 3, 4)
        matrices = jp.arange(2 * 3 * 4, dtype=jp.float32).reshape((2, 3, 4))

        # NOTE: need to pass zeroed sum arrays whose shape depends on the input batch dimension.

        # --------------------------------------------------------------
        # batch dim 0: 2 matrices with shape (3, 4), output shape (2, 3)
        expected = jax.jit(jax.vmap(jax_rowsum, in_axes=0))(matrices)
        sums = jp.zeros((2, 3), dtype=jp.float32)

        # test jax_kernel()
        (output,) = jax.jit(jax.vmap(jk_rowsum, in_axes=(0, 0)))(matrices, sums)
        test.assertEqual(output.shape, expected.shape)
        assert_np_equal(np.asarray(output), np.asarray(expected))

        # test jax_callable()
        (output,) = jax.jit(jax.vmap(jc_rowsum, in_axes=(0, 0)))(matrices, sums)
        test.assertEqual(output.shape, expected.shape)
        assert_np_equal(np.asarray(output), np.asarray(expected))

        # --------------------------------------------------------------
        # batch dim 1: 3 matrices with shape (2, 4), output shape (3, 2)
        expected = jax.jit(jax.vmap(jax_rowsum, in_axes=1))(matrices)
        sums = jp.zeros((3, 2), dtype=jp.float32)

        # test jax_kernel()
        (output,) = jax.jit(jax.vmap(jk_rowsum, in_axes=(1, 0)))(matrices, sums)
        test.assertEqual(output.shape, expected.shape)
        assert_np_equal(np.asarray(output), np.asarray(expected))

        # test jax_callable()
        (output,) = jax.jit(jax.vmap(jc_rowsum, in_axes=(1, 0)))(matrices, sums)
        test.assertEqual(output.shape, expected.shape)
        assert_np_equal(np.asarray(output), np.asarray(expected))

        # --------------------------------------------------------------
        # batch dim 2: 4 matrices with shape (2, 3), output shape (4, 2)
        expected = jax.jit(jax.vmap(jax_rowsum, in_axes=2))(matrices)
        sums = jp.zeros((4, 2), dtype=jp.float32)

        # test jax_kernel()
        (output,) = jax.jit(jax.vmap(jk_rowsum, in_axes=(2, 0)))(matrices, sums)
        test.assertEqual(output.shape, expected.shape)
        assert_np_equal(np.asarray(output), np.asarray(expected))

        # test jax_callable()
        (output,) = jax.jit(jax.vmap(jc_rowsum, in_axes=(2, 0)))(matrices, sums)
        test.assertEqual(output.shape, expected.shape)
        assert_np_equal(np.asarray(output), np.asarray(expected))


@wp.kernel
def lookup_kernel(table: wp.array[float], indices: wp.array[int], output: wp.array[float]):
    i = wp.tid()
    output[i] = table[indices[i]]


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_vmap_lookup(test, device, vmap_method):
    """Test supported FFI vectorization cases.

    The cases cover:

    - Unbatched inputs (lookup table).
    - Custom launch and output dimensions for kernels (not inferred from argument shape).
    - Custom output dimensions for callables.
    """
    jax = _import_jax()
    jp = _import_jax_numpy()

    jax_callable = wp.jax_callable

    jax_kernel = wp.jax_kernel

    # jax reference implementation
    def jax_lookup(a, indices):
        return a[indices]

    def warp_lookup(table: wp.array[float], indices: wp.array[int], output: wp.array[float]):
        wp.launch(lookup_kernel, dim=indices.shape, inputs=[table, indices, output])

    jk_lookup = jax_kernel(lookup_kernel, vmap_method=vmap_method)
    jc_lookup = jax_callable(warp_lookup, vmap_method=vmap_method)

    with jax.default_device(wp.device_to_jax(device)):
        # lookup table (not batched)
        N = 100
        table = jp.arange(N, dtype=jp.float32)

        # batched indices to look up
        key = jax.random.key(42)
        indices = jax.random.randint(key, (3, 5), 0, N, dtype=jp.int32)

        # NOTE: use functools.partial() to pass output_dims (will be batched)

        # ----------------------------------------------------------
        # batch dim 0: 3 sets of 5 indices each, output shape (3, 5)
        expected = jax.jit(jax.vmap(jax_lookup, in_axes=(None, 0)))(table, indices)

        # test jax_kernel()
        (output,) = jax.jit(jax.vmap(partial(jk_lookup, launch_dims=indices.shape[1]), in_axes=(None, 0)))(
            table, indices
        )
        test.assertEqual(output.shape, expected.shape)
        assert_np_equal(np.asarray(output), np.asarray(expected))

        # test jax_callable()
        (output,) = jax.jit(jax.vmap(partial(jc_lookup, output_dims=indices.shape[1]), in_axes=(None, 0)))(
            table, indices
        )
        test.assertEqual(output.shape, expected.shape)
        assert_np_equal(np.asarray(output), np.asarray(expected))

        # ----------------------------------------------------------
        # batch dim 1: 5 sets of 3 indices each, output shape (5, 3)
        expected = jax.jit(jax.vmap(jax_lookup, in_axes=(None, 1)))(table, indices)

        # test jax_kernel()
        (output,) = jax.jit(jax.vmap(partial(jk_lookup, launch_dims=indices.shape[0]), in_axes=(None, 1)))(
            table, indices
        )
        test.assertEqual(output.shape, expected.shape)
        assert_np_equal(np.asarray(output), np.asarray(expected))

        # test jax_callable()
        (output,) = jax.jit(jax.vmap(partial(jc_lookup, output_dims=indices.shape[0]), in_axes=(None, 1)))(
            table, indices
        )
        test.assertEqual(output.shape, expected.shape)
        assert_np_equal(np.asarray(output), np.asarray(expected))


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_subscript_scalar(test, device):
    """Test jax_kernel with wp.array[float] subscript syntax for scalar dtypes."""
    jp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    jax_add = jax_kernel(add_kernel_subscript)

    @jax.jit
    def f():
        n = ARRAY_SIZE
        a = jp.arange(n, dtype=jp.float32)
        b = jp.ones(n, dtype=jp.float32)
        return jax_add(a, b)

    with jax.default_device(wp.device_to_jax(device)):
        (y,) = f()

    jax.block_until_ready(y)

    result = np.asarray(y)
    expected = np.arange(1, ARRAY_SIZE + 1, dtype=np.float32)

    assert_np_equal(result, expected)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_subscript_vec(test, device):
    """Test jax_kernel with wp.array[wp.vec2] subscript syntax for vector dtypes."""
    jp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    jax_scale_vec = jax_kernel(scale_vec_kernel_subscript)

    @jax.jit
    def f():
        a = jp.arange(ARRAY_SIZE, dtype=jp.float32).reshape((ARRAY_SIZE // 2, 2))
        s = 2.0
        return jax_scale_vec(a, s)

    with jax.default_device(wp.device_to_jax(device)):
        (b,) = f()

    jax.block_until_ready(b)

    expected = 2 * np.arange(ARRAY_SIZE, dtype=np.float32).reshape((ARRAY_SIZE // 2, 2))

    assert_np_equal(b, expected)


@unittest.skipUnless(_jax_version() >= (0, 5, 0), "Jax version too old")
def test_ffi_jax_kernel_subscript_autodiff(test, device):
    """Test jax_kernel with subscript syntax and enable_backward=True."""
    jax = _import_jax()
    jp = _import_jax_numpy()

    jax_kernel = wp.jax_kernel

    jax_func = jax_kernel(
        scale_sum_square_kernel_subscript,
        num_outputs=1,
        enable_backward=True,
    )

    @partial(jax.jit, static_argnames=["s"])
    def loss(a, b, s):
        out = jax_func(a, b, s)[0]
        return jp.sum(out)

    n = ARRAY_SIZE
    a = jp.arange(n, dtype=jp.float32)
    b = jp.ones(n, dtype=jp.float32)
    s = 2.0

    with jax.default_device(wp.device_to_jax(device)):
        da, db = jax.grad(loss, argnums=(0, 1))(a, b, s)

    jax.block_until_ready([da, db])

    a_np = np.arange(n, dtype=np.float32)
    b_np = np.ones(n, dtype=np.float32)
    ref_da = 2.0 * (a_np * s + b_np) * s
    ref_db = 2.0 * (a_np * s + b_np)

    assert_np_equal(np.asarray(da), ref_da)
    assert_np_equal(np.asarray(db), ref_db)


def test_bf16_interop_jax(test, device):
    jnp = _import_jax_numpy()

    input_data = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    wp_arr = wp.array(input_data, dtype=wp.bfloat16, device=device)
    jax_arr = wp.to_jax(wp_arr)
    test.assertEqual(jax_arr.dtype, jnp.bfloat16)

    # Verify values survived the conversion
    np.testing.assert_allclose(np.asarray(jax_arr, dtype=np.float32), input_data, rtol=1e-2)

    # Reverse direction: JAX bfloat16 -> Warp bfloat16
    jax_bf16 = jnp.array(input_data, dtype=jnp.bfloat16)
    wp_from_jax = wp.from_jax(jax_bf16, dtype=wp.bfloat16)
    test.assertEqual(wp_from_jax.dtype, wp.bfloat16)
    np.testing.assert_allclose(wp_from_jax.numpy().astype(np.float32), input_data, rtol=1e-2)


class TestJax(unittest.TestCase):
    def _get_jax_cpu_device(self):
        jax = _import_jax()
        try:
            return jax.devices("cpu")[0]
        except RuntimeError as e:
            self.skipTest(f"JAX CPU backend is unavailable: {e}")

    @unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
    def test_ffi_jax_kernel_block_dim_validation(self):
        for block_dim in (0, -1):
            with self.subTest(block_dim=block_dim), self.assertRaisesRegex(ValueError, "block_dim must be positive"):
                wp.jax_kernel(triple_kernel, block_dim=block_dim)

        for block_dim in (True, False, 1.5):
            with (
                self.subTest(block_dim=block_dim),
                self.assertRaisesRegex(TypeError, "block_dim must be an integer or None"),
            ):
                wp.jax_kernel(triple_kernel, block_dim=block_dim)

        jax_kernel_64 = wp.jax_kernel(triple_kernel, block_dim=np.int64(64))
        jax_kernel_128 = wp.jax_kernel(triple_kernel, block_dim=128)
        jax_kernel_default = wp.jax_kernel(triple_kernel)
        jax_kernel_256 = wp.jax_kernel(triple_kernel, block_dim=256)
        jax_kernel_autodiff_64 = wp.jax_kernel(triple_kernel, block_dim=64, enable_backward=True)
        jax_kernel_autodiff_default = wp.jax_kernel(triple_kernel, enable_backward=True)
        self.assertEqual(jax_kernel_64.block_dim, 64)
        self.assertEqual(jax_kernel_128.block_dim, 128)
        self.assertIsNone(jax_kernel_default.block_dim)
        self.assertEqual(jax_kernel_256.block_dim, 256)
        self.assertEqual(jax_kernel_autodiff_64.block_dim, 64)
        self.assertIsNone(jax_kernel_autodiff_default.block_dim)

    @unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
    def test_ffi_jax_kernel_autodiff_retains_cpu_block_dim(self):
        """Keep forward and adjoint launches on the construction-time CPU block dimension."""
        jax = _import_jax()
        jnp = _import_jax_numpy()
        jax_cpu = self._get_jax_cpu_device()
        input_data = np.arange(257, dtype=np.float32)

        with jax.default_device(jax_cpu):
            values = jnp.asarray(input_data)
            for enabled in (False, True):
                for block_dim in (None, 1, 64):
                    for forward_enabled in (enabled, not enabled):
                        with self.subTest(enabled=enabled, block_dim=block_dim, forward_enabled=forward_enabled):
                            with mock.patch.object(wp.config, "enable_cpu_blocks", enabled):
                                wrapper = wp.jax_kernel(
                                    block_dim_scale_kernel,
                                    num_outputs=1,
                                    block_dim=block_dim,
                                    enable_backward=True,
                                    module_preload_mode=wp.JaxModulePreloadMode.NONE,
                                )

                            with mock.patch.object(wp.config, "enable_cpu_blocks", forward_enabled):
                                output, pullback = jax.vjp(lambda x, wrapper=wrapper: wrapper(x)[0], values)
                                jax.block_until_ready(output)

                            with mock.patch.object(wp.config, "enable_cpu_blocks", not forward_enabled):
                                (gradient,) = pullback(jnp.ones_like(output))
                                jax.block_until_ready(gradient)

                            expected = (256 if block_dim is None else block_dim) if enabled else 1
                            np.testing.assert_allclose(np.asarray(output), input_data * expected)
                            np.testing.assert_allclose(
                                np.asarray(gradient), np.full(input_data.size, expected, dtype=np.float32)
                            )

    @unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
    def test_ffi_jax_kernel_cpu_shaped_tile_store(self):
        """Test jax_kernel on CPU with a kernel that stores a fixed-shape tile."""
        jax = _import_jax()
        jax_cpu = self._get_jax_cpu_device()
        jax_tile_store = wp.jax_kernel(
            shaped_tile_store_kernel,
            launch_dims=1,
            output_dims=TILE_STORE_SIZE,
        )

        with jax.default_device(jax_cpu):
            (result,) = jax.jit(jax_tile_store)()

        jax.block_until_ready(result)
        assert_np_equal(np.asarray(result), np.ones(TILE_STORE_SIZE, dtype=np.float32))

    @unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
    def test_ffi_jax_callable_cpu_graph_modes(self):
        """Test that the NONE and JAX graph modes run on CPU while CUDA-only graph modes raise."""
        jax = _import_jax()
        jp = _import_jax_numpy()
        jax_cpu = self._get_jax_cpu_device()

        for graph_mode in (wp.JaxCallableGraphMode.NONE, wp.JaxCallableGraphMode.JAX):
            with self.subTest(graph_mode=graph_mode), jax.default_device(jax_cpu):
                jax_double = wp.jax_callable(double_func, graph_mode=graph_mode)
                x = jp.arange(32, dtype=jp.float32)
                (y,) = jax.jit(jax_double)(x)
                jax.block_until_ready(y)
                assert_np_equal(np.asarray(y), 2.0 * np.arange(32, dtype=np.float32))

        cuda_only_modes = (
            wp.JaxCallableGraphMode.WARP,
            wp.JaxCallableGraphMode.WARP_STAGED,
            wp.JaxCallableGraphMode.WARP_STAGED_EX,
        )
        for graph_mode in cuda_only_modes:
            with self.subTest(graph_mode=graph_mode), jax.default_device(jax_cpu):
                jax_double = wp.jax_callable(double_func, graph_mode=graph_mode)
                x = jp.arange(32, dtype=jp.float32)
                with self.assertRaisesRegex(Exception, rf"{graph_mode.name}.*CPU"):
                    y = jax.jit(jax_double)(x)
                    jax.block_until_ready(y)

    @unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
    def test_ffi_jax_callable_integer_graph_mode(self):
        """Test that an integer graph_mode argument is converted to JaxCallableGraphMode."""

        def func(x: wp.array[float], y: wp.array[float]):
            wp.launch(double_kernel, dim=x.shape, inputs=[x], outputs=[y])

        jax_func = wp.jax_callable(
            func,
            graph_mode=2,
            module_preload_mode=wp.JaxModulePreloadMode.NONE,
        )

        self.assertIs(jax_func.graph_mode, wp.JaxCallableGraphMode.WARP)

    @unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
    def test_ffi_jax_module_load_failure(self):
        """Test that a failed Warp module load surfaces as a clear FFI error."""
        jax = _import_jax()
        jax_cpu = self._get_jax_cpu_device()
        device = wp.get_device("cpu")
        module = triple_kernel.module
        self.assertIsNotNone(module.load(device, 1))

        wrappers = (
            (
                "jax_kernel",
                wp.jax_kernel(triple_kernel, module_preload_mode=wp.JaxModulePreloadMode.NONE),
            ),
            (
                "jax_callable",
                wp.jax_callable(double_func, module_preload_mode=wp.JaxModulePreloadMode.NONE),
            ),
        )
        x = jax.device_put(np.arange(8, dtype=np.float32), jax_cpu)

        for name, wrapper in wrappers:
            with self.subTest(wrapper=name):
                run = jax.jit(lambda value, wrapper=wrapper: wrapper(value)[0])
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    mock.patch.object(module, "load", return_value=None),
                    self.assertRaisesRegex(Exception, "Failed to load Warp module"),
                ):
                    y = run(x)
                    jax.block_until_ready(y)

    @unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
    def test_ffi_jax_cpu_requires_cpu_support(self):
        """Test that FFI calls on CPU arrays report a clear error when Warp lacks CPU support."""
        jax = _import_jax()
        jax_cpu = self._get_jax_cpu_device()
        x = jax.device_put(np.arange(8, dtype=np.float32), jax_cpu)
        wrappers = (
            (
                "jax_kernel",
                wp.jax_kernel(triple_kernel, module_preload_mode=wp.JaxModulePreloadMode.NONE),
            ),
            (
                "jax_callable",
                wp.jax_callable(double_func, module_preload_mode=wp.JaxModulePreloadMode.NONE),
            ),
        )

        for name, wrapper in wrappers:
            with self.subTest(wrapper=name):
                run = jax.jit(lambda value, wrapper=wrapper: wrapper(value)[0])
                with (
                    mock.patch.object(wp, "is_cpu_available", return_value=False),
                    self.assertRaisesRegex(Exception, "does not include CPU support"),
                ):
                    y = run(x)
                    jax.block_until_ready(y)

    @unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
    def test_ffi_module_preload_modes(self):
        """Test _preload_ffi_module device selection for each JaxModulePreloadMode.

        NONE must not load anything, CURRENT_DEVICE loads the Warp device mapped from the
        default JAX device and skips devices Warp cannot map, and ALL_DEVICES queries the CPU
        and CUDA backends while tolerating backends that are unavailable.
        """
        from warp._src.jax import ffi as ffi_module  # noqa: PLC0415

        with self.subTest(mode="none"):
            module = _RecordingFfiModule()
            ffi_module._preload_ffi_module(module, wp.JaxModulePreloadMode.NONE)
            self.assertEqual(module.loaded_devices, [])

        jax_device = object()
        warp_device = mock.Mock(is_cpu=False)
        module = _RecordingFfiModule()
        with self.subTest(mode="current_device"):
            with (
                mock.patch.object(ffi_module, "get_jax_device", return_value=jax_device),
                mock.patch.object(ffi_module.wp, "device_from_jax", return_value=warp_device),
            ):
                ffi_module._preload_ffi_module(module, wp.JaxModulePreloadMode.CURRENT_DEVICE)
            self.assertEqual(module.loaded_devices, [warp_device])

        with self.subTest(mode="current_device_unavailable"):
            module = _RecordingFfiModule()
            with (
                mock.patch.object(ffi_module, "get_jax_device", return_value=jax_device),
                mock.patch.object(ffi_module.wp, "device_from_jax", side_effect=RuntimeError("Device unavailable")),
            ):
                ffi_module._preload_ffi_module(module, wp.JaxModulePreloadMode.CURRENT_DEVICE)
            self.assertEqual(module.loaded_devices, [])

        cpu_0 = object()
        cpu_1 = object()
        requested_backends = []

        class FakeJax:
            @staticmethod
            def local_devices(process_index=None, backend=None, host_id=None):
                requested_backends.append(backend)
                if backend == "cpu":
                    return [cpu_0, cpu_1]
                if backend == "cuda":
                    raise RuntimeError("CUDA backend is unavailable")
                raise AssertionError(f"Unexpected backend: {backend}")

        warp_cpu = mock.Mock(is_cpu=True)
        module = _RecordingFfiModule()
        with self.subTest(mode="all_devices"):
            with (
                mock.patch.object(ffi_module, "_get_jax", return_value=FakeJax()),
                mock.patch.object(ffi_module.wp, "device_from_jax", return_value=warp_cpu),
            ):
                ffi_module._preload_ffi_module(module, wp.JaxModulePreloadMode.ALL_DEVICES)
            self.assertEqual(module.loaded_devices, [warp_cpu])
            self.assertIn("cuda", requested_backends)

    @unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
    def test_ffi_module_preload_all_devices_block_dim(self):
        """Resolve preload block dimensions consistently for CPU and CUDA."""
        from warp._src.jax import ffi as ffi_module  # noqa: PLC0415

        jax_cpu = object()
        jax_cuda = object()
        warp_cpu = mock.Mock(is_cpu=True)
        warp_cuda = mock.Mock(is_cpu=False)
        jax_devices_by_backend = {"cpu": [jax_cpu], "cuda": [jax_cuda]}
        warp_devices_by_jax_device = {jax_cpu: warp_cpu, jax_cuda: warp_cuda}

        fake_jax = mock.Mock()
        fake_jax.local_devices.side_effect = lambda *, backend: jax_devices_by_backend[backend]

        for enabled in (False, True):
            for requested in (None, JAX_TILE_BLOCK_DIM):
                with self.subTest(enabled=enabled, requested=requested):
                    module = _RecordingFfiModule()
                    with (
                        mock.patch.object(ffi_module, "_get_jax", return_value=fake_jax),
                        mock.patch.object(
                            ffi_module.wp,
                            "device_from_jax",
                            side_effect=warp_devices_by_jax_device.__getitem__,
                        ),
                        mock.patch.object(wp.config, "enable_cpu_blocks", enabled),
                    ):
                        ffi_module._preload_ffi_module(
                            module,
                            wp.JaxModulePreloadMode.ALL_DEVICES,
                            block_dim=requested,
                        )

                    cuda_block_dim = 256 if requested is None else requested
                    cpu_block_dim = cuda_block_dim if enabled else 1
                    self.assertEqual(module.load_calls, [(warp_cpu, cpu_block_dim), (warp_cuda, cuda_block_dim)])

    @unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
    def test_ffi_module_preload_load_error(self):
        """Test that module preloading propagates load errors and reports previously failed builds.

        A load that raises must propagate to the caller, and a load that returns no executable
        module (a cached build failure) must raise a RuntimeError for both the CURRENT_DEVICE
        and ALL_DEVICES preload modes.
        """
        from warp._src.jax import ffi as ffi_module  # noqa: PLC0415

        jax_device = object()
        warp_device = mock.Mock(is_cpu=False)
        module = _RecordingFfiModule(load_error=ValueError("module load failed"))
        with (
            mock.patch.object(ffi_module, "get_jax_device", return_value=jax_device),
            mock.patch.object(ffi_module.wp, "device_from_jax", return_value=warp_device),
            self.assertRaisesRegex(ValueError, "module load failed"),
        ):
            ffi_module._preload_ffi_module(module, wp.JaxModulePreloadMode.CURRENT_DEVICE)

        self.assertEqual(module.loaded_devices, [warp_device])

        with self.subTest(cached_failure="current_device"):
            module = _RecordingFfiModule(load_result=None)
            with (
                mock.patch.object(ffi_module, "get_jax_device", return_value=jax_device),
                mock.patch.object(ffi_module.wp, "device_from_jax", return_value=warp_device),
                self.assertRaisesRegex(RuntimeError, "previous build failure"),
            ):
                ffi_module._preload_ffi_module(module, wp.JaxModulePreloadMode.CURRENT_DEVICE)

        class FakeJax:
            @staticmethod
            def local_devices(process_index=None, backend=None, host_id=None):
                return [jax_device] if backend == "cpu" else []

        with self.subTest(cached_failure="all_devices"):
            module = _RecordingFfiModule(load_result=None)
            with (
                mock.patch.object(ffi_module, "_get_jax", return_value=FakeJax()),
                mock.patch.object(ffi_module.wp, "device_from_jax", return_value=warp_device),
                self.assertRaisesRegex(RuntimeError, "previous build failure"),
            ):
                ffi_module._preload_ffi_module(module, wp.JaxModulePreloadMode.ALL_DEVICES)

    @unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
    def test_ffi_jax_cpu_subprocess(self):
        """Test FFI wrappers and shard-map VMA propagation on two JAX CPU devices.

        JAX_PLATFORMS and XLA_FLAGS must be set before JAX initializes, so the checks run in
        separate processes.
        """
        _run_ffi_jax_cpu_subprocess(self)

    @unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
    def test_device_from_jax_uses_process_local_ordinal(self):
        """Map JAX GPUs by their process-local ordinal, not their global device ID."""
        jax = _import_jax()
        local_gpu = mock.Mock(platform="gpu", id=5, process_index=1, local_hardware_id=0)
        other_process_gpu = mock.Mock(platform="gpu", id=0, process_index=0, local_hardware_id=None)
        warp_gpu = object()
        with (
            mock.patch.object(jax, "process_index", return_value=1),
            mock.patch.object(wp, "get_cuda_device", return_value=warp_gpu) as get_cuda_device,
        ):
            self.assertIs(wp.device_from_jax(local_gpu), warp_gpu)
            get_cuda_device.assert_called_once_with(0)
            with self.assertRaisesRegex(RuntimeError, "belongs to process 0"):
                wp.device_from_jax(other_process_gpu)

    @unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
    def test_device_to_jax_returns_process_local_devices(self):
        """Match Warp devices to JAX devices of the current process by process-local ordinal."""
        jax = _import_jax()
        # With local_device_ids, local JAX devices need not be ordered by their ordinal.
        local_gpus = [mock.Mock(local_hardware_id=1), mock.Mock(local_hardware_id=0)]
        local_cpu = mock.Mock()
        warp_devices = {
            "cuda:0": mock.Mock(is_cuda=True, ordinal=0),
            "cuda:2": mock.Mock(is_cuda=True, ordinal=2),
            "cpu": mock.Mock(is_cuda=False),
        }

        local_devices = {"cuda": local_gpus, "cpu": [local_cpu]}

        with (
            mock.patch.object(jax, "local_devices", side_effect=lambda backend: local_devices[backend]),
            mock.patch.object(wp, "get_device", side_effect=warp_devices.__getitem__),
        ):
            self.assertIs(wp.device_to_jax("cuda:0"), local_gpus[1])
            self.assertIs(wp.device_to_jax("cpu"), local_cpu)
            with self.assertRaisesRegex(RuntimeError, "not available"):
                wp.device_to_jax("cuda:2")

    @unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
    @unittest.skipIf(sys.platform == "win32", "JAX's multi-process CPU backend requires Linux or macOS")
    def test_device_lookup_jax_distributed_cpu(self):
        """Look up JAX CPU devices in a two-process ``jax.distributed`` program."""
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu"}
        _run_jax_distributed_device_lookup(self, [env, env])

    @unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
    def test_warp_graph_replay_releases_callback_lock_and_evicts_per_device(self):
        """WARP mode must cache per device and release all locks before launch and eviction."""
        ffi = wp._src.jax.ffi

        def dummy_func(a: wp.array[float], b: wp.array[float]):
            pass

        cb = ffi.FfiCallable(
            dummy_func,
            num_outputs=1,
            graph_mode=wp.JaxCallableGraphMode.WARP,
            vmap_method=None,
            output_dims=None,
            in_out_argnames=None,
            stage_in_argnames=None,
            stage_out_argnames=None,
            graph_cache_max=1,
            module_preload_mode=wp.JaxModulePreloadMode.NONE,
        )
        call_desc = ffi.FfiCallDesc({})

        def make_buffers(in_ptr, out_ptr):
            inputs = [mock.Mock(contents=mock.Mock(data=in_ptr))]
            outputs = [mock.Mock(contents=mock.Mock(data=out_ptr))]
            return inputs, outputs

        destroyed = []
        created_graphs = []
        next_exec = 100

        class FakeGraph:
            def __init__(self, graph_id, device):
                self.graph = graph_id
                self.graph_exec = None
                self.device = device

            def __del__(self):
                # Destruction must never run while holding the global FFI lock or cache lock.
                destroyed.append((self.graph, ffi._FFI_CALLBACK_LOCK.locked(), cb._captures_lock.locked()))

        class FakeScopedCapture:
            def __init__(self, device):
                self._device = device
                self.graph = None

            def __enter__(self):
                assert ffi._FFI_CALLBACK_LOCK.locked()
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                graph_id = len(created_graphs) + 1
                self.graph = FakeGraph(graph_id, self._device)
                created_graphs.append(graph_id)

        class FakeStream:
            def __init__(self, device, cuda_stream=None):
                self.device = device
                self.cuda_stream = cuda_stream

        fake_devices = {0: mock.Mock(context=0xD0), 1: mock.Mock(context=0xD1)}
        current_device = threading.local()

        def fake_get_cuda_device(ordinal):
            dev = fake_devices[ordinal]
            current_device.dev = dev
            return dev

        create_exec_locks = []
        launch_locks = []
        launch_hook = None

        def fake_create_exec(context, stream, graph, exec_out_ptr):
            nonlocal next_exec
            create_exec_locks.append((ffi._FFI_CALLBACK_LOCK.locked(), cb._captures_lock.locked()))
            next_exec += 1
            ctypes.cast(exec_out_ptr, ctypes.POINTER(ctypes.c_void_p)).contents.value = next_exec
            return True

        def fake_launch(graph_exec, stream):
            launch_locks.append((graph_exec, stream, ffi._FFI_CALLBACK_LOCK.locked(), cb._captures_lock.locked()))
            if launch_hook is not None:
                launch_hook(graph_exec, stream)
            return True

        fake_core = mock.Mock(
            wp_cuda_graph_create_exec=fake_create_exec,
            wp_cuda_graph_launch=fake_launch,
        )
        fake_runtime = mock.Mock(core=fake_core, get_error_string=lambda: "mock error")

        with (
            mock.patch.object(wp._src.context, "runtime", fake_runtime),
            mock.patch.object(ffi, "get_device_ordinal_from_callframe", side_effect=lambda frame: frame.ordinal),
            mock.patch.object(ffi, "_load_ffi_module"),
            mock.patch.object(wp, "get_module", return_value=mock.Mock()),
            mock.patch.object(wp, "get_cuda_device", side_effect=fake_get_cuda_device),
            mock.patch.object(wp, "Stream", FakeStream),
            mock.patch.object(wp, "ScopedStream", side_effect=lambda *a, **kw: contextlib.nullcontext()),
            mock.patch.object(wp, "ScopedCapture", side_effect=lambda: FakeScopedCapture(current_device.dev)),
            mock.patch.object(cb, "_build_arg_list", return_value=[None, None]),
        ):
            # Capture one graph per device; graph_cache_max=1 is per device.
            cb._run_warp_captured(mock.Mock(ordinal=0), 0, call_desc, *make_buffers(0x1000, 0x2000), 0xA0)
            cb._run_warp_captured(mock.Mock(ordinal=1), 0, call_desc, *make_buffers(0x1000, 0x2000), 0xB0)
            self.assertEqual(cb.graph_cache_size, 2)
            self.assertEqual(len(destroyed), 0)

            # A cache miss on device 0 evicts device 0's old graph outside all locks,
            # leaving device 1's cached graph untouched.
            cb._run_warp_captured(mock.Mock(ordinal=0), 0, call_desc, *make_buffers(0x3000, 0x4000), 0xA0)
            self.assertEqual(cb.graph_cache_size, 2)
            self.assertEqual(len(cb.captures[0]), 1)
            self.assertEqual(len(cb.captures[1]), 1)
            self.assertEqual(destroyed, [(1, False, False)])

            # Concurrent eviction while a cache-hit launch is in flight must keep the graph alive
            # until launch completes, and a blocked launch on device 0 must not block device 1.
            in_launch = threading.Event()
            release_launch = threading.Event()
            peer_done = threading.Event()

            def blocking_launch(graph_exec, stream):
                if stream == 0xA0:
                    in_launch.set()
                    self.assertTrue(release_launch.wait(timeout=5.0))

            launch_hook = blocking_launch
            errors = []

            def run_hit():
                try:
                    cb._run_warp_captured(mock.Mock(ordinal=0), 0, call_desc, *make_buffers(0x3000, 0x4000), 0xA0)
                except Exception as exc:
                    errors.append(exc)

            hit_thread = threading.Thread(target=run_hit)
            hit_thread.start()
            self.assertTrue(in_launch.wait(timeout=5.0))

            # Evict everything while device 0's cache hit is still inside wp_cuda_graph_launch.
            destroyed_before_clear = len(destroyed)
            wp.clear_jax_callable_graph_cache(cb)
            # Device 1's graph (id=2) is destroyed immediately outside locks, while device 0's
            # in-flight graph (id=3) stays alive via the launching thread's strong reference.
            destroyed_ids_mid_launch = [gid for gid, _, _ in destroyed[destroyed_before_clear:]]
            self.assertEqual(destroyed_ids_mid_launch, [2])

            # Device 1 can still acquire _FFI_CALLBACK_LOCK for a cache miss while device 0 is blocked.
            def run_peer():
                try:
                    cb._run_warp_captured(mock.Mock(ordinal=1), 0, call_desc, *make_buffers(0x5000, 0x6000), 0xB0)
                    peer_done.set()
                except Exception as exc:
                    errors.append(exc)

            peer_thread = threading.Thread(target=run_peer)
            peer_thread.start()
            self.assertTrue(peer_done.wait(timeout=5.0))
            peer_thread.join(timeout=5.0)

            release_launch.set()
            hit_thread.join(timeout=5.0)
            launch_hook = None
            self.assertEqual(errors, [])

            # Now device 0's evicted graph (id=3) has been destroyed outside all locks.
            self.assertIn((3, False, False), destroyed)

            # Clearing the cache while a cache-miss launch is in flight must not defer
            # destruction of previously cached graphs into the miss thread's _captures_lock.
            wp.clear_jax_callable_graph_cache(cb)
            cb.graph_cache_max = 4
            cb._run_warp_captured(mock.Mock(ordinal=0), 0, call_desc, *make_buffers(0x6100, 0x6200), 0xA0)
            pre_miss_graph_id = created_graphs[-1]
            in_miss_launch = threading.Event()
            release_miss_launch = threading.Event()

            def blocking_miss_launch(graph_exec, stream):
                if stream == 0xA0:
                    in_miss_launch.set()
                    self.assertTrue(release_miss_launch.wait(timeout=5.0))

            launch_hook = blocking_miss_launch
            miss_errors = []

            def run_miss():
                try:
                    cb._run_warp_captured(mock.Mock(ordinal=0), 0, call_desc, *make_buffers(0x6300, 0x6400), 0xA0)
                except Exception as exc:
                    miss_errors.append(exc)

            miss_thread = threading.Thread(target=run_miss)
            miss_thread.start()
            self.assertTrue(in_miss_launch.wait(timeout=5.0))
            destroyed_before_miss_clear = len(destroyed)
            wp.clear_jax_callable_graph_cache(cb)
            self.assertEqual(destroyed[destroyed_before_miss_clear:], [(pre_miss_graph_id, False, False)])
            release_miss_launch.set()
            miss_thread.join(timeout=5.0)
            launch_hook = None
            self.assertEqual(miss_errors, [])
            wp.clear_jax_callable_graph_cache(cb)

            # Distinct streams on the same device must not share a cudaGraphExec_t.
            cb._run_warp_captured(mock.Mock(ordinal=0), 0, call_desc, *make_buffers(0x7000, 0x8000), 0xA0)
            cb._run_warp_captured(mock.Mock(ordinal=0), 0, call_desc, *make_buffers(0x7000, 0x8000), 0xA1)
            self.assertEqual(len(cb.captures[0]), 2)

            # Lowering graph_cache_max trims per-device caches outside locks.
            cb.graph_cache_max = 1
            self.assertEqual(len(cb.captures[0]), 1)
            wp.clear_jax_callable_graph_cache(cb)

        self.assertTrue(create_exec_locks)
        self.assertTrue(all(not cb_locked and not cap_locked for cb_locked, cap_locked in create_exec_locks))
        self.assertTrue(launch_locks)
        self.assertTrue(all(not cb_locked and not cap_locked for _, _, cb_locked, cap_locked in launch_locks))
        self.assertTrue(all(not cb_locked and not cap_locked for _, cb_locked, cap_locked in destroyed))

    @unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
    def test_staged_internal_replay_releases_callback_lock(self):
        """WARP_STAGED must release _FFI_CALLBACK_LOCK before copies, updates, and graph launches."""
        ffi = wp._src.jax.ffi

        def dummy_func(a: wp.array[float], b: wp.array[float], c: wp.array[float]):
            pass

        cb = ffi.FfiCallable(
            dummy_func,
            num_outputs=1,
            graph_mode=wp.JaxCallableGraphMode.WARP_STAGED,
            vmap_method=None,
            output_dims=None,
            in_out_argnames=None,
            stage_in_argnames=["a"],
            stage_out_argnames=None,
            graph_cache_max=None,
            module_preload_mode=wp.JaxModulePreloadMode.NONE,
        )
        call_desc = ffi.FfiCallDesc({})

        def make_buffers(a_ptr, b_ptr, c_ptr):
            def buffer(ptr):
                return mock.Mock(contents=mock.Mock(data=ptr, dims=[4], rank=1))

            return [buffer(a_ptr), buffer(b_ptr)], [buffer(c_ptr)]

        active_context = threading.local()

        class FakeContextGuard:
            def __init__(self, context):
                self._context = context

            def __enter__(self):
                stack = getattr(active_context, "stack", None)
                if stack is None:
                    stack = []
                    active_context.stack = stack
                stack.append(getattr(active_context, "ctx", None))
                active_context.ctx = self._context

            def __exit__(self, exc_type, exc_value, traceback):
                active_context.ctx = active_context.stack.pop()

        fake_devices = {
            0: mock.Mock(context=0xD0, context_guard=FakeContextGuard(0xD0)),
            1: mock.Mock(context=0xD1, context_guard=FakeContextGuard(0xD1)),
        }
        current_device = threading.local()

        def fake_get_cuda_device(ordinal):
            dev = fake_devices[ordinal]
            current_device.dev = dev
            return dev

        class FakeGraph:
            def __init__(self, graph_id, device):
                self.graph = graph_id
                self.graph_exec = None
                self.device = device

        class FakeScopedCapture:
            def __init__(self, device):
                self._device = device
                self.graph = None

            def __enter__(self):
                assert ffi._FFI_CALLBACK_LOCK.locked()
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                self.graph = FakeGraph(1, self._device)

        class FakeStream:
            def __init__(self, device, cuda_stream=None):
                self.device = device
                self.cuda_stream = cuda_stream

        def fake_prepare_staging(args, desc):
            desc.input_staging_arrays = [mock.Mock(ptr=0xA000)]
            desc.output_staging_arrays = [mock.Mock(ptr=0xB000)]
            static_dst = mock.Mock(ptr=0xC000)
            desc.static_staging_arrays = [static_dst]
            desc.input_memcpy_count = 1
            desc.input_memcpy_indices = [0]
            desc.input_memcpy_srcs = (ctypes.c_void_p * 1)(0x1000)
            desc.input_memcpy_dsts = (ctypes.c_void_p * 1)(0xA000)
            desc.input_memcpy_sizes = (ctypes.c_size_t * 1)(16)
            desc.input_memcpy_kinds = (ctypes.c_int * 1)(1)
            desc.output_memcpy_count = 1
            desc.output_memcpy_indices = [0]
            desc.output_memcpy_srcs = (ctypes.c_void_p * 1)(0xB000)
            desc.output_memcpy_dsts = (ctypes.c_void_p * 1)(0x2000)
            desc.output_memcpy_sizes = (ctypes.c_size_t * 1)(16)
            desc.output_memcpy_kinds = (ctypes.c_int * 1)(1)
            return [(static_dst, mock.Mock(ptr=0x1500, size=4, dtype=wp.float32))]

        lock_states = []
        fail_first_initial_copy = True
        fail_first_launch = True
        in_update = threading.Event()
        release_update = threading.Event()
        block_device0_update = False

        def fake_memcpy_batch(context, dsts, srcs, sizes, count, stream):
            nonlocal fail_first_initial_copy
            lock_states.append(("memcpy_batch", ffi._FFI_CALLBACK_LOCK.locked()))
            if fail_first_initial_copy:
                fail_first_initial_copy = False
                return False
            return True

        def fake_insert_memcpy_batch(context, stream, dsts, srcs, sizes, kinds, count, nodes_ret):
            assert ffi._FFI_CALLBACK_LOCK.locked()
            for i in range(count):
                nodes_ret[i] = 0x500 + i
            return True

        def fake_capture_launch(graph, stream=None):
            nonlocal fail_first_launch
            lock_states.append(("capture_launch", ffi._FFI_CALLBACK_LOCK.locked()))
            if fail_first_launch:
                fail_first_launch = False
                raise RuntimeError("injected create_exec failure")
            graph.graph_exec = ctypes.c_void_p(0x900)

        update_contexts = []
        next_event_id = 0xE00
        ready_events = set()
        destroyed_events = []

        def fake_event_create(context, flags):
            nonlocal next_event_id
            lock_states.append(("event_create", ffi._FFI_CALLBACK_LOCK.locked()))
            next_event_id += 1
            return next_event_id

        def fake_event_record(event, stream, external):
            lock_states.append(("event_record", ffi._FFI_CALLBACK_LOCK.locked()))

        def fake_event_query(event):
            lock_states.append(("event_query", ffi._FFI_CALLBACK_LOCK.locked()))
            return 0 if event in ready_events else 600

        def fake_event_destroy(event):
            lock_states.append(("event_destroy", ffi._FFI_CALLBACK_LOCK.locked()))
            destroyed_events.append(event)

        def fake_update_memcpy_batch(graph_exec, nodes, dsts, srcs, sizes, kinds, count):
            lock_states.append(("update_memcpy_batch", ffi._FFI_CALLBACK_LOCK.locked()))
            update_contexts.append(getattr(active_context, "ctx", None))
            if block_device0_update and srcs[0] == 0x3000:
                in_update.set()
                self.assertTrue(release_update.wait(timeout=5.0))
            return True

        def fake_graph_launch(graph_exec, stream):
            lock_states.append(("graph_launch", ffi._FFI_CALLBACK_LOCK.locked()))
            return True

        fake_core = mock.Mock(
            wp_memcpy_batch=fake_memcpy_batch,
            wp_cuda_graph_insert_memcpy_batch=fake_insert_memcpy_batch,
            wp_cuda_graph_update_memcpy_batch=fake_update_memcpy_batch,
            wp_cuda_graph_launch=fake_graph_launch,
            wp_cuda_stream_is_capturing=lambda stream: 0,
            wp_cuda_event_create=fake_event_create,
            wp_cuda_event_record=fake_event_record,
            wp_cuda_event_query=fake_event_query,
            wp_cuda_event_destroy=fake_event_destroy,
        )
        fake_runtime = mock.Mock(core=fake_core, get_error_string=lambda: "mock error")

        with (
            mock.patch.object(wp._src.context, "runtime", fake_runtime),
            mock.patch.object(ffi, "get_device_ordinal_from_callframe", side_effect=lambda frame: frame.ordinal),
            mock.patch.object(ffi, "_load_ffi_module"),
            mock.patch.object(wp, "get_module", return_value=mock.Mock()),
            mock.patch.object(wp, "get_cuda_device", side_effect=fake_get_cuda_device),
            mock.patch.object(wp, "Stream", FakeStream),
            mock.patch.object(wp, "ScopedStream", side_effect=lambda *a, **kw: contextlib.nullcontext()),
            mock.patch.object(wp, "ScopedCapture", side_effect=lambda: FakeScopedCapture(current_device.dev)),
            mock.patch.object(wp._src.context, "_launch_cuda_graph", side_effect=fake_capture_launch),
            mock.patch.object(cb, "_build_arg_list", return_value=[None, None, None]),
            mock.patch.object(cb, "_prepare_staging", side_effect=fake_prepare_staging),
        ):
            try:
                # A failed initial staging copy must retain its destination buffers for in-flight
                # copies and leave the stream descriptor uninitialized for retry.
                with self.assertRaisesRegex(RuntimeError, "Failed to initialize staging buffers"):
                    cb._run_staged_internal(
                        mock.Mock(ordinal=0), call_desc, *make_buffers(0x1000, 0x1500, 0x2000), 0xA0
                    )
                self.assertIsNone(call_desc.staged_streams[(0, 0xA0, (4,), (4,), (4,))].capture)
                self.assertEqual(len(call_desc.staged_streams[(0, 0xA0, (4,), (4,), (4,))]._retired_staging_arrays), 1)

                # A failed initial capture_launch must not publish a half-initialized capture and
                # must also retain the staging buffers whose initial copies are already in flight.
                with self.assertRaisesRegex(RuntimeError, "injected create_exec failure"):
                    cb._run_staged_internal(
                        mock.Mock(ordinal=0), call_desc, *make_buffers(0x1000, 0x1500, 0x2000), 0xA0
                    )
                self.assertIsNone(call_desc.staged_streams[(0, 0xA0, (4,), (4,), (4,))].capture)
                self.assertEqual(len(call_desc.staged_streams[(0, 0xA0, (4,), (4,), (4,))]._retired_staging_arrays), 2)

                # Retry succeeds and publishes the capture; retired batches stay retained while
                # their completion events report CUDA_ERROR_NOT_READY.
                cb._run_staged_internal(mock.Mock(ordinal=0), call_desc, *make_buffers(0x1000, 0x1500, 0x2000), 0xA0)
                self.assertIsNotNone(call_desc.staged_streams[(0, 0xA0, (4,), (4,), (4,))].capture)
                self.assertEqual(len(call_desc.staged_streams[(0, 0xA0, (4,), (4,), (4,))]._retired_staging_arrays), 2)

                # Once the stream events complete, a subsequent replay reclaims the retired buffers
                # outside _FFI_CALLBACK_LOCK without synchronizing.
                retired_events = [ev for ev, _ in call_desc.staged_streams[(0, 0xA0, (4,), (4,), (4,))]._retired_staging_arrays]
                ready_events.update(retired_events)
                cb._run_staged_internal(mock.Mock(ordinal=0), call_desc, *make_buffers(0x1000, 0x1500, 0x2000), 0xA0)
                self.assertEqual(call_desc.staged_streams[(0, 0xA0, (4,), (4,), (4,))]._retired_staging_arrays, [])
                self.assertEqual(destroyed_events, retired_events)

                # Blocking device 0 during replay must not block device 1 from capturing and launching.
                block_device0_update = True
                errors = []
                peer_done = threading.Event()

                def run_dev0_replay():
                    try:
                        cb._run_staged_internal(
                            mock.Mock(ordinal=0), call_desc, *make_buffers(0x3000, 0x1500, 0x4000), 0xA0
                        )
                    except Exception as exc:
                        errors.append(exc)

                dev0_thread = threading.Thread(target=run_dev0_replay)
                dev0_thread.start()
                self.assertTrue(in_update.wait(timeout=5.0))

                def run_dev1_capture():
                    try:
                        cb._run_staged_internal(
                            mock.Mock(ordinal=1), call_desc, *make_buffers(0x5000, 0x5500, 0x6000), 0xB0
                        )
                        peer_done.set()
                    except Exception as exc:
                        errors.append(exc)

                dev1_thread = threading.Thread(target=run_dev1_capture)
                dev1_thread.start()
                self.assertTrue(peer_done.wait(timeout=5.0))
                dev1_thread.join(timeout=5.0)

                release_update.set()
                dev0_thread.join(timeout=5.0)
                self.assertEqual(errors, [])
            finally:
                for desc in call_desc.staged_streams.values():
                    desc._retired_staging_arrays.clear()

        self.assertTrue(lock_states)
        self.assertTrue(all(not locked for _, locked in lock_states), lock_states)
        self.assertEqual(update_contexts, [0xD0, 0xD0])
        self.assertIsNone(getattr(active_context, "ctx", None))

    @unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
    def test_staged_external_collective(self):
        if len(pmap_warp_devices) < 2 or not all(
            device.is_cuda and device in jax_candidate_devices for device in pmap_warp_devices[:2]
        ):
            self.skipTest("Requires two selected JAX CUDA devices")
        for device in pmap_warp_devices[:2]:
            _check_jax_device(self, device)
        # CUDA reads its queue size before the first launch in the process.
        result = subprocess.run(
            [sys.executable, "-m", "warp.tests.interop.aux_test_jax_staged_collective"],
            env={**os.environ, "CUDA_SCALE_LAUNCH_QUEUES": "0.25x"},
            capture_output=True,
            text=True,
            timeout=240,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    @unittest.skipUnless(_jax_version() >= (0, 5, 0), "JAX version too old")
    def test_device_lookup_jax_distributed_cuda(self):
        """Look up JAX GPUs in a two-process ``jax.distributed`` program with one GPU per process."""
        if wp.get_cuda_device_count() < 2:
            self.skipTest("Requires at least two CUDA devices")

        # Set the JAX platforms explicitly so that a JAX_PLATFORMS setting in the environment can't hide the GPUs.
        # Newer XLA refuses to start jax.distributed when the processes' GPUs are different models. These checks
        # don't run anything across processes, so allow machines with mixed GPU models.
        env = {**os.environ, "JAX_PLATFORMS": "cuda,cpu", "XLA_PJRT_GPU_VALIDATE_TOPOLOGY": "false"}
        gpus = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0,1").split(",")[:2]
        process_envs = [{**env, "CUDA_VISIBLE_DEVICES": gpu} for gpu in gpus]

        # Skip if JAX can't use CUDA, such as with a CPU-only JAX installation.
        probe = subprocess.run(
            [sys.executable, "-c", "import jax; jax.devices('cuda')"],
            env=process_envs[0],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if probe.returncode != 0:
            error = probe.stderr.strip().splitlines() or [f"exit code {probe.returncode}"]
            self.skipTest(f"JAX can't use CUDA: {error[-1]}")

        _run_jax_distributed_device_lookup(self, process_envs, require_gpu=True)


# try adding Jax tests if Jax is installed correctly
try:
    import jax
except Exception as error:
    print(f"Skipping JAX tests due to exception: {error}")
else:
    # NOTE: we must enable 64-bit types in Jax to test the full gamut of types
    jax.config.update("jax_enable_x64", True)

    jax_candidate_devices = get_test_devices()
    jax_cuda_candidate_devices = [device for device in jax_candidate_devices if device.is_cuda]
    jax_cpu_candidate_devices = [device for device in jax_candidate_devices if device.is_cpu]

    # pmap tests dispatch across all local JAX devices; register them when those map onto
    # candidate test devices and defer the JAX availability probe to run time.
    try:
        pmap_warp_devices = [wp.device_from_jax(d) for d in jax.local_devices()]
    except (IndexError, RuntimeError):
        pmap_warp_devices = []
    pmap_devices_are_candidates = bool(pmap_warp_devices) and all(d in jax_candidate_devices for d in pmap_warp_devices)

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

    def _check_pmap_devices(test, _device):
        for device in pmap_warp_devices:
            _check_jax_device(test, device)

    add_function_test(TestJax, "test_dtype_from_jax", test_dtype_from_jax, devices=None)
    add_function_test(TestJax, "test_dtype_to_jax", test_dtype_to_jax, devices=None)
    if jax_candidate_devices:
        add_function_test(
            TestJax,
            "test_device_conversion",
            test_device_conversion,
            devices=jax_candidate_devices,
            device_check=_check_jax_device,
        )

    if jax.__version_info__ >= (0, 5, 0):
        if jax_candidate_devices:
            # FFI-based tests run on any JAX-compatible device (CPU or CUDA)
            jax_kernel_ffi_tests = (
                test_jax_kernel_basic,
                test_jax_kernel_scalar,
                test_jax_kernel_vecmat,
                test_jax_kernel_multiarg,
                test_jax_kernel_launch_dims,
                test_jax_kernel_accepts_oversized_compile_time_dead_scalar_tid_launch_dims,
            )
            backend_neutral_ffi_tests = (
                *jax_kernel_ffi_tests,
                # direct FFI kernels
                test_ffi_jax_kernel_add,
                test_ffi_jax_kernel_sincos,
                test_ffi_jax_kernel_diagonal,
                test_ffi_jax_kernel_in_out,
                test_ffi_jax_kernel_cache_argnames,
                test_ffi_jax_kernel_scale_vec_constant,
                test_ffi_jax_kernel_scale_vec_static,
                test_ffi_jax_kernel_launch_dims_default,
                test_ffi_jax_kernel_launch_dims_custom,
                test_ffi_jax_kernel_validates_all_target_block_dims_during_tracing,
                test_ffi_jax_kernel_rejects_oversized_explicit_scalar_tid_launch_dims,
                test_ffi_jax_kernel_rejects_oversized_explicit_tuple_tid_launch_dims,
                test_ffi_jax_kernel_rejects_oversized_inferred_scalar_tid_launch_dims,
                test_ffi_jax_kernel_rejects_oversized_inferred_tuple_tid_launch_dims,
                # callables
                test_ffi_jax_callable_scale_constant,
                test_ffi_jax_callable_scale_static,
                test_ffi_jax_callable_in_out,
                test_ffi_jax_callable_cache_argnames,
                test_ffi_jax_callable_cache_stage_argnames,
                # autodiff and subscript annotations
                test_ffi_jax_kernel_autodiff_simple,
                test_ffi_jax_kernel_block_dim_autodiff,
                test_ffi_jax_kernel_autodiff_jit_of_grad_simple,
                test_ffi_jax_kernel_autodiff_multi_output,
                test_ffi_jax_kernel_autodiff_jit_of_grad_multi_output,
                test_ffi_jax_kernel_autodiff_2d,
                test_ffi_jax_kernel_autodiff_vec2,
                test_ffi_jax_kernel_autodiff_mat22,
                test_ffi_jax_kernel_autodiff_static_required,
                test_ffi_jax_kernel_launch_dims_autodiff_basic,
                test_ffi_jax_kernel_launch_dims_autodiff_gradient,
                test_ffi_jax_kernel_launch_dims_autodiff_separate_cache,
                test_ffi_jax_kernel_autodiff_per_call_override_rejected,
                test_ffi_jax_kernel_output_dims_autodiff_still_blocked,
                test_ffi_jax_kernel_launch_dims_autodiff_vmap,
                test_ffi_jax_kernel_subscript_scalar,
                test_ffi_jax_kernel_subscript_vec,
                test_ffi_jax_kernel_subscript_autodiff,
            )

            for test_func in backend_neutral_ffi_tests:
                test_name = f"{test_func.__name__}_ffi" if test_func in jax_kernel_ffi_tests else test_func.__name__
                add_function_test(
                    TestJax,
                    test_name,
                    test_func,
                    devices=jax_candidate_devices,
                    device_check=_check_jax_device,
                )

            add_function_test(
                TestJax,
                test_ffi_jax_kernel_block_dim_tile.__name__,
                test_ffi_jax_kernel_block_dim_tile,
                devices=jax_candidate_devices,
                device_check=_check_jax_device,
                enable_cpu_blocks=True,
            )

            if jax_cpu_candidate_devices:
                add_function_test(
                    TestJax,
                    f"{test_ffi_jax_kernel_block_dim_autodiff.__name__}_cpu_blocks",
                    test_ffi_jax_kernel_block_dim_autodiff,
                    devices=jax_cpu_candidate_devices,
                    device_check=_check_jax_device,
                    enable_cpu_blocks=True,
                )

            for vmap_method in ["broadcast_all", "sequential"]:
                add_function_test(
                    TestJax,
                    f"test_ffi_vmap_add_{vmap_method}",
                    partial(test_ffi_vmap_add, vmap_method=vmap_method),
                    devices=jax_candidate_devices,
                    device_check=_check_jax_device,
                )
                add_function_test(
                    TestJax,
                    f"test_ffi_vmap_rowsum_{vmap_method}",
                    partial(test_ffi_vmap_rowsum, vmap_method=vmap_method),
                    devices=jax_candidate_devices,
                    device_check=_check_jax_device,
                )
                add_function_test(
                    TestJax,
                    f"test_ffi_vmap_lookup_{vmap_method}",
                    partial(test_ffi_vmap_lookup, vmap_method=vmap_method),
                    devices=jax_candidate_devices,
                    device_check=_check_jax_device,
                )

        if pmap_devices_are_candidates:
            pmap_tests = (
                test_ffi_jax_callable_pmap_multi_output,
                test_ffi_jax_callable_pmap_mul,
                test_ffi_jax_callable_pmap_multi_stage,
                test_ffi_jax_callable_shard_map_graph_modes,
                test_ffi_jax_kernel_autodiff_pmap_triple,
                test_ffi_jax_kernel_autodiff_pmap_multi_output,
            )
            for test_func in pmap_tests:
                add_function_test(
                    TestJax, test_func.__name__, test_func, devices=None, device_check=_check_pmap_devices
                )

        try:
            jax_local_cpu_devices = jax.local_devices(backend="cpu")
        except RuntimeError:
            jax_local_cpu_devices = []
        if len(jax_local_cpu_devices) >= 2:
            shard_map_tests = (
                test_ffi_shard_map_preserves_vma,
                test_ffi_shard_map_aggregates_input_vma,
                test_ffi_shard_map_vma_rank_change,
            )
            for test_func in shard_map_tests:
                add_function_test(TestJax, test_func.__name__, test_func, devices=None)

    if jax_cuda_candidate_devices and jax.__version_info__ >= (0, 5, 0):
        cuda_only_jax_tests = (
            test_ffi_jax_callable_graph_cache,
            test_ffi_jax_callable_clear_staged_cache,
            test_ffi_jax_callable_graph_replay_skips_module_load,
            test_ffi_jax_callable_selective_staged_inputs,
            test_ffi_jax_callable_staged_setup_retry,
            test_ffi_jax_cuda_requires_cuda_support,
        )
        for test_func in cuda_only_jax_tests:
            add_function_test(
                TestJax,
                test_func.__name__,
                test_func,
                devices=jax_cuda_candidate_devices,
                device_check=_check_jax_device,
            )

        if jax_cpu_candidate_devices:
            add_function_test(
                TestJax,
                "test_ffi_jax_mixed_devices",
                test_ffi_jax_mixed_devices,
                devices=jax_cuda_candidate_devices,
                device_check=_check_jax_device,
            )

    # bfloat16 tests require arch >= 80
    bf16_jax_devices = [
        device for device in jax_candidate_devices if device.is_cpu or (device.is_cuda and device.arch >= 80)
    ]
    if bf16_jax_devices:
        add_function_test(
            TestJax,
            "test_bf16_interop_jax",
            test_bf16_interop_jax,
            devices=bf16_jax_devices,
            device_check=_check_jax_device,
        )

if __name__ == "__main__":
    unittest.main(verbosity=2)
