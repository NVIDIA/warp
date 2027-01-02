# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
import unittest

import numpy as np

import warp as wp
from warp.tests import aux_test_tile_reduce_warnings as warning_kernels
from warp.tests.unittest_utils import *

TILE_M = wp.constant(8)
TILE_N = wp.constant(4)
TILE_K = wp.constant(8)

# num threads per-tile
TILE_DIM = 64

PARTIAL_BLOCK_DIM = 64
PARTIAL_ACTIVE_DIM = 32
PARTIAL_SCAN_DIM = 128


def _nvrtc_log(python_module, kernel_name, arch):
    """Compile a module through NVRTC and return its compiler log."""
    script = """
import importlib
import os
import sys
import tempfile

import warp as wp

python_module = importlib.import_module(sys.argv[1])
kernel = getattr(python_module, sys.argv[2])
arch = int(sys.argv[3])

with wp.ScopedLogLevel(wp.LOG_DEBUG):
    with tempfile.TemporaryDirectory() as build_dir:
        wp.compile_aot_module(
            kernel.module,
            device=None,
            arch=arch,
            module_dir=os.path.join(build_dir, "module"),
            use_ptx=True,
        )
"""
    result = subprocess.run(
        [sys.executable, "-c", script, python_module.__name__, kernel_name, str(arch)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode != 0:
        raise RuntimeError(f"NVRTC subprocess failed:\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}")
    return result.stdout


@wp.kernel
def tile_sum_kernel(input: wp.array2d[float], output: wp.array[float]):
    # output tile index
    i = wp.tid()

    n = input.shape[1]
    count = int(n / TILE_DIM)

    s = wp.tile_zeros(shape=1, dtype=float)

    for j in range(count):
        a = wp.tile_load(input[i], shape=TILE_DIM, offset=j * TILE_DIM)
        s += wp.tile_sum(a) * 0.5

    wp.tile_store(output, s, offset=i)


def test_tile_reduce_sum(test, device):
    batch_count = 56

    N = TILE_DIM * 3

    rng = np.random.default_rng(42)
    input = rng.random((batch_count, N), dtype=np.float32)

    input_wp = wp.array(input, requires_grad=True, device=device)
    output_wp = wp.zeros(batch_count, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(
            tile_sum_kernel, dim=[batch_count], inputs=[input_wp, output_wp], block_dim=TILE_DIM, device=device
        )

    sum_wp = output_wp.numpy()
    for i in range(batch_count):
        sum_np = np.sum(input[i]) * 0.5
        test.assertAlmostEqual(sum_wp[i], sum_np, places=4)

    output_wp.grad.fill_(1.0)

    tape.backward()

    assert_np_equal(input_wp.grad.numpy(), np.ones_like(input) * 0.5, tol=1.0e-4)


@wp.kernel
def tile_sum_bfloat16_kernel(input: wp.array[wp.bfloat16], output: wp.array[wp.bfloat16]):
    t = wp.tile_load(input, shape=TILE_M)
    wp.tile_store(output, wp.tile_sum(t))


def test_tile_reduce_sum_bfloat16(test, device):
    """Sum a bfloat16 tile and verify the reduction stays exact.

    On CUDA this exercises the bfloat16 warp-shuffle reduction overload. Values and partial
    sums stay below 256 so the result is exact in bfloat16.
    """
    values = np.arange(1, TILE_M + 1, dtype=np.float32)
    input_wp = wp.array(values, dtype=wp.bfloat16, device=device)
    output_wp = wp.zeros(1, dtype=wp.bfloat16, device=device)

    wp.launch_tiled(tile_sum_bfloat16_kernel, dim=[1], inputs=[input_wp, output_wp], block_dim=32, device=device)

    # Without ml_dtypes, .numpy() returns the raw uint16 bfloat16 bit patterns; decode to float32.
    np_out = output_wp.numpy().flatten()
    if np_out.dtype == np.uint16:
        result = (np_out.astype(np.uint32) << 16).view(np.float32)
    else:
        result = np_out.astype(np.float32)
    test.assertEqual(float(result[0]), float(values.sum()))


@wp.kernel
def tile_sum_float16_kernel(input: wp.array[wp.float16], output: wp.array[wp.float16]):
    t = wp.tile_load(input, shape=TILE_M)
    wp.tile_store(output, wp.tile_sum(t))


def test_tile_reduce_sum_float16(test, device):
    """Sum a float16 tile and verify the reduction stays exact.

    On CUDA this exercises the float16 warp-shuffle reduction overload, which previously failed to
    compile because the generic shuffle template did not support half. Values and partial sums stay
    below 2048 so the result is exact in float16.
    """
    values = np.arange(1, TILE_M + 1, dtype=np.float32)
    input_wp = wp.array(values, dtype=wp.float16, device=device)
    output_wp = wp.zeros(1, dtype=wp.float16, device=device)

    wp.launch_tiled(tile_sum_float16_kernel, dim=[1], inputs=[input_wp, output_wp], block_dim=32, device=device)

    test.assertEqual(float(output_wp.numpy()[0]), float(values.sum()))


@wp.kernel
def tile_narrow_int_kernel(input: wp.array[wp.int8], store_out: wp.array[wp.int8], sum_out: wp.array[wp.int8]):
    t = wp.tile_load(input, shape=TILE_M)
    wp.tile_store(store_out, t)
    wp.tile_store(sum_out, wp.tile_sum(t))


def test_tile_reduce_narrow_int(test, device):
    """Verify load, store, and reduction on narrow-integer tiles compile and run.

    Plain narrow-integer tiles previously failed to compile on CUDA because the adjoint ``tile_load``
    helper routed gradient accumulation through the forward ``atomic_add``, which has no ``atomicAdd``
    overload for ``int8``.
    """
    values = np.arange(1, TILE_M + 1, dtype=np.int8)
    input_wp = wp.array(values, dtype=wp.int8, device=device)
    store_wp = wp.zeros(TILE_M, dtype=wp.int8, device=device)
    sum_wp = wp.zeros(1, dtype=wp.int8, device=device)

    wp.launch_tiled(tile_narrow_int_kernel, dim=[1], inputs=[input_wp, store_wp, sum_wp], block_dim=32, device=device)

    assert_np_equal(store_wp.numpy(), values)
    test.assertEqual(int(sum_wp.numpy()[0]), int(values.sum()))


def test_tile_atomic_add_unsupported_dtype(test, device):
    """Reject ``tile_atomic_add`` on bool and narrow-integer dtypes with a clear error.

    These scalar types have no CUDA ``atomicAdd`` overload, so the operation must fail early rather
    than deep inside NVRTC.
    """

    @wp.kernel(module="unique")
    def atomic_add_int8_kernel(input: wp.array[wp.int8], output: wp.array[wp.int8]):
        wp.tile_atomic_add(output, wp.tile_load(input, shape=TILE_M))

    @wp.kernel(module="unique")
    def atomic_add_bool_kernel(input: wp.array[wp.bool], output: wp.array[wp.bool]):
        wp.tile_atomic_add(output, wp.tile_load(input, shape=TILE_M))

    for kernel_fn, dtype in ((atomic_add_int8_kernel, wp.int8), (atomic_add_bool_kernel, wp.bool)):
        src = wp.zeros(TILE_M, dtype=dtype, device=device)
        dst = wp.zeros(TILE_M, dtype=dtype, device=device)
        with test.assertRaisesRegex(RuntimeError, "tile_atomic_add.*only supports"):
            wp.launch_tiled(kernel_fn, dim=[1], inputs=[src], outputs=[dst], block_dim=32, device=device)


@wp.kernel
def tile_sum_to_shared_kernel(input: wp.array2d[float], output: wp.array[float]):
    i, _lane = wp.tid()

    a = wp.tile_load(input[i], shape=TILE_DIM)
    s = wp.tile_sum(a)
    v = s[0]
    wp.tile_store(output, s * 0.5, offset=i)


def test_tile_sum_to_shared(test, device):
    batch_count = 1

    rng = np.random.default_rng(42)
    input = rng.random((batch_count, TILE_DIM), dtype=np.float32)

    input_wp = wp.array(input, requires_grad=True, device=device, dtype=float)
    output_wp = wp.zeros(batch_count, requires_grad=True, device=device, dtype=float)

    with wp.Tape() as tape:
        wp.launch_tiled(
            tile_sum_to_shared_kernel,
            dim=[batch_count],
            inputs=[input_wp, output_wp],
            block_dim=TILE_DIM,
            device=device,
        )

    sum_wp = output_wp.numpy()
    for i in range(batch_count):
        sum_np = np.sum(input[i], axis=0) * 0.5
        assert_np_equal(sum_wp[i], sum_np, tol=0.0001)

    output_wp.grad.fill_(1.0)

    tape.backward()

    assert_np_equal(input_wp.grad.numpy(), np.ones_like(input) * 0.5, tol=1.0e-4)


@wp.kernel
def tile_min_kernel(input: wp.array2d[float], output: wp.array[float]):
    # output tile index
    i = wp.tid()

    a = wp.tile_load(input[i], shape=TILE_DIM)
    m = wp.tile_min(a)

    wp.tile_store(output, m, offset=i)


@wp.kernel
def tile_min_kernel_edge_case(x: wp.array2d[float], y: wp.array[float]):
    t = wp.tile_load(x, shape=(3, 3))
    min = wp.tile_min(t)
    wp.tile_store(y, min)


def test_tile_reduce_min(test, device):
    batch_count = 56

    N = TILE_DIM

    rng = np.random.default_rng(42)
    input = rng.random((batch_count, N), dtype=np.float32)

    input_wp = wp.array(input, requires_grad=True, device=device)
    output_wp = wp.zeros(batch_count, requires_grad=True, device=device)

    with wp.Tape():
        wp.launch_tiled(
            tile_min_kernel, dim=[batch_count], inputs=[input_wp, output_wp], block_dim=TILE_DIM, device=device
        )

    min_wp = output_wp.numpy()
    for i in range(batch_count):
        min_np = np.min(input[i])
        test.assertAlmostEqual(min_wp[i], min_np, places=4)

    # test edge case: tile is multiple warps in size but at least one is empty
    x = wp.array(np.array([[2.0, 2.0, 3.0], [4.0, 1.0, 6.0], [7.0, 3.0, 9.0]]), dtype=float, device=device)
    y = wp.zeros(1, dtype=float, device=device)

    wp.launch_tiled(tile_min_kernel_edge_case, dim=1, inputs=[x, y], block_dim=64, device=device)

    assert_np_equal(y.numpy(), np.array([1.0]))


@wp.kernel
def tile_argmin_kernel(input: wp.array2d[float], output: wp.array[int]):
    # output tile index
    i = wp.tid()

    a = wp.tile_load(input[i], shape=TILE_DIM)
    m = wp.tile_argmin(a)

    wp.tile_store(output, m, offset=i)


@wp.kernel
def tile_argmin_kernel_edge_case(x: wp.array2d[float], y: wp.array[int]):
    t = wp.tile_load(x, shape=(3, 3))
    min = wp.tile_argmin(t)
    wp.tile_store(y, min)


def test_tile_reduce_argmin(test, device):
    batch_count = 56

    N = TILE_DIM

    rng = np.random.default_rng(42)
    input = rng.random((batch_count, N), dtype=np.float32)

    input_wp = wp.array(input, requires_grad=True, device=device)
    output_wp = wp.zeros(batch_count, dtype=wp.int32, requires_grad=True, device=device)

    with wp.Tape():
        wp.launch_tiled(
            tile_argmin_kernel, dim=[batch_count], inputs=[input_wp, output_wp], block_dim=TILE_DIM, device=device
        )

    argmin_wp = output_wp.numpy()
    for i in range(batch_count):
        argmin_np = np.argmin(input[i])
        test.assertAlmostEqual(argmin_wp[i], argmin_np, places=4)

    # test edge case: tile is multiple warps in size but at least one is empty
    x = wp.array(np.array([[2.0, 2.0, 3.0], [4.0, 1.0, 6.0], [7.0, 3.0, 9.0]]), dtype=float, device=device)
    y = wp.zeros(1, dtype=int, device=device)

    wp.launch_tiled(tile_argmin_kernel_edge_case, dim=1, inputs=[x, y], block_dim=64, device=device)

    assert_np_equal(y.numpy(), np.array([4]))


@wp.kernel
def tile_max_kernel(input: wp.array2d[float], output: wp.array[float]):
    # output tile index
    i = wp.tid()

    a = wp.tile_load(input[i], shape=TILE_DIM)
    m = wp.tile_max(a)

    wp.tile_store(output, m, offset=i)


def test_tile_reduce_max(test, device):
    batch_count = 56

    N = TILE_DIM

    rng = np.random.default_rng(42)
    input = rng.random((batch_count, N), dtype=np.float32)

    input_wp = wp.array(input, requires_grad=True, device=device)
    output_wp = wp.zeros(batch_count, requires_grad=True, device=device)

    with wp.Tape():
        wp.launch_tiled(
            tile_max_kernel, dim=[batch_count], inputs=[input_wp, output_wp], block_dim=TILE_DIM, device=device
        )

    max_wp = output_wp.numpy()
    for i in range(batch_count):
        max_np = np.max(input[i])
        test.assertAlmostEqual(max_wp[i], max_np, places=4)


@wp.kernel
def tile_argmax_kernel(input: wp.array2d[float], output: wp.array[int]):
    # output tile index
    i = wp.tid()

    a = wp.tile_load(input[i], shape=TILE_DIM)
    m = wp.tile_argmax(a)

    wp.tile_store(output, m, offset=i)


def test_tile_reduce_argmax(test, device):
    batch_count = 56

    N = TILE_DIM

    rng = np.random.default_rng(42)
    input = rng.random((batch_count, N), dtype=np.float32)

    input_wp = wp.array(input, requires_grad=True, device=device)
    output_wp = wp.zeros(batch_count, dtype=wp.int32, requires_grad=True, device=device)

    with wp.Tape():
        wp.launch_tiled(
            tile_argmax_kernel, dim=[batch_count], inputs=[input_wp, output_wp], block_dim=TILE_DIM, device=device
        )

    argmax_wp = output_wp.numpy()
    for i in range(batch_count):
        argmax_np = np.argmax(input[i])
        test.assertAlmostEqual(argmax_wp[i], argmax_np, places=4)


def create_tile_reduce_custom_kernel(tile_dim: int):
    @wp.kernel(module="unique")
    def tile_reduce_custom_kernel(input: wp.array2d[float], output: wp.array[float]):
        # output tile index
        i = wp.tid()

        a = wp.tile_load(input[i], shape=tile_dim)
        m = wp.tile_reduce(wp.mul, a)

        wp.tile_store(output, m, offset=i)

    return tile_reduce_custom_kernel


def test_tile_reduce_product(test, device, block_dim=TILE_DIM):
    """Reduce tiles with multiplication across the requested block dimension."""
    batch_count = 56

    N = block_dim

    rng = np.random.default_rng(42)
    input = rng.random((batch_count, N), dtype=np.float32)

    input_wp = wp.array(input, requires_grad=True, device=device)
    output_wp = wp.zeros(batch_count, requires_grad=True, device=device)

    with wp.Tape():
        wp.launch_tiled(
            create_tile_reduce_custom_kernel(N),
            dim=[batch_count],
            inputs=[input_wp, output_wp],
            block_dim=block_dim,
            device=device,
        )

    prod_wp = output_wp.numpy()
    for i in range(batch_count):
        prod_np = np.prod(input[i])
        test.assertAlmostEqual(prod_wp[i], prod_np, places=4)


def create_tile_scan_inclusive_kernel(tile_dim: int):
    @wp.kernel(module="unique")
    def tile_scan_inclusive_kernel(input: wp.array2d[float], output: wp.array2d[float]):
        i = wp.tid()
        t = wp.tile_load(input[i], shape=tile_dim)
        t = wp.tile_scan_inclusive(t)
        wp.tile_store(output[i], t)

    return tile_scan_inclusive_kernel


def test_tile_scan_inclusive(test, device):
    batch_count = 56
    N = 1234

    rng = np.random.default_rng(42)
    input = rng.random((batch_count, N), dtype=np.float32)

    input_wp = wp.array2d(input, requires_grad=True, device=device)
    output_wp = wp.zeros_like(input_wp, requires_grad=True, device=device)

    with wp.Tape():
        wp.launch_tiled(
            create_tile_scan_inclusive_kernel(N),
            dim=[batch_count],
            inputs=[input_wp, output_wp],
            block_dim=TILE_DIM,
            device=device,
        )

    scan_wp = output_wp.numpy()
    for i in range(batch_count):
        scan_np = np.cumsum(input[i])
        np.testing.assert_allclose(scan_wp[i], scan_np, rtol=1e-5, atol=1e-6)


def create_tile_scan_exclusive_kernel(tile_dim: int):
    @wp.kernel(module="unique")
    def tile_scan_exclusive_kernel(input: wp.array2d[float], output: wp.array2d[float]):
        i = wp.tid()
        t = wp.tile_load(input[i], shape=tile_dim)
        t = wp.tile_scan_exclusive(t)
        wp.tile_store(output[i], t)

    return tile_scan_exclusive_kernel


def test_tile_scan_exclusive(test, device):
    batch_count = 56
    N = 1234

    rng = np.random.default_rng(42)
    input = rng.random((batch_count, N), dtype=np.float32)

    input_wp = wp.array2d(input, requires_grad=True, device=device)
    output_wp = wp.zeros_like(input_wp, requires_grad=True, device=device)

    with wp.Tape():
        wp.launch_tiled(
            create_tile_scan_exclusive_kernel(N),
            dim=[batch_count],
            inputs=[input_wp, output_wp],
            block_dim=TILE_DIM,
            device=device,
        )

    scan_wp = output_wp.numpy()
    for i in range(batch_count):
        scan_np = np.zeros(N, dtype=np.float32)
        scan_np[1:] = np.cumsum(input[i][:-1])
        np.testing.assert_allclose(scan_wp[i], scan_np, rtol=1e-5, atol=1e-6)


def create_tile_scan_max_inclusive_kernel(tile_dim: int):
    @wp.kernel(module="unique")
    def tile_scan_max_inclusive_kernel(input: wp.array2d[float], output: wp.array2d[float]):
        i = wp.tid()
        t = wp.tile_load(input[i], shape=tile_dim)
        t = wp.tile_scan_max_inclusive(t)
        wp.tile_store(output[i], t)

    return tile_scan_max_inclusive_kernel


def test_tile_scan_max_inclusive(test, device):
    batch_count = 56
    N = 1234

    rng = np.random.default_rng(42)
    # Generate floats in range [-100, 100] to include negative values
    input = rng.uniform(-100, 100, (batch_count, N)).astype(np.float32)

    input_wp = wp.array2d(input, requires_grad=True, device=device)
    output_wp = wp.zeros_like(input_wp, requires_grad=True, device=device)

    with wp.Tape():
        wp.launch_tiled(
            create_tile_scan_max_inclusive_kernel(N),
            dim=[batch_count],
            inputs=[input_wp, output_wp],
            block_dim=TILE_DIM,
            device=device,
        )

    scan_wp = output_wp.numpy()
    for i in range(batch_count):
        scan_np = np.maximum.accumulate(input[i])
        np.testing.assert_allclose(scan_wp[i], scan_np, rtol=1e-5, atol=1e-6)


def create_tile_scan_min_inclusive_kernel(tile_dim: int):
    @wp.kernel(module="unique")
    def tile_scan_min_inclusive_kernel(input: wp.array2d[float], output: wp.array2d[float]):
        i = wp.tid()
        t = wp.tile_load(input[i], shape=tile_dim)
        t = wp.tile_scan_min_inclusive(t)
        wp.tile_store(output[i], t)

    return tile_scan_min_inclusive_kernel


def test_tile_scan_min_inclusive(test, device):
    batch_count = 56
    N = 1234

    rng = np.random.default_rng(42)
    # Generate floats in range [-100, 100] to include negative values
    input = rng.uniform(-100, 100, (batch_count, N)).astype(np.float32)

    input_wp = wp.array2d(input, requires_grad=True, device=device)
    output_wp = wp.zeros_like(input_wp, requires_grad=True, device=device)

    with wp.Tape():
        wp.launch_tiled(
            create_tile_scan_min_inclusive_kernel(N),
            dim=[batch_count],
            inputs=[input_wp, output_wp],
            block_dim=TILE_DIM,
            device=device,
        )

    scan_wp = output_wp.numpy()
    for i in range(batch_count):
        scan_np = np.minimum.accumulate(input[i])
        np.testing.assert_allclose(scan_wp[i], scan_np, rtol=1e-5, atol=1e-6)


def create_tile_scan_min_max_inclusive_kernel(dtype, tile_dim: int):
    @wp.kernel(module="unique")
    def tile_scan_min_max_inclusive_kernel(
        input: wp.array2d[dtype],
        max_output: wp.array2d[dtype],
        min_output: wp.array2d[dtype],
    ):
        i = wp.tid()
        t = wp.tile_load(input[i], shape=tile_dim)
        wp.tile_store(max_output[i], wp.tile_scan_max_inclusive(t))
        wp.tile_store(min_output[i], wp.tile_scan_min_inclusive(t))

    return tile_scan_min_max_inclusive_kernel


def run_tile_scan_min_max_inclusive(device, dtype, input_np, block_dim=TILE_DIM):
    input_wp = wp.array2d(input_np, dtype=dtype, device=device)
    max_output = wp.empty_like(input_wp)
    min_output = wp.empty_like(input_wp)

    wp.launch_tiled(
        create_tile_scan_min_max_inclusive_kernel(dtype, input_np.shape[1]),
        dim=[input_np.shape[0]],
        inputs=[input_wp],
        outputs=[max_output, min_output],
        block_dim=block_dim,
        device=device,
    )

    return max_output.numpy(), min_output.numpy()


def test_tile_scan_min_max_inclusive_float_extremes(test, device):
    # Each prefix must match a C fmax/fmin fold over the input elements alone, so
    # values at or beyond any finite starting sentinel are returned unchanged.
    # The odd length leaves a partially filled final pass over the tile.
    N = 67
    f32 = np.finfo(np.float32)

    input_np = np.stack(
        [
            np.full(N, f32.min, dtype=np.float32),
            np.full(N, f32.max, dtype=np.float32),
            np.full(N, -np.inf, dtype=np.float32),
            np.full(N, np.inf, dtype=np.float32),
        ]
    )

    max_wp, min_wp = run_tile_scan_min_max_inclusive(device, wp.float32, input_np)

    np.testing.assert_array_equal(max_wp, np.fmax.accumulate(input_np, axis=1))
    np.testing.assert_array_equal(min_wp, np.fmin.accumulate(input_np, axis=1))


def test_tile_scan_min_max_inclusive_nan(test, device, block_dim=TILE_DIM):
    # NaN elements are missing: element i must equal the fmax/fmin of the non-NaN
    # elements among 0..i, and be NaN only when all of them are NaN.
    # The CUDA scan merges partial results every 32 elements (one warp) and every
    # block_dim elements (one pass over the tile). NaN runs therefore end just
    # before, on, and just after each such boundary for block_dim 32, 64, and 256,
    # which would expose a merge step that lets a NaN partial result override a
    # number, or that drops a number when the other side is NaN.
    N = 300
    boundaries = (1, 31, 32, 33, 63, 64, 65, 255, 256, 257, N - 1)

    rng = np.random.default_rng(42)

    def with_nan_run(start, stop):
        row = rng.uniform(-100.0, 100.0, N).astype(np.float32)
        row[start:stop] = np.nan
        return row

    rows = [np.full(N, np.nan, dtype=np.float32)]
    for k in boundaries:
        rows.append(with_nan_run(0, k))  # the first number is element k
        rows.append(with_nan_run(k, N))  # numbers 0..k-1 carry through a NaN tail
        rows.append(with_nan_run(1, k))  # element 0 carries across NaNs to element k

    sparse = rng.uniform(-100.0, 100.0, N).astype(np.float32)
    sparse[rng.random(N) < 0.2] = np.nan
    rows.append(sparse)

    # Infinities are values, not missing elements, even when surrounded by NaNs.
    rows.append(rng.choice(np.array([np.nan, -np.inf, np.inf, -1.0, 1.0], dtype=np.float32), N))

    input_np = np.stack(rows)

    max_wp, min_wp = run_tile_scan_min_max_inclusive(device, wp.float32, input_np, block_dim)

    np.testing.assert_array_equal(max_wp, np.fmax.accumulate(input_np, axis=1))
    np.testing.assert_array_equal(min_wp, np.fmin.accumulate(input_np, axis=1))


def test_tile_scan_min_max_inclusive_integer_extremes(test, device):
    N = 67
    rng = np.random.default_rng(42)

    for dtype, np_dtype in ((wp.int32, np.int32), (wp.uint32, np.uint32)):
        info = np.iinfo(np_dtype)
        input_np = np.stack(
            [
                np.full(N, info.min, dtype=np_dtype),
                np.full(N, info.max, dtype=np_dtype),
                rng.integers(info.min, info.max, N, dtype=np_dtype, endpoint=True),
            ]
        )

        max_wp, min_wp = run_tile_scan_min_max_inclusive(device, dtype, input_np)

        np.testing.assert_array_equal(max_wp, np.maximum.accumulate(input_np, axis=1), err_msg=f"dtype={np_dtype}")
        np.testing.assert_array_equal(min_wp, np.minimum.accumulate(input_np, axis=1), err_msg=f"dtype={np_dtype}")


@wp.kernel
def tile_scan_partial_block_kernel(
    add_input: wp.array2d[float],
    min_input: wp.array2d[float],
    inclusive_output: wp.array2d[float],
    exclusive_output: wp.array2d[float],
    max_output: wp.array2d[float],
    min_output: wp.array2d[float],
):
    block = wp.tid() // PARTIAL_BLOCK_DIM

    add_tile = wp.tile_load(add_input[block], shape=PARTIAL_SCAN_DIM)
    wp.tile_store(inclusive_output[block], wp.tile_scan_inclusive(add_tile))
    wp.tile_store(exclusive_output[block], wp.tile_scan_exclusive(add_tile))
    wp.tile_store(max_output[block], wp.tile_scan_max_inclusive(add_tile))

    min_tile = wp.tile_load(min_input[block], shape=PARTIAL_SCAN_DIM)
    wp.tile_store(min_output[block], wp.tile_scan_min_inclusive(min_tile))


def test_tile_scan_partial_block(test, device):
    # The full first block poisons the scratch slots that the inactive fibers
    # in the second block will not overwrite. Correct scans must skip them.
    add_input_np = np.empty((2, PARTIAL_SCAN_DIM), dtype=np.float32)
    add_input_np[0].fill(100.0)
    add_input_np[1].fill(1.0)
    min_input_np = np.empty_like(add_input_np)
    min_input_np[0].fill(100.0)
    min_input_np[1].fill(200.0)

    add_input = wp.array(add_input_np, device=device)
    min_input = wp.array(min_input_np, device=device)
    inclusive_output = wp.zeros_like(add_input)
    exclusive_output = wp.zeros_like(add_input)
    max_output = wp.zeros_like(add_input)
    min_output = wp.zeros_like(add_input)

    wp.launch(
        tile_scan_partial_block_kernel,
        dim=PARTIAL_BLOCK_DIM + PARTIAL_ACTIVE_DIM,
        inputs=[add_input, min_input],
        outputs=[inclusive_output, exclusive_output, max_output, min_output],
        block_dim=PARTIAL_BLOCK_DIM,
        device=device,
    )

    active = (np.arange(PARTIAL_SCAN_DIM) % PARTIAL_BLOCK_DIM) < PARTIAL_ACTIVE_DIM
    expected_inclusive = np.cumsum(add_input_np[1][active])
    expected_exclusive = np.empty_like(expected_inclusive)
    expected_exclusive[0] = 0.0
    expected_exclusive[1:] = expected_inclusive[:-1]

    np.testing.assert_allclose(inclusive_output.numpy()[1][active], expected_inclusive, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(exclusive_output.numpy()[1][active], expected_exclusive, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(max_output.numpy()[1][active], 1.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(min_output.numpy()[1][active], 200.0, rtol=0.0, atol=0.0)


@wp.struct
class KeyValue:
    key: wp.int32
    value: wp.float32


@wp.func
def kv_max(a: KeyValue, b: KeyValue) -> KeyValue:
    return wp.where(a.value < b.value, b, a)


@wp.kernel
def initialize_key_value(values: wp.array2d[wp.float32], keyvalues: wp.array2d[KeyValue]):
    batch, idx = wp.tid()
    keyvalues[batch, idx] = KeyValue(idx, values[batch, idx])


def create_tile_reduce_custom_struct_kernel(tile_dim: int):
    @wp.kernel(enable_backward=False, module="unique")
    def tile_reduce_custom_struct_kernel(values: wp.array2d[KeyValue], res: wp.array[KeyValue]):
        # output tile index
        i = wp.tid()

        t = wp.tile_load(values, shape=(1, tile_dim), offset=(i, 0))

        max_el = wp.tile_reduce(kv_max, t)
        wp.tile_store(res, max_el, offset=i)

    return tile_reduce_custom_struct_kernel


def test_tile_reduce_custom_struct_argmax(test, device, block_dim=TILE_DIM):
    """Select the largest keyed struct with a custom tile reduction."""
    batch_count = 56

    N = block_dim

    rng = np.random.default_rng(42)
    input = rng.random((batch_count, N), dtype=np.float32)

    input_wp = wp.array(input, dtype=wp.float32, device=device)
    keyvalues_wp = wp.empty(input_wp.shape, dtype=KeyValue, device=device)

    # Any block_dim works here. TILE_DIM reuses a build of this module that other tests need anyway.
    wp.launch(
        initialize_key_value,
        dim=[batch_count, N],
        inputs=[input_wp],
        outputs=[keyvalues_wp],
        block_dim=TILE_DIM,
        device=device,
    )

    output_wp = wp.empty(batch_count, dtype=KeyValue, device=device)

    wp.launch_tiled(
        create_tile_reduce_custom_struct_kernel(N),
        dim=[batch_count],
        inputs=[keyvalues_wp],
        outputs=[output_wp],
        block_dim=block_dim,
        device=device,
    )

    prod_wp = np.array([k for k, v in output_wp.numpy()])
    expected = np.argmax(input, axis=1)

    assert_np_equal(prod_wp, expected)


@wp.kernel
def tile_grouped_sum_kernel(input: wp.array3d[float], output: wp.array[float]):
    # output tile index
    i = wp.tid()

    a = wp.tile_load(input[i], shape=(TILE_M, TILE_N))
    s = wp.tile_sum(a) * 0.5

    wp.tile_store(output, s, offset=i)


def test_tile_reduce_grouped_sum(test, device):
    batch_count = 56

    M = TILE_M
    N = TILE_N

    rng = np.random.default_rng(42)
    input = rng.random((batch_count, M, N), dtype=np.float32)

    input_wp = wp.array(input, requires_grad=True, device=device)
    output_wp = wp.zeros(batch_count, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(
            tile_grouped_sum_kernel, dim=[batch_count], inputs=[input_wp, output_wp], block_dim=TILE_DIM, device=device
        )

    sum_wp = output_wp.numpy()
    for i in range(batch_count):
        sum_np = np.sum(input[i]) * 0.5
        test.assertAlmostEqual(sum_wp[i], sum_np, places=4)

    output_wp.grad.fill_(1.0)

    tape.backward()

    assert_np_equal(input_wp.grad.numpy(), np.ones_like(input) * 0.5, tol=1.0e-4)


@wp.kernel
def tile_reduce_simt_kernel(output: wp.array[int]):
    # thread index
    i = wp.tid()

    t = wp.tile(i)  # convert to block wide tile
    s = wp.tile_sum(t)  # sum over block

    # update global sum
    wp.tile_atomic_add(output, s)


def test_tile_reduce_simt(test, device):
    # use an unaligned grid dimension
    N = TILE_DIM * 4 + 5

    output = wp.zeros(shape=1, dtype=int, requires_grad=True, device=device)

    with wp.Tape():
        wp.launch(tile_reduce_simt_kernel, dim=N, inputs=[output], block_dim=TILE_DIM, device=device)

    test.assertEqual(output.numpy()[0], np.sum(np.arange(N)))


# Tier 1: axis size <= 32
@wp.kernel
def tile_reduce_axis_tier1_sum_axis0_kernel(x: wp.array2d[float], y: wp.array[float]):
    a = wp.tile_load(x, shape=(32, 64), storage="shared")
    b = wp.tile_sum(a, axis=0)
    wp.tile_store(y, b)


@wp.kernel
def tile_reduce_axis_tier1_prod_axis1_kernel(x: wp.array2d[float], y: wp.array[float]):
    a = wp.tile_load(x, shape=(32, 8), storage="shared")
    b = wp.tile_reduce(wp.mul, a, axis=1)
    wp.tile_store(y, b)


@wp.kernel
def tile_reduce_axis_tier1_sum_axis2_kernel(x: wp.array3d[float], y: wp.array2d[float]):
    a = wp.tile_load(x, shape=(8, 8, 16), storage="shared")
    b = wp.tile_sum(a, axis=2)
    wp.tile_store(y, b)


@wp.kernel(module="tile_sum_axis_1d_gradient")
def tile_sum_axis_1d_gradient_kernel(x: wp.array[float], y: wp.array[float]):
    a = wp.tile_load(x, shape=8, storage="shared")
    wp.tile_store(y, wp.tile_sum(a, axis=0))


# These kernels only launch at block_dim=32, so they have their own module instead of being built for every block_dim
# that this file uses.
@wp.kernel(module="test_tile_reduce_axis_gradients")
def tile_sum_axis0_gradient_kernel(x: wp.array2d[float], y: wp.array[float]):
    a = wp.tile_load(x, shape=(2, 3), storage="shared")
    wp.tile_store(y, wp.tile_sum(a, axis=0))


@wp.kernel(module="test_tile_reduce_axis_gradients")
def tile_sum_axis1_gradient_kernel(x: wp.array2d[float], y: wp.array[float]):
    a = wp.tile_load(x, shape=(3, 2), storage="shared")
    wp.tile_store(y, wp.tile_sum(a, axis=1))


@wp.kernel(module="test_tile_reduce_axis_gradients")
def tile_sum_axis_3d_axis0_gradient_kernel(x: wp.array3d[float], y: wp.array2d[float]):
    a = wp.tile_load(x, shape=(2, 3, 4), storage="shared")
    wp.tile_store(y, wp.tile_sum(a, axis=0))


@wp.kernel(module="test_tile_reduce_axis_gradients")
def tile_sum_axis_3d_axis1_gradient_kernel(x: wp.array3d[float], y: wp.array2d[float]):
    a = wp.tile_load(x, shape=(2, 3, 4), storage="shared")
    wp.tile_store(y, wp.tile_sum(a, axis=1))


@wp.kernel(module="test_tile_reduce_axis_gradients")
def tile_sum_axis_3d_axis2_gradient_kernel(x: wp.array3d[float], y: wp.array2d[float]):
    a = wp.tile_load(x, shape=(2, 3, 4), storage="shared")
    wp.tile_store(y, wp.tile_sum(a, axis=2))


@wp.kernel(module="test_tile_reduce_axis_gradients")
def tile_sum_axis_4d_axis0_gradient_kernel(x: wp.array4d[float], y: wp.array3d[float]):
    a = wp.tile_load(x, shape=(2, 3, 4, 5), storage="shared")
    wp.tile_store(y, wp.tile_sum(a, axis=0))


@wp.kernel(module="test_tile_reduce_axis_gradients")
def tile_sum_axis_4d_axis1_gradient_kernel(x: wp.array4d[float], y: wp.array3d[float]):
    a = wp.tile_load(x, shape=(2, 3, 4, 5), storage="shared")
    wp.tile_store(y, wp.tile_sum(a, axis=1))


@wp.kernel(module="test_tile_reduce_axis_gradients")
def tile_sum_axis_4d_axis2_gradient_kernel(x: wp.array4d[float], y: wp.array3d[float]):
    a = wp.tile_load(x, shape=(2, 3, 4, 5), storage="shared")
    wp.tile_store(y, wp.tile_sum(a, axis=2))


@wp.kernel(module="test_tile_reduce_axis_gradients")
def tile_sum_axis_4d_axis3_gradient_kernel(x: wp.array4d[float], y: wp.array3d[float]):
    a = wp.tile_load(x, shape=(2, 3, 4, 5), storage="shared")
    wp.tile_store(y, wp.tile_sum(a, axis=3))


@wp.kernel(module="test_tile_reduce_axis_gradients")
def tile_sum_axis_broadcast_gradient_kernel(x: wp.array2d[float], y: wp.array[float]):
    a = wp.tile_load(x, shape=(3, 1), storage="shared")
    broadcasted = wp.tile_broadcast(a, shape=(3, 4))
    wp.tile_store(y, wp.tile_sum(broadcasted, axis=0))


# The adjoint of a large shared tile compiles faster with fewer elements per thread, so this kernel launches at
# block_dim=256 from its own module.
@wp.kernel(module="unique")
def tile_sum_axis0_large_gradient_kernel(x: wp.array2d[float], y: wp.array[float]):
    a = wp.tile_load(x, shape=(2, 4608), storage="shared")
    wp.tile_store(y, wp.tile_sum(a, axis=0))


@wp.kernel(module="unique")
def tile_sum_axis0_large_cpu_gradient_kernel(x: wp.array2d[float], y: wp.array[float]):
    a = wp.tile_load(x, shape=(2, 14000), storage="shared")
    wp.tile_store(y, wp.tile_sum(a, axis=0))


def test_tile_sum_axis_gradients(test, device):
    """Verify tile sum gradients for every axis in ranks one through four."""
    cases = (
        (tile_sum_axis_1d_gradient_kernel, (8,), 0),
        (tile_sum_axis0_gradient_kernel, (2, 3), 0),
        (tile_sum_axis1_gradient_kernel, (3, 2), 1),
        (tile_sum_axis_3d_axis0_gradient_kernel, (2, 3, 4), 0),
        (tile_sum_axis_3d_axis1_gradient_kernel, (2, 3, 4), 1),
        (tile_sum_axis_3d_axis2_gradient_kernel, (2, 3, 4), 2),
        (tile_sum_axis_4d_axis0_gradient_kernel, (2, 3, 4, 5), 0),
        (tile_sum_axis_4d_axis1_gradient_kernel, (2, 3, 4, 5), 1),
        (tile_sum_axis_4d_axis2_gradient_kernel, (2, 3, 4, 5), 2),
        (tile_sum_axis_4d_axis3_gradient_kernel, (2, 3, 4, 5), 3),
    )

    for kernel, shape, axis in cases:
        with test.subTest(kernel=kernel.key, shape=shape, axis=axis):
            input_values = np.arange(1, np.prod(shape) + 1, dtype=np.float32).reshape(shape)
            expected_output = np.atleast_1d(np.sum(input_values, axis=axis, dtype=np.float32))
            output_gradient = np.arange(1, expected_output.size + 1, dtype=np.float32).reshape(expected_output.shape)
            output_gradient += 0.25
            if len(shape) == 1:
                expected_gradient = np.full(shape, output_gradient[0], dtype=np.float32)
            else:
                expected_gradient = np.broadcast_to(np.expand_dims(output_gradient, axis), shape)

            x = wp.array(input_values, dtype=float, requires_grad=True, device=device)
            y = wp.zeros(expected_output.shape, dtype=float, requires_grad=True, device=device)

            with wp.Tape() as tape:
                wp.launch_tiled(kernel, dim=[1], inputs=[x], outputs=[y], block_dim=32, device=device)

            y.grad = wp.array(output_gradient, dtype=float, device=device)
            tape.backward()

            np.testing.assert_array_equal(y.numpy(), expected_output)
            np.testing.assert_array_equal(x.grad.numpy(), expected_gradient)


def test_tile_sum_axis_broadcast_gradient(test, device):
    """Verify gradients of tile sums over broadcast views."""
    x = wp.array([[1.0], [2.0], [3.0]], dtype=float, requires_grad=True, device=device)
    y = wp.zeros(4, dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(
            tile_sum_axis_broadcast_gradient_kernel, dim=[1], inputs=[x], outputs=[y], block_dim=32, device=device
        )

    y.grad = wp.array([1.25, 2.25, 3.25, 4.25], dtype=float, device=device)
    tape.backward()

    np.testing.assert_array_equal(y.numpy(), [6.0] * 4)
    np.testing.assert_array_equal(x.grad.numpy(), [[11.0], [11.0], [11.0]])


def test_tile_sum_axis_large_gradient(test, device):
    """Verify a large CUDA tile sum propagates distinct output gradients."""
    if device.max_shared_memory_per_block < 96 * 1024:
        test.skipTest("Requires at least 96 KiB of shared memory per block")

    x = wp.ones((2, 4608), dtype=float, requires_grad=True, device=device)
    y = wp.zeros(4608, dtype=float, requires_grad=True, device=device)
    output_gradient = np.arange(4608, dtype=np.float32) / 16.0

    with wp.Tape() as tape:
        wp.launch_tiled(
            tile_sum_axis0_large_gradient_kernel, dim=[1], inputs=[x], outputs=[y], block_dim=256, device=device
        )

    y.grad = wp.array(output_gradient, dtype=float, device=device)
    tape.backward()

    np.testing.assert_array_equal(y.numpy(), np.full(4608, 2.0, dtype=np.float32))
    np.testing.assert_array_equal(x.grad.numpy(), np.stack((output_gradient, output_gradient)))


# Tier 2: 32 < axis size <= 256
@wp.kernel
def tile_reduce_axis_tier2_sum_axis0_kernel(x: wp.array2d[float], y: wp.array[float]):
    a = wp.tile_load(x, shape=(200, 32), storage="shared")
    b = wp.tile_sum(a, axis=0)
    wp.tile_store(y, b)


@wp.kernel
def tile_reduce_axis_tier2_prod_axis1_kernel(x: wp.array2d[float], y: wp.array[float]):
    a = wp.tile_load(x, shape=(16, 64), storage="shared")
    b = wp.tile_reduce(wp.mul, a, axis=1)
    wp.tile_store(y, b)


@wp.kernel
def tile_reduce_axis_tier2_sum_axis2_kernel(x: wp.array3d[float], y: wp.array2d[float]):
    a = wp.tile_load(x, shape=(8, 8, 128), storage="shared")
    b = wp.tile_sum(a, axis=2)
    wp.tile_store(y, b)


# Tier 2 with a block whose warps are not all full. Small enough to stay well inside
# shared memory on every architecture, so we can check axis coverage and gradients.
@wp.kernel(module="unique")
def tile_reduce_axis_tier2_partial_warp_kernel(x: wp.array2d[float], y: wp.array[float]):
    a = wp.tile_load(x, shape=(100, 8), storage="shared")
    b = wp.tile_sum(a, axis=0)
    wp.tile_store(y, b)


# Tier 3: axis size > 256
@wp.kernel
def tile_reduce_axis_tier3_sum_axis0_kernel(x: wp.array2d[float], y: wp.array[float]):
    a = wp.tile_load(x, shape=(400, 16), storage="shared")
    b = wp.tile_sum(a, axis=0)
    wp.tile_store(y, b)


@wp.kernel
def tile_reduce_axis_tier3_prod_axis1_kernel(x: wp.array2d[float], y: wp.array[float]):
    a = wp.tile_load(x, shape=(8, 300), storage="shared")
    b = wp.tile_reduce(wp.mul, a, axis=1)
    wp.tile_store(y, b)


@wp.kernel
def tile_reduce_axis_tier3_sum_axis2_kernel(x: wp.array3d[float], y: wp.array2d[float]):
    a = wp.tile_load(x, shape=(4, 4, 384), storage="shared")
    b = wp.tile_sum(a, axis=2)
    wp.tile_store(y, b)


def test_tile_reduce_axis_lengths_up_to_32(test, device, block_dim=TILE_DIM):
    """Reduce axes no longer than 32 elements across dimensions and gradients."""
    # 2D sum: axis=0, size 32 (forward and backward)
    x = wp.ones((32, 64), dtype=float, requires_grad=True, device=device)
    y = wp.zeros(64, dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(
            tile_reduce_axis_tier1_sum_axis0_kernel,
            dim=[1],
            inputs=[x],
            outputs=[y],
            block_dim=block_dim,
            device=device,
        )

    y.grad = wp.ones_like(y)
    tape.backward()

    assert_np_equal(y.numpy(), np.ones(64, dtype=float) * 32.0)
    assert_np_equal(x.grad.numpy(), np.ones((32, 64), dtype=float))

    # 2D product: axis=1, size 8
    rng = np.random.default_rng(42)
    x_np = rng.random((32, 8), dtype=np.float32) * 0.1 + 1.0
    x = wp.array(x_np, dtype=float, device=device)
    y = wp.zeros(32, dtype=float, device=device)

    wp.launch_tiled(
        tile_reduce_axis_tier1_prod_axis1_kernel, dim=[1], inputs=[x], outputs=[y], block_dim=block_dim, device=device
    )

    assert_np_equal(y.numpy(), np.prod(x_np, axis=1), tol=1e-3)

    # 3D sum: axis=2, size 16 (forward and backward)
    x = wp.ones((8, 8, 16), dtype=float, requires_grad=True, device=device)
    y = wp.zeros((8, 8), dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(
            tile_reduce_axis_tier1_sum_axis2_kernel,
            dim=[1],
            inputs=[x],
            outputs=[y],
            block_dim=block_dim,
            device=device,
        )

    y.grad = wp.ones_like(y)
    tape.backward()

    assert_np_equal(y.numpy(), np.ones((8, 8), dtype=float) * 16.0)
    assert_np_equal(x.grad.numpy(), np.ones((8, 8, 16), dtype=float))


def test_tile_reduce_axis_lengths_33_to_256(test, device, block_dim=TILE_DIM):
    """Reduce axes from 33 through 256 elements across dimensions and gradients."""
    # 2D sum: axis=0, size 200 (forward and backward)
    x = wp.ones((200, 32), dtype=float, requires_grad=True, device=device)
    y = wp.zeros(32, dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(
            tile_reduce_axis_tier2_sum_axis0_kernel,
            dim=[1],
            inputs=[x],
            outputs=[y],
            block_dim=block_dim,
            device=device,
        )

    y.grad = wp.ones_like(y)
    tape.backward()

    assert_np_equal(y.numpy(), np.ones(32, dtype=float) * 200.0)
    assert_np_equal(x.grad.numpy(), np.ones((200, 32), dtype=float))

    # 2D product: axis=1, size 64
    rng = np.random.default_rng(42)
    x_np = rng.random((16, 64), dtype=np.float32) * 0.05 + 1.0
    x = wp.array(x_np, dtype=float, device=device)
    y = wp.zeros(16, dtype=float, device=device)

    wp.launch_tiled(
        tile_reduce_axis_tier2_prod_axis1_kernel, dim=[1], inputs=[x], outputs=[y], block_dim=block_dim, device=device
    )

    assert_np_equal(y.numpy(), np.prod(x_np, axis=1), tol=1e-2)


def test_tile_reduce_axis_tier2_3d(test, device):
    """Reduce the innermost axis of a 3D tile of 128 elements, forward and backward.

    Split out of test_tile_reduce_axis_lengths_33_to_256 because the (8, 8, 128) float
    tile is 32 KiB and the backward pass needs it twice, so the adjoint launch cannot be
    configured on a device limited to 64 KiB of shared memory.
    """
    if device.is_cuda and device.max_shared_memory_per_block < 96 * 1024:
        test.skipTest("Requires at least 96 KiB of shared memory per block")

    for block_dim in (32, TILE_DIM):
        with test.subTest(block_dim=block_dim):
            # 3D sum: axis=2, size 128 (forward and backward)
            x = wp.ones((8, 8, 128), dtype=float, requires_grad=True, device=device)
            y = wp.zeros((8, 8), dtype=float, requires_grad=True, device=device)

            with wp.Tape() as tape:
                wp.launch_tiled(
                    tile_reduce_axis_tier2_sum_axis2_kernel,
                    dim=[1],
                    inputs=[x],
                    outputs=[y],
                    block_dim=block_dim,
                    device=device,
                )

            y.grad = wp.ones_like(y)
            tape.backward()

            assert_np_equal(y.numpy(), np.ones((8, 8), dtype=float) * 128.0)
            assert_np_equal(x.grad.numpy(), np.ones((8, 8, 128), dtype=float))


def test_tile_reduce_axis_partial_warp_block(test, device):
    """Check tier 2 axis sums and gradients from blocks whose warps are not all full.

    The lanes a warp runs are not always the architectural warp size. A block narrower
    than a warp leaves the upper lanes inactive, and a block_dim that is not a multiple
    of the warp size gives the last warp a partial one. Either way the axis has to be
    walked in chunks of the lanes the warp has, or the elements owned by the absent lanes
    go unread and the reduction returns a partial result. The multiples of the warp size
    are controls.
    """
    output_gradient = np.arange(1, 9, dtype=np.float32)
    expected_gradient = np.broadcast_to(output_gradient, (100, 8))

    for block_dim in (4, 8, 16, 32, 33, 48, 64, 65, 96):
        with test.subTest(block_dim=block_dim):
            x = wp.ones((100, 8), dtype=float, requires_grad=True, device=device)
            y = wp.zeros(8, dtype=float, requires_grad=True, device=device)

            with wp.Tape() as tape:
                wp.launch_tiled(
                    tile_reduce_axis_tier2_partial_warp_kernel,
                    dim=[1],
                    inputs=[x],
                    outputs=[y],
                    block_dim=block_dim,
                    device=device,
                )

            np.testing.assert_allclose(
                y.numpy(),
                np.ones(8, dtype=float) * 100.0,
                err_msg=f"axis of 100 elements was not fully reduced at block_dim={block_dim}",
            )

            tape.backward(grads={y: wp.array(output_gradient, dtype=float, device=device)})
            np.testing.assert_array_equal(x.grad.numpy(), expected_gradient)


def test_tile_reduce_axis_lengths_over_256(test, device, block_dim=TILE_DIM):
    """Reduce axes longer than 256 elements across dimensions and gradients."""
    # 2D sum: axis=0, size 400 (forward and backward)
    x = wp.ones((400, 16), dtype=float, requires_grad=True, device=device)
    y = wp.zeros(16, dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(
            tile_reduce_axis_tier3_sum_axis0_kernel,
            dim=[1],
            inputs=[x],
            outputs=[y],
            block_dim=block_dim,
            device=device,
        )

    y.grad = wp.ones_like(y)
    tape.backward()

    assert_np_equal(y.numpy(), np.ones(16, dtype=float) * 400.0, tol=2e-4)
    assert_np_equal(x.grad.numpy(), np.ones((400, 16), dtype=float))

    # 2D product: axis=1, size 300
    rng = np.random.default_rng(42)
    x_np = rng.random((8, 300), dtype=np.float32) * 0.01 + 1.0
    x = wp.array(x_np, dtype=float, device=device)
    y = wp.zeros(8, dtype=float, device=device)

    wp.launch_tiled(
        tile_reduce_axis_tier3_prod_axis1_kernel, dim=[1], inputs=[x], outputs=[y], block_dim=block_dim, device=device
    )

    assert_np_equal(y.numpy(), np.prod(x_np, axis=1), tol=1e-1)

    # 3D sum: axis=2, size 384 (forward and backward)
    x = wp.ones((4, 4, 384), dtype=float, requires_grad=True, device=device)
    y = wp.zeros((4, 4), dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(
            tile_reduce_axis_tier3_sum_axis2_kernel,
            dim=[1],
            inputs=[x],
            outputs=[y],
            block_dim=block_dim,
            device=device,
        )

    y.grad = wp.ones_like(y)
    tape.backward()

    assert_np_equal(y.numpy(), np.ones((4, 4), dtype=float) * 384.0, tol=2e-4)
    assert_np_equal(x.grad.numpy(), np.ones((4, 4, 384), dtype=float))


@wp.kernel
def tile_reduce_axis_partial_block_kernel(
    positive: wp.array2d[float],
    negative: wp.array2d[float],
    sum_output: wp.array[float],
    product_output: wp.array[float],
    min_output: wp.array[float],
    max_output: wp.array[float],
):
    positive_tile = wp.tile_load(positive, shape=(32, 8), storage="shared")
    negative_tile = wp.tile_load(negative, shape=(32, 8), storage="shared")

    wp.tile_store(sum_output, wp.tile_sum(positive_tile, axis=0))
    wp.tile_store(product_output, wp.tile_reduce(wp.mul, positive_tile, axis=0))
    wp.tile_store(min_output, wp.tile_reduce(wp.min, positive_tile, axis=0))
    wp.tile_store(max_output, wp.tile_reduce(wp.max, negative_tile, axis=0))


def test_tile_reduce_axis_partial_block(test, device):
    positive_np = 1.0 + np.arange(32 * 8, dtype=np.float32).reshape(32, 8) * 0.0001
    negative_np = -positive_np
    active = (np.arange(32 * 8).reshape(32, 8) % PARTIAL_BLOCK_DIM) < PARTIAL_ACTIVE_DIM

    positive = wp.array(positive_np, requires_grad=True, device=device)
    negative = wp.array(negative_np, device=device)
    sum_output = wp.zeros(8, requires_grad=True, device=device)
    product_output = wp.zeros(8, device=device)
    min_output = wp.zeros(8, device=device)
    max_output = wp.zeros(8, device=device)

    with wp.Tape() as tape:
        wp.launch(
            tile_reduce_axis_partial_block_kernel,
            dim=PARTIAL_ACTIVE_DIM,
            inputs=[positive, negative],
            outputs=[sum_output, product_output, min_output, max_output],
            block_dim=PARTIAL_BLOCK_DIM,
            device=device,
        )

    sum_output.grad.fill_(1.0)
    tape.backward()

    expected_sum = np.array([positive_np[:, i][active[:, i]].sum() for i in range(8)])
    expected_product = np.array([positive_np[:, i][active[:, i]].prod() for i in range(8)])
    expected_min = np.array([positive_np[:, i][active[:, i]].min() for i in range(8)])
    expected_max = np.array([negative_np[:, i][active[:, i]].max() for i in range(8)])

    np.testing.assert_allclose(sum_output.numpy(), expected_sum, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(product_output.numpy(), expected_product, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(min_output.numpy(), expected_min, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(max_output.numpy(), expected_max, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(positive.grad.numpy(), active.astype(np.float32), rtol=0.0, atol=0.0)


@wp.kernel
def tile_reduce_axis_empty_partial_slices_kernel(
    values: wp.array2d[float],
    sum_output: wp.array[float],
    product_output: wp.array[float],
    min_output: wp.array[float],
    max_output: wp.array[float],
):
    values_tile = wp.tile_load(values, shape=(32, 8), storage="shared")

    wp.tile_store(sum_output, wp.tile_sum(values_tile, axis=1))
    wp.tile_store(product_output, wp.tile_reduce(wp.mul, values_tile, axis=1))
    wp.tile_store(min_output, wp.tile_reduce(wp.min, values_tile, axis=1))
    wp.tile_store(max_output, wp.tile_reduce(wp.max, values_tile, axis=1))


def test_tile_reduce_axis_empty_partial_slices(test, device):
    values_np = np.ones((32, 8), dtype=np.float32)
    active = (np.arange(32 * 8).reshape(32, 8) % PARTIAL_BLOCK_DIM) < PARTIAL_ACTIVE_DIM
    has_active_value = np.any(active, axis=1)

    values = wp.array(values_np, device=device)
    sum_output = wp.zeros(32, device=device)
    product_output = wp.zeros(32, device=device)
    min_output = wp.zeros(32, device=device)
    max_output = wp.zeros(32, device=device)

    wp.launch(
        tile_reduce_axis_empty_partial_slices_kernel,
        dim=PARTIAL_ACTIVE_DIM,
        inputs=[values],
        outputs=[sum_output, product_output, min_output, max_output],
        block_dim=PARTIAL_BLOCK_DIM,
        device=device,
    )

    np.testing.assert_array_equal(sum_output.numpy(), np.sum(active, axis=1, dtype=np.float32))
    # This is the exact review repro: every non-empty product is one and the
    # multiplication identity makes every empty row one as well.
    np.testing.assert_array_equal(product_output.numpy(), np.ones(32, dtype=np.float32))
    np.testing.assert_array_equal(min_output.numpy(), np.where(has_active_value, 1.0, np.inf))
    np.testing.assert_array_equal(max_output.numpy(), np.where(has_active_value, 1.0, -np.inf))


@wp.func
def custom_partial_product(a: float, b: float):
    return a * b


@wp.kernel
def tile_reduce_axis_empty_custom_slices_kernel(values: wp.array2d[float], output: wp.array[float]):
    values_tile = wp.tile_load(values, shape=(32, 8), storage="shared")
    wp.tile_store(output, wp.tile_reduce(custom_partial_product, values_tile, axis=1))


def _run_tile_reduce_axis_empty_custom_slices():
    wp.config.enable_cpu_blocks = True
    values = wp.ones((32, 8), dtype=float, device="cpu")
    output = wp.zeros(32, dtype=float, device="cpu")
    wp.launch(
        tile_reduce_axis_empty_custom_slices_kernel,
        dim=PARTIAL_ACTIVE_DIM,
        inputs=[values],
        outputs=[output],
        block_dim=PARTIAL_BLOCK_DIM,
        device="cpu",
    )


def test_tile_reduce_axis_empty_custom_slices(test, device):
    result = run_python_subprocess(
        "import warp.tests.tile.test_tile_reduce as m; m._run_tile_reduce_axis_empty_custom_slices()",
        timeout=120,
        hide_gpu=True,
    )
    test.assertNotEqual(result.returncode, 0, "empty custom axis reduction unexpectedly succeeded")
    test.assertIn("operator has no declared identity", result.stderr)


@wp.kernel(module="unique")
def tile_strided_loop_kernel(arr: wp.array[float], max_val: wp.array[float]):
    _tid, lane = wp.tid()

    num_threads = wp.block_dim()

    thread_max = wp.float32(-wp.inf)

    length = arr.shape[0]
    upper = ((length + num_threads - 1) // num_threads) * num_threads
    for el_id in range(lane, upper, num_threads):
        if el_id < length:
            val = arr[el_id]
        else:
            val = wp.float32(-wp.inf)

        t = wp.tile(val)
        local_max = wp.tile_max(t)

        thread_max = wp.max(thread_max, local_max[0])

    if lane == 0:
        max_val[0] = thread_max


def test_tile_max_strided_loop_handles_short_input(test, device):
    """Find the maximum of a short input through a block-strided tile loop."""
    N = 5  # Length of array

    rng = np.random.default_rng(42)
    input = rng.random(N, dtype=np.float32)

    input_wp = wp.array(input, device=device)
    output_wp = wp.zeros(1, dtype=wp.float32, device=device)

    wp.launch_tiled(
        tile_strided_loop_kernel,
        dim=[1],
        inputs=[input_wp, output_wp],
        device=device,
        block_dim=128,
    )

    max_wp = output_wp.numpy()
    max_np = np.max(input)
    test.assertAlmostEqual(max_wp[0], max_np, places=4)


@wp.kernel
def test_tile_reduce_matrix_kernel(y: wp.array[wp.mat33]):
    i = wp.tid()
    I = wp.identity(3, dtype=wp.float32)
    m = wp.float32(i) * I

    t = wp.tile(m, preserve_type=True)
    sum = wp.tile_reduce(wp.add, t)

    wp.tile_atomic_add(y, sum)


def test_tile_reduce_matrix(test, device, block_dim=TILE_DIM):
    y = wp.zeros(shape=1, dtype=wp.mat33, device=device)

    # Use dim=block_dim so all threads are in one block
    wp.launch(test_tile_reduce_matrix_kernel, dim=block_dim, inputs=[], outputs=[y], block_dim=block_dim, device=device)

    # Expected: sum of 0..block_dim-1 = block_dim*(block_dim-1)/2
    expected_sum = block_dim * (block_dim - 1) // 2
    assert_np_equal(y.numpy().squeeze(), np.eye(3, dtype=np.float32) * expected_sum)


@wp.kernel
def test_tile_reduce_vector_kernel(out: wp.array[wp.vec3]):
    v = wp.vec3f(1.0)
    v_tile = wp.tile(v, preserve_type=True)

    sum = wp.tile_reduce(wp.add, v_tile)

    wp.tile_atomic_add(out, sum)


def test_tile_reduce_vector(test, device, block_dim=TILE_DIM):
    out = wp.zeros(1, dtype=wp.vec3, device=device)

    # Launch with 8 threads per block to test reduction
    wp.launch(
        kernel=test_tile_reduce_vector_kernel, dim=8, inputs=[], outputs=[out], block_dim=block_dim, device=device
    )

    assert_np_equal(out.numpy(), np.array([[8.0, 8.0, 8.0]]))


SHARED_SCRATCH_BLOCK_DIM = 32
SHARED_SCRATCH_WIDE_DIM = 2 * SHARED_SCRATCH_BLOCK_DIM
SHARED_SCRATCH_STEPS = 3


@wp.func
def shared_scratch_block_total(lane: int):
    shared = wp.tile_zeros(shape=SHARED_SCRATCH_BLOCK_DIM, dtype=wp.int64, storage="shared")
    wp.tile_scatter_add(shared, lane, wp.int64(1), True)
    total = wp.int64(0)
    for k in range(SHARED_SCRATCH_BLOCK_DIM):
        total += shared[k]
    return total


@wp.func
def shared_scratch_block_total_wide(lane: int):
    # Place entries in the upper half so multi-buffer scratch flag arrays overlap them.
    shared = wp.tile_zeros(shape=SHARED_SCRATCH_WIDE_DIM, dtype=wp.int64, storage="shared")
    wp.tile_scatter_add(shared, lane + SHARED_SCRATCH_BLOCK_DIM, wp.int64(1), True)
    total = wp.int64(0)
    for k in range(SHARED_SCRATCH_WIDE_DIM):
        total += shared[k]
    return total


@wp.kernel
def shared_scratch_after_tile_max_kernel(totals: wp.array2d[wp.int64]):
    _block, lane = wp.tid()
    for step in range(SHARED_SCRATCH_STEPS):
        totals[lane, step] = shared_scratch_block_total(lane)
        _ = wp.tile_max(wp.tile(lane))[0]


@wp.kernel
def shared_scratch_after_tile_reduce_axis_kernel(totals: wp.array2d[wp.int64]):
    _block, lane = wp.tid()
    t2d = wp.tile_zeros(shape=(2, SHARED_SCRATCH_BLOCK_DIM), dtype=int, storage="register")
    for step in range(SHARED_SCRATCH_STEPS):
        totals[lane, step] = shared_scratch_block_total_wide(lane)
        _ = wp.tile_reduce(wp.add, t2d, axis=1)[0]


@wp.kernel
def shared_scratch_after_tile_argmax_kernel(totals: wp.array2d[wp.int64]):
    _block, lane = wp.tid()
    for step in range(SHARED_SCRATCH_STEPS):
        totals[lane, step] = shared_scratch_block_total_wide(lane)
        _ = wp.tile_argmax(wp.tile(lane))[0]


@wp.kernel
def shared_scratch_after_tile_dot_kernel(totals: wp.array2d[wp.int64]):
    _block, lane = wp.tid()
    for step in range(SHARED_SCRATCH_STEPS):
        totals[lane, step] = shared_scratch_block_total(lane)
        t = wp.tile(lane)
        _ = wp.tile_dot(t, t)[0]


@wp.kernel
def shared_scratch_after_tile_scan_inclusive_kernel(totals: wp.array2d[wp.int64]):
    _block, lane = wp.tid()
    for step in range(SHARED_SCRATCH_STEPS):
        totals[lane, step] = shared_scratch_block_total(lane)
        _ = wp.tile_scan_inclusive(wp.tile(lane))[0]


@wp.kernel
def shared_scratch_after_tile_scan_exclusive_kernel(totals: wp.array2d[wp.int64]):
    _block, lane = wp.tid()
    for step in range(SHARED_SCRATCH_STEPS):
        totals[lane, step] = shared_scratch_block_total(lane)
        _ = wp.tile_scan_exclusive(wp.tile(lane))[0]


def test_tile_reduce_scan_sync_before_scratch_reuse(test, device):
    """Ensure CPU-block reductions, dot products, and scans do not overwrite a live shared tile."""
    expected = np.full((SHARED_SCRATCH_BLOCK_DIM, SHARED_SCRATCH_STEPS), SHARED_SCRATCH_BLOCK_DIM, dtype=np.int64)
    for kernel in (
        shared_scratch_after_tile_max_kernel,
        shared_scratch_after_tile_reduce_axis_kernel,
        shared_scratch_after_tile_argmax_kernel,
        shared_scratch_after_tile_dot_kernel,
        shared_scratch_after_tile_scan_inclusive_kernel,
        shared_scratch_after_tile_scan_exclusive_kernel,
    ):
        totals = wp.zeros((SHARED_SCRATCH_BLOCK_DIM, SHARED_SCRATCH_STEPS), dtype=wp.int64, device=device)
        wp.launch_tiled(kernel, dim=1, block_dim=SHARED_SCRATCH_BLOCK_DIM, outputs=[totals], device=device)
        np.testing.assert_array_equal(totals.numpy(), expected, err_msg=f"failed for {kernel.key}")


devices = get_test_devices()
cpu_devices = get_cpu_test_devices()


class TestTileReduce(unittest.TestCase):
    def test_tile_sum_axis_large_cpu_gradient(self):
        """Verify a large CPU tile sum propagates distinct output gradients.

        The tile size exercises gradient storage reuse during the backward pass.
        """
        x = wp.ones((2, 14000), dtype=float, requires_grad=True, device="cpu")
        y = wp.zeros(14000, dtype=float, requires_grad=True, device="cpu")
        output_gradient = np.arange(14000, dtype=np.float32) / 16.0

        with wp.Tape() as tape:
            wp.launch_tiled(
                tile_sum_axis0_large_cpu_gradient_kernel,
                dim=[1],
                inputs=[x],
                outputs=[y],
                block_dim=32,
                device="cpu",
            )

        y.grad = wp.array(output_gradient, dtype=float, device="cpu")
        tape.backward()

        np.testing.assert_array_equal(y.numpy(), np.full(14000, 2.0, dtype=np.float32))
        np.testing.assert_array_equal(x.grad.numpy(), np.stack((output_gradient, output_gradient)))

    def test_tile_reduce_has_no_dynamic_shared_initialization(self):
        """Compile a vector reduction without dynamic shared-memory initialization."""
        supported_archs = wp.get_cuda_supported_archs()
        if not supported_archs:
            self.skipTest("NVRTC not available")
        arch = supported_archs[0]

        diagnostic = "dynamic initialization is not supported for a function-scope static __shared__ variable"

        control = _nvrtc_log(warning_kernels, "compiler_warning_control", arch)
        self.assertIn(diagnostic, control, "the NVRTC diagnostic log is not reaching the test")

        log = _nvrtc_log(warning_kernels, "reduce_vec3_tile", arch)
        self.assertNotIn(diagnostic, log)


add_function_test(TestTileReduce, "test_tile_reduce_sum", test_tile_reduce_sum, devices=devices)
add_function_test(TestTileReduce, "test_tile_reduce_sum_bfloat16", test_tile_reduce_sum_bfloat16, devices=devices)
add_function_test(TestTileReduce, "test_tile_reduce_sum_float16", test_tile_reduce_sum_float16, devices=devices)
add_function_test(TestTileReduce, "test_tile_reduce_narrow_int", test_tile_reduce_narrow_int, devices=devices)
add_function_test(
    TestTileReduce, "test_tile_atomic_add_unsupported_dtype", test_tile_atomic_add_unsupported_dtype, devices=devices
)
add_function_test(TestTileReduce, "test_tile_sum_to_shared", test_tile_sum_to_shared, devices=devices)
add_function_test(TestTileReduce, "test_tile_reduce_min", test_tile_reduce_min, devices=devices)
add_function_test(TestTileReduce, "test_tile_reduce_max", test_tile_reduce_max, devices=devices)
add_function_test(TestTileReduce, "test_tile_reduce_argmin", test_tile_reduce_argmin, devices=devices)
add_function_test(TestTileReduce, "test_tile_reduce_argmax", test_tile_reduce_argmax, devices=devices)
add_function_test(TestTileReduce, "test_tile_reduce_product", test_tile_reduce_product, devices=devices)
add_function_test(
    TestTileReduce,
    "test_tile_reduce_product_single_warp",
    test_tile_reduce_product,
    devices=devices,
    block_dim=32,
)
add_function_test(
    TestTileReduce,
    "test_tile_reduce_custom_struct_argmax",
    test_tile_reduce_custom_struct_argmax,
    devices=devices,
)
add_function_test(
    TestTileReduce,
    "test_tile_reduce_custom_struct_argmax_single_warp",
    test_tile_reduce_custom_struct_argmax,
    devices=devices,
    block_dim=32,
)
add_function_test(TestTileReduce, "test_tile_reduce_grouped_sum", test_tile_reduce_grouped_sum, devices=devices)
add_function_test(TestTileReduce, "test_tile_reduce_simt", test_tile_reduce_simt, devices=devices)
add_function_test(
    TestTileReduce,
    "test_tile_sum_axis_gradients",
    test_tile_sum_axis_gradients,
    devices=devices,
    enable_cpu_blocks=True,
)
add_function_test(
    TestTileReduce,
    "test_tile_sum_axis_broadcast_gradient",
    test_tile_sum_axis_broadcast_gradient,
    devices=devices,
    enable_cpu_blocks=True,
)
add_function_test(
    TestTileReduce,
    "test_tile_sum_axis_large_gradient",
    test_tile_sum_axis_large_gradient,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestTileReduce,
    "test_tile_reduce_axis_lengths_up_to_32",
    test_tile_reduce_axis_lengths_up_to_32,
    devices=devices,
)
add_function_test(
    TestTileReduce,
    "test_tile_reduce_axis_lengths_up_to_32_single_warp",
    test_tile_reduce_axis_lengths_up_to_32,
    devices=devices,
    block_dim=32,
)
add_function_test(
    TestTileReduce,
    "test_tile_reduce_axis_lengths_33_to_256",
    test_tile_reduce_axis_lengths_33_to_256,
    devices=devices,
)
add_function_test(
    TestTileReduce,
    "test_tile_reduce_axis_lengths_33_to_256_single_warp",
    test_tile_reduce_axis_lengths_33_to_256,
    devices=devices,
    block_dim=32,
)
add_function_test(
    TestTileReduce,
    "test_tile_reduce_axis_tier2_3d",
    test_tile_reduce_axis_tier2_3d,
    devices=devices,
)
add_function_test(
    TestTileReduce,
    "test_tile_reduce_axis_partial_warp_block",
    test_tile_reduce_axis_partial_warp_block,
    devices=devices,
)
add_function_test(
    TestTileReduce,
    "test_tile_reduce_axis_lengths_over_256",
    test_tile_reduce_axis_lengths_over_256,
    devices=devices,
)
add_function_test(
    TestTileReduce,
    "test_tile_reduce_axis_lengths_over_256_single_warp",
    test_tile_reduce_axis_lengths_over_256,
    devices=devices,
    block_dim=32,
)
add_function_test(
    TestTileReduce,
    "test_tile_reduce_axis_partial_block",
    test_tile_reduce_axis_partial_block,
    devices=cpu_devices,
    enable_cpu_blocks=True,
)
add_function_test(
    TestTileReduce,
    "test_tile_reduce_axis_empty_partial_slices",
    test_tile_reduce_axis_empty_partial_slices,
    devices=cpu_devices,
    enable_cpu_blocks=True,
)
add_function_test(
    TestTileReduce,
    "test_tile_reduce_axis_empty_custom_slices",
    test_tile_reduce_axis_empty_custom_slices,
    devices=cpu_devices,
    enable_cpu_blocks=True,
)
add_function_test(
    TestTileReduce,
    "test_tile_max_strided_loop_handles_short_input",
    test_tile_max_strided_loop_handles_short_input,
    devices=devices,
)
add_function_test(TestTileReduce, "test_tile_scan_inclusive", test_tile_scan_inclusive, devices=devices)
add_function_test(TestTileReduce, "test_tile_scan_exclusive", test_tile_scan_exclusive, devices=devices)
add_function_test(TestTileReduce, "test_tile_scan_max_inclusive", test_tile_scan_max_inclusive, devices=devices)
add_function_test(TestTileReduce, "test_tile_scan_min_inclusive", test_tile_scan_min_inclusive, devices=devices)
add_function_test(
    TestTileReduce,
    "test_tile_scan_min_max_inclusive_float_extremes",
    test_tile_scan_min_max_inclusive_float_extremes,
    devices=devices,
)
add_function_test(
    TestTileReduce,
    "test_tile_scan_min_max_inclusive_nan",
    test_tile_scan_min_max_inclusive_nan,
    devices=devices,
)
for block_dim in (32, 256):
    add_function_test(
        TestTileReduce,
        f"test_tile_scan_min_max_inclusive_nan_block_{block_dim}",
        test_tile_scan_min_max_inclusive_nan,
        devices=get_cuda_test_devices(),
        block_dim=block_dim,
    )
add_function_test(
    TestTileReduce,
    "test_tile_scan_min_max_inclusive_integer_extremes",
    test_tile_scan_min_max_inclusive_integer_extremes,
    devices=devices,
)
add_function_test(
    TestTileReduce,
    "test_tile_scan_partial_block",
    test_tile_scan_partial_block,
    devices=cpu_devices,
    enable_cpu_blocks=True,
)

# Exercise the register-layout boundary values independently on CPU. The
# ordinary cross-device registrations above retain block_dim=1 compatibility
# coverage when CPU blocks are disabled.
for block_dim in (31, 32, 63, 64, 65):
    add_function_test(
        TestTileReduce,
        f"test_tile_reduce_product_cpu_block_{block_dim}",
        test_tile_reduce_product,
        devices=cpu_devices,
        block_dim=block_dim,
        enable_cpu_blocks=True,
    )

for name, func in (
    ("sum", test_tile_reduce_sum),
    ("min", test_tile_reduce_min),
    ("max", test_tile_reduce_max),
    ("argmin", test_tile_reduce_argmin),
    ("argmax", test_tile_reduce_argmax),
    ("scan_inclusive", test_tile_scan_inclusive),
    ("scan_exclusive", test_tile_scan_exclusive),
    ("scan_max_inclusive", test_tile_scan_max_inclusive),
    ("scan_min_inclusive", test_tile_scan_min_inclusive),
    ("scan_min_max_inclusive_float_extremes", test_tile_scan_min_max_inclusive_float_extremes),
    ("scan_min_max_inclusive_nan", test_tile_scan_min_max_inclusive_nan),
    ("scan_min_max_inclusive_integer_extremes", test_tile_scan_min_max_inclusive_integer_extremes),
):
    add_function_test(
        TestTileReduce,
        f"test_tile_{name}_cpu_blocks",
        func,
        devices=cpu_devices,
        enable_cpu_blocks=True,
    )
add_function_test(
    TestTileReduce,
    "test_tile_reduce_scan_sync_before_scratch_reuse",
    test_tile_reduce_scan_sync_before_scratch_reuse,
    devices=cpu_devices,
    enable_cpu_blocks=True,
)
add_function_test(TestTileReduce, "test_tile_reduce_matrix", test_tile_reduce_matrix, devices=devices)
add_function_test(
    TestTileReduce, "test_tile_reduce_matrix_single_warp", test_tile_reduce_matrix, devices=devices, block_dim=32
)
add_function_test(TestTileReduce, "test_tile_reduce_vector", test_tile_reduce_vector, devices=devices)
add_function_test(
    TestTileReduce, "test_tile_reduce_vector_single_warp", test_tile_reduce_vector, devices=devices, block_dim=32
)

if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
