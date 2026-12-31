# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import tempfile
import unittest
from typing import Any

import numpy as np

import warp as wp
from warp.tests.unittest_utils import *

TILE_DIM = 64
TILE_M = 16
TILE_N = 32
TILE_O = 8


@wp.kernel
def test_tile_view_kernel(src: wp.array2d[float], dst: wp.array2d[float]):
    # load whole source into local memory
    a = wp.tile_load(src, shape=(TILE_M, TILE_N))

    # copy the source array row by row
    for i in range(TILE_M):
        # create a view on original array and store
        row = a[i]
        wp.tile_store(dst[i], row)


def test_tile_view_row_copy_forward_and_backward(test, device):
    """Copy tile rows through views and propagate output gradients."""
    rng = np.random.default_rng(42)

    a = wp.array(rng.random((TILE_M, TILE_N), dtype=np.float32), requires_grad=True, device=device)
    b = wp.array(np.zeros((TILE_M, TILE_N), dtype=np.float32), requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(test_tile_view_kernel, dim=[1], inputs=[a, b], block_dim=32, device=device)

    assert_np_equal(b.numpy(), a.numpy())
    b.grad = wp.ones_like(b, device=device)
    tape.backward()

    assert_np_equal(a.grad.numpy(), np.ones_like(a.numpy()))


@wp.kernel
def test_tile_assign_1d_kernel(src: wp.array2d[float], dst: wp.array2d[float]):
    # load whole source into local memory
    a = wp.tile_load(src, shape=(TILE_M, TILE_N))
    b = wp.tile_zeros(dtype=float, shape=(TILE_M, TILE_N))

    # copy the source array row by row
    for i in range(int(TILE_M)):
        # create views onto source and dest rows
        row_src = a[i]
        row_dst = b[i]

        # copy onto dest row
        wp.tile_assign(row_dst, row_src)

    wp.tile_store(dst, b)


def test_tile_assign_1d(test, device):
    rng = np.random.default_rng(42)

    a = wp.array(rng.random((TILE_M, TILE_N), dtype=np.float32), requires_grad=True, device=device)
    b = wp.array(np.zeros((TILE_M, TILE_N), dtype=np.float32), requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(test_tile_assign_1d_kernel, dim=[1], inputs=[a, b], block_dim=32, device=device)

    assert_np_equal(b.numpy(), a.numpy())
    b.grad = wp.ones_like(b, device=device)
    tape.backward()

    assert_np_equal(a.grad.numpy(), np.ones_like(a.numpy()))


@wp.kernel
def test_tile_assign_2d_kernel(src: wp.array3d[float], dst: wp.array3d[float]):
    # load whole source into local memory
    a = wp.tile_load(src, shape=(TILE_M, TILE_N, TILE_O))
    b = wp.tile_zeros(dtype=float, shape=(TILE_M, TILE_N, TILE_O))

    # copy the source array slice by slice
    for i in range(TILE_M):
        # create views onto source and dest slice
        row_src = a[i]
        row_dst = b[i]

        # copy onto dest slice
        wp.tile_assign(row_dst, row_src)

    wp.tile_store(dst, b)


def test_tile_assign_2d(test, device):
    rng = np.random.default_rng(42)

    a = wp.array(rng.random((TILE_M, TILE_N, TILE_O), dtype=np.float32), requires_grad=True, device=device)
    b = wp.array(np.zeros((TILE_M, TILE_N, TILE_O), dtype=np.float32), requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(test_tile_assign_2d_kernel, dim=[1], inputs=[a, b], block_dim=32, device=device)

    assert_np_equal(b.numpy(), a.numpy())
    b.grad = wp.ones_like(b, device=device)
    tape.backward()

    assert_np_equal(a.grad.numpy(), np.ones_like(a.numpy()))


@wp.kernel
def test_tile_view_offset_kernel(src: wp.array2d[float], dst: wp.array2d[float]):
    # load whole source into local memory
    a = wp.tile_load(src, shape=(TILE_M, TILE_N))
    b = wp.tile_zeros(shape=(TILE_M, TILE_N), dtype=float)

    # copy the source array slice by slice
    for i in range(TILE_M // 4):
        # create views onto source and dest slice 4 rows at a time
        v = wp.tile_view(a, offset=(i * 4, 0), shape=(4, TILE_N))

        # copy onto dest slice
        wp.tile_assign(b, v, offset=(i * 4, 0))

    wp.tile_store(dst, b)


@wp.func
def affine_op(x: float):
    return x * 2.0 + 1.0


@wp.kernel
def test_tile_view_map_assign_column_kernel(src: wp.array2d[float], dst: wp.array2d[float], col_idx: int):
    # Explicitly use shared storage for the source tile.
    a = wp.tile_load(src, shape=(TILE_M, TILE_N), storage="shared")

    # Take one column as a 2D view (M x 1), map (register tile), then write back in place.
    col_view = wp.tile_view(a, offset=(0, col_idx), shape=(TILE_M, 1))
    tmp = wp.tile_map(affine_op, col_view)
    wp.tile_assign(a, tmp, offset=(0, col_idx))

    wp.tile_store(dst, a)


def test_tile_view_map_assign_column(test, device):
    rng = np.random.default_rng(42)

    col_idx = 7
    src_np = rng.random((TILE_M, TILE_N), dtype=np.float32)
    expected = src_np.copy()
    expected[:, col_idx] = expected[:, col_idx] * 2.0 + 1.0

    src = wp.array(src_np, dtype=float, device=device)
    dst = wp.zeros((TILE_M, TILE_N), dtype=float, device=device)

    wp.launch_tiled(
        test_tile_view_map_assign_column_kernel, dim=[1], inputs=[src, dst, col_idx], block_dim=32, device=device
    )

    assert_np_equal(dst.numpy(), expected, tol=1e-6)


def test_tile_view_map_assign_column_backward(test, device):
    rng = np.random.default_rng(42)

    col_idx = 7
    src_np = rng.random((TILE_M, TILE_N), dtype=np.float32)
    src = wp.array(src_np, dtype=float, requires_grad=True, device=device)
    dst = wp.zeros((TILE_M, TILE_N), dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(
            test_tile_view_map_assign_column_kernel, dim=[1], inputs=[src, dst, col_idx], block_dim=32, device=device
        )

    dst.grad = wp.ones_like(dst, device=device)
    tape.backward()

    expected_grad = np.ones_like(src_np)
    expected_grad[:, col_idx] = 2.0
    assert_np_equal(src.grad.numpy(), expected_grad, tol=1e-6)


def test_tile_view_offset(test, device):
    rng = np.random.default_rng(42)

    a = wp.array(rng.random((TILE_M, TILE_N), dtype=np.float32), requires_grad=True, device=device)
    b = wp.array(np.zeros((TILE_M, TILE_N), dtype=np.float32), requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(test_tile_view_offset_kernel, dim=[1], inputs=[a, b], block_dim=32, device=device)

    assert_np_equal(b.numpy(), a.numpy())
    b.grad = wp.ones_like(b, device=device)
    tape.backward()

    assert_np_equal(a.grad.numpy(), np.ones_like(a.numpy()))


@wp.kernel
def test_tile_view_shared_assign_column_kernel(src: wp.array2d[float], dst: wp.array2d[float], col_idx: int):
    a = wp.tile_load(src, shape=(TILE_M, TILE_N), storage="shared")

    # Extract a column view from src, scale it, and assign back via shared-to-shared tile_assign.
    col_src = wp.tile_view(a, offset=(0, col_idx), shape=(TILE_M, 1))
    col_scaled = wp.tile_zeros(shape=(TILE_M, 1), dtype=float, storage="shared")
    wp.tile_assign(col_scaled, col_src)
    col_scaled_view = wp.tile_view(col_scaled, offset=(0, 0), shape=(TILE_M, 1))
    wp.tile_assign(a, col_scaled_view, offset=(0, col_idx))

    wp.tile_store(dst, a)


def test_tile_view_shared_assign_column_backward(test, device):
    """Verify adj_tile_assign zeroing for the shared-to-shared path.

    The kernel copies column col_idx through an intermediate shared tile
    (identity transform), so the gradient for that column should be 1.0,
    not 2.0 (which would indicate double-counting without zeroing).
    """
    rng = np.random.default_rng(42)

    col_idx = 5
    src_np = rng.random((TILE_M, TILE_N), dtype=np.float32)
    src = wp.array(src_np, dtype=float, requires_grad=True, device=device)
    dst = wp.zeros((TILE_M, TILE_N), dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(
            test_tile_view_shared_assign_column_kernel,
            dim=[1],
            inputs=[src, dst, col_idx],
            block_dim=32,
            device=device,
        )

    # Forward: dst should equal src (identity copy through intermediate tile).
    assert_np_equal(dst.numpy(), src_np, tol=1e-6)

    dst.grad = wp.ones_like(dst, device=device)
    tape.backward()

    # All gradients should be 1.0. Without the zeroing fix the overwritten
    # column would accumulate an extra gradient contribution, yielding 2.0.
    expected_grad = np.ones_like(src_np)
    assert_np_equal(src.grad.numpy(), expected_grad, tol=1e-6)


@wp.kernel
def test_tile_assign_broadcast_rows_kernel(src: wp.array2d[float], dst: wp.array2d[float]):
    """Assign a row broadcast along axis 0 into a shared tile and store it."""
    row = wp.tile_load(src, shape=(1, TILE_O), storage="shared")
    dest = wp.tile_zeros(shape=(TILE_M, TILE_O), dtype=float, storage="shared")
    wp.tile_assign(dest, wp.tile_broadcast(row, shape=(TILE_M, TILE_O)))
    wp.tile_store(dst, dest)


@wp.kernel
def test_tile_assign_broadcast_cols_kernel(src: wp.array2d[float], dst: wp.array2d[float]):
    """Assign a column broadcast along axis 1 into a shared tile and store it."""
    col = wp.tile_load(src, shape=(TILE_M, 1), storage="shared")
    dest = wp.tile_zeros(shape=(TILE_M, TILE_N), dtype=float, storage="shared")
    wp.tile_assign(dest, wp.tile_broadcast(col, shape=(TILE_M, TILE_N)))
    wp.tile_store(dst, dest)


def test_tile_assign_broadcast_backward(test, device):
    """Verify ``wp.tile_assign()`` backward sums gradients over all broadcast positions.

    Every element of a broadcast source aliases several destination positions,
    so its gradient must receive all of their upstream gradients. At
    ``block_dim=32`` these shapes place aliasing positions in the same warp
    (four lanes per column in the row case, all 32 lanes in the column case),
    so a non-atomic accumulation loses updates on CUDA on every run.
    CPU runs cannot expose that race but still check the summed values.
    ``block_dim=32`` also matches the other launches in this module, so the
    test does not add another build of the module.
    """
    cases = (
        (test_tile_assign_broadcast_rows_kernel, (1, TILE_O), (TILE_M, TILE_O), 0),
        (test_tile_assign_broadcast_cols_kernel, (TILE_M, 1), (TILE_M, TILE_N), 1),
    )

    for kernel, src_shape, dst_shape, broadcast_axis in cases:
        src_np = np.arange(1, np.prod(src_shape) + 1, dtype=np.float32).reshape(src_shape)
        src = wp.array(src_np, dtype=float, requires_grad=True, device=device)
        dst = wp.zeros(dst_shape, dtype=float, requires_grad=True, device=device)

        with wp.Tape() as tape:
            wp.launch_tiled(kernel, dim=[1], inputs=[src, dst], block_dim=32, device=device)

        np.testing.assert_allclose(dst.numpy(), np.broadcast_to(src_np, dst_shape), err_msg=kernel.key)

        # distinct integer upstream gradients keep every partial sum exact in float32
        dst_grad_np = np.arange(1, np.prod(dst_shape) + 1, dtype=np.float32).reshape(dst_shape)
        dst.grad = wp.array(dst_grad_np, dtype=float, device=device)
        tape.backward()

        expected_grad = dst_grad_np.sum(axis=broadcast_axis, keepdims=True)
        np.testing.assert_allclose(src.grad.numpy(), expected_grad, err_msg=kernel.key)


@wp.kernel(module="unique")
def test_tile_assign_broadcast_mixed_dtype_kernel(src: wp.array2d[Any], dst: wp.array2d[Any]):
    row = wp.tile_load(src, shape=(1, 3), storage="shared")
    dest = wp.tile_zeros(shape=(2, 3), dtype=dst.dtype, storage="shared")
    wp.tile_assign(dest, wp.tile_broadcast(row, shape=(2, 3)))
    wp.tile_store(dst, dest)


def test_tile_assign_broadcast_mixed_dtype(test, device):
    """Convert broadcast values and accumulate gradients across different floating-point dtypes.

    Warp generates backward code by default even for forward-only launches
    without gradient tracking. Launch each dtype pair without gradients first
    to check that the generated backward code compiles, then run a backward
    pass to verify conversion and accumulation into the source gradient dtype.
    """
    dtype_pairs = ((np.float64, np.float32), (np.float32, np.float64))

    for src_dtype, dst_dtype in dtype_pairs:
        with test.subTest(src_dtype=src_dtype, dst_dtype=dst_dtype):
            src_np = np.array([[1.1, 2.2, -3.3]], dtype=src_dtype)
            src = wp.array(src_np, device=device)
            dst = wp.zeros((2, 3), dtype=wp.dtype_from_numpy(dst_dtype), device=device)

            # Forward launches also generate backward code by default, even without gradients.
            wp.launch_tiled(
                test_tile_assign_broadcast_mixed_dtype_kernel,
                dim=1,
                inputs=[src, dst],
                block_dim=32,
                device=device,
            )
            expected = np.broadcast_to(src_np.astype(dst_dtype), (2, 3))
            np.testing.assert_array_equal(dst.numpy(), expected)

            # Preserve forward coverage when float64 source gradients need unsupported atomics.
            if device.is_cuda and src_dtype is np.float64 and device.get_cuda_compile_arch() < 60:
                test.skipTest(
                    "Float64 gradient atomics require a CUDA compile target of compute capability 6.0 or higher"
                )

            src = wp.array(src_np, requires_grad=True, device=device)
            dst = wp.zeros_like(dst, requires_grad=True)
            with wp.Tape() as tape:
                wp.launch_tiled(
                    test_tile_assign_broadcast_mixed_dtype_kernel,
                    dim=1,
                    inputs=[src, dst],
                    block_dim=32,
                    device=device,
                )

            dst.grad = wp.array(np.array([[0.25, 0.5, 1.0], [1.25, 2.5, 4.0]], dtype=dst_dtype), device=device)
            tape.backward()
            np.testing.assert_array_equal(src.grad.numpy(), np.array([[1.5, 3.0, 5.0]], dtype=src_dtype))


@wp.kernel
def tile_view_non_dense_store_kernel(src: wp.array2d[float], dst: wp.array2d[float]):
    """Store a non-dense view to global memory.

    Parent tile is (TILE_M, TILE_N) with shared strides (TILE_N, 1).
    View is (TILE_M, TILE_O) with the parent's strides (TILE_N, 1),
    so stride[0]=TILE_N != shape[1]=TILE_O — non-dense in shared memory.

    Before the Dense guard fix, the vectorized path would read shared
    memory linearly (ignoring the stride gap), producing wrong output.
    """
    a = wp.tile_load(src, shape=(TILE_M, TILE_N), storage="shared")
    v = wp.tile_view(a, offset=(0, 0), shape=(TILE_M, TILE_O))
    wp.tile_store(dst, v)


def test_tile_view_non_dense_store(test, device):
    """Use scalar stores for non-dense shared tile views.

    Verify that ``tile_store`` produces the expected results.
    """
    rng = np.random.default_rng(42)
    src_np = rng.random((TILE_M, TILE_N), dtype=np.float32)
    src = wp.array(src_np, dtype=float, device=device)
    dst = wp.zeros((TILE_M, TILE_O), dtype=float, device=device)

    wp.launch_tiled(
        tile_view_non_dense_store_kernel,
        dim=[1],
        inputs=[src, dst],
        block_dim=32,
        device=device,
    )

    # The view selects the first TILE_O columns of each row.
    expected = src_np[:, :TILE_O]
    assert_np_equal(dst.numpy(), expected)


# ---------------------------------------------------------------------------
# NumPy-style slicing
# ---------------------------------------------------------------------------


@wp.kernel
def tile_slice_rows_kernel(src: wp.array2d[float], dst: wp.array2d[float]):
    t = wp.tile_load(src, shape=(TILE_M, TILE_N))
    wp.tile_store(dst, t[4:12, :])


@wp.kernel
def tile_slice_cols_kernel(src: wp.array2d[float], dst: wp.array2d[float]):
    t = wp.tile_load(src, shape=(TILE_M, TILE_N))
    wp.tile_store(dst, t[:, 8:24])


@wp.kernel
def tile_slice_strided_kernel(src: wp.array2d[float], dst: wp.array2d[float]):
    t = wp.tile_load(src, shape=(TILE_M, TILE_N))
    wp.tile_store(dst, t[::2, ::2])


@wp.kernel
def tile_slice_reverse_kernel(src: wp.array2d[float], dst: wp.array2d[float]):
    t = wp.tile_load(src, shape=(TILE_M, TILE_N))
    wp.tile_store(dst, t[::-1, :])


@wp.kernel
def tile_slice_row_collapse_kernel(src: wp.array2d[float], dst: wp.array1d[float]):
    t = wp.tile_load(src, shape=(TILE_M, TILE_N))
    wp.tile_store(dst, t[5, :])


@wp.kernel
def tile_slice_assign_kernel(src: wp.array2d[float], dst: wp.array2d[float]):
    t = wp.tile_load(src, shape=(TILE_M, TILE_N))
    ones = wp.tile_ones(shape=(4, TILE_N), dtype=float)
    t[0:4, :] = ones
    wp.tile_store(dst, t)


@wp.kernel
def tile_advanced_index_kernel(src: wp.array2d[float], dst: wp.array2d[float]):
    t = wp.tile_load(src, shape=(TILE_M, TILE_N))
    idx = wp.tile_arange(0, 8, dtype=int) * 2  # [0, 2, 4, ..., 14]
    wp.tile_store(dst, t[idx, :])


@wp.kernel
def tile_advanced_inline_index_chain_kernel(src: wp.array2d[float], dst: wp.array1d[float]):
    t = wp.tile_load(src, shape=(TILE_M, TILE_N))
    wp.tile_store(dst, t[wp.tile_arange(0, 8, dtype=int) * 2][3])


@wp.kernel
def tile_advanced_index_dup_kernel(src: wp.array2d[float], idx: wp.array1d[int], dst: wp.array2d[float]):
    t = wp.tile_load(src, shape=(TILE_M, TILE_N))
    i = wp.tile_load(idx, shape=8)
    wp.tile_store(dst, t[i, :])


@wp.kernel
def tile_slice_assign_grad_kernel(src: wp.array2d[float], val: wp.array2d[float], dst: wp.array2d[float]):
    t = wp.tile_load(src, shape=(TILE_M, TILE_N))
    v = wp.tile_load(val, shape=(4, TILE_N))
    t[0:4, :] = v
    wp.tile_store(dst, t)


@wp.kernel
def tile_slice_neg_index_kernel(src: wp.array2d[float], dst: wp.array1d[float]):
    t = wp.tile_load(src, shape=(TILE_M, TILE_N))
    wp.tile_store(dst, t[-1, :])  # NumPy negative index: last row


@wp.kernel
def tile_slice_neg_step_oob_kernel(src: wp.array2d[float], dst: wp.array2d[float]):
    t = wp.tile_load(src, shape=(TILE_M, TILE_N))
    wp.tile_store(dst, t[100::-1, :])  # out-of-range start clamps to the full reverse


@wp.kernel
def tile_slice_neg_stop_kernel(src: wp.array2d[float], dst: wp.array2d[float]):
    t = wp.tile_load(src, shape=(TILE_M, TILE_N))
    wp.tile_store(dst, t[7:-100:-1, :])  # out-of-range negative stop must still include row 0


def _check_slice(test, device, kernel, np_index, out_shape, check_grad=True):
    """Check a tile-slicing kernel against the equivalent NumPy indexing expression.

    Args:
        test: Test case instance.
        device: Device to launch on.
        kernel: Kernel that slices a ``(TILE_M, TILE_N)`` tile with ``np_index``.
        np_index: NumPy index expression matching the kernel's subscript.
        out_shape: Shape of the sliced result.
        check_grad: Whether to also verify the backward pass scatters gradients
            back to the sliced source elements.
    """
    rng = np.random.default_rng(42)
    src_np = rng.random((TILE_M, TILE_N), dtype=np.float32)

    src = wp.array(src_np, dtype=float, requires_grad=True, device=device)
    dst = wp.zeros(out_shape, dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(kernel, dim=[1], inputs=[src, dst], block_dim=32, device=device)

    assert_np_equal(dst.numpy(), src_np[np_index], tol=1e-6)

    if not check_grad:
        return

    adj_np = rng.random(out_shape, dtype=np.float32)
    dst.grad = wp.array(adj_np, dtype=float, device=device)
    tape.backward()

    expected_grad = np.zeros_like(src_np)
    expected_grad[np_index] = adj_np
    assert_np_equal(src.grad.numpy(), expected_grad, tol=1e-6)


def test_tile_slice_rows(test, device):
    _check_slice(test, device, tile_slice_rows_kernel, np.s_[4:12, :], (8, TILE_N))


def test_tile_slice_cols(test, device):
    _check_slice(test, device, tile_slice_cols_kernel, np.s_[:, 8:24], (TILE_M, 16))


def test_tile_slice_strided(test, device):
    _check_slice(test, device, tile_slice_strided_kernel, np.s_[::2, ::2], (TILE_M // 2, TILE_N // 2))


def test_tile_slice_reverse(test, device):
    _check_slice(test, device, tile_slice_reverse_kernel, np.s_[::-1, :], (TILE_M, TILE_N))


def test_tile_slice_row_collapse(test, device):
    _check_slice(test, device, tile_slice_row_collapse_kernel, np.s_[5, :], (TILE_N,))


def test_tile_slice_assign(test, device):
    rng = np.random.default_rng(42)
    src_np = rng.random((TILE_M, TILE_N), dtype=np.float32)

    src = wp.array(src_np, dtype=float, device=device)
    dst = wp.zeros((TILE_M, TILE_N), dtype=float, device=device)

    wp.launch_tiled(tile_slice_assign_kernel, dim=[1], inputs=[src, dst], block_dim=32, device=device)

    expected = src_np.copy()
    expected[0:4, :] = 1.0
    assert_np_equal(dst.numpy(), expected, tol=1e-6)


def test_tile_advanced_index(test, device):
    idx = np.arange(0, 8) * 2
    _check_slice(test, device, tile_advanced_index_kernel, np.s_[idx, :], (8, TILE_N))


def test_tile_advanced_inline_index_chain(test, device):
    _check_slice(test, device, tile_advanced_inline_index_chain_kernel, np.s_[6, :], (TILE_N,))


def test_tile_advanced_index_duplicate_grad(test, device):
    """Accumulate gradients for duplicate advanced indices.

    The generic ``_check_slice`` reference assigns rather than accumulates, so use
    a dedicated ``np.add.at`` reference for the atomic scatter.
    """
    rng = np.random.default_rng(42)
    src_np = rng.random((TILE_M, TILE_N), dtype=np.float32)
    idx_np = np.array([0, 0, 3, 3, 5, 5, 7, 7], dtype=np.int32)

    src = wp.array(src_np, dtype=float, requires_grad=True, device=device)
    idx = wp.array(idx_np, dtype=int, device=device)
    dst = wp.zeros((8, TILE_N), dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(tile_advanced_index_dup_kernel, dim=[1], inputs=[src, idx, dst], block_dim=32, device=device)

    assert_np_equal(dst.numpy(), src_np[idx_np], tol=1e-6)

    adj_np = rng.random((8, TILE_N), dtype=np.float32)
    dst.grad = wp.array(adj_np, dtype=float, device=device)
    tape.backward()

    expected_grad = np.zeros_like(src_np)
    np.add.at(expected_grad, idx_np, adj_np)  # accumulate contributions from repeated rows
    assert_np_equal(src.grad.numpy(), expected_grad, tol=1e-6)


def test_tile_slice_assign_grad(test, device):
    """Route gradients through assigned and untouched tile-slice regions."""
    rng = np.random.default_rng(42)
    src_np = rng.random((TILE_M, TILE_N), dtype=np.float32)
    val_np = rng.random((4, TILE_N), dtype=np.float32)

    src = wp.array(src_np, dtype=float, requires_grad=True, device=device)
    val = wp.array(val_np, dtype=float, requires_grad=True, device=device)
    dst = wp.zeros((TILE_M, TILE_N), dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(tile_slice_assign_grad_kernel, dim=[1], inputs=[src, val, dst], block_dim=32, device=device)

    expected = src_np.copy()
    expected[0:4, :] = val_np
    assert_np_equal(dst.numpy(), expected, tol=1e-6)

    adj_np = rng.random((TILE_M, TILE_N), dtype=np.float32)
    dst.grad = wp.array(adj_np, dtype=float, device=device)
    tape.backward()

    # rows 0:4 are overwritten by val, so they contribute no gradient to src
    expected_src_grad = adj_np.copy()
    expected_src_grad[0:4, :] = 0.0
    assert_np_equal(src.grad.numpy(), expected_src_grad, tol=1e-6)
    assert_np_equal(val.grad.numpy(), adj_np[0:4, :], tol=1e-6)


def test_tile_slice_neg_index(test, device):
    """Wrap negative tile indices like NumPy."""
    _check_slice(test, device, tile_slice_neg_index_kernel, np.s_[-1, :], (TILE_N,))


def test_tile_slice_neg_step_oob_start(test, device):
    """Clamp an out-of-range negative-step start to the last tile element."""
    _check_slice(test, device, tile_slice_neg_step_oob_kernel, np.s_[100::-1, :], (TILE_M, TILE_N))


def test_tile_slice_neg_stop(test, device):
    """Reach row zero with an out-of-range negative stop and step."""
    _check_slice(test, device, tile_slice_neg_stop_kernel, np.s_[7:-100:-1, :], (8, TILE_N))


def test_tile_advanced_index_float_rejected(test, device):
    @wp.kernel(module="unique", enable_backward=False)
    def kernel_fn():
        t = wp.tile_ones(shape=(TILE_M, TILE_N), dtype=float)
        idx = wp.tile_arange(0.0, 8.0, 1.0, dtype=float)  # non-integer index tile
        rows = t[idx, :]

    with test.assertRaisesRegex((RuntimeError, ValueError), r"integer index tile"):
        wp.launch_tiled(kernel_fn, dim=[1], inputs=[], block_dim=32, device=device)


def test_tile_advanced_index_non_full_slice_rejected(test, device):
    @wp.kernel(module="unique", enable_backward=False)
    def kernel_fn():
        t = wp.tile_ones(shape=(TILE_M, TILE_N), dtype=float)
        idx = wp.tile_arange(0, 4, dtype=int)
        rows = t[idx, 1:5]

    with test.assertRaisesRegex((RuntimeError, ValueError), r"requires ':' on all other axes"):
        wp.launch_tiled(kernel_fn, dim=[1], inputs=[], block_dim=32, device=device)


def test_tile_slice_scalar_assign_rejected(test, device):
    @wp.kernel(module="unique", enable_backward=False)
    def kernel_fn():
        t = wp.tile_zeros(shape=(TILE_M, TILE_N), dtype=float)
        t[0:4, :] = 1.0  # scalar broadcast into a slice is not supported

    with test.assertRaisesRegex((RuntimeError, ValueError), r"requires a tile of matching shape"):
        wp.launch_tiled(kernel_fn, dim=[1], inputs=[], block_dim=32, device=device)


def test_tile_slice_augassign_rejected(test, device):
    @wp.kernel(module="unique", enable_backward=False)
    def kernel_fn():
        t = wp.tile_ones(shape=(TILE_M, TILE_N), dtype=float)
        v = wp.tile_ones(shape=(4, TILE_N), dtype=float)
        t[0:4, :] += v  # compound assignment to a slice is not supported

    with test.assertRaisesRegex((RuntimeError, ValueError), r"Compound assignment to a tile view"):
        wp.launch_tiled(kernel_fn, dim=[1], inputs=[], block_dim=32, device=device)


def test_tile_row_augassign_rejected(test, device):
    """Reject augmented assignment through partial integer tile indices."""

    @wp.kernel(module="unique", enable_backward=False)
    def kernel_fn():
        t = wp.tile_ones(shape=(TILE_M, TILE_N), dtype=float)
        v = wp.tile_ones(shape=(TILE_N,), dtype=float)
        t[0] += v  # compound assignment to a row view is not supported

    with test.assertRaisesRegex((RuntimeError, ValueError), r"Compound assignment to a tile view"):
        wp.launch_tiled(kernel_fn, dim=[1], inputs=[], block_dim=32, device=device)


def test_tile_slice_assign_shape_mismatch(test, device):
    @wp.kernel(module="unique", enable_backward=False)
    def kernel_fn():
        t = wp.tile_zeros(shape=(TILE_M, TILE_N), dtype=float)
        src = wp.tile_ones(shape=(5, TILE_N), dtype=float)  # 5 rows into a 4-row slice
        t[0:4, :] = src

    with test.assertRaisesRegex((RuntimeError, ValueError), r"shape mismatch|does not fit"):
        wp.launch_tiled(kernel_fn, dim=[1], inputs=[], block_dim=32, device=device)


def test_tile_index_out_of_bounds(test, device):
    @wp.kernel(module="unique", enable_backward=False)
    def kernel_fn():
        t = wp.tile_ones(shape=(TILE_M, TILE_N), dtype=float)
        row = t[100, :]  # constant out-of-range integer index

    with test.assertRaisesRegex((RuntimeError, ValueError), r"out of bounds"):
        wp.launch_tiled(kernel_fn, dim=[1], inputs=[], block_dim=32, device=device)


def test_tile_slice_empty_rejected(test, device):
    @wp.kernel(module="unique", enable_backward=False)
    def kernel_fn():
        t = wp.tile_ones(shape=(TILE_M, TILE_N), dtype=float)
        empty = t[4:4, :]  # zero-length axis

    with test.assertRaisesRegex((RuntimeError, ValueError), r"empty tile|zero-length"):
        wp.launch_tiled(kernel_fn, dim=[1], inputs=[], block_dim=32, device=device)


@wp.kernel(enable_backward=False)
def tile_slice_assign_overlap_kernel(src: wp.array1d[wp.int32], dst: wp.array1d[wp.int32]):
    t = wp.tile_load(src, shape=(TILE_DIM,))
    t[1:] = t[:-1]  # source and destination views alias the same tile
    wp.tile_store(dst, t)


def test_tile_slice_assign_overlap(test, device):
    """Preserve source values during overlapping tile-slice assignment.

    Match NumPy semantics by staging the copy through registers.
    """
    src_np = np.arange(TILE_DIM, dtype=np.int32)
    src = wp.array(src_np, device=device)
    dst = wp.zeros(TILE_DIM, dtype=wp.int32, device=device)

    wp.launch_tiled(tile_slice_assign_overlap_kernel, dim=[1], inputs=[src, dst], block_dim=32, device=device)

    expected = src_np.copy()
    expected[1:] = src_np[:-1]
    assert_np_equal(dst.numpy(), expected)


def test_tile_slice_float_index_rejected(test, device):
    @wp.kernel(module="unique", enable_backward=False)
    def kernel_fn():
        t = wp.tile_ones(shape=(TILE_M, TILE_N), dtype=float)
        row = t[1.5, :]  # non-integer scalar index

    with test.assertRaisesRegex((RuntimeError, TypeError), r"must be integers or slices"):
        wp.launch_tiled(kernel_fn, dim=[1], inputs=[], block_dim=32, device=device)


def test_tile_view_float_offset_rejected(test, device):
    """Reject noninteger offsets in explicit tile views."""

    @wp.kernel(module="unique", enable_backward=False)
    def kernel_fn():
        t = wp.tile_ones(shape=(TILE_M, TILE_N), dtype=float)
        row = wp.tile_view(t, offset=(1.5,))

    with test.assertRaisesRegex((RuntimeError, ValueError), r"must be integers or slices"):
        wp.launch_tiled(kernel_fn, dim=[1], inputs=[], block_dim=32, device=device)


def test_tile_reshape_strided_view_rejected(test, device):
    """Reject reshaping strided or reversed tile views."""

    @wp.kernel(module="unique", enable_backward=False)
    def kernel_fn():
        t = wp.tile_ones(shape=(TILE_M, TILE_N), dtype=float)
        flat = wp.tile_reshape(t[::2, ::2], shape=((TILE_M // 2) * (TILE_N // 2),))

    with test.assertRaisesRegex((RuntimeError, ValueError), r"requires a contiguous tile"):
        wp.launch_tiled(kernel_fn, dim=[1], inputs=[], block_dim=32, device=device)


def test_tile_view_shape_with_slice_rejected(test, device):
    """Reject explicit tile-view shapes paired with slice offsets."""

    @wp.kernel(module="unique", enable_backward=False)
    def kernel_fn():
        t = wp.tile_ones(shape=(TILE_M, TILE_N), dtype=float)
        v = wp.tile_view(t, offset=(slice(0, 2, 1), slice(0, 3, 1)), shape=(2, 3))

    with test.assertRaisesRegex((RuntimeError, ValueError), r"'shape' together with a slice"):
        wp.launch_tiled(kernel_fn, dim=[1], inputs=[], block_dim=32, device=device)


def test_tile_slice_sentinel_bounds_empty_rejected(test, device):
    """Treat former slice sentinels as ordinary explicit bounds."""
    src = wp.array(np.arange(8, dtype=np.float32), dtype=float, device=device)
    dst = wp.zeros(8, dtype=float, device=device)

    @wp.kernel(module="unique", enable_backward=False)
    def max_start_kernel(src: wp.array1d[float], dst: wp.array1d[float]):
        t = wp.tile_load(src, shape=(8,))
        wp.tile_store(dst, t[2147483647:])

    with test.assertRaisesRegex((RuntimeError, ValueError), r"empty tile|zero-length"):
        wp.launch_tiled(max_start_kernel, dim=[1], inputs=[src, dst], block_dim=32, device=device)

    @wp.kernel(module="unique", enable_backward=False)
    def min_stop_kernel(src: wp.array1d[float], dst: wp.array1d[float]):
        t = wp.tile_load(src, shape=(8,))
        wp.tile_store(dst, t[:-2147483648])

    with test.assertRaisesRegex((RuntimeError, ValueError), r"empty tile|zero-length"):
        wp.launch_tiled(min_stop_kernel, dim=[1], inputs=[src, dst], block_dim=32, device=device)


# ---------------------------------------------------------------------------
# Runtime and negative index handling, chained subscripts, explicit slices
# ---------------------------------------------------------------------------


@wp.kernel
def tile_runtime_ref_partial_kernel(src: wp.array2d[float], indices: wp.array1d[int], dst: wp.array1d[float]):
    t = wp.tile_load(src, shape=(TILE_M, TILE_N))
    wp.tile_store(dst, t[indices[0], :])


@wp.kernel
def tile_runtime_ref_bare_kernel(src: wp.array2d[float], indices: wp.array1d[int], dst: wp.array1d[float]):
    t = wp.tile_load(src, shape=(TILE_M, TILE_N))
    wp.tile_store(dst, t[indices[0]])


@wp.kernel
def tile_runtime_ref_explicit_kernel(src: wp.array2d[float], indices: wp.array1d[int], dst: wp.array1d[float]):
    t = wp.tile_load(src, shape=(TILE_M, TILE_N))
    wp.tile_store(dst, wp.tile_view(t, offset=(indices[0],)))


def test_tile_runtime_ref_index(test, device):
    """Accept runtime reference indices through every tile-view route.

    Load the referenced integer at the call site for subscript, bare-index, and
    explicit ``tile_view()`` operations.
    """
    rng = np.random.default_rng(42)
    src_np = rng.random((TILE_M, TILE_N), dtype=np.float32)
    src = wp.array(src_np, dtype=float, device=device)
    indices = wp.array(np.array([5], dtype=np.int32), dtype=int, device=device)

    for kernel in (
        tile_runtime_ref_partial_kernel,
        tile_runtime_ref_bare_kernel,
        tile_runtime_ref_explicit_kernel,
    ):
        dst = wp.zeros(TILE_N, dtype=float, device=device)
        wp.launch_tiled(kernel, dim=[1], inputs=[src, indices, dst], block_dim=32, device=device)
        assert_np_equal(dst.numpy(), src_np[5], tol=1e-6)


@wp.kernel
def tile_runtime_neg_index_kernel(src: wp.array2d[float], offset: int, dst: wp.array1d[float]):
    t = wp.tile_load(src, shape=(TILE_M, TILE_N))
    i = offset  # runtime (non-constant) index
    wp.tile_store(dst, t[i, :])


def test_tile_runtime_neg_index(test, device):
    """Wrap runtime negative tile indices like NumPy."""
    rng = np.random.default_rng(42)
    src_np = rng.random((TILE_M, TILE_N), dtype=np.float32)
    src = wp.array(src_np, dtype=float, device=device)
    for offset in (-1, -TILE_M):
        dst = wp.zeros(TILE_N, dtype=float, device=device)
        wp.launch_tiled(tile_runtime_neg_index_kernel, dim=[1], inputs=[src, offset, dst], block_dim=32, device=device)
        assert_np_equal(dst.numpy(), src_np[offset], tol=1e-6)


@wp.kernel
def tile_gather_neg_index_kernel(src: wp.array2d[float], idx: wp.array1d[int], dst: wp.array2d[float]):
    t = wp.tile_load(src, shape=(TILE_M, TILE_N))
    i = wp.tile_load(idx, shape=4)
    wp.tile_store(dst, t[i, :])


def test_tile_gather_neg_index(test, device):
    """Wrap negative tile-gather indices in forward and backward passes."""
    rng = np.random.default_rng(42)
    src_np = rng.random((TILE_M, TILE_N), dtype=np.float32)
    idx_np = np.array([-1, 0, -TILE_M, 3], dtype=np.int32)  # wraps to [TILE_M-1, 0, 0, 3]

    src = wp.array(src_np, dtype=float, requires_grad=True, device=device)
    idx = wp.array(idx_np, dtype=int, device=device)
    dst = wp.zeros((4, TILE_N), dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(tile_gather_neg_index_kernel, dim=[1], inputs=[src, idx, dst], block_dim=32, device=device)

    assert_np_equal(dst.numpy(), src_np[idx_np], tol=1e-6)

    adj_np = rng.random((4, TILE_N), dtype=np.float32)
    dst.grad = wp.array(adj_np, dtype=float, device=device)
    tape.backward()

    expected_grad = np.zeros_like(src_np)
    np.add.at(expected_grad, idx_np % TILE_M, adj_np)  # wrapped rows; duplicate wraps accumulate
    assert_np_equal(src.grad.numpy(), expected_grad, tol=1e-6)


@wp.kernel
def tile_chain_slice_kernel(src: wp.array1d[float], dst: wp.array1d[float]):
    t = wp.tile_load(src, shape=(TILE_DIM,))
    wp.tile_store(dst, t[::-1][::2])


@wp.kernel
def tile_chain_three_kernel(src: wp.array1d[float], dst: wp.array1d[float]):
    t = wp.tile_load(src, shape=(TILE_DIM,))
    wp.tile_store(dst, t[::-1][1:][::2])


@wp.kernel
def tile_chain_slice_gather_kernel(src: wp.array1d[float], idx: wp.array1d[int], dst: wp.array1d[float]):
    t = wp.tile_load(src, shape=(TILE_DIM,))
    i = wp.tile_load(idx, shape=4)
    wp.tile_store(dst, t[::2][i])


@wp.kernel
def tile_chain_gather_slice_kernel(src: wp.array1d[float], idx: wp.array1d[int], dst: wp.array1d[float]):
    t = wp.tile_load(src, shape=(TILE_DIM,))
    i = wp.tile_load(idx, shape=4)
    wp.tile_store(dst, t[i][::-1])


@wp.kernel
def tile_chain_row_gather_kernel(src: wp.array2d[float], idx: wp.array1d[int], dst: wp.array1d[float]):
    t = wp.tile_load(src, shape=(TILE_M, TILE_N))
    i = wp.tile_load(idx, shape=4)
    wp.tile_store(dst, t[2][i])


@wp.kernel
def tile_chain_row_slice_kernel(src: wp.array2d[float], dst: wp.array1d[float]):
    t = wp.tile_load(src, shape=(TILE_M, TILE_N))
    wp.tile_store(dst, t[2][1:9:2])


def test_tile_chained_subscript(test, device):
    """Apply each chained tile subscript to the preceding result."""
    a = np.arange(TILE_DIM, dtype=np.float32)
    src = wp.array(a, dtype=float, requires_grad=True, device=device)

    def check(kernel, expected, extra_inputs=()):
        dst = wp.zeros(len(expected), dtype=float, device=device)
        wp.launch_tiled(kernel, dim=[1], inputs=[src, *extra_inputs, dst], block_dim=32, device=device)
        assert_np_equal(dst.numpy(), np.asarray(expected, dtype=np.float32), tol=1e-6)

    check(tile_chain_slice_kernel, a[::-1][::2])
    check(tile_chain_three_kernel, a[::-1][1:][::2])

    idx_np = np.array([0, 5, 5, 9], dtype=np.int32)
    idx = wp.array(idx_np, dtype=int, device=device)
    check(tile_chain_slice_gather_kernel, a[::2][idx_np], extra_inputs=(idx,))
    check(tile_chain_gather_slice_kernel, a[idx_np][::-1], extra_inputs=(idx,))

    # gradient through the slice/slice chain scatters back to the selected elements
    dst = wp.zeros(TILE_DIM // 2, dtype=float, requires_grad=True, device=device)
    with wp.Tape() as tape:
        wp.launch_tiled(tile_chain_slice_kernel, dim=[1], inputs=[src, dst], block_dim=32, device=device)
    adj_np = np.arange(1, TILE_DIM // 2 + 1, dtype=np.float32)
    dst.grad = wp.array(adj_np, dtype=float, device=device)
    tape.backward()
    expected_grad = np.zeros_like(a)
    expected_grad[::-1][::2] = adj_np
    assert_np_equal(src.grad.numpy(), expected_grad, tol=1e-6)


def test_tile_chained_partial_int_subscript(test, device):
    """Apply chained partial subscripts to the intermediate tile view."""
    rng = np.random.default_rng(42)
    src_np = rng.random((TILE_M, TILE_N), dtype=np.float32)
    idx_np = np.array([1, 3, 3, -1], dtype=np.int32)

    src = wp.array(src_np, dtype=float, requires_grad=True, device=device)
    idx = wp.array(idx_np, dtype=int, device=device)
    dst = wp.zeros(4, dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(tile_chain_row_gather_kernel, dim=[1], inputs=[src, idx, dst], block_dim=32, device=device)

    assert_np_equal(dst.numpy(), src_np[2][idx_np], tol=1e-6)

    adj_np = rng.random(4, dtype=np.float32)
    dst.grad = wp.array(adj_np, dtype=float, device=device)
    tape.backward()

    expected_grad = np.zeros_like(src_np)
    np.add.at(expected_grad[2], idx_np % TILE_N, adj_np)
    assert_np_equal(src.grad.numpy(), expected_grad, tol=1e-6)

    dst_slice = wp.zeros(4, dtype=float, device=device)
    wp.launch_tiled(tile_chain_row_slice_kernel, dim=[1], inputs=[src, dst_slice], block_dim=32, device=device)
    assert_np_equal(dst_slice.numpy(), src_np[2][1:9:2], tol=1e-6)


@wp.kernel(enable_backward=False)
def tile_inline_index_expression_kernel(src: wp.array2d[float], dst: wp.array1d[float]):
    t = wp.tile_load(src, shape=(8, 8))
    wp.tile_store(dst, t[wp.tile_arange(0, 8, dtype=int)[::2][0]][:])


@wp.kernel(enable_backward=False)
def tile_local_index_expression_kernel(src: wp.array2d[float], dst: wp.array1d[float]):
    t = wp.tile_load(src, shape=(8, 8))
    indices = wp.tile_arange(0, 8, dtype=int)
    even_indices = indices[::2]
    row_index = even_indices[0]
    row = t[row_index]
    wp.tile_store(dst, row[:])


def test_tile_inline_index_expression(test, device):
    src_np = np.arange(64, dtype=np.float32).reshape(8, 8)
    src = wp.array(src_np, dtype=float, device=device)

    for kernel in (tile_inline_index_expression_kernel, tile_local_index_expression_kernel):
        dst = wp.zeros(8, dtype=float, device=device)
        wp.launch_tiled(kernel, dim=[1], inputs=[src, dst], block_dim=32, device=device)
        assert_np_equal(dst.numpy(), src_np[0], tol=1e-6)


def test_tile_inline_user_function_index(test, device):
    @wp.func
    def index_passthrough(indices: wp.tile[int, 8]) -> wp.tile[int, 8]:
        return indices[:]

    @wp.kernel(module="unique", enable_backward=False)
    def inline_kernel(src: wp.array2d[float], dst: wp.array1d[float]):
        t = wp.tile_load(src, shape=(8, 8))
        indices = wp.tile_arange(0, 8, dtype=int, storage="shared")
        wp.tile_store(dst, t[index_passthrough(indices)][0])

    @wp.kernel(module="unique", enable_backward=False)
    def local_kernel(src: wp.array2d[float], dst: wp.array1d[float]):
        t = wp.tile_load(src, shape=(8, 8))
        indices = wp.tile_arange(0, 8, dtype=int, storage="shared")
        resolved_indices = index_passthrough(indices)
        gathered = t[resolved_indices]
        wp.tile_store(dst, gathered[0])

    src_np = np.arange(64, dtype=np.float32).reshape(8, 8)
    src = wp.array(src_np, dtype=float, device=device)

    for kernel in (inline_kernel, local_kernel):
        dst = wp.zeros(8, dtype=float, device=device)
        wp.launch_tiled(kernel, dim=[1], inputs=[src, dst], block_dim=32, device=device)
        assert_np_equal(dst.numpy(), src_np[0], tol=1e-6)


def test_tile_chained_index_helper_deferred_static_eval_once(test, device):
    """Evaluate a helper's deferred wp.static() callback once during chained tile indexing."""
    src_np = np.arange(64, dtype=np.int32).reshape(8, 8)
    src = wp.array(src_np, dtype=int, device=device)
    src_f_np = np.arange(64, dtype=np.float32).reshape(8, 8)

    original_cache_dir = wp.config.kernel_cache_dir
    with tempfile.TemporaryDirectory() as tmp:
        wp.config.kernel_cache_dir = tmp
        try:
            # 1. Exact chained gather + row select: tile[rows()][0]
            reads = []

            def next_row(i):
                reads.append(i)
                return len(reads) - 1

            @wp.func(module="unique")
            def rows():
                row = int(0)
                for i in range(1):
                    row = wp.static(next_row(i))
                return wp.tile_full(shape=8, value=row, dtype=int)

            @wp.kernel(module=wp._src.context.Module("tile_chained_static_gather", None), enable_backward=False)
            def gather(source: wp.array2d[int], result: wp.array[int]):
                tile = wp.tile_load(source, shape=(8, 8))
                wp.tile_store(result, tile[rows()][0])

            result = wp.empty(8, dtype=int, device=device)
            wp.launch_tiled(gather, dim=1, inputs=[src, result], device=device, block_dim=32)
            test.assertEqual(reads, [0])
            assert_np_equal(result.numpy(), src_np[0])

            # 2. Backward-enabled kernel with wp.Tape()
            grad_reads = []

            def next_grad_row(i):
                grad_reads.append(i)
                return len(grad_reads) - 1

            @wp.func(module="unique")
            def grad_rows():
                row = int(0)
                for i in range(1):
                    row = wp.static(next_grad_row(i))
                return wp.tile_full(shape=8, value=row, dtype=int)

            @wp.kernel(module=wp._src.context.Module("tile_chained_static_grad", None), enable_backward=True)
            def gather_grad(source: wp.array2d[float], result: wp.array[float]):
                tile = wp.tile_load(source, shape=(8, 8))
                wp.tile_store(result, tile[grad_rows()][0])

            src_f = wp.array(src_f_np, dtype=float, requires_grad=True, device=device)
            out_f = wp.zeros(8, dtype=float, requires_grad=True, device=device)
            with wp.Tape() as tape:
                wp.launch_tiled(gather_grad, dim=1, inputs=[src_f, out_f], device=device, block_dim=32)
            test.assertEqual(grad_reads, [0])
            assert_np_equal(out_f.numpy(), src_f_np[0], tol=1e-6)
            out_f.grad = wp.array(np.ones(8, dtype=np.float32), device=device)
            tape.backward()
            expected_grad = np.zeros_like(src_f_np)
            expected_grad[0, :] = 1.0
            assert_np_equal(src_f.grad.numpy(), expected_grad, tol=1e-6)

            # 3. Partial integer prefix followed by a helper-produced index tile: tile[2][cols()]
            col_reads = []

            def next_col(i):
                col_reads.append(i)
                return len(col_reads) - 1

            @wp.func(module="unique")
            def cols():
                col = int(0)
                for i in range(1):
                    col = wp.static(next_col(i))
                return wp.tile_full(shape=4, value=col, dtype=int)

            @wp.kernel(module=wp._src.context.Module("tile_chained_static_partial", None), enable_backward=False)
            def gather_partial(source: wp.array2d[int], result: wp.array[int]):
                tile = wp.tile_load(source, shape=(8, 8))
                wp.tile_store(result, tile[2][cols()])

            partial_out = wp.empty(4, dtype=int, device=device)
            wp.launch_tiled(gather_partial, dim=1, inputs=[src, partial_out], device=device, block_dim=32)
            test.assertEqual(col_reads, [0])
            assert_np_equal(partial_out.numpy(), np.full(4, src_np[2, 0], dtype=np.int32))

            # 4. Scalar-returning helper in chained integer subscripts: tile[row_idx()][3]
            scalar_reads = []

            def next_scalar_row(i):
                scalar_reads.append(i)
                return len(scalar_reads) - 1

            @wp.func(module="unique")
            def row_idx():
                row = int(0)
                for i in range(1):
                    row = wp.static(next_scalar_row(i))
                return row

            @wp.kernel(module=wp._src.context.Module("tile_chained_static_scalar", None), enable_backward=False)
            def read_elem(source: wp.array2d[int], result: wp.array[int]):
                tile = wp.tile_load(source, shape=(8, 8))
                result[0] = tile[row_idx()][3]

            elem_out = wp.empty(1, dtype=int, device=device)
            wp.launch_tiled(read_elem, dim=1, inputs=[src, elem_out], device=device, block_dim=32)
            test.assertEqual(scalar_reads, [0])
            assert_np_equal(elem_out.numpy(), np.array([src_np[0, 3]], dtype=np.int32))

            # 5. Standalone Adjoint.build(None, ...) without a ModuleBuilder
            standalone_reads = []

            def next_standalone_row(i):
                standalone_reads.append(i)
                return len(standalone_reads) - 1

            @wp.func(module="unique")
            def standalone_rows():
                row = int(0)
                for i in range(1):
                    row = wp.static(next_standalone_row(i))
                return wp.tile_full(shape=8, value=row, dtype=int)

            @wp.kernel(module=wp._src.context.Module("tile_chained_static_standalone", None), enable_backward=False)
            def standalone_gather(source: wp.array2d[int], result: wp.array[int]):
                tile = wp.tile_load(source, shape=(8, 8))
                wp.tile_store(result, tile[standalone_rows()][0])

            standalone_gather.adj.build(
                None, standalone_gather.module.resolve_options(wp.config) | {"output_arch": None}
            )
            test.assertEqual(standalone_reads, [0])
        finally:
            wp.config.kernel_cache_dir = original_cache_dir


def test_tile_chained_index_generic_and_callable_helpers(test, device):
    """Reuse concrete overloads for generic, callable-specialized, and aliased index helpers."""
    src_np = np.arange(64, dtype=np.int32).reshape(8, 8)
    src = wp.array(src_np, dtype=int, device=device)

    original_cache_dir = wp.config.kernel_cache_dir
    with tempfile.TemporaryDirectory() as tmp:
        wp.config.kernel_cache_dir = tmp
        try:
            # 1. Generic helper taking a sliced tile argument
            generic_reads = []

            def next_offset(i):
                generic_reads.append(i)
                return len(generic_reads) - 1

            @wp.func(module="unique")
            def offset_indices(indices: Any):
                off = int(0)
                for i in range(1):
                    off = wp.static(next_offset(i))
                return indices + wp.tile_full(shape=4, value=off, dtype=int)

            @wp.kernel(module=wp._src.context.Module("tile_chained_static_generic", None), enable_backward=False)
            def generic_gather(source: wp.array2d[int], result: wp.array[int]):
                tile = wp.tile_load(source, shape=(8, 8))
                idx = wp.tile_arange(0, 8, dtype=int, storage="shared")
                wp.tile_store(result, tile[offset_indices(idx[::2])][1])

            out_generic = wp.empty(8, dtype=int, device=device)
            wp.launch_tiled(generic_gather, dim=1, inputs=[src, out_generic], device=device, block_dim=32)
            test.assertEqual(generic_reads, [0])
            assert_np_equal(out_generic.numpy(), src_np[2])

            # 2. Callable-specialized helper (wp.Function parameter)
            callable_reads = []

            def next_callable_row(i):
                callable_reads.append(i)
                return len(callable_reads) - 1

            @wp.func(module="unique")
            def callable_rows():
                row = int(0)
                for i in range(1):
                    row = wp.static(next_callable_row(i))
                return wp.tile_full(shape=8, value=row, dtype=int)

            @wp.func(module="unique")
            def apply_row_helper(fn: wp.Function):
                return fn()

            @wp.kernel(module=wp._src.context.Module("tile_chained_static_callable", None), enable_backward=False)
            def callable_gather(source: wp.array2d[int], result: wp.array[int]):
                tile = wp.tile_load(source, shape=(8, 8))
                wp.tile_store(result, tile[apply_row_helper(callable_rows)][0])

            out_callable = wp.empty(8, dtype=int, device=device)
            wp.launch_tiled(callable_gather, dim=1, inputs=[src, out_callable], device=device, block_dim=32)
            test.assertEqual(callable_reads, [0])
            assert_np_equal(out_callable.numpy(), src_np[0])

            # 3. Local function alias
            alias_reads = []

            def next_alias_row(i):
                alias_reads.append(i)
                return len(alias_reads) - 1

            @wp.func(module="unique")
            def alias_rows():
                row = int(0)
                for i in range(1):
                    row = wp.static(next_alias_row(i))
                return wp.tile_full(shape=8, value=row, dtype=int)

            @wp.kernel(module=wp._src.context.Module("tile_chained_static_alias", None), enable_backward=False)
            def alias_gather(source: wp.array2d[int], result: wp.array[int]):
                tile = wp.tile_load(source, shape=(8, 8))
                fn = alias_rows
                wp.tile_store(result, tile[fn()][0])

            out_alias = wp.empty(8, dtype=int, device=device)
            wp.launch_tiled(alias_gather, dim=1, inputs=[src, out_alias], device=device, block_dim=32)
            test.assertEqual(alias_reads, [0])
            assert_np_equal(out_alias.numpy(), src_np[0])
        finally:
            wp.config.kernel_cache_dir = original_cache_dir


def test_tile_chained_index_approximate_slice_helpers(test, device):
    """Handle chained indexing when generic helpers take slices with approximate probed bounds."""
    src_np = np.arange(64, dtype=np.int32).reshape(8, 8)
    src = wp.array(src_np, dtype=int, device=device)
    neg_stop = wp.constant(-4)

    original_cache_dir = wp.config.kernel_cache_dir
    with tempfile.TemporaryDirectory() as tmp:
        wp.config.kernel_cache_dir = tmp
        try:
            # 1. Generic helper taking a slice with a deferred constant bound
            @wp.func(module="unique")
            def deferred_rows(indices: Any):
                return wp.tile_arange(0, 4, dtype=int)

            @wp.kernel(module=wp._src.context.Module("tile_chained_approx_deferred", None), enable_backward=False)
            def deferred_gather(source: wp.array2d[int], result: wp.array[int]):
                t = wp.tile_load(source, shape=(8, 8))
                idx = wp.tile_arange(0, 8, dtype=int, storage="shared")
                for i in range(1):
                    wp.tile_store(result, t[deferred_rows(idx[: wp.static(i + 4)])][0])

            out_deferred = wp.empty(8, dtype=int, device=device)
            wp.launch_tiled(deferred_gather, dim=1, inputs=[src, out_deferred], device=device, block_dim=32)
            assert_np_equal(out_deferred.numpy(), src_np[0])
            test.assertEqual(
                [tuple(ov.input_types["indices"].shape) for ov in deferred_rows.user_overloads.values()], [(4,)]
            )

            # 2. Partial integer prefix before a generic helper taking a deferred-bound slice
            @wp.func(module="unique")
            def deferred_cols(indices: Any):
                return wp.tile_arange(0, 4, dtype=int)

            @wp.kernel(module=wp._src.context.Module("tile_chained_approx_partial", None), enable_backward=False)
            def partial_deferred_gather(source: wp.array2d[int], result: wp.array[int]):
                t = wp.tile_load(source, shape=(8, 8))
                idx = wp.tile_arange(0, 8, dtype=int, storage="shared")
                for i in range(1):
                    wp.tile_store(result, t[2][deferred_cols(idx[: wp.static(i + 4)])])

            out_partial = wp.empty(4, dtype=int, device=device)
            wp.launch_tiled(partial_deferred_gather, dim=1, inputs=[src, out_partial], device=device, block_dim=32)
            assert_np_equal(out_partial.numpy(), src_np[2, :4])
            test.assertEqual(
                [tuple(ov.input_types["indices"].shape) for ov in deferred_cols.user_overloads.values()], [(4,)]
            )

            # 3. Scalar-returning generic helper with deferred-bound slice stays flattened
            @wp.func(module="unique")
            def deferred_scalar_row(indices: Any):
                return indices[2]

            @wp.kernel(module=wp._src.context.Module("tile_chained_approx_scalar", None), enable_backward=False)
            def scalar_deferred_extract(source: wp.array2d[int], result: wp.array[int]):
                t = wp.tile_load(source, shape=(8, 8))
                idx = wp.tile_arange(0, 8, dtype=int, storage="shared")
                for i in range(1):
                    result[0] = t[deferred_scalar_row(idx[: wp.static(i + 4)])][3]

            out_scalar = wp.empty(1, dtype=int, device=device)
            wp.launch_tiled(scalar_deferred_extract, dim=1, inputs=[src, out_scalar], device=device, block_dim=32)
            assert_np_equal(out_scalar.numpy(), np.array([src_np[2, 3]], dtype=np.int32))
            test.assertEqual(
                [tuple(ov.input_types["indices"].shape) for ov in deferred_scalar_row.user_overloads.values()], [(4,)]
            )

            # 4. Nested subscript with an unprobed generic helper inside the outer index
            @wp.func(module="unique")
            def nested_rows(indices: Any):
                return wp.tile_arange(0, 4, dtype=int)

            @wp.kernel(module=wp._src.context.Module("tile_chained_approx_nested", None), enable_backward=False)
            def nested_deferred_gather(source: wp.array2d[int], result: wp.array[int]):
                t = wp.tile_load(source, shape=(8, 8))
                idx = wp.tile_arange(0, 8, dtype=int, storage="shared")
                for i in range(1):
                    wp.tile_store(result, t[idx[nested_rows(idx[: wp.static(i + 4)])]][1])

            out_nested = wp.empty(8, dtype=int, device=device)
            wp.launch_tiled(nested_deferred_gather, dim=1, inputs=[src, out_nested], device=device, block_dim=32)
            assert_np_equal(out_nested.numpy(), src_np[1])
            test.assertEqual(
                [tuple(ov.input_types["indices"].shape) for ov in nested_rows.user_overloads.values()], [(4,)]
            )

            # 5. Binary operator on approximate slices preserves the approximate marker
            # so a generic helper with deferred wp.static() is neither instantiated for
            # approximate shape (1,) nor evaluated twice.
            binop_reads = []

            def next_binop_row(i):
                binop_reads.append(i)
                return len(binop_reads) - 1

            @wp.func(module="unique")
            def binop_rows(indices: Any):
                row = int(0)
                for i in range(1):
                    row = wp.static(next_binop_row(i))
                return wp.tile_full(shape=4, value=row, dtype=int)

            @wp.kernel(module=wp._src.context.Module("tile_chained_approx_binop", None), enable_backward=False)
            def binop_gather(source: wp.array2d[int], result: wp.array[int]):
                t = wp.tile_load(source, shape=(8, 8))
                idx = wp.tile_arange(0, 8, dtype=int, storage="shared")
                wp.tile_store(result, t[binop_rows(idx[:-neg_stop] + idx[:-neg_stop])][0])

            out_binop = wp.empty(8, dtype=int, device=device)
            wp.launch_tiled(binop_gather, dim=1, inputs=[src, out_binop], device=device, block_dim=32)
            test.assertEqual(binop_reads, [0])
            assert_np_equal(out_binop.numpy(), src_np[0])
            test.assertEqual(
                [tuple(ov.input_types["indices"].shape) for ov in binop_rows.user_overloads.values()], [(4,)]
            )

            # 6. Binary operator on deferred-bound slices with a shape-sensitive generic helper
            @wp.func(module="unique")
            def binop_offset(indices: Any):
                return indices + wp.tile_full(shape=4, value=0, dtype=int)

            @wp.kernel(module=wp._src.context.Module("tile_chained_approx_binop_deferred", None), enable_backward=False)
            def binop_deferred_gather(source: wp.array2d[int], result: wp.array[int]):
                t = wp.tile_load(source, shape=(8, 8))
                idx = wp.tile_arange(0, 8, dtype=int, storage="shared")
                for i in range(1):
                    wp.tile_store(result, t[binop_offset(idx[: wp.static(i + 4)] + idx[: wp.static(i + 4)])][1])

            out_binop_deferred = wp.empty(8, dtype=int, device=device)
            wp.launch_tiled(binop_deferred_gather, dim=1, inputs=[src, out_binop_deferred], device=device, block_dim=32)
            assert_np_equal(out_binop_deferred.numpy(), src_np[2])
            test.assertEqual(
                [tuple(ov.input_types["indices"].shape) for ov in binop_offset.user_overloads.values()], [(4,)]
            )

            # 7. Unary operator and builtin call on approximate slices also preserve approximate marker
            unary_reads = []

            def next_unary_row(i):
                unary_reads.append(i)
                return len(unary_reads) - 1

            @wp.func(module="unique")
            def unary_rows(indices: Any):
                row = int(0)
                for i in range(1):
                    row = wp.static(next_unary_row(i))
                return wp.tile_full(shape=4, value=row, dtype=int)

            @wp.kernel(module=wp._src.context.Module("tile_chained_approx_unary", None), enable_backward=False)
            def unary_gather(source: wp.array2d[int], result: wp.array[int]):
                t = wp.tile_load(source, shape=(8, 8))
                idx = wp.tile_arange(0, 8, dtype=int, storage="shared")
                wp.tile_store(result, t[unary_rows(-idx[:-neg_stop])][0])

            out_unary = wp.empty(8, dtype=int, device=device)
            wp.launch_tiled(unary_gather, dim=1, inputs=[src, out_unary], device=device, block_dim=32)
            test.assertEqual(unary_reads, [0])
            assert_np_equal(out_unary.numpy(), src_np[0])
            test.assertEqual(
                [tuple(ov.input_types["indices"].shape) for ov in unary_rows.user_overloads.values()], [(4,)]
            )

            builtin_reads = []

            def next_builtin_row(i):
                builtin_reads.append(i)
                return len(builtin_reads) - 1

            @wp.func(module="unique")
            def builtin_rows(indices: Any):
                row = int(0)
                for i in range(1):
                    row = wp.static(next_builtin_row(i))
                return wp.tile_full(shape=4, value=row, dtype=int)

            @wp.kernel(module=wp._src.context.Module("tile_chained_approx_builtin", None), enable_backward=False)
            def builtin_gather(source: wp.array2d[int], result: wp.array[int]):
                t = wp.tile_load(source, shape=(8, 8))
                idx = wp.tile_arange(0, 8, dtype=int, storage="shared")
                wp.tile_store(result, t[builtin_rows(wp.add(idx[:-neg_stop], idx[:-neg_stop]))][0])

            out_builtin = wp.empty(8, dtype=int, device=device)
            wp.launch_tiled(builtin_gather, dim=1, inputs=[src, out_builtin], device=device, block_dim=32)
            test.assertEqual(builtin_reads, [0])
            assert_np_equal(out_builtin.numpy(), src_np[0])
            test.assertEqual(
                [tuple(ov.input_types["indices"].shape) for ov in builtin_rows.user_overloads.values()], [(4,)]
            )
        finally:
            wp.config.kernel_cache_dir = original_cache_dir


def test_tile_chained_index_slice_value_helpers(test, device):
    """Do not probe slice-valued or non-integer tile indices as scalar collapses."""
    src_np = np.arange(64, dtype=np.int32).reshape(8, 8)
    src = wp.array(src_np, dtype=int, device=device)

    original_cache_dir = wp.config.kernel_cache_dir
    with tempfile.TemporaryDirectory() as tmp:
        wp.config.kernel_cache_dir = tmp
        try:
            # 1. Local slice_t variable in t[rows(idx[s])][0] must not probe idx[s] as scalar int
            local_slice_reads = []

            def next_local_slice_row(i):
                local_slice_reads.append(i)
                return len(local_slice_reads) - 1

            @wp.func(module="unique")
            def local_slice_rows(indices: Any):
                row = int(0)
                for i in range(1):
                    row = wp.static(next_local_slice_row(i))
                return wp.tile_full(shape=4, value=row, dtype=int)

            @wp.kernel(module=wp._src.context.Module("tile_chained_slice_local", None), enable_backward=False)
            def local_slice_gather(source: wp.array2d[int], result: wp.array[int]):
                t = wp.tile_load(source, shape=(8, 8))
                idx = wp.tile_arange(0, 8, dtype=int, storage="shared")
                s = slice(0, 4, 1)
                wp.tile_store(result, t[local_slice_rows(idx[s])][0])

            out = wp.empty(8, dtype=int, device=device)
            with test.assertRaisesRegex(
                wp._src.codegen.WarpCodegenTypeError, r"Tile indices must be integers or slices"
            ):
                wp.launch_tiled(local_slice_gather, dim=1, inputs=[src, out], device=device, block_dim=32)
            test.assertEqual(local_slice_reads, [])
            test.assertEqual(local_slice_rows.user_overloads, {})

            # 2. Helper returning slice_t in t[rows(idx[make_slice()])][0]
            helper_slice_reads = []

            def next_helper_slice_row(i):
                helper_slice_reads.append(i)
                return len(helper_slice_reads) - 1

            @wp.func(module="unique")
            def make_index_slice():
                return slice(0, 4, 1)

            @wp.func(module="unique")
            def helper_slice_rows(indices: Any):
                row = int(0)
                for i in range(1):
                    row = wp.static(next_helper_slice_row(i))
                return wp.tile_full(shape=4, value=row, dtype=int)

            @wp.kernel(module=wp._src.context.Module("tile_chained_slice_helper", None), enable_backward=False)
            def helper_slice_gather(source: wp.array2d[int], result: wp.array[int]):
                t = wp.tile_load(source, shape=(8, 8))
                idx = wp.tile_arange(0, 8, dtype=int, storage="shared")
                wp.tile_store(result, t[helper_slice_rows(idx[make_index_slice()])][0])

            with test.assertRaisesRegex(
                wp._src.codegen.WarpCodegenTypeError, r"Tile indices must be integers or slices"
            ):
                wp.launch_tiled(helper_slice_gather, dim=1, inputs=[src, out], device=device, block_dim=32)
            test.assertEqual(helper_slice_reads, [])
            test.assertEqual(helper_slice_rows.user_overloads, {})

            # 3. Partial integer prefix before slice-valued subscript in t[0][cols(idx[s])]
            partial_slice_reads = []

            def next_partial_slice_col(i):
                partial_slice_reads.append(i)
                return len(partial_slice_reads) - 1

            @wp.func(module="unique")
            def partial_slice_cols(indices: Any):
                col = int(0)
                for i in range(1):
                    col = wp.static(next_partial_slice_col(i))
                return wp.tile_full(shape=4, value=col, dtype=int)

            @wp.kernel(module=wp._src.context.Module("tile_chained_slice_partial", None), enable_backward=False)
            def partial_slice_gather(source: wp.array2d[int], result: wp.array[int]):
                t = wp.tile_load(source, shape=(8, 8))
                idx = wp.tile_arange(0, 8, dtype=int, storage="shared")
                s = slice(0, 4, 1)
                wp.tile_store(result, t[0][partial_slice_cols(idx[s])])

            out_partial = wp.empty(4, dtype=int, device=device)
            with test.assertRaisesRegex(
                wp._src.codegen.WarpCodegenTypeError, r"Tile indices must be integers or slices"
            ):
                wp.launch_tiled(partial_slice_gather, dim=1, inputs=[src, out_partial], device=device, block_dim=32)
            test.assertEqual(partial_slice_reads, [])
            test.assertEqual(partial_slice_cols.user_overloads, {})

            # 4. Non-integer scalar (float) and invalid mixed tile gather indices do not speculatively build helpers
            invalid_reads = []

            def next_invalid_row(i):
                invalid_reads.append(i)
                return len(invalid_reads) - 1

            @wp.func(module="unique")
            def invalid_idx_rows(indices: Any):
                row = int(0)
                for i in range(1):
                    row = wp.static(next_invalid_row(i))
                return wp.tile_full(shape=4, value=row, dtype=int)

            @wp.kernel(module=wp._src.context.Module("tile_chained_float_idx", None), enable_backward=False)
            def float_idx_gather(source: wp.array2d[int], result: wp.array[int]):
                t = wp.tile_load(source, shape=(8, 8))
                idx = wp.tile_arange(0, 8, dtype=int, storage="shared")
                wp.tile_store(result, t[invalid_idx_rows(idx[1.5])][0])

            with test.assertRaisesRegex(
                wp._src.codegen.WarpCodegenTypeError, r"Tile indices must be integers or slices"
            ):
                wp.launch_tiled(float_idx_gather, dim=1, inputs=[src, out], device=device, block_dim=32)
            test.assertEqual(invalid_reads, [])
            test.assertEqual(invalid_idx_rows.user_overloads, {})

            @wp.kernel(module=wp._src.context.Module("tile_chained_mixed_gather_idx", None), enable_backward=False)
            def mixed_gather_idx(source: wp.array2d[int], result: wp.array[int]):
                t = wp.tile_load(source, shape=(8, 8))
                idx = wp.tile_arange(0, 4, dtype=int, storage="shared")
                wp.tile_store(result, t[invalid_idx_rows(t[idx, 0])][0])

            with test.assertRaisesRegex((RuntimeError, ValueError), r"full slices ':'"):
                wp.launch_tiled(mixed_gather_idx, dim=1, inputs=[src, out], device=device, block_dim=32)
            test.assertEqual(invalid_reads, [])
            test.assertEqual(invalid_idx_rows.user_overloads, {})

            @wp.kernel(module=wp._src.context.Module("tile_chained_inline_slice_call", None), enable_backward=False)
            def inline_slice_call_gather(source: wp.array2d[int], result: wp.array[int]):
                t = wp.tile_load(source, shape=(8, 8))
                idx = wp.tile_arange(0, 8, dtype=int, storage="shared")
                wp.tile_store(result, t[invalid_idx_rows(idx[slice(0, 4, 1)])][0])

            with test.assertRaisesRegex(
                wp._src.codegen.WarpCodegenTypeError, r"Tile indices must be integers or slices"
            ):
                wp.launch_tiled(inline_slice_call_gather, dim=1, inputs=[src, out], device=device, block_dim=32)
            test.assertEqual(invalid_reads, [])
            test.assertEqual(invalid_idx_rows.user_overloads, {})

            @wp.kernel(module=wp._src.context.Module("tile_chained_none_idx", None), enable_backward=False)
            def none_idx_gather(source: wp.array2d[int], result: wp.array[int]):
                t = wp.tile_load(source, shape=(8, 8))
                idx = wp.tile_arange(0, 8, dtype=int, storage="shared")
                wp.tile_store(result, t[invalid_idx_rows(idx[None])][0])

            with test.assertRaisesRegex(wp._src.codegen.WarpCodegenTypeError, r"None type unsupported"):
                wp.launch_tiled(none_idx_gather, dim=1, inputs=[src, out], device=device, block_dim=32)
            test.assertEqual(invalid_reads, [])
            test.assertEqual(invalid_idx_rows.user_overloads, {})

            # 5. Explicit wp.tile_view with a local slice_t variable still probes exact shape and runs callback once
            tv_reads = []

            def next_tv_row(i):
                tv_reads.append(i)
                return len(tv_reads) - 1

            @wp.func(module="unique")
            def tv_rows(indices: Any):
                row = int(0)
                for i in range(1):
                    row = wp.static(next_tv_row(i))
                return wp.tile_full(shape=4, value=row, dtype=int)

            @wp.kernel(module=wp._src.context.Module("tile_chained_tv_slice_local", None), enable_backward=False)
            def tv_slice_gather(source: wp.array2d[int], result: wp.array[int]):
                t = wp.tile_load(source, shape=(8, 8))
                idx = wp.tile_arange(0, 8, dtype=int, storage="shared")
                s = slice(0, 4, 1)
                wp.tile_store(result, t[tv_rows(wp.tile_view(idx, offset=(s,)))][0])

            wp.launch_tiled(tv_slice_gather, dim=1, inputs=[src, out], device=device, block_dim=32)
            test.assertEqual(tv_reads, [0])
            assert_np_equal(out.numpy(), src_np[0])
            test.assertEqual([tuple(ov.input_types["indices"].shape) for ov in tv_rows.user_overloads.values()], [(4,)])
        finally:
            wp.config.kernel_cache_dir = original_cache_dir


def test_tile_subscript_type_probe_index_kinds(test, device):
    """Verify _tile_subscript_type_probe and group classifiers across all index kinds."""
    var_cls = wp._src.codegen.Var
    float32_t = wp._src.types.float32
    int32_t = wp._src.types.int32
    is_tile = wp._src.types.is_tile
    ref_cls = wp._src.types.Reference
    slice_cls = wp._src.types.slice_t
    tile_cls = wp._src.types.tile

    @wp.func(module="unique")
    def probe_make_slice():
        return slice(0, 4, 1)

    @wp.kernel(module=wp._src.context.Module("tile_probe_index_kinds", None), enable_backward=False)
    def probe_dummy():
        pass

    adj = probe_dummy.adj
    adj.builder = None
    adj.builder_options = {}
    adj._standalone_built_functions = set()

    approx_idx_type = tile_cls(dtype=int32_t, shape=(1,), storage="shared")
    approx_idx_type._tile_probe_approximate = True

    adj.symbols = {
        "idx": var_cls("idx", type=tile_cls(dtype=int32_t, shape=(8,), strides=(1,), storage="shared")),
        "idx_ref": var_cls(
            "idx_ref", type=ref_cls(tile_cls(dtype=int32_t, shape=(8,), strides=(1,), storage="shared"))
        ),
        "idx4": var_cls("idx4", type=tile_cls(dtype=int32_t, shape=(4,), strides=(1,), storage="shared")),
        "idx_approx": var_cls("idx_approx", type=approx_idx_type),
        "idx_f": var_cls("idx_f", type=tile_cls(dtype=float32_t, shape=(4,), strides=(1,), storage="shared")),
        "t2": var_cls("t2", type=tile_cls(dtype=int32_t, shape=(8, 8), strides=(8, 1), storage="shared")),
        "s": var_cls("s", type=slice_cls(0, 4, 1)),
        "s_ref": var_cls("s_ref", type=ref_cls(slice_cls(0, 4, 1))),
        "s_cls": slice_cls,
        "n": var_cls("n", type=int32_t),
        "n_ref": var_cls("n_ref", type=ref_cls(int32_t)),
        "probe_make_slice": probe_make_slice,
    }

    def probe(expr):
        return adj._tile_type_probe(ast.parse(expr, mode="eval").body)

    def probe_group(expr):
        node = ast.parse(expr, mode="eval").body
        elts = node.elts if isinstance(node, ast.Tuple) else [node]
        return adj._tile_group_produces_view(elts)

    # Slice-valued, None, float, bool, nested-tuple, and invalid gather combinations must probe as None
    for expr in (
        "idx[s]",
        "idx[s_ref]",
        "idx[s_cls]",
        "idx[slice(0, 4, 1)]",
        "idx[probe_make_slice()]",
        "idx[1.5]",
        "idx[None]",
        "idx[True]",
        "t2[s]",
        "t2[s, :]",
        "t2[0, s]",
        "t2[(0, 1), 2]",
        "t2[idx4, 0]",
        "t2[0, idx4]",
        "t2[idx4, 0:4]",
        "t2[idx4, :n]",
        "t2[:n][0:1, idx4]",
        "t2[idx4, idx4]",
        "t2[idx_f]",
        "t2[t2]",
        "t2[idx[s]]",
    ):
        with test.subTest(unknown_expr=expr):
            test.assertIsNone(probe(expr))

    # Valid scalar, slice, approximate-slice, and 1D integer gather subscripts probe accurately
    test.assertIs(probe("idx[0]"), int32_t)
    test.assertIs(probe("idx[n]"), int32_t)
    test.assertIs(probe("idx[n_ref]"), int32_t)
    test.assertIs(probe("idx_ref[0]"), int32_t)
    test.assertIs(probe("t2[0, 1]"), int32_t)

    row_tile = probe("t2[0]")
    test.assertTrue(is_tile(row_tile))
    test.assertEqual(tuple(row_tile.shape), (8,))
    test.assertFalse(getattr(row_tile, "_tile_probe_approximate", False))

    sliced_tile = probe("idx[0:4]")
    test.assertTrue(is_tile(sliced_tile))
    test.assertEqual(tuple(sliced_tile.shape), (4,))
    test.assertFalse(getattr(sliced_tile, "_tile_probe_approximate", False))

    approx_tile = probe("idx[:n]")
    test.assertTrue(is_tile(approx_tile))
    test.assertEqual(tuple(approx_tile.shape), (1,))
    test.assertTrue(getattr(approx_tile, "_tile_probe_approximate", False))

    gather_row = probe("t2[idx4]")
    test.assertTrue(is_tile(gather_row))
    test.assertEqual(tuple(gather_row.shape), (4, 8))
    test.assertFalse(getattr(gather_row, "_tile_probe_approximate", False))

    gather_full = probe("t2[idx4, :]")
    test.assertTrue(is_tile(gather_full))
    test.assertEqual(tuple(gather_full.shape), (4, 8))

    gather_col = probe("t2[:, idx4]")
    test.assertTrue(is_tile(gather_col))
    test.assertEqual(tuple(gather_col.shape), (8, 4))

    gather_approx = probe("t2[idx_approx, :]")
    test.assertTrue(is_tile(gather_approx))
    test.assertEqual(tuple(gather_approx.shape), (1, 8))
    test.assertTrue(getattr(gather_approx, "_tile_probe_approximate", False))

    gather_approx_target = probe("t2[:n][:, idx4]")
    test.assertTrue(is_tile(gather_approx_target))
    test.assertEqual(tuple(gather_approx_target.shape), (1, 4))
    test.assertTrue(getattr(gather_approx_target, "_tile_probe_approximate", False))

    # Group classification: slice_t/tile/ast.Slice -> True, scalar -> False, unknown subscript -> None
    test.assertIs(adj._tile_group_produces_view([ast.Slice(None, None, None)]), True)
    test.assertIs(adj._tile_group_produces_view([adj.symbols["s"]]), True)
    test.assertIs(adj._tile_group_produces_view([adj.symbols["s_ref"]]), True)
    test.assertIs(adj._tile_group_produces_view([adj.symbols["idx4"]]), True)
    test.assertIs(adj._tile_group_produces_view([adj.symbols["n"]]), False)
    test.assertIs(probe_group("s"), True)
    test.assertIs(probe_group("s_ref"), True)
    test.assertIs(probe_group("s_cls"), True)
    test.assertIs(probe_group("slice(0, 4, 1)"), True)
    test.assertIs(probe_group("probe_make_slice()"), True)
    test.assertIs(probe_group("idx4"), True)
    test.assertIs(probe_group("idx_ref"), True)
    test.assertIs(probe_group("0"), False)
    test.assertIs(probe_group("n"), False)
    test.assertIs(probe_group("n_ref"), False)
    test.assertIs(probe_group("idx[0]"), False)
    test.assertIs(probe_group("idx[s]"), None)
    test.assertIs(probe_group("idx[s], 0"), None)
    test.assertIs(adj._tile_later_group_produces_view([[ast.parse("idx[s]", mode="eval").body]]), None)
    test.assertIs(adj._tile_later_group_produces_view([[ast.parse("s", mode="eval").body]]), True)
    test.assertIs(adj._tile_later_group_produces_view([[ast.parse("0", mode="eval").body]]), False)


@wp.kernel
def tile_view_explicit_slice_kernel(src: wp.array1d[float], dst: wp.array1d[float]):
    t = wp.tile_load(src, shape=(TILE_DIM,))
    wp.tile_store(dst, wp.tile_view(t, offset=(slice(0, -1, 1),)))


@wp.kernel
def tile_view_explicit_slice_neg_start_kernel(src: wp.array1d[float], dst: wp.array1d[float]):
    t = wp.tile_load(src, shape=(TILE_DIM,))
    wp.tile_store(dst, wp.tile_view(t, offset=(slice(-3, TILE_DIM, 1),)))


def test_tile_view_explicit_slice(test, device):
    """Normalize explicit slice offsets against the parent tile shape."""
    a = np.arange(TILE_DIM, dtype=np.float32)
    src = wp.array(a, dtype=float, device=device)

    dst = wp.zeros(TILE_DIM - 1, dtype=float, device=device)
    wp.launch_tiled(tile_view_explicit_slice_kernel, dim=[1], inputs=[src, dst], block_dim=32, device=device)
    assert_np_equal(dst.numpy(), a[0:-1], tol=1e-6)

    dst2 = wp.zeros(3, dtype=float, device=device)
    wp.launch_tiled(tile_view_explicit_slice_neg_start_kernel, dim=[1], inputs=[src, dst2], block_dim=32, device=device)
    assert_np_equal(dst2.numpy(), a[-3:], tol=1e-6)


@wp.kernel
def tile_row_assign_kernel(src: wp.array2d[float], row_src: wp.array1d[float], dst: wp.array2d[float]):
    t = wp.tile_load(src, shape=(TILE_M, TILE_N))
    r = wp.tile_load(row_src, shape=(TILE_N,))
    t[0] = r  # partial integer index assignment (fewer indices than the tile rank)
    wp.tile_store(dst, t)


def test_tile_row_assign(test, device):
    """Assign tile rows in place through partial integer indices."""
    rng = np.random.default_rng(42)
    src_np = rng.random((TILE_M, TILE_N), dtype=np.float32)
    row_np = rng.random(TILE_N, dtype=np.float32)

    src = wp.array(src_np, dtype=float, requires_grad=True, device=device)
    row = wp.array(row_np, dtype=float, requires_grad=True, device=device)
    dst = wp.zeros((TILE_M, TILE_N), dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(tile_row_assign_kernel, dim=[1], inputs=[src, row, dst], block_dim=32, device=device)

    expected = src_np.copy()
    expected[0] = row_np
    assert_np_equal(dst.numpy(), expected, tol=1e-6)

    adj_np = rng.random((TILE_M, TILE_N), dtype=np.float32)
    dst.grad = wp.array(adj_np, dtype=float, device=device)
    tape.backward()

    expected_src_grad = adj_np.copy()
    expected_src_grad[0] = 0.0  # row 0 is overwritten, so it contributes no gradient to src
    assert_np_equal(src.grad.numpy(), expected_src_grad, tol=1e-6)
    assert_np_equal(row.grad.numpy(), adj_np[0], tol=1e-6)


@wp.kernel
def tile_chain_int_element_kernel(src: wp.array2d[float], dst: wp.array1d[float]):
    t = wp.tile_load(src, shape=(5, 7))  # register tile
    dst[0] = t[3][4]  # chained integer subscripts collapse to a single element


def test_tile_chain_int_element(test, device):
    """Resolve chained integer tile indices without creating a view."""
    rng = np.random.default_rng(42)
    src_np = rng.random((5, 7), dtype=np.float32)
    src = wp.array(src_np, dtype=float, device=device)
    dst = wp.zeros(1, dtype=float, device=device)
    wp.launch_tiled(tile_chain_int_element_kernel, dim=[1], inputs=[src, dst], block_dim=32, device=device)
    assert_np_equal(dst.numpy(), src_np[3, 4:5], tol=1e-6)


def test_tile_view_offset_oob_rejected(test, device):
    """Reject out-of-bounds constant offsets in explicit tile views."""

    @wp.kernel(module="unique", enable_backward=False)
    def neg_kernel():
        t = wp.tile_ones(shape=(TILE_M, TILE_N), dtype=float)
        row = wp.tile_view(t, offset=(-1,))  # negative constant offset

    with test.assertRaisesRegex((RuntimeError, ValueError), r"out of bounds"):
        wp.launch_tiled(neg_kernel, dim=[1], inputs=[], block_dim=32, device=device)

    @wp.kernel(module="unique", enable_backward=False)
    def pos_kernel():
        t = wp.tile_ones(shape=(TILE_M, TILE_N), dtype=float)
        row = wp.tile_view(t, offset=(TILE_M,))  # one past the last valid row

    with test.assertRaisesRegex((RuntimeError, ValueError), r"out of bounds"):
        wp.launch_tiled(pos_kernel, dim=[1], inputs=[], block_dim=32, device=device)


def test_tile_view_runtime_slice_bound_rejected(test, device):
    """Reject runtime slice bounds whose tile-view shape cannot be inferred."""

    @wp.kernel(module="unique", enable_backward=False)
    def kernel_fn(n: int):
        t = wp.tile_ones(shape=(TILE_N,), dtype=float)
        v = wp.tile_view(t, offset=(slice(0, n, 1),))  # runtime stop bound

    with test.assertRaisesRegex((RuntimeError, ValueError), r"compile-time constant"):
        wp.launch_tiled(kernel_fn, dim=[1], inputs=[4], block_dim=32, device=device)


devices = get_test_devices()


class TestTileView(unittest.TestCase):
    pass


add_function_test(
    TestTileView,
    "test_tile_view_row_copy_forward_and_backward_cpu_blocks",
    test_tile_view_row_copy_forward_and_backward,
    devices=get_cpu_test_devices(),
    enable_cpu_blocks=True,
)
add_function_test(
    TestTileView,
    "test_tile_assign_2d_cpu_blocks",
    test_tile_assign_2d,
    devices=get_cpu_test_devices(),
    enable_cpu_blocks=True,
)
add_function_test(
    TestTileView,
    "test_tile_assign_broadcast_backward_cpu_blocks",
    test_tile_assign_broadcast_backward,
    devices=get_cpu_test_devices(),
    enable_cpu_blocks=True,
)
add_function_test(
    TestTileView,
    "test_tile_assign_broadcast_mixed_dtype_cpu_blocks",
    test_tile_assign_broadcast_mixed_dtype,
    devices=get_cpu_test_devices(),
    enable_cpu_blocks=True,
)
add_function_test(
    TestTileView,
    "test_tile_view_row_copy_forward_and_backward",
    test_tile_view_row_copy_forward_and_backward,
    devices=devices,
)
add_function_test(TestTileView, "test_tile_view_offset", test_tile_view_offset, devices=devices)
add_function_test(TestTileView, "test_tile_assign_1d", test_tile_assign_1d, devices=devices)
add_function_test(TestTileView, "test_tile_assign_2d", test_tile_assign_2d, devices=devices)
add_function_test(TestTileView, "test_tile_view_map_assign_column", test_tile_view_map_assign_column, devices=devices)
add_function_test(
    TestTileView,
    "test_tile_view_map_assign_column_backward",
    test_tile_view_map_assign_column_backward,
    devices=devices,
)
add_function_test(
    TestTileView,
    "test_tile_view_shared_assign_column_backward",
    test_tile_view_shared_assign_column_backward,
    devices=devices,
)
add_function_test(
    TestTileView,
    "test_tile_assign_broadcast_backward",
    test_tile_assign_broadcast_backward,
    devices=devices,
)
add_function_test(
    TestTileView,
    "test_tile_assign_broadcast_mixed_dtype",
    test_tile_assign_broadcast_mixed_dtype,
    devices=devices,
)
add_function_test(
    TestTileView,
    "test_tile_view_non_dense_store",
    test_tile_view_non_dense_store,
    devices=devices,
)
add_function_test(TestTileView, "test_tile_slice_rows", test_tile_slice_rows, devices=devices)
add_function_test(TestTileView, "test_tile_slice_cols", test_tile_slice_cols, devices=devices)
add_function_test(TestTileView, "test_tile_slice_strided", test_tile_slice_strided, devices=devices)
add_function_test(TestTileView, "test_tile_slice_reverse", test_tile_slice_reverse, devices=devices)
add_function_test(TestTileView, "test_tile_slice_row_collapse", test_tile_slice_row_collapse, devices=devices)
add_function_test(TestTileView, "test_tile_slice_assign", test_tile_slice_assign, devices=devices)
add_function_test(TestTileView, "test_tile_advanced_index", test_tile_advanced_index, devices=devices)
add_function_test(
    TestTileView, "test_tile_advanced_inline_index_chain", test_tile_advanced_inline_index_chain, devices=devices
)
add_function_test(
    TestTileView, "test_tile_advanced_index_duplicate_grad", test_tile_advanced_index_duplicate_grad, devices=devices
)
add_function_test(TestTileView, "test_tile_slice_assign_grad", test_tile_slice_assign_grad, devices=devices)
add_function_test(TestTileView, "test_tile_slice_neg_index", test_tile_slice_neg_index, devices=devices)
add_function_test(
    TestTileView, "test_tile_slice_neg_step_oob_start", test_tile_slice_neg_step_oob_start, devices=devices
)
add_function_test(
    TestTileView, "test_tile_slice_assign_shape_mismatch", test_tile_slice_assign_shape_mismatch, devices=devices
)
add_function_test(TestTileView, "test_tile_index_out_of_bounds", test_tile_index_out_of_bounds, devices=devices)
add_function_test(TestTileView, "test_tile_slice_empty_rejected", test_tile_slice_empty_rejected, devices=devices)
add_function_test(TestTileView, "test_tile_slice_neg_stop", test_tile_slice_neg_stop, devices=devices)
add_function_test(
    TestTileView, "test_tile_advanced_index_float_rejected", test_tile_advanced_index_float_rejected, devices=devices
)
add_function_test(
    TestTileView,
    "test_tile_advanced_index_non_full_slice_rejected",
    test_tile_advanced_index_non_full_slice_rejected,
    devices=devices,
)
add_function_test(
    TestTileView, "test_tile_slice_scalar_assign_rejected", test_tile_slice_scalar_assign_rejected, devices=devices
)
add_function_test(
    TestTileView, "test_tile_slice_augassign_rejected", test_tile_slice_augassign_rejected, devices=devices
)
add_function_test(TestTileView, "test_tile_row_augassign_rejected", test_tile_row_augassign_rejected, devices=devices)
add_function_test(TestTileView, "test_tile_slice_assign_overlap", test_tile_slice_assign_overlap, devices=devices)
add_function_test(
    TestTileView, "test_tile_slice_float_index_rejected", test_tile_slice_float_index_rejected, devices=devices
)
add_function_test(
    TestTileView, "test_tile_view_float_offset_rejected", test_tile_view_float_offset_rejected, devices=devices
)
add_function_test(
    TestTileView, "test_tile_reshape_strided_view_rejected", test_tile_reshape_strided_view_rejected, devices=devices
)
add_function_test(
    TestTileView, "test_tile_view_shape_with_slice_rejected", test_tile_view_shape_with_slice_rejected, devices=devices
)
add_function_test(
    TestTileView,
    "test_tile_slice_sentinel_bounds_empty_rejected",
    test_tile_slice_sentinel_bounds_empty_rejected,
    devices=devices,
)
add_function_test(TestTileView, "test_tile_runtime_ref_index", test_tile_runtime_ref_index, devices=devices)
add_function_test(TestTileView, "test_tile_runtime_neg_index", test_tile_runtime_neg_index, devices=devices)
add_function_test(TestTileView, "test_tile_gather_neg_index", test_tile_gather_neg_index, devices=devices)
add_function_test(TestTileView, "test_tile_chained_subscript", test_tile_chained_subscript, devices=devices)
add_function_test(
    TestTileView, "test_tile_chained_partial_int_subscript", test_tile_chained_partial_int_subscript, devices=devices
)
add_function_test(TestTileView, "test_tile_inline_index_expression", test_tile_inline_index_expression, devices=devices)
add_function_test(
    TestTileView, "test_tile_inline_user_function_index", test_tile_inline_user_function_index, devices=devices
)
add_function_test(
    TestTileView,
    "test_tile_chained_index_helper_deferred_static_eval_once",
    test_tile_chained_index_helper_deferred_static_eval_once,
    devices=devices,
)
add_function_test(
    TestTileView,
    "test_tile_chained_index_generic_and_callable_helpers",
    test_tile_chained_index_generic_and_callable_helpers,
    devices=devices,
)
add_function_test(
    TestTileView,
    "test_tile_chained_index_approximate_slice_helpers",
    test_tile_chained_index_approximate_slice_helpers,
    devices=devices,
)
add_function_test(
    TestTileView,
    "test_tile_chained_index_slice_value_helpers",
    test_tile_chained_index_slice_value_helpers,
    devices=devices,
)
add_function_test(
    TestTileView,
    "test_tile_subscript_type_probe_index_kinds",
    test_tile_subscript_type_probe_index_kinds,
    devices=None,
)
add_function_test(TestTileView, "test_tile_view_explicit_slice", test_tile_view_explicit_slice, devices=devices)
add_function_test(TestTileView, "test_tile_row_assign", test_tile_row_assign, devices=devices)
add_function_test(TestTileView, "test_tile_chain_int_element", test_tile_chain_int_element, devices=devices)
add_function_test(
    TestTileView, "test_tile_view_offset_oob_rejected", test_tile_view_offset_oob_rejected, devices=devices
)
add_function_test(
    TestTileView,
    "test_tile_view_runtime_slice_bound_rejected",
    test_tile_view_runtime_slice_bound_rejected,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
