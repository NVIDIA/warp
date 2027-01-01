# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the solver of the tiled block Cholesky example with and without batching."""

import unittest

import numpy as np

import warp as wp
from warp.examples.tile.example_tile_block_cholesky import BlockCholeskySolver
from warp.tests.unittest_utils import add_function_test, get_test_devices

wp.init()  # For wp._src.context.runtime.core.wp_is_mathdx_enabled()

BLOCK_SIZE = 16

# The solver works in single precision (machine epsilon 1.2e-7) and the test matrices
# ``M M^T + n I`` have a condition number of about 5, so relative errors of the factor
# and of the solution are expected around ``condition number * epsilon = 6e-7``.
# The tolerance leaves room for a different order of the floating-point operations
# on other devices.
REL_TOL = 1.0e-5


def create_spd_systems(rng, sizes, padded_n):
    """Create one random symmetric positive definite system per entry of ``sizes``.

    Returns:
        A tuple ``(A, b)`` of ``float32`` arrays with shapes ``(len(sizes), padded_n, padded_n)``
        and ``(len(sizes), padded_n, 1)``. System ``i`` occupies the leading ``sizes[i]`` rows
        and columns. The remaining entries hold random values that the solver must ignore.
    """
    batch_size = len(sizes)

    A = rng.standard_normal((batch_size, padded_n, padded_n)).astype(np.float32)
    b = rng.standard_normal((batch_size, padded_n, 1)).astype(np.float32)

    for i, n in enumerate(sizes):
        M = rng.standard_normal((n, n))
        A[i, :n, :n] = M @ M.T + n * np.eye(n)

    return A, b


def assert_system_solved(test, A, b, L, x, n):
    """Check the factor ``L`` and the solution ``x`` of one system with ``n`` equations against NumPy."""
    # Reference in double precision, computed from the same single-precision inputs
    A_ref = A[:n, :n].astype(np.float64)
    b_ref = b[:n, 0].astype(np.float64)
    L_ref = np.linalg.cholesky(A_ref)
    x_ref = np.linalg.solve(A_ref, b_ref)

    L = L[:n, :n]
    x = x[:n, 0]

    np.testing.assert_array_equal(np.triu(L, k=1), 0.0, err_msg="L is not lower triangular")
    np.testing.assert_allclose(L, L_ref, rtol=0.0, atol=REL_TOL * np.abs(L_ref).max())
    np.testing.assert_allclose(x, x_ref, rtol=0.0, atol=REL_TOL * np.abs(x_ref).max())

    residual = np.linalg.norm(b_ref - A_ref @ x) / np.linalg.norm(b_ref)
    test.assertLess(residual, REL_TOL)


def test_block_cholesky_single_system(test, device):
    """Solve one system through the API without a batch dimension."""
    n = 50  # not a multiple of the block size
    padded_n = 64
    rng = np.random.default_rng(42)
    A_np, b_np = create_spd_systems(rng, [n], padded_n)

    solver = BlockCholeskySolver(n, block_size=BLOCK_SIZE, device=device)
    test.assertEqual(solver.L.shape, (padded_n, padded_n))

    A_wp = wp.array(A_np[0], dtype=float, device=device)
    b_wp = wp.array(b_np[0], dtype=float, device=device)
    x_wp = wp.zeros_like(b_wp)

    solver.factorize(A_wp, n)
    solver.solve(b_wp, x_wp)

    assert_system_solved(test, A_np[0], b_np[0], solver.L.numpy(), x_wp.numpy(), n)


def test_block_cholesky_batch_uniform_size(test, device):
    """Solve a batch of systems that share one size."""
    n = 50  # not a multiple of the block size
    padded_n = 64
    batch_size = 3
    rng = np.random.default_rng(42)
    A_np, b_np = create_spd_systems(rng, [n] * batch_size, padded_n)

    solver = BlockCholeskySolver(n, block_size=BLOCK_SIZE, device=device, batch_size=batch_size)
    test.assertEqual(solver.L.shape, (batch_size, padded_n, padded_n))

    A_wp = wp.array(A_np, dtype=float, device=device)
    b_wp = wp.array(b_np, dtype=float, device=device)
    x_wp = wp.zeros_like(b_wp)

    # A single size applies to all systems of the batch
    solver.factorize(A_wp, n)
    solver.solve(b_wp, x_wp)

    L_np = solver.L.numpy()
    x_np = x_wp.numpy()
    for i in range(batch_size):
        assert_system_solved(test, A_np[i], b_np[i], L_np[i], x_np[i], n)


def test_block_cholesky_batch_mixed_sizes(test, device):
    """Solve systems of different sizes in one batch, including sizes that need padding."""
    sizes = [1, 15, 16, 17, 33, 48, 50, 64]
    max_n = max(sizes)
    rng = np.random.default_rng(42)
    A_np, b_np = create_spd_systems(rng, sizes, max_n)

    solver = BlockCholeskySolver(max_n, block_size=BLOCK_SIZE, device=device, batch_size=len(sizes))

    A_wp = wp.array(A_np, dtype=float, device=device)
    b_wp = wp.array(b_np, dtype=float, device=device)
    x_wp = wp.zeros_like(b_wp)

    solver.factorize(A_wp, sizes)
    solver.solve(b_wp, x_wp)

    L_np = solver.L.numpy()
    x_np = x_wp.numpy()
    for i, n in enumerate(sizes):
        assert_system_solved(test, A_np[i], b_np[i], L_np[i], x_np[i], n)


def test_block_cholesky_batch_matches_single_system(test, device):
    """Compare each system of a batch with the same system solved without batching.

    This also covers a batch that holds a single system.
    """
    max_n = 64
    rng = np.random.default_rng(42)
    solver = BlockCholeskySolver(max_n, block_size=BLOCK_SIZE, device=device)

    for sizes in ([50], [20, 64, 33]):
        A_np, b_np = create_spd_systems(rng, sizes, max_n)

        batched_solver = BlockCholeskySolver(max_n, block_size=BLOCK_SIZE, device=device, batch_size=len(sizes))

        A_wp = wp.array(A_np, dtype=float, device=device)
        b_wp = wp.array(b_np, dtype=float, device=device)
        x_wp = wp.zeros_like(b_wp)

        batched_solver.factorize(A_wp, sizes)
        batched_solver.solve(b_wp, x_wp)

        L_batched = batched_solver.L.numpy()
        x_batched = x_wp.numpy()

        for i, n in enumerate(sizes):
            A_single_wp = wp.array(A_np[i], dtype=float, device=device)
            b_single_wp = wp.array(b_np[i], dtype=float, device=device)
            x_single_wp = wp.zeros_like(b_single_wp)

            solver.factorize(A_single_wp, n)
            solver.solve(b_single_wp, x_single_wp)

            L_single = solver.L.numpy()[:n, :n]
            x_single = x_single_wp.numpy()[:n]
            np.testing.assert_allclose(L_batched[i, :n, :n], L_single, rtol=0.0, atol=REL_TOL * np.abs(L_single).max())
            np.testing.assert_allclose(x_batched[i, :n], x_single, rtol=0.0, atol=REL_TOL * np.abs(x_single).max())


def test_block_cholesky_batch_dynamic_sizes(test, device):
    """Change the sizes stored in a Warp array between solves without rebuilding the solver."""
    max_n = 64
    batch_size = 4
    rng = np.random.default_rng(42)

    solver = BlockCholeskySolver(max_n, block_size=BLOCK_SIZE, device=device, batch_size=batch_size)
    sizes_wp = wp.zeros(batch_size, dtype=int, device=device)

    for sizes in ([5, 40, 16, 64], [33, 1, 64, 20]):
        A_np, b_np = create_spd_systems(rng, sizes, max_n)

        A_wp = wp.array(A_np, dtype=float, device=device)
        b_wp = wp.array(b_np, dtype=float, device=device)
        x_wp = wp.zeros_like(b_wp)

        sizes_wp.assign(sizes)
        solver.factorize_dynamic(A_wp, sizes_wp)
        solver.solve(b_wp, x_wp)

        L_np = solver.L.numpy()
        x_np = x_wp.numpy()
        for i, n in enumerate(sizes):
            assert_system_solved(test, A_np[i], b_np[i], L_np[i], x_np[i], n)


def test_block_cholesky_batch_invalid_arguments(test, device):
    """Reject arguments that do not match the batch size of the solver."""
    n = 32
    batch_size = 2

    with test.assertRaisesRegex(ValueError, "batch_size must be positive"):
        BlockCholeskySolver(n, block_size=BLOCK_SIZE, device=device, batch_size=0)

    solver = BlockCholeskySolver(n, block_size=BLOCK_SIZE, device=device)
    batched_solver = BlockCholeskySolver(n, block_size=BLOCK_SIZE, device=device, batch_size=batch_size)

    A_single = wp.zeros((n, n), dtype=float, device=device)
    A_batch = wp.zeros((batch_size, n, n), dtype=float, device=device)
    b_single = wp.zeros((n, 1), dtype=float, device=device)
    b_batch = wp.zeros((batch_size, n, 1), dtype=float, device=device)

    # Arrays with the wrong number of dimensions
    with test.assertRaisesRegex(ValueError, "Matrix A must be 2-D"):
        solver.factorize(A_batch, n)
    with test.assertRaisesRegex(ValueError, "Matrix A must be 3-D"):
        batched_solver.factorize(A_single, n)
    with test.assertRaisesRegex(ValueError, "Matrix b must be 3-D"):
        batched_solver.solve(b_single, b_single)
    with test.assertRaisesRegex(ValueError, "Matrix result must be 3-D"):
        batched_solver.solve(b_batch, b_single)

    # Arrays with the wrong batch size
    with test.assertRaisesRegex(ValueError, "leading dimension of 2"):
        batched_solver.factorize(wp.zeros((3, n, n), dtype=float, device=device), n)

    # Sizes that do not match the batch size or the capacity of the solver
    with test.assertRaisesRegex(ValueError, "one entry per system"):
        batched_solver.factorize(A_batch, [n, n, n])
    with test.assertRaisesRegex(ValueError, "one entry per system"):
        batched_solver.factorize_dynamic(A_batch, wp.zeros(1, dtype=int, device=device))
    with test.assertRaisesRegex(ValueError, "Matrix A must be square"):
        batched_solver.factorize(wp.zeros((batch_size, n, n + 1), dtype=float, device=device), n)
    with test.assertRaisesRegex(ValueError, "must not exceed"):
        batched_solver.factorize(A_batch, [n, n + 1])
    with test.assertRaisesRegex(ValueError, "must be non-negative"):
        batched_solver.factorize(A_batch, [n, -1])

    # The largest system of the batch determines the required size of the arrays
    A_small = wp.zeros((batch_size, BLOCK_SIZE, BLOCK_SIZE), dtype=float, device=device)
    with test.assertRaisesRegex(ValueError, "Matrix A must be at least"):
        batched_solver.factorize(A_small, [BLOCK_SIZE, n])

    A_identity = wp.array(np.tile(np.eye(n), (batch_size, 1, 1)), dtype=float, device=device)
    b_small = wp.zeros((batch_size, BLOCK_SIZE, 1), dtype=float, device=device)
    b_two_columns = wp.zeros((batch_size, n, 2), dtype=float, device=device)
    batched_solver.factorize(A_identity, [BLOCK_SIZE, n])
    with test.assertRaisesRegex(ValueError, "Matrix b must be at least"):
        batched_solver.solve(b_small, b_batch)
    with test.assertRaisesRegex(ValueError, "Matrix result must be at least"):
        batched_solver.solve(b_batch, b_small)
    with test.assertRaisesRegex(ValueError, "Matrix b must be a column vector"):
        batched_solver.solve(b_two_columns, b_batch)
    with test.assertRaisesRegex(ValueError, "Matrix result must be a column vector"):
        batched_solver.solve(b_batch, b_two_columns)


def test_block_cholesky_rejected_factorize_keeps_state(test, device):
    """Solve with the previous factorization after ``factorize()`` rejects a matrix with the wrong batch shape."""
    n = 32
    rng = np.random.default_rng(42)

    # The rejected shapes are square in the last two dimensions, so only the batch shape is wrong
    for batch_size, rejected_shape in ((None, (2, n, n)), (2, (3, n, n))):
        with test.subTest(batch_size=batch_size):
            A_np, b_np = create_spd_systems(rng, [n] * (batch_size or 1), n)
            if batch_size is None:
                A_np, b_np = A_np[0], b_np[0]

            solver = BlockCholeskySolver(n, block_size=BLOCK_SIZE, device=device, batch_size=batch_size)
            b_wp = wp.array(b_np, dtype=float, device=device)
            x_wp = wp.zeros_like(b_wp)

            solver.factorize(wp.array(A_np, dtype=float, device=device), n)
            with test.assertRaisesRegex(ValueError, "Matrix A must be"):
                solver.factorize(wp.zeros(rejected_shape, dtype=float, device=device), BLOCK_SIZE)
            solver.solve(b_wp, x_wp)

            L_np = solver.L.numpy().reshape(-1, n, n)
            x_np = x_wp.numpy().reshape(-1, n, 1)
            for i in range(batch_size or 1):
                assert_system_solved(test, A_np.reshape(-1, n, n)[i], b_np.reshape(-1, n, 1)[i], L_np[i], x_np[i], n)


@unittest.skipUnless(
    not wp._src.context.runtime.core.wp_is_mathdx_enabled()
    or (
        wp._src.context.runtime.core.wp_is_mathdx_enabled()
        and wp._src.context.runtime.core.wp_cuda_toolkit_version() >= 12060
    ),
    "MathDx is not enabled or is enabled but CUDA toolkit version is less than 12.6",
)
class TestTileBlockCholesky(unittest.TestCase):
    pass


devices = get_test_devices()

add_function_test(
    TestTileBlockCholesky, "test_block_cholesky_single_system", test_block_cholesky_single_system, devices=devices
)
add_function_test(
    TestTileBlockCholesky,
    "test_block_cholesky_batch_uniform_size",
    test_block_cholesky_batch_uniform_size,
    devices=devices,
)
add_function_test(
    TestTileBlockCholesky,
    "test_block_cholesky_batch_mixed_sizes",
    test_block_cholesky_batch_mixed_sizes,
    devices=devices,
)
add_function_test(
    TestTileBlockCholesky,
    "test_block_cholesky_batch_matches_single_system",
    test_block_cholesky_batch_matches_single_system,
    devices=devices,
)
add_function_test(
    TestTileBlockCholesky,
    "test_block_cholesky_batch_dynamic_sizes",
    test_block_cholesky_batch_dynamic_sizes,
    devices=devices,
)
add_function_test(
    TestTileBlockCholesky,
    "test_block_cholesky_batch_invalid_arguments",
    test_block_cholesky_batch_invalid_arguments,
    devices=devices,
)
add_function_test(
    TestTileBlockCholesky,
    "test_block_cholesky_rejected_factorize_keeps_state",
    test_block_cholesky_rejected_factorize_keeps_state,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
