# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import inspect
import io
import itertools
import os
import tempfile
import unittest
import warnings

import numpy as np

import warp as wp
from warp._src import logger as _logger_module
from warp._src.optim.linear import (
    TiledDot,
    _create_segmented_tiled_dot_kernels,
    _run_solver_loop,
)
from warp.optim.linear import (
    CG,
    CR,
    GMRES,
    BiCGSTAB,
    LinearOperator,
    LinearSolverState,
    aslinearoperator,
    bicgstab,
    cg,
    cr,
    gmres,
    preconditioner,
)
from warp.sparse import bsr_from_triplets, bsr_identity, bsr_mv, bsr_set_from_triplets, bsr_zeros
from warp.tests.unittest_utils import *


def _dense_matrix(A):
    """Return ``A`` as a dense NumPy array, whether it is a dense Warp array or a BSR matrix."""
    if not hasattr(A, "offsets"):
        return A.numpy()
    rows, cols = A.block_shape
    dense = np.zeros(A.shape)
    offsets, columns = A.offsets.numpy(), A.columns.numpy()
    values = A.values.numpy().astype(np.float64).reshape(-1, rows, cols)
    for row in range(A.nrow):
        for slot in range(offsets[row], offsets[row + 1]):
            dense[row * rows : (row + 1) * rows, columns[slot] * cols : (columns[slot] + 1) * cols] = values[slot]
    return dense


def _check_linear_solve(test, A, b, func, *args, **kwargs):
    # test from zero
    x = wp.zeros_like(b)
    with wp.ScopedDevice(A.device):
        niter, err, atol = func(A, b, x, *args, use_graph=True, **kwargs)

    test.assertLessEqual(err, atol)

    # Test with capturable graph
    if A.device.is_cuda and wp.is_conditional_graph_supported():
        x.zero_()
        with wp.ScopedDevice(A.device):
            with wp.ScopedCapture() as capture:
                niter, err, atol = func(A, b, x, *args, use_graph=True, check_every=0, **kwargs)

            wp.capture_launch(capture.graph)

        niter = niter.numpy()[0]
        err = np.sqrt(err.numpy()[0])
        atol = np.sqrt(atol.numpy()[0])

        test.assertLessEqual(err, atol)

    # test with warm start
    with wp.ScopedDevice(A.device):
        niter_warm, err, atol = func(A, b, x, *args, use_graph=False, **kwargs)

    if isinstance(niter_warm, wp.array):
        niter_warm = niter_warm.numpy()[0]
        err = np.sqrt(err.numpy()[0])
        atol = np.sqrt(atol.numpy()[0])

    test.assertLessEqual(err, atol)

    if func in [cr, gmres]:
        # monotonic convergence
        test.assertLess(niter_warm, niter)

    # In CG and BiCGSTAB residual norm is evaluating from running residual
    # rather then being computed from scratch as Ax - b
    # This can lead to accumulated inaccuracies over iterations, esp in float32
    residual = _dense_matrix(A) @ x.numpy().ravel() - b.numpy().ravel()
    err_np = np.linalg.norm(residual)

    if getattr(A, "scalar_type", A.dtype) == wp.float64:
        test.assertLessEqual(err_np, 2.0 * atol)
    else:
        test.assertLessEqual(err_np, 32.0 * atol)


def _least_square_system(rng, n: int):
    C = rng.uniform(low=-100, high=100, size=(n, n))
    f = rng.uniform(low=-100, high=100, size=(n,))

    A = C @ C.T
    b = C @ f

    return A, b


def _make_spd_system(n: int, seed: int, dtype, device):
    rng = np.random.default_rng(seed)

    A, b = _least_square_system(rng, n)

    return wp.array(A, dtype=dtype, device=device), wp.array(b, dtype=dtype, device=device)


def _make_nonsymmetric_system(n: int, seed: int, dtype, device):
    rng = np.random.default_rng(seed)
    s = rng.uniform(low=0.1, high=10, size=(n,))

    A, b = _least_square_system(rng, n)
    A = A @ np.diag(s)

    return wp.array(A, dtype=dtype, device=device), wp.array(b, dtype=dtype, device=device)


def _make_indefinite_system(n: int, seed: int, dtype, device):
    rng = np.random.default_rng(seed)
    s = rng.uniform(low=0.1, high=10, size=(n,))

    A, b = _least_square_system(rng, n)
    A = A @ np.diag(s)

    return wp.array(A, dtype=dtype, device=device), wp.array(b, dtype=dtype, device=device)


def _make_identity_system(n: int, seed: int, dtype, device):
    rng = np.random.default_rng(seed)

    A = np.eye(n)
    b = rng.uniform(low=-1.0, high=1.0, size=(n,))

    return wp.array(A, dtype=dtype, device=device), wp.array(b, dtype=dtype, device=device)


def test_cg(test, device):
    A, b = _make_spd_system(n=64, seed=123, device=device, dtype=wp.float64)
    M = preconditioner(A, "diag")

    _check_linear_solve(test, A, b, cg, maxiter=1000)
    _check_linear_solve(test, A, b, cg, M=M, maxiter=1000)

    A, b = _make_spd_system(n=16, seed=321, device=device, dtype=wp.float32)
    M = preconditioner(A, "diag")

    _check_linear_solve(test, A, b, cg, maxiter=1000)
    _check_linear_solve(test, A, b, cg, M=M, maxiter=1000)

    A, b = _make_identity_system(n=5, seed=321, device=device, dtype=wp.float32)
    _check_linear_solve(test, A, b, cg, maxiter=30)


def test_conjugate_solver_restart(test, device):
    rng = np.random.default_rng(2027)
    C = rng.standard_normal((12, 12))
    A_np = C.T @ C + 4.0 * np.eye(12)
    b_np = rng.standard_normal(12)

    def make_callback(iterations):
        def callback(iteration, _residual, _tolerance):
            iterations.append(iteration)

        return callback

    with wp.ScopedDevice(device):
        A = wp.array(A_np, dtype=wp.float64, device=device)
        b = wp.array(b_np, dtype=wp.float64, device=device)
        M = preconditioner(A, "diag")

        for solver in (cg, cr):
            for preconditioner_op in (None, M):
                with test.subTest(solver=solver.__name__, preconditioned=preconditioner_op is not None):
                    callback_iterations = []

                    x = wp.zeros_like(b)
                    niter, err, atol = solver(
                        A,
                        b,
                        x,
                        tol=1.0e-10,
                        maxiter=120,
                        M=preconditioner_op,
                        callback=make_callback(callback_iterations),
                        check_every=1,
                        use_graph=True,
                        restart=3,
                    )

                    test.assertLessEqual(err, atol)
                    test.assertEqual(niter % 3, 0)
                    test.assertEqual(callback_iterations[0], 0)
                    test.assertEqual(callback_iterations[-1], niter)
                    test.assertTrue(all(iteration % 3 == 0 for iteration in callback_iterations))

                    true_residual = A_np @ x.numpy() - b_np
                    test.assertLessEqual(np.linalg.norm(true_residual), atol)


def _make_cg_restart_drift_system(batch_count):
    dof_count = 130
    chain_count = dof_count - 1
    edge_count = chain_count - 1
    mass = 3.0 / chain_count
    edge_weight = 0.18**2 / (3.0 / edge_count)

    A_single = mass * np.eye(dof_count)
    for edge in range(edge_count):
        A_single[edge, edge] += edge_weight
        A_single[edge + 1, edge + 1] += edge_weight
        A_single[edge, edge + 1] -= edge_weight
        A_single[edge + 1, edge] -= edge_weight

    fixed = np.arange(0, chain_count, 17)
    A_single[fixed, :] = 0.0
    A_single[:, fixed] = 0.0
    A_single[fixed, fixed] = 1.0

    A = np.kron(np.eye(batch_count), A_single).astype(np.float32)
    rng = np.random.default_rng(7301)
    initial = (0.1 * rng.standard_normal((batch_count, dof_count))).astype(np.float32)
    b = (mass * initial).astype(np.float32)
    initial[:, fixed] = 0.0
    b[:, fixed] = 0.0

    return A, b.reshape(-1), initial.reshape(-1)


def test_cg_restart_float32_drift(test, device):
    interval = 32
    tolerance = 1.0e-6

    for batch_count in (1, 3):
        A_np, b_np, initial_np = _make_cg_restart_drift_system(batch_count)
        dof_count = b_np.shape[0] // batch_count

        with wp.ScopedDevice(device):
            A = wp.array(A_np, dtype=wp.float32, device=device)
            b = wp.array(b_np, dtype=wp.float32, device=device)
            M = preconditioner(A, "diag")
            offsets = None if batch_count == 1 else _batch_offsets([dof_count] * batch_count, device)
            A_op = aslinearoperator(A, batch_offsets=offsets)

            for preconditioner_name, preconditioner_op in (("none", None), ("Jacobi", M)):
                x = wp.array(initial_np, dtype=wp.float32, device=device)
                niter, err, atol = cg(
                    A_op,
                    b,
                    x,
                    tol=tolerance,
                    atol=0.0,
                    maxiter=512,
                    M=preconditioner_op,
                    check_every=interval,
                    use_graph=True,
                    restart=interval,
                )

                test.assertLessEqual(err, atol)
                test.assertEqual(niter % interval, 0)
                test.assertLessEqual(niter, 512)

                x_np = x.numpy().astype(np.float64)
                for batch_index in range(batch_count):
                    start = batch_index * dof_count
                    end = start + dof_count
                    A_batch = A_np[start:end, start:end].astype(np.float64)
                    b_batch = b_np[start:end].astype(np.float64)
                    residual = A_batch @ x_np[start:end] - b_batch
                    target = tolerance * np.linalg.norm(b_batch)
                    test.assertLessEqual(
                        np.linalg.norm(residual),
                        target,
                        msg=(
                            f"{preconditioner_name} batch {batch_index} did not reach "
                            "the requested true-residual tolerance"
                        ),
                    )


def test_conjugate_solver_restart_validation(test, device):
    A, b = _make_identity_system(n=3, seed=123, dtype=wp.float64, device=device)
    x = wp.zeros_like(b)

    for solver, state_type in ((cg, CG), (cr, CR)):
        for value in (True, 1.5):
            with test.assertRaises(TypeError):
                solver(A, b, x, run=False, restart=value)

        for value in (0, -1):
            with test.assertRaises(ValueError):
                solver(A, b, x, run=False, restart=value)

        state = solver(A, b, x, run=False, restart=np.int64(2))
        test.assertIsInstance(state, state_type)

        x.zero_()
        niter, err, atol = solver(A, b, x, maxiter=0.5, check_every=1, restart=1)
        test.assertEqual(niter, 1)
        test.assertLessEqual(err, atol)


def test_conjugate_solver_restart_conditional_graph(test, device):
    if not wp.is_conditional_graph_supported():
        test.skipTest("conditional CUDA graphs are not supported")

    with wp.ScopedDevice(device):
        A = wp.array((2.0, 3.0, 4.0), dtype=wp.float32, device=device)
        b = wp.array((2.0, 6.0, 12.0), dtype=wp.float32, device=device)
        for solver in (cg, cr):
            with test.subTest(solver=solver.__name__):
                x = wp.zeros_like(b)
                state = solver(
                    A,
                    b,
                    x,
                    tol=1.0e-6,
                    maxiter=6,
                    check_every=0,
                    use_graph=True,
                    run=False,
                    restart=3,
                )

                state()
                x.zero_()

                with wp.ScopedCapture() as capture:
                    niter, residual_sq, tolerance_sq = state()

                x.zero_()
                wp.capture_launch(capture.graph)

                test.assertEqual(niter.numpy()[0], 3)
                test.assertLessEqual(residual_sq.numpy()[0], tolerance_sq.numpy()[0])
                np.testing.assert_allclose(x.numpy(), (1.0, 2.0, 3.0), rtol=1.0e-5, atol=1.0e-5)

                wp.capture_launch(capture.graph)
                test.assertEqual(niter.numpy()[0], 0)
                test.assertLessEqual(residual_sq.numpy()[0], tolerance_sq.numpy()[0])


def test_gmres_conditional_graph_cycle_iterations(test, device):
    if not wp.is_conditional_graph_supported():
        test.skipTest("conditional CUDA graphs are not supported")

    with wp.ScopedDevice(device):
        A = wp.array((2.0, 3.0, 4.0), dtype=wp.float32, device=device)
        b = wp.array((2.0, 6.0, 12.0), dtype=wp.float32, device=device)
        x = wp.zeros_like(b)
        state = gmres(
            A,
            b,
            x,
            tol=1.0e-6,
            restart=3,
            maxiter=6,
            check_every=0,
            use_graph=True,
            run=False,
        )

        state()
        x.zero_()

        with wp.ScopedCapture() as capture:
            niter, residual_sq, tolerance_sq = state()

        x.zero_()
        wp.capture_launch(capture.graph)

        test.assertEqual(niter.numpy()[0], 3)
        test.assertLessEqual(residual_sq.numpy()[0], tolerance_sq.numpy()[0])
        np.testing.assert_allclose(x.numpy(), (1.0, 2.0, 3.0), rtol=1.0e-5, atol=1.0e-5)

        wp.capture_launch(capture.graph)
        test.assertEqual(niter.numpy()[0], 0)
        test.assertLessEqual(residual_sq.numpy()[0], tolerance_sq.numpy()[0])


def test_batched_check_every_zero_checks_all_batches(test, device):
    if device.is_cuda and not wp.is_conditional_graph_supported():
        test.skipTest("conditional CUDA graphs are not supported")

    # Every batch but the last converges after one CG iteration. The last one has five
    # distinct eigenvalues and needs five, so the device-side check must cover it.
    batch_count = 40
    batch_size = 5
    diag_np = np.full((batch_count, batch_size), 2.0)
    diag_np[-1] = (1.0, 2.0, 3.0, 4.0, 5.0)
    diag = wp.array(diag_np.ravel(), dtype=wp.float64, device=device)
    b = wp.ones(batch_count * batch_size, dtype=wp.float64, device=device)
    offsets = _batch_offsets([batch_size] * batch_count, device)
    A = aslinearoperator(diag, batch_offsets=offsets, max_batch_length=batch_size)

    x = wp.zeros_like(b)
    host_iterations, _err, _atol = cg(A, b, x, tol=1.0e-10, maxiter=100, check_every=1, use_graph=False)

    x.zero_()
    iterations, residual_sq, tolerance_sq = cg(A, b, x, tol=1.0e-10, maxiter=100, check_every=0, use_graph=True)

    test.assertGreater(host_iterations, 1)
    test.assertEqual(iterations.numpy()[0], host_iterations)
    test.assertTrue(np.all(residual_sq.numpy() <= tolerance_sq.numpy()))
    np.testing.assert_allclose(x.numpy(), 1.0 / diag_np.ravel(), rtol=1.0e-8)


def test_cr(test, device):
    A, b = _make_spd_system(n=64, seed=123, device=device, dtype=wp.float64)
    M = preconditioner(A, "diag")

    _check_linear_solve(test, A, b, cr, maxiter=1000)
    _check_linear_solve(test, A, b, cr, M=M, maxiter=1000)

    A, b = _make_spd_system(n=16, seed=321, device=device, dtype=wp.float32)
    M = preconditioner(A, "diag")

    _check_linear_solve(test, A, b, cr, maxiter=1000)
    _check_linear_solve(test, A, b, cr, M=M, maxiter=1000)

    A, b = _make_identity_system(n=5, seed=321, device=device, dtype=wp.float32)
    _check_linear_solve(test, A, b, cr, maxiter=30)


def test_bicgstab(test, device):
    A, b = _make_nonsymmetric_system(n=64, seed=123, device=device, dtype=wp.float64)
    M = preconditioner(A, "diag")

    _check_linear_solve(test, A, b, bicgstab, maxiter=1000)
    _check_linear_solve(test, A, b, bicgstab, M=M, maxiter=1000)
    _check_linear_solve(test, A, b, bicgstab, M=M, maxiter=1000, is_left_preconditioner=True)

    A, b = _make_nonsymmetric_system(n=16, seed=321, device=device, dtype=wp.float32)
    M = preconditioner(A, "diag")

    _check_linear_solve(test, A, b, bicgstab, maxiter=1000)
    _check_linear_solve(test, A, b, bicgstab, M=M, maxiter=1000)
    _check_linear_solve(test, A, b, bicgstab, M=M, maxiter=1000, is_left_preconditioner=True)

    A, b = _make_indefinite_system(n=64, seed=121, device=device, dtype=wp.float64)
    M = preconditioner(A, "diag")

    _check_linear_solve(test, A, b, bicgstab, maxiter=1000)
    _check_linear_solve(test, A, b, bicgstab, M=M, maxiter=1000)
    _check_linear_solve(test, A, b, bicgstab, M=M, maxiter=1000, is_left_preconditioner=True)

    A, b = _make_identity_system(n=5, seed=321, device=device, dtype=wp.float32)
    _check_linear_solve(test, A, b, bicgstab, maxiter=30)


def test_gmres(test, device):
    A, b = _make_nonsymmetric_system(n=64, seed=456, device=device, dtype=wp.float64)
    M = preconditioner(A, "diag")

    _check_linear_solve(test, A, b, gmres, maxiter=1000, tol=1.0e-3)
    _check_linear_solve(test, A, b, gmres, M=M, maxiter=1000, tol=1.0e-5)
    _check_linear_solve(test, A, b, gmres, M=M, maxiter=1000, tol=1.0e-5, is_left_preconditioner=True)

    A, b = _make_nonsymmetric_system(n=64, seed=654, device=device, dtype=wp.float64)
    M = preconditioner(A, "diag")

    _check_linear_solve(test, A, b, gmres, maxiter=1000, tol=1.0e-3)
    _check_linear_solve(test, A, b, gmres, M=M, maxiter=1000, tol=1.0e-5)
    _check_linear_solve(test, A, b, gmres, M=M, maxiter=1000, tol=1.0e-5, is_left_preconditioner=True)

    A, b = _make_identity_system(n=5, seed=123, device=device, dtype=wp.float32)
    _check_linear_solve(test, A, b, gmres, maxiter=120)


def _batch_offsets(batch_sizes, device):
    offsets = np.concatenate([[0], np.cumsum(batch_sizes)]).astype(np.int32)
    return wp.array(offsets, dtype=int, device=device)


def test_batched_host_loop_per_batch_tolerance(test, device):
    r_norm_sq = wp.array([25.0, 4.0], dtype=wp.float32, device=device)
    atol_sq = wp.array([100.0, 1.0], dtype=wp.float32, device=device)
    next_r_norm_sq = wp.array([25.0, 0.25], dtype=wp.float32, device=device)
    cycle_count = 0

    def do_cycle():
        nonlocal cycle_count
        cycle_count += 1
        r_norm_sq.assign(next_r_norm_sq)

    niter, err, atol = _run_solver_loop(
        do_cycle=do_cycle,
        cycle_size=1,
        r_norm_sq=r_norm_sq,
        maxiter=3,
        atol_sq=atol_sq,
        callback=None,
        check_every=1,
        use_graph=False,
        device=r_norm_sq.device,
    )

    test.assertEqual(niter, 1)
    test.assertEqual(cycle_count, 1)
    test.assertLessEqual(err, atol)


def _check_batch_residuals(test, A_np_full, b_np_full, batch_sizes, x_full, tol, dtype):
    """Verify per-batch residuals match what _check_linear_solve uses."""
    scale = 32.0 if dtype == wp.float32 else 2.0
    x_np = x_full.numpy()
    offsets = np.concatenate([[0], np.cumsum(batch_sizes)])
    for i, (start, end) in enumerate(itertools.pairwise(offsets)):
        sl = slice(start, end)
        A_i = A_np_full[sl, sl].astype(np.float64)
        b_i = b_np_full[sl].astype(np.float64)
        res = np.linalg.norm(A_i @ x_np[sl].astype(np.float64) - b_i)
        atol_i = tol * np.linalg.norm(b_i)
        test.assertLessEqual(float(res), scale * atol_i, msg=f"batch {i}: residual {res:.2e} > {scale * atol_i:.2e}")


def _run_batched_spd_solver(test, device, solver, seed_base, dtype=wp.float32, batch_sizes=None, tol=1e-5):
    if batch_sizes is None:
        batch_sizes = [20] * 4
    rows = sum(batch_sizes)
    A_np_full = np.zeros((rows, rows), dtype=np.float64 if dtype == wp.float64 else np.float32)
    b_np_full = np.zeros(rows, dtype=A_np_full.dtype)

    for i, n in enumerate(batch_sizes):
        A_i, b_i = _make_spd_system(n, seed=seed_base + i, dtype=dtype, device="cpu")
        offset = sum(batch_sizes[:i])
        sl = slice(offset, offset + n)
        A_np_full[sl, sl] = A_i.numpy()
        b_np_full[sl] = b_i.numpy()

    A_full = wp.array(A_np_full, dtype=dtype, device=device)
    b_full = wp.array(b_np_full, dtype=dtype, device=device)
    x_full = wp.zeros_like(b_full)

    offsets = _batch_offsets(batch_sizes, device)
    A_op = aslinearoperator(A_full, batch_offsets=offsets, max_batch_length=max(batch_sizes))
    test.assertEqual(A_op.batch_count, len(batch_sizes))
    test.assertEqual(A_op.max_batch_length, max(batch_sizes))

    solver(A_op, b_full, x_full, tol=tol, maxiter=1000)

    _check_batch_residuals(test, A_np_full, b_np_full, batch_sizes, x_full, tol, dtype)


def test_batched_cg(test, device, dtype=wp.float32):
    _run_batched_spd_solver(test, device, cg, seed_base=0, dtype=dtype)


def test_batched_cr(test, device, dtype=wp.float32):
    _run_batched_spd_solver(test, device, cr, seed_base=100, dtype=dtype)


def test_batched_bicgstab(test, device, dtype=wp.float32):
    _run_batched_spd_solver(test, device, bicgstab, seed_base=200, dtype=dtype)


def test_batched_nonuniform(test, device, dtype=wp.float32):
    _run_batched_spd_solver(test, device, cg, seed_base=300, dtype=dtype, batch_sizes=[8, 15, 10, 12])


def test_batched_vector_offsets(test, device):
    diag = wp.array(((2.0, 2.0), (5.0, 5.0)), dtype=wp.vec2, device=device)
    b = wp.array(((2.0, 4.0), (10.0, 15.0)), dtype=wp.vec2, device=device)
    expected = np.array(((1.0, 2.0), (2.0, 3.0)), dtype=np.float32)

    offsets = _batch_offsets([2, 2], device)
    A = aslinearoperator(diag, batch_offsets=offsets, max_batch_length=2)

    for solver, kwargs in (
        (cg, {}),
        (cr, {}),
        (bicgstab, {}),
        (gmres, {"restart": 2}),
    ):
        x = wp.zeros_like(b)
        solver(A, b, x, tol=1.0e-7, maxiter=4, check_every=1, use_graph=False, **kwargs)
        np.testing.assert_allclose(x.numpy(), expected, rtol=1.0e-5, atol=1.0e-5)


def test_batched_inactive_tail(test, device):
    diag = wp.array([2.0, 3.0, 4.0, 5.0, 6.0], dtype=wp.float64, device=device)
    b = wp.array([2.0, 6.0, 12.0, 100.0, 200.0], dtype=wp.float64, device=device)
    initial = np.array([0.0, 0.0, 0.0, 7.0, 8.0], dtype=np.float64)
    expected = np.array([1.0, 2.0, 3.0, 7.0, 8.0], dtype=np.float64)

    # Keep an explicit one-batch layout: the batched reduction must not include
    # the inactive tail when only one subproblem is present.
    offsets = _batch_offsets([3], device)
    A = aslinearoperator(diag, batch_offsets=offsets, max_batch_length=3)

    for solver, kwargs in (
        (cg, {}),
        (cr, {}),
        (bicgstab, {}),
        (gmres, {"restart": 2}),
    ):
        x = wp.array(initial, device=device)
        niter, err, atol = solver(A, b, x, tol=1.0e-8, maxiter=20, check_every=1, **kwargs)

        test.assertGreater(niter, 1)
        test.assertLessEqual(err, atol)
        np.testing.assert_allclose(x.numpy(), expected, rtol=1.0e-7, atol=1.0e-7)


def test_batched_vector_inactive_tail(test, device):
    diag = wp.array(((2.0, 3.0), (4.0, 5.0), (6.0, 7.0)), dtype=wp.vec2d, device=device)
    b = wp.array(((2.0, 6.0), (12.0, 20.0), (100.0, 200.0)), dtype=wp.vec2d, device=device)
    initial = np.array(((0.0, 0.0), (0.0, 0.0), (7.0, 8.0)), dtype=np.float64)
    expected = np.array(((1.0, 2.0), (3.0, 4.0), (7.0, 8.0)), dtype=np.float64)

    offsets = _batch_offsets([2, 2], device)
    A = aslinearoperator(diag, batch_offsets=offsets, max_batch_length=2)

    for solver, kwargs in (
        (cg, {}),
        (cr, {}),
        (bicgstab, {}),
        (gmres, {"restart": 2}),
    ):
        x = wp.array(initial, dtype=wp.vec2d, device=device)
        _, err, atol = solver(A, b, x, tol=1.0e-8, maxiter=8, check_every=1, use_graph=False, **kwargs)
        test.assertLessEqual(err, atol)
        np.testing.assert_allclose(x.numpy(), expected, rtol=1.0e-7, atol=1.0e-7)


def test_batched_gmres_right_preconditioned_inactive_tail(test, device):
    A = aslinearoperator(
        wp.array(
            ((2.0, 0.0, 0.0), (0.0, 3.0, 0.0), (5.0, 0.0, 1.0)),
            dtype=wp.float64,
            device=device,
        ),
        batch_offsets=_batch_offsets([2], device),
        max_batch_length=2,
    )
    M = aslinearoperator(wp.array((1.0, 1.0, 1.0), dtype=wp.float64, device=device))
    b = wp.array((2.0, 6.0, 7.0), dtype=wp.float64, device=device)
    x = wp.array((0.0, 0.0, 7.0), dtype=wp.float64, device=device)

    _, err, atol = gmres(
        A,
        b,
        x,
        M=M,
        is_left_preconditioner=False,
        restart=2,
        maxiter=2,
        check_every=1,
        tol=1.0e-12,
        use_graph=True,
    )

    test.assertLessEqual(err, atol)
    np.testing.assert_allclose(x.numpy(), (1.0, 2.0, 7.0), rtol=1.0e-12, atol=1.0e-12)


def test_batched_dense_matvec_block_isolation(test, device):
    """Restrict batched dense matvec rows to their declared blocks so NaNs cannot leak."""
    for dtype, np_dtype in ((wp.float32, np.float32), (wp.float64, np.float64)):
        A_np = np.diag(np.array((2.0, 3.0, 4.0), dtype=np_dtype))
        A = wp.array(A_np, dtype=dtype, device=device)
        offsets = wp.array((0, 2, 3), dtype=int, device=device)

        for max_batch_length in (None, 2):
            op = aslinearoperator(A, batch_offsets=offsets, max_batch_length=max_batch_length)
            x = wp.array((1.0, 2.0, np.nan), dtype=dtype, device=device)
            y = wp.array((1.0, 1.0, 1.0), dtype=dtype, device=device)
            op.matvec(x, y, y, alpha=2.0, beta=3.0)
            out = y.numpy()
            np.testing.assert_allclose(out[:2], (7.0, 15.0), rtol=1.0e-6, atol=1.0e-6)
            test.assertTrue(np.isnan(out[2]))

        # Off-block entries in A (including NaNs) must not be read by active rows.
        A_dirty = A_np.copy()
        A_dirty[0, 2] = np.nan
        A_dirty[1, 2] = 99.0
        A_dirty[2, 0] = np.nan
        op_dirty = aslinearoperator(wp.array(A_dirty, dtype=dtype, device=device), batch_offsets=offsets)
        x_fin = wp.array((1.0, 2.0, 5.0), dtype=dtype, device=device)
        y_fin = wp.array((1.0, 1.0, 1.0), dtype=dtype, device=device)
        z = wp.zeros(3, dtype=dtype, device=device)
        op_dirty.matvec(x_fin, y_fin, z, alpha=2.0, beta=3.0)
        np.testing.assert_allclose(z.numpy(), (7.0, 15.0, 43.0), rtol=1.0e-6, atol=1.0e-6)

        # alpha=0 and beta=0 must skip reading x and y respectively.
        x_nan = wp.array((np.nan, np.nan, np.nan), dtype=dtype, device=device)
        op_dirty.matvec(x_nan, y_fin, z, alpha=0.0, beta=3.0)
        np.testing.assert_allclose(z.numpy(), (3.0, 3.0, 3.0), rtol=1.0e-6, atol=1.0e-6)
        op_dirty.matvec(x_fin, x_nan, z, alpha=2.0, beta=0.0)
        np.testing.assert_allclose(z.numpy(), (4.0, 12.0, 40.0), rtol=1.0e-6, atol=1.0e-6)
        op_dirty.matvec(x_nan, x_nan, z, alpha=0.0, beta=0.0)
        np.testing.assert_array_equal(z.numpy(), np.zeros(3, dtype=np_dtype))

    # Empty batches, leading/trailing inactive rows, and zero-batch layouts.
    A4 = wp.array(np.diag((2.0, 3.0, 4.0, 5.0)), dtype=wp.float64, device=device)
    x4 = wp.array((1.0, 2.0, np.nan, np.nan), dtype=wp.float64, device=device)
    y4 = wp.array((1.0, 1.0, 1.0, 77.0), dtype=wp.float64, device=device)
    op_empty_blocks = aslinearoperator(A4, batch_offsets=wp.array((0, 0, 2, 2, 3), dtype=int, device=device))
    op_empty_blocks.matvec(x4, y4, y4, alpha=2.0, beta=3.0)
    out4 = y4.numpy()
    np.testing.assert_allclose(out4[:2], (7.0, 15.0), rtol=1.0e-12, atol=1.0e-12)
    test.assertTrue(np.isnan(out4[2]))
    test.assertEqual(out4[3], 77.0)

    op_leading_trailing = aslinearoperator(A4, batch_offsets=wp.array((1, 3), dtype=int, device=device))
    x_mid = wp.array((np.nan, 2.0, 3.0, np.nan), dtype=wp.float64, device=device)
    y_mid = wp.array((11.0, 1.0, 1.0, 22.0), dtype=wp.float64, device=device)
    op_leading_trailing.matvec(x_mid, y_mid, y_mid, alpha=2.0, beta=3.0)
    np.testing.assert_allclose(y_mid.numpy(), (11.0, 15.0, 27.0, 22.0), rtol=1.0e-12, atol=1.0e-12)

    op_zero_batches = aslinearoperator(A4, batch_offsets=wp.array((0,), dtype=int, device=device))
    y_zero = wp.array((1.0, 2.0, 3.0, 4.0), dtype=wp.float64, device=device)
    op_zero_batches.matvec(x4, y_zero, y_zero, alpha=2.0, beta=3.0)
    np.testing.assert_array_equal(y_zero.numpy(), (1.0, 2.0, 3.0, 4.0))

    # Unbatched and batched rectangular dense matrices.
    A_rect_np = np.arange(1.0, 13.0, dtype=np.float64).reshape(3, 4)
    x_rect_np = np.array((1.0, 2.0, 3.0, 4.0), dtype=np.float64)
    y_rect_np = np.array((5.0, 6.0, 7.0), dtype=np.float64)
    z_rect = wp.zeros(3, dtype=wp.float64, device=device)
    aslinearoperator(wp.array(A_rect_np, dtype=wp.float64, device=device)).matvec(
        wp.array(x_rect_np, dtype=wp.float64, device=device),
        wp.array(y_rect_np, dtype=wp.float64, device=device),
        z_rect,
        alpha=2.0,
        beta=3.0,
    )
    np.testing.assert_allclose(z_rect.numpy(), 2.0 * (A_rect_np @ x_rect_np) + 3.0 * y_rect_np, rtol=1.0e-12)

    A_tall_np = np.array(
        ((2.0, 1.0, 99.0), (0.0, 3.0, 99.0), (99.0, 99.0, 4.0), (99.0, 99.0, 5.0)),
        dtype=np.float64,
    )
    op_tall = aslinearoperator(
        wp.array(A_tall_np, dtype=wp.float64, device=device),
        batch_offsets=wp.array((0, 2, 4), dtype=int, device=device),
    )
    z_tall = wp.zeros(4, dtype=wp.float64, device=device)
    op_tall.matvec(
        wp.array((1.0, 2.0, np.nan), dtype=wp.float64, device=device),
        wp.ones(4, dtype=wp.float64, device=device),
        z_tall,
        alpha=1.0,
        beta=0.0,
    )
    out_tall = z_tall.numpy()
    np.testing.assert_allclose(out_tall[:2], (4.0, 6.0), rtol=1.0e-12, atol=1.0e-12)
    test.assertTrue(np.all(np.isnan(out_tall[2:])))


def test_batched_dense_solver_nan_isolation(test, device):
    """Keep independent batched systems accurate when another system contains a NaN."""
    A_base = np.zeros((7, 7), dtype=np.float64)
    A_base[0:2, 0:2] = ((4.0, 1.0), (1.0, 3.0))
    A_base[2:4, 2:4] = ((5.0, -1.0), (-1.0, 2.0))
    A_base[4:6, 4:6] = ((6.0, 2.0), (2.0, 5.0))
    A_base[6, 6] = 1.0
    b_base = np.array((1.0, 2.0, 3.0, 4.0, 5.0, 6.0, np.nan), dtype=np.float64)
    expected_0 = np.linalg.solve(A_base[0:2, 0:2], b_base[0:2])
    expected_2 = np.linalg.solve(A_base[4:6, 4:6], b_base[4:6])
    offsets = _batch_offsets([2, 2, 2], device)

    for nan_target in ("x", "b", "A"):
        for solver, extra in ((cg, {}), (cr, {}), (bicgstab, {}), (gmres, {"restart": 2})):
            for check_every in (1, 0):
                with test.subTest(solver=solver.__name__, nan_target=nan_target, check_every=check_every):
                    A_np = A_base.copy()
                    b_np = b_base.copy()
                    x_np = np.array((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 42.0), dtype=np.float64)
                    if nan_target == "x":
                        x_np[2] = np.nan
                    elif nan_target == "b":
                        b_np[2] = np.nan
                    else:
                        A_np[2, 2] = np.nan

                    A_wp = wp.array(A_np, dtype=wp.float64, device=device)
                    A_op = aslinearoperator(A_wp, batch_offsets=offsets, max_batch_length=2)
                    b_wp = wp.array(b_np, dtype=wp.float64, device=device)
                    x_wp = wp.array(x_np, dtype=wp.float64, device=device)
                    M = preconditioner(A_wp, "diag") if solver is cg and nan_target == "x" else None

                    solver(
                        A_op,
                        b_wp,
                        x_wp,
                        tol=1.0e-10,
                        maxiter=16,
                        M=M,
                        check_every=check_every,
                        use_graph=False,
                        **extra,
                    )

                    result = x_wp.numpy()
                    np.testing.assert_allclose(result[0:2], expected_0, rtol=1.0e-8, atol=1.0e-8)
                    np.testing.assert_allclose(result[4:6], expected_2, rtol=1.0e-8, atol=1.0e-8)
                    test.assertTrue(np.any(np.isnan(result[2:4])))
                    test.assertEqual(result[6], 42.0)


def test_tiled_dot_large_single_batch(test, device):
    length = 100_000
    active_length = length - 2
    values = np.ones(length, dtype=np.float32)
    values[active_length:] = 100.0

    a = wp.array(values, device=device)
    offsets = _batch_offsets([active_length], device)
    tiled_dot = TiledDot(length, wp.float32, device=device, batch_offsets=offsets)
    tiled_dot.compute(a, a)

    with wp.ScopedDevice(device):
        with wp.ScopedCapture(force_module_load=False) as capture:
            tiled_dot.compute(a, a)

        a.fill_(2.0)
        wp.capture_launch(capture.graph)

    test.assertEqual(tiled_dot.col().numpy()[0], 4 * active_length)


def test_tiled_dot_batched_tree(test, device):
    batch_sizes = [0, 1, 511, 512, 513, 65_537, 262_145]
    active_length = sum(batch_sizes)
    length = active_length + 17
    rng = np.random.default_rng(123)
    a_np = rng.standard_normal(length).astype(np.float32)
    b_np = rng.standard_normal(length).astype(np.float32)

    a = wp.array(a_np, device=device)
    b = wp.array(b_np, device=device)
    offsets = _batch_offsets(batch_sizes, device)
    batched_dot = TiledDot(
        length,
        wp.float32,
        device=device,
        batch_offsets=offsets,
        max_batch_length=max(batch_sizes),
    )
    level_batch_sizes = batch_sizes
    for level_offsets in batched_dot.segmented_offsets[1:]:
        level_batch_sizes = [
            max(1, (size + batched_dot.tile_size - 1) // batched_dot.tile_size) for size in level_batch_sizes
        ]
        expected_offsets = np.concatenate([[0], np.cumsum(level_batch_sizes)]).astype(np.int32)
        np.testing.assert_array_equal(level_offsets.numpy(), expected_offsets)

    batched_dot.compute(a, b)

    expected = np.empty(len(batch_sizes), dtype=np.float32)
    batch_offsets = np.concatenate([[0], np.cumsum(batch_sizes)])
    for batch, (start, end) in enumerate(itertools.pairwise(batch_offsets)):
        if start == end:
            expected[batch] = 0.0
            continue

        single_dot = TiledDot(end - start, wp.float32, device=device)
        single_dot.compute(a[start:end], b[start:end])
        expected[batch] = single_dot.col().numpy()[0]

    np.testing.assert_array_equal(batched_dot.col().numpy(), expected)

    with wp.ScopedDevice(device):
        with wp.ScopedCapture(force_module_load=False) as capture:
            batched_dot.compute(a, b)

        a.fill_(2.0)
        b.fill_(3.0)
        wp.capture_launch(capture.graph)

    np.testing.assert_array_equal(
        batched_dot.col().numpy(),
        6.0 * np.array(batch_sizes, dtype=np.float32),
    )


def test_tiled_dot_max_batch_length(test, device):
    batch_sizes = [20] * 64
    length = sum(batch_sizes)
    offsets = _batch_offsets(batch_sizes, device)
    a = wp.ones(length, dtype=wp.float32, device=device)

    bounded_dot = TiledDot(
        length,
        wp.float32,
        device=device,
        batch_offsets=offsets,
        max_batch_length=max(batch_sizes),
    )
    fallback_dot = TiledDot(length, wp.float32, device=device, batch_offsets=offsets)

    test.assertEqual(bounded_dot.rounds, 0)
    test.assertEqual(fallback_dot.rounds, 1)
    test.assertIsNotNone(bounded_dot.batch_dot_launch)
    test.assertIsNone(bounded_dot.segmented_dot_launch)
    np.testing.assert_array_equal(
        fallback_dot.segmented_offsets[1].numpy(),
        np.arange(len(batch_sizes) + 1, dtype=np.int32),
    )

    bounded_dot.compute(a, a)
    fallback_dot.compute(a, a)
    expected = np.full(len(batch_sizes), 20.0, dtype=np.float32)
    np.testing.assert_array_equal(bounded_dot.col().numpy(), expected)
    np.testing.assert_array_equal(fallback_dot.col().numpy(), expected)


def test_tiled_dot_plan_offsets_int_max(test, device):
    tile_size = 512
    input_offsets = wp.array([0, np.iinfo(np.int32).max], dtype=int, device=device)
    output_offsets = wp.empty_like(input_offsets)
    plan_offsets_kernel, _, _ = _create_segmented_tiled_dot_kernels(tile_size)

    wp.launch(
        plan_offsets_kernel,
        dim=tile_size,
        inputs=[input_offsets],
        outputs=[output_offsets],
        block_dim=tile_size,
        device=device,
    )

    np.testing.assert_array_equal(output_offsets.numpy(), (0, 4_194_304))


def test_tiled_dot_tile_size_one(test, device):
    length = 1000
    rng = np.random.default_rng(42)
    a_np = np.abs(rng.standard_normal(length)).astype(np.float32)
    b_np = np.abs(rng.standard_normal(length)).astype(np.float32)
    a = wp.array(a_np, device=device)
    b = wp.array(b_np, device=device)

    # One-element tiles can't shrink a reduction tree, so this must not loop forever
    tiled_dot = TiledDot(length, wp.float32, tile_size=1, device=device)
    tiled_dot.compute(a, b)

    expected = np.dot(a_np.astype(np.float64), b_np.astype(np.float64))
    np.testing.assert_allclose(tiled_dot.col().numpy(), (expected,), rtol=1.0e-6)


def test_tiled_dot_float32_accuracy(test, device):
    # Accumulating 2**20 positive float32 terms one by one drifts by about 4e-4 relative,
    # which is enough to perturb the convergence checks of float32 solves.
    length = 1 << 20
    rng = np.random.default_rng(7)
    values = np.abs(rng.standard_normal(length)).astype(np.float32)
    a = wp.array(values, device=device)
    expected = np.dot(values.astype(np.float64), values.astype(np.float64))

    single_dot = TiledDot(length, wp.float32, device=device)
    single_dot.compute(a, a)
    test.assertLess(abs(single_dot.col().numpy()[0] - expected) / expected, 1.0e-5)

    batched_dot = TiledDot(length, wp.float32, device=device, batch_offsets=_batch_offsets([length], device))
    batched_dot.compute(a, a)
    test.assertLess(abs(batched_dot.col().numpy()[0] - expected) / expected, 1.0e-5)


def _run_batched_gmres(test, device, dtype, batch_sizes, seed_base, tol, restart):
    rows = sum(batch_sizes)
    A_np_full = np.zeros((rows, rows), dtype=np.float64 if dtype == wp.float64 else np.float32)
    b_np_full = np.zeros(rows, dtype=A_np_full.dtype)

    for i, n in enumerate(batch_sizes):
        A_i, b_i = _make_nonsymmetric_system(n, seed=seed_base + i, dtype=dtype, device="cpu")
        offset = sum(batch_sizes[:i])
        sl = slice(offset, offset + n)
        A_np_full[sl, sl] = A_i.numpy()
        b_np_full[sl] = b_i.numpy()

    A_full = wp.array(A_np_full, dtype=dtype, device=device)
    b_full = wp.array(b_np_full, dtype=dtype, device=device)

    offsets = _batch_offsets(batch_sizes, device)
    A_op = aslinearoperator(A_full, batch_offsets=offsets, max_batch_length=max(batch_sizes))
    test.assertEqual(A_op.batch_count, len(batch_sizes))
    test.assertEqual(A_op.max_batch_length, max(batch_sizes))

    # Diagonal preconditioner (block-diagonal across the full system, so implicitly per-batch).
    M = preconditioner(A_full, "diag")

    # (description, kwargs) pairs — no precond, right precond, left precond
    cases = [
        ("none", {}),
        ("right", {"M": M}),
        ("left", {"M": M, "is_left_preconditioner": True}),
    ]
    for _label, kwargs in cases:
        x_full = wp.zeros_like(b_full)
        gmres(A_op, b_full, x_full, tol=tol, restart=restart, maxiter=1000, **kwargs)
        _check_batch_residuals(test, A_np_full, b_np_full, batch_sizes, x_full, tol, dtype)


def test_batched_gmres(test, device, dtype=wp.float32, batch_count=4, n=20):
    _run_batched_gmres(
        test,
        device,
        dtype,
        batch_sizes=[n] * batch_count,
        seed_base=456,
        tol=1e-3 if dtype == wp.float32 else 1e-5,
        restart=16,
    )


def test_batched_gmres_nonuniform(test, device, dtype=wp.float32):
    _run_batched_gmres(
        test,
        device,
        dtype,
        batch_sizes=[8, 15, 10, 12],
        seed_base=654,
        tol=1e-3 if dtype == wp.float32 else 1e-5,
        restart=16,
    )


def test_functor_reuse(test, device):
    """Reuse preallocated solver functors with compatible systems."""
    cases = [
        (cg, CG, _make_spd_system, 32, {"maxiter": 500, "restart": 32}),
        (cr, CR, _make_spd_system, 32, {"maxiter": 500, "restart": 32}),
        (bicgstab, BiCGSTAB, _make_nonsymmetric_system, 32, {"maxiter": 500}),
        (gmres, GMRES, _make_nonsymmetric_system, 16, {"tol": 1.0e-3, "restart": 16, "maxiter": 256}),
    ]
    with wp.ScopedDevice(device):
        for func, klass, make_system, n, kwargs in cases:
            A1, b1 = make_system(n=n, seed=11, dtype=wp.float64, device=device)
            x1 = wp.zeros_like(b1)
            state = func(A1, b1, x1, run=False, **kwargs)
            test.assertIsInstance(state, klass)

            # First run with the original system
            _niter, err, atol = state()
            test.assertLessEqual(err, atol)

            # Second run with a *different* but compatible system
            A2, b2 = make_system(n=n, seed=22, dtype=wp.float64, device=device)
            x2 = wp.zeros_like(b2)
            _niter2, err2, atol2 = state(A=A2, b=b2, x=x2)
            test.assertLessEqual(err2, atol2)

            # Residual check in numpy to confirm x2 really solves A2 x2 = b2
            residual = A2.numpy() @ x2.numpy() - b2.numpy()
            test.assertLessEqual(np.linalg.norm(residual), 2.0 * atol2)


def test_functor_iteration_buffer_reuse(test, device):
    A, b = _make_identity_system(n=5, seed=23, dtype=wp.float32, device=device)
    solver_cases = (
        (cg, {}),
        (cr, {}),
        (bicgstab, {}),
        (gmres, {"restart": 2}),
    )

    with wp.ScopedDevice(device):
        for func, kwargs in solver_cases:
            x = wp.zeros_like(b)
            state = func(
                A,
                b,
                x,
                maxiter=2,
                check_every=0,
                use_graph=False,
                run=False,
                **kwargs,
            )
            iteration_buffer = state._cur_iter_and_condition

            final_iteration, err, atol = state()
            test.assertEqual(final_iteration.ptr, iteration_buffer.ptr)
            expected_final_iteration = final_iteration.numpy()[0]
            test.assertLessEqual(err.numpy()[0], atol.numpy()[0])

            iteration_buffer.fill_(123)
            x.zero_()
            final_iteration, err, atol = state()
            test.assertEqual(final_iteration.ptr, iteration_buffer.ptr)
            test.assertEqual(final_iteration.numpy()[0], expected_final_iteration)
            test.assertLessEqual(err.numpy()[0], atol.numpy()[0])

            if A.device.is_cuda and wp.is_conditional_graph_supported():
                x.zero_()
                capture_state = func(
                    A,
                    b,
                    x,
                    maxiter=2,
                    check_every=0,
                    use_graph=True,
                    run=False,
                    **kwargs,
                )

                # Warm up the solver modules before the outer capture.
                capture_state()
                x.zero_()

                with wp.ScopedCapture(device=device, force_module_load=False) as capture:
                    final_iteration, err, atol = capture_state()

                wp.capture_launch(capture.graph)
                test.assertEqual(final_iteration.ptr, capture_state._cur_iter_and_condition.ptr)
                test.assertLessEqual(err.numpy()[0], atol.numpy()[0])


def _counting_diagonal_system(device):
    """Return ``(A, b, x, counts)`` for a 64-dof diagonal system with distinct eigenvalues.

    ``A`` is a :class:`LinearOperator` whose Python ``matvec`` increments ``counts["matvec"]``.
    A captured solve calls it only while recording; an eager solve calls it at least once per iteration.
    """
    n = 64
    diag = wp.array(np.arange(1.0, n + 1.0), dtype=wp.float64, device=device)
    diag_op = aslinearoperator(diag)
    counts = {"matvec": 0}

    def matvec(x, y, z, alpha, beta):
        counts["matvec"] += 1
        diag_op.matvec(x, y, z, alpha, beta)

    A = LinearOperator(diag_op.shape, diag_op.dtype, device, matvec=matvec)
    b = wp.ones(n, dtype=wp.float64, device=device)
    x = wp.zeros_like(b)
    return A, b, x, counts


def _solve_counting_matvec_calls(test, device, check_every, **kwargs):
    """Solve with CG and return how often ``matvec`` ran in Python, and the iteration count.

    A captured solve calls ``matvec`` a fixed number of times while recording, whatever the
    iteration count; an eager solve calls it at least once per iteration.
    """
    A, b, x, counts = _counting_diagonal_system(device)

    iterations, _err, _atol = cg(A, b, x, tol=1.0e-10, maxiter=200, check_every=check_every, **kwargs)
    if check_every == 0:
        iterations = int(iterations.numpy()[0])

    test.assertGreaterEqual(iterations, 10)
    np.testing.assert_allclose(x.numpy(), 1.0 / np.arange(1.0, b.shape[0] + 1.0), rtol=1.0e-6)
    return counts["matvec"], iterations


@contextlib.contextmanager
def _capture_warp_warnings():
    """Collect the Warp warnings printed inside the block, each followed by its source location.

    The logger prints each ``DeprecationWarning`` once per process, so its record of printed
    warnings starts empty here and is restored on exit.
    """
    saved_warnings_seen = _logger_module._warnings_seen.copy()
    saved_verbose_warnings = wp.config.verbose_warnings
    _logger_module._warnings_seen.clear()
    wp.config.verbose_warnings = True
    try:
        with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()) as stderr:
            warnings.simplefilter("always", DeprecationWarning)
            yield stderr
    finally:
        wp.config.verbose_warnings = saved_verbose_warnings
        _logger_module._warnings_seen.clear()
        _logger_module._warnings_seen.update(saved_warnings_seen)


def _check_use_cuda_graph_deprecated(test, solve, entry_point, x, counts):
    """Check that ``solve()`` warns once about ``use_cuda_graph``, at its own line, and forwards ``True``.

    ``solve`` must be a lambda written on one line that passes ``use_cuda_graph=True`` to
    ``entry_point``. It returns the solver's ``(iterations, residual, tolerance)``, a solver
    state, which is then run, or ``None`` when there is nothing to solve.
    """

    def run():
        result = solve()
        return result() if isinstance(result, LinearSolverState) else result

    x.zero_()
    counts["matvec"] = 0
    with _capture_warp_warnings() as stderr:
        result = run()
        output = stderr.getvalue()
        matvec_calls = counts["matvec"]
        run()
        repeat_output = stderr.getvalue()[len(output) :]

    test.assertEqual(output.count("Warp DeprecationWarning"), 1, output)
    test.assertIn(
        f"Warp DeprecationWarning: {entry_point}() argument `use_cuda_graph` is deprecated and will be removed in "
        "Warp 1.24. Use `use_graph` instead.",
        output,
    )
    # The warning points at the caller's line, not at a line inside the solver module
    test.assertIn(f"({__file__}:{solve.__code__.co_firstlineno})", output)
    # Each entry point warns once per process
    test.assertEqual(repeat_output, "")
    if result is not None:
        # True captures on CPU, so matvec only runs while recording, fewer times than there are iterations
        test.assertLess(matvec_calls, result[0])


def _check_use_graph_signature(test, entry_point, expected_parameters):
    signature = inspect.signature(entry_point)
    test.assertEqual(tuple(signature.parameters), expected_parameters)
    test.assertIs(signature.parameters["use_graph"].kind, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    test.assertIs(signature.parameters["use_graph"].default, None)
    test.assertIs(signature.parameters["use_cuda_graph"].kind, inspect.Parameter.KEYWORD_ONLY)
    # help() and inspect.signature() show the sentinel default as None
    test.assertEqual(repr(signature.parameters["use_cuda_graph"].default), "None")


class _StateWithoutSolver(LinearSolverState):
    """Minimal subclass, constructed the way a user-defined solver state would be."""

    def _allocate(self):
        pass


def test_use_graph_resolution(test, device):
    calls, iterations = _solve_counting_matvec_calls(test, device, check_every=10, use_graph=False)
    test.assertGreaterEqual(calls, iterations)

    calls, _iterations = _solve_counting_matvec_calls(test, device, check_every=10, use_graph=True)
    test.assertLessEqual(calls, 3)

    # The default captures on CUDA only
    calls, iterations = _solve_counting_matvec_calls(test, device, check_every=10)
    if device.is_cuda:
        test.assertLessEqual(calls, 3)
    else:
        test.assertGreaterEqual(calls, iterations)

    if device.is_cuda and not wp.is_conditional_graph_supported():
        return

    calls, iterations = _solve_counting_matvec_calls(test, device, check_every=0, use_graph=False)
    test.assertGreaterEqual(calls, iterations)

    calls, _iterations = _solve_counting_matvec_calls(test, device, check_every=0, use_graph=True)
    test.assertLessEqual(calls, 3)

    calls, iterations = _solve_counting_matvec_calls(test, device, check_every=0)
    if device.is_cuda:
        test.assertLessEqual(calls, 3)
    else:
        test.assertGreaterEqual(calls, iterations)


def _solve_with_host_matvec(test, device, check_every):
    n = 32
    rng = np.random.default_rng(11)
    C = rng.standard_normal((n, n))
    A_np = 4.0 * np.eye(n) + 0.01 * (C @ C.T) / n
    b_np = rng.standard_normal(n)

    def matvec(x, y, z, alpha, beta):
        # Host-side work that a graph capture would only run once, at record time
        result = alpha * (A_np @ x.numpy())
        if beta != 0.0:
            result += beta * y.numpy()
        z.numpy()[:] = result

    A = LinearOperator((n, n), wp.float64, device, matvec=matvec)
    b = wp.array(b_np, dtype=wp.float64, device=device)
    x = wp.zeros_like(b)
    cg(A, b, x, tol=1.0e-10, maxiter=100, check_every=check_every)

    np.testing.assert_allclose(x.numpy(), np.linalg.solve(A_np, b_np), rtol=1.0e-6)


def test_functor_preconditioner(test, device):
    """Toggle CG and CR preconditioners between solver calls."""
    with wp.ScopedDevice(device):
        A, b = _make_spd_system(n=32, seed=33, dtype=wp.float64, device=device)
        M = preconditioner(A, "diag")

        for func in (cg, cr):
            with test.subTest(solver=func.__name__):
                x = wp.zeros_like(b)
                state = func(A, b, x, maxiter=640, restart=32, run=False)

                # No preconditioner on first call
                _, err, atol = state()
                test.assertLessEqual(err, atol)

                # With preconditioner on second call
                x.zero_()
                _, err2, atol2 = state(M=M)
                test.assertLessEqual(err2, atol2)


def test_functor_compat_errors(test, device):
    with wp.ScopedDevice(device):
        A, b = _make_spd_system(n=32, seed=44, dtype=wp.float64, device=device)
        x = wp.zeros_like(b)
        state = cg(A, b, x, maxiter=100, run=False)

        # Wrong b shape
        b_bad = wp.zeros(64, dtype=wp.float64, device=device)
        with test.assertRaises(ValueError):
            state(b=b_bad)

        # Wrong dtype
        A_bad, b_bad = _make_spd_system(n=32, seed=44, dtype=wp.float32, device=device)
        x_bad = wp.zeros_like(b_bad)
        with test.assertRaises(ValueError):
            state(A=A_bad, b=b_bad, x=x_bad)

        # An explicit one-batch layout is not compatible with unbatched scratch.
        A_one_batch = aslinearoperator(A, batch_offsets=_batch_offsets([32], device))
        with test.assertRaisesRegex(ValueError, "batch_offsets"):
            state(A=A_one_batch)

        # Stateful batched solvers require fixed reduction-planning metadata.
        offsets = _batch_offsets([16, 16], device)
        A_batched = aslinearoperator(A, batch_offsets=offsets, max_batch_length=16)
        A_batched_bad = aslinearoperator(A, batch_offsets=offsets, max_batch_length=32)
        batched_state = cg(A_batched, b, x, maxiter=100, run=False)
        with test.assertRaisesRegex(ValueError, "max_batch_length"):
            batched_state(A=A_batched_bad)

        with test.assertRaisesRegex(ValueError, "requires batch_offsets"):
            aslinearoperator(A, max_batch_length=32)

        # BiCGSTAB requires M presence to match
        A2, b2 = _make_nonsymmetric_system(n=16, seed=45, dtype=wp.float64, device=device)
        x2 = wp.zeros_like(b2)
        M2 = preconditioner(A2, "diag")
        bic_state = bicgstab(A2, b2, x2, maxiter=100, run=False)  # M=None at construction
        with test.assertRaises(ValueError):
            bic_state(M=M2)


def _make_block_spd_system(num_blocks, block_size, seed, dtype, device, coupling=0.05):
    """Build a block-tridiagonal SPD BSR system.

    Diagonal blocks are individually SPD; off-diagonal coupling to neighboring blocks is small
    relative to the diagonal, so block-Jacobi is both a valid (SPD diagonal blocks) and effective
    (block-diagonally dominant) preconditioner.
    """
    rng = np.random.default_rng(seed)

    diag_blocks = []
    for _ in range(num_blocks):
        C = rng.uniform(low=-1.0, high=1.0, size=(block_size, block_size))
        diag_blocks.append(C @ C.T + block_size * np.eye(block_size))

    rows, cols, vals = [], [], []
    for i in range(num_blocks):
        rows.append(i)
        cols.append(i)
        vals.append(diag_blocks[i])
        if i + 1 < num_blocks:
            off = coupling * rng.uniform(low=-1.0, high=1.0, size=(block_size, block_size))
            rows.append(i)
            cols.append(i + 1)
            vals.append(off)
            rows.append(i + 1)
            cols.append(i)
            vals.append(off.T)

    rows_wp = wp.array(rows, dtype=int, device=device)
    cols_wp = wp.array(cols, dtype=int, device=device)
    vals_wp = wp.array(np.stack(vals), dtype=dtype, device=device)

    A = bsr_from_triplets(num_blocks, num_blocks, rows_wp, cols_wp, vals_wp)

    b_np = rng.uniform(low=-1.0, high=1.0, size=(num_blocks * block_size,))
    b = wp.array(b_np, dtype=dtype, device=device)

    return A, b, diag_blocks


# All ptype strings that build a block-Jacobi preconditioner.
_BLOCK_JACOBI_EXPLICIT_PTYPES = ("block_jacobi_direct", "block_jacobi_sequential", "block_jacobi_tile")


def test_block_jacobi_preconditioner_correctness(test, device):
    """Verify each block-Jacobi strategy's matvec matches a direct dense per-block solve.

    Uses a representative block size for each strategy.
    """
    for ptype, block_size in (
        ("block_jacobi_direct", 3),
        ("block_jacobi_sequential", 8),
        ("block_jacobi_tile", 16),
    ):
        A, _b, diag_blocks = _make_block_spd_system(
            num_blocks=6, block_size=block_size, seed=100 + block_size, dtype=wp.float32, device=device
        )
        M = preconditioner(A, ptype)

        x_np = np.random.default_rng(7).uniform(low=-1.0, high=1.0, size=(A.shape[0],)).astype(np.float32)
        x = wp.array(x_np, dtype=wp.float32, device=device)
        z = wp.zeros_like(x)

        M.matvec(x, z, z, alpha=1.0, beta=0.0)

        expected = np.concatenate(
            [np.linalg.solve(diag_blocks[i], x_np[i * block_size : (i + 1) * block_size]) for i in range(6)]
        )
        assert_np_equal(z.numpy(), expected, tol=1.0e-4)


def test_block_jacobi_preconditioner_convergence(test, device):
    """Verify every block-Jacobi strategy converges in no more iterations than "diag".

    Uses a block-diagonally-dominant system.
    """
    for ptype, block_size in (
        ("block_jacobi_direct", 4),
        ("block_jacobi_sequential", 8),
        ("block_jacobi_tile", 12),
    ):
        A, b, _diag_blocks = _make_block_spd_system(
            num_blocks=8, block_size=block_size, seed=99, dtype=wp.float64, device=device, coupling=0.2
        )

        x_diag = wp.zeros_like(b)
        niter_diag, _err, _atol = cg(A, b, x_diag, M=preconditioner(A, "diag"), maxiter=1000, use_graph=False)

        x_bj = wp.zeros_like(b)
        niter_bj, _err, _atol = cg(A, b, x_bj, M=preconditioner(A, ptype), maxiter=1000, use_graph=False)

        test.assertLessEqual(niter_bj, niter_diag, msg=ptype)

        residual = wp.clone(b)
        bsr_mv(A, x_bj, residual, alpha=1.0, beta=-1.0)
        test.assertLessEqual(np.linalg.norm(residual.numpy()), 1.0e-6 * np.linalg.norm(b.numpy()), msg=ptype)


def test_block_jacobi_preconditioner_scalar_fallback(test, device):
    """Verify 1x1-block (CSR) matrices fall back to scalar Jacobi, for every ptype string."""
    A, _b, _diag_blocks = _make_block_spd_system(num_blocks=16, block_size=1, seed=321, dtype=wp.float32, device=device)
    M_diag = preconditioner(A, "diag")

    x = wp.array(np.ones(16, dtype=np.float32), device=device)
    z_diag = wp.zeros_like(x)
    M_diag.matvec(x, z_diag, z_diag, alpha=1.0, beta=0.0)

    for ptype in _BLOCK_JACOBI_EXPLICIT_PTYPES:
        M_bj = preconditioner(A, ptype)
        z_bj = wp.zeros_like(x)
        M_bj.matvec(x, z_bj, z_bj, alpha=1.0, beta=0.0)
        assert_np_equal(z_bj.numpy(), z_diag.numpy(), tol=1.0e-6)


def test_block_jacobi_preconditioner_dtype_coverage(test, device):
    """Verify Jacobi, direct/sequential block Jacobi and FSAI support float16/32/64.

    They perform plain scalar arithmetic (no ``wp.tile_cholesky`` involved), so they support any
    floating scalar type, including ``float16``, in addition to ``float32``/``float64``.
    """
    for ptype, block_size in (("diag", 3), ("block_jacobi_direct", 3), ("block_jacobi_sequential", 8), ("fsai", 8)):
        for dtype in (wp.float16, wp.float32, wp.float64):
            A, _b, _diag_blocks = _make_block_spd_system(
                num_blocks=4, block_size=block_size, seed=55, dtype=dtype, device=device
            )
            M = preconditioner(A, ptype)
            x = wp.full(A.shape[0], 1.0, dtype=dtype, device=device)
            z = wp.zeros_like(x)
            M.matvec(x, z, z, alpha=1.0, beta=0.0)
            z_np = z.numpy().astype(np.float32)
            test.assertTrue(np.all(np.isfinite(z_np)), msg=f"{ptype}/{dtype}")


def test_block_jacobi_preconditioner_singular_block(test, device):
    """Verify singular/non-SPD blocks fall back to the identity instead of raising or NaN-ing.

    Covers a singular block for "block_jacobi_direct" and "block_jacobi_sequential", and a
    non-SPD block for "block_jacobi_sequential", per the documented zero-safe convention that
    mirrors scalar Jacobi.
    """
    mat33 = wp.types.matrix(shape=(3, 3), dtype=wp.float64)
    rows = wp.array(np.array([0, 1, 2], dtype=np.int32), dtype=int, device=device)
    cols = wp.array(np.array([0, 1, 2], dtype=np.int32), dtype=int, device=device)
    x = wp.array(np.arange(1, 10, dtype=np.float64), dtype=wp.float64, device=device)

    # A numerically singular (all-zero) block: both strategies fall back to identity.
    blocks_singular = np.stack([np.zeros((3, 3)), np.eye(3), np.eye(3)])
    A_singular = bsr_zeros(3, 3, mat33, device=device)
    bsr_set_from_triplets(A_singular, rows, cols, wp.array(blocks_singular, dtype=mat33, device=device))

    for ptype in ("block_jacobi_direct", "block_jacobi_sequential"):
        M = preconditioner(A_singular, ptype)
        z = wp.zeros_like(x)
        M.matvec(x, z, z, alpha=1.0, beta=0.0)
        z_np = z.numpy()
        test.assertTrue(np.all(np.isfinite(z_np)), msg=f"{ptype}: non-finite output on singular block")
        assert_np_equal(z_np, x.numpy(), tol=0.0)

    # A negative-definite (non-SPD, but non-singular) block: only "sequential" requires SPD
    # input, so it alone needs to fall back here.
    blocks_non_spd = np.stack([-np.eye(3), np.eye(3), np.eye(3)])
    A_non_spd = bsr_zeros(3, 3, mat33, device=device)
    bsr_set_from_triplets(A_non_spd, rows, cols, wp.array(blocks_non_spd, dtype=mat33, device=device))

    M = preconditioner(A_non_spd, "block_jacobi_sequential")
    z = wp.zeros_like(x)
    M.matvec(x, z, z, alpha=1.0, beta=0.0)
    z_np = z.numpy()
    test.assertTrue(np.all(np.isfinite(z_np)), msg="sequential: non-finite output on non-SPD block")
    assert_np_equal(z_np[:3], x.numpy()[:3], tol=0.0)


def test_block_jacobi_preconditioner_asymmetric_block(test, device):
    """Verify a non-symmetric block falls back to the identity under "sequential"/"tile".

    Both factorize only the lower triangle (LDL^T and Cholesky, respectively), so a non-symmetric
    block would otherwise be silently misfactorized as if its lower triangle were the whole
    (symmetric) matrix, producing a wrong but finite result instead of falling back.
    ``[[4, 1], [0.1, 3]]`` is invertible and would pass the pivot check either way, so it only
    exercises the symmetry check itself. "block_jacobi_direct" has no symmetry requirement and
    must still return the true block inverse for the same input.
    """
    mat22 = wp.types.matrix(shape=(2, 2), dtype=wp.float64)
    rows = wp.array(np.array([0], dtype=np.int32), dtype=int, device=device)
    cols = wp.array(np.array([0], dtype=np.int32), dtype=int, device=device)
    block = np.array([[4.0, 1.0], [0.1, 3.0]])
    A = bsr_zeros(1, 1, mat22, device=device)
    bsr_set_from_triplets(A, rows, cols, wp.array(block[None, ...], dtype=mat22, device=device))

    x = wp.array(np.array([1.0, 1.0]), dtype=wp.float64, device=device)

    for ptype in ("block_jacobi_sequential", "block_jacobi_tile"):
        z = wp.zeros_like(x)
        preconditioner(A, ptype).matvec(x, z, z, alpha=1.0, beta=0.0)
        assert_np_equal(z.numpy(), x.numpy(), tol=0.0)

    z_direct = wp.zeros_like(x)
    preconditioner(A, "block_jacobi_direct").matvec(x, z_direct, z_direct, alpha=1.0, beta=0.0)
    expected = np.linalg.solve(block, x.numpy())
    assert_np_equal(z_direct.numpy(), expected, tol=1.0e-10)


def test_block_jacobi_preconditioner_rank_deficient_block(test, device):
    """Verify a rank-deficient (but not exactly-zero) block falls back to the identity.

    ``[[1, 2], [2, 4]]`` is exactly rank-1: QR factorization leaves a tiny nonzero pivot on
    ``R``'s diagonal instead of an exact zero, which an exact-zero singularity check misses and
    then divides by.
    """
    mat22 = wp.types.matrix(shape=(2, 2), dtype=wp.float64)
    rows = wp.array(np.array([0], dtype=np.int32), dtype=int, device=device)
    cols = wp.array(np.array([0], dtype=np.int32), dtype=int, device=device)
    blocks = np.array([[[1.0, 2.0], [2.0, 4.0]]])

    for dtype in (wp.float16, wp.float32, wp.float64):
        mat22_t = wp.types.matrix(shape=(2, 2), dtype=dtype)
        A = bsr_zeros(1, 1, mat22_t, device=device)
        bsr_set_from_triplets(A, rows, cols, wp.array(blocks, dtype=mat22_t, device=device))

        x = wp.array(np.array([1.0, 1.0]), dtype=dtype, device=device)
        z = wp.zeros_like(x)
        preconditioner(A, "block_jacobi_direct").matvec(x, z, z, alpha=1.0, beta=0.0)
        z_np = z.numpy().astype(np.float64)
        test.assertTrue(
            np.all(np.isfinite(z_np)), msg=f"direct/{dtype.__name__}: non-finite output on rank-deficient block"
        )
        assert_np_equal(z_np, x.numpy().astype(np.float64), tol=0.0)


def test_block_jacobi_preconditioner_rank_deficient_ldlt_block(test, device):
    """Verify a rank-deficient (but not exactly non-positive) block falls back to the identity.

    Under "block_jacobi_sequential"'s LDL^T factorization: ``[[9, 21], [21, 49]]`` is exactly rank-1 (PSD, singular): LDL^T roundoff leaves a tiny
    positive residual pivot instead of an exact non-positive value, which a ``<= 0`` singularity
    check misses and then divides by.
    """
    mat22 = wp.types.matrix(shape=(2, 2), dtype=wp.float64)
    rows2 = wp.array(np.array([0], dtype=np.int32), dtype=int, device=device)
    cols2 = wp.array(np.array([0], dtype=np.int32), dtype=int, device=device)
    blocks2 = np.array([[[9.0, 21.0], [21.0, 49.0]]])

    for dtype in (wp.float16, wp.float32, wp.float64):
        mat22_t = wp.types.matrix(shape=(2, 2), dtype=dtype)
        A = bsr_zeros(1, 1, mat22_t, device=device)
        bsr_set_from_triplets(A, rows2, cols2, wp.array(blocks2, dtype=mat22_t, device=device))

        x = wp.array(np.array([1.0, 1.0]), dtype=dtype, device=device)
        z = wp.zeros_like(x)
        preconditioner(A, "block_jacobi_sequential").matvec(x, z, z, alpha=1.0, beta=0.0)
        z_np = z.numpy().astype(np.float64)
        test.assertTrue(
            np.all(np.isfinite(z_np)), msg=f"sequential/{dtype.__name__}: non-finite output on rank-1 block"
        )
        assert_np_equal(z_np, x.numpy().astype(np.float64), tol=0.0)

    # A size-7 rank-1 (outer product) block, to confirm the fix holds at a larger block size too.
    block_size = 7
    v = np.array([3.0, 7.0, 1.0, 2.0, 0.5, 4.0, 6.0])
    block7 = np.outer(v, v)
    mat7 = wp.types.matrix(shape=(block_size, block_size), dtype=wp.float32)
    rows7 = wp.array(np.array([0], dtype=np.int32), dtype=int, device=device)
    cols7 = wp.array(np.array([0], dtype=np.int32), dtype=int, device=device)
    A7 = bsr_zeros(1, 1, mat7, device=device)
    bsr_set_from_triplets(A7, rows7, cols7, wp.array(block7[None, ...], dtype=mat7, device=device))

    x7 = wp.array(np.ones(block_size), dtype=wp.float32, device=device)
    z7 = wp.zeros_like(x7)
    preconditioner(A7, "block_jacobi_sequential").matvec(x7, z7, z7, alpha=1.0, beta=0.0)
    z7_np = z7.numpy()
    test.assertTrue(np.all(np.isfinite(z7_np)), msg="sequential/size-7: non-finite output on rank-1 block")
    assert_np_equal(z7_np, x7.numpy(), tol=0.0)


def test_block_jacobi_preconditioner_well_conditioned_scaled_block(test, device):
    """Verify a well-conditioned but differently-scaled block is inverted, not mistaken for singular.

    A relative-pivot tolerance that isn't dtype-aware rejects invertible, merely differently
    scaled blocks as singular and silently falls back to the identity. The scale each dtype can
    resolve differs: float16's tolerance is already ~1 ulp, so ``diag(1, 1e-4)`` is genuinely
    below its noise floor and ``diag(1, 1e-2)`` is used there instead. Covers the QR
    ("direct") and LDL^T ("sequential") strategies, scalar Jacobi and FSAI.
    """
    rows = wp.array(np.array([0], dtype=np.int32), dtype=int, device=device)
    cols = wp.array(np.array([0], dtype=np.int32), dtype=int, device=device)

    for ptype in ("diag", "block_jacobi_direct", "block_jacobi_sequential", "fsai"):
        for dtype, scale in ((wp.float16, 1.0e-2), (wp.float32, 1.0e-4), (wp.float64, 1.0e-4)):
            block = np.array([[1.0, 0.0], [0.0, scale]])
            expected_inv = np.diag(1.0 / np.diag(block))
            mat22_t = wp.types.matrix(shape=(2, 2), dtype=dtype)
            A = bsr_zeros(1, 1, mat22_t, device=device)
            bsr_set_from_triplets(A, rows, cols, wp.array(block[None, ...], dtype=mat22_t, device=device))

            x = wp.array(np.array([1.0, 1.0]), dtype=dtype, device=device)
            z = wp.zeros_like(x)
            preconditioner(A, ptype).matvec(x, z, z, alpha=1.0, beta=0.0)
            z_np = z.numpy().astype(np.float64)

            expected = expected_inv @ np.array([1.0, 1.0])
            # atol scaled to the inverse's magnitude and the dtype's precision: float32 carries
            # ~7 decimal digits, so a few 1e-3 of absolute error at 1e4 is roundoff, not a bug.
            tol = {wp.float16: 1.0e-2, wp.float32: 1.0e-2, wp.float64: 1.0e-8}[dtype]
            np.testing.assert_allclose(
                z_np,
                expected,
                atol=tol,
                err_msg=f"{ptype}/{dtype.__name__}: a result of [1, 1] means the block was treated as singular",
            )


def test_block_jacobi_preconditioner_concurrent_streams(test, device):
    """Verify a preconditioner reused across concurrent CUDA streams never corrupts an output.

    Two priority streams apply the same preconditioner to different inputs with no host
    synchronization between the launches; reusing a preconditioner this way must not share
    mutable scratch state or corrupt either output. Covers all three explicit strategies.
    """
    num_blocks = 50_000
    block_size = 12
    num_values = num_blocks * block_size

    mat12f = wp.types.matrix(shape=(block_size, block_size), dtype=wp.float32)
    A = bsr_identity(num_blocks, block_type=mat12f, device=device)

    stream0 = wp.Stream(device, priority=0)
    stream1 = wp.Stream(device, priority=-1)

    for ptype in _BLOCK_JACOBI_EXPLICIT_PTYPES:
        M = preconditioner(A, ptype)

        x0 = wp.full(num_values, 1.0, dtype=wp.float32, device=device)
        x1 = wp.full(num_values, 2.0, dtype=wp.float32, device=device)
        z0 = wp.zeros_like(x0)
        z1 = wp.zeros_like(x1)

        # Warm up JIT compilation and complete setup work.
        M.matvec(x0, z0, z0, alpha=1.0, beta=0.0)
        wp.synchronize_device(device)

        for _ in range(20):
            # Zero each output on the same stream that will write it. Zeroing on the default
            # stream instead leaves the memset unordered against these launches: sync_enter=False
            # deliberately suppresses the wait on the previously current stream, so the memset is
            # free to land *after* the matvec and wipe the result. That failure shows up as an
            # entirely zero output rather than a corrupted one, and only intermittently.
            with wp.ScopedStream(stream0, sync_enter=False, sync_exit=False):
                z0.zero_()
                M.matvec(x0, z0, z0, alpha=1.0, beta=0.0)
            with wp.ScopedStream(stream1, sync_enter=False, sync_exit=False):
                z1.zero_()
                M.matvec(x1, z1, z1, alpha=1.0, beta=0.0)
            wp.synchronize_device(device)

            assert_np_equal(z0.numpy(), x0.numpy())
            assert_np_equal(z1.numpy(), x1.numpy())


def test_block_jacobi_preconditioner_errors(test, device):
    """Verify non-square matrices and blocks, non-BsrMatrix input, and bad ptypes are rejected."""
    A_dense, _b = _make_spd_system(n=16, seed=321, dtype=wp.float32, device=device)
    for ptype in _BLOCK_JACOBI_EXPLICIT_PTYPES:
        with test.assertRaises(ValueError):
            preconditioner(A_dense, ptype)

    mat23 = wp.types.matrix(shape=(2, 3), dtype=wp.float64)
    A_rect = bsr_zeros(3, 4, mat23, device=device)
    for ptype in _BLOCK_JACOBI_EXPLICIT_PTYPES:
        with test.assertRaises(ValueError):
            preconditioner(A_rect, ptype)

    # Square blocks but a rectangular matrix: bsr_get_diag() would return only
    # min(nrow, ncol) blocks, giving an operator too small for the system it preconditions.
    mat33 = wp.types.matrix(shape=(3, 3), dtype=wp.float64)
    A_rect_square_blocks = bsr_zeros(3, 5, mat33, device=device)
    for ptype in _BLOCK_JACOBI_EXPLICIT_PTYPES:
        with test.assertRaises(ValueError):
            preconditioner(A_rect_square_blocks, ptype)

    # Non-square blocks whose block-row/block-column counts happen to make the overall scalar
    # shape square (2x3 block grid of 3x2 blocks -> a 6x6 matrix). The rejection must be
    # attributed to the actual problem, non-square blocks, not to a "requires a square matrix"
    # message paired with a shape that is, in fact, square.
    mat32 = wp.types.matrix(shape=(3, 2), dtype=wp.float64)
    A_nonsquare_blocks_square_overall = bsr_zeros(2, 3, mat32, device=device)
    for ptype in _BLOCK_JACOBI_EXPLICIT_PTYPES:
        with test.assertRaisesRegex(ValueError, "square matrix blocks"):
            preconditioner(A_nonsquare_blocks_square_overall, ptype)

    with test.assertRaises(ValueError):
        preconditioner(A_dense, "block_jacobi_bogus_strategy")


def test_block_jacobi_direct_explicit_choice_honored_for_large_block_size(test, device):
    """Verify an explicit "block_jacobi_direct" is honored regardless of block size.

    Requesting "direct" by name is not second-guessed based on block size: it is the user's own
    informed choice and is used as asked, without a warning or a substituted strategy.
    """
    block_size = 10
    A, b, diag_blocks = _make_block_spd_system(
        num_blocks=4, block_size=block_size, seed=99, device=device, dtype=wp.float32
    )

    M_direct = preconditioner(A, "block_jacobi_direct")

    x_direct = wp.zeros_like(b)
    M_direct.matvec(b, x_direct, x_direct, alpha=1.0, beta=0.0)

    expected = np.concatenate(
        [np.linalg.solve(diag_blocks[i], b.numpy()[i * block_size : (i + 1) * block_size]) for i in range(4)]
    )
    assert_np_equal(x_direct.numpy(), expected, tol=1.0e-4)


def test_block_jacobi_direct_explicit_choice_honored_for_unsupported_dtype(test, device):
    """Verify explicit "block_jacobi_direct" works for a block size/dtype combo "tile" rejects.

    An explicit "block_jacobi_direct" is honored regardless of scalar type, including
    ``float16``, which "block_jacobi_tile" rejects outright -- and which "direct" documents
    support for.
    """
    block_size = 10
    A, b, _diag_blocks = _make_block_spd_system(
        num_blocks=4, block_size=block_size, seed=98, device=device, dtype=wp.float16
    )

    M_direct = preconditioner(A, "block_jacobi_direct")

    x_direct = wp.zeros_like(b)
    M_direct.matvec(b, x_direct, x_direct, alpha=1.0, beta=0.0)
    test.assertTrue(np.all(np.isfinite(x_direct.numpy().astype(np.float32))))

    with test.assertRaises(ValueError):
        preconditioner(A, "block_jacobi_tile")


def test_block_jacobi_preconditioner_unsupported_dtype(test, device):
    """Verify "block_jacobi_tile" fails fast on an unsupported scalar type.

    ``wp.tile_cholesky`` only supports ``float32``/``float64``, so explicitly requesting
    "block_jacobi_tile" for any other scalar type must raise a clear ``ValueError`` rather than
    a kernel-compile error. "direct"/"sequential" are scoped out of the dtype restriction; see
    :func:`test_block_jacobi_preconditioner_dtype_coverage`.
    """
    A, _b, _diag_blocks = _make_block_spd_system(num_blocks=4, block_size=16, seed=321, dtype=wp.float16, device=device)

    with test.assertRaises(ValueError):
        preconditioner(A, "block_jacobi_tile")


def test_float16_preconditioned_solvers(test, device):
    """Check CG and CR against true residuals with every half-compatible preconditioner."""
    A, b, _ = _make_block_spd_system(num_blocks=4, block_size=3, seed=55, dtype=wp.float16, device=device)
    n = A.shape[0]
    dense = np.zeros((n, n))
    offsets, columns, values = A.offsets.numpy(), A.columns.numpy(), A.values.numpy().astype(np.float64)
    for row in range(A.nrow):
        for slot in range(offsets[row], offsets[row + 1]):
            col = columns[slot]
            dense[3 * row : 3 * row + 3, 3 * col : 3 * col + 3] = values[slot]
    rhs = b.numpy().astype(np.float64)
    for ptype in ("diag", "block_jacobi_direct", "block_jacobi_sequential", "fsai"):
        M = preconditioner(A, ptype)
        for solver in (cg, cr):
            for vector_rhs in (False, True):
                b_view = b.reshape((-1, 3)).view(wp.vec3h) if vector_rhs else b
                x = wp.zeros_like(b_view)
                with wp.ScopedDevice(device):
                    iterations, error, tolerance = solver(A, b_view, x, M=M, tol=1e-2, maxiter=100)
                test.assertLess(iterations, 100)
                test.assertLessEqual(error, tolerance)
                residual = dense @ x.numpy().ravel().astype(np.float64) - rhs
                test.assertLess(np.linalg.norm(residual) / np.linalg.norm(rhs), 1.5e-2)


def test_fsai_preconditioned_solvers(test, device):
    """Solve block SPD systems with every Krylov solver and FSAI, including capturable solver loops."""
    for dtype in (wp.float32, wp.float64):
        A, b, _ = _make_block_spd_system(num_blocks=8, block_size=3, seed=77, dtype=dtype, device=device)
        M = preconditioner(A, "fsai")
        tol = 1.0e-5 if dtype == wp.float32 else 1.0e-10
        for solver in (cg, cr):
            _check_linear_solve(test, A, b, solver, M=M, maxiter=1000, tol=tol)
        for solver in (bicgstab, gmres):
            _check_linear_solve(test, A, b, solver, M=M, maxiter=1000, tol=tol)
            _check_linear_solve(test, A, b, solver, M=M, maxiter=1000, tol=tol, is_left_preconditioner=True)


def test_solver_capture_host_checks(test, device):
    """Reject host-side solver convergence checks during graph capture."""
    A_np = 2.2 * np.eye(8) - np.eye(8, k=1) - np.eye(8, k=-1)
    b_np = np.random.default_rng(2199).standard_normal(8)
    A = wp.array(A_np, dtype=wp.float64, device=device)
    b = wp.array(b_np, dtype=wp.float64, device=device)

    for solve in (cg, cr, bicgstab, gmres):
        for use_graph in (False, True):
            for mode in ("fresh", "reused"):
                with test.subTest(solver=solve.__name__, use_graph=use_graph, mode=mode):
                    x = wp.zeros_like(b)
                    kwargs = {"tol": 1.0e-10, "maxiter": 32, "use_graph": use_graph}
                    if solve is gmres:
                        kwargs["restart"] = 8
                    state = solve(A, b, x, run=False, **kwargs)

                    # Leave converged residuals in the state.
                    _, err, atol = state()
                    test.assertLessEqual(err, atol)
                    np.testing.assert_allclose(x.numpy(), np.linalg.solve(A_np, b_np), rtol=1.0e-8, atol=1.0e-8)
                    x.zero_()

                    with test.assertRaisesRegex(RuntimeError, "set check_every=0"):
                        with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
                            if mode == "fresh":
                                solve(A, b, x, **kwargs)
                            else:
                                state()

                    test.assertFalse(wp.get_device(device).is_capturing)
                    # A rejected solve must leave capture usable.
                    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
                        x.fill_(1.0)
                    wp.capture_launch(capture.graph)
                    np.testing.assert_array_equal(x.numpy(), np.ones(8))


def test_solver_capture_replay(test, device):
    """Replay captured and serialized solvers against updated right-hand sides."""
    A_np = 2.2 * np.eye(8) - np.eye(8, k=1) - np.eye(8, k=-1)
    b_np = np.random.default_rng(2199).standard_normal(8)
    A = wp.array(A_np, dtype=wp.float64, device=device)

    for solve in (cg, cr, bicgstab, gmres):
        for use_graph in (False, True):
            if wp.get_device(device).is_cuda and use_graph and not wp.is_conditional_graph_supported():
                continue
            for allocate in (False, True):
                with test.subTest(solver=solve.__name__, use_graph=use_graph, allocate=allocate):
                    b = wp.array(b_np, dtype=wp.float64, device=device)
                    x = wp.zeros_like(b)
                    kwargs = {
                        "tol": 1.0e-10,
                        "maxiter": 32,
                        "check_every": 0,
                        "use_graph": use_graph,
                    }
                    if solve is gmres:
                        kwargs["restart"] = 8
                    state = solve(A, b, x, run=False, **kwargs)
                    state()
                    expected_x = x.numpy().copy()
                    x.zero_()

                    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
                        if allocate:
                            solve(A, b, x, **kwargs)
                        else:
                            state()

                    for scale in (1.0, 2.0):
                        b.assign(scale * b_np)
                        x.zero_()
                        wp.capture_launch(capture.graph)
                        np.testing.assert_allclose(x.numpy(), scale * expected_x, rtol=1.0e-8, atol=1.0e-8)
                        np.testing.assert_allclose(
                            x.numpy(), np.linalg.solve(A_np, scale * b_np), rtol=1.0e-8, atol=1.0e-8
                        )

                    with tempfile.TemporaryDirectory() as tmpdir:
                        path = os.path.join(tmpdir, "solver")
                        wp.capture_save(capture.graph, path, inputs={"b": b}, outputs={"x": x})
                        loaded = wp.capture_load(path, device=device)
                        b.assign(3.0 * b_np)
                        x.zero_()
                        loaded.set_param("b", b)
                        loaded.set_param("x", x)
                        wp.capture_launch(loaded)
                        loaded.get_param("x", x)
                        np.testing.assert_allclose(x.numpy(), 3.0 * expected_x, rtol=1.0e-8, atol=1.0e-8)
                        np.testing.assert_allclose(
                            x.numpy(), np.linalg.solve(A_np, 3.0 * b_np), rtol=1.0e-8, atol=1.0e-8
                        )


class TestLinearSolvers(unittest.TestCase):
    def test_capturable_solvers_stop_on_cpu(self):
        """Check that solvers without host checks stop at convergence on CPU instead of running maxiter."""
        n = 64
        a = np.diag(np.linspace(1.0, 4.0, n)) + np.diag(np.full(n - 1, 0.3), 1) + np.diag(np.full(n - 1, 0.3), -1)
        rows, cols = np.nonzero(a)
        with wp.ScopedDevice("cpu"):
            A = bsr_from_triplets(
                n, n, wp.array(rows, dtype=int), wp.array(cols, dtype=int), wp.array(a[rows, cols], dtype=wp.float64)
            )
            b = wp.array(np.linspace(-1.0, 1.0, n), dtype=wp.float64)
            maxiter = 5000
            for func in (cg, cr, bicgstab, gmres):
                x = wp.zeros_like(b)
                niter, err_sq, atol_sq = func(A, b, x, tol=1e-10, maxiter=maxiter, check_every=0)
                niter = int(niter.numpy()[0])
                self.assertLess(niter, maxiter, func.__name__)
                self.assertLessEqual(err_sq.numpy()[0], atol_sq.numpy()[0], func.__name__)
                np.testing.assert_allclose(x.numpy(), np.linalg.solve(a, b.numpy()), rtol=1e-7, atol=1e-9)
                # Host-checked solves stop at a check boundary, so they never do fewer iterations.
                x.zero_()
                niter_checked, _, _ = func(A, b, x, tol=1e-10, maxiter=maxiter, check_every=1)
                self.assertLessEqual(niter, niter_checked, func.__name__)
                np.testing.assert_allclose(x.numpy(), np.linalg.solve(a, b.numpy()), rtol=1e-7, atol=1e-9)

    def test_capturable_solvers_replay_on_cpu(self):
        """Check that CPU graph replays of converged solvers without host checks redo the solve and stop early."""
        n = 64
        a = np.diag(np.linspace(1.0, 4.0, n)) + np.diag(np.full(n - 1, 0.3), 1) + np.diag(np.full(n - 1, 0.3), -1)
        rows, cols = np.nonzero(a)
        with wp.ScopedDevice("cpu"):
            A = bsr_from_triplets(
                n, n, wp.array(rows, dtype=int), wp.array(cols, dtype=int), wp.array(a[rows, cols], dtype=wp.float64)
            )
            b = wp.array(np.linspace(-1.0, 1.0, n), dtype=wp.float64)
            expected = np.linalg.solve(a, b.numpy())
            maxiter = 5000
            for func in (cg, cr, bicgstab, gmres):
                x = wp.zeros_like(b)
                solver = func(A, b, x, tol=1e-10, maxiter=maxiter, check_every=0, run=False)
                # Leave the solver's convergence flag cleared before capture, as after any completed solve.
                solver()
                x.zero_()
                with wp.ScopedCapture() as capture:
                    niter, err_sq, atol_sq = solver()
                x.zero_()
                wp.capture_launch(capture.graph)
                self.assertLess(int(niter.numpy()[0]), maxiter, func.__name__)
                self.assertLessEqual(err_sq.numpy()[0], atol_sq.numpy()[0], func.__name__)
                np.testing.assert_allclose(x.numpy(), expected, rtol=1e-7, atol=1e-9, err_msg=func.__name__)

    def test_host_matvec_default(self):
        # By default, CPU solves don't capture, so host-side operators keep working
        device = wp.get_device("cpu")
        _solve_with_host_matvec(self, device, check_every=10)
        _solve_with_host_matvec(self, device, check_every=0)

    def test_linear_operator_device_alias(self):
        """Resolve a device alias passed to ``LinearOperator`` to its ``wp.Device``."""
        device = wp.get_device()
        A = LinearOperator((4, 4), wp.float32, device.alias, matvec=lambda x, y, z, alpha, beta: None)
        self.assertIs(A.device, device)

    def test_use_graph_signatures(self):
        # use_graph takes use_cuda_graph's former position, so positional calls keep their meaning
        cg_parameters = ("A", "b", "x", "tol", "atol", "maxiter", "M", "callback", "check_every", "use_graph", "run")
        _check_use_graph_signature(self, cg, (*cg_parameters, "restart", "use_cuda_graph"))
        _check_use_graph_signature(self, cr, (*cg_parameters, "restart", "use_cuda_graph"))
        _check_use_graph_signature(
            self,
            bicgstab,
            (
                *("A", "b", "x", "tol", "atol", "maxiter", "M", "callback", "check_every", "use_graph"),
                *("is_left_preconditioner", "run", "use_cuda_graph"),
            ),
        )
        _check_use_graph_signature(
            self,
            gmres,
            (
                *("A", "b", "x", "tol", "atol", "restart", "maxiter", "M", "callback", "check_every", "use_graph"),
                *("is_left_preconditioner", "run", "use_cuda_graph"),
            ),
        )

        state_parameters = ("A", "b", "x", "tol", "atol", "maxiter", "M", "callback", "check_every", "use_graph")
        _check_use_graph_signature(self, LinearSolverState, (*state_parameters, "use_cuda_graph"))
        _check_use_graph_signature(self, CG, (*state_parameters, "restart", "use_cuda_graph"))
        _check_use_graph_signature(self, CR, (*state_parameters, "restart", "use_cuda_graph"))
        _check_use_graph_signature(self, BiCGSTAB, (*state_parameters, "is_left_preconditioner", "use_cuda_graph"))
        _check_use_graph_signature(
            self,
            GMRES,
            (
                *("A", "b", "x", "tol", "atol", "restart", "maxiter", "M", "callback", "check_every", "use_graph"),
                *("is_left_preconditioner", "use_cuda_graph"),
            ),
        )

    def test_use_graph_positional(self):
        device = wp.get_device("cpu")
        A, b, x, counts = _counting_diagonal_system(device)

        # True in use_graph's position captures on CPU: matvec runs only while recording
        iterations, _err, _atol = cg(A, b, x, None, None, 0, None, None, 10, True)
        self.assertLess(counts["matvec"], iterations)

        x.zero_()
        counts["matvec"] = 0
        iterations, _err, _atol = cr(A, b, x, None, None, 0, None, None, 10, True)
        self.assertLess(counts["matvec"], iterations)

        x.zero_()
        counts["matvec"] = 0
        iterations, _err, _atol = bicgstab(A, b, x, None, None, 0, None, None, 10, True)
        self.assertLess(counts["matvec"], iterations)

        x.zero_()
        counts["matvec"] = 0
        iterations, _err, _atol = gmres(A, b, x, None, None, 31, 0, None, None, 31, True)
        self.assertLess(counts["matvec"], iterations)

        # The arguments after use_graph keep their positions: run=False returns the state without solving
        counts["matvec"] = 0
        state = cg(A, b, x, None, None, 0, None, None, 10, True, False)
        self.assertIsInstance(state, CG)
        self.assertIs(state._use_graph, True)
        state = cr(A, b, x, None, None, 0, None, None, 10, True, False)
        self.assertIsInstance(state, CR)
        self.assertIs(state._use_graph, True)
        state = bicgstab(A, b, x, None, None, 0, None, None, 10, True, False, False)
        self.assertIsInstance(state, BiCGSTAB)
        self.assertIs(state._use_graph, True)
        state = gmres(A, b, x, None, None, 31, 0, None, None, 31, True, False, False)
        self.assertIsInstance(state, GMRES)
        self.assertIs(state._use_graph, True)
        self.assertEqual(counts["matvec"], 0)

    def test_use_cuda_graph_deprecated(self):
        device = wp.get_device("cpu")
        A, b, x, counts = _counting_diagonal_system(device)

        _check_use_cuda_graph_deprecated(self, lambda: cg(A, b, x, use_cuda_graph=True), "cg", x, counts)
        _check_use_cuda_graph_deprecated(self, lambda: cr(A, b, x, use_cuda_graph=True), "cr", x, counts)
        _check_use_cuda_graph_deprecated(self, lambda: bicgstab(A, b, x, use_cuda_graph=True), "bicgstab", x, counts)
        _check_use_cuda_graph_deprecated(self, lambda: gmres(A, b, x, use_cuda_graph=True), "gmres", x, counts)
        _check_use_cuda_graph_deprecated(self, lambda: CG(A, b, x, use_cuda_graph=True), "CG", x, counts)
        _check_use_cuda_graph_deprecated(self, lambda: CR(A, b, x, use_cuda_graph=True), "CR", x, counts)
        _check_use_cuda_graph_deprecated(self, lambda: BiCGSTAB(A, b, x, use_cuda_graph=True), "BiCGSTAB", x, counts)
        _check_use_cuda_graph_deprecated(self, lambda: GMRES(A, b, x, use_cuda_graph=True), "GMRES", x, counts)

        # A user subclass that passes the alias to LinearSolverState.__init__()
        states = []
        _check_use_cuda_graph_deprecated(
            self,
            lambda: states.append(_StateWithoutSolver(A, b, x, use_cuda_graph=True)),
            "_StateWithoutSolver",
            x,
            counts,
        )
        self.assertIs(states[0]._use_graph, True)

    def test_use_cuda_graph_explicit_none(self):
        device = wp.get_device("cpu")
        A, b, x, counts = _counting_diagonal_system(device)

        with _capture_warp_warnings() as stderr:
            iterations, _err, _atol = cg(A, b, x, use_cuda_graph=None)

        # An explicit None is still the deprecated name, and it keeps its meaning: no capture on CPU
        self.assertIn("cg() argument `use_cuda_graph` is deprecated", stderr.getvalue())
        self.assertGreaterEqual(counts["matvec"], iterations)

    def test_use_graph_none_defers_to_use_cuda_graph(self):
        device = wp.get_device("cpu")
        A, b, x, counts = _counting_diagonal_system(device)

        # An explicit use_graph=None can't be told apart from an omitted one, so use_cuda_graph=True applies
        _check_use_cuda_graph_deprecated(
            self, lambda: cg(A, b, x, use_graph=None, use_cuda_graph=True), "cg", x, counts
        )
        _check_use_cuda_graph_deprecated(
            self, lambda: CG(A, b, x, use_graph=None, use_cuda_graph=True), "CG", x, counts
        )

    def test_use_graph_does_not_warn(self):
        device = wp.get_device("cpu")
        A, b, x, _counts = _counting_diagonal_system(device)

        with _capture_warp_warnings() as stderr:
            cg(A, b, x, use_graph=True)
            CG(A, b, x, use_graph=True)()
            gmres(A, b, x, use_graph=False)

        self.assertEqual(stderr.getvalue(), "")

    def test_use_graph_and_use_cuda_graph_raises(self):
        device = wp.get_device("cpu")
        A, b, x, counts = _counting_diagonal_system(device)
        message = "Cannot specify both `use_graph` and `use_cuda_graph`"

        with _capture_warp_warnings() as stderr:
            with self.assertRaisesRegex(TypeError, message):
                cg(A, b, x, use_graph=True, use_cuda_graph=True)
            with self.assertRaisesRegex(TypeError, message):
                cr(A, b, x, use_graph=True, use_cuda_graph=True)
            with self.assertRaisesRegex(TypeError, message):
                bicgstab(A, b, x, use_graph=True, use_cuda_graph=True)
            with self.assertRaisesRegex(TypeError, message):
                gmres(A, b, x, use_graph=True, use_cuda_graph=True)
            with self.assertRaisesRegex(TypeError, message):
                CG(A, b, x, use_graph=True, use_cuda_graph=True)
            with self.assertRaisesRegex(TypeError, message):
                CR(A, b, x, use_graph=True, use_cuda_graph=True)
            with self.assertRaisesRegex(TypeError, message):
                BiCGSTAB(A, b, x, use_graph=True, use_cuda_graph=True)
            with self.assertRaisesRegex(TypeError, message):
                GMRES(A, b, x, use_graph=True, use_cuda_graph=True)
            with self.assertRaisesRegex(TypeError, message):
                _StateWithoutSolver(A, b, x, use_graph=True, use_cuda_graph=True)
            # An explicit use_cuda_graph=None is a real value, so it still conflicts with use_graph
            with self.assertRaisesRegex(TypeError, message):
                cg(A, b, x, use_graph=False, use_cuda_graph=None)

        # The conflict raises before warning, and before any solve
        self.assertEqual(stderr.getvalue(), "")
        self.assertEqual(counts["matvec"], 0)

    def test_unknown_keyword_raises(self):
        device = wp.get_device("cpu")
        A, b, x, _counts = _counting_diagonal_system(device)

        with self.assertRaises(TypeError):
            cg(A, b, x, use_graphs=True)
        with self.assertRaises(TypeError):
            CG(A, b, x, use_graphs=True)


devices = get_test_devices()
devices_with_graph_capture_allocation = get_test_devices_with_graph_capture_allocation()

add_function_test(
    TestLinearSolvers,
    "test_solver_capture_host_checks",
    test_solver_capture_host_checks,
    devices=devices_with_graph_capture_allocation,
)
add_function_test(
    TestLinearSolvers,
    "test_solver_capture_replay",
    test_solver_capture_replay,
    devices=devices_with_graph_capture_allocation,
)

add_function_test(TestLinearSolvers, "test_cg", test_cg, devices=devices_with_graph_capture_allocation)
add_function_test(TestLinearSolvers, "test_conjugate_solver_restart", test_conjugate_solver_restart, devices=devices)
add_function_test(
    TestLinearSolvers,
    "test_cg_restart_float32_drift",
    test_cg_restart_float32_drift,
    devices=devices,
)
add_function_test(
    TestLinearSolvers,
    "test_conjugate_solver_restart_validation",
    test_conjugate_solver_restart_validation,
    devices=[wp.get_device("cpu")],
)
add_function_test(
    TestLinearSolvers,
    "test_conjugate_solver_restart_conditional_graph",
    test_conjugate_solver_restart_conditional_graph,
    devices=get_cuda_test_devices_with_mempool(),
)
add_function_test(
    TestLinearSolvers,
    "test_gmres_conditional_graph_cycle_iterations",
    test_gmres_conditional_graph_cycle_iterations,
    devices=get_cuda_test_devices_with_mempool(),
)
add_function_test(
    TestLinearSolvers,
    "test_batched_check_every_zero_checks_all_batches",
    test_batched_check_every_zero_checks_all_batches,
    devices=devices,
)
add_function_test(TestLinearSolvers, "test_cr", test_cr, devices=devices_with_graph_capture_allocation)
add_function_test(TestLinearSolvers, "test_bicgstab", test_bicgstab, devices=devices_with_graph_capture_allocation)
add_function_test(TestLinearSolvers, "test_gmres", test_gmres, devices=devices_with_graph_capture_allocation)
add_function_test(
    TestLinearSolvers,
    "test_batched_host_loop_per_batch_tolerance",
    test_batched_host_loop_per_batch_tolerance,
    devices=devices,
)
add_function_test(TestLinearSolvers, "test_batched_cg_f32", test_batched_cg, devices=devices)
add_function_test(TestLinearSolvers, "test_batched_cg_f64", test_batched_cg, devices=devices, dtype=wp.float64)
add_function_test(TestLinearSolvers, "test_batched_cr_f32", test_batched_cr, devices=devices)
add_function_test(TestLinearSolvers, "test_batched_bicgstab_f32", test_batched_bicgstab, devices=devices)
add_function_test(TestLinearSolvers, "test_batched_gmres_f32", test_batched_gmres, devices=devices)
add_function_test(TestLinearSolvers, "test_batched_gmres_f64", test_batched_gmres, devices=devices, dtype=wp.float64)
add_function_test(TestLinearSolvers, "test_batched_gmres_nonuniform", test_batched_gmres_nonuniform, devices=devices)
add_function_test(TestLinearSolvers, "test_batched_nonuniform", test_batched_nonuniform, devices=devices)
add_function_test(TestLinearSolvers, "test_batched_vector_offsets", test_batched_vector_offsets, devices=devices)
add_function_test(TestLinearSolvers, "test_batched_inactive_tail", test_batched_inactive_tail, devices=devices)
add_function_test(
    TestLinearSolvers,
    "test_batched_vector_inactive_tail",
    test_batched_vector_inactive_tail,
    devices=devices,
)
add_function_test(
    TestLinearSolvers,
    "test_batched_gmres_right_preconditioned_inactive_tail",
    test_batched_gmres_right_preconditioned_inactive_tail,
    devices=devices,
)
add_function_test(
    TestLinearSolvers,
    "test_batched_dense_matvec_block_isolation",
    test_batched_dense_matvec_block_isolation,
    devices=devices,
)
add_function_test(
    TestLinearSolvers,
    "test_batched_dense_solver_nan_isolation",
    test_batched_dense_solver_nan_isolation,
    devices=devices,
)
add_function_test(
    TestLinearSolvers,
    "test_tiled_dot_large_single_batch",
    test_tiled_dot_large_single_batch,
    devices=devices,
)
add_function_test(
    TestLinearSolvers,
    "test_tiled_dot_batched_tree",
    test_tiled_dot_batched_tree,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestLinearSolvers,
    "test_tiled_dot_max_batch_length",
    test_tiled_dot_max_batch_length,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestLinearSolvers,
    "test_tiled_dot_plan_offsets_int_max",
    test_tiled_dot_plan_offsets_int_max,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestLinearSolvers,
    "test_tiled_dot_tile_size_one",
    test_tiled_dot_tile_size_one,
    devices=devices,
)
add_function_test(
    TestLinearSolvers,
    "test_tiled_dot_float32_accuracy",
    test_tiled_dot_float32_accuracy,
    devices=devices,
)
add_function_test(TestLinearSolvers, "test_functor_reuse", test_functor_reuse, devices=devices)
add_function_test(
    TestLinearSolvers,
    "test_functor_iteration_buffer_reuse",
    test_functor_iteration_buffer_reuse,
    devices=devices,
)
add_function_test(TestLinearSolvers, "test_use_graph_resolution", test_use_graph_resolution, devices=devices)
add_function_test(TestLinearSolvers, "test_functor_preconditioner", test_functor_preconditioner, devices=devices)
add_function_test(TestLinearSolvers, "test_functor_compat_errors", test_functor_compat_errors, devices=devices)
add_function_test(
    TestLinearSolvers,
    "test_block_jacobi_preconditioner_correctness",
    test_block_jacobi_preconditioner_correctness,
    devices=devices,
)
add_function_test(
    TestLinearSolvers,
    "test_block_jacobi_preconditioner_convergence",
    test_block_jacobi_preconditioner_convergence,
    devices=devices,
)
add_function_test(
    TestLinearSolvers,
    "test_block_jacobi_preconditioner_scalar_fallback",
    test_block_jacobi_preconditioner_scalar_fallback,
    devices=devices,
)
add_function_test(
    TestLinearSolvers,
    "test_block_jacobi_preconditioner_dtype_coverage",
    test_block_jacobi_preconditioner_dtype_coverage,
    devices=devices,
)
add_function_test(
    TestLinearSolvers,
    "test_block_jacobi_preconditioner_singular_block",
    test_block_jacobi_preconditioner_singular_block,
    devices=devices,
)
add_function_test(
    TestLinearSolvers,
    "test_block_jacobi_preconditioner_asymmetric_block",
    test_block_jacobi_preconditioner_asymmetric_block,
    devices=devices,
)
add_function_test(
    TestLinearSolvers,
    "test_block_jacobi_preconditioner_rank_deficient_block",
    test_block_jacobi_preconditioner_rank_deficient_block,
    devices=devices,
)
add_function_test(
    TestLinearSolvers,
    "test_block_jacobi_preconditioner_rank_deficient_ldlt_block",
    test_block_jacobi_preconditioner_rank_deficient_ldlt_block,
    devices=devices,
)
add_function_test(
    TestLinearSolvers,
    "test_block_jacobi_preconditioner_well_conditioned_scaled_block",
    test_block_jacobi_preconditioner_well_conditioned_scaled_block,
    devices=devices,
)
add_function_test(
    TestLinearSolvers,
    "test_block_jacobi_preconditioner_concurrent_streams",
    test_block_jacobi_preconditioner_concurrent_streams,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestLinearSolvers,
    "test_block_jacobi_preconditioner_errors",
    test_block_jacobi_preconditioner_errors,
    devices=devices,
)
add_function_test(
    TestLinearSolvers,
    "test_block_jacobi_preconditioner_unsupported_dtype",
    test_block_jacobi_preconditioner_unsupported_dtype,
    devices=devices,
)
add_function_test(
    TestLinearSolvers,
    "test_block_jacobi_direct_explicit_choice_honored_for_large_block_size",
    test_block_jacobi_direct_explicit_choice_honored_for_large_block_size,
    devices=devices,
)
add_function_test(
    TestLinearSolvers,
    "test_block_jacobi_direct_explicit_choice_honored_for_unsupported_dtype",
    test_block_jacobi_direct_explicit_choice_honored_for_unsupported_dtype,
    devices=devices,
)

add_function_test(
    TestLinearSolvers, "test_fsai_preconditioned_solvers", test_fsai_preconditioned_solvers, devices=devices
)
add_function_test(
    TestLinearSolvers, "test_float16_preconditioned_solvers", test_float16_preconditioned_solvers, devices=devices
)

if __name__ == "__main__":
    unittest.main(verbosity=2)
