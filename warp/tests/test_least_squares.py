# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of warp.optim.least_squares.

Problems over user arrays, the three Jacobian modes, bounds, constraints, index arrays, custom and
built-in manifolds, block / tile / thread execution, singular systems, in-kernel use, graphs and
budgets.
"""

import types
import unittest

import numpy as np

import warp as wp
import warp.optim.least_squares as ls
from warp._src.optim.least_squares import _codegen as ls_codegen
from warp._src.optim.least_squares import _layout as ls_layout
from warp._src.optim.least_squares import _losses as ls_losses
from warp._src.optim.least_squares import _minimizers as ls_minimizers
from warp.tests.unittest_utils import *

# ---------------------------------------------------------------------------------------------
# Problems


def block_solver() -> dict:
    """Return the linear-solver keyword for block execution on this build.

    Block execution solves with cuSolverDx by default; Warp builds without MathDx use the built-in
    Cholesky, so these tests run on every build.
    """
    return {} if ls.cusolverdx_available() else {"linear_solver": "cholesky"}


@wp.func
def exponential_residual(params: wp.vec2, t: float, y: float) -> float:
    return params[0] * wp.exp(params[1] * t) - y


@wp.func
def exponential_jacobian(params: wp.vec2, t: float, y: float) -> wp.vec2:
    e = wp.exp(params[1] * t)
    return wp.vec2(e, params[0] * t * e)


def exponential_data(n, samples, device):
    t = np.linspace(0.0, 1.0, samples, dtype=np.float32)
    a = 1.0 + 0.1 * np.arange(n, dtype=np.float32)
    b = -1.0 + 0.05 * np.arange(n, dtype=np.float32)
    y = a[:, None] * np.exp(b[:, None] * t[None, :])
    params = wp.array(np.tile([1.0, 0.0], (n, 1)).astype(np.float32), dtype=wp.vec2, device=device)
    return (
        params,
        wp.array(t[None, :], dtype=float, device=device),  # (1, K): shared sample times
        wp.array(y.astype(np.float32), dtype=float, device=device),  # (N, K)
        np.stack([a, b], axis=1),
    )


def test_jacobian_modes_agree(test, device):
    for jacobian in (exponential_jacobian, ls.Autodiff(), ls.Numeric(1e-3)):
        params, t, y, truth = exponential_data(16, 32, device)
        problem = ls.Problem()
        problem.add_factor(exponential_residual, ls.States(params), t, y, jacobian=jacobian)
        lm = ls.LevenbergMarquardt(problem, **block_solver())
        lm.solve()
        np.testing.assert_allclose(params.numpy(), truth, atol=1e-3)
        result = lm.result.numpy()
        test.assertTrue(np.all((result["termination"] >= 2) & (result["termination"] <= 5)))


def test_gauss_newton(test, device):
    params, t, y, truth = exponential_data(8, 32, device)
    problem = ls.Problem()
    problem.add_factor(exponential_residual, ls.States(params), t, y, jacobian=exponential_jacobian)
    ls.GaussNewton(problem, **block_solver()).solve()
    np.testing.assert_allclose(params.numpy(), truth, atol=1e-3)


@wp.func
def to_target(x: wp.vec3, target: wp.vec3) -> wp.vec3:
    return x - target


def test_storage_and_linear_solvers_agree(test, device):
    """Dense or accumulated normal equations, built-in or cuSolverDx Cholesky: the same answers."""
    variants = [("dense", "cholesky"), ("accumulate", "cholesky")]
    if ls.cusolverdx_available():
        variants += [("dense", "cusolverdx"), ("accumulate", "cusolverdx")]
    for storage, solver in variants:
        params, t, y, truth = exponential_data(16, 32, device)
        problem = ls.Problem()
        problem.add_factor(exponential_residual, ls.States(params), t, y)
        ls.LevenbergMarquardt(problem, jacobian_storage=storage, linear_solver=solver).solve()
        np.testing.assert_allclose(params.numpy(), truth, atol=1e-3, err_msg=f"{storage}, {solver}")

        prev, nxt = ls.chain(6, device=device)
        traj = wp.array(np.zeros((4, 6, 3), np.float32) + 0.1, dtype=wp.vec3, device=device)
        odometry = wp.array(np.tile([1.0, 0.0, 0.0], (4, 5, 1)).astype(np.float32), dtype=wp.vec3, device=device)
        x = ls.States(traj, ls.SE2)
        chain = ls.Problem()
        chain.add_factor(ls.factors.se2_between, x[prev], x[nxt], odometry)
        chain.add_factor(ls.factors.se2_prior, x[0], wp.vec3(0.0, 0.0, 0.0))
        ls.LevenbergMarquardt(chain, jacobian_storage=storage, linear_solver=solver).solve()
        np.testing.assert_allclose(traj.numpy()[:, :, 0], np.tile(np.arange(6.0), (4, 1)), atol=1e-4)


def test_augmented_lagrangian_accumulated(test, device):
    x = wp.array(np.tile([0.0, 0.0, 1.0], (8, 1)).astype(np.float32), dtype=wp.vec3, device=device)
    targets = wp.array(np.tile([2.0, 0.0, 2.0], (8, 1)).astype(np.float32), dtype=wp.vec3, device=device)
    states = ls.States(x)
    problem = ls.Problem()
    problem.add_factor(to_target, states, targets)
    problem.add_constraint(on_unit_sphere, states, kind="equality")
    ls.AugmentedLagrangian(problem, jacobian_storage="accumulate", constraint_tolerance=1e-5, **block_solver()).solve()
    np.testing.assert_allclose(x.numpy(), np.tile([0.5**0.5, 0.0, 0.5**0.5], (8, 1)), atol=1e-4)


def test_one_problem_per_thread(test, device):
    params, t, y, truth = exponential_data(64, 32, device)
    problem = ls.Problem()
    problem.add_factor(exponential_residual, ls.States(params), t, y)
    lm = ls.LevenbergMarquardt(problem, execution="thread")
    test.assertEqual(lm.block_dim, 1)
    lm.solve()
    np.testing.assert_allclose(params.numpy(), truth, atol=1e-3)


def test_box_bounds(test, device):
    n = 4
    x = wp.zeros(n, dtype=wp.vec3, device=device)
    targets = wp.array(np.full((n, 3), 2.0, np.float32), dtype=wp.vec3, device=device)
    upper = wp.vec3(1.0, 3.0, 0.5)
    problem = ls.Problem()
    problem.add_factor(to_target, ls.States(x, lower=-1.0, upper=upper), targets)
    ls.LevenbergMarquardt(problem, **block_solver()).solve()
    np.testing.assert_allclose(x.numpy(), np.tile([1.0, 2.0, 0.5], (n, 1)), atol=1e-5)


@wp.func
def on_unit_sphere(x: wp.vec3) -> float:
    return wp.dot(x, x) - 1.0


@wp.func
def above_plane(x: wp.vec3, height: float) -> float:
    return height - x[2]  # x[2] >= height


def test_augmented_lagrangian(test, device):
    rng = np.random.default_rng(1)
    n = 32
    targets_np = rng.normal(size=(n, 3)).astype(np.float32) * 2.0
    x = wp.array(np.tile([0.0, 0.0, 1.0], (n, 1)).astype(np.float32), dtype=wp.vec3, device=device)
    targets = wp.array(targets_np, dtype=wp.vec3, device=device)
    problem = ls.Problem()
    states = ls.States(x)
    problem.add_factor(to_target, states, targets)
    problem.add_constraint(on_unit_sphere, states, kind="equality")
    problem.add_constraint(above_plane, states, 0.2, kind="inequality")
    al = ls.AugmentedLagrangian(problem, constraint_tolerance=1e-5, **block_solver())
    al.solve()
    solution = x.numpy()
    np.testing.assert_allclose(np.linalg.norm(solution, axis=1), 1.0, atol=1e-4)
    test.assertTrue(np.all(solution[:, 2] >= 0.2 - 1e-4))
    # Where the target is above the plane, the answer is the target's direction.
    free = targets_np[:, 2] / np.linalg.norm(targets_np, axis=1) > 0.25
    expected = targets_np[free] / np.linalg.norm(targets_np[free], axis=1, keepdims=True)
    np.testing.assert_allclose(solution[free], expected, atol=1e-3)
    result = al.result.numpy()
    test.assertTrue(np.all(result["max_violation"] < 1e-4))


def test_constraints_need_augmented_lagrangian(test, device):
    x = wp.zeros(2, dtype=wp.vec3, device=device)
    problem = ls.Problem()
    problem.add_constraint(on_unit_sphere, ls.States(x))
    with test.assertRaisesRegex(ValueError, "AugmentedLagrangian"):
        ls.LevenbergMarquardt(problem, **block_solver())


def test_trajectory_index_arrays(test, device):
    """Pose-chain smoothing with index arrays.

    Rewriting the index arrays changes the structure without recompiling.
    """
    n, length = 8, 6
    truth = np.zeros((n, length, 3), np.float32)
    truth[:, :, 0] = np.arange(length)  # x moves by 1 per step, no rotation
    odometry = np.tile([1.0, 0.0, 0.0], (n, length - 1, 1)).astype(np.float32)
    traj = wp.array(truth + 0.1, dtype=wp.vec3, device=device)
    odo = wp.array(odometry, dtype=wp.vec3, device=device)
    prev, nxt = ls.chain(length, device=device)
    x = ls.States(traj, ls.SE2)
    problem = ls.Problem()
    problem.add_factor(ls.factors.se2_between, x[prev], x[nxt], odo)
    problem.add_factor(ls.factors.se2_prior, x[0], wp.vec3(0.0, 0.0, 0.0))
    lm = ls.LevenbergMarquardt(problem, **block_solver())
    lm.solve()
    np.testing.assert_allclose(traj.numpy(), truth, atol=1e-4)

    # Reverse the chain direction through the index arrays only: odometry now runs backwards.
    prev.assign(np.arange(1, length, dtype=np.int32)[None, :])
    nxt.assign(np.arange(0, length - 1, dtype=np.int32)[None, :])
    traj.assign(truth + 0.1)
    lm.solve(start_mode=ls.Start.FRESH)
    expected = truth.copy()
    expected[:, :, 0] = -np.arange(length)
    np.testing.assert_allclose(traj.numpy(), expected, atol=1e-4)


# Custom manifold: unit directions in R^3 (S²), stored as wp.vec3, with a 2-D tangent.
@wp.func
def s2_plus(x: wp.vec3, d: wp.vec2) -> wp.vec3:
    helper = wp.where(wp.abs(x[0]) < 0.9, wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0))
    b1 = wp.normalize(wp.cross(x, helper))
    b2 = wp.cross(x, b1)
    return wp.normalize(x + d[0] * b1 + d[1] * b2)


S2 = ls.Manifold(wp.vec3, 2, s2_plus, name="S2")


@wp.func
def direction_error(direction: wp.vec3, observed: wp.vec3) -> wp.vec3:
    return direction - observed


def test_custom_manifold(test, device):
    rng = np.random.default_rng(2)
    n, k = 16, 8
    truth = rng.normal(size=(n, 3)).astype(np.float32)
    truth /= np.linalg.norm(truth, axis=1, keepdims=True)
    noisy = truth[:, None, :] + 0.01 * rng.normal(size=(n, k, 3)).astype(np.float32)
    directions = wp.array(np.tile([0.0, 0.0, 1.0], (n, 1)).astype(np.float32), dtype=wp.vec3, device=device)
    observed = wp.array(noisy, dtype=wp.vec3, device=device)
    problem = ls.Problem()
    problem.add_factor(direction_error, ls.States(directions, S2), observed)
    ls.LevenbergMarquardt(problem, **block_solver()).solve()
    solution = directions.numpy()
    np.testing.assert_allclose(np.linalg.norm(solution, axis=1), 1.0, atol=1e-5)
    mean = noisy.mean(axis=1)
    np.testing.assert_allclose(solution, mean / np.linalg.norm(mean, axis=1, keepdims=True), atol=1e-4)


def test_minimize_in_user_kernel_and_graph(test, device):
    params, t, y, truth = exponential_data(8, 32, device)
    problem = ls.Problem()
    problem.add_factor(exponential_residual, ls.States(params), t, y, jacobian=exponential_jacobian)
    lm = ls.LevenbergMarquardt(problem, **block_solver())
    iterations = wp.zeros(8, dtype=int, device=device)

    @wp.kernel(enable_backward=False)
    def solve_and_report(args: lm.Args, iterations: wp.array(dtype=int)):
        i, lane = wp.tid()
        r = lm.minimize(args, i, 100, int(ls.Start.FRESH))
        if lane == 0:
            iterations[i] = r.iterations

    with wp.ScopedCapture(device=device) as capture:
        wp.launch_tiled(solve_and_report, dim=[8], inputs=[lm.args, iterations], block_dim=lm.block_dim, device=device)
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(params.numpy(), truth, atol=1e-3)
    test.assertTrue(np.all(iterations.numpy() > 0))

    # Options live in device memory: a replay sees an edited option without re-capture.
    params.assign(np.tile([1.0, 0.0], (8, 1)).astype(np.float32))
    lm.options.max_num_iterations = 1
    wp.capture_launch(capture.graph)
    test.assertTrue(np.all(iterations.numpy() == 1))


def test_budgeted_calls_continue(test, device):
    params, t, y, truth = exponential_data(4, 32, device)
    problem = ls.Problem()
    problem.add_factor(exponential_residual, ls.States(params), t, y, jacobian=exponential_jacobian)
    lm = ls.LevenbergMarquardt(problem, **block_solver())
    lm.solve(iteration_budget=1, start_mode=ls.Start.FRESH)
    test.assertTrue(np.all(lm.result.numpy()["termination"] == int(ls.Termination.NOT_DETERMINED)))
    for _ in range(50):
        lm.solve(iteration_budget=1, start_mode=ls.Start.CONTINUE)
    np.testing.assert_allclose(params.numpy(), truth, atol=1e-3)


def test_problem_mask(test, device):
    params, t, y, truth = exponential_data(4, 32, device)
    problem = ls.Problem()
    problem.add_factor(exponential_residual, ls.States(params), t, y, jacobian=exponential_jacobian)
    lm = ls.LevenbergMarquardt(problem, **block_solver())
    lm.solve(problem_mask=wp.array([1, 0, 1, 0], dtype=wp.int32, device=device))
    solution = params.numpy()
    np.testing.assert_allclose(solution[[0, 2]], truth[[0, 2]], atol=1e-3)
    np.testing.assert_allclose(solution[[1, 3]], [[1.0, 0.0], [1.0, 0.0]])


def test_tile_execution(test, device):
    """Several problems per block give the answer.

    Every tile size, a partly empty last block, accumulated normal equations, and a user kernel.
    """
    for tile_dim, storage in ((4, "dense"), (8, "accumulate"), (16, "dense"), (32, "dense")):
        params, t, y, truth = exponential_data(37, 32, device)
        problem = ls.Problem()
        problem.add_factor(exponential_residual, ls.States(params), t, y)
        lm = ls.LevenbergMarquardt(problem, execution="tile", tile_dim=tile_dim, jacobian_storage=storage)
        test.assertEqual(lm.problems_per_block, 32 // tile_dim)
        lm.solve()
        np.testing.assert_allclose(params.numpy(), truth, atol=1e-3, err_msg=f"tile_dim {tile_dim}")

    params, t, y, truth = exponential_data(19, 32, device)
    problem = ls.Problem()
    problem.add_factor(exponential_residual, ls.States(params), t, y, jacobian=exponential_jacobian)
    lm = ls.LevenbergMarquardt(problem, execution="tile", tile_dim=8, block_dim=64)
    iterations = wp.zeros(19, dtype=int, device=device)

    # Its own module: a module is compiled for one block_dim, and this one differs from the other
    # user kernels of this file.
    @wp.kernel(enable_backward=False, module="unique")
    def solve_in_tiles(args: lm.Args, iterations: wp.array(dtype=int)):
        block, lane = wp.tid()
        problem = block * wp.static(lm.problems_per_block) + lane // wp.static(lm.tile_dim)
        if problem < iterations.shape[0]:
            r = lm.minimize(args, problem, 100, int(ls.Start.FRESH))
            if lane % wp.static(lm.tile_dim) == 0:
                iterations[problem] = r.iterations

    blocks = (19 + lm.problems_per_block - 1) // lm.problems_per_block
    wp.launch_tiled(solve_in_tiles, dim=[blocks], inputs=[lm.args, iterations], block_dim=lm.block_dim, device=device)
    np.testing.assert_allclose(params.numpy(), truth, atol=1e-3)
    test.assertTrue(np.all(iterations.numpy() > 0))

    # Tiles of one block that run minimizers with different scratch layouts would overwrite each
    # other's scratch, so building such a module fails.
    small = ls.GaussNewton(problem, execution="tile", tile_dim=4, block_dim=64)

    @wp.kernel(enable_backward=False, module="unique")
    def mixed_tiles(fine: lm.Args, coarse: small.Args):
        block, lane = wp.tid()
        if lane < 32:
            lm.minimize(fine, block, 100, int(ls.Start.FRESH))
        else:
            small.minimize(coarse, block, 100, int(ls.Start.FRESH))

    with test.assertRaisesRegex(Exception, "one scratch layout"):
        wp.launch_tiled(mixed_tiles, dim=[1], inputs=[lm.args, small.args], block_dim=64, device=device)


@wp.func
def rank_deficient_residual(x: wp.vec4, t: float, y: float) -> float:
    return (x[0] + x[1]) * t + x[2] - y  # only a + b and c are observed; d is unused


def test_singular_systems(test, device):
    """A rank-deficient problem converges with no regularization at all.

    It has a gauge direction and an unobserved coordinate; the damped solve retries with a
    diagonal shift.
    """
    n = 4
    t = np.linspace(0.0, 1.0, 16, dtype=np.float32)
    y = (2.0 + np.arange(n, dtype=np.float32))[:, None] * t[None, :] - 1.0
    for minimizer, options in (
        (ls.GaussNewton, {"regularization": 0.0}),
        (ls.LevenbergMarquardt, {"min_diagonal": 0.0}),
    ):
        for execution in ("block", "thread"):
            x = wp.array(np.tile([0.0, 0.0, 0.0, 0.5], (n, 1)).astype(np.float32), dtype=wp.vec4, device=device)
            problem = ls.Problem()
            problem.add_factor(
                rank_deficient_residual,
                ls.States(x),
                wp.array(t[None, :], dtype=float, device=device),
                wp.array(y.astype(np.float32), dtype=float, device=device),
            )
            solver = minimizer(
                problem, execution=execution, **options, **(block_solver() if execution == "block" else {})
            )
            solver.solve()
            solution = x.numpy()
            message = f"{minimizer.__name__}, {execution}"
            np.testing.assert_allclose(solution[:, 0] + solution[:, 1], 2.0 + np.arange(n), atol=1e-3, err_msg=message)
            np.testing.assert_allclose(solution[:, 2], -1.0, atol=1e-3, err_msg=message)
            np.testing.assert_allclose(solution[:, 3], 0.5, err_msg=message)
            termination = solver.result.numpy()["termination"]
            test.assertTrue(np.all((termination >= 2) & (termination <= 5)), message)


@wp.func
def so2_rotate(theta: float, p: wp.vec2) -> wp.vec2:
    c = wp.cos(theta)
    s = wp.sin(theta)
    return wp.vec2(c * p[0] - s * p[1], s * p[0] + c * p[1])


@wp.func
def so2_alignment(theta: float, p: wp.vec2, q: wp.vec2) -> wp.vec2:
    return so2_rotate(theta, p) - q


@wp.func
def sim2_alignment(x: ls.Sim2.storage, p: wp.vec2, q: wp.vec2) -> wp.vec2:
    return ls.sim2_transform_point(x, p) - q


@wp.func
def sim3_alignment(x: ls.Sim3.storage, p: wp.vec3, q: wp.vec3) -> wp.vec3:
    return ls.sim3_transform_point(x, p) - q


def test_similarity_manifolds(test, device):
    """SO2, Sim2 and Sim3 states recover a known transform from point pairs.

    The Jacobians come from autodiff through each manifold's plus.
    """
    rng = np.random.default_rng(4)
    n, k = 8, 12
    angle = rng.uniform(-1.0, 1.0, n).astype(np.float32)
    scale = rng.uniform(0.5, 2.0, n).astype(np.float32)
    shift2 = rng.uniform(-1.0, 1.0, (n, 2)).astype(np.float32)
    points2 = rng.uniform(-1.0, 1.0, (n, k, 2)).astype(np.float32)
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    rotated = np.stack([c * points2[..., 0] - s * points2[..., 1], s * points2[..., 0] + c * points2[..., 1]], -1)

    theta = wp.zeros(n, dtype=float, device=device)
    problem = ls.Problem()
    problem.add_factor(
        so2_alignment,
        ls.States(theta, ls.SO2),
        wp.array(points2, dtype=wp.vec2, device=device),
        wp.array(rotated, dtype=wp.vec2, device=device),
    )
    ls.LevenbergMarquardt(problem, **block_solver()).solve()
    np.testing.assert_allclose(theta.numpy(), angle, atol=1e-4)

    sim2 = wp.array(np.tile([0.0, 0.0, 0.0, 1.0], (n, 1)).astype(np.float32), dtype=ls.Sim2.storage, device=device)
    problem = ls.Problem()
    problem.add_factor(
        sim2_alignment,
        ls.States(sim2, ls.Sim2),
        wp.array(points2, dtype=wp.vec2, device=device),
        wp.array(scale[:, None, None] * rotated + shift2[:, None, :], dtype=wp.vec2, device=device),
    )
    ls.LevenbergMarquardt(problem, **block_solver()).solve()
    expected = np.concatenate([shift2, angle[:, None], scale[:, None]], axis=1)
    np.testing.assert_allclose(sim2.numpy(), expected, atol=1e-4)

    # Sim3: rotations about random axes.
    axes = rng.normal(size=(n, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    half = 0.5 * angle[:, None]
    quats = np.concatenate([np.sin(half) * axes, np.cos(half)], axis=1).astype(np.float32)
    shift3 = rng.uniform(-1.0, 1.0, (n, 3)).astype(np.float32)
    points3 = rng.uniform(-1.0, 1.0, (n, k, 3)).astype(np.float32)
    targets = np.empty_like(points3)
    for i in range(n):
        x, y, z, w = quats[i]
        R = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ]
        )
        targets[i] = scale[i] * points3[i] @ R.T + shift3[i]
    sim3 = wp.array(np.tile([0, 0, 0, 0, 0, 0, 1, 1], (n, 1)).astype(np.float32), dtype=ls.Sim3.storage, device=device)
    problem = ls.Problem()
    problem.add_factor(
        sim3_alignment,
        ls.States(sim3, ls.Sim3),
        wp.array(points3, dtype=wp.vec3, device=device),
        wp.array(targets, dtype=wp.vec3, device=device),
    )
    ls.LevenbergMarquardt(problem, **block_solver()).solve()
    solved = sim3.numpy()
    sign = np.sign(solved[:, 6] * quats[:, 3])[:, None]  # q and -q are the same rotation
    np.testing.assert_allclose(solved[:, :3], shift3, atol=1e-4)
    np.testing.assert_allclose(sign * solved[:, 3:7], quats, atol=1e-4)
    np.testing.assert_allclose(solved[:, 7], scale, atol=1e-4)


@wp.func
def first_coordinate_at_most_half(x: wp.vec3) -> float:
    return x[0] - 0.5


def test_constraint_order(test, device):
    """Equality and inequality constraints in any order (each is its own block)."""
    x = wp.array(np.tile([0.0, 0.0, 1.0], (4, 1)).astype(np.float32), dtype=wp.vec3, device=device)
    targets = wp.array(np.tile([2.0, 0.0, 2.0], (4, 1)).astype(np.float32), dtype=wp.vec3, device=device)
    states = ls.States(x)
    problem = ls.Problem()
    problem.add_factor(to_target, states, targets)
    problem.add_constraint(first_coordinate_at_most_half, states, kind="inequality")
    problem.add_constraint(on_unit_sphere, states, kind="equality")
    ls.AugmentedLagrangian(problem, constraint_tolerance=1e-6, **block_solver()).solve()
    np.testing.assert_allclose(x.numpy(), np.tile([0.5, 0.0, 0.75**0.5], (4, 1)), atol=1e-3)


def test_single_index_broadcasts(test, device):
    """states[1] (one index) is read by every instance of a factor whose data has K values."""
    _, t, y, truth = exponential_data(8, 32, device)
    slots = wp.array(np.tile([[5.0, 5.0], [1.0, 0.0]], (8, 1, 1)).astype(np.float32), dtype=wp.vec2, device=device)
    states = ls.States(slots)
    problem = ls.Problem()
    problem.add_factor(exponential_residual, states[1], t, y)
    ls.LevenbergMarquardt(problem, **block_solver()).solve()
    np.testing.assert_allclose(slots.numpy()[:, 1], truth, atol=1e-3)
    np.testing.assert_allclose(slots.numpy()[:, 0], 5.0)  # unused slot: unchanged


# ---------------------------------------------------------------------------------------------
# Review fixes


def test_mask_types_get_their_own_code(test, device):
    """Masks of different dtypes or ranks shape the code differently, so they must not share it."""
    for dtype in (wp.int32, wp.bool):
        params, t, y, truth = exponential_data(4, 32, device)
        mask = wp.array(np.ones((4, 32)), dtype=dtype, device=device)
        problem = ls.Problem()
        problem.add_factor(exponential_residual, ls.States(params), t, y, active=mask)
        ls.LevenbergMarquardt(problem, **block_solver()).solve()
        np.testing.assert_allclose(params.numpy(), truth, atol=1e-3, err_msg=str(dtype))


@wp.func
def sum_minus_target(a: wp.vec2, b: wp.vec2, target: wp.vec2) -> wp.vec2:
    return a + b - target


def test_state_read_twice(test, device):
    """A factor may read the same state twice: more Jacobian columns than unknowns."""
    x = wp.zeros(4, dtype=wp.vec2, device=device)
    states = ls.States(x)
    targets = wp.array(np.tile([4.0, -2.0], (4, 1)).astype(np.float32), dtype=wp.vec2, device=device)
    for storage in ("dense", "accumulate"):
        x.zero_()
        problem = ls.Problem()
        problem.add_factor(sum_minus_target, states, states, targets)
        ls.LevenbergMarquardt(problem, jacobian_storage=storage, **block_solver()).solve()
        np.testing.assert_allclose(x.numpy(), np.tile([2.0, -1.0], (4, 1)), atol=1e-4, err_msg=storage)


@wp.func
def mixed_sizes(a: wp.vec2, b: wp.vec3, target: wp.vec3) -> wp.vec3:
    return wp.vec3(a[0] + b[0], a[1] + b[1], b[2]) - target


def test_numeric_jacobian_mixed_tangents(test, device):
    """Numeric Jacobians of a factor reading states with different tangent sizes."""
    a = wp.zeros(4, dtype=wp.vec2, device=device)
    b = wp.zeros(4, dtype=wp.vec3, device=device)
    targets = wp.array(np.tile([1.0, 2.0, 3.0], (4, 1)).astype(np.float32), dtype=wp.vec3, device=device)
    problem = ls.Problem()
    problem.add_factor(mixed_sizes, ls.States(a), ls.States(b), targets, jacobian=ls.Numeric(1e-3))
    lm = ls.LevenbergMarquardt(problem, **block_solver())
    lm.solve()
    test.assertLess(float(lm.result.numpy()["final_cost"].max()), 1e-8)
    np.testing.assert_allclose(b.numpy()[:, 2], 3.0, atol=1e-4)


@wp.kernel(module="unique")  # its own block size: other kernels of this file call minimize()
def evaluate_losses(
    s: wp.array(dtype=float), a: wp.array(dtype=float), rho: wp.array(dtype=wp.vec4), scale: wp.array(dtype=wp.vec4)
):
    i = wp.tid()
    huber = ls_losses.loss_huber(s[i], a[i])
    cauchy = ls_losses.loss_cauchy(s[i], a[i])
    soft_l1 = ls_losses.loss_soft_l1(s[i], a[i])
    arctan = ls_losses.loss_arctan(s[i], a[i])
    rho[i] = wp.vec4(huber[0], cauchy[0], soft_l1[0], arctan[0])
    scale[i] = wp.vec4(huber[1], cauchy[1], soft_l1[1], arctan[1])


def test_losses_over_float_range(test, device):
    """The losses and their weights match the closed forms and stay finite at the extremes.

    The extremes are small residuals and huge or tiny scales, where a naive form cancels,
    overflows or underflows.
    """
    s = np.array([1e-8, 0.3, 12.0, 500.0, 1e30, 2.0**126, 2.0**64, 2.0**126, 2.0**126], dtype=np.float32)
    a = np.array([1.0, 2.0, 2.0, 2.0, 1e-5, 2.0**64, 2.0**-32, 2.0**-90, 2.0**-66], dtype=np.float32)
    rho = wp.zeros(len(s), dtype=wp.vec4, device=device)
    scale = wp.zeros(len(s), dtype=wp.vec4, device=device)
    wp.launch(
        evaluate_losses,
        dim=len(s),
        inputs=[wp.array(s, dtype=float, device=device), wp.array(a, dtype=float, device=device), rho, scale],
        device=device,
    )
    s64, a64 = s.astype(np.float64), a.astype(np.float64)
    r = np.sqrt(s64)
    t = (r / a64) ** 2  # s / a², in float64 (no overflow there)
    with np.errstate(over="ignore"):
        expected_rho = np.stack(
            [
                np.where(r <= a64, s64, a64 * (2.0 * r - a64)),
                a64**2 * np.log1p(t),
                2.0 * s64 / (np.sqrt(1.0 + t) + 1.0),
                a64 * np.arctan(s64 / a64),
            ],
            axis=1,
        )
        expected_scale = np.stack(
            [
                np.where(r <= a64, 1.0, np.sqrt(a64 / r)),
                1.0 / np.sqrt(1.0 + t),
                1.0 / np.sqrt(np.sqrt(1.0 + t)),
                1.0 / np.sqrt(1.0 + (s64 / a64) ** 2),
            ],
            axis=1,
        )
    # The exact values rounded to float32 (one Cauchy cost is ~1e-52: 0 in float32).
    expected_rho = expected_rho.astype(np.float32).astype(np.float64)
    expected_scale = expected_scale.astype(np.float32).astype(np.float64)
    got_rho, got_scale = rho.numpy().astype(np.float64), scale.numpy().astype(np.float64)
    test.assertTrue(np.all(np.isfinite(got_rho)) and np.all(np.isfinite(got_scale)))
    np.testing.assert_allclose(got_rho, expected_rho, rtol=2e-5, atol=1e-37)
    np.testing.assert_allclose(got_scale, expected_scale, rtol=2e-5, atol=1e-37)


@wp.func
def scalar_vector_plus(x: wp.types.vector(1, wp.float32), d: wp.types.vector(1, wp.float32)) -> wp.types.vector(
    1, wp.float32
):
    return x + d


@wp.func
def one_element_residual(x: wp.types.vector(1, wp.float32), target: float) -> float:
    return x[0] - target


def test_validation_of_inputs(test, device):
    """Bad steps, scales, bounds, devices and duplicate states are rejected at construction."""
    with test.assertRaisesRegex(ValueError, "step must be a positive"):
        ls.Numeric(0.0)
    with test.assertRaisesRegex(ValueError, "loss scale must be a positive"):
        ls.Huber(-1.0)
    x = wp.zeros(4, dtype=wp.vec3, device=device)
    with test.assertRaisesRegex(ValueError, "lower must be a vec3f array"):
        ls.States(x, lower=wp.zeros((4, 2), dtype=float, device=device))
    params, t, y, _ = exponential_data(4, 32, device)
    problem = ls.Problem()
    problem.add_factor(exponential_residual, ls.States(params), t, wp.array(y.numpy(), dtype=float, device="cpu"))
    with test.assertRaisesRegex(ValueError, "is on cpu but the states are on"):
        ls.LevenbergMarquardt(problem, **block_solver())
    problem = ls.Problem()
    problem.add_factor(exponential_residual, ls.States(params), t, y)
    problem.add_factor(exponential_residual, ls.States(params), t, y)
    with test.assertRaisesRegex(ValueError, "two ls.States wrap overlapping memory"):
        ls.LevenbergMarquardt(problem, **block_solver())


def test_one_element_vector_storage(test, device):
    """A custom manifold stored as a one-element vector is read and written as a vector."""
    vec1 = wp.types.vector(1, wp.float32)
    manifold = ls.Manifold(vec1, 1, scalar_vector_plus)
    x = wp.zeros(4, dtype=vec1, device=device)
    problem = ls.Problem()
    problem.add_factor(one_element_residual, ls.States(x, manifold), 2.5)
    ls.LevenbergMarquardt(problem, **block_solver()).solve()
    np.testing.assert_allclose(x.numpy()[:, 0], 2.5, atol=1e-5)


def test_stable_module_names(test, device):
    """The generated module's name holds no addresses.

    It is then the same in every run, and Warp's disk cache finds the compiled code after a restart.
    """
    params, t, y, _ = exponential_data(4, 32, device)
    problem = ls.Problem()
    problem.add_factor(exponential_residual, ls.States(params), t, y, loss=ls.Huber(1.0))
    lm = ls.LevenbergMarquardt(problem, **block_solver())
    key = next(k for k, v in ls_minimizers._generated.items() if v["Args"] is lm.Args)
    description = ls_codegen._stable(key)
    test.assertNotIn("0x", description)
    test.assertIn("exponential_residual", description)


@wp.func
def offset_point(x: wp.vec3, target: wp.vec3) -> wp.vec3:
    return x - target


def test_vector_bound_constants_on_flat_states(test, device):
    """A (N, 3) float array read as Vector(3) takes vec3 bound constants (and float arrays)."""
    x = wp.zeros((4, 3), dtype=float, device=device)
    targets = wp.array(np.tile([2.0, -2.0, 0.5], (4, 1)).astype(np.float32), dtype=wp.vec3, device=device)
    states = ls.States(x, ls.Vector(3), lower=wp.vec3(-1.0, -1.0, -1.0), upper=wp.vec3(1.0, 1.0, 1.0))
    problem = ls.Problem()
    problem.add_factor(offset_point, states, targets)
    ls.LevenbergMarquardt(problem, **block_solver()).solve()
    np.testing.assert_allclose(x.numpy(), np.tile([1.0, -1.0, 0.5], (4, 1)), atol=1e-5)


@wp.func
def slot_to_target(x: float, target: float) -> float:
    return x - target


def test_out_of_range_indices_switch_instances_off(test, device):
    """An index outside its state group (or data array) switches its instance off.

    The instance then never reads or writes another location.
    """
    x = wp.zeros((4, 3), dtype=float, device=device)  # 3 scalar states per problem
    states = ls.States(x)
    index = wp.array([[0, 2, 7, -1]], dtype=wp.int32, device=device)  # 7 and -1 are out of range
    targets = wp.array(np.tile([1.0, 3.0, 5.0, 6.0], (4, 1)).astype(np.float32), dtype=float, device=device)
    problem = ls.Problem()
    problem.add_factor(slot_to_target, states[index], targets)
    lm = ls.LevenbergMarquardt(problem, **block_solver())
    lm.solve()
    np.testing.assert_allclose(x.numpy(), np.tile([1.0, 0.0, 3.0], (4, 1)), atol=1e-5)

    # The same through a data index: target 9 sits at a valid index; 7 is out of range.
    y = wp.zeros((4, 1), dtype=float, device=device)
    shared = wp.array([[9.0, 0.0]], dtype=float, device=device)
    problem = ls.Problem()
    problem.add_factor(
        slot_to_target, ls.States(y)[[0, 0]], ls.Data(shared)[wp.array([[0, 7]], dtype=wp.int32, device=device)]
    )
    ls.LevenbergMarquardt(problem, **block_solver()).solve()
    np.testing.assert_allclose(y.numpy()[:, 0], 9.0, atol=1e-5)


def test_index_and_overlap_checks(test, device):
    """Empty index arrays are rejected; overlap checks handle negative strides."""
    x = wp.zeros((4, 3), dtype=float, device=device)
    with test.assertRaisesRegex(ValueError, "index list is empty"):
        ls.States(x)[[]]
    problem = ls.Problem()
    problem.add_factor(slot_to_target, ls.States(x)[wp.zeros((1, 0), dtype=wp.int32, device=device)], 1.0)
    with test.assertRaisesRegex(ValueError, "index array has no entries"):
        ls.LevenbergMarquardt(problem, **block_solver())

    def view(ptr, shape, strides):
        return types.SimpleNamespace(ptr=ptr, shape=shape, strides=strides, dtype=wp.float32, device=device)

    forward = view(1000, (4,), (4,))  # bytes [1000, 1016)
    reversed_ = view(1012, (4,), (-4,))  # the same four floats, last to first
    test.assertTrue(ls_layout._overlap(forward, reversed_))
    test.assertTrue(ls_layout._overlap(reversed_, reversed_))
    test.assertFalse(ls_layout._overlap(forward, view(1016, (4,), (4,))))


def test_aliasing_rejected(test, device):
    """States must not repeat elements, and inputs must not share memory with the states."""
    x = wp.zeros(4, dtype=float, device=device)
    broadcast = wp.array(ptr=x.ptr, shape=(4, 3), strides=(4, 0), dtype=float, device=device)
    with test.assertRaisesRegex(ValueError, "zero stride"):
        ls.States(broadcast)
    # A zero stride over a dimension of size 1 repeats nothing.
    singleton = wp.array(ptr=x.ptr, shape=(4, 1), strides=(4, 0), dtype=float, device=device)
    test.assertEqual(ls.States(singleton).num_problems, 4)
    problem = ls.Problem()
    problem.add_factor(slot_to_target, ls.States(x), x.reshape((1, 4))[:, 0])
    with test.assertRaisesRegex(ValueError, "shares memory with the"):
        ls.LevenbergMarquardt(problem, **block_solver())


def test_overlapping_states_rejected(test, device):
    """Two States over overlapping views would be solved as independent unknowns."""
    x = wp.zeros((4, 4), dtype=float, device=device)
    targets = wp.zeros((4, 2), dtype=float, device=device)
    problem = ls.Problem()
    problem.add_factor(slot_to_target, ls.States(x[:, 0:2]), targets)
    problem.add_factor(slot_to_target, ls.States(x[:, 1:3]), targets)
    with test.assertRaisesRegex(ValueError, "overlapping memory"):
        ls.LevenbergMarquardt(problem, **block_solver())


def test_validation_messages(test, device):
    params = wp.zeros(4, dtype=wp.vec2, device=device)
    y = wp.zeros((3, 8), dtype=float, device=device)  # wrong leading dimension
    problem = ls.Problem()
    problem.add_factor(exponential_residual, ls.States(params), 0.5, y)
    with test.assertRaisesRegex(ValueError, "leading dimension 3"):
        ls.LevenbergMarquardt(problem, **block_solver())
    with test.assertRaisesRegex(TypeError, "dtype does not match"):
        ls.States(wp.zeros(4, dtype=wp.vec3, device=device), ls.SE3)


devices = get_selected_cuda_test_devices()


class TestLeastSquares(unittest.TestCase):
    pass


for name in [
    "test_jacobian_modes_agree",
    "test_gauss_newton",
    "test_one_problem_per_thread",
    "test_storage_and_linear_solvers_agree",
    "test_augmented_lagrangian_accumulated",
    "test_box_bounds",
    "test_augmented_lagrangian",
    "test_constraints_need_augmented_lagrangian",
    "test_trajectory_index_arrays",
    "test_custom_manifold",
    "test_minimize_in_user_kernel_and_graph",
    "test_budgeted_calls_continue",
    "test_problem_mask",
    "test_validation_messages",
    "test_tile_execution",
    "test_singular_systems",
    "test_similarity_manifolds",
    "test_constraint_order",
    "test_single_index_broadcasts",
    "test_mask_types_get_their_own_code",
    "test_state_read_twice",
    "test_numeric_jacobian_mixed_tangents",
    "test_losses_over_float_range",
    "test_validation_of_inputs",
    "test_one_element_vector_storage",
    "test_stable_module_names",
    "test_vector_bound_constants_on_flat_states",
    "test_out_of_range_indices_switch_instances_off",
    "test_overlapping_states_rejected",
    "test_index_and_overlap_checks",
    "test_aliasing_rejected",
]:
    add_function_test(TestLeastSquares, name, globals()[name], devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
