# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of warp.optim.least_squares.

Problems over user arrays, the three Jacobian modes, bounds, constraints, index arrays, custom
manifolds, in-kernel use, graphs and budgets.
"""

import unittest

import numpy as np

import warp as wp
import warp.optim.least_squares as ls
from warp.tests.unittest_utils import *

# ---------------------------------------------------------------------------------------------
# Problems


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
        lm = ls.LevenbergMarquardt(problem)
        lm.solve()
        np.testing.assert_allclose(params.numpy(), truth, atol=1e-3)
        result = lm.result.numpy()
        test.assertTrue(np.all((result["termination"] >= 2) & (result["termination"] <= 5)))


def test_gauss_newton(test, device):
    params, t, y, truth = exponential_data(8, 32, device)
    problem = ls.Problem()
    problem.add_factor(exponential_residual, ls.States(params), t, y, jacobian=exponential_jacobian)
    ls.GaussNewton(problem).solve()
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
    ls.AugmentedLagrangian(problem, jacobian_storage="accumulate", constraint_tolerance=1e-5).solve()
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
    ls.LevenbergMarquardt(problem).solve()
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
    al = ls.AugmentedLagrangian(problem, constraint_tolerance=1e-5)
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
        ls.LevenbergMarquardt(problem)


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
    lm = ls.LevenbergMarquardt(problem)
    lm.solve()
    np.testing.assert_allclose(traj.numpy(), truth, atol=1e-4)

    # Reverse the chain direction through the index arrays only: odometry now runs backwards.
    prev.assign(np.arange(1, length, dtype=np.int32)[None, :])
    nxt.assign(np.arange(0, length - 1, dtype=np.int32)[None, :])
    traj.assign(truth + 0.1)
    lm.solve(start=ls.Start.FRESH)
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
    ls.LevenbergMarquardt(problem).solve()
    solution = directions.numpy()
    np.testing.assert_allclose(np.linalg.norm(solution, axis=1), 1.0, atol=1e-5)
    mean = noisy.mean(axis=1)
    np.testing.assert_allclose(solution, mean / np.linalg.norm(mean, axis=1, keepdims=True), atol=1e-4)


def test_minimize_in_user_kernel_and_graph(test, device):
    params, t, y, truth = exponential_data(8, 32, device)
    problem = ls.Problem()
    problem.add_factor(exponential_residual, ls.States(params), t, y, jacobian=exponential_jacobian)
    lm = ls.LevenbergMarquardt(problem)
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
    lm = ls.LevenbergMarquardt(problem)
    lm.solve(iteration_budget=1, start=ls.Start.FRESH)
    test.assertTrue(np.all(lm.result.numpy()["termination"] == int(ls.Termination.NOT_DETERMINED)))
    for _ in range(50):
        lm.solve(iteration_budget=1, start=ls.Start.CONTINUE)
    np.testing.assert_allclose(params.numpy(), truth, atol=1e-3)


def test_active_mask(test, device):
    params, t, y, truth = exponential_data(4, 32, device)
    problem = ls.Problem()
    problem.add_factor(exponential_residual, ls.States(params), t, y, jacobian=exponential_jacobian)
    lm = ls.LevenbergMarquardt(problem)
    lm.solve(active=wp.array([1, 0, 1, 0], dtype=wp.int32, device=device))
    solution = params.numpy()
    np.testing.assert_allclose(solution[[0, 2]], truth[[0, 2]], atol=1e-3)
    np.testing.assert_allclose(solution[[1, 3]], [[1.0, 0.0], [1.0, 0.0]])


def test_validation_messages(test, device):
    params = wp.zeros(4, dtype=wp.vec2, device=device)
    y = wp.zeros((3, 8), dtype=float, device=device)  # wrong leading dimension
    problem = ls.Problem()
    problem.add_factor(exponential_residual, ls.States(params), 0.5, y)
    with test.assertRaisesRegex(ValueError, "leading dimension 3"):
        ls.LevenbergMarquardt(problem)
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
    "test_active_mask",
    "test_validation_messages",
]:
    add_function_test(TestLeastSquares, name, globals()[name], devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
