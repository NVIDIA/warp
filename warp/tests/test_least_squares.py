# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of warp.optim.least_squares (batched LM / GN on manifolds, built on cuNLSDx).

They need the cuNLSDx headers: set CUNLSDX_INCLUDE_DIR to the cunlsdx/include directory of a cuNLS
checkout, otherwise they are skipped.
"""

import os
import unittest

import numpy as np

import warp as wp
import warp.optim.least_squares as ls
from warp.tests.unittest_utils import *

HAVE_CUNLSDX = os.path.isfile(os.path.join(os.environ.get("CUNLSDX_INCLUDE_DIR", ""), "cunlsdx", "cunlsdx.cuh"))

# ---------------------------------------------------------------------------------------------
# Group elements in NumPy (float64), in cuNLSDx's storage
# ---------------------------------------------------------------------------------------------


def _skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def _expm(A, terms=30):
    """Matrix exponential by scaling and squaring (small matrices)."""
    s = max(0, int(np.ceil(np.log2(max(np.abs(A).sum(), 1e-12)))) + 1)
    B = A / 2**s
    E, term = np.eye(A.shape[0]), np.eye(A.shape[0])
    for k in range(1, terms):
        term = term @ B / k
        E = E + term
    for _ in range(s):
        E = E @ E
    return E


def _random_element(manifold, rng, scale):
    """Return a random element near the identity (scale ~ size of its tangent)."""
    M = ls.Manifold
    if manifold == M.SO2:
        a = rng.normal() * scale
        return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    if manifold == M.SO3:
        return _expm(_skew(rng.normal(size=3) * scale))
    if manifold in (M.SE2, M.SIM2):
        a = rng.normal() * scale
        T = np.eye(3)
        T[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        T[:2, 2] = rng.normal(size=2) * scale
        if manifold == M.SIM2:
            T[2, 2] = np.exp(rng.normal() * scale * 0.3)  # 1/s
        return T
    if manifold in (M.SE3, M.SIM3):
        T = np.eye(4)
        T[:3, :3] = _expm(_skew(rng.normal(size=3) * scale))
        T[:3, 3] = rng.normal(size=3) * scale
        if manifold == M.SIM3:
            T[3, 3] = np.exp(rng.normal() * scale * 0.3)
        return T
    if manifold == M.SL4:
        A = rng.normal(size=(4, 4)) * scale * 0.3
        A -= np.trace(A) / 4 * np.eye(4)
        return _expm(A)
    raise ValueError(manifold)


_DTYPES = {
    ls.Manifold.SO2: wp.mat22,
    ls.Manifold.SO3: wp.mat33,
    ls.Manifold.SE2: wp.mat33,
    ls.Manifold.SIM2: wp.mat33,
    ls.Manifold.SE3: wp.mat44,
    ls.Manifold.SIM3: wp.mat44,
    ls.Manifold.SL4: wp.mat44,
}

# ---------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------


def _chain_problem(manifold, num_envs, num_states, rng, init_noise, device):
    """Noiseless priors on every state and betweens along a chain: the optimum is the truth."""
    truth = np.array([[_random_element(manifold, rng, 1.0) for _ in range(num_states)] for _ in range(num_envs)])
    pairs = np.array([[i, i + 1] for i in range(num_states - 1)])
    # Between residual Log(Δ L⁻¹ R) (SO(2), SO(3): Log(Lᵀ R Δ)) vanishes at the truth.
    meas = np.empty((num_envs, len(pairs), *truth.shape[2:]))
    for e in range(num_envs):
        for f, (i, j) in enumerate(pairs):
            L, R = truth[e, i], truth[e, j]
            if manifold in (ls.Manifold.SO2, ls.Manifold.SO3):
                meas[e, f] = R.T @ L
            else:
                meas[e, f] = np.linalg.inv(R) @ L
    init = np.array(
        [[truth[e, i] @ _random_element(manifold, rng, init_noise) for i in range(num_states)] for e in range(num_envs)]
    )
    dtype = _DTYPES[manifold]
    states = wp.array(init.astype(np.float32), dtype=dtype, device=device)
    problem = ls.Problem(num_envs)
    x = problem.add_states(states, manifold)
    problem.add_prior(x, wp.array(truth.astype(np.float32), dtype=dtype, device=device))
    problem.add_between(x, wp.array(meas.astype(np.float32), dtype=dtype, device=device), pairs)
    return problem, states, truth


def test_groups_recover_the_truth(test, device):
    rng = np.random.default_rng(1)
    for manifold in _DTYPES:
        with test.subTest(manifold=manifold.name):
            num_states = 4 if manifold != ls.Manifold.SL4 else 2
            problem, states, truth = _chain_problem(manifold, 16, num_states, rng, 0.2, device)
            result = ls.Solver(max_iterations=40).solve(problem)
            final = result.final_cost.numpy()
            test.assertLess(final.max(), 1e-8, f"{manifold.name}: final cost {final.max():.3g}")
            test.assertLess(np.abs(states.numpy() - truth).max(), 1e-3)
            test.assertTrue((result.final_cost.numpy() < result.initial_cost.numpy()).all())


def test_se3_pose_graph(test, device):
    """A ring of 8 SE(3) poses per environment with noisy odometry and a loop closure."""
    rng = np.random.default_rng(2)
    E, P = 64, 8
    truth = np.zeros((E, P, 4, 4))
    for e in range(E):
        for p in range(P):
            a = 2 * np.pi * p / P
            truth[e, p] = np.eye(4)
            truth[e, p, :3, :3] = _expm(_skew([0, 0, a]))
            truth[e, p, :3, 3] = [3 * np.cos(a), 3 * np.sin(a), 0.1 * p]
    pairs = np.array([[p, (p + 1) % P] for p in range(P)])
    meas = np.array(
        [
            [_random_element(ls.Manifold.SE3, rng, 0.003) @ np.linalg.inv(truth[e, j]) @ truth[e, i] for i, j in pairs]
            for e in range(E)
        ]
    )
    init = truth.copy()
    init[:, 1:] = truth[:, 1:] @ np.array(
        [[_random_element(ls.Manifold.SE3, rng, 0.2) for _ in range(P - 1)] for _ in range(E)]
    )
    for method in ("levenberg_marquardt", "gauss_newton"):
        with test.subTest(method=method):
            poses = wp.array(init.astype(np.float32), dtype=wp.mat44, device=device)
            problem = ls.Problem(E)
            x = problem.add_states(poses, ls.Manifold.SE3, constant=[0])
            problem.add_between(x, wp.array(meas.astype(np.float32), dtype=wp.mat44, device=device), pairs)
            result = ls.Solver(method=method, max_iterations=30).solve(problem)
            test.assertLess(result.final_cost.numpy().max(), 1e-3)
            test.assertTrue((result.reason.numpy() > 0).all())  # every environment converged
            test.assertLess(np.abs(poses.numpy() - truth)[:, :, :3, 3].max(), 0.1)


def test_huber_rejects_outliers(test, device):
    """Vector priors with one gross outlier per environment: Huber stays near the inliers."""
    rng = np.random.default_rng(3)
    E, K = 32, 10
    target = rng.normal(size=(E, 3))
    meas = np.repeat(target[:, None, :], K, axis=1) + rng.normal(size=(E, K, 3)) * 0.01
    meas[:, 0] += 50.0  # the outlier
    errors = {}
    for kind in ("trivial", "huber"):
        x = wp.array(np.zeros((E, 1, 3), dtype=np.float32), dtype=wp.vec3, device=device)
        problem = ls.Problem(E)
        s = problem.add_states(x, ls.Manifold.VECTOR)
        problem.add_prior(
            s,
            wp.array(meas.astype(np.float32), dtype=wp.vec3, device=device),
            indices=np.zeros(K, dtype=int),
            loss=ls.RobustLoss(kind, 0.1),
        )
        ls.Solver(max_iterations=50).solve(problem)
        errors[kind] = np.abs(x.numpy()[:, 0] - target).max()
    test.assertGreater(errors["trivial"], 1.0)
    test.assertLess(errors["huber"], 0.1)


def test_real_time_runs_a_fixed_count(test, device):
    rng = np.random.default_rng(4)
    problem, _, _ = _chain_problem(ls.Manifold.SE2, 8, 5, rng, 0.2, device)
    result = ls.Solver(max_iterations=7, real_time=True).solve(problem)
    test.assertTrue((result.iterations.numpy() <= 7).all())
    test.assertLess(result.final_cost.numpy().max(), 1e-6)


def test_argument_checks(test, device):
    problem = ls.Problem(2)
    with test.assertRaises(TypeError):
        problem.add_states(wp.zeros((2, 3), dtype=wp.mat33, device=device), ls.Manifold.SE3)
    with test.assertRaises(ValueError):
        problem.add_states(wp.zeros((3, 3), dtype=wp.mat44, device=device), ls.Manifold.SE3)
    big = ls.Problem(1)
    x = big.add_states(wp.zeros((1, 30), dtype=wp.mat44, device=device), ls.Manifold.SE3)
    big.add_prior(x, wp.zeros((1, 30), dtype=wp.mat44, device=device))
    with test.assertRaises(ValueError):  # 180 unknowns > the dense tile limit
        ls.Solver().solve(big)


# ---------------------------------------------------------------------------------------------
# Custom factors (residuals written as Warp functions)
# ---------------------------------------------------------------------------------------------

mat23 = wp.types.matrix(shape=(2, 3), dtype=float)  # a correspondence: rows a (source), b (target)
mat36 = wp.types.matrix(shape=(3, 6), dtype=float)


@wp.func
def _rotation(X: wp.mat44):
    return wp.mat33(X[0, 0], X[0, 1], X[0, 2], X[1, 0], X[1, 1], X[1, 2], X[2, 0], X[2, 1], X[2, 2])


@wp.func
def point_to_point(X: wp.mat44, d: mat23):
    """R = R a + t - b."""
    a = wp.vec3(d[0, 0], d[0, 1], d[0, 2])
    b = wp.vec3(d[1, 0], d[1, 1], d[1, 2])
    return _rotation(X) * a + wp.vec3(X[0, 3], X[1, 3], X[2, 3]) - b


@wp.func
def point_to_point_jacobian(X: wp.mat44, d: mat23):
    """dr/d[phi, rho] under X Exp(delta): [-R [a]x | R]."""
    a = wp.vec3(d[0, 0], d[0, 1], d[0, 2])
    R = _rotation(X)
    left = -R * wp.skew(a)
    J = mat36()
    for i in range(3):
        for j in range(3):
            J[i, j] = left[i, j]
            J[i, 3 + j] = R[i, j]
    return J


@wp.func
def body_frame_point(X: wp.mat44, p: wp.vec3, observed: wp.vec3):
    """Return the residual of landmark p seen from pose X: Rᵀ (p - t) - observed."""
    return wp.transpose(_rotation(X)) * (p - wp.vec3(X[0, 3], X[1, 3], X[2, 3])) - observed


def test_custom_point_to_point(test, device):
    """Numeric and analytic Jacobians both recover the pose aligning 6 point pairs."""
    rng = np.random.default_rng(5)
    E, K = 32, 6
    truth = np.array([_random_element(ls.Manifold.SE3, rng, 1.0) for _ in range(E)])
    a = rng.normal(size=(E, K, 3))
    b = np.einsum("eij,ekj->eki", truth[:, :3, :3], a) + truth[:, None, :3, 3]
    pairs = wp.array(np.stack([a, b], axis=2).astype(np.float32), dtype=mat23, device=device)
    init = np.array([truth[e] @ _random_element(ls.Manifold.SE3, rng, 0.3) for e in range(E)])
    solutions = {}
    for name, jacobian in (("numeric", None), ("analytic", point_to_point_jacobian)):
        poses = wp.array(init[:, None].astype(np.float32), dtype=wp.mat44, device=device)
        problem = ls.Problem(E)
        x = problem.add_states(poses, ls.Manifold.SE3)
        problem.add_custom(point_to_point, [(x, np.zeros(K, dtype=int))], 3, data=pairs, jacobian=jacobian)
        result = ls.Solver(max_iterations=30).solve(problem)
        test.assertLess(result.final_cost.numpy().max(), 1e-8, name)
        solutions[name] = poses.numpy()[:, 0]
        test.assertLess(np.abs(solutions[name] - truth).max(), 1e-3, name)
    test.assertLess(np.abs(solutions["numeric"] - solutions["analytic"]).max(), 1e-4)


def test_custom_two_slots_of_two_kinds(test, device):
    """SE(3) poses (anchored by priors) and vec3 landmarks, linked by a custom observation factor."""
    rng = np.random.default_rng(6)
    E, P, L = 16, 3, 4
    poses_true = np.array([[_random_element(ls.Manifold.SE3, rng, 1.0) for _ in range(P)] for _ in range(E)])
    points_true = rng.normal(size=(E, L, 3)) * 2.0
    pose_idx, point_idx = np.repeat(np.arange(P), L), np.tile(np.arange(L), P)
    obs = np.einsum(
        "ekji,ekj->eki",
        poses_true[:, pose_idx, :3, :3],
        points_true[:, point_idx] - poses_true[:, pose_idx][:, :, :3, 3],
    )
    poses = wp.array(
        np.array(
            [[poses_true[e, p] @ _random_element(ls.Manifold.SE3, rng, 0.1) for p in range(P)] for e in range(E)]
        ).astype(np.float32),
        dtype=wp.mat44,
        device=device,
    )
    points = wp.array(
        (points_true + rng.normal(size=points_true.shape) * 0.3).astype(np.float32), dtype=wp.vec3, device=device
    )
    problem = ls.Problem(E)
    x = problem.add_states(poses, ls.Manifold.SE3)
    p = problem.add_states(points, ls.Manifold.VECTOR)
    problem.add_prior(x, wp.array(poses_true.astype(np.float32), dtype=wp.mat44, device=device))
    problem.add_custom(
        body_frame_point,
        [(x, pose_idx), (p, point_idx)],
        3,
        data=wp.array(obs.astype(np.float32), dtype=wp.vec3, device=device),
    )
    result = ls.Solver(max_iterations=40).solve(problem)
    test.assertLess(result.final_cost.numpy().max(), 1e-8)
    test.assertLess(np.abs(points.numpy() - points_true).max(), 1e-3)


def test_custom_factor_with_huber(test, device):
    """A custom point-to-point factor with one gross outlier per environment."""
    rng = np.random.default_rng(7)
    E, K = 16, 10
    truth = np.array([_random_element(ls.Manifold.SE3, rng, 0.5) for _ in range(E)])
    a = rng.normal(size=(E, K, 3))
    b = np.einsum("eij,ekj->eki", truth[:, :3, :3], a) + truth[:, None, :3, 3]
    b[:, 0] += 20.0
    pairs = wp.array(np.stack([a, b], axis=2).astype(np.float32), dtype=mat23, device=device)
    poses = wp.array(np.tile(np.eye(4), (E, 1, 1, 1)).astype(np.float32), dtype=wp.mat44, device=device)
    problem = ls.Problem(E)
    x = problem.add_states(poses, ls.Manifold.SE3)
    problem.add_custom(point_to_point, [(x, np.zeros(K, dtype=int))], 3, data=pairs, loss=ls.RobustLoss("cauchy", 0.1))
    ls.Solver(max_iterations=60).solve(problem)
    test.assertLess(np.abs(poses.numpy()[:, 0] - truth)[:, :3, 3].max(), 0.05)


# ---------------------------------------------------------------------------------------------
# Constraints (augmented Lagrangian)
# ---------------------------------------------------------------------------------------------

vec1 = wp.types.vector(length=1, dtype=float)
mat13 = wp.types.matrix(shape=(1, 3), dtype=float)


@wp.func
def on_unit_sphere(p: wp.vec3):
    """Return the constraint value |p|² - 1 (equality)."""
    return vec1(wp.dot(p, p) - 1.0)


@wp.func
def on_unit_sphere_jacobian(p: wp.vec3):
    """Return d(|p|² - 1)/dp = 2 pᵀ."""
    return mat13(2.0 * p[0], 2.0 * p[1], 2.0 * p[2])


@wp.func
def below_plane(p: wp.vec3, plane: wp.vec4):
    """Return the constraint value n·p - b (inequality: n·p <= b)."""
    return vec1(plane[0] * p[0] + plane[1] * p[1] + plane[2] * p[2] - plane[3])


@wp.func
def pose_on_ground(X: wp.mat44):
    """Return the constraint value t_z (equality: the pose's position on the plane z = 0)."""
    return vec1(X[2, 3])


def _point_problem(device, targets):
    E = targets.shape[0]
    x = wp.array(np.zeros((E, 1, 3), dtype=np.float32), dtype=wp.vec3, device=device)
    problem = ls.Problem(E)
    s = problem.add_states(x, ls.Manifold.VECTOR)
    problem.add_prior(s, wp.array(targets[:, None].astype(np.float32), dtype=wp.vec3, device=device))
    return problem, s, x


def test_constraint_equality_sphere(test, device):
    """Closest point on the unit sphere to each target, numeric and analytic constraint Jacobians."""
    rng = np.random.default_rng(8)
    targets = rng.normal(size=(64, 3)) * 2.0
    expected = targets / np.linalg.norm(targets, axis=1, keepdims=True)
    for jacobian in (None, on_unit_sphere_jacobian):
        problem, s, x = _point_problem(device, targets)
        problem.add_constraint(on_unit_sphere, [(s, [0])], 1, kind="equality", jacobian=jacobian)
        result = ls.ConstrainedSolver(constraint_tolerance=1e-5).solve(problem)
        test.assertTrue((result.status.numpy() == 1).all())
        test.assertLess(result.violation.numpy().max(), 1e-5)
        test.assertLess(np.abs(x.numpy()[:, 0] - expected).max(), 1e-3)


def test_constraint_tight_tolerance_keeps_multipliers(test, device):
    """A tight tolerance converges without escalating the penalty, with exact multipliers.

    The tolerance, 1e-5, is near float32's limit for |p|² - 1; the exact multipliers are
    (|t| - 1) / 2. Regressions: multipliers updated with a penalty grown after the inner solve oscillate and grow,
    driving the penalty to its cap; a step test on cost differences alone stalls the inner solves
    once objective and constraint balance (the cost cannot resolve their progress).
    """
    rng = np.random.default_rng(14)
    targets = rng.normal(size=(256, 3)) * 2.0
    problem, s, _ = _point_problem(device, targets)
    problem.add_constraint(on_unit_sphere, [(s, [0])], 1, jacobian=on_unit_sphere_jacobian)
    solver = ls.ConstrainedSolver(constraint_tolerance=1e-5)
    result = solver.solve(problem)
    test.assertTrue((result.status.numpy() == 1).all())
    test.assertLess(result.violation.numpy().max(), 1e-5)
    test.assertLessEqual(problem._workspace.al.penalty.numpy().max(), 1e3)
    multipliers = problem.constraints[0].multipliers.numpy()[:, 0, 0]
    test.assertLess(np.abs(multipliers - (np.linalg.norm(targets, axis=1) - 1) / 2).max(), 1e-2)
    test.assertLessEqual(result.outer_iterations.numpy().max(), 10)


def test_constraint_inequality_half_space(test, device):
    """n·x <= b: targets beyond the plane project onto it; targets inside stay put."""
    rng = np.random.default_rng(9)
    E = 64
    targets = rng.normal(size=(E, 3))
    normal = np.array([0.0, 0.0, 1.0])
    b = np.where(np.arange(E) % 2 == 0, targets[:, 2] - 0.5, targets[:, 2] + 0.5)  # even: active
    plane = np.concatenate([np.tile(normal, (E, 1)), b[:, None]], axis=1)[:, None].astype(np.float32)
    problem, s, x = _point_problem(device, targets)
    problem.add_constraint(
        below_plane, [(s, [0])], 1, kind="inequality", data=wp.array(plane, dtype=wp.vec4, device=device)
    )
    result = ls.ConstrainedSolver().solve(problem)
    expected = targets.copy()
    expected[::2, 2] = b[::2]  # projected onto the plane
    test.assertTrue((result.status.numpy() == 1).all())
    test.assertLess(np.abs(x.numpy()[:, 0] - expected).max(), 1e-3)


def test_constraint_on_a_lie_group_state(test, device):
    """An SE(3) prior pulls the pose up; an equality keeps its position on z = 0."""
    rng = np.random.default_rng(10)
    E = 32
    targets = np.array([_random_element(ls.Manifold.SE3, rng, 0.5) for _ in range(E)])
    targets[:, 2, 3] = 1.0
    poses = wp.array(np.tile(np.eye(4), (E, 1, 1, 1)).astype(np.float32), dtype=wp.mat44, device=device)
    problem = ls.Problem(E)
    x = problem.add_states(poses, ls.Manifold.SE3)
    problem.add_prior(x, wp.array(targets[:, None].astype(np.float32), dtype=wp.mat44, device=device))
    problem.add_constraint(pose_on_ground, [(x, [0])], 1)
    with test.assertRaises(ValueError):  # constraints need the constrained solver
        ls.Solver().solve(problem)
    result = ls.ConstrainedSolver().solve(problem)
    solved = poses.numpy()[:, 0]
    test.assertTrue((result.status.numpy() == 1).all())
    test.assertLess(np.abs(solved[:, 2, 3]).max(), 1e-4)  # the constraint tolerance
    # The rotation and the in-plane position follow the prior.
    test.assertLess(np.abs(solved[:, :3, :3] - targets[:, :3, :3]).max(), 1e-3)
    test.assertLess(np.abs(solved[:, :2, 3] - targets[:, :2, 3]).max(), 1e-3)


# ---------------------------------------------------------------------------------------------
# Box bounds, shared data, warm starts, graph capture
# ---------------------------------------------------------------------------------------------


@wp.func
def sum_to_two(p: wp.vec2):
    """Return the residual 10 (p0 + p1 - 2): the components should sum to 2."""
    return vec1(10.0 * (p[0] + p[1] - 2.0))


def test_box_bounds_clamp_priors(test, device):
    """Priors pulling vector states out of their box stop at the bound.

    Free components follow the prior (vec3 states with per-component bounds, scalar states with
    per-state bounds) to float32 precision, though the clamped components keep most of the cost:
    the step test sums the cost reduction item by item.
    """
    rng = np.random.default_rng(10)
    E = 32
    targets = rng.uniform(-2.0, 2.0, size=(E, 4, 3))
    x = wp.zeros((E, 4), dtype=wp.vec3, device=device)
    scalars = wp.zeros((E, 4), dtype=float, device=device)
    lower, upper = np.array([-1.0, -0.5, -np.inf]), np.array([1.0, 0.5, 0.25])
    scalar_upper = np.array([0.1, 0.2, 0.3, 0.4])
    problem = ls.Problem(E)
    s = problem.add_states(x, ls.Manifold.VECTOR, lower=lower, upper=upper)
    v = problem.add_states(scalars, ls.Manifold.VECTOR, upper=scalar_upper)
    problem.add_prior(s, wp.array(targets.astype(np.float32), dtype=wp.vec3, device=device))
    problem.add_prior(v, wp.array(targets[:, :, 0].astype(np.float32), dtype=float, device=device))
    ls.Solver(max_iterations=40).solve(problem)
    solved = x.numpy()
    test.assertTrue(np.all(solved >= lower.astype(np.float32)) and np.all(solved <= upper.astype(np.float32)))
    test.assertLess(np.abs(solved - np.clip(targets, lower, upper)).max(), 1e-4)
    test.assertLess(np.abs(scalars.numpy() - np.minimum(targets[:, :, 0], scalar_upper)).max(), 1e-4)


def test_box_bounds_hold_a_coupled_component(test, device):
    """A bound that holds one component moves the optimum of the other.

    Minimizing 100 (p0 + p1 - 2)² + |p|² with p0 <= 0.2 gives p0 = 0.2, p1 = 180 / 101.
    """
    E = 8
    p = wp.zeros((E, 1), dtype=wp.vec2, device=device)
    problem = ls.Problem(E)
    s = problem.add_states(p, ls.Manifold.VECTOR, upper=[0.2, np.inf])
    problem.add_prior(s, wp.zeros((E, 1), dtype=wp.vec2, device=device))
    problem.add_custom(sum_to_two, [(s, [0])], 1)
    ls.Solver(max_iterations=50).solve(problem)
    test.assertLess(np.abs(p.numpy()[:, 0] - [0.2, 180.0 / 101.0]).max(), 1e-4)
    with test.assertRaises(ValueError):  # Lie groups take constraints, not box bounds
        ls.Problem(1).add_states(wp.zeros((1, 1), dtype=wp.mat33, device=device), ls.Manifold.SO3, upper=1.0)
    with test.assertRaises(ValueError):
        ls.Problem(1).add_states(wp.zeros((1, 2), dtype=float, device=device), lower=1.0, upper=0.0)


@wp.func
def offset_from(p: wp.vec3, anchor: wp.vec3):
    """Return p - anchor."""
    return p - anchor


@wp.func
def offset_from_jacobian(p: wp.vec3, anchor: wp.vec3):
    """Return d(p - anchor)/dp = I."""
    return wp.identity(3, dtype=float)


def test_shared_data(test, device):
    """Per-factor data given once, (factors,), equals the same data repeated per environment."""
    rng = np.random.default_rng(11)
    E, F = 16, 5
    anchors = rng.normal(size=(F, 3)).astype(np.float32)
    results = []
    for data in (
        wp.array(anchors, dtype=wp.vec3, device=device),
        wp.array(np.broadcast_to(anchors, (E, F, 3)).copy(), dtype=wp.vec3, device=device),
    ):
        x = wp.zeros((E, 1), dtype=wp.vec3, device=device)
        problem = ls.Problem(E)
        s = problem.add_states(x, ls.Manifold.VECTOR)
        problem.add_custom(offset_from, [(s, np.zeros(F, dtype=int))], 3, data=data, jacobian=offset_from_jacobian)
        ls.Solver(method="gauss_newton").solve(problem)  # linear, analytic Jacobian: one exact step
        results.append(x.numpy()[:, 0])
    test.assertLess(np.abs(results[0] - anchors.mean(axis=0)).max(), 1e-5)
    test.assertLess(np.abs(results[0] - results[1]).max(), 1e-6)


def test_constrained_warm_start(test, device):
    """A warm-started solve from a solution keeps its multipliers and is feasible in one outer iteration.

    A cold one restarts from zero multipliers and needs more. (The default tolerance: far tighter
    ones reach float32's limit, where the penalty escalates and the multipliers become noise.)
    """
    rng = np.random.default_rng(12)
    targets = rng.normal(size=(32, 3)) * 2.0
    outer = {}
    for warm in (True, False):
        problem, s, _ = _point_problem(device, targets)
        problem.add_constraint(on_unit_sphere, [(s, [0])], 1, jacobian=on_unit_sphere_jacobian)
        solver = ls.ConstrainedSolver(warm_start=warm)
        first = solver.solve(problem)
        test.assertTrue((first.status.numpy() == 1).all())
        test.assertTrue((first.iterations.numpy() >= first.outer_iterations.numpy()).all())
        again = solver.solve(problem)
        test.assertTrue((again.status.numpy() == 1).all())
        outer[warm] = again.outer_iterations.numpy()
    test.assertEqual(np.median(outer[True]), 1)
    test.assertLess(outer[True].mean(), outer[False].mean())


def test_graph_capture(test, device):
    """After one solve, converging solves can be captured in a graph and replayed.

    Their loops become conditional graph nodes: an unconstrained pose graph and a constrained
    problem match direct solves.
    """
    if not wp.is_conditional_graph_supported():
        test.skipTest("conditional graph nodes need CUDA 12.4+")
    rng = np.random.default_rng(13)
    targets = rng.normal(size=(32, 3)) * 2.0
    cases = []
    problem, x, _ = _chain_problem(ls.Manifold.SE3, 8, 6, rng, 0.3, device)
    cases.append((problem, x, ls.Solver(max_iterations=30)))
    problem, _, p = _point_problem(device, targets)
    problem.add_constraint(on_unit_sphere, [(problem.state_batches[0], [0])], 1)
    cases.append((problem, p, ls.ConstrainedSolver(constraint_tolerance=1e-5)))
    for problem, states, solver in cases:
        start = wp.clone(states)
        solver.solve(problem)
        direct = states.numpy()
        wp.copy(states, start)
        with wp.ScopedCapture(device) as capture:
            solver.solve(problem)
        wp.copy(states, start)
        wp.capture_launch(capture.graph)
        test.assertLess(np.abs(states.numpy() - direct).max(), 1e-5)


devices = get_cuda_test_devices() if HAVE_CUNLSDX else []


class TestLeastSquares(unittest.TestCase):
    pass


for _name, _func in [
    ("test_groups_recover_the_truth", test_groups_recover_the_truth),
    ("test_se3_pose_graph", test_se3_pose_graph),
    ("test_huber_rejects_outliers", test_huber_rejects_outliers),
    ("test_real_time_runs_a_fixed_count", test_real_time_runs_a_fixed_count),
    ("test_argument_checks", test_argument_checks),
    ("test_custom_point_to_point", test_custom_point_to_point),
    ("test_custom_two_slots_of_two_kinds", test_custom_two_slots_of_two_kinds),
    ("test_custom_factor_with_huber", test_custom_factor_with_huber),
    ("test_constraint_equality_sphere", test_constraint_equality_sphere),
    ("test_constraint_tight_tolerance_keeps_multipliers", test_constraint_tight_tolerance_keeps_multipliers),
    ("test_constraint_inequality_half_space", test_constraint_inequality_half_space),
    ("test_constraint_on_a_lie_group_state", test_constraint_on_a_lie_group_state),
    ("test_box_bounds_clamp_priors", test_box_bounds_clamp_priors),
    ("test_box_bounds_hold_a_coupled_component", test_box_bounds_hold_a_coupled_component),
    ("test_shared_data", test_shared_data),
    ("test_constrained_warm_start", test_constrained_warm_start),
    ("test_graph_capture", test_graph_capture),
]:
    add_function_test(TestLeastSquares, _name, _func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
