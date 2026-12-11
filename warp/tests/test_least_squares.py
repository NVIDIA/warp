# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of warp.optim.least_squares (batched LM / GN on manifolds, built on cuNLSDx)."""

import unittest

import numpy as np

import warp as wp
import warp.optim.least_squares as ls
from warp.tests.unittest_utils import *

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
    problem.add_factor(ls.PriorFactor(x[:], wp.array(truth.astype(np.float32), dtype=dtype, device=device)))
    between = wp.array(meas.astype(np.float32), dtype=dtype, device=device)
    problem.add_factor(ls.BetweenFactor(x[pairs[:, 0]], x[pairs[:, 1]], between))
    return problem, states, truth


def test_groups_recover_the_truth(test, device):
    rng = np.random.default_rng(1)
    for manifold in _DTYPES:
        with test.subTest(manifold=manifold.name):
            num_states = 4 if manifold != ls.Manifold.SL4 else 2
            problem, states, truth = _chain_problem(manifold, 16, num_states, rng, 0.2, device)
            result = ls.LevenbergMarquardtOptimizer(max_iterations=40).optimize(problem)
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
    for optimizer in (ls.LevenbergMarquardtOptimizer, ls.GaussNewtonOptimizer):
        with test.subTest(optimizer=optimizer.__name__):
            poses = wp.array(init.astype(np.float32), dtype=wp.mat44, device=device)
            problem = ls.Problem(E)
            x = problem.add_states(poses, ls.Manifold.SE3, constant=[0])
            between = wp.array(meas.astype(np.float32), dtype=wp.mat44, device=device)
            problem.add_factor(ls.BetweenFactor(x[pairs[:, 0]], x[pairs[:, 1]], between))
            result = optimizer(max_iterations=30).optimize(problem)
            test.assertLess(result.final_cost.numpy().max(), 1e-3)
            reason = result.reason.numpy()
            test.assertTrue(ls.Termination.is_converged(reason).all())  # every environment converged
            test.assertLess(np.abs(poses.numpy() - truth)[:, :, :3, 3].max(), 0.1)


def _quat_from_matrix(R):
    """Return the unit quaternion (x, y, z, w) of a rotation matrix, pivoting on its largest diagonal term."""
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(1.0 + t)
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0, 0.0, 0.0, (R[k, j] - R[j, k]) / s]
        q[i], q[j], q[k] = 0.25 * s, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s
    return np.array(q)


def _to_transforms(M):
    """(..., 4, 4) rigid matrices -> (..., 7) wp.transform values (p, q)."""
    flat = M.reshape(-1, 4, 4)
    out = np.array([np.concatenate([m[:3, 3], _quat_from_matrix(m[:3, :3])]) for m in flat])
    return out.reshape(*M.shape[:-2], 7)


def _to_matrices(T):
    """(..., 7) wp.transform values -> (..., 4, 4) rigid matrices."""
    flat = T.reshape(-1, 7)
    out = np.tile(np.eye(4), (flat.shape[0], 1, 1))
    for n, (px, py, pz, x, y, z, w) in enumerate(flat):
        out[n, :3, :3] = [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
        out[n, :3, 3] = [px, py, pz]
    return out.reshape(*T.shape[:-1], 4, 4)


def test_se3_transform_storage(test, device):
    """SE(3) states as wp.transform reach the poses of mat44 states.

    The pose graph is the same in both storages; the quaternions keep their sign (no flips between steps).
    """
    rng = np.random.default_rng(15)
    E, P = 32, 6
    truth = np.array([[_random_element(ls.Manifold.SE3, rng, 1.0) for _ in range(P)] for _ in range(E)])
    pairs = np.array([[p, (p + 1) % P] for p in range(P)])
    meas = np.array(
        [
            [_random_element(ls.Manifold.SE3, rng, 0.01) @ np.linalg.inv(truth[e, j]) @ truth[e, i] for i, j in pairs]
            for e in range(E)
        ]
    )
    init = truth @ np.array([[_random_element(ls.Manifold.SE3, rng, 0.2) for _ in range(P)] for _ in range(E)])
    solved = {}
    for dtype, values, measured, anchor in (
        (wp.mat44, init, meas, truth[:, :1]),
        (wp.transform, _to_transforms(init), _to_transforms(meas), _to_transforms(truth[:, :1])),
    ):
        poses = wp.array(values.astype(np.float32), dtype=dtype, device=device)
        problem = ls.Problem(E)
        x = problem.add_states(poses, ls.Manifold.SE3)
        problem.add_factor(ls.PriorFactor(x[[0]], wp.array(anchor.astype(np.float32), dtype=dtype, device=device)))
        between = wp.array(measured.astype(np.float32), dtype=dtype, device=device)
        problem.add_factor(ls.BetweenFactor(x[pairs[:, 0]], x[pairs[:, 1]], between))
        result = ls.LevenbergMarquardtOptimizer(max_iterations=40).optimize(problem)
        reason = result.reason.numpy()
        test.assertTrue(ls.Termination.is_converged(reason).all(), dtype)
        solved[dtype] = poses.numpy()
    transforms = solved[wp.transform]
    test.assertLess(np.abs(_to_matrices(transforms) - solved[wp.mat44]).max(), 1e-4)
    test.assertLess(np.abs(np.linalg.norm(transforms[..., 3:], axis=-1) - 1.0).max(), 1e-5)
    start = _to_transforms(init)[..., 3:]
    test.assertTrue((np.sum(transforms[..., 3:] * start, axis=-1) > 0.0).all())  # no sign flips


@wp.func
def transformed_point(pose: wp.transform, a: wp.vec3, b: wp.vec3) -> wp.vec3:
    """Return T a - b for a pose stored as wp.transform."""
    return wp.transform_point(pose, a) - b


def test_se3_transform_custom_factor(test, device):
    """A custom factor on wp.transform states (numeric Jacobians through the SE(3) update)."""
    rng = np.random.default_rng(16)
    E, K = 32, 8
    truth = np.array([_random_element(ls.Manifold.SE3, rng, 1.0) for _ in range(E)])
    a = rng.normal(size=(E, K, 3))
    b = np.einsum("eij,ekj->eki", truth[:, :3, :3], a) + truth[:, None, :3, 3]
    poses = wp.array(np.tile([0, 0, 0, 0, 0, 0, 1.0], (E, 1, 1)).astype(np.float32), dtype=wp.transform, device=device)
    problem = ls.Problem(E)
    x = problem.add_states(poses, ls.Manifold.SE3)
    data = tuple(wp.array(v.astype(np.float32), dtype=wp.vec3, device=device) for v in (a, b))
    problem.add_factor(ls.CustomFactor(transformed_point, x[0], data=data))
    ls.LevenbergMarquardtOptimizer(max_iterations=40).optimize(problem)
    test.assertLess(np.abs(_to_matrices(poses.numpy()[:, 0]) - truth).max(), 1e-4)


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
        measurements = wp.array(meas.astype(np.float32), dtype=wp.vec3, device=device)
        # Every factor pulls state 0.
        problem.add_factor(ls.PriorFactor(s[0], measurements), loss=ls.RobustLoss(kind, 0.1))
        ls.LevenbergMarquardtOptimizer(max_iterations=50).optimize(problem)
        errors[kind] = np.abs(x.numpy()[:, 0] - target).max()
    test.assertGreater(errors["trivial"], 1.0)
    test.assertLess(errors["huber"], 0.1)


def test_real_time_runs_a_fixed_count(test, device):
    rng = np.random.default_rng(4)
    problem, _, _ = _chain_problem(ls.Manifold.SE2, 8, 5, rng, 0.2, device)
    result = ls.LevenbergMarquardtOptimizer(max_iterations=7, real_time=True).optimize(problem)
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
    big.add_factor(ls.PriorFactor(x[:], wp.zeros((1, 30), dtype=wp.mat44, device=device)))
    with test.assertRaises(ValueError):  # 180 unknowns > the dense tile limit
        ls.LevenbergMarquardtOptimizer().optimize(big)


# ---------------------------------------------------------------------------------------------
# Custom factors (residuals written as Warp functions)
# ---------------------------------------------------------------------------------------------

mat36 = wp.types.matrix(shape=(3, 6), dtype=float)


@wp.func
def _rotation(X: wp.mat44):
    return wp.mat33(X[0, 0], X[0, 1], X[0, 2], X[1, 0], X[1, 1], X[1, 2], X[2, 0], X[2, 1], X[2, 2])


@wp.func
def point_to_point(X: wp.mat44, a: wp.vec3, b: wp.vec3) -> wp.vec3:
    """R = R a + t - b."""
    return _rotation(X) * a + wp.vec3(X[0, 3], X[1, 3], X[2, 3]) - b


@wp.func
def point_to_point_jacobian(X: wp.mat44, a: wp.vec3, b: wp.vec3):
    """dr/d[phi, rho] under X Exp(delta): [-R [a]x | R]."""
    R = _rotation(X)
    left = -R * wp.skew(a)
    J = mat36()
    for i in range(3):
        for j in range(3):
            J[i, j] = left[i, j]
            J[i, 3 + j] = R[i, j]
    return J


@wp.func
def body_frame_point(X: wp.mat44, p: wp.vec3, observed: wp.vec3) -> wp.vec3:
    """Return the residual of landmark p seen from pose X: Rᵀ (p - t) - observed."""
    return wp.transpose(_rotation(X)) * (p - wp.vec3(X[0, 3], X[1, 3], X[2, 3])) - observed


def test_custom_point_to_point(test, device):
    """Numeric and analytic Jacobians both recover the pose aligning 6 point pairs."""
    rng = np.random.default_rng(5)
    E, K = 32, 6
    truth = np.array([_random_element(ls.Manifold.SE3, rng, 1.0) for _ in range(E)])
    a = rng.normal(size=(E, K, 3))
    b = np.einsum("eij,ekj->eki", truth[:, :3, :3], a) + truth[:, None, :3, 3]
    a, b = (wp.array(v.astype(np.float32), dtype=wp.vec3, device=device) for v in (a, b))
    init = np.array([truth[e] @ _random_element(ls.Manifold.SE3, rng, 0.3) for e in range(E)])
    solutions = {}
    for name, jacobian in (("numeric", None), ("analytic", point_to_point_jacobian)):
        poses = wp.array(init[:, None].astype(np.float32), dtype=wp.mat44, device=device)
        problem = ls.Problem(E)
        x = problem.add_states(poses, ls.Manifold.SE3)
        problem.add_factor(ls.CustomFactor(point_to_point, x[0], data=(a, b), jacobian=jacobian))
        result = ls.LevenbergMarquardtOptimizer(max_iterations=30).optimize(problem)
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
    problem.add_factor(ls.PriorFactor(x[:], wp.array(poses_true.astype(np.float32), dtype=wp.mat44, device=device)))
    observations = wp.array(obs.astype(np.float32), dtype=wp.vec3, device=device)
    problem.add_factor(ls.CustomFactor(body_frame_point, [x[pose_idx], p[point_idx]], data=observations))
    result = ls.LevenbergMarquardtOptimizer(max_iterations=40).optimize(problem)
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
    a, b = (wp.array(v.astype(np.float32), dtype=wp.vec3, device=device) for v in (a, b))
    poses = wp.array(np.tile(np.eye(4), (E, 1, 1, 1)).astype(np.float32), dtype=wp.mat44, device=device)
    problem = ls.Problem(E)
    x = problem.add_states(poses, ls.Manifold.SE3)
    problem.add_factor(ls.CustomFactor(point_to_point, x[0], data=(a, b)), loss=ls.RobustLoss("cauchy", 0.1))
    ls.LevenbergMarquardtOptimizer(max_iterations=60).optimize(problem)
    test.assertLess(np.abs(poses.numpy()[:, 0] - truth)[:, :3, 3].max(), 0.05)


# ---------------------------------------------------------------------------------------------
# Constraints (augmented Lagrangian)
# ---------------------------------------------------------------------------------------------

vec1 = wp.types.vector(length=1, dtype=float)
mat13 = wp.types.matrix(shape=(1, 3), dtype=float)


@wp.func
def on_unit_sphere(p: wp.vec3) -> float:
    """Return the constraint value |p|² - 1 (equality)."""
    return wp.dot(p, p) - 1.0


@wp.func
def on_unit_sphere_jacobian(p: wp.vec3):
    """Return d(|p|² - 1)/dp = 2 pᵀ."""
    return mat13(2.0 * p[0], 2.0 * p[1], 2.0 * p[2])


@wp.func
def below_plane(p: wp.vec3, plane: wp.vec4) -> vec1:
    """Return the constraint value n·p - b (inequality: n·p <= b)."""
    return vec1(plane[0] * p[0] + plane[1] * p[1] + plane[2] * p[2] - plane[3])


@wp.func
def pose_on_ground(X: wp.mat44) -> vec1:
    """Return the constraint value t_z (equality: the pose's position on the plane z = 0)."""
    return vec1(X[2, 3])


def _point_problem(device, targets):
    E = targets.shape[0]
    x = wp.array(np.zeros((E, 1, 3), dtype=np.float32), dtype=wp.vec3, device=device)
    problem = ls.Problem(E)
    s = problem.add_states(x, ls.Manifold.VECTOR)
    problem.add_factor(
        ls.PriorFactor(s[0], wp.array(targets[:, None].astype(np.float32), dtype=wp.vec3, device=device))
    )
    return problem, s, x


def test_constraint_equality_sphere(test, device):
    """Closest point on the unit sphere to each target, numeric and analytic constraint Jacobians."""
    rng = np.random.default_rng(8)
    targets = rng.normal(size=(64, 3)) * 2.0
    expected = targets / np.linalg.norm(targets, axis=1, keepdims=True)
    for jacobian in (None, on_unit_sphere_jacobian):
        problem, s, x = _point_problem(device, targets)
        problem.add_constraint(ls.CustomFactor(on_unit_sphere, s[0], jacobian=jacobian), kind="equality")
        result = ls.AugmentedLagrangianOptimizer(constraint_tolerance=1e-5).optimize(problem)
        test.assertTrue((result.reason.numpy() == ls.Termination.FEASIBLE).all())
        test.assertLess(result.violation.numpy().max(), 1e-5)
        test.assertLess(np.abs(x.numpy()[:, 0] - expected).max(), 1e-3)
        # The result reports the objective (the priors) before and after: |t|² / 2, then (|t| - 1)² / 2.
        norms = np.linalg.norm(targets, axis=1)
        test.assertTrue(result.converged().all())
        test.assertLess(np.abs(result.initial_cost.numpy() - 0.5 * norms**2).max(), 1e-4)
        test.assertLess(np.abs(result.final_cost.numpy() - 0.5 * (norms - 1.0) ** 2).max(), 1e-3)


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
    problem.add_constraint(ls.CustomFactor(on_unit_sphere, s[0], jacobian=on_unit_sphere_jacobian))
    optimizer = ls.AugmentedLagrangianOptimizer(constraint_tolerance=1e-5)
    result = optimizer.optimize(problem)
    test.assertTrue((result.reason.numpy() == ls.Termination.FEASIBLE).all())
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
    planes = wp.array(plane, dtype=wp.vec4, device=device)
    problem.add_constraint(ls.CustomFactor(below_plane, s[0], planes), kind="inequality")
    result = ls.AugmentedLagrangianOptimizer().optimize(problem)
    expected = targets.copy()
    expected[::2, 2] = b[::2]  # projected onto the plane
    test.assertTrue((result.reason.numpy() == ls.Termination.FEASIBLE).all())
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
    problem.add_factor(
        ls.PriorFactor(x[0], wp.array(targets[:, None].astype(np.float32), dtype=wp.mat44, device=device))
    )
    problem.add_constraint(ls.CustomFactor(pose_on_ground, x[0]))
    with test.assertRaises(ValueError):  # constraints need the augmented Lagrangian
        ls.LevenbergMarquardtOptimizer().optimize(problem)
    result = ls.AugmentedLagrangianOptimizer().optimize(problem)
    solved = poses.numpy()[:, 0]
    test.assertTrue((result.reason.numpy() == ls.Termination.FEASIBLE).all())
    test.assertLess(np.abs(solved[:, 2, 3]).max(), 1e-4)  # the constraint tolerance
    # The rotation and the in-plane position follow the prior.
    test.assertLess(np.abs(solved[:, :3, :3] - targets[:, :3, :3]).max(), 1e-3)
    test.assertLess(np.abs(solved[:, :2, 3] - targets[:, :2, 3]).max(), 1e-3)


# ---------------------------------------------------------------------------------------------
# Box bounds, shared data, warm starts, graph capture
# ---------------------------------------------------------------------------------------------


def test_builtin_factor_as_constraint(test, device):
    """Any factor is a constraint: a between factor holds two points one offset apart.

    Two vector states pulled toward their targets, with l - r - δ = 0: the solution splits the
    misfit evenly, l = (t_l + t_r + δ) / 2, r = l - δ.
    """
    rng = np.random.default_rng(15)
    E = 32
    targets = rng.normal(size=(E, 2, 3))
    offsets = rng.normal(size=(E, 1, 3))
    x = wp.zeros((E, 2), dtype=wp.vec3, device=device)
    problem = ls.Problem(E)
    p = problem.add_states(x, ls.Manifold.VECTOR)
    problem.add_factor(ls.PriorFactor(p[:], wp.array(targets.astype(np.float32), dtype=wp.vec3, device=device)))
    delta = wp.array(offsets.astype(np.float32), dtype=wp.vec3, device=device)
    problem.add_constraint(ls.BetweenFactor(p[0], p[1], delta))
    result = ls.AugmentedLagrangianOptimizer(constraint_tolerance=1e-5).optimize(problem)
    test.assertTrue((result.reason.numpy() == ls.Termination.FEASIBLE).all())
    left = 0.5 * (targets[:, 0] + targets[:, 1] + offsets[:, 0])
    solved = x.numpy()
    test.assertLess(np.abs(solved[:, 0] - left).max(), 1e-3)
    test.assertLess(np.abs(solved[:, 1] - (left - offsets[:, 0])).max(), 1e-3)


@wp.func
def sum_to_two(p: wp.vec2) -> float:
    """Return the residual 10 (p0 + p1 - 2): the components should sum to 2."""
    return 10.0 * (p[0] + p[1] - 2.0)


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
    problem.add_factor(ls.PriorFactor(s[:], wp.array(targets.astype(np.float32), dtype=wp.vec3, device=device)))
    problem.add_factor(ls.PriorFactor(v[:], wp.array(targets[:, :, 0].astype(np.float32), dtype=float, device=device)))
    ls.LevenbergMarquardtOptimizer(max_iterations=40).optimize(problem)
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
    problem.add_factor(ls.PriorFactor(s[0], wp.zeros((E, 1), dtype=wp.vec2, device=device)))
    problem.add_factor(ls.CustomFactor(sum_to_two, s[0]))
    ls.LevenbergMarquardtOptimizer(max_iterations=50).optimize(problem)
    test.assertLess(np.abs(p.numpy()[:, 0] - [0.2, 180.0 / 101.0]).max(), 1e-4)
    with test.assertRaises(ValueError):  # Lie groups take constraints, not box bounds
        ls.Problem(1).add_states(wp.zeros((1, 1), dtype=wp.mat33, device=device), ls.Manifold.SO3, upper=1.0)
    with test.assertRaises(ValueError):
        ls.Problem(1).add_states(wp.zeros((1, 2), dtype=float, device=device), lower=1.0, upper=0.0)


@wp.func
def offset_from(p: wp.vec3, anchor: wp.vec3) -> wp.vec3:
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
        problem.add_factor(ls.CustomFactor(offset_from, s[0], data, jacobian=offset_from_jacobian))
        ls.GaussNewtonOptimizer().optimize(problem)  # linear, analytic Jacobian: one exact step
        results.append(x.numpy()[:, 0])
    test.assertLess(np.abs(results[0] - anchors.mean(axis=0)).max(), 1e-5)
    test.assertLess(np.abs(results[0] - results[1]).max(), 1e-6)


@wp.struct
class Anchor:
    position: wp.vec3
    weight: float


@wp.func
def weighted_offset(p: wp.vec3, anchor: Anchor, scale: float, shift: wp.vec3) -> wp.vec3:
    """Return scale * weight * (p - position - shift): three data arrays of three dtypes."""
    return scale * anchor.weight * (p - anchor.position - shift)


@wp.func
def weighted_offset_jacobian(p: wp.vec3, anchor: Anchor, scale: float, shift: wp.vec3) -> wp.mat33:
    """Return the Jacobian of weighted_offset, scale * weight * I."""
    return scale * anchor.weight * wp.identity(n=3, dtype=float)


def test_single_state_batch_and_slots(test, device):
    """One-state batches, slots and the convergence report.

    A 1D state array is one state per environment, solved in place; batch[0] is the slot
    (batch, 0); OptimizationResult.converged() reads the Termination codes.
    """
    rng = np.random.default_rng(12)
    E, F = 16, 5
    anchors = wp.array(rng.normal(size=(F, 3)).astype(np.float32), dtype=wp.vec3, device=device)
    solutions = []
    for one_dimensional in (True, False):
        x = wp.zeros(E if one_dimensional else (E, 1), dtype=wp.vec3, device=device)
        problem = ls.Problem(E)
        s = problem.add_states(x, ls.Manifold.VECTOR)
        slot = s[0] if one_dimensional else (s, 0)
        problem.add_factor(ls.CustomFactor(offset_from, slot, anchors, jacobian=offset_from_jacobian))
        result = ls.GaussNewtonOptimizer().optimize(problem)  # linear: one exact step
        test.assertTrue(result.converged().all())
        test.assertTrue(ls.Termination.is_converged(result.reason).all())
        solutions.append(x.numpy().reshape(E, 3))
    test.assertLess(np.abs(solutions[0] - solutions[1]).max(), 1e-6)
    test.assertLess(np.abs(solutions[0] - anchors.numpy().mean(axis=0)).max(), 1e-4)


def test_custom_data_arrays(test, device):
    """Data arrays of any dtype, shared or per environment, reach the residual and its Jacobian in order.

    The arrays are a struct, a float and a vector.
    """
    rng = np.random.default_rng(12)
    E, F = 8, 6
    positions = rng.normal(size=(F, 3)).astype(np.float32)
    weights = rng.uniform(0.5, 2.0, F).astype(np.float32)
    scales = rng.uniform(0.5, 2.0, F).astype(np.float32)
    shifts = rng.normal(size=(E, F, 3)).astype(np.float32)
    host = []
    for f in range(F):
        a = Anchor()
        a.position, a.weight = wp.vec3(*positions[f]), float(weights[f])
        host.append(a)
    anchors = wp.array(host, dtype=Anchor, device=device)
    x = wp.zeros((E, 1), dtype=wp.vec3, device=device)
    problem = ls.Problem(E)
    s = problem.add_states(x, ls.Manifold.VECTOR)
    data = (
        anchors,  # (factors,): shared
        wp.array(scales, dtype=float, device=device),  # (factors,): shared
        wp.array(shifts, dtype=wp.vec3, device=device),  # (environments, factors)
    )
    # Exact Jacobian: a numeric one in float32 moves the optimum by ~1e-4 (Gauss-Newton converges
    # where J̃ᵀr = 0 for the approximate J̃).
    problem.add_factor(ls.CustomFactor(weighted_offset, s[0], data=data, jacobian=weighted_offset_jacobian))
    ls.GaussNewtonOptimizer().optimize(problem)
    w2 = (weights * scales) ** 2
    expected = np.einsum("f,efi->ei", w2, positions[None] + shifts) / w2.sum()
    test.assertLess(np.abs(x.numpy()[:, 0] - expected).max(), 1e-5)


@wp.func
def untyped_offset(p: wp.vec3, anchor: wp.vec3):
    """Return p - anchor, without a return type."""
    return p - anchor


def test_custom_argument_checks(test, device):
    """Clear errors for an untyped residual, mismatched data, non-arrays and slot shapes."""
    E, F = 2, 3
    problem = ls.Problem(E)
    s = problem.add_states(wp.zeros((E, 1), dtype=wp.vec3, device=device), ls.Manifold.VECTOR)
    x = problem.add_states(wp.zeros((E, 1), dtype=wp.mat44, device=device), ls.Manifold.SE3)
    anchors = wp.zeros(F, dtype=wp.vec3, device=device)
    with test.assertRaises(TypeError):  # no return type: the residual dimension is unknown
        ls.CustomFactor(untyped_offset, s[0], data=anchors)
    with test.assertRaises(TypeError):  # a residual that is not a @wp.func
        ls.CustomFactor(lambda p, a: p - a, s[0], data=anchors)
    with test.assertRaises(ValueError):  # data arrays of different factor counts
        mismatched = (anchors, wp.zeros(F + 1, dtype=wp.vec3, device=device))
        problem.add_factor(ls.CustomFactor(point_to_point, x[0], data=mismatched))
    with test.assertRaises(TypeError):  # a NumPy array, not a wp.array
        problem.add_factor(ls.CustomFactor(offset_from, s[0], data=np.zeros((F, 3), dtype=np.float32)))
    with test.assertRaises(ValueError):  # more than four data arrays
        problem.add_factor(ls.CustomFactor(offset_from, s[0], data=(anchors,) * 5))
    with test.assertRaises(ValueError):  # an index array whose length is not the factor count
        problem.add_factor(ls.CustomFactor(offset_from, s[[0, 0]], data=anchors))
    with test.assertRaises(TypeError):  # a bare batch, not a slot
        problem.add_factor(ls.CustomFactor(offset_from, s, data=anchors))
    with test.assertRaises(TypeError):  # not a factor
        problem.add_factor(offset_from)
    with test.assertRaises(ValueError):  # a between factor on two state kinds
        problem.add_factor(ls.BetweenFactor(s[0], x[0], wp.zeros((E, 1), dtype=wp.vec3, device=device)))


# ---------------------------------------------------------------------------------------------
# Custom manifolds
# ---------------------------------------------------------------------------------------------


@wp.func
def sphere_plus(x: wp.vec3, delta: wp.vec2) -> wp.vec3:
    """Move the unit vector x along the sphere: delta in a tangent basis at x, along a great circle."""
    a = wp.vec3(1.0, 0.0, 0.0)
    if wp.abs(x[0]) > 0.9:
        a = wp.vec3(0.0, 1.0, 0.0)
    b1 = wp.normalize(wp.cross(x, a))
    b2 = wp.cross(x, b1)
    v = delta[0] * b1 + delta[1] * b2
    angle = wp.length(v)
    if angle < 1.0e-8:
        return wp.normalize(x + v)
    return wp.normalize(wp.cos(angle) * x + (wp.sin(angle) / angle) * v)


@wp.func
def quat_plus(q: wp.quat, delta: wp.vec3) -> wp.quat:
    """Rotate the unit quaternion q by Exp(delta) on the right."""
    angle = wp.length(delta)
    if angle < 1.0e-8:
        return wp.normalize(q * wp.quat(0.5 * delta[0], 0.5 * delta[1], 0.5 * delta[2], 1.0))
    return q * wp.quat_from_axis_angle(delta / angle, angle)


@wp.func
def rotated_point(q: wp.quat, a: wp.vec3, b: wp.vec3) -> wp.vec3:
    """Return q a q* - b."""
    return wp.quat_rotate(q, a) - b


SPHERE = ls.CustomManifold(sphere_plus)
QUATERNION = ls.CustomManifold(quat_plus)


@wp.func
def distance_to_plane(normal: wp.vec3, point: wp.vec3) -> float:
    """Return n · p: the distance of p to the plane through the origin with unit normal n."""
    return wp.dot(normal, point)


def test_custom_manifold_sphere(test, device):
    """Plane normals as unit vectors (vec3 storage, tangent 2), fitted to points on each plane."""
    rng = np.random.default_rng(13)
    E, K = 64, 10
    normals = rng.normal(size=(E, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    basis = np.stack([np.linalg.svd(n[None])[2][1:] for n in normals])  # (E, 2, 3): spans each plane
    points = np.einsum("ekj,ejd->ekd", rng.normal(size=(E, K, 2)), basis)
    start = normals + rng.normal(size=(E, 3)) * 0.3
    start /= np.linalg.norm(start, axis=1, keepdims=True)
    x = wp.array(start[:, None].astype(np.float32), dtype=wp.vec3, device=device)
    problem = ls.Problem(E)
    s = problem.add_states(x, SPHERE)
    test.assertEqual(s.tangent, 2)
    planes = wp.array(points.astype(np.float32), dtype=wp.vec3, device=device)
    problem.add_factor(ls.CustomFactor(distance_to_plane, s[0], planes))
    ls.LevenbergMarquardtOptimizer(max_iterations=30).optimize(problem)
    solved = x.numpy()[:, 0]
    test.assertLess(np.abs(np.linalg.norm(solved, axis=1) - 1.0).max(), 1e-5)  # stays on the sphere
    test.assertLess((1.0 - np.abs(np.sum(solved * normals, axis=1))).max(), 1e-6)  # n and -n: one plane


def test_custom_manifold_quaternion(test, device):
    """Unit quaternions (wp.quat, tangent 3) aligning point sets: recover each rotation."""
    rng = np.random.default_rng(14)
    E, K = 32, 8
    truth = rng.normal(size=(E, 4))
    truth /= np.linalg.norm(truth, axis=1, keepdims=True)  # (x, y, z, w)

    def matrix(q):
        x, y, z, w = q
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )

    a = rng.normal(size=(E, K, 3))
    b = np.stack([a[e] @ matrix(truth[e]).T for e in range(E)])
    q = wp.array(np.tile([0.0, 0.0, 0.0, 1.0], (E, 1, 1)).astype(np.float32), dtype=wp.quat, device=device)
    problem = ls.Problem(E)
    s = problem.add_states(q, QUATERNION)
    data = tuple(wp.array(v.astype(np.float32), dtype=wp.vec3, device=device) for v in (a, b))
    problem.add_factor(ls.CustomFactor(rotated_point, s[0], data=data))
    ls.LevenbergMarquardtOptimizer(max_iterations=40).optimize(problem)
    solved = q.numpy()[:, 0]
    test.assertLess(np.abs(np.linalg.norm(solved, axis=1) - 1.0).max(), 1e-5)
    test.assertLess((1.0 - np.abs(np.sum(solved * truth, axis=1))).max(), 1e-6)  # q and -q: one rotation


@wp.func
def untyped_plus(x: wp.vec3, delta: wp.vec2):
    return x


def test_custom_manifold_checks(test, device):
    """A custom manifold needs a typed plus, matching states, and custom factors."""
    with test.assertRaises(TypeError):  # no return type
        ls.CustomManifold(untyped_plus)
    with test.assertRaises(TypeError):  # not a @wp.func
        ls.CustomManifold(lambda x, d: x)
    problem = ls.Problem(2)
    with test.assertRaises(TypeError):  # states of another dtype
        problem.add_states(wp.zeros((2, 1), dtype=wp.vec4, device=device), SPHERE)
    with test.assertRaises(ValueError):  # box bounds are for VECTOR states
        problem.add_states(wp.zeros((2, 1), dtype=wp.vec3, device=device), SPHERE, lower=-1.0)
    s = problem.add_states(wp.zeros((2, 1), dtype=wp.vec3, device=device), SPHERE)
    with test.assertRaises(TypeError):  # built-in factors need built-in manifolds
        problem.add_factor(ls.PriorFactor(s[0], wp.zeros((2, 1), dtype=wp.vec3, device=device)))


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
        problem.add_constraint(ls.CustomFactor(on_unit_sphere, s[0], jacobian=on_unit_sphere_jacobian))
        optimizer = ls.AugmentedLagrangianOptimizer(warm_start=warm)
        first = optimizer.optimize(problem)
        test.assertTrue((first.reason.numpy() == ls.Termination.FEASIBLE).all())
        test.assertTrue((first.iterations.numpy() >= first.outer_iterations.numpy()).all())
        again = optimizer.optimize(problem)
        test.assertTrue((again.reason.numpy() == ls.Termination.FEASIBLE).all())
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
    cases.append((problem, x, ls.LevenbergMarquardtOptimizer(max_iterations=30)))
    problem, _, p = _point_problem(device, targets)
    problem.add_constraint(ls.CustomFactor(on_unit_sphere, problem.state_batches[0][0]))
    cases.append((problem, p, ls.AugmentedLagrangianOptimizer(constraint_tolerance=1e-5)))
    for problem, states, optimizer in cases:
        start = wp.clone(states)
        optimizer.optimize(problem)
        direct = states.numpy()
        wp.copy(states, start)
        with wp.ScopedCapture(device) as capture:
            optimizer.optimize(problem)
        wp.copy(states, start)
        wp.capture_launch(capture.graph)
        test.assertLess(np.abs(states.numpy() - direct).max(), 1e-5)


devices = get_cuda_test_devices()


class TestLeastSquares(unittest.TestCase):
    pass


for _name, _func in [
    ("test_groups_recover_the_truth", test_groups_recover_the_truth),
    ("test_se3_pose_graph", test_se3_pose_graph),
    ("test_se3_transform_storage", test_se3_transform_storage),
    ("test_se3_transform_custom_factor", test_se3_transform_custom_factor),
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
    ("test_builtin_factor_as_constraint", test_builtin_factor_as_constraint),
    ("test_box_bounds_clamp_priors", test_box_bounds_clamp_priors),
    ("test_box_bounds_hold_a_coupled_component", test_box_bounds_hold_a_coupled_component),
    ("test_shared_data", test_shared_data),
    ("test_single_state_batch_and_slots", test_single_state_batch_and_slots),
    ("test_custom_data_arrays", test_custom_data_arrays),
    ("test_custom_argument_checks", test_custom_argument_checks),
    ("test_custom_manifold_sphere", test_custom_manifold_sphere),
    ("test_custom_manifold_quaternion", test_custom_manifold_quaternion),
    ("test_custom_manifold_checks", test_custom_manifold_checks),
    ("test_constrained_warm_start", test_constrained_warm_start),
    ("test_graph_capture", test_graph_capture),
]:
    add_function_test(TestLeastSquares, _name, _func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
