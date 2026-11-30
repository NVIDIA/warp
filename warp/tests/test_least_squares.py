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


devices = get_cuda_test_devices() if HAVE_CUNLSDX else []


class TestLeastSquares(unittest.TestCase):
    pass


for _name, _func in [
    ("test_groups_recover_the_truth", test_groups_recover_the_truth),
    ("test_se3_pose_graph", test_se3_pose_graph),
    ("test_huber_rejects_outliers", test_huber_rejects_outliers),
    ("test_real_time_runs_a_fixed_count", test_real_time_runs_a_fixed_count),
    ("test_argument_checks", test_argument_checks),
]:
    add_function_test(TestLeastSquares, _name, _func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
