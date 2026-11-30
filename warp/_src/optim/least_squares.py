# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batched nonlinear least squares on manifolds, built on cuNLSDx device functions.

Many independent problems of one shape (environments: one inverse-kinematics or pose-graph
problem per robot or scene) are solved together. Every environment has the same states and
factors, with its own values; each one's normal equations are a small dense system solved by
Warp's tile Cholesky (cuSolverDx) in one thread block.

The per-item math is cuNLSDx's (header-only CUDA, ``cunlsdx/cunlsdx.cuh``): Lie-group priors and
betweens (``cunlsdx::factor::*Linearize``), robust losses (``cunlsdx::loss``), the normal
equations (``cunlsdx::normal::ScatterItemWarp`` into ``DenseStorage``), the manifold update
(``cunlsdx::manifold``) and Levenberg-Marquardt / Gauss-Newton step control
(``cunlsdx::step``). This module only orchestrates: it allocates the arrays, launches the kernels
and runs the iteration loop.

Layout of this file: cuNLSDx headers; manifolds and losses; native snippets (the calls into
cuNLSDx); kernels; states, factors and the problem; the solver.
"""

from __future__ import annotations

import enum
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

import warp as wp

__all__ = [
    "Manifold",
    "Problem",
    "RobustLoss",
    "SolveResult",
    "Solver",
    "StateBatch",
    "set_cunlsdx_include_dir",
]

# ---------------------------------------------------------------------------------------------
# cuNLSDx headers
# ---------------------------------------------------------------------------------------------

_include_dir: str | None = os.environ.get("CUNLSDX_INCLUDE_DIR")


def set_cunlsdx_include_dir(path: str) -> None:
    """Sets the directory that holds ``cunlsdx/cunlsdx.cuh`` (default: ``$CUNLSDX_INCLUDE_DIR``)."""
    global _include_dir
    if not os.path.isfile(os.path.join(path, "cunlsdx", "cunlsdx.cuh")):
        raise FileNotFoundError(
            f"set_cunlsdx_include_dir: {path} has no cunlsdx/cunlsdx.cuh. "
            "Fix: pass the cuNLSDx include directory (cunlsdx/include in the cuNLS repository)."
        )
    _include_dir = os.path.abspath(path)
    _apply_build_options(wp.get_module(__name__))


def _build_options() -> wp.ModuleBuildOptions:
    if _include_dir is None:
        raise RuntimeError(
            "warp.optim.least_squares: the cuNLSDx headers are not set. "
            "Fix: set CUNLSDX_INCLUDE_DIR or call set_cunlsdx_include_dir(path)."
        )
    # Every cuNLSDx header is a build dependency (content-hashed), so editing or upgrading cuNLSDx
    # recompiles the module instead of reusing a stale kernel cache.
    headers = sorted(
        os.path.join(root, name)
        for root, _, names in os.walk(os.path.join(_include_dir, "cunlsdx"))
        for name in names
        if name.endswith((".h", ".cuh"))
    )
    return wp.ModuleBuildOptions(
        extra_build_dependencies=headers,
        extra_cuda_include_dirs=[_include_dir],
        # Only the modules this file calls: the umbrella cunlsdx.cuh also brings every factor
        # family (IMU, kinematics, ...), which NVRTC would parse for nothing.
        extra_cuda_preamble="".join(
            f'#include "cunlsdx/{h}"\n'
            for h in (
                "factor/prior.cuh",
                "factor/between.cuh",
                "manifold/plus.cuh",
                "loss/robust_loss.cuh",
                "normal/assembly.cuh",
                "normal/curvature.cuh",
                "step/lm_gn.cuh",
            )
        ),
    )


def _apply_build_options(module: Any) -> None:
    if _include_dir is not None:
        # No adjoints: the solver differentiates analytically (cuNLSDx Jacobians), never through Warp.
        wp.set_module_options({"extra_build_options": _build_options(), "enable_backward": False}, module=module)


# ---------------------------------------------------------------------------------------------
# Manifolds and losses
# ---------------------------------------------------------------------------------------------


class Manifold(enum.IntEnum):
    """The kind of a state batch: its storage (``dtype``) and its tangent size."""

    VECTOR = 0  #: float32 or wp.vecN; tangent N.
    SO2 = 1  #: wp.mat22 rotation; tangent 1.
    SO3 = 2  #: wp.mat33 rotation; tangent 3.
    SE2 = 3  #: wp.mat33 [R t; 0 1]; tangent 3 ([v, θ]).
    SE3 = 4  #: wp.mat44 [R t; 0 1]; tangent 6 ([φ, rho]).
    SIM2 = 5  #: wp.mat33 [R t; 0 1/s]; tangent 4.
    SIM3 = 6  #: wp.mat44 [R t; 0 1/s]; tangent 7.
    SL4 = 7  #: wp.mat44 of determinant 1; tangent 15.


# (ambient floats, tangent size) of the groups; VECTOR depends on the dtype.
_GROUPS = {
    Manifold.SO2: (4, 1),
    Manifold.SO3: (9, 3),
    Manifold.SE2: (9, 3),
    Manifold.SE3: (16, 6),
    Manifold.SIM2: (9, 4),
    Manifold.SIM3: (16, 7),
    Manifold.SL4: (16, 15),
}


@dataclass(frozen=True)
class RobustLoss:
    """A robust loss rho(s) of the squared residual norm s (cuNLSDx ``loss``).

    Args:
        kind: ``"trivial"`` (rho = s), ``"huber"`` or ``"cauchy"``.
        scale: The residual norm where the loss starts to bend.
    """

    kind: str = "trivial"
    scale: float = 1.0

    def _code(self) -> tuple[int, float, float]:
        k = self.scale
        if self.kind == "trivial":
            return 0, 0.0, 0.0
        if self.kind == "huber":
            return 1, k, 0.0
        if self.kind == "cauchy":
            return 2, k * k, 1.0 / (k * k)
        raise ValueError(f"RobustLoss: unknown kind {self.kind!r}. Fix: use 'trivial', 'huber' or 'cauchy'.")


# ---------------------------------------------------------------------------------------------
# Native snippets: the calls into cuNLSDx
# ---------------------------------------------------------------------------------------------

_WARPS = 8  # warps per block of the assembly kernel (block_dim 256)

_LINEARIZE = r"""
// One item of a prior (kind 0) or between (kind 1) batch: residual, Jacobian (with_jac), robust
// loss, and the item's cost added to cost[env].
const int env = t / num_factors, f = t % num_factors;
const float *X = sa.data + (static_cast<size_t>(env) * na + ia.data[f]) * ambient;
const float *Y = kind == 1 ? sb.data + (static_cast<size_t>(env) * nb + ib.data[f]) * ambient : nullptr;
const float *Z = meas.data + (static_cast<size_t>(env) * num_factors + f) * ambient;
const int m = tangent, cols = (kind + 1) * tangent;
float *r = residuals.data + static_cast<size_t>(t) * m;
float *J = with_jac ? jacobians.data + static_cast<size_t>(t) * m * cols : nullptr;
using namespace cunlsdx::factor;
if (kind == 0) {
  switch (manifold) {
    case 0: VectorPriorLinearize(X, Z, ambient, r, J); break;
    case 1: SO2PriorLinearize(X, Z, r, J); break;
    case 2: SO3PriorLinearize(X, Z, r, J); break;
    case 3: SE2PriorLinearize(X, Z, r, J); break;
    case 4: SE3PriorLinearize(X, Z, r, J); break;
    case 5: Sim2PriorLinearize(X, Z, r, J); break;
    case 6: Sim3PriorLinearize(X, Z, r, J); break;
    case 7: SL4PriorLinearize(X, Z, r, J); break;
  }
} else {
  switch (manifold) {
    case 0: VectorBetweenLinearize(X, Y, Z, ambient, r, J); break;
    case 1: SO2BetweenLinearize(X, Y, Z, r, J); break;
    case 2: SO3BetweenLinearize(X, Y, Z, r, J); break;
    case 3: SE2BetweenLinearize(X, Y, Z, r, J); break;
    case 4: SE3BetweenLinearize(X, Y, Z, r, J); break;
    case 5: Sim2BetweenLinearize(X, Y, Z, r, J); break;
    case 6: Sim3BetweenLinearize(X, Y, Z, r, J); break;
    case 7: SL4BetweenLinearize(X, Y, Z, r, J); break;
  }
}
using namespace cunlsdx::loss;
LossValue v;
switch (loss_kind) {
  case 1: v = WeightItem(Huber{loss_a}, r, J, m, cols); break;
  case 2: v = WeightItem(Cauchy{loss_a, loss_b}, r, J, m, cols); break;
  default: v = WeightItem(Trivial{}, r, J, m, cols); break;
}
atomicAdd(cost.data + env, 0.5f * v.rho);
"""


@wp.func_native(_LINEARIZE)
def _linearize_item(
    kind: int,
    manifold: int,
    ambient: int,
    tangent: int,
    sa: wp.array(dtype=float),
    na: int,
    ia: wp.array(dtype=wp.int32),
    sb: wp.array(dtype=float),
    nb: int,
    ib: wp.array(dtype=wp.int32),
    meas: wp.array(dtype=float),
    num_factors: int,
    t: int,
    with_jac: int,
    loss_kind: int,
    loss_a: float,
    loss_b: float,
    residuals: wp.array(dtype=float),
    jacobians: wp.array(dtype=float),
    cost: wp.array(dtype=float),
): ...


_ASSEMBLE = r"""
// One item per warp: H += JᵀJ, g += Jᵀr into the item's environment (dense n x n, row-major).
__shared__ float stage[WARPS_PER_BLOCK][cunlsdx::normal::kMaxWarpStageFloats];
const int env = t / num_factors, f = t % num_factors;
const int cols = num_slots * tangent;
const int dims[2] = {tangent, tangent};
cunlsdx::normal::ScatterItemWarp(
    jacobians.data + static_cast<size_t>(t) * tangent * cols, residuals.data + static_cast<size_t>(t) * tangent,
    tangent, num_slots, dims, stage[threadIdx.x / 32], lane,
    cunlsdx::normal::DenseStorage{columns.data + f * num_slots, H.data + static_cast<size_t>(env) * n * n, n,
                                  g.data + static_cast<size_t>(env) * n});
""".replace("WARPS_PER_BLOCK", str(_WARPS))


@wp.func_native(_ASSEMBLE)
def _assemble_item(
    t: int,
    lane: int,
    tangent: int,
    num_slots: int,
    num_factors: int,
    columns: wp.array(dtype=wp.int32),
    residuals: wp.array(dtype=float),
    jacobians: wp.array(dtype=float),
    n: int,
    H: wp.array(dtype=float),
    g: wp.array(dtype=float),
): ...


_PLUS = r"""
// out = x ⊞ δ for state i of environment env (δ: its tangent slice of the environment's step,
// or a copy for a constant state).
const size_t k = static_cast<size_t>(env) * num_states + i;
const float *x = states.data + k * ambient;
float *out = trial.data + k * ambient;
if (column < 0) {
  for (int a = 0; a < ambient; ++a) out[a] = x[a];
} else {
  const float *d = delta.data + static_cast<size_t>(env) * n + column;
  using namespace cunlsdx::manifold;
  switch (manifold) {
    case 0: VectorPlus(x, d, out, 0, ambient, nullptr, nullptr, 1); break;
    case 1: SO2Plus(x, d, out); break;
    case 2: SO3Plus(x, d, out); break;
    case 3: SE2Plus(x, d, out); break;
    case 4: SE3Plus(x, d, out); break;
    case 5: Sim2Plus(x, d, out); break;
    case 6: Sim3Plus(x, d, out); break;
    case 7: SL4Plus(x, d, out); break;
  }
}
"""


@wp.func_native(_PLUS)
def _plus_state(
    manifold: int,
    ambient: int,
    num_states: int,
    env: int,
    i: int,
    column: int,
    n: int,
    states: wp.array(dtype=float),
    delta: wp.array(dtype=float),
    trial: wp.array(dtype=float),
): ...


_DAMPING = r"""
const float diag = H.data[(static_cast<size_t>(env) * n + i) * n + i];
damping.data[static_cast<size_t>(env) * n + i] =
    cunlsdx::step::DampingEntry(lambda_.data[env], diag, min_diagonal);
"""


@wp.func_native(_DAMPING)
def _damping_entry(
    env: int,
    i: int,
    n: int,
    min_diagonal: float,
    H: wp.array(dtype=float),
    lambda_: wp.array(dtype=float),
    damping: wp.array(dtype=float),
): ...


_CURVATURE = r"""
const float *h_row = H.data + (static_cast<size_t>(env) * n + i) * n;
const float *d = delta.data + static_cast<size_t>(env) * n;
const cunlsdx::normal::Curvature c = cunlsdx::normal::DenseCurvatureRow(h_row, n, d, i);
atomicAdd(dHd.data + env, c.matrix);
atomicAdd(dDd.data + env, c.diagonal);
atomicAdd(step_squared.data + env, d[i] * d[i]);
"""


@wp.func_native(_CURVATURE)
def _curvature_row(
    env: int,
    i: int,
    n: int,
    H: wp.array(dtype=float),
    delta: wp.array(dtype=float),
    dHd: wp.array(dtype=float),
    dDd: wp.array(dtype=float),
    step_squared: wp.array(dtype=float),
): ...


_CLASSIFY = r"""
// Step control of one environment: accept or reject, convergence, the next damping.
using namespace cunlsdx::step;
const StepTolerances tol{state_tolerance, cost_tolerance, relative_reduction_tolerance,
                         step_accept_threshold};
const StepDecision d =
    gauss_newton ? ClassifyGnStep(cost.data[env], new_cost.data[env], step_squared.data[env], tol)
                 : ClassifyLmStep(cost.data[env], new_cost.data[env], step_squared.data[env],
                                  dDd.data[env], dHd.data[env], lambda_.data[env], tol);
const int outcome = d.reject ? kStepRejected : kStepTaken;
rejected.data[env] = d.reject ? rejected.data[env] + 1 : 0;
accept.data[env] = d.reject ? 0 : 1;
if (!d.reject) cost.data[env] = new_cost.data[env];
iterations.data[env] += 1;
if (d.converged != kNotConverged) {
  active.data[env] = 0;
  reason.data[env] = d.converged;
} else if (max_rejected > 0 && rejected.data[env] >= max_rejected) {
  active.data[env] = 0;
  reason.data[env] = -1;  // too many rejected steps in a row
}
if (!gauss_newton) {
  const DampingRule rule{initial_lambda, lambda_min, lambda_max, lambda_upscale,
                         lambda_downscale, lambda_downscale_threshold, min_diagonal};
  lambda_.data[env] =
      UpdatedLambda(rule, false, lambda_.data[env], outcome, rejected.data[env], d.quality);
}
"""


@wp.func_native(_CLASSIFY)
def _classify_env(
    env: int,
    gauss_newton: int,
    state_tolerance: float,
    cost_tolerance: float,
    relative_reduction_tolerance: float,
    step_accept_threshold: float,
    initial_lambda: float,
    lambda_min: float,
    lambda_max: float,
    lambda_upscale: float,
    lambda_downscale: float,
    lambda_downscale_threshold: float,
    min_diagonal: float,
    max_rejected: int,
    cost: wp.array(dtype=float),
    new_cost: wp.array(dtype=float),
    step_squared: wp.array(dtype=float),
    dDd: wp.array(dtype=float),
    dHd: wp.array(dtype=float),
    lambda_: wp.array(dtype=float),
    rejected: wp.array(dtype=wp.int32),
    accept: wp.array(dtype=wp.int32),
    active: wp.array(dtype=wp.int32),
    reason: wp.array(dtype=wp.int32),
    iterations: wp.array(dtype=wp.int32),
): ...


# ---------------------------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------------------------


@wp.kernel
def _linearize_kernel(
    kind: int,
    manifold: int,
    ambient: int,
    tangent: int,
    sa: wp.array(dtype=float),
    na: int,
    ia: wp.array(dtype=wp.int32),
    sb: wp.array(dtype=float),
    nb: int,
    ib: wp.array(dtype=wp.int32),
    meas: wp.array(dtype=float),
    num_factors: int,
    with_jac: int,
    loss_kind: int,
    loss_a: float,
    loss_b: float,
    active: wp.array(dtype=wp.int32),
    residuals: wp.array(dtype=float),
    jacobians: wp.array(dtype=float),
    cost: wp.array(dtype=float),
):
    t = wp.tid()
    if active[t // num_factors] == 0:
        return
    _linearize_item(
        kind,
        manifold,
        ambient,
        tangent,
        sa,
        na,
        ia,
        sb,
        nb,
        ib,
        meas,
        num_factors,
        t,
        with_jac,
        loss_kind,
        loss_a,
        loss_b,
        residuals,
        jacobians,
        cost,
    )


@wp.kernel
def _assemble_kernel(
    tangent: int,
    num_slots: int,
    num_factors: int,
    columns: wp.array(dtype=wp.int32),
    active: wp.array(dtype=wp.int32),
    residuals: wp.array(dtype=float),
    jacobians: wp.array(dtype=float),
    n: int,
    H: wp.array(dtype=float),
    g: wp.array(dtype=float),
):
    tid = wp.tid()
    t = tid // 32
    if active[t // num_factors] == 0:  # uniform over the warp: all 32 lanes share t
        return
    _assemble_item(t, tid % 32, tangent, num_slots, num_factors, columns, residuals, jacobians, n, H, g)


@wp.kernel
def _damping_kernel(
    n: int,
    min_diagonal: float,
    H: wp.array(dtype=float),
    lambda_: wp.array(dtype=float),
    damping: wp.array(dtype=float),
):
    env, i = wp.tid()
    _damping_entry(env, i, n, min_diagonal, H, lambda_, damping)


@wp.kernel
def _curvature_kernel(
    n: int,
    active: wp.array(dtype=wp.int32),
    H: wp.array(dtype=float),
    delta: wp.array(dtype=float),
    dHd: wp.array(dtype=float),
    dDd: wp.array(dtype=float),
    step_squared: wp.array(dtype=float),
):
    env, i = wp.tid()
    if active[env] == 0:
        return
    _curvature_row(env, i, n, H, delta, dHd, dDd, step_squared)


@wp.kernel
def _plus_kernel(
    manifold: int,
    ambient: int,
    num_states: int,
    columns: wp.array(dtype=wp.int32),
    n: int,
    active: wp.array(dtype=wp.int32),
    states: wp.array(dtype=float),
    delta: wp.array(dtype=float),
    trial: wp.array(dtype=float),
):
    env, i = wp.tid()
    if active[env] == 0:
        return
    _plus_state(manifold, ambient, num_states, env, i, columns[i], n, states, delta, trial)


@wp.kernel
def _classify_kernel(
    gauss_newton: int,
    state_tolerance: float,
    cost_tolerance: float,
    relative_reduction_tolerance: float,
    step_accept_threshold: float,
    initial_lambda: float,
    lambda_min: float,
    lambda_max: float,
    lambda_upscale: float,
    lambda_downscale: float,
    lambda_downscale_threshold: float,
    min_diagonal: float,
    max_rejected: int,
    cost: wp.array(dtype=float),
    new_cost: wp.array(dtype=float),
    step_squared: wp.array(dtype=float),
    dDd: wp.array(dtype=float),
    dHd: wp.array(dtype=float),
    lambda_: wp.array(dtype=float),
    rejected: wp.array(dtype=wp.int32),
    accept: wp.array(dtype=wp.int32),
    active: wp.array(dtype=wp.int32),
    reason: wp.array(dtype=wp.int32),
    iterations: wp.array(dtype=wp.int32),
):
    env = wp.tid()
    if active[env] == 0:
        accept[env] = 0
        return
    _classify_env(
        env,
        gauss_newton,
        state_tolerance,
        cost_tolerance,
        relative_reduction_tolerance,
        step_accept_threshold,
        initial_lambda,
        lambda_min,
        lambda_max,
        lambda_upscale,
        lambda_downscale,
        lambda_downscale_threshold,
        min_diagonal,
        max_rejected,
        cost,
        new_cost,
        step_squared,
        dDd,
        dHd,
        lambda_,
        rejected,
        accept,
        active,
        reason,
        iterations,
    )


@wp.kernel
def _accept_kernel(
    ambient: int,
    num_states: int,
    accept: wp.array(dtype=wp.int32),
    trial: wp.array(dtype=float),
    states: wp.array(dtype=float),
):
    env, k = wp.tid()
    if accept[env] != 0:
        o = (env * num_states) * ambient + k
        states[o] = trial[o]


_solve_kernels: dict[int, wp.Kernel] = {}


def _solve_kernel(n: int) -> wp.Kernel:
    """The tile kernel of one environment's damped system (H + diag(D)) δ = -g, n unknowns."""
    kernel = _solve_kernels.get(n)
    if kernel is not None:
        return kernel

    def solve(
        H: wp.array3d(dtype=float),
        D: wp.array2d(dtype=float),
        g: wp.array2d(dtype=float),
        active: wp.array(dtype=wp.int32),
        delta: wp.array2d(dtype=float),
    ):
        env = wp.tid()
        if active[env] == 0:
            return
        h = wp.tile_diag_add(wp.tile_load(H[env], shape=(n, n)), wp.tile_load(D[env], shape=n))
        L = wp.tile_cholesky(h)
        x = wp.tile_cholesky_solve(L, wp.tile_load(g[env], shape=n))
        wp.tile_store(delta[env], -x)

    kernel = wp.kernel(solve, module="unique")  # pure Warp tiles: no cuNLSDx headers
    _solve_kernels[n] = kernel
    return kernel


# ---------------------------------------------------------------------------------------------
# States, factors and the problem
# ---------------------------------------------------------------------------------------------


class StateBatch:
    """A batch of states of one kind, ``(environments, states)``; see :meth:`Problem.add_states`."""

    def __init__(self, states: wp.array, manifold: Manifold, ambient: int, tangent: int, constant: np.ndarray):
        self.states = states
        self.manifold = manifold
        self.ambient = ambient
        self.tangent = tangent
        self.num_states = states.shape[1]
        self.constant = constant  # bool per state
        self.flat = states.view(wp.float32).flatten()  # zero-copy float view
        self.trial = wp.empty_like(self.flat)
        self.columns_host: np.ndarray | None = None  # set by Problem: column of each state, -1 if constant
        self.columns: wp.array | None = None


class _FactorBatch:
    def __init__(
        self, kind: int, slots: list[tuple[StateBatch, np.ndarray]], measurements: wp.array, loss: RobustLoss | None
    ):
        self.kind = kind
        self.slots = slots
        self.measurements = measurements.view(wp.float32).flatten()
        self.num_factors = measurements.shape[1]
        self.loss = loss or RobustLoss()
        state = slots[0][0]
        self.manifold, self.ambient, self.tangent = state.manifold, state.ambient, state.tangent
        device = measurements.device
        self.indices = [wp.array(idx.astype(np.int32), dtype=wp.int32, device=device) for _, idx in slots]
        self.columns: wp.array | None = None  # (num_factors, slots) columns in the environment system


def _layout(dtype: Any, manifold: Manifold) -> tuple[int, int]:
    """(ambient floats, tangent size) of a state dtype."""
    if manifold == Manifold.VECTOR:
        if dtype == wp.float32:
            return 1, 1
        if wp.types.type_is_vector(dtype) and dtype._wp_scalar_type_ == wp.float32:
            return dtype._length_, dtype._length_
        raise TypeError(f"Problem.add_states: VECTOR states need float32 or a float32 vector dtype (got {dtype}).")
    ambient, tangent = _GROUPS[manifold]
    size = int(round(ambient**0.5))
    if not (wp.types.type_is_matrix(dtype) and dtype._shape_ == (size, size) and dtype._wp_scalar_type_ == wp.float32):
        raise TypeError(
            f"Problem.add_states: {manifold.name} states are float32 {size}x{size} matrices (got {dtype}). "
            f"Fix: pass a wp.mat{size}{size} array."
        )
    return ambient, tangent


class Problem:
    """A batch of nonlinear least-squares problems of one shape, one per environment.

    Every array has a leading environment dimension. The cost of an environment is half the sum
    over its factors of the (robustified) squared residual norm. :meth:`Solver.solve` updates the
    state arrays in place.

    Example:

    .. code-block:: python

        import warp.optim.least_squares as ls

        problem = ls.Problem(num_envs=1024)
        poses = problem.add_states(poses_array, ls.Manifold.SE3, constant=[0])  # (1024, 8) wp.mat44
        problem.add_between(poses, odometry, pairs)  # odometry: (1024, 8) wp.mat44, pairs: (8, 2)
        result = ls.Solver().solve(problem)
    """

    def __init__(self, num_envs: int):
        self.num_envs = num_envs
        self.device: wp.Device | None = None
        self.state_batches: list[StateBatch] = []
        self.factor_batches: list[_FactorBatch] = []
        self.num_unknowns = 0

    def _use(self, array: wp.array, owner: str, name: str) -> None:
        if not array.device.is_cuda:
            raise ValueError(f"{owner}: {name} must be a CUDA array (got {array.device}).")
        if array.ndim != 2 or array.shape[0] != self.num_envs:
            raise ValueError(
                f"{owner}: {name} must be a 2D array (environments, items) with {self.num_envs} rows "
                f"(got shape {array.shape})."
            )
        if not array.is_contiguous:
            raise ValueError(f"{owner}: {name} must be contiguous.")
        if self.device is None:
            self.device = array.device
        elif array.device != self.device:
            raise ValueError(f"{owner}: {name} is on {array.device} (expected {self.device}).")

    def add_states(
        self, states: wp.array, manifold: Manifold = Manifold.VECTOR, constant: Sequence[int] | None = None
    ) -> StateBatch:
        """Adds a batch of states, ``(environments, states)``, the unknowns. Solves update it in place.

        Args:
            states: 2D CUDA array of the initial states, in the dtype of ``manifold``.
            manifold: The kind of the states.
            constant: Indices of states that stay fixed in every environment (e.g. the first pose
                of a pose graph, which fixes its gauge).
        """
        self._use(states, "Problem.add_states", "states")
        manifold = Manifold(manifold)
        ambient, tangent = _layout(states.dtype, manifold)
        mask = np.zeros(states.shape[1], dtype=bool)
        if constant is not None:
            mask[np.asarray(constant, dtype=np.int64)] = True
        batch = StateBatch(states, manifold, ambient, tangent, mask)
        columns = np.full(batch.num_states, -1, dtype=np.int32)
        free = np.flatnonzero(~mask)
        columns[free] = self.num_unknowns + tangent * np.arange(free.size)
        self.num_unknowns += tangent * free.size
        batch.columns_host = columns
        batch.columns = wp.array(columns, dtype=wp.int32, device=self.device)
        self.state_batches.append(batch)
        return batch

    def _add(
        self,
        kind: int,
        slots: list[tuple[StateBatch, Any]],
        measurements: wp.array,
        loss: RobustLoss | None,
        owner: str,
    ) -> None:
        self._use(measurements, owner, "measurements")
        state = slots[0][0]
        if any(s.manifold != state.manifold or s.ambient != state.ambient for s, _ in slots):
            raise ValueError(f"{owner}: the states of one factor batch must be of one kind.")
        if measurements.dtype != state.states.dtype:
            raise TypeError(f"{owner}: measurements must have the states' dtype {state.states.dtype}.")
        k = measurements.shape[1]
        resolved = []
        for batch, given in slots:
            idx = np.arange(k) if given is None else np.asarray(given, dtype=np.int64)
            if idx.shape != (k,) or idx.min() < 0 or idx.max() >= batch.num_states:
                raise ValueError(f"{owner}: indices must be {k} state indices in [0, {batch.num_states}).")
            resolved.append((batch, idx))
        factor = _FactorBatch(kind, resolved, measurements, loss)
        cols = np.stack([b.columns_host[i] for b, i in resolved], axis=1).astype(np.int32)
        factor.columns = wp.array(cols.ravel(), dtype=wp.int32, device=self.device)
        self.factor_batches.append(factor)

    def add_prior(
        self,
        states: StateBatch,
        measurements: wp.array,
        indices: Sequence[int] | None = None,
        loss: RobustLoss | None = None,
    ) -> None:
        """Adds priors ``r = Log(Z⁻¹ X)`` (``x - z`` for vectors): factor ``f`` of each environment pulls
        state ``indices[f]`` toward ``measurements[env, f]`` (by default ``indices[f] = f``)."""
        self._add(0, [(states, indices)], measurements, loss, "Problem.add_prior")

    def add_between(
        self,
        states: StateBatch,
        measurements: wp.array,
        pairs: Any,
        loss: RobustLoss | None = None,
        right: StateBatch | None = None,
    ) -> None:
        """Adds between factors ``r = Log(Δ L⁻¹ R)`` (``l - r - δ`` for vectors): factor ``f`` of each
        environment relates states ``pairs[f, 0]`` (L) and ``pairs[f, 1]`` (R, of ``right`` if given)
        with the measurement ``measurements[env, f]``."""
        pairs = np.asarray(pairs, dtype=np.int64)
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError("Problem.add_between: pairs must be an (n, 2) array of state indices.")
        self._add(1, [(states, pairs[:, 0]), (right or states, pairs[:, 1])], measurements, loss, "Problem.add_between")


# ---------------------------------------------------------------------------------------------
# The solver
# ---------------------------------------------------------------------------------------------


@dataclass
class SolveResult:
    """Per-environment outcome of a solve (CUDA arrays; NumPy copies via ``.numpy()``).

    Attributes:
        initial_cost: Cost before the solve.
        final_cost: Cost after it.
        iterations: Iterations each environment ran.
        reason: Why it stopped: 0 still iterating at max_iterations, 2 cost tolerance, 3 state
            tolerance, 4 relative reduction tolerance (LM), 5 no cost decrease (GN), -1 too many
            rejected steps in a row (cuNLSDx ``step::Convergence`` codes).
    """

    initial_cost: wp.array
    final_cost: wp.array
    iterations: wp.array
    reason: wp.array


class Solver:
    """Levenberg-Marquardt or Gauss-Newton over every environment of a :class:`Problem` at once.

    Args:
        method: ``"levenberg_marquardt"`` or ``"gauss_newton"``.
        max_iterations: Iterations per solve.
        cost_tolerance, state_tolerance, relative_reduction_tolerance: Convergence tests, per
            environment (cuNLSDx ``step::StepTolerances``).
        real_time: Run exactly ``max_iterations`` iterations and read nothing back (graph
            capturable); otherwise stop once every environment has converged.
        check_every: Without ``real_time``, how often (iterations) to read back whether all
            environments are done.
        initial_lambda, lambda_min, lambda_max, lambda_upscale, lambda_downscale,
        lambda_downscale_threshold, min_diagonal, step_accept_threshold,
        max_consecutive_rejected_steps: Levenberg-Marquardt damping (cuNLSDx
            ``step::DampingRule``).
    """

    def __init__(
        self,
        method: str = "levenberg_marquardt",
        max_iterations: int = 50,
        cost_tolerance: float = 1e-10,
        state_tolerance: float = 1e-10,
        relative_reduction_tolerance: float = 1e-8,
        real_time: bool = False,
        check_every: int = 5,
        initial_lambda: float = 1e-4,
        lambda_min: float = 1e-10,
        lambda_max: float = 1e10,
        lambda_upscale: float = 2.0,
        lambda_downscale: float = 1.0 / 3.0,
        lambda_downscale_threshold: float = 0.25,
        min_diagonal: float = 1e-6,
        step_accept_threshold: float = 1e-3,
        max_consecutive_rejected_steps: int = 10,
    ):
        if method not in ("levenberg_marquardt", "gauss_newton"):
            raise ValueError(f"Solver: unknown method {method!r}.")
        self.method = method
        self.max_iterations = max_iterations
        self.real_time = real_time
        self.check_every = max(1, check_every)
        self.tolerances = (state_tolerance, cost_tolerance, relative_reduction_tolerance, step_accept_threshold)
        self.damping = (
            initial_lambda,
            lambda_min,
            lambda_max,
            lambda_upscale,
            lambda_downscale,
            lambda_downscale_threshold,
            min_diagonal,
        )
        self.max_rejected = max_consecutive_rejected_steps

    # One evaluation of every factor batch: residuals (and Jacobians) and the cost per environment.
    def _evaluate(
        self, problem: Problem, use_trial: bool, with_jac: bool, cost: wp.array, active: wp.array, buffers: dict
    ) -> None:
        cost.zero_()
        for k, f in enumerate(problem.factor_batches):
            sa, sb = f.slots[0][0], f.slots[-1][0]
            res, jac = buffers[k]
            a = sa.trial if use_trial else sa.flat
            b = sb.trial if use_trial else sb.flat
            code, la, lb = f.loss._code()
            wp.launch(
                _linearize_kernel,
                dim=problem.num_envs * f.num_factors,
                inputs=[
                    f.kind,
                    int(f.manifold),
                    f.ambient,
                    f.tangent,
                    a,
                    sa.num_states,
                    f.indices[0],
                    b,
                    sb.num_states,
                    f.indices[-1],
                    f.measurements,
                    f.num_factors,
                    int(with_jac),
                    code,
                    la,
                    lb,
                    active,
                    res,
                    jac,
                    cost,
                ],
                device=problem.device,
            )

    def solve(self, problem: Problem) -> SolveResult:
        """Solves every environment of ``problem``; updates its state arrays in place."""
        n = problem.num_unknowns
        E = problem.num_envs
        dev = problem.device
        if n == 0 or not problem.factor_batches:
            raise ValueError("Solver.solve: the problem has no free states or no factors.")
        if n > 128:
            raise ValueError(
                f"Solver.solve: {n} unknowns per environment exceed the dense tile solve's limit of 128. "
                "Fix: split the problem or use a sparse solver."
            )
        _apply_build_options(wp.get_module(__name__))
        solve_kernel = _solve_kernel(n)
        buffers = {}
        for k, f in enumerate(problem.factor_batches):
            items = E * f.num_factors
            cols = len(f.slots) * f.tangent
            buffers[k] = (
                wp.empty(items * f.tangent, dtype=float, device=dev),
                wp.empty(items * f.tangent * cols, dtype=float, device=dev),
            )
        H = wp.empty((E, n, n), dtype=float, device=dev)
        g = wp.empty((E, n), dtype=float, device=dev)
        D = wp.empty((E, n), dtype=float, device=dev)
        delta = wp.empty((E, n), dtype=float, device=dev)
        cost = wp.empty(E, dtype=float, device=dev)  # cost at x, kept up to date by step control
        new_cost = wp.empty(E, dtype=float, device=dev)
        scratch_cost = wp.empty(E, dtype=float, device=dev)  # the linearization's own cost (unused)
        dHd, dDd, step2 = (wp.empty(E, dtype=float, device=dev) for _ in range(3))
        lam = wp.full(E, self.damping[0], dtype=float, device=dev)
        if self.method == "gauss_newton":
            lam.zero_()
        rejected = wp.zeros(E, dtype=wp.int32, device=dev)
        accept = wp.zeros(E, dtype=wp.int32, device=dev)
        active = wp.ones(E, dtype=wp.int32, device=dev)
        reason = wp.zeros(E, dtype=wp.int32, device=dev)
        iterations = wp.zeros(E, dtype=wp.int32, device=dev)

        self._evaluate(problem, False, False, cost, active, buffers)
        initial_cost = wp.clone(cost)
        gn = int(self.method == "gauss_newton")
        for it in range(self.max_iterations):
            # Linearize at x, assemble every environment's normal equations.
            H.zero_()
            g.zero_()
            self._evaluate(problem, False, True, scratch_cost, active, buffers)
            for k, f in enumerate(problem.factor_batches):
                res, jac = buffers[k]
                wp.launch(
                    _assemble_kernel,
                    dim=E * f.num_factors * 32,
                    inputs=[
                        f.tangent,
                        len(f.slots),
                        f.num_factors,
                        f.columns,
                        active,
                        res,
                        jac,
                        n,
                        H.flatten(),
                        g.flatten(),
                    ],
                    block_dim=32 * _WARPS,
                    device=dev,
                )
            # Damping, the tile solve, and the curvature terms of the predicted reduction.
            wp.launch(
                _damping_kernel,
                dim=(E, n),
                inputs=[n, self.damping[6] if not gn else 0.0, H.flatten(), lam, D.flatten()],
                device=dev,
            )
            wp.launch_tiled(solve_kernel, dim=[E], inputs=[H, D, g, active, delta], block_dim=64, device=dev)
            dHd.zero_()
            dDd.zero_()
            step2.zero_()
            wp.launch(
                _curvature_kernel,
                dim=(E, n),
                inputs=[n, active, H.flatten(), delta.flatten(), dHd, dDd, step2],
                device=dev,
            )
            # x ⊞ δ, its cost, accept or reject.
            for s in problem.state_batches:
                wp.launch(
                    _plus_kernel,
                    dim=(E, s.num_states),
                    inputs=[
                        int(s.manifold),
                        s.ambient,
                        s.num_states,
                        s.columns,
                        n,
                        active,
                        s.flat,
                        delta.flatten(),
                        s.trial,
                    ],
                    device=dev,
                )
            self._evaluate(problem, True, False, new_cost, active, buffers)
            wp.launch(
                _classify_kernel,
                dim=E,
                inputs=[
                    gn,
                    *self.tolerances,
                    *self.damping,
                    self.max_rejected,
                    cost,
                    new_cost,
                    step2,
                    dDd,
                    dHd,
                    lam,
                    rejected,
                    accept,
                    active,
                    reason,
                    iterations,
                ],
                device=dev,
            )
            for s in problem.state_batches:
                wp.launch(
                    _accept_kernel,
                    dim=(E, s.num_states * s.ambient),
                    inputs=[s.ambient, s.num_states, accept, s.trial, s.flat],
                    device=dev,
                )
            if not self.real_time and (it + 1) % self.check_every == 0 and not active.numpy().any():
                break
        return SolveResult(initial_cost, cost, iterations, reason)


_apply_build_options(wp.get_module(__name__))
