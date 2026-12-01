# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batched nonlinear least squares on manifolds, built on cuNLSDx.

Many problems of one shape (environments: one inverse-kinematics or pose-graph problem per robot
or scene) are solved together. Every environment has the same states and factors, with its own
values; its normal equations are a small dense system solved by Warp's tile Cholesky in one block.

The per-item math is cuNLSDx's (header-only CUDA, ``cunlsdx/include`` in the cuNLS repository):
Lie-group priors and betweens, the manifold update, robust losses, Levenberg-Marquardt /
Gauss-Newton step control and the augmented-Lagrangian rules. ``least_squares_cunlsdx.h`` adapts
it to Warp's value types, and each adapter function is registered as a Warp built-in
(``wp.experimental.build.add_builtin``), so every kernel below is Warp Python. The assembly of the
normal equations and their solve use Warp tiles.

Layout of this file: build inputs; types and built-ins; manifolds and losses; kernels (generated
per factor and state kind); states, factors and the problem; the solvers.
"""

import enum
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

import warp as wp
import warp.experimental.build as wpb

__all__ = [
    "ConstrainedSolveResult",
    "ConstrainedSolver",
    "Manifold",
    "Problem",
    "RobustLoss",
    "SolveResult",
    "Solver",
    "StateBatch",
    "set_cunlsdx_include_dir",
]

# ---------------------------------------------------------------------------------------------
# Build inputs: the cuNLSDx headers and the adapter
# ---------------------------------------------------------------------------------------------

_ADAPTER_DIR = os.path.dirname(os.path.abspath(__file__))
_ADAPTER = "least_squares_cunlsdx.h"
_include_dir: str | None = os.environ.get("CUNLSDX_INCLUDE_DIR")
_prepared: set[int] = set()  # ids of the modules that have the build inputs


def set_cunlsdx_include_dir(path: str) -> None:
    """Sets the directory that holds ``cunlsdx/cunlsdx.cuh`` (default: ``$CUNLSDX_INCLUDE_DIR``)."""
    global _include_dir
    if not os.path.isfile(os.path.join(path, "cunlsdx", "cunlsdx.cuh")):
        raise FileNotFoundError(
            f"set_cunlsdx_include_dir: {path} has no cunlsdx/cunlsdx.cuh. "
            "Fix: pass the cuNLSDx include directory (cunlsdx/include in the cuNLS repository)."
        )
    _include_dir = os.path.abspath(path)
    _prepared.clear()


def _build_options() -> wp.ModuleBuildOptions:
    if _include_dir is None:
        raise RuntimeError(
            "warp.optim.least_squares: the cuNLSDx headers are not set. "
            "Fix: set CUNLSDX_INCLUDE_DIR or call set_cunlsdx_include_dir(path)."
        )
    # Every header is a build dependency (content-hashed): an edited or upgraded cuNLSDx
    # recompiles the kernels instead of reusing a stale cache.
    headers = [
        os.path.join(_ADAPTER_DIR, _ADAPTER),
        *sorted(
            os.path.join(root, name)
            for root, _, names in os.walk(os.path.join(_include_dir, "cunlsdx"))
            for name in names
            if name.endswith((".h", ".cuh"))
        ),
    ]
    return wp.ModuleBuildOptions(
        extra_cuda_include_dirs=[_include_dir, _ADAPTER_DIR],
        extra_cuda_preamble=f'#include "{_ADAPTER}"\n',
        extra_build_dependencies=headers,
    )


def _prepare(kernel: wp.Kernel) -> wp.Kernel:
    """Gives a kernel's module the cuNLSDx build inputs (merged with any it has), once."""
    module = kernel.module
    if id(module) not in _prepared:
        current = wp.get_module_options(module).get("extra_build_options")
        options = _build_options() if current is None else current.merged(_build_options())
        # The solver differentiates analytically (cuNLSDx Jacobians), never through Warp; built-ins
        # with reference outputs also require it.
        wp.set_module_options({"extra_build_options": options, "enable_backward": False}, module=module)
        _prepared.add(id(module))
    return kernel


# ---------------------------------------------------------------------------------------------
# Types and built-ins
# ---------------------------------------------------------------------------------------------

_vectors: dict[int, Any] = {}
_matrices: dict[tuple[int, int], Any] = {}


def _vec(n: int):
    if n not in _vectors:
        _vectors[n] = wp.types.vector(length=n, dtype=wp.float32)
    return _vectors[n]


def _mat(rows: int, cols: int):
    if (rows, cols) not in _matrices:
        _matrices[(rows, cols)] = wp.types.matrix(shape=(rows, cols), dtype=wp.float32)
    return _matrices[(rows, cols)]


def _builtin(name: str, inputs: dict, value_type: Any = None, native: str | None = None):
    """Registers adapter function ``warp_ls::<native or name>`` as the Warp built-in ``cunlsdx_<name>``."""
    return wpb.add_builtin(f"cunlsdx_{name}", inputs, value_type, native_name=f"warp_ls::{native or name}")


_damping_entry = _builtin("damping_entry", {"lam": float, "diagonal": float, "min_diagonal": float}, float)
_classify_step = _builtin(
    "classify_step",
    {
        "gauss_newton": int,
        "cost": float,
        "actual_reduction": float,
        "new_cost": float,
        "step_squared": float,
        "diag_weight": float,
        "matrix_weight": float,
        "lam": float,
        "gradient_squared": float,
        "new_gradient_squared": float,
        "state_tolerance": float,
        "cost_tolerance": float,
        "relative_reduction_tolerance": float,
        "step_accept_threshold": float,
        "quality": wp.ref[float],
        "reject": wp.ref[int],
        "converged": wp.ref[int],
    },
)
_updated_lambda = _builtin(
    "updated_lambda",
    {
        "lam": float,
        "rejected_step": int,
        "consecutive_rejected": int,
        "quality": float,
        "initial_lambda": float,
        "lambda_min": float,
        "lambda_max": float,
        "lambda_upscale": float,
        "lambda_downscale": float,
        "lambda_downscale_threshold": float,
        "min_diagonal": float,
    },
    float,
)
_row_violation = _builtin("row_violation", {"c": float, "inequality": int}, float)
_updated_multiplier = _builtin("updated_multiplier", {"lam": float, "rho": float, "c": float, "inequality": int}, float)
_updated_penalty = _builtin(
    "updated_penalty",
    {
        "violation": float,
        "prev_violation": float,
        "penalty": float,
        "tolerance": float,
        "at_cap": int,
        "violation_decrease": float,
        "penalty_increase": float,
        "max_penalty": float,
        "stagnation": float,
        "stalled": wp.ref[int],
    },
    float,
)


def _weight_builtins(m: int, cols: int):
    """The loss built-ins of items with m residuals and cols Jacobian columns (one overload each)."""
    V, J = _vec(m), _mat(m, cols)
    loss = {"kind": int, "a": float, "b": float}
    weight_item = _builtin("weight_item", {**loss, "r": wp.ref[V], "J": wp.ref[J]}, float)
    weight_residual = _builtin("weight_residual", {**loss, "r": wp.ref[V]}, float)
    return weight_item, weight_residual


def _al_builtins(m: int, cols: int):
    """The augmented-Lagrangian built-ins of constraint items with m rows and cols columns."""
    V, J = _vec(m), _mat(m, cols)
    al_item = _builtin("al_item", {"c": wp.ref[V], "J": wp.ref[J], "lam": V, "rho": float, "inequality": int})
    al_residual = _builtin("al_residual", {"c": wp.ref[V], "lam": V, "rho": float, "inequality": int})
    return al_item, al_residual


# ---------------------------------------------------------------------------------------------
# Manifolds and losses
# ---------------------------------------------------------------------------------------------


class Manifold(enum.IntEnum):
    """The kind of a state batch: its storage (``dtype``) and its tangent size."""

    VECTOR = 0  #: float32 or a float32 vector type; tangent its length.
    SO2 = 1  #: wp.mat22 rotation; tangent 1.
    SO3 = 2  #: wp.mat33 rotation; tangent 3.
    SE2 = 3  #: wp.mat33 [R t; 0 1]; tangent 3 ([v, theta]).
    SE3 = 4  #: wp.mat44 [R t; 0 1]; tangent 6 ([phi, rho]).
    SIM2 = 5  #: wp.mat33 [R t; 0 1/s]; tangent 4.
    SIM3 = 6  #: wp.mat44 [R t; 0 1/s]; tangent 7.
    SL4 = 7  #: wp.mat44 of determinant 1; tangent 15.


@dataclass(frozen=True)
class _Kind:
    """A manifold with its dtype: tangent size and the cuNLSDx built-ins that act on it."""

    manifold: Manifold
    dtype: Any
    tangent: int
    prior_linearize: Any = None  # groups only
    prior_residual: Any = None
    between_linearize: Any = None
    between_residual: Any = None
    plus: Any = None

    @property
    def scalar(self) -> bool:
        return self.dtype == wp.float32


def _group_kind(manifold: Manifold, name: str, dtype: Any, tangent: int) -> _Kind:
    M, V, low = dtype, _vec(tangent), name.lower()
    return _Kind(
        manifold,
        dtype,
        tangent,
        _builtin(
            f"{low}_prior_linearize",
            {"x": M, "z": M, "r": wp.ref[V], "J": wp.ref[_mat(tangent, tangent)]},
            native=f"{name}_prior_linearize",
        ),
        _builtin(f"{low}_prior_residual", {"x": M, "z": M}, V, native=f"{name}_prior_residual"),
        _builtin(
            f"{low}_between_linearize",
            {"l": M, "rgt": M, "d": M, "r": wp.ref[V], "J": wp.ref[_mat(tangent, 2 * tangent)]},
            native=f"{name}_between_linearize",
        ),
        _builtin(f"{low}_between_residual", {"l": M, "rgt": M, "d": M}, V, native=f"{name}_between_residual"),
        _builtin(f"{low}_plus", {"x": M, "delta": V}, M, native=f"{name}_plus"),
    )


_GROUPS = {
    Manifold.SO2: _group_kind(Manifold.SO2, "SO2", wp.mat22, 1),
    Manifold.SO3: _group_kind(Manifold.SO3, "SO3", wp.mat33, 3),
    Manifold.SE2: _group_kind(Manifold.SE2, "SE2", wp.mat33, 3),
    Manifold.SIM2: _group_kind(Manifold.SIM2, "Sim2", wp.mat33, 4),
    Manifold.SE3: _group_kind(Manifold.SE3, "SE3", wp.mat44, 6),
    Manifold.SIM3: _group_kind(Manifold.SIM3, "Sim3", wp.mat44, 7),
    Manifold.SL4: _group_kind(Manifold.SL4, "SL4", wp.mat44, 15),
}


def _kind(manifold: Manifold, dtype: Any) -> _Kind:
    manifold = Manifold(manifold)
    if manifold == Manifold.VECTOR:
        if dtype == wp.float32:
            return _Kind(manifold, dtype, 1)
        if wp.types.type_is_vector(dtype) and dtype._wp_scalar_type_ == wp.float32:
            return _Kind(manifold, dtype, dtype._length_)
        raise TypeError(f"Problem.add_states: VECTOR states need float32 or a float32 vector dtype (got {dtype}).")
    kind = _GROUPS[manifold]
    if not wp.types.types_equal(dtype, kind.dtype):
        raise TypeError(
            f"Problem.add_states: {manifold.name} states are {wp.types.type_repr(kind.dtype)} (got "
            f"{wp.types.type_repr(dtype)}). Fix: pass a {wp.types.type_repr(kind.dtype)} array."
        )
    return kind


@dataclass(frozen=True)
class RobustLoss:
    """A robust loss rho(s) of the squared residual norm s (cuNLSDx ``loss``).

    Args:
        kind: ``"trivial"`` (rho = s), ``"huber"`` or ``"cauchy"``.
        scale: The residual norm where the loss starts to bend.
    """

    kind: str = "trivial"
    scale: float = 1.0

    def code(self) -> tuple[int, float, float]:
        k = self.scale
        if self.kind == "trivial":
            return 0, 0.0, 0.0
        if self.kind == "huber":
            return 1, k, 0.0
        if self.kind == "cauchy":
            return 2, k * k, 1.0 / (k * k)
        raise ValueError(f"RobustLoss: unknown kind {self.kind!r}. Fix: use 'trivial', 'huber' or 'cauchy'.")


# ---------------------------------------------------------------------------------------------
# Kernels, generated per factor and state kind (cached)
# ---------------------------------------------------------------------------------------------

_kernels: dict[Any, wp.Kernel] = {}


def _cached(key, make) -> wp.Kernel:
    kernel = _kernels.get(key)
    if kernel is None:
        kernel = _kernels[key] = make()
    return kernel


def _plus_function(kind: _Kind):
    """``x ⊞ δ`` of a kind, as a Warp function (δ a tangent vector)."""
    if kind.manifold != Manifold.VECTOR:
        return kind.plus
    V, D = _vec(kind.tangent), kind.dtype

    def plus(x: D, d: V):
        if wp.static(kind.scalar):
            return x + d[0]
        else:
            return x + D(d)

    return wp.func(plus, module="unique")


@dataclass(frozen=True, eq=False)
class _ItemSpec:
    """What one factor batch's item kernel computes (identity-hashed: one kernel per batch)."""

    source: str  # "prior", "between" or "custom"
    kinds: tuple  # the _Kind of each slot
    m: int  # residuals per item
    data_dtype: Any = None  # custom: the dtype of the per-factor data, or None
    residual: Any = None  # custom: the user's residual function
    jacobian: Any = None  # custom: the user's Jacobian function, or None (numeric)
    constraint: bool = False  # custom: a constraint, turned into AL residuals


def _item_kernel(spec: _ItemSpec) -> wp.Kernel:
    """The kernel that evaluates every item of a factor batch: one thread per item.

    It writes the item's residual (a vector of m floats) and, with ``with_jac``, its tangent
    Jacobian (m x J), then applies the robust loss (or, for a constraint in ``mode`` 0, the AL
    transform with the item's multipliers) and adds the item's cost to ``cost[env]``. A
    constraint in ``mode`` 1 writes its raw values c only (violations, multiplier updates).

    A linearization (``with_jac``) also stores each item's rho. With ``diff`` it adds the item's
    cost reduction from its residual (or rho) at x, ``ref_residuals`` / ``ref_rho``, to
    ``reduction[env]``, which the step test uses instead of the difference of two total costs
    (float32 cancellation).
    """
    kinds, m = spec.kinds, spec.m
    two = len(kinds) == 2
    k0, k1 = kinds[0], kinds[-1]
    D0, D1 = k0.dtype, k1.dtype
    t0, t1 = k0.tangent, (k1.tangent if two else 0)
    cols = t0 + t1
    V, Jt = _vec(m), _mat(m, cols)
    V0, V1 = _vec(t0), _vec(max(t1, 1))
    weight_item, weight_residual = _weight_builtins(m, cols)
    al_item, al_residual = _al_builtins(m, cols)
    source = spec.source
    custom = source == "custom"
    vector = k0.manifold == Manifold.VECTOR
    scalar0 = k0.scalar
    lin = k0.prior_linearize if source == "prior" else k0.between_linearize
    res_only = k0.prior_residual if source == "prior" else k0.between_residual
    has_data = spec.data_dtype is not None
    Dd = spec.data_dtype if has_data else (float if custom else D0)
    user_residual, user_jacobian = spec.residual, spec.jacobian
    analytic = user_jacobian is not None
    plus0, plus1 = _plus_function(k0), _plus_function(k1)
    constraint = spec.constraint

    def call(x0: D0, x1: D1, d: Dd):
        if wp.static(two and has_data):
            return user_residual(x0, x1, d)
        elif wp.static(two):
            return user_residual(x0, x1)
        elif wp.static(has_data):
            return user_residual(x0, d)
        else:
            return user_residual(x0)

    def call_jacobian(x0: D0, x1: D1, d: Dd):
        if wp.static(two and has_data):
            return user_jacobian(x0, x1, d)
        elif wp.static(two):
            return user_jacobian(x0, x1)
        elif wp.static(has_data):
            return user_jacobian(x0, d)
        else:
            return user_jacobian(x0)

    if custom:
        call = wp.func(call, module="unique")
        if analytic:
            call_jacobian = wp.func(call_jacobian, module="unique")

    def evaluate(
        s0: wp.array2d(dtype=D0),
        i0: wp.array(dtype=wp.int32),
        s1: wp.array2d(dtype=D1),
        i1: wp.array(dtype=wp.int32),
        data: wp.array2d(dtype=Dd),
        data_env: int,
        num_factors: int,
        with_jac: int,
        h: float,
        loss_kind: int,
        loss_a: float,
        loss_b: float,
        multipliers: wp.array2d(dtype=V),
        penalty: wp.array(dtype=float),
        inequality: int,
        mode: int,
        active: wp.array(dtype=wp.int32),
        residuals: wp.array(dtype=V),
        jacobians: wp.array(dtype=Jt),
        cost: wp.array(dtype=float),
        diff: int,
        ref_residuals: wp.array(dtype=V),
        ref_rho: wp.array(dtype=float),
        item_rho: wp.array(dtype=float),
        reduction: wp.array(dtype=float),
    ):
        t = wp.tid()
        env = t // num_factors
        if active[env] == 0:
            return
        f = t % num_factors
        x0 = s0[env, i0[f]]
        x1 = s1[env, i1[f]]
        d = data[env * data_env, f]  # data_env 0: one row shared by every environment
        r = V()
        J = Jt()
        if wp.static(custom):
            r = V(call(x0, x1, d))
            if with_jac != 0:
                if wp.static(analytic):
                    J = Jt(call_jacobian(x0, x1, d))
                else:
                    # Central differences on the manifold: x ⊞ (±h e_k) along each tangent axis.
                    for k in range(t0):
                        e0 = V0()
                        e0[k] = h
                        dr = V(call(plus0(x0, e0), x1, d)) - V(call(plus0(x0, -e0), x1, d))
                        for i in range(m):
                            J[i, k] = dr[i] / (2.0 * h)
                    if wp.static(two):
                        for k in range(t1):
                            e1 = V1()
                            e1[k] = h
                            dr = V(call(x0, plus1(x1, e1), d)) - V(call(x0, plus1(x1, -e1), d))
                            for i in range(m):
                                J[i, t0 + k] = dr[i] / (2.0 * h)
        elif wp.static(vector):
            # r = x - z (prior) or l - r - δ (between); J = I or [I, -I].
            for i in range(m):
                if wp.static(scalar0):
                    if wp.static(source == "between"):
                        r[i] = x0 - x1 - d
                    else:
                        r[i] = x0 - d
                else:
                    if wp.static(source == "between"):
                        r[i] = x0[i] - x1[i] - d[i]
                    else:
                        r[i] = x0[i] - d[i]
                J[i, i] = 1.0
                if wp.static(source == "between"):
                    J[i, m + i] = -1.0
        elif wp.static(source == "prior"):
            if with_jac != 0:
                lin(x0, d, r, J)
            else:
                r = res_only(x0, d)
        else:
            if with_jac != 0:
                lin(x0, x1, d, r, J)
            else:
                r = res_only(x0, x1, d)
        rho = float(0.0)
        if wp.static(constraint):
            if mode == 1:  # raw constraint values
                residuals[t] = r
                return
            if with_jac != 0:
                al_item(r, J, multipliers[env, f], penalty[env], inequality)
            else:
                al_residual(r, multipliers[env, f], penalty[env], inequality)
            rho = wp.dot(r, r)
        else:
            if with_jac != 0:
                rho = weight_item(loss_kind, loss_a, loss_b, r, J)
            else:
                rho = weight_residual(loss_kind, loss_a, loss_b, r)
        if diff != 0:
            # The item's cost reduction from its residual at x (ref_*) to this one: per component
            # (r_old - r)(r_old + r), exact to the scale of the change even where most of the cost
            # is irreducible; a robust item from its rho at x.
            red = float(0.0)
            per_component = int(loss_kind == 0)
            if wp.static(constraint):
                per_component = 1
            if per_component != 0:
                r_old = ref_residuals[t]
                for i in range(m):
                    red += (r_old[i] - r[i]) * (r_old[i] + r[i])
            else:
                red = ref_rho[t] - rho
            wp.atomic_add(reduction, env, 0.5 * red)
        if with_jac != 0:
            item_rho[t] = rho
        residuals[t] = r
        if with_jac != 0:
            jacobians[t] = J
        wp.atomic_add(cost, env, 0.5 * rho)

    return wp.kernel(evaluate, module="unique")


def _assemble_kernel(m: int, dims: tuple) -> wp.Kernel:
    """Tile kernel, one block per item: H[env] += JᵀJ and g[env] += Jᵀr, block by state slot."""
    two = len(dims) == 2
    d0 = dims[0]
    d1 = dims[1] if two else 0
    cols = d0 + d1

    def assemble(
        jacobians: wp.array3d(dtype=float),
        residuals: wp.array3d(dtype=float),
        columns: wp.array2d(dtype=wp.int32),
        num_factors: int,
        active: wp.array(dtype=wp.int32),
        H: wp.array3d(dtype=float),
        g: wp.array3d(dtype=float),
    ):
        t = wp.tid()
        env = t // num_factors
        if active[env] == 0:
            return
        f = t % num_factors
        J = wp.tile_load(jacobians[t], shape=(m, cols))
        r = wp.tile_load(residuals[t], shape=(m, 1))
        Jt = wp.tile_transpose(J)
        JtJ = wp.tile_matmul(Jt, J)
        Jtr = wp.tile_matmul(Jt, r)
        c0 = columns[f, 0]
        if c0 >= 0:
            wp.tile_atomic_add(g[env], wp.tile_view(Jtr, offset=(0, 0), shape=(d0, 1)), offset=(c0, 0))
            wp.tile_atomic_add(H[env], wp.tile_view(JtJ, offset=(0, 0), shape=(d0, d0)), offset=(c0, c0))
        if wp.static(two):
            c1 = columns[f, 1]
            if c1 >= 0:
                wp.tile_atomic_add(g[env], wp.tile_view(Jtr, offset=(d0, 0), shape=(d1, 1)), offset=(c1, 0))
                wp.tile_atomic_add(H[env], wp.tile_view(JtJ, offset=(d0, d0), shape=(d1, d1)), offset=(c1, c1))
                if c0 >= 0:
                    wp.tile_atomic_add(H[env], wp.tile_view(JtJ, offset=(0, d0), shape=(d0, d1)), offset=(c0, c1))
                    wp.tile_atomic_add(H[env], wp.tile_view(JtJ, offset=(d0, 0), shape=(d1, d0)), offset=(c1, c0))

    return wp.kernel(assemble, module="unique")


def _plus_kernel(kind: _Kind, bounded: bool) -> wp.Kernel:
    """trial = x ⊞ δ for every state of a batch (δ: its slice of the environment's step), projected
    into the box [lower, upper] of a bounded vector batch."""
    V, D, T = _vec(kind.tangent), kind.dtype, kind.tangent
    plus = _plus_function(kind)
    scalar = kind.scalar

    def update(
        states: wp.array2d(dtype=D),
        columns: wp.array(dtype=wp.int32),
        lower: wp.array(dtype=D),
        upper: wp.array(dtype=D),
        active: wp.array(dtype=wp.int32),
        delta: wp.array2d(dtype=float),
        trial: wp.array2d(dtype=D),
    ):
        env, i = wp.tid()
        if active[env] == 0:
            return
        c = columns[i]
        if c < 0:
            trial[env, i] = states[env, i]
            return
        d = V()
        for k in range(T):
            d[k] = delta[env, c + k]
        x = plus(states[env, i], d)
        if wp.static(bounded):
            if wp.static(scalar):
                x = wp.clamp(x, lower[i], upper[i])
            else:
                for k in range(T):
                    x[k] = wp.clamp(x[k], lower[i][k], upper[i][k])
        trial[env, i] = x

    return wp.kernel(update, module="unique")


def _hold_kernel(kind: _Kind) -> wp.Kernel:
    """Active set of a bounded vector batch: a component at a bound whose descent direction -g
    points out of the box is held (its row and column of H become the identity's, its g entry 0),
    so the step leaves it at the bound. Thread (env, i, k): component k of state i."""
    D, scalar = kind.dtype, kind.scalar

    def hold(
        states: wp.array2d(dtype=D),
        columns: wp.array(dtype=wp.int32),
        lower: wp.array(dtype=D),
        upper: wp.array(dtype=D),
        active: wp.array(dtype=wp.int32),
        H: wp.array3d(dtype=float),
        g: wp.array2d(dtype=float),
    ):
        env, i, k = wp.tid()
        c = columns[i]
        if active[env] == 0 or c < 0:
            return
        x = float(0.0)
        lo = float(0.0)
        hi = float(0.0)
        if wp.static(scalar):
            x = states[env, i]
            lo = lower[i]
            hi = upper[i]
        else:
            x = states[env, i][k]
            lo = lower[i][k]
            hi = upper[i][k]
        row = c + k
        descent = -g[env, row]
        # within a relative 1e-6 of a bound counts as at it (the projected update puts it exactly there)
        at_upper = x >= hi - 1.0e-6 * wp.max(1.0, wp.abs(hi))
        at_lower = x <= lo + 1.0e-6 * wp.max(1.0, wp.abs(lo))
        if (at_upper and descent > 0.0) or (at_lower and descent < 0.0):
            for j in range(H.shape[1]):
                H[env, row, j] = 0.0
                H[env, j, row] = 0.0
            H[env, row, row] = 1.0
            g[env, row] = 0.0

    return wp.kernel(hold, module="unique")


def _accept_kernel(dtype: Any) -> wp.Kernel:
    def accept_steps(accept: wp.array(dtype=wp.int32), trial: wp.array2d(dtype=dtype), states: wp.array2d(dtype=dtype)):
        env, i = wp.tid()
        if accept[env] != 0:
            states[env, i] = trial[env, i]

    return wp.kernel(accept_steps, module="unique")


def _accept_items_kernel(m: int, cols: int) -> wp.Kernel:
    """Copy the trial linearization of a factor batch's items to the current one where the
    environment's step was accepted. Thread t: item t."""
    V, Jt = _vec(m), _mat(m, cols)

    def accept_items(
        num_factors: int,
        accept: wp.array(dtype=wp.int32),
        r_trial: wp.array(dtype=V),
        J_trial: wp.array(dtype=Jt),
        rho_trial: wp.array(dtype=float),
        r: wp.array(dtype=V),
        J: wp.array(dtype=Jt),
        rho: wp.array(dtype=float),
    ):
        t = wp.tid()
        if accept[t // num_factors] != 0:
            r[t] = r_trial[t]
            J[t] = J_trial[t]
            rho[t] = rho_trial[t]

    return wp.kernel(accept_items, module="unique")


@wp.kernel
def _accept_system_kernel(
    accept: wp.array(dtype=wp.int32),
    H_trial: wp.array3d(dtype=float),
    g_trial: wp.array2d(dtype=float),
    g2_trial: wp.array(dtype=float),
    H: wp.array3d(dtype=float),
    g: wp.array2d(dtype=float),
    g2: wp.array(dtype=float),
):
    """Copy row i of the trial normal equations to the current ones where the step was accepted."""
    env, i = wp.tid()
    if accept[env] == 0:
        return
    for j in range(H.shape[2]):
        H[env, i, j] = H_trial[env, i, j]
    g[env, i] = g_trial[env, i]
    if i == 0:
        g2[env] = g2_trial[env]


@wp.kernel
def _gradient_norm_kernel(active: wp.array(dtype=wp.int32), g: wp.array2d(dtype=float), g2: wp.array(dtype=float)):
    """g2[env] = |g|² (held components already zeroed in g)."""
    env, i = wp.tid()
    if active[env] != 0:
        wp.atomic_add(g2, env, g[env, i] * g[env, i])


def _solve_kernel(n: int) -> wp.Kernel:
    """Tile kernel, one block per environment: (H + diag(D)) δ = -g, n unknowns."""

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

    return wp.kernel(solve, module="unique")


@wp.kernel
def _damping_kernel(
    min_diagonal: float, H: wp.array3d(dtype=float), lam: wp.array(dtype=float), damping: wp.array2d(dtype=float)
):
    env, i = wp.tid()
    damping[env, i] = _damping_entry(lam[env], H[env, i, i], min_diagonal)


@wp.kernel
def _curvature_kernel(
    active: wp.array(dtype=wp.int32),
    H: wp.array3d(dtype=float),
    delta: wp.array2d(dtype=float),
    dHd: wp.array(dtype=float),
    dDd: wp.array(dtype=float),
    step_squared: wp.array(dtype=float),
):
    """The terms of the step's predicted reduction ½ δᵀHδ + λ δᵀDδ (D = diag(H)), and |δ|²."""
    env, i = wp.tid()
    if active[env] == 0:
        return
    hd = float(0.0)
    for j in range(H.shape[2]):
        hd += H[env, i, j] * delta[env, j]
    di = delta[env, i]
    wp.atomic_add(dHd, env, di * hd)
    wp.atomic_add(dDd, env, di * di * H[env, i, i])
    wp.atomic_add(step_squared, env, di * di)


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
    reduction: wp.array(dtype=float),
    new_cost: wp.array(dtype=float),
    step_squared: wp.array(dtype=float),
    dDd: wp.array(dtype=float),
    dHd: wp.array(dtype=float),
    gradient_squared: wp.array(dtype=float),
    new_gradient_squared: wp.array(dtype=float),
    lam: wp.array(dtype=float),
    rejected: wp.array(dtype=wp.int32),
    accept: wp.array(dtype=wp.int32),
    active: wp.array(dtype=wp.int32),
    reason: wp.array(dtype=wp.int32),
    iterations: wp.array(dtype=wp.int32),
    num_active: wp.array(dtype=wp.int32),
):
    env = wp.tid()
    accept[env] = 0
    if active[env] == 0:
        return
    quality = float(0.0)
    reject = int(0)
    converged = int(0)
    _classify_step(
        gauss_newton,
        cost[env],
        reduction[env],
        new_cost[env],
        step_squared[env],
        dDd[env],
        dHd[env],
        lam[env],
        gradient_squared[env],
        new_gradient_squared[env],
        state_tolerance,
        cost_tolerance,
        relative_reduction_tolerance,
        step_accept_threshold,
        quality,
        reject,
        converged,
    )
    iterations[env] = iterations[env] + 1
    if reject != 0:
        rejected[env] = rejected[env] + 1
    else:
        rejected[env] = 0
        accept[env] = 1
        cost[env] = new_cost[env]
    if converged != 0:
        active[env] = 0
        reason[env] = converged
    elif max_rejected > 0 and rejected[env] >= max_rejected:
        active[env] = 0
        reason[env] = -1
    if gauss_newton == 0:
        lam[env] = _updated_lambda(
            lam[env],
            reject,
            rejected[env],
            quality,
            initial_lambda,
            lambda_min,
            lambda_max,
            lambda_upscale,
            lambda_downscale,
            lambda_downscale_threshold,
            min_diagonal,
        )
    if active[env] != 0:
        wp.atomic_add(num_active, 0, 1)


@wp.kernel
def _continue_kernel(
    max_iterations: int,
    count: wp.array(dtype=wp.int32),
    num_active: wp.array(dtype=wp.int32),
    go: wp.array(dtype=wp.int32),
):
    """The test of a solve loop (capture_while): one more iteration while fewer than
    max_iterations ran and some environment is still active."""
    count[0] = count[0] + 1
    go[0] = wp.where(count[0] < max_iterations and num_active[0] > 0, 1, 0)


# ---------------------------------------------------------------------------------------------
# States, factors and the problem
# ---------------------------------------------------------------------------------------------


class StateBatch:
    """A batch of states of one kind, ``(environments, states)``; see :meth:`Problem.add_states`."""

    def __init__(
        self,
        states: wp.array,
        kind: _Kind,
        constant: np.ndarray,
        first_column: int,
        bounds: tuple[wp.array, wp.array] | None = None,
    ):
        self.states = states
        self.kind = kind
        self.manifold = kind.manifold
        self.tangent = kind.tangent
        self.num_states = states.shape[1]
        self.trial = wp.empty_like(states)  # x ⊞ δ of the current step
        columns = np.full(self.num_states, -1, dtype=np.int32)
        free = np.flatnonzero(~constant)
        columns[free] = first_column + kind.tangent * np.arange(free.size)
        self.num_unknowns = kind.tangent * free.size
        self.columns_host = columns
        self.columns = wp.array(columns, dtype=wp.int32, device=states.device)
        # Box bounds (vector batches): lower and upper, one entry per state, shared by every environment.
        self.bounded = bounds is not None
        if bounds is None:
            empty = wp.empty(0, dtype=kind.dtype, device=states.device)
            bounds = (empty, empty)
        self.lower, self.upper = bounds
        bounded = self.bounded
        self.plus_kernel = _cached(("plus", kind, bounded), lambda: _plus_kernel(kind, bounded))
        self.hold_kernel = _cached(("hold", kind), lambda: _hold_kernel(kind)) if bounded else None
        self.accept_kernel = _cached(("accept", kind.dtype), lambda: _accept_kernel(kind.dtype))

    def kernels(self) -> list[wp.Kernel]:
        return [k for k in (self.plus_kernel, self.hold_kernel, self.accept_kernel) if k is not None]


class _FactorBatch:
    """A batch of factors of one kind: built-in priors / betweens, custom residuals, constraints."""

    def __init__(self, spec: _ItemSpec, slots, data, loss, step, device):
        self.spec = spec
        self.slots = slots  # [(StateBatch, indices)]
        self.m = spec.m
        self.dims = tuple(b.tangent for b, _ in slots)
        self.num_factors = len(slots[0][1])
        self.loss = loss or RobustLoss()
        self.step = step
        # Per-factor data: (environments, factors), or one row (1, factors) every environment shares.
        self.data = data
        self.data_env = 0 if data is not None and data.shape[0] == 1 else 1
        self.indices = [wp.array(idx.astype(np.int32), dtype=wp.int32, device=device) for _, idx in slots]
        cols = np.stack([b.columns_host[i] for b, i in slots], axis=1).astype(np.int32)
        self.columns = wp.array(cols, dtype=wp.int32, device=device)
        self.kernel = _cached(spec, lambda: _item_kernel(spec))
        self.assemble = _cached(("assemble", spec.m, self.dims), lambda: _assemble_kernel(spec.m, self.dims))
        # Constraints: kind, and the multipliers and penalty a ConstrainedSolver sets.
        self.inequality = 0
        self.multipliers: wp.array | None = None
        self.penalty: wp.array | None = None
        self._placeholders: dict = {}

    def kernels(self) -> list[wp.Kernel]:
        return [self.kernel, self.assemble]

    def _placeholder(self, name: str, shape, dtype, device) -> wp.array:
        """An unused argument the kernel signature still needs (no data, no multipliers)."""
        array = self._placeholders.get(name)
        if array is None or array.shape != shape:
            array = self._placeholders[name] = wp.zeros(shape, dtype=dtype, device=device)
        return array

    def evaluate(
        self,
        num_envs,
        use_trial,
        with_jac,
        cost,
        active,
        residuals,
        jacobians,
        mode=0,
        item_rho=None,
        reference=None,
        reduction=None,
    ):
        """Evaluate every item at the states (or the trial states) into ``residuals`` (and
        ``jacobians``, ``item_rho`` with ``with_jac``); with ``reference`` = (residuals, rho) at x,
        add each item's cost reduction from it to ``reduction``."""
        b0, b1 = self.slots[0][0], self.slots[-1][0]
        device = cost.device
        if item_rho is None:
            item_rho = self._placeholder("item_rho", (1,), float, device)
        diff = int(reference is not None)
        if reference is None:
            reference = (self._placeholder("ref_residuals", (1,), _vec(self.m), device), item_rho)
            reduction = self._placeholder("reduction", (1,), float, device)
        data = self.data
        if data is None:
            data = self._placeholder("data", (num_envs, self.num_factors), float, device)
        multipliers = self.multipliers
        if multipliers is None:
            multipliers = self._placeholder("multipliers", (1, 1), _vec(self.m), device)
        penalty = self.penalty if self.penalty is not None else self._placeholder("penalty", (1,), float, device)
        code, la, lb = self.loss.code()
        wp.launch(
            self.kernel,
            dim=num_envs * self.num_factors,
            inputs=[
                b0.trial if use_trial else b0.states,
                self.indices[0],
                b1.trial if use_trial else b1.states,
                self.indices[-1],
                data,
                self.data_env,
                self.num_factors,
                int(with_jac),
                self.step,
                code,
                la,
                lb,
                multipliers,
                penalty,
                self.inequality,
                mode,
                active,
                residuals,
                jacobians,
                cost,
                diff,
                reference[0],
                reference[1],
                item_rho,
                reduction,
            ],
            device=device,
        )


class Problem:
    """A batch of nonlinear least-squares problems of one shape, one per environment.

    Every array has a leading environment dimension. The cost of an environment is half the sum
    over its factors of the (robustified) squared residual norm. :meth:`Solver.solve` updates the
    state arrays in place; problems with constraints (:meth:`add_constraint`) are solved by
    :class:`ConstrainedSolver`.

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

    @property
    def constraints(self) -> list[_FactorBatch]:
        return [f for f in self.factor_batches if f.spec.constraint]

    def _use(self, array: wp.array, owner: str, name: str, rows: int | None = None) -> None:
        rows = self.num_envs if rows is None else rows
        if not array.device.is_cuda:
            raise ValueError(f"{owner}: {name} must be a CUDA array (got {array.device}).")
        if array.ndim != 2 or array.shape[0] != rows:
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
        self,
        states: wp.array,
        manifold: Manifold = Manifold.VECTOR,
        constant: Sequence[int] | None = None,
        lower: Any = None,
        upper: Any = None,
    ) -> StateBatch:
        """Adds a batch of states, ``(environments, states)``, the unknowns. Solves update it in place.

        Args:
            states: 2D CUDA array of the initial states, in the dtype of ``manifold``.
            manifold: The kind of the states.
            constant: Indices of states that stay fixed in every environment (e.g. the first pose
                of a pose graph, which fixes its gauge).
            lower, upper: Box bounds of a ``VECTOR`` batch (joint limits, say): ``lower <= x <=
                upper`` component by component, shared by every environment. Each is a scalar, one
                state's components, or an array of one entry per state (NumPy-broadcast to
                ``(states, components)``); ``-inf`` / ``inf`` leave a component unbounded, and
                giving only one side leaves the other unbounded. Solves keep the states inside
                (an active set holds components at a bound the step would cross, the update is
                projected into the box); the initial states must lie inside.
        """
        owner = "Problem.add_states"
        self._use(states, owner, "states")
        kind = _kind(manifold, states.dtype)
        mask = np.zeros(states.shape[1], dtype=bool)
        if constant is not None:
            mask[np.asarray(constant, dtype=np.int64)] = True
        bounds = None
        if lower is not None or upper is not None:
            if kind.manifold != Manifold.VECTOR:
                raise ValueError(
                    f"{owner}: box bounds apply to VECTOR states (got {kind.manifold.name}). "
                    "Fix: bound a Lie-group state with an inequality constraint (add_constraint)."
                )
            shape = (states.shape[1], kind.tangent)
            sides = []
            for side, fill in ((lower, -np.inf), (upper, np.inf)):
                value = np.full(shape, fill) if side is None else np.asarray(side, dtype=np.float32)
                if kind.scalar and value.ndim == 1:
                    value = value[:, None]  # scalar states: one bound per state
                try:
                    sides.append(np.ascontiguousarray(np.broadcast_to(value, shape), dtype=np.float32))
                except ValueError:
                    raise ValueError(
                        f"{owner}: lower and upper must broadcast to (states, components) = {shape} "
                        f"(got shape {np.shape(side)})."
                    ) from None
            if np.any(sides[0] > sides[1]):
                raise ValueError(f"{owner}: lower exceeds upper. Fix: pass lower <= upper for every component.")
            bounds = tuple(
                wp.array(s[:, 0] if kind.scalar else s, dtype=kind.dtype, device=states.device) for s in sides
            )
        batch = StateBatch(states, kind, mask, self.num_unknowns, bounds)
        self.num_unknowns += batch.num_unknowns
        self.state_batches.append(batch)
        return batch

    @staticmethod
    def _slots(states, k: int | None, owner: str):
        slots = []
        for batch, given in states:
            if given is None:
                idx = np.arange(k if k is not None else batch.num_states)
            else:
                idx = np.asarray(given, dtype=np.int64)
            if k is None:
                k = idx.shape[0]
            if idx.shape != (k,) or (k and (idx.min() < 0 or idx.max() >= batch.num_states)):
                raise ValueError(f"{owner}: every slot needs {k} state indices in [0, {batch.num_states}).")
            slots.append((batch, idx))
        return slots

    def _add_builtin(self, source, slots, measurements, loss, owner) -> None:
        self._use(measurements, owner, "measurements")
        kind = slots[0][0].kind
        if any(b.kind != kind for b, _ in slots):
            raise ValueError(f"{owner}: the states of one factor batch must be of one kind.")
        if not wp.types.types_equal(measurements.dtype, kind.dtype):
            raise TypeError(f"{owner}: measurements must have the states' dtype {wp.types.type_repr(kind.dtype)}.")
        slots = self._slots(slots, measurements.shape[1], owner)
        spec = _ItemSpec(source, tuple(b.kind for b, _ in slots), kind.tangent)
        self.factor_batches.append(_FactorBatch(spec, slots, measurements, loss, 0.0, self.device))

    def add_prior(
        self,
        states: StateBatch,
        measurements: wp.array,
        indices: Sequence[int] | None = None,
        loss: RobustLoss | None = None,
    ) -> None:
        """Adds priors ``r = Log(Z⁻¹ X)`` (``x - z`` for vectors): factor ``f`` of each environment pulls
        state ``indices[f]`` toward ``measurements[env, f]`` (by default ``indices[f] = f``)."""
        self._add_builtin("prior", [(states, indices)], measurements, loss, "Problem.add_prior")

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
        self._add_builtin(
            "between",
            [(states, pairs[:, 0]), (right or states, pairs[:, 1])],
            measurements,
            loss,
            "Problem.add_between",
        )

    def _add_custom(self, owner, residual, states, num_residuals, data, jacobian, loss, step, constraint):
        if not 1 <= len(states) <= 2:
            raise ValueError(f"{owner}: factors read one or two states (got {len(states)} slots).")
        if data is not None:
            if data.ndim == 1:  # one entry per factor, shared by every environment
                data = data.reshape((1, data.shape[0]))
                self._use(data, owner, "data", rows=1)
            else:
                self._use(data, owner, "data")
        slots = self._slots(states, data.shape[1] if data is not None else None, owner)
        cols = sum(b.tangent for b, _ in slots)
        if num_residuals > 64 or cols > 64:
            raise ValueError(f"{owner}: {num_residuals} residuals x {cols} columns is too large for one item.")
        spec = _ItemSpec(
            "custom",
            tuple(b.kind for b, _ in slots),
            num_residuals,
            data.dtype if data is not None else None,
            residual,
            jacobian,
            constraint,
        )
        factor = _FactorBatch(spec, slots, data, loss, step, self.device)
        self.factor_batches.append(factor)
        return factor

    def add_custom(
        self,
        residual: wp.Function,
        states: Sequence[tuple[StateBatch, Any]],
        num_residuals: int,
        data: wp.array | None = None,
        jacobian: wp.Function | None = None,
        loss: RobustLoss | None = None,
        numeric_step: float = 1e-3,
    ) -> None:
        """Adds factors whose residual is a Warp function.

        Factor ``f`` of an environment reads one state per slot, ``states[b] = (batch, indices)``:
        state ``indices[f]`` of ``batch``. ``residual`` takes those states (in their dtypes) and,
        with ``data``, the factor's entry ``data[env, f]``, and returns a vector of
        ``num_residuals`` floats: ``residual(x0[, x1][, d])``.

        The Jacobian, with respect to each state's tangent under right perturbation (``x ⊞ δ``), is
        ``jacobian(...)`` if given (same arguments; returns a ``num_residuals x (sum of the slots'
        tangent sizes)`` matrix), otherwise central differences with step ``numeric_step`` on the
        manifold, in the same kernel.

        Args:
            residual: A ``@wp.func``.
            states: One or two ``(batch, indices)`` pairs, one index per factor in each.
            num_residuals: Length of the vector ``residual`` returns.
            data: Optional CUDA array of any dtype, passed per factor: ``(environments, factors)``, or
                ``(factors,)`` shared by every environment (geometry, say).
            jacobian: Optional ``@wp.func`` returning the analytic Jacobian.
            loss: Optional robust loss.
            numeric_step: Step of the numeric Jacobian.
        """
        self._add_custom(
            "Problem.add_custom", residual, states, num_residuals, data, jacobian, loss, numeric_step, False
        )

    def add_constraint(
        self,
        constraint: wp.Function,
        states: Sequence[tuple[StateBatch, Any]],
        num_residuals: int,
        kind: str = "equality",
        data: wp.array | None = None,
        jacobian: wp.Function | None = None,
        numeric_step: float = 1e-3,
    ) -> None:
        """Adds constraints ``c(x) = 0`` (``kind="equality"``) or ``c(x) <= 0`` (``"inequality"``),
        row by row, solved by :class:`ConstrainedSolver` (augmented Lagrangian).

        ``constraint`` is a Warp function like a custom residual (:meth:`add_custom`): it takes the
        slot states and the optional ``data[env, f]`` and returns a vector of ``num_residuals``
        constraint values; ``jacobian`` is optional likewise (numeric otherwise).
        """
        if kind not in ("equality", "inequality"):
            raise ValueError(f"Problem.add_constraint: kind must be 'equality' or 'inequality' (got {kind!r}).")
        factor = self._add_custom(
            "Problem.add_constraint", constraint, states, num_residuals, data, jacobian, None, numeric_step, True
        )
        factor.inequality = int(kind == "inequality")


# ---------------------------------------------------------------------------------------------
# The solvers
# ---------------------------------------------------------------------------------------------


@dataclass
class SolveResult:
    """Per-environment outcome of a solve (CUDA arrays; NumPy copies via ``.numpy()``).

    The arrays are the solver's buffers for the problem: the next solve of the same problem
    overwrites them (``wp.clone`` to keep them).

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


class _System:
    """One linearization of every environment: each item's residual, Jacobian and rho, the normal
    equations H, g (components held at bounds already taken out) and |g|²."""

    def __init__(self, problem: Problem):
        E, n, dev = problem.num_envs, problem.num_unknowns, problem.device
        self.items = []  # per factor batch: residuals, Jacobians, and their float views for the assembly
        self.item_rho = []
        for f in problem.factor_batches:
            count = E * f.num_factors
            r = wp.empty(count, dtype=_vec(f.m), device=dev)
            J = wp.empty(count, dtype=_mat(f.m, sum(f.dims)), device=dev)
            # float views, shaped explicitly: viewing a 1x1 matrix as floats collapses its dimensions
            r3 = r.view(float).reshape((count, f.m, 1))
            J3 = J.view(float).reshape((count, f.m, sum(f.dims)))
            self.items.append((r, J, r3, J3))
            self.item_rho.append(wp.empty(count, dtype=float, device=dev))
        self.H = wp.empty((E, n, n), dtype=float, device=dev)
        self.g = wp.empty((E, n), dtype=float, device=dev)
        self.g3 = self.g.reshape((E, n, 1))
        self.g2 = wp.empty(E, dtype=float, device=dev)


class _Workspace:
    """The solver's buffers for one problem, kept between solves (and between AL inner solves).

    ``current`` is the linearization at the states, ``trial`` the one at the trial states x ⊞ δ:
    each iteration linearizes once, at the trial, and an accepted step copies it to ``current``.
    """

    def __init__(self, problem: Problem):
        E, n, dev = problem.num_envs, problem.num_unknowns, problem.device
        self.num_factor_batches = len(problem.factor_batches)
        self.current = _System(problem)
        self.trial = _System(problem)
        self.D = wp.empty((E, n), dtype=float, device=dev)
        self.delta = wp.empty((E, n), dtype=float, device=dev)
        self.scalars = {
            name: wp.empty(E, dtype=float, device=dev)
            for name in ("cost", "new_cost", "reduction", "scratch", "dHd", "dDd", "step2", "lam")
        }
        self.ints = {
            name: wp.empty(E, dtype=wp.int32, device=dev)
            for name in ("rejected", "accept", "active", "reason", "iterations")
        }
        self.initial_cost = wp.empty(E, dtype=float, device=dev)
        # The inner loop's test (capture_while): iterations run, environments still active, go.
        self.loop = {name: wp.zeros(1, dtype=wp.int32, device=dev) for name in ("count", "num_active", "go")}
        self.al = None  # the ConstrainedSolver's state (_ALState), kept between solves
        self.solve_kernel = _cached(("solve", n), lambda: _solve_kernel(n))
        self.accept_items = [
            _cached(("accept_items", f.m, sum(f.dims)), lambda f=f: _accept_items_kernel(f.m, sum(f.dims)))
            for f in problem.factor_batches
        ]
        for kernel in (
            [_damping_kernel, self.solve_kernel, *self.accept_items]
            + [k for b in problem.state_batches for k in b.kernels()]
            + [k for f in problem.factor_batches for k in f.kernels()]
        ):
            _prepare(kernel)

    @property
    def items(self):
        """The residuals and Jacobians at the states (``current``)."""
        return self.current.items


class Solver:
    """Levenberg-Marquardt or Gauss-Newton over every environment of a :class:`Problem` at once.

    Each iteration solves the damped normal equations at the states, linearizes at the trial
    states x ⊞ δ, and takes or rejects the step per environment (cuNLSDx ``step``). The test is
    built to converge below the float32 resolution of the cost: the actual reduction is summed
    item by item (exact where residuals do not change), and a step whose predicted reduction is
    below that resolution (about 2e-6 of the cost; near a constrained optimum, where objective and
    constraints balance) is taken iff it lowers the gradient norm |g|, which float32 resolves
    far more finely. A taken step's linearization is the next iteration's.

    Solves read nothing back during a graph capture, so after one solve of a problem (which
    allocates its buffers and loads its kernels), ``solve`` can be captured in a CUDA graph
    (``wp.ScopedCapture``) and replayed, converging or ``real_time``. Outside a capture the
    converging loop reads its flag back after each iteration.

    Args:
        method: ``"levenberg_marquardt"`` or ``"gauss_newton"``.
        max_iterations: Iterations per solve.
        cost_tolerance, state_tolerance, relative_reduction_tolerance: Convergence tests, per
            environment (cuNLSDx ``step::StepTolerances``).
        real_time: Run exactly ``max_iterations`` iterations; otherwise stop once every
            environment has converged (a ``wp.capture_while`` loop on a device flag).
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

    @staticmethod
    def _workspace(problem: Problem) -> _Workspace:
        ws = getattr(problem, "_workspace", None)
        if (
            ws is None
            or ws.current.H.shape[1] != problem.num_unknowns
            or ws.num_factor_batches != len(problem.factor_batches)
        ):
            for kernel in (
                _curvature_kernel,
                _classify_kernel,
                _continue_kernel,
                _violation_kernel,
                _multiplier_kernel,
                _outer_kernel,
                _forget_multipliers_kernel,
                _accept_system_kernel,
                _gradient_norm_kernel,
            ):
                _prepare(kernel)
            ws = problem._workspace = _Workspace(problem)
        return ws

    @staticmethod
    def _check(problem: Problem) -> None:
        n = problem.num_unknowns
        if n == 0 or not problem.factor_batches:
            raise ValueError("Solver.solve: the problem has no free states or no factors.")
        if n > 128:
            raise ValueError(
                f"Solver.solve: {n} unknowns per environment exceed the dense tile solve's limit of 128. "
                "Fix: split the problem or use a sparse solver."
            )

    @staticmethod
    def _evaluate(problem, ws, use_trial, with_jac, cost, active, mode=0, factors=None) -> None:
        """Evaluate the factor batches (all, or ``factors``) into the current system's buffers."""
        cost.zero_()
        for f, (r, J, _, _), rho in zip(problem.factor_batches, ws.current.items, ws.current.item_rho, strict=True):
            if factors is None or f in factors:
                f.evaluate(problem.num_envs, use_trial, with_jac, cost, active, r, J, mode, rho)

    @staticmethod
    def _linearize(problem: Problem, ws: _Workspace, at_trial: bool, cost: wp.array) -> None:
        """Linearize every active environment at its states (into ``ws.current``) or at its trial
        states (into ``ws.trial``, adding each item's cost reduction from the current
        linearization to ``reduction``): residuals, Jacobians, the normal equations with the
        components held at their bounds taken out, and |g|²."""
        E, dev = problem.num_envs, problem.device
        act = ws.ints["active"]
        system = ws.trial if at_trial else ws.current
        system.H.zero_()
        system.g.zero_()
        system.g2.zero_()
        cost.zero_()
        reduction = ws.scalars["reduction"]
        if at_trial:
            reduction.zero_()
        for k, f in enumerate(problem.factor_batches):
            r, J, r3, J3 = system.items[k]
            reference = (ws.current.items[k][0], ws.current.item_rho[k]) if at_trial else None
            f.evaluate(E, at_trial, True, cost, act, r, J, 0, system.item_rho[k], reference, reduction)
            wp.launch_tiled(
                f.assemble,
                dim=[E * f.num_factors],
                inputs=[J3, r3, f.columns, f.num_factors, act, system.H, system.g3],
                block_dim=32,
                device=dev,
            )
        # Bounded components the step would push out of their box stay at their bound.
        for b in problem.state_batches:
            if b.bounded:
                wp.launch(
                    b.hold_kernel,
                    dim=(E, b.num_states, b.tangent),
                    inputs=[b.trial if at_trial else b.states, b.columns, b.lower, b.upper, act, system.H, system.g],
                    device=dev,
                )
        wp.launch(_gradient_norm_kernel, dim=system.g.shape, inputs=[act, system.g, system.g2], device=dev)

    def _iteration(self, problem: Problem, ws: _Workspace, gn: int, test: bool = False) -> None:
        """One iteration for every active environment; with ``test``, then the loop's test."""
        E, dev, n = problem.num_envs, problem.device, problem.num_unknowns
        s, i, cur = ws.scalars, ws.ints, ws.current
        act = i["active"]
        ws.loop["num_active"].zero_()
        # Damping, the tile solve, and the curvature terms of the predicted reduction.
        wp.launch(
            _damping_kernel, dim=(E, n), inputs=[0.0 if gn else self.damping[6], cur.H, s["lam"], ws.D], device=dev
        )
        wp.launch_tiled(ws.solve_kernel, dim=[E], inputs=[cur.H, ws.D, cur.g, act, ws.delta], block_dim=64, device=dev)
        for name in ("dHd", "dDd", "step2"):
            s[name].zero_()
        wp.launch(
            _curvature_kernel, dim=(E, n), inputs=[act, cur.H, ws.delta, s["dHd"], s["dDd"], s["step2"]], device=dev
        )
        # x ⊞ δ, linearized there (its cost, the reduction, the gradient), accept or reject.
        for b in problem.state_batches:
            wp.launch(
                b.plus_kernel,
                dim=(E, b.num_states),
                inputs=[b.states, b.columns, b.lower, b.upper, act, ws.delta, b.trial],
                device=dev,
            )
        self._linearize(problem, ws, True, s["new_cost"])
        wp.launch(
            _classify_kernel,
            dim=E,
            inputs=[
                gn,
                *self.tolerances,
                *self.damping,
                self.max_rejected,
                s["cost"],
                s["reduction"],
                s["new_cost"],
                s["step2"],
                s["dDd"],
                s["dHd"],
                cur.g2,
                ws.trial.g2,
                s["lam"],
                i["rejected"],
                i["accept"],
                act,
                i["reason"],
                i["iterations"],
                ws.loop["num_active"],
            ],
            device=dev,
        )
        # An accepted step: the trial states and their linearization become the current ones.
        accept = i["accept"]
        for b in problem.state_batches:
            wp.launch(b.accept_kernel, dim=(E, b.num_states), inputs=[accept, b.trial, b.states], device=dev)
        trial = ws.trial
        wp.launch(
            _accept_system_kernel,
            dim=(E, n),
            inputs=[accept, trial.H, trial.g, trial.g2, cur.H, cur.g, cur.g2],
            device=dev,
        )
        for k, f in enumerate(problem.factor_batches):
            wp.launch(
                ws.accept_items[k],
                dim=E * f.num_factors,
                inputs=[
                    f.num_factors,
                    accept,
                    trial.items[k][0],
                    trial.items[k][1],
                    trial.item_rho[k],
                    cur.items[k][0],
                    cur.items[k][1],
                    cur.item_rho[k],
                ],
                device=dev,
            )
        if test:
            wp.launch(
                _continue_kernel,
                dim=1,
                inputs=[self.max_iterations, ws.loop["count"], ws.loop["num_active"], ws.loop["go"]],
                device=dev,
            )

    def solve(self, problem: Problem, active: wp.array | None = None) -> SolveResult:
        """Solves every environment of ``problem`` (or those with ``active[env] != 0``); updates its
        state arrays in place."""
        if problem.constraints and not getattr(problem, "_in_constrained_solve", False):
            raise ValueError("Solver.solve: the problem has constraints. Fix: use ConstrainedSolver.")
        self._check(problem)
        ws = self._workspace(problem)
        s, i = ws.scalars, ws.ints
        gn = int(self.method == "gauss_newton")
        s["lam"].fill_(0.0 if gn else self.damping[0])
        for name in ("rejected", "accept", "reason", "iterations"):
            i[name].zero_()
        if active is None:
            i["active"].fill_(1)
        else:
            wp.copy(i["active"], active)
        self._linearize(problem, ws, False, s["cost"])
        wp.copy(ws.initial_cost, s["cost"])
        if self.real_time:
            for _ in range(self.max_iterations):
                self._iteration(problem, ws, gn)
        elif self.max_iterations > 0:
            ws.loop["count"].zero_()
            ws.loop["go"].fill_(1)
            wp.capture_while(ws.loop["go"], self._iteration, problem=problem, ws=ws, gn=gn, test=True)
        return SolveResult(ws.initial_cost, s["cost"], i["iterations"], i["reason"])


# ---- Augmented Lagrangian


@wp.kernel
def _violation_kernel(
    rows: int,
    inequality: int,
    active: wp.array(dtype=wp.int32),
    values: wp.array(dtype=float),
    violation: wp.array(dtype=float),
):
    """violation[env] = max over the batch's rows of the row violation (|c| or max(c, 0))."""
    k = wp.tid()
    env = k // rows
    if active[env] == 0:
        return
    wp.atomic_max(violation, env, _row_violation(values[k], inequality))


@wp.kernel
def _multiplier_kernel(
    rows: int,
    inequality: int,
    running: wp.array(dtype=wp.int32),
    values: wp.array(dtype=float),
    penalty: wp.array(dtype=float),
    multipliers: wp.array(dtype=float),
):
    """lambda <- UpdatedMultiplier(lambda, rho, c) for every row of the environments still running."""
    k = wp.tid()
    env = k // rows
    if running[env] == 0:
        return
    multipliers[k] = _updated_multiplier(multipliers[k], penalty[env], values[k], inequality)


@wp.kernel
def _outer_kernel(
    tolerance: float,
    violation_decrease: float,
    penalty_increase: float,
    max_penalty: float,
    stagnation: float,
    inner_reason: wp.array(dtype=wp.int32),
    inner_iterations: wp.array(dtype=wp.int32),
    violation: wp.array2d(dtype=float),
    prev_violation: wp.array2d(dtype=float),
    penalty: wp.array2d(dtype=float),
    running: wp.array(dtype=wp.int32),
    status: wp.array(dtype=wp.int32),
    outer_iterations: wp.array(dtype=wp.int32),
    total_iterations: wp.array(dtype=wp.int32),
    worst_violation: wp.array(dtype=float),
    num_running: wp.array(dtype=wp.int32),
):
    """One outer step per environment: penalty growth per constraint batch (cuNLSDx rule), and
    this solver's stopping policy: done once feasible, stalled once a batch stalls at max_penalty."""
    env = wp.tid()
    if running[env] == 0:
        return
    outer_iterations[env] = outer_iterations[env] + 1
    total_iterations[env] = total_iterations[env] + inner_iterations[env]
    at_cap = int(0)
    if inner_reason[env] == 0:  # the inner solve ran out of iterations
        at_cap = 1
    stalled = int(0)
    worst = float(0.0)
    for c in range(violation.shape[0]):
        v = violation[c, env]
        worst = wp.max(worst, v)
        penalty[c, env] = _updated_penalty(
            v,
            prev_violation[c, env],
            penalty[c, env],
            tolerance,
            at_cap,
            violation_decrease,
            penalty_increase,
            max_penalty,
            stagnation,
            stalled,
        )
        prev_violation[c, env] = v
    worst_violation[env] = worst
    if worst <= tolerance:
        running[env] = 0
        status[env] = 1  # feasible
    elif stalled != 0:
        running[env] = 0
        status[env] = 2  # stalled at max_penalty
    else:
        wp.atomic_add(num_running, 0, 1)


@wp.kernel
def _forget_multipliers_kernel(rows: int, status: wp.array(dtype=wp.int32), multipliers: wp.array(dtype=float)):
    """A warm start keeps an environment's multipliers only if its last solve ended feasible."""
    k = wp.tid()
    if status[k // rows] != 1:
        multipliers[k] = 0.0


@dataclass
class ConstrainedSolveResult:
    """Per-environment outcome of a constrained solve (CUDA arrays: the solver's buffers for the
    problem, overwritten by its next solve).

    Attributes:
        cost: Cost of the unconstrained factors at the solution.
        violation: Largest constraint violation (|c| for equalities, max(c, 0) for inequalities).
        outer_iterations: Outer (multiplier) iterations each environment ran.
        iterations: Inner (Levenberg-Marquardt / Gauss-Newton) iterations, summed over the outer ones.
        status: 1 feasible, 2 stalled (violation stagnating at max_penalty), 0 still running at
            max_outer_iterations.
    """

    cost: wp.array
    violation: wp.array
    outer_iterations: wp.array
    iterations: wp.array
    status: wp.array


class _ALState:
    """A ConstrainedSolver's per-problem state, allocated once and kept between solves: penalties
    and violations per constraint batch and environment, the multipliers, the outcome."""

    def __init__(self, problem: Problem, constraints: list):
        E, C, dev = problem.num_envs, len(constraints), problem.device
        self.constraints = constraints
        self.penalty = wp.empty((C, E), dtype=float, device=dev)
        self.violation = wp.empty((C, E), dtype=float, device=dev)
        self.prev_violation = wp.empty((C, E), dtype=float, device=dev)
        self.running = wp.empty(E, dtype=wp.int32, device=dev)
        self.status = wp.empty(E, dtype=wp.int32, device=dev)
        self.outer = wp.empty(E, dtype=wp.int32, device=dev)
        self.iterations = wp.empty(E, dtype=wp.int32, device=dev)
        self.worst = wp.empty(E, dtype=float, device=dev)  # each environment's violation at its last step
        self.cost = wp.empty(E, dtype=float, device=dev)
        self.everyone = wp.ones(E, dtype=wp.int32, device=dev)
        # The outer loop's test (capture_while): outer iterations run, environments running, go.
        self.loop = {name: wp.zeros(1, dtype=wp.int32, device=dev) for name in ("count", "num_running", "go")}
        for c, f in enumerate(constraints):
            f.multipliers = wp.zeros((E, f.num_factors), dtype=_vec(f.m), device=dev)
            f.penalty = self.penalty[c]


class ConstrainedSolver:
    """Augmented Lagrangian over every environment of a :class:`Problem` with constraints.

    Each outer iteration solves the problem with the constraints as penalized residuals
    ``sqrt(rho) (c + lambda / rho)`` (inactive inequality rows dropped), then updates the multipliers
    with the penalty that solve used (``lambda <- lambda + rho c``: the multiplier estimate of its
    optimum), and only then grows the penalty where the violation did not fall enough (cuNLSDx
    ``al``). The loop policy is this solver's: an environment stops once feasible
    (``constraint_tolerance``), or when a constraint stalls at ``max_penalty``.

    Args:
        inner: The inner solver (Levenberg-Marquardt by default).
        max_outer_iterations: Outer iterations.
        constraint_tolerance: Feasibility: largest violation allowed.
        initial_penalty, penalty_increase, max_penalty, violation_decrease, stagnation: The
            penalty rule (cuNLSDx ``al::PenaltyRule``). A moderate ``penalty_increase`` matters in
            float32: growing the penalty tenfold per step reaches ill-conditioned systems before
            the multipliers have converged.
        warm_start: Start each solve from the multipliers the previous solve of the problem ended
            with, in the environments where it ended feasible (zero elsewhere; the penalties
            restart at ``initial_penalty``). For a sequence of nearby problems (tracking a moving
            target) the active constraints then hold from the first outer iteration; otherwise
            every solve starts from zero multipliers.
        real_time: Run exactly ``max_outer_iterations`` outer iterations (each with the inner
            solver's own ``real_time`` setting); otherwise stop once every environment is feasible
            or stalled (a ``wp.capture_while`` loop on a device flag).

    Like :class:`Solver`, after one solve of a problem the solve can be captured in a CUDA graph
    and replayed (the loops become conditional graph nodes).
    """

    def __init__(
        self,
        inner: Solver | None = None,
        max_outer_iterations: int = 20,
        constraint_tolerance: float = 1e-4,
        initial_penalty: float = 10.0,
        penalty_increase: float = 4.0,
        max_penalty: float = 1e8,
        violation_decrease: float = 0.25,
        stagnation: float = 0.9,
        warm_start: bool = False,
        real_time: bool = False,
    ):
        self.inner = inner or Solver(max_iterations=30)
        self.max_outer_iterations = max_outer_iterations
        self.tolerance = constraint_tolerance
        self.initial_penalty = initial_penalty
        self.rule = (violation_decrease, penalty_increase, max_penalty, stagnation)
        self.warm_start = warm_start
        self.real_time = real_time

    def _outer_iteration(self, problem: Problem, ws: _Workspace, al: _ALState, test: bool = False) -> None:
        """One outer iteration for the running environments: the inner solve, the violations, the
        multipliers, the penalty and stopping rule; with ``test``, then the loop's test."""
        E, dev = problem.num_envs, problem.device
        index = {id(f): k for k, f in enumerate(problem.factor_batches)}
        inner = self.inner.solve(problem, active=al.running)
        # Raw constraint values at x: the violations.
        al.violation.zero_()
        for c, f in enumerate(al.constraints):
            r, J, _, _ = ws.items[index[id(f)]]
            f.evaluate(E, False, False, ws.scalars["scratch"], al.running, r, J, mode=1)
            wp.launch(
                _violation_kernel,
                dim=E * f.num_factors * f.m,
                inputs=[f.num_factors * f.m, f.inequality, al.running, r.view(float).reshape(-1), al.violation[c]],
                device=dev,
            )
        # The multipliers first, with the penalty the inner solve used: lambda + rho c(x) is the multiplier
        # estimate of that subproblem's optimum (with a penalty grown in between it overshoots,
        # and the violation oscillates with growing amplitude).
        for c, f in enumerate(al.constraints):
            r, _, _, _ = ws.items[index[id(f)]]
            wp.launch(
                _multiplier_kernel,
                dim=E * f.num_factors * f.m,
                inputs=[
                    f.num_factors * f.m,
                    f.inequality,
                    al.running,
                    r.view(float).reshape(-1),
                    al.penalty[c],
                    f.multipliers.view(float).reshape(-1),
                ],
                device=dev,
            )
        # Then the penalty growth and the stopping rule.
        al.loop["num_running"].zero_()
        wp.launch(
            _outer_kernel,
            dim=E,
            inputs=[
                self.tolerance,
                *self.rule,
                inner.reason,
                inner.iterations,
                al.violation,
                al.prev_violation,
                al.penalty,
                al.running,
                al.status,
                al.outer,
                al.iterations,
                al.worst,
                al.loop["num_running"],
            ],
            device=dev,
        )
        if test:
            wp.launch(
                _continue_kernel,
                dim=1,
                inputs=[self.max_outer_iterations, al.loop["count"], al.loop["num_running"], al.loop["go"]],
                device=dev,
            )

    def solve(self, problem: Problem) -> ConstrainedSolveResult:
        """Solves every environment of ``problem``; updates its state arrays in place."""
        constraints = problem.constraints
        if not constraints:
            raise ValueError("ConstrainedSolver.solve: the problem has no constraints. Fix: use Solver.")
        Solver._check(problem)
        ws = Solver._workspace(problem)
        al = ws.al
        fresh = al is None or al.constraints != constraints
        if fresh:
            al = ws.al = _ALState(problem, constraints)
        else:
            for f in constraints:
                if self.warm_start:
                    rows = f.num_factors * f.m
                    wp.launch(
                        _forget_multipliers_kernel,
                        dim=problem.num_envs * rows,
                        inputs=[rows, al.status, f.multipliers.view(float).reshape(-1)],
                        device=problem.device,
                    )
                else:
                    f.multipliers.zero_()
        al.penalty.fill_(self.initial_penalty)
        al.prev_violation.fill_(float("inf"))
        al.running.fill_(1)
        for a in (al.status, al.outer, al.iterations):
            a.zero_()
        problem._in_constrained_solve = True
        try:
            if self.real_time:
                for _ in range(self.max_outer_iterations):
                    self._outer_iteration(problem, ws, al)
            elif self.max_outer_iterations > 0:
                al.loop["count"].zero_()
                al.loop["go"].fill_(1)
                wp.capture_while(al.loop["go"], self._outer_iteration, problem=problem, ws=ws, al=al, test=True)
            # The objective at the solution: the cost of the unconstrained factors.
            objective = [f for f in problem.factor_batches if not f.spec.constraint]
            Solver._evaluate(problem, ws, False, False, al.cost, al.everyone, factors=objective)
        finally:
            problem._in_constrained_solve = False
        return ConstrainedSolveResult(al.cost, al.worst, al.outer, al.iterations, al.status)
