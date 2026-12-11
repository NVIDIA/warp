# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The optimizers' kernels: generated per factor and state kind (cached), and the fixed step-control
and augmented-Lagrangian kernels."""

import itertools
import linecache
from dataclasses import dataclass
from typing import Any

import warp as wp
from warp._src.optim.least_squares._build import (
    _FEASIBLE,
    _MAX_ITERATIONS,
    _PENALTY_STALLED,
    _al_builtins,
    _al_update_group,
    _al_update_row,
    _diagonal_damping_term,
    _held_at_bound,
    _loss_builtins,
    _mat,
    _project_to_box,
    _step_begin,
    _step_decide,
    _step_finish,
    _vec,
)
from warp._src.optim.least_squares._types import Manifold, _Kind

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


def _identity(dtype):
    """``x -> x`` for one dtype, as a Warp function."""

    def identity(x: dtype):
        return x

    return wp.func(identity, module="unique")


_MAX_DATA = 4  # per-factor data arrays a custom factor can take
# (row, column) stride of each data array: (1, 1) per environment, (0, 1) shared, (0, 0) unused.
_DataStrides = wp.types.matrix(shape=(_MAX_DATA, 2), dtype=wp.int32)


_forward_ids = itertools.count()  # a distinct source file name per generated forwarder


def _forward(fn, passed: list[str], types: dict) -> wp.Function:
    """``call(x0, x1, d0, d1, d2, d3)``: calls ``fn`` with the ``passed`` arguments only.

    The item kernel always has two state and four data arguments; a user function takes its
    slot states and one argument per data array. Python cannot write that varying arity once,
    so the forwarder's source is generated (as ``warp/_src/jet.py`` does) and registered with
    :mod:`linecache`, where Warp's codegen reads it back.
    """
    filename = f"<warp-least-squares-call-{next(_forward_ids)}>"
    source = f"def call(x0: D0, x1: D1, d0: Dd0, d1: Dd1, d2: Dd2, d3: Dd3):\n    return fn({', '.join(passed)})\n"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = {"__name__": __name__, "fn": fn, **types}
    exec(compile(source, filename, "exec"), namespace)
    return wp.func(namespace["call"], module="unique")


@dataclass(frozen=True, eq=False)
class _ItemSpec:
    """What one factor batch's item kernel computes (identity-hashed: one kernel per batch)."""

    source: str  # "prior", "between" or "custom"
    kinds: tuple  # the _Kind of each slot
    m: int  # residuals per item
    data_dtypes: tuple = ()  # the dtype of each per-factor data array (built-ins: the measurements)
    residual: Any = None  # custom: the user's residual function
    jacobian: Any = None  # custom: the user's Jacobian function, or None (numeric)
    constraint: bool = False  # a constraint, turned into AL residuals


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
    apply_loss, apply_loss_residual = _loss_builtins(m, cols)
    al_item, al_residual = _al_builtins(m, cols)
    source = spec.source
    custom = source == "custom"
    vector = k0.manifold == Manifold.VECTOR
    scalar0 = k0.scalar
    lin = k0.prior_linearize if source == "prior" else k0.between_linearize
    res_only = k0.prior_residual if source == "prior" else k0.between_residual
    # Built-ins take the matrix storage; SE(3) as wp.transform converts first.
    as_matrix = k0.to_matrix
    if as_matrix is None and not custom and not vector:
        as_matrix = _identity(D0)
    num_data = len(spec.data_dtypes)
    Dd0, Dd1, Dd2, Dd3 = (*spec.data_dtypes, *([float] * (_MAX_DATA - num_data)))
    user_residual, user_jacobian = spec.residual, spec.jacobian
    analytic = user_jacobian is not None
    plus0, plus1 = _plus_function(k0), _plus_function(k1)
    constraint = spec.constraint

    if custom:
        types = {"D0": D0, "D1": D1, "Dd0": Dd0, "Dd1": Dd1, "Dd2": Dd2, "Dd3": Dd3}
        passed = ["x0", "x1"][: len(kinds)] + [f"d{k}" for k in range(num_data)]
        call = _forward(user_residual, passed, types)
        if analytic:
            call_jacobian = _forward(user_jacobian, passed, types)

    def evaluate(
        s0: wp.array2d(dtype=D0),
        i0: wp.array(dtype=wp.int32),
        s1: wp.array2d(dtype=D1),
        i1: wp.array(dtype=wp.int32),
        data0: wp.array2d(dtype=Dd0),
        data1: wp.array2d(dtype=Dd1),
        data2: wp.array2d(dtype=Dd2),
        data3: wp.array2d(dtype=Dd3),
        data_strides: _DataStrides,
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
        # Row stride 0: one row every environment shares; both 0: an unused (placeholder) array.
        d0 = data0[env * data_strides[0, 0], f * data_strides[0, 1]]
        d1 = data1[env * data_strides[1, 0], f * data_strides[1, 1]]
        d2 = data2[env * data_strides[2, 0], f * data_strides[2, 1]]
        d3 = data3[env * data_strides[3, 0], f * data_strides[3, 1]]
        d = d0  # built-ins: the measurement
        r = V()
        J = Jt()
        if wp.static(custom):
            r = V(call(x0, x1, d0, d1, d2, d3))
            if with_jac != 0:
                if wp.static(analytic):
                    J = Jt(call_jacobian(x0, x1, d0, d1, d2, d3))
                else:
                    # Central differences on the manifold: x ⊞ (±h e_k) along each tangent axis.
                    for k in range(t0):
                        e0 = V0()
                        e0[k] = h
                        dr = V(call(plus0(x0, e0), x1, d0, d1, d2, d3)) - V(call(plus0(x0, -e0), x1, d0, d1, d2, d3))
                        for i in range(m):
                            J[i, k] = dr[i] / (2.0 * h)
                    if wp.static(two):
                        for k in range(t1):
                            e1 = V1()
                            e1[k] = h
                            dr = V(call(x0, plus1(x1, e1), d0, d1, d2, d3)) - V(
                                call(x0, plus1(x1, -e1), d0, d1, d2, d3)
                            )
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
                lin(as_matrix(x0), as_matrix(d), r, J)
            else:
                r = res_only(as_matrix(x0), as_matrix(d))
        else:
            if with_jac != 0:
                lin(as_matrix(x0), as_matrix(x1), as_matrix(d), r, J)
            else:
                r = res_only(as_matrix(x0), as_matrix(x1), as_matrix(d))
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
                rho = apply_loss(loss_kind, loss_a, loss_b, r, J)
            else:
                rho = apply_loss_residual(loss_kind, loss_a, loss_b, r)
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
                x = _project_to_box(x, lower[i], upper[i])
            else:
                for k in range(T):
                    x[k] = _project_to_box(x[k], lower[i][k], upper[i][k])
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
        if _held_at_bound(x, lo, hi, -g[env, row]) != 0:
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
    damping[env, i] = _diagonal_damping_term(H[env, i, i], lam[env], min_diagonal)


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
def _begin_kernel(
    cost_tolerance: float,
    frozen: wp.array(dtype=wp.int32),
    cost: wp.array(dtype=float),
    active: wp.array(dtype=wp.int32),
    rejected: wp.array(dtype=wp.int32),
    outcome: wp.array(dtype=wp.int32),
    reason: wp.array(dtype=wp.int32),
    iterations: wp.array(dtype=wp.int32),
):
    """Each environment's step-control state at the start of a solve (cuNLSDx ``step::Begin``)."""
    env = wp.tid()
    _step_begin(
        cost_tolerance,
        frozen[env],
        cost[env],
        active[env],
        rejected[env],
        outcome[env],
        reason[env],
        iterations[env],
    )


@wp.kernel
def _decide_kernel(
    gauss_newton: int,
    initial_lambda: float,
    lambda_min: float,
    lambda_max: float,
    lambda_upscale: float,
    lambda_downscale: float,
    lambda_downscale_threshold: float,
    min_diagonal: float,
    state_tolerance: float,
    cost_tolerance: float,
    relative_reduction_tolerance: float,
    step_accept_threshold: float,
    max_rejected: int,
    reduction: wp.array(dtype=float),
    new_cost: wp.array(dtype=float),
    step_squared: wp.array(dtype=float),
    dDd: wp.array(dtype=float),
    dHd: wp.array(dtype=float),
    gradient_squared: wp.array(dtype=float),
    new_gradient_squared: wp.array(dtype=float),
    lam: wp.array(dtype=float),
    cost: wp.array(dtype=float),
    active: wp.array(dtype=wp.int32),
    rejected: wp.array(dtype=wp.int32),
    outcome: wp.array(dtype=wp.int32),
    reason: wp.array(dtype=wp.int32),
    iterations: wp.array(dtype=wp.int32),
    accept: wp.array(dtype=wp.int32),
    num_active: wp.array(dtype=wp.int32),
):
    """Take or reject each environment's step, stop it, update λ (cuNLSDx ``step::Decide``)."""
    env = wp.tid()
    accept[env] = _step_decide(
        gauss_newton,
        initial_lambda,
        lambda_min,
        lambda_max,
        lambda_upscale,
        lambda_downscale,
        lambda_downscale_threshold,
        min_diagonal,
        state_tolerance,
        cost_tolerance,
        relative_reduction_tolerance,
        step_accept_threshold,
        max_rejected,
        new_cost[env],
        reduction[env],
        step_squared[env],
        dDd[env],
        dHd[env],
        gradient_squared[env],
        new_gradient_squared[env],
        lam[env],
        cost[env],
        active[env],
        rejected[env],
        outcome[env],
        reason[env],
        iterations[env],
    )
    if active[env] != 0:
        wp.atomic_add(num_active, 0, 1)


@wp.kernel
def _frozen_kernel(active: wp.array(dtype=wp.int32), frozen: wp.array(dtype=wp.int32)):
    """frozen[env] = 1 for the environments a solve leaves out (active[env] == 0)."""
    env = wp.tid()
    frozen[env] = wp.where(active[env] == 0, 1, 0)


@wp.kernel
def _finish_kernel(active: wp.array(dtype=wp.int32), reason: wp.array(dtype=wp.int32)):
    """An environment still active ran out of iterations (cuNLSDx ``step::Finish``)."""
    env = wp.tid()
    _step_finish(active[env], reason[env])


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


# ---- Augmented Lagrangian


@wp.kernel
def _row_kernel(
    rows: int,
    inequality: int,
    running: wp.array(dtype=wp.int32),
    values: wp.array(dtype=float),
    penalty: wp.array(dtype=float),
    multipliers: wp.array(dtype=float),
    violation: wp.array(dtype=float),
):
    """Each constraint row of the environments still running, after their inner solve: its
    violation into violation[env] (the max over the batch's rows), and its multiplier lambda + rho c with
    the penalty that solve used (cuNLSDx ``al::UpdateRow``)."""
    k = wp.tid()
    env = k // rows
    if running[env] == 0:
        return
    wp.atomic_max(violation, env, _al_update_row(values[k], inequality, penalty[env], 1, multipliers[k]))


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
    """One outer step per environment, after the rows (_row_kernel): penalty growth per constraint
    batch (cuNLSDx ``al::UpdateGroup``), and this optimizer's stopping policy: done once feasible,
    stalled once a batch stalls at max_penalty."""
    env = wp.tid()
    if running[env] == 0:
        return
    outer_iterations[env] = outer_iterations[env] + 1
    total_iterations[env] = total_iterations[env] + inner_iterations[env]
    at_cap = wp.where(inner_reason[env] == _MAX_ITERATIONS, 1, 0)  # the inner solve ran out of iterations
    stalled = int(0)
    worst = float(0.0)
    for c in range(violation.shape[0]):
        v = violation[c, env]
        worst = wp.max(worst, v)
        _al_update_group(
            v,
            tolerance,
            at_cap,
            violation_decrease,
            penalty_increase,
            max_penalty,
            stagnation,
            prev_violation[c, env],
            penalty[c, env],
            stalled,
        )
    worst_violation[env] = worst
    if worst <= tolerance:
        running[env] = 0
        status[env] = _FEASIBLE
    elif stalled != 0:
        running[env] = 0
        status[env] = _PENALTY_STALLED
    else:
        wp.atomic_add(num_running, 0, 1)


@wp.kernel
def _forget_multipliers_kernel(rows: int, status: wp.array(dtype=wp.int32), multipliers: wp.array(dtype=float)):
    """A warm start keeps an environment's multipliers only if its last solve ended feasible."""
    k = wp.tid()
    if status[k // rows] != _FEASIBLE:
        multipliers[k] = 0.0
