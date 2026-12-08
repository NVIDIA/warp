# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The unconstrained optimizers (GaussNewtonOptimizer, LevenbergMarquardtOptimizer) and the result of
every optimizer (OptimizationResult, Termination): Gauss-Newton or Levenberg-Marquardt over every
environment at once, as a pipeline of kernels."""

import enum
from dataclasses import dataclass

import numpy as np

import warp as wp
from warp._src.optim.least_squares._build import _mat, _prepare, _vec
from warp._src.optim.least_squares._kernels import (
    _accept_items_kernel,
    _accept_system_kernel,
    _begin_kernel,
    _cached,
    _continue_kernel,
    _curvature_kernel,
    _damping_kernel,
    _decide_kernel,
    _finish_kernel,
    _forget_multipliers_kernel,
    _frozen_kernel,
    _gradient_norm_kernel,
    _outer_kernel,
    _row_kernel,
    _solve_kernel,
)
from warp._src.optim.least_squares._problem import Problem

# ---------------------------------------------------------------------------------------------
# The optimizers
# ---------------------------------------------------------------------------------------------


class Termination(enum.IntEnum):
    """Why an environment's solve stopped: the values of :attr:`OptimizationResult.reason`.

    Codes 0 to 9 are cuNLSDx's ``step::Termination`` and ``step::Convergence`` (Gauss-Newton and
    Levenberg-Marquardt); 10 to 12 are the augmented Lagrangian's.
    """

    NOT_SOLVED = 0
    """Left out of the solve (``active``), or never started."""
    COST_TOLERANCE = 2
    """Converged: the cost fell below ``cost_tolerance``."""
    STATE_TOLERANCE = 3
    """Converged: the step fell below ``state_tolerance``."""
    RELATIVE_REDUCTION_TOLERANCE = 4
    """Converged (Levenberg-Marquardt): the predicted reduction fell below ``relative_reduction_tolerance`` of the cost."""
    NO_COST_DECREASE = 5
    """Converged (Gauss-Newton): a full step did not lower the cost."""
    MAX_ITERATIONS = 6
    """Still iterating at ``max_iterations``."""
    MAX_REJECTED_STEPS = 7
    """``max_consecutive_rejected_steps`` steps were rejected in a row."""
    NON_FINITE_STEP = 8
    """As ``MAX_REJECTED_STEPS``, with the last step or its cost not finite."""
    NON_FINITE_COST = 9
    """Not started: the initial cost was not finite."""
    FEASIBLE = 10
    """Converged (augmented Lagrangian): every constraint within ``constraint_tolerance``."""
    PENALTY_STALLED = 11
    """Augmented Lagrangian: a constraint's violation stopped falling at ``max_penalty``."""
    MAX_OUTER_ITERATIONS = 12
    """Augmented Lagrangian: still infeasible at ``max_outer_iterations``."""

    @staticmethod
    def is_converged(reason) -> np.ndarray:
        """Which environments converged (``COST_TOLERANCE`` .. ``NO_COST_DECREASE``, ``FEASIBLE``), from a
        NumPy array of reasons (or a ``wp.array``, copied to the host)."""
        reason = reason.numpy() if isinstance(reason, wp.array) else np.asarray(reason)
        unconstrained = (reason >= Termination.COST_TOLERANCE) & (reason <= Termination.NO_COST_DECREASE)
        return unconstrained | (reason == Termination.FEASIBLE)


@dataclass
class OptimizationResult:
    """Per-environment outcome of an optimizer's solve (CUDA arrays; NumPy copies via ``.numpy()``).

    The arrays are the optimizer's buffers for the problem: the next solve of the same problem
    overwrites them (``wp.clone`` to keep them).

    Attributes:
        initial_cost: Cost before the solve (with constraints: of the factors, without them).
        final_cost: Cost after it.
        iterations: Iterations each environment ran (augmented Lagrangian: the inner
            Levenberg-Marquardt iterations, summed over the outer ones).
        reason: Why it stopped, a :class:`Termination` code per environment.
        violation: Augmented Lagrangian only: the largest constraint violation (|c| for
            equalities, max(c, 0) for inequalities); ``None`` otherwise.
        outer_iterations: Augmented Lagrangian only: outer (multiplier) iterations each
            environment ran; ``None`` otherwise.
    """

    initial_cost: wp.array
    final_cost: wp.array
    iterations: wp.array
    reason: wp.array
    violation: wp.array | None = None
    outer_iterations: wp.array | None = None

    def converged(self) -> np.ndarray:
        """Which environments converged, as a NumPy bool array (copies ``reason`` to the host: not
        inside a graph capture)."""
        return Termination.is_converged(self.reason)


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
    """The optimizer's buffers for one problem, kept between solves (and between AL inner solves).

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
            for name in ("rejected", "outcome", "accept", "active", "frozen", "reason", "iterations")
        }
        self.initial_cost = wp.empty(E, dtype=float, device=dev)
        # The inner loop's test (capture_while): iterations run, environments still active, go.
        self.loop = {name: wp.zeros(1, dtype=wp.int32, device=dev) for name in ("count", "num_active", "go")}
        self.al = None  # the AugmentedLagrangianOptimizer's state (_ALState), kept between solves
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


def _max_dense_unknowns(device) -> int:
    """Largest number of unknowns per environment the dense tile solve fits on ``device``.

    The solve kernel holds three n x n float tiles (H + D, its Cholesky factor, workspace) and
    three n-vectors in one block's shared memory: 12 n (n + 1) bytes, within the device's
    per-block maximum (99 KB on most GPUs: n <= 91; 227 KB on H100: the cap of 128).
    """
    n = 1
    while n < 128 and 12 * (n + 1) * (n + 2) <= device.max_shared_memory_per_block:
        n += 1
    return n


class _Optimizer:
    """What the Gauss-Newton and Levenberg-Marquardt optimizers share: the iteration (Gauss-Newton
    is Levenberg-Marquardt without damping) and ``optimize``."""

    _gauss_newton = 0

    def __init__(
        self,
        max_iterations: int,
        cost_tolerance: float,
        state_tolerance: float,
        relative_reduction_tolerance: float,
        real_time: bool,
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
                _begin_kernel,
                _decide_kernel,
                _frozen_kernel,
                _finish_kernel,
                _continue_kernel,
                _row_kernel,
                _outer_kernel,
                _forget_multipliers_kernel,
                _accept_system_kernel,
                _gradient_norm_kernel,
            ):
                _prepare(kernel)
            ws = problem._workspace = _Workspace(problem)
        return ws

    @staticmethod
    def _check(problem: Problem, owner: str) -> None:
        n = problem.num_unknowns
        if n == 0 or not problem.factor_batches:
            raise ValueError(f"{owner}: the problem has no free states or no factors.")
        limit = _max_dense_unknowns(problem.device)
        if n > limit:
            raise ValueError(
                f"{owner}: {n} unknowns per environment exceed the dense tile solve's limit of {limit} on "
                f"{problem.device.name} (got {n}, expected <= {limit}). Fix: make some states constant, split the "
                "problem, or use a GPU with more shared memory per block."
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
            _decide_kernel,
            dim=E,
            inputs=[
                gn,
                *self.damping,
                *self.tolerances,
                self.max_rejected,
                s["reduction"],
                s["new_cost"],
                s["step2"],
                s["dDd"],
                s["dHd"],
                cur.g2,
                ws.trial.g2,
                s["lam"],
                s["cost"],
                act,
                i["rejected"],
                i["outcome"],
                i["reason"],
                i["iterations"],
                i["accept"],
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

    def optimize(self, problem: Problem, active: wp.array | None = None) -> OptimizationResult:
        """Solves every environment of ``problem`` (or those with ``active[env] != 0``); updates its
        state arrays in place."""
        if problem.constraints and not getattr(problem, "_in_constrained_solve", False):
            raise ValueError(
                f"{type(self).__name__}.optimize: the problem has constraints. Fix: use AugmentedLagrangianOptimizer."
            )
        self._check(problem, f"{type(self).__name__}.optimize")
        ws = self._workspace(problem)
        s, i = ws.scalars, ws.ints
        gn = self._gauss_newton
        s["lam"].fill_(0.0 if gn else self.damping[0])
        i["accept"].zero_()
        # The environments to solve: every one, or those with active[env] != 0 (the others are
        # frozen: they keep their states).
        if active is None:
            i["active"].fill_(1)
        else:
            wp.copy(i["active"], active)
        self._linearize(problem, ws, False, s["cost"])
        wp.copy(ws.initial_cost, s["cost"])
        if active is None:
            i["frozen"].zero_()
        else:
            wp.launch(_frozen_kernel, dim=problem.num_envs, inputs=[active, i["frozen"]], device=problem.device)
        wp.launch(
            _begin_kernel,
            dim=problem.num_envs,
            inputs=[
                self.tolerances[1],
                i["frozen"],
                s["cost"],
                i["active"],
                i["rejected"],
                i["outcome"],
                i["reason"],
                i["iterations"],
            ],
            device=problem.device,
        )
        if self.real_time:
            for _ in range(self.max_iterations):
                self._iteration(problem, ws, gn)
        elif self.max_iterations > 0:
            ws.loop["count"].zero_()
            ws.loop["go"].fill_(1)
            wp.capture_while(ws.loop["go"], self._iteration, problem=problem, ws=ws, gn=gn, test=True)
        wp.launch(_finish_kernel, dim=problem.num_envs, inputs=[i["active"], i["reason"]], device=problem.device)
        return OptimizationResult(ws.initial_cost, s["cost"], i["iterations"], i["reason"])


class GaussNewtonOptimizer(_Optimizer):
    """Gauss-Newton over every environment of a :class:`Problem` at once: full steps, no damping.

    Fast on well-posed problems near their solution (a linear least-squares problem with an
    analytic Jacobian converges in one step); an environment stops when a full step does not
    lower its cost. :class:`LevenbergMarquardtOptimizer` is the robust default. See it for the
    step test and graph capture, which both optimizers share.

    Args:
        max_iterations: Iterations per solve.
        cost_tolerance, state_tolerance: Convergence tests, per environment (cuNLSDx
            ``step::StepTolerances``).
        real_time: Run exactly ``max_iterations`` iterations; otherwise stop once every
            environment has converged (a ``wp.capture_while`` loop on a device flag).
    """

    _gauss_newton = 1

    def __init__(
        self,
        max_iterations: int = 50,
        cost_tolerance: float = 1e-10,
        state_tolerance: float = 1e-10,
        real_time: bool = False,
    ):
        super().__init__(max_iterations, cost_tolerance, state_tolerance, 1e-8, real_time)


class LevenbergMarquardtOptimizer(_Optimizer):
    """Levenberg-Marquardt over every environment of a :class:`Problem` at once.

    Each iteration solves the damped normal equations at the states, linearizes at the trial
    states x ⊞ δ, and takes or rejects the step per environment (cuNLSDx ``step``), raising the
    damping after a rejected step and lowering it after a good one. The test is built to converge
    below the float32 resolution of the cost: the actual reduction is summed factor by factor
    (exact where residuals do not change), and a step whose predicted reduction is below that
    resolution (about 2e-6 of the cost; near a constrained optimum, where objective and
    constraints balance) is taken iff it lowers the gradient norm |g|, which float32 resolves far
    more finely. A taken step's linearization is the next iteration's.

    Solves read nothing back during a graph capture, so after one solve of a problem (which
    allocates its buffers and loads its kernels), ``optimize`` can be captured in a CUDA graph
    (``wp.ScopedCapture``) and replayed, converging or ``real_time``. Outside a capture the
    converging loop reads its flag back after each iteration.

    Args:
        max_iterations: Iterations per solve.
        cost_tolerance, state_tolerance, relative_reduction_tolerance: Convergence tests, per
            environment (cuNLSDx ``step::StepTolerances``).
        real_time: Run exactly ``max_iterations`` iterations; otherwise stop once every
            environment has converged (a ``wp.capture_while`` loop on a device flag).
        initial_lambda, lambda_min, lambda_max, lambda_upscale, lambda_downscale,
        lambda_downscale_threshold, min_diagonal, step_accept_threshold,
        max_consecutive_rejected_steps: The damping (cuNLSDx ``step::DampingRule``).
    """

    def __init__(
        self,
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
        super().__init__(
            max_iterations,
            cost_tolerance,
            state_tolerance,
            relative_reduction_tolerance,
            real_time,
            initial_lambda,
            lambda_min,
            lambda_max,
            lambda_upscale,
            lambda_downscale,
            lambda_downscale_threshold,
            min_diagonal,
            step_accept_threshold,
            max_consecutive_rejected_steps,
        )
