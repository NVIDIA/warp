# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The augmented-Lagrangian optimizer (AugmentedLagrangianOptimizer): constraints, around
Levenberg-Marquardt."""

import warp as wp
from warp._src.optim.least_squares._build import _MAX_OUTER_ITERATIONS, _vec
from warp._src.optim.least_squares._kernels import (
    _continue_kernel,
    _forget_multipliers_kernel,
    _outer_kernel,
    _row_kernel,
)
from warp._src.optim.least_squares._optimizer import LevenbergMarquardtOptimizer, OptimizationResult, _Workspace
from warp._src.optim.least_squares._problem import Problem


class _ALState:
    """An AugmentedLagrangianOptimizer's per-problem state, allocated once and kept between solves:
    penalties and violations per constraint batch and environment, the multipliers, the outcome."""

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
        self.initial_cost = wp.empty(E, dtype=float, device=dev)
        self.cost = wp.empty(E, dtype=float, device=dev)
        self.everyone = wp.ones(E, dtype=wp.int32, device=dev)
        # The outer loop's test (capture_while): outer iterations run, environments running, go.
        self.loop = {name: wp.zeros(1, dtype=wp.int32, device=dev) for name in ("count", "num_running", "go")}
        for c, f in enumerate(constraints):
            f.multipliers = wp.zeros((E, f.num_factors), dtype=_vec(f.m), device=dev)
            f.penalty = self.penalty[c]


class AugmentedLagrangianOptimizer:
    """Augmented Lagrangian over every environment of a :class:`Problem` with constraints, with
    Levenberg-Marquardt inner solves.

    Each outer iteration solves the problem with the constraints as penalized residuals
    ``sqrt(rho) (c + lambda / rho)`` (inactive inequality rows dropped), then updates the multipliers
    with the penalty that solve used (``lambda <- lambda + rho c``: the multiplier estimate of its
    optimum), and only then grows the penalty where the violation did not fall enough (cuNLSDx
    ``al``). An environment stops once feasible (``constraint_tolerance``, reason
    :attr:`Termination.FEASIBLE`), or when a constraint stalls at ``max_penalty``
    (:attr:`Termination.PENALTY_STALLED`).

    Args:
        max_outer_iterations: Outer (multiplier) iterations.
        max_inner_iterations: Levenberg-Marquardt iterations per outer iteration.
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
        real_time: Run exactly ``max_outer_iterations`` outer iterations of exactly
            ``max_inner_iterations`` inner ones; otherwise stop once every environment is
            feasible or stalled (``wp.capture_while`` loops on device flags).

    Like :class:`LevenbergMarquardtOptimizer`, after one solve of a problem the solve can be
    captured in a CUDA graph and replayed (the loops become conditional graph nodes).
    """

    def __init__(
        self,
        max_outer_iterations: int = 20,
        max_inner_iterations: int = 30,
        constraint_tolerance: float = 1e-4,
        initial_penalty: float = 10.0,
        penalty_increase: float = 4.0,
        max_penalty: float = 1e8,
        violation_decrease: float = 0.25,
        stagnation: float = 0.9,
        warm_start: bool = False,
        real_time: bool = False,
    ):
        self.inner = LevenbergMarquardtOptimizer(max_iterations=max_inner_iterations, real_time=real_time)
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
        inner = self.inner.optimize(problem, active=al.running)
        # Raw constraint values at x; per row the violation and the multiplier, with the penalty the
        # inner solve used (lambda + rho c(x) is the multiplier estimate of that subproblem's optimum);
        # the outer kernel grows the penalty only after, from these violations.
        al.violation.zero_()
        for c, f in enumerate(al.constraints):
            r, J, _, _ = ws.items[index[id(f)]]
            f.evaluate(E, False, False, ws.scalars["scratch"], al.running, r, J, mode=1)
            wp.launch(
                _row_kernel,
                dim=E * f.num_factors * f.m,
                inputs=[
                    f.num_factors * f.m,
                    f.inequality,
                    al.running,
                    r.view(float).reshape(-1),
                    al.penalty[c],
                    f.multipliers.view(float).reshape(-1),
                    al.violation[c],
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

    def optimize(self, problem: Problem) -> OptimizationResult:
        """Solves every environment of ``problem``; updates its state arrays in place."""
        owner = "AugmentedLagrangianOptimizer.optimize"
        constraints = problem.constraints
        if not constraints:
            raise ValueError(f"{owner}: the problem has no constraints. Fix: use LevenbergMarquardtOptimizer.")
        LevenbergMarquardtOptimizer._check(problem, owner)
        ws = LevenbergMarquardtOptimizer._workspace(problem)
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
        al.status.fill_(_MAX_OUTER_ITERATIONS)  # until feasible or stalled
        for a in (al.outer, al.iterations):
            a.zero_()
        # The objective at the start: the cost of the factors that are not constraints.
        objective = [f for f in problem.factor_batches if not f.spec.constraint]
        LevenbergMarquardtOptimizer._evaluate(
            problem, ws, False, False, al.initial_cost, al.everyone, factors=objective
        )
        problem._in_constrained_solve = True
        try:
            if self.real_time:
                for _ in range(self.max_outer_iterations):
                    self._outer_iteration(problem, ws, al)
            elif self.max_outer_iterations > 0:
                al.loop["count"].zero_()
                al.loop["go"].fill_(1)
                wp.capture_while(al.loop["go"], self._outer_iteration, problem=problem, ws=ws, al=al, test=True)
            # The objective at the solution.
            LevenbergMarquardtOptimizer._evaluate(problem, ws, False, False, al.cost, al.everyone, factors=objective)
        finally:
            problem._in_constrained_solve = False
        return OptimizationResult(
            al.initial_cost, al.cost, al.iterations, al.status, violation=al.worst, outer_iterations=al.outer
        )
