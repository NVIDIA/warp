# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""States, factors and the problem (StateBatch, Problem)."""

from collections.abc import Sequence
from typing import Any

import numpy as np

import warp as wp
from warp._src.optim.least_squares._build import _vec
from warp._src.optim.least_squares._kernels import (
    _accept_kernel,
    _assemble_kernel,
    _cached,
    _hold_kernel,
    _item_kernel,
    _ItemSpec,
    _plus_kernel,
)
from warp._src.optim.least_squares._types import Manifold, RobustLoss, _Kind, _kind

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
