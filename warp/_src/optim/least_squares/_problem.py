# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""States, factors and the problem (StateBatch, Problem)."""

from collections.abc import Sequence
from typing import Any

import numpy as np

import warp as wp
import warp._src.types
from warp._src.optim.least_squares._build import _vec
from warp._src.optim.least_squares._kernels import (
    _MAX_DATA,
    _accept_kernel,
    _assemble_kernel,
    _cached,
    _DataStrides,
    _hold_kernel,
    _item_kernel,
    _ItemSpec,
    _plus_kernel,
)
from warp._src.optim.least_squares._types import CustomManifold, Manifold, RobustLoss, _Kind, _kind

# ---------------------------------------------------------------------------------------------
# States, factors and the problem
# ---------------------------------------------------------------------------------------------


class StateBatch:
    """A batch of states of one kind, ``(environments, states)``; see :meth:`Problem.add_states`.

    Index it to say which state a factor reads (a *slot*): ``batch[0]``, every factor reads state 0
    of its environment; ``batch[indices]``, factor ``f`` reads state ``indices[f]``.
    """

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

    def __getitem__(self, index) -> tuple:
        """The slot ``(batch, index)`` a factor reads: one state index for every factor, or an array of
        one index per factor."""
        return (self, index)

    __iter__ = None  # indexing makes slots, not an iterable of states


class _FactorBatch:
    """A batch of factors of one kind: built-in priors / betweens, custom residuals, constraints."""

    def __init__(self, spec: _ItemSpec, slots, data: list, loss, step, device):
        self.spec = spec
        self.slots = slots  # [(StateBatch, indices)]
        self.m = spec.m
        self.dims = tuple(b.tangent for b, _ in slots)
        self.num_factors = len(slots[0][1])
        self.loss = loss or RobustLoss()
        self.step = step
        # Per-factor data arrays: (environments, factors), or one row (1, factors) every environment shares.
        self.data = data
        strides = [(int(a.shape[0] != 1), 1) for a in data] + [(0, 0)] * (_MAX_DATA - len(data))
        self.data_strides = _DataStrides(*[v for row in strides for v in row])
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
        unused = self._placeholder("data", (1, 1), float, device)
        data = [*self.data, *([unused] * (_MAX_DATA - len(self.data)))]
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
                *data,
                self.data_strides,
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

    Example: align 10,000 point sets, each to its own observations, in one solve. The residual
    is a Warp function of the pose and of one entry of each data array.

    .. code-block:: python

        import warp.optim.least_squares as ls


        @wp.func
        def point_alignment(pose: wp.mat44, model_point: wp.vec3, observed_point: wp.vec3) -> wp.vec3:
            return wp.transform_point(pose, model_point) - observed_point


        problem = ls.Problem(num_envs=10_000)
        poses = problem.add_states(initial_poses, ls.Manifold.SE3)  # (10000, 1) wp.mat44
        # One factor per point (model_points, observed_points: (10000, 32) wp.vec3), all reading pose 0.
        problem.add_custom(point_alignment, poses[0], data=(model_points, observed_points))
        result = ls.Solver().solve(problem)

    Built-in factors cover the common cases without a residual function, e.g. a pose graph:

    .. code-block:: python

        poses = problem.add_states(poses_array, ls.Manifold.SE3, constant=[0])  # (envs, 8) wp.mat44
        problem.add_between(poses, odometry, pairs)  # odometry: (envs, 8) wp.mat44, pairs: (8, 2)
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
        manifold: Manifold | CustomManifold = Manifold.VECTOR,
        constant: Sequence[int] | None = None,
        lower: Any = None,
        upper: Any = None,
    ) -> StateBatch:
        """Adds a batch of states, ``(environments, states)``, the unknowns. Solves update it in place.

        Args:
            states: CUDA array of the initial states, in the dtype of ``manifold``: 2D
                ``(environments, states)``, or 1D ``(environments,)`` for one state per environment.
            manifold: The kind of the states: a built-in :class:`Manifold` or a :class:`CustomManifold`.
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
        if isinstance(states, wp.array) and states.ndim == 1 and states.is_contiguous:
            states = states.reshape((states.shape[0], 1))  # one state per environment, same memory
        self._use(states, owner, "states")
        kind = _kind(manifold, states.dtype)
        mask = np.zeros(states.shape[1], dtype=bool)
        if constant is not None:
            mask[np.asarray(constant, dtype=np.int64)] = True
        bounds = None
        if lower is not None or upper is not None:
            if kind.manifold != Manifold.VECTOR:
                raise ValueError(
                    f"{owner}: box bounds apply to VECTOR states (got {kind.name}). "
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
        """``[(batch, indices)]`` from the user's slots, each index array of length ``k`` (the factor count).

        ``states`` is one slot or a list of them; a slot is a pair ``(batch, index)``: one index
        every factor reads, or one index per factor (``None``, built-ins only: factor ``f`` reads
        state ``f``).
        """
        if isinstance(states, tuple) and states and isinstance(states[0], StateBatch):
            states = [states]
        if isinstance(states, StateBatch) or any(isinstance(slot, StateBatch) for slot in states):
            raise TypeError(
                f"{owner}: a slot says which state a factor reads (got a bare state batch). "
                "Fix: pass batch[0] for every factor to read state 0, or batch[indices] for one state per factor."
            )
        parsed = []
        for slot in states:
            batch, given = slot
            if not isinstance(batch, StateBatch):
                raise TypeError(
                    f"{owner}: a slot is a (batch, index) pair (got {type(batch).__name__} as its batch). "
                    "Fix: pass the batch Problem.add_states returned."
                )
            idx = None if given is None else np.asarray(given, dtype=np.int64)
            parsed.append((batch, idx))
            if k is None and idx is not None and idx.ndim == 1:
                k = idx.shape[0]
        if k is None:  # no data and no index array: one factor (built-ins: one per state)
            k = next((b.num_states for b, idx in parsed if idx is None), 1)
        slots = []
        for batch, given in parsed:
            if given is None:
                idx = np.arange(k)
            elif given.ndim == 0:
                idx = np.full(k, int(given))
            else:
                idx = given
            if idx.shape != (k,) or (k and (idx.min() < 0 or idx.max() >= batch.num_states)):
                raise ValueError(
                    f"{owner}: every slot needs one index or {k} indices (one per factor) in "
                    f"[0, {batch.num_states}) (got shape {idx.shape})."
                )
            slots.append((batch, idx))
        return slots

    def _add_builtin(self, source, slots, measurements, loss, owner) -> None:
        self._use(measurements, owner, "measurements")
        kind = slots[0][0].kind
        if kind.manifold is None:
            raise TypeError(
                f"{owner}: built-in factors need a built-in manifold (got the custom manifold {kind.name}). "
                "Fix: write the residual as a Warp function and add it with add_custom."
            )
        if any(b.kind != kind for b, _ in slots):
            raise ValueError(f"{owner}: the states of one factor batch must be of one kind.")
        if not wp.types.types_equal(measurements.dtype, kind.dtype):
            raise TypeError(f"{owner}: measurements must have the states' dtype {wp.types.type_repr(kind.dtype)}.")
        slots = self._slots(slots, measurements.shape[1], owner)
        spec = _ItemSpec(source, tuple(b.kind for b, _ in slots), kind.tangent, (kind.dtype,))
        self.factor_batches.append(_FactorBatch(spec, slots, [measurements], loss, 0.0, self.device))

    def add_prior(
        self,
        states: StateBatch,
        measurements: wp.array,
        indices: Sequence[int] | int | None = None,
        loss: RobustLoss | None = None,
    ) -> None:
        """Adds priors ``r = Log(Z⁻¹ X)`` (``x - z`` for vectors): factor ``f`` of each environment pulls
        state ``indices[f]`` toward ``measurements[env, f]`` (by default ``indices[f] = f``; a single index:
        every factor pulls that state)."""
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

    def _data_arrays(self, data, owner: str) -> list[wp.array]:
        """The per-factor data arrays as 2D ``(environments or 1, factors)`` arrays of one factor count."""
        if data is None:
            return []
        arrays = list(data) if isinstance(data, (tuple, list)) else [data]
        if len(arrays) > _MAX_DATA:
            raise ValueError(
                f"{owner}: at most {_MAX_DATA} data arrays (got {len(arrays)}). "
                "Fix: group related fields into a @wp.struct array."
            )
        out = []
        for k, given in enumerate(arrays):
            name = "data" if len(arrays) == 1 else f"data[{k}]"
            if not isinstance(given, wp.array):
                raise TypeError(
                    f"{owner}: {name} must be a wp.array (got {type(given).__name__}). "
                    "Fix: wrap it with wp.array(..., dtype=..., device=...)."
                )
            array = given
            if given.ndim == 1:  # one entry per factor, shared by every environment
                array = given.reshape((1, given.shape[0]))
                self._use(array, owner, name, rows=1)
            else:
                self._use(array, owner, name)
            if out and array.shape[1] != out[0].shape[1]:
                raise ValueError(
                    f"{owner}: every data array needs one entry per factor (got {out[0].shape[1]} and "
                    f"{array.shape[1]} factors)."
                )
            out.append(array)
        return out

    @staticmethod
    def _residual_dim(function, owner: str) -> int:
        """The length of the vector ``function`` is annotated to return (1 for a ``float``)."""
        returned = getattr(getattr(function, "func", None), "__annotations__", {}).get("return")
        if returned in warp._src.types.scalar_types or returned is float:
            return 1
        if warp._src.types.type_is_vector(returned):
            return returned._length_
        raise TypeError(
            f"{owner}: {function.key} needs a return type, which sets the residual dimension "
            f"(got {'none' if returned is None else warp._src.types.type_repr(returned)}). "
            "Fix: annotate it, e.g. def f(...) -> wp.vec3 (or -> float for one residual)."
        )

    def _add_custom(self, owner, residual, states, data, jacobian, loss, step, constraint):
        for name, function in (("residual", residual), ("jacobian", jacobian)):
            if function is not None and not isinstance(function, wp.Function):
                raise TypeError(f"{owner}: {name} must be a @wp.func (got {type(function).__name__}).")
        data = self._data_arrays(data, owner)
        slots = self._slots(states, data[0].shape[1] if data else None, owner)
        if not 1 <= len(slots) <= 2:
            raise ValueError(f"{owner}: factors read one or two states (got {len(slots)} slots).")
        m = self._residual_dim(residual, owner)
        cols = sum(b.tangent for b, _ in slots)
        if m > 64 or cols > 64:
            raise ValueError(
                f"{owner}: a factor of residual dimension {m} on {cols} tangent columns exceeds the limit of 64 "
                "for each. Fix: split the residual into several factors."
            )
        spec = _ItemSpec(
            "custom",
            tuple(b.kind for b, _ in slots),
            m,
            tuple(a.dtype for a in data),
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
        states: Any,
        data: wp.array | Sequence[wp.array] | None = None,
        *,
        loss: RobustLoss | None = None,
        jacobian: wp.Function | None = None,
        numeric_step: float = 1e-3,
    ) -> None:
        """Adds a batch of factors whose residual is a Warp function.

        Each environment gets the same factors, ``f = 0 .. F-1``. Factor ``f`` reads one state per
        slot and one entry of each data array, and ``residual`` maps them to the factor's residual
        vector:

        .. code-block:: python

            @wp.func
            def point_alignment(pose: wp.mat44, model_point: wp.vec3, observed_point: wp.vec3) -> wp.vec3:
                return wp.transform_point(pose, model_point) - observed_point


            problem.add_custom(point_alignment, poses[0], data=(model_points, observed_points))

        The arguments are the slot states (in their dtypes), then ``data[0][env, f]``,
        ``data[1][env, f]``, ...: ``residual(x0[, x1], d0, d1, ...)``. Its return type sets the
        residual dimension: a vector (``-> wp.vec3``: 3) or ``-> float`` (1).

        The Jacobian, with respect to each state's tangent under right perturbation (``x ⊞ δ``), is
        ``jacobian(...)`` if given (same arguments; returns a ``(residual dimension) x (sum of the
        slots' tangent sizes)`` matrix), otherwise central differences with step ``numeric_step`` on the
        manifold, in the same kernel.

        Args:
            residual: A ``@wp.func`` with a return type: a vector, or ``float``.
            states: The states each factor reads: one slot or a list of two. A slot is ``batch[index]``,
                every factor reading state ``index`` of its environment, or ``batch[indices]``,
                factor ``f`` reading state ``indices[f]`` (the same as the pairs ``(batch, index)``).
            data: Per-factor inputs (measurements, geometry, ...): one CUDA array or a tuple of up
                to four, each passed to ``residual`` as its own argument. Each is ``(environments,
                factors)``, or ``(factors,)`` shared by every environment; any dtype, including a
                ``@wp.struct``. The number of factors is their second dimension (or, without data,
                the length of an index array).
            loss: Optional robust loss.
            jacobian: Optional ``@wp.func`` returning the analytic Jacobian.
            numeric_step: Step of the numeric Jacobian.
        """
        self._add_custom("Problem.add_custom", residual, states, data, jacobian, loss, numeric_step, False)

    def add_constraint(
        self,
        constraint: wp.Function,
        states: Any,
        data: wp.array | Sequence[wp.array] | None = None,
        *,
        kind: str = "equality",
        jacobian: wp.Function | None = None,
        numeric_step: float = 1e-3,
    ) -> None:
        """Adds constraints ``c(x) = 0`` (``kind="equality"``) or ``c(x) <= 0`` (``"inequality"``),
        row by row, solved by :class:`ConstrainedSolver` (augmented Lagrangian).

        ``constraint`` is a Warp function like a custom residual (:meth:`add_custom`): it takes the
        slot states and one entry of each data array and returns the constraint values (its return
        type, a vector or ``float``, sets their number); ``jacobian`` is optional likewise (numeric otherwise).
        """
        if kind not in ("equality", "inequality"):
            raise ValueError(f"Problem.add_constraint: kind must be 'equality' or 'inequality' (got {kind!r}).")
        factor = self._add_custom(
            "Problem.add_constraint", constraint, states, data, jacobian, None, numeric_step, True
        )
        factor.inequality = int(kind == "inequality")
