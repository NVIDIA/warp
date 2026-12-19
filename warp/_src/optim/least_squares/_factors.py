# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Factors: what :meth:`Problem.add_factor` and :meth:`Problem.add_constraint` take.

A factor object describes a batch of factors, ``f = 0 .. F-1``, the same in every environment:
which states each factor reads (its slots, ``batch[index]`` or ``batch[indices]``) and its
per-factor data. The problem checks it against its environments when it is added.
"""

from collections.abc import Sequence
from typing import Any

import warp as wp
import warp._src.types


class Factor:
    """Base of the factor batches :meth:`Problem.add_factor` takes: :class:`PriorFactor`,
    :class:`BetweenFactor` and :class:`CustomFactor`."""


class PriorFactor(Factor):
    """Priors ``r = Log(Z⁻¹ X)`` (``x - z`` for vector states): factor ``f`` pulls its state toward
    ``measurements[env, f]``.

    .. code-block:: python

        problem.add_factor(ls.PriorFactor(poses[:], measured_poses))  # factor f: pose f
        problem.add_factor(ls.PriorFactor(poses[0], anchor))  # one factor on pose 0

    Args:
        state: The slot each factor reads: ``batch[indices]`` (factor ``f`` reads state
            ``indices[f]``; ``batch[:]``, state ``f``) or ``batch[index]`` (every factor reads one state).
        measurements: CUDA array ``(environments, factors)`` in the states' dtype. Built-in manifolds only.
    """

    def __init__(self, state: tuple, measurements: wp.array):
        self.slots = [state]
        self.measurements = measurements


class BetweenFactor(Factor):
    """Between factors ``r = Log(Δ L⁻¹ R)`` (``l - r - δ`` for vector states): factor ``f`` relates its
    left state L and right state R through the measurement ``Δ = measurements[env, f]``, e.g. odometry
    or a loop closure from pose ``i`` to pose ``j``.

    .. code-block:: python

        # pairs: (factors, 2) pose indices; factor f relates poses pairs[f, 0] and pairs[f, 1].
        problem.add_factor(ls.BetweenFactor(poses[pairs[:, 0]], poses[pairs[:, 1]], odometry))

    Args:
        left, right: The slots of L and R, of one state kind (they may be different batches).
        measurements: CUDA array ``(environments, factors)`` in the states' dtype. Built-in manifolds only.
    """

    def __init__(self, left: tuple, right: tuple, measurements: wp.array):
        self.slots = [left, right]
        self.measurements = measurements


class CustomFactor(Factor):
    """Factors whose residual is a Warp function, for any model the built-in factors do not cover.

    Factor ``f`` reads one state per slot and one entry of each data array, and ``residual`` maps
    them to the factor's residual vector:

    .. code-block:: python

        @wp.func
        def point_alignment(pose: wp.mat44, model_point: wp.vec3, observed_point: wp.vec3) -> wp.vec3:
            return wp.transform_point(pose, model_point) - observed_point


        problem.add_factor(ls.CustomFactor(point_alignment, poses[0], data=(model_points, observed_points)))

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
            every factor reading state ``index`` of its environment, or ``batch[indices]``, factor
            ``f`` reading state ``indices[f]``.
        data: Per-factor inputs (measurements, geometry, ...): one CUDA array or a tuple of up to
            four, each passed to ``residual`` as its own argument. Each is ``(environments,
            factors)``, or ``(factors,)`` shared by every environment; any dtype, including a
            ``@wp.struct``. The number of factors is their second dimension (or, without data, the
            length of an index array).
        jacobian: Optional ``@wp.func`` returning the analytic Jacobian.
        numeric_step: Step of the numeric Jacobian.
    """

    def __init__(
        self,
        residual: wp.Function,
        states: Any,
        data: wp.array | Sequence[wp.array] | None = None,
        *,
        jacobian: wp.Function | None = None,
        numeric_step: float = 1e-3,
    ):
        owner = "CustomFactor"
        for name, function in (("residual", residual), ("jacobian", jacobian)):
            if function is not None and not isinstance(function, wp.Function):
                raise TypeError(f"{owner}: {name} must be a @wp.func (got {type(function).__name__}).")
        self.residual = residual
        self.jacobian = jacobian
        self.residual_dim = _residual_dim(residual, owner)
        self.slots = states
        self.data = data
        self.numeric_step = numeric_step


def _residual_dim(function: wp.Function, owner: str) -> int:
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
