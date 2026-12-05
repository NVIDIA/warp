# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""State manifolds (Manifold and the kinds behind it) and robust losses (RobustLoss)."""

import dataclasses
import enum
from dataclasses import dataclass
from typing import Any

import warp as wp
from warp._src.optim.least_squares._build import _builtin, _mat, _vec

# ---------------------------------------------------------------------------------------------
# Manifolds and losses
# ---------------------------------------------------------------------------------------------


class Manifold(enum.IntEnum):
    """The kind of a state batch: its storage (``dtype``) and its tangent size."""

    VECTOR = 0  #: float32 or a float32 vector type; tangent its length.
    SO2 = 1  #: wp.mat22 rotation; tangent 1.
    SO3 = 2  #: wp.mat33 rotation; tangent 3.
    SE2 = 3  #: wp.mat33 [R t; 0 1]; tangent 3 ([v, theta]).
    SE3 = 4  #: wp.mat44 [R t; 0 1] or wp.transform (p, q); tangent 6 ([phi, rho]).
    SIM2 = 5  #: wp.mat33 [R t; 0 1/s]; tangent 4.
    SIM3 = 6  #: wp.mat44 [R t; 0 1/s]; tangent 7.
    SL4 = 7  #: wp.mat44 of determinant 1; tangent 15.


class CustomManifold:
    """A state manifold defined by the end user: its storage type, tangent size and update.

    The update ``plus(x, delta)`` is the manifold's retraction ``x ⊞ δ``: it moves state ``x``
    by the tangent vector ``delta`` and returns a state on the manifold. The solver applies it to
    every step, and numeric Jacobians differentiate through it, so Jacobians of factors on these
    states are taken with respect to ``delta`` at 0 (analytic ones must follow the same
    convention). The storage type and the tangent size are read from ``plus``'s annotations:

    .. code-block:: python

        @wp.func
        def sphere_plus(
            x: wp.vec3, delta: wp.vec2
        ) -> wp.vec3: ...  # move x along the sphere by delta (coordinates in a tangent basis at x)


        SPHERE = ls.CustomManifold(sphere_plus)  # states: wp.vec3; tangent size 2
        normals = problem.add_states(initial_normals, SPHERE)

    Custom manifolds serve custom factors and constraints (:meth:`Problem.add_custom`,
    :meth:`Problem.add_constraint`); built-in priors and betweens and box bounds need the
    built-in manifolds.

    Args:
        plus: A ``@wp.func`` ``plus(x: T, delta: wp.types.vector(k, float)) -> T``.
    """

    def __init__(self, plus):
        owner = "CustomManifold"
        if not isinstance(plus, wp.Function):
            raise TypeError(f"{owner}: plus must be a @wp.func (got {type(plus).__name__}).")
        annotations = dict(getattr(plus.func, "__annotations__", {}))
        returned = annotations.pop("return", None)
        params = list(annotations.values())
        if len(params) != 2 or returned is None:
            raise TypeError(
                f"{owner}: plus must be typed as plus(x: T, delta: wp.vecK) -> T (got {plus.key} with "
                f"{len(params)} typed arguments{'' if returned is not None else ' and no return type'})."
            )
        dtype, delta = params
        if not (wp.types.type_is_vector(delta) and delta._wp_scalar_type_ == wp.float32):
            raise TypeError(
                f"{owner}: the second argument of {plus.key} is the tangent step, a float32 vector "
                f"(got {wp.types.type_repr(delta)}). Fix: annotate it as wp.types.vector(k, float)."
            )
        if not wp.types.types_equal(returned, dtype):
            raise TypeError(
                f"{owner}: {plus.key} must return the state type {wp.types.type_repr(dtype)} "
                f"(got {wp.types.type_repr(returned)})."
            )
        if delta._length_ > 64:
            raise ValueError(f"{owner}: tangent size {delta._length_} exceeds 64.")
        self.plus = plus
        self.dtype = dtype
        self.tangent = delta._length_
        self.name = plus.key
        self._kind = _Kind(None, dtype, self.tangent, plus=plus, name=plus.key)

    def __repr__(self) -> str:
        return f"CustomManifold({self.name}: {wp.types.type_repr(self.dtype)}, tangent {self.tangent})"


@dataclass(frozen=True)
class _Kind:
    """A manifold with its dtype: tangent size and the cuNLSDx built-ins that act on it.

    ``manifold`` is None for a :class:`CustomManifold`, whose ``plus`` is the user's function.
    """

    manifold: Manifold | None
    dtype: Any
    tangent: int
    prior_linearize: Any = None  # groups only
    prior_residual: Any = None
    between_linearize: Any = None
    between_residual: Any = None
    plus: Any = None
    name: str = ""
    to_matrix: Any = None  # storage -> the matrix the built-ins take (SE(3) as wp.transform); None: the same

    @property
    def scalar(self) -> bool:
        return self.dtype == wp.float32


def _group_kind(manifold: Manifold, name: str, dtype: Any, tangent: int) -> _Kind:
    M, V, low = dtype, _vec(tangent), name.lower()
    return _Kind(
        manifold,
        dtype,
        tangent,
        name=name,
        prior_linearize=_builtin(
            f"{low}_prior_linearize",
            {"x": M, "z": M, "r": wp.ref[V], "J": wp.ref[_mat(tangent, tangent)]},
            native=f"{name}_prior_linearize",
        ),
        prior_residual=_builtin(f"{low}_prior_residual", {"x": M, "z": M}, V, native=f"{name}_prior_residual"),
        between_linearize=_builtin(
            f"{low}_between_linearize",
            {"l": M, "rgt": M, "d": M, "r": wp.ref[V], "J": wp.ref[_mat(tangent, 2 * tangent)]},
            native=f"{name}_between_linearize",
        ),
        between_residual=_builtin(
            f"{low}_between_residual", {"l": M, "rgt": M, "d": M}, V, native=f"{name}_between_residual"
        ),
        plus=_builtin(f"{low}_plus", {"x": M, "delta": V}, M, native=f"{name}_plus"),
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


def _se3_transform_kind() -> _Kind:
    """SE(3) stored as ``wp.transform`` (translation, unit quaternion): the cuNLSDx built-ins act on
    its 4x4 matrix, and ``plus`` maps the matrix update back. The tangent ([phi, rho] under
    X Exp(delta)) and so every Jacobian are those of the matrix storage."""
    se3 = _GROUPS[Manifold.SE3]
    se3_plus = se3.plus
    V6 = _vec(6)

    def to_matrix(x: wp.transform):
        return wp.transform_compose(wp.transform_get_translation(x), wp.transform_get_rotation(x), wp.vec3(1.0))

    to_matrix = wp.func(to_matrix, module="unique")

    def plus(x: wp.transform, delta: V6):
        X = se3_plus(to_matrix(x), delta)
        R = wp.mat33(X[0, 0], X[0, 1], X[0, 2], X[1, 0], X[1, 1], X[1, 2], X[2, 0], X[2, 1], X[2, 2])
        q = wp.normalize(wp.quat_from_matrix(R))
        if wp.dot(q, wp.transform_get_rotation(x)) < 0.0:  # q and -q: keep the sign, no jumps between steps
            q = -q
        return wp.transform(wp.vec3(X[0, 3], X[1, 3], X[2, 3]), q)

    plus = wp.func(plus, module="unique")
    return dataclasses.replace(se3, dtype=wp.transform, plus=plus, to_matrix=to_matrix)


_SE3_TRANSFORM = _se3_transform_kind()


def _kind(manifold: Manifold | CustomManifold, dtype: Any) -> _Kind:
    if isinstance(manifold, CustomManifold):
        if not wp.types.types_equal(dtype, manifold.dtype):
            raise TypeError(
                f"Problem.add_states: {manifold.name} states are {wp.types.type_repr(manifold.dtype)} (got "
                f"{wp.types.type_repr(dtype)}). Fix: pass a {wp.types.type_repr(manifold.dtype)} array."
            )
        return manifold._kind
    manifold = Manifold(manifold)
    if manifold == Manifold.VECTOR:
        if dtype == wp.float32:
            return _Kind(manifold, dtype, 1, name="VECTOR")
        if wp.types.type_is_vector(dtype) and dtype._wp_scalar_type_ == wp.float32:
            return _Kind(manifold, dtype, dtype._length_, name="VECTOR")
        raise TypeError(f"Problem.add_states: VECTOR states need float32 or a float32 vector dtype (got {dtype}).")
    if manifold == Manifold.SE3 and wp.types.types_equal(dtype, wp.transform):
        return _SE3_TRANSFORM
    kind = _GROUPS[manifold]
    if not wp.types.types_equal(dtype, kind.dtype):
        expected = wp.types.type_repr(kind.dtype) + (" or wp.transform" if manifold == Manifold.SE3 else "")
        raise TypeError(
            f"Problem.add_states: {manifold.name} states are {expected} (got {wp.types.type_repr(dtype)}). "
            f"Fix: pass a {expected} array."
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
