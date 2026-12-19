# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Manifolds of states: how a state is stored and how a tangent step moves it.

A manifold has a storage dtype (what the user's array holds), a tangent size (its share of the
normal equations) and ``plus(x, d) -> x ⊞ d``, a Warp function. Built-in ``plus`` functions are
differentiable at ``d = 0``, so Warp autodiff can differentiate residuals through them.

Tangent conventions (right perturbation, decoupled; the same as cuNLSDx's manifold/*.cuh):

* ``Vector(n)``: ``x + d``.
* ``SO2`` (``float`` θ): ``θ + d``.
* ``SE2`` (``wp.vec3`` = x, y, θ): ``d = [v_x, v_y, θ]``; ``p + R(θ) v``, ``θ + dθ``.
* ``Sim2`` (``vec4`` = x, y, θ, s): ``d = [u_x, u_y, θ, λ]``; ``p + s R(θ) u``, ``θ + dθ``, ``s e^λ``.
* ``SO3`` (``wp.quat``): ``q · Exp(φ)``.
* ``SE3`` (``wp.transform``): ``d = [φ, rho]``; rotation ``R · Exp(φ)``, translation ``p + R rho``.
* ``Sim3`` (``vec8`` = p, q (x y z w), s): ``d = [φ, u, λ]``; ``R Exp(φ)``, ``p + s R u``, ``s e^λ``.

``sim2_transform_point`` and ``sim3_transform_point`` apply a similarity to a point in residuals.
"""

import functools

import warp as wp
from warp._src import types as wp_types


class Manifold:
    """A manifold for :class:`States`.

    Args:
        storage: The Warp dtype of one state in the user's array (``float``, a vector type,
            ``wp.quat`` or ``wp.transform``).
        tangent: The tangent size (at most 64).
        plus: A ``@wp.func`` ``(x: storage, d: vector(tangent)) -> storage``.
        name: For messages.
    """

    def __init__(self, storage, tangent: int, plus, *, name: str | None = None):
        if not isinstance(tangent, int) or not 0 < tangent <= 64:
            raise ValueError(
                f"Manifold.__init__: tangent size out of range (got {tangent!r}, expected 1 to 64). "
                "Fix: pass the number of tangent coordinates."
            )
        if not isinstance(plus, wp._src.context.Function):
            raise TypeError(
                f"Manifold.__init__: plus must be a @wp.func (got {type(plus).__name__}). "
                "Fix: decorate plus(x, d) with @wp.func."
            )
        self.storage = storage
        self.tangent = tangent
        self.plus = plus
        self.name = name or f"Manifold({wp_types.type_repr(storage)}, tangent={tangent})"
        self.ambient = _float_count(storage)
        self.tangent_type = wp.types.vector(tangent, wp.float32)
        self.euclidean = False

    def __repr__(self) -> str:
        return self.name


def _float_count(dtype) -> int:
    if dtype in (float, wp.float32):
        return 1
    if wp_types.type_is_vector(dtype) or wp_types.type_is_quaternion(dtype) or wp_types.type_is_transformation(dtype):
        if dtype._wp_scalar_type_ != wp.float32:
            raise TypeError(
                f"Manifold: storage must hold float32 (got {wp_types.type_repr(dtype)}). Fix: use float32 arrays."
            )
        return dtype._length_
    raise TypeError(
        f"Manifold: unsupported storage dtype (got {wp_types.type_repr(dtype)}, expected float, a vector, "
        "wp.quat or wp.transform). Fix: store the state in one of these types."
    )


# ---------------------------------------------------------------------------------------------
# Built-in plus functions


@wp.func
def so3_exp(phi: wp.vec3) -> wp.quat:
    """Exp of a rotation vector; differentiable at 0 (no square root there)."""
    theta2 = wp.dot(phi, phi)
    if theta2 < 1.0e-8:
        return wp.quat(0.5 * phi[0], 0.5 * phi[1], 0.5 * phi[2], 1.0 - theta2 / 8.0)
    theta = wp.sqrt(theta2)
    s = wp.sin(0.5 * theta) / theta
    return wp.quat(s * phi[0], s * phi[1], s * phi[2], wp.cos(0.5 * theta))


@wp.func
def _so3_plus(q: wp.quat, d: wp.vec3) -> wp.quat:
    return wp.normalize(q * so3_exp(d))


@wp.func
def _se3_plus(x: wp.transform, d: wp.types.vector(6, wp.float32)) -> wp.transform:
    q = wp.transform_get_rotation(x)
    phi = wp.vec3(d[0], d[1], d[2])
    rho = wp.vec3(d[3], d[4], d[5])
    return wp.transform(wp.transform_get_translation(x) + wp.quat_rotate(q, rho), wp.normalize(q * so3_exp(phi)))


@wp.func
def _se2_plus(x: wp.vec3, d: wp.vec3) -> wp.vec3:
    c = wp.cos(x[2])
    s = wp.sin(x[2])
    return wp.vec3(x[0] + c * d[0] - s * d[1], x[1] + s * d[0] + c * d[1], x[2] + d[2])


@wp.func
def _scalar_plus(x: wp.float32, d: wp.types.vector(1, wp.float32)) -> wp.float32:
    return x + d[0]


vec4 = wp.types.vector(4, wp.float32)
vec7 = wp.types.vector(7, wp.float32)
vec8 = wp.types.vector(8, wp.float32)


@wp.func
def _sim2_plus(x: vec4, d: vec4) -> vec4:
    c = wp.cos(x[2])
    s = wp.sin(x[2])
    return vec4(
        x[0] + x[3] * (c * d[0] - s * d[1]),
        x[1] + x[3] * (s * d[0] + c * d[1]),
        x[2] + d[2],
        x[3] * wp.exp(d[3]),
    )


@wp.func
def _sim3_plus(x: vec8, d: vec7) -> vec8:
    q = wp.quat(x[3], x[4], x[5], x[6])
    p = wp.vec3(x[0], x[1], x[2]) + x[7] * wp.quat_rotate(q, wp.vec3(d[3], d[4], d[5]))
    r = wp.normalize(q * so3_exp(wp.vec3(d[0], d[1], d[2])))
    return vec8(p[0], p[1], p[2], r[0], r[1], r[2], r[3], x[7] * wp.exp(d[6]))


@wp.func
def sim2_transform_point(x: vec4, p: wp.vec2) -> wp.vec2:
    """``s R(θ) p + t`` for a Sim2 state ``x = (x, y, θ, s)``."""
    c = wp.cos(x[2])
    s = wp.sin(x[2])
    return wp.vec2(x[3] * (c * p[0] - s * p[1]) + x[0], x[3] * (s * p[0] + c * p[1]) + x[1])


@wp.func
def sim3_transform_point(x: vec8, p: wp.vec3) -> wp.vec3:
    """``s R p + t`` for a Sim3 state ``x = (p, q, s)``."""
    q = wp.quat(x[3], x[4], x[5], x[6])
    return x[7] * wp.quat_rotate(q, p) + wp.vec3(x[0], x[1], x[2])


@functools.cache
def _vector_plus(n: int):
    vec = wp.types.vector(n, wp.float32)

    def plus(x: vec, d: vec) -> vec:
        return x + d

    plus.__name__ = f"vector{n}_plus"
    plus.__qualname__ = plus.__name__
    return wp.func(plus, module=__name__)


@functools.cache
def Vector(n: int) -> Manifold:
    """Euclidean space R^n. A ``float`` array is R^1; a ``(N, n)`` float array read as one
    vector per problem uses ``Vector(n)`` explicitly."""
    if n == 1:
        manifold = Manifold(wp.float32, 1, _scalar_plus, name="Vector(1)")
    else:
        manifold = Manifold(wp.types.vector(n, wp.float32), n, _vector_plus(n), name=f"Vector({n})")
    manifold.euclidean = True
    return manifold


SO3 = Manifold(wp.quat, 3, _so3_plus, name="SO3")
"""Rotations, stored as ``wp.quat``."""

SE3 = Manifold(wp.transform, 6, _se3_plus, name="SE3")
"""Rigid transforms, stored as ``wp.transform``; tangent ``[φ, rho]``."""

SE2 = Manifold(wp.vec3, 3, _se2_plus, name="SE2")
"""Planar poses, stored as ``wp.vec3`` (x, y, θ); tangent ``[v_x, v_y, θ]`` in the body frame."""

SO2 = Manifold(wp.float32, 1, _scalar_plus, name="SO2")
"""Planar rotations, stored as the angle θ (``float``); tangent ``[θ]``. Unlike ``Vector(1)``,
not Euclidean: no box bounds."""

Sim2 = Manifold(vec4, 4, _sim2_plus, name="Sim2")
"""Planar similarities, stored as ``vec4`` (x, y, θ, s); tangent ``[u_x, u_y, θ, λ]``."""

Sim3 = Manifold(vec8, 7, _sim3_plus, name="Sim3")
"""Similarities, stored as ``vec8`` (translation, quaternion x y z w, scale); tangent
``[φ, u, λ]``."""


def default_manifold(dtype) -> Manifold:
    """The manifold a dtype implies: float/vecN → Euclidean, quat → SO3, transform → SE3."""
    if dtype in (float, wp.float32):
        return Vector(1)
    if wp_types.type_is_quaternion(dtype):
        return SO3
    if wp_types.type_is_transformation(dtype):
        return SE3
    if wp_types.type_is_vector(dtype) and dtype._wp_scalar_type_ == wp.float32:
        return Vector(dtype._length_)
    raise TypeError(
        f"States: no default manifold for dtype {wp_types.type_repr(dtype)}. "
        "Fix: pass a manifold, e.g. ls.States(array, ls.SE2)."
    )
