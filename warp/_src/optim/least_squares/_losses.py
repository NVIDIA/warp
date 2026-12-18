# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Robust losses as Warp functions: ``loss_<name>(s, a) -> wp.vec2(rho(s), √rho'(s))`` for the squared
residual norm s and scale a. A factor's cost is ½rho(s); its residuals and Jacobian are scaled by √rho'(s)
(iteratively reweighted least squares; Ceres's correction reduces to this for losses with
rho'' <= 0, as all of these have)."""

import warp as wp

# The losses are written in u = |r| / a, never forming a² or s / a², so they stay finite (and exact
# to float32 precision) over float32's whole range of residuals and scales (as cuNLSDx's).


@wp.func
def _hypot1(u: float) -> float:
    """sqrt(1 + u²) without overflow (u >= 0)."""
    if u > 1.0:
        v = 1.0 / u
        return u * wp.sqrt(1.0 + v * v)
    return wp.sqrt(1.0 + u * u)


@wp.func
def loss_huber(s: float, a: float) -> wp.vec2:
    r = wp.sqrt(s)
    if r <= a:
        return wp.vec2(s, 1.0)
    return wp.vec2(a * (2.0 * r - a), wp.sqrt(a) / wp.sqrt(r))  # a / r alone may underflow


@wp.func
def loss_cauchy(s: float, a: float) -> wp.vec2:
    r = wp.sqrt(s)
    log_u = wp.log(r) - wp.log(a)  # log u, finite even where u = r / a overflows
    if log_u < -6.9:  # u < 1e-3: rho = s (1 - u²/2 + ...) is s to float32 precision
        return wp.vec2(s, 1.0)
    if log_u < 41.4:  # u < 1e18: rho = s log(1 + u²) / u²
        u = r / a
        t = u * u
        return wp.vec2(s * (wp.log(1.0 + t) / t), 1.0 / wp.sqrt(1.0 + t))
    return wp.vec2(2.0 * a * (a * log_u), a / r)  # log(1 + u²) = 2 log u


@wp.func
def loss_soft_l1(s: float, a: float) -> wp.vec2:
    # 2a²(root - 1) = 2s / (root + 1): no cancellation for small s (float32 step tests need it)
    r = wp.sqrt(s)
    root = _hypot1(r / a)
    if wp.isinf(root):
        return wp.vec2(2.0 * r * a, wp.sqrt(a) / wp.sqrt(r))  # |r| >> a: rho -> 2|r|a
    return wp.vec2(2.0 * (s / (root + 1.0)), 1.0 / wp.sqrt(root))


@wp.func
def loss_arctan(s: float, a: float) -> wp.vec2:
    ratio = s / a
    return wp.vec2(a * wp.atan(ratio), 1.0 / _hypot1(wp.abs(ratio)))


FUNCTIONS = {
    "loss_huber": loss_huber,
    "loss_cauchy": loss_cauchy,
    "loss_soft_l1": loss_soft_l1,
    "loss_arctan": loss_arctan,
}
