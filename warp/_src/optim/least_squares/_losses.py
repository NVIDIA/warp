# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Robust losses as Warp functions: ``loss_<name>(s, a) -> wp.vec2(rho(s), √rho'(s))`` for the squared
residual norm s and scale a. A factor's cost is ½rho(s); its residuals and Jacobian are scaled by √rho'(s)
(iteratively reweighted least squares; Ceres's correction reduces to this for losses with
rho'' <= 0, as all of these have)."""

import warp as wp


@wp.func
def loss_huber(s: float, a: float) -> wp.vec2:
    a2 = a * a
    if s <= a2:
        return wp.vec2(s, 1.0)
    r = wp.sqrt(s)
    return wp.vec2(2.0 * a * r - a2, wp.sqrt(a / r))


@wp.func
def loss_cauchy(s: float, a: float) -> wp.vec2:
    a2 = a * a
    return wp.vec2(a2 * wp.log(1.0 + s / a2), 1.0 / wp.sqrt(1.0 + s / a2))


@wp.func
def loss_soft_l1(s: float, a: float) -> wp.vec2:
    a2 = a * a
    root = wp.sqrt(1.0 + s / a2)
    # 2a²(root - 1) = 2s / (root + 1): no cancellation for small s (float32 step tests need it)
    return wp.vec2(2.0 * s / (root + 1.0), 1.0 / wp.sqrt(root))


@wp.func
def loss_arctan(s: float, a: float) -> wp.vec2:
    ratio = s / a
    return wp.vec2(a * wp.atan(ratio), 1.0 / wp.sqrt(1.0 + ratio * ratio))


FUNCTIONS = {
    "loss_huber": loss_huber,
    "loss_cauchy": loss_cauchy,
    "loss_soft_l1": loss_soft_l1,
    "loss_arctan": loss_arctan,
}
