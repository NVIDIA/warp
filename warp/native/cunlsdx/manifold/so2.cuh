/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file so2.cuh
 * @brief SO(2): planar rotations. Storage: the angle θ (1 float). Tangent: [θ], θ ⊞ δ = θ + δ;
 * differences (Minus) are wrapped to [-π, π].
 *
 * Every manifold has the same members (cunlsdx.cuh lists them); matrices are row-major.
 */

#pragma once

#include "cunlsdx/detail/rotation.cuh"

namespace cunlsdx {

struct SO2 {
  static constexpr int kAmbient = 1;
  static constexpr int kTangent = 1;
  static constexpr int kPointDim = 2;

  static CUNLSDX_HOST_DEVICE void Plus(const float* x, const float* delta, float* y) {
    y[0] = x[0] + delta[0];
  }
  static CUNLSDX_HOST_DEVICE void Minus(const float* y, const float* x, float* delta) {
    delta[0] = detail::rotation::Wrap(y[0] - x[0]);
  }
  static CUNLSDX_HOST_DEVICE void Compose(const float* a, const float* b, float* c) {
    c[0] = a[0] + b[0];
  }
  static CUNLSDX_HOST_DEVICE void Inverse(const float* a, float* b) { b[0] = -a[0]; }

  /** @brief out = R(θ) p. */
  static CUNLSDX_HOST_DEVICE void Act(const float* x, const float* p, float* out) {
    detail::rotation::Rotate2(x[0], p, out);
  }

  /** @brief J_x = R(θ) [-p_y, p_x]ᵀ (2 × 1), J_p = R(θ) (2 × 2). */
  static CUNLSDX_HOST_DEVICE void ActJacobian(const float* x, const float* p, float* J_x,
                                              float* J_p) {
    const float perpendicular[2] = {-p[1], p[0]};
    detail::rotation::Rotate2(x[0], perpendicular, J_x);
    detail::rotation::WriteMatrix2(x[0], 1.f, J_p, 2, 0);
  }

  /** @brief J = 1 (1 × 1). */
  static CUNLSDX_HOST_DEVICE void MinusJacobian(const float*, const float*, float* J) {
    J[0] = 1.f;
  }
};

}  // namespace cunlsdx
