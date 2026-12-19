/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file se2.cuh
 * @brief SE(2): planar rigid transforms. Storage: 3 floats [x, y, θ] (Warp's SE2 wp.vec3).
 * Tangent: δ = [v_x, v_y, θ] in the body frame, with the decoupled retraction
 * p' = p + R(θ) v, θ' = θ + δθ.
 *
 * Every manifold has the same members (cunlsdx.cuh lists them); matrices are row-major.
 */

#pragma once

#include "cunlsdx/detail/rotation.cuh"

namespace cunlsdx {

struct SE2 {
  static constexpr int kAmbient = 3;
  static constexpr int kTangent = 3;
  static constexpr int kPointDim = 2;

  /** @brief y = x ⊞ δ (y may not alias x). */
  static CUNLSDX_HOST_DEVICE void Plus(const float* x, const float* delta, float* y) {
    detail::rotation::Rotate2(x[2], delta, y);
    y[0] += x[0];
    y[1] += x[1];
    y[2] = x[2] + delta[2];
  }

  /** @brief δ = y ⊟ x: v = R(θ_x)ᵀ (p_y - p_x), θ = wrap(θ_y - θ_x). */
  static CUNLSDX_HOST_DEVICE void Minus(const float* y, const float* x, float* delta) {
    const float d[2] = {y[0] - x[0], y[1] - x[1]};
    detail::rotation::Rotate2(-x[2], d, delta);
    delta[2] = detail::rotation::Wrap(y[2] - x[2]);
  }

  /** @brief c = a ∘ b: p = p_a + R(θ_a) p_b, θ = θ_a + θ_b (no aliasing). */
  static CUNLSDX_HOST_DEVICE void Compose(const float* a, const float* b, float* c) {
    detail::rotation::Rotate2(a[2], b, c);
    c[0] += a[0];
    c[1] += a[1];
    c[2] = a[2] + b[2];
  }

  /** @brief b = a⁻¹: θ = -θ_a, p = -R(θ_a)ᵀ p_a (no aliasing). */
  static CUNLSDX_HOST_DEVICE void Inverse(const float* a, float* b) {
    detail::rotation::Rotate2(-a[2], a, b);
    b[0] = -b[0];
    b[1] = -b[1];
    b[2] = -a[2];
  }

  /** @brief out = R(θ) p + t. */
  static CUNLSDX_HOST_DEVICE void Act(const float* x, const float* p, float* out) {
    detail::rotation::Rotate2(x[2], p, out);
    out[0] += x[0];
    out[1] += x[1];
  }

  /** @brief J_x = [R | R [-p_y, p_x]ᵀ] (2 × 3), J_p = R (2 × 2). */
  static CUNLSDX_HOST_DEVICE void ActJacobian(const float* x, const float* p, float* J_x,
                                              float* J_p) {
    detail::rotation::WriteMatrix2(x[2], 1.f, J_x, 3, 0);
    const float perpendicular[2] = {-p[1], p[0]};
    float column[2];
    detail::rotation::Rotate2(x[2], perpendicular, column);
    J_x[2] = column[0];
    J_x[5] = column[1];
    detail::rotation::WriteMatrix2(x[2], 1.f, J_p, 2, 0);
  }

  /** @brief J = ∂((y ⊞ δ) ⊟ x)/∂δ (3 × 3) = diag(R(θ_y - θ_x), 1). */
  static CUNLSDX_HOST_DEVICE void MinusJacobian(const float* y, const float* x, float* J) {
    for (int i = 0; i < 9; ++i) {
      J[i] = 0.f;
    }
    detail::rotation::WriteMatrix2(y[2] - x[2], 1.f, J, 3, 0);
    J[8] = 1.f;
  }
};

}  // namespace cunlsdx
