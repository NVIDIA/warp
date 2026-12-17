/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file sim2.cuh
 * @brief Sim(2): planar similarity transforms x ↦ s R(θ) x + p. Storage: 4 floats [x, y, θ, s]
 * (scale > 0). Tangent: δ = [u_x, u_y, θ, λ], with the decoupled retraction p' = p + s R(θ) u,
 * θ' = θ + δθ, s' = s e^λ.
 *
 * Every manifold has the same members (cunlsdx.cuh lists them); matrices are row-major.
 */

#pragma once

#include "cunlsdx/detail/rotation.cuh"

namespace cunlsdx {

struct Sim2 {
  static constexpr int kAmbient = 4;
  static constexpr int kTangent = 4;
  static constexpr int kPointDim = 2;

  /** @brief y = x ⊞ δ (y may not alias x). */
  static CUNLSDX_HOST_DEVICE void Plus(const float* x, const float* delta, float* y) {
    detail::rotation::Rotate2(x[2], delta, y);
    y[0] = x[0] + x[3] * y[0];
    y[1] = x[1] + x[3] * y[1];
    y[2] = x[2] + delta[2];
    y[3] = x[3] * expf(delta[3]);
  }

  /** @brief δ = y ⊟ x: u = R(θ_x)ᵀ (p_y - p_x) / s_x, θ = wrap(θ_y - θ_x), λ = log(s_y / s_x). */
  static CUNLSDX_HOST_DEVICE void Minus(const float* y, const float* x, float* delta) {
    const float d[2] = {(y[0] - x[0]) / x[3], (y[1] - x[1]) / x[3]};
    detail::rotation::Rotate2(-x[2], d, delta);
    delta[2] = detail::rotation::Wrap(y[2] - x[2]);
    delta[3] = logf(y[3] / x[3]);
  }

  /** @brief c = a ∘ b: p = p_a + s_a R(θ_a) p_b, θ = θ_a + θ_b, s = s_a s_b (no aliasing). */
  static CUNLSDX_HOST_DEVICE void Compose(const float* a, const float* b, float* c) {
    detail::rotation::Rotate2(a[2], b, c);
    c[0] = a[0] + a[3] * c[0];
    c[1] = a[1] + a[3] * c[1];
    c[2] = a[2] + b[2];
    c[3] = a[3] * b[3];
  }

  /** @brief b = a⁻¹: θ = -θ_a, s = 1 / s_a, p = -R(θ_a)ᵀ p_a / s_a (no aliasing). */
  static CUNLSDX_HOST_DEVICE void Inverse(const float* a, float* b) {
    detail::rotation::Rotate2(-a[2], a, b);
    b[0] = -b[0] / a[3];
    b[1] = -b[1] / a[3];
    b[2] = -a[2];
    b[3] = 1.f / a[3];
  }

  /** @brief out = s R(θ) p + t. */
  static CUNLSDX_HOST_DEVICE void Act(const float* x, const float* p, float* out) {
    detail::rotation::Rotate2(x[2], p, out);
    out[0] = x[3] * out[0] + x[0];
    out[1] = x[3] * out[1] + x[1];
  }

  /** @brief J_x = [s R | s R [-p_y, p_x]ᵀ | s R p] (2 × 4), J_p = s R (2 × 2). */
  static CUNLSDX_HOST_DEVICE void ActJacobian(const float* x, const float* p, float* J_x,
                                              float* J_p) {
    const float s = x[3];
    detail::rotation::WriteMatrix2(x[2], s, J_x, 4, 0);
    const float perpendicular[2] = {-p[1], p[0]};
    float column[2];
    detail::rotation::Rotate2(x[2], perpendicular, column);
    J_x[2] = s * column[0];
    J_x[6] = s * column[1];
    detail::rotation::Rotate2(x[2], p, column);
    J_x[3] = s * column[0];
    J_x[7] = s * column[1];
    detail::rotation::WriteMatrix2(x[2], s, J_p, 2, 0);
  }

  /** @brief J = ∂((y ⊞ δ) ⊟ x)/∂δ (4 × 4) = diag(R(θ_y - θ_x) s_y / s_x, 1, 1). */
  static CUNLSDX_HOST_DEVICE void MinusJacobian(const float* y, const float* x, float* J) {
    for (int i = 0; i < 16; ++i) {
      J[i] = 0.f;
    }
    detail::rotation::WriteMatrix2(y[2] - x[2], y[3] / x[3], J, 4, 0);
    J[10] = 1.f;
    J[15] = 1.f;
  }
};

}  // namespace cunlsdx
