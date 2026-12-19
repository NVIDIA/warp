/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file sim3.cuh
 * @brief Sim(3): similarity transforms x ↦ s R x + p. Storage: 8 floats [p, q, s] (translation,
 * unit quaternion x y z w, scale > 0). Tangent: δ = [φ, u, λ], applied on the right with the
 * decoupled retraction R' = R Exp(φ), p' = p + s R u, s' = s e^λ.
 *
 * Every manifold has the same members (cunlsdx.cuh lists them); matrices are row-major.
 */

#pragma once

#include "cunlsdx/detail/rotation.cuh"

namespace cunlsdx {

struct Sim3 {
  static constexpr int kAmbient = 8;
  static constexpr int kTangent = 7;
  static constexpr int kPointDim = 3;

  /** @brief y = x ⊞ δ (y may not alias x). */
  static CUNLSDX_HOST_DEVICE void Plus(const float* x, const float* delta, float* y) {
    float moved[3];
    detail::rotation::Rotate(x + 3, delta + 3, moved);
    for (int i = 0; i < 3; ++i) {
      y[i] = x[i] + x[7] * moved[i];
    }
    float increment[4];
    detail::rotation::Exp(delta, increment);
    detail::rotation::Multiply(x + 3, increment, y + 3);
    detail::rotation::Normalize(y + 3);
    y[7] = x[7] * expf(delta[6]);
  }

  /** @brief δ = y ⊟ x: φ = Log(q_x⁻¹ q_y), u = R_xᵀ (p_y - p_x) / s_x, λ = log(s_y / s_x). */
  static CUNLSDX_HOST_DEVICE void Minus(const float* y, const float* x, float* delta) {
    float relative[4];
    detail::rotation::Conjugate(x + 3, relative);
    detail::rotation::Multiply(relative, y + 3, relative);
    detail::rotation::Log(relative, delta);
    const float d[3] = {(y[0] - x[0]) / x[7], (y[1] - x[1]) / x[7], (y[2] - x[2]) / x[7]};
    detail::rotation::RotateInverse(x + 3, d, delta + 3);
    delta[6] = logf(y[7] / x[7]);
  }

  /** @brief c = a ∘ b: p = p_a + s_a R_a p_b, q = q_a q_b, s = s_a s_b (no aliasing). */
  static CUNLSDX_HOST_DEVICE void Compose(const float* a, const float* b, float* c) {
    detail::rotation::Rotate(a + 3, b, c);
    for (int i = 0; i < 3; ++i) {
      c[i] = a[i] + a[7] * c[i];
    }
    detail::rotation::Multiply(a + 3, b + 3, c + 3);
    c[7] = a[7] * b[7];
  }

  /** @brief b = a⁻¹: q = q_a⁻¹, s = 1 / s_a, p = -R_aᵀ p_a / s_a (b may not alias a). */
  static CUNLSDX_HOST_DEVICE void Inverse(const float* a, float* b) {
    detail::rotation::Conjugate(a + 3, b + 3);
    b[7] = 1.f / a[7];
    detail::rotation::Rotate(b + 3, a, b);
    for (int i = 0; i < 3; ++i) {
      b[i] = -b[7] * b[i];
    }
  }

  /** @brief out = s R p + t. */
  static CUNLSDX_HOST_DEVICE void Act(const float* x, const float* p, float* out) {
    detail::rotation::Rotate(x + 3, p, out);
    for (int i = 0; i < 3; ++i) {
      out[i] = x[7] * out[i] + x[i];
    }
  }

  /** @brief J_x = ∂((x ⊞ δ) p)/∂δ = [-s R[p]× | s R | s R p] (3 × 7), J_p = s R (3 × 3). */
  static CUNLSDX_HOST_DEVICE void ActJacobian(const float* x, const float* p, float* J_x,
                                              float* J_p) {
    const float s = x[7];
    detail::rotation::RotatedPointJacobian(x + 3, p, s, J_x, 7, 0);
    detail::rotation::WriteMatrix(x + 3, s, J_x, 7, 3);
    float rotated[3];
    detail::rotation::Rotate(x + 3, p, rotated);
    for (int i = 0; i < 3; ++i) {
      J_x[i * 7 + 6] = s * rotated[i];
    }
    detail::rotation::WriteMatrix(x + 3, s, J_p, 3, 0);
  }

  /** @brief J = ∂((y ⊞ δ) ⊟ x)/∂δ (7 × 7) = diag(Jr⁻¹(φ), R_xᵀ R_y s_y / s_x, 1). */
  static CUNLSDX_HOST_DEVICE void MinusJacobian(const float* y, const float* x, float* J) {
    for (int i = 0; i < 49; ++i) {
      J[i] = 0.f;
    }
    float delta[7];
    Minus(y, x, delta);
    detail::rotation::RightJacobianInverse(delta, J, 7, 0);
    float relative[4];
    detail::rotation::Conjugate(x + 3, relative);
    detail::rotation::Multiply(relative, y + 3, relative);
    float R[9];
    detail::rotation::Matrix(relative, R);
    const float ratio = y[7] / x[7];
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        J[(3 + i) * 7 + 3 + j] = ratio * R[i * 3 + j];
      }
    }
    J[48] = 1.f;
  }
};

}  // namespace cunlsdx
