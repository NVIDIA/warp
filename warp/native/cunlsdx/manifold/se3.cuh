/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file se3.cuh
 * @brief SE(3): rigid transforms. Storage: 7 floats [p, q] (translation, unit quaternion x y z w),
 * the layout of Warp's wp.transform. Tangent: δ = [φ, ρ] (rotation, then translation), applied
 * on the right with the decoupled retraction R' = R Exp(φ), p' = p + R ρ.
 *
 * Every manifold has the same members (cunlsdx.cuh lists them); matrices are row-major.
 */

#pragma once

#include "cunlsdx/detail/rotation.cuh"

namespace cunlsdx {

struct SE3 {
  static constexpr int kAmbient = 7;
  static constexpr int kTangent = 6;
  static constexpr int kPointDim = 3;

  /** @brief y = x ⊞ δ (y may not alias x). */
  static CUNLSDX_HOST_DEVICE void Plus(const float* x, const float* delta, float* y) {
    float moved[3];
    detail::rotation::Rotate(x + 3, delta + 3, moved);
    for (int i = 0; i < 3; ++i) {
      y[i] = x[i] + moved[i];
    }
    float increment[4];
    detail::rotation::Exp(delta, increment);
    detail::rotation::Multiply(x + 3, increment, y + 3);
    detail::rotation::Normalize(y + 3);
  }

  /** @brief δ = y ⊟ x: φ = Log(q_x⁻¹ q_y), ρ = R_xᵀ (p_y - p_x). */
  static CUNLSDX_HOST_DEVICE void Minus(const float* y, const float* x, float* delta) {
    float relative[4];
    detail::rotation::Conjugate(x + 3, relative);
    detail::rotation::Multiply(relative, y + 3, relative);
    detail::rotation::Log(relative, delta);
    const float d[3] = {y[0] - x[0], y[1] - x[1], y[2] - x[2]};
    detail::rotation::RotateInverse(x + 3, d, delta + 3);
  }

  /** @brief c = a ∘ b: p = p_a + R_a p_b, q = q_a q_b (c may not alias a or b). */
  static CUNLSDX_HOST_DEVICE void Compose(const float* a, const float* b, float* c) {
    detail::rotation::Rotate(a + 3, b, c);
    for (int i = 0; i < 3; ++i) {
      c[i] += a[i];
    }
    detail::rotation::Multiply(a + 3, b + 3, c + 3);
  }

  /** @brief b = a⁻¹: q = q_a⁻¹, p = -R_aᵀ p_a (b may not alias a). */
  static CUNLSDX_HOST_DEVICE void Inverse(const float* a, float* b) {
    detail::rotation::Conjugate(a + 3, b + 3);
    detail::rotation::Rotate(b + 3, a, b);
    for (int i = 0; i < 3; ++i) {
      b[i] = -b[i];
    }
  }

  /** @brief out = R p + t. */
  static CUNLSDX_HOST_DEVICE void Act(const float* x, const float* p, float* out) {
    detail::rotation::Rotate(x + 3, p, out);
    for (int i = 0; i < 3; ++i) {
      out[i] += x[i];
    }
  }

  /** @brief J_x = ∂((x ⊞ δ) p)/∂δ = [-R[p]× | R] (3 × 6), J_p = R (3 × 3). */
  static CUNLSDX_HOST_DEVICE void ActJacobian(const float* x, const float* p, float* J_x,
                                              float* J_p) {
    detail::rotation::RotatedPointJacobian(x + 3, p, 1.f, J_x, 6, 0);
    detail::rotation::WriteMatrix(x + 3, 1.f, J_x, 6, 3);
    detail::rotation::WriteMatrix(x + 3, 1.f, J_p, 3, 0);
  }

  /** @brief J = ∂((y ⊞ δ) ⊟ x)/∂δ (6 × 6) = diag(Jr⁻¹(φ), R_xᵀ R_y). */
  static CUNLSDX_HOST_DEVICE void MinusJacobian(const float* y, const float* x, float* J) {
    for (int i = 0; i < 36; ++i) {
      J[i] = 0.f;
    }
    float delta[6];
    Minus(y, x, delta);
    detail::rotation::RightJacobianInverse(delta, J, 6, 0);
    float relative[4];  // R_xᵀ R_y
    detail::rotation::Conjugate(x + 3, relative);
    detail::rotation::Multiply(relative, y + 3, relative);
    float R[9];
    detail::rotation::Matrix(relative, R);
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        J[(3 + i) * 6 + 3 + j] = R[i * 3 + j];
      }
    }
  }
};

}  // namespace cunlsdx
