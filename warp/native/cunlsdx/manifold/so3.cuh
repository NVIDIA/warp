/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file so3.cuh
 * @brief SO(3): rotations. Storage: a unit quaternion (x, y, z, w), the layout of Warp's wp.quat.
 * Tangent: φ, applied on the right: q ⊞ φ = q ⊗ Exp(φ).
 *
 * Every manifold has the same members (cunlsdx.cuh lists them); matrices are row-major.
 */

#pragma once

#include "cunlsdx/detail/rotation.cuh"

namespace cunlsdx {

struct SO3 {
  static constexpr int kAmbient = 4;
  static constexpr int kTangent = 3;
  /** @brief Dimension of the points Act transforms. */
  static constexpr int kPointDim = 3;

  /** @brief y = x ⊞ δ (y may not alias x). */
  static CUNLSDX_HOST_DEVICE void Plus(const float* x, const float* delta, float* y) {
    float increment[4];
    detail::rotation::Exp(delta, increment);
    detail::rotation::Multiply(x, increment, y);
    detail::rotation::Normalize(y);
  }

  /** @brief δ = y ⊟ x, so that x ⊞ δ = y. */
  static CUNLSDX_HOST_DEVICE void Minus(const float* y, const float* x, float* delta) {
    float relative[4];
    detail::rotation::Conjugate(x, relative);
    detail::rotation::Multiply(relative, y, relative);
    detail::rotation::Log(relative, delta);
  }

  /** @brief c = a ∘ b. */
  static CUNLSDX_HOST_DEVICE void Compose(const float* a, const float* b, float* c) {
    detail::rotation::Multiply(a, b, c);
  }

  /** @brief b = a⁻¹. */
  static CUNLSDX_HOST_DEVICE void Inverse(const float* a, float* b) { detail::rotation::Conjugate(a, b); }

  /** @brief out = R p. */
  static CUNLSDX_HOST_DEVICE void Act(const float* x, const float* p, float* out) {
    detail::rotation::Rotate(x, p, out);
  }

  /** @brief J_x = ∂((x ⊞ δ) p)/∂δ at δ = 0 (3 × 3), J_p = ∂(x p)/∂p (3 × 3). */
  static CUNLSDX_HOST_DEVICE void ActJacobian(const float* x, const float* p, float* J_x,
                                              float* J_p) {
    detail::rotation::RotatedPointJacobian(x, p, 1.f, J_x, 3, 0);
    detail::rotation::WriteMatrix(x, 1.f, J_p, 3, 0);
  }

  /** @brief J = ∂((y ⊞ δ) ⊟ x)/∂δ at δ = 0 (3 × 3): the inverse right Jacobian at y ⊟ x. */
  static CUNLSDX_HOST_DEVICE void MinusJacobian(const float* y, const float* x, float* J) {
    float phi[3];
    Minus(y, x, phi);
    detail::rotation::RightJacobianInverse(phi, J, 3, 0);
  }
};

}  // namespace cunlsdx
