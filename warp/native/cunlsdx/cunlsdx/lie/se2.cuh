/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * @file se2.cuh
 * @brief SE(2): inverse, Exp / Log, the right Jacobian and its inverse, and the compact
 * (cos θ, sin θ, x, y) element.
 *
 * Conventions: right perturbation X Exp(δ); matrices row-major; SE(2) tangent
 * [v_x, v_y, θ], SE(3) tangent [φ, ρ] with t = J_l(φ) ρ.
 * Device code only: compiles with NVRTC.
 */

#pragma once

#include "cunlsdx/core/memory.cuh"
#include "cunlsdx/lie/so3.cuh"

namespace cunlsdx {
namespace lie {

/**
 * @brief The inverse T⁻¹ = [Rᵀ, -Rᵀ t; 0 0 1] of an SE(2) transform T = [R t; 0 0 1] in 3 x 3
 * storage.
 *
 * Reads only rows 0..1 of T and writes all 9 entries of the inverse. For the compact
 * (cos θ, sin θ, x, y) form use the SE2Element overload SE2Inverse(const SE2Element &).
 * `inverse` must not overlap `T`.
 *
 * @param T [in] 9 floats: the transform, contiguous row-major 3 x 3.
 * @param inverse [out] 9 floats: T⁻¹, contiguous row-major 3 x 3 (row 2 = [0 0 1]).
 */
__device__ __forceinline__ void SE2Inverse(const float *T, float *inverse) {
  const float r00 = T[0], r01 = T[1], tx = T[2];
  const float r10 = T[3], r11 = T[4], ty = T[5];
  inverse[0] = r00;
  inverse[1] = r10;
  inverse[2] = -(r00 * tx + r10 * ty);
  inverse[3] = r01;
  inverse[4] = r11;
  inverse[5] = -(r01 * tx + r11 * ty);
  inverse[6] = 0.0f;
  inverse[7] = 0.0f;
  inverse[8] = 1.0f;
}

/**
 * @brief The inverse right Jacobian J_r⁻¹(ξ) of SE(2) for ξ = [v_x, v_y, θ].
 *
 * J_r⁻¹(ξ) = [[c, -θ/2, v_x r + v_y/2], [θ/2, c, v_y r - v_x/2], [0, 0, 1]] with c = (θ/2) cot(θ/2)
 * and r = (1 - c)/θ from HalfCotCoefficients (series near θ = 0). Takes the tangent as three
 * scalars (unlike SE2Exp / SE2Log, which take a pointer) so callers can pass a negated or
 * register-held tangent; for the left one pass -ξ: J_l⁻¹(ξ) = J_r⁻¹(-ξ). Valid for |θ| < 2π.
 *
 * @param v_x [in] Tangent component v_x (translation part).
 * @param v_y [in] Tangent component v_y (translation part).
 * @param theta [in] Tangent component θ (rotation angle, radians), |θ| < 2π.
 * @param jacobian_inverse [out] 9 floats: J_r⁻¹(ξ), contiguous row-major 3 x 3, columns
 *        [v_x, v_y, θ].
 */
__device__ __forceinline__ void SE2RightJacobianInverse(float v_x, float v_y, float theta,
                                                        float *jacobian_inverse) {
  float c, r;
  detail::HalfCotCoefficients(theta, &c, &r);
  jacobian_inverse[0] = c;
  jacobian_inverse[1] = -0.5f * theta;
  jacobian_inverse[2] = v_x * r + 0.5f * v_y;
  jacobian_inverse[3] = 0.5f * theta;
  jacobian_inverse[4] = c;
  jacobian_inverse[5] = v_y * r - 0.5f * v_x;
  jacobian_inverse[6] = 0.0f;
  jacobian_inverse[7] = 0.0f;
  jacobian_inverse[8] = 1.0f;
}

/**
 * @brief The SE(2) transform T = Exp(ξ) of a tangent ξ = [v_x, v_y, θ].
 *
 * R = R(θ), t = V(θ) v with V = [[sin θ/θ, -(1 - cos θ)/θ], [(1 - cos θ)/θ, sin θ/θ]];
 * 1 - cos θ is evaluated as 2 sin²(θ/2) and both ratios use their series below |θ| = 1e-2, so
 * nothing cancels. Use it to apply a right update T Exp(δ). `T` must not overlap `xi`.
 *
 * @param xi [in] 3 floats: the tangent ξ = [v_x, v_y, θ].
 * @param T [out] 9 floats: Exp(ξ), contiguous row-major 3 x 3 (row 2 = [0 0 1]).
 */
__device__ __forceinline__ void SE2Exp(const float *xi, float *T) {
  const float vx = xi[0], vy = xi[1], w = xi[2];
  const float c = cosf(w);
  const float s = sinf(w);
  // sin(w) / w and (1 - cos w) / w = 2 sin^2(w/2) / w (no cancellation).
  float sinw_over_w, one_minus_cosw_over_w;
  if (fabsf(w) < 1e-2f) {
    const float w2 = w * w;
    sinw_over_w = 1.0f - w2 / 6.0f;
    one_minus_cosw_over_w = w * (0.5f - w2 / 24.0f);
  } else {
    const float sh = sinf(0.5f * w);
    sinw_over_w = s / w;
    one_minus_cosw_over_w = 2.0f * sh * sh / w;
  }
  T[0] = c;
  T[1] = -s;
  T[2] = vx * sinw_over_w - vy * one_minus_cosw_over_w;
  T[3] = s;
  T[4] = c;
  T[5] = vx * one_minus_cosw_over_w + vy * sinw_over_w;
  T[6] = 0.0f;
  T[7] = 0.0f;
  T[8] = 1.0f;
}

/**
 * @brief The tangent ξ = Log(T) = [v_x, v_y, θ] of an SE(2) transform.
 *
 * θ = atan2(sin, cos) from the rotation entries (θ in (-π, π]), v = V⁻¹ t with
 * V⁻¹ = [[h, θ/2], [-θ/2, h]], h = (θ/2) cot(θ/2) (HalfCotCoefficients). Reads only T[0], T[2],
 * T[3], T[5], and all of them before writing, so `xi` may alias `T`.
 *
 * @param T [in] 9 floats: the transform, contiguous row-major 3 x 3.
 * @param xi [out] 3 floats: ξ = [v_x, v_y, θ]. May alias `T`.
 */
__device__ __forceinline__ void SE2Log(const float *T, float *xi) {
  const float c = T[0], s = T[3], tx = T[2], ty = T[5];  // load first: xi may alias T
  const float theta = atan2f(s, c);
  float h, unused;
  detail::HalfCotCoefficients(theta, &h, &unused);
  xi[0] = h * tx + 0.5f * theta * ty;
  xi[1] = -0.5f * theta * tx + h * ty;
  xi[2] = theta;
}

/**
 * @brief The right Jacobian J_r(ξ) of SE(2) for ξ = [v_x, v_y, θ].
 *
 * Computed as the inverse of SE2RightJacobianInverse: J_r⁻¹ = [[M, m], [0, 1]] gives
 * J_r = [[M⁻¹, -M⁻¹ m], [0, 1]], M = [[c, -θ/2], [θ/2, c]]. Takes the tangent as three scalars,
 * like SE2RightJacobianInverse; for the left one pass -ξ: J_l(ξ) = J_r(-ξ). Valid for |θ| < 2π.
 *
 * @param v_x [in] Tangent component v_x (translation part).
 * @param v_y [in] Tangent component v_y (translation part).
 * @param theta [in] Tangent component θ (rotation angle, radians), |θ| < 2π.
 * @param jacobian [out] 9 floats: J_r(ξ), contiguous row-major 3 x 3, columns [v_x, v_y, θ].
 */
__device__ __forceinline__ void SE2RightJacobian(float v_x, float v_y, float theta,
                                                 float *jacobian) {
  float Ji[9];
  SE2RightJacobianInverse(v_x, v_y, theta, Ji);
  const float c = Ji[0], half_theta = Ji[3];  // M = [[c, -half_theta], [half_theta, c]]
  const float inv = 1.0f / (c * c + half_theta * half_theta);
  const float m00 = c * inv, m01 = half_theta * inv, m10 = -half_theta * inv,
              m11 = c * inv;  // M^{-1}
  jacobian[0] = m00;
  jacobian[1] = m01;
  jacobian[2] = -(m00 * Ji[2] + m01 * Ji[5]);
  jacobian[3] = m10;
  jacobian[4] = m11;
  jacobian[5] = -(m10 * Ji[2] + m11 * Ji[5]);
  jacobian[6] = 0.0f;
  jacobian[7] = 0.0f;
  jacobian[8] = 1.0f;
}

namespace detail {

/**
 * @brief An SE(2) element in compact form: the 4 non-trivial entries of its 3 x 3 storage
 * [[c, -s, x], [s, c, y], [0, 0, 1]].
 *
 * Lives in registers; load it with SE2Load and combine with SE2Compose / SE2Inverse.
 */
struct SE2Element {
  float c;  ///< cos θ of the rotation (storage entry T[0]).
  float s;  ///< sin θ of the rotation (storage entry T[3]).
  float x;  ///< Translation x (storage entry T[2]).
  float y;  ///< Translation y (storage entry T[5]).
};

/**
 * @brief Loads an SE2Element from 3 x 3 storage through the read-only (non-coherent) cache.
 *
 * Use it for transforms in global memory that the kernel does not write.
 *
 * @param T [in] 9 floats: the transform, contiguous row-major 3 x 3, read-only during the kernel
 *        (only T[0], T[2], T[3], T[5] are read).
 * @return The element (c, s, x, y) = (T[0], T[3], T[2], T[5]).
 */
__device__ __forceinline__ SE2Element SE2Load(const float *T) {
  return {LoadReadOnly(T + 0), LoadReadOnly(T + 3), LoadReadOnly(T + 2), LoadReadOnly(T + 5)};
}

/**
 * @brief The product left * right of two SE(2) elements.
 *
 * @param left [in] The left factor.
 * @param right [in] The right factor.
 * @return left * right; the rotation is not re-normalized.
 */
__device__ __forceinline__ SE2Element SE2Compose(const SE2Element &left, const SE2Element &right) {
  return {left.c * right.c - left.s * right.s, left.s * right.c + left.c * right.s,
          left.c * right.x - left.s * right.y + left.x,
          left.s * right.x + left.c * right.y + left.y};
}

/**
 * @brief The inverse of an SE(2) element: (R, t)⁻¹ = (Rᵀ, -Rᵀ t).
 *
 * The compact-form overload of SE2Inverse(const float *T, float *inverse).
 *
 * @param element [in] The element to invert (its (c, s) must have unit length).
 * @return The inverse element.
 */
__device__ __forceinline__ SE2Element SE2Inverse(const SE2Element &element) {
  return {element.c, -element.s, -(element.c * element.x + element.s * element.y),
          element.s * element.x - element.c * element.y};
}

}  // namespace detail

}  // namespace lie
}  // namespace cunlsdx
