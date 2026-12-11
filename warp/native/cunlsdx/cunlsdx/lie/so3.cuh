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
 * @file so3.cuh
 * @brief SO(3): skew matrices, Exp / Log, the left Jacobian and its inverse, and the
 * small 3 x 3 products the other groups build on.
 *
 * Conventions: right perturbation X Exp(δ); matrices row-major; SE(2) tangent
 * [v_x, v_y, θ], SE(3) tangent [φ, ρ] with t = J_l(φ) ρ.
 * Device code only: compiles with NVRTC.
 */

#pragma once

#include "cunlsdx/core/memory.cuh"

namespace cunlsdx {
namespace lie {

namespace detail {

/**
 * @brief The coefficients h = (a/2) cot(a/2) and (1 - h) / a of an angle a, accurate in float32.
 *
 * Building block of the SO(3) and SE(2) inverse Jacobians (J⁻¹ = h I - [φ]ₓ / 2 + ...). The
 * second coefficient cancels catastrophically in its closed form near a = 0, so both use their
 * Taylor series (to a⁸) below |a| = 0.5. Valid for a in (-2π, 2π); h has poles at ±2π.
 *
 * @param angle [in] The angle a in radians, |a| < 2π.
 * @param half_cot [out] h = (a/2) cot(a/2) (1 at a = 0; even in a).
 * @param one_minus_half_cot_over_angle [out] (1 - h) / a (a/12 near 0; odd in a).
 */
__device__ __forceinline__ void HalfCotCoefficients(float angle, float *half_cot,
                                                    float *one_minus_half_cot_over_angle) {
  const float a2 = angle * angle;
  if (fabsf(angle) < 0.5f) {
    const float q =
        1.0f / 12.0f + a2 * (1.0f / 720.0f + a2 * (1.0f / 30240.0f + a2 * (1.0f / 1209600.0f)));
    *half_cot = 1.0f - a2 * q;
    *one_minus_half_cot_over_angle = angle * q;
  } else {
    const float h = 0.5f * angle;
    *half_cot = h * cosf(h) / sinf(h);
    *one_minus_half_cot_over_angle = (1.0f - *half_cot) / angle;
  }
}

/**
 * @brief The skew-symmetric matrix [v]ₓ of a 3-vector, so [v]ₓ a = v × a.
 *
 * Writes all 9 entries of a 3 x 3 block whose rows are `pitch` floats apart, so the block can sit
 * inside a larger row-major matrix. `skew` must not overlap `vector`.
 *
 * @param vector [in] 3 floats v = (v_x, v_y, v_z).
 * @param skew [out] 3 x 3 floats, row-major, rows `pitch` apart:
 *        [[0, -v_z, v_y], [v_z, 0, -v_x], [-v_y, v_x, 0]].
 * @param pitch [in] Distance in floats between consecutive rows of `skew` (3 for a contiguous
 *        3 x 3).
 */
__device__ __forceinline__ void SkewMatrix(const float *vector, float *skew, const size_t pitch) {
  skew[0 * pitch + 0] = 0;
  skew[0 * pitch + 1] = -vector[2];
  skew[0 * pitch + 2] = vector[1];
  skew[1 * pitch + 0] = vector[2];
  skew[1 * pitch + 1] = 0;
  skew[1 * pitch + 2] = -vector[0];
  skew[2 * pitch + 0] = -vector[1];
  skew[2 * pitch + 1] = vector[0];
  skew[2 * pitch + 2] = 0;
}

/**
 * @brief The 3 x 3 matrix k1 I + k2 [φ]ₓ + k3 φ φᵀ, the common form of Exp(φ), J_l(φ) and J_l⁻¹(φ)
 * of SO(3).
 *
 * SO3Exp, SO3LeftJacobian and SO3LeftJacobianInverse call it with their coefficients. Below
 * |φ| = `tol` it writes the first-order form I + k4 [φ]ₓ instead (k1, k2, k3 are then ignored),
 * so callers need not evaluate their coefficients at 0.
 *
 * @param phi [in] 3 floats: the rotation vector φ.
 * @param k1 [in] Coefficient of I.
 * @param k2 [in] Coefficient of [φ]ₓ.
 * @param k3 [in] Coefficient of φ φᵀ.
 * @param k4 [in] Coefficient of [φ]ₓ in the first-order form used below |φ| = `tol`.
 * @param matrix [out] 3 x 3 floats, row-major, rows `pitch` apart. Must not overlap `phi`.
 * @param pitch [in] Distance in floats between consecutive rows of `matrix` (3 if contiguous).
 * @param tol [in] Angle |φ| (radians) below which the first-order form is written.
 */
__device__ __forceinline__ void RodriguesMatrix(const float *phi, float k1, float k2, float k3,
                                                float k4, float *matrix, const size_t pitch,
                                                float tol = 1e-5f) {
  float theta = norm3df(phi[0], phi[1], phi[2]);
  if (theta < tol) {
    matrix[0 * pitch + 0] = 1;
    matrix[0 * pitch + 1] = -k4 * phi[2];
    matrix[0 * pitch + 2] = k4 * phi[1];
    matrix[1 * pitch + 0] = k4 * phi[2];
    matrix[1 * pitch + 1] = 1;
    matrix[1 * pitch + 2] = -k4 * phi[0];
    matrix[2 * pitch + 0] = -k4 * phi[1];
    matrix[2 * pitch + 1] = k4 * phi[0];
    matrix[2 * pitch + 2] = 1;
    return;
  }
  float a = k2 * phi[2];
  float b = k2 * phi[1];
  float c = k2 * phi[0];
  float phi01 = k3 * phi[0] * phi[1];
  float phi02 = k3 * phi[0] * phi[2];
  float phi12 = k3 * phi[1] * phi[2];
  matrix[0 * pitch + 0] = k1 + k3 * phi[0] * phi[0];
  matrix[0 * pitch + 1] = -a + phi01;
  matrix[0 * pitch + 2] = b + phi02;
  matrix[1 * pitch + 0] = a + phi01;
  matrix[1 * pitch + 1] = k1 + k3 * phi[1] * phi[1];
  matrix[1 * pitch + 2] = -c + phi12;
  matrix[2 * pitch + 0] = -b + phi02;
  matrix[2 * pitch + 1] = c + phi12;
  matrix[2 * pitch + 2] = k1 + k3 * phi[2] * phi[2];
}

/**
 * @brief sin θ / θ, (1 - cos θ) / θ² and (θ - sin θ) / θ³, accurate in float32 at every angle.
 *
 * The coefficients of Exp(φ) = I + (sin θ/θ) [φ]ₓ + ((1 - cos θ)/θ²) [φ]ₓ² and of J_l(φ). Below
 * θ = 0.3 all three use their Taylor series (to θ⁴); above, 1 - cos θ is evaluated as
 * 2 sin²(θ/2), so nothing cancels (the direct forms lose all precision near θ = 1e-4).
 *
 * @param theta [in] The rotation angle θ = |φ| >= 0, radians.
 * @param sin_over_theta [out] sin θ / θ (1 at θ = 0).
 * @param one_minus_cos_over_theta2 [out] (1 - cos θ) / θ² (1/2 at θ = 0).
 * @param theta_minus_sin_over_theta3 [out] (θ - sin θ) / θ³ (1/6 at θ = 0).
 */
__device__ __forceinline__ void SO3Coefficients(float theta, float *sin_over_theta,
                                                float *one_minus_cos_over_theta2,
                                                float *theta_minus_sin_over_theta3) {
  const float t2 = theta * theta;
  if (theta < 0.3f) {
    *sin_over_theta = 1.f - t2 / 6.f + t2 * t2 / 120.f;
    *one_minus_cos_over_theta2 = 0.5f - t2 / 24.f + t2 * t2 / 720.f;
    *theta_minus_sin_over_theta3 = 1.f / 6.f - t2 / 120.f + t2 * t2 / 5040.f;
  } else {
    const float h = sinf(0.5f * theta);
    const float s = sinf(theta);
    *sin_over_theta = s / theta;
    *one_minus_cos_over_theta2 = 2.f * h * h / t2;
    *theta_minus_sin_over_theta3 = (theta - s) / (t2 * theta);
  }
}

}  // namespace detail

/**
 * @brief The rotation R = Exp(φ) of a rotation vector (Rodrigues' formula).
 *
 * R = I + (sin θ/θ) [φ]ₓ + ((1 - cos θ)/θ²) [φ]ₓ², θ = |φ|, with the float32-safe
 * coefficients of SO3Coefficients; I + [φ]ₓ below θ = 1e-5. Use it to apply a rotation update
 * R Exp(δ) or to build a rotation from axis-angle.
 *
 * @param phi [in] 3 floats: the rotation vector φ (axis times angle, radians).
 * @param rotation [out] 3 x 3 floats, row-major, rows `pitch` apart. Must not overlap `phi`.
 * @param pitch [in] Distance in floats between consecutive rows of `rotation` (3 for a contiguous
 *        3 x 3, 4 for the rotation block of a 4 x 4 transform).
 */
__device__ __forceinline__ void SO3Exp(const float *phi, float *rotation, const size_t pitch) {
  const float theta = norm3df(phi[0], phi[1], phi[2]);
  float a, b, c;
  detail::SO3Coefficients(theta, &a, &b, &c);
  // I + a [phi]x + b [phi]x² = (1 - b θ²) I + a [phi]x + b phi phi^T
  detail::RodriguesMatrix(phi, 1.f - b * theta * theta, a, b, 1, rotation, pitch);
}

/**
 * @brief The left Jacobian J_l(φ) of SO(3).
 *
 * J_l(φ) = I + ((1 - cos θ)/θ²) [φ]ₓ + ((θ - sin θ)/θ³) [φ]ₓ², θ = |φ|; I + [φ]ₓ / 2 below
 * θ = 1e-5. For the right Jacobian pass -φ: J_r(φ) = J_l(-φ).
 *
 * @param phi [in] 3 floats: the rotation vector φ.
 * @param jacobian [out] 3 x 3 floats, row-major, rows `pitch` apart. Must not overlap `phi`.
 * @param pitch [in] Distance in floats between consecutive rows of `jacobian` (3 if contiguous;
 *        6 for a block of a 6 x 6 matrix).
 */
__device__ __forceinline__ void SO3LeftJacobian(const float *phi, float *jacobian,
                                                const size_t pitch) {
  const float theta = norm3df(phi[0], phi[1], phi[2]);
  float a, b, c;
  detail::SO3Coefficients(theta, &a, &b, &c);
  // I + b [phi]x + c [phi]x² = (1 - c θ²) I + b [phi]x + c phi phi^T, 1 - c θ² = a
  detail::RodriguesMatrix(phi, a, b, c, 0.5, jacobian, pitch);
}

/**
 * @brief The inverse left Jacobian J_l⁻¹(φ) of SO(3).
 *
 * J_l⁻¹(φ) = h I - [φ]ₓ / 2 + k φ φᵀ with h = (θ/2) cot(θ/2), k = (1 - h)/θ², θ = |φ|
 * (HalfCotCoefficients, no cancellation at small angles); I - [φ]ₓ / 2 below θ = 1e-5. Valid for
 * θ < 2π. For the right one pass -φ: J_r⁻¹(φ) = J_l⁻¹(-φ).
 *
 * @param phi [in] 3 floats: the rotation vector φ, |φ| < 2π.
 * @param jacobian_inverse [out] 3 x 3 floats, row-major, rows `pitch` apart. Must not overlap
 *        `phi`.
 * @param pitch [in] Distance in floats between consecutive rows of `jacobian_inverse` (3 if
 *        contiguous).
 */
__device__ __forceinline__ void SO3LeftJacobianInverse(const float *phi, float *jacobian_inverse,
                                                       const size_t pitch) {
  const float theta = norm3df(phi[0], phi[1], phi[2]);
  // I - [phi]x / 2 + k [phi]x², k = (1 - h) / θ² with h = (θ/2) cot(θ/2);
  // HalfCotCoefficients gives h and (1 - h) / θ without cancellation.
  float h, rest;
  detail::HalfCotCoefficients(theta, &h, &rest);
  const float k = theta > 0.f ? rest / theta : 1.f / 12.f;
  detail::RodriguesMatrix(phi, h, -0.5f, k, -0.5, jacobian_inverse, pitch);
}

namespace detail {

/**
 * @brief The two scalar coefficients of J_l⁻¹(φ) = h I - [φ]ₓ / 2 + k φ φᵀ of SO(3).
 *
 * h = (θ/2) cot(θ/2) and k = (1 - h)/θ², θ = |φ| (HalfCotCoefficients, no cancellation at small
 * angles; k = 1/12 at θ = 0). Compute them once per thread, then build single rows with
 * SO3LeftJacobianInverseRow. Both are even in φ, so they serve J_r⁻¹(φ) = J_l⁻¹(-φ) as well.
 *
 * @param phi [in] 3 floats: the rotation vector φ, |φ| < 2π.
 * @param identity_coefficient [out] h, the coefficient of I.
 * @param outer_coefficient [out] k, the coefficient of φ φᵀ.
 */
__device__ __forceinline__ void SO3LeftJacobianInverseCoefficients(const float *phi,
                                                                   float *identity_coefficient,
                                                                   float *outer_coefficient) {
  const float theta = norm3df(phi[0], phi[1], phi[2]);
  float rest;
  HalfCotCoefficients(theta, identity_coefficient, &rest);
  *outer_coefficient = theta > 0.f ? rest / theta : 1.f / 12.f;
}

/**
 * @brief One row of J_l⁻¹(φ) = h I - [φ]ₓ / 2 + k φ φᵀ of SO(3), from its coefficients.
 *
 * Same values as the matrix of SO3LeftJacobianInverse (above θ = 1e-5, where that one switches to
 * its first-order form). For kernels that need one row per thread or rows in registers:
 * `row_index` may be a runtime value, the function uses selects, not a dynamically indexed array.
 * For a row of J_r⁻¹(φ) pass -φ with the same coefficients.
 *
 * @param phi [in] 3 floats: the rotation vector φ.
 * @param identity_coefficient [in] h from SO3LeftJacobianInverseCoefficients.
 * @param outer_coefficient [in] k from SO3LeftJacobianInverseCoefficients.
 * @param row_index [in] Which row to compute, 0..2.
 * @param row [out] 3 floats: row `row_index` of J_l⁻¹(φ).
 */
__device__ __forceinline__ void SO3LeftJacobianInverseRow(const float *phi,
                                                          float identity_coefficient,
                                                          float outer_coefficient, int row_index,
                                                          float *row) {
  const float h = identity_coefficient, k = outer_coefficient;
  const int r = row_index;
  // Row r of [phi]x = [[0, -z, y], [z, 0, -x], [-y, x, 0]], and phi_r.
  const float s0 = r == 0 ? 0.f : (r == 1 ? phi[2] : -phi[1]);
  const float s1 = r == 0 ? -phi[2] : (r == 1 ? 0.f : phi[0]);
  const float s2 = r == 0 ? phi[1] : (r == 1 ? -phi[0] : 0.f);
  const float pr = r == 0 ? phi[0] : (r == 1 ? phi[1] : phi[2]);
  row[0] = (r == 0 ? h : 0.f) - 0.5f * s0 + k * pr * phi[0];
  row[1] = (r == 1 ? h : 0.f) - 0.5f * s1 + k * pr * phi[1];
  row[2] = (r == 2 ? h : 0.f) - 0.5f * s2 + k * pr * phi[2];
}

}  // namespace detail

/**
 * @brief The rotation vector φ = Log(R) of a rotation matrix, accurate at every angle in float32.
 *
 * θ = atan2(|v|, (tr R - 1)/2) with v = vee((R - Rᵀ)/2) = sin θ n, and φ = (θ / sin θ) v (series
 * θ/sin θ ≈ 1 + sin²θ/6 below sin θ = 1e-4). Near a half-turn (cos θ < 0 and sin θ < 1e-3) the
 * axis comes from the symmetric part (R + Rᵀ)/2 - cos θ I = (1 - cos θ) n nᵀ, with its sign taken
 * from v; if that part is zero (R is not a rotation) φ = 0. The result has |φ| <= π. `rotation`
 * should be orthonormal; small drift is tolerated. `phi` must not overlap `rotation` (`phi` is
 * zeroed before R is fully read).
 *
 * @param rotation_matrix [in] 3 x 3 floats, row-major, rows `rotation_pitch` apart: R.
 * @param rotation_pitch [in] Distance in floats between consecutive rows of `rotation_matrix` (3
 *        for a contiguous 3 x 3, 4 for the rotation block of a 4 x 4 transform).
 * @param phi [out] 3 floats: the rotation vector φ (axis times angle, radians).
 */
__device__ __forceinline__ void SO3Log(const float *rotation_matrix, const size_t rotation_pitch,
                                       float *phi) {
  float trace = 0;
#pragma unroll
  for (int i = 0; i < 3; i++) {
    trace += rotation_matrix[i * rotation_pitch + i];
  }
  phi[0] = phi[1] = phi[2] = 0.f;

  // v = vee((R - R^T) / 2) = sin(theta) n. theta = atan2(|v|, cos(theta)) is
  // accurate at every angle in float32; acos((trace - 1) / 2) is not near 0,
  // and cutting off near the identity zeroed residuals up to ~3e-3 rad.
  const float v0 =
      0.5f * (rotation_matrix[2 * rotation_pitch + 1] - rotation_matrix[1 * rotation_pitch + 2]);
  const float v1 =
      0.5f * (rotation_matrix[0 * rotation_pitch + 2] - rotation_matrix[2 * rotation_pitch + 0]);
  const float v2 =
      0.5f * (rotation_matrix[1 * rotation_pitch + 0] - rotation_matrix[0 * rotation_pitch + 1]);
  const float sin_theta = norm3df(v0, v1, v2);
  const float cos_theta = 0.5f * (trace - 1.0f);
  const float theta = atan2f(sin_theta, cos_theta);

  if (cos_theta < 0.f && sin_theta < 1e-3f) {
    // Near pi, sin(theta) ~ 0 and v carries no reliable axis. The symmetric
    // part gives it exactly at any angle: (R + R^T) / 2 - cos(theta) I =
    // (1 - cos(theta)) n n^T. Take the column with the largest diagonal
    // (best conditioned) and fix the sign with v = sin(theta) n.
    const float b00 = rotation_matrix[0] - cos_theta;
    const float b11 = rotation_matrix[rotation_pitch + 1] - cos_theta;
    const float b22 = rotation_matrix[2 * rotation_pitch + 2] - cos_theta;
    int best = 0;
    if (b11 > b00 && b11 >= b22) {
      best = 1;
    }
    if (b22 > b00 && b22 > b11) {
      best = 2;
    }
    auto sym = [&](int r, int c) {
      return 0.5f * (rotation_matrix[r * rotation_pitch + c] +
                     rotation_matrix[c * rotation_pitch + r]) -
             (r == c ? cos_theta : 0.f);
    };
    float n0 = sym(0, best), n1 = sym(1, best), n2 = sym(2, best);
    const float sq = n0 * n0 + n1 * n1 + n2 * n2;
    if (sq > 0.0f) {
      float scale = theta * rsqrtf(sq);
      if (n0 * v0 + n1 * v1 + n2 * v2 < 0.f) {
        scale = -scale;
      }
      phi[0] = n0 * scale;
      phi[1] = n1 * scale;
      phi[2] = n2 * scale;
    }
    return;
  }

  // theta / sin(theta), with its series near 0 (theta ~ sin(theta) there).
  const float k = sin_theta > 1e-4f ? theta / sin_theta : 1.f + sin_theta * sin_theta / 6.f;
  phi[0] = k * v0;
  phi[1] = k * v1;
  phi[2] = k * v2;
}

namespace detail {

/**
 * @brief The 3 x 3 matrix product left * right.
 *
 * All matrices contiguous row-major 3 x 3 (9 floats). `product` must not overlap either input
 * (it is written while they are still read).
 *
 * @param left [in] 9 floats: the left factor.
 * @param right [in] 9 floats: the right factor.
 * @param product [out] 9 floats: left * right.
 */
__device__ __forceinline__ void Mat3Mul(const float *left, const float *right, float *product) {
#pragma unroll
  for (int i = 0; i < 3; i++) {
#pragma unroll
    for (int j = 0; j < 3; j++) {
      product[i * 3 + j] = left[i * 3 + 0] * right[0 * 3 + j] + left[i * 3 + 1] * right[1 * 3 + j] +
                           left[i * 3 + 2] * right[2 * 3 + j];
    }
  }
}

/**
 * @brief accumulator += scale * addend for contiguous row-major 3 x 3 matrices (9 floats).
 *
 * Elementwise, so the two arrays may be the same (then accumulator *= 1 + scale).
 *
 * @param addend [in] 9 floats: the matrix to add.
 * @param scale [in] Its scalar weight.
 * @param accumulator [in,out] 9 floats: the running sum.
 */
__device__ __forceinline__ void Mat3ScaleAdd(const float *addend, float scale, float *accumulator) {
#pragma unroll
  for (int i = 0; i < 9; i++) {
    accumulator[i] += scale * addend[i];
  }
}

/**
 * @brief accumulator += scale * left * right for contiguous row-major 3 x 3 matrices.
 *
 * `accumulator` must not overlap `left` or `right`.
 *
 * @param left [in] 9 floats: the left factor.
 * @param right [in] 9 floats: the right factor.
 * @param scale [in] Scalar weight of the product.
 * @param accumulator [in,out] 9 floats: the running sum.
 */
__device__ __forceinline__ void Mat3MulAdd(const float *left, const float *right, float scale,
                                           float *accumulator) {
#pragma unroll
  for (int i = 0; i < 3; i++) {
#pragma unroll
    for (int j = 0; j < 3; j++) {
      accumulator[i * 3 + j] +=
          scale * (left[i * 3 + 0] * right[0 * 3 + j] + left[i * 3 + 1] * right[1 * 3 + j] +
                   left[i * 3 + 2] * right[2 * 3 + j]);
    }
  }
}

/**
 * @brief The matrix-vector product M v of a 3 x 3 matrix and a 3-vector.
 *
 * The pointers are `__restrict__`: `product` must not overlap the inputs.
 *
 * @param matrix [in] 9 floats: M, contiguous row-major 3 x 3.
 * @param vector [in] 3 floats: v.
 * @param product [out] 3 floats: M v.
 */
__device__ inline void Mat3Vec(const float *__restrict__ matrix, const float *__restrict__ vector,
                               float *__restrict__ product) {
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      s += matrix[r * 3 + k] * vector[k];
    }
    product[r] = s;
  }
}

/**
 * @brief The inverse M⁻¹ of a 3 x 3 matrix, by cofactors.
 *
 * Fails, leaving `inverse` untouched, when |det M| < 1e-12 (an absolute threshold: scale M to
 * order 1 first if its entries are tiny). The pointers are `__restrict__`: `inverse` must not
 * overlap `matrix`.
 *
 * @param matrix [in] 9 floats: M, contiguous row-major 3 x 3.
 * @param inverse [out] 9 floats: M⁻¹, contiguous row-major 3 x 3.
 * @return true if M⁻¹ was written; false if |det M| < 1e-12.
 */
__device__ inline bool Mat3Inverse(const float *__restrict__ matrix, float *__restrict__ inverse) {
  const float *__restrict__ M = matrix;
  float c0 = M[4] * M[8] - M[5] * M[7];
  float c1 = -(M[3] * M[8] - M[5] * M[6]);
  float c2 = M[3] * M[7] - M[4] * M[6];
  float det = M[0] * c0 + M[1] * c1 + M[2] * c2;
  if (fabsf(det) < 1e-12f) {
    return false;
  }
  float inv_det = 1.0f / det;
  inverse[0] = c0 * inv_det;
  inverse[1] = (-(M[1] * M[8] - M[2] * M[7])) * inv_det;
  inverse[2] = (M[1] * M[5] - M[2] * M[4]) * inv_det;
  inverse[3] = c1 * inv_det;
  inverse[4] = (M[0] * M[8] - M[2] * M[6]) * inv_det;
  inverse[5] = (-(M[0] * M[5] - M[2] * M[3])) * inv_det;
  inverse[6] = c2 * inv_det;
  inverse[7] = (-(M[0] * M[7] - M[1] * M[6])) * inv_det;
  inverse[8] = (M[0] * M[4] - M[1] * M[3]) * inv_det;
  return true;
}

}  // namespace detail

}  // namespace lie
}  // namespace cunlsdx
