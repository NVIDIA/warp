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
 * @file se3.cuh
 * @brief SE(3): inverse, adjoint rows, Exp / Log (Q_left), the left Jacobian and its
 * inverse, and composition of 3 x 4 poses.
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
 * @brief The inverse T⁻¹ = [Rᵀ, -Rᵀ t; 0 1] of an SE(3) transform T = [R t; 0 1].
 *
 * Reads only rows 0..2 of T (its rows `pitch` floats apart, so T may be a block of a larger
 * matrix) and writes a full contiguous 4 x 4 inverse. `inverse` must not overlap `T`.
 *
 * @param T [in] Rows 0..2 of the transform, row-major, rows `pitch` apart (12 floats used).
 * @param pitch [in] Distance in floats between consecutive rows of `T` (4 for a contiguous 4 x 4).
 * @param inverse [out] 16 floats: T⁻¹, contiguous row-major 4 x 4 (row 3 = [0 0 0 1]).
 */
__device__ __forceinline__ void SE3Inverse(const float *T, size_t pitch, float *inverse) {
  const float t1 = T[0 * pitch + 3];
  const float t2 = T[1 * pitch + 3];
  const float t3 = T[2 * pitch + 3];
  // R^T
  inverse[0] = T[0 * pitch + 0];
  inverse[1] = T[1 * pitch + 0];
  inverse[2] = T[2 * pitch + 0];
  inverse[4] = T[0 * pitch + 1];
  inverse[5] = T[1 * pitch + 1];
  inverse[6] = T[2 * pitch + 1];
  inverse[8] = T[0 * pitch + 2];
  inverse[9] = T[1 * pitch + 2];
  inverse[10] = T[2 * pitch + 2];
  inverse[3] = -(inverse[0] * t1 + inverse[1] * t2 + inverse[2] * t3);
  inverse[7] = -(inverse[4] * t1 + inverse[5] * t2 + inverse[6] * t3);
  inverse[11] = -(inverse[8] * t1 + inverse[9] * t2 + inverse[10] * t3);
  inverse[12] = 0.0f;
  inverse[13] = 0.0f;
  inverse[14] = 0.0f;
  inverse[15] = 1.0f;
}

namespace detail {

/**
 * @brief One row of the SE(3) adjoint Ad(T) = [[R, 0], [[t]ₓ R, R]] (tangent ordering [φ, ρ]),
 * from R and t.
 *
 * Ad(T) maps a right perturbation to a left one: T Exp(δ) = Exp(Ad(T) δ) T. The products use an
 * explicit rounding order (a product, then two FMAs), so the bits match
 * SE3AdjointRowFromTransform. Prefer that one when `row` is a runtime value: this one builds a
 * local 3 x 3 array that a runtime index may spill to local memory.
 *
 * @param rotation [in] 9 floats: R, contiguous row-major 3 x 3.
 * @param translation [in] 3 floats: t.
 * @param row [in] Which row of Ad(T) to compute, 0..5 (0..2: φ rows, 3..5: ρ rows).
 * @param adjoint_row [out] 6 floats: row `row` of Ad(T), columns [φ, ρ].
 */
__device__ __forceinline__ void SE3AdjointRow(const float *rotation, const float *translation,
                                              int row, float *adjoint_row) {
  const float *R = rotation;
  const float *t = translation;
  if (row < 3) {
    adjoint_row[0] = R[row * 3 + 0];
    adjoint_row[1] = R[row * 3 + 1];
    adjoint_row[2] = R[row * 3 + 2];
    adjoint_row[3] = 0.0f;
    adjoint_row[4] = 0.0f;
    adjoint_row[5] = 0.0f;
    return;
  }
  const int i = row - 3;
  // Row i of skew(t) = [[0, -t2, t1], [t2, 0, -t0], [-t1, t0, 0]].
  float skew[9];
  skew[0] = 0;
  skew[1] = -t[2];
  skew[2] = t[1];
  skew[3] = t[2];
  skew[4] = 0;
  skew[5] = -t[0];
  skew[6] = -t[1];
  skew[7] = t[0];
  skew[8] = 0;
  // Explicit rounding order (a*b, then two FMAs), so every caller produces the
  // same bits regardless of how the compiler would contract the expression.
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    adjoint_row[j] = __fmaf_rn(
        skew[i * 3 + 2], R[2 * 3 + j],
        __fmaf_rn(skew[i * 3 + 1], R[1 * 3 + j], __fmul_rn(skew[i * 3 + 0], R[0 * 3 + j])));
  }
  adjoint_row[3] = R[i * 3 + 0];
  adjoint_row[4] = R[i * 3 + 1];
  adjoint_row[5] = R[i * 3 + 2];
}

/**
 * @brief One row of the SE(3) adjoint Ad(T) = [[R, 0], [[t]ₓ R, R]], read straight from the
 * transform T.
 *
 * Same values and bits as SE3AdjointRow (identical arithmetic), but reads R and t from T, which
 * may stay in global or shared memory, and builds the skew row with selects: for callers where
 * `row` is a runtime value, nothing spills to local memory.
 *
 * @param T [in] Rows 0..2 of the transform, row-major, rows `pitch` apart (12 floats used).
 * @param pitch [in] Distance in floats between consecutive rows of `T` (4 for a contiguous 4 x 4).
 * @param row [in] Which row of Ad(T) to compute, 0..5 (0..2: φ rows, 3..5: ρ rows).
 * @param adjoint_row [out] 6 floats: row `row` of Ad(T), columns [φ, ρ].
 */
__device__ __forceinline__ void SE3AdjointRowFromTransform(const float *T, size_t pitch, int row,
                                                           float *adjoint_row) {
  if (row < 3) {
    adjoint_row[0] = T[row * pitch + 0];
    adjoint_row[1] = T[row * pitch + 1];
    adjoint_row[2] = T[row * pitch + 2];
    adjoint_row[3] = 0.0f;
    adjoint_row[4] = 0.0f;
    adjoint_row[5] = 0.0f;
    return;
  }
  const int i = row - 3;
  const float t0 = T[0 * pitch + 3], t1 = T[1 * pitch + 3], t2 = T[2 * pitch + 3];
  // Row i of skew(t) = [[0, -t2, t1], [t2, 0, -t0], [-t1, t0, 0]], built with
  // selects so it stays in registers.
  const float k0 = i == 0 ? 0.0f : (i == 1 ? t2 : -t1);
  const float k1 = i == 0 ? -t2 : (i == 1 ? 0.0f : t0);
  const float k2 = i == 0 ? t1 : (i == 1 ? -t0 : 0.0f);
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    adjoint_row[j] =
        __fmaf_rn(k2, T[2 * pitch + j], __fmaf_rn(k1, T[1 * pitch + j], __fmul_rn(k0, T[j])));
  }
  adjoint_row[3] = T[i * pitch + 0];
  adjoint_row[4] = T[i * pitch + 1];
  adjoint_row[5] = T[i * pitch + 2];
}

/**
 * @brief The three scalar coefficients A, B, C of the Q(ξ) block of the SE(3) left Jacobian, for
 * the rotation angle |φ|.
 *
 * A = (θ - sin θ)/θ³, B = (θ²/2 + cos θ - 1)/θ⁴, C = (2θ - 3 sin θ + θ cos θ)/(2θ⁵), θ = |φ|. The
 * closed forms cancel catastrophically in float32 at small angles (B loses ~1e-2 relative at
 * θ = 0.05), so their Taylor series (to θ⁴) are used below θ = 0.3.
 *
 * @param angle [in] θ = |φ| >= 0, the rotation angle (a scalar, not the vector), radians.
 * @param coefficient_a [out] A = (θ - sin θ)/θ³ (1/6 at 0).
 * @param coefficient_b [out] B = (θ²/2 + cos θ - 1)/θ⁴ (1/24 at 0).
 * @param coefficient_c [out] C = (2θ - 3 sin θ + θ cos θ)/(2θ⁵) (1/120 at 0).
 */
__device__ __forceinline__ void SE3LeftJacobianQCoefficients(float angle, float *coefficient_a,
                                                             float *coefficient_b,
                                                             float *coefficient_c) {
  const float phi = angle;
  if (phi < 0.3f) {
    const float p2 = phi * phi, p4 = p2 * p2;
    *coefficient_a = 1.f / 6.f - p2 / 120.f + p4 / 5040.f;
    *coefficient_b = 1.f / 24.f - p2 / 720.f + p4 / 40320.f;
    *coefficient_c = 1.f / 120.f - p2 / 2520.f + p4 / 120960.f;
  } else {
    const float s = sinf(phi), c = cosf(phi);
    const float p2 = phi * phi, p3 = p2 * phi, p4 = p3 * phi, p5 = p4 * phi;
    *coefficient_a = (phi - s) / p3;
    *coefficient_b = (p2 * 0.5f + c - 1.f) / p4;
    *coefficient_c = 0.5f * ((2.f + c) / p4 - 3.f * s / p5);
  }
}

/**
 * @brief The lower-left block Q(ξ) of the SE(3) left Jacobian J_l(ξ), ξ = [φ, ρ].
 *
 * Q = ½ V + A (W V + V W + W V W) + B (W² V + V W² - 3 W V W) + C (W V W² + W² V W) with
 * W = [φ]ₓ, V = [ρ]ₓ and A, B, C from SE3LeftJacobianQCoefficients (series below |φ| = 0.3).
 * SE3LeftJacobian and SE3LeftJacobianInverse build on it. `q_block` must not overlap `xi`.
 *
 * @param xi [in] 6 floats: the tangent ξ = [φ, ρ].
 * @param pitch [in] Distance in floats between consecutive rows of `q_block` (3 if contiguous).
 * @param q_block [out] 3 x 3 floats: Q(ξ), row-major, rows `pitch` apart.
 */
__device__ __forceinline__ void SE3LeftJacobianQ(const float *xi, const size_t pitch,
                                                 float *q_block) {
  float A, B, C;
  SE3LeftJacobianQCoefficients(norm3df(xi[0], xi[1], xi[2]), &A, &B, &C);

  float result[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  float temp[9];
  SkewMatrix(&xi[3], temp, 3);
  Mat3ScaleAdd(temp, 0.5f, result);

  float W[9];
  SkewMatrix(xi, W, 3);

  float VW[9];
  Mat3Mul(temp, W, VW);
  Mat3ScaleAdd(VW, A, result);
  Mat3MulAdd(VW, W, B, result);

  float WV[9];
  Mat3Mul(W, temp, WV);
  Mat3ScaleAdd(WV, A, result);
  Mat3MulAdd(W, WV, B, result);

  Mat3Mul(WV, W, temp);  // WVW
  Mat3ScaleAdd(temp, A - 3.f * B, result);
  Mat3MulAdd(temp, W, C, result);
  Mat3MulAdd(W, temp, C, result);

  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      q_block[i * pitch + j] = result[i * 3 + j];
    }
  }
}

}  // namespace detail

/**
 * @brief The SE(3) transform T = Exp(ξ) of a tangent ξ = [φ, ρ].
 *
 * R = Exp(φ) (SO3Exp), t = J_l(φ) ρ (SO3LeftJacobian). Writes all 4 rows (row 3 = [0 0 0 1]).
 * Use it to apply a right update T Exp(δ). `T` must not overlap `xi`.
 *
 * @param xi [in] 6 floats: the tangent ξ = [φ, ρ] (rotation first).
 * @param T [out] 4 x 4 floats: Exp(ξ), row-major, rows `pitch` apart.
 * @param pitch [in] Distance in floats between consecutive rows of `T` (4 for a contiguous 4 x 4).
 */
__device__ __forceinline__ void SE3Exp(const float *xi, float *T, const size_t pitch) {
  float J[9];
  SO3LeftJacobian(xi, J, 3);
  SO3Exp(xi, T, pitch);
  for (int i = 0; i < 3; ++i) {
    T[i * pitch + 3] = J[i * 3 + 0] * xi[3] + J[i * 3 + 1] * xi[4] + J[i * 3 + 2] * xi[5];
    T[3 * pitch + i] = 0.f;
  }
  T[3 * pitch + 3] = 1.f;
}

/**
 * @brief The tangent ξ = Log(T) = [φ, ρ] of an SE(3) transform.
 *
 * φ = Log(R) (SO3Log: accurate at every angle, half-turns included), ρ = J_l⁻¹(φ) t. Reads only
 * rows 0..2 of T. `xi` must not overlap `T`: SO3Log writes φ before it has read all of R.
 *
 * @param T [in] Rows 0..2 of the transform, row-major, rows `pitch` apart (12 floats used).
 * @param pitch [in] Distance in floats between consecutive rows of `T` (4 for a contiguous 4 x 4).
 * @param xi [out] 6 floats: ξ = [φ, ρ].
 */
__device__ __forceinline__ void SE3Log(const float *T, const size_t pitch, float *xi) {
  SO3Log(T, pitch, xi);
  const float t[3] = {T[0 * pitch + 3], T[1 * pitch + 3], T[2 * pitch + 3]};
  float J_inv[9];
  SO3LeftJacobianInverse(xi, J_inv, 3);
  for (int i = 0; i < 3; ++i) {
    xi[3 + i] = J_inv[i * 3 + 0] * t[0] + J_inv[i * 3 + 1] * t[1] + J_inv[i * 3 + 2] * t[2];
  }
}

/**
 * @brief The left Jacobian J_l(ξ) of SE(3), ξ = [φ, ρ].
 *
 * J_l(ξ) = [[J_l(φ), 0], [Q(ξ), J_l(φ)]] (SO3LeftJacobian, SE3LeftJacobianQ). For the right one
 * pass -ξ: J_r(ξ) = J_l(-ξ). `jacobian` must not overlap `xi`.
 *
 * @param xi [in] 6 floats: the tangent ξ = [φ, ρ].
 * @param jacobian [out] 6 x 6 floats: J_l(ξ), row-major, rows `pitch` apart, rows and columns
 *        ordered [φ, ρ].
 * @param pitch [in] Distance in floats between consecutive rows of `jacobian` (6 if contiguous).
 */
__device__ __forceinline__ void SE3LeftJacobian(const float *xi, float *jacobian,
                                                const size_t pitch) {
  float Jl[9], Q[9];
  SO3LeftJacobian(xi, Jl, 3);
  detail::SE3LeftJacobianQ(xi, 3, Q);
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      jacobian[i * pitch + j] = Jl[i * 3 + j];
      jacobian[i * pitch + 3 + j] = 0.f;
      jacobian[(3 + i) * pitch + j] = Q[i * 3 + j];
      jacobian[(3 + i) * pitch + 3 + j] = Jl[i * 3 + j];
    }
  }
}

/**
 * @brief The inverse left Jacobian J_l⁻¹(ξ) of SE(3), ξ = [φ, ρ].
 *
 * J_l⁻¹(ξ) = [[J_l⁻¹(φ), 0], [-J_l⁻¹(φ) Q(ξ) J_l⁻¹(φ), J_l⁻¹(φ)]] (SO3LeftJacobianInverse,
 * SE3LeftJacobianQ); valid for |φ| < 2π. For the right one pass -ξ: J_r⁻¹(ξ) = J_l⁻¹(-ξ).
 * `jacobian_inverse` must not overlap `xi`.
 *
 * @param xi [in] 6 floats: the tangent ξ = [φ, ρ].
 * @param jacobian_inverse [out] 6 x 6 floats: J_l⁻¹(ξ), row-major, rows `pitch` apart, rows and
 *        columns ordered [φ, ρ].
 * @param pitch [in] Distance in floats between consecutive rows of `jacobian_inverse` (6 if
 *        contiguous).
 */
__device__ __forceinline__ void SE3LeftJacobianInverse(const float *xi, float *jacobian_inverse,
                                                       const size_t pitch) {
  float Ji[9], Q[9], JiQ[9];
  SO3LeftJacobianInverse(xi, Ji, 3);
  detail::SE3LeftJacobianQ(xi, 3, Q);
  detail::Mat3Mul(Ji, Q, JiQ);
  detail::Mat3Mul(JiQ, Ji, Q);
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      jacobian_inverse[i * pitch + j] = Ji[i * 3 + j];
      jacobian_inverse[i * pitch + 3 + j] = 0.f;
      jacobian_inverse[(3 + i) * pitch + j] = -Q[i * 3 + j];
      jacobian_inverse[(3 + i) * pitch + 3 + j] = Ji[i * 3 + j];
    }
  }
}

namespace detail {

/**
 * @brief Copies rows 0..2 (R and t) of an SE(3) transform through the read-only (non-coherent)
 * cache.
 *
 * Use it for transforms in global memory that the kernel does not write; the 12 floats it returns
 * are the input format of SE3Compose and the step defects.
 *
 * @param T [in] The transform, contiguous row-major 4 x 4 (only its first 12 floats are read).
 * @param rows [out] 12 floats: rows 0..2 of T, row-major, pitch 4.
 */
__device__ __forceinline__ void SE3LoadRows(const float *T, float *rows) {
#pragma unroll
  for (int i = 0; i < 12; ++i) {
    rows[i] = LoadReadOnly(T + i);
  }
}

}  // namespace detail

/**
 * @brief The product left * right of two SE(3) poses stored as rows 0..2 of row-major 4 x 4
 * matrices.
 *
 * Row 3 of every operand is the implied [0 0 0 1]: it is neither read nor written, so 12-float
 * buffers suffice. `composed` must not overlap `left` or `right` (it is written while they are
 * still read).
 *
 * @param left [in] 12 floats: rows 0..2 of the left pose, pitch 4.
 * @param right [in] 12 floats: rows 0..2 of the right pose, pitch 4.
 * @param composed [out] 12 floats: rows 0..2 of left * right, pitch 4.
 */
__device__ __forceinline__ void SE3Compose(const float *left, const float *right, float *composed) {
#pragma unroll
  for (int i = 0; i < 3; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      composed[i * 4 + j] = left[i * 4] * right[j] + left[i * 4 + 1] * right[4 + j] +
                            left[i * 4 + 2] * right[8 + j] + (j == 3 ? left[i * 4 + 3] : 0.f);
    }
  }
}

}  // namespace lie
}  // namespace cunlsdx
