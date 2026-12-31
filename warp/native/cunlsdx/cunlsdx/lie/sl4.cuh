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
 * @file sl4.cuh
 * @brief SL(4), 4 x 4 matrices with det 1: the sl(4) basis (SL4BasisColumnSupport, kInvSqrt2/6/12),
 * Hat / Vee, Exp / Log, projection onto det = 1, the adjoint columns, and the 4 x 4 helpers they
 * use (product, copy, determinant, inverse by adjugate, matrix exponential, logarithm and square
 * root).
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

namespace detail {

/** 1/√2: scale of the off-diagonal sl(4) basis matrices and of diag(1, -1, 0, 0). */
constexpr float kInvSqrt2 = 0.7071067811865475244f;

}  // namespace detail
namespace detail {

/** 1/√6: scale of the sl(4) basis matrix diag(1, 1, -2, 0). */
constexpr float kInvSqrt6 = 0.4082482904638630164f;

}  // namespace detail
namespace detail {

/** 1/√12: scale of the sl(4) basis matrix diag(1, 1, 1, -3). */
constexpr float kInvSqrt12 = 0.2886751345948128823f;

/**
 * @brief The inverse M⁻¹ of a 4 x 4 matrix, by adjugate / determinant.
 *
 * Every adjugate entry is expressed with the 12 2 x 2 sub-determinants of rows {0, 1} and {2, 3},
 * so no minor is computed twice. Fails, leaving `inverse` untouched, when |det M| < 1e-7 (an
 * absolute threshold, looser than Mat3Inverse's 1e-12 because the 4 x 4 determinant is a sum of
 * more rounded products; SL(4) elements have det 1). `inverse` must not overlap `matrix`.
 *
 * @param matrix [in] 16 floats: M, contiguous row-major 4 x 4.
 * @param inverse [out] 16 floats: M⁻¹, contiguous row-major 4 x 4.
 * @return true if M⁻¹ was written; false if |det M| < 1e-7.
 */
__device__ __forceinline__ bool Mat4Inverse(const float *matrix, float *inverse) {
  const float *M = matrix;
  const float s0 = M[0] * M[5] - M[1] * M[4];
  const float s1 = M[0] * M[6] - M[2] * M[4];
  const float s2 = M[0] * M[7] - M[3] * M[4];
  const float s3 = M[1] * M[6] - M[2] * M[5];
  const float s4 = M[1] * M[7] - M[3] * M[5];
  const float s5 = M[2] * M[7] - M[3] * M[6];

  const float c0 = M[8] * M[13] - M[9] * M[12];
  const float c1 = M[8] * M[14] - M[10] * M[12];
  const float c2 = M[8] * M[15] - M[11] * M[12];
  const float c3 = M[9] * M[14] - M[10] * M[13];
  const float c4 = M[9] * M[15] - M[11] * M[13];
  const float c5 = M[10] * M[15] - M[11] * M[14];

  const float det = s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0;
  if (fabsf(det) < 1e-7f) {
    return false;
  }
  const float d = __frcp_rn(det);  // == 1.0f / det, bitwise

  inverse[0] = d * (M[5] * c5 - M[6] * c4 + M[7] * c3);
  inverse[1] = d * (-M[1] * c5 + M[2] * c4 - M[3] * c3);
  inverse[2] = d * (M[13] * s5 - M[14] * s4 + M[15] * s3);
  inverse[3] = d * (-M[9] * s5 + M[10] * s4 - M[11] * s3);

  inverse[4] = d * (-M[4] * c5 + M[6] * c2 - M[7] * c1);
  inverse[5] = d * (M[0] * c5 - M[2] * c2 + M[3] * c1);
  inverse[6] = d * (-M[12] * s5 + M[14] * s2 - M[15] * s1);
  inverse[7] = d * (M[8] * s5 - M[10] * s2 + M[11] * s1);

  inverse[8] = d * (M[4] * c4 - M[5] * c2 + M[7] * c0);
  inverse[9] = d * (-M[0] * c4 + M[1] * c2 - M[3] * c0);
  inverse[10] = d * (M[12] * s4 - M[13] * s2 + M[15] * s0);
  inverse[11] = d * (-M[8] * s4 + M[9] * s2 - M[11] * s0);

  inverse[12] = d * (-M[4] * c3 + M[5] * c1 - M[6] * c0);
  inverse[13] = d * (M[0] * c3 - M[1] * c1 + M[2] * c0);
  inverse[14] = d * (-M[12] * s3 + M[13] * s1 - M[14] * s0);
  inverse[15] = d * (M[8] * s3 - M[9] * s1 + M[10] * s0);
  return true;
}

/**
 * @brief The nonzero entries of one sl(4) basis matrix E_j, as (flat index, value) pairs.
 *
 * Column j of the 16 x 15 orthonormal matrix that maps a tangent ξ ∈ R¹⁵ to the flattened
 * (row-major) 4 x 4 algebra element: columns 0-5 are (E_ab - E_ba)/√2, 6-11 are (E_ab + E_ba)/√2,
 * both over the pairs (a, b) = (0,1), (0,2), (0,3), (1,2), (1,3), (2,3); 12-14 are the traceless
 * diagonals diag(1,-1,0,0)/√2, diag(1,1,-2,0)/√6, diag(1,1,1,-3)/√12. SL4AdjointColumn uses it to
 * touch only the 2 to 4 nonzeros.
 *
 * @param column [in] Basis index j, 0..14 (any value above 13 is treated as 14).
 * @param flat_indices [out] Up to 4 ints: flat row-major indices (4 row + col) of the nonzeros.
 * @param values [out] Up to 4 floats: the matching values.
 * @return The number of pairs written: 2 (j <= 12), 3 (j = 13) or 4 (j = 14).
 */
__device__ __forceinline__ int SL4BasisColumnSupport(int column, int *flat_indices, float *values) {
  constexpr int kPairs[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
  if (column < 6) {
    const int p = column;
    flat_indices[0] = kPairs[p][0] * 4 + kPairs[p][1];
    values[0] = kInvSqrt2;
    flat_indices[1] = kPairs[p][1] * 4 + kPairs[p][0];
    values[1] = -kInvSqrt2;
    return 2;
  }
  if (column < 12) {
    const int p = column - 6;
    flat_indices[0] = kPairs[p][0] * 4 + kPairs[p][1];
    values[0] = kInvSqrt2;
    flat_indices[1] = kPairs[p][1] * 4 + kPairs[p][0];
    values[1] = kInvSqrt2;
    return 2;
  }
  if (column == 12) {
    flat_indices[0] = 0;
    values[0] = kInvSqrt2;
    flat_indices[1] = 5;
    values[1] = -kInvSqrt2;
    return 2;
  }
  if (column == 13) {
    flat_indices[0] = 0;
    values[0] = kInvSqrt6;
    flat_indices[1] = 5;
    values[1] = kInvSqrt6;
    flat_indices[2] = 10;
    values[2] = -2.f * kInvSqrt6;
    return 3;
  }
  flat_indices[0] = 0;
  values[0] = kInvSqrt12;
  flat_indices[1] = 5;
  values[1] = kInvSqrt12;
  flat_indices[2] = 10;
  values[2] = kInvSqrt12;
  flat_indices[3] = 15;
  values[3] = -3.f * kInvSqrt12;
  return 4;
}

}  // namespace detail

// ============================================================================
// 4×4 Matrix Utilities
// ============================================================================

namespace detail {

/**
 * @brief The 4 x 4 matrix product left * right.
 *
 * All contiguous row-major 4 x 4 (16 floats). The pointers are `__restrict__`: `product` must not
 * overlap either input.
 *
 * @param left [in] 16 floats: the left factor.
 * @param right [in] 16 floats: the right factor.
 * @param product [out] 16 floats: left * right.
 */
__device__ inline void Mat4Mul(const float *__restrict__ left, const float *__restrict__ right,
                               float *__restrict__ product) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        s += left[i * 4 + k] * right[k * 4 + j];
      }
      product[i * 4 + j] = s;
    }
  }
}

/**
 * @brief Copies a 4 x 4 matrix (16 floats).
 *
 * @param source [in] 16 floats to copy.
 * @param destination [out] 16 floats: receives `source`.
 */
__device__ inline void Mat4Copy(const float *source, float *destination) {
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    destination[i] = source[i];
  }
}

/**
 * @brief The mean absolute value of the 16 entries of a 4 x 4 matrix.
 *
 * A cheap proxy for the matrix's size: Mat4Exp halves its argument until this is <= 0.5.
 *
 * @param matrix [in] 16 floats, any layout.
 * @return (1/16) Σ |a_ij|.
 */
__device__ inline float Mat4MeanAbs(const float *matrix) {
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    s += fabsf(matrix[i]);
  }
  return s * 0.0625f;  // 1/16
}

/**
 * @brief Whether a flat row-major index of a 4 x 4 matrix lies on its diagonal.
 *
 * @param flat_index [in] Index 4 row + col, 0..15.
 * @return true if row == col (indices 0, 5, 10, 15).
 */
__device__ __forceinline__ bool Mat4IsDiagonalIndex(int flat_index) {
  return (flat_index & 3) == (flat_index >> 2);
}

/**
 * @brief The Frobenius norm ‖A - I‖_F of a 4 x 4 matrix's distance to the identity.
 *
 * The stopping test of Mat4Log's square-root loop; I is not materialized.
 *
 * @param matrix [in] 16 floats: A, contiguous row-major 4 x 4.
 * @return ‖A - I‖_F.
 */
__device__ inline float Mat4FrobeniusDiffFromIdentity(const float *matrix) {
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    float d = matrix[i] - (Mat4IsDiagonalIndex(i) ? 1.f : 0.f);
    s += d * d;
  }
  return sqrtf(s);
}

}  // namespace detail

// ============================================================================
// 4×4 Determinant and Inverse
//
// Both use the Laplace expansion by 2×2 sub-determinants ("minors") formed
// from the top two rows {0,1} and the bottom two rows {2,3}.
//
// For each pair of column indices (a,b) with a < b in {0,1,2,3}:
//   s_k = M[0,a]*M[1,b] − M[0,b]*M[1,a]   (top rows, 6 values)
//   c_k = M[2,a]*M[3,b] − M[2,b]*M[3,a]   (bottom rows, 6 values)
//
// where k enumerates the 6 column pairs: (0,1),(0,2),(0,3),(1,2),(1,3),(2,3).
//
// The determinant is then:
//   det(M) = s0*c5 − s1*c4 + s2*c3 + s3*c2 − s4*c1 + s5*c0
//
// The inverse uses M^{-1} = adj(M)/det(M), where every adjugate entry can
// be expressed purely in terms of the 12 sub-determinants {s_k, c_k} and
// individual matrix elements.  This avoids redundant products: the original
// cofactor expansion recomputes the same 2×2 minors across multiple entries.
// ============================================================================

namespace detail {

/**
 * @brief The determinant det M of a 4 x 4 matrix.
 *
 * Six 2 x 2 minors of rows 2 and 3, combined by a cofactor expansion along row 0. SL4Project
 * uses it.
 *
 * @param matrix [in] 16 floats: M, contiguous row-major 4 x 4.
 * @return det M.
 */
__device__ inline float Mat4Determinant(const float *matrix) {
  const float *M = matrix;
  // 2×2 sub-determinants from rows 2 and 3.
  float c0 = M[8] * M[13] - M[9] * M[12];    // cols (0,1)
  float c1 = M[8] * M[14] - M[10] * M[12];   // cols (0,2)
  float c2 = M[8] * M[15] - M[11] * M[12];   // cols (0,3)
  float c3 = M[9] * M[14] - M[10] * M[13];   // cols (1,2)
  float c4 = M[9] * M[15] - M[11] * M[13];   // cols (1,3)
  float c5 = M[10] * M[15] - M[11] * M[14];  // cols (2,3)

  // Cofactor expansion along row 0.  Each 3×3 cofactor factors into
  // a dot product of one row-1 element with the c-minors.
  return M[0] * (M[5] * c5 - M[6] * c4 + M[7] * c3) - M[1] * (M[4] * c5 - M[6] * c2 + M[7] * c1) +
         M[2] * (M[4] * c4 - M[5] * c2 + M[7] * c0) - M[3] * (M[4] * c3 - M[5] * c1 + M[6] * c0);
}

}  // namespace detail

// ============================================================================
// SL(4) Lie Algebra: Hat and Vee Maps
//
// Hat:  R^15 → sl(4)  (tangent vector → traceless 4×4 matrix)
// Vee:  sl(4) → R^15  (inverse of Hat)
//
// For each off-diagonal pair (i,j) with i < j (6 pairs), indexed by k:
//   A[i,j] = (1/√2)(xi[k] + xi[k+6])     rotation + shear
//   A[j,i] = (1/√2)(xi[k+6] − xi[k])     shear − rotation
//
// The diagonal is spanned by 3 traceless orthonormal vectors:
//   H₁ = (1/√2) diag(1,−1, 0, 0)
//   H₂ = (1/√6) diag(1, 1,−2, 0)
//   H₃ = (1/√12)diag(1, 1, 1,−3)
// ============================================================================

/**
 * @brief The hat map ξ ∈ R¹⁵ → traceless 4 x 4 matrix A ∈ sl(4), in the orthonormal basis of
 * SL4BasisColumnSupport.
 *
 * For pair k = (i, j), i < j: A[i,j] = (ξ_k + ξ_{k+6})/√2, A[j,i] = (ξ_{k+6} - ξ_k)/√2; the
 * diagonal is ξ_12 diag(1,-1,0,0)/√2 + ξ_13 diag(1,1,-2,0)/√6 + ξ_14 diag(1,1,1,-3)/√12.
 * `algebra` must not overlap `xi`.
 *
 * @param xi [in] 15 floats: the tangent ξ.
 * @param algebra [out] 16 floats: A, contiguous row-major 4 x 4, trace 0.
 */
__device__ inline void SL4Hat(const float *xi, float *algebra) {
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    algebra[i] = 0.f;
  }

  // Off-diagonal entries.  Pair ordering: (0,1),(0,2),(0,3),(1,2),(1,3),(2,3).
  // Upper-triangle flat index:  1,  2,  3,  6,  7, 11
  // Lower-triangle flat index:  4,  8, 12,  9, 13, 14
  constexpr int kUpper[] = {1, 2, 3, 6, 7, 11};
  constexpr int kLower[] = {4, 8, 12, 9, 13, 14};
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    float r = detail::kInvSqrt2 * xi[k];
    float s = detail::kInvSqrt2 * xi[k + 6];
    algebra[kUpper[k]] = r + s;
    algebra[kLower[k]] = s - r;
  }

  // Traceless diagonal: sum of h_i * H_i basis matrices.
  float h1 = detail::kInvSqrt2 * xi[12];
  float h2 = detail::kInvSqrt6 * xi[13];
  float h3 = detail::kInvSqrt12 * xi[14];
  algebra[0] = h1 + h2 + h3;
  algebra[5] = -h1 + h2 + h3;
  algebra[10] = -2.f * h2 + h3;
  algebra[15] = -3.f * h3;
}

/**
 * @brief The vee map sl(4) → R¹⁵, the inverse of SL4Hat.
 *
 * ξ_k = (A[i,j] - A[j,i])/√2, ξ_{k+6} = (A[i,j] + A[j,i])/√2 for pair k = (i, j), and the three
 * diagonal coordinates are the inner products with the diagonal basis matrices. On a matrix with
 * nonzero trace it returns the coordinates of its orthogonal projection onto sl(4) (the trace
 * part is dropped). `xi` must not overlap `algebra`.
 *
 * @param algebra [in] 16 floats: A, contiguous row-major 4 x 4.
 * @param xi [out] 15 floats: the tangent ξ.
 */
__device__ inline void SL4Vee(const float *algebra, float *xi) {
  constexpr int kUpper[] = {1, 2, 3, 6, 7, 11};
  constexpr int kLower[] = {4, 8, 12, 9, 13, 14};
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    float u = algebra[kUpper[k]];
    float l = algebra[kLower[k]];
    xi[k] = detail::kInvSqrt2 * (u - l);
    xi[k + 6] = detail::kInvSqrt2 * (u + l);
  }
  // Invert the diagonal basis: H = [h1 h2 h3] * [H₁; H₂; H₃].
  // xi[12] = ⟨H, H₁⟩ = (1/√2)(A[0,0] − A[1,1])
  // xi[13] = ⟨H, H₂⟩ = (1/√6)(A[0,0] + A[1,1] − 2 A[2,2])
  // xi[14] = ⟨H, H₃⟩ = (1/√12)(A[0,0] + A[1,1] + A[2,2] − 3 A[3,3])
  xi[12] = detail::kInvSqrt2 * (algebra[0] - algebra[5]);
  xi[13] = detail::kInvSqrt6 * (algebra[0] + algebra[5] - 2.f * algebra[10]);
  xi[14] = detail::kInvSqrt12 * (algebra[0] + algebra[5] + algebra[10] - 3.f * algebra[15]);
}

// ============================================================================
// Matrix Exponential and Logarithm
//
// exp(A):
//   Scaling: halve A until its mean |entry| <= 0.5, counting s halvings.
//   Taylor via Horner:  exp(B) = I + B(I + B/2(I + B/3(… + B/N)))
//   Squaring: square the result s times to recover exp(A) = exp(B)^{2^s}.
//
// log(T):
//   Inverse scaling: repeatedly take matrix square root of T until T ≈ I.
//   Series via Horner:  log(I+X) = X · P(X) where
//     P(X) = 1 − X/2 + X²/3 − …  evaluated in Horner form.
//   Scale: multiply by 2^s to compensate the s square-roots.
//
// The Horner form reduces register pressure compared to maintaining separate
// accumulator and power arrays (48 vs 64 floats of live state).
// ============================================================================

namespace detail {

/**
 * @brief The matrix exponential exp(A) of a 4 x 4 matrix, by scaling and squaring.
 *
 * Halves A s times until its mean absolute entry (Mat4MeanAbs) is <= 0.5 (at most 32 halvings),
 * evaluates the order-20 Taylor polynomial in Horner form (about 7 digits, enough for float32),
 * then squares the result s times. `exponential` must not overlap `matrix`.
 *
 * @param matrix [in] 16 floats: A, contiguous row-major 4 x 4.
 * @param exponential [out] 16 floats: exp(A), contiguous row-major 4 x 4.
 */
__device__ inline void Mat4Exp(const float *matrix, float *exponential) {
  float B[16];
  Mat4Copy(matrix, B);
  int s = 0;
  float norm = Mat4MeanAbs(B);
  while (norm > 0.5f && s < 32) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      B[i] *= 0.5f;
    }
    norm *= 0.5f;
    ++s;
  }

  // Horner evaluation of I + B + B²/2! + … + B^N/N!
  //   Q = I + B/N   (innermost term)
  //   for k = N−1 down to 1:  Q ← I + (B*Q)/k
  constexpr int kOrder = 20;
  float Q[16];
  float inv_n = 1.f / static_cast<float>(kOrder);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    Q[i] = inv_n * B[i];
  }
  Q[0] += 1.f;
  Q[5] += 1.f;
  Q[10] += 1.f;
  Q[15] += 1.f;

  for (int k = kOrder - 1; k >= 1; --k) {
    float T[16];
    Mat4Mul(B, Q, T);
    float inv_k = 1.f / static_cast<float>(k);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      Q[i] = inv_k * T[i];
    }
    Q[0] += 1.f;
    Q[5] += 1.f;
    Q[10] += 1.f;
    Q[15] += 1.f;
  }

  // Repeated squaring: exp(A) = exp(B)^{2^s}.
  Mat4Copy(Q, exponential);
  for (int i = 0; i < s; ++i) {
    float T[16];
    Mat4Mul(exponential, exponential, T);
    Mat4Copy(T, exponential);
  }
}

/**
 * @brief The principal square root √A of a 4 x 4 matrix, by the Denman–Beavers iteration.
 *
 * Y_0 = A, Z_0 = I; Y_{k+1} = (Y_k + Z_k⁻¹)/2, Z_{k+1} = (Z_k + Y_k⁻¹)/2, so Y_k → √A and
 * Z_k → √A⁻¹. Converges quadratically when A has no eigenvalues on the closed negative real axis
 * and, unlike the plain Newton iteration X ← (X + A X⁻¹)/2, is stable for non-normal A. Stops when
 * ‖Y_{k+1} - Y_k‖_F < 1e-6 or after 32 iterations (float32 rounding can keep the step above the
 * absolute 1e-6 for large entries; the last iterate is then returned). It fails, writing NaN to
 * `root`, when an iterate is singular (Mat4Inverse fails, |det| < 1e-7) or not finite.
 * `root` must not overlap `matrix`.
 *
 * @param matrix [in] 16 floats: A, contiguous row-major 4 x 4.
 * @param root [out] 16 floats: √A, contiguous row-major 4 x 4; NaN on failure.
 * @return True on success, false on failure.
 */
__device__ inline bool Mat4Sqrt(const float *matrix, float *root) {
  float Y[16], Z[16], Yi[16], Zi[16];
  Mat4Copy(matrix, Y);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    Z[i] = Mat4IsDiagonalIndex(i) ? 1.f : 0.f;
  }
  bool failed = false, converged = false;
  for (int it = 0; it < 32 && !converged; ++it) {
    if (!Mat4Inverse(Y, Yi) || !Mat4Inverse(Z, Zi)) {
      failed = true;
      break;
    }
    float diff_sq = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      float yn = 0.5f * (Y[i] + Zi[i]);
      float d = Y[i] - yn;
      diff_sq += d * d;
      Y[i] = yn;
      Z[i] = 0.5f * (Z[i] + Yi[i]);
    }
    converged = sqrtf(diff_sq) < 1e-6f;
    failed = !isfinite(diff_sq);
    if (failed) {
      break;
    }
  }
  if (failed) {
    const float nan = __int_as_float(0x7fc00000);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      root[i] = nan;
    }
    return false;
  }
  Mat4Copy(Y, root);
  return true;
}

/**
 * @brief The principal matrix logarithm log(T) of a 4 x 4 matrix, by inverse scaling and squaring.
 *
 * Takes square roots (Mat4Sqrt) s times until ‖T - I‖_F <= 0.45, capped at 32 roots, then
 * evaluates log(I + X) = X P(X), P(X) = Σ_{k=0..23} (-1)^k X^k/(k+1), in Horner form and
 * multiplies by 2^s. It fails, writing NaN to `logarithm`, when a square root fails (Mat4Sqrt) or
 * 32 roots do not bring T within 0.45 of I (T far from I, or with eigenvalues on the negative
 * real axis): the series would be evaluated outside its radius. `logarithm` must not overlap
 * `matrix`.
 *
 * @param matrix [in] 16 floats: T, contiguous row-major 4 x 4, no eigenvalues on (-∞, 0].
 * @param logarithm [out] 16 floats: log(T), contiguous row-major 4 x 4; NaN on failure.
 * @return True on success, false on failure.
 */
__device__ inline bool Mat4Log(const float *matrix, float *logarithm) {
  float B[16], P[16];
  Mat4Copy(matrix, B);
  int s = 0;
  bool ok = true;
  while (ok && Mat4FrobeniusDiffFromIdentity(B) > 0.45f) {
    ok = s < 32 && Mat4Sqrt(B, P);
    Mat4Copy(P, B);
    ++s;
  }
  if (!ok) {
    const float nan = __int_as_float(0x7fc00000);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      logarithm[i] = nan;
    }
    return false;
  }

  // B ← B − I  (reuse B as the deviation from identity)
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    if (Mat4IsDiagonalIndex(i)) {
      B[i] -= 1.f;
    }
  }

  // Horner evaluation of P(B) = sum_{k=0}^{N-1} c_k B^k
  //   where c_k = (−1)^k / (k+1).
  //
  // Start with the innermost coefficient:  P = c_{N-1} I
  // Then for k = N−2 down to 0:  P ← c_k I + B * P
  constexpr int kLogOrder = 24;
  float c = ((kLogOrder - 1) % 2 == 0) ? 1.f / static_cast<float>(kLogOrder)
                                       : -1.f / static_cast<float>(kLogOrder);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    P[i] = Mat4IsDiagonalIndex(i) ? c : 0.f;
  }

  float W[16];
  for (int k = kLogOrder - 2; k >= 0; --k) {
    Mat4Mul(B, P, W);
    c = (k % 2 == 0) ? 1.f / static_cast<float>(k + 1) : -1.f / static_cast<float>(k + 1);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      P[i] = W[i] + (Mat4IsDiagonalIndex(i) ? c : 0.f);
    }
  }

  // L = B * P(B), then scale by 2^s.
  Mat4Mul(B, P, logarithm);
  float scale = ldexpf(1.0f, s);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    logarithm[i] *= scale;
  }
  return true;
}

}  // namespace detail

// ============================================================================
// SL(4) Group Operations
// ============================================================================

/**
 * @brief Projects a 4 x 4 matrix onto SL(4) in place: M ← M / det(M)^{1/4}, so det M = 1.
 *
 * Removes the determinant drift of Exp and of composed updates. A no-op (M left unchanged, still
 * not in SL(4)) when det M <= 0 or is not finite: such a matrix has no real positive fourth root
 * of its determinant.
 *
 * @param matrix [in,out] 16 floats: M, contiguous row-major 4 x 4.
 */
__device__ inline void SL4Project(float *matrix) {
  float d = detail::Mat4Determinant(matrix);
  if (!(d > 0.f) || !isfinite(d)) {
    return;
  }
  float sc = powf(d, -0.25f);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    matrix[i] *= sc;
  }
}

/**
 * @brief The SL(4) element T = Exp(ξ) of a tangent ξ ∈ R¹⁵.
 *
 * T = SL4Project(Mat4Exp(SL4Hat(ξ))): the projection removes the float32 drift of det T away
 * from 1. Use it to apply a right update T Exp(δ). `T` must not overlap `xi`.
 *
 * @param xi [in] 15 floats: the tangent ξ in the basis of SL4BasisColumnSupport.
 * @param T [out] 16 floats: Exp(ξ), contiguous row-major 4 x 4, det 1.
 */
__device__ inline void SL4Exp(const float *xi, float *T) {
  float H[16];
  SL4Hat(xi, H);
  detail::Mat4Exp(H, T);
  SL4Project(T);
}

/**
 * @brief The tangent ξ = Log(T) ∈ R¹⁵ of an SL(4) element.
 *
 * ξ = SL4Vee(Mat4Log(T)): the principal logarithm, so T must have no eigenvalues on the negative
 * real axis. When the logarithm fails (Mat4Log) ξ is NaN, so a residual built from it makes the
 * cost non-finite and step control rejects the step. Mat4Log copies T before anything is written,
 * so `xi` may alias `T`.
 *
 * @param T [in] 16 floats: the element, contiguous row-major 4 x 4.
 * @param xi [out] 15 floats: the tangent ξ in the basis of SL4BasisColumnSupport; NaN on failure.
 * @return True on success, false when the logarithm failed.
 */
__device__ inline bool SL4Log(const float *T, float *xi) {
  float L[16];
  const bool ok = detail::Mat4Log(T, L);
  SL4Vee(L, xi);
  return ok;
}

namespace detail {

/**
 * @brief One column of the SL(4) adjoint Ad(T): Vee(T E_j T⁻¹), E_j the j-th basis matrix.
 *
 * Ad(T) maps a right perturbation to a left one: T Exp(δ) = Exp(Ad(T) δ) T. E_j has 2 to 4
 * nonzeros (SL4BasisColumnSupport), so the column costs at most four 4 x 4 outer products. When
 * `basis_index` varies at run time keep T and T⁻¹ in shared or global memory: indexing registers
 * with the basis indices would put them in local memory.
 *
 * @param T [in] 16 floats: the element, contiguous row-major 4 x 4.
 * @param T_inverse [in] 16 floats: T⁻¹, contiguous row-major 4 x 4 (e.g. from Mat4Inverse).
 * @param basis_index [in] j, the column of Ad(T) to compute, 0..14.
 * @param column [out] 15 floats: column j of Ad(T).
 */
__device__ inline void SL4AdjointColumn(const float *T, const float *T_inverse, int basis_index,
                                        float *column) {
  int rows[4];
  float vals[4];
  const int nnz = SL4BasisColumnSupport(basis_index, rows, vals);
  float X[16];
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    X[k] = 0.f;
  }
  for (int e = 0; e < nnz; ++e) {
    const int p = rows[e] >> 2, q = rows[e] & 3;
    const float v = vals[e];
    // X += v T[:, p] T_inverse[q, :]
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float a = v * T[i * 4 + p];
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        X[i * 4 + l] += a * T_inverse[q * 4 + l];
      }
    }
  }
  SL4Vee(X, column);
}

}  // namespace detail

}  // namespace lie
}  // namespace cunlsdx
