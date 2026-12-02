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
 * @file information.cuh
 * @brief Weighting by square-root information matrices. Device code only: compiles with NVRTC.
 *
 * Per vector: y = S x in place, S the row-major m x m square-root information of the item's
 * factor, x the residual of an item or one column of its Jacobian, with a fixed summation order,
 * so an item gives bitwise the same result however many items are evaluated together. Per
 * factor: the closed-form square-root information of the constant-velocity and
 * constant-acceleration motion priors.
 *
 * Vector layout: vector v belongs to item v / vectors_per_item and starts at
 * data[(v / vectors_per_item) * item_stride + (v % vectors_per_item)], element stride
 * element_stride. Residuals: one vector per item, item stride m, element stride 1. Jacobians
 * (m x J row-major per item): one vector per column, item stride m J, element stride J.
 */

#pragma once

#include "cunlsdx/core/items.h"

namespace cunlsdx {
namespace factor {

/**
 * @brief The start of vector `vector_index` in `data` (see the file comment).
 *
 * @param data [in] The residuals or Jacobians being weighted.
 * @param vector_index [in] The vector v, in [0, num_items vectors_per_item).
 * @param vectors_per_item [in] 1 for residuals; the Jacobian column count J for Jacobians.
 * @param item_stride [in] Floats between two items in `data`: m for residuals, m J for Jacobians.
 * @return data + (v / vectors_per_item) item_stride + (v % vectors_per_item).
 */
__device__ __forceinline__ float *SqrtInformationVector(float *data, int vector_index,
                                                        int vectors_per_item, int item_stride) {
  return data + static_cast<size_t>(vector_index / vectors_per_item) * item_stride +
         (vector_index % vectors_per_item);
}

/**
 * @brief Weights one vector in place, y = S x, with x staged in `staging`.
 *
 * One thread per vector. Copies x into `staging` first, so each entry of `data` is read once; fixed
 * summation order (bitwise reproducible).
 *
 * @param items [in] The batch: only its factor map is read (the factor of vector v is
 *        items.Factor(v / vectors_per_item)).
 * @param sqrt_information [in] residual_size² floats per factor: the row-major square-root
 *        information matrices S.
 * @param data [in,out] The residuals or Jacobians being weighted (see the file comment).
 * @param residual_size [in] m: rows of S (the factor's residual size).
 * @param vectors_per_item [in] 1 for residuals; the Jacobian column count J for Jacobians.
 * @param item_stride [in] Floats between two items in `data`: m for residuals, m J for Jacobians.
 * @param element_stride [in] Floats between two elements of a vector: 1 for residuals, J for
 *        Jacobians.
 * @param vector_index [in] The vector v to weight, in [0, num_items vectors_per_item).
 * @param staging [in,out] Scratch for x: residual_size floats, staging_stride apart, owned by this
 *        thread (typically shared memory: staging = block_staging + threadIdx.x).
 * @param staging_stride [in] Floats between consecutive entries of `staging` (typically blockDim.x,
 *        so a warp's accesses are conflict-free).
 */
__device__ __forceinline__ void SqrtInformationStagedVector(const FactorItems &items,
                                                            const float *sqrt_information,
                                                            float *data, int residual_size,
                                                            int vectors_per_item, int item_stride,
                                                            int element_stride, int vector_index,
                                                            float *staging, int staging_stride) {
  const int m = items.Factor(vector_index / vectors_per_item);
  const float *S = sqrt_information + static_cast<size_t>(m) * residual_size * residual_size;
  float *x = SqrtInformationVector(data, vector_index, vectors_per_item, item_stride);

  for (int k = 0; k < residual_size; ++k) {
    staging[k * staging_stride] = x[k * element_stride];
  }
  for (int i = 0; i < residual_size; ++i) {
    float acc = 0.0f;
    for (int k = 0; k < residual_size; ++k) {
      acc += S[i * residual_size + k] * staging[k * staging_stride];
    }
    x[i * element_stride] = acc;
  }
}

/**
 * @brief Weights one vector in place, y = S x, without staging x.
 *
 * For residual sizes too large to stage: reads x and S from `data` and `sqrt_information`, writes y
 * = S x to `scratch`, then copies it back over x. One thread per vector; same summation order as
 * SqrtInformationStagedVector.
 *
 * @param items [in] The batch: only its factor map is read (the factor of vector v is
 *        items.Factor(v / vectors_per_item)).
 * @param sqrt_information [in] residual_size² floats per factor: the row-major square-root
 *        information matrices S.
 * @param data [in,out] The residuals or Jacobians being weighted (see the file comment).
 * @param residual_size [in] m: rows of S (the factor's residual size).
 * @param vectors_per_item [in] 1 for residuals; the Jacobian column count J for Jacobians.
 * @param item_stride [in] Floats between two items in `data`: m for residuals, m J for Jacobians.
 * @param element_stride [in] Floats between two elements of a vector: 1 for residuals, J for
 *        Jacobians.
 * @param vector_index [in] The vector v to weight, in [0, num_items vectors_per_item).
 * @param scratch [out] residual_size floats owned by this thread (for example global memory):
 *        receives y before it is copied over x.
 */
__device__ __forceinline__ void SqrtInformationDirectVector(
    const FactorItems &items, const float *sqrt_information, float *data, int residual_size,
    int vectors_per_item, int item_stride, int element_stride, int vector_index, float *scratch) {
  const int m = items.Factor(vector_index / vectors_per_item);
  const float *S = sqrt_information + static_cast<size_t>(m) * residual_size * residual_size;
  float *x = SqrtInformationVector(data, vector_index, vectors_per_item, item_stride);
  for (int i = 0; i < residual_size; ++i) {
    float acc = 0.0f;
    for (int k = 0; k < residual_size; ++k) {
      acc += S[i * residual_size + k] * x[k * element_stride];
    }
    scratch[i] = acc;
  }
  for (int i = 0; i < residual_size; ++i) {
    x[i * element_stride] = scratch[i];
  }
}

/**
 * @brief The closed-form square-root information of a constant-velocity motion-prior factor
 * `factor`.
 *
 * S = L_M(dt)ᵀ ⊗ diag(1/√qc), with L_M(dt) the lower Cholesky factor of M(dt) = [[12/dt³, -6/dt²],
 * [-6/dt², 4/dt]], so that Sᵀ S = M(dt) ⊗ Qc⁻¹. One thread per factor; writes every entry of the
 * factor's block.
 *
 * @tparam Dim Tangent size of the motion prior's group (e.g. 1, 3 or 6).
 * @param time_steps [in] One dt per factor (> 0).
 * @param qc_diag [in] Dim floats: the diagonal of the process-noise power spectral density Qc (>
 *        0), shared by every factor.
 * @param factor [in] Factor index.
 * @param sqrt_information_out [out] (2 Dim)² floats per factor: the row-major (2 Dim) x (2 Dim)
 *        block of factor `factor` at sqrt_information_out[factor (2 Dim)²].
 */
template <int Dim>
__device__ __forceinline__ void ConstantVelocitySqrtInformationItem(const float *time_steps,
                                                                    const float *qc_diag,
                                                                    int factor,
                                                                    float *sqrt_information_out) {
  constexpr int N = 2 * Dim;
  const float t = time_steps[factor];
  const float inv_sqrt_t = rsqrtf(t);
  const float l11 = 2.0f * 1.7320508f * inv_sqrt_t * inv_sqrt_t * inv_sqrt_t;  // 2*sqrt(3)/t^1.5
  const float l21 = -1.7320508f * inv_sqrt_t;                                  // -sqrt(3)/sqrt(t)
  const float l22 = inv_sqrt_t;                                                // 1/sqrt(t)
  const float lm[2][2] = {{l11, 0.0f}, {l21, l22}};

  float *out = sqrt_information_out + (size_t)factor * N * N;
#pragma unroll
  for (int r = 0; r < N * N; r++) out[r] = 0.0f;

    // M(dt) = lm * lm^T (lm lower-triangular). The weighting needs S with
    // S^T S == M, i.e. S = lm^T (upper-triangular): write lm[p][q] to block
    // position (q, p), not (p, q).
#pragma unroll
  for (int p = 0; p < 2; p++)
#pragma unroll
    for (int q = 0; q < 2; q++) {
      if (lm[p][q] == 0.0f) continue;
      for (int i = 0; i < Dim; i++) {
        const float inv_sqrt_qc = rsqrtf(qc_diag[i]);
        out[(q * Dim + i) * N + (p * Dim + i)] = lm[p][q] * inv_sqrt_qc;
      }
    }
}

/**
 * @brief The closed-form square-root information of a constant-acceleration motion-prior factor
 * `factor`.
 *
 * S = L_M(dt)ᵀ ⊗ diag(1/√qc), with L_M(dt) the lower Cholesky factor of M(dt) = [[720/dt⁵,
 * -360/dt⁴, 60/dt³], [-360/dt⁴, 192/dt³, -36/dt²], [60/dt³, -36/dt², 9/dt]], so that Sᵀ S = M(dt) ⊗
 * Qc⁻¹. One thread per factor; writes every entry of the factor's block.
 *
 * @tparam Dim Tangent size of the motion prior's group (e.g. 1, 3 or 6).
 * @param time_steps [in] One dt per factor (> 0).
 * @param qc_diag [in] Dim floats: the diagonal of the process-noise power spectral density Qc (>
 *        0), shared by every factor.
 * @param factor [in] Factor index.
 * @param sqrt_information_out [out] (3 Dim)² floats per factor: the row-major (3 Dim) x (3 Dim)
 *        block of factor `factor` at sqrt_information_out[factor (3 Dim)²].
 */
template <int Dim>
__device__ __forceinline__ void ConstantAccelerationSqrtInformationItem(
    const float *time_steps, const float *qc_diag, int factor, float *sqrt_information_out) {
  constexpr int N = 3 * Dim;
  const float t = time_steps[factor];
  const float inv_sqrt_t = rsqrtf(t);
  const float t_m1 = inv_sqrt_t * inv_sqrt_t;  // 1/t
  const float t_m1_5 = t_m1 * inv_sqrt_t;      // 1/t^1.5
  const float t_m2_5 = t_m1 * t_m1_5;          // 1/t^2.5
  const float sqrt5 = 2.2360680f;
  const float sqrt3 = 1.7320508f;

  const float l11 = 12.0f * sqrt5 * t_m2_5;
  const float l21 = -6.0f * sqrt5 * t_m1_5;
  const float l22 = 2.0f * sqrt3 * t_m1_5;
  const float l31 = sqrt5 * inv_sqrt_t;
  const float l32 = -sqrt3 * inv_sqrt_t;
  const float l33 = inv_sqrt_t;
  const float lm[3][3] = {{l11, 0.0f, 0.0f}, {l21, l22, 0.0f}, {l31, l32, l33}};

  float *out = sqrt_information_out + (size_t)factor * N * N;
#pragma unroll
  for (int r = 0; r < N * N; r++) out[r] = 0.0f;

    // Same transpose reasoning as the constant-velocity case: write lm[p][q]
    // to block position (q, p).
#pragma unroll
  for (int p = 0; p < 3; p++)
#pragma unroll
    for (int q = 0; q < 3; q++) {
      if (lm[p][q] == 0.0f) continue;
      for (int i = 0; i < Dim; i++) {
        const float inv_sqrt_qc = rsqrtf(qc_diag[i]);
        out[(q * Dim + i) * N + (p * Dim + i)] = lm[p][q] * inv_sqrt_qc;
      }
    }
}

}  // namespace factor
}  // namespace cunlsdx
