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
 * @file prior.cuh
 * @brief Prior factors: residual = Log(Z⁻¹ X) for a group state X and its measured prior mean Z,
 * x - z for a vector. Device code only: compiles with NVRTC.
 *
 * For every kind, <Kind>PriorLinearize(state, measured, residual, jacobian) linearizes one item
 * into caller memory: the residual and its Jacobian J_r⁻¹(residual) (SL(4): the identity) for the
 * right perturbation X Exp(δ). The vector and SO(2) kinds also have <Kind>PriorItem(items, item,
 * measurements, ...), item `item` of a FactorItems batch with one measurement per factor in
 * `measurements`. <Kind>PriorError gives the group error element E = Z⁻¹ X alone.
 *
 * Null outputs: the vector and SO(2) kinds skip either output when it is nullptr; the other Lie
 * kinds always write the residual (it must not be nullptr) and skip a nullptr Jacobian.
 */

#pragma once

#include "cunlsdx/core/items.h"
#include "cunlsdx/lie/lie.cuh"

namespace cunlsdx {
namespace factor {

/**
 * @brief The vector prior of one item: residual = state - measured, Jacobian = I.
 *
 * One call linearizes one item, in any thread mapping; the outputs may live in registers, shared or
 * global memory. For many items, stage `residual` and `jacobian` in shared memory and store a
 * warp's items coalesced (cunlsdx/README.md, Efficiency).
 *
 * @param state [in] `dim` floats: the vector state x.
 * @param measured [in] `dim` floats: the prior mean z.
 * @param dim [in] Vector size (>= 1).
 * @param residual [out] `dim` floats: x - z; or nullptr to skip the residual.
 * @param jacobian [out] dim x dim floats, row-major: the identity; or nullptr to skip it.
 */
__device__ __forceinline__ void VectorPriorLinearize(const float *state, const float *measured,
                                                     int dim, float *residual, float *jacobian) {
  if (residual != nullptr) {
    for (int i = 0; i < dim; i++) residual[i] = state[i] - measured[i];
  }
  if (jacobian != nullptr) {
    for (int i = 0; i < dim; i++) {
      for (int j = 0; j < dim; j++) jacobian[i * dim + j] = i == j ? 1.f : 0.f;
    }
  }
}

/**
 * @brief VectorPriorLinearize for item `item` of a FactorItems batch.
 *
 * One thread per item. Reads the state items.state_pointers[item] and the measurement of factor
 * items.Factor(item); writes items.residuals[dim item, dim (item + 1)) and the dim x dim block at
 * items.jacobians[dim² item]. Either of items.residuals and items.jacobians may be nullptr (that
 * output is skipped).
 *
 * @param items [in] The batch (FactorItems layout, one state per item); its residuals and jacobians
 *        pointers are written through.
 * @param item [in] Item index in [0, items.num_items).
 * @param measurements [in] `dim` floats per factor: the prior means, indexed by items.Factor(item).
 * @param dim [in] Vector size (>= 1).
 */
__device__ __forceinline__ void VectorPriorItem(const FactorItems &items, int item,
                                                const float *measurements, int dim) {
  VectorPriorLinearize(
      items.state_pointers[item], measurements + static_cast<size_t>(items.Factor(item)) * dim, dim,
      items.residuals != nullptr ? items.residuals + dim * item : nullptr,
      items.jacobians != nullptr ? items.jacobians + static_cast<long long>(dim) * dim * item
                                 : nullptr);
}

/**
 * @brief The SO(2) prior of one item: residual = Log(Zᵀ X) = atan2 of the angle difference,
 * Jacobian = 1.
 *
 * One call linearizes one item, in any thread mapping; the outputs may live in registers, shared or
 * global memory. For many items, stage `residual` and `jacobian` in shared memory and store a
 * warp's items coalesced (cunlsdx/README.md, Efficiency). Either output may be nullptr.
 *
 * @param state [in] 4 floats, row-major 2 x 2 rotation [c -s; s c]: the state X (reads entries 0
 *        and 2 only).
 * @param measured [in] 4 floats, row-major 2 x 2 rotation: the prior mean Z (entries 0 and 2).
 * @param residual [out] 1 float: θ_X - θ_Z wrapped to (-π, π]; or nullptr to skip it.
 * @param jacobian [out] 1 float: 1; or nullptr to skip it.
 */
__device__ __forceinline__ void SO2PriorLinearize(const float *state, const float *measured,
                                                  float *residual, float *jacobian) {
  const float c_curr = state[0], s_curr = state[2];
  const float c_tgt = measured[0], s_tgt = measured[2];
  const float c_err = c_tgt * c_curr + s_tgt * s_curr;
  const float s_err = c_tgt * s_curr - s_tgt * c_curr;
  if (residual != nullptr) residual[0] = atan2f(s_err, c_err);
  if (jacobian != nullptr) jacobian[0] = 1.0f;
}

/**
 * @brief SO2PriorLinearize for item `item` of a FactorItems batch.
 *
 * One thread per item. Reads the state items.state_pointers[item] and the measurement of factor
 * items.Factor(item); writes items.residuals[item] and items.jacobians[item]. Either of
 * items.residuals and items.jacobians may be nullptr (that output is skipped).
 *
 * @param items [in] The batch (FactorItems layout, one state per item); its residuals and jacobians
 *        pointers are written through.
 * @param item [in] Item index in [0, items.num_items).
 * @param measurements [in] 4 floats per factor (row-major 2 x 2 rotations), indexed by
 *        items.Factor(item).
 */
__device__ __forceinline__ void SO2PriorItem(const FactorItems &items, int item,
                                             const float *measurements) {
  SO2PriorLinearize(items.state_pointers[item],
                    measurements + static_cast<size_t>(items.Factor(item)) * 4,
                    items.residuals != nullptr ? items.residuals + item : nullptr,
                    items.jacobians != nullptr ? items.jacobians + item : nullptr);
}

/**
 * @brief The SO(3) prior error element E = Zᵀ X (the residual is Log(E)).
 *
 * Building block of SO3PriorLinearize, for callers that take the logarithm themselves. Reads both
 * inputs into registers before writing, so `error` may alias either input.
 *
 * @param state [in] 9 floats, row-major 3 x 3 rotation: the state X.
 * @param measured [in] 9 floats, row-major 3 x 3 rotation: the prior mean Z.
 * @param error [out] 9 floats, row-major 3 x 3: Zᵀ X.
 */
__device__ __forceinline__ void SO3PriorError(const float *state, const float *measured,
                                              float *error) {
  float *__restrict__ out = error;

  // Load both 3x3 matrices into registers
  const float c0 = state[0], c1 = state[1], c2 = state[2];
  const float c3 = state[3], c4 = state[4], c5 = state[5];
  const float c6 = state[6], c7 = state[7], c8 = state[8];

  const float t0 = measured[0], t1 = measured[1], t2 = measured[2];
  const float t3 = measured[3], t4 = measured[4], t5 = measured[5];
  const float t6 = measured[6], t7 = measured[7], t8 = measured[8];

  // R_error = measured^measured * state  (fully unrolled, 27 FMAs)
  out[0] = t0 * c0 + t3 * c3 + t6 * c6;
  out[1] = t0 * c1 + t3 * c4 + t6 * c7;
  out[2] = t0 * c2 + t3 * c5 + t6 * c8;
  out[3] = t1 * c0 + t4 * c3 + t7 * c6;
  out[4] = t1 * c1 + t4 * c4 + t7 * c7;
  out[5] = t1 * c2 + t4 * c5 + t7 * c8;
  out[6] = t2 * c0 + t5 * c3 + t8 * c6;
  out[7] = t2 * c1 + t5 * c4 + t8 * c7;
  out[8] = t2 * c2 + t5 * c5 + t8 * c8;
}

/**
 * @brief The SE(2) prior error element E = Z⁻¹ X (the residual is Log(E)).
 *
 * Building block of SE2PriorLinearize. Reads rows 0 and 1 of X and Z (row 2 is taken as [0 0 1])
 * and writes the full 3 x 3 E, last row [0 0 1].
 *
 * @param state [in] 9 floats, row-major 3 x 3 transform [R t; 0 1]: the state X.
 * @param measured [in] 9 floats, row-major 3 x 3 transform: the prior mean Z.
 * @param error [out] 9 floats, row-major 3 x 3: Z⁻¹ X.
 */
__device__ __forceinline__ void SE2PriorError(const float *state, const float *measured,
                                              float *error) {
  // Issue the state loads before deriving measured^{-1}, so both global reads are in flight.
  const float c00 = state[0], c01 = state[1], c02 = state[2];
  const float c10 = state[3], c11 = state[4], c12 = state[5];
  float I[9];  // T_target^{-1}, derived from the measurement in place
  lie::SE2Inverse(measured, I);
  float *__restrict__ out = error;

  const float i00 = I[0], i01 = I[1], i02 = I[2];
  const float i10 = I[3], i11 = I[4], i12 = I[5];

  out[0] = i00 * c00 + i01 * c10;
  out[1] = i00 * c01 + i01 * c11;
  out[2] = i00 * c02 + i01 * c12 + i02;
  out[3] = i10 * c00 + i11 * c10;
  out[4] = i10 * c01 + i11 * c11;
  out[5] = i10 * c02 + i11 * c12 + i12;
  out[6] = 0.0f;
  out[7] = 0.0f;
  out[8] = 1.0f;
}

/**
 * @brief The SE(3) prior error element E = Z⁻¹ X (the residual is Log(E)).
 *
 * Building block of SE3PriorLinearize. Inputs and output use 16-byte vector loads and stores when
 * 16-byte aligned, scalar ones otherwise. Row 3 of X is not read; E's row 3 is [0 0 0 1].
 *
 * @param state [in] 16 floats, row-major 4 x 4 transform [R t; 0 1]: the state X.
 * @param measured [in] 16 floats, row-major 4 x 4 transform: the prior mean Z.
 * @param error [out] 16 floats, row-major 4 x 4: Z⁻¹ X.
 */
__device__ __forceinline__ void SE3PriorError(const float *state, const float *measured,
                                              float *error) {
  // Load the measurement and the state with vector loads, then derive measured^{-1}
  // from registers.
  float tv[16], cv[16];
  Load16(measured, tv);
  Load16(state, cv);
  const float c00 = cv[0], c01 = cv[1], c02 = cv[2], c03 = cv[3];
  const float c10 = cv[4], c11 = cv[5], c12 = cv[6], c13 = cv[7];
  const float c20 = cv[8], c21 = cv[9], c22 = cv[10], c23 = cv[11];
  float I[16];  // T_target^{-1}, derived from the measurement in place
  lie::SE3Inverse(tv, 4, I);
  float out[16];

  const float i00 = I[0], i01 = I[1], i02 = I[2], i03 = I[3];
  const float i10 = I[4], i11 = I[5], i12 = I[6], i13 = I[7];
  const float i20 = I[8], i21 = I[9], i22 = I[10], i23 = I[11];

  // out = I * state (row-major 3x4 active part; row 3 is [0 0 0 1]).
  out[0] = i00 * c00 + i01 * c10 + i02 * c20;
  out[1] = i00 * c01 + i01 * c11 + i02 * c21;
  out[2] = i00 * c02 + i01 * c12 + i02 * c22;
  out[3] = i00 * c03 + i01 * c13 + i02 * c23 + i03;

  out[4] = i10 * c00 + i11 * c10 + i12 * c20;
  out[5] = i10 * c01 + i11 * c11 + i12 * c21;
  out[6] = i10 * c02 + i11 * c12 + i12 * c22;
  out[7] = i10 * c03 + i11 * c13 + i12 * c23 + i13;

  out[8] = i20 * c00 + i21 * c10 + i22 * c20;
  out[9] = i20 * c01 + i21 * c11 + i22 * c21;
  out[10] = i20 * c02 + i21 * c12 + i22 * c22;
  out[11] = i20 * c03 + i21 * c13 + i22 * c23 + i23;

  out[12] = 0.0f;
  out[13] = 0.0f;
  out[14] = 0.0f;
  out[15] = 1.0f;
  Store16(error, out);
}

/**
 * @brief The Sim(2) prior error element E = Z⁻¹ X (the residual is Log(E)).
 *
 * Building block of Sim2PriorLinearize. Loads Z and X together before inverting Z.
 *
 * @param state [in] 9 floats, row-major 3 x 3 [R t; 0 1/s]: the state X.
 * @param measured [in] 9 floats, row-major 3 x 3 [R t; 0 1/s]: the prior mean Z.
 * @param error [out] 9 floats, row-major 3 x 3: Z⁻¹ X.
 */
__device__ __forceinline__ void Sim2PriorError(const float *state, const float *measured,
                                               float *error) {
  // Load the measurement and the state together, then derive measured^{-1} from
  // registers (LoadsBarrier keeps the compiler from splitting the loads).
  float tv[9];
#pragma unroll
  for (int k = 0; k < 9; ++k) tv[k] = measured[k];
  const float c0 = state[0], c1 = state[1], c2 = state[2];
  const float c3 = state[3], c4 = state[4], c5 = state[5];
  const float c6 = state[6], c7 = state[7], c8 = state[8];
  LoadsBarrier(tv);
  LoadsBarrier<9>({c0, c1, c2, c3, c4, c5, c6, c7, c8});
  float I[9];  // T_target^{-1}, derived from the measurement in place
  lie::Sim2Inverse(tv, I);

  const float i0 = I[0], i1 = I[1], i2 = I[2];
  const float i3 = I[3], i4 = I[4], i5 = I[5];
  const float i6 = I[6], i7 = I[7], i8 = I[8];

  error[0] = i0 * c0 + i1 * c3 + i2 * c6;
  error[1] = i0 * c1 + i1 * c4 + i2 * c7;
  error[2] = i0 * c2 + i1 * c5 + i2 * c8;
  error[3] = i3 * c0 + i4 * c3 + i5 * c6;
  error[4] = i3 * c1 + i4 * c4 + i5 * c7;
  error[5] = i3 * c2 + i4 * c5 + i5 * c8;
  error[6] = i6 * c0 + i7 * c3 + i8 * c6;
  error[7] = i6 * c1 + i7 * c4 + i8 * c7;
  error[8] = i6 * c2 + i7 * c5 + i8 * c8;
}

/**
 * @brief The Sim(3) prior error element E = Z⁻¹ X (the residual is Log(E)).
 *
 * Building block of Sim3PriorLinearize. Inputs and output use 16-byte vector loads and stores when
 * 16-byte aligned, scalar ones otherwise.
 *
 * @param state [in] 16 floats, row-major 4 x 4 [R t; 0 1/s]: the state X.
 * @param measured [in] 16 floats, row-major 4 x 4 [R t; 0 1/s]: the prior mean Z.
 * @param error [out] 16 floats, row-major 4 x 4: Z⁻¹ X.
 */
__device__ __forceinline__ void Sim3PriorError(const float *state, const float *measured,
                                               float *error) {
  // Load the measurement and the state together, then derive measured^{-1} from
  // registers (LoadsBarrier keeps the compiler from splitting the loads).
  float tv[16], cv[16];
  Load16(measured, tv);
  Load16(state, cv);
  LoadsBarrier(tv);
  LoadsBarrier(cv);
  const float c0 = cv[0], c1 = cv[1], c2 = cv[2], c3 = cv[3];
  const float c4 = cv[4], c5 = cv[5], c6 = cv[6], c7 = cv[7];
  const float c8 = cv[8], c9 = cv[9], c10 = cv[10], c11 = cv[11];
  const float c12 = cv[12], c13 = cv[13], c14 = cv[14], c15 = cv[15];
  float I[16];  // T_target^{-1}, derived from the measurement in place
  lie::Sim3Inverse(tv, I);
  float out[16];

  const float i0 = I[0], i1 = I[1], i2 = I[2], i3 = I[3];
  const float i4 = I[4], i5 = I[5], i6 = I[6], i7 = I[7];
  const float i8 = I[8], i9 = I[9], i10 = I[10], i11 = I[11];
  const float i12 = I[12], i13 = I[13], i14 = I[14], i15 = I[15];

  out[0] = i0 * c0 + i1 * c4 + i2 * c8 + i3 * c12;
  out[1] = i0 * c1 + i1 * c5 + i2 * c9 + i3 * c13;
  out[2] = i0 * c2 + i1 * c6 + i2 * c10 + i3 * c14;
  out[3] = i0 * c3 + i1 * c7 + i2 * c11 + i3 * c15;
  out[4] = i4 * c0 + i5 * c4 + i6 * c8 + i7 * c12;
  out[5] = i4 * c1 + i5 * c5 + i6 * c9 + i7 * c13;
  out[6] = i4 * c2 + i5 * c6 + i6 * c10 + i7 * c14;
  out[7] = i4 * c3 + i5 * c7 + i6 * c11 + i7 * c15;
  out[8] = i8 * c0 + i9 * c4 + i10 * c8 + i11 * c12;
  out[9] = i8 * c1 + i9 * c5 + i10 * c9 + i11 * c13;
  out[10] = i8 * c2 + i9 * c6 + i10 * c10 + i11 * c14;
  out[11] = i8 * c3 + i9 * c7 + i10 * c11 + i11 * c15;
  out[12] = i12 * c0 + i13 * c4 + i14 * c8 + i15 * c12;
  out[13] = i12 * c1 + i13 * c5 + i14 * c9 + i15 * c13;
  out[14] = i12 * c2 + i13 * c6 + i14 * c10 + i15 * c14;
  out[15] = i12 * c3 + i13 * c7 + i14 * c11 + i15 * c15;
  Store16(error, out);
}

/**
 * @brief The SL(4) prior error element E = Z⁻¹ X (the residual is Log(E)).
 *
 * Building block of SL4PriorLinearize. A singular Z gives Z⁻¹ = 0, so E = 0. Inputs and output use
 * 16-byte vector loads and stores when 16-byte aligned, scalar ones otherwise.
 *
 * @param state [in] 16 floats, row-major 4 x 4 (det 1): the state X.
 * @param measured [in] 16 floats, row-major 4 x 4 (det 1): the prior mean Z.
 * @param error [out] 16 floats, row-major 4 x 4: Z⁻¹ X (zeros when Z is singular).
 */
__device__ __forceinline__ void SL4PriorError(const float *state, const float *measured,
                                              float *error) {
  // Load the measurement and the state together, then derive measured^{-1} from
  // registers (LoadsBarrier keeps the compiler from splitting the loads).
  float tv[16], cv[16];
  Load16(measured, tv);
  Load16(state, cv);
  LoadsBarrier(tv);
  LoadsBarrier(cv);
  const float c0 = cv[0], c1 = cv[1], c2 = cv[2], c3 = cv[3];
  const float c4 = cv[4], c5 = cv[5], c6 = cv[6], c7 = cv[7];
  const float c8 = cv[8], c9 = cv[9], c10 = cv[10], c11 = cv[11];
  const float c12 = cv[12], c13 = cv[13], c14 = cv[14], c15 = cv[15];
  // T_target^{-1}, derived from the measurement in place (zeros if singular).
  float I[16];
  if (!lie::Mat4Inverse(tv, I)) {
#pragma unroll
    for (int k = 0; k < 16; ++k) I[k] = 0.f;
  }
  float out[16];

  const float i0 = I[0], i1 = I[1], i2 = I[2], i3 = I[3];
  const float i4 = I[4], i5 = I[5], i6 = I[6], i7 = I[7];
  const float i8 = I[8], i9 = I[9], i10 = I[10], i11 = I[11];
  const float i12 = I[12], i13 = I[13], i14 = I[14], i15 = I[15];

  out[0] = i0 * c0 + i1 * c4 + i2 * c8 + i3 * c12;
  out[1] = i0 * c1 + i1 * c5 + i2 * c9 + i3 * c13;
  out[2] = i0 * c2 + i1 * c6 + i2 * c10 + i3 * c14;
  out[3] = i0 * c3 + i1 * c7 + i2 * c11 + i3 * c15;
  out[4] = i4 * c0 + i5 * c4 + i6 * c8 + i7 * c12;
  out[5] = i4 * c1 + i5 * c5 + i6 * c9 + i7 * c13;
  out[6] = i4 * c2 + i5 * c6 + i6 * c10 + i7 * c14;
  out[7] = i4 * c3 + i5 * c7 + i6 * c11 + i7 * c15;
  out[8] = i8 * c0 + i9 * c4 + i10 * c8 + i11 * c12;
  out[9] = i8 * c1 + i9 * c5 + i10 * c9 + i11 * c13;
  out[10] = i8 * c2 + i9 * c6 + i10 * c10 + i11 * c14;
  out[11] = i8 * c3 + i9 * c7 + i10 * c11 + i11 * c15;
  out[12] = i12 * c0 + i13 * c4 + i14 * c8 + i15 * c12;
  out[13] = i12 * c1 + i13 * c5 + i14 * c9 + i15 * c13;
  out[14] = i12 * c2 + i13 * c6 + i14 * c10 + i15 * c14;
  out[15] = i12 * c3 + i13 * c7 + i14 * c11 + i15 * c15;
  Store16(error, out);
}

// ---------------------------------------------------------------------------------------------
// Complete per-item Lie-group priors: residual = Log(Z⁻¹ X) (always written; must not be
// nullptr) and, when `jacobian` is not nullptr, J_r⁻¹(residual) (row-major, tangent x tangent;
// SL(4): the identity), into the caller's memory (registers, shared memory or global).
// ---------------------------------------------------------------------------------------------

/**
 * @brief The SO(3) prior of one item: residual = Log(Zᵀ X) and its Jacobian J_r⁻¹(residual).
 *
 * One call linearizes one item, in any thread mapping; the outputs may live in registers, shared or
 * global memory. For many items, stage `residual` and `jacobian` in shared memory and store a
 * warp's items coalesced (cunlsdx/README.md, Efficiency).
 *
 * @param state [in] 9 floats, row-major 3 x 3 rotation: the state X.
 * @param measured [in] 9 floats, row-major 3 x 3 rotation: the prior mean Z.
 * @param residual [out] 3 floats: φ = Log(Zᵀ X). Always written (not nullptr).
 * @param jacobian [out] 3 x 3 floats, row-major: J_r⁻¹(φ) = ∂φ/∂δ for X Exp(δ); or nullptr to skip
 *        the Jacobian.
 */
__device__ __forceinline__ void SO3PriorLinearize(const float *state, const float *measured,
                                                  float *residual, float *jacobian) {
  float E[9];
  SO3PriorError(state, measured, E);
  lie::SO3Log(E, 3, residual);
  if (jacobian != nullptr) {
    const float nr[3] = {-residual[0], -residual[1], -residual[2]};
    lie::SO3LeftJacobianInverse(nr, jacobian, 3);
  }
}

/**
 * @brief The SE(2) prior of one item: residual = Log(Z⁻¹ X) and its Jacobian J_r⁻¹(residual).
 *
 * One call linearizes one item, in any thread mapping; the outputs may live in registers, shared or
 * global memory. For many items, stage `residual` and `jacobian` in shared memory and store a
 * warp's items coalesced (cunlsdx/README.md, Efficiency).
 *
 * @param state [in] 9 floats, row-major 3 x 3 transform: the state X.
 * @param measured [in] 9 floats, row-major 3 x 3 transform: the prior mean Z.
 * @param residual [out] 3 floats: Log(Z⁻¹ X) = [v_x, v_y, θ]. Always written (not nullptr).
 * @param jacobian [out] 3 x 3 floats, row-major: ∂residual/∂δ for X Exp(δ); or nullptr to skip the
 *        Jacobian.
 */
__device__ __forceinline__ void SE2PriorLinearize(const float *state, const float *measured,
                                                  float *residual, float *jacobian) {
  float E[9];
  SE2PriorError(state, measured, E);
  lie::SE2Log(E, residual);
  if (jacobian != nullptr)
    lie::SE2RightJacobianInverse(residual[0], residual[1], residual[2], jacobian);
}

/**
 * @brief The SE(3) prior of one item: residual = Log(Z⁻¹ X) and its Jacobian J_r⁻¹(residual).
 *
 * One call linearizes one item, in any thread mapping; the outputs may live in registers, shared or
 * global memory. For many items, stage `residual` and `jacobian` in shared memory and store a
 * warp's items coalesced (cunlsdx/README.md, Efficiency). 16-byte aligned states and measurements
 * are read with vector loads.
 *
 * @param state [in] 16 floats, row-major 4 x 4 transform: the state X.
 * @param measured [in] 16 floats, row-major 4 x 4 transform: the prior mean Z.
 * @param residual [out] 6 floats: Log(Z⁻¹ X) = [φ, ρ]. Always written (not nullptr).
 * @param jacobian [out] 6 x 6 floats, row-major: ∂residual/∂δ for X Exp(δ); or nullptr to skip the
 *        Jacobian.
 */
__device__ __forceinline__ void SE3PriorLinearize(const float *state, const float *measured,
                                                  float *residual, float *jacobian) {
  float E[16];
  SE3PriorError(state, measured, E);
  lie::SE3Log(E, 4, residual);
  if (jacobian != nullptr) {
    const float nr[6] = {-residual[0], -residual[1], -residual[2],
                         -residual[3], -residual[4], -residual[5]};
    lie::SE3LeftJacobianInverse(nr, jacobian, 6);
  }
}

/**
 * @brief The Sim(2) prior of one item: residual = Log(Z⁻¹ X) and its Jacobian J_r⁻¹(residual).
 *
 * One call linearizes one item, in any thread mapping; the outputs may live in registers, shared or
 * global memory. For many items, stage `residual` and `jacobian` in shared memory and store a
 * warp's items coalesced (cunlsdx/README.md, Efficiency).
 *
 * @param state [in] 9 floats, row-major 3 x 3 [R t; 0 1/s]: the state X.
 * @param measured [in] 9 floats, row-major 3 x 3 [R t; 0 1/s]: the prior mean Z.
 * @param residual [out] 4 floats: Log(Z⁻¹ X) = [u, θ, λ]. Always written (not nullptr).
 * @param jacobian [out] 4 x 4 floats, row-major: ∂residual/∂δ for X Exp(δ); or nullptr to skip the
 *        Jacobian.
 */
__device__ __forceinline__ void Sim2PriorLinearize(const float *state, const float *measured,
                                                   float *residual, float *jacobian) {
  float E[9];
  Sim2PriorError(state, measured, E);
  lie::Sim2Log(E, residual);
  if (jacobian != nullptr)
    lie::Sim2RightJacobianInverse(residual[0], residual[1], residual[2], residual[3], jacobian);
}

/**
 * @brief The Sim(3) prior of one item: residual = Log(Z⁻¹ X) and its Jacobian J_r⁻¹(residual).
 *
 * One call linearizes one item, in any thread mapping; the outputs may live in registers, shared or
 * global memory. For many items, stage `residual` and `jacobian` in shared memory and store a
 * warp's items coalesced (cunlsdx/README.md, Efficiency). 16-byte aligned states and measurements
 * are read with vector loads.
 *
 * @param state [in] 16 floats, row-major 4 x 4 [R t; 0 1/s]: the state X.
 * @param measured [in] 16 floats, row-major 4 x 4 [R t; 0 1/s]: the prior mean Z.
 * @param residual [out] 7 floats: Log(Z⁻¹ X) = [w, u, λ]. Always written (not nullptr).
 * @param jacobian [out] 7 x 7 floats, row-major: ∂residual/∂δ for X Exp(δ); or nullptr to skip the
 *        Jacobian.
 */
__device__ __forceinline__ void Sim3PriorLinearize(const float *state, const float *measured,
                                                   float *residual, float *jacobian) {
  float E[16];
  Sim3PriorError(state, measured, E);
  lie::Sim3Log(E, residual);
  if (jacobian != nullptr) lie::Sim3RightJacobianInverse(residual, jacobian);
}

/**
 * @brief The SL(4) prior of one item: residual = Log(Z⁻¹ X) and its Jacobian I.
 *
 * One call linearizes one item, in any thread mapping; the outputs may live in registers, shared or
 * global memory. For many items, stage `residual` and `jacobian` in shared memory and store a
 * warp's items coalesced (cunlsdx/README.md, Efficiency). The Jacobian is the 15 x 15 identity, the
 * exact Jacobian at a zero residual (first-order Jacobian at the prior); a singular Z gives E = 0
 * (SL4PriorError).
 *
 * @param state [in] 16 floats, row-major 4 x 4 (det 1): the state X.
 * @param measured [in] 16 floats, row-major 4 x 4 (det 1): the prior mean Z.
 * @param residual [out] 15 floats: Log(Z⁻¹ X). Always written (not nullptr).
 * @param jacobian [out] 15 x 15 floats, row-major: ∂residual/∂δ for X Exp(δ); or nullptr to skip
 *        the Jacobian.
 */
__device__ __forceinline__ void SL4PriorLinearize(const float *state, const float *measured,
                                                  float *residual, float *jacobian) {
  float E[16];
  SL4PriorError(state, measured, E);
  lie::SL4Log(E, residual);
  if (jacobian != nullptr) {
    for (int k = 0; k < 225; ++k) jacobian[k] = (k % 16 == 0) ? 1.f : 0.f;
  }
}

}  // namespace factor
}  // namespace cunlsdx
