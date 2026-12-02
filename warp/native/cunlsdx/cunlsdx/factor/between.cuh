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
 * @file between.cuh
 * @brief Between factors of two states L (left), R (right) and a measured relative element Δ,
 * one convention for every kind: residual = Log(Δ L⁻¹ R) (L⁻¹ = Lᵀ for rotations) for the Lie
 * groups, left - right - Δ for vectors. Both are zero when L = R Δ, i.e. Δ = R⁻¹ L: the left
 * state seen from the right one. Device code only: compiles with NVRTC.
 *
 * For every kind, <Kind>BetweenLinearize(left, right, measured, residual, jacobian) linearizes one
 * item into caller memory: the residual and its Jacobian [∂/∂left | ∂/∂right]. Building blocks:
 * <Kind>BetweenError (the error element E, residual = Log(E)), <Kind>BetweenJacobian (the
 * Jacobian from an already computed residual) and the item forms <Kind>BetweenJacobianItem /
 * VectorBetweenItem (item `item` of a FactorItems batch, one measurement per factor in
 * `measurements`).
 *
 * Layouts: states and measurements row-major (SO(2) 2 x 2, SO(3) 3 x 3, SE(2) and Sim(2) 3 x 3,
 * SE(3), Sim(3) and SL(4) 4 x 4; Sim(n) = [R t; 0 1/s]). Item `item` reads
 * L = state_pointers[2 item], R = state_pointers[2 item + 1]; Jacobian columns [L, R], right
 * perturbation X Exp(δ).
 *
 * Null outputs: the vector kind skips either output when it is nullptr; the Lie kinds always write
 * the residual (it must not be nullptr) and skip a nullptr Jacobian.
 */

#pragma once

#include "cunlsdx/core/items.h"
#include "cunlsdx/lie/lie.cuh"

namespace cunlsdx {
namespace factor {

/**
 * @brief The vector between factor of one item: residual = left - right - measured, Jacobian [I,
 * -I].
 *
 * One call linearizes one item, in any thread mapping; the outputs may live in registers, shared or
 * global memory. For many items, stage `residual` and `jacobian` in shared memory and store a
 * warp's items coalesced (core/memory.cuh, WriteWarpRows). Either output may be nullptr.
 *
 * @param left [in] `dim` floats: the left vector state.
 * @param right [in] `dim` floats: the right vector state.
 * @param measured [in] `dim` floats: the measured difference left - right.
 * @param dim [in] Vector size (>= 1).
 * @param residual [out] `dim` floats: left - right - measured; or nullptr to skip the residual.
 * @param jacobian [out] dim x 2 dim floats, row-major: [I | -I]; or nullptr to skip it.
 */
__device__ __forceinline__ void VectorBetweenLinearize(const float *left, const float *right,
                                                       const float *measured, int dim,
                                                       float *residual, float *jacobian) {
  if (residual != nullptr) {
    for (int i = 0; i < dim; ++i) residual[i] = left[i] - right[i] - measured[i];
  }
  if (jacobian != nullptr) {
    for (int i = 0; i < dim; ++i) {
      for (int c = 0; c < 2 * dim; ++c) {
        jacobian[i * (2 * dim) + c] = c == i ? 1.f : (c == dim + i ? -1.f : 0.f);
      }
    }
  }
}

/**
 * @brief VectorBetweenLinearize for item `item` of a FactorItems batch.
 *
 * One thread per item. Reads the states items.state_pointers[2 item] (left) and [2 item + 1]
 * (right) and the measurement of factor items.Factor(item); writes items.residuals[dim item, dim
 * (item + 1)) and the dim x 2 dim block at items.jacobians[2 dim² item]. Either of items.residuals
 * and items.jacobians may be nullptr (that output is skipped).
 *
 * @param items [in] The batch (FactorItems layout, two states per item); its residuals and
 *        jacobians pointers are written through.
 * @param item [in] Item index in [0, items.num_items).
 * @param measurements [in] `dim` floats per factor, indexed by items.Factor(item).
 * @param dim [in] Vector size (>= 1).
 */
__device__ __forceinline__ void VectorBetweenItem(const FactorItems &items, int item,
                                                  const float *measurements, int dim) {
  VectorBetweenLinearize(
      items.state_pointers[2 * item], items.state_pointers[2 * item + 1],
      measurements + static_cast<size_t>(items.Factor(item)) * dim, dim,
      items.residuals != nullptr ? items.residuals + static_cast<size_t>(item) * dim : nullptr,
      items.jacobians != nullptr ? items.jacobians + static_cast<long long>(item) * dim * 2 * dim
                                 : nullptr);
}

/**
 * @brief The SO(2) between error element E = Δ Lᵀ R (the residual is Log(E)), as for every group.
 *
 * Building block of SO2BetweenLinearize, for callers that take the logarithm themselves.
 *
 * @param left [in] 4 floats, row-major 2 x 2 rotation: the left state L.
 * @param right [in] 4 floats, row-major 2 x 2 rotation: the right state R.
 * @param measured [in] 4 floats, row-major 2 x 2 rotation: the measured relative element Δ.
 * @param error [out] 4 floats, row-major: Δ Lᵀ R. Must not alias the inputs.
 */
__device__ __forceinline__ void SO2BetweenError(const float *left, const float *right,
                                                const float *measured, float *error) {
  // L^T * R  (L is orthogonal 2x2)
  const float l0 = left[0], l1 = left[1], l2 = left[2], l3 = left[3];
  const float r0 = right[0], r1 = right[1], r2 = right[2], r3 = right[3];

  const float m0 = l0 * r0 + l2 * r2;
  const float m1 = l0 * r1 + l2 * r3;
  const float m2 = l1 * r0 + l3 * r2;
  const float m3 = l1 * r1 + l3 * r3;

  // Delta * (L^T*R)
  const float d0 = measured[0], d1 = measured[1], d2 = measured[2], d3 = measured[3];
  error[0] = d0 * m0 + d1 * m2;
  error[1] = d0 * m1 + d1 * m3;
  error[2] = d2 * m0 + d3 * m2;
  error[3] = d2 * m1 + d3 * m3;
}

/**
 * @brief The SO(2) between Jacobian [-1, 1] of item `item`.
 *
 * SO(2) is abelian, so J_l⁻¹ = J_r⁻¹ = Ad(Δ) = 1 and the Jacobian does not depend on the residual
 * or the measurement. One thread per item.
 *
 * @param jacobians [out] 2 floats per item: writes jacobians[2 item] = -1, jacobians[2 item + 1] =
 *        1.
 * @param item [in] Item index.
 */
__device__ __forceinline__ void SO2BetweenJacobianItem(float *jacobians, int item) {
  float *J = jacobians + static_cast<size_t>(item) * 2;
  J[0] = -1.f;
  J[1] = 1.f;
}

/**
 * @brief The SO(3) between error element E = Δ Lᵀ R (the residual is Log(E)), as for every group:
 * the rotation part of the SE(3) between error.
 *
 * Building block of SO3BetweenLinearize, for callers that take the logarithm themselves. Fully
 * unrolled, 54 FMAs.
 *
 * @param left [in] 9 floats, row-major 3 x 3 rotation: the left state L.
 * @param right [in] 9 floats, row-major 3 x 3 rotation: the right state R.
 * @param measured [in] 9 floats, row-major 3 x 3 rotation: the measured relative element Δ.
 * @param error [out] 9 floats, row-major: Δ Lᵀ R. Must not alias the inputs.
 */
__device__ __forceinline__ void SO3BetweenError(const float *left, const float *right,
                                                const float *measured, float *error) {
  const float l0 = left[0], l1 = left[1], l2 = left[2];
  const float l3 = left[3], l4 = left[4], l5 = left[5];
  const float l6 = left[6], l7 = left[7], l8 = left[8];

  const float r0 = right[0], r1 = right[1], r2 = right[2];
  const float r3 = right[3], r4 = right[4], r5 = right[5];
  const float r6 = right[6], r7 = right[7], r8 = right[8];

  // temp = L^T * R  (27 FMAs, all in registers)
  const float m0 = l0 * r0 + l3 * r3 + l6 * r6;
  const float m1 = l0 * r1 + l3 * r4 + l6 * r7;
  const float m2 = l0 * r2 + l3 * r5 + l6 * r8;
  const float m3 = l1 * r0 + l4 * r3 + l7 * r6;
  const float m4 = l1 * r1 + l4 * r4 + l7 * r7;
  const float m5 = l1 * r2 + l4 * r5 + l7 * r8;
  const float m6 = l2 * r0 + l5 * r3 + l8 * r6;
  const float m7 = l2 * r1 + l5 * r4 + l8 * r7;
  const float m8 = l2 * r2 + l5 * r5 + l8 * r8;

  const float d0 = measured[0], d1 = measured[1], d2 = measured[2];
  const float d3 = measured[3], d4 = measured[4], d5 = measured[5];
  const float d6 = measured[6], d7 = measured[7], d8 = measured[8];

  // error = D * temp  (27 FMAs)
  error[0] = d0 * m0 + d1 * m3 + d2 * m6;
  error[1] = d0 * m1 + d1 * m4 + d2 * m7;
  error[2] = d0 * m2 + d1 * m5 + d2 * m8;
  error[3] = d3 * m0 + d4 * m3 + d5 * m6;
  error[4] = d3 * m1 + d4 * m4 + d5 * m7;
  error[5] = d3 * m2 + d4 * m5 + d5 * m8;
  error[6] = d6 * m0 + d7 * m3 + d8 * m6;
  error[7] = d6 * m1 + d7 * m4 + d8 * m7;
  error[8] = d6 * m2 + d7 * m5 + d8 * m8;
}

/**
 * @brief The SO(3) between Jacobian [-J_l⁻¹(r) Δ | J_r⁻¹(r)], from an already computed residual
 * r = Log(Δ Lᵀ R).
 *
 * Building block of SO3BetweenLinearize. Right perturbation: L Exp(ε) turns E = Δ Lᵀ R into
 * Exp(-Δ ε) E (the perturbation passes through Δ: Ad(Δ) = Δ), and R Exp(ε) turns it into E Exp(ε).
 * The same structure as the SE(3) between Jacobian. One thread per item.
 *
 * @param residual [in] 3 floats: r = Log(Δ Lᵀ R).
 * @param measured [in] 9 floats, row-major 3 x 3 rotation: the measured relative rotation Δ.
 * @param jacobian [out] 3 x 6 floats, row-major, columns [∂/∂left | ∂/∂right].
 */
__device__ __forceinline__ void SO3BetweenJacobian(const float *residual, const float *measured,
                                                   float *jacobian) {
  float phi[3] = {residual[0], residual[1], residual[2]};

  // Left block: -J_l⁻¹(φ) Δ
  float jl[9], h, k;
  lie::SO3LeftJacobianInverseCoefficients(phi, &h, &k);
#pragma unroll
  for (int row = 0; row < 3; ++row) {
    lie::SO3LeftJacobianInverseRow(phi, h, k, row, &jl[row * 3]);
  }
#pragma unroll
  for (int row = 0; row < 3; ++row) {
    const float a0 = jl[row * 3 + 0], a1 = jl[row * 3 + 1], a2 = jl[row * 3 + 2];
    jacobian[row * 6 + 0] = -(a0 * measured[0] + a1 * measured[3] + a2 * measured[6]);
    jacobian[row * 6 + 1] = -(a0 * measured[1] + a1 * measured[4] + a2 * measured[7]);
    jacobian[row * 6 + 2] = -(a0 * measured[2] + a1 * measured[5] + a2 * measured[8]);
  }

  // Right block: J_r⁻¹(φ) = J_l⁻¹(-φ)
  const float neg_phi[3] = {-phi[0], -phi[1], -phi[2]};
  // Equal to the coefficients of φ (even in φ); recomputed so h, k need not stay live across
  // the left block (fewer registers).
  lie::SO3LeftJacobianInverseCoefficients(neg_phi, &h, &k);
#pragma unroll
  for (int row = 0; row < 3; ++row) {
    lie::SO3LeftJacobianInverseRow(neg_phi, h, k, row, &jacobian[row * 6 + 3]);
  }
}

/**
 * @brief SO3BetweenJacobian for item `item` of a FactorItems batch.
 *
 * One thread per item. Reads residuals[3 item, 3 (item + 1)) and the measurement of factor
 * items.Factor(item); writes the 3 x 6 block at jacobians[18 item].
 *
 * @param items [in] The batch (FactorItems layout): only its factor map is read.
 * @param item [in] Item index in [0, items.num_items).
 * @param residuals [in] 3 floats per item: the residuals already computed for this batch.
 * @param measurements [in] 9 floats per factor (row-major), indexed by items.Factor(item).
 * @param jacobians [out] 18 floats per item: the row-major Jacobian blocks.
 */
__device__ __forceinline__ void SO3BetweenJacobianItem(const FactorItems &items, int item,
                                                       const float *residuals,
                                                       const float *measurements,
                                                       float *jacobians) {
  SO3BetweenJacobian(residuals + static_cast<size_t>(item) * 3,
                     measurements + static_cast<size_t>(items.Factor(item)) * 9,
                     jacobians + static_cast<size_t>(item) * 18);
}

/**
 * @brief The SE(2) between error element E = Δ L⁻¹ R (the residual is Log(E)).
 *
 * Building block of SE2BetweenLinearize, for callers that take the logarithm themselves. Reads rows
 * 0 and 1 of the inputs; E's last row is [0 0 1].
 *
 * @param left [in] 9 floats, row-major 3 x 3 transform: the left state L.
 * @param right [in] 9 floats, row-major 3 x 3 transform: the right state R.
 * @param measured [in] 9 floats, row-major 3 x 3 transform: the measured relative element Δ.
 * @param error [out] 9 floats, row-major: Δ L⁻¹ R. Must not alias the inputs.
 */
__device__ __forceinline__ void SE2BetweenError(const float *left, const float *right,
                                                const float *measured, float *error) {
  // L: [[c,-s,tx],[s,c,ty],[0,0,1]]
  const float lc = left[0], ls = left[3], ltx = left[2], lty = left[5];

  // L_inv: [[c,s,-c*tx-s*ty],[-s,c,s*tx-c*ty],[0,0,1]]
  const float i02 = -(lc * ltx + ls * lty);
  const float i12 = ls * ltx - lc * lty;

  // R active part
  const float r00 = right[0], r01 = right[1], r02 = right[2];
  const float r10 = right[3], r11 = right[4], r12 = right[5];

  // temp = L_inv * R (3x3, last row [0 0 1])
  const float t00 = lc * r00 + ls * r10;
  const float t01 = lc * r01 + ls * r11;
  const float t02 = lc * r02 + ls * r12 + i02;
  const float t10 = -ls * r00 + lc * r10;
  const float t11 = -ls * r01 + lc * r11;
  const float t12 = -ls * r02 + lc * r12 + i12;

  // error = D * temp (row-major)
  const float d00 = measured[0], d01 = measured[1], d02 = measured[2];
  const float d10 = measured[3], d11 = measured[4], d12 = measured[5];
  error[0] = d00 * t00 + d01 * t10;
  error[1] = d00 * t01 + d01 * t11;
  error[2] = d00 * t02 + d01 * t12 + d02;
  error[3] = d10 * t00 + d11 * t10;
  error[4] = d10 * t01 + d11 * t11;
  error[5] = d10 * t02 + d11 * t12 + d12;
  error[6] = 0.0f;
  error[7] = 0.0f;
  error[8] = 1.0f;
}

/**
 * @brief The SE(2) between Jacobian [-J_l⁻¹(r) Ad(Δ) | J_r⁻¹(r)], from an already computed
 * residual.
 *
 * Building block of SE2BetweenLinearize: call it after Log(E) when the residual is already known
 * (for example from a residual-only pass). One thread per item. Ad([[c,-s,t_x],[s,c,t_y],[0,0,1]])
 * = [[c,-s,t_y],[s,c,-t_x],[0,0,1]]; J_l⁻¹(ξ) = J_r⁻¹(-ξ).
 *
 * @param residual [in] 3 floats: the item's residual r = Log(E) = [v_x, v_y, θ].
 * @param measured [in] 9 floats, row-major 3 x 3 transform: the measured relative element Δ.
 * @param jacobian [out] 3 x 6 floats, row-major, columns [∂/∂left | ∂/∂right].
 */
__device__ __forceinline__ void SE2BetweenJacobian(const float *residual, const float *measured,
                                                   float *jacobian) {
  float v1 = residual[0], v2 = residual[1], alpha = residual[2];

  // Read Delta transform: [[c,-s,tx],[s,c,ty],[0,0,1]] (row-major)
  float dc = measured[0], ds = measured[3], dtx = measured[2], dty = measured[5];

  // J_r^{-1}(r) and J_l^{-1}(r) = J_r^{-1}(-r)
  float Jl[9], Jr[9];
  lie::SE2RightJacobianInverse(v1, v2, alpha, Jr);
  lie::SE2RightJacobianInverse(-v1, -v2, -alpha, Jl);

  // H_left = -J_l^{-1} * Ad(Delta)
  // Ad(Delta) = [[dc, -ds, dty], [ds, dc, -dtx], [0, 0, 1]]

#pragma unroll
  for (int i = 0; i < 3; ++i) {
    float a = Jl[i * 3 + 0];
    float b = Jl[i * 3 + 1];
    float c = Jl[i * 3 + 2];
    jacobian[i * 6 + 0] = -(a * dc + b * ds);
    jacobian[i * 6 + 1] = -(a * (-ds) + b * dc);
    jacobian[i * 6 + 2] = -(a * dty + b * (-dtx) + c);
  }

  // H_right = J_r^{-1}(r)
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    jacobian[i * 6 + 3] = Jr[i * 3 + 0];
    jacobian[i * 6 + 4] = Jr[i * 3 + 1];
    jacobian[i * 6 + 5] = Jr[i * 3 + 2];
  }
}

/**
 * @brief SE2BetweenJacobian for item `item` of a FactorItems batch.
 *
 * One thread per item. Reads residuals[3 item, 3 (item + 1)) and the measurement of factor
 * items.Factor(item); writes the 3 x 6 block at jacobians[18 item].
 *
 * @param items [in] The batch (FactorItems layout): only its factor map is read.
 * @param item [in] Item index in [0, items.num_items).
 * @param residuals [in] 3 floats per item: the residuals already computed for this batch.
 * @param measurements [in] 9 floats per factor (row-major), indexed by items.Factor(item).
 * @param jacobians [out] 18 floats per item: the row-major Jacobian blocks.
 */
__device__ __forceinline__ void SE2BetweenJacobianItem(const FactorItems &items, int item,
                                                       const float *residuals,
                                                       const float *measurements,
                                                       float *jacobians) {
  SE2BetweenJacobian(residuals + static_cast<size_t>(item) * 3,
                     measurements + static_cast<size_t>(items.Factor(item)) * 9,
                     jacobians + static_cast<size_t>(item) * 18);
}

/**
 * @brief The SE(3) between error element E = Δ L⁻¹ R (the residual is Log(E)).
 *
 * Building block of SE3BetweenLinearize, for callers that take the logarithm themselves. Uses the
 * SE(3) structure (~78 FMAs instead of 128): row 3 of the inputs is not read; E's row 3 is [0 0 0
 * 1].
 *
 * @param left [in] 16 floats, row-major 4 x 4 transform: the left state L.
 * @param right [in] 16 floats, row-major 4 x 4 transform: the right state R.
 * @param measured [in] 16 floats, row-major 4 x 4 transform: the measured relative element Δ.
 * @param error [out] 16 floats, row-major: Δ L⁻¹ R. Must not alias the inputs.
 */
__device__ __forceinline__ void SE3BetweenError(const float *left, const float *right,
                                                const float *measured, float *error) {
  // Load L rotation (3x3) and translation (3x1)
  const float l00 = left[0], l01 = left[1], l02 = left[2], l03 = left[3];
  const float l10 = left[4], l11 = left[5], l12 = left[6], l13 = left[7];
  const float l20 = left[8], l21 = left[9], l22 = left[10], l23 = left[11];

  // L_inv rotation = L_rot^T (transpose), L_inv translation = -L_rot^T * L_t
  // i00 = l00, i01 = l10, i02 = l20  (transposed)
  // i10 = l01, i11 = l11, i12 = l21
  // i20 = l02, i21 = l12, i22 = l22
  const float i03 = -(l00 * l03 + l10 * l13 + l20 * l23);
  const float i13 = -(l01 * l03 + l11 * l13 + l21 * l23);
  const float i23 = -(l02 * l03 + l12 * l13 + l22 * l23);

  // Load R (3x4 active part)
  const float r00 = right[0], r01 = right[1], r02 = right[2], r03 = right[3];
  const float r10 = right[4], r11 = right[5], r12 = right[6], r13 = right[7];
  const float r20 = right[8], r21 = right[9], r22 = right[10], r23 = right[11];

  // temp = L_inv * R  (only compute 3x4 active part; row 3 = [0 0 0 1])
  // Using transposed L indices directly
  const float t00 = l00 * r00 + l10 * r10 + l20 * r20;
  const float t01 = l00 * r01 + l10 * r11 + l20 * r21;
  const float t02 = l00 * r02 + l10 * r12 + l20 * r22;
  const float t03 = l00 * r03 + l10 * r13 + l20 * r23 + i03;

  const float t10 = l01 * r00 + l11 * r10 + l21 * r20;
  const float t11 = l01 * r01 + l11 * r11 + l21 * r21;
  const float t12 = l01 * r02 + l11 * r12 + l21 * r22;
  const float t13 = l01 * r03 + l11 * r13 + l21 * r23 + i13;

  const float t20 = l02 * r00 + l12 * r10 + l22 * r20;
  const float t21 = l02 * r01 + l12 * r11 + l22 * r21;
  const float t22 = l02 * r02 + l12 * r12 + l22 * r22;
  const float t23 = l02 * r03 + l12 * r13 + l22 * r23 + i23;

  // Load D (3x4 active part)
  const float d00 = measured[0], d01 = measured[1], d02 = measured[2], d03 = measured[3];
  const float d10 = measured[4], d11 = measured[5], d12 = measured[6], d13 = measured[7];
  const float d20 = measured[8], d21 = measured[9], d22 = measured[10], d23 = measured[11];

  // error = D * temp  (only compute 3x4 active part; row 3 = [0 0 0 1])
  error[0] = d00 * t00 + d01 * t10 + d02 * t20;
  error[1] = d00 * t01 + d01 * t11 + d02 * t21;
  error[2] = d00 * t02 + d01 * t12 + d02 * t22;
  error[3] = d00 * t03 + d01 * t13 + d02 * t23 + d03;

  error[4] = d10 * t00 + d11 * t10 + d12 * t20;
  error[5] = d10 * t01 + d11 * t11 + d12 * t21;
  error[6] = d10 * t02 + d11 * t12 + d12 * t22;
  error[7] = d10 * t03 + d11 * t13 + d12 * t23 + d13;

  error[8] = d20 * t00 + d21 * t10 + d22 * t20;
  error[9] = d20 * t01 + d21 * t11 + d22 * t21;
  error[10] = d20 * t02 + d21 * t12 + d22 * t22;
  error[11] = d20 * t03 + d21 * t13 + d22 * t23 + d23;

  error[12] = 0.0f;
  error[13] = 0.0f;
  error[14] = 0.0f;
  error[15] = 1.0f;
}

/**
 * @brief The Sim(2) between error element E = Δ L⁻¹ R (the residual is Log(E)).
 *
 * Building block of Sim2BetweenLinearize, for callers that take the logarithm themselves. L is
 * inverted in registers (lie::Sim2Inverse); fully unrolled.
 *
 * @param left [in] 9 floats, row-major 3 x 3 [R t; 0 1/s]: the left state L.
 * @param right [in] 9 floats, row-major 3 x 3 [R t; 0 1/s]: the right state R.
 * @param measured [in] 9 floats, row-major 3 x 3 [R t; 0 1/s]: the measured relative element Δ.
 * @param error [out] 9 floats, row-major: Δ L⁻¹ R. Must not alias the inputs.
 */
__device__ __forceinline__ void Sim2BetweenError(const float *left, const float *right,
                                                 const float *measured, float *error) {
  float I[9];  // L^{-1}
  lie::Sim2Inverse(left, I);

  const float i0 = I[0], i1 = I[1], i2 = I[2];
  const float i3 = I[3], i4 = I[4], i5 = I[5];
  const float i6 = I[6], i7 = I[7], i8 = I[8];

  const float r0 = right[0], r1 = right[1], r2 = right[2];
  const float r3 = right[3], r4 = right[4], r5 = right[5];
  const float r6 = right[6], r7 = right[7], r8 = right[8];

  // temp = L_inv * R  (full 3x3, 27 FMAs)
  const float t00 = i0 * r0 + i1 * r3 + i2 * r6;
  const float t01 = i0 * r1 + i1 * r4 + i2 * r7;
  const float t02 = i0 * r2 + i1 * r5 + i2 * r8;
  const float t10 = i3 * r0 + i4 * r3 + i5 * r6;
  const float t11 = i3 * r1 + i4 * r4 + i5 * r7;
  const float t12 = i3 * r2 + i4 * r5 + i5 * r8;
  const float t20 = i6 * r0 + i7 * r3 + i8 * r6;
  const float t21 = i6 * r1 + i7 * r4 + i8 * r7;
  const float t22 = i6 * r2 + i7 * r5 + i8 * r8;

  // error = D * temp  (full 3x3, 27 FMAs)
  const float d0 = measured[0], d1 = measured[1], d2 = measured[2];
  const float d3 = measured[3], d4 = measured[4], d5 = measured[5];
  const float d6 = measured[6], d7 = measured[7], d8 = measured[8];

  error[0] = d0 * t00 + d1 * t10 + d2 * t20;
  error[1] = d0 * t01 + d1 * t11 + d2 * t21;
  error[2] = d0 * t02 + d1 * t12 + d2 * t22;
  error[3] = d3 * t00 + d4 * t10 + d5 * t20;
  error[4] = d3 * t01 + d4 * t11 + d5 * t21;
  error[5] = d3 * t02 + d4 * t12 + d5 * t22;
  error[6] = d6 * t00 + d7 * t10 + d8 * t20;
  error[7] = d6 * t01 + d7 * t11 + d8 * t21;
  error[8] = d6 * t02 + d7 * t12 + d8 * t22;
}

/**
 * @brief The Sim(2) between Jacobian [-J_l⁻¹(r) Ad(Δ) | J_r⁻¹(r)], from an already computed
 * residual.
 *
 * Building block of Sim2BetweenLinearize: call it after Log(E) when the residual is already known
 * (for example from a residual-only pass). One thread per item. Ad(Δ) = [[s R, s [t_y, -t_x]ᵀ, s
 * [-t_x, -t_y]ᵀ], [0 0 1 0], [0 0 0 1]] with s = 1 / Δ[8]; J_l⁻¹(ξ) = J_r⁻¹(-ξ).
 *
 * @param residual [in] 4 floats: the item's residual r = Log(E) = [u_1, u_2, θ, λ].
 * @param measured [in] 9 floats, row-major 3 x 3 [R t; 0 1/s]: the measured relative element Δ.
 * @param jacobian [out] 4 x 8 floats, row-major, columns [∂/∂left | ∂/∂right].
 */
__device__ __forceinline__ void Sim2BetweenJacobian(const float *residual, const float *measured,
                                                    float *jacobian) {
  float u1 = residual[0], u2 = residual[1], w = residual[2], lam = residual[3];

  float dc = measured[0], ds = measured[3], dtx = measured[2], dty = measured[5];
  float scale = 1.0f / measured[8];

  // Ad(Delta) -- sparse: rows 2,3 are [0,0,1,0] and [0,0,0,1]
  float a00 = scale * dc, a01 = -scale * ds;
  float a02 = scale * dty, a03 = -scale * dtx;
  float a10 = scale * ds, a11 = scale * dc;
  float a12 = -scale * dtx, a13 = -scale * dty;

  // Compute Jr and Jl in one pass: Jr = J_r^{-1}(r), Jl = J_r^{-1}(-r)
  float Jr[16];
  lie::Sim2RightJacobianInverse(u1, u2, w, lam, Jr);

  float Jl[16];
  lie::Sim2RightJacobianInverse(-u1, -u2, -w, -lam, Jl);

  // H_left = -(Jl * Ad), exploit Ad sparsity: Ad rows 2-3 = identity rows
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float l0 = Jl[i * 4], l1 = Jl[i * 4 + 1], l2 = Jl[i * 4 + 2], l3 = Jl[i * 4 + 3];
    jacobian[i * 8 + 0] = -(l0 * a00 + l1 * a10);
    jacobian[i * 8 + 1] = -(l0 * a01 + l1 * a11);
    jacobian[i * 8 + 2] = -(l0 * a02 + l1 * a12 + l2);
    jacobian[i * 8 + 3] = -(l0 * a03 + l1 * a13 + l3);
  }

  // H_right = Jr
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    jacobian[i * 8 + 4] = Jr[i * 4];
    jacobian[i * 8 + 5] = Jr[i * 4 + 1];
    jacobian[i * 8 + 6] = Jr[i * 4 + 2];
    jacobian[i * 8 + 7] = Jr[i * 4 + 3];
  }
}

/**
 * @brief Sim2BetweenJacobian for item `item` of a FactorItems batch.
 *
 * One thread per item. Reads residuals[4 item, 4 (item + 1)) and the measurement of factor
 * items.Factor(item); writes the 4 x 8 block at jacobians[32 item].
 *
 * @param items [in] The batch (FactorItems layout): only its factor map is read.
 * @param item [in] Item index in [0, items.num_items).
 * @param residuals [in] 4 floats per item: the residuals already computed for this batch.
 * @param measurements [in] 9 floats per factor (row-major), indexed by items.Factor(item).
 * @param jacobians [out] 32 floats per item: the row-major Jacobian blocks.
 */
__device__ __forceinline__ void Sim2BetweenJacobianItem(const FactorItems &items, int item,
                                                        const float *residuals,
                                                        const float *measurements,
                                                        float *jacobians) {
  Sim2BetweenJacobian(residuals + static_cast<size_t>(item) * 4,
                      measurements + static_cast<size_t>(items.Factor(item)) * 9,
                      jacobians + static_cast<size_t>(item) * 32);
}

/**
 * @brief The Sim(3) between error element E = Δ L⁻¹ R (the residual is Log(E)).
 *
 * Building block of Sim3BetweenLinearize, for callers that take the logarithm themselves.
 *
 * @param left [in] 16 floats, row-major 4 x 4 [R t; 0 1/s]: the left state L.
 * @param right [in] 16 floats, row-major 4 x 4 [R t; 0 1/s]: the right state R.
 * @param measured [in] 16 floats, row-major 4 x 4 [R t; 0 1/s]: the measured relative element Δ.
 * @param error [out] 16 floats, row-major: Δ L⁻¹ R. Must not alias the inputs.
 */
__device__ __forceinline__ void Sim3BetweenError(const float *left, const float *right,
                                                 const float *measured, float *error) {
  // Load L: 4x4, bottom-right = 1/s
  const float l00 = left[0], l01 = left[1], l02 = left[2], l03 = left[3];
  const float l10 = left[4], l11 = left[5], l12 = left[6], l13 = left[7];
  const float l20 = left[8], l21 = left[9], l22 = left[10], l23 = left[11];
  const float l_inv_s = left[15];
  const float s = 1.0f / l_inv_s;

  // L = [R t; 0 1/s]  =>  L^{-1} = [R^T, -s*R^T*t; 0, s]
  const float i00 = l00, i01 = l10, i02 = l20;
  const float i10 = l01, i11 = l11, i12 = l21;
  const float i20 = l02, i21 = l12, i22 = l22;
  const float i03 = -s * (i00 * l03 + i01 * l13 + i02 * l23);
  const float i13 = -s * (i10 * l03 + i11 * l13 + i12 * l23);
  const float i23 = -s * (i20 * l03 + i21 * l13 + i22 * l23);
  const float i33 = s;

  // Load R
  const float r0 = right[0], r1 = right[1], r2 = right[2], r3 = right[3];
  const float r4 = right[4], r5 = right[5], r6 = right[6], r7 = right[7];
  const float r8 = right[8], r9 = right[9], r10 = right[10], r11 = right[11];
  const float r12 = right[12], r13 = right[13], r14 = right[14], r15 = right[15];

  // temp = L^{-1} * R  (full 4x4)
  const float t00 = i00 * r0 + i01 * r4 + i02 * r8 + i03 * r12;
  const float t01 = i00 * r1 + i01 * r5 + i02 * r9 + i03 * r13;
  const float t02 = i00 * r2 + i01 * r6 + i02 * r10 + i03 * r14;
  const float t03 = i00 * r3 + i01 * r7 + i02 * r11 + i03 * r15;
  const float t10 = i10 * r0 + i11 * r4 + i12 * r8 + i13 * r12;
  const float t11 = i10 * r1 + i11 * r5 + i12 * r9 + i13 * r13;
  const float t12 = i10 * r2 + i11 * r6 + i12 * r10 + i13 * r14;
  const float t13 = i10 * r3 + i11 * r7 + i12 * r11 + i13 * r15;
  const float t20 = i20 * r0 + i21 * r4 + i22 * r8 + i23 * r12;
  const float t21 = i20 * r1 + i21 * r5 + i22 * r9 + i23 * r13;
  const float t22 = i20 * r2 + i21 * r6 + i22 * r10 + i23 * r14;
  const float t23 = i20 * r3 + i21 * r7 + i22 * r11 + i23 * r15;
  const float t30 = i33 * r12;
  const float t31 = i33 * r13;
  const float t32 = i33 * r14;
  const float t33 = i33 * r15;

  // error = D * temp  (row-major)
  const float d0 = measured[0], d1 = measured[1], d2 = measured[2], d3 = measured[3];
  const float d4 = measured[4], d5 = measured[5], d6 = measured[6], d7 = measured[7];
  const float d8 = measured[8], d9 = measured[9], d10 = measured[10], d11 = measured[11];
  const float d12 = measured[12], d13 = measured[13], d14 = measured[14], d15 = measured[15];

  error[0] = d0 * t00 + d1 * t10 + d2 * t20 + d3 * t30;
  error[1] = d0 * t01 + d1 * t11 + d2 * t21 + d3 * t31;
  error[2] = d0 * t02 + d1 * t12 + d2 * t22 + d3 * t32;
  error[3] = d0 * t03 + d1 * t13 + d2 * t23 + d3 * t33;
  error[4] = d4 * t00 + d5 * t10 + d6 * t20 + d7 * t30;
  error[5] = d4 * t01 + d5 * t11 + d6 * t21 + d7 * t31;
  error[6] = d4 * t02 + d5 * t12 + d6 * t22 + d7 * t32;
  error[7] = d4 * t03 + d5 * t13 + d6 * t23 + d7 * t33;
  error[8] = d8 * t00 + d9 * t10 + d10 * t20 + d11 * t30;
  error[9] = d8 * t01 + d9 * t11 + d10 * t21 + d11 * t31;
  error[10] = d8 * t02 + d9 * t12 + d10 * t22 + d11 * t32;
  error[11] = d8 * t03 + d9 * t13 + d10 * t23 + d11 * t33;
  error[12] = d12 * t00 + d13 * t10 + d14 * t20 + d15 * t30;
  error[13] = d12 * t01 + d13 * t11 + d14 * t21 + d15 * t31;
  error[14] = d12 * t02 + d13 * t12 + d14 * t22 + d15 * t32;
  error[15] = d12 * t03 + d13 * t13 + d14 * t23 + d15 * t33;
}

/**
 * @brief The Sim(3) between Jacobian [-J_r⁻¹(-r) Ad(Δ) | J_r⁻¹(r)], from an already computed
 * residual.
 *
 * Building block of Sim3BetweenLinearize: call it after Log(E) when the residual is already known
 * (for example from a residual-only pass). One thread per item.
 *
 * @param residual [in] 7 floats: the item's residual r = Log(E) = [w, u, λ].
 * @param measured [in] 16 floats, row-major 4 x 4 [R t; 0 1/s]: the measured relative element Δ.
 * @param jacobian [out] 7 x 14 floats, row-major, columns [∂/∂left | ∂/∂right].
 */
__device__ __forceinline__ void Sim3BetweenJacobian(const float *residual, const float *measured,
                                                    float *jacobian) {
  constexpr int kPitch = 14;

  // Compute J_r^{-1}(r) for right block
  float Jr[49];
  lie::Sim3RightJacobianInverse(residual, Jr);

  // Compute J_r^{-1}(-r) = J_l^{-1}(r) for left block
  float neg_r[7];
#pragma unroll
  for (int i = 0; i < 7; ++i) neg_r[i] = -residual[i];
  float Jl[49];
  lie::Sim3RightJacobianInverse(neg_r, Jl);

  // Ad(Delta) 7x7, derived from the measurement in place (nothing cached)
  float Ad[49];
  lie::Sim3Adjoint(measured, Ad);

  float *out = jacobian;

  // Write both blocks row by row
#pragma unroll
  for (int row = 0; row < 7; ++row) {
    // Left block: -(Jl * Ad)[row][col] = -sum_k Jl[row][k] * Ad[k][col]
#pragma unroll
    for (int col = 0; col < 7; ++col) {
      float s = 0.0f;
#pragma unroll
      for (int k = 0; k < 7; ++k) {
        s += Jl[row * 7 + k] * Ad[k * 7 + col];
      }
      out[row * kPitch + col] = -s;
    }
    // Right block: Jr[row][col]
#pragma unroll
    for (int col = 0; col < 7; ++col) {
      out[row * kPitch + 7 + col] = Jr[row * 7 + col];
    }
  }
}

/**
 * @brief Sim3BetweenJacobian for item `item` of a FactorItems batch.
 *
 * One thread per item. Reads residuals[7 item, 7 (item + 1)) and the measurement of factor
 * items.Factor(item); writes the 7 x 14 block at jacobians[98 item].
 *
 * @param items [in] The batch (FactorItems layout): only its factor map is read.
 * @param item [in] Item index in [0, items.num_items).
 * @param residuals [in] 7 floats per item: the residuals already computed for this batch.
 * @param measurements [in] 16 floats per factor (row-major), indexed by items.Factor(item).
 * @param jacobians [out] 98 floats per item: the row-major Jacobian blocks.
 */
__device__ __forceinline__ void Sim3BetweenJacobianItem(const FactorItems &items, int item,
                                                        const float *residuals,
                                                        const float *measurements,
                                                        float *jacobians) {
  Sim3BetweenJacobian(residuals + static_cast<size_t>(item) * 7,
                      measurements + static_cast<size_t>(items.Factor(item)) * 16,
                      jacobians + static_cast<size_t>(item) * 98);
}

/**
 * @brief The SL(4) between error element E = Δ L⁻¹ R (the residual is Log(E)).
 *
 * Building block of SL4BetweenLinearize, for callers that take the logarithm themselves. L is
 * loaded and inverted in registers (lie::Mat4Inverse); a singular L gives L⁻¹ = 0, so E = 0.
 *
 * @param left [in] 16 floats, row-major 4 x 4 (det 1): the left state L.
 * @param right [in] 16 floats, row-major 4 x 4 (det 1): the right state R.
 * @param measured [in] 16 floats, row-major 4 x 4 (det 1): the measured relative element Δ.
 * @param error [out] 16 floats, row-major: Δ L⁻¹ R. Must not alias the inputs.
 */
__device__ __forceinline__ void SL4BetweenError(const float *left, const float *right,
                                                const float *measured, float *error) {
  float L[16], I[16];
#pragma unroll
  for (int k = 0; k < 16; ++k) L[k] = left[k];
  if (!lie::Mat4Inverse(L, I)) {
#pragma unroll
    for (int k = 0; k < 16; ++k) I[k] = 0.f;
  }

  // temp = I * R  (full 4x4)
  float t[16];
  const float i0 = I[0], i1 = I[1], i2 = I[2], i3 = I[3];
  const float i4 = I[4], i5 = I[5], i6 = I[6], i7 = I[7];
  const float i8 = I[8], i9 = I[9], i10 = I[10], i11 = I[11];
  const float i12 = I[12], i13 = I[13], i14 = I[14], i15 = I[15];

  const float r0 = right[0], r1 = right[1], r2 = right[2], r3 = right[3];
  const float r4 = right[4], r5 = right[5], r6 = right[6], r7 = right[7];
  const float r8 = right[8], r9 = right[9], r10 = right[10], r11 = right[11];
  const float r12 = right[12], r13 = right[13], r14 = right[14], r15 = right[15];

  t[0] = i0 * r0 + i1 * r4 + i2 * r8 + i3 * r12;
  t[1] = i0 * r1 + i1 * r5 + i2 * r9 + i3 * r13;
  t[2] = i0 * r2 + i1 * r6 + i2 * r10 + i3 * r14;
  t[3] = i0 * r3 + i1 * r7 + i2 * r11 + i3 * r15;
  t[4] = i4 * r0 + i5 * r4 + i6 * r8 + i7 * r12;
  t[5] = i4 * r1 + i5 * r5 + i6 * r9 + i7 * r13;
  t[6] = i4 * r2 + i5 * r6 + i6 * r10 + i7 * r14;
  t[7] = i4 * r3 + i5 * r7 + i6 * r11 + i7 * r15;
  t[8] = i8 * r0 + i9 * r4 + i10 * r8 + i11 * r12;
  t[9] = i8 * r1 + i9 * r5 + i10 * r9 + i11 * r13;
  t[10] = i8 * r2 + i9 * r6 + i10 * r10 + i11 * r14;
  t[11] = i8 * r3 + i9 * r7 + i10 * r11 + i11 * r15;
  t[12] = i12 * r0 + i13 * r4 + i14 * r8 + i15 * r12;
  t[13] = i12 * r1 + i13 * r5 + i14 * r9 + i15 * r13;
  t[14] = i12 * r2 + i13 * r6 + i14 * r10 + i15 * r14;
  t[15] = i12 * r3 + i13 * r7 + i14 * r11 + i15 * r15;

  // error = D * temp  (row-major: D_row * temp_row)
  const float d0 = measured[0], d1 = measured[1], d2 = measured[2], d3 = measured[3];
  const float d4 = measured[4], d5 = measured[5], d6 = measured[6], d7 = measured[7];
  const float d8 = measured[8], d9 = measured[9], d10 = measured[10], d11 = measured[11];
  const float d12 = measured[12], d13 = measured[13], d14 = measured[14], d15 = measured[15];

  error[0] = d0 * t[0] + d1 * t[4] + d2 * t[8] + d3 * t[12];
  error[1] = d0 * t[1] + d1 * t[5] + d2 * t[9] + d3 * t[13];
  error[2] = d0 * t[2] + d1 * t[6] + d2 * t[10] + d3 * t[14];
  error[3] = d0 * t[3] + d1 * t[7] + d2 * t[11] + d3 * t[15];
  error[4] = d4 * t[0] + d5 * t[4] + d6 * t[8] + d7 * t[12];
  error[5] = d4 * t[1] + d5 * t[5] + d6 * t[9] + d7 * t[13];
  error[6] = d4 * t[2] + d5 * t[6] + d6 * t[10] + d7 * t[14];
  error[7] = d4 * t[3] + d5 * t[7] + d6 * t[11] + d7 * t[15];
  error[8] = d8 * t[0] + d9 * t[4] + d10 * t[8] + d11 * t[12];
  error[9] = d8 * t[1] + d9 * t[5] + d10 * t[9] + d11 * t[13];
  error[10] = d8 * t[2] + d9 * t[6] + d10 * t[10] + d11 * t[14];
  error[11] = d8 * t[3] + d9 * t[7] + d10 * t[11] + d11 * t[15];
  error[12] = d12 * t[0] + d13 * t[4] + d14 * t[8] + d15 * t[12];
  error[13] = d12 * t[1] + d13 * t[5] + d14 * t[9] + d15 * t[13];
  error[14] = d12 * t[2] + d13 * t[6] + d14 * t[10] + d15 * t[14];
  error[15] = d12 * t[3] + d13 * t[7] + d14 * t[11] + d15 * t[15];
}

// ---------------------------------------------------------------------------------------------
// Jacobian building blocks of SE(3) and SL(4). The complete per-item between factors follow.
// ---------------------------------------------------------------------------------------------

/**
 * @brief The SE(3) between Jacobian [-J_l⁻¹(r) Ad(Δ) | J_r⁻¹(r)], from an already computed residual
 * r = Log(Δ L⁻¹ R) = [φ, ρ].
 *
 * Building block of SE3BetweenLinearize; one thread per item. Uses the block structure: J_l⁻¹(r) =
 * [[A, 0], [-A Q A, A]] with A = J_l⁻¹(φ) of SO(3) and Q = Q_left(r); J_r⁻¹(r) = J_l⁻¹(-r) = [[Aᵀ,
 * 0], [-Aᵀ Q(-r) Aᵀ, Aᵀ]]; Ad(Δ) = [[R, 0], [[t]x R, R]]. So the left block is -[[A R, 0], [(-A Q A
 * + A [t]x) R, A R]]: 3 x 3 products only.
 *
 * @param residual [in] 6 floats: r = [φ, ρ].
 * @param measured [in] 16 floats, row-major 4 x 4 transform: the measured relative pose Δ.
 * @param jacobian [out] 6 x 12 floats, row-major, columns [∂/∂left | ∂/∂right].
 */
__device__ __forceinline__ void SE3BetweenJacobian(const float *residual, const float *measured,
                                                   float *jacobian) {
  float A[9], h, k;
  lie::SO3LeftJacobianInverseCoefficients(residual, &h, &k);
#pragma unroll
  for (int row = 0; row < 3; ++row)
    lie::SO3LeftJacobianInverseRow(residual, h, k, row, A + 3 * row);
  float Q[9], Qn[9];
  lie::SE3LeftJacobianQ(residual, 3, Q);
  const float nr[6] = {-residual[0], -residual[1], -residual[2],
                       -residual[3], -residual[4], -residual[5]};
  lie::SE3LeftJacobianQ(nr, 3, Qn);
  const float R[9] = {measured[0], measured[1], measured[2], measured[4], measured[5],
                      measured[6], measured[8], measured[9], measured[10]};
  const float t[3] = {measured[3], measured[7], measured[11]};
  // AR = A R; M = (-A Q A + A [t]x) R = A (-Q A + [t]x) R.
  float AR[9], QA[9], M[9], tmp[9];
  lie::Mat3Mul(A, R, AR);
  lie::Mat3Mul(Q, A, QA);
  const float tx[9] = {0.f, -t[2], t[1], t[2], 0.f, -t[0], -t[1], t[0], 0.f};
#pragma unroll
  for (int i = 0; i < 9; ++i) tmp[i] = tx[i] - QA[i];
  float W[9];
  lie::Mat3Mul(tmp, R, W);
  lie::Mat3Mul(A, W, M);
  // Right block lower-left: -Aᵀ Q(-r) Aᵀ.
  float At[9] = {A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]};
  float QnAt[9], B2[9];
  lie::Mat3Mul(Qn, At, QnAt);
  lie::Mat3Mul(At, QnAt, B2);
#pragma unroll
  for (int i = 0; i < 3; ++i) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      float *top = jacobian + i * 12, *bottom = jacobian + (i + 3) * 12;
      top[j] = -AR[i * 3 + j];
      top[3 + j] = 0.f;
      bottom[j] = -M[i * 3 + j];
      bottom[3 + j] = -AR[i * 3 + j];
      top[6 + j] = At[i * 3 + j];
      top[9 + j] = 0.f;
      bottom[6 + j] = -B2[i * 3 + j];
      bottom[9 + j] = At[i * 3 + j];
    }
  }
}

/**
 * @brief Columns `column` and 15 + `column` of the SL(4) between Jacobian [-Ad(Δ) | I].
 *
 * One column per thread: 15 threads (a half-warp) fill one item's 15 x 30 Jacobian, sharing Δ and
 * Δ⁻¹. Approximate like SL4BetweenJacobian.
 *
 * @param measured [in] 16 floats, row-major 4 x 4: the measured relative element Δ.
 * @param measured_inverse [in] 16 floats, row-major 4 x 4: Δ⁻¹ (unused when `invertible` is false).
 * @param invertible [in] Whether Δ is invertible; false uses Ad = I.
 * @param column [in] Column index in [0, 15).
 * @param jacobian [out] 15 x 30 floats, row-major: writes column `column` (-Ad(Δ) e_column) and
 *        column 15 + `column` (e_column) of every row.
 */
__device__ __forceinline__ void SL4BetweenJacobianColumn(const float *measured,
                                                         const float *measured_inverse,
                                                         bool invertible, int column,
                                                         float *jacobian) {
  float ad[15];
  if (invertible) {
    lie::SL4AdjointColumn(measured, measured_inverse, column, ad);
  } else {
#pragma unroll
    for (int i = 0; i < 15; ++i) ad[i] = i == column ? 1.f : 0.f;
  }
#pragma unroll
  for (int row = 0; row < 15; ++row) {
    jacobian[row * 30 + column] = -ad[row];
    jacobian[row * 30 + 15 + column] = row == column ? 1.f : 0.f;
  }
}

/**
 * @brief The SL(4) between Jacobian [-Ad(Δ) | I] (15 x 30), one thread.
 *
 * Approximate: exact at a zero residual (it omits the inverse right Jacobian of the residual), so a
 * large residual converges slower and a nonzero-residual optimum is slightly biased. A singular Δ
 * uses Ad = I. Needs no residual.
 *
 * @param measured [in] 16 floats, row-major 4 x 4: the measured relative element Δ.
 * @param jacobian [out] 15 x 30 floats, row-major, columns [∂/∂left | ∂/∂right].
 */
__device__ __forceinline__ void SL4BetweenJacobian(const float *measured, float *jacobian) {
  float T[16], Tinv[16];
#pragma unroll
  for (int k = 0; k < 16; ++k) T[k] = measured[k];
  const bool ok = lie::Mat4Inverse(T, Tinv);
  for (int col = 0; col < 15; ++col) SL4BetweenJacobianColumn(T, Tinv, ok, col, jacobian);
}

// ---------------------------------------------------------------------------------------------
// Complete per-item Lie-group between factors: `residual` = Log(Δ L⁻¹ R) (always written, must
// not be nullptr) and, when `jacobian` is not nullptr,
// [∂residual/∂left | ∂residual/∂right] (row-major), into the caller's memory (registers, shared
// memory or global). For many items, stage them in shared memory and store a warp's items
// coalesced (core/memory.cuh, WriteWarpRows).
// ---------------------------------------------------------------------------------------------

/**
 * @brief The SO(2) between factor of one item: residual = Log(Δ Lᵀ R) and its Jacobian [-1 | 1].
 *
 * One call linearizes one item, in any thread mapping; the outputs may live in registers, shared or
 * global memory. For many items, stage `residual` and `jacobian` in shared memory and store a
 * warp's items coalesced (core/memory.cuh, WriteWarpRows).
 *
 * @param left [in] 4 floats, row-major 2 x 2 rotation: the left state L.
 * @param right [in] 4 floats, row-major 2 x 2 rotation: the right state R.
 * @param measured [in] 4 floats, row-major 2 x 2 rotation: the measured relative element Δ.
 * @param residual [out] 1 floats: Log(Δ Lᵀ R) (an angle in (-π, π]). Always written (must not be
 *        nullptr).
 * @param jacobian [out] 1 x 2 floats, row-major, columns [∂/∂left | ∂/∂right] (right perturbation X
 *        Exp(δ)); or nullptr to skip the Jacobian.
 */
__device__ __forceinline__ void SO2BetweenLinearize(const float *left, const float *right,
                                                    const float *measured, float *residual,
                                                    float *jacobian) {
  float E[4];
  SO2BetweenError(left, right, measured, E);
  residual[0] = atan2f(E[2], E[0]);
  if (jacobian != nullptr) {
    jacobian[0] = -1.f;
    jacobian[1] = 1.f;
  }
}

/**
 * @brief The SO(3) between factor of one item: residual = Log(Δ Lᵀ R) and its Jacobian
 * [-J_l⁻¹(r) Δ | J_r⁻¹(r)].
 *
 * One call linearizes one item, in any thread mapping; the outputs may live in registers, shared or
 * global memory. For many items, stage `residual` and `jacobian` in shared memory and store a
 * warp's items coalesced (core/memory.cuh, WriteWarpRows).
 *
 * @param left [in] 9 floats, row-major 3 x 3 rotation: the left state L.
 * @param right [in] 9 floats, row-major 3 x 3 rotation: the right state R.
 * @param measured [in] 9 floats, row-major 3 x 3 rotation: the measured relative element Δ.
 * @param residual [out] 3 floats: Log(Δ Lᵀ R) = φ. Always written (must not be nullptr).
 * @param jacobian [out] 3 x 6 floats, row-major, columns [∂/∂left | ∂/∂right] (right perturbation X
 *        Exp(δ)); or nullptr to skip the Jacobian.
 */
__device__ __forceinline__ void SO3BetweenLinearize(const float *left, const float *right,
                                                    const float *measured, float *residual,
                                                    float *jacobian) {
  float E[9];
  SO3BetweenError(left, right, measured, E);
  lie::SO3Log(E, 3, residual);
  if (jacobian != nullptr) SO3BetweenJacobian(residual, measured, jacobian);
}

/**
 * @brief The SE(2) between factor of one item: residual = Log(Δ L⁻¹ R) and its Jacobian [-J_l⁻¹(r)
 * Ad(Δ) | J_r⁻¹(r)].
 *
 * One call linearizes one item, in any thread mapping; the outputs may live in registers, shared or
 * global memory. For many items, stage `residual` and `jacobian` in shared memory and store a
 * warp's items coalesced (core/memory.cuh, WriteWarpRows).
 *
 * @param left [in] 9 floats, row-major 3 x 3 transform: the left state L.
 * @param right [in] 9 floats, row-major 3 x 3 transform: the right state R.
 * @param measured [in] 9 floats, row-major 3 x 3 transform: the measured relative element Δ.
 * @param residual [out] 3 floats: Log(Δ L⁻¹ R) = [v_x, v_y, θ]. Always written (must not be
 *        nullptr).
 * @param jacobian [out] 3 x 6 floats, row-major, columns [∂/∂left | ∂/∂right] (right perturbation X
 *        Exp(δ)); or nullptr to skip the Jacobian.
 */
__device__ __forceinline__ void SE2BetweenLinearize(const float *left, const float *right,
                                                    const float *measured, float *residual,
                                                    float *jacobian) {
  float E[9];
  SE2BetweenError(left, right, measured, E);
  lie::SE2Log(E, residual);
  if (jacobian != nullptr) SE2BetweenJacobian(residual, measured, jacobian);
}

/**
 * @brief The SE(3) between factor of one item: residual = Log(Δ L⁻¹ R) and its Jacobian [-J_l⁻¹(r)
 * Ad(Δ) | J_r⁻¹(r)].
 *
 * One call linearizes one item, in any thread mapping; the outputs may live in registers, shared or
 * global memory. For many items, stage `residual` and `jacobian` in shared memory and store a
 * warp's items coalesced (core/memory.cuh, WriteWarpRows).
 *
 * @param left [in] 16 floats, row-major 4 x 4 transform: the left state L.
 * @param right [in] 16 floats, row-major 4 x 4 transform: the right state R.
 * @param measured [in] 16 floats, row-major 4 x 4 transform: the measured relative element Δ.
 * @param residual [out] 6 floats: Log(Δ L⁻¹ R) = [φ, ρ]. Always written (must not be nullptr).
 * @param jacobian [out] 6 x 12 floats, row-major, columns [∂/∂left | ∂/∂right] (right perturbation
 *        X Exp(δ)); or nullptr to skip the Jacobian.
 */
__device__ __forceinline__ void SE3BetweenLinearize(const float *left, const float *right,
                                                    const float *measured, float *residual,
                                                    float *jacobian) {
  float E[16];
  SE3BetweenError(left, right, measured, E);
  lie::SE3Log(E, 4, residual);
  if (jacobian != nullptr) SE3BetweenJacobian(residual, measured, jacobian);
}

/**
 * @brief The Sim(2) between factor of one item: residual = Log(Δ L⁻¹ R) and its Jacobian [-J_l⁻¹(r)
 * Ad(Δ) | J_r⁻¹(r)].
 *
 * One call linearizes one item, in any thread mapping; the outputs may live in registers, shared or
 * global memory. For many items, stage `residual` and `jacobian` in shared memory and store a
 * warp's items coalesced (core/memory.cuh, WriteWarpRows).
 *
 * @param left [in] 9 floats, row-major 3 x 3 [R t; 0 1/s]: the left state L.
 * @param right [in] 9 floats, row-major 3 x 3 [R t; 0 1/s]: the right state R.
 * @param measured [in] 9 floats, row-major 3 x 3 [R t; 0 1/s]: the measured relative element Δ.
 * @param residual [out] 4 floats: Log(Δ L⁻¹ R) = [u_1, u_2, θ, λ]. Always written (must not be
 *        nullptr).
 * @param jacobian [out] 4 x 8 floats, row-major, columns [∂/∂left | ∂/∂right] (right perturbation X
 *        Exp(δ)); or nullptr to skip the Jacobian.
 */
__device__ __forceinline__ void Sim2BetweenLinearize(const float *left, const float *right,
                                                     const float *measured, float *residual,
                                                     float *jacobian) {
  float E[9];
  Sim2BetweenError(left, right, measured, E);
  lie::Sim2Log(E, residual);
  if (jacobian != nullptr) Sim2BetweenJacobian(residual, measured, jacobian);
}

/**
 * @brief The Sim(3) between factor of one item: residual = Log(Δ L⁻¹ R) and its Jacobian
 * [-J_r⁻¹(-r) Ad(Δ) | J_r⁻¹(r)].
 *
 * One call linearizes one item, in any thread mapping; the outputs may live in registers, shared or
 * global memory. For many items, stage `residual` and `jacobian` in shared memory and store a
 * warp's items coalesced (core/memory.cuh, WriteWarpRows).
 *
 * @param left [in] 16 floats, row-major 4 x 4 [R t; 0 1/s]: the left state L.
 * @param right [in] 16 floats, row-major 4 x 4 [R t; 0 1/s]: the right state R.
 * @param measured [in] 16 floats, row-major 4 x 4 [R t; 0 1/s]: the measured relative element Δ.
 * @param residual [out] 7 floats: Log(Δ L⁻¹ R) = [w, u, λ]. Always written (must not be nullptr).
 * @param jacobian [out] 7 x 14 floats, row-major, columns [∂/∂left | ∂/∂right] (right perturbation
 *        X Exp(δ)); or nullptr to skip the Jacobian.
 */
__device__ __forceinline__ void Sim3BetweenLinearize(const float *left, const float *right,
                                                     const float *measured, float *residual,
                                                     float *jacobian) {
  float E[16];
  Sim3BetweenError(left, right, measured, E);
  lie::Sim3Log(E, residual);
  if (jacobian != nullptr) Sim3BetweenJacobian(residual, measured, jacobian);
}

/**
 * @brief The SL(4) between factor of one item: residual = Log(Δ L⁻¹ R) and its Jacobian [-Ad(Δ) |
 * I] (approximate, see SL4BetweenJacobian).
 *
 * One call linearizes one item, in any thread mapping; the outputs may live in registers, shared or
 * global memory. For many items, stage `residual` and `jacobian` in shared memory and store a
 * warp's items coalesced (core/memory.cuh, WriteWarpRows).
 *
 * @param left [in] 16 floats, row-major 4 x 4 (det 1): the left state L.
 * @param right [in] 16 floats, row-major 4 x 4 (det 1): the right state R.
 * @param measured [in] 16 floats, row-major 4 x 4 (det 1): the measured relative element Δ.
 * @param residual [out] 15 floats: Log(Δ L⁻¹ R). Always written (must not be nullptr).
 * @param jacobian [out] 15 x 30 floats, row-major, columns [∂/∂left | ∂/∂right] (right perturbation
 *        X Exp(δ)); or nullptr to skip the Jacobian.
 */
__device__ __forceinline__ void SL4BetweenLinearize(const float *left, const float *right,
                                                    const float *measured, float *residual,
                                                    float *jacobian) {
  float E[16];
  SL4BetweenError(left, right, measured, E);
  lie::SL4Log(E, residual);
  if (jacobian != nullptr) SL4BetweenJacobian(measured, jacobian);
}

}  // namespace factor
}  // namespace cunlsdx
