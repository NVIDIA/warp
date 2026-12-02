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
 * @file joint_axis.cuh
 * @brief Joint-axis factors between two SE(3) poses X_0 = (R_0, p_0) and X_1 = (R_1, p_1) and a
 * unit axis a per factor (`axes[3 factor]`, normalized here):
 *   - axis alignment: r = R_1 a - R_0 a (3 rows): the axis has the same world direction in both
 *     frames (a revolute joint's axis);
 *   - axis offset: r_k = (R_0 b_k) · (p_1 - p_0), k = 1, 2 (2 rows), b_1, b_2 perpendicular to a:
 *     p_1 lies on the line through p_0 along R_0 a.
 *
 * One thread per item. Jacobian columns: [φ_0, ρ_0, φ_1, ρ_1], the right-perturbation tangent
 * [φ, ρ] (rotation first) of each pose. Device code only: compiles with NVRTC.
 */

#pragma once

#include "cunlsdx/core/memory.cuh"

namespace cunlsdx {
namespace factor {

namespace detail {
namespace joint_axis {

/**
 * @brief Splits a row-major 4 x 4 SE(3) transform into R (row-major 3 x 3) and p.
 *
 * @param pose [in] 16 floats, row-major 4 x 4 (rows 0..2 read).
 * @param rotation [out] 9 floats, row-major 3 x 3: R.
 * @param translation [out] 3 floats: p.
 */
__device__ __forceinline__ void ReadPose(const float *pose, float *rotation, float *translation) {
#pragma unroll
  for (int i = 0; i < 3; ++i) {
#pragma unroll
    for (int j = 0; j < 3; ++j) rotation[3 * i + j] = pose[4 * i + j];
    translation[i] = pose[4 * i + 3];
  }
}

/**
 * @brief The axis of factor `factor`, normalized.
 *
 * @param axes [in] 3 floats per factor.
 * @param factor [in] Factor index.
 * @param axis [out] 3 floats: axes[3 factor ..] / ‖axes[3 factor ..]‖.
 */
__device__ __forceinline__ void ReadAxis(const float *axes, int factor, float *axis) {
  axis[0] = LoadReadOnly(axes + 3 * factor);
  axis[1] = LoadReadOnly(axes + 3 * factor + 1);
  axis[2] = LoadReadOnly(axes + 3 * factor + 2);
  const float n = rsqrtf(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
  axis[0] *= n, axis[1] *= n, axis[2] *= n;
}

/**
 * @brief product = matrix vector for a row-major 3 x 3 matrix.
 *
 * @param matrix [in] 9 floats, row-major 3 x 3.
 * @param vector [in] 3 floats.
 * @param product [out] 3 floats (must not alias `vector`).
 */
__device__ __forceinline__ void Mul(const float *matrix, const float *vector, float *product) {
#pragma unroll
  for (int i = 0; i < 3; ++i)
    product[i] =
        matrix[3 * i] * vector[0] + matrix[3 * i + 1] * vector[1] + matrix[3 * i + 2] * vector[2];
}

/**
 * @brief product = matrix [vector]× (row-major 3 x 3): column j of [vector]× is vector × e_j.
 *
 * @param matrix [in] 9 floats, row-major 3 x 3.
 * @param vector [in] 3 floats.
 * @param product [out] 9 floats, row-major 3 x 3 (must not alias `matrix`).
 */
__device__ __forceinline__ void MulSkew(const float *matrix, const float *vector, float *product) {
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const float m0 = matrix[3 * i], m1 = matrix[3 * i + 1], m2 = matrix[3 * i + 2];
    product[3 * i + 0] = m1 * vector[2] - m2 * vector[1];
    product[3 * i + 1] = m2 * vector[0] - m0 * vector[2];
    product[3 * i + 2] = m0 * vector[1] - m1 * vector[0];
  }
}

/**
 * @brief Two unit vectors b_1, b_2 perpendicular to a unit axis (b_1 × b_2 = axis).
 *
 * b_1 = axis × e normalized, with e = e_x, or e_y when |axis_x| >= 0.9; b_2 = axis × b_1.
 *
 * @param axis [in] 3 floats: the unit axis a.
 * @param b1 [out] 3 floats: b_1.
 * @param b2 [out] 3 floats: b_2.
 */
__device__ __forceinline__ void Perpendiculars(const float *axis, float *b1, float *b2) {
  const float e[3] = {fabsf(axis[0]) < 0.9f ? 1.f : 0.f, fabsf(axis[0]) < 0.9f ? 0.f : 1.f, 0.f};
  b1[0] = axis[1] * e[2] - axis[2] * e[1];
  b1[1] = axis[2] * e[0] - axis[0] * e[2];
  b1[2] = axis[0] * e[1] - axis[1] * e[0];
  const float n = rsqrtf(b1[0] * b1[0] + b1[1] * b1[1] + b1[2] * b1[2]);
  b1[0] *= n, b1[1] *= n, b1[2] *= n;
  b2[0] = axis[1] * b1[2] - axis[2] * b1[1];
  b2[1] = axis[2] * b1[0] - axis[0] * b1[2];
  b2[2] = axis[0] * b1[1] - axis[1] * b1[0];
}

}  // namespace joint_axis
}  // namespace detail

/**
 * @brief The axis-alignment residual r = R_1 a - R_0 a of one item and its Jacobian.
 *
 * The residual is zero when the axis a has the same world direction in both frames (a revolute
 * joint's axis).
 *
 * One thread per item. The item's states are state_pointers[2 item] (X_0) and state_pointers[2 item
 * + 1] (X_1). Takes the item and factor indices and the FactorItems arrays separately (not a
 * FactorItems) so the caller's kernel can restrict-qualify the arrays and compute factor =
 * items.Factor(item) itself.
 *
 * @param item [in] Item index (selects the states and the output rows).
 * @param factor [in] The item's factor index, items.Factor(item) (selects the axis).
 * @param axes [in] 3 floats per factor: the joint axis a in the frame of X_0 and X_1 (normalized
 *        here; must be nonzero).
 * @param state_pointers [in] 2 state pointers per item, each to a row-major 4 x 4 SE(3) transform
 *        (rows 0..2 read).
 * @param residuals [out] 3 floats per item: writes residuals[3 item, 3 item + 3).
 * @param jacobians [out] 3 x 12 floats per item, row-major, columns [φ_0, ρ_0, φ_1, ρ_1] (right
 *        perturbation of each pose, tangent [φ, ρ]): ∂r/∂φ_0 = R_0 [a]×, ∂r/∂φ_1 = -R_1 [a]×, zero
 *        translation columns; written at jacobians[36 item ..]. nullptr skips the Jacobian.
 */
__device__ __forceinline__ void SE3AxisAlignmentItem(int item, int factor, const float *axes,
                                                     float const *const *state_pointers,
                                                     float *residuals, float *jacobians) {
  using namespace detail::joint_axis;
  float a[3], R0[9], p0[3], R1[9], p1[3], a0[3], a1[3];
  ReadAxis(axes, factor, a);
  ReadPose(state_pointers[2 * static_cast<size_t>(item)], R0, p0);
  ReadPose(state_pointers[2 * static_cast<size_t>(item) + 1], R1, p1);
  Mul(R0, a, a0);
  Mul(R1, a, a1);
#pragma unroll
  for (int i = 0; i < 3; ++i) residuals[3 * static_cast<size_t>(item) + i] = a1[i] - a0[i];
  if (jacobians == nullptr) return;
  float S0[9], S1[9];
  MulSkew(R0, a, S0);  // ∂r/∂φ_0 = R_0 [a]×
  MulSkew(R1, a, S1);  // ∂r/∂φ_1 = -R_1 [a]×
  float *J = jacobians + static_cast<size_t>(item) * 3 * 12;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      J[12 * i + j] = S0[3 * i + j];
      J[12 * i + 3 + j] = 0.f;
      J[12 * i + 6 + j] = -S1[3 * i + j];
      J[12 * i + 9 + j] = 0.f;
    }
  }
}

/**
 * @brief The axis-offset residuals r_k = (R_0 b_k) · (p_1 - p_0), k = 1, 2, of one item and their
 * Jacobian.
 *
 * b_1, b_2 are unit vectors perpendicular to a (Perpendiculars), so the residual is zero when p_1
 * lies on the line through p_0 along R_0 a.
 *
 * One thread per item. The item's states are state_pointers[2 item] (X_0) and state_pointers[2 item
 * + 1] (X_1). Takes the item and factor indices and the FactorItems arrays separately (not a
 * FactorItems) so the caller's kernel can restrict-qualify the arrays and compute factor =
 * items.Factor(item) itself.
 *
 * @param item [in] Item index (selects the states and the output rows).
 * @param factor [in] The item's factor index, items.Factor(item) (selects the axis).
 * @param axes [in] 3 floats per factor: the joint axis a in the frame of X_0 and X_1 (normalized
 *        here; must be nonzero).
 * @param state_pointers [in] 2 state pointers per item, each to a row-major 4 x 4 SE(3) transform
 *        (rows 0..2 read).
 * @param residuals [out] 2 floats per item: writes residuals[2 item, 2 item + 2).
 * @param jacobians [out] 2 x 12 floats per item, row-major, columns [φ_0, ρ_0, φ_1, ρ_1] (right
 *        perturbation of each pose, tangent [φ, ρ]); written at jacobians[24 item ..]. nullptr
 *        skips the Jacobian.
 */
__device__ __forceinline__ void SE3AxisOffsetItem(int item, int factor, const float *axes,
                                                  float const *const *state_pointers,
                                                  float *residuals, float *jacobians) {
  using namespace detail::joint_axis;
  float a[3], R0[9], p0[3], R1[9], p1[3], b[2][3];
  ReadAxis(axes, factor, a);
  ReadPose(state_pointers[2 * static_cast<size_t>(item)], R0, p0);
  ReadPose(state_pointers[2 * static_cast<size_t>(item) + 1], R1, p1);
  Perpendiculars(a, b[0], b[1]);
  const float d[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
  float dR0[3];  // Δᵀ R_0 with Δ = p_1 - p_0
#pragma unroll
  for (int j = 0; j < 3; ++j) dR0[j] = d[0] * R0[j] + d[1] * R0[3 + j] + d[2] * R0[6 + j];
  for (int k = 0; k < 2; ++k) {
    residuals[2 * static_cast<size_t>(item) + k] =
        dR0[0] * b[k][0] + dR0[1] * b[k][1] + dR0[2] * b[k][2];
    if (jacobians == nullptr) continue;
    float w[3];
    Mul(R0, b[k], w);
    float *J = jacobians + (static_cast<size_t>(item) * 2 + k) * 12;
    // ∂r/∂φ_0 = -Δᵀ R_0 [b]×; with u = R_0ᵀΔ, uᵀ[b]× φ = (u × b) · φ, so the row is -(u × b)ᵀ.
    J[0] = -(dR0[1] * b[k][2] - dR0[2] * b[k][1]);
    J[1] = -(dR0[2] * b[k][0] - dR0[0] * b[k][2]);
    J[2] = -(dR0[0] * b[k][1] - dR0[1] * b[k][0]);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      J[3 + j] = -b[k][j];                                            // ∂r/∂ρ_0 = -b_kᵀ
      J[6 + j] = 0.f;                                                 // ∂r/∂φ_1
      J[9 + j] = w[0] * R1[j] + w[1] * R1[3 + j] + w[2] * R1[6 + j];  // ∂r/∂ρ_1 = w_kᵀ R_1
    }
  }
}

}  // namespace factor
}  // namespace cunlsdx
