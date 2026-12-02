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
 * @file registration.cuh
 * @brief Point-cloud registration factors of one SE(3) state T = [R t; 0 1] (row-major 4 x 4,
 * 16 floats) per item and 3D points (and normals) per factor, 3 floats each:
 *   - point-to-point: r = p - T q (3 rows);
 *   - point-to-plane: r = n · (p - T q) (1 row), n the plane normal at p;
 *   - symmetric point-to-plane: r = (T⁻¹ p - T q) · (n_p + n_q) (1 row), T the half transform:
 *     zero at p = T² q.
 * Jacobians are 3 x 6 or 1 x 6 per item, row-major, columns [∂/∂φ | ∂/∂ρ] of the right
 * perturbation T Exp([φ, ρ]) (rotation first). One thread per item; inputs and outputs in the
 * FactorItems layout (cunlsdx/core/items.h): per-factor arrays are indexed by f =
 * items.Factor(item), outputs by the item; `items.residuals` and `items.jacobians` are each skipped
 * when nullptr (the Jacobian is written even without residuals). Device code only: compiles with
 * NVRTC.
 */

#pragma once

#include "cunlsdx/core/items.h"

namespace cunlsdx {
namespace factor {

/**
 * @brief Point-to-point residual r = p - (R q + t) of item `item` and its 3 x 6 Jacobian
 * [R [q]x | -R].
 *
 * T maps q's frame to p's: the residual is zero when p = T q. Derivation: T Exp([φ, ρ]) q ≈
 * T q + R ([φ]x q + ρ) = T q - R [q]x φ + R ρ, so ∂r/∂φ = R [q]x and ∂r/∂ρ = -R. One thread per
 * item.
 *
 * @param items [in,out] The batch (FactorItems layout): reads the SE(3) state
 *        state_pointers[item] (16 floats), writes residuals[3 item, +3) and the row-major 3 x 6
 *        block jacobians[18 item, +18); either output may be nullptr to skip it.
 * @param item [in] The item to evaluate, in [0, items.num_items).
 * @param p_points [in] 3 floats per factor: the point p (in the frame T maps to).
 * @param q_points [in] 3 floats per factor: the point q (in the frame T maps from).
 */
__device__ __forceinline__ void PointToPointItem(const FactorItems &items, int item,
                                                 const float *p_points, const float *q_points) {
  const int factor = items.Factor(item);
  float const *const *state_pointers = items.state_pointers;
  float *residuals = items.residuals;
  float *jacobians = items.jacobians;

  constexpr int kDim = 3;
  constexpr int kTangentDim = 6;

  // Read the SE3 transform from the state
  auto param_ptr = state_pointers[item];

  // Read observation points
  const float *p = p_points + static_cast<size_t>(factor) * kDim;
  const float *q = q_points + static_cast<size_t>(factor) * kDim;

  // Extract rotation matrix R and translation t from the SE3 transform
  // The SE(3) state is row-major 4x4: [R(3x3) | t(3x1); 0 | 1]
  float R[3][3];
  float t[3];

#pragma unroll
  for (int i = 0; i < 3; i++) {
    t[i] = param_ptr[i * 4 + 3];
#pragma unroll
    for (int j = 0; j < 3; j++) {
      R[i][j] = param_ptr[i * 4 + j];
    }
  }

  if (residuals != nullptr) {
    // Compute r = p - (R * q + t)
#pragma unroll
    for (int i = 0; i < kDim; i++) {
      float Tq_i = t[i];
#pragma unroll
      for (int j = 0; j < kDim; j++) {
        Tq_i += R[i][j] * q[j];
      }
      residuals[static_cast<size_t>(kDim) * item + i] = p[i] - Tq_i;
    }
  }

  if (jacobians != nullptr) {
    // Jacobian is 3x6 (residual dim x tangent dim), stored row-major
    // J = [R * [q]_x | -R]
    //
    // Columns 0-2: d(r)/d(omega) = R * [q]_x
    // Columns 3-5: d(r)/d(rho)   = -R
    //
    // [q]_x = [  0   -q[2]  q[1] ]
    //         [ q[2]   0   -q[0] ]
    //         [-q[1]  q[0]   0   ]

    float *jac_ptr = jacobians + static_cast<size_t>(item) * kDim * kTangentDim;

    // Compute R * [q]_x for columns 0-2.
    // Row i of R * [q]_x:
    //   col 0: R[i][1]*q[2] - R[i][2]*q[1]
    //   col 1: R[i][2]*q[0] - R[i][0]*q[2]
    //   col 2: R[i][0]*q[1] - R[i][1]*q[0]
#pragma unroll
    for (int i = 0; i < kDim; i++) {
      // Rotation Jacobian: R * [q]_x
      jac_ptr[i * kTangentDim + 0] = R[i][1] * q[2] - R[i][2] * q[1];
      jac_ptr[i * kTangentDim + 1] = R[i][2] * q[0] - R[i][0] * q[2];
      jac_ptr[i * kTangentDim + 2] = R[i][0] * q[1] - R[i][1] * q[0];

      // Translation Jacobian: -R
      jac_ptr[i * kTangentDim + 3] = -R[i][0];
      jac_ptr[i * kTangentDim + 4] = -R[i][1];
      jac_ptr[i * kTangentDim + 5] = -R[i][2];
    }
  }
}

/**
 * @brief Point-to-plane residual r = n · (p - (R q + t)) of item `item` (the signed distance of
 * T q from the plane through p with normal n) and its 1 x 6 Jacobian [n'ᵀ [q]x | -n'ᵀ],
 * n' = Rᵀ n.
 *
 * n is the plane normal at p, in p's frame (T does not rotate it): pass the normal of the target
 * cloud at p; a normal estimated at q must first be rotated into p's frame. The Jacobian is nᵀ
 * times the point-to-point Jacobian. One thread per item.
 *
 * @param items [in,out] The batch (FactorItems layout): reads the SE(3) state
 *        state_pointers[item] (16 floats), writes residuals[item] and the 6 floats
 *        jacobians[6 item, +6); either output may be nullptr to skip it.
 * @param item [in] The item to evaluate, in [0, items.num_items).
 * @param p_points [in] 3 floats per factor: the point p on the plane (in the frame T maps to).
 * @param q_points [in] 3 floats per factor: the point q (in the frame T maps from).
 * @param plane_normals [in] 3 floats per factor: the plane normal n at p, in p's frame (unit
 *        length for a metric residual).
 */
__device__ __forceinline__ void PointToPlaneItem(const FactorItems &items, int item,
                                                 const float *p_points, const float *q_points,
                                                 const float *plane_normals) {
  const int factor = items.Factor(item);
  float const *const *state_pointers = items.state_pointers;
  float *residuals = items.residuals;
  float *jacobians = items.jacobians;

  constexpr int kDim = 3;
  constexpr int kTangentDim = 6;

  // Read the SE3 transform from the state
  auto param_ptr = state_pointers[item];

  // Read observation points and normal
  const float *p = p_points + static_cast<size_t>(factor) * kDim;
  const float *q = q_points + static_cast<size_t>(factor) * kDim;
  const float *nq = plane_normals + static_cast<size_t>(factor) * kDim;

  // Extract rotation matrix R and translation t from the SE3 transform
  // The SE(3) state is row-major 4x4: [R(3x3) | t(3x1); 0 | 1]
  float R[3][3];
  float t[3];

#pragma unroll
  for (int i = 0; i < 3; i++) {
    t[i] = param_ptr[i * 4 + 3];
#pragma unroll
    for (int j = 0; j < 3; j++) {
      R[i][j] = param_ptr[i * 4 + j];
    }
  }

  if (residuals != nullptr) {
    // Compute r = Nq . (p - (R * q + t))
    float r = 0.0f;
#pragma unroll
    for (int i = 0; i < kDim; i++) {
      float diff_i = p[i] - t[i];
#pragma unroll
      for (int j = 0; j < kDim; j++) {
        diff_i -= R[i][j] * q[j];
      }
      r += nq[i] * diff_i;
    }
    residuals[item] = r;
  }

  if (jacobians != nullptr) {
    // Jacobian is 1x6 (residual dim x tangent dim), stored row-major
    // J = Nq^T * [R * [q]_x | -R] = [n'^T * [q]_x | -n'^T]
    // where n' = R^T * Nq (normal rotated into body frame)

    // Compute n' = R^T * Nq
    // n'[j] = sum_i R[i][j] * Nq[i]
    float np[3];
#pragma unroll
    for (int j = 0; j < kDim; j++) {
      np[j] = 0.0f;
#pragma unroll
      for (int i = 0; i < kDim; i++) {
        np[j] += R[i][j] * nq[i];
      }
    }

    float *jac_ptr = jacobians + static_cast<size_t>(item) * kTangentDim;

    // Rotation Jacobian: n'^T * [q]_x
    //   col 0: np[1]*q[2] - np[2]*q[1]
    //   col 1: np[2]*q[0] - np[0]*q[2]
    //   col 2: np[0]*q[1] - np[1]*q[0]
    jac_ptr[0] = np[1] * q[2] - np[2] * q[1];
    jac_ptr[1] = np[2] * q[0] - np[0] * q[2];
    jac_ptr[2] = np[0] * q[1] - np[1] * q[0];

    // Translation Jacobian: -n'^T
    jac_ptr[3] = -np[0];
    jac_ptr[4] = -np[1];
    jac_ptr[5] = -np[2];
  }
}

/**
 * @brief Symmetric point-to-plane residual r = (T⁻¹ p - T q) · N of item `item`, N = n_p + n_q,
 * and its 1 x 6 Jacobian [n_Rᵀ [q]x + Nᵀ [u]x | -(n_R + N)ᵀ], with n_R = Rᵀ N and
 * u = T⁻¹ p = Rᵀ (p - t).
 *
 * T is the half transform: the residual is zero when T⁻¹ p = T q, i.e. p = T² q. T² maps q's frame
 * to p's, the same direction as the point-to-point and point-to-plane T (zero at p = T q), so
 * the full transform of a symmetric solve is T². Derivation, right perturbation T Exp([φ, ρ]):
 * ∂(T q)/∂[φ, ρ] = [-R [q]x | R] and, with (T Exp(δ))⁻¹ = Exp(-δ) T⁻¹,
 * ∂(T⁻¹ p)/∂[φ, ρ] = [[u]x | -I]. One thread per item.
 *
 * @param items [in,out] The batch (FactorItems layout): reads the SE(3) state
 *        state_pointers[item] (16 floats, row-major 4 x 4 half transform T), writes
 *        residuals[item] and the 6 floats jacobians[6 item, +6); either output may be nullptr
 *        to skip it.
 * @param item [in] The item to evaluate, in [0, items.num_items).
 * @param p_points [in] 3 floats per factor: the point p (target frame).
 * @param q_points [in] 3 floats per factor: the point q (source frame).
 * @param p_normals [in] 3 floats per factor: the surface normal n_p at p.
 * @param q_normals [in] 3 floats per factor: the surface normal n_q at q.
 */
__device__ __forceinline__ void SymmetricPointToPlaneItem(const FactorItems &items, int item,
                                                          const float *p_points,
                                                          const float *q_points,
                                                          const float *p_normals,
                                                          const float *q_normals) {
  const int factor = items.Factor(item);
  constexpr int kDim = 3;
  constexpr int kTangentDim = 6;

  const float *pose = items.state_pointers[item];  // row-major 4 x 4: [R t; 0 1]
  const float *p = p_points + static_cast<size_t>(factor) * kDim;
  const float *q = q_points + static_cast<size_t>(factor) * kDim;
  const float *n_p = p_normals + static_cast<size_t>(factor) * kDim;
  const float *n_q = q_normals + static_cast<size_t>(factor) * kDim;

  float R[3][3], t[3];
#pragma unroll
  for (int i = 0; i < 3; i++) {
    t[i] = pose[i * 4 + 3];
#pragma unroll
    for (int j = 0; j < 3; j++) R[i][j] = pose[i * 4 + j];
  }

  float N[3];  // combined normal n_p + n_q
#pragma unroll
  for (int i = 0; i < kDim; i++) N[i] = n_p[i] + n_q[i];

  float Tq[3];  // T q = R q + t
#pragma unroll
  for (int i = 0; i < kDim; i++) {
    Tq[i] = t[i];
#pragma unroll
    for (int j = 0; j < kDim; j++) Tq[i] += R[i][j] * q[j];
  }

  float u[3];  // T⁻¹ p = Rᵀ (p - t)
#pragma unroll
  for (int j = 0; j < kDim; j++) {
    u[j] = 0.0f;
#pragma unroll
    for (int i = 0; i < kDim; i++) u[j] += R[i][j] * (p[i] - t[i]);
  }

  if (items.residuals != nullptr) {
    float r = 0.0f;
#pragma unroll
    for (int i = 0; i < kDim; i++) r += N[i] * (u[i] - Tq[i]);
    items.residuals[item] = r;
  }

  if (items.jacobians != nullptr) {
    float n_R[3];  // Rᵀ N
#pragma unroll
    for (int j = 0; j < kDim; j++) {
      n_R[j] = 0.0f;
#pragma unroll
      for (int i = 0; i < kDim; i++) n_R[j] += R[i][j] * N[i];
    }
    float *jacobian = items.jacobians + static_cast<size_t>(item) * kTangentDim;
    // Rotation columns: n_Rᵀ [q]x + Nᵀ [u]x, with aᵀ [b]x = (a × b)ᵀ:
    //   col 0: a[1] b[2] - a[2] b[1], col 1: a[2] b[0] - a[0] b[2], col 2: a[0] b[1] - a[1] b[0].
    jacobian[0] = (n_R[1] * q[2] - n_R[2] * q[1]) + (N[1] * u[2] - N[2] * u[1]);
    jacobian[1] = (n_R[2] * q[0] - n_R[0] * q[2]) + (N[2] * u[0] - N[0] * u[2]);
    jacobian[2] = (n_R[0] * q[1] - n_R[1] * q[0]) + (N[0] * u[1] - N[1] * u[0]);
    // Translation columns: -(n_R + N)ᵀ.
    jacobian[3] = -(n_R[0] + N[0]);
    jacobian[4] = -(n_R[1] + N[1]);
    jacobian[5] = -(n_R[2] + N[2]);
  }
}

}  // namespace factor
}  // namespace cunlsdx
