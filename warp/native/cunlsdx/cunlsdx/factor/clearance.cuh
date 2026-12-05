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
 * @file clearance.cuh
 * @brief Clearance factors: c = radius + margin - ‖p - o‖ for the position p of a pose state
 * and an obstacle (center o, radius) per factor; c > 0 means the pose is closer than
 * radius + margin (the factor is meant as an inequality constraint c <= 0). One item per thread:
 * each struct's Item writes the residual and Jacobian row to a per-thread output row. Device code
 * only: compiles with NVRTC.
 */

#pragma once

#include "cunlsdx/core/memory.cuh"

namespace cunlsdx {
namespace factor {

/**
 * @brief Clearance of an SE(2) pose from a disk: obstacle [o_x, o_y, radius] (3 floats); Jacobian 1
 * x 3 in the tangent order [v_x, v_y, θ].
 */
struct SE2DiskClearance {
  static constexpr int kObstacleSize = 3;  ///< Floats per obstacle: [o_x, o_y, radius].
  static constexpr int kColumns = 3;       ///< Jacobian columns: the SE(2) tangent [v_x, v_y, θ].
  float margin;  ///< Safety distance added to every obstacle radius (same unit as positions, >= 0).

  /**
   * @brief The clearance c = radius + margin - ‖p - o‖ of one item and, with kJacobian, its
   * Jacobian row.
   *
   * One thread per item; the caller passes the item's state and the obstacle of its factor
   * (obstacles + kObstacleSize items.Factor(item)) and copies `output_row` into the FactorItems
   * layout (residual, then the Jacobian row). Right perturbation, d = p - o: ∂c/∂δv = -(dᵀ / ‖d‖)
   * R, ∂c/∂δθ = 0. When p = o the direction is undefined and the translation columns are 0.
   *
   * @tparam kJacobian Whether to write the Jacobian row.
   * @param pose [in] 9 floats, row-major 3 x 3 transform [R t; 0 1]: the item's SE(2) state; p is
   *        its translation.
   * @param obstacle [in] kObstacleSize floats: [o_x, o_y, radius], the disk center o and its
   *        radius.
   * @param output_row [out] 1 + kColumns floats: c at output_row[0] and, with kJacobian, the 1 x 3
   *        Jacobian row at output_row[1, 1 + kColumns) (only output_row[0] without kJacobian).
   */
  template <bool kJacobian>
  __device__ __forceinline__ void Item(const float *pose, const float *obstacle,
                                       float *output_row) const {
    // SE(2) storage: [c, -s, x; s, c, y; 0 0 1].
    const float c = LoadReadOnly(pose), s = LoadReadOnly(pose + 3);
    const float d[2] = {LoadReadOnly(pose + 2) - LoadReadOnly(obstacle),
                        LoadReadOnly(pose + 5) - LoadReadOnly(obstacle + 1)};
    const float dist = sqrtf(d[0] * d[0] + d[1] * d[1]);
    const float radius = LoadReadOnly(obstacle + 2);
    output_row[0] = radius + margin - dist;
    if constexpr (kJacobian) {
      // ∂c/∂δv = -(dᵀ / ‖d‖) R, ∂c/∂δθ = 0.
      const float u0 = dist > 0.f ? d[0] / dist : 0.f, u1 = dist > 0.f ? d[1] / dist : 0.f;
      output_row[1] = -(u0 * c + u1 * s);
      output_row[2] = -(-u0 * s + u1 * c);
      output_row[3] = 0.f;
    }
  }
};

/**
 * @brief Clearance of an SE(3) pose from a sphere: obstacle [o_x, o_y, o_z, radius] (4 floats);
 * Jacobian 1 x 6 in the tangent order [φ, ρ].
 */
struct SE3SphereClearance {
  static constexpr int kObstacleSize = 4;  ///< Floats per obstacle: [o_x, o_y, o_z, radius].
  static constexpr int kColumns = 6;       ///< Jacobian columns: the SE(3) tangent [φ, ρ].
  float margin;  ///< Safety distance added to every obstacle radius (same unit as positions, >= 0).

  /**
   * @brief The clearance c = radius + margin - ‖p - o‖ of one item and, with kJacobian, its
   * Jacobian row.
   *
   * One thread per item; the caller passes the item's state and the obstacle of its factor
   * (obstacles + kObstacleSize items.Factor(item)) and copies `output_row` into the FactorItems
   * layout (residual, then the Jacobian row). Right perturbation, d = p - o: ∂c/∂δφ = 0, ∂c/∂δρ =
   * -(dᵀ / ‖d‖) R. When p = o the direction is undefined and the translation columns are 0.
   *
   * @tparam kJacobian Whether to write the Jacobian row.
   * @param pose [in] 16 floats, row-major 4 x 4 transform [R t; 0 1] (rows 0..2 read): the item's
   *        SE(3) state; p is its translation.
   * @param obstacle [in] kObstacleSize floats: [o_x, o_y, o_z, radius], the sphere center o and its
   *        radius.
   * @param output_row [out] 1 + kColumns floats: c at output_row[0] and, with kJacobian, the 1 x 6
   *        Jacobian row at output_row[1, 1 + kColumns) (only output_row[0] without kJacobian).
   */
  template <bool kJacobian>
  __device__ __forceinline__ void Item(const float *pose, const float *obstacle,
                                       float *output_row) const {
    // SE(3) storage: row-major 4x4, t in column 3.
    float d[3], R[9];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      d[i] = LoadReadOnly(pose + 4 * i + 3) - LoadReadOnly(obstacle + i);
#pragma unroll
      for (int j = 0; j < 3; ++j) R[3 * i + j] = LoadReadOnly(pose + 4 * i + j);
    }
    const float dist = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    const float radius = LoadReadOnly(obstacle + 3);
    output_row[0] = radius + margin - dist;
    if constexpr (kJacobian) {
      // Tangent [φ, ρ]: ∂c/∂δφ = 0, ∂c/∂δρ = -(dᵀ / ‖d‖) R.
      const float inv = dist > 0.f ? 1.f / dist : 0.f;
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        output_row[1 + j] = 0.f;
        output_row[4 + j] = -inv * (d[0] * R[j] + d[1] * R[3 + j] + d[2] * R[6 + j]);
      }
    }
  }
};

}  // namespace factor
}  // namespace cunlsdx
