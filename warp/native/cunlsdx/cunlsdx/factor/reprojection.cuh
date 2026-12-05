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
 * @file reprojection.cuh
 * @brief Pinhole projection factors (bundle adjustment and PnP) of a world_from_rig SE(3) pose
 * and, for bundle adjustment, a 3D point state, with an optional camera_from_rig pose per
 * factor. Device code only: compiles with NVRTC.
 *
 * Observations are in **normalized** image coordinates (x_n, y_n) = ((u - c_x)/f_x,
 * (v - c_y)/f_y). With the pose state T = world_from_rig = (R, t) and the optional
 * camera_from_rig E:
 *
 *     p_r = Rᵀ (P - t),   p_c = E p_r,   r = [p_c.x / p_c.z, p_c.y / p_c.z] - observation
 *
 * The pose is perturbed on the right, T Exp([φ, ρ]) (rig frame, rotation first). With
 * A = ∂(x/z, y/z)/∂p_c · E_R (2 x 3, E_R the rotation of E), row i of the Jacobian is
 * [A_i × p_r, -A_i | A_i Rᵀ]: columns 0-2 rotation, 3-5 translation, 6-8 the point. The
 * rotation columns scale with the depth p_r, not with the distance from the world origin
 * (P - t is formed first, so far-away scenes keep their precision).
 */

#pragma once

#include "cunlsdx/core/items.h"

namespace cunlsdx {
namespace factor {

namespace detail {
namespace projection {

// Internal helpers of ProjectionItem (the math is in the file comment).

/**
 * @brief Internal: the point in the rig frame p_r = Rᵀ (P - t) and in the camera frame
 * p_c = E p_r (p_c = p_r without E).
 *
 * @param world_from_rig [in] T: rows 0..2 of a row-major 4 x 4 pose (12 floats, pitch 4).
 * @param camera_from_rig [in] E: a row-major 4 x 4 pose (rows 0..2 read), or nullptr for the
 *        identity.
 * @param point_world [in] 3 floats: P in the world frame.
 * @param point_rig [out] 3 floats: p_r.
 * @param point_camera [out] 3 floats: p_c.
 */
__device__ __forceinline__ void RigAndCameraPoint(const float *__restrict__ world_from_rig,
                                                  const float *__restrict__ camera_from_rig,
                                                  const float *point_world, float *point_rig,
                                                  float *point_camera) {
  const float d0 = point_world[0] - world_from_rig[3], d1 = point_world[1] - world_from_rig[7],
              d2 = point_world[2] - world_from_rig[11];
#pragma unroll
  for (int j = 0; j < 3; ++j)
    point_rig[j] = world_from_rig[j] * d0 + world_from_rig[4 + j] * d1 + world_from_rig[8 + j] * d2;
  if (camera_from_rig != nullptr) {
#pragma unroll
    for (int i = 0; i < 3; ++i)
      point_camera[i] = camera_from_rig[i * 4 + 3] + camera_from_rig[i * 4] * point_rig[0] +
                        camera_from_rig[i * 4 + 1] * point_rig[1] +
                        camera_from_rig[i * 4 + 2] * point_rig[2];
  } else {
#pragma unroll
    for (int i = 0; i < 3; ++i) point_camera[i] = point_rig[i];
  }
}

/**
 * @brief Internal: the Jacobian rows of a valid projection (see the file comment):
 * pose_jacobian[i] = [A_i × p_r, -A_i], point_jacobian[i] = A_i Rᵀ.
 *
 * @param world_from_rig [in] T: rows 0..2 of a row-major 4 x 4 pose (12 floats, pitch 4).
 * @param camera_from_rig [in] E: a row-major 4 x 4 pose, or nullptr for the identity.
 * @param point_rig [in] 3 floats: p_r (RigAndCameraPoint).
 * @param point_camera [in] 3 floats: p_c (RigAndCameraPoint).
 * @param inv_depth [in] 1 / p_c.z (p_c.z > 0).
 * @param pose_jacobian [out] 2 rows of 6 floats: ∂r/∂[φ, ρ].
 * @param point_jacobian [out] 2 rows of 3 floats: ∂r/∂P; or nullptr to skip it (PnP).
 */
__device__ __forceinline__ void ProjectionJacobian(const float *__restrict__ world_from_rig,
                                                   const float *__restrict__ camera_from_rig,
                                                   const float *point_rig,
                                                   const float *point_camera, float inv_depth,
                                                   float (*pose_jacobian)[6],
                                                   float (*point_jacobian)[3]) {
  const float u = point_camera[0] * inv_depth, v = point_camera[1] * inv_depth;
  // J_c = inv_depth [[1, 0, -u], [0, 1, -v]].
  float A[2][3];
  if (camera_from_rig != nullptr) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      A[0][j] = inv_depth * (camera_from_rig[j] - u * camera_from_rig[8 + j]);
      A[1][j] = inv_depth * (camera_from_rig[4 + j] - v * camera_from_rig[8 + j]);
    }
  } else {
    A[0][0] = inv_depth, A[0][1] = 0.f, A[0][2] = -u * inv_depth;
    A[1][0] = 0.f, A[1][1] = inv_depth, A[1][2] = -v * inv_depth;
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float *a = A[i];
    pose_jacobian[i][0] = a[1] * point_rig[2] - a[2] * point_rig[1];
    pose_jacobian[i][1] = a[2] * point_rig[0] - a[0] * point_rig[2];
    pose_jacobian[i][2] = a[0] * point_rig[1] - a[1] * point_rig[0];
    pose_jacobian[i][3] = -a[0];
    pose_jacobian[i][4] = -a[1];
    pose_jacobian[i][5] = -a[2];
    if (point_jacobian != nullptr) {
#pragma unroll
      for (int j = 0; j < 3; ++j)
        point_jacobian[i][j] = a[0] * world_from_rig[j * 4] + a[1] * world_from_rig[j * 4 + 1] +
                               a[2] * world_from_rig[j * 4 + 2];
    }
  }
}

}  // namespace projection
}  // namespace detail

/**
 * @brief Pinhole projection residual r = p_c.xy / p_c.z - observation (2 rows) of item `item`
 * and its row-major Jacobian: 2 x 9 with a point state (bundle adjustment), 2 x 6 with a fixed
 * world point (PnP).
 *
 * The math is in the file comment. A point with p_c.z < z_threshold (behind or too close to the
 * camera) gives a zero residual and a zero Jacobian, so it does not pull the solve. Nothing is
 * written when `items.residuals` is nullptr (the Jacobian needs the residual pass); the
 * Jacobian is skipped when `items.jacobians` is nullptr. One thread per item.
 *
 * @tparam kPointState true (bundle adjustment): states pose, point; the point is a state.
 *         false (PnP): one pose state; the point comes from `points_world`.
 * @param items [in,out] The batch (FactorItems layout). States: the world_from_rig pose
 *        state_pointers[B item] (row-major 4 x 4, 16 floats) and, with kPointState, the point
 *        state_pointers[2 item + 1] (3 floats), B = 2 or 1. Writes residuals[2 item, +2) and
 *        the row-major 2 x 9 (or 2 x 6) block at jacobians[18 item] (or [12 item]).
 * @param item [in] The item to evaluate, in [0, items.num_items).
 * @param observations [in] 2 floats per factor: the observation in normalized image
 *        coordinates.
 * @param points_world [in] 3 floats per factor: the world point (PnP); unused (may be nullptr)
 *        with kPointState.
 * @param camera_from_rig [in] 16 floats per factor: a row-major 4 x 4 camera_from_rig pose; or
 *        nullptr for the identity (camera = rig).
 * @param z_threshold [in] The smallest camera-frame depth p_c.z of a valid projection (e.g.
 *        1e-3, in the units of the points).
 */
template <bool kPointState>
__device__ __forceinline__ void ProjectionItem(const FactorItems &items, int item,
                                               const float *observations, const float *points_world,
                                               const float *camera_from_rig, float z_threshold) {
  using namespace detail::projection;
  // Offsets in size_t: 16 * factor overflows int from 2^27 factors.
  const size_t factor = static_cast<size_t>(items.Factor(item));
  const size_t item_index = static_cast<size_t>(item);
  float const *const *state_pointers = items.state_pointers;
  float *residuals = items.residuals;
  float *jacobians = items.jacobians;

  constexpr int kResidualDim = 2;
  constexpr int kJacobianCols = kPointState ? 9 : 6;
  constexpr int kStates = kPointState ? 2 : 1;

  if (residuals == nullptr) return;
  // Plain loads (no __restrict__ here): in an inlined function the qualifier turns these into
  // read-only-cache loads, which measured slower for PnP than the original kernel's plain loads.
  const float *rig = state_pointers[item_index * kStates];
  float P[3];
  if constexpr (kPointState) {
    const float *pt = state_pointers[item_index * kStates + 1];
    P[0] = pt[0];
    P[1] = pt[1];
    P[2] = pt[2];
  } else {
    const float *Pw = points_world + 3 * factor;
    P[0] = Pw[0];
    P[1] = Pw[1];
    P[2] = Pw[2];
  }
  float T[12];  // world_from_rig, rows 0..2
#pragma unroll
  for (int i = 0; i < 12; i++) T[i] = rig[i];
  const float *E = camera_from_rig != nullptr ? camera_from_rig + 16 * factor : nullptr;

  float p_r[3], p_c[3];
  RigAndCameraPoint(T, E, P, p_r, p_c);
  float *res_ptr = residuals + item_index * kResidualDim;
  const bool valid = p_c[2] >= z_threshold;
  float inv_z = 0.0f;
  if (!valid) {
    res_ptr[0] = 0.0f;
    res_ptr[1] = 0.0f;
  } else {
    inv_z = __frcp_rn(p_c[2]);
    const float *obs = observations + 2 * factor;
    res_ptr[0] = p_c[0] * inv_z - obs[0];
    res_ptr[1] = p_c[1] * inv_z - obs[1];
  }

  if (jacobians == nullptr) return;
  constexpr int kJacobianBlockSize = kResidualDim * kJacobianCols;
  float *jac_ptr = jacobians + item_index * kJacobianBlockSize;
  if (!valid) {
#pragma unroll
    for (int i = 0; i < kJacobianBlockSize; i++) jac_ptr[i] = 0.0f;
    return;
  }
  float J_pose[2][6], J_point[2][3];
  ProjectionJacobian(T, E, p_r, p_c, inv_z, J_pose, kPointState ? J_point : nullptr);
#pragma unroll
  for (int i = 0; i < kResidualDim; i++) {
#pragma unroll
    for (int j = 0; j < 6; j++) jac_ptr[i * kJacobianCols + j] = J_pose[i][j];
    if constexpr (kPointState) {
#pragma unroll
      for (int j = 0; j < 3; j++) jac_ptr[i * kJacobianCols + 6 + j] = J_point[i][j];
    }
  }
}

}  // namespace factor
}  // namespace cunlsdx
