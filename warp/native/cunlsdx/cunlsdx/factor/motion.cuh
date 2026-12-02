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
 * @file motion.cuh
 * @brief Constant-velocity (order 2) and constant-acceleration (order 3) motion
 * priors of SO(2), SO(3), SE(2) and SE(3). Device code only: compiles with NVRTC.
 *
 * States per item: pose_k, pose_{k+1}, vel_k, vel_{k+1} (and accel_k, accel_{k+1}); velocities
 * and accelerations are vectors in the group's tangent layout. With twist = Log(pose_k⁻¹
 * pose_{k+1}), J_l⁻¹ and J_r⁻¹ of the twist and the factor's dt:
 *   r_pose  = twist - dt vel_k (- dt²/2 accel_k)
 *   r_vel   = J_l⁻¹ vel_{k+1} - vel_k (- dt accel_k)
 *   r_accel = J_l⁻¹ accel_{k+1} - accel_k
 * Jacobian columns [pose_k, pose_{k+1}, vel_k, vel_{k+1}(, accel_k, accel_{k+1})]:
 * ∂r_pose/∂pose_k = -J_l⁻¹, ∂r_pose/∂pose_{k+1} = J_r⁻¹; the pose blocks of r_vel and r_accel
 * are treated as zero (a documented simplification).
 */

#pragma once

#include "cunlsdx/core/items.h"
#include "cunlsdx/lie/lie.cuh"

namespace cunlsdx {
namespace factor {

// Group policies of the motion priors: kDim (tangent size), Twist (Log(left⁻¹ right) of two pose
// states) and the kDim x kDim J_l⁻¹ / J_r⁻¹ of a twist (row-major).

/**
 * @brief Motion-prior group policy of SO(2): poses are row-major 2 x 2 rotations, tangent [θ].
 *
 * Abelian: J_l⁻¹ = J_r⁻¹ = 1.
 */
struct MotionSO2 {
  static constexpr int kDim = 1;  ///< Tangent size.
  /**
   * @brief The twist Log(leftᵀ right) of two consecutive poses.
   *
   * @param left [in] 4 floats, row-major 2 x 2 rotation: pose_k.
   * @param right [in] 4 floats, row-major 2 x 2 rotation: pose_(k+1).
   * @param twist [out] 1 float: Log(leftᵀ right).
   */
  __device__ static void Twist(const float *left, const float *right, float *twist) {
    // L^T R; Log = atan2 of its column 0.
    const float c = left[0] * right[0] + left[2] * right[2];
    const float s = left[1] * right[0] + left[3] * right[2];
    twist[0] = atan2f(s, c);
  }
  /**
   * @brief The inverse left Jacobian J_l⁻¹(twist) = 1 of a twist.
   *
   * @param twist [in] 1 float: the twist (from Twist).
   * @param jacobian [out] 1 x 1 float, row-major: J_l⁻¹(twist) = 1.
   */
  __device__ static void LeftInverse(const float * /*twist*/, float *jacobian) {
    jacobian[0] = 1.f;
  }
  /**
   * @brief The inverse right Jacobian J_r⁻¹(twist) = 1 of a twist.
   *
   * @param twist [in] 1 float: the twist (from Twist).
   * @param jacobian [out] 1 x 1 float, row-major: J_r⁻¹(twist) = 1.
   */
  __device__ static void RightInverse(const float * /*twist*/, float *jacobian) {
    jacobian[0] = 1.f;
  }
};

/**
 * @brief Motion-prior group policy of SO(3): poses are row-major 3 x 3 rotations, tangent [φ].
 */
struct MotionSO3 {
  static constexpr int kDim = 3;  ///< Tangent size.
  /**
   * @brief The twist Log(leftᵀ right) of two consecutive poses.
   *
   * @param left [in] 9 floats, row-major 3 x 3 rotation: pose_k.
   * @param right [in] 9 floats, row-major 3 x 3 rotation: pose_(k+1).
   * @param twist [out] 3 floats: Log(leftᵀ right).
   */
  __device__ static void Twist(const float *left, const float *right, float *twist) {
    float rel[9];  // L^T R
#pragma unroll
    for (int i = 0; i < 3; i++) {
#pragma unroll
      for (int j = 0; j < 3; j++) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 3; k++) acc += left[k * 3 + i] * right[k * 3 + j];
        rel[i * 3 + j] = acc;
      }
    }
    lie::SO3Log(rel, 3, twist);
  }
  /**
   * @brief The inverse left Jacobian J_l⁻¹(twist) of a twist.
   *
   * @param twist [in] 3 floats: the twist (from Twist).
   * @param jacobian [out] 3 x 3 floats, row-major: J_l⁻¹(twist).
   */
  __device__ static void LeftInverse(const float *twist, float *jacobian) {
    lie::SO3LeftJacobianInverse(twist, jacobian, 3);
  }
  /**
   * @brief The inverse right Jacobian J_r⁻¹(twist) = J_l⁻¹(-twist) of a twist.
   *
   * @param twist [in] 3 floats: the twist (from Twist).
   * @param jacobian [out] 3 x 3 floats, row-major: J_r⁻¹(twist) = J_l⁻¹(-twist).
   */
  __device__ static void RightInverse(const float *twist, float *jacobian) {
    const float m[3] = {-twist[0], -twist[1], -twist[2]};  // J_r^{-1}(x) = J_l^{-1}(-x)
    lie::SO3LeftJacobianInverse(m, jacobian, 3);
  }
};

/**
 * @brief Motion-prior group policy of SE(2): poses are row-major 3 x 3 transforms, tangent [v_x,
 * v_y, θ].
 */
struct MotionSE2 {
  static constexpr int kDim = 3;  ///< Tangent size [v_x, v_y, θ].
  /**
   * @brief The twist Log(left⁻¹ right) of two consecutive poses.
   *
   * @param left [in] 9 floats, row-major 3 x 3 transform: pose_k.
   * @param right [in] 9 floats, row-major 3 x 3 transform: pose_(k+1).
   * @param twist [out] 3 floats: Log(left⁻¹ right).
   */
  __device__ static void Twist(const float *left, const float *right, float *twist) {
    const float l00 = left[0], l01 = left[1], l02 = left[2];
    const float l10 = left[3], l11 = left[4], l12 = left[5];
    const float i02 = -(l00 * l02 + l10 * l12);
    const float i12 = -(l01 * l02 + l11 * l12);
    const float r00 = right[0], r01 = right[1], r02 = right[2];
    const float r10 = right[3], r11 = right[4], r12 = right[5];
    const float rel[9] = {l00 * r00 + l10 * r10,
                          l00 * r01 + l10 * r11,
                          l00 * r02 + l10 * r12 + i02,
                          l01 * r00 + l11 * r10,
                          l01 * r01 + l11 * r11,
                          l01 * r02 + l11 * r12 + i12,
                          0.0f,
                          0.0f,
                          1.0f};
    lie::SE2Log(rel, twist);
  }
  /**
   * @brief The inverse left Jacobian J_l⁻¹(twist) = J_r⁻¹(-twist) of a twist.
   *
   * @param twist [in] 3 floats: the twist (from Twist).
   * @param jacobian [out] 3 x 3 floats, row-major: J_l⁻¹(twist) = J_r⁻¹(-twist).
   */
  __device__ static void LeftInverse(const float *twist, float *jacobian) {
    lie::SE2RightJacobianInverse(-twist[0], -twist[1], -twist[2],
                                 jacobian);  // J_l^{-1}(x) = J_r^{-1}(-x)
  }
  /**
   * @brief The inverse right Jacobian J_r⁻¹(twist) of a twist.
   *
   * @param twist [in] 3 floats: the twist (from Twist).
   * @param jacobian [out] 3 x 3 floats, row-major: J_r⁻¹(twist).
   */
  __device__ static void RightInverse(const float *twist, float *jacobian) {
    lie::SE2RightJacobianInverse(twist[0], twist[1], twist[2], jacobian);
  }
};

/**
 * @brief Motion-prior group policy of SE(3): poses are row-major 4 x 4 transforms (row 3 not read),
 * tangent [φ, ρ].
 */
struct MotionSE3 {
  static constexpr int kDim = 6;  ///< Tangent size [φ, ρ].
  /**
   * @brief The twist Log(left⁻¹ right) of two consecutive poses.
   *
   * @param left [in] 16 floats, row-major 4 x 4 transform (rows 0..2 read): pose_k.
   * @param right [in] 16 floats, row-major 4 x 4 transform (rows 0..2 read): pose_(k+1).
   * @param twist [out] 6 floats: Log(left⁻¹ right).
   */
  __device__ static void Twist(const float *left, const float *right, float *twist) {
    const float l00 = left[0], l01 = left[1], l02 = left[2], l03 = left[3];
    const float l10 = left[4], l11 = left[5], l12 = left[6], l13 = left[7];
    const float l20 = left[8], l21 = left[9], l22 = left[10], l23 = left[11];
    const float i03 = -(l00 * l03 + l10 * l13 + l20 * l23);
    const float i13 = -(l01 * l03 + l11 * l13 + l21 * l23);
    const float i23 = -(l02 * l03 + l12 * l13 + l22 * l23);
    const float r00 = right[0], r01 = right[1], r02 = right[2], r03 = right[3];
    const float r10 = right[4], r11 = right[5], r12 = right[6], r13 = right[7];
    const float r20 = right[8], r21 = right[9], r22 = right[10], r23 = right[11];
    const float rel[12] = {
        l00 * r00 + l10 * r10 + l20 * r20, l00 * r01 + l10 * r11 + l20 * r21,
        l00 * r02 + l10 * r12 + l20 * r22, l00 * r03 + l10 * r13 + l20 * r23 + i03,
        l01 * r00 + l11 * r10 + l21 * r20, l01 * r01 + l11 * r11 + l21 * r21,
        l01 * r02 + l11 * r12 + l21 * r22, l01 * r03 + l11 * r13 + l21 * r23 + i13,
        l02 * r00 + l12 * r10 + l22 * r20, l02 * r01 + l12 * r11 + l22 * r21,
        l02 * r02 + l12 * r12 + l22 * r22, l02 * r03 + l12 * r13 + l22 * r23 + i23};
    lie::SE3Log(rel, 4, twist);  // reads rows 0..2 only
  }
  /**
   * @brief The inverse left Jacobian J_l⁻¹(twist) of a twist.
   *
   * @param twist [in] 6 floats: the twist (from Twist).
   * @param jacobian [out] 6 x 6 floats, row-major: J_l⁻¹(twist).
   */
  __device__ static void LeftInverse(const float *twist, float *jacobian) {
    lie::SE3LeftJacobianInverse(twist, jacobian, 6);
  }
  /**
   * @brief The inverse right Jacobian J_r⁻¹(twist) = J_l⁻¹(-twist) of a twist.
   *
   * @param twist [in] 6 floats: the twist (from Twist).
   * @param jacobian [out] 6 x 6 floats, row-major: J_r⁻¹(twist) = J_l⁻¹(-twist).
   */
  __device__ static void RightInverse(const float *twist, float *jacobian) {
    const float m[6] = {-twist[0], -twist[1], -twist[2], -twist[3], -twist[4], -twist[5]};
    lie::SE3LeftJacobianInverse(m, jacobian, 6);  // J_r^{-1}(x) = J_l^{-1}(-x)
  }
};

/**
 * @brief Compile-time sizes of a motion prior of group policy Group and order kOrder.
 *
 * @tparam Group Motion-prior group policy: MotionSO2, MotionSO3, MotionSE2 or MotionSE3.
 * @tparam kOrder 2: constant velocity; 3: constant acceleration.
 */
template <class Group, int kOrder>
struct MotionPriorShape {
  static constexpr int kDim = Group::kDim;         ///< Tangent size D.
  static constexpr int kRows = kOrder * kDim;      ///< Residuals per item.
  static constexpr int kCols = 2 * kOrder * kDim;  ///< Jacobian columns per item.
  static constexpr int kRowStride = kCols | 1;     ///< Staging row stride (odd: no bank conflicts).
  static constexpr int kStageFloats = 32 * kRowStride;  ///< Staging floats per warp.
};

/**
 * @brief The motion prior of the 32 consecutive items warp_first .. warp_first + 31: residuals and,
 * with kJacobian, Jacobians.
 *
 * Warp scope: every lane of the warp must call it (no early return before the call); lane
 * threadIdx.x % 32 evaluates item warp_first + lane (1D thread blocks), and lanes past
 * items.num_items only take part in the stores. Item t reads its 2 kOrder states at
 * state_pointers[2 kOrder t ..] (pose_k, pose_(k+1), vel_k, vel_(k+1)(, accel_k, accel_(k+1))) and
 * the time step of factor items.Factor(t). Rows are written one at a time through `stage` with
 * coalesced stores (WriteWarpRows). The row loops are fully unrolled so the D x D matrices stay in
 * registers.
 *
 * @tparam Group Motion-prior group policy: MotionSO2, MotionSO3, MotionSE2 or MotionSE3.
 * @tparam kOrder 2: constant velocity; 3: constant acceleration.
 * @tparam kJacobian Whether to write the Jacobians (false: residuals only).
 * @param items [in] The batch: its item count and factor map are read.
 * @param time_steps [in] One dt per factor (> 0), indexed by items.Factor(t).
 * @param state_pointers [in] items.state_pointers (2 kOrder per item), passed separately so the
 *        calling kernel can restrict-qualify it.
 * @param residuals [out] items.residuals: kRows floats per item (passed separately, as above).
 * @param jacobians [out] items.jacobians: kRows x kCols floats per item, row-major (passed
 *        separately, as above); only written with kJacobian.
 * @param warp_first [in] First item of this warp, e.g. blockIdx.x * blockDim.x + 32 * warp.
 * @param stage [in,out] MotionPriorShape<Group, kOrder>::kStageFloats floats of shared memory owned
 *        by this warp: scratch for the coalesced stores.
 */
template <class Group, int kOrder, bool kJacobian>
__device__ __forceinline__ void MotionPriorWarp(const FactorItems &items, const float *time_steps,
                                                float const *const *state_pointers,
                                                float *residuals, float *jacobians, int warp_first,
                                                float *stage) {
  using Shape = MotionPriorShape<Group, kOrder>;
  constexpr int D = Shape::kDim;
  constexpr int kRows = Shape::kRows;
  constexpr int kCols = Shape::kCols;
  constexpr int kRowStride = Shape::kRowStride;
  const int lane = threadIdx.x & 31;
  const int count = min(32, items.num_items - warp_first);
  if (count <= 0) return;  // whole warp past the end
  const int t = warp_first + lane;

  // --- Inputs (zeros for lanes past the end; their outputs are not written) ---
  float tw[D] = {}, vel_k[D] = {}, vel_k1[D] = {}, acc_k[D] = {}, acc_k1[D] = {};
  float dt = 0.f;
  if (lane < count) {
    float const *const *s = state_pointers + 2 * kOrder * static_cast<size_t>(t);
    Group::Twist(s[0], s[1], tw);
#pragma unroll
    for (int i = 0; i < D; ++i) {
      vel_k[i] = s[2][i];
      vel_k1[i] = s[3][i];
      if constexpr (kOrder == 3) {
        acc_k[i] = s[4][i];
        acc_k1[i] = s[5][i];
      }
    }
    dt = time_steps[items.Factor(t)];
  }
  const float half_dt2 = 0.5f * dt * dt;

  // --- Residual ---
  float Jli[D * D];
  Group::LeftInverse(tw, Jli);
  float res[kRows];
#pragma unroll
  for (int i = 0; i < D; i++) {
    if constexpr (kOrder == 3) {
      res[i] = tw[i] - dt * vel_k[i] - half_dt2 * acc_k[i];
      float acc_vel = -vel_k[i] - dt * acc_k[i];
      float acc_accel = -acc_k[i];
#pragma unroll
      for (int j = 0; j < D; j++) {
        acc_vel += Jli[i * D + j] * vel_k1[j];
        acc_accel += Jli[i * D + j] * acc_k1[j];
      }
      res[D + i] = acc_vel;
      res[2 * D + i] = acc_accel;
    } else {
      res[i] = tw[i] - dt * vel_k[i];
      float acc = -vel_k[i];
#pragma unroll
      for (int j = 0; j < D; j++) acc += Jli[i * D + j] * vel_k1[j];
      res[D + i] = acc;
    }
  }
  WriteWarpRows<kCols, kRowStride>(stage, lane, res, kRows, count,
                                   residuals + static_cast<size_t>(warp_first) * kRows, kRows);
  if constexpr (!kJacobian) return;

  // --- Jacobian, one row at a time ---
  float Jri[D * D];
  Group::RightInverse(tw, Jri);
  float *jac_base = jacobians + static_cast<size_t>(warp_first) * kRows * kCols;
  float row[kCols];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const int block = r / D, i = r % D;
#pragma unroll
    for (int j = 0; j < kCols; ++j) row[j] = 0.f;
#pragma unroll
    for (int j = 0; j < D; ++j) {
      if (block == 0) {  // r_pose
        row[j] = -Jli[i * D + j];
        row[D + j] = Jri[i * D + j];
        row[2 * D + j] = i == j ? -dt : 0.f;
        if constexpr (kOrder == 3) row[4 * D + j] = i == j ? -half_dt2 : 0.f;
      } else if (block == 1) {  // r_vel
        row[2 * D + j] = i == j ? -1.f : 0.f;
        row[3 * D + j] = Jli[i * D + j];
        if constexpr (kOrder == 3) row[4 * D + j] = i == j ? -dt : 0.f;
      } else {  // r_accel
        row[4 * D + j] = i == j ? -1.f : 0.f;
        row[5 * D + j] = Jli[i * D + j];
      }
    }
    WriteWarpRows<kCols, kRowStride>(stage, lane, row, kCols, count, jac_base + r * kCols,
                                     kRows * kCols);
  }
}

}  // namespace factor
}  // namespace cunlsdx
