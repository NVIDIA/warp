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
 * One factor per call (MotionPriorLinearize), any thread mapping. The closed-form square-root
 * information of the priors (ConstantVelocitySqrtInformation, ConstantAccelerationSqrtInformation)
 * weights them.
 *
 * States: pose_k, pose_{k+1}, vel_k, vel_{k+1} (and accel_k, accel_{k+1}); velocities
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
        for (int k = 0; k < 3; k++) {
          acc += left[k * 3 + i] * right[k * 3 + j];
        }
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
  static constexpr int kStates = 2 * kOrder;       ///< States: poses, velocities (, accelerations).
  static constexpr int kRows = kOrder * kDim;      ///< Residuals.
  static constexpr int kCols = 2 * kOrder * kDim;  ///< Jacobian columns.
};

namespace detail {

/**
 * @brief The motion-prior residual (kOrder D rows) from the twist, its J_l⁻¹ and the velocities
 * (and accelerations); the math is in the file comment.
 *
 * @param twist [in] D floats: Log(pose_k⁻¹ pose_(k+1)).
 * @param left_inverse [in] D x D floats, row-major: J_l⁻¹(twist).
 * @param vel_k, vel_k1 [in] D floats each: the velocities.
 * @param acc_k, acc_k1 [in] D floats each: the accelerations (read only for kOrder 3).
 * @param dt [in] The time step.
 * @param residual [out] kOrder D floats.
 */
template <int D, int kOrder>
__device__ __forceinline__ void MotionPriorResidual(const float *twist, const float *left_inverse,
                                                    const float *vel_k, const float *vel_k1,
                                                    const float *acc_k, const float *acc_k1,
                                                    float dt, float *residual) {
  const float half_dt2 = 0.5f * dt * dt;
#pragma unroll
  for (int i = 0; i < D; i++) {
    if constexpr (kOrder == 3) {
      residual[i] = twist[i] - dt * vel_k[i] - half_dt2 * acc_k[i];
      float acc_vel = -vel_k[i] - dt * acc_k[i];
      float acc_accel = -acc_k[i];
#pragma unroll
      for (int j = 0; j < D; j++) {
        acc_vel += left_inverse[i * D + j] * vel_k1[j];
        acc_accel += left_inverse[i * D + j] * acc_k1[j];
      }
      residual[D + i] = acc_vel;
      residual[2 * D + i] = acc_accel;
    } else {
      residual[i] = twist[i] - dt * vel_k[i];
      float acc = -vel_k[i];
#pragma unroll
      for (int j = 0; j < D; j++) {
        acc += left_inverse[i * D + j] * vel_k1[j];
      }
      residual[D + i] = acc;
    }
  }
}

/**
 * @brief Row r of the motion-prior Jacobian (2 kOrder D columns); the math is in the file
 * comment.
 *
 * @param r [in] The row, in [0, kOrder D).
 * @param left_inverse [in] D x D floats, row-major: J_l⁻¹(twist).
 * @param right_inverse [in] D x D floats, row-major: J_r⁻¹(twist).
 * @param dt [in] The time step.
 * @param row [out] 2 kOrder D floats.
 */
template <int D, int kOrder>
__device__ __forceinline__ void MotionPriorJacobianRow(int r, const float *left_inverse,
                                                       const float *right_inverse, float dt,
                                                       float *row) {
  const float half_dt2 = 0.5f * dt * dt;
  const int block = r / D, i = r % D;
#pragma unroll
  for (int j = 0; j < 2 * kOrder * D; ++j) {
    row[j] = 0.f;
  }
#pragma unroll
  for (int j = 0; j < D; ++j) {
    if (block == 0) {  // r_pose
      row[j] = -left_inverse[i * D + j];
      row[D + j] = right_inverse[i * D + j];
      row[2 * D + j] = i == j ? -dt : 0.f;
      if constexpr (kOrder == 3) {
        row[4 * D + j] = i == j ? -half_dt2 : 0.f;
      }
    } else if (block == 1) {  // r_vel
      row[2 * D + j] = i == j ? -1.f : 0.f;
      row[3 * D + j] = left_inverse[i * D + j];
      if constexpr (kOrder == 3) {
        row[4 * D + j] = i == j ? -dt : 0.f;
      }
    } else {  // r_accel
      row[4 * D + j] = i == j ? -1.f : 0.f;
      row[5 * D + j] = left_inverse[i * D + j];
    }
  }
}

}  // namespace detail

/**
 * @brief The motion prior of one factor: kOrder D residuals and their kOrder D x 2 kOrder D
 * Jacobian (the math is in the file comment).
 *
 * @tparam Group Motion-prior group policy: MotionSO2, MotionSO3, MotionSE2 or MotionSE3.
 * @tparam kOrder 2: constant velocity; 3: constant acceleration.
 * @param states [in] 2 kOrder state pointers: pose_k, pose_(k+1), vel_k, vel_(k+1) (, accel_k,
 *        accel_(k+1)); velocities and accelerations are D floats in the group's tangent layout.
 * @param dt [in] The factor's time step (> 0).
 * @param residual [out] kOrder D floats (must not be nullptr).
 * @param jacobian [out] kOrder D x 2 kOrder D floats, row-major, columns in the order of the
 *        states; or nullptr to skip it.
 */
template <class Group, int kOrder>
__device__ __forceinline__ void MotionPriorLinearize(float const *const *states, float dt,
                                                     float *residual, float *jacobian) {
  constexpr int D = Group::kDim;
  constexpr int kCols = 2 * kOrder * D;
  float twist[D], vel_k[D], vel_k1[D], acc_k[D] = {}, acc_k1[D] = {};
  Group::Twist(states[0], states[1], twist);
#pragma unroll
  for (int i = 0; i < D; ++i) {
    vel_k[i] = states[2][i];
    vel_k1[i] = states[3][i];
    if constexpr (kOrder == 3) {
      acc_k[i] = states[4][i];
      acc_k1[i] = states[5][i];
    }
  }

  float left_inverse[D * D];
  Group::LeftInverse(twist, left_inverse);
  detail::MotionPriorResidual<D, kOrder>(twist, left_inverse, vel_k, vel_k1, acc_k, acc_k1, dt,
                                         residual);
  if (jacobian == nullptr) {
    return;
  }

  float right_inverse[D * D];
  Group::RightInverse(twist, right_inverse);
#pragma unroll
  for (int r = 0; r < kOrder * D; ++r) {
    detail::MotionPriorJacobianRow<D, kOrder>(r, left_inverse, right_inverse, dt,
                                              jacobian + r * kCols);
  }
}

// ---- The square-root information S of a motion prior (Sᵀ S = M(dt) ⊗ Qc⁻¹): weight the
// factor by multiplying its residual and Jacobian by S.

/**
 * @brief The closed-form square-root information of one constant-velocity motion-prior factor.
 *
 * S = L_M(dt)ᵀ ⊗ diag(1/√qc), with L_M(dt) the lower Cholesky factor of M(dt) = [[12/dt³, -6/dt²],
 * [-6/dt², 4/dt]], so that Sᵀ S = M(dt) ⊗ Qc⁻¹. Writes every entry.
 *
 * @tparam Dim Tangent size of the motion prior's group (e.g. 1, 3 or 6).
 * @param time_step [in] The factor's dt (> 0).
 * @param qc_diag [in] Dim floats: the diagonal of the process-noise power spectral density Qc
 *        (> 0).
 * @param sqrt_information [out] (2 Dim)² floats: the row-major (2 Dim) x (2 Dim) matrix S.
 */
template <int Dim>
__device__ __forceinline__ void ConstantVelocitySqrtInformation(float time_step,
                                                                const float *qc_diag,
                                                                float *sqrt_information) {
  constexpr int N = 2 * Dim;
  const float t = time_step;
  const float inv_sqrt_t = rsqrtf(t);
  const float l11 = 2.0f * 1.7320508f * inv_sqrt_t * inv_sqrt_t * inv_sqrt_t;  // 2*sqrt(3)/t^1.5
  const float l21 = -1.7320508f * inv_sqrt_t;                                  // -sqrt(3)/sqrt(t)
  const float l22 = inv_sqrt_t;                                                // 1/sqrt(t)
  const float lm[2][2] = {{l11, 0.0f}, {l21, l22}};

  float *out = sqrt_information;
#pragma unroll
  for (int r = 0; r < N * N; r++) {
    out[r] = 0.0f;
  }

  // M(dt) = lm * lm^T (lm lower-triangular). The weighting needs S with
  // S^T S == M, i.e. S = lm^T (upper-triangular): write lm[p][q] to block
  // position (q, p), not (p, q).
#pragma unroll
  for (int p = 0; p < 2; p++)
#pragma unroll
    for (int q = 0; q < 2; q++) {
      if (lm[p][q] == 0.0f) {
        continue;
      }
      for (int i = 0; i < Dim; i++) {
        const float inv_sqrt_qc = rsqrtf(qc_diag[i]);
        out[(q * Dim + i) * N + (p * Dim + i)] = lm[p][q] * inv_sqrt_qc;
      }
    }
}

/**
 * @brief The closed-form square-root information of one constant-acceleration motion-prior
 * factor.
 *
 * S = L_M(dt)ᵀ ⊗ diag(1/√qc), with L_M(dt) the lower Cholesky factor of M(dt) = [[720/dt⁵,
 * -360/dt⁴, 60/dt³], [-360/dt⁴, 192/dt³, -36/dt²], [60/dt³, -36/dt², 9/dt]], so that Sᵀ S = M(dt) ⊗
 * Qc⁻¹. Writes every entry.
 *
 * @tparam Dim Tangent size of the motion prior's group (e.g. 1, 3 or 6).
 * @param time_step [in] The factor's dt (> 0).
 * @param qc_diag [in] Dim floats: the diagonal of the process-noise power spectral density Qc
 *        (> 0).
 * @param sqrt_information [out] (3 Dim)² floats: the row-major (3 Dim) x (3 Dim) matrix S.
 */
template <int Dim>
__device__ __forceinline__ void ConstantAccelerationSqrtInformation(float time_step,
                                                                    const float *qc_diag,
                                                                    float *sqrt_information) {
  constexpr int N = 3 * Dim;
  const float t = time_step;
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

  float *out = sqrt_information;
#pragma unroll
  for (int r = 0; r < N * N; r++) {
    out[r] = 0.0f;
  }

  // Same transpose reasoning as the constant-velocity case: write lm[p][q]
  // to block position (q, p).
#pragma unroll
  for (int p = 0; p < 3; p++)
#pragma unroll
    for (int q = 0; q < 3; q++) {
      if (lm[p][q] == 0.0f) {
        continue;
      }
      for (int i = 0; i < Dim; i++) {
        const float inv_sqrt_qc = rsqrtf(qc_diag[i]);
        out[(q * Dim + i) * N + (p * Dim + i)] = lm[p][q] * inv_sqrt_qc;
      }
    }
}

}  // namespace factor
}  // namespace cunlsdx
