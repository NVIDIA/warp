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
 * @file step_defect.cuh
 * @brief Euler step defects of rigid-body motion: r = Log((X Exp(step))⁻¹ Y)
 * between consecutive poses X, Y (SE(2), SE(3)) with right perturbations,
 * and their Jacobians:
 *   ∂r/∂X = -J_l⁻¹(r) Ad(E⁻¹),  ∂r/∂Y = J_r⁻¹(r),  ∂r/∂step = -J_l⁻¹(r) J_r(step),
 * E = Exp(step); a dynamics factor chains ∂step/∂(its inputs) (step = dt ξ).
 * RigidBodyPoseRow is the pose row of the quadrotor and quadruped factors.
 * Device code only: compiles with NVRTC.
 */

#pragma once

#include "cunlsdx/core/memory.cuh"
#include "cunlsdx/lie/se2.cuh"
#include "cunlsdx/lie/se3.cuh"
#include "cunlsdx/lie/so3.cuh"

namespace cunlsdx {
namespace lie {

namespace detail {

/**
 * @brief The SE(2) Euler step defect r = Log((X Exp(step))⁻¹ Y) between consecutive poses X, Y.
 *
 * Zero when Y = X Exp(step): the residual of a dynamics factor that predicts the next pose from a
 * body-frame step (typically step = dt ξ). Also returns E = Exp(step), which
 * SE2StepDefectJacobianInit needs.
 *
 * @param pose [in] X, the pose at the start of the step.
 * @param next_pose [in] Y, the pose at the end of the step.
 * @param step [in] 3 floats: the SE(2) tangent step = [v_x, v_y, θ], body frame of X.
 * @param step_exp [out] E = Exp(step).
 * @param defect [out] 3 floats: r = Log((X E)⁻¹ Y) = [v_x, v_y, θ]. Must not overlap `step`.
 */
__device__ __forceinline__ void SE2StepDefect(const SE2Element &pose, const SE2Element &next_pose,
                                              const float *step, SE2Element *step_exp,
                                              float *defect) {
  float E9[9];
  SE2Exp(step, E9);
  *step_exp = {E9[0], E9[3], E9[2], E9[5]};
  const SE2Element D = SE2Compose(SE2Inverse(SE2Compose(pose, *step_exp)), next_pose);
  const float D9[9] = {D.c, -D.s, D.x, D.s, D.c, D.y, 0.f, 0.f, 1.f};
  SE2Log(D9, defect);
}

/**
 * @brief The matrices the Jacobians of the SE(2) step defect r are built from, all contiguous
 * row-major 3 x 3.
 *
 * ∂r/∂X = -J_l⁻¹(r) Ad(E⁻¹), ∂r/∂Y = J_r⁻¹(r), ∂r/∂step = -J_l⁻¹(r) J_r(step), E = Exp(step).
 * Filled once per factor by SE2StepDefectJacobianInit; read row by row by SE2StepDefectRow.
 */
struct SE2StepDefectJacobian {
  float Jl_inv[9];   ///< J_l⁻¹(r), the inverse left Jacobian at the defect.
  float Jr_inv[9];   ///< J_r⁻¹(r), the inverse right Jacobian at the defect (= ∂r/∂Y).
  float Jr_step[9];  ///< J_r(step), the right Jacobian at the step.
  float Ad[9];       ///< Ad(E⁻¹), the SE(2) adjoint of the inverse step exponential.
};

/**
 * @brief Fills the Jacobian matrices of an SE(2) step defect from the outputs of SE2StepDefect.
 *
 * Call it after SE2StepDefect, with the same step, when the Jacobian is needed.
 *
 * @param defect [in] 3 floats: r from SE2StepDefect.
 * @param step [in] 3 floats: the step passed to SE2StepDefect.
 * @param step_exp [in] E = Exp(step) from SE2StepDefect.
 * @param jacobian [out] The four 3 x 3 matrices.
 */
__device__ __forceinline__ void SE2StepDefectJacobianInit(const float *defect, const float *step,
                                                          const SE2Element &step_exp,
                                                          SE2StepDefectJacobian *jacobian) {
  const float *r = defect;
  SE2RightJacobianInverse(-r[0], -r[1], -r[2], jacobian->Jl_inv);  // J_l^{-1}(r) = J_r^{-1}(-r)
  SE2RightJacobianInverse(r[0], r[1], r[2], jacobian->Jr_inv);
  SE2RightJacobian(step[0], step[1], step[2], jacobian->Jr_step);
  const SE2Element Ei = SE2Inverse(step_exp);
  const float Ad[9] = {Ei.c, -Ei.s, Ei.y, Ei.s, Ei.c, -Ei.x, 0.f, 0.f, 1.f};
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    jacobian->Ad[k] = Ad[k];
  }
}

/**
 * @brief Row i of the three Jacobians of the SE(2) step defect: ∂r_i/∂X, dt ∂r_i/∂step and
 * ∂r_i/∂Y.
 *
 * ∂r_i/∂X = -(J_l⁻¹ Ad(E⁻¹))_i, ∂r_i/∂step = -(J_l⁻¹ J_r(step))_i, ∂r_i/∂Y = (J_r⁻¹)_i. The step
 * Jacobian is premultiplied by `dt`, the chain factor for step = dt ξ (pass 1 for ∂r_i/∂step
 * itself).
 *
 * @param jacobian [in] The matrices from SE2StepDefectJacobianInit.
 * @param row [in] Which defect component i, 0..2.
 * @param dt [in] Scale of the step Jacobian: the time step when step = dt ξ.
 * @param d_pose [out] 3 floats: ∂r_i/∂X (right perturbation of X).
 * @param d_step [out] 3 floats: dt ∂r_i/∂step.
 * @param d_next_pose [out] 3 floats: ∂r_i/∂Y (right perturbation of Y).
 */
__device__ __forceinline__ void SE2StepDefectRow(const SE2StepDefectJacobian &jacobian, int row,
                                                 float dt, float *d_pose, float *d_step,
                                                 float *d_next_pose) {
  const SE2StepDefectJacobian &J = jacobian;
  const float *l = J.Jl_inv + 3 * row;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    d_pose[j] = -(l[0] * J.Ad[j] + l[1] * J.Ad[3 + j] + l[2] * J.Ad[6 + j]);
    d_step[j] = -dt * (l[0] * J.Jr_step[j] + l[1] * J.Jr_step[3 + j] + l[2] * J.Jr_step[6 + j]);
    d_next_pose[j] = J.Jr_inv[3 * row + j];
  }
}

/**
 * @brief The SE(3) Euler step defect r = Log((X Exp(step))⁻¹ Y) between consecutive poses X, Y.
 *
 * Zero when Y = X Exp(step): the residual of a dynamics factor that predicts the next pose from a
 * body-frame step (typically step = dt ξ). Poses are rows 0..2 of row-major 4 x 4 matrices (as
 * from SE3LoadRows). Also returns E = Exp(step), which SE3StepDefectJacobianInit needs.
 *
 * @param pose [in] 12 floats: rows 0..2 of X, pitch 4.
 * @param next_pose [in] 12 floats: rows 0..2 of Y, pitch 4.
 * @param step [in] 6 floats: the SE(3) tangent step = [φ, ρ], body frame of X.
 * @param step_exp [out] 16 floats: E = Exp(step), contiguous row-major 4 x 4.
 * @param defect [out] 6 floats: r = Log((X E)⁻¹ Y) = [φ, ρ].
 */
__device__ __forceinline__ void SE3StepDefect(const float *pose, const float *next_pose,
                                              const float *step, float *step_exp, float *defect) {
  float Phi[16], Phi_inv[16], D[16];
  SE3Exp(step, step_exp, 4);
  SE3Compose(pose, step_exp, Phi);
  SE3Inverse(Phi, 4, Phi_inv);
  SE3Compose(Phi_inv, next_pose, D);
  SE3Log(D, 4, defect);
}

/**
 * @brief The matrices the Jacobians of the SE(3) step defect r are built from, all row-major.
 *
 * ∂r/∂X = -J_l⁻¹(r) Ad(E⁻¹), ∂r/∂Y = J_r⁻¹(r), ∂r/∂step = -J_l⁻¹(r) J_r(step), E = Exp(step).
 * Filled once per factor by SE3StepDefectJacobianInit; read row by row by SE3StepDefectRow and
 * RigidBodyPoseRow. 124 floats: keep it in registers only if the kernel can afford them.
 */
struct SE3StepDefectJacobian {
  float Jl_inv[36];  ///< J_l⁻¹(r), 6 x 6: the inverse left Jacobian at the defect.
  float Jr_inv[36];  ///< J_r⁻¹(r), 6 x 6: the inverse right Jacobian at the defect (= ∂r/∂Y).
  float Jr_step[36];  ///< J_r(step), 6 x 6: the right Jacobian at the step.
  float E_inv[16];    ///< E⁻¹ = Exp(step)⁻¹, 4 x 4 (its adjoint rows are built on demand).
};

/**
 * @brief Fills the Jacobian matrices of an SE(3) step defect from the outputs of SE3StepDefect.
 *
 * Call it after SE3StepDefect, with the same step, when the Jacobian is needed.
 *
 * @param defect [in] 6 floats: r from SE3StepDefect.
 * @param step [in] 6 floats: the step passed to SE3StepDefect.
 * @param step_exp [in] 16 floats: E = Exp(step) from SE3StepDefect, contiguous row-major 4 x 4.
 * @param jacobian [out] The three 6 x 6 matrices and E⁻¹.
 */
__device__ __forceinline__ void SE3StepDefectJacobianInit(const float *defect, const float *step,
                                                          const float *step_exp,
                                                          SE3StepDefectJacobian *jacobian) {
  SE3LeftJacobianInverse(defect, jacobian->Jl_inv, 6);
  float m[6];
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    m[i] = -defect[i];
  }
  SE3LeftJacobianInverse(m, jacobian->Jr_inv, 6);  // J_r^{-1}(r) = J_l^{-1}(-r)
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    m[i] = -step[i];
  }
  SE3LeftJacobian(m, jacobian->Jr_step, 6);  // J_r(step) = J_l(-step)
  SE3Inverse(step_exp, 4, jacobian->E_inv);
}

/**
 * @brief Row i of the two products behind the SE(3) step defect's Jacobians: J_l⁻¹ Ad(E⁻¹) and
 * J_l⁻¹ J_r(step).
 *
 * ∂r_i/∂X = -`jl_inv_ad` and ∂r_i/∂step = -`jl_inv_jr_step`; ∂r_i/∂Y is row i of
 * `jacobian.Jr_inv`. The adjoint rows come from SE3AdjointRowFromTransform, so a runtime `row`
 * does not spill. Entries of `jl_inv_jr_step` the caller never reads are eliminated by the
 * compiler.
 *
 * @param jacobian [in] The matrices from SE3StepDefectJacobianInit.
 * @param row [in] Which defect component i, 0..5.
 * @param jl_inv_ad [out] 6 floats: (J_l⁻¹(r) Ad(E⁻¹))_i, columns [φ, ρ].
 * @param jl_inv_jr_step [out] 6 floats: (J_l⁻¹(r) J_r(step))_i, columns [φ, ρ].
 */
__device__ __forceinline__ void SE3StepDefectRow(const SE3StepDefectJacobian &jacobian, int row,
                                                 float *jl_inv_ad, float *jl_inv_jr_step) {
  const SE3StepDefectJacobian &J = jacobian;
  const float *l = J.Jl_inv + row * 6;
#pragma unroll
  for (int j = 0; j < 6; ++j) {
    jl_inv_ad[j] = 0.f;
    jl_inv_jr_step[j] = 0.f;
  }
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    float ad[6];
    SE3AdjointRowFromTransform(J.E_inv, 4, k, ad);
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      jl_inv_ad[j] += l[k] * ad[j];
      jl_inv_jr_step[j] += l[k] * J.Jr_step[k * 6 + j];
    }
  }
}

/**
 * @brief Pose row i of the rigid-body Euler defect r = Log((T Exp(dt ξ))⁻¹ T_next), with
 * ξ = [ω; ρ], ρ = Rᵀ v, over the factor's columns [δT, v, ω, ..., δT_next].
 *
 * The pose row of the quadrotor and quadruped factors: body rates ω, world velocity v.
 *   ∂r/∂T = -J_l⁻¹ (Ad(E⁻¹) + dt J_r ∂ξ/∂δT), ∂ξ_ρ/∂δφ = [ρ]ₓ  (columns 0..5);
 *   ∂r/∂v = -dt J_l⁻¹ J_r[:, 3:6] Rᵀ                           (columns 6..8);
 *   ∂r/∂ω = -dt J_l⁻¹ J_r[:, 0:3]                              (columns 9..11);
 *   ∂r/∂T_next = J_r⁻¹(r)                                     (columns kNextPoseColumn..+5).
 * J_l⁻¹ = J_l⁻¹(r), J_r = J_r(step); every other column of `row` is set to zero.
 *
 * @tparam kColumns Number of columns of the factor's Jacobian row (>= kNextPoseColumn + 6).
 * @tparam kNextPoseColumn First column of ∂r/∂T_next (>= 12).
 * @param jacobian [in] The matrices from SE3StepDefectJacobianInit for step = dt ξ.
 * @param row_index [in] Which defect component i, 0..5.
 * @param dt [in] The time step of the Euler step.
 * @param rotation [in] R, the rotation of T: rows 0..2 of T with pitch 4 (only the first 3
 *        floats of each row are read).
 * @param rho [in] 3 floats: ρ = Rᵀ v, the body-frame velocity used in the step.
 * @param row [out] kColumns floats: row i of the factor's Jacobian.
 */
template <int kColumns, int kNextPoseColumn>
__device__ __forceinline__ void RigidBodyPoseRow(const SE3StepDefectJacobian &jacobian,
                                                 int row_index, float dt, const float *rotation,
                                                 const float *rho, float (&row)[kColumns]) {
  const float *R = rotation;
  float lad[6], lj[6];
  SE3StepDefectRow(jacobian, row_index, lad, lj);
  const float *ar = lj + 3;  // (l J_r)[3:6], against ∂ξ_ρ
#pragma unroll
  for (int j = 0; j < kColumns; ++j) {
    row[j] = 0.f;
  }
  row[0] = -(lad[0] + dt * (ar[1] * rho[2] - ar[2] * rho[1]));
  row[1] = -(lad[1] + dt * (ar[2] * rho[0] - ar[0] * rho[2]));
  row[2] = -(lad[2] + dt * (ar[0] * rho[1] - ar[1] * rho[0]));
  row[3] = -lad[3];
  row[4] = -lad[4];
  row[5] = -lad[5];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    row[6 + j] = -dt * (ar[0] * R[j * 4] + ar[1] * R[j * 4 + 1] + ar[2] * R[j * 4 + 2]);
    row[9 + j] = -dt * lj[j];
  }
#pragma unroll
  for (int j = 0; j < 6; ++j) {
    row[kNextPoseColumn + j] = jacobian.Jr_inv[row_index * 6 + j];
  }
}

}  // namespace detail

}  // namespace lie
}  // namespace cunlsdx
