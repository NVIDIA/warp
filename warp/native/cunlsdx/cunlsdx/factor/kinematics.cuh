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
 * @file kinematics.cuh
 * @brief Kinematic factors on articulated robots (link targets, posture, mimic joints) and the
 * two steps of the link-frame wrapper, which feeds link frames to any factor. Device code only:
 * compiles with NVRTC.
 *
 * Every kernel reads instances of an articulation (the state layout and ArticulationView are in
 * cunlsdx/factor/articulation.h) and only their cache of link poses and motion columns: no
 * forward kinematics. State 0 of every item is an instance, with tangent T = view.num_dofs; the
 * Jacobian has T columns for it. Inputs and outputs follow the FactorItems layout
 * (cunlsdx/core/items.h): each kernel takes the fields of FactorItems as its last parameters
 * (`state_pointers`, `residuals`, `jacobians`, `num_items`, `factor_ids`, `num_factors`),
 * restrict-qualified; per-factor inputs are indexed by the factor f = f(t) of item t.
 *
 * Unlike the per-item device functions of other families, these are kernel templates: inlined
 * into a wrapper kernel, their bodies compile to different code (measured up to 5% slower for
 * posture and link orientation), so the kernels themselves are the device API. Launch them
 * directly, or compile and launch them from a JIT system.
 *
 * A link or DOF outside the topology gives a NaN residual (KinematicNaN) and a zero Jacobian, so
 * a diagnostic pass can find it without the kernels reading past an instance's cache.
 */

#pragma once

#include "cunlsdx/core/items.h"
#include "cunlsdx/core/memory.cuh"
#include "cunlsdx/factor/articulation.h"
#include "cunlsdx/lie/lie.cuh"

namespace cunlsdx {
namespace factor {

/**
 * @brief Which rows a link-target factor (LinkTargetKernel) has: the template argument that picks
 * the residual and the per-factor input layout.
 */
enum class LinkTargetRows {
  kPosition,     ///< 3 rows: a point on the link against a world position.
  kOrientation,  ///< 3 rows: the link rotation (times an offset) against a world orientation.
  kPose,         ///< 6 rows: the 3 position rows, then the 3 orientation rows.
};

/**
 * @brief The quiet NaN that marks an invalid link or DOF in a kinematic residual.
 *
 * Written (instead of reading out of bounds) when a factor names a link or DOF outside the
 * topology; a caller's diagnostics find the factor by its non-finite residual. Bit pattern
 * 0x7fc00000, the C library's NAN.
 *
 * @return A quiet float NaN.
 */
__device__ __forceinline__ float KinematicNaN() { return __int_as_float(0x7fc00000); }

/**
 * @brief Threads per block that LinkTargetKernel, PostureKernel and MimicJointKernel require.
 *
 * Those kernels map thread blockIdx.x * kKinematicsBlock + threadIdx.x to item (thread /
 * lanes per item) and lane (thread % lanes per item) with this constant, not blockDim.x, and
 * declare it in __launch_bounds__: launch them with exactly kKinematicsBlock threads per block.
 * GatherLinkFramesKernel and CarryLinkFrameJacobianKernel take any block size (128 is a good
 * choice).
 */
constexpr int kKinematicsBlock = 128;

/**
 * @brief Lanes per item of MimicJointKernel: launch ceil(num_items * kMimicJointGroup /
 * kKinematicsBlock) blocks.
 */
constexpr int kMimicJointGroup = 8;

/**
 * @brief Link-target factor: a point or frame on a link of each instance against a world
 * position, orientation or pose target; residual and m x T Jacobian per item (m = 3, or 6 for
 * kPose).
 *
 * Rows (each times its weight): kPosition r = R_L c + p_L - target; kOrientation
 * r = Log(R_L R_off R_targetᵀ); kPose both, position rows first. (R_L, p_L) is the world pose of
 * the link from the instance's cache. Column j of the Jacobian is the motion of the residual per
 * unit of DOF j (from the cached motion column [ω_j, v_j]): ω_j × x_w + v_j for position rows,
 * J_l⁻¹(r) ω_j for orientation rows, zero for DOFs that do not move the link.
 *
 * Thread mapping: one group of kLanesPerItem consecutive lanes per item, item = (blockIdx.x *
 * kKinematicsBlock + threadIdx.x) / kLanesPerItem; groups past num_items return. Every lane
 * computes the residual (a few dozen flops), lane 0 writes it, and lane l writes Jacobian columns
 * l, l + kLanesPerItem, ... of every row, so each row is written with consecutive stores.
 * Launch: kKinematicsBlock threads per block (required), ceil(num_items * kLanesPerItem /
 * kKinematicsBlock) blocks, no shared memory. A link outside [0, view.num_joints) gives a NaN
 * residual (KinematicNaN) and a zero Jacobian.
 *
 * @tparam kRows Which rows: kPosition (3), kOrientation (3) or kPose (6).
 * @tparam kLanesPerItem Lanes per item, a power of 2 in [1, 32]: more lanes for instances with
 *         many DOFs (the Jacobian columns are split over the lanes).
 * @tparam kJacobian Whether to write the Jacobian (false: residuals only, `jacobians` unused).
 * @param view [in] The kinematic tree (device arrays); reads num_joints, num_coords, num_dofs,
 *        ancestor_words and ancestors.
 * @param links [in] N ints: the link of each factor, in [0, view.num_joints).
 * @param frames [in] Per-factor offsets on the link, or nullptr for none: kPosition 3 floats
 *        per factor (the point c in the link frame); kOrientation 4 floats (a rotation offset
 *        R_off as a quaternion x, y, z, w, normalized here); kPose 7 floats (c, then R_off).
 * @param targets [in] Per-factor world targets: kPosition 3 floats (a position); kOrientation 4
 *        floats (a quaternion x, y, z, w, normalized here); kPose 7 floats (position, then
 *        quaternion).
 * @param weights [in] m floats per factor (row weights, the square root of the information),
 *        or nullptr for all ones.
 * @param state_pointers [in] num_items pointers: the instance state of each item (ambient
 *        view.ambient floats, with a filled cache).
 * @param residuals [out] num_items * m floats: row r of item t at residuals[t * m + r].
 * @param jacobians [out] num_items * m * T floats, a row-major m x T block per item; unused when
 *        kJacobian is false.
 * @param num_items [in] n: items to evaluate.
 * @param factor_ids [in] num_items factor indices, or nullptr for f(t) = t % num_factors.
 * @param num_factors [in] N: factors in the batch (size of the per-factor arrays).
 */
template <LinkTargetRows kRows, int kLanesPerItem, bool kJacobian>
__global__ void __launch_bounds__(kKinematicsBlock)
    LinkTargetKernel(ArticulationView view, const int *__restrict__ links,
                     const float *__restrict__ frames, const float *__restrict__ targets,
                     const float *__restrict__ weights,
                     float const *const *__restrict__ state_pointers, float *__restrict__ residuals,
                     float *__restrict__ jacobians, int num_items,
                     const int *__restrict__ factor_ids, int num_factors) {
  const FactorItems items{num_items, num_factors, factor_ids, state_pointers, residuals, jacobians};
  constexpr int m = kRows == LinkTargetRows::kPose ? 6 : 3;
  constexpr int kPos = kRows == LinkTargetRows::kOrientation ? -1 : 0;  // first position row
  constexpr int kOri =
      kRows == LinkTargetRows::kPosition ? -1 : (kRows == LinkTargetRows::kPose ? 3 : 0);
  const int t = static_cast<int>(
      (blockIdx.x * static_cast<size_t>(kKinematicsBlock) + threadIdx.x) / kLanesPerItem);
  const int lane = threadIdx.x % kLanesPerItem;
  if (t >= items.num_items) return;
  const int f = items.Factor(t);
  const float *x = items.state_pointers[t];
  const int link = LoadReadOnly(links + f);
  if (link < 0 || link >= view.num_joints) {
    // Not a link of the topology: NaN residual (diagnose reports it), zero Jacobian, and no read
    // past the instance's cache.
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < m; ++i) items.residuals[static_cast<size_t>(t) * m + i] = KinematicNaN();
    }
    if constexpr (kJacobian) {
      float *J = items.jacobians + static_cast<size_t>(t) * m * view.num_dofs;
      for (int j = lane; j < m * view.num_dofs; j += kLanesPerItem) J[j] = 0.f;
    }
    return;
  }
  const float *P = x + view.num_coords + 12 * link;
  const float RL[9] = {P[0], P[1], P[2], P[4], P[5], P[6], P[8], P[9], P[10]};

  float w[m];
#pragma unroll
  for (int r = 0; r < m; ++r) w[r] = weights != nullptr ? LoadReadOnly(weights + m * f + r) : 1.f;

  float r[m];
  float xw[3] = {0.f, 0.f, 0.f};  // world point (position rows)
  float Jinv[9];                  // J_l⁻¹ of the rotation residual (orientation rows)
  if constexpr (kPos >= 0) {
    float c[3] = {0.f, 0.f, 0.f};
    if (frames != nullptr) {
      const int stride = kRows == LinkTargetRows::kPose ? 7 : 3;
#pragma unroll
      for (int i = 0; i < 3; ++i) c[i] = LoadReadOnly(frames + stride * f + i);
    }
    const int tstride = kRows == LinkTargetRows::kPose ? 7 : 3;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      xw[i] = RL[3 * i] * c[0] + RL[3 * i + 1] * c[1] + RL[3 * i + 2] * c[2] + P[4 * i + 3];
      r[kPos + i] = xw[i] - LoadReadOnly(targets + tstride * f + i);
    }
  }
  if constexpr (kOri >= 0) {
    float Rcur[9];
    if (frames != nullptr) {
      const int stride = kRows == LinkTargetRows::kPose ? 7 : 4;
      const int at = kRows == LinkTargetRows::kPose ? 3 : 0;
      float q[4], Roff[9];
#pragma unroll
      for (int i = 0; i < 4; ++i) q[i] = LoadReadOnly(frames + stride * f + at + i);
      lie::QuaternionToRotation<true>(q, Roff);
      lie::Mat3Mul(RL, Roff, Rcur);
    } else {
#pragma unroll
      for (int i = 0; i < 9; ++i) Rcur[i] = RL[i];
    }
    const int tstride = kRows == LinkTargetRows::kPose ? 7 : 4;
    const int tat = kRows == LinkTargetRows::kPose ? 3 : 0;
    float q[4], Rt[9];
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = LoadReadOnly(targets + tstride * f + tat + i);
    lie::QuaternionToRotation<true>(q, Rt);
    float M[9];  // Rcur Rtᵀ
#pragma unroll
    for (int a = 0; a < 3; ++a) {
#pragma unroll
      for (int b = 0; b < 3; ++b) {
        M[3 * a + b] = Rcur[3 * a] * Rt[3 * b] + Rcur[3 * a + 1] * Rt[3 * b + 1] +
                       Rcur[3 * a + 2] * Rt[3 * b + 2];
      }
    }
    float phi[3];
    lie::SO3Log(M, 3, phi);
    if constexpr (kJacobian) lie::SO3LeftJacobianInverse(phi, Jinv, 3);
#pragma unroll
    for (int i = 0; i < 3; ++i) r[kOri + i] = phi[i];
  }

  if (lane == 0) {
#pragma unroll
    for (int i = 0; i < m; ++i) items.residuals[static_cast<size_t>(t) * m + i] = w[i] * r[i];
  }
  if constexpr (kJacobian) {
    const int T = view.num_dofs;
    const unsigned *anc = view.ancestors + static_cast<size_t>(link) * view.ancestor_words;
    const float *columns = x + view.num_coords + 12 * view.num_joints;
    float *J = items.jacobians + static_cast<size_t>(t) * m * T;
    for (int j = lane; j < T; j += kLanesPerItem) {
      float col[m];
      if ((LoadReadOnly(anc + (j >> 5)) >> (j & 31)) & 1u) {
        const float *c = columns + 6 * j;
        const float om[3] = {c[0], c[1], c[2]};
        if constexpr (kPos >= 0) {
          col[kPos + 0] = om[1] * xw[2] - om[2] * xw[1] + c[3];
          col[kPos + 1] = om[2] * xw[0] - om[0] * xw[2] + c[4];
          col[kPos + 2] = om[0] * xw[1] - om[1] * xw[0] + c[5];
        }
        if constexpr (kOri >= 0) {
#pragma unroll
          for (int i = 0; i < 3; ++i) {
            col[kOri + i] = Jinv[3 * i] * om[0] + Jinv[3 * i + 1] * om[1] + Jinv[3 * i + 2] * om[2];
          }
        }
      } else {
#pragma unroll
        for (int i = 0; i < m; ++i) col[i] = 0.f;
      }
#pragma unroll
      for (int i = 0; i < m; ++i) J[static_cast<size_t>(i) * T + j] = w[i] * col[i];
    }
  }
}

/**
 * @brief The rotation error φ = Log(R(q) R(q*)ᵀ) between a joint's current and target
 * quaternions: the residual of a ball joint (or a free joint's rotation) in PostureKernel.
 *
 * One thread; both quaternions are normalized before use. The error is in the parent frame
 * (left perturbation), so its Jacobian with respect to the joint's DOFs is J_l⁻¹(φ).
 *
 * @param quaternion [in] 4 floats: the current rotation q as x, y, z, w.
 * @param target_quaternion [in] 4 floats: the target rotation q* as x, y, z, w.
 * @param error [out] 3 floats: φ = Log(R(q) R(q*)ᵀ).
 */
__device__ __forceinline__ void PostureQuatError(const float *quaternion,
                                                 const float *target_quaternion, float *error) {
  float R[9], Rt[9], M[9];
  lie::QuaternionToRotation<true>(quaternion, R);
  lie::QuaternionToRotation<true>(target_quaternion, Rt);
#pragma unroll
  for (int a = 0; a < 3; ++a) {
#pragma unroll
    for (int b = 0; b < 3; ++b) {
      M[3 * a + b] =
          R[3 * a] * Rt[3 * b] + R[3 * a + 1] * Rt[3 * b + 1] + R[3 * a + 2] * Rt[3 * b + 2];
    }
  }
  lie::SO3Log(M, 3, error);
}

/**
 * @brief Posture factor: every joint's coordinates against a target joint_q; T residuals and a
 * T x T Jacobian per item.
 *
 * r = joint_q - target per joint, in the tangent: ball joints and the rotation of free joints
 * give Log(R(q) R(q*)ᵀ) (PostureQuatError), other coordinates the plain difference; each row
 * times its per-DOF weight. The Jacobian is block diagonal over joints: J_l⁻¹(φ) for rotation
 * blocks, the identity otherwise, times the row weight.
 *
 * Thread mapping: one group of kLanesPerItem lanes per item, item = (blockIdx.x *
 * kKinematicsBlock + threadIdx.x) / kLanesPerItem; groups past num_items return. Lane 0
 * computes and writes the T residuals; lane l writes Jacobian columns l, l + kLanesPerItem, ...
 * (all T rows of each column). Launch: kKinematicsBlock threads per block (required),
 * ceil(num_items * kLanesPerItem / kKinematicsBlock) blocks, no shared memory.
 *
 * @tparam kLanesPerItem Lanes per item, a power of 2 in [1, 32].
 * @tparam kJacobian Whether to write the Jacobian (false: residuals only).
 * @param view [in] The kinematic tree (device arrays); reads num_joints, num_coords, num_dofs,
 *        type, q_start, qd_start and dof_joint.
 * @param targets [in] C floats per factor: the target joint_q (C = view.num_coords).
 * @param weights [in] T floats per factor (per-DOF row weights), or nullptr for all ones.
 * @param state_pointers [in] num_items pointers: the instance state of each item.
 * @param residuals [out] num_items * T floats.
 * @param jacobians [out] num_items * T * T floats, a row-major T x T block per item; unused
 *        when kJacobian is false.
 * @param num_items [in] n: items to evaluate.
 * @param factor_ids [in] num_items factor indices, or nullptr for f(t) = t % num_factors.
 * @param num_factors [in] N: factors in the batch.
 */
template <int kLanesPerItem, bool kJacobian>
__global__ void __launch_bounds__(kKinematicsBlock)
    PostureKernel(ArticulationView view, const float *__restrict__ targets,
                  const float *__restrict__ weights,
                  float const *const *__restrict__ state_pointers, float *__restrict__ residuals,
                  float *__restrict__ jacobians, int num_items, const int *__restrict__ factor_ids,
                  int num_factors) {
  const FactorItems items{num_items, num_factors, factor_ids, state_pointers, residuals, jacobians};
  const int t = static_cast<int>(
      (blockIdx.x * static_cast<size_t>(kKinematicsBlock) + threadIdx.x) / kLanesPerItem);
  const int lane = threadIdx.x % kLanesPerItem;
  if (t >= items.num_items) return;
  const int f = items.Factor(t);
  const int T = view.num_dofs, C = view.num_coords;
  const float *x = items.state_pointers[t];
  const float *qt = targets + static_cast<size_t>(f) * C;
  const float *w = weights != nullptr ? weights + static_cast<size_t>(f) * T : nullptr;

  if (lane == 0) {
    float *res = items.residuals + static_cast<size_t>(t) * T;
    for (int j = 0; j < view.num_joints; ++j) {
      const int q0 = view.q_start[j], d0 = view.qd_start[j], n = view.qd_start[j + 1] - d0;
      const int type = view.type[j];
      float r[6];
      if (type == kArticulationBall) {
        PostureQuatError(x + q0, qt + q0, r);
      } else if (type == kArticulationFree) {
        for (int i = 0; i < 3; ++i) r[i] = x[q0 + i] - LoadReadOnly(qt + q0 + i);
        PostureQuatError(x + q0 + 3, qt + q0 + 3, r + 3);
      } else {
        for (int i = 0; i < n; ++i) r[i] = x[q0 + i] - LoadReadOnly(qt + q0 + i);
      }
      for (int i = 0; i < n; ++i)
        res[d0 + i] = (w != nullptr ? LoadReadOnly(w + d0 + i) : 1.f) * r[i];
    }
  }
  if constexpr (kJacobian) {
    float *Jt = items.jacobians + static_cast<size_t>(t) * T * T;
    for (int c = lane; c < T; c += kLanesPerItem) {
      const int j = view.dof_joint[c];
      const int q0 = view.q_start[j], d0 = view.qd_start[j], d1 = view.qd_start[j + 1];
      const int type = view.type[j];
      // Rows of joint j: 3x3 J_l⁻¹ for rotation blocks, identity otherwise.
      float Jinv[9];
      int rot0 = -1;  // first row/column of the rotation block, if any
      if (type == kArticulationBall || type == kArticulationFree) {
        rot0 = type == kArticulationBall ? d0 : d0 + 3;
        float phi[3];
        PostureQuatError(x + (type == kArticulationBall ? q0 : q0 + 3),
                         qt + (type == kArticulationBall ? q0 : q0 + 3), phi);
        lie::SO3LeftJacobianInverse(phi, Jinv, 3);
      }
      for (int r = 0; r < T; ++r) {
        float value = 0.f;
        if (r >= d0 && r < d1) {
          if (rot0 >= 0 && r >= rot0 && r < rot0 + 3 && c >= rot0 && c < rot0 + 3) {
            value = Jinv[3 * (r - rot0) + (c - rot0)];
          } else if (r == c) {
            value = 1.f;
          }
          if (w != nullptr) value *= LoadReadOnly(w + r);
        }
        Jt[static_cast<size_t>(r) * T + c] = value;
      }
    }
  }
}

/**
 * @brief Mimic-joint factor: one scalar DOF follows an affine function of another; one residual
 * and a 1 x T Jacobian per item.
 *
 * r = q_m - (a + b q_r) for the coordinates q_m, q_r of the scalar DOFs mimic_dofs[f] and
 * reference_dofs[f]; the Jacobian row is e_mᵀ - b e_rᵀ. A DOF outside [0, T), or of a ball or
 * free joint (no scalar coordinate), gives a NaN residual and a zero row.
 *
 * Thread mapping: one group of kMimicJointGroup lanes per item, item = (blockIdx.x *
 * kKinematicsBlock + threadIdx.x) / kMimicJointGroup; groups past num_items return. Lane 0
 * writes the residual; lane l writes Jacobian columns l, l + kMimicJointGroup, .... Launch:
 * kKinematicsBlock threads per block (required), ceil(num_items * kMimicJointGroup /
 * kKinematicsBlock) blocks, no shared memory.
 *
 * @tparam kJacobian Whether to write the Jacobian (false: residuals only).
 * @param view [in] The kinematic tree (device arrays); reads num_dofs and scalar_coord.
 * @param mimic_dofs [in] N ints: the DOF m that follows, per factor.
 * @param reference_dofs [in] N ints: the DOF r it follows, per factor.
 * @param coefficients [in] 2 floats per factor: the offset a and the multiplier b.
 * @param state_pointers [in] num_items pointers: the instance state of each item.
 * @param residuals [out] num_items floats.
 * @param jacobians [out] num_items * T floats, one row per item; unused when kJacobian is false.
 * @param num_items [in] n: items to evaluate.
 * @param factor_ids [in] num_items factor indices, or nullptr for f(t) = t % num_factors.
 * @param num_factors [in] N: factors in the batch.
 */
template <bool kJacobian>
__global__ void __launch_bounds__(kKinematicsBlock)
    MimicJointKernel(ArticulationView view, const int *__restrict__ mimic_dofs,
                     const int *__restrict__ reference_dofs, const float *__restrict__ coefficients,
                     float const *const *__restrict__ state_pointers, float *__restrict__ residuals,
                     float *__restrict__ jacobians, int num_items,
                     const int *__restrict__ factor_ids, int num_factors) {
  const FactorItems items{num_items, num_factors, factor_ids, state_pointers, residuals, jacobians};
  const int t = static_cast<int>(
      (blockIdx.x * static_cast<size_t>(kKinematicsBlock) + threadIdx.x) / kMimicJointGroup);
  const int lane = threadIdx.x % kMimicJointGroup;
  if (t >= items.num_items) return;
  const int f = items.Factor(t);
  const int dm = LoadReadOnly(mimic_dofs + f), dr = LoadReadOnly(reference_dofs + f);
  const float a = LoadReadOnly(coefficients + 2 * f), b = LoadReadOnly(coefficients + 2 * f + 1);
  // A DOF outside the topology, or of a BALL / FREE joint, has no scalar coordinate: NaN residual.
  const bool in_range = dm >= 0 && dm < view.num_dofs && dr >= 0 && dr < view.num_dofs;
  const int cm = in_range ? view.scalar_coord[dm] : -1, cr = in_range ? view.scalar_coord[dr] : -1;
  const float *x = items.state_pointers[t];
  if (lane == 0) {
    items.residuals[t] = (cm < 0 || cr < 0) ? KinematicNaN() : x[cm] - (a + b * x[cr]);
  }
  if constexpr (kJacobian) {
    float *J = items.jacobians + static_cast<size_t>(t) * view.num_dofs;
    // A DOF without a scalar coordinate (out of range, BALL or FREE): NaN residual, zero row.
    const bool valid = cm >= 0 && cr >= 0;
    for (int c = lane; c < view.num_dofs; c += kMimicJointGroup) {
      J[c] = valid ? (c == dm ? 1.f : 0.f) - (c == dr ? b : 0.f) : 0.f;
    }
  }
}

/**
 * @brief Tangent size of a link-frame view: the number of inner Jacobian columns of a frame slot.
 *
 * @param view [in] The view of the frame slot.
 * @return 6 for FrameView::kPose, 3 for kPosition and kOrientation.
 */
__host__ __device__ constexpr int LinkFrameViewTangent(FrameView view) {
  return view == FrameView::kPose ? 6 : 3;
}

/**
 * @brief Link-frame wrapper, step 1 (gather): writes each item's link frames in the views its
 * inner factor expects, and the inner factor's state pointers.
 *
 * The link-frame wrapper evaluates any inner factor with some state slots fed by frames on the
 * links of an articulation instance: (1) this kernel; (2) the caller evaluates the inner factor
 * on `inner_state_pointers`, writing its residuals (the wrapper's) and its Jacobian; (3)
 * CarryLinkFrameJacobianKernel maps that Jacobian to the wrapper's columns. For each frame slot
 * s, the frame F_s = X_L X_off = (R, p) (the link's world pose times the slot's offset; link -1
 * is the world, so F_s = X_off) is written in the layout of view map.frame_view[s] (FrameView)
 * to the slot's scratch; a link outside [-1, view.num_joints) gives NaN floats.
 *
 * Thread mapping: one thread per item, item = blockIdx.x * blockDim.x + threadIdx.x; threads
 * past num_items return. Any block size; ceil(num_items / blockDim.x) blocks, no shared memory.
 *
 * @tparam kUnused Unused (leave the default): makes the __global__ a template, which has the
 *         inline linkage that lets the header be included in several translation units.
 * @param view [in] The kinematic tree (device arrays); reads num_joints and num_coords.
 * @param map [in] How the wrapper's slots map to the inner factor's (LinkFrameSlotMap).
 * @param topology_links [in] map.num_frame_slots ints per factor: the link of each frame slot,
 *        in [-1, view.num_joints) (-1: the world).
 * @param frame_offsets [in] 7 floats per factor and frame slot, at (f * num_frame_slots + s) * 7:
 *        the offset X_off as position, then quaternion x, y, z, w (normalized here); or nullptr
 *        for identity offsets.
 * @param state_pointers [in] map.num_outer pointers per item: the instance (slot 0), then the
 *        passed-through states.
 * @param frames [out] num_items * map.num_frame_slots * kLinkFrameFloats floats of scratch:
 *        slot s of item t at frames[(t * num_frame_slots + s) * kLinkFrameFloats]. Keep it
 *        alive until step 3, which reads it.
 * @param inner_state_pointers [out] map.num_inner pointers per item: frame slots point into
 *        `frames`, the other inner slots to the item's passed-through states.
 * @param num_items [in] n: items to evaluate.
 * @param factor_ids [in] num_items factor indices, or nullptr for f(t) = t % num_factors.
 * @param num_factors [in] N: factors in the batch.
 */
template <int kUnused = 0>
__global__ void GatherLinkFramesKernel(ArticulationView view, LinkFrameSlotMap map,
                                       const int *__restrict__ topology_links,
                                       const float *__restrict__ frame_offsets,
                                       float const *const *__restrict__ state_pointers,
                                       float *__restrict__ frames,
                                       float **__restrict__ inner_state_pointers, int num_items,
                                       const int *__restrict__ factor_ids, int num_factors) {
  const FactorItems items{num_items, num_factors, factor_ids, state_pointers, nullptr, nullptr};
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= items.num_items) return;
  const int f = items.Factor(t);
  const float *x = items.state_pointers[static_cast<size_t>(t) * map.num_outer];
  const int nF = map.num_frame_slots;
  for (int s = 0; s < nF; ++s) {
    const int link = LoadReadOnly(topology_links + static_cast<size_t>(f) * nF + s);
    float *F = frames + (static_cast<size_t>(t) * nF + s) * kLinkFrameFloats;
    float R[9], p[3];
    if (link < -1 || link >= view.num_joints) {
      for (int i = 0; i < 9; ++i) R[i] = KinematicNaN();
      p[0] = p[1] = p[2] = KinematicNaN();
    } else {
      // Link -1 is the world: its pose is the identity, so the frame is X_off itself.
      constexpr float kWorld[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
      const float *P = link >= 0 ? x + view.num_coords + 12 * link : kWorld;  // [R | p] 3x4
      float Ro[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, po[3] = {0, 0, 0};
      if (frame_offsets != nullptr) {
        const float *o = frame_offsets + (static_cast<size_t>(f) * nF + s) * 7;
        po[0] = LoadReadOnly(o);
        po[1] = LoadReadOnly(o + 1);
        po[2] = LoadReadOnly(o + 2);
        float qx = LoadReadOnly(o + 3), qy = LoadReadOnly(o + 4), qz = LoadReadOnly(o + 5),
              qw = LoadReadOnly(o + 6);
        const float n = rsqrtf(qx * qx + qy * qy + qz * qz + qw * qw);
        qx *= n, qy *= n, qz *= n, qw *= n;
        Ro[0] = 1.f - 2.f * (qy * qy + qz * qz);
        Ro[1] = 2.f * (qx * qy - qz * qw);
        Ro[2] = 2.f * (qx * qz + qy * qw);
        Ro[3] = 2.f * (qx * qy + qz * qw);
        Ro[4] = 1.f - 2.f * (qx * qx + qz * qz);
        Ro[5] = 2.f * (qy * qz - qx * qw);
        Ro[6] = 2.f * (qx * qz - qy * qw);
        Ro[7] = 2.f * (qy * qz + qx * qw);
        Ro[8] = 1.f - 2.f * (qx * qx + qy * qy);
      }
#pragma unroll
      for (int a = 0; a < 3; ++a) {
#pragma unroll
        for (int b = 0; b < 3; ++b) {
          R[3 * a + b] = P[4 * a] * Ro[b] + P[4 * a + 1] * Ro[3 + b] + P[4 * a + 2] * Ro[6 + b];
        }
        p[a] = P[4 * a] * po[0] + P[4 * a + 1] * po[1] + P[4 * a + 2] * po[2] + P[4 * a + 3];
      }
    }
    switch (map.frame_view[s]) {
      case FrameView::kPose:  // row-major 4x4
#pragma unroll
        for (int a = 0; a < 3; ++a) {
          F[4 * a] = R[3 * a];
          F[4 * a + 1] = R[3 * a + 1];
          F[4 * a + 2] = R[3 * a + 2];
          F[4 * a + 3] = p[a];
        }
        F[12] = F[13] = F[14] = 0.f;
        F[15] = 1.f;
        break;
      case FrameView::kPosition:
#pragma unroll
        for (int i = 0; i < 3; ++i) F[i] = p[i];
        break;
      case FrameView::kOrientation:  // row-major 3x3
#pragma unroll
        for (int i = 0; i < 9; ++i) F[i] = R[i];
        break;
    }
    inner_state_pointers[static_cast<size_t>(t) * map.num_inner + map.frame_inner[s]] = F;
  }
  for (int k = 0; k < map.num_inner; ++k) {
    const int o = map.outer_of_inner[k];
    if (o >= 0) {
      inner_state_pointers[static_cast<size_t>(t) * map.num_inner + k] =
          const_cast<float *>(items.state_pointers[static_cast<size_t>(t) * map.num_outer + o]);
    }
  }
}

/**
 * @brief Link-frame wrapper, step 3 (carry): maps the inner factor's Jacobian to the wrapper's
 * columns, the instance's T DOFs then the passed-through states.
 *
 * Column c < T (DOF c) is the sum over frame slots of the inner slot's columns times the motion
 * of its view per unit of DOF c: for the motion column [ω, v] of DOF c and frame (R, p), the
 * origin moves by u = ω × p + v; kPosition takes u, kOrientation φ = Rᵀ ω, kPose
 * [φ, ρ] = [Rᵀ ω, Rᵀ u]. Slots whose link DOF c does not move contribute zero. A column c >= T
 * copies the inner column of its passed-through slot. An item with a link outside
 * [-1, view.num_joints) gets all-zero columns.
 *
 * Thread mapping: one thread per item and output column, thread blockIdx.x * blockDim.x +
 * threadIdx.x = item * map.outer_cols + column; threads past the end return; one item's
 * threads write consecutive columns. Any block size; ceil(num_items * map.outer_cols /
 * blockDim.x) blocks, no shared memory.
 *
 * @tparam kUnused Unused (leave the default): makes the __global__ a template, which has the
 *         inline linkage that lets the header be included in several translation units.
 * @param view [in] The kinematic tree (device arrays); reads num_joints, num_coords, num_dofs,
 *        ancestor_words and ancestors.
 * @param map [in] How the wrapper's slots map to the inner factor's (LinkFrameSlotMap).
 * @param num_inner_residuals [in] m: residual rows of the inner factor (and of the wrapper).
 * @param topology_links [in] map.num_frame_slots ints per factor, as in GatherLinkFramesKernel.
 * @param state_pointers [in] map.num_outer pointers per item: the instance (slot 0), then the
 *        passed-through states.
 * @param frames [in] The views GatherLinkFramesKernel wrote for these items.
 * @param inner_jacobians [in] num_items * m * map.inner_cols floats: the inner factor's
 *        row-major m x map.inner_cols Jacobian per item.
 * @param jacobians [out] num_items * m * map.outer_cols floats: the wrapper's row-major
 *        m x map.outer_cols Jacobian per item.
 * @param num_items [in] n: items to evaluate.
 * @param factor_ids [in] num_items factor indices, or nullptr for f(t) = t % num_factors.
 * @param num_factors [in] N: factors in the batch.
 */
template <int kUnused = 0>
__global__ void CarryLinkFrameJacobianKernel(ArticulationView view, LinkFrameSlotMap map,
                                             int num_inner_residuals,
                                             const int *__restrict__ topology_links,
                                             float const *const *__restrict__ state_pointers,
                                             const float *__restrict__ frames,
                                             const float *__restrict__ inner_jacobians,
                                             float *__restrict__ jacobians, int num_items,
                                             const int *__restrict__ factor_ids, int num_factors) {
  const FactorItems items{num_items, num_factors, factor_ids, state_pointers, nullptr, jacobians};
  const size_t gid = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  const int Jo = map.outer_cols, Ji = map.inner_cols, T = view.num_dofs;
  const int t = static_cast<int>(gid / Jo), c = static_cast<int>(gid % Jo);
  if (t >= items.num_items) return;
  const float *Jin = inner_jacobians + static_cast<size_t>(t) * num_inner_residuals * Ji;
  float *Jout = items.jacobians + static_cast<size_t>(t) * num_inner_residuals * Jo;
  const int f = items.Factor(t);
  const int nF = map.num_frame_slots;
  for (int s = 0; s < nF; ++s) {
    const int link = LoadReadOnly(topology_links + static_cast<size_t>(f) * nF + s);
    if (link < -1 || link >= view.num_joints) {
      // A link outside the topology: the residual is NaN, so the whole Jacobian row block is
      // zero, the inner factor's columns for the other slots included.
      for (int r = 0; r < num_inner_residuals; ++r) Jout[static_cast<size_t>(r) * Jo + c] = 0.f;
      return;
    }
  }
  if (c >= T) {  // a passed-through slot
    int o = 1;
    while (o + 1 < map.num_outer && c >= map.outer_col[o + 1]) ++o;
    const int ci = map.inner_col[map.inner_of_outer[o]] + (c - map.outer_col[o]);
    for (int r = 0; r < num_inner_residuals; ++r)
      Jout[static_cast<size_t>(r) * Jo + c] = Jin[static_cast<size_t>(r) * Ji + ci];
    return;
  }
  const float *x = items.state_pointers[static_cast<size_t>(t) * map.num_outer];
  const float *col = x + view.num_coords + 12 * view.num_joints + 6 * c;
  const float om[3] = {col[0], col[1], col[2]}, vl[3] = {col[3], col[4], col[5]};
  float b[kLinkFrameMaxSlots][6];
  bool moves[kLinkFrameMaxSlots];
  for (int s = 0; s < nF; ++s) {
    const int link = LoadReadOnly(topology_links + static_cast<size_t>(f) * nF + s);
    moves[s] = link >= 0 && link < view.num_joints &&
               ((LoadReadOnly(view.ancestors + static_cast<size_t>(link) * view.ancestor_words +
                              (c >> 5)) >>
                 (c & 31)) &
                1u);
    if (!moves[s]) continue;
    const float *F = frames + (static_cast<size_t>(t) * nF + s) * kLinkFrameFloats;
    const FrameView slot_view = map.frame_view[s];
    // Row stride of R within the view (4x4 pose: 4; 3x3 orientation: 3).
    const int rs = slot_view == FrameView::kPose ? 4 : 3;
    if (slot_view != FrameView::kOrientation) {
      // u = ω × p + v: the world velocity of the frame origin per unit of DOF c.
      const float p[3] = {slot_view == FrameView::kPose ? F[3] : F[0],
                          slot_view == FrameView::kPose ? F[7] : F[1],
                          slot_view == FrameView::kPose ? F[11] : F[2]};
      const float u[3] = {om[1] * p[2] - om[2] * p[1] + vl[0], om[2] * p[0] - om[0] * p[2] + vl[1],
                          om[0] * p[1] - om[1] * p[0] + vl[2]};
      if (slot_view == FrameView::kPosition) {
#pragma unroll
        for (int i = 0; i < 3; ++i) b[s][i] = u[i];
        continue;
      }
#pragma unroll
      for (int i = 0; i < 3; ++i) {  // Rᵀu: column i of R is (F[i], F[rs + i], F[2 rs + i])
        b[s][3 + i] = F[i] * u[0] + F[rs + i] * u[1] + F[2 * rs + i] * u[2];
      }
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) b[s][i] = F[i] * om[0] + F[rs + i] * om[1] + F[2 * rs + i] * om[2];
  }
  for (int r = 0; r < num_inner_residuals; ++r) {
    const float *row = Jin + static_cast<size_t>(r) * Ji;
    float acc = 0.f;
    for (int s = 0; s < nF; ++s) {
      if (!moves[s]) continue;
      const float *g = row + map.inner_col[map.frame_inner[s]];
      const int k_end = LinkFrameViewTangent(map.frame_view[s]);
      for (int k = 0; k < k_end; ++k) acc += g[k] * b[s][k];
    }
    Jout[static_cast<size_t>(r) * Jo + c] = acc;
  }
}

}  // namespace factor
}  // namespace cunlsdx
