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
 * 16 floats) and 3D points (and normals), 3 floats each:
 *   - point-to-point: r = p - T q (3 rows);
 *   - point-to-plane: r = n · (p - T q) (1 row), n the plane normal at p;
 *   - symmetric point-to-plane: r = (T⁻¹ p - T q) · (n_p + n_q) (1 row), T the half transform:
 *     zero at p = T² q.
 * Jacobians are 3 x 6 or 1 x 6, row-major, columns [∂/∂φ | ∂/∂ρ] of the right perturbation
 * T Exp([φ, ρ]) (rotation first). One factor per call, any thread mapping; `residual` must not be
 * nullptr, a nullptr `jacobian` skips the Jacobian. Device code only: compiles with NVRTC.
 */

#pragma once

namespace cunlsdx {
namespace factor {

namespace detail {

/** Copies a 3-vector into registers (so later stores through an output cannot alias it). */
__device__ __forceinline__ void Read3(const float *input, float *output) {
  output[0] = input[0];
  output[1] = input[1];
  output[2] = input[2];
}

/** Reads R (row-major 3 x 3) and t of a row-major 4 x 4 SE(3) pose. */
__device__ __forceinline__ void ReadRotationTranslation(const float *pose, float (*R)[3],
                                                        float *t) {
#pragma unroll
  for (int i = 0; i < 3; i++) {
    t[i] = pose[i * 4 + 3];
#pragma unroll
    for (int j = 0; j < 3; j++) {
      R[i][j] = pose[i * 4 + j];
    }
  }
}

}  // namespace detail

/**
 * @brief Point-to-point residual r = p - (R q + t) of one factor and its 3 x 6 Jacobian
 * [R [q]x | -R].
 *
 * T maps q's frame to p's: the residual is zero when p = T q. Derivation: T Exp([φ, ρ]) q ≈
 * T q + R ([φ]x q + ρ) = T q - R [q]x φ + R ρ, so ∂r/∂φ = R [q]x and ∂r/∂ρ = -R.
 *
 * @param pose [in] 16 floats, row-major 4 x 4: the SE(3) state T.
 * @param p_point [in] 3 floats: the point p (in the frame T maps to).
 * @param q_point [in] 3 floats: the point q (in the frame T maps from).
 * @param residual [out] 3 floats.
 * @param jacobian [out] 3 x 6 floats, row-major; or nullptr to skip the Jacobian.
 */
__device__ __forceinline__ void PointToPointLinearize(const float *pose, const float *p_point,
                                                      const float *q_point, float *residual,
                                                      float *jacobian) {
  float R[3][3], t[3], p[3], q[3];
  detail::ReadRotationTranslation(pose, R, t);
  detail::Read3(p_point, p);
  detail::Read3(q_point, q);

#pragma unroll
  for (int i = 0; i < 3; i++) {
    float Tq_i = t[i];
#pragma unroll
    for (int j = 0; j < 3; j++) {
      Tq_i += R[i][j] * q[j];
    }
    residual[i] = p[i] - Tq_i;
  }

  if (jacobian != nullptr) {
    // Row i: [R [q]x | -R], with (R [q]x)_i = (R_i × q)ᵀ.
#pragma unroll
    for (int i = 0; i < 3; i++) {
      jacobian[i * 6 + 0] = R[i][1] * q[2] - R[i][2] * q[1];
      jacobian[i * 6 + 1] = R[i][2] * q[0] - R[i][0] * q[2];
      jacobian[i * 6 + 2] = R[i][0] * q[1] - R[i][1] * q[0];
      jacobian[i * 6 + 3] = -R[i][0];
      jacobian[i * 6 + 4] = -R[i][1];
      jacobian[i * 6 + 5] = -R[i][2];
    }
  }
}

/**
 * @brief Point-to-plane residual r = n · (p - (R q + t)) of one factor (the signed distance of
 * T q from the plane through p with normal n) and its 1 x 6 Jacobian [n'ᵀ [q]x | -n'ᵀ],
 * n' = Rᵀ n.
 *
 * n is the plane normal at p, in p's frame (T does not rotate it): pass the normal of the target
 * cloud at p; a normal estimated at q must first be rotated into p's frame. The Jacobian is nᵀ
 * times the point-to-point Jacobian.
 *
 * @param pose [in] 16 floats, row-major 4 x 4: the SE(3) state T.
 * @param p_point [in] 3 floats: the point p on the plane (in the frame T maps to).
 * @param q_point [in] 3 floats: the point q (in the frame T maps from).
 * @param plane_normal [in] 3 floats: the plane normal n at p, in p's frame (unit length for a
 *        metric residual).
 * @param residual [out] 1 float.
 * @param jacobian [out] 6 floats; or nullptr to skip the Jacobian.
 */
__device__ __forceinline__ void PointToPlaneLinearize(const float *pose, const float *p_point,
                                                      const float *q_point,
                                                      const float *plane_normal, float *residual,
                                                      float *jacobian) {
  float R[3][3], t[3], p[3], q[3], normal[3];
  detail::ReadRotationTranslation(pose, R, t);
  detail::Read3(p_point, p);
  detail::Read3(q_point, q);
  detail::Read3(plane_normal, normal);

  float r = 0.0f;
#pragma unroll
  for (int i = 0; i < 3; i++) {
    float diff_i = p[i] - t[i];
#pragma unroll
    for (int j = 0; j < 3; j++) {
      diff_i -= R[i][j] * q[j];
    }
    r += normal[i] * diff_i;
  }
  residual[0] = r;

  if (jacobian != nullptr) {
    float np[3];  // n' = Rᵀ n, the normal in the body frame
#pragma unroll
    for (int j = 0; j < 3; j++) {
      np[j] = 0.0f;
#pragma unroll
      for (int i = 0; i < 3; i++) {
        np[j] += R[i][j] * normal[i];
      }
    }

    // Rotation columns n'ᵀ [q]x = (n' × q)ᵀ, translation columns -n'ᵀ.
    jacobian[0] = np[1] * q[2] - np[2] * q[1];
    jacobian[1] = np[2] * q[0] - np[0] * q[2];
    jacobian[2] = np[0] * q[1] - np[1] * q[0];
    jacobian[3] = -np[0];
    jacobian[4] = -np[1];
    jacobian[5] = -np[2];
  }
}

/**
 * @brief Symmetric point-to-plane residual r = (T⁻¹ p - T q) · N of one factor, N = n_p + n_q,
 * and its 1 x 6 Jacobian [n_Rᵀ [q]x + Nᵀ [u]x | -(n_R + N)ᵀ], with n_R = Rᵀ N and
 * u = T⁻¹ p = Rᵀ (p - t).
 *
 * T is the half transform: the residual is zero when T⁻¹ p = T q, i.e. p = T² q. T² maps q's frame
 * to p's, the same direction as the point-to-point and point-to-plane T (zero at p = T q), so
 * the full transform of a symmetric solve is T². Derivation, right perturbation T Exp([φ, ρ]):
 * ∂(T q)/∂[φ, ρ] = [-R [q]x | R] and, with (T Exp(δ))⁻¹ = Exp(-δ) T⁻¹,
 * ∂(T⁻¹ p)/∂[φ, ρ] = [[u]x | -I].
 *
 * @param pose [in] 16 floats, row-major 4 x 4: the half transform T.
 * @param p_point [in] 3 floats: the point p (target frame).
 * @param q_point [in] 3 floats: the point q (source frame).
 * @param p_normal [in] 3 floats: the surface normal n_p at p.
 * @param q_normal [in] 3 floats: the surface normal n_q at q.
 * @param residual [out] 1 float.
 * @param jacobian [out] 6 floats; or nullptr to skip the Jacobian.
 */
__device__ __forceinline__ void SymmetricPointToPlaneLinearize(
    const float *pose, const float *p_point, const float *q_point, const float *p_normal,
    const float *q_normal, float *residual, float *jacobian) {
  float R[3][3], t[3], p[3], q[3];
  detail::ReadRotationTranslation(pose, R, t);
  detail::Read3(p_point, p);
  detail::Read3(q_point, q);

  float N[3];  // combined normal n_p + n_q
#pragma unroll
  for (int i = 0; i < 3; i++) {
    N[i] = p_normal[i] + q_normal[i];
  }

  float Tq[3];  // T q = R q + t
#pragma unroll
  for (int i = 0; i < 3; i++) {
    Tq[i] = t[i];
#pragma unroll
    for (int j = 0; j < 3; j++) {
      Tq[i] += R[i][j] * q[j];
    }
  }

  float u[3];  // T⁻¹ p = Rᵀ (p - t)
#pragma unroll
  for (int j = 0; j < 3; j++) {
    u[j] = 0.0f;
#pragma unroll
    for (int i = 0; i < 3; i++) {
      u[j] += R[i][j] * (p[i] - t[i]);
    }
  }

  float r = 0.0f;
#pragma unroll
  for (int i = 0; i < 3; i++) {
    r += N[i] * (u[i] - Tq[i]);
  }
  residual[0] = r;

  if (jacobian != nullptr) {
    float n_R[3];  // Rᵀ N
#pragma unroll
    for (int j = 0; j < 3; j++) {
      n_R[j] = 0.0f;
#pragma unroll
      for (int i = 0; i < 3; i++) {
        n_R[j] += R[i][j] * N[i];
      }
    }

    // Rotation columns: n_Rᵀ [q]x + Nᵀ [u]x, with aᵀ [b]x = (a × b)ᵀ.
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
