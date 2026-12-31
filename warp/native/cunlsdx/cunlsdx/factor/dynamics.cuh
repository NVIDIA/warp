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
 * @file dynamics.cuh
 * @brief Dynamics factors between consecutive knots k and k+1 of a trajectory, with a time step
 * dt per factor. Device code only: compiles with NVRTC.
 *
 * Each model is a struct holding its parameters and sizes (kStates, kRows, kColumns), with one
 * function, Linearize(states, time_step, ..., residual, jacobian): one factor per call, any
 * thread mapping, outputs in any memory, `jacobian` skipped when nullptr.
 *
 * Pose residuals are step defects e = Log((X_k Exp(dt ξ))⁻¹ X_{k+1}) on the right-perturbed
 * tangent ([v_x, v_y, θ] for SE(2), [φ, ρ] for SE(3)). Jacobian columns follow the states in
 * order.
 */

#pragma once

#include "cunlsdx/core/memory.cuh"
#include "cunlsdx/lie/lie.cuh"

namespace cunlsdx {
namespace factor {

/**
 * @brief SE(2) kinematics: r = Log((X_k Exp(dt ξ_k))⁻¹ X_{k+1}) (3 rows, tangent [v_x, v_y, θ]).
 *
 * States X_k (SE(2), row-major 3 x 3), ξ_k (body twist [v_x, v_y, ω], 3 floats), X_{k+1}; Jacobian
 * columns [X_k (3), ξ_k (3), X_{k+1} (3)].
 */
struct SE2Kinematics {
  static constexpr int kStates = 3;           ///< State pointers.
  static constexpr int kRows = 3;             ///< Residual rows.
  static constexpr int kColumns = 3 + 3 + 3;  ///< Jacobian columns: X_k, ξ_k, X_{k+1}.

  /**
   * @brief The SE(2) kinematics residual of one factor and, when
   * `jacobian` is set, its Jacobian.
   *
   * One factor per call, any thread mapping; the outputs may live in any memory.
   *
   * @param states [in] kStates state pointers: X_k (SE(2), 9 floats), ξ_k (3 floats), X_{k+1}.
   * @param time_step [in] The factor's time step dt (> 0).
   * @param residual [out] kRows floats (must not be nullptr).
   * @param jacobian [out] kRows x kColumns floats, row-major; or nullptr to skip it.
   */
  __device__ __forceinline__ void Linearize(float const *const *states, float time_step,
                                            float *residual, float *jacobian) const {
    const lie::detail::SE2Element X = lie::detail::SE2Load(states[0]);
    const float *xi = states[1];
    const lie::detail::SE2Element Y = lie::detail::SE2Load(states[2]);
    const float dt = time_step;
    const float step[3] = {dt * LoadReadOnly(xi), dt * LoadReadOnly(xi + 1),
                           dt * LoadReadOnly(xi + 2)};
    lie::detail::SE2Element E;
    float res[3];
    lie::detail::SE2StepDefect(X, Y, step, &E, res);

    residual[0] = res[0];
    residual[1] = res[1];
    residual[2] = res[2];

    if (jacobian != nullptr) {
      // ∂r/∂X_k = -J_l⁻¹(r) Ad(E⁻¹); ∂r/∂ξ = -dt J_l⁻¹(r) J_r(step); ∂r/∂X_{k+1} = J_r⁻¹(r).
      lie::detail::SE2StepDefectJacobian J;
      lie::detail::SE2StepDefectJacobianInit(res, step, E, &J);
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        float *row = jacobian + i * kColumns;
        lie::detail::SE2StepDefectRow(J, i, dt, row, row + 3, row + 6);
      }
    }
  }
};

/**
 * @brief SE(2) differential drive: the SE(2) kinematics defect with ξ = [r (ω_R + ω_L) / 2, 0, r
 * (ω_R - ω_L) / b] (3 rows).
 *
 * States T_k (SE(2)), u_k = [ω_L, ω_R] (wheel angular rates, 2 floats), T_{k+1}; Jacobian columns
 * [T_k (3), u_k (2), T_{k+1} (3)].
 */
struct SE2DifferentialDrive {
  static constexpr int kStates = 3;           ///< State pointers.
  static constexpr int kRows = 3;             ///< Residual rows.
  static constexpr int kColumns = 3 + 2 + 3;  ///< Jacobian columns: T_k, u_k, T_{k+1}.
  float wheel_radius;                         ///< Wheel radius r [m] (> 0).
  float track_width;                          ///< Track width b [m] (> 0).

  /**
   * @brief The SE(2) differential-drive residual of one factor and, when `jacobian` is set, its
   * Jacobian.
   *
   * One factor per call, any thread mapping; the outputs may live in any memory.
   *
   * @param states [in] kStates state pointers: T_k (SE(2), 9 floats), u_k = [ω_L, ω_R] (2 floats),
   *        T_{k+1}.
   * @param time_step [in] The factor's time step dt (> 0).
   * @param residual [out] kRows floats (must not be nullptr).
   * @param jacobian [out] kRows x kColumns floats, row-major; or nullptr to skip it.
   */
  __device__ __forceinline__ void Linearize(float const *const *states, float time_step,
                                            float *residual, float *jacobian) const {
    const lie::detail::SE2Element X = lie::detail::SE2Load(states[0]);
    const float *u = states[1];
    const lie::detail::SE2Element Y = lie::detail::SE2Load(states[2]);
    const float dt = time_step;
    const float wl = LoadReadOnly(u), wr = LoadReadOnly(u + 1);
    const float r = wheel_radius, b = track_width;

    // Step dt ξ, ξ = [r (ω_R + ω_L) / 2, 0, r (ω_R - ω_L) / b], and the defect.
    const float step[3] = {dt * 0.5f * r * (wr + wl), 0.f, dt * r / b * (wr - wl)};
    lie::detail::SE2Element E;
    float res[3];
    lie::detail::SE2StepDefect(X, Y, step, &E, res);

    residual[0] = res[0];
    residual[1] = res[1];
    residual[2] = res[2];

    if (jacobian != nullptr) {
      // Step defect rows (lie::detail::SE2StepDefectRow), with
      // ∂ξ/∂u = [[r/2, r/2], [0, 0], [-r/b, r/b]].
      lie::detail::SE2StepDefectJacobian J;
      lie::detail::SE2StepDefectJacobianInit(res, step, E, &J);
      const float half_r = 0.5f * r, r_over_b = r / b;
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        float *row = jacobian + i * kColumns;
        float m[3];
        lie::detail::SE2StepDefectRow(J, i, dt, row, m, row + 5);
        row[3] = m[0] * half_r - m[2] * r_over_b;
        row[4] = m[0] * half_r + m[2] * r_over_b;
      }
    }
  }
};

/**
 * @brief SE(2) kinematic bicycle: the pose defect with ξ = [v, 0, v tan δ / L] (3 rows), then the
 * Euler rows z_{k+1} - z_k - dt u_k (2 rows).
 *
 * States T_k (SE(2)), z_k = [v, δ] (speed, steering angle), u_k = [a, δ̇] (acceleration, steering
 * rate), T_{k+1}, z_{k+1}; Jacobian columns [T_k (3), z_k (2), u_k (2), T_{k+1} (3), z_{k+1} (2)].
 */
struct SE2KinematicBicycle {
  static constexpr int kStates = 5;  ///< State pointers.
  static constexpr int kRows = 5;    ///< Residual rows.
  /** Jacobian columns: T_k, z_k, u_k, T_{k+1}, z_{k+1}. */
  static constexpr int kColumns = 3 + 2 + 2 + 3 + 2;
  float wheelbase;  ///< Wheelbase L [m] (> 0).

  /**
   * @brief The SE(2) kinematic-bicycle residual of one factor and, when
   * `jacobian` is set, its Jacobian.
   *
   * One factor per call, any thread mapping; the outputs may live in any memory.
   *
   * @param states [in] kStates state pointers: T_k (SE(2), 9 floats), z_k = [v, δ], u_k = [a, δ̇]
   *        (2 floats each), T_{k+1}, z_{k+1}.
   * @param time_step [in] The factor's time step dt (> 0).
   * @param residual [out] kRows floats (must not be nullptr).
   * @param jacobian [out] kRows x kColumns floats, row-major; or nullptr to skip it.
   */
  __device__ __forceinline__ void Linearize(float const *const *states, float time_step,
                                            float *residual, float *jacobian) const {
    const lie::detail::SE2Element X = lie::detail::SE2Load(states[0]);
    const float *z = states[1];
    const float *u = states[2];
    const lie::detail::SE2Element Y = lie::detail::SE2Load(states[3]);
    const float *z_next = states[4];
    const float dt = time_step;
    const float v = LoadReadOnly(z), tan_delta = tanf(LoadReadOnly(z + 1));
    const float a = LoadReadOnly(u), steer_rate = LoadReadOnly(u + 1);

    // Pose: step dt ξ with ξ = [v, 0, v tan δ / L]. Speed and steering: Euler.
    const float step[3] = {dt * v, 0.f, dt * v * tan_delta / wheelbase};
    lie::detail::SE2Element E;
    float res[3];
    lie::detail::SE2StepDefect(X, Y, step, &E, res);

    residual[0] = res[0];
    residual[1] = res[1];
    residual[2] = res[2];
    residual[3] = LoadReadOnly(z_next) - v - dt * a;
    residual[4] = LoadReadOnly(z_next + 1) - LoadReadOnly(z + 1) - dt * steer_rate;

    if (jacobian != nullptr) {
      // Pose rows: step defect rows (lie::detail::SE2StepDefectRow) with
      // ∂ξ/∂z = [[1, 0], [0, 0], [tan δ / L, v (1 + tan² δ) / L]]; nothing on u_k
      // and z_{k+1}.
      lie::detail::SE2StepDefectJacobian J;
      lie::detail::SE2StepDefectJacobianInit(res, step, E, &J);
      const float dw_dv = tan_delta / wheelbase;
      const float dw_ddelta = v * (1.f + tan_delta * tan_delta) / wheelbase;
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        float *row = jacobian + i * kColumns;
        float m[3];
        lie::detail::SE2StepDefectRow(J, i, dt, row, m, row + 7);
        row[3] = m[0] + m[2] * dw_dv;
        row[4] = m[2] * dw_ddelta;
        row[5] = 0.f;
        row[6] = 0.f;
        row[10] = 0.f;
        row[11] = 0.f;
      }
      // Speed and steering rows: z_{k+1} - z_k - dt u_k.
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        float *row = jacobian + (3 + i) * kColumns;
#pragma unroll
        for (int j = 0; j < kColumns; ++j) {
          row[j] = 0.f;
        }
        row[3 + i] = -1.f;
        row[5 + i] = -dt;
        row[10 + i] = 1.f;
      }
    }
  }
};

/**
 * @brief SE(3) kinematics: e = Log((T_k Exp(dt ξ_k))⁻¹ T_{k+1}) (6 rows, tangent [φ, ρ]).
 *
 * States T_k (SE(3), row-major 4 x 4), ξ_k (body twist [ω, v], 6 floats), T_{k+1}; Jacobian columns
 * [T_k (6), ξ_k (6), T_{k+1} (6)].
 */
struct SE3Kinematics {
  static constexpr int kStates = 3;           ///< State pointers.
  static constexpr int kRows = 6;             ///< Residual rows.
  static constexpr int kColumns = 6 + 6 + 6;  ///< Jacobian columns: T_k, ξ_k, T_{k+1}.

  /**
   * @brief The SE(3) kinematics residual of one factor and, when
   * `jacobian` is set, its Jacobian.
   *
   * One factor per call, any thread mapping; the outputs may live in any memory.
   *
   * @param states [in] kStates state pointers: T_k (SE(3), 16 floats, rows 0..2 read), ξ_k (6
   *        floats), T_{k+1}.
   * @param time_step [in] The factor's time step dt (> 0).
   * @param residual [out] kRows floats (must not be nullptr).
   * @param jacobian [out] kRows x kColumns floats, row-major; or nullptr to skip it.
   */
  __device__ __forceinline__ void Linearize(float const *const *states, float time_step,
                                            float *residual, float *jacobian) const {
    float X[12], Y[12];
    lie::detail::SE3LoadRows(states[0], X);
    const float *xi = states[1];
    lie::detail::SE3LoadRows(states[2], Y);
    const float dt = time_step;
    float step[6];
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      step[i] = dt * LoadReadOnly(xi + i);
    }

    float E[16], e[6];
    lie::detail::SE3StepDefect(X, Y, step, E, e);

#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      residual[i] = e[i];
    }

    if (jacobian != nullptr) {
      // ∂e/∂T_k = -J_l⁻¹(e) Ad(E⁻¹); ∂e/∂ξ = -dt J_l⁻¹(e) J_r(step);
      // ∂e/∂T_{k+1} = J_r⁻¹(e) = J_l⁻¹(-e).
      lie::detail::SE3StepDefectJacobian J;
      lie::detail::SE3StepDefectJacobianInit(e, step, E, &J);
#pragma unroll
      for (int i = 0; i < kRows; ++i) {
        float *row = jacobian + i * kColumns;
        float lad[6], lj[6];
        lie::detail::SE3StepDefectRow(J, i, lad, lj);
#pragma unroll
        for (int j = 0; j < 6; ++j) {
          row[j] = -lad[j];
          row[6 + j] = -dt * lj[j];
          row[12 + j] = J.Jr_inv[i * 6 + j];
        }
      }
    }
  }
};

/**
 * @brief SE(3) differential drive: rows 2..5 of the SE(3) step defect with ξ = [0, 0, ω, v, 0, 0],
 * ω = r (ω_R - ω_L) / b, v = r (ω_R + ω_L) / 2 (4 rows: yaw and the three translation rows).
 *
 * States T_k (SE(3)), u_k = [ω_L, ω_R] (wheel angular rates), T_{k+1}; Jacobian columns [T_k (6),
 * u_k (2), T_{k+1} (6)].
 */
struct SE3DifferentialDrive {
  static constexpr int kStates = 3;           ///< State pointers.
  static constexpr int kRows = 4;             ///< Residual rows.
  static constexpr int kColumns = 6 + 2 + 6;  ///< Jacobian columns: T_k, u_k, T_{k+1}.
  float wheel_radius;                         ///< Wheel radius r [m] (> 0).
  float track_width;                          ///< Track width b [m] (> 0).

  /**
   * @brief The SE(3) differential-drive residual of one factor and, when `jacobian` is set, its
   * Jacobian.
   *
   * One factor per call, any thread mapping; the outputs may live in any memory.
   *
   * @param states [in] kStates state pointers: T_k (SE(3), 16 floats, rows 0..2 read), u_k = [ω_L,
   *        ω_R] (2 floats), T_{k+1}.
   * @param time_step [in] The factor's time step dt (> 0).
   * @param residual [out] kRows floats (must not be nullptr).
   * @param jacobian [out] kRows x kColumns floats, row-major; or nullptr to skip it.
   */
  __device__ __forceinline__ void Linearize(float const *const *states, float time_step,
                                            float *residual, float *jacobian) const {
    float X[12], Y[12];
    lie::detail::SE3LoadRows(states[0], X);
    const float *u = states[1];
    lie::detail::SE3LoadRows(states[2], Y);
    const float dt = time_step;
    const float wl = LoadReadOnly(u), wr = LoadReadOnly(u + 1);
    const float r = wheel_radius, b = track_width;

    // Step dt ξ, ξ = [0, 0, ω, v, 0, 0], and e = Log((X Exp(dt ξ))⁻¹ Y).
    const float step[6] = {0.f, 0.f, dt * r / b * (wr - wl), dt * 0.5f * r * (wr + wl), 0.f, 0.f};
    float E[16], e[6];
    lie::detail::SE3StepDefect(X, Y, step, E, e);

#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      residual[i] = e[2 + i];
    }

    if (jacobian != nullptr) {
      // Full-row Jacobians, rows 2..5 of the step defect (lie::detail::SE3StepDefectRow),
      // with ∂ξ/∂u: ξ_2 = ω = (r/b)(ω_R - ω_L), ξ_3 = v = (r/2)(ω_R + ω_L).
      lie::detail::SE3StepDefectJacobian J;
      lie::detail::SE3StepDefectJacobianInit(e, step, E, &J);
      const float half_r = 0.5f * r, r_over_b = r / b;
#pragma unroll
      for (int i = 0; i < kRows; ++i) {
        float *row = jacobian + i * kColumns;
        float lad[6], lj[6];
        lie::detail::SE3StepDefectRow(J, 2 + i, lad, lj);
        const float m2 = -dt * lj[2], m3 = -dt * lj[3];  // ∂e/∂ξ_2, ∂e/∂ξ_3 times dt
#pragma unroll
        for (int j = 0; j < 6; ++j) {
          row[j] = -lad[j];
          row[8 + j] = J.Jr_inv[(2 + i) * 6 + j];
        }
        row[6] = -m2 * r_over_b + m3 * half_r;
        row[7] = m2 * r_over_b + m3 * half_r;
      }
    }
  }
};

/**
 * @brief SE(3) kinematic bicycle: rows 2..5 of the SE(3) step defect with ξ = [0, 0, v tan δ / L,
 * v, 0, 0] (4 rows), then the Euler rows z_{k+1} - z_k - dt u_k (2 rows).
 *
 * States T_k (SE(3)), z_k = [v, δ], u_k = [a, δ̇], T_{k+1}, z_{k+1}; Jacobian columns [T_k (6), z_k
 * (2), u_k (2), T_{k+1} (6), z_{k+1} (2)].
 */
struct SE3KinematicBicycle {
  static constexpr int kStates = 5;  ///< State pointers.
  static constexpr int kRows = 6;    ///< Residual rows.
  /** Jacobian columns: T_k, z_k, u_k, T_{k+1}, z_{k+1}. */
  static constexpr int kColumns = 6 + 2 + 2 + 6 + 2;
  float wheelbase;  ///< Wheelbase L [m] (> 0).

  /**
   * @brief The SE(3) kinematic-bicycle residual of one factor and, when
   * `jacobian` is set, its Jacobian.
   *
   * One factor per call, any thread mapping; the outputs may live in any memory.
   *
   * @param states [in] kStates state pointers: T_k (SE(3), 16 floats, rows 0..2 read), z_k = [v,
   *        δ], u_k = [a, δ̇] (2 floats each), T_{k+1}, z_{k+1}.
   * @param time_step [in] The factor's time step dt (> 0).
   * @param residual [out] kRows floats (must not be nullptr).
   * @param jacobian [out] kRows x kColumns floats, row-major; or nullptr to skip it.
   */
  __device__ __forceinline__ void Linearize(float const *const *states, float time_step,
                                            float *residual, float *jacobian) const {
    float X[12], Y[12];
    lie::detail::SE3LoadRows(states[0], X);
    const float *z = states[1];
    const float *u = states[2];
    lie::detail::SE3LoadRows(states[3], Y);
    const float *z_next = states[4];
    const float dt = time_step;
    const float v = LoadReadOnly(z), delta = LoadReadOnly(z + 1), tan_delta = tanf(delta);

    // Pose: step dt ξ, ξ = [0, 0, v tan δ / L, v, 0, 0]. Speed and steering: Euler.
    const float step[6] = {0.f, 0.f, dt * v * tan_delta / wheelbase, dt * v, 0.f, 0.f};
    float E[16], e[6];
    lie::detail::SE3StepDefect(X, Y, step, E, e);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      residual[i] = e[2 + i];
    }
    residual[4] = LoadReadOnly(z_next) - v - dt * LoadReadOnly(u);
    residual[5] = LoadReadOnly(z_next + 1) - delta - dt * LoadReadOnly(u + 1);

    if (jacobian != nullptr) {
      // Pose rows: rows 2..5 of the step defect (lie::detail::SE3StepDefectRow) with
      // ∂ξ/∂z: ξ_2 = v tan δ / L, ξ_3 = v; nothing on u, z_{k+1}.
      lie::detail::SE3StepDefectJacobian J;
      lie::detail::SE3StepDefectJacobianInit(e, step, E, &J);
      const float dw_dv = tan_delta / wheelbase;
      const float dw_ddelta = v * (1.f + tan_delta * tan_delta) / wheelbase;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float *row = jacobian + i * kColumns;
        float lad[6], lj[6];
        lie::detail::SE3StepDefectRow(J, 2 + i, lad, lj);
        const float m2 = -dt * lj[2], m3 = -dt * lj[3];  // ∂e/∂ξ_2, ∂e/∂ξ_3 times dt
#pragma unroll
        for (int j = 0; j < 6; ++j) {
          row[j] = -lad[j];
          row[10 + j] = J.Jr_inv[(2 + i) * 6 + j];
        }
        row[6] = m2 * dw_dv + m3;
        row[7] = m2 * dw_ddelta;
        row[8] = 0.f;
        row[9] = 0.f;
        row[16] = 0.f;
        row[17] = 0.f;
      }
      // Speed and steering rows: z_{k+1} - z_k - dt u_k.
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        float *row = jacobian + (4 + i) * kColumns;
#pragma unroll
        for (int j = 0; j < kColumns; ++j) {
          row[j] = 0.f;
        }
        row[6 + i] = -1.f;
        row[8 + i] = -dt;
        row[16 + i] = 1.f;
      }
    }
  }
};

/**
 * @brief SO(3) kinematics: r = Log((R_k Exp(dt ω_k))ᵀ R_{k+1}) (3 rows, tangent [φ]).
 *
 * States R_k (SO(3), row-major 3 x 3), ω_k (body angular rate, 3 floats), R_{k+1}; Jacobian columns
 * [R_k (3), ω_k (3), R_{k+1} (3)].
 */
struct SO3Kinematics {
  static constexpr int kStates = 3;           ///< State pointers.
  static constexpr int kRows = 3;             ///< Residual rows.
  static constexpr int kColumns = 3 + 3 + 3;  ///< Jacobian columns: R_k, ω_k, R_{k+1}.

  /**
   * @brief The SO(3) kinematics residual of one factor and, when
   * `jacobian` is set, its Jacobian.
   *
   * One factor per call, any thread mapping; the outputs may live in any memory.
   *
   * @param states [in] kStates state pointers: R_k (SO(3), 9 floats), ω_k (3 floats), R_{k+1}.
   * @param time_step [in] The factor's time step dt (> 0).
   * @param residual [out] kRows floats (must not be nullptr).
   * @param jacobian [out] kRows x kColumns floats, row-major; or nullptr to skip it.
   */
  __device__ __forceinline__ void Linearize(float const *const *states, float time_step,
                                            float *residual, float *jacobian) const {
    const float *Rk = states[0];
    const float *w = states[1];
    const float *Rn = states[2];
    float X[9], Y[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      X[i] = LoadReadOnly(Rk + i);
      Y[i] = LoadReadOnly(Rn + i);
    }
    const float dt = time_step;
    const float step[3] = {dt * LoadReadOnly(w), dt * LoadReadOnly(w + 1),
                           dt * LoadReadOnly(w + 2)};

    // r = Log((X E)ᵀ Y) with E = Exp(step).
    float E[9], Phi[9], D[9], res[3];
    lie::SO3Exp(step, E, 3);
    lie::detail::Mat3Mul(X, E, Phi);
#pragma unroll
    for (int i = 0; i < 3; ++i)
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        D[i * 3 + j] = Phi[i] * Y[j] + Phi[3 + i] * Y[3 + j] + Phi[6 + i] * Y[6 + j];
      }
    lie::SO3Log(D, 3, res);

    residual[0] = res[0];
    residual[1] = res[1];
    residual[2] = res[2];

    if (jacobian != nullptr) {
      // ∂r/∂R_k = -J_l⁻¹(r) Eᵀ (Ad(E⁻¹) = Eᵀ); ∂r/∂ω = -dt J_l⁻¹(r) J_r(step);
      // ∂r/∂R_{k+1} = J_r⁻¹(r) = J_l⁻¹(-r).
      float Jl_inv[9], Jr_inv[9], Jr_step[9];
      lie::SO3LeftJacobianInverse(res, Jl_inv, 3);
      const float minus_r[3] = {-res[0], -res[1], -res[2]};
      lie::SO3LeftJacobianInverse(minus_r, Jr_inv, 3);
      const float minus_step[3] = {-step[0], -step[1], -step[2]};
      lie::SO3LeftJacobian(minus_step, Jr_step, 3);
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        float *row = jacobian + i * kColumns;
        const float *l = Jl_inv + 3 * i;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          // (l Eᵀ)_j = Σ_k l_k E[j][k]
          row[j] = -(l[0] * E[j * 3] + l[1] * E[j * 3 + 1] + l[2] * E[j * 3 + 2]);
          row[3 + j] = -dt * (l[0] * Jr_step[j] + l[1] * Jr_step[3 + j] + l[2] * Jr_step[6 + j]);
          row[6 + j] = Jr_inv[3 * i + j];
        }
      }
    }
  }
};

/**
 * @brief Physical parameters of a quadrotor in X configuration (same layout as cuNLS's
 * QuadrotorParameters). Rotor i sits at a (s_x, s_y), a = arm_length / √2, (s_x, s_y) = (+1, -1),
 * (-1, +1), (+1, +1), (-1, -1) for i = 0..3; rotors 0 and 1 exert the yaw torque -k_m f_i, rotors 2
 * and 3 +k_m f_i.
 */
struct QuadrotorParameters {
  float mass;                ///< Mass m [kg] (> 0).
  float inertia[3];          ///< Diagonal body inertia (J_x, J_y, J_z) [kg m²] (> 0).
  float arm_length;          ///< Rotor distance from the center [m].
  float torque_coefficient;  ///< k_m: yaw reaction torque per unit thrust [m].
  float linear_drag;         ///< Linear drag D: v̇ gets -D v [1/s] (>= 0).
  float gravity;             ///< Gravity g [m/s²] (e.g. 9.81), along -z of the world frame.
};

namespace detail {

/**
 * @brief Writes the rows of one factor into caller memory: the residual, then each Jacobian row
 * (the sink the one-factor Linearize functions of the rigid-body models pass to their rows).
 */
struct RowsToMemory {
  float *residual;  ///< kRows floats.
  float *jacobian;  ///< kRows x kColumns floats, row-major (or nullptr: rows are not requested).
  int columns;      ///< kColumns.
  /** @brief Stores the residual (`rows` floats). */
  __device__ __forceinline__ void Residual(const float *values, int rows) const {
    for (int i = 0; i < rows; ++i) {
      residual[i] = values[i];
    }
  }
  /** @brief Stores Jacobian row `row`. */
  __device__ __forceinline__ void JacobianRow(int row, const float *values) const {
    for (int j = 0; j < columns; ++j) {
      jacobian[row * columns + j] = values[j];
    }
  }
};

/**
 * @brief The quadrotor rows of one factor from its loaded inputs: the residual, then (with
 * kJacobian) the Jacobian one row at a time, each handed to `sink` (Residual, JacobianRow). The
 * math is in the Quadrotor comment.
 *
 * @param X, Y [in] 16 floats each: T_k and T_{k+1}, row-major 4 x 4 (rows 0..2 used).
 * @param v, w [in] 3 floats each: v_k, ω_k. @param f [in] 4 floats: the rotor thrusts f_k.
 * @param vn, wn [in] 3 floats each: v_{k+1}, ω_{k+1}. @param dt [in] The time step.
 */
template <bool kJacobian, class Sink>
__device__ __forceinline__ void QuadrotorRows(const QuadrotorParameters &prm, const float *X,
                                              const float *Y, const float *v, const float *w,
                                              const float *f, const float *vn, const float *wn,
                                              float dt, const Sink &sink) {
  constexpr int kRows = 12;
  constexpr int kColumns = 6 + 3 + 3 + 4 + 6 + 3 + 3;
  const float *R = X;  // rows 0..2, pitch 4

  // Pose twist ξ = [ω; Rᵀ v] (Ṫ = T ξ^ gives ṗ = v, Ṙ = R ω^).
  float rho[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    rho[i] = R[i] * v[0] + R[4 + i] * v[1] + R[8 + i] * v[2];
  }
  const float step[6] = {dt * w[0], dt * w[1], dt * w[2], dt * rho[0], dt * rho[1], dt * rho[2]};
  float E[16], e[6];
  lie::detail::SE3StepDefect(X, Y, step, E, e);

  const float inv_m = 1.f / prm.mass;
  const float thrust = f[0] + f[1] + f[2] + f[3];
  const float a = prm.arm_length * 0.70710678f;  // arm / √2
  const float km = prm.torque_coefficient;
  // τ = Σ_i [y_i f_i, -x_i f_i, σ_i k_m f_i] for the X layout of QuadrotorParameters.
  const float tau[3] = {a * (-f[0] + f[1] + f[2] - f[3]), a * (-f[0] + f[1] - f[2] + f[3]),
                        km * (-f[0] - f[1] + f[2] + f[3])};
  const float J[3] = {prm.inertia[0], prm.inertia[1], prm.inertia[2]};
  const float Jw[3] = {J[0] * w[0], J[1] * w[1], J[2] * w[2]};
  const float gyro[3] = {w[1] * Jw[2] - w[2] * Jw[1], w[2] * Jw[0] - w[0] * Jw[2],
                         w[0] * Jw[1] - w[1] * Jw[0]};  // ω × J ω

  float res[kRows];
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    res[i] = e[i];
  }
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const float accel =
        R[i * 4 + 2] * thrust * inv_m - prm.linear_drag * v[i] - (i == 2 ? prm.gravity : 0.f);
    res[6 + i] = vn[i] - v[i] - dt * accel;
    res[9 + i] = wn[i] - w[i] - dt * (tau[i] - gyro[i]) / J[i];
  }
  sink.Residual(res, kRows);
  if constexpr (!kJacobian) {
    return;
  }

  lie::detail::SE3StepDefectJacobian Jd;
  lie::detail::SE3StepDefectJacobianInit(e, step, E, &Jd);
  float row[kColumns];

  // Pose rows (lie::detail::RigidBodyPoseRow): ∂e/∂T_k, ∂e/∂v, ∂e/∂ω and ∂e/∂T_{k+1}; no thrust
  // dependence.
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    lie::detail::RigidBodyPoseRow<kColumns, 16>(Jd, i, dt, R, rho, row);
    sink.JacobianRow(i, row);
  }

  // Velocity rows: ∂/∂δφ = dt (Σf/m) R [e₃]x = dt (Σf/m) [R[:,1], -R[:,0], 0];
  // ∂/∂v = -(1 - dt D) I; ∂/∂f_k = -dt R[:,2] / m; ∂/∂v_{k+1} = I.
#pragma unroll
  for (int i = 0; i < 3; ++i) {
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      row[j] = 0.f;
    }
    const float s = dt * thrust * inv_m;
    row[0] = s * R[i * 4 + 1];
    row[1] = -s * R[i * 4 + 0];
    row[6 + i] = -(1.f - dt * prm.linear_drag);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      row[12 + k] = -dt * R[i * 4 + 2] * inv_m;
    }
    row[22 + i] = 1.f;
    sink.JacobianRow(6 + i, row);
  }

  // Rate rows: ∂/∂ω = -I + dt J⁻¹ ([ω]x J - [Jω]x); ∂/∂f = -dt J⁻¹ M_τ; ∂/∂ω_{k+1} = I.
  const float W[9] = {0.f, -w[2], w[1], w[2], 0.f, -w[0], -w[1], w[0], 0.f};
  const float V[9] = {0.f, -Jw[2], Jw[1], Jw[2], 0.f, -Jw[0], -Jw[1], Jw[0], 0.f};
  const float M_tau[12] = {-a, a, a, -a, -a, a, -a, a, -km, -km, km, km};
#pragma unroll
  for (int i = 0; i < 3; ++i) {
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      row[j] = 0.f;
    }
    const float s = dt / J[i];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      row[9 + j] = (i == j ? -1.f : 0.f) + s * (W[i * 3 + j] * J[j] - V[i * 3 + j]);
      row[25 + j] = i == j ? 1.f : 0.f;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      row[12 + k] = -s * M_tau[i * 4 + k];
    }
    sink.JacobianRow(9 + i, row);
  }
}

/**
 * @brief Loads the 7 states of a rigid-body factor: T_k and T_{k+1} (rows 0..2), v_k, ω_k,
 * the control (`num_controls` floats), v_{k+1}, ω_{k+1}.
 */
__device__ __forceinline__ void LoadRigidBodyStates(float const *const *states, int num_controls,
                                                    float *X, float *Y, float *v, float *w,
                                                    float *control, float *vn, float *wn) {
  lie::detail::SE3LoadRows(states[0], X);
  lie::detail::SE3LoadRows(states[4], Y);
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    v[i] = LoadReadOnly(states[1] + i);
    w[i] = LoadReadOnly(states[2] + i);
    vn[i] = LoadReadOnly(states[5] + i);
    wn[i] = LoadReadOnly(states[6] + i);
  }
  for (int i = 0; i < num_controls; ++i) {
    control[i] = LoadReadOnly(states[3] + i);
  }
}

}  // namespace detail

/**
 * @brief Quadrotor rigid-body dynamics with rotor thrusts as controls.
 *
 * Residual: the SE(3) step defect with ξ = [ω; Rᵀ v] (6 rows, [φ, ρ]), then the Euler rows of v̇ =
 * R e₃ Σf / m - D v - g e₃ (3 rows) and J ω̇ = τ(f) - ω × J ω (3 rows). States T_k (SE(3)), v_k
 * (world velocity), ω_k (body rate) (3 floats each), f_k (4 rotor thrusts), T_{k+1}, v_{k+1},
 * ω_{k+1}; Jacobian columns in that order (6 + 3 + 3 + 4 + 6 + 3 + 3).
 */
struct Quadrotor {
  static constexpr int kStates = 7;  ///< State pointers.
  static constexpr int kRows = 12;   ///< Residual rows.
  /** Jacobian columns: T_k, v_k, ω_k, f_k, T_{k+1}, v_{k+1}, ω_{k+1}. */
  static constexpr int kColumns = 6 + 3 + 3 + 4 + 6 + 3 + 3;
  QuadrotorParameters prm;  ///< The vehicle's physical parameters.

  /**
   * @brief The quadrotor residual of one factor and, when `jacobian` is set, its Jacobian.
   *
   * One factor per call, any thread mapping; the outputs may live in any memory.
   *
   * @param states [in] kStates state pointers: T_k (SE(3), 16 floats), v_k, ω_k (3 floats each),
   *        f_k (4 floats), T_{k+1}, v_{k+1}, ω_{k+1}.
   * @param time_step [in] The factor's time step dt (> 0).
   * @param residual [out] kRows floats (must not be nullptr).
   * @param jacobian [out] kRows x kColumns floats, row-major; or nullptr to skip it.
   */
  __device__ __forceinline__ void Linearize(float const *const *states, float time_step,
                                            float *residual, float *jacobian) const {
    float X[16], Y[16], v[3], w[3], f[4], vn[3], wn[3];
    detail::LoadRigidBodyStates(states, 4, X, Y, v, w, f, vn, wn);
    const detail::RowsToMemory sink{residual, jacobian, kColumns};
    if (jacobian != nullptr) {
      detail::QuadrotorRows<true>(prm, X, Y, v, w, f, vn, wn, time_step, sink);
    } else {
      detail::QuadrotorRows<false>(prm, X, Y, v, w, f, vn, wn, time_step, sink);
    }
  }
};

/** @brief Physical parameters of the single-rigid-body quadruped (same layout as cuNLS's). */
struct QuadrupedParameters {
  float mass;        ///< Mass m [kg] (> 0).
  float inertia[3];  ///< Diagonal body inertia (J_x, J_y, J_z) [kg m²] (> 0).
  float gravity;     ///< Gravity g [m/s²] (e.g. 9.81), along -z of the world frame.
};

namespace detail {

/** @brief The cross product product = left × right (product must not alias the inputs). */
__device__ __forceinline__ void Cross(const float *left, const float *right, float *product) {
  product[0] = left[1] * right[2] - left[2] * right[1];
  product[1] = left[2] * right[0] - left[0] * right[2];
  product[2] = left[0] * right[1] - left[1] * right[0];
}

/**
 * @brief The quadruped rows of one factor from its loaded inputs: the residual, then (with
 * kJacobian) the Jacobian one row at a time, each handed to `sink` (Residual, JacobianRow). The
 * math is in the Quadruped comment.
 *
 * @param X, Y [in] 16 floats each: T_k and T_{k+1}, row-major 4 x 4 (rows 0..2 used).
 * @param v, w [in] 3 floats each: v_k, ω_k. @param F [in] 12 floats: the foot forces F_k.
 * @param vn, wn [in] 3 floats each: v_{k+1}, ω_{k+1}.
 * @param contact [in] 4 floats: s_i. @param feet [in] 12 floats: the world foot positions p_i.
 * @param dt [in] The time step.
 */
template <bool kJacobian, class Sink>
__device__ __forceinline__ void QuadrupedRows(const QuadrupedParameters &prm, const float *X,
                                              const float *Y, const float *v, const float *w,
                                              const float *F, const float *vn, const float *wn,
                                              const float *contact, const float *feet, float dt,
                                              const Sink &sink) {
  constexpr int kRows = 12;
  constexpr int kColumns = 6 + 3 + 3 + 12 + 6 + 3 + 3;
  const float *R = X;  // rows 0..2, pitch 4
  const float p[3] = {X[3], X[7], X[11]};

  float rho[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    rho[i] = R[i] * v[0] + R[4 + i] * v[1] + R[8 + i] * v[2];
  }
  const float step[6] = {dt * w[0], dt * w[1], dt * w[2], dt * rho[0], dt * rho[1], dt * rho[2]};
  float E[16], e[6];
  lie::detail::SE3StepDefect(X, Y, step, E, e);

  // Total force and world torque about the base: Σ s_i f_i, Σ s_i (p_i - p) × f_i.
  float force[3] = {0.f, 0.f, 0.f}, torque_w[3] = {0.f, 0.f, 0.f}, arm[12];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float *f = F + 3 * k;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      arm[3 * k + i] = feet[3 * k + i] - p[i];
      force[i] += contact[k] * f[i];
    }
    float c[3];
    Cross(arm + 3 * k, f, c);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      torque_w[i] += contact[k] * c[i];
    }
  }
  float torque_b[3], force_b[3];  // Rᵀ τ_w, Rᵀ F
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    torque_b[i] = R[i] * torque_w[0] + R[4 + i] * torque_w[1] + R[8 + i] * torque_w[2];
    force_b[i] = R[i] * force[0] + R[4 + i] * force[1] + R[8 + i] * force[2];
  }
  const float inv_m = 1.f / prm.mass;
  const float J[3] = {prm.inertia[0], prm.inertia[1], prm.inertia[2]};
  const float Jw[3] = {J[0] * w[0], J[1] * w[1], J[2] * w[2]};
  float gyro[3];
  Cross(w, Jw, gyro);

  float res[kRows];
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    res[i] = e[i];
  }
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    res[6 + i] = vn[i] - v[i] - dt * (force[i] * inv_m - (i == 2 ? prm.gravity : 0.f));
    res[9 + i] = wn[i] - w[i] - dt * (torque_b[i] - gyro[i]) / J[i];
  }
  sink.Residual(res, kRows);
  if constexpr (!kJacobian) {
    return;
  }

  lie::detail::SE3StepDefectJacobian Jd;
  lie::detail::SE3StepDefectJacobianInit(e, step, E, &Jd);
  float row[kColumns];

  // Pose rows (lie::detail::RigidBodyPoseRow): ∂e/∂T_k, ∂e/∂v, ∂e/∂ω and ∂e/∂T_{k+1}; no force
  // dependence.
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    lie::detail::RigidBodyPoseRow<kColumns, 24>(Jd, i, dt, R, rho, row);
    sink.JacobianRow(i, row);
  }

  // Velocity rows: ∂/∂v = -I; ∂/∂f_k = -dt s_k / m I; ∂/∂v_{k+1} = I.
#pragma unroll
  for (int i = 0; i < 3; ++i) {
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      row[j] = 0.f;
    }
    row[6 + i] = -1.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      row[12 + 3 * k + i] = -dt * contact[k] * inv_m;
    }
    row[30 + i] = 1.f;
    sink.JacobianRow(6 + i, row);
  }

  // Rate rows (s = dt / J_i): ∂/∂δφ = -s [τ_b]x; ∂/∂δρ = -s [Rᵀ F]x (moving the base moves every
  // lever arm); ∂/∂ω = -I + s ([ω]x J - [Jω]x); ∂/∂f_k = -s s_k Rᵀ [p_k - p]x; ∂/∂ω_{k+1} = I.
  const float W[9] = {0.f, -w[2], w[1], w[2], 0.f, -w[0], -w[1], w[0], 0.f};
  const float V[9] = {0.f, -Jw[2], Jw[1], Jw[2], 0.f, -Jw[0], -Jw[1], Jw[0], 0.f};
  const float Tb[9] = {0.f,          -torque_b[2], torque_b[1], torque_b[2], 0.f,
                       -torque_b[0], -torque_b[1], torque_b[0], 0.f};
  const float Fb[9] = {0.f,         -force_b[2], force_b[1], force_b[2], 0.f,
                       -force_b[0], -force_b[1], force_b[0], 0.f};
#pragma unroll
  for (int i = 0; i < 3; ++i) {
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      row[j] = 0.f;
    }
    const float s = dt / J[i];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      row[j] = -s * Tb[i * 3 + j];
      row[3 + j] = -s * Fb[i * 3 + j];
      row[9 + j] = (i == j ? -1.f : 0.f) + s * (W[i * 3 + j] * J[j] - V[i * 3 + j]);
      row[33 + j] = i == j ? 1.f : 0.f;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float *a = arm + 3 * k;
      // Row i of Rᵀ [a]x: (Rᵀ[a]x)[i][j] = Σ_m R[m][i] [a]x[m][j].
      const float r0 = R[i], r1 = R[4 + i], r2 = R[8 + i];  // column i of R
      const float m0 = r1 * a[2] - r2 * a[1];               // [a]x columns dotted with R[:, i]
      const float m1 = r2 * a[0] - r0 * a[2];
      const float m2 = r0 * a[1] - r1 * a[0];
      const float g = -s * contact[k];
      row[12 + 3 * k + 0] = g * m0;
      row[12 + 3 * k + 1] = g * m1;
      row[12 + 3 * k + 2] = g * m2;
    }
    sink.JacobianRow(9 + i, row);
  }
}

}  // namespace detail

/**
 * @brief Single-rigid-body quadruped with foot forces as controls.
 *
 * Residual: the SE(3) step defect with ξ = [ω; Rᵀ v] (6 rows, [φ, ρ]), then the Euler rows of m v̇
 * = Σ s_i f_i - m g e₃ (3 rows) and J ω̇ = Rᵀ Σ s_i (p_i - p) × f_i - ω × J ω (3 rows), with the
 * contact flags s_i and the world foot positions p_i of the factor. States T_k (SE(3)), v_k (world
 * velocity), ω_k (body rate) (3 floats each), F_k (4 x 3 world foot forces f_i), T_{k+1}, v_{k+1},
 * ω_{k+1}; Jacobian columns in that order (6 + 3 + 3 + 12 + 6 + 3 + 3).
 */
struct Quadruped {
  static constexpr int kStates = 7;  ///< State pointers.
  static constexpr int kRows = 12;   ///< Residual rows.
  /** Jacobian columns: T_k, v_k, ω_k, F_k, T_{k+1}, v_{k+1}, ω_{k+1}. */
  static constexpr int kColumns = 6 + 3 + 3 + 12 + 6 + 3 + 3;
  QuadrupedParameters prm;  ///< The robot's physical parameters.

  /**
   * @brief The quadruped residual of one factor and, when `jacobian` is set, its Jacobian.
   *
   * One factor per call, any thread mapping; the outputs may live in any memory.
   *
   * @param states [in] kStates state pointers: T_k (SE(3), 16 floats), v_k, ω_k (3 floats each),
   *        F_k (12 floats), T_{k+1}, v_{k+1}, ω_{k+1}.
   * @param time_step [in] The factor's time step dt (> 0).
   * @param contacts [in] 4 floats: contact flags s_i (1: foot i in contact, 0: in the air).
   * @param foot_positions [in] 12 floats: the world foot positions p_i (4 x 3).
   * @param residual [out] kRows floats (must not be nullptr).
   * @param jacobian [out] kRows x kColumns floats, row-major; or nullptr to skip it.
   */
  __device__ __forceinline__ void Linearize(float const *const *states, float time_step,
                                            const float *contacts, const float *foot_positions,
                                            float *residual, float *jacobian) const {
    float X[16], Y[16], v[3], w[3], F[12], vn[3], wn[3], contact[4], feet[12];
    detail::LoadRigidBodyStates(states, 12, X, Y, v, w, F, vn, wn);
#pragma unroll
    for (int i = 0; i < 12; ++i) {
      feet[i] = LoadReadOnly(foot_positions + i);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      contact[i] = LoadReadOnly(contacts + i);
    }
    const detail::RowsToMemory sink{residual, jacobian, kColumns};
    if (jacobian != nullptr) {
      detail::QuadrupedRows<true>(prm, X, Y, v, w, F, vn, wn, contact, feet, time_step, sink);
    } else {
      detail::QuadrupedRows<false>(prm, X, Y, v, w, F, vn, wn, contact, feet, time_step, sink);
    }
  }
};

}  // namespace factor
}  // namespace cunlsdx
