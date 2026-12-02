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
 * @file imu.cuh
 * @brief The IMU factor between two keyframes, whose raw samples are integrated (and their
 * intermediate states marginalized) inside the factor at every evaluation. Device code only:
 * compiles with NVRTC.
 *
 * imu::ImuKernel is the whole evaluation and the API of this header: launch it with
 * imu::kBlockSize threads per block and imu::SharedFloats(...) floats of dynamic shared memory.
 * Its building blocks are internal: the summary of a run of Euler steps (imu::Summary), one step
 * (imu::Step), the composition of two runs (imu::Combine), the covariance propagation
 * (imu::Propagate), the output staging (imu::WriteGroupRows) and the 3 x 3 block helpers.
 *
 * **Samples.** Factor f integrates the samples [offsets[f], offsets[f + 1]) of `samples`, 7 floats
 * each (imu::kSampleSize): ω (3, gyro rate in the IMU frame [rad/s]), a (3, specific force in the
 * IMU frame [m/s²]), Δt (the step length [s]; the step integrates ω and a over Δt). `offsets`
 * has N + 1 nondecreasing entries.
 *
 * **States** (6 per item, in this order): T_a (SE(3) world_from_rig, row-major 4 x 4), v_a (3,
 * world-frame velocity of the IMU), b_a = [b_g, b_a] (6, gyro then accel bias), then T_b, v_b,
 * b_b of keyframe b. Tangent orders: SE(3) [φ, ρ] (right perturbation T Exp([φ, ρ])), vectors
 * additive. 15 rows, Jacobian 15 x 30 (columns 6 + 3 + 6 + 6 + 3 + 6).
 */

#pragma once

#include "cunlsdx/core/items.h"
#include "cunlsdx/core/memory.cuh"
#include "cunlsdx/lie/lie.cuh"

namespace cunlsdx {
namespace factor {

/**
 * @brief Noise model and mounting of an IMU (plain data, 24 floats, passed by value to the
 * kernel).
 *
 * Layout: the gravity vector, five noise densities, then the row-major 4 x 4 body_from_imu pose.
 * Continuous-time densities: the discrete variance of a step of Δt seconds is σ² Δt.
 */
struct ImuParameters {
  float gravity[3];                 ///< World-frame gravity [m/s²], e.g. (0, 0, -9.81).
  float gyro_noise_density;         ///< σ_g [rad/s/√Hz].
  float accel_noise_density;        ///< σ_a [m/s²/√Hz].
  float integration_noise_density;  ///< σ_i [m/√s]: position noise of the Euler step.
  float gyro_bias_random_walk;      ///< σ_bg [rad/s²/√Hz].
  float accel_bias_random_walk;     ///< σ_ba [m/s³/√Hz].
  float body_from_imu[16];          ///< Row-major 4 x 4 pose of the IMU in the body (rig) frame.
};

/** @brief The IMU factor kernel (ImuKernel) and its internal building blocks. */
namespace imu {

/** @brief Threads per block that ImuKernel requires (its __launch_bounds__ and work split). */
constexpr int kBlockSize = 128;
/** @brief Residual rows per item: 9 chain rows [e_R, e_v, e_p], then 6 bias random-walk rows. */
constexpr int kRows = 15;
/** @brief Jacobian columns per item: tangents of T_a, v_a, b_a, T_b, v_b, b_b (6+3+6+6+3+6). */
constexpr int kColumns = 6 + 3 + 6 + 6 + 3 + 6;
/** @brief Internal: shared-memory row stride of the output staging (31: odd, no bank conflicts). */
constexpr int kRowStride = kColumns + 1;
/** @brief Floats per IMU sample: ω (3), a (3), Δt. */
constexpr int kSampleSize = 7;
/** @brief Largest `group_size` (lanes per item) of ImuKernel: a warp. */
constexpr int kMaxGroupSize = 32;
/**
 * @brief Resident threads per SM to aim for when choosing `group_size` (2 blocks of the
 * Jacobian kernel at 255 registers; tuned on an RTX A6000 over 16..65536 factors of 20..1000
 * samples): pick the largest group with num_factors * group_size <= SMs * this.
 */
constexpr int kTargetThreadsPerSM = 256;
/**
 * @brief The fewest samples worth a lane of their own: ImuKernel splits an item's samples over
 * at most n / kMinSamplesPerLane lanes, as combining costs more than it saves below that.
 */
constexpr int kMinSamplesPerLane = 4;
/**
 * @brief Floor for variances (Σ's Cholesky pivots, the bias random walk σ_b² T) of chains with
 * a positive duration: keeps a numerically singular Σ finite instead of NaN or inf. Chains
 * without duration are skipped instead (zero rows), see ImuKernel.
 */
constexpr float kMinVariance = 1e-36f;

/**
 * @brief Internal: the effect of a run of IMU samples, in the frame of the run's first state
 * (rotation I, no gravity), with its noise and bias sensitivities.
 *
 * x_end = x_start ⊕ (ΔR, Δv, Δp) with v_end = v_start + g T + R_start Δv and
 * p_end = p_start + v_start T + ½ g T² + R_start Δp. The transition of the tangent
 * [δφ, δv, δp] over the run is Φ = [[ΔRᵀ, 0, 0], [-[Δv]x, I, 0], [-[Δp]x, T I, I]] (in this
 * frame), Q its accumulated noise covariance and G = ∂x_end/∂(b_g, b_a). Runs compose
 * associatively (Combine), which is what lets several lanes share one chain. All 3 x 3 blocks
 * are row-major; the fields before GR are what the residual needs (kResidualSummaryFloats).
 */
struct Summary {
  float R[9];    ///< ΔR: the run's rotation.
  float v[3];    ///< Δv: the run's velocity change without gravity, in the first state's frame.
  float p[3];    ///< Δp: the run's position change without gravity and initial velocity.
  float T;       ///< The run's duration [s]: the sum of its Δt.
  float QRR[9];  ///< Noise covariance block (rotation, rotation).
  float QRV[9];  ///< Noise covariance block (rotation, velocity).
  float QRP[9];  ///< Noise covariance block (rotation, position).
  float QVV[9];  ///< Noise covariance block (velocity, velocity).
  float QVP[9];  ///< Noise covariance block (velocity, position).
  float QPP[9];  ///< Noise covariance block (position, position).
  float GR[9];   ///< ∂(rotation)/∂b_g (∂(rotation)/∂b_a is zero).
  float GVg[9];  ///< ∂Δv/∂b_g.
  float GPg[9];  ///< ∂Δp/∂b_g.
  float GVa[9];  ///< ∂Δv/∂b_a.
  float GPa[9];  ///< ∂Δp/∂b_a.
};
/** @brief Internal: floats of a Summary (115). */
constexpr int kSummaryFloats = sizeof(Summary) / sizeof(float);
/**
 * @brief Internal: the floats before Summary::GR (R, v, p, T, then the six Q blocks): 70, what
 * the residual needs, so the residual-only kernel moves only these between lanes.
 */
constexpr int kResidualSummaryFloats = 9 + 3 + 3 + 1 + 6 * 9;

// --- 3x3 blocks (row-major), internal ------------------------------------------

/**
 * @brief Internal: the 3 x 3 product lhs rhs.
 * @param lhs [in] 9 floats, row-major.
 * @param rhs [in] 9 floats, row-major.
 * @param product [out] 9 floats, row-major; must not alias lhs or rhs.
 */
__device__ __forceinline__ void Mul(const float *lhs, const float *rhs, float *product) {
#pragma unroll
  for (int i = 0; i < 3; ++i)
#pragma unroll
    for (int j = 0; j < 3; ++j)
      product[i * 3 + j] =
          lhs[i * 3] * rhs[j] + lhs[i * 3 + 1] * rhs[3 + j] + lhs[i * 3 + 2] * rhs[6 + j];
}

/**
 * @brief Internal: the 3 x 3 product lhs rhsᵀ.
 * @param lhs [in] 9 floats, row-major.
 * @param rhs [in] 9 floats, row-major.
 * @param product [out] 9 floats, row-major; must not alias lhs or rhs.
 */
__device__ __forceinline__ void MulBt(const float *lhs, const float *rhs, float *product) {
#pragma unroll
  for (int i = 0; i < 3; ++i)
#pragma unroll
    for (int j = 0; j < 3; ++j)
      product[i * 3 + j] = lhs[i * 3] * rhs[j * 3] + lhs[i * 3 + 1] * rhs[j * 3 + 1] +
                           lhs[i * 3 + 2] * rhs[j * 3 + 2];
}

/**
 * @brief Internal: the 3 x 3 product lhsᵀ rhs.
 * @param lhs [in] 9 floats, row-major.
 * @param rhs [in] 9 floats, row-major.
 * @param product [out] 9 floats, row-major; must not alias lhs or rhs.
 */
__device__ __forceinline__ void MulAt(const float *lhs, const float *rhs, float *product) {
#pragma unroll
  for (int i = 0; i < 3; ++i)
#pragma unroll
    for (int j = 0; j < 3; ++j)
      product[i * 3 + j] = lhs[i] * rhs[j] + lhs[3 + i] * rhs[3 + j] + lhs[6 + i] * rhs[6 + j];
}

/**
 * @brief Internal: lhs R for a 3 x 3 lhs and the rotation R of a pose.
 * @param lhs [in] 9 floats, row-major.
 * @param pose [in] Row-major 4 x 4 pose (rows 0..2 read, pitch 4): R is its top-left block.
 * @param product [out] 9 floats, row-major; must not alias lhs.
 */
__device__ __forceinline__ void MulRotation(const float *lhs, const float *pose, float *product) {
#pragma unroll
  for (int i = 0; i < 3; ++i)
#pragma unroll
    for (int j = 0; j < 3; ++j)
      product[i * 3 + j] =
          lhs[i * 3] * pose[j] + lhs[i * 3 + 1] * pose[4 + j] + lhs[i * 3 + 2] * pose[8 + j];
}

/**
 * @brief Internal: Rᵀ rhs for the rotation R of a pose and a 3 x 3 rhs.
 * @param pose [in] Row-major 4 x 4 pose (rows 0..2 read, pitch 4): R is its top-left block.
 * @param rhs [in] 9 floats, row-major.
 * @param product [out] 9 floats, row-major; must not alias rhs.
 */
__device__ __forceinline__ void MulRotationT(const float *pose, const float *rhs, float *product) {
#pragma unroll
  for (int i = 0; i < 3; ++i)
#pragma unroll
    for (int j = 0; j < 3; ++j)
      product[i * 3 + j] = pose[i] * rhs[j] + pose[4 + i] * rhs[3 + j] + pose[8 + i] * rhs[6 + j];
}

/**
 * @brief Internal: the congruence R M Rᵀ (a covariance block moved to another frame).
 * @param rotation [in] 9 floats: R, row-major.
 * @param matrix [in] 9 floats: M, row-major.
 * @param rotated [out] 9 floats: R M Rᵀ, row-major; must not alias rotation.
 */
__device__ __forceinline__ void Rotate(const float *rotation, const float *matrix, float *rotated) {
  float X[9];
  Mul(rotation, matrix, X);
  MulBt(X, rotation, rotated);
}

/**
 * @brief Internal: a row vector times a 3 x 3 matrix, product_j = Σ_k row_k M_kj.
 * @param row [in] 3 floats.
 * @param matrix [in] 9 floats: M, row-major.
 * @param product [out] 3 floats.
 */
__device__ __forceinline__ void RowMul(const float *row, const float *matrix, float *product) {
#pragma unroll
  for (int j = 0; j < 3; ++j)
    product[j] = row[0] * matrix[j] + row[1] * matrix[3 + j] + row[2] * matrix[6 + j];
}

/**
 * @brief Internal: scale lhs [vector]x, a 3 x 3 matrix times a skew-symmetric matrix.
 * @param lhs [in] 9 floats, row-major.
 * @param vector [in] 3 floats: the vector of the skew-symmetric matrix [vector]x.
 * @param scale [in] Scalar factor.
 * @param product [out] 9 floats, row-major; must not alias lhs.
 */
__device__ __forceinline__ void MulSkew(const float *lhs, const float *vector, float scale,
                                        float *product) {
  const float K[9] = {0.f, -scale * vector[2], scale * vector[1],  scale * vector[2],
                      0.f, -scale * vector[0], -scale * vector[1], scale * vector[0],
                      0.f};
  Mul(lhs, K, product);
}

/**
 * @brief Internal: index of entry (row, column), row >= column, of a packed lower-triangular
 * matrix (rows stored one after the other).
 * @param row [in] Row index.
 * @param column [in] Column index, <= row.
 * @return row (row + 1) / 2 + column.
 */
__host__ __device__ constexpr int Tri(int row, int column) { return row * (row + 1) / 2 + column; }

/**
 * @brief Internal: resets a summary to the empty run (ΔR = I, everything else zero).
 * @param summary [out] The summary to reset.
 */
__device__ __forceinline__ void Identity(Summary &summary) {
#pragma unroll
  for (int i = 0; i < kSummaryFloats; ++i) reinterpret_cast<float *>(&summary)[i] = 0.f;
  summary.R[0] = summary.R[4] = summary.R[8] = 1.f;
}

/**
 * @brief Internal: propagates a summary's noise covariance through a transition, Q ← Φ Q Φᵀ for
 * Φ = [[F, 0, 0], [U, I, 0], [W, τ I, I]].
 *
 * Works by 3 x 3 blocks, row blocks P, V, R in that order so that each overwrites only old
 * blocks no longer needed. One thread.
 *
 * @tparam kScaledW true: W = w_scale U (one Euler step, W = ½Δt U), so W Q is formed from U Q
 *         and `transition_pr` is still used for the Q Wᵀ products.
 * @param transition_rr [in] F, 9 floats row-major: the (rotation, rotation) block of Φ.
 * @param transition_vr [in] U, 9 floats row-major: the (velocity, rotation) block of Φ.
 * @param transition_pr [in] W, 9 floats row-major: the (position, rotation) block of Φ.
 * @param tau [in] τ: the duration of the appended run [s] (the (position, velocity) block τ I).
 * @param summary [in,out] The summary whose Q blocks are propagated (other fields untouched).
 * @param w_scale [in] With kScaledW, the scale with W = w_scale U; unused otherwise.
 */
template <bool kScaledW = false>
__device__ __forceinline__ void Propagate(const float *transition_rr, const float *transition_vr,
                                          const float *transition_pr, float tau, Summary &summary,
                                          float w_scale = 0.f) {
  float UR[9], UV[9], UP[9], X[9];
  Mul(transition_vr, summary.QRR, UR);
  Mul(transition_vr, summary.QRV, UV);
  Mul(transition_vr, summary.QRP, UP);
  {
    // Row block P: T_P* = transition_pr Q_R* + τ Q_V* + Q_P*; Q'_PP = T_PR Wᵀ + τ T_PV + T_PP.
    // One Euler step has transition_pr = ½Δt transition_vr: transition_pr Q_R* = ½Δt transition_vr
    // Q_R*, already computed.
    float WR[9], WV[9], WP[9], TPR[9], TPV[9];
    if constexpr (kScaledW) {
#pragma unroll
      for (int i = 0; i < 9; ++i) {
        WR[i] = w_scale * UR[i];
        WV[i] = w_scale * UV[i];
        WP[i] = w_scale * UP[i];
      }
    } else {
      Mul(transition_pr, summary.QRR, WR);
      Mul(transition_pr, summary.QRV, WV);
      Mul(transition_pr, summary.QRP, WP);
    }
#pragma unroll
    for (int i = 0; i < 3; ++i)
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const int ij = i * 3 + j, ji = j * 3 + i;
        TPR[ij] = WR[ij] + tau * summary.QRV[ji] + summary.QRP[ji];
        TPV[ij] = WV[ij] + tau * summary.QVV[ij] + summary.QVP[ji];
        summary.QPP[ij] += WP[ij] + tau * summary.QVP[ij];  // T_PP
      }
    MulBt(TPR, transition_pr, X);
#pragma unroll
    for (int i = 0; i < 9; ++i) summary.QPP[i] += X[i] + tau * TPV[i];
  }
  {
    // Row block V: T_V* = transition_vr Q_R* + Q_V*; Q'_VV = T_VR Uᵀ + T_VV, Q'_VP = T_VR Wᵀ + τ
    // T_VV + T_VP.
    float TVR[9];
#pragma unroll
    for (int i = 0; i < 3; ++i)
#pragma unroll
      for (int j = 0; j < 3; ++j) TVR[i * 3 + j] = UR[i * 3 + j] + summary.QRV[j * 3 + i];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      summary.QVV[i] += UV[i];                         // T_VV
      summary.QVP[i] += UP[i] + tau * summary.QVV[i];  // T_VP + τ T_VV
    }
    MulBt(TVR, transition_pr, X);
#pragma unroll
    for (int i = 0; i < 9; ++i) summary.QVP[i] += X[i];
    MulBt(TVR, transition_vr, X);
#pragma unroll
    for (int i = 0; i < 9; ++i) summary.QVV[i] += X[i];
  }
  {
    // Row block R: T_R* = transition_rr Q_R*; Q'_RR = T_RR Fᵀ, Q'_RV = T_RR Uᵀ + T_RV, Q'_RP = T_RR
    // Wᵀ + τ T_RV
    // + T_RP.
    float TRR[9], TRV[9], TRP[9];
    Mul(transition_rr, summary.QRR, TRR);
    Mul(transition_rr, summary.QRV, TRV);
    Mul(transition_rr, summary.QRP, TRP);
    MulBt(TRR, transition_rr, summary.QRR);
    MulBt(TRR, transition_vr, summary.QRV);
    MulBt(TRR, transition_pr, summary.QRP);
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      summary.QRV[i] += TRV[i];
      summary.QRP[i] += tau * TRV[i] + TRP[i];
    }
  }
}

/**
 * @brief Internal: appends one Euler step of an IMU sample to a summary: rotation, velocity and
 * position, the noise covariance and (with kJacobian) the bias sensitivities.
 *
 * The step integrates the bias-corrected rate ω - b_g and specific force a - b_a over Δt
 * (rotation Exp((ω - b_g) Δt), velocity and position by the Euler rule) and adds the step's
 * noise: rotation σ_g² Δt J_r J_rᵀ, velocity / position σ_a² Δt, and σ_i² Δt on the position.
 * One thread.
 *
 * @tparam kJacobian Whether to update the bias sensitivities G (the Jacobian needs them).
 * @param sample [in] kSampleSize floats: ω (3, [rad/s]), a (3, [m/s²]), Δt [s].
 * @param gyro_bias [in] 3 floats: b_g [rad/s].
 * @param accel_bias [in] 3 floats: b_a [m/s²].
 * @param parameters [in] The IMU's noise densities (gravity and mounting are not used here).
 * @param summary [in,out] The run the step is appended to.
 */
template <bool kJacobian>
__device__ __forceinline__ void Step(const float *sample, const float *gyro_bias,
                                     const float *accel_bias, const ImuParameters &parameters,
                                     Summary &summary) {
  const float h = sample[6];
  const float th[3] = {(sample[0] - gyro_bias[0]) * h, (sample[1] - gyro_bias[1]) * h,
                       (sample[2] - gyro_bias[2]) * h};
  const float a[3] = {sample[3] - accel_bias[0], sample[4] - accel_bias[1],
                      sample[5] - accel_bias[2]};
  // E = Exp(θ), J_r(θ) = J_l(-θ), sharing the trigonometric coefficients.
  float E[9], Jr[9];
  {
    const float n = norm3df(th[0], th[1], th[2]);
    float c1, c2, c3;
    lie::SO3Coefficients(n, &c1, &c2, &c3);
    lie::RodriguesMatrix(th, 1.f - c2 * n * n, c1, c2, 1.f, E, 3);
    const float mth[3] = {-th[0], -th[1], -th[2]};
    lie::RodriguesMatrix(mth, c1, c2, c3, 0.5f, Jr, 3);
  }
  const float half_h = 0.5f * h;
  // u = ΔR a; one step has Φ = [[Eᵀ, 0, 0], [U, I, 0], [½Δt U, Δt I, I]], U = -ΔR [a]x Δt.
  float u[3], U[9], W[9], F[9];
#pragma unroll
  for (int i = 0; i < 3; ++i)
    u[i] = summary.R[i * 3] * a[0] + summary.R[i * 3 + 1] * a[1] + summary.R[i * 3 + 2] * a[2];
  MulSkew(summary.R, a, -h, U);
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    W[i] = half_h * U[i];
    F[i] = E[(i % 3) * 3 + i / 3];
  }
  if constexpr (kJacobian) {
    // G ← Φ G + ∂(step)/∂b: gyro [-J_r Δt; 0; 0], accel [0; -ΔR Δt; -½ ΔR Δt²].
    float X[9];
    Mul(U, summary.GR, X);  // W G_R = ½Δt U G_R
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      summary.GPg[i] += h * summary.GVg[i] + half_h * X[i];
      summary.GVg[i] += X[i];
    }
    Mul(F, summary.GR, X);
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      summary.GR[i] = X[i] - h * Jr[i];
      summary.GPa[i] += h * summary.GVa[i] - half_h * h * summary.R[i];
      summary.GVa[i] -= h * summary.R[i];
    }
  }
  Propagate<true>(F, U, W, h, summary, half_h);
  // Step noise: rotation σ_g² Δt J_r J_rᵀ; velocity / position σ_a² Δt [[1, ½Δt], [½Δt, ¼Δt²]] ⊗ I
  // plus σ_i² Δt on the position (isotropic: the same in every frame).
  {
    float X[9];
    MulBt(Jr, Jr, X);
    const float qr = parameters.gyro_noise_density * parameters.gyro_noise_density * h;
    const float qv = parameters.accel_noise_density * parameters.accel_noise_density * h;
    const float qi =
        parameters.integration_noise_density * parameters.integration_noise_density * h;
#pragma unroll
    for (int i = 0; i < 9; ++i) summary.QRR[i] += qr * X[i];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      summary.QVV[i * 4] += qv;
      summary.QVP[i * 4] += qv * half_h;
      summary.QPP[i * 4] += qv * half_h * half_h + qi;
    }
  }
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    summary.p[i] += h * summary.v[i] + half_h * h * u[i];
    summary.v[i] += h * u[i];
  }
  float Rn[9];
  Mul(summary.R, E, Rn);
#pragma unroll
  for (int i = 0; i < 9; ++i) summary.R[i] = Rn[i];
  summary.T += h;
}

/**
 * @brief Internal: appends a run to a summary: summary ← summary then appended, in the frame of
 * the summary's first state (D = diag(I, ΔR, ΔR) moves the appended run's blocks there).
 *
 * The binary tree of ImuKernel combines the lanes' runs with it. One thread.
 *
 * @tparam kJacobian Whether to combine the bias sensitivities G too (false: only the floats
 *         before Summary::GR of `appended` are read).
 * @param summary [in,out] The earlier run; becomes the combined run.
 * @param appended [in] The later run (in shared memory in ImuKernel); must not alias summary.
 */
template <bool kJacobian>
__device__ __forceinline__ void Combine(Summary &summary, const Summary *appended) {
  float RA[9], U[9], W[9], F[9], X[9], Y[9];
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    RA[i] = summary.R[i];
    F[i] = appended->R[(i % 3) * 3 + i / 3];
  }
  const float tau = appended->T;
  const float bv[3] = {appended->v[0], appended->v[1], appended->v[2]},
              bp[3] = {appended->p[0], appended->p[1], appended->p[2]};
  MulSkew(RA, bv, -1.f, U);  // RA Φ_b,VR = -RA [Δv_b]x
  MulSkew(RA, bp, -1.f, W);
  if constexpr (kJacobian) {
    // G_ab = D Φ_b Dᵀ G_a + D G_b, D = diag(I, RA, RA).
    Mul(W, summary.GR, X);
    Mul(RA, appended->GPg, Y);
#pragma unroll
    for (int i = 0; i < 9; ++i) summary.GPg[i] += X[i] + tau * summary.GVg[i] + Y[i];
    Mul(U, summary.GR, X);
    Mul(RA, appended->GVg, Y);
#pragma unroll
    for (int i = 0; i < 9; ++i) summary.GVg[i] += X[i] + Y[i];
    Mul(F, summary.GR, X);
#pragma unroll
    for (int i = 0; i < 9; ++i) summary.GR[i] = X[i] + appended->GR[i];
    Mul(RA, appended->GPa, Y);
#pragma unroll
    for (int i = 0; i < 9; ++i) summary.GPa[i] += tau * summary.GVa[i] + Y[i];
    Mul(RA, appended->GVa, Y);
#pragma unroll
    for (int i = 0; i < 9; ++i) summary.GVa[i] += Y[i];
  }
  Propagate(F, U, W, tau, summary);
  // + D Q_b Dᵀ.
  MulBt(appended->QRV, RA, X);
  MulBt(appended->QRP, RA, Y);
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    summary.QRR[i] += appended->QRR[i];
    summary.QRV[i] += X[i];
    summary.QRP[i] += Y[i];
  }
  Rotate(RA, appended->QVV, X);
  Rotate(RA, appended->QVP, Y);
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    summary.QVV[i] += X[i];
    summary.QVP[i] += Y[i];
  }
  Rotate(RA, appended->QPP, X);
#pragma unroll
  for (int i = 0; i < 9; ++i) summary.QPP[i] += X[i];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    summary.p[i] +=
        tau * summary.v[i] + (RA[i * 3] * bp[0] + RA[i * 3 + 1] * bp[1] + RA[i * 3 + 2] * bp[2]);
    summary.v[i] += RA[i * 3] * bv[0] + RA[i * 3 + 1] * bv[1] + RA[i * 3 + 2] * bv[2];
  }
  float Rb[9];
#pragma unroll
  for (int i = 0; i < 9; ++i) Rb[i] = appended->R[i];
  Mul(RA, Rb, summary.R);
  summary.T += tau;
}

/**
 * @brief Internal: shared floats per warp of ImuKernel: the output staging (32 rows of
 * kRowStride), or the tree's summaries (16 slots) when larger; the two are never live together.
 *
 * @param jacobian [in] Whether the kernel writes the Jacobian (kJacobian): full summaries.
 * @param group_size [in] Lanes per item; 1 needs no tree.
 * @return Floats per warp.
 */
__host__ __device__ constexpr int WarpRegionFloats(bool jacobian, int group_size) {
  const int stage = 32 * kRowStride;
  const int tree = group_size > 1 ? 16 * (jacobian ? kSummaryFloats : kResidualSummaryFloats) : 0;
  return stage > tree ? stage : tree;
}

/**
 * @brief Internal: stores one output row of every item of a warp with coalesced writes, through
 * a shared-memory stage.
 *
 * Each group leader stages its item's row, then the warp's 32 lanes copy the staged rows out:
 * row `row` of item t goes to destination[t * item_stride + row * num_values, + num_values).
 * Called by all 32 lanes of the warp (it synchronizes with __syncwarp).
 *
 * @param stage [in,out] The warp's staging region: 32 rows of kRowStride floats (shared).
 * @param group_items [in] The item of each group of the warp, -1 for none (shared, one int
 *        per group).
 * @param lane [in] This thread's lane in the warp, 0..31.
 * @param num_groups [in] Groups (items) per warp: 32 / group_size.
 * @param leader [in] Whether this lane is its group's leader (the lane that holds the row).
 * @param group_in_warp [in] This lane's group within the warp.
 * @param values [in] num_values floats: the leader's row (read only on leaders).
 * @param num_values [in] Floats per row, <= kColumns.
 * @param row [in] Row index within the item's block.
 * @param destination [out] The output array (residuals or Jacobians, global memory).
 * @param item_stride [in] Floats per item in `destination` (kRows, or kRows * kColumns).
 */
__device__ __forceinline__ void WriteGroupRows(float *stage, const int *group_items, int lane,
                                               int num_groups, bool leader, int group_in_warp,
                                               const float *values, int num_values, int row,
                                               float *destination, size_t item_stride) {
  if (leader) {
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
      if (c < num_values) stage[group_in_warp * kRowStride + c] = values[c];
    }
  }
  __syncwarp();
  for (int k = lane; k < num_groups * num_values; k += 32) {
    const int g = k / num_values, c = k % num_values;
    if (group_items[g] >= 0)
      destination[group_items[g] * item_stride + row * num_values + c] = stage[g * kRowStride + c];
  }
  __syncwarp();
}

/**
 * @brief Dynamic shared memory of ImuKernel, in floats: launch with SharedFloats(kJacobian,
 * group_size) * sizeof(float) bytes.
 *
 * Per warp the larger of the output staging and the tree's summaries (WarpRegionFloats), plus
 * kBlockSize ints of item indices: 29952 bytes at most (Jacobian, group_size > 1).
 *
 * @param jacobian [in] The kernel's kJacobian.
 * @param group_size [in] The kernel's `group_size` (lanes per item).
 * @return Floats of dynamic shared memory per block.
 */
__host__ __device__ constexpr int SharedFloats(bool jacobian, int group_size) {
  return (kBlockSize / 32) * WarpRegionFloats(jacobian, group_size) + kBlockSize;
}

/**
 * @brief The IMU factor between keyframes a and b: integrates each item's raw samples and writes
 * its 15 whitened residuals and (with kJacobian) its 15 x 30 Jacobian.
 *
 * Rows 0-8: L⁻¹ e, e = [e_R, e_v, e_p] the defect of keyframe b against the prediction from
 * keyframe a (world frame, the IMU mounted at body_from_imu; e_R = Log(R̂ᵀ R_b,imu)), Σ = L Lᵀ
 * the propagated covariance. Rows 9-14: (b_b - b_a) / (σ_b √T), gyro then accel bias random
 * walk, T the chain's duration. Jacobian rows are L⁻¹ D⁻¹ ∂e/∂x (D = diag(J_l⁻¹(e_R), I, I))
 * and the bias rows, columns in the state order of the file comment. A chain without duration
 * (no samples, or only Δt <= 0) gives all-zero rows: it carries no information.
 *
 * Thread mapping: one group of `group_size` consecutive lanes per item; block b evaluates items
 * b * (kBlockSize / group_size) + [0, kBlockSize / group_size), groups past num_items compute on
 * item 0's states and write nothing. Lane l integrates its share of the item's samples (at least
 * kMinSamplesPerLane each) into a Summary, the group combines the summaries in a binary tree
 * through shared memory, and the leader (lane 0) turns the total into the outputs, written row
 * by row through a per-warp stage (coalesced stores). With group_size 1 this is one sequential
 * sweep per thread; larger groups cut the sequential depth from n steps to n / group_size steps
 * plus log2(group_size) combines, for batches too small to fill the GPU (kTargetThreadsPerSM).
 *
 * Launch: kBlockSize threads per block (required), ceil(num_items / (kBlockSize / group_size))
 * blocks, SharedFloats(kJacobian, group_size) * sizeof(float) bytes of dynamic shared memory.
 * A kernel rather than a device function: inlined into a wrapper kernel, the body compiles to
 * differently scheduled code.
 *
 * @tparam kJacobian Whether to write the Jacobian (false: residuals only, `jacobians` unused).
 * @param samples [in] 7 floats per sample (kSampleSize): ω (3), a (3), Δt; see the file comment.
 * @param offsets [in] N + 1 ints: factor f integrates samples [offsets[f], offsets[f + 1]).
 * @param parameters [in] The IMU's gravity, noise densities and mounting (by value).
 * @param state_pointers [in] 6 pointers per item: T_a (16 floats), v_a (3), b_a (6), T_b, v_b,
 *        b_b.
 * @param residuals [out] num_items * 15 floats.
 * @param jacobians [out] num_items * 15 * 30 floats, a row-major 15 x 30 block per item; unused
 *        when kJacobian is false.
 * @param num_items [in] n: items to evaluate.
 * @param factor_ids [in] num_items factor indices, or nullptr for f(t) = t % num_factors.
 * @param num_factors [in] N: factors in the batch.
 * @param group_size [in] Lanes per item: a power of 2 in [1, kMaxGroupSize]. Any other value
 *        writes NaN to every residual (and Jacobian entry), so the solve fails visibly.
 */
template <bool kJacobian>
__global__ void __launch_bounds__(kBlockSize, kJacobian ? 2 : 3)
    ImuKernel(const float *__restrict__ samples, const int *__restrict__ offsets,
              ImuParameters parameters, float const *const *__restrict__ state_pointers,
              float *__restrict__ residuals, float *__restrict__ jacobians, int num_items,
              const int *__restrict__ factor_ids, int num_factors, int group_size) {
  // Per warp: the tree's summaries (16 slots) and, once the tree is done,
  // the output staging (32 rows) in the same region; then 32 item indices.
  extern __shared__ float smem[];
  if (group_size < 1 || group_size > kMaxGroupSize || (group_size & (group_size - 1)) != 0) {
    // No consistent thread mapping exists: mark every output NaN (grid-stride, whatever grid the
    // caller launched), so the solve stops on a non-finite cost instead of using wrong rows.
    const float nan = __int_as_float(0x7fc00000);
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t num_rows = static_cast<size_t>(num_items) * kRows;
    if (residuals != nullptr) {
      for (size_t k = first; k < num_rows; k += stride) residuals[k] = nan;
    }
    if (kJacobian && jacobians != nullptr) {
      for (size_t k = first; k < num_rows * kColumns; k += stride) jacobians[k] = nan;
    }
    return;
  }
  const FactorItems factor_items{num_items,      num_factors, factor_ids,
                                 state_pointers, residuals,   jacobians};
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int region = WarpRegionFloats(kJacobian, group_size);
  float *stage = smem + warp * region;
  float *tree = stage;
  int *items = reinterpret_cast<int *>(smem + (kBlockSize / 32) * region) + warp * 32;
  const int groups_per_block = kBlockSize / group_size;
  const int group_lane = threadIdx.x & (group_size - 1);
  const int group = threadIdx.x / group_size;  // in the block
  const int t = blockIdx.x * groups_per_block + group;
  const bool valid = t < factor_items.num_items;
  const bool leader = group_lane == 0;
  const int warp_groups = 32 / group_size;
  const int group_in_warp = (threadIdx.x & 31) / group_size;
  if (leader) items[group_in_warp] = valid ? t : -1;
  // Lanes of items past the end read item 0's states and no samples (outputs not written).
  float const *const *s = factor_items.state_pointers + 6 * static_cast<size_t>(valid ? t : 0);

  // The item's samples are split over its first `active` lanes, each taking
  // at least kMinSamplesPerLane: below that, combining costs more than it saves.
  int first_sample = 0, end_sample = 0, active = 1;
  if (valid) {
    const int f = factor_items.Factor(t);
    const int begin = LoadReadOnly(offsets + f), n = LoadReadOnly(offsets + f + 1) - begin;
    active = group_size;
    while (active > 1 && active * kMinSamplesPerLane > n) active >>= 1;
    if (group_lane < active) {
      first_sample = begin + (group_lane * n) / active;
      end_sample = begin + ((group_lane + 1) * n) / active;
    }
  }
  const float bg[3] = {LoadReadOnly(s[2] + 0), LoadReadOnly(s[2] + 1), LoadReadOnly(s[2] + 2)};
  const float ba[3] = {LoadReadOnly(s[2] + 3), LoadReadOnly(s[2] + 4), LoadReadOnly(s[2] + 5)};

  Summary sum;
  Identity(sum);
  // The next sample is loaded while the current one is integrated: the load
  // latency is otherwise on the critical path of the (sequential) chain.
  float next[kSampleSize];
  if (first_sample < end_sample) {
#pragma unroll
    for (int i = 0; i < kSampleSize; ++i)
      next[i] = LoadReadOnly(samples + static_cast<size_t>(kSampleSize) * first_sample + i);
  }
  for (int k = first_sample; k < end_sample; ++k) {
    float cur[kSampleSize];
#pragma unroll
    for (int i = 0; i < kSampleSize; ++i) cur[i] = next[i];
    if (k + 1 < end_sample) {
#pragma unroll
      for (int i = 0; i < kSampleSize; ++i)
        next[i] = LoadReadOnly(samples + static_cast<size_t>(kSampleSize) * (k + 1) + i);
    }
    Step<kJacobian>(cur, bg, ba, parameters, sum);
  }

  // Binary tree over the group: at level `half`, lane l + half hands its summary to lane l.
  constexpr int kCopied = kJacobian ? kSummaryFloats : kResidualSummaryFloats;
  for (int half = 1; half < group_size; half <<= 1) {
    const int rel = group_lane & (2 * half - 1);
    // Slot of the receiver group_lane - rel: (receiver / 2) is unique per level.
    float *slot = tree + (group_in_warp * (group_size / 2) + (group_lane - rel) / 2) * kCopied;
    const bool pair = group_lane - rel + half < active;  // receiver and sender both active
    if (rel == half && pair) {
#pragma unroll
      for (int i = 0; i < kCopied; ++i) slot[i] = reinterpret_cast<const float *>(&sum)[i];
    }
    __syncwarp();
    if (rel == 0 && pair) Combine<kJacobian>(sum, reinterpret_cast<const Summary *>(slot));
    __syncwarp();
  }

  // --- Leader: world frame, defect, Σ = L Lᵀ, residual ---
  float res[kRows] = {}, Li[45] = {};
  // States are world_from_rig T = (R, t), the pose convention of cuNLS (as the
  // reprojection and PnP factors). The IMU in the world: R_imu = R R_bi, p_imu = R t_bi + t.
  const float tbi[3] = {parameters.body_from_imu[3], parameters.body_from_imu[7],
                        parameters.body_from_imu[11]};
  float Ra[9] = {}, Rb[9] = {}, R0[9] = {}, Rh[9] = {}, pa[3] = {}, pb[3] = {}, Tsum = 0.f,
        sigma_inv[6] = {};
  if (leader) {
    const float *Ta = s[0], *Tb = s[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        Ra[i * 3 + j] = LoadReadOnly(Ta + i * 4 + j);
        Rb[i * 3 + j] = LoadReadOnly(Tb + i * 4 + j);
      }
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      pa[i] = LoadReadOnly(Ta + i * 4 + 3) + Ra[i * 3] * tbi[0] + Ra[i * 3 + 1] * tbi[1] +
              Ra[i * 3 + 2] * tbi[2];
      pb[i] = LoadReadOnly(Tb + i * 4 + 3) + Rb[i * 3] * tbi[0] + Rb[i * 3 + 1] * tbi[1] +
              Rb[i * 3 + 2] * tbi[2];
    }
    MulRotation(Ra, parameters.body_from_imu, R0);  // IMU rotation at keyframe a
    Mul(R0, sum.R, Rh);                             // R̂
    Tsum = sum.T;
    float e[9];
    {
      float RbI[9], Rt[9];
      MulRotation(Rb, parameters.body_from_imu, RbI);
      MulAt(Rh, RbI, Rt);  // R̂ᵀ R_b,imu
      lie::SO3Log(Rt, 3, e);
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      // v̂ - v_a = g T + R0 Δv; p̂ - p_a - v_a T = ½ g T² + R0 Δp.
      const float va = LoadReadOnly(s[1] + i), vb = LoadReadOnly(s[4] + i);
      const float dv = parameters.gravity[i] * Tsum +
                       (R0[i * 3] * sum.v[0] + R0[i * 3 + 1] * sum.v[1] + R0[i * 3 + 2] * sum.v[2]);
      const float dp = 0.5f * parameters.gravity[i] * Tsum * Tsum +
                       (R0[i * 3] * sum.p[0] + R0[i * 3 + 1] * sum.p[1] + R0[i * 3 + 2] * sum.p[2]);
      e[3 + i] = (vb - va) - dv;
      e[6 + i] = (pb[i] - pa[i]) - va * Tsum - dp;
    }

    // Σ in the world frame: C Q Cᵀ, C = diag(I, R0, R0); packed lower, then L and L⁻¹.
    float L[45];
    {
      float SRV[9], SRP[9], SVV[9], SVP[9], SPP[9];
      MulBt(sum.QRV, R0, SRV);
      MulBt(sum.QRP, R0, SRP);
      Rotate(R0, sum.QVV, SVV);
      Rotate(R0, sum.QVP, SVP);
      Rotate(R0, sum.QPP, SPP);
#pragma unroll
      for (int i = 0; i < 9; ++i)
#pragma unroll
        for (int j = 0; j <= i; ++j) {
          const int bi = i / 3, bj = j / 3, ii = i % 3, jj = j % 3;
          float v;
          if (bi == bj) {
            v = bi == 0 ? sum.QRR[ii * 3 + jj] : (bi == 1 ? SVV[ii * 3 + jj] : SPP[ii * 3 + jj]);
          } else if (bj == 0) {  // (V, R) or (P, R): Σ_RXᵀ
            v = bi == 1 ? SRV[jj * 3 + ii] : SRP[jj * 3 + ii];
          } else {  // (P, V)
            v = SVP[jj * 3 + ii];
          }
          L[Tri(i, j)] = v;
        }
    }
#pragma unroll
    for (int j = 0; j < 9; ++j) {
      float d = L[Tri(j, j)];
#pragma unroll
      for (int k = 0; k < j; ++k) d -= L[Tri(j, k)] * L[Tri(j, k)];
      d = sqrtf(fmaxf(d, kMinVariance));
      L[Tri(j, j)] = d;
      const float inv = 1.f / d;
#pragma unroll
      for (int i = j + 1; i < 9; ++i) {
        float v = L[Tri(i, j)];
#pragma unroll
        for (int k = 0; k < j; ++k) v -= L[Tri(i, k)] * L[Tri(j, k)];
        L[Tri(i, j)] = v * inv;
      }
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const float inv = 1.f / L[Tri(i, i)];
      Li[Tri(i, i)] = inv;
#pragma unroll
      for (int j = 0; j < i; ++j) {
        float v = 0.f;
#pragma unroll
        for (int k = j; k < i; ++k) v += L[Tri(i, k)] * Li[Tri(k, j)];
        Li[Tri(i, j)] = -v * inv;
      }
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      // The floor applies to the variance, not to T: σ_b² times a tiny T underflows to 0.
      const float wg = parameters.gyro_bias_random_walk, wa = parameters.accel_bias_random_walk;
      sigma_inv[i] = rsqrtf(fmaxf(wg * wg * Tsum, kMinVariance));
      sigma_inv[3 + i] = rsqrtf(fmaxf(wa * wa * Tsum, kMinVariance));
    }
    // A chain without duration (no samples: offsets[f] == offsets[f + 1], or
    // only Δt <= 0) has zero covariance and carries no information: skip it
    // with all-zero rows (a zero whitening) rather than whitening by the floor,
    // which would give it weights near 1e18 and let it dominate the solve.
    if (!(Tsum > 0.f)) {
#pragma unroll
      for (int i = 0; i < 45; ++i) Li[i] = 0.f;
#pragma unroll
      for (int i = 0; i < 6; ++i) sigma_inv[i] = 0.f;
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      float v = 0.f;
#pragma unroll
      for (int j = 0; j <= i; ++j) v += Li[Tri(i, j)] * e[j];
      res[i] = v;
    }
#pragma unroll
    for (int i = 0; i < 6; ++i)
      res[9 + i] = sigma_inv[i] * (LoadReadOnly(s[5] + i) - LoadReadOnly(s[2] + i));
  }
  WriteGroupRows(stage, items, lane, warp_groups, leader, group_in_warp, res, kRows, 0,
                 factor_items.residuals, kRows);
  if constexpr (!kJacobian) return;

  // --- Jacobian rows L⁻¹ D⁻¹ ∂e/∂x (D = diag(J_l⁻¹(e_R), I, I)), one row at a time ---
  // Sensitivities of the prediction in the world frame: the IMU rotation at a, perturbed
  // R_imu Exp(φ_imu), changes e by -Ψ_φ φ_imu with Ψ_φ = [ΔRᵀ; -R0 [Δv]x; -R0 [Δp]x]; gyro
  // bias [G_R; R0 G_Vg; R0 G_Pg], accel [0; R0 G_Va; R0 G_Pa]. A state perturbation
  // T Exp([φ; ρ]) (rig frame) moves the IMU by φ_imu = R_biᵀ φ and
  // δp_imu = -R [t_bi]x φ + R ρ. Unwhitened rows by block:
  //   T_a: [-Ψ_φ R_biᵀ + [0; 0; R_a [t_bi]x] | [0; 0; -R_a]]   v_a: -[0; I; T I]
  //   b_a: -[G_g | G_a]   T_b: [[R̂ᵀ R_b; 0; -R_b [t_bi]x] | [0; 0; R_b]]   v_b: [0; I; 0]
  float PR[9] = {}, PV[9] = {}, PP[9] = {}, GVg[9] = {}, GPg[9] = {}, GVa[9] = {}, GPa[9] = {};
  float Sa[9] = {}, Sb[9] = {}, RhTRb[9] = {};
  if (leader) {
    float X[9], Y[9], BX[9];
    const float I[9] = {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
    MulRotationT(parameters.body_from_imu, I, BX);  // R_biᵀ
    MulAt(sum.R, BX, PR);                           // ΔRᵀ R_biᵀ
    MulSkew(R0, sum.v, -1.f, X);
    Mul(X, BX, PV);
    MulSkew(R0, sum.p, -1.f, Y);
    Mul(Y, BX, PP);
    Mul(R0, sum.GVg, GVg);
    Mul(R0, sum.GPg, GPg);
    Mul(R0, sum.GVa, GVa);
    Mul(R0, sum.GPa, GPa);
    MulSkew(Ra, tbi, 1.f, Sa);  // R_a [t_bi]x
    MulSkew(Rb, tbi, 1.f, Sb);
    MulAt(Rh, Rb, RhTRb);  // R̂ᵀ R_b
  }
  float row[kColumns];
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    if (leader) {
      float l[9];
#pragma unroll
      for (int j = 0; j < 9; ++j) l[j] = j <= i ? Li[Tri(i, j)] : 0.f;
      const float *lR = l, *lV = l + 3, *lP = l + 6;
      float x[3], y[3], z[3], w[3], u[3];
      // T_a
      RowMul(lR, PR, x);
      RowMul(lV, PV, y);
      RowMul(lP, PP, z);
      RowMul(lP, Sa, w);
      RowMul(lP, Ra, u);
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        row[j] = w[j] - (x[j] + y[j] + z[j]);
        row[3 + j] = -u[j];
        row[6 + j] = -(lV[j] + Tsum * lP[j]);  // v_a
      }
      // b_a: gyro, accel
      RowMul(lR, sum.GR, x);
      RowMul(lV, GVg, y);
      RowMul(lP, GPg, z);
#pragma unroll
      for (int j = 0; j < 3; ++j) row[9 + j] = -(x[j] + y[j] + z[j]);
      RowMul(lV, GVa, x);
      RowMul(lP, GPa, y);
#pragma unroll
      for (int j = 0; j < 3; ++j) row[12 + j] = -(x[j] + y[j]);
      // T_b, v_b, b_b
      RowMul(lR, RhTRb, x);
      RowMul(lP, Sb, y);
      RowMul(lP, Rb, u);
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        row[15 + j] = x[j] - y[j];
        row[18 + j] = u[j];
        row[21 + j] = lV[j];
        row[24 + j] = 0.f;
        row[27 + j] = 0.f;
      }
    }
    WriteGroupRows(stage, items, lane, warp_groups, leader, group_in_warp, row, kColumns, i,
                   factor_items.jacobians, kRows * kColumns);
  }
  // Bias random walk rows.
#pragma unroll
  for (int i = 0; i < 6; ++i) {
#pragma unroll
    for (int j = 0; j < kColumns; ++j) row[j] = 0.f;
    row[9 + i] = -sigma_inv[i];
    row[24 + i] = sigma_inv[i];
    WriteGroupRows(stage, items, lane, warp_groups, leader, group_in_warp, row, kColumns, 9 + i,
                   factor_items.jacobians, kRows * kColumns);
  }
}

}  // namespace imu
}  // namespace factor
}  // namespace cunlsdx
