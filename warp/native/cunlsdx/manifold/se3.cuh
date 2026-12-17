/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file se3.cuh
 * @brief SE(3) helpers for evaluators.
 *
 * Storage: 7 floats [px, py, pz, qx, qy, qz, qw] (the layout of Warp's wp.transform).
 * Tangent: 6 floats δ = [φ, ρ] (rotation, then translation), applied on the right:
 *   R' = R · Exp(φ),  p' = p + R ρ.
 */

#pragma once

namespace cunlsdx {
namespace se3 {

constexpr int kAmbient = 7;
constexpr int kTangent = 6;

/** @brief Hamilton product a ⊗ b of quaternions (x, y, z, w). */
__device__ inline void QuaternionMultiply(const float* a, const float* b, float* out) {
  const float x = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
  const float y = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0];
  const float z = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3];
  const float w = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
  out[0] = x;
  out[1] = y;
  out[2] = z;
  out[3] = w;
}

/** @brief The unit quaternion Exp(φ) of a rotation vector φ. */
__device__ inline void QuaternionExp(const float* phi, float* q) {
  const float theta = sqrtf(phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2]);
  // sin(θ/2)/θ → 1/2 as θ → 0
  const float k = theta < 1e-6f ? 0.5f : sinf(0.5f * theta) / theta;
  q[0] = k * phi[0];
  q[1] = k * phi[1];
  q[2] = k * phi[2];
  q[3] = cosf(0.5f * theta);
}

/** @brief out = R(q) v for a unit quaternion q (x, y, z, w). */
__device__ inline void Rotate(const float* q, const float* v, float* out) {
  // v + 2w (u × v) + 2 u × (u × v), u = (x, y, z)
  const float tx = 2.f * (q[1] * v[2] - q[2] * v[1]);
  const float ty = 2.f * (q[2] * v[0] - q[0] * v[2]);
  const float tz = 2.f * (q[0] * v[1] - q[1] * v[0]);
  out[0] = v[0] + q[3] * tx + (q[1] * tz - q[2] * ty);
  out[1] = v[1] + q[3] * ty + (q[2] * tx - q[0] * tz);
  out[2] = v[2] + q[3] * tz + (q[0] * ty - q[1] * tx);
}

/** @brief y = x ⊞ δ (storage x, y; tangent δ = [φ, ρ]). y may not alias x. */
__device__ inline void Plus(const float* x, const float* delta, float* y) {
  float rotated[3];
  Rotate(x + 3, delta + 3, rotated);
  y[0] = x[0] + rotated[0];
  y[1] = x[1] + rotated[1];
  y[2] = x[2] + rotated[2];
  float increment[4];
  QuaternionExp(delta, increment);
  QuaternionMultiply(x + 3, increment, y + 3);
  const float norm = rsqrtf(y[3] * y[3] + y[4] * y[4] + y[5] * y[5] + y[6] * y[6]);
  for (int i = 3; i < 7; ++i) {
    y[i] *= norm;
  }
}

}  // namespace se3
}  // namespace cunlsdx
