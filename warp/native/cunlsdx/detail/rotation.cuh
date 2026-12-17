/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file rotation.cuh
 * @brief Rotation math behind the manifolds (manifold/*.cuh): unit quaternions (x, y, z, w, Hamilton product,
 * the layout of Warp's wp.quat), their exponential and logarithm, the inverse right Jacobian of
 * SO(3), and planar rotations. Matrices are row-major float arrays.
 */

#pragma once

#define CUNLSDX_HOST_DEVICE __host__ __device__ inline

namespace cunlsdx {
namespace detail {
namespace rotation {

constexpr float kPi = 3.14159265358979323846f;

/** @brief c = a × b. */
CUNLSDX_HOST_DEVICE void Cross(const float* a, const float* b, float* c) {
  const float x = a[1] * b[2] - a[2] * b[1];
  const float y = a[2] * b[0] - a[0] * b[2];
  const float z = a[0] * b[1] - a[1] * b[0];
  c[0] = x;
  c[1] = y;
  c[2] = z;
}

/** @brief Hamilton product out = a ⊗ b (out may alias a or b). */
CUNLSDX_HOST_DEVICE void Multiply(const float* a, const float* b, float* out) {
  const float x = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
  const float y = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0];
  const float z = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3];
  const float w = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
  out[0] = x;
  out[1] = y;
  out[2] = z;
  out[3] = w;
}

/** @brief out = q⁻¹ for a unit quaternion (its conjugate; out may alias q). */
CUNLSDX_HOST_DEVICE void Conjugate(const float* q, float* out) {
  out[0] = -q[0];
  out[1] = -q[1];
  out[2] = -q[2];
  out[3] = q[3];
}

/** @brief Scales q to unit length. */
CUNLSDX_HOST_DEVICE void Normalize(float* q) {
  const float norm = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  for (int i = 0; i < 4; ++i) {
    q[i] /= norm;
  }
}

/** @brief The unit quaternion Exp(φ) of a rotation vector φ. */
CUNLSDX_HOST_DEVICE void Exp(const float* phi, float* q) {
  const float theta2 = phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2];
  const float theta = sqrtf(theta2);
  // sin(θ/2)/θ → 1/2 - θ²/48 as θ → 0
  const float k = theta < 1e-4f ? 0.5f - theta2 / 48.f : sinf(0.5f * theta) / theta;
  q[0] = k * phi[0];
  q[1] = k * phi[1];
  q[2] = k * phi[2];
  q[3] = cosf(0.5f * theta);
}

/** @brief The rotation vector φ = Log(q) of a unit quaternion, |φ| <= π. */
CUNLSDX_HOST_DEVICE void Log(const float* q, float* phi) {
  const float sign = q[3] < 0.f ? -1.f : 1.f;  // q and -q are the same rotation
  const float w = sign * q[3];
  const float n = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
  // 2 atan2(n, w) / n → 2/w (1 - n²/(3w²)) as n → 0
  const float k = n < 1e-4f ? 2.f / w * (1.f - n * n / (3.f * w * w)) : 2.f * atan2f(n, w) / n;
  for (int i = 0; i < 3; ++i) {
    phi[i] = sign * k * q[i];
  }
}

/** @brief out = R(q) v. */
CUNLSDX_HOST_DEVICE void Rotate(const float* q, const float* v, float* out) {
  // v + 2w (u × v) + 2 u × (u × v), u = (x, y, z)
  const float tx = 2.f * (q[1] * v[2] - q[2] * v[1]);
  const float ty = 2.f * (q[2] * v[0] - q[0] * v[2]);
  const float tz = 2.f * (q[0] * v[1] - q[1] * v[0]);
  const float x = v[0] + q[3] * tx + (q[1] * tz - q[2] * ty);
  const float y = v[1] + q[3] * ty + (q[2] * tx - q[0] * tz);
  const float z = v[2] + q[3] * tz + (q[0] * ty - q[1] * tx);
  out[0] = x;
  out[1] = y;
  out[2] = z;
}

/** @brief out = R(q)ᵀ v. */
CUNLSDX_HOST_DEVICE void RotateInverse(const float* q, const float* v, float* out) {
  float inverse[4];
  Conjugate(q, inverse);
  Rotate(inverse, v, out);
}

/** @brief R = R(q), 3 × 3. */
CUNLSDX_HOST_DEVICE void Matrix(const float* q, float* R) {
  const float x = q[0], y = q[1], z = q[2], w = q[3];
  R[0] = 1.f - 2.f * (y * y + z * z);
  R[1] = 2.f * (x * y - w * z);
  R[2] = 2.f * (x * z + w * y);
  R[3] = 2.f * (x * y + w * z);
  R[4] = 1.f - 2.f * (x * x + z * z);
  R[5] = 2.f * (y * z - w * x);
  R[6] = 2.f * (x * z - w * y);
  R[7] = 2.f * (y * z + w * x);
  R[8] = 1.f - 2.f * (x * x + y * y);
}

/**
 * @brief J = scale · ∂(R Exp(φ) p)/∂φ at φ = 0 = -scale · R [p]×, written into columns
 * [column, column + 3) of a row-major matrix with `stride` columns.
 */
CUNLSDX_HOST_DEVICE void RotatedPointJacobian(const float* q, const float* p, float scale,
                                              float* J, int stride, int column) {
  for (int j = 0; j < 3; ++j) {
    float e[3] = {0.f, 0.f, 0.f};
    e[j] = 1.f;
    float c[3];
    Cross(e, p, c);  // -[p]× e_j = e_j × p
    float r[3];
    Rotate(q, c, r);
    for (int i = 0; i < 3; ++i) {
      J[i * stride + column + j] = scale * r[i];
    }
  }
}

/** @brief Writes scale · R(q) into rows [0, 3), columns [column, column + 3) of J. */
CUNLSDX_HOST_DEVICE void WriteMatrix(const float* q, float scale, float* J, int stride,
                                     int column) {
  float R[9];
  Matrix(q, R);
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      J[i * stride + column + j] = scale * R[i * 3 + j];
    }
  }
}

/**
 * @brief The inverse right Jacobian of SO(3) at φ, written into the 3 × 3 block at (row, row)
 * of J: Log(Exp(φ) Exp(δ)) ≈ φ + Jr⁻¹(φ) δ.
 */
CUNLSDX_HOST_DEVICE void RightJacobianInverse(const float* phi, float* J, int stride, int row) {
  const float theta2 = phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2];
  const float theta = sqrtf(theta2);
  // 1/θ² - (1 + cos θ)/(2θ sin θ) → 1/12 + θ²/720 as θ → 0
  const float c = theta < 1e-2f ? 1.f / 12.f + theta2 / 720.f
                                : 1.f / theta2 - (1.f + cosf(theta)) / (2.f * theta * sinf(theta));
  // I + ½[φ]× + c [φ]×², with [φ]×² = φφᵀ - θ² I
  const float S[9] = {0.f, -phi[2], phi[1], phi[2], 0.f, -phi[0], -phi[1], phi[0], 0.f};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      const float identity = i == j ? 1.f : 0.f;
      J[(row + i) * stride + row + j] =
          identity + 0.5f * S[i * 3 + j] + c * (phi[i] * phi[j] - theta2 * identity);
    }
  }
}

/** @brief The angle a wrapped to [-π, π]. */
CUNLSDX_HOST_DEVICE float Wrap(float a) { return remainderf(a, 2.f * kPi); }

/** @brief out = R(θ) v in the plane. */
CUNLSDX_HOST_DEVICE void Rotate2(float theta, const float* v, float* out) {
  const float c = cosf(theta);
  const float s = sinf(theta);
  const float x = c * v[0] - s * v[1];
  const float y = s * v[0] + c * v[1];
  out[0] = x;
  out[1] = y;
}

/** @brief Writes scale · R(θ) into rows [0, 2), columns [column, column + 2) of J. */
CUNLSDX_HOST_DEVICE void WriteMatrix2(float theta, float scale, float* J, int stride,
                                      int column) {
  const float c = scale * cosf(theta);
  const float s = scale * sinf(theta);
  J[column] = c;
  J[column + 1] = -s;
  J[stride + column] = s;
  J[stride + column + 1] = c;
}

}  // namespace rotation
}  // namespace detail
}  // namespace cunlsdx
