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
 * @file sim.cuh
 * @brief Sim(2) and Sim(3), T = [R t; 0 1/s]: inverses, the Sim(3) adjoint, the
 * float32-safe Exp coefficients and the inverse right Jacobians.
 *
 * Conventions: right perturbation X Exp(δ); matrices row-major; SE(2) tangent
 * [v_x, v_y, θ], SE(3) tangent [φ, ρ] with t = J_l(φ) ρ.
 * Device code only: compiles with NVRTC.
 */

#pragma once

#include "cunlsdx/core/memory.cuh"
#include "cunlsdx/lie/se2.cuh"
#include "cunlsdx/lie/se3.cuh"
#include "cunlsdx/lie/so3.cuh"

namespace cunlsdx {
namespace lie {

/**
 * @brief The inverse T⁻¹ = [Rᵀ, -s Rᵀ t; 0 0 s] of a Sim(2) transform T = [R t; 0 0 1/s] in
 * 3 x 3 storage.
 *
 * s = 1/T[8] is computed with __frcp_rn (bitwise equal to 1.0f / T[8]). Reads only rows 0..1 and
 * T[8]. `inverse` must not overlap `T`.
 *
 * @param T [in] 9 floats: the transform, contiguous row-major 3 x 3; T[8] = 1/s > 0.
 * @param inverse [out] 9 floats: T⁻¹, contiguous row-major 3 x 3 (T⁻¹[8] = s).
 */
__device__ __forceinline__ void Sim2Inverse(const float *T, float *inverse) {
  const float r00 = T[0], r01 = T[1], tx = T[2];
  const float r10 = T[3], r11 = T[4], ty = T[5];
  const float inv_s = T[8];
  const float s = __frcp_rn(inv_s);  // == 1.0f / inv_s, bitwise
  inverse[0] = r00;
  inverse[1] = r10;
  inverse[2] = -s * (r00 * tx + r10 * ty);
  inverse[3] = r01;
  inverse[4] = r11;
  inverse[5] = -s * (r01 * tx + r11 * ty);
  inverse[6] = 0.0f;
  inverse[7] = 0.0f;
  inverse[8] = s;
}

/**
 * @brief The inverse T⁻¹ = [Rᵀ, -s Rᵀ t; 0 s] of a Sim(3) transform T = [R t; 0 1/s] in 4 x 4
 * storage.
 *
 * s = 1/T[15] is computed with __frcp_rn (bitwise equal to 1.0f / T[15]). Reads only rows 0..2
 * and T[15]. `inverse` must not overlap `T`.
 *
 * @param T [in] 16 floats: the transform, contiguous row-major 4 x 4; T[15] = 1/s > 0.
 * @param inverse [out] 16 floats: T⁻¹, contiguous row-major 4 x 4 (T⁻¹[15] = s).
 */
__device__ __forceinline__ void Sim3Inverse(const float *T, float *inverse) {
  const float r00 = T[0], r01 = T[1], r02 = T[2], tx = T[3];
  const float r10 = T[4], r11 = T[5], r12 = T[6], ty = T[7];
  const float r20 = T[8], r21 = T[9], r22 = T[10], tz = T[11];
  const float inv_s = T[15];
  const float s = __frcp_rn(inv_s);  // == 1.0f / inv_s, bitwise
  inverse[0] = r00;
  inverse[1] = r10;
  inverse[2] = r20;
  inverse[3] = -s * (r00 * tx + r10 * ty + r20 * tz);
  inverse[4] = r01;
  inverse[5] = r11;
  inverse[6] = r21;
  inverse[7] = -s * (r01 * tx + r11 * ty + r21 * tz);
  inverse[8] = r02;
  inverse[9] = r12;
  inverse[10] = r22;
  inverse[11] = -s * (r02 * tx + r12 * ty + r22 * tz);
  inverse[12] = 0.0f;
  inverse[13] = 0.0f;
  inverse[14] = 0.0f;
  inverse[15] = s;
}

/**
 * @brief The Sim(3) adjoint Ad(T) = [[R, 0, 0], [s [t]ₓ R, s R, -s t], [0, 0, 1]] (tangent
 * ordering [w, u, λ]).
 *
 * Ad(T) maps a right perturbation to a left one: T Exp(δ) = Exp(Ad(T) δ) T. s = 1/T[15] via
 * __frcp_rn. `adjoint` must not overlap `T`.
 *
 * @param T [in] 16 floats: the transform [R t; 0 1/s], contiguous row-major 4 x 4.
 * @param adjoint [out] 49 floats: Ad(T), contiguous row-major 7 x 7, rows and columns ordered
 *        [w, u, λ].
 */
__device__ __forceinline__ void Sim3Adjoint(const float *T, float *adjoint) {
  const float R00 = T[0], R01 = T[1], R02 = T[2];
  const float R10 = T[4], R11 = T[5], R12 = T[6];
  const float R20 = T[8], R21 = T[9], R22 = T[10];
  const float tx = T[3], ty = T[7], tz = T[11];
  const float s = __frcp_rn(T[15]);  // == 1.0f / T[15], bitwise

  const float A00 = s * (-tz * R10 + ty * R20);
  const float A01 = s * (-tz * R11 + ty * R21);
  const float A02 = s * (-tz * R12 + ty * R22);
  const float A10 = s * (tz * R00 - tx * R20);
  const float A11 = s * (tz * R01 - tx * R21);
  const float A12 = s * (tz * R02 - tx * R22);
  const float A20 = s * (-ty * R00 + tx * R10);
  const float A21 = s * (-ty * R01 + tx * R11);
  const float A22 = s * (-ty * R02 + tx * R12);

  adjoint[0] = R00;
  adjoint[1] = R01;
  adjoint[2] = R02;
  adjoint[3] = 0;
  adjoint[4] = 0;
  adjoint[5] = 0;
  adjoint[6] = 0;
  adjoint[7] = R10;
  adjoint[8] = R11;
  adjoint[9] = R12;
  adjoint[10] = 0;
  adjoint[11] = 0;
  adjoint[12] = 0;
  adjoint[13] = 0;
  adjoint[14] = R20;
  adjoint[15] = R21;
  adjoint[16] = R22;
  adjoint[17] = 0;
  adjoint[18] = 0;
  adjoint[19] = 0;
  adjoint[20] = 0;
  adjoint[21] = A00;
  adjoint[22] = A01;
  adjoint[23] = A02;
  adjoint[24] = s * R00;
  adjoint[25] = s * R01;
  adjoint[26] = s * R02;
  adjoint[27] = -s * tx;
  adjoint[28] = A10;
  adjoint[29] = A11;
  adjoint[30] = A12;
  adjoint[31] = s * R10;
  adjoint[32] = s * R11;
  adjoint[33] = s * R12;
  adjoint[34] = -s * ty;
  adjoint[35] = A20;
  adjoint[36] = A21;
  adjoint[37] = A22;
  adjoint[38] = s * R20;
  adjoint[39] = s * R21;
  adjoint[40] = s * R22;
  adjoint[41] = -s * tz;
  adjoint[42] = 0;
  adjoint[43] = 0;
  adjoint[44] = 0;
  adjoint[45] = 0;
  adjoint[46] = 0;
  adjoint[47] = 0;
  adjoint[48] = 1;
}

namespace detail {

/**
 * @brief The two entries of the matrix V = [[X, -Y], [Y, X]] that maps the translation tangent u
 * of Sim(2) to the translation t = V u of Exp([u, θ, λ]).
 *
 * V = ∫₀¹ R(τθ) e^{-(1-τ)λ} dτ, i.e. as a complex number X + iY = (e^{iθ} - e^{-λ}) / z =
 * e^{-λ} (e^z - 1) / z at z = λ + iθ. Float32-safe for all angles and scales: the ratio cancels
 * near z = 0, so it uses its Taylor series (to z⁸) for |z|² < 0.25. Building block of Exp of
 * Sim(2) (manifold::Sim2Plus) and of Sim2Log.
 *
 * @param theta [in] Rotation angle θ, radians.
 * @param lambda [in] Log scale λ = log s.
 * @param v_diagonal [out] X, the diagonal entry of V (1 at θ = λ = 0).
 * @param v_off_diagonal [out] Y, the lower off-diagonal entry of V (the upper one is -Y).
 */
__device__ __forceinline__ void Sim2VCoefficients(float theta, float lambda, float *v_diagonal,
                                                  float *v_off_diagonal) {
  const float z2 = lambda * lambda + theta * theta;
  if (z2 < 0.25f) {
    // (e^z - 1) / z = sum_k z^k / (k + 1)! = 1 + z/2 (1 + z/3 (... (1 + z/9))).
    float pr = 1.0f, pi = 0.0f;
#pragma unroll
    for (int k = 9; k >= 2; --k) {
      const float inv_k = 1.0f / k;
      const float tr = 1.0f + (lambda * pr - theta * pi) * inv_k;
      pi = (lambda * pi + theta * pr) * inv_k;
      pr = tr;
    }
    const float s_inv = expf(-lambda);
    *v_diagonal = s_inv * pr;
    *v_off_diagonal = s_inv * pi;
  } else {
    // e^{i theta} - e^{-lambda} = a + i b.
    const float a = cosf(theta) - expf(-lambda);
    const float b = sinf(theta);
    const float inv = 1.0f / z2;
    *v_diagonal = (a * lambda + b * theta) * inv;
    *v_off_diagonal = (b * lambda - a * theta) * inv;
  }
}

/**
 * @brief The five scalar coefficients of Exp of Sim(3): R = I + A1 W + A2 W² and
 * V = P I + Q W + R_V W², W = [w]ₓ, for the squared angle θ² = |w|² and the log scale λ.
 *
 * V = ∫₀¹ exp(τ W) e^{-(1-τ)λ} dτ maps the translation tangent u to t = V u. It is evaluated as
 * the exact blend of its θ → 0 and λ → 0 limits,
 *   Q = a β + (1 - a)(A2 - λ A3),  R_V = a μ + (1 - a)(A3 - λ A4),  a = λ² / (λ² + θ²),
 * with A3 = (1 - A1)/θ², A4 = (1/2 - A2)/θ², β = (e^{-λ} - 1 + λ)/λ²,
 * μ = (1 - λ + λ²/2 - e^{-λ})/λ³ and P = (1 - e^{-λ})/λ. Each cancelling ratio switches to its
 * Taylor series where the direct form loses digits (θ² < 0.0625, |λ| < 0.5), so it is float32-safe
 * for all angles and scales. Building block of Exp of Sim(3) (manifold::Sim3Plus) and of Sim3Log.
 *
 * @param theta2 [in] θ² = |w|², the squared rotation angle (not the angle), rad².
 * @param lambda [in] Log scale λ = log s.
 * @param rotation_skew [out] A1 = sin θ / θ, the coefficient of W in R.
 * @param rotation_skew_squared [out] A2 = (1 - cos θ)/θ², the coefficient of W² in R.
 * @param v_identity [out] P, the coefficient of I in V.
 * @param v_skew [out] Q, the coefficient of W in V.
 * @param v_skew_squared [out] R_V, the coefficient of W² in V.
 */
__device__ __forceinline__ void Sim3VCoefficients(float theta2, float lambda, float *rotation_skew,
                                                  float *rotation_skew_squared, float *v_identity,
                                                  float *v_skew, float *v_skew_squared) {
  float A3, A4;
  if (theta2 < 0.0625f) {
    const float t = theta2;
    *rotation_skew = 1.0f - t / 6.0f * (1.0f - t / 20.0f * (1.0f - t / 42.0f));
    *rotation_skew_squared = 0.5f - t / 24.0f * (1.0f - t / 30.0f * (1.0f - t / 56.0f));
    A3 = 1.0f / 6.0f - t / 120.0f * (1.0f - t / 42.0f * (1.0f - t / 72.0f));
    A4 = 1.0f / 24.0f - t / 720.0f * (1.0f - t / 56.0f * (1.0f - t / 90.0f));
  } else {
    const float theta = sqrtf(theta2);
    const float sh = sinf(0.5f * theta);
    *rotation_skew = sinf(theta) / theta;
    *rotation_skew_squared = 2.0f * sh * sh / theta2;
    A3 = (1.0f - *rotation_skew) / theta2;
    A4 = (0.5f - *rotation_skew_squared) / theta2;
  }
  float beta, mu;
  const float l = lambda;
  if (fabsf(l) < 0.5f) {
    // sum_k (-l)^k / (k + 2)!  and  sum_k (-l)^k / (k + 3)!
    beta = 0.5f -
           l / 6.0f *
               (1.0f -
                l / 4.0f *
                    (1.0f - l / 5.0f * (1.0f - l / 6.0f * (1.0f - l / 7.0f * (1.0f - l / 8.0f)))));
    mu = 1.0f / 6.0f -
         l / 24.0f *
             (1.0f -
              l / 5.0f *
                  (1.0f - l / 6.0f * (1.0f - l / 7.0f * (1.0f - l / 8.0f * (1.0f - l / 9.0f)))));
    *v_identity = 1.0f - l * beta;  // (1 - e^-l) / l
  } else {
    const float em1 = expm1f(-l);  // e^-l - 1
    *v_identity = -em1 / l;
    beta = (em1 + l) / (l * l);
    mu = (0.5f * l * l - l - em1) / (l * l * l);
  }
  const float l2 = l * l;
  const float d = l2 + theta2;
  const float a = d > 0.0f ? l2 / d : 0.0f;
  *v_skew = a * beta + (1.0f - a) * (*rotation_skew_squared - l * A3);
  *v_skew_squared = a * mu + (1.0f - a) * (A3 - l * A4);
}

}  // namespace detail

/**
 * @brief The inverse right Jacobian J_r⁻¹(ξ) of Sim(2), ξ = [u_x, u_y, θ, λ].
 *
 * With ad(ξ) = [[M, N], [0, 0]], M = [[λ, -θ], [θ, λ]] (multiplication by z = λ + iθ) and
 * N = [[u_y, -u_x], [-u_x, -u_y]], J_r⁻¹ = [[f(M), g(M) N], [0, I]], f(z) = z / (1 - e^{-z}),
 * g(z) = (f(z) - 1)/z. Exact closed form, float32-safe: the Bernoulli series of f (to z⁸) below
 * |z|² = 0.25. Takes the tangent as four scalars, so callers can pass a negated or register-held
 * tangent; J_l⁻¹(ξ) = J_r⁻¹(-ξ). Used by the Sim(2) prior and between factors.
 *
 * @param u_x [in] Tangent component u_x (translation part).
 * @param u_y [in] Tangent component u_y (translation part).
 * @param theta [in] Tangent component θ (rotation angle, radians).
 * @param lambda [in] Tangent component λ (log scale).
 * @param jacobian_inverse [out] 16 floats: J_r⁻¹(ξ), contiguous row-major 4 x 4, rows and columns
 *        ordered [u_x, u_y, θ, λ].
 */
__device__ __forceinline__ void Sim2RightJacobianInverse(float u_x, float u_y, float theta,
                                                         float lambda, float *jacobian_inverse) {
  // ad(xi) = [[M, N], [0, 0]] with M = [[lambda, -theta], [theta, lambda]] (multiplication
  // by z = lambda + i theta) and N = [[u_y, -u_x], [-u_x, -u_y]], so
  // J_r^{-1} = sum_k B_k^+ / k! ad^k = [[f(M), g(M) N], [0, I]] with
  // f(z) = z / (1 - e^{-z}) and g(z) = (f(z) - 1) / z.
  float fr, fi, gr, gi;
  const float z2 = lambda * lambda + theta * theta;
  if (z2 < 0.25f) {
    // Bernoulli series: f = 1 + z/2 + z^2/12 - z^4/720 + z^6/30240 - z^8/1209600.
    const float zr2 = lambda * lambda - theta * theta, zi2 = 2.0f * lambda * theta;  // z^2
    // h(y) = 1/12 - y/720 + y^2/30240 - y^3/1209600 at y = z^2 (complex).
    float hr = -1.0f / 1209600.0f, hi = 0.0f;
    const float coeffs[3] = {1.0f / 30240.0f, -1.0f / 720.0f, 1.0f / 12.0f};
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const float tr = hr * zr2 - hi * zi2 + coeffs[k];
      hi = hr * zi2 + hi * zr2;
      hr = tr;
    }
    // g = 1/2 + z h,  f = 1 + z g.
    gr = 0.5f + lambda * hr - theta * hi;
    gi = lambda * hi + theta * hr;
    fr = 1.0f + lambda * gr - theta * gi;
    fi = lambda * gi + theta * gr;
  } else {
    // 1 - e^{-z} = a + i b.
    const float e = expf(-lambda);
    const float a = 1.0f - e * cosf(theta);
    const float b = e * sinf(theta);
    const float inv = 1.0f / (a * a + b * b);
    fr = (lambda * a + theta * b) * inv;
    fi = (theta * a - lambda * b) * inv;
    // g = (f - 1) / z.
    const float inv_z = 1.0f / z2;
    gr = ((fr - 1.0f) * lambda + fi * theta) * inv_z;
    gi = (fi * lambda - (fr - 1.0f) * theta) * inv_z;
  }
  // g(M) N with g(M) = [[gr, -gi], [gi, gr]].
  jacobian_inverse[0] = fr;
  jacobian_inverse[1] = -fi;
  jacobian_inverse[2] = gr * u_y + gi * u_x;
  jacobian_inverse[3] = -gr * u_x + gi * u_y;
  jacobian_inverse[4] = fi;
  jacobian_inverse[5] = fr;
  jacobian_inverse[6] = gi * u_y - gr * u_x;
  jacobian_inverse[7] = -gi * u_x - gr * u_y;
  jacobian_inverse[8] = 0.0f;
  jacobian_inverse[9] = 0.0f;
  jacobian_inverse[10] = 1.0f;
  jacobian_inverse[11] = 0.0f;
  jacobian_inverse[12] = 0.0f;
  jacobian_inverse[13] = 0.0f;
  jacobian_inverse[14] = 0.0f;
  jacobian_inverse[15] = 1.0f;
}

/**
 * @brief The inverse right Jacobian J_r⁻¹(ξ) of Sim(3), ξ = [w, u, λ], by its Bernoulli series
 * truncated after the ad(ξ)⁶ term.
 *
 * J_r⁻¹ = I + Σ_{n=1..6} c_n ad(ξ)ⁿ, c_n = B_n⁺ / n! = 1/2, 1/12, 0, -1/720, 0, 1/30240, evaluated
 * in blocks. With W = [w]ₓ, U = [u]ₓ, M = W + λ I and ad(ξ) = [[W, 0, 0], [U, M, -u], [0, 0, 0]]:
 *   - block (0,0): the closed-form SO(3) J_r⁻¹ = I + W/2 + a2 W² (not truncated);
 *   - block (1,1): I + Σ c_n Mⁿ, Mⁿ = a I + b W + c W² by the recurrence
 *     (a, b, c) ← (λ a, λ b + a - θ² c, λ c + b) (W³ = -θ² W);
 *   - block (1,0): Σ c_n B_n, B_1 = U, B_n = U W^{n-1} + M B_{n-1};
 *   - block (1,2): -Σ d_n Mⁿ u, d_n = c_{n+1}.
 * The truncation error grows like |ξ|⁸: accurate for the small residuals of a converging solve,
 * not for large tangents. Below θ² + λ² = 1e-6 it writes the first-order I + ad(ξ)/2. Used by the
 * Sim(3) prior and between factors; J_l⁻¹(ξ) = J_r⁻¹(-ξ).
 *
 * @param xi [in] 7 floats: the tangent ξ = [w, u, λ].
 * @param jacobian_inverse [out] 49 floats: J_r⁻¹(ξ), contiguous row-major 7 x 7, rows and columns
 *        ordered [w, u, λ]. Must not overlap `xi`.
 */
__device__ __forceinline__ void Sim3RightJacobianInverse(const float *xi, float *jacobian_inverse) {
  const float w[3] = {xi[0], xi[1], xi[2]};
  const float u[3] = {xi[3], xi[4], xi[5]};
  const float lam = xi[6];
  const float theta2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];

  if (theta2 + lam * lam < 1e-6f) {
    // First order: I + ad(xi) / 2.
    for (int i = 0; i < 49; ++i) {
      jacobian_inverse[i] = 0.0f;
    }
    jacobian_inverse[0] = 1.f;
    jacobian_inverse[8] = 1.f;
    jacobian_inverse[16] = 1.f;
    jacobian_inverse[24] = 1.f;
    jacobian_inverse[32] = 1.f;
    jacobian_inverse[40] = 1.f;
    jacobian_inverse[48] = 1.f;
    jacobian_inverse[1] += -0.5f * w[2];
    jacobian_inverse[2] += 0.5f * w[1];
    jacobian_inverse[7] += 0.5f * w[2];
    jacobian_inverse[9] += -0.5f * w[0];
    jacobian_inverse[14] += -0.5f * w[1];
    jacobian_inverse[15] += 0.5f * w[0];
    jacobian_inverse[24] += 0.5f * lam;
    jacobian_inverse[25] += -0.5f * w[2];
    jacobian_inverse[26] += 0.5f * w[1];
    jacobian_inverse[31] += 0.5f * w[2];
    jacobian_inverse[32] += 0.5f * lam;
    jacobian_inverse[33] += -0.5f * w[0];
    jacobian_inverse[38] += -0.5f * w[1];
    jacobian_inverse[39] += 0.5f * w[0];
    jacobian_inverse[40] += 0.5f * lam;
    jacobian_inverse[22] += -0.5f * u[2];  // row 3 of the 0.5 [u]_x block: [0, -u2, u1] / 2
    jacobian_inverse[23] += 0.5f * u[1];
    jacobian_inverse[28] += 0.5f * u[2];
    jacobian_inverse[30] += -0.5f * u[0];
    jacobian_inverse[35] += -0.5f * u[1];
    jacobian_inverse[36] += 0.5f * u[0];
    jacobian_inverse[27] = -0.5f * u[0];
    jacobian_inverse[34] = -0.5f * u[1];
    jacobian_inverse[41] = -0.5f * u[2];
    return;
  }

  const float theta = sqrtf(theta2);
  float a2;
  if (theta2 > 1e-6f) {
    const float st = sinf(theta), ct = cosf(theta);
    a2 = 1.0f / theta2 - (1.0f + ct) / (2.0f * theta * st);
  } else {
    a2 = 1.0f / 12.0f + theta2 / 720.0f;
  }

  float W[9], W2[9], U[9], UW[9], UW2[9];
  detail::SkewMatrix(w, W, 3);
  detail::SkewMatrix(u, U, 3);
  detail::Mat3Mul(W, W, W2);
  detail::Mat3Mul(U, W, UW);
  detail::Mat3Mul(U, W2, UW2);

  const float wu_cross[3] = {w[1] * u[2] - w[2] * u[1], w[2] * u[0] - w[0] * u[2],
                             w[0] * u[1] - w[1] * u[0]};
  const float dot_wu = w[0] * u[0] + w[1] * u[1] + w[2] * u[2];
  const float W2u[3] = {w[0] * dot_wu - theta2 * u[0], w[1] * dot_wu - theta2 * u[1],
                        w[2] * dot_wu - theta2 * u[2]};

  constexpr float c1 = 0.5f, c2 = 1.0f / 12.0f, c4 = -1.0f / 720.0f, c6 = 1.0f / 30240.0f;

  // M^n = ma I + mb W + mc W^2 and B_n, accumulated into sum c_n M^n (sa, sb,
  // sc) and sum c_n B_n (SB).
  float ma = lam, mb = 1.0f, mc = 0.0f;
  float sa = 0.0f, sb = 0.0f, sc = 0.0f;
  float Bn[9], SB[9];
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    Bn[i] = U[i];
    SB[i] = 0.0f;
  }
  auto accumulate = [&](float c) {
    sa += c * ma;
    sb += c * mb;
    sc += c * mc;
#pragma unroll
    for (int i = 0; i < 9; ++i) SB[i] += c * Bn[i];
  };
  // M^n from M^{n-1}, and B_n = U W^{n-1} + lambda B_{n-1} + W B_{n-1} with
  // U W^{n-1} = s X (X = UW or UW2).
  auto next = [&](const float *X, float s) {
    const float na = lam * ma, nb = lam * mb + ma - theta2 * mc, nc = lam * mc + mb;
    ma = na;
    mb = nb;
    mc = nc;
    float WB[9];
    detail::Mat3Mul(W, Bn, WB);
#pragma unroll
    for (int i = 0; i < 9; ++i) Bn[i] = s * X[i] + lam * Bn[i] + WB[i];
  };
  accumulate(c1);  // n = 1
  next(UW, 1.0f);  // n = 2: U W
  accumulate(c2);
  next(UW2, 1.0f);    // n = 3: U W^2 (c_3 = 0)
  next(UW, -theta2);  // n = 4: U W^3 = -theta^2 U W
  accumulate(c4);
  next(UW2, -theta2);         // n = 5: U W^4 = -theta^2 U W^2 (c_5 = 0)
  next(UW, theta2 * theta2);  // n = 6: U W^5 = theta^4 U W
  accumulate(c6);

  for (int i = 0; i < 49; ++i) {
    jacobian_inverse[i] = 0.0f;
  }
  // Block(0,0): J_r^{-1} of SO(3).
#pragma unroll
  for (int r = 0; r < 3; ++r) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      float val = 0.5f * W[r * 3 + c] + a2 * W2[r * 3 + c];
      if (r == c) {
        val += 1.0f;
      }
      jacobian_inverse[r * 7 + c] = val;
    }
  }
  // Block(1,1): I + sa I + sb W + sc W^2.
#pragma unroll
  for (int r = 0; r < 3; ++r) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      float val = sb * W[r * 3 + c] + sc * W2[r * 3 + c];
      if (r == c) {
        val += 1.0f + sa;
      }
      jacobian_inverse[(r + 3) * 7 + (c + 3)] = val;
    }
  }
  // Block(1,0): SB.
#pragma unroll
  for (int r = 0; r < 3; ++r) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      jacobian_inverse[(r + 3) * 7 + c] = SB[r * 3 + c];
    }
  }

  // Block(1,2): -sum d_n M^n u with d = (1/2, 1/12, 0, -1/720, 0, 1/30240) for
  // n = 0..5, M^n u = a u + b (w x u) + c W^2 u.
  float ma_s[6], mb_s[6], mc_s[6];
  ma_s[0] = 1.0f;
  mb_s[0] = 0.0f;
  mc_s[0] = 0.0f;
  ma_s[1] = lam;
  mb_s[1] = 1.0f;
  mc_s[1] = 0.0f;
#pragma unroll
  for (int n = 1; n < 5; ++n) {
    ma_s[n + 1] = lam * ma_s[n];
    mb_s[n + 1] = lam * mb_s[n] + ma_s[n] - theta2 * mc_s[n];
    mc_s[n + 1] = lam * mc_s[n] + mb_s[n];
  }
  const float sd_a = c1 * ma_s[0] + c2 * ma_s[1] + c4 * ma_s[3] + c6 * ma_s[5];
  const float sd_b = c1 * mb_s[0] + c2 * mb_s[1] + c4 * mb_s[3] + c6 * mb_s[5];
  const float sd_c = c1 * mc_s[0] + c2 * mc_s[1] + c4 * mc_s[3] + c6 * mc_s[5];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    jacobian_inverse[(3 + i) * 7 + 6] = -(sd_a * u[i] + sd_b * wu_cross[i] + sd_c * W2u[i]);
  }
  jacobian_inverse[48] = 1.0f;
}

/**
 * @brief The tangent ξ = Log(T) = [u_x, u_y, θ, λ] of a Sim(2) transform T = [R t; 0 0 1/s].
 *
 * θ = atan2(R[1,0], R[0,0]), λ = log s = log(1/T[8]), u = V(θ, λ)⁻¹ t with V from
 * Sim2VCoefficients; if det V = X² + Y² <= 1e-10, u = t. Reads T[0], T[2], T[3], T[5], T[8]
 * before writing, so `xi` may alias `T`.
 *
 * @param T [in] 9 floats: the transform, contiguous row-major 3 x 3; T[8] = 1/s > 0.
 * @param xi [out] 4 floats: ξ = [u_x, u_y, θ, λ].
 */
__device__ inline void Sim2Log(const float *T, float *xi) {
  float c = T[0];
  float s = T[3];
  float tx = T[2];
  float ty = T[5];
  float inv_s = T[8];

  float theta = atan2f(s, c);
  float scale = 1.0f / inv_s;
  float lambda = logf(scale);

  float X, Y;
  detail::Sim2VCoefficients(theta, lambda, &X, &Y);

  float det = X * X + Y * Y;
  float ux, uy;
  if (det > 1e-10f) {
    float inv_det = 1.0f / det;
    ux = (X * tx + Y * ty) * inv_det;
    uy = (-Y * tx + X * ty) * inv_det;
  } else {
    ux = tx;
    uy = ty;
  }

  xi[0] = ux;
  xi[1] = uy;
  xi[2] = theta;
  xi[3] = lambda;
}

/**
 * @brief The tangent ξ = Log(T) = [w, u, λ] of a Sim(3) transform T = [R t; 0 1/s].
 *
 * w = Log(R) (SO3Log: accurate at every angle, half-turns included), λ = log s = log(1/T[15]),
 * u = V⁻¹ t with V = P I + Q W + R_V W², W = [w]ₓ, coefficients from Sim3VCoefficients (built as
 * (P - R_V θ²) I + Q W + R_V w wᵀ, the same matrix). If V is singular (Mat3Inverse fails), u = t.
 * T is copied to registers before anything is written, so `xi` may alias `T`.
 *
 * @param T [in] 16 floats: the transform, contiguous row-major 4 x 4; T[15] = 1/s > 0.
 * @param xi [out] 7 floats: ξ = [w, u, λ].
 */
__device__ inline void Sim3Log(const float *T, float *xi) {
  float R[9] = {T[0], T[1], T[2], T[4], T[5], T[6], T[8], T[9], T[10]};
  float t[3] = {T[3], T[7], T[11]};
  float inv_s = T[15];
  float s_val = 1.0f / inv_s;
  float lambda = logf(s_val);

  // The shared rotation log: R - R^T vanishes at a half-turn, so the axis
  // cannot come from the skew part alone (|w| = theta, 0 <= theta <= pi).
  float w[3];
  SO3Log(R, 3, w);
  const float theta2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];

  float rotation_skew, rotation_skew_squared, v_identity, v_skew, v_skew_squared;
  detail::Sim3VCoefficients(theta2, lambda, &rotation_skew, &rotation_skew_squared, &v_identity,
                            &v_skew, &v_skew_squared);

  float v_diagonal = v_identity - v_skew_squared * theta2;
  float V[9], W_mat[9];
  detail::SkewMatrix(w, W_mat, 3);
#pragma unroll
  for (int i = 0; i < 3; ++i) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      int ij = i * 3 + j;
      V[ij] = v_skew_squared * w[i] * w[j] + v_skew * W_mat[ij];
      if (i == j) {
        V[ij] += v_diagonal;
      }
    }
  }

  float Vinv[9];
  if (!detail::Mat3Inverse(V, Vinv)) {
    xi[0] = w[0];
    xi[1] = w[1];
    xi[2] = w[2];
    xi[3] = t[0];
    xi[4] = t[1];
    xi[5] = t[2];
    xi[6] = lambda;
    return;
  }
  float u[3];
  detail::Mat3Vec(Vinv, t, u);

  xi[0] = w[0];
  xi[1] = w[1];
  xi[2] = w[2];
  xi[3] = u[0];
  xi[4] = u[1];
  xi[5] = u[2];
  xi[6] = lambda;
}

}  // namespace lie
}  // namespace cunlsdx
