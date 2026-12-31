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
 * @file robust_loss.cuh
 * @brief Robust losses ρ(s) of one residual block, s = |r|², and how they weight the block's
 * residual and Jacobian. Device code only: compiles with NVRTC.
 *
 * Each loss is a small functor: loss(s) returns a LossValue (ρ, ρ', ρ''). ApplyLoss uses it to
 * rewrite a residual block and its Jacobian in place so that the Gauss-Newton terms built from
 * them are those of ρ (the Triggs correction); the block's cost becomes ½ ρ(s).
 *
 * Parameters are the constants of each formula. In terms of a scale k (the residual norm where
 * the loss starts to bend), each loss has a FromScale(k): Huber{k}, Cauchy{k², 1/k²},
 * SoftL1{k², 1/k²}, Arctan{k², 1/k⁴}, Tukey{k²}. Tolerant has its own constants.
 */

#pragma once

namespace cunlsdx {
namespace loss {

/** @brief A loss and its first two derivatives at one squared residual norm s. */
struct LossValue {
  float value;              ///< ρ(s): twice the block's cost.
  float derivative;         ///< ρ'(s): the block's weight (at least kMinWeight when positive).
  float second_derivative;  ///< ρ''(s).
};

/** @brief Smallest positive weight: keeps a far outlier's weight from rounding to zero. */
constexpr float kMinWeight = 1.17549435e-38f;  // FLT_MIN

/** @brief No robustness: ρ(s) = s. ApplyLoss leaves the block unchanged. */
struct Trivial {
  /**
   * @brief Evaluates the loss.
   * @param s [in] The block's squared residual norm |r|² (>= 0).
   * @return ρ(s), ρ'(s), ρ''(s).
   */
  __device__ LossValue operator()(float s) const { return {s, 1.0f, 0.0f}; }
};

/** @brief Huber: ρ = s for s <= δ², else 2 δ √s - δ² (quadratic, then linear in |r|). */
struct Huber {
  float delta;  ///< δ: the residual norm where the loss turns linear.
  /**
   * @brief The loss that starts to bend at residual norm k: Huber{k}.
   * @param k [in] The scale: residual norm where the loss departs from |r|² (> 0).
   * @return The loss.
   */
  static __host__ __device__ Huber FromScale(float k) { return {k}; }
  /**
   * @brief Evaluates the loss.
   * @param s [in] The block's squared residual norm |r|² (>= 0).
   * @return ρ(s), ρ'(s), ρ''(s).
   */
  __device__ LossValue operator()(float s) const {
    const float delta_squared = delta * delta;
    if (s <= delta_squared) {
      return {s, 1.0f, 0.0f};
    }
    const float norm = sqrtf(s);
    LossValue v;
    v.value = 2.0 * delta * norm - delta_squared;
    v.derivative = fmaxf(kMinWeight, delta / norm);
    v.second_derivative = -v.derivative / (2.0 * s);
    return v;
  }
};

/** @brief Cauchy: ρ = b log(1 + c s). */
struct Cauchy {
  float b;  ///< Multiplies the log: ρ = b log(1 + c s) (k² for scale k).
  float c;  ///< Inverse squared scale inside the log (1/k² for scale k).
  /**
   * @brief The loss that starts to bend at residual norm k: Cauchy{k², 1/k²}.
   * @param k [in] The scale: residual norm where the loss departs from |r|² (> 0).
   * @return The loss.
   */
  static __host__ __device__ Cauchy FromScale(float k) { return {k * k, 1.f / (k * k)}; }
  /**
   * @brief Evaluates the loss.
   * @param s [in] The block's squared residual norm |r|² (>= 0).
   * @return ρ(s), ρ'(s), ρ''(s).
   */
  __device__ LossValue operator()(float s) const {
    const float sum = 1.0f + s * c;
    const float inv = 1.0f / sum;
    return {b * logf(sum), fmaxf(kMinWeight, inv), -c * (inv * inv)};
  }
};

/** @brief Arctan: ρ = a atan(s / a), with b = 1 / a². */
struct Arctan {
  float a;  ///< Saturation: ρ → a π/2 as s → ∞ (k² for scale k).
  float b;  ///< 1 / a² (1/k⁴ for scale k).
  /**
   * @brief The loss that starts to bend at residual norm k: Arctan{k², 1/k⁴}.
   * @param k [in] The scale: residual norm where the loss departs from |r|² (> 0).
   * @return The loss.
   */
  static __host__ __device__ Arctan FromScale(float k) { return {k * k, 1.f / (k * k * k * k)}; }
  /**
   * @brief Evaluates the loss.
   * @param s [in] The block's squared residual norm |r|² (>= 0).
   * @return ρ(s), ρ'(s), ρ''(s).
   */
  __device__ LossValue operator()(float s) const {
    const float sum = 1.0f + s * s * b;
    const float inv = 1.0f / sum;
    return {a * atanf(s / a), fmaxf(kMinWeight, inv), -2.0f * s * b * (inv * inv)};
  }
};

/** @brief Soft L1 (smooth L1): ρ = 2 b (√(1 + c s) - 1). */
struct SoftL1 {
  float b;  ///< Multiplies the root: ρ = 2 b (√(1 + c s) - 1) (k² for scale k).
  float c;  ///< Inverse squared scale inside the root (1/k² for scale k).
  /**
   * @brief The loss that starts to bend at residual norm k: SoftL1{k², 1/k²}.
   * @param k [in] The scale: residual norm where the loss departs from |r|² (> 0).
   * @return The loss.
   */
  static __host__ __device__ SoftL1 FromScale(float k) { return {k * k, 1.f / (k * k)}; }
  /**
   * @brief Evaluates the loss.
   * @param s [in] The block's squared residual norm |r|² (>= 0).
   * @return ρ(s), ρ'(s), ρ''(s).
   */
  __device__ LossValue operator()(float s) const {
    const float sum = 1.0f + s * c;
    const float root = sqrtf(sum);
    LossValue v;
    v.value = 2.0f * b * (root - 1.0f);
    v.derivative = fmaxf(kMinWeight, 1.0f / root);
    v.second_derivative = -(c * v.derivative) / (2.0f * sum);
    return v;
  }
};

/**
 * @brief Tolerant: ρ = b log(1 + e^x) - c with x = (s - a) / b, and c = b log(1 + e^(-a/b)) so
 * that ρ(0) = 0. Nearly zero below s = a, linear above.
 */
struct Tolerant {
  /** x above log(2^53): 1 + e^x rounds to e^x, so ρ is linear in s. */
  static constexpr float kLog2Pow53 = 36.7f;
  float a;  ///< Tolerance: ρ ≈ 0 for s well below a, ≈ s - a above.
  float b;  ///< Width of the transition around s = a (> 0).
  float c;  ///< b log(1 + e^(-a/b)), so that ρ(0) = 0.
  /**
   * @brief Evaluates the loss.
   * @param s [in] The block's squared residual norm |r|² (>= 0).
   * @return ρ(s), ρ'(s), ρ''(s).
   */
  __device__ LossValue operator()(float s) const {
    const float x = (s - a) / b;
    if (x > kLog2Pow53) {
      return {s - a - c, 1.0f, 0.0f};
    }
    const float e_x = expf(x);
    const float one_plus_e_x = 1.0f + e_x;
    return {b * logf(one_plus_e_x) - c, fmaxf(kMinWeight, e_x / one_plus_e_x),
            0.5f / (b * (1.0f + coshf(x)))};
  }
};

/** @brief Tukey (biweight): ρ = (a²/3)(1 - (1 - s/a²)³) for s <= a², else a²/3. */
struct Tukey {
  float a_squared;  ///< a²: blocks with s > a² get zero weight (k² for scale k).
  /**
   * @brief The loss that starts to bend at residual norm k: Tukey{k²}.
   * @param k [in] The scale: residual norm where the loss departs from |r|² (> 0).
   * @return The loss.
   */
  static __host__ __device__ Tukey FromScale(float k) { return {k * k}; }
  /**
   * @brief Evaluates the loss.
   * @param s [in] The block's squared residual norm |r|² (>= 0).
   * @return ρ(s), ρ'(s), ρ''(s).
   */
  __device__ LossValue operator()(float s) const {
    if (s > a_squared) {
      return {a_squared / 3.0f, 0.0f, 0.0f};
    }
    const float t = 1.0f - s / a_squared;
    const float t_squared = t * t;
    return {(a_squared / 3.0f) * (1.0f - t_squared * t), t_squared, -2.0f / a_squared * t};
  }
};

/**
 * @brief The Jacobian part of the Triggs correction: α such that the weighted Jacobian is
 * √ρ' (J - α r rᵀJ), with α = (1 - √(1 + 2 s ρ''/ρ')) / s.
 *
 * For engines that store the LossValue of each block and weight residuals and Jacobians in
 * separate passes; ApplyLoss does both for one block.
 *
 * @param squared_norm [in] s = |r|² of the block.
 * @param loss [in] The loss evaluated at s.
 * @return α; 0 when the correction does not apply (s = 0 or ρ'' <= 0).
 */
__device__ __forceinline__ float TriggsJacobianAlpha(float squared_norm, const LossValue &loss) {
  if ((squared_norm == 0.0f) || (loss.second_derivative <= 0.0f)) {
    return 0.0f;
  }
  const float d = 1.0f + 2.0f * squared_norm * loss.second_derivative / loss.derivative;
  return (1.0f - sqrtf(d)) / squared_norm;
}

/**
 * @brief The residual part of the Triggs correction: the factor √ρ' / √(1 + 2 s ρ''/ρ') the
 * block's residuals are multiplied by (√ρ' when s = 0 or ρ'' <= 0).
 *
 * @param squared_norm [in] s = |r|² of the block.
 * @param loss [in] The loss evaluated at s.
 * @return The residual scale.
 */
__device__ __forceinline__ float TriggsResidualScale(float squared_norm, const LossValue &loss) {
  const float sqrt_derivative = sqrtf(loss.derivative);
  if ((squared_norm == 0.0f) || (loss.second_derivative <= 0.0f)) {
    return sqrt_derivative;
  }
  const float d = 1.0f + 2.0f * squared_norm * loss.second_derivative / loss.derivative;
  return sqrt_derivative / sqrtf(d);
}

/**
 * @brief Applies a robust loss to one residual block in place, on the calling thread, so that
 * the normal equations built from it are those of ρ(|r|²) (the Triggs correction):
 * jacobian ← √ρ' (J - α r (rᵀJ)) with the original r (α: TriggsJacobianAlpha), then
 * residuals ← TriggsResidualScale · r.
 *
 * Call it after evaluating the block and before its normal-equation terms
 * (normal::AddToNormalEquations*). With Trivial the block is unchanged.
 *
 * @tparam Loss A loss functor (Huber, Cauchy, ...): LossValue operator()(float s).
 * @param loss [in] The loss.
 * @param residuals [in,out] num_residuals floats: the block's residuals, weighted in place.
 * @param jacobian [in,out] num_residuals x num_columns floats, row-major: the block's Jacobian,
 *        weighted in place; nullptr for a residual-only evaluation (e.g. the trial cost).
 * @param num_residuals [in] Residuals of the block.
 * @param num_columns [in] Jacobian columns; unused when jacobian is nullptr.
 * @return ρ and its derivatives at s = |r|²: the block's cost is ½ LossValue::value.
 */
template <typename Loss>
__device__ inline LossValue ApplyLoss(const Loss &loss, float *residuals, float *jacobian,
                                      int num_residuals, int num_columns) {
  float s = 0.f;
  for (int i = 0; i < num_residuals; ++i) {
    s += residuals[i] * residuals[i];
  }
  const LossValue v = loss(s);
  const float alpha = TriggsJacobianAlpha(s, v), weight = sqrtf(v.derivative);
  if (jacobian != nullptr && (alpha != 0.f || weight != 1.f)) {  // Huber inside its knee: as is
    for (int c = 0; c < num_columns; ++c) {
      float r_dot_column = 0.f;
      for (int i = 0; i < num_residuals; ++i) {
        r_dot_column += residuals[i] * jacobian[i * num_columns + c];
      }
      for (int i = 0; i < num_residuals; ++i) {
        float &entry = jacobian[i * num_columns + c];
        entry = weight * (entry - alpha * residuals[i] * r_dot_column);
      }
    }
  }
  const float scale = TriggsResidualScale(s, v);
  if (scale != 1.f) {
    for (int i = 0; i < num_residuals; ++i) {
      residuals[i] *= scale;
    }
  }
  return v;
}

/**
 * @brief ApplyLoss with no loss: the block is unchanged.
 * @param residuals [in] num_residuals floats.
 * @param num_residuals [in] Residuals of the block.
 * @return {s, 1, 0} with s = |r|²: the block's cost is ½ s.
 */
__device__ inline LossValue ApplyLoss(const Trivial &, float *residuals, float *, int num_residuals,
                                      int) {
  float s = 0.f;
  for (int i = 0; i < num_residuals; ++i) {
    s += residuals[i] * residuals[i];
  }
  return {s, 1.f, 0.f};
}

}  // namespace loss
}  // namespace cunlsdx
