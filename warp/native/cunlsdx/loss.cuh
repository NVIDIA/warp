/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file loss.cuh
 * @brief Robust losses for evaluators. A loss ρ(s) of the squared residual norm s = |r|² enters
 * the cost as ½ρ(s); the residuals and the Jacobian are scaled by √ρ'(s) (iteratively reweighted
 * least squares, which is what Ceres's correction reduces to for losses with ρ'' <= 0, as all
 * of these have).
 *
 *   return out.finish(cunlsdx::loss::Cauchy{1.f});   // in an evaluator's linearize()
 */

#pragma once

namespace cunlsdx {
namespace loss {

/** @brief ρ(s) and the row scale √ρ'(s). */
struct Weight {
  float rho;
  float scale;
};

/** @brief No robust loss: ρ(s) = s. */
struct Trivial {
  __device__ Weight operator()(float s) const { return {s, 1.f}; }
};

/** @brief Huber with threshold a: quadratic for |r| <= a, linear beyond. */
struct Huber {
  float a;
  __device__ Weight operator()(float s) const {
    const float a2 = a * a;
    if (s <= a2) {
      return {s, 1.f};
    }
    const float r = sqrtf(s);
    return {2.f * a * r - a2, sqrtf(a / r)};
  }
};

/** @brief Cauchy with scale a: ρ(s) = a² log(1 + s/a²). */
struct Cauchy {
  float a;
  __device__ Weight operator()(float s) const {
    const float a2 = a * a;
    return {a2 * log1pf(s / a2), rsqrtf(1.f + s / a2)};
  }
};

/** @brief Soft L1 with scale a: ρ(s) = 2a²(√(1 + s/a²) - 1). */
struct SoftL1 {
  float a;
  __device__ Weight operator()(float s) const {
    const float a2 = a * a;
    const float root = sqrtf(1.f + s / a2);
    return {2.f * a2 * (root - 1.f), rsqrtf(root)};
  }
};

/** @brief Arctan with scale a: ρ(s) = a atan(s / a), bounded by aπ/2. */
struct Arctan {
  float a;
  __device__ Weight operator()(float s) const {
    const float ratio = s / a;
    return {a * atanf(ratio), rsqrtf(1.f + ratio * ratio)};
  }
};

}  // namespace loss
}  // namespace cunlsdx
