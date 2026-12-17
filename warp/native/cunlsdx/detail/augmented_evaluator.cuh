/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file augmented_evaluator.cuh
 * @brief Turns a constrained problem into an unconstrained one for the inner Levenberg-Marquardt
 * solves of the augmented Lagrangian: the constraint instances become extra factor instances
 * whose rows, with multiplier λ and penalty ρ per row, are
 *   equality   c = 0:   √ρ (c + λ/ρ)
 *   inequality c <= 0:  √ρ max(0, c + μ/ρ)
 * The inner solver sees an ordinary evaluator; it never learns about constraints.
 */

#pragma once

#include "cunlsdx/config.cuh"
#include "cunlsdx/evaluator.cuh"
#include "cunlsdx/shape.cuh"

namespace cunlsdx {
namespace detail {

/** @brief The Shape of the augmented problem: constraint rows and instances appended. */
template <class Constrained>
using AugmentedShape =
    cunlsdx::Shape<Tangent<Constrained::tangent>, Ambient<Constrained::ambient>,
                   Rows<Constrained::rows + Constrained::constraint_rows>,
                   States<Constrained::states>,
                   Factors<Constrained::factors + Constrained::constraints>,
                   Bounded<Constrained::bounded ? 1 : 0>, MaxRows<Constrained::max_rows>,
                   MaxColumns<Constrained::max_columns>, JacobianStorage<Constrained::storage>>;

template <class Evaluator>
struct AugmentedEvaluator {
  using Constrained = typename Evaluator::Shape;
  using Shape = AugmentedShape<Constrained>;

  const Evaluator& inner;
  const float* multipliers;  ///< λ (equalities) and μ (inequalities), one per constraint row.
  const float* penalties;    ///< ρ, one per constraint row.

  __device__ void load(int p, int s, float* x) const { inner.load(p, s, x); }
  __device__ void store(int p, int s, const float* x) const { inner.store(p, s, x); }
  __device__ void plus(int s, const float* x, const float* d, float* y) const {
    inner.plus(s, x, d, y);
  }
  __device__ Bound bound(int p, int i, const float* x) const {
    if constexpr (Constrained::bounded) {
      return inner.bound(p, i, x);
    } else {
      return {-Infinity(), Infinity(), 0.f};
    }
  }

  __device__ float linearize(int p, int item, const float* x, Linearization& out) const {
    if (item < Constrained::factors) {
      return inner.linearize(p, item, x, out);
    }
    // The constraint's rows live after the objective rows.
    inner.constrain(p, item - Constrained::factors, x, out);
    float cost = 0.f;
    for (int r = 0; r < out.num_rows; ++r) {
      cost += Augment(out.first_row + r, r, out);
    }
    out.first_row += Constrained::rows;  // constraint rows live after the objective rows
    return cost;
  }

 private:
  /**
   * @brief Rewrites block row r, constraint row q, from c(x) to its augmented residual;
   * returns ½ r².
   */
  __device__ float Augment(int q, int r, Linearization& out) const {
    const float rho = penalties[q];
    const float shifted = out.residuals[r] + multipliers[q] / rho;
    const bool active = q < Constrained::equality_rows || shifted > 0.f;
    const float scale = active ? sqrtf(rho) : 0.f;
    out.residuals[r] = scale * shifted;
    if (out.want_jacobian) {
      for (int c = 0; c < out.num_columns; ++c) {
        out.jacobian_at(r, c) *= scale;
      }
    }
    return 0.5f * out.residuals[r] * out.residuals[r];
  }
};

}  // namespace detail
}  // namespace cunlsdx
