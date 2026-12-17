/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file augmented_evaluator.cuh
 * @brief Turns a constrained problem into an unconstrained one for the inner Levenberg-Marquardt
 * solves of the augmented Lagrangian: the constraint instances become extra factor instances
 * whose residuals, with multiplier λ and penalty ρ per constraint residual, are
 *   equality   c = 0:   √ρ (c + λ/ρ)
 *   inequality c <= 0:  √ρ max(0, c + μ/ρ)
 * The inner solver sees an ordinary evaluator; it never learns about constraints.
 */

#pragma once

#include "cunlsdx/config.cuh"
#include "cunlsdx/detail/evaluation.cuh"
#include "cunlsdx/evaluator.cuh"
#include "cunlsdx/shape.cuh"

namespace cunlsdx {
namespace detail {

/** @brief The Shape of the augmented problem: the constraint blocks appended as factor blocks. */
template <class Constrained>
struct Augment;
template <class... S, class... F, class... C>
struct Augment<cunlsdx::Shape<States<S...>, Factors<F...>, Constraints<C...>>> {
  using type = cunlsdx::Shape<States<S...>, Factors<F..., C...>>;
};
template <class Constrained>
using AugmentedShape = typename Augment<Constrained>::type;

template <class Evaluator>
struct AugmentedEvaluator {
  using Constrained = typename Evaluator::Shape;
  using Shape = AugmentedShape<Constrained>;

  const Evaluator& inner;
  const float* multipliers;  ///< λ (equalities) and μ (inequalities), one per constraint residual.
  const float* penalties;    ///< ρ, one per constraint residual.

  __device__ void load(int p, int s, float* x) const { inner.load(p, s, x); }
  __device__ void store(int p, int s, const float* x) const { inner.store(p, s, x); }
  __device__ void plus(int s, const float* x, const float* d, float* y) const {
    if constexpr (HasPlus<Evaluator>::value) {
      inner.plus(s, x, d, y);
    } else {
      Constrained::StateList::Plus(s, x, d, y);
    }
  }
  /** @brief Exists exactly when the inner evaluator has bounds. */
  template <class E = Evaluator>
  __device__ auto bound(int p, int i, const float* x) const
      -> decltype(static_cast<const E*>(nullptr)->bound(p, i, x)) {
    return inner.bound(p, i, x);
  }

  __device__ float linearize(int p, int item, const float* x,
                             cunlsdx::Linearization<Shape>& out) const {
    if (item < Constrained::factors) {
      return inner.linearize(p, item, x, out);
    }
    // A constraint instance: the inner evaluator numbers constraint blocks from 0.
    out.set_block(out.block() - Constrained::FactorList::blocks);
    inner.constrain(p, item - Constrained::factors, x, out);
    // Its residuals live after the objective residuals.
    const int first = out.first_residual() - Constrained::residuals;
    float cost = 0.f;
    for (int i = 0; i < out.written_residuals(); ++i) {
      cost += Augment(first + i, i, out);
    }
    return cost;
  }

 private:
  /**
   * @brief Rewrites residual i of the instance, constraint residual q, from c(x) to its augmented
   * residual; returns ½ r².
   */
  __device__ float Augment(int q, int i, cunlsdx::Linearization<Shape>& out) const {
    const float rho = penalties[q];
    float& r = out.residual_data()[i];
    const float shifted = r + multipliers[q] / rho;
    const bool active = !Constrained::ConstraintList::IsInequality(q) || shifted > 0.f;
    const float scale = active ? sqrtf(rho) : 0.f;
    r = scale * shifted;
    if (out.want_jacobian()) {
      for (int c = 0; c < out.num_columns(); ++c) {
        out.jacobian(i, c) *= scale;
      }
    }
    return 0.5f * r * r;
  }
};

}  // namespace detail
}  // namespace cunlsdx
