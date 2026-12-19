/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file augmented_problem.cuh
 * @brief Turns a constrained problem into an unconstrained one for the inner Levenberg-Marquardt
 * solves of the augmented Lagrangian: the constraint instances become extra factor instances
 * whose residuals, with multiplier λ and penalty ρ per constraint residual, are
 *   equality   c = 0:   √ρ (c + λ/ρ)
 *   inequality c <= 0:  √ρ max(0, c + μ/ρ)
 * The inner solver sees an ordinary problem; it never learns about constraints.
 */

#pragma once

#include "cunlsdx/detail/block.cuh"
#include "cunlsdx/detail/problem_calls.cuh"
#include "cunlsdx/problem.cuh"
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

template <class P>
struct AugmentedProblem {
  using Constrained = typename P::Shape;
  using Shape = AugmentedShape<Constrained>;

  const P& inner;
  const float* multipliers;  ///< λ (equalities) and μ (inequalities), one per constraint residual.
  const float* penalties;    ///< ρ, one per constraint residual.

  __device__ void load(int index, int s, float* x) const { inner.load(index, s, x); }
  __device__ void store(int index, int s, const float* x) const { inner.store(index, s, x); }
  __device__ void plus(int s, const float* x, const float* d, float* y) const {
    if constexpr (HasPlus<P>::value) {
      inner.plus(s, x, d, y);
    } else {
      Constrained::StateList::Plus(s, x, d, y);
    }
  }
  /** @brief Exists exactly when the inner problem has bounds. */
  template <class E = P>
  __device__ auto bound(int index, int i, const float* x) const
      -> decltype(static_cast<const E*>(nullptr)->bound(index, i, x)) {
    return inner.bound(index, i, x);
  }

  __device__ float linearize(int index, int item, const float* x,
                             cunlsdx::Linearization<Shape>& out) const {
    if (item < Constrained::factors) {
      return inner.linearize(index, item, x, out);
    }
    // A constraint instance: the inner problem numbers constraint blocks from 0.
    auto& data = LinearizationAccess::Data(out);
    data.block -= Constrained::FactorList::blocks;
    inner.constrain(index, item - Constrained::factors, x, out);
    // Its residuals live after the objective residuals.
    const int first = data.first_residual - Constrained::residuals;
    float cost = 0.f;
    for (int i = 0; i < data.written_residuals(); ++i) {
      cost += Augment(first + i, i, data);
    }
    return cost;
  }

 private:
  /**
   * @brief Rewrites residual i of the instance, constraint residual q, from c(x) to its augmented
   * residual; returns ½ r².
   */
  template <class Data>
  __device__ float Augment(int q, int i, Data& out) const {
    const float rho = penalties[q];
    float& r = out.residuals[i];
    const float shifted = r + multipliers[q] / rho;
    const bool active = !Constrained::ConstraintList::IsInequality(q) || shifted > 0.f;
    const float scale = active ? sqrtf(rho) : 0.f;
    r = scale * shifted;
    if (out.want_jacobian) {
      for (int c = 0; c < out.written_columns(); ++c) {
        out.J(i, c) *= scale;
      }
    }
    return 0.5f * r * r;
  }
};

}  // namespace detail
}  // namespace cunlsdx
