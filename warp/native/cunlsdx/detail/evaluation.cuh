/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file evaluation.cuh
 * @brief Calls into the evaluator, spread across the group: load and store the states, linearize
 * all factor instances, move to a trial point. The only place a minimizer touches the evaluator.
 *
 * Each instance writes its residuals and the Jacobian over its own columns into a thread-local
 * Linearization; this file places them according to the Jacobian storage: scattered into the
 * dense J (Dense), or added to H and g as its JᵀJ and Jᵀr (Accumulate).
 */

#pragma once

#include "cunlsdx/detail/block.cuh"
#include "cunlsdx/detail/workspace.cuh"
#include "cunlsdx/evaluator.cuh"

namespace cunlsdx {
namespace detail {

/** @brief Whether Evaluator has plus(int, const float*, const float*, float*). */
template <class Evaluator>
struct HasPlus {
  template <class E>
  static constexpr auto Check(int) -> decltype(static_cast<const E*>(nullptr)->plus(
                                                   0, static_cast<const float*>(nullptr),
                                                   static_cast<const float*>(nullptr),
                                                   static_cast<float*>(nullptr)),
                                               true) {
    return true;
  }
  template <class E>
  static constexpr bool Check(...) {
    return false;
  }
  static constexpr bool value = Check<Evaluator>(0);
};

/** @brief Whether Evaluator has bound(int, int, const float*): the problem has box bounds. */
template <class Evaluator>
struct HasBound {
  template <class E>
  static constexpr auto Check(int) -> decltype(static_cast<const E*>(nullptr)->bound(
                                                   0, 0, static_cast<const float*>(nullptr)),
                                               true) {
    return true;
  }
  template <class E>
  static constexpr bool Check(...) {
    return false;
  }
  static constexpr bool value = Check<Evaluator>(0);
};

/** @brief Whether two types are the same (no <type_traits> under NVRTC). */
template <class A, class B>
struct IsSame {
  static constexpr bool value = false;
};
template <class A>
struct IsSame<A, A> {
  static constexpr bool value = true;
};

/** @brief The cost of a linearized point, and how much lower it is than the current point. */
struct Evaluated {
  float cost;            ///< ½ Σ ρ over all factor instances.
  float cost_reduction;  ///< Σ (current - new) instance by instance: exact where instances do
                         ///< not change, unlike the float32 difference of two total costs.
};

template <class Shape, class Group, class Storage, class Linear>
struct Evaluation {
  static constexpr int n = Shape::tangent;
  using Space = Workspace<Shape, Group, Storage, Linear>;
  using Out = cunlsdx::Linearization<Shape>;

  /** @brief Copies every state of `problem` into ws.x. */
  template <class Evaluator>
  static __device__ void Load(const Evaluator& evaluator, int problem, Space& ws) {
    Group::ForEach(Shape::states, [&](int s) { evaluator.load(problem, s, ws.x); });
    Group::Sync();
  }

  /** @brief Copies ws.x back into every state of `problem`. */
  template <class Evaluator>
  static __device__ void Store(const Evaluator& evaluator, int problem, const Space& ws) {
    Group::ForEach(Shape::states, [&](int s) { evaluator.store(problem, s, ws.x); });
    Group::Sync();
  }

  /** @brief ws.trial_x = ws.x ⊞ ws.step, state by state (the evaluator's plus, or the
   * manifolds'). */
  template <class Evaluator>
  static __device__ void MoveToTrial(const Evaluator& evaluator, Space& ws) {
    Group::ForEach(Shape::states, [&](int s) {
      if constexpr (HasPlus<Evaluator>::value) {
        evaluator.plus(s, ws.x, ws.step, ws.trial_x);
      } else {
        Shape::StateList::Plus(s, ws.x, ws.step, ws.trial_x);
      }
    });
    Group::Sync();
  }

  /**
   * @brief Linearizes every factor instance at `point`, each instance's cost into `costs`.
   * Dense: the residuals go to ws.residuals and ws.jacobian. Accumulate: H and g are accumulated
   * into `hessian` (packed) and `gradient`. `reference_costs` (may be null) are the instance
   * costs to measure the reduction against.
   */
  template <class Evaluator>
  static __device__ Evaluated Linearize(const Evaluator& evaluator, int problem, const float* point,
                                        float* costs, const float* reference_costs, float* hessian,
                                        float* gradient, Space& ws) {
    Clear(hessian, gradient, ws);
    float cost = 0.f;
    float reduction = 0.f;
    Group::ForEach(Shape::factors, [&](int f) {
      const InstanceLocation l = Shape::FactorList::Locate(f);
      Out out(l.block, l.index, l.first_residual, l.residual_dim, l.columns, true);
      costs[f] = evaluator.linearize(problem, f, point, out);
      out.CheckWritten();
      if constexpr (Space::accumulate) {
        Accumulate(out, hessian, gradient);
      } else {
        Scatter(out, ws);
      }
      cost += costs[f];
      if (reference_costs != nullptr) {
        reduction += reference_costs[f] - costs[f];
      }
    });
    const float total = Group::Sum(cost, ws.reduce);  // also the barrier after the writes
    const float total_reduction = Group::Sum(reduction, ws.reduce);
    return {total, total_reduction};
  }

 private:
  /** @brief Zeroes what instances add to or may skip. */
  static __device__ void Clear(float* hessian, float* gradient, Space& ws) {
    if constexpr (Space::accumulate) {
      Group::ForEach(Space::packed, [&](int i) { hessian[i] = 0.f; });
      Group::ForEach(n, [&](int i) { gradient[i] = 0.f; });
    } else {
      Group::ForEach(Shape::residuals, [&](int r) { ws.residuals[r] = 0.f; });
      Group::ForEach(Shape::residuals * n, [&](int i) { ws.jacobian[i] = 0.f; });
    }
    Group::Sync();
  }

  /** @brief Dense: copies the instance's residuals and Jacobian into r and J. */
  static __device__ void Scatter(const Out& out, Space& ws) {
    for (int i = 0; i < out.written_residuals(); ++i) {
      const int residual = out.first_residual() + i;
      ws.residuals[residual] = out.value(i);
      for (int c = 0; c < out.num_columns(); ++c) {
        ws.jacobian[residual * n + out.column(c)] += out.jacobian(i, c);
      }
    }
  }

  /**
   * @brief Accumulate: adds the instance's JᵀJ to H and Jᵀr to g. Each entry of the lower
   * triangle gets one add per pair of Jacobian columns landing on it; two columns of one state (a
   * state read twice) add their cross term twice.
   */
  static __device__ void Accumulate(const Out& out, float* hessian, float* gradient) {
    const int dim = out.written_residuals();
    for (int a = 0; a < out.num_columns(); ++a) {
      const int ca = out.column(a);
      float g = 0.f;
      for (int i = 0; i < dim; ++i) {
        g += out.jacobian(i, a) * out.value(i);
      }
      Group::Add(&gradient[ca], g);
      for (int b = 0; b <= a; ++b) {
        const int cb = out.column(b);
        float h = 0.f;
        for (int i = 0; i < dim; ++i) {
          h += out.jacobian(i, a) * out.jacobian(i, b);
        }
        Group::Add(&hessian[PackedIndex(ca, cb)], ca == cb && a != b ? 2.f * h : h);
      }
    }
  }
};

}  // namespace detail
}  // namespace cunlsdx
