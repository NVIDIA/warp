/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file evaluation.cuh
 * @brief Calls into the evaluator, spread across the group: load and store the states, linearize
 * all factor instances, move to a trial point. The only place a minimizer touches the evaluator.
 *
 * Each instance writes a small block (its rows, its columns) into thread-local buffers; this
 * file places the block according to the Jacobian storage: scattered into the dense J (kDense),
 * or added to H and g as its JᵀJ and Jᵀr (kAccumulate).
 */

#pragma once

#include "cunlsdx/detail/block.cuh"
#include "cunlsdx/detail/workspace.cuh"
#include "cunlsdx/evaluator.cuh"

namespace cunlsdx {
namespace detail {

/** @brief The cost of a linearized point, and how much lower it is than the current point. */
struct Evaluated {
  float cost;            ///< ½ Σ ρ over all factor instances.
  float cost_reduction;  ///< Σ (current - new) instance by instance: exact where instances do
                         ///< not change, unlike the float32 difference of two total costs.
};

/** @brief Thread-local storage for one instance's block. */
template <class Shape>
struct InstanceBlock {
  float residuals[Shape::max_rows];
  float jacobian[Shape::max_rows * Shape::max_columns];
  int columns[Shape::max_columns];

  __device__ Linearization View(bool want_jacobian) {
    return {residuals, jacobian, columns, Shape::max_columns, want_jacobian, 0, 0, 0};
  }
};

template <class Shape, class Group>
struct Evaluation {
  static constexpr int n = Shape::tangent;
  using Space = Workspace<Shape, Group>;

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

  /** @brief ws.trial_x = ws.x ⊞ ws.step, state by state. */
  template <class Evaluator>
  static __device__ void MoveToTrial(const Evaluator& evaluator, Space& ws) {
    Group::ForEach(Shape::states, [&](int s) { evaluator.plus(s, ws.x, ws.step, ws.trial_x); });
    Group::Sync();
  }

  /**
   * @brief Linearizes every factor instance at `point`, each instance's cost into `costs`.
   * kDense: the rows go to ws.residuals and ws.jacobian. kAccumulate: H and g are accumulated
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
      InstanceBlock<Shape> block;
      Linearization out = block.View(true);
      costs[f] = evaluator.linearize(problem, f, point, out);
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
      Group::ForEach(Shape::rows, [&](int r) { ws.residuals[r] = 0.f; });
      Group::ForEach(Shape::rows * n, [&](int i) { ws.jacobian[i] = 0.f; });
    }
    Group::Sync();
  }

  /** @brief kDense: copies the block into its rows of r and J. */
  static __device__ void Scatter(const Linearization& out, Space& ws) {
    for (int r = 0; r < out.num_rows; ++r) {
      const int row = out.first_row + r;
      ws.residuals[row] = out.residuals[r];
      for (int c = 0; c < out.num_columns; ++c) {
        ws.jacobian[row * n + out.columns[c]] += out.jacobian_at(r, c);
      }
    }
  }

  /**
   * @brief kAccumulate: adds the block's JᵀJ to H and Jᵀr to g. Each entry of the lower triangle
   * gets one add per pair of block columns landing on it; two block columns of one state (a state
   * read twice) add their cross term twice.
   */
  static __device__ void Accumulate(const Linearization& out, float* hessian, float* gradient) {
    for (int a = 0; a < out.num_columns; ++a) {
      const int ca = out.columns[a];
      float g = 0.f;
      for (int r = 0; r < out.num_rows; ++r) {
        g += out.jacobian_at(r, a) * out.residuals[r];
      }
      Group::Add(&gradient[ca], g);
      for (int b = 0; b <= a; ++b) {
        const int cb = out.columns[b];
        float h = 0.f;
        for (int r = 0; r < out.num_rows; ++r) {
          h += out.jacobian_at(r, a) * out.jacobian_at(r, b);
        }
        Group::Add(&hessian[PackedIndex(ca, cb)], ca == cb && a != b ? 2.f * h : h);
      }
    }
  }
};

}  // namespace detail
}  // namespace cunlsdx
