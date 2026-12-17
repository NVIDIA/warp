/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file workspace.cuh
 * @brief The per-call scratch of one problem: every buffer a solve iterates on, carved out of
 * one block of memory (shared memory for Block execution). Nothing here outlives a call.
 *
 * H is symmetric and stored once (packed lower triangle). The buffers that hold a
 * linearization depend on the Jacobian storage:
 *   kDense:      residuals and the dense Jacobian J of the last linearized point; H and g are
 *                formed from them (at a trial point, J and r hold the trial while H and g keep
 *                the current point);
 *   kAccumulate: no J; H and g are accumulated directly, and a trial point accumulates into a
 *                second pair that becomes the current one when the step is taken.
 */

#pragma once

#include "cunlsdx/shape.cuh"

namespace cunlsdx {
namespace detail {

/** @brief Index of entry (i, k) of a symmetric matrix stored as its packed lower triangle. */
__device__ inline int PackedIndex(int i, int k) {
  return i >= k ? i * (i + 1) / 2 + k : k * (k + 1) / 2 + i;
}

template <class Shape, class Group>
struct Workspace {
  static constexpr int n = Shape::tangent;
  static constexpr int ambient = Shape::ambient;
  static constexpr int rows = Shape::rows;
  static constexpr int items = Shape::factors;
  static constexpr bool accumulate = Shape::storage == kAccumulate;
  static constexpr int packed = n * (n + 1) / 2;

  /** @brief Floats of scratch, in the order the constructor carves them. */
  static constexpr int floats = 2 * ambient                           // x, trial_x
                                + (accumulate ? 0 : rows + rows * n)  // residuals, jacobian
                                + (accumulate ? 2 : 1) * packed       // hessian (+ trial)
                                + n * n                               // system (factored)
                                + (accumulate ? 2 : 1) * n            // gradient (+ trial)
                                + 6 * n         // step, held, fixed, lower, upper, value
                                + 2 * items     // item_cost, trial_item_cost
                                + Group::size;  // reduction buffer
  static constexpr int bytes = floats * static_cast<int>(sizeof(float));

  float* x;               ///< Storage floats of all states at the current point.
  float* trial_x;         ///< x ⊞ δ.
  float* residuals;       ///< kDense: one float per row, at the last linearized point.
  float* jacobian;        ///< kDense: rows × n, row-major, at the last linearized point.
  float* hessian;         ///< H = JᵀJ at the current point (undamped), packed lower triangle.
  float* trial_hessian;   ///< kAccumulate: H at the trial point.
  float* system;          ///< The damped system, n × n row-major, factored in place.
  float* gradient;        ///< g = Jᵀr at the current point.
  float* trial_gradient;  ///< kAccumulate: g at the trial point.
  float* step;            ///< δ.
  float* held;            ///< 1 for tangent coordinates whose step is prescribed, else 0.
  float* fixed;           ///< The prescribed step of held coordinates (0 or onto a bound).
  float* lower;           ///< Box bounds of each tangent coordinate (bounded problems only).
  float* upper;
  float* value;            ///< Current value of each bounded tangent coordinate.
  float* item_cost;        ///< Cost of each factor instance at the current point.
  float* trial_item_cost;  ///< Cost of each factor instance at the trial point.
  float* reduce;           ///< Group::size floats for reductions.

  /** @brief Carves the buffers out of `memory` (at least `bytes`, 16-byte aligned). */
  __device__ explicit Workspace(void* memory) {
    float* next = static_cast<float*>(memory);
    auto take = [&next](int count) {
      float* buffer = next;
      next += count;
      return buffer;
    };
    x = take(ambient);
    trial_x = take(ambient);
    residuals = accumulate ? nullptr : take(rows);
    jacobian = accumulate ? nullptr : take(rows * n);
    hessian = take(packed);
    trial_hessian = accumulate ? take(packed) : nullptr;
    system = take(n * n);
    gradient = take(n);
    trial_gradient = accumulate ? take(n) : nullptr;
    step = take(n);
    held = take(n);
    fixed = take(n);
    lower = take(n);
    upper = take(n);
    value = take(n);
    item_cost = take(items);
    trial_item_cost = take(items);
    reduce = take(Group::size);
  }

  /** @brief Entry (i, k) of H at the current point. */
  __device__ float H(int i, int k) const { return hessian[PackedIndex(i, k)]; }

  /**
   * @brief Makes the trial point the current point: the states, the instance costs and, with
   * kAccumulate, the normal equations (kDense rebuilds them from J).
   */
  __device__ void AcceptTrial() {
    Swap(x, trial_x);
    Swap(item_cost, trial_item_cost);
    if constexpr (accumulate) {
      Swap(hessian, trial_hessian);
      Swap(gradient, trial_gradient);
    }
  }

 private:
  static __device__ void Swap(float*& a, float*& b) {
    float* swap = a;
    a = b;
    b = swap;
  }
};

}  // namespace detail
}  // namespace cunlsdx
