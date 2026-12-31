/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file workspace.cuh
 * @brief The per-call scratch of one problem: every buffer a solve iterates on, carved out of
 * one block of memory (shared memory for Block and Tile execution). Nothing here outlives a call.
 *
 * H is symmetric and stored once (packed lower triangle). The buffers that hold a
 * linearization depend on the Jacobian storage:
 *   Dense:      residuals and the dense Jacobian J of the last linearized point; H and g are
 *               formed from them (at a trial point, J and r hold the trial while H and g keep
 *               the current point);
 *   Accumulate: no J; H and g are accumulated directly, and a trial point accumulates into a
 *               second pair that becomes the current one when the step is taken.
 * The linear solver's own scratch (if it asks for any) comes last.
 */

#pragma once

#include "cunlsdx/detail/block.cuh"
#include "cunlsdx/shape.cuh"

namespace cunlsdx {
namespace detail {

/** @brief Index of entry (i, k) of a symmetric matrix stored as its packed lower triangle. */
__device__ inline int PackedIndex(int i, int k) {
  return i >= k ? i * (i + 1) / 2 + k : k * (k + 1) / 2 + i;
}

/**
 * @brief Bytes of scratch a linear solver asks for: Linear::ScratchBytes<N, Group>() if it
 * declares it, else 0.
 */
template <class Linear, int N, class Group>
struct SolverScratch {
  template <class L>
  static constexpr auto Get(int) -> decltype(L::template ScratchBytes<N, Group>()) {
    return L::template ScratchBytes<N, Group>();
  }
  template <class L>
  static constexpr int Get(...) {
    return 0;
  }
  static constexpr int bytes = (Get<Linear>(0) + 15) / 16 * 16;
};

template <class Shape, class Group, class Storage, class Linear>
struct Workspace {
  static constexpr int n = Shape::tangent;
  static constexpr int ambient = Shape::ambient;
  static constexpr int factors = Shape::factors;
  static constexpr bool accumulate = Storage::accumulate;
  static constexpr int packed = n * (n + 1) / 2;
  static constexpr int m = Shape::residuals;  // residuals of all factor instances

  /** @brief Floats of scratch, in the order the constructor carves them. */
  static constexpr int floats = 2 * ambient                     // x, trial_x
                                + (accumulate ? 0 : m + m * n)  // residuals, jacobian
                                + (accumulate ? 2 : 1) * packed  // hessian (+ trial)
                                + n * n                          // system (factored)
                                + (accumulate ? 2 : 1) * n       // gradient (+ trial)
                                + 7 * n         // step, rhs, held, fixed, lower, upper, value
                                + 2 * factors   // factor_cost, trial_factor_cost
                                + Group::size;  // reduction buffer
  /** @brief The minimizer's floats, rounded to 16 bytes, then the solver's scratch. */
  static constexpr int solver_offset = (floats * static_cast<int>(sizeof(float)) + 15) / 16 * 16;
  static constexpr int bytes = solver_offset + SolverScratch<Linear, n, Group>::bytes;

  float* x;               ///< Storage floats of all states at the current point.
  float* trial_x;         ///< x ⊞ δ.
  float* residuals;       ///< Dense: the m residuals at the last linearized point.
  float* jacobian;        ///< Dense: m × n, row-major, at the last linearized point.
  float* hessian;         ///< H = JᵀJ at the current point (undamped), packed lower triangle.
  float* trial_hessian;   ///< Accumulate: H at the trial point.
  float* system;          ///< The damped system, n × n row-major, factored in place.
  float* gradient;        ///< g = Jᵀr at the current point.
  float* trial_gradient;  ///< Accumulate: g at the trial point.
  float* step;            ///< δ.
  float* rhs;             ///< The right-hand side the last damped solve was given.
  float* held;            ///< 1 for tangent coordinates whose step is prescribed, else 0.
  float* fixed;           ///< The prescribed step of held coordinates (0 or onto a bound).
  float* lower;           ///< Box bounds of each tangent coordinate (bounded problems only).
  float* upper;
  float* value;            ///< Current value of each bounded tangent coordinate.
  float* factor_cost;        ///< Cost of each factor instance at the current point.
  float* trial_factor_cost;  ///< Cost of each factor instance at the trial point.
  float* reduce;             ///< Group::size floats for reductions.
  void* solver;              ///< The linear solver's scratch (null if it asks for none).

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
    residuals = accumulate ? nullptr : take(m);
    jacobian = accumulate ? nullptr : take(m * n);
    hessian = take(packed);
    trial_hessian = accumulate ? take(packed) : nullptr;
    system = take(n * n);
    gradient = take(n);
    trial_gradient = accumulate ? take(n) : nullptr;
    step = take(n);
    rhs = take(n);
    held = take(n);
    fixed = take(n);
    lower = take(n);
    upper = take(n);
    value = take(n);
    factor_cost = take(factors);
    trial_factor_cost = take(factors);
    reduce = take(Group::size);
    solver = SolverScratch<Linear, n, Group>::bytes > 0
                 ? static_cast<void*>(static_cast<char*>(memory) + solver_offset)
                 : nullptr;
  }

  /** @brief Entry (i, k) of H at the current point. */
  __device__ float H(int i, int k) const { return hessian[PackedIndex(i, k)]; }

  /**
   * @brief Σ_k H(i, k) v_k over the k with mask[k] == 0 (all k if mask is null): row i of the
   * packed H, walked with an incremental index.
   */
  __device__ float RowTimes(int i, const float* v, const float* mask = nullptr) const {
    float sum = 0.f;
    const float* row = hessian + i * (i + 1) / 2;  // H(i, 0..i), contiguous
    for (int k = 0; k <= i; ++k) {
      if (mask == nullptr || mask[k] == 0.f) {
        sum += row[k] * v[k];
      }
    }
    int index = i + (i + 1) * (i + 2) / 2;  // H(i + 1, i), then H(k, i) steps by k + 1
    for (int k = i + 1; k < n; ++k) {
      if (mask == nullptr || mask[k] == 0.f) {
        sum += hessian[index] * v[k];
      }
      index += k + 1;
    }
    return sum;
  }

  /**
   * @brief Makes the trial point the current point: the states, the instance costs and, with
   * Accumulate, the normal equations (Dense rebuilds them from J).
   */
  __device__ void AcceptTrial() {
    Swap(x, trial_x);
    Swap(factor_cost, trial_factor_cost);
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
