/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file gauss_newton.cuh
 * @brief Device-side Gauss-Newton: minimizes one problem per thread group. The same members as
 * LevenbergMarquardt (levenberg_marquardt.cuh), with GaussNewtonOptions.
 *
 * Each step solves (H + εI) δ = -g, with ε = regularization · max diag(H) only to keep H
 * factorable, and takes x ⊞ δ iff the cost decreases (below float32 resolution of the cost: iff
 * the gradient does). An undamped step cannot be retried differently, so a step that does not
 * decrease the cost ends the solve (kNoCostDecrease). A singular system is retried with a
 * diagonal shift (detail/normal_equations.cuh); if every retry fails the solve ends with
 * kNonFiniteStep.
 */

#pragma once

#include "cunlsdx/config.cuh"
#include "cunlsdx/detail/iteration.cuh"
#include "cunlsdx/linear/cholesky.cuh"
#include "cunlsdx/options.cuh"
#include "cunlsdx/result.cuh"

namespace cunlsdx {

template <class Shape, class Exec = Block<64>, class Storage = Dense,
          class Linear = linear::Cholesky>
class GaussNewton {
 public:
  using Options = GaussNewtonOptions;

  /** @brief Per-problem state kept between calls, in global memory (one per problem). */
  struct SolveState {
    int started;      ///< 0 until the first call on this problem.
    int iterations;   ///< Steps since the solve started.
    int termination;  ///< Termination code; kNotDetermined while iterating.
  };

  /** @brief The threads solving one problem (Block<N>: N, Tile<W>: W, Thread: 1). */
  using Group = typename Exec::Group;
  static constexpr int block_dim = Group::size;

  /** @brief Bytes of scratch a call needs (per problem): shared memory for Block and Tile,
   * per-thread memory for Thread. */
  static constexpr int scratch_bytes = detail::Iteration<Shape, Group, Storage, Linear>::scratch_bytes;

  /** @brief Binds the scratch memory and the linear solver (stateless ones need no argument). */
  __device__ explicit GaussNewton(void* scratch, Linear linear = Linear{})
      : iteration_(scratch, linear) {}

  /** @brief Minimizes one problem; see LevenbergMarquardt::minimize. */
  template <class Evaluator>
  __device__ Result minimize(const Evaluator& evaluator, int problem, const Options& options,
                             SolveState& state, Start start = Start::kAuto,
                             int iteration_budget = kUnlimitedBudget) {
    detail::CheckEvaluatorShape<Shape, Evaluator>();
    SolveState s = state;
    Group::Sync();  // every thread has read the state before thread 0 may write it back
    if (start != Start::kContinue || !s.started) {  // Gauss-Newton keeps nothing else
      s.iterations = 0;
      s.termination = kNotDetermined;
    }
    s.started = 1;

    float cost = iteration_.Begin(evaluator, problem);
    const float initial_cost = cost;
    if (s.termination == kNotDetermined && !isfinite(cost)) {
      s.termination = kNonFiniteCost;
    } else if (s.termination == kNotDetermined && cost < options.cost_tolerance) {
      s.termination = kCostTolerance;
    }
    for (int step = 0; step < iteration_budget && s.termination == kNotDetermined; ++step) {
      cost = Step(evaluator, problem, options, cost, s);
    }

    iteration_.End(evaluator, problem);
    if (Group::Lane() == 0) {
      state = s;
    }
    return {s.termination, s.iterations, 0, initial_cost, cost, 0.f};
  }

  /** @brief The states after minimize, in scratch memory (storage floats of all states). */
  __device__ const float* states() const { return iteration_.states(); }

 private:
  /** @brief One step: solve, take it iff the cost decreases, check termination. */
  template <class Evaluator>
  __device__ float Step(const Evaluator& evaluator, int problem, const Options& options, float cost,
                        SolveState& s) {
    const float epsilon = fmaxf(options.regularization * iteration_.MaxDiagonal(), 1e-30f);
    const detail::StepMeasurements m =
        iteration_.Try(evaluator, problem, cost, [&](int, float) { return epsilon; });
    const bool accept = m.finite() && m.decreased();
    s.iterations += 1;
    if (accept) {
      iteration_.Accept();
      cost = m.new_cost;
    }

    if (!m.finite()) {
      s.termination = kNonFiniteStep;  // singular even after the shifted retries
    } else if (accept && m.new_cost < options.cost_tolerance) {
      s.termination = kCostTolerance;
    } else if (m.step_norm_squared < options.state_tolerance) {
      s.termination = kStateTolerance;
    } else if (!accept) {
      s.termination = kNoCostDecrease;
    } else if (s.iterations >= options.max_num_iterations) {
      s.termination = kMaxIterations;
    }
    return cost;
  }

  detail::Iteration<Shape, Group, Storage, Linear> iteration_;
};

}  // namespace cunlsdx
