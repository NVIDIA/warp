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

#include "cunlsdx/minimizer.cuh"
#include "cunlsdx/detail/iteration.cuh"
#include "cunlsdx/linear_solver.cuh"

namespace cunlsdx {

/** @brief Gauss-Newton: solve (H + εI) δ = -g, take the step iff the cost decreases. */
struct GaussNewtonOptions {
  int max_num_iterations = 50;     ///< Steps per solve, across continued calls.
  float state_tolerance = 1e-10f;  ///< Converged once |δ|² is below this.
  float cost_tolerance = 1e-10f;   ///< Converged once the cost is below this.
  float regularization = 1e-6f;    ///< ε = regularization · max diag(H), keeps H factorable
                                   ///< (smaller values vanish in float32 rounding).
};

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
  template <class ProblemT>
  __device__ Result minimize(const ProblemT& problem, int index, const Options& options,
                             SolveState& state, Start start_mode = Start::kAuto,
                             int iteration_budget = kUnlimitedBudget) {
    detail::CheckProblemShape<Shape, ProblemT>();
    SolveState s = state;
    Group::Sync();  // every thread has read the state before thread 0 may write it back
    if (start_mode != Start::kContinue || !s.started) {  // Gauss-Newton keeps nothing else
      s.iterations = 0;
      s.termination = kNotDetermined;
    }
    s.started = 1;

    float cost = iteration_.Begin(problem, index);
    const float initial_cost = cost;
    if (s.termination == kNotDetermined && !isfinite(cost)) {
      s.termination = kNonFiniteCost;
    } else if (s.termination == kNotDetermined && cost < options.cost_tolerance) {
      s.termination = kCostTolerance;
    }
    if (s.termination == kNotDetermined && s.iterations >= options.max_num_iterations) {
      s.termination = kMaxIterations;  // a continued solve whose limit was lowered in between
    }
    for (int step = 0; step < iteration_budget && s.termination == kNotDetermined; ++step) {
      cost = Step(problem, index, options, cost, s);
    }

    iteration_.End(problem, index);
    if (Group::Lane() == 0) {
      state = s;
    }
    Group::Sync();  // the state is written before any thread can read it again (a next call)
    return {s.termination, s.iterations, 0, initial_cost, cost, 0.f};
  }

  /** @brief The states after minimize, in scratch memory (storage floats of all states). */
  __device__ const float* states() const { return iteration_.states(); }

 private:
  /** @brief One step: solve, take it iff the cost decreases, check termination. */
  template <class ProblemT>
  __device__ float Step(const ProblemT& problem, int index, const Options& options, float cost,
                        SolveState& s) {
    const float epsilon = fmaxf(options.regularization * iteration_.MaxDiagonal(), 1e-30f);
    const detail::StepMeasurements m =
        iteration_.Try(problem, index, cost, [&](int, float) { return epsilon; });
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
