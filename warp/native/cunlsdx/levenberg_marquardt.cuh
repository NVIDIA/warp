/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file levenberg_marquardt.cuh
 * @brief Device-side Levenberg-Marquardt: minimizes one problem per thread group (Block<N>,
 * Tile<W> or Thread).
 *
 *   using Lm = cunlsdx::LevenbergMarquardt<Shape, cunlsdx::Block<64>>;
 *   // full form: LevenbergMarquardt<Shape, Exec = Block<64>, Storage = Dense,
 *   //                               Linear = linear::Cholesky>
 *   using MyProblem = cunlsdx::Problem<Shape, cunlsdx::StateArrays<Shape>,
 *                                      cunlsdx::Factors<Reprojection>>;   // problem.cuh
 *
 *   __global__ void solve(MyProblem problem, Lm::Options options, Lm::SolveState* states,
 *                         cunlsdx::Result* results) {
 *     extern __shared__ float4 scratch[];
 *     Lm lm(scratch);
 *     const int index = blockIdx.x;  // the problem of the batch this block solves
 *     const cunlsdx::Result result = lm.minimize(problem, index, options, states[index]);
 *     if (threadIdx.x == 0) results[index] = result;
 *   }
 *   // solve<<<num_problems, Lm::block_dim, Lm::scratch_bytes>>>(...);
 *
 * Each step solves (H + λD) δ = -g with D = max(diag H, min_diagonal) and takes x ⊞ δ iff the
 * gain ratio (actual / predicted reduction) reaches min_gain_ratio. Below float32 resolution of
 * the cost, the step is judged by the gradient instead. λ grows on rejections (Nielsen: the k-th
 * in a row multiplies it by damping_increase · 2^(k-1)) and shrinks after good steps. A system
 * that stays singular after the shifted retries (detail/normal_equations.cuh) counts as a
 * rejected step.
 */

#pragma once

#include "cunlsdx/minimizer.cuh"
#include "cunlsdx/detail/iteration.cuh"
#include "cunlsdx/linear_solver.cuh"

namespace cunlsdx {

/** @brief Levenberg-Marquardt: solve (H + λD) δ = -g with D = max(diag H, min_diagonal). */
struct LevenbergMarquardtOptions {
  int max_num_iterations = 50;                 ///< Steps per solve, across continued calls.
  int max_consecutive_rejected_steps = 10;     ///< Stop after this many rejected steps in a row.
  float state_tolerance = 1e-10f;              ///< Converged once |δ|² is below this.
  float cost_tolerance = 1e-10f;               ///< Converged once the cost is below this.
  float relative_reduction_tolerance = 1e-7f;  ///< Converged once predicted reduction / cost is
                                               ///< below this.
  float min_gain_ratio = 1e-3f;   ///< Take a step iff actual / predicted reduction >= this.
  float initial_damping = 1e-4f;  ///< λ of a fresh solve.
  float min_damping = 1e-6f;      ///< Lower bound of λ. Damping below float32 resolution
                                  ///< (≈1e-7 relative) leaves rank-deficient systems singular.
  float max_damping = 1e10f;      ///< Upper bound of λ.
  float damping_increase = 2.f;   ///< The k-th rejection in a row multiplies λ by this · 2^(k-1).
  float damping_decrease = 0.5f;  ///< A good step (gain ratio > good_gain_ratio) multiplies λ by
                                  ///< this.
  float good_gain_ratio = 0.75f;  ///< See damping_decrease.
  float min_diagonal = 1e-6f;     ///< Floor of D, so unobserved coordinates are still damped.
};

template <class Shape, class Exec = Block<64>, class Storage = Dense,
          class Linear = linear::Cholesky>
class LevenbergMarquardt {
 public:
  using Options = LevenbergMarquardtOptions;

  /** @brief Per-problem state kept between calls, in global memory (one per problem). */
  struct SolveState {
    float damping;    ///< λ.
    int started;      ///< 0 until the first call on this problem.
    int iterations;   ///< Steps since the solve started.
    int rejections;   ///< Steps rejected in a row.
    int termination;  ///< Termination code; kNotDetermined while iterating.
  };

  /** @brief The threads solving one problem (Block<N>: N, Tile<W>: W, Thread: 1). */
  using Group = typename Exec::Group;
  static constexpr int block_dim = Group::size;

  /** @brief Bytes of scratch a call needs (per problem): shared memory for Block and Tile,
   * per-thread memory for Thread. */
  static constexpr int scratch_bytes = detail::Iteration<Shape, Group, Storage, Linear>::scratch_bytes;

  /** @brief Binds the scratch memory and the linear solver (stateless ones need no argument). */
  __device__ explicit LevenbergMarquardt(void* scratch, Linear linear = Linear{})
      : iteration_(scratch, linear) {}

  /**
   * @brief Minimizes one problem. Collective: every thread of the group calls it with the same
   * arguments.
   *
   * @param problem The problem (problem.cuh). Its type is deduced: a Problem<Shape, ...> (or any
   *        type with the same members) whose Shape is this minimizer's Shape (checked at compile
   *        time). The minimizer's class is fixed by the Shape alone; minimize is instantiated per
   *        problem type.
   * @param index Which problem of the batch: passed to the problem's states and factors.
   * @param options Run-time options.
   * @param state This problem's SolveState; read at the start, written at the end (by thread 0).
   * @param start_mode What to keep from the previous call on this problem (Start).
   * @param iteration_budget Most steps this call takes; the solve continues on a later call with
   *        Start::kContinue.
   * @return Termination, iterations and costs of this problem after the call.
   */
  template <class ProblemT>
  __device__ Result minimize(const ProblemT& problem, int index, const Options& options,
                             SolveState& state, Start start_mode = Start::kAuto,
                             int iteration_budget = kUnlimitedBudget) {
    detail::CheckProblemShape<Shape, ProblemT>();
    SolveState s = state;
    Group::Sync();  // every thread has read the state before thread 0 may write it back
    Restart(s, start_mode, options);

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
  /** @brief Applies `start_mode`: a fresh solve resets λ, a warm one keeps it; both reset the
   * counters. */
  static __device__ void Restart(SolveState& s, Start start_mode, const Options& options) {
    if (start_mode == Start::kAuto) {
      start_mode = s.started ? Start::kWarm : Start::kFresh;
    }
    if (start_mode == Start::kFresh || !s.started) {
      s.damping = fminf(fmaxf(options.initial_damping, options.min_damping), options.max_damping);
    }
    if (start_mode != Start::kContinue || !s.started) {
      s.iterations = 0;
      s.rejections = 0;
      s.termination = kNotDetermined;
    }
    s.started = 1;
  }

  /** @brief One step: solve, judge, take or reject, adapt λ, check termination. */
  template <class ProblemT>
  __device__ float Step(const ProblemT& problem, int index, const Options& options, float cost,
                        SolveState& s) {
    const float damping = s.damping;
    const detail::StepMeasurements m = iteration_.Try(
        problem, index, cost,
        [&](int, float diagonal) { return damping * fmaxf(diagonal, options.min_diagonal); });

    // Take the step iff its gain ratio is good enough (by the gradient below cost resolution).
    float gain_ratio = 0.f;
    bool accept = false;
    if (m.finite()) {
      gain_ratio = m.below_cost_resolution() ? (m.decreased() ? 1.f : 0.f)
                                             : m.cost_reduction / m.predicted_reduction;
      accept = gain_ratio >= options.min_gain_ratio;
    }
    s.iterations += 1;
    if (accept) {
      iteration_.Accept();
      cost = m.new_cost;
      s.rejections = 0;
    } else {
      s.rejections += 1;
    }

    // λ: Nielsen escalation on rejections, decrease after good steps.
    float next = s.damping;
    if (!accept) {
      next = fmaxf(next, options.min_damping) * options.damping_increase *
             ldexpf(1.f, min(s.rejections - 1, 30));
    } else if (gain_ratio > options.good_gain_ratio) {
      next *= options.damping_decrease;
    }
    s.damping = fminf(fmaxf(next, options.min_damping), options.max_damping);

    // Termination, in order: converged, too many rejections, out of iterations.
    if (m.finite() && accept && m.new_cost < options.cost_tolerance) {
      s.termination = kCostTolerance;
    } else if (m.finite() && m.step_norm_squared < options.state_tolerance) {
      // Also on rejected steps: at a minimum on an active bound, or where float32 can no longer
      // lower the cost, every step is rejected while λ grows and the step shrinks to nothing.
      // That is convergence, not a failure.
      s.termination = kStateTolerance;
    } else if (accept && m.predicted_reduction < options.relative_reduction_tolerance * m.cost) {
      // Only a taken step's model says the solve has converged; a rejected step's model was wrong.
      s.termination = kRelativeReductionTolerance;
    } else if (!accept && s.rejections >= options.max_consecutive_rejected_steps) {
      s.termination = m.finite() ? kMaxRejectedSteps : kNonFiniteStep;
    } else if (s.iterations >= options.max_num_iterations) {
      s.termination = kMaxIterations;
    }
    return cost;
  }

  detail::Iteration<Shape, Group, Storage, Linear> iteration_;
};

}  // namespace cunlsdx
