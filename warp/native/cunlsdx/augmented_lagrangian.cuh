/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file augmented_lagrangian.cuh
 * @brief Device-side augmented Lagrangian for equality and inequality constraints, always with
 * Levenberg-Marquardt inner solves. The same members as LevenbergMarquardt
 * (levenberg_marquardt.cuh), with AugmentedLagrangianOptions.
 *
 * Per outer iteration:
 *   1. an inner LM solve of the objective plus the augmented constraint residuals;
 *   2. the violation of every constraint residual at the new point;
 *   3. multipliers updated with the penalty the inner solve used (λ += ρc, μ = max(0, μ + ρc));
 *   4. then the penalty of every residual whose violation did not drop enough grows.
 * Feasible (every violation below constraint_tolerance): the inner termination is reported.
 * Stuck at the maximum penalty, or out of outer iterations: kInfeasible.
 *
 * The iteration budget counts inner steps; a solve cut short continues with Start::kContinue,
 * inside the inner solve if one was running.
 */

#pragma once

#include "cunlsdx/config.cuh"
#include "cunlsdx/detail/augmented_evaluator.cuh"
#include "cunlsdx/detail/block.cuh"
#include "cunlsdx/detail/evaluation.cuh"
#include "cunlsdx/levenberg_marquardt.cuh"
#include "cunlsdx/linear/cholesky.cuh"
#include "cunlsdx/options.cuh"
#include "cunlsdx/result.cuh"

namespace cunlsdx {

template <class Shape, class Exec = Block<64>, class Storage = Dense,
          class Linear = linear::Cholesky>
class AugmentedLagrangian {
  static_assert(Shape::constraints > 0,
                "AugmentedLagrangian: the Shape has no constraints; use LevenbergMarquardt");
  using Inner = LevenbergMarquardt<detail::AugmentedShape<Shape>, Exec, Storage, Linear>;
  static constexpr int kResiduals = Shape::constraint_residuals;

 public:
  using Options = AugmentedLagrangianOptions;

  /** @brief Per-problem state kept between calls, in global memory (one per problem). */
  struct SolveState {
    typename Inner::SolveState inner;  ///< The inner LM solve (damping, counters).
    int started;                       ///< 0 until the first call on this problem.
    int iterations;                    ///< Inner steps since the solve started.
    int outer_iterations;              ///< Multiplier updates since the solve started.
    int inner_running;                 ///< 1 if a budget cut an inner solve short.
    int termination;                   ///< Termination code; kNotDetermined while iterating.
    float multipliers[kResiduals];     ///< λ (equality) or μ (inequality) per constraint residual.
    float penalties[kResiduals];       ///< ρ per constraint residual.
    float violations[kResiduals];      ///< Violation of each residual after the last update.
  };

  using Group = typename Exec::Group;
  static constexpr int block_dim = Group::size;

  /** @brief Bytes of scratch a call needs: the inner solve's, plus constraint values (rounded
   * to 16 bytes, so per-problem slices stay aligned). */
  static constexpr int scratch_bytes =
      (Inner::scratch_bytes + (kResiduals + block_dim) * static_cast<int>(sizeof(float)) + 15) /
      16 * 16;

  /** @brief Binds the scratch memory (scratch_bytes) and the linear solver (see
   * LevenbergMarquardt). Allocates nothing. */
  __device__ explicit AugmentedLagrangian(void* scratch, Linear linear = Linear{})
      : inner_(scratch, linear),
        values_(reinterpret_cast<float*>(static_cast<char*>(scratch) + Inner::scratch_bytes)),
        reduce_(values_ + kResiduals) {}

  /** @brief Minimizes one constrained problem. Collective; see LevenbergMarquardt::minimize. */
  template <class Evaluator>
  __device__ Result minimize(const Evaluator& evaluator, int problem, const Options& options,
                             SolveState& state, Start start = Start::kAuto,
                             int iteration_budget = kUnlimitedBudget) {
    int started = state.started;
    int iterations = state.iterations;
    int outer = state.outer_iterations;
    int running = state.inner_running;
    int termination = state.termination;
    Group::Sync();  // every thread has read the scalars before thread 0 may write them

    if (start == Start::kAuto) {
      start = started ? Start::kWarm : Start::kFresh;
    }
    Start inner_start = Start::kWarm;
    if (start == Start::kFresh || !started) {
      Group::ForEach(kResiduals, [&](int q) {
        state.multipliers[q] = 0.f;
        state.penalties[q] = options.initial_penalty;
        state.violations[q] = Infinity();
      });
      inner_start = Start::kFresh;
    }
    if (start == Start::kContinue && started) {
      inner_start = running ? Start::kContinue : Start::kWarm;
    } else {
      // A new solve: multipliers and penalties may carry over (kWarm), but the violations they
      // were judged by belong to the last solve and would make its first step look stalled.
      iterations = outer = running = 0;
      termination = kNotDetermined;
      Group::ForEach(kResiduals, [&](int q) { state.violations[q] = Infinity(); });
    }
    Group::Sync();  // multipliers and penalties visible to the augmented evaluator

    const detail::AugmentedEvaluator<Evaluator> augmented{evaluator, state.multipliers,
                                                          state.penalties};
    float initial_cost = 0.f;
    float final_cost = 0.f;
    bool solved = false;  // whether an inner solve ran (and loaded the states) in this call
    int budget = iteration_budget;
    while (termination == kNotDetermined && budget > 0) {
      const int done_before = inner_start == Start::kContinue ? state.inner.iterations : 0;
      Group::Sync();  // read before the inner solve's thread 0 writes its state
      const Result inner =
          inner_.minimize(augmented, problem, options.lm, state.inner, inner_start, budget);
      Group::Sync();  // the inner state written by thread 0 is visible to all
      if (!solved) {
        initial_cost = inner.initial_cost;
      }
      final_cost = inner.final_cost;
      solved = true;
      const int done = inner.iterations - done_before;
      iterations += done;
      budget -= done;
      inner_start = Start::kWarm;
      if (inner.termination == kNotDetermined) {
        running = 1;  // the budget ran out inside the inner solve
        break;
      }
      running = 0;
      if (inner.termination == kNonFiniteCost) {
        termination = kNonFiniteCost;
        break;
      }
      const Update update = UpdateMultipliers(evaluator, problem, options, state);
      outer += 1;
      if (update.max_violation <= options.constraint_tolerance) {
        termination = inner.termination;
      } else if (update.stalled || outer >= options.max_outer_iterations) {
        termination = kInfeasible;
      }
    }

    const float max_violation = solved ? MaxViolation(evaluator, problem) : LastMaxViolation(state);
    if (Group::Lane() == 0) {
      state.started = 1;
      state.iterations = iterations;
      state.outer_iterations = outer;
      state.inner_running = running;
      state.termination = termination;
    }
    return {termination, iterations, outer, initial_cost, final_cost, max_violation};
  }

  /** @brief The states after minimize, in shared memory (storage floats of all states). */
  __device__ const float* states() const { return inner_.states(); }

 private:
  struct Update {
    float max_violation;  ///< Largest residual violation at the new point.
    bool stalled;         ///< Some violated residual is at the maximum penalty and did not improve.
  };

  /** @brief Raw constraint values c(x) at the inner solve's states, into values_. */
  template <class Evaluator>
  __device__ void EvaluateConstraints(const Evaluator& evaluator, int problem) {
    Group::Fill(values_, kResiduals, 0.f);  // inactive instances leave their residuals at 0
    Group::ForEach(Shape::constraints, [&](int c) {
      const detail::InstanceLocation l = Shape::ConstraintList::Locate(c);
      Linearization<Shape> out(l.block, l.index, l.first_residual, l.residual_dim, l.columns,
                               false);
      evaluator.constrain(problem, c, inner_.states(), out);
      for (int i = 0; i < out.written_residuals(); ++i) {
        values_[out.first_residual() + i] = out.value(i);
      }
    });
    Group::Sync();
  }

  static __device__ float Violation(int q, float value) {
    return Shape::ConstraintList::IsInequality(q) ? fmaxf(value, 0.f) : fabsf(value);
  }

  /** @brief Steps 2 to 4 of an outer iteration, one constraint residual per thread. */
  template <class Evaluator>
  __device__ Update UpdateMultipliers(const Evaluator& evaluator, int problem,
                                      const Options& options, SolveState& state) {
    EvaluateConstraints(evaluator, problem);
    float largest = 0.f;
    bool stalled = false;
    Group::ForEach(kResiduals, [&](int q) {
      const float c = values_[q];
      const float violation = Violation(q, c);
      const float rho = state.penalties[q];
      // Multipliers first, with the penalty the inner solve used.
      const float updated = state.multipliers[q] + rho * c;
      state.multipliers[q] =
          Shape::ConstraintList::IsInequality(q) ? fmaxf(updated, 0.f) : updated;
      // Then the penalty of residuals that did not improve enough.
      const bool slow = violation > options.violation_decrease * state.violations[q];
      if (violation > options.constraint_tolerance && slow) {
        stalled = stalled || rho >= options.max_penalty;
        state.penalties[q] = fminf(rho * options.penalty_growth, options.max_penalty);
      }
      state.violations[q] = violation;
      largest = fmaxf(largest, violation);
    });
    const float max_violation = Group::Max(largest, reduce_);
    return {max_violation, Group::Any(stalled)};
  }

  /** @brief Largest residual violation at the current states (for the Result). */
  template <class Evaluator>
  __device__ float MaxViolation(const Evaluator& evaluator, int problem) {
    EvaluateConstraints(evaluator, problem);
    float largest = 0.f;
    Group::ForEach(kResiduals, [&](int q) { largest = fmaxf(largest, Violation(q, values_[q])); });
    return Group::Max(largest, reduce_);
  }

  /** @brief Largest residual violation recorded by the last multiplier update. */
  __device__ float LastMaxViolation(const SolveState& state) {
    float largest = 0.f;
    Group::ForEach(kResiduals, [&](int q) { largest = fmaxf(largest, state.violations[q]); });
    return Group::Max(largest, reduce_);
  }

  Inner inner_;
  float* values_;  ///< kResiduals floats: raw constraint values.
  float* reduce_;  ///< block_dim floats for reductions.
};

}  // namespace cunlsdx
