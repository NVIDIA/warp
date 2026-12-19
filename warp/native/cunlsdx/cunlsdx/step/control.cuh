/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * @file control.cuh
 * @brief Step control of one subproblem across a whole solve: its state between iterations,
 * the decision after each step (classify, take or reject, count, stop, next damping) and why it
 * stopped. Device code only: compiles with NVRTC.
 *
 * The engine keeps one State per subproblem (any layout: a struct array, one array per field),
 * owns the loop and the linear algebra, and calls, one thread per subproblem:
 *
 *   state = Begin(cost, tolerances.cost_tolerance, frozen);   λ = rule.initial_damping_factor;
 *   while some subproblem is active (and the engine's iteration budget lasts):
 *     linearize at x; damp H (DiagonalDampingTerm); solve for δ; evaluate x ⊞ δ; measure it;
 *     if (Decide(method, rule, tolerances, policy, measurements, λ, state)) x = x ⊞ δ;
 *   Finish(state);                     // state.termination: why the subproblem stopped
 *
 * The rules a solve must not get wrong live here: a step with a non-finite cost or norm is never
 * taken; a converged subproblem keeps its last step only if it did not raise the cost; repeated
 * rejections and the iteration cap stop a subproblem with their own reason; the damping follows
 * the outcome. The loop, the budget and what to do with a stopped subproblem are the engine's.
 * All functions run on one thread per subproblem.
 * An engine with its own step test or a line search calls Advance with its own StepDecision.
 */

#pragma once

#include "cunlsdx/step/lm_gn.cuh"

namespace cunlsdx {
namespace step {

/**
 * @brief Why a subproblem stopped: one of these, or a Convergence code (2 to 5). cuNLS's
 * TerminationReason has the same values.
 */
enum Termination : int {
  kNotDetermined = 0,     ///< Still iterating, or never started (frozen).
  kNoFreeStates = 1,      ///< Nothing to optimize (set by the engine; Begin does not detect it).
  kMaxIterations = 6,     ///< Still active when the iteration budget ran out.
  kMaxRejectedSteps = 7,  ///< Policy::max_consecutive_rejections steps were rejected in a row.
  kNonFiniteStep = 8,     ///< As kMaxRejectedSteps, with the last step or its cost not finite.
  kNonFiniteCost = 9,     ///< Not started: the initial cost was not finite.
};

/**
 * @brief Whether a termination code means the subproblem converged.
 *
 * @param termination [in] State::termination at the end of a solve.
 * @return True for the Convergence codes 2 to 5 (kCostTolerance to kNoCostDecrease).
 */
__host__ __device__ inline bool IsConverged(int termination) {
  return termination >= kCostTolerance && termination <= kNoCostDecrease;
}

/**
 * @brief The step-control state of one subproblem between iterations. The engine stores it in
 * any layout and passes it to Begin, Decide / Advance and Finish. Fields keep this order:
 * engines initialize the struct positionally.
 */
struct State {
  float cost;                  ///< Cost at the current states; updated when a step is taken.
  int active;                  ///< 1 while the subproblem iterates, else 0.
  int consecutive_rejections;  ///< Steps rejected in a row.
  int outcome;                 ///< StepOutcome of the last step.
  int termination;             ///< Termination or Convergence code (kNotDetermined while active).
  int iterations;              ///< Steps decided so far.
};

/** @brief The engine's limits on a subproblem's steps. Typical: {10, 0, false}. */
struct Policy {
  int max_consecutive_rejections;  ///< Stop after this many rejections in a row (0: never).
  int max_iterations;              ///< Stop after this many steps (0: the engine's loop decides).
  bool line_search;                ///< Advance only: take a shortened or rejected step that
                                   ///< still lowers the cost.
};

/**
 * @brief The step-control state at the start of a solve, after the first linearization.
 *
 * The subproblem is active unless the engine excludes it (`frozen`: its states stay, termination
 * kNotDetermined), its cost is not finite (kNonFiniteCost), or the cost is already below
 * `cost_tolerance` (kCostTolerance, converged without a step).
 *
 * @param cost [in] The cost at the initial states.
 * @param cost_tolerance [in] StepTolerances::cost_tolerance.
 * @param frozen [in] The engine does not solve this subproblem in this call.
 * @return The initial State: iterations 0, no rejections, outcome kStepInactive.
 */
__device__ inline State Begin(float cost, float cost_tolerance, bool frozen) {
  State state;
  state.cost = cost;
  state.consecutive_rejections = 0;
  state.outcome = kStepInactive;
  state.iterations = 0;
  const bool finite = isfinite(cost);
  state.active = !frozen && finite && cost >= cost_tolerance;
  state.termination =
      state.active || frozen ? kNotDetermined : (finite ? kCostTolerance : kNonFiniteCost);
  return state;
}

/**
 * @brief Applies a step verdict to a subproblem; returns whether the engine takes x ⊞ δ. An
 * inactive subproblem only gets outcome kStepInactive.
 *
 * In this order:
 *   1. a step whose new cost or |δ|² is not finite counts as rejected;
 *   2. with policy.line_search, a finite step that lowers the cost and was shortened or rejected
 *      is taken (kStepLineSearched);
 *   3. a converged step stops the subproblem with decision.convergence, and is taken if it was
 *      not rejected or did not raise the cost (kStepConverged);
 *   4. a rejected step counts towards max_consecutive_rejections (then kMaxRejectedSteps, or
 *      kNonFiniteStep when not finite);
 *   5. any other step is taken (kStepTaken).
 * Then the iteration count grows and max_iterations may stop the subproblem (kMaxIterations).
 * A taken step's new cost becomes state.cost.
 *
 * Call it instead of Decide when the engine judges steps itself (its own acceptance test, a
 * line search); update the damping factor with NextDampingFactor afterwards.
 *
 * @param decision [in] The verdict on the step (ClassifyLmStep, ClassifyGnStep or the engine's).
 * @param new_cost [in] The cost at x ⊞ δ.
 * @param step_norm_squared [in] |δ|².
 * @param shortened [in] The engine's line search shortened this step.
 * @param policy [in] Rejection and iteration limits; line_search enables rule 2.
 * @param state [in,out] The subproblem's state: cost, active, consecutive_rejections, outcome,
 *        termination and iterations are updated.
 * @return Whether the engine takes x ⊞ δ (copies the trial states, and its trial linearization
 *         if it keeps one).
 */
__device__ inline bool Advance(const StepDecision &decision, float new_cost,
                               float step_norm_squared, bool shortened, const Policy &policy,
                               State &state) {
  if (!state.active) {
    state.outcome = kStepInactive;
    return false;
  }
  const bool finite = isfinite(new_cost) && isfinite(step_norm_squared);
  const bool rejected = decision.rejected || !finite;
  bool take = false;
  if (policy.line_search && finite && new_cost < state.cost && (shortened || rejected)) {
    take = true;
    state.consecutive_rejections = 0;
    state.outcome = kStepLineSearched;
  } else if (decision.convergence != kNotConverged && finite) {
    take = !decision.rejected || new_cost <= state.cost;
    state.active = 0;
    state.termination = decision.convergence;
    state.outcome = kStepConverged;
  } else if (rejected) {
    state.consecutive_rejections += 1;
    if (policy.max_consecutive_rejections > 0 &&
        state.consecutive_rejections >= policy.max_consecutive_rejections) {
      state.active = 0;
      state.termination = finite ? kMaxRejectedSteps : kNonFiniteStep;
    }
    state.outcome = kStepRejected;
  } else {
    take = true;
    state.consecutive_rejections = 0;
    state.outcome = kStepTaken;
  }
  if (take) {
    state.cost = new_cost;
  }
  state.iterations += 1;
  if (state.active && policy.max_iterations > 0 && state.iterations >= policy.max_iterations) {
    state.active = 0;
    state.termination = kMaxIterations;
  }
  return take;
}

/** @brief The method whose step Decide judges. */
enum Method : int {
  kLevenbergMarquardt = 0,
  kGaussNewton = 1,
};

/**
 * @brief The whole decision on one subproblem's step: ClassifyLmStep or ClassifyGnStep against
 * state.cost, then Advance (no line search), then, for LM, the next damping factor
 * (NextDampingFactor). The one call an engine needs after each step.
 *
 * An inactive subproblem is left as it is (outcome kStepInactive, returns false).
 *
 * @param method [in] kLevenbergMarquardt or kGaussNewton.
 * @param rule [in] The damping schedule (LM; GN ignores it).
 * @param tolerances [in] Acceptance and convergence thresholds.
 * @param policy [in] Rejection and iteration limits (line_search is ignored).
 * @param step [in] The step's measurements (StepMeasurements).
 * @param damping_factor [in,out] LM: in, λ the step was solved with; out, λ of the next solve.
 *        GN: unused.
 * @param state [in,out] The subproblem's state (see Advance).
 * @return Whether the engine takes x ⊞ δ.
 */
__device__ inline bool Decide(Method method, const DampingRule &rule,
                              const StepTolerances &tolerances, const Policy &policy,
                              const StepMeasurements &step, float &damping_factor, State &state) {
  if (!state.active) {
    state.outcome = kStepInactive;
    return false;
  }
  const StepDecision decision = method == kGaussNewton
                                    ? ClassifyGnStep(state.cost, step, tolerances)
                                    : ClassifyLmStep(state.cost, step, damping_factor, tolerances);
  const Policy no_line_search{policy.max_consecutive_rejections, policy.max_iterations, false};
  const bool take =
      Advance(decision, step.new_cost, step.step_norm_squared, false, no_line_search, state);
  if (method == kLevenbergMarquardt) {
    damping_factor = NextDampingFactor(rule, damping_factor, state.outcome,
                                       state.consecutive_rejections, decision.gain_ratio);
  }
  return take;
}

/**
 * @brief Ends a solve: a subproblem still active ran out of the engine's iteration budget.
 *
 * @param state [in,out] If still active, termination becomes kMaxIterations.
 */
__device__ inline void Finish(State &state) {
  if (state.active) {
    state.termination = kMaxIterations;
  }
}

}  // namespace step
}  // namespace cunlsdx
