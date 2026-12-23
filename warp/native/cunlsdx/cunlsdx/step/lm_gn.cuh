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
 * @file lm_gn.cuh
 * @brief The rules of one Levenberg-Marquardt (LM) or Gauss-Newton (GN) step of one subproblem:
 * the damping of the normal equations, how the damping factor changes after a step, and whether
 * a step is taken and whether the subproblem has converged. Device code only: compiles with
 * NVRTC.
 *
 * One LM iteration of a subproblem with normal equations H δ = -g (cunlsdx/normal/assembly.cuh):
 *   1. add DiagonalDampingTerm(H_ii, λ, rule.min_diagonal) to every diagonal entry H_ii;
 *   2. solve (H + λ D) δ = -g with any linear solver (the caller's choice);
 *   3. evaluate the cost at x ⊞ δ (cunlsdx/manifold/plus.cuh) and fill a StepMeasurements;
 *   4. ClassifyLmStep: take x ⊞ δ unless the decision is `rejected`;
 *   5. λ = NextDampingFactor(rule, λ, outcome, consecutive_rejections, gain_ratio).
 * cunlsdx/step/control.cuh runs steps 4 and 5 for a whole solve (Begin, Decide, Finish).
 *
 * Terms used below: the cost is ½ Σ ρ(|r|²) over the subproblem's residual blocks (ρ(s) = s
 * without a robust loss); H = Σ JᵀJ and g = Σ Jᵀr are undamped; D = diag(H); λ is the damping
 * factor.
 */

#pragma once

namespace cunlsdx {
namespace step {

/** @brief What step control did with a subproblem's last step (stored in State::outcome). */
enum StepOutcome : int {
  kStepInactive = 0,      ///< The subproblem was not iterating (converged, frozen or stopped).
  kStepTaken = 1,         ///< The step passed the method's test and was taken.
  kStepLineSearched = 2,  ///< Taken because the engine's line search lowered the cost.
  kStepRejected = 3,      ///< The step was rejected; the states stay as they were.
  kStepConverged = 4,  ///< The subproblem converged (the step is taken if the cost did not rise).
};

/**
 * @brief Why a subproblem converged (StepDecision::convergence). The values are shared with
 * Termination (control.cuh), which never uses 2 to 5 for anything else.
 */
enum Convergence : int {
  kNotConverged = 0,                ///< Keep iterating.
  kCostTolerance = 2,               ///< The new cost fell below StepTolerances::cost_tolerance.
  kStateTolerance = 3,              ///< |δ|² fell below StepTolerances::state_tolerance.
  kRelativeReductionTolerance = 4,  ///< LM: predicted reduction / cost fell below
                                    ///< StepTolerances::relative_reduction_tolerance.
  kNoCostDecrease = 5,              ///< GN: a full step did not lower the cost.
};

/**
 * @brief The Levenberg-Marquardt damping schedule: the first damping factor λ, its bounds, and
 * how it grows after rejected steps and shrinks after good ones (NextDampingFactor). Typical
 * values: {1e-4, 1e-10, 1e10, 2, 1/3, 0.25, 1e-6}.
 */
struct DampingRule {
  float initial_damping_factor;  ///< λ of the first solve (>= 0).
  float min_damping_factor;      ///< λ never falls below this after a good step (> 0).
  float max_damping_factor;      ///< λ never rises above this.
  float increase_factor;         ///< After the k-th rejection in a row, λ is multiplied by
                                 ///< increase_factor · 2^(k-1) (> 1).
  float decrease_factor;         ///< After a good step, λ is multiplied by this (in (0, 1]).
  float decrease_threshold;      ///< A taken step is good when its gain ratio exceeds this.
  float min_diagonal;            ///< Floor of H_ii in the damping term, so unknowns the
                                 ///< residuals do not observe (H_ii ≈ 0) are still damped.
};

/**
 * @brief The term λ · max(H_ii, min_diagonal) that LM adds to diagonal entry H_ii of the normal
 * equations before the solve: (H + λ D) δ = -g with D = diag(H), floored.
 *
 * Call it once per row before the solve, from any thread mapping. Keep the undamped H: the step
 * measurements (StepMeasurements::step_curvature, step_diagonal_curvature) are taken with it.
 *
 * @param undamped_diagonal [in] H_ii before damping (the diagonal entry of Σ JᵀJ, >= 0).
 * @param damping_factor [in] λ of this solve (>= 0).
 * @param min_diagonal [in] Floor of H_ii in the term (DampingRule::min_diagonal).
 * @return The value to add to H_ii.
 */
__device__ inline float DiagonalDampingTerm(float undamped_diagonal, float damping_factor,
                                            float min_diagonal) {
  return damping_factor * fmaxf(undamped_diagonal, min_diagonal);
}

/**
 * @brief The damping factor λ of the next solve, from what happened to the last step.
 *
 * - Rejected for the k-th time in a row: max(λ, min_damping_factor) · increase_factor · 2^(k-1)
 *   (Nielsen's escalation; the floor lets an initial λ of 0 grow), at most max_damping_factor.
 * - Taken with gain_ratio > decrease_threshold: λ · decrease_factor, kept within
 *   [min_damping_factor, max_damping_factor].
 * - Otherwise (a weak taken step, a line-search step, an inactive subproblem): λ unchanged.
 * The first solve uses rule.initial_damping_factor instead. Decide calls this for you.
 *
 * @param rule [in] The damping schedule.
 * @param damping_factor [in] λ the last step was solved with.
 * @param outcome [in] The last step's StepOutcome (State::outcome after Advance).
 * @param consecutive_rejections [in] Rejections in a row including this one
 *        (State::consecutive_rejections after Advance); read only for a rejected step.
 * @param gain_ratio [in] The last step's StepDecision::gain_ratio.
 * @return λ for the next solve.
 */
__device__ inline float NextDampingFactor(const DampingRule &rule, float damping_factor,
                                          int outcome, int consecutive_rejections,
                                          float gain_ratio) {
  if (outcome == kStepRejected) {
    const float doublings = ldexpf(1.f, min(consecutive_rejections - 1, 30));
    return fminf(fmaxf(damping_factor, rule.min_damping_factor) * rule.increase_factor * doublings,
                 rule.max_damping_factor);
  }
  if (outcome == kStepTaken && gain_ratio > rule.decrease_threshold) {
    return fminf(fmaxf(damping_factor * rule.decrease_factor, rule.min_damping_factor),
                 rule.max_damping_factor);
  }
  return damping_factor;
}

/**
 * @brief When a step is taken and when a subproblem has converged. Typical values:
 * {1e-12, 1e-10, 1e-8, 1e-3}.
 */
struct StepTolerances {
  float state_tolerance;               ///< Converged once |δ|² is below this.
  float cost_tolerance;                ///< Converged once the new cost is below this.
  float relative_reduction_tolerance;  ///< LM: converged once the predicted reduction divided
                                       ///< by the cost is below this.
  float min_gain_ratio;                ///< LM: a step is taken iff its gain ratio is at least
                                       ///< this (typically 1e-3 to 0.25).
};

/**
 * @brief What the engine measures of a step δ solved at x, and at the trial states x ⊞ δ. The
 * classic tests (ClassifyLmStepByCost, ClassifyGnStepByCost) read only new_cost,
 * step_norm_squared and the two curvatures. Fields keep this order: engines initialize the
 * struct positionally.
 */
struct StepMeasurements {
  float new_cost;           ///< Cost at x ⊞ δ.
  float actual_reduction;   ///< cost - new_cost, summed residual block by block:
                            ///< Σ ½ (r_old - r_new)·(r_old + r_new), or ½ (ρ_old - ρ_new)
                            ///< for a robust block. Exact where residuals do not change,
                            ///< unlike the float32 difference of two costs.
  float step_norm_squared;  ///< |δ|².
  float step_diagonal_curvature;    ///< δᵀDδ with the undamped D = diag(H) (LM; the sum of
                                    ///< normal::StepCurvatureRow(...).diagonal_curvature).
  float step_curvature;             ///< δᵀHδ with the undamped H (LM; the sum of
                                    ///< normal::StepCurvatureRow(...).curvature).
  float gradient_norm_squared;      ///< |g|² at x, components held at a bound left out.
  float new_gradient_norm_squared;  ///< |g|² at x ⊞ δ, likewise.
};

/** @brief The verdict on one step, from a Classify* function (or the engine's own test). */
struct StepDecision {
  float gain_ratio;  ///< LM: actual / predicted cost reduction (1 is a perfect model).
                     ///< GN: new cost / cost.
  bool rejected;     ///< The step is rejected: keep the old states.
  int convergence;   ///< A Convergence code; kNotConverged: keep iterating.
};

/**
 * @brief The fraction of the cost below which a float32 cost difference is rounding noise:
 * residuals carry a relative error of a few ulps, so cost - new_cost is uncertain by about
 * kCostResolution · cost.
 */
constexpr float kCostResolution = 2e-6f;

/**
 * @brief The LM verdict on a step δ that solved (H + λ D) δ = -g, robust to float32 rounding.
 * The recommended LM test (Decide uses it).
 *
 * The model predicts the reduction ½ δᵀHδ + λ δᵀDδ; gain_ratio = actual_reduction / predicted,
 * and the step is taken iff gain_ratio >= min_gain_ratio. Two float32 effects would stop a plain
 * cost comparison short of the optimum once part of the cost is irreducible (a target out of
 * reach, a state at a bound, a constraint balancing the objective), so:
 *   - the actual reduction is the engine's residual-by-residual sum (StepMeasurements), not
 *     cost - new_cost;
 *   - where the predicted reduction is below kCostResolution · cost, the cost cannot judge the
 *     step, the gradient can: the step is taken iff it lowers |g|² (gain ratio 1, else 0).
 * A step whose predicted reduction is not positive, or whose new cost is not finite, is
 * rejected. Convergence, checked in this order: step_norm_squared < state_tolerance
 * (kStateTolerance), predicted / cost < relative_reduction_tolerance
 * (kRelativeReductionTolerance), new_cost < cost_tolerance (kCostTolerance).
 *
 * @param cost [in] The cost at x (State::cost), > 0.
 * @param step [in] The step's measurements; every field is read.
 * @param damping_factor [in] λ the step was solved with.
 * @param tolerances [in] Acceptance and convergence thresholds.
 * @return The verdict: gain ratio, rejected, convergence code.
 */
__device__ inline StepDecision ClassifyLmStep(float cost, const StepMeasurements &step,
                                              float damping_factor,
                                              const StepTolerances &tolerances) {
  const float predicted_reduction =
      0.5f * step.step_curvature + damping_factor * step.step_diagonal_curvature;
  const bool descent = predicted_reduction > 0.f;
  const bool resolved = predicted_reduction > kCostResolution * fabsf(cost);
  float gain_ratio;
  if (!descent) {
    gain_ratio = 0.f;  // the model predicts no decrease: more damping follows
  } else if (resolved) {
    gain_ratio = step.actual_reduction / predicted_reduction;
  } else {
    gain_ratio = step.new_gradient_norm_squared < step.gradient_norm_squared ? 1.f : 0.f;
  }
  int convergence = kNotConverged;
  if (step.step_norm_squared < tolerances.state_tolerance) {
    convergence = kStateTolerance;
  } else if (descent && predicted_reduction / cost < tolerances.relative_reduction_tolerance) {
    convergence = kRelativeReductionTolerance;
  } else if (step.new_cost < tolerances.cost_tolerance) {
    convergence = kCostTolerance;
  }
  const bool rejected =
      !isfinite(step.new_cost) || !descent || !(gain_ratio >= tolerances.min_gain_ratio);
  return {gain_ratio, rejected, convergence};
}

/**
 * @brief The GN verdict on a full step, robust to float32 rounding (see ClassifyLmStep). The
 * recommended GN test (Decide uses it).
 *
 * The step is taken iff actual_reduction > 0, or, where |actual_reduction| is below
 * kCostResolution · cost, iff it lowers |g|². A non-finite new cost rejects. Convergence, in this
 * order: step_norm_squared < state_tolerance (kStateTolerance), new_cost < cost_tolerance
 * (kCostTolerance), the step not taken (kNoCostDecrease).
 *
 * @param cost [in] The cost at x (State::cost), > 0.
 * @param step [in] The step's measurements: new_cost, actual_reduction, step_norm_squared and
 *        both gradient norms are read (the curvatures are not).
 * @param tolerances [in] state_tolerance and cost_tolerance are read.
 * @return The verdict; gain_ratio is new_cost / cost.
 */
__device__ inline StepDecision ClassifyGnStep(float cost, const StepMeasurements &step,
                                              const StepTolerances &tolerances) {
  const bool resolved = fabsf(step.actual_reduction) > kCostResolution * fabsf(cost);
  const bool lowered = isfinite(step.new_cost) &&
                       (resolved ? step.actual_reduction > 0.f
                                 : step.new_gradient_norm_squared < step.gradient_norm_squared);
  int convergence = kNotConverged;
  if (step.step_norm_squared < tolerances.state_tolerance) {
    convergence = kStateTolerance;
  } else if (step.new_cost < tolerances.cost_tolerance) {
    convergence = kCostTolerance;
  } else if (!lowered) {
    convergence = kNoCostDecrease;
  }
  return {step.new_cost / cost, !lowered, convergence};
}

/**
 * @brief The classic LM verdict from the two costs alone: gain_ratio = (1 - new_cost / cost) /
 * (predicted reduction / cost), taken iff gain_ratio >= min_gain_ratio.
 *
 * Cannot judge steps whose reduction is below about 1e-7 of the cost (float32): prefer
 * ClassifyLmStep for solves that must converge tightly. A non-finite cost gives a NaN gain ratio,
 * which rejects. Convergence as in ClassifyLmStep.
 *
 * @param cost [in] The cost at x, > 0.
 * @param step [in] The step's measurements: new_cost, step_norm_squared, step_curvature and
 *        step_diagonal_curvature are read.
 * @param damping_factor [in] λ the step was solved with.
 * @param tolerances [in] Acceptance and convergence thresholds.
 * @return The verdict.
 */
__device__ inline StepDecision ClassifyLmStepByCost(float cost, const StepMeasurements &step,
                                                    float damping_factor,
                                                    const StepTolerances &tolerances) {
  const float predicted =
      (0.5f * step.step_curvature + damping_factor * step.step_diagonal_curvature) / cost;
  const float gain_ratio = (1.f - step.new_cost / cost) / predicted;
  int convergence = kNotConverged;
  if (step.step_norm_squared < tolerances.state_tolerance) {
    convergence = kStateTolerance;
  } else if (predicted < tolerances.relative_reduction_tolerance) {
    convergence = kRelativeReductionTolerance;
  } else if (step.new_cost < tolerances.cost_tolerance) {
    convergence = kCostTolerance;
  }
  return {gain_ratio, !(gain_ratio >= tolerances.min_gain_ratio), convergence};
}

/**
 * @brief The classic GN verdict from the two costs alone: taken iff new_cost < cost (a NaN cost
 * rejects). Convergence as in ClassifyGnStep.
 *
 * @param cost [in] The cost at x, > 0.
 * @param step [in] The step's measurements: new_cost and step_norm_squared are read.
 * @param tolerances [in] state_tolerance and cost_tolerance are read.
 * @return The verdict; gain_ratio is new_cost / cost.
 */
__device__ inline StepDecision ClassifyGnStepByCost(float cost, const StepMeasurements &step,
                                                    const StepTolerances &tolerances) {
  const float gain_ratio = step.new_cost / cost;
  const bool lowered = gain_ratio < 1.f;
  int convergence = kNotConverged;
  if (step.step_norm_squared < tolerances.state_tolerance) {
    convergence = kStateTolerance;
  } else if (step.new_cost < tolerances.cost_tolerance) {
    convergence = kCostTolerance;
  } else if (!lowered) {
    convergence = kNoCostDecrease;
  }
  return {gain_ratio, !lowered, convergence};
}

}  // namespace step
}  // namespace cunlsdx
