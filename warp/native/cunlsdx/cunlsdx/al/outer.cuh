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
 * @file outer.cuh
 * @brief Augmented Lagrangian (AL): the outer step after each inner solve, per constraint row
 * and per constraint group. Device code only: compiles with NVRTC.
 *
 * A constraint row has a value c(x) and is an equality (c = 0) or an inequality (c <= 0). Each
 * row has a multiplier λ; each constraint group (rows sharing one penalty, e.g. one factor
 * batch per subproblem) has a penalty ρ. After an inner solve, in two passes:
 *
 *   1. UpdateRow, a thread per row: the row's violation, and its multiplier λ + ρ c with the
 *      penalty the inner solve used. The engine reduces the violations to a max per subproblem
 *      and group (they are non-negative: an integer atomicMax on the float bits works).
 *   2. UpdateGroup, a thread per subproblem and group: the penalty grows if the group's
 *      violation did not shrink enough; the violation is kept for the next outer step.
 *
 * Pass 2 needs pass 1's violations, so the multipliers are always updated before the penalty
 * grows. That order matters: λ + ρ c(x) estimates the multiplier at the inner solve's optimum
 * only with the ρ that solve used. With a penalty grown in between (β ρ) the update overshoots
 * by about (β - 1) ρ c, the violation flips sign and grows back, and the multipliers end as noise
 * (seen with β = 4 at a 1e-5 tolerance in float32).
 *
 * The rest is the engine's policy: when to stop (all groups at most `tolerance` after a
 * converged inner solve), giving up on a stalled group, outer and inner iteration budgets, warm
 * starts. The inner solve's residuals come from al/residual.cuh.
 */

#pragma once

namespace cunlsdx {
namespace al {

/**
 * @brief The violation of one constraint row: how far its value is from feasible.
 *
 * |c| for an equality, max(c, 0) for an inequality, +inf for a NaN c (a failed evaluation never
 * counts as satisfied). An inequality at c = -inf is satisfied: the row of an unbounded side of
 * a box bound (factor/bound.cuh).
 *
 * @param constraint_value [in] c at the current states.
 * @param is_inequality [in] The row is c <= 0 (else c = 0).
 * @return The violation, >= 0 (or +inf).
 */
__device__ inline float RowViolation(float constraint_value, bool is_inequality) {
  if (isnan(constraint_value)) {
    return __int_as_float(0x7f800000);  // +inf (NVRTC: no INFINITY)
  }
  return is_inequality ? fmaxf(constraint_value, 0.f) : fabsf(constraint_value);
}

/**
 * @brief The first-order multiplier update λ + ρ c of one constraint row after an inner solve,
 * kept non-negative for an inequality.
 *
 * @param multiplier [in] λ the inner solve used.
 * @param penalty [in] ρ the inner solve used (not one grown since: see the file comment).
 * @param constraint_value [in] c at the inner solve's result.
 * @param is_inequality [in] The row is c <= 0 (else c = 0).
 * @return λ for the next inner solve.
 */
__device__ inline float NextMultiplier(float multiplier, float penalty, float constraint_value,
                                       bool is_inequality) {
  const float updated = multiplier + penalty * constraint_value;
  return is_inequality ? fmaxf(updated, 0.f) : updated;
}

/**
 * @brief How the penalty ρ of a constraint group grows between outer steps (NextPenalty).
 * Typical values: {0.25, 10, 1e8, 0.9}.
 */
struct PenaltyRule {
  float sufficient_decrease;  ///< The violation must fall to at most this · the previous one,
                              ///< else ρ grows (in (0, 1)).
  float growth_factor;        ///< ρ is multiplied by this when it grows (> 1).
  float max_penalty;          ///< ρ never exceeds this.
  float stagnation_ratio;     ///< A violation above this · the previous one is stagnating
                              ///< (in (sufficient_decrease, 1]).
};

/**
 * @brief The penalty ρ of one constraint group for the next inner solve.
 *
 * ρ grows by growth_factor (up to max_penalty) when the group is infeasible (violation >
 * tolerance) and its violation did not fall to sufficient_decrease · previous_violation. After an
 * inner solve cut off by its iteration cap, only a stagnating violation grows ρ: a violation
 * still falling is limited by the solve, not by ρ, and a larger ρ would only worsen the
 * conditioning. A group that stagnates at max_penalty sets `stalled`.
 *
 * @param rule [in] The growth rule.
 * @param violation [in] The group's violation after this inner solve (max over its rows).
 * @param previous_violation [in] The group's violation after the previous outer step (+inf at
 *        the first).
 * @param penalty [in] ρ the inner solve used.
 * @param tolerance [in] The group is feasible at a violation of at most this.
 * @param inner_solve_capped [in] The inner solve stopped at its iteration cap.
 * @param stalled [in,out] Set to true when the group stagnates at max_penalty; never cleared, so
 *        one flag can collect all of a subproblem's groups.
 * @return ρ for the next inner solve.
 */
__device__ inline float NextPenalty(const PenaltyRule &rule, float violation,
                                    float previous_violation, float penalty, float tolerance,
                                    bool inner_solve_capped, bool &stalled) {
  const bool insufficient = !(violation <= rule.sufficient_decrease * previous_violation);
  const bool stagnating = !(violation <= rule.stagnation_ratio * previous_violation);
  if (violation > tolerance && insufficient && (!inner_solve_capped || stagnating)) {
    if (penalty >= rule.max_penalty) {
      stalled = stalled || stagnating;
    } else {
      penalty = fminf(penalty * rule.growth_factor, rule.max_penalty);
    }
  }
  return penalty;
}

/**
 * @brief Outer step, pass 1, for one constraint row (a thread per row): the row's violation, and
 * its multiplier for the next inner solve.
 *
 * A row whose value or updated multiplier is not finite keeps its multiplier. Reduce the
 * returned violations to a max per subproblem and group (they are non-negative: an integer
 * atomicMax on the float bits works), then run UpdateGroup.
 *
 * @param constraint_value [in] c at the inner solve's result.
 * @param is_inequality [in] The row is c <= 0 (else c = 0).
 * @param penalty [in] ρ the inner solve used (not one grown since).
 * @param update_multiplier [in] Update the multiplier. Pass false for a subproblem that did not
 *        take part in the inner solve, or whose solve failed: its multipliers stay.
 * @param multiplier [in,out] λ: in, the one the inner solve used; out, NextMultiplier(...).
 * @return The row's violation (RowViolation).
 */
__device__ inline float UpdateRow(float constraint_value, bool is_inequality, float penalty,
                                  bool update_multiplier, float &multiplier) {
  if (update_multiplier && isfinite(constraint_value)) {
    const float updated = NextMultiplier(multiplier, penalty, constraint_value, is_inequality);
    if (isfinite(updated)) {
      multiplier = updated;
    }
  }
  return RowViolation(constraint_value, is_inequality);
}

/**
 * @brief Outer step, pass 2, for one constraint group of one subproblem (a thread per
 * subproblem and group, after pass 1): the penalty for the next inner solve, and the violation
 * remembered for the next outer step.
 *
 * @param rule [in] The penalty growth rule.
 * @param violation [in] The group's violation: the max of its rows' UpdateRow results.
 * @param tolerance [in] The group is feasible at a violation of at most this.
 * @param inner_solve_capped [in] The inner solve stopped at its iteration cap.
 * @param previous_violation [in,out] In: the violation after the previous outer step (+inf at
 *        the first). Out: `violation`.
 * @param penalty [in,out] In: ρ the inner solve used. Out: ρ of the next inner solve.
 * @param stalled [in,out] Set when the group stagnates at max_penalty (never cleared here).
 */
__device__ inline void UpdateGroup(const PenaltyRule &rule, float violation, float tolerance,
                                   bool inner_solve_capped, float &previous_violation,
                                   float &penalty, bool &stalled) {
  penalty = NextPenalty(rule, violation, previous_violation, penalty, tolerance, inner_solve_capped,
                        stalled);
  previous_violation = violation;
}

}  // namespace al
}  // namespace cunlsdx
