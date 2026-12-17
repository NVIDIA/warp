/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file result.cuh
 * @brief Why a solve stopped (Termination) and what one call reports (Result).
 */

#pragma once

namespace cunlsdx {

/** @brief Why a problem stopped. The values are those of cuNLS's TerminationReason. */
enum Termination : int {
  kNotDetermined = 0,               ///< Still iterating (an iteration budget cut the call short).
  kNoFreeStates = 1,                ///< Nothing to optimize.
  kCostTolerance = 2,               ///< Converged: the cost fell below cost_tolerance.
  kStateTolerance = 3,              ///< Converged: |δ|² fell below state_tolerance.
  kRelativeReductionTolerance = 4,  ///< Converged: predicted reduction / cost fell below
                                    ///< relative_reduction_tolerance.
  kNoCostDecrease = 5,              ///< Converged (Gauss-Newton): a step did not lower the cost.
  kMaxIterations = 6,               ///< Not converged: max_num_iterations reached.
  kMaxRejectedSteps = 7,            ///< Not converged: too many steps rejected in a row.
  kInfeasible = 8,                  ///< Augmented Lagrangian: constraints still violated at the
                                    ///< maximum penalty, or after max_outer_iterations.
  kNonFiniteStep = 9,               ///< No finite step: the system stayed singular after the
                                    ///< shifted retries, or the step was not finite (GN; LM
                                    ///< when the last rejected step was not finite).
  kNonFiniteCost = 10,              ///< The cost or a constraint value was NaN or infinite.
};

/** @brief Whether a termination code means converged (2 to 5). */
__host__ __device__ inline bool IsConverged(int termination) {
  return termination >= kCostTolerance && termination <= kNoCostDecrease;
}

/** @brief The outcome of one call for one problem. */
struct Result {
  int termination;       ///< A Termination code; kNotDetermined while the solve continues.
  int iterations;        ///< Steps taken or rejected since the solve started (all calls).
  int outer_iterations;  ///< Augmented Lagrangian: multiplier updates so far; else 0.
  float initial_cost;    ///< Cost at the start of this call.
  float final_cost;      ///< Cost at the end of this call.
  float max_violation;   ///< Augmented Lagrangian: largest constraint violation; else 0.
};

}  // namespace cunlsdx
