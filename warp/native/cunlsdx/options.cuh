/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file options.cuh
 * @brief Run-time options of the three minimizers. Plain structs: they can live in device memory
 * and be edited between calls (also between CUDA graph replays).
 */

#pragma once

namespace cunlsdx {

/** @brief Gauss-Newton: solve (H + εI) δ = -g, take the step iff the cost decreases. */
struct GaussNewtonOptions {
  int max_num_iterations = 50;     ///< Steps per solve, across continued calls.
  float state_tolerance = 1e-10f;  ///< Converged once |δ|² is below this.
  float cost_tolerance = 1e-10f;   ///< Converged once the cost is below this.
  float regularization = 1e-6f;    ///< ε = regularization · max diag(H), keeps H factorable
                                   ///< (smaller values vanish in float32 rounding).
};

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

/**
 * @brief Augmented Lagrangian with Levenberg-Marquardt inner solves.
 *
 * Equality constraints c = 0 and inequality constraints c <= 0 become residuals √ρ(c + λ/ρ) and
 * √ρ·max(0, c + μ/ρ). After each inner solve the multipliers are updated with the penalty the
 * solve used, then the penalty of every constraint residual whose violation did not fall below
 * violation_decrease times its previous violation grows.
 */
struct AugmentedLagrangianOptions {
  LevenbergMarquardtOptions lm;        ///< Options of every inner solve.
  int max_outer_iterations = 20;       ///< Multiplier updates per solve.
  float constraint_tolerance = 1e-4f;  ///< Feasible once every violation is below this.
  float initial_penalty = 10.f;        ///< ρ of a fresh solve, per constraint residual.
  float penalty_growth = 10.f;         ///< Growth of ρ for residuals that do not improve enough.
  float max_penalty = 1e8f;            ///< Upper bound of ρ.
  float violation_decrease = 0.25f;    ///< Required violation decrease per outer iteration.
};

}  // namespace cunlsdx
