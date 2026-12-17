/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file iteration.cuh
 * @brief The mechanics of one damped least-squares step, shared by GaussNewton and
 * LevenbergMarquardt: load and linearize, solve the damped normal equations for δ (respecting box
 * bounds), evaluate the trial point x ⊞ δ, take it or not, store. No policy lives here: how much
 * to damp, whether to take a step and when to stop are the minimizers' own (gauss_newton.cuh,
 * levenberg_marquardt.cuh).
 */

#pragma once

#include "cunlsdx/config.cuh"
#include "cunlsdx/detail/box_bounds.cuh"
#include "cunlsdx/detail/evaluation.cuh"
#include "cunlsdx/detail/normal_equations.cuh"
#include "cunlsdx/detail/workspace.cuh"

namespace cunlsdx {
namespace detail {

/**
 * @brief Below this fraction of the cost, a float32 cost difference is rounding noise (residuals
 * carry a relative error of a few ulps). Steps that small are judged by the gradient instead.
 */
constexpr float kCostResolution = 2e-6f;

/** @brief What one step δ achieved, for the minimizer to judge. */
struct StepMeasurements {
  bool solved;                      ///< The damped system was factored and δ is finite.
  float cost;                       ///< Cost at x.
  float new_cost;                   ///< Cost at x ⊞ δ.
  float cost_reduction;             ///< Σ (cost - new cost) instance by instance.
  float predicted_reduction;        ///< -gᵀδ - ½δᵀHδ.
  float step_norm_squared;          ///< |δ|².
  float gradient_norm_squared;      ///< |g|² at x (free coordinates).
  float new_gradient_norm_squared;  ///< |g|² at x ⊞ δ (free coordinates).

  /** @brief The step and everything measured at x ⊞ δ are finite. */
  __device__ bool finite() const {
    return solved && isfinite(new_cost) && isfinite(step_norm_squared) &&
           isfinite(predicted_reduction);
  }

  /** @brief Too small for the cost to judge: compare gradients instead. */
  __device__ bool below_cost_resolution() const {
    return predicted_reduction < kCostResolution * cost;
  }

  /** @brief The float32-robust test of a decrease: the cost, or below its resolution the
   * gradient. */
  __device__ bool decreased() const {
    return below_cost_resolution() ? new_gradient_norm_squared < gradient_norm_squared
                                   : cost_reduction > 0.f;
  }
};

template <class Shape, class Group, class Linear>
class Iteration {
 public:
  using Space = Workspace<Shape, Group>;
  static constexpr int scratch_bytes = Space::bytes;

  __device__ Iteration(void* scratch, Linear linear) : ws_(scratch), linear_(linear) {}

  /** @brief Loads the states of `problem` and linearizes there; returns the cost. */
  template <class Evaluator>
  __device__ float Begin(const Evaluator& evaluator, int problem) {
    Eval::Load(evaluator, problem, ws_);
    Bounds::Release(ws_);
    const float cost = Eval::Linearize(evaluator, problem, ws_.x, ws_.item_cost, nullptr,
                                       ws_.hessian, ws_.gradient, ws_)
                           .cost;
    if constexpr (!Space::accumulate) {
      Normal::Form(ws_);
    }
    return cost;
  }

  /** @brief The largest diagonal entry of H at the current point. */
  __device__ float MaxDiagonal() { return Normal::MaxDiagonal(ws_); }

  /**
   * @brief Solves (H + diag(damping(i, H_ii))) δ = -g, with box bounds held and δ clamped, and
   * linearizes at x ⊞ δ. The current point is unchanged until Accept.
   */
  template <class Evaluator, class Damping>
  __device__ StepMeasurements Try(const Evaluator& evaluator, int problem, float cost,
                                  Damping&& damping) {
    StepMeasurements m{};
    m.cost = cost;
    if constexpr (Shape::bounded) {
      Bounds::HoldActive(evaluator, problem, ws_);
    }
    m.gradient_norm_squared = Normal::GradientNormSquared(ws_.gradient, ws_);
    m.solved = Normal::SolveDamped(linear_, damping, ws_);
    if constexpr (Shape::bounded) {
      for (int k = 0; k < kBoundRefinements && m.solved && Bounds::HoldCrossings(ws_); ++k) {
        m.solved = Normal::SolveDamped(linear_, damping, ws_);
      }
      if (m.solved) {
        Bounds::Clamp(ws_);
      }
    }
    m.new_cost = Infinity();
    if (m.solved) {
      const auto model = Normal::Predict(ws_);
      m.predicted_reduction = model.predicted_reduction;
      m.step_norm_squared = model.step_norm_squared;
      Eval::MoveToTrial(evaluator, ws_);
      const Evaluated trial =
          Eval::Linearize(evaluator, problem, ws_.trial_x, ws_.trial_item_cost, ws_.item_cost,
                          ws_.trial_hessian, ws_.trial_gradient, ws_);
      m.new_cost = trial.cost;
      m.cost_reduction = trial.cost_reduction;
      m.new_gradient_norm_squared = Normal::TrialGradientNormSquared(ws_);
    }
    return m;
  }

  /** @brief Makes the trial point of the last Try the current point, with its H and g. */
  __device__ void Accept() {
    ws_.AcceptTrial();
    if constexpr (!Space::accumulate) {
      Normal::Form(ws_);
    }
  }

  /** @brief Stores the current point into the states of `problem`. */
  template <class Evaluator>
  __device__ void End(const Evaluator& evaluator, int problem) {
    Eval::Store(evaluator, problem, ws_);
  }

  /** @brief The current point, in scratch memory (storage floats of all states). */
  __device__ const float* states() const { return ws_.x; }

 private:
  using Normal = NormalEquations<Shape, Group, Linear>;
  using Bounds = BoxBounds<Shape, Group>;
  using Eval = Evaluation<Shape, Group>;

  /** @brief Re-solves with bound crossings held at most this many times per step. */
  static constexpr int kBoundRefinements = 3;

  Space ws_;
  Linear linear_;
};

/** @brief Checks at compile time that an evaluator answers for the minimizer's Shape. */
template <class Shape, class Evaluator>
__device__ constexpr void CheckEvaluatorShape() {
  using E = typename Evaluator::Shape;
  static_assert(E::tangent == Shape::tangent && E::ambient == Shape::ambient &&
                    E::rows == Shape::rows && E::states == Shape::states &&
                    E::factors == Shape::factors && E::bounded == Shape::bounded &&
                    E::max_rows == Shape::max_rows && E::max_columns == Shape::max_columns &&
                    E::storage == Shape::storage,
                "minimize: the evaluator's Shape differs from the minimizer's Shape");
}

}  // namespace detail
}  // namespace cunlsdx
