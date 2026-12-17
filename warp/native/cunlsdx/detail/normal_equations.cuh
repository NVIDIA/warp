/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file normal_equations.cuh
 * @brief The dense normal equations of one problem: H = JᵀJ and g = Jᵀr (formed from the dense
 * Jacobian, or already accumulated), the damped solve for the step δ, and the quadratic model's
 * predicted cost reduction. H is symmetric and stored packed (workspace.cuh).
 */

#pragma once

#include "cunlsdx/detail/block.cuh"
#include "cunlsdx/detail/workspace.cuh"

namespace cunlsdx {
namespace detail {

template <class Shape, class Group, class Linear>
struct NormalEquations {
  static constexpr int n = Shape::tangent;
  static constexpr int rows = Shape::rows;
  using Space = Workspace<Shape, Group>;

  /** @brief kDense: ws.hessian = JᵀJ and ws.gradient = Jᵀr from the last linearization. */
  static __device__ void Form(Space& ws) {
    static_assert(!Space::accumulate, "NormalEquations::Form: kAccumulate builds H directly");
    const float* J = ws.jacobian;
    Group::ForEach(n * n, [&](int index) {
      const int i = index / n;
      const int k = index % n;
      if (k > i) {
        return;  // the lower triangle only: H is stored packed
      }
      float sum = 0.f;
      for (int r = 0; r < rows; ++r) {
        sum += J[r * n + i] * J[r * n + k];
      }
      ws.hessian[PackedIndex(i, k)] = sum;
    });
    Group::ForEach(n, [&](int i) {
      float sum = 0.f;
      for (int r = 0; r < rows; ++r) {
        sum += J[r * n + i] * ws.residuals[r];
      }
      ws.gradient[i] = sum;
    });
    Group::Sync();
  }

  /** @brief The largest diagonal entry of H (for scale-aware regularization). */
  static __device__ float MaxDiagonal(Space& ws) {
    float largest = 0.f;
    Group::ForEach(n, [&](int i) { largest = fmaxf(largest, ws.H(i, i)); });
    return Group::Max(largest, ws.reduce);
  }

  /** @brief |g|² of `gradient` over the coordinates not held at a bound. */
  static __device__ float GradientNormSquared(const float* gradient, Space& ws) {
    float sum = 0.f;
    Group::ForEach(n, [&](int i) {
      if (ws.held[i] == 0.f) {
        sum += gradient[i] * gradient[i];
      }
    });
    return Group::Sum(sum, ws.reduce);
  }

  /**
   * @brief |g|² at the trial point just linearized (free coordinates), while ws.gradient still
   * holds the current point's: kAccumulate has it in ws.trial_gradient, kDense computes Jᵀr from
   * the trial J and r without storing it.
   */
  static __device__ float TrialGradientNormSquared(Space& ws) {
    if constexpr (Space::accumulate) {
      return GradientNormSquared(ws.trial_gradient, ws);
    } else {
      float sum = 0.f;
      Group::ForEach(n, [&](int i) {
        if (ws.held[i] != 0.f) {
          return;
        }
        float g = 0.f;
        for (int r = 0; r < rows; ++r) {
          g += ws.jacobian[r * n + i] * ws.residuals[r];
        }
        sum += g * g;
      });
      return Group::Sum(sum, ws.reduce);
    }
  }

  /**
   * @brief Solves (H + diag(damping(i, H_ii))) δ = -g into ws.step, with the step of held
   * coordinates prescribed (δ_i = ws.fixed[i]): their rows and columns become the identity and
   * their coupling moves to the right-hand side of the free coordinates. Collective.
   *
   * @return False if the damped system is not positive definite or δ is not finite.
   */
  template <class Damping>
  static __device__ bool SolveDamped(const Linear& linear, Damping&& damping, Space& ws) {
    Group::ForEach(n * n, [&](int index) {
      const int i = index / n;
      const int k = index % n;
      const bool held = ws.held[i] != 0.f || ws.held[k] != 0.f;
      const float h = ws.H(i, k);
      float a = held ? 0.f : h;
      if (i == k) {
        a = held ? 1.f : a + damping(i, h);
      }
      ws.system[index] = a;
    });
    Group::ForEach(n, [&](int i) {
      if (ws.held[i] != 0.f) {
        ws.step[i] = ws.fixed[i];
        return;
      }
      float rhs = -ws.gradient[i];
      for (int k = 0; k < n; ++k) {
        rhs -= ws.held[k] * ws.H(i, k) * ws.fixed[k];
      }
      ws.step[i] = rhs;
    });
    Group::Sync();
    if (!linear.template Factorize<n, Group>(ws.system)) {
      return false;
    }
    linear.template Solve<n, Group>(ws.system, ws.step);
    bool finite = true;
    Group::ForEach(n, [&](int i) { finite = finite && isfinite(ws.step[i]); });
    return Group::All(finite);
  }

  /** @brief The model's predicted reduction -gᵀδ - ½δᵀHδ, and |δ|². */
  struct Model {
    float predicted_reduction;
    float step_norm_squared;
  };

  static __device__ Model Predict(Space& ws) {
    float linear = 0.f;
    float quadratic = 0.f;
    float norm = 0.f;
    Group::ForEach(n, [&](int i) {
      float h_delta = 0.f;
      for (int k = 0; k < n; ++k) {
        h_delta += ws.H(i, k) * ws.step[k];
      }
      linear += ws.gradient[i] * ws.step[i];
      quadratic += ws.step[i] * h_delta;
      norm += ws.step[i] * ws.step[i];
    });
    const float g_delta = Group::Sum(linear, ws.reduce);
    const float delta_h_delta = Group::Sum(quadratic, ws.reduce);
    const float step_norm_squared = Group::Sum(norm, ws.reduce);
    return {-g_delta - 0.5f * delta_h_delta, step_norm_squared};
  }
};

}  // namespace detail
}  // namespace cunlsdx
