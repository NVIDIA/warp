/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file normal_equations.cuh
 * @brief The dense normal equations of one problem: H = JᵀJ and g = Jᵀr (formed from the dense
 * Jacobian, or already accumulated), the damped solve for the step δ, and the quadratic model's
 * predicted cost reduction. H is symmetric and stored packed (workspace.cuh).
 *
 * The damped solve is robust to singular and near-singular systems (rank deficiency, gauge
 * freedom, unobserved states, float32 rounding): when the factorization fails, or the solve does
 * not satisfy the system to kSolveTolerance, it shifts the diagonal (kMinShift · max diag H, then
 * ×10) and tries again, at most kShiftRetries times. Well-posed systems pay one extra n² product.
 */

#pragma once

#include "cunlsdx/detail/block.cuh"
#include "cunlsdx/detail/workspace.cuh"

namespace cunlsdx {
namespace detail {

template <class Shape, class Group, class Storage, class Linear>
struct NormalEquations {
  static constexpr int n = Shape::tangent;
  static constexpr int m = Shape::residuals;
  using Space = Workspace<Shape, Group, Storage, Linear>;

  /** @brief Shifted retries after a failed or inaccurate solve. */
  static constexpr int kShiftRetries = 4;
  /** @brief The first shift, relative to the largest diagonal entry of H. */
  static constexpr float kMinShift = 1e-6f;
  /** @brief A solve is accepted iff |Aδ - b| <= kSolveTolerance |b|. */
  static constexpr float kSolveTolerance = 0.1f;

  /** @brief Dense: ws.hessian = JᵀJ and ws.gradient = Jᵀr from the last linearization. */
  static __device__ void Form(Space& ws) {
    static_assert(!Space::accumulate, "NormalEquations::Form: Accumulate builds H directly");
    const float* J = ws.jacobian;
    Group::ForEach(n * n, [&](int index) {
      const int i = index / n;
      const int k = index % n;
      if (k > i) {
        return;  // the lower triangle only: H is stored packed
      }
      float sum = 0.f;
      for (int r = 0; r < m; ++r) {
        sum += J[r * n + i] * J[r * n + k];
      }
      ws.hessian[PackedIndex(i, k)] = sum;
    });
    Group::ForEach(n, [&](int i) {
      float sum = 0.f;
      for (int r = 0; r < m; ++r) {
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
   * holds the current point's: Accumulate has it in ws.trial_gradient, Dense computes Jᵀr from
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
        for (int r = 0; r < m; ++r) {
          g += ws.jacobian[r * n + i] * ws.residuals[r];
        }
        sum += g * g;
      });
      return Group::Sum(sum, ws.reduce);
    }
  }

  /** @brief The quadratic model at the step: predicted reduction -gᵀδ - ½δᵀHδ, and |δ|². */
  struct Model {
    float predicted_reduction;
    float step_norm_squared;
  };

  /** @brief The model at ws.step (after the step was changed, e.g. clamped to bounds). */
  static __device__ Model Predict(Space& ws) {
    float g_delta = 0.f, delta_h_delta = 0.f, norm = 0.f;
    Group::ForEach(n, [&](int i) {
      const float h_delta = ws.RowTimes(i, ws.step);
      g_delta += ws.gradient[i] * ws.step[i];
      delta_h_delta += ws.step[i] * h_delta;
      norm += ws.step[i] * ws.step[i];
    });
    float sums[3] = {g_delta, delta_h_delta, norm};
    Group::Sum(sums, ws.reduce);
    return {-sums[0] - 0.5f * sums[1], sums[2]};
  }

  /**
   * @brief Solves (H + diag(damping(i, H_ii))) δ = -g into ws.step, with the step of held
   * coordinates prescribed (δ_i = ws.fixed[i]): their rows and columns become the identity and
   * their coupling moves to the right-hand side of the free coordinates. A failed or inaccurate
   * solve is retried with a diagonal shift (file comment). Collective.
   *
   * @return False if no shift gave a positive-definite system with a finite, accurate δ; else
   * true, with the quadratic model at δ in `model`.
   */
  template <class Damping>
  static __device__ bool SolveDamped(const Linear& linear, Damping&& damping, Space& ws,
                                     Model& model) {
    float shift = 0.f;
    for (int attempt = 0; attempt <= kShiftRetries; ++attempt) {
      if (attempt == 1) {
        shift = kMinShift * fmaxf(MaxDiagonal(ws), 1e-30f);
      } else if (attempt > 1) {
        shift *= 10.f;
      }
      Assemble(damping, shift, ws);
      bool factored = linear.template Factorize<n, Group>(ws.system, ws.solver);
      factored = Group::All(factored);  // also the barrier after the factorization
      if (!factored) {
        continue;
      }
      linear.template Solve<n, Group>(ws.system, ws.step, ws.solver);
      Group::Sync();
      if (Check(damping, shift, ws, model)) {
        return true;
      }
    }
    return false;
  }

 private:
  /** @brief ws.system = the damped (and shifted) matrix with held coordinates as identity rows;
   * ws.step = the right-hand side. */
  template <class Damping>
  static __device__ void Assemble(Damping& damping, float shift, Space& ws) {
    Group::ForEach(n * n, [&](int index) {
      const int i = index / n;
      const int k = index % n;
      const bool held = ws.held[i] != 0.f || ws.held[k] != 0.f;
      const float h = ws.H(i, k);
      float a = held ? 0.f : h;
      if (i == k) {
        a = held ? 1.f : a + damping(i, h) + shift;
      }
      ws.system[index] = a;
    });
    Group::ForEach(n, [&](int i) {
      // Free coordinates: -g_i minus the coupling to the held coordinates' prescribed steps.
      const float rhs = ws.held[i] != 0.f ? ws.fixed[i] : -ws.gradient[i] - HeldCoupling(i, ws);
      ws.rhs[i] = rhs;
      ws.step[i] = rhs;
    });
    Group::Sync();
  }

  /** @brief Σ_k held_k H(i, k) fixed_k. */
  static __device__ float HeldCoupling(int i, const Space& ws) {
    float sum = 0.f;
    for (int k = 0; k < n; ++k) {
      if (ws.held[k] != 0.f) {
        sum += ws.H(i, k) * ws.fixed[k];
      }
    }
    return sum;
  }

  /**
   * @brief Whether ws.step satisfies the system it solved, |Aδ - b|² <= kSolveTolerance² |b|² over
   * the free coordinates, and the model at δ, in one pass over H's rows and one reduction. For a
   * free coordinate i the system's row reads Σ_k H_ik δ_k + (d_i + shift) δ_i + g_i = 0 (held
   * coordinates' steps are their prescribed values), so its residual needs only (Hδ)_i, which
   * the model needs too. A non-finite step makes the test's sum NaN or +∞, which fails.
   */
  template <class Damping>
  static __device__ bool Check(Damping& damping, float shift, Space& ws, Model& model) {
    constexpr float kTolerance2 = kSolveTolerance * kSolveTolerance;
    float excess = 0.f, g_delta = 0.f, delta_h_delta = 0.f, norm = 0.f;
    Group::ForEach(n, [&](int i) {
      const float step = ws.step[i];
      const float h_delta = ws.RowTimes(i, ws.step);
      if (ws.held[i] == 0.f) {
        const float r = h_delta + (damping(i, ws.H(i, i)) + shift) * step + ws.gradient[i];
        excess += r * r - kTolerance2 * ws.rhs[i] * ws.rhs[i];
      } else {
        excess += step - step;  // 0, or NaN for a non-finite prescribed step
      }
      g_delta += ws.gradient[i] * step;
      delta_h_delta += step * h_delta;
      norm += step * step;
    });
    float sums[4] = {excess, g_delta, delta_h_delta, norm};
    Group::Sum(sums, ws.reduce);
    model = {-sums[1] - 0.5f * sums[2], sums[3]};
    return sums[0] <= 0.f;
  }
};

}  // namespace detail
}  // namespace cunlsdx
