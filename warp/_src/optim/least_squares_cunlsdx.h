// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Adapter between Warp value types and cuNLSDx (header-only CUDA, cuNLS repository) for
// warp.optim.least_squares. Every function takes Warp vectors and matrices (row-major storage, as
// cuNLSDx expects), forwards to one cuNLSDx call, and returns results by value or through
// references. warp/_src/optim/least_squares.py registers each one as a Warp built-in
// (wp.experimental.build.add_builtin), so the solver's kernels are written in Warp Python.
//
// CUDA only (cuNLSDx is device code): the functions are __device__.

#pragma once

#include "cunlsdx/al/multipliers.cuh"
#include "cunlsdx/al/penalty.cuh"
#include "cunlsdx/al/residual.cuh"
#include "cunlsdx/factor/between.cuh"
#include "cunlsdx/factor/prior.cuh"
#include "cunlsdx/loss/robust_loss.cuh"
#include "cunlsdx/manifold/plus.cuh"
#include "cunlsdx/step/lm_gn.cuh"

namespace warp_ls {

template <unsigned N> using vec = wp::vec_t<N, float>;
template <unsigned R, unsigned C> using mat = wp::mat_t<R, C, float>;

// ---- Lie-group priors, betweens and updates. Group G stored as an A x A matrix (A = 2, 3 or 4),
// tangent size T. *_linearize writes the residual and the tangent Jacobian; *_residual returns
// the residual only.

#define WARP_LS_GROUP(NAME, A, T)                                                                \
  __device__ inline void NAME##_prior_linearize(const mat<A, A> &x, const mat<A, A> &z,          \
                                                vec<T> &r, mat<T, T> &J) {                       \
    cunlsdx::factor::NAME##PriorLinearize(&x.data[0][0], &z.data[0][0], r.c, &J.data[0][0]);   \
  }                                                                                              \
  __device__ inline vec<T> NAME##_prior_residual(const mat<A, A> &x, const mat<A, A> &z) {      \
    vec<T> r;                                                                                    \
    cunlsdx::factor::NAME##PriorLinearize(&x.data[0][0], &z.data[0][0], r.c, nullptr);          \
    return r;                                                                                    \
  }                                                                                              \
  __device__ inline void NAME##_between_linearize(const mat<A, A> &l, const mat<A, A> &rgt,      \
                                                  const mat<A, A> &d, vec<T> &r,                 \
                                                  mat<T, 2 * T> &J) {                            \
    cunlsdx::factor::NAME##BetweenLinearize(&l.data[0][0], &rgt.data[0][0], &d.data[0][0], r.c, \
                                            &J.data[0][0]);                                     \
  }                                                                                              \
  __device__ inline vec<T> NAME##_between_residual(const mat<A, A> &l, const mat<A, A> &rgt,     \
                                                   const mat<A, A> &d) {                         \
    vec<T> r;                                                                                    \
    cunlsdx::factor::NAME##BetweenLinearize(&l.data[0][0], &rgt.data[0][0], &d.data[0][0], r.c, \
                                            nullptr);                                           \
    return r;                                                                                    \
  }                                                                                              \
  __device__ inline mat<A, A> NAME##_plus(const mat<A, A> &x, const vec<T> &delta) {            \
    mat<A, A> out;                                                                               \
    cunlsdx::manifold::NAME##Plus(&x.data[0][0], delta.c, &out.data[0][0]);                      \
    return out;                                                                                  \
  }

WARP_LS_GROUP(SO2, 2, 1)
WARP_LS_GROUP(SO3, 3, 3)
WARP_LS_GROUP(SE2, 3, 3)
WARP_LS_GROUP(Sim2, 3, 4)
WARP_LS_GROUP(SE3, 4, 6)
WARP_LS_GROUP(Sim3, 4, 7)
WARP_LS_GROUP(SL4, 4, 15)

#undef WARP_LS_GROUP

// ---- Robust losses: kind 0 trivial, 1 Huber (a = delta), 2 Cauchy (a = k², b = 1/k²). Applies
// the loss to one item in place; returns rho (the item's cost is rho / 2).

template <typename F> __device__ inline float with_loss(int kind, float a, float b, F&& apply)
{
    using namespace cunlsdx::loss;
    if (kind == 1)
        return apply(Huber { a }).rho;
    if (kind == 2)
        return apply(Cauchy { a, b }).rho;
    return apply(Trivial {}).rho;
}

template <unsigned M, unsigned C>
__device__ inline float weight_item(int kind, float a, float b, vec<M>& r, mat<M, C>& J)
{
    return with_loss(kind, a, b, [&](const auto& loss) {
        return cunlsdx::loss::WeightItem(loss, r.c, &J.data[0][0], M, C);
    });
}

template <unsigned M> __device__ inline float weight_residual(int kind, float a, float b, vec<M>& r)
{
    return with_loss(kind, a, b, [&](const auto& loss) { return cunlsdx::loss::WeightItem(loss, r.c, nullptr, M, 0); });
}

// ---- Step control (cunlsdx::step).

__device__ inline float damping_entry(float lambda, float diagonal, float min_diagonal)
{
    return cunlsdx::step::DampingEntry(lambda, diagonal, min_diagonal);
}

/**
 * The LM (gauss_newton = 0) or GN decision on a step: quality, reject (0/1), convergence code.
 * actual_reduction is cost - new_cost summed item by item, gradient_squared and new_gradient_squared
 * |g|² at x and at x ⊞ δ (see cunlsdx::step::ClassifyLmReduction).
 */
__device__ inline void classify_step(
    int gauss_newton,
    float cost,
    float actual_reduction,
    float new_cost,
    float step_squared,
    float diag_weight,
    float matrix_weight,
    float lambda,
    float gradient_squared,
    float new_gradient_squared,
    float state_tolerance,
    float cost_tolerance,
    float relative_reduction_tolerance,
    float step_accept_threshold,
    float& quality,
    int& reject,
    int& converged
)
{
    using namespace cunlsdx::step;
    const StepTolerances tol { state_tolerance, cost_tolerance, relative_reduction_tolerance, step_accept_threshold };
    const StepDecision d = gauss_newton
        ? ClassifyGnReduction(
              cost, actual_reduction, new_cost, step_squared, gradient_squared, new_gradient_squared, tol
          )
        : ClassifyLmReduction(
              cost, actual_reduction, new_cost, step_squared, diag_weight, matrix_weight, lambda, gradient_squared,
              new_gradient_squared, tol
          );
    quality = d.quality;
    reject = d.reject ? 1 : 0;
    converged = d.converged;
}

/** The damping after a step with outcome `rejected_step` (0 taken, 1 rejected). */
__device__ inline float updated_lambda(
    float lambda,
    int rejected_step,
    int consecutive_rejected,
    float quality,
    float initial_lambda,
    float lambda_min,
    float lambda_max,
    float lambda_upscale,
    float lambda_downscale,
    float lambda_downscale_threshold,
    float min_diagonal
)
{
    using namespace cunlsdx::step;
    const DampingRule rule { initial_lambda, lambda_min,       lambda_max,
                             lambda_upscale, lambda_downscale, lambda_downscale_threshold,
                             min_diagonal };
    return UpdatedLambda(
        rule, false, lambda, rejected_step ? kStepRejected : kStepTaken, consecutive_rejected, quality
    );
}

// ---- Augmented Lagrangian (cunlsdx::al): constraint rows as residuals, violations, multipliers,
// penalties.

template <unsigned M, unsigned C>
__device__ inline void al_item(vec<M>& c, mat<M, C>& J, const vec<M>& lambda, float rho, int inequality)
{
    cunlsdx::al::AugmentedLagrangianItem(c.c, &J.data[0][0], M, C, lambda.c, rho, 1.f, inequality != 0);
}

template <unsigned M> __device__ inline void al_residual(vec<M>& c, const vec<M>& lambda, float rho, int inequality)
{
    cunlsdx::al::AugmentedLagrangianItem(c.c, nullptr, M, 0, lambda.c, rho, 1.f, inequality != 0);
}

__device__ inline float row_violation(float c, int inequality) { return cunlsdx::al::RowViolation(c, inequality != 0); }

__device__ inline float updated_multiplier(float lambda, float rho, float c, int inequality)
{
    return cunlsdx::al::UpdatedMultiplier(lambda, rho, c, inequality != 0);
}

/** The penalty after an outer iteration; stalled becomes 1 when the group stalls at max_penalty. */
__device__ inline float updated_penalty(
    float violation,
    float prev_violation,
    float penalty,
    float tolerance,
    int at_cap,
    float violation_decrease,
    float penalty_increase,
    float max_penalty,
    float stagnation,
    int& stalled
)
{
    const cunlsdx::al::PenaltyRule rule { violation_decrease, penalty_increase, max_penalty, stagnation };
    bool s = stalled != 0;
    const float p = cunlsdx::al::UpdatedPenalty(rule, violation, prev_violation, penalty, tolerance, at_cap != 0, &s);
    stalled = s ? 1 : 0;
    return p;
}

}  // namespace warp_ls
