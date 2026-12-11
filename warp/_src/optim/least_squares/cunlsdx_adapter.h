// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Adapter between Warp value types and cuNLSDx (header-only CUDA, cuNLS repository) for
// warp.optim.least_squares. Every function takes Warp vectors and matrices (row-major storage, as
// cuNLSDx expects), forwards to one cuNLSDx call, and returns results by value or through
// references. warp/_src/optim/least_squares/_build.py registers each one as a Warp built-in
// (wp.experimental.build.add_builtin), so the solver's kernels are written in Warp Python.
//
// CUDA only (cuNLSDx is device code): the functions are __device__.

#pragma once

#include "cunlsdx/al/outer.cuh"
#include "cunlsdx/al/residual.cuh"
#include "cunlsdx/factor/between.cuh"
#include "cunlsdx/factor/prior.cuh"
#include "cunlsdx/loss/robust_loss.cuh"
#include "cunlsdx/manifold/bounds.cuh"
#include "cunlsdx/manifold/plus.cuh"
#include "cunlsdx/step/control.cuh"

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
        return apply(Huber { a }).value;
    if (kind == 2)
        return apply(Cauchy { a, b }).value;
    return apply(Trivial {}).value;
}

template <unsigned M, unsigned C>
__device__ inline float apply_loss(int kind, float a, float b, vec<M>& r, mat<M, C>& J)
{
    return with_loss(kind, a, b, [&](const auto& loss) {
        return cunlsdx::loss::ApplyLoss(loss, r.c, &J.data[0][0], M, C);
    });
}

template <unsigned M> __device__ inline float apply_loss_residual(int kind, float a, float b, vec<M>& r)
{
    return with_loss(kind, a, b, [&](const auto& loss) { return cunlsdx::loss::ApplyLoss(loss, r.c, nullptr, M, 0); });
}

// ---- Step control (cunlsdx::step): a subproblem's state lives in the solver's arrays, one per
// field; these functions load it through references to the environment's elements, apply one
// cuNLSDx rule, and store it back.

__device__ inline float diagonal_damping_term(float undamped_diagonal, float damping_factor, float min_diagonal)
{
    return cunlsdx::step::DiagonalDampingTerm(undamped_diagonal, damping_factor, min_diagonal);
}

/** step::Begin: the state at the start of a solve (frozen: the environment is not solved). */
__device__ inline void step_begin(
    float cost_tolerance,
    int frozen,
    float& cost,
    int& active,
    int& rejected,
    int& outcome,
    int& termination,
    int& iterations
)
{
    const cunlsdx::step::State s = cunlsdx::step::Begin(cost, cost_tolerance, frozen != 0);
    cost = s.cost;
    active = s.active;
    rejected = s.consecutive_rejections;
    outcome = s.outcome;
    termination = s.termination;
    iterations = s.iterations;
}

/**
 * step::Decide: classify the step (gauss_newton = 0: Levenberg-Marquardt), take or reject it,
 * stop the environment, update λ. Returns 1 if the trial states are taken.
 */
__device__ inline int step_decide(
    int gauss_newton,
    float initial_lambda,
    float lambda_min,
    float lambda_max,
    float lambda_upscale,
    float lambda_downscale,
    float lambda_downscale_threshold,
    float min_diagonal,
    float state_tolerance,
    float cost_tolerance,
    float relative_reduction_tolerance,
    float step_accept_threshold,
    int max_rejected,
    float new_cost,
    float actual_reduction,
    float step_squared,
    float diag_weight,
    float matrix_weight,
    float gradient_squared,
    float new_gradient_squared,
    float& lambda,
    float& cost,
    int& active,
    int& rejected,
    int& outcome,
    int& termination,
    int& iterations
)
{
    using namespace cunlsdx::step;
    const DampingRule rule { initial_lambda, lambda_min,       lambda_max,
                             lambda_upscale, lambda_downscale, lambda_downscale_threshold,
                             min_diagonal };
    const StepTolerances tol { state_tolerance, cost_tolerance, relative_reduction_tolerance, step_accept_threshold };
    const StepMeasurements m { new_cost,      actual_reduction, step_squared,        diag_weight,
                               matrix_weight, gradient_squared, new_gradient_squared };
    State s { cost, active, rejected, outcome, termination, iterations };
    const bool take = Decide(
        gauss_newton ? kGaussNewton : kLevenbergMarquardt, rule, tol, { max_rejected, 0, false }, m, lambda, s
    );
    cost = s.cost;
    active = s.active;
    rejected = s.consecutive_rejections;
    outcome = s.outcome;
    termination = s.termination;
    iterations = s.iterations;
    return take ? 1 : 0;
}

/** step::Finish: an environment still active ran out of iterations. */
__device__ inline void step_finish(int active, int& termination)
{
    cunlsdx::step::State s { 0.f, active, 0, 0, termination, 0 };
    cunlsdx::step::Finish(s);
    termination = s.termination;
}

// ---- Box bounds (cunlsdx::manifold).

__device__ inline float project_to_box(float x, float lower, float upper)
{
    return cunlsdx::manifold::ProjectToBox(x, lower, upper);
}

__device__ inline int held_at_bound(float x, float lower, float upper, float direction)
{
    return cunlsdx::manifold::HeldAtBound(x, lower, upper, direction) ? 1 : 0;
}

// ---- Augmented Lagrangian (cunlsdx::al): constraint rows as residuals, violations, multipliers,
// penalties.

template <unsigned M, unsigned C>
__device__ inline void al_item(vec<M>& c, mat<M, C>& J, const vec<M>& lambda, float rho, int inequality)
{
    cunlsdx::al::ApplyAugmentedLagrangian(c.c, &J.data[0][0], M, C, lambda.c, rho, 1.f, inequality != 0);
}

template <unsigned M> __device__ inline void al_residual(vec<M>& c, const vec<M>& lambda, float rho, int inequality)
{
    cunlsdx::al::ApplyAugmentedLagrangian(c.c, nullptr, M, 0, lambda.c, rho, 1.f, inequality != 0);
}

/**
 * al::UpdateRow: a constraint row's violation; with `update`, its multiplier λ + ρ c with the
 * penalty the inner solve used.
 */
__device__ inline float al_update_row(float c, int inequality, float penalty, int update, float& multiplier)
{
    return cunlsdx::al::UpdateRow(c, inequality != 0, penalty, update != 0, multiplier);
}

/**
 * al::UpdateGroup: a constraint batch's penalty after the outer step and its remembered
 * violation; stalled becomes 1 when the batch stalls at max_penalty.
 */
__device__ inline void al_update_group(
    float violation,
    float tolerance,
    int at_cap,
    float violation_decrease,
    float penalty_increase,
    float max_penalty,
    float stagnation,
    float& prev_violation,
    float& penalty,
    int& stalled
)
{
    const cunlsdx::al::PenaltyRule rule { violation_decrease, penalty_increase, max_penalty, stagnation };
    bool s = stalled != 0;
    cunlsdx::al::UpdateGroup(rule, violation, tolerance, at_cap != 0, prev_violation, penalty, s);
    stalled = s ? 1 : 0;
}

}  // namespace warp_ls
