/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file problem.cuh
 * @brief Problem: one structure of nonlinear least-squares problems, composed of where the states
 * live, one factor per factor block, one constraint per constraint block, and optional bounds.
 *
 *   namespace dx = cunlsdx;
 *   using Shape = dx::Shape<dx::States<dx::StateBlock<dx::SE3>>,
 *                           dx::Factors<dx::FactorBlock<64, 2, 6>>>;
 *
 *   // A factor: what is specific to one kind of residual (one per FactorBlock, in order).
 *   struct Reprojection {
 *     const float* points;
 *     const float* pixels;
 *     // Instance k (of its block) of problem `index` at the states x: write the residuals and
 *     // the Jacobian through `out` (linearization.cuh); return out.finish(loss), or
 *     // out.deactivate() for an instance that is switched off.
 *     __device__ float linearize(int index, int k, const float* x,
 *                                dx::Linearization<Shape>& out) const;
 *   };
 *
 *   dx::Problem<Shape, dx::StateArrays<Shape>, dx::Factors<Reprojection>> problem{
 *       {{poses}},                       // states.cuh: one array per state block
 *       {Reprojection{points, pixels}}}; // one factor object per factor block
 *   lm.minimize(problem, index, options, state);
 *
 * Constraints (AugmentedLagrangian) are listed the same way, one per Equalities / Inequalities
 * block: dx::Problem<Shape, States, dx::Factors<...>, dx::Constraints<...>, Bounds>. A constraint
 * has the same linearize() but writes the raw values c(x) (no loss, no finish()) and returns
 * nothing. Bounds: bounds.cuh.
 *
 * What a minimizer calls. Problem provides it; a hand-written type with these members works too:
 *
 *   using Shape;
 *   void load(int index, int s, float* x) const;  void store(int index, int s, const float* x) const;
 *   void plus(int s, const float* x, const float* delta, float* y) const;    // optional
 *   float linearize(int index, int f, const float* x, Linearization<Shape>& out) const;
 *   void constrain(int index, int c, const float* x, Linearization<Shape>& out) const;  // AL only
 *   Bound bound(int index, int i, const float* x) const;                     // optional
 *
 * f and c count all factor (constraint) instances; out.block() and out.index() say which block
 * and which instance of it. Every member is const and must not synchronize: the minimizer calls
 * them for one state or instance at a time, spread across the threads of the group.
 */

#pragma once

#include "cunlsdx/bounds.cuh"
#include "cunlsdx/linearization.cuh"
#include "cunlsdx/shape.cuh"
#include "cunlsdx/states.cuh"

namespace cunlsdx {
namespace detail {

/** @brief Whether two types are the same (no <type_traits> under NVRTC). */
template <class A, class B>
struct IsSame {
  static constexpr bool value = false;
};
template <class A>
struct IsSame<A, A> {
  static constexpr bool value = true;
};

/** @brief Whether P has plus(int, const float*, const float*, float*). */
template <class P>
struct HasPlus {
  template <class T>
  static constexpr auto Check(int) -> decltype(static_cast<const T*>(nullptr)->plus(
                                                   0, static_cast<const float*>(nullptr),
                                                   static_cast<const float*>(nullptr),
                                                   static_cast<float*>(nullptr)),
                                               true) {
    return true;
  }
  template <class T>
  static constexpr bool Check(...) {
    return false;
  }
  static constexpr bool value = Check<P>(0);
};

/** @brief Whether P has bound(int, int, const float*): the problem has box bounds. */
template <class P>
struct HasBound {
  template <class T>
  static constexpr auto Check(int) -> decltype(static_cast<const T*>(nullptr)->bound(
                                                   0, 0, static_cast<const float*>(nullptr)),
                                               true) {
    return true;
  }
  template <class T>
  static constexpr bool Check(...) {
    return false;
  }
  static constexpr bool value = Check<P>(0);
};

/** @brief A tuple of factor (or constraint) objects, one per block (no <tuple> under NVRTC). */
template <class... T>
struct Tuple;

template <>
struct Tuple<> {
  /** @brief Calls f(element b) and returns its result (never reached for an empty tuple). */
  template <class F>
  __device__ __forceinline__ float Apply(int, F&&) const {
    return 0.f;
  }
};

template <class Head, class... Rest>
struct Tuple<Head, Rest...> {
  Head head;
  Tuple<Rest...> rest;

  __host__ __device__ Tuple(Head h, Rest... r) : head(h), rest(r...) {}

  /** @brief Calls f(element b) and returns its float result. */
  template <class F>
  __device__ __forceinline__ float Apply(int b, F&& f) const {
    return b == 0 ? f(head) : rest.Apply(b - 1, f);
  }
};

}  // namespace detail

/** @brief One problem structure (see the file comment). */
template <class ShapeT, class StatesT, class FactorsT, class ConstraintsT = Constraints<>,
          class BoundsT = NoBounds>
struct Problem {
  static_assert(sizeof(FactorsT) == 0,
                "Problem<Shape, States, Factors<...>, Constraints<...>, Bounds>: list the factor "
                "objects in Factors<...> and the constraint objects in Constraints<...>");
};

template <class ShapeT, class StatesT, class... F, class... C, class BoundsT>
struct Problem<ShapeT, StatesT, Factors<F...>, Constraints<C...>, BoundsT> {
  static_assert(sizeof...(F) == ShapeT::FactorList::blocks,
                "Problem: one factor object per FactorBlock of the Shape, in order");
  static_assert(sizeof...(C) == ShapeT::ConstraintList::blocks,
                "Problem: one constraint object per Equalities / Inequalities block, in order");

  using Shape = ShapeT;

  StatesT states;                    ///< Where the states live (states.cuh).
  detail::Tuple<F...> factors;       ///< One factor per FactorBlock.
  detail::Tuple<C...> constraints;   ///< One constraint per constraint block.
  BoundsT bounds;                    ///< Box bounds (bounds.cuh), or NoBounds.

  // Thin forwarding: forced inline so the factors' code inlines into the minimizer as if called
  // directly (a deeper call chain makes nvcc emit out-of-line calls with local-memory frames).
  __device__ __forceinline__ void load(int index, int s, float* x) const {
    states.load(index, s, x);
  }
  __device__ __forceinline__ void store(int index, int s, const float* x) const {
    states.store(index, s, x);
  }

  /** @brief The states' plus, if they have one (else the minimizer uses the manifolds'). */
  template <class S = StatesT>
  __device__ __forceinline__ auto plus(int s, const float* x, const float* delta, float* y) const
      -> decltype(static_cast<const S*>(nullptr)->plus(s, x, delta, y)) {
    states.plus(s, x, delta, y);
  }

  /** @brief Factor instance f: its block's factor linearizes instance out.index(). */
  __device__ __forceinline__ float linearize(int index, int, const float* x,
                                             Linearization<Shape>& out) const {
    return factors.Apply(out.block(), [&](const auto& factor) {
      return factor.linearize(index, out.index(), x, out);
    });
  }

  /** @brief Constraint instance c: its block's constraint writes c(x) and its Jacobian. */
  __device__ __forceinline__ void constrain(int index, int, const float* x,
                                            Linearization<Shape>& out) const {
    constraints.Apply(out.block(), [&](const auto& constraint) {
      constraint.linearize(index, out.index(), x, out);
      return 0.f;
    });
  }

  /** @brief The bounds, if the problem has any (else the problem is unbounded). */
  template <class B = BoundsT>
  __device__ __forceinline__ auto bound(int index, int i, const float* x) const
      -> decltype(static_cast<const B*>(nullptr)->bound(index, i, x)) {
    return bounds.bound(index, i, x);
  }
};

}  // namespace cunlsdx
