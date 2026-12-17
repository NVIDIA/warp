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
 *     // the Jacobian through `out` (factor.cuh); return out.finish(loss), or
 *     // out.deactivate() for an instance that is switched off.
 *     __device__ float linearize(int index, int k, const float* x,
 *                                dx::Linearization<Shape>& out) const;
 *   };
 *
 *   dx::Problem<Shape, dx::StateArrays<Shape>, dx::Factors<Reprojection>> problem{
 *       {{poses}},                       // StateArrays: one array per state block
 *       {Reprojection{points, pixels}}}; // one factor object per factor block
 *   lm.minimize(problem, index, options, state);
 *
 * Constraints (AugmentedLagrangian) are listed the same way, one per Equalities / Inequalities
 * block: dx::Problem<Shape, States, dx::Factors<...>, dx::Constraints<...>, Bounds>. A constraint
 * has the same linearize() but writes the raw values c(x) (no loss, no finish()) and returns
 * nothing.
 *
 * States: StateArrays (one array per state block), or any type with
 *   void load(int index, int s, float* x) const;  void store(int index, int s, const float* x) const;
 *   void plus(int s, const float* x, const float* delta, float* y) const;   // optional
 * where x holds the storage floats of all states and `index` is the problem in the batch; plus()
 * replaces the manifolds' Plus (for manifolds the Shape knows only by size, Dims<a, t>).
 *
 * Bounds: BoxBounds (arrays of lower and upper bounds), NoBounds, or any type with
 *   Bound bound(int index, int i, const float* x) const;   // tangent coordinate i, value in x
 * Unbounded coordinates return ±infinity; the minimizers keep the others inside their box.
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

#include "cunlsdx/detail/block.cuh"
#include "cunlsdx/detail/problem_traits.cuh"
#include "cunlsdx/factor.cuh"
#include "cunlsdx/shape.cuh"

namespace cunlsdx {

// ---- Where the states live ----------------------------------------------------------------

/**
 * @brief One array per StateBlock, each holding (problems, Count, Manifold::kAmbient) floats:
 * the layout of a Warp array of the manifold's type with one row per problem.
 *
 *   cunlsdx::StateArrays<Shape> states{{poses, points}};   // in StateBlock order
 */
template <class Shape>
struct StateArrays {
  float* data[Shape::StateList::blocks];  ///< One array per state block.

  __device__ void load(int index, int s, float* x) const {
    const detail::StateLocation l = Shape::StateList::Locate(s);
    const float* from = data[l.block] + (index * l.count + l.slot) * l.ambient;
    for (int i = 0; i < l.ambient; ++i) {
      x[l.ambient_offset + i] = from[i];
    }
  }

  __device__ void store(int index, int s, const float* x) const {
    const detail::StateLocation l = Shape::StateList::Locate(s);
    float* to = data[l.block] + (index * l.count + l.slot) * l.ambient;
    for (int i = 0; i < l.ambient; ++i) {
      to[i] = x[l.ambient_offset + i];
    }
  }
};


// ---- Box bounds -----------------------------------------------------------------------------

/** @brief The box bounds of one tangent coordinate and its current value. */
struct Bound {
  float lower;
  float upper;
  float value;
};

/** @brief A problem without bounds. */
struct NoBounds {};

/**
 * @brief Bounds from two arrays of Shape::tangent floats, shared by all problems (stride 0) or
 * one pair per problem (stride Shape::tangent). Bounds apply to Euclidean states (manifolds with
 * kEuclidean = true, i.e. Vector<N>); coordinates of other manifolds (SO2, SE2, SE3, ...) are
 * unbounded whatever the arrays hold, since their tangent steps are not coordinate moves.
 */
template <class Shape>
struct BoxBounds {
  const float* lower;  ///< Lower bounds (may be -infinity).
  const float* upper;  ///< Upper bounds (may be +infinity).
  int stride = 0;      ///< Floats between two problems' bounds: 0 (shared) or Shape::tangent.

  __device__ Bound bound(int index, int i, const float* x) const {
    const detail::StateLocation l = Shape::StateList::LocateTangent(i);
    if (!l.euclidean) {
      return {-detail::Infinity(), detail::Infinity(), 0.f};
    }
    const int at = index * stride + i;
    return {lower[at], upper[at], x[l.ambient_offset + (i - l.tangent_offset)]};
  }
};


// ---- The problem --------------------------------------------------------------------------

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

  StatesT states;                    ///< Where the states live (StateArrays, or the user's).
  detail::Tuple<F...> factors;       ///< One factor per FactorBlock.
  detail::Tuple<C...> constraints;   ///< One constraint per constraint block.
  BoundsT bounds;                    ///< Box bounds (BoxBounds, or the user's), or NoBounds.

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
