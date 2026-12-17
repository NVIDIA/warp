/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file shape.cuh
 * @brief The shape of one problem: its state blocks and factor blocks, as compile-time types.
 *
 * A problem is a list of state blocks (Count states of one manifold) and factor blocks (Count
 * instances with ResidualDim residuals each); every size a minimizer needs is derived from them.
 * A Shape holds no data, losses or connectivity (those are the Problem's, problem.cuh): two
 * problems with the same blocks share one
 * minimizer instantiation. Sizes are capacities: a problem may leave states unused and switch
 * factor instances off.
 *
 *   namespace dx = cunlsdx;
 *   using Shape = dx::Shape<
 *       dx::States<dx::StateBlock<dx::SE3, 4>, dx::StateBlock<dx::Vector<3>, 20>>,  // manifold, count
 *       dx::Factors<dx::FactorBlock<60, 2, 9>>,          // count, residual dim, Jacobian columns
 *       dx::Constraints<dx::Inequalities<12, 1, 6>>>;    // optional (AugmentedLagrangian only)
 *
 * States are numbered block by block: state s of the problem is state s - (states of earlier
 * blocks) of its block. Factor instances and constraint instances are numbered the same way, and
 * their residuals follow one another in that order.
 */

#pragma once

#include "cunlsdx/detail/shape_lists.cuh"

namespace cunlsdx {

/** @brief A manifold given by its sizes only, for problems that provide plus() themselves. */
template <int Ambient, int Tangent>
struct Dims {
  static constexpr int kAmbient = Ambient;
  static constexpr int kTangent = Tangent;
};

/**
 * @brief Count states of one manifold. The manifold provides kAmbient (storage floats) and
 * kTangent (tangent coordinates), and Plus(x, δ, y) unless the problem has a plus() member.
 */
template <class Manifold, int Count = 1>
struct StateBlock {
  static_assert(Count > 0, "StateBlock<Manifold, Count>: Count must be positive");
  using manifold = Manifold;
  static constexpr int count = Count;
  static constexpr int ambient = Manifold::kAmbient;
  static constexpr int tangent = Manifold::kTangent;
};

/**
 * @brief Count objective factor instances, each with ResidualDim residuals whose Jacobian spans
 * Columns tangent coordinates (Σ tangent of the states one instance reads).
 */
template <int Count, int ResidualDim, int Columns>
struct FactorBlock {
  static_assert(Count > 0 && ResidualDim > 0 && Columns > 0,
                "FactorBlock<Count, ResidualDim, Columns>: all three must be positive");
  static constexpr int count = Count;
  static constexpr int residual_dim = ResidualDim;
  static constexpr int columns = Columns;
  static constexpr bool inequality = false;
};

/** @brief Count equality constraint instances c(x) = 0 (sizes as in FactorBlock). */
template <int Count, int ResidualDim, int Columns>
struct Equalities : FactorBlock<Count, ResidualDim, Columns> {};

/** @brief Count inequality constraint instances c(x) <= 0 (sizes as in FactorBlock). */
template <int Count, int ResidualDim, int Columns>
struct Inequalities : FactorBlock<Count, ResidualDim, Columns> {
  static constexpr bool inequality = true;
};

/** @brief The state blocks of a problem, in order. */
template <class... Blocks>
struct States {};
/** @brief The objective factor blocks of a problem, in order. */
template <class... Blocks>
struct Factors {};
/** @brief The constraint blocks of a problem (Equalities and Inequalities, in any order). */
template <class... Blocks>
struct Constraints {};

/** @brief The shape of one problem (see the file comment). Constraints are optional. */
template <class StatesT, class FactorsT, class ConstraintsT = Constraints<>>
struct Shape {
  static_assert(sizeof(StatesT) == 0,
                "Shape: pass the blocks wrapped as Shape<States<...>, Factors<...>> or "
                "Shape<States<...>, Factors<...>, Constraints<...>>");
};

template <class... S, class... F, class... C>
struct Shape<States<S...>, Factors<F...>, Constraints<C...>> {
  using StateList = detail::StateList<S...>;
  using FactorList = detail::InstanceList<F...>;
  using ConstraintList = detail::InstanceList<C...>;

  /** @brief n: tangent coordinates of all states (the size of the normal equations). */
  static constexpr int tangent = StateList::tangent;
  /** @brief Storage floats of all states. */
  static constexpr int ambient = StateList::ambient;
  /** @brief States of all blocks. */
  static constexpr int states = StateList::count;
  /** @brief Objective factor instances of all blocks. */
  static constexpr int factors = FactorList::count;
  /** @brief m: objective residuals of all instances (the dense Jacobian is m × n). */
  static constexpr int residuals = FactorList::residuals;
  /** @brief Constraint instances of all blocks. */
  static constexpr int constraints = ConstraintList::count;
  /** @brief Constraint residuals of all instances. */
  static constexpr int constraint_residuals = ConstraintList::residuals;
  /** @brief The most residuals one factor or constraint instance has. */
  static constexpr int max_residual_dim =
      detail::Max(FactorList::max_residual_dim, ConstraintList::max_residual_dim);
  /** @brief The most Jacobian columns one factor or constraint instance spans. */
  static constexpr int max_columns =
      detail::Max(FactorList::max_columns, ConstraintList::max_columns);

  static_assert(sizeof...(S) > 0, "Shape: States<...> needs at least one StateBlock");
  static_assert(sizeof...(F) > 0, "Shape: Factors<...> needs at least one FactorBlock");
  static_assert(max_columns <= tangent,
                "Shape: a block spans more Jacobian columns than the problem has tangent "
                "coordinates");
};

}  // namespace cunlsdx
