/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file shape.cuh
 * @brief The sizes of one problem, as compile-time constants.
 *
 * A Shape holds sizes only: no factors, manifolds or data. Two different problems with the same
 * sizes share one minimizer instantiation. Sizes are capacities: a problem may use fewer states
 * (unused ones keep their values) and switch factor instances off.
 *
 *   using MyShape = cunlsdx::Shape<cunlsdx::Tangent<6>, cunlsdx::Ambient<7>,
 *                                  cunlsdx::Rows<400>, cunlsdx::Factors<200>,
 *                                  cunlsdx::MaxRows<2>, cunlsdx::MaxColumns<6>>;
 */

#pragma once

namespace cunlsdx {

/** @brief n: tangent coordinates of all states (the size of the dense normal equations). */
template <int N>
struct Tangent {};
/** @brief Storage floats of all states (defaults to the tangent size). */
template <int N>
struct Ambient {};
/** @brief m: objective residual rows (the dense Jacobian is m × n). */
template <int N>
struct Rows {};
/** @brief State slots the evaluator loads, stores and moves (defaults to 1). */
template <int N>
struct States {};
/** @brief Objective factor instances the evaluator linearizes (defaults to 1). */
template <int N>
struct Factors {};
/** @brief Equality constraint rows, c(x) = 0 (augmented Lagrangian only). */
template <int N>
struct EqualityRows {};
/** @brief Inequality constraint rows, c(x) <= 0 (augmented Lagrangian only). */
template <int N>
struct InequalityRows {};
/** @brief Constraint instances the evaluator evaluates (augmented Lagrangian only). */
template <int N>
struct Constraints {};
/** @brief 1 if some tangent coordinates have box bounds (the evaluator then provides bound()). */
template <int N>
struct Bounded {};
/** @brief The most rows one factor or constraint instance writes (defaults to 1). */
template <int N>
struct MaxRows {};
/** @brief The most Jacobian columns one instance writes: Σ tangent of the states it reads
 * (defaults to the tangent size n). */
template <int N>
struct MaxColumns {};

/** @brief How the normal equations are built from the instances' Jacobian blocks. */
enum Storage : int {
  /** Scatter the blocks into a dense m × n Jacobian, then H = JᵀJ. Bitwise reproducible. */
  kDense = 0,
  /** Add each block's JᵀJ and Jᵀr straight into H and g: no Jacobian is stored and the work
   * follows the sparsity of J. Shared-memory atomics: not bitwise reproducible. */
  kAccumulate = 1,
};
/** @brief The Storage of the normal equations (defaults to kDense). */
template <int S>
struct JacobianStorage {};

namespace detail {

// Finds Param<N> among Params and yields N, or Default when it is absent.
template <template <int> class Param, int Default, class... Params>
struct Find {
  static constexpr int value = Default;
};
template <template <int> class Param, int Default, int N, class... Rest>
struct Find<Param, Default, Param<N>, Rest...> {
  static constexpr int value = N;
};
template <template <int> class Param, int Default, class First, class... Rest>
struct Find<Param, Default, First, Rest...> : Find<Param, Default, Rest...> {};

}  // namespace detail

/** @brief The sizes of one problem. Parameters may appear in any order. */
template <class... Params>
struct Shape {
  static constexpr int tangent = detail::Find<Tangent, -1, Params...>::value;
  static constexpr int ambient = detail::Find<Ambient, tangent, Params...>::value;
  static constexpr int rows = detail::Find<Rows, -1, Params...>::value;
  static constexpr int states = detail::Find<States, 1, Params...>::value;
  static constexpr int factors = detail::Find<Factors, 1, Params...>::value;
  static constexpr int equality_rows = detail::Find<EqualityRows, 0, Params...>::value;
  static constexpr int inequality_rows = detail::Find<InequalityRows, 0, Params...>::value;
  static constexpr int constraints = detail::Find<Constraints, 0, Params...>::value;
  static constexpr bool bounded = detail::Find<Bounded, 0, Params...>::value != 0;
  static constexpr int max_rows = detail::Find<MaxRows, 1, Params...>::value;
  static constexpr int max_columns = detail::Find<MaxColumns, tangent, Params...>::value;
  static constexpr Storage storage =
      static_cast<Storage>(detail::Find<JacobianStorage, kDense, Params...>::value);

  /** @brief All constraint rows: equalities first, then inequalities. */
  static constexpr int constraint_rows = equality_rows + inequality_rows;

  static_assert(tangent > 0, "Shape: Tangent<n> with n > 0 is required");
  static_assert(rows > 0, "Shape: Rows<m> with m > 0 is required");
  static_assert(ambient >= tangent, "Shape: Ambient<a> must be at least Tangent<n>");
  static_assert(states > 0 && factors > 0, "Shape: States and Factors must be positive");
  static_assert(max_rows > 0 && max_columns > 0, "Shape: MaxRows and MaxColumns must be positive");
  static_assert((constraints > 0) == (constraint_rows > 0),
                "Shape: Constraints<c> and constraint rows must be given together");
};

}  // namespace cunlsdx
