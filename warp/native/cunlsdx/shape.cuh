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

namespace detail {

constexpr int Max(int a, int b) { return a > b ? a : b; }

/** @brief Where one state lives: its block, and its offsets and sizes in the storage and tangent
 * vectors of the problem. */
struct StateLocation {
  int block;           ///< Index of its StateBlock.
  int slot;            ///< Index of the state within its block.
  int count;           ///< States in its block.
  int ambient_offset;  ///< First storage float.
  int ambient;         ///< Storage floats.
  int tangent_offset;  ///< First tangent coordinate.
  int tangent;         ///< Tangent coordinates.
};

/** @brief Sizes of a list of state blocks, where each state lives, and their manifolds' plus. */
template <class... Blocks>
struct StateList;

template <>
struct StateList<> {
  static constexpr int blocks = 0;
  static constexpr int count = 0;
  static constexpr int ambient = 0;
  static constexpr int tangent = 0;
  static __host__ __device__ StateLocation Locate(int) { return {0, 0, 0, 0, 0, 0, 0}; }
  static __host__ __device__ StateLocation LocateTangent(int) { return {0, 0, 0, 0, 0, 0, 0}; }
  static __device__ void Plus(int, const float*, const float*, float*) {}
};

template <class First, class... Rest>
struct StateList<First, Rest...> {
  using Tail = StateList<Rest...>;
  static constexpr int blocks = 1 + Tail::blocks;
  static constexpr int count = First::count + Tail::count;
  static constexpr int ambient = First::count * First::ambient + Tail::ambient;
  static constexpr int tangent = First::count * First::tangent + Tail::tangent;

  /** @brief The location of state s (0 <= s < count). */
  static __host__ __device__ StateLocation Locate(int s) {
    if (s < First::count) {
      return {0, s, First::count, s * First::ambient, First::ambient, s * First::tangent,
              First::tangent};
    }
    return Shift(Tail::Locate(s - First::count));
  }

  /** @brief The location of the state holding tangent coordinate i (0 <= i < tangent). */
  static __host__ __device__ StateLocation LocateTangent(int i) {
    if (i < First::count * First::tangent) {
      return Locate(i / First::tangent);
    }
    return Shift(Tail::LocateTangent(i - First::count * First::tangent));
  }

  /** @brief y = x ⊞ δ for state s by its block's Manifold::Plus (x, y: all storage; δ: all
   * tangents). */
  static __device__ void Plus(int s, const float* x, const float* delta, float* y) {
    if (s < First::count) {
      const int a = s * First::ambient;
      First::manifold::Plus(x + a, delta + s * First::tangent, y + a);
      return;
    }
    Tail::Plus(s - First::count, x + First::count * First::ambient,
               delta + First::count * First::tangent, y + First::count * First::ambient);
  }

 private:
  /** @brief A location in the tail, seen from this list. */
  static __host__ __device__ StateLocation Shift(StateLocation l) {
    l.block += 1;
    l.ambient_offset += First::count * First::ambient;
    l.tangent_offset += First::count * First::tangent;
    return l;
  }
};

/** @brief Where one factor or constraint instance lives. */
struct InstanceLocation {
  int block;           ///< Index of its block in the list.
  int index;           ///< Index of the instance within its block.
  int first_residual;  ///< Its first residual among all residuals of the list.
  int residual_dim;    ///< Residuals of one instance of its block.
  int columns;         ///< Jacobian columns of one instance of its block.
};

/** @brief Sizes of a list of factor (or constraint) blocks, and where each instance lives. */
template <class... Blocks>
struct InstanceList;

template <>
struct InstanceList<> {
  static constexpr int blocks = 0;
  static constexpr int count = 0;
  static constexpr int residuals = 0;
  static constexpr int max_residual_dim = 0;
  static constexpr int max_columns = 0;
  static __host__ __device__ InstanceLocation Locate(int) { return {0, 0, 0, 0, 0}; }
  static __host__ __device__ bool IsInequality(int) { return false; }
};

template <class First, class... Rest>
struct InstanceList<First, Rest...> {
  using Tail = InstanceList<Rest...>;
  static constexpr int blocks = 1 + Tail::blocks;
  static constexpr int count = First::count + Tail::count;
  static constexpr int residuals = First::count * First::residual_dim + Tail::residuals;
  static constexpr int max_residual_dim = Max(First::residual_dim, Tail::max_residual_dim);
  static constexpr int max_columns = Max(First::columns, Tail::max_columns);

  /** @brief The location of instance f (0 <= f < count). */
  static __host__ __device__ InstanceLocation Locate(int f) {
    if (f < First::count) {
      return {0, f, f * First::residual_dim, First::residual_dim, First::columns};
    }
    InstanceLocation l = Tail::Locate(f - First::count);
    l.block += 1;
    l.first_residual += First::count * First::residual_dim;
    return l;
  }

  /** @brief Whether residual q belongs to an Inequalities block. */
  static __host__ __device__ bool IsInequality(int q) {
    constexpr int own = First::count * First::residual_dim;
    return q < own ? First::inequality : Tail::IsInequality(q - own);
  }
};

}  // namespace detail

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
