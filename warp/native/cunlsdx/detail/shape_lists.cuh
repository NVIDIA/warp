/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file shape_lists.cuh
 * @brief The lists behind a Shape (shape.cuh): sizes of its state, factor and constraint blocks,
 * and where each state and instance lives.
 */

#pragma once

namespace cunlsdx {
namespace detail {

constexpr int Max(int a, int b) { return a > b ? a : b; }

/** @brief Whether a manifold is Euclidean (Manifold::kEuclidean; false if it does not say). */
template <class Manifold>
struct IsEuclidean {
  template <class M>
  static constexpr auto Check(int) -> decltype(M::kEuclidean, true) {
    return M::kEuclidean;
  }
  template <class M>
  static constexpr bool Check(...) {
    return false;
  }
  static constexpr bool value = Check<Manifold>(0);
};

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
  bool euclidean;      ///< Whether its manifold is Euclidean (x ⊞ δ = x + δ, coordinate-wise).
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
  static __host__ __device__ StateLocation Locate(int) { return {0, 0, 0, 0, 0, 0, 0, false}; }
  static __host__ __device__ StateLocation LocateTangent(int) {
    return {0, 0, 0, 0, 0, 0, 0, false};
  }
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
      return {0,
              s,
              First::count,
              s * First::ambient,
              First::ambient,
              s * First::tangent,
              First::tangent,
              IsEuclidean<typename First::manifold>::value};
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
}  // namespace cunlsdx
