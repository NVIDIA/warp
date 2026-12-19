/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file linear_solver.cuh
 * @brief The linear-solver contract, and the built-in dense Cholesky that implements it.
 *
 * A linear solver factors and solves the damped normal equations of one problem. Any type with
 * these members works (cuSolverDx potrf/potrs, Warp's LTO entry points, a user's own):
 *
 *   struct MySolver {
 *     // Optional: bytes of scratch the minimizer reserves for the solver (default 0).
 *     template <int N, class Group> static constexpr int ScratchBytes() { return 0; }
 *
 *     // A: the N x N damped normal matrix, symmetric with both triangles stored, leading
 *     // dimension N, so row- or column-major and upper or lower all read the same. Factor it in
 *     // place; return false if it is not numerically positive definite.
 *     template <int N, class Group> __device__ bool Factorize(float* A, void* scratch) const;
 *
 *     // Solve A x = b with the factor Factorize left in A; b becomes x.
 *     template <int N, class Group> __device__ void Solve(float* A, float* b, void* scratch) const;
 *   };
 *
 * Both members are collective: every thread of the group (Group::size threads; detail/block.cuh)
 * calls them with the same arguments. Their inputs are visible to all threads on entry, and the
 * minimizer synchronizes the group after each call, so a solver needs no barrier of its own
 * beyond its internal steps. N and Group::size are compile-time, as a cuSolverDx description
 * needs (Size<N>, BlockDim<Group::size>). The solver may hold state (function pointers, handles).
 * The minimizer never switches solvers: the choice is the user's.
 */

#pragma once

#include "cunlsdx/detail/block.cuh"

namespace cunlsdx {
namespace linear {

/**
 * @brief The built-in solver: right-looking dense Cholesky by the group, in the scratch memory
 * of the problem. Works with every execution (Block, Tile, Thread) and needs no library.
 */
struct Cholesky {
  /**
   * @brief Factors the symmetric matrix A = L Lᵀ in place (row-major N × N, the lower triangle
   * is read and becomes L; the strict upper triangle is left alone). Collective.
   *
   * Right-looking, one column per step: scale the column by the pivot, then update the trailing
   * lower triangle with its outer product. Three barriers per column.
   *
   * @return True if A is numerically positive definite (every pivot positive and finite).
   */
  template <int N, class Group>
  __device__ bool Factorize(float* A, void*) const {
    bool positive_definite = true;
    for (int j = 0; j < N; ++j) {
      const float pivot = A[j * N + j];  // every lane reads the same updated pivot
      positive_definite = positive_definite && pivot > 0.f && isfinite(pivot);
      const float root = positive_definite ? sqrtf(pivot) : 1.f;
      Group::Sync();  // all lanes have read the pivot before it is overwritten
      if (Group::Lane() == 0) {
        A[j * N + j] = root;
      }
      Group::ForEach(N - j - 1, [&](int k) { A[(j + 1 + k) * N + j] /= root; });
      Group::Sync();
      // Trailing update A[i][k] -= L[i][j] L[k][j] for j < k <= i, over a square index space
      // so lanes stay balanced (upper entries are skipped).
      const int trailing = N - j - 1;
      Group::ForEach(trailing * trailing, [&](int index) {
        const int i = j + 1 + index / trailing;
        const int k = j + 1 + index % trailing;
        if (k <= i) {
          A[i * N + k] -= A[i * N + j] * A[k * N + j];
        }
      });
      Group::Sync();
    }
    return positive_definite;
  }

  /**
   * @brief Solves L Lᵀ x = b in place (b becomes x), with L from Factorize. Collective.
   * Column-oriented substitution: one pivot per step, the rest of the column updated in
   * parallel.
   */
  template <int N, class Group>
  __device__ void Solve(float* L, float* b, void*) const {
    for (int j = 0; j < N; ++j) {  // forward: L y = b
      const float y = b[j] / L[j * N + j];
      Group::Sync();
      if (Group::Lane() == 0) {
        b[j] = y;
      }
      Group::ForEach(N - j - 1, [&](int k) { b[j + 1 + k] -= L[(j + 1 + k) * N + j] * y; });
      Group::Sync();
    }
    for (int j = N - 1; j >= 0; --j) {  // backward: Lᵀ x = y
      const float x = b[j] / L[j * N + j];
      Group::Sync();
      if (Group::Lane() == 0) {
        b[j] = x;
      }
      Group::ForEach(j, [&](int i) { b[i] -= L[j * N + i] * x; });
      Group::Sync();
    }
  }
};

}  // namespace linear
}  // namespace cunlsdx
