/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file block_cholesky.cuh
 * @brief Built-in dense Cholesky factorization and solve, by the group solving one problem (a
 * thread block in shared memory, or a single thread).
 *
 * A linear-solver policy: an object whose Factorize (on the damped n × n system, row-major, lower
 * triangle) and Solve members the minimizer calls. Other policies (cuSolverDx potrf/potrs, e.g.
 * Warp's LTO entry points) provide the same two members. There is no automatic switching.
 */

#pragma once

#include "cunlsdx/detail/block.cuh"

namespace cunlsdx {
namespace linear {

struct BlockCholesky {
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
  __device__ bool Factorize(float* A) const {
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
  __device__ void Solve(const float* L, float* b) const {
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
