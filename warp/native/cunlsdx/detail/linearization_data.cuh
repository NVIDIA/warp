/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file linearization_data.cuh
 * @brief The storage behind a Linearization (factor.cuh) and what the minimizer (and generated
 * code) does with it: where the instance's residuals go, which columns it wrote, the debug
 * checks. Factors see only the Linearization's own members.
 */

#pragma once

#include "cunlsdx/detail/shape_lists.cuh"

#if defined(CUNLSDX_DEBUG)
#define CUNLSDX_CHECK(condition, ...) \
  do {                                \
    if (!(condition)) {               \
      printf("cuNLSDx: " __VA_ARGS__); \
      __trap();                       \
    }                                 \
  } while (0)
#else
#define CUNLSDX_CHECK(condition, ...) \
  do {                                \
  } while (0)
#endif

namespace cunlsdx {
namespace detail {

/** @brief NaN, which marks unwritten entries in debug builds. */
__device__ inline float QuietNaN() { return __int_as_float(0x7fffffff); }

/**
 * @brief One instance's residuals, Jacobian over its own columns, and where it belongs. Created by
 * the minimizer in thread-local memory; the factor fills it through its Linearization.
 */
template <int MaxResidualDim, int MaxColumns>
struct LinearizationData {
  static constexpr int kMaxResidualDim = MaxResidualDim;
  static constexpr int kMaxColumns = MaxColumns;  ///< Also the Jacobian's row stride.

  float residuals[MaxResidualDim];
  float jacobian[MaxResidualDim * MaxColumns];  ///< Row-major, stride MaxColumns.
  int columns[MaxColumns];                      ///< The tangent column of each Jacobian column.
  int block;           ///< The instance's block (Factors<...> or Constraints<...>).
  int index;           ///< The instance within its block.
  int first_residual;  ///< Its first residual among the problem's residuals.
  int residual_dim;    ///< Residuals of its block.
  int capacity;        ///< Jacobian columns its block spans.
  int num_columns;     ///< Jacobian columns written.
  bool want_jacobian;  ///< False on passes that need only the residuals.
  bool active;         ///< False once the factor deactivated the instance.

  __device__ LinearizationData(int block_, int index_, int first_residual_, int residual_dim_,
                               int capacity_, bool want_jacobian_)
      : block(block_),
        index(index_),
        first_residual(first_residual_),
        residual_dim(residual_dim_),
        capacity(capacity_),
        num_columns(0),
        want_jacobian(want_jacobian_),
        active(true) {
#if defined(CUNLSDX_DEBUG)
    for (int i = 0; i < MaxResidualDim; ++i) {
      residuals[i] = QuietNaN();
    }
    for (int i = 0; i < MaxResidualDim * MaxColumns; ++i) {
      jacobian[i] = QuietNaN();
    }
#endif
  }

  /** @brief Residuals written: residual_dim, or 0 for a deactivated instance. */
  __device__ int written_residuals() const { return active ? residual_dim : 0; }
  /** @brief Jacobian columns written (0 for a deactivated instance). */
  __device__ int written_columns() const { return active ? num_columns : 0; }
  /** @brief Jacobian entry (i, c). */
  __device__ float& J(int i, int c) { return jacobian[i * MaxColumns + c]; }
  __device__ float J(int i, int c) const { return jacobian[i * MaxColumns + c]; }

  /** @brief Generated code: columns[0, count) and the Jacobian columns were written. */
  __device__ void SetNumColumns(int count) {
    CUNLSDX_CHECK(count >= 0 && count <= capacity,
                  "block %d spans %d Jacobian columns but instance %d uses %d\n", block, capacity,
                  index, count);
    num_columns = count;
  }

  /** @brief Debug builds: traps on residuals or Jacobian entries the factor did not write. */
  __device__ void CheckWritten() const {
#if defined(CUNLSDX_DEBUG)
    for (int i = 0; i < written_residuals(); ++i) {
      CUNLSDX_CHECK(isfinite(residuals[i]),
                    "residual %d of block %d, instance %d not written (or not finite)\n", i, block,
                    index);
      for (int c = 0; want_jacobian && c < num_columns; ++c) {
        CUNLSDX_CHECK(isfinite(J(i, c)),
                      "Jacobian entry (%d, %d) of block %d, instance %d not written (or not "
                      "finite)\n",
                      i, c, block, index);
      }
    }
#endif
  }
};

}  // namespace detail
}  // namespace cunlsdx
