/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file evaluator.cuh
 * @brief The evaluator contract: the problem-specific code a minimizer calls, and the
 * Linearization through which it writes one instance's residuals and Jacobian.
 *
 * An evaluator describes one problem structure. The minimizer owns the loop, the scratch memory
 * and the thread mapping; it calls the evaluator for one state or one factor instance at a time,
 * spread across the threads of the group. Every member is const and must not synchronize.
 *
 *   struct MyEvaluator {
 *     using Shape = cunlsdx::Shape<...>;                                  // shape.cuh
 *
 *     // State s of problem p: copy its storage floats into / out of x (all states' storage,
 *     // state s at Shape::StateList::Locate(s).ambient_offset).
 *     __device__ void load(int p, int s, float* x) const;
 *     __device__ void store(int p, int s, const float* x) const;
 *
 *     // Optional: y = x ⊞ δ for state s. Without it, each StateBlock's Manifold::Plus is used.
 *     __device__ void plus(int s, const float* x, const float* delta, float* y) const;
 *
 *     // Objective factor instance f of problem p at x (out.block(), out.index() say which):
 *     // write its residuals and Jacobian through `out` and return out.finish(loss), or return
 *     // out.deactivate() for an instance that is switched off.
 *     __device__ float linearize(int p, int f, const float* x,
 *                                cunlsdx::Linearization<Shape>& out) const;
 *
 *     // Only with constraints (AugmentedLagrangian): constraint instance c of problem p at x.
 *     // Write the raw values c(x) and their Jacobian (out.block() counts constraint blocks).
 *     __device__ void constrain(int p, int c, const float* x,
 *                               cunlsdx::Linearization<Shape>& out) const;
 *
 *     // Optional: box bounds of tangent coordinate i and its current value in x. Unbounded
 *     // coordinates return ±infinity. Without it the problem has no bounds.
 *     __device__ cunlsdx::Bound bound(int p, int i, const float* x) const;
 *   };
 *
 * A linearize() for a reprojection factor between a camera (state cam) and a point:
 *
 *   auto pose = out.state(cam);                 // its 6 Jacobian columns, a 2 x 6 view
 *   auto point = out.state(kCameras + k);       // 3 more columns, a 2 x 3 view
 *   out.residual(0) = u - pixel.x;  out.residual(1) = v - pixel.y;
 *   if (out.want_jacobian()) { pose(0, 0) = ...;  point(1, 2) = ...; }
 *   return out.finish(cunlsdx::loss::Huber{1.f});
 *
 * With CUNLSDX_DEBUG defined, every index is checked, unwritten residuals and Jacobian entries are
 * reported, and a violation prints the instance and traps.
 */

#pragma once

#include "cunlsdx/loss.cuh"
#include "cunlsdx/shape.cuh"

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

/** @brief The box bounds of one tangent coordinate and its current value. */
struct Bound {
  float lower;
  float upper;
  float value;
};

namespace detail {

/** @brief NaN, which marks unwritten entries in debug builds. */
__device__ inline float QuietNaN() { return __int_as_float(0x7fffffff); }

/**
 * @brief One factor or constraint instance's residuals and Jacobian, filled by the evaluator.
 *
 * The minimizer creates it in thread-local memory, already knowing the instance's block, its
 * residuals and how many Jacobian columns its block spans (from the Shape). The evaluator writes
 * the residuals and, through state() views, the Jacobian over just the columns it touches. The
 * minimizer then places the result (a dense Jacobian, or straight into H and g).
 */
template <class StateList, int MaxResidualDim, int MaxColumns>
class Linearization {
 public:
  /**
   * @brief The Jacobian columns of one state (or a range of columns): entry (residual, column)
   * with column counting within the view.
   */
  class Columns {
   public:
    __device__ float& operator()(int residual, int column) const {
      CUNLSDX_CHECK(residual >= 0 && residual < residual_dim_ && column >= 0 && column < count_,
                    "Jacobian entry (%d, %d) outside its %d x %d view\n", residual, column,
                    residual_dim_, count_);
      return jacobian_[residual * MaxColumns + column];
    }
    /** @brief Columns in the view. */
    __device__ int size() const { return count_; }

   private:
    friend class Linearization;
    __device__ Columns(float* jacobian, int count, int residual_dim)
        : jacobian_(jacobian), count_(count), residual_dim_(residual_dim) {}
    float* jacobian_;
    int count_;
    int residual_dim_;
  };

  /** @brief Created by the minimizer for one instance (see the class comment). */
  __device__ Linearization(int block, int index, int first_residual, int residual_dim,
                           int columns, bool want_jacobian)
      : block_(block),
        index_(index),
        first_residual_(first_residual),
        residual_dim_(residual_dim),
        capacity_(columns),
        num_columns_(0),
        want_jacobian_(want_jacobian),
        active_(true) {
#if defined(CUNLSDX_DEBUG)
    for (int i = 0; i < MaxResidualDim; ++i) {
      residuals_[i] = QuietNaN();
    }
    for (int i = 0; i < MaxResidualDim * MaxColumns; ++i) {
      jacobian_[i] = QuietNaN();
    }
#endif
  }

  // ---- For the evaluator -------------------------------------------------------------------

  /** @brief The instance's block in Factors<...> (or Constraints<...> in constrain()). */
  __device__ int block() const { return block_; }
  /** @brief The instance's index within its block. */
  __device__ int index() const { return index_; }
  /** @brief Residuals of this instance (its block's ResidualDim). */
  __device__ int residual_dim() const { return residual_dim_; }
  /** @brief False on passes that need only the residuals: skip the Jacobian. */
  __device__ bool want_jacobian() const { return want_jacobian_; }

  /** @brief Residual i (i < residual_dim()). */
  __device__ float& residual(int i) {
    CUNLSDX_CHECK(i >= 0 && i < residual_dim_, "residual %d outside [0, %d) (block %d, index %d)\n",
                  i, residual_dim_, block_, index_);
    return residuals_[i];
  }

  /** @brief Appends the tangent columns of state s and returns them as a view. */
  __device__ Columns state(int s) {
    CUNLSDX_CHECK(s >= 0 && s < StateList::count, "state %d outside [0, %d) (block %d, index %d)\n",
                  s, StateList::count, block_, index_);
    const StateLocation l = StateList::Locate(s);
    return columns(l.tangent_offset, l.tangent);
  }

  /** @brief Appends tangent columns [first, first + count) and returns them as a view (for
   * evaluators not organised by states). */
  __device__ Columns columns(int first, int count) {
    CUNLSDX_CHECK(num_columns_ + count <= capacity_,
                  "block %d spans %d Jacobian columns but instance %d uses more\n", block_,
                  capacity_, index_);
    CUNLSDX_CHECK(first >= 0 && first + count <= StateList::tangent,
                  "columns [%d, %d) outside the %d tangent coordinates\n", first, first + count,
                  StateList::tangent);
    for (int c = 0; c < count; ++c) {
      columns_[num_columns_ + c] = first + c;
    }
    const Columns view(jacobian_ + num_columns_, count, residual_dim_);
    num_columns_ += count;
    return view;
  }

  /** @brief Switches this instance off: no residuals. Returns its cost, 0. */
  __device__ float deactivate() {
    active_ = false;
    return 0.f;
  }

  /**
   * @brief Applies a robust loss (loss.cuh): residuals and Jacobian scaled by √ρ'(|r|²).
   * Returns the instance's cost ½ρ(|r|²); without a loss, ½|r|².
   */
  template <class Loss = loss::Trivial>
  __device__ float finish(Loss loss = Loss{}) {
    float squared = 0.f;
    for (int i = 0; i < residual_dim_; ++i) {
      squared += residuals_[i] * residuals_[i];
    }
    const loss::Weight w = loss(squared);
    if (w.scale != 1.f) {
      for (int i = 0; i < residual_dim_; ++i) {
        residuals_[i] *= w.scale;
        if (want_jacobian_) {
          for (int c = 0; c < num_columns_; ++c) {
            jacobian_[i * MaxColumns + c] *= w.scale;
          }
        }
      }
    }
    return 0.5f * w.rho;
  }

  // ---- Raw access, for generated evaluators -------------------------------------------------

  /** @brief residual_dim() floats. */
  __device__ float* residual_data() { return residuals_; }
  /** @brief MaxResidualDim × MaxColumns floats, row-major with stride MaxColumns. */
  __device__ float* jacobian_data() { return jacobian_; }
  /** @brief The tangent column of each Jacobian column, MaxColumns ints. */
  __device__ int* column_data() { return columns_; }
  /** @brief Declares that column_data()[0, count) and the Jacobian columns were written. */
  __device__ void set_num_columns(int count) {
    CUNLSDX_CHECK(count >= 0 && count <= capacity_,
                  "block %d spans %d Jacobian columns but instance %d uses %d\n", block_,
                  capacity_, index_, count);
    num_columns_ = count;
  }
  /** @brief The most residuals of one instance, for a generated evaluator's views. */
  static constexpr int kMaxResidualDim = MaxResidualDim;
  /** @brief The Jacobian's row stride. */
  static constexpr int kMaxColumns = MaxColumns;

  // ---- For the minimizer --------------------------------------------------------------------

  /** @brief Residuals written: residual_dim(), or 0 for a deactivated instance. */
  __device__ int written_residuals() const { return active_ ? residual_dim_ : 0; }
  /** @brief The instance's first residual among the problem's residuals. */
  __device__ int first_residual() const { return first_residual_; }
  /** @brief Jacobian columns written. */
  __device__ int num_columns() const { return active_ ? num_columns_ : 0; }
  /** @brief The tangent column of Jacobian column c. */
  __device__ int column(int c) const { return columns_[c]; }
  /** @brief Residual i, by value. */
  __device__ float value(int i) const { return residuals_[i]; }
  /** @brief Jacobian entry (i, c). */
  __device__ float& jacobian(int i, int c) { return jacobian_[i * MaxColumns + c]; }
  __device__ float jacobian(int i, int c) const { return jacobian_[i * MaxColumns + c]; }
  /** @brief Renumbers the block (the augmented Lagrangian maps its constraint blocks back). */
  __device__ void set_block(int block) { block_ = block; }

  /** @brief Debug builds: traps on residuals or Jacobian entries the evaluator did not write. */
  __device__ void CheckWritten() const {
#if defined(CUNLSDX_DEBUG)
    for (int i = 0; i < written_residuals(); ++i) {
      CUNLSDX_CHECK(isfinite(residuals_[i]),
                    "residual %d of block %d, instance %d not written (or not finite)\n", i,
                    block_, index_);
      for (int c = 0; want_jacobian_ && c < num_columns_; ++c) {
        CUNLSDX_CHECK(isfinite(jacobian_[i * MaxColumns + c]),
                      "Jacobian entry (%d, %d) of block %d, instance %d not written (or not "
                      "finite)\n",
                      i, c, block_, index_);
      }
    }
#endif
  }

 private:
  float residuals_[MaxResidualDim];
  float jacobian_[MaxResidualDim * MaxColumns];
  int columns_[MaxColumns];
  int block_;
  int index_;
  int first_residual_;
  int residual_dim_;
  int capacity_;
  int num_columns_;
  bool want_jacobian_;
  bool active_;
};

}  // namespace detail

/** @brief The Linearization an evaluator of `Shape` receives (see detail::Linearization). */
template <class Shape>
using Linearization =
    detail::Linearization<typename Shape::StateList, Shape::max_residual_dim, Shape::max_columns>;

}  // namespace cunlsdx
