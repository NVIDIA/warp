/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file factor.cuh
 * @brief What a factor writes: one instance's residuals and Jacobian, through its Linearization,
 * and the robust losses it may apply.
 *
 *   struct Reprojection {
 *     __device__ float linearize(int index, int k, const float* x,
 *                                cunlsdx::Linearization<Shape>& out) const {
 *       auto pose = out.state(0);               // its tangent columns: a residual dim x 6 view
 *       out.residual(0) = u - pixel_u;  out.residual(1) = v - pixel_v;
 *       if (out.want_jacobian()) { pose(0, 0) = ...; }
 *       return out.finish(cunlsdx::loss::Huber{1.f});   // or return out.deactivate();
 *     }
 *   };
 *
 * With CUNLSDX_DEBUG defined, every index is checked, unwritten residuals and Jacobian entries are
 * reported, and a violation prints the instance and traps.
 */

#pragma once

#include "cunlsdx/detail/linearization_data.cuh"
#include "cunlsdx/detail/shape_lists.cuh"

namespace cunlsdx {

/**
 * @brief Robust losses. A loss ρ(s) of the squared residual norm s = |r|² enters the cost as ½ρ(s);
 * finish(loss) scales the residuals and the Jacobian by √ρ'(s) (iteratively reweighted least
 * squares, which is what Ceres's correction reduces to for losses with ρ'' <= 0, as all of these
 * have).
 */
namespace loss {

/** @brief ρ(s) and the row scale √ρ'(s). */
struct Weight {
  float rho;
  float scale;
};

/** @brief No robust loss: ρ(s) = s. */
struct Trivial {
  __host__ __device__ Weight operator()(float s) const { return {s, 1.f}; }
};

// The losses are written in u = |r| / a, never forming a² or s / a², so they stay finite (and
// exact to float32 precision) over float32's whole range of residuals and scales.

/** @brief Huber with threshold a: quadratic for |r| <= a, linear beyond. */
struct Huber {
  float a;
  __host__ __device__ Weight operator()(float s) const {
    const float r = sqrtf(s);
    if (r <= a) {
      return {s, 1.f};
    }
    return {a * (2.f * r - a), sqrtf(a) / sqrtf(r)};  // √(a/r): a/r alone may underflow
  }
};

/** @brief Cauchy with scale a: ρ(s) = a² log(1 + s/a²). */
struct Cauchy {
  float a;
  __host__ __device__ Weight operator()(float s) const {
    const float r = sqrtf(s);
    const float log_u = logf(r) - logf(a);  // log u, finite even where u = r / a overflows
    if (log_u < -6.9f) {  // u < 1e-3: ρ = s (1 - u²/2 + ...) is s to float32 precision
      return {s, 1.f};
    }
    if (log_u < 41.4f) {  // u < 1e18: ρ = s · log(1 + u²) / u²
      const float u = r / a;
      const float t = u * u;
      return {s * (log1pf(t) / t), 1.f / sqrtf(1.f + t)};
    }
    return {2.f * a * (a * log_u), a / r};  // log(1 + u²) = 2 log u; s finite: a² is small
  }
};

/** @brief Soft L1 with scale a: ρ(s) = 2a²(√(1 + s/a²) - 1), as 2s / (√(1 + s/a²) + 1) (no
 * cancellation for small s). */
struct SoftL1 {
  float a;
  __host__ __device__ Weight operator()(float s) const {
    const float r = sqrtf(s);
    const float root = hypotf(1.f, r / a);  // √(1 + u²) without overflow
    if (isinf(root)) {
      return {2.f * r * a, sqrtf(a) / sqrtf(r)};  // |r| ≫ a: ρ → 2|r|a, √ρ' → √(a/|r|)
    }
    return {2.f * (s / (root + 1.f)), 1.f / sqrtf(root)};
  }
};

/** @brief Arctan with scale a: ρ(s) = a atan(s / a), bounded by aπ/2. */
struct Arctan {
  float a;
  __host__ __device__ Weight operator()(float s) const {
    const float ratio = s / a;
    return {a * atanf(ratio), 1.f / hypotf(1.f, ratio)};
  }
};

}  // namespace loss

namespace detail {

struct LinearizationAccess;

/** @brief See Linearization<Shape> below. */
template <class StateList, int MaxResidualDim, int MaxColumns>
class LinearizationOf {
  using Data = LinearizationData<MaxResidualDim, MaxColumns>;

 public:
  /** @brief The Jacobian columns of one state (or a range of columns): entry (residual, column),
   * the column counted within the view. */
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
    friend class LinearizationOf;
    __device__ Columns(float* jacobian, int count, int residual_dim)
        : jacobian_(jacobian), count_(count), residual_dim_(residual_dim) {}
    float* jacobian_;
    int count_;
    int residual_dim_;
  };

  /** @brief The instance's block in Factors<...> (in a constraint: in Constraints<...>). */
  __device__ int block() const { return data_.block; }
  /** @brief The instance's index within its block. */
  __device__ int index() const { return data_.index; }
  /** @brief Residuals of this instance (its block's ResidualDim). */
  __device__ int residual_dim() const { return data_.residual_dim; }
  /** @brief False on passes that need only the residuals: skip the Jacobian. */
  __device__ bool want_jacobian() const { return data_.want_jacobian; }

  /** @brief Residual i (i < residual_dim()). */
  __device__ float& residual(int i) {
    CUNLSDX_CHECK(i >= 0 && i < data_.residual_dim,
                  "residual %d outside [0, %d) (block %d, index %d)\n", i, data_.residual_dim,
                  data_.block, data_.index);
    return data_.residuals[i];
  }

  /** @brief Appends the tangent columns of state s and returns them as a view. */
  __device__ Columns state(int s) {
    CUNLSDX_CHECK(s >= 0 && s < StateList::count, "state %d outside [0, %d) (block %d, index %d)\n",
                  s, StateList::count, data_.block, data_.index);
    const StateLocation l = StateList::Locate(s);
    return columns(l.tangent_offset, l.tangent);
  }

  /** @brief Appends tangent columns [first, first + count) and returns them as a view (for
   * factors not organised by states). */
  __device__ Columns columns(int first, int count) {
    CUNLSDX_CHECK(data_.num_columns + count <= data_.capacity,
                  "block %d spans %d Jacobian columns but instance %d uses more\n", data_.block,
                  data_.capacity, data_.index);
    CUNLSDX_CHECK(first >= 0 && first + count <= StateList::tangent,
                  "columns [%d, %d) outside the %d tangent coordinates\n", first, first + count,
                  StateList::tangent);
    for (int c = 0; c < count; ++c) {
      data_.columns[data_.num_columns + c] = first + c;
    }
    const Columns view(data_.jacobian + data_.num_columns, count, data_.residual_dim);
    data_.num_columns += count;
    return view;
  }

  /** @brief Switches this instance off: no residuals. Returns its cost, 0. */
  __device__ float deactivate() {
    data_.active = false;
    return 0.f;
  }

  /**
   * @brief Applies a robust loss: residuals and Jacobian scaled by √ρ'(|r|²). Returns the
   * instance's cost ½ρ(|r|²); without a loss, ½|r|².
   */
  template <class Loss = loss::Trivial>
  __device__ float finish(Loss loss = Loss{}) {
    float squared = 0.f;
    for (int i = 0; i < data_.residual_dim; ++i) {
      squared += data_.residuals[i] * data_.residuals[i];
    }
    const loss::Weight w = loss(squared);
    if (w.scale != 1.f) {
      for (int i = 0; i < data_.residual_dim; ++i) {
        data_.residuals[i] *= w.scale;
        for (int c = 0; data_.want_jacobian && c < data_.num_columns; ++c) {
          data_.J(i, c) *= w.scale;
        }
      }
    }
    return 0.5f * w.rho;
  }

 private:
  friend struct LinearizationAccess;
  __device__ LinearizationOf(int block, int index, int first_residual, int residual_dim,
                             int columns, bool want_jacobian)
      : data_(block, index, first_residual, residual_dim, columns, want_jacobian) {}
  Data data_;
};

/** @brief The minimizer's (and generated code's) access to a Linearization's storage. */
struct LinearizationAccess {
  /** @brief A Linearization for one instance (see LinearizationData's constructor). */
  template <class L>
  static __device__ L Make(int block, int index, int first_residual, int residual_dim, int columns,
                           bool want_jacobian) {
    return L(block, index, first_residual, residual_dim, columns, want_jacobian);
  }
  template <class L>
  static __device__ auto& Data(L& out) {
    return out.data_;
  }
  template <class L>
  static __device__ const auto& Data(const L& out) {
    return out.data_;
  }
};

}  // namespace detail

/**
 * @brief What a factor of a problem of `Shape` writes into: one instance's residuals and, through
 * state() views, the Jacobian over just the columns it touches. The minimizer creates it, already
 * knowing the instance's block, residuals and column capacity, and places the result.
 */
template <class Shape>
using Linearization = detail::LinearizationOf<typename Shape::StateList, Shape::max_residual_dim,
                                              Shape::max_columns>;

}  // namespace cunlsdx
