/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file evaluator.cuh
 * @brief The evaluator contract: the problem-specific code a minimizer calls, and the view it
 * writes one instance's rows into.
 *
 * An evaluator describes one problem structure. The minimizer owns the loop, the scratch memory
 * and the thread mapping; it calls the evaluator for one state or one factor instance at a time,
 * spread across the threads of the group. Every member is const and must not synchronize.
 *
 *   struct MyEvaluator {
 *     using Shape = cunlsdx::Shape<...>;                           // sizes (shape.cuh)
 *
 *     // State s of problem p: copy its storage floats into / out of x (all states' storage).
 *     __device__ void load(int p, int s, float* x) const;
 *     __device__ void store(int p, int s, const float* x) const;
 *
 *     // State s: y = x ⊞ δ on its manifold (x, y: storage; delta: tangent of all states).
 *     __device__ void plus(int s, const float* x, const float* delta, float* y) const;
 *
 *     // Objective factor instance f of problem p at x: describe and write its block (see
 *     // Linearization) with the loss applied, and return its cost ½ρ(|r|²). An inactive instance
 *     // sets num_rows = 0 and returns 0.
 *     __device__ float linearize(int p, int f, const float* x, cunlsdx::Linearization& out) const;
 *
 *     // Only with Shape::constraints > 0 (AugmentedLagrangian): constraint instance c of problem
 *     // p at x. Writes raw values c(x) and their Jacobian block; first_row counts from the first
 *     // constraint row (equalities first, then inequalities). Inactive: num_rows = 0.
 *     __device__ void constrain(int p, int c, const float* x, cunlsdx::Linearization& out) const;
 *
 *     // Only with Shape::bounded: the box bounds of tangent coordinate i and its current value
 *     // in x. Unbounded coordinates return ±infinity.
 *     __device__ cunlsdx::Bound bound(int p, int i, const float* x) const;
 *   };
 */

#pragma once

namespace cunlsdx {

/**
 * @brief One instance's block: its rows, and the Jacobian over only the columns it touches.
 *
 * The evaluator sets first_row, num_rows and num_columns, writes residuals[0, num_rows), the
 * global tangent column of each of its columns into columns[0, num_columns), and, if
 * want_jacobian, the block jacobian_at(row, column) for row < num_rows, column < num_columns.
 * The minimizer places the block (dense J, or straight into H and g).
 */
struct Linearization {
  float* residuals;    ///< MaxRows floats: this instance's rows.
  float* jacobian;     ///< MaxRows × MaxColumns floats, row-major with stride max_columns.
  int* columns;        ///< MaxColumns ints: the global tangent column of each block column.
  int max_columns;     ///< The row stride of `jacobian` (Shape::max_columns).
  bool want_jacobian;  ///< False on passes that need only the residuals.
  int first_row;       ///< Set by the evaluator: the instance's first row in the problem.
  int num_rows;        ///< Set by the evaluator: rows written (0 for an inactive instance).
  int num_columns;     ///< Set by the evaluator: block columns written.

  /** @brief Entry (row, column) of the block (column counts within the block). */
  __device__ float& jacobian_at(int row, int column) const {
    return jacobian[row * max_columns + column];
  }
};

/** @brief The box bounds of one tangent coordinate and its current value. */
struct Bound {
  float lower;
  float upper;
  float value;
};

}  // namespace cunlsdx
