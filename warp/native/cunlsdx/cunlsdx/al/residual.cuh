/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * @file residual.cuh
 * @brief Augmented Lagrangian (AL), inner solve: constraint rows turned into least-squares
 * residuals. Device code only: compiles with NVRTC.
 *
 * A constraint row with value c, multiplier λ and penalty ρ becomes the residual √ρ (c + λ/ρ):
 * minimizing ½ Σ of its square is the AL subproblem of the row (up to a constant). An inequality
 * row (c <= 0) whose c + λ/ρ <= 0 is inactive: its residual and Jacobian row become zero.
 * `constraint_scale` multiplies c first (1 for c itself, -1 to turn c >= 0 into -c <= 0).
 * After the inner solve, al/outer.cuh updates λ and ρ.
 */

#pragma once

#include "cunlsdx/core/items.h"

namespace cunlsdx {
namespace al {

/**
 * @brief Turns one item's constraint rows into AL residuals, in place, on the calling thread:
 * values[i] (c_i) becomes √ρ (constraint_scale · c_i + λ_i/ρ), and Jacobian row i is multiplied
 * by constraint_scale · √ρ. An inequality row with constraint_scale · c_i + λ_i/ρ <= 0 is
 * inactive: its residual and Jacobian row become zero.
 *
 * Call it in the inner solve's linearization, after computing the constraint values and their
 * Jacobian, and before the item's cost and normal-equation terms.
 *
 * @param values [in,out] num_rows floats: in, the constraint values c; out, the AL residuals.
 * @param jacobian [in,out] num_rows x num_columns floats, row-major: in, ∂c/∂x; out, the
 *        residuals' Jacobian. nullptr when only residuals are needed.
 * @param num_rows [in] Constraint rows of the item.
 * @param num_columns [in] Jacobian columns (the item's tangent size); unused when jacobian is
 *        nullptr.
 * @param multipliers [in] num_rows floats: the rows' multipliers λ.
 * @param penalty [in] The item's penalty ρ (> 0).
 * @param constraint_scale [in] Multiplies c first: 1 keeps c, -1 turns c >= 0 into -c <= 0.
 * @param is_inequality [in] The rows are c <= 0 (else c = 0).
 */
__device__ inline void AugmentedLagrangianItem(float *values, float *jacobian, int num_rows,
                                               int num_columns, const float *multipliers,
                                               float penalty, float constraint_scale,
                                               bool is_inequality) {
  const float sqrt_penalty = sqrtf(penalty);
  for (int row = 0; row < num_rows; ++row) {
    const float shifted = constraint_scale * values[row] + multipliers[row] / penalty;
    const bool active = !is_inequality || shifted > 0.f;
    values[row] = active ? sqrt_penalty * shifted : 0.f;
    if (jacobian != nullptr) {
      const float row_scale = active ? constraint_scale * sqrt_penalty : 0.f;
      for (int k = 0; k < num_columns; ++k) jacobian[row * num_columns + k] *= row_scale;
    }
  }
}

/**
 * @brief AugmentedLagrangianItem for one row of a FactorItems batch, a thread per row, in place.
 *
 * Row `row_index` of the batch is row row_index % rows_per_item of item row_index /
 * rows_per_item. The multipliers and the penalty belong to the item's factor (items.Factor).
 *
 * @param items [in,out] The batch (core/items.h): items.residuals holds the constraint values
 *        c (rows_per_item per item) and becomes the AL residuals; items.jacobians (or nullptr)
 *        holds their rows, jacobian_columns floats each, scaled in place.
 * @param rows_per_item [in] Constraint rows per item.
 * @param jacobian_columns [in] Floats per Jacobian row.
 * @param is_inequality [in] The rows are c <= 0 (else c = 0).
 * @param constraint_scale [in] Multiplies c first (1, or -1 to flip c >= 0 into -c <= 0).
 * @param multipliers [in] rows_per_item floats per factor: the multipliers λ.
 * @param penalties [in] One float per factor: the penalty ρ (> 0).
 * @param row_index [in] The row this thread handles, in [0, items.num_items · rows_per_item).
 */
__device__ __forceinline__ void AugmentedLagrangianRow(const FactorItems &items, int rows_per_item,
                                                       int jacobian_columns, bool is_inequality,
                                                       float constraint_scale,
                                                       const float *multipliers,
                                                       const float *penalties, size_t row_index) {
  const int item = static_cast<int>(row_index / rows_per_item);
  const int row = static_cast<int>(row_index % rows_per_item);
  const int factor = items.Factor(item);
  const float penalty = penalties[factor];
  const float sqrt_penalty = sqrtf(penalty);
  const float multiplier = multipliers[static_cast<size_t>(factor) * rows_per_item + row];
  const float shifted = constraint_scale * items.residuals[row_index] + multiplier / penalty;
  const bool active = !is_inequality || shifted > 0.f;
  items.residuals[row_index] = active ? sqrt_penalty * shifted : 0.f;
  if (items.jacobians != nullptr) {
    const float row_scale = active ? constraint_scale * sqrt_penalty : 0.f;
    float *jacobian_row = items.jacobians + row_index * jacobian_columns;
    for (int k = 0; k < jacobian_columns; ++k) jacobian_row[k] *= row_scale;
  }
}

}  // namespace al
}  // namespace cunlsdx
