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
 * @file bound.cuh
 * @brief Inequality-constraint rows (<= 0) on vector states: box bounds (lower <= x <= upper as
 * x - upper <= 0 and lower - x <= 0) and half-spaces (aᵀ x - b <= 0). Device code only: compiles
 * with NVRTC.
 */

#pragma once

#include "cunlsdx/core/items.h"

namespace cunlsdx {
namespace factor {

/**
 * @brief The two box-bound rows of one component of one item: x_i - upper_i and lower_i - x_i.
 *
 * One thread per (item, component): flat_index = item dim + i. Writes row i (x_i - upper_i) and row
 * dim + i (lower_i - x_i) of the item's 2 dim residuals and, when items.jacobians is not nullptr,
 * the matching Jacobian rows e_iᵀ and -e_iᵀ (2 dim x dim per item). items.residuals must not be
 * nullptr. Both rows are <= 0 when lower_i <= x_i <= upper_i.
 *
 * @param items [in] The batch (FactorItems layout, one vector state of `dim` floats per item); its
 *        residuals and jacobians pointers are written through.
 * @param lower [in] `dim` floats per factor: the lower bounds, indexed by items.Factor(item).
 * @param upper [in] `dim` floats per factor: the upper bounds, indexed by items.Factor(item).
 * @param dim [in] Vector size of the state (>= 1).
 * @param flat_index [in] item dim + i, in [0, items.num_items dim).
 */
__device__ __forceinline__ void BoundComponent(const FactorItems &items, const float *lower,
                                               const float *upper, int dim, size_t flat_index) {
  float *values = items.residuals;
  float *jacobians = items.jacobians;
  const int item = static_cast<int>(flat_index / dim);
  const int i = static_cast<int>(flat_index % dim);
  const int f = items.Factor(item);
  const float x = items.state_pointers[item][i];
  const size_t bound = static_cast<size_t>(f) * dim + i;
  const size_t row_upper = static_cast<size_t>(item) * 2 * dim + i;
  const size_t row_lower = row_upper + dim;
  values[row_upper] = x - upper[bound];
  values[row_lower] = lower[bound] - x;
  if (jacobians != nullptr) {
    float *ju = jacobians + row_upper * dim;
    float *jl = jacobians + row_lower * dim;
    for (int c = 0; c < dim; ++c) {
      ju[c] = c == i ? 1.f : 0.f;
      jl[c] = c == i ? -1.f : 0.f;
    }
  }
}

/**
 * @brief The half-space row of one item: residual = aᵀ x - b, Jacobian aᵀ.
 *
 * One thread per item. Writes items.residuals[item] (must not be nullptr) and, when items.jacobians
 * is not nullptr, the 1 x dim row at items.jacobians[dim item]. The row is <= 0 inside the
 * half-space aᵀ x <= b.
 *
 * @param items [in] The batch (FactorItems layout, one vector state of `dim` floats per item); its
 *        residuals and jacobians pointers are written through.
 * @param normals [in] `dim` floats per factor: the normal a, indexed by items.Factor(item).
 * @param offsets [in] 1 float per factor: the offset b.
 * @param dim [in] Vector size of the state (>= 1).
 * @param item [in] Item index in [0, items.num_items).
 */
__device__ __forceinline__ void HalfspaceItem(const FactorItems &items, const float *normals,
                                              const float *offsets, int dim, size_t item) {
  const int f = items.Factor(static_cast<int>(item));
  const float *x = items.state_pointers[item];
  const float *a = normals + static_cast<size_t>(f) * dim;
  float r = -offsets[f];
  for (int c = 0; c < dim; ++c) r += a[c] * x[c];
  items.residuals[item] = r;
  if (items.jacobians != nullptr) {
    for (int c = 0; c < dim; ++c) items.jacobians[item * dim + c] = a[c];
  }
}

}  // namespace factor
}  // namespace cunlsdx
