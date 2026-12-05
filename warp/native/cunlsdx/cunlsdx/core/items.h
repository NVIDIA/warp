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
 * @file items.h
 * @brief The linearization layout: what every factor primitive reads and writes. Plain data,
 * usable from host code, device code and NVRTC.
 *
 * A factor batch has N factors (measurements), each reading B states and producing m residuals
 * whose Jacobian has J = sum of the states' tangent sizes columns. One call evaluates n
 * **items**; item t evaluates factor f(t) at its own B states and writes its own rows:
 *
 *   - f(t) = factor_ids[t], or t % N without factor_ids (n = k N evaluates the batch k times);
 *   - state b of item t: state_pointers[t * B + b] (each state stored as its ambient floats);
 *   - residuals[t * m + r], r in [0, m);
 *   - Jacobian: row-major m x J block at jacobians[t * m * J], element (r, c) at
 *     jacobians[(t * m + r) * J + c], columns state by state; null when not requested.
 *
 * Measurements are indexed by f(t), everything else by t. cuNLS's FactorBatch::Evaluate has the
 * same contract, so cuNLS batches, cuNLSDx primitives and user kernels all interoperate.
 */

#pragma once

#if defined(__CUDACC__)
#define CUNLSDX_HD __host__ __device__
#else
#define CUNLSDX_HD
#endif

namespace cunlsdx {

/** @brief The items of one factor evaluation (see the file comment). */
struct FactorItems {
  int num_items = 0;                             ///< n: items to evaluate.
  int num_factors = 0;                           ///< N: factors (measurements) in the batch.
  const int *factor_ids = nullptr;               ///< f(t) per item, or null for t % N.
  float const *const *state_pointers = nullptr;  ///< n * B state pointers.
  float *residuals = nullptr;                    ///< n * m residuals.
  float *jacobians = nullptr;                    ///< n * m * J Jacobian entries, or null.

  /**
   * @brief The factor (measurement) an item evaluates.
   * @param item [in] The item, in [0, num_items).
   * @return factor_ids[item], or item % num_factors without factor_ids.
   */
  CUNLSDX_HD int Factor(int item) const {
    if (factor_ids != nullptr) return factor_ids[item];
    return item < num_factors ? item : item % num_factors;
  }
};

}  // namespace cunlsdx
