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
 *
 * One function per kind, one factor per call, any thread mapping; inputs and outputs may live in
 * any memory.
 */

#pragma once

namespace cunlsdx {
namespace factor {

/**
 * @brief The box-bound rows of one factor: x_i - upper_i (row i) and lower_i - x_i (row dim + i),
 * with Jacobian rows e_iᵀ and -e_iᵀ. Every row is <= 0 when lower <= x <= upper.
 *
 * @param state [in] `dim` floats: the vector state x.
 * @param lower [in] `dim` floats: the lower bounds.
 * @param upper [in] `dim` floats: the upper bounds.
 * @param dim [in] Vector size of the state (>= 1).
 * @param residual [out] 2 dim floats: the upper rows, then the lower rows.
 * @param jacobian [out] 2 dim x dim floats, row-major; or nullptr to skip the Jacobian.
 */
__device__ __forceinline__ void BoxBoundLinearize(const float *state, const float *lower,
                                                  const float *upper, int dim, float *residual,
                                                  float *jacobian) {
  for (int i = 0; i < dim; ++i) {
    residual[i] = state[i] - upper[i];
    residual[dim + i] = lower[i] - state[i];
  }
  if (jacobian != nullptr) {
    for (int i = 0; i < dim; ++i) {
      for (int c = 0; c < dim; ++c) {
        jacobian[i * dim + c] = c == i ? 1.f : 0.f;
        jacobian[(dim + i) * dim + c] = c == i ? -1.f : 0.f;
      }
    }
  }
}

/**
 * @brief The half-space row of one factor: residual = aᵀ x - b, Jacobian aᵀ. The row is <= 0
 * inside the half-space aᵀ x <= b.
 *
 * @param state [in] `dim` floats: the vector state x.
 * @param normal [in] `dim` floats: the normal a.
 * @param offset [in] The offset b.
 * @param dim [in] Vector size of the state (>= 1).
 * @param residual [out] 1 float: aᵀ x - b.
 * @param jacobian [out] 1 x dim floats: aᵀ; or nullptr to skip the Jacobian.
 */
__device__ __forceinline__ void HalfspaceLinearize(const float *state, const float *normal,
                                                   float offset, int dim, float *residual,
                                                   float *jacobian) {
  float r = -offset;
  for (int c = 0; c < dim; ++c) {
    r += normal[c] * state[c];
  }
  residual[0] = r;
  if (jacobian != nullptr) {
    for (int c = 0; c < dim; ++c) {
      jacobian[c] = normal[c];
    }
  }
}

}  // namespace factor
}  // namespace cunlsdx
