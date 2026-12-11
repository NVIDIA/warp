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
 * @file bounds.cuh
 * @brief Box bounds lower <= x <= upper on the components of vector states: the projection
 * after a step, and the active-set rule that holds a component at its bound. Device code only:
 * compiles with NVRTC.
 *
 * An engine with bounded components, per iteration:
 *   1. before the solve, every component with HeldAtBound(x, lower, upper, -g_i) keeps its
 *      bound: its row and column of the normal equations become the identity's and g_i = 0, so
 *      its step is zero;
 *   2. after the solve, x ⊞ δ is projected: ProjectToBox (manifold::VectorPlus does it when
 *      given bounds).
 * An unbounded side is ±inf.
 */

#pragma once

namespace cunlsdx {
namespace manifold {

/**
 * @brief One component projected onto its box.
 * @param x [in] The component's value.
 * @param lower [in] Lower bound (-inf: unbounded).
 * @param upper [in] Upper bound (+inf: unbounded), >= lower.
 * @return min(max(x, lower), upper).
 */
__device__ inline float ProjectToBox(float x, float lower, float upper) {
  return fminf(fmaxf(x, lower), upper);
}

/**
 * @brief Whether a bounded component is held at its bound for the next solve (the active set).
 *
 * Held when it sits at a bound (within a relative 1e-6, which catches the round-off of a
 * projection) and the descent direction of its row points out of the box. For a held component
 * the engine makes its row and column of the normal equations the identity's and sets g_i = 0,
 * so its step is zero.
 *
 * @param x [in] The component's current value.
 * @param lower [in] Lower bound (-inf: unbounded).
 * @param upper [in] Upper bound (+inf: unbounded).
 * @param descent_direction [in] -g_i: minus the component's gradient entry.
 * @return True if the component keeps its bound in the next solve.
 */
__device__ inline bool HeldAtBound(float x, float lower, float upper, float descent_direction) {
  const bool at_lower = x <= lower + 1e-6f * (1.f + fabsf(lower));
  const bool at_upper = x >= upper - 1e-6f * (1.f + fabsf(upper));
  return (at_lower && descent_direction <= 0.f) || (at_upper && descent_direction >= 0.f);
}

}  // namespace manifold
}  // namespace cunlsdx
