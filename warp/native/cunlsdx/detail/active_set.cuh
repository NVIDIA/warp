/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file active_set.cuh
 * @brief Box bounds on tangent coordinates by a projected active set, in every minimizer:
 *   1. a coordinate at a bound whose descent direction points outward is held (δ_i = 0);
 *   2. after a solve, coordinates the step pushes through a bound are held onto that bound
 *      (δ_i = bound - x_i) and the free coordinates are solved again (a few times at most);
 *   3. the final step is clamped so x ⊞ δ stays inside the box.
 * Problems whose problem has no bound() member compile none of this.
 */

#pragma once

#include "cunlsdx/problem.cuh"
#include "cunlsdx/detail/block.cuh"
#include "cunlsdx/detail/workspace.cuh"

namespace cunlsdx {
namespace detail {

template <class Space, class Group>
struct ActiveSet {
  static constexpr int n = Space::n;

  /** @brief Clears the held set (unbounded problems call only this). */
  static __device__ void Release(Space& ws) {
    Group::Fill(ws.held, n, 0.f);
    Group::Fill(ws.fixed, n, 0.f);
  }

  /** @brief Reads bounds and current values at ws.x, and holds coordinates pushed outward. */
  template <class P>
  static __device__ void HoldActive(const P& problem, int index,
                                    Space& ws) {
    Group::ForEach(n, [&](int i) {
      const Bound b = problem.bound(index, i, ws.x);
      ws.lower[i] = b.lower;
      ws.upper[i] = b.upper;
      ws.value[i] = b.value;
      // Descent moves along -g: at the lower bound g > 0 pushes down, at the upper g < 0 up.
      const bool at_lower = b.value <= b.lower && ws.gradient[i] > 0.f;
      const bool at_upper = b.value >= b.upper && ws.gradient[i] < 0.f;
      ws.held[i] = at_lower || at_upper ? 1.f : 0.f;
      ws.fixed[i] = 0.f;
    });
    Group::Sync();
  }

  /** @brief Holds every free coordinate that ws.step pushes through a bound onto that bound. */
  static __device__ bool HoldCrossings(Space& ws) {
    bool crossed = false;
    Group::ForEach(n, [&](int i) {
      const float moved = ws.value[i] + ws.step[i];
      if (ws.held[i] == 0.f && (moved < ws.lower[i] || moved > ws.upper[i])) {
        ws.held[i] = 1.f;
        ws.fixed[i] = fminf(fmaxf(moved, ws.lower[i]), ws.upper[i]) - ws.value[i];
        crossed = true;
      }
    });
    return Group::Any(crossed);
  }

  /** @brief Shortens each component of ws.step so the coordinate stays inside its box. */
  static __device__ void Clamp(Space& ws) {
    Group::ForEach(n, [&](int i) {
      const float moved = fminf(fmaxf(ws.value[i] + ws.step[i], ws.lower[i]), ws.upper[i]);
      ws.step[i] = moved - ws.value[i];
    });
    Group::Sync();
  }
};

}  // namespace detail
}  // namespace cunlsdx
