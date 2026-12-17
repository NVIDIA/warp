/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file states.cuh
 * @brief Where a problem's states live (problem.cuh): StateArrays, one array per state block. Any
 * type with
 *
 *   __device__ void load(int index, int s, float* x) const;         // state s into x
 *   __device__ void store(int index, int s, const float* x) const;  // x into state s
 *   __device__ void plus(int s, const float* x, const float* delta, float* y) const;  // optional
 *
 * works too: x holds the storage floats of all states (state s at
 * Shape::StateList::Locate(s).ambient_offset), `index` is the problem in the batch. plus(), if
 * present, replaces the manifolds' Plus (for manifolds the Shape knows only by size, Dims<a, t>).
 */

#pragma once

#include "cunlsdx/shape.cuh"

namespace cunlsdx {

/**
 * @brief One array per StateBlock, each holding (problems, Count, Manifold::kAmbient) floats:
 * the layout of a Warp array of the manifold's type with one row per problem.
 *
 *   cunlsdx::StateArrays<Shape> states{{poses, points}};   // in StateBlock order
 */
template <class Shape>
struct StateArrays {
  float* data[Shape::StateList::blocks];  ///< One array per state block.

  __device__ void load(int index, int s, float* x) const {
    const detail::StateLocation l = Shape::StateList::Locate(s);
    const float* from = data[l.block] + (index * l.count + l.slot) * l.ambient;
    for (int i = 0; i < l.ambient; ++i) {
      x[l.ambient_offset + i] = from[i];
    }
  }

  __device__ void store(int index, int s, const float* x) const {
    const detail::StateLocation l = Shape::StateList::Locate(s);
    float* to = data[l.block] + (index * l.count + l.slot) * l.ambient;
    for (int i = 0; i < l.ambient; ++i) {
      to[i] = x[l.ambient_offset + i];
    }
  }
};

}  // namespace cunlsdx
