/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file bounds.cuh
 * @brief Box bounds of a problem's tangent coordinates (problem.cuh): BoxBounds from arrays, or
 * NoBounds. Any type with
 *
 *   __device__ cunlsdx::Bound bound(int index, int i, const float* x) const;
 *
 * works too: the bounds of tangent coordinate i of problem `index` and its current value in x
 * (the storage floats of all states). Unbounded coordinates return ±infinity. The minimizers hold
 * bounded coordinates inside their box with a projected active set.
 */

#pragma once

#include "cunlsdx/config.cuh"
#include "cunlsdx/shape.cuh"

namespace cunlsdx {

/** @brief The box bounds of one tangent coordinate and its current value. */
struct Bound {
  float lower;
  float upper;
  float value;
};

/** @brief A problem without bounds. */
struct NoBounds {};

/**
 * @brief Bounds from two arrays of Shape::tangent floats, shared by all problems (stride 0) or
 * one pair per problem (stride Shape::tangent). Bounds apply to Euclidean states (Vector<N>);
 * coordinates of other manifolds are unbounded whatever the arrays hold.
 */
template <class Shape>
struct BoxBounds {
  const float* lower;  ///< Lower bounds (may be -infinity).
  const float* upper;  ///< Upper bounds (may be +infinity).
  int stride = 0;      ///< Floats between two problems' bounds: 0 (shared) or Shape::tangent.

  __device__ Bound bound(int index, int i, const float* x) const {
    const detail::StateLocation l = Shape::StateList::LocateTangent(i);
    if (l.ambient != l.tangent) {
      return {-Infinity(), Infinity(), 0.f};
    }
    const int at = index * stride + i;
    return {lower[at], upper[at], x[l.ambient_offset + (i - l.tangent_offset)]};
  }
};

}  // namespace cunlsdx
