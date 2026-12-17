/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file vector.cuh
 * @brief R^N: Euclidean states. Storage and tangent: N floats, x ⊞ δ = x + δ. The group
 * operation is addition. (No Act: a vector does not transform points.)
 */

#pragma once

#include "cunlsdx/detail/rotation.cuh"

namespace cunlsdx {

template <int N>
struct Vector {
  static_assert(N > 0, "Vector<N>: N must be positive");
  static constexpr int kAmbient = N;
  static constexpr int kTangent = N;
  /** @brief x ⊞ δ = x + δ coordinate-wise: box bounds apply (BoxBounds). */
  static constexpr bool kEuclidean = true;

  static CUNLSDX_HOST_DEVICE void Plus(const float* x, const float* delta, float* y) {
    for (int i = 0; i < N; ++i) {
      y[i] = x[i] + delta[i];
    }
  }
  static CUNLSDX_HOST_DEVICE void Minus(const float* y, const float* x, float* delta) {
    for (int i = 0; i < N; ++i) {
      delta[i] = y[i] - x[i];
    }
  }
  static CUNLSDX_HOST_DEVICE void Compose(const float* a, const float* b, float* c) {
    Plus(a, b, c);
  }
  static CUNLSDX_HOST_DEVICE void Inverse(const float* a, float* b) {
    for (int i = 0; i < N; ++i) {
      b[i] = -a[i];
    }
  }
  /** @brief J = I (N × N). */
  static CUNLSDX_HOST_DEVICE void MinusJacobian(const float*, const float*, float* J) {
    for (int i = 0; i < N * N; ++i) {
      J[i] = i % (N + 1) == 0 ? 1.f : 0.f;
    }
  }
};

}  // namespace cunlsdx
