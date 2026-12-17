/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file block.cuh
 * @brief The threads that solve one problem (a "group") and their collectives: lane-strided
 * loops, barriers and deterministic reductions. BlockGroup is a whole thread block, ThreadGroup a
 * single thread. Minimizer internals are written once against this interface; every thread of a
 * group must call the collectives.
 */

#pragma once

namespace cunlsdx {
namespace detail {

/** @brief One problem per thread block of BlockDim threads. */
template <int BlockDim>
struct BlockGroup {
  /** @brief Threads in the group. */
  static constexpr int size = BlockDim;

  /** @brief This thread's index within the block. */
  static __device__ int Lane() { return static_cast<int>(threadIdx.x); }

  /** @brief Barrier for the block; shared-memory writes before it are visible after it. */
  static __device__ void Sync() { __syncthreads(); }

  /** @brief Calls f(i) for i in [0, count), items spread round-robin across the lanes. */
  template <class F>
  static __device__ void ForEach(int count, F&& f) {
    for (int i = Lane(); i < count; i += BlockDim) {
      f(i);
    }
  }

  /** @brief Fills `count` floats with `value`, then synchronizes. */
  static __device__ void Fill(float* data, int count, float value) {
    ForEach(count, [&](int i) { data[i] = value; });
    Sync();
  }

  /** @brief Copies `count` floats, then synchronizes. */
  static __device__ void Copy(const float* from, float* to, int count) {
    ForEach(count, [&](int i) { to[i] = from[i]; });
    Sync();
  }

  /**
   * @brief Sum of one value per lane, returned to every lane. A fixed-order tree, so the result
   * is bitwise reproducible. `buffer` holds BlockDim floats of shared memory.
   */
  static __device__ float Sum(float value, float* buffer) {
    return Reduce(value, buffer, [](float a, float b) { return a + b; });
  }

  /** @brief Maximum of one value per lane, returned to every lane (see Sum). */
  static __device__ float Max(float value, float* buffer) {
    return Reduce(value, buffer, [](float a, float b) { return fmaxf(a, b); });
  }

  /**
   * @brief *address += value, safe against other lanes adding to the same address. When the
   * whole warp adds to one address (problems whose instances all touch the same columns), the
   * warp sums first and one lane adds: one atomic instead of 32 contending ones.
   */
  static __device__ void Add(float* address, float value) {
    constexpr unsigned kFullWarp = 0xffffffffu;
    if (__activemask() == kFullWarp &&
        __match_any_sync(kFullWarp, reinterpret_cast<unsigned long long>(address)) == kFullWarp) {
      for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_xor_sync(kFullWarp, value, offset);
      }
      if ((Lane() & 31) == 0) {
        atomicAdd(address, value);
      }
      return;
    }
    atomicAdd(address, value);
  }

  /** @brief Whether `predicate` holds on every lane; also a barrier. */
  static __device__ bool All(bool predicate) { return __syncthreads_and(predicate) != 0; }

  /** @brief Whether `predicate` holds on some lane; also a barrier. */
  static __device__ bool Any(bool predicate) { return __syncthreads_or(predicate) != 0; }

 private:
  /** @brief The largest power of two <= BlockDim: the width of the reduction tree. */
  static constexpr int kTreeWidth = BlockDim >= 512   ? 512
                                    : BlockDim >= 256 ? 256
                                    : BlockDim >= 128 ? 128
                                    : BlockDim >= 64  ? 64
                                                      : 32;

  /** @brief Fixed-order reduction: lanes past the tree width fold in first, then the tree. */
  template <class Op>
  static __device__ float Reduce(float value, float* buffer, Op op) {
    buffer[Lane()] = value;
    Sync();
    if (Lane() < BlockDim - kTreeWidth) {
      buffer[Lane()] = op(buffer[Lane()], buffer[Lane() + kTreeWidth]);
    }
    Sync();
    for (int stride = kTreeWidth / 2; stride > 0; stride /= 2) {
      if (Lane() < stride) {
        buffer[Lane()] = op(buffer[Lane()], buffer[Lane() + stride]);
      }
      Sync();
    }
    const float result = buffer[0];
    Sync();  // buffer may be reused right after
    return result;
  }
};

/** @brief One problem per thread: loops are serial, barriers vanish, reductions are the value. */
struct ThreadGroup {
  static constexpr int size = 1;

  static __device__ int Lane() { return 0; }
  static __device__ void Sync() {}

  template <class F>
  static __device__ void ForEach(int count, F&& f) {
    for (int i = 0; i < count; ++i) {
      f(i);
    }
  }

  static __device__ void Fill(float* data, int count, float value) {
    ForEach(count, [&](int i) { data[i] = value; });
  }
  static __device__ void Copy(const float* from, float* to, int count) {
    ForEach(count, [&](int i) { to[i] = from[i]; });
  }
  static __device__ void Add(float* address, float value) { *address += value; }
  static __device__ float Sum(float value, float*) { return value; }
  static __device__ float Max(float value, float*) { return value; }
  static __device__ bool All(bool predicate) { return predicate; }
  static __device__ bool Any(bool predicate) { return predicate; }
};

}  // namespace detail
}  // namespace cunlsdx
