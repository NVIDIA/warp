/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file block.cuh
 * @brief The threads that solve one problem (a "group") and their collectives: lane-strided
 * loops, barriers and deterministic reductions. BlockGroup is a whole thread block, TileGroup a
 * tile of W lanes within one warp, ThreadGroup a single thread. Minimizer internals are written once against this interface; every thread of a
 * group must call the collectives.
 */

#pragma once

namespace cunlsdx {
namespace detail {

/** @brief +∞ in device code (NVRTC has no <cmath> macros). */
__device__ inline float Infinity() { return __int_as_float(0x7f800000); }

/**
 * @brief One problem per tile of W consecutive lanes of a warp (W = 4, 8, 16 or 32). Barriers
 * and reductions involve the tile's lanes only, so the other tiles of the block run (and stop)
 * independently. Reductions are shuffle butterflies: every lane gets the same, bitwise
 * reproducible result and no shared buffer is used.
 */
template <int W>
struct TileGroup {
  static constexpr int size = W;

  /** @brief This thread's index within its tile. */
  static __device__ int Lane() { return static_cast<int>(threadIdx.x) & (W - 1); }

  /** @brief The lanes of this thread's tile, as a mask over its warp. */
  static __device__ unsigned Mask() {
    if constexpr (W == 32) {
      return 0xffffffffu;
    } else {
      return ((1u << W) - 1u) << (static_cast<int>(threadIdx.x) & 31 & ~(W - 1));
    }
  }

  /** @brief Barrier for the tile; shared-memory writes before it are visible after it. */
  static __device__ void Sync() { __syncwarp(Mask()); }

  /** @brief Calls f(i) for i in [0, count), items spread round-robin across the lanes. */
  template <class F>
  static __device__ void ForEach(int count, F&& f) {
    for (int i = Lane(); i < count; i += W) {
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
   * @brief Sum of one value per lane, returned to every lane (`buffer` is unused). Also a barrier:
   * shuffles do not order memory, so the tile synchronizes first, and shared-memory writes made
   * before the reduction are visible after it (as with BlockGroup).
   */
  static __device__ float Sum(float value, float*) {
    Sync();
    for (int offset = W / 2; offset > 0; offset /= 2) {
      value += __shfl_xor_sync(Mask(), value, offset, W);
    }
    return value;
  }

  /** @brief Maximum of one value per lane, returned to every lane; also a barrier (see Sum). */
  static __device__ float Max(float value, float*) {
    Sync();
    for (int offset = W / 2; offset > 0; offset /= 2) {
      value = fmaxf(value, __shfl_xor_sync(Mask(), value, offset, W));
    }
    return value;
  }

  /** @brief K sums at once, in place (see BlockGroup::Sum). */
  template <int K>
  static __device__ void Sum(float (&values)[K], float* buffer) {
    for (int j = 0; j < K; ++j) {
      values[j] = Sum(values[j], buffer);
    }
  }

  /** @brief *address += value; when the whole tile adds to one address, it sums first. */
  static __device__ void Add(float* address, float value) {
    const unsigned mask = Mask();
    if ((__activemask() & mask) == mask &&
        __match_any_sync(mask, reinterpret_cast<unsigned long long>(address)) == mask) {
      for (int offset = W / 2; offset > 0; offset /= 2) {
        value += __shfl_xor_sync(mask, value, offset, W);
      }
      if (Lane() == 0) {
        atomicAdd(address, value);
      }
      return;
    }
    atomicAdd(address, value);
  }

  /** @brief Whether `predicate` holds on every lane of the tile; also a barrier. */
  static __device__ bool All(bool predicate) {
    Sync();
    return __all_sync(Mask(), predicate) != 0;
  }

  /** @brief Whether `predicate` holds on some lane of the tile; also a barrier. */
  static __device__ bool Any(bool predicate) {
    Sync();
    return __any_sync(Mask(), predicate) != 0;
  }
};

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
   * @brief Sum of one value per lane, returned to every lane. A fixed order (shuffles within each
   * warp, then across the warps' partial sums), so the result is bitwise reproducible.
   * `buffer` holds at least BlockDim / 32 + 1 floats of shared memory.
   */
  static __device__ float Sum(float value, float* buffer) {
    return Reduce(value, 0.f, buffer, [](float a, float b) { return a + b; });
  }

  /** @brief Maximum of one value per lane, returned to every lane (see Sum). */
  static __device__ float Max(float value, float* buffer) {
    return Reduce(value, -Infinity(), buffer, [](float a, float b) { return fmaxf(a, b); });
  }

  /**
   * @brief K sums at once, in place: values[j] becomes the sum of values[j] over the lanes. The
   * same three barriers as one Sum. `buffer` holds K · (BlockDim / 32 + 1) floats (K <= 16).
   */
  template <int K>
  static __device__ void Sum(float (&values)[K], float* buffer) {
    const int lane = Lane() & 31;
    const int warp = Lane() / 32;
    for (int j = 0; j < K; ++j) {
      values[j] = WarpReduce(values[j], [](float a, float b) { return a + b; });
    }
    if (lane == 0) {
      for (int j = 0; j < K; ++j) {
        buffer[j * kWarps + warp] = values[j];
      }
    }
    Sync();
    if (warp == 0) {
      for (int j = 0; j < K; ++j) {
        float partial = lane < kWarps ? buffer[j * kWarps + lane] : 0.f;
        partial = WarpReduce(partial, [](float a, float b) { return a + b; });
        if (lane == 0) {
          buffer[K * kWarps + j] = partial;
        }
      }
    }
    Sync();
    for (int j = 0; j < K; ++j) {
      values[j] = buffer[K * kWarps + j];
    }
    Sync();  // buffer may be reused right after
  }

  /**
   * @brief *address += value, safe against other lanes adding to the same address. When the
   * whole warp adds to one address (problems whose instances all touch the same columns), the
   * warp sums first and one lane adds: one atomic instead of 32 contending ones.
   */
  static __device__ void Add(float* address, float value) {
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
  static constexpr int kWarps = BlockDim / 32;
  static constexpr unsigned kFullWarp = 0xffffffffu;

  /** @brief The reduction of one value per lane of a warp, returned to every lane. */
  template <class Op>
  static __device__ float WarpReduce(float value, Op op) {
    for (int offset = 16; offset > 0; offset /= 2) {
      value = op(value, __shfl_xor_sync(kFullWarp, value, offset));
    }
    return value;
  }

  /**
   * @brief Fixed-order reduction in three barriers: each warp reduces by shuffles, the first
   * warp reduces the warps' results, and every lane reads the total.
   */
  template <class Op>
  static __device__ float Reduce(float value, float identity, float* buffer, Op op) {
    const int lane = Lane() & 31;
    const int warp = Lane() / 32;
    value = WarpReduce(value, op);
    if (lane == 0) {
      buffer[warp] = value;
    }
    Sync();
    if (warp == 0) {
      float partial = lane < kWarps ? buffer[lane] : identity;
      partial = WarpReduce(partial, op);
      if (lane == 0) {
        buffer[kWarps] = partial;
      }
    }
    Sync();
    const float result = buffer[kWarps];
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
  template <int K>
  static __device__ void Sum(float (&)[K], float*) {}
  static __device__ float Max(float value, float*) { return value; }
  static __device__ bool All(bool predicate) { return predicate; }
  static __device__ bool Any(bool predicate) { return predicate; }
};

}  // namespace detail
}  // namespace cunlsdx
