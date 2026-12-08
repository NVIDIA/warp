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
 * @file memory.cuh
 * @brief Memory helpers of the factor kernels: 16-float vector loads and stores, a
 * barrier that keeps loads together, and coalesced warp row stores. Device code only:
 * compiles with NVRTC.
 */

#pragma once

namespace cunlsdx {

/**
 * @brief Reads *p through the read-only data cache (__ldg) when p points to global memory, else
 * with a plain load.
 * Device functions take their inputs in any memory (registers, local, shared or global), and
 * __ldg on a non-global address is an error (CUDA error 717), so every read-only load goes
 * through this.
 *
 * The address-space test costs up to ~20% in latency-bound kernels. An engine whose every input
 * pointer is global memory defines CUNLSDX_INPUTS_IN_GLOBAL_MEMORY (cuNLS does) and gets plain
 * __ldg.
 *
 * @tparam T Any type __ldg supports (float, float2, float4, int, ...).
 * @param p [in] The address, in any memory space.
 * @return *p.
 */
template <typename T>
__device__ __forceinline__ T LoadReadOnly(const T *p) {
#if defined(CUNLSDX_INPUTS_IN_GLOBAL_MEMORY)
  return __ldg(p);
#else
  return __isGlobal(p) ? __ldg(p) : *p;
#endif
}

/**
 * @brief Loads 16 floats (a 4 x 4 matrix) into registers: four 16-byte vector loads through
 * LoadReadOnly when `p` is 16-byte aligned (always true for cudaMalloc'd batches of 16-float
 * elements), scalar loads otherwise. Memory-bound kernels issue 4x fewer load instructions.
 *
 * @param p [in] 16 floats, any memory space.
 * @param v [out] The 16 values.
 */
__device__ __forceinline__ void Load16(const float *__restrict__ p, float (&v)[16]) {
  if ((reinterpret_cast<unsigned long long>(p) & 15u) == 0) {
    const float4 *q = reinterpret_cast<const float4 *>(p);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float4 a = LoadReadOnly(q + k);
      v[4 * k + 0] = a.x;
      v[4 * k + 1] = a.y;
      v[4 * k + 2] = a.z;
      v[4 * k + 3] = a.w;
    }
  } else {
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      v[k] = p[k];
    }
  }
}

/**
 * @brief Stores 16 floats (a 4 x 4 matrix) from registers: four 16-byte vector stores when `p`
 * is 16-byte aligned, scalar stores otherwise. Compute a 16-float result into a local array and
 * store it with this: per-float stores to global memory reach only 38-66% of copy bandwidth.
 *
 * @param p [out] 16 floats of destination.
 * @param v [in] The 16 values.
 */
__device__ __forceinline__ void Store16(float *__restrict__ p, const float (&v)[16]) {
  if ((reinterpret_cast<unsigned long long>(p) & 15u) == 0) {
    float4 *q = reinterpret_cast<float4 *>(p);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      q[k] = make_float4(v[4 * k + 0], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
    }
  } else {
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      p[k] = v[k];
    }
  }
}

/**
 * @brief Makes every value in `v` available before this point; emits no instruction.
 *
 * Kernels that load a measurement and a state and then branch (the rarely taken slow path of
 * __frcp_rn, a singularity check) call it after issuing all their loads: otherwise the compiler
 * may sink part of the loads past the branch, turning one memory round trip per thread into two.
 *
 * @tparam N Number of values.
 * @param v [in] The loaded values.
 */
template <int N>
__device__ __forceinline__ void LoadsBarrier(const float (&v)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) {
    asm volatile("" ::"f"(v[i]));
  }
}

/**
 * @brief Coalesced stores of one row of n floats per lane, for a warp's `count` consecutive
 * factors: each lane stages its factor's row in shared memory, then the warp stores the rows with
 * consecutive lanes on consecutive addresses. All 32 lanes call it.
 *
 * @tparam kMaxColumns Upper bound of n known at compile time (unrolls the staging loop).
 * @tparam kRowStride Floats between staged rows in `stage` (>= kMaxColumns; kMaxColumns + 1
 *         avoids shared-memory bank conflicts).
 * @param stage [in,out] This warp's shared memory, 32 · kRowStride floats.
 * @param lane [in] The calling lane, 0 to 31; lane k holds the row of factor k.
 * @param values [in] n floats: this lane's row.
 * @param n [in] Floats per row.
 * @param count [in] Factors (lanes) whose rows are stored, <= 32.
 * @param dst [out] Destination of lane 0's row; lane k's row goes to dst + k · factor_stride.
 * @param factor_stride [in] Floats between consecutive factors' rows in dst.
 */
template <int kMaxColumns, int kRowStride>
__device__ __forceinline__ void WriteWarpRows(float *stage, int lane, const float *values, int n,
                                              int count, float *dst, size_t factor_stride) {
#pragma unroll
  for (int c = 0; c < kMaxColumns; ++c) {
    if (c < n) {
      stage[lane * kRowStride + c] = values[c];
    }
  }
  __syncwarp();
  for (int k = lane; k < count * n; k += 32) {
    const int row = k / n, c = k % n;
    dst[row * factor_stride + c] = stage[row * kRowStride + c];
  }
  __syncwarp();
}

}  // namespace cunlsdx
