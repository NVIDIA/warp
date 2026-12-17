/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file config.cuh
 * @brief How a problem maps onto threads (Block, Tile, Thread), how its Jacobian is stored (Dense,
 * Accumulate) and how a call starts (Start).
 */

#pragma once

#include "cunlsdx/detail/block.cuh"

namespace cunlsdx {

/** @brief An iteration budget that never runs out. */
constexpr int kUnlimitedBudget = 0x7fffffff;

/** @brief +∞ in device code (NVRTC has no <cmath> macros). */
__device__ inline float Infinity() { return __int_as_float(0x7f800000); }

/**
 * @brief Execution: one problem is solved by one thread block of BlockDim threads.
 *
 * Every thread of the block calls the minimizer with the same arguments (it is a collective, like
 * a block-wide matrix factorization). Work over states, factor instances and matrix entries is
 * spread across the threads; per-problem decisions are computed identically by every thread from
 * block-wide reductions, so control flow stays uniform.
 */
template <int BlockDim>
struct Block {
  static_assert(BlockDim >= 32 && BlockDim <= 1024 && BlockDim % 32 == 0,
                "Block<BlockDim>: BlockDim must be a multiple of 32 in [32, 1024]");
  using Group = detail::BlockGroup<BlockDim>;
};

/**
 * @brief Execution: one problem per tile of W threads (W = 4, 8, 16 or 32), so a block of
 * BlockDim threads solves BlockDim / W problems side by side. For small problems (n up to about
 * 16) that leave most of a block idle. Barriers and reductions stay within the tile's warp
 * (__syncwarp, shuffles); each tile needs its own scratch, in shared memory. The tiles of a block
 * are independent: each calls the minimizer for its own problem (problem = blockIdx.x ·
 * (BlockDim / W) + threadIdx.x / W) and stops on its own. 1-D blocks only.
 */
template <int W>
struct Tile {
  static_assert(W == 4 || W == 8 || W == 16 || W == 32, "Tile<W>: W must be 4, 8, 16 or 32");
  using Group = detail::TileGroup<W>;
};

/**
 * @brief Execution: one problem per thread, for tiny problems (n up to about 12). No barriers;
 * the scratch lives in the thread's local memory or a shared-memory slice of its own, and
 * problems stop independently. Launch any grid with one thread per problem.
 */
struct Thread {
  using Group = detail::ThreadGroup;
};

/**
 * @brief Jacobian storage: scatter each instance's block into a dense m × n Jacobian, then form
 * H = JᵀJ. Bitwise reproducible. Best when every instance touches the same few states.
 */
struct Dense {
  static constexpr bool accumulate = false;
};

/**
 * @brief Jacobian storage: add each instance's JᵀJ and Jᵀr straight into H and g; no Jacobian is
 * stored and the work follows the sparsity of J. Best when instances touch few of many states
 * (bundle adjustment). Shared-memory atomics: not bitwise reproducible.
 */
struct Accumulate {
  static constexpr bool accumulate = true;
};

/** @brief What a call keeps from the previous call on the same problem (its SolveState). */
enum class Start : int {
  kAuto = 0,      ///< kFresh for a problem never solved, else kWarm. The usual choice.
  kFresh = 1,     ///< Reset the solver state from the options.
  kWarm = 2,      ///< Keep the damping (and AL multipliers, penalties); restart the counters.
  kContinue = 3,  ///< Keep everything: resume a solve that an iteration budget cut short.
};

}  // namespace cunlsdx
