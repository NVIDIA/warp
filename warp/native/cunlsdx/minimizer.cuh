/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file minimizer.cuh
 * @brief What the three minimizers share: how a problem maps onto threads (Block, Tile, Thread),
 * how its Jacobian is stored (Dense, Accumulate), how a call starts (Start), and what it returns
 * (Result, Termination).
 *
 *   using Lm = cunlsdx::LevenbergMarquardt<Shape, cunlsdx::Tile<16>, cunlsdx::Dense>;
 */

#pragma once

#include "cunlsdx/detail/block.cuh"

namespace cunlsdx {

/** @brief An iteration budget that never runs out. */
constexpr int kUnlimitedBudget = 0x7fffffff;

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
 * (BlockDim / W) + threadIdx.x / W) and stops on its own. 1-D blocks only. Every tile of a block
 * runs the same minimizer type (the tiles' scratch slices are laid out by its scratch_bytes).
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


/** @brief Why a problem stopped. The values are those of cuNLS's TerminationReason. */
enum Termination : int {
  kNotDetermined = 0,               ///< Still iterating (an iteration budget cut the call short).
  kNoFreeStates = 1,                ///< Nothing to optimize.
  kCostTolerance = 2,               ///< Converged: the cost fell below cost_tolerance.
  kStateTolerance = 3,              ///< Converged: |δ|² fell below state_tolerance.
  kRelativeReductionTolerance = 4,  ///< Converged: predicted reduction / cost fell below
                                    ///< relative_reduction_tolerance.
  kNoCostDecrease = 5,              ///< Converged (Gauss-Newton): a step did not lower the cost.
  kMaxIterations = 6,               ///< Not converged: max_num_iterations reached.
  kMaxRejectedSteps = 7,            ///< Not converged: too many steps rejected in a row.
  kInfeasible = 8,                  ///< Augmented Lagrangian: constraints still violated at the
                                    ///< maximum penalty, or after max_outer_iterations.
  kNonFiniteStep = 9,               ///< No finite step: the system stayed singular after the
                                    ///< shifted retries, or the step was not finite (GN; LM
                                    ///< when the last rejected step was not finite).
  kNonFiniteCost = 10,              ///< The cost or a constraint value was NaN or infinite.
};

/** @brief Whether a termination code means converged (2 to 5). */
__host__ __device__ inline bool IsConverged(int termination) {
  return termination >= kCostTolerance && termination <= kNoCostDecrease;
}

/** @brief The outcome of one call for one problem. */
struct Result {
  int termination;       ///< A Termination code; kNotDetermined while the solve continues.
  int iterations;        ///< Steps taken or rejected since the solve started (all calls).
  int outer_iterations;  ///< Augmented Lagrangian: multiplier updates so far; else 0.
  float initial_cost;    ///< Cost at the start of this call.
  float final_cost;      ///< Cost at the end of this call.
  float max_violation;   ///< Augmented Lagrangian: largest constraint violation; else 0.
};

}  // namespace cunlsdx
