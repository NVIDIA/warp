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
 * @file assembly.cuh
 * @brief The Gauss-Newton normal equations H δ = -g, H = Σ JᵀJ, g = Σ Jᵀr, accumulated item by
 * item into the storage a linear solver takes; the write offsets of sparse storages; and the
 * step curvature that LM step control needs. Device code only: compiles with NVRTC.
 *
 * This is where cuNLSDx stops and the caller's linear solver starts. An item is one residual
 * block: num_residuals residuals and their row-major Jacobian over the item's states (columns
 * state by state, state_tangent_sizes[b] columns for state b), already weighted by a robust loss
 * if one applies (loss::ApplyLoss).
 *
 *   storage (where entries go)                     typical solvers
 *   DenseStorage   row-major n x n                 cuSolverDx potrf / posv, Warp tile_cholesky
 *   BsrStorage     square tiles, row-major tiles   Warp BsrMatrix, cuSPARSE BSR, AmgX
 *   CsrStorage     BSR with 1 x 1 tiles            cuDSS (any view), cuSOLVER, AmgX
 *   your own       any struct with HessianEntry(a, i, b, j) and GradientEntry(a, i)
 *
 *   mapping (who computes an item)
 *   AccumulateItemWarp   the 32 lanes of a warp share an item: coalesced loads, the entries
 *                        split among lanes. The default: 4x to 28x faster for a 12-column item.
 *   AccumulateItem       one thread per item; for tiny Jacobians or when the caller already
 *                        runs one item per thread.
 *
 * A Storage maps (state slot a, row i of its tangent, state slot b, column j) of an item to an
 * address in H, and (a, i) to an address in g, or to nullptr for entries it does not keep (a
 * fixed state, the triangle a View leaves out). The storage must be zeroed before accumulating.
 */

#pragma once

#include "cunlsdx/core/items.h"

namespace cunlsdx {
namespace normal {

/**
 * @brief Which part of the symmetric H a storage keeps (cuDSS's matrix views). kLower keeps
 * entries with row >= column, kUpper those with row <= column; a triangle halves the atomics.
 * Block storage (BSR) selects whole tiles and keeps diagonal tiles entire.
 */
enum class View : int { kFull = 0, kLower = 1, kUpper = 2 };

/**
 * @brief Dense storage: H row-major n x n and g of length n. State slot b of the item starts at
 * row and column state_offsets[b] (negative: a fixed state, skipped). For a column-major H use
 * the opposite triangle (H is symmetric: a column-major lower triangle is a row-major kUpper).
 */
struct DenseStorage {
  const int *state_offsets;  ///< One per state slot of the item: its first row / column in H.
  float *hessian;            ///< H, n x n, row-major.
  int leading_dimension;     ///< Floats between consecutive rows of H.
  float *gradient;           ///< g, n floats.
  View view = View::kFull;

  /**
   * @brief Address of one Hessian entry of the item: row i of state slot a's tangent, column j
   * of state slot b's tangent.
   * @param a [in] State slot of the row, in [0, number of the item's states).
   * @param i [in] Row within that state's tangent.
   * @param b [in] State slot of the column.
   * @param j [in] Column within that state's tangent.
   * @return The entry's address, or nullptr when the storage does not keep it (a fixed state,
   *         the triangle the view leaves out).
   */
  __device__ float *HessianEntry(int a, int i, int b, int j) const {
    if (state_offsets[a] < 0 || state_offsets[b] < 0) return nullptr;
    const int row = state_offsets[a] + i, column = state_offsets[b] + j;
    if ((view == View::kLower && row < column) || (view == View::kUpper && row > column)) {
      return nullptr;
    }
    return hessian + static_cast<long long>(row) * leading_dimension + column;
  }
  /**
   * @brief Address of one gradient entry of the item: row i of state slot a's tangent.
   * @param a [in] State slot.
   * @param i [in] Row within that state's tangent.
   * @return The entry's address, or nullptr for a fixed state.
   */
  __device__ float *GradientEntry(int a, int i) const {
    return state_offsets[a] < 0 ? nullptr : gradient + state_offsets[a] + i;
  }
};

/**
 * @brief Block sparse row (BSR) storage with square tile_size x tile_size tiles, row-major within
 * a tile: Warp's BsrMatrix, cuSPARSE BSR (row-major blocks), AmgX block CSR.
 *
 * State slot b starts at scalar row and column state_offsets[b] (negative: fixed). tile_size must
 * divide every free state's tangent size and offset, so a state covers whole tiles. The pattern
 * (row_offsets and its column indices) is sorted within each tile row and holds the same tile
 * columns in every tile row of a state (a pattern built from the factors' state blocks does).
 * write_offsets (num_states x num_states per item, from FindWriteOffsets) says where state b's
 * first tile sits in state a's first tile row; -1 when the view leaves block (a, b) out. Offset is
 * the type of row_offsets: int, or long long for 64-bit offsets.
 */
template <typename Offset>
struct BsrStorage {
  const int *state_offsets;   ///< One per state slot of the item: its first scalar row / column.
  int num_states;             ///< State slots per item.
  int tile_size;              ///< Tile side s (1: scalar CSR).
  const Offset *row_offsets;  ///< Tile rows + 1 offsets of the pattern.
  const int *write_offsets;   ///< The item's num_states x num_states table (FindWriteOffsets).
  float *tile_values;         ///< Tiles of s x s floats, in pattern order.
  float *gradient;            ///< g, one entry per scalar row.
  View view = View::kFull;

  /**
   * @brief Address of one Hessian entry of the item: row i of state slot a's tangent, column j
   * of state slot b's tangent.
   * @param a [in] State slot of the row, in [0, number of the item's states).
   * @param i [in] Row within that state's tangent.
   * @param b [in] State slot of the column.
   * @param j [in] Column within that state's tangent.
   * @return The entry's address, or nullptr when the storage does not keep it (a fixed state,
   *         the triangle the view leaves out).
   */
  __device__ float *HessianEntry(int a, int i, int b, int j) const {
    const int offset = write_offsets[a * num_states + b];
    if (state_offsets[a] < 0 || state_offsets[b] < 0 || offset < 0) return nullptr;
    const int s = tile_size;
    const int row = state_offsets[a] + i, column = state_offsets[b] + j;
    const int tile_row = row / s, tile_column = column / s;
    if ((view == View::kLower && tile_row < tile_column) ||
        (view == View::kUpper && tile_row > tile_column)) {
      return nullptr;
    }
    long long tile = static_cast<long long>(row_offsets[tile_row]) + offset + j / s;
    if (view == View::kUpper) tile -= i / s;  // kUpper rows start at the diagonal tile
    return tile_values + tile * s * s + (row % s) * s + column % s;
  }
  /**
   * @brief Address of one gradient entry of the item: row i of state slot a's tangent.
   * @param a [in] State slot.
   * @param i [in] Row within that state's tangent.
   * @return The entry's address, or nullptr for a fixed state.
   */
  __device__ float *GradientEntry(int a, int i) const {
    return state_offsets[a] < 0 ? nullptr : gradient + state_offsets[a] + i;
  }
};

/**
 * @brief Scalar CSR storage, base zero, as cuDSS takes it (cudssMatrixCreateCsr, any view): a
 * BsrStorage with 1 x 1 tiles. Build one per item, in the accumulating kernel.
 *
 * @tparam Offset Type of row_offsets: int, or long long for 64-bit offsets.
 * @param state_offsets [in] One per state slot of the item: its first row / column in H
 *        (negative: a fixed state).
 * @param num_states [in] State slots per item.
 * @param row_offsets [in] Rows + 1 offsets of the CSR pattern.
 * @param write_offsets [in] The item's num_states x num_states table from FindWriteOffsets
 *        (tile_size 1).
 * @param values [out] The CSR values, in pattern order (zeroed before accumulating).
 * @param gradient [out] g, one entry per row (zeroed before accumulating).
 * @param view [in] Which triangle of H the pattern holds.
 * @return The storage.
 */
template <typename Offset>
__device__ inline BsrStorage<Offset> CsrStorage(const int *state_offsets, int num_states,
                                                const Offset *row_offsets, const int *write_offsets,
                                                float *values, float *gradient,
                                                View view = View::kFull) {
  return {state_offsets, num_states, 1, row_offsets, write_offsets, values, gradient, view};
}

namespace detail {

/** The state slot of local column `column` of an item, and the column's offset in that state. */
__device__ inline int StateSlot(const int *state_tangent_sizes, int column, int *offset) {
  int slot = 0;
  while (column >= state_tangent_sizes[slot]) column -= state_tangent_sizes[slot++];
  *offset = column;
  return slot;
}

template <bool kAtomic>
__device__ inline void Add(float *address, float value) {
  if (address == nullptr) return;
  if constexpr (kAtomic) {
    atomicAdd(address, value);
  } else {
    *address += value;
  }
}

/** Packed index p of the lower triangle (row by row, j <= i) to (i, j). */
__device__ inline void TriangleEntry(int p, int *i, int *j) {
  int r = static_cast<int>((sqrtf(8.f * p + 1.f) - 1.f) * 0.5f);
  while (r * (r + 1) / 2 > p) --r;  // guard the float rounding of the root
  while ((r + 1) * (r + 2) / 2 <= p) ++r;
  *i = r;
  *j = p - r * (r + 1) / 2;
}

/** Adds item entry H(i, j) = value (i >= j, local columns) to both triangles of `storage`. */
template <bool kAtomic, typename Storage>
__device__ inline void AddHessianEntry(const Storage &storage, const int *state_tangent_sizes,
                                       int i, int j, float value) {
  int offset_i, offset_j;
  const int a = StateSlot(state_tangent_sizes, i, &offset_i);
  const int b = StateSlot(state_tangent_sizes, j, &offset_j);
  Add<kAtomic>(storage.HessianEntry(a, offset_i, b, offset_j), value);
  // Off-diagonal entries go to both triangles (also when one state fills both slots of the
  // item, so that both land in the same block).
  if (i != j) Add<kAtomic>(storage.HessianEntry(b, offset_j, a, offset_i), value);
}

template <bool kAtomic, typename Storage>
__device__ inline void AddGradientEntry(const Storage &storage, const int *state_tangent_sizes,
                                        int i, float value) {
  int offset;
  const int a = StateSlot(state_tangent_sizes, i, &offset);
  Add<kAtomic>(storage.GradientEntry(a, offset), value);
}

}  // namespace detail

/**
 * @brief Adds one item's JᵀJ to H and Jᵀr to g, on the calling thread (O(num_residuals · J²)
 * work, J = Σ state_tangent_sizes). Prefer AccumulateItemWarp unless J is very small or the
 * caller already runs one item per thread.
 *
 * @tparam kAtomic Add with atomicAdd (threads adding to one system at once); otherwise plain
 *         adds (one thread per system).
 * @tparam Storage DenseStorage, BsrStorage, or any type with HessianEntry and GradientEntry.
 * @param jacobian [in] num_residuals x J floats, row-major, columns state by state (already
 *        weighted by a robust loss if one applies).
 * @param residuals [in] num_residuals floats, likewise weighted.
 * @param num_residuals [in] Residuals of the item.
 * @param num_states [in] State slots of the item.
 * @param state_tangent_sizes [in] num_states entries: the tangent size of each state slot.
 * @param storage [in] Where the entries go; its arrays are updated (zero them first).
 */
template <bool kAtomic, typename Storage>
__device__ inline void AccumulateItem(const float *jacobian, const float *residuals,
                                      int num_residuals, int num_states,
                                      const int *state_tangent_sizes, const Storage &storage) {
  int J = 0;
  for (int b = 0; b < num_states; ++b) J += state_tangent_sizes[b];
  for (int i = 0; i < J; ++i) {
    float g_i = 0.f;
    for (int k = 0; k < num_residuals; ++k) g_i += jacobian[k * J + i] * residuals[k];
    detail::AddGradientEntry<kAtomic>(storage, state_tangent_sizes, i, g_i);
    for (int j = 0; j <= i; ++j) {
      float h_ij = 0.f;
      for (int k = 0; k < num_residuals; ++k) h_ij += jacobian[k * J + i] * jacobian[k * J + j];
      detail::AddHessianEntry<kAtomic>(storage, state_tangent_sizes, i, j, h_ij);
    }
  }
}

/**
 * @brief AccumulateItem for item `item` of a FactorItems batch: reads its rows of
 * items.residuals and items.jacobians (core/items.h).
 *
 * @param items [in] The batch; items.jacobians must not be null.
 * @param item [in] The item, in [0, items.num_items).
 * Other parameters as in the pointer form.
 */
template <bool kAtomic, typename Storage>
__device__ inline void AccumulateItem(const FactorItems &items, int item, int num_residuals,
                                      int num_states, const int *state_tangent_sizes,
                                      const Storage &storage) {
  int J = 0;
  for (int b = 0; b < num_states; ++b) J += state_tangent_sizes[b];
  AccumulateItem<kAtomic>(items.jacobians + static_cast<long long>(item) * num_residuals * J,
                          items.residuals + static_cast<long long>(item) * num_residuals,
                          num_residuals, num_states, state_tangent_sizes, storage);
}

/**
 * @brief Shared-memory floats AccumulateItemWarp needs per warp.
 * @param num_residuals [in] Residuals of the item.
 * @param num_columns [in] Jacobian columns J of the item.
 * @return num_residuals · (J + 1).
 */
__host__ __device__ constexpr int WarpStageFloats(int num_residuals, int num_columns) {
  return num_residuals * num_columns + num_residuals;
}

/**
 * @brief The largest WarpStageFloats of cuNLSDx's built-in factors (the SL(4) between factor, 15
 * residuals, 30 columns: 465 floats). A stage of this size per warp fits every built-in factor.
 */
constexpr int kMaxWarpStageFloats = WarpStageFloats(15, 30);

/**
 * @brief Adds one item's JᵀJ to H and Jᵀr to g with the 32 lanes of a warp: the default way to
 * build the normal equations (4x to 28x faster than a thread per item for 12-column items).
 *
 * All 32 lanes must call it with the same item (exit per warp, not per lane). The lanes load the
 * item into `stage` with coalesced loads, then split the J (J + 1) / 2 Hessian and J gradient
 * entries among them, each an atomicAdd.
 *
 * @tparam Storage DenseStorage, BsrStorage, or any type with HessianEntry and GradientEntry.
 * @param jacobian [in] num_residuals x J floats, row-major, columns state by state.
 * @param residuals [in] num_residuals floats.
 * @param num_residuals [in] Residuals of the item.
 * @param num_states [in] State slots of the item.
 * @param state_tangent_sizes [in] num_states entries: the tangent size of each state slot.
 * @param stage [in,out] This warp's own shared memory, at least WarpStageFloats(num_residuals,
 *        J) floats; free for the warp's next item when the call returns.
 * @param lane [in] The calling lane, 0 to 31.
 * @param storage [in] Where the entries go; its arrays are updated (zero them first).
 */
template <typename Storage>
__device__ inline void AccumulateItemWarp(const float *jacobian, const float *residuals,
                                          int num_residuals, int num_states,
                                          const int *state_tangent_sizes, float *stage, int lane,
                                          const Storage &storage) {
  int J = 0;
  for (int b = 0; b < num_states; ++b) J += state_tangent_sizes[b];
  const int jacobian_floats = num_residuals * J;
  for (int k = lane; k < jacobian_floats; k += 32) stage[k] = jacobian[k];
  for (int k = lane; k < num_residuals; k += 32) stage[jacobian_floats + k] = residuals[k];
  __syncwarp();
  const float *staged_residuals = stage + jacobian_floats;
  const int hessian_entries = J * (J + 1) / 2;
  for (int p = lane; p < hessian_entries + J; p += 32) {
    if (p < hessian_entries) {
      int i, j;
      detail::TriangleEntry(p, &i, &j);
      float value = 0.f;
      for (int k = 0; k < num_residuals; ++k) value += stage[k * J + i] * stage[k * J + j];
      detail::AddHessianEntry<true>(storage, state_tangent_sizes, i, j, value);
    } else {
      const int i = p - hessian_entries;
      float value = 0.f;
      for (int k = 0; k < num_residuals; ++k) value += stage[k * J + i] * staged_residuals[k];
      detail::AddGradientEntry<true>(storage, state_tangent_sizes, i, value);
    }
  }
  __syncwarp();  // `stage` may be reused for the warp's next item
}

/**
 * @brief AccumulateItemWarp for item `item` of a FactorItems batch (core/items.h).
 *
 * @param items [in] The batch; items.jacobians must not be null.
 * @param item [in] The item, in [0, items.num_items), the same for all 32 lanes.
 * Other parameters as in the pointer form.
 */
template <typename Storage>
__device__ inline void AccumulateItemWarp(const FactorItems &items, int item, int num_residuals,
                                          int num_states, const int *state_tangent_sizes,
                                          float *stage, int lane, const Storage &storage) {
  int J = 0;
  for (int b = 0; b < num_states; ++b) J += state_tangent_sizes[b];
  AccumulateItemWarp(items.jacobians + static_cast<long long>(item) * num_residuals * J,
                     items.residuals + static_cast<long long>(item) * num_residuals, num_residuals,
                     num_states, state_tangent_sizes, stage, lane, storage);
}

/**
 * @brief Where a tile column sits in one tile row of a sorted CSR / BSR pattern (binary
 * search). FindWriteOffsets calls it for each block of an item.
 *
 * @tparam Offset Type of row_offsets (int or long long).
 * @param row_offsets [in] Tile rows + 1 offsets of the pattern.
 * @param column_indices [in] Tile column of each stored tile, sorted within each row.
 * @param tile_row [in] The tile row to search.
 * @param tile_column [in] The tile column to find.
 * @return Its position counted from the row's start, or -1 if the row does not hold it.
 */
template <typename Offset>
__device__ inline int FindTileInRow(const Offset *row_offsets, const int *column_indices,
                                    int tile_row, int tile_column) {
  Offset lo = row_offsets[tile_row], hi = row_offsets[tile_row + 1];
  const Offset begin = lo;
  while (lo < hi) {
    const Offset mid = lo + (hi - lo) / 2;
    if (column_indices[mid] < tile_column) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo < row_offsets[tile_row + 1] && column_indices[lo] == tile_column
             ? static_cast<int>(lo - begin)
             : -1;
}

/**
 * @brief Fills one item's write_offsets table, which BsrStorage and CsrStorage read, from a
 * sorted pattern. Run it once per pattern (a thread per item), not per iteration.
 *
 * Requires a pattern at state granularity: every tile row of a state holds the same tile
 * columns (a pattern built from the factors' state blocks does). The offset found in a state's
 * first row then holds in all its rows.
 *
 * @tparam Offset Type of row_offsets (int or long long).
 * @param num_states [in] State slots of the item.
 * @param state_offsets [in] num_states entries: each state slot's first scalar row / column
 *        (negative: fixed).
 * @param tile_size [in] Tile side s of the pattern (1 for CSR).
 * @param row_offsets [in] Tile rows + 1 offsets of the pattern.
 * @param column_indices [in] Tile column of each stored tile, sorted within each row.
 * @param write_offsets [out] num_states x num_states ints: entry a · num_states + b is where
 *        state b's first tile sits in state a's first tile row, counted from the row's start;
 *        -1 for a fixed state or a block the pattern does not hold.
 */
template <typename Offset>
__device__ inline void FindWriteOffsets(int num_states, const int *state_offsets, int tile_size,
                                        const Offset *row_offsets, const int *column_indices,
                                        int *write_offsets) {
  for (int a = 0; a < num_states; ++a) {
    for (int b = 0; b < num_states; ++b) {
      write_offsets[a * num_states + b] =
          state_offsets[a] < 0 || state_offsets[b] < 0
              ? -1
              : FindTileInRow(row_offsets, column_indices, state_offsets[a] / tile_size,
                              state_offsets[b] / tile_size);
    }
  }
}

/** @brief One row's share of the step curvatures δᵀHδ and δᵀ diag(H) δ. */
struct StepCurvature {
  float curvature;           ///< δ_i (Hδ)_i; summed over the rows: δᵀHδ.
  float diagonal_curvature;  ///< δ_i² H_ii; summed over the rows: δᵀ diag(H) δ.
};

/**
 * @brief One row's share of the step curvatures δᵀHδ and δᵀ diag(H) δ that LM step control
 * needs, for a dense undamped H. Sum the rows (a thread per row, then a reduction) into
 * step::StepMeasurements::step_curvature and step_diagonal_curvature.
 *
 * @param hessian_row [in] `size` floats: row `row` of the undamped H.
 * @param size [in] Unknowns of the system (the length of H's rows and of δ).
 * @param step [in] `size` floats: the step δ.
 * @param row [in] The row, in [0, size).
 * @return δ_row (Hδ)_row and δ_row² H_row,row.
 */
__device__ inline StepCurvature StepCurvatureRow(const float *hessian_row, int size,
                                                 const float *step, int row) {
  float h_times_step = 0.f;
  for (int j = 0; j < size; ++j) h_times_step += hessian_row[j] * step[j];
  return {step[row] * h_times_step, step[row] * step[row] * hessian_row[row]};
}

}  // namespace normal
}  // namespace cunlsdx
