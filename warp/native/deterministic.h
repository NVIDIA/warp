// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Note: this header is included in NVRTC-compiled code, so we cannot use
// standard library headers like <cstdint>.  The int64_t type is provided
// by the Warp builtin headers.

// Deterministic mode scatter, superaccumulator, and counter buffer support.
//
// When deterministic mode is enabled, supported atomic operations are
// redirected to temporary buffers. Accumulation atomics either scatter
// records to be sorted by (dest_index, thread_id) and reduced in fixed order,
// or (in EXACT_ACCUM mode for supported floating-point additions) accumulate
// directly into a multi-limb integer superaccumulator finalized after the
// kernel. Consumed-return counter atomics are sorted by
// (counter_index, deterministic_record_order) and prefix-scanned before the
// execution replay.

namespace wp {
template <typename T> struct det_scatter_buf_t {
    int64_t* keys;
    T* vals;
    int* count;
    int capacity;
};

struct det_accum_buf_t {
    uint64_t* limbs;
    uint32_t* flags;
    int32_t num_scalars;
};

struct det_counter_buf_t {
    int64_t* keys;
    int* values;
    int* destinations;  // Phase-0 destination by record ordinal; keys are reordered during the scan.
    int* prefixes;
    int* record_slots;
    int* cursors;  // Per-thread reservation count for the active counting or execution pass.
    int* count;
    int capacity;
    int records_per_thread;
    array_t<int> target;
    int target_size;
};

struct det_ctx {
    int phase;
    int debug;
    size_t idx;
    int* overflow;
    array_t<int>* counter_targets;
    int counter_target_count;
};

namespace deterministic {

enum ErrorCode {
    ERROR_OVERFLOW = 1,
    // The execution pass changed a consumed-return counter reservation recorded by the counting pass.
    ERROR_COUNTER_REPLAY_DIVERGENCE = 2,
};

inline CUDA_CALLABLE void report_counter_replay_divergence(det_ctx& ctx, int cursor, int dest_flat_idx, int value)
{
#ifdef __CUDA_ARCH__
    if (ctx.overflow != nullptr) {
        int prev = atomicCAS(ctx.overflow, 0, ERROR_COUNTER_REPLAY_DIVERGENCE);
        if (ctx.debug && prev == 0) {
            printf(
                "Warp deterministic mode: atomic_add() call changed while assigning stable slots; "
                "thread=%llu call=%d actual_array_offset=%d actual_increment=%d\n",
                static_cast<unsigned long long>(ctx.idx), cursor, dest_flat_idx, value
            );
        }
    }
#else
    (void)ctx;
    (void)cursor;
    (void)dest_flat_idx;
    (void)value;
#endif
}

// Device-side function called from generated kernel code in deterministic mode.
// Writes a (key, value) record to the scatter buffer.
//
// The sort key packs the destination flat index in the upper 32 bits and the
// thread_id (_idx from the grid-stride loop) in the lower 32 bits. Launches
// requiring more than 2^31 - 1 records are rejected by the Python launcher
// before this path is used. After a 64-bit radix sort, records targeting the same
// destination are grouped together and ordered by thread ID, giving a
// deterministic reduction order.
template <typename T>
inline CUDA_CALLABLE void scatter(det_ctx& ctx, det_scatter_buf_t<T>& buf, int dest_flat_idx, T value)
{
#ifdef __CUDA_ARCH__
    int slot = atomicAdd(buf.count, 1);
    if (slot < buf.capacity) {
        buf.keys[slot] = (static_cast<int64_t>(dest_flat_idx) << 32)
            | static_cast<int64_t>(static_cast<unsigned int>(ctx.idx & 0xFFFFFFFFu));
        buf.vals[slot] = value;
    } else if (ctx.overflow != nullptr) {
        int prev = atomicCAS(ctx.overflow, 0, ERROR_OVERFLOW);
        if (ctx.debug && prev == 0) {
            printf(
                "Warp deterministic mode: too many atomic updates for the temporary capacity; "
                "capacity=%d array_offset=%d. Increase deterministic_max_records.\n",
                buf.capacity, dest_flat_idx
            );
        }
    }
#else
    // CPU path: direct accumulation (CPU kernels are sequential).
    (void)ctx;
    (void)buf;
    (void)dest_flat_idx;
    (void)value;
#endif
}

// Bits 0..3: special flags (+Inf, -Inf, NaN, int64 limb overflow); bits [ACCUM_FLAG_LIMB_BASE..]: dirty limb mask.
constexpr uint32_t ACCUM_FLAG_POS_INF = 1u;
constexpr uint32_t ACCUM_FLAG_NEG_INF = 2u;
constexpr uint32_t ACCUM_FLAG_NAN = 4u;
constexpr uint32_t ACCUM_FLAG_OVERFLOW = 8u;
constexpr uint32_t ACCUM_FLAG_LIMB_BASE = 4u;

constexpr int32_t ACCUM_LIMBS_F32 = 9;
constexpr int32_t ACCUM_LIMBS_F16 = 2;

// Monotonic 0->1 flag update: skip atomicOr when all requested bits are already set.
inline CUDA_CALLABLE void accum_mark_flags(det_accum_buf_t& buf, size_t idx, uint32_t mask)
{
#ifdef __CUDA_ARCH__
    if (mask != 0u && (buf.flags[idx] & mask) != mask) {
        atomicOr(reinterpret_cast<unsigned int*>(buf.flags + idx), static_cast<unsigned int>(mask));
    }
#else
    (void)buf;
    (void)idx;
    (void)mask;
#endif
}

// Atomically add a signed two's-complement limb contribution and flag int64
// limb overflow. Each update changes a limb by < 2^32, so any path toward
// int64 wrap passes through [2^62, 2^63) or [-2^63, -2^62) and sets
// ACCUM_FLAG_OVERFLOW with zero false negatives.
inline CUDA_CALLABLE uint32_t accum_add_limb(uint64_t* ptr, uint64_t addend_u64, uint32_t limb_bit)
{
#ifdef __CUDA_ARCH__
    unsigned long long* const p = reinterpret_cast<unsigned long long*>(ptr);
    const unsigned long long addend = static_cast<unsigned long long>(addend_u64);
    const unsigned long long old = atomicAdd(p, addend);
    const int64_t nv = static_cast<int64_t>(old + addend);
    uint32_t mask = limb_bit;
    if (nv >= (1LL << 62) || nv < -(1LL << 62)) {
        mask |= ACCUM_FLAG_OVERFLOW;
    }
    return mask;
#else
    (void)ptr;
    (void)addend_u64;
    (void)limb_bit;
    return 0u;
#endif
}

// Accumulate an IEEE binary32 bit pattern (also shared by bfloat16 shifted
// left by 16 bits) into a 9-limb radix-2^32 signed int64 superaccumulator
// anchored at 2^-149 (stored in SoA layout: limb k at limbs[k * num_scalars + idx]).
// Each finite non-zero update performs 1 or 2 lock-free 64-bit integer atomic
// additions; zero is a no-op and Inf/NaN set flag bits.
inline CUDA_CALLABLE void accum_add_f32_bits(det_accum_buf_t& buf, int64_t scalar_idx, uint32_t u)
{
#ifdef __CUDA_ARCH__
    if ((u & 0x7FFFFFFFu) == 0u) {
        return;
    }

    const size_t idx = static_cast<size_t>(scalar_idx);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        uint32_t flag;
        if ((u & 0x007FFFFFu) != 0u) {
            flag = ACCUM_FLAG_NAN;
        } else if ((u >> 31) == 0u) {
            flag = ACCUM_FLAG_POS_INF;
        } else {
            flag = ACCUM_FLAG_NEG_INF;
        }
        accum_mark_flags(buf, idx, flag);
        return;
    }

    const uint32_t sign = u >> 31;
    const uint32_t exp_raw = (u >> 23) & 0xFFu;
    uint32_t mant;
    int32_t bit_pos;
    if (exp_raw == 0u) {
        mant = u & 0x007FFFFFu;
        bit_pos = 0;
    } else {
        mant = 0x00800000u | (u & 0x007FFFFFu);
        bit_pos = static_cast<int32_t>(exp_raw) - 1;
    }

    const int32_t k = bit_pos >> 5;
    const int32_t sh = bit_pos & 31;
    const uint64_t m64 = static_cast<uint64_t>(mant) << sh;
    const uint64_t lo = m64 & 0xFFFFFFFFULL;
    const uint64_t hi = m64 >> 32;

    const size_t stride = static_cast<size_t>(buf.num_scalars);
    uint32_t limb_mask = 0u;
    if (lo != 0ULL) {
        const uint64_t slo = sign ? (0ULL - lo) : lo;
        limb_mask |= accum_add_limb(
            buf.limbs + static_cast<size_t>(k) * stride + idx, slo,
            1u << (ACCUM_FLAG_LIMB_BASE + static_cast<uint32_t>(k))
        );
    }
    if (hi != 0ULL) {
        const uint64_t shi = sign ? (0ULL - hi) : hi;
        limb_mask |= accum_add_limb(
            buf.limbs + static_cast<size_t>(k + 1) * stride + idx, shi,
            1u << (ACCUM_FLAG_LIMB_BASE + static_cast<uint32_t>(k + 1))
        );
    }
    accum_mark_flags(buf, idx, limb_mask);
#else
    (void)buf;
    (void)scalar_idx;
    (void)u;
#endif
}

// Accumulate an IEEE binary16 bit pattern into a 2-limb radix-2^32 signed
// int64 superaccumulator anchored at 2^-24 (covering bits [0, 39], SoA layout).
inline CUDA_CALLABLE void accum_add_f16_bits(det_accum_buf_t& buf, int64_t scalar_idx, uint16_t u)
{
#ifdef __CUDA_ARCH__
    if ((u & 0x7FFFu) == 0u) {
        return;
    }

    const size_t idx = static_cast<size_t>(scalar_idx);
    if ((u & 0x7C00u) == 0x7C00u) {
        uint32_t flag;
        if ((u & 0x03FFu) != 0u) {
            flag = ACCUM_FLAG_NAN;
        } else if ((u >> 15) == 0u) {
            flag = ACCUM_FLAG_POS_INF;
        } else {
            flag = ACCUM_FLAG_NEG_INF;
        }
        accum_mark_flags(buf, idx, flag);
        return;
    }

    const uint32_t sign = static_cast<uint32_t>(u) >> 15;
    const uint32_t exp_raw = (static_cast<uint32_t>(u) >> 10) & 0x1Fu;
    uint32_t mant;
    int32_t bit_pos;
    if (exp_raw == 0u) {
        mant = static_cast<uint32_t>(u) & 0x03FFu;
        bit_pos = 0;
    } else {
        mant = 0x0400u | (static_cast<uint32_t>(u) & 0x03FFu);
        bit_pos = static_cast<int32_t>(exp_raw) - 1;
    }

    const uint64_t m64 = static_cast<uint64_t>(mant) << bit_pos;
    const uint64_t lo = m64 & 0xFFFFFFFFULL;
    const uint64_t hi = m64 >> 32;

    const size_t stride = static_cast<size_t>(buf.num_scalars);
    uint32_t limb_mask = 0u;
    if (lo != 0ULL) {
        const uint64_t slo = sign ? (0ULL - lo) : lo;
        limb_mask |= accum_add_limb(buf.limbs + idx, slo, 1u << ACCUM_FLAG_LIMB_BASE);
    }
    if (hi != 0ULL) {
        const uint64_t shi = sign ? (0ULL - hi) : hi;
        limb_mask |= accum_add_limb(buf.limbs + stride + idx, shi, 1u << (ACCUM_FLAG_LIMB_BASE + 1u));
    }
    accum_mark_flags(buf, idx, limb_mask);
#else
    (void)buf;
    (void)scalar_idx;
    (void)u;
#endif
}

inline CUDA_CALLABLE void accum_add_scalar(det_accum_buf_t& buf, int64_t scalar_idx, float val)
{
#ifdef __CUDA_ARCH__
    accum_add_f32_bits(buf, scalar_idx, __float_as_uint(val));
#else
    (void)buf;
    (void)scalar_idx;
    (void)val;
#endif
}

inline CUDA_CALLABLE void accum_add_scalar(det_accum_buf_t& buf, int64_t scalar_idx, half val)
{
    accum_add_f16_bits(buf, scalar_idx, val.u);
}

#ifndef WP_NO_BFLOAT16
inline CUDA_CALLABLE void accum_add_scalar(det_accum_buf_t& buf, int64_t scalar_idx, bfloat16 val)
{
    accum_add_f32_bits(buf, scalar_idx, static_cast<uint32_t>(val.u) << 16);
}
#endif

inline CUDA_CALLABLE void accum_add(det_ctx& ctx, det_accum_buf_t& buf, int64_t dest_scalar_idx, float value)
{
    (void)ctx;
    if (dest_scalar_idx < 0 || dest_scalar_idx >= static_cast<int64_t>(buf.num_scalars)) {
        return;
    }
    accum_add_scalar(buf, dest_scalar_idx, value);
}

inline CUDA_CALLABLE void accum_add(det_ctx& ctx, det_accum_buf_t& buf, int64_t dest_scalar_idx, half value)
{
    (void)ctx;
    if (dest_scalar_idx < 0 || dest_scalar_idx >= static_cast<int64_t>(buf.num_scalars)) {
        return;
    }
    accum_add_scalar(buf, dest_scalar_idx, value);
}

#ifndef WP_NO_BFLOAT16
inline CUDA_CALLABLE void accum_add(det_ctx& ctx, det_accum_buf_t& buf, int64_t dest_scalar_idx, bfloat16 value)
{
    (void)ctx;
    if (dest_scalar_idx < 0 || dest_scalar_idx >= static_cast<int64_t>(buf.num_scalars)) {
        return;
    }
    accum_add_scalar(buf, dest_scalar_idx, value);
}
#endif

template <unsigned Length, typename T>
inline CUDA_CALLABLE void
accum_add(det_ctx& ctx, det_accum_buf_t& buf, int64_t dest_scalar_idx, const vec_t<Length, T>& value)
{
    (void)ctx;
    const int64_t comps = static_cast<int64_t>(Length);
    if (dest_scalar_idx < 0 || dest_scalar_idx > static_cast<int64_t>(buf.num_scalars) - comps) {
        return;
    }
    for (unsigned c = 0; c < Length; ++c) {
        accum_add_scalar(buf, dest_scalar_idx + static_cast<int64_t>(c), value.c[c]);
    }
}

template <unsigned Rows, unsigned Cols, typename T>
inline CUDA_CALLABLE void
accum_add(det_ctx& ctx, det_accum_buf_t& buf, int64_t dest_scalar_idx, const mat_t<Rows, Cols, T>& value)
{
    (void)ctx;
    const int64_t comps = static_cast<int64_t>(Rows) * static_cast<int64_t>(Cols);
    if (dest_scalar_idx < 0 || dest_scalar_idx > static_cast<int64_t>(buf.num_scalars) - comps) {
        return;
    }
    for (unsigned r = 0; r < Rows; ++r) {
        for (unsigned c = 0; c < Cols; ++c) {
            accum_add_scalar(buf, dest_scalar_idx + static_cast<int64_t>(r * Cols + c), value.data[r][c]);
        }
    }
}

template <typename T>
inline CUDA_CALLABLE void accum_add(det_ctx& ctx, det_accum_buf_t& buf, int64_t dest_scalar_idx, const quat_t<T>& value)
{
    (void)ctx;
    if (dest_scalar_idx < 0 || dest_scalar_idx > static_cast<int64_t>(buf.num_scalars) - 4) {
        return;
    }
    accum_add_scalar(buf, dest_scalar_idx + 0, value.x);
    accum_add_scalar(buf, dest_scalar_idx + 1, value.y);
    accum_add_scalar(buf, dest_scalar_idx + 2, value.z);
    accum_add_scalar(buf, dest_scalar_idx + 3, value.w);
}

template <typename T>
inline CUDA_CALLABLE void
accum_add(det_ctx& ctx, det_accum_buf_t& buf, int64_t dest_scalar_idx, const transform_t<T>& value)
{
    (void)ctx;
    if (dest_scalar_idx < 0 || dest_scalar_idx > static_cast<int64_t>(buf.num_scalars) - 7) {
        return;
    }
    accum_add_scalar(buf, dest_scalar_idx + 0, value.p.c[0]);
    accum_add_scalar(buf, dest_scalar_idx + 1, value.p.c[1]);
    accum_add_scalar(buf, dest_scalar_idx + 2, value.p.c[2]);
    accum_add_scalar(buf, dest_scalar_idx + 3, value.q.x);
    accum_add_scalar(buf, dest_scalar_idx + 4, value.q.y);
    accum_add_scalar(buf, dest_scalar_idx + 5, value.q.z);
    accum_add_scalar(buf, dest_scalar_idx + 6, value.q.w);
}

inline CUDA_CALLABLE int counter_add(det_ctx& ctx, det_counter_buf_t& buf, int dest_flat_idx, int value)
{
#ifdef __CUDA_ARCH__
    int cursor = atomicAdd(&buf.cursors[ctx.idx], 1);
    if (cursor >= buf.records_per_thread) {
        if (ctx.overflow != nullptr) {
            int prev = atomicCAS(ctx.overflow, 0, ERROR_OVERFLOW);
            if (ctx.debug && prev == 0) {
                printf(
                    "Warp deterministic mode: this thread made too many atomic_add() calls; "
                    "per_thread_limit=%d array_offset=%d. Increase deterministic_max_records.\n",
                    buf.records_per_thread, dest_flat_idx
                );
            }
        }
        return 0;
    }

    int64_t record_ordinal64 = static_cast<int64_t>(ctx.idx) * buf.records_per_thread + cursor;
    if (record_ordinal64 < 0 || record_ordinal64 >= buf.capacity) {
        if (ctx.overflow != nullptr) {
            int prev = atomicCAS(ctx.overflow, 0, ERROR_OVERFLOW);
            if (ctx.debug && prev == 0) {
                printf(
                    "Warp deterministic mode: too many atomic_add() calls for the temporary capacity; "
                    "capacity=%d array_offset=%d. Increase deterministic_max_records.\n",
                    buf.capacity, dest_flat_idx
                );
            }
        }
        return 0;
    }

    int record_ordinal = static_cast<int>(record_ordinal64);

    if (ctx.phase == 0) {
        int slot = atomicAdd(buf.count, 1);
        if (slot < buf.capacity) {
            buf.record_slots[record_ordinal] = slot;
            buf.destinations[record_ordinal] = dest_flat_idx;
            buf.keys[slot] = (static_cast<int64_t>(dest_flat_idx) << 32)
                | static_cast<int64_t>(static_cast<unsigned int>(record_ordinal));
            buf.values[slot] = value;
        } else if (ctx.overflow != nullptr) {
            int prev = atomicCAS(ctx.overflow, 0, ERROR_OVERFLOW);
            if (ctx.debug && prev == 0) {
                printf(
                    "Warp deterministic mode: too many atomic_add() calls for the temporary capacity; "
                    "capacity=%d array_offset=%d. Increase deterministic_max_records.\n",
                    buf.capacity, dest_flat_idx
                );
            }
        }
        return 0;
    }

    // Return the base slot for this reservation. Values greater than one reserve
    // the contiguous range [slot, slot + value); caller code writes each element.
    int slot = buf.record_slots[record_ordinal];
    if (slot < 0 || slot >= buf.capacity) {
        report_counter_replay_divergence(ctx, cursor, dest_flat_idx, value);
        return 0;
    }
    if (buf.destinations[record_ordinal] != dest_flat_idx || buf.values[slot] != value) {
        report_counter_replay_divergence(ctx, cursor, dest_flat_idx, value);
        return 0;
    }
    return buf.prefixes[slot];
#else
    (void)ctx;
    (void)buf;
    (void)dest_flat_idx;
    (void)value;
    return 0;
#endif
}

inline CUDA_CALLABLE bool is_reachable_counter_element(const array_t<int>& target, const void* ptr)
{
#ifdef __CUDA_ARCH__
    if (target.data == nullptr || target.ndim <= 0) {
        return false;
    }

    const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    const uint64_t start = reinterpret_cast<uint64_t>(target.data);
    const int64_t offset = addr >= start ? static_cast<int64_t>(addr - start) : -static_cast<int64_t>(start - addr);
    int64_t min_offset = 0;
    int64_t max_offset = 0;

    for (int i = 0; i < target.ndim; ++i) {
        const int shape = target.shape[i];
        if (shape <= 0) {
            return false;
        }

        const int64_t extent = static_cast<int64_t>(shape - 1) * static_cast<int64_t>(target.strides[i]);
        if (extent < 0) {
            min_offset += extent;
        } else {
            max_offset += extent;
        }
    }

    if (offset < min_offset || offset > max_offset) {
        return false;
    }

    int dims[4] = { 0, 1, 2, 3 };
    for (int i = 0; i < target.ndim; ++i) {
        for (int j = i + 1; j < target.ndim; ++j) {
            const int64_t lhs = static_cast<int64_t>(target.strides[dims[i]]);
            const int64_t rhs = static_cast<int64_t>(target.strides[dims[j]]);
            const uint64_t lhs_abs = static_cast<uint64_t>(lhs < 0 ? -lhs : lhs);
            const uint64_t rhs_abs = static_cast<uint64_t>(rhs < 0 ? -rhs : rhs);
            if (rhs_abs > lhs_abs) {
                const int tmp = dims[i];
                dims[i] = dims[j];
                dims[j] = tmp;
            }
        }
    }

    int64_t remaining = offset;
    for (int k = 0; k < target.ndim; ++k) {
        const int dim = dims[k];
        const int64_t stride = target.strides[dim];
        if (stride == 0) {
            continue;
        }

        const int64_t index = remaining / stride;
        if (index < 0 || index >= target.shape[dim]) {
            return false;
        }
        remaining -= index * stride;
    }

    return remaining == 0;
#else
    (void)target;
    (void)ptr;
#endif
    return false;
}

inline CUDA_CALLABLE bool is_counter_store_target(det_ctx& ctx, const void* ptr)
{
#ifdef __CUDA_ARCH__
    if (ctx.counter_targets == nullptr) {
        return false;
    }

    for (int i = 0; i < ctx.counter_target_count; ++i) {
        if (is_reachable_counter_element(ctx.counter_targets[i], ptr)) {
            return true;
        }
    }
#else
    (void)ctx;
    (void)ptr;
#endif
    return false;
}

inline CUDA_CALLABLE bool is_global_store_target(const void* ptr)
{
#ifdef __CUDA_ARCH__
#if defined(__clang__)
    uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    unsigned int result = 0;
    asm volatile("{ .reg .pred p; isspacep.global p, %1; selp.u32 %0, 1, 0, p; }" : "=r"(result) : "l"(addr));
    return result != 0;
#else
    return __isGlobal(ptr) != 0;
#endif
#else
    (void)ptr;
    return true;
#endif
}

template <template <typename> class A, typename T>
inline CUDA_CALLABLE void array_store_if_active(det_ctx& ctx, const A<T>& buf, int i, T value)
{
    T* ptr = wp::address(buf, i);
    if (ctx.phase != 0 || !is_global_store_target(ptr) || is_counter_store_target(ctx, ptr)) {
        wp::array_store(buf, i, value);
    }
}

template <template <typename> class A, typename T>
inline CUDA_CALLABLE void array_store_if_active(det_ctx& ctx, const A<T>& buf, int i, int j, T value)
{
    T* ptr = wp::address(buf, i, j);
    if (ctx.phase != 0 || !is_global_store_target(ptr) || is_counter_store_target(ctx, ptr)) {
        wp::array_store(buf, i, j, value);
    }
}

template <template <typename> class A, typename T>
inline CUDA_CALLABLE void array_store_if_active(det_ctx& ctx, const A<T>& buf, int i, int j, int k, T value)
{
    T* ptr = wp::address(buf, i, j, k);
    if (ctx.phase != 0 || !is_global_store_target(ptr) || is_counter_store_target(ctx, ptr)) {
        wp::array_store(buf, i, j, k, value);
    }
}

template <template <typename> class A, typename T>
inline CUDA_CALLABLE void array_store_if_active(det_ctx& ctx, const A<T>& buf, int i, int j, int k, int l, T value)
{
    T* ptr = wp::address(buf, i, j, k, l);
    if (ctx.phase != 0 || !is_global_store_target(ptr) || is_counter_store_target(ctx, ptr)) {
        wp::array_store(buf, i, j, k, l, value);
    }
}

}  // namespace deterministic
}  // namespace wp

#ifdef __CUDA_ARCH__
#define WP_DET_SCATTER_OR_FALLBACK(det_ctx, helper, flat_idx, value, cpu_expr) \
    do { \
        if ((det_ctx).phase != 0) { \
            if ((helper).count != nullptr) { \
                wp::deterministic::scatter((det_ctx), (helper), static_cast<int>(flat_idx), (value)); \
            } else { \
                cpu_expr; \
            } \
        } \
    } while (0)

#define WP_DET_ACCUM_OR_FALLBACK(det_ctx, helper, scalar_idx, value, cpu_expr) \
    do { \
        if ((det_ctx).phase != 0) { \
            if ((helper).limbs != nullptr) { \
                wp::deterministic::accum_add((det_ctx), (helper), static_cast<int64_t>(scalar_idx), (value)); \
            } else { \
                cpu_expr; \
            } \
        } \
    } while (0)

#define WP_DET_COUNTER_OR_FALLBACK(out, det_ctx, helper, flat_idx, value, cpu_expr) \
    do { \
        (out) = ((helper).count != nullptr) \
            ? wp::deterministic::counter_add((det_ctx), (helper), static_cast<int>(flat_idx), (value)) \
            : 0; \
    } while (0)

#define WP_DET_STORE_IF_ACTIVE(det_ctx, ...) \
    do { \
        wp::deterministic::array_store_if_active((det_ctx), __VA_ARGS__); \
    } while (0)

#define WP_DET_SLOT_STORE_IF_ACTIVE(det_ctx, slot_lvalue, value_expr) \
    do { \
        auto& _wp_det_slot = (slot_lvalue); \
        if ((det_ctx).phase != 0 \
            || !wp::deterministic::is_global_store_target(&_wp_det_slot) \
            || wp::deterministic::is_counter_store_target((det_ctx), &_wp_det_slot)) \
        { \
            auto _wp_det_value = (value_expr); \
            wp::store(&_wp_det_slot, _wp_det_value); \
        } \
    } while (0)

#define WP_DET_SIDE_EFFECT_IF_ACTIVE(det_ctx, ...) \
    do { \
        if ((det_ctx).phase != 0) { \
            __VA_ARGS__ \
        } \
    } while (0)
#else
#define WP_DET_SCATTER_OR_FALLBACK(det_ctx, helper, flat_idx, value, cpu_expr) \
    do { \
        (void)(det_ctx); \
        (void)(helper); \
        cpu_expr; \
    } while (0)

#define WP_DET_ACCUM_OR_FALLBACK(det_ctx, helper, flat_idx, value, cpu_expr) \
    do { \
        (void)(det_ctx); \
        (void)(helper); \
        cpu_expr; \
    } while (0)

#define WP_DET_COUNTER_OR_FALLBACK(out, det_ctx, helper, flat_idx, value, cpu_expr) \
    do { \
        (void)(det_ctx); \
        (void)(helper); \
        (void)(flat_idx); \
        (void)(value); \
        cpu_expr; \
    } while (0)

#define WP_DET_STORE_IF_ACTIVE(det_ctx, ...) \
    do { \
        (void)(det_ctx); \
        wp::array_store(__VA_ARGS__); \
    } while (0)

#define WP_DET_SLOT_STORE_IF_ACTIVE(det_ctx, slot_lvalue, value_expr) \
    do { \
        (void)(det_ctx); \
        auto& _wp_det_slot = (slot_lvalue); \
        auto _wp_det_value = (value_expr); \
        wp::store(&_wp_det_slot, _wp_det_value); \
    } while (0)

#define WP_DET_SIDE_EFFECT_IF_ACTIVE(det_ctx, ...) \
    do { \
        (void)(det_ctx); \
        __VA_ARGS__ \
    } while (0)
#endif
