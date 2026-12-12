// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Deterministic mode post-kernel sort-reduce, counter scan, and superaccumulator
// finalization.
//
// After a kernel scatters (key, value) records into a temporary buffer, this
// module sorts them by key (CUB radix sort) and then applies a deterministic
// segmented reduction: records with the same destination index are accumulated
// left-to-right in thread-id order, and the result is applied to the target
// array. Consumed-return counter atomics are sorted and prefix-scanned before
// replay. In EXACT_ACCUM mode, supported floating-point additions accumulate
// directly into multi-limb integer superaccumulators that are carry-propagated
// and single-rounded here.

#include "warp.h"

#include "cuda_util.h"

#define THRUST_IGNORE_CUB_VERSION_CHECK

#include <type_traits>

#include <cub/cub.cuh>
#include <thrust/iterator/transform_iterator.h>

namespace {

// Extract the destination index (upper 32 bits) from a sort key.
__host__ __device__ __forceinline__ int dest_index_from_key(int64_t key)
{
    return static_cast<int>(static_cast<uint64_t>(key) >> 32);
}

// Reduction op identifiers (must match the Python-side constants).
enum ReduceOp {
    REDUCE_OP_ADD = 0,
    REDUCE_OP_MIN = 1,
    REDUCE_OP_MAX = 2,
};

enum ScalarType {
    SCALAR_HALF = 0,
    SCALAR_FLOAT = 1,
    SCALAR_DOUBLE = 2,
    SCALAR_INT = 3,
    SCALAR_UINT = 4,
    SCALAR_INT64 = 5,
    SCALAR_UINT64 = 6,
    SCALAR_BFLOAT16 = 7,
};

enum DeterminismLevel {
    DETERMINISTIC_NOT_GUARANTEED = 0,
    DETERMINISTIC_RUN_TO_RUN = 1,
    DETERMINISTIC_GPU_TO_GPU = 2,
    DETERMINISTIC_EXACT_ACCUM = 3,
};

constexpr int DETERMINISTIC_BLOCK_SIZE = 256;
// Keep synchronized with ERROR_COUNTER_REPLAY_DIVERGENCE and the Python launcher status code.
constexpr int DETERMINISTIC_ERROR_COUNTER_REPLAY_DIVERGENCE = 2;

inline int deterministic_num_blocks(int count)
{
    return static_cast<int>((static_cast<int64_t>(count) + DETERMINISTIC_BLOCK_SIZE - 1) / DETERMINISTIC_BLOCK_SIZE);
}

__device__ __forceinline__ bool deterministic_thread_index(int count, int& tid)
{
    int64_t linear_tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (linear_tid >= count)
        return false;

    tid = static_cast<int>(linear_tid);
    return true;
}

inline bool check_kernel_launch() { return check_cuda(cudaGetLastError()); }

inline size_t align_offset(size_t offset, size_t alignment) { return (offset + alignment - 1) & ~(alignment - 1); }

template <typename T> T* layout_array(char* base, size_t& offset, size_t count)
{
    offset = align_offset(offset, alignof(T));
    T* ptr = base ? reinterpret_cast<T*>(base + offset) : nullptr;
    offset += count * sizeof(T);
    return ptr;
}

char* layout_bytes(char* base, size_t& offset, size_t count)
{
    offset = align_offset(offset, 256);
    char* ptr = base ? base + offset : nullptr;
    offset += count;
    return ptr;
}

__global__ void init_record_indices_kernel(int* indices, int count)
{
    int tid;
    if (!deterministic_thread_index(count, tid))
        return;

    indices[tid] = tid;
}

struct CounterPrefixState {
    int dest;
    int sum;
};

struct CounterPrefixOp {
    __host__ __device__ CounterPrefixState operator()(const CounterPrefixState& a, const CounterPrefixState& b) const
    {
        if (a.dest == b.dest) {
            return CounterPrefixState { b.dest, a.sum + b.sum };
        }
        return b;
    }
};

__global__ void make_counter_prefix_states_kernel(
    const int64_t* __restrict__ sorted_keys,
    const int* __restrict__ sorted_indices,
    const int* __restrict__ values,
    const int* __restrict__ counter_bases,
    CounterPrefixState* __restrict__ states,
    int counter_size,
    int count
)
{
    int tid;
    if (!deterministic_thread_index(count, tid))
        return;

    int dest = dest_index_from_key(sorted_keys[tid]);
    int original_slot = sorted_indices[tid];
    int value = dest < 0 ? 0 : values[original_slot];

    if (dest >= 0 && dest < counter_size) {
        bool is_head = (tid == 0) || (dest_index_from_key(sorted_keys[tid - 1]) != dest);
        if (is_head) {
            value += counter_bases[dest];
        }
    }

    states[tid] = CounterPrefixState { dest, value };
}

__global__ void scatter_counter_prefixes_kernel(
    const int64_t* __restrict__ sorted_keys,
    const int* __restrict__ sorted_indices,
    const int* __restrict__ values,
    const CounterPrefixState* __restrict__ inclusive_prefixes,
    int* __restrict__ prefixes,
    int* __restrict__ counter_totals,
    int counter_size,
    int count
)
{
    int tid;
    if (!deterministic_thread_index(count, tid))
        return;

    int dest = dest_index_from_key(sorted_keys[tid]);
    int original_slot = sorted_indices[tid];
    if (dest < 0 || original_slot < 0)
        return;

    int value = values[original_slot];
    int inclusive = inclusive_prefixes[tid].sum;
    prefixes[original_slot] = inclusive - value;

    bool is_tail = (tid == count - 1) || (dest_index_from_key(sorted_keys[tid + 1]) != dest);
    if (is_tail && dest < counter_size) {
        counter_totals[dest] = inclusive;
    }
}

__global__ void writeback_counter_totals_kernel(
    const int64_t* __restrict__ keys,
    int count,
    const int* __restrict__ counter_totals,
    int* __restrict__ counters,
    int counter_size
)
{
    int tid;
    if (!deterministic_thread_index(count, tid))
        return;

    int dest = dest_index_from_key(keys[tid]);
    if (dest >= 0 && dest < counter_size) {
        counters[dest] = counter_totals[dest];
    }
}

__global__ void validate_counter_replay_kernel(
    const int* __restrict__ expected_counts,
    const int* __restrict__ replay_counts,
    int count,
    int* __restrict__ error,
    int debug
)
{
    int tid;
    if (!deterministic_thread_index(count, tid))
        return;

    int expected = expected_counts[tid];
    int replayed = replay_counts[tid];
    if (expected == replayed)
        return;

    int previous = atomicCAS(error, 0, DETERMINISTIC_ERROR_COUNTER_REPLAY_DIVERGENCE);
    if (debug && previous == 0) {
        printf(
            "Warp deterministic mode: a thread made a different number of atomic_add() calls while assigning "
            "stable slots; thread=%d expected_calls=%d actual_calls=%d\n",
            tid, expected, replayed
        );
    }
}

template <typename T> struct ReduceByKeyOp {
    int op;

    __host__ __device__ T operator()(const T& a, const T& b) const
    {
        switch (op) {
        case REDUCE_OP_ADD:
            return a + b;
        case REDUCE_OP_MIN:
            return wp::min(a, b);
        case REDUCE_OP_MAX:
            return wp::max(a, b);
        default:
            return a;
        }
    }
};

struct DestIndexTransform {
    __host__ __device__ int operator()(const int64_t& key) const { return dest_index_from_key(key); }
};

// Compact float-only fold-3 binned accumulator for deterministic summation.
// Adapted from the MIT-licensed feature/cuda fork of
// maddyscientist/reproducible_floating_sums at commit
// b5a065741d4ea459437ca004b508de9dcb6a3e52, itself forked from
// r-barnes/reproducible_floating_sums. Copyright 2022 Richard Barnes,
// Peter Ahrens, and James Demmel. See
// licenses/reproducible_floating_sums-LICENSE.txt.
//
// The accumulator implements the binned summation method described by Ahrens,
// Demmel, and Nguyen (2020), "Algorithms for Efficient Reproducible Floating
// Point Summation."
//
// CUB may choose different reduction trees from launch to launch. Reducing
// binned accumulators instead of raw floats makes scalar float addition stable
// across those trees.
struct BinnedFloatAccumulator {
    static constexpr int FOLD = 3;
    static constexpr int BIN_WIDTH = 13;
    static constexpr int MIN_EXP = -125;
    static constexpr int MAX_EXP = 128;
    static constexpr int MANT_DIG = 24;
    static constexpr int MAXINDEX = ((MAX_EXP - MIN_EXP + MANT_DIG - 1) / BIN_WIDTH) - 1;
    static constexpr int EXP_BIAS = MAX_EXP - 2;
    static constexpr float COMPRESSION = 1.0f / 4096.0f;
    static constexpr float EXPANSION = 4096.0f;

    float primary[FOLD];
    float carry[FOLD];

    __host__ __device__ BinnedFloatAccumulator()
    {
        primary[0] = primary[1] = primary[2] = 0.0f;
        carry[0] = carry[1] = carry[2] = 0.0f;
    }

    __host__ __device__ static uint32_t float_bits(float x)
    {
        union {
            float f;
            uint32_t u;
        } v;
        v.f = x;
        return v.u;
    }

    __host__ __device__ static float bits_float(uint32_t x)
    {
        union {
            uint32_t u;
            float f;
        } v;
        v.u = x;
        return v.f;
    }

    __host__ __device__ static int exp_bits(float x) { return (float_bits(x) >> (MANT_DIG - 1)) & 0xff; }

    __host__ __device__ static bool is_nan_or_inf(float x) { return (float_bits(x) & 0x7f800000u) == 0x7f800000u; }

    __host__ __device__ static float reference_bin(int index)
    {
        if (index <= 0)
            return ldexpf(0.75f, MAX_EXP);
        if (index > MAXINDEX)
            index = MAXINDEX;
        return ldexpf(0.75f, MAX_EXP + MANT_DIG - BIN_WIDTH + 1 - index * BIN_WIDTH);
    }

    __host__ __device__ static int value_index(float x)
    {
        int exp = exp_bits(x);
        if (exp == 0) {
            if (x == 0.0f)
                return MAXINDEX;
            frexpf(x, &exp);
            int index = (MAX_EXP - exp) / BIN_WIDTH;
            return index < MAXINDEX ? index : MAXINDEX;
        }
        return ((MAX_EXP + EXP_BIAS) - exp) / BIN_WIDTH;
    }

    __host__ __device__ int accumulator_index() const
    {
        return ((MAX_EXP + MANT_DIG - BIN_WIDTH + 1 + EXP_BIAS) - exp_bits(primary[0])) / BIN_WIDTH;
    }

    __host__ __device__ bool accumulator_index0() const { return exp_bits(primary[0]) == MAX_EXP + EXP_BIAS; }

    __host__ __device__ void update(float max_abs_val)
    {
        if (is_nan_or_inf(primary[0]))
            return;

        int x_index = value_index(fabsf(max_abs_val));
        if (primary[0] == 0.0f) {
            for (int i = 0; i < FOLD; ++i) {
                primary[i] = reference_bin(x_index + i);
                carry[i] = 0.0f;
            }
            return;
        }

        int shift = accumulator_index() - x_index;
        if (shift <= 0)
            return;

        for (int i = FOLD - 1; i >= 1; --i) {
            if (i < shift)
                break;
            primary[i] = primary[i - shift];
            carry[i] = carry[i - shift];
        }
        for (int i = 0; i < FOLD; ++i) {
            if (i >= shift)
                break;
            primary[i] = reference_bin(x_index + i);
            carry[i] = 0.0f;
        }
    }

    __host__ __device__ void deposit(float value)
    {
        if (is_nan_or_inf(value) || is_nan_or_inf(primary[0])) {
            primary[0] += value;
            return;
        }

        float x = value;
        if (accumulator_index0()) {
            float m = primary[0];
            float qd = x * COMPRESSION;
            qd = bits_float(float_bits(qd) | 1u);
            qd += m;
            primary[0] = qd;
            m -= qd;
            m *= EXPANSION * 0.5f;
            x += m;
            x += m;

            for (int i = 1; i < FOLD - 1; ++i) {
                m = primary[i];
                qd = bits_float(float_bits(x) | 1u);
                qd += m;
                primary[i] = qd;
                m -= qd;
                x += m;
            }
            qd = bits_float(float_bits(x) | 1u);
            primary[FOLD - 1] += qd;
        } else {
            for (int i = 0; i < FOLD - 1; ++i) {
                float m = primary[i];
                float qd = bits_float(float_bits(x) | 1u);
                qd += m;
                primary[i] = qd;
                m -= qd;
                x += m;
            }
            float qd = bits_float(float_bits(x) | 1u);
            primary[FOLD - 1] += qd;
        }
    }

    __host__ __device__ void renorm()
    {
        if (primary[0] == 0.0f || is_nan_or_inf(primary[0]))
            return;

        for (int i = 0; i < FOLD; ++i) {
            uint32_t bits = float_bits(primary[i]);
            carry[i] += static_cast<float>(static_cast<int>((bits >> (MANT_DIG - 3)) & 3u) - 2);
            bits &= ~(1u << (MANT_DIG - 3));
            bits |= 1u << (MANT_DIG - 2);
            primary[i] = bits_float(bits);
        }
    }

    __host__ __device__ void add(float value)
    {
        if (is_nan_or_inf(value)) {
            primary[0] += value;
            return;
        }
        update(value);
        deposit(value);
        renorm();
    }

    __host__ __device__ void add(const BinnedFloatAccumulator& other)
    {
        if (other.primary[0] == 0.0f)
            return;
        if (primary[0] == 0.0f) {
            for (int i = 0; i < FOLD; ++i) {
                primary[i] = other.primary[i];
                carry[i] = other.carry[i];
            }
            return;
        }
        if (is_nan_or_inf(other.primary[0]) || is_nan_or_inf(primary[0])) {
            primary[0] += other.primary[0];
            return;
        }

        const int x_index = other.accumulator_index();
        const int y_index = accumulator_index();
        const int shift = y_index - x_index;
        if (shift > 0) {
            for (int i = FOLD - 1; i >= 1; --i) {
                if (i < shift)
                    break;
                primary[i] = other.primary[i] + (primary[i - shift] - reference_bin(y_index + i - shift));
                carry[i] = other.carry[i] + carry[i - shift];
            }
            for (int i = 0; i < FOLD; ++i) {
                if (i == shift)
                    break;
                primary[i] = other.primary[i];
                carry[i] = other.carry[i];
            }
        } else if (shift < 0) {
            for (int i = 0; i < FOLD; ++i) {
                if (i < -shift)
                    continue;
                primary[i] += other.primary[i + shift] - reference_bin(x_index + i + shift);
                carry[i] += other.carry[i + shift];
            }
        } else {
            for (int i = 0; i < FOLD; ++i) {
                primary[i] += other.primary[i] - reference_bin(x_index + i);
                carry[i] += other.carry[i];
            }
        }
        renorm();
    }

    __host__ __device__ float to_float() const
    {
        if (is_nan_or_inf(primary[0]) || primary[0] == 0.0f)
            return primary[0];

        int i = 0;
        double y = 0.0;
        const int x_index = accumulator_index();
        if (x_index == 0) {
            y += static_cast<double>(carry[0]) * static_cast<double>(reference_bin(0) / 6.0f)
                * static_cast<double>(EXPANSION);
            y += static_cast<double>(carry[1]) * static_cast<double>(reference_bin(1) / 6.0f);
            y += static_cast<double>(primary[0] - reference_bin(0)) * static_cast<double>(EXPANSION);
            i = 2;
        } else {
            y += static_cast<double>(carry[0]) * static_cast<double>(reference_bin(x_index) / 6.0f);
            i = 1;
        }
        for (; i < FOLD; ++i) {
            y += static_cast<double>(carry[i]) * static_cast<double>(reference_bin(x_index + i) / 6.0f);
            y += static_cast<double>(primary[i - 1] - reference_bin(x_index + i - 1));
        }
        y += static_cast<double>(primary[FOLD - 1] - reference_bin(x_index + FOLD - 1));
        return static_cast<float>(y);
    }
};

struct FloatToBinnedAccumulator {
    __host__ __device__ BinnedFloatAccumulator operator()(const float& value) const
    {
        BinnedFloatAccumulator accum;
        accum.add(value);
        return accum;
    }
};

// Composite Warp values are stored as one scatter record containing several
// scalar components. After sorting by destination, keep the sorted record index
// and project one component at a time into CUB's single value stream.
struct ComponentToBinnedAccumulator {
    const float* values;
    int components;
    int component;

    __host__ __device__ BinnedFloatAccumulator operator()(const int& record_index) const
    {
        BinnedFloatAccumulator accum;
        accum.add(values[static_cast<int64_t>(record_index) * components + component]);
        return accum;
    }
};

struct BinnedAccumulatorAddOp {
    __host__ __device__ BinnedFloatAccumulator
    operator()(const BinnedFloatAccumulator& a, const BinnedFloatAccumulator& b) const
    {
        BinnedFloatAccumulator result = a;
        result.add(b);
        return result;
    }
};

__global__ void apply_binned_float_scalar_kernel(
    const int* __restrict__ unique_dests,
    const BinnedFloatAccumulator* __restrict__ aggregates,
    const int* __restrict__ num_runs,
    float* __restrict__ dest_array,
    int dest_size
)
{
    int tid;
    if (!deterministic_thread_index(*num_runs, tid))
        return;

    int dest = unique_dests[tid];
    if (dest < 0 || dest >= dest_size)
        return;

    dest_array[dest] = dest_array[dest] + aggregates[tid].to_float();
}

__global__ void apply_binned_float_component_kernel(
    const int* __restrict__ unique_dests,
    const BinnedFloatAccumulator* __restrict__ aggregates,
    const int* __restrict__ num_runs,
    float* __restrict__ dest_array,
    int dest_size,
    int components,
    int component
)
{
    int tid;
    if (!deterministic_thread_index(*num_runs, tid))
        return;

    int dest = unique_dests[tid];
    if (dest < 0 || dest >= dest_size)
        return;

    dest_array[static_cast<int64_t>(dest) * components + component] += aggregates[tid].to_float();
}

template <typename T>
void query_raw_scalar_temp_sizes(
    int count, int op, cudaStream_t stream, size_t& sort_temp_size, size_t& reduce_temp_size
)
{
    sort_temp_size = 0;
    reduce_temp_size = 0;

    cub::DoubleBuffer<int64_t> d_keys(nullptr, nullptr);
    cub::DoubleBuffer<T> d_values(nullptr, nullptr);
    check_cuda(
        cub::DeviceRadixSort::SortPairs(
            nullptr, sort_temp_size, d_keys, d_values, count, 0, sizeof(int64_t) * 8, stream
        )
    );

    auto dest_keys = thrust::make_transform_iterator(static_cast<int64_t*>(nullptr), DestIndexTransform {});
    ReduceByKeyOp<T> reduce_op { op };
    check_cuda(
        cub::DeviceReduce::ReduceByKey(
            nullptr, reduce_temp_size, dest_keys, static_cast<int*>(nullptr), static_cast<T*>(nullptr),
            static_cast<T*>(nullptr), static_cast<int*>(nullptr), reduce_op, count, stream
        )
    );
}

void query_binned_float_scalar_temp_sizes(
    int count, cudaStream_t stream, size_t& sort_temp_size, size_t& reduce_temp_size
)
{
    sort_temp_size = 0;
    reduce_temp_size = 0;

    cub::DoubleBuffer<int64_t> d_keys(nullptr, nullptr);
    cub::DoubleBuffer<float> d_values(nullptr, nullptr);
    check_cuda(
        cub::DeviceRadixSort::SortPairs(
            nullptr, sort_temp_size, d_keys, d_values, count, 0, sizeof(int64_t) * 8, stream
        )
    );

    auto dest_keys = thrust::make_transform_iterator(static_cast<int64_t*>(nullptr), DestIndexTransform {});
    auto accum_values = thrust::make_transform_iterator(static_cast<float*>(nullptr), FloatToBinnedAccumulator {});
    BinnedAccumulatorAddOp reduce_op {};
    check_cuda(
        cub::DeviceReduce::ReduceByKey(
            nullptr, reduce_temp_size, dest_keys, static_cast<int*>(nullptr), accum_values,
            static_cast<BinnedFloatAccumulator*>(nullptr), static_cast<int*>(nullptr), reduce_op, count, stream
        )
    );
}

template <typename T> size_t raw_scalar_workspace_size(int count, int op, cudaStream_t stream)
{
    if (count <= 0)
        return 0;

    size_t sort_temp_size = 0;
    size_t reduce_temp_size = 0;
    query_raw_scalar_temp_sizes<T>(count, op, stream, sort_temp_size, reduce_temp_size);

    size_t offset = 0;
    layout_array<int64_t>(nullptr, offset, count);
    layout_array<T>(nullptr, offset, count);
    layout_bytes(nullptr, offset, sort_temp_size);
    layout_array<int>(nullptr, offset, count);
    layout_array<T>(nullptr, offset, count);
    layout_array<int>(nullptr, offset, 1);
    layout_bytes(nullptr, offset, reduce_temp_size);
    return offset;
}

size_t binned_float_scalar_workspace_size(int count, cudaStream_t stream)
{
    if (count <= 0)
        return 0;

    size_t sort_temp_size = 0;
    size_t reduce_temp_size = 0;
    query_binned_float_scalar_temp_sizes(count, stream, sort_temp_size, reduce_temp_size);

    size_t offset = 0;
    layout_array<int64_t>(nullptr, offset, count);
    layout_array<float>(nullptr, offset, count);
    layout_bytes(nullptr, offset, sort_temp_size);
    layout_array<int>(nullptr, offset, count);
    layout_array<BinnedFloatAccumulator>(nullptr, offset, count);
    layout_array<int>(nullptr, offset, 1);
    layout_bytes(nullptr, offset, reduce_temp_size);
    return offset;
}

void query_generic_sort_temp_size(int count, cudaStream_t stream, size_t& sort_temp_size)
{
    sort_temp_size = 0;

    cub::DoubleBuffer<int64_t> d_keys(nullptr, nullptr);
    cub::DoubleBuffer<int> d_indices(nullptr, nullptr);
    check_cuda(
        cub::DeviceRadixSort::SortPairs(
            nullptr, sort_temp_size, d_keys, d_indices, count, 0, sizeof(int64_t) * 8, stream
        )
    );
}

void query_binned_component_temp_sizes(int count, cudaStream_t stream, size_t& sort_temp_size, size_t& reduce_temp_size)
{
    query_generic_sort_temp_size(count, stream, sort_temp_size);

    reduce_temp_size = 0;
    auto dest_keys = thrust::make_transform_iterator(static_cast<int64_t*>(nullptr), DestIndexTransform {});
    auto accum_values
        = thrust::make_transform_iterator(static_cast<int*>(nullptr), ComponentToBinnedAccumulator { nullptr, 1, 0 });
    BinnedAccumulatorAddOp reduce_op {};
    check_cuda(
        cub::DeviceReduce::ReduceByKey(
            nullptr, reduce_temp_size, dest_keys, static_cast<int*>(nullptr), accum_values,
            static_cast<BinnedFloatAccumulator*>(nullptr), static_cast<int*>(nullptr), reduce_op, count, stream
        )
    );
}

size_t generic_workspace_size(int count, cudaStream_t stream)
{
    if (count <= 0)
        return 0;

    size_t sort_temp_size = 0;
    query_generic_sort_temp_size(count, stream, sort_temp_size);

    size_t offset = 0;
    layout_array<int64_t>(nullptr, offset, count);
    layout_array<int>(nullptr, offset, count);
    layout_array<int>(nullptr, offset, count);
    layout_bytes(nullptr, offset, sort_temp_size);
    return offset;
}

size_t binned_float_component_workspace_size(int count, cudaStream_t stream)
{
    if (count <= 0)
        return 0;

    size_t sort_temp_size = 0;
    size_t reduce_temp_size = 0;
    query_binned_component_temp_sizes(count, stream, sort_temp_size, reduce_temp_size);

    size_t offset = 0;
    layout_array<int64_t>(nullptr, offset, count);
    layout_array<int>(nullptr, offset, count);
    layout_array<int>(nullptr, offset, count);
    layout_bytes(nullptr, offset, sort_temp_size);
    layout_array<int>(nullptr, offset, count);
    layout_array<BinnedFloatAccumulator>(nullptr, offset, count);
    layout_array<int>(nullptr, offset, 1);
    layout_bytes(nullptr, offset, reduce_temp_size);
    return offset;
}

void query_counter_scan_temp_size(int count, cudaStream_t stream, size_t& scan_temp_size)
{
    scan_temp_size = 0;

    CounterPrefixState* states = nullptr;
    CounterPrefixState* prefixes = nullptr;
    CounterPrefixOp op {};
    check_cuda(cub::DeviceScan::InclusiveScan(nullptr, scan_temp_size, states, prefixes, op, count, stream));
}

size_t counter_workspace_size(int count, cudaStream_t stream)
{
    if (count <= 0)
        return 0;

    size_t sort_temp_size = 0;
    size_t scan_temp_size = 0;
    query_generic_sort_temp_size(count, stream, sort_temp_size);
    query_counter_scan_temp_size(count, stream, scan_temp_size);

    size_t offset = 0;
    layout_array<int64_t>(nullptr, offset, count);
    layout_array<int>(nullptr, offset, count);
    layout_array<int>(nullptr, offset, count);
    layout_bytes(nullptr, offset, sort_temp_size);
    layout_array<CounterPrefixState>(nullptr, offset, count);
    layout_array<CounterPrefixState>(nullptr, offset, count);
    layout_bytes(nullptr, offset, scan_temp_size);
    return offset;
}

template <typename T>
size_t deterministic_workspace_size(int count, int op, int components, int determinism_level, cudaStream_t stream)
{
    // RUN_TO_RUN float add uses binned accumulators so CUB's parallel reduce
    // tree cannot perturb the final bits. Keep the scalar path lean; composite
    // values need a record-index sort so each component can be projected later.
    // EXACT_ACCUM targets that fall back to scatter-sort-reduce (such as
    // float64 or min/max) fall through to the GPU_TO_GPU segmented path so
    // mixed kernels preserve cross-architecture determinism.
    if (determinism_level == DETERMINISTIC_RUN_TO_RUN) {
        if constexpr (std::is_same<T, float>::value) {
            if (op == REDUCE_OP_ADD) {
                if (components == 1) {
                    return binned_float_scalar_workspace_size(count, stream);
                }
                return binned_float_component_workspace_size(count, stream);
            }
        }
        if (components == 1) {
            return raw_scalar_workspace_size<T>(count, op, stream);
        }
    }
    return generic_workspace_size(count, stream);
}

// Scalar-only (components == 1); widen indexing to int64_t if extended to
// multi-component types (see deterministic_reduce_kernel).
template <typename T>
__global__ void apply_reduced_runs_kernel(
    const int* __restrict__ unique_dests,
    const T* __restrict__ aggregates,
    const int* __restrict__ num_runs,
    T* __restrict__ dest_array,
    int dest_size,
    int op
)
{
    int tid;
    if (!deterministic_thread_index(*num_runs, tid))
        return;

    int dest = unique_dests[tid];
    if (dest < 0 || dest >= dest_size)
        return;

    switch (op) {
    case REDUCE_OP_ADD:
        dest_array[dest] = dest_array[dest] + aggregates[tid];
        break;
    case REDUCE_OP_MIN:
        dest_array[dest] = wp::min(dest_array[dest], aggregates[tid]);
        break;
    case REDUCE_OP_MAX:
        dest_array[dest] = wp::max(dest_array[dest], aggregates[tid]);
        break;
    }
}

// Kernel that walks the sorted scatter records and applies a deterministic
// segmented reduction.  Each thread handles one contiguous run of records that
// target the same destination index.
//
// We identify segment boundaries by comparing adjacent keys' upper 32 bits.
// A prefix "segment-head" scan finds the start of each segment, and each
// segment-head thread accumulates its segment sequentially.
template <typename T>
__global__ void deterministic_reduce_kernel(
    const int64_t* __restrict__ sorted_keys,
    const int* __restrict__ sorted_indices,
    const T* __restrict__ values,
    int num_records,
    int components,
    T* __restrict__ dest_array,
    int dest_size,
    int op
)
{
    int tid;
    if (!deterministic_thread_index(num_records, tid))
        return;

    // A thread is a segment head if it is the first record, or its dest index
    // differs from the previous record's.
    int my_dest = dest_index_from_key(sorted_keys[tid]);
    bool is_head = (tid == 0) || (dest_index_from_key(sorted_keys[tid - 1]) != my_dest);

    if (!is_head)
        return;

    if (my_dest < 0 || my_dest >= dest_size)
        return;

    int64_t base = static_cast<int64_t>(sorted_indices[tid]) * components;
    int64_t dest_base = static_cast<int64_t>(my_dest) * components;

    // Accumulate each segment sequentially to preserve a deterministic
    // left-to-right order. This intentionally favors determinism over
    // throughput for highly contended destinations in gpu_to_gpu mode.
    for (int c = 0; c < components; ++c) {
        T accum = values[base + c];
        for (int i = tid + 1; i < num_records; ++i) {
            if (dest_index_from_key(sorted_keys[i]) != my_dest)
                break;
            T val = values[static_cast<int64_t>(sorted_indices[i]) * components + c];
            switch (op) {
            case REDUCE_OP_ADD:
                accum = accum + val;
                break;
            case REDUCE_OP_MIN:
                accum = wp::min(accum, val);
                break;
            case REDUCE_OP_MAX:
                accum = wp::max(accum, val);
                break;
            }
        }

        switch (op) {
        case REDUCE_OP_ADD:
            dest_array[dest_base + c] = dest_array[dest_base + c] + accum;
            break;
        case REDUCE_OP_MIN:
            dest_array[dest_base + c] = wp::min(dest_array[dest_base + c], accum);
            break;
        case REDUCE_OP_MAX:
            dest_array[dest_base + c] = wp::max(dest_array[dest_base + c], accum);
            break;
        }
    }
}

// Scalar float add has its own binned path below. This raw scalar path remains
// for scalar min/max and non-float-add reductions where CUB can reduce the
// value type directly.
template <typename T>
void reduce_raw_scalar_run_to_run(
    int64_t* keys, T* values, int count, T* dest_array, int dest_size, int op, void* workspace, size_t workspace_size
)
{
    if (count <= 0)
        return;

    ContextGuard guard(wp_cuda_context_get_current());
    cudaStream_t stream = static_cast<cudaStream_t>(wp_cuda_stream_get_current());

    size_t required_workspace_size = raw_scalar_workspace_size<T>(count, op, stream);
    if (workspace == nullptr || workspace_size < required_workspace_size) {
        check_cuda(cudaErrorInvalidValue);
        return;
    }

    size_t sort_temp_size = 0;
    size_t reduce_temp_size = 0;
    query_raw_scalar_temp_sizes<T>(count, op, stream, sort_temp_size, reduce_temp_size);

    char* workspace_bytes = static_cast<char*>(workspace);
    size_t offset = 0;
    int64_t* alt_keys = layout_array<int64_t>(workspace_bytes, offset, count);
    T* alt_values = layout_array<T>(workspace_bytes, offset, count);
    void* sort_temp = layout_bytes(workspace_bytes, offset, sort_temp_size);
    int* unique_dests = layout_array<int>(workspace_bytes, offset, count);
    T* aggregates = layout_array<T>(workspace_bytes, offset, count);
    int* num_runs = layout_array<int>(workspace_bytes, offset, 1);
    void* reduce_temp = layout_bytes(workspace_bytes, offset, reduce_temp_size);

    cub::DoubleBuffer<int64_t> d_keys(keys, alt_keys);
    cub::DoubleBuffer<T> d_values(values, alt_values);

    check_cuda(
        cub::DeviceRadixSort::SortPairs(
            sort_temp, sort_temp_size, d_keys, d_values, count, 0, sizeof(int64_t) * 8, stream
        )
    );

    auto dest_keys = thrust::make_transform_iterator(d_keys.Current(), DestIndexTransform {});

    ReduceByKeyOp<T> reduce_op { op };
    check_cuda(
        cub::DeviceReduce::ReduceByKey(
            reduce_temp, reduce_temp_size, dest_keys, unique_dests, d_values.Current(), aggregates, num_runs, reduce_op,
            count, stream
        )
    );

    const int num_blocks = deterministic_num_blocks(count);
    apply_reduced_runs_kernel<T><<<num_blocks, DETERMINISTIC_BLOCK_SIZE, 0, stream>>>(
        unique_dests, aggregates, num_runs, dest_array, dest_size, op
    );
    check_kernel_launch();
}

// Scalar float add fast path. Sort key/value pairs directly, convert each
// value to a binned accumulator, and let CUB reduce accumulators by key.
void reduce_binned_float_scalar_run_to_run(
    int64_t* keys, float* values, int count, float* dest_array, int dest_size, void* workspace, size_t workspace_size
)
{
    if (count <= 0)
        return;

    ContextGuard guard(wp_cuda_context_get_current());
    cudaStream_t stream = static_cast<cudaStream_t>(wp_cuda_stream_get_current());

    size_t required_workspace_size = binned_float_scalar_workspace_size(count, stream);
    if (workspace == nullptr || workspace_size < required_workspace_size) {
        check_cuda(cudaErrorInvalidValue);
        return;
    }

    size_t sort_temp_size = 0;
    size_t reduce_temp_size = 0;
    query_binned_float_scalar_temp_sizes(count, stream, sort_temp_size, reduce_temp_size);

    char* workspace_bytes = static_cast<char*>(workspace);
    size_t offset = 0;
    int64_t* alt_keys = layout_array<int64_t>(workspace_bytes, offset, count);
    float* alt_values = layout_array<float>(workspace_bytes, offset, count);
    void* sort_temp = layout_bytes(workspace_bytes, offset, sort_temp_size);
    int* unique_dests = layout_array<int>(workspace_bytes, offset, count);
    BinnedFloatAccumulator* aggregates = layout_array<BinnedFloatAccumulator>(workspace_bytes, offset, count);
    int* num_runs = layout_array<int>(workspace_bytes, offset, 1);
    void* reduce_temp = layout_bytes(workspace_bytes, offset, reduce_temp_size);

    cub::DoubleBuffer<int64_t> d_keys(keys, alt_keys);
    cub::DoubleBuffer<float> d_values(values, alt_values);

    check_cuda(
        cub::DeviceRadixSort::SortPairs(
            sort_temp, sort_temp_size, d_keys, d_values, count, 0, sizeof(int64_t) * 8, stream
        )
    );

    auto dest_keys = thrust::make_transform_iterator(d_keys.Current(), DestIndexTransform {});
    auto accum_values = thrust::make_transform_iterator(d_values.Current(), FloatToBinnedAccumulator {});

    BinnedAccumulatorAddOp reduce_op {};
    check_cuda(
        cub::DeviceReduce::ReduceByKey(
            reduce_temp, reduce_temp_size, dest_keys, unique_dests, accum_values, aggregates, num_runs, reduce_op,
            count, stream
        )
    );

    const int num_blocks = deterministic_num_blocks(count);
    apply_binned_float_scalar_kernel<<<num_blocks, DETERMINISTIC_BLOCK_SIZE, 0, stream>>>(
        unique_dests, aggregates, num_runs, dest_array, dest_size
    );
    check_kernel_launch();
}

// Composite float add fast path. Sort key/record-index pairs once, then run
// one binned ReduceByKey per component. The reduce scratch buffers are reused
// safely because all work is enqueued on the current CUDA stream.
void reduce_binned_float_components_run_to_run(
    int64_t* keys,
    float* values,
    int count,
    float* dest_array,
    int dest_size,
    int components,
    void* workspace,
    size_t workspace_size
)
{
    if (count <= 0)
        return;

    ContextGuard guard(wp_cuda_context_get_current());
    cudaStream_t stream = static_cast<cudaStream_t>(wp_cuda_stream_get_current());

    size_t required_workspace_size = binned_float_component_workspace_size(count, stream);
    if (workspace == nullptr || workspace_size < required_workspace_size) {
        check_cuda(cudaErrorInvalidValue);
        return;
    }

    size_t sort_temp_size = 0;
    size_t reduce_temp_size = 0;
    query_binned_component_temp_sizes(count, stream, sort_temp_size, reduce_temp_size);

    char* workspace_bytes = static_cast<char*>(workspace);
    size_t offset = 0;
    int64_t* alt_keys = layout_array<int64_t>(workspace_bytes, offset, count);
    int* record_indices = layout_array<int>(workspace_bytes, offset, count);
    int* alt_record_indices = layout_array<int>(workspace_bytes, offset, count);
    void* sort_temp = layout_bytes(workspace_bytes, offset, sort_temp_size);
    int* unique_dests = layout_array<int>(workspace_bytes, offset, count);
    BinnedFloatAccumulator* aggregates = layout_array<BinnedFloatAccumulator>(workspace_bytes, offset, count);
    int* num_runs = layout_array<int>(workspace_bytes, offset, 1);
    void* reduce_temp = layout_bytes(workspace_bytes, offset, reduce_temp_size);

    const int num_blocks = deterministic_num_blocks(count);
    init_record_indices_kernel<<<num_blocks, DETERMINISTIC_BLOCK_SIZE, 0, stream>>>(record_indices, count);
    if (!check_kernel_launch())
        return;

    cub::DoubleBuffer<int64_t> d_keys(keys, alt_keys);
    cub::DoubleBuffer<int> d_indices(record_indices, alt_record_indices);

    // Sort by destination and deterministic record order. The payload is a
    // record index, not a float value, so every component can reuse this order.
    check_cuda(
        cub::DeviceRadixSort::SortPairs(
            sort_temp, sort_temp_size, d_keys, d_indices, count, 0, sizeof(int64_t) * 8, stream
        )
    );

    auto dest_keys = thrust::make_transform_iterator(d_keys.Current(), DestIndexTransform {});
    BinnedAccumulatorAddOp reduce_op {};

    // CUB ReduceByKey accepts one value stream, so flatten composite values by
    // reducing each component stream separately.
    for (int component = 0; component < components; ++component) {
        auto accum_values = thrust::make_transform_iterator(
            d_indices.Current(), ComponentToBinnedAccumulator { values, components, component }
        );
        check_cuda(
            cub::DeviceReduce::ReduceByKey(
                reduce_temp, reduce_temp_size, dest_keys, unique_dests, accum_values, aggregates, num_runs, reduce_op,
                count, stream
            )
        );

        apply_binned_float_component_kernel<<<num_blocks, DETERMINISTIC_BLOCK_SIZE, 0, stream>>>(
            unique_dests, aggregates, num_runs, dest_array, dest_size, components, component
        );
        if (!check_kernel_launch())
            return;
    }
}

// Sort the scatter buffer by key using CUB radix sort, then launch the
// reduce kernel.
template <typename T>
void deterministic_sort_reduce_device(
    int64_t* keys,
    T* values,
    int count,
    T* dest_array,
    int dest_size,
    int op,
    int components,
    int determinism_level,
    void* workspace,
    size_t workspace_size
)
{
    if (count <= 0)
        return;

    if (determinism_level == DETERMINISTIC_RUN_TO_RUN) {
        if constexpr (std::is_same<T, float>::value) {
            if (op == REDUCE_OP_ADD) {
                if (components == 1) {
                    reduce_binned_float_scalar_run_to_run(
                        keys, values, count, dest_array, dest_size, workspace, workspace_size
                    );
                } else {
                    reduce_binned_float_components_run_to_run(
                        keys, values, count, dest_array, dest_size, components, workspace, workspace_size
                    );
                }
                return;
            }
        }
        if (components == 1) {
            reduce_raw_scalar_run_to_run(keys, values, count, dest_array, dest_size, op, workspace, workspace_size);
            return;
        }
    }

    ContextGuard guard(wp_cuda_context_get_current());
    cudaStream_t stream = static_cast<cudaStream_t>(wp_cuda_stream_get_current());

    size_t required_workspace_size = generic_workspace_size(count, stream);
    if (workspace == nullptr || workspace_size < required_workspace_size) {
        check_cuda(cudaErrorInvalidValue);
        return;
    }

    size_t sort_temp_size = 0;
    query_generic_sort_temp_size(count, stream, sort_temp_size);

    // --- Sort by key ---
    // The input buffers have a fixed capacity. Unused slots are initialized
    // with key == -1. CUB orders that signed key before valid non-negative
    // destination keys, and the reduce kernels ignore invalid destinations.
    // Sort keys together with record indices, then reduce from the original
    // value buffer component-wise.
    char* workspace_bytes = static_cast<char*>(workspace);
    size_t offset = 0;
    int64_t* alt_keys = layout_array<int64_t>(workspace_bytes, offset, count);
    int* record_indices = layout_array<int>(workspace_bytes, offset, count);
    int* alt_record_indices = layout_array<int>(workspace_bytes, offset, count);
    void* sort_temp = layout_bytes(workspace_bytes, offset, sort_temp_size);

    const int num_blocks = deterministic_num_blocks(count);
    init_record_indices_kernel<<<num_blocks, DETERMINISTIC_BLOCK_SIZE, 0, stream>>>(record_indices, count);
    if (!check_kernel_launch())
        return;

    cub::DoubleBuffer<int64_t> d_keys(keys, alt_keys);
    cub::DoubleBuffer<int> d_indices(record_indices, alt_record_indices);

    check_cuda(
        cub::DeviceRadixSort::SortPairs(
            sort_temp, sort_temp_size, d_keys, d_indices, count, 0, sizeof(int64_t) * 8, stream
        )
    );

    // --- Segmented reduce ---
    deterministic_reduce_kernel<T><<<num_blocks, DETERMINISTIC_BLOCK_SIZE, 0, stream>>>(
        d_keys.Current(), d_indices.Current(), values, count, components, dest_array, dest_size, op
    );
    check_kernel_launch();
}

void deterministic_counter_scan_device(
    int64_t* keys,
    int* values,
    int count,
    int* prefixes,
    const int* counter_bases,
    int* counter_totals,
    int counter_size,
    void* workspace,
    size_t workspace_size
)
{
    if (count <= 0)
        return;

    ContextGuard guard(wp_cuda_context_get_current());
    cudaStream_t stream = static_cast<cudaStream_t>(wp_cuda_stream_get_current());

    size_t required_workspace_size = counter_workspace_size(count, stream);
    if (workspace == nullptr || workspace_size < required_workspace_size) {
        check_cuda(cudaErrorInvalidValue);
        return;
    }

    size_t sort_temp_size = 0;
    size_t scan_temp_size = 0;
    query_generic_sort_temp_size(count, stream, sort_temp_size);
    query_counter_scan_temp_size(count, stream, scan_temp_size);

    char* workspace_bytes = static_cast<char*>(workspace);
    size_t offset = 0;
    int64_t* alt_keys = layout_array<int64_t>(workspace_bytes, offset, count);
    int* record_indices = layout_array<int>(workspace_bytes, offset, count);
    int* alt_record_indices = layout_array<int>(workspace_bytes, offset, count);
    void* sort_temp = layout_bytes(workspace_bytes, offset, sort_temp_size);
    CounterPrefixState* states = layout_array<CounterPrefixState>(workspace_bytes, offset, count);
    CounterPrefixState* inclusive_prefixes = layout_array<CounterPrefixState>(workspace_bytes, offset, count);
    void* scan_temp = layout_bytes(workspace_bytes, offset, scan_temp_size);

    const int num_blocks = deterministic_num_blocks(count);
    init_record_indices_kernel<<<num_blocks, DETERMINISTIC_BLOCK_SIZE, 0, stream>>>(record_indices, count);
    if (!check_kernel_launch())
        return;

    cub::DoubleBuffer<int64_t> d_keys(keys, alt_keys);
    cub::DoubleBuffer<int> d_indices(record_indices, alt_record_indices);

    check_cuda(
        cub::DeviceRadixSort::SortPairs(
            sort_temp, sort_temp_size, d_keys, d_indices, count, 0, sizeof(int64_t) * 8, stream
        )
    );

    make_counter_prefix_states_kernel<<<num_blocks, DETERMINISTIC_BLOCK_SIZE, 0, stream>>>(
        d_keys.Current(), d_indices.Current(), values, counter_bases, states, counter_size, count
    );
    if (!check_kernel_launch())
        return;

    CounterPrefixOp op {};
    check_cuda(
        cub::DeviceScan::InclusiveScan(scan_temp, scan_temp_size, states, inclusive_prefixes, op, count, stream)
    );

    scatter_counter_prefixes_kernel<<<num_blocks, DETERMINISTIC_BLOCK_SIZE, 0, stream>>>(
        d_keys.Current(), d_indices.Current(), values, inclusive_prefixes, prefixes, counter_totals, counter_size, count
    );
    check_kernel_launch();
}

void deterministic_counter_writeback_device(
    int64_t* keys, int count, const int* counter_totals, int* counters, int counter_size
)
{
    if (count <= 0)
        return;

    ContextGuard guard(wp_cuda_context_get_current());
    cudaStream_t stream = static_cast<cudaStream_t>(wp_cuda_stream_get_current());

    const int num_blocks = deterministic_num_blocks(count);
    writeback_counter_totals_kernel<<<num_blocks, DETERMINISTIC_BLOCK_SIZE, 0, stream>>>(
        keys, count, counter_totals, counters, counter_size
    );
    check_kernel_launch();
}

void deterministic_counter_validate_replay_device(
    const int* expected_counts, const int* replay_counts, int count, int* error, int debug
)
{
    if (count <= 0)
        return;

    ContextGuard guard(wp_cuda_context_get_current());
    cudaStream_t stream = static_cast<cudaStream_t>(wp_cuda_stream_get_current());

    const int num_blocks = deterministic_num_blocks(count);
    validate_counter_replay_kernel<<<num_blocks, DETERMINISTIC_BLOCK_SIZE, 0, stream>>>(
        expected_counts, replay_counts, count, error, debug
    );
    check_kernel_launch();
}

// ---------------------------------------------------------------------------
// Scale-free multi-limb int64 superaccumulator finalization
// ---------------------------------------------------------------------------

// Keep synchronized with deterministic.h.
constexpr uint32_t ACCUM_FLAG_POS_INF = 1u;
constexpr uint32_t ACCUM_FLAG_NEG_INF = 2u;
constexpr uint32_t ACCUM_FLAG_NAN = 4u;
constexpr uint32_t ACCUM_FLAG_OVERFLOW = 8u;
constexpr uint32_t ACCUM_FLAG_LIMB_BASE = 4u;
constexpr int32_t ACCUM_LIMBS_F32 = 9;
constexpr int32_t ACCUM_LIMBS_F16 = 2;

// Sentinel limb index for zero initial values; -2 avoids matching k == init_k
// or k == init_k + 1 when k == 0.
constexpr int32_t ACCUM_NO_INIT_LIMB = -2;

// Portable arithmetic right shift by 32 bits (signed right shift is
// implementation-defined in C++17).
__device__ __forceinline__ int64_t arithmetic_rshift32(int64_t v)
{
    const uint64_t uv = static_cast<uint64_t>(v);
    return (v < 0) ? static_cast<int64_t>((uv >> 32) | 0xFFFFFFFF00000000ULL) : static_cast<int64_t>(uv >> 32);
}

__device__ __forceinline__ void accum_unpack_f32_bits(uint32_t u, int32_t& out_k, uint64_t& out_slo, uint64_t& out_shi)
{
    if ((u & 0x7FFFFFFFu) == 0u) {
        out_k = ACCUM_NO_INIT_LIMB;
        out_slo = 0ULL;
        out_shi = 0ULL;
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
    out_k = bit_pos >> 5;
    const int32_t sh = bit_pos & 31;
    const uint64_t m64 = static_cast<uint64_t>(mant) << sh;
    const uint64_t lo = m64 & 0xFFFFFFFFULL;
    const uint64_t hi = m64 >> 32;
    out_slo = (lo != 0ULL) ? (sign ? (0ULL - lo) : lo) : 0ULL;
    out_shi = (hi != 0ULL) ? (sign ? (0ULL - hi) : hi) : 0ULL;
}

__device__ __forceinline__ void accum_unpack_f16_bits(uint16_t u, uint64_t& out_slo, uint64_t& out_shi)
{
    if ((u & 0x7FFFu) == 0u) {
        out_slo = 0ULL;
        out_shi = 0ULL;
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
    out_slo = (lo != 0ULL) ? (sign ? (0ULL - lo) : lo) : 0ULL;
    out_shi = (hi != 0ULL) ? (sign ? (0ULL - hi) : hi) : 0ULL;
}

// Carry-propagate SoA superaccumulator limbs with an optional initial-value
// contribution and round once to IEEE 754 ties-to-even. Touched limbs are
// cleared in place so the buffer remains zeroed between launches.
template <int NUM_LIMBS, int MANT_BITS, int EXP_BITS, int BASE_BIT_OFFSET>
__device__ __forceinline__ uint32_t accum_stream_and_round(
    uint64_t* __restrict__ limbs,
    size_t stride,
    size_t idx,
    uint32_t fl,
    int32_t init_k,
    uint64_t init_slo,
    uint64_t init_shi
)
{
    constexpr int N1 = NUM_LIMBS + 1;
    constexpr int MAX_EXP_RAW = (1 << EXP_BITS) - 1;
    constexpr int P_MIN_NORMAL = BASE_BIT_OFFSET + MANT_BITS;

    uint32_t mag[N1];
    int64_t carry = 0;
#pragma unroll
    for (int k = 0; k < NUM_LIMBS; ++k) {
        uint64_t lk = 0ULL;
        if ((fl & (1u << (ACCUM_FLAG_LIMB_BASE + k))) != 0u) {
            uint64_t* lp = limbs + static_cast<size_t>(k) * stride + idx;
            lk = *lp;
            *lp = 0ULL;
        }
        if (k == init_k) {
            lk += init_slo;
        } else if (k == init_k + 1) {
            lk += init_shi;
        }
        const uint64_t uv = lk + static_cast<uint64_t>(carry);
        const int64_t v = static_cast<int64_t>(uv);
        mag[k] = static_cast<uint32_t>(uv & 0xFFFFFFFFULL);
        carry = arithmetic_rshift32(v);
    }
    const bool neg = carry < 0;
    mag[NUM_LIMBS] = static_cast<uint32_t>(static_cast<uint64_t>(carry) & 0xFFFFFFFFULL);

    if (neg) {
        uint64_t c = 1ULL;
#pragma unroll
        for (int k = 0; k < N1; ++k) {
            const uint64_t sum = static_cast<uint64_t>(~mag[k]) + c;
            mag[k] = static_cast<uint32_t>(sum & 0xFFFFFFFFULL);
            c = sum >> 32;
        }
    }

    int top = -1;
    uint32_t top_val = 0u;
#pragma unroll
    for (int i = 0; i < N1; ++i) {
        if (mag[i] != 0u) {
            top = i;
            top_val = mag[i];
        }
    }
    if (top < 0) {
        return 0u;
    }

    const int msb = 31 - __clz(static_cast<int>(top_val));
    const int P = top * 32 + msb;
    const uint32_t sign_bits = neg ? (1u << (EXP_BITS + MANT_BITS)) : 0u;

    int exp_raw;
    int shift;
    if (P < P_MIN_NORMAL) {
        exp_raw = 0;
        shift = BASE_BIT_OFFSET;
    } else {
        exp_raw = (P - P_MIN_NORMAL) + 1;
        if (exp_raw >= MAX_EXP_RAW) {
            return sign_bits | (static_cast<uint32_t>(MAX_EXP_RAW) << MANT_BITS);
        }
        shift = P - MANT_BITS;
    }

    const int w = shift >> 5;
    const int b = shift & 31;
    uint32_t m_w = 0u;
    uint32_t m_w1 = 0u;
#pragma unroll
    for (int i = 0; i < N1; ++i) {
        if (i == w) {
            m_w = mag[i];
        }
        if (i == w + 1) {
            m_w1 = mag[i];
        }
    }
    uint32_t q = m_w >> b;
    if (b != 0) {
        q |= m_w1 << (32 - b);
    }

    bool guard = false;
    bool sticky = false;
    if (shift > 0) {
        const int g_pos = shift - 1;
        const int gw = g_pos >> 5;
        const int gb = g_pos & 31;
        const uint32_t low_mask = (gb > 0) ? ((1u << gb) - 1u) : 0u;
#pragma unroll
        for (int i = 0; i < N1; ++i) {
            if (i < gw) {
                if (mag[i] != 0u) {
                    sticky = true;
                }
            } else if (i == gw) {
                guard = ((mag[i] >> gb) & 1u) != 0u;
                if ((mag[i] & low_mask) != 0u) {
                    sticky = true;
                }
            }
        }
    }

    if (guard && (sticky || ((q & 1u) != 0u))) {
        q += 1u;
        if (exp_raw == 0) {
            if (q == (1u << MANT_BITS)) {
                exp_raw = 1;
                q = 0u;
            }
        } else if (q == (1u << (MANT_BITS + 1))) {
            q >>= 1;
            exp_raw += 1;
            if (exp_raw >= MAX_EXP_RAW) {
                return sign_bits | (static_cast<uint32_t>(MAX_EXP_RAW) << MANT_BITS);
            }
        }
    }

    const uint32_t frac_bits = q & ((1u << MANT_BITS) - 1u);
    return sign_bits | (static_cast<uint32_t>(exp_raw) << MANT_BITS) | frac_bits;
}

template <int NUM_LIMBS>
__device__ __forceinline__ void
accum_clear_dirty_limbs(uint64_t* __restrict__ limbs, size_t stride, size_t idx, uint32_t fl)
{
#pragma unroll
    for (int k = 0; k < NUM_LIMBS; ++k) {
        if ((fl & (1u << (ACCUM_FLAG_LIMB_BASE + k))) != 0u) {
            limbs[static_cast<size_t>(k) * stride + idx] = 0ULL;
        }
    }
}

template <typename T> struct AccumFormatTraits;

template <> struct AccumFormatTraits<float> {
    static constexpr int NUM_LIMBS = ACCUM_LIMBS_F32;
    static constexpr int MANT_BITS = 23;
    static constexpr int EXP_BITS = 8;
    static constexpr int BIT_SHIFT = 0;
    static constexpr int SIGN_SHIFT = EXP_BITS + MANT_BITS;
    static constexpr uint32_t EXP_MASK = 0x7F800000u;
    static constexpr uint32_t MANT_MASK = 0x007FFFFFu;
    static constexpr uint32_t QNAN_BITS = 0x7FC00000u;
    static constexpr uint32_t POS_INF_BITS = 0x7F800000u;
    static constexpr uint32_t NEG_INF_BITS = 0xFF800000u;

    static __device__ __forceinline__ uint32_t to_bits(float v) { return __float_as_uint(v); }

    static __device__ __forceinline__ float from_bits(uint32_t bits) { return __uint_as_float(bits); }

    static __device__ __forceinline__ void
    unpack_init(uint32_t bits, int32_t& init_k, uint64_t& init_slo, uint64_t& init_shi)
    {
        accum_unpack_f32_bits(bits, init_k, init_slo, init_shi);
    }
};

template <> struct AccumFormatTraits<wp::half> {
    static constexpr int NUM_LIMBS = ACCUM_LIMBS_F16;
    static constexpr int MANT_BITS = 10;
    static constexpr int EXP_BITS = 5;
    static constexpr int BIT_SHIFT = 0;
    static constexpr int SIGN_SHIFT = EXP_BITS + MANT_BITS;
    static constexpr uint32_t EXP_MASK = 0x7C00u;
    static constexpr uint32_t MANT_MASK = 0x03FFu;
    static constexpr uint32_t QNAN_BITS = 0x7E00u;
    static constexpr uint32_t POS_INF_BITS = 0x7C00u;
    static constexpr uint32_t NEG_INF_BITS = 0xFC00u;

    static __device__ __forceinline__ uint32_t to_bits(wp::half v) { return static_cast<uint32_t>(v.u); }

    static __device__ __forceinline__ wp::half from_bits(uint32_t bits)
    {
        wp::half out;
        out.u = static_cast<unsigned short>(bits);
        return out;
    }

    static __device__ __forceinline__ void
    unpack_init(uint32_t bits, int32_t& init_k, uint64_t& init_slo, uint64_t& init_shi)
    {
        init_k = 0;
        accum_unpack_f16_bits(static_cast<uint16_t>(bits), init_slo, init_shi);
    }
};

#ifndef WP_NO_BFLOAT16
template <> struct AccumFormatTraits<wp::bfloat16> {
    static constexpr int NUM_LIMBS = ACCUM_LIMBS_F32;
    static constexpr int MANT_BITS = 7;
    static constexpr int EXP_BITS = 8;
    static constexpr int BIT_SHIFT = 16;
    static constexpr int SIGN_SHIFT = EXP_BITS + MANT_BITS;
    static constexpr uint32_t EXP_MASK = 0x7F80u;
    static constexpr uint32_t MANT_MASK = 0x007Fu;
    static constexpr uint32_t QNAN_BITS = 0x7FC0u;
    static constexpr uint32_t POS_INF_BITS = 0x7F80u;
    static constexpr uint32_t NEG_INF_BITS = 0xFF80u;

    static __device__ __forceinline__ uint32_t to_bits(wp::bfloat16 v) { return static_cast<uint32_t>(v.u); }

    static __device__ __forceinline__ wp::bfloat16 from_bits(uint32_t bits)
    {
        wp::bfloat16 out;
        out.u = static_cast<unsigned short>(bits);
        return out;
    }

    static __device__ __forceinline__ void
    unpack_init(uint32_t bits, int32_t& init_k, uint64_t& init_slo, uint64_t& init_shi)
    {
        accum_unpack_f32_bits(bits << BIT_SHIFT, init_k, init_slo, init_shi);
    }
};
#endif  // WP_NO_BFLOAT16

template <typename T>
__global__ void deterministic_accum_finalize_kernel(
    uint64_t* __restrict__ limbs, uint32_t* __restrict__ flags, int num_scalars, T* __restrict__ dest_array
)
{
    using Traits = AccumFormatTraits<T>;

    int tid;
    if (!deterministic_thread_index(num_scalars, tid))
        return;

    // Untouched elements and strided-view gaps leave flags zero; skip them.
    const uint32_t fl = flags[tid];
    if (fl == 0u)
        return;
    flags[tid] = 0u;

    const size_t stride = static_cast<size_t>(num_scalars);
    const size_t idx = static_cast<size_t>(tid);

    const uint32_t init_u = Traits::to_bits(dest_array[tid]);
    const bool init_nonfinite = (init_u & Traits::EXP_MASK) == Traits::EXP_MASK;
    const bool init_nan = init_nonfinite && ((init_u & Traits::MANT_MASK) != 0u);
    const bool init_pos_inf
        = init_nonfinite && ((init_u & Traits::MANT_MASK) == 0u) && ((init_u >> Traits::SIGN_SHIFT) == 0u);
    const bool init_neg_inf
        = init_nonfinite && ((init_u & Traits::MANT_MASK) == 0u) && ((init_u >> Traits::SIGN_SHIFT) != 0u);

    const bool any_nan = ((fl & ACCUM_FLAG_NAN) != 0u) || init_nan;
    const bool any_pos_inf = ((fl & ACCUM_FLAG_POS_INF) != 0u) || init_pos_inf;
    const bool any_neg_inf = ((fl & ACCUM_FLAG_NEG_INF) != 0u) || init_neg_inf;

    if (any_nan || any_pos_inf || any_neg_inf) {
        accum_clear_dirty_limbs<Traits::NUM_LIMBS>(limbs, stride, idx, fl);
        if (any_nan || (any_pos_inf && any_neg_inf)) {
            dest_array[tid] = Traits::from_bits(Traits::QNAN_BITS);
        } else if (any_pos_inf) {
            dest_array[tid] = Traits::from_bits(Traits::POS_INF_BITS);
        } else {
            dest_array[tid] = Traits::from_bits(Traits::NEG_INF_BITS);
        }
        return;
    }

    if ((fl & ACCUM_FLAG_OVERFLOW) != 0u) {
        accum_clear_dirty_limbs<Traits::NUM_LIMBS>(limbs, stride, idx, fl);
        dest_array[tid] = Traits::from_bits(Traits::QNAN_BITS);
        return;
    }

    int32_t init_k;
    uint64_t init_slo;
    uint64_t init_shi;
    Traits::unpack_init(init_u, init_k, init_slo, init_shi);
    const uint32_t res_u
        = accum_stream_and_round<Traits::NUM_LIMBS, Traits::MANT_BITS, Traits::EXP_BITS, Traits::BIT_SHIFT>(
            limbs, stride, idx, fl, init_k, init_slo, init_shi
        );
    dest_array[tid] = Traits::from_bits(res_u);
}

template <typename T>
bool launch_accum_finalize(
    uint64_t* limbs, uint32_t* flags, int num_scalars, int num_limbs, void* dest_array, cudaStream_t stream
)
{
    if (num_limbs != AccumFormatTraits<T>::NUM_LIMBS) {
        return check_cuda(cudaErrorInvalidValue);
    }
    const int num_blocks = deterministic_num_blocks(num_scalars);
    deterministic_accum_finalize_kernel<T>
        <<<num_blocks, DETERMINISTIC_BLOCK_SIZE, 0, stream>>>(limbs, flags, num_scalars, static_cast<T*>(dest_array));
    return check_kernel_launch();
}

bool deterministic_accum_finalize_device(
    uint64_t* limbs,
    uint32_t* flags,
    int num_scalars,
    int num_limbs,
    void* dest_array,
    int scalar_type,
    void* stream_ptr
)
{
    if (num_scalars == 0)
        return true;

    ContextGuard guard(wp_cuda_context_get_current());
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr != nullptr ? stream_ptr : wp_cuda_stream_get_current());

    if (num_scalars < 0 || limbs == nullptr || flags == nullptr || dest_array == nullptr) {
        return check_cuda(cudaErrorInvalidValue);
    }

    switch (scalar_type) {
    case SCALAR_FLOAT:
        return launch_accum_finalize<float>(limbs, flags, num_scalars, num_limbs, dest_array, stream);
    case SCALAR_HALF:
        return launch_accum_finalize<wp::half>(limbs, flags, num_scalars, num_limbs, dest_array, stream);
#ifndef WP_NO_BFLOAT16
    case SCALAR_BFLOAT16:
        return launch_accum_finalize<wp::bfloat16>(limbs, flags, num_scalars, num_limbs, dest_array, stream);
#endif
    default:
        return check_cuda(cudaErrorInvalidValue);
    }
}

}  // anonymous namespace


// Public API entry points called from the Python runtime via ctypes.
// Arguments are passed as uint64_t pointers (matching the Warp convention).

size_t
wp_deterministic_sort_reduce_workspace_size(int count, int op, int scalar_type, int components, int determinism_level)
{
    ContextGuard guard(wp_cuda_context_get_current());
    cudaStream_t stream = static_cast<cudaStream_t>(wp_cuda_stream_get_current());

    switch (scalar_type) {
    case SCALAR_HALF:
        return deterministic_workspace_size<wp::half>(count, op, components, determinism_level, stream);
    case SCALAR_FLOAT:
        return deterministic_workspace_size<float>(count, op, components, determinism_level, stream);
    case SCALAR_DOUBLE:
        return deterministic_workspace_size<double>(count, op, components, determinism_level, stream);
    case SCALAR_INT:
        return deterministic_workspace_size<int>(count, op, components, determinism_level, stream);
    case SCALAR_UINT:
        return deterministic_workspace_size<unsigned int>(count, op, components, determinism_level, stream);
    case SCALAR_INT64:
        return deterministic_workspace_size<int64_t>(count, op, components, determinism_level, stream);
    case SCALAR_UINT64:
        return deterministic_workspace_size<uint64_t>(count, op, components, determinism_level, stream);
#ifndef WP_NO_BFLOAT16
    case SCALAR_BFLOAT16:
        return deterministic_workspace_size<wp::bfloat16>(count, op, components, determinism_level, stream);
#endif
    default:
        return 0;
    }
}

size_t wp_deterministic_counter_scan_workspace_size(int count)
{
    ContextGuard guard(wp_cuda_context_get_current());
    cudaStream_t stream = static_cast<cudaStream_t>(wp_cuda_stream_get_current());
    return counter_workspace_size(count, stream);
}

void wp_deterministic_sort_reduce_device(
    uint64_t keys,
    uint64_t values,
    int count,
    uint64_t dest_array,
    int dest_size,
    int op,
    int scalar_type,
    int components,
    int determinism_level,
    uint64_t workspace,
    size_t workspace_size
)
{
    switch (scalar_type) {
    case SCALAR_HALF:
        deterministic_sort_reduce_device<wp::half>(
            reinterpret_cast<int64_t*>(keys), reinterpret_cast<wp::half*>(values), count,
            reinterpret_cast<wp::half*>(dest_array), dest_size, op, components, determinism_level,
            reinterpret_cast<void*>(workspace), workspace_size
        );
        break;
    case SCALAR_FLOAT:
        deterministic_sort_reduce_device<float>(
            reinterpret_cast<int64_t*>(keys), reinterpret_cast<float*>(values), count,
            reinterpret_cast<float*>(dest_array), dest_size, op, components, determinism_level,
            reinterpret_cast<void*>(workspace), workspace_size
        );
        break;
    case SCALAR_DOUBLE:
        deterministic_sort_reduce_device<double>(
            reinterpret_cast<int64_t*>(keys), reinterpret_cast<double*>(values), count,
            reinterpret_cast<double*>(dest_array), dest_size, op, components, determinism_level,
            reinterpret_cast<void*>(workspace), workspace_size
        );
        break;
    case SCALAR_INT:
        deterministic_sort_reduce_device<int>(
            reinterpret_cast<int64_t*>(keys), reinterpret_cast<int*>(values), count, reinterpret_cast<int*>(dest_array),
            dest_size, op, components, determinism_level, reinterpret_cast<void*>(workspace), workspace_size
        );
        break;
    case SCALAR_UINT:
        deterministic_sort_reduce_device<unsigned int>(
            reinterpret_cast<int64_t*>(keys), reinterpret_cast<unsigned int*>(values), count,
            reinterpret_cast<unsigned int*>(dest_array), dest_size, op, components, determinism_level,
            reinterpret_cast<void*>(workspace), workspace_size
        );
        break;
    case SCALAR_INT64:
        deterministic_sort_reduce_device<int64_t>(
            reinterpret_cast<int64_t*>(keys), reinterpret_cast<int64_t*>(values), count,
            reinterpret_cast<int64_t*>(dest_array), dest_size, op, components, determinism_level,
            reinterpret_cast<void*>(workspace), workspace_size
        );
        break;
    case SCALAR_UINT64:
        deterministic_sort_reduce_device<uint64_t>(
            reinterpret_cast<int64_t*>(keys), reinterpret_cast<uint64_t*>(values), count,
            reinterpret_cast<uint64_t*>(dest_array), dest_size, op, components, determinism_level,
            reinterpret_cast<void*>(workspace), workspace_size
        );
        break;
#ifndef WP_NO_BFLOAT16
    case SCALAR_BFLOAT16:
        deterministic_sort_reduce_device<wp::bfloat16>(
            reinterpret_cast<int64_t*>(keys), reinterpret_cast<wp::bfloat16*>(values), count,
            reinterpret_cast<wp::bfloat16*>(dest_array), dest_size, op, components, determinism_level,
            reinterpret_cast<void*>(workspace), workspace_size
        );
        break;
#endif
    default:
        break;
    }
}

void wp_deterministic_counter_scan_device(
    uint64_t keys,
    uint64_t values,
    int count,
    uint64_t prefixes,
    uint64_t counter_bases,
    uint64_t counter_totals,
    int counter_size,
    uint64_t workspace,
    size_t workspace_size
)
{
    deterministic_counter_scan_device(
        reinterpret_cast<int64_t*>(keys), reinterpret_cast<int*>(values), count, reinterpret_cast<int*>(prefixes),
        reinterpret_cast<int*>(counter_bases), reinterpret_cast<int*>(counter_totals), counter_size,
        reinterpret_cast<void*>(workspace), workspace_size
    );
}

void wp_deterministic_counter_writeback_device(
    uint64_t keys, int count, uint64_t counter_totals, uint64_t counters, int counter_size
)
{
    deterministic_counter_writeback_device(
        reinterpret_cast<int64_t*>(keys), count, reinterpret_cast<int*>(counter_totals),
        reinterpret_cast<int*>(counters), counter_size
    );
}

void wp_deterministic_counter_validate_replay_device(
    uint64_t expected_counts, uint64_t replay_counts, int count, uint64_t error, int debug
)
{
    deterministic_counter_validate_replay_device(
        reinterpret_cast<int*>(expected_counts), reinterpret_cast<int*>(replay_counts), count,
        reinterpret_cast<int*>(error), debug
    );
}

bool wp_deterministic_accum_finalize_device(
    uint64_t limbs, uint64_t flags, int num_scalars, int num_limbs, uint64_t dest_array, int scalar_type, void* stream
)
{
    return deterministic_accum_finalize_device(
        reinterpret_cast<uint64_t*>(limbs), reinterpret_cast<uint32_t*>(flags), num_scalars, num_limbs,
        reinterpret_cast<void*>(dest_array), scalar_type, stream
    );
}
