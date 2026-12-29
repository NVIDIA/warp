// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Internal APIC structures and cross-file helpers shared between apic.cpp
// (pure C++) and apic.cu (CUDA). This header must compile with both nvcc and
// standard C++ compilers, so it must not expose CUDA types outside the
// __CUDACC__ / WP_ENABLE_CUDA guards.

#include "builtin.h"

#include "apic_types.h"

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __CUDACC__
#include <cudaTypedefs.h>
#endif

// Checked multiplication for byte spans derived from serialized records.
inline bool apic_mul_check(uint64_t a, uint64_t b, uint64_t* out)
{
    if (b != 0 && a > (SIZE_MAX / b))
        return false;
    *out = a * b;
    return true;
}

// Byte size of a scalar APICType value: 4 for the 32-bit members, 8 for the
// 64-bit members, 0 for an unrecognized/unset value. Shared by the array_scan
// and radix/segmented sort capture and replay paths (apic.cpp and warp.cpp).
inline uint32_t apic_type_size(uint8_t dtype)
{
    switch (dtype) {
    case APIC_TYPE_INT32:
    case APIC_TYPE_UINT32:
    case APIC_TYPE_FLOAT32:
        return 4;
    case APIC_TYPE_INT64:
    case APIC_TYPE_UINT64:
    case APIC_TYPE_FLOAT64:
        return 8;
    default:
        return 0;
    }
}

// Byte span touched by a strided array_scan operand: the last element starts at
// (length-1)*stride scalars and spans type_len scalars. Returns 0 for an empty
// or malformed descriptor (length 0, negative stride, non-positive type_len, or
// unknown scalar size). Shared by the scan capture/replay paths (apic.cpp) and
// the CUDA rebuild (apic.cu).
inline size_t apic_strided_access_bytes(uint32_t length, int32_t stride, int32_t type_len, size_t scalar_size)
{
    if (length == 0 || stride < 0 || type_len <= 0 || scalar_size == 0)
        return 0;
    return static_cast<size_t>(length - 1) * static_cast<size_t>(stride) + static_cast<size_t>(type_len) * scalar_size;
}

inline size_t apic_reduction_input_bytes(uint32_t count, int32_t stride, int32_t type_len, size_t scalar_size)
{
    if (count == 0 || stride < 0 || type_len <= 0 || scalar_size == 0)
        return 0;

    size_t count_minus_one = static_cast<size_t>(count - 1);
    size_t byte_stride = static_cast<size_t>(stride);
    size_t lanes = static_cast<size_t>(type_len);
    if ((byte_stride != 0 && count_minus_one > SIZE_MAX / byte_stride) || lanes > SIZE_MAX / scalar_size)
        return 0;

    size_t strided_bytes = count_minus_one * byte_stride;
    size_t value_bytes = lanes * scalar_size;
    if (strided_bytes > SIZE_MAX - value_bytes)
        return 0;
    return strided_bytes + value_bytes;
}

inline bool apic_is_inner_reduction(uint8_t kind, uint8_t dtype)
{
    return kind == APIC_REDUCTION_INNER || (kind == APIC_REDUCTION_INNER_ACCUM_DOUBLE && dtype == APIC_TYPE_FLOAT32);
}

inline bool apic_reduction_metadata_valid(
    uint64_t input_a,
    uint64_t input_b,
    uint64_t output,
    int32_t count,
    int32_t input_a_stride,
    int32_t input_b_stride,
    int32_t type_len,
    uint8_t kind,
    uint8_t dtype
)
{
    bool is_sum = kind == APIC_REDUCTION_SUM;
    bool is_inner = apic_is_inner_reduction(kind, dtype);
    size_t scalar_size = apic_type_size(dtype);
    return (is_sum || is_inner) && scalar_size > 0 && count > 0 && type_len > 0 && input_a != 0 && output != 0
        && input_a_stride >= 0 && input_a % scalar_size == 0 && output % scalar_size == 0
        && input_a_stride % scalar_size == 0
        && ((is_sum && input_b == 0 && input_b_stride == 0)
            || (is_inner && input_b != 0 && input_b_stride >= 0 && input_b % scalar_size == 0
                && input_b_stride % scalar_size == 0));
}

// Whether a strided or indexed array layout -- an APICArrayLayout, or the layout
// fields of an APICArrayFillRecord -- describes an array that replay can access:
// 1..APIC_MAX_DIMS dimensions with non-negative extents and strides; a dimension
// without an index array that covers its whole underlying dimension; an indexed
// dimension that selects from a non-empty one; empty fields past ndim; and at least
// one element. Replay checks region bounds when it resolves the pointers.
template <typename Layout> inline bool apic_array_layout_valid(const Layout& layout)
{
    if (layout.ndim < 1 || layout.ndim > APIC_MAX_DIMS || layout.flags != 0)
        return false;

    uint64_t count = 1;
    for (int d = 0; d < APIC_MAX_DIMS; d++) {
        if (d >= layout.ndim) {
            if (layout.shape[d] != 0 || layout.data_shape[d] != 0 || layout.strides[d] != 0
                || layout.indices_region_id[d] != -1 || layout.indices_offset[d] != 0)
                return false;
            continue;
        }
        if (layout.shape[d] < 0 || layout.data_shape[d] < 0 || layout.strides[d] < 0
            || layout.indices_region_id[d] < -1)
            return false;
        if (layout.indices_region_id[d] < 0) {
            if (layout.shape[d] != layout.data_shape[d] || layout.indices_offset[d] != 0)
                return false;
        } else if (layout.data_shape[d] == 0) {
            return false;
        }
        if (!apic_mul_check(count, static_cast<uint64_t>(layout.shape[d]), &count))
            return false;
    }
    return count > 0;
}

// Bytes from the underlying array's first element to the end of the farthest element
// an in-range index can select, for ``elem_size``-byte elements and a layout that
// apic_array_layout_valid() accepts. Its extents are positive and its strides
// non-negative int32 values, so the sum stays below 2^64.
template <typename Layout> inline uint64_t apic_array_layout_data_bytes(const Layout& layout, uint32_t elem_size)
{
    uint64_t bytes = elem_size;
    for (int d = 0; d < layout.ndim; d++)
        bytes += static_cast<uint64_t>(layout.data_shape[d] - 1) * static_cast<uint64_t>(layout.strides[d]);
    return bytes;
}

// Builds the descriptor that replays a valid layout of ``elem_size``-byte elements,
// resolving each pointer with ``resolve(region_id, offset, access_bytes)``. A strided
// array becomes an indexed array without index arrays. Returns false if a pointer
// does not resolve. Shared by the CPU replay (apic.cpp) and the CUDA rebuild (apic.cu).
template <typename Layout, typename Resolve>
inline bool
apic_array_layout_descriptor(const Layout& layout, uint32_t elem_size, Resolve&& resolve, wp::indexedarray_t<void>* ia)
{
    void* data = resolve(layout.data_region_id, layout.data_offset, apic_array_layout_data_bytes(layout, elem_size));
    if (!data)
        return false;

    *ia = wp::indexedarray_t<void>();
    ia->arr.data = data;
    ia->arr.ndim = layout.ndim;
    for (int d = 0; d < layout.ndim; d++) {
        ia->arr.shape.dims[d] = layout.data_shape[d];
        ia->arr.strides[d] = layout.strides[d];
        ia->shape.dims[d] = layout.shape[d];
        if (layout.indices_region_id[d] >= 0) {
            uint64_t index_bytes = static_cast<uint64_t>(layout.shape[d]) * sizeof(int32_t);
            void* indices = resolve(layout.indices_region_id[d], layout.indices_offset[d], index_bytes);
            if (!indices)
                return false;
            ia->indices[d] = static_cast<int*>(indices);
        }
    }
    return true;
}

// Whether an ARRAY_FILL record describes a fill that replay can run: a non-empty
// value and a valid layout (see apic_array_layout_valid).
inline bool apic_array_fill_record_valid(const APICArrayFillRecord& rec)
{
    return rec.value_size != 0 && apic_array_layout_valid(rec);
}

// Bytes of the filled array's underlying data, for a record that
// apic_array_fill_record_valid() accepts (see apic_array_layout_data_bytes).
inline uint64_t apic_array_fill_data_bytes(const APICArrayFillRecord& rec)
{
    return apic_array_layout_data_bytes(rec, rec.value_size);
}

// Builds the descriptor that replays a valid ARRAY_FILL record (see
// apic_array_layout_descriptor). A strided fill becomes an indexed array without
// index arrays.
template <typename Resolve>
inline bool apic_array_fill_descriptor(const APICArrayFillRecord& rec, Resolve&& resolve, wp::indexedarray_t<void>* ia)
{
    return apic_array_layout_descriptor(rec, rec.value_size, resolve, ia);
}

// Whether an ARRAY_COPY record describes a copy that replay can run: an element
// size in 1..INT32_MAX (replay passes it as an int), zero reserved flags, and two
// valid layouts (see apic_array_layout_valid) that select the same shape.
inline bool apic_array_copy_record_valid(const APICArrayCopyRecord& rec)
{
    if (rec.elem_size == 0 || rec.elem_size > INT32_MAX || rec.flags != 0)
        return false;
    if (!apic_array_layout_valid(rec.dst) || !apic_array_layout_valid(rec.src) || rec.dst.ndim != rec.src.ndim)
        return false;
    for (int d = 0; d < rec.dst.ndim; d++) {
        if (rec.dst.shape[d] != rec.src.shape[d])
            return false;
    }
    return true;
}

namespace apic_detail {

constexpr size_t launch_bounds_align8(size_t offset) { return (offset + 7) & ~size_t(7); }

constexpr size_t launch_bounds_size_offset(int ndim)
{
    return launch_bounds_align8(static_cast<size_t>(ndim) * sizeof(uint32_t));
}

constexpr size_t launch_bounds_coord_mult_offset(int ndim) { return launch_bounds_size_offset(ndim) + sizeof(size_t); }

constexpr size_t launch_bounds_storage_size(int ndim)
{
    return launch_bounds_align8(launch_bounds_coord_mult_offset(ndim) + sizeof(size_t));
}

template <int N> constexpr bool launch_bounds_layout_matches_apic_buffer()
{
    using Bounds = wp::launch_bounds_t<N>;
    static_assert(offsetof(Bounds, shape) == 0, "APIC replay expects launch_bounds_t<N>::shape at offset 0");
    static_assert(
        offsetof(Bounds, size) == launch_bounds_size_offset(N),
        "APIC replay size offset must match launch_bounds_t<N>::size"
    );
    static_assert(
        offsetof(Bounds, coord_mult) == launch_bounds_coord_mult_offset(N),
        "APIC replay coord_mult offset must match launch_bounds_t<N>::coord_mult"
    );
    static_assert(
        sizeof(Bounds) == launch_bounds_storage_size(N),
        "APIC replay launch-bounds buffer size must match launch_bounds_t<N>"
    );
    return true;
}

static_assert(
    APIC_LAUNCH_MAX_DIMS == wp::LAUNCH_MAX_DIMS,
    "APIC_LAUNCH_MAX_DIMS (apic_types.h) must match wp::LAUNCH_MAX_DIMS (builtin.h)"
);
static_assert(launch_bounds_layout_matches_apic_buffer<1>(), "APIC launch_bounds_t<1> layout mismatch");
static_assert(launch_bounds_layout_matches_apic_buffer<2>(), "APIC launch_bounds_t<2> layout mismatch");
static_assert(launch_bounds_layout_matches_apic_buffer<3>(), "APIC launch_bounds_t<3> layout mismatch");
static_assert(launch_bounds_layout_matches_apic_buffer<4>(), "APIC launch_bounds_t<4> layout mismatch");

}  // namespace apic_detail

// ============================================================================
// APIC Internal Structures
// ============================================================================

struct APICModule {
    std::string module_hash;
    std::string module_name;
    std::string cubin_filename;
    std::string binary_digest;
    std::string source_filename;
    std::string source_digest;
    int target_arch = 0;
    APICCudaBinaryKind binary_kind = APIC_CUDA_BINARY_NONE;
    APICCudaFallbackReason fallback_reason = APIC_CUDA_FALLBACK_SOURCE_UNAVAILABLE;
    APICCudaCompileRecipe compile_recipe = {};
#ifdef __CUDACC__
    CUmodule cuda_module = nullptr;  // Set after loading
#else
    void* cuda_module = nullptr;  // CUmodule, opaque on non-CUDA compilers
#endif
};

struct APICKernel {
    std::string kernel_key;
    std::string module_hash;
    std::string forward_name;
    std::string backward_name;
    int forward_smem_bytes = 0;
    int backward_smem_bytes = 0;
    int block_dim = 0;
};

// Include the module hash anywhere APIC keys kernel metadata or CPU function
// pointers. Same-key kernels can exist in distinct unique modules, and \x1f
// cannot appear in a hex hash or qualified kernel name.
static inline std::string apic_kernel_map_key(const std::string& module_hash, const std::string& kernel_key)
{
    return module_hash + '\x1f' + kernel_key;
}

// Abstract APIC address: a (region_id, byte_offset) pair that fully specifies
// a byte location in APIC's region-based memory model. Default-constructed
// value (region_id == -1) means "no region" / null address.
struct APICAddress {
    int32_t region_id = -1;
    uint64_t offset = 0;
};

struct APICMemory {
    uint32_t region_id = 0;
    uint64_t base_ptr = 0;
    uint64_t size = 0;
    uint32_t element_size = 0;
    std::vector<uint8_t> initial_data;
    bool has_initial_data = false;
    size_t initial_data_offset = 0;
    void* ptr = nullptr;  // Allocated pointer (device or host depending on context)
};

struct APICMemoryPtrLocation {
    uint32_t region_id;
    uint64_t offset;
    uint64_t stride;
    uint64_t count;
};

// CPU kernel function pointers, resolved during capture / load and consumed
// by CPU replay. Stored both in APICState (for live capture) and
// APICGraph (for loaded .wrp graphs), keyed by (module_hash, kernel_key).
struct APICCPUKernel {
    void* forward_fn = nullptr;
    void* backward_fn = nullptr;
};

// ============================================================================
// APICState — recording state
// ============================================================================

struct APICState {
    bool recording = false;

    // Device class of the active capture (set by wp_apic_begin_recording). Host
    // capture hooks record only when this is true and CUDA device hooks only
    // when it is false, so a device-mismatched op invoked during a capture is
    // not recorded into the wrong byte stream.
    bool is_cpu = false;

    // CUDA context of a CUDA capture (set by wp_apic_set_cuda_context).
    // wp_apic_get_cuda_recording_state() returns this state only while that
    // context is current, so an op on another device runs eagerly instead of
    // recording into this capture. Null records ops from any context.
    void* cuda_context = nullptr;

    // Set by wp_apic_end_recording after apic_validate_operation_stream passes.
    // Replay paths require it; see apic_validate_operation_stream.
    bool operations_validated = false;

    // CUDA stream the capture runs on (set by wp_apic_begin_recording; null for
    // a CPU capture). CUDA hooks record an op only when its stream is in the
    // same capture as this one; see wp_apic_is_recording_stream.
    void* capture_stream = nullptr;

    // Contiguous operation byte stream (serializable)
    std::vector<uint8_t> operation_stream;
    uint32_t operation_count = 0;

    // Memory regions keyed by region_id (registered from Python)
    struct RegionInfo {
        uint32_t region_id = 0;
        uint64_t size = 0;
        uint32_t element_size = 0;
        std::vector<uint8_t> initial_data;
    };
    std::map<uint32_t, RegionInfo> memory_regions;

    // Active region-id entries used for pointer resolution. region_ids are
    // dense (from next_region_id), so a vector indexed by region_id gives O(1)
    // lookup. Each entry stores the current base pointer and recorded size, not
    // the region's byte contents. All writes go through apic_set_region_entry().
    // Critical for replay of launch-dense graphs.
    struct RegionEntry {
        uint64_t base_ptr = 0;
        uint64_t size = 0;
        bool valid = false;
    };
    std::vector<RegionEntry> regions_by_id;
    uint32_t next_region_id = 1;

    // Module and kernel metadata (registered from Python for serialization).
    // Kernels are keyed by (module_hash, kernel_key) so same-key kernels from
    // distinct unique modules do not overwrite each other.
    std::unordered_map<std::string, APICModule> modules;
    // Keyed by (module_hash, kernel_key), matching serialized kernel metadata.
    std::unordered_map<std::string, APICKernel> kernels;

    // Named bindings (name -> region_id)
    std::vector<std::pair<std::string, uint32_t>> bindings;

    // Handle pointer locations
    std::vector<APICMemoryPtrLocation> ptr_locations;

    // Mesh records (registered from Python during capture_save)
    std::vector<APICMeshRecord> mesh_records;

    // CPU kernel function pointers (registered during capture for replay)
    std::unordered_map<std::string, APICCPUKernel> cpu_kernels;

    // Finished CPU captures referenced by APIC_OP_CHILD_GRAPH records, indexed by
    // APICChildGraphRecord::child_index. Not owned: the Python Graph that owns this
    // state retains the Graph objects that own the children. Only grows, so an
    // index validated against an earlier size stays valid.
    std::vector<APICState*> child_states;

    void append_bytes(const void* data, size_t sz)
    {
        size_t offset = operation_stream.size();
        operation_stream.resize(offset + sz);
        memcpy(operation_stream.data() + offset, data, sz);
    }
};

// Active CUDA recording state on this thread for an op under the capture's
// context, whatever stream it runs on. CUDA hooks call
// wp_apic_get_cuda_recording_state(stream) instead, which also checks the
// stream.
APICState* apic_get_cuda_recording_state_any_stream();

// ============================================================================
// Operation Recording (called from the kernel-launch / memcpy / memset hooks in
// warp.cu and warp.cpp when a capture is active)
// ============================================================================

// Records a kernel launch into the byte stream. For backward kernels
// (is_forward == 0) ``adj_params`` must be non-NULL and is read as
// ``num_params`` adjoint bindings — there is no separate adjoint count,
// since the forward and adjoint blocks always have the same shape.
void apic_record_kernel_launch(
    APICState* state,
    const char* kernel_key,
    const char* module_hash,
    int is_forward,
    const uint32_t* shape,
    int ndim,
    uint64_t size,
    int max_blocks,
    int block_dim,
    int grid_stride,
    int cluster_dim,
    int smem_bytes,
    const APICLaunchParamRecord* params,
    int num_params,
    const APICLaunchParamRecord* adj_params,
    const APICLaunchPtrLocation* relocs,
    uint32_t num_relocs,
    const uint8_t* value_data,
    uint32_t value_data_size
);

void apic_record_memcpy_d2d(
    APICState* state,
    int32_t dst_region_id,
    uint64_t dst_offset,
    int32_t src_region_id,
    uint64_t src_offset,
    uint64_t size
);

void apic_record_memset(APICState* state, int32_t region_id, uint64_t offset, uint64_t size, int32_t value);

// Records a wp_memtile_host call. ``srcsize`` bytes from ``value_ptr``
// are copied into the byte stream verbatim, then repeated ``count`` times
// into the destination region at replay time.
void apic_record_memtile(
    APICState* state, int32_t region_id, uint64_t offset, uint32_t srcsize, const void* value_ptr, uint64_t count
);

// Records a wp_array_fill_host / wp_array_fill_device call on a regular (strided) or
// indexed array descriptor. ``value_size`` bytes from ``value_ptr`` are copied into the
// byte stream. ``live`` resolves pointers as live CUDA allocations instead of host
// memory that a CPU save snapshots. Returns false, recording nothing, for any other
// array type, an empty fill, or a layout APICArrayFillRecord cannot express, such as a
// negative stride.
bool apic_record_array_fill(
    APICState* state, bool live, const void* arr_ptr, int arr_type, const void* value_ptr, uint32_t value_size
);

// Records a wp_array_copy_host call between regular (strided) or indexed array
// descriptors of ``elem_size``-byte elements. ``live`` resolves pointers without
// snapshotting the memory they address for a save. Returns false, recording nothing,
// for any other array type, for operands of different shapes, or for a copy that it
// does not support, such as an empty one or, for now, one with a negative stride.
bool apic_record_array_copy(
    APICState* state,
    bool live,
    const void* dst_ptr,
    int dst_type,
    const void* src_ptr,
    int src_type,
    uint32_t elem_size
);

void apic_record_alloc(APICState* state, int32_t region_id, uint64_t size);

// Records a wp.utils.array_scan() call. dtype is APICType.
void apic_record_scan(
    APICState* state,
    int32_t dst_region_id,
    uint64_t dst_offset,
    int32_t src_region_id,
    uint64_t src_offset,
    uint32_t length,
    int32_t in_stride,
    int32_t out_stride,
    int32_t type_len,
    uint8_t dtype,
    uint8_t inclusive
);

void apic_record_reduction(
    APICState* state,
    int32_t input_a_region_id,
    uint64_t input_a_offset,
    int32_t input_b_region_id,
    uint64_t input_b_offset,
    int32_t output_region_id,
    uint64_t output_offset,
    uint32_t count,
    int32_t input_a_stride,
    int32_t input_b_stride,
    int32_t type_len,
    uint8_t kind,
    uint8_t dtype
);

// Records a wp.utils.segmented_sort_pairs() call. dtype is the key
// APICType (INT32 or FLOAT32); values are always int32.
void apic_record_segmented_sort(
    APICState* state,
    int32_t keys_region_id,
    uint64_t keys_offset,
    int32_t values_region_id,
    uint64_t values_offset,
    int32_t segstart_region_id,
    uint64_t segstart_offset,
    int32_t segend_region_id,
    uint64_t segend_offset,
    uint32_t count,
    uint32_t num_segments,
    uint8_t dtype
);

// Records a wp.utils.radix_sort_pairs() call. dtype is the key
// APICType; value_size is 4 or 8 bytes.
void apic_record_radix_sort(
    APICState* state,
    int32_t keys_region_id,
    uint64_t keys_offset,
    int32_t values_region_id,
    uint64_t values_offset,
    uint32_t count,
    int32_t begin_bit,
    int32_t end_bit,
    int32_t value_size,
    uint8_t dtype
);

// Records a wp.utils.runlength_encode() call. All arrays are int32.
void apic_record_runlength_encode(
    APICState* state,
    int32_t values_region_id,
    uint64_t values_offset,
    int32_t run_values_region_id,
    uint64_t run_values_offset,
    int32_t run_lengths_region_id,
    uint64_t run_lengths_offset,
    int32_t run_count_region_id,
    uint64_t run_count_offset,
    uint32_t value_count
);

// Records a wp_bsr_matrix_from_triplets_host/device() call. Optional regions
// (tpl_nnz, tpl_values) carry region_id == -1 when absent. The bsr_nnz
// arguments preserve the format 13-15 record layout; new calls pass -1 and 0.
void apic_record_bsr_from_triplets(
    APICState* state,
    int32_t block_size,
    int32_t scalar_size_in_bytes,
    int32_t row_count,
    int32_t col_count,
    int32_t nnz_upper_bound,
    uint64_t scalar_zero_mask,
    uint8_t masked_topology,
    int32_t tpl_nnz_region_id,
    uint64_t tpl_nnz_offset,
    int32_t tpl_rows_region_id,
    uint64_t tpl_rows_offset,
    int32_t tpl_columns_region_id,
    uint64_t tpl_columns_offset,
    int32_t tpl_values_region_id,
    uint64_t tpl_values_offset,
    int32_t summed_block_offsets_region_id,
    uint64_t summed_block_offsets_offset,
    int32_t summed_block_indices_region_id,
    uint64_t summed_block_indices_offset,
    int32_t bsr_offsets_region_id,
    uint64_t bsr_offsets_offset,
    int32_t bsr_row_counts_region_id,
    uint64_t bsr_row_counts_offset,
    int32_t bsr_columns_region_id,
    uint64_t bsr_columns_offset,
    int32_t bsr_nnz_region_id,
    uint64_t bsr_nnz_offset
);

// Records a wp_bsr_transpose_host() call. For padded destinations,
// ``padded_capacity_offsets`` carries a ``padded_capacity_offset_count`` int32
// snapshot of the destination row-capacity layout so replay can restore it
// (pass nullptr / 0 for compact destinations, which recompute the offsets).
void apic_record_bsr_transpose(
    APICState* state,
    int32_t row_count,
    int32_t col_count,
    int32_t nnz_upper_bound,
    int32_t bsr_offsets_region_id,
    uint64_t bsr_offsets_offset,
    int32_t bsr_row_counts_region_id,
    uint64_t bsr_row_counts_offset,
    int32_t bsr_columns_region_id,
    uint64_t bsr_columns_offset,
    int32_t transposed_offsets_region_id,
    uint64_t transposed_offsets_offset,
    int32_t transposed_row_counts_region_id,
    uint64_t transposed_row_counts_offset,
    int32_t transposed_columns_region_id,
    uint64_t transposed_columns_offset,
    int32_t block_indices_region_id,
    uint64_t block_indices_offset,
    int32_t status_region_id,
    uint64_t status_offset,
    const int32_t* padded_capacity_offsets,
    int32_t padded_capacity_offset_count
);

// Resolves a live pointer into a region address (apic_resolve_host_ptr or
// apic_resolve_live_ptr).
using APICResolvePtrFn = APICAddress (*)(APICState* state, uint64_t ptr, uint64_t access_size);

// Records a wp_bsr_compress_inplace_host/device() call, resolving its arrays
// with ``resolve``. Returns false without recording when the call has no rows
// or lacks the storage its sizes require.
bool apic_record_bsr_compress(
    APICState* state,
    APICResolvePtrFn resolve,
    int32_t row_count,
    int32_t col_count,
    int32_t block_size,
    int32_t scalar_size_in_bytes,
    int32_t scalar_type,
    int32_t nnz_upper_bound,
    bool prune_numerical_zeros,
    uint64_t scalar_zero_mask,
    bool make_compact,
    const int32_t* bsr_offsets,
    const int32_t* bsr_row_counts,
    const int32_t* bsr_columns,
    const void* bsr_values,
    bool compress_values
);

// Records a wp_bvh_refit_host() call. ``bvh_id`` is a live BVH handle, replayed
// in-process by re-invoking wp_bvh_refit_host().
void apic_record_bvh_refit(APICState* state, uint64_t bvh_id);

// Records a wp_bvh_rebuild_host() call. ``constructor_type`` is the rebuild
// construction algorithm (a BVH_CONSTRUCTOR_* value).
void apic_record_bvh_rebuild(APICState* state, uint64_t bvh_id, int32_t constructor_type);

// Records a wp_mesh_refit_host() call. ``mesh_id`` is a live mesh handle,
// replayed in-process by re-invoking wp_mesh_refit_host().
void apic_record_mesh_refit(APICState* state, uint64_t mesh_id);

// Records a wp_mesh_set_points_host() (APIC_OP_MESH_SET_POINTS) or
// wp_mesh_set_velocities_host() (APIC_OP_MESH_SET_VELOCITIES) call with the
// assigned 1D vec3 array and its wp::array_t flags.
void apic_record_mesh_set_array(
    APICState* state,
    APICOpType op_type,
    uint64_t mesh_id,
    const void* data,
    const void* grad,
    int32_t count,
    int32_t stride,
    uint16_t flags
);

// Records a host volume rebuild of the given APICVolumeRebuildKind. The
// transform, translation, and background value are copied into the record.
void apic_record_volume_rebuild(
    APICState* state,
    APICVolumeRebuildKind kind,
    uint64_t volume_id,
    const void* points,
    int32_t num_points,
    const int32_t* point_mask,
    const float transform[9],
    const float translation[3],
    bool points_in_world_space,
    const void* bg_value,
    uint32_t bg_value_size,
    const char* bg_value_type,
    const uint32_t* status
);

// Records a wp_volume_get_tiles_host() (APIC_OP_VOLUME_GET_TILES) or
// wp_volume_get_voxels_host() (APIC_OP_VOLUME_GET_VOXELS) call that may write
// up to ``out_size`` bytes at ``out``.
void apic_record_volume_get_coords(
    APICState* state, APICOpType op_type, uint64_t volume_id, const void* out, uint64_t out_size
);

void apic_record_hash_grid_update(
    APICState* state,
    uint64_t grid_id,
    uint8_t grid_type,
    double cell_width,
    const void* points_data,
    int32_t point_count,
    int32_t points_stride,
    const void* groups_data,
    int32_t groups_stride,
    uint8_t has_groups
);

// ----- Pointer resolution (for memcpy/memset hooks that receive raw pointers) -----

// Register a live replay region for `ptr` and return its APIC address.
// If `ptr` falls inside an existing region that region is reused; if the
// access would overshoot the recorded size the region is grown in place.
// If no existing region contains `ptr` a fresh region is created with
// base_ptr = ptr and size = max(access_size, 1). Always succeeds —
// region_id == -1 only when `state` is null.
// Does not snapshot host bytes or update state->memory_regions.
// Use for CUDA / device pointers where host memcpy would be unsafe.
APICAddress apic_resolve_live_ptr(APICState* state, uint64_t ptr, uint64_t access_size);

// Same as apic_resolve_live_ptr, but additionally syncs the serialized
// region metadata (state->memory_regions) on grow / fresh-register and
// snapshots the live host bytes into initial_data, so a saved .wrp carries
// the region's current contents and extent.
// Passing a non-host-accessible pointer is undefined behavior.
APICAddress apic_resolve_host_ptr(APICState* state, uint64_t ptr, uint64_t access_size);

// ============================================================================
// APICGraph — loaded .wrp graph state
// ============================================================================

struct APICGraph {
    void* cuda_context = nullptr;
    int target_arch = 0;
    APICDeviceType device_type = APIC_DEVICE_CUDA;
    std::string producer_version;

    std::unordered_map<std::string, APICModule> modules;
    std::unordered_map<std::string, APICKernel> kernels;
    std::unordered_map<uint32_t, APICMemory> regions;
    std::unordered_map<std::string, uint32_t> bindings;
    std::vector<std::string> binding_names;

    std::vector<uint8_t> operation_stream;
    uint32_t operation_count = 0;

    // Set by the shared graph loader after validation; required by replay.
    bool operations_validated = false;

    std::unordered_map<uint64_t, uint64_t> handle_ptr_remap;
    std::vector<APICMemoryPtrLocation> ptr_locations;
    std::vector<APICMeshRecord> mesh_records;
    std::vector<uint64_t> created_mesh_ids;

    std::unordered_map<std::string, APICCPUKernel> cpu_kernels;

#ifdef __CUDACC__
    CUgraph cuda_graph = nullptr;
    CUgraphExec cuda_graph_exec = nullptr;
#else
    void* cuda_graph = nullptr;  // CUgraph, opaque on non-CUDA compilers
    void* cuda_graph_exec = nullptr;  // CUgraphExec, opaque on non-CUDA compilers
#endif
    std::string base_path;

    // Device scratch shared by every scan op during graph rebuild, sized for the
    // largest scan and allocated before capture begins. Replay is serial on one
    // stream, so the scans can share it, and conditional bodies never allocate.
    void* scan_temp_storage = nullptr;
    size_t scan_temp_storage_bytes = 0;

    // Destructor defined in apic.cu (CUDA builds) / apic.cpp (non-CUDA builds)
    ~APICGraph();
};

// ============================================================================
// Operation stream validation
// ============================================================================

// Walk the operation byte stream once and verify that every record header,
// variable-length payload, and op_type is within bounds. Prints a diagnostic
// and returns false on first inconsistency. ``child_graph_count`` is the size of
// the live state's child table that APIC_OP_CHILD_GRAPH records index; loaded
// streams pass 0, so any child-graph record is rejected. Defined in apic.cpp.
bool apic_validate_operation_stream(
    const uint8_t* data,
    size_t size,
    uint32_t operation_count,
    uint32_t depth = 0,
    uint32_t format_version = APIC_FORMAT_VERSION,
    size_t child_graph_count = 0
);

// ============================================================================
// .wrp file reading helpers (pure C++, defined in apic.cpp)
// ============================================================================

bool apic_read_file(const char* path, std::vector<uint8_t>& data);
std::string apic_sha256_hex(const uint8_t* data, size_t size);

// .wrp parsers (apic.cpp). Metadata and memory populate graph fields;
// operations are copied for validation before being attached to a graph.
bool apic_parse_metadata(const uint8_t* data, size_t size, APICGraph* graph);
bool apic_parse_operations(
    const uint8_t* data, size_t size, uint32_t& operation_count, std::vector<uint8_t>& operation_stream
);
bool apic_parse_memory_regions(const uint8_t* data, size_t size, APICGraph* graph);

// Reconstruct mesh objects from serialized mesh records. Dispatches to
// wp_mesh_create_host or wp_mesh_create_device based on graph->device_type.
bool apic_create_meshes(APICGraph* graph);

// Free CPU-side graph resources: destroy host meshes, free host region memory.
// Defined in apic.cpp; called from the CPU branch of APICGraph's
// destructor (on both CUDA and non-CUDA builds).
void apic_destroy_cpu_graph_resources(APICGraph* graph);

// Allocate and initialize host regions from the .wrp memory section.
// Return false on allocation failure.
bool apic_init_cpu_graph_memory(APICGraph* graph, const uint8_t* memory_ptr, size_t memory_size);

// Register a CPU mesh (host pointers) with the APIC state: registers
// points/indices/(velocities) as memory regions with initial data and appends
// an APICMeshRecord. mesh_id here is the address of a wp::Mesh struct.
// Used by both the non-CUDA wp_apic_register_mesh (in apic.cpp) and the
// CUDA-build version (in apic.cu) when the descriptor lookup fails.
bool apic_register_cpu_mesh(APICState* state, uint64_t mesh_id);

// Fix up handle pointers (mesh IDs etc.) in memory regions after meshes are
// recreated during graph load. Read original IDs from the validated memory
// section so overlapping locations cannot remap already-restored handles.
bool apic_fixup_ptr_locations(APICGraph* graph, const uint8_t* memory_ptr);

// ============================================================================
// CUDA helpers (declared here so apic.cpp can call them without including
// CUDA headers; defined in apic.cu and present only in CUDA builds).
// ============================================================================

#if WP_ENABLE_CUDA
// Copy a region patched with restored handles to its device allocation.
// The copy completes before the host buffer is released by the caller.
bool apic_fixup_handles_cuda(APICGraph* graph, void* dst, const void* src, size_t size);

// D2H-snapshot auto-registered device regions (present in regions_by_id but
// missing from memory_regions) into memory_regions before serialization, so a
// saved CUDA graph carries their initial data. Called from wp_apic_state_save.
// Returns false (with an error string set) if a region's device-to-host copy
// fails, so the save is aborted rather than emit a region missing initial data.
bool apic_snapshot_device_regions(APICState* state, void* context);

// Host-to-device copy for wp_apic_set_param on CUDA graphs.
bool apic_set_param_cuda(APICGraph* graph, void* dst, const void* src, size_t size);

// Device-to-host copy for wp_apic_get_param on CUDA graphs.
bool apic_get_param_cuda(APICGraph* graph, void* dst, const void* src, size_t size);

// Load CUDA module images and allocate and initialize device regions.
// Images are keyed by module hash and include a trailing NUL for PTX.
// On failure, the caller must delete the graph.
bool apic_load_graph_cuda_setup(
    APICGraph* graph,
    void* context,
    const std::unordered_map<std::string, std::vector<uint8_t>>& module_images,
    const uint8_t* memory_ptr,
    size_t memory_size
);

bool apic_load_graph_cuda_setup(
    APICGraph* graph,
    void* context,
    const std::string& modules_dir,
    const char* warp_include_dir,
    const uint8_t* memory_ptr,
    size_t memory_size
);
#endif
