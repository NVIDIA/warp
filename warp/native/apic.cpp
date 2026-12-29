// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Pure-C++ APIC (API Capture) implementation. Compiled in all builds and
// owns most of APIC: recording state, memory-region / metadata registration,
// operation recording, CPU graph replay, .wrp serialization and load,
// operation-stream validation, and the public Graph API dispatchers
// (wp_apic_load_graph, wp_apic_load_graph_from_bytes, wp_apic_set_param /
// wp_apic_get_param, etc.).
//
// CUDA-specific code lives in apic.cu and is reached via a small set of
// helpers declared in apic_internal.h under WP_ENABLE_CUDA
// (apic_load_graph_cuda_setup, apic_set_param_cuda, apic_get_param_cuda,
// apic_fixup_handles_cuda). apic.cu also owns the CUDA build of the
// APICGraph destructor, the device-mesh registration path, and
// CUDA graph rebuild / launch.

#include "warp.h"

#include "apic.h"
#include "apic_internal.h"
#include "cpu_block_runtime.h"
#include "error.h"
#include "hashgrid.h"
#include "mesh.h"
#include "version.h"

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstddef>  // offsetof
#include <cstdint>  // UINT64_MAX
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>

// Convert a strided view into its lowest touched byte and full backing span,
// including negative strides whose logical first element is not the base.
static bool apic_compute_strided_span(
    int32_t count,
    int32_t stride,
    uint64_t element_size,
    uint64_t logical_offset,
    uint64_t* low_offset,
    uint64_t* span_size
)
{
    if (count < 0 || element_size == 0)
        return false;
    if (count == 0) {
        *low_offset = logical_offset;
        *span_size = 0;
        return true;
    }

    const int64_t last_delta = static_cast<int64_t>(count - 1) * static_cast<int64_t>(stride);
    const uint64_t before = last_delta < 0 ? static_cast<uint64_t>(-last_delta) : 0;
    const uint64_t after = last_delta > 0 ? static_cast<uint64_t>(last_delta) : 0;
    if (logical_offset < before || after > UINT64_MAX - element_size || before > UINT64_MAX - after - element_size)
        return false;

    *low_offset = logical_offset - before;
    *span_size = before + after + element_size;
    return true;
}

// ============================================================================
// Thread-local Recording State
// ============================================================================

static thread_local APICState* g_apic_state = nullptr;

APICState* wp_apic_create_state() { return new APICState(); }

void wp_apic_destroy_state(APICState* state) { delete state; }

void wp_apic_begin_recording(APICState* state, int is_cpu, void* stream)
{
    if (state) {
        // Nested captures are not supported (matches CUDA runtime behavior).
        if (g_apic_state) {
            fprintf(stderr, "Warp APIC error: nested APIC capture is not supported\n");
            return;
        }
        state->recording = true;
        // Remember the capture's device class so device-mismatched host/device
        // hooks can decline to record into the wrong byte stream.
        state->is_cpu = (is_cpu != 0);
        // CUDA hooks record only ops whose stream is in this stream's capture.
        state->capture_stream = stream;
        // The stream is about to be (re)built; any prior validation is stale.
        state->operations_validated = false;
        g_apic_state = state;
    }
}

void wp_apic_end_recording(APICState* state)
{
    if (state) {
        state->recording = false;
        // Validate the recorded byte stream once, at the point it becomes final.
        // Downstream replay paths gate on operations_validated and skip per-op
        // bounds checks.
        state->operations_validated = apic_validate_operation_stream(
            state->operation_stream.data(), state->operation_stream.size(), state->operation_count, 0,
            APIC_FORMAT_VERSION, state->child_states.size()
        );
        g_apic_state = nullptr;
    }
}

void wp_apic_set_cuda_context(APICState* state, void* context)
{
    if (state)
        state->cuda_context = context;
}

// Host (CPU) capture hooks: return the active state only for a CPU capture, so
// a host op invoked during a CUDA APIC capture runs live instead of recording
// into the CUDA byte stream.
APICState* wp_apic_get_recording_state() { return (g_apic_state && g_apic_state->is_cpu) ? g_apic_state : nullptr; }

// Mirror of the above for the CUDA side, which also declines ops issued under
// another device's context. The hooks also check the op's stream through
// wp_apic_get_cuda_recording_state(), defined in apic.cu.
APICState* apic_get_cuda_recording_state_any_stream()
{
    if (!g_apic_state || g_apic_state->is_cpu)
        return nullptr;
    if (g_apic_state->cuda_context && g_apic_state->cuda_context != wp_cuda_context_get_current())
        return nullptr;
    return g_apic_state;
}

#if !WP_ENABLE_CUDA
// Non-CUDA build: no CUDA capture can be active, so no stream is recording.
APICState* wp_apic_get_cuda_recording_state(void* stream) { return nullptr; }

bool wp_apic_is_recording_stream(APICState* state, void* stream) { return false; }
#endif  // !WP_ENABLE_CUDA

uint32_t wp_apic_get_operation_count(APICState* state) { return state ? state->operation_count : 0; }

// ============================================================================
// Memory Region Registration
// ============================================================================

static void apic_set_region_entry(APICState* state, uint32_t region_id, uint64_t base_ptr, uint64_t size)
{
    if (state->regions_by_id.size() <= region_id)
        state->regions_by_id.resize(region_id + 1);
    auto& slot = state->regions_by_id[region_id];
    slot.base_ptr = base_ptr;
    slot.size = size;
    slot.valid = true;
}

uint32_t
wp_apic_register_memory_region_by_ptr(APICState* state, uint64_t base_ptr, uint64_t size, uint32_t element_size)
{
    if (!state)
        return 0;
    for (size_t i = 1; i < state->regions_by_id.size(); i++) {
        if (state->regions_by_id[i].valid && state->regions_by_id[i].base_ptr == base_ptr)
            return (uint32_t)i;
    }
    uint32_t region_id = state->next_region_id++;
    apic_set_region_entry(state, region_id, base_ptr, size);
    return region_id;
}

void wp_apic_register_memory_region(APICState* state, uint32_t region_id, uint64_t size, uint32_t es, const void* data)
{
    if (!state)
        return;
    APICState::RegionInfo info;
    info.region_id = region_id;
    info.size = size;
    info.element_size = es;
    if (data && size > 0) {
        info.initial_data.resize(size);
        memcpy(info.initial_data.data(), data, size);
    }
    state->memory_regions[region_id] = std::move(info);
}

static void apic_sync_serialized_host_region(APICState* state, uint32_t region_id, uint64_t base_ptr, uint64_t size)
{
    if (!state || region_id == 0)
        return;

    APICState::RegionInfo& info = state->memory_regions[region_id];
    info.region_id = region_id;
    if (info.element_size == 0)
        info.element_size = 1;
    if (size > info.size)
        info.size = size;

    if (base_ptr == 0 || size == 0)
        return;

    size_t old_size = info.initial_data.size();
    size_t new_size = static_cast<size_t>(size);
    if (new_size <= old_size)
        return;

    info.initial_data.resize(new_size);
    memcpy(
        info.initial_data.data() + old_size, reinterpret_cast<const void*>(base_ptr + old_size), new_size - old_size
    );
}

enum class APICPtrRegistrationMode {
    LiveOnly,
    SnapshotHostInitialData,
};

static APICAddress apic_resolve_ptr(APICState* state, uint64_t ptr, uint64_t access_size, APICPtrRegistrationMode mode)
{
    if (!state)
        return APICAddress {};

    // First pass: scan regions_by_id for a region containing ptr. Grow in
    // place if the access would overshoot the recorded size.
    for (size_t i = 1; i < state->regions_by_id.size(); i++) {
        auto& region = state->regions_by_id[i];
        if (!region.valid)
            continue;
        if (ptr >= region.base_ptr && ptr < region.base_ptr + region.size) {
            uint64_t needed = (ptr - region.base_ptr) + access_size;
            if (needed > region.size)
                apic_set_region_entry(state, (uint32_t)i, region.base_ptr, needed);
            if (mode == APICPtrRegistrationMode::SnapshotHostInitialData)
                apic_sync_serialized_host_region(state, (uint32_t)i, region.base_ptr, region.size);
            return APICAddress { (int32_t)i, ptr - region.base_ptr };
        }
    }

    // No existing region contains `ptr` — auto-register it with the
    // pointer itself as the region base. Subsequent ops in
    // [ptr, ptr + access_size) will resolve into this region; an op at
    // a different base creates another region.
    uint32_t region_id = state->next_region_id++;
    uint64_t size = access_size > 0 ? access_size : 1;
    apic_set_region_entry(state, region_id, ptr, size);
    if (mode == APICPtrRegistrationMode::SnapshotHostInitialData)
        apic_sync_serialized_host_region(state, region_id, ptr, size);
    return APICAddress { (int32_t)region_id, 0 };
}

APICAddress apic_resolve_live_ptr(APICState* state, uint64_t ptr, uint64_t access_size)
{
    return apic_resolve_ptr(state, ptr, access_size, APICPtrRegistrationMode::LiveOnly);
}

APICAddress apic_resolve_host_ptr(APICState* state, uint64_t ptr, uint64_t access_size)
{
    return apic_resolve_ptr(state, ptr, access_size, APICPtrRegistrationMode::SnapshotHostInitialData);
}

// Resolve a region pointer from regions_by_id.
// `access_size` is the number of bytes the caller intends to read or write
// starting at the resolved pointer; the resolver returns nullptr unless the
// range [offset, offset + access_size) fits inside the region. Pass 0 when
// only the pointer value is needed (e.g. a DATA_PTR relocation captured as
// a kernel argument — the kernel's element accesses are governed by the
// captured array shape/strides, not by this resolver).
static void* apic_resolve_state_region_ptr(APICState* state, int32_t region_id, uint64_t offset, size_t access_size)
{
    if (region_id < 0)
        return nullptr;
    if (static_cast<size_t>(region_id) >= state->regions_by_id.size())
        return nullptr;
    const auto& entry = state->regions_by_id[region_id];
    if (!entry.valid)
        return nullptr;
    uint64_t end = offset + access_size;
    if (end < offset || end > entry.size || entry.base_ptr > UINTPTR_MAX - offset)
        return nullptr;
    return reinterpret_cast<void*>(entry.base_ptr + offset);
}

// ============================================================================
// Metadata Registration (for serialization)
// ============================================================================

void wp_apic_register_module(
    APICState* state, const char* module_hash, const char* module_name, const char* bf, int arch
)
{
    if (!state || !module_hash)
        return;
    std::string hash_str(module_hash);
    if (state->modules.find(hash_str) == state->modules.end()) {
        APICModule mod;
        mod.module_hash = hash_str;
        mod.module_name = module_name ? module_name : "";
        mod.cubin_filename = bf ? bf : "";
        mod.target_arch = arch;
        state->modules[hash_str] = mod;
    }
}

void wp_apic_register_cuda_module_artifacts(
    APICState* state,
    const char* module_hash,
    const char* binary_digest,
    const char* source_filename,
    const char* source_digest,
    int binary_kind,
    int fallback_reason,
    const APICCudaCompileRecipe* compile_recipe
)
{
    if (!state || !module_hash)
        return;
    auto it = state->modules.find(module_hash);
    if (it == state->modules.end())
        return;

    APICModule& mod = it->second;
    mod.binary_digest = binary_digest ? binary_digest : "";
    mod.source_filename = source_filename ? source_filename : "";
    mod.source_digest = source_digest ? source_digest : "";
    mod.binary_kind = static_cast<APICCudaBinaryKind>(binary_kind);
    mod.fallback_reason = static_cast<APICCudaFallbackReason>(fallback_reason);
    mod.compile_recipe = compile_recipe ? *compile_recipe : APICCudaCompileRecipe {};
}

void wp_apic_register_kernel(
    APICState* state,
    const char* kernel_key,
    const char* module_hash,
    const char* forward_name,
    const char* backward_name,
    int forward_smem_bytes,
    int backward_smem_bytes,
    int block_dim
)
{
    if (!state || !kernel_key)
        return;
    std::string key_str(kernel_key);
    std::string hash_str = module_hash ? module_hash : "";
    std::string map_key = apic_kernel_map_key(hash_str, key_str);
    if (state->kernels.find(map_key) == state->kernels.end()) {
        APICKernel kern;
        kern.kernel_key = key_str;
        kern.module_hash = hash_str;
        kern.forward_name = forward_name ? forward_name : "";
        kern.backward_name = backward_name ? backward_name : "";
        kern.forward_smem_bytes = forward_smem_bytes;
        kern.backward_smem_bytes = backward_smem_bytes;
        kern.block_dim = block_dim;
        state->kernels[map_key] = kern;
    }
}

void wp_apic_register_binding(APICState* state, const char* name, uint32_t region_id)
{
    if (!state || !name)
        return;
    state->bindings.push_back({ std::string(name), region_id });
}

void wp_apic_register_ptr_location(
    APICState* state, uint32_t region_id, uint64_t offset, uint64_t stride, uint64_t count
)
{
    if (!state)
        return;
    APICMemoryPtrLocation loc;
    loc.region_id = region_id;
    loc.offset = offset;
    loc.stride = stride;
    loc.count = count;
    state->ptr_locations.push_back(loc);
}

void wp_apic_register_cpu_kernel(
    APICState* state, const char* kernel_key, const char* module_hash, void* forward_fn, void* backward_fn
)
{
    if (!state || !kernel_key)
        return;
    APICCPUKernel entry;
    entry.forward_fn = forward_fn;
    entry.backward_fn = backward_fn;
    state->cpu_kernels[apic_kernel_map_key(module_hash ? module_hash : "", kernel_key)] = entry;
}

// ============================================================================
// Operation Recording
// ============================================================================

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
)
{
    if (!state)
        return;
    size_t key_len = kernel_key ? strlen(kernel_key) : 0;
    size_t hash_len = module_hash ? strlen(module_hash) : 0;
    size_t params_size = num_params * sizeof(APICLaunchParamRecord);
    // Backward kernels carry an adjoint block of the same shape as the
    // forward block; everything else is forward-only.
    int num_adj_params = (is_forward || !adj_params) ? 0 : num_params;
    size_t adj_params_size = num_adj_params * sizeof(APICLaunchParamRecord);
    size_t relocs_count = relocs ? static_cast<size_t>(num_relocs) : 0;
    size_t relocs_size = relocs_count * sizeof(APICLaunchPtrLocation);
    size_t value_size = value_data ? static_cast<size_t>(value_data_size) : 0;
    uint32_t total_size = (uint32_t)(sizeof(APICLaunchRecord) + key_len + hash_len + params_size + adj_params_size
                                     + relocs_size + value_size);

    APICLaunchRecord rec = {};
    rec.header.op_type = APIC_OP_KERNEL_LAUNCH;
    rec.header.total_size = total_size;
    rec.ndim = ndim;
    rec.size = size;
    for (int d = 0; d < ndim && d < APIC_LAUNCH_MAX_DIMS; d++)
        rec.shape[d] = shape[d];
    rec.dim = size;
    rec.max_blocks = max_blocks;
    rec.block_dim = block_dim;
    rec.grid_stride = grid_stride;
    rec.smem_bytes = smem_bytes;
    rec.is_forward = is_forward ? 1 : 0;
    rec.cluster_dim = cluster_dim > 0 ? static_cast<uint8_t>(cluster_dim) : 1;
    rec.kernel_key_len = static_cast<uint16_t>(key_len);
    rec.module_hash_len = static_cast<uint16_t>(hash_len);
    rec.num_params = static_cast<uint16_t>(num_params);
    rec._pad2 = 0;
    rec.num_relocs = static_cast<uint32_t>(relocs_count);
    rec.value_data_size = static_cast<uint32_t>(value_size);

    state->append_bytes(&rec, sizeof(rec));
    if (key_len > 0)
        state->append_bytes(kernel_key, key_len);
    if (hash_len > 0)
        state->append_bytes(module_hash, hash_len);
    if (params_size > 0)
        state->append_bytes(params, params_size);
    if (adj_params_size > 0)
        state->append_bytes(adj_params, adj_params_size);
    if (relocs_size > 0)
        state->append_bytes(relocs, relocs_size);
    if (value_size > 0)
        state->append_bytes(value_data, value_size);
    state->operation_count++;
}

void apic_record_memcpy_d2d(
    APICState* state,
    int32_t dst_region_id,
    uint64_t dst_offset,
    int32_t src_region_id,
    uint64_t src_offset,
    uint64_t size
)
{
    if (!state)
        return;
    APICMemcpyD2DRecord rec = {};
    rec.header.op_type = APIC_OP_MEMCPY_D2D;
    rec.header.total_size = sizeof(rec);
    rec.dst_region_id = dst_region_id;
    rec.src_region_id = src_region_id;
    rec.dst_offset = dst_offset;
    rec.src_offset = src_offset;
    rec.size = size;
    state->append_bytes(&rec, sizeof(rec));
    state->operation_count++;
}

void apic_record_memset(APICState* state, int32_t region_id, uint64_t offset, uint64_t size, int32_t value)
{
    if (!state)
        return;
    APICMemsetRecord rec = {};
    rec.header.op_type = APIC_OP_MEMSET;
    rec.header.total_size = sizeof(rec);
    rec.region_id = region_id;
    rec.value = value;
    rec.offset = offset;
    rec.size = size;
    state->append_bytes(&rec, sizeof(rec));
    state->operation_count++;
}

void apic_record_memtile(
    APICState* state, int32_t region_id, uint64_t offset, uint32_t srcsize, const void* value_ptr, uint64_t count
)
{
    if (!state)
        return;
    APICMemtileRecord rec = {};
    rec.header.op_type = APIC_OP_MEMTILE;
    rec.header.total_size = static_cast<uint32_t>(sizeof(rec) + srcsize);
    rec.region_id = region_id;
    rec.srcsize = srcsize;
    rec.offset = offset;
    rec.count = count;
    state->append_bytes(&rec, sizeof(rec));
    if (srcsize > 0 && value_ptr)
        state->append_bytes(value_ptr, srcsize);
    state->operation_count++;
}

// Reads a regular (strided) or indexed array descriptor into the zero-initialized
// ``layout`` -- an APICArrayLayout, or the layout fields of an APICArrayFillRecord --
// and returns the underlying array's data pointer and per-dimension index arrays
// through ``data`` and ``indices``. Indexed dimensions get placeholder region 0, so
// validation sees them before apic_array_layout_resolve() resolves them. Returns false
// for any other array type, or a rank outside 1..APIC_MAX_DIMS.
template <typename Layout>
static bool
apic_array_layout_init(const void* arr_ptr, int arr_type, Layout* layout, const void** data, const int* const** indices)
{
    const wp::array_t<void>* arr;
    const int* shape;
    const int* const* index_arrays = nullptr;
    if (arr_type == wp::ARRAY_TYPE_REGULAR) {
        arr = static_cast<const wp::array_t<void>*>(arr_ptr);
        shape = arr->shape.dims;
    } else if (arr_type == wp::ARRAY_TYPE_INDEXED) {
        const auto* ia = static_cast<const wp::indexedarray_t<void>*>(arr_ptr);
        arr = &ia->arr;
        shape = ia->shape.dims;
        index_arrays = ia->indices;
    } else {
        return false;
    }
    if (arr->ndim < 1 || arr->ndim > APIC_MAX_DIMS)
        return false;

    layout->ndim = static_cast<uint8_t>(arr->ndim);
    for (int d = 0; d < APIC_MAX_DIMS; d++)
        layout->indices_region_id[d] = -1;
    for (int d = 0; d < arr->ndim; d++) {
        layout->shape[d] = shape[d];
        layout->data_shape[d] = arr->shape.dims[d];
        layout->strides[d] = arr->strides[d];
        if (index_arrays && index_arrays[d])
            layout->indices_region_id[d] = 0;
    }
    *data = arr->data;
    *indices = index_arrays;
    return true;
}

// Resolves the data and index pointers that apic_array_layout_init() returned for a
// layout of ``elem_size``-byte elements that apic_array_layout_valid() accepts,
// registering a region for any pointer outside the known ones.
template <typename Layout>
static void apic_array_layout_resolve(
    APICState* state, bool live, const void* data, const int* const* indices, uint32_t elem_size, Layout* layout
)
{
    auto resolve = live ? apic_resolve_live_ptr : apic_resolve_host_ptr;
    APICAddress address
        = resolve(state, reinterpret_cast<uint64_t>(data), apic_array_layout_data_bytes(*layout, elem_size));
    layout->data_region_id = address.region_id;
    layout->data_offset = address.offset;
    for (int d = 0; d < layout->ndim; d++) {
        if (layout->indices_region_id[d] < 0)
            continue;
        uint64_t index_bytes = static_cast<uint64_t>(layout->shape[d]) * sizeof(int32_t);
        APICAddress index = resolve(state, reinterpret_cast<uint64_t>(indices[d]), index_bytes);
        layout->indices_region_id[d] = index.region_id;
        layout->indices_offset[d] = index.offset;
    }
}

bool apic_record_array_fill(
    APICState* state, bool live, const void* arr_ptr, int arr_type, const void* value_ptr, uint32_t value_size
)
{
    if (!state || !arr_ptr || !value_ptr)
        return false;

    APICArrayFillRecord rec = {};
    rec.header.op_type = APIC_OP_ARRAY_FILL;
    rec.header.total_size = static_cast<uint32_t>(sizeof(rec) + value_size);
    rec.value_size = value_size;
    const void* data;
    const int* const* indices;
    if (!apic_array_layout_init(arr_ptr, arr_type, &rec, &data, &indices) || !apic_array_fill_record_valid(rec))
        return false;
    apic_array_layout_resolve(state, live, data, indices, value_size, &rec);

    state->append_bytes(&rec, sizeof(rec));
    state->append_bytes(value_ptr, value_size);
    state->operation_count++;
    return true;
}

bool apic_record_array_copy(
    APICState* state,
    bool live,
    const void* dst_ptr,
    int dst_type,
    const void* src_ptr,
    int src_type,
    uint32_t elem_size
)
{
    if (!state || !dst_ptr || !src_ptr)
        return false;

    APICArrayCopyRecord rec = {};
    rec.header.op_type = APIC_OP_ARRAY_COPY;
    rec.header.total_size = sizeof(rec);
    rec.elem_size = elem_size;
    const void* dst_data;
    const void* src_data;
    const int* const* dst_indices;
    const int* const* src_indices;
    if (!apic_array_layout_init(dst_ptr, dst_type, &rec.dst, &dst_data, &dst_indices)
        || !apic_array_layout_init(src_ptr, src_type, &rec.src, &src_data, &src_indices)
        || !apic_array_copy_record_valid(rec))
        return false;
    apic_array_layout_resolve(state, live, dst_data, dst_indices, elem_size, &rec.dst);
    apic_array_layout_resolve(state, live, src_data, src_indices, elem_size, &rec.src);

    state->append_bytes(&rec, sizeof(rec));
    state->operation_count++;
    return true;
}

void apic_record_alloc(APICState* state, int32_t region_id, uint64_t size)
{
    if (!state)
        return;
    APICAllocRecord rec = {};
    rec.header.op_type = APIC_OP_ALLOC;
    rec.header.total_size = sizeof(rec);
    rec.region_id = region_id;
    rec.size = size;
    state->append_bytes(&rec, sizeof(rec));
    state->operation_count++;
}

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
)
{
    if (!state)
        return;
    APICScanRecord rec = {};
    rec.header.op_type = APIC_OP_SCAN;
    rec.header.total_size = sizeof(rec);
    rec.dst_region_id = dst_region_id;
    rec.src_region_id = src_region_id;
    rec.dst_offset = dst_offset;
    rec.src_offset = src_offset;
    rec.length = length;
    rec.in_stride = in_stride;
    rec.out_stride = out_stride;
    rec.type_len = type_len;
    rec.dtype = dtype;
    rec.inclusive = inclusive;
    state->append_bytes(&rec, sizeof(rec));
    state->operation_count++;
}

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
)
{
    if (!state)
        return;
    APICReductionRecord rec = {};
    rec.header.op_type = APIC_OP_REDUCTION;
    rec.header.total_size = sizeof(rec);
    rec.input_a_region_id = input_a_region_id;
    rec.input_b_region_id = input_b_region_id;
    rec.output_region_id = output_region_id;
    rec.count = count;
    rec.input_a_offset = input_a_offset;
    rec.input_b_offset = input_b_offset;
    rec.output_offset = output_offset;
    rec.input_a_stride = input_a_stride;
    rec.input_b_stride = input_b_stride;
    rec.type_len = type_len;
    rec.kind = kind;
    rec.dtype = dtype;
    state->append_bytes(&rec, sizeof(rec));
    state->operation_count++;
}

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
)
{
    if (!state)
        return;
    APICSegmentedSortRecord rec = {};
    rec.header.op_type = APIC_OP_SEGMENTED_SORT;
    rec.header.total_size = sizeof(rec);
    rec.keys_region_id = keys_region_id;
    rec.values_region_id = values_region_id;
    rec.segstart_region_id = segstart_region_id;
    rec.segend_region_id = segend_region_id;
    rec.keys_offset = keys_offset;
    rec.values_offset = values_offset;
    rec.segstart_offset = segstart_offset;
    rec.segend_offset = segend_offset;
    rec.count = count;
    rec.num_segments = num_segments;
    rec.dtype = dtype;
    state->append_bytes(&rec, sizeof(rec));
    state->operation_count++;
}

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
)
{
    if (!state)
        return;
    APICRadixSortRecord rec = {};
    rec.header.op_type = APIC_OP_RADIX_SORT;
    rec.header.total_size = sizeof(rec);
    rec.keys_region_id = keys_region_id;
    rec.values_region_id = values_region_id;
    rec.keys_offset = keys_offset;
    rec.values_offset = values_offset;
    rec.count = count;
    rec.begin_bit = begin_bit;
    rec.end_bit = end_bit;
    rec.value_size = value_size;
    rec.dtype = dtype;
    state->append_bytes(&rec, sizeof(rec));
    state->operation_count++;
}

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
)
{
    if (!state)
        return;
    APICRunlengthEncodeRecord rec = {};
    rec.header.op_type = APIC_OP_RUNLENGTH_ENCODE;
    rec.header.total_size = sizeof(rec);
    rec.values_region_id = values_region_id;
    rec.run_values_region_id = run_values_region_id;
    rec.run_lengths_region_id = run_lengths_region_id;
    rec.run_count_region_id = run_count_region_id;
    rec.values_offset = values_offset;
    rec.run_values_offset = run_values_offset;
    rec.run_lengths_offset = run_lengths_offset;
    rec.run_count_offset = run_count_offset;
    rec.value_count = value_count;
    state->append_bytes(&rec, sizeof(rec));
    state->operation_count++;
}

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
)
{
    if (!state)
        return;
    APICBsrFromTripletsRecord rec = {};
    rec.header.op_type = APIC_OP_BSR_FROM_TRIPLETS;
    rec.header.total_size = sizeof(rec);
    rec.block_size = block_size;
    rec.scalar_size_in_bytes = scalar_size_in_bytes;
    rec.row_count = row_count;
    rec.col_count = col_count;
    rec.nnz_upper_bound = nnz_upper_bound;
    rec.masked_topology = masked_topology;
    rec.scalar_zero_mask = scalar_zero_mask;
    rec.tpl_nnz_region_id = tpl_nnz_region_id;
    rec.tpl_rows_region_id = tpl_rows_region_id;
    rec.tpl_columns_region_id = tpl_columns_region_id;
    rec.tpl_values_region_id = tpl_values_region_id;
    rec.summed_block_offsets_region_id = summed_block_offsets_region_id;
    rec.summed_block_indices_region_id = summed_block_indices_region_id;
    rec.bsr_offsets_region_id = bsr_offsets_region_id;
    rec.bsr_row_counts_region_id = bsr_row_counts_region_id;
    rec.bsr_columns_region_id = bsr_columns_region_id;
    rec.bsr_nnz_region_id = bsr_nnz_region_id;
    rec.tpl_nnz_offset = tpl_nnz_offset;
    rec.tpl_rows_offset = tpl_rows_offset;
    rec.tpl_columns_offset = tpl_columns_offset;
    rec.tpl_values_offset = tpl_values_offset;
    rec.summed_block_offsets_offset = summed_block_offsets_offset;
    rec.summed_block_indices_offset = summed_block_indices_offset;
    rec.bsr_offsets_offset = bsr_offsets_offset;
    rec.bsr_row_counts_offset = bsr_row_counts_offset;
    rec.bsr_columns_offset = bsr_columns_offset;
    rec.bsr_nnz_offset = bsr_nnz_offset;
    state->append_bytes(&rec, sizeof(rec));
    state->operation_count++;
}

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
)
{
    if (!state)
        return;
    // Snapshot the padded destination's row-capacity offsets (read-only input
    // the padded transpose never writes) so replay can restore them; compact
    // destinations recompute the offsets and append no tail.
    uint32_t tail_bytes = (padded_capacity_offsets && padded_capacity_offset_count > 0)
        ? static_cast<uint32_t>(padded_capacity_offset_count) * static_cast<uint32_t>(sizeof(int32_t))
        : 0;
    APICBsrTransposeRecord rec = {};
    rec.header.op_type = APIC_OP_BSR_TRANSPOSE;
    rec.header.total_size = static_cast<uint32_t>(sizeof(rec)) + tail_bytes;
    rec.row_count = row_count;
    rec.col_count = col_count;
    rec.nnz_upper_bound = nnz_upper_bound;
    rec.bsr_offsets_region_id = bsr_offsets_region_id;
    rec.bsr_row_counts_region_id = bsr_row_counts_region_id;
    rec.bsr_columns_region_id = bsr_columns_region_id;
    rec.transposed_offsets_region_id = transposed_offsets_region_id;
    rec.transposed_row_counts_region_id = transposed_row_counts_region_id;
    rec.transposed_columns_region_id = transposed_columns_region_id;
    rec.block_indices_region_id = block_indices_region_id;
    rec.status_region_id = status_region_id;
    rec.bsr_offsets_offset = bsr_offsets_offset;
    rec.bsr_row_counts_offset = bsr_row_counts_offset;
    rec.bsr_columns_offset = bsr_columns_offset;
    rec.transposed_offsets_offset = transposed_offsets_offset;
    rec.transposed_row_counts_offset = transposed_row_counts_offset;
    rec.transposed_columns_offset = transposed_columns_offset;
    rec.block_indices_offset = block_indices_offset;
    rec.status_offset = status_offset;
    state->append_bytes(&rec, sizeof(rec));
    if (tail_bytes)
        state->append_bytes(padded_capacity_offsets, tail_bytes);
    state->operation_count++;
}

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
)
{
    if (!state || row_count <= 0 || nnz_upper_bound < 0 || !bsr_offsets || (nnz_upper_bound > 0 && !bsr_columns))
        return false;

    APICBsrCompressRecord rec = {};
    rec.header.op_type = APIC_OP_BSR_COMPRESS;
    rec.header.total_size = static_cast<uint32_t>(sizeof(rec));
    rec.row_count = row_count;
    rec.col_count = col_count;
    rec.block_size = block_size;
    rec.scalar_size_in_bytes = scalar_size_in_bytes;
    rec.scalar_type = scalar_type;
    rec.nnz_upper_bound = nnz_upper_bound;
    rec.prune_numerical_zeros = prune_numerical_zeros ? 1 : 0;
    rec.make_compact = make_compact ? 1 : 0;
    rec.compress_values = compress_values ? 1 : 0;
    rec.scalar_zero_mask = scalar_zero_mask;

    // Optional pointers keep region_id == -1 when null: resolving a null
    // pointer would auto-register address 0 as a region.
    const APICAddress offsets_addr = resolve(
        state, reinterpret_cast<uint64_t>(bsr_offsets), (static_cast<uint64_t>(row_count) + 1) * sizeof(int32_t)
    );
    rec.offsets_region_id = offsets_addr.region_id;
    rec.offsets_offset = offsets_addr.offset;

    APICAddress row_counts_addr;
    if (bsr_row_counts)
        row_counts_addr = resolve(
            state, reinterpret_cast<uint64_t>(bsr_row_counts), static_cast<uint64_t>(row_count) * sizeof(int32_t)
        );
    rec.row_counts_region_id = row_counts_addr.region_id;
    rec.row_counts_offset = row_counts_addr.offset;

    // Without block storage, compression only reads the offsets and row counts.
    APICAddress columns_addr;
    APICAddress values_addr;
    if (nnz_upper_bound > 0) {
        columns_addr = resolve(
            state, reinterpret_cast<uint64_t>(bsr_columns), static_cast<uint64_t>(nnz_upper_bound) * sizeof(int32_t)
        );
        const uint64_t values_bytes = static_cast<uint64_t>(nnz_upper_bound) * static_cast<uint64_t>(block_size)
            * static_cast<uint64_t>(scalar_size_in_bytes);
        if (bsr_values && values_bytes > 0)
            values_addr = resolve(state, reinterpret_cast<uint64_t>(bsr_values), values_bytes);
    }
    rec.columns_region_id = columns_addr.region_id;
    rec.columns_offset = columns_addr.offset;
    rec.values_region_id = values_addr.region_id;
    rec.values_offset = values_addr.offset;

    state->append_bytes(&rec, sizeof(rec));
    state->operation_count++;
    return true;
}

static void apic_record_bvh_op(APICState* state, APICOpType op_type, uint64_t bvh_id, int32_t constructor_type)
{
    if (!state)
        return;
    APICBvhRecord rec = {};
    rec.header.op_type = op_type;
    rec.header.total_size = sizeof(rec);
    rec.bvh_id = bvh_id;
    rec.constructor_type = constructor_type;
    state->append_bytes(&rec, sizeof(rec));
    state->operation_count++;
    // The record replays by re-invoking the host function on this raw,
    // process-local BVH handle, so the stream cannot be serialized. That is
    // enforced at save time by scanning the finalized operation stream (see
    // apic_stream_first_nonserializable_op), which correctly ignores ops that a
    // branch body discards when it unwinds -- rather than by a flag set here.
}

void apic_record_bvh_refit(APICState* state, uint64_t bvh_id)
{
    apic_record_bvh_op(state, APIC_OP_BVH_REFIT, bvh_id, -1);
}

void apic_record_bvh_rebuild(APICState* state, uint64_t bvh_id, int32_t constructor_type)
{
    apic_record_bvh_op(state, APIC_OP_BVH_REBUILD, bvh_id, constructor_type);
}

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
)
{
    if (!state)
        return;

    uint64_t point_element_size = 0;
    switch (grid_type) {
    case wp::HASH_GRID_TYPE_FLOAT16:
        point_element_size = sizeof(wp::vec3h);
        break;
    case wp::HASH_GRID_TYPE_FLOAT32:
        point_element_size = sizeof(wp::vec3f);
        break;
    case wp::HASH_GRID_TYPE_FLOAT64:
        point_element_size = sizeof(wp::vec3d);
        break;
    }

    // HashGrid updates are live-only, so retain region IDs without snapshotting
    // potentially large backing allocations into the serialized memory table.
    APICAddress points_address;
    APICAddress groups_address;
    if (point_count > 0 && points_data && point_element_size > 0) {
        const uint64_t logical_address = reinterpret_cast<uint64_t>(points_data);
        uint64_t low_address;
        uint64_t span_size;
        if (apic_compute_strided_span(
                point_count, points_stride, point_element_size, logical_address, &low_address, &span_size
            )) {
            points_address = apic_resolve_live_ptr(state, low_address, span_size);
            points_address.offset += logical_address - low_address;
        }
    }
    if (has_groups && point_count > 0 && groups_data) {
        const uint64_t logical_address = reinterpret_cast<uint64_t>(groups_data);
        uint64_t low_address;
        uint64_t span_size;
        if (apic_compute_strided_span(
                point_count, groups_stride, sizeof(int32_t), logical_address, &low_address, &span_size
            )) {
            groups_address = apic_resolve_live_ptr(state, low_address, span_size);
            groups_address.offset += logical_address - low_address;
        }
    }

    APICHashGridUpdateRecord rec = {};
    rec.header.op_type = APIC_OP_HASH_GRID_UPDATE;
    rec.header.total_size = sizeof(rec);
    rec.grid_id = grid_id;
    rec.cell_width = cell_width;
    rec.points_region_id = points_address.region_id;
    rec.groups_region_id = has_groups ? groups_address.region_id : -1;
    rec.points_offset = points_address.offset;
    rec.groups_offset = has_groups ? groups_address.offset : 0;
    rec.point_count = point_count;
    rec.points_stride = points_stride;
    rec.groups_stride = has_groups ? groups_stride : 0;
    rec.grid_type = grid_type;
    rec.has_groups = has_groups;
    state->append_bytes(&rec, sizeof(rec));
    state->operation_count++;
}

// Register the live region spanned by a strided 1D view and return the address
// of its logical first element. Returns an empty address (region -1) for an
// empty or null view.
static APICAddress
apic_resolve_live_strided(APICState* state, const void* data, int32_t count, int32_t stride, uint64_t element_size)
{
    APICAddress address;
    if (count <= 0 || !data)
        return address;

    const uint64_t logical_address = reinterpret_cast<uint64_t>(data);
    uint64_t low_address;
    uint64_t span_size;
    if (apic_compute_strided_span(count, stride, element_size, logical_address, &low_address, &span_size)) {
        address = apic_resolve_live_ptr(state, low_address, span_size);
        address.offset += logical_address - low_address;
    }
    return address;
}

void apic_record_mesh_refit(APICState* state, uint64_t mesh_id)
{
    if (!state)
        return;
    APICMeshUpdateRecord rec = {};
    rec.header.op_type = APIC_OP_MESH_REFIT;
    rec.header.total_size = sizeof(rec);
    rec.mesh_id = mesh_id;
    rec.data_region_id = -1;
    rec.grad_region_id = -1;
    state->append_bytes(&rec, sizeof(rec));
    state->operation_count++;
}

void apic_record_mesh_set_array(
    APICState* state,
    APICOpType op_type,
    uint64_t mesh_id,
    const void* data,
    const void* grad,
    int32_t count,
    int32_t stride,
    uint16_t flags
)
{
    if (!state)
        return;

    // Mesh updates are live-only (the handle is process-local), so retain region
    // IDs without snapshotting the backing allocations, as HashGrid updates do.
    const APICAddress data_address = apic_resolve_live_strided(state, data, count, stride, sizeof(wp::vec3));
    const APICAddress grad_address = apic_resolve_live_strided(state, grad, count, stride, sizeof(wp::vec3));

    APICMeshUpdateRecord rec = {};
    rec.header.op_type = op_type;
    rec.header.total_size = sizeof(rec);
    rec.mesh_id = mesh_id;
    rec.data_region_id = data_address.region_id;
    rec.grad_region_id = grad_address.region_id;
    rec.data_offset = data_address.offset;
    rec.grad_offset = grad_address.offset;
    rec.count = count;
    rec.stride = stride;
    rec.flags = flags;
    state->append_bytes(&rec, sizeof(rec));
    state->operation_count++;
}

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
)
{
    if (!state)
        return;

    // Volume rebuilds are live-only (the handle is process-local), so retain
    // region IDs without snapshotting the backing allocations.
    const APICAddress points_address = apic_resolve_live_strided(state, points, num_points, 12, 12);
    const APICAddress mask_address
        = apic_resolve_live_strided(state, point_mask, num_points, sizeof(int32_t), sizeof(int32_t));
    const APICAddress status_address = apic_resolve_live_strided(state, status, 1, sizeof(uint32_t), sizeof(uint32_t));

    APICVolumeRebuildRecord rec = {};
    rec.header.op_type = APIC_OP_VOLUME_REBUILD;
    rec.header.total_size = sizeof(rec);
    rec.volume_id = volume_id;
    rec.points_region_id = points_address.region_id;
    rec.point_mask_region_id = mask_address.region_id;
    rec.points_offset = points_address.offset;
    rec.point_mask_offset = mask_address.offset;
    rec.status_region_id = status_address.region_id;
    rec.num_points = num_points;
    rec.status_offset = status_address.offset;
    memcpy(rec.transform, transform, sizeof(rec.transform));
    memcpy(rec.translation, translation, sizeof(rec.translation));
    rec.kind = kind;
    rec.points_in_world_space = points_in_world_space ? 1 : 0;
    // An oversized background value keeps its true size so stream validation
    // rejects the record instead of replaying a truncated value.
    rec.bg_value_size = bg_value ? bg_value_size : 0;
    if (bg_value)
        memcpy(rec.bg_value, bg_value, std::min<size_t>(bg_value_size, sizeof(rec.bg_value)));
    if (bg_value_type)
        strncpy(rec.bg_value_type, bg_value_type, sizeof(rec.bg_value_type) - 1);
    state->append_bytes(&rec, sizeof(rec));
    state->operation_count++;
}

void apic_record_volume_get_coords(
    APICState* state, APICOpType op_type, uint64_t volume_id, const void* out, uint64_t out_size
)
{
    if (!state)
        return;

    APICAddress out_address;
    if (out && out_size > 0)
        out_address = apic_resolve_live_ptr(state, reinterpret_cast<uint64_t>(out), out_size);

    APICVolumeGetCoordsRecord rec = {};
    rec.header.op_type = op_type;
    rec.header.total_size = sizeof(rec);
    rec.volume_id = volume_id;
    rec.out_region_id = out_address.region_id;
    rec.out_offset = out_address.offset;
    rec.out_size = out_address.region_id >= 0 ? out_size : 0;
    state->append_bytes(&rec, sizeof(rec));
    state->operation_count++;
}

// ============================================================================
// Conditional / Loop branch capture (APIC_OP_IF / APIC_OP_WHILE)
// ============================================================================

struct APICBranchStart {
    APICState* owner;  // The state that issued this token; end_branch refuses any other state.
    uint64_t offset;
    uint32_t op_count;
};

struct APICBranchBody {
    std::vector<uint8_t> data;
    uint32_t op_count = 0;
};

APICBranchStart* wp_apic_begin_branch(APICState* state)
{
    if (!state)
        return nullptr;
    auto* start = new APICBranchStart();
    start->owner = state;
    start->offset = static_cast<uint64_t>(state->operation_stream.size());
    start->op_count = state->operation_count;
    return start;
}

APICBranchBody* wp_apic_end_branch(APICState* state, APICBranchStart* start)
{
    if (!state || !start)
        return nullptr;
    // Refuse tokens from a different state or whose state has been rolled
    // back beneath the captured start position — otherwise we'd underflow
    // operation_count or truncate the wrong stream.
    if (start->owner != state || state->operation_count < start->op_count
        || state->operation_stream.size() < start->offset) {
        fprintf(stderr, "Warp APIC error: branch start/state mismatch\n");
        delete start;
        return nullptr;
    }
    auto* body = new APICBranchBody();
    size_t end_pos = state->operation_stream.size();
    if (end_pos > start->offset) {
        body->data.assign(state->operation_stream.begin() + start->offset, state->operation_stream.begin() + end_pos);
        state->operation_stream.resize(start->offset);
    }
    body->op_count = state->operation_count - start->op_count;
    state->operation_count = start->op_count;
    delete start;
    return body;
}

void wp_apic_free_branch_body(APICBranchBody* body) { delete body; }

void wp_apic_record_conditional(
    APICState* state, int op_type, int32_t cond_region_id, uint64_t cond_offset, APICBranchBody* a, APICBranchBody* b
)
{
    if (!state) {
        wp_apic_free_branch_body(a);
        wp_apic_free_branch_body(b);
        return;
    }
    uint64_t a_size = a ? static_cast<uint64_t>(a->data.size()) : 0;
    uint64_t b_size = b ? static_cast<uint64_t>(b->data.size()) : 0;
    uint32_t a_op_count = a ? a->op_count : 0;
    uint32_t b_op_count = b ? b->op_count : 0;
    uint64_t total = sizeof(APICCondRecord) + a_size + b_size;

    APICCondRecord rec = {};
    rec.header.op_type = static_cast<APICOpType>(op_type);
    rec.header.total_size = static_cast<uint32_t>(total);
    rec.cond_region_id = cond_region_id;
    rec.cond_offset = cond_offset;
    rec.branch_a_size = static_cast<uint32_t>(a_size);
    rec.branch_a_op_count = a_op_count;
    rec.branch_b_size = static_cast<uint32_t>(b_size);
    rec.branch_b_op_count = b_op_count;

    state->append_bytes(&rec, sizeof(rec));
    if (a_size > 0)
        state->append_bytes(a->data.data(), a_size);
    if (b_size > 0)
        state->append_bytes(b->data.data(), b_size);
    state->operation_count++;

    delete a;
    delete b;
}

bool wp_apic_state_has_conditional(const APICState* state)
{
    if (!state || !state->operations_validated)
        return false;
    // Nested conditionals and child-graph records are only recorded inside
    // branch bodies, so scanning the top level is enough.
    const uint8_t* ptr = state->operation_stream.data();
    for (uint32_t i = 0; i < state->operation_count; ++i) {
        const auto* header = reinterpret_cast<const APICOpHeader*>(ptr);
        if (header->op_type == APIC_OP_IF || header->op_type == APIC_OP_WHILE)
            return true;
        ptr += header->total_size;
    }
    return false;
}

bool wp_apic_record_child_graph(APICState* state, APICState* child)
{
    if (!state || !child) {
        wp::set_error_string(
            "Warp APIC error: Null %s passed to wp_apic_record_child_graph", !state ? "state" : "child"
        );
        return false;
    }
    if (!state->recording || !state->is_cpu) {
        wp::set_error_string("Warp APIC error: A child graph can only be recorded into an active CPU capture");
        return false;
    }
    if (child == state || child->recording || !child->operations_validated) {
        wp::set_error_string("Warp APIC error: A child graph must be a finished CPU capture");
        return false;
    }
    if (!child->is_cpu) {
        wp::set_error_string("Warp APIC error: A child graph of a CPU capture must also be a CPU capture");
        return false;
    }
    // CUDA child graph nodes cannot contain conditional nodes; keep CPU capture
    // from composing graphs that CUDA capture cannot.
    if (wp_apic_state_has_conditional(child)) {
        wp::set_error_string("Warp APIC error: A child graph cannot contain capture_if() or capture_while()");
        return false;
    }

    // Reuse the slot when the same graph is referenced more than once.
    uint32_t child_index = 0;
    while (child_index < state->child_states.size() && state->child_states[child_index] != child)
        ++child_index;
    if (child_index == state->child_states.size())
        state->child_states.push_back(child);

    APICChildGraphRecord rec = {};
    rec.header.op_type = APIC_OP_CHILD_GRAPH;
    rec.header.total_size = sizeof(rec);
    rec.child_index = child_index;
    state->append_bytes(&rec, sizeof(rec));
    state->operation_count++;
    return true;
}

// ============================================================================
// Mesh Registration
//
// Two entry points to wp_apic_register_mesh, selected at build time:
//   - Non-CUDA build: trivial forwarder below that calls apic_register_cpu_mesh.
//   - CUDA build: a version in apic.cu that tries the device-mesh descriptor
//     table first and falls back to apic_register_cpu_mesh when mesh_id is a
//     host pointer.
// apic_register_cpu_mesh (defined here) treats mesh_id as the host address of
// a wp::Mesh and copies the point / index / velocity arrays via host pointers.
// ============================================================================

bool wp_apic_is_mesh(uint64_t mesh_id)
{
    wp::Mesh mesh;
    return wp::mesh_get_descriptor_host(mesh_id, mesh) || wp::mesh_get_descriptor(mesh_id, mesh);
}

bool apic_register_cpu_mesh(APICState* state, uint64_t mesh_id)
{
    if (!state || mesh_id == 0)
        return true;

    for (auto& rec : state->mesh_records) {
        if (rec.original_ptr != mesh_id)
            continue;
        // A saved mesh with adjacency must be one that existed: the adjacency describes
        // the indices saved with it, and the indices refer to the points saved with them.
        // Each save takes a new snapshot of any of these arrays that is also a kernel
        // argument, so take a new snapshot of all of them here.
        wp::Mesh mesh;
        if (rec.triangle_neighbors_region_id != 0 && wp::mesh_get_descriptor_host(mesh_id, mesh)) {
            // An array assigned to the mesh since the last save has a region of its own,
            // so find the region of each array again. A larger snapshot belongs to an
            // array that starts with the mesh's data. This save has already copied that
            // array, so leave it whole.
            auto refresh = [&](uint32_t& region_id, uint64_t size, uint32_t element_size, const void* data) {
                region_id = wp_apic_register_memory_region_by_ptr(
                    state, reinterpret_cast<uint64_t>(data), size, element_size
                );
                const auto region = state->memory_regions.find(region_id);
                if (region == state->memory_regions.end() || region->second.size <= size)
                    wp_apic_register_memory_region(state, region_id, size, element_size, data);
            };
            const uint64_t points_size = mesh.num_points * sizeof(wp::vec3);
            const uint64_t indices_size = mesh.num_tris * (3 * sizeof(int));
            refresh(rec.points_region_id, points_size, sizeof(wp::vec3), mesh.points.data);
            if (rec.velocities_region_id != 0 && mesh.velocities.data)
                refresh(rec.velocities_region_id, points_size, sizeof(wp::vec3), mesh.velocities.data);
            refresh(rec.indices_region_id, indices_size, sizeof(int), mesh.indices.data);
            wp_apic_register_memory_region(
                state, rec.triangle_neighbors_region_id, indices_size, sizeof(int), mesh.triangle_neighbors.data
            );
        }
        return true;
    }

    wp::Mesh mesh;
    if (!wp::mesh_get_descriptor_host(mesh_id, mesh)) {
        wp::set_error_string("Warp APIC error: invalid or expired mesh ID 0x%llx", (unsigned long long)mesh_id);
        return false;
    }

    uint64_t points_size = mesh.num_points * sizeof(wp::vec3);
    uint64_t indices_size = mesh.num_tris * (3 * sizeof(int));

    uint32_t points_region_id = wp_apic_register_memory_region_by_ptr(
        state, reinterpret_cast<uint64_t>(mesh.points.data), points_size, sizeof(wp::vec3)
    );
    wp_apic_register_memory_region(state, points_region_id, points_size, sizeof(wp::vec3), mesh.points.data);

    uint32_t indices_region_id = wp_apic_register_memory_region_by_ptr(
        state, reinterpret_cast<uint64_t>(mesh.indices.data), indices_size, sizeof(int)
    );
    wp_apic_register_memory_region(state, indices_region_id, indices_size, sizeof(int), mesh.indices.data);

    uint32_t velocities_region_id = 0;
    if (mesh.velocities.data) {
        uint64_t vel_size = mesh.num_points * sizeof(wp::vec3);
        velocities_region_id = wp_apic_register_memory_region_by_ptr(
            state, reinterpret_cast<uint64_t>(mesh.velocities.data), vel_size, sizeof(wp::vec3)
        );
        wp_apic_register_memory_region(state, velocities_region_id, vel_size, sizeof(wp::vec3), mesh.velocities.data);
    }

    uint32_t triangle_neighbors_region_id = 0;
    if (mesh.triangle_neighbors.data) {
        triangle_neighbors_region_id = wp_apic_register_memory_region_by_ptr(
            state, reinterpret_cast<uint64_t>(mesh.triangle_neighbors.data), indices_size, sizeof(int)
        );
        wp_apic_register_memory_region(
            state, triangle_neighbors_region_id, indices_size, sizeof(int), mesh.triangle_neighbors.data
        );
    }

    APICMeshRecord rec = {};
    rec.num_points = mesh.num_points;
    rec.num_tris = mesh.num_tris;
    rec.support_winding_number = mesh.solid_angle_props ? 1 : 0;
    rec.bvh_constructor = 0;
    rec.bvh_leaf_size = 1;
    rec.points_region_id = points_region_id;
    rec.indices_region_id = indices_region_id;
    rec.velocities_region_id = velocities_region_id;
    rec.original_ptr = mesh_id;
    rec.triangle_neighbors_region_id = triangle_neighbors_region_id;

    state->mesh_records.push_back(rec);
    return true;
}

#if !WP_ENABLE_CUDA
// Non-CUDA build: mesh_id is always a host pointer (no descriptor table).
bool wp_apic_register_mesh(APICState* state, uint64_t mesh_id) { return apic_register_cpu_mesh(state, mesh_id); }
#endif  // !WP_ENABLE_CUDA

// ============================================================================
// Graph-side helpers (shared between CUDA and non-CUDA builds)
// ============================================================================

// See apic_resolve_state_region_ptr for the `access_size` contract.
void* apic_resolve_region_ptr(APICGraph* graph, int32_t region_id, uint64_t offset, size_t access_size)
{
    if (region_id < 0)
        return nullptr;
    auto it = graph->regions.find(region_id);
    if (it != graph->regions.end() && it->second.ptr) {
        uint64_t end = offset + access_size;
        if (end < offset || end > it->second.size)
            return nullptr;
        return static_cast<void*>(static_cast<uint8_t*>(it->second.ptr) + offset);
    }
    return nullptr;
}

// Free host-side mesh and region memory for a CPU graph. Called from:
//   - Non-CUDA build: APICGraph destructor (below).
//   - CUDA build: apic.cu's destructor calls this for APIC_DEVICE_CPU graphs.
void apic_destroy_cpu_graph_resources(APICGraph* graph)
{
    for (uint64_t mesh_id : graph->created_mesh_ids) {
        wp_mesh_destroy_host(mesh_id);
    }
    graph->created_mesh_ids.clear();
    for (auto& pair : graph->regions) {
        free(pair.second.ptr);
    }
}

// Allocate host memory for each region, zero it, and (if memory_ptr is
// non-null) copy initial data from the memory section of the .wrp file.
// Called from the CPU branch of apic_load_graph_from_image.
bool apic_init_cpu_graph_memory(APICGraph* graph, const uint8_t* memory_ptr, size_t memory_size)
{
    for (auto& pair : graph->regions) {
        pair.second.ptr = malloc(pair.second.size);
        if (!pair.second.ptr) {
            fprintf(stderr, "Warp APIC error: failed to allocate %llu bytes\n", (unsigned long long)pair.second.size);
            return false;
        }
        memset(pair.second.ptr, 0, pair.second.size);
    }

    for (auto& pair : graph->regions) {
        APICMemory& region = pair.second;
        if (!region.has_initial_data)
            continue;
        if (!memory_ptr || region.initial_data_offset > memory_size
            || region.size > static_cast<uint64_t>(memory_size - region.initial_data_offset)) {
            wp::set_error_string(
                "Warp APIC error: Invalid APIC memory section: region %u initial data is out of bounds",
                region.region_id
            );
            return false;
        }
        memcpy(region.ptr, memory_ptr + region.initial_data_offset, static_cast<size_t>(region.size));
    }
    return true;
}

#if !WP_ENABLE_CUDA
// Non-CUDA build: APICGraph destructor only frees host memory.
// (CUDA builds define the destructor in apic.cu so it can use cudaFree etc.)
APICGraph::~APICGraph() { apic_destroy_cpu_graph_resources(this); }
#endif

// ============================================================================
// .wrp File Reading and Parsing (pure C++, used by the graph loader)
// ============================================================================

bool apic_read_file(const char* path, std::vector<uint8_t>& data)
{
    FILE* f = fopen(path, "rb");
    if (!f)
        return false;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    data.resize(size);
    size_t read = fread(data.data(), 1, size, f);
    fclose(f);
    return read == static_cast<size_t>(size);
}

std::string apic_sha256_hex(const uint8_t* data, size_t size)
{
    static const uint32_t constants[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    };
    uint32_t state[8] = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    };
    auto rotate_right = [](uint32_t value, uint32_t count) { return (value >> count) | (value << (32 - count)); };
    auto process_block = [&](const uint8_t* block) {
        uint32_t words[64];
        for (int i = 0; i < 16; ++i) {
            words[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16)
                | (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotate_right(words[i - 15], 7) ^ rotate_right(words[i - 15], 18) ^ (words[i - 15] >> 3);
            uint32_t s1 = rotate_right(words[i - 2], 17) ^ rotate_right(words[i - 2], 19) ^ (words[i - 2] >> 10);
            words[i] = words[i - 16] + s0 + words[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t sum1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^ rotate_right(e, 25);
            uint32_t choice = (e & f) ^ (~e & g);
            uint32_t temp1 = h + sum1 + choice + constants[i] + words[i];
            uint32_t sum0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^ rotate_right(a, 22);
            uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = sum0 + majority;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
        state[4] += e;
        state[5] += f;
        state[6] += g;
        state[7] += h;
    };

    size_t offset = 0;
    while (size - offset >= 64) {
        process_block(data + offset);
        offset += 64;
    }
    uint8_t tail[128] = {};
    const size_t remainder = size - offset;
    if (remainder)
        memcpy(tail, data + offset, remainder);
    tail[remainder] = 0x80;
    const size_t padded_size = remainder < 56 ? 64 : 128;
    const uint64_t bit_size = static_cast<uint64_t>(size) * 8;
    for (int i = 0; i < 8; ++i)
        tail[padded_size - 1 - i] = static_cast<uint8_t>(bit_size >> (i * 8));
    process_block(tail);
    if (padded_size == 128)
        process_block(tail + 64);

    static const char hex[] = "0123456789abcdef";
    std::string digest(64, '0');
    for (int i = 0; i < 8; ++i) {
        for (int byte = 0; byte < 4; ++byte) {
            const uint8_t value = static_cast<uint8_t>(state[i] >> (24 - byte * 8));
            digest[(i * 4 + byte) * 2] = hex[value >> 4];
            digest[(i * 4 + byte) * 2 + 1] = hex[value & 0xf];
        }
    }
    return digest;
}

template <typename T> static T apic_read_value(const uint8_t*& ptr)
{
    T value;
    memcpy(&value, ptr, sizeof(T));
    ptr += sizeof(T);
    return value;
}

class APICMetadataReader {
public:
    APICMetadataReader(const uint8_t* data, size_t size)
        : m_ptr(data)
        , m_end(data + size)
    {
    }

    template <typename T> bool read(T& value)
    {
        if (sizeof(T) > remaining())
            return false;
        memcpy(&value, m_ptr, sizeof(T));
        m_ptr += sizeof(T);
        return true;
    }

    bool read_string(std::string& value)
    {
        uint32_t size = 0;
        if (!read(size) || size > remaining())
            return false;
        value.assign(reinterpret_cast<const char*>(m_ptr), size);
        m_ptr += size;
        return true;
    }

    bool read_bytes(void* value, size_t size)
    {
        if (size > remaining())
            return false;
        memcpy(value, m_ptr, size);
        m_ptr += size;
        return true;
    }

    size_t remaining() const { return static_cast<size_t>(m_end - m_ptr); }

private:
    const uint8_t* m_ptr;
    const uint8_t* m_end;
};

static bool apic_is_relative_basename(const std::string& name)
{
    return !name.empty() && name != "." && name != ".." && name.find('/') == std::string::npos
        && name.find('\\') == std::string::npos && name.find(':') == std::string::npos;
}

static bool apic_is_sha256(const std::string& digest)
{
    if (digest.size() != 64)
        return false;
    for (char c : digest) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
            return false;
    }
    return true;
}

static bool apic_has_suffix(const std::string& value, const char* suffix)
{
    const size_t suffix_size = strlen(suffix);
    return value.size() >= suffix_size && value.compare(value.size() - suffix_size, suffix_size, suffix) == 0;
}

static bool apic_validate_cuda_recipe(const APICModule& mod)
{
    const APICCudaCompileRecipe& recipe = mod.compile_recipe;
    if (mod.binary_kind != APIC_CUDA_BINARY_PTX && mod.binary_kind != APIC_CUDA_BINARY_CUBIN)
        return false;
    if (mod.fallback_reason < APIC_CUDA_FALLBACK_AVAILABLE
        || mod.fallback_reason > APIC_CUDA_FALLBACK_RECIPE_UNAVAILABLE)
        return false;
    if (recipe.debug > 1 || recipe.optimization_level > 3 || recipe.verify_fp > 1 || recipe.fast_math > 1
        || recipe.fuse_fp > 1 || recipe.lineinfo > 1 || recipe.arch_suffix > APIC_CUDA_ARCH_SUFFIX_F)
        return false;
    for (uint8_t value : recipe._reserved) {
        if (value != 0)
            return false;
    }
    return true;
}

static const char* apic_validate_module(const APICModule& mod, APICDeviceType device_type)
{
    if (mod.module_hash.empty() || !apic_is_relative_basename(mod.cubin_filename))
        return "module hash is empty or binary filename is invalid";

    if ((device_type == APIC_DEVICE_CUDA && mod.target_arch <= 0)
        || (device_type == APIC_DEVICE_CPU && mod.target_arch != 0))
        return "module target does not match the graph device";

    if (device_type != APIC_DEVICE_CUDA)
        return nullptr;

    // Binary-only saves omit source fallback metadata. Accept only the complete
    // empty representation so partial artifact records still fail validation.
    if (mod.binary_digest.empty()) {
        const APICCudaCompileRecipe empty_recipe = {};
        if (mod.source_filename.empty() && mod.source_digest.empty() && mod.binary_kind == APIC_CUDA_BINARY_NONE
            && mod.fallback_reason == APIC_CUDA_FALLBACK_SOURCE_UNAVAILABLE
            && memcmp(&mod.compile_recipe, &empty_recipe, sizeof(empty_recipe)) == 0) {
            return nullptr;
        }
        return "CUDA binary-only module contains incomplete artifact metadata";
    }

    if (!apic_is_sha256(mod.binary_digest) || !apic_validate_cuda_recipe(mod))
        return "CUDA artifact digest, kind, fallback reason, or compile recipe is invalid";

    const bool binary_kind_matches = mod.binary_kind == APIC_CUDA_BINARY_PTX
        ? apic_has_suffix(mod.cubin_filename, ".ptx")
        : apic_has_suffix(mod.cubin_filename, ".cubin");
    if (!binary_kind_matches)
        return "CUDA binary kind does not match its filename";

    if (mod.source_filename.empty() != mod.source_digest.empty()
        || (!mod.source_filename.empty()
            && (!apic_is_relative_basename(mod.source_filename) || !apic_is_sha256(mod.source_digest)
                || !apic_has_suffix(mod.source_filename, ".cu"))))
        return "CUDA source filename or digest is invalid";

    if ((mod.compile_recipe.arch_suffix == APIC_CUDA_ARCH_SUFFIX_A && mod.target_arch < 90)
        || (mod.compile_recipe.arch_suffix == APIC_CUDA_ARCH_SUFFIX_F && mod.target_arch < 100))
        return "CUDA architecture suffix is invalid for the module target";

    if (mod.fallback_reason == APIC_CUDA_FALLBACK_AVAILABLE && mod.source_filename.empty())
        return "CUDA source fallback is marked available without source";

    return nullptr;
}

bool apic_parse_metadata(const uint8_t* data, size_t size, APICGraph* graph)
{
    if (!data || !graph)
        return false;

    APICMetadataReader reader(data, size);
    uint32_t version = 0;
    uint32_t target_arch = 0;
    uint32_t num_modules = 0;
    uint32_t num_kernels = 0;
    uint32_t num_params = 0;
    uint32_t num_meshes = 0;
    uint32_t num_ptr_locations = 0;
    if (!reader.read(version) || !reader.read_string(graph->producer_version) || !reader.read(target_arch)
        || !reader.read(num_modules) || !reader.read(num_kernels) || !reader.read(num_params)
        || !reader.read(num_meshes) || !reader.read(num_ptr_locations)) {
        wp::set_error_string("Warp APIC error: Invalid APIC metadata header");
        return false;
    }
    if (version != APIC_FORMAT_VERSION) {
        wp::set_error_string(
            "Warp APIC error: APIC metadata version %u does not match loader version %u", version, APIC_FORMAT_VERSION
        );
        return false;
    }
    if (graph->producer_version != WP_VERSION_STRING) {
        wp::set_error_string(
            "Warp APIC error: APIC capture was produced by Warp %s, but this loader is Warp %s",
            graph->producer_version.c_str(), WP_VERSION_STRING
        );
        return false;
    }
    if (graph->target_arch != static_cast<int>(target_arch)) {
        wp::set_error_string(
            "Warp APIC error: APIC metadata target architecture %u does not match the WRP header target architecture "
            "%d",
            target_arch, graph->target_arch
        );
        return false;
    }

    for (uint32_t i = 0; i < num_modules; i++) {
        APICModule mod;
        uint32_t module_arch = 0;
        uint8_t binary_kind = 0;
        uint8_t fallback_reason = 0;
        if (!reader.read_string(mod.module_hash) || !reader.read_string(mod.module_name)
            || !reader.read_string(mod.cubin_filename) || !reader.read(module_arch)
            || !reader.read_string(mod.binary_digest) || !reader.read_string(mod.source_filename)
            || !reader.read_string(mod.source_digest) || !reader.read(binary_kind) || !reader.read(fallback_reason)
            || !reader.read(mod.compile_recipe)) {
            wp::set_error_string("Warp APIC error: Invalid APIC module record %u", i);
            return false;
        }
        if (module_arch > INT_MAX) {
            wp::set_error_string("Warp APIC error: Invalid APIC module architecture in record %u", i);
            return false;
        }
        mod.target_arch = static_cast<int>(module_arch);
        mod.binary_kind = static_cast<APICCudaBinaryKind>(binary_kind);
        mod.fallback_reason = static_cast<APICCudaFallbackReason>(fallback_reason);
        if (const char* validation_error = apic_validate_module(mod, graph->device_type)) {
            wp::set_error_string(
                "Warp APIC error: Invalid APIC module record %u for %s: %s", i, mod.module_name.c_str(),
                validation_error
            );
            return false;
        }
        if (!graph->modules.emplace(mod.module_hash, std::move(mod)).second) {
            wp::set_error_string("Warp APIC error: Duplicate APIC module hash in record %u", i);
            return false;
        }
    }

    for (uint32_t i = 0; i < num_kernels; i++) {
        APICKernel info;
        uint32_t forward_smem_bytes = 0;
        uint32_t backward_smem_bytes = 0;
        uint32_t block_dim = 0;
        if (!reader.read_string(info.kernel_key) || !reader.read_string(info.module_hash)
            || !reader.read_string(info.forward_name) || !reader.read_string(info.backward_name)
            || !reader.read(forward_smem_bytes) || !reader.read(backward_smem_bytes) || !reader.read(block_dim)) {
            wp::set_error_string("Warp APIC error: Invalid APIC kernel record %u", i);
            return false;
        }
        info.forward_smem_bytes = static_cast<int>(forward_smem_bytes);
        info.backward_smem_bytes = static_cast<int>(backward_smem_bytes);
        info.block_dim = static_cast<int>(block_dim);
        std::string key = apic_kernel_map_key(info.module_hash, info.kernel_key);
        if (!graph->kernels.emplace(key, std::move(info)).second) {
            wp::set_error_string("Warp APIC error: Duplicate APIC kernel record %u", i);
            return false;
        }
    }

    for (uint32_t i = 0; i < num_params; i++) {
        std::string name;
        uint32_t region_id = 0;
        if (!reader.read_string(name) || !reader.read(region_id)) {
            wp::set_error_string("Warp APIC error: Invalid APIC binding record %u", i);
            return false;
        }
        graph->bindings[name] = region_id;
        graph->binding_names.push_back(name);
    }

    for (uint32_t i = 0; i < num_meshes; i++) {
        APICMeshRecord rec;
        if (!reader.read_bytes(&rec, sizeof(rec))) {
            wp::set_error_string("Warp APIC error: Invalid APIC mesh record %u", i);
            return false;
        }
        graph->mesh_records.push_back(rec);
    }

    for (uint32_t i = 0; i < num_ptr_locations; i++) {
        APICMemoryPtrLocation loc;
        if (!reader.read(loc.region_id) || !reader.read(loc.offset) || !reader.read(loc.stride)
            || !reader.read(loc.count)) {
            wp::set_error_string("Warp APIC error: Invalid APIC pointer-location record %u", i);
            return false;
        }
        graph->ptr_locations.push_back(loc);
    }

    if (reader.remaining() != 0) {
        wp::set_error_string(
            "Warp APIC error: APIC metadata has %llu trailing bytes", (unsigned long long)reader.remaining()
        );
        return false;
    }
    return true;
}

bool apic_parse_operations(
    const uint8_t* data, size_t size, uint32_t& operation_count, std::vector<uint8_t>& operation_stream
)
{
    if (!data || size < 4)
        return false;
    const uint8_t* ptr = data;
    operation_count = apic_read_value<uint32_t>(ptr);
    size_t stream_size = size - 4;
    operation_stream.assign(ptr, ptr + stream_size);
    return true;
}

bool apic_parse_memory_regions(const uint8_t* data, size_t size, APICGraph* graph)
{
    if (!data)
        return true;
    if (size < sizeof(uint32_t)) {
        wp::set_error_string("Warp APIC error: Invalid APIC memory section: missing region count");
        return false;
    }

    size_t offset = 0;
    uint32_t region_count = 0;
    memcpy(&region_count, data + offset, sizeof(region_count));
    offset += sizeof(region_count);

    for (uint32_t i = 0; i < region_count; i++) {
        if (sizeof(APICMemoryRegionRecord) > size - offset) {
            wp::set_error_string("Warp APIC error: Invalid APIC memory section: truncated region record %u", i);
            return false;
        }

        APICMemoryRegionRecord rec;
        memcpy(&rec, data + offset, sizeof(rec));
        offset += sizeof(rec);

        if (rec.has_initial_data > 1) {
            wp::set_error_string(
                "Warp APIC error: Invalid APIC memory section: region %u has invalid initial-data flag %u",
                rec.region_id, static_cast<unsigned>(rec.has_initial_data)
            );
            return false;
        }
        if (graph->regions.find(rec.region_id) != graph->regions.end()) {
            wp::set_error_string("Warp APIC error: Invalid APIC memory section: duplicate region ID %u", rec.region_id);
            return false;
        }
        if (rec.has_initial_data && rec.size > static_cast<uint64_t>(size - offset)) {
            wp::set_error_string(
                "Warp APIC error: Invalid APIC memory section: region %u initial data is truncated", rec.region_id
            );
            return false;
        }

        APICMemory region;
        region.region_id = rec.region_id;
        region.size = rec.size;
        region.element_size = rec.element_size;
        region.has_initial_data = rec.has_initial_data != 0;
        region.initial_data_offset = offset;
        graph->regions.emplace(rec.region_id, std::move(region));

        if (rec.has_initial_data)
            offset += static_cast<size_t>(rec.size);
    }
    return true;
}

bool apic_create_meshes(APICGraph* graph)
{
    for (const APICMeshRecord& rec : graph->mesh_records) {
        if (rec.num_points < 0 || rec.num_tris < 0 || rec.num_tris > INT_MAX / 3) {
            wp::set_error_string("Warp APIC error: invalid mesh vertex or triangle count");
            return false;
        }
        auto points_it = graph->regions.find(rec.points_region_id);
        auto indices_it = graph->regions.find(rec.indices_region_id);

        if (points_it == graph->regions.end() || !points_it->second.ptr) {
            fprintf(stderr, "Warp APIC error: mesh points region %u not found\n", rec.points_region_id);
            return false;
        }
        if (indices_it == graph->regions.end() || !indices_it->second.ptr) {
            fprintf(stderr, "Warp APIC error: mesh indices region %u not found\n", rec.indices_region_id);
            return false;
        }

        wp::array_t<wp::vec3> points = {};
        points.data = static_cast<wp::vec3*>(points_it->second.ptr);
        points.shape[0] = rec.num_points;
        points.strides[0] = sizeof(wp::vec3);
        points.ndim = 1;

        wp::array_t<int> indices = {};
        indices.data = static_cast<int*>(indices_it->second.ptr);
        indices.shape[0] = rec.num_tris * 3;
        indices.strides[0] = sizeof(int);
        indices.ndim = 1;

        wp::array_t<wp::vec3> velocities = {};
        if (rec.velocities_region_id != 0) {
            auto vel_it = graph->regions.find(rec.velocities_region_id);
            if (vel_it != graph->regions.end() && vel_it->second.ptr) {
                velocities.data = static_cast<wp::vec3*>(vel_it->second.ptr);
                velocities.shape[0] = rec.num_points;
                velocities.strides[0] = sizeof(wp::vec3);
                velocities.ndim = 1;
            }
        }

        wp::array_t<int> triangle_neighbors = {};
        if (rec.triangle_neighbors_region_id != 0) {
            const size_t neighbors_size = size_t(rec.num_tris) * 3 * sizeof(int);
            const auto neighbors_it = graph->regions.find(rec.triangle_neighbors_region_id);
            if (neighbors_it == graph->regions.end() || !neighbors_it->second.ptr
                || neighbors_it->second.size < neighbors_size || !neighbors_it->second.has_initial_data) {
                wp::set_error_string(
                    "Warp APIC error: mesh triangle adjacency region %u is missing, undersized, or uninitialized",
                    rec.triangle_neighbors_region_id
                );
                return false;
            }
            triangle_neighbors.data = static_cast<int*>(neighbors_it->second.ptr);
            triangle_neighbors.shape[0] = rec.num_tris * 3;
            triangle_neighbors.strides[0] = sizeof(int);
            triangle_neighbors.ndim = 1;
        }

        uint64_t new_mesh_id;
        if (graph->device_type == APIC_DEVICE_CPU) {
            new_mesh_id = wp_mesh_create_host(
                points, velocities, indices, rec.num_points, rec.num_tris, rec.support_winding_number,
                rec.bvh_constructor, nullptr, rec.bvh_leaf_size, triangle_neighbors
            );
        } else {
            new_mesh_id = wp_mesh_create_device(
                graph->cuda_context, points, velocities, indices, rec.num_points, rec.num_tris,
                rec.support_winding_number, rec.bvh_constructor, nullptr, rec.bvh_leaf_size, triangle_neighbors
            );
        }

        if (new_mesh_id == 0) {
            fprintf(stderr, "Warp APIC error: failed to create mesh from serialized data\n");
            return false;
        }

        graph->created_mesh_ids.push_back(new_mesh_id);
        graph->handle_ptr_remap[rec.original_ptr] = new_mesh_id;
    }

    return true;
}

// Always read the original snapshot, even when locations overlap. Remapping
// in place could interpret a restored ID as another saved ID if addresses are
// reused. Patch a host copy and transfer each affected region only once.
bool apic_fixup_ptr_locations(APICGraph* graph, const uint8_t* memory_ptr)
{
    std::unordered_map<uint32_t, std::vector<uint8_t>> patched_regions;
    for (const auto& loc : graph->ptr_locations) {
        if (loc.count == 0)
            continue;
        auto region_it = graph->regions.find(loc.region_id);
        if (region_it == graph->regions.end()) {
            wp::set_error_string("Warp APIC error: handle relocation refers to missing region %u", loc.region_id);
            return false;
        }
        const APICMemory& region = region_it->second;
        // Subtraction and division avoid overflow from offset + stride * count.
        if (loc.offset > region.size || region.size - loc.offset < sizeof(uint64_t)
            || (loc.stride == 0 && loc.count != 1)
            || (loc.stride != 0 && loc.count - 1 > (region.size - loc.offset - sizeof(uint64_t)) / loc.stride)) {
            wp::set_error_string("Warp APIC error: handle relocation is out of bounds for region %u", loc.region_id);
            return false;
        }
        if (!region.has_initial_data)
            continue;

        const uint8_t* source = memory_ptr + region.initial_data_offset;
        for (uint64_t i = 0, offset = loc.offset; i < loc.count; i++, offset += loc.stride) {
            uint64_t original;
            memcpy(&original, source + offset, sizeof(original));
            auto remap = graph->handle_ptr_remap.find(original);
            if (remap != graph->handle_ptr_remap.end()) {
                auto& patched = patched_regions[loc.region_id];
                if (patched.empty())
                    patched.assign(source, source + region.size);
                memcpy(patched.data() + offset, &remap->second, sizeof(uint64_t));
            }
        }
    }

    for (const auto& entry : patched_regions) {
        void* dst = graph->regions.at(entry.first).ptr;
        const auto& data = entry.second;
        if (graph->device_type == APIC_DEVICE_CPU) {
            memcpy(dst, data.data(), data.size());
        } else {
#if WP_ENABLE_CUDA
            if (!apic_fixup_handles_cuda(graph, dst, data.data(), data.size()))
                return false;
#else
            return false;
#endif
        }
    }
    return true;
}

// ============================================================================
// Operation Stream Validation
// ============================================================================

static bool apic_is_scan_dtype(uint8_t dtype)
{
    return dtype == APIC_TYPE_INT32 || dtype == APIC_TYPE_FLOAT32 || dtype == APIC_TYPE_INT64
        || dtype == APIC_TYPE_FLOAT64;
}

static bool apic_is_radix_dtype(uint8_t dtype)
{
    return dtype == APIC_TYPE_INT32 || dtype == APIC_TYPE_UINT32 || dtype == APIC_TYPE_FLOAT32
        || dtype == APIC_TYPE_INT64 || dtype == APIC_TYPE_UINT64 || dtype == APIC_TYPE_FLOAT64;
}

static bool apic_add_check(uint64_t a, uint64_t b, uint64_t* out)
{
    if (a > UINT64_MAX - b)
        return false;
    *out = a + b;
    return true;
}

// Walks the byte stream once and verifies every record fits in bounds, its
// variable-length fields don't overflow its declared total_size, and the
// op_type is recognized. Called once at stream-close time (end of recording
// for live capture; after .wrp load for deserialized graphs). Replay paths
// skip per-op bounds checks once this returns true.
bool apic_validate_operation_stream(
    const uint8_t* data,
    size_t size,
    uint32_t operation_count,
    uint32_t depth,
    uint32_t format_version,
    size_t child_graph_count
)
{
    // Cap conditional nesting before recursion can stack-overflow on a
    // malformed .wrp. 1024 levels is far past anything a real program will
    // ever produce and far below any platform's default stack budget.
    constexpr uint32_t kMaxBranchDepth = 1024;
    if (depth > kMaxBranchDepth) {
        fprintf(stderr, "Warp APIC error: conditional nesting exceeds %u levels\n", kMaxBranchDepth);
        return false;
    }
    if (operation_count == 0)
        return true;
    if (!data) {
        fprintf(stderr, "Warp APIC error: null operation stream with %u operations declared\n", operation_count);
        return false;
    }

    const uint8_t* ptr = data;
    const uint8_t* end = ptr + size;

    for (uint32_t i = 0; i < operation_count; i++) {
        if (ptr + sizeof(APICOpHeader) > end) {
            fprintf(stderr, "Warp APIC error: truncated op header at operation %u\n", i);
            return false;
        }
        const APICOpHeader* header = reinterpret_cast<const APICOpHeader*>(ptr);
        const uint8_t* op_start = ptr;

        if (header->total_size < sizeof(APICOpHeader) || op_start + header->total_size > end) {
            fprintf(stderr, "Warp APIC error: invalid op size %u at operation %u\n", header->total_size, i);
            return false;
        }
        const uint8_t* op_end = op_start + header->total_size;

        switch (header->op_type) {
        case APIC_OP_KERNEL_LAUNCH: {
            if (op_end < op_start + sizeof(APICLaunchRecord)) {
                fprintf(stderr, "Warp APIC error: kernel launch record overflow at operation %u\n", i);
                return false;
            }
            const APICLaunchRecord* rec = reinterpret_cast<const APICLaunchRecord*>(ptr);
            if (format_version < APIC_UNSIGNED_LAUNCH_BOUNDS_VERSION) {
                int ndim = rec->ndim;
                if (ndim < 1)
                    ndim = 1;
                if (ndim > APIC_LAUNCH_MAX_DIMS)
                    ndim = APIC_LAUNCH_MAX_DIMS;
                for (int d = 0; d < ndim; d++) {
                    if (rec->shape[d] > INT32_MAX) {
                        fprintf(
                            stderr,
                            "Warp APIC error: legacy kernel launch shape overflows signed 32-bit extent at operation "
                            "%u dimension %d\n",
                            i, d
                        );
                        return false;
                    }
                }
            }
            const uint8_t* var_data = ptr + sizeof(APICLaunchRecord);
            if (var_data + rec->kernel_key_len + rec->module_hash_len > op_end) {
                fprintf(stderr, "Warp APIC error: kernel launch strings overflow at operation %u\n", i);
                return false;
            }
            const uint8_t* params_start = var_data + rec->kernel_key_len + rec->module_hash_len;
            if (params_start + rec->num_params * sizeof(APICLaunchParamRecord) > op_end) {
                fprintf(stderr, "Warp APIC error: kernel launch params overflow at operation %u\n", i);
                return false;
            }
            const uint8_t* adj_params_start = params_start + rec->num_params * sizeof(APICLaunchParamRecord);
            // Backward kernels carry an adjoint block of num_params bindings;
            // forward kernels carry none.
            const uint32_t adj_count = rec->is_forward ? 0u : rec->num_params;
            if (adj_params_start + adj_count * sizeof(APICLaunchParamRecord) > op_end) {
                fprintf(stderr, "Warp APIC error: kernel launch adj params overflow at operation %u\n", i);
                return false;
            }
            const uint8_t* relocs_start = adj_params_start + adj_count * sizeof(APICLaunchParamRecord);
            if (relocs_start + rec->num_relocs * sizeof(APICLaunchPtrLocation) > op_end) {
                fprintf(stderr, "Warp APIC error: kernel launch relocs overflow at operation %u\n", i);
                return false;
            }
            const uint8_t* value_data = relocs_start + rec->num_relocs * sizeof(APICLaunchPtrLocation);
            if (value_data + rec->value_data_size > op_end) {
                fprintf(stderr, "Warp APIC error: kernel launch value_data overflow at operation %u\n", i);
                return false;
            }
            // Walk the bindings (forward followed by adjoint), bounds-check each
            // binding's value slice and sum its num_relocs. The reloc cursor is
            // advanced per-binding in apic_pack_args_buf at replay; total
            // num_relocs must exactly equal the sum across all bindings.
            uint32_t reloc_cursor = 0;
            const APICLaunchPtrLocation* relocs_table = reinterpret_cast<const APICLaunchPtrLocation*>(relocs_start);
            uint32_t total_bindings = static_cast<uint32_t>(rec->num_params) + adj_count;
            for (uint32_t j = 0; j < total_bindings; j++) {
                const APICLaunchParamRecord* binding;
                if (j < rec->num_params) {
                    binding = reinterpret_cast<const APICLaunchParamRecord*>(
                        params_start + j * sizeof(APICLaunchParamRecord)
                    );
                } else {
                    binding = reinterpret_cast<const APICLaunchParamRecord*>(
                        adj_params_start + (j - rec->num_params) * sizeof(APICLaunchParamRecord)
                    );
                }
                if (binding->value_offset > rec->value_data_size
                    || binding->value_size > rec->value_data_size - binding->value_offset) {
                    fprintf(
                        stderr, "Warp APIC error: value_data offset out of range at operation %u (param %u)\n", i, j
                    );
                    return false;
                }
                // Each reloc must point at a valid 8-byte slot inside the blob.
                for (uint16_t r = 0; r < binding->num_relocs; r++) {
                    if (reloc_cursor + r >= rec->num_relocs) {
                        fprintf(
                            stderr, "Warp APIC error: reloc count exceeds table at operation %u (param %u)\n", i, j
                        );
                        return false;
                    }
                    const APICLaunchPtrLocation* reloc = &relocs_table[reloc_cursor + r];
                    if (reloc->kind != APIC_RELOC_DATA_PTR && reloc->kind != APIC_RELOC_HANDLE
                        && reloc->kind != APIC_RELOC_NULL) {
                        fprintf(
                            stderr, "Warp APIC error: unknown reloc kind %u at operation %u (param %u reloc %u)\n",
                            reloc->kind, i, j, r
                        );
                        return false;
                    }
                    if (reloc->value_byte_offset + sizeof(uint64_t) > binding->value_size) {
                        fprintf(
                            stderr,
                            "Warp APIC error: reloc target out of value blob at operation %u (param %u reloc %u)\n", i,
                            j, r
                        );
                        return false;
                    }
                }
                reloc_cursor += binding->num_relocs;
            }
            if (reloc_cursor != rec->num_relocs) {
                fprintf(
                    stderr, "Warp APIC error: reloc table size mismatch at operation %u (sum=%u, header=%u)\n", i,
                    reloc_cursor, rec->num_relocs
                );
                return false;
            }
            break;
        }
        case APIC_OP_MEMCPY_H2D: {
            if (op_end < op_start + sizeof(APICMemcpyH2DRecord)) {
                fprintf(stderr, "Warp APIC error: H2D memcpy record overflow at operation %u\n", i);
                return false;
            }
            const APICMemcpyH2DRecord* rec = reinterpret_cast<const APICMemcpyH2DRecord*>(ptr);
            if (op_start + sizeof(APICMemcpyH2DRecord) + rec->size > op_end) {
                fprintf(stderr, "Warp APIC error: H2D memcpy inline data overflow at operation %u\n", i);
                return false;
            }
            break;
        }
        case APIC_OP_MEMCPY_D2D:
            if (op_end < op_start + sizeof(APICMemcpyD2DRecord)) {
                fprintf(stderr, "Warp APIC error: D2D memcpy record overflow at operation %u\n", i);
                return false;
            }
            break;
        case APIC_OP_MEMSET:
            if (op_end < op_start + sizeof(APICMemsetRecord)) {
                fprintf(stderr, "Warp APIC error: memset record overflow at operation %u\n", i);
                return false;
            }
            break;
        case APIC_OP_MEMTILE: {
            if (op_end < op_start + sizeof(APICMemtileRecord)) {
                fprintf(stderr, "Warp APIC error: memtile record overflow at operation %u\n", i);
                return false;
            }
            const APICMemtileRecord* rec = reinterpret_cast<const APICMemtileRecord*>(ptr);
            if (rec->srcsize == 0) {
                fprintf(stderr, "Warp APIC error: MEMTILE source size is zero at operation %u\n", i);
                return false;
            }
            if (op_start + sizeof(APICMemtileRecord) + rec->srcsize > op_end) {
                fprintf(stderr, "Warp APIC error: memtile inline data overflow at operation %u\n", i);
                return false;
            }
            uint64_t total_bytes;
            if (!apic_mul_check(rec->count, rec->srcsize, &total_bytes)) {
                fprintf(stderr, "Warp APIC error: memtile span overflow at operation %u\n", i);
                return false;
            }
            break;
        }
        case APIC_OP_ARRAY_FILL: {
            if (op_end < op_start + sizeof(APICArrayFillRecord)) {
                fprintf(stderr, "Warp APIC error: array fill record overflow at operation %u\n", i);
                return false;
            }
            const APICArrayFillRecord* rec = reinterpret_cast<const APICArrayFillRecord*>(ptr);
            if (header->total_size != sizeof(APICArrayFillRecord) + static_cast<uint64_t>(rec->value_size)) {
                fprintf(stderr, "Warp APIC error: array fill record size invalid at operation %u\n", i);
                return false;
            }
            if (!apic_array_fill_record_valid(*rec)) {
                fprintf(stderr, "Warp APIC error: invalid array fill layout at operation %u\n", i);
                return false;
            }
            break;
        }
        case APIC_OP_ARRAY_COPY: {
            if (header->total_size != sizeof(APICArrayCopyRecord)) {
                fprintf(stderr, "Warp APIC error: array copy record size invalid at operation %u\n", i);
                return false;
            }
            const APICArrayCopyRecord* rec = reinterpret_cast<const APICArrayCopyRecord*>(ptr);
            if (!apic_array_copy_record_valid(*rec)) {
                fprintf(stderr, "Warp APIC error: invalid array copy layout at operation %u\n", i);
                return false;
            }
            break;
        }
        case APIC_OP_ALLOC:
            if (op_end < op_start + sizeof(APICAllocRecord)) {
                fprintf(stderr, "Warp APIC error: alloc record overflow at operation %u\n", i);
                return false;
            }
            break;
        case APIC_OP_SCAN: {
            if (op_end < op_start + sizeof(APICScanRecord)) {
                fprintf(stderr, "Warp APIC error: scan record overflow at operation %u\n", i);
                return false;
            }
            const APICScanRecord* rec = reinterpret_cast<const APICScanRecord*>(ptr);
            if (!apic_is_scan_dtype(rec->dtype)) {
                fprintf(stderr, "Warp APIC error: unknown scan dtype %u at operation %u\n", rec->dtype, i);
                return false;
            }
            if (rec->inclusive > 1) {
                fprintf(stderr, "Warp APIC error: scan inclusive flag out of range at operation %u\n", i);
                return false;
            }
            if (rec->length > 0 && (rec->in_stride < 0 || rec->out_stride < 0 || rec->type_len <= 0)) {
                fprintf(stderr, "Warp APIC error: invalid scan strides/type length at operation %u\n", i);
                return false;
            }
            {
                // Replay accesses (length-1)*stride + type_len*scalar_size bytes.
                uint64_t scan_stride
                    = static_cast<uint64_t>(rec->in_stride > rec->out_stride ? rec->in_stride : rec->out_stride);
                uint64_t span_tmp;
                if (rec->length > 0
                    && (!apic_mul_check(static_cast<uint64_t>(rec->length) - 1, scan_stride, &span_tmp)
                        || !apic_mul_check(
                            static_cast<uint64_t>(rec->type_len), apic_type_size(rec->dtype), &span_tmp
                        ))) {
                    fprintf(stderr, "Warp APIC error: scan span overflow at operation %u\n", i);
                    return false;
                }
            }
            break;
        }
        case APIC_OP_REDUCTION: {
            if (header->total_size != sizeof(APICReductionRecord) || op_end < op_start + sizeof(APICReductionRecord)) {
                fprintf(stderr, "Warp APIC error: reduction record size invalid at operation %u\n", i);
                return false;
            }
            const APICReductionRecord* rec = reinterpret_cast<const APICReductionRecord*>(ptr);
            bool is_sum = rec->kind == APIC_REDUCTION_SUM;
            bool is_inner = apic_is_inner_reduction(rec->kind, rec->dtype);
            if ((!is_sum && !is_inner) || (rec->dtype != APIC_TYPE_FLOAT32 && rec->dtype != APIC_TYPE_FLOAT64)
                || rec->count == 0 || rec->count > static_cast<uint32_t>(INT_MAX) || rec->type_len <= 0
                || rec->input_a_stride < 0 || rec->input_a_region_id < 0 || rec->output_region_id < 0
                || (is_sum && (rec->input_b_region_id != -1 || rec->input_b_offset != 0 || rec->input_b_stride != 0))
                || (is_inner && (rec->input_b_region_id < 0 || rec->input_b_stride < 0))) {
                fprintf(stderr, "Warp APIC error: invalid reduction metadata at operation %u\n", i);
                return false;
            }

            uint64_t scalar_size = apic_type_size(rec->dtype);
            if (rec->input_a_offset % scalar_size != 0 || rec->output_offset % scalar_size != 0
                || rec->input_a_stride % scalar_size != 0
                || (is_inner && (rec->input_b_offset % scalar_size != 0 || rec->input_b_stride % scalar_size != 0))) {
                fprintf(stderr, "Warp APIC error: misaligned reduction metadata at operation %u\n", i);
                return false;
            }
            uint64_t input_a_bytes
                = apic_reduction_input_bytes(rec->count, rec->input_a_stride, rec->type_len, scalar_size);
            uint64_t input_b_bytes = is_inner
                ? apic_reduction_input_bytes(rec->count, rec->input_b_stride, rec->type_len, scalar_size)
                : 0;
            uint64_t output_bytes = is_sum ? static_cast<uint64_t>(rec->type_len) * scalar_size : scalar_size;
            uint64_t span_end;
            if (input_a_bytes == 0 || output_bytes == 0 || (is_inner && input_b_bytes == 0)
                || !apic_add_check(rec->input_a_offset, input_a_bytes, &span_end)
                || !apic_add_check(rec->output_offset, output_bytes, &span_end)
                || (is_inner && !apic_add_check(rec->input_b_offset, input_b_bytes, &span_end))) {
                fprintf(stderr, "Warp APIC error: reduction span overflow at operation %u\n", i);
                return false;
            }
            break;
        }
        case APIC_OP_SEGMENTED_SORT: {
            if (op_end < op_start + sizeof(APICSegmentedSortRecord)) {
                fprintf(stderr, "Warp APIC error: segmented-sort record overflow at operation %u\n", i);
                return false;
            }
            const APICSegmentedSortRecord* rec = reinterpret_cast<const APICSegmentedSortRecord*>(ptr);
            if (rec->dtype != APIC_TYPE_INT32 && rec->dtype != APIC_TYPE_FLOAT32) {
                fprintf(stderr, "Warp APIC error: unknown segmented-sort dtype %u at operation %u\n", rec->dtype, i);
                return false;
            }
            {
                // Replay accesses 2*count keys/values and num_segments+1 start indices.
                uint64_t span_tmp;
                if (!apic_mul_check(static_cast<uint64_t>(rec->count) * 2u, sizeof(uint32_t), &span_tmp)
                    || !apic_mul_check(static_cast<uint64_t>(rec->num_segments) + 1u, sizeof(int32_t), &span_tmp)) {
                    fprintf(stderr, "Warp APIC error: segmented-sort span overflow at operation %u\n", i);
                    return false;
                }
            }
            break;
        }
        case APIC_OP_RADIX_SORT: {
            if (op_end < op_start + sizeof(APICRadixSortRecord)) {
                fprintf(stderr, "Warp APIC error: radix-sort record overflow at operation %u\n", i);
                return false;
            }
            const APICRadixSortRecord* rec = reinterpret_cast<const APICRadixSortRecord*>(ptr);
            if (!apic_is_radix_dtype(rec->dtype)) {
                fprintf(stderr, "Warp APIC error: unknown radix-sort dtype %u at operation %u\n", rec->dtype, i);
                return false;
            }
            int32_t key_bits = static_cast<int32_t>(apic_type_size(rec->dtype) * 8);
            if ((rec->value_size != 4 && rec->value_size != 8) || rec->begin_bit < 0 || rec->end_bit < rec->begin_bit
                || rec->end_bit > key_bits) {
                fprintf(stderr, "Warp APIC error: invalid radix-sort metadata at operation %u\n", i);
                return false;
            }
            {
                // Replay accesses 2*count keys (key_size) and 2*count values (value_size).
                uint64_t span_tmp;
                if (!apic_mul_check(static_cast<uint64_t>(rec->count) * 2u, apic_type_size(rec->dtype), &span_tmp)
                    || !apic_mul_check(
                        static_cast<uint64_t>(rec->count) * 2u, static_cast<uint64_t>(rec->value_size), &span_tmp
                    )) {
                    fprintf(stderr, "Warp APIC error: radix-sort span overflow at operation %u\n", i);
                    return false;
                }
            }
            break;
        }
        case APIC_OP_RUNLENGTH_ENCODE: {
            if (op_end < op_start + sizeof(APICRunlengthEncodeRecord)) {
                fprintf(stderr, "Warp APIC error: runlength-encode record overflow at operation %u\n", i);
                return false;
            }
            {
                const APICRunlengthEncodeRecord* rec = reinterpret_cast<const APICRunlengthEncodeRecord*>(ptr);
                uint64_t span_tmp;
                if (!apic_mul_check(static_cast<uint64_t>(rec->value_count), sizeof(int32_t), &span_tmp)) {
                    fprintf(stderr, "Warp APIC error: runlength-encode span overflow at operation %u\n", i);
                    return false;
                }
            }
            break;
        }
        case APIC_OP_BSR_FROM_TRIPLETS: {
            if (op_end < op_start + sizeof(APICBsrFromTripletsRecord)) {
                fprintf(stderr, "Warp APIC error: bsr-from-triplets record overflow at operation %u\n", i);
                return false;
            }
            {
                const APICBsrFromTripletsRecord* rec = reinterpret_cast<const APICBsrFromTripletsRecord*>(ptr);
                // Replay accesses nnz*int32 topology and nnz*block_size*scalar_size block data;
                // the three int32 factors can overflow size_t for a corrupt record.
                uint64_t span_tmp;
                if (rec->nnz_upper_bound < 0 || rec->row_count < 0 || rec->block_size < 0
                    || rec->scalar_size_in_bytes < 0
                    || !apic_mul_check(static_cast<uint64_t>(rec->row_count) + 1u, sizeof(int32_t), &span_tmp)
                    || !apic_mul_check(
                        static_cast<uint64_t>(rec->nnz_upper_bound), static_cast<uint64_t>(rec->block_size), &span_tmp
                    )
                    || !apic_mul_check(span_tmp, static_cast<uint64_t>(rec->scalar_size_in_bytes), &span_tmp)) {
                    fprintf(stderr, "Warp APIC error: bsr-from-triplets span overflow at operation %u\n", i);
                    return false;
                }
            }
            break;
        }
        case APIC_OP_BSR_TRANSPOSE: {
            if (op_end < op_start + sizeof(APICBsrTransposeRecord)) {
                fprintf(stderr, "Warp APIC error: bsr-transpose record overflow at operation %u\n", i);
                return false;
            }
            {
                const APICBsrTransposeRecord* rec = reinterpret_cast<const APICBsrTransposeRecord*>(ptr);
                uint64_t span_tmp;
                if (rec->nnz_upper_bound < 0 || rec->row_count < 0 || rec->col_count < 0
                    || !apic_mul_check(static_cast<uint64_t>(rec->nnz_upper_bound), sizeof(int32_t), &span_tmp)
                    || !apic_mul_check(static_cast<uint64_t>(rec->row_count) + 1u, sizeof(int32_t), &span_tmp)
                    || !apic_mul_check(static_cast<uint64_t>(rec->col_count) + 1u, sizeof(int32_t), &span_tmp)) {
                    fprintf(stderr, "Warp APIC error: bsr-transpose span overflow at operation %u\n", i);
                    return false;
                }
            }
            break;
        }
        case APIC_OP_BSR_COMPRESS: {
            if (header->total_size != sizeof(APICBsrCompressRecord)) {
                fprintf(stderr, "Warp APIC error: invalid bsr-compress record size at operation %u\n", i);
                return false;
            }
            {
                const APICBsrCompressRecord* rec = reinterpret_cast<const APICBsrCompressRecord*>(ptr);
                const int32_t scalar_size = rec->scalar_size_in_bytes;
                const bool valid_scalar_size
                    = scalar_size == 0 || scalar_size == 1 || scalar_size == 2 || scalar_size == 4 || scalar_size == 8;
                // Replay accesses (row_count + 1) offsets, nnz_upper_bound columns, and
                // nnz_upper_bound * block_size * scalar_size bytes of values; the int32
                // factors can overflow for a corrupt record.
                uint64_t span_tmp;
                // Padded compression writes the compressed counts back to the row counts.
                const bool missing_row_counts = rec->make_compact == 0 && rec->row_counts_region_id < 0;
                if (rec->row_count < 0 || rec->col_count < 0 || rec->block_size < 0 || rec->nnz_upper_bound < 0
                    || !valid_scalar_size || rec->prune_numerical_zeros > 1 || rec->make_compact > 1
                    || rec->compress_values > 1 || missing_row_counts
                    || !apic_mul_check(static_cast<uint64_t>(rec->row_count) + 1u, sizeof(int32_t), &span_tmp)
                    || !apic_mul_check(static_cast<uint64_t>(rec->nnz_upper_bound), sizeof(int32_t), &span_tmp)
                    || !apic_mul_check(
                        static_cast<uint64_t>(rec->nnz_upper_bound), static_cast<uint64_t>(rec->block_size), &span_tmp
                    )
                    || !apic_mul_check(span_tmp, static_cast<uint64_t>(scalar_size), &span_tmp)) {
                    fprintf(stderr, "Warp APIC error: invalid bsr-compress record at operation %u\n", i);
                    return false;
                }
            }
            break;
        }
        case APIC_OP_BVH_REFIT:
        case APIC_OP_BVH_REBUILD:
            if (op_end < op_start + sizeof(APICBvhRecord)) {
                fprintf(stderr, "Warp APIC error: BVH record overflow at operation %u\n", i);
                return false;
            }
            break;
        case APIC_OP_MESH_REFIT:
        case APIC_OP_MESH_SET_POINTS:
        case APIC_OP_MESH_SET_VELOCITIES: {
            if (header->total_size != sizeof(APICMeshUpdateRecord)) {
                fprintf(stderr, "Warp APIC error: invalid mesh record size at operation %u\n", i);
                return false;
            }
            const auto* rec = reinterpret_cast<const APICMeshUpdateRecord*>(ptr);
            if (rec->mesh_id == 0 || rec->count < 0 || rec->data_region_id == 0 || rec->data_region_id < -1
                || rec->grad_region_id == 0 || rec->grad_region_id < -1) {
                fprintf(stderr, "Warp APIC error: invalid mesh record metadata at operation %u\n", i);
                return false;
            }
            if (header->op_type == APIC_OP_MESH_REFIT) {
                if (rec->count != 0 || rec->data_region_id != -1 || rec->grad_region_id != -1) {
                    fprintf(stderr, "Warp APIC error: invalid mesh refit record at operation %u\n", i);
                    return false;
                }
                break;
            }
            uint64_t low_offset;
            uint64_t span_size;
            if ((rec->count > 0 && rec->data_region_id < 1)
                || !apic_compute_strided_span(
                    rec->count, rec->stride, sizeof(wp::vec3), rec->data_offset, &low_offset, &span_size
                )
                || (rec->grad_region_id >= 1
                    && !apic_compute_strided_span(
                        rec->count, rec->stride, sizeof(wp::vec3), rec->grad_offset, &low_offset, &span_size
                    ))) {
                fprintf(stderr, "Warp APIC error: invalid mesh array span at operation %u\n", i);
                return false;
            }
            break;
        }
        case APIC_OP_VOLUME_REBUILD: {
            if (header->total_size != sizeof(APICVolumeRebuildRecord)) {
                fprintf(stderr, "Warp APIC error: invalid volume rebuild record size at operation %u\n", i);
                return false;
            }
            const auto* rec = reinterpret_cast<const APICVolumeRebuildRecord*>(ptr);
            const bool has_bg_value = rec->kind == APIC_VOLUME_REBUILD_TILES;
            if (rec->volume_id == 0 || rec->num_points < 0 || rec->kind > APIC_VOLUME_REBUILD_ACTIVE_VOXELS
                || rec->points_in_world_space > 1 || rec->bg_value_size > sizeof(rec->bg_value)
                || (has_bg_value && rec->bg_value_size == 0) || (!has_bg_value && rec->bg_value_size != 0)
                || rec->bg_value_type[sizeof(rec->bg_value_type) - 1] != '\0') {
                fprintf(stderr, "Warp APIC error: invalid volume rebuild metadata at operation %u\n", i);
                return false;
            }
            if (rec->points_region_id == 0 || rec->points_region_id < -1 || rec->point_mask_region_id == 0
                || rec->point_mask_region_id < -1 || rec->status_region_id == 0 || rec->status_region_id < -1
                || (rec->num_points > 0 && rec->points_region_id < 1)) {
                fprintf(stderr, "Warp APIC error: invalid volume rebuild region id at operation %u\n", i);
                return false;
            }
            break;
        }
        case APIC_OP_VOLUME_GET_TILES:
        case APIC_OP_VOLUME_GET_VOXELS: {
            if (header->total_size != sizeof(APICVolumeGetCoordsRecord)) {
                fprintf(stderr, "Warp APIC error: invalid volume query record size at operation %u\n", i);
                return false;
            }
            const auto* rec = reinterpret_cast<const APICVolumeGetCoordsRecord*>(ptr);
            if (rec->volume_id == 0 || rec->out_region_id == 0 || rec->out_region_id < -1
                || (rec->out_region_id == -1 && rec->out_size != 0)) {
                fprintf(stderr, "Warp APIC error: invalid volume query metadata at operation %u\n", i);
                return false;
            }
            break;
        }
        case APIC_OP_HASH_GRID_UPDATE: {
            if (header->total_size != sizeof(APICHashGridUpdateRecord)) {
                fprintf(stderr, "Warp APIC error: invalid HashGrid update record size at operation %u\n", i);
                return false;
            }
            const auto* rec = reinterpret_cast<const APICHashGridUpdateRecord*>(ptr);
            if (rec->grid_id == 0 || !std::isfinite(rec->cell_width) || rec->cell_width <= 0.0 || rec->point_count < 0
                || rec->has_groups > 1 || rec->grid_type > wp::HASH_GRID_TYPE_FLOAT64) {
                fprintf(stderr, "Warp APIC error: invalid HashGrid update metadata at operation %u\n", i);
                return false;
            }

            uint64_t point_element_size;
            switch (rec->grid_type) {
            case wp::HASH_GRID_TYPE_FLOAT16:
                point_element_size = sizeof(wp::vec3h);
                break;
            case wp::HASH_GRID_TYPE_FLOAT32:
                point_element_size = sizeof(wp::vec3f);
                break;
            default:
                point_element_size = sizeof(wp::vec3d);
                break;
            }

            if (rec->points_region_id == 0 || rec->points_region_id < -1 || rec->groups_region_id == 0
                || rec->groups_region_id < -1) {
                fprintf(stderr, "Warp APIC error: invalid HashGrid update region id at operation %u\n", i);
                return false;
            }

            uint64_t low_offset;
            uint64_t span_size;
            if ((rec->point_count > 0 && rec->points_region_id < 1)
                || (rec->points_region_id == -1 && rec->points_offset != 0)
                || !apic_compute_strided_span(
                    rec->point_count, rec->points_stride, point_element_size, rec->points_offset, &low_offset,
                    &span_size
                )) {
                fprintf(stderr, "Warp APIC error: invalid HashGrid update points span at operation %u\n", i);
                return false;
            }

            if (!rec->has_groups) {
                if (rec->groups_region_id != -1 || rec->groups_offset != 0 || rec->groups_stride != 0) {
                    fprintf(stderr, "Warp APIC error: invalid HashGrid update groups sentinel at operation %u\n", i);
                    return false;
                }
            } else if (
                (rec->point_count > 0 && rec->groups_region_id < 1)
                || (rec->groups_region_id == -1 && rec->groups_offset != 0)
                || !apic_compute_strided_span(
                    rec->point_count, rec->groups_stride, sizeof(int32_t), rec->groups_offset, &low_offset, &span_size
                )
            ) {
                fprintf(stderr, "Warp APIC error: invalid HashGrid update groups span at operation %u\n", i);
                return false;
            }
            break;
        }
        case APIC_OP_IF:
        case APIC_OP_WHILE: {
            if (op_end < op_start + sizeof(APICCondRecord)) {
                fprintf(stderr, "Warp APIC error: cond record overflow at operation %u\n", i);
                return false;
            }
            const APICCondRecord* rec = reinterpret_cast<const APICCondRecord*>(ptr);
            if (sizeof(APICCondRecord) + (uint64_t)rec->branch_a_size + (uint64_t)rec->branch_b_size
                > header->total_size) {
                fprintf(stderr, "Warp APIC error: cond branch sizes overflow at operation %u\n", i);
                return false;
            }
            // Nested stream scans trust these counts, so an empty byte range
            // must also declare zero operations.
            if ((rec->branch_a_size == 0) != (rec->branch_a_op_count == 0)
                || (rec->branch_b_size == 0) != (rec->branch_b_op_count == 0)) {
                fprintf(stderr, "Warp APIC error: cond branch size/count mismatch at operation %u\n", i);
                return false;
            }
            const uint8_t* branch_a = op_start + sizeof(APICCondRecord);
            const uint8_t* branch_b = branch_a + rec->branch_a_size;
            // Recurse into the inner sub-streams.
            if (rec->branch_a_size > 0
                && !apic_validate_operation_stream(
                    branch_a, rec->branch_a_size, rec->branch_a_op_count, depth + 1, format_version, child_graph_count
                )) {
                fprintf(stderr, "Warp APIC error: branch_a invalid at operation %u\n", i);
                return false;
            }
            if (header->op_type == APIC_OP_WHILE && rec->branch_b_size != 0) {
                fprintf(stderr, "Warp APIC error: APIC_OP_WHILE with non-empty branch_b at operation %u\n", i);
                return false;
            }
            if (rec->branch_b_size > 0
                && !apic_validate_operation_stream(
                    branch_b, rec->branch_b_size, rec->branch_b_op_count, depth + 1, format_version, child_graph_count
                )) {
                fprintf(stderr, "Warp APIC error: branch_b invalid at operation %u\n", i);
                return false;
            }
            break;
        }
        case APIC_OP_CHILD_GRAPH: {
            // Only a live CPU capture has a child table to index; a loaded
            // stream passes child_graph_count == 0 and is rejected here.
            if (header->total_size != sizeof(APICChildGraphRecord)) {
                fprintf(stderr, "Warp APIC error: invalid child graph record size at operation %u\n", i);
                return false;
            }
            const APICChildGraphRecord* rec = reinterpret_cast<const APICChildGraphRecord*>(ptr);
            if (rec->child_index >= child_graph_count) {
                fprintf(
                    stderr, "Warp APIC error: child graph index %u out of range at operation %u\n", rec->child_index, i
                );
                return false;
            }
            break;
        }
        default:
            fprintf(stderr, "Warp APIC error: unknown op type %u at operation %u\n", unsigned(header->op_type), i);
            return false;
        }

        ptr = op_end;
    }

    if (ptr != end) {
        fprintf(stderr, "Warp APIC warning: %td trailing bytes in operation stream\n", end - ptr);
    }

    return true;
}

// Human-facing name and handle kind for an op that replays by re-invoking a
// host function on a process-local handle (BVH and mesh updates). Such a stream
// cannot cross a save/load boundary; naming the op makes the rejection
// actionable. Returns false for any other op.
static bool apic_live_only_op_name(uint32_t op_type, const char** op_name, const char** handle_kind)
{
    switch (op_type) {
    case APIC_OP_BVH_REFIT:
        *op_name = "wp.Bvh.refit()";
        *handle_kind = "BVH";
        return true;
    case APIC_OP_BVH_REBUILD:
        *op_name = "wp.Bvh.rebuild()";
        *handle_kind = "BVH";
        return true;
    case APIC_OP_MESH_REFIT:
        *op_name = "wp.Mesh.refit()";
        *handle_kind = "mesh";
        return true;
    case APIC_OP_MESH_SET_POINTS:
        *op_name = "wp.Mesh.points assignment";
        *handle_kind = "mesh";
        return true;
    case APIC_OP_MESH_SET_VELOCITIES:
        *op_name = "wp.Mesh.velocities assignment";
        *handle_kind = "mesh";
        return true;
    case APIC_OP_VOLUME_REBUILD:
        *op_name = "wp.Volume.rebuild()";
        *handle_kind = "volume";
        return true;
    case APIC_OP_VOLUME_GET_TILES:
        *op_name = "wp.Volume.get_tiles()";
        *handle_kind = "volume";
        return true;
    case APIC_OP_VOLUME_GET_VOXELS:
        *op_name = "wp.Volume.get_voxels()";
        *handle_kind = "volume";
        return true;
    default:
        return false;
    }
}

// Returns the op_type of the first operation in `data` that `matches` accepts, or 0 if there
// is none. Recurses into capture_if / capture_while branch bodies. Callers validate the stream
// first, so record sizes and nested operation counts are trusted here.
static uint32_t apic_stream_first_op(const uint8_t* data, uint32_t operation_count, bool (*matches)(uint32_t op_type))
{
    const uint8_t* ptr = data;
    for (uint32_t i = 0; i < operation_count; ++i) {
        const auto* header = reinterpret_cast<const APICOpHeader*>(ptr);
        if (matches(header->op_type))
            return header->op_type;
        if (header->op_type == APIC_OP_IF || header->op_type == APIC_OP_WHILE) {
            const auto* rec = reinterpret_cast<const APICCondRecord*>(ptr);
            const uint8_t* branch_a = ptr + sizeof(APICCondRecord);
            const uint8_t* branch_b = branch_a + rec->branch_a_size;
            if (uint32_t op = apic_stream_first_op(branch_a, rec->branch_a_op_count, matches))
                return op;
            if (uint32_t op = apic_stream_first_op(branch_b, rec->branch_b_op_count, matches))
                return op;
        }
        ptr += header->total_size;
    }
    return 0;
}

static bool apic_op_is_nonserializable(uint32_t op_type)
{
    switch (op_type) {
    case APIC_OP_BVH_REFIT:
    case APIC_OP_BVH_REBUILD:
    case APIC_OP_HASH_GRID_UPDATE:
    case APIC_OP_CHILD_GRAPH:
    case APIC_OP_MESH_REFIT:
    case APIC_OP_MESH_SET_POINTS:
    case APIC_OP_MESH_SET_VELOCITIES:
    case APIC_OP_VOLUME_REBUILD:
    case APIC_OP_VOLUME_GET_TILES:
    case APIC_OP_VOLUME_GET_VOXELS:
    case APIC_OP_ARRAY_COPY:
        return true;
    default:
        return false;
    }
}

static bool apic_op_is_mesh_array_assignment(uint32_t op_type)
{
    return op_type == APIC_OP_MESH_SET_POINTS || op_type == APIC_OP_MESH_SET_VELOCITIES;
}

// Returns the op_type of the first operation in `data` whose replay depends on a
// process-local handle -- BVH refit/rebuild (a live BVH pointer), a HashGrid
// update (a live grid_id), or a child graph (a live APICState) -- or that saving
// does not support yet, such as a non-contiguous array copy, or 0 if the stream
// is fully serializable. Deriving non-serializability from the finalized stream,
// rather than from a flag set eagerly when an op is recorded, means an op that a
// branch body discards when it unwinds no longer blocks a later save.
static uint32_t apic_stream_first_nonserializable_op(const uint8_t* data, uint32_t operation_count)
{
    return apic_stream_first_op(data, operation_count, apic_op_is_nonserializable);
}

// ============================================================================
// CPU Graph Replay
// ============================================================================

// Pack the param array `bindings` into `args_buf` by copying each binding's
// value blob from `value_data + value_offset` and patching the pointer fields
// it contains via the per-binding relocation slice. Caller pre-allocates
// `args_buf` to the size returned by apic_args_buf_size. Returns false (and
// emits a diagnostic) if a DATA_PTR relocation cannot be resolved, so the
// caller can abort replay rather than launching with a NULL pointer arg.
//
// `relocs` points at the slice of the per-launch reloc table corresponding
// to this binding group (forward or adjoint). Within the loop the cursor
// advances by `binding->num_relocs` per binding.
//
// `resolve_ptr(region_id, region_offset, access_size) -> void*` resolves
// DATA_PTR relocations to a live host (or device) pointer. `access_size` is
// the number of bytes the caller will read/write at the resolved pointer;
// pass 0 for "pointer-only" use (e.g. capturing the .data field of an
// array_t — the kernel handles element-level access). `remap_handle(uint64)
// -> uint64` translates HANDLE relocations through the load-time handle
// remap table (identity for live recording, real lookup for loaded graphs).
template <typename ResolvePtrFn, typename RemapHandleFn>
static bool apic_pack_args_buf(
    uint8_t* args_buf,
    size_t args_buf_size,
    const APICLaunchParamRecord* bindings,
    uint16_t num_bindings,
    const uint8_t* value_data,
    const APICLaunchPtrLocation* relocs,
    ResolvePtrFn resolve_ptr,
    RemapHandleFn remap_handle
)
{
    memset(args_buf, 0, args_buf_size);
    size_t args_offset = 0;
    const APICLaunchPtrLocation* reloc_cursor = relocs;
    for (uint16_t j = 0; j < num_bindings; j++) {
        const APICLaunchParamRecord* binding = &bindings[j];
        size_t align = binding->value_align > 0 ? static_cast<size_t>(binding->value_align) : alignof(void*);
        args_offset = (args_offset + align - 1) & ~(align - 1);

        // Copy the captured value bytes verbatim.
        memcpy(args_buf + args_offset, value_data + binding->value_offset, binding->value_size);

        // Patch pointer fields inside the blob.
        for (uint16_t r = 0; r < binding->num_relocs; r++) {
            const APICLaunchPtrLocation* reloc = &reloc_cursor[r];
            uint64_t patched = 0;
            switch (reloc->kind) {
            case APIC_RELOC_DATA_PTR: {
                // Pass access_size=0: we only need the pointer value to drop
                // into the value blob; the kernel's element access is bounded
                // by the captured array shape/strides, not by this resolver.
                void* resolved = resolve_ptr(reloc->region_id, reloc->region_offset, 0);
                if (!resolved) {
                    fprintf(
                        stderr,
                        "Warp APIC error: unresolved DATA_PTR relocation (region=%d offset=%llu) at param %u reloc "
                        "%u\n",
                        reloc->region_id, static_cast<unsigned long long>(reloc->region_offset), j, r
                    );
                    return false;
                }
                patched = reinterpret_cast<uint64_t>(resolved);
                break;
            }
            case APIC_RELOC_HANDLE:
                patched = remap_handle(reloc->region_offset);
                break;
            case APIC_RELOC_NULL:
                patched = 0;
                break;
            }
            memcpy(args_buf + args_offset + reloc->value_byte_offset, &patched, sizeof(uint64_t));
        }
        reloc_cursor += binding->num_relocs;
        args_offset += binding->value_size;
    }
    // Catches divergence between apic_args_buf_size (used to size args_buf)
    // and the alignment / sizing rules in the loop above.
    assert(args_offset <= args_buf_size);
    return true;
}

static size_t apic_args_buf_size(const APICLaunchParamRecord* bindings, uint16_t num_bindings)
{
    size_t total = 0;
    for (uint16_t j = 0; j < num_bindings; j++) {
        const APICLaunchParamRecord* binding = &bindings[j];
        size_t align = binding->value_align > 0 ? static_cast<size_t>(binding->value_align) : alignof(void*);
        total = (total + align - 1) & ~(align - 1);
        total += binding->value_size;
    }
    return total;
}

template <typename VecType>
static void apic_execute_hash_grid_update(const APICHashGridUpdateRecord* rec, void* points_data, void* groups_data)
{
    // Recreate transient descriptors around replay-resolved data because the
    // captured array descriptors contain process-local pointers.
    wp::array_t<VecType> points = {};
    points.data = static_cast<VecType*>(points_data);
    points.ndim = 1;
    points.shape[0] = rec->point_count;
    points.strides[0] = rec->points_stride;

    wp::array_t<int> groups = {};
    groups.data = static_cast<int*>(groups_data);
    groups.ndim = 1;
    groups.shape[0] = rec->point_count;
    groups.strides[0] = rec->groups_stride;

    wp_hash_grid_update_host(
        rec->grid_id, rec->grid_type, rec->cell_width, &points, rec->has_groups ? &groups : nullptr
    );
}

// Check that a BSR matrix's replay-time rows are disjoint and lie within its
// first ``nnz_upper_bound`` block slots: offsets start at 0 or more, never
// decrease, and end at most at ``nnz_upper_bound``, and each row count fits its
// row's capacity. Compression indexes columns and values through these arrays,
// and compact compression packs every active block from slot 0, so the
// recorded region spans alone can't bound its accesses.
static bool
apic_check_bsr_rows(const int32_t* offsets, const int32_t* row_counts, int32_t row_count, int32_t nnz_upper_bound)
{
    if (offsets[0] < 0 || offsets[row_count] > nnz_upper_bound)
        return false;
    for (int32_t row = 0; row < row_count; ++row) {
        const int64_t capacity = static_cast<int64_t>(offsets[row + 1]) - offsets[row];
        if (capacity < 0)
            return false;
        if (row_counts && (row_counts[row] < 0 || row_counts[row] > capacity))
            return false;
    }
    return true;
}

// Walk an APIC byte stream and execute CPU operations. Assumes the stream
// has already passed apic_validate_operation_stream — no per-op bounds
// checks are performed here.
// resolve_ptr:   (int32_t region_id, uint64_t offset) -> void*
// remap_handle:  (uint64_t old_id) -> uint64_t (identity for live recording,
//                                                load-time remap for loaded graphs)
// find_kernel:   (const std::string& key, uint8_t is_forward) -> void*
// replay_child:  (uint32_t child_index) -> bool, replays an APIC_OP_CHILD_GRAPH
//                target (live CPU captures only; validation rejects the op elsewhere)
template <typename ResolvePtrFn, typename RemapHandleFn, typename FindKernelFn, typename ReplayChildFn>
static bool apic_cpu_replay_stream(
    const uint8_t* stream_data,
    size_t stream_size,
    uint32_t operation_count,
    ResolvePtrFn resolve_ptr,
    RemapHandleFn remap_handle,
    FindKernelFn find_kernel,
    ReplayChildFn replay_child
)
{
    // Capture and load validate the stream before replay; no per-op bounds
    // checks are needed here.
    const uint8_t* ptr = stream_data;

    // Grow-only heap scratch reused across all kernel-launch ops in this stream,
    // replacing per-op malloc/free of the args buffers. Heap-backed (not stack)
    // to keep the stack shallow for the kernel's own tile storage; reused to
    // avoid per-launch allocator churn on launch-dense graphs (e.g. diffsim_bear
    // replays ~10^5 launches per iteration).
    std::vector<uint8_t> fwd_scratch;
    std::vector<uint8_t> adj_scratch;

    for (uint32_t i = 0; i < operation_count; i++) {
        const APICOpHeader* header = reinterpret_cast<const APICOpHeader*>(ptr);

        switch (header->op_type) {
        case APIC_OP_KERNEL_LAUNCH: {
            const APICLaunchRecord* rec = reinterpret_cast<const APICLaunchRecord*>(ptr);
            const uint8_t* var_data = ptr + sizeof(APICLaunchRecord);
            std::string key_str(reinterpret_cast<const char*>(var_data), rec->kernel_key_len);
            // The module hash recorded alongside the key disambiguates same-key
            // kernels compiled into distinct modules (see apic_kernel_map_key).
            std::string module_hash_str(
                reinterpret_cast<const char*>(var_data + rec->kernel_key_len), rec->module_hash_len
            );

            const uint16_t adj_count = rec->is_forward ? 0u : rec->num_params;
            const APICLaunchParamRecord* fwd_bindings
                = reinterpret_cast<const APICLaunchParamRecord*>(var_data + rec->kernel_key_len + rec->module_hash_len);
            const APICLaunchParamRecord* adj_bindings = reinterpret_cast<const APICLaunchParamRecord*>(
                reinterpret_cast<const uint8_t*>(fwd_bindings) + rec->num_params * sizeof(APICLaunchParamRecord)
            );
            const APICLaunchPtrLocation* relocs = reinterpret_cast<const APICLaunchPtrLocation*>(
                reinterpret_cast<const uint8_t*>(adj_bindings) + adj_count * sizeof(APICLaunchParamRecord)
            );
            const uint8_t* value_data
                = reinterpret_cast<const uint8_t*>(relocs) + rec->num_relocs * sizeof(APICLaunchPtrLocation);

            // Sum forward num_relocs so the adjoint pack call can start its
            // reloc cursor in the right place. The validator guarantees
            // fwd_relocs + adj_relocs == rec->num_relocs.
            uint32_t fwd_reloc_count = 0;
            for (uint16_t j = 0; j < rec->num_params; j++)
                fwd_reloc_count += fwd_bindings[j].num_relocs;

            void* func = find_kernel(key_str, module_hash_str, rec->is_forward);
            if (!func) {
                fprintf(stderr, "Warp APIC error: CPU kernel not found: %s\n", key_str.c_str());
                return false;
            }

            // Build launch_bounds_t<N> with the per-N layout expected by the
            // generated kernel entry point.
            int ndim = rec->ndim;
            if (ndim < 1)
                ndim = 1;
            if (ndim > APIC_LAUNCH_MAX_DIMS)
                ndim = APIC_LAUNCH_MAX_DIMS;

            size_t size_offset = apic_detail::launch_bounds_size_offset(ndim);
            size_t coord_mult_offset = apic_detail::launch_bounds_coord_mult_offset(ndim);
            size_t bounds_size = apic_detail::launch_bounds_storage_size(ndim);

            constexpr size_t bounds_capacity = apic_detail::launch_bounds_storage_size(APIC_LAUNCH_MAX_DIMS);
            alignas(wp::launch_bounds_t<APIC_LAUNCH_MAX_DIMS>) uint8_t bounds_buf[bounds_capacity];
            memset(bounds_buf, 0, bounds_size);
            uint64_t shape_size = 1;
            for (int d = 0; d < ndim; d++)
                reinterpret_cast<uint32_t*>(bounds_buf)[d] = rec->shape[d];
            for (int d = 0; d < ndim; d++)
                shape_size *= static_cast<uint64_t>(rec->shape[d]);
            *reinterpret_cast<size_t*>(bounds_buf + size_offset) = rec->size;
            size_t coord_mult = 1;
            if (shape_size > 0 && rec->size > shape_size) {
                uint64_t mult = rec->size / shape_size;
                coord_mult = static_cast<size_t>(mult);
            }
            *reinterpret_cast<size_t*>(bounds_buf + coord_mult_offset) = coord_mult;

            // Build forward args buffer in the reused heap scratch (grow-only).
            // Heap-backed (not stack) to keep the stack shallow before calling
            // into the kernel — the kernel itself may allocate a 256 KB
            // tile_shared_storage_t on its own stack frame.
            size_t fwd_total = apic_args_buf_size(fwd_bindings, rec->num_params);
            size_t fwd_need = fwd_total > 0 ? fwd_total : size_t(1);
            if (fwd_scratch.size() < fwd_need)
                fwd_scratch.resize(fwd_need);
            uint8_t* fwd_buf = fwd_scratch.data();
            if (!apic_pack_args_buf(
                    fwd_buf, fwd_total, fwd_bindings, rec->num_params, value_data, relocs, resolve_ptr, remap_handle
                )) {
                fprintf(stderr, "Warp APIC error: forward arg packing failed at operation %u\n", i);
                return false;
            }

            // Build adjoint args buffer when this is a backward kernel.
            // wp_cpu_launch_kernel selects the backward ABI by adj_args != nullptr,
            // so a zero-param backward kernel still needs a (1-byte sentinel) adj_buf.
            size_t adj_total = 0;
            uint8_t* adj_buf = nullptr;
            if (!rec->is_forward) {
                adj_total = apic_args_buf_size(adj_bindings, adj_count);
                size_t adj_need = adj_total > 0 ? adj_total : size_t(1);
                if (adj_scratch.size() < adj_need)
                    adj_scratch.resize(adj_need);
                adj_buf = adj_scratch.data();
                if (adj_total > 0
                    && !apic_pack_args_buf(
                        adj_buf, adj_total, adj_bindings, adj_count, value_data, relocs + fwd_reloc_count, resolve_ptr,
                        remap_handle
                    )) {
                    fprintf(stderr, "Warp APIC error: adjoint arg packing failed at operation %u\n", i);
                    return false;
                }
            }

            // Replay via the same wp_cpu_launch_kernel that captured this op.
            // apic_info=nullptr is safe: g_apic_state is null during replay, so
            // the recording branch in wp_cpu_launch_kernel is a no-op and the
            // execute branch fires.
            wp_take_cpu_block_error();
            wp_cpu_launch_kernel(func, bounds_buf, fwd_buf, adj_buf, /*apic_info=*/nullptr);
            if (const char* block_error = wp_take_cpu_block_error()) {
                wp::set_error_string("%s", block_error);
                return false;
            }
            break;
        }

        case APIC_OP_MEMCPY_D2D: {
            const APICMemcpyD2DRecord* rec = reinterpret_cast<const APICMemcpyD2DRecord*>(ptr);
            void* dst = resolve_ptr(rec->dst_region_id, rec->dst_offset, rec->size);
            const void* src = resolve_ptr(rec->src_region_id, rec->src_offset, rec->size);
            if (!dst || !src) {
                fprintf(stderr, "Warp APIC error: memcpy pointer resolution failed at operation %u\n", i);
                return false;
            }
            // "D2D" on CPU is host-to-host — replay via wp_memcpy_h2h.
            if (!wp_memcpy_h2h(dst, const_cast<void*>(src), rec->size))
                return false;
            break;
        }

        case APIC_OP_MEMSET: {
            const APICMemsetRecord* rec = reinterpret_cast<const APICMemsetRecord*>(ptr);
            void* dst = resolve_ptr(rec->region_id, rec->offset, rec->size);
            if (!dst) {
                fprintf(stderr, "Warp APIC error: memset pointer resolution failed at operation %u\n", i);
                return false;
            }
            if (!wp_memset_host(dst, rec->value, rec->size))
                return false;
            break;
        }

        case APIC_OP_MEMTILE: {
            const APICMemtileRecord* rec = reinterpret_cast<const APICMemtileRecord*>(ptr);
            const void* value = ptr + sizeof(APICMemtileRecord);
            uint64_t total_bytes;
            if (!apic_mul_check(rec->count, rec->srcsize, &total_bytes)) {
                fprintf(stderr, "Warp APIC error: memtile span overflow at operation %u\n", i);
                return false;
            }
            void* dst = resolve_ptr(rec->region_id, rec->offset, total_bytes);
            if (!dst) {
                fprintf(stderr, "Warp APIC error: memtile pointer resolution failed at operation %u\n", i);
                return false;
            }
            // g_apic_state is null during replay, so this call executes
            // the actual memtile instead of re-recording it.
            wp_memtile_host(dst, value, rec->srcsize, rec->count);
            break;
        }

        case APIC_OP_ARRAY_FILL: {
            const APICArrayFillRecord* rec = reinterpret_cast<const APICArrayFillRecord*>(ptr);
            wp::indexedarray_t<void> ia;
            if (!apic_array_fill_descriptor(*rec, resolve_ptr, &ia)) {
                wp::set_error_string("Warp APIC error: array fill pointer resolution failed at operation %u", i);
                return false;
            }
            // g_apic_state is null during replay, so this call executes
            // the fill instead of re-recording it.
            wp_array_fill_host(
                &ia, wp::ARRAY_TYPE_INDEXED, ptr + sizeof(APICArrayFillRecord), static_cast<int>(rec->value_size)
            );
            break;
        }

        case APIC_OP_ARRAY_COPY: {
            const APICArrayCopyRecord* rec = reinterpret_cast<const APICArrayCopyRecord*>(ptr);
            // Resolve both operands before the copy writes anything.
            wp::indexedarray_t<void> dst;
            wp::indexedarray_t<void> src;
            if (!apic_array_layout_descriptor(rec->dst, rec->elem_size, resolve_ptr, &dst)
                || !apic_array_layout_descriptor(rec->src, rec->elem_size, resolve_ptr, &src)) {
                wp::set_error_string("Warp APIC error: array copy pointer resolution failed at operation %u", i);
                return false;
            }
            // g_apic_state is null during replay, so this call executes
            // the copy instead of re-recording it.
            if (!wp_array_copy_host(
                    &dst, &src, wp::ARRAY_TYPE_INDEXED, wp::ARRAY_TYPE_INDEXED, static_cast<int>(rec->elem_size)
                )) {
                wp::set_error_string("Warp APIC error: array copy failed at operation %u", i);
                return false;
            }
            break;
        }

        case APIC_OP_ALLOC:
            break;

        case APIC_OP_SCAN: {
            const APICScanRecord* rec = reinterpret_cast<const APICScanRecord*>(ptr);
            size_t scalar_size = apic_type_size(rec->dtype);
            size_t src_bytes = apic_strided_access_bytes(rec->length, rec->in_stride, rec->type_len, scalar_size);
            size_t dst_bytes = apic_strided_access_bytes(rec->length, rec->out_stride, rec->type_len, scalar_size);
            void* dst = resolve_ptr(rec->dst_region_id, rec->dst_offset, dst_bytes);
            const void* src = resolve_ptr(rec->src_region_id, rec->src_offset, src_bytes);
            if (!dst || !src) {
                fprintf(stderr, "Warp APIC error: scan pointer resolution failed at operation %u\n", i);
                return false;
            }
            // g_apic_state is null during replay, so these calls execute
            // (not record). Same entry points the user-facing
            // wp.utils.array_scan() dispatches to.
            if (rec->dtype == APIC_TYPE_INT32) {
                wp_array_scan_int_host(
                    reinterpret_cast<uint64_t>(src), reinterpret_cast<uint64_t>(dst), static_cast<int>(rec->length),
                    rec->in_stride, rec->out_stride, rec->type_len, rec->inclusive != 0
                );
            } else if (rec->dtype == APIC_TYPE_INT64) {
                wp_array_scan_int64_host(
                    reinterpret_cast<uint64_t>(src), reinterpret_cast<uint64_t>(dst), static_cast<int>(rec->length),
                    rec->in_stride, rec->out_stride, rec->type_len, rec->inclusive != 0
                );
            } else if (rec->dtype == APIC_TYPE_FLOAT32) {
                wp_array_scan_float_host(
                    reinterpret_cast<uint64_t>(src), reinterpret_cast<uint64_t>(dst), static_cast<int>(rec->length),
                    rec->in_stride, rec->out_stride, rec->type_len, rec->inclusive != 0
                );
            } else {
                wp_array_scan_double_host(
                    reinterpret_cast<uint64_t>(src), reinterpret_cast<uint64_t>(dst), static_cast<int>(rec->length),
                    rec->in_stride, rec->out_stride, rec->type_len, rec->inclusive != 0
                );
            }
            break;
        }

        case APIC_OP_REDUCTION: {
            const APICReductionRecord* rec = reinterpret_cast<const APICReductionRecord*>(ptr);
            size_t scalar_size = apic_type_size(rec->dtype);
            size_t input_a_bytes
                = apic_reduction_input_bytes(rec->count, rec->input_a_stride, rec->type_len, scalar_size);
            bool is_inner = apic_is_inner_reduction(rec->kind, rec->dtype);
            size_t input_b_bytes = is_inner
                ? apic_reduction_input_bytes(rec->count, rec->input_b_stride, rec->type_len, scalar_size)
                : 0;
            size_t output_bytes
                = rec->kind == APIC_REDUCTION_SUM ? static_cast<size_t>(rec->type_len) * scalar_size : scalar_size;

            const void* input_a = resolve_ptr(rec->input_a_region_id, rec->input_a_offset, input_a_bytes);
            const void* input_b
                = is_inner ? resolve_ptr(rec->input_b_region_id, rec->input_b_offset, input_b_bytes) : nullptr;
            void* output = resolve_ptr(rec->output_region_id, rec->output_offset, output_bytes);
            if (!input_a || !output || (is_inner && !input_b)) {
                fprintf(stderr, "Warp APIC error: reduction pointer resolution failed at operation %u\n", i);
                return false;
            }

            if (rec->kind == APIC_REDUCTION_SUM) {
                if (rec->dtype == APIC_TYPE_FLOAT32)
                    wp_array_sum_float_host(
                        reinterpret_cast<uint64_t>(input_a), reinterpret_cast<uint64_t>(output),
                        static_cast<int>(rec->count), rec->input_a_stride, rec->type_len
                    );
                else
                    wp_array_sum_double_host(
                        reinterpret_cast<uint64_t>(input_a), reinterpret_cast<uint64_t>(output),
                        static_cast<int>(rec->count), rec->input_a_stride, rec->type_len
                    );
            } else if (rec->kind == APIC_REDUCTION_INNER_ACCUM_DOUBLE) {
                wp_array_inner_float_accum_double_host(
                    reinterpret_cast<uint64_t>(input_a), reinterpret_cast<uint64_t>(input_b),
                    reinterpret_cast<uint64_t>(output), static_cast<int>(rec->count), rec->input_a_stride,
                    rec->input_b_stride, rec->type_len
                );
            } else {
                if (rec->dtype == APIC_TYPE_FLOAT32)
                    wp_array_inner_float_host(
                        reinterpret_cast<uint64_t>(input_a), reinterpret_cast<uint64_t>(input_b),
                        reinterpret_cast<uint64_t>(output), static_cast<int>(rec->count), rec->input_a_stride,
                        rec->input_b_stride, rec->type_len
                    );
                else
                    wp_array_inner_double_host(
                        reinterpret_cast<uint64_t>(input_a), reinterpret_cast<uint64_t>(input_b),
                        reinterpret_cast<uint64_t>(output), static_cast<int>(rec->count), rec->input_a_stride,
                        rec->input_b_stride, rec->type_len
                    );
            }
            break;
        }

        case APIC_OP_SEGMENTED_SORT: {
            const APICSegmentedSortRecord* rec = reinterpret_cast<const APICSegmentedSortRecord*>(ptr);
            size_t key_size = (rec->dtype == APIC_TYPE_INT32 ? sizeof(int32_t) : sizeof(float));
            // keys/values buffers span 2*count elements (sort scratch).
            size_t keys_bytes = static_cast<size_t>(2) * rec->count * key_size;
            size_t values_bytes = static_cast<size_t>(2) * rec->count * sizeof(int32_t);
            // Inferred-end captures alias segment_end one int32 past segment_start.
            // Explicit views can share a region too, so region identity alone is
            // insufficient to determine the required start span.
            bool segments_inferred_end = rec->segstart_region_id == rec->segend_region_id
                && rec->segend_offset >= rec->segstart_offset
                && rec->segend_offset - rec->segstart_offset == sizeof(int32_t);
            size_t segstart_bytes
                = (static_cast<size_t>(rec->num_segments) + (segments_inferred_end ? 1 : 0)) * sizeof(int32_t);
            size_t segend_bytes = static_cast<size_t>(rec->num_segments) * sizeof(int32_t);
            void* keys = resolve_ptr(rec->keys_region_id, rec->keys_offset, keys_bytes);
            void* values = resolve_ptr(rec->values_region_id, rec->values_offset, values_bytes);
            void* segstart = resolve_ptr(rec->segstart_region_id, rec->segstart_offset, segstart_bytes);
            void* segend = resolve_ptr(rec->segend_region_id, rec->segend_offset, segend_bytes);
            if (!keys || !values || !segstart || !segend) {
                fprintf(stderr, "Warp APIC error: segmented-sort pointer resolution failed at operation %u\n", i);
                return false;
            }
            // g_apic_state is null during replay, so these calls execute the
            // real sort instead of re-recording. Same entry points the
            // user-facing wp.utils.segmented_sort_pairs() dispatches to.
            bool success;
            if (rec->dtype == APIC_TYPE_INT32) {
                success = wp_segmented_sort_pairs_int_host(
                    reinterpret_cast<uint64_t>(keys), reinterpret_cast<uint64_t>(values), static_cast<int>(rec->count),
                    reinterpret_cast<uint64_t>(segstart), reinterpret_cast<uint64_t>(segend),
                    static_cast<int>(rec->num_segments)
                );
            } else {
                success = wp_segmented_sort_pairs_float_host(
                    reinterpret_cast<uint64_t>(keys), reinterpret_cast<uint64_t>(values), static_cast<int>(rec->count),
                    reinterpret_cast<uint64_t>(segstart), reinterpret_cast<uint64_t>(segend),
                    static_cast<int>(rec->num_segments)
                );
            }
            if (!success)
                return false;
            break;
        }

        case APIC_OP_RADIX_SORT: {
            const APICRadixSortRecord* rec = reinterpret_cast<const APICRadixSortRecord*>(ptr);
            size_t key_size = apic_type_size(rec->dtype);
            size_t keys_bytes = static_cast<size_t>(2) * rec->count * key_size;
            size_t values_bytes = static_cast<size_t>(2) * rec->count * static_cast<size_t>(rec->value_size);
            void* keys = resolve_ptr(rec->keys_region_id, rec->keys_offset, keys_bytes);
            void* values = resolve_ptr(rec->values_region_id, rec->values_offset, values_bytes);
            if (!keys || !values) {
                fprintf(stderr, "Warp APIC error: radix-sort pointer resolution failed at operation %u\n", i);
                return false;
            }
            // g_apic_state is null during replay, so these calls execute the
            // real sort. Same entry points wp.utils.radix_sort_pairs() uses.
            if (rec->dtype == APIC_TYPE_INT32) {
                wp_radix_sort_pairs_int_host(
                    reinterpret_cast<uint64_t>(keys), reinterpret_cast<uint64_t>(values), static_cast<int>(rec->count),
                    rec->begin_bit, rec->end_bit, rec->value_size
                );
            } else if (rec->dtype == APIC_TYPE_UINT32) {
                wp_radix_sort_pairs_uint_host(
                    reinterpret_cast<uint64_t>(keys), reinterpret_cast<uint64_t>(values), static_cast<int>(rec->count),
                    rec->begin_bit, rec->end_bit, rec->value_size
                );
            } else if (rec->dtype == APIC_TYPE_INT64) {
                wp_radix_sort_pairs_int64_host(
                    reinterpret_cast<uint64_t>(keys), reinterpret_cast<uint64_t>(values), static_cast<int>(rec->count),
                    rec->begin_bit, rec->end_bit, rec->value_size
                );
            } else if (rec->dtype == APIC_TYPE_UINT64) {
                wp_radix_sort_pairs_uint64_host(
                    reinterpret_cast<uint64_t>(keys), reinterpret_cast<uint64_t>(values), static_cast<int>(rec->count),
                    rec->begin_bit, rec->end_bit, rec->value_size
                );
            } else if (rec->dtype == APIC_TYPE_FLOAT32) {
                wp_radix_sort_pairs_float_host(
                    reinterpret_cast<uint64_t>(keys), reinterpret_cast<uint64_t>(values), static_cast<int>(rec->count),
                    rec->begin_bit, rec->end_bit, rec->value_size
                );
            } else {
                wp_radix_sort_pairs_double_host(
                    reinterpret_cast<uint64_t>(keys), reinterpret_cast<uint64_t>(values), static_cast<int>(rec->count),
                    rec->begin_bit, rec->end_bit, rec->value_size
                );
            }
            break;
        }

        case APIC_OP_RUNLENGTH_ENCODE: {
            const APICRunlengthEncodeRecord* rec = reinterpret_cast<const APICRunlengthEncodeRecord*>(ptr);
            size_t n = rec->value_count;
            size_t in_bytes = n * sizeof(int32_t);
            void* values = resolve_ptr(rec->values_region_id, rec->values_offset, in_bytes);
            // run_values / run_lengths hold up to value_count entries.
            void* run_values = resolve_ptr(rec->run_values_region_id, rec->run_values_offset, in_bytes);
            void* run_lengths = resolve_ptr(rec->run_lengths_region_id, rec->run_lengths_offset, in_bytes);
            void* run_count = resolve_ptr(rec->run_count_region_id, rec->run_count_offset, sizeof(int32_t));
            if (!values || !run_values || !run_lengths || !run_count) {
                fprintf(stderr, "Warp APIC error: runlength-encode pointer resolution failed at operation %u\n", i);
                return false;
            }
            // g_apic_state is null during replay, so this executes the real
            // encode. Same entry point wp.utils.runlength_encode() uses.
            wp_runlength_encode_int_host(
                reinterpret_cast<uint64_t>(values), reinterpret_cast<uint64_t>(run_values),
                reinterpret_cast<uint64_t>(run_lengths), reinterpret_cast<uint64_t>(run_count),
                static_cast<int>(rec->value_count)
            );
            break;
        }

        case APIC_OP_BSR_FROM_TRIPLETS: {
            const APICBsrFromTripletsRecord* rec = reinterpret_cast<const APICBsrFromTripletsRecord*>(ptr);
            size_t nnz = static_cast<size_t>(rec->nnz_upper_bound);
            size_t int_bytes = nnz * sizeof(int32_t);
            size_t rowp1_bytes = (static_cast<size_t>(rec->row_count) + 1) * sizeof(int32_t);
            size_t values_bytes
                = nnz * static_cast<size_t>(rec->block_size) * static_cast<size_t>(rec->scalar_size_in_bytes);

            void* tpl_nnz = rec->tpl_nnz_region_id >= 0
                ? resolve_ptr(rec->tpl_nnz_region_id, rec->tpl_nnz_offset, sizeof(int32_t))
                : nullptr;
            void* tpl_rows = resolve_ptr(rec->tpl_rows_region_id, rec->tpl_rows_offset, int_bytes);
            void* tpl_columns = resolve_ptr(rec->tpl_columns_region_id, rec->tpl_columns_offset, int_bytes);
            void* tpl_values = rec->tpl_values_region_id >= 0
                ? resolve_ptr(rec->tpl_values_region_id, rec->tpl_values_offset, values_bytes)
                : nullptr;
            void* summed_block_offsets
                = resolve_ptr(rec->summed_block_offsets_region_id, rec->summed_block_offsets_offset, int_bytes);
            void* summed_block_indices
                = resolve_ptr(rec->summed_block_indices_region_id, rec->summed_block_indices_offset, int_bytes);
            void* bsr_offsets = resolve_ptr(rec->bsr_offsets_region_id, rec->bsr_offsets_offset, rowp1_bytes);
            void* bsr_row_counts = rec->bsr_row_counts_region_id >= 0
                ? resolve_ptr(
                      rec->bsr_row_counts_region_id, rec->bsr_row_counts_offset,
                      static_cast<size_t>(rec->row_count) * sizeof(int32_t)
                  )
                : nullptr;
            size_t bsr_columns_bytes = int_bytes;
            if (bsr_offsets && rec->masked_topology != 0)
                bsr_columns_bytes = std::max(
                    bsr_columns_bytes,
                    static_cast<size_t>(reinterpret_cast<const int*>(bsr_offsets)[rec->row_count]) * sizeof(int32_t)
                );
            void* bsr_columns = resolve_ptr(rec->bsr_columns_region_id, rec->bsr_columns_offset, bsr_columns_bytes);
            if (!tpl_rows || !tpl_columns || !summed_block_offsets || !summed_block_indices || !bsr_offsets
                || !bsr_columns || (rec->tpl_nnz_region_id >= 0 && !tpl_nnz)
                || (rec->tpl_values_region_id >= 0 && !tpl_values)
                || (rec->bsr_row_counts_region_id >= 0 && !bsr_row_counts)) {
                fprintf(stderr, "Warp APIC error: bsr-from-triplets pointer resolution failed at operation %u\n", i);
                return false;
            }
            // g_apic_state is null during replay, so this executes the real
            // topology build. Same entry point wp.sparse.bsr_set_from_triplets uses.
            wp_bsr_matrix_from_triplets_host(
                rec->block_size, rec->scalar_size_in_bytes, rec->row_count, rec->col_count, rec->nnz_upper_bound,
                reinterpret_cast<const int*>(tpl_nnz), reinterpret_cast<const int*>(tpl_rows),
                reinterpret_cast<const int*>(tpl_columns), tpl_values, rec->scalar_zero_mask, rec->masked_topology != 0,
                reinterpret_cast<int*>(summed_block_offsets), reinterpret_cast<int*>(summed_block_indices),
                reinterpret_cast<int*>(bsr_offsets), reinterpret_cast<const int*>(bsr_row_counts),
                reinterpret_cast<int*>(bsr_columns)
            );
            break;
        }

        case APIC_OP_BSR_TRANSPOSE: {
            const APICBsrTransposeRecord* rec = reinterpret_cast<const APICBsrTransposeRecord*>(ptr);
            size_t nnz = static_cast<size_t>(rec->nnz_upper_bound);
            size_t int_bytes = nnz * sizeof(int32_t);
            size_t rowp1_bytes = (static_cast<size_t>(rec->row_count) + 1) * sizeof(int32_t);
            size_t colp1_bytes = (static_cast<size_t>(rec->col_count) + 1) * sizeof(int32_t);
            void* bsr_offsets = resolve_ptr(rec->bsr_offsets_region_id, rec->bsr_offsets_offset, rowp1_bytes);
            void* bsr_row_counts = rec->bsr_row_counts_region_id >= 0
                ? resolve_ptr(
                      rec->bsr_row_counts_region_id, rec->bsr_row_counts_offset,
                      static_cast<size_t>(rec->row_count) * sizeof(int32_t)
                  )
                : nullptr;
            void* bsr_columns = resolve_ptr(rec->bsr_columns_region_id, rec->bsr_columns_offset, int_bytes);
            void* t_offsets
                = resolve_ptr(rec->transposed_offsets_region_id, rec->transposed_offsets_offset, colp1_bytes);
            void* t_row_counts = rec->transposed_row_counts_region_id >= 0
                ? resolve_ptr(
                      rec->transposed_row_counts_region_id, rec->transposed_row_counts_offset,
                      static_cast<size_t>(rec->col_count) * sizeof(int32_t)
                  )
                : nullptr;
            if (!bsr_offsets || !bsr_columns || !t_offsets || (rec->bsr_row_counts_region_id >= 0 && !bsr_row_counts)
                || (rec->transposed_row_counts_region_id >= 0 && !t_row_counts)) {
                fprintf(stderr, "Warp APIC error: bsr-transpose pointer resolution failed at operation %u\n", i);
                return false;
            }
            // Restore the padded destination's row-capacity offsets recorded at
            // capture time, so replay reconstructs the destination even if the
            // caller reset its offsets buffer before capture_launch. Compact
            // transposes recompute the offsets and carry no tail.
            // This must happen before sizing the destination spans below: the
            // recorded tail, not the (possibly reset) live offsets, is the
            // authoritative capacity layout.
            size_t transposed_capacity_bytes = int_bytes;
            if (rec->transposed_row_counts_region_id >= 0) {
                size_t tail_bytes = static_cast<size_t>(rec->header.total_size) - sizeof(APICBsrTransposeRecord);
                if (tail_bytes >= colp1_bytes) {
                    memcpy(t_offsets, ptr + sizeof(APICBsrTransposeRecord), colp1_bytes);
                    // The transpose touches the destination columns only within
                    // the padded capacity (offsets[col_count] blocks), which may
                    // be smaller than the source's nnz upper bound. Match the
                    // span claimed at capture so resolution is bounds-checked
                    // against the destination's real extent.
                    int32_t capacity = reinterpret_cast<const int32_t*>(t_offsets)[rec->col_count];
                    transposed_capacity_bytes = capacity > 0 ? static_cast<size_t>(capacity) * sizeof(int32_t) : 0;
                }
            }
            void* t_columns = resolve_ptr(
                rec->transposed_columns_region_id, rec->transposed_columns_offset, transposed_capacity_bytes
            );
            // block_indices carries the sorted source blocks (up to nnz entries)
            // and, for padded destinations, per-slot gap markers up to the
            // destination capacity.
            void* block_indices = resolve_ptr(
                rec->block_indices_region_id, rec->block_indices_offset, std::max(int_bytes, transposed_capacity_bytes)
            );
            void* status = rec->status_region_id >= 0
                ? resolve_ptr(rec->status_region_id, rec->status_offset, sizeof(int32_t))
                : nullptr;
            if (!t_columns || !block_indices || (rec->status_region_id >= 0 && !status)) {
                fprintf(stderr, "Warp APIC error: bsr-transpose pointer resolution failed at operation %u\n", i);
                return false;
            }
            // g_apic_state is null during replay, so this executes the real
            // transpose. Same entry point wp.sparse.bsr_set_transpose uses.
            wp_bsr_transpose_host(
                rec->row_count, rec->col_count, rec->nnz_upper_bound, reinterpret_cast<const int*>(bsr_offsets),
                reinterpret_cast<const int*>(bsr_row_counts), reinterpret_cast<const int*>(bsr_columns),
                reinterpret_cast<int*>(t_offsets), reinterpret_cast<int*>(t_row_counts),
                reinterpret_cast<int*>(t_columns), reinterpret_cast<int*>(block_indices), reinterpret_cast<int*>(status)
            );
            break;
        }

        case APIC_OP_BSR_COMPRESS: {
            const APICBsrCompressRecord* rec = reinterpret_cast<const APICBsrCompressRecord*>(ptr);
            const size_t nnz = static_cast<size_t>(rec->nnz_upper_bound);
            const size_t rowp1_bytes = (static_cast<size_t>(rec->row_count) + 1) * sizeof(int32_t);
            const size_t values_bytes
                = nnz * static_cast<size_t>(rec->block_size) * static_cast<size_t>(rec->scalar_size_in_bytes);
            void* offsets = resolve_ptr(rec->offsets_region_id, rec->offsets_offset, rowp1_bytes);
            void* row_counts = rec->row_counts_region_id >= 0
                ? resolve_ptr(
                      rec->row_counts_region_id, rec->row_counts_offset,
                      static_cast<size_t>(rec->row_count) * sizeof(int32_t)
                  )
                : nullptr;
            void* columns = rec->columns_region_id >= 0
                ? resolve_ptr(rec->columns_region_id, rec->columns_offset, nnz * sizeof(int32_t))
                : nullptr;
            void* values = rec->values_region_id >= 0
                ? resolve_ptr(rec->values_region_id, rec->values_offset, values_bytes)
                : nullptr;
            if (!offsets || (nnz > 0 && !columns) || (rec->row_counts_region_id >= 0 && !row_counts)
                || (rec->values_region_id >= 0 && !values)) {
                wp::set_error_string("Warp APIC error: bsr-compress pointer resolution failed at operation %u", i);
                return false;
            }
            if (!apic_check_bsr_rows(
                    reinterpret_cast<const int32_t*>(offsets), reinterpret_cast<const int32_t*>(row_counts),
                    rec->row_count, rec->nnz_upper_bound
                )) {
                wp::set_error_string("Warp APIC error: bsr-compress row range out of bounds at operation %u", i);
                return false;
            }
            // g_apic_state is null during replay, so this executes the real
            // compression. Same entry point wp.sparse.bsr_compress uses.
            wp_bsr_compress_inplace_host(
                rec->row_count, rec->col_count, rec->block_size, rec->scalar_size_in_bytes, rec->scalar_type,
                rec->nnz_upper_bound, rec->prune_numerical_zeros != 0, rec->scalar_zero_mask, rec->make_compact != 0,
                reinterpret_cast<int*>(offsets), reinterpret_cast<int*>(row_counts), reinterpret_cast<int*>(columns),
                values, rec->compress_values != 0
            );
            break;
        }

        case APIC_OP_BVH_REFIT: {
            const APICBvhRecord* rec = reinterpret_cast<const APICBvhRecord*>(ptr);
            // g_apic_state is null during replay, so this re-runs the real refit
            // against the (replay-time) lowers/uppers the BVH points at. Same
            // entry point wp.Bvh.refit() dispatches to. remap_handle is identity
            // for a live in-process replay.
            wp_bvh_refit_host(remap_handle(rec->bvh_id));
            break;
        }

        case APIC_OP_BVH_REBUILD: {
            const APICBvhRecord* rec = reinterpret_cast<const APICBvhRecord*>(ptr);
            wp_bvh_rebuild_host(remap_handle(rec->bvh_id), rec->constructor_type);
            break;
        }

        case APIC_OP_MESH_REFIT: {
            const auto* rec = reinterpret_cast<const APICMeshUpdateRecord*>(ptr);
            // g_apic_state is null during replay, so this re-runs the real refit
            // against the replay-time points. Same entry point wp.Mesh.refit()
            // dispatches to. A failure, such as an out-of-range index, has set
            // the error string.
            if (!wp_mesh_refit_host(remap_handle(rec->mesh_id)))
                return false;
            break;
        }

        case APIC_OP_MESH_SET_POINTS:
        case APIC_OP_MESH_SET_VELOCITIES: {
            const auto* rec = reinterpret_cast<const APICMeshUpdateRecord*>(ptr);
            wp::array_t<wp::vec3> array;
            array.ndim = 1;
            array.shape.dims[0] = rec->count;
            array.strides[0] = rec->stride;
            array.flags = rec->flags;
            if (rec->count > 0) {
                const int32_t region_ids[2] = { rec->data_region_id, rec->grad_region_id };
                const uint64_t offsets[2] = { rec->data_offset, rec->grad_offset };
                wp::vec3* resolved[2] = { nullptr, nullptr };
                for (int k = 0; k < 2; ++k) {
                    if (region_ids[k] < 0)
                        continue;
                    uint64_t low_offset;
                    uint64_t span_size;
                    if (!apic_compute_strided_span(
                            rec->count, rec->stride, sizeof(wp::vec3), offsets[k], &low_offset, &span_size
                        )) {
                        fprintf(stderr, "Warp APIC error: mesh array span invalid at operation %u\n", i);
                        return false;
                    }
                    void* low_data = resolve_ptr(region_ids[k], low_offset, span_size);
                    if (!low_data) {
                        fprintf(stderr, "Warp APIC error: mesh array resolution failed at operation %u\n", i);
                        return false;
                    }
                    resolved[k]
                        = reinterpret_cast<wp::vec3*>(static_cast<uint8_t*>(low_data) + (offsets[k] - low_offset));
                }
                array.data = resolved[0];
                array.grad = resolved[1];
            }
            if (header->op_type == APIC_OP_MESH_SET_POINTS) {
                if (!wp_mesh_set_points_host(remap_handle(rec->mesh_id), array))
                    return false;
            } else
                wp_mesh_set_velocities_host(remap_handle(rec->mesh_id), array);
            break;
        }

        case APIC_OP_VOLUME_REBUILD: {
            const auto* rec = reinterpret_cast<const APICVolumeRebuildRecord*>(ptr);
            const uint64_t point_count = static_cast<uint64_t>(rec->num_points);
            void* points = rec->num_points > 0
                ? resolve_ptr(rec->points_region_id, rec->points_offset, point_count * 12)
                : nullptr;
            void* point_mask = rec->point_mask_region_id >= 0 && rec->num_points > 0
                ? resolve_ptr(rec->point_mask_region_id, rec->point_mask_offset, point_count * sizeof(int32_t))
                : nullptr;
            void* status = rec->status_region_id >= 0
                ? resolve_ptr(rec->status_region_id, rec->status_offset, sizeof(uint32_t))
                : nullptr;
            if ((rec->num_points > 0 && !points)
                || (rec->point_mask_region_id >= 0 && rec->num_points > 0 && !point_mask)
                || (rec->status_region_id >= 0 && !status)) {
                fprintf(stderr, "Warp APIC error: volume rebuild pointer resolution failed at operation %u\n", i);
                return false;
            }
            // The native entry points take mutable transform buffers.
            float transform[9];
            float translation[3];
            memcpy(transform, rec->transform, sizeof(transform));
            memcpy(translation, rec->translation, sizeof(translation));
            const uint64_t volume_id = remap_handle(rec->volume_id);
            const bool in_world_space = rec->points_in_world_space != 0;
            // g_apic_state is null during replay, so these execute the real
            // rebuild. Same entry points wp.Volume.rebuild() dispatches to.
            switch (rec->kind) {
            case APIC_VOLUME_REBUILD_TILES:
                wp_volume_rebuild_from_tiles_host(
                    volume_id, points, rec->num_points, static_cast<const int32_t*>(point_mask), transform, translation,
                    in_world_space, rec->bg_value, rec->bg_value_size, rec->bg_value_type,
                    static_cast<uint32_t*>(status)
                );
                break;
            case APIC_VOLUME_REBUILD_INDEX_TILES:
                wp_volume_index_rebuild_from_tiles_host(
                    volume_id, points, rec->num_points, static_cast<const int32_t*>(point_mask), transform, translation,
                    in_world_space, static_cast<uint32_t*>(status)
                );
                break;
            default:
                wp_volume_rebuild_from_active_voxels_host(
                    volume_id, points, rec->num_points, static_cast<const int32_t*>(point_mask), transform, translation,
                    in_world_space, static_cast<uint32_t*>(status)
                );
                break;
            }
            break;
        }

        case APIC_OP_VOLUME_GET_TILES:
        case APIC_OP_VOLUME_GET_VOXELS: {
            const auto* rec = reinterpret_cast<const APICVolumeGetCoordsRecord*>(ptr);
            if (rec->out_region_id < 0)
                break;
            void* out = resolve_ptr(rec->out_region_id, rec->out_offset, rec->out_size);
            if (!out) {
                fprintf(stderr, "Warp APIC error: volume query pointer resolution failed at operation %u\n", i);
                return false;
            }
            if (header->op_type == APIC_OP_VOLUME_GET_TILES)
                wp_volume_get_tiles_host(remap_handle(rec->volume_id), out);
            else
                wp_volume_get_voxels_host(remap_handle(rec->volume_id), out);
            break;
        }

        case APIC_OP_HASH_GRID_UPDATE: {
            const auto* rec = reinterpret_cast<const APICHashGridUpdateRecord*>(ptr);
            uint64_t point_element_size;
            switch (rec->grid_type) {
            case wp::HASH_GRID_TYPE_FLOAT16:
                point_element_size = sizeof(wp::vec3h);
                break;
            case wp::HASH_GRID_TYPE_FLOAT32:
                point_element_size = sizeof(wp::vec3f);
                break;
            default:
                point_element_size = sizeof(wp::vec3d);
                break;
            }

            void* points_data = nullptr;
            if (rec->point_count > 0) {
                uint64_t low_offset;
                uint64_t span_size;
                if (!apic_compute_strided_span(
                        rec->point_count, rec->points_stride, point_element_size, rec->points_offset, &low_offset,
                        &span_size
                    )) {
                    fprintf(stderr, "Warp APIC error: HashGrid points span invalid at operation %u\n", i);
                    return false;
                }
                void* low_data = resolve_ptr(rec->points_region_id, low_offset, span_size);
                if (!low_data) {
                    fprintf(stderr, "Warp APIC error: HashGrid points resolution failed at operation %u\n", i);
                    return false;
                }
                points_data = static_cast<uint8_t*>(low_data) + (rec->points_offset - low_offset);
            }

            void* groups_data = nullptr;
            if (rec->has_groups && rec->point_count > 0) {
                uint64_t low_offset;
                uint64_t span_size;
                if (!apic_compute_strided_span(
                        rec->point_count, rec->groups_stride, sizeof(int32_t), rec->groups_offset, &low_offset,
                        &span_size
                    )) {
                    fprintf(stderr, "Warp APIC error: HashGrid groups span invalid at operation %u\n", i);
                    return false;
                }
                void* low_data = resolve_ptr(rec->groups_region_id, low_offset, span_size);
                if (!low_data) {
                    fprintf(stderr, "Warp APIC error: HashGrid groups resolution failed at operation %u\n", i);
                    return false;
                }
                groups_data = static_cast<uint8_t*>(low_data) + (rec->groups_offset - low_offset);
            }

            switch (rec->grid_type) {
            case wp::HASH_GRID_TYPE_FLOAT16:
                apic_execute_hash_grid_update<wp::vec3h>(rec, points_data, groups_data);
                break;
            case wp::HASH_GRID_TYPE_FLOAT32:
                apic_execute_hash_grid_update<wp::vec3f>(rec, points_data, groups_data);
                break;
            case wp::HASH_GRID_TYPE_FLOAT64:
                apic_execute_hash_grid_update<wp::vec3d>(rec, points_data, groups_data);
                break;
            default:
                fprintf(stderr, "Warp APIC error: unsupported HashGrid type at operation %u\n", i);
                return false;
            }
            break;
        }

        case APIC_OP_IF: {
            const APICCondRecord* rec = reinterpret_cast<const APICCondRecord*>(ptr);
            const uint8_t* branch_a = ptr + sizeof(APICCondRecord);
            const uint8_t* branch_b = branch_a + rec->branch_a_size;

            // Read condition value (int32) from the captured region. The
            // resolver verifies the full int32_t fits at cond_offset, so a
            // malformed .wrp cannot drive an out-of-bounds read here.
            void* cond_ptr = resolve_ptr(rec->cond_region_id, rec->cond_offset, sizeof(int32_t));
            if (!cond_ptr) {
                fprintf(stderr, "Warp APIC error: cond pointer resolution failed at operation %u\n", i);
                return false;
            }
            int32_t cond_value = *reinterpret_cast<const int32_t*>(cond_ptr);

            if (cond_value && rec->branch_a_size > 0) {
                if (!apic_cpu_replay_stream(
                        branch_a, rec->branch_a_size, rec->branch_a_op_count, resolve_ptr, remap_handle, find_kernel,
                        replay_child
                    ))
                    return false;
            } else if (!cond_value && rec->branch_b_size > 0) {
                if (!apic_cpu_replay_stream(
                        branch_b, rec->branch_b_size, rec->branch_b_op_count, resolve_ptr, remap_handle, find_kernel,
                        replay_child
                    ))
                    return false;
            }
            break;
        }

        case APIC_OP_WHILE: {
            const APICCondRecord* rec = reinterpret_cast<const APICCondRecord*>(ptr);
            const uint8_t* body = ptr + sizeof(APICCondRecord);

            void* cond_ptr = resolve_ptr(rec->cond_region_id, rec->cond_offset, sizeof(int32_t));
            if (!cond_ptr) {
                fprintf(stderr, "Warp APIC error: cond pointer resolution failed at operation %u\n", i);
                return false;
            }
            // The body's first kernel is responsible for updating the
            // condition int32; we re-read it after each iteration.
            uint32_t guard = 0;
            const uint32_t guard_limit = 1u << 24;  // sanity bound to break runaway loops
            while (*reinterpret_cast<const volatile int32_t*>(cond_ptr)) {
                if (rec->branch_a_size == 0)
                    break;
                if (!apic_cpu_replay_stream(
                        body, rec->branch_a_size, rec->branch_a_op_count, resolve_ptr, remap_handle, find_kernel,
                        replay_child
                    ))
                    return false;
                if (++guard >= guard_limit) {
                    fprintf(stderr, "Warp APIC error: APIC_OP_WHILE exceeded guard limit at operation %u\n", i);
                    return false;
                }
            }
            break;
        }

        case APIC_OP_CHILD_GRAPH: {
            const APICChildGraphRecord* rec = reinterpret_cast<const APICChildGraphRecord*>(ptr);
            if (!replay_child(rec->child_index)) {
                fprintf(stderr, "Warp APIC error: child graph replay failed at operation %u\n", i);
                return false;
            }
            break;
        }

        default:
            fprintf(stderr, "Warp APIC error: unsupported CPU replay op type %u\n", unsigned(header->op_type));
            break;
        }

        ptr += header->total_size;
    }

    return true;
}

// Shared body for the two public CPU replay entry points. Container is either
// APICState or APICGraph; both expose operation_stream,
// operation_count, and cpu_kernels (map<string, APICCPUKernel>). The only
// per-container difference is how region_id is resolved to a host pointer,
// which the caller supplies as `resolve`, and how child graphs are replayed.
template <typename Container, typename Resolver, typename HandleRemap, typename ChildReplay>
static bool
apic_cpu_replay_container(Container* c, Resolver resolve, HandleRemap remap_handle, ChildReplay replay_child)
{
    auto find_kernel = [c](const std::string& key, const std::string& module_hash, uint8_t is_forward) -> void* {
        // Prefer the exact (module_hash, key) match so same-key kernels from
        // distinct modules are dispatched correctly. The plain-key fallback is
        // retained for older in-memory states/graphs registered before module
        // hash disambiguation was available.
        auto it = c->cpu_kernels.find(apic_kernel_map_key(module_hash, key));
        if (it == c->cpu_kernels.end())
            it = c->cpu_kernels.find(key);
        if (it == c->cpu_kernels.end())
            return nullptr;
        return is_forward ? it->second.forward_fn : it->second.backward_fn;
    };
    return apic_cpu_replay_stream(
        c->operation_stream.data(), c->operation_stream.size(), c->operation_count, resolve, remap_handle, find_kernel,
        replay_child
    );
}

// Replay calls the same entry points the CPU capture hooks intercept, so
// replaying during a CPU capture would re-record the graph into it, dropping
// kernel launches and fixing conditionals at capture time.
static bool apic_check_cpu_replay_allowed()
{
    if (wp_apic_get_recording_state()) {
        wp::set_error_string("Warp APIC error: cannot replay a CPU graph while a CPU graph capture is recording");
        return false;
    }
    return true;
}

bool wp_apic_cpu_replay_state(APICState* state)
{
    if (!state)
        return false;
    if (!apic_check_cpu_replay_allowed())
        return false;
    if (state->operation_stream.empty())
        return true;
    if (!state->operations_validated) {
        fprintf(stderr, "Warp APIC error: replay called on unvalidated state; was wp_apic_end_recording called?\n");
        return false;
    }
    // Live recording: handles captured this session are still valid, so the
    // remap is identity. Child indices were validated against child_states,
    // which only grows. A child is a finished capture without conditionals, so
    // it holds no child records and replay recurses at most one level.
    return apic_cpu_replay_container(
        state,
        [state](int32_t region_id, uint64_t offset, size_t access_size) {
            return apic_resolve_state_region_ptr(state, region_id, offset, access_size);
        },
        [](uint64_t handle) -> uint64_t { return handle; },
        [state](uint32_t child_index) { return wp_apic_cpu_replay_state(state->child_states[child_index]); }
    );
}

bool wp_apic_cpu_replay_graph(APICGraph* graph)
{
    if (!graph)
        return false;
    if (!apic_check_cpu_replay_allowed())
        return false;
    if (graph->operation_stream.empty())
        return true;
    // The shared graph loader guarantees graph->operations_validated is true.
    return apic_cpu_replay_container(
        graph,
        [graph](int32_t region_id, uint64_t offset, size_t access_size) {
            return apic_resolve_region_ptr(graph, region_id, offset, access_size);
        },
        [graph](uint64_t handle) -> uint64_t {
            auto it = graph->handle_ptr_remap.find(handle);
            return (it != graph->handle_ptr_remap.end()) ? it->second : handle;
        },
        // Unreachable: loader validation rejects APIC_OP_CHILD_GRAPH.
        [](uint32_t) { return false; }
    );
}

// ============================================================================
// Serialization: wp_apic_state_save
// ============================================================================

// Append a trivially-copyable value to the buffer (not naturally aligned).
template <typename T> static void apic_write_nc(std::vector<uint8_t>& buf, T val)
{
    size_t off = buf.size();
    buf.resize(off + sizeof(T));
    memcpy(buf.data() + off, &val, sizeof(T));
}

static void apic_write_string_nc(std::vector<uint8_t>& buf, const std::string& s)
{
    apic_write_nc<uint32_t>(buf, static_cast<uint32_t>(s.size()));
    if (!s.empty()) {
        size_t off = buf.size();
        buf.resize(off + s.size());
        memcpy(buf.data() + off, s.data(), s.size());
    }
}

bool wp_apic_state_save(APICState* state, const char* path, int target_arch, void* context)
{
    if (!state || !path) {
        wp::set_error_string("Warp APIC error: Null %s passed to wp_apic_state_save()", !state ? "state" : "path");
        return false;
    }

    if (target_arch < 0) {
        wp::set_error_string("Warp APIC error: Cannot save a graph with invalid target architecture %d", target_arch);
        return false;
    }

    const APICDeviceType device_type = target_arch == 0 ? APIC_DEVICE_CPU : APIC_DEVICE_CUDA;
    for (const auto& kv : state->modules) {
        const APICModule& mod = kv.second;
        if (const char* validation_error = apic_validate_module(mod, device_type)) {
            wp::set_error_string(
                "Warp APIC error: Cannot save invalid APIC module %s: %s", mod.module_name.c_str(), validation_error
            );
            return false;
        }
    }

    if (!apic_validate_operation_stream(
            state->operation_stream.data(), state->operation_stream.size(), state->operation_count, 0,
            APIC_FORMAT_VERSION, state->child_states.size()
        )) {
        wp::set_error_string("Warp APIC error: operation stream failed validation");
        return false;
    }

    // Refuse to serialize a stream whose replay depends on a process-local
    // handle (a live BVH pointer or HashGrid grid_id). Such a handle would
    // dangle when the graph is loaded in another process, so fail with an
    // actionable error instead of writing a .wrp that crashes at replay. The
    // check scans the finalized stream, so ops discarded by branch-capture
    // unwinding do not count.
    uint32_t nonserializable_op
        = apic_stream_first_nonserializable_op(state->operation_stream.data(), state->operation_count);
    // A CUDA capture of a mesh array assignment records a copy of the mesh descriptor from the
    // host stack of that call, so replaying the graph in-process is not an alternative to offer.
    // Report such an assignment wherever it sits in the stream: the errors for the operations
    // that can precede it recommend in-process replay.
    bool cuda_mesh_assignment = false;
    if (device_type == APIC_DEVICE_CUDA) {
        if (const uint32_t assignment = apic_stream_first_op(
                state->operation_stream.data(), state->operation_count, apic_op_is_mesh_array_assignment
            )) {
            nonserializable_op = assignment;
            cuda_mesh_assignment = true;
        }
    }
    const char* live_only_op;
    const char* handle_kind;
    if (apic_live_only_op_name(nonserializable_op, &live_only_op, &handle_kind)) {
        wp::set_error_string(
            "Warp APIC error: Cannot serialize a captured graph that records %s: the %s handle is process-local and "
            "cannot be saved to a .wrp. %s",
            live_only_op, handle_kind,
            cuda_mesh_assignment ? "Make the assignment before the capture instead."
                                 : "Replay the captured graph in-process instead of saving it."
        );
        return false;
    }
    if (nonserializable_op == APIC_OP_HASH_GRID_UPDATE) {
        wp::set_error_string("Warp APIC error: HashGrid serialization is not yet supported in APIC graphs");
        return false;
    }
    if (nonserializable_op == APIC_OP_CHILD_GRAPH) {
        wp::set_error_string(
            "Warp APIC error: Cannot serialize a captured graph that runs another captured Graph passed to "
            "wp.capture_if() or wp.capture_while(). Replay the captured graph in-process instead of saving it, or "
            "pass a callable branch."
        );
        return false;
    }
    if (nonserializable_op == APIC_OP_ARRAY_COPY) {
        wp::set_error_string(
            "Warp APIC error: Saving a captured graph that records wp.copy() between non-contiguous arrays is not yet "
            "supported. Replay the captured graph in-process instead of saving it."
        );
        return false;
    }

#if WP_ENABLE_CUDA
    // Snapshot device regions auto-registered by native hooks (and thus absent
    // from Python's capture_save snapshot of apic_capture._regions) so a saved
    // CUDA graph carries their initial data. CPU saves (target_arch == 0) skip this.
    // Abort the save if a snapshot fails rather than emit a region missing its data.
    if (target_arch != 0 && !apic_snapshot_device_regions(state, context))
        return false;  // error string set by apic_snapshot_device_regions
#else
    (void)context;
#endif

    // Build metadata
    std::vector<uint8_t> metadata_section;
    apic_write_nc<uint32_t>(metadata_section, APIC_FORMAT_VERSION);
    apic_write_string_nc(metadata_section, WP_VERSION_STRING);
    apic_write_nc<uint32_t>(metadata_section, target_arch);
    apic_write_nc<uint32_t>(metadata_section, static_cast<uint32_t>(state->modules.size()));
    apic_write_nc<uint32_t>(metadata_section, static_cast<uint32_t>(state->kernels.size()));
    apic_write_nc<uint32_t>(metadata_section, static_cast<uint32_t>(state->bindings.size()));
    apic_write_nc<uint32_t>(metadata_section, static_cast<uint32_t>(state->mesh_records.size()));
    apic_write_nc<uint32_t>(metadata_section, static_cast<uint32_t>(state->ptr_locations.size()));

    for (const auto& kv : state->modules) {
        const APICModule& m = kv.second;
        apic_write_string_nc(metadata_section, m.module_hash);
        apic_write_string_nc(metadata_section, m.module_name);
        apic_write_string_nc(metadata_section, m.cubin_filename);
        apic_write_nc<uint32_t>(metadata_section, static_cast<uint32_t>(m.target_arch));
        apic_write_string_nc(metadata_section, m.binary_digest);
        apic_write_string_nc(metadata_section, m.source_filename);
        apic_write_string_nc(metadata_section, m.source_digest);
        apic_write_nc<uint8_t>(metadata_section, static_cast<uint8_t>(m.binary_kind));
        apic_write_nc<uint8_t>(metadata_section, static_cast<uint8_t>(m.fallback_reason));
        apic_write_nc<APICCudaCompileRecipe>(metadata_section, m.compile_recipe);
    }
    for (const auto& kv : state->kernels) {
        const APICKernel& k = kv.second;
        apic_write_string_nc(metadata_section, k.kernel_key);
        apic_write_string_nc(metadata_section, k.module_hash);
        apic_write_string_nc(metadata_section, k.forward_name);
        apic_write_string_nc(metadata_section, k.backward_name);
        apic_write_nc<uint32_t>(metadata_section, static_cast<uint32_t>(k.forward_smem_bytes));
        apic_write_nc<uint32_t>(metadata_section, static_cast<uint32_t>(k.backward_smem_bytes));
        apic_write_nc<uint32_t>(metadata_section, static_cast<uint32_t>(k.block_dim));
    }
    for (const auto& b : state->bindings) {
        apic_write_string_nc(metadata_section, b.first);
        apic_write_nc<uint32_t>(metadata_section, b.second);
    }
    for (const auto& rec : state->mesh_records) {
        size_t off = metadata_section.size();
        metadata_section.resize(off + sizeof(APICMeshRecord));
        memcpy(metadata_section.data() + off, &rec, sizeof(APICMeshRecord));
    }
    for (const auto& loc : state->ptr_locations) {
        apic_write_nc<uint32_t>(metadata_section, loc.region_id);
        apic_write_nc<uint64_t>(metadata_section, loc.offset);
        apic_write_nc<uint64_t>(metadata_section, loc.stride);
        apic_write_nc<uint64_t>(metadata_section, loc.count);
    }

    // Build memory section
    std::vector<uint8_t> memory_section;
    uint32_t region_count = static_cast<uint32_t>(state->memory_regions.size());
    memory_section.resize(4);
    memcpy(memory_section.data(), &region_count, 4);
    for (const auto& kv : state->memory_regions) {
        const APICState::RegionInfo& region = kv.second;
        APICMemoryRegionRecord rec = {};
        rec.region_id = region.region_id;
        rec.element_size = region.element_size;
        rec.size = region.size;
        rec.has_initial_data = region.initial_data.empty() ? 0 : 1;
        size_t offset = memory_section.size();
        size_t data_size = rec.has_initial_data ? region.initial_data.size() : 0;
        memory_section.resize(offset + sizeof(rec) + data_size);
        memcpy(memory_section.data() + offset, &rec, sizeof(rec));
        if (rec.has_initial_data)
            memcpy(
                memory_section.data() + offset + sizeof(rec), region.initial_data.data(), region.initial_data.size()
            );
    }

    // Build operations section
    std::vector<uint8_t> ops_section;
    ops_section.resize(4 + state->operation_stream.size());
    memcpy(ops_section.data(), &state->operation_count, 4);
    if (!state->operation_stream.empty())
        memcpy(ops_section.data() + 4, state->operation_stream.data(), state->operation_stream.size());

    // Report I/O failures before returning so earlier registration errors cannot leak through.
    const auto io_error = [&](const char* operation, int error) {
        wp::set_error_string(
            "Warp APIC error: Failed to %s graph file '%s': %s", operation, path,
            error ? std::strerror(error) : "unknown I/O error"
        );
        return false;
    };

    // Write file
    errno = 0;
    FILE* f = fopen(path, "wb");
    if (!f)
        return io_error("open", errno);

    const auto write_section = [&](const void* data, size_t size, size_t count, const char* operation) {
        errno = 0;
        if (fwrite(data, size, count, f) != count) {
            const int error = errno;
            fclose(f);
            return io_error(operation, error);
        }
        return true;
    };

    const uint32_t HEADER_SIZE = 64;
    const uint32_t SECTION_ENTRY_SIZE = 32;
    uint32_t num_sections = 3;
    uint64_t section_table_offset = HEADER_SIZE;
    uint64_t data_offset = section_table_offset + num_sections * SECTION_ENTRY_SIZE;
    uint64_t metadata_offset = data_offset;
    uint64_t memory_offset = metadata_offset + metadata_section.size();
    uint64_t operations_offset = memory_offset + memory_section.size();

    APICFileHeader header = {};
    header.magic[0] = 'W';
    header.magic[1] = 'R';
    header.magic[2] = 'P';
    header.magic[3] = '1';
    header.version = APIC_FORMAT_VERSION;
    header.num_sections = num_sections;
    header.section_table_offset = section_table_offset;
    header.target_arch = target_arch;
    header.device_type = (target_arch == 0) ? APIC_DEVICE_CPU : APIC_DEVICE_CUDA;

    if (!write_section(&header, sizeof(header), 1, "write header to")) {
        return false;
    }

    APICSectionEntry entries[3] = {};
    entries[0].type = APIC_SECTION_METADATA;
    entries[0].offset = metadata_offset;
    entries[0].size = entries[0].uncompressed_size = metadata_section.size();
    entries[1].type = APIC_SECTION_MEMORY;
    entries[1].offset = memory_offset;
    entries[1].size = entries[1].uncompressed_size = memory_section.size();
    entries[2].type = APIC_SECTION_OPERATIONS;
    entries[2].offset = operations_offset;
    entries[2].size = entries[2].uncompressed_size = ops_section.size();

    if (!write_section(entries, sizeof(APICSectionEntry), 3, "write section table to")) {
        return false;
    }
    if (!metadata_section.empty()
        && !write_section(metadata_section.data(), 1, metadata_section.size(), "write metadata to")) {
        return false;
    }
    if (!memory_section.empty() && !write_section(memory_section.data(), 1, memory_section.size(), "write memory to")) {
        return false;
    }
    if (!ops_section.empty() && !write_section(ops_section.data(), 1, ops_section.size(), "write operations to")) {
        return false;
    }

    errno = 0;
    if (fclose(f) != 0)
        return io_error("close", errno);
    return true;
}

// ============================================================================
// Graph API — pure-C++ implementations (work on both CPU and CUDA graphs)
// ============================================================================

void wp_apic_destroy_graph(APICGraph* graph) { delete graph; }

int wp_apic_get_num_params(APICGraph* graph) { return graph ? static_cast<int>(graph->binding_names.size()) : 0; }

const char* wp_apic_get_param_name(APICGraph* graph, int index)
{
    if (!graph || index < 0 || index >= static_cast<int>(graph->binding_names.size()))
        return nullptr;
    return graph->binding_names[index].c_str();
}

size_t wp_apic_get_param_size(APICGraph* graph, const char* name)
{
    if (!graph || !name)
        return 0;
    auto it = graph->bindings.find(name);
    if (it == graph->bindings.end())
        return 0;
    auto region_it = graph->regions.find(it->second);
    if (region_it == graph->regions.end())
        return 0;
    return region_it->second.size;
}

void* wp_apic_get_param_ptr(APICGraph* graph, const char* name)
{
    if (!graph || !name)
        return nullptr;
    auto param_it = graph->bindings.find(name);
    if (param_it == graph->bindings.end())
        return nullptr;
    auto region_it = graph->regions.find(param_it->second);
    if (region_it == graph->regions.end())
        return nullptr;
    return region_it->second.ptr;
}

int wp_apic_get_num_kernels(APICGraph* graph) { return graph ? static_cast<int>(graph->kernels.size()) : 0; }

static const APICKernel* apic_get_kernel_by_index(APICGraph* graph, int index)
{
    if (!graph || index < 0 || index >= static_cast<int>(graph->kernels.size()))
        return nullptr;
    auto it = graph->kernels.begin();
    std::advance(it, index);
    return &it->second;
}

const char* wp_apic_get_kernel_key(APICGraph* graph, int index)
{
    const APICKernel* kernel = apic_get_kernel_by_index(graph, index);
    return kernel ? kernel->kernel_key.c_str() : nullptr;
}

const char* wp_apic_get_kernel_module_hash(APICGraph* graph, int index)
{
    const APICKernel* kernel = apic_get_kernel_by_index(graph, index);
    return kernel ? kernel->module_hash.c_str() : nullptr;
}

const char* wp_apic_get_kernel_module_binary_filename(APICGraph* graph, int index)
{
    const APICKernel* kernel = apic_get_kernel_by_index(graph, index);
    if (!kernel)
        return nullptr;

    auto it = graph->modules.find(kernel->module_hash);
    if (it == graph->modules.end())
        return nullptr;

    return it->second.cubin_filename.c_str();
}

const char* wp_apic_get_kernel_forward_name(APICGraph* graph, int index)
{
    const APICKernel* kernel = apic_get_kernel_by_index(graph, index);
    return kernel ? kernel->forward_name.c_str() : nullptr;
}

const char* wp_apic_get_kernel_backward_name(APICGraph* graph, int index)
{
    const APICKernel* kernel = apic_get_kernel_by_index(graph, index);
    return kernel ? kernel->backward_name.c_str() : nullptr;
}

void wp_apic_register_loaded_cpu_kernel(
    APICGraph* graph, const char* kernel_key, const char* module_hash, void* forward_fn, void* backward_fn
)
{
    if (!graph || !kernel_key)
        return;
    APICCPUKernel info;
    info.forward_fn = forward_fn;
    info.backward_fn = backward_fn;
    graph->cpu_kernels[apic_kernel_map_key(module_hash ? module_hash : "", kernel_key)] = info;
}

// ============================================================================
// Graph parameter set/get — common dispatcher, CUDA path lives in apic.cu
// ============================================================================

static bool apic_lookup_param_region(APICGraph* graph, const char* name, void** out_ptr, size_t provided_size)
{
    if (!graph || !name)
        return false;

    auto param_it = graph->bindings.find(name);
    if (param_it == graph->bindings.end()) {
        fprintf(stderr, "Warp APIC error: unknown parameter: %s\n", name);
        return false;
    }

    auto region_it = graph->regions.find(param_it->second);
    if (region_it == graph->regions.end() || !region_it->second.ptr) {
        fprintf(stderr, "Warp APIC error: parameter region not found: %s\n", name);
        return false;
    }

    if (provided_size != region_it->second.size) {
        fprintf(
            stderr, "Warp APIC error: size mismatch for parameter %s: expected %llu, got %llu\n", name,
            (unsigned long long)region_it->second.size, (unsigned long long)provided_size
        );
        return false;
    }

    *out_ptr = region_it->second.ptr;
    return true;
}

bool wp_apic_set_param(APICGraph* graph, const char* name, const void* data, size_t size)
{
    if (!data)
        return false;
    void* region_ptr = nullptr;
    if (!apic_lookup_param_region(graph, name, &region_ptr, size))
        return false;

    if (graph->device_type == APIC_DEVICE_CPU) {
        memcpy(region_ptr, data, size);
        return true;
    }
#if WP_ENABLE_CUDA
    return apic_set_param_cuda(graph, region_ptr, data, size);
#else
    return false;
#endif
}

bool wp_apic_get_param(APICGraph* graph, const char* name, void* data, size_t size)
{
    if (!data)
        return false;
    void* region_ptr = nullptr;
    if (!apic_lookup_param_region(graph, name, &region_ptr, size))
        return false;

    if (graph->device_type == APIC_DEVICE_CPU) {
        memcpy(data, region_ptr, size);
        return true;
    }
#if WP_ENABLE_CUDA
    return apic_get_param_cuda(graph, data, region_ptr, size);
#else
    return false;
#endif
}

// ============================================================================
// Graph load: shared core for wp_apic_load_graph and wp_apic_load_graph_from_bytes
// ============================================================================

// Resolve module bytes by recorded filename; set an error on failure.
using APICModuleResolver = std::function<bool(const std::string& filename, std::vector<uint8_t>& image)>;

// Parse and validate a .wrp image into graph-owned storage.
// Resolve CUDA modules through resolve_module; the caller loads CPU objects.
static APICGraph* apic_load_graph_from_image(
    void* context,
    const uint8_t* data,
    size_t size,
    const APICModuleResolver& resolve_module,
    int device_type,
    const char* modules_dir = nullptr,
    const char* warp_include_dir = nullptr
)
{
#if !WP_ENABLE_CUDA
    (void)resolve_module;
    (void)modules_dir;
    (void)warp_include_dir;
    if (device_type != APIC_DEVICE_CPU) {
        wp::set_error_string("Warp APIC error: CUDA graph load requested in a non-CUDA build");
        return nullptr;
    }
#endif

    if (device_type != APIC_DEVICE_CUDA && device_type != APIC_DEVICE_CPU) {
        wp::set_error_string("Warp APIC error: Unknown requested APIC device type: %d", device_type);
        return nullptr;
    }

    if (!data || size < sizeof(APICFileHeader)) {
        wp::set_error_string("Warp APIC error: Invalid WRP data: too small");
        return nullptr;
    }

    APICFileHeader header;
    memcpy(&header, data, sizeof(header));
    if (memcmp(header.magic, APIC_MAGIC, 4) != 0) {
        wp::set_error_string("Warp APIC error: Invalid WRP data: bad magic");
        return nullptr;
    }
    if (header.version < APIC_MIN_SUPPORTED_FORMAT_VERSION || header.version > APIC_FORMAT_VERSION) {
        wp::set_error_string(
            "Warp APIC error: Unsupported WRP version: %u (supported range %u-%u)", header.version,
            (unsigned)APIC_MIN_SUPPORTED_FORMAT_VERSION, (unsigned)APIC_FORMAT_VERSION
        );
        return nullptr;
    }

    if (header.device_type != APIC_DEVICE_CUDA && header.device_type != APIC_DEVICE_CPU) {
        wp::set_error_string("Warp APIC error: Invalid WRP file: unknown device type %u", (unsigned)header.device_type);
        return nullptr;
    }
    if (header.device_type != static_cast<uint8_t>(device_type)) {
        wp::set_error_string(
            "Warp APIC error: WRP device type %u does not match requested device type %u", (unsigned)header.device_type,
            (unsigned)device_type
        );
        return nullptr;
    }
    if ((header.device_type == APIC_DEVICE_CUDA && header.target_arch == 0)
        || (header.device_type == APIC_DEVICE_CPU && header.target_arch != 0) || header.target_arch > INT_MAX) {
        wp::set_error_string("Warp APIC error: Invalid WRP file: device type and target architecture disagree");
        return nullptr;
    }
    if (header.num_sections == 0 || header.num_sections > 64 || header.section_table_offset > size
        || header.num_sections > (size - header.section_table_offset) / sizeof(APICSectionEntry)) {
        wp::set_error_string("Warp APIC error: Invalid WRP file: section table is out of bounds");
        return nullptr;
    }

    const uint8_t* metadata_ptr = nullptr;
    size_t metadata_size = 0;
    const uint8_t* memory_ptr = nullptr;
    size_t memory_size = 0;
    const uint8_t* operations_ptr = nullptr;
    size_t operations_size = 0;

    for (uint32_t i = 0; i < header.num_sections; i++) {
        APICSectionEntry entry;
        memcpy(&entry, data + header.section_table_offset + i * sizeof(APICSectionEntry), sizeof(entry));
        if (entry.offset > size || entry.size > size - entry.offset || entry.uncompressed_size != entry.size) {
            wp::set_error_string("Warp APIC error: Invalid WRP data: section %u is out of bounds", i);
            return nullptr;
        }
        const uint8_t* section_ptr = data + entry.offset;
        const size_t section_size = static_cast<size_t>(entry.size);
        if (entry.type == APIC_SECTION_METADATA) {
            if (metadata_ptr) {
                wp::set_error_string("Warp APIC error: Invalid WRP data: duplicate metadata section");
                return nullptr;
            }
            metadata_ptr = section_ptr;
            metadata_size = section_size;
        } else if (entry.type == APIC_SECTION_MEMORY) {
            if (memory_ptr) {
                wp::set_error_string("Warp APIC error: Invalid WRP data: duplicate memory section");
                return nullptr;
            }
            memory_ptr = section_ptr;
            memory_size = section_size;
        } else if (entry.type == APIC_SECTION_OPERATIONS) {
            if (operations_ptr) {
                wp::set_error_string("Warp APIC error: Invalid WRP data: duplicate operations section");
                return nullptr;
            }
            operations_ptr = section_ptr;
            operations_size = section_size;
        }
    }

    if (!metadata_ptr || metadata_size == 0 || !memory_ptr || memory_size == 0 || !operations_ptr
        || operations_size == 0) {
        wp::set_error_string("Warp APIC error: Invalid WRP data: required section is missing");
        return nullptr;
    }

    // Validate a private copy before reconstructing resources so replay and
    // recursive scans use exactly the validated bytes.
    uint32_t operation_count = 0;
    std::vector<uint8_t> operation_stream;
    if (operations_ptr) {
        if (!apic_parse_operations(operations_ptr, operations_size, operation_count, operation_stream)) {
            wp::set_error_string("Warp APIC error: Failed to parse operations");
            return nullptr;
        }
        if (!apic_validate_operation_stream(
                operation_stream.data(), operation_stream.size(), operation_count, 0, header.version
            )) {
            wp::set_error_string("Warp APIC error: operation stream failed validation");
            return nullptr;
        }
        // A well-formed .wrp never records a process-local handle (wp_apic_state_save
        // refuses one); reject defensively in case of a hand-crafted or corrupt file,
        // since a loaded graph cannot reconstruct the live BVH pointer or grid_id.
        const uint32_t nonserializable_op
            = apic_stream_first_nonserializable_op(operation_stream.data(), operation_count);
        const char* live_only_op;
        const char* handle_kind;
        if (apic_live_only_op_name(nonserializable_op, &live_only_op, &handle_kind)) {
            wp::set_error_string(
                "Warp APIC error: Cannot load a captured graph that records %s: the %s handle is process-local and "
                "cannot be "
                "reconstructed from a .wrp.",
                live_only_op, handle_kind
            );
            return nullptr;
        }
        if (nonserializable_op == APIC_OP_HASH_GRID_UPDATE) {
            wp::set_error_string("Warp APIC error: HashGrid serialization is not yet supported in APIC graphs");
            return nullptr;
        }
        if (nonserializable_op == APIC_OP_ARRAY_COPY) {
            wp::set_error_string(
                "Warp APIC error: Loading a captured graph that records wp.copy() between non-contiguous arrays is "
                "not yet supported"
            );
            return nullptr;
        }
    }

    APICGraph* graph = new APICGraph();
    graph->cuda_context = context;
    graph->target_arch = header.target_arch;
    graph->device_type = static_cast<APICDeviceType>(device_type);

    // apic_parse_metadata sets a specific error string on failure.
    if (metadata_ptr && metadata_size > 0 && !apic_parse_metadata(metadata_ptr, metadata_size, graph)) {
        delete graph;
        return nullptr;
    }

    if (memory_ptr && !apic_parse_memory_regions(memory_ptr, memory_size, graph)) {
        delete graph;
        return nullptr;
    }

    if (device_type == APIC_DEVICE_CPU) {
        // CPU: allocate + initialize regions. Module loading is handled by
        // Python (LLVM) after this call returns, via wp_apic_register_loaded_cpu_kernel.
        if (!apic_init_cpu_graph_memory(graph, memory_ptr, memory_size)) {
            delete graph;
            return nullptr;
        }
    } else {
#if WP_ENABLE_CUDA
        bool modules_loaded = false;
        if (modules_dir) {
            modules_loaded
                = apic_load_graph_cuda_setup(graph, context, modules_dir, warp_include_dir, memory_ptr, memory_size);
        } else {
            std::unordered_map<std::string, std::vector<uint8_t>> module_images;
            for (const auto& pair : graph->modules) {
                std::vector<uint8_t> image;
                if (!resolve_module(pair.second.cubin_filename, image)) {
                    delete graph;
                    return nullptr;
                }
                if (!pair.second.binary_digest.empty()
                    && apic_sha256_hex(image.data(), image.size()) != pair.second.binary_digest) {
                    wp::set_error_string(
                        "Warp APIC error: Module %s failed its SHA-256 check", pair.second.cubin_filename.c_str()
                    );
                    delete graph;
                    return nullptr;
                }
                // The borrowed image has been copied; PTX loading requires a NUL terminator.
                image.push_back(0);
                module_images.emplace(pair.first, std::move(image));
            }
            modules_loaded = apic_load_graph_cuda_setup(graph, context, module_images, memory_ptr, memory_size);
        }
        if (!modules_loaded) {
            delete graph;
            return nullptr;
        }
#else
        // Unreachable — rejected above.
        delete graph;
        return nullptr;
#endif
    }

    if (!apic_create_meshes(graph)) {
        delete graph;
        return nullptr;
    }
    if (!apic_fixup_ptr_locations(graph, memory_ptr)) {
        delete graph;
        return nullptr;
    }

    graph->operation_count = operation_count;
    graph->operation_stream = std::move(operation_stream);
    graph->operations_validated = true;

    return graph;
}

static APICGraph* apic_load_graph_impl(void* context, const char* path, int device_type, const char* warp_include_dir)
{
    if (!path) {
        wp::set_error_string("Warp APIC error: Path is null");
        return nullptr;
    }
    if (device_type != APIC_DEVICE_CUDA && device_type != APIC_DEVICE_CPU) {
        wp::set_error_string("Warp APIC error: Unknown requested APIC device type: %d", device_type);
        return nullptr;
    }

    std::string path_str(path);
    std::string wgf_path = path_str;
    std::string base_name = path_str;

    if (path_str.length() < 4 || path_str.substr(path_str.length() - 4) != ".wrp") {
        wgf_path = path_str + ".wrp";
    } else {
        base_name = path_str.substr(0, path_str.length() - 4);
    }

    size_t last_sep = base_name.find_last_of("/\\");
    std::string dir_path = (last_sep != std::string::npos) ? base_name.substr(0, last_sep + 1) : "";
    std::string name_only = (last_sep != std::string::npos) ? base_name.substr(last_sep + 1) : base_name;
    std::string modules_dir = dir_path + name_only + "_modules";

    std::vector<uint8_t> file_data;
    if (!apic_read_file(wgf_path.c_str(), file_data)) {
        wp::set_error_string("Warp APIC error: Failed to read file: %s", wgf_path.c_str());
        return nullptr;
    }

    // Module binaries live in the sibling <stem>_modules/ directory.
    const APICModuleResolver resolve_module = [&modules_dir](const std::string& filename, std::vector<uint8_t>& image) {
        std::string module_path = modules_dir + "/" + filename;
#ifdef _WIN32
        std::replace(module_path.begin(), module_path.end(), '/', '\\');
#endif
        if (!apic_read_file(module_path.c_str(), image)) {
            wp::set_error_string("Warp APIC error: Failed to read module %s", module_path.c_str());
            return false;
        }
        return true;
    };

    APICGraph* graph = apic_load_graph_from_image(
        context, file_data.data(), file_data.size(), resolve_module, device_type, modules_dir.c_str(), warp_include_dir
    );
    if (graph)
        graph->base_path = base_name;
    return graph;
}

APICGraph* wp_apic_load_graph(void* context, const char* path, int device_type)
{
    return apic_load_graph_impl(context, path, device_type, nullptr);
}

APICGraph* wp_apic_load_graph_ex(void* context, const char* path, int device_type, const char* warp_include_dir)
{
    return apic_load_graph_impl(context, path, device_type, warp_include_dir);
}

APICGraph* wp_apic_load_graph_from_bytes(
    void* context, const void* data, size_t size, const APICModuleBytes* modules, uint32_t num_modules, int device_type
)
{
    if (num_modules > 0 && !modules) {
        wp::set_error_string("Warp APIC error: Module list is null");
        return nullptr;
    }

    std::unordered_map<std::string, const APICModuleBytes*> modules_by_name;
    for (uint32_t i = 0; i < num_modules; i++) {
        const APICModuleBytes& entry = modules[i];
        if (!entry.filename) {
            wp::set_error_string("Warp APIC error: Module entry %u has a null filename", i);
            return nullptr;
        }
        if (!entry.data && entry.size > 0) {
            wp::set_error_string("Warp APIC error: Module %s has null data", entry.filename);
            return nullptr;
        }
        if (!modules_by_name.emplace(entry.filename, &entry).second) {
            wp::set_error_string("Warp APIC error: Module %s is listed more than once", entry.filename);
            return nullptr;
        }
    }

    const APICModuleResolver resolve_module
        = [&modules_by_name](const std::string& filename, std::vector<uint8_t>& image) {
              auto it = modules_by_name.find(filename);
              if (it == modules_by_name.end()) {
                  wp::set_error_string("Warp APIC error: Module %s was not provided", filename.c_str());
                  return false;
              }
              if (it->second->size == 0) {
                  image.clear();
                  return true;
              }
              const uint8_t* bytes = static_cast<const uint8_t*>(it->second->data);
              image.assign(bytes, bytes + it->second->size);
              return true;
          };

    return apic_load_graph_from_image(context, static_cast<const uint8_t*>(data), size, resolve_module, device_type);
}

// ============================================================================
// CUDA-only API stubs for non-CUDA builds
// ============================================================================

#if !WP_ENABLE_CUDA
void* wp_apic_get_cuda_graph(APICGraph*) { return nullptr; }
void* wp_apic_get_cuda_graph_exec(APICGraph*) { return nullptr; }
bool wp_apic_launch(APICGraph*, void*) { return false; }
#endif  // !WP_ENABLE_CUDA
