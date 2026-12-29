// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// This file is #included at the end of warp.cu and contains only the
// CUDA-specific parts of APIC (API Capture): device-mesh registration with
// descriptor lookup, CUDA-side graph load setup (module loading + cudaMalloc
// + H2D init), graph rebuild, and the APICGraph destructor (which
// needs cudaFree / cudaGraphDestroy). Everything else — pure-C++ recording,
// serialization, loading, and replay — lives in apic.cpp.
//
// Operations are recorded directly in C++ via hooks in wp_cuda_launch_kernel()
// and the memcpy/memset functions. The byte stream is the single source of
// truth for serialization.

#include "apic.h"
#include "apic_internal.h"
#include "mesh.h"
#include "version.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <sstream>
#include <thread>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

// Register a memory region, copying data from device memory to host for serialization.
// Returns false (with an error string set) if the device-to-host copy fails, so the
// caller can abort the save rather than emit a region missing its initial data.
static bool apic_register_region_from_device(
    APICState* state, uint32_t region_id, uint64_t size, uint32_t element_size, const void* device_ptr
)
{
    if (!device_ptr || size == 0) {
        wp_apic_register_memory_region(state, region_id, size, element_size, nullptr);
        return true;
    }

    // Copy device memory to host buffer for serialization
    std::vector<uint8_t> host_buf(size);
    cudaError_t err = cudaMemcpy(host_buf.data(), device_ptr, size, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        wp::set_error_string(
            "Warp APIC error: device-to-host copy failed for region %u (CUDA error %d); the saved graph "
            "would be missing this region's initial data",
            region_id, err
        );
        return false;
    }
    wp_apic_register_memory_region(state, region_id, size, element_size, host_buf.data());
    return true;
}

// D2H-snapshot device regions that native hooks auto-registered during capture
// (memset/memcpy/scan/sort/...) into memory_regions so a saved CUDA graph
// carries their initial data. Python's capture_save snapshots only the regions
// it tracks in apic_capture._regions; internal inputs Python never sees -- e.g. a
// segmented sort's segment-index array -- live only in regions_by_id. Regions
// already present in memory_regions (snapshotted by Python) are left untouched;
// only the gaps are filled. Called from wp_apic_state_save for CUDA saves.
// Returns false (with an error string set) if any gap region's device-to-host copy
// fails; the caller aborts the save rather than emit a referenced region with no
// initial data. Transient (size-only) regions are pre-registered in memory_regions
// by Python's capture_save and skipped here, so a failure is always a content region.
bool apic_snapshot_device_regions(APICState* state, void* context)
{
    if (!state)
        return true;

    ContextGuard guard(context);
    for (uint32_t region_id = 0; region_id < state->regions_by_id.size(); region_id++) {
        const APICState::RegionEntry& entry = state->regions_by_id[region_id];
        if (!entry.valid || entry.base_ptr == 0 || entry.size == 0)
            continue;
        if (state->memory_regions.find(region_id) != state->memory_regions.end())
            continue;  // already serialized (e.g. a Python-tracked region)

        std::vector<uint8_t> host_buf(entry.size);
        cudaError_t err = cudaMemcpy(
            host_buf.data(), reinterpret_cast<const void*>(entry.base_ptr), entry.size, cudaMemcpyDeviceToHost
        );
        if (err != cudaSuccess) {
            wp::set_error_string(
                "Warp APIC error: device-region D2H snapshot failed for region %u (CUDA error %d); the saved "
                "graph would be missing this region's initial data",
                region_id, err
            );
            return false;
        }
        wp_apic_register_memory_region(state, region_id, entry.size, 1, host_buf.data());
    }
    return true;
}

bool wp_apic_register_mesh(APICState* state, uint64_t mesh_id)
{
    if (!state || mesh_id == 0)
        return true;

    // Try descriptor table first. If the mesh is not a device mesh, delegate to
    // the host-mesh helper in apic.cpp (mesh_id is a host pointer to wp::Mesh).
    wp::Mesh mesh;
    if (!wp::mesh_get_descriptor(mesh_id, mesh)) {
        return apic_register_cpu_mesh(state, mesh_id);
    }

    // Device mesh: check-if-registered and register device arrays (cudaMemcpy D2H).
    for (auto& rec : state->mesh_records) {
        if (rec.original_ptr != mesh_id)
            continue;
        // A saved mesh with adjacency must be one that existed: the adjacency describes
        // the indices saved with it, and the indices refer to the points saved with them.
        // Each save takes a new snapshot of any of these arrays that is also a kernel
        // argument, so take a new snapshot of all of them here.
        if (rec.triangle_neighbors_region_id == 0)
            return true;
        // An array assigned to the mesh since the last save has a region of its own, so
        // find the region of each array again. A larger snapshot belongs to an array that
        // starts with the mesh's data. This save has already copied that array, so leave
        // it whole.
        auto refresh = [&](uint32_t& region_id, uint64_t size, uint32_t element_size, const void* data) {
            region_id
                = wp_apic_register_memory_region_by_ptr(state, reinterpret_cast<uint64_t>(data), size, element_size);
            const auto region = state->memory_regions.find(region_id);
            if (region != state->memory_regions.end() && region->second.size > size)
                return true;
            return apic_register_region_from_device(state, region_id, size, element_size, data);
        };
        const uint64_t points_size = mesh.num_points * sizeof(wp::vec3);
        const uint64_t indices_size = mesh.num_tris * (3 * sizeof(int));
        if (!refresh(rec.points_region_id, points_size, sizeof(wp::vec3), mesh.points.data))
            return false;
        if (rec.velocities_region_id != 0 && mesh.velocities.data
            && !refresh(rec.velocities_region_id, points_size, sizeof(wp::vec3), mesh.velocities.data))
            return false;
        if (!refresh(rec.indices_region_id, indices_size, sizeof(int), mesh.indices.data))
            return false;
        return apic_register_region_from_device(
            state, rec.triangle_neighbors_region_id, indices_size, sizeof(int), mesh.triangle_neighbors.data
        );
    }

    bool ok = true;
    auto register_region = [&](uint64_t ptr, uint64_t size, uint32_t elem_size) -> uint32_t {
        uint32_t rid = wp_apic_register_memory_region_by_ptr(state, ptr, size, elem_size);
        if (!apic_register_region_from_device(state, rid, size, elem_size, reinterpret_cast<void*>(ptr)))
            ok = false;
        return rid;
    };

    uint64_t points_size = mesh.num_points * sizeof(wp::vec3);
    uint64_t indices_size = mesh.num_tris * (3 * sizeof(int));

    uint32_t points_region_id
        = register_region(reinterpret_cast<uint64_t>(mesh.points.data), points_size, sizeof(wp::vec3));
    uint32_t indices_region_id
        = register_region(reinterpret_cast<uint64_t>(mesh.indices.data), indices_size, sizeof(int));

    uint32_t velocities_region_id = 0;
    if (mesh.velocities.data) {
        uint64_t vel_size = mesh.num_points * sizeof(wp::vec3);
        velocities_region_id
            = register_region(reinterpret_cast<uint64_t>(mesh.velocities.data), vel_size, sizeof(wp::vec3));
    }

    uint32_t triangle_neighbors_region_id = 0;
    if (mesh.triangle_neighbors.data) {
        triangle_neighbors_region_id
            = register_region(reinterpret_cast<uint64_t>(mesh.triangle_neighbors.data), indices_size, sizeof(int));
    }

    // A D2H snapshot of one of the mesh arrays failed; abort before recording the
    // mesh so capture_save fails loudly instead of saving a mesh missing its data.
    if (!ok)
        return false;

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


// APICGraph is defined in apic_internal.h. The destructor is defined
// here (CUDA builds) because it uses CUDA APIs to free device resources.
APICGraph::~APICGraph()
{
    if (device_type == APIC_DEVICE_CPU) {
        apic_destroy_cpu_graph_resources(this);
        return;
    }

    ContextGuard guard(cuda_context);

    for (uint64_t mesh_id : created_mesh_ids) {
        wp_mesh_destroy_device(mesh_id);
    }
    // a loaded graph can be garbage-collected during another capture
    release_or_defer(ReleaseKind::GraphExec, cuda_context, (uint64_t)cuda_graph_exec);
    release_or_defer(ReleaseKind::Graph, cuda_context, (uint64_t)cuda_graph);
    for (auto& pair : regions)
        release_or_defer(ReleaseKind::DeviceFree, cuda_context, (uint64_t)pair.second.ptr);
    if (scan_temp_storage)
        release_or_defer(ReleaseKind::DeviceFree, cuda_context, (uint64_t)scan_temp_storage);
    for (auto& pair : modules)
        release_or_defer(ReleaseKind::Module, cuda_context, (uint64_t)pair.second.cuda_module);
}

static bool apic_init_memory(const uint8_t* data, size_t size, APICGraph* graph)
{
    for (auto& pair : graph->regions) {
        APICMemory& region = pair.second;
        if (!region.has_initial_data)
            continue;
        if (!data || region.initial_data_offset > size
            || region.size > static_cast<uint64_t>(size - region.initial_data_offset)) {
            wp::set_error_string(
                "Warp APIC error: Invalid APIC memory section: region %u initial data is out of bounds",
                region.region_id
            );
            return false;
        }

        cudaError_t err = cudaMemcpy(
            region.ptr, data + region.initial_data_offset, static_cast<size_t>(region.size), cudaMemcpyHostToDevice
        );
        if (err != cudaSuccess) {
            wp::set_error_string("Warp APIC error: Failed to initialize memory region %u", region.region_id);
            return false;
        }
    }
    return true;
}

bool apic_fixup_handles_cuda(APICGraph* graph, void* dst, const void* src, size_t size)
{
    ContextGuard guard(graph->cuda_context);
    cudaError_t err = cudaMemcpy(dst, src, size, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        wp::set_error_string("Warp APIC error: Failed to restore handles: %s", cudaGetErrorString(err));
        return false;
    }
    return true;
}

// Forward declaration for a helper defined in apic.cpp; used by the
// kernel-launch / memcpy / memset dispatch in apic_rebuild_cuda_graph below.
void* apic_resolve_region_ptr(APICGraph* graph, int32_t region_id, uint64_t offset, size_t access_size);

static bool apic_cuda_select_compile_target(
    int device_arch, APICCudaArchSuffix suffix, int& target_arch, bool& use_ptx, std::string& diagnostic
);

static CUfunction apic_get_kernel_function(
    APICGraph* graph, const char* module_hash, size_t hash_len, const char* kernel_key, size_t key_len, bool is_forward
)
{
    std::string hash_str(module_hash, hash_len);
    std::string key_str(kernel_key, key_len);

    auto mod_it = graph->modules.find(hash_str);
    if (mod_it == graph->modules.end() || !mod_it->second.cuda_module) {
        wp::set_error_string("Warp APIC error: Module not loaded: %s", hash_str.c_str());
        return nullptr;
    }

    auto kern_it = graph->kernels.find(apic_kernel_map_key(hash_str, key_str));
    if (kern_it == graph->kernels.end()) {
        wp::set_error_string("Warp APIC error: Kernel not found: %s", key_str.c_str());
        return nullptr;
    }

    const APICKernel& kernel_info = kern_it->second;
    const std::string& kernel_name = is_forward ? kernel_info.forward_name : kernel_info.backward_name;
    CUfunction kernel;
    CUresult err = cuModuleGetFunction_f(&kernel, mod_it->second.cuda_module, kernel_name.c_str());
    if (err != CUDA_SUCCESS) {
        wp::set_error_string("Warp APIC error: Failed to get kernel function %s: %d", kernel_name.c_str(), err);
        return nullptr;
    }

    // Reloaded modules do not retain the live kernel's dynamic shared-memory opt-in.
    int smem_bytes = is_forward ? kernel_info.forward_smem_bytes : kernel_info.backward_smem_bytes;
    if (!wp_cuda_configure_kernel_shared_memory(kernel, smem_bytes)) {
        wp::set_error_string(
            "Warp APIC error: Failed to configure %d bytes of dynamic shared memory for kernel %s", smem_bytes,
            kernel_name.c_str()
        );
        return nullptr;
    }
    return kernel;
}

static bool apic_configure_kernel_cluster_attrs(APICGraph* graph)
{
    if (!graph)
        return true;
    if (graph->operation_count == 0 || graph->operation_stream.empty())
        return true;

    const uint8_t* ptr = graph->operation_stream.data();
    const uint8_t* end = ptr + graph->operation_stream.size();

    for (uint32_t i = 0; i < graph->operation_count && ptr < end; i++) {
        const APICOpHeader* header = reinterpret_cast<const APICOpHeader*>(ptr);

        if (header->op_type == APIC_OP_KERNEL_LAUNCH) {
            const APICLaunchRecord* rec = reinterpret_cast<const APICLaunchRecord*>(ptr);
            int cluster_dim = rec->cluster_dim > 0 ? rec->cluster_dim : 1;

            if (cluster_dim > 1) {
                const uint8_t* var_data = ptr + sizeof(APICLaunchRecord);
                const char* kernel_key = reinterpret_cast<const char*>(var_data);
                const char* module_hash = reinterpret_cast<const char*>(var_data + rec->kernel_key_len);
                CUfunction kernel = apic_get_kernel_function(
                    graph, module_hash, rec->module_hash_len, kernel_key, rec->kernel_key_len, rec->is_forward != 0
                );
                if (!kernel)
                    return false;

                if (!wp_cuda_set_kernel_cluster_attrs(kernel, cluster_dim, 1, 1)) {
                    wp::set_error_string("Warp APIC error: Failed to set cluster attributes for APIC kernel launch");
                    return false;
                }
            }
        }

        ptr += header->total_size;
    }

    return true;
}

// Replay a (sub-)stream of ops onto an already-capturing `stream`. No begin/end
// capture here: the caller (apic_rebuild_cuda_graph) owns the capture lifetime,
// so this function can recurse into IF/WHILE branch sub-streams via the same
// pause/resume mechanism the live capture_if/while path uses. `arch`/`use_ptx`
// are forwarded to the conditional helpers, which JIT the set-condition kernels.
static bool apic_replay_ops_into_cuda_capture(
    APICGraph* graph, CUstream stream, const uint8_t* op_data, size_t op_size, uint32_t op_count, int arch, bool use_ptx
)
{
    bool success = true;

    const uint8_t* ptr = op_data;
    const uint8_t* end = ptr + op_size;

    for (uint32_t i = 0; i < op_count && ptr < end && success; i++) {
        const APICOpHeader* header = reinterpret_cast<const APICOpHeader*>(ptr);
        const uint8_t* op_start = ptr;

        switch (header->op_type) {
        case APIC_OP_KERNEL_LAUNCH: {
            const APICLaunchRecord* rec = reinterpret_cast<const APICLaunchRecord*>(ptr);
            const uint8_t* var_data = ptr + sizeof(APICLaunchRecord);
            const char* kernel_key = reinterpret_cast<const char*>(var_data);
            const char* module_hash = reinterpret_cast<const char*>(var_data + rec->kernel_key_len);

            CUfunction kernel = apic_get_kernel_function(
                graph, module_hash, rec->module_hash_len, kernel_key, rec->kernel_key_len, rec->is_forward != 0
            );
            if (!kernel) {
                success = false;
                break;
            }

            const uint8_t* params_ptr = var_data + rec->kernel_key_len + rec->module_hash_len;
            const uint8_t* adj_params_ptr = params_ptr + rec->num_params * sizeof(APICLaunchParamRecord);
            // Backward kernels carry an adjoint block of the same shape; forward kernels none.
            const uint16_t adj_count = rec->is_forward ? 0u : rec->num_params;
            const APICLaunchPtrLocation* relocs = reinterpret_cast<const APICLaunchPtrLocation*>(
                adj_params_ptr + adj_count * sizeof(APICLaunchParamRecord)
            );
            const uint8_t* value_data
                = reinterpret_cast<const uint8_t*>(relocs) + rec->num_relocs * sizeof(APICLaunchPtrLocation);

            std::vector<void*> args;
            std::vector<uint8_t*> arg_storage;

            // Build launch_bounds_t<N> as args[0]. The buffer is owned by
            // arg_storage (uint8_t*) for delete[] after launch.
            {
                int ndim = rec->ndim;
                if (ndim < 1)
                    ndim = 1;
                if (ndim > APIC_LAUNCH_MAX_DIMS)
                    ndim = APIC_LAUNCH_MAX_DIMS;

                size_t size_offset = apic_detail::launch_bounds_size_offset(ndim);
                size_t coord_mult_offset = apic_detail::launch_bounds_coord_mult_offset(ndim);
                size_t bounds_alloc_size = apic_detail::launch_bounds_storage_size(ndim);

                uint8_t* bounds_buf = new uint8_t[bounds_alloc_size];
                memset(bounds_buf, 0, bounds_alloc_size);

                uint64_t shape_size = 1;
                uint32_t* shape_ptr = reinterpret_cast<uint32_t*>(bounds_buf);
                for (int d = 0; d < ndim; d++) {
                    shape_ptr[d] = rec->shape[d];
                    shape_size *= static_cast<uint64_t>(rec->shape[d]);
                }
                *reinterpret_cast<size_t*>(bounds_buf + size_offset) = rec->size;

                size_t coord_mult = 1;
                if (shape_size > 0 && rec->size > shape_size) {
                    uint64_t mult = rec->size / shape_size;
                    coord_mult = static_cast<size_t>(mult);
                }
                *reinterpret_cast<size_t*>(bounds_buf + coord_mult_offset) = coord_mult;

                args.push_back(bounds_buf);
                arg_storage.push_back(bounds_buf);
            }

            // Parse param bindings. Each binding's value blob is copied
            // verbatim from value_data, then relocations patch its pointer
            // fields with live device pointers and remapped handles. Called
            // once for forward params and once for adjoint params; the reloc
            // cursor advances naturally across both.
            const APICLaunchPtrLocation* reloc_cursor = relocs;
            auto append_bindings = [&](const uint8_t*& bindings_ptr, uint32_t count) -> bool {
                for (uint32_t j = 0; j < count; j++) {
                    const APICLaunchParamRecord* binding = reinterpret_cast<const APICLaunchParamRecord*>(bindings_ptr);
                    bindings_ptr += sizeof(APICLaunchParamRecord);

                    uint8_t* buf = new uint8_t[binding->value_size > 0 ? binding->value_size : 1]();
                    if (binding->value_size > 0)
                        memcpy(buf, value_data + binding->value_offset, binding->value_size);

                    for (uint16_t r = 0; r < binding->num_relocs; r++) {
                        const APICLaunchPtrLocation* reloc = &reloc_cursor[r];
                        uint64_t patched = 0;
                        switch (reloc->kind) {
                        case APIC_RELOC_DATA_PTR: {
                            void* resolved = apic_resolve_region_ptr(graph, reloc->region_id, reloc->region_offset, 0);
                            if (!resolved) {
                                delete[] buf;
                                wp::set_error_string(
                                    "Warp APIC error: unresolved DATA_PTR relocation (region_id=%d offset=%llu)",
                                    reloc->region_id, (unsigned long long)reloc->region_offset
                                );
                                return false;
                            }
                            patched = reinterpret_cast<uint64_t>(resolved);
                            break;
                        }
                        case APIC_RELOC_HANDLE: {
                            auto it = graph->handle_ptr_remap.find(reloc->region_offset);
                            patched = (it != graph->handle_ptr_remap.end()) ? it->second : reloc->region_offset;
                            break;
                        }
                        case APIC_RELOC_NULL:
                            patched = 0;
                            break;
                        }
                        memcpy(buf + reloc->value_byte_offset, &patched, sizeof(uint64_t));
                    }
                    reloc_cursor += binding->num_relocs;

                    args.push_back(buf);
                    arg_storage.push_back(buf);
                }
                return true;
            };

            if (!append_bindings(params_ptr, rec->num_params)
                || (!rec->is_forward && !append_bindings(adj_params_ptr, adj_count))) {
                for (uint8_t* p : arg_storage)
                    delete[] p;
                success = false;
                break;
            }

            // Replay via the same wp_cuda_launch_kernel that captured this op.
            // apic_info=nullptr is safe: g_apic_state is null during replay, so
            // the recording branch in wp_cuda_launch_kernel is a no-op.
            size_t launch_res = wp_cuda_launch_kernel(
                graph->cuda_context, kernel, rec->dim, rec->max_blocks, rec->block_dim, rec->grid_stride,
                rec->cluster_dim > 0 ? rec->cluster_dim : 1, rec->smem_bytes, args.data(), stream, /*apic_info=*/nullptr
            );
            if (launch_res != CUDA_SUCCESS)
                success = false;

            for (uint8_t* p : arg_storage)
                delete[] p;
            if (!success)
                break;
            break;
        }

        case APIC_OP_MEMCPY_H2D: {
            const APICMemcpyH2DRecord* rec = reinterpret_cast<const APICMemcpyH2DRecord*>(ptr);
            const uint8_t* src_data = ptr + sizeof(APICMemcpyH2DRecord);
            void* dst_ptr = apic_resolve_region_ptr(graph, rec->dst_region_id, rec->dst_offset, rec->size);
            if (!dst_ptr) {
                wp::set_error_string(
                    "Warp APIC error: H2D memcpy: failed to resolve dst region_id=%d offset=%llu", rec->dst_region_id,
                    (unsigned long long)rec->dst_offset
                );
                success = false;
                break;
            }
            if (!wp_memcpy_h2d(graph->cuda_context, dst_ptr, (void*)src_data, rec->size, stream))
                success = false;
            break;
        }

        case APIC_OP_MEMCPY_D2D: {
            const APICMemcpyD2DRecord* rec = reinterpret_cast<const APICMemcpyD2DRecord*>(ptr);
            void* dst = apic_resolve_region_ptr(graph, rec->dst_region_id, rec->dst_offset, rec->size);
            void* src = apic_resolve_region_ptr(graph, rec->src_region_id, rec->src_offset, rec->size);
            if (!dst || !src) {
                wp::set_error_string(
                    "Warp APIC error: D2D memcpy: failed to resolve dst region_id=%d offset=%llu / src region_id=%d "
                    "offset=%llu",
                    rec->dst_region_id, (unsigned long long)rec->dst_offset, rec->src_region_id,
                    (unsigned long long)rec->src_offset
                );
                success = false;
                break;
            }
            if (!wp_memcpy_d2d(graph->cuda_context, dst, src, rec->size, stream))
                success = false;
            break;
        }

        case APIC_OP_MEMSET: {
            const APICMemsetRecord* rec = reinterpret_cast<const APICMemsetRecord*>(ptr);
            void* dst = apic_resolve_region_ptr(graph, rec->region_id, rec->offset, rec->size);
            if (!dst) {
                wp::set_error_string(
                    "Warp APIC error: memset: failed to resolve region_id=%d offset=%llu", rec->region_id,
                    (unsigned long long)rec->offset
                );
                success = false;
                break;
            }
            if (!wp_memset_device(graph->cuda_context, dst, rec->value, rec->size, stream))
                success = false;
            break;
        }

        case APIC_OP_ALLOC:
            break;  // Allocations handled by region setup

        case APIC_OP_MEMTILE: {
            const APICMemtileRecord* rec = reinterpret_cast<const APICMemtileRecord*>(ptr);
            const void* value = ptr + sizeof(APICMemtileRecord);
            uint64_t total_bytes;
            if (!apic_mul_check(rec->count, rec->srcsize, &total_bytes)) {
                wp::set_error_string("Warp APIC error: memtile span overflow at operation %u", i);
                success = false;
                break;
            }
            void* dst = apic_resolve_region_ptr(graph, rec->region_id, rec->offset, total_bytes);
            if (!dst) {
                wp::set_error_string("Warp APIC error: memtile failed to resolve region (op %u)", i);
                success = false;
                break;
            }
            // g_apic_state is null during rebuild, so this executes (not record)
            // on the capture stream set as current above.
            wp_memtile_device(graph->cuda_context, dst, value, rec->srcsize, rec->count);
            break;
        }

        case APIC_OP_ARRAY_FILL: {
            const APICArrayFillRecord* rec = reinterpret_cast<const APICArrayFillRecord*>(ptr);
            // Larger values need capturable_tmp_alloc staging, which a rebuild cannot
            // reproduce; capture never records them.
            if (rec->value_size > WP_FILL_VALUE_INLINE_BYTES_2) {
                wp::set_error_string(
                    "Warp APIC error: array fill value of %u bytes exceeds the CUDA inline limit (op %u)",
                    rec->value_size, i
                );
                success = false;
                break;
            }
            auto resolve = [graph](int32_t region_id, uint64_t offset, uint64_t access_bytes) {
                return apic_resolve_region_ptr(graph, region_id, offset, access_bytes);
            };
            wp::indexedarray_t<void> ia;
            if (!apic_array_fill_descriptor(*rec, resolve, &ia)) {
                wp::set_error_string("Warp APIC error: array fill failed to resolve region (op %u)", i);
                success = false;
                break;
            }
            // g_apic_state is null during rebuild, so this executes (not record)
            // on the capture stream set as current above.
            wp_array_fill_device(
                graph->cuda_context, &ia, wp::ARRAY_TYPE_INDEXED, ptr + sizeof(APICArrayFillRecord),
                static_cast<int>(rec->value_size)
            );
            break;
        }

        case APIC_OP_SCAN: {
            const APICScanRecord* rec = reinterpret_cast<const APICScanRecord*>(ptr);
            size_t scalar_size = apic_type_size(rec->dtype);
            size_t src_bytes = apic_strided_access_bytes(rec->length, rec->in_stride, rec->type_len, scalar_size);
            size_t dst_bytes = apic_strided_access_bytes(rec->length, rec->out_stride, rec->type_len, scalar_size);
            void* dst = apic_resolve_region_ptr(graph, rec->dst_region_id, rec->dst_offset, dst_bytes);
            void* src = apic_resolve_region_ptr(graph, rec->src_region_id, rec->src_offset, src_bytes);
            if (!dst || !src) {
                wp::set_error_string("Warp APIC error: scan failed to resolve region (op %u)", i);
                success = false;
                break;
            }
            // g_apic_state is null during rebuild, so these execute (not record)
            // on the capture stream set as current above. Same entry points
            // wp.utils.array_scan() dispatches to. The graph's preallocated scan
            // scratch keeps them from allocating, which conditional bodies reject.
            uint64_t temp = reinterpret_cast<uint64_t>(graph->scan_temp_storage);
            size_t temp_bytes = graph->scan_temp_storage_bytes;
            bool scan_ok;
            if (rec->dtype == APIC_TYPE_INT32)
                scan_ok = wp_array_scan_int_device(
                    reinterpret_cast<uint64_t>(src), reinterpret_cast<uint64_t>(dst), static_cast<int>(rec->length),
                    rec->in_stride, rec->out_stride, rec->type_len, rec->inclusive != 0, temp, temp_bytes
                );
            else if (rec->dtype == APIC_TYPE_INT64)
                scan_ok = wp_array_scan_int64_device(
                    reinterpret_cast<uint64_t>(src), reinterpret_cast<uint64_t>(dst), static_cast<int>(rec->length),
                    rec->in_stride, rec->out_stride, rec->type_len, rec->inclusive != 0, temp, temp_bytes
                );
            else if (rec->dtype == APIC_TYPE_FLOAT32)
                scan_ok = wp_array_scan_float_device(
                    reinterpret_cast<uint64_t>(src), reinterpret_cast<uint64_t>(dst), static_cast<int>(rec->length),
                    rec->in_stride, rec->out_stride, rec->type_len, rec->inclusive != 0, temp, temp_bytes
                );
            else
                scan_ok = wp_array_scan_double_device(
                    reinterpret_cast<uint64_t>(src), reinterpret_cast<uint64_t>(dst), static_cast<int>(rec->length),
                    rec->in_stride, rec->out_stride, rec->type_len, rec->inclusive != 0, temp, temp_bytes
                );
            if (!scan_ok) {
                // The scan has already recorded the CUDA reason; do not overwrite it.
                success = false;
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

            void* input_a = apic_resolve_region_ptr(graph, rec->input_a_region_id, rec->input_a_offset, input_a_bytes);
            void* input_b = is_inner
                ? apic_resolve_region_ptr(graph, rec->input_b_region_id, rec->input_b_offset, input_b_bytes)
                : nullptr;
            void* output = apic_resolve_region_ptr(graph, rec->output_region_id, rec->output_offset, output_bytes);
            if (!input_a || !output || (is_inner && !input_b)) {
                wp::set_error_string("Warp APIC error: reduction failed to resolve region (op %u)", i);
                success = false;
                break;
            }

            // Reissue the CUB entry points while stream capture is active to
            // record native graph nodes. GPU work runs only at graph launch.
            if (rec->kind == APIC_REDUCTION_SUM) {
                if (rec->dtype == APIC_TYPE_FLOAT32)
                    success = wp_array_sum_float_device(
                        reinterpret_cast<uint64_t>(input_a), reinterpret_cast<uint64_t>(output),
                        static_cast<int>(rec->count), rec->input_a_stride, rec->type_len
                    );
                else
                    success = wp_array_sum_double_device(
                        reinterpret_cast<uint64_t>(input_a), reinterpret_cast<uint64_t>(output),
                        static_cast<int>(rec->count), rec->input_a_stride, rec->type_len
                    );
            } else if (rec->kind == APIC_REDUCTION_INNER_ACCUM_DOUBLE) {
                success = wp_array_inner_float_accum_double_device(
                    reinterpret_cast<uint64_t>(input_a), reinterpret_cast<uint64_t>(input_b),
                    reinterpret_cast<uint64_t>(output), static_cast<int>(rec->count), rec->input_a_stride,
                    rec->input_b_stride, rec->type_len
                );
            } else {
                if (rec->dtype == APIC_TYPE_FLOAT32)
                    success = wp_array_inner_float_device(
                        reinterpret_cast<uint64_t>(input_a), reinterpret_cast<uint64_t>(input_b),
                        reinterpret_cast<uint64_t>(output), static_cast<int>(rec->count), rec->input_a_stride,
                        rec->input_b_stride, rec->type_len
                    );
                else
                    success = wp_array_inner_double_device(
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
            void* keys = apic_resolve_region_ptr(graph, rec->keys_region_id, rec->keys_offset, keys_bytes);
            void* values = apic_resolve_region_ptr(graph, rec->values_region_id, rec->values_offset, values_bytes);
            void* segstart
                = apic_resolve_region_ptr(graph, rec->segstart_region_id, rec->segstart_offset, segstart_bytes);
            void* segend = apic_resolve_region_ptr(graph, rec->segend_region_id, rec->segend_offset, segend_bytes);
            if (!keys || !values || !segstart || !segend) {
                wp::set_error_string("Warp APIC error: segmented-sort failed to resolve region (op %u)", i);
                success = false;
                break;
            }
            // g_apic_state is null during rebuild, so these execute (not record)
            // on the capture stream set as current above.
            if (rec->dtype == APIC_TYPE_INT32)
                success = wp_segmented_sort_pairs_int_device(
                    reinterpret_cast<uint64_t>(keys), reinterpret_cast<uint64_t>(values), static_cast<int>(rec->count),
                    reinterpret_cast<uint64_t>(segstart), reinterpret_cast<uint64_t>(segend),
                    static_cast<int>(rec->num_segments)
                );
            else
                success = wp_segmented_sort_pairs_float_device(
                    reinterpret_cast<uint64_t>(keys), reinterpret_cast<uint64_t>(values), static_cast<int>(rec->count),
                    reinterpret_cast<uint64_t>(segstart), reinterpret_cast<uint64_t>(segend),
                    static_cast<int>(rec->num_segments)
                );
            break;
        }

        case APIC_OP_RADIX_SORT: {
            const APICRadixSortRecord* rec = reinterpret_cast<const APICRadixSortRecord*>(ptr);
            size_t key_size = apic_type_size(rec->dtype);
            size_t keys_bytes = static_cast<size_t>(2) * rec->count * key_size;
            size_t values_bytes = static_cast<size_t>(2) * rec->count * static_cast<size_t>(rec->value_size);
            void* keys = apic_resolve_region_ptr(graph, rec->keys_region_id, rec->keys_offset, keys_bytes);
            void* values = apic_resolve_region_ptr(graph, rec->values_region_id, rec->values_offset, values_bytes);
            if (!keys || !values) {
                wp::set_error_string("Warp APIC error: radix-sort failed to resolve region (op %u)", i);
                success = false;
                break;
            }
            // g_apic_state is null during rebuild, so these execute (not record)
            // on the capture stream set as current above.
            if (rec->dtype == APIC_TYPE_INT32)
                success = wp_radix_sort_pairs_int_device(
                    reinterpret_cast<uint64_t>(keys), reinterpret_cast<uint64_t>(values), static_cast<int>(rec->count),
                    rec->begin_bit, rec->end_bit, rec->value_size
                );
            else if (rec->dtype == APIC_TYPE_UINT32)
                success = wp_radix_sort_pairs_uint_device(
                    reinterpret_cast<uint64_t>(keys), reinterpret_cast<uint64_t>(values), static_cast<int>(rec->count),
                    rec->begin_bit, rec->end_bit, rec->value_size
                );
            else if (rec->dtype == APIC_TYPE_INT64)
                success = wp_radix_sort_pairs_int64_device(
                    reinterpret_cast<uint64_t>(keys), reinterpret_cast<uint64_t>(values), static_cast<int>(rec->count),
                    rec->begin_bit, rec->end_bit, rec->value_size
                );
            else if (rec->dtype == APIC_TYPE_UINT64)
                success = wp_radix_sort_pairs_uint64_device(
                    reinterpret_cast<uint64_t>(keys), reinterpret_cast<uint64_t>(values), static_cast<int>(rec->count),
                    rec->begin_bit, rec->end_bit, rec->value_size
                );
            else if (rec->dtype == APIC_TYPE_FLOAT32)
                success = wp_radix_sort_pairs_float_device(
                    reinterpret_cast<uint64_t>(keys), reinterpret_cast<uint64_t>(values), static_cast<int>(rec->count),
                    rec->begin_bit, rec->end_bit, rec->value_size
                );
            else
                success = wp_radix_sort_pairs_double_device(
                    reinterpret_cast<uint64_t>(keys), reinterpret_cast<uint64_t>(values), static_cast<int>(rec->count),
                    rec->begin_bit, rec->end_bit, rec->value_size
                );
            break;
        }

        case APIC_OP_RUNLENGTH_ENCODE: {
            const APICRunlengthEncodeRecord* rec = reinterpret_cast<const APICRunlengthEncodeRecord*>(ptr);
            size_t n = rec->value_count;
            size_t in_bytes = n * sizeof(int32_t);
            void* values = apic_resolve_region_ptr(graph, rec->values_region_id, rec->values_offset, in_bytes);
            // run_values / run_lengths hold up to value_count entries.
            void* run_values
                = apic_resolve_region_ptr(graph, rec->run_values_region_id, rec->run_values_offset, in_bytes);
            void* run_lengths
                = apic_resolve_region_ptr(graph, rec->run_lengths_region_id, rec->run_lengths_offset, in_bytes);
            void* run_count
                = apic_resolve_region_ptr(graph, rec->run_count_region_id, rec->run_count_offset, sizeof(int32_t));
            if (!values || !run_values || !run_lengths || !run_count) {
                wp::set_error_string("Warp APIC error: runlength-encode failed to resolve region (op %u)", i);
                success = false;
                break;
            }
            // g_apic_state is null during rebuild, so this executes (not record)
            // on the capture stream set as current above.
            success = wp_runlength_encode_int_device(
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
                ? apic_resolve_region_ptr(graph, rec->tpl_nnz_region_id, rec->tpl_nnz_offset, sizeof(int32_t))
                : nullptr;
            void* tpl_rows = apic_resolve_region_ptr(graph, rec->tpl_rows_region_id, rec->tpl_rows_offset, int_bytes);
            void* tpl_columns
                = apic_resolve_region_ptr(graph, rec->tpl_columns_region_id, rec->tpl_columns_offset, int_bytes);
            void* tpl_values = rec->tpl_values_region_id >= 0
                ? apic_resolve_region_ptr(graph, rec->tpl_values_region_id, rec->tpl_values_offset, values_bytes)
                : nullptr;
            void* summed_block_offsets = apic_resolve_region_ptr(
                graph, rec->summed_block_offsets_region_id, rec->summed_block_offsets_offset, int_bytes
            );
            void* summed_block_indices = apic_resolve_region_ptr(
                graph, rec->summed_block_indices_region_id, rec->summed_block_indices_offset, int_bytes
            );
            void* bsr_offsets
                = apic_resolve_region_ptr(graph, rec->bsr_offsets_region_id, rec->bsr_offsets_offset, rowp1_bytes);
            void* bsr_row_counts = rec->bsr_row_counts_region_id >= 0
                ? apic_resolve_region_ptr(
                      graph, rec->bsr_row_counts_region_id, rec->bsr_row_counts_offset,
                      static_cast<size_t>(rec->row_count) * sizeof(int32_t)
                  )
                : nullptr;
            void* bsr_columns
                = apic_resolve_region_ptr(graph, rec->bsr_columns_region_id, rec->bsr_columns_offset, int_bytes);
            if (!tpl_rows || !tpl_columns || !summed_block_offsets || !summed_block_indices || !bsr_offsets
                || !bsr_columns || (rec->tpl_nnz_region_id >= 0 && !tpl_nnz)
                || (rec->tpl_values_region_id >= 0 && !tpl_values)
                || (rec->bsr_row_counts_region_id >= 0 && !bsr_row_counts)) {
                wp::set_error_string("Warp APIC error: bsr-from-triplets failed to resolve region (op %u)", i);
                success = false;
                break;
            }
            // Reissue the native topology builder while reconstruction capture
            // is active. Its CUB scratch allocations become graph-memory nodes.
            success = wp_bsr_matrix_from_triplets_device(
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
            void* bsr_offsets
                = apic_resolve_region_ptr(graph, rec->bsr_offsets_region_id, rec->bsr_offsets_offset, rowp1_bytes);
            void* bsr_row_counts = rec->bsr_row_counts_region_id >= 0
                ? apic_resolve_region_ptr(
                      graph, rec->bsr_row_counts_region_id, rec->bsr_row_counts_offset,
                      static_cast<size_t>(rec->row_count) * sizeof(int32_t)
                  )
                : nullptr;
            void* bsr_columns
                = apic_resolve_region_ptr(graph, rec->bsr_columns_region_id, rec->bsr_columns_offset, int_bytes);
            void* t_offsets = apic_resolve_region_ptr(
                graph, rec->transposed_offsets_region_id, rec->transposed_offsets_offset, colp1_bytes
            );
            void* t_row_counts = rec->transposed_row_counts_region_id >= 0
                ? apic_resolve_region_ptr(
                      graph, rec->transposed_row_counts_region_id, rec->transposed_row_counts_offset,
                      static_cast<size_t>(rec->col_count) * sizeof(int32_t)
                  )
                : nullptr;
            // The transposed-columns span is the destination's capacity
            // (t_offsets[col_count]), which is device memory that must NOT be
            // dereferenced here during the active rebuild capture, and
            // which may be smaller than the source's nnz upper bound. Resolve it
            // with a minimal span; the device transpose bounds its own accesses
            // by the capacity offsets. The block-index buffer doubles as CUB
            // sort scratch (DoubleBuffer key halves span 2*nnz entries), so
            // resolve it with the full scratch span.
            void* t_columns = apic_resolve_region_ptr(
                graph, rec->transposed_columns_region_id, rec->transposed_columns_offset, sizeof(int32_t)
            );
            void* block_indices = apic_resolve_region_ptr(
                graph, rec->block_indices_region_id, rec->block_indices_offset, 2 * int_bytes
            );
            void* status = rec->status_region_id >= 0
                ? apic_resolve_region_ptr(graph, rec->status_region_id, rec->status_offset, sizeof(int32_t))
                : nullptr;
            if (!bsr_offsets || !bsr_columns || !t_offsets || !t_columns || !block_indices
                || (rec->bsr_row_counts_region_id >= 0 && !bsr_row_counts)
                || (rec->transposed_row_counts_region_id >= 0 && !t_row_counts)
                || (rec->status_region_id >= 0 && !status)) {
                wp::set_error_string("Warp APIC error: bsr-transpose failed to resolve region (op %u)", i);
                success = false;
                break;
            }
            // g_apic_state is null during rebuild, so this executes (not record)
            // on the capture stream set as current above.
            success = wp_bsr_transpose_device(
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
            void* offsets = apic_resolve_region_ptr(graph, rec->offsets_region_id, rec->offsets_offset, rowp1_bytes);
            void* row_counts = rec->row_counts_region_id >= 0
                ? apic_resolve_region_ptr(
                      graph, rec->row_counts_region_id, rec->row_counts_offset,
                      static_cast<size_t>(rec->row_count) * sizeof(int32_t)
                  )
                : nullptr;
            void* columns = rec->columns_region_id >= 0
                ? apic_resolve_region_ptr(graph, rec->columns_region_id, rec->columns_offset, nnz * sizeof(int32_t))
                : nullptr;
            void* values = rec->values_region_id >= 0
                ? apic_resolve_region_ptr(graph, rec->values_region_id, rec->values_offset, values_bytes)
                : nullptr;
            if (!offsets || (nnz > 0 && !columns) || (rec->row_counts_region_id >= 0 && !row_counts)
                || (rec->values_region_id >= 0 && !values)) {
                wp::set_error_string("Warp APIC error: bsr-compress failed to resolve region (op %u)", i);
                success = false;
                break;
            }
            // g_apic_state is null during rebuild, so this executes (not record)
            // on the capture stream set as current above. Unlike the CPU replay,
            // the row ranges are device memory that cannot be checked against
            // the recorded storage here.
            success = wp_bsr_compress_inplace_device(
                rec->row_count, rec->col_count, rec->block_size, rec->scalar_size_in_bytes, rec->scalar_type,
                rec->nnz_upper_bound, rec->prune_numerical_zeros != 0, rec->scalar_zero_mask, rec->make_compact != 0,
                reinterpret_cast<int*>(offsets), reinterpret_cast<int*>(row_counts), reinterpret_cast<int*>(columns),
                values, rec->compress_values != 0
            );
            break;
        }

        case APIC_OP_IF: {
            const APICCondRecord* rec = reinterpret_cast<const APICCondRecord*>(ptr);
            const uint8_t* branch_a = ptr + sizeof(APICCondRecord);
            const uint8_t* branch_b = branch_a + rec->branch_a_size;

            void* cond_ptr = apic_resolve_region_ptr(graph, rec->cond_region_id, rec->cond_offset, sizeof(int32_t));
            if (!cond_ptr) {
                wp::set_error_string("Warp APIC error: if failed to resolve condition region (op %u)", i);
                success = false;
                break;
            }

            // Insert the conditional node(s), then populate each branch body by
            // redirecting the same stream's capture into it -- the exact mechanism
            // the live capture_if uses (pause the outer capture, resume into the
            // body graph, replay the branch sub-stream, pause, check, then resume
            // the outer capture).
            void* graph_on_true = nullptr;
            void* graph_on_false = nullptr;
            if (!wp_cuda_graph_insert_if_else(
                    graph->cuda_context, (void*)stream, arch, use_ptx, reinterpret_cast<int*>(cond_ptr),
                    rec->branch_a_size > 0 ? &graph_on_true : nullptr,
                    rec->branch_b_size > 0 ? &graph_on_false : nullptr
                )) {
                success = false;
                break;
            }

            void* outer_graph = nullptr;
            if (!wp_cuda_graph_pause_capture(graph->cuda_context, (void*)stream, &outer_graph)) {
                success = false;
                break;
            }

            void* tmp = nullptr;
            if (success && rec->branch_a_size > 0) {
                if (!wp_cuda_graph_resume_capture(graph->cuda_context, (void*)stream, graph_on_true)
                    || !apic_replay_ops_into_cuda_capture(
                        graph, stream, branch_a, rec->branch_a_size, rec->branch_a_op_count, arch, use_ptx
                    )
                    || !wp_cuda_graph_pause_capture(graph->cuda_context, (void*)stream, &tmp)
                    || !wp_cuda_graph_check_conditional_body(graph_on_true)) {
                    success = false;
                }
            }
            if (success && rec->branch_b_size > 0) {
                if (!wp_cuda_graph_resume_capture(graph->cuda_context, (void*)stream, graph_on_false)
                    || !apic_replay_ops_into_cuda_capture(
                        graph, stream, branch_b, rec->branch_b_size, rec->branch_b_op_count, arch, use_ptx
                    )
                    || !wp_cuda_graph_pause_capture(graph->cuda_context, (void*)stream, &tmp)
                    || !wp_cuda_graph_check_conditional_body(graph_on_false)) {
                    success = false;
                }
            }

            // Always resume the outer capture so the caller's end_capture has a
            // capturing stream to close, even on a mid-branch failure.
            if (!wp_cuda_graph_resume_capture(graph->cuda_context, (void*)stream, outer_graph))
                success = false;
            break;
        }

        case APIC_OP_WHILE: {
            const APICCondRecord* rec = reinterpret_cast<const APICCondRecord*>(ptr);
            const uint8_t* body = ptr + sizeof(APICCondRecord);

            void* cond_ptr = apic_resolve_region_ptr(graph, rec->cond_region_id, rec->cond_offset, sizeof(int32_t));
            if (!cond_ptr) {
                wp::set_error_string("Warp APIC error: while failed to resolve condition region (op %u)", i);
                success = false;
                break;
            }

            // Mirror the live capture_while: insert the while node, capture the
            // body into its body graph, then set_condition re-evaluates the
            // condition after each iteration (the body updates it).
            void* body_graph = nullptr;
            uint64_t cond_handle = 0;
            if (!wp_cuda_graph_insert_while(
                    graph->cuda_context, (void*)stream, arch, use_ptx, reinterpret_cast<int*>(cond_ptr), &body_graph,
                    &cond_handle
                )) {
                success = false;
                break;
            }

            void* outer_graph = nullptr;
            if (!wp_cuda_graph_pause_capture(graph->cuda_context, (void*)stream, &outer_graph)) {
                success = false;
                break;
            }

            void* tmp = nullptr;
            if (success && rec->branch_a_size > 0) {
                if (!wp_cuda_graph_resume_capture(graph->cuda_context, (void*)stream, body_graph)
                    || !apic_replay_ops_into_cuda_capture(
                        graph, stream, body, rec->branch_a_size, rec->branch_a_op_count, arch, use_ptx
                    )
                    || !wp_cuda_graph_set_condition(
                        graph->cuda_context, (void*)stream, arch, use_ptx, reinterpret_cast<int*>(cond_ptr), cond_handle
                    )
                    || !wp_cuda_graph_pause_capture(graph->cuda_context, (void*)stream, &tmp)
                    || !wp_cuda_graph_check_conditional_body(body_graph)) {
                    success = false;
                }
            }

            if (!wp_cuda_graph_resume_capture(graph->cuda_context, (void*)stream, outer_graph))
                success = false;
            break;
        }

        default:
            wp::set_error_string("Warp APIC error: Unknown operation type: %d", header->op_type);
            success = false;
            break;
        }

        ptr = op_start + header->total_size;
    }

    return success;
}

static bool apic_cuda_graph_requires_helper_target(const APICGraph* graph)
{
    if (graph->operation_count == 0 || graph->operation_stream.empty())
        return false;

    const uint8_t* ptr = graph->operation_stream.data();
    const uint8_t* end = ptr + graph->operation_stream.size();

    // Nested conditionals necessarily have a top-level IF or WHILE ancestor,
    // so scanning the validated outer stream is sufficient.
    for (uint32_t i = 0; i < graph->operation_count && ptr < end; ++i) {
        const APICOpHeader* header = reinterpret_cast<const APICOpHeader*>(ptr);
        if (header->op_type == APIC_OP_IF || header->op_type == APIC_OP_WHILE)
            return true;
        ptr += header->total_size;
    }
    return false;
}

// Finds the largest temporary storage any scan op needs, including scans nested
// in IF/WHILE bodies. The operation stream has already been validated.
static bool apic_max_scan_temp_storage_size(
    APICGraph* graph, const uint8_t* op_data, size_t op_size, uint32_t op_count, size_t& max_bytes
)
{
    const uint8_t* ptr = op_data;
    const uint8_t* end = ptr + op_size;

    for (uint32_t i = 0; i < op_count && ptr < end; ++i) {
        const APICOpHeader* header = reinterpret_cast<const APICOpHeader*>(ptr);

        if (header->op_type == APIC_OP_SCAN) {
            const APICScanRecord* rec = reinterpret_cast<const APICScanRecord*>(ptr);
            int len = static_cast<int>(rec->length);
            size_t bytes = 0;
            bool ok;
            if (rec->dtype == APIC_TYPE_INT32)
                ok = wp_array_scan_int_device_temp_storage_size(graph->cuda_context, len, &bytes);
            else if (rec->dtype == APIC_TYPE_INT64)
                ok = wp_array_scan_int64_device_temp_storage_size(graph->cuda_context, len, &bytes);
            else if (rec->dtype == APIC_TYPE_FLOAT32)
                ok = wp_array_scan_float_device_temp_storage_size(graph->cuda_context, len, &bytes);
            else
                ok = wp_array_scan_double_device_temp_storage_size(graph->cuda_context, len, &bytes);
            if (!ok)
                return false;
            max_bytes = std::max(max_bytes, bytes);
        } else if (header->op_type == APIC_OP_IF || header->op_type == APIC_OP_WHILE) {
            const APICCondRecord* rec = reinterpret_cast<const APICCondRecord*>(ptr);
            const uint8_t* branch_a = ptr + sizeof(APICCondRecord);
            const uint8_t* branch_b = branch_a + rec->branch_a_size;
            if (!apic_max_scan_temp_storage_size(graph, branch_a, rec->branch_a_size, rec->branch_a_op_count, max_bytes)
                || !apic_max_scan_temp_storage_size(
                    graph, branch_b, rec->branch_b_size, rec->branch_b_op_count, max_bytes
                ))
                return false;
        }

        ptr += header->total_size;
    }
    return true;
}

// Allocates the scratch shared by the graph's scan ops. Must run outside capture.
static bool apic_prepare_scan_temp_storage(APICGraph* graph)
{
    size_t required = 0;
    if (!apic_max_scan_temp_storage_size(
            graph, graph->operation_stream.data(), graph->operation_stream.size(), graph->operation_count, required
        ))
        return false;

    if (required <= graph->scan_temp_storage_bytes)
        return true;

    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, required);
    if (err != cudaSuccess) {
        wp::set_error_string(
            "Warp APIC error: Failed to allocate %llu bytes of scan scratch: %d", (unsigned long long)required, err
        );
        return false;
    }
    if (graph->scan_temp_storage)
        release_or_defer(ReleaseKind::DeviceFree, graph->cuda_context, (uint64_t)graph->scan_temp_storage);
    graph->scan_temp_storage = ptr;
    graph->scan_temp_storage_bytes = required;
    return true;
}

static bool apic_rebuild_cuda_graph(APICGraph* graph, CUstream stream)
{
    // The shared graph loader guarantees graph->operations_validated is true.
    if (graph->cuda_graph_exec) {
        cudaGraphExecDestroy((cudaGraphExec_t)graph->cuda_graph_exec);
        graph->cuda_graph_exec = nullptr;
    }
    if (graph->cuda_graph) {
        cudaGraphDestroy((cudaGraph_t)graph->cuda_graph);
        graph->cuda_graph = nullptr;
    }

    if (!apic_configure_kernel_cluster_attrs(graph))
        return false;

    if (!apic_prepare_scan_temp_storage(graph))
        return false;

    int helper_target_arch = 0;
    bool helper_use_ptx = false;
    if (apic_cuda_graph_requires_helper_target(graph)) {
        ContextInfo* context_info = get_context_info(static_cast<CUcontext>(graph->cuda_context));
        if (!context_info || !context_info->device_info) {
            wp::set_error_string(
                "Warp APIC error: could not determine the guest CUDA architecture for conditional helper kernels"
            );
            return false;
        }

        std::string target_diagnostic;
        if (!apic_cuda_select_compile_target(
                context_info->device_info->arch, APIC_CUDA_ARCH_SUFFIX_NONE, helper_target_arch, helper_use_ptx,
                target_diagnostic
            )) {
            wp::set_error_string(
                "Warp APIC error: could not select the CUDA target for conditional helper kernels: %s",
                target_diagnostic.c_str()
            );
            return false;
        }
    }

    // Use Warp's capture management (not a raw cudaStreamBeginCapture) so the
    // allocator knows a capture is active. Extended ops (reduction/sort/bsr) allocate
    // CUB scratch during capture; the allocator only routes those allocs/frees
    // to graph memory nodes when it sees an active Warp capture, otherwise it
    // would cudaFreeAsync on the null stream and invalidate the capture.
    if (!wp_cuda_graph_begin_capture(graph->cuda_context, (void*)stream, 0, WP_CUDA_GRAPH_CAPTURE_MODE_THREAD_LOCAL)) {
        return false;
    }

    // Extended ops (REDUCTION/SCAN/SORT/RUNLENGTH/BSR/MEMTILE) issue their kernels on the
    // context's current stream rather than the passed stream. Point the current
    // stream at the capture stream so they are recorded into the graph, then
    // restore it after the replay loop.
    void* prev_current_stream = wp_cuda_context_get_stream(graph->cuda_context);
    wp_cuda_context_set_stream(graph->cuda_context, (void*)stream, 0);

    // The target policy is needed only by IF/WHILE conditional helper kernels.
    bool success = apic_replay_ops_into_cuda_capture(
        graph, stream, graph->operation_stream.data(), graph->operation_stream.size(), graph->operation_count,
        helper_target_arch, helper_use_ptx
    );

    wp_cuda_context_set_stream(graph->cuda_context, prev_current_stream, 0);

    cudaGraph_t captured_graph = nullptr;
    if (!wp_cuda_graph_end_capture(graph->cuda_context, (void*)stream, (void**)&captured_graph)) {
        // wp_cuda_graph_end_capture terminates the capture on failure.
        return false;
    }

    if (!success) {
        if (captured_graph)
            cudaGraphDestroy(captured_graph);
        return false;
    }

    graph->cuda_graph = (CUgraph)captured_graph;
    return true;
}

// ============================================================================
// CUDA-side graph load setup (called from apic_load_graph_from_image in apic.cpp)
// ============================================================================

static bool apic_init_cuda_graph_memory(APICGraph* graph, void* context, const uint8_t* memory_ptr, size_t memory_size)
{
    ContextGuard guard(context);

    for (auto& pair : graph->regions) {
        void* device_ptr = nullptr;
        cudaError_t err = cudaMalloc(&device_ptr, pair.second.size);
        if (err != cudaSuccess) {
            wp::set_error_string(
                "Warp APIC error: Failed to allocate %llu bytes: %d", (unsigned long long)pair.second.size, err
            );
            return false;
        }
        pair.second.ptr = device_ptr;
    }

    if (memory_ptr && !apic_init_memory(memory_ptr, memory_size, graph)) {
        return false;
    }

    cudaDeviceSynchronize();
    return true;
}

static const char* apic_cuda_fallback_reason_string(APICCudaFallbackReason reason)
{
    switch (reason) {
    case APIC_CUDA_FALLBACK_SOURCE_UNAVAILABLE:
        return "generated source is unavailable";
    case APIC_CUDA_FALLBACK_EXTERNAL_INCLUDES:
        return "the module requires external CUDA include directories that are not packaged";
    case APIC_CUDA_FALLBACK_LLVM_CUDA:
        return "the module was built with the unsupported LLVM CUDA backend";
    case APIC_CUDA_FALLBACK_LINK_INPUTS:
        return "the module requires LTO-IR or fatbin link inputs that are not packaged";
    case APIC_CUDA_FALLBACK_EXPORT_FAILED:
        return "capture_save could not export the generated source";
    case APIC_CUDA_FALLBACK_RECIPE_UNAVAILABLE:
        return "the exact CUDA compile recipe is unavailable";
    default:
        return "source fallback is unavailable";
    }
}

static std::string apic_join_diagnostics(const std::vector<std::string>& diagnostics)
{
    std::ostringstream message;
    for (size_t i = 0; i < diagnostics.size(); ++i) {
        if (i)
            message << "; ";
        message << diagnostics[i];
    }
    return message.str();
}

static bool apic_cuda_select_compile_target(
    int device_arch, APICCudaArchSuffix suffix, int& target_arch, bool& use_ptx, std::string& diagnostic
)
{
    int count = 0;
    nvrtcResult result = nvrtcGetNumSupportedArchs(&count);
    if (result != NVRTC_SUCCESS || count <= 0) {
        diagnostic = std::string("NVRTC architecture query failed: ") + nvrtcGetErrorString(result);
        return false;
    }
    std::vector<int> supported(count);
    result = nvrtcGetSupportedArchs(supported.data());
    if (result != NVRTC_SUCCESS) {
        diagnostic = std::string("NVRTC architecture query failed: ") + nvrtcGetErrorString(result);
        return false;
    }
    std::sort(supported.begin(), supported.end());

    const bool exact_supported = std::binary_search(supported.begin(), supported.end(), device_arch);
    if (suffix == APIC_CUDA_ARCH_SUFFIX_A) {
        if (device_arch < 90 || !exact_supported) {
            diagnostic = "the architecture-specific recipe requires NVRTC support for the exact guest architecture sm_"
                + std::to_string(device_arch) + "a";
            return false;
        }
        target_arch = device_arch;
        use_ptx = false;
        return true;
    }

    if (suffix == APIC_CUDA_ARCH_SUFFIX_F) {
#if CUDA_VERSION < 12090
        diagnostic = "the family-specific recipe requires CUDA 12.9 or newer";
        return false;
#else
        if (device_arch < 100) {
            diagnostic
                = "the family-specific recipe cannot target guest architecture sm_" + std::to_string(device_arch);
            return false;
        }
        target_arch = 0;
        for (int candidate : supported) {
            if (candidate <= device_arch && candidate / 10 == device_arch / 10)
                target_arch = candidate;
        }
        if (!target_arch) {
            diagnostic = "NVRTC has no target in the guest GPU family for sm_" + std::to_string(device_arch) + "f";
            return false;
        }
        use_ptx = target_arch != device_arch;
        return true;
#endif
    }

    if (exact_supported) {
        target_arch = device_arch;
        use_ptx = false;
        return true;
    }
    target_arch = 0;
    for (int candidate : supported) {
        if (candidate <= device_arch)
            target_arch = candidate;
    }
    if (!target_arch) {
        diagnostic = "NVRTC has no target compatible with guest architecture sm_" + std::to_string(device_arch);
        return false;
    }
    use_ptx = true;
    return true;
}

static std::string
apic_cuda_cache_path(const std::string& modules_dir, const APICModule& module, int target_arch, bool use_ptx)
{
    int nvrtc_major = 0;
    int nvrtc_minor = 0;
    nvrtcVersion(&nvrtc_major, &nvrtc_minor);
    std::string key = module.module_hash;
    key.push_back('\0');
    key += module.binary_digest;
    key.push_back('\0');
    key += module.source_digest;
    key.push_back('\0');
    key += WP_VERSION_STRING;
    key.push_back('\0');
    key += std::to_string(nvrtc_major) + "." + std::to_string(nvrtc_minor);
    key.push_back('\0');
    key += std::to_string(target_arch);
    key.push_back(static_cast<char>(module.compile_recipe.arch_suffix));
    key.push_back(use_ptx ? 'p' : 'c');
    key.append(
        reinterpret_cast<const char*>(&module.compile_recipe),
        reinterpret_cast<const char*>(&module.compile_recipe) + sizeof(module.compile_recipe)
    );
    const std::string digest = apic_sha256_hex(reinterpret_cast<const uint8_t*>(key.data()), key.size());
    const char* suffix = module.compile_recipe.arch_suffix == APIC_CUDA_ARCH_SUFFIX_A
        ? "a"
        : (module.compile_recipe.arch_suffix == APIC_CUDA_ARCH_SUFFIX_F ? "f" : "");
    std::filesystem::path path(modules_dir);
    path /= "apic_guest_" + digest + ".sm" + std::to_string(target_arch) + suffix + (use_ptx ? ".ptx" : ".cubin");
    return path.string();
}

static bool apic_publish_cuda_cache(const std::string& path, const std::vector<uint8_t>& data)
{
    static std::atomic<uint64_t> sequence { 0 };
#ifdef _WIN32
    const int process_id = _getpid();
#else
    const int process_id = getpid();
#endif
    const uint64_t thread_id = std::hash<std::thread::id> {}(std::this_thread::get_id());
    const uint64_t nonce = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::string temporary_path = path + ".tmp." + std::to_string(process_id) + "." + std::to_string(thread_id)
        + "." + std::to_string(nonce) + "." + std::to_string(sequence.fetch_add(1));

    FILE* file = fopen(temporary_path.c_str(), "wb");
    if (!file)
        return false;
    const bool wrote = data.empty() || fwrite(data.data(), 1, data.size(), file) == data.size();
    const bool closed = fclose(file) == 0;
    if (!wrote || !closed) {
        std::error_code ignored;
        std::filesystem::remove(temporary_path, ignored);
        return false;
    }

    std::error_code error;
    std::filesystem::rename(temporary_path, path, error);
    if (error) {
        // A concurrent loader may have won publication. Keep its usable entry;
        // replace only an unloadable file on the next load.
        std::filesystem::remove(temporary_path, error);
        return std::filesystem::is_regular_file(path, error);
    }
    return true;
}

static bool apic_load_cuda_module(
    void* context, const std::string& modules_dir, const char* warp_include_dir, APICModule& module, int device_arch
)
{
    // Preserve the original packaged-module loading path for saves that did
    // not opt into source fallback. Metadata validation requires all artifact
    // fields to be empty when the binary digest is absent.
    if (module.binary_digest.empty()) {
        std::string binary_path = modules_dir + "/" + module.cubin_filename;
#ifdef _WIN32
        std::replace(binary_path.begin(), binary_path.end(), '/', '\\');
#endif
        module.cuda_module = static_cast<CUmodule>(wp_cuda_load_module(context, binary_path.c_str()));
        if (!module.cuda_module) {
            wp::set_error_string("Warp APIC error: Failed to load module %s", binary_path.c_str());
            return false;
        }
        return true;
    }

    std::vector<std::string> diagnostics;
    std::filesystem::path packaged_path(modules_dir);
    packaged_path /= module.cubin_filename;
    std::vector<uint8_t> packaged_data;
    if (!apic_read_file(packaged_path.string().c_str(), packaged_data)) {
        diagnostics.push_back("packaged binary " + packaged_path.string() + " was not found");
    } else if (apic_sha256_hex(packaged_data.data(), packaged_data.size()) != module.binary_digest) {
        diagnostics.push_back("packaged binary " + packaged_path.string() + " failed its SHA-256 check");
    } else {
        std::string load_diagnostic;
        if (apic_cuda_load_module_data(
                context, packaged_data.data(), packaged_data.size(), module.binary_kind == APIC_CUDA_BINARY_PTX,
                &module.cuda_module, load_diagnostic
            )) {
            return true;
        }
        diagnostics.push_back("packaged binary was rejected: " + load_diagnostic);
    }

    if (module.fallback_reason != APIC_CUDA_FALLBACK_AVAILABLE) {
        diagnostics.push_back(apic_cuda_fallback_reason_string(module.fallback_reason));
        wp::set_error_string(
            "Warp APIC error: APIC failed to resolve CUDA module %s: %s", module.module_name.c_str(),
            apic_join_diagnostics(diagnostics).c_str()
        );
        return false;
    }

    int target_arch = 0;
    bool use_ptx = false;
    std::string target_diagnostic;
    if (!apic_cuda_select_compile_target(
            device_arch, static_cast<APICCudaArchSuffix>(module.compile_recipe.arch_suffix), target_arch, use_ptx,
            target_diagnostic
        )) {
        diagnostics.push_back(target_diagnostic);
        wp::set_error_string(
            "Warp APIC error: APIC failed to resolve CUDA module %s: %s", module.module_name.c_str(),
            apic_join_diagnostics(diagnostics).c_str()
        );
        return false;
    }

    const std::string cache_path = apic_cuda_cache_path(modules_dir, module, target_arch, use_ptx);
    std::vector<uint8_t> cache_data;
    bool cache_was_unloadable = false;
    if (apic_read_file(cache_path.c_str(), cache_data)) {
        std::string load_diagnostic;
        if (apic_cuda_load_module_data(
                context, cache_data.data(), cache_data.size(), use_ptx, &module.cuda_module, load_diagnostic
            )) {
            return true;
        }
        cache_was_unloadable = true;
        diagnostics.push_back("cached guest binary was rejected: " + load_diagnostic);
    }

    if (!warp_include_dir || !warp_include_dir[0]) {
        diagnostics.push_back(
            "source fallback is available, but wp_apic_load_graph_ex() was not given the Warp native include directory"
        );
        wp::set_error_string(
            "Warp APIC error: APIC failed to resolve CUDA module %s: %s", module.module_name.c_str(),
            apic_join_diagnostics(diagnostics).c_str()
        );
        return false;
    }

    std::filesystem::path source_path(modules_dir);
    source_path /= module.source_filename;
    std::vector<uint8_t> source_data;
    if (!apic_read_file(source_path.string().c_str(), source_data)) {
        diagnostics.push_back("generated source " + source_path.string() + " was not found");
        wp::set_error_string(
            "Warp APIC error: APIC failed to resolve CUDA module %s: %s", module.module_name.c_str(),
            apic_join_diagnostics(diagnostics).c_str()
        );
        return false;
    }
    if (apic_sha256_hex(source_data.data(), source_data.size()) != module.source_digest) {
        diagnostics.push_back("generated source " + source_path.string() + " failed its SHA-256 check");
        wp::set_error_string(
            "Warp APIC error: APIC failed to resolve CUDA module %s: %s", module.module_name.c_str(),
            apic_join_diagnostics(diagnostics).c_str()
        );
        return false;
    }

    std::string source(source_data.begin(), source_data.end());
    std::vector<uint8_t> compiled_data;
    std::string compile_diagnostic;
    const char* arch_suffix = module.compile_recipe.arch_suffix == APIC_CUDA_ARCH_SUFFIX_A
        ? "a"
        : (module.compile_recipe.arch_suffix == APIC_CUDA_ARCH_SUFFIX_F ? "f" : "");
    if (!apic_cuda_compile_program_to_memory(
            source, module.source_filename.c_str(), target_arch, arch_suffix, warp_include_dir, use_ptx,
            module.compile_recipe, compiled_data, compile_diagnostic
        )) {
        diagnostics.push_back("source compilation failed: " + compile_diagnostic);
        wp::set_error_string(
            "Warp APIC error: APIC failed to resolve CUDA module %s: %s", module.module_name.c_str(),
            apic_join_diagnostics(diagnostics).c_str()
        );
        return false;
    }

    std::string load_diagnostic;
    if (!apic_cuda_load_module_data(
            context, compiled_data.data(), compiled_data.size(), use_ptx, &module.cuda_module, load_diagnostic
        )) {
        diagnostics.push_back("freshly compiled guest binary was rejected: " + load_diagnostic);
        wp::set_error_string(
            "Warp APIC error: APIC failed to resolve CUDA module %s: %s", module.module_name.c_str(),
            apic_join_diagnostics(diagnostics).c_str()
        );
        return false;
    }

    if (cache_was_unloadable) {
        std::error_code ignored;
        std::filesystem::remove(cache_path, ignored);
    }
    if (!apic_publish_cuda_cache(cache_path, compiled_data)) {
        fprintf(stderr, "Warp APIC warning: could not publish compiled module cache '%s'\n", cache_path.c_str());
    }
    return true;
}

bool apic_load_graph_cuda_setup(
    APICGraph* graph,
    void* context,
    const std::unordered_map<std::string, std::vector<uint8_t>>& module_images,
    const uint8_t* memory_ptr,
    size_t memory_size
)
{
    for (auto& pair : graph->modules) {
        const std::string& filename = pair.second.cubin_filename;
        auto image_it = module_images.find(pair.first);
        if (image_it == module_images.end()) {
            wp::set_error_string("Warp APIC error: No image was resolved for module %s", filename.c_str());
            return false;
        }
        const std::vector<uint8_t>& image = image_it->second;
        CUmodule cuda_module = (CUmodule)cuda_load_module_image(
            context, reinterpret_cast<const char*>(image.data()), image.size(),
            cuda_module_path_is_ptx(filename.c_str())
        );
        if (!cuda_module) {
            wp::set_error_string("Warp APIC error: Failed to load module %s", filename.c_str());
            return false;
        }
        pair.second.cuda_module = cuda_module;
    }

    return apic_init_cuda_graph_memory(graph, context, memory_ptr, memory_size);
}

bool apic_load_graph_cuda_setup(
    APICGraph* graph,
    void* context,
    const std::string& modules_dir,
    const char* warp_include_dir,
    const uint8_t* memory_ptr,
    size_t memory_size
)
{
    int device_arch = 0;
    for (const auto& pair : graph->modules) {
        if (!pair.second.binary_digest.empty()) {
            ContextInfo* context_info = get_context_info(static_cast<CUcontext>(context));
            if (!context_info || !context_info->device_info) {
                wp::set_error_string("Warp APIC error: could not determine the guest CUDA device architecture");
                return false;
            }
            device_arch = context_info->device_info->arch;
            break;
        }
    }

    for (auto& pair : graph->modules) {
        if (!apic_load_cuda_module(context, modules_dir, warp_include_dir, pair.second, device_arch)) {
            return false;
        }
    }
    return apic_init_cuda_graph_memory(graph, context, memory_ptr, memory_size);
}

// wp_apic_set_param / wp_apic_get_param are defined in apic.cpp; they
// dispatch to apic_set_param_cuda / apic_get_param_cuda (below) when
// graph->device_type != APIC_DEVICE_CPU.

bool apic_set_param_cuda(APICGraph* graph, void* dst, const void* src, size_t size)
{
    ContextGuard guard(graph->cuda_context);
    cudaError_t err = cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, 0);
    if (err != cudaSuccess) {
        wp::set_error_string("Warp APIC error: Failed to copy parameter data: %d", err);
        return false;
    }
    return true;
}

bool apic_get_param_cuda(APICGraph* graph, void* dst, const void* src, size_t size)
{
    ContextGuard guard(graph->cuda_context);
    cudaError_t err = cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToHost, 0);
    if (err != cudaSuccess) {
        wp::set_error_string("Warp APIC error: Failed to copy parameter data: %d", err);
        return false;
    }
    // get_param returns immediately and the caller reads dst right after; ensure
    // the async copy has actually populated the destination before we return.
    err = cudaStreamSynchronize(0);
    if (err != cudaSuccess) {
        wp::set_error_string("Warp APIC error: Failed to synchronize get_param copy: %d", err);
        return false;
    }
    return true;
}

void* wp_apic_get_cuda_graph(APICGraph* graph)
{
    if (!graph)
        return nullptr;
    ContextGuard guard(graph->cuda_context);

    if (!graph->cuda_graph) {
        CUstream stream = (CUstream)wp_cuda_stream_create(graph->cuda_context, 0);
        if (!stream) {
            wp::set_error_string("Warp APIC error: Failed to create CUDA stream for graph rebuild");
            return nullptr;
        }
        bool success = apic_rebuild_cuda_graph(graph, stream);
        wp_cuda_stream_destroy(graph->cuda_context, stream);
        if (!success)
            return nullptr;
    }
    return graph->cuda_graph;
}

void* wp_apic_get_cuda_graph_exec(APICGraph* graph)
{
    if (!graph)
        return nullptr;
    ContextGuard guard(graph->cuda_context);

    if (!wp_apic_get_cuda_graph(graph))
        return nullptr;

    if (!graph->cuda_graph_exec) {
        cudaError_t err = cudaGraphInstantiateWithFlags(
            (cudaGraphExec_t*)&graph->cuda_graph_exec, (cudaGraph_t)graph->cuda_graph, 0
        );
        if (err != cudaSuccess) {
            wp::set_error_string("Warp APIC error: Failed to instantiate graph: %d", err);
            return nullptr;
        }
    }
    return graph->cuda_graph_exec;
}

bool wp_apic_launch(APICGraph* graph, void* stream)
{
    if (!graph)
        return false;

    void* exec = wp_apic_get_cuda_graph_exec(graph);
    if (!exec)
        return false;

    ContextGuard guard(graph->cuda_context);
    cudaError_t err = cudaGraphLaunch((cudaGraphExec_t)exec, (cudaStream_t)stream);
    if (err != cudaSuccess) {
        wp::set_error_string("Warp APIC error: Failed to launch graph: %d", err);
        return false;
    }
    return true;
}

// ============================================================================
// Stream check for the CUDA recording hooks
// ============================================================================

// ID of the capture that ``stream`` actively takes part in, or 0 when it isn't
// capturing. get_capture_id() doesn't check the status, so it can return the ID
// of an invalidated capture.
static uint64_t apic_active_capture_id(CUstream stream)
{
    CUstreamCaptureStatus status = CU_STREAM_CAPTURE_STATUS_NONE;
    uint64_t id = 0;
    if (!check_cu(cuStreamGetCaptureInfo_f(stream, &status, &id, NULL, NULL, NULL)))
        return 0;
    return status == CU_STREAM_CAPTURE_STATUS_ACTIVE ? id : 0;
}

bool wp_apic_is_recording_stream(APICState* state, void* stream)
{
    if (!state || state->is_cpu || !state->capture_stream)
        return false;
    CUstream op_stream = stream == WP_CURRENT_STREAM ? get_current_stream() : static_cast<CUstream>(stream);
    // The capture stream is in the capture while Warp records it, which skips
    // the driver queries in the common case.
    if (op_stream == static_cast<CUstream>(state->capture_stream))
        return true;
    CUstreamCaptureStatus status = CU_STREAM_CAPTURE_STATUS_NONE;
    uint64_t id = 0;
    const CUresult result = cuStreamGetCaptureInfo_f(op_stream, &status, &id, NULL, NULL, NULL);
    // The query fails for the legacy stream while a blocking stream captures,
    // without invalidating the capture. Work on the legacy stream would depend
    // on the capturing stream, so it can't run outside the capture: count it
    // in, so unsupported operations are rejected as on the capture stream
    // instead of failing in the driver.
    if (result == CUDA_ERROR_STREAM_CAPTURE_IMPLICIT)
        return true;
    if (!check_cu(result) || status != CU_STREAM_CAPTURE_STATUS_ACTIVE)
        return false;
    // Compare with the capture stream's current ID, not one saved when the
    // capture began: capture_if() and capture_while() capture their bodies on
    // the capture stream under new IDs. Streams forked from the capture report
    // the ID of the capture they joined.
    return id == apic_active_capture_id(static_cast<CUstream>(state->capture_stream));
}

APICState* wp_apic_get_cuda_recording_state(void* stream)
{
    APICState* state = apic_get_cuda_recording_state_any_stream();
    return (state && wp_apic_is_recording_stream(state, stream)) ? state : nullptr;
}
