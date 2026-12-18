// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// APIC (API Capture) - Graph recording, serialization, and replay.
//
// Operations are recorded directly in C++ via hooks in wp_cuda_launch_kernel(),
// wp_cpu_launch_kernel(), and the memcpy/memset functions. Python builds
// APICLaunchInfo structs per kernel launch but does NOT maintain its own
// recording. The C++ byte stream is the single source of truth.
//
// Four consumption paths from the byte stream:
// 1. wp_apic_state_save()         -> .wrp file (serialization)
// 2. wp_apic_cpu_replay_state()   -> executes a live CPU capture
// 3. wp_apic_cpu_replay_graph() / wp_apic_get_cuda_graph()
//                                 -> executes a loaded .wrp graph (CPU / CUDA)
// 4. wp_apic_debug_dot_print_state() / wp_apic_debug_dot_print_graph()
//                                 -> .dot file of a CPU graph (debug export)
//
// This header declares APIC's DLL-exported C API. Public functions use the
// WP_API export macro and `wp_` name prefix; internal helpers live in
// apic_internal.h.

#include "api.h"
#include "apic_types.h"

#include <stddef.h>
#include <stdint.h>

extern "C" {

// =============================================================================
// Recording State Management
// =============================================================================

// Opaque APIC recording/serialization state. Defined in apic_internal.h.
struct APICState;

WP_API APICState* wp_apic_create_state();
WP_API void wp_apic_destroy_state(APICState* state);

// Begin/end recording: sets/clears thread-local g_apic_state. ``is_cpu`` marks
// whether the capture targets a CPU device, so device-mismatched host/device
// hooks can avoid recording into the wrong byte stream. ``stream`` is the CUDA
// stream the capture runs on, or null for a CPU capture.
WP_API void wp_apic_begin_recording(APICState* state, int is_cpu, void* stream);
WP_API void wp_apic_end_recording(APICState* state);

// Set the CUDA context a CUDA capture targets, so that device hooks record
// only ops issued while that context is current.
WP_API void wp_apic_set_cuda_context(APICState* state, void* context);

// Access the active recording state for HOST (CPU) capture hooks. Returns
// nullptr when not capturing OR when the active capture targets CUDA, so a
// host op invoked during a CUDA APIC capture is executed live instead of being
// recorded into the CUDA byte stream. Called from the host hooks in warp.cpp,
// sort.cpp, runlength_encode.cpp, and sparse.cpp.
WP_API APICState* wp_apic_get_recording_state();

// Access the active recording state for DEVICE (CUDA) capture hooks, for an op
// issued on ``stream`` (WP_CURRENT_STREAM for the current stream). Returns
// nullptr when not capturing, when the active capture targets CPU, when the
// current CUDA context is not the capture's, or when ``stream`` isn't part of
// the capture. An op on another device or on a stream outside the capture runs
// right away and isn't in the live graph, so it must not be in the saved one
// either. Hooks must run under their op's context. Called from the device hooks
// in warp.cu, sort.cu, reduce.cu, runlength_encode.cu, and sparse.cu.
WP_API APICState* wp_apic_get_cuda_recording_state(void* stream);

// Whether an op issued on ``stream`` (WP_CURRENT_STREAM for the current
// stream) belongs to the CUDA capture that ``state`` records: true when
// ``stream`` is in the same active capture as the capture's stream, which
// includes streams forked from it. The stream predicate behind
// wp_apic_get_cuda_recording_state, for the Python call sites, which check the
// device themselves.
WP_API bool wp_apic_is_recording_stream(APICState* state, void* stream);

// =============================================================================
// Memory Region Registration (called from Python)
//
// Region IDs are uint32_t in the registration API. Valid IDs start from 1
// (assigned by a monotonic counter); 0 indicates failure or absence.
// In the byte stream format and recording API, region_id is int32_t so that
// -1 can serve as a sentinel for null/absent arrays (see
// APICLaunchParamRecord::region_id). The recording functions should only be
// called with valid (non-zero) region IDs.
// =============================================================================

// Register a memory region by base pointer. Returns region_id.
// If the pointer is already registered, returns the existing region_id.
WP_API uint32_t
wp_apic_register_memory_region_by_ptr(APICState* state, uint64_t base_ptr, uint64_t size, uint32_t element_size);

// Register a memory region with initial data (for serialization).
// Called from Python during capture_save().
WP_API void wp_apic_register_memory_region(
    APICState* state, uint32_t region_id, uint64_t size, uint32_t element_size, const void* initial_data
);

// =============================================================================
// Metadata Registration (called from Python for serialization)
// =============================================================================

WP_API void wp_apic_register_module(
    APICState* state, const char* module_hash, const char* module_name, const char* binary_filename, int target_arch
);

// Attach portable CUDA artifacts to a previously registered module. Digests
// are lowercase SHA-256 hex strings. Empty source fields make the module
// binary-only and ``fallback_reason`` explains why.
WP_API void wp_apic_register_cuda_module_artifacts(
    APICState* state,
    const char* module_hash,
    const char* binary_digest,
    const char* source_filename,
    const char* source_digest,
    int binary_kind,
    int fallback_reason,
    const APICCudaCompileRecipe* compile_recipe
);

WP_API void wp_apic_register_kernel(
    APICState* state,
    const char* kernel_key,
    const char* module_hash,
    const char* forward_name,
    const char* backward_name,
    int forward_smem_bytes,
    int backward_smem_bytes,
    int block_dim
);

WP_API void wp_apic_register_binding(APICState* state, const char* name, uint32_t region_id);

WP_API void
wp_apic_register_ptr_location(APICState* state, uint32_t region_id, uint64_t offset, uint64_t stride, uint64_t count);

// Test membership in the live mesh registries without dereferencing an unknown ID.
WP_API bool wp_apic_is_mesh(uint64_t mesh_id);

// Register a mesh for serialization. Looks up the mesh by ID in the global
// mesh descriptor table, registers its arrays as memory regions with initial
// data, and stores an APICMeshRecord for the save path. Returns false (with an
// error string set) if the ID is invalid or a mesh array snapshot fails, so the
// caller can abort the save rather than record a mesh missing its data.
WP_API bool wp_apic_register_mesh(APICState* state, uint64_t mesh_id);

// =============================================================================
// Conditional / Loop ops (APIC_OP_IF / APIC_OP_WHILE)
// =============================================================================
//
// Python's wp.capture_if / wp.capture_while record conditional structure
// during APIC capture by:
//   1. Calling wp_apic_begin_branch(state) before the branch callback to
//      remember the current stream position.
//   2. Running the user callback (appends ops to the main stream).
//   3. Calling wp_apic_end_branch(state, start) to carve out the bytes
//      appended during the callback into an APICBranchBody, truncating the
//      main stream back to the saved position.
//   4. Optionally repeating for the else branch.
//   5. Calling wp_apic_record_conditional(...) to emit the APIC_OP_IF /
//      APIC_OP_WHILE record with the branch bodies embedded as branch_a /
//      branch_b. The bodies are consumed (freed) by the call.
//
// Replay reads the int32 condition from cond_region_id+cond_offset and
// executes the appropriate branch (or repeats branch_a for OP_WHILE).

// Opaque structs returned by begin_branch / end_branch. Defined in apic.cpp.
struct APICBranchStart;  // begin-time stream position
struct APICBranchBody;  // captured branch sub-stream

WP_API APICBranchStart* wp_apic_begin_branch(APICState* state);
WP_API APICBranchBody* wp_apic_end_branch(APICState* state, APICBranchStart* start);
WP_API void wp_apic_free_branch_body(APICBranchBody* body);
WP_API void wp_apic_record_conditional(
    APICState* state,
    int op_type,
    int32_t cond_region_id,
    uint64_t cond_offset,
    APICBranchBody* branch_a,  // consumed (freed)
    APICBranchBody* branch_b  // consumed; may be NULL for OP_WHILE / IF without else
);

// Return true if a finished capture records capture_if() or capture_while().
WP_API bool wp_apic_state_has_conditional(const APICState* state);

// Record a finished CPU child capture in the current branch. The caller must
// retain the child for the parent's lifetime and reject paused captures. A
// child that records capture_if() or capture_while() is rejected because CUDA
// child graph nodes cannot contain conditional nodes. Returns false and sets
// the error string on invalid input.
WP_API bool wp_apic_record_child_graph(APICState* state, APICState* child);

// Opaque loaded .wrp graph state (CPU or CUDA; see wp_apic_load_graph).
// Defined in apic_internal.h.
struct APICGraph;

// =============================================================================
// CPU Graph Replay (execute operations directly from the APIC byte stream)
// =============================================================================

// Register a CPU kernel function pointer during live capture. module_hash
// disambiguates same-key kernels compiled into distinct modules (module="unique").
WP_API void wp_apic_register_cpu_kernel(
    APICState* state, const char* kernel_key, const char* module_hash, void* forward_fn, void* backward_fn
);

// Replay CPU operations from a live capture's byte stream. Returns false
// without replaying anything while a CPU capture is recording.
WP_API bool wp_apic_cpu_replay_state(APICState* state);

// Replay CPU operations from a loaded graph's byte stream. Returns false
// without replaying anything while a CPU capture is recording.
WP_API bool wp_apic_cpu_replay_graph(APICGraph* graph);

// =============================================================================
// CPU Graph DOT Export (defined in apic_dot.cpp)
// =============================================================================

// Write the operations of a finished live CPU capture, or of a loaded CPU
// graph, to a DOT file in the layout of cudaGraphDebugDotPrint(). Bit 0 of
// flags selects verbose labels. Returns false and sets the error string when
// an argument is null, the capture is still recording or failed validation,
// or the file can't be written.
WP_API bool wp_apic_debug_dot_print_state(APICState* state, const char* path, uint32_t flags);
WP_API bool wp_apic_debug_dot_print_graph(APICGraph* graph, const char* path, uint32_t flags);

// =============================================================================
// Serialization: Save to .wrp file
// =============================================================================

// Returns true on success, false on failure. ``context`` is the CUDA context for
// device-region D2H snapshotting on CUDA saves (target_arch != 0); pass null for
// CPU saves.
WP_API bool wp_apic_state_save(APICState* state, const char* path, int target_arch, void* context);

// State queries
WP_API uint32_t wp_apic_get_operation_count(APICState* state);

// =============================================================================
// Loading and Execution (standalone, no Python needed)
// =============================================================================

// device_type: APICDeviceType value (APIC_DEVICE_CUDA=0, APIC_DEVICE_CPU=1).
// context is ignored for APIC_DEVICE_CPU.
// The original entry point loads packaged and previously cached CUDA binaries
// but does not compile source.
WP_API APICGraph* wp_apic_load_graph(void* context, const char* path, int device_type);

// One compiled module passed to wp_apic_load_graph_from_bytes(). `filename` is
// the module's filename as recorded in the .wrp, which is also its name in the
// <stem>_modules/ directory written by capture_save().
struct APICModuleBytes {
    const char* filename;
    const void* data;
    size_t size;
};

// Load a .wrp graph from host memory, matching CUDA modules by their recorded
// filenames. Unused module entries are ignored. Buffers must remain unchanged
// during the call and may be released afterward.
// For CPU graphs, load objects with wp_load_obj_from_bytes() and register
// their kernels with wp_apic_register_loaded_cpu_kernel().
WP_API APICGraph* wp_apic_load_graph_from_bytes(
    void* context, const void* data, size_t size, const APICModuleBytes* modules, uint32_t num_modules, int device_type
);

// The extended entry point may compile retained CUDA source. warp_include_dir
// must name the native-header directory for the exact linked Warp version.
WP_API APICGraph* wp_apic_load_graph_ex(void* context, const char* path, int device_type, const char* warp_include_dir);
WP_API void wp_apic_destroy_graph(APICGraph* graph);

WP_API bool wp_apic_set_param(APICGraph* graph, const char* name, const void* data, size_t size);
WP_API bool wp_apic_get_param(APICGraph* graph, const char* name, void* data, size_t size);
WP_API void* wp_apic_get_param_ptr(APICGraph* graph, const char* name);

WP_API void* wp_apic_get_cuda_graph(APICGraph* graph);
WP_API void* wp_apic_get_cuda_graph_exec(APICGraph* graph);

WP_API int wp_apic_get_num_params(APICGraph* graph);
WP_API const char* wp_apic_get_param_name(APICGraph* graph, int index);
WP_API size_t wp_apic_get_param_size(APICGraph* graph, const char* name);

WP_API bool wp_apic_launch(APICGraph* graph, void* stream);

// CPU kernel resolution for loaded graphs (called from Python after loading .o modules)
WP_API void wp_apic_register_loaded_cpu_kernel(
    APICGraph* graph, const char* kernel_key, const char* module_hash, void* forward_fn, void* backward_fn
);

// Query loaded graph kernel metadata (for CPU module loading)
WP_API int wp_apic_get_num_kernels(APICGraph* graph);
WP_API const char* wp_apic_get_kernel_key(APICGraph* graph, int index);
WP_API const char* wp_apic_get_kernel_module_hash(APICGraph* graph, int index);
WP_API const char* wp_apic_get_kernel_module_binary_filename(APICGraph* graph, int index);
WP_API const char* wp_apic_get_kernel_forward_name(APICGraph* graph, int index);
WP_API const char* wp_apic_get_kernel_backward_name(APICGraph* graph, int index);

}  // extern "C"
