// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Helpers for the XLA FFI callbacks of the JAX interoperability layer (warp/_src/jax/ffi.py).

#include "api.h"

#include <stddef.h>
#include <stdint.h>

extern "C" {

// The structs below mirror the XLA FFI C API (xla/ffi/api/c_api.h) up to the last field read here.
// They may only declare fields of the API version that the callbacks report to XLA, which
// guarantees those fields to every handler it accepts with that version.

struct XLA_FFI_Buffer {
    size_t struct_size;
    void* extension_start;
    int dtype;
    void* data;
    int64_t rank;
    int64_t* dims;
};

struct XLA_FFI_Args {
    size_t struct_size;
    void* extension_start;
    int64_t size;
    int* types;
    XLA_FFI_Buffer** args;  // buffers are the only argument type
};

struct XLA_FFI_Rets {
    size_t struct_size;
    void* extension_start;
    int64_t size;
    int* types;
    XLA_FFI_Buffer** rets;  // buffers are the only return type
};

struct XLA_FFI_CallFrame {
    size_t struct_size;
    void* extension_start;
    const void* api;
    void* ctx;
    int stage;
    XLA_FFI_Args args;
    XLA_FFI_Rets rets;
};

// Hashes the array buffers of an XLA FFI call.
// buffer_ndims holds the number of dimensions of each input buffer, then of each output buffer,
// when the call is not batched; negative values mark buffers to skip. shape_hash covers the buffer
// shapes with the batch dimensions rolled into the first array dimension, buffer_hash covers the
// shapes and the data pointers.
WP_API void wp_xla_ffi_hash_buffers(
    const XLA_FFI_CallFrame* call_frame, const int* buffer_ndims, uint64_t* shape_hash, uint64_t* buffer_hash
);

}  // extern "C"
