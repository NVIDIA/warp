// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "xla_ffi.h"

#include <functional>
#include <string_view>
#include <vector>

// Appends the shape of each array buffer, with the batch dimensions rolled into the first array
// dimension, followed by the number of dimensions appended, which separates consecutive buffers.
static void append_shapes(XLA_FFI_Buffer** buffers, const int* ndims, int64_t count, std::vector<int64_t>& key)
{
    for (int64_t i = 0; i < count; i++) {
        const int ndim = ndims[i];
        if (ndim < 0)
            continue;

        const XLA_FFI_Buffer* buffer = buffers[i];
        const int64_t rank = buffer->rank;
        int64_t d = 0;
        if (rank > ndim) {
            int64_t first = 1;
            for (; d <= rank - ndim; d++)
                first *= buffer->dims[d];
            key.push_back(first);
        }
        for (; d < rank; d++)
            key.push_back(buffer->dims[d]);

        key.push_back(rank < ndim ? rank : ndim);
    }
}

static void append_data_pointers(XLA_FFI_Buffer** buffers, const int* ndims, int64_t count, std::vector<int64_t>& key)
{
    for (int64_t i = 0; i < count; i++) {
        if (ndims[i] >= 0)
            key.push_back(int64_t(reinterpret_cast<intptr_t>(buffers[i]->data)));
    }
}

static uint64_t hash_key(const std::vector<int64_t>& key)
{
    const std::string_view bytes(reinterpret_cast<const char*>(key.data()), key.size() * sizeof(int64_t));
    return uint64_t(std::hash<std::string_view>()(bytes));
}

void wp_xla_ffi_hash_buffers(
    const XLA_FFI_CallFrame* call_frame, const int* buffer_ndims, uint64_t* shape_hash, uint64_t* buffer_hash
)
{
    const XLA_FFI_Args& args = call_frame->args;
    const XLA_FFI_Rets& rets = call_frame->rets;
    const int* input_ndims = buffer_ndims;
    const int* output_ndims = buffer_ndims + args.size;

    // the shapes of all array buffers, then their data pointers
    std::vector<int64_t> key;
    key.reserve(4 * size_t(args.size + rets.size));

    append_shapes(args.args, input_ndims, args.size, key);
    append_shapes(rets.rets, output_ndims, rets.size, key);
    *shape_hash = hash_key(key);

    append_data_pointers(args.args, input_ndims, args.size, key);
    append_data_pointers(rets.rets, output_ndims, rets.size, key);
    *buffer_hash = hash_key(key);
}
