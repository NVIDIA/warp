# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes

from warp._src.jax import xla_ffi

# XLA keeps the native function pointer for each registered target.
_registered_handlers = []


def cuda_stream_callback(callback, result_shape):
    """Call a test hook on the XLA CUDA stream and return its input unchanged."""
    import jax  # noqa: PLC0415

    @ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.POINTER(xla_ffi.XLA_FFI_CallFrame))
    def handler(frame_ptr):
        frame = frame_ptr.contents
        extension = frame.extension_start
        if extension and extension.contents.type == xla_ffi.XLA_FFI_Extension_Type.Metadata:
            metadata = ctypes.cast(extension, ctypes.POINTER(xla_ffi.XLA_FFI_Metadata_Extension)).contents.metadata
            metadata.contents.api_version.major_version = 0
            metadata.contents.api_version.minor_version = 1
            return None
        try:
            callback(xla_ffi.get_stream_from_callframe(frame))
        except Exception as error:
            return xla_ffi.create_ffi_error(frame.api, xla_ffi.XLA_FFI_Error_Code.UNKNOWN, str(error))
        return None

    address = ctypes.cast(handler, ctypes.c_void_p).value
    name = f"warp_test_cuda_stream_{address}"
    jax.ffi.register_ffi_target(name, jax.ffi.pycapsule(address), platform="CUDA")
    _registered_handlers.append(handler)
    return jax.ffi.ffi_call(name, result_shape, input_output_aliases={0: 0}, has_side_effect=True)
