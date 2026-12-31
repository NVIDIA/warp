# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helpers that build index arrays for common structures."""

import numpy as np

import warp as wp


def chain(length: int, device=None) -> tuple[wp.array, wp.array]:
    """Index arrays ``(previous, next)`` of a chain of ``length`` states, each shaped
    ``(1, length - 1)``: instance k reads states k and k + 1. The arrays are the caller's."""
    if length < 2:
        raise ValueError(f"chain: a chain needs at least 2 states (got {length}). Fix: pass length >= 2.")
    previous = wp.array(np.arange(length - 1, dtype=np.int32)[None, :], dtype=wp.int32, device=device)
    following = wp.array(np.arange(1, length, dtype=np.int32)[None, :], dtype=wp.int32, device=device)
    return previous, following
