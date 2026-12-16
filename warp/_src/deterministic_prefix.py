# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prefix selection for deterministic sort-reduce replayed from a CUDA graph.

A captured launch cannot read back how many scatter records it emitted, so
the graph records one sort-reduce per prefix size and this kernel enables the
smallest one that covers the emitted count on every replay. Warp imports this
module only when it captures a deterministic launch, after ``warp`` itself has
finished importing.
"""

from __future__ import annotations

import warp as wp

SORT_PREFIX_MAX_COUNT = 16
"""Most prefix sizes one captured sort-reduce can choose between."""

sort_prefix_sizes_t = wp.types.vector(length=SORT_PREFIX_MAX_COUNT, dtype=wp.int32)


@wp.kernel(enable_backward=False)
def select_sort_prefix(
    counter: wp.array(dtype=wp.int32),
    capacity: wp.int32,
    prefix_sizes: sort_prefix_sizes_t,
    conditions: wp.array(dtype=wp.int32),
):
    """Set ``conditions[i]`` to 1 for the smallest prefix covering the emitted records, 0 elsewhere.

    The emitted count is clamped exactly as an eager launch clamps it: a
    count above ``capacity`` or below zero sorts the whole buffer. A count of
    zero selects no prefix, so nothing is reduced.
    """
    i = wp.tid()
    raw = counter[0]
    emitted = wp.where((raw < 0) or (raw > capacity), capacity, raw)
    lower = wp.where(i == 0, 0, prefix_sizes[wp.max(i - 1, 0)])
    conditions[i] = wp.where((emitted > lower) and (emitted <= prefix_sizes[i]), 1, 0)
