# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark the closest-point queries of ``warp.geometry`` on CUDA.

Each thread loads one record, runs its query ``QUERIES_PER_THREAD`` times on
translated copies of the record, and writes one accumulated result. With a
single query per thread, launch overhead and memory traffic would hide the
query's arithmetic.
"""

import numpy as np

import warp as wp
import warp.geometry

from .benchmarks_utils import CudaEventTimer, capture_launches, setup_once

NUM_RECORDS = 1 << 18
QUERIES_PER_THREAD = 64
# Launches per timed graph replay: enough GPU work that the host's time to
# start the replay is a small share of the sample.
LAUNCHES = 16

# Points of the first and the second shape of each query.
SHAPES = {"point_tri": (1, 3), "seg_seg": (2, 2), "seg_tri": (2, 3)}


@wp.kernel(enable_backward=False)
def point_tri_kernel(points: wp.array2d[wp.vec3], queries: int, output: wp.array[wp.vec4]):
    i = wp.tid()
    total = wp.vec4(0.0)
    for k in range(queries):
        # Move the record, so that the compiler cannot reuse work between queries.
        shift = float(k) * wp.vec3(1.0e-3, 0.5e-3, 0.25e-3)
        bary, distance_squared, feature = wp.geometry.closest_point_point_tri(
            points[i, 0] + shift, points[i, 1] + shift, points[i, 2] + shift, points[i, 3] + shift
        )
        total += wp.vec4(bary[0], bary[1], distance_squared, float(feature))
    output[i] = total


@wp.kernel(enable_backward=False)
def seg_seg_kernel(points: wp.array2d[wp.vec3], queries: int, output: wp.array[wp.vec4]):
    i = wp.tid()
    total = wp.vec4(0.0)
    for k in range(queries):
        shift = float(k) * wp.vec3(1.0e-3, 0.5e-3, 0.25e-3)
        s, t, distance_squared, p_feature, q_feature = wp.geometry.closest_point_seg_seg(
            points[i, 0] + shift, points[i, 1] + shift, points[i, 2] + shift, points[i, 3] + shift
        )
        total += wp.vec4(s, t, distance_squared, float(p_feature + 3 * q_feature))
    output[i] = total


@wp.kernel(enable_backward=False)
def seg_tri_kernel(points: wp.array2d[wp.vec3], queries: int, output: wp.array[wp.vec4]):
    i = wp.tid()
    total = wp.vec4(0.0)
    for k in range(queries):
        shift = float(k) * wp.vec3(1.0e-3, 0.5e-3, 0.25e-3)
        t, bary, distance_squared, seg_feature, tri_feature = wp.geometry.closest_point_seg_tri(
            points[i, 0] + shift,
            points[i, 1] + shift,
            points[i, 2] + shift,
            points[i, 3] + shift,
            points[i, 4] + shift,
        )
        total += wp.vec4(t + bary[0], bary[1], distance_squared, float(seg_feature + 3 * tri_feature))
    output[i] = total


KERNELS = {"point_tri": point_tri_kernel, "seg_seg": seg_seg_kernel, "seg_tri": seg_tri_kernel}


def make_records(query, workload):
    """Return ``NUM_RECORDS`` rows holding the points of the first shape, then those of the second.

    Args:
        query: ``"point_tri"``, ``"seg_seg"`` or ``"seg_tri"``.
        workload: ``"random"`` for independent shapes, ``"near"`` for a first
            shape that touches or nearly touches the second, or ``"thin"`` for
            a second shape that is a thin triangle or, for two segments, a
            segment nearly parallel to the first.
    """
    rng = np.random.default_rng(25)
    first, second = SHAPES[query]
    points = rng.uniform(-1.0, 1.0, (NUM_RECORDS, first + second, 3))
    if workload == "thin":
        if second == 3:
            points[:, -1] = 0.5 * (points[:, -3] + points[:, -2])
            points[:, -1] += rng.normal(0.0, 1.0e-5, (NUM_RECORDS, 3))
        else:
            points[:, 3] = points[:, 2] + points[:, 1] - points[:, 0] + rng.normal(0.0, 1.0e-4, (NUM_RECORDS, 3))
    elif workload == "near":
        weights = rng.dirichlet(np.ones(second), (NUM_RECORDS, first))
        points[:, :first] = weights @ points[:, first:] + rng.normal(0.0, 0.05, (NUM_RECORDS, first, 3))
    return points.astype(np.float32)


class ClosestPoints:
    """Time the float32 closest-point queries on CUDA."""

    params = (["point_tri", "seg_seg", "seg_tri"], ["random", "near", "thin"])
    param_names = ["query", "workload"]
    timer = CudaEventTimer()
    repeat = 20
    number = 1

    @setup_once
    def setup(self, query, workload):
        if not hasattr(wp.geometry, f"closest_point_{query}"):
            raise NotImplementedError(f"wp.geometry.closest_point_{query}() is not available in this Warp version")

        device = wp.get_device("cuda:0")
        points = wp.array(make_records(query, workload), dtype=wp.vec3, device=device)
        self.output = wp.empty(NUM_RECORDS, dtype=wp.vec4, device=device)
        self.command = wp.launch(
            KERNELS[query],
            dim=NUM_RECORDS,
            inputs=[points, QUERIES_PER_THREAD],
            outputs=[self.output],
            device=device,
            record_cmd=True,
        )
        self.command.launch()
        if not np.isfinite(self.output.numpy()).all():
            raise ValueError(f"closest_point_{query}() returned non-finite results on the {workload} workload")

        self.graph = capture_launches(self.command.launch, LAUNCHES)
        wp.capture_launch(self.graph)

    def time_cuda(self, query, workload):
        wp.capture_launch(self.graph)
