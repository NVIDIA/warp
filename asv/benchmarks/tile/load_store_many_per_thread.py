# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared tile load/store with many elements per thread.

Uses tiles that are large relative to the block size, so each thread copies
many elements: a 1D tile on the scalar path and a 2D tile loaded with
``aligned=True`` on the vectorized path.
"""

import numpy as np

import warp as wp

from ..benchmarks_utils import CudaEventTimer, capture_launches, setup_once

_BLOCK_DIM = 32
_TARGET_BYTES = 16 * 1024 * 1024  # 16 MiB
_LAUNCHES_PER_SAMPLE = 64


def _create_kernel_1d(tile_dim):
    TILE = tile_dim

    @wp.kernel
    def k(a: wp.array2d[float], b: wp.array2d[float]):
        i = wp.tid()
        t = wp.tile_load(a[i], shape=(TILE,), storage="shared")
        wp.tile_store(b[i], t)

    return k


def _create_kernel_aligned_2d(tile_m, tile_n):
    TILE_M = tile_m
    TILE_N = tile_n

    @wp.kernel
    def k(a: wp.array3d[float], b: wp.array3d[float]):
        i = wp.tid()
        t = wp.tile_load(a[i], shape=(TILE_M, TILE_N), storage="shared", aligned=True)
        wp.tile_store(b[i], t, aligned=True)

    return k


class LoadStoreManyPerThread:
    """Shared tile load+store where each thread copies 16 or 32 elements."""

    params = (["1d", "aligned_2d"], [16, 32])
    param_names = ["path", "per_thread"]
    timer = CudaEventTimer()
    number = 1
    repeat = 5

    @setup_once
    def setup(self, path, per_thread):
        wp.init()
        wp.set_module_options({"fast_math": True, "enable_backward": False})
        self.device = wp.get_device("cuda:0")
        wp.load_module(device=self.device)

        rng = np.random.default_rng(42)
        if path == "1d":
            tile_shape = (per_thread * _BLOCK_DIM,)
            kernel = _create_kernel_1d(*tile_shape)
        else:
            # per_thread 16-byte loads per thread
            tile_shape = (per_thread * _BLOCK_DIM // 8, 32)
            kernel = _create_kernel_aligned_2d(*tile_shape)

        num_tiles = _TARGET_BYTES // (4 * int(np.prod(tile_shape)))
        self.a = wp.array(rng.random((num_tiles, *tile_shape), dtype=np.float32), dtype=float, device=self.device)
        self.b = wp.empty_like(self.a)

        self.cmd = wp.launch_tiled(
            kernel,
            dim=(num_tiles,),
            inputs=[self.a],
            outputs=[self.b],
            block_dim=_BLOCK_DIM,
            device=self.device,
            record_cmd=True,
        )
        self.cmd.launch()
        self.graph = capture_launches(self.cmd.launch, _LAUNCHES_PER_SAMPLE, self.device)

    def time_cuda(self, path, per_thread):
        wp.capture_launch(self.graph)
