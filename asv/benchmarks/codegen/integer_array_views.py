# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warp as wp

from ..benchmarks_utils import CudaEventTimer, capture_launches, setup_once

_ROW_LENGTH = 128
_LAUNCHES_PER_SAMPLE = 32


@wp.kernel(enable_backward=False, module="unique", grid_stride=False)
def copy_two_indices(src: wp.array3d[float], dst: wp.array3d[float]):
    i, j, k = wp.tid()
    src_view = src[i, j]
    dst_view = dst[i, j]
    dst_view[k] = src_view[k]


@wp.kernel(enable_backward=False, module="unique", grid_stride=False)
def copy_three_indices(src: wp.array4d[float], dst: wp.array4d[float]):
    i, j, k, ell = wp.tid()
    src_view = src[i, j, k]
    dst_view = dst[i, j, k]
    dst_view[ell] = src_view[ell]


class CopyIntegerArrayViews:
    """Time copies that access each row through a multi-index array view."""

    params = [2, 3]
    param_names = ["index_count"]
    timer = CudaEventTimer()
    number = 1
    repeat = 4

    @setup_once
    def setup(self, index_count):
        if not wp.is_cuda_available():
            raise NotImplementedError("Requires CUDA")
        device = wp.get_device("cuda:0")
        if index_count == 2:
            kernel, shape = copy_two_indices, (64, 64, _ROW_LENGTH)
        else:
            kernel, shape = copy_three_indices, (16, 4, 64, _ROW_LENGTH)

        self.src = wp.ones(shape, dtype=float, device=device)
        self.dst = wp.empty_like(self.src)
        command = wp.launch(
            kernel,
            dim=shape,
            inputs=[self.src],
            outputs=[self.dst],
            block_dim=_ROW_LENGTH,
            device=device,
            record_cmd=True,
        )
        command.launch()
        self.graph = capture_launches(command.launch, _LAUNCHES_PER_SAMPLE, device)
        wp.capture_launch(self.graph)
        wp.synchronize_device(device)

    def time_cuda(self, index_count):
        wp.capture_launch(self.graph)
