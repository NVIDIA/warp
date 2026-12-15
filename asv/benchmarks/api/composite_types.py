# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

import warp as wp

from ..benchmarks_utils import setup_once

# `asv_runner` 0.3.0 reads the clock around each numbered call of a class that
# has a `setup()`, which would time each constructor call on its own. Each
# benchmark makes this many calls instead, so the clock's overhead stays small.
CALLS_PER_SAMPLE = 16


class CompositeConstructors:
    """Construct vectors, matrices, quaternions, and transforms in Python.

    One benchmark per branch of the constructors, so that a change that speeds
    up one form can't slow another one down unnoticed. Each benchmark makes
    ``CALLS_PER_SAMPLE`` calls.
    """

    number = 64  # Number of timed benchmark calls per sample

    @setup_once
    def setup(self):
        wp.init()
        self.vec3f = wp.vec3f(1.0, 2.0, 3.0)
        self.vec3d = wp.vec3d(1.0, 2.0, 3.0)
        self.vec4f = wp.vec4f(0.0, 0.0, 0.0, 1.0)
        self.vec3f_same_parameters = wp.types.vector(3, wp.float32)(1.0, 2.0, 3.0)
        self.vec3f_float32_array = np.array((1.0, 2.0, 3.0), dtype=np.float32)
        self.vec3f_float64_array = np.array((1.0, 2.0, 3.0), dtype=np.float64)
        self.mat33f = wp.mat33f(*range(9))
        self.mat33d = wp.mat33d(*range(9))
        self.mat44f_float32_array = np.arange(16, dtype=np.float32).reshape(4, 4)
        self.mat44f_float64_array = np.arange(16, dtype=np.float64).reshape(4, 4)
        self.transformf = wp.transformf(0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 1.0)
        self.transformd = wp.transformd(0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 1.0)
        self.quatf = wp.quatf(0.0, 0.0, 0.0, 1.0)
        self.vec3f_int64_array = np.array((1, 2, 3), dtype=np.int64)
        self.quatf_float32_array = np.array((0.0, 0.0, 0.0, 1.0), dtype=np.float32)

    def time_vec3f_default(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.vec3f()

    def time_vec3f_components(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.vec3f(1.0, 2.0, 3.0)

    def time_vec3f_tuple(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.vec3f((1.0, 2.0, 3.0))

    def time_vec3f_list(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.vec3f([1.0, 2.0, 3.0])

    def time_vec3f_fill(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.vec3f(1.0)

    def time_vec3f_copy(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.vec3f(self.vec3f)

    def time_vec3f_copy_same_parameters(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.vec3f(self.vec3f_same_parameters)

    def time_vec3f_copy_float64(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.vec3f(self.vec3d)

    def time_vec3f_float32_array(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.vec3f(self.vec3f_float32_array)

    def time_vec3f_float64_array(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.vec3f(self.vec3f_float64_array)

    def time_vec3f_int64_array(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.vec3f(self.vec3f_int64_array)

    def time_vec3h_components(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.vec3h(1.0, 2.0, 3.0)

    def time_vec3h_tuple(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.vec3h((1.0, 2.0, 3.0))

    def time_vec3h_copy_float32(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.vec3h(self.vec3f)

    def time_quatf_components(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.quatf(0.0, 0.0, 0.0, 1.0)

    def time_quatf_from_vec4f(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.quatf(self.vec4f)

    def time_mat33f_components(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.mat33f(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

    def time_mat33f_rows(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.mat33f((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

    def time_mat33f_rows_lists(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.mat33f([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])

    def time_mat33f_nested(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.mat33f(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))

    def time_mat33f_copy(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.mat33f(self.mat33f)

    def time_mat33f_copy_float64(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.mat33f(self.mat33d)

    def time_mat44f_fill(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.mat44f(0.0)

    def time_mat44f_float32_array(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.mat44f(self.mat44f_float32_array)

    def time_mat44f_float64_array(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.mat44f(self.mat44f_float64_array)

    def time_mat22h_rows(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.mat22h((1.0, 0.0), (0.0, 1.0))

    def time_transformf_default(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.transformf()

    def time_transformf_components(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.transformf(0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 1.0)

    def time_transformf_position_rotation(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.transformf((0.0, 1.0, 2.0), (0.0, 0.0, 0.0, 1.0))

    def time_transformf_vec3_quat(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.transformf(self.vec3f, self.quatf)

    def time_transformf_vec3_tuple(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.transformf(self.vec3f, (0.0, 0.0, 0.0, 1.0))

    def time_transformf_float32_arrays(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.transformf(self.vec3f_float32_array, self.quatf_float32_array)

    def time_transformf_keywords(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.transformf(p=(0.0, 1.0, 2.0), q=(0.0, 0.0, 0.0, 1.0))

    def time_transformf_position_only(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.transformf((0.0, 1.0, 2.0))

    def time_transformf_copy(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.transformf(self.transformf)

    def time_transformf_copy_float64(self):
        for _ in range(CALLS_PER_SAMPLE):
            wp.transformf(self.transformd)
