# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import inspect

import warp as wp
from warp.optim import linear

from ..benchmarks_utils import setup_once
from ._rhs_problem import problem


class CGMultiRHS:
    params = [4, 8, 24, 33]
    param_names = ["nrhs"]
    number = 1
    repeat = 10

    @setup_once
    def setup(self, nrhs):
        if not hasattr(linear, "KrylovSolve"):
            raise NotImplementedError("linear.KrylovSolve is not available")
        self.device = wp.get_device("cuda:0")
        with wp.ScopedDevice(self.device):
            # The captured graph addresses these arrays, so they must stay alive.
            self.a, self.b = problem(nrhs)
            self.out = wp.empty_like(self.b)
            self.action = linear.KrylovSolve(self.a, nrhs, method="cg", working_dtype=wp.float32, tol=1e-5, maxiter=100)
            self.action.solve(self.b, self.out)
            wp.synchronize_device(self.device)
            with wp.ScopedCapture(force_module_load=False) as capture:
                self.action.solve(self.b, self.out)
            self.graph = capture.graph
            wp.capture_launch(self.graph)
            wp.synchronize_device(self.device)

    def time_prepared(self, nrhs):
        wp.capture_launch(self.graph)
        wp.synchronize_device(self.device)


class CGMultiRHSFSAI:
    """Measure FP32 solves preconditioned by FP64-source FSAI factors."""

    params = [4, 24]
    param_names = ["nrhs"]
    number = 1
    repeat = 10

    @setup_once
    def setup(self, nrhs):
        operator = getattr(linear, "MultiRHSOperator", None)
        if operator is None or "dtype" not in inspect.signature(operator).parameters:
            raise NotImplementedError("Mixed-precision FSAI preconditioning is not available")
        self.device = wp.get_device("cuda:0")
        with wp.ScopedDevice(self.device):
            # The captured graph addresses these arrays, so they must stay alive.
            self.a, self.b = problem(nrhs)
            self.out = wp.empty_like(self.b)
            self.factor = linear.FSAI(self.a, max_row_size=16, factor_dtype=wp.float32)
            self.action = linear.KrylovSolve(
                self.a,
                nrhs,
                method="cg",
                M=self.factor,
                working_dtype=wp.float32,
                tol=1e-5,
                maxiter=100,
                residual="fresh",
            )
            self.action.solve(self.b, self.out)
            with wp.ScopedCapture(force_module_load=False) as capture:
                self.action.solve(self.b, self.out)
            self.graph = capture.graph
            wp.capture_launch(self.graph)
            if not self.action.converged.numpy().all():
                raise RuntimeError("Mixed-precision FSAI solve did not converge")

    def time_prepared(self, nrhs):
        wp.capture_launch(self.graph)
        wp.synchronize_device(self.device)
