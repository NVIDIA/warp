# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batched nonlinear least squares on manifolds, built on cuNLSDx.

Many problems of one shape (environments: one inverse-kinematics or pose-graph problem per robot
or scene) are solved together. Every environment has the same states and factors, with its own
values; its normal equations are a small dense system solved by Warp's tile Cholesky in one block.

The per-item math is cuNLSDx's (header-only CUDA from the cuNLS repository, shipped with Warp in
``warp/native/cunlsdx``):
Lie-group priors and betweens, the manifold update, robust losses, Levenberg-Marquardt /
Gauss-Newton step control and the augmented-Lagrangian rules. ``cunlsdx_adapter.h`` adapts
it to Warp's value types, and each adapter function is registered as a Warp built-in
(``wp.experimental.build.add_builtin``), so every kernel is Warp Python. The assembly of the
normal equations and their solve use Warp tiles.

Layout of this package:

- ``_build``: the build inputs (cuNLSDx headers, ``cunlsdx_adapter.h``) and the built-ins;
- ``_types``: manifolds and robust losses;
- ``_factors``: the factors (prior, between, custom);
- ``_kernels``: the kernels, generated per factor and state kind;
- ``_problem``: states, factors and the problem;
- ``_solver``: the unconstrained solver;
- ``_constrained``: the augmented-Lagrangian solver.
"""

from warp._src.optim.least_squares._constrained import ConstrainedSolver, ConstrainedSolveResult
from warp._src.optim.least_squares._factors import BetweenFactor, CustomFactor, Factor, PriorFactor
from warp._src.optim.least_squares._problem import Problem, StateBatch
from warp._src.optim.least_squares._solver import Solver, SolveResult, Termination
from warp._src.optim.least_squares._types import CustomManifold, Manifold, RobustLoss

__all__ = [
    "BetweenFactor",
    "ConstrainedSolveResult",
    "ConstrainedSolver",
    "CustomFactor",
    "CustomManifold",
    "Factor",
    "Manifold",
    "PriorFactor",
    "Problem",
    "RobustLoss",
    "SolveResult",
    "Solver",
    "StateBatch",
    "Termination",
]
