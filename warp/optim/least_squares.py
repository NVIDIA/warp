# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batched nonlinear least squares on manifolds (Gauss-Newton, Levenberg-Marquardt, augmented Lagrangian), built on cuNLSDx.

Many problems of one shape, one per environment, are solved at once; each environment's normal
equations are a small dense system solved with Warp's tile Cholesky. The per-item math and the
solver's decision rules come from cuNLSDx, a header-only CUDA library shipped with Warp. CUDA
devices only.

Usage:
    This module must be explicitly imported::

        import warp.optim.least_squares
"""

from warp._src.optim.least_squares import AugmentedLagrangianOptimizer as AugmentedLagrangianOptimizer
from warp._src.optim.least_squares import BetweenFactor as BetweenFactor
from warp._src.optim.least_squares import CustomFactor as CustomFactor
from warp._src.optim.least_squares import CustomManifold as CustomManifold
from warp._src.optim.least_squares import Factor as Factor
from warp._src.optim.least_squares import GaussNewtonOptimizer as GaussNewtonOptimizer
from warp._src.optim.least_squares import LevenbergMarquardtOptimizer as LevenbergMarquardtOptimizer
from warp._src.optim.least_squares import Manifold as Manifold
from warp._src.optim.least_squares import OptimizationResult as OptimizationResult
from warp._src.optim.least_squares import PriorFactor as PriorFactor
from warp._src.optim.least_squares import Problem as Problem
from warp._src.optim.least_squares import RobustLoss as RobustLoss
from warp._src.optim.least_squares import StateBatch as StateBatch
from warp._src.optim.least_squares import Termination as Termination
