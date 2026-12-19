# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batched nonlinear least squares on the GPU: Gauss-Newton, Levenberg-Marquardt and augmented
Lagrangian minimizers for many small problems with one structure: one problem per thread block,
per tile of a block, or per thread.

Problems are described over the user's own arrays and solved in place::

    import warp.optim.least_squares as ls

    pose = ls.States(poses)  # (N,) wp.transform: the unknowns
    problem = ls.Problem()
    problem.add_factor(ls.factors.reprojection, pose, points, pixels, intrinsics, loss=ls.Cauchy(1.0))
    lm = ls.LevenbergMarquardt(problem)  # generate + compile (cached), allocate solver memory
    lm.solve()  # one launch; poses now hold the solutions

Built on cuNLSDx (vendored in warp/native/cunlsdx).
"""

# isort: skip_file

from warp._src.optim.least_squares._manifolds import Manifold as Manifold
from warp._src.optim.least_squares._manifolds import Vector as Vector
from warp._src.optim.least_squares._manifolds import SO3 as SO3
from warp._src.optim.least_squares._manifolds import SE3 as SE3
from warp._src.optim.least_squares._manifolds import SE2 as SE2
from warp._src.optim.least_squares._manifolds import SO2 as SO2
from warp._src.optim.least_squares._manifolds import Sim2 as Sim2
from warp._src.optim.least_squares._manifolds import Sim3 as Sim3
from warp._src.optim.least_squares._manifolds import sim2_transform_point as sim2_transform_point
from warp._src.optim.least_squares._manifolds import sim3_transform_point as sim3_transform_point

from warp._src.optim.least_squares._problem import Problem as Problem
from warp._src.optim.least_squares._problem import States as States
from warp._src.optim.least_squares._problem import Data as Data
from warp._src.optim.least_squares._problem import Autodiff as Autodiff
from warp._src.optim.least_squares._problem import Numeric as Numeric
from warp._src.optim.least_squares._problem import Huber as Huber
from warp._src.optim.least_squares._problem import Cauchy as Cauchy
from warp._src.optim.least_squares._problem import SoftL1 as SoftL1
from warp._src.optim.least_squares._problem import Arctan as Arctan

from warp._src.optim.least_squares._native import Result as Result
from warp._src.optim.least_squares._native import Start as Start
from warp._src.optim.least_squares._native import Termination as Termination
from warp._src.optim.least_squares._native import Storage as Storage
from warp._src.optim.least_squares._native import cusolverdx_available as cusolverdx_available

from warp._src.optim.least_squares._minimizers import GaussNewton as GaussNewton
from warp._src.optim.least_squares._minimizers import LevenbergMarquardt as LevenbergMarquardt
from warp._src.optim.least_squares._minimizers import AugmentedLagrangian as AugmentedLagrangian

from warp._src.optim.least_squares._helpers import chain as chain
from warp._src.optim.least_squares import factors as factors
