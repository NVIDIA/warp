/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file cunlsdx.cuh
 * @brief cuNLSDx: device-side Gauss-Newton, Levenberg-Marquardt and augmented-Lagrangian
 * minimizers for batches of small nonlinear least-squares problems: one problem per thread block,
 * per tile of a warp, or per thread.
 *
 * What a user writes: an evaluator (evaluator.cuh) describing the problem, and a kernel that
 * constructs a minimizer on shared memory and calls minimize(). Everything else (normal
 * equations, damping, linear solve, box bounds, constraint handling, termination) is inside.
 */

#pragma once

#include "cunlsdx/augmented_lagrangian.cuh"
#include "cunlsdx/config.cuh"
#include "cunlsdx/evaluator.cuh"
#include "cunlsdx/gauss_newton.cuh"
#include "cunlsdx/levenberg_marquardt.cuh"
#include "cunlsdx/linear/cholesky.cuh"
#include "cunlsdx/loss.cuh"
#include "cunlsdx/manifold/manifolds.cuh"
#include "cunlsdx/options.cuh"
#include "cunlsdx/result.cuh"
#include "cunlsdx/shape.cuh"
