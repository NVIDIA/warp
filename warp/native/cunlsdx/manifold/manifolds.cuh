/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file manifolds.cuh
 * @brief The built-in manifolds, for StateBlock<Manifold, Count> and for evaluator authors.
 *
 * Every manifold is a struct of static __host__ __device__ functions over float arrays, with the
 * same members (matrices row-major):
 *
 *   kAmbient, kTangent          storage floats, tangent coordinates
 *   Plus(x, δ, y)               y = x ⊞ δ (right perturbation)
 *   Minus(y, x, δ)              δ = y ⊟ x, so that x ⊞ δ = y
 *   Compose(a, b, c), Inverse(a, b)
 *   MinusJacobian(y, x, J)      ∂((y ⊞ δ) ⊟ x)/∂δ at δ = 0, kTangent × kTangent (priors, betweens)
 *   Lie groups that move points (SO2, SE2, Sim2, SO3, SE3, Sim3) also have kPointDim and
 *   Act(x, p, out)              out = x · p
 *   ActJacobian(x, p, J_x, J_p) ∂((x ⊞ δ) · p)/∂δ (kPointDim × kTangent) and ∂(x · p)/∂p
 *
 * | Manifold  | Storage (Warp type)         | Tangent        | x ⊞ δ                              |
 * |-----------|-----------------------------|----------------|------------------------------------|
 * | Vector<N> | N floats (vecN)             | N              | x + δ                              |
 * | SO2       | θ (float)                   | [θ]            | θ + δ                              |
 * | SE2       | x, y, θ (vec3)              | [v_x, v_y, θ]  | p + R v, θ + δθ                    |
 * | Sim2      | x, y, θ, s (vec4)           | [u_x, u_y, θ, λ] | p + s R u, θ + δθ, s e^λ         |
 * | SO3       | quaternion x y z w (quat)   | [φ]            | q ⊗ Exp(φ)                         |
 * | SE3       | p, q (transform)            | [φ, ρ]         | R Exp(φ), p + R ρ                  |
 * | Sim3      | p, q, s (vec8)              | [φ, u, λ]      | R Exp(φ), p + s R u, s e^λ         |
 *
 * Retractions are decoupled (rotation, translation and scale move separately); at δ = 0 their
 * Jacobians equal those of the group exponential. Warp's warp.optim.least_squares manifolds use
 * the same conventions.
 */

#pragma once

#include "cunlsdx/manifold/se2.cuh"
#include "cunlsdx/manifold/se3.cuh"
#include "cunlsdx/manifold/sim2.cuh"
#include "cunlsdx/manifold/sim3.cuh"
#include "cunlsdx/manifold/so2.cuh"
#include "cunlsdx/manifold/so3.cuh"
#include "cunlsdx/manifold/vector.cuh"
