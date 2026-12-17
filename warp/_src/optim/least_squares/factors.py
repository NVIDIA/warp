# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Built-in factors: typed ``@wp.func`` residuals. Those listed in :data:`ANALYTIC_JACOBIANS`
use their analytic Jacobian unless ``jacobian=`` says otherwise.

Pose conventions: ``T`` maps the frame it is expressed in to the world (``T · p``), and SE3
perturbations act on the right with tangent ``[φ, rho]`` (see ``ls.SE3``).
"""

import warp as wp

vec6 = wp.types.vector(6, wp.float32)
mat26 = wp.types.matrix((2, 6), wp.float32)


@wp.func
def reprojection(camera_from_world: wp.transform, point: wp.vec3, pixel: wp.vec2, intrinsics: wp.vec4) -> wp.vec2:
    """Pinhole reprojection error: ``project(T · point) - pixel`` with intrinsics (fx, fy, cx, cy)."""
    pc = wp.transform_point(camera_from_world, point)
    return wp.vec2(
        intrinsics[0] * pc[0] / pc[2] + intrinsics[2] - pixel[0],
        intrinsics[1] * pc[1] / pc[2] + intrinsics[3] - pixel[1],
    )


@wp.func
def reprojection_jacobian(
    camera_from_world: wp.transform, point: wp.vec3, pixel: wp.vec2, intrinsics: wp.vec4
) -> mat26:
    """∂ reprojection / ∂[φ, rho]: ∂π/∂pc · [-R [p]_x | R]."""
    q = wp.transform_get_rotation(camera_from_world)
    pc = wp.transform_point(camera_from_world, point)
    iz = 1.0 / pc[2]
    fx = intrinsics[0]
    fy = intrinsics[1]
    # Each row u of ∂π/∂pc becomes Rᵀu (the rho columns); the φ columns of -u·R[p]_x are p x Rᵀu.
    du = wp.quat_rotate_inv(q, wp.vec3(fx * iz, 0.0, -fx * pc[0] * iz * iz))
    dv = wp.quat_rotate_inv(q, wp.vec3(0.0, fy * iz, -fy * pc[1] * iz * iz))
    ru = wp.cross(point, du)
    rv = wp.cross(point, dv)
    return mat26(ru[0], ru[1], ru[2], du[0], du[1], du[2], rv[0], rv[1], rv[2], dv[0], dv[1], dv[2])


@wp.func
def pose_error(pose: wp.transform, target: wp.transform) -> vec6:
    """``[rotation error (axis·angle, small-angle), translation error]`` of ``pose`` against ``target``."""
    q = wp.transform_get_rotation(pose)
    qt = wp.transform_get_rotation(target)
    dq = wp.quat_inverse(qt) * q
    sign = wp.where(dq[3] < 0.0, -2.0, 2.0)
    dp = wp.transform_get_translation(pose) - wp.transform_get_translation(target)
    return vec6(sign * dq[0], sign * dq[1], sign * dq[2], dp[0], dp[1], dp[2])


@wp.func
def se2_between(a: wp.vec3, b: wp.vec3, measured: wp.vec3) -> wp.vec3:
    """Relative planar pose ``a⁻¹ b`` minus the measured one (x, y in a's frame, angle wrapped)."""
    c = wp.cos(a[2])
    s = wp.sin(a[2])
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    angle = b[2] - a[2] - measured[2]
    angle = wp.atan2(wp.sin(angle), wp.cos(angle))
    return wp.vec3(c * dx + s * dy - measured[0], -s * dx + c * dy - measured[1], angle)


@wp.func
def se2_prior(pose: wp.vec3, target: wp.vec3) -> wp.vec3:
    """Planar pose minus a target (angle wrapped)."""
    angle = pose[2] - target[2]
    return wp.vec3(pose[0] - target[0], pose[1] - target[1], wp.atan2(wp.sin(angle), wp.cos(angle)))


ANALYTIC_JACOBIANS = {reprojection: (reprojection_jacobian, (0,))}
"""Built-in residual -> (analytic Jacobian, the inputs it differentiates). add_factor uses it when it
gets no ``jacobian=`` and exactly those inputs are states (else Warp autodiff)."""
