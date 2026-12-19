# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Least Squares IK
#
# Real-time inverse kinematics for many Franka Emika Panda arms at once, as
# in teleoperation, motion retargeting or a policy that outputs end-effector
# targets: every environment's gripper tracks its own moving target pose
# (a circle in front of the robot, gripper pointing down) at 100 Hz.
#
# Each control step updates the targets and runs a few Levenberg-Marquardt
# iterations warm-started from the previous step's joint angles, all inside
# one CUDA graph. Joint limits are box bounds on the joint angles. The
# kinematics (the Panda's URDF joint frames) are a custom factor, an
# ordinary @wp.func with its analytic (geometric) Jacobian; --autodiff uses
# Warp autodiff instead.
#
# With --constrained, an inequality keeps the elbow above a height and the
# augmented Lagrangian solves each step.
#
###########################################################################

import argparse
import math

import numpy as np

import warp as wp
import warp.optim.least_squares as ls

DOF = 7
vec7 = wp.types.vector(DOF, wp.float32)
vec6 = wp.types.vector(6, wp.float32)
mat77 = wp.types.matrix((DOF, 7), wp.float32)

# The Panda arm (franka_description): joint i first moves by its origin (xyz, rpy) in the parent
# frame, then rotates about its local z axis.
JOINT_ORIGINS = [  # xyz, rpy
    ((0.0, 0.0, 0.333), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (-math.pi / 2, 0.0, 0.0)),
    ((0.0, -0.316, 0.0), (math.pi / 2, 0.0, 0.0)),
    ((0.0825, 0.0, 0.0), (math.pi / 2, 0.0, 0.0)),
    ((-0.0825, 0.384, 0.0), (-math.pi / 2, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (math.pi / 2, 0.0, 0.0)),
    ((0.088, 0.0, 0.0), (math.pi / 2, 0.0, 0.0)),
]
FLANGE_TO_TCP = ((0.0, 0.0, 0.107 + 0.1034), (0.0, 0.0, -math.pi / 4))  # flange + hand, to the fingertip center
LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], np.float32)
UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973], np.float32)
READY = np.array([0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4], np.float32)


def rpy_to_quat(roll, pitch, yaw):
    """(x, y, z, w) of R = Rz(yaw) Ry(pitch) Rx(roll), the URDF convention."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


@wp.struct
class Panda:
    """The kinematic model, shared by all environments: one row (x, y, z, qx, qy, qz, qw) per joint
    origin, and the flange-to-fingertip transform."""

    origins: mat77
    tcp: wp.transform


@wp.func
def joint_origin(panda: Panda, i: int) -> wp.transform:
    return wp.transform(
        wp.vec3(panda.origins[i, 0], panda.origins[i, 1], panda.origins[i, 2]),
        wp.quat(panda.origins[i, 3], panda.origins[i, 4], panda.origins[i, 5], panda.origins[i, 6]),
    )


@wp.func
def link_pose(q: vec7, panda: Panda, link: int) -> wp.transform:
    """Pose of joint frame `link` (1..7) in the base frame; link 8 is the fingertip center."""
    pose = wp.transform_identity()
    for i in range(DOF):
        if i < link:
            rotation = wp.transform(wp.vec3(), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), q[i]))
            pose = pose * joint_origin(panda, i) * rotation
    if link > DOF:
        pose = pose * panda.tcp
    return pose


@wp.func
def reach(q: vec7, panda: Panda, target: wp.transform) -> vec6:
    """Fingertip pose error against the target: [rotation (rad), translation (m)]."""
    return ls.factors.pose_error(link_pose(q, panda, DOF + 1), target)


mat67 = wp.types.matrix((6, DOF), wp.float32)


@wp.func
def reach_jacobian(q: vec7, panda: Panda, target: wp.transform) -> mat67:
    """Analytic Jacobian of `reach`: joint i turns about its world axis a_i through o_i, so the
    fingertip moves by a_i x (p - o_i) and its orientation by Ω = a_i (left, world frame); the
    rotation error 2 sign(w) vec(qt⁻¹ q) changes by sign(w) vec(qt⁻¹ [a_i, 0] q)."""
    tip = link_pose(q, panda, DOF + 1)
    p = wp.transform_get_translation(tip)
    qt_inv = wp.quat_inverse(wp.transform_get_rotation(target))
    tip_q = wp.transform_get_rotation(tip)
    sign = wp.where((qt_inv * tip_q)[3] < 0.0, -1.0, 1.0)
    jacobian = mat67()
    frame = wp.transform_identity()
    for i in range(DOF):
        frame = frame * joint_origin(panda, i)  # joint i's frame before its rotation
        axis = wp.quat_rotate(wp.transform_get_rotation(frame), wp.vec3(0.0, 0.0, 1.0))
        moved = wp.cross(axis, p - wp.transform_get_translation(frame))
        turned = qt_inv * wp.quat(axis[0], axis[1], axis[2], 0.0) * tip_q
        for r in range(3):
            jacobian[r, i] = sign * turned[r]
            jacobian[3 + r, i] = moved[r]
        frame = frame * wp.transform(wp.vec3(), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), q[i]))
    return jacobian


@wp.func
def elbow_above(q: vec7, panda: Panda, height: float) -> float:
    """Inequality c <= 0: the elbow (joint 4's frame) stays above `height`."""
    return height - wp.transform_get_translation(link_pose(q, panda, 4))[2]


@wp.kernel
def update_targets(
    step: wp.array(dtype=int),
    centers: wp.array(dtype=wp.vec3),
    phases: wp.array(dtype=float),
    dt: float,
    targets: wp.array(dtype=wp.transform),
):
    """Every environment's target moves on a 12 cm circle (one turn in 2 s), gripper pointing down."""
    i = wp.tid()
    t = float(step[0]) * dt
    angle = phases[i] + wp.pi * t
    offset = wp.vec3(0.0, 0.12 * wp.cos(angle), 0.12 * wp.sin(angle))
    down = wp.quat(1.0, 0.0, 0.0, 0.0)  # 180 degrees about x
    targets[i] = wp.transform(centers[i] + offset, down)


@wp.kernel
def advance(step: wp.array(dtype=int)):
    step[0] = step[0] + 1


@wp.kernel
def tracking_errors(
    q: wp.array2d(dtype=float),
    panda: wp.array(dtype=Panda),
    targets: wp.array(dtype=wp.transform),
    position: wp.array(dtype=float),
    rotation: wp.array(dtype=float),
):
    i = wp.tid()
    joints = vec7()
    for j in range(DOF):
        joints[j] = q[i, j]
    error = reach(joints, panda[0], targets[i])
    rotation[i] = wp.length(wp.vec3(error[0], error[1], error[2]))
    position[i] = wp.length(wp.vec3(error[3], error[4], error[5]))


class Example:
    def __init__(
        self, num_envs=4096, iterations_per_step=5, constrained=False, execution="thread", jacobian=None, seed=0
    ):
        rng = np.random.default_rng(seed)
        self.num_envs = num_envs
        self.dt = 0.01  # 100 Hz control
        self.iterations_per_step = iterations_per_step

        panda = Panda()
        panda.origins = mat77(*[v for xyz, rpy in JOINT_ORIGINS for v in (*xyz, *rpy_to_quat(*rpy))])
        panda.tcp = wp.transform(wp.vec3(*FLANGE_TO_TCP[0]), wp.quat(*rpy_to_quat(*FLANGE_TO_TCP[1])))
        self.panda = wp.array([panda], dtype=Panda)  # (1,): shared

        # Per environment: a circle center in front of the robot and a phase; arms start at the ready pose.
        centers = np.stack(
            [rng.uniform(0.45, 0.6, num_envs), rng.uniform(-0.15, 0.15, num_envs), rng.uniform(0.3, 0.5, num_envs)], 1
        )
        self.centers = wp.array(centers.astype(np.float32), dtype=wp.vec3)
        self.phases = wp.array(rng.uniform(0.0, 2 * math.pi, num_envs).astype(np.float32), dtype=float)
        self.q = wp.array(np.tile(READY, (num_envs, 1)), dtype=float)  # (N, 7): the joint angles
        self.targets = wp.empty(num_envs, dtype=wp.transform)
        self.step_index = wp.zeros(1, dtype=int)

        q = ls.States(self.q, ls.Vector(DOF), lower=wp.array(LOWER[None]), upper=wp.array(UPPER[None]))
        problem = ls.Problem()
        problem.add_factor(reach, q, self.panda, self.targets, jacobian=jacobian or reach_jacobian)
        # Blocks solve with cuSolverDx where this Warp build has it (MathDx); tiles and threads
        # always use the built-in Cholesky.
        solver = "cusolverdx" if execution == "block" and ls.cusolverdx_available() else "cholesky"
        if constrained:
            problem.add_constraint(elbow_above, q, self.panda, 0.25, kind="inequality")
            self.solver = ls.AugmentedLagrangian(
                problem, execution=execution, linear_solver=solver, constraint_tolerance=1e-4
            )
        else:
            self.solver = ls.LevenbergMarquardt(problem, execution=execution, linear_solver=solver)

        # Settle on the first targets, then capture one control step.
        wp.launch(
            update_targets, dim=num_envs, inputs=[self.step_index, self.centers, self.phases, self.dt, self.targets]
        )
        self.solver.solve(start_mode=ls.Start.FRESH)
        with wp.ScopedCapture() as capture:
            self.control_step()
        self.graph = capture.graph

    def control_step(self):
        wp.launch(advance, dim=1, inputs=[self.step_index])
        wp.launch(
            update_targets,
            dim=self.num_envs,
            inputs=[self.step_index, self.centers, self.phases, self.dt, self.targets],
        )
        # Warm start: keep the damping from the last step; the joints already hold the last answer.
        self.solver.solve(iteration_budget=self.iterations_per_step, start_mode=ls.Start.WARM)

    def step(self):
        wp.capture_launch(self.graph)

    def errors(self):
        position = wp.empty(self.num_envs, dtype=float)
        rotation = wp.empty(self.num_envs, dtype=float)
        wp.launch(tracking_errors, dim=self.num_envs, inputs=[self.q, self.panda, self.targets, position, rotation])
        return position.numpy(), rotation.numpy()


def run(example, steps):
    """Mean milliseconds per control step, and the tracking errors after every step."""
    start, end = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
    example.step()  # warm up
    wp.synchronize()
    positions, rotations = [], []
    total = 0.0
    for _ in range(steps):
        wp.record_event(start)
        example.step()
        wp.record_event(end)
        wp.synchronize()
        total += wp.get_event_elapsed_time(start, end)
        position, rotation = example.errors()
        positions.append(position)
        rotations.append(rotation)
    return total / steps, np.concatenate(positions), np.concatenate(rotations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--device", type=str, default=None, help="Override the default Warp device.")
    parser.add_argument("--num-envs", type=int, nargs="+", default=[1024, 4096, 16384, 65536])
    parser.add_argument("--steps", type=int, default=200, help="Control steps (100 Hz) to track.")
    parser.add_argument("--iterations", type=int, default=5, help="LM iterations per control step.")
    parser.add_argument("--constrained", action="store_true", help="Keep the elbow above 25 cm (AL).")
    parser.add_argument("--execution", choices=("thread", "tile", "block"), default="thread")
    parser.add_argument("--autodiff", action="store_true", help="Warp autodiff instead of the analytic Jacobian.")
    args = parser.parse_known_args()[0]

    with wp.ScopedDevice(args.device):
        for n in args.num_envs:
            jacobian = ls.Autodiff() if args.autodiff else None
            example = Example(n, args.iterations, args.constrained, args.execution, jacobian)
            ms, position, rotation = run(example, args.steps)
            result = example.solver.result.numpy()
            extra = f", max violation {result['max_violation'].max():.1e}" if args.constrained else ""
            print(
                f"Panda IK{' + AL' if args.constrained else ''} ({args.execution}) envs={n:6d}: {ms:7.3f} ms/step, "
                f"position error median {np.median(position) * 1e6:.2f} um, "
                f"99% {np.percentile(position, 99) * 1e3:.2f} mm, "
                f"rotation error 99% {np.degrees(np.percentile(rotation, 99)):.3f} deg{extra}"
            )
