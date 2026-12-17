# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Least Squares Calibration
#
# Per-environment calibration of a camera mounted on a robot, with custom
# factors and a custom manifold:
#
#   * the camera's mounting pose on the robot (SE3, built in),
#   * its intrinsics fx, fy, cx, cy (a vec4 with box bounds),
#   * the direction of gravity in the world (a unit vector: S², a custom
#     manifold stored as wp.vec3 with a 2-D tangent),
#
# from a checkerboard seen in several robot poses and from accelerometer
# readings. The board corners are shared by all environments and read
# through an index array (ls.Data(corners)[corner]); the robot pose of
# each observation is read through another (ls.Data(robot)[view]).
#
# The three Jacobian modes side by side: the reprojection factor has an
# analytic Jacobian, the gravity factor uses Warp autodiff and the
# intrinsics prior uses central differences.
#
###########################################################################

import argparse

import numpy as np

import warp as wp
import warp.optim.least_squares as ls

VIEWS = 6
CORNERS = 24  # a 6 x 4 board
mat2x10 = wp.types.matrix((2, 10), wp.float32)


# ------------------------------------------------------------------------------------------------
# Custom manifold: unit vectors (S²), tangent = two coordinates in a basis orthogonal to x.


@wp.func
def s2_plus(x: wp.vec3, d: wp.vec2) -> wp.vec3:
    helper = wp.where(wp.abs(x[0]) < 0.9, wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0))
    b1 = wp.normalize(wp.cross(x, helper))
    b2 = wp.cross(x, b1)
    return wp.normalize(x + d[0] * b1 + d[1] * b2)


S2 = ls.Manifold(wp.vec3, 2, s2_plus, name="S2")


# ------------------------------------------------------------------------------------------------
# Custom factors


@wp.func
def board_reprojection(
    robot_from_camera: wp.transform,
    intrinsics: wp.vec4,
    world_from_robot: wp.transform,
    corner: wp.vec3,
    pixel: wp.vec2,
) -> wp.vec2:
    """Pixel error of a board corner (world frame) seen by the robot-mounted camera."""
    world_from_camera = world_from_robot * robot_from_camera
    pc = wp.transform_point(wp.transform_inverse(world_from_camera), corner)
    return wp.vec2(
        intrinsics[0] * pc[0] / pc[2] + intrinsics[2] - pixel[0],
        intrinsics[1] * pc[1] / pc[2] + intrinsics[3] - pixel[1],
    )


@wp.func
def board_reprojection_jacobian(
    robot_from_camera: wp.transform,
    intrinsics: wp.vec4,
    world_from_robot: wp.transform,
    corner: wp.vec3,
    pixel: wp.vec2,
) -> mat2x10:
    """Analytic Jacobian with respect to [φ, rho] of robot_from_camera (6) and the intrinsics (4)."""
    world_from_camera = world_from_robot * robot_from_camera
    pc = wp.transform_point(wp.transform_inverse(world_from_camera), corner)
    iz = 1.0 / pc[2]
    fx = intrinsics[0]
    fy = intrinsics[1]
    # Perturbing robot_from_camera by [φ, rho] moves the camera point to pc - rho + pc x φ (first order),
    # so a row u of ∂π/∂pc gives φ columns u x pc and rho columns -u.
    du = wp.vec3(fx * iz, 0.0, -fx * pc[0] * iz * iz)
    dv = wp.vec3(0.0, fy * iz, -fy * pc[1] * iz * iz)
    ru = wp.cross(du, pc)
    rv = wp.cross(dv, pc)
    return mat2x10(
        ru[0], ru[1], ru[2], -du[0], -du[1], -du[2], pc[0] * iz, 0.0, 1.0, 0.0,
        rv[0], rv[1], rv[2], -dv[0], -dv[1], -dv[2], 0.0, pc[1] * iz, 0.0, 1.0,
    )  # fmt: skip


@wp.func
def gravity_alignment(gravity: wp.vec3, world_from_robot: wp.transform, accel: wp.vec3) -> wp.vec3:
    """The accelerometer (robot frame) reads -gravity rotated into the robot frame."""
    measured_up = wp.normalize(wp.quat_rotate(wp.transform_get_rotation(world_from_robot), accel))
    return measured_up + gravity


@wp.func
def intrinsics_prior(intrinsics: wp.vec4, nominal: wp.vec4) -> wp.vec4:
    """A weak prior: the nominal intrinsics within ~50 px."""
    return 0.02 * (intrinsics - nominal)


def quat_from_rotvec(v):
    """Unit quaternions (x, y, z, w) of rotation vectors (..., 3)."""
    angle = np.linalg.norm(v, axis=-1, keepdims=True)
    axis = v / np.maximum(angle, 1e-12)
    return np.concatenate([np.sin(angle / 2) * axis, np.cos(angle / 2)], axis=-1)


def quat_multiply(a, b):
    """Hamilton products a * b of quaternions (..., 4) in (x, y, z, w) order."""
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        axis=-1,
    )


def quat_rotate(q, v):
    """Rotates vectors v (..., 3) by unit quaternions q (..., 4)."""
    u, w = q[..., :3], q[..., 3:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


@wp.kernel
def observe(
    mount: wp.array(dtype=wp.transform),
    intrinsics: wp.array(dtype=wp.vec4),
    robot: wp.array2d(dtype=wp.transform),
    corners: wp.array2d(dtype=wp.vec3),
    view: wp.array2d(dtype=wp.int32),
    corner: wp.array2d(dtype=wp.int32),
    pixels: wp.array2d(dtype=wp.vec2),
):
    """Synthetic pixels: the reprojection residual against a zero pixel is the projection."""
    i, k = wp.tid()
    pixels[i, k] = board_reprojection(
        mount[i], intrinsics[i], robot[i, view[0, k]], corners[0, corner[0, k]], wp.vec2(0.0, 0.0)
    )


FLIP_X = np.array([1.0, 0.0, 0.0, 0.0])  # 180 degrees about x: the camera looks down


class Example:
    def __init__(self, num_problems=10_000, seed=0):
        rng = np.random.default_rng(seed)
        n = num_problems
        nominal = np.array([600.0, 600.0, 320.0, 240.0], np.float32)

        # Truth per environment.
        intrinsics = nominal + rng.normal(scale=[15.0, 15.0, 5.0, 5.0], size=(n, 4))
        mount_rot = quat_multiply(quat_from_rotvec(rng.normal(scale=0.05, size=(n, 3))), FLIP_X)
        mount_position = np.array([0.05, 0.0, 0.1]) + rng.normal(scale=0.01, size=(n, 3))
        mount = np.concatenate([mount_position, mount_rot], axis=1)
        tilt = quat_from_rotvec(np.concatenate([rng.normal(scale=0.02, size=(n, 2)), np.zeros((n, 1))], axis=1))
        gravity = quat_rotate(tilt, np.array([0.0, 0.0, -1.0]))

        # Robot poses above the board (shared base path, per-environment jitter).
        base = np.array(
            [[0.1 * np.cos(a), 0.1 * np.sin(a), 0.6] for a in np.linspace(0, 2 * np.pi, VIEWS, endpoint=False)]
        )
        robot_pos = base[None] + rng.normal(scale=0.01, size=(n, VIEWS, 3))
        robot = np.concatenate([robot_pos, quat_from_rotvec(rng.normal(scale=0.1, size=(n, VIEWS, 3)))], axis=-1)

        # Board corners on the floor (shared), and the observation structure: (view, corner) pairs.
        gx, gy = np.meshgrid(np.arange(6) * 0.04 - 0.1, np.arange(4) * 0.04 - 0.06)
        corners = np.stack([gx.ravel(), gy.ravel(), np.zeros(CORNERS)], axis=1)
        view = np.repeat(np.arange(VIEWS), CORNERS)
        corner = np.tile(np.arange(CORNERS), VIEWS)

        # The user's data arrays.
        robot_d = wp.array(robot.astype(np.float32), dtype=wp.transform)  # (N, VIEWS)
        corners_d = wp.array(corners[None].astype(np.float32), dtype=wp.vec3)  # (1, CORNERS): shared
        view_d = wp.array(view[None].astype(np.int32), dtype=wp.int32)  # (1, VIEWS * CORNERS)
        corner_d = wp.array(corner[None].astype(np.int32), dtype=wp.int32)
        pixels_d = wp.empty((n, VIEWS * CORNERS), dtype=wp.vec2)  # (N, VIEWS * CORNERS)
        nominal_d = wp.array(nominal[None], dtype=wp.vec4)  # (1,)

        # Synthesize pixels (with the true mount and intrinsics) and accelerometer readings.
        truth = [
            wp.array(mount.astype(np.float32), dtype=wp.transform),
            wp.array(intrinsics.astype(np.float32), dtype=wp.vec4),
        ]
        wp.launch(observe, dim=(n, VIEWS * CORNERS), inputs=[*truth, robot_d, corners_d, view_d, corner_d, pixels_d])
        pixels_d.assign(pixels_d.numpy() + rng.normal(scale=0.2, size=(n, VIEWS * CORNERS, 2)).astype(np.float32))
        robot_inverse = robot[..., 3:] * np.array([-1.0, -1.0, -1.0, 1.0])
        accel = quat_rotate(robot_inverse, -gravity[:, None, :]) + rng.normal(scale=0.005, size=(n, VIEWS, 3))
        accel_d = wp.array(accel.astype(np.float32), dtype=wp.vec3)  # (N, VIEWS)
        self.truth = (mount, intrinsics, gravity)

        # Initial guesses: nominal mounting, nominal intrinsics, straight-down gravity.
        self.initial = (
            np.tile(np.concatenate([[0.05, 0.0, 0.1], FLIP_X]), (n, 1)).astype(np.float32),
            np.tile(nominal, (n, 1)).astype(np.float32),
            np.tile([0.0, 0.0, -1.0], (n, 1)).astype(np.float32),
        )

        # The user's arrays.
        self.mount = wp.array(self.initial[0], dtype=wp.transform)
        self.intrinsics = wp.array(self.initial[1], dtype=wp.vec4)
        self.gravity = wp.array(self.initial[2], dtype=wp.vec3)

        mount_s = ls.States(self.mount)
        intrinsics_s = ls.States(
            self.intrinsics, lower=wp.vec4(300.0, 300.0, 200.0, 150.0), upper=wp.vec4(900.0, 900.0, 440.0, 330.0)
        )
        gravity_s = ls.States(self.gravity, S2)
        problem = ls.Problem()
        problem.add_factor(
            board_reprojection,
            mount_s,
            intrinsics_s,
            ls.Data(robot_d)[view_d],
            ls.Data(corners_d)[corner_d],
            pixels_d,
            jacobian=board_reprojection_jacobian,  # (a) analytic
        )
        problem.add_factor(gravity_alignment, gravity_s, robot_d, accel_d)  # (b) Warp autodiff
        problem.add_factor(intrinsics_prior, intrinsics_s, nominal_d, jacobian=ls.Numeric(1e-2))  # (c) numeric
        # cuSolverDx where this Warp build has it (MathDx), else the built-in Cholesky.
        solver = "cusolverdx" if ls.cusolverdx_available() else "cholesky"
        self.lm = ls.LevenbergMarquardt(problem, linear_solver=solver, max_num_iterations=30)

    def reset(self):
        self.mount.assign(self.initial[0])
        self.intrinsics.assign(self.initial[1])
        self.gravity.assign(self.initial[2])

    def step(self):
        # Every repetition restarts from the same guess: an independent solve, not a warm start.
        self.lm.solve(start_mode=ls.Start.FRESH)

    def errors(self):
        mount, intrinsics, gravity = self.truth
        translation = np.linalg.norm(self.mount.numpy()[:, :3] - mount[:, :3], axis=1)
        focal = np.abs(self.intrinsics.numpy()[:, 0] - intrinsics[:, 0])
        angle = np.degrees(np.arccos(np.clip(np.sum(self.gravity.numpy() * gravity, axis=1), -1.0, 1.0)))
        return translation, focal, angle


def benchmark(example, repeats):
    start, end = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
    example.reset()
    example.step()
    times = []
    for _ in range(repeats):
        example.reset()
        wp.record_event(start)
        example.step()
        wp.record_event(end)
        wp.synchronize()
        times.append(wp.get_event_elapsed_time(start, end))
    return float(np.mean(times))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--device", type=str, default=None, help="Override the default Warp device.")
    parser.add_argument("--num-problems", type=int, nargs="+", default=[1_000, 10_000, 100_000])
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_known_args()[0]

    with wp.ScopedDevice(args.device):
        for n in args.num_problems:
            example = Example(n)
            ms = benchmark(example, args.repeats)
            translation, focal, angle = example.errors()
            result = example.lm.result.numpy()
            s = example.lm.sizes
            print(
                f"Calibration N={n:7d} (n={s.tangent}, m={s.residuals}): {ms:8.3f} ms/solve, "
                f"iterations {result['iterations'].mean():.1f}, mount error median {np.median(translation) * 1e3:.2f} mm, "
                f"fx error median {np.median(focal):.2f} px, gravity error median {np.median(angle):.3f} deg"
            )
