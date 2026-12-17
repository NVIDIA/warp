# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Least Squares Bundle Adjustment
#
# Many small bundle adjustments at once: in every environment a rig of 4
# cameras observes the same 16 markers. Camera poses and marker positions
# are refined together from their reprojections.
#
# The observation graph (which camera sees which marker) is the structure:
# two int32 index arrays shared by the whole batch, cams[obs_cam] and
# markers[obs_marker]. It is run-time data: rewriting the index arrays
# changes the graph without recompiling. Per-environment occlusions are an
# active mask. Two pose priors fix the gauge (origin, orientation, scale).
#
# Each observation touches one camera and one marker, so the normal equations
# are accumulated block by block (jacobian_storage="accumulate") and the
# 72 x 72 system is factored by cuSolverDx.
#
###########################################################################

import argparse

import numpy as np

import warp as wp
import warp.optim.least_squares as ls

CAMERAS = 4
MARKERS = 16
SEEN_PER_CAMERA = 12


def look_at_origin(position):
    """camera_from_world of a camera at `position` looking at the origin (x right, y down, z forward)."""
    forward = -position / np.linalg.norm(position)
    right = np.cross([0.0, 0.0, 1.0], forward)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    world_from_camera_rotation = wp.quat_from_matrix(wp.mat33(*np.stack([right, down, forward], axis=1).flatten()))
    camera_from_world = wp.transform_inverse(wp.transform(wp.vec3(*position), world_from_camera_rotation))
    return np.array([*camera_from_world.p, *camera_from_world.q])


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


@wp.kernel
def project(
    cams: wp.array2d(dtype=wp.transform),
    markers: wp.array2d(dtype=wp.vec3),
    obs_cam: wp.array2d(dtype=wp.int32),
    obs_marker: wp.array2d(dtype=wp.int32),
    intrinsics: wp.array(dtype=wp.vec4),
    pixels: wp.array2d(dtype=wp.vec2),
):
    """Synthetic observations: the reprojection residual against a zero pixel is the projection."""
    i, k = wp.tid()
    camera = cams[i, obs_cam[0, k]]
    marker = markers[i, obs_marker[0, k]]
    pixels[i, k] = ls.factors.reprojection(camera, marker, wp.vec2(0.0, 0.0), intrinsics[0])


class Example:
    def __init__(self, num_problems=10_000, seed=0):
        rng = np.random.default_rng(seed)
        n = num_problems
        self.intrinsics_np = np.array([600.0, 600.0, 320.0, 240.0], np.float32)

        # The rig: cameras on a 3 m circle, 1 m up, looking at the markers around the origin.
        angles = np.linspace(0.0, 2.0 * np.pi, CAMERAS, endpoint=False)
        rig = np.stack([look_at_origin(np.array([3.0 * np.cos(a), 3.0 * np.sin(a), 1.0])) for a in angles])
        cams = np.repeat(rig[None], n, axis=0)
        cams[..., :3] += rng.normal(scale=0.02, size=(n, CAMERAS, 3))  # per-environment rig variation
        markers = rng.uniform(-0.5, 0.5, size=(n, MARKERS, 3))

        # The observation graph: camera c sees SEEN_PER_CAMERA markers (the same for all environments).
        obs_cam = np.repeat(np.arange(CAMERAS), SEEN_PER_CAMERA)
        obs_marker = np.concatenate([(np.arange(SEEN_PER_CAMERA) + 4 * c) % MARKERS for c in range(CAMERAS)])
        num_obs = len(obs_cam)
        self.obs_cam = wp.array(obs_cam[None].astype(np.int32), dtype=wp.int32)  # (1, 48): shared graph
        self.obs_marker = wp.array(obs_marker[None].astype(np.int32), dtype=wp.int32)
        self.intrinsics = wp.array(self.intrinsics_np[None], dtype=wp.vec4)  # (1,)
        self.pixels = wp.empty((n, num_obs), dtype=wp.vec2)  # (N, 48)
        wp.launch(
            project,
            dim=(n, num_obs),
            inputs=[
                wp.array(cams.astype(np.float32), dtype=wp.transform),
                wp.array(markers.astype(np.float32), dtype=wp.vec3),
                self.obs_cam,
                self.obs_marker,
                self.intrinsics,
                self.pixels,
            ],
        )
        self.pixels.assign(self.pixels.numpy() + rng.normal(scale=0.3, size=(n, num_obs, 2)).astype(np.float32))
        visible = (rng.uniform(size=(n, num_obs)) > 0.05).astype(np.int32)  # 5% occluded per environment

        # Initial guesses: perturbed truth.
        init_cams = cams.copy()
        init_cams[..., :3] += rng.normal(scale=0.03, size=(n, CAMERAS, 3))
        init_cams[..., 3:] = quat_multiply(
            cams[..., 3:], quat_from_rotvec(rng.normal(scale=0.01, size=(n, CAMERAS, 3)))
        )
        init_markers = markers + rng.normal(scale=0.05, size=markers.shape)
        self.truth_markers = markers
        self.initial = (init_cams.astype(np.float32), init_markers.astype(np.float32))

        # The user's arrays.
        self.cams = wp.array(self.initial[0], dtype=wp.transform)  # (N, 4)
        self.markers = wp.array(self.initial[1], dtype=wp.vec3)  # (N, 16)
        self.visible = wp.array(visible, dtype=wp.int32)  # (N, 48)
        self.anchor0 = wp.array(cams[:, 0].astype(np.float32), dtype=wp.transform)  # gauge priors
        self.anchor1 = wp.array(cams[:, 1].astype(np.float32), dtype=wp.transform)

        cam = ls.States(self.cams)
        marker = ls.States(self.markers)
        problem = ls.Problem()
        problem.add_factor(
            ls.factors.reprojection,
            cam[self.obs_cam],
            marker[self.obs_marker],
            self.pixels,
            self.intrinsics,
            loss=ls.Huber(2.0),
            active=self.visible,
        )
        problem.add_factor(ls.factors.pose_error, cam[0], self.anchor0, weight=100.0)
        problem.add_factor(ls.factors.pose_error, cam[1], self.anchor1, weight=100.0)
        # Each observation touches one camera and one marker out of 4 + 16: accumulate the normal
        # equations block by block instead of storing the dense Jacobian, and factor with cuSolverDx.
        # cuSolverDx where this Warp build has it (MathDx), else the built-in Cholesky.
        solver = "cusolverdx" if ls.cusolverdx_available() else "cholesky"
        self.lm = ls.LevenbergMarquardt(
            problem, jacobian_storage="accumulate", linear_solver=solver, max_num_iterations=20
        )

    def reset(self):
        self.cams.assign(self.initial[0])
        self.markers.assign(self.initial[1])

    def step(self):
        # Every repetition restarts from the same guess: an independent solve, not a warm start.
        self.lm.solve(start_mode=ls.Start.FRESH)

    def marker_errors(self):
        return np.linalg.norm(self.markers.numpy() - self.truth_markers, axis=-1)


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
            error = example.marker_errors()
            result = example.lm.result.numpy()
            s = example.lm.sizes
            print(
                f"BA N={n:7d} (n={s.tangent}, m={s.residuals}): {ms:8.3f} ms/solve, iterations {result['iterations'].mean():.1f}, "
                f"marker error median {np.median(error) * 1e3:.2f} mm, 95% {np.percentile(error, 95) * 1e3:.2f} mm"
            )
