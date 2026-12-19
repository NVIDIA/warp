# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Least Squares PnP
#
# Estimates the camera pose of many independent images from known 3D points
# and their pixels (perspective-n-point), with 10% outliers handled by a
# Cauchy loss. Each problem is one wp.transform; all problems are solved by
# one Levenberg-Marquardt launch, one thread block per problem.
#
# Shows: ls.States over a user array, per-problem (N, K) data and shared
# (1,) data, the built-in reprojection factor with its analytic Jacobian
# (or Warp autodiff), and timing of the whole batched solve.
#
###########################################################################

import argparse

import numpy as np

import warp as wp
import warp.optim.least_squares as ls


def random_rotations(rng, n, max_angle):
    axis = rng.normal(size=(n, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    angle = max_angle * rng.uniform(-1.0, 1.0, size=(n, 1))
    return np.concatenate([np.sin(angle / 2) * axis, np.cos(angle / 2)], axis=1)  # (x, y, z, w)


def rotate(q, v):
    u, w = q[..., :3], q[..., 3:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


class Example:
    def __init__(self, num_problems=10_000, num_points=64, outliers=0.1, jacobian=None, seed=0):
        rng = np.random.default_rng(seed)
        n, k = num_problems, num_points
        intrinsics = np.array([500.0, 500.0, 320.0, 240.0], np.float32)

        # Ground truth: camera-from-world poses near the identity, points 3-5 m in front.
        q = random_rotations(rng, n, 0.4)
        t = rng.uniform(-0.3, 0.3, size=(n, 3))
        points = np.concatenate([rng.uniform(-1.5, 1.5, (n, k, 2)), rng.uniform(3.0, 5.0, (n, k, 1))], axis=2)
        pc = rotate(q[:, None, :], points) + t[:, None, :]
        pixels = intrinsics[:2] * pc[..., :2] / pc[..., 2:] + intrinsics[2:]
        pixels += rng.normal(scale=0.5, size=pixels.shape)
        bad = rng.uniform(size=(n, k)) < outliers
        pixels[bad] += rng.uniform(-80.0, 80.0, size=(bad.sum(), 2))
        self.truth = np.concatenate([t, q], axis=1)

        # The user's arrays.
        self.initial = np.tile([0, 0, 0, 0, 0, 0, 1.0], (n, 1)).astype(np.float32)
        self.poses = wp.array(self.initial, dtype=wp.transform)
        self.points = wp.array(points.astype(np.float32), dtype=wp.vec3)  # (N, K)
        self.pixels = wp.array(pixels.astype(np.float32), dtype=wp.vec2)  # (N, K)
        self.intrinsics = wp.array(intrinsics[None], dtype=wp.vec4)  # (1,): shared

        problem = ls.Problem()
        problem.add_factor(
            ls.factors.reprojection,
            ls.States(self.poses),
            self.points,
            self.pixels,
            self.intrinsics,
            loss=ls.Cauchy(2.0),
            jacobian=jacobian,
        )
        # Several small problems per thread block (one per tile of threads): 1.5x faster than one
        # problem per block for this n = 6 problem.
        self.lm = ls.LevenbergMarquardt(problem, execution="tile", max_num_iterations=30)

    def reset(self):
        self.poses.assign(self.initial)

    def step(self):
        # Every repetition restarts from the same guess: an independent solve, not a warm start.
        self.lm.solve(start_mode=ls.Start.FRESH)

    def errors(self):
        solution = self.poses.numpy()
        # Angle between unit quaternions q1, q2 (sign-aligned, q and -q are one rotation):
        # |q1 - q2| = 2 sin(angle / 4), so angle = 4 asin(|q1 - q2| / 2).
        sign = np.where(np.sum(solution[:, 3:] * self.truth[:, 3:], axis=1, keepdims=True) < 0.0, -1.0, 1.0)
        distance = np.linalg.norm(sign * solution[:, 3:] - self.truth[:, 3:], axis=1)
        rotation = np.degrees(4.0 * np.arcsin(np.clip(distance / 2.0, 0.0, 1.0)))
        translation = np.linalg.norm(solution[:, :3] - self.truth[:, :3], axis=1)
        return rotation, translation


def benchmark(example, repeats):
    """Mean milliseconds of one batched solve (CUDA events; resets excluded)."""
    start, end = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
    example.reset()
    example.step()  # compile and warm up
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
    parser.add_argument("--num-points", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_known_args()[0]

    with wp.ScopedDevice(args.device):
        for jacobian_name, jacobian in (("analytic", None), ("autodiff", ls.Autodiff())):
            for n in args.num_problems:
                example = Example(n, args.num_points, jacobian=jacobian)
                ms = benchmark(example, args.repeats)
                rotation, translation = example.errors()
                result = example.lm.result.numpy()
                print(
                    f"PnP {jacobian_name:8s} N={n:7d} K={args.num_points}: {ms:8.3f} ms/solve "
                    f"({1e3 * ms / n:.3f} us/problem), iterations {result['iterations'].mean():.1f}, "
                    f"median rot err {np.median(rotation):.3f} deg, median trans err {np.median(translation) * 1e3:.2f} mm"
                )
