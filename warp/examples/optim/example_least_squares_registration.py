# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Least-Squares Registration
#
# Aligns thousands of 3D scans to a model at once with
# warp.optim.least_squares, and shows how to write your own factor.
#
# Each scan sees the same object (here an ellipsoid) from an unknown pose
# T = (R, t), the scan's frame in the model's. Every scan point p is matched
# to a model point q with surface normal n, and the factor is the
# point-to-plane distance
#
#     r = n · (T p - q) = n · (R p + t - q),
#
# which lets a point slide along the surface but not off it. A few matches
# are wrong (outliers); a robust loss keeps them from pulling the pose.
#
# A custom factor is two Warp functions:
#
# - the residual: the states first (here the pose, a wp.transform), then
#   one entry of each per-factor data array (p, q, n); its return type sets
#   the residual size (float: 1);
# - optionally, its Jacobian with respect to the tangent of each state. The
#   optimizer updates a pose as T ⊞ δ = T Exp(δ), δ = [φ, u] (rotation first,
#   in the scan's frame), so to first order T ⊞ δ maps p to
#   R (p + cross(φ, p) + u) + t. With a = Rᵀ n, the normal in the scan's frame,
#
#       dr/dφ = cross(p, a),    dr/du = a.
#
# Without a Jacobian function, the optimizer uses central differences on the
# manifold: easier, but float32 differences are less exact, which can cost
# iterations. The example solves every scan three times (plain least
# squares, the robust loss, and the robust loss with numeric derivatives)
# and reports the pose errors, iterations and times.
#
###########################################################################

import time

import numpy as np

import warp as wp
import warp.optim.least_squares as ls

# ---- The custom factor: point-to-plane distance on an SE(3) pose.


@wp.func
def point_to_plane(pose: wp.transform, p: wp.vec3, q: wp.vec3, n: wp.vec3) -> float:
    """The distance of the scan point p, moved into the model frame, from q's tangent plane."""
    return wp.dot(n, wp.transform_point(pose, p) - q)


# The Jacobian's shape: residual size x tangent size (SE(3): 6).
mat16 = wp.types.matrix(shape=(1, 6), dtype=float)


@wp.func
def point_to_plane_jacobian(pose: wp.transform, p: wp.vec3, q: wp.vec3, n: wp.vec3) -> mat16:
    """d r / d [φ, u] = [cross(p, a), a], with a = Rᵀ n the normal in the scan's frame."""
    a = wp.quat_rotate_inv(wp.transform_get_rotation(pose), n)
    d_phi = wp.cross(p, a)
    J = mat16()
    for k in range(3):
        J[0, k] = d_phi[k]
        J[0, 3 + k] = a[k]
    return J


# ---- Test data on the host.

AXES = np.array([1.0, 0.6, 0.35])  # the ellipsoid's semi-axes: three different, so every pose is observable


def random_rotations(n, max_angle, rng):
    """Rotation matrices about random axes, by angles up to max_angle (radians)."""
    axis = rng.normal(size=(n, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    angle = rng.uniform(0.0, max_angle, (n, 1, 1))
    K = np.zeros((n, 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    K -= K.transpose(0, 2, 1)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K


def to_transforms(R, t):
    """(n, 3, 3) rotations and (n, 3) translations as (n, 7) wp.transform values (p, q xyzw)."""
    quats = np.array([wp.quat_from_matrix(wp.mat33(*r.flatten())) for r in R.astype(np.float32)])
    return np.concatenate([t, quats], axis=1).astype(np.float32)


def make_scans(num_scans, num_points, outlier_fraction, rng):
    """The model points and normals, each scan's points, the true poses and a rough start."""
    # Model: points on the ellipsoid (x/a)² + (y/b)² + (z/c)² = 1, normals ∝ (x/a², y/b², z/c²).
    u = rng.normal(size=(num_points, 3))
    q = AXES * u / np.linalg.norm(u, axis=1, keepdims=True)
    n = q / AXES**2
    n /= np.linalg.norm(n, axis=1, keepdims=True)

    # True poses T = (R, t) and the scans: each point p = Rᵀ (q - t), plus sensor noise.
    R = random_rotations(num_scans, np.pi, rng)
    t = rng.uniform(-1.0, 1.0, (num_scans, 3))
    p = np.einsum("sji,skj->ski", R, q[None] - t[:, None]) + rng.normal(0.0, 0.002, (num_scans, num_points, 3))
    # Wrong matches: some scan points belong to clutter, not to their model point.
    wrong = rng.random((num_scans, num_points)) < outlier_fraction
    p[wrong] = rng.uniform(-1.5, 1.5, (wrong.sum(), 3))

    # The start, as a coarse global alignment would give: within 20 degrees and 10 cm.
    R0 = R @ random_rotations(num_scans, np.radians(20.0), rng)
    t0 = t + rng.normal(0.0, 0.1 / np.sqrt(3.0), (num_scans, 3))
    return q, n, p, (R, t), to_transforms(R0, t0)


def pose_errors(solved, R, t):
    """Each scan's rotation error (degrees) and translation error."""
    q = solved[:, 3:]
    R_solved = np.array([np.array(wp.quat_to_matrix(wp.quat(*v))).reshape(3, 3) for v in q])
    cos = (np.einsum("sij,sij->s", R_solved, R) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))), np.linalg.norm(solved[:, :3] - t, axis=1)


class Example:
    def __init__(self, num_scans=4096, num_points=128, outlier_fraction=0.1, seed=0):
        rng = np.random.default_rng(seed)
        q, n, p, self.truth, self.start = make_scans(num_scans, num_points, outlier_fraction, rng)
        self.num_scans = num_scans
        self.num_points = num_points
        # Per-factor data: (factors,) is shared by every scan, (scans, factors) is per scan.
        self.model_points = wp.array(q.astype(np.float32), dtype=wp.vec3)
        self.model_normals = wp.array(n.astype(np.float32), dtype=wp.vec3)
        self.scan_points = wp.array(p.astype(np.float32), dtype=wp.vec3)

    def register(self, loss=None, analytic=True):
        """Align every scan; returns the poses (scans, 7), the solve result and the solve time (s)."""
        # The unknowns: one pose per scan (environment), solved in place.
        poses = wp.array(self.start, dtype=wp.transform)
        problem = ls.Problem(num_envs=self.num_scans)
        pose = problem.add_states(poses, ls.Manifold.SE3)

        # One factor per point: every factor reads the scan's pose (state 0) and one entry of each
        # data array, in the order of the residual's arguments.
        factor = ls.CustomFactor(
            point_to_plane,
            pose[0],
            data=(self.scan_points, self.model_points, self.model_normals),
            jacobian=point_to_plane_jacobian if analytic else None,
        )
        problem.add_factor(factor, loss=loss)

        optimizer = ls.LevenbergMarquardtOptimizer(max_iterations=50)
        optimizer.optimize(problem)  # the first solve compiles the kernels: time a second one
        wp.copy(poses, wp.array(self.start, dtype=wp.transform))
        wp.synchronize()
        start = time.perf_counter()
        result = optimizer.optimize(problem)
        wp.synchronize()
        return poses.numpy(), result, time.perf_counter() - start

    def run(self):
        print(f"{self.num_scans} scans, {self.num_points} points each, 10% wrong matches")
        cauchy = ls.RobustLoss("cauchy", 0.01)
        errors = {}
        for name, loss, analytic in (
            ("plain least squares", None, True),
            ("Cauchy loss", cauchy, True),
            ("Cauchy, numeric J", cauchy, False),
        ):
            poses, result, seconds = self.register(loss, analytic)
            rotation, translation = pose_errors(poses, *self.truth)
            errors[name] = (rotation, translation)
            print(
                f"{name:>20}: rotation error {np.median(rotation):.3f} deg, translation error "
                f"{1e3 * np.median(translation):.2f} mm (medians), {100 * result.converged().mean():5.1f}% converged, "
                f"{result.iterations.numpy().mean():.1f} iterations on average, {1e3 * seconds:.1f} ms"
            )
        return errors


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--device", type=str, default=None, help="Override the default Warp device (CUDA only).")
    parser.add_argument("--num-scans", type=int, default=4096, help="Scans (problems) registered at once.")
    parser.add_argument("--num-points", type=int, default=128, help="Matched points per scan.")
    args = parser.parse_known_args()[0]

    with wp.ScopedDevice(args.device):
        example = Example(num_scans=args.num_scans, num_points=args.num_points)
        errors = example.run()
        rotation, translation = errors["Cauchy loss"]
        if np.median(rotation) > 0.5 or np.median(translation) > 0.01:
            raise RuntimeError("The robust registration left too large a pose error")
