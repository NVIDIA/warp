# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Least-Squares Pose Graph
#
# Corrects the drifting trajectories of a thousand robots at once with
# warp.optim.least_squares. Each robot drives once around a loop and records:
#
# - odometry: its motion from each pose to the next, slightly noisy, so the
#   trajectory it integrates (dead reckoning) drifts;
# - loop closures: a few places it recognized as visited before, each a
#   measured relative pose between two poses far apart along the loop. One of
#   them is wrong (a false place recognition).
#
# Every robot is its own problem (environment): its poses are the unknowns,
# SE(2) states (position and heading, stored as 3 x 3 transforms), and every
# measurement is a between factor relating two poses. Unlike a custom
# residual, the between factor is built in: its residual Log(Δ L⁻¹ R) and
# analytic Jacobian come from cuNLSDx, and the solver steps on the manifold
# (x ⊞ δ = x Exp(δ)), so the poses stay valid transforms.
#
# The example solves every robot twice, with plain least squares and with a
# robust loss on the loop closures, and reports the position error of each
# against the true trajectory. The false closure is a gross error: plain least
# squares bends the whole loop to meet it. The robust loss is Cauchy's, whose
# pull on a residual fades as the residual grows, so the false closure ends up
# with almost no say (Huber's only caps that pull, which is not enough here).
#
###########################################################################

import numpy as np

import warp as wp
import warp.optim.least_squares as ls

# ---- SE(2) on the host: poses as 3 x 3 transforms [[cos, -sin, x], [sin, cos, y], [0, 0, 1]].


def se2(x, y, theta):
    """The transforms of arrays of positions and headings, shape (..., 3, 3)."""
    c, s = np.cos(theta), np.sin(theta)
    one, zero = np.ones_like(c), np.zeros_like(c)
    return np.stack([np.stack([c, -s, x], -1), np.stack([s, c, y], -1), np.stack([zero, zero, one], -1)], -2)


def relative(left, right):
    """The between factor's measurement of a pair (L, R): the left pose seen from the right one,
    Δ = R⁻¹ L, which makes its residual Log(Δ L⁻¹ R) zero."""
    return np.linalg.inv(right) @ left


def make_robots(num_robots, num_poses, rng):
    """True trajectories, noisy odometry and loop closures (one false), and the dead-reckoning
    estimate each robot starts from."""
    # The true trajectories: loops of slightly different radii, heading along the circle.
    angle = 2.0 * np.pi * np.arange(num_poses) / num_poses
    radius = rng.uniform(8.0, 12.0, (num_robots, 1))
    truth = se2(
        radius * np.cos(angle), radius * np.sin(angle), np.broadcast_to(angle + 0.5 * np.pi, (num_robots, num_poses))
    )

    def noisy(transforms, xy_sigma, theta_sigma):
        shape = transforms.shape[:-2]
        noise = se2(
            rng.normal(0.0, xy_sigma, shape), rng.normal(0.0, xy_sigma, shape), rng.normal(0.0, theta_sigma, shape)
        )
        return transforms @ noise

    # Odometry: pose i (left) seen from pose i + 1 (right).
    odometry_pairs = np.stack([np.arange(num_poses - 1), np.arange(1, num_poses)], axis=1)
    odometry = noisy(relative(truth[:, :-1], truth[:, 1:]), 0.05, 0.01)

    # Loop closures between poses far apart; the last one is false: a random relative pose.
    closure_pairs = np.array(
        [
            [num_poses // 2, 0],
            [3 * num_poses // 4, num_poses // 4],
            [num_poses - 1, 1],
            [num_poses // 3, num_poses // 8],
        ]
    )
    closures = noisy(relative(truth[:, closure_pairs[:, 0]], truth[:, closure_pairs[:, 1]]), 0.02, 0.005)
    closures[:, -1] = se2(
        rng.uniform(-5.0, 5.0, num_robots), rng.uniform(-5.0, 5.0, num_robots), rng.uniform(-np.pi, np.pi, num_robots)
    )

    # Dead reckoning: start at the true first pose and chain the odometry, T_{i+1} = T_i Δ_i⁻¹.
    estimate = np.empty_like(truth)
    estimate[:, 0] = truth[:, 0]
    for i in range(num_poses - 1):
        estimate[:, i + 1] = estimate[:, i] @ np.linalg.inv(odometry[:, i])
    return truth, odometry_pairs, odometry, closure_pairs, closures, estimate


def position_errors(poses, truth):
    """The RMS position error of each robot's trajectory."""
    return np.sqrt(np.mean(np.sum((poses[..., :2, 2] - truth[..., :2, 2]) ** 2, axis=-1), axis=-1))


class Example:
    def __init__(self, num_robots=1024, num_poses=24, seed=0):
        rng = np.random.default_rng(seed)
        data = make_robots(num_robots, num_poses, rng)
        self.truth, self.odometry_pairs, odometry, self.closure_pairs, closures, self.estimate = data
        self.num_robots = num_robots
        self.num_poses = num_poses
        # Measurements: one transform per factor and robot, (robots, factors).
        self.odometry = wp.array(odometry.astype(np.float32), dtype=wp.mat33)
        self.closures = wp.array(closures.astype(np.float32), dtype=wp.mat33)

    def solve(self, closure_loss=None):
        """Correct every robot's trajectory; returns the poses (robots, poses, 3, 3) and the solve result."""
        # The unknowns: every robot's poses, starting from dead reckoning, solved in place.
        poses = wp.array(self.estimate.astype(np.float32), dtype=wp.mat33)
        problem = ls.Problem(num_envs=self.num_robots)
        # Pose 0 stays where it is: it fixes the frame, which the relative measurements leave free.
        states = problem.add_states(poses, ls.Manifold.SE2, constant=[0])

        # Between factors: factor f relates poses pairs[f, 0] (left) and pairs[f, 1] (right).
        problem.add_between(states, self.odometry, self.odometry_pairs)
        problem.add_between(states, self.closures, self.closure_pairs, loss=closure_loss)

        result = ls.Solver(max_iterations=50).solve(problem)
        return poses.numpy(), result

    def run(self):
        print(f"{self.num_robots} robots, {self.num_poses} SE(2) poses each, one false loop closure per robot")
        initial = position_errors(self.estimate, self.truth)
        print(f"{'dead reckoning':>20}: position error {initial.mean():.3f} m (mean RMS)")
        errors = {}
        for name, loss in (("plain least squares", None), ("Cauchy loss", ls.RobustLoss("cauchy", 0.1))):
            poses, result = self.solve(loss)
            errors[name] = position_errors(poses, self.truth)
            print(
                f"{name:>20}: position error {errors[name].mean():.3f} m (mean RMS), "
                f"{100 * result.converged().mean():5.1f}% converged, "
                f"{result.iterations.numpy().mean():.1f} iterations on average"
            )
        return errors


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--device", type=str, default=None, help="Override the default Warp device (CUDA only).")
    parser.add_argument("--num-robots", type=int, default=1024, help="Robots (problems) solved at once.")
    parser.add_argument(
        "--num-poses", type=int, default=24, help="Poses per robot (at most 31: 3 unknowns each, 91 per robot)."
    )
    args = parser.parse_known_args()[0]

    with wp.ScopedDevice(args.device):
        example = Example(num_robots=args.num_robots, num_poses=args.num_poses)
        errors = example.run()
        if errors["Cauchy loss"].mean() > 0.3:
            raise RuntimeError("The robust solve left too large a position error")
