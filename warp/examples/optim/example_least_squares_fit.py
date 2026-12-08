# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Least-Squares Parameter Fitting
#
# Fits a model to measurements for thousands of channels at once with
# warp.optim.least_squares: here the ring-down of vibration sensors, each
# channel recording a damped oscillation
#
#     y(t) = A exp(-b t) cos(w t + phi) + c
#
# whose five parameters (amplitude A, damping b, frequency w, phase phi,
# offset c) are unknown. Every channel is its own problem: one parameter
# vector, one residual per sample, y_i - y(t_i). The samples carry noise and a
# few spikes (outliers).
#
# What the user writes is the model as a Warp function; the solver supplies
# the rest: derivatives (finite differences on the parameters, unless a
# Jacobian function is given), Levenberg-Marquardt with its step control,
# and the dense solve of each channel's 5 x 5 system, every channel in
# parallel. Two features of the solver matter here:
#
# - a robust loss (Huber): the spikes would otherwise pull the fit away;
# - bounds on the parameters: amplitude and damping stay non-negative and the
#   frequency inside the sensor's band, however far a step would take them.
#
# The example fits every channel twice, with plain least squares and with the
# Huber loss, and reports how many channels recover the true parameters.
#
###########################################################################

import numpy as np

import warp as wp
import warp.optim.least_squares as ls

vec5 = wp.types.vector(length=5, dtype=wp.float32)

# Bounds of (A, b, w, phi, c): non-negative amplitude and damping, the sensor's frequency band.
LOWER = [0.0, 0.0, 2.0, -np.inf, -np.inf]
UPPER = [np.inf, np.inf, 12.0, np.inf, np.inf]


@wp.func
def ring_down(p: vec5, t: float, y: float) -> float:
    """Residual of one sample: the measured value y at time t minus the model."""
    model = p[0] * wp.exp(-p[1] * t) * wp.cos(p[2] * t + p[3]) + p[4]
    return y - model


def make_channels(num_channels, num_samples, outlier_fraction, rng):
    """True parameters, noisy samples with spikes, and a rough initial estimate per channel."""
    truth = np.stack(
        [
            rng.uniform(0.5, 2.0, num_channels),  # A
            rng.uniform(0.2, 1.0, num_channels),  # b
            rng.uniform(3.0, 10.0, num_channels),  # w
            rng.uniform(-np.pi, np.pi, num_channels),  # phi
            rng.uniform(-0.2, 0.2, num_channels),  # c
        ],
        axis=1,
    )
    t = np.linspace(0.0, 4.0, num_samples)
    A, b, w, phi, c = (truth[:, k : k + 1] for k in range(5))
    y = A * np.exp(-b * t) * np.cos(w * t + phi) + c + rng.normal(0.0, 0.02, (num_channels, num_samples))
    spikes = rng.random((num_channels, num_samples)) < outlier_fraction
    y[spikes] += rng.choice([-1.0, 1.0], spikes.sum()) * rng.uniform(0.5, 1.5, spikes.sum())
    # A rough start, as a coarse spectrum peak and an envelope estimate would give.
    guess = truth * rng.uniform([0.8, 0.7, 0.97, 1.0, 1.0], [1.2, 1.3, 1.03, 1.0, 1.0], truth.shape)
    guess[:, 3] += rng.uniform(-0.3, 0.3, num_channels)
    guess[:, 4] += rng.uniform(-0.05, 0.05, num_channels)
    return truth, t, y, guess


class Example:
    def __init__(self, num_channels=4096, num_samples=64, outlier_fraction=0.05, seed=0):
        rng = np.random.default_rng(seed)
        self.truth, t, y, self.guess = make_channels(num_channels, num_samples, outlier_fraction, rng)
        self.num_channels = num_channels
        self.num_samples = num_samples
        self.times = wp.array(t.astype(np.float32), dtype=float)  # (samples,): every channel shares them
        self.values = wp.array(y.astype(np.float32), dtype=float)  # (channels, samples)

    def fit(self, loss=None):
        """Fit every channel; returns the fitted parameters (channels, 5) and the solve result."""
        # The unknowns: one parameter vector per channel (environment), solved in place.
        params = wp.array(self.guess.astype(np.float32), dtype=vec5)
        problem = ls.Problem(num_envs=self.num_channels)
        state = problem.add_states(params, ls.Manifold.VECTOR, lower=LOWER, upper=UPPER)

        # One factor per sample: every factor reads the channel's parameters (state 0) and one
        # entry of each data array, the sample time (shared by every channel) and its value.
        problem.add_custom(ring_down, state[0], data=(self.times, self.values), loss=loss)

        result = ls.Solver(max_iterations=50).solve(problem)
        return params.numpy(), result

    def recovered(self, fitted):
        """Channels whose damping and frequency are within 15% and 2% of the truth (the noise limits
        the damping of weak, fast-decaying channels to about 10%)."""
        b_err = np.abs(fitted[:, 1] - self.truth[:, 1]) / self.truth[:, 1]
        w_err = np.abs(fitted[:, 2] - self.truth[:, 2]) / self.truth[:, 2]
        return (b_err < 0.15) & (w_err < 0.02)

    def run(self):
        print(f"{self.num_channels} channels, {self.num_samples} samples each, 5 parameters per channel")
        fractions = {}
        for name, loss in (("plain least squares", None), ("Huber loss", ls.RobustLoss("huber", 0.05))):
            fitted, result = self.fit(loss)
            converged = result.converged().mean()
            fractions[name] = self.recovered(fitted).mean()
            print(
                f"{name:>20}: {100 * fractions[name]:5.1f}% of channels recovered, "
                f"{100 * converged:5.1f}% converged, {result.iterations.numpy().mean():.1f} iterations on average"
            )
        return fractions


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--device", type=str, default=None, help="Override the default Warp device (CUDA only).")
    parser.add_argument("--num-channels", type=int, default=4096, help="Channels (problems) fitted at once.")
    parser.add_argument("--num-samples", type=int, default=64, help="Samples per channel.")
    args = parser.parse_known_args()[0]

    with wp.ScopedDevice(args.device):
        example = Example(num_channels=args.num_channels, num_samples=args.num_samples)
        fractions = example.run()
        if fractions["Huber loss"] < 0.95:
            raise RuntimeError("The robust fit recovered too few channels")
