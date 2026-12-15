# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare matrix and scalar second-order jets for a Neo-Hookean energy.

Differentiate with respect to either the nine entries of the deformation
gradient or the twelve coordinates of a tetrahedron with identity rest shape.
Each kernel has its own module. Its first launch on one element measures code
generation, compilation, and loading with a fresh cache after initializing the
compiler with a separate kernel. Warm launches write
the value, gradient, and Hessian for every element.

    uv run -m warp.examples.benchmarks.benchmark_jet_hessian --device cuda:0
"""

import argparse
import statistics
import tempfile
import time
from typing import Any

import numpy as np

import warp as wp


@wp.kernel(module="unique", enable_backward=False)
def init_compiler(out: wp.array[int]):
    out[0] = 0


@wp.func
def neo_hookean(i1: Any, det: Any):
    log_j = wp.log(det)
    return 0.5 * (i1 - 3.0) - log_j + 0.5 * log_j * log_j


@wp.func
def matrix_energy(f: Any):
    return neo_hookean(wp.ddot(f, f), wp.determinant(f))


@wp.func
def scalar_energy(a: Any, b: Any, c: Any, d: Any, e: Any, f: Any, g: Any, h: Any, i: Any):
    i1 = (a * a + b * b + c * c) + (d * d + e * e + f * f) + (g * g + h * h + i * i)
    det = a * (e * i - f * h) + b * (f * g - d * i) + c * (d * h - e * g)
    return neo_hookean(i1, det)


def energy_kernel(J, vertices, use_matrix):
    if vertices:

        @wp.kernel(module="unique", enable_backward=False)
        def tet_kernel(x: wp.array2d[wp.vec3], out: wp.array[J.scalar]):
            t = wp.tid()
            p0, p1, p2, p3 = J.seed(x[t, 0], x[t, 1], x[t, 2], x[t, 3])
            u, v, w = p1 - p0, p2 - p0, p3 - p0
            if wp.static(use_matrix):
                out[t] = matrix_energy(J.make_mat33(u, v, w))
            else:
                out[t] = scalar_energy(u.x, v.x, w.x, u.y, v.y, w.y, u.z, v.z, w.z)

        return tet_kernel

    @wp.kernel(module="unique", enable_backward=False)
    def density_kernel(x: wp.array[wp.mat33], out: wp.array[J.scalar]):
        t = wp.tid()
        f = x[t]
        if wp.static(use_matrix):
            out[t] = matrix_energy(J.seed(f))
        else:
            out[t] = scalar_energy(
                J.variable(f[0, 0], 0),
                J.variable(f[0, 1], 1),
                J.variable(f[0, 2], 2),
                J.variable(f[1, 0], 3),
                J.variable(f[1, 1], 4),
                J.variable(f[1, 2], 5),
                J.variable(f[2, 0], 6),
                J.variable(f[2, 1], 7),
                J.variable(f[2, 2], 8),
            )

    return density_kernel


def compare(vertices, elements, reps, device):
    rng = np.random.default_rng(2185)
    gradients = np.eye(3) + rng.uniform(-0.1, 0.1, (elements, 3, 3))
    if vertices:
        points = np.zeros((elements, 4, 3))
        points[:, 1:] = gradients.transpose(0, 2, 1)
        x = wp.array(points, dtype=wp.vec3, device=device)
    else:
        x = wp.array(gradients, dtype=wp.mat33, device=device)

    space = wp.JetSpace2((wp.vec3,) * 4 if vertices else wp.mat33)
    results = []
    for use_matrix in (False, True):
        out = wp.empty(elements, dtype=space.scalar, device=device)
        start = time.perf_counter()
        kernel = energy_kernel(space, vertices, use_matrix)
        wp.launch(kernel, 1, inputs=[x, out], device=device)
        wp.synchronize_device(device)
        cold = time.perf_counter() - start
        wp.launch(kernel, elements, inputs=[x, out], device=device)
        wp.synchronize_device(device)
        times = []
        for _ in range(reps):
            start = time.perf_counter()
            wp.launch(kernel, elements, inputs=[x, out], device=device)
            wp.synchronize_device(device)
            times.append(time.perf_counter() - start)
        print(
            f"{'vertices' if vertices else 'F':>8}  {'matrix' if use_matrix else 'scalar':>6}"
            f"  {cold:9.3f}  {statistics.median(times) * 1000:9.3f}",
            flush=True,
        )
        results.append(out.numpy())
    for field in ("value", "grad", "hess"):
        np.testing.assert_allclose(results[1][field], results[0][field], rtol=2e-5, atol=2e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--input", choices=("F", "vertices"), help="Run only the selected input layout.")
    parser.add_argument("--elements", type=int, default=8192)
    parser.add_argument("--reps", type=int, default=25)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as cache:
        wp.config.kernel_cache_dir = cache
        device = wp.get_device(args.device)
        wp.launch(init_compiler, 1, inputs=[wp.empty(1, dtype=int, device=device)], device=device)
        wp.synchronize_device(device)
        print("   input    form    cold(s)   warm(ms)", flush=True)
        for layout in ("F", "vertices") if args.input is None else (args.input,):
            compare(layout == "vertices", args.elements, args.reps, device)


if __name__ == "__main__":
    main()
