# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest
from typing import Any

import numpy as np

import warp as wp
from warp.tests.unittest_utils import add_function_test, get_test_devices

J = wp.JetSpace2((wp.float64, wp.mat22d))
J1 = wp.JetSpace(2, dtype=wp.float64)
J2 = wp.JetSpace2(2, dtype=wp.float64)


@wp.func
def energy_density(mu: Any, F: Any):
    logj = wp.log(wp.determinant(F))
    return mu * (wp.ddot(F, F) - wp.float64(2.0)) / wp.float64(2.0) - mu * logj + logj * logj


@wp.func
def scalar_density(s: Any, a: Any, b: Any, c: Any, d: Any):
    logj = wp.log(a * d - b * c)
    return s * ((a * a + b * b) + (c * c + d * d) - wp.float64(2.0)) / wp.float64(2.0) - s * logj + logj * logj


@wp.kernel(module="unique", enable_backward=False)
def elasticity_kernel(scale: wp.float64, f: wp.mat22d, out: wp.array[J.scalar]):
    mu, F = J.seed(scale, f)
    out[0] = energy_density(mu, F)
    out[1] = scalar_density(
        J.variable(scale, 0),
        J.variable(f[0, 0], 1),
        J.variable(f[0, 1], 2),
        J.variable(f[1, 0], 3),
        J.variable(f[1, 1], 4),
    )


JT = wp.JetSpace2((wp.vec2d,) * 3)


@wp.kernel(module="unique", enable_backward=False)
def triangle_kernel(x0: wp.vec2d, x1: wp.vec2d, x2: wp.vec2d, out: wp.array[JT.scalar]):
    a, b, c = JT.seed(x0, x1, x2)
    u, v = b - a, c - a
    out[0] = energy_density(wp.float64(1.5), JT.make_mat22(u, v))
    out[1] = scalar_density(wp.float64(1.5), u.x, v.x, u.y, v.y)


def test_triangle(test, device):
    """Differentiate a matrix intermediate with respect to the three triangle vertices."""
    out = wp.empty(2, JT.scalar, device=device)
    wp.launch(
        triangle_kernel, 1, inputs=[wp.vec2d(0.1, 0.1), wp.vec2d(1.3, 0.2), wp.vec2d(-0.4, 0.9), out], device=device
    )
    data = out.numpy()
    for field in ("value", "grad", "hess"):
        np.testing.assert_allclose(data[field][0], data[field][1], atol=1e-12)


def test_elasticity(test, device):
    """Compare a Neo-Hookean density in a mixed matrix slot layout to independent scalar seeds."""
    out = wp.empty(2, J.scalar, device=device)
    wp.launch(elasticity_kernel, 1, inputs=[2.3, wp.mat22d(1.3, 0.2, -0.4, 0.9), out], device=device)
    data = out.numpy()
    for field in ("value", "grad", "hess"):
        np.testing.assert_allclose(data[field][0], data[field][1], atol=1e-12)


Mat23 = wp.types.matrix((2, 3), wp.float64)
Mat32 = wp.types.matrix((3, 2), wp.float64)


def check_rectangular_slot(native, rows, cols):
    space = wp.JetSpace2(native)
    col_type = wp.types.vector(cols, wp.float64)

    @wp.kernel(module="unique", enable_backward=False)
    def project(f: native, v: col_type, result: wp.array[space.scalar]):
        a = space.seed(f)
        w = a * v
        restored = wp.transpose(wp.transpose(a))
        for r in range(wp.static(rows)):
            result[r] = w[r] * restored[r, -1]

    def run(test, device):
        """Check the value, gradient, and Hessian of products with a rectangular matrix slot."""
        f = np.arange(1, rows * cols + 1, dtype=float).reshape(rows, cols)
        v = np.arange(1, cols + 1, dtype=float)
        out = wp.empty(rows, space.scalar, device=device)
        wp.launch(project, 1, inputs=[native(f), col_type(v), out], device=device)
        data = out.numpy()
        for r in range(rows):
            weight = np.zeros_like(f)
            weight[r] = v
            last = np.zeros_like(f)
            last[r, -1] = 1
            grad = f[r, -1] * weight + (f[r] @ v) * last
            cross = np.outer(weight, last)
            np.testing.assert_allclose(data[r]["value"], (f[r] @ v) * f[r, -1])
            np.testing.assert_allclose(data[r]["grad"], grad.ravel())
            np.testing.assert_allclose(data[r]["hess"], cross + cross.T)

    return run


@wp.func
def rectangular_energy(x: Any, y: Any):
    a = Mat23(1.2, 0.2, 0.1, -0.5, 1.1, 0.5)
    b = wp.transpose(a)
    u = x * wp.vec2d(0.5, 0.8)
    v = y * wp.vec3d(-0.4, 0.9, 0.1)
    F = wp.outer(u, v) + a
    G = F
    G[-1, -2] = x * x
    G[0] = v
    k = wp.cw_div(wp.cw_mul(F, a), a)
    M = G * wp.transpose(F)
    N = wp.transpose(G) * F
    e = wp.trace(wp.inverse(M + wp.identity(n=2, dtype=wp.float64))) + wp.dot(wp.get_diag(N), v)
    e += wp.ddot(wp.diag(v) + wp.skew(v), N) + wp.dot(u * F, v) + wp.dot(k[-1], v)
    e += wp.ddot((a - F) / y, G) + wp.ddot(-(F * x), a) + wp.ddot(b * G, N) + wp.ddot(F * b, M)
    return e


@wp.func
def inverse_energy(x: Any, y: Any):
    f = x * wp.mat33d(2.0, -0.3, 0.7, 0.2, 1.6, 0.5, -0.5, 0.4, 1.1)
    f += y * y * wp.mat33d(0.3, 0.6, -0.5, -0.3, 0.7, 0.2, 0.5, 0.4, 0.6)
    return wp.determinant(f) + wp.trace(wp.inverse(f))


@wp.func
def svd2_energy(x: Any, y: Any):
    f = x * wp.mat22d(3.0, 0.4, 0.5, 1.1) + y * y * wp.mat22d(0.3, 1.0, -0.2, 0.4)
    u, s, v = wp.svd2(f)
    return u[0, 1] + s[0] + v[1, 0]


@wp.func
def svd3_energy(x: Any, y: Any):
    f = x * wp.mat33d(3.0, 0.2, -0.4, 0.1, 2.0, 0.6, 0.2, 0.1, 1.2)
    f += y * y * wp.mat33d(0.4, 0.6, 0.8, -0.1, 0.2, 0.3, 0.2, 0.1, 0.4)
    u, s, v = wp.svd3(f)
    return u[0, 1] + s[2] + v[1, 2]


@wp.func
def eigen_energy(x: Any, y: Any):
    f = x * wp.mat33d(1.0, 0.1, 0.2, 0.1, 2.0, 0.3, 0.2, 0.3, 3.0)
    f += y * y * wp.mat33d(0.1, 0.2, 0.5, 0.2, 0.3, 0.4, 0.5, 0.4, 0.6)
    q, d = wp.eig3(f)
    return q[0, 2] + d[1]


def check_hessian(energy):
    @wp.kernel(module="unique", enable_backward=False)
    def evaluate(
        x: wp.float64, y: wp.float64, h: wp.float64, actual: wp.array[J2.scalar], reference: wp.array[J1.scalar]
    ):
        a, b = J2.seed(x, y)
        actual[0] = energy(a, b)
        for k in range(5):
            u = x
            v = y
            if k == 1:
                u += h
            elif k == 2:
                u -= h
            elif k == 3:
                v += h
            elif k == 4:
                v -= h
            p, q = J1.seed(u, v)
            reference[k] = energy(p, q)

    def run(test, device):
        """Compare the second-order jet Hessian to finite differences of first-order gradients."""
        actual = wp.empty(1, J2.scalar, device=device)
        reference = wp.empty(5, J1.scalar, device=device)
        h = 1e-4
        wp.launch(evaluate, 1, inputs=[1.3, 0.7, h, actual, reference], device=device)
        got, ref = actual.numpy()[0], reference.numpy()
        np.testing.assert_allclose(got["value"], ref["value"][0], atol=1e-10)
        np.testing.assert_allclose(got["grad"], ref["grad"][0], atol=1e-9)
        fd = (ref["grad"][[1, 3]] - ref["grad"][[2, 4]]) / (2 * h)
        np.testing.assert_allclose(got["hess"], fd, rtol=5e-4, atol=2e-6)

    return run


@wp.kernel(module="unique", enable_backward=False)
def polar_kernel(x: wp.float64, out: wp.array[J2.scalar]):
    t = J2.variable(x, 0)
    a = wp.identity(n=2, dtype=wp.float64) + t * wp.mat22d(0.0, -1.0, 1.0, 0.0)
    u, s, v = wp.svd2(a)
    polar = u * wp.transpose(v)
    out[0] = polar[0, 0]
    out[1] = s[0]


def test_repeated_svd2(test, device):
    """Differentiate a polar factor and singular value twice at a repeated singular value.

    Near t=0 the polar diagonal is 1/sqrt(1+t²) and both singular values are sqrt(1+t²).
    """
    out = wp.empty(2, J2.scalar, device=device)
    wp.launch(polar_kernel, 1, inputs=[0.0, out], device=device)
    np.testing.assert_allclose(out.numpy()["hess"][:, 0, 0], [-1.0, 1.0], atol=1e-12)


JH = wp.JetSpace2(1, dtype=wp.float16)


@wp.kernel(module="unique", enable_backward=False)
def half_svd_kernel(x: wp.float16, out: wp.array[JH.scalar]):
    t = JH.variable(x, 0)
    a = t * t * wp.mat33h(300.0, 0.0, 0.0, 0.0, 200.0, 0.0, 0.0, 0.0, 100.0)
    u, s, v = wp.svd3(a)
    out[0] = s[0] + u[0, 1] + v[0, 2]


def test_half_svd3(test, device):
    """Square a large singular value in the wider compute type."""
    out = wp.empty(1, JH.scalar, device=device)
    wp.launch(half_svd_kernel, 1, inputs=[1.0, out], device=device)
    np.testing.assert_allclose(out.numpy()["hess"][0, 0, 0], 600.0, rtol=2e-3)


JH1 = wp.JetSpace(1, dtype=wp.float16)


@wp.kernel(module="unique", enable_backward=False)
def half_svd2_kernel(x: wp.float16, first: wp.array[JH1.scalar], second: wp.array[JH.scalar]):
    scale = wp.mat22h(20000.0, 0.0, 0.0, 14000.0)
    turn = wp.mat22h(0.0, -14000.0, 20000.0, 0.0)
    u1, _s1, v1 = wp.svd2(scale + JH1.variable(x, 0) * turn)
    first[0] = u1[0, 1]
    first[1] = v1[0, 1]
    u2, s2, v2 = wp.svd2(scale + JH.variable(x, 0) * turn)
    second[0] = u2[0, 1]
    second[1] = v2[0, 1]
    second[2] = s2[0]


def test_half_svd2(test, device):
    """Turn singular values whose sum leaves the float16 range.

    The matrix is (I + x K) diag(20000, 14000) for a quarter turn K. Its left factor is the rotation
    by atan(x), its right factor is the identity, and its singular values scale by sqrt(1 + x²).
    """
    first = wp.empty(2, JH1.scalar, device=device)
    second = wp.empty(3, JH.scalar, device=device)
    wp.launch(half_svd2_kernel, 1, inputs=[0.0, first, second], device=device)
    np.testing.assert_allclose(first.numpy()["grad"][:, 0], [-1.0, 0.0], atol=1e-3)
    np.testing.assert_allclose(second.numpy()["grad"][:, 0], [-1.0, 0.0, 0.0], atol=1e-3)
    np.testing.assert_allclose(second.numpy()["hess"][2, 0, 0], 20000.0, rtol=2e-3)


@wp.kernel(module="unique", enable_backward=False)
def half_eig3_large_gap_kernel(x: wp.float16, first: wp.array[JH1.scalar], second: wp.array[JH.scalar]):
    a = wp.mat33h(40000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -40000.0)
    da = wp.mat33h(0.0, 0.0, 20000.0, 0.0, 0.0, 0.0, 20000.0, 0.0, 0.0)
    q1, _d1 = wp.eig3(a + JH1.variable(x, 0) * da)
    q2, _d2 = wp.eig3(a + JH.variable(x, 0) * da)
    first[0] = q1[0, 2]
    second[0] = q2[0, 2]
    second[1] = q2[0, 0]


def test_half_eig3_large_gap(test, device):
    """Keep the eigenvector derivatives when the eigenvalue gap overflows float16.

    The eigenvalues 40000 and -40000 are representable but their gap, 80000, is not. With
    A = diag(40000, 0, -40000) + x dA, where dA couples entries 0 and 2 with 20000, the first-order
    perturbation gives dQ[0, 2] = -0.25 and, for the second derivative, d²Q[0, 0] = -0.0625.
    """
    first = wp.empty(1, JH1.scalar, device=device)
    second = wp.empty(2, JH.scalar, device=device)
    wp.launch(half_eig3_large_gap_kernel, 1, inputs=[0.0, first, second], device=device)
    np.testing.assert_allclose(first.numpy()["grad"][0, 0], -0.25, rtol=2e-3)
    np.testing.assert_allclose(second.numpy()["grad"][0, 0], -0.25, rtol=2e-3)
    np.testing.assert_allclose(second.numpy()["hess"][1, 0, 0], -0.0625, rtol=2e-3)


SMALL_GAP_DIAGONAL = [1.3e-4, 1.2e-4, 1.1e-4]
SMALL_GAP_COUPLING = 1.0e-4
JD = wp.JetSpace2(1, dtype=wp.float64)
JD1 = wp.JetSpace(1, dtype=wp.float64)


@wp.kernel(module="unique", enable_backward=False)
def small_gap_eig3_kernel(
    a: wp.mat33d,
    da: wp.mat33d,
    first: wp.array[JD1.scalar],
    second: wp.array[JD.scalar],
    half_first: wp.array[JH1.scalar],
    half_second: wp.array[JH.scalar],
):
    zero = wp.float64(0.0)
    q1, _d1 = wp.eig3(wp.mat33d(a) + JD1.variable(zero, 0) * da)
    q2, _d2 = wp.eig3(wp.mat33d(a) + JD.variable(zero, 0) * da)
    first[0] = q1[0, 1]
    second[0] = q2[0, 1]
    second[1] = q2[0, 0]
    zh = wp.float16(0.0)
    ah = wp.mat33h(a)
    dah = wp.mat33h(da)
    h1, _e1 = wp.eig3(ah + JH1.variable(zh, 0) * dah)
    h2, _e2 = wp.eig3(ah + JH.variable(zh, 0) * dah)
    half_first[0] = h1[0, 1]
    half_second[0] = h2[0, 1]
    half_second[1] = h2[0, 0]


def test_half_eig3_small_gap(test, device):
    """Keep the eigenvector derivatives finite when the reciprocal of a small gap overflows float16.

    The gap between the first two eigenvalues is about 1e-5, so its float16 reciprocal is above the float16
    maximum although the derivative, about -10, is not. Compare with float64 on the float16-rounded matrix.
    q[0, 1] has a zero second derivative at this input, so also check q[0, 0], whose second derivative
    is about -(coupling / gap) ** 2, near -100.
    """
    a = np.diag(SMALL_GAP_DIAGONAL).astype(np.float16).astype(np.float64)
    da = np.zeros((3, 3))
    da[0, 1] = da[1, 0] = SMALL_GAP_COUPLING
    da = da.astype(np.float16).astype(np.float64)
    first = wp.empty(1, JD1.scalar, device=device)
    second = wp.empty(2, JD.scalar, device=device)
    half_first = wp.empty(1, JH1.scalar, device=device)
    half_second = wp.empty(2, JH.scalar, device=device)
    wp.launch(
        small_gap_eig3_kernel,
        1,
        inputs=[wp.mat33d(a), wp.mat33d(da), first, second, half_first, half_second],
        device=device,
    )
    want_grad = first.numpy()["grad"][0, 0]
    want_hess = second.numpy()["hess"][:, 0, 0]
    got_grad = (half_first.numpy()["grad"][0, 0], half_second.numpy()["grad"][0, 0])
    got_hess = half_second.numpy()["hess"][:, 0, 0]
    test.assertTrue(np.all(np.isfinite([*got_grad, *got_hess])), f"grad {got_grad}, hess {got_hess}")
    np.testing.assert_allclose(got_grad, [want_grad, want_grad], rtol=2e-2)
    np.testing.assert_allclose(got_hess, want_hess, rtol=5e-2)
    test.assertLess(want_hess[1], -1.0, f"q[0, 0] Hessian should be nonzero: {want_hess}")


class TestJetMatrix(unittest.TestCase):
    pass


devices = get_test_devices()
add_function_test(TestJetMatrix, "test_repeated_svd2", test_repeated_svd2, devices=devices)
add_function_test(TestJetMatrix, "test_half_svd3", test_half_svd3, devices=devices)
add_function_test(TestJetMatrix, "test_half_svd2", test_half_svd2, devices=devices)
add_function_test(TestJetMatrix, "test_half_eig3_large_gap", test_half_eig3_large_gap, devices=devices)
add_function_test(TestJetMatrix, "test_half_eig3_small_gap", test_half_eig3_small_gap, devices=devices)
add_function_test(TestJetMatrix, "test_triangle", test_triangle, devices=devices)
add_function_test(TestJetMatrix, "test_elasticity", test_elasticity, devices=devices)
for native, rows, cols in ((Mat23, 2, 3), (Mat32, 3, 2)):
    add_function_test(
        TestJetMatrix, f"test_mat{rows}{cols}_slot", check_rectangular_slot(native, rows, cols), devices=devices
    )
for energy in (rectangular_energy, inverse_energy, svd2_energy, svd3_energy, eigen_energy):
    add_function_test(TestJetMatrix, f"test_{energy.__name__}", check_hessian(energy), devices=devices)


if __name__ == "__main__":
    wp.init()
    unittest.main(verbosity=2)
