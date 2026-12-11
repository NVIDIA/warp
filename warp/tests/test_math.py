# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest
from typing import Any, NamedTuple

import numpy as np

import warp as wp
from warp.tests.unittest_utils import add_function_test, assert_np_equal, get_test_devices, run_test_in_subprocess

TAIT_BRYAN_SEQUENCES = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)


class ScalarFloatValues(NamedTuple):
    degrees: wp.float32 = None
    radians: wp.float32 = None


@wp.kernel
def scalar_float_kernel(
    i: int,
    x: wp.array[wp.float32],
    out: wp.array[wp.float32],
):
    if i == 0:
        out[0] = wp.degrees(x[0])
    elif i == 1:
        out[0] = wp.radians(x[0])


@wp.kernel
def power_of_two_pow_kernel(exponent: int, out_f32: wp.array[wp.float32], out_f64: wp.array[wp.float64]):
    out_f32[0] = wp.float32(0.5) ** wp.float32(exponent)
    out_f32[1] = wp.float32(2.0) ** wp.float32(exponent)
    out_f64[0] = wp.float64(0.5) ** wp.float64(exponent)
    out_f64[1] = wp.float64(2.0) ** wp.float64(exponent)


def test_scalar_math(test, device):
    float_values = ScalarFloatValues(degrees=(0.123,), radians=(123.0,))
    float_results_expected = ScalarFloatValues(degrees=7.047381, radians=2.146755)
    adj_float_results_expected = ScalarFloatValues(degrees=57.29578, radians=0.017453)
    for i, values in enumerate(float_values):
        x = wp.array([values[0]], dtype=wp.float32, requires_grad=True, device=device)
        out = wp.array([0.0], dtype=wp.float32, requires_grad=True, device=device)

        tape = wp.Tape()
        with tape:
            wp.launch(scalar_float_kernel, dim=1, inputs=[i, x, out], device=device)

        assert_np_equal(out.numpy(), np.array([float_results_expected[i]]), tol=1e-6)

        tape.backward(out)

        assert_np_equal(tape.gradients[x].numpy(), np.array([adj_float_results_expected[i]]), tol=1e-6)


@wp.kernel
def atan2_grad_kernel(x: wp.array[Any], y: wp.array[Any], out: wp.array[Any]):
    i = wp.tid()
    out[i] = wp.atan2(y[i], x[i])


for _dtype in (wp.float16, wp.float32, wp.float64):
    wp.overload(atan2_grad_kernel, [wp.array[_dtype], wp.array[_dtype], wp.array[_dtype]])


def test_atan2_grad(test, device):
    # Include all quadrants and squared magnitudes outside the half exponent range.
    x_values = [1, 128, 256, 512, -512, 512, -512, 512, 2**-14, 2**-14]
    y_values = [1, 128, 256, 512, 512, -512, -512, 256, 2**-14, 2**-13]
    seeds = np.array([1, 2, -0.5, 1.5, 1, -2, 0.5, 1, 1, -0.5])
    for dtype, angle_rtol in ((wp.float16, 2e-3), (wp.float32, 1e-6), (wp.float64, 1e-14)):
        for initial in (0.0, 0.25):
            with test.subTest(dtype=dtype, initial=initial):
                x = wp.array(x_values, dtype=dtype, device=device, requires_grad=True)
                y = wp.array(y_values, dtype=dtype, device=device, requires_grad=True)
                out = wp.empty(len(x_values), dtype=dtype, device=device, requires_grad=True)
                with wp.Tape() as tape:
                    wp.launch(atan2_grad_kernel, dim=len(x_values), inputs=[x, y], outputs=[out], device=device)
                x.grad.fill_(initial)
                y.grad.fill_(initial)
                tape.backward(grads={out: wp.array(seeds, dtype=dtype, device=device)})

                # Evaluate the reference before rounding contributions to gradient storage.
                x_ref = np.array(x_values, dtype=np.float64)
                y_ref = np.array(y_values, dtype=np.float64)
                denominator = x_ref**2 + y_ref**2
                storage = x.numpy().dtype
                dx = (-y_ref / denominator * seeds).astype(storage)
                dy = (x_ref / denominator * seeds).astype(storage)
                # A relative tolerance on the total can mask a representable increment.
                np.testing.assert_array_equal(x.grad.numpy(), (dx + initial).astype(storage))
                np.testing.assert_array_equal(y.grad.numpy(), (dy + initial).astype(storage))
                np.testing.assert_allclose(out.numpy(), np.arctan2(y_ref, x_ref), rtol=angle_rtol, atol=0)


@wp.kernel
def atan_grad_kernel(x: wp.array[Any], out: wp.array[Any]):
    i = wp.tid()
    out[i] = wp.atan(x[i])


for _dtype in (wp.float16, wp.float32, wp.float64):
    wp.overload(atan_grad_kernel, [wp.array[_dtype], wp.array[_dtype]])


def test_atan_grad(test, device):
    """Keep wp.atan() gradients representable where squaring the input leaves the float16 range."""
    x_values = [1, 128, 256, -512, 1000, 2**-14]
    seeds = np.array([1, 2, -0.5, 1.5, 1, -2])
    for dtype in (wp.float16, wp.float32, wp.float64):
        with test.subTest(dtype=dtype):
            x = wp.array(x_values, dtype=dtype, device=device, requires_grad=True)
            out = wp.empty(len(x_values), dtype=dtype, device=device, requires_grad=True)
            with wp.Tape() as tape:
                wp.launch(atan_grad_kernel, dim=len(x_values), inputs=[x], outputs=[out], device=device)
            tape.backward(grads={out: wp.array(seeds, dtype=dtype, device=device)})

            x_ref = np.array(x_values, dtype=np.float64)
            expected = (seeds / (1.0 + x_ref**2)).astype(x.numpy().dtype)
            np.testing.assert_allclose(x.grad.numpy(), expected, rtol=1e-6, atol=0)


@wp.kernel
def half_norms_kernel(
    v: wp.array[wp.vec3h],
    q: wp.array[wp.quath],
    lengths: wp.array[wp.float16],
    units: wp.array[wp.vec3h],
    quat_lengths: wp.array[wp.float16],
    quat_units: wp.array[wp.quath],
):
    i = wp.tid()
    lengths[i] = wp.length(v[i])
    units[i] = wp.normalize(v[i])
    quat_lengths[i] = wp.length(q[i])
    quat_units[i] = wp.normalize(q[i])


def test_half_norms_outside_squared_range(test, device):
    """Compute float16 lengths, unit vectors, and their gradients where squaring a component overflows or underflows."""
    # Components of 300 square past the float16 maximum, and components of 2e-4 square below its smallest subnormal.
    values = np.array([[300.0, 400.0, 0.0, 0.0], [2.0e-4, 0.0, 0.0, 0.0], [3.0e-4, -4.0e-4, 0.0, 0.0]])
    values = values.astype(np.float16).astype(np.float64)
    n = len(values)

    v = wp.array(values[:, :3], dtype=wp.vec3h, device=device, requires_grad=True)
    q = wp.array(values, dtype=wp.quath, device=device, requires_grad=True)
    lengths = wp.zeros(n, dtype=wp.float16, device=device, requires_grad=True)
    units = wp.zeros(n, dtype=wp.vec3h, device=device, requires_grad=True)
    quat_lengths = wp.zeros(n, dtype=wp.float16, device=device, requires_grad=True)
    quat_units = wp.zeros(n, dtype=wp.quath, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(
            half_norms_kernel,
            dim=n,
            inputs=[v, q],
            outputs=[lengths, units, quat_lengths, quat_units],
            device=device,
        )

    norm = np.linalg.norm(values, axis=1)
    unit = values / norm[:, None]
    # float16 rounds each result once more after the float32 computation.
    np.testing.assert_allclose(lengths.numpy(), norm, rtol=1e-3)
    np.testing.assert_allclose(quat_lengths.numpy(), norm, rtol=1e-3)
    np.testing.assert_allclose(units.numpy(), unit[:, :3], rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(quat_units.numpy(), unit, rtol=1e-3, atol=1e-3)

    # The gradient of a length is the unit vector.
    tape.backward(grads={lengths: wp.ones(n, dtype=wp.float16, device=device)})
    np.testing.assert_allclose(v.grad.numpy(), unit[:, :3], rtol=1e-3, atol=1e-3)
    tape.zero()
    tape.backward(grads={quat_lengths: wp.ones(n, dtype=wp.float16, device=device)})
    np.testing.assert_allclose(q.grad.numpy(), unit, rtol=1e-3, atol=1e-3)

    # The gradient of a unit vector along a direction e is (e - u (u . e)) / length.
    seed = np.zeros((n, 4))
    seed[:, 1] = 1.0
    expected = (seed - unit * unit[:, 1:2]) / norm[:, None]
    tape.zero()
    tape.backward(grads={units: wp.array(seed[:, :3], dtype=wp.vec3h, device=device)})
    np.testing.assert_allclose(v.grad.numpy(), expected[:, :3], rtol=2e-3, atol=1e-6)
    tape.zero()
    tape.backward(grads={quat_units: wp.array(seed, dtype=wp.quath, device=device)})
    np.testing.assert_allclose(q.grad.numpy(), expected, rtol=2e-3, atol=1e-6)


@wp.kernel
def half_norm_limits_kernel(
    v: wp.array[wp.vec3h], q: wp.array[wp.quath], units: wp.array[wp.vec3h], lengths: wp.array[wp.float16]
):
    units[0] = wp.normalize(v[0])
    lengths[0] = wp.length(q[0])


def test_half_norm_gradients_at_range_limits(test, device):
    """Keep float16 normalize() gradients for vectors longer than the float16 maximum, and quaternion length() gradients for tiny lengths."""
    v = wp.array([[60000.0, 60000.0, 0.0]], dtype=wp.vec3h, device=device, requires_grad=True)
    q = wp.array([[2.0**-16, 0.0, 0.0, 0.0]], dtype=wp.quath, device=device, requires_grad=True)
    units = wp.zeros(1, dtype=wp.vec3h, device=device, requires_grad=True)
    lengths = wp.zeros(1, dtype=wp.float16, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(half_norm_limits_kernel, dim=1, inputs=[v, q], outputs=[units, lengths], device=device)
    tape.backward(
        grads={
            units: wp.array([[1.0, 0.0, 0.0]], dtype=wp.vec3h, device=device),
            lengths: wp.ones(1, dtype=wp.float16, device=device),
        }
    )

    # The gradient of the first component of the unit vector is (e_0 - u_0 u) / length, a float16 subnormal here.
    values = np.array([60000.0, 60000.0, 0.0])
    length = np.linalg.norm(values)
    unit = values / length
    expected = (np.eye(3)[0] - unit[0] * unit) / length
    np.testing.assert_allclose(v.grad.numpy()[0], expected, rtol=2e-2, atol=1e-7)
    # The gradient of a quaternion's length is its unit quaternion.
    np.testing.assert_allclose(q.grad.numpy()[0], [1.0, 0.0, 0.0, 0.0], rtol=1e-3)


@wp.kernel
def half_normalize_kernel(v: wp.array[wp.vec3h], units: wp.array[wp.vec3h]):
    units[0] = wp.normalize(v[0])


def test_half_normalize_gradient_of_parallel_seed(test, device):
    """Return a zero float16 normalize() gradient for an adjoint seed parallel to the input."""
    # The rounded float16 unit vector is not exactly unit length; the projection must not use it.
    v = wp.array([[2.0**-10, 2.0**-10, 0.0]], dtype=wp.vec3h, device=device, requires_grad=True)
    units = wp.zeros(1, dtype=wp.vec3h, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(half_normalize_kernel, dim=1, inputs=[v], outputs=[units], device=device)
    tape.backward(grads={units: wp.array([[1.0, 1.0, 0.0]], dtype=wp.vec3h, device=device)})
    np.testing.assert_allclose(v.grad.numpy()[0], np.zeros(3), atol=1e-3)


@wp.kernel(module="unique", module_options={"mode": "debug"})
def empty_slice_norms_kernel(
    v: wp.array[wp.vec3], h: wp.array[wp.vec3h], lengths: wp.array[float], sizes: wp.array[int]
):
    # Debug mode checks vector indices, so reading past the end of an empty slice fails.
    lengths[0] = wp.length(v[0][3:]) + wp.length(v[0])
    lengths[1] = float(wp.length(h[0][3:])) + float(wp.length(h[0]))
    sizes[0] = len(wp.normalize(v[0][3:]))
    sizes[1] = len(wp.normalize(h[0][3:]))


def test_norms_of_empty_slices(test, device):
    """Return zero lengths and empty unit vectors for empty vector slices, and propagate their gradients."""
    # A debug-mode CUDA kernel can corrupt release kernels compiled later in the same process.
    if wp.get_device(device).is_cuda and run_test_in_subprocess(test):
        return

    v = wp.array([[3.0, 4.0, 0.0]], dtype=wp.vec3, device=device, requires_grad=True)
    h = wp.array([[3.0, 4.0, 0.0]], dtype=wp.vec3h, device=device, requires_grad=True)
    lengths = wp.zeros(2, dtype=float, device=device, requires_grad=True)
    sizes = wp.zeros(2, dtype=int, device=device)
    with wp.Tape() as tape:
        wp.launch(empty_slice_norms_kernel, dim=1, inputs=[v, h], outputs=[lengths, sizes], device=device)
    tape.backward(grads={lengths: wp.ones(2, dtype=float, device=device)})

    # The empty slices add nothing, so the results are those of the full vectors.
    np.testing.assert_allclose(lengths.numpy(), [5.0, 5.0], rtol=1e-6)
    np.testing.assert_array_equal(sizes.numpy(), [0, 0])
    np.testing.assert_allclose(v.grad.numpy()[0], [0.6, 0.8, 0.0], rtol=1e-6)
    np.testing.assert_allclose(h.grad.numpy()[0], [0.6, 0.8, 0.0], rtol=1e-3)


@wp.kernel
def erf_kernel(x: wp.array[Any], out: wp.array[Any]):
    i = wp.tid()

    if i == 0:
        out[i] = wp.erf(x[i])
    elif i == 1:
        out[i] = wp.erfc(x[i])
    elif i == 2:
        out[i] = wp.erfinv(x[i])
    elif i == 3:
        out[i] = wp.erfcinv(x[i])


def test_erf_math(test, device):
    for type, tol in ((wp.float16, 1e-3), (wp.float32, 1e-6), (wp.float64, 1e-6)):
        x = wp.full(4, value=0.123, dtype=type, requires_grad=True, device=device)
        out = wp.zeros(4, dtype=type, requires_grad=True, device=device)

        with wp.Tape() as tape:
            wp.launch(erf_kernel, dim=4, inputs=[x], outputs=[out], device=device)

        out.grad = wp.ones_like(out)

        tape.backward()

        out_true = np.array([0.13809388, 0.86190612, 0.10944129, 1.09057285])
        adj_x_true = np.array([1.11143641, -1.11143641, 0.89690544, -2.91120449])

        assert_np_equal(out.numpy(), out_true, tol=tol)
        assert_np_equal(adj_x_true, x.grad.numpy(), tol=tol)


@wp.kernel
def erfcinv_kernel(x: wp.array[Any], out: wp.array[Any]):
    """Compute ``wp.erfcinv()`` of each element of ``x``."""
    i = wp.tid()
    out[i] = wp.erfcinv(x[i])


# Declare the overloads up front: adding one on first launch changes the module hash and recompiles the module.
wp.overload(erfcinv_kernel, [wp.array[wp.float32], wp.array[wp.float32]])
wp.overload(erfcinv_kernel, [wp.array[wp.float64], wp.array[wp.float64]])


def eval_scalar_kernel(kernel, x, dtype, device):
    """Launch ``kernel`` on a single ``x`` of type ``dtype`` and return its output as a Python float."""
    x_arr = wp.array([x], dtype=dtype, device=device)
    out = wp.empty(1, dtype=dtype, device=device)
    wp.launch(kernel, dim=1, inputs=[x_arr], outputs=[out], device=device)
    return float(out.numpy()[0])


def test_erfcinv_extreme_args(test, device):
    """Verify ``wp.erfcinv()`` values, special cases, and gradient for extreme arguments."""
    # Expected values are erfinv(1 - x) evaluated with mpmath at 400 digits.
    for dtype, rtol in ((wp.float32, 1e-6), (wp.float64, 1e-14)):
        with test.subTest(dtype=dtype):
            np.testing.assert_allclose(
                eval_scalar_kernel(erfcinv_kernel, 2.0**-70, dtype, device), 6.7840095508807463302, rtol=rtol
            )
            # Smallest float32 subnormal.
            np.testing.assert_allclose(
                eval_scalar_kernel(erfcinv_kernel, 2.0**-149, dtype, device), 10.019834265884623368, rtol=rtol
            )

            test.assertEqual(eval_scalar_kernel(erfcinv_kernel, 0.0, dtype, device), np.inf)
            test.assertEqual(eval_scalar_kernel(erfcinv_kernel, 2.0, dtype, device), -np.inf)
            test.assertEqual(eval_scalar_kernel(erfcinv_kernel, 1.0, dtype, device), 0.0)
            test.assertFalse(np.signbit(eval_scalar_kernel(erfcinv_kernel, 1.0, dtype, device)))

            test.assertTrue(np.isnan(eval_scalar_kernel(erfcinv_kernel, -0.5, dtype, device)))
            test.assertTrue(np.isnan(eval_scalar_kernel(erfcinv_kernel, 2.5, dtype, device)))
            test.assertTrue(np.isnan(eval_scalar_kernel(erfcinv_kernel, np.nan, dtype, device)))

    # Check float64 accuracy for small and boundary arguments.
    np.testing.assert_allclose(
        eval_scalar_kernel(erfcinv_kernel, 2.0**-34 * (1.0 + 2.0**-20), wp.float64, device),
        4.6303255742992010406,
        rtol=1e-14,
    )
    # Smallest normal.
    np.testing.assert_allclose(
        eval_scalar_kernel(erfcinv_kernel, 2.0**-1022, wp.float64, device), 26.543258454250981382, rtol=1e-14
    )
    # Smallest subnormal, where x / 2 underflows to zero.
    np.testing.assert_allclose(
        eval_scalar_kernel(erfcinv_kernel, 2.0**-1074, wp.float64, device), 27.213293210812948815, rtol=1e-14
    )
    np.testing.assert_allclose(
        eval_scalar_kernel(erfcinv_kernel, 2.0 - 2.0**-40, wp.float64, device), -5.0512540852493899671, rtol=1e-14
    )

    # d/dx erfcinv(x) = -sqrt(pi)/2 * exp(erfcinv(x)^2)
    x = wp.array([2.0**-70], dtype=wp.float64, requires_grad=True, device=device)
    out = wp.empty(1, dtype=wp.float64, requires_grad=True, device=device)
    with wp.Tape() as tape:
        wp.launch(erfcinv_kernel, dim=1, inputs=[x], outputs=[out], device=device)
    tape.backward(grads={out: wp.ones(1, dtype=wp.float64, device=device)})
    np.testing.assert_allclose(x.grad.numpy()[0], -8.6096750946883536401e19, rtol=1e-12)


@wp.kernel
def erfinv_kernel(x: wp.array[Any], out: wp.array[Any]):
    """Compute ``wp.erfinv()`` of each element of ``x``."""
    i = wp.tid()
    out[i] = wp.erfinv(x[i])


# Declare the overloads up front: adding one on first launch changes the module hash and recompiles the module.
wp.overload(erfinv_kernel, [wp.array[wp.float32], wp.array[wp.float32]])
wp.overload(erfinv_kernel, [wp.array[wp.float64], wp.array[wp.float64]])


def test_erfinv_extreme_args(test, device):
    """Verify ``wp.erfinv()`` values, special cases, and gradient for extreme arguments."""
    # Expected values are erfinv(z) evaluated with mpmath at 400 digits.
    for dtype, rtol in ((wp.float32, 1e-6), (wp.float64, 1e-14)):
        with test.subTest(dtype=dtype):
            np.testing.assert_allclose(
                eval_scalar_kernel(erfinv_kernel, 2.0**-70, dtype, device), 7.5066340460236673721e-22, rtol=rtol
            )
            np.testing.assert_allclose(
                eval_scalar_kernel(erfinv_kernel, -(2.0**-70), dtype, device), -7.5066340460236673721e-22, rtol=rtol
            )

            test.assertEqual(eval_scalar_kernel(erfinv_kernel, -0.0, dtype, device), 0.0)
            test.assertTrue(np.signbit(eval_scalar_kernel(erfinv_kernel, -0.0, dtype, device)))
            test.assertEqual(eval_scalar_kernel(erfinv_kernel, 1.0, dtype, device), np.inf)
            test.assertEqual(eval_scalar_kernel(erfinv_kernel, -1.0, dtype, device), -np.inf)

            test.assertTrue(np.isnan(eval_scalar_kernel(erfinv_kernel, 1.5, dtype, device)))
            test.assertTrue(np.isnan(eval_scalar_kernel(erfinv_kernel, np.nan, dtype, device)))

    # Check float64 accuracy for small and boundary arguments.
    np.testing.assert_allclose(
        eval_scalar_kernel(erfinv_kernel, 2.0**-34 * (1.0 + 2.0**-20), wp.float64, device),
        5.1585245564615780349e-11,
        rtol=1e-14,
    )
    # Smallest subnormal; erfinv(z) = 4.3785e-324 rounds back to it.
    test.assertEqual(eval_scalar_kernel(erfinv_kernel, 2.0**-1074, wp.float64, device), 2.0**-1074)
    np.testing.assert_allclose(
        eval_scalar_kernel(erfinv_kernel, 1.0 - 3.0 * 2.0**-53, wp.float64, device), 5.7704918535533328705, rtol=1e-14
    )
    np.testing.assert_allclose(
        eval_scalar_kernel(erfinv_kernel, -(1.0 - 3.0 * 2.0**-53), wp.float64, device),
        -5.7704918535533328705,
        rtol=1e-14,
    )

    # d/dz erfinv(z) = sqrt(pi)/2 * exp(erfinv(z)^2)
    x = wp.array([2.0**-70], dtype=wp.float64, requires_grad=True, device=device)
    out = wp.empty(1, dtype=wp.float64, requires_grad=True, device=device)
    with wp.Tape() as tape:
        wp.launch(erfinv_kernel, dim=1, inputs=[x], outputs=[out], device=device)
    tape.backward(grads={out: wp.ones(1, dtype=wp.float64, device=device)})
    np.testing.assert_allclose(x.grad.numpy()[0], 0.88622692545275801365, rtol=1e-14)


@wp.kernel
def erfc_erfcinv_kernel(x: wp.array[wp.float64], out: wp.array[wp.float64]):
    """Compute ``wp.erfc(wp.erfcinv(x))`` for each element of ``x``."""
    i = wp.tid()
    out[i] = wp.erfc(wp.erfcinv(x[i]))


def test_erfcinv_erfc_roundtrip(test, device):
    """Verify that ``wp.erfc()`` inverts ``wp.erfcinv()`` from tiny arguments up to nearly 2."""
    x_np = np.concatenate((np.geomspace(1e-300, 1.0, 200), np.linspace(1.0, 2.0 - 1e-12, 50)))
    x = wp.array(x_np, dtype=wp.float64, device=device)
    out = wp.empty_like(x)
    wp.launch(erfc_erfcinv_kernel, dim=len(x_np), inputs=[x], outputs=[out], device=device)

    # erfc() amplifies a relative error in erfcinv(x) by about 2 * erfcinv(x)^2, at most ~1400 here.
    np.testing.assert_allclose(out.numpy(), x_np, rtol=1e-12)


@wp.kernel
def test_vec_norm_kernel(vs: wp.array[Any], out: wp.array2d[float]):
    tid = wp.tid()
    out[tid, 0] = wp.norm_l1(vs[tid])
    out[tid, 1] = wp.norm_l2(vs[tid])
    out[tid, 2] = wp.norm_huber(vs[tid])
    out[tid, 3] = wp.norm_pseudo_huber(vs[tid])


def test_vec_norm(test, device):
    # ground-truth implementations from SciPy
    def huber(delta, x):
        if x <= delta:
            return 0.5 * x**2
        else:
            return delta * (x - 0.5 * delta)

    def pseudo_huber(delta, x):
        return delta**2 * (np.sqrt(1 + (x / delta) ** 2) - 1)

    v0 = wp.vec3(-2.0, -1.0, -3.0)
    v1 = wp.vec3(2.0, 1.0, 3.0)
    v2 = wp.vec3(0.0, 0.0, 0.0)

    xs = wp.array([v0, v1, v2], dtype=wp.vec3, requires_grad=True, device=device)
    out = wp.empty((len(xs), 4), dtype=wp.float32, requires_grad=True, device=device)

    wp.launch(test_vec_norm_kernel, dim=len(xs), inputs=[xs], outputs=[out], device=device)

    for i, x in enumerate([v0, v1, v2]):
        assert_np_equal(
            out.numpy()[i],
            np.array(
                [
                    np.linalg.norm(x, ord=1),
                    np.linalg.norm(x, ord=2),
                    huber(1.0, wp.length(x)),
                    # note SciPy defines the Pseudo-Huber loss slightly differently
                    pseudo_huber(1.0, wp.length(x)) + 1.0,
                ]
            ),
            tol=1e-6,
        )


@wp.kernel
def test_vec_norm_dtype_kernel(vs: wp.array[Any], delta: wp.array[Any], out: wp.array2d[Any]):
    tid = wp.tid()
    v = vs[tid]
    delta_value = delta[0]
    out[tid, 0] = wp.norm_l1(v)
    out[tid, 1] = wp.norm_l2(v)
    out[tid, 2] = wp.norm_huber(v, delta_value)
    out[tid, 3] = wp.norm_pseudo_huber(v, delta_value)
    normalized = wp.smooth_normalize(v, delta_value)
    out[tid, 4] = normalized[0]
    out[tid, 5] = normalized[1]
    out[tid, 6] = normalized[2]


wp.overload(
    test_vec_norm_dtype_kernel,
    [wp.array[wp.vec3h], wp.array[wp.float16], wp.array2d[wp.float16]],
)
wp.overload(
    test_vec_norm_dtype_kernel,
    [wp.array[wp.vec3f], wp.array[wp.float32], wp.array2d[wp.float32]],
)
wp.overload(
    test_vec_norm_dtype_kernel,
    [wp.array[wp.vec3d], wp.array[wp.float64], wp.array2d[wp.float64]],
)


def test_vec_norm_dtypes(test, device):
    vectors = [
        (-2.0, -1.0, -3.0),
        (2.0, 1.0, 3.0),
        (0.1, 0.2, 0.2),
        (0.0, 0.0, 0.0),
    ]
    for scalar_dtype, np_dtype, tol in (
        (wp.float16, np.float16, 2e-3),
        (wp.float32, np.float32, 1e-6),
        (wp.float64, np.float64, 1e-12),
    ):
        vector_dtype = wp.types.vector(3, scalar_dtype)
        xs = wp.array(np.asarray(vectors, dtype=np_dtype), dtype=vector_dtype, device=device)
        out = wp.empty((len(vectors), 7), dtype=scalar_dtype, device=device)
        delta = wp.array([0.5], dtype=scalar_dtype, device=device)

        wp.launch(test_vec_norm_dtype_kernel, dim=len(vectors), inputs=[xs, delta], outputs=[out], device=device)

        for i, vector in enumerate(vectors):
            v = np.asarray(vector, dtype=np.float64)
            length = np.linalg.norm(v)
            huber = 0.5 * length**2 if length <= 0.5 else 0.5 * (length - 0.25)
            pseudo_huber = np.sqrt(0.25 + length**2)
            normalized = v if length == 0.0 else v / pseudo_huber
            expected = np.concatenate(
                (
                    np.array([np.linalg.norm(v, ord=1), length, huber, pseudo_huber]),
                    normalized,
                )
            )
            actual = out.numpy()[i]
            if actual.dtype == np.uint16:
                actual = actual.view(np.float16)
            np.testing.assert_allclose(actual.astype(np.float64), expected, rtol=tol, atol=tol)

    xs = wp.array(np.asarray([[4.0, 0.0, 0.0]], dtype=np.float16), dtype=wp.vec3h, device=device)
    delta = wp.array([0.01], dtype=wp.float16, device=device)
    out = wp.empty((1, 7), dtype=wp.float16, device=device)
    wp.launch(
        test_vec_norm_dtype_kernel,
        dim=1,
        inputs=[xs, delta],
        outputs=[out],
        device=device,
    )
    normalized = out.numpy()[0, 4:].view(np.float16)
    np.testing.assert_allclose(float(np.linalg.norm(normalized)), 1.0, rtol=2e-3, atol=2e-3)

    # Large thresholds must not overflow float16 when adding delta squared to the squared norm.
    for vector, delta_value in (((200.0, 0.0, 0.0), 200.0), ((200.0, 0.0, 0.0), 256.0)):
        xs = wp.array(np.asarray([vector], dtype=np.float16), dtype=wp.vec3h, device=device)
        delta = wp.array([delta_value], dtype=wp.float16, device=device)
        out = wp.empty((1, 7), dtype=wp.float16, device=device)
        wp.launch(test_vec_norm_dtype_kernel, dim=1, inputs=[xs, delta], outputs=[out], device=device)
        actual = out.numpy()[0].view(np.float16).astype(np.float64)
        length = np.linalg.norm(vector)
        pseudo_huber = np.sqrt(delta_value**2 + length**2)
        np.testing.assert_allclose(actual[3], pseudo_huber, rtol=2e-3)
        np.testing.assert_allclose(actual[4:], np.asarray(vector) / pseudo_huber, rtol=2e-3, atol=2e-3)


@wp.kernel
def smooth_normalize_kernel(out: wp.array[float]):
    zero = wp.vec3(0.0, 0.0, 0.0)
    zero_n = wp.smooth_normalize(zero)

    v = wp.vec3(1.2, -0.4, 0.8)
    v_n = wp.smooth_normalize(v)
    v_ref = v / wp.norm_pseudo_huber(v)

    out[0] = wp.length(zero_n)
    out[1] = wp.length(v_n - v_ref)


def test_smooth_normalize(test, device):
    out = wp.empty(2, dtype=wp.float32, device=device)
    wp.launch(smooth_normalize_kernel, dim=1, outputs=[out], device=device)
    assert_np_equal(out.numpy(), np.zeros(2, dtype=np.float32), tol=1e-6)


@wp.kernel
def quat_helpers_kernel(out: wp.array2d[float]):
    tid = wp.tid()

    rpy = wp.vec3(0.3, -0.25, 0.7)
    q_rpy = wp.quat_rpy(rpy[0], rpy[1], rpy[2])
    rpy_back = wp.quat_to_rpy(q_rpy)

    e_xyz = wp.vec3(0.2, -0.1, 0.3)
    q_xyz = wp.quat_from_euler(e_xyz, 0, 1, 2)
    e_xyz_back = wp.quat_to_euler(q_xyz, 0, 1, 2)
    q_xyz_back = wp.quat_from_euler(e_xyz_back, 0, 1, 2)
    e_yxz = wp.vec3(0.25, -0.4, 0.15)
    q_yxz = wp.quat_from_euler(e_yxz, 1, 0, 2)
    e_yxz_back = wp.quat_to_euler(q_yxz, 1, 0, 2)
    q_yxz_back = wp.quat_from_euler(e_yxz_back, 1, 0, 2)
    q_zyx = wp.quat_from_euler(wp.vec3(0.4, -0.2, 0.3), 2, 1, 0)
    q_zyx_expected = wp.quat(0.18083558, -0.12628517, 0.12611651, 0.96718415)

    q_axis = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), e_xyz[0])
    q_from_single_axis = wp.quat_from_euler(wp.vec3(e_xyz[0], 0.0, 0.0), 0, 1, 2)
    e_dec = wp.quat_to_euler(q_axis, 2, 1, 0)
    q_dec_axis = wp.quat_from_euler(e_dec, 0, 1, 2)
    e_compound = wp.vec3(0.3, -0.2, 0.4)
    q_compound_xyz = wp.quat_from_euler(e_compound, 0, 1, 2)
    q_compound_zyx = wp.quat_from_euler(e_compound, 2, 1, 0)
    e_dec_compound_zyx = wp.quat_to_euler(q_compound_zyx, 2, 1, 0)
    q_dec_compound_zyx = wp.quat_from_euler(e_dec_compound_zyx, 2, 1, 0)
    e_dec_compound_xyz = wp.quat_to_euler(q_compound_xyz, 2, 1, 0)
    _q_dec_compound_xyz_as_zyx = wp.quat_from_euler(e_dec_compound_xyz, 2, 1, 0)

    e_gimbal = wp.vec3(0.6, wp.HALF_PI, 0.2)
    q_gimbal = wp.quat_from_euler(e_gimbal, 2, 1, 0)
    e_dec_gimbal = wp.quat_to_euler(q_gimbal, 2, 1, 0)
    q_dec_gimbal = wp.quat_from_euler(e_dec_gimbal, 2, 1, 0)

    axis = wp.vec3(0.0, 0.0, 1.0)
    angle_in = 0.9
    q_tw = wp.quat_from_axis_angle(axis, angle_in)
    q_swing = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.4)
    q_mix = wp.mul(q_swing, q_tw)
    twist = wp.quat_twist(axis, q_mix)
    q_tw_neg = wp.quat_from_axis_angle(axis, -angle_in)

    out[tid, 0] = wp.length(rpy_back - rpy)
    out[tid, 1] = quat_sign_invariant_error(q_xyz_back, q_xyz)
    out[tid, 2] = wp.length(e_dec - wp.vec3(e_xyz[0], 0.0, 0.0))
    out[tid, 3] = wp.length(
        wp.vec4(
            q_from_single_axis[0] - q_axis[0],
            q_from_single_axis[1] - q_axis[1],
            q_from_single_axis[2] - q_axis[2],
            q_from_single_axis[3] - q_axis[3],
        )
    )
    out[tid, 4] = quat_sign_invariant_error(q_dec_axis, q_axis)
    out[tid, 5] = quat_sign_invariant_error(twist, q_tw)
    out[tid, 6] = wp.abs(wp.quat_twist_angle(axis, q_mix) - angle_in)
    out[tid, 7] = wp.abs(wp.quat_twist_angle(axis, q_tw_neg) - angle_in)
    out[tid, 8] = quat_sign_invariant_error(q_zyx, q_zyx_expected)
    out[tid, 9] = quat_sign_invariant_error(q_yxz_back, q_yxz)
    out[tid, 10] = quat_sign_invariant_error(q_dec_compound_zyx, q_compound_zyx)
    out[tid, 11] = wp.max(0.0, 1.0e-2 - wp.length(e_dec_compound_xyz - e_compound))
    out[tid, 12] = quat_sign_invariant_error(q_dec_gimbal, q_gimbal)
    out[tid, 13] = wp.abs(wp.quat_twist_angle_signed(axis, q_mix) - angle_in)
    out[tid, 14] = wp.abs(wp.quat_twist_angle_signed(axis, q_tw_neg) + angle_in)


@wp.func
def quat_sign_invariant_error(a: wp.quat, b: wp.quat) -> float:
    q_d = wp.vec4(a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3])
    q_s = wp.vec4(a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3])
    return wp.min(wp.length(q_d), wp.length(q_s))


@wp.func
def euler_roundtrip_error(e: wp.vec3, i: int, j: int, k: int) -> float:
    q = wp.quat_from_euler(e, i, j, k)
    e_back = wp.quat_to_euler(q, i, j, k)
    q_back = wp.quat_from_euler(e_back, i, j, k)
    return quat_sign_invariant_error(q_back, q)


@wp.kernel
def quat_euler_roundtrip_kernel(out: wp.array2d[float]):
    tid = wp.tid()

    i = 0
    j = 1
    k = 2
    if tid == 1:
        i, j, k = 0, 2, 1
    elif tid == 2:
        i, j, k = 1, 0, 2
    elif tid == 3:
        i, j, k = 1, 2, 0
    elif tid == 4:
        i, j, k = 2, 0, 1
    elif tid == 5:
        i, j, k = 2, 1, 0

    e = wp.vec3(0.31, -0.27, 0.41)
    e_near_pos = wp.vec3(e[0], e[1], e[2])
    e_near_pos[j] = wp.HALF_PI - 1.0e-4
    e_near_neg = wp.vec3(e[0], e[1], e[2])
    e_near_neg[j] = -wp.HALF_PI + 1.0e-4

    out[tid, 0] = euler_roundtrip_error(e, i, j, k)
    out[tid, 1] = euler_roundtrip_error(e_near_pos, i, j, k)
    out[tid, 2] = euler_roundtrip_error(e_near_neg, i, j, k)


def quat_helpers(test, device):
    out = wp.empty((1, 15), dtype=wp.float32, device=device)
    wp.launch(quat_helpers_kernel, dim=1, outputs=[out], device=device)

    out_np = out.numpy()[0]
    assert_np_equal(out_np, np.zeros(15, dtype=np.float32), tol=1e-5)


@wp.kernel
def test_quat_twist_angles_kernel(
    angles: wp.array[float],
    unsigned_angles: wp.array[float],
    signed_angles: wp.array[float],
):
    tid = wp.tid()
    axis = wp.vec3(0.0, 0.0, 1.0)
    q = wp.quat_from_axis_angle(axis, angles[tid])
    unsigned_angles[tid] = wp.quat_twist_angle(axis, q)
    signed_angles[tid] = wp.quat_twist_angle_signed(axis, q)


@wp.kernel
def test_quat_twist_angle_signed_branches_kernel(out: wp.array[float]):
    axis = wp.vec3(0.0, 0.0, 1.0)
    q = wp.quat_from_axis_angle(axis, 4.0)
    out[0] = wp.quat_twist_angle_signed(axis, q)
    out[1] = wp.quat_twist_angle_signed(axis, -q)


def test_quat_twist_angles(test, device):
    angles_np = np.array([-4.0, -0.0006, -0.0005, -0.0001, 0.0001, 0.0005, 0.0006, 4.0], dtype=np.float32)
    angles = wp.array(angles_np, dtype=wp.float32, device=device)
    unsigned_angles = wp.empty_like(angles)
    signed_angles = wp.empty_like(angles)

    wp.launch(
        test_quat_twist_angles_kernel,
        dim=len(angles),
        inputs=[angles],
        outputs=[unsigned_angles, signed_angles],
        device=device,
    )

    np.testing.assert_allclose(unsigned_angles.numpy(), np.abs(angles_np), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(signed_angles.numpy(), angles_np, rtol=1e-6, atol=1e-7)


def test_quat_twist_angle_signed_branches(test, device):
    out = wp.empty(2, dtype=wp.float32, device=device)
    wp.launch(test_quat_twist_angle_signed_branches_kernel, dim=1, outputs=[out], device=device)

    expected = np.array([4.0, 4.0 - 2.0 * np.pi], dtype=np.float32)
    np.testing.assert_allclose(out.numpy(), expected, rtol=1e-6, atol=1e-7)


def quat_euler_roundtrip(test, device):
    out = wp.empty((len(TAIT_BRYAN_SEQUENCES), 3), dtype=wp.float32, device=device)
    wp.launch(quat_euler_roundtrip_kernel, dim=len(TAIT_BRYAN_SEQUENCES), outputs=[out], device=device)

    out_np = out.numpy()
    assert_np_equal(out_np, np.zeros((len(TAIT_BRYAN_SEQUENCES), 3), dtype=np.float32), tol=1e-4)


@wp.kernel
def spatial_helpers_kernel(out: wp.array2d[float]):
    tid = wp.tid()

    q = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), wp.pi * 0.5)
    p = wp.vec3(1.0, 2.0, 3.0)
    t = wp.transform(p, q)
    t_inv = wp.transform_inverse(t)

    # Spatial vectors follow the Warp convention: (angular, linear).
    twist_in = wp.spatial_vector(wp.vec3(0.0, 0.0, 2.0), wp.vec3(1.0, 0.0, 0.0))
    twist_out = wp.transform_twist(t, twist_in)
    twist_roundtrip = wp.transform_twist(t_inv, twist_out)
    w_expected = wp.vec3(0.0, 0.0, 2.0)
    v_expected = wp.vec3(4.0, -1.0, 0.0)

    wrench_in = wp.spatial_vector(wp.vec3(0.0, 1.0, 0.0), wp.vec3(1.0, 0.0, 0.0))
    wrench_out = wp.transform_wrench(t, wrench_in)
    wrench_roundtrip = wp.transform_wrench(t_inv, wrench_out)
    tau_expected = wp.vec3(-4.0, 0.0, 1.0)
    f_expected = wp.vec3(0.0, 1.0, 0.0)

    qd = wp.spatial_vector(wp.vec3(0.0, 0.0, 2.0), wp.vec3(1.0, 2.0, 3.0))
    r = wp.vec3(0.5, 0.0, 0.0)
    vel = wp.velocity_at_point(qd, r)
    vel_expected = wp.vec3(1.0, 3.0, 3.0)

    out[tid, 0] = wp.length(wp.spatial_top(twist_out) - w_expected)
    out[tid, 1] = wp.length(wp.spatial_bottom(twist_out) - v_expected)
    out[tid, 2] = wp.length(wp.spatial_top(twist_roundtrip) - wp.spatial_top(twist_in))
    out[tid, 3] = wp.length(wp.spatial_bottom(twist_roundtrip) - wp.spatial_bottom(twist_in))
    out[tid, 4] = wp.length(wp.spatial_top(wrench_out) - tau_expected)
    out[tid, 5] = wp.length(wp.spatial_bottom(wrench_out) - f_expected)
    out[tid, 6] = wp.length(wp.spatial_top(wrench_roundtrip) - wp.spatial_top(wrench_in))
    out[tid, 7] = wp.length(wp.spatial_bottom(wrench_roundtrip) - wp.spatial_bottom(wrench_in))
    out[tid, 8] = wp.length(vel - vel_expected)


def spatial_helpers(test, device):
    out = wp.empty((1, 9), dtype=wp.float32, device=device)
    wp.launch(spatial_helpers_kernel, dim=1, outputs=[out], device=device)

    out_np = out.numpy()[0]
    assert_np_equal(out_np, np.zeros(9, dtype=np.float32), tol=1e-5)


devices = get_test_devices()


class TestMath(unittest.TestCase):
    def test_power_of_two_pow_cpu(self):
        """Verify CPU kernels can resolve power-of-two ``pow`` calls after LLVM optimization.

        A reciprocal power-of-two base may lower to ``exp2``. A base of two with an integer-derived exponent may
        lower to ``ldexp``. The CPU JIT must resolve both the float and double variants of these functions.
        """
        out_f32 = wp.empty(2, dtype=wp.float32, device="cpu")
        out_f64 = wp.empty(2, dtype=wp.float64, device="cpu")

        wp.launch(power_of_two_pow_kernel, dim=1, inputs=[4], outputs=[out_f32, out_f64], device="cpu")

        expected = np.array([0.0625, 16.0])
        np.testing.assert_allclose(out_f32.numpy(), expected)
        np.testing.assert_allclose(out_f64.numpy(), expected)

    def test_erfcinv_extreme_args_python_scope(self):
        """Verify ``wp.erfcinv()`` accuracy for a tiny argument at Python scope."""
        # Expected values are erfinv(1 - x) evaluated with mpmath at 400 digits.
        np.testing.assert_allclose(wp.erfcinv(2.0**-70), 6.7840095508807463302, rtol=1e-6)
        np.testing.assert_allclose(float(wp.erfcinv(wp.float64(2.0**-70))), 6.7840095508807463302, rtol=1e-14)

    def test_erfinv_extreme_args_python_scope(self):
        """Verify ``wp.erfinv()`` accuracy for a tiny argument at Python scope."""
        # Expected values are erfinv(z) evaluated with mpmath at 400 digits.
        np.testing.assert_allclose(wp.erfinv(2.0**-70), 7.5066340460236673721e-22, rtol=1e-6)
        np.testing.assert_allclose(float(wp.erfinv(wp.float64(2.0**-70))), 7.5066340460236673721e-22, rtol=1e-14)

    def test_vec_norm_dtypes_python_scope(self):
        """Verify the vector norm helpers also accept Python-scope vector values."""
        for vector_dtype, np_dtype, tol in (
            (wp.vec3h, np.float16, 2e-3),
            (wp.vec3f, np.float32, 1e-6),
            (wp.vec3d, np.float64, 1e-12),
        ):
            v = vector_dtype(-2.0, -1.0, -3.0)
            values = np.asarray([-2.0, -1.0, -3.0], dtype=np.float64)
            length = np.linalg.norm(values)
            delta = 0.5
            expected_huber = 0.5 * length**2 if length <= delta else delta * (length - 0.5 * delta)
            expected_pseudo_huber = np.sqrt(delta**2 + length**2)

            np.testing.assert_allclose(float(wp.norm_l1(v)), np.linalg.norm(values, ord=1), rtol=tol, atol=tol)
            np.testing.assert_allclose(float(wp.norm_huber(v, delta)), expected_huber, rtol=tol, atol=tol)
            np.testing.assert_allclose(float(wp.norm_pseudo_huber(v, delta)), expected_pseudo_huber, rtol=tol, atol=tol)
            normalized = np.asarray(list(wp.smooth_normalize(v, delta)), dtype=np_dtype)
            np.testing.assert_allclose(normalized / values, 1.0 / expected_pseudo_huber, rtol=tol, atol=tol)

        small = wp.smooth_normalize(wp.vec3h(4.0, 0.0, 0.0), 0.01)
        np.testing.assert_allclose(np.linalg.norm(np.asarray(list(small), dtype=np.float16)), 1.0, rtol=2e-3)

    def test_vec_type(self):
        vec5 = wp.types.vector(length=5, dtype=float)
        v = vec5()
        w = vec5()
        a = vec5(1.0)
        b = vec5(0.0, 0.0, 0.0, 0.0, 0.0)
        c = vec5(0.0)

        v[0] = 1.0
        v.x = 0.0
        v[1:] = [1.0, 1.0, 1.0, 1.0]

        w[0] = 1.0
        w[1:] = [0.0, 0.0, 0.0, 0.0]

        self.assertEqual(v[0], w[1], "vec setter error")
        self.assertEqual(v.x, w.y, "vec setter error")

        for x in v[1:]:
            self.assertEqual(x, 1.0, "vec slicing error")

        self.assertEqual(b, c, "vec equality error")

        self.assertEqual(str(v), "[0.0, 1.0, 1.0, 1.0, 1.0]", "vec to string error")

    def test_mat_type(self):
        mat55 = wp.types.matrix(shape=(5, 5), dtype=float)
        m1 = mat55()
        m2 = mat55()

        for i in range(5):
            for j in range(5):
                if i == j:
                    m1[i, j] = 1.0
                else:
                    m1[i, j] = 0.0

        for i in range(5):
            m2[i] = [1.0, 1.0, 1.0, 1.0, 1.0]

        a = mat55(1.0)
        # fmt: off
        b = mat55(
            1.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 1.0,
        )
        # fmt: on

        self.assertEqual(m1, b, "mat element setting error")
        self.assertEqual(m2, a, "mat row setting error")
        self.assertEqual(m1[0, 0], 1.0, "mat element getting error")
        self.assertEqual(m2[0], [1.0, 1.0, 1.0, 1.0, 1.0], "mat row getting error")
        self.assertEqual(
            str(b),
            "[[1.0, 0.0, 0.0, 0.0, 0.0],\n [0.0, 1.0, 0.0, 0.0, 0.0],\n [0.0, 0.0, 1.0, 0.0, 0.0],\n [0.0, 0.0, 0.0, 1.0, 0.0],\n [0.0, 0.0, 0.0, 0.0, 1.0]]",
            "mat to string error",
        )


add_function_test(TestMath, "test_scalar_math", test_scalar_math, devices=devices)
add_function_test(TestMath, "test_atan2_grad", test_atan2_grad, devices=devices)
add_function_test(TestMath, "test_atan_grad", test_atan_grad, devices=devices)
add_function_test(
    TestMath, "test_half_norms_outside_squared_range", test_half_norms_outside_squared_range, devices=devices
)
add_function_test(
    TestMath, "test_half_norm_gradients_at_range_limits", test_half_norm_gradients_at_range_limits, devices=devices
)
add_function_test(TestMath, "test_norms_of_empty_slices", test_norms_of_empty_slices, devices=devices)
add_function_test(
    TestMath,
    "test_half_normalize_gradient_of_parallel_seed",
    test_half_normalize_gradient_of_parallel_seed,
    devices=devices,
)
add_function_test(TestMath, "test_erf_math", test_erf_math, devices=devices)
add_function_test(TestMath, "test_erfcinv_extreme_args", test_erfcinv_extreme_args, devices=devices)
add_function_test(TestMath, "test_erfcinv_erfc_roundtrip", test_erfcinv_erfc_roundtrip, devices=devices)
add_function_test(TestMath, "test_erfinv_extreme_args", test_erfinv_extreme_args, devices=devices)
add_function_test(TestMath, "test_vec_norm", test_vec_norm, devices=devices)
add_function_test(TestMath, "test_vec_norm_dtypes", test_vec_norm_dtypes, devices=devices)
add_function_test(TestMath, "test_smooth_normalize", test_smooth_normalize, devices=devices)
add_function_test(TestMath, "test_quat_helpers", quat_helpers, devices=devices)
add_function_test(TestMath, "test_quat_twist_angles", test_quat_twist_angles, devices=devices)
add_function_test(
    TestMath,
    "test_quat_twist_angle_signed_branches",
    test_quat_twist_angle_signed_branches,
    devices=devices,
)
add_function_test(TestMath, "test_quat_euler_roundtrip", quat_euler_roundtrip, devices=devices)
add_function_test(TestMath, "test_spatial_helpers", spatial_helpers, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
