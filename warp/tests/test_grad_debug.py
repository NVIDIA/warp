# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import io
import unittest
import warnings
from typing import Any
from unittest.mock import patch

try:
    import matplotlib

    # select a headless backend before pyplot is imported anywhere
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    MATPLOTLIB_AVAILABLE = True
except ImportError:
    plt = None
    MATPLOTLIB_AVAILABLE = False

import warp as wp
from warp._src.autograd import FunctionMetadata
from warp.autograd import (
    gradcheck,
    gradcheck_tape,
    jacobian,
    jacobian_fd,
    jacobian_plot,
)
from warp.tests.unittest_utils import *


@wp.kernel
def kernel_3d(
    a: wp.array3d[Any],
    b: wp.array3d[Any],
    c: wp.array3d[Any],
    out1: wp.array3d[Any],
    out2: wp.array3d[Any],
):
    i, j, k = wp.tid()
    out1[i, j, k] = a[i, j, k] * b[i, j, k] + c[i, j, k]
    out2[i, j, k] = -a[i, j, k] * b[i, j, k] - c[i, j, k]


wp.overload(
    kernel_3d,
    [
        wp.array3d[wp.float32],
        wp.array3d[wp.float32],
        wp.array3d[wp.float32],
        wp.array3d[wp.float32],
        wp.array3d[wp.float32],
    ],
)

wp.overload(
    kernel_3d,
    [
        wp.array3d[wp.float64],
        wp.array3d[wp.float64],
        wp.array3d[wp.float64],
        wp.array3d[wp.float64],
        wp.array3d[wp.float64],
    ],
)


@wp.kernel
def kernel_mixed(
    a: wp.array[float],
    b: wp.array[wp.vec3],
    out1: wp.array[wp.vec2],
    out2: wp.array[wp.quat],
):
    tid = wp.tid()
    ai, bi = a[tid], b[tid]
    out1[tid] = wp.vec2(ai * wp.length(bi), -ai * wp.dot(bi, wp.vec3(0.1, 1.0, -0.1)))
    out2[tid] = wp.normalize(wp.quat(ai, bi[0], bi[1], bi[2]))


@wp.kernel
def kernel_f32_to_f64(a: wp.array[wp.float32], out: wp.array[wp.float64]):
    tid = wp.tid()
    ai = wp.float64(a[tid])
    out[tid] = ai * ai


@wp.kernel
def kernel_f64_to_f32(a: wp.array[wp.float64], out: wp.array[wp.float32]):
    tid = wp.tid()
    ai = wp.float32(a[tid])
    out[tid] = ai * ai


@wp.kernel
def vec_length_kernel(a: wp.array[wp.vec3], out: wp.array[float]):
    tid = wp.tid()
    v = a[tid]
    # instead of wp.length(v), we use a trivial implementation that
    # fails when a division by zero occurs in the backward pass of pow
    # (unlike wp.sqrt(), whose adjoint is guarded at zero)
    out[tid] = (v[0] ** 2.0 + v[1] ** 2.0 + v[2] ** 2.0) ** 0.5


@wp.func
def wrong_grad_func(x: float):
    return x * x


@wp.func_grad(wrong_grad_func)
def adj_wrong_grad_func(x: float, adj: float):
    wp.adjoint[x] -= 2.0 * x * adj


@wp.kernel
def wrong_grad_kernel(a: wp.array[float], out: wp.array[float]):
    tid = wp.tid()
    out[tid] = wrong_grad_func(a[tid])


@wp.kernel
def transform_point_kernel(
    transforms: wp.array[wp.transform],
    points: wp.array[wp.vec3],
    out: wp.array[wp.vec3],
):
    tid = wp.tid()
    out[tid] = wp.transform_point(transforms[tid], points[tid])


@wp.kernel
def jacobian_plot_scale_kernel(a: wp.array[float], out: wp.array[float]):
    tid = wp.tid()
    out[tid] = 2.0 * a[tid]


_MODULE_BACKWARD_DISABLED = "test_grad_debug_module_backward_disabled"
_KERNEL_BACKWARD_DISABLED = "test_grad_debug_kernel_backward_disabled"

# Group fixtures by configuration while keeping them isolated from the test module.
wp.get_module(_MODULE_BACKWARD_DISABLED).options["enable_backward"] = False


@wp.kernel(module=_MODULE_BACKWARD_DISABLED)
def module_backward_disabled_scale_kernel(a: wp.array[float], out: wp.array[float]):
    tid = wp.tid()
    out[tid] = 2.0 * a[tid]


@wp.kernel(module=_KERNEL_BACKWARD_DISABLED, enable_backward=False)
def kernel_backward_disabled_scale_kernel(a: wp.array[float], out: wp.array[float]):
    tid = wp.tid()
    out[tid] = 2.0 * a[tid]


@wp.kernel(module=_KERNEL_BACKWARD_DISABLED, enable_backward=False)
def kernel_backward_disabled_wrong_grad_kernel(a: wp.array[float], out: wp.array[float]):
    tid = wp.tid()
    out[tid] = wrong_grad_func(a[tid])


@wp.kernel(module=_MODULE_BACKWARD_DISABLED)
def module_backward_disabled_wrong_grad_kernel(a: wp.array[float], out: wp.array[float]):
    tid = wp.tid()
    out[tid] = wrong_grad_func(a[tid])


@wp.kernel(module=_MODULE_BACKWARD_DISABLED, enable_backward=True)
def kernel_backward_enabled_scale_kernel(a: wp.array[float], out: wp.array[float]):
    tid = wp.tid()
    out[tid] = 2.0 * a[tid]


def _make_scale_args(device):
    """Create differentiable inputs and outputs for the scale kernels."""
    a = wp.array([1.0, 2.0], dtype=wp.float32, requires_grad=True, device=device)
    out = wp.zeros(2, dtype=wp.float32, requires_grad=True, device=device)
    return a, out


def function_pipeline(a):
    out = wp.zeros_like(a, requires_grad=True)
    wp.launch(
        jacobian_plot_scale_kernel,
        dim=len(a),
        inputs=[a],
        outputs=[out],
        device=a.device,
    )
    return out


def _make_function_pipeline(kernel):
    """Create a supported ``jacobian()`` callable that launches ``kernel``."""

    def function_pipeline(a):
        out = wp.zeros_like(a, requires_grad=True)
        wp.launch(
            kernel,
            dim=len(a),
            inputs=[a],
            outputs=[out],
            device=a.device,
        )
        return out

    return function_pipeline


def test_jacobian_function_pipeline(test, device):
    """Verify Jacobians can be computed for Python function pipelines."""
    for jacobian_function in (jacobian, jacobian_fd):
        a = wp.array([1.0, 2.0], dtype=wp.float32, requires_grad=True, device=device)

        jacobians = jacobian_function(function_pipeline, inputs=[a])

        test.assertEqual(sorted(jacobians), [(0, 0)])
        np.testing.assert_allclose(
            jacobians[(0, 0)].numpy(),
            np.eye(2, dtype=np.float32) * 2.0,
            atol=1.0e-3,
            rtol=1.0e-3,
            err_msg=f"{jacobian_function.__name__} returned an incorrect Jacobian for function_pipeline",
        )


def test_jacobian_function_respects_module_backward_setting(test, device):
    """Honor module backward settings in callable pipelines."""
    a = wp.array([1.0, 2.0], dtype=wp.float32, requires_grad=True, device=device)
    function = _make_function_pipeline(module_backward_disabled_scale_kernel)
    with test.assertRaisesRegex(
        ValueError,
        "Kernel must have backward pass enabled to compute Jacobians",
    ):
        jacobian(function, inputs=[a])

    # An explicit kernel setting takes precedence over its module setting.
    a = wp.array([1.0, 2.0], dtype=wp.float32, requires_grad=True, device=device)
    function = _make_function_pipeline(kernel_backward_enabled_scale_kernel)
    jacobians = jacobian(function, inputs=[a])
    np.testing.assert_allclose(
        jacobians[(0, 0)].numpy(),
        np.array([[2.0, 0.0], [0.0, 2.0]], dtype=np.float32),
        atol=1.0e-3,
        rtol=1.0e-3,
    )


def test_jacobian_function_respects_kernel_backward_setting(test, device):
    """Honor kernel backward settings in callable pipelines."""
    a = wp.array([1.0, 2.0], dtype=wp.float32, requires_grad=True, device=device)
    function = _make_function_pipeline(kernel_backward_disabled_scale_kernel)
    with test.assertRaisesRegex(
        ValueError,
        "Kernel must have backward pass enabled to compute Jacobians",
    ):
        jacobian(function, inputs=[a])


def test_jacobian_respects_effective_enable_backward(test, device):
    """Honor module and kernel backward settings when computing Jacobians.

    Reject both forms of effective disablement, then verify that an explicit
    kernel-level ``True`` overrides a module-level ``False``.
    """
    disabled_kernels = (
        module_backward_disabled_scale_kernel,
        kernel_backward_disabled_scale_kernel,
    )
    for kernel in disabled_kernels:
        with test.subTest(kernel=kernel.key):
            a, out = _make_scale_args(device)
            with test.assertRaisesRegex(
                ValueError,
                "Kernel must have backward pass enabled to compute Jacobians",
            ):
                jacobian(kernel, dim=len(a), inputs=[a], outputs=[out])

    # The explicit kernel setting is more specific than the disabled module.
    a, out = _make_scale_args(device)
    jacobians = jacobian(
        kernel_backward_enabled_scale_kernel,
        dim=len(a),
        inputs=[a],
        outputs=[out],
    )
    np.testing.assert_allclose(
        jacobians[(0, 0)].numpy(),
        np.eye(2, dtype=np.float32) * 2.0,
        atol=1.0e-3,
        rtol=1.0e-3,
    )


def test_gradcheck_tape_skips_effectively_disabled_kernels(test, device):
    """Skip tape launches disabled at either module or kernel scope.

    Record disabled kernels with known incorrect adjoints. A successful result
    proves neither launch was checked and accepted by coincidence.
    """
    with wp.Tape() as tape:
        for kernel in (
            module_backward_disabled_wrong_grad_kernel,
            kernel_backward_disabled_wrong_grad_kernel,
        ):
            a, out = _make_scale_args(device)
            wp.launch(kernel, dim=len(a), inputs=[a], outputs=[out], device=device)

    # Either known-wrong gradient would make this False if its launch were checked.
    test.assertTrue(gradcheck_tape(tape, raise_exception=False, show_summary=False))


def test_jacobian_fd_allows_backward_disabled_kernels(test, device):
    """Compute finite-difference Jacobians for backward-disabled kernels.

    Exercise module-level and kernel-level disablement. Finite differences use
    only forward launches, so neither setting should prevent the calculation.
    """
    for kernel in (
        module_backward_disabled_scale_kernel,
        kernel_backward_disabled_scale_kernel,
    ):
        with test.subTest(kernel=kernel.key):
            a, out = _make_scale_args(device)

            # This path perturbs inputs and launches forward kernels; it needs no adjoint.
            jacobians = jacobian_fd(kernel, dim=len(a), inputs=[a], outputs=[out])
            np.testing.assert_allclose(
                jacobians[(0, 0)].numpy(),
                np.eye(2, dtype=np.float32) * 2.0,
                atol=1.0e-3,
                rtol=1.0e-3,
            )


def test_gradcheck_3d(test, device, dtype):
    # Adjust tolerances based on dtype precision
    if dtype == wp.float64:
        eps = 1e-5
        atol, rtol = 1e-7, 1e-7
    else:
        eps = 1e-4
        atol, rtol = 1e-2, 1e-2

    a_3d = wp.array([((2.0, 0.0), (1.0, 0.0), (2.0, 0.0))], dtype=dtype, requires_grad=True, device=device)
    b_3d = wp.array([((3.0, 0.0), (1.0, 0.0), (2.0, 0.0))], dtype=dtype, requires_grad=True, device=device)
    c_3d = wp.array([((4.0, 0.0), (1.0, 0.0), (2.0, 0.0))], dtype=dtype, requires_grad=True, device=device)

    out1_3d = wp.array([((3.0, 0.0), (1.0, 0.0), (2.0, 0.0))], dtype=dtype, requires_grad=True, device=device)
    out2_3d = wp.array([((4.0, 0.0), (1.0, 0.0), (2.0, 0.0))], dtype=dtype, requires_grad=True, device=device)

    jacs_ad = jacobian(
        kernel_3d,
        dim=a_3d.shape,
        inputs=[a_3d, b_3d, c_3d],
        outputs=[out1_3d, out2_3d],
        max_outputs_per_var=4,
        input_output_mask=[("a", "out1"), ("b", "out2")],
    )

    test.assertEqual(sorted(jacs_ad.keys()), [(0, 0), (1, 1)])
    test.assertEqual(jacs_ad[(0, 0)].shape, (6, 6))
    test.assertEqual(jacs_ad[(1, 1)].shape, (6, 6))
    # all entries beyond the max_outputs_per_var are NaN
    test.assertTrue(np.all(np.isnan(jacs_ad[(0, 0)].numpy()[4:])))
    test.assertTrue(np.all(np.isnan(jacs_ad[(1, 1)].numpy()[4:])))

    jacs_fd = jacobian_fd(
        kernel_3d,
        dim=a_3d.shape,
        inputs=[a_3d, b_3d, c_3d],
        outputs=[out1_3d, out2_3d],
        max_inputs_per_var=4,
        # use integer indices instead of variable names
        input_output_mask=[(0, 0), (1, 1)],
        eps=eps,
    )

    test.assertEqual(sorted(jacs_fd.keys()), [(0, 0), (1, 1)])
    test.assertEqual(jacs_fd[(0, 0)].shape, (6, 6))
    test.assertEqual(jacs_fd[(1, 1)].shape, (6, 6))
    # all entries beyond the max_inputs_per_var are NaN
    test.assertTrue(np.all(np.isnan(jacs_fd[(0, 0)].numpy()[:, 4:])))
    test.assertTrue(np.all(np.isnan(jacs_fd[(1, 1)].numpy()[:, 4:])))

    # manual gradcheck
    np.testing.assert_allclose(jacs_ad[(0, 0)].numpy()[:4, :4], jacs_fd[(0, 0)].numpy()[:4, :4], atol=atol, rtol=rtol)
    np.testing.assert_allclose(jacs_ad[(1, 1)].numpy()[:4, :4], jacs_fd[(1, 1)].numpy()[:4, :4], atol=atol, rtol=rtol)

    passed = gradcheck(
        kernel_3d,
        dim=a_3d.shape,
        inputs=[a_3d, b_3d, c_3d],
        outputs=[out1_3d, out2_3d],
        max_inputs_per_var=4,
        max_outputs_per_var=4,
        input_output_mask=[("a", "out1"), ("b", "out2")],
        show_summary=False,
    )
    test.assertTrue(
        passed,
        f"gradcheck failed for kernel_3d (dtype={dtype.__name__}, eps={eps}, atol={atol}, rtol={rtol})",
    )


def test_gradcheck_mixed(test, device):
    a = wp.array([2.0, -1.0], dtype=wp.float32, requires_grad=True, device=device)
    b = wp.array([wp.vec3(3.0, 1.0, 2.0), wp.vec3(-4.0, -1.0, 0.0)], dtype=wp.vec3, requires_grad=True, device=device)
    out1 = wp.zeros(2, dtype=wp.vec2, requires_grad=True, device=device)
    out2 = wp.zeros(2, dtype=wp.quat, requires_grad=True, device=device)

    jacs_ad = jacobian(kernel_mixed, dim=len(a), inputs=[a, b], outputs=[out1, out2])
    jacs_fd = jacobian_fd(kernel_mixed, dim=len(a), inputs=[a, b], outputs=[out1, out2], eps=1e-4)

    # manual gradcheck
    for i in range(2):
        for j in range(2):
            np.testing.assert_allclose(jacs_ad[(i, j)].numpy(), jacs_fd[(i, j)].numpy(), atol=1e-2, rtol=1e-2)

    passed = gradcheck(
        kernel_mixed, dim=len(a), inputs=[a, b], outputs=[out1, out2], raise_exception=False, show_summary=False
    )

    test.assertTrue(passed, "gradcheck failed for kernel_mixed")


def test_gradcheck_mixed_precision(test, device):
    """Verify gradcheck() supports kernels whose input and output dtypes differ."""
    # the finite-difference Jacobian follows the input dtype while the
    # difference quotient is computed in the output dtype, so inputs and
    # outputs of different precision must not break the FD kernel
    a32 = wp.array([1.5, 2.0], dtype=wp.float32, requires_grad=True, device=device)
    out64 = wp.zeros(2, dtype=wp.float64, requires_grad=True, device=device)
    passed = gradcheck(
        kernel_f32_to_f64, dim=2, inputs=[a32], outputs=[out64], raise_exception=False, show_summary=False
    )
    test.assertTrue(passed, "gradcheck failed for kernel_f32_to_f64")

    a64 = wp.array([1.5, 2.0], dtype=wp.float64, requires_grad=True, device=device)
    out32 = wp.zeros(2, dtype=wp.float32, requires_grad=True, device=device)
    passed = gradcheck(
        kernel_f64_to_f32, dim=2, inputs=[a64], outputs=[out32], raise_exception=False, show_summary=False
    )
    test.assertTrue(passed, "gradcheck failed for kernel_f64_to_f32")


def test_gradcheck_nan(test, device):
    a = wp.array([wp.vec3(1.0, 2.0, 3.0), wp.vec3(0.0, 0.0, 0.0)], dtype=wp.vec3, requires_grad=True, device=device)
    out = wp.array([0.0, 0.0], dtype=float, requires_grad=True, device=device)

    with test.assertRaises(ValueError):
        gradcheck(vec_length_kernel, dim=a.shape, inputs=[a], outputs=[out], raise_exception=True, show_summary=False)


def test_gradcheck_incorrect(test, device):
    a = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, requires_grad=True, device=device)
    out = wp.zeros_like(a)

    with test.assertRaises(ValueError):
        gradcheck(wrong_grad_kernel, dim=a.shape, inputs=[a], outputs=[out], raise_exception=True, show_summary=False)


@wp.kernel
def atomic_min_square_kernel(x: wp.array[float], out: wp.array[float]):
    tid = wp.tid()
    wp.atomic_min(out, 0, x[tid] * x[tid])


def test_jacobian_adjoint_reads_output(test, device):
    x = wp.array([0.7, -1.3, 2.1], dtype=float, requires_grad=True, device=device)
    out = wp.full(1, 1.0e30, dtype=float, requires_grad=True, device=device)

    jacs = jacobian(atomic_min_square_kernel, dim=len(x), inputs=[x], outputs=[out])
    assert_np_equal(jacs[0, 0].numpy(), np.array([[1.4, 0.0, 0.0]]), tol=1e-5)
    assert_np_equal(out.numpy(), np.array([1.0e30], dtype=np.float32))

    passed = gradcheck(
        atomic_min_square_kernel, dim=len(x), inputs=[x], outputs=[out], raise_exception=False, show_summary=False
    )
    test.assertTrue(passed, "gradcheck failed for atomic_min_square_kernel")


def test_jacobian_inside_active_tape(test, device):
    x = wp.array([0.7, -1.3, 2.1], dtype=float, requires_grad=True, device=device)
    out = wp.full(1, 1.0e30, dtype=float, requires_grad=True, device=device)

    with wp.Tape():
        jacs = jacobian(atomic_min_square_kernel, dim=len(x), inputs=[x], outputs=[out])
    assert_np_equal(jacs[0, 0].numpy(), np.array([[1.4, 0.0, 0.0]]), tol=1e-5)


@wp.kernel
def inplace_increment_kernel(x: wp.array[float]):
    tid = wp.tid()
    x[tid] = x[tid] + 1.0


@wp.kernel
def square_readout_kernel(x: wp.array[float], y: wp.array[float]):
    tid = wp.tid()
    y[tid] = x[tid] * x[tid]


def test_gradcheck_restore_inputs(test, device):
    """Verify gradcheck() succeeds for input-mutating functions and leaves inputs unchanged."""
    n = 4

    def make_input():
        return wp.array(np.arange(1, n + 1, dtype=np.float32), requires_grad=True, device=device)

    def forward_mutating(x):
        # mutates x in place before the readout kernel reads it; the backward pass
        # stays consistent only because the increment's derivative is independent
        # of the overwritten value, while the FD probes are sensitive to the drift
        wp.launch(inplace_increment_kernel, dim=n, inputs=[x], device=device)
        y = wp.zeros_like(x)
        wp.launch(square_readout_kernel, dim=n, inputs=[x], outputs=[y], device=device)
        return y

    x = make_input()
    x0 = x.numpy().copy()
    saved_verify = wp.config.verify_autograd_array_access
    try:
        # the restoration must not leave stale read flags behind: no overwrite
        # warning may fire across the autodiff and finite-difference passes
        wp.config.verify_autograd_array_access = True
        with contextlib.redirect_stderr(io.StringIO()) as f:
            passed = gradcheck(forward_mutating, inputs=[x], raise_exception=False, show_summary=False)
        test.assertNotIn("has already been read from", f.getvalue())
    finally:
        wp.config.verify_autograd_array_access = saved_verify
    test.assertTrue(passed, "gradcheck failed for an input-mutating function despite input restoration")
    assert_np_equal(x.numpy(), x0)

    # without restoration, finite-difference probes start from drifted input values
    x = make_input()
    passed = gradcheck(forward_mutating, inputs=[x], restore_inputs=False, raise_exception=False, show_summary=False)
    test.assertFalse(passed, "gradcheck should fail for an input-mutating function without input restoration")


@wp.kernel
def scaled_square_readout_kernel(x: wp.array[float], aux: wp.array[float], scale: float, y: wp.array[float]):
    tid = wp.tid()
    y[tid] = scale * x[tid] * x[tid] * aux[tid]


def test_restore_inputs_direct_jacobian(test, device):
    """Verify jacobian() and jacobian_fd() restore mutated array inputs when called directly."""
    # exercises the restore_inputs contract on jacobian() and jacobian_fd()
    # directly, with a mutated non-differentiated array input and a non-array
    # input alongside the differentiated array
    n = 3
    scale = 0.5

    def make_inputs():
        x = wp.array(np.arange(1, n + 1, dtype=np.float32), requires_grad=True, device=device)
        aux = wp.full(n, 2.0, dtype=float, device=device)
        return x, aux

    def forward(x, aux, scale):
        wp.launch(inplace_increment_kernel, dim=n, inputs=[aux], device=device)
        y = wp.zeros_like(x)
        wp.launch(scaled_square_readout_kernel, dim=n, inputs=[x, aux, scale], outputs=[y], device=device)
        return y

    # y = scale * x^2 * (aux + 1) when every evaluation starts from the
    # original aux, so dy/dx = 2 * scale * x * (aux + 1) elementwise
    x, aux = make_inputs()
    x0, aux0 = x.numpy().copy(), aux.numpy().copy()
    expected = np.diag(2.0 * scale * x0 * (aux0 + 1.0))

    jac_ad = jacobian(forward, inputs=[x, aux, scale])[0, 0]
    np.testing.assert_allclose(jac_ad.numpy(), expected, rtol=1e-5)
    assert_np_equal(x.numpy(), x0)
    assert_np_equal(aux.numpy(), aux0)

    jac_fd = jacobian_fd(forward, inputs=[x, aux, scale])[0, 0]
    np.testing.assert_allclose(jac_fd.numpy(), expected, atol=5e-2)
    assert_np_equal(x.numpy(), x0)
    assert_np_equal(aux.numpy(), aux0)


def test_restore_inputs_preserves_read_state(test, device):
    """Verify gradient checks preserve read flags owned by a caller's pending tape."""
    n = 4
    saved_verify = wp.config.verify_autograd_array_access
    try:
        wp.config.verify_autograd_array_access = True

        # local kernels so their module is built with access verification enabled,
        # independent of the earlier tests in this file
        @wp.kernel
        def preread_readout_kernel(x: wp.array[float], y: wp.array[float]):
            tid = wp.tid()
            y[tid] = x[tid] * x[tid]

        @wp.kernel
        def preread_overwrite_kernel(x: wp.array[float]):
            tid = wp.tid()
            x[tid] = x[tid] + 1.0

        def forward(x):
            y = wp.zeros_like(x)
            wp.launch(preread_readout_kernel, dim=x.size, inputs=[x], outputs=[y], device=x.device)
            return y

        for jacobian_function in (jacobian, jacobian_fd):
            x = wp.array(np.arange(1, n + 1, dtype=np.float32), requires_grad=True, device=device)
            y = wp.zeros_like(x)
            tape = wp.Tape()
            with tape:
                wp.launch(preread_readout_kernel, dim=n, inputs=[x], outputs=[y], device=device)
            test.assertTrue(x._is_read)

            # the check's internal tape must not erase the pending tape's read flag
            jacobian_function(forward, inputs=[x])
            test.assertTrue(x._is_read)

            # a recorded overwrite of x must still warn against the pending tape
            with contextlib.redirect_stderr(io.StringIO()) as f:
                with tape:
                    wp.launch(preread_overwrite_kernel, dim=n, inputs=[x], device=device)
            test.assertIn("has already been read from", f.getvalue())

        # conversely, with no pending reads, a mutating function must not
        # trigger false overwrite warnings across the two passes
        def forward_mutating(x):
            wp.launch(preread_overwrite_kernel, dim=x.size, inputs=[x], device=x.device)
            y = wp.zeros_like(x)
            wp.launch(preread_readout_kernel, dim=x.size, inputs=[x], outputs=[y], device=x.device)
            return y

        x = wp.array(np.arange(1, n + 1, dtype=np.float32), requires_grad=True, device=device)
        with contextlib.redirect_stderr(io.StringIO()) as f:
            passed = gradcheck(forward_mutating, inputs=[x], raise_exception=False, show_summary=False)
        test.assertTrue(passed)
        test.assertNotIn("has already been read from", f.getvalue())
    finally:
        wp.config.verify_autograd_array_access = saved_verify


def test_restore_inputs_on_exception(test, device):
    """Verify inputs are restored when the function or the check machinery raises."""
    # inputs must be restored even when the function raises after mutating them
    n = 4
    x = wp.array(np.arange(1, n + 1, dtype=np.float32), requires_grad=True, device=device)
    x0 = x.numpy().copy()

    def forward_raises(x):
        wp.launch(inplace_increment_kernel, dim=n, inputs=[x], device=device)
        raise RuntimeError("boom")

    for jacobian_function in (jacobian, jacobian_fd):
        with test.assertRaisesRegex(RuntimeError, "boom"):
            jacobian_function(forward_raises, inputs=[x])
        assert_np_equal(x.numpy(), x0)

    # a raise after a successful (mutating) evaluation exercises the
    # restoration on the non-function error paths
    def forward_mutates(x):
        wp.launch(inplace_increment_kernel, dim=n, inputs=[x], device=device)
        y = wp.zeros_like(x)
        wp.launch(square_readout_kernel, dim=n, inputs=[x], outputs=[y], device=device)
        return y

    for jacobian_function in (jacobian, jacobian_fd):
        with test.assertRaises(ValueError):
            jacobian_function(forward_mutates, inputs=[x], input_output_mask=[("bogus", 0)])
        assert_np_equal(x.numpy(), x0)


def test_gradcheck_tape_basic(test, device, dtype):
    a_3d = wp.array([((2.0, 0.0), (1.0, 0.0), (2.0, 0.0))], dtype=dtype, requires_grad=True, device=device)
    b_3d = wp.array([((3.0, 0.0), (1.0, 0.0), (2.0, 0.0))], dtype=dtype, requires_grad=True, device=device)
    c_3d = wp.array([((4.0, 0.0), (1.0, 0.0), (2.0, 0.0))], dtype=dtype, requires_grad=True, device=device)

    out1_3d = wp.array([((3.0, 0.0), (1.0, 0.0), (2.0, 0.0))], dtype=dtype, requires_grad=True, device=device)
    out2_3d = wp.array([((4.0, 0.0), (1.0, 0.0), (2.0, 0.0))], dtype=dtype, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch(kernel_3d, dim=a_3d.shape, inputs=[a_3d, b_3d, c_3d], outputs=[out1_3d, out2_3d], device=device)

    passed = gradcheck_tape(tape, raise_exception=False, show_summary=False)

    test.assertTrue(passed, f"gradcheck_tape failed for kernel_3d (dtype={dtype.__name__})")


def test_gradcheck_tape_mixed(test, device):
    a = wp.array([2.0, -1.0], dtype=wp.float32, requires_grad=True, device=device)
    b = wp.array([wp.vec3(3.0, 1.0, 2.0), wp.vec3(-4.0, -1.0, 0.0)], dtype=wp.vec3, requires_grad=True, device=device)
    out1 = wp.zeros(2, dtype=wp.vec2, requires_grad=True, device=device)
    out2 = wp.zeros(2, dtype=wp.quat, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch(kernel_mixed, dim=len(a), inputs=[a, b], outputs=[out1, out2], device=device)

    passed = gradcheck_tape(tape, raise_exception=False, show_summary=False)

    test.assertTrue(passed, "gradcheck_tape failed for kernel_mixed")


devices = get_test_devices()


class TestGradDebug(unittest.TestCase):
    @unittest.skipUnless(MATPLOTLIB_AVAILABLE, "Requires Matplotlib")
    def test_jacobian_plot_function(self):
        """Verify Jacobian plotting supports Python function pipelines."""
        self.addCleanup(plt.close, "all")

        for jacobian_function in (jacobian, jacobian_fd):
            with self.subTest(jacobian_function=jacobian_function.__name__):
                plt.close("all")
                a = wp.array([1.0, 2.0], dtype=wp.float32, requires_grad=True, device="cpu")

                with patch.object(plt, "show") as show:
                    jacobians = jacobian_function(
                        function_pipeline,
                        inputs=[a],
                        plot_jacobians=True,
                    )

                self.assertEqual(sorted(jacobians), [(0, 0)])
                figure = plt.gcf()
                self.assertEqual(figure.get_suptitle(), "function_pipeline kernel Jacobian")
                self.assertEqual(figure.axes[0].get_xlabel(), "a")
                self.assertEqual(figure.axes[0].get_ylabel(), "output_0")
                show.assert_called_once_with()

    @unittest.skipUnless(MATPLOTLIB_AVAILABLE, "Requires Matplotlib")
    def test_jacobian_plot_kernel(self):
        """Verify Jacobian plotting uses typed kernel metadata."""
        self.addCleanup(plt.close, "all")

        for jacobian_function in (jacobian, jacobian_fd):
            with self.subTest(jacobian_function=jacobian_function.__name__):
                plt.close("all")
                a = wp.array([2.0, -1.0], dtype=wp.float32, requires_grad=True, device="cpu")
                b = wp.array(
                    [wp.vec3(3.0, 1.0, 2.0), wp.vec3(-4.0, -1.0, 0.0)],
                    dtype=wp.vec3,
                    requires_grad=True,
                    device="cpu",
                )
                out1 = wp.zeros(2, dtype=wp.vec2, requires_grad=True, device="cpu")
                out2 = wp.zeros(2, dtype=wp.quat, requires_grad=True, device="cpu")

                with patch.object(plt, "show") as show:
                    jacobians = jacobian_function(
                        kernel_mixed,
                        dim=len(a),
                        inputs=[a, b],
                        outputs=[out1, out2],
                        input_output_mask=[("b", "out1"), ("a", "out2")],
                        plot_jacobians=True,
                    )

                self.assertEqual(sorted(jacobians), [(0, 1), (1, 0)])
                figure = plt.gcf()
                self.assertEqual(figure.get_suptitle(), "kernel_mixed kernel Jacobian")
                self.assertEqual(len(figure.axes), 5)
                axes = figure.axes[:4]
                self.assertFalse(axes[0].axison)
                self.assertTrue(axes[1].axison)
                self.assertEqual(axes[1].get_xlabel(), "b")
                self.assertEqual(axes[1].get_ylabel(), "out1")
                self.assertTrue(axes[2].axison)
                self.assertEqual(axes[2].get_xlabel(), "a")
                self.assertEqual(axes[2].get_ylabel(), "out2")
                self.assertFalse(axes[3].axison)
                self.assertEqual(axes[0].get_gridspec().get_width_ratios(), [2, 6])
                self.assertEqual(axes[0].get_gridspec().get_height_ratios(), [4, 8])
                show.assert_called_once_with()

    @unittest.skipUnless(MATPLOTLIB_AVAILABLE, "Requires Matplotlib")
    def test_gradcheck_plotting(self):
        """Verify gradient checks render both error matrices without layout warnings."""
        self.addCleanup(plt.close, "all")

        a = wp.array([1.0, 2.0], dtype=wp.float32, requires_grad=True, device="cpu")
        out = wp.zeros_like(a, requires_grad=True)

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            with patch.object(plt, "show") as show:
                passed = gradcheck(
                    jacobian_plot_scale_kernel,
                    dim=len(a),
                    inputs=[a],
                    outputs=[out],
                    plot_relative_error=True,
                    plot_absolute_error=True,
                    show_summary=False,
                )
            figures = [plt.figure(number) for number in plt.get_fignums()]
            for figure in figures:
                figure.canvas.draw()

        self.assertTrue(passed)
        self.assertEqual(
            [figure.get_suptitle() for figure in figures],
            [
                "jacobian_plot_scale_kernel kernel Jacobian relative error",
                "jacobian_plot_scale_kernel kernel Jacobian absolute error",
            ],
        )
        self.assertEqual(show.call_count, 2)

    @unittest.skipUnless(MATPLOTLIB_AVAILABLE, "Requires Matplotlib")
    def test_jacobian_plot_direct_kernel(self):
        """Verify direct kernel plotting preserves its public contract."""
        self.addCleanup(plt.close, "all")

        inputs = [wp.zeros((1, 1, 1), dtype=wp.float32, requires_grad=True, device="cpu") for _ in range(3)]
        jacobian_matrix = wp.array([[1.0]], dtype=wp.float32, device="cpu")

        with patch.object(plt, "show") as show:
            figure = jacobian_plot(
                {(0, 0): jacobian_matrix},
                kernel_3d,
                inputs=inputs,
                show_plot=False,
                show_colorbar=False,
            )

        self.assertEqual(figure.get_suptitle(), "kernel_3d kernel Jacobian")
        self.assertEqual(figure.axes[0].get_xlabel(), "a")
        self.assertEqual(figure.axes[0].get_ylabel(), "out1")
        self.assertEqual(figure.axes[0].get_gridspec().get_width_ratios(), [1])
        show.assert_not_called()

    @unittest.skipUnless(MATPLOTLIB_AVAILABLE, "Requires Matplotlib")
    def test_jacobian_plot_validation(self):
        """Reject incomplete metadata before constructing Jacobian figures.

        A displayed Jacobian key must resolve to an input label, input array
        dtype, and output label in the normalized metadata.
        """
        self.addCleanup(plt.close, "all")

        with self.assertRaisesRegex(ValueError, "inputs must be provided"):
            jacobian_plot({}, jacobian_plot_scale_kernel)

        empty_metadata = FunctionMetadata(
            key="empty",
            input_labels=[],
            output_labels=[],
            input_strides=[],
            output_strides=[],
            input_dtypes=[],
            output_dtypes=[],
        )
        self.assertIsNone(jacobian_plot({}, empty_metadata, show_plot=False))

        anonymous_metadata = FunctionMetadata(
            input_labels=["a"],
            output_labels=["output_0"],
            input_strides=[None],
            output_strides=[None],
            input_dtypes=[wp.float32],
            output_dtypes=[wp.float32],
        )
        jacobian_matrix = wp.array([[1.0]], dtype=wp.float32, device="cpu")
        figure = jacobian_plot(
            {(0, 0): jacobian_matrix},
            anonymous_metadata,
            show_plot=False,
            show_colorbar=False,
        )
        self.assertEqual(figure.get_suptitle(), "unknown kernel Jacobian")

        invalid_cases = [
            (
                "missing input label",
                FunctionMetadata(
                    key="malformed",
                    input_labels=[],
                    output_labels=["output_0"],
                    input_strides=[],
                    output_strides=[None],
                    input_dtypes=[],
                    output_dtypes=[wp.float32],
                ),
                "Jacobian input index 0",
            ),
            (
                "null input label",
                FunctionMetadata(
                    key="malformed",
                    input_labels=[None],
                    output_labels=["output_0"],
                    input_strides=[None],
                    output_strides=[None],
                    input_dtypes=[wp.float32],
                    output_dtypes=[wp.float32],
                ),
                "Jacobian input index 0: missing label",
            ),
            (
                "missing input dtype",
                FunctionMetadata(
                    key="malformed",
                    input_labels=["a"],
                    output_labels=["output_0"],
                    input_strides=[None],
                    output_strides=[None],
                    input_dtypes=[None],
                    output_dtypes=[wp.float32],
                ),
                "missing array dtype",
            ),
            (
                "generic input dtype",
                FunctionMetadata(
                    key="malformed",
                    input_labels=["a"],
                    output_labels=["output_0"],
                    input_strides=[None],
                    output_strides=[None],
                    input_dtypes=[Any],
                    output_dtypes=[wp.float32],
                ),
                "component count",
            ),
            (
                "missing output label",
                FunctionMetadata(
                    key="malformed",
                    input_labels=["a"],
                    output_labels=[],
                    input_strides=[None],
                    output_strides=[],
                    input_dtypes=[wp.float32],
                    output_dtypes=[],
                ),
                "Jacobian output index 0",
            ),
            (
                "null output label",
                FunctionMetadata(
                    key="malformed",
                    input_labels=["a"],
                    output_labels=[None],
                    input_strides=[None],
                    output_strides=[None],
                    input_dtypes=[wp.float32],
                    output_dtypes=[wp.float32],
                ),
                "Jacobian output index 0: missing label",
            ),
        ]
        for case, metadata, error in invalid_cases:
            with self.subTest(case=case):
                with self.assertRaisesRegex(ValueError, error):
                    jacobian_plot({(0, 0): jacobian_matrix}, metadata, show_plot=False)


for dtype in [wp.float32, wp.float64]:
    add_function_test(
        TestGradDebug, f"test_gradcheck_3d_{dtype.__name__}", test_gradcheck_3d, devices=devices, dtype=dtype
    )
    add_function_test(
        TestGradDebug,
        f"test_gradcheck_tape_basic_{dtype.__name__}",
        test_gradcheck_tape_basic,
        devices=devices,
        dtype=dtype,
    )
add_function_test(TestGradDebug, "test_jacobian_function_pipeline", test_jacobian_function_pipeline, devices=devices)
add_function_test(
    TestGradDebug,
    "test_jacobian_function_respects_module_backward_setting",
    test_jacobian_function_respects_module_backward_setting,
    devices=devices,
)
add_function_test(
    TestGradDebug,
    "test_jacobian_function_respects_kernel_backward_setting",
    test_jacobian_function_respects_kernel_backward_setting,
    devices=devices,
)
add_function_test(TestGradDebug, "test_gradcheck_mixed", test_gradcheck_mixed, devices=devices)
add_function_test(TestGradDebug, "test_gradcheck_mixed_precision", test_gradcheck_mixed_precision, devices=devices)
add_function_test(TestGradDebug, "test_gradcheck_nan", test_gradcheck_nan, devices=devices)
add_function_test(TestGradDebug, "test_gradcheck_incorrect", test_gradcheck_incorrect, devices=devices)
add_function_test(
    TestGradDebug, "test_jacobian_adjoint_reads_output", test_jacobian_adjoint_reads_output, devices=devices
)
add_function_test(TestGradDebug, "test_jacobian_inside_active_tape", test_jacobian_inside_active_tape, devices=devices)
add_function_test(TestGradDebug, "test_gradcheck_restore_inputs", test_gradcheck_restore_inputs, devices=devices)
add_function_test(
    TestGradDebug, "test_restore_inputs_direct_jacobian", test_restore_inputs_direct_jacobian, devices=devices
)
add_function_test(TestGradDebug, "test_restore_inputs_on_exception", test_restore_inputs_on_exception, devices=devices)
add_function_test(
    TestGradDebug,
    "test_restore_inputs_preserves_read_state",
    test_restore_inputs_preserves_read_state,
    devices=devices,
)
add_function_test(TestGradDebug, "test_gradcheck_tape_mixed", test_gradcheck_tape_mixed, devices=devices)
add_function_test(
    TestGradDebug,
    "test_jacobian_respects_effective_enable_backward",
    test_jacobian_respects_effective_enable_backward,
    devices=devices,
)
add_function_test(
    TestGradDebug,
    "test_gradcheck_tape_skips_effectively_disabled_kernels",
    test_gradcheck_tape_skips_effectively_disabled_kernels,
    devices=devices,
)
add_function_test(
    TestGradDebug,
    "test_jacobian_fd_allows_backward_disabled_kernels",
    test_jacobian_fd_allows_backward_disabled_kernels,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=False)
