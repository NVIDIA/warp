# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
import unittest

import warp as wp
from warp.tests.unittest_utils import *


def setUpModule():
    wp.config.verify_fp = True  # Enable checking floating-point values to be finite


def tearDownModule():
    wp.config.verify_fp = False


@wp.struct
class TestStruct:
    field: wp.float32


@wp.kernel(enable_backward=False)
def finite_kernel(foos: wp.array[TestStruct]):
    i = wp.tid()
    foos[i].field += wp.float32(1.0)


def test_finite(test, device):
    foos = wp.zeros((10,), dtype=TestStruct, device=device)

    wp.launch(
        kernel=finite_kernel,
        dim=(10,),
        inputs=[foos],
        device=device,
    )

    expected = TestStruct()
    expected.field = 1.0
    for f in foos.list():
        if f.field != expected.field:
            raise AssertionError(f"Unexpected result, got: {f} expected: {expected}")


@wp.kernel(enable_backward=False)
def slot_atomic_add_overflow_kernel(foos: wp.array[TestStruct]):
    foos[0].field += wp.float32(3.0e38)


@wp.kernel(enable_backward=False)
def slot_atomic_sub_overflow_kernel(foos: wp.array[TestStruct]):
    foos[0].field -= wp.float32(3.0e38)


def test_verify_fp_reports_composite_slot_overflow(test, device):
    """Report non-finite values produced by composite slot atomics."""
    if wp.config.mode == "debug":
        test.skipTest("verify_fp asserts before infinity warning checks in debug mode")

    if sys.platform == "win32":
        test.skipTest("Skipping test on Windows due to unreliable stdout capture")

    for op, kernel, initial in (
        ("add", slot_atomic_add_overflow_kernel, 3.0e38),
        ("sub", slot_atomic_sub_overflow_kernel, -3.0e38),
    ):
        with test.subTest(op=op):
            foo = TestStruct()
            foo.field = initial
            foos = wp.array([foo], dtype=TestStruct, device=device)

            capture = StdOutCapture()
            capture.begin()
            wp.launch(kernel=kernel, dim=1, inputs=[foos], device=device)
            wp.synchronize_device(device)
            output = capture.end()

            test.assertRegex(output, r"inf")


@wp.kernel(enable_backward=False)
def nan_kernel(foos: wp.array[TestStruct]):
    i = wp.tid()
    foos[i].field /= wp.float32(0.0)  # Division by zero produces Not-a-Number (NaN)


def test_nan(test, device):
    if wp.config.mode == "debug":
        test.skipTest("verify_fp asserts before NaN warning checks in debug mode")

    if sys.platform == "win32":
        test.skipTest("Skipping test on Windows due to unreliable stdout capture")

    foos = wp.zeros((10,), dtype=TestStruct, device=device)

    capture = StdOutCapture()
    capture.begin()

    wp.launch(
        kernel=nan_kernel,
        dim=(10,),
        inputs=[foos],
        device=device,
    )
    wp.synchronize()

    output = capture.end()

    # Check that the output contains warnings about "nan" being produced.
    test.assertRegex(output, r"nan")


@wp.kernel
def rsqrt_kernel(x: wp.array[float], out: wp.array[float], mask_nonfinite: bool):
    i = wp.tid()
    r = wp.rsqrt(x[i])
    if mask_nonfinite:
        out[i] = float(wp.isfinite(r))
    else:
        out[i] = r


def test_verify_fp_reports_rsqrt(test, device):
    """Report invalid inputs even when the kernel masks the non-finite results."""
    if wp.config.mode == "debug" or sys.platform == "win32":
        test.skipTest("Requires release mode and reliable stdout capture")

    x = wp.array([0.0, -1.0], dtype=float, device=device)
    out = wp.empty_like(x)
    capture = StdOutCapture()
    capture.begin()
    try:
        wp.launch(rsqrt_kernel, len(x), inputs=[x, out, True], device=device)
        wp.synchronize_device(device)
    finally:
        output = capture.end()
    test.assertIn("rsqrt(0.000000)", output)
    test.assertIn("rsqrt(-1.000000)", output)


def test_verify_fp_reports_rsqrt_adjoint(test, device):
    """Report a non-finite accumulated adjoint for a positive input."""
    if wp.config.mode == "debug" or sys.platform == "win32":
        test.skipTest("Requires release mode and reliable stdout capture")

    x = wp.array([2.0**-100], dtype=float, device=device, requires_grad=True)
    out = wp.empty_like(x)
    with wp.Tape() as tape:
        wp.launch(rsqrt_kernel, len(x), inputs=[x, out, False], device=device)
    capture = StdOutCapture()
    capture.begin()
    try:
        tape.backward(grads={out: wp.ones_like(out)})
        wp.synchronize_device(device)
    finally:
        output = capture.end()
    test.assertIn("adj_rsqrt(", output)


@wp.kernel
def expm1_kernel(x: wp.array[wp.float16], out: wp.array[wp.float16]):
    out[0] = wp.expm1(x[0])


def test_verify_fp_reports_expm1_overflow(test, device):
    """Report overflow when the value and its gradient are rounded to float16."""
    if wp.config.mode == "debug" or sys.platform == "win32":
        test.skipTest("Requires release mode and reliable stdout capture")

    x = wp.array([12.0], dtype=wp.float16, device=device, requires_grad=True)
    out = wp.empty_like(x)
    capture = StdOutCapture()
    capture.begin()
    try:
        with wp.Tape() as tape:
            wp.launch(expm1_kernel, 1, inputs=[x], outputs=[out], device=device)
        tape.backward(loss=out)
        wp.synchronize_device(device)
    finally:
        output = capture.end()
    test.assertIn("expm1(12.000000) = inf", output)
    test.assertIn("adj_expm1(", output)


devices = get_test_devices()


class TestVerifyFP(unittest.TestCase):
    pass


add_function_test(TestVerifyFP, "test_finite", test_finite, devices=devices)
add_function_test(
    TestVerifyFP,
    "test_verify_fp_reports_composite_slot_overflow",
    test_verify_fp_reports_composite_slot_overflow,
    devices=devices,
    check_output=False,
)
add_function_test(TestVerifyFP, "test_nan", test_nan, devices=devices, check_output=False)
add_function_test(
    TestVerifyFP, "test_verify_fp_reports_rsqrt", test_verify_fp_reports_rsqrt, devices=devices, check_output=False
)
add_function_test(
    TestVerifyFP,
    "test_verify_fp_reports_rsqrt_adjoint",
    test_verify_fp_reports_rsqrt_adjoint,
    devices=devices,
    check_output=False,
)
add_function_test(
    TestVerifyFP,
    "test_verify_fp_reports_expm1_overflow",
    test_verify_fp_reports_expm1_overflow,
    devices=devices,
    check_output=False,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
