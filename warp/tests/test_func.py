# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc
import inspect
import math
import subprocess
import sys
import tempfile
import unittest
import weakref
from pathlib import Path
from typing import Any, get_overloads

import numpy as np

import warp as wp
from warp.sparse import bsr_row_index
from warp.tests.unittest_utils import *


@wp.func
def sqr(x: float):
    return x * x


# test nested user function calls
# and explicit return type hints
@wp.func
def cube(x: float) -> float:
    return sqr(x) * x


@wp.func
def custom(x: int):
    return x + 1


@wp.func
def custom(x: float):
    return x + 1.0


@wp.func
def custom(x: wp.vec3):
    return x + wp.vec3(1.0, 0.0, 0.0)


@wp.func
def noreturn(x: wp.vec3):
    x = x + wp.vec3(0.0, 1.0, 0.0)

    wp.expect_eq(x, wp.vec3(1.0, 1.0, 0.0))


@wp.kernel
def test_overload_func():
    # tests overloading a custom @wp.func

    i = custom(1)
    f = custom(1.0)
    v = custom(wp.vec3(1.0, 0.0, 0.0))

    wp.expect_eq(i, 2)
    wp.expect_eq(f, 2.0)
    wp.expect_eq(v, wp.vec3(2.0, 0.0, 0.0))

    noreturn(wp.vec3(1.0, 0.0, 0.0))


@wp.func
def foo(x: int):
    # This shouldn't be picked up.
    return x * 2


@wp.func
def foo(x: int):
    return x * 3


@wp.kernel
def test_override_func():
    i = foo(1)
    wp.expect_eq(i, 3)


def test_func_closure_capture(test, device):
    def make_closure_kernel(func):
        def closure_kernel_fn(data: wp.array[float], expected: float):
            f = func(data[wp.tid()])
            wp.expect_eq(f, expected)

        return wp.Kernel(func=closure_kernel_fn)

    sqr_closure = make_closure_kernel(sqr)
    cube_closure = make_closure_kernel(cube)

    data = wp.array([2.0], dtype=float, device=device)
    expected_sqr = 4.0
    expected_cube = 8.0

    wp.launch(sqr_closure, dim=data.shape, inputs=[data, expected_sqr], device=device)
    wp.launch(cube_closure, dim=data.shape, inputs=[data, expected_cube], device=device)


@wp.func
def test_func(param1: wp.int32, param2: wp.int32, param3: wp.int32) -> wp.float32:
    return 1.0


@wp.kernel
def test_return_kernel(test_data: wp.array[wp.float32]):
    tid = wp.tid()
    test_data[tid] = wp.lerp(test_func(0, 1, 2), test_func(0, 1, 2), 0.5)


def test_return_func(test, device):
    test_data = wp.zeros(100, dtype=wp.float32, device=device)
    wp.launch(kernel=test_return_kernel, dim=test_data.size, inputs=[test_data], device=device)


@wp.func
def multi_valued_func(a: wp.float32, b: wp.float32):
    return a + b, a - b, a * b, a / b


def test_multi_valued_func(test, device):
    @wp.kernel(module="unique")
    def test_multi_valued_kernel(test_data1: wp.array[wp.float32], test_data2: wp.array[wp.float32]):
        tid = wp.tid()
        d1, d2 = test_data1[tid], test_data2[tid]
        a, b, c, d = multi_valued_func(d1, d2)
        wp.expect_eq(a, d1 + d2)
        wp.expect_eq(b, d1 - d2)
        wp.expect_eq(c, d1 * d2)
        wp.expect_eq(d, d1 / d2)

    test_data1 = wp.array(np.arange(100), dtype=wp.float32, device=device)
    test_data2 = wp.array(np.arange(100, 0, -1), dtype=wp.float32, device=device)
    wp.launch(kernel=test_multi_valued_kernel, dim=test_data1.size, inputs=[test_data1, test_data2], device=device)


@wp.kernel
def test_func_defaults():
    # test default as expected
    wp.expect_near(1.0, 1.0 + 1.0e-6)

    # test that changing tolerance still works
    wp.expect_near(1.0, 1.1, 0.5)


@wp.func
def sign(x: float):
    return 123.0


@wp.kernel
def test_builtin_shadowing():
    wp.expect_eq(sign(1.23), 123.0)


@wp.func
def user_func_with_defaults(a: int = 123, b: int = 234) -> int:
    return a + b


@wp.kernel
def user_func_with_defaults_kernel():
    a = user_func_with_defaults()
    wp.expect_eq(a, 357)

    b = user_func_with_defaults(111)
    wp.expect_eq(b, 345)

    c = user_func_with_defaults(111, 222)
    wp.expect_eq(c, 333)

    d = user_func_with_defaults(a=111)
    wp.expect_eq(d, 345)

    e = user_func_with_defaults(b=111)
    wp.expect_eq(e, 234)


def test_user_func_with_defaults(test, device):
    wp.launch(user_func_with_defaults_kernel, dim=1, device=device)

    a = user_func_with_defaults()
    assert a == 357

    b = user_func_with_defaults(111)
    assert b == 345

    c = user_func_with_defaults(111, 222)
    assert c == 333

    d = user_func_with_defaults(a=111)
    assert d == 345

    e = user_func_with_defaults(b=111)
    assert e == 234


@wp.func
def user_func_return_multiple_values(a: int, b: float) -> tuple[int, float]:
    return a + a, b * b


@wp.kernel
def test_user_func_return_multiple_values():
    a, b = user_func_return_multiple_values(123, 234.0)
    wp.expect_eq(a, 246)
    wp.expect_eq(b, 54756.0)


@wp.func
def user_func_overload(
    b: wp.array[Any],
    i: int,
):
    return b[i] * 2.0


@wp.kernel
def user_func_overload_resolution_kernel(
    a: wp.array[Any],
    b: wp.array[Any],
):
    i = wp.tid()
    a[i] = user_func_overload(b, i)


def test_user_func_overload_resolution(test, device):
    a0 = wp.array((1, 2, 3), dtype=wp.vec3)
    b0 = wp.array((2, 3, 4), dtype=wp.vec3)

    a1 = wp.array((5,), dtype=float)
    b1 = wp.array((6,), dtype=float)

    wp.launch(user_func_overload_resolution_kernel, a0.shape, (a0, b0))
    wp.launch(user_func_overload_resolution_kernel, a1.shape, (a1, b1))

    assert_np_equal(a0.numpy()[0], (4, 6, 8))
    assert a1.numpy()[0] == 12


@wp.func
def user_func_return_none() -> None:
    pass


@wp.kernel
def test_return_annotation_none() -> None:
    user_func_return_none()


@wp.func
def divide_by_zero(x: float):
    return x / 0.0


@wp.func
def normalize_vector(vec_a: wp.vec3):
    return wp.normalize(vec_a)


@wp.func
def divide_float64(x: wp.float64):
    return x / wp.float64(1.23)


@wp.func
def get_array_len(arr: wp.array[wp.float32]):
    return len(arr)


@wp.func
def square(x: float):
    return x * x


@wp.func
def grad_func(x: float):
    dsquare_dx = wp.grad(square)(x)
    return x + dsquare_dx


@wp.kernel(enable_backward=False)
def grad_kernel(
    x: wp.array[float],
    y: wp.array[float],
    grad_x: wp.array[float],
    grad_atan2_y: wp.array[float],
    grad_atan2_x: wp.array[float],
    z: wp.array[float],
):
    tid = wp.tid()

    grad_x[tid] = wp.grad(square)(x[tid])

    grad_square = wp.grad(square)
    wp.expect_eq(grad_square(x[tid]), wp.grad(square)(x[tid]))

    grad_x[tid] = grad_square(x[tid])

    b, a = wp.grad(wp.atan2)(y[tid], x[tid])
    grad_atan2_y[tid] = b
    grad_atan2_x[tid] = a

    z[tid] = grad_func(x[tid])


def test_grad(test, device):
    """Test that warp.grad() allows computing gradients in forward code."""

    n = 10
    x_np = np.arange(n, dtype=np.float32)
    x = wp.array(x_np, dtype=float, device=device)
    y = wp.ones(n, dtype=float, device=device)
    grad_x = wp.zeros(n, dtype=float, device=device)
    grad_atan2_y = wp.zeros(n, dtype=float, device=device)
    grad_atan2_x = wp.zeros(n, dtype=float, device=device)
    z = wp.zeros(n, dtype=float, device=device)

    wp.launch(grad_kernel, dim=n, inputs=[x, y, grad_x, grad_atan2_y, grad_atan2_x, z], device=device)

    # Check gradient of square: d(x^2)/dx = 2*x
    assert_np_equal(grad_x.numpy(), 2.0 * np.arange(n, dtype=np.float32))

    # Check gradients of atan2(y, x) where y=1, x varies:
    #   d/dy = x / (x^2 + y^2) = x / (x^2 + 1)
    #   d/dx = -y / (x^2 + y^2) = -1 / (x^2 + 1)
    expected_grad_atan2_y = x_np / (x_np**2 + 1)
    expected_grad_atan2_x = -1.0 / (x_np**2 + 1)
    assert_np_equal(grad_atan2_y.numpy(), expected_grad_atan2_y, tol=1e-5)
    assert_np_equal(grad_atan2_x.numpy(), expected_grad_atan2_x, tol=1e-5)

    # Check gradient of square called in a custom function
    assert_np_equal(z.numpy(), 3.0 * x_np)


@wp.func
def calls_grad_func(x: float):
    return 2.0 * grad_func(x)


@wp.func
def calls_grad_func_caller(x: float):
    return calls_grad_func(x) + x


@wp.kernel
def grad_caller_kernel(x: wp.array[float], y: wp.array[float]):
    tid = wp.tid()
    y[tid] = calls_grad_func_caller(x[tid]) + x[tid] * x[tid]


def test_grad_in_called_func(test, device):
    """Callers of a wp.grad() user compile in a differentiable kernel.

    They come after the adjoints, directly or through other functions, and keep adjoints of their own.
    """
    n = 4
    x_np = np.arange(n, dtype=np.float32)
    x = wp.array(x_np, dtype=float, device=device, requires_grad=True)
    y = wp.zeros(n, dtype=float, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        wp.launch(grad_caller_kernel, dim=n, inputs=[x, y], device=device)
    # 2 * (x + 2x) + x + x^2
    assert_np_equal(y.numpy(), 7.0 * x_np + x_np**2, tol=1e-5)

    tape.backward(grads={y: wp.ones(n, dtype=float, device=device)})
    # A wp.grad() call contributes no reverse part, so only + x and + x^2 are differentiated.
    assert_np_equal(x.grad.numpy(), 1.0 + 2.0 * x_np, tol=1e-5)


@wp.func
def plus_grad_func(x: float):
    return x + grad_func(x)


@wp.func
def grad_of_grad_func_caller(x: float):
    return wp.grad(plus_grad_func)(x)


@wp.kernel(enable_backward=False)
def nested_grad_kernel(x: wp.array[float], y: wp.array[float]):
    tid = wp.tid()
    y[tid] = grad_of_grad_func_caller(x[tid])


def test_nested_grad(test, device):
    """wp.grad() of a function that calls a wp.grad() user: its adjoint precedes the caller."""
    n = 4
    x = wp.array(np.arange(n, dtype=np.float32), dtype=float, device=device)
    y = wp.zeros(n, dtype=float, device=device)
    wp.launch(nested_grad_kernel, dim=n, inputs=[x, y], device=device)
    # d/dx (x + grad_func(x)): grad_func uses wp.grad(), so calls into it have no reverse part and
    # only the + x term is differentiated.
    assert_np_equal(y.numpy(), np.full(n, 1.0, dtype=np.float32), tol=1e-5)


@wp.func
def cubed(x: float):
    return x * x * x


@wp.func_replay(cubed)
def replay_cubed(x: float):
    # A replay that uses wp.grad(): it is emitted in pass 3, yet callers' adjoints call it.
    return x * x * x + 0.0 * wp.grad(square)(x)


@wp.func
def cubed_plus_grad_func(x: float):
    return cubed(x) + grad_func(x)


@wp.kernel
def replay_with_grad_kernel(x: wp.array[float], y: wp.array[float]):
    tid = wp.tid()
    y[tid] = cubed_plus_grad_func(x[tid])


def test_replay_using_grad(test, device):
    """A custom replay function that uses wp.grad() precedes the adjoints that replay it."""
    n = 4
    x_np = np.arange(n, dtype=np.float32)
    x = wp.array(x_np, dtype=float, device=device, requires_grad=True)
    y = wp.zeros(n, dtype=float, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        wp.launch(replay_with_grad_kernel, dim=n, inputs=[x, y], device=device)
    assert_np_equal(y.numpy(), x_np**3 + 3.0 * x_np, tol=1e-5)
    tape.backward(grads={y: wp.ones(n, dtype=float, device=device)})
    # Only cubed is differentiated: calls into a wp.grad() user have no reverse part.
    assert_np_equal(x.grad.numpy(), 3.0 * x_np**2, tol=1e-4)


@wp.func
def scaled_by(op: wp.Function, x: float, scale: float):
    return op(x) * scale


@wp.func
def safe_sqrt(x: float):
    return wp.sqrt(x)


@wp.func_grad(safe_sqrt)
def adj_safe_sqrt(x: float, adj_ret: float):
    # Use wp.grad() inside a custom gradient function
    if x > 0.0:
        wp.adjoint[x] += wp.grad(wp.sqrt)(x) * adj_ret


@wp.kernel
def safe_sqrt_kernel(x: wp.array[float], y: wp.array[float]):
    tid = wp.tid()
    y[tid] = safe_sqrt(x[tid])


def test_grad_in_func_grad(test, device):
    """Test that warp.grad() can be used inside a @wp.func_grad function."""

    x_np = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    x = wp.array(x_np, dtype=float, device=device, requires_grad=True)
    y = wp.zeros_like(x, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch(safe_sqrt_kernel, x.shape, inputs=[x, y], device=device)

    tape.backward(grads={y: wp.array(np.ones(x.shape), dtype=float, device=device)})

    # The gradient of sqrt(x) is 1/(2*sqrt(x)) = 0.5/sqrt(x)
    expected_grad = 0.5 / np.sqrt(x_np)
    assert_np_equal(x.grad.numpy(), expected_grad, tol=1e-5)


class TestFunc(unittest.TestCase):
    def test_grad_handle_specialization_cache(self):
        """Recompile a kernel when a saved wp.grad() handle receives a different function argument."""

        def make_kernel(op):
            @wp.kernel(enable_backward=False, module="unique")
            def evaluate(out: wp.array[float]):
                handle = wp.grad(scaled_by)
                dx, ds = handle(op, 2.0, 3.0)
                out[0] = dx
                out[1] = ds

            return evaluate

        def make_unpacking_kernel(op):
            @wp.kernel(enable_backward=False, module="unique")
            def evaluate(out: wp.array[float]):
                handle, _square_grad = wp.grad(scaled_by), wp.grad(square)
                dx, ds = handle(op, 2.0, 3.0)
                out[0] = dx
                out[1] = ds

            return evaluate

        def make_handle_alias_kernel(op):
            @wp.kernel(enable_backward=False, module="unique")
            def evaluate(out: wp.array[float]):
                handle = wp.grad(scaled_by)
                first, _square_grad = handle, wp.grad(square)
                second = first
                dx, ds = second(op, 2.0, 3.0)
                out[0] = dx
                out[1] = ds

            return evaluate

        def make_target_alias_kernel(op):
            @wp.kernel(enable_backward=False, module="unique")
            def evaluate(out: wp.array[float]):
                target = scaled_by
                handle = wp.grad(target)
                dx, ds = handle(op, 2.0, 3.0)
                out[0] = dx
                out[1] = ds

            return evaluate

        out = wp.empty(2, dtype=float, device="cpu")
        for make in (make_kernel, make_unpacking_kernel, make_handle_alias_kernel, make_target_alias_kernel):
            for op, expected in ((square, [12.0, 4.0]), (cube, [36.0, 8.0])):
                with self.subTest(kernel=make.__name__, op=op.key):
                    wp.launch(make(op), dim=1, inputs=[out], device="cpu")
                    np.testing.assert_array_equal(out.numpy(), expected)

    def test_function_alias_specialization_cache(self):
        """Recompile a kernel when a call through a local function alias receives a different function argument."""

        def make_kernel(op):
            @wp.kernel(enable_backward=False, module="unique")
            def evaluate(out: wp.array[float]):
                target = scaled_by
                alias = target
                out[0] = alias(op, 2.0, 3.0)

            return evaluate

        out = wp.empty(1, dtype=float, device="cpu")
        for op, expected in ((square, 12.0), (cube, 24.0)):
            with self.subTest(op=op.key):
                wp.launch(make_kernel(op), dim=1, inputs=[out], device="cpu")
                np.testing.assert_array_equal(out.numpy(), [expected])

    def test_captured_function_specialization_cache(self):
        """Recompile a kernel when a captured function changes, also when the kernel names every candidate."""

        def make_saved_handles_kernel(op):
            @wp.kernel(enable_backward=False, module="unique")
            def evaluate(out: wp.array[float]):
                _grad_square = wp.grad(square)
                _grad_cube = wp.grad(cube)
                out[0] = scaled_by(op, 2.0, 1.0)

            return evaluate

        def make_function_argument_kernel(op):
            @wp.kernel(enable_backward=False, module="unique")
            def evaluate(out: wp.array[float]):
                a = square(1.0)
                b = cube(1.0)
                out[0] = scaled_by(op, 2.0, 1.0) + 0.0 * (a + b)

            return evaluate

        def make_captured_call_kernel(op):
            @wp.kernel(enable_backward=False, module="unique")
            def evaluate(out: wp.array[float]):
                a = square(1.0)
                b = cube(1.0)
                out[0] = op(2.0) + 0.0 * (a + b)

            return evaluate

        def make_captured_handle_kernel(op):
            handle = wp.grad(op)

            @wp.kernel(enable_backward=False, module="unique")
            def evaluate(out: wp.array[float]):
                a = square(1.0)
                b = cube(1.0)
                out[0] = handle(2.0) + 0.0 * (a + b)

            return evaluate

        out = wp.empty(1, dtype=float, device="cpu")
        for make, expected_values in (
            (make_saved_handles_kernel, (4.0, 8.0)),
            (make_function_argument_kernel, (4.0, 8.0)),
            (make_captured_call_kernel, (4.0, 8.0)),
            (make_captured_handle_kernel, (4.0, 12.0)),
        ):
            for op, expected in zip((square, cube), expected_values, strict=True):
                with self.subTest(kernel=make.__name__, op=op.key):
                    wp.launch(make(op), dim=1, inputs=[out], device="cpu")
                    np.testing.assert_array_equal(out.numpy(), [expected])

    def test_captured_default_specialization_cache(self):
        """Recompile a kernel when a default argument of a function it uses changes."""

        def make_apply(op):
            @wp.func(module="unique")
            def apply(x: float, op: wp.Function = op):
                return op(x)

            return apply

        def make_scaled(scale):
            @wp.func(module="unique")
            def scaled(x: float, scale: float = scale):
                return x * scale

            return scaled

        def make_handle_kernel(op):
            apply = make_apply(op)

            @wp.kernel(enable_backward=False, module="unique")
            def evaluate(out: wp.array[float]):
                handle = wp.grad(apply)
                out[0] = handle(2.0)

            return evaluate

        def make_call_kernel(op):
            apply = make_apply(op)

            @wp.kernel(enable_backward=False, module="unique")
            def evaluate(out: wp.array[float]):
                a = square(1.0)
                b = cube(1.0)
                out[0] = apply(2.0) + 0.0 * (a + b)

            return evaluate

        def make_value_kernel(scale):
            scaled = make_scaled(scale)

            @wp.kernel(enable_backward=False, module="unique")
            def evaluate(out: wp.array[float]):
                out[0] = scaled(2.0)

            return evaluate

        out = wp.empty(1, dtype=float, device="cpu")
        for make, defaults, expected_values in (
            (make_handle_kernel, (square, cube), (4.0, 12.0)),
            (make_call_kernel, (square, cube), (4.0, 8.0)),
            (make_value_kernel, (3.0, 5.0), (6.0, 10.0)),
        ):
            for default, expected in zip(defaults, expected_values, strict=True):
                with self.subTest(kernel=make.__name__, default=getattr(default, "key", default)):
                    wp.launch(make(default), dim=1, inputs=[out], device="cpu")
                    np.testing.assert_array_equal(out.numpy(), [expected])

    def test_uncompilable_default_is_hashed_by_type(self):
        """Hash a default that no call can compile in by its type, without calling its ``__repr__``."""

        class Unprintable:
            def __repr__(self):
                raise RuntimeError("module hashing must not call __repr__")

        def make_kernel(default):
            @wp.func(module="unique")
            def scaled(x: float, scale: float = default):
                return x * scale

            @wp.kernel(enable_backward=False, module="unique")
            def evaluate(out: wp.array[float]):
                out[0] = scaled(2.0, 4.0)

            return evaluate

        first = make_kernel(Unprintable())
        second = make_kernel(Unprintable())

        # The two defaults live at different addresses, which must not reach the hash.
        self.assertEqual(first.module.name, second.module.name)

        out = wp.empty(1, dtype=float, device="cpu")
        wp.launch(first, dim=1, inputs=[out], device="cpu")
        np.testing.assert_array_equal(out.numpy(), [8.0])

    def test_string_default_specialization_cache(self):
        """Recompile a kernel when a string default of a function it uses changes."""

        def make_kernel(first, second):
            @wp.func(module="unique")
            def report(x: float, a: str = first, b: str = second):
                print(a)
                print(b)
                return x

            @wp.kernel(enable_backward=False, module="unique")
            def evaluate(out: wp.array[float]):
                out[0] = report(1.0)

            return evaluate

        # The last two pairs differ only in where the first default ends: "bstr:" is the name of
        # the second parameter followed by the tag that the hash gives a string default.
        defaults = (("first", "z"), ("x", "ybstr:z"), ("xbstr:y", "z"))
        kernels = [make_kernel(first, second) for first, second in defaults]

        # A string default compiles into the caller as a literal, so the kernels differ.
        self.assertEqual(len({kernel.module.name for kernel in kernels}), len(kernels))

        if sys.platform == "win32":
            # stdout capture is unreliable there
            return

        out = wp.empty(1, dtype=float, device="cpu")
        for kernel, expected in zip(kernels, defaults, strict=True):
            # load first, so that the capture holds only what the kernel prints
            wp.load_module(kernel.module, device="cpu")
            capture = StdOutCapture()
            capture.begin()
            try:
                wp.launch(kernel, dim=1, inputs=[out], device="cpu")
            finally:
                printed = capture.end()
            self.assertEqual(tuple(printed.split()), expected)

    def test_func_decorator_does_not_retain_caller(self):
        """Release unrelated caller objects without relying on cyclic collection."""

        class CallerState:
            pass

        def register_function(parameterized):
            if parameterized:

                @wp.func()
                def identity(x: float) -> float:
                    return x
            else:

                @wp.func
                def identity(x: float) -> float:
                    return x

            return identity

        def discard_caller_state(parameterized):
            caller_state = CallerState()
            register_function(parameterized)
            return weakref.ref(caller_state)

        gc_enabled = gc.isenabled()
        gc.disable()
        try:
            for parameterized in (False, True):
                with self.subTest(parameterized=parameterized):
                    caller_state_ref = discard_caller_state(parameterized)
                    self.assertIsNone(caller_state_ref())
        finally:
            if gc_enabled:
                gc.enable()

    def test_user_func_export(self):
        """Call overloaded user-defined functions from Python."""
        i = custom(1)
        f = custom(1.0)
        v = custom(wp.vec3(1.0, 0.0, 0.0))

        self.assertEqual(i, 2)
        self.assertEqual(f, 2.0)
        assert_np_equal(np.array([*v]), np.array([2.0, 0.0, 0.0]))

    def test_native_func_export(self):
        """Call native functions from Python."""

        q = wp.quat(0.0, 0.0, 0.0, 1.0)
        assert_np_equal(np.array([*q]), np.array([0.0, 0.0, 0.0, 1.0]))

        r = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 2.0)
        assert_np_equal(np.array([*r]), np.array([0.8414709568023682, 0.0, 0.0, 0.5403022170066833]), tol=1.0e-3)

        q = wp.quat(1.0, 2.0, 3.0, 4.0)
        q = wp.normalize(q) * 2.0
        assert_np_equal(
            np.array([*q]),
            np.array([0.18257418274879456, 0.3651483654975891, 0.547722578048706, 0.7302967309951782]) * 2.0,
            tol=1.0e-3,
        )

        v2 = wp.vec2(1.0, 2.0)
        v2 = wp.normalize(v2) * 2.0
        assert_np_equal(np.array([*v2]), np.array([0.4472135901451111, 0.8944271802902222]) * 2.0, tol=1.0e-3)

        v3 = wp.vec3(1.0, 2.0, 3.0)
        v3 = wp.normalize(v3) * 2.0
        assert_np_equal(
            np.array([*v3]), np.array([0.26726123690605164, 0.5345224738121033, 0.8017836809158325]) * 2.0, tol=1.0e-3
        )

        v4 = wp.vec4(1.0, 2.0, 3.0, 4.0)
        v4 = wp.normalize(v4) * 2.0
        assert_np_equal(
            np.array([*v4]),
            np.array([0.18257418274879456, 0.3651483654975891, 0.547722578048706, 0.7302967309951782]) * 2.0,
            tol=1.0e-3,
        )

        v = wp.vec2(0.0)
        v += wp.vec2(1.0, 1.0)
        assert v == wp.vec2(1.0, 1.0)
        v -= wp.vec2(1.0, 1.0)
        assert v == wp.vec2(0.0, 0.0)
        v = wp.vec2(2.0, 2.0) - wp.vec2(1.0, 1.0)
        assert v == wp.vec2(1.0, 1.0)
        v *= 2.0
        assert v == wp.vec2(2.0, 2.0)
        v = v * 2.0
        assert v == wp.vec2(4.0, 4.0)
        v = v / 2.0
        assert v == wp.vec2(2.0, 2.0)
        v /= 2.0
        assert v == wp.vec2(1.0, 1.0)
        v = -v
        assert v == wp.vec2(-1.0, -1.0)
        v = +v
        assert v == wp.vec2(-1.0, -1.0)

        m22 = wp.mat22(1.0, 2.0, 3.0, 4.0)
        m22 = m22 + m22

        self.assertEqual(m22[1, 1], 8.0)
        self.assertEqual(str(m22), "[[2.0, 4.0],\n [6.0, 8.0]]")

        t = wp.transform(
            wp.vec3(1.0, 2.0, 3.0),
            wp.quat(4.0, 5.0, 6.0, 7.0),
        )
        self.assertSequenceEqual(t, (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0))
        self.assertSequenceEqual(
            t * wp.transform(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0), (396.0, 432.0, 720.0, 56.0, 70.0, 84.0, -28.0)
        )
        self.assertSequenceEqual(
            t * wp.transform((1.0, 2.0, 3.0), (4.0, 5.0, 6.0, 7.0)), (396.0, 432.0, 720.0, 56.0, 70.0, 84.0, -28.0)
        )

        t = wp.transform()
        self.assertSequenceEqual(t, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))

        t = wp.transform(p=(1.0, 2.0, 3.0), q=(4.0, 5.0, 6.0, 7.0))
        self.assertSequenceEqual(t, (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0))

        t = wp.transform(q=(4.0, 5.0, 6.0, 7.0), p=(1.0, 2.0, 3.0))
        self.assertSequenceEqual(t, (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0))

        t = wp.transform((1.0, 2.0, 3.0), q=(4.0, 5.0, 6.0, 7.0))
        self.assertSequenceEqual(t, (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0))

        t = wp.transform(p=(1.0, 2.0, 3.0))
        self.assertSequenceEqual(t, (1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0))

        t = wp.transform(q=(4.0, 5.0, 6.0, 7.0))
        self.assertSequenceEqual(t, (0.0, 0.0, 0.0, 4.0, 5.0, 6.0, 7.0))

        t = wp.transform((1.0, 2.0, 3.0), (4.0, 5.0, 6.0, 7.0))
        self.assertSequenceEqual(t, (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0))

        t = wp.transform(p=wp.vec3(1.0, 2.0, 3.0), q=wp.quat(4.0, 5.0, 6.0, 7.0))
        self.assertSequenceEqual(t, (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0))

        t = wp.transform(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0)
        self.assertSequenceEqual(t, (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0))

        t = wp.transform(wp.transform(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0))
        self.assertSequenceEqual(t, (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0))

        t = wp.transform(*wp.transform(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0))
        self.assertSequenceEqual(t, (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0))

        transformf = wp.types.transformation(dtype=float)

        t = wp.transformf((1.0, 2.0, 3.0), (4.0, 5.0, 6.0, 7.0))
        self.assertSequenceEqual(
            t + transformf((2.0, 3.0, 4.0), (5.0, 6.0, 7.0, 8.0)),
            (3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0),
        )
        self.assertSequenceEqual(
            t - transformf((2.0, 3.0, 4.0), (5.0, 6.0, 7.0, 8.0)),
            (-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0),
        )

        with self.assertRaisesRegex(
            TypeError,
            r"^got an unexpected keyword argument 'pos'$",
        ):
            wp.transform(pos=wp.vec3(), rot=wp.quat())

        f = wp.sin(math.pi * 0.5)
        self.assertAlmostEqual(f, 1.0, places=3)

        m = wp.mat22(0.0, 0.0, 0.0, 0.0)
        m += wp.mat22(1.0, 1.0, 1.0, 1.0)
        assert m == wp.mat22(1.0, 1.0, 1.0, 1.0)
        m -= wp.mat22(1.0, 1.0, 1.0, 1.0)
        assert m == wp.mat22(0.0, 0.0, 0.0, 0.0)
        m = wp.mat22(2.0, 2.0, 2.0, 2.0) - wp.mat22(1.0, 1.0, 1.0, 1.0)
        assert m == wp.mat22(1.0, 1.0, 1.0, 1.0)
        m *= 2.0
        assert m == wp.mat22(2.0, 2.0, 2.0, 2.0)
        m = m * 2.0
        assert m == wp.mat22(4.0, 4.0, 4.0, 4.0)
        m = m / 2.0
        assert m == wp.mat22(2.0, 2.0, 2.0, 2.0)
        m /= 2.0
        assert m == wp.mat22(1.0, 1.0, 1.0, 1.0)
        m = -m
        assert m == wp.mat22(-1.0, -1.0, -1.0, -1.0)
        m = +m
        assert m == wp.mat22(-1.0, -1.0, -1.0, -1.0)
        m = m * m
        assert m == wp.mat22(2.0, 2.0, 2.0, 2.0)

    def test_native_function_error_resolution(self):
        a = wp.mat22f(1.0, 2.0, 3.0, 4.0)
        b = wp.mat22d(1.0, 2.0, 3.0, 4.0)
        with self.assertRaisesRegex(
            RuntimeError,
            r"^Couldn't find a function 'mul' compatible with the arguments 'mat22f, mat22d'$",
        ):
            a * b

    def test_cpython_call_user_function_with_error(self):
        with self.assertRaises(ZeroDivisionError):
            divide_by_zero(1.0)

    def test_cpython_call_user_function_with_wrong_argument_types(self):
        with self.assertRaisesRegex(
            RuntimeError,
            r"^Error calling function 'divide_float64', no overload found for arguments \(1.0,\)$",
        ):
            divide_float64(1.0)

        with self.assertRaisesRegex(
            RuntimeError,
            r"^Error calling function 'normalize_vector', no overload found for arguments \(1.0,\)$",
        ):
            normalize_vector(1.0)

    def test_cpython_call_user_function_with_array_type(self):
        arr = wp.array((1, 2, 3, 4, 5, 6, 7, 8), dtype=wp.float32)
        length = get_array_len(arr)
        assert length == 8

    def test_func_decorator_has_overloads(self):
        """Verify @wp.func has @overload signatures for static type checkers.

        Without @overload signatures using ParamSpec, static type checkers like
        Pyright/Pylance show generic _Wrapped types instead of the actual function
        signature when hovering over @wp.func decorated functions.
        """
        overloads = get_overloads(wp.func)
        # Should have at least 2 overloads:
        # 1. @wp.func (bare decorator)
        # 2. @wp.func(...) (decorator with arguments)
        self.assertGreaterEqual(
            len(overloads),
            2,
            "wp.func should have @overload signatures for Pyright/Pylance. "
            "Without these, static type checkers cannot infer decorated function signatures.",
        )

    def test_func_decorator_overloads_preserve_signature(self):
        """Verify @wp.func overloads return Callable types to preserve signatures."""
        overloads = get_overloads(wp.func)
        if len(overloads) < 2:
            self.skipTest("Overloads not yet implemented")

        # At least one overload should have a Callable return annotation
        has_callable_return = False
        for overload in overloads:
            hints = getattr(overload, "__annotations__", {})
            return_hint = hints.get("return", "")
            if "Callable" in str(return_hint):
                has_callable_return = True
                break

        self.assertTrue(
            has_callable_return,
            "At least one @wp.func overload should return Callable to preserve signatures.",
        )

    def test_func_decorated_signature_introspection(self):
        """Verify inspect.signature() works on @wp.func decorated functions."""
        sig = inspect.signature(bsr_row_index)
        params = list(sig.parameters.keys())

        # Based on warp/_src/sparse.py bsr_row_index(offsets, row_count, block_index)
        # Update these if the function signature changes
        self.assertIn("offsets", params)
        self.assertIn("row_count", params)
        self.assertIn("block_index", params)

    def test_parameterized_func_decorator_script_scope(self):
        """Verify @wp.func(module="unique") registers in directly executed scripts."""

        script = """\
import warp as wp

@wp.func(module="unique")
def f(x: float):
    return x + 1.0
"""

        with tempfile.TemporaryDirectory() as temp_dir:
            script_path = Path(temp_dir) / "repro_wp_func_unique.py"
            script_path.write_text(script, encoding="utf-8")

            result = subprocess.run([sys.executable, script_path], capture_output=True, text=True, check=False)

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


devices = get_test_devices()

add_kernel_test(TestFunc, kernel=test_overload_func, name="test_overload_func", dim=1, devices=devices)
add_function_test(TestFunc, func=test_return_func, name="test_return_func", devices=devices)
add_kernel_test(TestFunc, kernel=test_override_func, name="test_override_func", dim=1, devices=devices)
add_function_test(TestFunc, func=test_func_closure_capture, name="test_func_closure_capture", devices=devices)
add_function_test(TestFunc, func=test_multi_valued_func, name="test_multi_valued_func", devices=devices)
add_kernel_test(TestFunc, kernel=test_func_defaults, name="test_func_defaults", dim=1, devices=devices)
add_kernel_test(TestFunc, kernel=test_builtin_shadowing, name="test_builtin_shadowing", dim=1, devices=devices)
add_function_test(TestFunc, func=test_user_func_with_defaults, name="test_user_func_with_defaults", devices=devices)
add_kernel_test(
    TestFunc,
    kernel=test_user_func_return_multiple_values,
    name="test_user_func_return_multiple_values",
    dim=1,
    devices=devices,
)
add_function_test(
    TestFunc, func=test_user_func_overload_resolution, name="test_user_func_overload_resolution", devices=devices
)
add_kernel_test(
    TestFunc, kernel=test_return_annotation_none, name="test_return_annotation_none", dim=1, devices=devices
)
add_function_test(TestFunc, func=test_grad, name="test_grad", devices=devices)
add_function_test(TestFunc, func=test_grad_in_called_func, name="test_grad_in_called_func", devices=devices)
add_function_test(TestFunc, func=test_nested_grad, name="test_nested_grad", devices=devices)
add_function_test(TestFunc, func=test_replay_using_grad, name="test_replay_using_grad", devices=devices)
add_function_test(TestFunc, func=test_grad_in_func_grad, name="test_grad_in_func_grad", devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
