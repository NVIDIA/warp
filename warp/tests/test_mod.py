# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test scalar remainders and their floating-point gradients for ``wp.mod`` and ``%``."""

import unittest
from fractions import Fraction
from typing import Any

import numpy as np

import warp as wp
from warp.tests.unittest_utils import add_function_test, get_test_devices

_SIGNED_INT_TYPES = (wp.int8, wp.int16, wp.int32, wp.int64)
_UNSIGNED_INT_TYPES = (wp.uint8, wp.uint16, wp.uint32, wp.uint64)
_FLOAT_TYPES = (wp.float16, wp.bfloat16, wp.float32, wp.float64)


@wp.kernel(enable_backward=False)
def scalar_remainder(a: wp.array[Any], b: wp.array[Any], out: wp.array2d[Any]):
    i = wp.tid()
    out[0, i] = wp.mod(a[i], b[i])
    out[1, i] = a[i] % b[i]


for _dtype in (*_SIGNED_INT_TYPES, *_UNSIGNED_INT_TYPES, *_FLOAT_TYPES):
    wp.overload(scalar_remainder, [wp.array[_dtype], wp.array[_dtype], wp.array2d[_dtype]])


def test_mod_forward(test, device, dtype):
    """Verify that ``wp.mod`` and ``%`` use truncated division for scalar remainders."""
    dividends = [7, 6, 1, 0]
    divisors = [3, 2, 4, 3]
    if dtype not in _UNSIGNED_INT_TYPES:
        dividends.extend([-7, 7, -7])
        divisors.extend([3, -3, -3])
    if dtype in _FLOAT_TYPES:
        dividends.extend([5.5, -5.5])
        divisors.extend([2.25, 2.25])

    a = wp.array(dividends, dtype=dtype, device=device)
    b = wp.array(divisors, dtype=dtype, device=device)
    out = wp.empty((2, len(dividends)), dtype=dtype, device=device)
    wp.launch(scalar_remainder, dim=len(dividends), inputs=[a, b], outputs=[out], device=device)
    np.testing.assert_array_equal([float(value) for value in out.list()], np.tile(np.fmod(dividends, divisors), 2))


# Doubling any of these values overflows in its corresponding dtype.
_MAX_FINITE_POWER_OF_TWO = {wp.float16: 2.0**15, wp.bfloat16: 2.0**127, wp.float32: 2.0**127, wp.float64: 2.0**1023}


def _mod_quotient(a, b):
    # Integer conversion truncates the exact ratio of the stored operands toward zero.
    return int(Fraction(float(a)) / Fraction(float(b)))


def _mod_gradient_cases(dtype):
    """Return dividends, divisors, seeds, and reference gradients for both remainder operators."""
    precision = {wp.float16: 11, wp.bfloat16: 8, wp.float32: 24, wp.float64: 53}[dtype]
    cases = [(11.5, 2.25, 0.5), (0.25, 2.25, -0.75), (0.0, 2.25, 1.0)]
    # 5*b - a = 2**(1-precision), but division in dtype rounds a/b up to 5.
    for exponent in (-10, 0, 10):
        scale = 2.0**exponent
        cases.append(((5.0 + 2.0 ** (3 - precision)) * scale, (1.0 + 2.0 ** (1 - precision)) * scale, 1.0))

    if dtype in (wp.float32, wp.float64):
        # The stored divisor is slightly greater than 1/10, so the quotient is 9.
        cases.append((1.0, float(np.float32(0.1)) if dtype == wp.float32 else 0.1, 1.0))

    # The quotient overflows the input dtype, but the seeded derivative fits.
    cases.extend((_MAX_FINITE_POWER_OF_TWO[dtype], 0.375, seed) for seed in (0.125, 0.0))

    rng = np.random.default_rng(4223)
    # Binary fractions with at most seven significant bits are exact in every dtype.
    for _ in range(256):
        x = float(rng.integers(1, 121)) * 2.0 ** int(rng.integers(-5, 6))
        y = float(rng.integers(1, 121)) * 2.0 ** int(rng.integers(-6, 1))
        cases.append((x, y, 0.125))

    cases = [(sa * x, sb * y, seed) for x, y, seed in cases for sa in (-1, 1) for sb in (-1, 1)]
    expected_b = [-float(_mod_quotient(x, y) * Fraction(seed)) for x, y, seed in cases]
    a, b, seeds = np.array(cases, dtype=np.float64).T
    return a, b, seeds, expected_b, 2.0 ** (1 - precision)


@wp.kernel
def remainder_with_cast(a: wp.array[wp.float64], b: wp.array[wp.float64], dtype_hint: Any, out: wp.array2d[wp.float64]):
    i = wp.tid()
    x = type(dtype_hint)(a[i])
    y = type(dtype_hint)(b[i])
    out[0, i] = wp.float64(wp.mod(x, y))
    out[1, i] = wp.float64(x % y)


@wp.kernel
def shared_remainder_with_cast(a: wp.array[wp.float64], dtype_hint: Any, out: wp.array[wp.float64]):
    i = wp.tid()
    x = type(dtype_hint)(a[i])
    out[i] = wp.float64(wp.mod(x, x - type(dtype_hint)(1.0)))


for _dtype in _FLOAT_TYPES:
    # The scalar argument selects the arithmetic dtype while array gradients stay in float64.
    wp.overload(remainder_with_cast, [wp.array[wp.float64], wp.array[wp.float64], _dtype, wp.array2d[wp.float64]])
    wp.overload(shared_remainder_with_cast, [wp.array[wp.float64], _dtype, wp.array[wp.float64]])


def test_mod_gradients(test, device, dtype):
    """Verify both operand gradients for ``wp.mod`` and ``%``, including quotients that round to an integer."""
    a_np, b_np, seeds, expected_b, tolerance = _mod_gradient_cases(dtype)
    a = wp.array(a_np, dtype=wp.float64, device=device, requires_grad=True)
    b = wp.array(b_np, dtype=wp.float64, device=device, requires_grad=True)
    outputs = wp.zeros((2, len(seeds)), dtype=wp.float64, device=device, requires_grad=True)
    for row in range(2):
        with wp.Tape() as tape:
            wp.launch(remainder_with_cast, dim=len(seeds), inputs=[a, b, dtype(0)], outputs=[outputs], device=device)
        output_seed = np.zeros((2, len(seeds)), dtype=np.float64)
        output_seed[row] = seeds
        tape.backward(grads={outputs: wp.array(output_seed, dtype=wp.float64, device=device)})
        np.testing.assert_allclose(a.grad.numpy(), seeds, rtol=0, atol=0)
        np.testing.assert_allclose(b.grad.numpy(), expected_b, rtol=tolerance, atol=0)
        tape.zero()

    shared = wp.array([2.5, 3.5, -2.5, -3.5], dtype=wp.float64, device=device, requires_grad=True)
    shared_out = wp.zeros(4, dtype=wp.float64, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(shared_remainder_with_cast, dim=4, inputs=[shared, dtype(0)], outputs=[shared_out], device=device)
    tape.backward(grads={shared_out: wp.ones_like(shared_out)})
    np.testing.assert_allclose(shared.grad.numpy(), [0.0, 0.0, 1.0, 1.0], rtol=0, atol=0)


@wp.kernel(module="unique", module_options={"fast_math": True})
def mod_difference(a: wp.array[float], b: wp.array[float], out: wp.array[float]):
    i = wp.tid()
    y = b[i]
    out[i] = a[2 * i] % y - a[2 * i + 1] % y


def test_mod_gradients_fast_math(test, device):
    """Verify that divisor gradients cancel under fast math when the truncated quotients agree."""
    # The first pair truncates to 3, but approximate division can undershoot.
    # The second pair truncates to 4, but the residual detecting a rounded 5 is subnormal.
    scale = 2.0**-120
    dividends = [153.69, 154.0, (5.0 + 2.0**-21) * scale, 4.5 * scale]
    divisors = [51.23, (1.0 + 2.0**-23) * scale]
    a = wp.array(dividends, dtype=wp.float32, device=device, requires_grad=True)
    b = wp.array(divisors, dtype=wp.float32, device=device, requires_grad=True)
    out = wp.zeros_like(b)
    with wp.Tape() as tape:
        wp.launch(mod_difference, dim=2, inputs=[a, b], outputs=[out], device=device)
    tape.backward(grads={out: wp.ones_like(out)})
    test.assertEqual(a.grad.list(), [1.0, -1.0, 1.0, -1.0])
    test.assertEqual(b.grad.list(), [0.0, 0.0])


@wp.kernel
def accumulated_remainder(
    x: wp.array[Any], a: wp.array[Any], b: wp.array[Any], scale: wp.array[Any], out: wp.array[Any]
):
    i = wp.tid()
    y = x[i] * x[i] + b[i]
    out[i] = a[i] % y + scale[i] * y + x[i]


for _dtype in _FLOAT_TYPES:
    wp.overload(accumulated_remainder, [wp.array[_dtype]] * 5)


def test_mod_gradient_accumulation(test, device, dtype):
    """Verify the accumulated divisor gradient when the quotient or seeded product would overflow."""
    high = _MAX_FINITE_POWER_OF_TWO[dtype]
    # The first product and the second quotient exceed the storage range.
    # Both divisor gradients are high - 2 * high. A premature infinity would
    # propagate through x*x at zero and contaminate the input gradient.
    x = wp.zeros(2, dtype=dtype, device=device, requires_grad=True)
    a = wp.array([5.0, high], dtype=dtype, device=device)
    b = wp.array([2.0, 0.5], dtype=dtype, device=device, requires_grad=True)
    scale = wp.array([1.0, high], dtype=dtype, device=device)
    seed = wp.array([high, 1.0], dtype=dtype, device=device)
    out = wp.zeros_like(x)
    with wp.Tape() as tape:
        wp.launch(accumulated_remainder, dim=2, inputs=[x, a, b, scale], outputs=[out], device=device)
    tape.backward(grads={out: seed})
    test.assertEqual(x.grad.list(), [high, 1.0])
    test.assertEqual(b.grad.list(), [-high, -high])


@wp.kernel
def remainder_with_two_products(a: wp.array[Any], b: wp.array[Any], weight: wp.array[Any], out: wp.array[Any]):
    i = wp.tid()
    y = b[i]
    w = weight[i]
    out[i] = a[i] % y + w * y + w * y


for _dtype in _FLOAT_TYPES:
    wp.overload(remainder_with_two_products, [wp.array[_dtype]] * 4)


def test_mod_infinite_gradient(test, device, dtype):
    """Verify that finite remainder contributions preserve existing infinite divisor gradients."""
    if wp.config.verify_fp:
        test.skipTest("Floating-point checks reject the intentional gradient overflow.")

    # The two products have finite values but their derivatives sum to infinity.
    high = _MAX_FINITE_POWER_OF_TWO[dtype]
    a = wp.array([0.125, 0.625], dtype=dtype, device=device)
    b = wp.full(2, 0.25, dtype=dtype, device=device, requires_grad=True)
    weight = wp.array([high, -high], dtype=dtype, device=device)
    out = wp.zeros_like(b)
    with wp.Tape() as tape:
        wp.launch(remainder_with_two_products, dim=2, inputs=[a, b, weight], outputs=[out], device=device)
    tape.backward(grads={out: wp.ones_like(out)})
    test.assertEqual(b.grad.list(), [np.inf, -np.inf])


@wp.kernel
def scaled_remainder_plus_divisor(a: wp.array[Any], b: wp.array[Any], out: wp.array[Any]):
    i = wp.tid()
    y = b[i]
    out[i] = type(y)(2.0) * (a[i] % y) + y


for _dtype in _FLOAT_TYPES:
    wp.overload(scaled_remainder_plus_divisor, [wp.array[_dtype]] * 3)


def test_mod_zero_quotient(test, device, dtype):
    """Verify that an infinite upstream gradient leaves the divisor gradient unchanged for a zero quotient."""
    if wp.config.verify_fp:
        test.skipTest("Floating-point checks reject the intentional gradient overflow.")

    # The remainder equals a for both signs of the quotient. Only the final
    # addition contributes to b, even though twice the seed overflows.
    high = _MAX_FINITE_POWER_OF_TWO[dtype]
    a = wp.array([0.125, -0.125], dtype=dtype, device=device)
    b = wp.full(2, 2.0, dtype=dtype, device=device, requires_grad=True)
    seed = wp.array([high, -high], dtype=dtype, device=device)
    out = wp.zeros_like(b)
    with wp.Tape() as tape:
        wp.launch(scaled_remainder_plus_divisor, dim=2, inputs=[a, b], outputs=[out], device=device)
    tape.backward(grads={out: seed})
    test.assertEqual(b.grad.list(), [high, -high])


@wp.kernel
def masked_remainder(a: wp.array[Any], b: wp.array[Any], out: wp.array[Any]):
    i = wp.tid()
    x = a[i]
    y = b[i]
    out[i] = wp.where(wp.abs(y) > type(y)(0.01), wp.mod(x, y), x + y)


for _dtype in _FLOAT_TYPES:
    wp.overload(masked_remainder, [wp.array[_dtype]] * 3)


def test_masked_mod_gradients(test, device, dtype):
    """Verify that masking a remainder with a zero divisor preserves the selected branch's gradients."""
    if wp.config.verify_fp:
        test.skipTest("Floating-point checks reject the zero divisor in the forward pass.")

    a = wp.array([1.0, 2.0, 5.5], dtype=dtype, device=device, requires_grad=True)
    b = wp.array([0.0, -0.0, 2.0], dtype=dtype, device=device, requires_grad=True)
    out = wp.zeros_like(a)
    with wp.Tape() as tape:
        wp.launch(masked_remainder, dim=3, inputs=[a, b], outputs=[out], device=device)
    tape.backward(grads={out: wp.ones_like(out)})
    test.assertEqual(out.list(), [1.0, 2.0, 1.5])
    test.assertEqual(a.grad.list(), [1.0, 1.0, 1.0])
    test.assertEqual(b.grad.list(), [1.0, 1.0, -2.0])


@wp.kernel
def remainder_from_array(a: wp.array[Any], b: wp.array[Any], out: wp.array[Any]):
    i = wp.tid()
    out[i] = wp.mod(a[i], b[i])


@wp.kernel
def remainder_with_copied_divisor(a: wp.array[Any], b: wp.array[Any], out: wp.array[Any]):
    i = wp.tid()
    y = b[i]
    out[i] = a[i] % y


@wp.kernel
def remainder_with_dependent_divisor(a: wp.array[Any], b: wp.array[Any], out: wp.array[Any]):
    i = wp.tid()
    out[i] = a[i] % (b[i] + type(a[i])(0.25) * a[i])


@wp.func
def array_mod(a: wp.array[Any], b: wp.array[Any], i: int):
    return wp.mod(a[i], b[i])


@wp.kernel
def remainder_in_helper(a: wp.array[Any], b: wp.array[Any], out: wp.array[Any]):
    i = wp.tid()
    out[i] = array_mod(a, b, i)


for _dtype in _FLOAT_TYPES:
    wp.overload(remainder_from_array, [wp.array[_dtype]] * 3)
    wp.overload(remainder_with_copied_divisor, [wp.array[_dtype]] * 3)
    wp.overload(remainder_with_dependent_divisor, [wp.array[_dtype]] * 3)
    wp.overload(remainder_in_helper, [wp.array[_dtype]] * 3)


def test_mod_gradient_destinations(test, device, dtype):
    """Verify that divisor gradients use an explicit buffer when present and fall back to the attached buffer."""
    dividends = [5.5, 7.5, -5.5, 0.5]
    divisors = [1.5, 2.0, 1.5, 2.0]
    seeds = [0.5, -0.25, 1.0, 0.0]
    direct_grad_b = [-1.5, 0.75, 3.0, 0.0]
    seed = wp.array(seeds, dtype=dtype, device=device)
    a = wp.array(dividends, dtype=dtype, device=device)
    out = wp.zeros_like(a, requires_grad=True, retain_grad=True)
    for kernel, expected_a, expected_b in (
        (remainder_from_array, seeds, direct_grad_b),
        (remainder_with_copied_divisor, seeds, direct_grad_b),
        (remainder_with_dependent_divisor, [0.375, -0.1875, 12.0, 0.0], [-0.5, 0.25, 44.0, 0.0]),
        (remainder_in_helper, seeds, direct_grad_b),
    ):
        # Exercise both destinations, their precedence, and a return to no
        # divisor gradient without recompiling the cached backward kernel.
        for explicit, attached in ((False, False), (True, False), (False, True), (True, True), (False, False)):
            b = wp.array(divisors, dtype=dtype, device=device, requires_grad=attached)
            adj_a = wp.zeros_like(a)
            adj_b = wp.zeros_like(b) if explicit else None
            wp.launch(kernel, dim=4, inputs=[a, b, out], adj_inputs=[adj_a, adj_b, seed], adjoint=True, device=device)
            test.assertEqual(adj_a.list(), expected_a)
            if explicit:
                test.assertEqual(adj_b.list(), expected_b)
            if attached:
                test.assertEqual(b.grad.list(), [0.0] * 4 if explicit else expected_b)

    shared = wp.array(dividends, dtype=dtype, device=device, requires_grad=True)
    shared_out = wp.zeros(4, dtype=dtype, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(remainder_from_array, dim=4, inputs=[shared, shared], outputs=[shared_out], device=device)
    tape.backward(grads={shared_out: seed})
    test.assertEqual(shared.grad.list(), [0.0] * 4)


@wp.kernel(module="unique", grid_stride=True)
def remainder_product(a: wp.array[float], b: wp.array[float], c: wp.array[float], out: wp.array[float]):
    i = wp.tid()
    out[i] = (a[i] % b[i]) * array_mod(a, c, i)


def test_mod_replay_without_divisor_gradients(test, device):
    """The product adjoint needs both remainders even when neither divisor has a gradient."""
    n = 1025
    a = wp.full(n, 7.5, device=device, requires_grad=True)
    b = wp.full(n, 2.0, device=device)
    c = wp.full(n, 4.0, device=device)
    out = wp.zeros_like(a)
    # Limit the grid to exercise multiple iterations per CUDA thread.
    with wp.Tape() as tape:
        wp.launch(remainder_product, dim=n, inputs=[a, b, c], outputs=[out], max_blocks=1, device=device)
    tape.backward(grads={out: wp.ones_like(out)})
    np.testing.assert_array_equal(a.grad.numpy(), 5.0)


def test_mod_aliased_output_gradient(test, device):
    """Clearing the output gradient must preserve the operands loaded during replay."""
    a = wp.array([7.5, -5.5], dtype=float, device=device)
    b = wp.array([2.0, 1.5], dtype=float, device=device, requires_grad=True)
    out = wp.zeros_like(a)
    out.grad = a
    wp.launch(
        remainder_from_array,
        dim=2,
        inputs=[a, b, out],
        adj_inputs=[None, b.grad, out.grad],
        adjoint=True,
        device=device,
    )
    test.assertEqual(a.list(), [0.0, 0.0])
    test.assertEqual(b.grad.list(), [-22.5, -16.5])


@wp.func
def redirect_mod_gradient(b: wp.array[float], scratch: wp.array[float]):
    pass


@wp.func_grad(redirect_mod_gradient)
def adj_redirect_mod_gradient(b: wp.array[float], scratch: wp.array[float]):
    wp.adjoint[b] = scratch


@wp.kernel(module="unique")
def mod_redirected_divisor(b: wp.array[float], scratch: wp.array[float], out: wp.array[float]):
    i = wp.tid()
    y = b[i]
    redirect_mod_gradient(b, scratch)
    out[i] = 7.0 % y


@wp.kernel(module="unique", grid_stride=False)
def mod_redirect_after_remainder(b: wp.array[float], scratch: wp.array[float], out: wp.array[float]):
    i = wp.tid()
    out[i] = 7.0 % b[i]
    redirect_mod_gradient(b, scratch)


def test_mod_redirected_gradient(test, device):
    """Verify that a custom adjoint can redirect the remainder's divisor gradient to another array."""
    b = wp.array([2.0, -2.0], dtype=float, device=device)
    for kernel in (mod_redirected_divisor, mod_redirect_after_remainder):
        scratch = wp.zeros_like(b)
        out = wp.zeros_like(b, requires_grad=True)
        with wp.Tape() as tape:
            wp.launch(kernel, dim=2, inputs=[b, scratch], outputs=[out], device=device)
        tape.backward(grads={out: wp.ones_like(out)})
        test.assertEqual(scratch.list(), [-3.0, 3.0])


@wp.kernel(module="unique")
def mod_redirect_in_loop(b: wp.array[float], scratch: wp.array[float], out: wp.array[float]):
    # Tuple unpacking keeps a reference to b[0] across iterations.
    y, v = b[0], 7.0
    for i in range(out.shape[0]):
        out[i] = v % y
        if i == 0:
            redirect_mod_gradient(b, scratch)


def test_mod_redirect_in_loop(test, device):
    """A redirect on the last reverse iteration must include earlier contributions."""
    b = wp.array([2.0], dtype=float, device=device)
    scratch = wp.zeros_like(b)
    out = wp.zeros(2, dtype=float, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(mod_redirect_in_loop, dim=1, inputs=[b, scratch], outputs=[out], device=device)
    tape.backward(grads={out: wp.ones_like(out)})
    test.assertEqual(scratch.list(), [-6.0])


@wp.func
def read_mod_gradient(y: float, x: float):
    pass


@wp.func_grad(read_mod_gradient)
def adj_read_mod_gradient(y: float, x: float):
    wp.adjoint[x] += wp.adjoint[y]


@wp.kernel(module="unique")
def mod_scalar_adjoint(b: wp.array[float], x: wp.array[float], out: wp.array[float]):
    i = wp.tid()
    y = b[i]
    read_mod_gradient(y, x[i])
    out[i] = 7.0 % y


def test_mod_scalar_adjoint(test, device):
    """Verify that a scalar custom adjoint receives the divisor gradient even without an array gradient buffer."""
    for requires_grad in (False, True):
        with test.subTest(requires_grad=requires_grad):
            b = wp.array([2.0, -2.0], dtype=float, device=device, requires_grad=requires_grad)
            x = wp.zeros_like(b, requires_grad=True)
            out = wp.zeros_like(x)
            with wp.Tape() as tape:
                wp.launch(mod_scalar_adjoint, dim=2, inputs=[b, x], outputs=[out], device=device)
            tape.backward(grads={out: wp.ones_like(out)})
            test.assertEqual(x.grad.list(), [-3.0, 3.0])


@wp.func_native("y = x;", adj_snippet="adj_x += adj_y; adj_y = 0.0f;")
def overwrite_mod_divisor(y: wp.ref[float], x: float): ...


@wp.kernel(module="unique")
def mutable_mod_divisors(x: wp.array[float], b: wp.array[float], n: int, out: wp.array[float]):
    y = b[0]
    total = float(0.0)
    for i in range(n):
        total += 7.0 % y
        y += x[i]
    z = b[0]
    overwrite_mod_divisor(z, x[n])
    out[0] = total + 7.0 % y + 7.0 % z


def test_mod_mutable_divisors(test, device):
    """Verify that divisor gradients reach inputs used to update the divisor in a loop or through a reference."""
    x = wp.array([0.0, 0.0, 2.0], dtype=float, device=device, requires_grad=True)
    b = wp.array([2.0], dtype=float, device=device)
    out = wp.zeros(1, dtype=float, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(mutable_mod_divisors, dim=1, inputs=[x, b, 2], outputs=[out], device=device)
    tape.backward(grads={out: wp.ones_like(out)})
    # x[0] affects the second iteration and the final y. x[1] only affects
    # the final y, and x[2] replaces z. Each contributes -trunc(7/2).
    test.assertEqual(x.grad.list(), [-6.0, -3.0, -3.0])


devices = get_test_devices()


class TestMod(unittest.TestCase):
    def test_cuda_mod_gradient_dispatch(self):
        """Check both divisor gradient destinations before the CUDA grid-stride loop."""

        module = remainder_product.module
        options = module.resolve_options(wp.config)
        options["deterministic"] = wp.DeterministicMode.NOT_GUARANTEED
        source, *_ = module._run_codegen(options, is_cpu=False)
        backward = source.split("_cuda_kernel_backward(", 1)[1]
        setup, loop = backward.split("for (size_t _idx", 1)
        self.assertIn("!adj_b.data && !var_b.grad && !adj_c.data && !var_c.grad", setup)
        self.assertNotIn("!adj_a.data", setup)
        self.assertIn("if (wp_no_guarded_grads)", loop)


for dtype in (*_SIGNED_INT_TYPES, *_UNSIGNED_INT_TYPES, *_FLOAT_TYPES):
    add_function_test(TestMod, f"test_mod_forward_{dtype.__name__}", test_mod_forward, devices=devices, dtype=dtype)

add_function_test(TestMod, "test_mod_aliased_output_gradient", test_mod_aliased_output_gradient, devices=devices)
add_function_test(
    TestMod, "test_mod_replay_without_divisor_gradients", test_mod_replay_without_divisor_gradients, devices=devices
)
add_function_test(TestMod, "test_mod_redirected_gradient", test_mod_redirected_gradient, devices=devices)
add_function_test(TestMod, "test_mod_redirect_in_loop", test_mod_redirect_in_loop, devices=devices)
add_function_test(TestMod, "test_mod_scalar_adjoint", test_mod_scalar_adjoint, devices=devices)
add_function_test(TestMod, "test_mod_mutable_divisors", test_mod_mutable_divisors, devices=devices)
add_function_test(TestMod, "test_mod_gradients_fast_math", test_mod_gradients_fast_math, devices=devices)

# The reference tests always accumulate into float64 gradient buffers.
float64_grad_devices = [d for d in devices if not d.is_cuda or d.arch >= 60]
for dtype in _FLOAT_TYPES:
    add_function_test(
        TestMod, f"test_mod_gradients_{dtype.__name__}", test_mod_gradients, devices=float64_grad_devices, dtype=dtype
    )

# The remaining tests use gradient buffers of the same dtype as the operands.
min_grad_arch = {wp.float16: 70, wp.bfloat16: 70, wp.float64: 60}
for dtype in _FLOAT_TYPES:
    dtype_name = dtype.__name__
    min_arch = min_grad_arch.get(dtype, 0)
    grad_devices = [d for d in devices if not d.is_cuda or d.arch >= min_arch]
    add_function_test(
        TestMod, f"test_masked_mod_gradients_{dtype_name}", test_masked_mod_gradients, devices=grad_devices, dtype=dtype
    )
    add_function_test(
        TestMod,
        f"test_mod_gradient_destinations_{dtype_name}",
        test_mod_gradient_destinations,
        devices=grad_devices,
        dtype=dtype,
    )
    add_function_test(
        TestMod,
        f"test_mod_gradient_accumulation_{dtype_name}",
        test_mod_gradient_accumulation,
        devices=grad_devices,
        dtype=dtype,
    )
    add_function_test(
        TestMod,
        f"test_mod_infinite_gradient_{dtype_name}",
        test_mod_infinite_gradient,
        devices=grad_devices,
        dtype=dtype,
    )
    add_function_test(
        TestMod, f"test_mod_zero_quotient_{dtype_name}", test_mod_zero_quotient, devices=grad_devices, dtype=dtype
    )


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=False)
