# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np

import warp as wp
from warp.tests.unittest_utils import *

np_signed_int_types = [
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.byte,
]

np_unsigned_int_types = [
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.ubyte,
]

np_int_types = np_signed_int_types + np_unsigned_int_types

np_float_types = [np.float16, np.float32, np.float64]

np_scalar_types = np_int_types + np_float_types


def test_py_arithmetic_ops(test, device, dtype):
    wptype = wp.dtype_from_numpy(np.dtype(dtype))

    def make_scalar(value):
        if wptype in wp._src.types.int_types:
            # Cast to the correct integer type to simulate wrapping.
            return wptype._type_(value).value

        return value

    a = wptype(1)
    test.assertAlmostEqual(+a, make_scalar(1))
    test.assertAlmostEqual(-a, make_scalar(-1))
    test.assertAlmostEqual(a + wptype(5), make_scalar(6))
    test.assertAlmostEqual(a - wptype(5), make_scalar(-4))
    test.assertAlmostEqual(a % wptype(2), make_scalar(1))

    a = wptype(2)
    test.assertAlmostEqual(a * wptype(2), make_scalar(4))
    test.assertAlmostEqual(wptype(2) * a, make_scalar(4))
    test.assertAlmostEqual(a / wptype(2), make_scalar(1))
    test.assertAlmostEqual(wptype(24) / a, make_scalar(12))
    test.assertAlmostEqual(a % wptype(2), make_scalar(0))


def test_py_bitwise_ops(test, device, dtype):
    wptype = wp.dtype_from_numpy(np.dtype(dtype))

    if dtype in np_float_types:
        with test.assertRaises(TypeError):
            wptype(1) & wptype(2)
        return

    def make_scalar(value):
        # Cast to the correct integer type to simulate wrapping.
        return wptype._type_(value).value

    a = wptype(6)
    b = wptype(3)
    test.assertAlmostEqual(a & b, make_scalar(2))
    test.assertAlmostEqual(a | b, make_scalar(7))
    test.assertAlmostEqual(a ^ b, make_scalar(5))
    # Keep shift results representable in the narrowest integer types.
    test.assertAlmostEqual(a << wptype(2), make_scalar(24))
    test.assertAlmostEqual(a >> wptype(2), make_scalar(1))
    test.assertAlmostEqual(~a, make_scalar(-7))
    test.assertAlmostEqual(a // b, make_scalar(2))

    # Python's int implements the forward operation for the left operand, so
    # the reflected methods are only reachable through direct calls. The shift
    # and division values make a swapped implementation return a different result.
    test.assertAlmostEqual(wptype.__rand__(a, b), make_scalar(2))
    test.assertAlmostEqual(wptype.__ror__(a, b), make_scalar(7))
    test.assertAlmostEqual(wptype.__rxor__(a, b), make_scalar(5))
    test.assertAlmostEqual(wptype.__rlshift__(wptype(2), wptype(6)), make_scalar(24))
    test.assertAlmostEqual(wptype.__rrshift__(wptype(2), wptype(6)), make_scalar(1))
    test.assertAlmostEqual(wptype.__rfloordiv__(wptype(2), wptype(6)), make_scalar(3))

    # Native integer division traps on a zero divisor and overflows for the
    # most negative value divided by -1, so both are guarded.
    info = np.iinfo(np.dtype(dtype))
    with test.assertRaises(ZeroDivisionError):
        a // wptype(0)
    with test.assertRaises(ZeroDivisionError):
        wptype.__rfloordiv__(wptype(0), a)
    # A divisor that wraps to zero at the native width is caught as well.
    with test.assertRaises(ZeroDivisionError):
        a // wptype(1 << info.bits)
    # Mixed Warp scalar types are still rejected by the builtin.
    with test.assertRaises((TypeError, RuntimeError)):
        a // wp.float32(2.0)

    # NumPy operands must match the Warp scalar type, like the builtin requires.
    np_type = wp.dtype_to_numpy(wptype)
    test.assertAlmostEqual(wptype(4) // np_type(2), make_scalar(2))
    mismatched_np_type = np.int32 if wptype is wp.int64 else np.int64
    with test.assertRaises((TypeError, RuntimeError)):
        wptype(4) // mismatched_np_type(-1)

    if info.min < 0:
        min_value = wptype(info.min)
        quotient = min_value // wptype(-1)
        test.assertAlmostEqual(quotient, make_scalar(info.min))
        # The guarded result follows the usual scalar return type policy.
        if wptype in wp._src.types.native_scalar_types:
            test.assertIs(type(quotient), int)
        else:
            test.assertIs(type(quotient), wptype)
        test.assertAlmostEqual(wptype.__rfloordiv__(wptype(-1), min_value), make_scalar(info.min))


def test_py_int32_mixed_int_operands(test, device):
    """Verify int32 scalars mixed with Python ints, the only width the builtin accepts."""
    a = wp.int32(6)
    # A Python int divisor that wraps to zero at the int32 width is caught.
    with test.assertRaises(ZeroDivisionError):
        a // (1 << 32)
    # Reflected methods with a Python int left operand.
    test.assertAlmostEqual(wp.int32.__rlshift__(wp.int32(2), 1), 4)
    test.assertAlmostEqual(wp.int32.__rrshift__(wp.int32(1), 6), 3)
    test.assertAlmostEqual(wp.int32.__rfloordiv__(wp.int32(2), 6), 3)


def test_py_uint64_handle_operands(test, device):
    """Verify uint64 and its handle subclass share the guarded division path."""
    with test.assertRaises(ZeroDivisionError):
        wp.uint64(6) // wp.handle(0)


def test_py_pow_ops(test, device, dtype):
    wptype = wp.dtype_from_numpy(np.dtype(dtype))

    if dtype in np_float_types:
        a = wptype(2)
        test.assertAlmostEqual(float(a ** wptype(3)), 8.0)
        test.assertAlmostEqual(float(wptype(3) ** a), 9.0)
    else:
        a = wptype(2)
        with test.assertRaises(TypeError):
            a ** wptype(3)
        with test.assertRaises(TypeError):
            wptype(3) ** a


def test_py_math_ops(test, device, dtype):
    wptype = wp.dtype_from_numpy(np.dtype(dtype))

    a = wptype(1)
    test.assertAlmostEqual(float(wp.abs(a)), 1)

    if dtype in np_float_types:
        test.assertAlmostEqual(float(wp.sin(a)), 0.84147098480789650488, places=3)
        test.assertAlmostEqual(float(wp.radians(a)), 0.01745329251994329577, places=5)


def test_py_array_ops(test, device, dtype):
    wptype = wp.dtype_from_numpy(np.dtype(dtype))

    tol = {
        np.float16: 5.0e-3,
        np.float32: 1.0e-6,
        np.float64: 1.0e-8,
    }.get(dtype, 0)

    def make_array(*args):
        if wptype in wp._src.types.int_types:
            # Cast to the correct integer type to simulate wrapping.
            return np.array(tuple(wptype._type_(x).value for x in args), dtype=dtype)

        return np.array(args, dtype=dtype)

    arr = wp.array((1, 2, 3), dtype=wptype)
    s = wptype(5)
    assert_np_equal((arr + s).numpy(), make_array(6, 7, 8), tol=tol)
    assert_np_equal((s + arr).numpy(), make_array(6, 7, 8), tol=tol)
    assert_np_equal((arr - s).numpy(), make_array(-4, -3, -2), tol=tol)
    assert_np_equal((s - arr).numpy(), make_array(4, 3, 2), tol=tol)
    assert_np_equal((arr * s).numpy(), make_array(5, 10, 15), tol=tol)
    assert_np_equal((s * arr).numpy(), make_array(5, 10, 15), tol=tol)
    assert_np_equal((arr % s).numpy(), make_array(1, 2, 3), tol=tol)
    assert_np_equal((s % arr).numpy(), make_array(0, 1, 2), tol=tol)

    if dtype in np_float_types:
        assert_np_equal((arr / s).numpy(), make_array(0.2, 0.4, 0.6), tol=tol)
        assert_np_equal((s / arr).numpy(), make_array(5.0, 2.5, 1.666666667), tol=tol)


devices = get_test_devices()


class TestScalarOps(unittest.TestCase):
    pass


for dtype in np_scalar_types:
    add_function_test(
        TestScalarOps, f"test_py_arithmetic_ops_{dtype.__name__}", test_py_arithmetic_ops, devices=None, dtype=dtype
    )
    add_function_test(
        TestScalarOps, f"test_py_bitwise_ops_{dtype.__name__}", test_py_bitwise_ops, devices=None, dtype=dtype
    )
    add_function_test(TestScalarOps, f"test_py_pow_ops_{dtype.__name__}", test_py_pow_ops, devices=None, dtype=dtype)
    add_function_test(TestScalarOps, f"test_py_math_ops_{dtype.__name__}", test_py_math_ops, devices=None, dtype=dtype)
    add_function_test(
        TestScalarOps, f"test_py_array_ops_{dtype.__name__}", test_py_array_ops, devices=None, dtype=dtype
    )


add_function_test(TestScalarOps, "test_py_int32_mixed_int_operands", test_py_int32_mixed_int_operands, devices=None)
add_function_test(TestScalarOps, "test_py_uint64_handle_operands", test_py_uint64_handle_operands, devices=None)

if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
