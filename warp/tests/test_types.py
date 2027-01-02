# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import unittest
from collections import namedtuple
from enum import IntEnum
from typing import get_origin

import numpy as np

from warp._src.types import float_base, int_base, scalar_base
from warp.tests.unittest_utils import *

NUMPY_DTYPE_PROTOCOL_SUPPORTED = np.lib.NumpyVersion(np.__version__) >= "2.4.0"
NUMPY_DTYPE_PAIRS = (
    (wp.bool, np.bool_),
    (wp.int8, np.int8),
    (wp.uint8, np.uint8),
    (wp.int16, np.int16),
    (wp.uint16, np.uint16),
    (wp.int32, np.int32),
    (wp.uint32, np.uint32),
    (wp.int64, np.int64),
    (wp.uint64, np.uint64),
    (wp.float16, np.float16),
    (wp.float32, np.float32),
    (wp.float64, np.float64),
)


def storage_bytes(value):
    """Return the bytes stored by a vector or matrix value."""
    return ctypes.string_at(ctypes.addressof(value), ctypes.sizeof(value))


class FloatSubclass(float):
    pass


class IntEnumValue(IntEnum):
    SEVEN = 7


def test_integers(test, device, dtype):
    value = dtype(0)
    test.assertIsInstance(bool(value), bool)
    test.assertIsInstance(int(value), int)
    test.assertIsInstance(float(value), float)
    test.assertEqual(bool(value), False)
    test.assertEqual(int(value), 0)
    test.assertEqual(float(value), 0.0)
    try:
        ctypes.c_bool(value)
        ctypes.c_int(value)
        ctypes.c_float(value)
    except Exception:
        test.fail()

    value = dtype(123)
    test.assertIsInstance(bool(value), bool)
    test.assertIsInstance(int(value), int)
    test.assertIsInstance(float(value), float)
    test.assertEqual(bool(value), True)
    test.assertEqual(int(value), 123)
    test.assertEqual(float(value), 123.0)
    try:
        ctypes.c_bool(value)
        ctypes.c_int(value)
        ctypes.c_float(value)
    except Exception:
        test.fail()


def test_floats(test, device, dtype):
    value = dtype(0.0)
    test.assertIsInstance(bool(value), bool)
    test.assertIsInstance(int(value), int)
    test.assertIsInstance(float(value), float)
    test.assertEqual(bool(value), False)
    test.assertEqual(int(value), 0)
    test.assertEqual(float(value), 0.0)
    try:
        ctypes.c_bool(value)
        ctypes.c_float(value)
    except Exception:
        test.fail()

    value = dtype(1.25)
    test.assertIsInstance(bool(value), bool)
    test.assertIsInstance(int(value), int)
    test.assertIsInstance(float(value), float)
    test.assertEqual(bool(value), True)
    test.assertEqual(int(value), 1)
    test.assertEqual(float(value), 1.25)
    try:
        ctypes.c_bool(value)
        ctypes.c_float(value)
    except Exception:
        test.fail()


def test_vector(test, device, dtype):
    def make_scalar(x):
        # Cast to the correct integer type to simulate wrapping.
        if dtype in wp._src.types.int_types:
            return dtype._type_(x).value

        return x

    def make_vec(*args):
        if dtype in wp._src.types.int_types:
            # Cast to the correct integer type to simulate wrapping.
            return tuple(dtype._type_(x).value for x in args)

        return args

    vec3_cls = wp.types.vector(3, dtype)
    vec4_cls = wp.types.vector(4, dtype)

    v = vec4_cls(1, 2, 3, 4)
    test.assertEqual(v[0], make_scalar(1))
    test.assertEqual(v.x, make_scalar(1))
    test.assertEqual(v.y, make_scalar(2))
    test.assertEqual(v.z, make_scalar(3))
    test.assertEqual(v.w, make_scalar(4))
    test.assertSequenceEqual(v[0:2], make_vec(1, 2))
    test.assertSequenceEqual(v, make_vec(1, 2, 3, 4))

    v[0] = -1
    test.assertEqual(v[0], make_scalar(-1))
    test.assertEqual(v.x, make_scalar(-1))
    test.assertEqual(v.y, make_scalar(2))
    test.assertEqual(v.z, make_scalar(3))
    test.assertEqual(v.w, make_scalar(4))
    test.assertSequenceEqual(v[0:2], make_vec(-1, 2))
    test.assertSequenceEqual(v, make_vec(-1, 2, 3, 4))

    v[1:3] = (-2, -3)
    test.assertEqual(v[0], make_scalar(-1))
    test.assertEqual(v.x, make_scalar(-1))
    test.assertEqual(v.y, make_scalar(-2))
    test.assertEqual(v.z, make_scalar(-3))
    test.assertEqual(v.w, make_scalar(4))
    test.assertSequenceEqual(v[0:2], make_vec(-1, -2))
    test.assertSequenceEqual(v, make_vec(-1, -2, -3, 4))

    v.x = 1
    test.assertEqual(v[0], make_scalar(1))
    test.assertEqual(v.x, make_scalar(1))
    test.assertEqual(v.y, make_scalar(-2))
    test.assertEqual(v.z, make_scalar(-3))
    test.assertEqual(v.w, make_scalar(4))
    test.assertSequenceEqual(v[0:2], make_vec(1, -2))
    test.assertSequenceEqual(v, make_vec(1, -2, -3, 4))

    v = vec3_cls(2, 4, 6)
    # bfloat16 does not have named vector/matrix types yet, so Python-side
    # operator dispatch (pos, neg, add, etc.) is not available.
    if dtype is not wp.bfloat16:
        test.assertSequenceEqual(+v, make_vec(2, 4, 6))
        test.assertSequenceEqual(-v, make_vec(-2, -4, -6))
        test.assertSequenceEqual(v + vec3_cls(1, 1, 1), make_vec(3, 5, 7))
        test.assertSequenceEqual(v - vec3_cls(1, 1, 1), make_vec(1, 3, 5))
        test.assertSequenceEqual(v * dtype(2), make_vec(4, 8, 12))
        test.assertSequenceEqual(dtype(2) * v, make_vec(4, 8, 12))
        test.assertSequenceEqual(v / dtype(2), make_vec(1, 2, 3))
        test.assertSequenceEqual(dtype(12) / v, make_vec(6, 3, 2))

    test.assertTrue(v != vec3_cls(1, 2, 3))
    test.assertEqual(str(v), "[{}]".format(", ".join(str(x) for x in v)))

    # Copy constructor.
    v_copy = vec3_cls(v)
    v_copy[0] = 123
    test.assertSequenceEqual(v, make_vec(2, 4, 6))
    test.assertSequenceEqual(v_copy, make_vec(123, 4, 6))

    # Check added purely for coverage reasons but is this really a desired
    # behavior? Not allowing to define new attributes using systems like
    # `__slots__` could help improving memory usage.
    v.foo = 123
    test.assertEqual(v.foo, 123)


@wp.struct
class Foo:
    x: int


class Kind(IntEnum):
    INT = 1
    FLOAT = 2
    VECTOR = 3
    MATRIX = 4
    QUATERNION = 5
    TRANSFORMATION = 6
    STRUCT = 7
    ARRAY = 8
    TILE = 9


vec8us = wp.types.vector(8, wp.uint8)
mat55d = wp.types.matrix((5, 5), wp.float64)


def test_introspection(test, device):
    def check(a, kind, is_inst):
        test.assertEqual(wp.types.type_is_int(a), kind is Kind.INT and not is_inst)
        test.assertEqual(wp.types.type_is_float(a), kind is Kind.FLOAT and not is_inst)
        test.assertEqual(wp.types.type_is_scalar(a), kind in (Kind.INT, Kind.FLOAT) and not is_inst)
        test.assertEqual(wp.types.type_is_vector(a), kind is Kind.VECTOR and not is_inst)
        test.assertEqual(wp.types.type_is_matrix(a), kind is Kind.MATRIX and not is_inst)
        test.assertEqual(wp.types.type_is_quaternion(a), kind is Kind.QUATERNION and not is_inst)
        test.assertEqual(wp.types.type_is_transformation(a), kind is Kind.TRANSFORMATION and not is_inst)
        test.assertEqual(
            wp.types.type_is_composite(a), kind >= Kind.VECTOR and kind <= Kind.TRANSFORMATION and not is_inst
        )
        test.assertEqual(wp.types.type_is_value(a), kind <= Kind.TRANSFORMATION and not is_inst)
        test.assertEqual(wp.types.type_is_struct(a), kind is Kind.STRUCT and not is_inst)
        test.assertEqual(wp.types.type_is_array(a), kind is Kind.ARRAY and not is_inst)
        test.assertEqual(wp.types.type_is_tile(a), kind is Kind.TILE and not is_inst)

        test.assertEqual(wp.types.is_int(a), kind is Kind.INT and is_inst)
        test.assertEqual(wp.types.is_float(a), kind is Kind.FLOAT and is_inst)
        test.assertEqual(wp.types.is_scalar(a), kind in (Kind.INT, Kind.FLOAT) and is_inst)
        test.assertEqual(wp.types.is_vector(a), kind is Kind.VECTOR and is_inst)
        test.assertEqual(wp.types.is_matrix(a), kind is Kind.MATRIX and is_inst)
        test.assertEqual(wp.types.is_quaternion(a), kind is Kind.QUATERNION and is_inst)
        test.assertEqual(wp.types.is_composite(a), kind >= Kind.VECTOR and kind <= Kind.TRANSFORMATION and is_inst)
        test.assertEqual(wp.types.is_value(a), kind <= Kind.TRANSFORMATION and is_inst)
        test.assertEqual(wp.types.is_struct(a), kind is Kind.STRUCT and is_inst)
        test.assertEqual(wp.types.is_array(a), kind is Kind.ARRAY and is_inst)
        test.assertEqual(wp.types.is_tile(a), kind is Kind.TILE and is_inst)

    # Types.

    check(int, Kind.INT, is_inst=False)
    check(wp.int32, Kind.INT, is_inst=False)
    check(wp.int16, Kind.INT, is_inst=False)
    check(wp.uint64, Kind.INT, is_inst=False)

    check(float, Kind.FLOAT, is_inst=False)
    check(wp.float32, Kind.FLOAT, is_inst=False)
    check(wp.float16, Kind.FLOAT, is_inst=False)

    check(wp.vec3, Kind.VECTOR, is_inst=False)
    check(wp.vec2i, Kind.VECTOR, is_inst=False)
    check(vec8us, Kind.VECTOR, is_inst=False)

    check(wp.mat22, Kind.MATRIX, is_inst=False)
    check(wp.mat33h, Kind.MATRIX, is_inst=False)
    check(mat55d, Kind.MATRIX, is_inst=False)

    check(wp.quat, Kind.QUATERNION, is_inst=False)
    check(wp.quath, Kind.QUATERNION, is_inst=False)

    check(wp.transform, Kind.TRANSFORMATION, is_inst=False)
    check(wp.transformd, Kind.TRANSFORMATION, is_inst=False)

    check(Foo, Kind.STRUCT, is_inst=False)

    check(wp.array, Kind.ARRAY, is_inst=False)
    check(wp.fixedarray, Kind.ARRAY, is_inst=False)
    check(wp.fabricarray, Kind.ARRAY, is_inst=False)
    check(wp.indexedarray, Kind.ARRAY, is_inst=False)

    check(wp.tile, Kind.TILE, is_inst=False)

    # Instances.

    check(123, Kind.INT, is_inst=True)
    check(wp.int32(123), Kind.INT, is_inst=True)
    check(wp.int16(123), Kind.INT, is_inst=True)
    check(wp.uint64(123), Kind.INT, is_inst=True)

    check(1.23, Kind.FLOAT, is_inst=True)
    check(wp.float32(1.23), Kind.FLOAT, is_inst=True)
    check(wp.float16(1.23), Kind.FLOAT, is_inst=True)

    check(wp.vec3(*range(3)), Kind.VECTOR, is_inst=True)
    check(wp.vec2i(*range(2)), Kind.VECTOR, is_inst=True)
    check(vec8us(*range(8)), Kind.VECTOR, is_inst=True)

    check(wp.mat22(*range(4)), Kind.MATRIX, is_inst=True)
    check(wp.mat33h(*range(9)), Kind.MATRIX, is_inst=True)
    check(mat55d(*range(25)), Kind.MATRIX, is_inst=True)

    check(wp.quat(*range(4)), Kind.QUATERNION, is_inst=True)
    check(wp.quath(*range(4)), Kind.QUATERNION, is_inst=True)

    check(wp.transform(*range(7)), Kind.TRANSFORMATION, is_inst=True)
    check(wp.transformd(*range(7)), Kind.TRANSFORMATION, is_inst=True)

    check(Foo(), Kind.STRUCT, is_inst=True)

    check(wp.array(dtype=int), Kind.ARRAY, is_inst=True)
    check(wp.array(ndim=3, dtype=float), Kind.ARRAY, is_inst=True)
    check(wp.array3d(((1, 2, 3),) * 2, dtype=wp.float16), Kind.ARRAY, is_inst=True)
    check(wp.fixedarray(dtype=int), Kind.ARRAY, is_inst=True)
    check(wp.fabricarray(dtype=float), Kind.ARRAY, is_inst=True)
    check(wp.indexedarray(dtype=wp.float16), Kind.ARRAY, is_inst=True)

    check(wp.array((1, 2, 3), dtype=wp.uint16, device=device), Kind.ARRAY, is_inst=True)
    check(wp.zeros(1, dtype=wp.float64, device=device), Kind.ARRAY, is_inst=True)

    check(wp.tile(dtype=float, shape=(2, 2)), Kind.TILE, is_inst=True)
    check(wp.tile(dtype=wp.float16, shape=(2, 2)), Kind.TILE, is_inst=True)


devices = [x for x in get_test_devices() if x.is_cpu]


class TestTypes(unittest.TestCase):
    def test_bool(self):
        value = wp.bool(False)
        self.assertIsInstance(bool(value), bool)
        self.assertIsInstance(int(value), int)
        self.assertIsInstance(float(value), float)
        self.assertEqual(bool(value), False)
        self.assertEqual(int(value), 0)
        self.assertEqual(float(value), 0.0)
        try:
            ctypes.c_bool(value)
        except Exception:
            self.fail()

        value = wp.bool(True)
        self.assertIsInstance(bool(value), bool)
        self.assertIsInstance(int(value), int)
        self.assertIsInstance(float(value), float)
        self.assertEqual(bool(value), True)
        self.assertEqual(int(value), 1)
        self.assertEqual(float(value), 1.0)
        try:
            ctypes.c_bool(value)
        except Exception:
            self.fail()

        value = wp.bool(0.0)
        self.assertIsInstance(bool(value), bool)
        self.assertIsInstance(int(value), int)
        self.assertIsInstance(float(value), float)
        self.assertEqual(bool(value), False)
        self.assertEqual(int(value), 0)
        self.assertEqual(float(value), 0.0)
        try:
            ctypes.c_bool(value)
        except Exception:
            self.fail()

        value = wp.bool(123)
        self.assertIsInstance(bool(value), bool)
        self.assertIsInstance(int(value), int)
        self.assertIsInstance(float(value), float)
        self.assertEqual(bool(value), True)
        self.assertEqual(int(value), 1)
        self.assertEqual(float(value), 1.0)
        try:
            ctypes.c_bool(value)
        except Exception:
            self.fail()

    def test_constant(self):
        const = wp.constant(123)
        self.assertEqual(const, 123)

        const = wp.constant(1.25)
        self.assertEqual(const, 1.25)

        const = wp.constant(True)
        self.assertEqual(const, True)

        const = wp.constant(wp.float16(1.25))
        self.assertEqual(const.value, 1.25)

        const = wp.constant(wp.int16(123))
        self.assertEqual(const.value, 123)

        const = wp.constant(wp.vec3i(1, 2, 3))
        self.assertEqual(const, wp.vec3i(1, 2, 3))

    def test_constant_error_invalid_type(self):
        with self.assertRaisesRegex(TypeError, r"Invalid constant type: <class 'tuple'>$"):
            wp.constant((1, 2, 3))

    def test_vector_assign(self):
        v = wp.vec3s()
        v[0] = 1
        v[1] = wp.int8(2)
        v[2] = np.int8(3)
        self.assertEqual(v, (1, 2, 3))

        v = wp.vec3h()
        v[0] = 1.0
        v[1] = wp.float16(2.0)
        v[2] = np.float16(3.0)
        self.assertEqual(v, (1.0, 2.0, 3.0))

    def test_legacy_scalar_return_types(self):
        old_setting = wp.config.legacy_scalar_return_types

        try:
            wp.config.legacy_scalar_return_types = True

            vec3h = wp.types.vector(3, wp.float16)
            vec3d = wp.types.vector(3, wp.float64)
            vec3s = wp.types.vector(3, wp.int16)
            self.assertIsInstance(vec3h(1.0, 2.0, 3.0)[0], float)
            self.assertIsInstance(vec3d(1.0, 2.0, 3.0)[0], float)
            self.assertIsInstance(vec3s(1, 2, 3)[0], int)

            mat22h = wp.types.matrix((2, 2), wp.float16)
            mat22d = wp.types.matrix((2, 2), wp.float64)
            mat22s = wp.types.matrix((2, 2), wp.int16)
            self.assertIsInstance(mat22h(1, 2, 3, 4)[0, 0], float)
            self.assertIsInstance(mat22d(1, 2, 3, 4)[0, 0], float)
            self.assertIsInstance(mat22s(1, 2, 3, 4)[0, 0], int)
        finally:
            wp.config.legacy_scalar_return_types = old_setting

    def test_vector_error_invalid_arg_count(self):
        with self.assertRaisesRegex(
            ValueError, r"Invalid number of arguments in vector constructor, expected 3 elements, got 2$"
        ):
            wp.vec3(1, 2)

    def test_vector_error_invalid_ptr(self):
        with self.assertRaisesRegex(RuntimeError, r"NULL pointer exception"):
            wp.vec3.from_ptr(0)

    def test_vector_error_invalid_get_item_key(self):
        v = wp.vec3(1, 2, 3)

        with self.assertRaisesRegex(KeyError, r"Invalid key None, expected int or slice"):
            v[None]

    def test_vector_error_invalid_set_item_key(self):
        v = wp.vec3(1, 2, 3)
        with self.assertRaisesRegex(KeyError, r"Invalid key None, expected int or slice"):
            v[None] = 0

    def test_vector_error_invalid_set_item_value(self):
        v1 = wp.vec3i(1, 2, 3)
        v2 = wp.vec3h(1, 2, 3)

        with self.assertRaisesRegex(TypeError, r"Expected to assign a `int32` value but got `str` instead"):
            v1[0] = "123.0"

        with self.assertRaisesRegex(
            TypeError, r"Expected to assign a slice from a sequence of `int32` values but got `vec3i` instead"
        ):
            v1[:1] = (v1,)

        with self.assertRaisesRegex(ValueError, r"Can only assign sequence of same size"):
            v1[:1] = (1, 2)

        with self.assertRaisesRegex(
            TypeError, r"Expected to assign a slice from a sequence of `float16` values but got `vec3h` instead"
        ):
            v2[:1] = (v2,)

    def test_matrix(self):
        for dtype in (*wp._src.types.float_types, float):

            def make_scalar(x, dtype=dtype):
                # Cast to the correct integer type to simulate wrapping.
                if dtype in wp._src.types.int_types:
                    return dtype._type_(x).value

                return x

            def make_vec(*args, dtype=dtype):
                if dtype in wp._src.types.int_types:
                    # Cast to the correct integer type to simulate wrapping.
                    return tuple(dtype._type_(x).value for x in args)

                return args

            def make_mat(*args, dtype=dtype):
                if dtype in wp._src.types.int_types:
                    # Cast to the correct integer type to simulate wrapping.
                    return tuple(tuple(dtype._type_(x).value for x in row) for row in args)

                return args

            mat22_cls = wp.types.matrix((2, 2), dtype)
            mat33_cls = wp.types.matrix((3, 3), dtype)
            vec2_cls = wp.types.vector(2, dtype)

            m = mat33_cls(((1, 2, 3), (4, 5, 6), (7, 8, 9)))
            self.assertEqual(m[0][0], make_scalar(1))
            self.assertEqual(m[0][1], make_scalar(2))
            self.assertEqual(m[0][2], make_scalar(3))
            self.assertEqual(m[1][0], make_scalar(4))
            self.assertEqual(m[1][1], make_scalar(5))
            self.assertEqual(m[1][2], make_scalar(6))
            self.assertEqual(m[2][0], make_scalar(7))
            self.assertEqual(m[2][1], make_scalar(8))
            self.assertEqual(m[2][2], make_scalar(9))
            self.assertEqual(m[0, 0], make_scalar(1))
            self.assertEqual(m[0, 1], make_scalar(2))
            self.assertEqual(m[0, 2], make_scalar(3))
            self.assertEqual(m[1, 0], make_scalar(4))
            self.assertEqual(m[1, 1], make_scalar(5))
            self.assertEqual(m[1, 2], make_scalar(6))
            self.assertEqual(m[2, 0], make_scalar(7))
            self.assertEqual(m[2, 1], make_scalar(8))
            self.assertEqual(m[2, 2], make_scalar(9))
            self.assertSequenceEqual(m[0], make_vec(1, 2, 3))
            self.assertSequenceEqual(m[1], make_vec(4, 5, 6))
            self.assertSequenceEqual(m[2], make_vec(7, 8, 9))
            self.assertSequenceEqual(m[0][1:3], make_vec(2, 3))
            self.assertSequenceEqual(m[1][0:2], make_vec(4, 5))
            self.assertSequenceEqual(m[2][0:3], make_vec(7, 8, 9))
            # self.assertSequenceEqual(m[0, 1:3], make_vec(2, 3))
            # self.assertSequenceEqual(m[1, 0:2], make_vec(4, 5))
            # self.assertSequenceEqual(m[2, 0:3], make_vec(7, 8, 9))
            self.assertSequenceEqual(m, make_mat((1, 2, 3), (4, 5, 6), (7, 8, 9)))

            m[1, 0] = -4
            self.assertEqual(m[0][0], make_scalar(1))
            self.assertEqual(m[0][1], make_scalar(2))
            self.assertEqual(m[0][2], make_scalar(3))
            self.assertEqual(m[1][0], make_scalar(-4))
            self.assertEqual(m[1][1], make_scalar(5))
            self.assertEqual(m[1][2], make_scalar(6))
            self.assertEqual(m[2][0], make_scalar(7))
            self.assertEqual(m[2][1], make_scalar(8))
            self.assertEqual(m[2][2], make_scalar(9))
            self.assertEqual(m[0, 0], make_scalar(1))
            self.assertEqual(m[0, 1], make_scalar(2))
            self.assertEqual(m[0, 2], make_scalar(3))
            self.assertEqual(m[1, 0], make_scalar(-4))
            self.assertEqual(m[1, 1], make_scalar(5))
            self.assertEqual(m[1, 2], make_scalar(6))
            self.assertEqual(m[2, 0], make_scalar(7))
            self.assertEqual(m[2, 1], make_scalar(8))
            self.assertEqual(m[2, 2], make_scalar(9))
            self.assertSequenceEqual(m[0], make_vec(1, 2, 3))
            self.assertSequenceEqual(m[1], make_vec(-4, 5, 6))
            self.assertSequenceEqual(m[2], make_vec(7, 8, 9))
            self.assertSequenceEqual(m[0][1:3], make_vec(2, 3))
            self.assertSequenceEqual(m[1][0:2], make_vec(-4, 5))
            self.assertSequenceEqual(m[2][0:3], make_vec(7, 8, 9))
            # self.assertSequenceEqual(m[0, 1:3], make_vec(2, 3))
            # self.assertSequenceEqual(m[1, 0:2], make_vec(-4, 5))
            # self.assertSequenceEqual(m[2, 0:3], make_vec(7, 8, 9))
            self.assertSequenceEqual(m, make_mat((1, 2, 3), (-4, 5, 6), (7, 8, 9)))

            m[2] = (-7, 8, -9)
            self.assertEqual(m[0][0], make_scalar(1))
            self.assertEqual(m[0][1], make_scalar(2))
            self.assertEqual(m[0][2], make_scalar(3))
            self.assertEqual(m[1][0], make_scalar(-4))
            self.assertEqual(m[1][1], make_scalar(5))
            self.assertEqual(m[1][2], make_scalar(6))
            self.assertEqual(m[2][0], make_scalar(-7))
            self.assertEqual(m[2][1], make_scalar(8))
            self.assertEqual(m[2][2], make_scalar(-9))
            self.assertEqual(m[0, 0], make_scalar(1))
            self.assertEqual(m[0, 1], make_scalar(2))
            self.assertEqual(m[0, 2], make_scalar(3))
            self.assertEqual(m[1, 0], make_scalar(-4))
            self.assertEqual(m[1, 1], make_scalar(5))
            self.assertEqual(m[1, 2], make_scalar(6))
            self.assertEqual(m[2, 0], make_scalar(-7))
            self.assertEqual(m[2, 1], make_scalar(8))
            self.assertEqual(m[2, 2], make_scalar(-9))
            self.assertSequenceEqual(m[0], make_vec(1, 2, 3))
            self.assertSequenceEqual(m[1], make_vec(-4, 5, 6))
            self.assertSequenceEqual(m[2], make_vec(-7, 8, -9))
            self.assertSequenceEqual(m[0][1:3], make_vec(2, 3))
            self.assertSequenceEqual(m[1][0:2], make_vec(-4, 5))
            self.assertSequenceEqual(m[2][0:3], make_vec(-7, 8, -9))
            # self.assertSequenceEqual(m[0, 1:3], make_vec(2, 3))
            # self.assertSequenceEqual(m[1, 0:2], make_vec(-4, 5))
            # self.assertSequenceEqual(m[2, 0:3], make_vec(-7, 8, -9))
            self.assertSequenceEqual(m, make_mat((1, 2, 3), (-4, 5, 6), (-7, 8, -9)))

            m = mat22_cls(2, 4, 6, 8)
            # bfloat16 does not have named vector/matrix types yet, so
            # Python-side operator dispatch (pos, neg, add, etc.) is not available.
            if dtype is not wp.bfloat16:
                self.assertSequenceEqual(+m, make_mat((2, 4), (6, 8)))
                self.assertSequenceEqual(-m, make_mat((-2, -4), (-6, -8)))
                self.assertSequenceEqual(m + mat22_cls(1, 1, 1, 1), make_mat((3, 5), (7, 9)))
                self.assertSequenceEqual(m - mat22_cls(1, 1, 1, 1), make_mat((1, 3), (5, 7)))
                self.assertSequenceEqual(m * dtype(2), make_mat((4, 8), (12, 16)))
                self.assertSequenceEqual(dtype(2) * m, make_mat((4, 8), (12, 16)))
                self.assertSequenceEqual(m / dtype(2), make_mat((1, 2), (3, 4)))
                self.assertSequenceEqual(dtype(24) / m, make_mat((12, 6), (4, 3)))

            if dtype is not wp.bfloat16:
                self.assertSequenceEqual(m * vec2_cls(1, 2), make_vec(10, 22))
                self.assertSequenceEqual(m @ vec2_cls(1, 2), make_vec(10, 22))
                self.assertSequenceEqual(vec2_cls(1, 2) * m, make_vec(14, 20))
                self.assertSequenceEqual(vec2_cls(1, 2) @ m, make_vec(14, 20))

            self.assertTrue(m != mat22_cls(1, 2, 3, 4))
            self.assertEqual(
                str(m),
                "[{}]".format(",\n ".join("[{}]".format(", ".join(str(y) for y in m[x])) for x in range(m._shape_[0]))),
            )

            # Copy constructor.
            m_copy = mat22_cls(m)
            m_copy[0, 0] = 123
            self.assertSequenceEqual(m, make_mat((2, 4), (6, 8)))
            self.assertSequenceEqual(m_copy, make_mat((123, 4), (6, 8)))

            # Check added purely for coverage reasons but is this really a desired
            # behavior? Not allowing to define new attributes using systems like
            # `__slots__` could help improving memory usage.
            m.foo = 123
            self.assertEqual(m.foo, 123)

    def test_matrix_error_invalid_arg_count(self):
        with self.assertRaisesRegex(
            ValueError, r"Invalid number of arguments in matrix constructor, expected 4 elements, got 3$"
        ):
            wp.mat22(1, 2, 3)

    def test_matrix_error_invalid_row_count(self):
        with self.assertRaisesRegex(
            TypeError, r"Invalid argument in matrix constructor, expected row of length 2, got \(1, 2, 3\)$"
        ):
            wp.mat22((1, 2, 3), (3, 4, 5))

    def test_matrix_error_invalid_ptr(self):
        with self.assertRaisesRegex(RuntimeError, r"NULL pointer exception"):
            wp.mat22.from_ptr(0)

    def test_matrix_error_invalid_set_row_index(self):
        m = wp.mat22(1, 2, 3, 4)
        with self.assertRaisesRegex(IndexError, r"Invalid row index$"):
            m.set_row(2, (0, 0))

    def test_matrix_error_invalid_get_item_key(self):
        m = wp.mat22(1, 2, 3, 4)

        with self.assertRaisesRegex(KeyError, r"Invalid key None, expected int or pair of ints"):
            m[None]

    def test_matrix_error_invalid_get_item_key_length(self):
        m = wp.mat22(1, 2, 3, 4)

        with self.assertRaisesRegex(KeyError, r"Invalid key, expected one or two indices, got 3"):
            m[0, 1, 2]

    def test_matrix_error_invalid_set_item_key(self):
        m = wp.mat22(1, 2, 3, 4)
        with self.assertRaisesRegex(KeyError, r"Invalid key None, expected int or pair of ints"):
            m[None] = 0

    def test_matrix_error_invalid_set_item_key_length(self):
        m = wp.mat22(1, 2, 3, 4)

        with self.assertRaisesRegex(KeyError, r"Invalid key, expected one or two indices, got 3"):
            m[0, 1, 2] = (0, 0)

    def test_matrix_error_invalid_set_item_value(self):
        m = wp.mat22h(1, 2, 3, 4)

        with self.assertRaisesRegex(TypeError, r"Expected to assign a `float16` value but got `str` instead"):
            m[0, 0] = "123.0"

        with self.assertRaisesRegex(TypeError, r"Expected to assign a `float16` value but got `str` instead"):
            m[0][0] = "123.0"

        with self.assertRaisesRegex(
            TypeError, r"Expected to assign a slice from a sequence of `float16` values but got `mat22h` instead"
        ):
            m[0] = (m,)

        with self.assertRaisesRegex(ValueError, r"Can only assign sequence of same size"):
            m[0][:1] = (1, 2)

    def test_vector_default_constructor(self):
        for dtype in wp._src.types.scalar_types:
            with self.subTest(dtype=dtype.__name__):
                v = wp.types.vector(3, dtype)()
                self.assertEqual(storage_bytes(v), bytes(ctypes.sizeof(v)))

                m = wp.types.matrix((2, 3), dtype)()
                self.assertEqual(storage_bytes(m), bytes(ctypes.sizeof(m)))

    def test_vector_from_components(self):
        for warp_type, numpy_type in NUMPY_DTYPE_PAIRS:
            vec3 = wp.types.vector(3, warp_type)
            with self.subTest(dtype=warp_type.__name__):
                if numpy_type is np.bool_:
                    # Any non-zero value is stored as `True`.
                    self.assertEqual(storage_bytes(vec3(True, False, 2)), np.array((1, 0, 1), dtype=np.bool_).tobytes())
                elif np.dtype(numpy_type).kind == "f":
                    self.assertEqual(
                        storage_bytes(vec3(1.5, -2.0, 0.25)), np.array((1.5, -2.0, 0.25), dtype=numpy_type).tobytes()
                    )
                    self.assertEqual(
                        storage_bytes(vec3(np.float64(1.5), wp.float32(-2.0), 0)),
                        np.array((1.5, -2.0, 0.0), dtype=numpy_type).tobytes(),
                    )
                else:
                    # Out-of-range integers wrap, as in C.
                    self.assertEqual(
                        storage_bytes(vec3(2**40 + 1, -1, 7)),
                        np.array((2**40 + 1, -1, 7), dtype=np.int64).astype(numpy_type).tobytes(),
                    )
                    self.assertEqual(
                        storage_bytes(vec3(np.int64(1), warp_type(2), IntEnumValue.SEVEN)),
                        np.array((1, 2, 7), dtype=numpy_type).tobytes(),
                    )

        # Float16 and bfloat16 values round as their scalar conversions do.
        self.assertEqual(
            storage_bytes(wp.vec3h(0.1, 1.0, 3.0)),
            np.array([wp._src.types.float_to_half_bits(x) for x in (0.1, 1.0, 3.0)], dtype=np.uint16).tobytes(),
        )
        vec3bf16 = wp.types.vector(3, wp.bfloat16)
        self.assertEqual(
            storage_bytes(vec3bf16(0.1, 1.0, 3.0)),
            np.array([wp._src.types.float_to_bfloat16_bits(x) for x in (0.1, 1.0, 3.0)], dtype=np.uint16).tobytes(),
        )

        with self.assertRaises(TypeError):
            wp.vec3f("a", 2.0, 3.0)

        with self.assertRaises(TypeError):
            wp.vec3f(None, 2.0, 3.0)

        with self.assertRaises(TypeError):
            wp.vec3i(1.5, 2, 3)

    def test_vector_from_sequence(self):
        expected = np.array((1.5, -2.0, 0.25), dtype=np.float32).tobytes()
        self.assertEqual(storage_bytes(wp.vec3f((1.5, -2.0, 0.25))), expected)
        self.assertEqual(storage_bytes(wp.vec3f([1.5, -2.0, 0.25])), expected)
        self.assertEqual(storage_bytes(wp.vec3f(namedtuple("Point", "x y z")(1.5, -2.0, 0.25))), expected)
        self.assertEqual(storage_bytes(wp.vec3f(((1.5, -2.0, 0.25),))), expected)
        self.assertEqual(storage_bytes(wp.vec3f(range(3))), np.array((0, 1, 2), dtype=np.float32).tobytes())

        # A one-component vector reaches the value through nested sequences.
        vec1f = wp.types.vector(1, wp.float32)
        self.assertEqual(storage_bytes(vec1f((5.0,))), np.array((5.0,), dtype=np.float32).tobytes())
        self.assertEqual(storage_bytes(vec1f(((5.0,),))), np.array((5.0,), dtype=np.float32).tobytes())
        self.assertEqual(storage_bytes(vec1f([[5.0]])), np.array((5.0,), dtype=np.float32).tobytes())

        # An empty sequence leaves the vector zeroed.
        self.assertEqual(storage_bytes(wp.vec3f(())), bytes(12))
        self.assertEqual(storage_bytes(wp.vec3f([])), bytes(12))

        self.assertEqual(
            storage_bytes(wp.vec3h((1.5, -2.0, 0.25))), np.array((1.5, -2.0, 0.25), dtype=np.float16).tobytes()
        )
        self.assertEqual(storage_bytes(wp.vec3i([2**40 + 1, -1, 7])), np.array((1, -1, 7), dtype=np.int32).tobytes())

        with self.assertRaisesRegex(
            ValueError, r"Invalid number of arguments in vector constructor, expected 3 elements, got 2$"
        ):
            wp.vec3f((1.0, 2.0))

        with self.assertRaises(TypeError):
            wp.vec3f(("a", 2.0, 3.0))

        with self.assertRaises(TypeError):
            wp.vec3i((1.5, 2, 3))

    def test_vector_fill(self):
        for warp_type, numpy_type in NUMPY_DTYPE_PAIRS:
            vec3 = wp.types.vector(3, warp_type)
            with self.subTest(dtype=warp_type.__name__):
                if numpy_type is np.bool_:
                    self.assertEqual(storage_bytes(vec3(True)), np.ones(3, dtype=np.bool_).tobytes())
                    self.assertEqual(storage_bytes(vec3(2)), np.ones(3, dtype=np.bool_).tobytes())
                    self.assertEqual(storage_bytes(vec3(0)), np.zeros(3, dtype=np.bool_).tobytes())
                    self.assertEqual(storage_bytes(vec3(np.bool_(True))), np.ones(3, dtype=np.bool_).tobytes())
                elif np.dtype(numpy_type).kind == "f":
                    self.assertEqual(storage_bytes(vec3(1.5)), np.full(3, 1.5, dtype=numpy_type).tobytes())
                    self.assertEqual(storage_bytes(vec3(2)), np.full(3, 2.0, dtype=numpy_type).tobytes())
                    self.assertEqual(storage_bytes(vec3(True)), np.full(3, 1.0, dtype=numpy_type).tobytes())
                    self.assertEqual(storage_bytes(vec3(np.float32(1.5))), np.full(3, 1.5, dtype=numpy_type).tobytes())
                    self.assertEqual(storage_bytes(vec3(warp_type(1.5))), np.full(3, 1.5, dtype=numpy_type).tobytes())
                    self.assertEqual(
                        storage_bytes(vec3(FloatSubclass(1.5))), np.full(3, 1.5, dtype=numpy_type).tobytes()
                    )
                else:
                    self.assertEqual(storage_bytes(vec3(7)), np.full(3, 7, dtype=numpy_type).tobytes())
                    self.assertEqual(storage_bytes(vec3(True)), np.full(3, 1, dtype=numpy_type).tobytes())
                    self.assertEqual(storage_bytes(vec3(np.int64(7))), np.full(3, 7, dtype=numpy_type).tobytes())
                    self.assertEqual(storage_bytes(vec3(warp_type(7))), np.full(3, 7, dtype=numpy_type).tobytes())
                    self.assertEqual(storage_bytes(vec3(IntEnumValue.SEVEN)), np.full(3, 7, dtype=numpy_type).tobytes())
                    self.assertEqual(
                        storage_bytes(vec3(2**40 + 1)),
                        np.full(3, 2**40 + 1, dtype=np.int64).astype(numpy_type).tobytes(),
                    )

        vec3bf16 = wp.types.vector(3, wp.bfloat16)
        self.assertEqual(
            storage_bytes(vec3bf16(0.1)),
            np.full(3, wp._src.types.float_to_bfloat16_bits(0.1), dtype=np.uint16).tobytes(),
        )

        with self.assertRaises(TypeError):
            wp.vec3i(1.5)

    def test_matrix_from_components(self):
        for warp_type, numpy_type in NUMPY_DTYPE_PAIRS:
            mat23 = wp.types.matrix((2, 3), warp_type)
            with self.subTest(dtype=warp_type.__name__):
                if numpy_type is np.bool_:
                    values = (True, False, 2, 0, 1, True)
                    expected = np.array((1, 0, 1, 0, 1, 1), dtype=np.bool_).tobytes()
                elif np.dtype(numpy_type).kind == "f":
                    values = (1.5, -2.0, 0.25, 4.0, 5.0, 6.0)
                    expected = np.array(values, dtype=numpy_type).tobytes()
                else:
                    values = (2**40 + 1, -1, 7, 4, 5, 6)
                    expected = np.array(values, dtype=np.int64).astype(numpy_type).tobytes()

                # Components are stored row by row.
                self.assertEqual(storage_bytes(mat23(*values)), expected)
                self.assertEqual(storage_bytes(mat23(values)), expected)
                self.assertEqual(storage_bytes(mat23(list(values))), expected)

        mat22h = wp.types.matrix((2, 2), wp.float16)
        self.assertEqual(
            storage_bytes(mat22h(0.1, 1.0, 2.0, 3.0)),
            np.array([wp._src.types.float_to_half_bits(x) for x in (0.1, 1.0, 2.0, 3.0)], dtype=np.uint16).tobytes(),
        )

        # An empty sequence leaves the matrix zeroed.
        self.assertEqual(storage_bytes(wp.mat22f(())), bytes(16))

        with self.assertRaises(TypeError):
            wp.mat22f("a", 2.0, 3.0, 4.0)

        with self.assertRaises(TypeError):
            wp.types.matrix((2, 2), wp.int32)(1.5, 2, 3, 4)

    def test_matrix_from_rows(self):
        mat23f = wp.types.matrix((2, 3), wp.float32)
        expected = np.array(((1.5, -2.0, 0.25), (4.0, 5.0, 6.0)), dtype=np.float32).tobytes()
        self.assertEqual(storage_bytes(mat23f((1.5, -2.0, 0.25), (4.0, 5.0, 6.0))), expected)
        self.assertEqual(storage_bytes(mat23f([1.5, -2.0, 0.25], [4.0, 5.0, 6.0])), expected)
        self.assertEqual(storage_bytes(mat23f(((1.5, -2.0, 0.25), (4.0, 5.0, 6.0)))), expected)
        self.assertEqual(
            storage_bytes(mat23f(*np.array(((1.5, -2.0, 0.25), (4.0, 5.0, 6.0)), dtype=np.float64))), expected
        )

        # Rows nested in one sequence, and rows of different types.
        self.assertEqual(storage_bytes(mat23f([[1.5, -2.0, 0.25], [4.0, 5.0, 6.0]])), expected)
        self.assertEqual(storage_bytes(mat23f((1.5, -2.0, 0.25), [4.0, 5.0, 6.0])), expected)
        self.assertEqual(storage_bytes(mat23f((1.5, -2.0, 0.25), np.array((4.0, 5.0, 6.0)))), expected)
        self.assertEqual(storage_bytes(mat23f([1.5, -2.0, 0.25], range(4, 7))), expected)

        # Rows that ctypes doesn't take as sequences are read component by component.
        self.assertEqual(storage_bytes(mat23f({0: 1.5, 1: -2.0, 2: 0.25}, {0: 4.0, 1: 5.0, 2: 6.0})), expected)

        # Rows of another matrix type convert each component.
        m = wp.mat33d(0.1, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
        self.assertEqual(
            storage_bytes(wp.mat33f(m)),
            np.array((0.1, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0), dtype=np.float32).tobytes(),
        )

        mat23i = wp.types.matrix((2, 3), wp.int32)
        self.assertEqual(
            storage_bytes(mat23i((2**40 + 1, -1, 7), (4, 5, 6))),
            np.array(((1, -1, 7), (4, 5, 6)), dtype=np.int32).tobytes(),
        )

        mat23h = wp.types.matrix((2, 3), wp.float16)
        self.assertEqual(
            storage_bytes(mat23h((1.5, -2.0, 0.25), (4.0, 5.0, 6.0))),
            np.array(((1.5, -2.0, 0.25), (4.0, 5.0, 6.0)), dtype=np.float16).tobytes(),
        )

        mat22bf16 = wp.types.matrix((2, 2), wp.bfloat16)
        self.assertEqual(
            storage_bytes(mat22bf16((0.1, 1.0), (2.0, 3.0))),
            np.array(
                [wp._src.types.float_to_bfloat16_bits(x) for x in (0.1, 1.0, 2.0, 3.0)], dtype=np.uint16
            ).tobytes(),
        )

        with self.assertRaises(TypeError):
            mat23f((1.5, "a", 0.25), (4.0, 5.0, 6.0))

        with self.assertRaises(TypeError):
            mat23f({0: 1.5, 1: "a", 2: 0.25}, {0: 4.0, 1: 5.0, 2: 6.0})

        with self.assertRaises(TypeError):
            mat23i((1.5, 2, 3), (4, 5, 6))

        with self.assertRaisesRegex(
            TypeError, r"Invalid argument in matrix constructor, expected row of length 3, got \(4.0, 5.0\)$"
        ):
            mat23f((1.5, -2.0, 0.25), (4.0, 5.0))

        # The first invalid row is the one reported.
        with self.assertRaisesRegex(TypeError, r"^(?!Invalid argument in matrix constructor)"):
            mat23f((1.5, "a", 0.25), (4.0, 5.0))

        with self.assertRaisesRegex(
            TypeError, r"Invalid argument in matrix constructor, expected row of length 3, got \(1.5, -2.0\)$"
        ):
            mat23f((1.5, -2.0), (4.0, "a", 6.0))

    def test_matrix_row_length_error_before_init(self):
        # A half-precision matrix reports a row of the wrong length before it looks up the native converter, which
        # needs `wp.init()`.
        result = run_python_subprocess(
            "import warp as wp; from warp._src import context; assert context.runtime is None; wp.mat22h((1,), (2,))",
            hide_gpu=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(
            result.stderr.strip().splitlines()[-1],
            "TypeError: Invalid argument in matrix constructor, expected row of length 2, got (1,)",
        )

    def test_matrix_fill(self):
        for warp_type, numpy_type in NUMPY_DTYPE_PAIRS:
            mat23 = wp.types.matrix((2, 3), warp_type)
            with self.subTest(dtype=warp_type.__name__):
                if numpy_type is np.bool_:
                    self.assertEqual(storage_bytes(mat23(True)), np.ones(6, dtype=np.bool_).tobytes())
                    self.assertEqual(storage_bytes(mat23(0)), np.zeros(6, dtype=np.bool_).tobytes())
                elif np.dtype(numpy_type).kind == "f":
                    self.assertEqual(storage_bytes(mat23(1.5)), np.full(6, 1.5, dtype=numpy_type).tobytes())
                    self.assertEqual(storage_bytes(mat23(2)), np.full(6, 2.0, dtype=numpy_type).tobytes())
                    self.assertEqual(storage_bytes(mat23(np.float32(1.5))), np.full(6, 1.5, dtype=numpy_type).tobytes())
                    self.assertEqual(storage_bytes(mat23(warp_type(1.5))), np.full(6, 1.5, dtype=numpy_type).tobytes())
                else:
                    self.assertEqual(storage_bytes(mat23(7)), np.full(6, 7, dtype=numpy_type).tobytes())
                    self.assertEqual(storage_bytes(mat23(np.int64(7))), np.full(6, 7, dtype=numpy_type).tobytes())
                    self.assertEqual(
                        storage_bytes(mat23(2**40 + 1)),
                        np.full(6, 2**40 + 1, dtype=np.int64).astype(numpy_type).tobytes(),
                    )

        with self.assertRaises(TypeError):
            wp.types.matrix((2, 2), wp.int32)(1.5)

    def test_vector_copy_constructor(self):
        for warp_type, numpy_type in NUMPY_DTYPE_PAIRS:
            vec3 = wp.types.vector(3, warp_type)
            with self.subTest(dtype=warp_type.__name__):
                if numpy_type is np.bool_:
                    src = vec3(True, False, True)
                elif np.dtype(numpy_type).kind == "f":
                    src = vec3(1.5, -2.0, 0.25)
                else:
                    src = vec3(1, -1, 7)

                src_bytes = storage_bytes(src)
                copy = vec3(src)
                self.assertEqual(storage_bytes(copy), src_bytes)

                # The copy owns its storage.
                copy[0] = 0
                self.assertEqual(storage_bytes(src), src_bytes)

        # Classes with the same type parameters copy into each other.
        expected = np.array((1.5, -2.0, 0.25), dtype=np.float32).tobytes()
        self.assertEqual(storage_bytes(wp.vec3f(wp.types.vector(3, wp.float32)(1.5, -2.0, 0.25))), expected)
        self.assertEqual(storage_bytes(wp.types.vector(3, wp.float32)(wp.vec3f(1.5, -2.0, 0.25))), expected)
        self.assertEqual(storage_bytes(wp.vec3f(wp.types.vector(3, float)(1.5, -2.0, 0.25))), expected)
        self.assertEqual(
            storage_bytes(wp.quatf(wp.quatf(1.5, -2.0, 0.25, 1.0))), storage_bytes(wp.quatf(1.5, -2.0, 0.25, 1.0))
        )

        # Other dtypes convert each component.
        self.assertEqual(
            storage_bytes(wp.vec3f(wp.vec3d(0.1, 0.2, 0.3))), np.array((0.1, 0.2, 0.3), dtype=np.float32).tobytes()
        )
        self.assertEqual(
            storage_bytes(wp.vec3h(wp.vec3f(1.5, -2.0, 0.25))), np.array((1.5, -2.0, 0.25), dtype=np.float16).tobytes()
        )
        self.assertEqual(
            storage_bytes(wp.vec3d(wp.vec3h(1.5, -2.0, 0.25))), np.array((1.5, -2.0, 0.25), dtype=np.float64).tobytes()
        )
        self.assertEqual(storage_bytes(wp.vec3f(wp.vec3i(1, -1, 7))), np.array((1, -1, 7), dtype=np.float32).tobytes())
        self.assertEqual(
            storage_bytes(wp.types.vector(3, wp.int8)(wp.vec3i(300, -1, 7))),
            np.array((300, -1, 7), dtype=np.int32).astype(np.int8).tobytes(),
        )
        self.assertEqual(
            storage_bytes(wp.vec3d(wp.types.vector(3, wp.uint64)(2**64 - 1, 0, 7))),
            np.array((2**64 - 1, 0, 7), dtype=np.uint64).astype(np.float64).tobytes(),
        )
        vec3b = wp.types.vector(3, wp.bool)
        self.assertEqual(storage_bytes(vec3b(wp.vec3f(0.0, 2.5, -1.0))), np.array((False, True, True)).tobytes())
        self.assertEqual(
            storage_bytes(wp.vec3f(vec3b(True, False, True))), np.array((1.0, 0.0, 1.0), dtype=np.float32).tobytes()
        )
        vec3bf16 = wp.types.vector(3, wp.bfloat16)
        self.assertEqual(
            storage_bytes(vec3bf16(wp.vec3h(1.5, -2.0, 0.25))),
            np.array([wp._src.types.float_to_bfloat16_bits(x) for x in (1.5, -2.0, 0.25)], dtype=np.uint16).tobytes(),
        )
        self.assertEqual(
            storage_bytes(wp.vec3h(vec3bf16(1.5, -2.0, 0.25))), np.array((1.5, -2.0, 0.25), dtype=np.float16).tobytes()
        )

        # `wp.handle` and `wp.uint64` values have the same storage.
        self.assertEqual(
            storage_bytes(wp.types.vector(3, wp.handle)(wp.types.vector(3, wp.uint64)(2**63, 1, 2))),
            np.array((2**63, 1, 2), dtype=np.uint64).tobytes(),
        )

        with self.assertRaises(TypeError):
            wp.vec3i(wp.vec3f(1.0, 2.0, 3.0))

        # Quaternions and four-component vectors convert into each other.
        expected = np.array((0.0, 0.0, 0.5, 1.0), dtype=np.float32).tobytes()
        self.assertEqual(storage_bytes(wp.quatf(wp.vec4f(0.0, 0.0, 0.5, 1.0))), expected)
        self.assertEqual(storage_bytes(wp.vec4f(wp.quatf(0.0, 0.0, 0.5, 1.0))), expected)

    def test_composite_copy_keeps_nan_payload(self):
        def assert_copy_keeps_bits(dtype, bits):
            for value_type in (wp.types.vector(3, dtype), wp.types.matrix((2, 2), dtype)):
                src = value_type()
                ctypes.memmove(ctypes.addressof(src), ctypes.byref(bits), ctypes.sizeof(bits))
                self.assertEqual(storage_bytes(value_type(src)), storage_bytes(src))

        # Signaling NaNs, which a conversion through a Python float turns into quiet NaNs.
        assert_copy_keeps_bits(wp.float16, ctypes.c_uint16(0x7C01))
        assert_copy_keeps_bits(wp.bfloat16, ctypes.c_uint16(0x7F81))
        assert_copy_keeps_bits(wp.float32, ctypes.c_uint32(0x7F800001))
        assert_copy_keeps_bits(wp.float64, ctypes.c_uint64(0x7FF0000000000001))

    def test_bool_composite_stores_true_as_one(self):
        # NumPy arrays and raw storage can hold a true bool as any nonzero byte, which kernels don't read as 1.
        # Constructors store 1, as they do for a Python `True`.
        vec2b = wp.types.vector(2, wp.bool)
        mat22b = wp.types.matrix((2, 2), wp.bool)
        mat21b = wp.types.matrix((2, 1), wp.bool)

        # Classes with the same type parameters.
        vec2b_alias = wp.types.vector(2, bool)
        mat22b_alias = wp.types.matrix((2, 2), bool)
        mat21b_alias = wp.types.matrix((2, 1), bool)
        self.assertIsNot(vec2b_alias, vec2b)
        self.assertIsNot(mat22b_alias, mat22b)
        self.assertIsNot(mat21b_alias, mat21b)

        self.assertEqual(storage_bytes(vec2b(np.frombuffer(b"\x02\x00", dtype=np.bool_))), b"\x01\x00")
        self.assertEqual(
            storage_bytes(mat22b(np.frombuffer(b"\x02\x00\x00\xff", dtype=np.bool_).reshape(2, 2))),
            b"\x01\x00\x00\x01",
        )
        self.assertEqual(storage_bytes(mat22b(np.frombuffer(b"\x02\x00\x00\xff", dtype=np.bool_))), b"\x01\x00\x00\x01")
        self.assertEqual(storage_bytes(mat21b(np.frombuffer(b"\x02\x00", dtype=np.bool_))), b"\x01\x00")

        src = vec2b.from_buffer_copy(b"\x02\x00")
        self.assertEqual(storage_bytes(vec2b(src)), b"\x01\x00")
        self.assertEqual(storage_bytes(vec2b_alias(src)), b"\x01\x00")

        src = mat22b.from_buffer_copy(b"\x02\x00\x00\xff")
        self.assertEqual(storage_bytes(mat22b(src)), b"\x01\x00\x00\x01")
        self.assertEqual(storage_bytes(mat22b_alias(src)), b"\x01\x00\x00\x01")

        src = mat21b.from_buffer_copy(b"\x02\x00")
        self.assertEqual(storage_bytes(mat21b(src)), b"\x01\x00")
        self.assertEqual(storage_bytes(mat21b_alias(src)), b"\x01\x00")

    def test_vector_from_numpy(self):
        for warp_type, numpy_type in NUMPY_DTYPE_PAIRS:
            vec3 = wp.types.vector(3, warp_type)
            with self.subTest(dtype=warp_type.__name__):
                if numpy_type is np.bool_:
                    a = np.array((True, False, True))
                elif np.dtype(numpy_type).kind == "f":
                    a = np.array((1.5, -2.0, 0.25), dtype=numpy_type)
                else:
                    a = np.array((1, 0, np.iinfo(numpy_type).max), dtype=numpy_type)

                a_bytes = a.tobytes()
                v = vec3(a)
                self.assertEqual(storage_bytes(v), a_bytes)

                # The vector owns its storage.
                a[0] = 0
                self.assertEqual(storage_bytes(v), a_bytes)

        # Strided and byte-swapped arrays.
        a = np.arange(9, dtype=np.float32).reshape(3, 3)[:, 0]
        self.assertEqual(storage_bytes(wp.vec3f(a)), np.array((0.0, 3.0, 6.0), dtype=np.float32).tobytes())
        a = np.array((1.5, -2.0, 0.25), dtype=">f4")
        self.assertEqual(storage_bytes(wp.vec3f(a)), np.array((1.5, -2.0, 0.25), dtype=np.float32).tobytes())

        # Other dtypes convert each component.
        a = np.array((0.1, 0.2, 0.3), dtype=np.float64)
        self.assertEqual(storage_bytes(wp.vec3f(a)), np.array((0.1, 0.2, 0.3), dtype=np.float32).tobytes())
        a = np.array((2**32 + 5, -1, 7), dtype=np.int64)
        self.assertEqual(storage_bytes(wp.vec3i(a)), np.array((5, -1, 7), dtype=np.int32).tobytes())
        a = np.array((1.5, -2.0, 0.25), dtype=np.float32)
        self.assertEqual(storage_bytes(wp.vec3h(a)), np.array((1.5, -2.0, 0.25), dtype=np.float16).tobytes())
        a = np.array((1, -2, 3), dtype=np.int64)
        self.assertEqual(storage_bytes(wp.vec3f(a)), np.array((1, -2, 3), dtype=np.float32).tobytes())
        a = np.array((2**64 - 1, 0, 7), dtype=np.uint64)
        self.assertEqual(storage_bytes(wp.vec3d(a)), a.astype(np.float64).tobytes())
        a = np.array((1.5, -2.0, 0.25), dtype=np.float16)
        self.assertEqual(storage_bytes(wp.vec3d(a)), np.array((1.5, -2.0, 0.25), dtype=np.float64).tobytes())
        a = np.array((True, False, True))
        self.assertEqual(storage_bytes(wp.vec3f(a)), np.array((1.0, 0.0, 1.0), dtype=np.float32).tobytes())
        a = np.array((0.0, 2.5, np.nan))
        self.assertEqual(storage_bytes(wp.types.vector(3, wp.bool)(a)), np.array((False, True, True)).tobytes())

        # A bfloat16 vector reads the values of a `uint16` array, not its bits.
        vec3bf16 = wp.types.vector(3, wp.bfloat16)
        self.assertEqual(
            storage_bytes(vec3bf16(np.array((1, 2, 3), dtype=np.uint16))),
            np.array([wp._src.types.float_to_bfloat16_bits(x) for x in (1.0, 2.0, 3.0)], dtype=np.uint16).tobytes(),
        )

        with self.assertRaises(TypeError):
            wp.vec3i(np.array((1.5, 2.0, 3.0)))

        with self.assertRaisesRegex(
            ValueError, r"Invalid number of arguments in vector constructor, expected 3 elements, got 4$"
        ):
            wp.vec3f(np.zeros(4, dtype=np.float32))

        with self.assertRaisesRegex(
            ValueError, r"Invalid number of arguments in vector constructor, expected 4 elements, got 2$"
        ):
            wp.vec4f(np.zeros((2, 2), dtype=np.float32))

    def test_matrix_copy_constructor(self):
        for warp_type, numpy_type in NUMPY_DTYPE_PAIRS:
            mat23 = wp.types.matrix((2, 3), warp_type)
            with self.subTest(dtype=warp_type.__name__):
                if numpy_type is np.bool_:
                    src = mat23(True, False, True, False, False, True)
                elif np.dtype(numpy_type).kind == "f":
                    src = mat23(1.5, -2.0, 0.25, 4.0, 5.0, 6.0)
                else:
                    src = mat23(1, -1, 7, 4, 5, 6)

                src_bytes = storage_bytes(src)
                copy = mat23(src)
                self.assertEqual(storage_bytes(copy), src_bytes)

                # The copy owns its storage.
                copy[0, 0] = 0
                self.assertEqual(storage_bytes(src), src_bytes)

        values = tuple(float(x) for x in range(36))
        self.assertEqual(
            storage_bytes(wp.spatial_matrixf(wp.spatial_matrixf(*values))), np.array(values, dtype=np.float32).tobytes()
        )

        # Classes with the same type parameters copy into each other.
        expected = np.arange(9, dtype=np.float32).tobytes()
        self.assertEqual(storage_bytes(wp.mat33f(wp.types.matrix((3, 3), wp.float32)(*range(9)))), expected)
        self.assertEqual(storage_bytes(wp.mat33f(wp.types.matrix((3, 3), float)(*range(9)))), expected)

        # Other dtypes convert each component.
        self.assertEqual(
            storage_bytes(wp.mat22f(wp.mat22d(0.1, 0.2, 0.3, 0.4))),
            np.array((0.1, 0.2, 0.3, 0.4), dtype=np.float32).tobytes(),
        )
        self.assertEqual(
            storage_bytes(wp.mat22h(wp.mat22f(1.5, -2.0, 0.25, 4.0))),
            np.array((1.5, -2.0, 0.25, 4.0), dtype=np.float16).tobytes(),
        )
        self.assertEqual(
            storage_bytes(wp.mat22f(wp.mat22h(1.5, -2.0, 0.25, 4.0))),
            np.array((1.5, -2.0, 0.25, 4.0), dtype=np.float32).tobytes(),
        )
        self.assertEqual(
            storage_bytes(wp.types.matrix((2, 3), wp.float64)(wp.types.matrix((2, 3), wp.float32)(*range(6)))),
            np.arange(6, dtype=np.float64).tobytes(),
        )
        self.assertEqual(
            storage_bytes(wp.types.matrix((1, 3), wp.float32)(wp.types.matrix((1, 3), wp.float64)(0.1, 0.2, 0.3))),
            np.array((0.1, 0.2, 0.3), dtype=np.float32).tobytes(),
        )
        self.assertEqual(
            storage_bytes(wp.types.matrix((2, 2), wp.int8)(wp.types.matrix((2, 2), wp.int32)(300, -1, 7, 8))),
            np.array((300, -1, 7, 8), dtype=np.int32).astype(np.int8).tobytes(),
        )

        # A half-precision matrix converts like a vector with the same components, NaNs included.
        src_matrix = wp.mat22h()
        src_vector = wp.vec4h()
        for i, bits in enumerate((0x7C01, 0xFE00, 0x3C00, 0xFC00)):
            ctypes.Array.__setitem__(src_matrix, i, bits)
            ctypes.Array.__setitem__(src_vector, i, bits)

        self.assertEqual(storage_bytes(wp.mat22f(src_matrix)), storage_bytes(wp.vec4f(src_vector)))
        self.assertEqual(storage_bytes(wp.mat22d(src_matrix)), storage_bytes(wp.vec4d(src_vector)))

    def test_matrix_from_numpy(self):
        for warp_type, numpy_type in NUMPY_DTYPE_PAIRS:
            mat23 = wp.types.matrix((2, 3), warp_type)
            with self.subTest(dtype=warp_type.__name__):
                if numpy_type is np.bool_:
                    a = np.array(((True, False, True), (False, False, True)))
                elif np.dtype(numpy_type).kind == "f":
                    a = np.array(((1.5, -2.0, 0.25), (4.0, 5.0, 6.0)), dtype=numpy_type)
                else:
                    a = np.array(((1, 0, np.iinfo(numpy_type).max), (4, 5, 6)), dtype=numpy_type)

                a_bytes = a.tobytes()
                m = mat23(a)
                self.assertEqual(storage_bytes(m), a_bytes)
                self.assertEqual(storage_bytes(mat23(a.ravel())), a_bytes)

                # The matrix owns its storage.
                a[0, 0] = 0
                self.assertEqual(storage_bytes(m), a_bytes)

        # Components follow the array's indices, whatever its memory layout.
        mat23f = wp.types.matrix((2, 3), wp.float32)
        expected = np.arange(6, dtype=np.float32).tobytes()
        self.assertEqual(
            storage_bytes(mat23f(np.asfortranarray(np.arange(6, dtype=np.float32).reshape(2, 3)))), expected
        )
        self.assertEqual(
            storage_bytes(mat23f(np.arange(6, dtype=np.float32).reshape(3, 2).T)),
            np.array(((0, 2, 4), (1, 3, 5)), dtype=np.float32).tobytes(),
        )
        self.assertEqual(
            storage_bytes(mat23f(np.arange(12, dtype=np.float32).reshape(2, 6)[:, ::2])),
            np.arange(0, 12, 2, dtype=np.float32).tobytes(),
        )

        # Other dtypes convert each component.
        a = np.linspace(0.1, 0.9, 9, dtype=np.float64).reshape(3, 3)
        self.assertEqual(storage_bytes(wp.mat33f(a)), a.astype(np.float32).tobytes())
        a = np.array(((1, -2, 3), (4, 5, 6)), dtype=np.int64)
        self.assertEqual(storage_bytes(mat23f(a)), a.astype(np.float32).tobytes())
        self.assertEqual(storage_bytes(mat23f(a.ravel())), a.astype(np.float32).tobytes())
        a = np.asfortranarray(np.arange(6, dtype=np.float64).reshape(2, 3))
        self.assertEqual(storage_bytes(mat23f(a)), np.arange(6, dtype=np.float32).tobytes())
        a = np.array(((1.5, -2.0, 0.25), (4.0, 5.0, 6.0)), dtype=np.float32)
        self.assertEqual(storage_bytes(wp.types.matrix((2, 3), wp.float16)(a)), a.astype(np.float16).tobytes())

        with self.assertRaisesRegex(
            ValueError, r"Invalid number of arguments in matrix constructor, expected 6 elements, got 3$"
        ):
            mat23f(np.zeros((3, 2), dtype=np.float32))

    def test_dtype_from_numpy(self):
        def test_conversions(np_type, warp_type):
            self.assertEqual(wp.dtype_from_numpy(np_type), warp_type)
            self.assertEqual(wp.dtype_from_numpy(np.dtype(np_type)), warp_type)

        test_conversions(np.float16, wp.float16)
        test_conversions(np.float32, wp.float32)
        test_conversions(np.float64, wp.float64)
        test_conversions(np.int8, wp.int8)
        test_conversions(np.int16, wp.int16)
        test_conversions(np.int32, wp.int32)
        test_conversions(np.int64, wp.int64)
        test_conversions(np.uint8, wp.uint8)
        test_conversions(np.uint16, wp.uint16)
        test_conversions(np.uint32, wp.uint32)
        test_conversions(np.uint64, wp.uint64)
        test_conversions(np.bool_, wp.bool)
        test_conversions(np.byte, wp.int8)
        test_conversions(np.ubyte, wp.uint8)

    def test_dtype_to_numpy(self):
        def test_conversions(warp_type, np_type):
            self.assertEqual(wp.dtype_to_numpy(warp_type), np_type)

        test_conversions(wp.float16, np.float16)
        test_conversions(wp.float32, np.float32)
        test_conversions(wp.float64, np.float64)
        test_conversions(wp.int8, np.int8)
        test_conversions(wp.int16, np.int16)
        test_conversions(wp.int32, np.int32)
        test_conversions(wp.int64, np.int64)
        test_conversions(wp.uint8, np.uint8)
        test_conversions(wp.uint16, np.uint16)
        test_conversions(wp.uint32, np.uint32)
        test_conversions(wp.uint64, np.uint64)
        test_conversions(wp.bool, np.bool_)

    def test_numpy_dtype_metadata(self):
        for warp_type, numpy_type in NUMPY_DTYPE_PAIRS:
            with self.subTest(warp_type=warp_type.__name__):
                dtype = warp_type.__numpy_dtype__
                self.assertIsInstance(dtype, np.dtype)
                self.assertEqual(dtype, np.dtype(numpy_type))
                self.assertFalse(hasattr(warp_type, "dtype"))
                self.assertFalse(hasattr(warp_type(1), "dtype"))

        for unsupported_type in (scalar_base, int_base, float_base, wp.bfloat16, wp.vec3, wp.mat33):
            with self.subTest(unsupported_type=unsupported_type.__name__):
                self.assertFalse(hasattr(unsupported_type, "__numpy_dtype__"))
        self.assertEqual(np.dtype(wp.bfloat16), np.dtype(object))
        self.assertIs(wp.dtype_to_numpy(wp.bfloat16), np.uint16)

    @unittest.skipIf(NUMPY_DTYPE_PROTOCOL_SUPPORTED, "Legacy dtype fallback only applies before NumPy 2.4")
    def test_numpy_dtype_legacy_fallback(self):
        for warp_type, numpy_type in NUMPY_DTYPE_PAIRS:
            with self.subTest(warp_type=warp_type.__name__):
                self.assertEqual(np.dtype(warp_type), np.dtype(object))
                self.assertTrue(np.zeros(3, dtype=warp_type).dtype.hasobject)
                source = np.array([0, 1, 2], dtype=wp.dtype_to_numpy(warp_type))
                self.assertEqual(source.dtype, np.dtype(numpy_type))
                self.assertFalse(source.dtype.hasobject)
                array = wp.from_numpy(source, device="cpu")
                self.assertIs(array.dtype, warp_type)
                np.testing.assert_array_equal(array.numpy(), source)

    @unittest.skipUnless(NUMPY_DTYPE_PROTOCOL_SUPPORTED, "NumPy dtype protocol requires NumPy 2.4 or later")
    def test_numpy_dtype_resolution(self):
        for warp_type, numpy_type in NUMPY_DTYPE_PAIRS:
            with self.subTest(warp_type=warp_type.__name__):
                self.assertEqual(np.dtype(warp_type), np.dtype(numpy_type))
                self.assertEqual(np.dtype(warp_type(1)), np.dtype(numpy_type))

        class FloatSubclass(wp.float32):
            pass

        self.assertEqual(np.dtype(FloatSubclass), np.dtype(np.float32))
        self.assertEqual(np.dtype(wp.handle), np.dtype(np.uint64))
        self.assertFalse(hasattr(wp.handle, "dtype"))

    @unittest.skipUnless(NUMPY_DTYPE_PROTOCOL_SUPPORTED, "NumPy dtype protocol requires NumPy 2.4 or later")
    def test_numpy_dtype_constructors(self):
        for warp_type, numpy_type in NUMPY_DTYPE_PAIRS:
            with self.subTest(warp_type=warp_type.__name__):
                expected_dtype = np.dtype(numpy_type)
                if expected_dtype.kind == "b":
                    values = [False, True, True]
                elif expected_dtype.kind == "f":
                    values = [-1.5, 0.0, 2.25]
                else:
                    limits = np.iinfo(numpy_type)
                    values = [limits.min, 0, limits.max]

                for constructor in (np.array, np.asarray):
                    with self.subTest(constructor=constructor.__name__):
                        actual = constructor(values, dtype=warp_type)
                        self.assertEqual(actual.dtype, expected_dtype)
                        np.testing.assert_array_equal(actual, constructor(values, dtype=numpy_type))

                for constructor, args in ((np.zeros, (3,)), (np.ones, (3,)), (np.full, (3, values[-1]))):
                    with self.subTest(constructor=constructor.__name__):
                        actual = constructor(*args, dtype=warp_type)
                        self.assertEqual(actual.dtype, expected_dtype)
                        self.assertEqual(actual.nbytes, actual.size * expected_dtype.itemsize)
                        self.assertFalse(actual.dtype.hasobject)
                        np.testing.assert_array_equal(actual, constructor(*args, dtype=numpy_type))

                self.assertEqual(np.empty(3, dtype=warp_type).dtype, expected_dtype)
                self.assertEqual(np.zeros(3, dtype=object).dtype, np.dtype(object))

    @unittest.skipUnless(NUMPY_DTYPE_PROTOCOL_SUPPORTED, "NumPy dtype protocol requires NumPy 2.4 or later")
    def test_numpy_dtype_structured_and_subarray(self):
        for warp_type, numpy_type in NUMPY_DTYPE_PAIRS:
            with self.subTest(warp_type=warp_type.__name__):
                for aligned in (False, True):
                    actual = np.dtype([("value", warp_type), ("tag", np.uint8)], align=aligned)
                    expected = np.dtype([("value", numpy_type), ("tag", np.uint8)], align=aligned)
                    self.assertEqual(actual, expected)
                    self.assertFalse(actual.hasobject)
                    np.testing.assert_array_equal(np.zeros(2, dtype=actual), np.zeros(2, dtype=expected))

                actual = np.dtype((warp_type, (2, 3)))
                self.assertEqual(actual, np.dtype((numpy_type, (2, 3))))
                self.assertFalse(actual.hasobject)

    @unittest.skipUnless(NUMPY_DTYPE_PROTOCOL_SUPPORTED, "NumPy dtype protocol requires NumPy 2.4 or later")
    def test_numpy_dtype_casting_and_buffers(self):
        for warp_type, numpy_type in NUMPY_DTYPE_PAIRS:
            with self.subTest(warp_type=warp_type.__name__):
                expected = np.array([0, 1, 2], dtype=numpy_type)
                converted = np.arange(3).astype(warp_type)
                self.assertEqual(converted.dtype, expected.dtype)
                np.testing.assert_array_equal(converted, expected)
                for actual in (expected.view(warp_type), np.frombuffer(expected.data, dtype=warp_type)):
                    self.assertEqual(actual.dtype, expected.dtype)
                    self.assertTrue(np.shares_memory(actual, expected))
                    np.testing.assert_array_equal(actual, expected)

    @unittest.skipUnless(NUMPY_DTYPE_PROTOCOL_SUPPORTED, "NumPy dtype protocol requires NumPy 2.4 or later")
    def test_numpy_dtype_promotion(self):
        for warp_type, numpy_type in NUMPY_DTYPE_PAIRS:
            with self.subTest(warp_type=warp_type.__name__):
                self.assertEqual(np.result_type(warp_type, np.float32), np.result_type(numpy_type, np.float32))
                self.assertEqual(np.promote_types(warp_type, np.int16), np.promote_types(numpy_type, np.int16))
                self.assertEqual(np.can_cast(warp_type, np.float64), np.can_cast(numpy_type, np.float64))
                if numpy_type in (np.float16, np.float32, np.float64):
                    self.assertEqual(np.finfo(warp_type).eps, np.finfo(numpy_type).eps)
                elif numpy_type is not np.bool_:
                    self.assertEqual(np.iinfo(warp_type).max, np.iinfo(numpy_type).max)

    @unittest.skipUnless(NUMPY_DTYPE_PROTOCOL_SUPPORTED, "NumPy dtype protocol requires NumPy 2.4 or later")
    def test_numpy_dtype_scalar_inference(self):
        value = wp.float32(1.25)
        self.assertEqual(np.asarray(value).dtype, np.dtype(object))
        self.assertEqual(np.array([value]).dtype, np.dtype(object))
        self.assertFalse(np.isscalar(value))
        explicit = np.array([value], dtype=wp.float32)
        np.testing.assert_array_equal(explicit, np.array([1.25], dtype=np.float32))

    @unittest.skipUnless(NUMPY_DTYPE_PROTOCOL_SUPPORTED, "NumPy dtype protocol requires NumPy 2.4 or later")
    def test_numpy_dtype_cpu_array_sharing(self):
        for warp_type, numpy_type in NUMPY_DTYPE_PAIRS:
            with self.subTest(warp_type=warp_type.__name__):
                source = np.array([0, 1, 2], dtype=warp_type)
                array = wp.array(source, dtype=warp_type, device="cpu", copy=False)
                self.assertIs(array.dtype, warp_type)
                self.assertEqual(array.ptr, source.ctypes.data)
                view = array.numpy()
                self.assertEqual(view.dtype, np.dtype(numpy_type))
                self.assertTrue(np.shares_memory(source, view))
                view[1] = 0
                self.assertEqual(source[1], 0)
                inferred = wp.from_numpy(source, device="cpu")
                self.assertIs(inferred.dtype, warp_type)
                np.testing.assert_array_equal(inferred.numpy(), source)

    def test_tuple_type_code_generation(self):
        """Test that tuple type annotations generate correct type codes."""
        # Test basic tuple types
        tuple_float_float = tuple[float, float]
        result = wp._src.types.get_type_code(tuple_float_float)
        self.assertEqual(result, "tpl2f4f4", "tuple[float, float] should generate 'tpl2f4f4'")

        # Test tuple with Warp vector types
        tuple_mixed = tuple[float, wp.vec3f, wp.vec3f]
        result = wp._src.types.get_type_code(tuple_mixed)
        self.assertEqual(result, "tpl3f4v3f4v3f4", "tuple[float, vec3f, vec3f] should generate 'tpl3f4v3f4v3f4'")

        # Test homogeneous tuple with ellipsis
        tuple_homogeneous = tuple[wp.vec3f, ...]
        result = wp._src.types.get_type_code(tuple_homogeneous)
        self.assertEqual(result, "tpl2v3f4?", "tuple[vec3f, ...] should generate 'tpl2v3f4?'")

        # Test single element tuple
        tuple_single = tuple[wp.int32]
        result = wp._src.types.get_type_code(tuple_single)
        self.assertEqual(result, "tpl1i4", "tuple[int32] should generate 'tpl1i4'")

        # Test tuple with multiple Warp types
        tuple_multi_warp = tuple[wp.vec3f, wp.mat33f, wp.quatf]
        result = wp._src.types.get_type_code(tuple_multi_warp)
        self.assertEqual(result, "tpl3v3f4m33f4qf4", "tuple[vec3f, mat33f, quatf] should generate 'tpl3v3f4m33f4qf4'")

        self.assertEqual(get_origin(tuple_mixed), tuple, "get_origin should return tuple")

        # Test that the fix doesn't break existing functionality
        # Test with built-in Python types
        tuple_builtin = tuple[int, str, bool]
        try:
            # This might fail because str and bool aren't Warp types, but it shouldn't crash
            wp._src.types.get_type_code(tuple_builtin)
        except TypeError as e:
            # Expected to fail for non-Warp types, but should be a clean TypeError
            self.assertIn("Unrecognized type", str(e))

    def test_types_equal_generic_rejects_invalid_ellipsis_pattern(self):
        with self.assertRaisesRegex(
            TypeError,
            r"An ellipsis sequence pattern must contain one type followed by Ellipsis, got .*",
        ):
            wp._src.types.types_equal_generic(
                (wp.float32, wp.float64, Ellipsis),
                (wp.float32, wp.float32),
            )

    def test_composite_types_repr(self):
        """Test that repr() works on Warp composite types (vectors, matrices, quaternions, transforms) without errors.

        Specifically tests the fix for the vector __repr__ recursion bug where type_repr(self)
        was called instead of type_repr(type(self)).
        """
        # Test vectors
        v2 = wp.vec2i(1, 2)
        v3 = wp.vec3f(1.0, 2.0, 3.0)
        v4 = wp.vec4d(1.0, 2.0, 3.0, 4.0)

        self.assertEqual(repr(v2), "vec2i([1, 2])")
        self.assertEqual(repr(v3), "vec3f([1.0, 2.0, 3.0])")
        self.assertEqual(repr(v4), "vec4d([float64(1.0), float64(2.0), float64(3.0), float64(4.0)])")

        # Test matrices
        m22 = wp.mat22f(1.0, 2.0, 3.0, 4.0)
        m33 = wp.mat33d([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])

        # Matrices don't have __repr__ defined, so they use default ctypes.Array repr
        # Just verify they don't cause recursion errors
        repr(m22)
        repr(m33)

        # Test quaternions
        q = wp.quatf(1.0, 0.0, 0.0, 0.0)
        # Quaternions also use default ctypes.Array repr
        repr(q)

        # Test transforms
        t = wp.transformf((1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0))
        repr(t)

        # Test that lists of vectors work
        vec_list = [wp.vec2i(i, i + 1) for i in range(5)]
        result = repr(vec_list)
        self.assertIn("vec2i", result)
        self.assertGreater(len(result), 0)

    def test_int_float_comparison(self):
        for int_type in wp._src.types.int_types:
            with self.subTest(int_type=int_type):
                one = int_type(1)
                two = int_type(2)

                # Equality must not truncate floats.
                self.assertNotEqual(one, 1.5)
                self.assertEqual(one, 1.0)

                # Ordering operators.
                self.assertLess(one, 1.5)
                self.assertLessEqual(one, 1.5)
                self.assertLessEqual(one, 1.0)
                self.assertGreater(two, 1.5)
                self.assertGreaterEqual(two, 1.5)
                self.assertGreaterEqual(two, 2.0)

                # Comparisons with Warp float scalars.
                self.assertNotEqual(one, wp.float32(1.5))
                self.assertEqual(one, wp.float32(1.0))

                # Comparisons with NumPy float scalars (including types
                # that are not subclasses of Python float).
                for np_float in (np.float16, np.float32, np.float64):
                    with self.subTest(np_float=np_float):
                        self.assertNotEqual(one, np_float(1.5))
                        self.assertEqual(one, np_float(1.0))
                        self.assertLess(one, np_float(1.5))
                        self.assertGreater(two, np_float(1.5))

                # Int-to-int comparison still works.
                self.assertEqual(one, 1)
                self.assertNotEqual(one, 2)

                # Hash/eq contract: equal values must have equal hashes.
                self.assertEqual(hash(one), hash(1.0))
                self.assertNotEqual(hash(one), hash(1.5))

                # Sets must treat int8(1) and 1.5 as distinct.
                self.assertEqual(len({one, 1.5}), 2)
                # Sets must treat int8(1) and 1.0 as equal.
                self.assertEqual(len({one, 1.0}), 1)

                # Infinity must not crash.
                self.assertNotEqual(one, float("inf"))
                self.assertLess(one, float("inf"))

    def test_float_overflow_comparison(self):
        huge = 2**1024
        for float_type in wp._src.types.float_types:
            for op in ("__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__"):
                with self.subTest(float_type=float_type, op=op):
                    with self.assertRaises(OverflowError):
                        getattr(float_type(1.0), op)(huge)

    def test_float_scalar_rounds_to_dtype(self):
        """Python-scope float scalars hold the value their dtype storage holds."""
        self.assertEqual(float(wp.float32(1e40)), float("inf"))
        self.assertEqual(float(wp.float32(-1e40)), float("-inf"))
        self.assertEqual(float(wp.float32(1 / 3)), float(np.float32(1 / 3)))
        self.assertEqual(float(wp.float16(70000)), float("inf"))
        self.assertEqual(float(wp.float16(-70000)), float("-inf"))
        self.assertEqual(float(wp.float16(1 / 3)), float(np.float16(1 / 3)))
        # Halfway between 1.0 and the next float16 value: storage conversion
        # rounds up in magnitude, so the scalar must hold the same value.
        self.assertEqual(float(wp.float16(1.00048828125)), 1.0009765625)
        self.assertEqual(float(wp.float16(-1.00048828125)), -1.0009765625)
        self.assertEqual(float(wp.float16(1.00048828125)), next(iter(wp.vec3h(1.00048828125, 0, 0))))
        self.assertEqual(float(wp.bfloat16(1 / 3)), 0.333984375)
        self.assertEqual(float(wp.float64(1 / 3)), 1 / 3)
        self.assertEqual(float(wp.float32(1e40)), next(iter(wp.vec3f(1e40, 0, 0))))
        # Beyond the float32 range, half scalars clamp to signed infinity
        # like storage instead of raising OverflowError.
        self.assertEqual(float(wp.float16(1e40)), float("inf"))
        self.assertEqual(float(wp.float16(-1e40)), float("-inf"))
        # Tiny values round to half zero even when the caller turns NumPy
        # underflow into an error.
        with np.errstate(under="raise"):
            self.assertEqual(float(wp.float16(1e-10)), 0.0)
            self.assertEqual(float(wp.float16(-1e-10)), 0.0)
        # Beyond the float32 range, bfloat16 scalars clamp to signed
        # infinity like storage, even when the caller turns NumPy overflow
        # into an error.
        with np.errstate(over="raise"):
            self.assertEqual(float(wp.bfloat16(1e40)), float("inf"))
            self.assertEqual(float(wp.bfloat16(-1e40)), float("-inf"))


for dtype in wp._src.types.int_types:
    add_function_test(TestTypes, f"test_integers_{dtype.__name__}", test_integers, devices=devices, dtype=dtype)

for dtype in wp._src.types.float_types:
    add_function_test(TestTypes, f"test_floats_{dtype.__name__}", test_floats, devices=devices, dtype=dtype)

for dtype in (*wp._src.types.scalar_types, int, float):
    add_function_test(TestTypes, f"test_vector_{dtype.__name__}", test_vector, devices=devices, dtype=dtype)

add_function_test(TestTypes, "test_introspection", test_introspection)

if __name__ == "__main__":
    unittest.main(verbosity=2)
