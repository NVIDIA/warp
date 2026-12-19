# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest
from collections import namedtuple
from typing import Any

import numpy as np

import warp as uncommon_name
import warp as wp
import warp.tests.aux_test_name_clash1 as name_clash_module_1
import warp.tests.aux_test_name_clash2 as name_clash_module_2
from warp import vec3 as _imported_vec3
from warp._src.utils import (
    _default_value_cache_key,
    _has_mutable_value,
    _hash_defaults_descriptor,
    _snapshot_default_value,
    map_cache,
)
from warp.tests.unittest_utils import (
    add_function_test,
    assert_np_equal,
    get_cuda_test_devices_with_mempool,
    get_test_devices,
    run_test_in_subprocess,
)


@wp.struct
class MyStruct:
    a: float
    b: float


@wp.func
def add(x: MyStruct, y: MyStruct):
    s = MyStruct()
    s.a = x.a + y.a
    s.b = x.b + y.b
    return s


@wp.func
def create_struct(a: float, b: float):
    s = MyStruct()
    s.a = a
    s.b = b
    return s


_DEFAULT_STRUCT = MyStruct()
_DEFAULT_STRUCT.a = 10.0
_DEFAULT_STRUCT.b = 20.0

_DEFAULT_VEC3 = wp.vec3(1.0, 2.0, 3.0)
_DEFAULT_FLOAT64 = wp.float64(2.5)


@wp.func
def _double_value(x: float) -> float:
    return 2.0 * x


@wp.func
def _triple_value(x: float) -> float:
    return 3.0 * x


@wp.func
def _overloaded_default_by_type(x: float, factor: float = 2.0) -> float:
    return x * factor


@wp.func
def _overloaded_default_by_type(x: wp.vec3, factor: float = 3.0) -> wp.vec3:
    return x * factor


@wp.func
def _overloaded_default_by_arity(x: float) -> float:
    return x * 2.0


@wp.func
def _overloaded_default_by_arity(x: float, y: float, bias: float = 1.0) -> float:
    return x * y + bias


def test_mixed_inputs(test, device):
    conds = wp.array([True, False, True], dtype=bool, device=device)
    out = wp.map(wp.where, conds, 1.0, 0.0)
    assert isinstance(out, wp.array)
    expected = np.array([1.0, 0.0, 1.0], dtype=np.float32)
    assert_np_equal(out.numpy(), expected)

    rot = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -wp.half_pi)
    tf = wp.transform(wp.vec3(1.0, 2.0, 3.0), rot)
    points = wp.array([(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)], dtype=wp.vec3, device=device)
    out = wp.map(wp.transform_point, tf, points)
    assert isinstance(out, wp.array)
    expected = wp.array([(2.0, 5.0, 1.0), (5.0, 8.0, -2.0)], dtype=wp.vec3, device=device)
    assert_np_equal(out.numpy(), expected.numpy(), tol=1e-6)

    floats = wp.array([-10.0, -5.0, 0.5, 2.0, 8.0], dtype=wp.float32, device=device)
    out = wp.map(wp.clamp, floats, -0.5, 0.5)
    assert isinstance(out, wp.array)
    expected = np.array([-0.5, -0.5, 0.5, 0.5, 0.5])
    assert_np_equal(out.numpy(), expected)


def test_lambda(test, device):
    a1 = wp.array(np.arange(10, dtype=np.float32), device=device)
    out = wp.map(lambda a: a + 2.0, a1)
    assert isinstance(out, wp.array)
    expected = np.array(np.arange(10) + 2.0, dtype=np.float32)
    assert_np_equal(out.numpy(), expected)

    out = wp.map(lambda a: create_struct(a, a), a1)
    assert isinstance(out, wp.array)
    out = out.list()
    for i in range(10):
        test.assertEqual(out[i].a, i)
        test.assertEqual(out[i].b, i)

    local_var = 3.0
    out2 = wp.map(lambda a: a + local_var, a1)
    assert isinstance(out2, wp.array)
    expected = np.array(np.arange(10) + local_var, dtype=np.float32)
    assert_np_equal(out2.numpy(), expected)

    local_var = 3.0

    @wp.func
    def my_func(a: float):
        return a * local_var

    out = wp.empty_like(a1)
    wp.map(lambda a: (a + local_var, my_func(a)), a1, out=[out, out2])
    expected = np.array(np.arange(10) + local_var, dtype=np.float32)
    assert_np_equal(out.numpy(), expected)
    expected = np.array(np.arange(10) * local_var, dtype=np.float32)
    assert_np_equal(out2.numpy(), expected)

    # inline variable construction which uses parentheses
    out = wp.map(lambda a: wp.length(wp.vec3(a, a + 1.0, a + 2.0)), a1)
    expected = np.array([np.sqrt(i * i + (i + 1) * (i + 1) + (i + 2) * (i + 2)) for i in range(10)], dtype=np.float32)
    assert_np_equal(out.numpy(), expected)

    # multi-line lambda
    # fmt: off
    out = wp.map(lambda a: (\
        a + 1.0 + 2.0 + 3.0 + 4.0 + 5.0 \
            + 6.0 + 7.0 + 8.0 + 9.0 + 10.0\
    ), a1)
    # fmt: on
    expected = np.array([np.sum(np.arange(1, 11)) + i for i in range(10)], dtype=np.float32)
    assert_np_equal(out.numpy(), expected)

    # complicated expression with parentheses and line continuation
    # fmt: off
    out = wp.map(lambda a: (
        a + 1.0 + ((
            + 6.0 + 7.0 + 8.0) + 9.0 + (10.0
            # an inline comment to make sure it is ignored
            + 0.0) \
            + wp.clamp(a, -0.5, 0.5) \
            + (wp.sin(a) + wp.cos(a))
    )), a1)
    # fmt: on
    expected = np.array(
        [41.0 + i + np.clip(i, -0.5, 0.5) + (np.sin(i) + np.cos(i)) for i in range(10)], dtype=np.float32
    )
    assert_np_equal(out.numpy(), expected, tol=1e-6)


def test_multiple_return_values(test, device):
    @wp.func
    def multiple_return(a: float):
        return a + 2.0, a + 3.0, wp.vec3(a, a, a)

    a1 = wp.array(np.arange(10, dtype=np.float32), device=device)
    out = wp.map(multiple_return, a1)
    assert isinstance(out, list)
    out = [o.list() for o in out]
    for i in range(10):
        test.assertEqual(out[0][i], i + 2.0)
        test.assertEqual(out[1][i], i + 3.0)
        test.assertEqual(out[2][i].x, i)
        test.assertEqual(out[2][i].y, i)
        test.assertEqual(out[2][i].z, i)

    out = wp.map(multiple_return, a1)
    assert isinstance(out, list)
    out = [o.list() for o in out]
    for i in range(10):
        test.assertEqual(out[0][i], i + 2.0)
        test.assertEqual(out[1][i], i + 3.0)
        test.assertEqual(out[2][i].x, i)
        test.assertEqual(out[2][i].y, i)
        test.assertEqual(out[2][i].z, i)


def test_custom_struct_operator(test, device):
    x1, x2 = MyStruct(), MyStruct()
    x1.a = 1.0
    x1.b = 2.0
    x2.a = 3.0
    x2.b = 4.0
    y1, y2 = MyStruct(), MyStruct()
    y1.a = 10.0
    y1.b = 20.0
    y2.a = 30.0
    y2.b = 40.0
    xs = wp.array([x1, x2], dtype=MyStruct, device=device)
    ys = wp.array([y1, y2], dtype=MyStruct, device=device)
    zs = wp.map(add, xs, ys)
    assert isinstance(zs, wp.array)
    zs = zs.list()
    test.assertEqual(zs[0].a, 11.0)
    test.assertEqual(zs[0].b, 22.0)
    test.assertEqual(zs[1].a, 33.0)
    test.assertEqual(zs[1].b, 44.0)


def test_name_clash(test, device):
    vec5 = wp.types.vector(5, dtype=wp.float32)

    @wp.func
    def name_clash_structs_args_func(
        s1: name_clash_module_1.SameStruct,
        s2: name_clash_module_2.SameStruct,
        d1: name_clash_module_1.DifferentStruct,
        d2: name_clash_module_2.DifferentStruct,
    ):
        return vec5(s1.x, s2.x, d1.v, d2.v[0], d2.v[1])

    s1 = name_clash_module_1.SameStruct()
    s2 = name_clash_module_2.SameStruct()
    d1 = name_clash_module_1.DifferentStruct()
    d2 = name_clash_module_2.DifferentStruct()
    s1.x = 1.0
    s2.x = 2.0
    d1.v = 3.0
    d2.v = wp.vec2(4.0, 5.0)
    s1s = wp.array([s1], dtype=name_clash_module_1.SameStruct, device=device)
    s2s = wp.array([s2], dtype=name_clash_module_2.SameStruct, device=device)
    d1s = wp.array([d1], dtype=name_clash_module_1.DifferentStruct, device=device)
    d2s = wp.array([d2], dtype=name_clash_module_2.DifferentStruct, device=device)
    out = wp.map(name_clash_structs_args_func, s1s, s2s, d1s, d2s)
    assert isinstance(out, wp.array)
    assert_np_equal(out.numpy(), np.array([[1, 2, 3, 4, 5]], dtype=np.float32))


def test_gradient(test, device):
    @wp.func
    def my_func(a: float):
        return 2.0 * a - 10.0

    a = wp.array(np.arange(10, dtype=np.float32), requires_grad=True, device=device)
    assert a.grad is not None
    tape = wp.Tape()
    with tape:
        out = wp.map(my_func, a)
    assert isinstance(out, wp.array)
    assert out.grad is not None
    out.grad.fill_(1.0)
    tape.backward()
    expected = np.full(10, 2.0, dtype=np.float32)
    assert_np_equal(a.grad.numpy(), expected)
    a.grad *= 2.0
    assert_np_equal(a.grad.numpy(), expected * 2.0)


def test_nondifferentiable_builtin_gradient(test, device):
    a_np = np.arange(24, dtype=np.int32).reshape(8, 3)
    b_np = np.flip(a_np, axis=0).copy()
    output_np = np.bitwise_and(a_np, b_np)

    a = wp.array(a_np, dtype=wp.vec3i, requires_grad=True, device=device)
    b = wp.array(b_np, dtype=wp.vec3i, requires_grad=True, device=device)
    output = wp.empty(8, dtype=wp.vec3i, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.map(wp.bit_and, a, b, out=output)

    assert_np_equal(output.numpy(), output_np)

    output.grad = wp.ones_like(output)
    tape.backward()

    assert_np_equal(a.grad.numpy(), np.zeros_like(a_np))
    assert_np_equal(b.grad.numpy(), np.zeros_like(b_np))


def test_array_ops(test, device):
    a = wp.array(np.arange(10, dtype=np.float32), device=device)
    b = wp.array(np.arange(1, 11, dtype=np.float32), device=device)
    a_np = a.numpy()
    b_np = b.numpy()
    assert_np_equal((+a).numpy(), a_np)
    assert_np_equal((-a).numpy(), -a_np)
    assert_np_equal((a + b).numpy(), a_np + b_np)
    assert_np_equal((a + 2.0).numpy(), a_np + 2.0)
    assert_np_equal((a - b).numpy(), a_np - b_np)
    assert_np_equal((a - 2.0).numpy(), a_np - 2.0)
    assert_np_equal((2.0 - a).numpy(), 2.0 - a_np)
    assert_np_equal((a * b).numpy(), a_np * b_np)
    assert_np_equal((2.0 * a).numpy(), 2.0 * a_np)
    assert_np_equal((a * 2.0).numpy(), a_np * 2.0)
    np.testing.assert_allclose((a**b).numpy(), a_np**b_np, rtol=1.5e-7)
    np.testing.assert_allclose((a**2.0).numpy(), a_np**2.0)
    assert_np_equal((a / b).numpy(), a_np / b_np)
    assert_np_equal((a / 2.0).numpy(), a_np / 2.0)
    assert_np_equal((a // b).numpy(), a_np // b_np)
    assert_np_equal((a // 2.0).numpy(), a_np // 2.0)
    assert_np_equal((2.0 / b).numpy(), 2.0 / b_np)
    ai = wp.array(np.arange(10, dtype=np.int32), device=device)
    bi = wp.array(np.arange(1, 11, dtype=np.int32), device=device)
    ai_np = ai.numpy()
    bi_np = bi.numpy()
    div = ai / bi
    # XXX note in Warp div on int32 is integer division
    test.assertEqual(div.dtype, wp.int32)
    assert_np_equal(div.numpy(), ai_np // bi_np)

    @wp.func
    def make_vec(a: float):
        return wp.vec3(a, a + 1.0, a + 2.0)

    vecs_a = wp.map(make_vec, a)
    vecs_b = wp.map(make_vec, b)
    assert isinstance(vecs_a, wp.array)
    assert isinstance(vecs_b, wp.array)
    vecs_a_np = vecs_a.numpy()
    vecs_b_np = vecs_b.numpy()
    assert_np_equal((-vecs_a).numpy(), -vecs_a_np)
    assert_np_equal((vecs_a + vecs_b).numpy(), vecs_a_np + vecs_b_np)
    assert_np_equal((vecs_a * 2.0).numpy(), vecs_a_np * 2.0)


def test_indexedarrays(test, device):
    arr = wp.array(data=np.arange(10, dtype=np.float32), device=device)
    indices = wp.array([1, 3, 5, 7, 9], dtype=int, device=device)
    iarr = wp.indexedarray1d(arr, [indices])
    out = wp.map(lambda x: x * 10.0, iarr)
    assert isinstance(out, wp.array)
    expected = np.array([10.0, 30.0, 50.0, 70.0, 90.0], dtype=np.float32)
    assert_np_equal(out.numpy(), expected)
    wp.map(lambda x: x * 10.0, iarr, out=iarr)
    assert isinstance(iarr, wp.indexedarray)
    assert_np_equal(iarr.numpy(), expected)

    newarr = 10.0 * iarr
    assert isinstance(newarr, wp.array)
    expected = np.array([100.0, 300.0, 500.0, 700.0, 900.0], dtype=np.float32)
    assert_np_equal(newarr.numpy(), expected)
    iarr += 1.0
    assert isinstance(iarr, wp.indexedarray)
    expected = np.array([11.0, 31.0, 51.0, 71.0, 91.0], dtype=np.float32)
    assert_np_equal(iarr.numpy(), expected)


def test_broadcasting(test, device):
    a = wp.array(np.zeros((1, 3, 1, 4), dtype=np.float32), device=device)
    b = wp.array(np.ones((5, 4), dtype=np.float32), device=device)
    out = wp.map(wp.add, a, b)
    assert isinstance(out, wp.array)
    test.assertEqual(out.shape, (1, 3, 5, 4))
    expected = np.ones((1, 3, 5, 4), dtype=np.float32)
    assert_np_equal(out.numpy(), expected)

    out = wp.map(wp.add, b, a)
    assert isinstance(out, wp.array)
    expected = np.ones((1, 3, 5, 4), dtype=np.float32)
    assert_np_equal(out.numpy(), expected)

    c = wp.array(np.ones((2, 3, 5, 4), dtype=np.float32), device=device)
    out = wp.map(lambda a, b, c: a + b + c, a, b, c)
    assert isinstance(out, wp.array)
    test.assertEqual(out.shape, (2, 3, 5, 4))
    expected = np.ones((2, 3, 5, 4), dtype=np.float32) * 2.0
    assert_np_equal(out.numpy(), expected)


def test_input_validity(test, device):
    @wp.func
    def empty_function(f: float):
        pass

    a1 = wp.empty(3, dtype=wp.float32)
    with test.assertRaisesRegex(
        TypeError,
        "The provided function must return a value$",
    ):
        wp.map(empty_function, a1)

    @wp.func
    def unary_function(f: float):
        return 2.0 * f

    with test.assertRaisesRegex(
        TypeError,
        r"Number of input arguments \(2\) does not match expected number of function arguments \(1\)$",
    ):
        wp.map(unary_function, a1, a1)

    @wp.func
    def int_function(i: int):
        return 5.0 * float(i)

    with test.assertRaisesRegex(
        TypeError,
        "Function test_input_validity__locals__int_function does not support the provided argument types float32",
    ):
        wp.map(int_function, a1)

    i1 = wp.zeros((3, 2, 1), dtype=wp.float32)
    i2 = wp.ones((3, 3, 2), dtype=wp.float32)
    with test.assertRaisesRegex(
        ValueError,
        r"Shapes \(3, 2, 1\) and \(3, 3, 2\) are not broadcastable$",
    ):
        wp.map(wp.add, i1, i2)

    xs = wp.zeros(3, dtype=wp.float32)
    ys = wp.zeros(5, dtype=wp.float32)
    with test.assertRaisesRegex(
        ValueError,
        r"Shapes \(3,\) and \(5,\) are not broadcastable$",
    ):
        wp.map(lambda a, b, c: a + b * c, 0.0, xs, ys)

    with test.assertRaisesRegex(
        ValueError,
        "map requires at least one warp.array input$",
    ):
        wp.map(lambda a, b, c: a * b * c, 2.0, 0.4, 5.0)


def test_output_validity(test, device):
    xs = wp.zeros(3, dtype=wp.float32)
    ys = wp.ones(3, dtype=wp.float32)
    out = wp.empty(2, dtype=wp.float32)
    with test.assertRaisesRegex(
        TypeError,
        r"Output array shape \(2,\) does not match expected shape \(3,\)$",
    ):
        wp.map(wp.sub, xs, ys, out=out)

    out = wp.empty((2, 3), dtype=wp.float32)
    with test.assertRaisesRegex(
        TypeError,
        r"Invalid output provided, expected 2 Warp arrays with shape \(3,\) and dtypes \(float32, float32\)$",
    ):
        wp.map(lambda x, y: (x, y), xs, ys, out=out)

    out = wp.empty(3, dtype=wp.int32)
    with test.assertRaisesRegex(
        TypeError,
        "Output array dtype int32 does not match expected dtype float32$",
    ):
        wp.map(lambda x, y: x - y, xs, ys, out=out)

    out = wp.empty((3, 1), dtype=wp.float32)
    with test.assertRaisesRegex(
        TypeError,
        r"Output array shape \(3, 1\) does not match expected shape \(3,\)$",
    ):
        wp.map(wp.mul, xs, ys, out=out)

    out1 = wp.empty(3, dtype=wp.float32)
    out2 = wp.empty(3, dtype=wp.int32)
    with test.assertRaisesRegex(
        TypeError,
        "Output array 1 dtype int32 does not match expected dtype float32$",
    ):
        wp.map(lambda x, y: (x, y), xs, ys, out=[out1, out2])

    out1 = wp.empty(3, dtype=wp.float32)
    out2 = wp.empty(3, dtype=wp.float32)
    out3 = wp.empty(1, dtype=wp.float32)
    with test.assertRaisesRegex(
        TypeError,
        r"Number of provided output arrays \(3\) does not match expected number of function outputs \(2\)$",
    ):
        wp.map(lambda x, y: (x, y), xs, ys, out=[out1, out2, out3])

    out1 = wp.empty(3, dtype=wp.float32)
    out2 = wp.empty((3, 1), dtype=wp.float32)
    with test.assertRaisesRegex(
        TypeError,
        r"Output array 1 shape \(3, 1\) does not match expected shape \(3,\)$",
    ):
        wp.map(lambda x, y: (x, y), xs, ys, out=[out1, out2])


def test_kernel_creation(test, device):
    a = wp.array(np.arange(10, dtype=np.float32), device=device)
    kernel = wp.map(lambda a: a + 2.0, a, return_kernel=True)
    test.assertIsInstance(kernel, wp.Kernel)

    b = wp.zeros(20, device=device)
    out = wp.empty_like(b)
    wp.launch(kernel, dim=len(b), inputs=[b], outputs=[out], device=device)
    expected = np.full(20, 2.0, dtype=np.float32)
    assert_np_equal(out.numpy(), expected)


def test_graph_capture(test, device):
    assert wp._src.context.runtime.driver_version is not None
    if wp._src.context.runtime.driver_version < (12, 3):
        test.skipTest("Module loading during CUDA graph capture is not supported on driver versions < 12.3")
    a_np = np.arange(10, dtype=np.float32)
    b_np = np.arange(1, 11, dtype=np.float32)
    a = wp.array(a_np, device=device)
    b = wp.array(b_np, device=device)
    with wp.ScopedCapture(device, force_module_load=False) as capture:
        out = wp.map(lambda x, y: wp.abs(2.0 * x - y), a, b)
        out = wp.map(wp.sin, out)
        assert isinstance(out, wp.array)
        out *= 2.0
    expected = np.array(2.0 * np.sin(np.abs(a_np * 2.0 - b_np)), dtype=np.float32)
    assert capture.graph is not None
    wp.capture_launch(capture.graph)
    assert_np_equal(out.numpy(), expected, tol=1e-6)


def test_renamed_warp_module(test, device):
    @wp.func
    def my_func(a: float):
        return uncommon_name.abs(2.0 * a - 10.0)

    a = wp.array(np.arange(10, dtype=np.float32), device=device)
    b = wp.array(np.arange(1, 11, dtype=np.float32), device=device)
    out = wp.map(lambda x, y: uncommon_name.abs(2.0 * x - y), a, b)
    assert isinstance(out, wp.array)
    expected = np.array(np.abs(a.numpy() * 2.0 - b.numpy()), dtype=np.float32)
    assert_np_equal(out.numpy(), expected, tol=1e-6)
    out = wp.map(my_func, a)
    assert isinstance(out, wp.array)
    expected = np.array(np.abs(a.numpy() * 2.0 - 10.0), dtype=np.float32)
    assert_np_equal(out.numpy(), expected, tol=1e-6)


def test_cache_same_types_shapes(test, device):
    """Verify that same function with same types/shapes should reuse cache."""
    map_cache.clear()

    a = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device)
    b = wp.array([4.0, 5.0, 6.0], dtype=wp.float32, device=device)

    wp.map(lambda x, y: x + y, a, b)
    cache_size_1 = len(map_cache)

    wp.map(lambda x, y: x + y, a, b)
    cache_size_2 = len(map_cache)

    test.assertEqual(cache_size_1, cache_size_2, "Cache should not grow for same types/shapes")


def test_cache_different_shapes(test, device):
    """Verify that different shapes with same ndim/dtype should reuse cache."""
    map_cache.clear()

    a = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device)
    b = wp.array([4.0, 5.0, 6.0], dtype=wp.float32, device=device)

    wp.map(lambda x, y: x + y, a, b)
    cache_size_1 = len(map_cache)

    c = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32, device=device)
    d = wp.array([5.0, 6.0, 7.0, 8.0], dtype=wp.float32, device=device)

    wp.map(lambda x, y: x + y, c, d)
    cache_size_2 = len(map_cache)

    test.assertEqual(cache_size_2, cache_size_1, "Cache should not grow for different shapes")


def test_cache_different_dtypes(test, device):
    """Verify that different dtypes should create new cache entries."""
    map_cache.clear()

    a = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device)
    b = wp.array([4.0, 5.0, 6.0], dtype=wp.float32, device=device)

    wp.map(lambda x, y: x + y, a, b)
    cache_size_1 = len(map_cache)

    c = wp.array([1.0, 2.0, 3.0], dtype=wp.float64, device=device)
    d = wp.array([4.0, 5.0, 6.0], dtype=wp.float64, device=device)

    wp.map(lambda x, y: x + y, c, d)
    cache_size_2 = len(map_cache)

    test.assertEqual(cache_size_2, cache_size_1 + 1, "Cache should grow for different dtypes")


def test_cache_warp_function(test, device):
    """Verify that Warp functions should also be cached properly."""
    map_cache.clear()

    a = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device)
    b = wp.array([0.5, 1.5, 2.5], dtype=wp.float32, device=device)
    c = wp.array([0.2, 0.8, 1.2], dtype=wp.float32, device=device)

    wp.map(wp.clamp, a, b, c)
    cache_size_1 = len(map_cache)

    wp.map(wp.clamp, a, b, c)
    cache_size_2 = len(map_cache)

    test.assertEqual(cache_size_1, cache_size_2, "Cache should not grow for repeated wp.clamp calls")


def test_cache_explicit_output(test, device):
    """Verify that explicit output arrays should reuse cache if types match."""
    map_cache.clear()

    a = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device)
    b = wp.array([4.0, 5.0, 6.0], dtype=wp.float32, device=device)

    wp.map(lambda x, y: x + y, a, b)
    cache_size_1 = len(map_cache)

    out = wp.empty(3, dtype=wp.float32, device=device)
    wp.map(lambda x, y: x + y, a, b, out=out)
    cache_size_2 = len(map_cache)

    test.assertEqual(cache_size_1, cache_size_2, "Cache should reuse existing entry with explicit out")


def test_cache_broadcasting(test, device):
    """Verify that broadcasting should create separate cache entries for different broadcast patterns."""
    map_cache.clear()

    a = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device)
    b = wp.array([4.0, 5.0, 6.0], dtype=wp.float32, device=device)

    wp.map(lambda x, y: x + y, a, b)
    cache_size_1 = len(map_cache)

    c = wp.array([[1.0], [2.0], [3.0]], dtype=wp.float32, device=device)  # shape (3, 1)
    d = wp.array([4.0, 5.0, 6.0], dtype=wp.float32, device=device)  # shape (3,)

    wp.map(lambda x, y: x + y, c, d)
    cache_size_2 = len(map_cache)

    test.assertEqual(cache_size_2, cache_size_1 + 1, "Cache should grow for different broadcast patterns")


def test_default_args(test, device):
    @wp.func
    def scale(x: float, factor: float = 2.0) -> float:
        return x * factor

    @wp.func
    def scale_inferred(x: float, factor: float = 2.0):
        return x * factor

    @wp.func
    def affine(x: float, a: float = 2.0, b: float = 1.0) -> float:
        return x * a + b

    @wp.func
    def generic_scale(x: Any, factor: float = 2.0):
        return x * factor

    @wp.func
    def multi_return_default(x: float, a: float = 2.0, b: float = 3.0):
        return x * a, x + b

    def py_scale(x, factor=2.0):
        return x * factor

    def py_affine(x: float, a: float = 2.0, b: float = 1.0) -> float:
        return x * a + b

    a = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device)
    b = wp.array([4.0, 5.0, 6.0], dtype=wp.float32, device=device)

    # Single default argument omitted vs explicitly provided
    assert_np_equal(wp.map(scale, a).numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))
    assert_np_equal(wp.map(scale, a, 3.0).numpy(), np.array([3.0, 6.0, 9.0], dtype=np.float32))
    assert_np_equal(wp.map(scale_inferred, a).numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))
    assert_np_equal(wp.map(scale_inferred, a, 4.0).numpy(), np.array([4.0, 8.0, 12.0], dtype=np.float32))

    # Multiple trailing defaults: 2, 1, or 0 omitted
    assert_np_equal(wp.map(affine, a).numpy(), np.array([3.0, 5.0, 7.0], dtype=np.float32))
    assert_np_equal(wp.map(affine, a, 5.0).numpy(), np.array([6.0, 11.0, 16.0], dtype=np.float32))
    assert_np_equal(wp.map(affine, a, 5.0, 10.0).numpy(), np.array([15.0, 20.0, 25.0], dtype=np.float32))
    assert_np_equal(wp.map(affine, a, b).numpy(), np.array([5.0, 11.0, 19.0], dtype=np.float32))

    # Broadcasting with an omitted trailing default
    x2d = wp.array([[1.0], [2.0]], dtype=wp.float32, device=device)
    y1d = wp.array([10.0, 20.0, 30.0], dtype=wp.float32, device=device)
    assert_np_equal(
        wp.map(affine, x2d, y1d).numpy(),
        np.array([[11.0, 21.0, 31.0], [21.0, 41.0, 61.0]], dtype=np.float32),
    )

    # Generic @wp.func with default argument across multiple element types
    vecs = wp.array([wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0)], dtype=wp.vec3, device=device)
    assert_np_equal(wp.map(generic_scale, a).numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))
    assert_np_equal(wp.map(generic_scale, vecs).numpy(), np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float32))

    # Plain Python functions (unannotated and annotated) with default arguments
    assert_np_equal(wp.map(py_scale, a).numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))
    assert_np_equal(wp.map(py_scale, a, 3.0).numpy(), np.array([3.0, 6.0, 9.0], dtype=np.float32))
    assert_np_equal(wp.map(py_affine, a).numpy(), np.array([3.0, 5.0, 7.0], dtype=np.float32))
    assert_np_equal(wp.map(py_affine, a, 5.0).numpy(), np.array([6.0, 11.0, 16.0], dtype=np.float32))
    assert_np_equal(wp.map(py_affine, a, 5.0, 10.0).numpy(), np.array([15.0, 20.0, 25.0], dtype=np.float32))

    # Lambda with default argument
    out_lambda_def = wp.map(lambda x, factor=2.0: x * factor, a)
    assert_np_equal(out_lambda_def.numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))
    out_lambda_exp = wp.map(lambda x, factor=2.0: x * factor, a, 5.0)
    assert_np_equal(out_lambda_exp.numpy(), np.array([5.0, 10.0, 15.0], dtype=np.float32))

    # Explicit output array (including in-place and multi-return) with omitted defaults
    out = wp.empty_like(a)
    res = wp.map(scale, a, out=out)
    test.assertIs(res, out)
    assert_np_equal(out.numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))

    inplace = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device)
    wp.map(scale, inplace, out=inplace)
    assert_np_equal(inplace.numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))

    out1 = wp.empty_like(a)
    out2 = wp.empty_like(a)
    wp.map(multi_return_default, a, out=[out1, out2])
    assert_np_equal(out1.numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))
    assert_np_equal(out2.numpy(), np.array([4.0, 5.0, 6.0], dtype=np.float32))

    # return_kernel=True omits defaulted arguments from the generated kernel signature
    kernel = wp.map(scale, a, return_kernel=True)
    test.assertIsInstance(kernel, wp.Kernel)
    out_k = wp.empty_like(a)
    wp.launch(kernel, dim=len(a), inputs=[a], outputs=[out_k], device=device)
    assert_np_equal(out_k.numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))

    # Autodiff through mapped function with explicit return annotation and omitted default
    ag = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, requires_grad=True, device=device)
    tape = wp.Tape()
    with tape:
        og = wp.map(scale, ag)
    assert isinstance(og, wp.array)
    assert og.grad is not None
    og.grad.fill_(1.0)
    tape.backward()
    assert_np_equal(ag.grad.numpy(), np.array([2.0, 2.0, 2.0], dtype=np.float32))


def test_default_args_types(test, device):
    @wp.func
    def conditional_negate(x: float, negate: bool = True) -> float:
        if negate:
            return -x
        return x

    @wp.func
    def add_int_offset(x: int, offset: int = 10) -> int:
        return x + offset

    @wp.func
    def scale_f64(x: wp.float64, factor: wp.float64 = _DEFAULT_FLOAT64) -> wp.float64:
        return x * factor

    @wp.func
    def shift_vec3(x: wp.vec3, offset: wp.vec3 = _DEFAULT_VEC3) -> wp.vec3:
        return x + offset

    @wp.func
    def add_struct_fields(x: float, s: MyStruct = _DEFAULT_STRUCT) -> float:
        return x + s.a + s.b

    @wp.func
    def apply_func_annotated(x: float, g: wp.Function = _double_value) -> float:
        return g(x)

    @wp.func
    def apply_func_inferred(x: float, g: wp.Function = _double_value):
        return g(x)

    def py_shift_vec3(x, offset=_DEFAULT_VEC3):
        return x + offset

    a = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device)
    ai = wp.array([1, 2, 3], dtype=wp.int32, device=device)
    af64 = wp.array([2.0, 4.0], dtype=wp.float64, device=device)
    vecs = wp.array([wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0)], dtype=wp.vec3, device=device)

    # bool default
    assert_np_equal(wp.map(conditional_negate, a).numpy(), np.array([-1.0, -2.0, -3.0], dtype=np.float32))
    assert_np_equal(wp.map(conditional_negate, a, False).numpy(), np.array([1.0, 2.0, 3.0], dtype=np.float32))

    # int default
    assert_np_equal(wp.map(add_int_offset, ai).numpy(), np.array([11, 12, 13], dtype=np.int32))
    assert_np_equal(wp.map(add_int_offset, ai, 100).numpy(), np.array([101, 102, 103], dtype=np.int32))

    # wp.float64 default
    assert_np_equal(wp.map(scale_f64, af64).numpy(), np.array([5.0, 10.0], dtype=np.float64))

    # wp.vec3 default on @wp.func and plain Python function
    assert_np_equal(wp.map(shift_vec3, vecs).numpy(), np.array([[2.0, 2.0, 3.0], [1.0, 3.0, 3.0]], dtype=np.float32))
    assert_np_equal(
        wp.map(shift_vec3, vecs, wp.vec3(10.0, 20.0, 30.0)).numpy(),
        np.array([[11.0, 20.0, 30.0], [10.0, 21.0, 30.0]], dtype=np.float32),
    )
    assert_np_equal(wp.map(py_shift_vec3, vecs).numpy(), np.array([[2.0, 2.0, 3.0], [1.0, 3.0, 3.0]], dtype=np.float32))

    # Warp struct default (omitted and explicitly overridden with a scalar struct)
    assert_np_equal(wp.map(add_struct_fields, a).numpy(), np.array([31.0, 32.0, 33.0], dtype=np.float32))
    custom_struct = MyStruct()
    custom_struct.a = 100.0
    custom_struct.b = 200.0
    assert_np_equal(
        wp.map(add_struct_fields, a, custom_struct).numpy(), np.array([301.0, 302.0, 303.0], dtype=np.float32)
    )

    # wp.Function default (both with explicit and inferred return type)
    assert_np_equal(wp.map(apply_func_annotated, a).numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))
    assert_np_equal(wp.map(apply_func_inferred, a).numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))


def test_default_args_overloads_and_builtins(test, device):
    a = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device)
    b = wp.array([4.0, 5.0, 6.0], dtype=wp.float32, device=device)
    vecs = wp.array([wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 2.0, 0.0)], dtype=wp.vec3, device=device)

    # Overloaded @wp.func with different types and distinct default values
    assert_np_equal(wp.map(_overloaded_default_by_type, a).numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))
    assert_np_equal(
        wp.map(_overloaded_default_by_type, vecs).numpy(),
        np.array([[3.0, 0.0, 0.0], [0.0, 6.0, 0.0]], dtype=np.float32),
    )
    assert_np_equal(wp.map(_overloaded_default_by_type, a, 5.0).numpy(), np.array([5.0, 10.0, 15.0], dtype=np.float32))
    assert_np_equal(
        wp.map(_overloaded_default_by_type, vecs, 5.0).numpy(),
        np.array([[5.0, 0.0, 0.0], [0.0, 10.0, 0.0]], dtype=np.float32),
    )

    # Overloaded @wp.func with different arities and trailing default on second overload
    assert_np_equal(wp.map(_overloaded_default_by_arity, a).numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))
    assert_np_equal(wp.map(_overloaded_default_by_arity, a, b).numpy(), np.array([5.0, 11.0, 19.0], dtype=np.float32))
    assert_np_equal(
        wp.map(_overloaded_default_by_arity, a, b, 10.0).numpy(),
        np.array([14.0, 20.0, 28.0], dtype=np.float32),
    )

    # Built-in with trailing defaults across overloads with distinct parameter names (xy vs xyz)
    state = wp.rand_init(42)
    v2 = wp.array([wp.vec2(0.5, 0.5), wp.vec2(1.25, 2.0)], dtype=wp.vec2, device=device)
    cn2_default = wp.map(wp.curlnoise, state, v2)
    cn2_explicit = wp.map(wp.curlnoise, state, v2, wp.uint32(1), 2.0, 0.5)
    assert_np_equal(cn2_default.numpy(), cn2_explicit.numpy(), tol=1e-6)

    cn2_partial = wp.map(wp.curlnoise, state, v2, wp.uint32(2))
    cn2_partial_explicit = wp.map(wp.curlnoise, state, v2, wp.uint32(2), 2.0, 0.5)
    assert_np_equal(cn2_partial.numpy(), cn2_partial_explicit.numpy(), tol=1e-6)

    cn3_default = wp.map(wp.curlnoise, state, vecs)
    cn3_explicit = wp.map(wp.curlnoise, state, vecs, wp.uint32(1), 2.0, 0.5)
    assert_np_equal(cn3_default.numpy(), cn3_explicit.numpy(), tol=1e-6)

    # Built-in with None default values (transformation(p, q=None, dtype=None))
    tf_builtin = wp._src.context.builtin_functions["transformation"]
    tfs = wp.map(tf_builtin, vecs)
    test.assertTrue(wp._src.types.types_equal(tfs.dtype, wp.transformf))
    assert_np_equal(
        tfs.numpy(),
        np.array(
            [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
            dtype=np.float32,
        ),
    )

    # Multi-arity built-ins
    assert_np_equal(wp.map(wp.max, vecs).numpy(), np.array([1.0, 2.0], dtype=np.float32))
    seeds = wp.array([1, 2, 3], dtype=wp.int32, device=device)
    offsets = wp.array([10, 20, 30], dtype=wp.int32, device=device)
    r1 = wp.map(wp.rand_init, seeds)
    r2 = wp.map(wp.rand_init, seeds, offsets)
    test.assertEqual(r1.dtype, wp.uint32)
    test.assertEqual(r2.dtype, wp.uint32)


def test_default_args_errors(test, device):
    @wp.func
    def scale(x: float, factor: float = 2.0) -> float:
        return x * factor

    @wp.func
    def two_req_two_def(x: float, y: float, a: float = 2.0, b: float = 1.0) -> float:
        return x * a + y * b

    def py_scale(x, factor=2.0):
        return x * factor

    a = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device)
    ai = wp.array([1, 2, 3], dtype=wp.int32, device=device)

    with test.assertRaisesRegex(
        TypeError,
        r"Number of input arguments \(0\) does not match expected number of function arguments \(1 to 2\)$",
    ):
        wp.map(scale)

    with test.assertRaisesRegex(
        TypeError,
        r"Number of input arguments \(1\) does not match expected number of function arguments \(2 to 4\)$",
    ):
        wp.map(two_req_two_def, a)

    with test.assertRaisesRegex(
        TypeError,
        r"Number of input arguments \(3\) does not match expected number of function arguments \(1 to 2\)$",
    ):
        wp.map(scale, a, 2.0, 3.0)

    with test.assertRaisesRegex(
        TypeError,
        r"Number of input arguments \(3\) does not match expected number of function arguments \(1 to 2\)$",
    ):
        wp.map(py_scale, a, 2.0, 3.0)

    with test.assertRaisesRegex(
        TypeError,
        r"Number of input arguments \(1\) does not match expected number of function arguments \(2 to 5\)$",
    ):
        wp.map(wp.curlnoise, wp.rand_init(42))

    with test.assertRaisesRegex(
        TypeError,
        "does not support the provided argument types int32",
    ):
        wp.map(scale, ai)

    with test.assertRaisesRegex(
        TypeError,
        "does not support the provided argument types float32, int32",
    ):
        wp.map(scale, a, 3)

    with test.assertRaisesRegex(
        ValueError,
        "map requires at least one warp.array input$",
    ):
        wp.map(scale, 5.0)


def test_cache_default_args(test, device):
    """Verify map_cache reuses entries for identical defaults and isolates distinct defaults."""
    map_cache.clear()

    @wp.func
    def scale(x: float, factor: float = 2.0) -> float:
        return x * factor

    @wp.func
    def generic_scale(x: Any, factor: float = 2.0):
        return x * factor

    @wp.func
    def apply_func(x: float, g: wp.Function = _double_value):
        return g(x)

    def make_scaler(k):
        def inner(x, factor=k):
            return x * factor

        return inner

    a = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device)
    vecs = wp.array([wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0)], dtype=wp.vec3, device=device)

    # Repeated call with omitted default reuses cache
    assert_np_equal(wp.map(scale, a).numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))
    size_after_default = len(map_cache)
    assert_np_equal(wp.map(scale, a).numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))
    test.assertEqual(len(map_cache), size_after_default, "Repeated omitted-default call should reuse cache")

    # Explicit output array with omitted default reuses cache
    out = wp.empty_like(a)
    wp.map(scale, a, out=out)
    test.assertEqual(len(map_cache), size_after_default, "Explicit out with omitted default should reuse cache")
    assert_np_equal(out.numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))

    # Passing the defaulted argument explicitly uses a distinct cache entry and does not collide
    assert_np_equal(wp.map(scale, a, 3.0).numpy(), np.array([3.0, 6.0, 9.0], dtype=np.float32))
    size_after_explicit = len(map_cache)
    test.assertEqual(size_after_explicit, size_after_default + 1, "Explicit arg should have its own cache entry")
    assert_np_equal(wp.map(scale, a).numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))
    test.assertEqual(len(map_cache), size_after_explicit)

    # Generic @wp.func with default does not spuriously miss cache after overload instantiation
    assert_np_equal(wp.map(generic_scale, a).numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))
    size_after_generic = len(map_cache)
    assert_np_equal(wp.map(generic_scale, a).numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))
    test.assertEqual(len(map_cache), size_after_generic, "Generic function with default should reuse cache")

    # Lambdas with identical body but different default values do not collide
    out_l1 = wp.map(lambda x, factor=2.0: x * factor, a)
    assert_np_equal(out_l1.numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))
    size_after_l1 = len(map_cache)

    out_l1_repeat = wp.map(lambda x, factor=2.0: x * factor, a)
    assert_np_equal(out_l1_repeat.numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))
    test.assertEqual(len(map_cache), size_after_l1, "Lambda with same default should reuse cache")

    out_l2 = wp.map(lambda x, factor=3.0: x * factor, a)
    assert_np_equal(out_l2.numpy(), np.array([3.0, 6.0, 9.0], dtype=np.float32))
    test.assertEqual(len(map_cache), size_after_l1 + 1, "Lambda with different default should not collide")

    out_l1_again = wp.map(lambda x, factor=2.0: x * factor, a)
    assert_np_equal(out_l1_again.numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))
    test.assertEqual(len(map_cache), size_after_l1 + 1)

    # Plain Python closure functions sharing __qualname__ with different defaults do not collide
    assert_np_equal(wp.map(make_scaler(2.0), a).numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))
    assert_np_equal(wp.map(make_scaler(5.0), a).numpy(), np.array([5.0, 10.0, 15.0], dtype=np.float32))
    assert_np_equal(wp.map(make_scaler(2.0), a).numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))

    # Unhashable wp.vec3 defaults reuse cache for equal values and isolate distinct values
    v_a = wp.vec3(1.0, 2.0, 3.0)
    v_a_copy = wp.vec3(1.0, 2.0, 3.0)
    v_b = wp.vec3(4.0, 5.0, 6.0)
    out_v1 = wp.map(lambda x, offset=v_a: x + offset, vecs)
    assert_np_equal(out_v1.numpy(), np.array([[2.0, 2.0, 3.0], [1.0, 3.0, 3.0]], dtype=np.float32))
    size_after_v1 = len(map_cache)

    out_v1_copy = wp.map(lambda x, offset=v_a_copy: x + offset, vecs)
    assert_np_equal(out_v1_copy.numpy(), np.array([[2.0, 2.0, 3.0], [1.0, 3.0, 3.0]], dtype=np.float32))
    test.assertEqual(len(map_cache), size_after_v1, "Equal wp.vec3 defaults should reuse cache")

    out_v2 = wp.map(lambda x, offset=v_b: x + offset, vecs)
    assert_np_equal(out_v2.numpy(), np.array([[5.0, 5.0, 6.0], [4.0, 6.0, 6.0]], dtype=np.float32))
    test.assertEqual(len(map_cache), size_after_v1 + 1, "Distinct wp.vec3 defaults should not collide")

    # Mutating a function's default invalidates the cache key rather than returning stale results
    assert_np_equal(wp.map(apply_func, a).numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))
    original_g = apply_func.defaults["g"]
    try:
        apply_func.defaults["g"] = _triple_value
        assert_np_equal(wp.map(apply_func, a).numpy(), np.array([3.0, 6.0, 9.0], dtype=np.float32))
    finally:
        apply_func.defaults["g"] = original_g
    assert_np_equal(wp.map(apply_func, a).numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))


def test_cache_factory_closures(test, device):
    """Verify wp.map() preserves callable identity for factory closures sharing a qualified name."""
    map_cache.clear()
    a = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device)

    # @wp.func factory closures with equal omitted defaults and different captured constants
    def make_wp_adder(c):
        @wp.func
        def add_scaled(x: float, scale: float = 1.0) -> float:
            return x * scale + c

        return add_scaled

    f1 = make_wp_adder(10.0)
    f2 = make_wp_adder(20.0)
    assert_np_equal(wp.map(f1, a).numpy(), np.array([11.0, 12.0, 13.0], dtype=np.float32))
    assert_np_equal(wp.map(f2, a).numpy(), np.array([21.0, 22.0, 23.0], dtype=np.float32))
    assert_np_equal(wp.map(f1, a).numpy(), np.array([11.0, 12.0, 13.0], dtype=np.float32))
    assert_np_equal(wp.map(f2, a).numpy(), np.array([21.0, 22.0, 23.0], dtype=np.float32))

    k1 = wp.map(f1, a, return_kernel=True)
    k2 = wp.map(f2, a, return_kernel=True)
    test.assertIsNot(k1, k2)
    out1 = wp.empty_like(a)
    out2 = wp.empty_like(a)
    wp.launch(k1, dim=len(a), inputs=[a], outputs=[out1], device=device)
    wp.launch(k2, dim=len(a), inputs=[a], outputs=[out2], device=device)
    assert_np_equal(out1.numpy(), np.array([11.0, 12.0, 13.0], dtype=np.float32))
    assert_np_equal(out2.numpy(), np.array([21.0, 22.0, 23.0], dtype=np.float32))

    # Plain Python factory closures with equal omitted defaults and different captured constants
    def make_py_adder(c):
        def inner(x, scale=1.0):
            return x * scale + c

        return inner

    size_before_py = len(map_cache)
    assert_np_equal(wp.map(make_py_adder(10.0), a).numpy(), np.array([11.0, 12.0, 13.0], dtype=np.float32))
    assert_np_equal(wp.map(make_py_adder(20.0), a).numpy(), np.array([21.0, 22.0, 23.0], dtype=np.float32))
    assert_np_equal(wp.map(make_py_adder(10.0), a).numpy(), np.array([11.0, 12.0, 13.0], dtype=np.float32))
    test.assertEqual(len(map_cache), size_before_py + 2)

    # Lambda factory closures with identical body and equal omitted defaults
    def make_lambda_adder(c):
        return lambda x, scale=1.0: x * scale + c

    size_before_lam = len(map_cache)
    assert_np_equal(wp.map(make_lambda_adder(10.0), a).numpy(), np.array([11.0, 12.0, 13.0], dtype=np.float32))
    assert_np_equal(wp.map(make_lambda_adder(20.0), a).numpy(), np.array([21.0, 22.0, 23.0], dtype=np.float32))
    assert_np_equal(wp.map(make_lambda_adder(10.0), a).numpy(), np.array([11.0, 12.0, 13.0], dtype=np.float32))
    test.assertEqual(len(map_cache), size_before_lam + 2)

    # Plain Python factory closures capturing different @wp.func targets
    def make_py_op(op):
        def inner(x, scale=1.0):
            return op(x) * scale

        return inner

    assert_np_equal(wp.map(make_py_op(_double_value), a).numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))
    assert_np_equal(wp.map(make_py_op(_triple_value), a).numpy(), np.array([3.0, 6.0, 9.0], dtype=np.float32))

    # Redefined plain Python functions sharing __qualname__ with different bodies
    def helper(x, scale=1.0):
        return x * scale + 10.0

    assert_np_equal(wp.map(helper, a).numpy(), np.array([11.0, 12.0, 13.0], dtype=np.float32))

    def helper(x, scale=1.0):
        return x * scale + 20.0

    assert_np_equal(wp.map(helper, a).numpy(), np.array([21.0, 22.0, 23.0], dtype=np.float32))

    # Captured and globally imported Warp composite types (vec3, custom vector types, mat22)
    vec_type = wp.vec3
    res_cap_vec = wp.map(lambda x: vec_type(x, x, x), a)
    assert_np_equal(
        res_cap_vec.numpy(),
        np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]], dtype=np.float32),
    )

    res_global_vec = wp.map(lambda x: _imported_vec3(x, x, x), a)
    assert_np_equal(
        res_global_vec.numpy(),
        np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]], dtype=np.float32),
    )

    def make_vec_splat(vtype):
        return lambda x: vtype(x)  # noqa: PLW0108

    vec2_custom = wp.types.vector(2, wp.float32)
    vec4_custom = wp.types.vector(4, wp.float32)
    assert_np_equal(
        wp.map(make_vec_splat(vec2_custom), a).numpy(),
        np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], dtype=np.float32),
    )
    assert_np_equal(
        wp.map(make_vec_splat(vec4_custom), a).numpy(),
        np.array(
            [[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0], [3.0, 3.0, 3.0, 3.0]],
            dtype=np.float32,
        ),
    )

    def annotated_vec(x: float) -> wp.vec3:
        return wp.vec3(x, x, x)

    assert_np_equal(
        wp.map(annotated_vec, a).numpy(),
        np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]], dtype=np.float32),
    )

    # Distinct @wp.func siblings sharing a name & defaults must not share a JIT module
    def make_sibling(broken):
        if broken:

            @wp.func
            def sibling_fn(x: float, scale: float = 1.0) -> float:
                return x + undefined_symbol_for_test_isolation  # noqa: F821
        else:

            @wp.func
            def sibling_fn(x: float, scale: float = 1.0) -> float:
                return x * scale + 10.0

        return sibling_fn

    f_broken = make_sibling(True)
    f_valid = make_sibling(False)
    _ = wp.map(f_broken, a, return_kernel=True)
    assert_np_equal(wp.map(f_valid, a).numpy(), np.array([11.0, 12.0, 13.0], dtype=np.float32))


def test_cache_mutable_defaults_return_kernel(test, device):
    """Verify in-place mutation of mutable defaults after return_kernel=True cannot poison map_cache."""
    a = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device)
    vecs = wp.array([wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0)], dtype=wp.vec3, device=device)

    # Lambda with mutable wp.vec3 default: snapshot keeps codegen and cache key consistent
    map_cache.clear()
    v = wp.vec3(1.0, 2.0, 3.0)
    k_vec = wp.map(lambda x, offset=v: x + offset, vecs, return_kernel=True)
    v[0] = 99.0
    out_vec = wp.empty_like(vecs)
    wp.launch(k_vec, dim=len(vecs), inputs=[vecs], outputs=[out_vec], device=device)
    assert_np_equal(out_vec.numpy(), np.array([[2.0, 2.0, 3.0], [1.0, 3.0, 3.0]], dtype=np.float32))

    v_orig = wp.vec3(1.0, 2.0, 3.0)
    res_orig = wp.map(lambda x, offset=v_orig: x + offset, vecs)
    assert_np_equal(res_orig.numpy(), np.array([[2.0, 2.0, 3.0], [1.0, 3.0, 3.0]], dtype=np.float32))
    test.assertEqual(len(map_cache), 1, "Equal snapshotted wp.vec3 default should reuse cached kernel")

    res_mut = wp.map(lambda x, offset=v: x + offset, vecs)
    assert_np_equal(res_mut.numpy(), np.array([[100.0, 2.0, 3.0], [99.0, 3.0, 3.0]], dtype=np.float32))
    test.assertEqual(len(map_cache), 2)

    # Lambda with mutable StructInstance default: snapshot keeps codegen and cache key consistent
    map_cache.clear()
    s = MyStruct()
    s.a = 10.0
    s.b = 20.0
    k_struct = wp.map(lambda x, st=s: x + st.a + st.b, a, return_kernel=True)
    s.a = 999.0
    out_struct = wp.empty_like(a)
    wp.launch(k_struct, dim=len(a), inputs=[a], outputs=[out_struct], device=device)
    assert_np_equal(out_struct.numpy(), np.array([31.0, 32.0, 33.0], dtype=np.float32))

    s_orig = MyStruct()
    s_orig.a = 10.0
    s_orig.b = 20.0
    res_s_orig = wp.map(lambda x, st=s_orig: x + st.a + st.b, a)
    assert_np_equal(res_s_orig.numpy(), np.array([31.0, 32.0, 33.0], dtype=np.float32))
    test.assertEqual(len(map_cache), 1)

    res_s_mut = wp.map(lambda x, st=s: x + st.a + st.b, a)
    assert_np_equal(res_s_mut.numpy(), np.array([1020.0, 1021.0, 1022.0], dtype=np.float32))
    test.assertEqual(len(map_cache), 2)

    # External @wp.func with mutable wp.vec3 default: return_kernel=True must not publish a stale entry
    map_cache.clear()
    v_wp = wp.vec3(1.0, 2.0, 3.0)

    @wp.func
    def shift_live(x: wp.vec3, offset: wp.vec3 = v_wp) -> wp.vec3:
        return x + offset

    k_wp = wp.map(shift_live, vecs, return_kernel=True)
    test.assertEqual(len(map_cache), 0, "Uncached return_kernel=True should not publish live mutable @wp.func default")
    v_wp[0] = 99.0
    out_wp = wp.empty_like(vecs)
    wp.launch(k_wp, dim=len(vecs), inputs=[vecs], outputs=[out_wp], device=device)
    assert_np_equal(out_wp.numpy(), np.array([[100.0, 2.0, 3.0], [99.0, 3.0, 3.0]], dtype=np.float32))

    # Restoring and repeatedly mutating the default must stay consistent across cached launches
    v_wp[0] = 1.0
    assert_np_equal(wp.map(shift_live, vecs).numpy(), np.array([[2.0, 2.0, 3.0], [1.0, 3.0, 3.0]], dtype=np.float32))
    v_wp[0] = 50.0
    assert_np_equal(wp.map(shift_live, vecs).numpy(), np.array([[51.0, 2.0, 3.0], [50.0, 3.0, 3.0]], dtype=np.float32))
    v_wp[0] = 1.0
    assert_np_equal(wp.map(shift_live, vecs).numpy(), np.array([[2.0, 2.0, 3.0], [1.0, 3.0, 3.0]], dtype=np.float32))

    # Lambda capturing a mutable wp.vec3 in its closure with return_kernel=True must not poison cache
    map_cache.clear()
    v_closure = wp.vec3(1.0, 2.0, 3.0)
    k_closure = wp.map(lambda x: x + v_closure, vecs, return_kernel=True)
    test.assertEqual(len(map_cache), 0)
    v_closure[0] = 99.0
    out_closure = wp.empty_like(vecs)
    wp.launch(k_closure, dim=len(vecs), inputs=[vecs], outputs=[out_closure], device=device)
    assert_np_equal(out_closure.numpy(), np.array([[100.0, 2.0, 3.0], [99.0, 3.0, 3.0]], dtype=np.float32))
    v_closure[0] = 1.0
    res_closure = wp.map(lambda x: x + v_closure, vecs)
    assert_np_equal(res_closure.numpy(), np.array([[2.0, 2.0, 3.0], [1.0, 3.0, 3.0]], dtype=np.float32))

    # Mid-launch mutation of a live mutable @wp.func default must not publish a stale cache entry
    map_cache.clear()
    v_race = wp.vec3(1.0, 2.0, 3.0)

    @wp.func
    def shift_race(x: wp.vec3, offset: wp.vec3 = v_race) -> wp.vec3:
        return x + offset

    orig_launch = wp.launch

    def mutating_launch(*args, **kwargs):
        v_race[0] = 50.0
        return orig_launch(*args, **kwargs)

    wp.launch = mutating_launch
    try:
        r_mutated = wp.map(shift_race, vecs)
    finally:
        wp.launch = orig_launch
    assert_np_equal(r_mutated.numpy(), np.array([[51.0, 2.0, 3.0], [50.0, 3.0, 3.0]], dtype=np.float32))
    test.assertEqual(len(map_cache), 0, "Mid-launch mutated default must not be published under old key")

    v_race[0] = 1.0
    r_restored = wp.map(shift_race, vecs)
    assert_np_equal(r_restored.numpy(), np.array([[2.0, 2.0, 3.0], [1.0, 3.0, 3.0]], dtype=np.float32))
    test.assertEqual(len(map_cache), 1, "Unmutated launch should populate map_cache cleanly")


devices = get_test_devices("basic")
cuda_test_devices_with_mempool = get_cuda_test_devices_with_mempool()


class TestMap(unittest.TestCase):
    def test_default_value_cache_key_tuples(self):
        """Verify tuple default cache keys preserve element types recursively."""
        Pair = namedtuple("Pair", ["a", "b"])

        self.assertNotEqual(_default_value_cache_key((1, 2)), _default_value_cache_key((1.0, 2.0)))
        self.assertNotEqual(_default_value_cache_key((True, 1)), _default_value_cache_key((1, True)))
        self.assertNotEqual(_default_value_cache_key(((1, 2),)), _default_value_cache_key(((1.0, 2.0),)))
        self.assertNotEqual(_default_value_cache_key((-0.0,)), _default_value_cache_key((0.0,)))
        self.assertEqual(_default_value_cache_key((float("nan"),)), _default_value_cache_key((float("nan"),)))
        self.assertEqual(
            _default_value_cache_key((wp.vec3(1.0, 2.0, 3.0),)),
            _default_value_cache_key((wp.vec3(1.0, 2.0, 3.0),)),
        )
        self.assertNotEqual(
            _default_value_cache_key((wp.vec3(1.0, 2.0, 3.0),)),
            _default_value_cache_key((wp.vec3(4.0, 5.0, 6.0),)),
        )
        self.assertNotEqual(_default_value_cache_key(Pair(1, 2)), _default_value_cache_key((1, 2)))
        self.assertNotEqual(_default_value_cache_key(Pair(1, 2)), _default_value_cache_key(Pair(1.0, 2.0)))

    def test_default_value_helpers_handle_warp_types(self):
        """Verify cache-key, snapshot, mutability, and hash helpers handle Warp type objects safely."""

        class NonCtypesScalarAttr:
            _wp_scalar_type_ = float

        type_objects = [
            wp.vec3,
            wp.vec3f,
            wp.vec3d,
            wp.types.vector(2, wp.int32),
            wp.types.vector(4, wp.float32),
            wp.types.matrix((2, 3), wp.float32),
            wp.types.matrix((3, 2), wp.float32),
            wp.mat33,
            wp.quatf,
            wp.transform,
            wp.spatial_vector,
            wp.float32,
            wp.float16,
            wp.int32,
        ]
        for t in type_objects:
            self.assertEqual(_default_value_cache_key(t), (type, t))
            self.assertIs(_snapshot_default_value(t), t)
            self.assertFalse(_has_mutable_value(t))

        # Tuples of Warp types and non-ctypes objects with _wp_scalar_type_ must not raise
        pair_types = (wp.vec3, wp.mat33)
        self.assertEqual(_default_value_cache_key(pair_types), (tuple, ((type, wp.vec3), (type, wp.mat33))))
        self.assertEqual(_snapshot_default_value(pair_types), pair_types)
        self.assertFalse(_has_mutable_value(pair_types))

        custom_obj = NonCtypesScalarAttr()
        self.assertIs(_snapshot_default_value(custom_obj), custom_obj)
        hash(_default_value_cache_key(custom_obj))

        # Custom parameterized vector/matrix types sharing __qualname__ must hash distinctly
        self.assertNotEqual(
            _hash_defaults_descriptor(_default_value_cache_key(wp.types.vector(2, wp.int32))),
            _hash_defaults_descriptor(_default_value_cache_key(wp.types.vector(4, wp.float32))),
        )
        self.assertNotEqual(
            _hash_defaults_descriptor(_default_value_cache_key(wp.types.matrix((2, 3), wp.float32))),
            _hash_defaults_descriptor(_default_value_cache_key(wp.types.matrix((3, 2), wp.float32))),
        )


add_function_test(TestMap, "test_mixed_inputs", test_mixed_inputs, devices=devices)
add_function_test(TestMap, "test_lambda", test_lambda, devices=devices)
add_function_test(TestMap, "test_multiple_return_values", test_multiple_return_values, devices=devices)
add_function_test(TestMap, "test_custom_struct_operator", test_custom_struct_operator, devices=devices)
add_function_test(TestMap, "test_name_clash", test_name_clash, devices=devices)
add_function_test(TestMap, "test_gradient", test_gradient, devices=devices)
add_function_test(
    TestMap, "test_nondifferentiable_builtin_gradient", test_nondifferentiable_builtin_gradient, devices=devices
)
add_function_test(TestMap, "test_array_ops", test_array_ops, devices=devices)
add_function_test(TestMap, "test_indexedarrays", test_indexedarrays, devices=devices)
add_function_test(TestMap, "test_broadcasting", test_broadcasting, devices=devices)
add_function_test(TestMap, "test_input_validity", test_input_validity, devices=devices)
add_function_test(TestMap, "test_output_validity", test_output_validity, devices=devices)
add_function_test(TestMap, "test_kernel_creation", test_kernel_creation, devices=devices)
add_function_test(TestMap, "test_graph_capture", test_graph_capture, devices=cuda_test_devices_with_mempool)
add_function_test(TestMap, "test_renamed_warp_module", test_renamed_warp_module, devices=devices)
add_function_test(TestMap, "test_cache_same_types_shapes", test_cache_same_types_shapes, devices=devices)
add_function_test(TestMap, "test_cache_different_shapes", test_cache_different_shapes, devices=devices)
add_function_test(TestMap, "test_cache_different_dtypes", test_cache_different_dtypes, devices=devices)
add_function_test(TestMap, "test_cache_warp_function", test_cache_warp_function, devices=devices)
add_function_test(TestMap, "test_cache_explicit_output", test_cache_explicit_output, devices=devices)
add_function_test(TestMap, "test_cache_broadcasting", test_cache_broadcasting, devices=devices)
add_function_test(TestMap, "test_default_args", test_default_args, devices=devices)
add_function_test(TestMap, "test_default_args_types", test_default_args_types, devices=devices)
add_function_test(
    TestMap, "test_default_args_overloads_and_builtins", test_default_args_overloads_and_builtins, devices=devices
)
add_function_test(TestMap, "test_default_args_errors", test_default_args_errors, devices=devices)
add_function_test(TestMap, "test_cache_default_args", test_cache_default_args, devices=devices)
add_function_test(TestMap, "test_cache_factory_closures", test_cache_factory_closures, devices=devices)
add_function_test(
    TestMap, "test_cache_mutable_defaults_return_kernel", test_cache_mutable_defaults_return_kernel, devices=devices
)


class TestMapDebug(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._saved_mode = wp.config.mode
        wp.config.mode = "debug"

    @classmethod
    def tearDownClass(cls):
        wp.config.mode = cls._saved_mode


def _run_debug_map_test(test, device, test_func):
    if wp.get_device(device).is_cuda and run_test_in_subprocess(test):
        return

    test_func(test, device)


def test_mixed_inputs_debug(test, device):
    _run_debug_map_test(test, device, test_mixed_inputs)


def test_kernel_creation_debug(test, device):
    _run_debug_map_test(test, device, test_kernel_creation)


def test_default_args_debug(test, device):
    _run_debug_map_test(test, device, test_default_args)


add_function_test(TestMapDebug, "test_mixed_inputs", test_mixed_inputs_debug, devices=devices)
add_function_test(TestMapDebug, "test_kernel_creation", test_kernel_creation_debug, devices=devices)
add_function_test(TestMapDebug, "test_default_args", test_default_args_debug, devices=devices)

if __name__ == "__main__":
    unittest.main(verbosity=2)
