# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import copy
import functools
import gc
import importlib
import inspect
import linecache
import math
import os
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
import weakref
from typing import Any
from unittest import mock

import warp as wp
from warp._src import codegen
from warp.tests import aux_test_array_slot_operators as slot_operators
from warp.tests import aux_test_extract_source_patterns as patterns
from warp.tests import aux_test_function_double as function_double
from warp.tests import aux_test_function_triple as function_triple
from warp.tests.aux_test_extract_source_patterns import contains_truncating_string
from warp.tests.unittest_utils import *

_KERNEL_RETURN_ERROR_PATTERN = (
    r"Warp kernels cannot return values\. Write results to output arguments, "
    r"and omit the return annotation or use `-> None`\."
)


@wp.kernel
def test_expect():
    a = 1.0
    a += 2.0

    wp.expect_eq(123, 123)
    wp.expect_neq(123, 234)

    wp.expect_eq(wp.vec2(1.0, 2.0), wp.vec2(1.0, 2.0))
    wp.expect_neq(wp.vec2(1.0, 2.0), wp.vec2(2.0, 3.0))

    wp.expect_eq(wp.mat22(1.0, 2.0, 3.0, 4.0), wp.mat22(1.0, 2.0, 3.0, 4.0))
    wp.expect_neq(wp.mat22(1.0, 2.0, 3.0, 4.0), wp.mat22(2.0, 3.0, 4.0, 5.0))


def parenthesized_multiline_lambda():
    # qd is intentionally unused to match a two-argument callback signature.
    # fmt: off
    return lambda q, qd: (
        q[0] == 0.0
        and q[1] == 0.0
    )
    # fmt: on


@wp.kernel
def test_rename():
    a = 0
    b = 1

    a = b
    a = 2

    wp.expect_eq(a, 2)
    wp.expect_eq(b, 1)


@wp.kernel
def test_inplace():
    a = 1.0
    a += 2.0

    wp.expect_eq(a, 3.0)


@wp.kernel
def test_constant(c: float):
    a = 0.0
    a = c + 1.0

    wp.expect_eq(a, 2.0)


@wp.kernel
def test_dynamic_for_rename(n: int):
    f0 = int(0.0)
    f1 = int(1.0)

    for _i in range(0, n):
        f = f0 + f1

        f0 = f1
        f1 = f

    wp.expect_eq(f1, 89)


@wp.kernel
def test_dynamic_for_inplace(n: int):
    a = float(0.0)

    for _i in range(0, n):
        a += 1.0

    wp.expect_eq(a, float(n))


@wp.kernel
def test_reassign():
    f0 = 1.0
    f1 = f0

    f1 = f1 + 2.0

    wp.expect_eq(f1, 3.0)
    wp.expect_eq(f0, 1.0)


@wp.kernel
def test_dynamic_reassign(n: int):
    f0 = wp.vec3()
    f1 = f0

    for _i in range(0, n):
        f1 = f1 - wp.vec3(2.0, 0.0, 0.0)

    wp.expect_eq(f1, wp.vec3(-4.0, 0.0, 0.0))
    wp.expect_eq(f0, wp.vec3())


@wp.kernel
def test_range_static_sum(result: wp.array[int]):
    a = int(0)
    for _i in range(10):
        a = a + 1

    b = int(0)
    for _i in range(0, 10):
        b = b + 1

    c = int(0)
    for _i in range(0, 20, 2):
        c = c + 1

    result[0] = a
    result[1] = b
    result[2] = c


@wp.kernel
def test_range_dynamic_sum(start: int, end: int, step: int, result: wp.array[int]):
    a = int(0)
    for _i in range(end):
        a = a + 1

    b = int(0)
    for _i in range(start, end):
        b = b + 1

    c = int(0)
    for _i in range(start, end * step, step):
        c = c + 1

    d = int(0)
    for _i in range(end * step, start, -step):
        d = d + 1

    result[0] = a
    result[1] = b
    result[2] = c
    result[3] = d


@wp.kernel
def test_range_dynamic(start: int, end: int, step: int, result: wp.array[int]):
    output = int(0)
    for i in range(start, end, step):
        result[output] = i
        output += 1


@wp.kernel
def test_range_dynamic_nested(n: int):
    sum1 = float(0.0)
    sum2 = float(0.0)
    sum3 = float(0.0)

    for _i in range(n):
        sum1 = sum1 + 1.0
        sum3 = sum3 + 1.0

        for _j in range(n):
            sum2 = sum2 + 1.0
            sum3 = sum3 + 1.0

        sum3 = sum3 + 1.0

    wp.expect_eq(sum1, float(n))
    wp.expect_eq(sum2, float(n * n))
    wp.expect_eq(sum3, float(n * n + 2 * n))


@wp.kernel
def test_while(n: int):
    i = int(0)

    while i < n:
        i = i + 1

    wp.expect_eq(i, n)


@wp.kernel
def test_pass(n: int):
    i = int(0)

    while i < n:
        if False:
            pass
        else:
            i = i + 1

    wp.expect_eq(i, n)


@wp.kernel
def test_break(n: int):
    a = int(0)

    for _i in range(0, n):
        if a == 5:
            break

        a += 1

    wp.expect_eq(a, 5)


@wp.kernel
def test_break_early(n: int):
    a = int(0)

    for i in range(0, n):
        if i > 5:
            a = 1
            break

    wp.expect_eq(a, 1)


@wp.kernel
def test_break_unroll():
    a = int(0)

    for i in range(0, 10):
        if i > 5:
            a = i
            break

    wp.expect_eq(a, 6)


@wp.kernel
def test_break_while():
    a = int(0)

    while a < 10:
        if a > 5:
            break
        a += 1

    wp.expect_eq(a, 6)


# while True with conditional break and observable side effects
@wp.kernel
def test_break_while_true():
    a = int(0)
    total = int(0)

    while True:
        total += a
        a += 1
        if a >= 5:
            break

    wp.expect_eq(a, 5)
    wp.expect_eq(total, 10)  # 0+1+2+3+4


# nested while True loops with conditional breaks
@wp.kernel
def test_break_while_true_nested():
    total = int(0)
    i = int(0)

    while True:
        j = int(0)
        while True:
            total += 1
            j += 1
            if j >= 3:
                break
        i += 1
        if i >= 4:
            break

    wp.expect_eq(total, 12)  # 4 * 3


@wp.kernel
def test_break_multiple(n: int):
    a = int(0)

    for i in range(0, n):
        if i == 6:
            a = 1
            break

        if i == 5:
            a = 2
            break

        if i == 7:
            a = 3
            break

    wp.expect_eq(a, 2)


@wp.kernel
def test_continue(n: int):
    a = int(0)

    for i in range(0, n):
        if i == 5:
            continue

        a += 1

    wp.expect_eq(a, n - 1)


@wp.kernel
def test_continue_unroll():
    a = int(0)

    for i in range(0, 10):
        if i == 5:
            continue

        a += 1

    wp.expect_eq(a, 9)


lower = wp.constant(-3)
upper = wp.constant(3)
step = wp.constant(2)


# test unrolling of loops with constant size params
# we can't easily test if unrolling has occurred
# so just verify correctness at this stage
@wp.kernel
def test_range_constant():
    s = 0
    for i in range(upper):
        s += i

    # sum [0, 3)
    wp.expect_eq(s, 3)

    s = 0
    for i in range(lower, upper):
        s += i

    # sum [-3, 3)
    wp.expect_eq(s, -3)

    s = 0
    for i in range(lower, upper, step):
        s += i

    # sum [-3, 3)
    wp.expect_eq(s, -3)


@wp.kernel
def test_range_constant_empty():
    count = int(0)

    for _i in range(100, 2, 1):
        count += 1

    for _i in range(2, 100, -1):
        count += 1

    wp.expect_eq(count, 0)


N = wp.constant(3)


# test a dynamic loop nested between loops expected to be unrolled.
@wp.kernel
def test_range_constant_dynamic_nested(m: int):
    s = int(0)
    for _i in range(N):
        for _k in range(m):
            for _j in range(N):
                s += 1

    wp.expect_eq(s, N * m * N)


@wp.kernel
def test_range_expression():
    idx = 1
    batch_size = 100

    a = wp.float(0.0)
    c = wp.float(1.0)

    # constant expression with a function
    for _i in range(4 * idx, wp.min(4 * idx + 4, batch_size)):
        a += c

    for _i in range(4 * idx, min(4 * idx + 4, batch_size)):
        a += c

    tid = wp.tid()

    # dynamic expression with a function
    for _i in range(4 * idx, wp.min(4 * idx, tid + 1000)):
        a += c

    for _i in range(4 * idx, min(4 * idx, tid + 1000)):
        a += c

    wp.expect_eq(a, 8.0)


def test_unresolved_func(test, device):
    """Keep an unresolved-function kernel in a separate module so the current module still loads.

    A kernel with an unresolved function must live in a separate module, otherwise the current module would fail to
    load. The bad fixture is imported only for this test so it can be removed from Warp's user module registry before
    later force-load checks.
    """
    unresolved_func_module = importlib.import_module("warp.tests.aux_test_unresolved_func")
    unresolved_func_kernel = unresolved_func_module.unresolved_func_kernel

    # ensure that an appropriate exception is raised when the bad module gets loaded
    with test.assertRaisesRegex(AttributeError, "Could not find function wp.missing_func"):
        wp.launch(unresolved_func_kernel, dim=1, inputs=[], device=device)

    # remove all references to the bad module so that subsequent calls to wp.force_load()
    # won't try to load it unless we explicitly re-import it again
    del wp._src.context.user_modules["warp.tests.aux_test_unresolved_func"]
    del sys.modules["warp.tests.aux_test_unresolved_func"]


def test_unresolved_symbol(test, device):
    """Keep an unresolved-symbol kernel in a separate module so the current module still loads.

    A kernel with an unresolved symbol must live in a separate module, otherwise the current module would fail to
    load. The bad fixture is imported only for this test so it can be removed from Warp's user module registry before
    later force-load checks.
    """
    unresolved_symbol_module = importlib.import_module("warp.tests.aux_test_unresolved_symbol")
    unresolved_symbol_kernel = unresolved_symbol_module.unresolved_symbol_kernel

    # ensure that an appropriate exception is raised when the bad module gets loaded
    with test.assertRaisesRegex(KeyError, "Referencing undefined symbol: missing_symbol"):
        wp.launch(unresolved_symbol_kernel, dim=1, inputs=[], device=device)

    # remove all references to the bad module so that subsequent calls to wp.force_load()
    # won't try to load it unless we explicitly re-import it again
    del wp._src.context.user_modules["warp.tests.aux_test_unresolved_symbol"]
    del sys.modules["warp.tests.aux_test_unresolved_symbol"]


def test_invalid_namespace_path(test, device):
    """Test that invalid namespace paths in kernel function calls are rejected."""

    # Test 1: Invalid intermediate namespace (wp.foo.bar.tid)
    def kernel_invalid_intermediate():
        tid = wp.foo.bar.tid()
        print(tid)

    kernel = make_isolated_kernel(kernel_invalid_intermediate)
    with test.assertRaisesRegex(AttributeError, r"`foo` is not an attribute of"):
        wp.launch(kernel, dim=1, device=device)

    # Test 2: Valid submodule but function doesn't exist there (wp.types.tid)
    def kernel_submodule_missing_func():
        tid = wp.types.tid()
        print(tid)

    kernel = make_isolated_kernel(kernel_submodule_missing_func)
    with test.assertRaisesRegex(AttributeError, r"Could not find function wp.types.tid"):
        wp.launch(kernel, dim=1, device=device)

    # Test 3: Missing function on warp module (wp.nonexistent_func)
    def kernel_missing_func():
        x = wp.nonexistent_func()
        print(x)

    kernel = make_isolated_kernel(kernel_missing_func)
    with test.assertRaisesRegex(AttributeError, r"Could not find function wp.nonexistent_func"):
        wp.launch(kernel, dim=1, device=device)


def test_error_global_var(test, device):
    arr = wp.array((1.0, 2.0, 3.0), dtype=float, device=device)

    def kernel_1_fn(out: wp.array[float]):
        out[0] = arr[0]

    def kernel_2_fn(out: wp.array[float]):
        out[0] = arr

    def kernel_3_fn(out: wp.array[float]):
        out[0] = wp.lower_bound(arr, 2.0)

    out = wp.empty_like(arr)

    kernel = make_isolated_kernel(kernel_1_fn)
    with test.assertRaisesRegex(TypeError, r"Invalid external reference type: <class 'warp._src.types.array'>"):
        wp.launch(kernel, dim=out.shape, inputs=(), outputs=(out,), device=device)

    kernel = make_isolated_kernel(kernel_2_fn)
    with test.assertRaisesRegex(TypeError, r"Invalid external reference type: <class 'warp._src.types.array'>"):
        wp.launch(kernel, dim=out.shape, inputs=(), outputs=(out,), device=device)

    kernel = make_isolated_kernel(kernel_3_fn)
    with test.assertRaisesRegex(TypeError, r"Invalid external reference type: <class 'warp._src.types.array'>"):
        wp.launch(kernel, dim=out.shape, inputs=(), outputs=(out,), device=device)


def test_error_collection_construct(test, device):
    def kernel_1_fn():
        x = [1.0, 2.0, 3.0]

    def kernel_2_fn():
        x = {"a": 1.0, "b": 2.0, "c": 3.0}

    kernel = make_isolated_kernel(kernel_1_fn)
    with test.assertRaisesRegex(
        RuntimeError,
        r"List constructs are not supported in kernels. Use vectors like `wp.vec3\(\)` for small fixed-size collections, or `wp.zeros\(shape=N, dtype=\.\.\.\)` for stack-allocated arrays.",
    ):
        wp.launch(kernel, dim=1, device=device)

    kernel = make_isolated_kernel(kernel_2_fn)
    with test.assertRaisesRegex(RuntimeError, r"Construct `ast.Dict` not supported in kernels."):
        wp.launch(kernel, dim=1, device=device)


def test_error_unmatched_arguments(test, device):
    def kernel_1_fn():
        a = 1 * 1.0

    def kernel_2_fn():
        wp.expect_eq(wp.dot(wp.vec2(1.0, 2.0), wp.vec2h(1.0, 2.0)), 0.0)

    kernel = make_isolated_kernel(kernel_1_fn)
    with test.assertRaisesRegex(RuntimeError, r"Input types must be the same, got \['int32', 'float32'\]"):
        wp.launch(kernel, dim=1, device=device)

    kernel = make_isolated_kernel(kernel_2_fn)
    with test.assertRaisesRegex(
        RuntimeError,
        r"Input types must be exactly the same, got \['vec2f', 'vec2h'\]",
    ):
        wp.launch(kernel, dim=1, device=device)


def test_error_kernel_return_value(test, device):
    """Allow kernels to return without a value."""

    @wp.kernel(module="unique")
    def f0(x: float):
        return

    wp.launch(f0, dim=1, inputs=[3.0], device=device)

    # kernels can explicitly annotate that they return nothing
    @wp.kernel(module="unique")
    def f0_none(x: float) -> None:
        return

    wp.launch(f0_none, dim=1, inputs=[3.0], device=device)

    # Python's NoneType spelling is equivalent to a None return annotation
    @wp.kernel(module="unique")
    def f0_none_type(x: float) -> types.NoneType:
        return

    wp.launch(f0_none_type, dim=1, inputs=[3.0], device=device)

    # return None is still a value-returning statement and is not valid in kernels
    @wp.kernel(module="unique")
    def f0_return_none(x: float):
        return None

    with test.assertRaisesRegex(wp.WarpCodegenTypeError, _KERNEL_RETURN_ERROR_PATTERN):
        wp.launch(f0_return_none, dim=1, inputs=[3.0], device=device)

    @wp.kernel(module="unique")
    def f0_none_return_none(x: float) -> None:
        return None

    with test.assertRaisesRegex(wp.WarpCodegenTypeError, _KERNEL_RETURN_ERROR_PATTERN):
        wp.launch(f0_none_return_none, dim=1, inputs=[3.0], device=device)

    # kernels can't return a value
    @wp.kernel(module="unique")
    def f1(x: float) -> float:
        return x

    with test.assertRaisesRegex(wp.WarpCodegenTypeError, _KERNEL_RETURN_ERROR_PATTERN):
        wp.launch(f1, dim=1, inputs=[3.0], device=device)

    # types that have no C-equivalent can't be returned from kernels either
    @wp.kernel(module="unique")
    def f2(x: float) -> wp.vec4f:
        return wp.vec4f(x)

    with test.assertRaisesRegex(wp.WarpCodegenTypeError, _KERNEL_RETURN_ERROR_PATTERN):
        wp.launch(f2, dim=1, inputs=[3.0], device=device)

    # also when the return type is not defined, no value can be returned
    @wp.kernel(module="unique")
    def f3(x: float):
        return x

    with test.assertRaisesRegex(wp.WarpCodegenTypeError, _KERNEL_RETURN_ERROR_PATTERN):
        wp.launch(f3, dim=1, inputs=[3.0], device=device)

    # specifying a non-None return annotation is invalid even with a bare return
    @wp.kernel(module="unique")
    def f4(x: float) -> float:
        return

    with test.assertRaisesRegex(wp.WarpCodegenTypeError, _KERNEL_RETURN_ERROR_PATTERN):
        wp.launch(f4, dim=1, inputs=[3.0], device=device)

    # kernel diagnostics should win over function-style return type mismatch diagnostics
    @wp.kernel(module="unique")
    def f5(x: float) -> int:
        return x

    with test.assertRaisesRegex(wp.WarpCodegenTypeError, _KERNEL_RETURN_ERROR_PATTERN):
        wp.launch(f5, dim=1, inputs=[3.0], device=device)

    # generic kernel argument inference should ignore invalid return annotations
    @wp.kernel(module="unique")
    def f6(x: Any) -> float:
        return

    with test.assertRaisesRegex(wp.WarpCodegenTypeError, _KERNEL_RETURN_ERROR_PATTERN):
        wp.launch(f6, dim=1, inputs=[3.0], device=device)


def test_error_kernel_return_alias_unique_module_reuse(test, device):
    """Verify aliased kernel return annotations prevent unique-module reuse."""

    Ret = None

    @wp.kernel(module="unique")
    def aliased_return_kernel(x: float) -> Ret:
        return

    wp.launch(aliased_return_kernel, dim=1, inputs=[3.0], device=device)

    Ret = float

    @wp.kernel(module="unique")
    def aliased_return_kernel(x: float) -> Ret:
        return

    with test.assertRaisesRegex(wp.WarpCodegenTypeError, _KERNEL_RETURN_ERROR_PATTERN):
        wp.launch(aliased_return_kernel, dim=1, inputs=[3.0], device=device)


def test_error_generic_kernel_return_alias_unique_module_reuse(test, device):
    """Verify generic aliased kernel returns prevent unique-module reuse."""

    Ret = None

    @wp.kernel(module="unique")
    def aliased_generic_return_kernel(x: Any) -> Ret:
        return

    wp.launch(aliased_generic_return_kernel, dim=1, inputs=[3.0], device=device)

    Ret = float

    @wp.kernel(module="unique")
    def aliased_generic_return_kernel(x: Any) -> Ret:
        return

    with test.assertRaisesRegex(wp.WarpCodegenTypeError, _KERNEL_RETURN_ERROR_PATTERN):
        wp.launch(aliased_generic_return_kernel, dim=1, inputs=[3.0], device=device)


def test_error_mutating_constant_in_dynamic_loop(test, device):
    @wp.kernel(module="unique")
    def dynamic_loop_kernel(n: int, input: wp.array[float]):
        my_constant = 0.0
        for i in range(n):
            my_constant += input[i]

    inputs = wp.array([1.0, 2.0, 3.0], dtype=float, device=device)
    with test.assertRaisesRegex(
        wp.WarpCodegenError,
        r"Error mutating a constant my_constant inside a dynamic loop, use the following syntax\: pi = float\(3\.141\) to declare a dynamic variable",
    ):
        wp.launch(dynamic_loop_kernel, dim=1, inputs=[3, inputs], device=device)

    # the following nested loop must not raise an error
    const_a = 7
    const_b = 5

    @wp.kernel(module="unique")
    def mixed_dyn_static_loop_kernel(dyn_a: int, dyn_b: int, dyn_c: int, output: wp.array2d[float]):
        tid = wp.tid()
        for i in range(const_a + 1):
            for j in range(dyn_a + 1):
                for k in range(dyn_b + 1):
                    for l in range(const_b + 1):
                        for m in range(dyn_c + 1):
                            coeff = i + j + k + l + m
                            output[tid, coeff] = 1.0

    dyn_a, dyn_b, dyn_c = 3, 4, 5
    num_threads = 10
    output = wp.empty([num_threads, const_a + const_b + dyn_a + dyn_b + dyn_c + 1], dtype=float, device=device)
    wp.launch(
        mixed_dyn_static_loop_kernel,
        num_threads,
        inputs=[
            dyn_a,
            dyn_b,
            dyn_c,
        ],
        outputs=[output],
        device=device,
    )
    assert_np_equal(output.numpy(), np.ones([num_threads, const_a + const_b + dyn_a + dyn_b + dyn_c + 1]))

    @wp.kernel(module="unique")
    def static_then_dynamic_loop_kernel(mats: wp.array[wp.mat33d]):
        tid = wp.tid()
        mat = wp.mat33d()
        for i in range(3):
            for j in range(3):
                mat[i, j] = wp.float64(0.0)

        dim = 2
        for i in range(dim + 1):
            for j in range(dim + 1):
                mat[i, j] = wp.float64(1.0)

        mats[tid] = mat

    mats = wp.empty(1, dtype=wp.mat33d, device=device)
    wp.launch(static_then_dynamic_loop_kernel, dim=1, inputs=[mats], device=device)
    assert_np_equal(mats.numpy(), np.ones((1, 3, 3)))

    @wp.kernel(module="unique")
    def dynamic_then_static_loop_kernel(mats: wp.array[wp.mat33d]):
        tid = wp.tid()
        mat = wp.mat33d()

        dim = 2
        for i in range(dim + 1):
            for j in range(dim + 1):
                mat[i, j] = wp.float64(1.0)

        for i in range(3):
            for j in range(3):
                mat[i, j] = wp.float64(0.0)

        mats[tid] = mat

    mats = wp.empty(1, dtype=wp.mat33d, device=device)
    wp.launch(dynamic_then_static_loop_kernel, dim=1, inputs=[mats], device=device)
    assert_np_equal(mats.numpy(), np.zeros((1, 3, 3)))


@wp.kernel
def for_iter_reused_redeclared_while(out: wp.array[wp.int32]):
    acc = int(0)
    for i in range(2):
        acc = acc + i
    i = int(0)
    while i < 3:
        acc = acc + 10
        i = i + 1
    out[0] = acc


@wp.kernel
def for_iter_reused_different_name(out: wp.array[wp.int32]):
    acc = int(0)
    for i in range(2):
        acc = acc + i
    j = int(0)
    while j < 3:
        acc = acc + 10
        j = j + 1
    out[0] = acc


@wp.kernel
def for_iter_reused_bounded_while(out: wp.array[wp.int32]):
    s = int(0)
    for i in range(2):
        s = s + i
    i = int(0)
    k = int(0)
    while k < 3:
        i = i + 1
        k = k + 1
    out[0] = i


@wp.kernel
def for_iter_reused_augassign(out: wp.array[wp.int32]):
    s = int(0)
    for i in range(2):
        s = s + i
    i = int(0)
    k = int(0)
    while k < 3:
        i += 1
        k += 1
    out[0] = i


@wp.kernel
def for_iter_reused_dynamic_for(n: int, out: wp.array[wp.int32]):
    acc = int(0)
    for i in range(2):
        acc = acc + i
    for i in range(n):
        acc = acc + i
    out[0] = acc


@wp.kernel
def for_iter_reused_reassign_in_dynamic_loop(n: int, out: wp.array[wp.int32]):
    acc = int(0)
    for i in range(3):
        acc = acc + i
    for d in range(n):
        i = d * 2
        acc = acc + i
    out[0] = acc


@wp.kernel
def for_iter_mutated_reuse_self_ref(out: wp.array[wp.int32]):
    s = int(0)
    for i in range(2):
        s = s + i
    k = int(0)
    while k < 3:
        i = i + 1
        k = k + 1
    out[0] = i


@wp.kernel
def for_iter_mutated_reuse_augassign(out: wp.array[wp.int32]):
    s = int(0)
    for i in range(2):
        s = s + i
    k = int(0)
    while k < 3:
        i += 1
        k += 1
    out[0] = i


@wp.kernel
def for_iter_mutated_reuse_indirect(out: wp.array[wp.int32]):
    s = int(0)
    for i in range(2):
        s = s + i
    k = int(0)
    while k < 3:
        tmp = i
        i = tmp + 1
        k = k + 1
    out[0] = i


def test_for_iter_reused_in_dynamic_loop(test, device):
    """Verify that re-declaring a static-loop index makes it a loop-carried dynamic local.

    A name previously used as an unrolled ``range()`` index must behave as an ordinary local
    after it is re-declared. These kernels cover reuse as a ``while`` induction variable,
    augmented assignment, reuse as a dynamic ``for`` index, and reassignment to a fresh
    per-iteration value. A fresh-name control verifies the expected result independently.
    """
    out = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(for_iter_reused_redeclared_while, dim=1, inputs=[out], device=device)
    assert_np_equal(out.numpy(), np.array([31], dtype=np.int32))

    out = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(for_iter_reused_different_name, dim=1, inputs=[out], device=device)
    assert_np_equal(out.numpy(), np.array([31], dtype=np.int32))

    out = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(for_iter_reused_bounded_while, dim=1, inputs=[out], device=device)
    assert_np_equal(out.numpy(), np.array([3], dtype=np.int32))

    out = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(for_iter_reused_augassign, dim=1, inputs=[out], device=device)
    assert_np_equal(out.numpy(), np.array([3], dtype=np.int32))

    out = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(for_iter_reused_dynamic_for, dim=1, inputs=[3, out], device=device)
    assert_np_equal(out.numpy(), np.array([4], dtype=np.int32))

    out = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(for_iter_reused_reassign_in_dynamic_loop, dim=1, inputs=[3, out], device=device)
    assert_np_equal(out.numpy(), np.array([9], dtype=np.int32))


def test_for_iter_mutated_reuse_in_dynamic_loop(test, device):
    """Verify that mutating a leaked static-loop index carries its value across dynamic-loop iterations.

    Each kernel starts with the unrolled loop's leaked value of ``i == 1`` and increments
    it three times using a separate loop counter, so the dynamic loop always terminates.
    The direct, augmented-assignment, and temporary-mediated forms must all produce
    ``i == 4``; without loop-carried materialization, they produce ``i == 2``.
    """
    out = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(for_iter_mutated_reuse_self_ref, dim=1, inputs=[out], device=device)
    assert_np_equal(out.numpy(), np.array([4], dtype=np.int32))

    out = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(for_iter_mutated_reuse_augassign, dim=1, inputs=[out], device=device)
    assert_np_equal(out.numpy(), np.array([4], dtype=np.int32))

    out = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(for_iter_mutated_reuse_indirect, dim=1, inputs=[out], device=device)
    assert_np_equal(out.numpy(), np.array([4], dtype=np.int32))


def test_error_return_annotation_mismatch(test, device):
    @wp.func
    def foo_1(x: wp.int32) -> wp.int16:
        return wp.int8(x)

    def kernel_1_fn():
        x = foo_1(123)

    @wp.func
    def foo_2(x: int) -> int:
        return (x + x, x * x)

    def kernel_2_fn():
        x = foo_2(123)

    @wp.func
    def foo_3(x: int) -> tuple[int, int]:
        return (x, 1.23)

    def kernel_3_fn():
        _x, _y = foo_3(123)

    @wp.func
    def foo_4(x: int) -> tuple[int, int, int]:
        return (x + x, x * x)

    def kernel_4_fn():
        _x, _y, _z = foo_4(123)

    kernel = make_isolated_kernel(kernel_1_fn)
    with test.assertRaisesRegex(
        wp.WarpCodegenError,
        r"The function `foo_1` has its return type annotated as `int16` but the code returns a value of type `int8`.",
    ):
        wp.launch(kernel, dim=1, device=device)

    kernel = make_isolated_kernel(kernel_2_fn)
    with test.assertRaisesRegex(
        wp.WarpCodegenError,
        r"The function `foo_2` has its return type annotated as `int` but the code returns 2 values.",
    ):
        wp.launch(kernel, dim=1, device=device)

    kernel = make_isolated_kernel(kernel_3_fn)
    with test.assertRaisesRegex(
        wp.WarpCodegenError,
        r"The function `foo_3` has its return type annotated as `tuple\[int, int\]` but the code returns a tuple with types `\(int32, float32\)`.",
    ):
        wp.launch(kernel, dim=1, device=device)

    kernel = make_isolated_kernel(kernel_4_fn)
    with test.assertRaisesRegex(
        wp.WarpCodegenError,
        r"The function `foo_4` has its return type annotated as a tuple of 3 elements but the code returns 2 values.",
    ):
        wp.launch(kernel, dim=1, device=device)


@wp.kernel
def test_call_syntax():
    expected_pow = 16.0
    wp.expect_eq(wp.pow(2.0, 4.0), expected_pow)
    wp.expect_eq(wp.pow(x=2.0, y=4.0), expected_pow)
    wp.expect_eq(wp.pow(2.0, y=4.0), expected_pow)
    wp.expect_eq(wp.pow(y=4.0, x=2.0), expected_pow)

    expected_matrix = wp.mat44(2.0, 0.0, 0.0, 1.0, 0.0, 3.0, 0.0, 2.0, 0.0, 0.0, 4.0, 3.0, 0.0, 0.0, 0.0, 1.0)
    pos = wp.vec3(1.0, 2.0, 3.0)
    rot = wp.quat(0.0, 0.0, 0.0, 1.0)
    scale = wp.vec3(2.0, 3.0, 4.0)
    wp.expect_eq(wp.transform_compose(pos, rot, scale), expected_matrix)
    wp.expect_eq(wp.transform_compose(position=pos, rotation=rot, scale=scale), expected_matrix)
    wp.expect_eq(wp.transform_compose(rotation=rot, position=pos, scale=scale), expected_matrix)


# test shadowing builtin functions
@wp.func
def sum(a: wp.vec3) -> float:
    return a[0] + a[1] + a[2]


@wp.kernel
def test_shadow_builtin():
    wp.expect_eq(sum(wp.vec3(1.0)), 3.0)


@wp.struct
class Iterator:
    valid: wp.bool


@wp.kernel(enable_backward=False)
def test_while_condition_eval():
    it = Iterator()
    it.valid = True
    while it.valid:
        it.valid = False


@wp.kernel
def conditional_return_or_sum(result: wp.array[wp.int32]):
    tid = wp.tid()

    if tid < 256:
        return

    wp.atomic_add(result, 0, 1)


def test_codegen_return_in_kernel(test, device):
    result = wp.zeros(1, dtype=wp.int32, device=device)

    grid_size = 1024

    # On CUDA devices, this becomes a grid-stride loop
    wp.launch(conditional_return_or_sum, dim=grid_size, inputs=[result], block_dim=256, max_blocks=1, device=device)

    test.assertEqual(result.numpy()[0], grid_size - 256)


@wp.kernel
def conditional_ifexp(x: float, result: wp.array[wp.int32]):
    wp.atomic_add(result, 0, 1) if x > 0.0 else wp.atomic_add(result, 1, 1)


def test_ifexp_only_executes_one_branch(test, device):
    result = wp.zeros(2, dtype=wp.int32, device=device)

    wp.launch(conditional_ifexp, dim=1, inputs=[1.0, result], device=device)

    values = result.numpy()
    # Only first branch is taken
    test.assertEqual(values[0], 1)
    test.assertEqual(values[1], 0)


@wp.kernel
def test_multiple_return_values_quat_to_axis_angle_kernel(
    q: wp.quath,
    expected_axis: wp.vec3h,
    expected_angle: wp.float16,
):
    axis, angle = wp.quat_to_axis_angle(q)

    wp.expect_near(axis[0], expected_axis[0], tolerance=wp.float16(1e-3))
    wp.expect_near(axis[1], expected_axis[1], tolerance=wp.float16(1e-3))
    wp.expect_near(axis[2], expected_axis[2], tolerance=wp.float16(1e-3))

    wp.expect_near(angle, expected_angle, tolerance=wp.float16(1e-3))


@wp.kernel
def test_multiple_return_values_svd3_kernel(
    A: wp.mat33f,
    expected_U: wp.mat33f,
    expected_sigma: wp.vec3f,
    expected_V: wp.mat33f,
):
    U, sigma, V = wp.svd3(A)

    wp.expect_near(U[0][0], expected_U[0][0], tolerance=1e-5)
    wp.expect_near(U[0][1], expected_U[0][1], tolerance=1e-5)
    wp.expect_near(U[0][2], expected_U[0][2], tolerance=1e-5)
    wp.expect_near(U[1][0], expected_U[1][0], tolerance=1e-5)
    wp.expect_near(U[1][1], expected_U[1][1], tolerance=1e-5)
    wp.expect_near(U[1][2], expected_U[1][2], tolerance=1e-5)
    wp.expect_near(U[2][0], expected_U[2][0], tolerance=1e-5)
    wp.expect_near(U[2][1], expected_U[2][1], tolerance=1e-5)
    wp.expect_near(U[2][2], expected_U[2][2], tolerance=1e-5)

    wp.expect_near(sigma[0], expected_sigma[0], tolerance=1e-5)
    wp.expect_near(sigma[1], expected_sigma[1], tolerance=1e-5)
    wp.expect_near(sigma[2], expected_sigma[2], tolerance=1e-5)

    wp.expect_near(V[0][0], expected_V[0][0], tolerance=1e-5)
    wp.expect_near(V[0][1], expected_V[0][1], tolerance=1e-5)
    wp.expect_near(V[0][2], expected_V[0][2], tolerance=1e-5)
    wp.expect_near(V[1][0], expected_V[1][0], tolerance=1e-5)
    wp.expect_near(V[1][1], expected_V[1][1], tolerance=1e-5)
    wp.expect_near(V[1][2], expected_V[1][2], tolerance=1e-5)
    wp.expect_near(V[2][0], expected_V[2][0], tolerance=1e-5)
    wp.expect_near(V[2][1], expected_V[2][1], tolerance=1e-5)
    wp.expect_near(V[2][2], expected_V[2][2], tolerance=1e-5)


def test_multiple_return_values(test, device):
    q = wp.quath(1.0, 2.0, 3.0, 4.0)
    expected_axis = wp.vec3h(0.26726124, 0.53452247, 0.80178368)
    expected_angle = 1.50408018

    axis, angle = wp.quat_to_axis_angle(q)

    test.assertAlmostEqual(float(axis[0]), float(expected_axis[0]), places=3)
    test.assertAlmostEqual(float(axis[1]), float(expected_axis[1]), places=3)
    test.assertAlmostEqual(float(axis[2]), float(expected_axis[2]), places=3)

    test.assertAlmostEqual(float(angle), expected_angle, places=3)

    wp.launch(
        test_multiple_return_values_quat_to_axis_angle_kernel,
        dim=1,
        inputs=(q, expected_axis, expected_angle),
        device=device,
    )

    # fmt: off
    A = wp.mat33(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)
    expected_U = wp.mat33(
        0.21483721, 0.88723058, -0.40824816,
        0.52058744, 0.24964368, 0.81649637,
        0.82633746, -0.38794267, -0.40824834,
    )
    expected_sigma = wp.vec3(16.84809875, 1.06836915, 0.00000019)
    expected_V = wp.mat33(
        0.47967088, -0.77669406, 0.40824246,
        0.57236743, -0.07568054, -0.81649727,
        0.66506463, 0.62531471, 0.40825251,
    )
    # fmt: on

    U, sigma, V = wp.svd3(A)

    test.assertAlmostEqual(U[0][0], expected_U[0][0], places=5)
    test.assertAlmostEqual(U[0][1], expected_U[0][1], places=5)
    test.assertAlmostEqual(U[0][2], expected_U[0][2], places=5)
    test.assertAlmostEqual(U[1][0], expected_U[1][0], places=5)
    test.assertAlmostEqual(U[1][1], expected_U[1][1], places=5)
    test.assertAlmostEqual(U[1][2], expected_U[1][2], places=5)
    test.assertAlmostEqual(U[2][0], expected_U[2][0], places=5)
    test.assertAlmostEqual(U[2][1], expected_U[2][1], places=5)
    test.assertAlmostEqual(U[2][2], expected_U[2][2], places=5)

    test.assertAlmostEqual(sigma[0], expected_sigma[0], places=5)
    test.assertAlmostEqual(sigma[1], expected_sigma[1], places=5)
    test.assertAlmostEqual(sigma[2], expected_sigma[2], places=5)

    test.assertAlmostEqual(V[0][0], expected_V[0][0], places=5)
    test.assertAlmostEqual(V[0][1], expected_V[0][1], places=5)
    test.assertAlmostEqual(V[0][2], expected_V[0][2], places=4)  # precision issue on ARM64
    test.assertAlmostEqual(V[1][0], expected_V[1][0], places=5)
    test.assertAlmostEqual(V[1][1], expected_V[1][1], places=4)  # precision issue on ARM64
    test.assertAlmostEqual(V[1][2], expected_V[1][2], places=5)
    test.assertAlmostEqual(V[2][0], expected_V[2][0], places=5)
    test.assertAlmostEqual(V[2][1], expected_V[2][1], places=5)
    test.assertAlmostEqual(V[2][2], expected_V[2][2], places=5)

    wp.launch(
        test_multiple_return_values_svd3_kernel,
        dim=1,
        inputs=(A, expected_U, expected_sigma, expected_V),
    )


@wp.struct
class Pun:
    f: wp.float16
    i: wp.int16


@wp.kernel
def test_cast():
    x = wp.int32(0x3FA00000)
    x_casted = wp.cast(x, wp.float32)
    wp.expect_eq(x_casted, 1.25)

    p = Pun()
    p.f = wp.float16(2.0)
    p.i = wp.int16(123)
    p_casted = wp.cast(p, wp.int32)
    wp.expect_eq(p_casted, 0x007B4000)


@wp.kernel
def test_reference_params_kernel(fs: wp.array[float], vs: wp.array[wp.vec3], qs: wp.array[wp.quat]):
    tid = wp.tid()

    v = wp.vec3(fs[tid], fs[tid], fs[tid])
    wp.expect_eq(v, wp.vec3(1.0, 1.0, 1.0))

    q = wp.quat(fs[tid], fs[tid], fs[tid], fs[tid])
    wp.expect_eq(q, wp.quat(1.0, 1.0, 1.0, 1.0))

    m1 = wp.mat22(fs[tid], fs[tid], fs[tid], fs[tid])
    wp.expect_eq(m1, wp.mat22(1.0, 1.0, 1.0, 1.0))

    m2 = wp.matrix_from_rows(vs[tid], vs[tid], vs[tid])
    wp.expect_eq(m2, wp.mat33(2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0))

    t = wp.transformation(p=vs[tid], q=qs[tid])
    wp.expect_eq(t, wp.transformation(2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0))

    sv = wp.spatial_vector(vs[tid], vs[tid])
    wp.expect_eq(sv, wp.spatial_vector(2.0, 3.0, 4.0, 2.0, 3.0, 4.0))


def test_reference_params(test, device):
    fs = wp.array((1.0,), dtype=float, device=device)
    vs = wp.array((wp.vec3(2.0, 3.0, 4.0),), dtype=wp.vec3, device=device)
    qs = wp.array((wp.quat(5.0, 6.0, 7.0, 8.0),), dtype=wp.quat, device=device)

    wp.launch(
        test_reference_params_kernel,
        dim=1,
        inputs=(fs, vs, qs),
        device=device,
    )


@wp.func
def side_effect_add(counter: wp.array[int], a: float, b: float) -> float:
    """Add two values and increment counter to track call count."""
    wp.atomic_add(counter, 0, 1)
    return a + b


@wp.kernel
def test_augassign_no_double_eval_kernel(
    counter: wp.array[int],
    result: wp.array[float],
):
    total = float(0.0)
    # The RHS should be evaluated exactly once per augmented assignment.
    # Before the fix, the codegen would evaluate the RHS twice for
    # augmented assignments on simple name targets (x += expr).
    total += side_effect_add(counter, 1.0, 2.0)
    total += side_effect_add(counter, 3.0, 4.0)
    total *= side_effect_add(counter, 1.0, 1.0)
    total -= side_effect_add(counter, 0.0, 0.0)
    result[0] = total


def test_augassign_no_double_eval(test, device):
    counter = wp.zeros(1, dtype=int, device=device)
    result = wp.zeros(1, dtype=float, device=device)

    wp.launch(
        test_augassign_no_double_eval_kernel,
        dim=1,
        inputs=[counter, result],
        device=device,
    )

    # 4 augmented assignments (+=, +=, *=, -=), each calling side_effect_add once = 4 calls
    test.assertEqual(counter.numpy()[0], 4, "RHS of augmented assignment was evaluated more than once")
    # (0 + 3) + 7 = 10, 10 * 2 = 20, 20 - 0 = 20
    test.assertAlmostEqual(result.numpy()[0], 20.0)


@wp.struct
class AugAssignTestStruct:
    value: float


@wp.struct
class EntryPointParams:
    value: wp.uint32


@wp.struct
class DeterministicEntryPointParams:
    values: wp.array[wp.float32]


@wp.func
def side_effect_inc_int16(counter: wp.array[int], val: wp.int16) -> wp.int16:
    wp.atomic_add(counter, 0, 1)
    return val


@wp.func
def side_effect_vec3s(counter: wp.array[int], val: wp.vec3s) -> wp.vec3s:
    wp.atomic_add(counter, 0, 1)
    return val


@wp.func
def side_effect_return_float(counter: wp.array[int], val: float) -> float:
    wp.atomic_add(counter, 0, 1)
    return val


@wp.func
def side_effect_index(counter: wp.array[int], idx: int) -> int:
    wp.atomic_add(counter, 0, 1)
    return idx


# Attribute target (s.value += expr)
@wp.kernel
def test_augassign_no_double_eval_attribute_kernel(
    counter: wp.array[int],
    result: wp.array[float],
):
    s = AugAssignTestStruct()
    s.value = 1.0
    s.value += side_effect_add(counter, 2.0, 3.0)
    result[0] = s.value


def test_augassign_no_double_eval_attribute(test, device):
    counter = wp.zeros(1, dtype=int, device=device)
    result = wp.zeros(1, dtype=float, device=device)

    wp.launch(
        test_augassign_no_double_eval_attribute_kernel,
        dim=1,
        inputs=[counter, result],
        device=device,
    )

    test.assertEqual(counter.numpy()[0], 1, "RHS of augmented assignment on attribute was evaluated more than once")
    test.assertAlmostEqual(result.numpy()[0], 6.0)


# Non-atomic subscript (arr_int16[i] += expr)
@wp.kernel
def test_augassign_no_double_eval_nonatomic_subscript_kernel(
    counter: wp.array[int],
    data: wp.array[wp.int16],
):
    i = wp.tid()
    data[i] += side_effect_inc_int16(counter, wp.int16(10))


def test_augassign_no_double_eval_nonatomic_subscript(test, device):
    counter = wp.zeros(1, dtype=int, device=device)
    data = wp.array([wp.int16(5)], dtype=wp.int16, device=device)

    wp.launch(
        test_augassign_no_double_eval_nonatomic_subscript_kernel,
        dim=1,
        inputs=[counter, data],
        device=device,
    )

    test.assertEqual(
        counter.numpy()[0], 1, "RHS of augmented assignment on non-atomic subscript was evaluated more than once"
    )
    test.assertEqual(data.numpy()[0], 15)


# Composite non-atomic subscript (arr_vec3s[i] += expr)
@wp.kernel
def test_augassign_no_double_eval_composite_nonatomic_kernel(
    counter: wp.array[int],
    data: wp.array[wp.vec3s],
):
    i = wp.tid()
    data[i] += side_effect_vec3s(counter, wp.vec3s(wp.int16(1), wp.int16(2), wp.int16(3)))


def test_augassign_no_double_eval_composite_nonatomic(test, device):
    counter = wp.zeros(1, dtype=int, device=device)
    data = wp.array([wp.vec3s(wp.int16(10), wp.int16(20), wp.int16(30))], dtype=wp.vec3s, device=device)

    wp.launch(
        test_augassign_no_double_eval_composite_nonatomic_kernel,
        dim=1,
        inputs=[counter, data],
        device=device,
    )

    test.assertEqual(
        counter.numpy()[0],
        1,
        "RHS of augmented assignment on composite non-atomic subscript was evaluated more than once",
    )
    result = data.numpy()[0]
    test.assertEqual(result[0], 11)
    test.assertEqual(result[1], 22)
    test.assertEqual(result[2], 33)


# Mul on array subscript (arr[i] *= expr)
@wp.kernel
def test_augassign_no_double_eval_mul_subscript_kernel(
    counter: wp.array[int],
    data: wp.array[float],
):
    i = wp.tid()
    data[i] *= side_effect_return_float(counter, 3.0)


def test_augassign_no_double_eval_mul_subscript(test, device):
    counter = wp.zeros(1, dtype=int, device=device)
    data = wp.array([5.0], dtype=float, device=device)

    wp.launch(
        test_augassign_no_double_eval_mul_subscript_kernel,
        dim=1,
        inputs=[counter, data],
        device=device,
    )

    test.assertEqual(
        counter.numpy()[0], 1, "RHS of augmented assignment with *= on subscript was evaluated more than once"
    )
    test.assertAlmostEqual(data.numpy()[0], 15.0)


# Pow on array subscript (arr[i] **= expr)
@wp.kernel
def test_augassign_no_double_eval_pow_subscript_kernel(
    counter: wp.array[int],
    data: wp.array[float],
):
    i = wp.tid()
    data[i] **= side_effect_return_float(counter, 2.0)


def test_augassign_no_double_eval_pow_subscript(test, device):
    counter = wp.zeros(1, dtype=int, device=device)
    data = wp.array([5.0], dtype=float, device=device)

    wp.launch(
        test_augassign_no_double_eval_pow_subscript_kernel,
        dim=1,
        inputs=[counter, data],
        device=device,
    )

    test.assertEqual(
        counter.numpy()[0], 1, "RHS of augmented assignment with **= on subscript was evaluated more than once"
    )
    test.assertAlmostEqual(data.numpy()[0], 25.0)


# Mul on vec component (v[0] *= expr)
@wp.kernel
def test_augassign_no_double_eval_mul_vec_component_kernel(
    counter: wp.array[int],
    data: wp.array[wp.vec3],
    result: wp.array[float],
):
    i = wp.tid()
    v = data[i]
    v[0] *= side_effect_return_float(counter, 2.0)
    data[i] = v
    result[0] = v[0]


def test_augassign_no_double_eval_mul_vec_component(test, device):
    counter = wp.zeros(1, dtype=int, device=device)
    data = wp.array([wp.vec3(3.0, 4.0, 5.0)], dtype=wp.vec3, device=device)
    result = wp.zeros(1, dtype=float, device=device)

    wp.launch(
        test_augassign_no_double_eval_mul_vec_component_kernel,
        dim=1,
        inputs=[counter, data, result],
        device=device,
    )

    test.assertEqual(
        counter.numpy()[0], 1, "RHS of augmented assignment with *= on vec component was evaluated more than once"
    )
    test.assertAlmostEqual(result.numpy()[0], 6.0)


# Adjoint (wp.adjoint[x] += expr)
@wp.func
def augassign_custom_scale(counter: wp.array[int], x: float, s: float) -> float:
    return x * s


@wp.func_grad(augassign_custom_scale)
def adj_augassign_custom_scale(counter: wp.array[int], x: float, s: float, adj_ret: float):
    wp.adjoint[x] += side_effect_return_float(counter, adj_ret * s)
    wp.adjoint[s] += adj_ret * x


@wp.kernel
def test_augassign_no_double_eval_adjoint_kernel(
    counter: wp.array[int],
    input_val: wp.array[float],
    scale_val: wp.array[float],
    output_val: wp.array[float],
):
    tid = wp.tid()
    output_val[tid] = augassign_custom_scale(counter, input_val[tid], scale_val[tid])


def test_augassign_no_double_eval_adjoint(test, device):
    counter = wp.zeros(1, dtype=int, device=device)
    input_val = wp.array([3.0], dtype=float, device=device, requires_grad=True)
    scale_val = wp.array([2.0], dtype=float, device=device, requires_grad=True)
    output_val = wp.zeros(1, dtype=float, device=device, requires_grad=True)

    tape = wp.Tape()
    with tape:
        wp.launch(
            test_augassign_no_double_eval_adjoint_kernel,
            dim=1,
            inputs=[counter, input_val, scale_val, output_val],
            device=device,
        )

    tape.backward(grads={output_val: wp.array([1.0], dtype=float, device=device)})

    # wp.adjoint[x] += side_effect_return_float(counter, adj_ret * s)
    # should call side_effect_return_float exactly once during backward
    test.assertEqual(counter.numpy()[0], 1, "RHS of wp.adjoint augmented assignment was evaluated more than once")
    # d(x*s)/dx = s = 2.0
    test.assertAlmostEqual(input_val.grad.numpy()[0], 2.0)


# Aggregate double-eval: data[side_effect_index(counter, i)].value += expr
@wp.kernel
def test_augassign_no_double_eval_subscript_attribute_kernel(
    counter: wp.array[int],
    data: wp.array[AugAssignTestStruct],
):
    i = wp.tid()
    data[side_effect_index(counter, i)].value += 5.0


def test_augassign_no_double_eval_subscript_attribute(test, device):
    counter = wp.zeros(1, dtype=int, device=device)
    data = wp.zeros(1, dtype=AugAssignTestStruct, device=device)
    # Initialize the struct's value field to 10.0
    data_np = data.numpy()
    data_np[0][0] = 10.0
    data = wp.array(data_np, dtype=AugAssignTestStruct, device=device)

    wp.launch(
        test_augassign_no_double_eval_subscript_attribute_kernel,
        dim=1,
        inputs=[counter, data],
        device=device,
    )

    test.assertEqual(
        counter.numpy()[0],
        1,
        "Aggregate index in augmented assignment on struct attribute was evaluated more than once",
    )
    test.assertAlmostEqual(data.numpy()[0][0], 15.0)


# Both aggregate and RHS double-eval:
# data[side_effect_index(idx_ctr, i)].value += side_effect_return_float(rhs_ctr, v)
@wp.kernel
def test_augassign_no_double_eval_both_kernel(
    idx_counter: wp.array[int],
    rhs_counter: wp.array[int],
    data: wp.array[AugAssignTestStruct],
):
    i = wp.tid()
    data[side_effect_index(idx_counter, i)].value += side_effect_return_float(rhs_counter, 5.0)


def test_augassign_no_double_eval_both(test, device):
    idx_counter = wp.zeros(1, dtype=int, device=device)
    rhs_counter = wp.zeros(1, dtype=int, device=device)
    data = wp.zeros(1, dtype=AugAssignTestStruct, device=device)
    data_np = data.numpy()
    data_np[0][0] = 10.0
    data = wp.array(data_np, dtype=AugAssignTestStruct, device=device)

    wp.launch(
        test_augassign_no_double_eval_both_kernel,
        dim=1,
        inputs=[idx_counter, rhs_counter, data],
        device=device,
    )

    test.assertEqual(idx_counter.numpy()[0], 1, "Aggregate index was evaluated more than once")
    test.assertEqual(rhs_counter.numpy()[0], 1, "RHS was evaluated more than once")
    test.assertAlmostEqual(data.numpy()[0][0], 15.0)


@wp.func
def store_index_mutate_src(scratch: wp.array[float]) -> int:
    # Side effect: overwrite scratch[0] (which the rhs reads) and return index 0.
    scratch[0] = 7.0
    return 0


@wp.kernel
def assign_rhs_before_target_index_kernel(
    dst: wp.array[float],
    scratch: wp.array[float],
):
    # Plain array store: Python evaluates the rhs (scratch[0]) before the
    # assignment target's index expression (which mutates scratch[0]), so
    # dst[0] must receive the original scratch[0].
    dst[store_index_mutate_src(scratch)] = scratch[0]


def test_assign_rhs_before_target_index(test, device):
    """Verify plain assignment evaluates RHS before target indices."""
    dst = wp.zeros(1, dtype=float, device=device)
    scratch = wp.array([3.0], dtype=float, device=device)

    wp.launch(assign_rhs_before_target_index_kernel, dim=1, inputs=[dst, scratch], device=device)

    test.assertAlmostEqual(dst.numpy()[0], 3.0, msg="rhs was read after the target index expression mutated it")
    test.assertAlmostEqual(scratch.numpy()[0], 7.0)


@wp.kernel
def array_copy_grad_kernel(dst: wp.array[float], src: wp.array[float]):
    i = wp.tid()
    dst[i] = src[i]


def test_assign_array_copy_preserves_gradient(test, device):
    """Verify array-to-array assignment preserves source gradients."""
    # A bare array-to-array store `dst[i] = src[i]` materializes the rhs
    # reference before storing. That materialization must be differentiable
    # (copy), not a non-differentiable load -- otherwise the read-side gradient
    # to src is silently dropped while the forward result stays correct.
    n = 4
    src = wp.array([1.0, 2.0, 3.0, 4.0], dtype=float, requires_grad=True, device=device)
    dst = wp.zeros(n, dtype=float, requires_grad=True, device=device)

    tape = wp.Tape()
    with tape:
        wp.launch(array_copy_grad_kernel, dim=n, inputs=[dst, src], device=device)

    dst.grad = wp.array([1.0, 1.0, 1.0, 1.0], dtype=float, device=device)
    tape.backward()

    assert_np_equal(dst.numpy(), np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    assert_np_equal(src.grad.numpy(), np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32))


@wp.func
def augassign_index_bump(state: wp.array[int]) -> int:
    # Returns the current index and bumps state[0]; the rhs reads state[0] after.
    i = state[0]
    state[0] = 1
    return i


@wp.func
def augassign_rhs_read_state(state: wp.array[int]) -> float:
    return float(state[0]) * 100.0


@wp.kernel
def augassign_slot_target_before_rhs_kernel(
    dst: wp.array[wp.mat33],
    state: wp.array[int],
):
    # The row-index expression has a side effect the RHS reads, so the
    # target/index must be evaluated before the RHS.
    dst[augassign_index_bump(state)][1] += wp.vec3(augassign_rhs_read_state(state), 0.0, 0.0)


def test_augassign_slot_target_before_rhs(test, device):
    """Verify slot augmented assignment evaluates target before RHS."""
    dst = wp.zeros(2, dtype=wp.mat33, device=device)
    state = wp.zeros(1, dtype=int, device=device)

    wp.launch(augassign_slot_target_before_rhs_kernel, dim=1, inputs=[dst, state], device=device)

    # Index first (-> row 0 of dst[0], state -> 1), then rhs reads state == 1 -> 100.
    expected = np.zeros((2, 3, 3), dtype=np.float32)
    expected[0, 1, 0] = 100.0
    assert_np_equal(dst.numpy(), expected)


def test_array_slot_augassign_uses_user_operator(test, device):
    """Preserve user operator dispatch for attribute and indexed array slots."""
    values = wp.array([wp.vec3(3.0)], dtype=wp.vec3, device=device)

    wp.launch(slot_operators.overloaded_slot_augassign, dim=1, inputs=[values, 2.0], device=device)

    np.testing.assert_array_equal(values.numpy(), np.array([[1.0, 1.0, 6.0]], dtype=np.float32))


def test_overloaded_slot_update_backward_rejected(test, device):
    """Reject overloaded slot updates that cannot preserve gradients through an overwrite."""
    for update in (
        slot_operators.overloaded_slot_add_backward,
        slot_operators.overloaded_slot_sub_backward,
        slot_operators.update_shared_component_backward,
    ):
        with test.subTest(update=update.key):
            values = wp.array([wp.vec3(3.0)], dtype=wp.vec3, requires_grad=True, device=device)
            rhs = wp.array([2.0], dtype=wp.float32, requires_grad=True, device=device)
            with test.assertRaisesRegex(
                codegen.WarpCodegenError, "Differentiable composite slot augmented assignments"
            ):
                wp.launch(update, dim=1, inputs=[values, rhs], device=device)


def test_slot_updates_ignore_nonmatching_operator_overloads(test, device):
    """Use builtin updates and adjoints when user operators have different argument types."""
    values = wp.full(1, wp.vec3d(3.0), dtype=wp.vec3d, device=device, requires_grad=True)
    rhs = wp.array([2.0], dtype=wp.float64, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(slot_operators.update_double_components_with_float_overloads, 1, [values, rhs], device=device)

    np.testing.assert_array_equal(values.numpy(), [[5.0, 5.0, 1.0]])
    tape.backward(grads={values: wp.full_like(values, wp.vec3d(1.0))})
    np.testing.assert_array_equal(values.grad.numpy(), [[1.0, 1.0, 1.0]])
    np.testing.assert_array_equal(rhs.grad.numpy(), [1.0])


@wp.func
def func_to_local_double(a: float):
    return a * 2.0


@wp.func
def func_to_local_square(a: float):
    return a * a


@wp.func
def func_to_local_halve(a: float):
    return a * 0.5


func_to_local_handlers = {"double": func_to_local_double, "square": func_to_local_square}


# Binding a @wp.func to a local and calling through it should behave like calling it directly.
@wp.kernel
def assign_function_to_local_kernel(out: wp.array[float]):
    f = func_to_local_double
    out[0] = f(3.0)


# A function reached through wp.static(...) can be bound to a local and called.
@wp.kernel
def assign_static_function_to_local_kernel(out: wp.array[float]):
    add = wp.static(func_to_local_handlers["double"])
    sq = wp.static(func_to_local_handlers["square"])
    out[0] = add(3.0)
    out[1] = sq(3.0)


# wp.grad() of a function that was first bound to a local should match wp.grad() of the function.
@wp.kernel(enable_backward=False)
def grad_of_function_bound_to_local_kernel(out: wp.array[float]):
    f = func_to_local_square
    g = wp.grad(f)
    out[0] = g(3.0)  # d/da a^2 = 2a = 6 at a = 3


def test_assign_function_to_local(test, device):
    out = wp.zeros(1, dtype=float, device=device)
    wp.launch(assign_function_to_local_kernel, dim=1, outputs=[out], device=device)
    test.assertEqual(out.numpy()[0], 6.0)


def test_assign_static_function_to_local(test, device):
    references = assign_static_function_to_local_kernel.adj.get_references()[2]
    test.assertNotIn(wp._src.context.builtin_functions["add"], references)

    out = wp.zeros(2, dtype=float, device=device)
    wp.launch(assign_static_function_to_local_kernel, dim=1, outputs=[out], device=device)
    test.assertEqual(out.numpy()[0], 6.0)
    test.assertEqual(out.numpy()[1], 9.0)


def test_grad_of_function_bound_to_local(test, device):
    out = wp.zeros(1, dtype=float, device=device)
    wp.launch(grad_of_function_bound_to_local_kernel, dim=1, outputs=[out], device=device)
    test.assertEqual(out.numpy()[0], 6.0)


# Rebinding a function-valued local to a different function has no codegen-able meaning
# (Warp has no function pointers) and should raise a clear error rather than miscompile.
def test_rebind_function_local_errors(test, device):
    @wp.kernel(module="unique")
    def rebind_function_local_kernel(out: wp.array[float]):
        f = func_to_local_double
        f = func_to_local_halve
        out[0] = f(3.0)

    with test.assertRaisesRegex(wp.WarpCodegenError, "rebinding function-valued local"):
        wp.launch(rebind_function_local_kernel, dim=1, outputs=[wp.zeros(1, dtype=float, device=device)], device=device)


# Rebinding a function-valued local to a non-function value (e.g. `f = some_func; f = 1.0`) has no
# codegen-able meaning either and should raise a clear error rather than fail on the generic type check.
def test_rebind_function_local_to_value_errors(test, device):
    @wp.kernel(module="unique")
    def rebind_function_local_to_value_kernel(out: wp.array[float]):
        f = func_to_local_double
        f = 1.0
        out[0] = f

    with test.assertRaisesRegex(wp.WarpCodegenError, "rebinding function-valued local.*non-function"):
        wp.launch(
            rebind_function_local_to_value_kernel,
            dim=1,
            outputs=[wp.zeros(1, dtype=float, device=device)],
            device=device,
        )


@wp.func
def gradwrapper_rebind_square(x: float):
    return x * x


def test_rebind_gradwrapper_local_to_value_errors(test, device):
    @wp.kernel(enable_backward=False, module="unique")
    def rebind_gradwrapper_local_to_value_kernel(out: wp.array[float]):
        g = wp.grad(gradwrapper_rebind_square)
        g = 1.0
        out[0] = g

    with test.assertRaisesRegex(wp.WarpCodegenError, "Cannot reassign local 'g'.*wp.grad"):
        wp.launch(
            rebind_gradwrapper_local_to_value_kernel,
            dim=1,
            outputs=[wp.zeros(1, dtype=float, device=device)],
            device=device,
        )


def test_rebind_gradwrapper_local_through_tuple_errors(test, device):
    @wp.kernel(enable_backward=False, module="unique")
    def rebind_gradwrapper_local_through_tuple_kernel(out: wp.array[float]):
        g = wp.grad(gradwrapper_rebind_square)
        g, x = (1.0, 2.0)
        out[0] = x

    with test.assertRaisesRegex(wp.WarpCodegenError, "Cannot reassign local 'g'.*wp.grad"):
        wp.launch(
            rebind_gradwrapper_local_through_tuple_kernel,
            dim=1,
            outputs=[wp.zeros(1, dtype=float, device=device)],
            device=device,
        )


def test_rebind_gradwrapper_local_through_augassign_errors(test, device):
    @wp.kernel(enable_backward=False, module="unique")
    def rebind_gradwrapper_local_through_augassign_kernel(out: wp.array[float]):
        g = wp.grad(gradwrapper_rebind_square)
        g += 1.0
        out[0] = 1.0

    with test.assertRaisesRegex(wp.WarpCodegenError, "Cannot reassign local 'g'.*wp.grad"):
        wp.launch(
            rebind_gradwrapper_local_through_augassign_kernel,
            dim=1,
            outputs=[wp.zeros(1, dtype=float, device=device)],
            device=device,
        )


F64_CONST = wp.constant(wp.float64(2.0 * math.pi))
I64_CONST = wp.constant(wp.int64(7))


@wp.kernel(module="test_unary_minus_on_64bit_constant_f64")
def _unary_minus_f64_kernel(values: wp.array[wp.float64], out: wp.array[wp.float64]):
    b = values[0]
    c = values[1]
    out[0] = -F64_CONST * b / (c * c)


@wp.kernel(module="test_unary_minus_on_64bit_constant_i64")
def _unary_minus_i64_kernel(values: wp.array[wp.int64], out: wp.array[wp.int64]):
    out[0] = -I64_CONST * values[0]


def test_unary_minus_on_64bit_constant(test, device):
    b, c = 3.0, 5.0
    expected_f64 = -(2.0 * math.pi) * b / (c * c)
    values_f64 = wp.array([b, c], dtype=wp.float64, device=device)
    out_f64 = wp.zeros(1, dtype=wp.float64, device=device)
    wp.launch(_unary_minus_f64_kernel, dim=1, inputs=[values_f64, out_f64], device=device)

    values_i64 = wp.array([2], dtype=wp.int64, device=device)
    out_i64 = wp.zeros(1, dtype=wp.int64, device=device)
    wp.launch(_unary_minus_i64_kernel, dim=1, inputs=[values_i64, out_i64], device=device)

    np.testing.assert_allclose(out_f64.numpy(), [expected_f64], rtol=1e-15)
    np.testing.assert_array_equal(out_i64.numpy(), [-7 * 2])


@wp.kernel(module="unique")
def _non_ascii_source_kernel(out: wp.array[int]):
    out[0] = 1  # Copied into the generated source: λ → ═


def test_non_ascii_source(test, device):
    # The generated source must be written as UTF-8 regardless of the locale encoding.
    out = wp.zeros(1, dtype=int, device=device)
    wp.launch(_non_ascii_source_kernel, dim=1, inputs=[out], device=device)
    np.testing.assert_array_equal(out.numpy(), [1])


@wp.kernel(module="unique")
def _cpp_keyword_arg_names_kernel(
    new: wp.array[float],
    this: wp.array[float],
    delete: wp.array[float],
    union: wp.array[float],
    int: wp.array[float],
    NAN: wp.array[float],
    default: float,
    INFINITY: wp.array[float],
):
    i = wp.tid()
    # Make a fallback to a single-thread block observable in the output and gradients.
    scale = default * float(wp.block_dim())
    INFINITY[i] = scale * (new[i] + 2.0 * this[i] + 3.0 * delete[i] + 4.0 * union[i] + 5.0 * int[i] + 6.0 * NAN[i])


def test_cpp_keyword_kernel_arg_names(test, device):
    """Launch and differentiate a kernel whose arguments are named after C++ keywords or macros."""
    n = 5
    scale = 0.5
    weights = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    # Exercise both CPU task loops and the cooperative CPU block path.
    for stride, block_dim in ((1, 1), (2, 1), (1, 4)):
        with test.subTest(stride=stride, block_dim=block_dim):
            rng = np.random.default_rng(42)
            bases = [
                wp.array(rng.random(n * stride, dtype=np.float32), dtype=float, device=device, requires_grad=True)
                for _ in weights
            ]
            out_base = wp.zeros(n * stride, dtype=float, device=device, requires_grad=True)
            inputs = [b[::stride] for b in bases]
            out = out_base[::stride]

            tape = wp.Tape()
            with tape:
                wp.launch(
                    _cpp_keyword_arg_names_kernel,
                    dim=n,
                    inputs=[*inputs, scale],
                    outputs=[out],
                    device=device,
                    block_dim=block_dim,
                )

            expected_scale = scale * block_dim
            expected = expected_scale * np.sum(
                [w * b.numpy()[::stride] for w, b in zip(weights, bases, strict=True)], axis=0
            )
            np.testing.assert_allclose(out.numpy(), expected, rtol=1e-6)

            out.grad.fill_(1.0)
            tape.backward()
            for w, b in zip(weights, bases, strict=True):
                expected_grad = np.zeros(n * stride, dtype=np.float32)
                expected_grad[::stride] = expected_scale * w
                np.testing.assert_allclose(b.grad.numpy(), expected_grad, rtol=1e-6)


_SCAN_SCALE = 2.0


@wp.func
def _scan_apply(f: wp.Function, x: float):
    return f(x)


@wp.func(module="unique")
def _late_identity_helper(value: int):
    return value + 100


def test_unique_kernel_declared_before_helper(test, device):
    """Give late-bound helpers distinct identities on the first launch."""

    def make_kernel(increment, output_type):
        @wp.kernel(module="unique", enable_backward=False)
        def kernel(output: output_type):
            output[0] = _late_identity_helper(1)

        @wp.func(module="unique")
        def _late_identity_helper(value: int):
            return value + increment

        return kernel

    output = wp.empty(1, dtype=int, device=device)
    for output_type in (wp.array[int], wp.array[Any]):
        with test.subTest(output_type=output_type):
            kernels = [make_kernel(increment, output_type) for increment in (10, 20)]
            with mock.patch.object(wp.config, "enable_cpu_blocks", True):
                # Lower both helpers before hashing the second variant, even on a warm cache.
                with mock.patch.object(wp.config, "cache_kernels", False):
                    for kernel, expected in zip(kernels, (11, 21), strict=True):
                        wp.launch(kernel, dim=1, outputs=[output], device=device, block_dim=32)
                        test.assertEqual(output.numpy()[0], expected)
                for kernel, expected in zip(kernels, (11, 21), strict=True):
                    wp.launch(kernel, dim=1, outputs=[output], device=device, block_dim=64)
                    test.assertEqual(output.numpy()[0], expected)


def test_unique_kernel_retries_after_late_binding(test, device):
    """An early launch can fail without caching the unresolved declaration."""

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(output: wp.array[int]):
        output[0] = _late_identity_helper(1)

    output = wp.empty(1, dtype=int, device=device)
    with test.assertRaisesRegex(KeyError, "Referencing undefined symbol: _late_identity_helper"):
        wp.launch(kernel, dim=1, outputs=[output], device=device)

    @wp.func(module="unique")
    def _late_identity_helper(value: int):
        return value + 88

    wp.launch(kernel, dim=1, outputs=[output], device=device)
    test.assertEqual(output.numpy()[0], 89)


def test_unique_kernel_late_helper_attribute(test, device):
    """An already bound helper can itself depend on a missing module attribute."""

    def make_kernel(increment):
        operations = types.ModuleType("operations")

        @wp.func(module="unique")
        def apply(value: int):
            return operations.add(value)

        @wp.kernel(module="unique", enable_backward=False)
        def kernel(output: wp.array[int]):
            output[0] = apply(1)

        @wp.func(module="unique")
        def add(value: int):
            return value + increment

        operations.add = add
        return kernel

    first, second = make_kernel(10), make_kernel(20)
    output = wp.empty(1, dtype=int, device=device)
    for kernel, expected in ((second, 21), (first, 11)):
        wp.launch(kernel, dim=1, outputs=[output], device=device)
        test.assertEqual(output.numpy()[0], expected)


def test_unique_kernel_retries_missing_attribute(test, device):
    """Retry a launch after its missing helper becomes available."""
    operations = types.SimpleNamespace()

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(output: wp.array[int]):
        output[0] = operations.abs(-1)

    output = wp.empty(1, dtype=int, device=device)
    with test.assertRaisesRegex(TypeError, "operations.abs"):
        wp.launch(kernel, dim=1, outputs=[output], device=device)

    @wp.func(module="unique")
    def operation(value: int):
        return value + 100

    operations.abs = operation
    wp.launch(kernel, dim=1, outputs=[output], device=device)
    test.assertEqual(output.numpy()[0], 99)


def test_unique_kernel_late_static_helper(test, device):
    """An empty closure cell shadows the global helper even inside wp.static()."""

    def make_kernel(increment):
        @wp.kernel(module="unique", enable_backward=False)
        def kernel(output: wp.array[int]):
            output[0] = wp.static(_late_identity_helper)(1)

        @wp.func(module="unique")
        def _late_identity_helper(value: int):
            return value + increment

        return kernel

    output = wp.empty(1, dtype=int, device=device)
    first, second = make_kernel(10), make_kernel(20)
    for kernel, expected in ((first, 11), (second, 21)):
        wp.launch(kernel, dim=1, outputs=[output], device=device)
        test.assertEqual(output.numpy()[0], expected)


def test_late_static_accessor(test, device):
    """Resolve a Python accessor's forward reference when the kernel builds."""

    def make_kernel(module, increment):
        registry = {}

        def select_helper():
            return registry["operation"]

        @wp.kernel(module=module, enable_backward=False)
        def kernel(output: wp.array[int]):
            output[0] = wp.static(select_helper())(1)

        @wp.func
        def helper(value: int):
            return value + increment

        registry["operation"] = helper
        return kernel

    output = wp.empty(1, dtype=int, device=device)
    for module in (None, "unique"):
        first, second = (make_kernel(module, increment) for increment in (10, 20))
        for kernel, expected in ((first, 11), (second, 21)):
            wp.launch(kernel, dim=1, outputs=[output], device=device)
            test.assertEqual(output.numpy()[0], expected)


def test_unique_kernel_with_unreachable_unbound_reference(test, device):
    """Allow codegen to prove an unresolved optional call is unreachable."""
    optional = types.SimpleNamespace()
    enabled = False

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(output: wp.array[int]):
        if enabled:
            output[0] = optional.operation(1)
        else:
            output[0] = 7

    output = wp.empty(1, dtype=int, device=device)
    wp.launch(kernel, dim=1, outputs=[output], device=device)
    test.assertEqual(output.numpy()[0], 7)


# A global function with the name of a kernel parameter, to check that the parameter shadows it.
_scan_apply_shadow = _scan_apply


class TestCodeGen(unittest.TestCase):
    def _codegen_cuda_source(self, kernel):
        module = kernel.module
        options = module.resolve_options(wp.config)
        hasher = wp._src.context.ModuleHasher(module._get_live_kernels(), options)
        builder = wp._src.context.ModuleBuilder(module, options=options, hasher=hasher)
        return builder.codegen("cuda")

    def _codegen_cpu_source(self, kernel):
        module = kernel.module
        options = module.resolve_options(wp.config)
        hasher = wp._src.context.ModuleHasher(module._get_live_kernels(), options)
        builder = wp._src.context.ModuleBuilder(module, options=options, hasher=hasher)
        return builder.codegen("cpu")

    def _build_cuda_meta(self, kernel):
        module = kernel.module
        options = module.resolve_options(wp.config)
        hasher = wp._src.context.ModuleHasher(module._get_live_kernels(), options)
        builder = wp._src.context.ModuleBuilder(module, options=options, hasher=hasher)
        builder.codegen("cuda")
        return builder.build_meta()

    def test_max_unroll_uses_range_trip_count(self):
        """Verify ``max_unroll`` is compared against the exact trip count of constant ``range()`` loops."""

        @wp.kernel(module="unique", module_options={"max_unroll": 4})
        def dividing_ranges():
            for _i in range(0, 8, 2):
                pass
            for _i in range(8, 0, -2):
                pass

        @wp.kernel(module="unique", module_options={"max_unroll": 4})
        def nondividing_ranges():
            for _i in range(0, 9, 2):
                pass
            for _i in range(8, -1, -2):
                pass

        @wp.kernel(module="unique", module_options={"max_unroll": 4})
        def empty_ranges():
            for _i in range(9, 0, 1):
                pass
            for _i in range(0, 9, -1):
                pass

        def count_dynamic_loops(kernel):
            self._codegen_cpu_source(kernel)
            return len([line for line in kernel.adj.blocks[0].body_forward if line.lstrip().startswith("start_for_")])

        self.assertEqual(count_dynamic_loops(dividing_ranges), 0)
        self.assertEqual(count_dynamic_loops(nondividing_ranges), 2)
        self.assertEqual(count_dynamic_loops(empty_ranges), 0)

    def test_empty_constant_loop_does_not_hide_outer_mutation(self):
        """Verify an empty constant loop does not hide a constant mutated in an enclosing dynamic loop."""

        @wp.kernel(module="unique")
        def shadowed_by_empty_loop(n: int, out: wp.array[float]):
            i = 5
            for _j in range(n):
                # the range is empty, so this loop never rebinds ``i``
                for i in range(20, 0):
                    out[0] = float(i)
                i = i + 1
            out[0] = float(i)

        with self.assertRaisesRegex(wp.WarpCodegenError, r"Error mutating a constant i inside a dynamic loop"):
            self._codegen_cpu_source(shadowed_by_empty_loop)

    def test_module_enable_backward_controls_function_adjoint_codegen(self):
        """Verify called-function adjoint codegen follows the effective ``enable_backward`` setting."""

        @wp.func
        def square(x: float):
            return x * x

        @wp.kernel(module="unique", module_options={"enable_backward": False})
        def square_kernel(x: wp.array[float], y: wp.array[float]):
            y[0] = square(x[0])

        square_kernel.module.options["enable_backward"] = True
        enabled_source = self._codegen_cpu_source(square_kernel)
        self.assertIn("wp::adj_mul", enabled_source)

        square_kernel.module.options["enable_backward"] = False
        disabled_source = self._codegen_cpu_source(square_kernel)
        self.assertNotIn("wp::adj_mul", disabled_source)

    def test_grid_stride_precedence(self):
        from warp._src.codegen import resolve_grid_stride  # noqa: PLC0415

        # resolve_grid_stride is the single build-time resolver: an explicit per-kernel choice wins,
        # otherwise the kernel inherits the resolved module/global default.
        self.assertFalse(resolve_grid_stride({}, False))
        self.assertTrue(resolve_grid_stride({}, True))
        self.assertTrue(resolve_grid_stride({"grid_stride": True}, False))
        self.assertFalse(resolve_grid_stride({"grid_stride": False}, True))

        # The effective value is resolved once at build and frozen on Kernel.grid_stride; launches read
        # it directly and never re-resolve from mutable config.
        saved_config = wp.config.default_grid_stride
        try:
            wp.config.default_grid_stride = True

            @wp.kernel(module="unique")
            def gs_unset(a: wp.array[float]):
                a[wp.tid()] = 1.0

            @wp.kernel(grid_stride=True, module="unique")
            def gs_true(a: wp.array[float]):
                a[wp.tid()] = 1.0

            @wp.kernel(grid_stride=False, module="unique")
            def gs_false(a: wp.array[float]):
                a[wp.tid()] = 1.0

            for k in (gs_unset, gs_true, gs_false):
                k.module.get_module_hash()  # build-time resolution records Kernel.grid_stride

            self.assertTrue(gs_unset.grid_stride)  # inherited the default (True) at build
            self.assertTrue(gs_true.grid_stride)  # explicit True overrides
            self.assertFalse(gs_false.grid_stride)  # explicit False overrides

            # Flipping the global default after the build does not mutate the frozen value.
            wp.config.default_grid_stride = False
            self.assertTrue(gs_unset.grid_stride)
        finally:
            wp.config.default_grid_stride = saved_config

    def _make_adjoint_with_filename(self, filename):
        source = "def kernel_fn(x: int):\n    y = x + 1\n    return y\n"
        linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
        namespace = {}
        try:
            exec(compile(source, filename, "exec"), namespace)
            adj = wp._src.codegen.Adjoint(namespace["kernel_fn"])
            adj.builder_options = {"lineinfo": True, "line_directives": True, "mode": "release"}
            return adj
        finally:
            linecache.cache.pop(filename, None)

    def test_extra_cuda_preamble_follows_warp_headers(self):
        @wp.kernel(module="unique")
        def preamble_kernel():
            return

        module = preamble_kernel.module
        module.options["extra_build_options"] = wp.ModuleBuildOptions(extra_cuda_preamble="#include <cuda_addon.h>")
        try:
            source = self._codegen_cuda_source(preamble_kernel)
        finally:
            module.options["extra_build_options"] = None

        # The preamble sits after Warp's headers, so external headers can use Warp macros,
        # and before the generated code, which may reference what the preamble declares.
        # The trailing newline is supplied by the option normalization.
        self.assertLess(source.index('#include "builtin.h"'), source.index("#include <cuda_addon.h>\n"))
        self.assertLess(source.index("#include <cuda_addon.h>\n"), source.index('extern "C" __global__'))

    def test_extra_cpu_preamble_follows_warp_headers(self):
        @wp.kernel(module="unique")
        def cpu_preamble_kernel():
            return

        module = cpu_preamble_kernel.module
        module.options["extra_build_options"] = wp.ModuleBuildOptions(extra_cpu_preamble="#include <cpu_addon.h>")
        try:
            source = self._codegen_cpu_source(cpu_preamble_kernel)
        finally:
            module.options["extra_build_options"] = None

        self.assertLess(source.index('#include "builtin.h"'), source.index("#include <cpu_addon.h>\n"))
        self.assertLess(source.index("#include <cpu_addon.h>\n"), source.index("_cpu_kernel_forward"))

    def test_extra_cuda_preamble_affects_module_hash(self):
        @wp.kernel(module="unique")
        def preamble_hash_kernel():
            return

        module = preamble_hash_kernel.module

        def get_hash(preamble):
            module.options["extra_build_options"] = wp.ModuleBuildOptions(extra_cuda_preamble=preamble)
            options = module.resolve_options(wp.config)
            hasher = wp._src.context.ModuleHasher(module._get_live_kernels(), options)
            return hasher.get_hash()

        try:
            hash_a = get_hash("#define WARP_TEST_PREAMBLE 1")
            hash_a_normalized = get_hash("#define WARP_TEST_PREAMBLE 1\n")
            hash_b = get_hash("#define WARP_TEST_PREAMBLE 2")
        finally:
            module.options["extra_build_options"] = None

        self.assertEqual(hash_a, hash_a_normalized)
        self.assertNotEqual(hash_a, hash_b)

    def test_backend_specific_include_dirs_affect_module_hash(self):
        @wp.kernel(module="unique")
        def backend_include_dirs_hash_kernel():
            return

        module = backend_include_dirs_hash_kernel.module

        def get_hash(build_options):
            module.options["extra_build_options"] = build_options
            options = module.resolve_options(wp.config)
            hasher = wp._src.context.ModuleHasher(module._get_live_kernels(), options)
            return hasher.get_hash()

        try:
            hash_default = get_hash(wp.ModuleBuildOptions())
            with tempfile.TemporaryDirectory() as tmpdir:
                hash_cuda = get_hash(wp.ModuleBuildOptions(extra_cuda_include_dirs=[tmpdir]))
                hash_cpu = get_hash(wp.ModuleBuildOptions(extra_cpu_include_dirs=[tmpdir]))
        finally:
            module.options["extra_build_options"] = None

        self.assertNotEqual(hash_default, hash_cuda)
        self.assertNotEqual(hash_default, hash_cpu)
        self.assertNotEqual(hash_cuda, hash_cpu)

    def test_module_build_options_with_kernel_module_options(self):
        @wp.kernel(
            module="unique",
            module_options={
                "extra_build_options": wp.ModuleBuildOptions(extra_cuda_preamble="#define WARP_TEST_OPTION 1")
            },
        )
        def build_options_kernel():
            return

        source = self._codegen_cuda_source(build_options_kernel)

        self.assertIn("#define WARP_TEST_OPTION 1\n", source)
        self.assertLess(source.index('#include "builtin.h"'), source.index("#define WARP_TEST_OPTION 1"))

    def test_get_arg_type_preserves_any(self):
        """Verify ``get_arg_type`` returns ``Any`` for generic parameters.

        ``Any`` marks an unspecialized generic parameter and must be returned
        as-is, both when passed directly and when carried on a ``Var``, so
        downstream signature logic can treat it as generic.
        """
        self.assertIs(codegen.get_arg_type(Any), Any)
        self.assertIs(codegen.get_arg_type(codegen.Var("coords", Any)), Any)

    def test_line_directive_escapes_filename(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            filename = os.path.join(tmpdir, 'warp_poc"\n\r\t\x00\x1f\x7fint injected_from_filename;\n//.py')
            adj = self._make_adjoint_with_filename(os.path.join(tmpdir, "warp_poc.py"))
            adj.filename = filename

            directive = adj.get_line_directive("int x;", 0)

            normalized_dir = tmpdir.replace("\\", "/")
            self.assertEqual(
                directive,
                f'#line 1 "{normalized_dir}/warp_poc\\"\\n\\r\\t\\000\\037\\177int injected_from_filename;\\n//.py"',
            )
            self.assertEqual(directive.count("\n"), 0)

    def test_line_directive_preserves_normalized_path(self):
        filename = "C:\\warp\\kernels\\example.py"
        adj = self._make_adjoint_with_filename(filename)

        directive = adj.get_line_directive("int x;", 0)

        self.assertEqual(directive, '#line 1 "C:/warp/kernels/example.py"')

    def test_line_directive_is_cached_per_file_and_line(self):
        """Verify statements of one source line share a directive string, and other lines and files get their own."""
        first = self._make_adjoint_with_filename("/warp/kernels/first.py")
        second = self._make_adjoint_with_filename("/warp/kernels/second.py")

        directive = first.get_line_directive("int x;", 0)

        self.assertEqual(directive, '#line 1 "/warp/kernels/first.py"')
        self.assertIs(first.get_line_directive("int y;", 0), directive)
        self.assertEqual(second.get_line_directive("int x;", 0), '#line 1 "/warp/kernels/second.py"')
        self.assertEqual(first.get_line_directive("int x;", 1), '#line 2 "/warp/kernels/first.py"')

    def test_extract_function_source_slow_path_when_fast_returns_none(self):
        """Verify source extraction falls back when the fast path returns ``None``.

        For an ``exec``-defined function with no line-cache entry,
        ``extract_function_source`` falls through to ``inspect.getsourcelines``
        exactly once and parses its result.
        """
        slow_source = "def generated():\n    return 42\n"

        with mock.patch.object(codegen.Adjoint, "_try_extract_function_source", return_value=None):
            with mock.patch.object(codegen.inspect, "getsourcelines", return_value=([slow_source], 123)) as get_lines:
                source, lineno, tree = codegen.Adjoint.extract_function_source(lambda: None)

        self.assertEqual(source, slow_source)  # already at column 0; dedent is a no-op
        self.assertEqual(lineno, 123)
        self.assertEqual(tree.body[0].name, "generated")
        get_lines.assert_called_once()

    def test_extract_function_source_fast_path_patterns(self):
        """Verify fast source extraction for every supported fixture pattern.

        Force a hard failure if ``inspect.getsourcelines`` is called, so each
        ``subTest`` proves the corresponding branch of the forward walk produced a
        parseable slice on its own.
        """
        fixtures = [
            patterns.plain,
            patterns.multiline_paren_return,
            patterns.with_multiline_docstring,
            patterns.with_indented_body_multiline_string,
            patterns.with_nested_def,
            patterns.trailing_body_comment,
            patterns.async_function,
            patterns.the_function_that_follows_the_comment,
            patterns.plain_with_trailing_blanks,
        ]

        for fn in fixtures:
            with self.subTest(fixture=fn.__name__):
                # Sanity: the fast extractor produces *some* slice for the fixture.
                fast = codegen.Adjoint._try_extract_function_source(fn.__code__)
                self.assertIsNotNone(fast, f"fast extractor returned None for {fn.__name__}")

                # Now run the full extraction with inspect.getsourcelines mocked to
                # raise — if it gets called, the fast path failed for this pattern.
                with mock.patch.object(
                    codegen.inspect,
                    "getsourcelines",
                    side_effect=AssertionError(f"inspect.getsourcelines must not run for {fn.__name__}"),
                ):
                    _source, lineno, tree = codegen.Adjoint.extract_function_source(fn)

                self.assertEqual(lineno, fn.__code__.co_firstlineno)
                self.assertGreaterEqual(len(tree.body), 1)
                self.assertIn(type(tree.body[0]), (ast.FunctionDef, ast.AsyncFunctionDef))
                # body[0].name == co_name follows from the proof in extract_function_source's
                # docstring; assert it as a regression check.
                self.assertEqual(tree.body[0].name, fn.__code__.co_name)

    def test_extract_function_source_unwraps_like_inspect(self):
        """Follow ``__wrapped__`` during fast source extraction.

        This makes the fast path a true substitute for ``inspect.getsourcelines``
        with ``functools.wraps``-style decorators.
        """

        def real_kernel():
            return 42

        @functools.wraps(real_kernel)
        def wrapper():
            return real_kernel()

        # Confirm the fixture actually exercises the wrap: __code__ differs but
        # __wrapped__ points back at real_kernel.
        self.assertIs(wrapper.__wrapped__, real_kernel)
        self.assertIsNot(wrapper.__code__, real_kernel.__code__)

        reference_lines, _ = inspect.getsourcelines(wrapper)
        reference_dedented = textwrap.dedent("".join(reference_lines))

        with mock.patch.object(codegen.inspect, "getsourcelines", side_effect=AssertionError("fast path should run")):
            source, lineno, tree = codegen.Adjoint.extract_function_source(wrapper)

        self.assertEqual(source, reference_dedented)
        self.assertEqual(lineno, real_kernel.__code__.co_firstlineno)
        self.assertEqual(tree.body[0].name, "real_kernel")

    def test_adjoint_recovers_from_truncated_fast_extract(self):
        """Recover when fast source extraction truncates a multiline string.

        The parse-time fallback inside :meth:`extract_function_source` uses
        ``inspect.getsourcelines``.
        """
        # Sanity: the fast path really does produce a truncated, unparsable slice
        # for this fixture (otherwise the test would silently pass without exercising
        # the fallback).
        fast = codegen.Adjoint._try_extract_function_source(contains_truncating_string.__code__)
        self.assertIsNotNone(fast)
        with self.assertRaises(SyntaxError):
            ast.parse(fast[0])

        # The full extract must transparently fall back; tree, source, and the
        # constructed Adjoint must all reflect the inspect-recovered source.
        source, _lineno, tree = codegen.Adjoint.extract_function_source(contains_truncating_string)
        self.assertEqual(tree.body[0].name, "contains_truncating_string")

        self.assertEqual(source, textwrap.dedent(inspect.getsource(contains_truncating_string)))

        adj = codegen.Adjoint(contains_truncating_string)
        self.assertEqual(adj.tree.body[0].name, "contains_truncating_string")
        self.assertEqual(adj.source, textwrap.dedent(inspect.getsource(contains_truncating_string)))

    def _load_module_level_function(self, source, name):
        """Execute ``source`` from a new temporary file and return its function ``name``.

        A module-level function is the kind whose parse is deferred: a function nested in a test
        parses when it is declared. Each call compiles a new code object, so no source shared
        with an earlier declaration is reused.
        """
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        path = os.path.join(tmpdir.name, "fixture.py")
        self.addCleanup(linecache.cache.pop, path, None)
        with open(path, "w", encoding="utf-8") as f:
            f.write(source)
        namespace = {"__file__": path, "__name__": "fixture"}
        exec(compile(source, path, "exec"), namespace)
        return namespace[name]

    def _load_truncating_function(self, body):
        """Load a module-level function whose fast source slice is truncated.

        The function has the shape of ``contains_truncating_string``. Its parse is deferred to the
        first use, where the fallback recovers the full source.
        """
        return self._load_module_level_function(f'def truncating():\n    return """\n{body}\n"""\n', "truncating")

    def test_source_settles_before_tree_is_read(self):
        """Read the source of an adjoint not parsed yet: it is the recovered source, not the truncated slice."""
        func = self._load_truncating_function("not indented past the def")
        expected = textwrap.dedent(inspect.getsource(func))

        adj = codegen.Adjoint(func)

        self.assertEqual(adj.source, expected)
        self.assertEqual(adj.fun_lineno, func.__code__.co_firstlineno)
        self.assertEqual(adj.source_lines, expected.splitlines())
        self.assertEqual(adj.tree.body[0].name, "truncating")

    def test_fallback_uses_lines_read_at_declaration(self):
        """Recover a truncated slice from the file as declared, even if the file changed before the first parse."""
        func = self._load_truncating_function("as declared")
        adj = codegen.Adjoint(func)

        # Rewrite the file with a body of another length, so the line cache sees the change.
        path = func.__code__.co_filename
        with open(path, "w", encoding="utf-8") as f:
            f.write('def truncating():\n    return """\nas edited after the declaration\n"""\n')
        linecache.checkcache(path)

        self.assertEqual(adj.tree.body[0].name, "truncating")
        self.assertIn("as declared", adj.source)
        self.assertNotIn("as edited", adj.source)

    def test_exec_function_raises_at_declaration(self):
        """Raise when declaring a function whose source can't be read, not when it is first used."""
        namespace = {"__name__": "exec_fixture", "wp": wp}
        exec(compile("def generated(x: float):\n    return x\n", "<generated>", "exec"), namespace)

        with self.assertRaisesRegex(RuntimeError, "exec"):
            wp.func(module="test_exec_function_raises_at_declaration")(namespace["generated"])

    def test_unparsable_source_raises_at_declaration(self):
        """Raise when declaring a function whose dedented source can't parse, not when it is first used."""

        # The string's second line, at column 0, leaves nothing for dedent to remove. A
        # docstring would not do: formatters reindent docstrings.
        def unparsable(x: float):
            s = """first line
second line at column 0"""
            return x

        with self.assertRaises(IndentationError):
            codegen.Adjoint(unparsable)
        with self.assertRaises(IndentationError):
            wp.func(module="test_unparsable_source_raises_at_declaration")(unparsable)

    def test_unparsable_tail_raises_at_declaration(self):
        """Raise when declaring a function whose last statement continues at column 0, past the fast slice."""

        # The fast slice stops at the line at column 0, so it dedents cleanly, but ends inside the
        # string or the call: the full function can't dedent.
        def unparsable_string(x: float):
            y = x
            """
note at column 0
"""

        def unparsable_call(x: float):
            wp.printf("""value
""")

        # The quotes inside the first string even the count of triple quotes in the slice.
        def unparsable_after_quoted_quotes(x: float):
            wp.printf('"""')
            """
note at column 0
"""

        with self.assertRaises(IndentationError):
            codegen.Adjoint(unparsable_string)
        with self.assertRaises(IndentationError):
            codegen.Adjoint(unparsable_call)
        with self.assertRaises(IndentationError):
            codegen.Adjoint(unparsable_after_quoted_quotes)
        with self.assertRaises(IndentationError):
            wp.kernel(module="test_codegen_unparsable_tail_raises_at_declaration")(unparsable_after_quoted_quotes)

    def test_lambda_raises_at_declaration(self):
        """Raise when declaring a lambda as a kernel, not when it is first launched."""
        # A lambda's source is the statement that holds it, which doesn't define a function.
        with self.assertRaises(AttributeError):
            wp.kernel(module="test_codegen_lambda_raises_at_declaration")(lambda a: None)

    def test_nested_function_parses_at_declaration(self):
        """Parse a nested function when it is declared, once for all the kernels that a factory declares from it."""

        def make_kernel(scale, module_name):
            def scale_all(a: wp.array[float]):
                i = wp.tid()
                a[i] = a[i] * scale

            return wp.kernel(module=module_name)(scale_all)

        with mock.patch.object(ast, "parse", wraps=ast.parse) as parse:
            kernel_1 = make_kernel(1.0, "test_codegen_nested_function_parses_at_declaration_1")
            self.assertEqual(parse.call_count, 1)

            kernel_2 = make_kernel(2.0, "test_codegen_nested_function_parses_at_declaration_2")
            self.assertEqual(parse.call_count, 1)

            kernel_1.module.get_module_hash()
            kernel_2.module.get_module_hash()
            self.assertEqual(parse.call_count, 1)

    def test_wrapper_retargeted_before_first_parse_keeps_declared_body(self):
        """Keep the body a kernel was declared with when its wrapper is retargeted before the first parse."""
        source = textwrap.dedent(
            """\
            import functools

            import warp as wp


            def write_one(out: wp.array[int]):
                out[0] = 1


            def write_two(out: wp.array[int]):
                out[0] = 2


            @functools.wraps(write_one)
            def operation(out: wp.array[int]):
                write_one(out)
            """
        )
        operation = self._load_module_level_function(source, "operation")
        kernel = wp.kernel(module="test_codegen_wrapper_retargeted_before_first_parse_keeps_declared_body")(operation)

        # Retarget the wrapper in place, as IPython's autoreload does when the file is edited.
        operation.__wrapped__ = operation.__globals__["write_two"]

        self.assertEqual(kernel.adj.tree.body[0].name, "write_one")
        self.assertIn("out[0] = 1", kernel.adj.source)
        self.assertNotIn("out[0] = 2", kernel.adj.source)

        out = wp.zeros(1, dtype=int, device="cpu")
        wp.launch(kernel, dim=1, inputs=[out], device="cpu")
        self.assertEqual(out.numpy()[0], 1)

    def test_assignment_before_parse_is_kept(self):
        """Keep a value assigned to an adjoint's source fields before its source is first parsed."""
        source = "def assigned(x: float):\n    return x\n"

        # A fresh function for each field, so each assignment happens before the parse.
        adj = codegen.Adjoint(self._load_module_level_function(source, "assigned"))
        adj.source = "def assigned(x: float):\n    return x + 1.0\n"
        self.assertEqual(adj.tree.body[0].name, "assigned")
        self.assertEqual(adj.source, "def assigned(x: float):\n    return x + 1.0\n")

        adj = codegen.Adjoint(self._load_module_level_function(source, "assigned"))
        adj.fun_lineno = 99
        self.assertEqual(adj.tree.body[0].name, "assigned")
        self.assertEqual(adj.fun_lineno, 99)

        adj = codegen.Adjoint(self._load_module_level_function(source, "assigned"))
        adj.source_lines = ["custom"]
        self.assertEqual(adj.tree.body[0].name, "assigned")
        self.assertEqual(adj.source_lines, ["custom"])

    def test_declaration_does_not_parse(self):
        """Parse a module-level function and kernel on the first hash, once each, however often they are declared."""
        module_name = "test_codegen_declaration_does_not_parse"
        source = textwrap.dedent(
            """\
            import warp as wp


            def double(x: float):
                return x * 2.0


            def double_all(a: wp.array[float]):
                i = wp.tid()
                a[i] = double(a[i])
            """
        )
        double_all = self._load_module_level_function(source, "double_all")

        with mock.patch.object(ast, "parse", wraps=ast.parse) as parse:
            double_all.__globals__["double"] = wp.func(module=module_name)(double_all.__globals__["double"])
            kernel = wp.kernel(module=module_name)(double_all)
            redeclared = wp.kernel(module=f"{module_name}_redeclared")(double_all)
            self.assertEqual(parse.call_count, 0)

            kernel.module.get_module_hash()
            self.assertEqual(parse.call_count, 2)

            kernel.module.mark_modified()
            kernel.module.get_module_hash()
            self.assertEqual(parse.call_count, 2)

            # A second declaration of the same function shares its parse.
            redeclared.module.get_module_hash()
            self.assertEqual(parse.call_count, 2)

    def test_dependency_scan_runs_on_first_hash(self):
        """Scan a declaration for the modules it calls on the first hash that reaches it."""
        source = textwrap.dedent(
            """\
            import warp as wp


            def add_one(x: float):
                return x + 1.0


            def add_one_twice(x: float):
                return add_one(x) * 2.0


            def apply(a: wp.array[float]):
                i = wp.tid()
                a[i] = add_one_twice(a[i])
            """
        )
        apply = self._load_module_level_function(source, "apply")
        fixture = apply.__globals__

        add_one = wp.func(module="test_codegen_dependency_scan_runs_on_first_hash_c")(fixture["add_one"])
        fixture["add_one"] = add_one
        add_one_twice = wp.func(module="test_codegen_dependency_scan_runs_on_first_hash_b")(fixture["add_one_twice"])
        fixture["add_one_twice"] = add_one_twice
        kernel = wp.kernel(module="test_codegen_dependency_scan_runs_on_first_hash_a")(apply)

        self.assertEqual(kernel.module.references, set())
        self.assertEqual(add_one_twice.module.references, set())

        kernel.module.get_module_hash()

        self.assertIn(add_one_twice.module, kernel.module.references)
        self.assertIn(add_one.module, add_one_twice.module.references)

    def test_static_still_evaluated_at_declaration(self):
        """Evaluate ``wp.static()`` when the kernel is declared, although its source is parsed later."""
        value = 1.0

        def read_static(a: wp.array[float]):
            a[0] = wp.static(value)

        kernel = wp.kernel(module="test_codegen_static_still_evaluated_at_declaration")(read_static)
        value = 2.0  # rebinds the closure's cell after the declaration

        a = wp.zeros(1, dtype=float, device="cpu")
        wp.launch(kernel, dim=1, inputs=[a], device="cpu")

        self.assertEqual(a.numpy()[0], 1.0)

    def test_generic_kernel_dependency_scanned_on_first_hash(self):
        """Scan a generic kernel for the modules it calls, although the hash covers only its overloads."""
        source = textwrap.dedent(
            """\
            from typing import Any

            import warp as wp


            def apply(a: wp.array[Any]):
                i = wp.tid()
                a[i] = a.dtype(add_one(float(a[i])))
            """
        )

        def add_one(x: float):
            return x + 1.0

        add_one = wp.func(module="test_codegen_generic_kernel_dependency_scanned_on_first_hash_b")(add_one)

        apply = self._load_module_level_function(source, "apply")
        apply.__globals__["add_one"] = add_one
        kernel = wp.kernel(module="test_codegen_generic_kernel_dependency_scanned_on_first_hash_a")(apply)
        wp.overload(kernel, [wp.array[wp.float32]])
        self.assertEqual(kernel.module.references, set())

        kernel.module.get_module_hash()

        self.assertIn(add_one.module, kernel.module.references)

    def _add_python_modules(self, *suffixes):
        """Add an empty Python module to ``sys.modules`` for each suffix, named after the test.

        Each stands for a user's file. They are removed, with their Warp modules, when the test ends.
        """
        python_modules = []
        for suffix in suffixes:
            name = f"{self._testMethodName}_{suffix}"
            python_module = types.ModuleType(name)
            python_module.__loader__ = object()
            sys.modules[name] = python_module
            self.addCleanup(sys.modules.pop, name, None)
            self.addCleanup(wp._src.context.user_modules.pop, name, None)
            python_modules.append(python_module)
        return python_modules

    @staticmethod
    def _declare_in(python_module, func, reloads=False):
        """Declare ``func`` as a Warp function of ``python_module``, as a reload of its file would if ``reloads``."""
        if reloads:
            # What Warp takes for a reload: a declaration in a module whose loader changed.
            python_module.__loader__ = object()
        func.__module__ = python_module.__name__
        return wp.func(func)

    def _declare_kernel_in(self, python_module, *statements, **names):
        """Declare a module-level kernel in ``python_module``, with ``names`` bound in its globals.

        It takes the array ``a``, and its body is ``i = wp.tid()`` followed by ``statements``.
        """
        body = "".join(f"    {statement}\n" for statement in statements)
        source = f"import warp as wp\n\n\ndef apply(a: wp.array[float]):\n    i = wp.tid()\n{body}"
        apply = self._load_module_level_function(source, "apply")
        apply.__globals__.update(names)
        apply.__module__ = python_module.__name__
        return wp.kernel(apply)

    def test_reload_keeps_module_whose_loaded_code_does_not_call_it(self):
        """Keep a module loaded on a reload when only a declaration never hashed calls into the reloaded one."""
        module_a, module_b = self._add_python_modules("a", "b")

        def add_one(x: float):
            return x + 1.0

        # ``add_one_unused`` calls into the second module, but no kernel calls it, so no hash reaches it.
        source = "def add_one_unused(x: float):\n    return add_one(x)\n"
        add_one_unused = self._load_module_level_function(source, "add_one_unused")
        add_one_unused.__globals__["add_one"] = self._declare_in(module_b, add_one)
        self._declare_in(module_a, add_one_unused)
        kernel = self._declare_kernel_in(module_a, "a[i] = 1.0")

        a = wp.zeros(1, dtype=float, device="cpu")
        wp.launch(kernel, dim=1, inputs=[a], device="cpu")
        self.assertTrue(kernel.module.execs)

        def add_two(x: float):
            return x + 2.0

        self._declare_in(module_b, add_two, reloads=True)

        # The loaded code doesn't call into the reloaded module, so it stays loaded and still runs.
        self.assertTrue(kernel.module.execs)
        b = wp.zeros(1, dtype=float, device="cpu")
        wp.launch(kernel, dim=1, inputs=[b], device="cpu")
        self.assertEqual(b.numpy()[0], 1.0)

    def test_reload_follows_bindings_at_first_hash(self):
        """Unload, on a reload, a module whose kernel calls into the reloaded one through a later binding."""
        module_a, module_b, module_c = self._add_python_modules("a", "b", "c")

        def identity(x: float):
            return x

        self._declare_in(module_c, identity)
        kernel = self._declare_kernel_in(module_a, "a[i] = helper(a[i])", helper=None)

        # Reload an unrelated module before the kernel's first hash, while its callee is unbound:
        # the kernel must not be scanned then.
        def identity_again(x: float):
            return x

        self._declare_in(module_c, identity_again, reloads=True)

        # Bound after the kernel is declared, as an import placed late to break a cycle would be.
        def add_one(x: float):
            return x + 1.0

        kernel.func.__globals__["helper"] = self._declare_in(module_b, add_one)

        a = wp.zeros(1, dtype=float, device="cpu")
        wp.launch(kernel, dim=1, inputs=[a], device="cpu")
        self.assertTrue(kernel.module.execs)

        def add_two(x: float):
            return x + 2.0

        self._declare_in(module_b, add_two, reloads=True)

        self.assertFalse(kernel.module.execs)

    def test_reload_restores_helper_missing_at_first_hash(self):
        """Build a kernel again once a reload restores the helper that its module lacked at the first hash."""
        module_a, module_b = self._add_python_modules("a", "b")

        def add_one(x: float):
            return x + 1.0

        module_b.add_one = self._declare_in(module_b, add_one)
        kernel = self._declare_kernel_in(module_a, "a[i] = helper.add_one(a[i])", helper=module_b)

        # Reload the helper's module with the function renamed.
        del module_b.add_one

        def add_uno(x: float):
            return x + 1.0

        module_b.add_uno = self._declare_in(module_b, add_uno, reloads=True)

        a = wp.zeros(1, dtype=float, device="cpu")
        with self.assertRaises(codegen.WarpCodegenAttributeError):
            wp.launch(kernel, dim=1, inputs=[a], device="cpu")

        # Reload it again with the name restored.
        def add_one_again(x: float):
            return x + 1.0

        module_b.add_one = self._declare_in(module_b, add_one_again, reloads=True)

        wp.launch(kernel, dim=1, inputs=[a], device="cpu")
        self.assertEqual(a.numpy()[0], 1.0)

    def test_dependency_scan_records_module_missing_a_local_binding(self):
        """Depend on the module that a kernel-local binding reads a function from, even while it lacks that function."""
        module_a, module_b = self._add_python_modules("a", "b")

        # The helper's module declares a function, so its Warp module exists, but not ``add_one``.
        def add_two(x: float):
            return x + 2.0

        add_two = self._declare_in(module_b, add_two)
        kernel = self._declare_kernel_in(module_a, "f = helper.add_one", "a[i] = f(a[i])", helper=module_b)
        self.assertEqual(kernel.module.references, set())

        kernel.module.get_module_hash()

        self.assertEqual(kernel.module.references, {add_two.module})
        self.assertEqual(set(add_two.module.dependents), {kernel.module})

    def test_dependency_scan_skips_module_named_on_the_way_to_a_value(self):
        """Don't depend on a module that a dotted name only passes through to reach a value."""
        module_a, module_b = self._add_python_modules("a", "b")

        # The helper's module declares a function, so its Warp module exists, and holds the value read.
        def add_two(x: float):
            return x + 2.0

        add_two = self._declare_in(module_b, add_two)
        module_b.SCALE = 2.0
        package = types.ModuleType("package")
        package.helper = module_b
        kernel = self._declare_kernel_in(module_a, "a[i] = package.helper.SCALE", package=package)

        kernel.module.get_module_hash()

        self.assertEqual(kernel.module.references, set())
        self.assertEqual(set(add_two.module.dependents), set())

    def _write_package(self, package, sources):
        """Write a package with a module per source, importable until the test ends, and return its folder's parent."""
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        os.mkdir(os.path.join(tmpdir.name, package))
        for stem, source in sources.items():
            with open(os.path.join(tmpdir.name, package, f"{stem}.py"), "w", encoding="utf-8") as f:
                f.write(textwrap.dedent(source))
            name = package if stem == "__init__" else f"{package}.{stem}"
            self.addCleanup(sys.modules.pop, name, None)
            self.addCleanup(wp._src.context.user_modules.pop, name, None)
        sys.path.insert(0, tmpdir.name)
        self.addCleanup(sys.path.remove, tmpdir.name)
        return tmpdir.name

    def test_kernel_registered_during_first_hash_is_built(self):
        """Build a kernel that a lookup made by its module's first hash registers in that module."""
        package = "test_codegen_kernel_registered_during_first_hash_is_built"
        module_name = f"{package}_shared"
        self.addCleanup(wp._src.context.user_modules.pop, module_name, None)
        # Looking up ``increment`` imports the file that also registers ``fill`` in the same module.
        self._write_package(
            package,
            {
                "__init__": """\
                    def __getattr__(name):
                        if name == "increment":
                            from .extra import increment

                            return increment
                        raise AttributeError(name)
                    """,
                "extra": f"""\
                    import warp as wp


                    @wp.func(module="{module_name}")
                    def increment(x: int):
                        return x + 1


                    @wp.kernel(module="{module_name}")
                    def fill(out: wp.array[int]):
                        out[0] = 7
                    """,
                "user": f"""\
                    import warp as wp

                    import {package}


                    @wp.kernel(module="{module_name}")
                    def apply(out: wp.array[int]):
                        out[0] = {package}.increment(0)
                    """,
            },
        )

        user = importlib.import_module(f"{package}.user")
        out = wp.zeros(1, dtype=int, device="cpu")
        wp.launch(user.apply, dim=1, inputs=[out], device="cpu")
        self.assertEqual(out.numpy()[0], 1)

        extra = importlib.import_module(f"{package}.extra")
        wp.launch(extra.fill, dim=1, inputs=[out], device="cpu")
        self.assertEqual(out.numpy()[0], 7)

    def test_function_declared_on_every_lookup_is_hashed(self):
        """Hash and run a kernel whose callee is declared anew on every lookup: the hash doesn't retry forever."""
        module_name = "test_codegen_function_declared_on_every_lookup_is_hashed"
        source = textwrap.dedent(
            f"""\
            import warp as wp


            class Operations:
                @property
                def scale(self):
                    @wp.func(module="{module_name}")
                    def scale(x: float) -> float:
                        return x * 2.0

                    return scale


            operations = Operations()


            def apply(a: wp.array[float]):
                i = wp.tid()
                a[i] = operations.scale(a[i])
            """
        )
        apply = self._load_module_level_function(source, "apply")
        kernel = wp.kernel(module=module_name)(apply)
        create_hasher = wp._src.context.ModuleHasher.__init__
        attempts = []

        def count_attempts(hasher, *args, **kwargs):
            attempts.append(None)
            if len(attempts) > 100:
                # Fail where a hash that never settles would hang.
                raise AssertionError("the module hash doesn't settle")
            return create_hasher(hasher, *args, **kwargs)

        a = wp.ones(4, dtype=float, device="cpu")
        with mock.patch.object(wp._src.context.ModuleHasher, "__init__", count_attempts):
            wp.launch(kernel, dim=4, inputs=[a], device="cpu")

        self.assertEqual(a.numpy().tolist(), [2.0, 2.0, 2.0, 2.0])

    def test_overload_declared_during_first_hash_is_hashed(self):
        """Hash an overload that a lookup declares after the first hash already folded in its function."""
        package = "test_codegen_overload_declared_during_first_hash_is_hashed"
        # Looking up ``ext`` imports the file that adds an overload to ``base.f``. The kernel's
        # first statement hashes ``base.f`` before ``helper`` looks ``ext`` up.
        self._write_package(
            package,
            {
                "__init__": """\
                    import importlib


                    def __getattr__(name):
                        if name == "ext":
                            return importlib.import_module(".ext", __name__)
                        raise AttributeError(name)
                    """,
                "base": """\
                    import warp as wp


                    @wp.func
                    def f(x: float) -> float:
                        return x + 1.0
                    """,
                "ext": """\
                    import warp as wp

                    from .base import f


                    @wp.func
                    def f(x: int) -> int:
                        return x + 10


                    @wp.func
                    def g(x: int) -> int:
                        return x * 0
                    """,
                "user": f"""\
                    import warp as wp

                    import {package}
                    from {package} import base


                    @wp.func
                    def helper(x: int) -> int:
                        return base.f(x) + {package}.ext.g(x)


                    @wp.kernel
                    def apply(a: wp.array[float], b: wp.array[int]):
                        i = wp.tid()
                        a[i] = base.f(a[i])
                        b[i] = helper(b[i])
                    """,
            },
        )

        user = importlib.import_module(f"{package}.user")
        module = user.apply.module

        first_hash = module.get_module_hash()
        module.mark_modified()
        complete_hash = module.get_module_hash()
        self.assertEqual(first_hash, complete_hash)

        a = wp.zeros(1, dtype=float, device="cpu")
        b = wp.zeros(1, dtype=int, device="cpu")
        wp.launch(user.apply, dim=1, inputs=[a, b], device="cpu")
        self.assertEqual(a.numpy()[0], 1.0)
        self.assertEqual(b.numpy()[0], 10)

    def test_first_hash_declares_no_instance_of_function_called_from_generic_function(self):
        """Hash a kernel that calls a generic function: the generic function that this one calls gets no instance.

        The kernel's call has constant arguments, so the hash can tell their types and declares
        the instance that the call resolves to. The hash covers the generic function, not that
        instance, so the call that the instance makes stays unresolved until a build. Looking
        names up before the hash must not resolve it either.
        """
        module_name = "test_codegen_first_hash_declares_no_instance_of_function_called_from_generic_function"
        source = textwrap.dedent(
            f"""\
            from typing import Any

            import warp as wp

            SHIFT = 2


            @wp.func(module="{module_name}")
            def inner(x: float, shift: Any):
                return x + float(shift)


            @wp.func(module="{module_name}")
            def outer(x: float, shift: Any):
                return inner(x, shift)


            @wp.kernel(module="{module_name}")
            def apply(a: wp.array[float]):
                i = wp.tid()
                a[i] = outer(1.0, SHIFT)
            """
        )
        apply = self._load_module_level_function(source, "apply")
        outer = apply.func.__globals__["outer"]
        inner = apply.func.__globals__["inner"]

        apply.module.get_module_hash()

        self.assertEqual(len(outer.user_overloads), 1)
        self.assertEqual(inner.user_overloads, {})

        a = wp.zeros(2, dtype=float, device="cpu")
        wp.launch(apply, dim=2, inputs=[a], device="cpu")
        self.assertEqual(a.numpy().tolist(), [3.0, 3.0])

    def _launch_while_importing(self, package, user_source, binds_late=False):
        """Launch a kernel for the first time while a thread imports a module that the kernel refers to.

        The module is ``package.sub``, which ``package`` imports on first access. Its import takes
        2 s, then declares a ``module="unique"`` kernel, which takes the code generation lock.
        ``user_source`` declares the kernel ``apply``. It runs in a child process, which is killed
        at a time limit, since a deadlock here would hold that lock for every later test. Return
        what the child printed last: the array that the kernel wrote.
        """
        root = self._write_package(
            package,
            {
                "__init__": """\
                    import importlib


                    def __getattr__(name):
                        if name == "sub":
                            return importlib.import_module(".sub", __name__)
                        raise AttributeError(name)
                    """,
                "sub": """\
                    import time

                    import warp as wp

                    time.sleep(2.0)


                    @wp.func
                    def add_one(x: float) -> float:
                        return x + 1.0


                    @wp.kernel(module="unique")
                    def fill(a: wp.array[float]):
                        a[0] = 3.0
                    """,
            },
        )
        with open(os.path.join(root, "user.py"), "w", encoding="utf-8") as f:
            f.write(user_source)
        bind = f"import user\nuser.package = importlib.import_module({package!r})\n" if binds_late else ""
        with open(os.path.join(root, "main.py"), "w", encoding="utf-8") as f:
            f.write(
                "import importlib\n"
                "import threading\n"
                "import time\n"
                "\n"
                "import warp as wp\n"
                "\n"
                "wp.config.quiet = True\n"
                "wp.init()\n"
                f"{bind}"
                f'thread = threading.Thread(target=importlib.import_module, args=("{package}.sub",), daemon=True)\n'
                "thread.start()\n"
                "time.sleep(0.5)  # the import now holds its lock\n"
                "import user\n"
                "\n"
                'a = wp.zeros(2, dtype=float, device="cpu")\n'
                'wp.launch(user.apply, dim=2, inputs=[a], device="cpu")\n'
                "thread.join()\n"
                "print(a.numpy().tolist())\n"
            )
        env = dict(os.environ)
        warp_root = os.path.dirname(os.path.dirname(os.path.abspath(wp.__file__)))
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (warp_root, env.get("PYTHONPATH"))))
        try:
            result = subprocess.run(
                [sys.executable, os.path.join(root, "main.py")],
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
                cwd=root,
                env=env,
            )
        except subprocess.TimeoutExpired:
            self.fail("the kernel's thread and the import wait for each other")
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.splitlines()[-1]

    def test_first_launch_waits_for_import_of_module_named_in_kernel(self):
        """Launch a kernel while another thread imports a module that the kernel's body refers to."""
        package = "test_codegen_first_launch_waits_for_import_of_module_named_in_kernel"
        user_source = textwrap.dedent(
            f"""\
            import {package}
            import warp as wp


            @wp.kernel
            def apply(a: wp.array[float]):
                i = wp.tid()
                a[i] = {package}.sub.add_one(a[i])
            """
        )

        printed = self._launch_while_importing(package, user_source)

        self.assertEqual(printed, "[1.0, 1.0]")

    def test_first_launch_waits_for_import_of_module_named_in_helper(self):
        """Launch a kernel while another thread imports a module that a function it calls refers to."""
        package = "test_codegen_first_launch_waits_for_import_of_module_named_in_helper"
        user_source = textwrap.dedent(
            f"""\
            import {package}
            import warp as wp


            @wp.func
            def helper(x: float) -> float:
                return {package}.sub.add_one(x)


            @wp.kernel
            def apply(a: wp.array[float]):
                i = wp.tid()
                a[i] = helper(a[i])
            """
        )

        printed = self._launch_while_importing(package, user_source)

        self.assertEqual(printed, "[1.0, 1.0]")

    def test_first_launch_waits_for_import_of_module_bound_after_declaration(self):
        """Launch a kernel while another thread imports a module that it refers to through a name bound late."""
        package = "test_codegen_first_launch_waits_for_import_of_module_bound_after_declaration"
        user_source = textwrap.dedent(
            """\
            import warp as wp

            package = None  # bound once the kernel is declared, so its declaration can't look it up


            @wp.kernel
            def apply(a: wp.array[float]):
                i = wp.tid()
                a[i] = package.sub.add_one(a[i])
            """
        )

        printed = self._launch_while_importing(package, user_source, binds_late=True)

        self.assertEqual(printed, "[1.0, 1.0]")

    def test_unique_kernel_declaration_waits_for_import_of_module_named_in_helper(self):
        """Declare a ``module="unique"`` kernel while another thread imports a module that a function it calls refers to."""
        package = "test_codegen_unique_kernel_declaration_waits_for_import_of_module_named_in_helper"
        user_source = textwrap.dedent(
            f"""\
            import {package}
            import warp as wp


            @wp.func
            def helper(x: float) -> float:
                return {package}.sub.add_one(x)


            @wp.kernel(module="unique")
            def apply(a: wp.array[float]):
                i = wp.tid()
                a[i] = helper(a[i])
            """
        )

        printed = self._launch_while_importing(package, user_source)

        self.assertEqual(printed, "[1.0, 1.0]")

    def test_extract_function_source_refreshes_stale_linecache(self):
        """Reject stale line-cache content during fast source extraction.

        Cover a file rewritten and recompiled in the same process.
        """

        def load_function(path, source):
            with open(path, "w", encoding="utf-8") as f:
                f.write(source)
            namespace = {"__file__": path, "__name__": "stale_linecache_fixture"}
            exec(compile(source, path, "exec"), namespace)
            return namespace["stale_func"]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "stale_linecache_fixture.py")
            source_a = "def stale_func():\n    return 1\n"
            source_b = "def stale_func():\n    return 22\n"

            try:
                func_a = load_function(path, source_a)
                first_source, _, _ = codegen.Adjoint.extract_function_source(func_a)
                self.assertEqual(first_source, source_a)

                func_b = load_function(path, source_b)

                source, _lineno, tree = codegen.Adjoint.extract_function_source(func_b)
                self.assertEqual(source, source_b)
                self.assertEqual(tree.body[0].name, "stale_func")
            finally:
                linecache.cache.pop(path, None)

    def test_extract_function_source_rejects_non_function_fast_slice(self):
        """Reject fast source slices that do not start at a function.

        Malformed line metadata can make a slice start inside a function while still
        parsing successfully. Recover through ``inspect.getsourcelines`` instead.
        """
        source = "def line_shifted():\n    x = 1\n"

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "line_metadata_fixture.py")
            try:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(source)
                namespace = {"__file__": path, "__name__": "line_metadata_fixture"}
                exec(compile(source, path, "exec"), namespace)

                func = namespace["line_shifted"]
                shifted_code = func.__code__.replace(co_firstlineno=func.__code__.co_firstlineno + 1)
                shifted_func = types.FunctionType(shifted_code, func.__globals__, func.__name__)

                with mock.patch.object(
                    codegen.Adjoint,
                    "_inspect_extract_function_source",
                    return_value=(source, func.__code__.co_firstlineno),
                ) as slow_extract:
                    extracted_source, lineno, tree = codegen.Adjoint.extract_function_source(shifted_func)

                self.assertEqual(extracted_source, source)
                self.assertEqual(lineno, func.__code__.co_firstlineno)
                self.assertIn(type(tree.body[0]), (ast.FunctionDef, ast.AsyncFunctionDef))
                self.assertEqual(tree.body[0].name, "line_shifted")
                slow_extract.assert_called_once_with(shifted_func)
            finally:
                linecache.cache.pop(path, None)

    def test_extract_lambda_source_parenthesized_multiline_body(self):
        body = codegen.Adjoint.extract_lambda_source(parenthesized_multiline_lambda(), only_body=True)

        self.assertIsNotNone(body)
        self.assertIn("\n", body)
        self.assertTrue(body.strip().startswith("("))
        self.assertTrue(body.strip().endswith(")"))
        self.assertIn("q[0] == 0.0", body)
        ast.parse(f"def generated(q, qd):\n    return {body}\n")

    def test_extract_lambda_source_shared_line(self):
        """Extract each lambda on a line, also after text whose byte and character columns differ."""
        _, first, second = "é", lambda x: (x or 1) and 2, lambda x: sorted(x, key=lambda y: -y)

        self.assertEqual(codegen.Adjoint.extract_lambda_source(first, only_body=True), "(x or 1) and 2")
        self.assertEqual(codegen.Adjoint.extract_lambda_source(second, only_body=True), "sorted(x, key=lambda y: -y)")
        self.assertEqual(codegen.Adjoint.extract_lambda_source(second), "lambda x: sorted(x, key=lambda y: -y)")

    def test_extract_lambda_source_equal_code_object(self):
        """Read the file again for an equal but distinct code object, as with a stale ``.pyc`` file."""
        v1 = "f = lambda x: x + 1.0\n"
        v2 = "f = lambda x: x + 42.25\n"

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "lambda_source_demo.py")

            bodies = []
            funcs = []
            for mtime, text in enumerate((v1, v2), start=1):
                with open(path, "w") as f:
                    f.write(text)
                os.utime(path, (mtime, mtime))
                ns = {}
                exec(compile(v1, path, "exec"), ns)  # same old text both times
                funcs.append(ns["f"])
                bodies.append(codegen.Adjoint.extract_lambda_source(ns["f"], only_body=True))

        self.assertEqual(funcs[0].__code__, funcs[1].__code__)
        self.assertEqual(bodies, ["x + 1.0", "x + 42.25"])

    def test_extract_lambda_source_without_positions(self):
        """Raise instead of guessing when the code object can't tell lambdas on one line apart."""

        def strip_positions(func):
            # Same effect as running Python with ``-X no_debug_ranges``.
            return types.FunctionType(func.__code__.replace(co_linetable=b""), func.__globals__, func.__name__)

        alone = lambda x: x - 1  # noqa: E731
        first, second = lambda x: x + 1, lambda x: x * 10

        self.assertEqual(codegen.Adjoint.extract_lambda_source(strip_positions(alone), only_body=True), "x - 1")
        for func in (first, second):
            with self.assertRaisesRegex(codegen.WarpCodegenError, "Could not locate the lambda function"):
                codegen.Adjoint.extract_lambda_source(strip_positions(func), only_body=True)

    def test_direct_tid_reference_scan_avoids_fallback_scans(self):
        def direct_tid_kernel(values: wp.array2d[wp.int32]):
            i, j = wp.tid()
            values[i, j] = i + j

        adj = codegen.Adjoint(direct_tid_kernel)
        fallback_error = AssertionError("direct TID calls must not use fallback scans")

        with mock.patch.object(codegen, "resolve_reference_tid_aliases", side_effect=fallback_error):
            adj.get_references()

        self.assertEqual(adj.kernel_dim, 2)

    def test_reference_scan_resolves_repeated_names_once(self):
        """Resolve names repeated in a function as often as names used once, with the same results."""

        def single_kernel(out: wp.array[wp.vec3]):
            out[0] = wp.vec3(_SCAN_SCALE)

        def repeated_kernel(out: wp.array[wp.vec3]):
            out[0] = wp.vec3(_SCAN_SCALE) + wp.vec3(_SCAN_SCALE) * wp.vec3(_SCAN_SCALE)

        def scan(func):
            adj = codegen.Adjoint(func)
            with (
                mock.patch.object(
                    codegen.Adjoint,
                    "resolve_external_reference",
                    autospec=True,
                    side_effect=codegen.Adjoint.resolve_external_reference,
                ) as names,
                mock.patch.object(
                    codegen.Adjoint,
                    "resolve_static_expression",
                    autospec=True,
                    side_effect=codegen.Adjoint.resolve_static_expression,
                ) as paths,
            ):
                references = adj.get_references()
            return names.call_count + paths.call_count, references

        self.assertEqual(scan(single_kernel), scan(repeated_kernel))

    def test_reference_scan_collects_function_arguments_of_every_call(self):
        """Collect the function arguments of every call, also of calls to the same function."""

        def apply_kernel(out: wp.array[float]):
            out[0] = _scan_apply(function_double.function_external_module_double_it, 1.0) + _scan_apply(
                function_triple.function_external_module_triple_it, 1.0
            )

        _, _, functions, _ = codegen.Adjoint(apply_kernel).get_references()

        self.assertIn(function_double.function_external_module_double_it, functions)
        self.assertIn(function_triple.function_external_module_triple_it, functions)

    def test_dependency_scan_collects_function_arguments_of_every_call(self):
        """Depend on the modules of the function arguments of every call, also of calls to the same function."""

        @wp.kernel(module="unique")
        def apply_kernel(out: wp.array[float]):
            out[0] = _scan_apply(function_double.function_external_module_double_it, 1.0) + _scan_apply(
                function_triple.function_external_module_triple_it, 1.0
            )

        references = apply_kernel.module.references
        self.assertIn(function_double.function_external_module_double_it.module, references)
        self.assertIn(function_triple.function_external_module_triple_it.module, references)

    def test_dependency_scan_resolves_functions_named_outside_calls(self):
        """Depend on the modules of functions that a kernel wraps in a handle or passes through a local."""

        @wp.kernel(module="unique")
        def handle_kernel(out: wp.array[float]):
            handle = wp.grad(function_double.function_external_module_double_it)
            apply = _scan_apply
            out[0] = handle(1.0) + apply(function_triple.function_external_module_triple_it, 1.0)

        references = handle_kernel.module.references
        self.assertIn(function_double.function_external_module_double_it.module, references)
        self.assertIn(function_triple.function_external_module_triple_it.module, references)

    def test_reference_scan_records_what_names_denote(self):
        """Record the function, handle, or type that each closure or global name denotes, but not parameters."""
        captured_handle = wp.grad(_scan_apply)
        captured_type = wp.vec3d

        def binding_kernel(out: wp.array[float], _scan_apply_shadow: float):
            a = captured_type(1.0)
            out[0] = captured_handle(function_double.function_external_module_double_it, 1.0) + float(wp.length(a))
            out[1] = _scan_apply_shadow

        bindings = codegen.Adjoint(binding_kernel).get_references()[3]

        self.assertIs(bindings["captured_handle"], captured_handle)
        self.assertIs(bindings["captured_type"], wp.vec3d)
        self.assertIs(
            bindings["function_double.function_external_module_double_it"],
            function_double.function_external_module_double_it,
        )
        # A parameter shadows the global function of the same name.
        self.assertNotIn("_scan_apply_shadow", bindings)
        # A path through the Warp namespace denotes the same object wherever it is written.
        self.assertNotIn("wp.length", bindings)

    def test_reference_scan_maps_callables_to_builtins(self):
        """Record the built-in that a call through a captured host function or Python built-in runs."""
        captured_python = max
        captured_host = wp.matrix_from_rows
        captured_ops = types.SimpleNamespace(op=max)

        def binding_kernel(out: wp.array[float]):
            m = captured_host(wp.vec2(1.0, 2.0), wp.vec2(3.0, 4.0))
            out[0] = captured_python(m[0, 0], 2.0) + captured_ops.op(m[0, 1], 2.0) + min(m[1, 0], 2.0)

        bindings = codegen.Adjoint(binding_kernel).get_references()[3]
        builtin_functions = wp._src.context.builtin_functions

        self.assertIs(bindings.get("captured_python"), builtin_functions["max"])
        self.assertIs(bindings.get("captured_host"), builtin_functions["matrix_from_rows"])
        self.assertIs(bindings.get("captured_ops.op"), builtin_functions["max"])
        # Code generation calls the built-in that the source names, whatever the name refers to.
        self.assertNotIn("min", bindings)

    def test_namespaced_tid_call_sets_kernel_dim(self):
        namespace = types.SimpleNamespace(warp=wp)

        @wp.kernel(module="unique")
        def namespaced_tid_kernel(values: wp.array2d[wp.int32]):
            i, j = namespace.warp.tid()
            values[i, j] = i + j

        source = self._codegen_cuda_source(namespaced_tid_kernel)

        self.assertEqual(namespaced_tid_kernel.adj.kernel_dim, 2)
        self.assertIn("wp::launch_bounds_t<2> dim", source)

    def test_kernel_name_preserves_warp_kernel_abi(self):
        @wp.kernel(module="unique", name="custom_kernel")
        def named_kernel(values: wp.array[float], scale: float):
            tid = wp.tid()
            values[tid] = values[tid] * scale

        source = self._codegen_cuda_source(named_kernel)
        mangled_name = named_kernel.get_mangled_name()

        self.assertEqual(named_kernel.key, "custom_kernel")
        self.assertIn(f"void {mangled_name}_cuda_kernel_forward(", source)
        self.assertIn(f"void {mangled_name}_cuda_kernel_backward(", source)
        self.assertIn("wp::launch_bounds_t<1> dim", source)
        self.assertIn("wp::array_t<wp::float32> var_values", source)
        self.assertIn("wp::float32 var_scale", source)
        self.assertNotIn(f"void {mangled_name}()", source)
        self.assertNotIn("__constant__ unsigned char params", source)

    def test_generic_unique_module_hash_includes_kernel_name(self):
        def make_kernel(name):
            @wp.kernel(module="unique", name=name)
            def generic_named_kernel(value: Any):
                _ = value

            return generic_named_kernel

        kernel_a = make_kernel("kernel_a")
        kernel_b = make_kernel("kernel_b")

        self.assertIsNot(kernel_a, kernel_b)
        self.assertNotEqual(kernel_a.module.name, kernel_b.module.name)
        self.assertEqual(kernel_a.key, "kernel_a")
        self.assertEqual(kernel_b.key, "kernel_b")

    def test_kernel_name_rejects_invalid_identifier(self):
        with self.assertRaisesRegex(ValueError, r"valid C\+\+ identifier"):

            @wp.kernel(module="unique", name="1invalid")
            def invalid_named_kernel():
                return

    def test_external_constant_params_entry_point_binds_params(self):
        @wp.kernel(
            module="unique",
            module_options={"strip_hash": True},
            name="__raygen__external_params_kernel",
            enable_backward=False,
            entry_point_abi="external_constant_params",
        )
        def external_params_kernel(params: EntryPointParams):
            value = params.value
            if value == wp.uint32(0):
                return

        source = self._codegen_cuda_source(external_params_kernel)
        name = external_params_kernel.get_mangled_name()

        self.assertEqual(name, "__raygen__external_params_kernel")
        self.assertIn(f"void {name}()", source)
        self.assertNotIn(f"{name}_cuda_kernel_forward", source)
        self.assertNotIn("wp::launch_bounds_t<1> dim", source)
        self.assertIn('extern "C" {\n__constant__ __align__(alignof(EntryPointParams_', source)
        self.assertIn("unsigned char params[sizeof(EntryPointParams_", source)
        self.assertIn("var_params = *reinterpret_cast<const EntryPointParams_", source)
        self.assertIn("*>(params);", source)
        self.assertNotIn("const_cast<unsigned char*>(params)", source)

    def test_external_constant_params_entry_point_allows_pruned_launch_index_calls(self):
        """Verify that CUDA external entry points allow statically pruned launch-index calls."""

        @wp.kernel(module="unique", enable_backward=False, entry_point_abi="external_constant_params")
        def external_params_kernel(params: EntryPointParams):
            if wp.static(False):
                _ = wp.tid_linear()
                _ = wp.tid()
            _ = params.value

        self._codegen_cuda_source(external_params_kernel)

    def test_external_constant_params_entry_point_rejects_shared_tile_storage(self):
        @wp.kernel(
            module="unique",
            module_options={"strip_hash": True},
            name="__raygen__shared_tile",
            enable_backward=False,
            entry_point_abi="external_constant_params",
        )
        def shared_tile(params: EntryPointParams):
            enabled = params.value
            tile = wp.tile_zeros(shape=32, dtype=wp.float32, storage="shared")

        with self.assertRaisesRegex(wp.WarpCodegenError, "cannot use shared-memory tiles"):
            self._codegen_cuda_source(shared_tile)

    def test_external_constant_params_entry_point_omits_backward_meta(self):
        @wp.kernel(
            module="unique",
            enable_backward=False,
            entry_point_abi="external_constant_params",
        )
        def external_params_meta_kernel(params: EntryPointParams):
            value = params.value
            if value == wp.uint32(0):
                return

        meta = self._build_cuda_meta(external_params_meta_kernel)
        forward_name = wp._src.codegen.cuda_kernel_forward_name(external_params_meta_kernel)
        backward_name = wp._src.codegen.cuda_kernel_backward_name(external_params_meta_kernel)

        self.assertIn(forward_name + "_smem_bytes", meta)
        self.assertNotIn(backward_name + "_smem_bytes", meta)

    def test_external_constant_params_entry_point_rejects_missing_params(self):
        @wp.kernel(module="unique", enable_backward=False, entry_point_abi="external_constant_params")
        def invalid_kernel():
            return

        with self.assertRaisesRegex(wp.WarpCodegenTypeError, "exactly one Warp struct argument"):
            self._codegen_cuda_source(invalid_kernel)

    def test_external_constant_params_entry_point_rejects_non_struct_params(self):
        @wp.kernel(module="unique", enable_backward=False, entry_point_abi="external_constant_params")
        def invalid_kernel(value: wp.uint32):
            _ = value

        with self.assertRaisesRegex(wp.WarpCodegenTypeError, "exactly one Warp struct argument"):
            self._codegen_cuda_source(invalid_kernel)

    def test_external_constant_params_entry_point_rejects_tid(self):
        @wp.kernel(module="unique", enable_backward=False, entry_point_abi="external_constant_params")
        def invalid_kernel(params: EntryPointParams):
            _ = wp.tid()

        with self.assertRaisesRegex(wp.WarpCodegenError, "cannot use wp.tid"):
            self._codegen_cuda_source(invalid_kernel)

    def test_external_constant_params_entry_point_rejects_tid_linear(self):
        """Verify that CUDA external entry points reject reachable ``wp.tid_linear()`` calls."""

        @wp.kernel(module="unique", enable_backward=False, entry_point_abi="external_constant_params")
        def invalid_kernel(params: EntryPointParams):
            _ = wp.tid_linear()

        with self.assertRaisesRegex(wp.WarpCodegenError, r"cannot use wp\.tid_linear\(\)"):
            self._codegen_cuda_source(invalid_kernel)

    def test_external_constant_params_entry_point_rejects_deterministic_lowering(self):
        @wp.kernel(
            module="unique",
            module_options={"deterministic": wp.DeterministicMode.RUN_TO_RUN},
            enable_backward=False,
            entry_point_abi="external_constant_params",
        )
        def invalid_kernel(params: DeterministicEntryPointParams):
            wp.atomic_add(params.values, 0, 1.0)

        with self.assertRaisesRegex(wp.WarpCodegenError, "does not support deterministic lowering"):
            self._codegen_cuda_source(invalid_kernel)

    def test_external_constant_params_entry_point_rejects_cpu_backend(self):
        @wp.kernel(module="unique", enable_backward=False, entry_point_abi="external_constant_params")
        def invalid_kernel(params: EntryPointParams):
            _ = params.value

        with self.assertRaisesRegex(wp.WarpCodegenError, "not supported by the CPU backend"):
            self._codegen_cpu_source(invalid_kernel)

    def test_external_constant_params_entry_point_rejects_zero_dim_launch(self):
        @wp.kernel(module="unique", enable_backward=False, entry_point_abi="external_constant_params")
        def external_params_kernel(params: EntryPointParams):
            value = params.value
            if value == wp.uint32(0):
                return

        cpu_device = mock.Mock(is_cpu=True)
        with mock.patch("warp._src.context.init"):
            with mock.patch.object(wp._src.context.runtime, "get_device", return_value=cpu_device):
                with self.assertRaisesRegex(RuntimeError, "cannot be launched with wp.launch"):
                    wp.launch(external_params_kernel, dim=0)

    def test_entry_point_abi_requires_forward_only(self):
        with self.assertRaisesRegex(ValueError, "requires enable_backward=False"):

            @wp.kernel(module="unique", entry_point_abi="external_constant_params")
            def invalid_kernel():
                return

    def test_entry_point_abi_rejects_unknown_value(self):
        with self.assertRaisesRegex(ValueError, "must be 'warp' or 'external_constant_params'"):

            @wp.kernel(module="unique", enable_backward=False, entry_point_abi="external")
            def invalid_kernel():
                return

    def test_replace_static_expressions_substitutes_calls_in_view(self):
        """Substitute resolvable ``wp.static`` calls into a per-adjoint view of the tree.

        Each call becomes an ``ast.Constant`` or, for a function result, an
        ``ast.Name`` in ``adj.tree``, while the shared tree keeps the calls so
        redeclarations resolve their own values from it.
        """
        _value_a = 7
        _value_b = 13

        def _kernel_with_two_statics(out: wp.array[int]):
            i = wp.tid()
            out[i] = wp.static(_value_a)
            out[i] += wp.static(_value_b)

        def find_static_calls(tree):
            return [
                node
                for node in ast.walk(tree)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "static"
            ]

        adj = codegen.Adjoint(_kernel_with_two_statics)

        # No wp.static Calls should remain in the adjoint's tree after replacement.
        self.assertEqual(find_static_calls(adj.tree), [])

        # Both constants should appear as ast.Constant nodes in the tree.
        constants = {node.value for node in ast.walk(adj.tree) if isinstance(node, ast.Constant)}
        self.assertIn(_value_a, constants)
        self.assertIn(_value_b, constants)

        # The shared pristine tree is untouched and still holds the calls.
        shared = codegen._shared_source_for_code(_kernel_with_two_statics.__code__)
        self.assertIsNot(adj.tree, shared.tree)
        self.assertEqual(len(find_static_calls(shared.tree)), 2)

        # Only the paths to replaced calls are copied; untouched statements are aliased.
        self.assertIs(adj.tree.body[0].body[0], shared.tree.body[0].body[0])  # i = wp.tid()
        self.assertIsNot(adj.tree.body[0].body[1], shared.tree.body[0].body[1])

        # The view no longer matches the shared tree's derived caches.
        self.assertIsNone(adj._shared_source)
        self.assertIsNot(adj.syntax(), shared.syntax)

    def test_substitute_nodes_one_frame_per_level(self):
        """Copy a deep path to a replacement with one stack frame per tree level."""
        depth = 2000
        leaf = ast.Name("x", ast.Load())
        root = leaf
        ancestors = set()
        for _ in range(depth):
            root = ast.Call(func=ast.Name("f", ast.Load()), args=[root], keywords=[])
            ancestors.add(root)

        stack_depth = 0
        frame = sys._getframe()
        while frame is not None:
            stack_depth += 1
            frame = frame.f_back
        limit = sys.getrecursionlimit()
        sys.setrecursionlimit(stack_depth + depth + 100)
        try:
            view = codegen._substitute_nodes(root, {leaf: ast.Constant(1)}, ancestors)
        finally:
            sys.setrecursionlimit(limit)

        original = root
        for _ in range(depth):
            self.assertIsNot(view, original)
            view, original = view.args[0], original.args[0]
        self.assertEqual(view.value, 1)
        self.assertIs(original, leaf)

    def test_replace_static_expressions_defers_loop_var_reference(self):
        """Defer ``wp.static`` calls that reference a loop variable.

        Set ``has_unresolved_static_expressions`` and leave the call in the abstract
        syntax tree for code-generation-time resolution. This pins loop-variable
        tracking in ``visit_For`` and ``visit_Call``.
        """

        def _kernel_with_loop_var_static(out: wp.array[int]):
            for i in range(10):
                out[i] = wp.static(i + 1)

        adj = codegen.Adjoint(_kernel_with_loop_var_static)

        self.assertTrue(adj.has_unresolved_static_expressions)
        # wp.static(i + 1) should still be a Call in the AST (not eagerly replaced).
        remaining_static_calls = [
            node
            for node in ast.walk(adj.tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "static"
        ]
        self.assertEqual(len(remaining_static_calls), 1)

    def test_shared_source_across_redeclarations(self):
        """Share extracted syntax across redeclarations of one code object.

        Keep resolution per-adjoint so closure values are not shared.
        """

        def make(v):
            @wp.kernel(module="unique")
            def k(a: wp.array[wp.float32]):
                tid = wp.tid()
                a[tid] = v * 2.0

            return k

        k1, k2 = make(1.0), make(2.0)
        self.assertIsNotNone(k1.adj._shared_source)
        self.assertIs(k1.adj._shared_source, k2.adj._shared_source)
        self.assertIs(k1.adj.tree, k2.adj.tree)
        self.assertIs(k1.adj.syntax(), k2.adj.syntax())
        self.assertNotEqual(k1.module.name, k2.module.name)
        self.assertIs(make(1.0), k1)

    def test_rebind_observed_through_shared_source(self):
        """Observe rebound module globals when reusing cached syntax.

        Include the rebound value in the next redeclaration's references and hash.
        """
        module = sys.modules[__name__]
        module.SHARED_SOURCE_REBOUND = wp.constant(10.0)
        self.addCleanup(delattr, module, "SHARED_SOURCE_REBOUND")

        def make():
            @wp.kernel(module="unique")
            def k(a: wp.array[wp.float32]):
                tid = wp.tid()
                a[tid] = SHARED_SOURCE_REBOUND

            return k

        k1 = make()
        self.assertEqual(k1.adj.get_references()[0]["SHARED_SOURCE_REBOUND"], 10.0)
        module.SHARED_SOURCE_REBOUND = wp.constant(20.0)
        k2 = make()
        self.assertIsNot(k2, k1)
        self.assertEqual(k2.adj.get_references()[0]["SHARED_SOURCE_REBOUND"], 20.0)
        self.assertNotEqual(k1.module.name, k2.module.name)

    def test_recompiled_equal_code_object_reextracts(self):
        """Re-extract source for an equal but distinct code object.

        An old source string compiled again after the file changes, as with a stale
        ``.pyc`` file, can compare equal to the cached code object. It must miss the
        identity-based cache and extract the current file contents.
        """
        v1 = "import warp as wp\n\ndef kf(a: wp.array[wp.float32]):\n    tid = wp.tid()\n    a[tid] = 1.0\n"
        v2 = v1.replace("1.0", "42.25")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "shared_source_demo.py")

            def make_func(text):
                ns = {}
                exec(compile(text, path, "exec"), ns)
                return ns["kf"]

            with open(path, "w") as f:
                f.write(v1)
            os.utime(path, (1, 1))
            f_a = make_func(v1)
            k_a = wp.kernel(f_a, module="unique")
            self.assertIn("1.0", k_a.adj.source)

            with open(path, "w") as f:
                f.write(v2)
            os.utime(path, (2, 2))
            f_b = make_func(v1)  # same old text: equal code object, new identity

            self.assertEqual(f_a.__code__, f_b.__code__)
            self.assertIsNot(f_a.__code__, f_b.__code__)

            k_b = wp.kernel(f_b, module="unique")
            self.assertIn("42.25", k_b.adj.source)
            self.assertNotEqual(k_a.module.name, k_b.module.name)

    def test_shared_source_lookup_requires_identity(self):
        """Reject cached source records belonging to another code object."""
        code_1 = compile("def g1():\n    return 1\n", "g.py", "exec").co_consts[0]
        code_2 = compile("def g2():\n    return 2\n", "g.py", "exec").co_consts[0]
        entry = codegen._SharedFunctionSource("src", 0, None)
        codegen._shared_function_sources[id(code_2)] = (weakref.ref(code_1), entry)
        try:
            self.assertIsNone(codegen._shared_source_for_code(code_2))
        finally:
            del codegen._shared_function_sources[id(code_2)]

    @unittest.skipUnless(sys.implementation.name == "cpython", "relies on CPython reference-cycle collection")
    def test_shared_source_evicted_on_code_object_death(self):
        def make_dead_entry():
            code = compile("def g3():\n    return 3\n", "g.py", "exec").co_consts[0]
            codegen._store_shared_source(code, codegen._SharedFunctionSource("src", 0, None))
            cycle = [code]
            cycle.append(cycle)
            return id(code)

        dead_id = make_dead_entry()
        gc.collect()
        self.assertNotIn(dead_id, codegen._shared_function_sources)

    def test_overload_matching_positional_arguments(self):
        """Accept and reject positional argument types for every builtin overload as Python's call binding does."""

        def outcome(func, arg_types, allow_erasure):
            try:
                return codegen.func_match_args(func, arg_types, {}, allow_erasure=allow_erasure)
            except Exception as e:
                return type(e), str(e)

        overloads = [
            f for func in wp._src.context.builtin_functions.values() for f in getattr(func, "overloads", (func,))
        ]
        for i, func in enumerate(overloads):
            own = tuple(func.input_types.values())
            other = tuple(overloads[i - 1].input_types.values())
            for arg_types in {*(own[:n] for n in range(len(own) + 1)), (*own, float), other}:
                for allow_erasure in (False, True):
                    with self.subTest(func=func.key, arg_types=arg_types, allow_erasure=allow_erasure):
                        # a list takes the Signature.bind() path
                        self.assertEqual(
                            outcome(func, arg_types, allow_erasure), outcome(func, list(arg_types), allow_erasure)
                        )

    def test_overload_matching_rejects_argument_given_twice(self):
        """Reject a call that passes the same parameter positionally and by keyword."""

        @wp.func
        def plain(a: float):
            return a

        self.assertTrue(codegen.func_match_args(plain, (float,), {}))
        self.assertFalse(codegen.func_match_args(plain, (float,), {"a": float}))

    def test_overload_matching_follows_replaced_signature(self):
        """Match against a function's signature after it has been replaced, not the one matched first."""

        @wp.func
        def plain(a: float):
            return a

        self.assertTrue(codegen.func_match_args(plain, (float,), {}))
        plain = copy.copy(plain)
        plain.signature = inspect.Signature([inspect.Parameter("a", inspect.Parameter.KEYWORD_ONLY, annotation=float)])
        self.assertFalse(codegen.func_match_args(plain, (float,), {}))


devices = get_test_devices()

add_kernel_test(TestCodeGen, name="test_expect", kernel=test_expect, dim=1, devices=devices)
add_kernel_test(TestCodeGen, name="test_inplace", kernel=test_inplace, dim=1, devices=devices)
add_kernel_test(TestCodeGen, name="test_rename", kernel=test_rename, dim=1, devices=devices)
add_kernel_test(TestCodeGen, name="test_constant", kernel=test_constant, inputs=[1.0], dim=1, devices=devices)
add_kernel_test(
    TestCodeGen, name="test_dynamic_for_rename", kernel=test_dynamic_for_rename, inputs=[10], dim=1, devices=devices
)
add_kernel_test(
    TestCodeGen, name="test_dynamic_for_inplace", kernel=test_dynamic_for_inplace, inputs=[10], dim=1, devices=devices
)
add_kernel_test(TestCodeGen, name="test_reassign", kernel=test_reassign, dim=1, devices=devices)
add_kernel_test(
    TestCodeGen, name="test_dynamic_reassign", kernel=test_dynamic_reassign, inputs=[2], dim=1, devices=devices
)

add_kernel_test(
    TestCodeGen,
    name="test_range_dynamic_forward",
    kernel=test_range_dynamic,
    dim=1,
    inputs=[0, 4, 1],
    expect=[0, 1, 2, 3],
    devices=devices,
)
add_kernel_test(
    TestCodeGen,
    name="test_range_dynamic_reverse",
    kernel=test_range_dynamic,
    dim=1,
    inputs=[4, 0, -1],
    expect=[4, 3, 2, 1],
    devices=devices,
)
add_kernel_test(
    TestCodeGen,
    name="test_range_dynamic_forward_step",
    kernel=test_range_dynamic,
    dim=1,
    inputs=[0, 8, 2],
    expect=[0, 2, 4, 6],
    devices=devices,
)
add_kernel_test(
    TestCodeGen,
    name="test_range_dynamic_reverse_step",
    kernel=test_range_dynamic,
    dim=1,
    inputs=[8, 0, -2],
    expect=[8, 6, 4, 2],
    devices=devices,
)

add_kernel_test(
    TestCodeGen, name="test_range_static_sum", kernel=test_range_static_sum, dim=1, expect=[10, 10, 10], devices=devices
)
add_kernel_test(
    TestCodeGen,
    name="test_range_dynamic_sum",
    kernel=test_range_dynamic_sum,
    dim=1,
    inputs=[0, 10, 2],
    expect=[10, 10, 10, 10],
    devices=devices,
)
add_kernel_test(
    TestCodeGen,
    name="test_range_dynamic_sum_zero",
    kernel=test_range_dynamic_sum,
    dim=1,
    inputs=[0, 0, 1],
    expect=[0, 0, 0, 0],
    devices=devices,
)
add_kernel_test(TestCodeGen, name="test_range_constant", kernel=test_range_constant, dim=1, devices=devices)
add_kernel_test(TestCodeGen, name="test_range_constant_empty", kernel=test_range_constant_empty, dim=1, devices=devices)
add_kernel_test(
    TestCodeGen,
    name="test_range_constant_dynamic_nested",
    kernel=test_range_constant_dynamic_nested,
    dim=1,
    inputs=[10],
    devices=devices,
)
add_kernel_test(
    TestCodeGen, name="test_range_dynamic_nested", kernel=test_range_dynamic_nested, dim=1, inputs=[4], devices=devices
)
add_kernel_test(TestCodeGen, name="test_range_expression", kernel=test_range_expression, dim=1, devices=devices)

add_kernel_test(TestCodeGen, name="test_while_zero", kernel=test_while, dim=1, inputs=[0], devices=devices)
add_kernel_test(TestCodeGen, name="test_while_positive", kernel=test_while, dim=1, inputs=[16], devices=devices)
add_kernel_test(TestCodeGen, name="test_pass", kernel=test_pass, dim=1, inputs=[16], devices=devices)

add_kernel_test(TestCodeGen, name="test_break", kernel=test_break, dim=1, inputs=[10], devices=devices)
add_kernel_test(TestCodeGen, name="test_break_early", kernel=test_break_early, dim=1, inputs=[10], devices=devices)
add_kernel_test(TestCodeGen, name="test_break_unroll", kernel=test_break_unroll, dim=1, devices=devices)
add_kernel_test(TestCodeGen, name="test_break_while", kernel=test_break_while, dim=1, devices=devices)
add_kernel_test(TestCodeGen, name="test_break_while_true", kernel=test_break_while_true, dim=1, devices=devices)
add_kernel_test(
    TestCodeGen, name="test_break_while_true_nested", kernel=test_break_while_true_nested, dim=1, devices=devices
)
add_kernel_test(
    TestCodeGen, name="test_break_multiple", kernel=test_break_multiple, dim=1, inputs=[10], devices=devices
)
add_kernel_test(TestCodeGen, name="test_continue", kernel=test_continue, dim=1, inputs=[10], devices=devices)
add_kernel_test(TestCodeGen, name="test_continue_unroll", kernel=test_continue_unroll, dim=1, devices=devices)

add_function_test(TestCodeGen, func=test_unresolved_func, name="test_unresolved_func", devices=devices)
add_function_test(TestCodeGen, func=test_unresolved_symbol, name="test_unresolved_symbol", devices=devices)
add_function_test(TestCodeGen, func=test_invalid_namespace_path, name="test_invalid_namespace_path", devices=devices)
add_function_test(TestCodeGen, func=test_error_global_var, name="test_error_global_var", devices=devices)
add_function_test(
    TestCodeGen, func=test_error_collection_construct, name="test_error_collection_construct", devices=devices
)
add_function_test(
    TestCodeGen, func=test_error_unmatched_arguments, name="test_error_unmatched_arguments", devices=devices
)
add_function_test(
    TestCodeGen,
    func=test_error_kernel_return_value,
    name="test_error_kernel_return_value",
    devices=devices,
)
add_function_test(
    TestCodeGen,
    func=test_error_kernel_return_alias_unique_module_reuse,
    name="test_error_kernel_return_alias_unique_module_reuse",
    devices=devices,
)
add_function_test(
    TestCodeGen,
    func=test_error_generic_kernel_return_alias_unique_module_reuse,
    name="test_error_generic_kernel_return_alias_unique_module_reuse",
    devices=devices,
)
add_function_test(
    TestCodeGen,
    func=test_error_mutating_constant_in_dynamic_loop,
    name="test_error_mutating_constant_in_dynamic_loop",
    devices=devices,
)
add_function_test(
    TestCodeGen,
    func=test_for_iter_reused_in_dynamic_loop,
    name="test_for_iter_reused_in_dynamic_loop",
    devices=devices,
)
add_function_test(
    TestCodeGen,
    func=test_for_iter_mutated_reuse_in_dynamic_loop,
    name="test_for_iter_mutated_reuse_in_dynamic_loop",
    devices=devices,
)
add_function_test(
    TestCodeGen,
    func=test_error_return_annotation_mismatch,
    name="test_error_return_annotation_mismatch",
    devices=devices,
)
add_kernel_test(TestCodeGen, name="test_call_syntax", kernel=test_call_syntax, dim=1, devices=devices)
add_kernel_test(TestCodeGen, name="test_shadow_builtin", kernel=test_shadow_builtin, dim=1, devices=devices)
add_kernel_test(TestCodeGen, name="test_while_condition_eval", kernel=test_while_condition_eval, dim=1, devices=devices)
add_function_test(TestCodeGen, "test_codegen_return_in_kernel", test_codegen_return_in_kernel, devices=devices)
add_function_test(
    TestCodeGen, "test_ifexp_only_executes_one_branch", test_ifexp_only_executes_one_branch, devices=devices
)
add_function_test(
    TestCodeGen,
    func=test_multiple_return_values,
    name="test_multiple_return_values",
    devices=devices,
)
add_kernel_test(TestCodeGen, name="test_cast", kernel=test_cast, dim=1, devices=devices)
add_function_test(TestCodeGen, "test_reference_params", test_reference_params, devices=devices)
add_function_test(TestCodeGen, "test_augassign_no_double_eval", test_augassign_no_double_eval, devices=devices)
add_function_test(
    TestCodeGen, "test_augassign_no_double_eval_attribute", test_augassign_no_double_eval_attribute, devices=devices
)
add_function_test(
    TestCodeGen,
    "test_augassign_no_double_eval_nonatomic_subscript",
    test_augassign_no_double_eval_nonatomic_subscript,
    devices=devices,
)
add_function_test(
    TestCodeGen,
    "test_augassign_no_double_eval_composite_nonatomic",
    test_augassign_no_double_eval_composite_nonatomic,
    devices=devices,
)
add_function_test(
    TestCodeGen,
    "test_augassign_no_double_eval_mul_subscript",
    test_augassign_no_double_eval_mul_subscript,
    devices=devices,
)
add_function_test(
    TestCodeGen,
    "test_augassign_no_double_eval_pow_subscript",
    test_augassign_no_double_eval_pow_subscript,
    devices=devices,
)
add_function_test(
    TestCodeGen,
    "test_augassign_no_double_eval_mul_vec_component",
    test_augassign_no_double_eval_mul_vec_component,
    devices=devices,
)
add_function_test(
    TestCodeGen, "test_augassign_no_double_eval_adjoint", test_augassign_no_double_eval_adjoint, devices=devices
)
add_function_test(
    TestCodeGen,
    "test_augassign_no_double_eval_subscript_attribute",
    test_augassign_no_double_eval_subscript_attribute,
    devices=devices,
)
add_function_test(
    TestCodeGen,
    "test_augassign_no_double_eval_both",
    test_augassign_no_double_eval_both,
    devices=devices,
)
add_function_test(
    TestCodeGen,
    "test_assign_rhs_before_target_index",
    test_assign_rhs_before_target_index,
    devices=devices,
)
add_function_test(
    TestCodeGen,
    "test_assign_array_copy_preserves_gradient",
    test_assign_array_copy_preserves_gradient,
    devices=devices,
)
add_function_test(
    TestCodeGen,
    "test_augassign_slot_target_before_rhs",
    test_augassign_slot_target_before_rhs,
    devices=devices,
)
add_function_test(
    TestCodeGen,
    "test_array_slot_augassign_uses_user_operator",
    test_array_slot_augassign_uses_user_operator,
    devices=devices,
)
add_function_test(
    TestCodeGen,
    "test_overloaded_slot_update_backward_rejected",
    test_overloaded_slot_update_backward_rejected,
    devices=devices,
)
add_function_test(
    TestCodeGen,
    "test_slot_updates_ignore_nonmatching_operator_overloads",
    test_slot_updates_ignore_nonmatching_operator_overloads,
    devices=devices,
)
add_function_test(TestCodeGen, "test_assign_function_to_local", test_assign_function_to_local, devices=devices)
add_function_test(
    TestCodeGen, "test_assign_static_function_to_local", test_assign_static_function_to_local, devices=devices
)
add_function_test(
    TestCodeGen, "test_grad_of_function_bound_to_local", test_grad_of_function_bound_to_local, devices=devices
)
add_function_test(TestCodeGen, "test_rebind_function_local_errors", test_rebind_function_local_errors, devices=devices)
add_function_test(
    TestCodeGen,
    "test_rebind_function_local_to_value_errors",
    test_rebind_function_local_to_value_errors,
    devices=devices,
)
add_function_test(
    TestCodeGen,
    "test_rebind_gradwrapper_local_to_value_errors",
    test_rebind_gradwrapper_local_to_value_errors,
    devices=devices,
)
add_function_test(
    TestCodeGen,
    "test_rebind_gradwrapper_local_through_tuple_errors",
    test_rebind_gradwrapper_local_through_tuple_errors,
    devices=devices,
)
add_function_test(
    TestCodeGen,
    "test_rebind_gradwrapper_local_through_augassign_errors",
    test_rebind_gradwrapper_local_through_augassign_errors,
    devices=devices,
)
add_function_test(
    TestCodeGen,
    "test_unary_minus_on_64bit_constant",
    test_unary_minus_on_64bit_constant,
    devices=devices,
)
add_function_test(TestCodeGen, "test_non_ascii_source", test_non_ascii_source, devices=devices)
add_function_test(
    TestCodeGen,
    "test_cpp_keyword_kernel_arg_names",
    test_cpp_keyword_kernel_arg_names,
    devices=devices,
    enable_cpu_blocks=True,
)


add_function_test(
    TestCodeGen,
    "test_unique_kernel_declared_before_helper",
    test_unique_kernel_declared_before_helper,
    devices=devices,
)
add_function_test(
    TestCodeGen,
    "test_unique_kernel_retries_after_late_binding",
    test_unique_kernel_retries_after_late_binding,
    devices=devices,
)
add_function_test(
    TestCodeGen,
    "test_unique_kernel_late_helper_attribute",
    test_unique_kernel_late_helper_attribute,
    devices=devices,
)
add_function_test(
    TestCodeGen,
    "test_unique_kernel_retries_missing_attribute",
    test_unique_kernel_retries_missing_attribute,
    devices=devices,
)
add_function_test(
    TestCodeGen, "test_unique_kernel_late_static_helper", test_unique_kernel_late_static_helper, devices=devices
)
add_function_test(TestCodeGen, "test_late_static_accessor", test_late_static_accessor, devices=devices)
add_function_test(
    TestCodeGen,
    "test_unique_kernel_with_unreachable_unbound_reference",
    test_unique_kernel_with_unreachable_unbound_reference,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
