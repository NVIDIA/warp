# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import gc
import io
import itertools
import os
import subprocess
import sys
import tempfile
import unittest
import weakref
from collections.abc import Mapping
from importlib import util
from typing import Any
from unittest import mock

import warp as wp
from warp._src.context import ModuleBuilder, ModuleHasher
from warp.tests.unittest_utils import *

FUNC_OVERLOAD_1 = """# -*- coding: utf-8 -*-
import warp as wp

@wp.func
def fn():
    wp.print(17)

@wp.func
def fn(value: int):
    wp.print(value)

@wp.kernel
def k():
    print(fn())
    print(fn(99))
"""

# should be same hash as FUNC_OVERLOAD_1
FUNC_OVERLOAD_2 = """# -*- coding: utf-8 -*-
import warp as wp

@wp.func
def fn():
    wp.print(17)

@wp.func
def fn(value: int):
    wp.print(value)

@wp.kernel
def k():
    print(fn())
    print(fn(99))
"""

# should be different hash than FUNC_OVERLOAD_1 (first overload is different)
FUNC_OVERLOAD_3 = """# -*- coding: utf-8 -*-
import warp as wp

@wp.func
def fn():
    wp.print(42)

@wp.func
def fn(value: int):
    wp.print(value)

@wp.kernel
def k():
    print(fn())
    print(fn(99))
"""

# should be different hash than FUNC_OVERLOAD_1 (second overload is different)
FUNC_OVERLOAD_4 = """# -*- coding: utf-8 -*-
import warp as wp

@wp.func
def fn():
    wp.print(17)

@wp.func
def fn(value: int):
    wp.print(value + 1)

@wp.kernel
def k():
    print(fn())
    print(fn(99))
"""

FUNC_GENERIC_1 = """# -*- coding: utf-8 -*-
import warp as wp

from typing import Any

@wp.func
def generic_fn(x: Any):
    return x * x

@wp.func
def generic_fn(x: Any, y: Any):
    return x * y

@wp.kernel
def k():
    print(generic_fn(17))
    print(generic_fn(17, 42))
"""

# should be same hash as FUNC_GENERIC_1
FUNC_GENERIC_2 = """# -*- coding: utf-8 -*-
import warp as wp

from typing import Any

@wp.func
def generic_fn(x: Any):
    return x * x

@wp.func
def generic_fn(x: Any, y: Any):
    return x * y

@wp.kernel
def k():
    print(generic_fn(17))
    print(generic_fn(17, 42))
"""

# should be different hash than FUNC_GENERIC_1 (first overload is different)
FUNC_GENERIC_3 = """# -*- coding: utf-8 -*-
import warp as wp

from typing import Any

@wp.func
def generic_fn(x: Any):
    return x + x

@wp.func
def generic_fn(x: Any, y: Any):
    return x * y

@wp.kernel
def k():
    print(generic_fn(17))
    print(generic_fn(17, 42))
"""

# should be different hash than FUNC_GENERIC_1 (second overload is different)
FUNC_GENERIC_4 = """# -*- coding: utf-8 -*-
import warp as wp

from typing import Any

@wp.func
def generic_fn(x: Any):
    return x * x

@wp.func
def generic_fn(x: Any, y: Any):
    return x + y

@wp.kernel
def k():
    print(generic_fn(17))
    print(generic_fn(17, 42))
"""


def load_code_as_module(code, name):
    file, file_path = tempfile.mkstemp(suffix=".py")

    try:
        with os.fdopen(file, "w") as f:
            f.write(code)

        spec = util.spec_from_file_location(name, file_path)
        module = util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        os.remove(file_path)

    return wp.get_module(module.__name__)


def test_function_overload_hashing(test, device):
    """Verify that identical overloads share a hash and changed overloads do not."""
    m1 = load_code_as_module(FUNC_OVERLOAD_1, "func_overload_1")
    m2 = load_code_as_module(FUNC_OVERLOAD_2, "func_overload_2")
    m3 = load_code_as_module(FUNC_OVERLOAD_3, "func_overload_3")
    m4 = load_code_as_module(FUNC_OVERLOAD_4, "func_overload_4")

    hash1 = m1.hash_module()
    hash2 = m2.hash_module()
    hash3 = m3.hash_module()
    hash4 = m4.hash_module()

    test.assertEqual(hash2, hash1)
    test.assertNotEqual(hash3, hash1)
    test.assertNotEqual(hash4, hash1)


def test_function_generic_overload_hashing(test, device):
    """Verify that generic overload bodies contribute to the module hash."""
    m1 = load_code_as_module(FUNC_GENERIC_1, "func_generic_1")
    m2 = load_code_as_module(FUNC_GENERIC_2, "func_generic_2")
    m3 = load_code_as_module(FUNC_GENERIC_3, "func_generic_3")
    m4 = load_code_as_module(FUNC_GENERIC_4, "func_generic_4")

    hash1 = m1.hash_module()
    hash2 = m2.hash_module()
    hash3 = m3.hash_module()
    hash4 = m4.hash_module()

    test.assertEqual(hash2, hash1)
    test.assertNotEqual(hash3, hash1)
    test.assertNotEqual(hash4, hash1)


SIMPLE_MODULE = """# -*- coding: utf-8 -*-
import warp as wp

@wp.kernel
def k():
    pass
"""


@wp.kernel
def codegen_order_zulu(output: wp.array[wp.float32]):
    output[wp.tid()] = 1.0


@wp.kernel
def codegen_order_alpha(output: wp.array[wp.float32]):
    output[wp.tid()] = 2.0


@wp.kernel
def codegen_order_mike(output: wp.array[wp.float32]):
    output[wp.tid()] = 3.0


def make_same_key_kernel(value):
    @wp.kernel
    def same_key(output: wp.array[wp.float32]):
        output[wp.tid()] = value

    return same_key


same_key_first = make_same_key_kernel(1.0)
same_key_second = make_same_key_kernel(2.0)


@wp.func
def call_order_first(value: float):
    return value + 1.0


@wp.func
def call_order_second(value: float):
    return value + 2.0


@wp.kernel
def call_order_caller(output: wp.array[wp.float32]):
    output[wp.tid()] = call_order_first(1.0) + call_order_second(2.0) + call_order_first(3.0)


@wp.kernel
def artifact_order_kernel(output: wp.array[wp.float32]):
    output[wp.tid()] = 1.0


def test_module_load(test, device):
    """Ensure that loading a module does not change its hash."""
    m = load_code_as_module(SIMPLE_MODULE, "simple_module")

    hash1 = m.hash_module()
    m.load(device)
    hash2 = m.hash_module()

    test.assertEqual(hash1, hash2)


class TestOptionResolution(unittest.TestCase):
    """Tests for centralized option resolution."""

    def test_none_vs_explicit_optimization_level(self):
        """Verify that the optimization-level sentinel differs from explicit levels.

        ``None`` selects the target-specific default, O2 for CPU and O3 for
        CUDA, so the hash must distinguish it from either explicit value.
        """
        m1 = load_code_as_module(SIMPLE_MODULE, "opt_level_none")
        m1.options["optimization_level"] = None

        m2 = load_code_as_module(SIMPLE_MODULE, "opt_level_explicit_2")
        m2.options["optimization_level"] = 2

        m3 = load_code_as_module(SIMPLE_MODULE, "opt_level_explicit_3")
        m3.options["optimization_level"] = 3

        old = wp.config.optimization_level
        try:
            wp.config.optimization_level = None
            hash_none = m1.hash_module()
            hash_o2 = m2.hash_module()
            hash_o3 = m3.hash_module()
            self.assertNotEqual(hash_none, hash_o2)
            self.assertNotEqual(hash_none, hash_o3)
            self.assertNotEqual(hash_o2, hash_o3)
        finally:
            wp.config.optimization_level = old

    def test_none_vs_explicit_mode(self):
        """Verify that resolved and explicit release modes produce the same hash."""
        m1 = load_code_as_module(SIMPLE_MODULE, "mode_none")
        m1.options["mode"] = None

        m2 = load_code_as_module(SIMPLE_MODULE, "mode_explicit")
        m2.options["mode"] = "release"

        old = wp.config.mode
        try:
            wp.config.mode = "release"
            self.assertEqual(m1.hash_module(), m2.hash_module())
        finally:
            wp.config.mode = old

    def test_config_change_propagates_to_hash(self):
        """Verify that changing the global mode changes a module's resolved hash."""
        m = load_code_as_module(SIMPLE_MODULE, "mode_propagation")
        m.options["mode"] = None

        old = wp.config.mode
        try:
            wp.config.mode = "release"
            hash_release = m.hash_module()

            wp.config.mode = "debug"
            hash_debug = m.hash_module()

            self.assertNotEqual(hash_release, hash_debug)
        finally:
            wp.config.mode = old

    def test_verify_fp_affects_hash(self):
        """Verify that ``verify_fp`` contributes to the module hash."""
        m = load_code_as_module(SIMPLE_MODULE, "verify_fp_test")

        old = wp.config.verify_fp
        try:
            wp.config.verify_fp = False
            hash_false = m.hash_module()

            wp.config.verify_fp = True
            hash_true = m.hash_module()

            self.assertNotEqual(hash_false, hash_true)
        finally:
            wp.config.verify_fp = old


class TestModuleHasherKernelOptions(unittest.TestCase):
    """Regression tests: kernel.options must participate in ModuleHasher."""

    def test_kernel_options_hashed(self):
        """Verify kernels that differ only in ``launch_bounds`` produce different module hashes.

        Before the fix, ``kernel.options`` was not fed into ``ContentHash``, so both hashes collided.
        """

        def make(bounds):
            @wp.kernel(launch_bounds=bounds, module="unique")
            def k(a: wp.array[int]):
                i = wp.tid()
                a[i] = i

            return k

        h_a = make(64).module.hash_module()
        h_b = make(128).module.hash_module()
        # Without the fix, these would collide because kernel name and body match.
        self.assertNotEqual(h_a, h_b)

    def test_cluster_dim_hashed(self):
        """Verify distinct ``cluster_dim`` values hash differently while identical values hash the same.

        ``cluster_dim`` is another kernel option fed through ``kernel.options``, so distinct values must not
        collide on a shared compiled module.
        """

        def make(cluster_dim):
            @wp.kernel(cluster_dim=cluster_dim, module="unique")
            def k(a: wp.array[int]):
                a[wp.tid()] = 0

            return k

        self.assertNotEqual(make(2).module.hash_module(), make(4).module.hash_module())
        self.assertEqual(make(2).module.hash_module(), make(2).module.hash_module())

    def test_cuda_max_registers_hashed(self):
        """Verify distinct ``cuda_max_registers`` values produce different module hashes."""

        def make(cuda_max_registers):
            @wp.kernel(cuda_max_registers=cuda_max_registers, module="unique")
            def k(a: wp.array[int]):
                a[wp.tid()] = 0

            return k

        self.assertNotEqual(make(32).module.hash_module(), make(64).module.hash_module())
        self.assertEqual(make(32).module.hash_module(), make(32).module.hash_module())


@wp.struct
class _HashedOne:
    x: float


@wp.struct
class _HashedTwo:
    x: float
    y: float


@wp.func
def _hashed_field_count(s: _HashedOne):
    return 1.0


@wp.func
def _hashed_field_count(s: _HashedTwo):
    return 2.0


class TestModuleHashing(unittest.TestCase):
    def test_captured_type_specialization_cache(self):
        """Recompile a kernel when a captured type changes, also when the kernel names every candidate."""

        def make_scalar_kernel(scalar_type):
            @wp.kernel(enable_backward=False, module="unique")
            def evaluate(out: wp.array[wp.float64]):
                a = wp.float32(1.0)
                b = wp.float64(1.0)
                third = scalar_type(1.0) / scalar_type(3.0)
                out[0] = wp.float64(third) + wp.float64(0.0) * (wp.float64(a) + b)

            return evaluate

        def make_struct_kernel(struct_type):
            @wp.kernel(enable_backward=False, module="unique")
            def evaluate(out: wp.array[wp.float64]):
                a = _HashedOne()
                b = _HashedTwo()
                s = struct_type()
                out[0] = wp.float64(_hashed_field_count(s) + 0.0 * (_hashed_field_count(a) + _hashed_field_count(b)))

            return evaluate

        out = wp.empty(1, dtype=wp.float64, device="cpu")
        for make, captured, expected_values in (
            (make_scalar_kernel, (wp.float32, wp.float64), (float(np.float32(1.0) / np.float32(3.0)), 1.0 / 3.0)),
            (make_struct_kernel, (_HashedOne, _HashedTwo), (1.0, 2.0)),
        ):
            for value, expected in zip(captured, expected_values, strict=True):
                with self.subTest(kernel=make.__name__, captured=value):
                    wp.launch(make(value), dim=1, inputs=[out], device="cpu")
                    np.testing.assert_array_equal(out.numpy(), [expected])

    def test_unique_module_deferred_statics_in_specialized_helpers(self):
        def make_generic_kernel(table, fast_math):
            @wp.func(module="unique")
            def table_sum(value: Any):
                total = value
                for index in range(3):
                    total += type(value)(wp.static(table[index]))
                return total

            @wp.kernel(module="unique", enable_backward=False, module_options={"fast_math": fast_math})
            def sum_kernel(output: wp.array[wp.float64]):
                output[0] = table_sum(wp.float64(0.0))

            return sum_kernel

        @wp.func(module="unique")
        def double(value: float):
            return 2.0 * value

        def make_callable_kernel(table, fast_math):
            @wp.func(module="unique")
            def mapped_sum(operation: wp.Function):
                total = 0.0
                for index in range(3):
                    total += operation(wp.static(table[index]))
                return total

            @wp.kernel(module="unique", enable_backward=False, module_options={"fast_math": fast_math})
            def sum_kernel(output: wp.array[float]):
                output[0] = mapped_sum(double)

            return sum_kernel

        tables = ([1.0, 2.0, 3.0], [3.0, 2.0, 3.0], [1.0, 2.0, 4.0])
        precise_tables = (*tables, [1.0, 2.0, 3.00000000001])
        for make, scale, dtype, cases in (
            (make_generic_kernel, 1, wp.float64, precise_tables),
            (make_callable_kernel, 2, float, tables),
        ):
            output = wp.empty(1, dtype=dtype, device="cpu")
            for reverse in (False, True):
                for table in reversed(cases) if reverse else cases:
                    with self.subTest(helper=make.__name__, reverse=reverse, table=table):
                        kernel = make(table, reverse)
                        wp.launch(kernel, dim=1, inputs=[output], device="cpu")
                        self.assertEqual(output.numpy()[0], scale * sum(table))
                        repeat = make(list(table), reverse)
                        wp.launch(repeat, dim=1, inputs=[output], device="cpu")
                        self.assertEqual(output.numpy()[0], scale * sum(table))
                        self.assertEqual(
                            repeat.module.load("cpu", block_dim=1).binary_path,
                            kernel.module.load("cpu", block_dim=1).binary_path,
                        )

    def test_unique_module_hashes_statics_folded_during_specialization(self):
        def make_kernel(table):
            @wp.func(module="unique")
            def select(value: Any):
                return wp.static(table[len(value)])

            @wp.kernel(module="unique", enable_backward=False)
            def select_kernel(output: wp.array[float]):
                output[0] = select(wp.vec2(0.0))

            return select_kernel

        output = wp.empty(1, dtype=float, device="cpu")
        first, second = (make_kernel([1.0, 2.0, value]) for value in (3.0, 5.0))
        for kernel, expected in ((first, 3.0), (second, 5.0)):
            wp.launch(kernel, dim=1, inputs=[output], device="cpu")
            self.assertEqual(output.numpy()[0], expected)

    def test_unique_module_hashes_repeated_concrete_helper_calls(self):
        def make_helper(table):
            @wp.func(module="unique")
            def helper():
                total = 0
                for index in range(2):
                    total += wp.static(table[index])
                return total

            return helper

        def make_kernel(a, b, c):
            @wp.kernel(module="unique", enable_backward=False)
            def kernel(output: wp.array[int]):
                output[0] = a()
                output[1] = b()
                output[2] = c()

            return kernel

        for device in get_test_devices():
            output = wp.empty(3, dtype=int, device=device)
            for expected_last in (3, 7, 7, 3):
                a = make_helper([1, 2])
                b = make_helper([3, 4])
                kernel = make_kernel(a, b, a if expected_last == 3 else b)
                with self.subTest(device=device, expected_last=expected_last):
                    wp.launch(kernel, dim=1, inputs=[output], device=device)
                    self.assertEqual(output.numpy().tolist(), [3, 7, expected_last])

    def test_unique_module_deferred_statics_in_late_populated_helpers(self):
        def make_kernel(value):
            table = []
            registry = {}
            reads = []

            def select():
                operation = registry["operation"]
                reads.append(value)
                return operation

            @wp.func(module="unique")
            def read_table():
                return wp.static(table[0])

            @wp.func(module="unique")
            def apply(x: int):
                return wp.static(select())(x)

            @wp.kernel(module="unique", enable_backward=False)
            def kernel(output: wp.array[int]):
                output[0] = read_table()
                output[1] = apply(1)

            @wp.func(module="unique")
            def add(x: int):
                return x + value

            table.append(value)
            registry["operation"] = add
            return kernel, reads

        output = wp.empty(2, dtype=int, device="cpu")
        first, second, repeat = (make_kernel(value) for value in (10, 20, 10))
        for (kernel, reads), value in ((first, 10), (second, 20), (repeat, 10)):
            self.assertEqual(reads, [])
            wp.launch(kernel, dim=1, inputs=[output], device="cpu")
            self.assertEqual(output.numpy().tolist(), [value, value + 1])
            self.assertEqual(reads, [value])
        self.assertEqual(first[0].module.load("cpu").binary_path, repeat[0].module.load("cpu").binary_path)

    def test_unique_module_deferred_statics_in_forward_referenced_helper(self):
        @wp.func(module="unique")
        def apply(operation: wp.Function):
            return operation(0.0)

        def make_kernel(table, call_style):
            if call_style == "direct":

                @wp.kernel(module="unique", enable_backward=False)
                def direct_kernel(output: wp.array[float]):
                    output[0] = table_sum(0.0)

                kernel = direct_kernel
            elif call_style == "alias":

                @wp.kernel(module="unique", enable_backward=False)
                def alias_kernel(output: wp.array[float]):
                    operation = table_sum
                    output[0] = operation(0.0)

                kernel = alias_kernel
            else:

                @wp.kernel(module="unique", enable_backward=False)
                def argument_kernel(output: wp.array[float]):
                    output[0] = apply(table_sum)

                kernel = argument_kernel

            @wp.func(module="unique")
            def table_sum(value: Any):
                total = value
                for index in range(2):
                    total += type(value)(wp.static(table[index]))
                return total

            return kernel

        output = wp.empty(1, dtype=float, device="cpu")
        repeated_modules = []
        for call_style in ("direct", "alias", "argument"):
            with self.subTest(call_style=call_style):
                first, second, repeat = (make_kernel([1.0, value], call_style) for value in (2.0, 4.0, 2.0))
                for kernel, expected in ((first, 3.0), (second, 5.0), (repeat, 3.0)):
                    wp.launch(kernel, dim=1, inputs=[output], device="cpu")
                    self.assertEqual(output.numpy()[0], expected)
                self.assertEqual(
                    repeat.module.load("cpu", block_dim=1).binary_path,
                    first.module.load("cpu", block_dim=1).binary_path,
                )
                repeated_modules.append(weakref.ref(repeat.module))
                del repeat, kernel

        gc.collect()
        for module in repeated_modules:
            self.assertIsNone(module())

    def test_unique_module_reuses_eager_static_callable(self):
        @wp.func(module="unique")
        def twice(value: float):
            return 2.0 * value

        def make_kernel(operation):
            @wp.kernel(module="unique", enable_backward=False)
            def apply_kernel(value: float, output: wp.array[float]):
                output[0] = wp.static(operation)(value)

            return apply_kernel

        first = make_kernel(twice)
        for _ in range(9):
            self.assertIs(make_kernel(twice), first)

    def test_unique_module_deferred_statics_with_global_helper_placeholder(self):
        def make_kernel(table):
            global _late_bound_static_helper

            @wp.kernel(module="unique", enable_backward=False)
            def sum_kernel(output: wp.array[float]):
                output[0] = _late_bound_static_helper()

            @wp.func(module="unique")
            def _late_bound_static_helper():
                result = 0.0
                for index in range(2):
                    result += wp.static(table[index])
                return result

            return sum_kernel

        output = wp.empty(1, dtype=float, device="cpu")
        for table in ([1.0, 2.0], [1.0, 4.0]):
            with mock.patch.object(sys.modules[__name__], "_late_bound_static_helper", None, create=True):
                kernel = make_kernel(table)
                wp.launch(kernel, dim=1, inputs=[output], device="cpu")
                self.assertEqual(output.numpy()[0], sum(table))

    def test_unique_module_tracks_array_access_for_each_late_bound_kernel(self):
        def make_kernel():
            @wp.kernel(module="unique")
            def copy_kernel(source: wp.array[float], target: wp.array[float]):
                copy(source, target)

            @wp.func(module="unique")
            def copy(source: wp.array[float], target: wp.array[float]):
                target[0] = source[0]

            return copy_kernel

        with mock.patch.object(wp.config, "verify_autograd_array_access", True):
            first, second = make_kernel(), make_kernel()
            a = wp.array([2.0], dtype=float, device="cpu", requires_grad=True)
            b = wp.empty(1, dtype=float, device="cpu", requires_grad=True)
            with contextlib.redirect_stderr(io.StringIO()) as warnings, wp.Tape():
                wp.launch(first, dim=1, inputs=[a], outputs=[b], device="cpu")
                wp.launch(second, dim=1, inputs=[b], outputs=[a], device="cpu")
            self.assertTrue(b._is_read)
            self.assertIn(
                "is being written to but has already been read from in a previous launch", warnings.getvalue()
            )
            self.assertEqual(a.numpy()[0], 2.0)

    def test_unique_generic_kernel_specializes_deferred_statics_before_reuse(self):
        def make_kernel(table):
            @wp.func(module="unique")
            def add_table(value: Any):
                for index in range(2):
                    value += type(value)(wp.static(table[index]))
                return value

            @wp.kernel(module="unique", enable_backward=False)
            def add_kernel(value: Any, output: wp.array[float]):
                output[0] = float(add_table(value))

            return add_kernel

        first = make_kernel([1.0, 2.0])
        second = make_kernel([1.0, 4.0])
        output = wp.empty(1, dtype=float, device="cpu")
        for kernel, value, expected in ((first, 1, 4.0), (second, 1.0, 6.0), (first, 1.0, 4.0)):
            wp.launch(kernel, dim=1, inputs=[value, output], device="cpu")
            self.assertEqual(output.numpy()[0], expected)

    def test_builtin_adjoint_dispatch_affects_module_hash(self):
        """Changes to a native adjoint call must invalidate cached kernels."""

        @wp.kernel(module="unique")
        def reduce_axis(x: wp.array2d[float], y: wp.array[float]):
            values = wp.tile_load(x, shape=(2, 3), storage="shared")
            wp.tile_store(y, wp.tile_sum(values, axis=0))

        tile_sum = wp._src.context.builtin_functions["tile_sum"]
        axis_overload = next(overload for overload in tile_sum.overloads if "axis" in overload.input_types)
        original_native_func = axis_overload.native_func
        original_flag = axis_overload.adjoint_uses_template_args
        original_hash = reduce_axis.module.hash_module()

        try:
            axis_overload.native_func = f"{original_native_func}_changed"
            self.assertNotEqual(reduce_axis.module.hash_module(), original_hash)

            axis_overload.native_func = original_native_func
            axis_overload.adjoint_uses_template_args = not original_flag
            self.assertNotEqual(reduce_axis.module.hash_module(), original_hash)
        finally:
            axis_overload.native_func = original_native_func
            axis_overload.adjoint_uses_template_args = original_flag

    def test_inline_hint_hashed(self):
        """Verify each ``@wp.func`` inline hint produces a distinct module hash.

        The hint changes only the generated C++/CUDA, not the Python source, so without it in
        the key a shared kernel cache would serve a binary built for a different hint.
        """

        def make(inline):
            @wp.func(inline=inline, module="unique")
            def f(x: float) -> float:
                return x + 1.0

            @wp.kernel(enable_backward=False, module=f.module)
            def k(a: wp.array[float]):
                a[wp.tid()] = f(1.0)

            return f.module

        hashes = {make(inline=inline).hash_module() for inline in (None, False, True)}
        self.assertEqual(len(hashes), 3)
        self.assertEqual(make(inline=False).hash_module(), make(inline=False).hash_module())

    def test_unique_module_import_hash_before_explicit_init(self):
        """Verify unique-module hashing before explicit ``wp.init()``."""
        code = (
            "import warp as wp\n"
            "import warp._src.optim.linear\n"
            "wp.get_module('warp._src.optim.linear').hash_module()\n"
            "print('OK')\n"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("OK", result.stdout)

    def test_init_invalidates_pre_runtime_module_options(self):
        """Verify that ``wp.init()`` invalidates pre-runtime hashes and options."""
        code = (
            "import warp as wp\n"
            "m = wp.get_module('__main__')\n"
            "block_dim = m.options['block_dim']\n"
            "m.get_module_hash()\n"
            "print('before', block_dim in m.hashers, block_dim in m.resolved_options)\n"
            "wp.init()\n"
            "print('after', block_dim in m.hashers, block_dim in m.resolved_options)\n"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("before True True", result.stdout)
        self.assertIn("after False False", result.stdout)

    def test_codegen_is_independent_of_kernel_order(self):
        """Verify that kernel order does not affect hashes, source, or metadata."""
        kernels = (codegen_order_zulu, codegen_order_alpha, codegen_order_mike)
        module = codegen_order_zulu.module
        options = module.resolve_options(wp.config, 256)
        module_hashes = set()
        sources = {"cpu": set(), "cuda": set()}
        metadata = []

        for device, device_sources in sources.items():
            for kernel_order in itertools.permutations(kernels):
                hasher = ModuleHasher(kernel_order, options)
                builder = ModuleBuilder(module, options, hasher=hasher)
                module_hashes.add(hasher.get_hash())
                device_sources.add(builder.codegen(device))
                metadata.append(builder.build_meta())

        self.assertEqual(len(module_hashes), 1)
        self.assertEqual(len(sources["cpu"]), 1)
        self.assertEqual(len(sources["cuda"]), 1)
        for actual_meta in metadata[1:]:
            self.assertEqual(actual_meta, metadata[0])

    def test_codegen_orders_same_key_kernels_by_digest(self):
        """Verify that full digests order same-key kernels deterministically.

        The factory creates kernels with the same key but different captured
        values, which gives them distinct content hashes.
        """
        kernels = (same_key_first, same_key_second)
        module = same_key_first.module
        options = module.resolve_options(wp.config, 256)

        self.assertIs(same_key_second.module, module)
        self.assertEqual(same_key_first.key, same_key_second.key)

        sources = {"cpu": set(), "cuda": set()}
        for device, device_sources in sources.items():
            for kernel_order in itertools.permutations(kernels):
                hasher = ModuleHasher(kernel_order, options)
                builder = ModuleBuilder(module, options, hasher=hasher)
                self.assertNotEqual(same_key_first.hash, same_key_second.hash)
                device_sources.add(builder.codegen(device))

        self.assertEqual(len(sources["cpu"]), 1)
        self.assertEqual(len(sources["cuda"]), 1)

    def test_called_user_functions_preserve_discovery_order(self):
        """Verify that user-function calls retain their discovery order."""
        module = call_order_caller.module
        options = module.resolve_options(wp.config, 256)
        hasher = ModuleHasher((call_order_caller,), options)
        ModuleBuilder(module, options, hasher=hasher)

        calls = call_order_caller.adj.called_user_functions
        self.assertIsInstance(calls, Mapping)
        self.assertEqual(tuple(calls), (call_order_first, call_order_second))

    def test_module_builder_orders_independent_artifacts(self):
        """Verify deterministic ordering of declarations, link inputs, and metadata."""
        module = artifact_order_kernel.module
        options = module.resolve_options(wp.config, 256)
        hasher = ModuleHasher((artifact_order_kernel,), options)
        builder = ModuleBuilder(module, options, hasher=hasher)

        builder.ltoirs_decl["zulu"] = "void lto_decl_zulu();"
        builder.ltoirs_decl["alpha"] = "void lto_decl_alpha();"
        source = builder.codegen("cuda")
        self.assertLess(source.index("lto_decl_alpha"), source.index("lto_decl_zulu"))

        builder.ltoirs["zulu"] = b"zulu-lto"
        builder.ltoirs["alpha"] = b"alpha-lto"
        builder.fatbins["zulu"] = b"zulu-fatbin"
        builder.fatbins["alpha"] = b"alpha-fatbin"
        self.assertEqual(
            builder.get_link_inputs(),
            ([b"alpha-lto", b"zulu-lto"], [b"alpha-fatbin", b"zulu-fatbin"]),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            meta_path = os.path.join(temp_dir, "module.meta")
            module._write_meta(meta_path, {"zulu": 0, "alpha": 1})
            with open(meta_path) as meta_file:
                serialized_meta = meta_file.read()

        self.assertEqual(serialized_meta, '{"alpha": 1, "zulu": 0}')


devices = get_test_devices()

add_function_test(TestModuleHashing, "test_function_overload_hashing", test_function_overload_hashing)
add_function_test(TestModuleHashing, "test_function_generic_overload_hashing", test_function_generic_overload_hashing)
add_function_test(TestModuleHashing, "test_module_load", test_module_load, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
