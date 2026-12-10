# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for unique module kernel behavior.

Unique modules (module="unique") create a separate, isolated module for each kernel.
This is primarily useful for runtime kernel additions, as it avoids recompiling existing
modules. These tests verify correct behavior of kernel and module object reuse when the
same unique kernel is defined multiple times.
"""

import contextlib
import io
import unittest
from typing import Any

import numpy as np

import warp as wp
from warp.tests.unittest_utils import *


@wp.struct
class _UniqueWriterAData:
    out: wp.array[int]


@wp.struct
class _UniqueWriterBData:
    out: wp.array[int]


@wp.func
def _unique_writer_a(value: int, writer_data: _UniqueWriterAData, output_index: int):
    writer_data.out[output_index] = value + 1


@wp.func
def _unique_writer_b(value: int, writer_data: _UniqueWriterBData, output_index: int):
    writer_data.out[output_index] = value + 2


@wp.kernel(module_options={"fast_math": True}, module="unique")
def _kernel_fast_math(a: wp.array[float], b: wp.array[float]):
    tid = wp.tid()
    b[tid] = a[tid] + 1.0


def _make_unique_writer_kernel(writer_func: Any):
    @wp.kernel(module="unique")
    def _unique_writer_kernel(values: wp.array[int], writer_data: Any):
        tid = wp.tid()
        writer_func(values[tid], writer_data, tid)

    return _unique_writer_kernel


def test_unique_module_kernel_object_reuse(test, device):
    """Test that identical unique kernel definitions return the same kernel object.

    When the same kernel is defined twice with module="unique", the second
    definition should return the exact same kernel object as the first (not just
    an equivalent one). This ensures consistent behavior and avoids potential
    issues with hash mismatches.
    """

    # First definition
    @wp.kernel(module="unique")
    def my_unique_kernel(x: wp.array[wp.float32]):
        tid = wp.tid()
        x[tid] = x[tid] * 2.0

    first_kernel = my_unique_kernel
    first_module = my_unique_kernel.module

    # Second definition (same code, should reuse)
    @wp.kernel(module="unique")
    def my_unique_kernel(x: wp.array[wp.float32]):
        tid = wp.tid()
        x[tid] = x[tid] * 2.0

    second_kernel = my_unique_kernel
    second_module = my_unique_kernel.module

    # Verify same object identity
    test.assertIs(first_kernel, second_kernel, "Kernel objects should be identical (same object in memory)")
    test.assertIs(first_module, second_module, "Modules should be identical when reusing unique module")

    # Verify it actually works
    data = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device)
    wp.launch(my_unique_kernel, dim=3, inputs=[data], device=device)
    assert_np_equal(data.numpy(), [2.0, 4.0, 6.0])


class TestUniqueModule(unittest.TestCase):
    def test_unique_module_generic_kernel_object_reuse(self):
        """Test that generic unique kernels reuse the same kernel object across redefinitions.

        When a generic kernel with module="unique" is defined multiple times in a loop,
        each redefinition should return the same Kernel object (which holds all
        type-specialized overloads), ensuring consistent behavior.
        """
        kernel_objects = []
        module_objects = []

        for _ in range(3):
            # Define generic kernel - should reuse after first iteration
            @wp.kernel(module="unique")
            def generic_unique_kernel(x: wp.array[Any], scale: Any):
                tid = wp.tid()
                x[tid] = x[tid] * scale

            kernel_objects.append(generic_unique_kernel)
            module_objects.append(generic_unique_kernel.module)

        # Verify all definitions returned the same kernel and module objects
        for i in range(1, 3):
            self.assertIs(
                kernel_objects[i],
                kernel_objects[0],
                f"Kernel object at iteration {i} should be identical to first iteration",
            )
            self.assertIs(
                module_objects[i],
                module_objects[0],
                f"Module object at iteration {i} should be identical to first iteration",
            )

        # Verify the generic kernel is actually generic
        self.assertTrue(generic_unique_kernel.is_generic, "Kernel should be generic")

        # Launch with different types to create overloads
        data_f32 = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device="cpu")
        wp.launch(generic_unique_kernel, dim=3, inputs=[data_f32, wp.float32(2.0)], device="cpu")
        assert_np_equal(data_f32.numpy(), [2.0, 4.0, 6.0])

        data_f64 = wp.array([1.0, 2.0, 3.0], dtype=wp.float64, device="cpu")
        wp.launch(generic_unique_kernel, dim=3, inputs=[data_f64, wp.float64(3.0)], device="cpu")
        assert_np_equal(data_f64.numpy(), [3.0, 6.0, 9.0])

        # Verify overloads were added to the same kernel object
        self.assertEqual(len(generic_unique_kernel.overloads), 2, "Should have 2 overloads (float32 and float64)")

    def test_module_options_routing(self):
        """Verify that module_options are applied and affect module identity."""
        self.assertTrue(_kernel_fast_math.module.options["fast_math"])

        # Define an identical kernel without fast_math to prove the option
        # changes the module hash (not just the dict value).
        @wp.kernel(module_options={"fast_math": False}, module="unique")
        def _kernel_no_fast_math(a: wp.array[float], b: wp.array[float]):
            tid = wp.tid()
            b[tid] = a[tid] + 1.0

        self.assertFalse(_kernel_no_fast_math.module.options["fast_math"])
        self.assertNotEqual(
            _kernel_fast_math.module.name,
            _kernel_no_fast_math.module.name,
            "Different module_options must produce different module names",
        )

        # Launch to verify the kernel compiles and runs end-to-end.
        a = wp.array([1.0, 2.0, 3.0], dtype=float, device="cpu")
        b = wp.zeros(3, dtype=float, device="cpu")
        wp.launch(_kernel_fast_math, dim=3, inputs=[a, b], device="cpu")
        np.testing.assert_allclose(b.numpy(), [2.0, 3.0, 4.0])

    def test_module_options_affect_unique_module_identity(self):
        """Verify that module options must contribute to unique module hashing."""

        @wp.kernel(module="unique")
        def _scatter_normal(values: wp.array[wp.float32], indices: wp.array[wp.int32], out: wp.array[float]):
            tid = wp.tid()
            wp.atomic_add(out, indices[tid], values[tid])

        @wp.kernel(
            module="unique",
            module_options={"deterministic": wp.DeterministicMode.RUN_TO_RUN, "deterministic_max_records": 1},
        )
        def _scatter_deterministic(values: wp.array[wp.float32], indices: wp.array[wp.int32], out: wp.array[float]):
            tid = wp.tid()
            wp.atomic_add(out, indices[tid], values[tid])

        self.assertNotEqual(
            _scatter_normal.module.name,
            _scatter_deterministic.module.name,
            "Different module options must produce different unique module names",
        )

        if not wp.is_cuda_available():
            return

        values = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32, device="cuda:0")
        indices = wp.array([0, 0, 0, 0], dtype=wp.int32, device="cuda:0")

        out_normal = wp.zeros(1, dtype=float, device="cuda:0")
        out_deterministic = wp.zeros(1, dtype=float, device="cuda:0")

        wp.launch(_scatter_normal, dim=4, inputs=[values, indices], outputs=[out_normal], device="cuda:0")
        wp.launch(_scatter_deterministic, dim=4, inputs=[values, indices], outputs=[out_deterministic], device="cuda:0")

        np.testing.assert_allclose(out_normal.numpy(), [10.0])
        np.testing.assert_allclose(out_deterministic.numpy(), [10.0])

    def test_deterministic_load_populates_launch_metadata(self):
        """Verify that loading deterministic kernels must populate metadata used on cache hits."""
        cuda_devices = get_cuda_test_devices()
        if not cuda_devices:
            self.skipTest("No CUDA devices available")

        @wp.kernel(
            module="unique",
            module_options={"deterministic": wp.DeterministicMode.RUN_TO_RUN, "deterministic_max_records": 1},
        )
        def _scatter_deterministic(values: wp.array[wp.float32], indices: wp.array[wp.int32], out: wp.array[float]):
            tid = wp.tid()
            wp.atomic_add(out, indices[tid], values[tid])

        device = cuda_devices[0]
        _scatter_deterministic.module.load(device)

        delattr(_scatter_deterministic.adj, "det_meta")
        _scatter_deterministic.module.unload()
        self.assertFalse(hasattr(_scatter_deterministic.adj, "det_meta"))

        _scatter_deterministic.module.load(device)

        self.assertTrue(hasattr(_scatter_deterministic.adj, "det_meta"))
        self.assertTrue(_scatter_deterministic.adj.det_meta.needs_deterministic)
        self.assertEqual(_scatter_deterministic.adj.det_meta.determinism_mode, wp.DeterministicMode.RUN_TO_RUN)
        self.assertEqual(_scatter_deterministic.adj.det_meta.max_records, 1)

    def test_global_deterministic_captured_at_module_creation(self):
        """Verify that global deterministic config changes do not rehash existing modules."""

        old_det = wp.config.deterministic
        try:
            wp.config.deterministic = wp.DeterministicMode.NOT_GUARANTEED

            @wp.kernel(module="unique")
            def _config_capture_kernel(out: wp.array[float]):
                tid = wp.tid()
                wp.atomic_add(out, 0, float(tid))

            self.assertEqual(
                _config_capture_kernel.module.options["deterministic"],
                wp.DeterministicMode.NOT_GUARANTEED,
            )
            hash_before = _config_capture_kernel.module.get_module_hash()

            wp.config.deterministic = wp.DeterministicMode.RUN_TO_RUN
            hash_after = _config_capture_kernel.module.get_module_hash()

            self.assertEqual(
                _config_capture_kernel.module.options["deterministic"],
                wp.DeterministicMode.NOT_GUARANTEED,
            )
            self.assertEqual(hash_before, hash_after)
        finally:
            wp.config.deterministic = old_det

    def test_deterministic_max_records_validation(self):
        """Verify that ``deterministic_max_records`` must be a non-negative integer."""

        @wp.kernel(module="unique", module_options={"deterministic_max_records": 2})
        def _valid_max_records(a: wp.array[float]):
            pass

        self.assertEqual(_valid_max_records.module.options["deterministic_max_records"], 2)

        invalid_values = [True, 1.5, "2"]
        for value in invalid_values:
            with self.subTest(value=value), self.assertRaises(TypeError):

                @wp.kernel(module="unique", module_options={"deterministic_max_records": value})
                def _bad_kernel_type(a: wp.array[float]):
                    pass

        with self.assertRaises(ValueError):

            @wp.kernel(module="unique", module_options={"deterministic_max_records": -1})
            def _bad_kernel_value(a: wp.array[float]):
                pass

    def test_module_options_error_without_unique(self):
        """Raise ``ValueError`` when module_options are used without ``module="unique"``."""
        with self.assertRaises(ValueError) as cm:

            @wp.kernel(module_options={"fast_math": True})
            def _bad_kernel(a: wp.array[float]):
                pass

        self.assertIn("module_options", str(cm.exception))
        self.assertIn('module="unique"', str(cm.exception))

    def test_module_options_empty_dict(self):
        """Verify that ``module_options={}`` with ``module="unique"`` behaves the same as ``module_options=None``."""
        with contextlib.redirect_stdout(io.StringIO()) as f:

            @wp.kernel(module="unique", module_options={})
            def _empty_opts_kernel(a: wp.array[float]):
                pass

        self.assertEqual(f.getvalue(), "")

    def test_module_options_empty_dict_non_unique_raises(self):
        """Verify that ``module_options={}`` without ``module="unique"`` raises ``ValueError``."""
        with self.assertRaises(ValueError) as cm:

            @wp.kernel(module_options={})
            def _bad_kernel(a: wp.array[float]):
                pass

        self.assertIn('module="unique"', str(cm.exception))

    def test_module_options_no_warning_unique(self):
        """Expect no warning when module_options are used with ``module="unique"``."""
        with contextlib.redirect_stdout(io.StringIO()) as f:

            @wp.kernel(module_options={"fast_math": True}, module="unique")
            def _no_warn_kernel(a: wp.array[float]):
                pass

        self.assertEqual(f.getvalue(), "")

    def test_module_options_multiple_keys(self):
        """Verify that multiple module_options are applied to unique modules."""

        @wp.kernel(module_options={"fast_math": True, "mode": "release"}, module="unique")
        def _multi_opts_kernel(a: wp.array[float]):
            pass

        self.assertTrue(_multi_opts_kernel.module.options["fast_math"])
        self.assertEqual(_multi_opts_kernel.module.options["mode"], "release")

    def test_module_options_unknown_key(self):
        """Raise ``ValueError`` for unrecognized module_options keys."""
        with self.assertRaises(ValueError) as cm:

            @wp.kernel(module_options={"fast_mth": True}, module="unique")
            def _typo_kernel(a: wp.array[float]):
                pass

        self.assertIn("fast_mth", str(cm.exception))
        self.assertIn("Valid options", str(cm.exception))

    def test_module_options_invalid_type(self):
        """Raise ``TypeError`` when module_options is not a dict."""
        with self.assertRaises(TypeError) as cm:

            @wp.kernel(module_options="fast_math", module="unique")
            def _bad_kernel(a: wp.array[float]):
                pass

        self.assertIn("must be a dict", str(cm.exception))
        self.assertIn("str", str(cm.exception))

    def test_module_options_error_with_named_module(self):
        """Raise ``ValueError`` when module_options are used with a named (non-unique) module."""
        with self.assertRaises(ValueError) as cm:

            @wp.kernel(module_options={"fast_math": True}, module="some_shared_module")
            def _named_mod_kernel(a: wp.array[float]):
                pass

        self.assertIn("module_options", str(cm.exception))
        self.assertIn('module="unique"', str(cm.exception))

    def test_unique_module_generic_multiple_overloads(self):
        """Test that multiple overloads of a generic unique kernel work correctly.

        Define a generic kernel once with module="unique", then launch it with
        several different type combinations. Verify that:
        1. Overloads are stored in the same kernel object
        2. Module hash changes when new overloads are added
        3. Reusing existing overloads doesn't change the hash
        4. All overloads work correctly after recompilation
        """

        @wp.kernel(module="unique")
        def multi_type_kernel(x: wp.array[Any], y: wp.array[Any]):
            tid = wp.tid()
            y[tid] = x[tid] + x[tid]

        self.assertTrue(multi_type_kernel.is_generic, "Kernel should be generic")
        self.assertEqual(len(multi_type_kernel.overloads), 0, "Should start with no overloads")

        with wp.ScopedDevice("cpu"):
            # Launch with float32
            x_f32 = wp.array([1.0, 2.0, 3.0], dtype=wp.float32)
            y_f32 = wp.zeros(3, dtype=wp.float32)
            wp.launch(multi_type_kernel, dim=3, inputs=[x_f32, y_f32])
            assert_np_equal(y_f32.numpy(), [2.0, 4.0, 6.0])
            self.assertEqual(len(multi_type_kernel.overloads), 1, "Should have 1 overload after float32 launch")
            hash_after_f32 = multi_type_kernel.module.get_module_hash()

            # Launch with float64 (new overload triggers hash change)
            x_f64 = wp.array([1.0, 2.0, 3.0], dtype=wp.float64)
            y_f64 = wp.zeros(3, dtype=wp.float64)
            wp.launch(multi_type_kernel, dim=3, inputs=[x_f64, y_f64])
            assert_np_equal(y_f64.numpy(), [2.0, 4.0, 6.0])
            self.assertEqual(len(multi_type_kernel.overloads), 2, "Should have 2 overloads after float64 launch")
            hash_after_f64 = multi_type_kernel.module.get_module_hash()
            self.assertNotEqual(hash_after_f32, hash_after_f64, "Module hash should change when new overload is added")

            # Launch with int32 (another new overload)
            x_i32 = wp.array([1, 2, 3], dtype=wp.int32)
            y_i32 = wp.zeros(3, dtype=wp.int32)
            wp.launch(multi_type_kernel, dim=3, inputs=[x_i32, y_i32])
            assert_np_equal(y_i32.numpy(), [2, 4, 6])
            self.assertEqual(len(multi_type_kernel.overloads), 3, "Should have 3 overloads after int32 launch")
            hash_after_i32 = multi_type_kernel.module.get_module_hash()
            self.assertNotEqual(hash_after_f64, hash_after_i32, "Module hash should change when new overload is added")

            # Re-launch with float32 (should reuse existing overload, no hash change)
            x_f32_2 = wp.array([10.0, 20.0, 30.0], dtype=wp.float32)
            y_f32_2 = wp.zeros(3, dtype=wp.float32)
            wp.launch(multi_type_kernel, dim=3, inputs=[x_f32_2, y_f32_2])
            assert_np_equal(y_f32_2.numpy(), [20.0, 40.0, 60.0])
            self.assertEqual(len(multi_type_kernel.overloads), 3, "Should still have 3 overloads (reused float32)")
            hash_after_reuse = multi_type_kernel.module.get_module_hash()
            self.assertEqual(
                hash_after_i32, hash_after_reuse, "Module hash should not change when reusing existing overload"
            )

            # Verify all overloads still work correctly after recompilation
            x_f64_2 = wp.array([5.0, 6.0, 7.0], dtype=wp.float64)
            y_f64_2 = wp.zeros(3, dtype=wp.float64)
            wp.launch(multi_type_kernel, dim=3, inputs=[x_f64_2, y_f64_2])
            assert_np_equal(y_f64_2.numpy(), [10.0, 12.0, 14.0])

            x_i32_2 = wp.array([5, 6, 7], dtype=wp.int32)
            y_i32_2 = wp.zeros(3, dtype=wp.int32)
            wp.launch(multi_type_kernel, dim=3, inputs=[x_i32_2, y_i32_2])
            assert_np_equal(y_i32_2.numpy(), [10, 12, 14])

    def test_unique_module_generic_kernel_options_disambiguation(self):
        """Verify that generic unique kernels differing only in a per-kernel option must stay distinct.

        Each option is passed through a factory variable, so it never appears in the
        kernel source text and is not referenced in the body. The no-overload generic
        salt must therefore fold ``kernel.options``; otherwise the second definition
        silently reuses the first kernel object and inherits its option value.
        """

        def _make(
            grid_stride=None,
            enable_backward=None,
            launch_bounds=None,
            cuda_max_registers=None,
            enable_cuda_smem_spilling=None,
        ):
            @wp.kernel(
                module="unique",
                grid_stride=grid_stride,
                enable_backward=enable_backward,
                launch_bounds=launch_bounds,
                cuda_max_registers=cuda_max_registers,
                enable_cuda_smem_spilling=enable_cuda_smem_spilling,
            )
            def _opt_kernel(x: wp.array[Any]):
                i = wp.tid()
                x[i] = x[i] + x[i]

            return _opt_kernel

        # grid_stride (the reported case): True vs False must not merge.
        k_loop = _make(grid_stride=True)
        k_lean = _make(grid_stride=False)
        self.assertIsNot(k_loop, k_lean)
        self.assertNotEqual(k_loop.module.name, k_lean.module.name)
        self.assertEqual(k_loop.options.get("grid_stride"), True)
        self.assertEqual(k_lean.options.get("grid_stride"), False)

        # enable_backward and launch_bounds must disambiguate through the same path.
        k_bwd = _make(enable_backward=True)
        k_nobwd = _make(enable_backward=False)
        self.assertIsNot(k_bwd, k_nobwd)
        self.assertNotEqual(k_bwd.module.name, k_nobwd.module.name)

        k_lb64 = _make(launch_bounds=64)
        k_lb128 = _make(launch_bounds=128)
        self.assertIsNot(k_lb64, k_lb128)
        self.assertNotEqual(k_lb64.module.name, k_lb128.module.name)

        k_mr32 = _make(cuda_max_registers=32)
        k_mr64 = _make(cuda_max_registers=64)
        self.assertIsNot(k_mr32, k_mr64)
        self.assertNotEqual(k_mr32.module.name, k_mr64.module.name)

        k_smem_default = _make()
        k_smem_disabled = _make(enable_cuda_smem_spilling=False)
        k_smem_enabled = _make(enable_cuda_smem_spilling=True)
        self.assertEqual(k_smem_default.module.name, k_smem_disabled.module.name)
        self.assertEqual(k_smem_default.options, k_smem_disabled.options)
        self.assertIsNot(k_smem_default, k_smem_enabled)
        self.assertNotEqual(k_smem_default.module.name, k_smem_enabled.module.name)


def test_unique_module_deferred_static_expressions(test, device):
    """Test that unique modules correctly hash deferred wp.static() expressions.

    Some wp.static() expressions cannot be evaluated at kernel declaration time
    and must be deferred until codegen (e.g., when they reference a loop variable).
    This test verifies that unique modules properly resolve and include these
    deferred expressions in the hash, ensuring kernels with different static
    values get different hashes.
    """

    def make_kernel(values):
        @wp.kernel(module="unique", enable_backward=False)
        def kernel_with_deferred_static(result: wp.array[int]):
            tid = wp.tid()
            if tid == 0:
                for i in range(wp.static(len(values))):
                    # wp.static(values[i]) references loop var 'i', so it's deferred
                    result[i] = wp.static(values[i])

        return kernel_with_deferred_static

    # Create two kernels with different values but same length
    kernel1 = make_kernel([100, 200])
    kernel2 = make_kernel([999, 888])

    # They should be different kernel objects (different hashes)
    test.assertIsNot(kernel1, kernel2, "Kernels with different static values should be different objects")
    test.assertNotEqual(
        kernel1.module.name,
        kernel2.module.name,
        "Kernels with different static values should have different module names",
    )

    # Verify they produce correct results
    result1 = wp.zeros(2, dtype=int, device=device)
    wp.launch(kernel1, dim=1, inputs=[], outputs=[result1], device=device)
    assert_np_equal(result1.numpy(), np.array([100, 200]))

    result2 = wp.zeros(2, dtype=int, device=device)
    wp.launch(kernel2, dim=1, inputs=[], outputs=[result2], device=device)
    assert_np_equal(result2.numpy(), np.array([999, 888]))

    # Test with same last element but different first element. The hash must
    # capture ALL loop iterations, not just the last one
    kernel3 = make_kernel([100, 999])
    kernel4 = make_kernel([200, 999])
    test.assertIsNot(kernel3, kernel4, "Kernels differing only in non-last elements should be different")
    test.assertNotEqual(kernel3.module.name, kernel4.module.name)

    result3 = wp.zeros(2, dtype=int, device=device)
    wp.launch(kernel3, dim=1, inputs=[], outputs=[result3], device=device)
    assert_np_equal(result3.numpy(), np.array([100, 999]))

    result4 = wp.zeros(2, dtype=int, device=device)
    wp.launch(kernel4, dim=1, inputs=[], outputs=[result4], device=device)
    assert_np_equal(result4.numpy(), np.array([200, 999]))

    # Test with different length to ensure distinct hash from 2-element kernels
    kernel5 = make_kernel([1, 2, 3])
    test.assertIsNot(kernel5, kernel1, "Kernels with different lengths should be different objects")
    test.assertNotEqual(kernel5.module.name, kernel1.module.name)

    result5 = wp.zeros(3, dtype=int, device=device)
    wp.launch(kernel5, dim=1, inputs=[], outputs=[result5], device=device)
    assert_np_equal(result5.numpy(), np.array([1, 2, 3]))

    # Test that identical values reuse the same kernel (hash stability)
    kernel1_dup = make_kernel([100, 200])
    test.assertIs(kernel1_dup, kernel1, "Identical values should reuse the same kernel object")


def test_unique_module_generic_closure_disambiguation(test, device):
    """Verify that different closure-bound funcs should not collide for generic unique kernels.

    This covers the generic/no-overload declaration-time path where module naming
    must incorporate closure-bound function identity.
    """
    kernel_a = _make_unique_writer_kernel(_unique_writer_a)
    kernel_b = _make_unique_writer_kernel(_unique_writer_b)

    test.assertIsNot(kernel_a, kernel_b, "Different closure-bound writer funcs must create different kernels")
    test.assertNotEqual(
        kernel_a.module.name,
        kernel_b.module.name,
        "Different closure-bound writer funcs must create different unique module names",
    )

    with wp.ScopedDevice(device):
        values = wp.array([1, 2, 3], dtype=int)

        writer_a_data = _UniqueWriterAData()
        writer_a_data.out = wp.zeros(3, dtype=int)
        wp.launch(kernel_a, dim=3, inputs=[values, writer_a_data])
        assert_np_equal(writer_a_data.out.numpy(), np.array([2, 3, 4]))

        writer_b_data = _UniqueWriterBData()
        writer_b_data.out = wp.zeros(3, dtype=int)
        wp.launch(kernel_b, dim=3, inputs=[values, writer_b_data])
        assert_np_equal(writer_b_data.out.numpy(), np.array([3, 4, 5]))


def test_unique_module_generic_closure_reuse(test, device):
    """Verify that the same closure-bound func should still be stable and reusable."""
    first_kernel = _make_unique_writer_kernel(_unique_writer_a)
    second_kernel = _make_unique_writer_kernel(_unique_writer_a)

    test.assertIs(first_kernel, second_kernel, "Same closure-bound writer func should reuse kernel object")
    test.assertIs(first_kernel.module, second_kernel.module, "Same closure-bound writer func should reuse module")

    with wp.ScopedDevice(device):
        values = wp.array([4, 5, 6], dtype=int)
        writer_data = _UniqueWriterAData()
        writer_data.out = wp.zeros(3, dtype=int)
        wp.launch(second_kernel, dim=3, inputs=[values, writer_data])
        assert_np_equal(writer_data.out.numpy(), np.array([5, 6, 7]))


def test_unique_module_reuse_does_not_retain_temporary_dependents(test, device):
    """Verify that reusing a unique module must not retain discarded temporary modules."""

    @wp.func
    def _increment_for_unique_reuse(value: int) -> int:
        return value + 1

    values = [7, 11]

    def make_kernel():
        @wp.kernel(module="unique", enable_backward=False)
        def _kernel_with_dependency(out: wp.array[int]):
            tid = wp.tid()
            for i in range(wp.static(len(values))):
                if wp.static(values[i]) == 7:
                    out[tid] = _increment_for_unique_reuse(out[tid])

        return _kernel_with_dependency

    before_dependents = set(_increment_for_unique_reuse.module.dependents)
    kernels = [make_kernel() for _ in range(5)]
    after_dependents = set(_increment_for_unique_reuse.module.dependents)
    new_dependents = after_dependents - before_dependents
    canonical_module = kernels[0].module

    test.assertEqual(len({id(kernel) for kernel in kernels}), 1, "Equivalent unique kernels should reuse one object")
    test.assertEqual({id(kernel.module) for kernel in kernels}, {id(canonical_module)})
    test.assertIn(_increment_for_unique_reuse.module, canonical_module.references)
    test.assertIn(canonical_module, after_dependents)
    test.assertEqual(new_dependents - {canonical_module}, set())

    with wp.ScopedDevice(device):
        out = wp.array([1], dtype=int)
        wp.launch(kernels[-1], dim=1, inputs=[out])
        assert_np_equal(out.numpy(), np.array([2]))


def test_unique_module_nongeneric_closure_disambiguation(test, device):
    """Verify that non-generic closure kernels with different captured functions must get different modules.

    This tests the ModuleHasher path for closure disambiguation independently
    of the generic-kernel salt path (which only applies to generic kernels that
    have no instantiated overloads at declaration time).
    """

    @wp.func
    def _add_ten(x: int) -> int:
        return x + 10

    @wp.func
    def _add_twenty(x: int) -> int:
        return x + 20

    def _make_nongeneric_closure_kernel(helper_func):
        @wp.kernel(module="unique")
        def _nongeneric_closure_kernel(inp: wp.array[int], out: wp.array[int]):
            tid = wp.tid()
            out[tid] = helper_func(inp[tid])

        return _nongeneric_closure_kernel

    kernel_ten = _make_nongeneric_closure_kernel(_add_ten)
    kernel_twenty = _make_nongeneric_closure_kernel(_add_twenty)

    # Different closure bindings must produce different modules
    test.assertIsNot(kernel_ten, kernel_twenty, "Different closure funcs must create different kernels")
    test.assertNotEqual(
        kernel_ten.module.name,
        kernel_twenty.module.name,
        "Different closure funcs must create different module names",
    )

    # Verify correct results
    with wp.ScopedDevice(device):
        inp = wp.array([1, 2, 3], dtype=int)

        out_ten = wp.zeros(3, dtype=int)
        wp.launch(kernel_ten, dim=3, inputs=[inp, out_ten])
        assert_np_equal(out_ten.numpy(), np.array([11, 12, 13]))

        out_twenty = wp.zeros(3, dtype=int)
        wp.launch(kernel_twenty, dim=3, inputs=[inp, out_twenty])
        assert_np_equal(out_twenty.numpy(), np.array([21, 22, 23]))


_CLOSURE_INPUT = np.array([0.5, 1.0, 2.0, 3.0], dtype=np.float32)


def _launch_closure_kernel(kernel, tiled=False):
    x = wp.array(_CLOSURE_INPUT, dtype=float)
    y = wp.zeros_like(x)
    if tiled:
        wp.launch_tiled(kernel, dim=1, inputs=[x, y], block_dim=32)
    else:
        wp.launch(kernel, dim=x.shape, inputs=[x, y])
    return y.numpy()


def _reload_from_kernel_cache(*kernels):
    # Drop the loaded binaries so the next launch reads them back from the kernel cache.
    for kernel in kernels:
        kernel.module.unload()


def test_unique_module_closure_builtin_disambiguation(test, device):
    """Verify that closure variables holding different built-ins must create different modules.

    The kernel source only names the closure variable, so the built-in it holds must
    contribute to the module hash. Otherwise the second kernel reuses the first one's
    module and binary, in memory and in the kernel cache.
    """

    def make_kernel(op):
        @wp.kernel(enable_backward=False, module="unique")
        def closure_builtin_kernel(x: wp.array[float], y: wp.array[float]):
            i = wp.tid()
            y[i] = op(x[i])

        return closure_builtin_kernel

    kernel_sin = make_kernel(wp.sin)
    kernel_cos = make_kernel(wp.cos)

    with wp.ScopedDevice(device):
        assert_np_equal(_launch_closure_kernel(kernel_sin), np.sin(_CLOSURE_INPUT), tol=1e-6)
        assert_np_equal(_launch_closure_kernel(kernel_cos), np.cos(_CLOSURE_INPUT), tol=1e-6)

        test.assertIsNot(kernel_sin, kernel_cos)
        test.assertNotEqual(kernel_sin.module.hash_module(), kernel_cos.module.hash_module())
        test.assertIs(make_kernel(wp.sin), kernel_sin)

        _reload_from_kernel_cache(kernel_sin, kernel_cos)
        assert_np_equal(_launch_closure_kernel(kernel_cos), np.cos(_CLOSURE_INPUT), tol=1e-6)
        assert_np_equal(_launch_closure_kernel(kernel_sin), np.sin(_CLOSURE_INPUT), tol=1e-6)


def test_unique_module_closure_host_function_disambiguation(test, device):
    """Verify that closure variables holding different Warp host functions must create different modules.

    A kernel calls the built-in named after the host function, such as ``wp.matrix_from_cols()``,
    so the built-in must contribute to the module hash.
    """

    def make_kernel(op):
        @wp.kernel(enable_backward=False, module="unique")
        def closure_host_function_kernel(y: wp.array[wp.mat22]):
            i = wp.tid()
            y[i] = op(wp.vec2(1.0, 2.0), wp.vec2(3.0, 4.0))

        return closure_host_function_kernel

    def launch(kernel):
        y = wp.zeros(1, dtype=wp.mat22)
        wp.launch(kernel, dim=1, outputs=[y])
        return y.numpy()[0]

    kernel_cols = make_kernel(wp.matrix_from_cols)
    kernel_rows = make_kernel(wp.matrix_from_rows)

    with wp.ScopedDevice(device):
        assert_np_equal(launch(kernel_cols), np.array([[1.0, 3.0], [2.0, 4.0]]))
        assert_np_equal(launch(kernel_rows), np.array([[1.0, 2.0], [3.0, 4.0]]))

        test.assertIsNot(kernel_cols, kernel_rows)
        test.assertNotEqual(kernel_cols.module.hash_module(), kernel_rows.module.hash_module())
        test.assertIs(make_kernel(wp.matrix_from_cols), kernel_cols)

        _reload_from_kernel_cache(kernel_cols, kernel_rows)
        assert_np_equal(launch(kernel_rows), np.array([[1.0, 2.0], [3.0, 4.0]]))
        assert_np_equal(launch(kernel_cols), np.array([[1.0, 3.0], [2.0, 4.0]]))


def test_unique_module_closure_python_builtin_disambiguation(test, device):
    """Verify that closure variables holding different Python built-ins must create different modules.

    A kernel calls the Warp built-in named after the Python built-in, such as ``min()``.
    """

    def make_kernel(op):
        @wp.kernel(enable_backward=False, module="unique")
        def closure_python_builtin_kernel(x: wp.array[float], y: wp.array[float]):
            i = wp.tid()
            y[i] = op(x[i], 1.0)

        return closure_python_builtin_kernel

    kernel_min = make_kernel(min)
    kernel_max = make_kernel(max)

    with wp.ScopedDevice(device):
        assert_np_equal(_launch_closure_kernel(kernel_min), np.minimum(_CLOSURE_INPUT, 1.0))
        assert_np_equal(_launch_closure_kernel(kernel_max), np.maximum(_CLOSURE_INPUT, 1.0))

        test.assertIsNot(kernel_min, kernel_max)
        test.assertNotEqual(kernel_min.module.hash_module(), kernel_max.module.hash_module())
        test.assertIs(make_kernel(min), kernel_min)

        _reload_from_kernel_cache(kernel_min, kernel_max)
        assert_np_equal(_launch_closure_kernel(kernel_max), np.maximum(_CLOSURE_INPUT, 1.0))
        assert_np_equal(_launch_closure_kernel(kernel_min), np.minimum(_CLOSURE_INPUT, 1.0))


def test_unique_module_tile_map_func_captured_constant(test, device):
    """Verify that a constant captured by a ``wp.func`` passed to ``wp.tile_map()`` must contribute to the module hash.

    Both kernels name the same function, which differs only in the constant it captures. As
    with a direct call, the function must be hashed with its captures.
    """

    def make_kernel(scale):
        @wp.func
        def scaled(x: float) -> float:
            return scale * x

        @wp.kernel(enable_backward=False, module="unique")
        def captured_constant_tile_map_kernel(x: wp.array[float], y: wp.array[float]):
            t = wp.tile_load(x, shape=4)
            wp.tile_store(y, wp.tile_map(scaled, t))

        return captured_constant_tile_map_kernel

    kernel_double = make_kernel(2.0)
    kernel_triple = make_kernel(3.0)

    with wp.ScopedDevice(device):
        assert_np_equal(_launch_closure_kernel(kernel_double, tiled=True), 2.0 * _CLOSURE_INPUT)
        assert_np_equal(_launch_closure_kernel(kernel_triple, tiled=True), 3.0 * _CLOSURE_INPUT)

        test.assertIsNot(kernel_double, kernel_triple)
        test.assertNotEqual(kernel_double.module.hash_module(), kernel_triple.module.hash_module())
        test.assertIs(make_kernel(2.0), kernel_double)

        _reload_from_kernel_cache(kernel_double, kernel_triple)
        assert_np_equal(_launch_closure_kernel(kernel_triple, tiled=True), 3.0 * _CLOSURE_INPUT)
        assert_np_equal(_launch_closure_kernel(kernel_double, tiled=True), 2.0 * _CLOSURE_INPUT)


devices = get_test_devices()

add_function_test(
    TestUniqueModule, "test_unique_module_kernel_object_reuse", test_unique_module_kernel_object_reuse, devices=devices
)
add_function_test(
    TestUniqueModule,
    "test_unique_module_deferred_static_expressions",
    test_unique_module_deferred_static_expressions,
    devices=devices,
)
add_function_test(
    TestUniqueModule,
    "test_unique_module_generic_closure_disambiguation",
    test_unique_module_generic_closure_disambiguation,
    devices=devices,
)
add_function_test(
    TestUniqueModule,
    "test_unique_module_generic_closure_reuse",
    test_unique_module_generic_closure_reuse,
    devices=devices,
)
add_function_test(
    TestUniqueModule,
    "test_unique_module_reuse_does_not_retain_temporary_dependents",
    test_unique_module_reuse_does_not_retain_temporary_dependents,
    devices=devices,
)
add_function_test(
    TestUniqueModule,
    "test_unique_module_nongeneric_closure_disambiguation",
    test_unique_module_nongeneric_closure_disambiguation,
    devices=devices,
)
add_function_test(
    TestUniqueModule,
    "test_unique_module_closure_builtin_disambiguation",
    test_unique_module_closure_builtin_disambiguation,
    devices=devices,
)
add_function_test(
    TestUniqueModule,
    "test_unique_module_closure_host_function_disambiguation",
    test_unique_module_closure_host_function_disambiguation,
    devices=devices,
)
add_function_test(
    TestUniqueModule,
    "test_unique_module_closure_python_builtin_disambiguation",
    test_unique_module_closure_python_builtin_disambiguation,
    devices=devices,
)
add_function_test(
    TestUniqueModule,
    "test_unique_module_tile_map_func_captured_constant",
    test_unique_module_tile_map_func_captured_constant,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
