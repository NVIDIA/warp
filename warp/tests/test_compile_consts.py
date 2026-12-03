# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import warp as wp
import warp.tests.aux_test_compile_consts_dummy
from warp._src.codegen import codegen_func_forward
from warp.tests.unittest_utils import *

LOCAL_ONE = wp.constant(1)

SQRT3_OVER_3 = wp.constant(0.57735026919)
UNIT_VEC = wp.constant(wp.vec3(SQRT3_OVER_3, SQRT3_OVER_3, SQRT3_OVER_3))
ONE_FP16 = wp.constant(wp.float16(1.0))
TEST_BOOL = wp.constant(True)

SHADOWED_GLOBAL = wp.constant(17)


class Foobar:
    ONE = wp.constant(1)
    TWO = wp.constant(2)


@wp.kernel
def test_bool():
    if TEST_BOOL:
        expect_eq(1.0, 1.0)
    else:
        expect_eq(1.0, -1.0)


@wp.kernel
def test_int(a: int):
    if Foobar.ONE > 0:
        a = 123 + Foobar.TWO + warp.tests.aux_test_compile_consts_dummy.MINUS_ONE
    else:
        a = 456 + LOCAL_ONE
    expect_eq(a, 124)


@wp.kernel
def test_float(x: float):
    x = SQRT3_OVER_3
    for i in range(3):
        expect_eq(UNIT_VEC[i], x)

    approx_one = wp.dot(UNIT_VEC, UNIT_VEC)
    expect_near(approx_one, 1.0, 1e-6)

    # test casting
    expect_near(wp.float32(ONE_FP16), 1.0, 1e-6)


def test_closure_capture(test, device):
    def make_closure_kernel(cst):
        def closure_kernel_fn(expected: int):
            wp.expect_eq(cst, expected)

        return wp.Kernel(func=closure_kernel_fn)

    one_closure = make_closure_kernel(Foobar.ONE)
    two_closure = make_closure_kernel(Foobar.TWO)

    wp.launch(one_closure, dim=(1), inputs=[1], device=device)
    wp.launch(two_closure, dim=(1), inputs=[2], device=device)


def test_closure_precedence(test, device):
    """Verify that closure constants take precedence over globals."""

    SHADOWED_GLOBAL = wp.constant(42)

    @wp.kernel(module="unique")
    def closure_kernel():
        wp.expect_eq(SHADOWED_GLOBAL, 42)

    wp.launch(closure_kernel, dim=1, device=device)


CAPTURED_TRANSFORM = wp.transform(wp.vec3(1.0, 2.0, 3.0), wp.quat(0.1, 0.2, 0.3, 0.9))
CAPTURED_VEC = wp.vec3(1.0, 2.0, 3.0)
CAPTURED_QUAT = wp.quat(0.1, 0.2, 0.3, 0.9)


@wp.func
def captured_rotation_x():
    return CAPTURED_TRANSFORM.q[0]


@wp.kernel(module="unique")
def captured_attribute_kernel(out: wp.array[float], out_vec: wp.array[wp.vec3]):
    out[0] = CAPTURED_TRANSFORM.q[0]
    out[1] = CAPTURED_TRANSFORM.q[3]
    out[2] = CAPTURED_TRANSFORM.p[2]
    out[3] = CAPTURED_VEC.z
    out[4] = CAPTURED_QUAT.w
    out[5] = wp.static(CAPTURED_TRANSFORM).q[1]
    out[6] = captured_rotation_x()
    out_vec[0] = wp.vec3(CAPTURED_VEC.y)
    out_vec[1] = CAPTURED_TRANSFORM.p


def test_captured_value_attribute_access(test, device):
    """Verify attribute access on captured vector, quaternion, and transform values reads the component."""

    out = wp.zeros(7, dtype=float, device=device)
    out_vec = wp.zeros(2, dtype=wp.vec3, device=device)
    wp.launch(captured_attribute_kernel, dim=1, inputs=[out, out_vec], device=device)

    assert_np_equal(out.numpy(), np.array([0.1, 0.9, 3.0, 3.0, 0.9, 0.2, 0.1], dtype=np.float32))
    assert_np_equal(out_vec.numpy(), np.array([[2.0, 2.0, 2.0], [1.0, 2.0, 3.0]], dtype=np.float32))

    local_transform = wp.transform(wp.vec3(4.0, 5.0, 6.0), wp.quat(0.4, 0.3, 0.2, 0.1))

    @wp.kernel(module="unique")
    def closure_kernel(out: wp.array[float]):
        out[0] = local_transform.q[2]
        out[1] = local_transform.p[0]

    out = wp.zeros(2, dtype=float, device=device)
    wp.launch(closure_kernel, dim=1, inputs=[out], device=device)
    assert_np_equal(out.numpy(), np.array([0.2, 4.0], dtype=np.float32))


def test_captured_value_unknown_attribute(test, device):
    """Verify unknown attributes on captured values raise a clear error."""

    @wp.kernel(module="unique")
    def unknown_attribute_kernel(out: wp.array[float]):
        out[0] = CAPTURED_VEC.foo

    out = wp.zeros(1, dtype=float, device=device)
    with test.assertRaisesRegex(AttributeError, r"`foo` is not an attribute of"):
        wp.launch(unknown_attribute_kernel, dim=1, inputs=[out], device=device)


@wp.struct
class CapturedInner:
    scale: wp.float64
    offset: wp.vec2


@wp.struct
class CapturedOuter:
    inner: CapturedInner
    flag: wp.int32


@wp.func
def captured_outer_flag(o: CapturedOuter):
    return o.flag


def test_captured_struct_field_access(test, device):
    """Verify fields of struct values passed through wp.static() keep their declared types."""

    params = CapturedOuter()
    params.inner.scale = 0.1
    params.inner.offset = wp.vec2(-1.0, 4.0)
    params.flag = 7

    @wp.kernel(module="unique")
    def struct_field_kernel(scale: wp.array[wp.float64], offset: wp.array[wp.vec2], flag: wp.array[int]):
        scale[0] = wp.static(params).inner.scale
        offset[0] = wp.static(params).inner.offset
        # passing the struct to a function registers its type with the module
        flag[0] = captured_outer_flag(wp.static(params)) + wp.static(params).flag

    scale = wp.zeros(1, dtype=wp.float64, device=device)
    offset = wp.zeros(1, dtype=wp.vec2, device=device)
    flag = wp.zeros(1, dtype=int, device=device)
    wp.launch(struct_field_kernel, dim=1, inputs=[scale, offset, flag], device=device)

    # 0.1 is not exactly representable in float32, so this also checks the field keeps its float64 type
    test.assertEqual(scale.numpy()[0], 0.1)
    assert_np_equal(offset.numpy()[0], np.array([-1.0, 4.0], dtype=np.float32))
    test.assertEqual(flag.numpy()[0], 14)


@wp.struct
class CapturedScalars:
    enabled: wp.bool
    object_handle: wp.handle
    limit: wp.float64


def test_captured_struct_scalar_field_types(test, device):
    """Verify Boolean, handle, and typed infinite fields of struct values passed through wp.static()."""

    params = CapturedScalars()
    params.enabled = 1
    params.object_handle = 123
    params.limit = wp.float64(math.inf)

    # the unused argument registers the struct type with the module
    @wp.kernel(module="unique")
    def scalar_field_kernel(
        enabled: wp.array[wp.bool],
        object_handle: wp.array[wp.uint64],
        limit: wp.array[wp.float64],
        registered: CapturedScalars,
    ):
        enabled[0] = wp.static(params).enabled
        object_handle[0] = wp.static(params).object_handle
        limit[0] = wp.static(params).limit

    enabled = wp.zeros(1, dtype=wp.bool, device=device)
    object_handle = wp.zeros(1, dtype=wp.uint64, device=device)
    limit = wp.zeros(1, dtype=wp.float64, device=device)
    wp.launch(scalar_field_kernel, dim=1, inputs=[enabled, object_handle, limit, params], device=device)

    test.assertTrue(enabled.numpy()[0])
    test.assertEqual(object_handle.numpy()[0], 123)
    test.assertEqual(limit.numpy()[0], math.inf)


def test_captured_scalar_type_identity(test, device):
    """Dispatch equal-byte captures by their scalar types."""

    @wp.func
    def select(value: int):
        return 1

    @wp.func
    def select(value: float):
        return 2

    def make_kernel(captured):
        @wp.kernel(module="unique", enable_backward=False)
        def kernel(output: wp.array[int]):
            output[0] = select(captured)

        return kernel

    # These values have the same 32-bit representation.
    output = wp.empty(1, dtype=int, device=device)
    for captured, expected in ((1073741824, 1), (2.0, 2)):
        wp.launch(make_kernel(captured), dim=1, outputs=[output], device=device)
        test.assertEqual(output.numpy()[0], expected)


def test_captured_scalar_subclass(test, device):
    """Allow scalar subclasses in captures removed by static evaluation."""

    class LabeledInt(wp.int32):
        pass

    class LabeledHalf(wp.float16):
        pass

    def make_kernel(captured):
        @wp.kernel(module="unique", enable_backward=False)
        def kernel(output: wp.array[int]):
            if wp.static(False):
                output[0] = captured
            output[0] = 7

        return kernel

    output = wp.empty(1, dtype=int, device=device)
    for dtype in (LabeledInt, LabeledHalf):
        with test.subTest(dtype=dtype):
            output.fill_(-1)
            wp.launch(make_kernel(dtype(3)), dim=1, outputs=[output], device=device)
            test.assertEqual(output.numpy()[0], 7)


def test_hash_global_capture(test, device):
    """Verify that global variables are included in the module hash."""

    a = 0
    wp.launch(test_int, (1,), inputs=[a], device=device)


def test_hash_redefine_kernel(test, device):
    """Invalidate the module hash after redefining a kernel."""

    @wp.kernel
    def test_function(data: wp.array[wp.float32]):
        i = wp.tid()
        data[i] = TEST_CONSTANT

    TEST_CONSTANT = wp.constant(1.0)

    test_array = wp.empty(1, dtype=wp.float32, device=device)
    wp.launch(test_function, (1,), inputs=[test_array], device=device)
    test.assertEqual(test_array.numpy()[0], 1.0)

    module_hash_0 = wp.get_module(test_function.__module__).hash_module()

    @wp.kernel
    def test_function(data: wp.array[wp.float32]):
        i = wp.tid()
        data[i] = TEST_CONSTANT

    TEST_CONSTANT = wp.constant(2.0)

    wp.launch(test_function, (1,), inputs=[test_array], device=device)
    test.assertEqual(test_array.numpy()[0], 2.0)

    module_hash_1 = wp.get_module(test_function.__module__).hash_module()

    test.assertNotEqual(module_hash_0, module_hash_1)


def test_hash_redefine_constant_only(test, device):
    """Include referenced constant values in the module hash."""

    @wp.kernel
    def test_function(data: wp.array[wp.float32]):
        i = wp.tid()
        data[i] = TEST_CONSTANT

    TEST_CONSTANT = wp.constant(1.0)

    test_array = wp.empty(1, dtype=wp.float32, device=device)
    wp.launch(test_function, (1,), inputs=[test_array], device=device)
    test.assertEqual(test_array.numpy()[0], 1.0)

    module_hash_0 = wp.get_module(test_function.__module__).hash_module()

    TEST_CONSTANT = wp.constant(2.0)
    module_hash_1 = wp.get_module(test_function.__module__).hash_module()
    test.assertNotEqual(module_hash_0, module_hash_1, "Module hashes should be different if TEST_CONSTANT is changed.")

    TEST_CONSTANT = wp.constant(1.0)
    module_hash_2 = wp.get_module(test_function.__module__).hash_module()
    test.assertEqual(module_hash_0, module_hash_2, "Module hashes should be the same if TEST_CONSTANT is the same.")


def test_hash_shadowed_var(test, device):
    """Ensure shadowed variables are omitted from the module hash."""

    TEST_CONSTANT_SHADOW_0 = wp.constant(1.0)
    TEST_CONSTANT_SHADOW_1 = wp.constant(1.0)
    TEST_CONSTANT_SHADOW_2 = wp.constant(1.0)

    @wp.kernel
    def test_function(data: wp.array[wp.float32]):
        i = wp.tid()
        TEST_CONSTANT_SHADOW_0 = 2.0
        TEST_CONSTANT_SHADOW_1, TEST_CONSTANT_SHADOW_2 = 4.0, 8.0
        data[i] = TEST_CONSTANT_SHADOW_0 + TEST_CONSTANT_SHADOW_1 + TEST_CONSTANT_SHADOW_2

    test_array = wp.empty(1, dtype=wp.float32, device=device)
    wp.launch(test_function, (1,), inputs=[test_array], device=device)
    test.assertEqual(test_array.numpy()[0], 14.0)

    module_hash_0 = wp.get_module(test_function.__module__).hash_module()

    TEST_CONSTANT_SHADOW_0 = wp.constant(0.0)
    TEST_CONSTANT_SHADOW_1 = wp.constant(0.0)
    TEST_CONSTANT_SHADOW_2 = wp.constant(0.0)
    module_hash_1 = wp.get_module(test_function.__module__).hash_module()
    test.assertEqual(module_hash_0, module_hash_1, "Module hashes should be the same since all constants are shadowed.")


def test_uint32_large_constant(test, device):
    """Test that uint32 literals in [2**31, 2**32) emit unsigned constants without int32 narrowing."""

    @wp.kernel
    def uint32_large_const_kernel(data: wp.array[wp.uint32]):
        i = wp.tid()
        if i == 0:
            data[0] = wp.uint32(0x80000000)
            data[1] = wp.uint32(0x9E3779B1)
            data[2] = wp.uint32(0xFFFFFFFF)
            data[3] = wp.uint32(-1)

    arr = wp.zeros(4, dtype=wp.uint32, device=device)
    wp.launch(uint32_large_const_kernel, dim=1, inputs=[arr], device=device)
    np.testing.assert_array_equal(
        arr.numpy(),
        np.array([0x80000000, 0x9E3779B1, 0xFFFFFFFF, 0xFFFFFFFF], dtype=np.uint32),
    )

    uint32_large_const_kernel.adj.build(builder=None)
    source = codegen_func_forward(uint32_large_const_kernel.adj, func_type="kernel", device="cpu")
    test.assertIn("2147483648u", source)
    test.assertIn("2654435761u", source)
    test.assertIn("4294967295u", source)
    test.assertNotIn("= 2147483648;", source)
    test.assertNotIn("= 2654435761;", source)
    test.assertNotIn("= 4294967295;", source)


def test_uint64_large_constant(test, device):
    """Test that uint64 literals larger than uint32 max are not truncated."""

    @wp.kernel
    def uint64_large_const_kernel(data: wp.array[wp.uint64]):
        i = wp.tid()
        h = data[i]
        h = h * wp.uint64(0xFF51AFD7ED558CCD)
        data[i] = h

    arr = wp.array([wp.uint64(1)], dtype=wp.uint64, device=device)
    wp.launch(uint64_large_const_kernel, dim=1, inputs=[arr], device=device)
    result = arr.numpy()[0]
    test.assertEqual(result, 0xFF51AFD7ED558CCD, f"Expected 0xFF51AFD7ED558CCD, got {hex(result)}")


def test_float64_precision(test, device):
    """Test that float64 literals are not truncated to float32 precision."""

    @wp.kernel
    def float64_precision_kernel(data: wp.array[wp.float64]):
        i = wp.tid()
        x = data[i]
        x = x + wp.float64(3.141592653589793)
        data[i] = x

    arr = wp.array([0.0], dtype=wp.float64, device=device)
    wp.launch(float64_precision_kernel, dim=1, inputs=[arr], device=device)
    result = arr.numpy()[0]
    # float32(3.141592653589793) == 3.1415927410125732 (loses precision)
    # float64 should preserve the full value
    test.assertEqual(result, 3.141592653589793, f"Expected 3.141592653589793, got {result!r}")


def test_float64_wp_pi(test, device):
    """Test that wp.PI preserves full float64 precision through wp.float64()."""

    @wp.kernel
    def wp_pi_kernel(data: wp.array[wp.float64]):
        i = wp.tid()
        pi = wp.float64(wp.PI)
        data[i] = pi + wp.float64(1.0)

    arr = wp.array([0.0], dtype=wp.float64, device=device)
    wp.launch(wp_pi_kernel, dim=1, inputs=[arr], device=device)
    result = arr.numpy()[0]
    expected = 3.14159265358979323846 + 1.0
    test.assertEqual(result, expected, f"Expected {expected!r}, got {result!r}")


def test_int64_negative(test, device):
    """Test that negative int64 literals preserve precision."""

    @wp.kernel
    def int64_neg_kernel(data: wp.array[wp.int64]):
        i = wp.tid()
        data[i] = wp.int64(-9223372036854775807)

    arr = wp.array([wp.int64(0)], dtype=wp.int64, device=device)
    wp.launch(int64_neg_kernel, dim=1, inputs=[arr], device=device)
    result = arr.numpy()[0]
    test.assertEqual(result, -9223372036854775807, f"Expected -9223372036854775807, got {result}")


def test_scalar_constructor_edge_cases(test, device):
    """Test wp.INF, wp.NAN, and -wp.INF through scalar constructors."""

    @wp.kernel
    def special_float_kernel(
        inf_data: wp.array[wp.float64],
        nan_data: wp.array[wp.float64],
        neg_inf_data: wp.array[wp.float64],
    ):
        i = wp.tid()
        inf_data[i] = wp.float64(wp.INF)
        nan_data[i] = wp.float64(wp.NAN)
        neg_inf_data[i] = wp.float64(-wp.INF)

    inf_arr = wp.array([0.0], dtype=wp.float64, device=device)
    nan_arr = wp.array([0.0], dtype=wp.float64, device=device)
    neg_inf_arr = wp.array([0.0], dtype=wp.float64, device=device)
    wp.launch(special_float_kernel, dim=1, inputs=[inf_arr, nan_arr, neg_inf_arr], device=device)
    test.assertEqual(inf_arr.numpy()[0], math.inf)
    test.assertTrue(math.isnan(nan_arr.numpy()[0]))
    test.assertEqual(neg_inf_arr.numpy()[0], -math.inf)


def test_float64_from_large_int(test, device):
    """Test that float64(large_int) preserves precision for ints beyond float32 range."""

    @wp.kernel
    def float64_large_int_kernel(data: wp.array[wp.float64]):
        i = wp.tid()
        # 2**53 - 1 = 9007199254740991, the largest integer exactly representable in float64.
        # float32 cannot represent this exactly (float32 max exact int is 2**24).
        data[i] = wp.float64(9007199254740991)

    arr = wp.array([0.0], dtype=wp.float64, device=device)
    wp.launch(float64_large_int_kernel, dim=1, inputs=[arr], device=device)
    result = arr.numpy()[0]
    test.assertEqual(result, 9007199254740991.0, f"Expected 9007199254740991.0, got {result!r}")


def test_negative_constant_codegen(test, device):
    """Verify negative float/int constants emit as negative literals in C++."""

    @wp.kernel
    def neg_codegen_kernel(
        f64_data: wp.array[wp.float64],
        i64_data: wp.array[wp.int64],
    ):
        i = wp.tid()
        f64_data[i] = wp.float64(-1.5)
        i64_data[i] = wp.int64(-42)

    f64_arr = wp.array([0.0], dtype=wp.float64, device=device)
    i64_arr = wp.array([wp.int64(0)], dtype=wp.int64, device=device)
    wp.launch(neg_codegen_kernel, dim=1, inputs=[f64_arr, i64_arr], device=device)

    neg_codegen_kernel.adj.build(builder=None)
    source = codegen_func_forward(neg_codegen_kernel.adj, func_type="kernel", device="cpu")

    # Negative values must appear as literal negative constants
    test.assertIn("-1.5", source, "float64(-1.5) should emit as a negative literal")
    test.assertIn("-42ll", source, "int64(-42) should emit as a negative literal")

    # There must be no neg() call for these constants
    test.assertNotIn("neg(", source, "Negative constants should not generate neg() calls")


class TestConstants(unittest.TestCase):
    def test_constant_math(self):
        """Test arithmetic with Python-defined constants in Python scope."""

        twopi = wp.pi * 2.0
        self.assertEqual(twopi, math.pi * 2.0)

    def test_uint32_large_literal_cpu_no_warnings(self):
        """Test that compiling a CPU kernel with uint32 literals >= 2**31 emits no compiler warnings."""
        if not wp.is_cpu_available():
            self.skipTest("Requires CPU support")

        source_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        kernel_src = (
            "import sys\n"
            "sys.path.insert(0, sys.argv[2])\n"
            "import warp as wp\n"
            "wp.config.kernel_cache_dir = sys.argv[1]\n"
            "@wp.kernel\n"
            "def literal_kernel(out: wp.array[wp.uint32]):\n"
            "    out[0] = wp.uint32(0x80000000)\n"
            "    out[1] = wp.uint32(0x9E3779B1)\n"
            "out = wp.zeros(2, dtype=wp.uint32, device='cpu')\n"
            "wp.launch(literal_kernel, 1, [out], device='cpu')\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = os.path.join(tmpdir, "check_uint32_warnings.py")
            cache_dir = os.path.join(tmpdir, "cache")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(kernel_src)
            proc = subprocess.run(
                [sys.executable, script_path, cache_dir, source_root],
                capture_output=True,
                text=True,
                check=False,
            )

        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertNotIn("-Wconstant-conversion", proc.stderr)
        self.assertNotIn("warning:", proc.stderr)


a = 0
x = 0.0

devices = get_test_devices()

add_kernel_test(TestConstants, test_bool, dim=1, inputs=[], devices=devices)
add_kernel_test(TestConstants, test_int, dim=1, inputs=[a], devices=devices)
add_kernel_test(TestConstants, test_float, dim=1, inputs=[x], devices=devices)

add_function_test(TestConstants, "test_closure_capture", test_closure_capture, devices=devices)
add_function_test(TestConstants, "test_closure_precedence", test_closure_precedence, devices=devices)
add_function_test(
    TestConstants, "test_captured_value_attribute_access", test_captured_value_attribute_access, devices=devices
)
add_function_test(
    TestConstants, "test_captured_value_unknown_attribute", test_captured_value_unknown_attribute, devices=devices
)
add_function_test(
    TestConstants, "test_captured_struct_field_access", test_captured_struct_field_access, devices=devices
)
add_function_test(
    TestConstants,
    "test_captured_struct_scalar_field_types",
    test_captured_struct_scalar_field_types,
    devices=devices,
)
add_function_test(
    TestConstants, "test_captured_scalar_type_identity", test_captured_scalar_type_identity, devices=devices
)
add_function_test(TestConstants, "test_captured_scalar_subclass", test_captured_scalar_subclass, devices=devices)
add_function_test(TestConstants, "test_hash_global_capture", test_hash_global_capture, devices=devices)
add_function_test(TestConstants, "test_hash_redefine_kernel", test_hash_redefine_kernel, devices=devices)
add_function_test(TestConstants, "test_hash_redefine_constant_only", test_hash_redefine_constant_only, devices=devices)
add_function_test(TestConstants, "test_hash_shadowed_var", test_hash_shadowed_var, devices=devices)
add_function_test(TestConstants, "test_uint32_large_constant", test_uint32_large_constant, devices=devices)
add_function_test(TestConstants, "test_uint64_large_constant", test_uint64_large_constant, devices=devices)
add_function_test(TestConstants, "test_float64_precision", test_float64_precision, devices=devices)
add_function_test(TestConstants, "test_float64_wp_pi", test_float64_wp_pi, devices=devices)
add_function_test(TestConstants, "test_int64_negative", test_int64_negative, devices=devices)
add_function_test(
    TestConstants, "test_scalar_constructor_edge_cases", test_scalar_constructor_edge_cases, devices=devices
)
add_function_test(TestConstants, "test_float64_from_large_int", test_float64_from_large_int, devices=devices)
add_function_test(TestConstants, "test_negative_constant_codegen", test_negative_constant_codegen, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
