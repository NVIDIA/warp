# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import os
import tempfile
import types
import unittest

import numpy as np

import warp as wp
import warp.experimental.build
from warp.tests.unittest_utils import add_function_test, get_test_devices


def make_addon(name, native_namespace, *, use_decorator=False):
    """Create an independent Python addon with native value and function bindings."""
    addon = types.ModuleType(name)

    class Color(ctypes.Structure):
        _fields_ = [("value", ctypes.c_int32)]

    addon.Color = wp.experimental.build.add_native_type(
        Color, native_name=f"{native_namespace}::Color", fields={"value": wp.int32}, initializer="aggregate"
    )
    addon.native_name = f"{native_namespace}::scale"
    if use_decorator:
        addon.wp = wp
        addon.native_func = wp.experimental.build.native_func
        exec(
            """\
from __future__ import annotations

@native_func(native_name=native_name)
def scale(value: int) -> int: ...

@native_func(native_name=native_name)
def scale(value: wp.float32) -> wp.float32: ...
""",
            vars(addon),
        )
    else:
        # Execute a direct registration in the addon's module namespace.
        addon.register = wp.experimental.build.add_builtin
        exec('scale = register("scale", {"value": int}, int, native_name=native_name)', vars(addon))
        wp.experimental.build.add_builtin(
            "scale", {"value": wp.float32}, wp.float32, native_name=addon.native_name, module=addon
        )
    addon.read = wp.experimental.build.add_builtin(
        "read", {"color": addon.Color}, wp.int32, native_name=f"{native_namespace}::read", module=addon
    )
    return addon


addon_a = make_addon("warp.tests.external_addon_a", "warp_addon_a")
addon_b = make_addon("warp.tests.external_addon_b", "warp_addon_b", use_decorator=True)
imported_scale = addon_a.scale
missing_addon = types.ModuleType("warp.tests.missing_addon")

wp.experimental.build.add_builtin(
    "add",
    {"a": addon_a.Color, "b": addon_a.Color},
    addon_a.Color,
    native_name="warp_addon_a::add_colors",
    is_global=True,
)

_PREAMBLE = """
namespace warp_addon_a {
struct Color { int value; };
CUDA_CALLABLE inline Color add_colors(Color a, Color b) { return Color{a.value + b.value}; }
CUDA_CALLABLE inline int scale(int value) { return value + 10; }
CUDA_CALLABLE inline float scale(float value) { return value + 30.0f; }
CUDA_CALLABLE inline int read(Color color) { return scale(color.value); }
}
namespace warp_addon_b {
struct Color { int value; };
CUDA_CALLABLE inline int scale(int value) { return value + 20; }
CUDA_CALLABLE inline float scale(float value) { return value + 40.0f; }
CUDA_CALLABLE inline int read(Color color) { return scale(color.value); }
}
"""
_BUILD_OPTIONS = wp.ModuleBuildOptions(extra_cpu_preamble=_PREAMBLE, extra_cuda_preamble=_PREAMBLE)


@wp.func
def apply_operation(operation: wp.Function, value: int):
    """Invoke a scoped external function passed as a callable."""
    return operation(value)


@wp.kernel(module="test_external_namespace_execution", enable_backward=False)
def namespace_kernel(output: wp.array[int]):
    """Exercise scoped operations through module, local, imported, and static aliases."""
    output[0] = addon_a.scale(1)
    output[1] = addon_b.scale(1)
    operation = addon_a.scale
    output[2] = operation(2)
    output[3] = apply_operation(addon_b.scale, 2)
    selected = wp.static(addon_a.scale)
    output[4] = selected(3)
    output[5] = addon_a.read(addon_a.Color(4))
    output[6] = addon_b.read(addon_b.Color(4))
    output[7] = imported_scale(5)
    output[8] = int(addon_a.scale(1.0))
    output[9] = int(addon_b.scale(1.0))
    combined = addon_a.Color(2) + addon_a.Color(3)
    output[10] = combined.value


wp.set_module_options({"extra_build_options": _BUILD_OPTIONS}, module=namespace_kernel.module)


def test_namespace_execution(test, device):
    """Verify scoped operations in ordinary execution and live/saved API Capture replay."""
    expected = [11, 21, 12, 22, 13, 14, 24, 15, 31, 41, 5]
    output = wp.empty(len(expected), dtype=int, device=device)
    wp.launch(namespace_kernel, dim=1, outputs=[output], device=device)
    np.testing.assert_array_equal(output.numpy(), expected)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(namespace_kernel, dim=1, outputs=[output], device=device)
    output.fill_(-1)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(output.numpy(), expected)
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "scoped_operations")
        wp.capture_save(capture.graph, path, outputs={"output": output})
        loaded = wp.capture_load(path, device=device)
        output.fill_(-1)
        loaded.set_param("output", output)
        wp.capture_launch(loaded)
        loaded.get_param("output", output)
        np.testing.assert_array_equal(output.numpy(), expected)


def test_namespace_capture_hash(test, device):
    """Keep captured scoped functions distinct in compiled kernel identities."""

    def make_kernel(operation):
        """Build identical kernel source around the supplied external operation."""

        @wp.kernel(module="unique", enable_backward=False)
        def kernel(output: wp.array[int]):
            """Call the captured scoped operation."""
            output[0] = operation(1)

        wp.set_module_options({"extra_build_options": _BUILD_OPTIONS}, module=kernel.module)
        return kernel

    left = make_kernel(addon_a.scale)
    right = make_kernel(addon_b.scale)
    same = make_kernel(addon_a.scale)
    test.assertNotEqual(left.module.hash_module(), right.module.hash_module())
    test.assertEqual(left.module.hash_module(), same.module.hash_module())
    output = wp.empty(1, dtype=int, device=device)
    for kernel, expected in ((left, 11), (right, 21), (same, 11)):
        wp.launch(kernel, dim=1, outputs=[output], device=device)
        test.assertEqual(output.numpy()[0], expected)


class TestExternalNamespaces(unittest.TestCase):
    def test_explicit_module_matches_inferred_owner(self):
        """Use the same overload set for inferred and explicit module ownership."""
        before = set(vars(wp))
        for owner in (addon_a, addon_a.__name__):
            duplicate = wp.experimental.build.add_builtin(
                "scale", {"value": wp.int32}, wp.int32, module=owner, native_name="warp_addon_a::scale"
            )
            self.assertIs(duplicate, addon_a.scale)
        self.assertEqual(set(vars(wp)), before)
        with self.assertRaisesRegex(RuntimeError, "warp.tests.external_addon_a.scale"):
            wp.experimental.build.add_builtin(
                "scale", {"value": int}, int, module=addon_a, native_name="warp_addon_b::scale"
            )

    def test_registration_owner_validation(self):
        """Reject malformed module names and conflicting owner options."""
        for module in ("", ".addon", "addon.", "addon..child", "not-an-addon", 7, object()):
            with self.subTest(module=module):
                with self.assertRaisesRegex(ValueError, "module must be a Python module or dotted module name"):
                    wp.experimental.build.add_builtin("scale", module=module)
        with self.assertRaisesRegex(ValueError, "module cannot be combined with is_global=True"):
            wp.experimental.build.add_builtin("scale", module=addon_a, is_global=True)
        with self.assertRaisesRegex(TypeError, "is_global must be a bool"):
            wp.experimental.build.add_builtin("scale", is_global=1)

    def test_missing_attribute_does_not_fall_back_to_global_builtin(self):
        """Reject missing addon attributes instead of resolving global Warp builtins."""

        @wp.kernel(module="unique")
        def invalid_kernel(output: wp.array[float]):
            """Attempt to call an absent addon operation with a global builtin name."""
            output[0] = missing_addon.sin(1.0)

        output = wp.empty(1, dtype=float, device="cpu")
        with self.assertRaisesRegex(wp.WarpCodegenAttributeError, "Could not find function"):
            wp.launch(invalid_kernel, dim=1, outputs=[output], device="cpu")


add_function_test(
    TestExternalNamespaces, "test_namespace_execution", test_namespace_execution, devices=get_test_devices()
)
add_function_test(
    TestExternalNamespaces, "test_namespace_capture_hash", test_namespace_capture_hash, devices=get_test_devices()
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
