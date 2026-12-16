# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc
import importlib
import importlib as imp
import os
import runpy
import sys
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest import mock

import numpy as np

import warp as wp
import warp.tests.aux_test_class_kernel

# dummy modules used for testing reload with dependencies
import warp.tests.aux_test_dependent as test_dependent
import warp.tests.aux_test_dependent_local as test_dependent_local
import warp.tests.aux_test_module_unload as aux_module_unload
import warp.tests.aux_test_reference as test_reference
import warp.tests.aux_test_reference_reference as test_reference_reference
import warp.tests.aux_test_square as test_square
from warp.tests.aux_test_class_kernel import ClassKernelTest
from warp.tests.unittest_utils import *


def reload_module(module):
    """Reload ``module`` after clearing its cached ``.pyc`` file.

    Clearing the ``.pyc`` file is a necessary workaround for ``importlib.reload`` to work as expected when run from
    within Kit.
    """
    cache_file = importlib.util.cache_from_source(module.__file__)
    if os.path.exists(cache_file):
        os.remove(cache_file)
    importlib.reload(module)


def test_redefine(test, device):
    # --------------------------------------------
    # first pass

    @wp.kernel
    def basic(x: wp.array[float]):
        tid = wp.tid()

        x[tid] = float(tid) * 1.0

    n = 32

    x = wp.zeros(n, dtype=float, device=device)

    wp.launch(kernel=basic, dim=n, inputs=[x], device=device)

    # --------------------------------------------
    # redefine kernel, should trigger a recompile

    @wp.kernel
    def basic(x: wp.array[float]):
        tid = wp.tid()

        x[tid] = float(tid) * 2.0

    y = wp.zeros(n, dtype=float, device=device)

    wp.launch(kernel=basic, dim=n, inputs=[y], device=device)

    assert_np_equal(np.arange(0, n, 1), x.numpy())
    assert_np_equal(np.arange(0, n, 1) * 2.0, y.numpy())


def test_redefine_command(test, device):
    """Verify executable modules are retained correctly.

    A module can have multiple executable versions in use if something still holds a reference to them.
    """

    @wp.kernel
    def k(value: int):
        wp.expect_eq(value, 17)

    # record a command
    cmd1 = wp.launch(k, dim=1, inputs=[17], device=device, record_cmd=True)
    cmd1.launch()

    # redefine the kernel, triggering module reload
    @wp.kernel
    def k(value: int):
        wp.expect_eq(value, 42)

    # re-record the command
    cmd2 = wp.launch(k, dim=1, inputs=[42], device=device, record_cmd=True)
    cmd2.launch()

    # previous command should still work
    cmd1.launch()


square_two = """# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import warp as wp


@wp.func
def sqr(x: float):
    return x * x


@wp.kernel
def kern(expect: float):
    wp.expect_eq(sqr(2.0), expect)


def run(expect, device):
    wp.launch(kern, dim=1, inputs=[expect], device=device)
    wp.synchronize_device(device)
"""

square_four = """# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import warp as wp


@wp.func
def multiply(x: float):
    return x * x


@wp.kernel
def kern(expect: float):
    wp.expect_eq(multiply(4.0), expect)


def run(expect, device):
    wp.launch(kern, dim=1, inputs=[expect], device=device)
    wp.synchronize_device(device)
"""


def test_reload(test, device):
    # write out the module python and import it
    f = open(os.path.abspath(os.path.join(os.path.dirname(__file__), "aux_test_square.py")), "w")
    f.writelines(square_two)
    f.flush()
    f.close()

    reload_module(test_square)
    test_square.run(expect=4.0, device=device)  # 2*2=4

    f = open(os.path.abspath(os.path.join(os.path.dirname(__file__), "aux_test_square.py")), "w")
    f.writelines(square_four)
    f.flush()
    f.close()

    # reload module, this should trigger all of the funcs / kernels to be updated
    reload_module(test_square)
    test_square.run(expect=16.0, device=device)  # 4*4 = 16


def test_reload_class(test, device):
    def test_func():
        imp.reload(warp.tests.aux_test_class_kernel)

        ctest = ClassKernelTest(device)
        expected = np.zeros((10, 3, 3), dtype=np.float32)
        expected[:] = np.eye(3)
        assert_np_equal(expected, ctest.identities.numpy())

    test_func()
    test_func()


template_ref = """# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# This file is used to test reloading module references.

import warp as wp
import warp.tests.aux_test_reference_reference as refref


@wp.func
def magic():
    return {} * refref.more_magic()
"""

template_refref = """# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# This file is used to test reloading module references.

import warp as wp


@wp.func
def more_magic():
    return {}
"""


def test_reload_references(test, device):
    path_ref = os.path.abspath(os.path.join(os.path.dirname(__file__), "aux_test_reference.py"))
    path_refref = os.path.abspath(os.path.join(os.path.dirname(__file__), "aux_test_reference_reference.py"))

    # rewrite both dependency modules and reload them
    with open(path_ref, "w") as f:
        f.writelines(template_ref.format(1.0))
    importlib.reload(test_reference)

    with open(path_refref, "w") as f:
        f.writelines(template_refref.format(1.0))
    importlib.reload(test_reference_reference)

    test_dependent.run(expect=1.0, device=device)  # 1 * 1 = 1

    # rewrite and reload the first dependency module
    with open(path_ref, "w") as f:
        f.writelines(template_ref.format(2.0))
    importlib.reload(test_reference)

    test_dependent.run(expect=2.0, device=device)  # 2 * 1 = 1

    # rewrite and reload the second dependency module
    with open(path_refref, "w") as f:
        f.writelines(template_refref.format(2.0))
    importlib.reload(test_reference_reference)

    test_dependent.run(expect=4.0, device=device)  # 2 * 2 = 4


def test_reference_through_local(test, device):
    """Verify a kernel-local function binding registers a module dependency for reload invalidation.

    A function bound to a kernel-local (``f = ref.magic``) or to several locals via tuple unpacking
    (``f, g = ref.a, ref.b``) must still register a dependency on the module(s) that define them, so reloading those
    modules invalidates this kernel just as a direct call would. See ``Module._find_references``.
    """

    # Building the dependent module scans its kernels for references.
    test_dependent_local.kern.module.get_module_hash()

    references = test_dependent_local.kern.module.references
    ref_module = test_reference.magic.module
    refref_module = test_reference_reference.more_magic.module
    # `f = ref.magic` records the single-binding dependency.
    test.assertIn(ref_module, references, "single local-bound function should register its module dependency")
    # `f, g = ref.magic, refref.more_magic` records the tuple-binding dependency on the second module.
    test.assertIn(refref_module, references, "tuple local-bound functions should register each module dependency")


def test_graph_launch_after_module_reload(test, device):
    @wp.kernel
    def foo(a: wp.array[int]):
        a[0] = 42

    with wp.ScopedDevice(device):
        a = wp.zeros(1, dtype=int)

        # preload module before graph capture
        wp.load_module(device=device)

        # capture a launch
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.launch(foo, dim=1, inputs=[a])

        # unload the module
        foo.module.unload()

        # launch previously captured graph
        wp.capture_launch(capture.graph)

        test.assertEqual(a.numpy()[0], 42)


def test_module_unload_during_graph_capture(test, device):
    @wp.kernel
    def foo(a: wp.array[int]):
        a[0] = 42

    # preload module before graph capture
    wp.load_module(device=device)

    # Load another module whose kernel is also captured, so unloading it
    # during capture exercises the retention path (on CPU, the APIC state
    # holds raw function pointers into the module's loaded object; on CUDA,
    # the captured graph retains the module_exec).
    other_module = wp.get_module(aux_module_unload.__name__)
    other_module.load(device)

    with wp.ScopedDevice(device):
        a = wp.zeros(1, dtype=int)

        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.launch(foo, dim=1, inputs=[a])
            wp.launch(aux_module_unload.k, dim=1, inputs=[])

            # Unloading a module whose kernel was captured should be deferred
            # until the graph is destroyed. The graph retains module_execs.
            other_module.unload()

        wp.capture_launch(capture.graph)

        test.assertEqual(a.numpy()[0], 42)


devices = get_test_devices()
cuda_devices = get_cuda_test_devices()
devices_with_cuda_graph_module_load = get_test_devices_with_cuda_graph_module_load()


class TestReload(unittest.TestCase):
    def test_unique_builtin_namespace_lifetime(self):
        """Release a dynamic module's globals when its last unique kernel is dropped."""
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "plugin.py"
            source.write_text(
                "import warp as wp\n"
                "class PluginState: pass\n"
                "state = PluginState()\n"
                "@wp.kernel(module='unique')\n"
                "def apply(out: wp.array[int]):\n"
                "    out[0] = min(1, 2)\n"
            )
            first = runpy.run_path(str(source))
            second = runpy.run_path(str(source))
            state = weakref.ref(first["state"])
            self.assertIsNot(first["apply"], second["apply"])
            del first
            gc.collect()
            self.assertIsNone(state())
            self.assertIs(wp.get_module(second["apply"].module.name), second["apply"].module)

    def test_forward_global_overrides_builtin(self):
        """Keep unqualified calls bound to the globals of the defining Python module."""
        source = """import warp as wp
def make():
    @wp.kernel(module={module!r}, enable_backward=False)
    def run(out: wp.array[int]):
        out[0] = min(1, 2)
    return run
first, second = make(), make()
@wp.func
def min(a: int, b: int):
    return a + b + {offset}
"""
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(sys, "path", [directory, *sys.path]):
            output = wp.zeros(1, dtype=int, device="cpu")
            for module in (None, "unique"):
                for offset in (10, 20):
                    with self.subTest(module=module, offset=offset):
                        name = f"warp_forward_min_{module}_{offset}"
                        (Path(directory) / f"{name}.py").write_text(source.format(module=module, offset=offset))
                        addon = importlib.import_module(name)
                        self.addCleanup(sys.modules.pop, name, None)
                        if module == "unique":
                            self.assertIs(addon.first, addon.second)
                        wp.launch(addon.first, dim=1, outputs=[output], device="cpu")
                        self.assertEqual(output.numpy()[0], 3 + offset)

    def test_late_unique_helper_reload(self):
        """Invalidate a compiled kernel when its forward-defined helper is reloaded."""
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(sys, "path", [directory, *sys.path]):
            source = Path(directory) / "warp_test_late_unique_addon.py"
            source.write_text("import warp as wp\n")
            addon = importlib.import_module(source.stem)
            self.addCleanup(sys.modules.pop, source.stem, None)

            @wp.kernel(module="unique", enable_backward=False)
            def kernel(output: wp.array[int]):
                output[0] = addon.operation(1)

            output = wp.empty(1, dtype=int, device="cpu")
            for increment in (1, 11):
                source.write_text(f"import warp as wp\n@wp.func\ndef operation(x: int):\n    return x + {increment}\n")
                reload_module(addon)
                wp.launch(kernel, dim=1, outputs=[output], device="cpu")
                self.assertEqual(output.numpy()[0], 1 + increment)


add_function_test(TestReload, "test_redefine", test_redefine, devices=devices)
add_function_test(TestReload, "test_redefine_command", test_redefine_command, devices=devices)
add_function_test(TestReload, "test_reload", test_reload, devices=devices)
add_function_test(TestReload, "test_reload_class", test_reload_class, devices=devices)
# TODO: test_reload_references sometimes has issues running on cuda:1
add_function_test(TestReload, "test_reload_references", test_reload_references, devices=get_test_devices("basic"))
add_function_test(
    TestReload, "test_reference_through_local", test_reference_through_local, devices=get_test_devices("basic")
)
add_function_test(
    TestReload,
    "test_graph_launch_after_module_reload",
    test_graph_launch_after_module_reload,
    devices=devices_with_cuda_graph_module_load,
)
add_function_test(
    TestReload,
    "test_module_unload_during_graph_capture",
    test_module_unload_during_graph_capture,
    devices=devices_with_cuda_graph_module_load,
)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=False)
