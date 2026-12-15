# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import platform
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

import warp as wp
from warp._src.context import ModuleBuilder
from warp.tests.unittest_utils import add_function_test, assert_np_equal, get_test_devices, run_test_in_subprocess


def module_source(kernel, device: str) -> str:
    """Generate the full module source, including @wp.func bodies, for a kernel's module."""
    options = kernel.module.resolve_options(wp.config) | kernel.options
    return ModuleBuilder(kernel.module, options).codegen(device)


@wp.func(inline=False)
def scale_out_of_line(x: float) -> float:
    return x * 2.0


@wp.kernel(enable_backward=False, module="unique")
def apply_scale(a: wp.array[float]):
    tid = wp.tid()
    a[tid] = scale_out_of_line(float(tid))


def test_noinline_func_runs(test, device):
    """Run a kernel calling a function marked noinline."""
    values = wp.empty(128, dtype=float, device=device)
    wp.launch(apply_scale, dim=values.shape, inputs=[values], device=device)
    assert_np_equal(values.numpy(), np.arange(128, dtype=np.float32) * 2.0)


# The generic x86-64 target keeps code generation independent of the host CPU. AVX-512
# targets have enough caller-saved registers that the helper below would not need the
# registers its caller keeps values in.
X86_64_CLEARANCE_FLAGS = "-target-cpu x86-64 -mllvm=-undef-reg-clearance=4294967295"


@wp.func(inline=False)
def product_out_of_line(
    a: wp.float64, b: wp.float64, c: wp.float64, d: wp.float64, e: wp.float64, f: wp.float64, n: wp.int64
):
    r = (a + e) * (b + f) * (c + e) * (d + f)
    return r * wp.float64(n)


@wp.kernel(enable_backward=False, module="unique", module_options={"cpu_compiler_flags": X86_64_CLEARANCE_FLAGS})
def sum_across_out_of_line_call(x: wp.array[wp.float64], n: wp.array[wp.int64], out: wp.array[wp.float64]):
    i = wp.tid()
    p0 = x[0] * x[1]
    p1 = x[1] + x[2]
    p2 = x[2] - x[3]
    p3 = x[3] * x[4]
    p4 = x[4] + x[5]
    p5 = x[5] - x[6]
    p6 = x[6] * x[7]
    p7 = x[7] + x[8]
    p8 = x[8] - x[9]
    p9 = x[9] * x[0]
    h = product_out_of_line(x[0], x[1], x[2], x[3], x[4], x[5], n[i])
    out[i] = h + p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9


class TestFuncInline(unittest.TestCase):
    def test_invalid_inline_hint_rejected(self):
        """Reject non-bool values for the inline hint."""
        for value in (1, 1.5, "yes"):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "inline must be a bool"):

                @wp.func(inline=value, module="unique")
                def invalid(x: float) -> float:
                    return x

    def test_codegen_emits_inline_attrs(self):
        """Emit the requested inline attribute for CPU and CUDA, and nothing when none is requested."""
        for inline, macro in ((None, None), (False, "WP_NOINLINE"), (True, "WP_FORCEINLINE")):

            @wp.func(inline=inline, module="unique")
            def helper(x: float) -> float:
                return x + 1.0

            @wp.kernel(enable_backward=False, module=helper.module)
            def uses_helper(a: wp.array[float]):
                a[wp.tid()] = helper(1.0)

            for device in ("cpu", "cuda"):
                with self.subTest(device=device, inline=inline):
                    # Match the helper definition: CPU kernel wrappers can carry their own
                    # inline attributes, and the module header defines both macros.
                    source = module_source(uses_helper, device)
                    helper_name = re.compile(rf"\b(?:adj_)?{re.escape(helper.native_func)}\w*\($")
                    definitions = [line for line in source.splitlines() if helper_name.search(line)]
                    self.assertTrue(definitions, "expected generated definitions for the helper")
                    for definition in definitions:
                        emitted = [m for m in ("WP_NOINLINE", "WP_FORCEINLINE") if m in definition]
                        self.assertEqual(emitted, [macro] if macro else [], definition)

    def test_inline_attr_applied_to_adjoint(self):
        """Apply the inline attribute to the generated adjoint as well as the forward function."""

        @wp.func(inline=False)
        def differentiable(x: float) -> float:
            return x * x

        @wp.kernel(enable_backward=True, module="unique")
        def uses_differentiable(a: wp.array[float]):
            a[wp.tid()] = differentiable(2.0)

        source = module_source(uses_differentiable, "cuda")
        self.assertIn("static WP_NOINLINE CUDA_CALLABLE ", source)
        self.assertIn("static WP_NOINLINE CUDA_CALLABLE void adj_", source)

    def test_inline_attr_applied_to_custom_grad_and_replay(self):
        """Apply the inline attribute to custom gradient and replay hooks, which are separate Functions."""

        @wp.func(inline=False)
        def squared(x: float) -> float:
            return x * x

        @wp.func_grad(squared)
        def adj_squared(x: float, adj_ret: float):
            wp.adjoint[x] += 2.0 * x * adj_ret

        @wp.func_replay(squared)
        def replay_squared(x: float):  # no return annotation: it is matched against the forward args
            return x * x

        @wp.kernel(enable_backward=True, module="unique")
        def uses_squared(a: wp.array[float]):
            a[wp.tid()] = squared(3.0)

        self.assertEqual(squared.custom_grad_func.inline_hint, "noinline")
        self.assertEqual(squared.custom_replay_func.inline_hint, "noinline")

        source = module_source(uses_squared, "cuda")
        # Every definition generated for this function, custom hooks included, carries the hint.
        defs = [line for line in source.splitlines() if line.startswith("static") and "squared" in line]
        self.assertTrue(defs, "expected generated definitions for the hinted function")
        for line in defs:
            self.assertIn("WP_NOINLINE", line, f"missing inline attribute: {line}")

    def test_native_snippet_codegen_unaffected(self):
        """Keep generating native snippets, which share the function templates but take no hint."""
        snippet = "out[tid] = a * x[tid];"

        @wp.func_native(snippet)
        def scale(a: wp.float32, x: wp.array[wp.float32], out: wp.array[wp.float32], tid: int):  # fmt: skip
            ...

        @wp.kernel(module="unique")
        def uses_snippet(a: wp.float32, x: wp.array[wp.float32], out: wp.array[wp.float32]):
            tid = wp.tid()
            scale(a, x, out, tid)

        # Regression: the {inline_attr} slot must be filled here too, or codegen raises KeyError.
        self.assertIn(snippet, module_source(uses_snippet, "cuda"))

    @staticmethod
    def _compile_ptx(mode):
        """Compile a kernel calling one hinted-out-of-line and one hinted-inline helper, return its PTX."""

        @wp.func(inline=False)
        def kept_out_of_line(x: float, y: float) -> float:
            a = x * y + wp.sin(x)
            return wp.sqrt(wp.abs(a)) + wp.cos(y)

        @wp.func(inline=True)
        def forced_inline(x: float, y: float) -> float:
            a = x * y + wp.cos(x)
            return wp.sqrt(wp.abs(a)) + wp.sin(y)

        @wp.kernel(enable_backward=False, module="unique", module_options={"mode": mode})
        def uses_both(out: wp.array[float]):
            tid = wp.tid()
            out[tid] = kept_out_of_line(float(tid), 2.0) + forced_inline(float(tid), 3.0)

        # Compiling into a temporary directory keeps this self-contained: module headers are not
        # part of the module hash, so a shared kernel cache could serve PTX built with a
        # different macro definition.
        with tempfile.TemporaryDirectory() as module_dir:
            artifacts = wp.compile_aot_module(
                uses_both.module, device=None, arch=80, module_dir=module_dir, use_ptx=True
            )
            ptx_files = [p for p in artifacts if str(p).endswith(".ptx")]
            if not ptx_files:
                raise AssertionError(f"no PTX artifact produced: {artifacts}")
            with open(ptx_files[0]) as f:
                return f.read()

    @staticmethod
    def _out_of_line(ptx, name):
        """Whether ``name`` survives in the PTX as a real function rather than being inlined away."""
        defined = any(line.strip().startswith(".func") and name in line for line in ptx.splitlines())
        # A PTX call spans several lines: `call.uni (retval), <mangled name>, (params);`
        called = re.search(rf"call\.uni[^;]*?{name}", ptx, re.S) is not None
        return defined, called

    @unittest.skipUnless(wp.is_cuda_available(), "requires CUDA support")
    def test_noinline_honored_in_ptx(self):
        """Check ``inline=False`` keeps a helper out of line in an optimized build.

        Release mode is what makes this discriminating: the compiler inlines a small helper by
        choice, so an ignored attribute would leave no ``.func`` behind. In debug mode nothing is
        inlined anyway and the assertion would hold with or without the attribute.
        """
        ptx = self._compile_ptx("release")
        defined, called = self._out_of_line(ptx, "kept_out_of_line")
        self.assertTrue(defined, "inline=False helper was inlined away")
        self.assertTrue(called, "inline=False helper has no call site")

    @unittest.skipUnless(wp.is_cuda_available(), "requires CUDA support")
    def test_forceinline_honored_in_ptx(self):
        """Check ``inline=True`` inlines a helper in a debug build.

        Debug mode is what makes this discriminating: it disables heuristic inlining, so the
        compiler would leave the helper out of line unless the attribute is honored. In release
        mode it inlines small helpers anyway and the assertion would hold either way.
        """
        if run_test_in_subprocess(self):
            return

        ptx = self._compile_ptx("debug")
        defined, called = self._out_of_line(ptx, "forced_inline")
        self.assertFalse(defined, "inline=True helper was left out of line")
        self.assertFalse(called, "inline=True helper is still called out of line")

    @unittest.skipUnless(platform.machine().lower() in ("x86_64", "amd64"), "requires an x86-64 CPU")
    @unittest.skipUnless(wp.is_cpu_available(), "requires CPU support")
    def test_noinline_call_preserves_caller_values(self):
        """Keep the values that a CPU kernel holds across a non-inlined call.

        The kernel holds ten values across the call, enough to fill every XMM register
        that the Windows x64 convention preserves. When the helper converts an integer,
        every register that the convention lets it overwrite holds an argument or an
        intermediate result, and the module compiles with Warp's x86-64 setting for
        unused conversion operands.
        """
        x = wp.array(np.arange(1.0, 11.0), dtype=wp.float64, device="cpu")
        n = wp.array([3], dtype=wp.int64, device="cpu")
        out = wp.zeros(1, dtype=wp.float64, device="cpu")
        wp.launch(sum_across_out_of_line_call, dim=1, inputs=[x, n], outputs=[out], device="cpu")
        # (1 + 5) * (2 + 6) * (3 + 5) * (4 + 6) * 3 = 11520, and p0 through p9 add up to 118.
        self.assertEqual(out.numpy()[0], 11638.0)

    def test_inline_macros_defined_in_builtin_header(self):
        """Define the inline macros for every backend in the shared native header."""
        header = (Path(wp.__file__).parent / "native" / "builtin.h").read_text()

        self.assertIn("#define WP_NOINLINE __declspec(noinline)", header)
        # newline-anchored: __forceinline is a prefix of __forceinline__, so a bare substring passes
        self.assertIn("#define WP_FORCEINLINE __forceinline\n", header)
        self.assertIn("#define WP_NOINLINE __attribute__((noinline))", header)
        self.assertIn("#define WP_FORCEINLINE inline __attribute__((always_inline))", header)


devices = get_test_devices()
add_function_test(TestFuncInline, "test_noinline_func_runs", test_noinline_func_runs, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
