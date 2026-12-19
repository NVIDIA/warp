# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for graph capture and replay on CPU and CUDA devices."""

import builtins
import ctypes
import enum
import errno
import gc
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import weakref

import numpy as np

import warp as wp
from warp._src.utils import check_p2p
from warp.tests.unittest_utils import (
    add_function_test,
    assert_np_equal,
    export_debug_dot,
    get_cuda_device_pair_with_mempool_access_support,
    get_cuda_device_pair_with_peer_access_support,
    get_selected_cuda_test_devices,
    get_selected_cuda_test_devices_with_mempool,
    get_test_devices,
    get_test_devices_with_cuda_graph_module_load,
    get_test_devices_with_graph_capture_allocation_and_cuda_graph_module_load,
    suppress_native_error_output,
)


@wp.kernel
def scale_kernel(input: wp.array[float], output: wp.array[float], s: float):
    i = wp.tid()
    output[i] = input[i] * s


@wp.kernel
def add_kernel(a: wp.array[float], b: wp.array[float], output: wp.array[float]):
    i = wp.tid()
    output[i] = a[i] + b[i]


@wp.kernel
def warmup_kernel(buf: wp.array[float]):
    tid = wp.tid()
    buf[tid] = buf[tid] + 0.0


@wp.kernel
def write_tid_kernel(ptr: wp.array[float]):
    tid = wp.tid()
    ptr[tid] = float(tid)


@wp.kernel
def slow_write_two_kernel(out: wp.array[float], spin: int):
    tid = wp.tid()
    s = float(0.0)
    for _ in range(spin):
        s = s + 1.0
    if s >= 0.0:
        out[tid] = 2.0


@wp.kernel
def copy_kernel(src: wp.array[float], dst: wp.array[float]):
    tid = wp.tid()
    dst[tid] = src[tid]


@wp.kernel
def accum_kernel(a: wp.array[float], b: wp.array[float]):
    tid = wp.tid()
    a[tid] = a[tid] + b[tid]


@wp.kernel
def fill_2d_kernel(out: wp.array2d[float]):
    i, j = wp.tid()
    out[i, j] = float(i * 10 + j)


graph_module_load_devices = get_test_devices_with_cuda_graph_module_load("all")


class TestGraph(unittest.TestCase):
    def test_cuda_graph_memory_bindings(self):
        core = wp._src.context.runtime.core

        def get_ctypes_binding(name):
            bindings = getattr(core, "ctypes", None)
            if bindings is not None and hasattr(bindings, name):
                return getattr(bindings, name)
            return getattr(core, name)

        get_current = get_ctypes_binding("wp_cuda_device_get_graph_mem_current")
        trim = get_ctypes_binding("wp_cuda_device_graph_mem_trim")

        self.assertEqual(get_current.argtypes, [ctypes.c_int])
        self.assertIs(get_current.restype, ctypes.c_uint64)
        self.assertEqual(trim.argtypes, [ctypes.c_int])
        self.assertIsNone(trim.restype)

    def test_capture_debug_dot_print_cpu_graph(self):
        """Export a CPU graph's recorded operations as a chain of DOT nodes."""
        device = wp.get_device("cpu")
        a = wp.array(np.arange(4, dtype=np.float32), device=device)
        b = wp.zeros(4, dtype=float, device=device)

        wp.load_module(device=device)
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            wp.launch(scale_kernel, dim=4, inputs=[a, b, 2.0], device=device)
            b.zero_()
            wp.copy(b, a)
            wp.launch(scale_kernel, dim=4, inputs=[a, b, 3.0], device=device)

        # A launch is labelled by its kernel's name in the module the graph retains.
        (module_exec,) = capture.graph.module_execs
        scale_name = module_exec.get_kernel_mangled_name(scale_kernel)

        dot = export_debug_dot(capture.graph, verbose=False)

        expected = (
            "digraph dot {\n"
            "subgraph cluster_1 {\n"
            'label="graph_1" graph[style="dashed"];\n'
            f'"graph_1_node_0"[style="bold" shape="octagon" label="0\\n{scale_name}"];\n'
            '"graph_1_node_1"[style="solid" shape="invtrapezium" label="1\\nMEMSET\\n(0,16)"];\n'
            '"graph_1_node_2"[style="solid" shape="trapezium" label="2\\nMEMCPY\\n(HtoH,16)"];\n'
            f'"graph_1_node_3"[style="bold" shape="octagon" label="3\\n{scale_name}"];\n'
            '"graph_1_node_0" -> "graph_1_node_1";\n'
            '"graph_1_node_1" -> "graph_1_node_2";\n'
            '"graph_1_node_2" -> "graph_1_node_3";\n'
            "}\n"
            "}\n"
        )
        self.assertEqual(dot, expected)

        # Exporting leaves the graph replayable.
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(b.numpy(), np.arange(4, dtype=np.float32) * 3.0)

    def test_capture_debug_dot_print_cpu_graph_verbose(self):
        """Export kernel launch details and the memory regions of memory operations in verbose mode."""
        device = wp.get_device("cpu")
        a = wp.array(np.arange(4, dtype=np.float32), device=device)
        b = wp.zeros(4, dtype=float, device=device)
        c = wp.zeros(4, dtype=float, device=device)
        m = wp.zeros((2, 3), dtype=float, device=device)

        wp.load_module(device=device)
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            wp.launch(scale_kernel, dim=4, inputs=[a, b, 2.0], device=device)
            b.zero_()
            wp.copy(b, a)
            wp.launch(scale_kernel, dim=(2, 2), inputs=[a, b, 3.0], device=device)
            wp.launch(fill_2d_kernel, dim=(2, 3), inputs=[m], device=device)
            c.fill_(1.5)
            m[:, 1:].fill_(2.0)

        # The module the launches ran, which the graph retains, with its hash and its names for the kernels.
        (module_exec,) = capture.graph.module_execs
        module_hash = module_exec.module_hash.hex()
        scale_name = module_exec.get_kernel_mangled_name(scale_kernel)
        fill_2d_name = module_exec.get_kernel_mangled_name(fill_2d_kernel)

        dot = export_debug_dot(capture.graph, verbose=True)

        self.assertIn(
            f'"graph_1_node_0"[style="bold" shape="record" label="{{KERNEL | {{ID | 0 | {scale_name}}} '
            "| {direction | forward} | {bounds | (4)} | {threads | 4} "
            f'| {{module | {module_hash}}} | {{params | 3}}}}"];\n',
            dot,
        )
        # A one-index kernel receives one-dimensional bounds; the thread count holds the folded launch.
        self.assertIn(
            f'"graph_1_node_3"[style="bold" shape="record" label="{{KERNEL | {{ID | 3 | {scale_name}}} '
            "| {direction | forward} | {bounds | (2)} | {threads | 4} "
            f'| {{module | {module_hash}}} | {{params | 3}}}}"];\n',
            dot,
        )
        self.assertIn(
            f'"graph_1_node_4"[style="bold" shape="record" label="{{KERNEL | {{ID | 4 | {fill_2d_name}}} '
            "| {direction | forward} | {bounds | (2, 3)} | {threads | 6} "
            f'| {{module | {module_hash}}} | {{params | 1}}}}"];\n',
            dot,
        )

        memset = re.search(
            r'"graph_1_node_1"\[style="solid" shape="record" label="\{MEMSET '
            r'\| \{\{ID \| region \| offset \| size \| value\} \| \{1 \| (\d+) \| 0 \| 16 \| 0\}\}\}"\];\n',
            dot,
        )
        self.assertIsNotNone(memset)
        memcpy = re.search(
            r'"graph_1_node_2"\[style="solid" shape="record" label="\{MEMCPY '
            r"\| \{\{ID \| dst region \| dst offset \| src region \| src offset \| size\} "
            r'\| \{2 \| (\d+) \| 0 \| (\d+) \| 0 \| 16\}\}\}"\];\n',
            dot,
        )
        self.assertIsNotNone(memcpy)
        # Both write to b, and the copy reads from a.
        self.assertEqual(memcpy.group(1), memset.group(1))
        self.assertNotEqual(memcpy.group(2), memcpy.group(1))

        memtile = re.search(
            r'"graph_1_node_5"\[style="solid" shape="record" label="\{MEMTILE '
            r"\| \{\{ID \| region \| offset \| count \| element size\} "
            r'\| \{5 \| (\d+) \| 0 \| 4 \| 4\}\}\}"\];\n',
            dot,
        )
        self.assertIsNotNone(memtile)
        self.assertNotIn(memtile.group(1), (memset.group(1), memcpy.group(2)))

        # The strided fill starts one element into the row-major (2, 3) array.
        array_fill = re.search(
            r'"graph_1_node_6"\[style="solid" shape="record" label="\{ARRAY_FILL '
            r"\| \{\{ID \| region \| offset \| shape \| element size\} "
            r'\| \{6 \| (\d+) \| 4 \| \(2, 2\) \| 4\}\}\}"\];\n',
            dot,
        )
        self.assertIsNotNone(array_fill)
        self.assertNotIn(array_fill.group(1), (memset.group(1), memcpy.group(2), memtile.group(1)))

        # Without verbose, fills show only their operation name.
        dot = export_debug_dot(capture.graph, verbose=False)
        self.assertIn('"graph_1_node_5"[style="solid" shape="box" label="5\\nMEMTILE"];\n', dot)
        self.assertIn('"graph_1_node_6"[style="solid" shape="box" label="6\\nARRAY_FILL"];\n', dot)

    def test_capture_debug_dot_print_cpu_backward(self):
        """Mark adjoint kernel launches in a CPU graph's DOT export."""
        device = wp.get_device("cpu")
        a = wp.array(np.arange(4, dtype=np.float32), device=device)
        b = wp.zeros(4, dtype=float, device=device)
        adj_a = wp.zeros(4, dtype=float, device=device)
        adj_b = wp.ones(4, dtype=float, device=device)

        wp.load_module(device=device)
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            wp.launch(scale_kernel, dim=4, inputs=[a, b, 2.0], device=device)
            wp.launch(
                scale_kernel,
                dim=4,
                inputs=[a, b, 2.0],
                adj_inputs=[adj_a, adj_b, 0.0],
                adjoint=True,
                device=device,
            )

        (module_exec,) = capture.graph.module_execs
        module_hash = module_exec.module_hash.hex()
        scale_name = module_exec.get_kernel_mangled_name(scale_kernel)

        dot = export_debug_dot(capture.graph, verbose=False)
        self.assertIn(f'"graph_1_node_0"[style="bold" shape="octagon" label="0\\n{scale_name}"];\n', dot)
        self.assertIn(f'"graph_1_node_1"[style="bold" shape="octagon" label="1\\n{scale_name} (backward)"];\n', dot)

        dot = export_debug_dot(capture.graph, verbose=True)
        self.assertIn(
            f'"graph_1_node_1"[style="bold" shape="record" label="{{KERNEL | {{ID | 1 | {scale_name}}} '
            "| {direction | backward} | {bounds | (4)} | {threads | 4} "
            f'| {{module | {module_hash}}} | {{params | 3}}}}"];\n',
            dot,
        )

    def test_capture_debug_dot_print_cpu_named_operations(self):
        """Export an operation without details of its own as a box that holds its name, in both modes."""
        device = wp.get_device("cpu")
        values = wp.array(np.arange(4, dtype=np.int32), device=device)
        sums = wp.zeros(4, dtype=wp.int32, device=device)
        # A radix sort needs room for twice the sorted count.
        keys = wp.array(np.array([3, 1, 2, 0, 0, 0, 0, 0], dtype=np.int32), device=device)
        payload = wp.array(np.arange(8, dtype=np.int32), device=device)

        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            wp.utils.array_scan(values, sums, inclusive=True)
            wp.utils.radix_sort_pairs(keys, payload, 4)

        expected = (
            "digraph dot {\n"
            "subgraph cluster_1 {\n"
            'label="graph_1" graph[style="dashed"];\n'
            '"graph_1_node_0"[style="solid" shape="box" label="0\\nSCAN"];\n'
            '"graph_1_node_1"[style="solid" shape="box" label="1\\nRADIX_SORT"];\n'
            '"graph_1_node_0" -> "graph_1_node_1";\n'
            "}\n"
            "}\n"
        )
        self.assertEqual(export_debug_dot(capture.graph, verbose=False), expected)
        self.assertEqual(export_debug_dot(capture.graph, verbose=True), expected)

    def test_capture_debug_dot_print_cpu_empty_graph(self):
        """Export an empty CPU graph as one empty cluster."""
        device = wp.get_device("cpu")
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            pass

        expected = 'digraph dot {\nsubgraph cluster_1 {\nlabel="graph_1" graph[style="dashed"];\n}\n}\n'
        self.assertEqual(export_debug_dot(capture.graph, verbose=False), expected)
        self.assertEqual(export_debug_dot(capture.graph, verbose=True), expected)

    def test_capture_debug_dot_print_cpu_capture_in_progress(self):
        """Export a paused CPU capture, and reject one that is still recording."""
        device = wp.get_device("cpu")
        a = wp.array(np.arange(4, dtype=np.float32), device=device)
        b = wp.zeros(4, dtype=float, device=device)

        wp.load_module(device=device)
        wp.capture_begin(device=device, force_module_load=False)
        try:
            wp.launch(scale_kernel, dim=4, inputs=[a, b, 2.0], device=device)
            graph = wp._src.context.capture_pause()
            try:
                dot = export_debug_dot(graph, verbose=False)
            finally:
                wp._src.context.capture_resume(graph)
            (module_exec,) = graph.module_execs
            scale_name = module_exec.get_kernel_mangled_name(scale_kernel)
            self.assertIn(f'"graph_1_node_0"[style="bold" shape="octagon" label="0\\n{scale_name}"];\n', dot)
            self.assertNotIn("graph_1_node_1", dot)

            with tempfile.TemporaryDirectory() as tmpdir:
                path = os.path.join(tmpdir, "graph.dot")
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"^Graph debug dot print error: Warp APIC error: "
                    r"cannot export a CPU graph that is still being captured$",
                ):
                    wp.capture_debug_dot_print(graph, path)
                self.assertFalse(os.path.exists(path))

            wp.launch(scale_kernel, dim=4, inputs=[b, a, 3.0], device=device)
        finally:
            graph = wp.capture_end(device=device)

        dot = export_debug_dot(graph, verbose=False)
        self.assertIn('"graph_1_node_0" -> "graph_1_node_1";\n', dot)
        self.assertIn(f'"graph_1_node_1"[style="bold" shape="octagon" label="1\\n{scale_name}"];\n', dot)

    def test_capture_debug_dot_print_cpu_unwritable_path(self):
        """Raise when a CPU graph's DOT file can't be written."""
        device = wp.get_device("cpu")
        a = wp.array(np.arange(4, dtype=np.float32), device=device)
        b = wp.zeros(4, dtype=float, device=device)

        wp.load_module(device=device)
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            wp.launch(scale_kernel, dim=4, inputs=[a, b, 2.0], device=device)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "missing", "graph.dot")
            with self.assertRaisesRegex(
                RuntimeError,
                rf"^Graph debug dot print error: Warp APIC error: cannot write DOT file '{re.escape(path)}': "
                rf"{re.escape(os.strerror(errno.ENOENT))}$",
            ):
                wp.capture_debug_dot_print(capture.graph, path)
            self.assertFalse(os.path.exists(path))

    def test_capture_debug_dot_print_cpu_non_ascii_path(self):
        """Export a CPU graph to the path as given when its name holds non-ASCII characters."""
        device = wp.get_device("cpu")
        a = wp.array(np.arange(4, dtype=np.float32), device=device)
        b = wp.zeros(4, dtype=float, device=device)

        wp.load_module(device=device)
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            wp.launch(scale_kernel, dim=4, inputs=[a, b, 2.0], device=device)

        with tempfile.TemporaryDirectory() as tmpdir:
            # Windows's legacy code pages have the first character, and most lack the second.
            name = "graph_\u00e9_\u56fe.dot"
            path = os.path.join(tmpdir, name)
            wp.capture_debug_dot_print(capture.graph, path, verbose=False)
            self.assertEqual(os.listdir(tmpdir), [name])
            with open(path) as dot_file:
                dot = dot_file.read()

        self.assertEqual(dot, export_debug_dot(capture.graph, verbose=False))

    @unittest.skipUnless(os.path.exists("/dev/full"), "Requires /dev/full")
    def test_capture_debug_dot_print_cpu_write_failure(self):
        """Raise with the reason when writing a CPU graph's DOT file fails, and keep the path."""
        device = wp.get_device("cpu")
        a = wp.array(np.arange(4, dtype=np.float32), device=device)
        b = wp.zeros(4, dtype=float, device=device)

        wp.load_module(device=device)
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            wp.launch(scale_kernel, dim=4, inputs=[a, b, 2.0], device=device)

        with tempfile.TemporaryDirectory() as tmpdir:
            # Every write to /dev/full fails with ENOSPC once the data is flushed.
            path = os.path.join(tmpdir, "graph.dot")
            os.symlink("/dev/full", path)
            with self.assertRaisesRegex(
                RuntimeError,
                rf"^Graph debug dot print error: Warp APIC error: cannot write DOT file '{re.escape(path)}': "
                rf"{re.escape(os.strerror(errno.ENOSPC))}$",
            ):
                wp.capture_debug_dot_print(capture.graph, path)
            self.assertTrue(os.path.islink(path))


def test_capture_debug_dot_print_null_in_path(test, device):
    """Reject a path that holds a null character, rather than write to the path before it."""
    a = wp.array(np.arange(4, dtype=np.float32), device=device)
    b = wp.zeros(4, dtype=float, device=device)

    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        wp.copy(b, a)

    with tempfile.TemporaryDirectory() as tmpdir:
        # C reads a path up to its first null character, so the export would overwrite this file.
        truncated_path = os.path.join(tmpdir, "graph")
        with open(truncated_path, "w") as truncated_file:
            truncated_file.write("unchanged")

        path = f"{truncated_path}\0.dot"
        with test.assertRaisesRegex(
            ValueError,
            rf"^Graph debug dot print error: embedded null character in path {re.escape(repr(path))}$",
        ):
            wp.capture_debug_dot_print(capture.graph, path)

        test.assertEqual(os.listdir(tmpdir), ["graph"])
        with open(truncated_path) as truncated_file:
            test.assertEqual(truncated_file.read(), "unchanged")


def test_cuda_capture_apic_disabled_does_not_retain_caller(test, device):
    """Ensure a default CUDA capture does not import APIC from its caller's stack."""
    # Mimic a host import cache that retains exceptions and their traceback frames.
    cached_exceptions = []
    original_import = builtins.__import__

    def cached_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "warp._src.apic.capture":
            try:
                raise FileNotFoundError(name)
            except FileNotFoundError as exc:
                cached_exceptions.append(exc)
        return original_import(name, globals, locals, fromlist, level)

    # Use a weak-referenceable sentinel to detect whether the caller frame stays alive.
    class CallerState:
        pass

    def capture_with_caller_state():
        caller_state = CallerState()
        caller_state_ref = weakref.ref(caller_state)
        builtins.__import__ = cached_import
        try:
            wp.capture_begin(device=device, force_module_load=False, apic=False)
            graph = wp.capture_end(device=device)
        finally:
            builtins.__import__ = original_import
        return caller_state_ref, graph

    caller_state_ref, graph = capture_with_caller_state()
    # Drop normal references so only a cached traceback could retain the sentinel.
    del graph
    gc.collect()

    test.assertFalse(
        cached_exceptions,
        "capture_begin(apic=False) imported warp._src.apic.capture",
    )
    test.assertIsNone(caller_state_ref())


def test_graph_single_kernel(test, device):
    n = 1024
    input_arr = wp.array(np.arange(n, dtype=np.float32), device=device)
    output_arr = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=n, inputs=[input_arr, output_arr, 2.0], device=device)

    expected = np.arange(n, dtype=np.float32) * 2.0

    # Launch and verify
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(output_arr.numpy(), expected)

    # Reset and replay
    output_arr.zero_()
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(output_arr.numpy(), expected)


def test_graph_multiple_kernels(test, device):
    n = 512
    a = wp.array(np.ones(n, dtype=np.float32), device=device)
    b = wp.array(np.ones(n, dtype=np.float32) * 3.0, device=device)
    c = wp.zeros(n, dtype=float, device=device)
    d = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        wp.launch(add_kernel, dim=n, inputs=[a, b, c], device=device)
        wp.launch(scale_kernel, dim=n, inputs=[c, d, 10.0], device=device)

    # c = a + b = 4.0, d = c * 10 = 40.0
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(d.numpy(), np.full(n, 40.0))

    # Reset and replay
    c.zero_()
    d.zero_()
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(d.numpy(), np.full(n, 40.0))


def test_graph_replay_multiple(test, device):
    n = 256
    input_arr = wp.array(np.ones(n, dtype=np.float32), device=device)
    output_arr = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        wp.launch(add_kernel, dim=n, inputs=[input_arr, output_arr, output_arr], device=device)

    # Each replay adds input_arr to output_arr: output_arr += 1.0
    for _i in range(100):
        wp.capture_launch(capture.graph)

    np.testing.assert_allclose(output_arr.numpy(), np.full(n, 100.0))


def test_graph_memcpy(test, device):
    n = 256
    src = wp.array(np.arange(n, dtype=np.float32), device=device)
    dst = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        wp.copy(dst, src)

    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(dst.numpy(), src.numpy())

    # Replay copies from original src (pointers are baked into the graph)
    dst.zero_()
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(dst.numpy(), np.arange(n, dtype=np.float32))


def test_graph_memset(test, device):
    n = 256
    arr = wp.array(np.arange(n, dtype=np.float32), device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        arr.zero_()

    # Launch to execute the captured zero_()
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(arr.numpy(), np.zeros(n))

    # Fill with non-zero, then replay to zero again
    arr.fill_(1.0)
    np.testing.assert_allclose(arr.numpy(), np.ones(n))
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(arr.numpy(), np.zeros(n))


@wp.kernel
def atomic_count_kernel(counter: wp.array[wp.float64]):
    wp.atomic_add(counter, 0, wp.float64(1.0))


def test_cuda_graph_memset_root_pending_work(test, device):
    """The first replay of a memset-rooted graph waits for pending stream work."""
    n = 1_000_000
    counter = wp.zeros(1, dtype=wp.float64, device=device)

    def apply():
        counter.zero_()
        wp.launch(atomic_count_kernel, dim=n, inputs=[counter], device=device)

    wp.load_module(device=device)
    apply()
    wp.synchronize_device(device)

    # Leave work pending during capture, upload, and first launch.
    for _ in range(8):
        apply()
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        apply()

    for _ in range(3):
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(counter.numpy(), [float(n)])


def test_graph_fill_replay(test, device):
    """Verify a captured ``fill_()`` re-executes on every graph replay.

    The array is mutated between launches, so it can only end up at ``fill_value`` if the captured ``fill_()``
    re-executes on every replay.
    """
    n = 8
    fill_value = 42
    arr = wp.zeros(n, dtype=wp.int32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        arr.fill_(fill_value)

    expected = np.full(n, fill_value, dtype=np.int32)

    arr.zero_()
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(arr.numpy(), expected)

    arr.zero_()
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(arr.numpy(), expected)


def test_graph_fill_noncontiguous_replay(test, device):
    """Verify a captured ``fill_()`` of a strided view re-executes on every graph replay.

    The array is mutated between launches, so the view can only end up at ``fill_value`` if the captured
    ``fill_()`` re-executes on every replay. The rest of the array must keep the mutated values.
    """
    arr = wp.zeros((4, 4), dtype=wp.int32, device=device)
    sliced = arr[:, 0]  # strided view; not contiguous
    assert not sliced.is_contiguous

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        sliced.fill_(42)

    arr.fill_(-1)
    wp.capture_launch(capture.graph)
    expected = np.full((4, 4), -1, dtype=np.int32)
    expected[:, 0] = 42
    np.testing.assert_array_equal(arr.numpy(), expected)

    arr.zero_()
    wp.capture_launch(capture.graph)
    expected = np.zeros((4, 4), dtype=np.int32)
    expected[:, 0] = 42
    np.testing.assert_array_equal(arr.numpy(), expected)


def test_graph_fill_indexed_replay(test, device):
    """Verify a captured indexed-array ``fill_()`` re-executes on every replay through the current indices."""
    arr = wp.zeros(8, dtype=wp.int32, device=device)
    idx = wp.array([0, 2, 4, 6], dtype=wp.int32, device=device)
    indexed = wp.indexedarray(arr, [idx])

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        indexed.fill_(42)

    arr.fill_(-1)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(arr.numpy(), np.array([42, -1, 42, -1, 42, -1, 42, -1], dtype=np.int32))

    idx.assign(np.array([1, 3, 5, 7], dtype=np.int32))
    arr.fill_(-1)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(arr.numpy(), np.array([-1, 42, -1, 42, -1, 42, -1, 42], dtype=np.int32))


def test_graph_copy_noncontiguous_cpu_rejected(test, device):
    """Reject a non-contiguous ``wp.copy()`` during CPU APIC capture with a clear ``NotImplementedError``.

    Non-contiguous ``wp.copy()`` during CPU APIC capture has no recording path yet. Surfacing a clear
    ``NotImplementedError`` prevents it from silently producing wrong replay output.
    """
    if not device.is_cpu:
        test.skipTest("CPU-only: CUDA copies go through wp_array_copy_device")
    src = wp.array(np.arange(16, dtype=np.int32).reshape(4, 4), device=device)
    dst = wp.zeros((4, 4), dtype=wp.int32, device=device)
    src_col = src[:, 0]  # strided view
    dst_col = dst[:, 0]
    assert not src_col.is_contiguous

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False):
        with test.assertRaises(NotImplementedError):
            wp.copy(dst_col, src_col)


def test_graph_fill_drives_capture_while(test, device):
    """Verify a captured ``fill_`` resets a ``capture_while`` counter on every graph replay.

    End-to-end pattern from mujoco_warp's solver: ``fill_`` initializes a ``capture_while`` counter at the top of the
    graph. Each replay must reset the counter so the body runs the expected number of iterations.
    """
    counter = wp.empty(1, dtype=wp.int32, device=device)
    out = wp.zeros(1, dtype=wp.int32, device=device)

    @wp.kernel
    def decrement_and_count(c: wp.array[wp.int32], o: wp.array[wp.int32]):
        wp.atomic_sub(c, 0, 1)
        wp.atomic_add(o, 0, 1)

    def body():
        wp.launch(decrement_and_count, dim=1, inputs=[counter, out], device=device)

    wp.load_module(device=device)
    fill_value = 3
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        counter.fill_(fill_value)
        wp.capture_while(counter, while_body=body)

    K = 4
    for _ in range(K):
        wp.capture_launch(capture.graph)

    np.testing.assert_array_equal(out.numpy(), np.array([fill_value * K], dtype=np.int32))


def test_graph_launch_array_access_mode_checked_cuda_capture(test, device):
    n = 64
    input_arr = wp.array(np.arange(n, dtype=np.float32), device=device)
    output_arr = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)

    launch_array_access_mode_saved = wp.config.launch_array_access_mode
    wp.config.launch_array_access_mode = wp.config.LaunchArrayAccessMode.CHECKED
    try:
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            wp.launch(scale_kernel, dim=n, inputs=[input_arr, output_arr, 2.0], device=device)

        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(output_arr.numpy(), np.arange(n, dtype=np.float32) * 2.0)
    finally:
        wp.config.launch_array_access_mode = launch_array_access_mode_saved


@unittest.skipUnless(
    get_cuda_device_pair_with_peer_access_support(graph_module_load_devices),
    "Requires devices with peer access and CUDA graph module-load support",
)
@unittest.skipUnless(check_p2p(), "Peer-to-Peer transfers not supported")
def test_graph_launch_array_access_mode_checked_peer_access_cuda_capture(test, _):
    target_device, peer_device = get_cuda_device_pair_with_peer_access_support(graph_module_load_devices)
    n = 64
    with wp.ScopedMempool(target_device, False), wp.ScopedMempool(peer_device, False):
        input_arr = wp.array(np.arange(n, dtype=np.float32), device=target_device)
        output_arr = wp.zeros(n, dtype=float, device=peer_device)

    test.assertEqual(type(input_arr._allocator).__name__, "CudaDefaultAllocator")

    wp.load_module(device=peer_device)

    peer_access_saved = wp.is_peer_access_enabled(target_device, peer_device)
    launch_array_access_mode_saved = wp.config.launch_array_access_mode
    try:
        wp.set_peer_access_enabled(target_device, peer_device, True)
        test.assertTrue(wp.is_peer_access_enabled(target_device, peer_device))

        wp.config.launch_array_access_mode = wp.config.LaunchArrayAccessMode.CHECKED
        # The peer graph reads input_arr from target_device; wait for its H2D initialization.
        wp.synchronize_device(target_device)
        with wp.ScopedCapture(device=peer_device, force_module_load=False) as capture:
            wp.launch(scale_kernel, dim=n, inputs=[input_arr, output_arr, 2.0], device=peer_device)

        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(output_arr.numpy(), np.arange(n, dtype=np.float32) * 2.0)
    finally:
        wp.config.launch_array_access_mode = launch_array_access_mode_saved
        wp.set_peer_access_enabled(target_device, peer_device, peer_access_saved)


@unittest.skipUnless(
    get_cuda_device_pair_with_mempool_access_support(graph_module_load_devices),
    "Requires devices with mempool access and CUDA graph module-load support",
)
@unittest.skipUnless(check_p2p(), "Peer-to-Peer transfers not supported")
def test_graph_launch_array_access_mode_checked_mempool_access_cuda_capture(test, _):
    target_device, peer_device = get_cuda_device_pair_with_mempool_access_support(graph_module_load_devices)
    n = 64
    with wp.ScopedMempool(target_device, True):
        input_arr = wp.array(np.arange(n, dtype=np.float32), device=target_device)
    output_arr = wp.zeros(n, dtype=float, device=peer_device)

    test.assertEqual(type(input_arr._allocator).__name__, "CudaMempoolAllocator")

    wp.load_module(device=peer_device)

    mempool_access_saved = wp.is_mempool_access_enabled(target_device, peer_device)
    launch_array_access_mode_saved = wp.config.launch_array_access_mode
    try:
        wp.set_mempool_access_enabled(target_device, peer_device, True)
        test.assertTrue(wp.is_mempool_access_enabled(target_device, peer_device))

        wp.config.launch_array_access_mode = wp.config.LaunchArrayAccessMode.CHECKED
        # The peer graph reads input_arr from target_device; wait for its H2D initialization.
        wp.synchronize_device(target_device)
        with wp.ScopedCapture(device=peer_device, force_module_load=False) as capture:
            wp.launch(scale_kernel, dim=n, inputs=[input_arr, output_arr, 2.0], device=peer_device)

        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(output_arr.numpy(), np.arange(n, dtype=np.float32) * 2.0)
    finally:
        wp.config.launch_array_access_mode = launch_array_access_mode_saved
        wp.set_mempool_access_enabled(target_device, peer_device, mempool_access_saved)


def test_graph_alloc(test, device):
    """Test array allocated inside capture scope, used by subsequent kernel."""
    n = 128
    input_arr = wp.array(np.arange(n, dtype=np.float32) + 1.0, device=device)
    output_arr = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        tmp = wp.zeros(n, dtype=float, device=device)
        wp.launch(scale_kernel, dim=n, inputs=[input_arr, tmp, 2.0], device=device)
        wp.launch(add_kernel, dim=n, inputs=[tmp, input_arr, output_arr], device=device)

    # tmp = input*2, output = tmp + input = input*3
    wp.capture_launch(capture.graph)
    expected = (np.arange(n, dtype=np.float32) + 1.0) * 3.0
    np.testing.assert_allclose(output_arr.numpy(), expected)

    # Replay — should produce same result
    output_arr.zero_()
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(output_arr.numpy(), expected)


############################################################
#
# CUDA-only tests
#
############################################################


def test_cuda_graph_alloc_free_preserves_merged_frontier(test, device):
    """Verify that in-capture free preserves cross-stream dependencies merged via ``wait_stream``."""
    n = 1 << 14
    spin = 1 << 24

    with wp.ScopedDevice(device):
        wp.load_module(device=device)

        stream_a = wp.get_stream()
        stream_b = wp.Stream()

        warmup = wp.zeros(n, dtype=float)
        out = wp.zeros(n, dtype=float)
        seen = wp.zeros(n, dtype=float)
        wp.synchronize_device()

        with wp.ScopedCapture(stream=stream_a, force_module_load=False) as capture:
            with wp.ScopedStream(stream_a):
                wp.launch(warmup_kernel, dim=n, inputs=[warmup])

            with wp.ScopedStream(stream_b):
                wp.wait_stream(stream_a)
                wp.launch(slow_write_two_kernel, dim=n, inputs=[out, spin])

            with wp.ScopedStream(stream_a):
                ptr = wp.empty(n, dtype=float)
                wp.launch(write_tid_kernel, dim=n, inputs=[ptr])
                wp.wait_stream(stream_b)

                del ptr
                gc.collect()

                wp.launch(copy_kernel, dim=n, inputs=[out, seen])

        out.zero_()
        seen.zero_()
        wp.synchronize_device()

        wp.capture_launch(capture.graph, stream=stream_a)
        wp.synchronize_device()

        np.testing.assert_array_equal(seen.numpy(), np.full(n, 2.0, dtype=np.float32))


def test_cuda_graph_alloc_retained_release(test, device):
    """Release retained CUDA graph allocations after graph and user refs drop.

    Allocations made during capture and stored on a Python object that
    outlives the capture must be reclaimed once both the graph and the user
    reference are gone.
    """

    # Note: the test may fail if CUDA/Python/multiprocess stars don't align perfectly.
    # Disabled to avoid CI noise while we find a more robust measurement strategy.
    test.skipTest("Skipped due to flakiness in memory usage measurement")

    device = wp.get_device(device)

    n = 64 * 1024 * 1024  # allocation size should be large enough to spot a clear leak
    size_in_bytes = n * 4
    steps = 10
    substeps = 5

    wp_cuda_device_get_graph_mem_current = wp._src.context.runtime.core.wp_cuda_device_get_graph_mem_current
    wp_cuda_device_graph_mem_trim = wp._src.context.runtime.core.wp_cuda_device_graph_mem_trim

    class Holder:
        """Allocate inside capture, retain on self."""

        def __init__(self):
            base = wp.zeros(n, dtype=float, device=device)
            wp.load_module(device=device)
            with wp.ScopedCapture(device=device, force_module_load=False) as capture:
                for _ in range(substeps):
                    # graph allocation retained in self
                    self.scratch = wp.clone(base)
                    wp.launch(scale_kernel, dim=n, inputs=[self.scratch, self.scratch, 1.0], device=device)
            self.graph = capture.graph
            self.base = base

        def step(self):
            wp.capture_launch(self.graph)

    def cycle():
        h = Holder()
        for _ in range(steps):
            h.step()
        # h goes out of scope -> graph + scratch reference both dropped

    def settle():
        # Allow gc and deferred destructors to settle.
        # on_graph_destroy() runs on an internal CUDA thread and might lag the Python thread.
        # Pressure from concurrent processes could cause delays with callbacks or mempool management.
        # Deferred destructors are processed in synchronize_device().
        # Call wp_cuda_device_graph_mem_trim() to release any unused graph memory.
        gc.collect()
        wp.synchronize_device(device)  # finish GPU work, including graphs
        time.sleep(0.1)  # wait for async callbacks to arrive (e.g., on_graph_destroy)
        wp.synchronize_device(device)  # process deferred deallocations
        wp_cuda_device_graph_mem_trim(device.ordinal)

    # Warm up: first cycle establishes the steady-state graph mempool footprint.
    settle()
    cycle()
    settle()
    baseline = wp_cuda_device_get_graph_mem_current(device.ordinal)

    # Run several more cycles.
    n_cycles = 10
    for _ in range(n_cycles):
        cycle()
        settle()

    final = wp_cuda_device_get_graph_mem_current(device.ordinal)

    # A real leak would scale with n_cycles.
    test.assertLess(
        final - baseline,
        n_cycles * size_in_bytes,
        f"graph memory leak: baseline={baseline}, final={final} after {n_cycles} cycles",
    )


def test_cuda_graph_alloc_transient_stream(test, device):

    def foo(n, num_launches):
        # use temporary side stream
        with wp.ScopedStream(wp.Stream()):
            a = wp.zeros(n, dtype=float)
            b = wp.ones(n, dtype=float)
            for _ in range(num_launches):
                wp.launch(accum_kernel, dim=a.size, inputs=[a, b])
        # Array b goes out of scope here and is freed. If the free runs on
        # an incorrect stream, the memory could be released prematurely.
        # Other streams that are allocating memory could then reuse the memory
        # while it is still used on this stream, leading to data corruption.
        return a

    def bar(n, c_h):
        # use temporary side stream
        with wp.ScopedStream(wp.Stream()):
            c = wp.empty(n, dtype=float)
            wp.copy(c, c_h)
        return c

    with wp.ScopedDevice(device):
        n = 64 * 1024 * 1024
        num_launches = 100
        fill_value = 42

        c_h = wp.full(n, fill_value, dtype=float, device="cpu", pinned=True)

        wp.load_module(device=device)
        with wp.ScopedCapture(force_module_load=False) as capture:
            a = foo(n, num_launches)
            c = bar(n, c_h)

        wp.capture_launch(capture.graph)

        assert_np_equal(a.numpy(), np.full(n, num_launches, dtype=np.float32))
        assert_np_equal(c.numpy(), np.full(n, fill_value, dtype=np.float32))


# CUDA graph topology tests.
#
# Ensure that stream management (ScopedStream, wait_stream(), ...) and graph memory
# management are working as expected in CUDA graphs.
# These tests probe the graph topology rather than numerical computation results.
# Numerical results are unreliable with multi-stream computation, because it's possible
# to get "lucky" even if stream synchronization issues are present. Instead of launching
# kernels, we manually insert graph nodes on different streams and query their dependencies.
#
# Graph allocations are particularly tricky. Warp relies on Python GC to deallocate
# memory, which can trigger at unexpected times inside or outside of graph capture.
# We can't rely on any particular CUDA stream for ordering during GC, but we must ensure
# that all streams where an allocation is used complete their work before freeing the memory.
# The functions ``wp_alloc_device_async()`` and ``wp_free_device_async()`` do the
# heavy lifting. In particular, ``wp_free_device_async()`` is responsible for serializing
# the allocation-dependent streams by inserting a memory free node at their junction.
# This is tricky business, as we want to avoid unnecessary serialization of independent
# streams.
#
# Normally, to exercise wp_alloc_device_async() and wp_free_device_async() we would
# write tests that create and delete Warp arrays. However, the graph topology tests
# need graph node pointers, which those functions don't return by default. We thus wrap
# them in the utility functions _insert_alloc() and _insert_free() that return the
# corresponding alloc and free nodes.
# _insert_alloc() is equivalent to ``arr = wp.empty(...)`` during graph capture.
# _insert_free() is equivalent to ``del arr`` during graph capture.
#
# Graph construction:
# - Use ScopedDevice, ScopedStream, wait_stream(), etc. as usual.
# - _insert_node() adds an empty graph node that can be used for dependency queries.
# - _insert_alloc() invokes wp_alloc_device_async() and returns the alloc node.
# - _insert_free(alloc) invokes wp_free_device_async() and returns the free node.
#
# Node dependency queries:
# - _depends_on(A, B) checks if node A is a descendent of node B.
#   This means that node A always executes after B when the graph is launched.
# - _nodes_independent(A, B) checks if nodes A and B are independent of each other.
#   This means that node A doesn't depend on B and node B doesn't depend on A, so
#   they may execute concurrently when the graph is launched.
#
# Allocation queries:
# - _alloc_available(alloc, node) checks if a node can access an allocation. It checks
#   that the query node depends on the alloc node and that the allocation isn't freed
#   before the query node executes.
# - _alloc_freed(alloc, node) checks if an allocation is freed by the time execution
#   reaches the query node.
# - _alloc_inaccessible(alloc, node) checks if the query node is independent of an
#   allocation. This could be because the allocation executes later in the graph or
#   it executes in an independent (concurrent) section of the graph.


def _insert_alloc(device=None):
    device = wp.get_device(device)
    node = wp._src.context.runtime.core.wp_cuda_graph_insert_alloc_node(device.context, 1)
    if not node:
        raise RuntimeError("Failed to insert alloc node")
    return node


def _insert_free(alloc_node, device=None):
    device = wp.get_device(device)
    node = wp._src.context.runtime.core.wp_cuda_graph_insert_free_node(device.context, alloc_node)
    if not node:
        raise RuntimeError("Failed to insert free node")
    return node


def _insert_node(device=None):
    device = wp.get_device(device)
    node = wp._src.context.runtime.core.wp_cuda_graph_insert_empty_node(device.context)
    if not node:
        raise RuntimeError("Failed to insert empty node")
    return node


def _loopify(func, a, b):
    if not hasattr(a, "__len__"):
        a = (a,)
    if not hasattr(b, "__len__"):
        b = (b,)
    for i in a:
        for j in b:
            if not func(i, j):
                return False
    return True


class NodeDependencyResult(enum.IntEnum):
    DEPENDENT = 0  # argument node depends on referent node
    INDEPENDENT = 1  # argument node does not depend on referent node
    ERROR = -1  # an error occurred


def _depends_on(argument, referent):
    def impl(a, b):
        result = wp._src.context.runtime.core.wp_cuda_graph_node_depends_on(a, b)
        assert result != NodeDependencyResult.ERROR
        return result == NodeDependencyResult.DEPENDENT

    return _loopify(impl, argument, referent)


def _nodes_independent(node1, node2):
    def impl(a, b):
        return not _depends_on(a, b) and not _depends_on(b, a)

    return _loopify(impl, node1, node2)


class GraphAllocQueryResult(enum.IntEnum):
    AVAILABLE = 0  # query node can safely access the alloc
    FREED = 1  # alloc is freed before query node is reached
    INACCESSIBLE = 2  # alloc is not accessible by query node
    ERROR = -1  # an error occurred
    USE_AFTER_FREE = -2  # query node depends on the alloc but the free is independent of the query node (this indicates a critical failure of wp_free_device_async())


def _alloc_available(alloc, node):
    def impl(a, b):
        result = wp._src.context.runtime.core.wp_cuda_graph_alloc_query(a, b)
        assert result >= 0
        return result == GraphAllocQueryResult.AVAILABLE

    return _loopify(impl, alloc, node)


def _alloc_inaccessible(alloc, node):
    def impl(a, b):
        result = wp._src.context.runtime.core.wp_cuda_graph_alloc_query(a, b)
        assert result >= 0
        return result == GraphAllocQueryResult.INACCESSIBLE

    return _loopify(impl, alloc, node)


def _alloc_freed(alloc, node):
    def impl(a, b):
        result = wp._src.context.runtime.core.wp_cuda_graph_alloc_query(a, b)
        assert result >= 0
        return result == GraphAllocQueryResult.FREED

    return _loopify(impl, alloc, node)


# show graph for debugging
def _show_graph(graph):
    basename = "graph"
    dotname = f"{basename}.dot"
    imgname = f"{basename}.png"
    print(f"Writing {dotname}")
    wp.capture_debug_dot_print(graph, f"{basename}.dot", verbose=False)
    if shutil.which("dot"):
        print(f"Writing {imgname}")
        subprocess.run(
            ["dot", "-Tpng", f"{basename}.dot", f"-o{basename}.png"], capture_output=True, text=True, check=True
        )
        if shutil.which("xdg-open"):
            subprocess.run(["xdg-open", f"{basename}.png"], capture_output=True, text=True, check=True)


def test_cuda_graph_topo_alloc_sequential(test, device):
    """Test availability of sequential allocs."""

    # Expected topology:
    #
    #   alloc1
    #     |
    #   node1
    #     |
    #   alloc2
    #     |
    #   node2

    with wp.ScopedDevice(device):
        with wp.ScopedCapture(force_module_load=False) as capture:
            alloc1 = _insert_alloc()
            node1 = _insert_node()
            alloc2 = _insert_alloc()
            node2 = _insert_node()

        wp.capture_launch(capture.graph)

        assert _alloc_available(alloc1, (node1, node2))
        assert _alloc_available(alloc2, node2)
        assert _alloc_inaccessible(alloc2, node1)


def test_cuda_graph_topo_alloc_sequential_free(test, device):
    """Test sequential alloc/free operations."""

    # Expected topology:
    #
    #   alloc1
    #     |
    #   node1
    #     |
    #   free1
    #     |
    #   alloc2
    #     |
    #   node2
    #     |
    #   free2
    #     |
    #   node3

    with wp.ScopedDevice(device):
        with wp.ScopedCapture(force_module_load=False) as capture:
            alloc1 = _insert_alloc()
            node1 = _insert_node()
            free1 = _insert_free(alloc1)
            alloc2 = _insert_alloc()
            node2 = _insert_node()
            free2 = _insert_free(alloc2)
            node3 = _insert_node()

        wp.capture_launch(capture.graph)

        assert _alloc_available(alloc1, node1)
        assert _alloc_available(alloc2, node2)
        assert _alloc_freed(alloc1, alloc2)
        assert _alloc_freed(alloc2, node3)
        assert _depends_on(free1, node1)
        assert _depends_on(alloc2, free1)
        assert _depends_on(free2, node2)


def test_cuda_graph_topo_alloc_side_stream_independent(test, device):
    """Verify that alloc on an unjoined side stream is independent from the parent."""

    # Expected topology:
    #
    #      node1
    #      /   \
    #   alloc node3
    #     |
    #   node2

    with wp.ScopedDevice(device):
        with wp.ScopedCapture(force_module_load=False) as capture:
            node1 = _insert_node()
            with wp.ScopedStream(wp.Stream()):
                alloc = _insert_alloc()
                node2 = _insert_node()
            node3 = _insert_node()

        wp.capture_launch(capture.graph)

        assert _alloc_available(alloc, node2)
        assert _alloc_inaccessible(alloc, (node1, node3))
        assert _nodes_independent(node3, (alloc, node2))


def test_cuda_graph_topo_alloc_side_stream_independent_free(test, device):
    """Verify that alloc/free on an unjoined side stream doesn't serialize parent."""

    # Expected topology:
    #
    #      node1
    #      /   \
    #   alloc node3
    #     |
    #   node2
    #     |
    #   free

    with wp.ScopedDevice(device):
        stream1 = wp.Stream()
        with wp.ScopedCapture(force_module_load=False) as capture:
            node1 = _insert_node()
            with wp.ScopedStream(stream1):
                alloc = _insert_alloc()
                node2 = _insert_node()
                free = _insert_free(alloc)
            node3 = _insert_node()

        wp.capture_launch(capture.graph)

        assert _alloc_available(alloc, node2)
        assert _alloc_inaccessible(alloc, (node1, node3))
        assert _depends_on(free, node2)
        assert _nodes_independent(node3, (alloc, node2, free))


def test_cuda_graph_topo_alloc_side_stream_joined(test, device):
    """Verify that joining a side stream exposes its alloc to the parent."""

    # Expected topology:
    #
    #      node1
    #      /   \
    #   alloc   |
    #     |     |
    #   node2   |
    #      \   /
    #      node3

    with wp.ScopedDevice(device) as device:
        stream0 = device.stream
        stream1 = wp.Stream()
        with wp.ScopedCapture(force_module_load=False) as capture:
            node1 = _insert_node()
            with wp.ScopedStream(stream1):
                alloc = _insert_alloc()
                node2 = _insert_node()
            stream0.wait_stream(stream1)
            node3 = _insert_node()

        wp.capture_launch(capture.graph)

        assert _alloc_available(alloc, (node2, node3))
        assert _alloc_inaccessible(alloc, node1)
        assert _depends_on(node3, (node1, node2))


def test_cuda_graph_topo_alloc_fork(test, device):
    """Verify that a forked side stream inherits allocs from before the fork, but not from after the fork."""

    # Expected topology:
    #
    #      alloc1
    #        |
    #      node1
    #       / \
    #      /   \
    #  alloc2 node2
    #    |      |
    #  node3  node4

    with wp.ScopedDevice(device):
        stream1 = wp.Stream()
        with wp.ScopedCapture(force_module_load=False) as capture:
            alloc1 = _insert_alloc()
            node1 = _insert_node()
            # fork
            with wp.ScopedStream(stream1):
                node2 = _insert_node()
            alloc2 = _insert_alloc()
            node3 = _insert_node()
            # no fork
            with wp.ScopedStream(stream1, sync_enter=False):
                node4 = _insert_node()

        wp.capture_launch(capture.graph)

        assert _alloc_available(alloc1, (node1, node2, node3, node4))
        assert _alloc_available(alloc2, node3)
        assert _alloc_inaccessible(alloc2, (node1, node2, node4))
        assert _nodes_independent((alloc2, node3), (node2, node4))


def test_cuda_graph_topo_alloc_fork_free_on_main(test, device):
    """Test forked allocs freed on main stream without sync."""

    # Expected topology:
    #
    #      alloc1
    #        |
    #      node1
    #       / \
    #      /   \
    #  alloc2 node2
    #    |      |
    #  node3    |
    #    |      |
    #  free2  node4
    #     \    /
    #      \  /
    #      free1

    with wp.ScopedDevice(device):
        stream1 = wp.Stream()
        with wp.ScopedCapture(force_module_load=False) as capture:
            alloc1 = _insert_alloc()
            node1 = _insert_node()
            # fork
            with wp.ScopedStream(stream1):
                node2 = _insert_node()
            alloc2 = _insert_alloc()
            node3 = _insert_node()
            # no fork
            with wp.ScopedStream(stream1, sync_enter=False):
                node4 = _insert_node()

            # free2 should not serialize stream1
            free2 = _insert_free(alloc2)
            # free1 should serialize stream1
            free1 = _insert_free(alloc1)

        wp.capture_launch(capture.graph)

        assert _alloc_available(alloc1, (node1, node2, node3, node4))
        assert _alloc_available(alloc2, node3)
        assert _alloc_inaccessible(alloc2, (node1, node2, node4))
        assert _nodes_independent((alloc2, node3, free2), (node2, node4))
        assert _depends_on(free2, node3)
        assert _depends_on(free1, (node1, node2, node3, node4))


def test_cuda_graph_topo_alloc_fork_free_on_side(test, device):
    """Test forked allocs freed on side stream without sync."""

    # Expected topology:
    #
    #      alloc1
    #        |
    #      node1
    #       / \
    #      /   \
    #  alloc2 node2
    #    |      |
    #  node3    |
    #    |      |
    #  free2  node4
    #     \    /
    #      \  /
    #      free1

    with wp.ScopedDevice(device):
        stream1 = wp.Stream()
        with wp.ScopedCapture(force_module_load=False) as capture:
            alloc1 = _insert_alloc()
            node1 = _insert_node()
            # fork
            with wp.ScopedStream(stream1):
                node2 = _insert_node()
            alloc2 = _insert_alloc()
            node3 = _insert_node()
            # no fork
            with wp.ScopedStream(stream1, sync_enter=False):
                node4 = _insert_node()

                # free2 should not serialize stream1
                free2 = _insert_free(alloc2)
                # free1 should serialize stream1
                free1 = _insert_free(alloc1)

        wp.capture_launch(capture.graph)

        assert _alloc_available(alloc1, (node1, node2, node3, node4))
        assert _alloc_available(alloc2, node3)
        assert _alloc_inaccessible(alloc2, (node1, node2, node4))
        assert _nodes_independent((alloc2, node3, free2), (node2, node4))
        assert _depends_on(free2, node3)
        assert _depends_on(free1, (node1, node2, node3, node4))


def test_cuda_graph_topo_alloc_parallel_streams(test, device):
    """Verify that parallel side streams' allocs are mutually independent."""

    # Expected topology:
    #
    #   alloc1   alloc2
    #     |        |
    #   node1    node2

    with wp.ScopedDevice(device):
        stream1 = wp.Stream()
        stream2 = wp.Stream()
        with wp.ScopedCapture(force_module_load=False) as capture:
            with wp.ScopedStream(stream1):
                alloc1 = _insert_alloc()
                node1 = _insert_node()
            with wp.ScopedStream(stream2):
                alloc2 = _insert_alloc()
                node2 = _insert_node()

        wp.capture_launch(capture.graph)

        assert _alloc_available(alloc1, node1)
        assert _alloc_available(alloc2, node2)
        assert _alloc_inaccessible(alloc1, node2)
        assert _alloc_inaccessible(alloc2, node1)
        assert _nodes_independent((alloc1, node1), (alloc2, node2))


def test_cuda_graph_topo_alloc_parallel_streams_free_on_sides(test, device):
    """Keep independent streams concurrent when freeing side-stream allocations."""

    # Expected topology:
    #
    #   alloc1   alloc2
    #     |        |
    #   node1    node2
    #     |        |
    #   free1    free2

    with wp.ScopedDevice(device):
        stream1 = wp.Stream()
        stream2 = wp.Stream()
        with wp.ScopedCapture(force_module_load=False) as capture:
            with wp.ScopedStream(stream1):
                alloc1 = _insert_alloc()
                node1 = _insert_node()
                free1 = _insert_free(alloc1)
            with wp.ScopedStream(stream2):
                alloc2 = _insert_alloc()
                node2 = _insert_node()
                free2 = _insert_free(alloc2)

        wp.capture_launch(capture.graph)

        assert _alloc_available(alloc1, node1)
        assert _alloc_available(alloc2, node2)
        assert _alloc_inaccessible(alloc1, node2)
        assert _alloc_inaccessible(alloc2, node1)
        assert _nodes_independent((alloc1, node1, free1), (alloc2, node2, free2))
        assert _depends_on(free1, node1)
        assert _depends_on(free2, node2)


def test_cuda_graph_topo_alloc_parallel_streams_free_on_main(test, device):
    """Keep independent streams concurrent when freeing allocations on the main stream."""

    # Expected topology:
    #
    #   alloc1   alloc2
    #     |        |
    #   node1    node2
    #     |        |
    #   free1    free2

    with wp.ScopedDevice(device):
        stream1 = wp.Stream()
        stream2 = wp.Stream()
        with wp.ScopedCapture(force_module_load=False) as capture:
            with wp.ScopedStream(stream1):
                alloc1 = _insert_alloc()
                node1 = _insert_node()
            with wp.ScopedStream(stream2):
                alloc2 = _insert_alloc()
                node2 = _insert_node()
            free1 = _insert_free(alloc1)
            free2 = _insert_free(alloc2)

        wp.capture_launch(capture.graph)

        assert _alloc_available(alloc1, node1)
        assert _alloc_available(alloc2, node2)
        assert _alloc_inaccessible(alloc1, node2)
        assert _alloc_inaccessible(alloc2, node1)
        assert _nodes_independent((alloc1, node1, free1), (alloc2, node2, free2))
        assert _depends_on(free1, node1)
        assert _depends_on(free2, node2)


def test_cuda_graph_topo_alloc_parallel_streams_free_on_other(test, device):
    """Keep independent streams concurrent when freeing allocations on another stream."""

    # Expected topology:
    #
    #   alloc1   alloc2
    #     |        |
    #   node1    node2
    #     |        |
    #   free1    free2

    with wp.ScopedDevice(device):
        stream1 = wp.Stream()
        stream2 = wp.Stream()
        stream3 = wp.Stream()
        with wp.ScopedCapture(force_module_load=False) as capture:
            with wp.ScopedStream(stream1):
                alloc1 = _insert_alloc()
                node1 = _insert_node()
            with wp.ScopedStream(stream2):
                alloc2 = _insert_alloc()
                node2 = _insert_node()

            # stream3 is not part of the capture
            with wp.ScopedStream(stream3, sync_enter=False):
                free1 = _insert_free(alloc1)
                free2 = _insert_free(alloc2)

        wp.capture_launch(capture.graph)

        assert _alloc_available(alloc1, node1)
        assert _alloc_available(alloc2, node2)
        assert _alloc_inaccessible(alloc1, node2)
        assert _alloc_inaccessible(alloc2, node1)
        assert _nodes_independent((alloc1, node1, free1), (alloc2, node2, free2))
        assert _depends_on(free1, node1)
        assert _depends_on(free2, node2)


def test_cuda_graph_topo_alloc_parallel_streams_joined(test, device):
    """Verify that joining parallel side streams exposes both allocs to the parent."""

    # Expected topology:
    #
    #   alloc1  alloc2
    #     |       |
    #    node1  node2  node3
    #        \    |    /
    #         \   |   /
    #           node4
    #             |
    #           free1
    #             |
    #           free2
    #             |
    #           node5

    with wp.ScopedDevice(device) as device:
        stream0 = device.stream
        stream1 = wp.Stream()
        stream2 = wp.Stream()
        with wp.ScopedCapture(force_module_load=False) as capture:
            with wp.ScopedStream(stream1):
                alloc1 = _insert_alloc()
                node1 = _insert_node()
            with wp.ScopedStream(stream2):
                alloc2 = _insert_alloc()
                node2 = _insert_node()
            node3 = _insert_node()

            stream0.wait_stream(stream1)
            stream0.wait_stream(stream2)
            node4 = _insert_node()

            free1 = _insert_free(alloc1)
            free2 = _insert_free(alloc2)
            node5 = _insert_node()

        wp.capture_launch(capture.graph)

        assert _alloc_available(alloc1, node1)
        assert _alloc_available(alloc2, node2)
        assert _alloc_inaccessible(alloc1, node2)
        assert _alloc_inaccessible(alloc2, node1)
        assert _alloc_inaccessible((alloc1, alloc2), node3)
        assert _alloc_available((alloc1, alloc2), node4)
        assert _alloc_freed((alloc1, alloc2), node5)
        assert _nodes_independent((alloc1, node1), (alloc2, node2))
        assert _nodes_independent(node3, (alloc1, node1, alloc2, node2))
        assert _depends_on(free1, (node1, node2, node3, node4))
        assert _depends_on(free2, (node1, node2, node3, node4))


def test_cuda_graph_topo_alloc_nested_streams_chain(test, device):
    """Verify that nested ``ScopedStream`` blocks chain alloc visibility."""

    # Expected topology:
    #
    #   alloc1
    #     |
    #   node1
    #     |
    #   alloc2
    #     |
    #   node2
    #     |
    #   alloc3
    #     |
    #   node3

    with wp.ScopedDevice(device):
        stream1 = wp.Stream()
        stream2 = wp.Stream()
        with wp.ScopedCapture(force_module_load=False) as capture:
            alloc1 = _insert_alloc()
            node1 = _insert_node()
            with wp.ScopedStream(stream1):
                alloc2 = _insert_alloc()
                node2 = _insert_node()
                with wp.ScopedStream(stream2):
                    alloc3 = _insert_alloc()
                    node3 = _insert_node()

        wp.capture_launch(capture.graph)

        assert _alloc_available(alloc1, (node1, node2, node3))
        assert _alloc_available(alloc2, (node2, node3))
        assert _alloc_available(alloc3, node3)
        assert _alloc_inaccessible(alloc2, node1)
        assert _alloc_inaccessible(alloc3, (node1, node2))


def test_cuda_graph_topo_alloc_nested_streams_chain_free(test, device):
    """Verify that nested ``ScopedStream`` blocks chain alloc visibility."""

    # Expected topology:
    #
    #   alloc1
    #     |
    #   node1
    #     |
    #   alloc2
    #     |
    #   node2
    #     |
    #   alloc3
    #     |
    #   node3
    #     |
    #   free3
    #     |
    #   free2
    #     |
    #   free1

    with wp.ScopedDevice(device):
        stream1 = wp.Stream()
        stream2 = wp.Stream()
        with wp.ScopedCapture(force_module_load=False) as capture:
            alloc1 = _insert_alloc()
            node1 = _insert_node()
            with wp.ScopedStream(stream1):
                alloc2 = _insert_alloc()
                node2 = _insert_node()
                with wp.ScopedStream(stream2):
                    alloc3 = _insert_alloc()
                    node3 = _insert_node()
                    free3 = _insert_free(alloc3)
                free2 = _insert_free(alloc2)
            free1 = _insert_free(alloc1)

        wp.capture_launch(capture.graph)

        assert _alloc_available(alloc1, (node1, node2, node3))
        assert _alloc_available(alloc2, (node2, node3))
        assert _alloc_available(alloc3, node3)
        assert _alloc_inaccessible(alloc2, node1)
        assert _alloc_inaccessible(alloc3, (node1, node2))
        assert _depends_on((free1, free2, free3), (node1, node2, node3))


def test_cuda_graph_topo_alloc_free_serializes_dependent_streams_only(test, device):
    """Free serializes streams that depend on the allocation, independent streams are not affected."""

    # Expected topology:
    #
    #   node1  node2     alloc
    #     |      |        / \
    #     |      |       /   \
    #   node5  node6  node3 node4
    #                    \   /
    #                     \ /
    #                    free
    #                     / \
    #                    /   \
    #                 node7 node8

    with wp.ScopedDevice(device) as device:
        stream1 = wp.Stream()
        stream2 = wp.Stream()
        stream3 = wp.Stream()
        stream4 = wp.Stream()
        with wp.ScopedCapture(force_module_load=False) as capture:
            # stream1 and stream2 are independent of the alloc
            with wp.ScopedStream(stream1):
                node1 = _insert_node()
            with wp.ScopedStream(stream2):
                node2 = _insert_node()

            alloc = _insert_alloc()

            # stream3 and stream4 are dependent on the alloc
            with wp.ScopedStream(stream3):
                node3 = _insert_node()
            with wp.ScopedStream(stream4):
                node4 = _insert_node()

            free = _insert_free(alloc)

            with wp.ScopedStream(stream1, sync_enter=False):
                node5 = _insert_node()
            with wp.ScopedStream(stream2, sync_enter=False):
                node6 = _insert_node()

            with wp.ScopedStream(stream3, sync_enter=False):
                node7 = _insert_node()
            with wp.ScopedStream(stream4, sync_enter=False):
                node8 = _insert_node()

        wp.capture_launch(capture.graph)

        assert _alloc_available(alloc, (node3, node4))
        assert _alloc_inaccessible(alloc, (node1, node2))
        assert _alloc_inaccessible(alloc, (node5, node6))
        assert _alloc_freed(alloc, (node7, node8))
        assert _depends_on(free, (node3, node4))
        assert _nodes_independent((node1, node5), (node2, node6))
        assert _nodes_independent((node1, node5), (alloc, node3, node4, free, node7, node8))
        assert _nodes_independent((node2, node6), (alloc, node3, node4, free, node7, node8))
        assert _nodes_independent(node3, node4)
        assert _nodes_independent(node7, node8)


def test_cuda_external_capture_retains_modules_until_graph_destroy(test, device):
    """Verify external CUDA captures retain ModuleExecs until CUDA destroys each enclosing graph."""
    try:
        cuda_driver = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
    except OSError:
        test.skipTest("CUDA driver library is unavailable")

    cuda_driver.cuStreamBeginCapture_v2.argtypes = [ctypes.c_void_p, ctypes.c_int]
    cuda_driver.cuStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    cuda_driver.cuStreamSynchronize.argtypes = [ctypes.c_void_p]
    cuda_driver.cuGraphInstantiateWithFlags.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_ulonglong,
    ]
    cuda_driver.cuGraphLaunch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    cuda_driver.cuGraphExecDestroy.argtypes = [ctypes.c_void_p]
    cuda_driver.cuGraphDestroy.argtypes = [ctypes.c_void_p]

    @wp.kernel(module="unique")
    def ext_scale_kernel(src: wp.array[float], dst: wp.array[float], factor: float):
        i = wp.tid()
        dst[i] = src[i] * factor

    @wp.kernel(module="unique")
    def ext_scale_kernel_b(src: wp.array[float], dst: wp.array[float], factor: float):
        i = wp.tid()
        dst[i] = src[i] * factor

    @wp.kernel(module="unique")
    def unrelated_kernel(dst: wp.array[float]):
        i = wp.tid()
        dst[i] = 0.0

    module = ext_scale_kernel.module
    module_b = ext_scale_kernel_b.module
    unrelated_module = unrelated_kernel.module
    stream = wp.Stream(device)
    stream_ptr = ctypes.c_void_p(stream.cuda_stream)
    with wp.ScopedStream(stream, sync_enter=False):
        src = wp.array(np.arange(16, dtype=np.float32), device=device)
        out1 = wp.zeros(16, dtype=float, device=device)
        out2 = wp.zeros(16, dtype=float, device=device)
        out3 = wp.zeros(16, dtype=float, device=device)

    graph1 = ctypes.c_void_p()
    graph_exec1 = ctypes.c_void_p()
    graph2 = ctypes.c_void_p()
    graph_exec2 = ctypes.c_void_p()
    graph_tl = ctypes.c_void_p()
    graph_exec_tl = ctypes.c_void_p()
    aborted_graph = ctypes.c_void_p()
    invalid_graph = ctypes.c_void_p()
    loop_graph = ctypes.c_void_p()

    def _wait_for_release(ref):
        # on_graph_destroy arrives asynchronously on a CUDA driver thread
        deadline = time.monotonic() + 10.0
        while True:
            wp.synchronize_device(device)
            gc.collect()
            if ref() is None:
                return
            if time.monotonic() > deadline:
                test.fail("external capture ModuleExec was not released after graph destruction")
            time.sleep(0.01)

    def _wait_for_pending_increase(before_count):
        deadline = time.monotonic() + 10.0
        while True:
            if wp._src.context.runtime.core.wp_cuda_pop_destroyed_external_captures(None, 0) > before_count:
                return
            if time.monotonic() > deadline:
                test.fail("external capture destruction notification did not arrive before deadline")
            time.sleep(0.01)

    try:
        with wp.ScopedDevice(device):
            # A single external capture can use modules on several GPUs.
            peer = next((d for d in get_selected_cuda_test_devices() if d.ordinal != device.ordinal), None)
            if peer is not None:
                peer_stream = wp.get_stream(peer)
                peer_data = wp.ones(16, dtype=float, device=peer)
                wp.load_module(module=module_b, device=peer)
                peer_exec_ref = weakref.ref(module_b.execs[(peer.context, module_b.options["block_dim"])])

            wp.load_module(module=module, device=device)
            exec1 = module.execs[(device.context, module.options["block_dim"])]
            exec1_ref = weakref.ref(exec1)
            del exec1

            # CU_STREAM_CAPTURE_MODE_RELAXED = 2
            test.assertEqual(cuda_driver.cuStreamBeginCapture_v2(stream_ptr, 2), 0)
            with wp.ScopedCapture(stream=stream, external=True):
                with (
                    suppress_native_error_output(),
                    test.assertRaisesRegex(RuntimeError, "already registered with Warp"),
                ):
                    wp.capture_begin(stream=stream, external=True)
                wp.launch(ext_scale_kernel, dim=16, inputs=[src, out1, 2.0], stream=stream)
                if peer is not None:
                    peer_stream.wait_stream(stream)
                    wp.launch(ext_scale_kernel_b, dim=16, inputs=[peer_data, peer_data, 2.0], stream=peer_stream)
                    stream.wait_stream(peer_stream)
            test.assertEqual(cuda_driver.cuStreamEndCapture(stream_ptr, ctypes.byref(graph1)), 0)
            test.assertEqual(cuda_driver.cuGraphInstantiateWithFlags(ctypes.byref(graph_exec1), graph1, 0), 0)

            module.unload()
            gc.collect()
            test.assertIsNotNone(exec1_ref())

            # Capture 2: two Warp external captures from distinct modules inside one enclosing graph
            wp.load_module(module=module, device=device)
            exec2 = module.execs[(device.context, module.options["block_dim"])]
            exec2_ref = weakref.ref(exec2)
            del exec2

            wp.load_module(module=module_b, device=device)
            exec2b = module_b.execs[(device.context, module_b.options["block_dim"])]
            exec2b_ref = weakref.ref(exec2b)
            del exec2b

            test.assertEqual(cuda_driver.cuStreamBeginCapture_v2(stream_ptr, 2), 0)
            with wp.ScopedCapture(stream=stream, external=True):
                wp.launch(ext_scale_kernel, dim=16, inputs=[src, out2, 3.0], stream=stream)
            with wp.ScopedCapture(stream=stream, external=True):
                wp.launch(ext_scale_kernel_b, dim=16, inputs=[out2, out2, 2.0], stream=stream)
            test.assertEqual(cuda_driver.cuStreamEndCapture(stream_ptr, ctypes.byref(graph2)), 0)
            test.assertEqual(cuda_driver.cuGraphInstantiateWithFlags(ctypes.byref(graph_exec2), graph2, 0), 0)

            module.unload()
            module_b.unload()
            gc.collect()
            test.assertIsNotNone(exec1_ref())
            test.assertIsNotNone(exec2_ref())
            test.assertIsNotNone(exec2b_ref())

            # Both graphs still execute with their own retained CUDA modules after module.unload()
            test.assertEqual(cuda_driver.cuGraphLaunch(graph_exec1, stream_ptr), 0)
            test.assertEqual(cuda_driver.cuGraphLaunch(graph_exec2, stream_ptr), 0)
            wp.synchronize_device(device)
            assert_np_equal(out1.numpy(), np.arange(16, dtype=np.float32) * 2.0)
            assert_np_equal(out2.numpy(), np.arange(16, dtype=np.float32) * 6.0)

            # Destroying graph 1 without draining first must not invalidate a subsequent
            # THREAD_LOCAL external capture (including an unrelated Module.unload() while capturing).
            pending_before = wp._src.context.runtime.core.wp_cuda_pop_destroyed_external_captures(None, 0)
            test.assertEqual(cuda_driver.cuGraphExecDestroy(graph_exec1), 0)
            graph_exec1 = ctypes.c_void_p()
            test.assertEqual(cuda_driver.cuGraphDestroy(graph1), 0)
            graph1 = ctypes.c_void_p()

            _wait_for_pending_increase(pending_before)

            wp.load_module(module=module, device=device)
            # CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1
            test.assertEqual(cuda_driver.cuStreamBeginCapture_v2(stream_ptr, 1), 0)
            # Calling unload() on an unloaded module performs no CUDA calls on its own, so it
            # must not drain retired external captures or trigger cuModuleUnload during capture.
            test.assertEqual(unrelated_module.execs, {})
            unrelated_module.unload()
            test.assertGreater(
                wp._src.context.runtime.core.wp_cuda_pop_destroyed_external_captures(None, 0), pending_before
            )
            with wp.ScopedCapture(stream=stream, external=True):
                pass
            with wp.ScopedCapture(stream=stream, external=True):
                wp.launch(ext_scale_kernel, dim=16, inputs=[src, out3, 4.0], stream=stream)
            test.assertEqual(cuda_driver.cuStreamEndCapture(stream_ptr, ctypes.byref(graph_tl)), 0)
            # Keep the module alive until cleanup can run on this GPU outside capture.
            test.assertIsNotNone(exec1_ref())
            wp._src.context.runtime._release_destroyed_external_captures(device.context)
            test.assertIsNone(exec1_ref())
            if peer is not None:
                test.assertIsNotNone(peer_exec_ref())
                wp.synchronize_device(peer)
                test.assertIsNone(peer_exec_ref())

            test.assertEqual(cuda_driver.cuGraphInstantiateWithFlags(ctypes.byref(graph_exec_tl), graph_tl, 0), 0)
            test.assertEqual(cuda_driver.cuGraphLaunch(graph_exec_tl, stream_ptr), 0)
            wp.synchronize_device(device)
            assert_np_equal(out3.numpy(), np.arange(16, dtype=np.float32) * 4.0)

            pending_before_tl = wp._src.context.runtime.core.wp_cuda_pop_destroyed_external_captures(None, 0)
            test.assertEqual(cuda_driver.cuGraphExecDestroy(graph_exec_tl), 0)
            graph_exec_tl = ctypes.c_void_p()
            test.assertEqual(cuda_driver.cuGraphDestroy(graph_tl), 0)
            graph_tl = ctypes.c_void_p()
            _wait_for_pending_increase(pending_before_tl)
            wp.synchronize_device(device)

            # Graph 1's exec1 is released while both executables in graph 2 remain alive.
            _wait_for_release(exec1_ref)
            test.assertIsNotNone(exec2_ref())
            test.assertIsNotNone(exec2b_ref())

            # Destroying graph 2's source CUgraph while keeping graph_exec2 alive must retain both.
            test.assertEqual(cuda_driver.cuGraphDestroy(graph2), 0)
            graph2 = ctypes.c_void_p()
            module.unload()
            module_b.unload()
            wp.synchronize_device(device)
            gc.collect()
            test.assertIsNotNone(exec2_ref())
            test.assertIsNotNone(exec2b_ref())

            # Surviving graph_exec2 remains launchable and produces fresh output.
            with wp.ScopedStream(stream, sync_enter=False):
                out2.zero_()
            test.assertEqual(cuda_driver.cuGraphLaunch(graph_exec2, stream_ptr), 0)
            wp.synchronize_device(device)
            assert_np_equal(out2.numpy(), np.arange(16, dtype=np.float32) * 6.0)
            test.assertIsNotNone(exec2_ref())
            test.assertIsNotNone(exec2b_ref())

            # Destroying the surviving executable releases both executables retained in graph 2.
            test.assertEqual(cuda_driver.cuGraphExecDestroy(graph_exec2), 0)
            graph_exec2 = ctypes.c_void_p()
            _wait_for_release(exec2_ref)
            _wait_for_release(exec2b_ref)

            # A discarded (uninstantiated) external capture must not leak its retained ModuleExec.
            module.unload()
            wp.load_module(module=module, device=device)
            exec3 = module.execs[(device.context, module.options["block_dim"])]
            exec3_ref = weakref.ref(exec3)
            del exec3

            test.assertEqual(cuda_driver.cuStreamBeginCapture_v2(stream_ptr, 2), 0)
            with wp.ScopedCapture(stream=stream, external=True):
                wp.launch(ext_scale_kernel, dim=16, inputs=[src, out3, 5.0], stream=stream)
            # End and immediately destroy the uninstantiated graph (as happens when capture is discarded).
            test.assertEqual(cuda_driver.cuStreamEndCapture(stream_ptr, ctypes.byref(aborted_graph)), 0)
            test.assertEqual(cuda_driver.cuGraphDestroy(aborted_graph), 0)
            aborted_graph = ctypes.c_void_p()

            module.unload()
            _wait_for_release(exec3_ref)

            # An invalidated external capture (where cuStreamEndCapture fails with a NULL graph)
            # must also release its retained ModuleExec.
            wp.load_module(module=module, device=device)
            exec4 = module.execs[(device.context, module.options["block_dim"])]
            exec4_ref = weakref.ref(exec4)
            del exec4

            test.assertEqual(cuda_driver.cuStreamBeginCapture_v2(stream_ptr, 1), 0)
            with wp.ScopedCapture(stream=stream, external=True):
                wp.launch(ext_scale_kernel, dim=16, inputs=[src, out3, 7.0], stream=stream)
            # Synchronizing a capturing stream invalidates the capture (CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED = 900).
            test.assertNotEqual(cuda_driver.cuStreamSynchronize(stream_ptr), 0)
            # Ending an invalidated capture fails (CUDA_ERROR_STREAM_CAPTURE_INVALIDATED = 901) with a NULL graph.
            test.assertNotEqual(cuda_driver.cuStreamEndCapture(stream_ptr, ctypes.byref(invalid_graph)), 0)
            test.assertFalse(invalid_graph)

            module.unload()
            _wait_for_release(exec4_ref)

            # External-capture-only workloads that never call wp.synchronize*() still drain
            # retired entries on subsequent external captures without unbounded registry growth.
            wp.load_module(module=module, device=device)
            baseline_retained = len(wp._src.context.runtime._external_captures)
            for _ in range(5):
                test.assertEqual(cuda_driver.cuStreamBeginCapture_v2(stream_ptr, 1), 0)
                with wp.ScopedCapture(stream=stream, external=True):
                    wp.launch(ext_scale_kernel, dim=16, inputs=[src, out3, 1.0], stream=stream)
                test.assertEqual(cuda_driver.cuStreamEndCapture(stream_ptr, ctypes.byref(loop_graph)), 0)
                pending_before = wp._src.context.runtime.core.wp_cuda_pop_destroyed_external_captures(None, 0)
                test.assertEqual(cuda_driver.cuGraphDestroy(loop_graph), 0)
                loop_graph = ctypes.c_void_p()
                _wait_for_pending_increase(pending_before)
            test.assertLessEqual(len(wp._src.context.runtime._external_captures), baseline_retained + 1)
            wp.synchronize_device(device)
            test.assertEqual(len(wp._src.context.runtime._external_captures), baseline_retained)
    finally:
        with wp.ScopedDevice(device):
            destroyed_handles = False
            try:
                if wp._src.context.runtime.core.wp_cuda_stream_is_capturing(stream_ptr.value):
                    cleanup_graph = ctypes.c_void_p()
                    cuda_driver.cuStreamEndCapture(stream_ptr, ctypes.byref(cleanup_graph))
                    destroyed_handles = True
                    if cleanup_graph:
                        cuda_driver.cuGraphDestroy(cleanup_graph)
                wp.synchronize_device(device)
            finally:
                for handle in (graph_exec1, graph_exec2, graph_exec_tl):
                    if handle:
                        cuda_driver.cuGraphExecDestroy(handle)
                        destroyed_handles = True
                for handle in (graph1, graph2, graph_tl, aborted_graph, invalid_graph, loop_graph):
                    if handle:
                        cuda_driver.cuGraphDestroy(handle)
                        destroyed_handles = True
                if destroyed_handles:
                    deadline = time.monotonic() + 2.0
                    while wp._src.context.runtime._external_captures and time.monotonic() < deadline:
                        wp._src.context.runtime._release_destroyed_external_captures(device.context)
                        gc.collect()
                        if not wp._src.context.runtime._external_captures:
                            break
                        time.sleep(0.01)


devices = get_test_devices()
devices_with_cuda_graph_module_load = get_test_devices_with_cuda_graph_module_load()
devices_with_graph_capture_allocation_and_cuda_graph_module_load = (
    get_test_devices_with_graph_capture_allocation_and_cuda_graph_module_load()
)
cuda_devices_with_cuda_graph_module_load = [device for device in devices_with_cuda_graph_module_load if device.is_cuda]

add_function_test(
    TestGraph,
    "test_graph_single_kernel",
    test_graph_single_kernel,
    devices=devices_with_cuda_graph_module_load,
)
add_function_test(
    TestGraph,
    "test_graph_multiple_kernels",
    test_graph_multiple_kernels,
    devices=devices_with_cuda_graph_module_load,
)
add_function_test(
    TestGraph,
    "test_graph_replay_multiple",
    test_graph_replay_multiple,
    devices=devices_with_cuda_graph_module_load,
)
add_function_test(
    TestGraph,
    "test_capture_debug_dot_print_null_in_path",
    test_capture_debug_dot_print_null_in_path,
    devices=devices,
)
add_function_test(TestGraph, "test_graph_memcpy", test_graph_memcpy, devices=devices)
add_function_test(TestGraph, "test_graph_memset", test_graph_memset, devices=devices)
add_function_test(TestGraph, "test_graph_fill_replay", test_graph_fill_replay, devices=devices)
add_function_test(
    TestGraph,
    "test_cuda_graph_memset_root_pending_work",
    test_cuda_graph_memset_root_pending_work,
    devices=get_selected_cuda_test_devices(),
)
add_function_test(
    TestGraph,
    "test_graph_fill_noncontiguous_replay",
    test_graph_fill_noncontiguous_replay,
    devices=devices,
)
add_function_test(TestGraph, "test_graph_fill_indexed_replay", test_graph_fill_indexed_replay, devices=devices)
add_function_test(
    TestGraph,
    "test_graph_copy_noncontiguous_cpu_rejected",
    test_graph_copy_noncontiguous_cpu_rejected,
    devices=devices,
)
add_function_test(
    TestGraph,
    "test_graph_fill_drives_capture_while",
    test_graph_fill_drives_capture_while,
    devices=devices_with_cuda_graph_module_load,
)
add_function_test(
    TestGraph,
    "test_graph_launch_array_access_mode_checked_cuda_capture",
    test_graph_launch_array_access_mode_checked_cuda_capture,
    devices=cuda_devices_with_cuda_graph_module_load,
)
add_function_test(
    TestGraph,
    "test_graph_launch_array_access_mode_checked_peer_access_cuda_capture",
    test_graph_launch_array_access_mode_checked_peer_access_cuda_capture,
)
add_function_test(
    TestGraph,
    "test_graph_launch_array_access_mode_checked_mempool_access_cuda_capture",
    test_graph_launch_array_access_mode_checked_mempool_access_cuda_capture,
)
add_function_test(
    TestGraph,
    "test_graph_alloc",
    test_graph_alloc,
    devices=devices_with_graph_capture_allocation_and_cuda_graph_module_load,
)

# CUDA-only tests
cuda_devices = get_selected_cuda_test_devices_with_mempool()

add_function_test(
    TestGraph,
    "test_cuda_capture_apic_disabled_does_not_retain_caller",
    test_cuda_capture_apic_disabled_does_not_retain_caller,
    devices=cuda_devices,
)
add_function_test(
    TestGraph,
    "test_cuda_external_capture_retains_modules_until_graph_destroy",
    test_cuda_external_capture_retains_modules_until_graph_destroy,
    devices=get_selected_cuda_test_devices(),
)
add_function_test(
    TestGraph,
    "test_cuda_graph_alloc_free_preserves_merged_frontier",
    test_cuda_graph_alloc_free_preserves_merged_frontier,
    devices=cuda_devices,
)
add_function_test(
    TestGraph,
    "test_cuda_graph_alloc_retained_release",
    test_cuda_graph_alloc_retained_release,
    devices=cuda_devices,
)
add_function_test(
    TestGraph,
    "test_cuda_graph_alloc_transient_stream",
    test_cuda_graph_alloc_transient_stream,
    devices=cuda_devices,
)

# CUDA graph topology tests.
_topo_tests = [
    test_cuda_graph_topo_alloc_sequential,
    test_cuda_graph_topo_alloc_sequential_free,
    test_cuda_graph_topo_alloc_side_stream_independent,
    test_cuda_graph_topo_alloc_side_stream_independent_free,
    test_cuda_graph_topo_alloc_side_stream_joined,
    test_cuda_graph_topo_alloc_fork,
    test_cuda_graph_topo_alloc_fork_free_on_main,
    test_cuda_graph_topo_alloc_fork_free_on_side,
    test_cuda_graph_topo_alloc_parallel_streams,
    test_cuda_graph_topo_alloc_parallel_streams_free_on_sides,
    test_cuda_graph_topo_alloc_parallel_streams_free_on_main,
    test_cuda_graph_topo_alloc_parallel_streams_free_on_other,
    test_cuda_graph_topo_alloc_parallel_streams_joined,
    test_cuda_graph_topo_alloc_nested_streams_chain,
    test_cuda_graph_topo_alloc_nested_streams_chain_free,
    test_cuda_graph_topo_alloc_free_serializes_dependent_streams_only,
]
for _topo_test in _topo_tests:
    add_function_test(TestGraph, _topo_test.__name__, _topo_test, devices=cuda_devices)

if __name__ == "__main__":
    unittest.main(verbosity=2)
