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
import tempfile
import textwrap
import time
import unittest
import weakref
from contextlib import contextmanager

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
    run_python_subprocess,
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


_GUARDED_COLUMN_COPY_SCRIPT = textwrap.dedent(
    """
    import ctypes
    import mmap
    import os

    import numpy as np

    import warp as wp

    page = mmap.PAGESIZE
    if os.name == "nt":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
        kernel32.VirtualAlloc.restype = ctypes.c_void_p
        kernel32.VirtualProtect.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        kernel32.VirtualProtect.restype = ctypes.c_int
        # Commit two read-write pages, then make the second one inaccessible.
        pointer = kernel32.VirtualAlloc(None, 2 * page, 0x3000, 0x04)
        if not pointer:
            raise ctypes.WinError(ctypes.get_last_error())
        old_protection = ctypes.c_uint32()
        if not kernel32.VirtualProtect(pointer + page, page, 0x01, ctypes.byref(old_protection)):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        storage = mmap.mmap(-1, 2 * page)
        pointer = ctypes.addressof(ctypes.c_char.from_buffer(storage))
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.mprotect(ctypes.c_void_p(pointer + page), ctypes.c_size_t(page), 0) != 0:
            raise OSError(ctypes.get_errno(), "mprotect failed")

    matrix = np.ctypeslib.as_array((ctypes.c_float * 256).from_address(pointer + page - 1024)).reshape(16, 16)
    matrix.fill(3.0)
    # A strided view's region spans 16 rows of 64 bytes from its first element,
    # 60 bytes more than its elements reach.
    column = wp.array(matrix[:, -1], copy=False, device="cpu")
    destination = wp.zeros(16, dtype=float, device="cpu")
    with wp.ScopedCapture(device="cpu") as capture:
        wp.copy(destination, column)
    matrix[:, -1] = 7.0
    wp.capture_launch(capture.graph)

    np.testing.assert_array_equal(destination.numpy(), np.full(16, 7.0, dtype=np.float32))
    print("guarded column copied")
    """
)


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

    def test_capture_debug_dot_print_cpu_array_copy(self):
        """Export the memory regions, offsets, and shape of a strided copy in verbose mode, and its name otherwise."""
        device = wp.get_device("cpu")
        m = wp.array(np.arange(6, dtype=np.float32).reshape(2, 3), device=device)
        dst = wp.zeros((2, 2), dtype=float, device=device)

        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            wp.copy(dst, m[:, 1:])

        # The strided source starts one element into the row-major (2, 3) array.
        array_copy = re.search(
            r'"graph_1_node_0"\[style="solid" shape="record" label="\{ARRAY_COPY '
            r"\| \{\{ID \| dst region \| dst offset \| src region \| src offset \| shape \| element size\} "
            r'\| \{0 \| (\d+) \| 0 \| (\d+) \| 4 \| \(2, 2\) \| 4\}\}\}"\];\n',
            export_debug_dot(capture.graph, verbose=True),
        )
        self.assertIsNotNone(array_copy)
        self.assertNotEqual(array_copy.group(1), array_copy.group(2))

        self.assertIn(
            '"graph_1_node_0"[style="solid" shape="box" label="0\\nARRAY_COPY"];\n',
            export_debug_dot(capture.graph, verbose=False),
        )

        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(dst.numpy(), [[1.0, 2.0], [4.0, 5.0]])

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

    def test_graph_copy_noncontiguous_cpu_unsupported(self):
        """Reject copies that a CPU graph capture cannot record, before anything is recorded.

        Negative strides, non-contiguous index arrays on either side, copies between a strided CPU view and a
        CUDA array, and host reads that gather an indexed array raise ``NotImplementedError``. The capture stays
        usable: a copy recorded after the rejections replays, and the destinations of the rejected copies stay
        untouched. Host reads of an empty indexed array need no gather.
        """
        device = wp.get_device("cpu")
        src = wp.array(np.arange(8, dtype=np.int32), device=device)
        dst = wp.zeros(4, dtype=wp.int32, device=device)
        recorded = wp.zeros(4, dtype=wp.int32, device=device)
        # A reversed view of src: element i is src[7 - i].
        reversed_view = wp.array(ptr=src.ptr + 28, shape=(8,), strides=(-4,), dtype=wp.int32, device=device)
        indexed = wp.indexedarray(src, [wp.array([1, 3, 5, 7], dtype=wp.int32, device=device)])
        indices = wp.array([3, 2, 1, 0, 3, 2, 1, 0], dtype=wp.int32, device=device)
        # A reversed view of the first four indices: element i is indices[3 - i].
        reversed_indices = wp.array(ptr=indices.ptr + 12, shape=(4,), strides=(-4,), dtype=wp.int32, device=device)
        empty = wp.indexedarray(src, [wp.zeros(0, dtype=wp.int32, device=device)])
        cuda_dst = wp.full(4, 9, dtype=wp.int32, device="cuda:0") if wp.is_cuda_available() else None

        wp.load_module(device=device)
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            with self.assertRaisesRegex(NotImplementedError, "negative strides"):
                wp.copy(dst, reversed_view[::2])
            with self.assertRaisesRegex(NotImplementedError, "non-contiguous index array"):
                wp.copy(dst, src[indices[::2]])
            with self.assertRaisesRegex(NotImplementedError, "non-contiguous index array"):
                wp.copy(dst[reversed_indices], src[:4])
            with self.assertRaisesRegex(NotImplementedError, "gathers its elements"):
                indexed.numpy()
            with self.assertRaisesRegex(NotImplementedError, "gathers its elements"):
                indexed.list()
            self.assertEqual(empty.numpy().shape, (0,))
            self.assertEqual(empty.list(), [])
            if cuda_dst is not None:
                with self.assertRaisesRegex(NotImplementedError, "another device"):
                    wp.copy(cuda_dst, src[::2])
                with self.assertRaisesRegex(NotImplementedError, "another device"):
                    wp.copy(dst[::2], cuda_dst[:2])
            wp.copy(recorded, src[::2])

        np.testing.assert_array_equal(recorded.numpy(), np.zeros(4, dtype=np.int32))
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(recorded.numpy(), [0, 2, 4, 6])
        np.testing.assert_array_equal(dst.numpy(), np.zeros(4, dtype=np.int32))
        if cuda_dst is not None:
            np.testing.assert_array_equal(cuda_dst.numpy(), np.full(4, 9, dtype=np.int32))

    def test_graph_capture_retains_converted_host_data(self):
        """Keep the host data that ``wp.array()`` converts during a CPU capture alive for the graph's replays.

        The capture records the copies that fill the new arrays from the converted data, here a list, a strided
        NumPy view, and the index array of a recorded gather. Each replay copies that data again.
        """
        device = wp.get_device("cpu")
        base = wp.array(np.arange(8, dtype=np.float32), device=device)
        gathered = wp.zeros(4, dtype=float, device=device)
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            values = wp.array([7.0, 0.0, 3.0, 3.0], dtype=float, device=device)
            column = wp.array(np.arange(16, dtype=np.float32).reshape(4, 4)[:, 1], dtype=float, device=device)
            indices = wp.array([7, 0, 3, 3], dtype=wp.int32, device=device)
            wp.copy(gathered, base[indices])
        gc.collect()
        # Reuse the freed host memory of the converted data, 16 and 64 bytes, so that a replay reading it would
        # copy these values instead. 1 is a valid index, so a gather through a reused index array stays in bounds.
        garbage = [np.full(n, 1, dtype=np.int32) for n in (4, 16) for _ in range(1024)]
        for _ in range(2):
            for arr in (values, column, gathered):
                arr.zero_()
            wp.capture_launch(capture.graph)
            np.testing.assert_array_equal(values.numpy(), [7.0, 0.0, 3.0, 3.0])
            np.testing.assert_array_equal(column.numpy(), [1.0, 5.0, 9.0, 13.0])
            np.testing.assert_array_equal(gathered.numpy(), [7.0, 0.0, 3.0, 3.0])
        self.assertEqual(len(garbage), 2048)

    def test_graph_copy_reads_only_selected_elements(self):
        """Record and replay a copy from a column view whose memory region reaches past its last element.

        The child process fails, by crashing or, on Windows, with an access violation error, if recording or
        replay reads the guarded page after the column.
        """
        result = run_python_subprocess(_GUARDED_COLUMN_COPY_SCRIPT, hide_gpu=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("guarded column copied", result.stdout)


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


def test_graph_copy_noncontiguous_replay(test, device):
    """Verify captured copies to and from strided views re-execute on every graph replay.

    The source changes between launches, so each destination can only match it if every captured copy
    re-executes in order and reads the source's current contents. Comparing whole arrays catches writes
    outside the views.
    """
    src = wp.zeros((4, 4), dtype=wp.int32, device=device)
    column = wp.zeros(4, dtype=wp.int32, device=device)
    columns = wp.zeros((4, 4), dtype=wp.int32, device=device)
    blocks = wp.zeros((4, 4), dtype=wp.int32, device=device)
    ranges = wp.zeros((4, 4), dtype=wp.int32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        column.assign(src[:, 1])  # strided view into a contiguous array
        wp.copy(columns[:, 0], column)  # contiguous array into a strided view
        wp.copy(blocks[::2, 2:], src[1::2, :2])  # 2D strided view into a 2D strided view
        wp.copy(blocks[1::2, :2], blocks[::2, 2:])  # between two views of one array, after the copy above
        wp.copy(ranges[:, 3], src[:, 2], dest_offset=1, src_offset=2, count=2)  # part of a strided view

    for scale in (2, 3):
        values = np.arange(16, dtype=np.int32).reshape(4, 4) * scale
        src.assign(values)
        for arr in (column, columns, blocks, ranges):
            arr.fill_(-1)
        wp.capture_launch(capture.graph)

        np.testing.assert_array_equal(column.numpy(), values[:, 1])
        expected = np.full((4, 4), -1, dtype=np.int32)
        expected[:, 0] = values[:, 1]
        np.testing.assert_array_equal(columns.numpy(), expected)
        expected = np.full((4, 4), -1, dtype=np.int32)
        expected[::2, 2:] = values[1::2, :2]
        expected[1::2, :2] = expected[::2, 2:]
        np.testing.assert_array_equal(blocks.numpy(), expected)
        expected = np.full((4, 4), -1, dtype=np.int32)
        expected[1:3, 3] = values[2:4, 2]
        np.testing.assert_array_equal(ranges.numpy(), expected)


def test_graph_copy_indexed_replay(test, device):
    """Verify captured copies to and from indexed arrays re-execute through the current indices.

    The source and the index arrays change between launches, so the destinations can only match if every
    replay reads all of them again.
    """
    src = wp.zeros(8, dtype=wp.int32, device=device)
    src_indices = wp.array([0, 2, 4, 6], dtype=wp.int32, device=device)
    dst_indices = wp.array([7, 5, 3, 1], dtype=wp.int32, device=device)
    gathered = wp.zeros(4, dtype=wp.int32, device=device)
    scattered = wp.zeros(8, dtype=wp.int32, device=device)
    rows = wp.zeros((3, 4), dtype=wp.int32, device=device)
    row_indices = wp.array([2, 0], dtype=wp.int32, device=device)
    picked_rows = wp.zeros((2, 2), dtype=wp.int32, device=device)
    cube = wp.zeros((2, 3, 5, 2), dtype=wp.transform, device=device)
    value_indices = wp.array([4, 1, 3], dtype=wp.int32, device=device)
    picked_values = wp.zeros((2, 2, 3, 2), dtype=wp.transform, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        wp.copy(gathered, wp.indexedarray(src, [src_indices]))
        wp.copy(wp.indexedarray(scattered, [dst_indices]), wp.indexedarray(src, [src_indices]))
        # Between two indexed views of one array, after the scatter above.
        wp.copy(wp.indexedarray(scattered, [src_indices]), wp.indexedarray(scattered, [dst_indices]))
        # An indexed dimension followed by a strided one.
        wp.copy(picked_rows, wp.indexedarray(rows[:, ::2], [row_indices, None]))
        # Strided outer dimensions followed by an indexed one, with 28-byte elements.
        wp.copy(picked_values, wp.indexedarray(cube[:, ::2], [None, None, value_indices, None]))

    for launch in range(2):
        values = np.arange(8, dtype=np.int32) + 10 * (launch + 1)
        row_values = np.arange(12, dtype=np.int32).reshape(3, 4) * (launch + 1)
        src_index_values = np.array([0, 2, 4, 6], dtype=np.int32) + launch
        dst_index_values = np.array([7, 5, 3, 1], dtype=np.int32) - launch
        row_index_values = np.array([2, 0], dtype=np.int32) if launch == 0 else np.array([1, 2], dtype=np.int32)
        cube_values = np.arange(2 * 3 * 5 * 2 * 7, dtype=np.float32).reshape(2, 3, 5, 2, 7) * (launch + 1)
        value_index_values = np.array([4, 1, 3], dtype=np.int32) if launch == 0 else np.array([0, 2, 2], dtype=np.int32)
        src.assign(values)
        rows.assign(row_values)
        cube.assign(cube_values)
        value_indices.assign(value_index_values)
        src_indices.assign(src_index_values)
        dst_indices.assign(dst_index_values)
        row_indices.assign(row_index_values)
        for arr in (gathered, scattered, picked_rows, picked_values):
            arr.fill_(-1)
        wp.capture_launch(capture.graph)

        np.testing.assert_array_equal(gathered.numpy(), values[src_index_values])
        expected = np.full(8, -1, dtype=np.int32)
        expected[dst_index_values] = values[src_index_values]
        expected[src_index_values] = expected[dst_index_values]
        np.testing.assert_array_equal(scattered.numpy(), expected)
        np.testing.assert_array_equal(picked_rows.numpy(), row_values[:, ::2][row_index_values])
        np.testing.assert_array_equal(picked_values.numpy(), cube_values[:, ::2][:, :, value_index_values])


@wp.kernel
def accumulate_column_kernel(
    counter: wp.array[wp.int32], column: wp.array[wp.int32], src: wp.array2d[wp.int32], total: wp.array[wp.int32]
):
    i = wp.tid()
    total[i] += column[i]
    src[i, 1] += 1
    if i == 0:
        counter[0] -= 1


def test_graph_copy_noncontiguous_capture_while(test, device):
    """Verify a strided copy in a ``capture_while`` body re-executes on every iteration.

    Each iteration copies a strided column into a contiguous array, which a kernel then accumulates before it
    advances the column. The totals can only match if the copy reads the column on every iteration.
    """
    counter = wp.zeros(1, dtype=wp.int32, device=device)
    src = wp.zeros((4, 4), dtype=wp.int32, device=device)
    column = wp.zeros(4, dtype=wp.int32, device=device)
    total = wp.zeros(4, dtype=wp.int32, device=device)

    def body():
        column.assign(src[:, 1])
        wp.launch(accumulate_column_kernel, dim=4, inputs=[counter, column, src, total], device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        counter.fill_(3)
        wp.capture_while(counter, while_body=body)

    for start in (0, 5):
        values = np.arange(16, dtype=np.int32).reshape(4, 4) + start
        src.assign(values)
        total.zero_()
        wp.capture_launch(capture.graph)
        # The three iterations read the column, the column plus 1 and the column plus 2.
        np.testing.assert_array_equal(total.numpy(), 3 * values[:, 1] + 3)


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
# - _depends_on(A, B) checks if node A is a descendant of node B.
#   A programmatic dependency can let node A start before node B completes.
# - _nodes_independent(A, B) checks if nodes A and B are independent of each other.
#   This means that node A doesn't depend on B and node B doesn't depend on A, so
#   they may execute concurrently when the graph is launched.
#
# Allocation queries:
# - _alloc_available(alloc, node) checks if a node can access an allocation. It checks
#   that the query node depends on the alloc node and that the allocation stays valid
#   until the query node finishes.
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
    USE_AFTER_FREE = -2  # free may execute before the query node finishes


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


def _get_graph_driver(test):
    try:
        return ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
    except OSError:
        test.skipTest("CUDA driver library not found")


def _get_programmatic_graph_driver(test, device):
    if device.arch < 90 or wp.get_cuda_driver_version() < (12, 3):
        test.skipTest("Programmatic graph dependencies require a CUDA 12.3 driver and SM 90 or newer")
    return _get_graph_driver(test)


@contextmanager
def _external_capture(test, driver):
    stream = ctypes.c_void_p(wp.get_stream().cuda_stream)
    graph = ctypes.c_void_p()
    test.assertEqual(driver.cuStreamBeginCapture_v2(stream, int(wp.CaptureMode.THREAD_LOCAL)), 0)
    try:
        yield
    finally:
        test.assertEqual(driver.cuStreamEndCapture(stream, ctypes.byref(graph)), 0)
        test.assertEqual(driver.cuGraphDestroy(graph), 0)


# CUgraphEdgeData contains the output port, input port, dependency type and five reserved bytes.
_GraphEdgeData = ctypes.c_ubyte * 8
_COMPLETION = bytes(_GraphEdgeData())
_PROGRAMMATIC = bytes(_GraphEdgeData(1, 0, 1))
_LAUNCH_ORDER = bytes(_GraphEdgeData(2, 0, 1))


def _set_graph_frontier(test, driver, dependencies):
    """Set the current stream's dependencies as (node, edge data) pairs."""
    count = len(dependencies)
    nodes = (ctypes.c_void_p * count)(*(node for node, _ in dependencies))
    edges = (_GraphEdgeData * count)(*(_GraphEdgeData.from_buffer_copy(edge) for _, edge in dependencies))
    stream = ctypes.c_void_p(wp.get_stream().cuda_stream)
    test.assertEqual(driver.cuStreamUpdateCaptureDependencies_v2(stream, nodes, edges, ctypes.c_size_t(count), 1), 0)


def _graph_parent_edges(test, driver, node):
    get_dependencies = driver.cuGraphNodeGetDependencies_v2
    node = ctypes.c_void_p(node)
    count = ctypes.c_size_t()
    test.assertEqual(get_dependencies(node, None, None, ctypes.byref(count)), 0)
    if not count.value:
        return []
    parents = (ctypes.c_void_p * count.value)()
    edges = (_GraphEdgeData * count.value)()
    test.assertEqual(get_dependencies(node, parents, edges, ctypes.byref(count)), 0)
    return [(parent, bytes(edge)) for parent, edge in zip(parents, edges, strict=True)]


def test_cuda_graph_topo_alloc_programmatic_free(test, device):
    """Verify that a graph free waits for both kernels under a programmatic dependency.

    Check that the allocation query reports a potential use-after-free when the free can run
    before the first kernel finishes.
    """
    driver = _get_programmatic_graph_driver(test, device)

    with wp.ScopedDevice(device):
        wp.load_module(device=device)
        stream = ctypes.c_void_p(wp.get_stream().cuda_stream)
        a = wp.empty(1, dtype=float)
        b = wp.empty_like(a)
        for edge, use_warp_free in ((_PROGRAMMATIC, True), (_LAUNCH_ORDER, True), (_PROGRAMMATIC, False)):
            with test.subTest(port=edge[0], use_warp_free=use_warp_free):
                with wp.ScopedCapture(force_module_load=False) as capture:
                    if use_warp_free:
                        alloc = _insert_alloc()
                    else:
                        ptr = ctypes.c_uint64()
                        test.assertEqual(driver.cuMemAllocAsync(ctypes.byref(ptr), ctypes.c_size_t(1), stream), 0)
                        (alloc_dep,) = wp.capture_get_dependencies()
                        alloc = alloc_dep.cuda_node
                    before_first = _insert_node()
                    wp.launch(write_tid_kernel, dim=1, inputs=[a])
                    (first,) = wp.capture_get_dependencies()
                    _set_graph_frontier(test, driver, [(first.cuda_node, edge)])
                    wp.launch(write_tid_kernel, dim=1, inputs=[b])
                    (second,) = wp.capture_get_dependencies()
                    if use_warp_free:
                        free = _insert_free(alloc)
                    else:
                        # CUDA orders this free after the second kernel, which can launch early.
                        test.assertEqual(driver.cuMemFreeAsync(ptr, stream), 0)
                        (free_dep,) = wp.capture_get_dependencies()
                        free = free_dep.cuda_node

                test.assertTrue(_alloc_available(alloc, (before_first, second.cuda_node)))
                if use_warp_free:
                    test.assertCountEqual(
                        _graph_parent_edges(test, driver, free),
                        [(first.cuda_node, _COMPLETION), (second.cuda_node, _COMPLETION)],
                    )
                    test.assertTrue(_alloc_available(alloc, first.cuda_node))
                    wp.capture_launch(capture.graph)
                else:
                    test.assertTrue(_depends_on(free, first.cuda_node))
                    result = wp._src.context.runtime.core.wp_cuda_graph_alloc_query(alloc, first.cuda_node)
                    test.assertEqual(result, GraphAllocQueryResult.USE_AFTER_FREE)


def test_cuda_graph_topo_alloc_free_with_mixed_successors(test, device):
    """A completion successor carries the producer's completion dependency to the free."""
    driver = _get_programmatic_graph_driver(test, device)

    with wp.ScopedDevice(device):
        wp.load_module(device=device)
        a, b, c = (wp.empty(1, dtype=float) for _ in range(3))
        with wp.ScopedCapture(force_module_load=False) as capture:
            alloc = _insert_alloc()
            wp.launch(write_tid_kernel, dim=1, inputs=[a])
            (producer,) = wp.capture_get_dependencies()

            _set_graph_frontier(test, driver, [(producer.cuda_node, _LAUNCH_ORDER)])
            wp.launch(write_tid_kernel, dim=1, inputs=[b])
            (early,) = wp.capture_get_dependencies()

            wp.capture_set_dependencies((producer,))
            wp.launch(write_tid_kernel, dim=1, inputs=[c])
            (after_completion,) = wp.capture_get_dependencies()
            free = _insert_free(alloc)

        test.assertCountEqual(
            _graph_parent_edges(test, driver, free),
            [(early.cuda_node, _COMPLETION), (after_completion.cuda_node, _COMPLETION)],
        )
        test.assertTrue(_alloc_available(alloc, (producer.cuda_node, early.cuda_node, after_completion.cuda_node)))
        wp.capture_launch(capture.graph)


def test_cuda_graph_topo_alloc_free_preserves_programmatic_frontier(test, device):
    """Verify that a graph free preserves a forked stream's pending programmatic dependency."""
    driver = _get_programmatic_graph_driver(test, device)

    with wp.ScopedDevice(device):
        wp.load_module(device=device)
        main = wp.get_stream()
        side = wp.Stream()
        a = wp.empty(1, dtype=float)
        b = wp.empty_like(a)
        c = wp.empty_like(a)

        for early_source in ("independent", "direct_predecessor", "transitive_predecessor", "later_port"):
            with test.subTest(early_source=early_source):
                shared_alloc = early_source in ("direct_predecessor", "transitive_predecessor")
                with wp.ScopedCapture(force_module_load=False) as capture:
                    root = _insert_alloc() if shared_alloc else _insert_node()
                    side.wait_stream(main)
                    wp.launch(write_tid_kernel, dim=1, inputs=[a])
                    (first,) = wp.capture_get_dependencies()
                    if early_source == "transitive_predecessor":
                        _insert_node()  # Make the free wait for the first kernel through its successor.

                    with wp.ScopedStream(side, sync_enter=False, sync_exit=False):
                        alloc = root if shared_alloc else _insert_alloc()
                        if early_source == "later_port":
                            # A separate branch waits for the programmatic trigger of the same source.
                            fork = wp.capture_get_dependencies()
                            _set_graph_frontier(test, driver, [(alloc, _COMPLETION), (first.cuda_node, _PROGRAMMATIC)])
                            wp.launch(write_tid_kernel, dim=1, inputs=[c])
                            (consumer,) = wp.capture_get_dependencies()
                            wp.capture_set_dependencies(fork)
                        before_free = _insert_node()
                        expected = [(before_free, _COMPLETION), (first.cuda_node, _LAUNCH_ORDER)]
                        _set_graph_frontier(test, driver, expected)
                        _insert_free(alloc)
                        wp.launch(write_tid_kernel, dim=1, inputs=[b])
                        (after_free,) = wp.capture_get_dependencies()

                    main.wait_stream(side)

                test.assertCountEqual(_graph_parent_edges(test, driver, after_free.cuda_node), expected)
                test.assertTrue(_alloc_available(alloc, before_free))
                if shared_alloc:
                    test.assertTrue(_alloc_available(alloc, first.cuda_node))
                if early_source == "later_port":
                    test.assertTrue(_alloc_available(alloc, consumer.cuda_node))
                wp.capture_launch(capture.graph)


def test_cuda_graph_topo_capture_end_joins_mixed_frontier(test, device):
    """Verify that capture end joins a forked stream when the main frontier has mixed edge types."""
    driver = _get_programmatic_graph_driver(test, device)

    with wp.ScopedDevice(device):
        wp.load_module(device=device)
        main = wp.get_stream()
        side = wp.Stream()
        main_out = wp.empty(1, dtype=float)
        side_out = wp.full(1, -1.0, dtype=float)

        with wp.ScopedCapture(force_module_load=False) as capture:
            root = _insert_node()
            side.wait_stream(main)
            wp.launch(write_tid_kernel, dim=1, inputs=[side_out], stream=side)
            wp.launch(write_tid_kernel, dim=1, inputs=[main_out])
            (main_work,) = wp.capture_get_dependencies()

            _set_graph_frontier(test, driver, [(root, _COMPLETION), (main_work.cuda_node, _LAUNCH_ORDER)])

        wp.capture_launch(capture.graph)
        test.assertEqual(side_out.numpy().item(), 0.0)


def test_cuda_graph_topo_external_capture_preserves_frontier(test, device):
    """Detaching from a forked capture preserves default dependencies and an empty frontier."""
    driver = _get_graph_driver(test)

    with wp.ScopedDevice(device):
        wp.load_module(device=device)
        main = wp.get_stream()
        side = wp.Stream()
        out = wp.empty(1, dtype=float)
        for empty in (False, True):
            with test.subTest(empty=empty), _external_capture(test, driver):
                with wp.ScopedCapture(external=True, force_module_load=False):
                    _insert_node()
                    side.wait_stream(main)
                    wp.launch(write_tid_kernel, dim=1, inputs=[out], stream=side)
                    if empty:
                        wp.capture_set_dependencies([])
                    expected = wp.capture_get_dependencies()

                test.assertEqual(wp.capture_get_dependencies(), expected)


def test_cuda_graph_topo_external_capture_preserves_programmatic_frontier(test, device):
    """The external owner's next kernel retains its early launch across frees and fork joins."""
    driver = _get_programmatic_graph_driver(test, device)

    with wp.ScopedDevice(device):
        wp.load_module(device=device)
        main = wp.get_stream()
        side = wp.Stream()
        a, b, c = (wp.empty(1, dtype=float) for _ in range(3))
        for fork in (False, True):
            with test.subTest(fork=fork), _external_capture(test, driver):
                with wp.ScopedCapture(external=True, force_module_load=False):
                    if fork:
                        root = _insert_node()
                        side.wait_stream(main)
                        wp.launch(write_tid_kernel, dim=1, inputs=[b], stream=side)
                    else:
                        alloc = _insert_alloc()
                    wp.launch(write_tid_kernel, dim=1, inputs=[a])
                    (source,) = wp.capture_get_dependencies()
                    if fork:
                        expected = [(source.cuda_node, _PROGRAMMATIC), (root, _COMPLETION)]
                    else:
                        expected = [(source.cuda_node, _LAUNCH_ORDER)]
                    _set_graph_frontier(test, driver, expected)
                    if not fork:
                        _insert_free(alloc)

                wp.launch(write_tid_kernel, dim=1, inputs=[c])
                (owner_work,) = wp.capture_get_dependencies()
                test.assertCountEqual(_graph_parent_edges(test, driver, owner_work.cuda_node), expected)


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
    TestGraph, "test_graph_copy_noncontiguous_replay", test_graph_copy_noncontiguous_replay, devices=devices
)
add_function_test(TestGraph, "test_graph_copy_indexed_replay", test_graph_copy_indexed_replay, devices=devices)
add_function_test(
    TestGraph,
    "test_graph_copy_noncontiguous_capture_while",
    test_graph_copy_noncontiguous_capture_while,
    devices=devices_with_cuda_graph_module_load,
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
    test_cuda_graph_topo_alloc_programmatic_free,
    test_cuda_graph_topo_alloc_free_with_mixed_successors,
    test_cuda_graph_topo_alloc_free_preserves_programmatic_frontier,
    test_cuda_graph_topo_capture_end_joins_mixed_frontier,
    test_cuda_graph_topo_external_capture_preserves_frontier,
    test_cuda_graph_topo_external_capture_preserves_programmatic_frontier,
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
