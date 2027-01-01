# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for APIC (API Capture) graph serialization and loading."""

import ctypes
import gc
import itertools
import os
import struct
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest
import weakref
from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

import warp as wp
import warp._src.context as wp_context
from warp._src.apic.capture import APICapture
from warp._src.apic.types import (
    APIC_CUDA_ARCH_SUFFIX_A,
    APIC_CUDA_BINARY_CUBIN,
    APIC_CUDA_BINARY_NONE,
    APIC_CUDA_BINARY_PTX,
    APIC_CUDA_FALLBACK_AVAILABLE,
    APIC_CUDA_FALLBACK_SOURCE_UNAVAILABLE,
    APICCudaCompileRecipe,
)
from warp.sparse import (
    BSR_STATUS_ROW_CAPACITY_EXCEEDED,
    bsr_assign,
    bsr_axpy,
    bsr_axpy_work_arrays,
    bsr_compress,
    bsr_copy,
    bsr_from_triplets,
    bsr_mm,
    bsr_mm_work_arrays,
    bsr_set_from_triplets,
    bsr_set_transpose,
    bsr_zeros,
)
from warp.tests.unittest_utils import (
    add_function_test,
    export_debug_dot,
    get_cuda_test_devices,
    get_test_devices,
    get_test_devices_with_cuda_graph_module_load,
    get_test_devices_with_graph_capture_allocation,
    get_test_devices_with_graph_capture_allocation_and_cuda_graph_module_load,
    suppress_native_error_output,
)


@wp.kernel
def scale_kernel(input: wp.array[float], output: wp.array[float], s: float):
    i = wp.tid()
    output[i] = input[i] * s


@wp.kernel
def scale_2d_kernel(input: wp.array2d[float], output: wp.array2d[float], s: float):
    i, j = wp.tid()
    output[i, j] = input[i, j] * s


@wp.kernel
def add_kernel(a: wp.array[float], b: wp.array[float], output: wp.array[float]):
    i = wp.tid()
    output[i] = a[i] + b[i]


@wp.kernel
def fill_reduction_inputs_kernel(a: wp.array[wp.float32], b: wp.array[wp.float32]):
    i = wp.tid()
    a[i] = float(i + 1)
    b[i] = float(2 * i + 1)


@wp.kernel
def no_tid_kernel():
    pass


@wp.kernel
def add_one_2d_kernel(a: wp.array2d[float]):
    i, j = wp.tid()
    a[i, j] += 1.0


@wp.kernel
def shift_indices_kernel(indices: wp.array[wp.int32], shift: wp.int32, modulus: wp.int32):
    i = wp.tid()
    indices[i] = (indices[i] + shift) % modulus


@wp.kernel
def generic_scale_kernel(a: wp.array[Any], s: Any):
    i = wp.tid()
    a[i] = a[i] * s


# Declared up front so both overloads share one module executable.
generic_scale_f32 = wp.overload(generic_scale_kernel, [wp.array[wp.float32], wp.float32])
generic_scale_f64 = wp.overload(generic_scale_kernel, [wp.array[wp.float64], wp.float64])


@wp.kernel
def copy_apic_handle_bits_kernel(value: wp.handle, output: wp.array[wp.uint64]):
    output[0] = value


@wp.kernel
def bvh_query_aabb_hits(bvh: wp.uint64, lower: wp.vec3, upper: wp.vec3, hits: wp.array[wp.int32]):
    # Marks hits[i] = 1 for every BVH primitive whose bounds overlap [lower, upper].
    query = wp.bvh_query_aabb(bvh, lower, upper)
    index = int(0)
    while wp.bvh_query_next(query, index):
        hits[index] = 1


# A separate module keeps the MathDx LTO build out of every other CUDA test.
@wp.kernel(module="unique", enable_backward=False)
def apic_mathdx_matmul_kernel(a: wp.array2d[float], b: wp.array2d[float], c: wp.array2d[float]):
    tile_a = wp.tile_load(a, shape=(16, 16))
    tile_b = wp.tile_load(b, shape=(16, 16))
    wp.tile_store(c, wp.tile_matmul(tile_a, tile_b))


@wp.struct
class PtrFieldStruct:
    """A struct whose field shares its name with :attr:`warp.array.ptr`."""

    ptr: wp.float32


class TestApic(unittest.TestCase):
    def test_capture_load_initializes_warp(self):
        """Call wp.capture_load() in a fresh process before Warp is initialized."""
        script = textwrap.dedent(
            """
            import warp as wp

            try:
                wp.capture_load("missing_graph", device="cpu")
            except RuntimeError as e:
                print("RuntimeError:", e)
            """
        )
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("RuntimeError: Failed to load APIC graph from missing_graph.wrp", result.stdout)

    def test_capture_save_does_not_publish_failed_exports(self):
        """Keep failed writes and registrations out of the destination artifact."""
        for failure in ("binary", "source", "mesh", "native"):
            for source_fallback in (False, True):
                if failure == "source" and not source_fallback:
                    continue
                for overwrite in (False, True):
                    with (
                        self.subTest(failure=failure, source_fallback=source_fallback, overwrite=overwrite),
                        tempfile.TemporaryDirectory() as tmpdir,
                    ):
                        module = _mock_apic_cuda_export_module(tmpdir, "test.cuda_module", "module")
                        with open(os.path.join(tmpdir, "module.meta"), "wb") as meta_file:
                            meta_file.write(b"new metadata")
                        graph = _mock_apic_cuda_export_graph({"module_hash": module})
                        graph._apic_capture.collected_mesh_ids = {1}
                        path = os.path.join(tmpdir, "capture")
                        if overwrite:
                            _mock_apic_existing_export(path, module)
                        original = _snapshot_apic_export(path)
                        original_entries = set(os.listdir(tmpdir))
                        copy2 = wp_context.shutil.copy2

                        def copy_module(src, dst, failure=failure, copy2=copy2):
                            if failure == "binary" and dst.endswith(".ptx"):
                                with open(dst, "wb") as module_file:
                                    module_file.write(b"partial module")
                                raise OSError("injected module copy failure")
                            return copy2(src, dst)

                        def open_export(filename, mode="r", *args, failure=failure, **kwargs):
                            if failure == "source" and mode == "wb" and os.fsdecode(filename).endswith(".cu"):
                                with open(filename, "wb") as source_file:
                                    source_file.write(b"partial source")
                                raise OSError("injected source write failure")
                            return open(filename, mode, *args, **kwargs)

                        def save_graph(state, filename, target_arch, context, failure=failure):
                            if failure == "native":
                                with open(filename, "wb") as wrp_file:
                                    wrp_file.write(b"partial capture")
                                return False
                            return _mock_apic_state_save(state, filename, target_arch, context)

                        with (
                            mock.patch.object(wp_context, "runtime") as runtime,
                            mock.patch.object(wp_context.shutil, "copy2", side_effect=copy_module),
                            mock.patch.object(wp_context, "open", side_effect=open_export, create=True),
                        ):
                            runtime.core.wp_apic_register_mesh.return_value = failure != "mesh"
                            runtime.core.wp_apic_state_save.side_effect = save_graph
                            with self.assertRaises((OSError, RuntimeError)):
                                wp.capture_save(graph, path, source_fallback=source_fallback)
                        self.assertEqual(_snapshot_apic_export(path), original)
                        self.assertEqual(set(os.listdir(tmpdir)), original_entries)
                        if not overwrite:
                            self.assertFalse(os.path.exists(path + ".wrp"))
                            self.assertFalse(os.path.exists(path + "_modules"))

    def test_capture_save_reports_native_open_failure(self):
        """Report file-open failures and leave the previous export intact."""
        values = wp.zeros(4, dtype=wp.int32, device="cpu")
        native_save = wp_context.runtime.core.wp_apic_state_save
        with tempfile.TemporaryDirectory() as tmpdir:
            with wp.ScopedCapture(device="cpu", apic=True, force_module_load=False) as capture:
                values.fill_(7)
            path = os.path.join(tmpdir, "capture")
            wp.capture_save(capture.graph, path, outputs={"values": values})
            original = _snapshot_apic_export(path)
            failed_path = os.path.join(tmpdir, "missing", "capture.wrp")

            def fail_open(state, _filename, target_arch, context):
                return native_save(state, os.fsencode(failed_path), target_arch, context)

            with (
                mock.patch.object(wp_context.runtime.core, "wp_apic_state_save", side_effect=fail_open),
                suppress_native_error_output(),
                self.assertRaises(RuntimeError) as error,
            ):
                wp.capture_save(capture.graph, path, outputs={"values": values})
            message = str(error.exception)
            self.assertIn("Failed to open graph file", message)
            self.assertIn(failed_path, message)
            self.assertEqual(_snapshot_apic_export(path), original)

    @unittest.skipUnless(sys.platform.startswith("linux") and os.path.exists("/dev/full"), "Requires Linux /dev/full")
    def test_capture_save_reports_native_write_failure(self):
        """Report write failures and leave the previous export intact."""
        values = wp.zeros(4, dtype=wp.int32, device="cpu")
        native_save = wp_context.runtime.core.wp_apic_state_save
        with tempfile.TemporaryDirectory() as tmpdir:
            with wp.ScopedCapture(device="cpu", apic=True, force_module_load=False) as capture:
                values.fill_(7)
            path = os.path.join(tmpdir, "capture")
            wp.capture_save(capture.graph, path, outputs={"values": values})
            original = _snapshot_apic_export(path)

            def fail_write(state, _filename, target_arch, context):
                return native_save(state, b"/dev/full", target_arch, context)

            # Buffering decides whether the failure surfaces at a write or at the final close.
            with (
                mock.patch.object(wp_context.runtime.core, "wp_apic_state_save", side_effect=fail_write),
                suppress_native_error_output(),
                self.assertRaisesRegex(RuntimeError, r"Failed to (?:write .+ to|close) graph file '/dev/full'"),
            ):
                wp.capture_save(capture.graph, path, outputs={"values": values})
            self.assertEqual(_snapshot_apic_export(path), original)

    def test_capture_save_restores_existing_export_on_publication_failure(self):
        """Roll back companion-directory replacement if publication fails."""
        for failure in ("backup", "modules", "graph"):
            for overwrite in (False, True):
                if failure == "backup" and not overwrite:
                    continue
                with self.subTest(failure=failure, overwrite=overwrite), tempfile.TemporaryDirectory() as tmpdir:
                    module = _mock_apic_cuda_export_module(tmpdir, "test.cuda_module", "module")
                    graph = _mock_apic_cuda_export_graph({"module_hash": module})
                    path = os.path.join(tmpdir, "capture")
                    if overwrite:
                        _mock_apic_existing_export(path, module)
                    original = _snapshot_apic_export(path)
                    original_entries = set(os.listdir(tmpdir))
                    replace = os.replace

                    def publish(src, dst, failure=failure, path=path, replace=replace):
                        if (
                            (failure == "backup" and src == path + "_modules")
                            or (failure == "modules" and os.path.basename(src) == "capture_modules")
                            or (failure == "graph" and dst == path + ".wrp")
                        ):
                            raise OSError("injected publication failure")
                        return replace(src, dst)

                    with (
                        mock.patch.object(wp_context, "runtime") as runtime,
                        mock.patch.object(wp_context.os, "replace", side_effect=publish),
                    ):
                        runtime.core.wp_apic_state_save.side_effect = _mock_apic_state_save
                        with self.assertRaisesRegex(OSError, "injected publication failure"):
                            wp.capture_save(graph, path, source_fallback=True)
                    self.assertEqual(_snapshot_apic_export(path), original)
                    self.assertEqual(set(os.listdir(tmpdir)), original_entries)
                    if not overwrite:
                        self.assertFalse(os.path.exists(path + ".wrp"))
                        self.assertFalse(os.path.exists(path + "_modules"))

    def test_capture_save_preserves_existing_export_on_native_failure(self):
        """Keep both artifact components intact when native serialization fails."""
        for source_fallback in (False, True):
            with self.subTest(source_fallback=source_fallback), tempfile.TemporaryDirectory() as tmpdir:
                module = _mock_apic_cuda_export_module(tmpdir, "test.cuda_module", "module")
                graph = _mock_apic_cuda_export_graph({"module_hash": module})
                path = os.path.join(tmpdir, "existing")
                _mock_apic_existing_export(path, module)
                original = _snapshot_apic_export(path)

                def fail_native_save(_state, wrp_path, _target_arch, _context):
                    with open(wrp_path, "wb") as wrp_file:
                        wrp_file.write(b"partial capture")
                    return False

                with mock.patch.object(wp_context, "runtime") as runtime:
                    runtime.core.wp_apic_state_save.side_effect = fail_native_save
                    with self.assertRaisesRegex(RuntimeError, "Failed to save APIC graph"):
                        wp.capture_save(graph, path, source_fallback=source_fallback)
                self.assertEqual(_snapshot_apic_export(path), original)

    def test_capture_save_keeps_recovery_copy_when_rollback_fails(self):
        """Retain the old modules if a second filesystem error prevents rollback."""
        with tempfile.TemporaryDirectory() as tmpdir:
            module = _mock_apic_cuda_export_module(tmpdir, "test.cuda_module", "module")
            graph = _mock_apic_cuda_export_graph({"module_hash": module})
            path = os.path.join(tmpdir, "capture")
            _mock_apic_existing_export(path, module)
            original = _snapshot_apic_export(path)
            replace = os.replace

            def publish(src, dst):
                if dst == path + ".wrp" or (src == path + "_modules" and os.path.basename(dst) == "capture_modules"):
                    raise OSError("injected publication and rollback failure")
                return replace(src, dst)

            with (
                mock.patch.object(wp_context, "runtime") as runtime,
                mock.patch.object(wp_context.os, "replace", side_effect=publish),
            ):
                runtime.core.wp_apic_state_save.side_effect = _mock_apic_state_save
                with self.assertRaisesRegex(RuntimeError, "Recovery files have been preserved") as raised:
                    wp.capture_save(graph, path, source_fallback=True)
            recovery_dirs = [entry for entry in os.listdir(tmpdir) if entry.startswith(".warp-apic-")]
            self.assertEqual(len(recovery_dirs), 1)
            recovery_dir = os.path.join(tmpdir, recovery_dirs[0])
            self.assertIn(recovery_dir, str(raised.exception))
            with open(path + ".wrp", "rb") as wrp_file:
                self.assertEqual(wrp_file.read(), original[".wrp"])
            self.assertEqual(
                _snapshot_apic_export(os.path.join(recovery_dir, "previous")),
                {name: data for name, data in original.items() if name != ".wrp"},
            )

    def test_capture_save_binary_only_skips_source_validation(self):
        """Ignore unavailable CUDA source artifacts unless fallback is requested."""
        for explicit in (False, True):
            with self.subTest(explicit=explicit), tempfile.TemporaryDirectory() as tmpdir:
                module = _mock_apic_cuda_export_module(tmpdir, "test.cuda_module", "module")
                module["cuda_compile_artifact"] = {
                    "fallback_reason": "external_includes",
                    "recipe": None,
                    "source_path": None,
                }
                graph = _mock_apic_cuda_export_graph({"module_hash": module})
                path = os.path.join(tmpdir, "binary_only")
                kwargs = {"source_fallback": False} if explicit else {}
                with (
                    mock.patch.object(wp_context, "runtime") as runtime,
                    mock.patch.object(wp_context, "log_warning") as warning,
                ):
                    runtime.core.wp_apic_state_save.side_effect = _mock_apic_state_save
                    wp.capture_save(graph, path, **kwargs)
                    runtime.core.wp_apic_state_save.assert_called_once()
                    warning.assert_not_called()
                self.assertEqual(os.listdir(path + "_modules"), [module["binary_filename"]])

    def test_capture_save_source_fallback_rejects_unavailable_artifacts(self):
        """Reject incomplete CUDA source artifacts before publishing a capture."""
        cases = (
            ("missing artifact", None, "the exact source compile recipe is unavailable"),
            ("missing recipe", {"recipe": None}, "compile recipe is invalid (missing recipe)"),
            ("incomplete recipe", {"recipe": {"debug": False}}, "compile recipe is invalid ('verify_fp')"),
            (
                "malformed recipe",
                {"recipe_updates": {"optimization_level": "invalid"}},
                "compile recipe is invalid (invalid optimization level)",
            ),
            (
                "invalid optimization level",
                {"recipe_updates": {"optimization_level": 4}},
                "compile recipe is invalid (invalid optimization level)",
            ),
            (
                "invalid boolean",
                {"recipe_updates": {"fast_math": "false"}},
                "compile recipe is invalid (invalid fast_math)",
            ),
            ("invalid blocker metadata", {"fallback_reason": []}, "the exact source compile recipe is unavailable"),
            ("unsafe source filename", {"source_filename": "../module.cu"}, "the source filename is invalid"),
            (
                "invalid architecture suffix",
                {"arch_suffix": "a"},
                "compile recipe is invalid (invalid architecture suffix for the module target)",
            ),
            ("missing source path", {"source_path": None}, "no generated source path was recorded"),
            ("missing source file", {"source_path": "missing.cu"}, "the source file is unavailable ("),
            ("missing source identity", {"source_stat": None}, "was missing when the module was loaded"),
            ("mismatched source identity", {"source_stat": (0, 0, 0, 0, 0)}, "changed after the module was loaded"),
            (
                "unverified binary",
                {"fallback_reason": "unverified_binary"},
                "strip_hash=True or the binary name does not match its hashed module identifier",
            ),
        )

        for name, changes, reason in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmpdir:
                module = _mock_apic_cuda_export_module(tmpdir, "test.cuda_module", "module")
                artifact = module["cuda_compile_artifact"]
                if changes is None:
                    module["cuda_compile_artifact"] = None
                elif "recipe_updates" in changes:
                    artifact["recipe"].update(changes["recipe_updates"])
                else:
                    artifact.update(changes)
                graph = _mock_apic_cuda_export_graph({"module_hash": module})
                path = os.path.join(tmpdir, "rejected")

                with mock.patch.object(wp_context, "runtime") as runtime:
                    with self.assertRaises(RuntimeError) as raised:
                        wp.capture_save(graph, path, source_fallback=True)
                    self.assertIn("test.cuda_module", str(raised.exception))
                    self.assertIn(reason, str(raised.exception))
                    runtime.core.wp_apic_state_save.assert_not_called()
                self.assertFalse(os.path.exists(path + ".wrp"))
                self.assertFalse(os.path.exists(path + "_modules"))

    def test_capture_save_source_fallback_detects_source_changes(self):
        """Reject changed shared source without damaging an existing export."""
        cases = (
            ("overwrite", "changed after the module was loaded"),
            ("replace", "changed after the module was loaded"),
            # Same bytes, size, and times: only the file identity reveals the replacement.
            ("replace with preserved times", "changed after the module was loaded"),
            ("remove", "the source file is unavailable ("),
            ("overwrite during read", "changed while it was being read"),
            # The open handle keeps reading the original file while the path names a new one.
            ("replace during read", "changed while it was being read"),
        )
        for change, reason in cases:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmpdir:
                if change == "replace during read" and sys.platform == "win32":
                    self.skipTest("Windows cannot replace a file that is open for reading")
                module = _mock_apic_cuda_export_module(tmpdir, "test.cuda_module", "module")
                graph = _mock_apic_cuda_export_graph({"module_hash": module})
                path = os.path.join(tmpdir, "capture")
                _mock_apic_existing_export(path, module)
                original = _snapshot_apic_export(path)
                source_path = module["cuda_compile_artifact"]["source_path"]

                def replace_source(source_path=source_path, preserve_times=False):
                    original_stat = os.stat(source_path)
                    replacement = source_path + ".replacement"
                    with open(source_path, "rb") as source_file, open(replacement, "wb") as replacement_file:
                        replacement_file.write(source_file.read())
                    if preserve_times:
                        os.utime(replacement, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
                    os.replace(replacement, source_path)

                if change == "overwrite":
                    with open(source_path, "ab") as source_file:
                        source_file.write(b"// overwritten\n")
                elif change == "replace":
                    replace_source()
                elif change == "replace with preserved times":
                    replace_source(preserve_times=True)
                elif change == "remove":
                    os.remove(source_path)

                def open_source(
                    filename,
                    mode="r",
                    *args,
                    change=change,
                    source_path=source_path,
                    replace_source=replace_source,
                    **kwargs,
                ):
                    source_file = open(filename, mode, *args, **kwargs)
                    if not change.endswith("during read") or filename != source_path or mode != "rb":
                        return source_file

                    def read_and_change():
                        data = source_file.read()
                        if change == "overwrite during read":
                            with open(source_path, "ab") as overwritten:
                                overwritten.write(b"// overwritten during read\n")
                        else:
                            replace_source()
                        return data

                    wrapped = mock.MagicMock(wraps=source_file)
                    wrapped.__enter__.return_value = wrapped
                    wrapped.__exit__.side_effect = source_file.__exit__
                    wrapped.read.side_effect = read_and_change
                    return wrapped

                with (
                    mock.patch.object(wp_context, "runtime") as runtime,
                    mock.patch.object(wp_context, "open", side_effect=open_source, create=True),
                ):
                    # Fail clearly if a missed rejection reaches serialization.
                    runtime.core.wp_apic_state_save.side_effect = AssertionError("the save was not rejected")
                    with self.assertRaises(RuntimeError) as raised:
                        wp.capture_save(graph, path, source_fallback=True)
                    self.assertIn(reason, str(raised.exception))
                    runtime.core.wp_apic_state_save.assert_not_called()
                self.assertEqual(_snapshot_apic_export(path), original)

                with mock.patch.object(wp_context, "runtime") as runtime:
                    runtime.core.wp_apic_state_save.side_effect = _mock_apic_state_save
                    wp.capture_save(graph, path)
                self.assertEqual(os.listdir(path + "_modules"), [module["binary_filename"]])

    def test_capture_save_source_fallback_checks_preamble_dependencies(self):
        """Accept self-contained CUDA source; reject host-only headers and MathDx link inputs."""
        includes = "external CUDA includes are required"
        unresolved = "cannot be resolved from bundled headers"
        link_inputs = "external link inputs are required (generated source declares LTO-IR or fatbin inputs)"
        marker = wp_context._APIC_LINK_INPUTS_MARKER.encode()
        # Expected reason, or None when the source is portable.
        cases = (
            ("inline", b"__device__ float user_offset(float x) { return x + 1.0f; }\n", None),
            ("bundled_header", b'#include "builtin.h"\n', None),
            ("compiler_header", b"#include <cuda_fp16.h>\n", None),
            ("comment", b'/*\n#include "host-only.h"\n*/\n', None),
            ("raw_string", b'const char* text = R"tag(\n#include "host-only.h"\n)tag";\n', None),
            ("host_header", b'#include "C:/host-only/custom.h"\n', includes),
            ("local_header", b'#include "host-only.h"\n', includes),
            ("spliced_header", b'#inc\\\nlude "host-only.h"\n', includes),
            ("commented_header", b'#/**/include "host-only.h"\n', includes),
            ("macro_header", b"#include HOST_HEADER\n", unresolved),
            ("lto_marker", b"#define " + marker + b" 1\n", link_inputs),
            ("commented_lto_marker", b"// #define " + marker + b" 1\n", None),
            ("lto_gemm", b'extern "C" {\nvoid dot_16_16_16_80(float*, float*);\n}\n', link_inputs),
            ("lto_fft", b'extern "C" {\nvoid fft_32_80(float*, char*);\n}\n', link_inputs),
            ("lto_solver", b'extern "C" {\nvoid potrf_16_80(float*, char*);\n}\n', link_inputs),
            # Declarations as ModuleBuilder emits them: sorted, CRLF on Windows, namespaced parameter types.
            (
                "lto_sorted_block",
                b'extern "C" {\r\nvoid getrf_8_8_1_120_x(wp::float32*, char*);\r\n'
                b"void potrf_8_8_1_120_x(wp::float32*, wp::float32*, char*);\r\n}\r\n",
                link_inputs,
            ),
            (
                "lto_later_declaration",
                b'extern "C" {\nvoid unrelated_symbol(float*);\nvoid trsm_8_8_1_120_x(wp::float32*, char*);\n}\n',
                link_inputs,
            ),
            ("inline_linkage", b'extern "C" {\nvoid inline_function() {}\n}\n', None),
            ("lto_named_definition", b'extern "C" {\nvoid dot_helper() {}\n}\n', None),
            ("lto_named_declaration_outside_block", b"void dot_helper(float*);\n", None),
            ("user_declaration", b'extern "C" { void helper(); }\nvoid helper() {}\n', None),
            ("commented_lto", b'/* extern "C" {\nvoid dot_16(float*);\n} */\n', None),
        )
        for name, source_data, reason in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmpdir:
                module = _mock_apic_cuda_export_module(tmpdir, "test." + name, name, source_data=source_data)
                graph = _mock_apic_cuda_export_graph({name: module})
                path = os.path.join(tmpdir, "capture")
                with (
                    mock.patch.object(wp_context, "runtime") as runtime,
                    mock.patch.object(wp_context, "log_warning") as warning,
                ):
                    runtime.core.wp_apic_state_save.side_effect = _mock_apic_state_save
                    if reason is None:
                        wp.capture_save(graph, path, source_fallback=True)
                        runtime.core.wp_apic_state_save.assert_called_once()
                        with open(os.path.join(path + "_modules", name + ".cu"), "rb") as source_file:
                            self.assertEqual(source_file.read(), source_data)
                    else:
                        with self.assertRaises(RuntimeError) as raised:
                            wp.capture_save(graph, path, source_fallback=True)
                        self.assertIn(f"test.{name} ({name}): ", str(raised.exception))
                        self.assertIn(reason, str(raised.exception))
                        runtime.core.wp_apic_state_save.assert_not_called()
                        self.assertFalse(os.path.exists(path + ".wrp"))
                        self.assertFalse(os.path.exists(path + "_modules"))
                    warning.assert_not_called()

    def test_capture_save_source_fallback_reports_all_blocked_modules(self):
        """Report every unavailable CUDA fallback before exporting any module."""
        marker = wp_context._APIC_LINK_INPUTS_MARKER.encode()
        link_inputs = "external link inputs are required (generated source declares LTO-IR or fatbin inputs)"
        # Name, load-time fallback reason, generated source (None for a default stub), expected reason.
        cases = (
            ("portable", "available", None, None),
            ("includes", "external_includes", None, "external CUDA includes are required"),
            ("link_first", "available", b"#define " + marker + b" 1\n", link_inputs),
            (
                "link_second",
                "available",
                b'extern "C" {\nvoid fft_32_4_120_forward_5(wp::vec2f*, char*);\n}\n',
                link_inputs,
            ),
            ("llvm", "llvm_cuda", None, "the module used the LLVM CUDA backend"),
            ("unverified", "unverified_binary", None, "the binary's source compile recipe cannot be verified"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            modules = {}
            for name, fallback_reason, source_data, _ in cases:
                if source_data is None:
                    module = _mock_apic_cuda_export_module(tmpdir, "test." + name, name)
                else:
                    module = _mock_apic_cuda_export_module(tmpdir, "test." + name, name, source_data=source_data)
                module["cuda_compile_artifact"]["fallback_reason"] = fallback_reason
                modules[name] = module
            graph = _mock_apic_cuda_export_graph(modules)
            path = os.path.join(tmpdir, "rejected")

            with mock.patch.object(wp_context, "runtime") as runtime:
                with self.assertRaises(RuntimeError) as raised:
                    wp.capture_save(graph, path, source_fallback=True)
                message = str(raised.exception)
                for name, _, _, reason in cases:
                    if reason is None:
                        self.assertNotIn(f"test.{name} ", message)
                    else:
                        self.assertIn(f"test.{name} ({name}): {reason}", message)
                runtime.core.wp_apic_state_save.assert_not_called()
            self.assertFalse(os.path.exists(path + ".wrp"))
            self.assertFalse(os.path.exists(path + "_modules"))

    def test_capture_save_source_fallback_preserves_existing_export_on_rejection(self):
        """Leave an existing graph and its modules intact when preflight fails."""
        with tempfile.TemporaryDirectory() as tmpdir:
            portable = _mock_apic_cuda_export_module(tmpdir, "test.portable", "portable")
            blocked = _mock_apic_cuda_export_module(tmpdir, "test.blocked", "blocked")
            blocked["cuda_compile_artifact"]["fallback_reason"] = "external_includes"
            graph = _mock_apic_cuda_export_graph({"portable": portable, "blocked": blocked})
            path = os.path.join(tmpdir, "existing")
            modules_dir = path + "_modules"
            os.makedirs(modules_dir)
            existing_files = {
                path + ".wrp": b"original capture",
                os.path.join(modules_dir, portable["binary_filename"]): b"original binary",
                os.path.join(modules_dir, portable["cuda_compile_artifact"]["source_filename"]): b"original source",
            }
            for filename, data in existing_files.items():
                with open(filename, "wb") as artifact_file:
                    artifact_file.write(data)

            with mock.patch.object(wp_context, "runtime") as runtime:
                with self.assertRaisesRegex(RuntimeError, r"test.blocked"):
                    wp.capture_save(graph, path + ".wrp", source_fallback=True)
                runtime.core.wp_apic_state_save.assert_not_called()
            self.assertEqual(len(os.listdir(modules_dir)), 2)
            for filename, data in existing_files.items():
                with open(filename, "rb") as artifact_file:
                    self.assertEqual(artifact_file.read(), data)

    def test_snapshot_cuda_compile_artifact_classifies_binaries(self):
        """Freeze CUDA source identity and classify binary names when a module loads."""
        module = scale_kernel.module
        frozen = module.resolve_options(wp.config)
        module_id = module.get_module_identifier(block_dim=frozen["block_dim"])
        # Binary name, output architecture, option overrides, expected fallback reason, expected suffix.
        cases = (
            (f"{module_id}.sm86.ptx", 86, {}, "available", ""),
            (f"{module_id}.sm90a.cubin", 90, {}, "available", "a"),
            (f"{module_id}.sm100f.cubin", 100, {}, "available", "f"),
            (f"{module_id}.sm86.ptx", 90, {}, "unverified_binary", ""),
            (f"{module_id}.sm86x.ptx", 86, {}, "unverified_binary", ""),
            (f"{module_id}.sm86.o", 86, {}, "unverified_binary", ""),
            ("wp_other_0123456.sm86.ptx", 86, {}, "unverified_binary", ""),
            (f"{module_id}.sm86.ptx", 86, {"strip_hash": True}, "unverified_binary", ""),
            (f"{module_id}.sm86.ptx", 86, {"extra_cuda_include_dirs": ("/opt/include",)}, "external_includes", ""),
            (f"{module_id}.sm86.ptx", 86, {"llvm_cuda": True}, "llvm_cuda", ""),
        )
        original_open = open
        opened_sources = []

        def record_source_open(filename, *args, **kwargs):
            if isinstance(filename, (str, bytes, os.PathLike)) and os.fsdecode(filename).endswith(".cu"):
                opened_sources.append(os.fsdecode(filename))
            return original_open(filename, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmpdir:
            source_path = os.path.join(tmpdir, module_id + ".cu")
            with open(source_path, "wb") as source_file:
                source_file.write(b"// generated CUDA source\n")
            source_stat = wp_context._apic_source_identity(os.stat(source_path))

            for binary_name, output_arch, overrides, reason, suffix in cases:
                with self.subTest(binary=binary_name, output_arch=output_arch, overrides=overrides):
                    with mock.patch("builtins.open", side_effect=record_source_open):
                        artifact = module._snapshot_cuda_compile_artifact(
                            os.path.join(tmpdir, binary_name), output_arch, frozen | overrides
                        )
                    self.assertEqual(opened_sources, [])
                    self.assertEqual(artifact["fallback_reason"], reason)
                    self.assertEqual(artifact["arch_suffix"], suffix)
                    self.assertEqual(artifact["source_path"], source_path)
                    self.assertEqual(artifact["source_stat"], source_stat)
                    self.assertEqual(artifact["source_filename"], os.path.splitext(binary_name)[0] + ".cu")

            # The live option names the binary, so it must also count when the frozen copy disagrees.
            with mock.patch.dict(module.options, {"strip_hash": True}):
                unhashed_id = module.get_module_identifier(block_dim=frozen["block_dim"])
                artifact = module._snapshot_cuda_compile_artifact(
                    os.path.join(tmpdir, f"{unhashed_id}.sm86.ptx"), 86, frozen
                )
            self.assertEqual(unhashed_id, f"wp_{module.name}")
            self.assertEqual(artifact["fallback_reason"], "unverified_binary")

        with tempfile.TemporaryDirectory() as tmpdir:
            options = frozen | {"mode": "debug", "optimization_level": None}
            artifact = module._snapshot_cuda_compile_artifact(
                os.path.join(tmpdir, f"{module_id}.sm86.ptx"), 86, options
            )
            self.assertIsNone(artifact["source_stat"])
            self.assertEqual(artifact["fallback_reason"], "available")
            self.assertEqual(
                artifact["recipe"],
                {
                    "debug": True,
                    "optimization_level": 3,
                    "verify_fp": options["verify_fp"],
                    "fast_math": options["fast_math"],
                    "fuse_fp": options["fuse_fp"],
                    "lineinfo": options["lineinfo"],
                },
            )

    def test_module_builder_marks_link_input_source(self):
        """Mark generated CUDA source only when its binary links LTO-IR or fatbin inputs."""
        marker = f"#define {wp_context._APIC_LINK_INPUTS_MARKER} 1"
        module = scale_kernel.module
        options = module.resolve_options(wp.config) | {"output_arch": None}
        hasher = wp_context.ModuleHasher((scale_kernel,), options)
        link_inputs = {
            "ltoirs": b"lto-ir",
            "fatbins": b"fatbin",
            "ltoirs_decl": "void dot_marker_test(float*);",
        }
        for link_input in (None, *link_inputs):
            with self.subTest(link_input=link_input):
                builder = wp_context.ModuleBuilder(module, options, hasher=hasher)
                if link_input is not None:
                    getattr(builder, link_input)["dot_marker_test"] = link_inputs[link_input]
                source = builder.codegen("cuda")
                if link_input is None:
                    self.assertNotIn(marker, source)
                else:
                    self.assertIn(marker, source)

    def test_apic_format_and_warp_version_must_match(self):
        """Reject format and producer versions before loading graph resources."""
        device = wp.get_device("cpu")

        with tempfile.TemporaryDirectory() as tmpdir:
            format_path = os.path.join(tmpdir, "format_version")
            _save_apic_memory_validation_graph(format_path, device)
            with open(format_path + ".wrp", "r+b") as wrp_file:
                wrp_file.seek(4)
                serialized_version = _APIC_UINT32.unpack(wrp_file.read(_APIC_UINT32.size))[0]
                self.assertEqual(serialized_version, _APIC_FORMAT_VERSION)
                wrp_file.seek(4)
                wrp_file.write(_APIC_UINT32.pack(serialized_version - 1))
            _assert_apic_load_rejected(self, format_path, device, r"Unsupported WRP version")

            warp_path = os.path.join(tmpdir, "warp_version")
            _save_apic_memory_validation_graph(warp_path, device)
            metadata = _read_apic_section(warp_path + ".wrp", _APIC_SECTION_METADATA)
            producer_size = _APIC_UINT32.unpack_from(metadata, _APIC_UINT32.size)[0]
            self.assertGreater(producer_size, 0)
            producer_offset = _APIC_UINT32.size * 2
            metadata[producer_offset] = ord("0") if metadata[producer_offset] != ord("0") else ord("1")
            _replace_apic_section(warp_path + ".wrp", _APIC_SECTION_METADATA, metadata)
            _assert_apic_load_rejected(self, warp_path, device, r"produced by Warp.*loader is Warp")

    def test_capture_load_rejects_oversized_metadata_strings(self):
        """Reject metadata strings whose lengths run past the metadata section.

        Patch the producer string and each module, kernel, and binding string to
        claim one byte more than the section has left. Without the bounds check,
        the loader reads past the section and either crashes or fails later with
        an unrelated error.
        """
        device = wp.get_device("cpu")

        a = wp.array(np.arange(16, dtype=np.float32), device=device)
        b = wp.zeros(16, dtype=float, device=device)
        wp.load_module(device=device)
        with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
            wp.launch(scale_kernel, dim=16, inputs=[a, b, 2.0], device=device)

        with tempfile.TemporaryDirectory() as tmpdir:
            stem = os.path.join(tmpdir, "oversized_metadata_string")
            wp.capture_save(capture.graph, stem, inputs={"a": a}, outputs={"b": b})
            path = stem + ".wrp"
            with open(path, "rb") as wrp_file:
                wrp_data = wrp_file.read()

            section_offset, section_size = _find_apic_section(wrp_data, _APIC_SECTION_METADATA)
            section_end = section_offset + section_size
            # (expected error, field, length offset, section bytes after the length) per string.
            strings = []
            offset = section_offset + _APIC_UINT32.size  # Skip the format version.

            def skip_string(error, field):
                nonlocal offset
                length = _APIC_UINT32.unpack_from(wrp_data, offset)[0]
                offset += _APIC_UINT32.size
                strings.append((error, field, offset - _APIC_UINT32.size, section_end - offset))
                offset += length

            skip_string("Invalid APIC metadata header", "producer version")
            counts = _APIC_METADATA_HEADER_TAIL.unpack_from(wrp_data, offset)[1:]
            offset += _APIC_METADATA_HEADER_TAIL.size
            module_count, kernel_count, binding_count, mesh_count, location_count = counts
            self.assertEqual((mesh_count, location_count), (0, 0))

            # Record kind, count, and fields in the order the metadata writer in
            # warp/native/apic.cpp emits them: a name per string, and a struct per
            # run of fixed-size fields.
            layouts = (
                (
                    "module",
                    module_count,
                    (
                        "module_hash",
                        "module_name",
                        "cubin_filename",
                        _APIC_UINT32,  # Target arch.
                        "binary_digest",
                        "source_filename",
                        "source_digest",
                        _APIC_MODULE_RECORD_TAIL,
                    ),
                ),
                (
                    "kernel",
                    kernel_count,
                    ("kernel_key", "module_hash", "forward_name", "backward_name", _APIC_KERNEL_RECORD_TAIL),
                ),
                ("binding", binding_count, ("name", _APIC_UINT32)),  # Name, then region ID.
            )
            for kind, record_count, fields in layouts:
                self.assertGreater(record_count, 0, kind)
                for record_index in range(record_count):
                    for field in fields:
                        if isinstance(field, struct.Struct):
                            offset += field.size
                        else:
                            skip_string(f"Invalid APIC {kind} record {record_index}", f"{kind} {record_index} {field}")

            # Fail loudly if the format drifts instead of patching the wrong bytes.
            self.assertEqual(offset, section_end)

            for error, field, length_offset, bytes_left in strings:
                with self.subTest(field=field):
                    patched = bytearray(wrp_data)
                    _APIC_UINT32.pack_into(patched, length_offset, bytes_left + 1)
                    with open(path, "wb") as wrp_file:
                        wrp_file.write(patched)
                    _assert_apic_load_rejected(self, path, device, error)

    def test_native_save_validates_cuda_module_metadata(self):
        """Reject CUDA module metadata that the matching reader cannot load."""

        valid_digest = b"0" * 64
        module_hash = b"module_hash"

        cases = (
            ("invalid binary digest", {"binary_digest": b"invalid"}),
            (
                "incomplete source fields",
                {"source_filename": b"module.cu", "source_digest": b""},
            ),
            ("binary kind mismatch", {"binary_kind": APIC_CUDA_BINARY_CUBIN}),
            ("available fallback without source", {"fallback_reason": APIC_CUDA_FALLBACK_AVAILABLE}),
            ("invalid recipe", {"recipe_updates": {"optimization_level": 4}}),
            ("invalid architecture suffix", {"recipe_updates": {"arch_suffix": APIC_CUDA_ARCH_SUFFIX_A}}),
            (
                "empty binary digest with source",
                {
                    "binary_digest": b"",
                    "source_filename": b"module.cu",
                    "source_digest": valid_digest,
                    "binary_kind": APIC_CUDA_BINARY_NONE,
                },
            ),
            ("empty binary digest with binary kind", {"binary_digest": b"", "binary_kind": APIC_CUDA_BINARY_PTX}),
            (
                "empty binary digest with available fallback",
                {
                    "binary_digest": b"",
                    "binary_kind": APIC_CUDA_BINARY_NONE,
                    "fallback_reason": APIC_CUDA_FALLBACK_AVAILABLE,
                },
            ),
            (
                "empty binary digest with recipe",
                {"binary_digest": b"", "binary_kind": APIC_CUDA_BINARY_NONE, "recipe_updates": {"debug": 1}},
            ),
        )

        for name, changes in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmpdir:
                state = wp_context.runtime.core.wp_apic_create_state()
                self.assertTrue(state)
                try:
                    wp_context.runtime.core.wp_apic_register_module(
                        state,
                        module_hash,
                        b"test.module",
                        b"module.ptx",
                        80,
                    )

                    recipe = APICCudaCompileRecipe()
                    for field, value in changes.get("recipe_updates", {}).items():
                        setattr(recipe, field, value)
                    wp_context.runtime.core.wp_apic_register_cuda_module_artifacts(
                        state,
                        module_hash,
                        changes.get("binary_digest", valid_digest),
                        changes.get("source_filename", b""),
                        changes.get("source_digest", b""),
                        changes.get("binary_kind", APIC_CUDA_BINARY_PTX),
                        changes.get("fallback_reason", APIC_CUDA_FALLBACK_SOURCE_UNAVAILABLE),
                        ctypes.byref(recipe),
                    )

                    path = os.path.join(tmpdir, "invalid.wrp")
                    result = wp_context.runtime.core.wp_apic_state_save(state, path.encode(), 80, None)
                    self.assertFalse(result)
                    self.assertIn("Cannot save invalid APIC module", wp_context.runtime.get_error_string())
                    self.assertFalse(os.path.exists(path))
                finally:
                    wp_context.runtime.core.wp_apic_destroy_state(state)

        for name, binary_digest, binary_kind in (
            ("binary_metadata", valid_digest, APIC_CUDA_BINARY_PTX),
            ("empty_artifact_metadata", b"", APIC_CUDA_BINARY_NONE),
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmpdir:
                state = wp_context.runtime.core.wp_apic_create_state()
                self.assertTrue(state)
                try:
                    wp_context.runtime.core.wp_apic_register_module(
                        state,
                        module_hash,
                        b"test.module",
                        b"module.ptx",
                        80,
                    )
                    recipe = APICCudaCompileRecipe()
                    wp_context.runtime.core.wp_apic_register_cuda_module_artifacts(
                        state,
                        module_hash,
                        binary_digest,
                        b"",
                        b"",
                        binary_kind,
                        APIC_CUDA_FALLBACK_SOURCE_UNAVAILABLE,
                        ctypes.byref(recipe),
                    )

                    path = os.path.join(tmpdir, "binary_only.wrp")
                    result = wp_context.runtime.core.wp_apic_state_save(state, path.encode(), 80, None)
                    self.assertTrue(result, wp_context.runtime.get_error_string())
                    self.assertTrue(os.path.exists(path))
                finally:
                    wp_context.runtime.core.wp_apic_destroy_state(state)

    def test_saveable_capture_rejects_noncontiguous_copy(self):
        """Reject a strided or indexed copy in a saveable CPU capture, at the top level or in a branch.

        Saving such a copy is not yet supported, so the copy raises before anything is recorded, and the
        capture stays usable: an operation recorded after the rejection replays and saves. A gather through a
        stepped index array gets this error rather than the one for non-contiguous index arrays, whose advice
        wouldn't make the copy saveable.
        """
        device = wp.get_device("cpu")
        src = wp.zeros((4, 4), dtype=wp.float32, device=device)
        dst = wp.zeros(4, dtype=wp.float32, device=device)
        condition = wp.array([1], dtype=wp.int32, device=device)
        indices = wp.array(np.arange(8, dtype=np.int32), device=device)
        sources = {"strided": src[:, 0], "stepped_index": src.flatten()[indices[::2]]}

        for (name, source), nested in itertools.product(sources.items(), (False, True)):
            with self.subTest(source=name, nested=nested), tempfile.TemporaryDirectory() as tmpdir:
                dst.zero_()
                with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
                    with self.assertRaisesRegex(
                        NotImplementedError, r"\(apic=True\) does not yet support wp\.copy\(\) between non-contiguous"
                    ):
                        if nested:
                            wp.capture_if(condition, on_true=partial(dst.assign, source))
                        else:
                            dst.assign(source)
                    dst.fill_(1.0)

                # The capture records the fill rather than running it.
                np.testing.assert_array_equal(dst.numpy(), np.zeros(4, dtype=np.float32))
                wp.capture_launch(capture.graph)
                np.testing.assert_array_equal(dst.numpy(), np.ones(4, dtype=np.float32))
                path = os.path.join(tmpdir, "fill.wrp")
                wp.capture_save(capture.graph, path)
                self.assertTrue(os.path.exists(path))

    def test_native_save_rejects_noncontiguous_copy(self):
        """Reject saving a live CPU graph that records a copy from a strided view, at the top level or in a branch.

        Saveable captures raise before they record such a copy, so this saves live captures through the native
        entry point, which must refuse a stream that holds the record. A launch first checks that each capture
        records the copy where the test puts it.
        """
        device = wp.get_device("cpu")
        src = wp.array(np.arange(1, 17, dtype=np.float32).reshape(4, 4), device=device)
        dst = wp.zeros(4, dtype=wp.float32, device=device)
        # The capture records the branch bodies whatever the condition holds; at launch, 0 skips them.
        condition = wp.array([0], dtype=wp.int32, device=device)

        for scope in ("top", "capture_if", "capture_while"):
            with self.subTest(scope=scope), tempfile.TemporaryDirectory() as tmpdir:
                with wp.ScopedCapture(device=device, apic=False, force_module_load=False) as capture:
                    if scope == "capture_if":
                        wp.capture_if(condition, on_true=partial(dst.assign, src[:, 0]))
                    elif scope == "capture_while":
                        wp.capture_while(condition, while_body=partial(dst.assign, src[:, 0]))
                    else:
                        dst.assign(src[:, 0])

                dst.zero_()
                wp.capture_launch(capture.graph)
                expected = [1.0, 5.0, 9.0, 13.0] if scope == "top" else [0.0, 0.0, 0.0, 0.0]
                np.testing.assert_array_equal(dst.numpy(), expected)

                path = os.path.join(tmpdir, "copy.wrp")
                saved_error_output_enabled = wp_context.runtime.core.wp_is_error_output_enabled()
                try:
                    wp_context.runtime.core.wp_set_error_output_enabled(False)
                    result = wp_context.runtime.core.wp_apic_state_save(
                        capture.graph.apic_state, path.encode("utf-8"), 0, None
                    )
                finally:
                    wp_context.runtime.core.wp_set_error_output_enabled(saved_error_output_enabled)
                self.assertFalse(result)
                self.assertIn(
                    "records wp.copy() between non-contiguous arrays is not yet supported",
                    wp_context.runtime.get_error_string(),
                )
                self.assertFalse(os.path.exists(path))

    def test_capture_launch_rejects_bsr_compress_out_of_range_rows(self):
        """Reject replaying a compression whose current rows reach past the recorded block storage."""
        device = wp.get_device("cpu")

        compact = _make_apic_compress_matrix(device)
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            bsr_compress(compact, inplace=True)

        compact.offsets.assign(np.array([0, 9], dtype=np.int32))
        _assert_apic_launch_rejected(self, capture.graph, r"bsr-compress row range out of bounds")
        np.testing.assert_array_equal(compact.columns.numpy(), np.array([1, 0, 1, 2]))

        padded = _make_apic_compress_matrix(device)
        padded.row_counts = wp.array([4], dtype=int, device=device)
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            bsr_compress(padded, inplace=True, topology="padded")

        padded.row_counts.assign(np.array([9], dtype=np.int32))
        _assert_apic_launch_rejected(self, capture.graph, r"bsr-compress row range out of bounds")
        np.testing.assert_array_equal(padded.columns.numpy(), np.array([1, 0, 1, 2]))

        # Rows that each stay within the storage but overlap: packing them to compact rows would write 12 blocks.
        # The matrix storage is a view of larger arrays, so a write past it lands in visible sentinel slots.
        columns_base = wp.array([0, 1, 2, 3, -7, -7, -7, -7, -7, -7, -7, -7], dtype=int, device=device)
        values_base = wp.array(
            [1.0, 2.0, 3.0, 4.0, -7.0, -7.0, -7.0, -7.0, -7.0, -7.0, -7.0, -7.0], dtype=wp.float32, device=device
        )
        overlapping = bsr_zeros(3, 4, wp.float32, device=device)
        overlapping.nnz = 4
        overlapping.offsets = wp.array([0, 4, 4, 4], dtype=int, device=device)
        # Compact compression detaches the row counts from the matrix, but the replay still reads them.
        row_counts = wp.array([4, 0, 0], dtype=int, device=device)
        overlapping.row_counts = row_counts
        overlapping.columns = columns_base[:4]
        overlapping.values = values_base[:4]
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            bsr_compress(overlapping, inplace=True, prune_numerical_zeros=False)

        overlapping.offsets.assign(np.array([0, 0, 0, 4], dtype=np.int32))
        row_counts.assign(np.array([4, 4, 4], dtype=np.int32))
        _assert_apic_launch_rejected(self, capture.graph, r"bsr-compress row range out of bounds")
        np.testing.assert_array_equal(columns_base.numpy(), np.array([0, 1, 2, 3, -7, -7, -7, -7, -7, -7, -7, -7]))

    def test_capture_load_rejects_bsr_compress_span_overflow(self):
        """Reject loading a BSR compress record whose value span overflows."""
        device = wp.get_device("cpu")
        matrix = _make_apic_compress_matrix(device)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "bsr_compress_span_overflow.wrp")
            with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
                bsr_compress(matrix, inplace=True)
            wp.capture_save(capture.graph, path, outputs={"offsets": matrix.offsets})
            # (2**31 - 1) blocks of (2**31 - 1) 8-byte scalars exceed 2**64 bytes.
            _corrupt_apic_bsr_compress_record(
                path, nnz_upper_bound=2**31 - 1, block_size=2**31 - 1, scalar_size_in_bytes=8
            )

            _assert_apic_load_rejected(self, path, device, r"operation stream failed validation")

    def test_capture_load_rejects_padded_bsr_compress_without_row_counts(self):
        """Reject loading a padded BSR compress record that has no row counts to write."""
        device = wp.get_device("cpu")
        matrix = _make_apic_compress_matrix(device)
        matrix.row_counts = wp.array([4], dtype=int, device=device)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "bsr_compress_without_row_counts.wrp")
            with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
                bsr_compress(matrix, inplace=True, topology="padded")
            wp.capture_save(capture.graph, path, outputs={"offsets": matrix.offsets})
            _corrupt_apic_bsr_compress_record(path, row_counts_region_id=-1)

            _assert_apic_load_rejected(self, path, device, r"operation stream failed validation")

    def _save_and_load_cpu_scale_graph(self, src, dst):
        """Capture ``dst = src * 2`` on the CPU, then save and reload it."""
        with wp.ScopedCapture(device="cpu", apic=True, force_module_load=False) as capture:
            wp.launch(scale_kernel, dim=src.shape[0], inputs=[src, dst, 2.0], device="cpu")
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "nested_launch")
            wp.capture_save(capture.graph, path, inputs={"src": src}, outputs={"dst": dst})
            return wp.capture_load(path, device="cpu")

    def test_capture_launch_rejects_cpu_graph_during_cpu_capture(self):
        """Verify that ``capture_launch()`` rejects live and loaded CPU graphs during a CPU capture."""
        n = 4
        src = wp.array(np.arange(n, dtype=np.float32), device="cpu")
        dst = wp.zeros(n, dtype=float, device="cpu")
        wp.load_module(device="cpu")
        with wp.ScopedCapture(device="cpu", force_module_load=False) as inner:
            wp.launch(scale_kernel, dim=n, inputs=[src, dst, 2.0], device="cpu")
        loaded = self._save_and_load_cpu_scale_graph(src, dst)

        for name, graph in (("live", inner.graph), ("loaded", loaded)):
            with self.subTest(graph=name):
                with wp.ScopedCapture(device="cpu", force_module_load=False):
                    with self.assertRaisesRegex(RuntimeError, "Cannot launch a CPU graph during a CPU graph capture"):
                        wp.capture_launch(graph)

    def test_capture_launch_rejection_keeps_cpu_capture_usable(self):
        """Verify that a rejected nested launch leaves the outer CPU capture usable and free of inner-graph work."""
        n = 4
        base = np.arange(n, dtype=np.float32) + 1.0
        filled = wp.zeros(n, dtype=float, device="cpu")
        src = wp.array(base, device="cpu")
        dst = wp.zeros(n, dtype=float, device="cpu")
        wp.load_module(device="cpu")
        with wp.ScopedCapture(device="cpu", force_module_load=False) as inner:
            filled.fill_(10.0)
            wp.launch(scale_kernel, dim=n, inputs=[filled, filled, 2.0], device="cpu")

        with wp.ScopedCapture(device="cpu", force_module_load=False) as outer:
            with self.assertRaisesRegex(RuntimeError, "Cannot launch a CPU graph during a CPU graph capture"):
                wp.capture_launch(inner.graph)
            wp.launch(scale_kernel, dim=n, inputs=[src, dst, 3.0], device="cpu")

        wp.capture_launch(outer.graph)
        np.testing.assert_allclose(filled.numpy(), np.zeros(n, dtype=np.float32))
        np.testing.assert_allclose(dst.numpy(), 3.0 * base)

    def test_capture_launch_runs_cpu_graph_while_cpu_capture_paused(self):
        """Verify that a CPU graph launched while the CPU capture is paused runs immediately and is not recorded."""
        n = 4
        base = np.arange(n, dtype=np.float32) + 1.0
        src = wp.array(base, device="cpu")
        dst = wp.zeros(n, dtype=float, device="cpu")
        wp.load_module(device="cpu")
        with wp.ScopedCapture(device="cpu", force_module_load=False) as inner:
            wp.launch(scale_kernel, dim=n, inputs=[src, dst, 2.0], device="cpu")

        with wp.ScopedCapture(device="cpu", force_module_load=False) as outer:
            paused = wp_context.capture_pause(device="cpu")
            wp.capture_launch(inner.graph)
            wp_context.capture_resume(paused, device="cpu")
        np.testing.assert_allclose(dst.numpy(), 2.0 * base)

        dst.zero_()
        wp.capture_launch(outer.graph)
        np.testing.assert_allclose(dst.numpy(), np.zeros(n, dtype=np.float32))

    def test_capture_launch_runs_cpu_graph_during_cuda_apic_capture(self):
        """Verify that a CPU graph launched during a CUDA APIC capture runs immediately."""
        if not wp.is_cuda_available():
            self.skipTest("Requires a CUDA device")

        n = 4
        base = np.arange(n, dtype=np.float32) + 1.0
        src = wp.array(base, device="cpu")
        dst = wp.zeros(n, dtype=float, device="cpu")
        wp.load_module(device="cpu")
        with wp.ScopedCapture(device="cpu", force_module_load=False) as inner:
            wp.launch(scale_kernel, dim=n, inputs=[src, dst, 2.0], device="cpu")

        with wp.ScopedCapture(device="cuda:0", apic=True, force_module_load=False):
            wp.capture_launch(inner.graph)
        np.testing.assert_allclose(dst.numpy(), 2.0 * base)

    def test_native_cpu_replay_refuses_during_cpu_capture(self):
        """Verify that the native CPU replay functions refuse to run while a CPU capture is recording."""
        n = 4
        filled = wp.zeros(n, dtype=float, device="cpu")
        src = wp.array(np.arange(n, dtype=np.float32), device="cpu")
        dst = wp.zeros(n, dtype=float, device="cpu")
        wp.load_module(device="cpu")
        with wp.ScopedCapture(device="cpu", force_module_load=False) as inner:
            filled.fill_(10.0)
        loaded = self._save_and_load_cpu_scale_graph(src, dst)

        core = wp_context.runtime.core
        with wp.ScopedCapture(device="cpu", force_module_load=False) as outer:
            self.assertFalse(core.wp_apic_cpu_replay_state(inner.graph.apic_state))
            self.assertFalse(core.wp_apic_cpu_replay_graph(loaded._native_graph))

        # The refused replay must not have recorded any of the inner graph's work.
        wp.capture_launch(outer.graph)
        np.testing.assert_allclose(filled.numpy(), np.zeros(n, dtype=np.float32))

    def test_capture_load_rejects_malformed_array_fill(self):
        """Reject ARRAY_FILL records whose layout cannot describe a valid fill.

        The saved record fills ``values[::2]``: one dimension of 4 elements with an 8-byte
        stride and no index array."""
        device = wp.get_device("cpu")
        values = wp.zeros(8, dtype=wp.float32, device=device)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_path = os.path.join(tmpdir, "array_fill.wrp")
            with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
                values[::2].fill_(42.0)
            wp.capture_save(capture.graph, saved_path, outputs={"values": values})
            with open(saved_path, "rb") as wrp_file:
                saved_data = wrp_file.read()

            def corrupted(**fields):
                path = os.path.join(tmpdir, "corrupted.wrp")
                with open(path, "wb") as wrp_file:
                    wrp_file.write(saved_data)
                _corrupt_apic_array_fill_record(path, **fields)
                return path

            rejected = r"operation stream failed validation"
            record_size = _APIC_ARRAY_FILL_RECORD.size

            # The inline value must hold at least one byte, and the record must end right after it.
            _assert_apic_load_rejected(self, corrupted(value_size=0, total_size=record_size), device, rejected)
            _assert_apic_load_rejected(self, corrupted(value_size=2), device, rejected)

            _assert_apic_load_rejected(self, corrupted(ndim=0), device, rejected)
            _assert_apic_load_rejected(self, corrupted(ndim=5), device, rejected)
            _assert_apic_load_rejected(self, corrupted(flags=1), device, rejected)
            _assert_apic_load_rejected(self, corrupted(strides=(-8, 0, 0, 0)), device, rejected)
            _assert_apic_load_rejected(self, corrupted(indices_region_id=(-2, -1, -1, -1)), device, rejected)

            # A dimension without an index array covers its whole underlying dimension.
            _assert_apic_load_rejected(self, corrupted(shape=(3, 0, 0, 0)), device, rejected)
            _assert_apic_load_rejected(self, corrupted(indices_offset=(4, 0, 0, 0)), device, rejected)

            # An indexed dimension cannot select from an empty underlying dimension.
            _assert_apic_load_rejected(
                self, corrupted(indices_region_id=(1, -1, -1, -1), data_shape=(0, 0, 0, 0)), device, rejected
            )

            # Fields past ndim must be empty.
            _assert_apic_load_rejected(self, corrupted(shape=(4, 1, 0, 0)), device, rejected)
            _assert_apic_load_rejected(self, corrupted(data_shape=(4, 1, 0, 0)), device, rejected)
            _assert_apic_load_rejected(self, corrupted(strides=(8, 4, 0, 0)), device, rejected)
            _assert_apic_load_rejected(self, corrupted(indices_region_id=(-1, 1, -1, -1)), device, rejected)
            _assert_apic_load_rejected(self, corrupted(indices_offset=(0, 4, 0, 0)), device, rejected)

            # The recorder never emits an empty fill.
            _assert_apic_load_rejected(self, corrupted(shape=(0, 0, 0, 0), data_shape=(0, 0, 0, 0)), device, rejected)

    def test_capture_launch_rejects_array_fill_outside_region(self):
        """Fail the replay of an ARRAY_FILL record that reaches past its data region.

        The saved record fills ``values[::2]`` from an 8-element region. The loader cannot know
        region bounds per record, so the replay checks them before writing."""
        device = wp.get_device("cpu")
        values = wp.zeros(8, dtype=wp.float32, device=device)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_path = os.path.join(tmpdir, "array_fill.wrp")
            with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
                values[::2].fill_(42.0)
            wp.capture_save(capture.graph, saved_path, outputs={"values": values})
            with open(saved_path, "rb") as wrp_file:
                saved_data = wrp_file.read()

            def load_corrupted(**fields):
                path = os.path.join(tmpdir, "corrupted.wrp")
                with open(path, "wb") as wrp_file:
                    wrp_file.write(saved_data)
                _corrupt_apic_array_fill_record(path, **fields)
                return wp.capture_load(path, device=device)

            saved_error_output_enabled = wp_context.runtime.core.wp_is_error_output_enabled()
            try:
                wp_context.runtime.core.wp_set_error_output_enabled(False)

                # A fifth element at an 8-byte stride ends 4 bytes past the region.
                loaded = load_corrupted(shape=(5, 0, 0, 0), data_shape=(5, 0, 0, 0))
                with self.assertRaisesRegex(RuntimeError, r"CPU graph replay failed"):
                    wp.capture_launch(loaded)

                # The first element starts where the 32-byte region ends.
                loaded = load_corrupted(data_offset=32)
                with self.assertRaisesRegex(RuntimeError, r"CPU graph replay failed"):
                    wp.capture_launch(loaded)
            finally:
                wp_context.runtime.core.wp_set_error_output_enabled(saved_error_output_enabled)

    def test_capture_tracks_record_array_with_ptr_field(self):
        """Capture copies from a NumPy record array whose ``ptr`` field makes it look like a Warp array.

        Here ``wp.array()`` converts the record array during the capture, and another array wraps it.
        Each references the record array, which a capture must not mistake for the allocation that
        holds the array's elements.
        """
        device = wp.get_device("cpu")
        data = np.zeros(4, dtype=PtrFieldStruct.numpy_dtype())
        data["ptr"] = [1.0, 2.0, 3.0, 4.0]
        records = data.view(np.recarray)
        self.assertTrue(hasattr(records, "ptr"))
        wrapped = wp.array(records, dtype=PtrFieldStruct, device=device, copy=False)
        wrapped_copy = wp.zeros(4, dtype=PtrFieldStruct, device=device)

        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            converted = wp.array(records, dtype=PtrFieldStruct, device=device)
            wp.copy(wrapped_copy, wrapped)

        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(converted.numpy()["ptr"], [1.0, 2.0, 3.0, 4.0])
        np.testing.assert_array_equal(wrapped_copy.numpy()["ptr"], [1.0, 2.0, 3.0, 4.0])


def _mock_apic_cuda_export_module(directory, module_name, filename, source_data=b"// generated CUDA source\n"):
    """Create CUDA artifact metadata for save preflight without requiring a GPU."""
    source_filename = filename + ".cu"
    source_path = os.path.join(directory, source_filename)
    with open(source_path, "wb") as source_file:
        source_file.write(source_data)
    binary_filename = filename + ".ptx"
    binary_path = os.path.join(directory, binary_filename)
    with open(binary_path, "wb") as binary_file:
        binary_file.write(b"// compiled PTX\n")
    return {
        "module_name": module_name,
        "binary_filename": binary_filename,
        "binary_path": binary_path,
        "module_exec": SimpleNamespace(compile_arch=80),
        "cuda_compile_artifact": {
            "source_path": source_path,
            "source_filename": source_filename,
            "source_stat": wp_context._apic_source_identity(os.stat(source_path)),
            "fallback_reason": "available",
            "arch_suffix": "",
            "recipe": {
                "debug": False,
                "optimization_level": 3,
                "verify_fp": False,
                "fast_math": False,
                "fuse_fp": True,
                "lineinfo": False,
            },
        },
    }


def _mock_apic_existing_export(path, module):
    """Write distinguishable old artifacts to detect destructive failed saves."""
    modules_dir = path + "_modules"
    os.makedirs(modules_dir)
    files = {
        path + ".wrp": b"original capture",
        os.path.join(modules_dir, module["binary_filename"]): b"original binary",
        os.path.join(modules_dir, module["cuda_compile_artifact"]["source_filename"]): b"original source",
        os.path.join(modules_dir, "module.meta"): b"original metadata",
        os.path.join(modules_dir, "apic_guest_cached.ptx"): b"original guest cache",
    }
    for filename, data in files.items():
        with open(filename, "wb") as artifact_file:
            artifact_file.write(data)


def _mock_apic_state_save(_state, path, _target_arch, _context):
    """Model successful native serialization by writing the requested graph file."""
    with open(path, "wb") as wrp_file:
        wrp_file.write(b"complete mock capture")
    return True


def _snapshot_apic_export(path):
    """Read the graph and companion files for byte-for-byte preservation checks."""
    snapshot = {}
    if os.path.isfile(path + ".wrp"):
        with open(path + ".wrp", "rb") as wrp_file:
            snapshot[".wrp"] = wrp_file.read()
    modules_dir = path + "_modules"
    for root, _directories, filenames in os.walk(modules_dir):
        for filename in filenames:
            full_path = os.path.join(root, filename)
            with open(full_path, "rb") as module_file:
                snapshot[os.path.relpath(full_path, modules_dir)] = module_file.read()
    return snapshot


def _mock_apic_cuda_export_graph(modules):
    """Provide the Python graph metadata needed to validate a CUDA export."""
    return SimpleNamespace(
        apic=True,
        apic_state=1,
        device=SimpleNamespace(is_cuda=True, context=None, get_cuda_compile_arch=lambda: 80),
        _apic_capture=SimpleNamespace(
            collected_modules=modules,
            collected_kernels={},
            collected_mesh_ids=set(),
            _regions={},
        ),
    )


# Must match APICSectionType in warp/native/apic_types.h.
_APIC_SECTION_METADATA = 1
_APIC_SECTION_MEMORY = 2
_APIC_SECTION_OPERATIONS = 3
_APIC_FORMAT_VERSION = 21

# These layouts mirror the packed structs in warp/native/apic_types.h. "<"
# selects little-endian standard sizes without implicit alignment; "4s", "i",
# "I", and "Q" mean four raw bytes, int32_t, uint32_t, and uint64_t.

# APICFileHeader prefix: magic, version, flags, section count, section-table offset.
_APIC_FILE_HEADER_PREFIX = struct.Struct("<4sIIIQ")

# APICSectionEntry: type, flags, offset, stored size, uncompressed size.
_APIC_SECTION_ENTRY = struct.Struct("<IIQQQ")

# APICMemoryRegionRecord: ID, element size, byte size, initial-data flag, padding.
_APIC_MEMORY_REGION_RECORD = struct.Struct("<IIQB7x")
_APIC_OP_HEADER = struct.Struct("<II")

# APICCondRecord: operation type/size, condition region/padding/offset, then each
# branch's byte size and operation count.
_APIC_COND_RECORD = struct.Struct("<IIiIQIIII")

# APICMemtileRecord: operation type/size, destination region, inline value size,
# destination offset, and repetition count.
_APIC_MEMTILE_RECORD = struct.Struct("<IIiIQQ")
_APIC_OP_MEMTILE = 10

# APICArrayFillRecord: operation type/size, data region, inline value size, data offset,
# ndim, flags, padding, then per-dimension shape, data shape, strides, index regions, and
# index offsets.
_APIC_ARRAY_FILL_RECORD = struct.Struct("<IIiIQBB6x4i4i4i4i4Q")
_APIC_OP_ARRAY_FILL = 22
_APIC_UINT32 = struct.Struct("<I")  # One serialized uint32_t.
_APIC_OP_KERNEL_LAUNCH = 1
_APIC_LAUNCH_SHAPE_OFFSET = _APIC_OP_HEADER.size
# APICLaunchRecord::ndim follows the four uint32 launch extents.
_APIC_LAUNCH_NDIM_OFFSET = _APIC_LAUNCH_SHAPE_OFFSET + 4 * _APIC_UINT32.size
_APIC_INT32 = struct.Struct("<i")  # One serialized int32_t.

# Metadata header fields after the format version and producer string: target
# arch, then the module, kernel, binding, mesh, and pointer-location record counts.
_APIC_METADATA_HEADER_TAIL = struct.Struct("<6I")

# Fixed-size fields that end a metadata module record: binary kind, fallback
# reason, and the 16-byte APICCudaCompileRecipe.
_APIC_MODULE_RECORD_TAIL = struct.Struct("<BB16s")

# Fixed-size fields that end a metadata kernel record: forward and backward
# shared-memory bytes, then block dim.
_APIC_KERNEL_RECORD_TAIL = struct.Struct("<3I")

# APICBsrCompressRecord: operation type/size; row count, column count, block size,
# scalar size, scalar type, and nnz upper bound; prune, compact, and value flags
# with padding; zero mask; then the offsets, row-count, column, and value region
# IDs followed by their byte offsets.
_APIC_BSR_COMPRESS_RECORD = struct.Struct("<II6i3B5xQ4i4Q")
_APIC_BSR_COMPRESS_FIELDS = {
    "block_size": 4,
    "scalar_size_in_bytes": 5,
    "nnz_upper_bound": 7,
    "row_counts_region_id": 13,
}
_APIC_OP_BSR_COMPRESS = 20


def _find_apic_section(wrp_data, requested_section_type):
    """Return the byte offset and size of one WRP section."""
    magic, _, _, section_count, section_table_offset = _APIC_FILE_HEADER_PREFIX.unpack_from(wrp_data)
    if magic != b"WRP1":
        raise ValueError("Not a WRP file")

    matching_sections = []
    for section_index in range(section_count):
        entry = _APIC_SECTION_ENTRY.unpack_from(
            wrp_data, section_table_offset + _APIC_SECTION_ENTRY.size * section_index
        )
        section_type, _, section_offset, section_size, _ = entry
        if section_type == requested_section_type:
            matching_sections.append((section_offset, section_size))

    if len(matching_sections) != 1:
        raise ValueError(f"Expected one WRP section of type {requested_section_type}")
    return matching_sections[0]


def _read_apic_section(path, requested_section_type):
    """Return a mutable copy of one WRP section."""
    with open(path, "rb") as wrp_file:
        wrp_data = wrp_file.read()
    section_offset, section_size = _find_apic_section(wrp_data, requested_section_type)
    return bytearray(wrp_data[section_offset : section_offset + section_size])


def _replace_apic_section(path, requested_section_type, replacement):
    """Append a replacement WRP section and redirect its table entry."""
    with open(path, "r+b") as wrp_file:
        wrp_data = bytearray(wrp_file.read())
        magic, _, _, section_count, section_table_offset = _APIC_FILE_HEADER_PREFIX.unpack_from(wrp_data)
        if magic != b"WRP1":
            raise ValueError("Not a WRP file")

        matching_entry_offsets = []
        for section_index in range(section_count):
            entry_offset = section_table_offset + _APIC_SECTION_ENTRY.size * section_index
            section_type, _, _, _, _ = _APIC_SECTION_ENTRY.unpack_from(wrp_data, entry_offset)
            if section_type == requested_section_type:
                matching_entry_offsets.append(entry_offset)

        if len(matching_entry_offsets) != 1:
            raise ValueError(f"Expected one WRP section of type {requested_section_type}")

        entry_offset = matching_entry_offsets[0]
        section_type, flags, _, _, _ = _APIC_SECTION_ENTRY.unpack_from(wrp_data, entry_offset)
        replacement_offset = len(wrp_data)
        replacement_size = len(replacement)
        _APIC_SECTION_ENTRY.pack_into(
            wrp_data,
            entry_offset,
            section_type,
            flags,
            replacement_offset,
            replacement_size,
            replacement_size,
        )
        wrp_data.extend(replacement)

        wrp_file.seek(0)
        wrp_file.write(wrp_data)
        wrp_file.truncate()


def _replace_first_apic_kernel_shape(path, extent, axis=0):
    """Replace one extent in the first kernel launch record."""
    operations = _read_apic_section(path, _APIC_SECTION_OPERATIONS)
    operation_count = _APIC_UINT32.unpack_from(operations)[0]
    offset = _APIC_UINT32.size
    for _ in range(operation_count):
        operation_type, operation_size = _APIC_OP_HEADER.unpack_from(operations, offset)
        if operation_type == _APIC_OP_KERNEL_LAUNCH:
            _APIC_UINT32.pack_into(
                operations,
                offset + _APIC_LAUNCH_SHAPE_OFFSET + axis * _APIC_UINT32.size,
                extent,
            )
            _replace_apic_section(path, _APIC_SECTION_OPERATIONS, operations)
            return
        offset += operation_size

    raise ValueError("Expected at least one APIC kernel launch")


def _replace_only_apic_kernel_ndim(path, ndim):
    """Replace the launch-bounds dimensionality in the only operation, a kernel launch."""
    operations = _read_apic_section(path, _APIC_SECTION_OPERATIONS)
    operation_count = _APIC_UINT32.unpack_from(operations)[0]
    offset = _APIC_UINT32.size
    operation_type, _ = _APIC_OP_HEADER.unpack_from(operations, offset)
    if operation_count != 1 or operation_type != _APIC_OP_KERNEL_LAUNCH:
        raise ValueError("Expected exactly one APIC kernel launch")
    _APIC_INT32.pack_into(operations, offset + _APIC_LAUNCH_NDIM_OFFSET, ndim)
    _replace_apic_section(path, _APIC_SECTION_OPERATIONS, operations)


def _replace_in_only_apic_kernel_launch(path, old, new):
    """Replace bytes that occur once in the only operation, a kernel launch, with as many bytes."""
    if len(new) != len(old):
        raise ValueError("Replacement must keep the record size")
    operations = _read_apic_section(path, _APIC_SECTION_OPERATIONS)
    operation_count = _APIC_UINT32.unpack_from(operations)[0]
    offset = _APIC_UINT32.size
    operation_type, operation_size = _APIC_OP_HEADER.unpack_from(operations, offset)
    if operation_count != 1 or operation_type != _APIC_OP_KERNEL_LAUNCH:
        raise ValueError("Expected exactly one APIC kernel launch")
    record = operations[offset : offset + operation_size]
    if record.count(old) != 1:
        raise ValueError(f"Expected {old!r} once in the kernel launch record")
    start = offset + record.find(old)
    operations[start : start + len(old)] = new
    _replace_apic_section(path, _APIC_SECTION_OPERATIONS, operations)


def _append_apic_memory_record(path, record_and_payload):
    """Append one logical memory record to a WRP memory section."""
    memory_section = _read_apic_section(path, _APIC_SECTION_MEMORY)
    region_count = _APIC_UINT32.unpack_from(memory_section)[0]
    _APIC_UINT32.pack_into(memory_section, 0, region_count + 1)
    memory_section.extend(record_and_payload)
    _replace_apic_section(path, _APIC_SECTION_MEMORY, memory_section)


def _first_apic_memory_record(path):
    """Return the first packed memory-region record from a saved WRP."""
    memory_section = _read_apic_section(path, _APIC_SECTION_MEMORY)
    region_count = _APIC_UINT32.unpack_from(memory_section)[0]
    if region_count == 0:
        raise ValueError("Expected at least one APIC memory region")
    return _APIC_MEMORY_REGION_RECORD.unpack_from(memory_section, _APIC_UINT32.size)


def _save_apic_memory_validation_graph(path, device):
    """Save a module-free graph with one initialized memory region."""
    values = wp.array([1, 2, 3, 4], dtype=wp.uint8, device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        values.zero_()
    wp.capture_save(capture.graph, path, outputs={"values": values})


def _assert_apic_load_rejected(test, path, device, message_pattern):
    """Assert that a malformed WRP is rejected without noisy native stderr."""
    saved_error_output_enabled = wp_context.runtime.core.wp_is_error_output_enabled()
    try:
        wp_context.runtime.core.wp_set_error_output_enabled(False)
        with test.assertRaisesRegex(RuntimeError, message_pattern):
            wp.capture_load(path, device=device)
    finally:
        wp_context.runtime.core.wp_set_error_output_enabled(saved_error_output_enabled)


def _corrupt_apic_empty_branch_count(path, branch_name):
    """Make one empty conditional branch declare an operation."""
    branch_fields = {"branch_a": (5, 6), "branch_b": (7, 8)}
    branch_size_index, branch_count_index = branch_fields[branch_name]

    with open(path, "r+b") as wrp_file:
        wrp_data = wrp_file.read()
        section_offset, section_size = _find_apic_section(wrp_data, _APIC_SECTION_OPERATIONS)

        if section_size < _APIC_UINT32.size + _APIC_COND_RECORD.size:
            raise ValueError("WRP operations section has no conditional record")

        operation_count = _APIC_UINT32.unpack_from(wrp_data, section_offset)[0]
        if operation_count != 1:
            raise ValueError("Expected exactly one operation")

        conditional_offset = section_offset + _APIC_UINT32.size
        conditional = list(_APIC_COND_RECORD.unpack_from(wrp_data, conditional_offset))
        if conditional[branch_size_index] != 0 or conditional[branch_count_index] != 0:
            raise ValueError(f"Expected an empty {branch_name}")

        conditional[branch_count_index] = 1
        wrp_file.seek(conditional_offset)
        wrp_file.write(_APIC_COND_RECORD.pack(*conditional))


def _corrupt_apic_memtile_record(path, *, srcsize=None, count=None):
    """Corrupt selected fields in a four-byte MEMTILE record."""
    with open(path, "r+b") as wrp_file:
        wrp_data = wrp_file.read()
        section_offset, section_size = _find_apic_section(wrp_data, _APIC_SECTION_OPERATIONS)

        if section_size < _APIC_UINT32.size + _APIC_MEMTILE_RECORD.size:
            raise ValueError("WRP operations section has no MEMTILE record")

        operation_count = _APIC_UINT32.unpack_from(wrp_data, section_offset)[0]
        if operation_count != 1:
            raise ValueError("Expected exactly one operation")

        memtile_offset = section_offset + _APIC_UINT32.size
        memtile = list(_APIC_MEMTILE_RECORD.unpack_from(wrp_data, memtile_offset))
        if memtile[0] != _APIC_OP_MEMTILE or memtile[3] != 4:
            raise ValueError("Expected a four-byte MEMTILE operation")

        if srcsize is not None:
            memtile[3] = srcsize
        if count is not None:
            memtile[5] = count
        wrp_file.seek(memtile_offset)
        wrp_file.write(_APIC_MEMTILE_RECORD.pack(*memtile))


def _corrupt_apic_bsr_compress_record(path, **fields):
    """Overwrite selected fields of the first BSR compress record in a saved WRP."""
    operations = _read_apic_section(path, _APIC_SECTION_OPERATIONS)
    operation_count = _APIC_UINT32.unpack_from(operations)[0]
    offset = _APIC_UINT32.size
    for _ in range(operation_count):
        operation_type, operation_size = _APIC_OP_HEADER.unpack_from(operations, offset)
        if operation_type == _APIC_OP_BSR_COMPRESS:
            record = list(_APIC_BSR_COMPRESS_RECORD.unpack_from(operations, offset))
            for name, value in fields.items():
                record[_APIC_BSR_COMPRESS_FIELDS[name]] = value
            _APIC_BSR_COMPRESS_RECORD.pack_into(operations, offset, *record)
            _replace_apic_section(path, _APIC_SECTION_OPERATIONS, operations)
            return
        offset += operation_size

    raise ValueError("Expected at least one APIC BSR compress operation")


def _make_apic_compress_matrix(device):
    """Create an uncompressed 1x3 matrix with a duplicate, unsorted column."""
    matrix = bsr_zeros(1, 3, wp.float32, device=device)
    matrix.nnz = 4
    matrix.offsets = wp.array([0, 4], dtype=int, device=device)
    matrix.columns = wp.array([1, 0, 1, 2], dtype=int, device=device)
    matrix.values = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32, device=device)
    return matrix


def _assert_apic_launch_rejected(test, graph, message_pattern):
    """Assert that a CPU graph replay fails without noisy native stderr."""
    saved_error_output_enabled = wp_context.runtime.core.wp_is_error_output_enabled()
    try:
        wp_context.runtime.core.wp_set_error_output_enabled(False)
        with test.assertRaisesRegex(RuntimeError, message_pattern):
            wp.capture_launch(graph)
    finally:
        wp_context.runtime.core.wp_set_error_output_enabled(saved_error_output_enabled)


def _corrupt_apic_array_fill_record(path, **fields):
    """Overwrite selected fields of the only ARRAY_FILL record in a WRP file.

    Scalar fields take an integer. Per-dimension fields (``shape``, ``data_shape``,
    ``strides``, ``indices_region_id``, ``indices_offset``) take a 4-tuple.
    """
    scalar_fields = {"total_size": 1, "data_region_id": 2, "value_size": 3, "data_offset": 4, "ndim": 5, "flags": 6}
    dim_fields = {"shape": 7, "data_shape": 11, "strides": 15, "indices_region_id": 19, "indices_offset": 23}

    with open(path, "r+b") as wrp_file:
        wrp_data = wrp_file.read()
        section_offset, section_size = _find_apic_section(wrp_data, _APIC_SECTION_OPERATIONS)

        if section_size < _APIC_UINT32.size + _APIC_ARRAY_FILL_RECORD.size:
            raise ValueError("WRP operations section has no ARRAY_FILL record")

        operation_count = _APIC_UINT32.unpack_from(wrp_data, section_offset)[0]
        if operation_count != 1:
            raise ValueError("Expected exactly one operation")

        record_offset = section_offset + _APIC_UINT32.size
        record = list(_APIC_ARRAY_FILL_RECORD.unpack_from(wrp_data, record_offset))
        if record[0] != _APIC_OP_ARRAY_FILL:
            raise ValueError("Expected an ARRAY_FILL operation")

        for name, value in fields.items():
            if name in scalar_fields:
                record[scalar_fields[name]] = value
            else:
                start = dim_fields[name]
                record[start : start + 4] = value
        wrp_file.seek(record_offset)
        wrp_file.write(_APIC_ARRAY_FILL_RECORD.pack(*record))


def _patch_apic_file_header(path, **fields):
    """Overwrite selected fields of a WRP file's header prefix."""
    names = ("magic", "version", "flags", "num_sections", "section_table_offset")
    with open(path, "r+b") as wrp_file:
        prefix = _APIC_FILE_HEADER_PREFIX.unpack(wrp_file.read(_APIC_FILE_HEADER_PREFIX.size))
        header = dict(zip(names, prefix, strict=True))
        header.update(fields)
        wrp_file.seek(0)
        wrp_file.write(_APIC_FILE_HEADER_PREFIX.pack(*(header[name] for name in names)))


def _patch_apic_section_entry(path, section_type, **fields):
    """Overwrite selected fields of one WRP section-table entry."""
    names = ("type", "flags", "offset", "size", "uncompressed_size")
    with open(path, "r+b") as wrp_file:
        wrp_data = wrp_file.read()
        _, _, _, section_count, section_table_offset = _APIC_FILE_HEADER_PREFIX.unpack_from(wrp_data)
        for section_index in range(section_count):
            entry_offset = section_table_offset + _APIC_SECTION_ENTRY.size * section_index
            entry = dict(zip(names, _APIC_SECTION_ENTRY.unpack_from(wrp_data, entry_offset), strict=True))
            if entry["type"] == section_type:
                entry.update(fields)
                wrp_file.seek(entry_offset)
                wrp_file.write(_APIC_SECTION_ENTRY.pack(*(entry[name] for name in names)))
                return
    raise ValueError(f"No WRP section of type {section_type}")


def test_save_apic_false_error(test, device):
    """Verify that capture_save() should raise when apic=False."""
    n = 64
    a = wp.array(np.ones(n, dtype=np.float32), device=device)
    b = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=False, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=n, inputs=[a, b, 2.0], device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        with test.assertRaises(RuntimeError):
            wp.capture_save(capture.graph, os.path.join(tmpdir, "should_not_exist"))


def test_apic_native_save_reports_hashgrid_serialization_unsupported(test, device):
    """Report HashGrid serialization as unsupported pending grid-handle remapping."""
    points = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3, device=device)
    condition = wp.array([1], dtype=wp.int32, device=device)

    for nested in (False, True):
        with test.subTest(nested=nested):
            grid = wp.HashGrid(16, 16, 16, device=device)

            with wp.ScopedCapture(device=device, apic=False, force_module_load=False) as capture:
                if nested:
                    wp.capture_if(condition, on_true=partial(grid.build, points, 1.0))
                else:
                    grid.build(points, 1.0)

            with tempfile.TemporaryDirectory() as tmpdir:
                path = os.path.join(tmpdir, "hashgrid.wrp")
                saved_error_output_enabled = wp_context.runtime.core.wp_is_error_output_enabled()
                try:
                    wp_context.runtime.core.wp_set_error_output_enabled(False)
                    result = wp_context.runtime.core.wp_apic_state_save(
                        capture.graph.apic_state,
                        path.encode("utf-8"),
                        0,
                        None,
                    )
                    test.assertFalse(result)
                    test.assertIn(
                        "HashGrid serialization is not yet supported in APIC graphs",
                        wp_context.runtime.get_error_string(),
                    )
                    test.assertFalse(os.path.exists(path))
                finally:
                    wp_context.runtime.core.wp_set_error_output_enabled(saved_error_output_enabled)


def test_capture_load_rejects_empty_conditional_branches_with_operations(test, device):
    """Reject conditional branches that declare operations without bytes."""
    condition = wp.array([1], dtype=wp.int32, device=device)

    def empty_branch():
        """Record an intentionally empty conditional branch."""

    for branch_name in ("branch_a", "branch_b"):
        with test.subTest(branch=branch_name), tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, f"{branch_name}.wrp")
            with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
                if branch_name == "branch_a":
                    wp.capture_if(condition, on_true=empty_branch)
                else:
                    wp.capture_if(condition, on_false=empty_branch)
            wp.capture_save(capture.graph, path)
            _corrupt_apic_empty_branch_count(path, branch_name)

            saved_error_output_enabled = wp_context.runtime.core.wp_is_error_output_enabled()
            try:
                wp_context.runtime.core.wp_set_error_output_enabled(False)
                with test.assertRaisesRegex(RuntimeError, "operation stream failed validation"):
                    wp.capture_load(path, device=device)
            finally:
                wp_context.runtime.core.wp_set_error_output_enabled(saved_error_output_enabled)


def test_capture_load_rejects_memtile_span_overflow(test, device):
    """Reject a MEMTILE whose byte-span multiplication overflows."""
    values = wp.zeros(4, dtype=wp.float32, device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "memtile_span_overflow.wrp")
        with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
            values.fill_(42.0)
        wp.capture_save(capture.graph, path, outputs={"values": values})
        _corrupt_apic_memtile_record(path, count=1 << 62)

        _assert_apic_load_rejected(test, path, device, r"operation stream failed validation")


def test_capture_load_rejects_zero_memtile_srcsize(test, device):
    """Reject a MEMTILE record with a zero-byte source value."""
    values = wp.zeros(4, dtype=wp.float32, device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "memtile_zero_srcsize.wrp")
        with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
            values.fill_(42.0)
        wp.capture_save(capture.graph, path, outputs={"values": values})
        _corrupt_apic_memtile_record(path, srcsize=0)

        _assert_apic_load_rejected(test, path, device, r"operation stream failed validation")


def test_capture_load_rejects_malformed_memory_regions(test, device):
    """Reject malformed APIC memory records before allocating regions.

    Exercise duplicate IDs, truncated records and payloads, and invalid
    initial-data flags. Duplicate IDs must be rejected because allocation
    and initialization cannot safely use metadata from different records.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        with test.subTest(case="duplicate region"):
            path = os.path.join(tmpdir, "duplicate_region.wrp")
            _save_apic_memory_validation_graph(path, device)
            region_id, element_size, region_size, _ = _first_apic_memory_record(path)
            payload = bytes(region_size + 64)
            duplicate = _APIC_MEMORY_REGION_RECORD.pack(region_id, element_size, len(payload), 1) + payload
            _append_apic_memory_record(path, duplicate)
            _assert_apic_load_rejected(test, path, device, rf"duplicate region ID {region_id}")

        with test.subTest(case="overflowed initial-data size"):
            path = os.path.join(tmpdir, "overflowed_initial_data.wrp")
            _save_apic_memory_validation_graph(path, device)
            oversized = _APIC_MEMORY_REGION_RECORD.pack(0xFFFFFFFF, 1, 0xFFFFFFFFFFFFFFFF, 1)
            _append_apic_memory_record(path, oversized)
            _assert_apic_load_rejected(
                test,
                path,
                device,
                r"region 4294967295 initial data is truncated",
            )

        with test.subTest(case="truncated record"):
            path = os.path.join(tmpdir, "truncated_record.wrp")
            _save_apic_memory_validation_graph(path, device)
            _append_apic_memory_record(path, bytes(_APIC_MEMORY_REGION_RECORD.size - 1))
            _assert_apic_load_rejected(test, path, device, r"truncated region record")

        with test.subTest(case="invalid initial-data flag"):
            path = os.path.join(tmpdir, "invalid_initial_data_flag.wrp")
            _save_apic_memory_validation_graph(path, device)
            invalid_flag = _APIC_MEMORY_REGION_RECORD.pack(0xFFFFFFFE, 1, 0, 2)
            _append_apic_memory_record(path, invalid_flag)
            _assert_apic_load_rejected(
                test,
                path,
                device,
                r"region 4294967294 has invalid initial-data flag 2",
            )


def test_capture_load_rejects_out_of_bounds_sections(test, device):
    """Reject section tables, sections, and metadata records that extend past their data."""

    def truncate_metadata(path, *, binding):
        metadata = _read_apic_section(path, _APIC_SECTION_METADATA)
        producer_size = _APIC_UINT32.unpack_from(metadata, _APIC_UINT32.size)[0]
        # Version, producer string length, architecture, and five record counts.
        header_size = 8 * _APIC_UINT32.size + producer_size
        size = header_size + 2 if binding else header_size - 1
        _replace_apic_section(path, _APIC_SECTION_METADATA, metadata[:size])

    def metadata_header_tail_offset(wrp_data):
        section_offset, _ = _find_apic_section(wrp_data, _APIC_SECTION_METADATA)
        producer_size = _APIC_UINT32.unpack_from(wrp_data, section_offset + _APIC_UINT32.size)[0]
        # Skip the format version and the producer string.
        return section_offset + 2 * _APIC_UINT32.size + producer_size

    def patch_record_count(path, record_index, count):
        with open(path, "r+b") as wrp_file:
            wrp_data = wrp_file.read()
            tail_offset = metadata_header_tail_offset(wrp_data)
            tail = list(_APIC_METADATA_HEADER_TAIL.unpack_from(wrp_data, tail_offset))
            tail[1 + record_index] = count
            wrp_file.seek(tail_offset)
            wrp_file.write(_APIC_METADATA_HEADER_TAIL.pack(*tail))

    def grow_memory_section_past_end(path):
        with open(path, "rb") as wrp_file:
            wrp_data = wrp_file.read()
        section_offset, _ = _find_apic_section(wrp_data, _APIC_SECTION_MEMORY)
        # One byte more than the data holds. Keep the sizes equal so the bounds
        # check, not the size mismatch, rejects it.
        size = len(wrp_data) - section_offset + 1
        _patch_apic_section_entry(path, _APIC_SECTION_MEMORY, size=size, uncompressed_size=size)

    cases = {
        "section table offset": (
            lambda path: _patch_apic_file_header(path, section_table_offset=1 << 40),
            r"section table is out of bounds",
        ),
        "section count": (
            lambda path: _patch_apic_file_header(path, num_sections=0xFFFFFFFF),
            r"section table is out of bounds",
        ),
        # An offset exactly at the end passes the offset check and fails only the
        # size check, so go one byte further.
        "section offset": (
            lambda path: _patch_apic_section_entry(path, _APIC_SECTION_MEMORY, offset=os.path.getsize(path) + 1),
            r"section \d+ is out of bounds",
        ),
        "section size": (
            grow_memory_section_past_end,
            r"section \d+ is out of bounds",
        ),
        "metadata header": (
            lambda path: truncate_metadata(path, binding=False),
            r"Invalid APIC metadata header",
        ),
        "metadata binding": (
            lambda path: truncate_metadata(path, binding=True),
            r"Invalid APIC binding record",
        ),
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        # The graph's single binding is its last record, so one extra record of any
        # kind exhausts the section inside that kind's record loop. Counts stay
        # small so that a loader without the check cannot loop for billions of
        # records.
        path = os.path.join(tmpdir, "metadata_counts.wrp")
        _save_apic_memory_validation_graph(path, device)
        with open(path, "rb") as wrp_file:
            wrp_data = wrp_file.read()
        counts = _APIC_METADATA_HEADER_TAIL.unpack_from(wrp_data, metadata_header_tail_offset(wrp_data))[1:]
        test.assertEqual(counts, (0, 0, 1, 0, 0))
        for record_index, kind in enumerate(("module", "kernel", "binding", "mesh", "pointer-location")):
            cases[f"{kind} count"] = (
                partial(patch_record_count, record_index=record_index, count=counts[record_index] + 1),
                rf"Invalid APIC {kind} record {counts[record_index]}\b",
            )

        for case, (corrupt, message_pattern) in cases.items():
            with test.subTest(case=case):
                path = os.path.join(tmpdir, case.replace(" ", "_") + ".wrp")
                _save_apic_memory_validation_graph(path, device)
                corrupt(path)
                _assert_apic_load_rejected(test, path, device, message_pattern)


def test_live_hashgrid_capture_does_not_snapshot_inputs(test, device):
    """Keep live-only HashGrid input regions out of serialized snapshots."""
    base = wp.zeros(4096, dtype=wp.vec3, device=device)
    points = base[:1]
    grid = wp.HashGrid(16, 16, 16, device=device)

    with wp.ScopedCapture(device=device, apic=False, force_module_load=False) as capture:
        apic_capture = wp_context.runtime._apic_capture
        branch_start = wp_context.runtime.core.wp_apic_begin_branch(apic_capture.apic_state)
        try:
            grid.build(points, 1.0)
        finally:
            branch_body = wp_context.runtime.core.wp_apic_end_branch(apic_capture.apic_state, branch_start)
            wp_context.runtime.core.wp_apic_free_branch_body(branch_body)

    test.assertEqual(capture.graph._apic_capture.operation_count, 0)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "live_hashgrid_inputs.wrp")
        result = wp_context.runtime.core.wp_apic_state_save(
            capture.graph.apic_state,
            path.encode("utf-8"),
            0,
            None,
        )
        test.assertTrue(result, wp_context.runtime.get_error_string())

        with open(path, "rb") as wrp_file:
            wrp_data = wrp_file.read()
        memory_offset, memory_size = _find_apic_section(wrp_data, _APIC_SECTION_MEMORY)
        test.assertEqual(memory_size, 4)
        test.assertEqual(_APIC_UINT32.unpack_from(wrp_data, memory_offset)[0], 0)


def test_save_single_kernel(test, device):
    """Save a kernel graph and verify its WRP file uses the current format version."""
    n = 256
    a = wp.array(np.arange(n, dtype=np.float32), device=device)
    b = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=n, inputs=[a, b, 3.0], device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test_single")
        wp.capture_save(capture.graph, path, inputs={"a": a}, outputs={"b": b})

        wrp_path = path + ".wrp"
        test.assertTrue(os.path.exists(wrp_path), f"WRP file not found: {wrp_path}")
        test.assertGreater(os.path.getsize(wrp_path), 0, "WRP file is empty")
        with open(wrp_path, "rb") as wrp_file:
            _, version, _, _, _ = _APIC_FILE_HEADER_PREFIX.unpack_from(wrp_file.read())
        test.assertEqual(version, _APIC_FORMAT_VERSION)


def test_load_accepts_current_oversized_no_tid_launch_shape(test, device):
    """Accept unsigned oversized extents when the kernel does not use ``wp.tid()``."""
    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(no_tid_kernel, dim=2**31 + 1, device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "current_oversized_no_tid_shape")
        wp.capture_save(capture.graph, path)

        loaded = wp.capture_load(path, device=device)
        test.assertTrue(loaded.is_loaded)


def test_save_load_round_trip(test, device):
    """Capture, save, load, launch, verify output matches."""
    n = 256
    a = wp.array(np.arange(n, dtype=np.float32), device=device)
    b = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=n, inputs=[a, b, 2.0], device=device)

    # Launch the original graph first to verify it works
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    expected = np.arange(n, dtype=np.float32) * 2.0
    np.testing.assert_allclose(b.numpy(), expected)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test_roundtrip")
        wp.capture_save(capture.graph, path, inputs={"a": a}, outputs={"b": b})

        # Load and launch
        loaded = wp.capture_load(path, device=device)
        test.assertTrue(loaded.is_loaded)
        test.assertIn("a", loaded.params)
        test.assertIn("b", loaded.params)

        wp.capture_launch(loaded)
        wp.synchronize_device(device)

        # Read back results via get_param
        result = wp.zeros(n, dtype=float, device=device)
        loaded.get_param("b", result)
        np.testing.assert_allclose(result.numpy(), expected)


def test_load_same_capture_twice(test, device):
    """Release the first of two loads of one capture and launch the second."""
    n = 16
    a = wp.array(np.arange(n, dtype=np.float32), device=device)
    b = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=n, inputs=[a, b, 2.0], device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "loaded_twice")
        wp.capture_save(capture.graph, path, inputs={"a": a}, outputs={"b": b})
        first = wp.capture_load(path, device=device)
        second = wp.capture_load(path, device=device)

    del first
    gc.collect()

    wp.capture_launch(second)
    result = wp.zeros(n, dtype=float, device=device)
    second.get_param("b", result)
    np.testing.assert_allclose(result.numpy(), np.arange(n, dtype=np.float32) * 2.0)


def test_capture_debug_dot_print_loaded_cpu_graph(test, device):
    """Export a loaded CPU graph exactly as the live graph it was saved from."""
    n = 16
    a = wp.array(np.arange(n, dtype=np.float32), device=device)
    b = wp.zeros(n, dtype=float, device=device)
    c = wp.zeros(n, dtype=float, device=device)
    cond = wp.array([1], dtype=wp.int32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=n, inputs=[a, b, 2.0], device=device)
        wp.copy(c, b)
        wp.capture_if(cond, on_true=lambda: wp.launch(scale_kernel, dim=n, inputs=[c, b, 3.0], device=device))

    # A launch is labelled by its kernel's name in the module the graph retains.
    scale_name = next(iter(capture.graph.module_execs)).get_kernel_mangled_name(scale_kernel)

    live_dot = export_debug_dot(capture.graph, verbose=False)
    live_verbose_dot = export_debug_dot(capture.graph, verbose=True)
    test.assertIn(f'"graph_1_node_0"[style="bold" shape="octagon" label="0\\n{scale_name}"];\n', live_dot)
    test.assertIn('"graph_1_node_1"[style="solid" shape="trapezium" label="1\\nMEMCPY\\n(HtoH,64)"];\n', live_dot)
    test.assertIn(
        '"graph_1_node_2"[style="bold" shape="record" label="{CONDITIONAL | {ID | 2} '
        '| {Conditional Type | IF} | {True | graph_2}}"];\n',
        live_dot,
    )
    test.assertIn(f'"graph_2_node_0"[style="bold" shape="octagon" label="0\\n{scale_name}"];\n', live_dot)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "loaded_cpu")
        wp.capture_save(capture.graph, path, inputs={"a": a}, outputs={"b": b})
        loaded = wp.capture_load(path, device=device)

        with open(path + ".wrp", "rb") as wrp_file:
            wrp = wrp_file.read()
        modules_dir = path + "_modules"
        modules = {}
        for filename in os.listdir(modules_dir):
            with open(os.path.join(modules_dir, filename), "rb") as module_file:
                modules[filename] = module_file.read()
        loaded_from_bytes = wp.capture_load_from_bytes(wrp, modules, device=device)

    test.assertEqual(export_debug_dot(loaded, verbose=False), live_dot)
    test.assertEqual(export_debug_dot(loaded, verbose=True), live_verbose_dot)
    test.assertEqual(export_debug_dot(loaded_from_bytes, verbose=False), live_dot)
    test.assertEqual(export_debug_dot(loaded_from_bytes, verbose=True), live_verbose_dot)

    # Exporting leaves the loaded graph replayable.
    wp.capture_launch(loaded)
    result = wp.zeros(n, dtype=float, device=device)
    loaded.get_param("b", result)
    np.testing.assert_array_equal(result.numpy(), np.arange(n, dtype=np.float32) * 6.0)


def test_capture_debug_dot_print_loaded_cpu_graph_launch_ndim(test, device):
    """Export a loaded launch's bounds with the dimensionality that replay uses.

    Replay clamps a launch record's ``ndim`` to [1, 4], and loading accepts values outside it.
    """
    n = 16
    a = wp.array(np.arange(n, dtype=np.float32), device=device)
    b = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=n, inputs=[a, b, 2.0], device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "launch_ndim")
        wp.capture_save(capture.graph, path, inputs={"a": a}, outputs={"b": b})

        _replace_only_apic_kernel_ndim(path + ".wrp", 0)
        below = wp.capture_load(path, device=device)
        _replace_only_apic_kernel_ndim(path + ".wrp", 5)
        above = wp.capture_load(path, device=device)

    test.assertIn("{bounds | (16)} | {threads | 16}", export_debug_dot(below, verbose=True))
    test.assertIn("{bounds | (16, 0, 0, 0)} | {threads | 16}", export_debug_dot(above, verbose=True))


def test_capture_debug_dot_print_loaded_cpu_graph_escaped_labels(test, device):
    """Escape the kernel key and module hash of a loaded launch, which come from its file.

    Loading accepts any bytes in them. In DOT, a quote or backslash must be escaped in any
    label, braces, bars, and angle brackets too in a record label, and control characters
    have no escape, so they become ``?``.
    """
    n = 16
    a = wp.array(np.arange(n, dtype=np.float32), device=device)
    b = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=n, inputs=[a, b, 2.0], device=device)
    module_exec = next(iter(capture.graph.module_execs))
    module_hash = module_exec.module_hash.hex()
    kernel_key = module_exec.get_kernel_mangled_name(scale_kernel)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "escaped_labels")
        wp.capture_save(capture.graph, path, inputs={"a": a}, outputs={"b": b})
        _replace_in_only_apic_kernel_launch(path + ".wrp", kernel_key[:12].encode(), b'k"\\{|}<>\n\x7f_x')
        _replace_in_only_apic_kernel_launch(path + ".wrp", module_hash[:8].encode(), b'h"\\{|}<>')
        loaded = wp.capture_load(path, device=device)

    test.assertEqual(
        export_debug_dot(loaded, verbose=False),
        "digraph dot {\n"
        "subgraph cluster_1 {\n"
        'label="graph_1" graph[style="dashed"];\n'
        r'"graph_1_node_0"[style="bold" shape="octagon" label="0\nk\"\\{|}<>??_x' + kernel_key[12:] + '"];\n'
        "}\n"
        "}\n",
    )
    test.assertEqual(
        export_debug_dot(loaded, verbose=True),
        "digraph dot {\n"
        "subgraph cluster_1 {\n"
        'label="graph_1" graph[style="dashed"];\n'
        r'"graph_1_node_0"[style="bold" shape="record" label="{KERNEL | {ID | 0 | k\"\\\{\|\}\<\>??_x'
        + kernel_key[12:]
        + "} "
        r"| {direction | forward} | {bounds | (16)} | {threads | 16} "
        r"| {module | h\"\\\{\|\}\<\>" + module_hash[8:] + r"} | {params | 3}}" + '"];\n'
        "}\n"
        "}\n",
    )


def test_capture_debug_dot_print_loaded_cuda_graph(test, device):
    """Export a loaded CUDA graph before its first launch, then launch it."""
    n = 16
    a = wp.array(np.arange(n, dtype=np.float32), device=device)
    b = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=n, inputs=[a, b, 2.0], device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "loaded_cuda")
        wp.capture_save(capture.graph, path, inputs={"a": a}, outputs={"b": b})
        loaded = wp.capture_load(path, device=device)

        dot_path = os.path.join(tmpdir, "graph.dot")
        wp.capture_debug_dot_print(loaded, dot_path, verbose=False)
        with open(dot_path) as dot_file:
            dot = dot_file.read()

    test.assertTrue(dot.startswith("digraph"))
    test.assertRegex(dot, r"scale_kernel_[0-9a-f]+_cuda_kernel_forward")

    wp.capture_launch(loaded)
    result = wp.zeros(n, dtype=float, device=device)
    loaded.get_param("b", result)
    np.testing.assert_array_equal(result.numpy(), np.arange(n, dtype=np.float32) * 2.0)


def test_save_load_large_shared_memory(test, device, conditional=False):
    """Restore a loaded tile kernel's dynamic shared-memory opt-in."""
    if device.max_shared_memory_per_block <= 64 * 1024:
        test.skipTest("Requires more than 64 KiB of shared memory per block")
    if conditional and not wp.is_conditional_graph_supported():
        test.skipTest("CUDA conditional graph nodes require Toolkit and driver 12.4+")

    @wp.kernel(module="unique", enable_backward=False)
    def double_tile(src: wp.array2d[float], dst: wp.array2d[float]):
        tile = wp.tile_load(src, shape=(128, 128), storage="shared")
        wp.tile_store(dst, wp.tile_map(wp.add, tile, tile))

    values = np.arange(128 * 128, dtype=np.float32).reshape(128, 128)
    src = wp.array(values, device=device)
    dst = wp.zeros_like(src)
    condition = wp.ones(1, dtype=wp.int32, device=device) if conditional else None
    wp.load_module(module=double_tile.module, device=device, block_dim=64)

    def double_tile_body():
        wp.launch_tiled(double_tile, dim=[1], inputs=[src, dst], block_dim=64, device=device)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        if conditional:
            wp.capture_if(condition, on_true=double_tile_body)
        else:
            double_tile_body()

    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(dst.numpy(), values * 2.0)
    # Save a zeroed output so its initial contents cannot mask a missing launch.
    dst.zero_()

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "large_shared_memory")
        wp.capture_save(capture.graph, path, inputs={"src": src}, outputs={"dst": dst})
        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        result = wp.empty_like(dst)
        loaded.get_param("dst", result)
        np.testing.assert_array_equal(result.numpy(), values * 2.0)


def test_save_load_large_shared_memory_backward(test, device):
    """Restore the backward kernel's larger dynamic shared-memory limit."""
    if device.max_shared_memory_per_block <= 64 * 1024:
        test.skipTest("Requires more than 64 KiB of shared memory per block")

    @wp.kernel(module="unique")
    def copy_tile(src: wp.array2d[float], dst: wp.array2d[float]):
        tile = wp.tile_load(src, shape=(64, 128), storage="shared")
        wp.tile_store(dst, tile)

    # The forward kernel uses 32 KiB, while its backward kernel uses 64 KiB.
    values = np.arange(64 * 128, dtype=np.float32).reshape(64, 128)
    src = wp.zeros((64, 128), dtype=float, device=device)
    dst = wp.zeros_like(src)
    src_grad = wp.zeros_like(src)
    dst_grad = wp.array(values, device=device)
    wp.load_module(module=copy_tile.module, device=device, block_dim=64)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch_tiled(
            copy_tile,
            dim=[1],
            inputs=[src, dst],
            adj_inputs=[src_grad, dst_grad],
            adjoint=True,
            block_dim=64,
            device=device,
        )

    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(src_grad.numpy(), values)
    src_grad.zero_()
    # The live backward launch consumes its incoming output gradient.
    dst_grad.assign(values)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "large_shared_memory_backward")
        wp.capture_save(capture.graph, path, inputs={"dst_grad": dst_grad}, outputs={"src_grad": src_grad})
        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        result = wp.empty_like(src_grad)
        loaded.get_param("src_grad", result)
        np.testing.assert_array_equal(result.numpy(), values)


def test_save_load_block_dependent_static_kernel(test, device):
    """Serialize the selected executable's symbols after switching block sizes."""

    @wp.func
    def write_tile_length(tile_length_out: wp.array[int]):
        tile = wp.tile(1)
        tile_length_out[0] = wp.static(len(tile))

    @wp.kernel(module="unique", enable_backward=False)
    def tile_length_kernel(tile_length_out: wp.array[int]):
        write_tile_length(tile_length_out)

    tile_length_out = wp.zeros(1, dtype=int, device=device)
    wp.launch(tile_length_kernel, dim=1, inputs=[tile_length_out], block_dim=256, device=device)
    wp.launch(tile_length_kernel, dim=1, inputs=[tile_length_out], block_dim=64, device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(tile_length_kernel, dim=1, inputs=[tile_length_out], block_dim=256, device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        capture_path = os.path.join(tmpdir, "block_dependent_static")
        wp.capture_save(capture.graph, capture_path, outputs={"tile_length": tile_length_out})
        loaded_graph = wp.capture_load(capture_path, device=device)
        wp.capture_launch(loaded_graph)
        loaded_graph.get_param("tile_length", tile_length_out)
        np.testing.assert_array_equal(tile_length_out.numpy(), [256])


def test_cuda_source_fallback_and_guest_cache(test, device):
    """Compile a rejected packaged binary from source, then reuse its guest cache.

    The guest is compiled to PTX only when NVRTC cannot target the exact device
    architecture. In that case, the published ``.ptx`` guest cache must not
    contain NUL bytes, like the other PTX files Warp writes.
    """
    n = 64
    a = wp.array(np.arange(n, dtype=np.float32), device=device)
    b = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=n, inputs=[a, b, 2.0], device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "source_fallback")
        wp.capture_save(capture.graph, path, inputs={"a": a}, outputs={"b": b}, source_fallback=True)

        module_info = next(iter(capture.graph._apic_capture.collected_modules.values()))
        artifact = module_info["cuda_compile_artifact"]
        test.assertIsNotNone(artifact)
        test.assertEqual(
            artifact["source_filename"],
            os.path.splitext(module_info["binary_filename"])[0] + ".cu",
        )
        modules_dir = path + "_modules"
        packaged_binary = os.path.join(modules_dir, module_info["binary_filename"])
        source_path = os.path.join(modules_dir, artifact["source_filename"])
        test.assertTrue(os.path.isfile(source_path))
        test.assertFalse(any(name.endswith(".apic.json") for name in os.listdir(modules_dir)))

        # A corrupt packaged binary is recoverable when its validated source is
        # present. The native resolver must remain quiet and compile in memory.
        with open(packaged_binary, "wb") as binary_file:
            binary_file.write(b"intentionally invalid CUDA module")

        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        result = wp.zeros(n, dtype=float, device=device)
        loaded.get_param("b", result)
        np.testing.assert_allclose(result.numpy(), np.arange(n, dtype=np.float32) * 2.0)

        guest_cache = [name for name in os.listdir(modules_dir) if name.startswith("apic_guest_")]
        test.assertEqual(len(guest_cache), 1)
        if guest_cache[0].endswith(".ptx"):
            with open(os.path.join(modules_dir, guest_cache[0]), "rb") as guest_file:
                test.assertEqual(guest_file.read().count(0), 0, f"{guest_cache[0]} contains NUL bytes")

        # Cache lookup precedes source access. Removing the source proves the
        # second load consumes the persistent compiled output without NVRTC.
        os.remove(source_path)
        del loaded
        gc.collect()

        # The binary-only C entry point shares the resolver and may reuse a
        # previously published guest cache without receiving an include path.
        native_graph = wp_context.runtime.core.wp_apic_load_graph(
            device.context,
            path.encode("utf-8"),
            0,
        )
        test.assertTrue(native_graph, wp_context.runtime.get_error_string())
        wp_context.runtime.core.wp_apic_destroy_graph(native_graph)

        cached = wp.capture_load(path, device=device)
        wp.capture_launch(cached)
        cached.get_param("b", result)
        np.testing.assert_allclose(result.numpy(), np.arange(n, dtype=np.float32) * 2.0)


def test_cuda_packaged_binary_fast_path(test, device):
    """Load a fresh packaged CUDA binary through both APIC entry points."""
    n = 64
    a = wp.array(np.arange(n, dtype=np.float32), device=device)
    b = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=n, inputs=[a, b, 2.0], device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "packaged_binary")
        wp.capture_save(capture.graph, path, inputs={"a": a}, outputs={"b": b})
        modules_dir = path + "_modules"
        test.assertFalse(any(name.endswith(".cu") for name in os.listdir(modules_dir)))

        def assert_no_guest_cache():
            test.assertFalse(any(name.startswith("apic_guest_") for name in os.listdir(modules_dir)))

        assert_no_guest_cache()

        # Exercise the original standalone entry point before any extended load
        # has had an opportunity to publish a guest-compiled cache entry.
        native_graph = wp_context.runtime.core.wp_apic_load_graph(
            device.context,
            path.encode("utf-8"),
            0,
        )
        test.assertTrue(native_graph, wp_context.runtime.get_error_string())
        try:
            native_exec = wp_context.runtime.core.wp_apic_get_cuda_graph_exec(native_graph)
            test.assertTrue(native_exec, wp_context.runtime.get_error_string())
        finally:
            wp_context.runtime.core.wp_apic_destroy_graph(native_graph)
        assert_no_guest_cache()

        # Python uses the extended entry point, but a compatible packaged binary
        # must still win without consulting or populating the guest cache.
        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        result = wp.zeros(n, dtype=float, device=device)
        loaded.get_param("b", result)
        np.testing.assert_allclose(result.numpy(), np.arange(n, dtype=np.float32) * 2.0)
        assert_no_guest_cache()


def test_cuda_source_enabled_capture_load_from_bytes(test, device):
    """Load source-enabled captures from packaged bytes and validate their digests."""
    a = wp.ones(8, dtype=float, device=device)
    b = wp.zeros(8, dtype=float, device=device)
    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=8, inputs=[a, b, 2.0], device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "source_enabled")
        wp.capture_save(capture.graph, path, outputs={"b": b}, source_fallback=True)
        with open(path + ".wrp", "rb") as wrp_file:
            wrp_data = wrp_file.read()
        modules = {}
        for info in capture.graph._apic_capture.collected_modules.values():
            filename = info["binary_filename"]
            with open(os.path.join(path + "_modules", filename), "rb") as binary_file:
                modules[filename] = binary_file.read()

    loaded = wp.capture_load_from_bytes(wrp_data, modules, device=device)
    wp.capture_launch(loaded)
    result = wp.zeros(8, dtype=float, device=device)
    loaded.get_param("b", result)
    np.testing.assert_allclose(result.numpy(), np.full(8, 2.0, dtype=np.float32))

    filename = next(iter(modules))
    modules[filename] = b"intentionally invalid CUDA module"
    with suppress_native_error_output(), test.assertRaisesRegex(RuntimeError, "SHA-256 check"):
        wp.capture_load_from_bytes(wrp_data, modules, device=device)


def test_cuda_source_fallback_reports_missing_source(test, device):
    """Report both packaged-binary rejection and a missing source dependency."""
    a = wp.ones(8, dtype=float, device=device)
    b = wp.zeros(8, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=8, inputs=[a, b, 2.0], device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "missing_source")
        wp.capture_save(capture.graph, path, outputs={"b": b}, source_fallback=True)
        module_info = next(iter(capture.graph._apic_capture.collected_modules.values()))
        artifact = module_info["cuda_compile_artifact"]
        test.assertIsNotNone(artifact)
        modules_dir = path + "_modules"
        with open(os.path.join(modules_dir, module_info["binary_filename"]), "wb") as binary_file:
            binary_file.write(b"intentionally invalid CUDA module")
        os.remove(os.path.join(modules_dir, artifact["source_filename"]))

        with (
            suppress_native_error_output(),
            test.assertRaisesRegex(
                RuntimeError,
                r"packaged binary.*SHA-256 check.*generated source.*was not found",
            ),
        ):
            wp.capture_load(path, device=device)


def test_cuda_source_fallback_rejects_mathdx_link_inputs(test, device):
    """Reject source fallback for a real MathDx-linked module while binary-only saving still works."""
    if not wp_context.runtime.core.wp_is_mathdx_enabled():
        test.skipTest("Warp was built without MathDx")
    if not wp.config.enable_mathdx_gemm:
        test.skipTest("MathDx GEMM is disabled")

    a = wp.array(np.eye(16, dtype=np.float32), device=device)
    b = wp.array(np.arange(256, dtype=np.float32).reshape(16, 16), device=device)
    c = wp.zeros((16, 16), dtype=float, device=device)

    # Build and load the module outside the capture.
    wp.launch_tiled(apic_mathdx_matmul_kernel, dim=[1], inputs=[a, b, c], block_dim=64, device=device)
    np.testing.assert_allclose(c.numpy(), b.numpy())
    c.zero_()
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch_tiled(apic_mathdx_matmul_kernel, dim=[1], inputs=[a, b, c], block_dim=64, device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "mathdx")
        with test.assertRaises(RuntimeError) as raised:
            wp.capture_save(capture.graph, path, outputs={"c": c}, source_fallback=True)
        test.assertIn(
            "external link inputs are required (generated source declares LTO-IR or fatbin inputs)",
            str(raised.exception),
        )
        test.assertFalse(os.path.exists(path + ".wrp"))
        test.assertFalse(os.path.exists(path + "_modules"))

        wp.capture_save(capture.graph, path, outputs={"c": c})
        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        result = wp.zeros_like(c)
        loaded.get_param("c", result)
        np.testing.assert_allclose(result.numpy(), b.numpy())


def test_capture_save_binary_only_cuda_module(test, device):
    """Save CUDA binaries silently by default and when fallback is disabled."""
    a = wp.ones(8, dtype=float, device=device)
    b = wp.zeros(8, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=8, inputs=[a, b, 2.0], device=device)

    module_info = next(iter(capture.graph._apic_capture.collected_modules.values()))
    artifact = module_info["cuda_compile_artifact"]
    test.assertIsNotNone(artifact)
    for explicit in (False, True):
        with (
            test.subTest(explicit=explicit),
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch.dict(artifact, {"fallback_reason": "external_includes"}),
            mock.patch.object(wp_context, "log_warning") as warning,
        ):
            path = os.path.join(tmpdir, "binary_only")
            kwargs = {"source_fallback": False} if explicit else {}
            wp.capture_save(capture.graph, path, outputs={"b": b}, **kwargs)
            warning.assert_not_called()
            test.assertTrue(os.path.isfile(path + ".wrp"))
            test.assertFalse(any(name.endswith(".cu") for name in os.listdir(path + "_modules")))
            loaded = wp.capture_load(path, device=device)
            wp.capture_launch(loaded)
            result = wp.zeros(8, dtype=float, device=device)
            loaded.get_param("b", result)
            np.testing.assert_allclose(result.numpy(), np.full(8, 2.0, dtype=np.float32))


def test_capture_save_binary_only_after_source_fallback(test, device):
    """Remove stale source exports and metadata when fallback is disabled."""
    a = wp.ones(8, dtype=float, device=device)
    b = wp.zeros(8, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=8, inputs=[a, b, 2.0], device=device)

    for explicit in (False, True):
        with test.subTest(explicit=explicit), tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "binary_after_portable")
            wp.capture_save(capture.graph, path, outputs={"b": b}, source_fallback=True)
            modules_dir = path + "_modules"
            test.assertTrue(any(name.endswith(".cu") for name in os.listdir(modules_dir)))
            kwargs = {"source_fallback": False} if explicit else {}
            wp.capture_save(capture.graph, path, outputs={"b": b}, **kwargs)
            test.assertFalse(any(name.endswith(".cu") for name in os.listdir(modules_dir)))
            loaded = wp.capture_load(path, device=device)
            wp.capture_launch(loaded)
            result = wp.zeros(8, dtype=float, device=device)
            loaded.get_param("b", result)
            np.testing.assert_allclose(result.numpy(), np.full(8, 2.0, dtype=np.float32))
            del loaded
            gc.collect()

            module_info = next(iter(capture.graph._apic_capture.collected_modules.values()))
            with open(os.path.join(modules_dir, module_info["binary_filename"]), "wb") as binary_file:
                binary_file.write(b"intentionally invalid CUDA module")

            _assert_apic_load_rejected(test, path, device, r"Failed to load APIC graph")
            error = wp_context.runtime.get_error_string()
            test.assertNotIn("generated source", error)
            test.assertNotIn("SHA-256", error)
            test.assertFalse(any(name.startswith("apic_guest_") for name in os.listdir(modules_dir)))


def test_capture_save_failed_overwrite_remains_replayable(test, device):
    """Replay an existing CPU or CUDA artifact after serialization or publication fails."""
    a = wp.ones(8, dtype=float, device=device)
    b = wp.zeros(8, dtype=float, device=device)
    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=8, inputs=[a, b, 2.0], device=device)

    for failure in ("native", "publication"):
        with test.subTest(failure=failure), tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "existing")
            wp.capture_save(capture.graph, path, outputs={"b": b}, source_fallback=device.is_cuda)
            original = _snapshot_apic_export(path)
            original_entries = set(os.listdir(tmpdir))
            native_save = wp_context.runtime.core.wp_apic_state_save
            replace = os.replace

            def save_graph(state, filename, target_arch, context, failure=failure, native_save=native_save):
                if failure == "native":
                    with open(filename, "wb") as wrp_file:
                        wrp_file.write(b"partial capture")
                    return False
                return native_save(state, filename, target_arch, context)

            def publish(src, dst, failure=failure, path=path, replace=replace):
                if failure == "publication" and dst == path + ".wrp":
                    raise OSError("injected publication failure")
                return replace(src, dst)

            with (
                mock.patch.object(wp_context.runtime.core, "wp_apic_state_save", side_effect=save_graph),
                mock.patch.object(wp_context.os, "replace", side_effect=publish),
            ):
                with test.assertRaises((RuntimeError, OSError)):
                    wp.capture_save(capture.graph, path, outputs={"b": b}, source_fallback=False)
            test.assertEqual(_snapshot_apic_export(path), original)
            test.assertEqual(set(os.listdir(tmpdir)), original_entries)

            loaded = wp.capture_load(path, device=device)
            wp.capture_launch(loaded)
            result = wp.zeros(8, dtype=float, device=device)
            loaded.get_param("b", result)
            np.testing.assert_allclose(result.numpy(), np.full(8, 2.0, dtype=np.float32))
            del loaded
            gc.collect()


def test_save_load_capture_time_scratch_cuda(test, device):
    """Treat capture-time CUDA allocations as graph-scoped scratch buffers.

    A buffer allocated via the bare wp.array(shape=...) constructor *during* a
    CUDA APIC capture is graph-scoped. track_array marks it transient (keyed on this
    capture's apic_state) so capture_save serializes its size only and the rebuild
    regenerates it from the recorded kernels. A persistent array allocated *before* the
    capture must stay non-transient and round-trip with its real data (scoping invariant)."""
    n = 64
    a = wp.array(np.arange(n, dtype=np.float32), device=device)  # persistent input
    out = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        # Bare constructor bypasses wp.empty(); allocated during capture -> transient.
        scratch = wp.array(shape=(n,), dtype=float, device=device)
        wp.launch(scale_kernel, dim=n, inputs=[a, scratch, 2.0], device=device)  # scratch = a * 2
        wp.launch(scale_kernel, dim=n, inputs=[scratch, out, 3.0], device=device)  # out = scratch * 3

    apic_capture = capture.graph._apic_capture
    scratch_region = apic_capture.get_region_id(scratch)
    input_region = apic_capture.get_region_id(a)
    # Capture-time scratch is transient; the pre-capture input is not (scoping invariant).
    test.assertIn(scratch_region, apic_capture._transient_regions)
    test.assertNotIn(input_region, apic_capture._transient_regions)

    expected = np.arange(n, dtype=np.float32) * 6.0
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "scratch_roundtrip")
        wp.capture_save(capture.graph, path, inputs={"a": a}, outputs={"out": out})
        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        wp.synchronize_device(device)
        result = wp.zeros(n, dtype=float, device=device)
        loaded.get_param("out", result)
        np.testing.assert_allclose(result.numpy(), expected)


def test_apic_h2d_rejected_during_capture(test, device):
    """Reject host-to-device transfers during CUDA APIC capture.

    Host-to-device transfers are not recorded into the APIC byte stream, so
    initializing a CUDA array from host data during an APIC capture cannot be reproduced on
    replay. wp.copy() from a host array and wp.array(data=..., device=cuda) must be rejected
    rather than silently producing an uninitialized region on load."""
    n = 16
    host = np.arange(n, dtype=np.float32)
    dst = wp.zeros(n, dtype=float, device=device)
    src_cpu = wp.array(host, device="cpu")
    other_stream = wp.Stream(device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
        capture_stream = wp.get_stream(device)
        dst.fill_(0.0)  # a recorded op so the capture is non-empty
        with test.assertRaises(NotImplementedError):
            wp.copy(dst, src_cpu)
        with test.assertRaises(NotImplementedError):
            wp.array(host, dtype=float, device=device)
        # The copy runs on the given stream, not the current one.
        with wp.ScopedStream(other_stream, sync_enter=False):
            with test.assertRaises(NotImplementedError):
                wp.copy(dst, src_cpu, stream=capture_stream)


def test_apic_cuda_copy_gaps_rejected_during_capture(test, device):
    """Reject unrepresentable copy variants during CUDA APIC capture.

    Copy variants with no APIC byte-stream representation must fail loudly under a CUDA
    APIC capture rather than silently dropping from the saved graph: a non-contiguous
    (indexed/strided) CUDA copy, and a device-to-host copy. Contiguous same-device D2D is
    recorded and unaffected."""
    base = wp.zeros(8, dtype=wp.float32, device=device)
    idx = wp.array([0, 2, 4, 6], dtype=wp.int32, device=device)
    indexed_dst = wp.indexedarray1d(base, [idx])
    src4 = wp.zeros(4, dtype=wp.float32, device=device)
    cuda_src = wp.zeros(4, dtype=wp.float32, device=device)
    cpu_dst = wp.zeros(4, dtype=wp.float32, device="cpu")
    other_stream = wp.Stream(device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        capture_stream = wp.get_stream(device)
        base.fill_(0.0)  # a recorded op so the capture is non-empty
        # Non-contiguous (indexed) CUDA copy: no APIC record -> must reject, not silently drop.
        with test.assertRaises(NotImplementedError):
            wp.copy(indexed_dst, src4)
        # The copy kernel runs on the destination's current stream, which waits on the given stream first, so the
        # copy lands in the capture when either stream is part of it.
        with test.assertRaises(NotImplementedError):
            wp.copy(indexed_dst, src4, stream=other_stream)
        with wp.ScopedStream(other_stream, sync_enter=False):
            with test.assertRaises(NotImplementedError):
                wp.copy(indexed_dst, src4, stream=capture_stream)
        # Device-to-host copy: no host-destination region model yet -> must reject.
        with test.assertRaises(NotImplementedError):
            wp.copy(cpu_dst, cuda_src)
        # The legacy stream can't run work while a blocking stream captures, so a readback on it is rejected too.
        with test.assertRaises(NotImplementedError):
            wp.copy(cpu_dst, cuda_src, stream=wp.get_device(device).null_stream)

    # The rejected readbacks left the capture valid.
    base.fill_(1.0)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(base.numpy(), np.zeros(8, dtype=np.float32))


def test_capture_strided_fill(test, device):
    """Replay fill_() and zero_() on strided views in operation order.

    Each launch starts from a different array state, so a fill applied once at capture time
    cannot pass. Comparing the whole array catches writes outside the views."""
    base = wp.zeros((3, 4), dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(add_one_2d_kernel, dim=base.shape, inputs=[base], device=device)
        base[:, 1].fill_(7.0)
        base[::2, 2:4].zero_()

    # Capturing records the operations without running them.
    np.testing.assert_array_equal(base.numpy(), np.zeros((3, 4), dtype=np.float32))

    wp.capture_launch(capture.graph)
    expected = np.full((3, 4), 1.0, dtype=np.float32)
    expected[:, 1] = 7.0
    expected[::2, 2:4] = 0.0
    np.testing.assert_array_equal(base.numpy(), expected)

    base.fill_(-5.0)
    wp.capture_launch(capture.graph)
    expected = np.full((3, 4), -4.0, dtype=np.float32)
    expected[:, 1] = 7.0
    expected[::2, 2:4] = 0.0
    np.testing.assert_array_equal(base.numpy(), expected)


def _assert_strided_fill_replays(test, device, dtype, value, sentinel):
    """Capture ``base[1::2, 1].fill_(value)``, reset ``base`` to ``sentinel``, and check one replay."""
    base = wp.zeros((4, 3), dtype=dtype, device=device)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        base[1::2, 1].fill_(value)

    base.fill_(sentinel)
    expected = base.numpy().copy()
    expected[1::2, 1] = value

    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(base.numpy(), expected)


def test_capture_strided_fill_dtypes(test, device):
    """Replay strided fills of 1-, 2-, 8-, and 12-byte elements with their exact bits."""
    _assert_strided_fill_replays(test, device, wp.int8, 5, -1)
    _assert_strided_fill_replays(test, device, wp.float16, 1.5, -2.0)
    # The value needs more than 32 bits, so a truncated element fails.
    _assert_strided_fill_replays(test, device, wp.int64, 2**40 + 3, -1)
    _assert_strided_fill_replays(test, device, wp.vec3, (1.0, 2.0, 3.0), (-1.0, -1.0, -1.0))


def test_capture_strided_fill_ndim(test, device):
    """Replay strided fills of 3-D and 4-D views."""
    volume = wp.zeros((2, 3, 4), dtype=float, device=device)
    grid = wp.zeros((2, 3, 4, 5), dtype=float, device=device)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        volume[:, ::2, 1:4].fill_(3.0)
        grid[:, 1:, ::2, 1:4].fill_(4.0)

    volume.fill_(-1.0)
    grid.fill_(-1.0)
    wp.capture_launch(capture.graph)

    expected_volume = np.full((2, 3, 4), -1.0, dtype=np.float32)
    expected_volume[:, ::2, 1:4] = 3.0
    np.testing.assert_array_equal(volume.numpy(), expected_volume)

    expected_grid = np.full((2, 3, 4, 5), -1.0, dtype=np.float32)
    expected_grid[:, 1:, ::2, 1:4] = 4.0
    np.testing.assert_array_equal(grid.numpy(), expected_grid)


def test_capture_indexed_fill(test, device):
    """Replay fill_() and zero_() on indexed arrays through their launch-time indices."""
    base = wp.zeros(6, dtype=float, device=device)
    fill_indices = wp.array([1, 4], dtype=wp.int32, device=device)
    zero_indices = wp.array([2], dtype=wp.int32, device=device)
    filled = wp.indexedarray(base, [fill_indices])
    zeroed = wp.indexedarray(base, [zero_indices])

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        filled.fill_(7.0)
        zeroed.zero_()

    # Capturing records the operations without running them.
    np.testing.assert_array_equal(base.numpy(), np.zeros(6, dtype=np.float32))

    base.fill_(-1.0)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(base.numpy(), np.array([-1.0, 7.0, 0.0, -1.0, 7.0, -1.0], dtype=np.float32))

    # The graph reads the index arrays when it runs, not when it was captured.
    fill_indices.assign(np.array([0, 5], dtype=np.int32))
    zero_indices.assign(np.array([3], dtype=np.int32))
    base.fill_(-1.0)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(base.numpy(), np.array([7.0, -1.0, -1.0, 0.0, -1.0, 7.0], dtype=np.float32))


def test_capture_indexed_fill_computed_indices(test, device):
    """Fill through indices that a kernel writes earlier in the same capture.

    The indexed array indexes the rows of a strided view, so the fill combines an index
    array with strides. On CPU, recording reads nothing, so a fill that used the
    capture-time indices would select the wrong rows."""
    big = wp.zeros((3, 8), dtype=float, device=device)
    rows = wp.array([0, 1], dtype=wp.int32, device=device)
    indexed = wp.indexedarray(big[:, ::2], [rows, None])

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(shift_indices_kernel, dim=rows.shape, inputs=[rows, 1, 3], device=device)
        indexed.fill_(5.0)

    # The first launch shifts the rows to [1, 2].
    big.fill_(-1.0)
    wp.capture_launch(capture.graph)
    expected = np.full((3, 8), -1.0, dtype=np.float32)
    expected[1, ::2] = 5.0
    expected[2, ::2] = 5.0
    np.testing.assert_array_equal(big.numpy(), expected)

    # The second launch shifts the rows to [2, 0].
    big.fill_(-1.0)
    wp.capture_launch(capture.graph)
    expected = np.full((3, 8), -1.0, dtype=np.float32)
    expected[2, ::2] = 5.0
    expected[0, ::2] = 5.0
    np.testing.assert_array_equal(big.numpy(), expected)


def test_capture_fill_negative_strides_rejected(test, device):
    """Reject fills of negative-stride arrays during capture instead of recording them."""
    base = wp.zeros(8, dtype=wp.float32, device=device)
    # A reversed view of base: element i is base[7 - i].
    reversed_view = wp.array(ptr=base.ptr + 28, shape=(8,), strides=(-4,), dtype=wp.float32, device=device)
    indices = wp.array([0, 2], dtype=wp.int32, device=device)
    indexed = wp.indexedarray(reversed_view, [indices])

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
        base.fill_(0.0)  # a recorded op so the capture is non-empty
        with test.assertRaisesRegex(NotImplementedError, r"fill_\(\) on arrays with negative strides"):
            reversed_view.fill_(1.0)
        with test.assertRaisesRegex(NotImplementedError, r"fill_\(\) on arrays with negative strides"):
            indexed.fill_(1.0)


def test_apic_cuda_noncontiguous_fill_oversized_value_rejected(test, device):
    """Reject non-contiguous CUDA fills whose value exceeds the inline fill size.

    Values larger than 3968 bytes need staged device memory that a saved graph cannot
    rebuild, so the fill must fail instead of dropping from the saved graph."""
    big_vec = wp.types.vector(length=1000, dtype=wp.float32)  # 4000 bytes
    base = wp.zeros((2, 2), dtype=big_vec, device=device)
    indices = wp.array([1], dtype=wp.int32, device=device)
    indexed = wp.indexedarray(base, [indices])
    marker = wp.zeros(1, dtype=float, device=device)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
        marker.fill_(0.0)  # a recorded op so the capture is non-empty
        with test.assertRaisesRegex(NotImplementedError, r"larger than 3968 bytes"):
            base[:, 0].zero_()
        with test.assertRaisesRegex(NotImplementedError, r"larger than 3968 bytes"):
            indexed.zero_()


@wp.struct
class _FillRefs:
    """Hold each kind of field through which a struct fill value can reference memory."""

    values: wp.array[float]
    selected: wp.indexedarray[float]
    mesh: wp.handle
    texture: wp.Texture2D
    scale: float


@wp.struct
class _FillRefsOuter:
    inner: _FillRefs


def test_capture_fill_struct_references_rejected(test, device):
    """Reject strided and indexed fills of struct values that hold arrays, handles, or textures.

    The fill record stores the value's bytes, which a saved graph does not relocate, so a
    loaded graph would keep using the original array or handle."""
    entries = wp.zeros(4, dtype=_FillRefs, device=device)
    entry_indices = wp.array([0, 2], dtype=wp.int32, device=device)
    indexed = wp.indexedarray(entries, [entry_indices])
    outer_entries = wp.zeros(4, dtype=_FillRefsOuter, device=device)
    marker = wp.zeros(1, dtype=float, device=device)

    values = wp.array([5.0], dtype=float, device=device)
    value_indices = wp.array([0], dtype=wp.int32, device=device)
    mesh = wp.Mesh(
        points=wp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=wp.vec3, device=device),
        indices=wp.array([0, 1, 2], dtype=wp.int32, device=device),
    )

    with_array = _FillRefs()
    with_array.values = values
    with_indexed = _FillRefs()
    with_indexed.selected = wp.indexedarray(values, [value_indices])
    with_handle = _FillRefs()
    with_handle.mesh = mesh.id
    with_texture = _FillRefs()
    with_texture.texture = wp.Texture2D(np.full((2, 2), 3.0, dtype=np.float32), device=device)
    nested = _FillRefsOuter()
    nested.inner = with_array

    pattern = r"values that hold arrays, non-zero wp\.handle values, or textures"
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
        marker.fill_(0.0)  # a recorded op so the capture is non-empty
        with test.assertRaisesRegex(NotImplementedError, pattern):
            entries[::2].fill_(with_array)
        with test.assertRaisesRegex(NotImplementedError, pattern):
            indexed.fill_(with_array)
        with test.assertRaisesRegex(NotImplementedError, pattern):
            entries[::2].fill_(with_indexed)
        with test.assertRaisesRegex(NotImplementedError, pattern):
            indexed.fill_(with_indexed)
        with test.assertRaisesRegex(NotImplementedError, pattern):
            entries[::2].fill_(with_handle)
        with test.assertRaisesRegex(NotImplementedError, pattern):
            indexed.fill_(with_handle)
        with test.assertRaisesRegex(NotImplementedError, pattern):
            entries[::2].fill_(with_texture)
        with test.assertRaisesRegex(NotImplementedError, pattern):
            indexed.fill_(with_texture)
        with test.assertRaisesRegex(NotImplementedError, pattern):
            outer_entries[::2].fill_(nested)


def test_capture_fill_handles(test, device):
    """Reject strided and indexed fills of ``wp.handle`` arrays with a non-zero handle; record null ones.

    The fill record stores the handle, which a saved graph does not remap, so a loaded graph
    would keep the original mesh ID."""
    handles = wp.array([7, 7, 7, 7], dtype=wp.handle, device=device)
    handle_indices = wp.array([1], dtype=wp.int32, device=device)
    indexed = wp.indexedarray(handles, [handle_indices])
    mesh = wp.Mesh(
        points=wp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=wp.vec3, device=device),
        indices=wp.array([0, 1, 2], dtype=wp.int32, device=device),
    )

    pattern = r"values that hold arrays, non-zero wp\.handle values, or textures"
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        with test.assertRaisesRegex(NotImplementedError, pattern):
            handles[::2].fill_(mesh.id)
        with test.assertRaisesRegex(NotImplementedError, pattern):
            indexed.fill_(mesh.id)
        handles[::2].fill_(0)
        indexed.zero_()

    handles.assign(np.array([7, 7, 7, 7], dtype=np.uint64))
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(handles.numpy(), np.array([0, 0, 0, 7], dtype=np.uint64))


def test_capture_fill_struct_without_references(test, device):
    """Record strided and indexed fills of struct values whose array, handle, and texture fields are null."""
    entries = wp.zeros(4, dtype=_FillRefs, device=device)
    entry_indices = wp.array([1], dtype=wp.int32, device=device)
    indexed = wp.indexedarray(entries, [entry_indices])
    strided_value = _FillRefs()
    strided_value.scale = 2.0
    indexed_value = _FillRefs()
    indexed_value.scale = 3.0

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        entries[::2].fill_(strided_value)
        indexed.fill_(indexed_value)

    entries.zero_()
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(entries.numpy()["scale"], np.array([2.0, 3.0, 2.0, 0.0], dtype=np.float32))


def _capture_fill_beside_other_device_fills(device, other_device):
    """Capture a strided fill on ``device`` while filling arrays on ``other_device``.

    Returns the number of recorded operations, the array on ``device`` after a saved and loaded
    replay, and the array on ``other_device`` as the capture left it.
    """
    own = wp.zeros((4, 2), dtype=float, device=device)
    other = wp.zeros((4, 2), dtype=float, device=other_device)
    other_indices = wp.array([1, 3], dtype=wp.int32, device=other_device)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        own[:, 1].fill_(1.0)
        other[:, 1].fill_(2.0)
        wp.indexedarray(other[:, 0], [other_indices]).fill_(3.0)

    other_after_capture = other.numpy()
    replayed = _replay_saved_capture(capture.graph, device, {"own": own})
    return capture.graph._apic_capture.operation_count, replayed["own"], other_after_capture


def test_apic_cuda_fill_other_device_not_recorded(test, device):
    """Run strided and indexed fills on another CUDA device eagerly, without recording them.

    A second context on the same GPU stands in for another device."""
    operation_count, own, other = _run_on_secondary_cuda_device(device, _capture_fill_beside_other_device_fills)

    test.assertEqual(operation_count, 1)
    np.testing.assert_array_equal(own, np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32))
    np.testing.assert_array_equal(other, np.array([[0.0, 2.0], [3.0, 2.0], [0.0, 2.0], [3.0, 2.0]], dtype=np.float32))


def _capture_fills_under_other_device(device, other_device):
    """Capture a strided and an indexed fill on ``device`` while ``other_device`` is current.

    Returns the number of recorded operations and the array on ``device`` after a saved and
    loaded replay.
    """
    own = wp.zeros((4, 2), dtype=float, device=device)
    indices = wp.array([1, 3], dtype=wp.int32, device=device)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        with wp.ScopedDevice(other_device):
            own[:, 1].fill_(1.0)
            wp.indexedarray(own[:, 0], [indices]).fill_(2.0)

    replayed = _replay_saved_capture(capture.graph, device, {"own": own})
    return capture.graph._apic_capture.operation_count, replayed["own"]


def test_apic_cuda_fill_under_other_device_recorded(test, device):
    """Record strided and indexed fills on the capture's device while another device is current.

    A second context on the same GPU stands in for another device."""
    operation_count, own = _run_on_secondary_cuda_device(device, _capture_fills_under_other_device)

    test.assertEqual(operation_count, 2)
    np.testing.assert_array_equal(own, np.array([[0.0, 1.0], [2.0, 1.0], [0.0, 1.0], [2.0, 1.0]], dtype=np.float32))


def test_apic_capture_while_body_raises_cleanup(test, device):
    """Restore capture state when a ``capture_while`` body raises.

    A raising capture_while body must propagate cleanly and leave the device's
    capture state consistent (parent graph restored, parent capture resumed, APIC recording
    torn down, no leaked branch) so a subsequent capture works. The broken capture is never
    launched -- its while node has an empty body and would loop forever."""
    if device.is_cuda and not wp.is_conditional_graph_supported():
        test.skipTest("CUDA conditional graph nodes require Toolkit and driver 12.4+")

    cond = wp.ones(1, dtype=wp.int32, device=device)

    class Sentinel(Exception):
        pass

    def bad_body():
        raise Sentinel("boom")

    wp.load_module(device=device)
    with test.assertRaises(Sentinel):
        with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
            wp.capture_while(cond, bad_body)

    # The capture was torn down (no leaked global recording state).
    test.assertIsNone(wp_context.runtime._apic_capture)

    # The device is reusable: a fresh capture records and replays correctly.
    out = wp.zeros(8, dtype=float, device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(write_value_kernel, dim=8, inputs=[out, 7.0], device=device)
    out.zero_()
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    np.testing.assert_array_equal(out.numpy(), np.full(8, 7.0, dtype=np.float32))


def test_apic_capture_if_body_raises_cleanup(test, device):
    """Restore capture state when a ``capture_if`` body raises.

    Companion to the capture_while case -- a raising capture_if branch body
    propagates cleanly (branch rolled back, parent graph restored and capture resumed) and
    leaves the device reusable for a subsequent capture."""
    if device.is_cuda and not wp.is_conditional_graph_supported():
        test.skipTest("CUDA conditional graph nodes require Toolkit and driver 12.4+")

    cond = wp.ones(1, dtype=wp.int32, device=device)

    class Sentinel(Exception):
        pass

    def bad_branch():
        raise Sentinel("boom")

    wp.load_module(device=device)
    with test.assertRaises(Sentinel):
        with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
            wp.capture_if(cond, bad_branch)

    test.assertIsNone(wp_context.runtime._apic_capture)

    out = wp.zeros(8, dtype=float, device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(write_value_kernel, dim=8, inputs=[out, 9.0], device=device)
    out.zero_()
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    np.testing.assert_array_equal(out.numpy(), np.full(8, 9.0, dtype=np.float32))


def test_bindings_param_update(test, device):
    """Verify that parameter updates change graph output."""
    n = 128
    a = wp.array(np.ones(n, dtype=np.float32), device=device)
    b = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=n, inputs=[a, b, 5.0], device=device)

    # Launch original graph to populate memory before saving
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test_param_update")
        wp.capture_save(capture.graph, path, inputs={"a": a}, outputs={"b": b})

        loaded = wp.capture_load(path, device=device)

        # First launch with original data (a=1.0) -> b should be 5.0
        wp.capture_launch(loaded)
        wp.synchronize_device(device)
        result = wp.zeros(n, dtype=float, device=device)
        loaded.get_param("b", result)
        np.testing.assert_allclose(result.numpy(), np.full(n, 5.0))  # 1.0 * 5.0

        # Update input with new data
        new_a = wp.array(np.full(n, 10.0, dtype=np.float32), device=device)
        loaded.set_param("a", new_a)

        # Launch with updated input
        wp.capture_launch(loaded)
        wp.synchronize_device(device)
        loaded.get_param("b", result)
        np.testing.assert_allclose(result.numpy(), np.full(n, 50.0))  # 10.0 * 5.0


def test_save_load_multiple_kernels(test, device):
    """Capture multiple different kernels, round-trip via .wrp."""
    n = 128
    a = wp.array(np.ones(n, dtype=np.float32) * 2.0, device=device)
    b = wp.array(np.ones(n, dtype=np.float32) * 3.0, device=device)
    c = wp.zeros(n, dtype=float, device=device)
    d = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(add_kernel, dim=n, inputs=[a, b, c], device=device)
        wp.launch(scale_kernel, dim=n, inputs=[c, d, 10.0], device=device)

    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    # c = 2 + 3 = 5, d = 5 * 10 = 50
    np.testing.assert_allclose(d.numpy(), np.full(n, 50.0))

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test_multi")
        wp.capture_save(capture.graph, path, outputs={"d": d})

        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        wp.synchronize_device(device)

        result = wp.zeros(n, dtype=float, device=device)
        loaded.get_param("d", result)
        np.testing.assert_allclose(result.numpy(), np.full(n, 50.0))


class _SecondaryCudaDevice:
    """A second CUDA context on the same GPU, mapped as a distinct Warp device."""

    def __init__(self, device):
        core = wp_context.runtime.core
        self.context = core.wp_cuda_context_create(device.ordinal)
        if not self.context:
            raise RuntimeError(f"Failed to create a CUDA context on {device}")
        # creating a context pushes it; setting the previous one instead would leave an extra stack entry
        core.wp_cuda_context_pop_current()
        # a context left alive by a failed test keeps its alias mapped until it is unmapped here
        self.alias = f"{device.alias}_apic_other_device_{next(_secondary_cuda_device_ids)}"
        self.device = wp.map_cuda_device(self.alias, self.context)

    def close(self):
        wp.synchronize()
        wp.unmap_cuda_device(self.alias)
        # release the device's default stream while its context is still alive
        self.device = None
        gc.collect()
        wp_context.runtime.core.wp_cuda_context_destroy(self.context)

    def abandon(self):
        """Unmap the device but keep its context alive, for resources a failed test left behind."""
        wp.unmap_cuda_device(self.alias)
        self.device = None


_secondary_cuda_device_ids = itertools.count()


def _run_on_secondary_cuda_device(device, body):
    """Call ``body(device, other_device)``, with a second CUDA context on ``device``'s GPU as ``other_device``.

    The second context stands in for another GPU, so tests of cross-device behavior run on a
    single GPU. ``body`` must release its arrays before returning, since the context is
    destroyed afterwards.

    Returns:
        What ``body`` returns.
    """
    secondary = _SecondaryCudaDevice(device)
    try:
        result = body(device, secondary.device)
    except BaseException:
        # a failed body can leave arrays and graph resources that are freed later, so
        # destroying the context under them would corrupt the process
        secondary.abandon()
        raise
    secondary.close()
    return result


def _replay_saved_capture(graph, device, outputs):
    """Save ``graph`` with ``outputs``, load it on ``device``, and launch it once.

    A live CUDA graph replays what the driver captured, so only a loaded graph shows what
    APIC recorded.

    Returns:
        Each output's contents after the loaded replay, by name.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "graph")
        wp.capture_save(graph, path, outputs=outputs)
        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        wp.synchronize_device(device)

        results = {}
        for name, arr in outputs.items():
            result = wp.empty_like(arr)
            loaded.get_param(name, result)
            results[name] = result.numpy()
        return results


def _capture_memory_ops_beside_other_device(device, other_device):
    """Capture a fill on ``device`` while zeroing, filling, and copying arrays on ``other_device``.

    Returns the number of recorded operations, the array on ``device`` after a saved and loaded
    replay, and the arrays on ``other_device`` as the capture left them.
    """
    own = wp.zeros(4, dtype=float, device=device)
    zeroed = wp.ones(4, dtype=float, device=other_device)
    filled = wp.zeros(4, dtype=float, device=other_device)
    copied = wp.zeros(4, dtype=float, device=other_device)
    source = wp.full(4, 3.0, dtype=float, device=other_device)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        own.fill_(1.0)
        zeroed.zero_()
        filled.fill_(2.0)
        wp.copy(copied, source)

    others = (zeroed.numpy(), filled.numpy(), copied.numpy())
    replayed = _replay_saved_capture(capture.graph, device, {"own": own})
    return capture.graph._apic_capture.operation_count, replayed["own"], others


def test_apic_cuda_memory_ops_other_device_not_recorded(test, device):
    """Run memsets, fills, and copies on another CUDA device eagerly, without recording them.

    A second context on the same GPU stands in for another device."""
    operation_count, own, (zeroed, filled, copied) = _run_on_secondary_cuda_device(
        device, _capture_memory_ops_beside_other_device
    )

    test.assertEqual(operation_count, 1)
    np.testing.assert_array_equal(own, np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32))
    np.testing.assert_array_equal(zeroed, np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(filled, np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32))
    np.testing.assert_array_equal(copied, np.array([3.0, 3.0, 3.0, 3.0], dtype=np.float32))


def _capture_memory_ops_under_other_device(device, other_device):
    """Capture a memset, a fill, and a copy on ``device`` while ``other_device`` is current.

    Returns the number of recorded operations and the arrays on ``device`` after a saved and
    loaded replay, by name.
    """
    zeroed = wp.ones(4, dtype=float, device=device)
    filled = wp.zeros(4, dtype=float, device=device)
    copied = wp.zeros(4, dtype=float, device=device)
    source = wp.full(4, 3.0, dtype=float, device=device)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        with wp.ScopedDevice(other_device):
            zeroed.zero_()
            filled.fill_(2.0)
            wp.copy(copied, source)

    replayed = _replay_saved_capture(capture.graph, device, {"zeroed": zeroed, "filled": filled, "copied": copied})
    return capture.graph._apic_capture.operation_count, replayed


def test_apic_cuda_memory_ops_under_other_device_recorded(test, device):
    """Record memsets, fills, and copies on the capture's device while another device is current.

    A second context on the same GPU stands in for another device."""
    operation_count, replayed = _run_on_secondary_cuda_device(device, _capture_memory_ops_under_other_device)

    test.assertEqual(operation_count, 3)
    np.testing.assert_array_equal(replayed["zeroed"], np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(replayed["filled"], np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32))
    np.testing.assert_array_equal(replayed["copied"], np.array([3.0, 3.0, 3.0, 3.0], dtype=np.float32))


def test_save_load_generic_kernel_overloads(test, device):
    """Overloads of one generic kernel in the same module must each replay their own code."""
    a = wp.ones(4, dtype=wp.float32, device=device)
    b = wp.ones(4, dtype=wp.float64, device=device)
    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(generic_scale_f32, dim=4, inputs=[a, wp.float32(2.0)], device=device)
        wp.launch(generic_scale_f64, dim=4, inputs=[b, wp.float64(3.0)], device=device)

    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(a.numpy(), np.full(4, 2.0))
    np.testing.assert_array_equal(b.numpy(), np.full(4, 3.0))

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "generic_overloads")
        wp.capture_save(capture.graph, path, outputs={"a": a, "b": b})
        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        loaded.get_param("a", a)
        loaded.get_param("b", b)
        np.testing.assert_array_equal(a.numpy(), np.full(4, 4.0))
        np.testing.assert_array_equal(b.numpy(), np.full(4, 9.0))


def test_save_load_memcpy(test, device):
    """Capture wp.copy, round-trip via .wrp."""
    n = 64
    src = wp.array(np.arange(n, dtype=np.float32), device=device)
    dst = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.copy(dst, src)

    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    np.testing.assert_allclose(dst.numpy(), src.numpy())

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test_memcpy")
        wp.capture_save(capture.graph, path, outputs={"dst": dst})

        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        wp.synchronize_device(device)

        result = wp.zeros(n, dtype=float, device=device)
        loaded.get_param("dst", result)
        np.testing.assert_allclose(result.numpy(), np.arange(n, dtype=np.float32))


def test_save_load_memset(test, device):
    """Capture array.zero_(), round-trip via .wrp."""
    n = 64
    arr = wp.array(np.arange(n, dtype=np.float32), device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        arr.zero_()

    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    np.testing.assert_allclose(arr.numpy(), np.zeros(n))

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test_memset")
        wp.capture_save(capture.graph, path, outputs={"arr": arr})

        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        wp.synchronize_device(device)

        result = wp.array(np.ones(n, dtype=np.float32), device=device)
        loaded.get_param("arr", result)
        np.testing.assert_allclose(result.numpy(), np.zeros(n))


def test_capture_rejected_stride_tracks_nothing(test, device):
    """Leave the capture's memory regions unchanged when a call rejects an out-of-range stride."""
    marker = wp.zeros(1, dtype=wp.float32, device=device)
    scan_input = wp.zeros(2, dtype=wp.float32, device=device)
    backing = wp.zeros(8, dtype=wp.float32, device=device)
    # two elements whose byte stride doesn't fit in a signed 32-bit integer
    view = wp.array(ptr=backing.ptr, dtype=wp.float32, shape=(2,), strides=(2**32 + 4,), capacity=32, device=device)
    indices = wp.array([0, 1], dtype=wp.int32, device=device)
    indexed = wp.indexedarray(view, [indices])
    scratch_size = wp.utils.array_scan_temp_storage_size(2, wp.float32, device)
    scratch = wp.empty(max(scratch_size, 1), dtype=wp.uint8, device=device)

    # an empty reduction zeroes its output, whose column stride is rejected
    empty = wp.zeros((0, 2), dtype=wp.float32, device=device)
    out = wp.array(ptr=backing.ptr, dtype=wp.float32, shape=(1, 2), strides=(8, 2**32 + 4), capacity=32, device=device)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
        marker.fill_(1)
        apic = wp._src.context._get_apic_capture_for_device(device)
        regions = set(apic._regions)

        with test.assertRaises(ValueError):
            wp.utils.array_scan(scan_input, view, temp_storage=scratch)
        test.assertEqual(set(apic._regions), regions)

        with test.assertRaises(ValueError):
            view.fill_(3)
        test.assertEqual(set(apic._regions), regions)

        with test.assertRaises(ValueError):
            indexed.fill_(3)
        test.assertEqual(set(apic._regions), regions)

        with test.assertRaises(ValueError):
            view.zero_()
        test.assertEqual(set(apic._regions), regions)

        with test.assertRaises(ValueError):
            wp.utils.array_sum(empty, out=out, axis=0)
        test.assertEqual(set(apic._regions), regions)

        with test.assertRaises(ValueError):
            wp.utils.array_inner(empty, empty, out=out, axis=0)
        test.assertEqual(set(apic._regions), regions)


def test_array_slicing(test, device):
    """Verify that array slices sharing a base allocation map to the same region."""
    n = 1024
    base_arr = wp.array(np.arange(n, dtype=np.float32), device=device)
    slice1 = base_arr[0:512]
    slice2 = base_arr[512:1024]

    apic = APICapture(device, wp._src.context.runtime, apic_savable=False)

    region_id_base, offset_base = apic.track_array(base_arr)
    region_id_1, offset_1 = apic.track_array(slice1)
    region_id_2, offset_2 = apic.track_array(slice2)

    # All should map to the same region
    test.assertEqual(region_id_base, region_id_1)
    test.assertEqual(region_id_base, region_id_2)
    test.assertEqual(set(apic._regions), {("warp", id(base_arr))})

    # Offsets
    test.assertEqual(offset_base, 0)
    test.assertEqual(offset_1, 0)
    test.assertEqual(offset_2, 512 * 4)  # 512 * sizeof(float)

    apic.destroy()


def test_complex_pipeline(test, device):
    """Round-trip a multistage kernel and memory-copy pipeline."""
    n = 128
    a = wp.array(np.ones(n, dtype=np.float32) * 2.0, device=device)
    b = wp.array(np.ones(n, dtype=np.float32) * 3.0, device=device)
    c = wp.zeros(n, dtype=float, device=device)
    d = wp.zeros(n, dtype=float, device=device)
    e = wp.zeros(n, dtype=float, device=device)
    f = wp.zeros(n, dtype=float, device=device)
    g = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(add_kernel, dim=n, inputs=[a, b, c], device=device)  # c = 5
        wp.copy(d, c)  # d = 5
        wp.launch(scale_kernel, dim=n, inputs=[d, e, 2.0], device=device)  # e = 10
        wp.copy(f, e)  # f = 10
        wp.launch(add_kernel, dim=n, inputs=[f, c, g], device=device)  # g = 15

    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    np.testing.assert_allclose(g.numpy(), np.full(n, 15.0))

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "complex_pipeline")
        wp.capture_save(capture.graph, path, inputs={"a": a, "b": b}, outputs={"g": g})

        loaded = wp.capture_load(path, device=device)

        new_a = wp.array(np.full(n, 10.0, dtype=np.float32), device=device)
        new_b = wp.array(np.full(n, 5.0, dtype=np.float32), device=device)
        loaded.set_param("a", new_a)
        loaded.set_param("b", new_b)

        wp.capture_launch(loaded)
        wp.synchronize_device(device)

        result = wp.zeros(n, dtype=float, device=device)
        loaded.get_param("g", result)
        # c=15, e=30, g=30+15=45
        np.testing.assert_allclose(result.numpy(), np.full(n, 45.0))


def test_internal_allocation(test, device):
    """Test array allocated inside capture scope, used by subsequent ops."""
    n = 128
    input_data = wp.array(np.arange(n, dtype=np.float32) + 1.0, device=device)
    output_data = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        tmp = wp.zeros(n, dtype=float, device=device)
        wp.launch(scale_kernel, dim=n, inputs=[input_data, tmp, 2.0], device=device)
        wp.launch(add_kernel, dim=n, inputs=[tmp, input_data, output_data], device=device)

    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    # tmp = input*2, output = tmp + input = input*3
    expected = (np.arange(n, dtype=np.float32) + 1.0) * 3.0
    np.testing.assert_allclose(output_data.numpy(), expected)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "alloc_graph")
        wp.capture_save(capture.graph, path, inputs={"input": input_data}, outputs={"output": output_data})

        loaded = wp.capture_load(path, device=device)
        new_input = wp.array(np.full(n, 10.0, dtype=np.float32), device=device)
        loaded.set_param("input", new_input)

        wp.capture_launch(loaded)
        wp.synchronize_device(device)

        result = wp.zeros(n, dtype=float, device=device)
        loaded.get_param("output", result)
        # tmp = 10*2=20, output = 20+10=30
        np.testing.assert_allclose(result.numpy(), np.full(n, 30.0))


def test_multiple_internal_allocations(test, device):
    """Test multiple temporary arrays allocated inside capture scope."""
    n = 64
    input_data = wp.array(np.full(n, 2.0, dtype=np.float32), device=device)
    output_data = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        t1 = wp.zeros(n, dtype=float, device=device)
        t2 = wp.zeros(n, dtype=float, device=device)
        t3 = wp.zeros(n, dtype=float, device=device)

        wp.launch(scale_kernel, dim=n, inputs=[input_data, t1, 2.0], device=device)  # t1 = 4
        wp.launch(scale_kernel, dim=n, inputs=[t1, t2, 3.0], device=device)  # t2 = 12
        wp.launch(add_kernel, dim=n, inputs=[t1, t2, t3], device=device)  # t3 = 16
        wp.launch(add_kernel, dim=n, inputs=[t3, input_data, output_data], device=device)  # out = 18

    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    np.testing.assert_allclose(output_data.numpy(), np.full(n, 18.0))

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "multi_alloc")
        wp.capture_save(capture.graph, path, inputs={"input": input_data}, outputs={"output": output_data})

        loaded = wp.capture_load(path, device=device)
        new_input = wp.array(np.full(n, 5.0, dtype=np.float32), device=device)
        loaded.set_param("input", new_input)

        wp.capture_launch(loaded)
        wp.synchronize_device(device)

        result = wp.zeros(n, dtype=float, device=device)
        loaded.get_param("output", result)
        # t1=10, t2=30, t3=40, output=45
        np.testing.assert_allclose(result.numpy(), np.full(n, 45.0))


def test_apic_alloc_grow_during_capture(test, device):
    """Verify that a NEW array allocated inside capture stays valid across multiple replays.

    Mirrors the Newton SolverVBD pattern of growing a buffer during capture: the temporary is
    allocated while recording, and the captured graph must re-resolve its region against the
    retained allocation on every replay (not just the first). Gated on graph-capture allocation
    capability because in-capture allocation on CUDA requires ``cudaMallocAsync``; CPU allocates
    during capture regardless.
    """
    n = 256
    input_data = wp.array(np.arange(n, dtype=np.float32) + 1.0, device=device)
    output_data = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        # Fresh allocation made *during* capture (the buffer-grow analog).
        tmp = wp.empty(n, dtype=float, device=device)
        wp.launch(scale_kernel, dim=n, inputs=[input_data, tmp, 2.0], device=device)  # tmp = input*2
        wp.launch(add_kernel, dim=n, inputs=[tmp, input_data, output_data], device=device)  # out = input*3

    expected = (np.arange(n, dtype=np.float32) + 1.0) * 3.0

    # Replay twice, clobbering the output in between, to prove the captured temporary's region is
    # re-resolved against the still-live allocation on each launch, not just the first.
    for _ in range(2):
        output_data.zero_()
        wp.capture_launch(capture.graph)
        wp.synchronize_device(device)
        np.testing.assert_allclose(output_data.numpy(), expected)


def test_cpu_graph_alloc_not_leaked_on_relaunch(test, device):
    """Verify that in-graph allocations on CPU must not accumulate across relaunches.

    CPU APIC allocates a graph's in-capture buffers once (at capture time) and reuses them
    on every replay -- APIC_OP_ALLOC is a no-op during replay and the backing array is
    retained for the graph's lifetime -- so relaunching must perform no further host
    allocations. (CUDA achieves the analogous no-leak guarantee via its stream-ordered graph
    mempool; see test_cuda_graph_alloc_retained_release.) This guards against a regression
    that re-allocates, and leaks, on every launch. The allocation tracker counts host
    allocations, so the count must not grow across the relaunch loop.
    """
    core = wp_context.runtime.core
    n = 1024
    input_data = wp.array(np.arange(n, dtype=np.float32) + 1.0, device=device)
    output_data = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        # Allocation made *inside* the capture; replay must reuse it, not re-allocate.
        tmp = wp.empty(n, dtype=float, device=device)
        wp.launch(scale_kernel, dim=n, inputs=[input_data, tmp, 2.0], device=device)  # tmp = input*2
        wp.launch(add_kernel, dim=n, inputs=[tmp, input_data, output_data], device=device)  # out = input*3

    expected = (np.arange(n, dtype=np.float32) + 1.0) * 3.0

    # Warm-up launch establishes steady state and checks correctness.
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    np.testing.assert_allclose(output_data.numpy(), expected)

    # Count host allocations performed across many relaunches; reuse means this stays at zero,
    # whereas a per-launch re-allocation would scale with the relaunch count.
    was_enabled = bool(core.wp_alloc_tracker_is_enabled())
    core.wp_alloc_tracker_enable(1)
    try:
        before = core.wp_alloc_tracker_get_total_alloc_count()
        n_relaunch = 50
        for _ in range(n_relaunch):
            wp.capture_launch(capture.graph)
        wp.synchronize_device(device)
        allocations = core.wp_alloc_tracker_get_total_alloc_count() - before
    finally:
        if not was_enabled:
            core.wp_alloc_tracker_enable(0)

    test.assertEqual(
        allocations,
        0,
        f"CPU graph relaunch performed {allocations} host allocation(s) over {n_relaunch} relaunches; "
        "in-capture allocations should be reused, not re-allocated per launch",
    )

    # Still correct after the relaunch loop (reused buffers were not corrupted).
    output_data.zero_()
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    np.testing.assert_allclose(output_data.numpy(), expected)


def test_graph_execution_unchanged(test, device):
    """Verify that normal graph execution still works with apic=True."""
    n = 1024
    input_data = wp.array(np.arange(n, dtype=np.float32), device=device)
    output_data = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=n, inputs=[input_data, output_data, 0.5], device=device)

    for _ in range(3):
        wp.capture_launch(capture.graph)

    wp.synchronize_device(device)
    expected = np.arange(n, dtype=np.float32) * 0.5
    np.testing.assert_allclose(output_data.numpy(), expected)


def test_save_load_with_param_update(test, device):
    """Round-trip parameter updates across multiple kernels."""
    n = 128
    a = wp.array(np.full(n, 2.0, dtype=np.float32), device=device)
    b = wp.array(np.full(n, 3.0, dtype=np.float32), device=device)
    c = wp.zeros(n, dtype=float, device=device)
    d = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(add_kernel, dim=n, inputs=[a, b, c], device=device)
        wp.launch(scale_kernel, dim=n, inputs=[c, d, 2.0], device=device)

    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "param_update_multi")
        wp.capture_save(capture.graph, path, inputs={"a": a, "b": b}, outputs={"c": c, "d": d})

        loaded = wp.capture_load(path, device=device)
        new_a = wp.array(np.full(n, 5.0, dtype=np.float32), device=device)
        new_b = wp.array(np.full(n, 7.0, dtype=np.float32), device=device)
        loaded.set_param("a", new_a)
        loaded.set_param("b", new_b)

        wp.capture_launch(loaded)
        wp.synchronize_device(device)

        result_c = wp.zeros(n, dtype=float, device=device)
        result_d = wp.zeros(n, dtype=float, device=device)
        loaded.get_param("c", result_c)
        loaded.get_param("d", result_d)

        # c = 5+7 = 12, d = 12*2 = 24
        np.testing.assert_allclose(result_c.numpy(), np.full(n, 12.0))
        np.testing.assert_allclose(result_d.numpy(), np.full(n, 24.0))


def test_save_load_memcpy_and_kernel(test, device):
    """Round-trip with memcpy + kernel pipeline."""
    n = 256
    src = wp.array(np.arange(n, dtype=np.float32) + 1.0, device=device)
    tmp = wp.zeros(n, dtype=float, device=device)
    dst = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.copy(tmp, src)
        wp.launch(scale_kernel, dim=n, inputs=[tmp, dst, 2.0], device=device)

    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    expected = (np.arange(n, dtype=np.float32) + 1.0) * 2.0
    np.testing.assert_allclose(dst.numpy(), expected)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "memcpy_kernel")
        wp.capture_save(capture.graph, path, inputs={"src": src}, outputs={"dst": dst})

        loaded = wp.capture_load(path, device=device)
        new_src = wp.array(np.full(n, 10.0, dtype=np.float32), device=device)
        loaded.set_param("src", new_src)

        wp.capture_launch(loaded)
        wp.synchronize_device(device)

        result = wp.zeros(n, dtype=float, device=device)
        loaded.get_param("dst", result)
        np.testing.assert_allclose(result.numpy(), np.full(n, 20.0))


def test_cpu_graph_replay_after_array_refs_released(test, device):
    """Verify that CPU APIC replay must retain owned arrays used during capture."""
    n = 32
    sentinel = -100.0
    src_values = np.arange(n, dtype=np.float32) + 1.0

    expected_base = np.full(n + 4, sentinel, dtype=np.float32)
    expected_base[2 : 2 + n] = src_values * 2.0

    def record_graph():
        src = wp.array(src_values, dtype=float, device=device)
        tmp = wp.zeros(n, dtype=float, device=device)
        dst_base = wp.full(n + 4, value=sentinel, dtype=float, device=device)
        dst_view = dst_base[2 : 2 + n]
        refs = {
            "src": weakref.ref(src),
            "tmp": weakref.ref(tmp),
            "dst_base": weakref.ref(dst_base),
        }

        wp.load_module(device=device)
        with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
            wp.copy(tmp, src)
            wp.launch(scale_kernel, dim=n, inputs=[tmp, dst_view, 2.0], device=device)

        return capture.graph, refs

    graph, refs = record_graph()
    gc.collect()

    for name in ("src", "tmp", "dst_base"):
        test.assertIsNotNone(refs[name](), f"{name} was not retained by the captured graph")

    tmp = refs["tmp"]()
    dst_base = refs["dst_base"]()
    tmp.fill_(sentinel)
    dst_base.fill_(sentinel)
    del tmp, dst_base
    gc.collect()

    wp.capture_launch(graph)

    np.testing.assert_allclose(refs["tmp"]().numpy(), src_values)
    np.testing.assert_allclose(refs["dst_base"]().numpy(), expected_base)


def test_save_load_fill(test, device):
    """Capture array.fill_(), round-trip via .wrp."""
    n = 64
    arr = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        arr.fill_(42.0)

    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    np.testing.assert_allclose(arr.numpy(), np.full(n, 42.0))

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test_fill")
        wp.capture_save(capture.graph, path, outputs={"arr": arr})

        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        wp.synchronize_device(device)

        result = wp.zeros(n, dtype=float, device=device)
        loaded.get_param("arr", result)
        np.testing.assert_allclose(result.numpy(), np.full(n, 42.0))


def test_save_load_strided_and_indexed_fill(test, device):
    """Round-trip strided and indexed fills via .wrp, with new indices set after loading.

    The indexed fill runs second and overlaps the strided one, so the loaded graph must keep
    their order."""
    base = wp.zeros((3, 4), dtype=float, device=device)
    indices = wp.array([1, 4], dtype=wp.int32, device=device)
    indexed = wp.indexedarray(base.flatten(), [indices])

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        base[:, 1].fill_(7.0)
        indexed.fill_(9.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test_strided_indexed_fill")
        wp.capture_save(capture.graph, path, inputs={"indices": indices}, outputs={"base": base})
        loaded = wp.capture_load(path, device=device)

    # Flat index 5 is (1, 1), inside the strided column; flat index 11 is (2, 3).
    loaded.set_param("indices", wp.array([5, 11], dtype=wp.int32, device=device))
    loaded.set_param("base", wp.full((3, 4), -1.0, dtype=float, device=device))
    wp.capture_launch(loaded)

    result = wp.zeros((3, 4), dtype=float, device=device)
    loaded.get_param("base", result)
    expected = np.full((3, 4), -1.0, dtype=np.float32)
    expected[:, 1] = 7.0
    expected[1, 1] = 9.0
    expected[2, 3] = 9.0
    np.testing.assert_array_equal(result.numpy(), expected)


def test_save_load_alloc_only(test, device):
    """Round-trip a captured allocation and memory copy without kernel launches."""
    n = 64
    src = wp.array(np.arange(n, dtype=np.float32) + 1.0, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        # Allocate inside capture and copy data into it
        dst = wp.zeros(n, dtype=float, device=device)
        wp.copy(dst, src)

    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test_alloc_only")
        wp.capture_save(capture.graph, path, inputs={"src": src}, outputs={"dst": dst})

        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        wp.synchronize_device(device)

        result = wp.zeros(n, dtype=float, device=device)
        loaded.get_param("dst", result)
        np.testing.assert_allclose(result.numpy(), np.arange(n, dtype=np.float32) + 1.0)


@wp.kernel
def touch_first_if_nonempty_kernel(empty_buf: wp.array[float], out: wp.array[float]):
    i = wp.tid()
    # Only touch empty_buf if its shape is non-zero — but the array is still
    # passed as a kernel argument, so APIC must record it without crashing.
    if empty_buf.shape[0] > 0:
        out[i] = empty_buf[0]
    else:
        out[i] = 7.0


@wp.struct
class _MiniHeightfieldData:
    data_offset: wp.int32
    nrow: wp.int32
    ncol: wp.int32
    hx: wp.float32
    hy: wp.float32
    min_z: wp.float32
    max_z: wp.float32


@wp.kernel
def two_d_strided_kernel(
    a: wp.array[int],
    b: wp.array[wp.transform],
    c: wp.array[wp.uint64],
    d: wp.array[float],
    e: wp.array[wp.vec4],
    f: wp.array[float],
    g: wp.array[int],
    h: wp.array[_MiniHeightfieldData],  # struct-array, possibly empty (mirrors heightfield_data)
    i: wp.array[wp.vec2i],
    j: wp.array[int],
    n_threads: int,
    out_pairs: wp.array[wp.vec3i],
    out_count: wp.array[int],
):
    tid, jj = wp.tid()
    cnt = j[0]
    for ii in range(tid, cnt, n_threads):
        if ii < cnt and jj == 0:
            wp.atomic_add(out_count, 0, 1)


def test_capture_2d_launch_minimal(test, device):
    """Capture a two-dimensional launch with many parameters.

    Minimal repro of basic_conveyor's narrow_phase_find_mesh_triangle_overlaps_kernel
    crash: 2D launch with 13 params (10 arrays + 1 scalar + 2 arrays), one of
    them potentially empty."""
    n = 23
    a = wp.zeros(n, dtype=int, device=device)
    b = wp.zeros(n, dtype=wp.transform, device=device)
    c = wp.zeros(n, dtype=wp.uint64, device=device)
    d = wp.zeros(n, dtype=float, device=device)
    e = wp.zeros(n, dtype=wp.vec4, device=device)
    f = wp.zeros(n, dtype=float, device=device)
    g = wp.zeros(n, dtype=int, device=device)
    h = wp.zeros(0, dtype=_MiniHeightfieldData, device=device)  # empty struct-array
    i = wp.zeros(8, dtype=wp.vec2i, device=device)
    j = wp.zeros(1, dtype=int, device=device)
    out_pairs = wp.zeros(64, dtype=wp.vec3i, device=device)
    out_count = wp.zeros(1, dtype=int, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(
            two_d_strided_kernel,
            dim=[256, 128],
            inputs=[a, b, c, d, e, f, g, h, i, j, 256],
            outputs=[out_pairs, out_count],
            device=device,
        )

    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    # No assertion on result — we just want to confirm replay doesn't crash.


@wp.kernel
def _tile_using_kernel(out: wp.array[float]):
    # Touch wp.tile_zeros to make the kernel use tile shared storage; on CPU
    # this allocates a 256 KB tile_shared_storage_t on the kernel's stack frame.
    # If the APIC replay path also stack-allocates anything sizeable before
    # calling here, the combined frame can blow Windows' 1 MB thread stack
    # (regression: basic_conveyor on CPU APIC capture).
    t = wp.tile_zeros(shape=64, dtype=float)
    out[wp.tid()] = t[0]


def test_capture_replay_with_tile_kernel_no_stack_overflow(test, device):
    """Replay a tile kernel without overflowing the host stack.

    Regression: a kernel that uses tile primitives allocates ~256 KB on
    the stack via tile_shared_storage_t. The APIC replay path used to keep
    sibling stack arrays (fwd_stack[512], adj_stack[512]) alongside the
    deep replay-call stack frame, which combined with the 256 KB the kernel
    itself takes was enough to blow the 1 MB Windows main-thread stack —
    Newton's basic_conveyor / basic_plotting / IK examples all hit this."""
    n = 32
    block_dim = 64
    out = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    if device.is_cuda:
        wp.load_module(module=_tile_using_kernel.module, device=device, block_dim=block_dim)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch_tiled(_tile_using_kernel, dim=n, inputs=[out], block_dim=block_dim, device=device)

    # Multiple launches verify there's no slow leak / cumulative stack use.
    for _ in range(3):
        wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    np.testing.assert_allclose(out.numpy(), np.zeros(n, dtype=np.float32))


def test_save_load_tiled_nondefault_block_dim(test, device):
    """Verify that APIC save must copy the binary for the captured block_dim variant."""
    n = 32
    block_dim = 64
    out = wp.zeros(n, dtype=float, device=device)

    # Compile the default variant first so capture_save would have a plausible
    # but wrong binary to copy if it ignored the captured module executable's
    # block_dim.
    wp.load_module(device=device)
    wp.load_module(module=_tile_using_kernel.module, device=device, block_dim=block_dim)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch_tiled(_tile_using_kernel, dim=n, inputs=[out], block_dim=block_dim, device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "tiled_block_dim")
        wp.capture_save(capture.graph, path, outputs={"out": out})

        module_infos = list(capture.graph._apic_capture.collected_modules.values())
        test.assertEqual(len(module_infos), 1)
        module_info = module_infos[0]
        test.assertIn(module_info["module_hash"][:7], module_info["binary_filename"])
        test.assertTrue(os.path.exists(os.path.join(path + "_modules", module_info["binary_filename"])))

        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        wp.synchronize_device(device)

        result = wp.zeros(n, dtype=float, device=device)
        loaded.get_param("out", result)
        np.testing.assert_allclose(result.numpy(), np.zeros(n, dtype=np.float32))


@wp.kernel
def _vec3_after_int_kernel(
    pre: int,
    v: wp.vec3,  # 12 bytes, alignof(float)=4 — kernel struct lays this at offset 4 after `pre`
    post_int: int,
    post_float: float,
    arr_in: wp.array[int],
    arr_out: wp.array[float],
):
    i = wp.tid()
    arr_out[i] = float(arr_in[i] + pre + post_int) + v[0] + v[1] + v[2] + post_float


def test_capture_replay_vec3_scalar_alignment(test, device):
    """Preserve scalar-parameter alignment after a ``vec3`` parameter.

    Regression: a vec3 param (size=12) appearing in the middle of a kernel
    signature has alignof=4 in C++, but the replay packer used a size-based
    heuristic (>= 8 → align 8) that introduced 4 bytes of phantom padding.
    Every subsequent param shifted, so array data pointers were read from
    the wrong offset and the kernel either AV'd or wrote garbage. Newton's
    _pos_residuals (used by the IK examples) is the canonical case."""
    n = 4
    arr_in = wp.array(np.arange(n, dtype=np.int32), device=device)
    arr_out = wp.zeros(n, dtype=float, device=device)
    v = wp.vec3(1.0, 2.0, 3.0)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(_vec3_after_int_kernel, dim=n, inputs=[10, v, 100, 0.5, arr_in, arr_out], device=device)

    # arr_out was zeroed before capture. On CPU the APIC capture only records
    # (replay is the sole writer); on CUDA the capture also executes live. The
    # kernel is idempotent, so replaying the captured graph yields the expected
    # pattern on either device.
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)

    expected = np.arange(n, dtype=np.float32) + 10.0 + 100.0 + 1.0 + 2.0 + 3.0 + 0.5
    np.testing.assert_allclose(arr_out.numpy(), expected)


# bfloat16 has no named composite types.
_vec3bf16 = wp.types.vector(3, wp.bfloat16)
_mat22bf16 = wp.types.matrix((2, 2), wp.bfloat16)
_quatbf16 = wp.types.quaternion(wp.bfloat16)
_transformbf16 = wp.types.transformation(wp.bfloat16)


@wp.kernel
def _float16_composite_params_kernel(
    v: wp.vec3h, m: wp.mat22h, q: wp.quath, t: wp.transformh, x: wp.array[float], out: wp.array[float]
):
    out[0] = x[0] * float(v[0])
    out[1] = x[1] * float(v[1])
    out[2] = x[2] * float(v[2])
    out[3] = x[3] * float(m[0, 0])
    out[4] = x[4] * float(m[0, 1])
    out[5] = x[5] * float(m[1, 0])
    out[6] = x[6] * float(m[1, 1])
    out[7] = x[7] * float(q[0])
    out[8] = x[8] * float(q[1])
    out[9] = x[9] * float(q[2])
    out[10] = x[10] * float(q[3])
    out[11] = x[11] * float(t[0])
    out[12] = x[12] * float(t[1])
    out[13] = x[13] * float(t[2])
    out[14] = x[14] * float(t[3])
    out[15] = x[15] * float(t[4])
    out[16] = x[16] * float(t[5])
    out[17] = x[17] * float(t[6])


@wp.kernel
def _bfloat16_composite_params_kernel(
    v: _vec3bf16, m: _mat22bf16, q: _quatbf16, t: _transformbf16, x: wp.array[float], out: wp.array[float]
):
    out[0] = x[0] * float(v[0])
    out[1] = x[1] * float(v[1])
    out[2] = x[2] * float(v[2])
    out[3] = x[3] * float(m[0, 0])
    out[4] = x[4] * float(m[0, 1])
    out[5] = x[5] * float(m[1, 0])
    out[6] = x[6] * float(m[1, 1])
    out[7] = x[7] * float(q[0])
    out[8] = x[8] * float(q[1])
    out[9] = x[9] * float(q[2])
    out[10] = x[10] * float(q[3])
    out[11] = x[11] * float(t[0])
    out[12] = x[12] * float(t[1])
    out[13] = x[13] * float(t[2])
    out[14] = x[14] * float(t[3])
    out[15] = x[15] * float(t[4])
    out[16] = x[16] * float(t[5])
    out[17] = x[17] * float(t[6])


def _assert_half_composite_params_replay(test, device, kernel, vec3_type, mat22_type, quat_type, transform_type):
    """Replay forward and adjoint launches that take half-precision vectors, matrices, quaternions, and transforms.

    Each component holds a distinct value that both float16 and bfloat16 represent exactly, so
    any lost, reordered, or reinterpreted byte of a recorded value changes an output.
    """
    v = vec3_type(0.5, -1.0, 1.5)
    m = mat22_type(2.0, -2.5, 3.0, -3.5)
    q = quat_type(4.0, -4.5, 5.0, -5.5)
    t = transform_type(6.0, -6.5, 7.0, -7.5, 8.0, -8.5, 9.0)
    components = np.array(
        (0.5, -1.0, 1.5, 2.0, -2.5, 3.0, -3.5, 4.0, -4.5, 5.0, -5.5, 6.0, -6.5, 7.0, -7.5, 8.0, -8.5, 9.0),
        dtype=np.float32,
    )
    x = wp.full(18, 2.0, dtype=float, device=device)
    out = wp.zeros(18, dtype=float, device=device)
    x_grad = wp.zeros(18, dtype=float, device=device)
    out_grad = wp.full(18, 3.0, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as forward:
        wp.launch(kernel, dim=1, inputs=[v, m, q, t, x], outputs=[out], device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as backward:
        wp.launch(
            kernel,
            dim=1,
            inputs=[v, m, q, t, x],
            outputs=[out],
            adj_inputs=[vec3_type(), mat22_type(), quat_type(), transform_type(), x_grad],
            adj_outputs=[out_grad],
            adjoint=True,
            device=device,
        )

    wp.capture_launch(forward.graph)
    np.testing.assert_array_equal(out.numpy(), 2.0 * components)

    wp.capture_launch(backward.graph)
    np.testing.assert_array_equal(x_grad.numpy(), 3.0 * components)


def test_capture_replay_float16_composite_params(test, device):
    """Replay float16 vector, matrix, quaternion, and transform launch parameters."""
    _assert_half_composite_params_replay(
        test, device, _float16_composite_params_kernel, wp.vec3h, wp.mat22h, wp.quath, wp.transformh
    )


def test_capture_replay_bfloat16_composite_params(test, device):
    """Replay bfloat16 vector, matrix, quaternion, and transform launch parameters.

    Regression: on Python 3.12 and later, these types refuse to export a buffer, and
    capture copied each recorded value through one, so capture raised ``BufferError``.
    """
    _assert_half_composite_params_replay(
        test, device, _bfloat16_composite_params_kernel, _vec3bf16, _mat22bf16, _quatbf16, _transformbf16
    )


def test_capture_with_empty_array_input(test, device):
    """Capture a kernel with an empty array input.

    An empty array (shape=(0,), arr.ptr is None) used as a kernel input
    must not crash APIC capture in _find_base / track_array. This is the
    pattern Newton's narrow_phase hits with unused contact buffers."""
    n_out = 64
    out = wp.zeros(n_out, dtype=float, device=device)
    empty = wp.zeros(0, dtype=float, device=device)

    # Sanity: zero-length arrays carry arr.ptr == None (not 0)
    test.assertTrue(empty.ptr is None, f"expected None, got {empty.ptr!r}")

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(touch_first_if_nonempty_kernel, dim=n_out, inputs=[empty, out], device=device)

    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    np.testing.assert_allclose(out.numpy(), np.full(n_out, 7.0, dtype=np.float32))


@wp.struct
class BigStruct96:
    """A 96-byte struct (24 wp.float32 fields, exceeds the 64-byte inline cap)."""

    f00: wp.float32
    f01: wp.float32
    f02: wp.float32
    f03: wp.float32
    f04: wp.float32
    f05: wp.float32
    f06: wp.float32
    f07: wp.float32
    f08: wp.float32
    f09: wp.float32
    f10: wp.float32
    f11: wp.float32
    f12: wp.float32
    f13: wp.float32
    f14: wp.float32
    f15: wp.float32
    f16: wp.float32
    f17: wp.float32
    f18: wp.float32
    f19: wp.float32
    f20: wp.float32
    f21: wp.float32
    f22: wp.float32
    f23: wp.float32


@wp.kernel
def big_struct_sum_kernel(s: BigStruct96, out: wp.array[float]):
    i = wp.tid()
    total = (
        s.f00
        + s.f01
        + s.f02
        + s.f03
        + s.f04
        + s.f05
        + s.f06
        + s.f07
        + s.f08
        + s.f09
        + s.f10
        + s.f11
        + s.f12
        + s.f13
        + s.f14
        + s.f15
        + s.f16
        + s.f17
        + s.f18
        + s.f19
        + s.f20
        + s.f21
        + s.f22
        + s.f23
    )
    out[i] = total


def test_capture_with_large_scalar_param(test, device):
    """Capture and replay a large by-value struct parameter.

    A by-value struct param > 64 B (e.g. Newton's contact-writer struct)
    must capture and replay correctly via the per-launch scalar pool, both
    for in-memory replay and after a .wrp round-trip."""
    n = 8
    out = wp.zeros(n, dtype=float, device=device)

    s = BigStruct96()
    for i in range(24):
        setattr(s, f"f{i:02d}", float(i))
    expected = np.full(n, float(sum(range(24))), dtype=np.float32)  # 0+1+...+23 = 276

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(big_struct_sum_kernel, dim=n, inputs=[s, out], device=device)

    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    np.testing.assert_allclose(out.numpy(), expected)

    # Round-trip through .wrp so the serializer/loader path is exercised
    # against the value-blob layout produced for a >64-byte scalar.
    out.zero_()
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "large_scalar")
        wp.capture_save(capture.graph, path, outputs={"out": out})
        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        wp.synchronize_device(device)
        result = wp.zeros(n, dtype=float, device=device)
        loaded.get_param("out", result)
        np.testing.assert_allclose(result.numpy(), expected)


@wp.kernel
def square_loss_kernel(x: wp.array[float], loss: wp.array[float]):
    i = wp.tid()
    wp.atomic_add(loss, 0, x[i] * x[i])


@wp.kernel
def assign_kernel(x: wp.array[float], y: wp.array[float]):
    i = wp.tid()
    y[i] = x[i]


def test_capture_backward_consumes_y_grad(test, device):
    """Consume seeded output gradients during adjoint replay.

    The adjoint replay path must consume an output array's seeded grad the
    same way live ``Tape.backward()`` does. Regression for the case where
    ``apic_pack_args_buf`` hardcoded ``arr->grad = 0`` and silently dropped
    the array's grad pointer and flags."""
    n = 4
    x = wp.array(np.arange(n, dtype=np.float32), device=device, requires_grad=True)
    y = wp.zeros(n, dtype=float, device=device, requires_grad=True)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        tape = wp.Tape()
        with tape:
            wp.launch(assign_kernel, dim=n, inputs=[x, y], device=device)
        tape.backward(grads={y: wp.ones(n, dtype=float, device=device)})

    # Seed the consumed-output's grad and replay. Live semantics: assign_kernel
    # backward reads y.grad, accumulates into x.grad, then zeros y.grad. APIC
    # replay must produce the same effect.
    x.grad.zero_()
    y.grad.fill_(1.0)
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)

    np.testing.assert_allclose(x.grad.numpy(), np.ones(n, dtype=np.float32))
    np.testing.assert_allclose(y.grad.numpy(), np.zeros(n, dtype=np.float32))


def test_capture_backward_retain_grad(test, device):
    """Preserve ``retain_grad`` through APIC capture and replay.

    ``retain_grad=True`` must survive APIC capture: the array's
    ARRAY_FLAG_RETAIN_GRAD bit needs to round-trip via array_flags so that
    adj_array_store's consume path is skipped at replay."""
    n = 4
    x = wp.array(np.arange(n, dtype=np.float32), device=device, requires_grad=True)
    y = wp.zeros(n, dtype=float, device=device, requires_grad=True)
    y.retain_grad = True

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        tape = wp.Tape()
        with tape:
            wp.launch(assign_kernel, dim=n, inputs=[x, y], device=device)
        tape.backward(grads={y: wp.ones(n, dtype=float, device=device)})

    x.grad.zero_()
    y.grad.fill_(1.0)
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)

    # With retain_grad=True, y.grad must NOT be consumed.
    np.testing.assert_allclose(x.grad.numpy(), np.ones(n, dtype=np.float32))
    np.testing.assert_allclose(y.grad.numpy(), np.ones(n, dtype=np.float32))


def test_capture_backward_kernel(test, device):
    """Record and replay backward kernel launches during APIC capture.

    Backward kernel launches must record cleanly during APIC capture and
    replay correctly. Drives the diffsim path Newton needs."""
    n = 8
    x = wp.array(np.arange(n, dtype=np.float32), device=device, requires_grad=True)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        tape = wp.Tape()
        with tape:
            wp.launch(square_loss_kernel, dim=n, inputs=[x, loss], device=device)
        tape.backward(loss)

    # Reset gradients and replay
    x.grad.zero_()
    loss.zero_()
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)

    # d/dx (sum x_i^2) = 2 x
    np.testing.assert_allclose(x.grad.numpy(), 2.0 * np.arange(n, dtype=np.float32), rtol=1e-5)
    np.testing.assert_allclose(loss.numpy(), [float(np.sum(np.arange(n) ** 2))], rtol=1e-5)


@wp.struct
class StructWithArrays:
    """Hold two Warp array fields by value.

    The launch-parameter walker must emit ``DATA_PTR`` or ``NULL`` relocations
    for each nested ``array_t.data`` and ``array_t.grad`` slot at the correct
    offsets within the struct blob.
    """

    pos: wp.array[wp.vec3]
    vel: wp.array[wp.vec3]
    radius: float


@wp.kernel
def step_particles_struct_kernel(p: StructWithArrays, dt: float):
    tid = wp.tid()
    p.pos[tid] = p.pos[tid] + p.vel[tid] * dt


def test_capture_struct_with_array(test, device):
    """Capture and replay struct parameters containing arrays.

    A @wp.struct containing wp.array fields must capture + replay correctly:
    each nested array_t.data field is patched via a per-blob relocation, so
    replay writes into the same memory the live launch would have written.
    """
    n = 4
    p = StructWithArrays()
    p.pos = wp.array(np.zeros((n, 3), dtype=np.float32), dtype=wp.vec3, device=device)
    p.vel = wp.array(np.ones((n, 3), dtype=np.float32), dtype=wp.vec3, device=device)
    p.radius = 0.5

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(step_particles_struct_kernel, dim=n, inputs=[p, 0.5], device=device)

    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)

    expected = np.full((n, 3), 0.5, dtype=np.float32)
    np.testing.assert_allclose(p.pos.numpy(), expected, rtol=1e-5)

    # Round-trip through .wrp: the value-blob for `p` carries the nested
    # array_t.data relocations for pos / vel; the loader must rebuild them
    # against the loaded-graph's region pointers.
    p.pos.zero_()
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "struct_with_array")
        wp.capture_save(capture.graph, path, outputs={"pos": p.pos})
        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        wp.synchronize_device(device)
        result = wp.zeros(n, dtype=wp.vec3, device=device)
        loaded.get_param("pos", result)
        np.testing.assert_allclose(result.numpy(), expected, rtol=1e-5)


@wp.kernel
def write_indexed_kernel(arr: wp.indexedarray[float], v: float):
    arr[wp.tid()] = v


def test_capture_indexedarray(test, device):
    """Capture and replay indexed-array launch parameters.

    wp.indexedarray as a launch parameter must capture + replay correctly:
    the value blob is the indexedarray_t descriptor; the walker emits relocs
    for the nested array_t.data, array_t.grad, and each indices[d] pointer.
    """
    base_values = np.arange(10, dtype=np.float32)
    base = wp.array(base_values, dtype=float, device=device)
    indices = wp.array([1, 3, 5, 7, 9], dtype=int, device=device)
    iarr = wp.indexedarray1d(base, [indices])

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(write_indexed_kernel, dim=iarr.size, inputs=[iarr, 42.0], device=device)

    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)

    expected = base_values.copy()
    expected[[1, 3, 5, 7, 9]] = 42.0
    np.testing.assert_allclose(base.numpy(), expected, rtol=1e-5)

    # Round-trip through .wrp: confirms the indexedarray_t value blob and
    # its three relocation kinds (data, grad/null, indices[d]) survive
    # serialization and reload.
    base.assign(base_values)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "indexedarray")
        wp.capture_save(capture.graph, path, outputs={"base": base})
        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        wp.synchronize_device(device)
        result = wp.zeros(len(base_values), dtype=float, device=device)
        loaded.get_param("base", result)
        np.testing.assert_allclose(result.numpy(), expected, rtol=1e-5)


@wp.kernel
def weighted_sample_sum_kernel(
    samples: wp.indexedarray[float],
    weights: wp.array[float],
    total: wp.array[float],
):
    i = wp.tid()
    wp.atomic_add(total, 0, samples[i] * weights[i])


def test_capture_indexedarray_adjoint_pack(test, device):
    """Pack indexed-array adjoints during APIC capture.

    Custom-adjoint launch with an ``wp.indexedarray`` argument must capture
    without raising. The forward arg type is ``indexedarray``, but Warp's
    backward ABI represents the corresponding adjoint as a plain ``wp.array``
    (the underlying gradient buffer). APIC must walk the adjoint value blob
    using the array layout, not the indexedarray layout, or it would try to
    read ``.data`` / ``.indices`` slots that aren't there.

    The test stops at capture-end. Replay of CPU backward for indexedarray is
    a separate, pre-existing Warp/codegen issue (reproduces against
    ``omniverse/main`` without any APIC involvement); that's tracked outside
    this gist.
    """
    base_values = np.linspace(1.0, 6.0, 6, dtype=np.float32)
    base = wp.array(base_values, dtype=float, device=device, requires_grad=True)
    weights = wp.array([0.25, 0.5, 1.0], dtype=float, device=device)
    sample_ids = wp.array([1, 3, 5], dtype=wp.int32, device=device)
    samples = wp.indexedarray1d(base, [sample_ids])
    total = wp.zeros(1, dtype=float, device=device, requires_grad=True)
    total.grad.fill_(1.0)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(
            weighted_sample_sum_kernel,
            dim=samples.size,
            inputs=[samples, weights],
            outputs=[total],
            adj_inputs=[base.grad, None],
            adj_outputs=[total.grad],
            adjoint=True,
            device=device,
        )

    # The bug was an AttributeError on .indices during adjoint pack — getting
    # here at all proves it's fixed. capture.graph should be valid even though
    # we don't replay it.
    test.assertIsNotNone(capture.graph)


@wp.kernel
def write_value_kernel(x: wp.array[float], value: float):
    x[wp.tid()] = value


@wp.kernel
def decrement_counter_kernel(c: wp.array[wp.int32]):
    c[0] = c[0] - 1


def test_capture_if_cpu(test, device):
    """Select the replayed CPU branch with ``APIC_OP_IF``."""
    if device.is_cuda and not wp.is_conditional_graph_supported():
        test.skipTest("CUDA conditional graph nodes require Toolkit and driver 12.4+")

    n = 4
    out = wp.zeros(n, dtype=float, device=device)
    cond = wp.array([1], dtype=wp.int32, device=device)

    def on_true():
        wp.launch(write_value_kernel, dim=n, inputs=[out, 11.0], device=device)

    def on_false():
        wp.launch(write_value_kernel, dim=n, inputs=[out, 22.0], device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.capture_if(cond, on_true=on_true, on_false=on_false)

    # Replay with cond=1 -> on_true branch -> out filled with 11.0
    out.zero_()
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    np.testing.assert_allclose(out.numpy(), np.full(n, 11.0, dtype=np.float32))

    # Flip cond and replay -> on_false branch -> out filled with 22.0
    cond.assign([0])
    out.zero_()
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    np.testing.assert_allclose(out.numpy(), np.full(n, 22.0, dtype=np.float32))


def test_save_load_capture_if_cuda(test, device):
    """Preserve persistent conditional callback allocations during graph loading.

    CUDA loaded-graph replay DOES support APIC conditional ops --
    apic_replay_ops_into_cuda_capture rebuilds the conditional nodes from the
    byte stream. Callback allocations retain their contents outside capture,
    so a saved graph must snapshot their current data rather than regenerate it."""
    if not wp.is_conditional_graph_supported():
        test.skipTest("CUDA conditional graph nodes require Toolkit and driver 12.4+")

    n = 4
    out = wp.zeros(n, dtype=float, device=device)
    scratch_out = wp.zeros_like(out)
    cond = wp.array([1], dtype=wp.int32, device=device)  # selects on_true at capture
    # Keep conditional save/load coverage when capture-time allocation is disabled.
    scratch = None if device.is_mempool_enabled else wp.empty_like(out)

    def on_true():
        nonlocal scratch
        wp.launch(write_value_kernel, dim=n, inputs=[out, 11.0], device=device)
        if scratch is None:
            scratch = wp.empty_like(out)
        wp.copy(scratch_out, scratch)

    def on_false():
        wp.launch(write_value_kernel, dim=n, inputs=[out, 22.0], device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.capture_if(cond, on_true=on_true, on_false=on_false)

    # The callback backing persists after capture, and this write is not recorded.
    scratch.fill_(7.0)
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(scratch_out.numpy(), np.full(n, 7.0, dtype=np.float32))
    out.zero_()
    scratch_out.zero_()

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "capture_if")
        wp.capture_save(
            capture.graph, path, inputs={"scratch": scratch}, outputs={"out": out, "scratch_out": scratch_out}
        )

        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        wp.synchronize_device(device)

        result = wp.zeros(n, dtype=float, device=device)
        loaded.get_param("out", result)
        np.testing.assert_allclose(result.numpy(), np.full(n, 11.0, dtype=np.float32))
        loaded.get_param("scratch_out", result)
        np.testing.assert_allclose(result.numpy(), np.full(n, 7.0, dtype=np.float32))


def test_capture_while_cpu(test, device):
    """Repeat the CPU replay body with ``APIC_OP_WHILE`` while its condition is nonzero."""
    if device.is_cuda and not wp.is_conditional_graph_supported():
        test.skipTest("CUDA conditional graph nodes require Toolkit and driver 12.4+")

    counter = wp.array([5], dtype=wp.int32, device=device)

    def body():
        # decrement counter by 1 each iteration
        wp.launch(decrement_counter_kernel, dim=1, inputs=[counter], device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.capture_while(counter, while_body=body)

    counter.assign([5])
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    test.assertEqual(int(counter.numpy()[0]), 0)

    # Replay again with a different starting value to verify the loop is
    # actually re-evaluated, not unrolled at capture time.
    counter.assign([3])
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    test.assertEqual(int(counter.numpy()[0]), 0)


def test_capture_if_graph_branch_retains_inner_cpu(test, device):
    """Replay a CPU ``Graph`` branch after the caller drops every reference to it."""
    n = 4
    out = wp.zeros(n, dtype=float, device=device)
    increment = wp.full(n, 3.0, dtype=float, device=device)
    cond = wp.array([1], dtype=wp.int32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as inner:
        wp.launch(add_kernel, dim=n, inputs=[out, increment, out], device=device)
    inner_ref = weakref.ref(inner.graph)

    with wp.ScopedCapture(device=device, force_module_load=False) as outer:
        wp.capture_if(cond, on_true=inner.graph)

    del inner
    gc.collect()
    test.assertIsNotNone(inner_ref(), "the outer graph must keep its Graph branch alive")

    out.zero_()
    wp.capture_launch(outer.graph)
    wp.capture_launch(outer.graph)
    np.testing.assert_allclose(out.numpy(), np.full(n, 6.0, dtype=np.float32))

    del outer
    gc.collect()
    test.assertIsNone(inner_ref(), "releasing the outer graph must release its Graph branch")


def test_capture_if_mixed_graph_and_callable_branches_cpu(test, device):
    """Select between a ``Graph`` branch and a callable branch on each CPU replay."""
    n = 4
    out = wp.zeros(n, dtype=float, device=device)
    cond = wp.array([1], dtype=wp.int32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as true_capture:
        wp.launch(write_value_kernel, dim=n, inputs=[out, 11.0], device=device)

    def on_false():
        wp.launch(write_value_kernel, dim=n, inputs=[out, 22.0], device=device)

    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        wp.capture_if(cond, on_true=true_capture.graph, on_false=on_false)

    for cond_value, expected in ((1, 11.0), (0, 22.0)):
        cond.assign([cond_value])
        out.zero_()
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(out.numpy(), np.full(n, expected, dtype=np.float32))


def test_capture_graph_branch_nested_cpu(test, device):
    """Replay a ``Graph`` branch nested inside a callable CPU loop body."""
    out = wp.zeros(1, dtype=float, device=device)
    increment = wp.ones(1, dtype=float, device=device)
    counter = wp.zeros(1, dtype=wp.int32, device=device)
    flag = wp.zeros(1, dtype=wp.int32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as add_capture:
        wp.launch(add_kernel, dim=1, inputs=[out, increment, out], device=device)

    def body():
        wp.capture_if(flag, on_true=add_capture.graph)
        wp.launch(decrement_counter_kernel, dim=1, inputs=[counter], device=device)

    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        wp.capture_while(counter, while_body=body)

    for count, flag_value, expected in ((3, 1, 3.0), (2, 0, 0.0)):
        out.zero_()
        counter.assign([count])
        flag.assign([flag_value])
        wp.capture_launch(capture.graph)
        test.assertEqual(int(counter.numpy()[0]), 0)
        np.testing.assert_allclose(out.numpy(), np.array([expected], dtype=np.float32))


def test_capture_rejects_conditional_graph_branch_cpu(test, device):
    """Reject a CPU ``Graph`` branch or loop body that contains a conditional, as CUDA capture does."""
    out = wp.zeros(1, dtype=float, device=device)
    flag = wp.ones(1, dtype=wp.int32, device=device)
    counter = wp.zeros(1, dtype=wp.int32, device=device)

    def write_one():
        wp.launch(write_value_kernel, dim=1, inputs=[out, 1.0], device=device)

    def decrement():
        wp.launch(decrement_counter_kernel, dim=1, inputs=[counter], device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as if_capture:
        wp.capture_if(flag, on_true=write_one)
    with wp.ScopedCapture(device=device, force_module_load=False) as while_capture:
        wp.capture_while(counter, while_body=decrement)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as outer:
        wp.launch(write_value_kernel, dim=1, inputs=[out, 5.0], device=device)
        for inner in (if_capture.graph, while_capture.graph):
            with test.assertRaisesRegex(NotImplementedError, r"contains capture_if\(\) or capture_while\(\)"):
                wp.capture_if(flag, on_true=inner)
            with test.assertRaisesRegex(NotImplementedError, r"contains capture_if\(\) or capture_while\(\)"):
                wp.capture_while(counter, while_body=inner)

    # The rejected branches leave nothing behind, so the outer graph replays and saves.
    out.zero_()
    wp.capture_launch(outer.graph)
    np.testing.assert_allclose(out.numpy(), np.array([5.0], dtype=np.float32))
    with tempfile.TemporaryDirectory() as tmpdir:
        wp.capture_save(outer.graph, os.path.join(tmpdir, "rejected_conditional_branch"))


def test_capture_graph_branch_save_rejected_cpu(test, device):
    """Reject ``capture_save()`` for a CPU graph that records a ``Graph`` branch or loop body."""
    out = wp.zeros(1, dtype=float, device=device)
    cond = wp.zeros(1, dtype=wp.int32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as inner:
        wp.launch(write_value_kernel, dim=1, inputs=[out, 1.0], device=device)

    for name, record in (
        ("capture_if", lambda: wp.capture_if(cond, on_true=inner.graph)),
        ("capture_while", lambda: wp.capture_while(cond, while_body=inner.graph)),
    ):
        with test.subTest(name):
            with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as outer:
                record()
            with tempfile.TemporaryDirectory() as tmpdir:
                path = os.path.join(tmpdir, "graph_branch_should_not_save")
                with (
                    suppress_native_error_output(),
                    test.assertRaisesRegex(RuntimeError, r"wp\.capture_if\(\) or wp\.capture_while\(\)"),
                ):
                    wp.capture_save(outer.graph, path)
                test.assertFalse(os.path.exists(path + ".wrp"))


def test_discarded_graph_branch_does_not_block_save_cpu(test, device):
    """Save a CPU graph whose ``Graph`` branch was discarded when its sibling branch raised."""
    out = wp.zeros(1, dtype=float, device=device)
    cond = wp.array([1], dtype=wp.int32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as inner:
        wp.launch(write_value_kernel, dim=1, inputs=[out, 1.0], device=device)

    def raising_branch():
        raise ValueError("branch failed")

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as outer:
        wp.launch(write_value_kernel, dim=1, inputs=[out, 5.0], device=device)
        with test.assertRaises(ValueError):
            wp.capture_if(cond, on_true=inner.graph, on_false=raising_branch)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "discarded_graph_branch")
        wp.capture_save(outer.graph, path, outputs={"out": out})
        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        result = wp.zeros(1, dtype=float, device=device)
        loaded.get_param("out", result)
        np.testing.assert_allclose(result.numpy(), np.array([5.0], dtype=np.float32))


def test_capture_if_rejects_unfinished_graph_branch_cpu(test, device):
    """Reject a CPU ``Graph`` branch that is still being captured."""
    cond = wp.array([1], dtype=wp.int32, device=device)

    wp.capture_begin(device=device, force_module_load=False)
    try:
        # Internal pause/resume is the only way to get the in-progress Graph object.
        current = wp_context.capture_pause(device=device)
        wp_context.capture_resume(current, device=device)
        with test.assertRaisesRegex(RuntimeError, "still being captured"):
            wp.capture_if(cond, on_true=current)
    finally:
        wp.capture_end(device=device)


def test_capture_if_rejects_loaded_graph_branch_cpu(test, device):
    """Reject a ``Graph`` branch loaded by ``capture_load()`` during CPU capture."""
    out = wp.zeros(1, dtype=float, device=device)
    cond = wp.array([1], dtype=wp.int32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as inner:
        wp.launch(write_value_kernel, dim=1, inputs=[out, 1.0], device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "loaded_branch")
        wp.capture_save(inner.graph, path)
        loaded = wp.capture_load(path, device=device)

    with wp.ScopedCapture(device=device, force_module_load=False):
        with test.assertRaisesRegex(NotImplementedError, r"capture_load\(\)"):
            wp.capture_if(cond, on_true=loaded)


def test_capture_if_rejects_cuda_graph_branch_cpu(test, device):
    """Reject a CUDA ``Graph`` branch during CPU capture."""
    if not wp.is_cuda_available():
        test.skipTest("Requires a CUDA device")

    cuda_device = wp.get_cuda_device()
    cuda_out = wp.zeros(1, dtype=float, device=cuda_device)
    cond = wp.array([1], dtype=wp.int32, device=device)

    wp.load_module(device=cuda_device)
    with wp.ScopedCapture(device=cuda_device, force_module_load=False) as cuda_capture:
        wp.launch(write_value_kernel, dim=1, inputs=[cuda_out, 1.0], device=cuda_device)

    with wp.ScopedCapture(device=device, force_module_load=False):
        with test.assertRaisesRegex(RuntimeError, r"captured on device 'cuda:\d+'"):
            wp.capture_if(cond, on_true=cuda_capture.graph)


def _make_const_writer(value):
    """Build a kernel that writes a compile-time constant.

    Two kernels from this factory share ``kernel.key``
    (``_make_const_writer__locals__kernel``) but compile to distinct modules
    via ``module="unique"``.
    """
    constant = value

    @wp.kernel(module="unique")
    def kernel(out: wp.array[wp.int32]):
        out[0] = wp.static(constant)

    return kernel


def test_capture_distinct_modules_same_key(test, device):
    """Replay distinct unique-module kernels that share a key.

    Regression: kernels built with ``module="unique"`` from one factory share
    a ``kernel.key`` but compile to distinct functions. APIC keyed CPU replay
    kernels by key alone, so the second registration clobbered the first and
    replay dispatched the wrong compiled kernel (wrong results or out-of-bounds
    access). Each recorded launch must replay its own kernel."""
    ka = _make_const_writer(111)
    kb = _make_const_writer(222)
    test.assertEqual(ka.key, kb.key)  # same key, distinct compiled modules

    out_a = wp.zeros(1, dtype=wp.int32, device=device)
    out_b = wp.zeros(1, dtype=wp.int32, device=device)

    wp.load_module(ka.module, device=device)
    wp.load_module(kb.module, device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(ka, dim=1, inputs=[out_a], device=device)
        wp.launch(kb, dim=1, inputs=[out_b], device=device)

    out_a.zero_()
    out_b.zero_()
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    test.assertEqual(int(out_a.numpy()[0]), 111)
    test.assertEqual(int(out_b.numpy()[0]), 222)


def test_save_load_distinct_modules_same_key(test, device):
    """Verify that saved CPU APIC graphs must also dispatch same-key unique-module kernels."""
    ka = _make_const_writer(111)
    kb = _make_const_writer(222)
    test.assertEqual(ka.key, kb.key)

    out_a = wp.zeros(1, dtype=wp.int32, device=device)
    out_b = wp.zeros(1, dtype=wp.int32, device=device)

    wp.load_module(ka.module, device=device)
    wp.load_module(kb.module, device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(ka, dim=1, inputs=[out_a], device=device)
        wp.launch(kb, dim=1, inputs=[out_b], device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "same_key_modules")
        wp.capture_save(capture.graph, path, outputs={"a": out_a, "b": out_b})

        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)

        loaded_a = wp.empty_like(out_a)
        loaded_b = wp.empty_like(out_b)
        loaded.get_param("a", loaded_a)
        loaded.get_param("b", loaded_b)

    test.assertEqual(int(loaded_a.numpy()[0]), 111)
    test.assertEqual(int(loaded_b.numpy()[0]), 222)


def test_capture_with_array_reductions(test, device):
    """Replay captured array reductions."""
    n = 8
    a = wp.zeros(n, dtype=wp.float32, device=device)
    b = wp.zeros(n, dtype=wp.float32, device=device)
    sum_out = wp.full(1, -1.0, dtype=wp.float32, device=device)
    inner_out = wp.full(1, -1.0, dtype=wp.float32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(fill_reduction_inputs_kernel, dim=n, inputs=[a, b], device=device)
        wp.utils.array_sum(a, out=sum_out)
        wp.utils.array_inner(a, b, out=inner_out)

    np.testing.assert_array_equal(sum_out.numpy(), np.array([-1.0], dtype=np.float32))
    np.testing.assert_array_equal(inner_out.numpy(), np.array([-1.0], dtype=np.float32))

    wp.capture_launch(capture.graph)

    expected_a = np.arange(1, n + 1, dtype=np.float32)
    expected_b = np.arange(1, 2 * n, 2, dtype=np.float32)
    np.testing.assert_allclose(sum_out.numpy(), np.array([expected_a.sum()], dtype=np.float32))
    np.testing.assert_allclose(inner_out.numpy(), np.array([expected_a @ expected_b], dtype=np.float32))


def test_capture_with_negative_axis_array_reductions(test, device):
    """Verify captured array reductions replay correctly with negative axes."""
    values_np = np.arange(1.0, 7.0, dtype=np.float32).reshape(2, 3)
    other_np = np.arange(7.0, 13.0, dtype=np.float32).reshape(2, 3)
    values = wp.array(values_np, device=device)
    other = wp.array(other_np, device=device)
    sum_out = wp.full((2, 1), -1.0, dtype=wp.float32, device=device)
    inner_out = wp.full((2, 1), -1.0, dtype=wp.float32, device=device)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.utils.array_sum(values, out=sum_out, axis=-1)
        wp.utils.array_inner(values, other, out=inner_out, axis=-1)

    np.testing.assert_allclose(sum_out.numpy(), np.full((2, 1), -1.0, dtype=np.float32))
    np.testing.assert_allclose(inner_out.numpy(), np.full((2, 1), -1.0, dtype=np.float32))

    wp.capture_launch(capture.graph)

    np.testing.assert_allclose(sum_out.numpy(), values_np.sum(axis=-1, keepdims=True))
    np.testing.assert_allclose(inner_out.numpy(), (values_np * other_np).sum(axis=-1, keepdims=True))


def test_array_reduction_capture_errors(test, device):
    """Reject unsupported array reductions during capture."""
    values = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device)
    reversed_values = wp.array(
        ptr=values.ptr + 2 * values.strides[0],
        dtype=values.dtype,
        shape=values.shape,
        strides=(-values.strides[0],),
        capacity=values.capacity,
        device=device,
    )
    reversed_values._ref = values
    out = wp.zeros(1, dtype=wp.float32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
        out.zero_()
        with test.assertRaisesRegex(NotImplementedError, r"array_sum\(\).*explicit out"):
            wp.utils.array_sum(values)
        with test.assertRaisesRegex(NotImplementedError, r"array_inner\(\).*explicit out"):
            wp.utils.array_inner(values, values)
        with test.assertRaisesRegex(NotImplementedError, r"array_sum\(\).*negative strides"):
            wp.utils.array_sum(reversed_values, out=out, axis=0)
        with test.assertRaisesRegex(NotImplementedError, r"array_inner\(\).*negative strides"):
            wp.utils.array_inner(reversed_values, reversed_values, out=out, axis=0)
        with test.assertRaisesRegex(RuntimeError, r"array_sum\(\).*negative count"):
            wp.utils.array_sum(values, out=out, value_count=-1)
        with test.assertRaisesRegex(RuntimeError, r"array_inner\(\).*negative count"):
            wp.utils.array_inner(values, values, out=out, count=-1)


def test_array_reduction_count_bounds_during_capture(test, device):
    """Reject excessive counts without invalidating subsequent captured reductions."""
    base = wp.array(np.arange(1.0, 25.0, dtype=np.float32), device=device)
    values = base[:6].reshape((2, 3))
    sum_out = wp.full(1, -1.0, dtype=wp.float32, device=device)
    inner_out = wp.full(1, -1.0, dtype=wp.float32, device=device)
    rejected_outputs = {
        axis: wp.full(shape, -1.0, dtype=wp.float32, device=device)
        for axis, shape in ((None, (1,)), (0, (1, 3)), (1, (2, 1)))
    }

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        for axis in (None, 0, 1, -1, -2):
            limit = values.size if axis is None else values.shape[axis]
            out = rejected_outputs[None if axis is None else axis % values.ndim]
            with test.subTest(axis=axis, operation="array_sum"):
                with test.assertRaisesRegex(RuntimeError, r"array_sum\(\).*value_count.*exceed"):
                    wp.utils.array_sum(values, out=out, value_count=limit + 1, axis=axis)
            with test.subTest(axis=axis, operation="array_inner"):
                with test.assertRaisesRegex(RuntimeError, r"array_inner\(\).*count.*exceed"):
                    wp.utils.array_inner(values, values, out=out, count=limit + 1, axis=axis)

        wp.utils.array_sum(values, out=sum_out)
        wp.utils.array_inner(values, values, out=inner_out)

    for out in rejected_outputs.values():
        np.testing.assert_array_equal(out.numpy(), np.full(out.shape, -1.0, dtype=np.float32))

    wp.capture_launch(capture.graph)
    for out in rejected_outputs.values():
        np.testing.assert_array_equal(out.numpy(), np.full(out.shape, -1.0, dtype=np.float32))
    test.assertEqual(sum_out.numpy()[0], 21.0)
    test.assertEqual(inner_out.numpy()[0], 91.0)


def test_empty_host_reductions_during_capture(test, device):
    """Return typed host zeros for empty whole-array reductions without reading captured outputs."""
    values = wp.full(3, 2.0, dtype=wp.float32, device=device)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
        sum_result = wp.utils.array_sum(values, value_count=0)
        inner_result = wp.utils.array_inner(values, values, count=0)

    for result in (sum_result, inner_result):
        test.assertIs(type(result), np.float32)
        test.assertEqual(result, 0.0)


def test_strided_whole_array_reductions_during_capture(test, device):
    """Reject unsupported copies without invalidating the active capture."""
    base = wp.array((1.0, 100.0, 2.0, 200.0, 3.0, 300.0), dtype=wp.float32, device=device)
    values = base[::2]
    other = wp.array((4.0, 5.0, 6.0), dtype=wp.float32, device=device)
    sum_out = wp.empty(1, dtype=wp.float32, device=device)
    inner_out = wp.empty(1, dtype=wp.float32, device=device)
    axis_sum_out = wp.empty(1, dtype=wp.float32, device=device)
    axis_inner_out = wp.empty(1, dtype=wp.float32, device=device)
    zero_out = wp.full(1, -1.0, dtype=wp.float32, device=device)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        with test.assertRaisesRegex(NotImplementedError, r"array_sum\(\).*non-contiguous"):
            wp.utils.array_sum(values, out=sum_out)
        for a, b in ((values, other), (other, values)):
            with test.assertRaisesRegex(NotImplementedError, r"array_inner\(\).*non-contiguous"):
                wp.utils.array_inner(a, b, out=inner_out)

        wp.utils.array_sum(other, out=sum_out)
        wp.utils.array_inner(other, other, out=inner_out)
        wp.utils.array_sum(values, out=axis_sum_out, axis=0)
        wp.utils.array_inner(values, other, out=axis_inner_out, axis=0)
        wp.utils.array_sum(values, out=zero_out, value_count=0)
        wp.utils.array_inner(values, other, out=zero_out, count=0)

    wp.capture_launch(capture.graph)
    test.assertEqual(sum_out.numpy()[0], 15.0)
    test.assertEqual(inner_out.numpy()[0], 77.0)
    test.assertEqual(axis_sum_out.numpy()[0], 6.0)
    test.assertEqual(axis_inner_out.numpy()[0], 32.0)
    test.assertEqual(zero_out.numpy()[0], 0.0)

    base.assign((7.0, 100.0, 8.0, 200.0, 9.0, 300.0))
    other.assign((1.0, 2.0, 3.0))
    wp.capture_launch(capture.graph)
    test.assertEqual(sum_out.numpy()[0], 6.0)
    test.assertEqual(inner_out.numpy()[0], 14.0)
    test.assertEqual(axis_sum_out.numpy()[0], 24.0)
    test.assertEqual(axis_inner_out.numpy()[0], 50.0)


def test_compact_whole_array_reductions_during_capture(test, device):
    """Replay compact transposed reductions while rejecting layouts that need copies."""
    values_base = wp.array(((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)), dtype=wp.float32, device=device)
    other_base = wp.array(((7.0, 8.0, 9.0), (10.0, 11.0, 12.0)), dtype=wp.float32, device=device)
    values = values_base.transpose()
    other = other_base.transpose()
    other_contiguous = wp.array(other.numpy(), dtype=wp.float32, device=device)
    outputs = [wp.full(1, -1.0, dtype=wp.float32, device=device) for _ in range(4)]

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        with test.assertRaises(NotImplementedError):
            wp.utils.array_sum(values, out=outputs[0], value_count=2)
        with test.assertRaises(NotImplementedError):
            wp.utils.array_inner(values, other, out=outputs[1], count=2)
        for a, b in ((values, other_contiguous), (other_contiguous, values)):
            with test.assertRaises(NotImplementedError):
                wp.utils.array_inner(a, b, out=outputs[1])

        for index, count in enumerate((None, values.size)):
            wp.utils.array_sum(values, out=outputs[2 * index], value_count=count)
            wp.utils.array_inner(values, other, out=outputs[2 * index + 1], count=count)

    for out in outputs:
        test.assertEqual(out.numpy()[0], -1.0)

    wp.capture_launch(capture.graph)
    for index in (0, 2):
        test.assertEqual(outputs[index].numpy()[0], 21.0)
        test.assertEqual(outputs[index + 1].numpy()[0], 217.0)

    values_base.assign(((11.0, 12.0, 13.0), (14.0, 15.0, 16.0)))
    other_base.assign(((2.0, 4.0, 6.0), (8.0, 10.0, 12.0)))
    wp.capture_launch(capture.graph)
    for index in (0, 2):
        test.assertEqual(outputs[index].numpy()[0], 81.0)
        test.assertEqual(outputs[index + 1].numpy()[0], 602.0)


def test_empty_array_reductions_during_capture(test, device):
    """Preserve empty array-reduction behavior during capture."""
    empty_vector = wp.empty(0, dtype=wp.vec2, device=device)
    empty_matrix = wp.empty((0, 3), dtype=wp.float32, device=device)
    seed = wp.zeros(1, dtype=wp.float32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
        seed.zero_()
        operation_count = wp_context.runtime._apic_capture.operation_count

        sum_result = wp.utils.array_sum(empty_vector)
        inner_result = wp.utils.array_inner(empty_vector, empty_vector)
        axis_sum = wp.utils.array_sum(empty_matrix, axis=1)
        axis_inner = wp.utils.array_inner(empty_matrix, empty_matrix, axis=1)

        test.assertEqual(wp_context.runtime._apic_capture.operation_count, operation_count)

    np.testing.assert_array_equal(sum_result, np.zeros(2, dtype=np.float32))
    test.assertEqual(inner_result, 0.0)
    for result in (axis_sum, axis_inner):
        test.assertEqual(result.shape, (0, 1))
        test.assertEqual(result.dtype, wp.float32)
        test.assertEqual(result.device, device)
        np.testing.assert_array_equal(result.numpy(), np.empty((0, 1), dtype=np.float32))


def test_cpu_helper_not_recorded_during_cuda_capture(test, device):
    """Execute CPU helpers live during CUDA APIC capture.

    A CPU host helper invoked during a CUDA APIC capture must execute live,
    not record into the CUDA byte stream. The native host hooks are gated on the
    capture's device class, so a CPU array_scan run inside a CUDA capture runs
    immediately (its output is correct once the capture block exits) instead of
    being deferred/recorded into the CUDA capture. ``device`` is a CUDA
    device; the scan operates on CPU arrays."""
    n = 16
    src = wp.array(np.ones(n, dtype=np.int32), dtype=wp.int32, device="cpu")
    dst = wp.zeros(n, dtype=wp.int32, device="cpu")

    wp.load_module(device=device)
    # No host synchronization inside the CUDA capture (illegal under stream capture).
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
        wp.utils.array_scan(src, dst, inclusive=True)

    # If the CPU scan had been recorded (and thus deferred) into the CUDA capture
    # instead of executing live, dst would still be all zeros here.
    np.testing.assert_allclose(dst.numpy(), np.arange(1, n + 1, dtype=np.int32))


def test_array_reduction_cpu_not_recorded_during_cuda_capture(test, device):
    """Execute CPU array reductions during CUDA capture."""
    a_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    b_np = np.array([4.0, 5.0, 6.0], dtype=np.float32)
    a = wp.array(a_np, dtype=wp.float32, device="cpu")
    b = wp.array(b_np, dtype=wp.float32, device="cpu")
    sum_out = wp.full(1, -1.0, dtype=wp.float32, device="cpu")
    inner_out = wp.full(1, -1.0, dtype=wp.float32, device="cpu")
    cuda_marker = wp.zeros(1, dtype=wp.float32, device=device)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
        cuda_marker.fill_(1.0)
        wp.utils.array_sum(a, out=sum_out)
        wp.utils.array_inner(a, b, out=inner_out)

    np.testing.assert_allclose(sum_out.numpy(), np.array([a_np.sum()], dtype=np.float32))
    np.testing.assert_allclose(inner_out.numpy(), np.array([a_np @ b_np], dtype=np.float32))


def test_capture_pause_resume_allows_unrecorded_allocation(test, device):
    """Allow unrecorded allocation while APIC capture is paused.

    capture_pause()/capture_resume() must let callers build data outside the
    recorded APIC stream while surrounding launches still replay."""
    if device.is_cuda and not wp_context.is_conditional_graph_supported():
        test.skipTest("CUDA graph pause/resume requires CUDA Toolkit and driver 12.4+")

    n = 8
    base = np.arange(n, dtype=np.float32) + 1.0
    a = wp.array(base, device=device)
    out = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=n, inputs=[a, out, 2.0], device=device)  # out = a*2
        graph = wp_context.capture_pause(device=device)
        test.assertFalse(wp.get_device(device).is_capturing, "capture should be paused")
        # Allocation/work here must not be recorded into the graph.
        _scratch = wp.zeros(n, dtype=float, device=device)
        wp_context.capture_resume(graph, device=device)
        test.assertTrue(wp.get_device(device).is_capturing, "capture should have resumed")
        wp.launch(scale_kernel, dim=n, inputs=[out, out, 3.0], device=device)  # out = out*3

    out.zero_()
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    # Both recorded launches replay across the pause: out = a*2*3 = 6a.
    np.testing.assert_allclose(out.numpy(), 6.0 * base)


def test_capture_pause_resume_suspends_apic_recording(test, device):
    """Suspend APIC recording through public capture pause and resume calls.

    Work performed while APIC capture is paused must not be recorded into the
    APIC byte stream. Conditional graph construction uses an internal
    non-suspending pause path; this test covers the public pause/resume API."""
    if device.is_cuda and not wp_context.is_conditional_graph_supported():
        test.skipTest("CUDA graph pause/resume requires CUDA Toolkit and driver 12.4+")

    n = 8
    base = np.arange(n, dtype=np.float32) + 1.0
    src = wp.array(base, device=device)
    scratch = wp.zeros(n, dtype=float, device=device)
    paused = wp.zeros(n, dtype=float, device=device)
    out = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=n, inputs=[src, scratch, 2.0], device=device)
        graph = wp_context.capture_pause(device=device)
        test.assertFalse(wp.get_device(device).is_capturing, "capture should be paused")
        wp.launch(scale_kernel, dim=n, inputs=[src, paused, 5.0], device=device)
        wp_context.capture_resume(graph, device=device)
        test.assertTrue(wp.get_device(device).is_capturing, "capture should have resumed")
        wp.launch(add_kernel, dim=n, inputs=[scratch, paused, out], device=device)

    expected = base * 2.0
    paused.zero_()
    out.zero_()
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    np.testing.assert_allclose(out.numpy(), expected)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "pause_resume")
        wp.capture_save(capture.graph, path, inputs={"src": src}, outputs={"out": out})

        loaded = wp.capture_load(path, device=device)
        result = wp.zeros(n, dtype=float, device=device)
        wp.capture_launch(loaded)
        wp.synchronize_device(device)
        loaded.get_param("out", result)
        np.testing.assert_allclose(result.numpy(), expected)


def test_bsr_nnz_sync_during_cpu_apic_capture(test, device):
    """Return the live BSR nonzero count during CPU APIC capture.

    BsrMatrix.nnz_sync() during a CPU APIC capture must not crash and must
    return the real block count: the readback is performed with recording paused
    so it runs live rather than recording a deferred host copy into an
    uninitialized buffer."""
    import warp.sparse as sparse  # noqa: PLC0415

    bsr = sparse.bsr_zeros(4, 4, wp.float32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
        nnz = bsr.nnz_sync()

    test.assertIsInstance(nnz, int)
    test.assertEqual(nnz, 0)


def test_bsr_nnz_sync_after_recorded_topology_rejected(test, device):
    """Verify that a deferred topology update cannot provide a replay-time nnz during capture."""
    from warp.sparse import bsr_set_from_triplets, bsr_zeros  # noqa: PLC0415

    rows = wp.array(np.array([1, 0, 1], dtype=np.int32), dtype=wp.int32, device=device)
    columns = wp.array(np.array([2, 1, 2], dtype=np.int32), dtype=wp.int32, device=device)
    values = wp.array(np.array([1.0, 2.0, 3.0], dtype=np.float32), dtype=wp.float32, device=device)
    A = bsr_zeros(2, 3, block_type=wp.float32, device=device)

    with test.assertRaisesRegex(NotImplementedError, "topology update"):
        with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
            bsr_set_from_triplets(A, rows, columns, values)
            A.nnz_sync()


def test_bsr_status_sync_during_cpu_apic_capture_rejected(test, device):
    """Reject BSR status readback during CPU APIC capture.

    BsrMatrix.status_sync() must reject a host readback during a CPU APIC
    capture: a padded op recorded in the capture writes the status only on
    replay, so a status read inside the capture would observe a pre-replay
    value. Outside the capture the readback works normally."""
    from warp.sparse import BSR_STATUS_SUCCESS, bsr_zeros  # noqa: PLC0415

    bsr = bsr_zeros(2, 3, wp.float32, device=device, row_capacity=2)
    test.assertEqual(bsr.status_sync(), BSR_STATUS_SUCCESS)

    wp.load_module(device=device)
    with test.assertRaisesRegex(NotImplementedError, "CPU APIC graph capture"):
        with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
            bsr.status_sync()


def test_save_load_array_reductions(test, device):
    """Replay saved array reductions with updated inputs."""
    original_a = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    original_b = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)
    updated_a = np.array([5.0, 1.0, 4.0, 2.0], dtype=np.float32)
    updated_b = np.array([3.0, 7.0, 2.0, 6.0], dtype=np.float32)

    a = wp.array(original_a, dtype=wp.float32, device=device)
    b = wp.array(original_b, dtype=wp.float32, device=device)
    sum_out = wp.zeros(1, dtype=wp.float32, device=device)
    inner_out = wp.zeros(1, dtype=wp.float32, device=device)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.utils.array_sum(a, out=sum_out)
        wp.utils.array_inner(a, b, out=inner_out)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "array_reductions")
        wp.capture_save(
            capture.graph,
            path,
            inputs={"a": a, "b": b},
            outputs={"sum_out": sum_out, "inner_out": inner_out},
        )

        loaded = wp.capture_load(path, device=device)
        loaded.set_param("a", wp.array(updated_a, dtype=wp.float32, device=device))
        loaded.set_param("b", wp.array(updated_b, dtype=wp.float32, device=device))
        wp.capture_launch(loaded)

        loaded_sum = wp.zeros_like(sum_out)
        loaded_inner = wp.zeros_like(inner_out)
        loaded.get_param("sum_out", loaded_sum)
        loaded.get_param("inner_out", loaded_inner)

    np.testing.assert_allclose(loaded_sum.numpy(), np.array([updated_a.sum()], dtype=np.float32))
    np.testing.assert_allclose(loaded_inner.numpy(), np.array([updated_a @ updated_b], dtype=np.float32))


def test_save_load_array_reduction_metadata(test, device):
    """Preserve array-reduction metadata through save and load."""
    base_np = np.arange(1.0, 13.0, dtype=np.float64)
    other_np = np.arange(13.0, 25.0, dtype=np.float64)
    updated_base_np = np.arange(101.0, 113.0, dtype=np.float64)
    updated_other_np = np.arange(211.0, 223.0, dtype=np.float64)
    base = wp.array(base_np, dtype=wp.float64, device=device)
    other = wp.array(other_np, dtype=wp.float64, device=device)
    strided = base[1::2]
    other_strided = other[1::2]

    vec_np = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
    updated_vec_np = np.array([[7.0, 1.0, 2.0], [3.0, 4.0, 5.0]], dtype=np.float64)
    vec = wp.array(vec_np, dtype=wp.vec3d, device=device)
    matrix_np = np.arange(1.0, 7.0, dtype=np.float32).reshape(2, 3)
    # The sum of three copies of 4097**2 rounds differently in single and double precision.
    updated_matrix_np = np.array([[9.0, 8.0, 7.0], [4097.0, 4097.0, 4097.0]], dtype=np.float32)
    matrix = wp.array(matrix_np, shape=(2, 3), dtype=wp.float32, device=device)

    outputs = {
        "strided_sum": wp.zeros(1, dtype=wp.float64, device=device),
        "strided_inner": wp.zeros(1, dtype=wp.float64, device=device),
        "vec_sum": wp.zeros(1, dtype=wp.vec3d, device=device),
        "vec_inner": wp.zeros(1, dtype=wp.float64, device=device),
        "axis_sum": wp.zeros((2, 1), dtype=wp.float32, device=device),
        "axis_inner": wp.zeros((2, 1), dtype=wp.float32, device=device),
        "axis_inner_double": wp.zeros((2, 1), dtype=wp.float32, device=device),
    }

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.utils.array_sum(strided, out=outputs["strided_sum"], value_count=3, axis=0)
        wp.utils.array_inner(strided, other_strided, out=outputs["strided_inner"], count=3, axis=0)
        wp.utils.array_sum(vec, out=outputs["vec_sum"])
        wp.utils.array_inner(vec, vec, out=outputs["vec_inner"])
        wp.utils.array_sum(matrix, out=outputs["axis_sum"], axis=1)
        wp.utils.array_inner(matrix, matrix, out=outputs["axis_inner"], axis=1)
        wp.utils.array_inner(matrix, matrix, out=outputs["axis_inner_double"], axis=1, accumulator_dtype=wp.float64)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "array_reduction_metadata")
        wp.capture_save(
            capture.graph,
            path,
            inputs={"base": base, "other": other, "vec": vec, "matrix": matrix},
            outputs=outputs,
        )
        loaded = wp.capture_load(path, device=device)
        loaded.set_param("base", wp.array(updated_base_np, dtype=wp.float64, device=device))
        loaded.set_param("other", wp.array(updated_other_np, dtype=wp.float64, device=device))
        loaded.set_param("vec", wp.array(updated_vec_np, dtype=wp.vec3d, device=device))
        loaded.set_param("matrix", wp.array(updated_matrix_np, shape=(2, 3), dtype=wp.float32, device=device))
        wp.capture_launch(loaded)

        results = {}
        for name, output in outputs.items():
            results[name] = wp.empty_like(output)
            loaded.get_param(name, results[name])

    np.testing.assert_allclose(results["strided_sum"].numpy(), [updated_base_np[1::2][:3].sum()])
    np.testing.assert_allclose(
        results["strided_inner"].numpy(), [updated_base_np[1::2][:3] @ updated_other_np[1::2][:3]]
    )
    np.testing.assert_allclose(results["vec_sum"].numpy(), updated_vec_np.sum(axis=0, keepdims=True))
    np.testing.assert_allclose(results["vec_inner"].numpy(), [np.square(updated_vec_np).sum()])
    np.testing.assert_allclose(results["axis_sum"].numpy()[:, 0], updated_matrix_np.sum(axis=1))
    np.testing.assert_allclose(results["axis_inner"].numpy()[:, 0], np.square(updated_matrix_np).sum(axis=1))
    expected_inner_double = np.square(updated_matrix_np, dtype=np.float64).sum(axis=1).astype(np.float32)
    np.testing.assert_array_equal(results["axis_inner_double"].numpy()[:, 0], expected_inner_double)


def test_borrow_temporary_not_recycled_during_apic_capture(test, device):
    """Keep borrowed FEM temporaries alive during APIC capture.

    Regression: ``warp.fem`` temporaries borrowed during APIC capture must not
    be recycled by the temporary pool. The captured byte stream references them by
    pointer, so a release + re-borrow that handed the same pool memory back for a
    distinct captured region left replay reading/writing stale memory.
    Under an active capture the pool is bypassed, so a released buffer's memory is
    not aliased onto the next borrow.
    """
    from warp._src.fem import cache as fem_cache  # noqa: PLC0415

    store = fem_cache.TemporaryStore()
    n = 64

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
        t1 = fem_cache.borrow_temporary(store, shape=(n,), dtype=wp.float32, device=device)
        ptr1 = t1.ptr
        # Without the fix this returns t1's buffer to the pool; with the fix it is
        # a no-op so t1 stays alive for the graph's lifetime.
        t1.release()
        t2 = fem_cache.borrow_temporary(store, shape=(n,), dtype=wp.float32, device=device)

    # The pool must not have recycled t1's memory onto t2 while capturing.
    test.assertNotEqual(t2.ptr, ptr1, "temporary pool recycled a buffer during APIC capture")
    # t1 must remain alive at its original address (release was neutralized).
    test.assertEqual(t1.ptr, ptr1, "captured temporary was released mid-capture")


@wp.kernel
def saxpy_kernel(a: wp.array[float], b: wp.array[float], s: float, out: wp.array[float]):
    i = wp.tid()
    out[i] = a[i] + s * b[i]


@wp.kernel
def copy_scaled_kernel(src: wp.array[float], dst: wp.array[float], idx: int, s: float):
    dst[idx] = src[0] * s


def test_capture_replay_many_regions(test, device):
    """Resolve many distinct regions during CPU APIC replay.

    Regression for the O(1) region-resolution index in the CPU live-capture
    replay path (apic_resolve_state_region_ptr): a graph that registers many
    distinct array regions must resolve every one correctly on replay. Each of
    the `n` launches reads a distinct `src` array (a distinct region) and writes
    one slot of `out`, so replay must resolve `n` distinct regions; the outputs
    are clobbered after capture so only correct per-region resolution restores
    them. Guards the index build/lookup against off-by-one / stale-index bugs."""
    n = 300
    srcs = [wp.array([float(i + 1)], dtype=float, device=device) for i in range(n)]
    out = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        for i in range(n):
            wp.launch(copy_scaled_kernel, dim=1, inputs=[srcs[i], out, i, 2.0], device=device)

    out.fill_(-1.0)  # clobber; only correct region resolution on replay restores it
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    np.testing.assert_allclose(out.numpy(), 2.0 * (np.arange(n) + 1))

    # Replay again to exercise the cached (already-built) index path.
    out.fill_(-1.0)
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    np.testing.assert_allclose(out.numpy(), 2.0 * (np.arange(n) + 1))


@wp.kernel
def _add_value_kernel(values: wp.array[float], value: float):
    i = wp.tid()
    values[i] = values[i] + value


def test_cpu_capture_runs_launches_from_other_threads(test, device):
    """Run CPU launches from another thread at once during a CPU capture, without recording them.

    Native code records only the capturing thread's launches. A launch from
    another thread runs instead, so it still needs its argument structs and its
    entry point, through both ``wp.launch()`` and a ``record_cmd`` launch."""
    main_values = wp.zeros(4, dtype=float, device=device)
    side_values = wp.zeros(4, dtype=float, device=device)
    side_cmd = wp.launch(_add_value_kernel, dim=4, inputs=[side_values, 3.0], record_cmd=True, device=device)
    side_errors = []

    def launch_from_side_thread():
        try:
            wp.launch(_add_value_kernel, dim=4, inputs=[side_values, 2.0], device=device)
            side_cmd.launch()
        except Exception as e:
            side_errors.append(e)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        wp.launch(_add_value_kernel, dim=4, inputs=[main_values, 1.0], device=device)
        side_thread = threading.Thread(target=launch_from_side_thread)
        side_thread.start()
        side_thread.join()

    test.assertEqual(side_errors, [])
    # The capturing thread's launch is recorded, not run; the other thread's launches ran.
    np.testing.assert_array_equal(main_values.numpy(), np.zeros(4, dtype=np.float32))
    np.testing.assert_array_equal(side_values.numpy(), np.full(4, 5.0, dtype=np.float32))

    # Replay runs only the recorded launch.
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(main_values.numpy(), np.full(4, 1.0, dtype=np.float32))
    np.testing.assert_array_equal(side_values.numpy(), np.full(4, 5.0, dtype=np.float32))


def test_capture_with_record_cmd_launch(test, device):
    """Record reusable launch commands during APIC capture.

    Regression: a reusable launch from ``wp.launch(..., record_cmd=True)``
    invoked during APIC capture must record an APIC_OP_KERNEL_LAUNCH (it
    previously called the kernel hook directly, bypassing the byte stream, so
    the launch was dropped on replay). The output is clobbered after capture, so
    only a replayed launch can restore it. Also covers ``set_param_at_index``."""
    n = 64
    a = wp.array(np.arange(n, dtype=np.float32), device=device)
    b = wp.array(np.full(n, 10.0, dtype=np.float32), device=device)
    out = wp.zeros(n, dtype=float, device=device)

    cmd = wp.launch(saxpy_kernel, dim=n, inputs=[a, b, 2.0], outputs=[out], record_cmd=True, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        cmd.launch()

    out.fill_(-999.0)  # clobber so a dropped launch leaves the sentinel
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    np.testing.assert_allclose(out.numpy(), np.arange(n, dtype=np.float32) + 2.0 * 10.0)

    # set_param_at_index on a scalar must propagate into the recorded value blob.
    cmd.set_param_at_index(2, 3.0)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture2:
        cmd.launch()
    out.fill_(-999.0)
    wp.capture_launch(capture2.graph)
    wp.synchronize_device(device)
    np.testing.assert_allclose(out.numpy(), np.arange(n, dtype=np.float32) + 3.0 * 10.0)

    # set_param_at_index on an array arg must also propagate: the recorded
    # data-pointer relocation is derived from the retained fwd_args, so it must
    # target the updated array rather than the one passed at launch-record time.
    new_a = wp.array(np.arange(n, dtype=np.float32) + 100.0, device=device)
    cmd.set_param_at_index(0, new_a)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture3:
        cmd.launch()
    out.fill_(-999.0)
    wp.capture_launch(capture3.graph)
    wp.synchronize_device(device)
    np.testing.assert_allclose(out.numpy(), np.arange(n, dtype=np.float32) + 100.0 + 3.0 * 10.0)


def test_record_cmd_raw_array_ctype_rejected_during_apic_capture(test, device):
    """Verify that raw ctypes array descriptors do not provide APIC relocation ownership."""
    n = 4
    a = wp.array(np.arange(n, dtype=np.float32), device=device)
    b = wp.ones(n, dtype=wp.float32, device=device)
    out = wp.zeros(n, dtype=float, device=device)

    cmd = wp.launch(saxpy_kernel, dim=n, inputs=[a, b, 2.0], outputs=[out], record_cmd=True, device=device)
    cmd.set_param_at_index_from_ctype(0, a.__ctype__())

    wp.load_module(device=device)
    with test.assertRaisesRegex(NotImplementedError, "raw array ctype"):
        with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
            cmd.launch()


@wp.kernel
def fill_diag_triplets_kernel(rows: wp.array[wp.int32], columns: wp.array[wp.int32], values: wp.array[wp.float32]):
    # Emit one diagonal triplet per row: (i, i) = i + 1.
    i = wp.tid()
    rows[i] = i
    columns[i] = i
    values[i] = float(i + 1)


def test_capture_with_bsr_from_triplets(test, device):
    """Recompute BSR triplet topology during CPU APIC replay.

    Regression: wp.sparse.bsr_set_from_triplets on CPU computes the matrix
    topology via a host function (wp_bsr_matrix_from_triplets_host) that, like the
    sorts/runlength_encode, was invisible to the APIC byte stream. The triplet
    arrays are produced by a kernel inside the capture (deferred at capture time),
    so without recording the op replay scatters fresh values into a frozen,
    capture-time-empty topology, leaving the matrix empty."""
    from warp.sparse import bsr_set_from_triplets, bsr_zeros  # noqa: PLC0415

    n = 8
    rows = wp.zeros(n, dtype=wp.int32, device=device)
    columns = wp.zeros(n, dtype=wp.int32, device=device)
    values = wp.zeros(n, dtype=wp.float32, device=device)
    A = bsr_zeros(n, n, block_type=wp.float32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(fill_diag_triplets_kernel, dim=n, inputs=[rows, columns, values], device=device)
        bsr_set_from_triplets(A, rows, columns, values)

    # Clobber topology + values so a no-op replay cannot leave capture-time data.
    A.offsets.zero_()
    A.columns.fill_(-1)
    A.values.zero_()

    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)

    # Expect an 8x8 diagonal matrix: nnz=8, columns=[0..7], values=[1..8].
    test.assertEqual(int(A.offsets.numpy()[n]), n)
    np.testing.assert_array_equal(A.columns.numpy()[:n], np.arange(n, dtype=np.int32))
    np.testing.assert_allclose(A.values.numpy()[:n], np.arange(1, n + 1, dtype=np.float32))


def test_capture_with_bsr_from_triplets_topology_only(test, device):
    """Verify that ``bsr_set_from_triplets(values=None)`` still needs the recorded topology op."""
    from warp.sparse import bsr_set_from_triplets, bsr_zeros  # noqa: PLC0415

    rows = wp.array(np.array([1, 0, 1], dtype=np.int32), dtype=wp.int32, device=device)
    columns = wp.array(np.array([2, 1, 2], dtype=np.int32), dtype=wp.int32, device=device)
    A = bsr_zeros(2, 3, block_type=wp.float32, device=device)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        bsr_set_from_triplets(A, rows, columns, values=None)

    A.offsets.zero_()
    A.columns.fill_(-1)

    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)

    np.testing.assert_array_equal(A.offsets.numpy(), np.array([0, 1, 2], dtype=np.int32))
    np.testing.assert_array_equal(A.columns.numpy()[:2], np.array([1, 2], dtype=np.int32))


def test_capture_with_empty_bsr_assign(test, device):
    """Verify that an empty compact assignment must clear topology when a CPU APIC graph replays."""
    rows = wp.array([0], dtype=wp.int32, device=device)
    columns = wp.array([0], dtype=wp.int32, device=device)
    values = wp.array([1.0], dtype=wp.float32, device=device)
    dest = bsr_from_triplets(2, 2, rows, columns, values)
    empty = bsr_zeros(2, 2, block_type=wp.float32, device=device)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        bsr_assign(dest, empty)

    # CPU capture records without executing, so the original topology remains
    # until replay. The empty assignment must not disappear from the APIC stream.
    np.testing.assert_array_equal(dest.offsets.numpy(), np.array([0, 1, 1], dtype=np.int32))

    wp.capture_launch(capture.graph)

    np.testing.assert_array_equal(dest.offsets.numpy(), np.zeros(3, dtype=np.int32))


def test_save_load_bsr_from_triplets_cuda(test, device):
    """Verify that a loaded CUDA APIC graph rebuilds the native BSR topology operation."""
    n = 8
    rows = wp.zeros(n, dtype=wp.int32, device=device)
    columns = wp.zeros(n, dtype=wp.int32, device=device)
    values = wp.zeros(n, dtype=wp.float32, device=device)

    # Compile the sparse value-accumulation kernel before stream capture.
    bsr_from_triplets(n, n, rows, columns, values)
    wp.synchronize_device(device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(fill_diag_triplets_kernel, dim=n, inputs=[rows, columns, values], device=device)
        A = bsr_from_triplets(n, n, rows, columns, values)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "bsr_from_triplets")
        wp.capture_save(
            capture.graph,
            path,
            outputs={"offsets": A.offsets, "columns": A.columns, "values": A.values},
        )
        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        wp.synchronize_device(device)

        offsets = wp.zeros_like(A.offsets)
        columns_out = wp.zeros_like(A.columns)
        values_out = wp.zeros_like(A.values)
        loaded.get_param("offsets", offsets)
        loaded.get_param("columns", columns_out)
        loaded.get_param("values", values_out)

        np.testing.assert_array_equal(offsets.numpy(), np.arange(n + 1, dtype=np.int32))
        np.testing.assert_array_equal(columns_out.numpy()[:n], np.arange(n, dtype=np.int32))
        np.testing.assert_allclose(values_out.numpy()[:n], np.arange(1, n + 1, dtype=np.float32))


def test_save_load_bsr_set_from_triplets_padded_cuda(test, device):
    """Reconstruct a padded CUDA BSR triplet build from compact scratch topology."""
    n = 8
    rows = wp.zeros(n, dtype=wp.int32, device=device)
    columns = wp.zeros(n, dtype=wp.int32, device=device)
    values = wp.zeros(n, dtype=wp.float32, device=device)

    # Compile the padded scatter and value-accumulation kernels before capture.
    warm = bsr_zeros(n, n, block_type=wp.float32, device=device, row_capacity=2)
    bsr_set_from_triplets(warm, rows, columns, values, topology="padded")
    wp.synchronize_device(device)

    A = bsr_zeros(n, n, block_type=wp.float32, device=device, row_capacity=2)
    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(fill_diag_triplets_kernel, dim=n, inputs=[rows, columns, values], device=device)
        bsr_set_from_triplets(A, rows, columns, values, topology="padded")

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "bsr_set_from_triplets_padded")
        wp.capture_save(
            capture.graph,
            path,
            outputs={
                "offsets": A.offsets,
                "row_counts": A.row_counts,
                "columns": A.columns,
                "values": A.values,
            },
        )
        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        wp.synchronize_device(device)

        offsets = wp.zeros_like(A.offsets)
        row_counts = wp.zeros_like(A.row_counts)
        columns_out = wp.zeros_like(A.columns)
        values_out = wp.zeros_like(A.values)
        loaded.get_param("offsets", offsets)
        loaded.get_param("row_counts", row_counts)
        loaded.get_param("columns", columns_out)
        loaded.get_param("values", values_out)

        np.testing.assert_array_equal(offsets.numpy(), 2 * np.arange(n + 1, dtype=np.int32))
        np.testing.assert_array_equal(row_counts.numpy(), np.ones(n, dtype=np.int32))
        np.testing.assert_array_equal(columns_out.numpy().reshape(n, 2)[:, 0], np.arange(n, dtype=np.int32))
        np.testing.assert_allclose(values_out.numpy().reshape(n, 2)[:, 0], np.arange(1, n + 1, dtype=np.float32))


def test_save_load_bsr_axpy_mm_cuda(test, device):
    """Reconstruct compact BSR addition and no-sync multiplication topology."""
    rows_a = wp.array([0, 0, 1], dtype=wp.int32, device=device)
    columns_a = wp.array([0, 1, 1], dtype=wp.int32, device=device)
    values_a = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device)
    A = bsr_from_triplets(2, 2, rows_a, columns_a, values_a)

    rows_b = wp.array([0, 1, 1], dtype=wp.int32, device=device)
    columns_b = wp.array([0, 0, 1], dtype=wp.int32, device=device)
    values_b = wp.array([4.0, 5.0, 6.0], dtype=wp.float32, device=device)
    B0 = bsr_from_triplets(2, 2, rows_b, columns_b, values_b)

    axpy_work = bsr_axpy_work_arrays()
    mm_work = bsr_mm_work_arrays()

    # Warm generated kernels and persistent work buffers before stream capture.
    warm_b = bsr_copy(B0)
    warm_c = bsr_zeros(2, 2, block_type=wp.float32, device=device)
    bsr_axpy(A, warm_b, work_arrays=axpy_work)
    bsr_mm(A, warm_b, warm_c, work_arrays=mm_work, max_new_nnz=4, tile_size=-1)
    wp.synchronize_device(device)

    B = bsr_copy(B0)
    C = bsr_zeros(2, 2, block_type=wp.float32, device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        bsr_axpy(A, B, work_arrays=axpy_work)
        bsr_mm(A, B, C, work_arrays=mm_work, max_new_nnz=4, tile_size=-1)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "bsr_axpy_mm")
        wp.capture_save(
            capture.graph,
            path,
            outputs={"offsets": C.offsets, "columns": C.columns, "values": C.values},
        )
        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        wp.synchronize_device(device)

        offsets = wp.zeros_like(C.offsets)
        columns = wp.zeros_like(C.columns)
        values = wp.zeros_like(C.values)
        loaded.get_param("offsets", offsets)
        loaded.get_param("columns", columns)
        loaded.get_param("values", values)

        np.testing.assert_array_equal(offsets.numpy(), np.array([0, 2, 4], dtype=np.int32))
        np.testing.assert_array_equal(columns.numpy()[:4], np.array([0, 1, 0, 1], dtype=np.int32))
        np.testing.assert_allclose(values.numpy()[:4], np.array([15.0, 20.0, 15.0, 27.0], dtype=np.float32))

    unsized = bsr_zeros(2, 2, block_type=wp.float32, device=device)
    with test.assertRaisesRegex(RuntimeError, "requires either"):
        with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
            bsr_mm(A, B0, unsized)


def test_save_load_bsr_mm_reuse_topology_cuda(test, device):
    """Verify that CUDA APIC reconstructs ``bsr_mm(reuse_topology=True)`` without readback."""
    A = bsr_from_triplets(
        2,
        2,
        wp.array([0, 0, 1], dtype=wp.int32, device=device),
        wp.array([0, 1, 1], dtype=wp.int32, device=device),
        wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device),
    )
    B = bsr_from_triplets(
        2,
        2,
        wp.array([0, 1, 1], dtype=wp.int32, device=device),
        wp.array([0, 0, 1], dtype=wp.int32, device=device),
        wp.array([4.0, 5.0, 6.0], dtype=wp.float32, device=device),
    )
    C = bsr_zeros(2, 2, block_type=wp.float32, device=device)
    work = bsr_mm_work_arrays()

    # Populate the reusable topology and compile the values kernel outside capture.
    bsr_mm(A, B, C, work_arrays=work, tile_size=-1)
    wp.synchronize_device(device)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        bsr_mm(A, B, C, work_arrays=work, reuse_topology=True, tile_size=-1)

    # Make the semantic topology record load-bearing in the saved graph.
    C.offsets.zero_()
    C.columns.fill_(-1)
    C.values.zero_()
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "bsr_mm_reuse_topology")
        wp.capture_save(
            capture.graph,
            path,
            outputs={"offsets": C.offsets, "columns": C.columns, "values": C.values},
        )
        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        wp.synchronize_device(device)

        offsets = wp.zeros_like(C.offsets)
        columns = wp.zeros_like(C.columns)
        values = wp.zeros_like(C.values)
        loaded.get_param("offsets", offsets)
        loaded.get_param("columns", columns)
        loaded.get_param("values", values)

        np.testing.assert_array_equal(offsets.numpy(), np.array([0, 2, 4], dtype=np.int32))
        np.testing.assert_array_equal(columns.numpy()[:4], np.array([0, 1, 0, 1], dtype=np.int32))
        np.testing.assert_allclose(values.numpy()[:4], np.array([14.0, 12.0, 15.0, 18.0], dtype=np.float32))


def test_capture_with_bsr_transpose(test, device):
    """Recompute compact BSR transpose topology during APIC replay and reload.

    Regression: wp.sparse.bsr_transposed on CPU computes the transposed topology
    via a host function (wp_bsr_transpose_host) that was invisible to the APIC byte
    stream. The source matrix is (re)assembled from triplets produced inside the
    capture, so replay must recompute both the from-triplets and the transpose
    topology."""
    from warp.sparse import bsr_set_from_triplets, bsr_set_transpose, bsr_zeros  # noqa: PLC0415

    n = 65
    rows = wp.zeros(n, dtype=wp.int32, device=device)
    columns = wp.zeros(n, dtype=wp.int32, device=device)
    values = wp.zeros(n, dtype=wp.float32, device=device)
    A = bsr_zeros(n, n, block_type=wp.float32, device=device)
    At = bsr_zeros(n, n, block_type=wp.float32, device=device)

    if device.is_cuda:
        bsr_set_from_triplets(A, rows, columns, values)
        bsr_set_transpose(At, A)
    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(fill_diag_triplets_kernel, dim=n, inputs=[rows, columns, values], device=device)
        bsr_set_from_triplets(A, rows, columns, values)
        bsr_set_transpose(At, A)

    At.offsets.zero_()
    At.columns.fill_(-1)
    At.values.zero_()

    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)

    # The diagonal matrix transposes to itself.
    test.assertEqual(int(At.offsets.numpy()[n]), n)
    np.testing.assert_array_equal(At.columns.numpy()[:n], np.arange(n, dtype=np.int32))
    np.testing.assert_allclose(At.values.numpy()[:n], np.arange(1, n + 1, dtype=np.float32))

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "bsr_transpose")
        wp.capture_save(
            capture.graph, path, outputs={"offsets": At.offsets, "columns": At.columns, "values": At.values}
        )
        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        offsets_out = wp.zeros_like(At.offsets)
        columns_out = wp.zeros_like(At.columns)
        values_out = wp.zeros_like(At.values)
        loaded.get_param("offsets", offsets_out)
        loaded.get_param("columns", columns_out)
        loaded.get_param("values", values_out)
        np.testing.assert_array_equal(offsets_out.numpy(), np.arange(n + 1, dtype=np.int32))
        np.testing.assert_array_equal(columns_out.numpy()[:n], np.arange(n, dtype=np.int32))
        np.testing.assert_array_equal(values_out.numpy()[:n], np.arange(1, n + 1, dtype=np.float32))


def _check_save_load_bsr_compress(test, device, inplace):
    """Check that a loaded graph compresses the data saved with it."""
    if not inplace:
        # Load the value-accumulation kernel before module loading is disabled for capture.
        bsr_compress(_make_apic_compress_matrix(device), inplace=False)

    matrix = bsr_zeros(2, 4, wp.float32, device=device)
    matrix.nnz = 6
    matrix.offsets = wp.array([0, 3, 6], dtype=int, device=device)
    matrix.columns = wp.array([2, 0, 2, 1, 1, 3], dtype=int, device=device)
    matrix.values = wp.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=wp.float32, device=device)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        bsr_compress(matrix, inplace=inplace)

    # Saving snapshots the current data, so the loaded graph must compress these blocks: row 0 has a duplicate
    # and an out-of-range column, and row 1 has a zero block to prune.
    matrix.offsets.assign(np.array([0, 4, 6], dtype=np.int32))
    matrix.columns.assign(np.array([3, 1, 3, 7, 0, 2], dtype=np.int32))
    matrix.values.assign(np.array([1.0, 2.0, 3.0, 9.0, 5.0, 0.0], dtype=np.float32))

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "bsr_compress")
        wp.capture_save(
            capture.graph, path, outputs={"offsets": matrix.offsets, "columns": matrix.columns, "values": matrix.values}
        )
        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)

        offsets_out = wp.zeros_like(matrix.offsets)
        columns_out = wp.zeros_like(matrix.columns)
        values_out = wp.zeros_like(matrix.values)
        loaded.get_param("offsets", offsets_out)
        loaded.get_param("columns", columns_out)
        loaded.get_param("values", values_out)

        np.testing.assert_array_equal(offsets_out.numpy(), np.array([0, 2, 3]))
        np.testing.assert_array_equal(columns_out.numpy()[:3], np.array([1, 3, 0]))
        np.testing.assert_array_equal(values_out.numpy()[:3], np.array([2.0, 4.0, 5.0]))


def test_capture_save_load_bsr_compress(test, device):
    """Verify that saved graphs keep in-place and out-of-place BSR compression."""
    _check_save_load_bsr_compress(test, device, inplace=True)
    _check_save_load_bsr_compress(test, device, inplace=False)


def test_capture_save_load_bsr_compress_skips_uncaptured_stream(test, device):
    """Verify that compression on a stream outside the capture runs once and stays out of saved graphs."""
    matrix = bsr_zeros(1, 2, wp.float32, device=device)
    matrix.nnz = 2
    matrix.offsets = wp.array([0, 2], dtype=int, device=device)
    matrix.row_counts = wp.array([2], dtype=int, device=device)
    matrix.columns = wp.array([1, 0], dtype=int, device=device)
    matrix.values = wp.array([1.0, 2.0], dtype=wp.float32, device=device)

    other_stream = wp.Stream(device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        with wp.ScopedStream(other_stream, sync_enter=False):
            bsr_compress(matrix, inplace=True, topology="padded")
    wp.synchronize_stream(other_stream)

    # The compression ran immediately on the other stream, outside the live graph.
    np.testing.assert_array_equal(matrix.columns.numpy(), np.array([0, 1]))

    matrix.columns.assign(np.array([1, 0], dtype=np.int32))
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(matrix.columns.numpy(), np.array([1, 0]))

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "bsr_compress_uncaptured_stream")
        wp.capture_save(capture.graph, path, outputs={"columns": matrix.columns})
        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)

        columns_out = wp.zeros_like(matrix.columns)
        loaded.get_param("columns", columns_out)
        np.testing.assert_array_equal(columns_out.numpy(), np.array([1, 0]))


def _launch_loaded_graph(graph, device, outputs):
    """Save ``graph`` with ``outputs``, load and launch it, and return each output's value in the loaded graph."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "graph")
        wp.capture_save(graph, path, outputs=outputs)
        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        results = {}
        for name, array in outputs.items():
            result = wp.empty_like(array)
            loaded.get_param(name, result)
            results[name] = result.numpy()
    return results


def test_save_load_skips_foreign_stream_launch(test, device):
    """Keep a launch on a stream outside the capture out of the saved graph, as CUDA keeps it out of the live one."""
    n = 4
    captured = wp.zeros(n, dtype=float, device=device)
    foreign = wp.zeros(n, dtype=float, device=device)
    other_stream = wp.Stream(device)

    wp.load_module(device=device)
    # The foreign stream doesn't wait for setup work on the device's stream, so finish it first.
    wp.synchronize_device(device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(write_value_kernel, dim=n, inputs=[captured, 1.0], device=device)
        with wp.ScopedStream(other_stream, sync_enter=False):
            wp.launch(write_value_kernel, dim=n, inputs=[foreign, 2.0], device=device)
    wp.synchronize_device(device)

    # The launch on the other stream ran once, at capture time.
    np.testing.assert_array_equal(foreign.numpy(), np.full(n, 2.0, dtype=np.float32))

    captured.fill_(-1.0)
    foreign.fill_(-1.0)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(captured.numpy(), np.full(n, 1.0, dtype=np.float32))
    np.testing.assert_array_equal(foreign.numpy(), np.full(n, -1.0, dtype=np.float32))

    captured.fill_(-1.0)
    foreign.fill_(-1.0)
    loaded = _launch_loaded_graph(capture.graph, device, {"captured": captured, "foreign": foreign})
    np.testing.assert_array_equal(loaded["captured"], np.full(n, 1.0, dtype=np.float32))
    np.testing.assert_array_equal(loaded["foreign"], np.full(n, -1.0, dtype=np.float32))


def test_save_load_skips_explicit_foreign_stream_launch(test, device):
    """Keep a launch given a stream outside the capture out of the saved graph."""
    n = 4
    captured = wp.zeros(n, dtype=float, device=device)
    foreign = wp.zeros(n, dtype=float, device=device)
    other_stream = wp.Stream(device)

    wp.load_module(device=device)
    # The foreign stream doesn't wait for setup work on the device's stream, so finish it first.
    wp.synchronize_device(device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(write_value_kernel, dim=n, inputs=[captured, 1.0], device=device)
        wp.launch(write_value_kernel, dim=n, inputs=[foreign, 2.0], device=device, stream=other_stream)
    wp.synchronize_device(device)

    np.testing.assert_array_equal(foreign.numpy(), np.full(n, 2.0, dtype=np.float32))

    captured.fill_(-1.0)
    foreign.fill_(-1.0)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(captured.numpy(), np.full(n, 1.0, dtype=np.float32))
    np.testing.assert_array_equal(foreign.numpy(), np.full(n, -1.0, dtype=np.float32))

    captured.fill_(-1.0)
    foreign.fill_(-1.0)
    loaded = _launch_loaded_graph(capture.graph, device, {"captured": captured, "foreign": foreign})
    np.testing.assert_array_equal(loaded["captured"], np.full(n, 1.0, dtype=np.float32))
    np.testing.assert_array_equal(loaded["foreign"], np.full(n, -1.0, dtype=np.float32))


def test_save_load_skips_foreign_stream_adjoint_launch(test, device):
    """Keep an adjoint launch on a stream outside the capture out of the saved graph."""
    n = 4
    x_captured = wp.ones(n, dtype=float, device=device, requires_grad=True)
    y_captured = wp.zeros(n, dtype=float, device=device, requires_grad=True)
    x_foreign = wp.ones(n, dtype=float, device=device, requires_grad=True)
    y_foreign = wp.zeros(n, dtype=float, device=device, requires_grad=True)
    y_captured.grad.fill_(1.0)
    y_foreign.grad.fill_(1.0)
    other_stream = wp.Stream(device)

    wp.load_module(device=device)
    # The foreign stream doesn't wait for setup work on the device's stream, so finish it first.
    wp.synchronize_device(device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(
            scale_kernel,
            dim=n,
            inputs=[x_captured, y_captured, 2.0],
            adj_inputs=[x_captured.grad, y_captured.grad, 0.0],
            adjoint=True,
            device=device,
        )
        with wp.ScopedStream(other_stream, sync_enter=False):
            wp.launch(
                scale_kernel,
                dim=n,
                inputs=[x_foreign, y_foreign, 3.0],
                adj_inputs=[x_foreign.grad, y_foreign.grad, 0.0],
                adjoint=True,
                device=device,
            )
    wp.synchronize_device(device)

    # Each adjoint launch adds s * y.grad to x.grad, then zeroes y.grad.
    np.testing.assert_array_equal(x_foreign.grad.numpy(), np.full(n, 3.0, dtype=np.float32))

    x_captured.grad.zero_()
    x_foreign.grad.zero_()
    y_captured.grad.fill_(1.0)
    y_foreign.grad.fill_(1.0)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(x_captured.grad.numpy(), np.full(n, 2.0, dtype=np.float32))
    np.testing.assert_array_equal(x_foreign.grad.numpy(), np.zeros(n, dtype=np.float32))

    x_captured.grad.zero_()
    x_foreign.grad.zero_()
    y_captured.grad.fill_(1.0)
    y_foreign.grad.fill_(1.0)
    loaded = _launch_loaded_graph(capture.graph, device, {"captured": x_captured.grad, "foreign": x_foreign.grad})
    np.testing.assert_array_equal(loaded["captured"], np.full(n, 2.0, dtype=np.float32))
    np.testing.assert_array_equal(loaded["foreign"], np.zeros(n, dtype=np.float32))


def test_save_load_skips_foreign_stream_record_cmd_launch(test, device):
    """Keep a reusable launch command given a stream outside the capture out of the saved graph."""
    n = 4
    captured = wp.zeros(n, dtype=float, device=device)
    foreign = wp.zeros(n, dtype=float, device=device)
    other_stream = wp.Stream(device)
    cmd = wp.launch(write_value_kernel, dim=n, inputs=[foreign, 2.0], device=device, record_cmd=True)

    wp.load_module(device=device)
    # The foreign stream doesn't wait for setup work on the device's stream, so finish it first.
    wp.synchronize_device(device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(write_value_kernel, dim=n, inputs=[captured, 1.0], device=device)
        cmd.launch(stream=other_stream)
    wp.synchronize_device(device)

    np.testing.assert_array_equal(foreign.numpy(), np.full(n, 2.0, dtype=np.float32))

    captured.fill_(-1.0)
    foreign.fill_(-1.0)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(captured.numpy(), np.full(n, 1.0, dtype=np.float32))
    np.testing.assert_array_equal(foreign.numpy(), np.full(n, -1.0, dtype=np.float32))

    captured.fill_(-1.0)
    foreign.fill_(-1.0)
    loaded = _launch_loaded_graph(capture.graph, device, {"captured": captured, "foreign": foreign})
    np.testing.assert_array_equal(loaded["captured"], np.full(n, 1.0, dtype=np.float32))
    np.testing.assert_array_equal(loaded["foreign"], np.full(n, -1.0, dtype=np.float32))


def test_save_load_skips_foreign_stream_memcpy(test, device):
    """Keep device copies on a stream outside the capture out of the saved graph."""
    n = 4
    src = wp.full(n, 5.0, dtype=float, device=device)
    captured = wp.zeros(n, dtype=float, device=device)
    foreign_scoped = wp.zeros(n, dtype=float, device=device)
    foreign_explicit = wp.zeros(n, dtype=float, device=device)
    other_stream = wp.Stream(device)

    # The foreign stream doesn't wait for setup work on the device's stream, so finish it first.
    wp.synchronize_device(device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.copy(captured, src)
        with wp.ScopedStream(other_stream, sync_enter=False):
            wp.copy(foreign_scoped, src)
        wp.copy(foreign_explicit, src, stream=other_stream)
    wp.synchronize_device(device)

    np.testing.assert_array_equal(foreign_scoped.numpy(), np.full(n, 5.0, dtype=np.float32))
    np.testing.assert_array_equal(foreign_explicit.numpy(), np.full(n, 5.0, dtype=np.float32))

    captured.fill_(-1.0)
    foreign_scoped.fill_(-1.0)
    foreign_explicit.fill_(-1.0)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(captured.numpy(), np.full(n, 5.0, dtype=np.float32))
    np.testing.assert_array_equal(foreign_scoped.numpy(), np.full(n, -1.0, dtype=np.float32))
    np.testing.assert_array_equal(foreign_explicit.numpy(), np.full(n, -1.0, dtype=np.float32))

    captured.fill_(-1.0)
    foreign_scoped.fill_(-1.0)
    foreign_explicit.fill_(-1.0)
    loaded = _launch_loaded_graph(
        capture.graph,
        device,
        {"captured": captured, "foreign_scoped": foreign_scoped, "foreign_explicit": foreign_explicit},
    )
    np.testing.assert_array_equal(loaded["captured"], np.full(n, 5.0, dtype=np.float32))
    np.testing.assert_array_equal(loaded["foreign_scoped"], np.full(n, -1.0, dtype=np.float32))
    np.testing.assert_array_equal(loaded["foreign_explicit"], np.full(n, -1.0, dtype=np.float32))


def test_save_load_skips_foreign_stream_memset(test, device):
    """Keep ``array.zero_()`` on a stream outside the capture out of the saved graph."""
    n = 4
    captured = wp.full(n, 5.0, dtype=float, device=device)
    foreign = wp.full(n, 5.0, dtype=float, device=device)
    other_stream = wp.Stream(device)

    # The foreign stream doesn't wait for setup work on the device's stream, so finish it first.
    wp.synchronize_device(device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        captured.zero_()
        with wp.ScopedStream(other_stream, sync_enter=False):
            foreign.zero_()
    wp.synchronize_device(device)

    np.testing.assert_array_equal(foreign.numpy(), np.zeros(n, dtype=np.float32))

    captured.fill_(-1.0)
    foreign.fill_(-1.0)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(captured.numpy(), np.zeros(n, dtype=np.float32))
    np.testing.assert_array_equal(foreign.numpy(), np.full(n, -1.0, dtype=np.float32))

    captured.fill_(-1.0)
    foreign.fill_(-1.0)
    loaded = _launch_loaded_graph(capture.graph, device, {"captured": captured, "foreign": foreign})
    np.testing.assert_array_equal(loaded["captured"], np.zeros(n, dtype=np.float32))
    np.testing.assert_array_equal(loaded["foreign"], np.full(n, -1.0, dtype=np.float32))


def test_save_load_skips_foreign_stream_memtile(test, device):
    """Keep ``array.fill_()`` on a stream outside the capture out of the saved graph."""
    n = 4
    captured = wp.zeros(n, dtype=float, device=device)
    foreign = wp.zeros(n, dtype=float, device=device)
    other_stream = wp.Stream(device)

    # The foreign stream doesn't wait for setup work on the device's stream, so finish it first.
    wp.synchronize_device(device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        captured.fill_(3.0)
        with wp.ScopedStream(other_stream, sync_enter=False):
            foreign.fill_(3.0)
    wp.synchronize_device(device)

    np.testing.assert_array_equal(foreign.numpy(), np.full(n, 3.0, dtype=np.float32))

    captured.fill_(-1.0)
    foreign.fill_(-1.0)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(captured.numpy(), np.full(n, 3.0, dtype=np.float32))
    np.testing.assert_array_equal(foreign.numpy(), np.full(n, -1.0, dtype=np.float32))

    captured.fill_(-1.0)
    foreign.fill_(-1.0)
    loaded = _launch_loaded_graph(capture.graph, device, {"captured": captured, "foreign": foreign})
    np.testing.assert_array_equal(loaded["captured"], np.full(n, 3.0, dtype=np.float32))
    np.testing.assert_array_equal(loaded["foreign"], np.full(n, -1.0, dtype=np.float32))


def test_save_load_skips_foreign_stream_strided_fill(test, device):
    """Keep strided and indexed fills on a stream outside the capture out of the saved graph."""
    n = 4
    strided_captured_base = wp.zeros((n, 2), dtype=float, device=device)
    strided_foreign_base = wp.zeros((n, 2), dtype=float, device=device)
    indexed_captured_base = wp.zeros(2 * n, dtype=float, device=device)
    indexed_foreign_base = wp.zeros(2 * n, dtype=float, device=device)
    indices = wp.array([0, 2, 4, 6], dtype=wp.int32, device=device)
    strided_captured = strided_captured_base[:, 0]
    strided_foreign = strided_foreign_base[:, 0]
    indexed_captured = wp.indexedarray1d(indexed_captured_base, [indices])
    indexed_foreign = wp.indexedarray1d(indexed_foreign_base, [indices])
    other_stream = wp.Stream(device)

    # The foreign stream doesn't wait for setup work on the device's stream, so finish it first.
    wp.synchronize_device(device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        strided_captured.fill_(1.0)
        indexed_captured.fill_(2.0)
        with wp.ScopedStream(other_stream, sync_enter=False):
            strided_foreign.fill_(1.0)
            indexed_foreign.fill_(2.0)
    wp.synchronize_device(device)

    np.testing.assert_array_equal(strided_foreign_base.numpy(), np.array([[1.0, 0.0]] * n, dtype=np.float32))
    np.testing.assert_array_equal(indexed_foreign_base.numpy(), np.array([2.0, 0.0] * n, dtype=np.float32))

    strided_captured_base.fill_(-1.0)
    strided_foreign_base.fill_(-1.0)
    indexed_captured_base.fill_(-1.0)
    indexed_foreign_base.fill_(-1.0)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(strided_captured_base.numpy(), np.array([[1.0, -1.0]] * n, dtype=np.float32))
    np.testing.assert_array_equal(indexed_captured_base.numpy(), np.array([2.0, -1.0] * n, dtype=np.float32))
    np.testing.assert_array_equal(strided_foreign_base.numpy(), np.full((n, 2), -1.0, dtype=np.float32))
    np.testing.assert_array_equal(indexed_foreign_base.numpy(), np.full(2 * n, -1.0, dtype=np.float32))

    strided_captured_base.fill_(-1.0)
    strided_foreign_base.fill_(-1.0)
    indexed_captured_base.fill_(-1.0)
    indexed_foreign_base.fill_(-1.0)
    loaded = _launch_loaded_graph(
        capture.graph,
        device,
        {
            "strided_captured": strided_captured_base,
            "strided_foreign": strided_foreign_base,
            "indexed_captured": indexed_captured_base,
            "indexed_foreign": indexed_foreign_base,
        },
    )
    np.testing.assert_array_equal(loaded["strided_captured"], np.array([[1.0, -1.0]] * n, dtype=np.float32))
    np.testing.assert_array_equal(loaded["indexed_captured"], np.array([2.0, -1.0] * n, dtype=np.float32))
    np.testing.assert_array_equal(loaded["strided_foreign"], np.full((n, 2), -1.0, dtype=np.float32))
    np.testing.assert_array_equal(loaded["indexed_foreign"], np.full(2 * n, -1.0, dtype=np.float32))


def test_save_load_skips_foreign_stream_reductions(test, device):
    """Keep array reductions on a stream outside the capture out of the saved graph."""
    n = 4
    a = wp.array(np.arange(1, n + 1, dtype=np.float32), dtype=float, device=device)
    b = wp.full(n, 2.0, dtype=float, device=device)
    sum_captured = wp.zeros(1, dtype=float, device=device)
    sum_foreign = wp.zeros(1, dtype=float, device=device)
    inner_captured = wp.zeros(1, dtype=float, device=device)
    inner_foreign = wp.zeros(1, dtype=float, device=device)
    other_stream = wp.Stream(device)

    # The foreign stream doesn't wait for setup work on the device's stream, so finish it first.
    wp.synchronize_device(device)
    # Temporary allocations on a stream outside the capture need the relaxed capture mode.
    with wp.ScopedCapture(
        device=device, apic=True, force_module_load=False, capture_mode=wp.CaptureMode.RELAXED
    ) as capture:
        wp.utils.array_sum(a, out=sum_captured)
        wp.utils.array_inner(a, b, out=inner_captured)
        with wp.ScopedStream(other_stream, sync_enter=False):
            wp.utils.array_sum(a, out=sum_foreign)
            wp.utils.array_inner(a, b, out=inner_foreign)
    wp.synchronize_device(device)

    np.testing.assert_array_equal(sum_foreign.numpy(), np.array([10.0], dtype=np.float32))
    np.testing.assert_array_equal(inner_foreign.numpy(), np.array([20.0], dtype=np.float32))

    sum_captured.fill_(-1.0)
    sum_foreign.fill_(-1.0)
    inner_captured.fill_(-1.0)
    inner_foreign.fill_(-1.0)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(sum_captured.numpy(), np.array([10.0], dtype=np.float32))
    np.testing.assert_array_equal(sum_foreign.numpy(), np.array([-1.0], dtype=np.float32))
    np.testing.assert_array_equal(inner_captured.numpy(), np.array([20.0], dtype=np.float32))
    np.testing.assert_array_equal(inner_foreign.numpy(), np.array([-1.0], dtype=np.float32))

    sum_captured.fill_(-1.0)
    sum_foreign.fill_(-1.0)
    inner_captured.fill_(-1.0)
    inner_foreign.fill_(-1.0)
    loaded = _launch_loaded_graph(
        capture.graph,
        device,
        {
            "sum_captured": sum_captured,
            "sum_foreign": sum_foreign,
            "inner_captured": inner_captured,
            "inner_foreign": inner_foreign,
        },
    )
    np.testing.assert_array_equal(loaded["sum_captured"], np.array([10.0], dtype=np.float32))
    np.testing.assert_array_equal(loaded["sum_foreign"], np.array([-1.0], dtype=np.float32))
    np.testing.assert_array_equal(loaded["inner_captured"], np.array([20.0], dtype=np.float32))
    np.testing.assert_array_equal(loaded["inner_foreign"], np.array([-1.0], dtype=np.float32))


def _make_apic_foreign_stream_triplets(device):
    rows = wp.array([0, 1, 2, 3], dtype=int, device=device)
    columns = wp.array([1, 2, 3, 0], dtype=int, device=device)
    values = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32, device=device)
    return rows, columns, values


def test_save_load_skips_foreign_stream_bsr_from_triplets(test, device):
    """Keep ``bsr_set_from_triplets()`` on a stream outside the capture out of the saved graph."""
    rows, columns, values = _make_apic_foreign_stream_triplets(device)
    captured = bsr_zeros(4, 4, wp.float32, device=device)
    foreign = bsr_zeros(4, 4, wp.float32, device=device)
    # Size the matrices and load the sparse kernels before the capture.
    bsr_set_from_triplets(captured, rows, columns, values)
    bsr_set_from_triplets(foreign, rows, columns, values)
    captured.columns.fill_(-1)
    captured.values.fill_(-1.0)
    foreign.columns.fill_(-1)
    foreign.values.fill_(-1.0)
    other_stream = wp.Stream(device)

    # The foreign stream doesn't wait for setup work on the device's stream, so finish it first.
    wp.synchronize_device(device)
    # Temporary allocations on a stream outside the capture need the relaxed capture mode.
    with wp.ScopedCapture(
        device=device, apic=True, force_module_load=False, capture_mode=wp.CaptureMode.RELAXED
    ) as capture:
        bsr_set_from_triplets(captured, rows, columns, values)
        with wp.ScopedStream(other_stream, sync_enter=False):
            bsr_set_from_triplets(foreign, rows, columns, values)
    wp.synchronize_device(device)

    np.testing.assert_array_equal(foreign.columns.numpy()[:4], np.array([1, 2, 3, 0]))
    np.testing.assert_array_equal(foreign.values.numpy()[:4], np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

    captured.columns.fill_(-1)
    captured.values.fill_(-1.0)
    foreign.columns.fill_(-1)
    foreign.values.fill_(-1.0)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(captured.columns.numpy()[:4], np.array([1, 2, 3, 0]))
    np.testing.assert_array_equal(captured.values.numpy()[:4], np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    np.testing.assert_array_equal(foreign.columns.numpy()[:4], np.full(4, -1))
    np.testing.assert_array_equal(foreign.values.numpy()[:4], np.full(4, -1.0, dtype=np.float32))

    captured.columns.fill_(-1)
    captured.values.fill_(-1.0)
    foreign.columns.fill_(-1)
    foreign.values.fill_(-1.0)
    loaded = _launch_loaded_graph(
        capture.graph,
        device,
        {
            "captured_columns": captured.columns,
            "captured_values": captured.values,
            "foreign_columns": foreign.columns,
            "foreign_values": foreign.values,
        },
    )
    np.testing.assert_array_equal(loaded["captured_columns"][:4], np.array([1, 2, 3, 0]))
    np.testing.assert_array_equal(loaded["captured_values"][:4], np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    np.testing.assert_array_equal(loaded["foreign_columns"][:4], np.full(4, -1))
    np.testing.assert_array_equal(loaded["foreign_values"][:4], np.full(4, -1.0, dtype=np.float32))


def test_save_load_skips_foreign_stream_bsr_transpose(test, device):
    """Keep ``bsr_set_transpose()`` on a stream outside the capture out of the saved graph."""
    rows, columns, values = _make_apic_foreign_stream_triplets(device)
    matrix = bsr_zeros(4, 4, wp.float32, device=device)
    bsr_set_from_triplets(matrix, rows, columns, values)
    captured = bsr_zeros(4, 4, wp.float32, device=device)
    foreign = bsr_zeros(4, 4, wp.float32, device=device)
    # Size the matrices and load the sparse kernels before the capture.
    bsr_set_transpose(captured, matrix)
    bsr_set_transpose(foreign, matrix)
    captured.columns.fill_(-1)
    captured.values.fill_(-1.0)
    foreign.columns.fill_(-1)
    foreign.values.fill_(-1.0)
    other_stream = wp.Stream(device)

    # The foreign stream doesn't wait for setup work on the device's stream, so finish it first.
    wp.synchronize_device(device)
    # Temporary allocations on a stream outside the capture need the relaxed capture mode.
    with wp.ScopedCapture(
        device=device, apic=True, force_module_load=False, capture_mode=wp.CaptureMode.RELAXED
    ) as capture:
        bsr_set_transpose(captured, matrix)
        with wp.ScopedStream(other_stream, sync_enter=False):
            bsr_set_transpose(foreign, matrix)
    wp.synchronize_device(device)

    np.testing.assert_array_equal(foreign.columns.numpy()[:4], np.array([3, 0, 1, 2]))
    np.testing.assert_array_equal(foreign.values.numpy()[:4], np.array([4.0, 1.0, 2.0, 3.0], dtype=np.float32))

    captured.columns.fill_(-1)
    captured.values.fill_(-1.0)
    foreign.columns.fill_(-1)
    foreign.values.fill_(-1.0)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(captured.columns.numpy()[:4], np.array([3, 0, 1, 2]))
    np.testing.assert_array_equal(captured.values.numpy()[:4], np.array([4.0, 1.0, 2.0, 3.0], dtype=np.float32))
    np.testing.assert_array_equal(foreign.columns.numpy()[:4], np.full(4, -1))
    np.testing.assert_array_equal(foreign.values.numpy()[:4], np.full(4, -1.0, dtype=np.float32))

    captured.columns.fill_(-1)
    captured.values.fill_(-1.0)
    foreign.columns.fill_(-1)
    foreign.values.fill_(-1.0)
    loaded = _launch_loaded_graph(
        capture.graph,
        device,
        {
            "captured_columns": captured.columns,
            "captured_values": captured.values,
            "foreign_columns": foreign.columns,
            "foreign_values": foreign.values,
        },
    )
    np.testing.assert_array_equal(loaded["captured_columns"][:4], np.array([3, 0, 1, 2]))
    np.testing.assert_array_equal(loaded["captured_values"][:4], np.array([4.0, 1.0, 2.0, 3.0], dtype=np.float32))
    np.testing.assert_array_equal(loaded["foreign_columns"][:4], np.full(4, -1))
    np.testing.assert_array_equal(loaded["foreign_values"][:4], np.full(4, -1.0, dtype=np.float32))


def test_save_load_keeps_forked_stream_ops(test, device):
    """Keep operations on a stream that joins the capture in the saved graph."""
    n = 4
    src = wp.full(n, 5.0, dtype=float, device=device)
    forked_launch = wp.zeros(n, dtype=float, device=device)
    forked_copy = wp.zeros(n, dtype=float, device=device)
    other_stream = wp.Stream(device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        # Waiting on the capture stream joins the other stream to the capture, and the capture stream waits on
        # it again on exit.
        with wp.ScopedStream(other_stream, sync_enter=True, sync_exit=True):
            wp.launch(write_value_kernel, dim=n, inputs=[forked_launch, 2.0], device=device)
            wp.copy(forked_copy, src)

    forked_launch.fill_(-1.0)
    forked_copy.fill_(-1.0)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(forked_launch.numpy(), np.full(n, 2.0, dtype=np.float32))
    np.testing.assert_array_equal(forked_copy.numpy(), np.full(n, 5.0, dtype=np.float32))

    forked_launch.fill_(-1.0)
    forked_copy.fill_(-1.0)
    loaded = _launch_loaded_graph(capture.graph, device, {"forked_launch": forked_launch, "forked_copy": forked_copy})
    np.testing.assert_array_equal(loaded["forked_launch"], np.full(n, 2.0, dtype=np.float32))
    np.testing.assert_array_equal(loaded["forked_copy"], np.full(n, 5.0, dtype=np.float32))


def test_save_load_skips_other_capture_launch(test, device):
    """Keep a launch that belongs to another capture running at the same time out of the saved graph."""
    n = 4
    captured = wp.zeros(n, dtype=float, device=device)
    other_captured = wp.zeros(n, dtype=float, device=device)
    other_capture_stream = wp.Stream(device)
    apic_capture_stream = wp.Stream(device)

    wp.load_module(device=device)
    wp.capture_begin(device=device, stream=other_capture_stream, force_module_load=False)
    try:
        wp.capture_begin(device=device, stream=apic_capture_stream, apic=True, force_module_load=False)
        try:
            wp.launch(write_value_kernel, dim=n, inputs=[captured, 1.0], device=device, stream=apic_capture_stream)
            wp.launch(
                write_value_kernel, dim=n, inputs=[other_captured, 2.0], device=device, stream=other_capture_stream
            )
        finally:
            apic_graph = wp.capture_end(device=device, stream=apic_capture_stream)
    finally:
        other_graph = wp.capture_end(device=device, stream=other_capture_stream)

    captured.fill_(-1.0)
    other_captured.fill_(-1.0)
    wp.capture_launch(apic_graph)
    np.testing.assert_array_equal(captured.numpy(), np.full(n, 1.0, dtype=np.float32))
    np.testing.assert_array_equal(other_captured.numpy(), np.full(n, -1.0, dtype=np.float32))

    # The launch belongs to the other graph.
    wp.capture_launch(other_graph)
    np.testing.assert_array_equal(other_captured.numpy(), np.full(n, 2.0, dtype=np.float32))

    captured.fill_(-1.0)
    other_captured.fill_(-1.0)
    loaded = _launch_loaded_graph(apic_graph, device, {"captured": captured, "other_captured": other_captured})
    np.testing.assert_array_equal(loaded["captured"], np.full(n, 1.0, dtype=np.float32))
    np.testing.assert_array_equal(loaded["other_captured"], np.full(n, -1.0, dtype=np.float32))


def test_save_load_foreign_stream_allocation_keeps_data(test, device):
    """Save the data of an array allocated and uploaded on a stream outside the capture."""
    n = 4
    dst = wp.zeros(n, dtype=float, device=device)
    other_stream = wp.Stream(device)

    wp.load_module(device=device)
    # Allocations on a stream outside the capture need the relaxed capture mode.
    with wp.ScopedCapture(
        device=device, apic=True, force_module_load=False, capture_mode=wp.CaptureMode.RELAXED
    ) as capture:
        with wp.ScopedStream(other_stream, sync_enter=False):
            src = wp.array(np.full(n, 7.0, dtype=np.float32), dtype=float, device=device)
        wp.launch(assign_kernel, dim=n, inputs=[src, dst], device=device)
    wp.synchronize_device(device)

    dst.fill_(-1.0)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(dst.numpy(), np.full(n, 7.0, dtype=np.float32))

    dst.fill_(-1.0)
    loaded = _launch_loaded_graph(capture.graph, device, {"dst": dst})
    np.testing.assert_array_equal(loaded["dst"], np.full(n, 7.0, dtype=np.float32))


def test_foreign_stream_unsupported_ops_run_during_capture(test, device):
    """Run operations that APIC can't record when they're issued on a stream outside the capture."""
    n = 4
    host = wp.array(np.arange(n, dtype=np.float32), dtype=float, device="cpu")
    h2d_dst = wp.zeros(n, dtype=float, device=device)
    d2h_src = wp.full(n, 6.0, dtype=float, device=device)
    d2h_dst = wp.zeros(n, dtype=float, device="cpu")
    reversed_base = wp.zeros(n, dtype=float, device=device)
    # A reversed view of reversed_base: element i is reversed_base[n - 1 - i].
    reversed_view = wp.array(ptr=reversed_base.ptr + 4 * (n - 1), shape=(n,), strides=(-4,), dtype=float, device=device)
    indices = wp.array([0, 2, 4, 6], dtype=wp.int32, device=device)
    copy_base = wp.zeros(2 * n, dtype=float, device=device)
    indexed_copy_dst = wp.indexedarray1d(copy_base, [indices])
    copy_src = wp.full(n, 4.0, dtype=float, device=device)
    other_stream = wp.Stream(device)

    # The foreign stream doesn't wait for setup work on the device's stream, so finish it first.
    wp.synchronize_device(device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False, capture_mode=wp.CaptureMode.RELAXED):
        with wp.ScopedStream(other_stream, sync_enter=False):
            wp.copy(h2d_dst, host)
            wp.copy(d2h_dst, d2h_src)
            reversed_view.fill_(1.0)
            wp.copy(indexed_copy_dst, copy_src)
    wp.synchronize_device(device)

    np.testing.assert_array_equal(h2d_dst.numpy(), np.arange(n, dtype=np.float32))
    np.testing.assert_array_equal(d2h_dst.numpy(), np.full(n, 6.0, dtype=np.float32))
    np.testing.assert_array_equal(reversed_base.numpy(), np.ones(n, dtype=np.float32))
    np.testing.assert_array_equal(copy_base.numpy(), np.array([4.0, 0.0] * n, dtype=np.float32))


def test_save_load_capture_if_skips_foreign_stream_launch(test, device):
    """Keep a launch on a stream outside the capture out of a saved conditional branch."""
    if not wp.is_conditional_graph_supported():
        test.skipTest("CUDA conditional graph nodes require Toolkit and driver 12.4+")

    n = 4
    captured = wp.zeros(n, dtype=float, device=device)
    foreign = wp.zeros(n, dtype=float, device=device)
    cond = wp.array([1], dtype=wp.int32, device=device)
    other_stream = wp.Stream(device)

    def on_true():
        wp.launch(write_value_kernel, dim=n, inputs=[captured, 1.0], device=device)
        with wp.ScopedStream(other_stream, sync_enter=False):
            wp.launch(write_value_kernel, dim=n, inputs=[foreign, 2.0], device=device)

    wp.load_module(device=device)
    # The foreign stream doesn't wait for setup work on the device's stream, so finish it first.
    wp.synchronize_device(device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.capture_if(cond, on_true=on_true)
    wp.synchronize_device(device)

    np.testing.assert_array_equal(foreign.numpy(), np.full(n, 2.0, dtype=np.float32))

    captured.fill_(-1.0)
    foreign.fill_(-1.0)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(captured.numpy(), np.full(n, 1.0, dtype=np.float32))
    np.testing.assert_array_equal(foreign.numpy(), np.full(n, -1.0, dtype=np.float32))

    captured.fill_(-1.0)
    foreign.fill_(-1.0)
    loaded = _launch_loaded_graph(capture.graph, device, {"captured": captured, "foreign": foreign})
    np.testing.assert_array_equal(loaded["captured"], np.full(n, 1.0, dtype=np.float32))
    np.testing.assert_array_equal(loaded["foreign"], np.full(n, -1.0, dtype=np.float32))


def test_save_load_keeps_explicit_capture_stream_launch(test, device):
    """Keep a launch given the capture stream in the saved graph while another stream is current."""
    n = 4
    captured = wp.zeros(n, dtype=float, device=device)
    other_stream = wp.Stream(device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        capture_stream = wp.get_stream(device)
        with wp.ScopedStream(other_stream, sync_enter=False):
            wp.launch(write_value_kernel, dim=n, inputs=[captured, 1.0], device=device, stream=capture_stream)
    wp.synchronize_device(device)

    # The launch is in the capture, so it hasn't run yet.
    np.testing.assert_array_equal(captured.numpy(), np.zeros(n, dtype=np.float32))

    captured.fill_(-1.0)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(captured.numpy(), np.full(n, 1.0, dtype=np.float32))

    captured.fill_(-1.0)
    loaded = _launch_loaded_graph(capture.graph, device, {"captured": captured})
    np.testing.assert_array_equal(loaded["captured"], np.full(n, 1.0, dtype=np.float32))


def test_save_load_capture_if_keeps_forked_stream_launch(test, device):
    """Keep a launch on a stream forked inside a conditional branch in the saved graph."""
    if not wp.is_conditional_graph_supported():
        test.skipTest("CUDA conditional graph nodes require Toolkit and driver 12.4+")

    n = 4
    forked = wp.zeros(n, dtype=float, device=device)
    cond = wp.array([1], dtype=wp.int32, device=device)
    forked_stream = wp.Stream(device)

    def on_true():
        # The branch is captured under its own capture ID, which the forked stream joins.
        with wp.ScopedStream(forked_stream, sync_enter=True, sync_exit=True):
            wp.launch(write_value_kernel, dim=n, inputs=[forked, 3.0], device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.capture_if(cond, on_true=on_true)
    wp.synchronize_device(device)

    forked.fill_(-1.0)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(forked.numpy(), np.full(n, 3.0, dtype=np.float32))

    forked.fill_(-1.0)
    loaded = _launch_loaded_graph(capture.graph, device, {"forked": forked})
    np.testing.assert_array_equal(loaded["forked"], np.full(n, 3.0, dtype=np.float32))


def test_save_load_capture_while_skips_foreign_stream_launch(test, device):
    """Keep a launch on a stream outside the capture out of a saved loop body."""
    if not wp.is_conditional_graph_supported():
        test.skipTest("CUDA conditional graph nodes require Toolkit and driver 12.4+")

    n = 4
    counter = wp.array([3], dtype=wp.int32, device=device)
    foreign = wp.zeros(n, dtype=float, device=device)
    other_stream = wp.Stream(device)

    def body():
        wp.launch(decrement_counter_kernel, dim=1, inputs=[counter], device=device)
        with wp.ScopedStream(other_stream, sync_enter=False):
            wp.launch(write_value_kernel, dim=n, inputs=[foreign, 2.0], device=device)

    wp.load_module(device=device)
    # The foreign stream doesn't wait for setup work on the device's stream, so finish it first.
    wp.synchronize_device(device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.capture_while(counter, while_body=body)
    wp.synchronize_device(device)

    # The body ran once at capture time, so the launch on the other stream ran once.
    np.testing.assert_array_equal(foreign.numpy(), np.full(n, 2.0, dtype=np.float32))

    counter.assign([3])
    foreign.fill_(-1.0)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(counter.numpy(), np.zeros(1, dtype=np.int32))
    np.testing.assert_array_equal(foreign.numpy(), np.full(n, -1.0, dtype=np.float32))

    counter.assign([3])
    foreign.fill_(-1.0)
    loaded = _launch_loaded_graph(capture.graph, device, {"counter": counter, "foreign": foreign})
    np.testing.assert_array_equal(loaded["counter"], np.zeros(1, dtype=np.int32))
    np.testing.assert_array_equal(loaded["foreign"], np.full(n, -1.0, dtype=np.float32))


def test_save_load_skips_other_device_memcpy(test, device):
    """Keep a copy on another device out of the saved graph."""
    other_devices = [d for d in wp.get_cuda_devices() if d != device]
    if not other_devices:
        test.skipTest("Requires a second CUDA device")
    other_device = other_devices[0]

    n = 4
    captured = wp.zeros(n, dtype=float, device=device)
    other_src = wp.full(n, 5.0, dtype=float, device=other_device)
    other_dst = wp.zeros(n, dtype=float, device=other_device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(write_value_kernel, dim=n, inputs=[captured, 1.0], device=device)
        wp.copy(other_dst, other_src)
    wp.synchronize_device(other_device)

    np.testing.assert_array_equal(other_dst.numpy(), np.full(n, 5.0, dtype=np.float32))
    # Only the launch on the capture's device is recorded.
    test.assertEqual(capture.graph._apic_capture.operation_count, 1)

    captured.fill_(-1.0)
    loaded = _launch_loaded_graph(capture.graph, device, {"captured": captured})
    np.testing.assert_array_equal(loaded["captured"], np.full(n, 1.0, dtype=np.float32))


def test_capture_with_padded_bsr_transpose(test, device):
    """Verify that padded BSR transpose replay must preserve row_counts and status pointers."""
    from warp.sparse import (  # noqa: PLC0415
        BSR_STATUS_ROW_CAPACITY_EXCEEDED,
        bsr_set_from_triplets,
        bsr_set_transpose,
        bsr_zeros,
    )

    rows = wp.array(np.array([0, 0, 1, 1], dtype=np.int32), dtype=wp.int32, device=device)
    columns = wp.array(np.array([0, 2, 1, 2], dtype=np.int32), dtype=wp.int32, device=device)
    values = wp.array(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), dtype=wp.float32, device=device)

    A = bsr_zeros(2, 3, block_type=wp.float32, device=device, row_capacity=3)
    bsr_set_from_triplets(A, rows, columns, values, topology="padded")

    At = bsr_zeros(3, 2, block_type=wp.float32, device=device, row_capacity=2)
    At_too_small = bsr_zeros(3, 2, block_type=wp.float32, device=device, row_capacity=1)

    wp.load_module(device=device)
    if device.is_cuda:
        # Specialize and load the internal values kernel before CUDA graph capture.
        bsr_set_transpose(At, A, topology="padded")
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        bsr_set_transpose(At, A, topology="padded")
        bsr_set_transpose(At_too_small, A, topology="padded")

    At.row_counts.zero_()
    At.columns.fill_(-1)
    At.values.zero_()
    At._ensure_status().zero_()
    At_too_small.row_counts.zero_()
    At_too_small.columns.fill_(-1)
    At_too_small.values.zero_()
    At_too_small._ensure_status().zero_()

    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)

    np.testing.assert_array_equal(At.row_counts.numpy(), np.array([1, 1, 2], dtype=np.int32))
    columns_np = At.columns.numpy()
    np.testing.assert_array_equal(columns_np[[0, 2, 4, 5]], np.array([0, 1, 0, 1], dtype=np.int32))
    values_np = At.values.numpy()
    np.testing.assert_allclose(values_np[[0, 2, 4, 5]], np.array([1.0, 3.0, 2.0, 4.0], dtype=np.float32))
    test.assertEqual(At.status_sync(), 0)

    np.testing.assert_array_equal(At_too_small.row_counts.numpy(), np.array([1, 1, 0], dtype=np.int32))
    test.assertEqual(At_too_small.status_sync(), BSR_STATUS_ROW_CAPACITY_EXCEEDED)


def test_capture_padded_bsr_transpose_rebuilds_offsets(test, device):
    """Rebuild padded BSR transpose offsets during APIC replay.

    Regression: the padded BSR transpose reads the destination's
    row-capacity offsets but never writes them, so an APIC replay that found
    those offsets zeroed before capture_launch reconstructed nothing. The capture
    now restores the capacity layout (CPU from the recorded op, CUDA from a
    snapshot copy captured into the graph), so the captured graph rebuilds the
    destination even after every destination buffer is reset."""
    from warp.sparse import bsr_set_from_triplets, bsr_set_transpose, bsr_zeros  # noqa: PLC0415

    A = bsr_zeros(2, 2, block_type=wp.float32, device=device, row_capacity=2)
    bsr_set_from_triplets(
        A,
        rows=wp.array([0, 1], dtype=wp.int32, device=device),
        columns=wp.array([1, 0], dtype=wp.int32, device=device),
        values=wp.array([10.0, 20.0], dtype=wp.float32, device=device),
        topology="padded",
    )
    # Make inactive slack entries deterministic.
    A.columns.assign([1, 0, 0, 1])
    A.values.assign([10.0, 111.0, 20.0, 222.0])

    At = bsr_zeros(2, 2, block_type=wp.float32, device=device, row_capacity=2)

    wp.load_module(device=device)
    if device.is_cuda:
        # Specialize and load the internal values kernel before CUDA graph capture.
        bsr_set_transpose(At, A, topology="padded")
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        bsr_set_transpose(At, A, topology="padded")

    # Reset every destination buffer, including the row-capacity offsets.
    At.offsets.zero_()
    At.row_counts.zero_()
    At.columns.fill_(-1)
    At.values.zero_()

    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)

    np.testing.assert_array_equal(At.offsets.numpy(), np.array([0, 2, 4], dtype=np.int32))
    np.testing.assert_array_equal(At.row_counts.numpy(), np.array([1, 1], dtype=np.int32))
    np.testing.assert_array_equal(At.columns.numpy()[[0, 2]], np.array([1, 0], dtype=np.int32))


def test_save_load_padded_bsr_transpose_cuda_rebuild(test, device):
    """Rebuild a saved CUDA APIC padded BSR transpose graph.

    Save/load of a CUDA APIC padded bsr_set_transpose graph. The transpose
    allocates block-index scratch during capture (graph-scoped on a memory-pool
    device); capture_save stores that region's size only (its content regenerates
    on replay), and the rebuild (apic_replay_ops_into_cuda_capture) sizes the
    transposed-columns / block-index regions without dereferencing the device
    offsets on the host.

    A padded destination's offsets are the fixed row-capacity layout, which the
    transpose reads but never writes; a recorded device-to-device copy restores
    that layout before the transpose so replay is correct even if the destination
    offsets are stale. This test asserts the full transposed result
    (offsets, row_counts, and active columns/values) round-trips through save/load,
    and -- by zeroing the destination offsets before save so their content snapshot
    is no longer the capacity layout -- that the recorded restore copy alone
    re-establishes the layout on replay (the copy is the load-bearing mechanism)."""
    from warp.sparse import bsr_set_from_triplets, bsr_set_transpose, bsr_zeros  # noqa: PLC0415

    rows = wp.array(np.array([0, 0, 1, 1], dtype=np.int32), dtype=wp.int32, device=device)
    columns = wp.array(np.array([0, 2, 1, 2], dtype=np.int32), dtype=wp.int32, device=device)
    values = wp.array(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), dtype=wp.float32, device=device)
    A = bsr_zeros(2, 3, block_type=wp.float32, device=device, row_capacity=3)
    bsr_set_from_triplets(A, rows, columns, values, topology="padded")
    At = bsr_zeros(3, 2, block_type=wp.float32, device=device, row_capacity=2)

    wp.load_module(device=device)
    # Specialize and load the internal values kernel before CUDA graph capture.
    bsr_set_transpose(At, A, topology="padded")
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        bsr_set_transpose(At, A, topology="padded")

    # The 2x3 -> 3x2 padded transpose yields 3 rows at row_capacity 2 (6 slots);
    # row_counts [1, 1, 2] makes the active slots [0, 2, 4, 5] (offsets are the
    # fixed capacity layout [0, 2, 4, 6]). Inactive padding slots are not compared.
    expected_offsets = np.array([0, 2, 4, 6], dtype=np.int32)
    expected_row_counts = np.array([1, 1, 2], dtype=np.int32)
    active_slots = [0, 2, 4, 5]
    expected_columns = np.array([0, 1, 0, 1], dtype=np.int32)
    expected_values = np.array([1.0, 3.0, 2.0, 4.0], dtype=np.float32)
    outputs = {"offsets": At.offsets, "row_counts": At.row_counts, "columns": At.columns, "values": At.values}

    def assert_loaded_matches(loaded, label):
        off = wp.zeros_like(At.offsets)
        rc = wp.zeros_like(At.row_counts)
        cols = wp.zeros_like(At.columns)
        vals = wp.zeros_like(At.values)
        loaded.get_param("offsets", off)
        loaded.get_param("row_counts", rc)
        loaded.get_param("columns", cols)
        loaded.get_param("values", vals)
        wp.synchronize_device(device)
        np.testing.assert_array_equal(off.numpy(), expected_offsets, err_msg=f"{label}: offsets")
        np.testing.assert_array_equal(rc.numpy(), expected_row_counts, err_msg=f"{label}: row_counts")
        np.testing.assert_array_equal(
            cols.numpy().reshape(-1)[active_slots], expected_columns, err_msg=f"{label}: columns"
        )
        np.testing.assert_allclose(vals.numpy().reshape(-1)[active_slots], expected_values, err_msg=f"{label}: values")

    # (1) Normal save/load: the full transposed result must round-trip, and the
    # loaded graph must stay correct across repeated launches.
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "padded_transpose")
        wp.capture_save(capture.graph, path, outputs=outputs)
        loaded = wp.capture_load(path, device=device)
        for i in range(2):
            wp.capture_launch(loaded)
            wp.synchronize_device(device)
            assert_loaded_matches(loaded, f"normal save/load (launch {i + 1})")

    # (2) Stale-offsets save/load: zero the destination offsets before save so their
    # content snapshot is no longer the capacity layout. Correct replay then depends
    # solely on the recorded device-to-device capacity-restore copy -- if
    # it were dropped from the byte stream, the transpose would read zeroed offsets
    # and produce wrong results.
    At.offsets.zero_()
    wp.synchronize_device(device)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "padded_transpose_stale")
        wp.capture_save(capture.graph, path, outputs=outputs)
        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        wp.synchronize_device(device)
        assert_loaded_matches(loaded, "stale-offsets save/load")


def test_save_load_padded_bsr_transpose_too_small(test, device):
    """Save/load a padded transpose into a destination that is too small for the source.

    The destination's total block capacity (3) is smaller than the source's nnz
    upper bound (6), which is the capacity-overflow case the padded API reports
    through ``status``. The capture hooks used to claim the source bound for
    the destination-columns span, so the tracked region grew past the
    destination's real allocation: the CPU host snapshot read past the buffer
    and pointer resolution was corrupted for the rest of the capture (seen in
    CI as ``free(): invalid next size`` aborts). Record and replay now size
    that span from the destination capacity. The test asserts the exact-span
    record and resolve survive a save/load round-trip and that the overflow
    status is still reported.
    """
    rows = wp.array(np.array([0, 0, 1, 1], dtype=np.int32), dtype=wp.int32, device=device)
    columns = wp.array(np.array([0, 2, 1, 2], dtype=np.int32), dtype=wp.int32, device=device)
    values = wp.array(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), dtype=wp.float32, device=device)
    A = bsr_zeros(2, 3, block_type=wp.float32, device=device, row_capacity=3)
    bsr_set_from_triplets(A, rows, columns, values, topology="padded")

    # 3 destination rows at row_capacity 1: total capacity 3 < source nnz upper
    # bound 6, and destination row 2 receives 2 blocks so it overflows.
    At = bsr_zeros(3, 2, block_type=wp.float32, device=device, row_capacity=1)
    status = At._ensure_status()

    wp.load_module(device=device)
    if device.is_cuda:
        # Specialize and load the internal values kernel before CUDA graph capture.
        bsr_set_transpose(At, A, topology="padded")
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        bsr_set_transpose(At, A, topology="padded")

    # Reset every destination buffer so the loaded graph must rebuild them.
    At.row_counts.zero_()
    At.columns.fill_(-1)
    At.values.zero_()
    status.zero_()

    outputs = {"row_counts": At.row_counts, "columns": At.columns, "values": At.values, "status": status}
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "padded_transpose_too_small")
        wp.capture_save(capture.graph, path, outputs=outputs)
        loaded = wp.capture_load(path, device=device)
        for i in range(2):
            wp.capture_launch(loaded)

            rc = wp.zeros_like(At.row_counts)
            cols = wp.zeros_like(At.columns)
            vals = wp.zeros_like(At.values)
            st = wp.zeros_like(status)
            loaded.get_param("row_counts", rc)
            loaded.get_param("columns", cols)
            loaded.get_param("values", vals)
            loaded.get_param("status", st)

            label = f"launch {i + 1}"
            np.testing.assert_array_equal(
                rc.numpy(), np.array([1, 1, 0], dtype=np.int32), err_msg=f"{label}: row_counts"
            )
            np.testing.assert_array_equal(
                cols.numpy().reshape(-1)[:2], np.array([0, 1], dtype=np.int32), err_msg=f"{label}: columns"
            )
            np.testing.assert_allclose(
                vals.numpy().reshape(-1)[:2], np.array([1.0, 3.0], dtype=np.float32), err_msg=f"{label}: values"
            )
            test.assertEqual(st.numpy()[0], BSR_STATUS_ROW_CAPACITY_EXCEEDED, msg=f"{label}: status")


def test_apic_cpu_op_not_rejected_under_cuda_capture(test, device):
    """Allow unrelated CPU operations during CUDA APIC capture.

    Device-scoping: the CPU-only capture handling of non-contiguous ``fill_()`` /
    ``wp.copy()``, which records them or raises ``NotImplementedError``, is scoped
    to a CPU APIC capture via ``apic_capture.device == array.device``. ``runtime._apic_capture`` is
    global, so a CUDA APIC capture active on ``device`` must not falsely reject
    an unrelated CPU op."""
    base = wp.zeros(8, dtype=wp.float32, device="cpu")
    indices = wp.array([0, 2, 4, 6], dtype=wp.int32, device="cpu")
    cpu_indexed = wp.indexedarray1d(base, [indices])
    cpu_copy = wp.zeros(4, dtype=wp.float32, device="cpu")
    cuda_arr = wp.zeros(4, dtype=wp.float32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
        cuda_arr.fill_(2.0)  # keeps the captured CUDA graph non-empty
        # Before the device-scoping fix this raised NotImplementedError because
        # the active CUDA capture also set runtime._apic_capture.
        cpu_indexed.fill_(1.0)
        wp.copy(cpu_copy, cpu_indexed)

    wp.synchronize_device(device)
    np.testing.assert_array_equal(base.numpy()[[0, 2, 4, 6]], np.ones(4, dtype=np.float32))
    np.testing.assert_array_equal(cpu_copy.numpy(), np.ones(4, dtype=np.float32))


def test_apic_cpu_ops_scoped_to_capture_device(test, device):
    """Execute CPU graph operations live during CUDA APIC capture.

    Device-scoping: a CPU ``wp.launch`` / ``capture_if`` / ``capture_while``
    issued during a CUDA APIC capture must execute immediately on the host, not be
    recorded into the global ``runtime._apic_capture`` (which targets the CUDA device).
    Each guard checks ``runtime._apic_capture.device == device``; otherwise the CPU op
    is deferred into a CUDA capture that never replays host work, so its effect (the
    array write, the loop iterations) would not land. ``device`` here is the CUDA device."""
    cuda_arr = wp.zeros(4, dtype=wp.float32, device=device)
    cpu_launch_out = wp.zeros(4, dtype=wp.float32, device="cpu")
    cpu_if_out = wp.zeros(1, dtype=wp.float32, device="cpu")
    if_cond = wp.array([1], dtype=wp.int32, device="cpu")
    while_cond = wp.array([1], dtype=wp.int32, device="cpu")

    state = {"iters": 0}

    def on_true():
        cpu_if_out.fill_(5.0)

    def while_body():
        # A host loop calls this until while_cond is cleared; APIC recording would
        # instead run it exactly once. Clear the condition immediately (the fill_
        # must execute now, not be deferred) after three iterations.
        state["iters"] += 1
        if state["iters"] >= 3:
            while_cond.fill_(0)

    # Pre-load both modules so the in-capture CPU launch does not also exercise lazy
    # CPU compilation/loading, which is not the behavior under test.
    wp.load_module(device=device)
    wp.load_module(device="cpu")
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
        cuda_arr.fill_(2.0)  # keep the captured CUDA graph non-empty
        # All three target the CPU while the active APIC capture targets the CUDA device.
        wp.launch(write_value_kernel, dim=4, inputs=[cpu_launch_out, 3.0], device="cpu")
        wp.capture_if(if_cond, on_true)
        wp.capture_while(while_cond, while_body)

    # Each CPU op executed immediately on the host (not recorded into the CUDA capture),
    # so its effect is visible without replaying the captured graph.
    np.testing.assert_array_equal(cpu_launch_out.numpy(), np.full(4, 3.0, dtype=np.float32))
    np.testing.assert_array_equal(cpu_if_out.numpy(), np.full(1, 5.0, dtype=np.float32))
    test.assertEqual(state["iters"], 3)


def test_apic_capture_resume_rejects_finished_graph(test, device):
    """Reject resuming a finished CPU APIC graph.

    A CPU APIC graph keeps its capture object after capture_end()
    so it can be replayed. capture_resume() must refuse to restart recording on
    a finished (never-paused) graph rather than silently reopening it."""
    from warp._src.context import capture_resume  # noqa: PLC0415

    a = wp.zeros(4, dtype=wp.float32, device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        a.fill_(1.0)

    # The capture object is intentionally retained for replay.
    test.assertIsNotNone(capture.graph._apic_capture)
    with test.assertRaisesRegex(RuntimeError, "not paused"):
        capture_resume(capture.graph)

    # The finished graph still replays correctly.
    a.zero_()
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(a.numpy(), np.ones(4, dtype=np.float32))


def test_capture_auto_register_unknown_pointer_cpu(test, device):
    """Register unknown host pointers during CPU APIC capture.

    ``wp_memset_host`` against a pointer APIC's tracker has never seen
    previously dropped the op and emitted an error; the resulting graph
    replayed as a no-op and left the buffer non-zero. The recording hooks
    now auto-register unknown pointers as fresh regions so capture + replay
    completes.

    Bypass the high-level ``array.zero_()`` Python wrapper (which calls
    ``track_array`` first) and invoke ``wp_memset_host`` directly via the
    runtime ctypes binding to simulate a solver-owned buffer (e.g.
    mujoco-warp's internal ``mjw_data`` arrays) that never flows through
    Warp's tracking sites.
    """
    n = 64
    arr = wp.empty(n, dtype=wp.int32, device=device)
    arr.fill_(7)

    runtime = wp_context.runtime

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        runtime.core.wp_memset_host(ctypes.c_void_p(arr.ptr), ctypes.c_int(0), ctypes.c_size_t(arr.size * 4))

    # Re-prime with non-zero data, then replay; the captured memset must
    # zero the buffer back out (proves the op landed in the byte stream).
    arr.fill_(7)
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    np.testing.assert_array_equal(arr.numpy(), np.zeros(n, dtype=np.int32))


def test_save_load_auto_registered_native_pointer_cpu(test, device):
    """Verify that native-only auto-registered host regions must survive save/load.

    The scratch pointer below never flows through Python's APIC tracker. It is
    registered only by the native host hooks, then used as the source for a raw
    host-to-host memcpy into a tracked output. Saving the graph must serialize
    the scratch region too; otherwise loaded replay cannot resolve the source
    pointer.
    """
    n = 64
    output = wp.full(n, value=9, dtype=wp.uint8, device=device)
    runtime = wp_context.runtime

    scratch = runtime.core.wp_alloc_host(ctypes.c_size_t(n), None)
    test.assertTrue(scratch)
    try:
        # Seed the tail with data that must be copied as initial data when the
        # native region grows from n/2 bytes to n bytes during capture.
        runtime.core.wp_memset_host(ctypes.c_void_p(scratch), ctypes.c_int(5), ctypes.c_size_t(n))

        wp.load_module(device=device)
        with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
            runtime.core.wp_memset_host(ctypes.c_void_p(scratch), ctypes.c_int(0), ctypes.c_size_t(n // 2))
            runtime.core.wp_memcpy_h2h(ctypes.c_void_p(output.ptr), ctypes.c_void_p(scratch), ctypes.c_size_t(n))

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "native_only_region")
            wp.capture_save(capture.graph, path, outputs={"output": output})

            # Prove loaded replay is independent of the original native pointer.
            runtime.core.wp_free_host(ctypes.c_void_p(scratch))
            scratch = None

            loaded = wp.capture_load(path, device=device)
            wp.capture_launch(loaded)
            wp.synchronize_device(device)

            result = wp.empty(n, dtype=wp.uint8, device=device)
            loaded.get_param("output", result)
            expected = np.concatenate((np.zeros(n // 2, dtype=np.uint8), np.full(n - n // 2, 5, dtype=np.uint8)))
            np.testing.assert_array_equal(result.numpy(), expected)
    finally:
        if scratch:
            runtime.core.wp_free_host(ctypes.c_void_p(scratch))


def test_end_recording_null_state_preserves_active(test, device):
    """Preserve active APIC state when ending a null recording.

    wp_apic_end_recording(nullptr) must not clobber g_apic_state when
    another (valid) recording is active. Regression for Greptile fb1661ef.
    """
    n = 64
    a = wp.array(np.ones(n, dtype=np.float32), device=device)
    b = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=n, inputs=[a, b, 2.0], device=device)
        # While capture is active, an external caller (e.g. error-cleanup path
        # in another component) calls wp_apic_end_recording(NULL).
        core = wp_context.runtime.core
        # The host recording-state accessor is gated to CPU captures and the CUDA
        # accessor to CUDA captures on a stream in the capture; pick the one matching
        # this capture's device so this device-agnostic null-clobber check reads the
        # active state.
        get_state = (
            core.wp_apic_get_recording_state
            if wp.get_device(device).is_cpu
            else partial(core.wp_apic_get_cuda_recording_state, wp.get_stream(device).cuda_stream)
        )
        active_before = get_state()
        test.assertIsNotNone(active_before, "expected active recording state")
        core.wp_apic_end_recording(None)
        active_after = get_state()
        # The active capture must still be recording.
        test.assertEqual(
            active_before,
            active_after,
            "wp_apic_end_recording(NULL) clobbered the active g_apic_state",
        )

    # Capture should still complete cleanly and replay correctly.
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    np.testing.assert_allclose(b.numpy(), np.full(n, 2.0, dtype=np.float32))


def test_get_param_ptr(test, device):
    """Return graph parameter pointers for known names only.

    get_param_ptr returns a non-zero int for a known name, None for an unknown
    name, and raises RuntimeError on a non-loaded graph."""
    n = 64
    a = wp.array(np.ones(n, dtype=np.float32), device=device)
    b = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=n, inputs=[a, b, 2.0], device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test_ptr")
        wp.capture_save(capture.graph, path, inputs={"a": a}, outputs={"b": b})

        loaded = wp.capture_load(path, device=device)

        # Known name: should return a non-zero integer device pointer.
        ptr = loaded.get_param_ptr("a")
        test.assertIsInstance(ptr, int, "expected an integer device pointer")
        test.assertNotEqual(ptr, 0, "expected a non-zero device pointer")

        # Unknown name: should return None.
        test.assertIsNone(loaded.get_param_ptr("nonexistent"))

    # Non-loaded graph: should raise RuntimeError mentioning loaded APIC graphs.
    with wp.ScopedCapture(device=device, force_module_load=False) as plain_capture:
        wp.launch(scale_kernel, dim=n, inputs=[a, b, 1.0], device=device)

    with test.assertRaisesRegex(RuntimeError, "loaded APIC"):
        plain_capture.graph.get_param_ptr("a")


def test_capture_save_aborts_on_mesh_registration_failure(test, device):
    """Abort APIC saves when mesh registration fails.

    A device mesh whose arrays cannot be device-to-host snapshotted during
    capture_save must abort the save loudly rather than silently emit a ``.wrp``
    missing the mesh's data. A real ``cudaMemcpy`` failure is not deterministically
    inducible from Python, so this stubs the native mesh registration to report
    failure and asserts capture_save raises -- verifying the wp_apic_register_mesh
    return value is now checked."""
    n = 8
    a = wp.array(np.arange(n, dtype=np.float32), device=device)
    b = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=n, inputs=[a, b, 2.0], device=device)

    # Drive the mesh-registration loop in capture_save without building a real
    # mesh; the stub ignores the id and reports failure, so it is never dereferenced.
    capture.graph._apic_capture.collected_mesh_ids.add(1)

    with (
        mock.patch.object(wp_context.runtime.core, "wp_apic_register_mesh", return_value=False),
        mock.patch.object(wp_context.runtime.core, "wp_apic_is_mesh", return_value=True),
        mock.patch.object(wp_context.runtime, "get_error_string", return_value="injected Mesh snapshot failure"),
    ):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "mesh_snapshot_fail")
            with test.assertRaisesRegex(RuntimeError, r"live wp\.Mesh ID.*injected Mesh snapshot failure"):
                wp.capture_save(capture.graph, path, outputs={"b": b})
            test.assertEqual(os.listdir(tmpdir), [])


def test_capture_save_aborts_on_region_snapshot_failure(test, device):
    """Abort APIC saves when a region snapshot fails.

    A device-region device-to-host snapshot failure during capture_save must
    abort the save (wp_apic_state_save returns false) instead of writing a ``.wrp``
    missing a referenced region's initial data. A real ``cudaMemcpy`` failure is not
    deterministically inducible from Python, so this stubs wp_apic_state_save to
    report failure and asserts capture_save raises."""
    n = 8
    a = wp.array(np.arange(n, dtype=np.float32), device=device)
    b = wp.zeros(n, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(scale_kernel, dim=n, inputs=[a, b, 2.0], device=device)

    with mock.patch.object(wp_context.runtime.core, "wp_apic_state_save", lambda *_args: False):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "region_snapshot_fail")
            with test.assertRaisesRegex(RuntimeError, "Failed to save APIC graph"):
                wp.capture_save(capture.graph, path, outputs={"b": b})


def test_capture_with_bvh_refit(test, device):
    """Verify that captured BVH refits use replay-time bounds.

    BVH refits dispatch through a host function rather than a kernel launch,
    so APIC must record them explicitly. Otherwise, CPU graph replay queries
    a tree frozen at its capture-time bounds instead of matching eager
    execution.
    """
    lowers = wp.array([(0.0, 0.0, 0.0)], dtype=wp.vec3, device=device)
    uppers = wp.array([(1.0, 1.0, 1.0)], dtype=wp.vec3, device=device)
    src_lowers = wp.array([(10.0, 10.0, 10.0)], dtype=wp.vec3, device=device)
    src_uppers = wp.array([(11.0, 11.0, 11.0)], dtype=wp.vec3, device=device)
    hits = wp.zeros(1, dtype=wp.int32, device=device)
    bvh = wp.Bvh(lowers, uppers)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        hits.zero_()
        wp.copy(lowers, src_lowers)
        wp.copy(uppers, src_uppers)
        bvh.refit()
        wp.launch(bvh_query_aabb_hits, dim=1, inputs=[bvh.id, wp.vec3(-0.25), wp.vec3(1.25), hits], device=device)

    # First replay: the box is copied to (10, 10, 10) and refit, so a query at
    # the origin must miss. A stale (unrefit) tree would still bound the origin.
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(hits.numpy(), np.array([0], dtype=np.int32))

    # Move the copy source back over the origin and replay the same graph. The
    # refit must recompute from the new (replay-time) data, not a tree frozen at
    # the first replay's bounds, so the origin query now hits.
    src_lowers.assign(np.array([[0.0, 0.0, 0.0]], dtype=np.float32))
    src_uppers.assign(np.array([[1.0, 1.0, 1.0]], dtype=np.float32))
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(hits.numpy(), np.array([1], dtype=np.int32))


def test_capture_with_bvh_rebuild(test, device):
    """Verify that captured BVH rebuilds use replay-time bounds.

    Like refit, rebuild dispatches through a host function rather than a
    kernel launch, so APIC must record it explicitly for CPU graph replay to
    rebuild the tree against the replay-time bounds.
    """
    lowers = wp.array([(0.0, 0.0, 0.0)], dtype=wp.vec3, device=device)
    uppers = wp.array([(1.0, 1.0, 1.0)], dtype=wp.vec3, device=device)
    src_lowers = wp.array([(10.0, 10.0, 10.0)], dtype=wp.vec3, device=device)
    src_uppers = wp.array([(11.0, 11.0, 11.0)], dtype=wp.vec3, device=device)
    hits = wp.zeros(1, dtype=wp.int32, device=device)
    bvh = wp.Bvh(lowers, uppers)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        hits.zero_()
        wp.copy(lowers, src_lowers)
        wp.copy(uppers, src_uppers)
        bvh.rebuild()
        wp.launch(bvh_query_aabb_hits, dim=1, inputs=[bvh.id, wp.vec3(-0.25), wp.vec3(1.25), hits], device=device)

    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(hits.numpy(), np.array([0], dtype=np.int32))

    src_lowers.assign(np.array([[0.0, 0.0, 0.0]], dtype=np.float32))
    src_uppers.assign(np.array([[1.0, 1.0, 1.0]], dtype=np.float32))
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(hits.numpy(), np.array([1], dtype=np.int32))


def test_capture_with_bvh_refit_save_rejected(test, device):
    """Verify that capture_save() rejects a graph recording a BVH refit.

    The refit replays by re-invoking a host function on a process-local BVH
    handle, so the stream is not serializable. capture_save() must reject it
    up front rather than write a .wrp that dangles when loaded elsewhere.
    """
    lowers = wp.array([(0.0, 0.0, 0.0)], dtype=wp.vec3, device=device)
    uppers = wp.array([(1.0, 1.0, 1.0)], dtype=wp.vec3, device=device)
    bvh = wp.Bvh(lowers, uppers)

    wp.load_module(device=device)
    bits = wp.zeros(1, dtype=wp.uint64, device=device)
    for with_handle in (False, True):
        with test.subTest(with_handle=with_handle):
            with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
                bvh.refit()
                if with_handle:
                    wp.launch(
                        copy_apic_handle_bits_kernel,
                        dim=1,
                        inputs=[bvh.id, bits],
                        device=device,
                    )

            with tempfile.TemporaryDirectory() as tmpdir:
                path = os.path.join(tmpdir, "bvh_refit_should_not_save")
                # The named operation error must take precedence over unsupported handle registration.
                with suppress_native_error_output(), test.assertRaisesRegex(RuntimeError, r"wp\.Bvh\.refit\(\)"):
                    wp.capture_save(capture.graph, path)
                test.assertEqual(os.listdir(tmpdir), [])


def test_capture_with_bvh_rebuild_save_rejected(test, device):
    """Verify that capture_save() rejects a graph recording a BVH rebuild.

    Like refit, rebuild is non-portable because it replays against a
    process-local BVH handle, so capture_save() must reject a stream that
    records it.
    """
    lowers = wp.array([(0.0, 0.0, 0.0)], dtype=wp.vec3, device=device)
    uppers = wp.array([(1.0, 1.0, 1.0)], dtype=wp.vec3, device=device)
    bvh = wp.Bvh(lowers, uppers)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        bvh.rebuild()

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "bvh_rebuild_should_not_save")
        # The error must name the offending op so it is actionable.
        with suppress_native_error_output(), test.assertRaisesRegex(RuntimeError, r"wp\.Bvh\.rebuild\(\)"):
            wp.capture_save(capture.graph, path)
        # A rejected save must not leave a .wrp behind (an empty _modules dir may
        # remain, as on any failed capture_save).
        test.assertFalse(os.path.exists(path + ".wrp"))


def _make_triangle_mesh(device):
    points = wp.array([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], dtype=wp.vec3, device=device)
    velocities = wp.zeros(3, dtype=wp.vec3, device=device)
    indices = wp.array([0, 1, 2], dtype=wp.int32, device=device)
    return wp.Mesh(points=points, indices=indices, velocities=velocities)


def _assert_capture_save_rejected(test, graph, name, pattern):
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, name)
        with suppress_native_error_output(), test.assertRaisesRegex(RuntimeError, pattern):
            wp.capture_save(graph, path)
        test.assertFalse(os.path.exists(path + ".wrp"))


def _mesh_assignment_advice(device):
    # A CUDA graph that records the assignment cannot be replayed safely either, so the error
    # points to assigning before the capture instead of to in-process replay.
    return "before the capture" if wp.get_device(device).is_cuda else "in-process"


def test_capture_with_mesh_refit_save_rejected(test, device):
    """Reject saving a graph that records a mesh refit, which replays against a process-local mesh handle."""
    mesh = _make_triangle_mesh(device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        mesh.refit()

    _assert_capture_save_rejected(test, capture.graph, "mesh_refit_should_not_save", r"wp\.Mesh\.refit\(\)")


def test_capture_with_mesh_points_save_rejected(test, device):
    """Reject saving a graph that records a mesh points assignment."""
    mesh = _make_triangle_mesh(device)
    new_points = wp.clone(mesh.points)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        mesh.points = new_points

    _assert_capture_save_rejected(
        test, capture.graph, "mesh_points_should_not_save", rf"wp\.Mesh\.points.*{_mesh_assignment_advice(device)}"
    )


def test_capture_with_mesh_velocities_save_rejected(test, device):
    """Reject saving a graph that records a mesh velocities assignment."""
    mesh = _make_triangle_mesh(device)
    new_velocities = wp.clone(mesh.velocities)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        mesh.velocities = new_velocities

    _assert_capture_save_rejected(
        test,
        capture.graph,
        "mesh_velocities_should_not_save",
        rf"wp\.Mesh\.velocities.*{_mesh_assignment_advice(device)}",
    )


def test_capture_with_mesh_refit_before_assignment_save_rejected(test, device):
    """Report a mesh array assignment that follows a recorded refit when rejecting a CUDA save."""
    mesh = _make_triangle_mesh(device)
    new_velocities = wp.clone(mesh.velocities)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        mesh.refit()
        mesh.velocities = new_velocities

    # A CUDA graph that records the assignment cannot be replayed safely, whichever operation
    # comes first. A CPU graph can, so its error names the first operation and offers replay.
    if device.is_cuda:
        pattern = r"wp\.Mesh\.velocities.*before the capture"
    else:
        pattern = r"wp\.Mesh\.refit\(\).*in-process"
    _assert_capture_save_rejected(test, capture.graph, "mesh_refit_then_velocities_should_not_save", pattern)


def test_discarded_mesh_assignment_does_not_break_save(test, device):
    """Save a graph after a raising ``capture_if`` body assigned mesh velocities that were then released."""
    if not wp.is_conditional_graph_supported():
        test.skipTest("CUDA conditional graph nodes require Toolkit and driver 12.4+")

    mesh = _make_triangle_mesh(device)
    velocities = mesh.velocities
    # Held in a list, so that the test can release the array that the branch body refers to.
    replacement = [wp.clone(velocities)]
    released = weakref.ref(replacement[0])
    cond = wp.ones(1, dtype=wp.int32, device=device)

    class Sentinel(Exception):
        pass

    def assign_and_raise():
        mesh.velocities = replacement[0]
        raise Sentinel("boom")

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        with test.assertRaises(Sentinel):
            wp.capture_if(cond, assign_and_raise)

    # The branch body was discarded, so the graph records no assignment and stays savable. Put
    # the original velocities back and release the array the body assigned: saving must not read it.
    test.assertEqual(capture.graph._apic_capture.operation_count, 0)
    mesh.velocities = velocities
    replacement.clear()
    gc.collect()
    test.assertIsNone(released())

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "discarded_mesh_assignment")
        wp.capture_save(capture.graph, path)
        test.assertTrue(os.path.exists(path + ".wrp"))


def _make_rebuildable_voxel_volume(device):
    return wp.Volume.allocate_by_voxels(
        wp.array([[0, 0, 0]], dtype=wp.int32, device=device),
        voxel_size=1.0,
        device=device,
        rebuildable=True,
        max_active_voxels=2,
        max_leaf_nodes=2,
        max_lower_nodes=2,
        max_upper_nodes=2,
    )


def test_capture_with_volume_rebuild_save_rejected(test, device):
    """Reject saving a graph that records a volume rebuild, which replays against a process-local volume handle."""
    volume = _make_rebuildable_voxel_volume(device)
    points = wp.array([[1, 2, 3]], dtype=wp.int32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        volume.rebuild(points)

    _assert_capture_save_rejected(test, capture.graph, "volume_rebuild_should_not_save", r"wp\.Volume\.rebuild\(\)")


def test_capture_with_volume_get_voxels_save_rejected(test, device):
    """Reject saving a graph that records a volume voxel query."""
    volume = _make_rebuildable_voxel_volume(device)
    voxels = wp.zeros((2, 3), dtype=wp.int32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        volume.get_voxels(out=voxels)

    _assert_capture_save_rejected(
        test, capture.graph, "volume_get_voxels_should_not_save", r"wp\.Volume\.get_voxels\(\)"
    )


def test_discarded_bvh_op_does_not_block_save(test, device):
    """Verify that a BVH op discarded when a branch body unwinds must not block a later save.

    Non-serializability is derived from the finalized operation stream, not from
    a flag set when the op is recorded. So recording a BVH refit inside a branch
    that is then discarded (as capture_if/capture_while do when a body raises)
    leaves the finalized stream serializable, and capture_save() must accept it.
    """
    lowers = wp.array([(0.0, 0.0, 0.0)], dtype=wp.vec3, device=device)
    uppers = wp.array([(1.0, 1.0, 1.0)], dtype=wp.vec3, device=device)
    bvh = wp.Bvh(lowers, uppers)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        apic_capture = wp_context.runtime._apic_capture
        branch_start = wp_context.runtime.core.wp_apic_begin_branch(apic_capture.apic_state)
        try:
            bvh.refit()
        finally:
            branch_body = wp_context.runtime.core.wp_apic_end_branch(apic_capture.apic_state, branch_start)
            wp_context.runtime.core.wp_apic_free_branch_body(branch_body)

    # The refit was discarded with the branch, so nothing non-serializable remains.
    test.assertEqual(capture.graph._apic_capture.operation_count, 0)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "discarded_bvh_refit.wrp")
        result = wp_context.runtime.core.wp_apic_state_save(
            capture.graph.apic_state,
            path.encode("utf-8"),
            0,
            None,
        )
        test.assertTrue(result, wp_context.runtime.get_error_string())
        test.assertTrue(os.path.exists(path))


devices = get_test_devices()
devices_with_graph_capture_allocation = get_test_devices_with_graph_capture_allocation()
devices_with_cuda_graph_module_load = get_test_devices_with_cuda_graph_module_load()
devices_with_graph_capture_allocation_and_cuda_graph_module_load = (
    get_test_devices_with_graph_capture_allocation_and_cuda_graph_module_load()
)
cuda_devices_with_graph_capture_allocation_and_cuda_graph_module_load = [
    d for d in devices_with_graph_capture_allocation_and_cuda_graph_module_load if d.is_cuda
]

add_function_test(
    TestApic,
    "test_capture_with_bvh_refit",
    test_capture_with_bvh_refit,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_capture_with_bvh_rebuild",
    test_capture_with_bvh_rebuild,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_capture_with_bvh_refit_save_rejected",
    test_capture_with_bvh_refit_save_rejected,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_capture_with_bvh_rebuild_save_rejected",
    test_capture_with_bvh_rebuild_save_rejected,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_capture_with_mesh_refit_save_rejected",
    test_capture_with_mesh_refit_save_rejected,
    devices=devices_with_graph_capture_allocation,
)
add_function_test(
    TestApic,
    "test_capture_with_mesh_points_save_rejected",
    test_capture_with_mesh_points_save_rejected,
    devices=devices_with_graph_capture_allocation,
)
add_function_test(
    TestApic,
    "test_capture_with_mesh_velocities_save_rejected",
    test_capture_with_mesh_velocities_save_rejected,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_capture_with_mesh_refit_before_assignment_save_rejected",
    test_capture_with_mesh_refit_before_assignment_save_rejected,
    devices=devices_with_graph_capture_allocation,
)
add_function_test(
    TestApic,
    "test_discarded_mesh_assignment_does_not_break_save",
    test_discarded_mesh_assignment_does_not_break_save,
    devices=[d for d in devices if d.is_cuda],
)
add_function_test(
    TestApic,
    "test_capture_with_volume_rebuild_save_rejected",
    test_capture_with_volume_rebuild_save_rejected,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_capture_with_volume_get_voxels_save_rejected",
    test_capture_with_volume_get_voxels_save_rejected,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_discarded_bvh_op_does_not_block_save",
    test_discarded_bvh_op_does_not_block_save,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_save_apic_false_error",
    test_save_apic_false_error,
    devices=devices_with_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_apic_native_save_reports_hashgrid_serialization_unsupported",
    test_apic_native_save_reports_hashgrid_serialization_unsupported,
    devices=[d for d in devices if d.is_cpu],
)
# The APIC loader writes the next three rejections directly to stderr, which CheckOutput
# can capture as stdout on Windows.
add_function_test(
    TestApic,
    "test_capture_load_rejects_empty_conditional_branches_with_operations",
    test_capture_load_rejects_empty_conditional_branches_with_operations,
    devices=[d for d in devices if d.is_cpu],
    check_output=False,
)
add_function_test(
    TestApic,
    "test_capture_load_rejects_memtile_span_overflow",
    test_capture_load_rejects_memtile_span_overflow,
    devices=[d for d in devices if d.is_cpu],
    check_output=False,
)
add_function_test(
    TestApic,
    "test_capture_load_rejects_zero_memtile_srcsize",
    test_capture_load_rejects_zero_memtile_srcsize,
    devices=[d for d in devices if d.is_cpu],
    check_output=False,
)
add_function_test(
    TestApic,
    "test_capture_load_rejects_malformed_memory_regions",
    test_capture_load_rejects_malformed_memory_regions,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_capture_load_rejects_out_of_bounds_sections",
    test_capture_load_rejects_out_of_bounds_sections,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_live_hashgrid_capture_does_not_snapshot_inputs",
    test_live_hashgrid_capture_does_not_snapshot_inputs,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_save_single_kernel",
    test_save_single_kernel,
    devices=devices_with_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_load_accepts_current_oversized_no_tid_launch_shape",
    test_load_accepts_current_oversized_no_tid_launch_shape,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_save_load_round_trip",
    test_save_load_round_trip,
    devices=devices_with_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_load_same_capture_twice",
    test_load_same_capture_twice,
    devices=devices_with_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_capture_debug_dot_print_loaded_cpu_graph",
    test_capture_debug_dot_print_loaded_cpu_graph,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_capture_debug_dot_print_loaded_cpu_graph_launch_ndim",
    test_capture_debug_dot_print_loaded_cpu_graph_launch_ndim,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_capture_debug_dot_print_loaded_cpu_graph_escaped_labels",
    test_capture_debug_dot_print_loaded_cpu_graph_escaped_labels,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_capture_debug_dot_print_loaded_cuda_graph",
    test_capture_debug_dot_print_loaded_cuda_graph,
    devices=[d for d in devices_with_cuda_graph_module_load if d.is_cuda],
)
add_function_test(
    TestApic,
    "test_save_load_large_shared_memory",
    test_save_load_large_shared_memory,
    devices=[d for d in devices_with_cuda_graph_module_load if d.is_cuda],
)
add_function_test(
    TestApic,
    "test_save_load_large_shared_memory_conditional",
    test_save_load_large_shared_memory,
    devices=[d for d in devices_with_cuda_graph_module_load if d.is_cuda],
    conditional=True,
)
add_function_test(
    TestApic,
    "test_save_load_large_shared_memory_backward",
    test_save_load_large_shared_memory_backward,
    devices=[d for d in devices_with_cuda_graph_module_load if d.is_cuda],
)
add_function_test(
    TestApic,
    "test_cuda_source_fallback_and_guest_cache",
    test_cuda_source_fallback_and_guest_cache,
    devices=[d for d in devices_with_cuda_graph_module_load if d.is_cuda],
)
add_function_test(
    TestApic,
    "test_cuda_packaged_binary_fast_path",
    test_cuda_packaged_binary_fast_path,
    devices=[d for d in devices_with_cuda_graph_module_load if d.is_cuda],
)
add_function_test(
    TestApic,
    "test_cuda_source_enabled_capture_load_from_bytes",
    test_cuda_source_enabled_capture_load_from_bytes,
    devices=[d for d in devices_with_cuda_graph_module_load if d.is_cuda],
)
add_function_test(
    TestApic,
    "test_cuda_source_fallback_reports_missing_source",
    test_cuda_source_fallback_reports_missing_source,
    devices=[d for d in devices_with_cuda_graph_module_load if d.is_cuda],
)
add_function_test(
    TestApic,
    "test_cuda_source_fallback_rejects_mathdx_link_inputs",
    test_cuda_source_fallback_rejects_mathdx_link_inputs,
    devices=[d for d in devices_with_cuda_graph_module_load if d.is_cuda],
)
add_function_test(
    TestApic,
    "test_capture_save_binary_only_cuda_module",
    test_capture_save_binary_only_cuda_module,
    devices=[d for d in devices_with_cuda_graph_module_load if d.is_cuda],
)
# The CUDA module loader writes the rejected PTX diagnostics directly to stderr, which
# CheckOutput can capture as stdout on Windows.
add_function_test(
    TestApic,
    "test_capture_save_binary_only_after_source_fallback",
    test_capture_save_binary_only_after_source_fallback,
    devices=[d for d in devices_with_cuda_graph_module_load if d.is_cuda],
    check_output=False,
)
add_function_test(
    TestApic,
    "test_capture_save_failed_overwrite_remains_replayable",
    test_capture_save_failed_overwrite_remains_replayable,
    devices=devices_with_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_save_load_multiple_kernels",
    test_save_load_multiple_kernels,
    devices=devices_with_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_save_load_generic_kernel_overloads",
    test_save_load_generic_kernel_overloads,
    devices=devices_with_cuda_graph_module_load,
)
add_function_test(TestApic, "test_save_load_memcpy", test_save_load_memcpy, devices=devices)
add_function_test(
    TestApic,
    "test_apic_cuda_memory_ops_other_device_not_recorded",
    test_apic_cuda_memory_ops_other_device_not_recorded,
    devices=[d for d in devices if d.is_cuda],
)
add_function_test(
    TestApic,
    "test_apic_cuda_memory_ops_under_other_device_recorded",
    test_apic_cuda_memory_ops_under_other_device_recorded,
    devices=[d for d in devices if d.is_cuda],
)
add_function_test(TestApic, "test_save_load_memset", test_save_load_memset, devices=devices)
add_function_test(
    TestApic,
    "test_bindings_param_update",
    test_bindings_param_update,
    devices=devices_with_cuda_graph_module_load,
)
add_function_test(TestApic, "test_array_slicing", test_array_slicing, devices=devices)
add_function_test(
    TestApic,
    "test_capture_rejected_stride_tracks_nothing",
    test_capture_rejected_stride_tracks_nothing,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_complex_pipeline",
    test_complex_pipeline,
    devices=devices_with_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_internal_allocation",
    test_internal_allocation,
    devices=devices_with_graph_capture_allocation_and_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_multiple_internal_allocations",
    test_multiple_internal_allocations,
    devices=devices_with_graph_capture_allocation_and_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_graph_execution_unchanged",
    test_graph_execution_unchanged,
    devices=devices_with_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_save_load_with_param_update",
    test_save_load_with_param_update,
    devices=devices_with_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_save_load_memcpy_and_kernel",
    test_save_load_memcpy_and_kernel,
    devices=devices_with_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_cpu_graph_replay_after_array_refs_released",
    test_cpu_graph_replay_after_array_refs_released,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(TestApic, "test_save_load_fill", test_save_load_fill, devices=devices)
add_function_test(
    TestApic,
    "test_save_load_strided_and_indexed_fill",
    test_save_load_strided_and_indexed_fill,
    devices=devices,
)
add_function_test(
    TestApic, "test_save_load_alloc_only", test_save_load_alloc_only, devices=devices_with_graph_capture_allocation
)
add_function_test(
    TestApic,
    "test_apic_alloc_grow_during_capture",
    test_apic_alloc_grow_during_capture,
    devices=devices_with_graph_capture_allocation,
)
add_function_test(
    TestApic,
    "test_cpu_graph_alloc_not_leaked_on_relaunch",
    test_cpu_graph_alloc_not_leaked_on_relaunch,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_capture_pause_resume_allows_unrecorded_allocation",
    test_capture_pause_resume_allows_unrecorded_allocation,
    devices=devices_with_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_capture_pause_resume_suspends_apic_recording",
    test_capture_pause_resume_suspends_apic_recording,
    devices=devices_with_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_bsr_nnz_sync_during_cpu_apic_capture",
    test_bsr_nnz_sync_during_cpu_apic_capture,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_bsr_nnz_sync_after_recorded_topology_rejected",
    test_bsr_nnz_sync_after_recorded_topology_rejected,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_bsr_status_sync_during_cpu_apic_capture_rejected",
    test_bsr_status_sync_during_cpu_apic_capture_rejected,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(TestApic, "test_capture_with_empty_array_input", test_capture_with_empty_array_input, devices=devices)
add_function_test(
    TestApic,
    "test_capture_replay_with_tile_kernel_no_stack_overflow",
    test_capture_replay_with_tile_kernel_no_stack_overflow,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_save_load_tiled_nondefault_block_dim",
    test_save_load_tiled_nondefault_block_dim,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestApic,
    "test_capture_replay_vec3_scalar_alignment",
    test_capture_replay_vec3_scalar_alignment,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_capture_replay_float16_composite_params",
    test_capture_replay_float16_composite_params,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_capture_replay_bfloat16_composite_params",
    test_capture_replay_bfloat16_composite_params,
    # CUDA bfloat16 needs compute capability 8.0.
    devices=[d for d in devices if d.is_cpu or d.arch >= 80],
)
add_function_test(
    TestApic,
    "test_capture_2d_launch_minimal",
    test_capture_2d_launch_minimal,
    devices=devices,
)
add_function_test(
    TestApic, "test_capture_with_large_scalar_param", test_capture_with_large_scalar_param, devices=devices
)
add_function_test(
    TestApic,
    "test_capture_with_array_reductions",
    test_capture_with_array_reductions,
    devices=devices_with_graph_capture_allocation_and_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_capture_with_negative_axis_array_reductions",
    test_capture_with_negative_axis_array_reductions,
    devices=devices_with_graph_capture_allocation,
)
add_function_test(
    TestApic,
    "test_array_reduction_capture_errors",
    test_array_reduction_capture_errors,
    devices=devices_with_graph_capture_allocation_and_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_array_reduction_count_bounds_during_capture",
    test_array_reduction_count_bounds_during_capture,
    devices=devices_with_graph_capture_allocation_and_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_empty_host_reductions_during_capture",
    test_empty_host_reductions_during_capture,
    devices=devices_with_graph_capture_allocation_and_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_strided_whole_array_reductions_during_capture",
    test_strided_whole_array_reductions_during_capture,
    devices=devices_with_graph_capture_allocation_and_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_compact_whole_array_reductions_during_capture",
    test_compact_whole_array_reductions_during_capture,
    devices=devices_with_graph_capture_allocation_and_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_empty_array_reductions_during_capture",
    test_empty_array_reductions_during_capture,
    devices=devices_with_graph_capture_allocation_and_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_cpu_helper_not_recorded_during_cuda_capture",
    test_cpu_helper_not_recorded_during_cuda_capture,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestApic,
    "test_array_reduction_cpu_not_recorded_during_cuda_capture",
    test_array_reduction_cpu_not_recorded_during_cuda_capture,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestApic,
    "test_borrow_temporary_not_recycled_during_apic_capture",
    test_borrow_temporary_not_recycled_during_apic_capture,
    devices=devices_with_graph_capture_allocation,
)
add_function_test(
    TestApic,
    "test_capture_replay_many_regions",
    test_capture_replay_many_regions,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_capture_with_record_cmd_launch",
    test_capture_with_record_cmd_launch,
    devices=devices_with_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_cpu_capture_runs_launches_from_other_threads",
    test_cpu_capture_runs_launches_from_other_threads,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_record_cmd_raw_array_ctype_rejected_during_apic_capture",
    test_record_cmd_raw_array_ctype_rejected_during_apic_capture,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_capture_with_bsr_from_triplets",
    test_capture_with_bsr_from_triplets,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_capture_with_bsr_from_triplets_topology_only",
    test_capture_with_bsr_from_triplets_topology_only,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_capture_with_empty_bsr_assign",
    test_capture_with_empty_bsr_assign,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_save_load_bsr_from_triplets_cuda",
    test_save_load_bsr_from_triplets_cuda,
    devices=cuda_devices_with_graph_capture_allocation_and_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_save_load_bsr_set_from_triplets_padded_cuda",
    test_save_load_bsr_set_from_triplets_padded_cuda,
    devices=cuda_devices_with_graph_capture_allocation_and_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_save_load_bsr_axpy_mm_cuda",
    test_save_load_bsr_axpy_mm_cuda,
    devices=cuda_devices_with_graph_capture_allocation_and_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_save_load_bsr_mm_reuse_topology_cuda",
    test_save_load_bsr_mm_reuse_topology_cuda,
    devices=cuda_devices_with_graph_capture_allocation_and_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_capture_with_bsr_transpose",
    test_capture_with_bsr_transpose,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_capture_with_padded_bsr_transpose",
    test_capture_with_padded_bsr_transpose,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_capture_save_load_bsr_compress",
    test_capture_save_load_bsr_compress,
    devices=devices_with_graph_capture_allocation_and_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_capture_save_load_bsr_compress_skips_uncaptured_stream",
    test_capture_save_load_bsr_compress_skips_uncaptured_stream,
    devices=cuda_devices_with_graph_capture_allocation_and_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_save_load_skips_foreign_stream_launch",
    test_save_load_skips_foreign_stream_launch,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestApic,
    "test_save_load_skips_explicit_foreign_stream_launch",
    test_save_load_skips_explicit_foreign_stream_launch,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestApic,
    "test_save_load_skips_foreign_stream_adjoint_launch",
    test_save_load_skips_foreign_stream_adjoint_launch,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestApic,
    "test_save_load_skips_foreign_stream_record_cmd_launch",
    test_save_load_skips_foreign_stream_record_cmd_launch,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestApic,
    "test_save_load_skips_foreign_stream_memcpy",
    test_save_load_skips_foreign_stream_memcpy,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestApic,
    "test_save_load_skips_foreign_stream_memset",
    test_save_load_skips_foreign_stream_memset,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestApic,
    "test_save_load_skips_foreign_stream_memtile",
    test_save_load_skips_foreign_stream_memtile,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestApic,
    "test_save_load_skips_foreign_stream_strided_fill",
    test_save_load_skips_foreign_stream_strided_fill,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestApic,
    "test_save_load_skips_foreign_stream_reductions",
    test_save_load_skips_foreign_stream_reductions,
    devices=cuda_devices_with_graph_capture_allocation_and_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_save_load_skips_foreign_stream_bsr_from_triplets",
    test_save_load_skips_foreign_stream_bsr_from_triplets,
    devices=cuda_devices_with_graph_capture_allocation_and_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_save_load_skips_foreign_stream_bsr_transpose",
    test_save_load_skips_foreign_stream_bsr_transpose,
    devices=cuda_devices_with_graph_capture_allocation_and_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_save_load_keeps_forked_stream_ops",
    test_save_load_keeps_forked_stream_ops,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestApic,
    "test_save_load_skips_other_capture_launch",
    test_save_load_skips_other_capture_launch,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestApic,
    "test_save_load_foreign_stream_allocation_keeps_data",
    test_save_load_foreign_stream_allocation_keeps_data,
    devices=cuda_devices_with_graph_capture_allocation_and_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_foreign_stream_unsupported_ops_run_during_capture",
    test_foreign_stream_unsupported_ops_run_during_capture,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestApic,
    "test_save_load_capture_if_skips_foreign_stream_launch",
    test_save_load_capture_if_skips_foreign_stream_launch,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestApic,
    "test_save_load_keeps_explicit_capture_stream_launch",
    test_save_load_keeps_explicit_capture_stream_launch,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestApic,
    "test_save_load_capture_if_keeps_forked_stream_launch",
    test_save_load_capture_if_keeps_forked_stream_launch,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestApic,
    "test_save_load_capture_while_skips_foreign_stream_launch",
    test_save_load_capture_while_skips_foreign_stream_launch,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestApic,
    "test_save_load_skips_other_device_memcpy",
    test_save_load_skips_other_device_memcpy,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestApic,
    "test_capture_padded_bsr_transpose_rebuilds_offsets",
    test_capture_padded_bsr_transpose_rebuilds_offsets,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_save_load_padded_bsr_transpose_cuda_rebuild",
    test_save_load_padded_bsr_transpose_cuda_rebuild,
    devices=[d for d in devices if d.is_cuda],
)
add_function_test(
    TestApic,
    "test_save_load_padded_bsr_transpose_too_small",
    test_save_load_padded_bsr_transpose_too_small,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_apic_cpu_op_not_rejected_under_cuda_capture",
    test_apic_cpu_op_not_rejected_under_cuda_capture,
    devices=[d for d in devices if d.is_cuda],
)
add_function_test(
    TestApic,
    "test_apic_cpu_ops_scoped_to_capture_device",
    test_apic_cpu_ops_scoped_to_capture_device,
    devices=[d for d in devices if d.is_cuda],
)
add_function_test(
    TestApic,
    "test_save_load_capture_time_scratch_cuda",
    test_save_load_capture_time_scratch_cuda,
    devices=[d for d in devices if d.is_cuda],
)
add_function_test(
    TestApic,
    "test_apic_h2d_rejected_during_capture",
    test_apic_h2d_rejected_during_capture,
    devices=[d for d in devices if d.is_cuda],
)
add_function_test(
    TestApic,
    "test_apic_cuda_copy_gaps_rejected_during_capture",
    test_apic_cuda_copy_gaps_rejected_during_capture,
    devices=[d for d in devices if d.is_cuda],
)
add_function_test(TestApic, "test_capture_strided_fill", test_capture_strided_fill, devices=devices)
add_function_test(TestApic, "test_capture_strided_fill_dtypes", test_capture_strided_fill_dtypes, devices=devices)
add_function_test(TestApic, "test_capture_strided_fill_ndim", test_capture_strided_fill_ndim, devices=devices)
add_function_test(TestApic, "test_capture_indexed_fill", test_capture_indexed_fill, devices=devices)
add_function_test(
    TestApic,
    "test_capture_indexed_fill_computed_indices",
    test_capture_indexed_fill_computed_indices,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_capture_fill_negative_strides_rejected",
    test_capture_fill_negative_strides_rejected,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_apic_cuda_noncontiguous_fill_oversized_value_rejected",
    test_apic_cuda_noncontiguous_fill_oversized_value_rejected,
    devices=[d for d in devices if d.is_cuda],
)
add_function_test(
    TestApic,
    "test_capture_fill_struct_references_rejected",
    test_capture_fill_struct_references_rejected,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_capture_fill_handles",
    test_capture_fill_handles,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_capture_fill_struct_without_references",
    test_capture_fill_struct_without_references,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_apic_cuda_fill_other_device_not_recorded",
    test_apic_cuda_fill_other_device_not_recorded,
    devices=[d for d in devices if d.is_cuda],
)
add_function_test(
    TestApic,
    "test_apic_cuda_fill_under_other_device_recorded",
    test_apic_cuda_fill_under_other_device_recorded,
    devices=[d for d in devices if d.is_cuda],
)
add_function_test(
    TestApic,
    "test_apic_capture_while_body_raises_cleanup",
    test_apic_capture_while_body_raises_cleanup,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_apic_capture_if_body_raises_cleanup",
    test_apic_capture_if_body_raises_cleanup,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_apic_capture_resume_rejects_finished_graph",
    test_apic_capture_resume_rejects_finished_graph,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_save_load_array_reductions",
    test_save_load_array_reductions,
    devices=devices_with_graph_capture_allocation,
)
add_function_test(
    TestApic,
    "test_save_load_array_reduction_metadata",
    test_save_load_array_reduction_metadata,
    devices=devices_with_graph_capture_allocation,
)
add_function_test(
    TestApic,
    "test_capture_auto_register_unknown_pointer_cpu",
    test_capture_auto_register_unknown_pointer_cpu,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_save_load_auto_registered_native_pointer_cpu",
    test_save_load_auto_registered_native_pointer_cpu,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_capture_backward_kernel",
    test_capture_backward_kernel,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_capture_backward_consumes_y_grad",
    test_capture_backward_consumes_y_grad,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_capture_struct_with_array",
    test_capture_struct_with_array,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_capture_indexedarray",
    test_capture_indexedarray,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_capture_indexedarray_adjoint_pack",
    test_capture_indexedarray_adjoint_pack,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_capture_backward_retain_grad",
    test_capture_backward_retain_grad,
    devices=devices,
)
# Conditional / loop capture records APIC_OP_IF / APIC_OP_WHILE on both CPU
# (record-only) and CUDA (record-and-execute), and the loaded-graph rebuild
# reconstructs the conditional body sub-graphs on CUDA.
add_function_test(TestApic, "test_capture_if_cpu", test_capture_if_cpu, devices=devices)
add_function_test(TestApic, "test_capture_while_cpu", test_capture_while_cpu, devices=devices)
# CPU-only Graph branches: CUDA graph composition is covered by test_conditional_captures.py.
add_function_test(
    TestApic,
    "test_capture_if_graph_branch_retains_inner_cpu",
    test_capture_if_graph_branch_retains_inner_cpu,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_capture_if_mixed_graph_and_callable_branches_cpu",
    test_capture_if_mixed_graph_and_callable_branches_cpu,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_capture_graph_branch_nested_cpu",
    test_capture_graph_branch_nested_cpu,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_capture_rejects_conditional_graph_branch_cpu",
    test_capture_rejects_conditional_graph_branch_cpu,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_capture_graph_branch_save_rejected_cpu",
    test_capture_graph_branch_save_rejected_cpu,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_discarded_graph_branch_does_not_block_save_cpu",
    test_discarded_graph_branch_does_not_block_save_cpu,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_capture_if_rejects_unfinished_graph_branch_cpu",
    test_capture_if_rejects_unfinished_graph_branch_cpu,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_capture_if_rejects_loaded_graph_branch_cpu",
    test_capture_if_rejects_loaded_graph_branch_cpu,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_capture_if_rejects_cuda_graph_branch_cpu",
    test_capture_if_rejects_cuda_graph_branch_cpu,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestApic,
    "test_save_load_capture_if_cuda",
    test_save_load_capture_if_cuda,
    devices=[d for d in devices if d.is_cuda],
)
add_function_test(
    TestApic,
    "test_capture_distinct_modules_same_key",
    test_capture_distinct_modules_same_key,
    devices=devices,
)
add_function_test(
    TestApic,
    "test_save_load_distinct_modules_same_key",
    test_save_load_distinct_modules_same_key,
    devices=devices_with_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_end_recording_null_state_preserves_active",
    test_end_recording_null_state_preserves_active,
    devices=devices,
)
add_function_test(TestApic, "test_get_param_ptr", test_get_param_ptr, devices=devices_with_cuda_graph_module_load)
add_function_test(
    TestApic,
    "test_capture_save_aborts_on_mesh_registration_failure",
    test_capture_save_aborts_on_mesh_registration_failure,
    devices=devices_with_cuda_graph_module_load,
)
add_function_test(
    TestApic,
    "test_capture_save_aborts_on_region_snapshot_failure",
    test_capture_save_aborts_on_region_snapshot_failure,
    devices=devices_with_cuda_graph_module_load,
)


add_function_test(
    TestApic,
    "test_save_load_block_dependent_static_kernel",
    test_save_load_block_dependent_static_kernel,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
