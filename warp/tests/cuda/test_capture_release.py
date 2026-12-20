# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for resources released while a CUDA graph capture is in progress."""

import contextlib
import ctypes
import gc
import os
import sys
import tempfile
import threading
import time
import unittest
import weakref

import numpy as np

import warp as wp
from warp.tests.unittest_utils import *


class _SecondaryContext:
    """A second CUDA context on the same GPU, used as a distinct Warp device."""

    def __init__(self, device):
        core = wp._src.context.runtime.core
        self.context = core.wp_cuda_context_create(device.ordinal)
        if not self.context:
            raise RuntimeError(f"Failed to create a CUDA context on {device}")
        # creating a context pushes it; setting the previous one instead would leave an extra stack entry
        core.wp_cuda_context_pop_current()
        self.alias = f"{device.alias}_capture_release_test"
        self.device = wp.map_cuda_device(self.alias, self.context)

    def close(self, synchronize=True):
        if synchronize:
            wp.synchronize()
        wp.unmap_cuda_device(self.alias)
        # release the device's default stream while its context is still alive
        self.device = None
        gc.collect()
        wp._src.context.runtime.core.wp_cuda_context_destroy(self.context)


def _capture_while_releasing(device, resources):
    """Capture a fill on ``device`` and clear ``resources`` while the capture is in progress."""
    dst = wp.ones(4, dtype=float, device=device)
    # unlike wp.ScopedCapture, leave the current device as the capture left it
    device.make_current()

    wp.capture_begin(device, force_module_load=False)
    try:
        dst.zero_()
        resources.clear()
        gc.collect()
    finally:
        graph = wp.capture_end(device)

    return dst, graph


def _graph_mem(device):
    core = wp._src.context.runtime.core
    core.wp_cuda_device_graph_mem_trim(device.ordinal)
    return core.wp_cuda_device_get_graph_mem_current(device.ordinal)


def _drain_graph_destroy_callbacks(test, device, graph_mem):
    """End captures until graph memory drops below ``graph_mem``, checking the current device after each."""
    # graph-destroy callbacks arrive asynchronously on a CUDA thread
    deadline = time.monotonic() + 10.0
    while True:
        _capture_while_releasing(device, [])
        test.assertEqual(wp.get_device("cuda"), device)
        if _graph_mem(device) < graph_mem:
            return
        if time.monotonic() > deadline:
            test.fail("graph-destroy callback was not processed")
        time.sleep(0.01)


def test_pinned_array_del_during_capture(test, device):
    """Releasing a pinned host array during capture must not invalidate the capture."""
    with wp.ScopedDevice(device):
        resources = [wp.zeros(1024, dtype=float, device="cpu", pinned=True)]
        dst, graph = _capture_while_releasing(device, resources)

        wp.capture_launch(graph)
        np.testing.assert_array_equal(dst.numpy(), np.zeros(4, dtype=np.float32))


def test_loaded_graph_del_during_capture(test, device):
    """Releasing a graph loaded by ``wp.capture_load()`` during capture must not invalidate the capture."""
    with wp.ScopedDevice(device), tempfile.TemporaryDirectory() as tmpdir:
        values = wp.zeros(4, dtype=wp.uint8, device=device)
        with wp.ScopedCapture(device, apic=True, force_module_load=False) as apic_capture:
            values.zero_()
        path = os.path.join(tmpdir, "graph")
        wp.capture_save(apic_capture.graph, path, outputs={"values": values})

        resources = [wp.capture_load(path, device=device)]
        # build the CUDA graph and its executable, so they are released too
        wp.capture_launch(resources[0])
        dst, graph = _capture_while_releasing(device, resources)

        wp.capture_launch(graph)
        np.testing.assert_array_equal(dst.numpy(), np.zeros(4, dtype=np.float32))


def test_invalid_free_during_capture_reports_error(test, device):
    """A deferred stream-ordered free of an invalid pointer must report an error when the capture ends."""
    if sys.platform == "win32":
        test.skipTest("Skipping test on Windows due to unreliable stderr capture")

    core = wp._src.context.runtime.core
    # with unified addressing, a host address is never a device allocation
    host_buffer = ctypes.create_string_buffer(1024)

    def free_invalid(during_capture):
        stderr = StdErrCapture()
        stderr.begin()
        try:
            with wp.ScopedCapture(device, force_module_load=False) if during_capture else contextlib.nullcontext():
                core.wp_free_device_async(device.context, ctypes.addressof(host_buffer), None)
            # clear the error, so it does not surface in later tests
            core.wp_cuda_context_check(device.context)
        finally:
            output = stderr.end()
        return output

    # not every driver validates the pointer, e.g. on Windows with a Blackwell GPU
    if "invalid argument" not in free_invalid(during_capture=False):
        test.skipTest("The driver does not report invalid stream-ordered frees")
    test.assertIn("invalid argument", free_invalid(during_capture=True))

    # Warp must leave queued frees alone until an external owner ends a failed capture.
    driver = _load_cuda_driver()
    if driver is None:
        test.skipTest("CUDA driver library not found")
    driver.cuStreamBeginCapture_v2.argtypes = [ctypes.c_void_p, ctypes.c_int]
    driver.cuStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    with wp.ScopedDevice(device):
        stream = wp.get_stream(device)
        test.assertEqual(driver.cuStreamBeginCapture_v2(stream.cuda_stream, int(wp.CaptureMode.THREAD_LOCAL)), 0)
        stderr = StdErrCapture()
        stderr.begin()
        try:
            wp.capture_begin(stream=stream, external=True, force_module_load=False)
            core.wp_free_device_async(device.context, ctypes.addressof(host_buffer), None)
            test.assertFalse(core.wp_cuda_context_synchronize(device.context))
            with test.assertRaisesRegex(RuntimeError, "CUDA graph capture failed"):
                wp.capture_end(stream=stream)
            test.assertTrue(stream.is_capturing)
        finally:
            graph = ctypes.c_void_p()
            ended = driver.cuStreamEndCapture(stream.cuda_stream, ctypes.byref(graph))
            core.wp_cuda_context_check(device.context)
            stderr.end()
        test.assertNotEqual(ended, 0)
        test.assertFalse(graph.value)

        stderr.begin()
        try:
            wp.synchronize_device(device)
            core.wp_cuda_context_check(device.context)
        finally:
            output = stderr.end()
        test.assertIn("invalid argument", output)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_external_failed_capture_reclaims_callback_backing(test, device):
    """Release callback backing after Warp detaches from a failed external capture."""
    driver = _load_cuda_driver()
    if driver is None:
        test.skipTest("CUDA driver library not found")
    driver.cuStreamBeginCapture_v2.argtypes = [ctypes.c_void_p, ctypes.c_int]
    driver.cuStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    core = wp._src.context.runtime.core

    with wp.ScopedDevice(device), wp.ScopedStream(wp.Stream(device), sync_enter=False):
        stream = wp.get_stream(device)
        condition = wp.ones(1, dtype=wp.int32, device=device)
        wp.synchronize_device(device)
        baseline = wp.get_mempool_used_mem_current(device)
        resources = []

        def allocate():
            resources.append(wp.zeros(65536, dtype=wp.float32, device=device))

        test.assertEqual(driver.cuStreamBeginCapture_v2(stream.cuda_stream, int(wp.CaptureMode.THREAD_LOCAL)), 0)
        try:
            wp.capture_begin(stream=stream, external=True, force_module_load=False)
            wp.capture_if(condition, on_true=allocate)
            with suppress_native_error_output():
                test.assertFalse(core.wp_cuda_context_synchronize(device.context))
                with test.assertRaisesRegex(RuntimeError, "CUDA graph capture failed"):
                    wp.capture_end(stream=stream)
            test.assertTrue(stream.is_capturing)
            resources.clear()
        finally:
            graph = ctypes.c_void_p()
            ended = driver.cuStreamEndCapture(stream.cuda_stream, ctypes.byref(graph))
            with suppress_native_error_output():
                core.wp_cuda_context_check(device.context)
        test.assertNotEqual(ended, 0)
        test.assertFalse(graph.value)
        wp.synchronize_device(device)
        test.assertLessEqual(wp.get_mempool_used_mem_current(device), baseline)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_duplicate_capture_inside_conditional(test, device):
    """A conditional body belongs to its parent capture even though it has a different capture ID."""
    with wp.ScopedDevice(device):
        condition = wp.ones(1, dtype=wp.int32, device=device)
        value = wp.ones(1, device=device)

        def body():
            with suppress_native_error_output(), test.assertRaisesRegex(RuntimeError, "already registered with Warp"):
                wp.capture_begin(device, external=True, force_module_load=False)
            value.zero_()

        with wp.ScopedCapture(device, force_module_load=False) as capture:
            wp.capture_if(condition, on_true=body)
        wp.capture_launch(capture.graph)
        test.assertEqual(value.numpy()[0], 0.0)


def test_release_other_device_during_capture_keeps_current_device(test, device):
    """Releasing another device's resources during capture must not change the current device."""
    other = _SecondaryContext(device)
    try:
        with wp.ScopedDevice(device):
            # all deferred releases share one drain, so a single resource covers it
            resources = [wp.zeros(1024, dtype=float, device=other.device)]
            _capture_while_releasing(device, resources)
            test.assertEqual(wp.get_device("cuda"), device)
    finally:
        other.close()


def test_multi_device_graph_release_keeps_current_device(test, device):
    """Destroying a graph that owns another device's allocation must not change the current device."""
    other = _SecondaryContext(device)
    try:
        with wp.ScopedDevice(device):
            main_stream = wp.Stream(device)
            other_stream = wp.Stream(other.device)
            with wp.ScopedCapture(stream=main_stream, force_module_load=False) as capture:
                other_stream.wait_stream(main_stream)
                with wp.ScopedStream(other_stream, sync_enter=False):
                    graph_alloc = wp.zeros(4, dtype=float, device=other.device)
                main_stream.wait_stream(other_stream)
            wp.capture_launch(capture.graph, stream=main_stream)
            wp.synchronize()

            # the graph now owns the allocation and frees it from a graph-destroy callback
            resources = [capture.graph]
            del capture, graph_alloc, other_stream
            graph_mem = _graph_mem(device)
            _capture_while_releasing(device, resources)
            test.assertEqual(wp.get_device("cuda"), device)

            _drain_graph_destroy_callbacks(test, device, graph_mem)
    finally:
        other.close()


_CU_HOST_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_graph_destroyed = threading.Event()


# module-level, so it outlives any graph it is attached to
@_CU_HOST_FN
def _on_graph_destroyed(_user_data):
    _graph_destroyed.set()


def _load_cuda_driver():
    try:
        driver = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    except OSError:
        return None
    driver.cuUserObjectCreate.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        _CU_HOST_FN,
        ctypes.c_uint,
        ctypes.c_uint,
    ]
    driver.cuUserObjectCreate.restype = ctypes.c_int
    driver.cuGraphRetainUserObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint]
    driver.cuGraphRetainUserObject.restype = ctypes.c_int
    return driver


def _notify_graph_destroyed(test, driver, graph):
    """Set ``_graph_destroyed`` when ``graph`` is destroyed."""
    user_object = ctypes.c_void_p()
    no_destructor_sync = 1
    test.assertEqual(
        driver.cuUserObjectCreate(ctypes.byref(user_object), None, _on_graph_destroyed, 1, no_destructor_sync), 0
    )
    move = 1
    test.assertEqual(driver.cuGraphRetainUserObject(graph, user_object, 1, move), 0)


@wp.kernel(module="unique")
def check_thread_index():
    wp.expect_eq(wp.tid(), 0)


def test_unmap_releases_retired_external_module(test, device):
    """An external graph can be destroyed before or after its CUDA device is unmapped."""
    driver = _load_cuda_driver()
    if driver is None:
        test.skipTest("CUDA driver library not found")
    driver.cuStreamBeginCapture_v2.argtypes = [ctypes.c_void_p, ctypes.c_int]
    driver.cuStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    driver.cuGraphDestroy.argtypes = [ctypes.c_void_p]
    driver.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]

    for unmap_at in ("before_destroy", "after_destroy", "during_capture"):
        with test.subTest(unmap_at=unmap_at):
            _check_external_module_unmap(test, driver, device, unmap_at)


def _check_external_module_unmap(test, driver, device, unmap_at):
    core = wp._src.context.runtime.core
    other = _SecondaryContext(device)
    graph = ctypes.c_void_p()
    unmapped = False
    try:
        with wp.ScopedDevice(other.device):
            stream = wp.get_stream(other.device)
            module = check_thread_index.module
            wp.load_module(module=module, device=other.device)
            ref = weakref.ref(module.execs[(other.context, module.options["block_dim"])])
            test.assertEqual(driver.cuStreamBeginCapture_v2(stream.cuda_stream, 2), 0)
            try:
                with wp.ScopedCapture(stream=stream, external=True, force_module_load=False):
                    with test.assertRaisesRegex(RuntimeError, "while graph capture is active"):
                        wp.unmap_cuda_device(other.alias)
                    wp.launch(check_thread_index, dim=1, stream=stream)
            finally:
                test.assertEqual(driver.cuStreamEndCapture(stream.cuda_stream, ctypes.byref(graph)), 0)
            module.unload()
            if unmap_at == "before_destroy":
                wp.unmap_cuda_device(other.alias)
                unmapped = True
            test.assertIsNotNone(ref())
            pending = core.wp_cuda_pop_destroyed_external_captures(None, 0)
            test.assertEqual(driver.cuGraphDestroy(graph), 0)
            graph = None
            del stream
            deadline = time.monotonic() + 10.0
            while core.wp_cuda_pop_destroyed_external_captures(None, 0) <= pending:
                if time.monotonic() > deadline:
                    test.fail("CUDA did not report graph destruction")
                time.sleep(0.01)
    finally:
        if graph:
            driver.cuGraphDestroy(graph)
        if unmapped:
            # External owners don't call Warp's context destruction helper.
            test.assertEqual(driver.cuCtxDestroy_v2(other.context), 0)
        elif unmap_at == "during_capture":
            # The capture defers the module unload until after context destruction.
            dst = wp.ones(4, device=device)
            with wp.ScopedCapture(device, force_module_load=False, capture_mode=wp.CaptureMode.RELAXED):
                dst.zero_()
                wp.unmap_cuda_device(other.alias)
                test.assertEqual(driver.cuCtxDestroy_v2(other.context), 0)
        else:
            other.close(synchronize=False)

    if unmapped:
        # The driver has already freed the module when Warp sees the token.
        current = core.wp_cuda_context_get_current()
        wp.synchronize()
        test.assertEqual(core.wp_cuda_context_get_current(), current)
    test.assertIsNone(ref())

    if unmapped and device.is_mempool_enabled:
        # An in-capture free queries every registered stream, including any
        # stale handles left behind by the unmapped device.
        stderr = StdErrCapture()
        stderr.begin()
        try:
            with wp.ScopedCapture(device, force_module_load=False):
                scratch = wp.zeros(4, device=device)
                del scratch
        finally:
            output = stderr.end()
        test.assertNotIn("Warp CUDA error", output)


def test_capture_end_defers_module_unload(test, device):
    """An unload can wait for GPU work that needs the callback lock to make progress."""
    driver = _load_cuda_driver()
    if driver is None:
        test.skipTest("CUDA driver library not found")
    driver.cuLaunchHostFunc.argtypes = [ctypes.c_void_p, _CU_HOST_FN, ctypes.c_void_p]
    capture_ended = threading.Event()
    timed_out = threading.Event()

    @_CU_HOST_FN
    def wait_for_capture(_):
        if not capture_ended.wait(timeout=10.0):
            timed_out.set()

    with wp.ScopedDevice(device):
        stream = wp.Stream(device)
        scratch = wp.zeros(4, device=device)
        wp.load_module(module=check_thread_index.module, device=device)
        wp.synchronize_device(device)
        test.assertEqual(driver.cuLaunchHostFunc(stream.cuda_stream, wait_for_capture, None), 0)
        try:
            wp.launch(check_thread_index, dim=1, stream=stream)
            with wp._src.context._defer_external_capture_releases():
                with wp.ScopedCapture(device, force_module_load=False):
                    scratch.zero_()
                    check_thread_index.module.unload()
                capture_ended.set()
        finally:
            capture_ended.set()
            wp.synchronize_stream(stream)
        test.assertFalse(timed_out.is_set(), "Module unload blocked capture end")


def test_destroyed_context_discards_queued_releases(test, device, external=False):
    """Releases still queued when their context is destroyed must be dropped, except those the context does not own."""
    driver = _load_cuda_driver()
    if driver is None:
        test.skipTest("CUDA driver library not found")

    other = _SecondaryContext(device)
    closed = False
    try:
        with wp.ScopedDevice(device):
            graph_dst = wp.zeros(4, dtype=float, device=other.device)
            with wp.ScopedCapture(other.device, force_module_load=False) as other_capture:
                graph_dst.zero_()
            _graph_destroyed.clear()
            _notify_graph_destroyed(test, driver, other_capture.graph.graph)

            # stream-ordered memory belongs to the device's memory pool, which outlives the context
            pool_bytes = 64 * 1024 * 1024
            pool_array = wp.empty(pool_bytes // 4, dtype=float, device=other.device)
            resources = [pool_array, graph_dst, other_capture.graph]
            del pool_array, graph_dst, other_capture
            wp.synchronize_device(other.device)
            pool_mem = wp.get_mempool_used_mem_current(device) if wp.is_mempool_enabled(other.device) else None

            dst = wp.ones(4, dtype=float, device=device)
            stderr = StdErrCapture()
            stderr.begin()
            try:
                # relaxed, so destroying the context does not invalidate the capture
                with wp.ScopedCapture(device, force_module_load=False, capture_mode=wp.CaptureMode.RELAXED):
                    dst.zero_()
                    resources.clear()
                    gc.collect()
                    if external:
                        driver.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
                        wp.unmap_cuda_device(other.alias)
                        test.assertEqual(driver.cuCtxDestroy_v2(other.context), 0)
                    else:
                        other.close(synchronize=False)
                    closed = True
            finally:
                output = stderr.end()
            test.assertEqual(output, "")
            if pool_mem is not None:
                wp.synchronize_device(device)
                test.assertLessEqual(wp.get_mempool_used_mem_current(device), pool_mem - pool_bytes)
            # the destroy callback runs asynchronously on a CUDA thread
            test.assertTrue(_graph_destroyed.wait(timeout=10.0))
    finally:
        if not closed:
            other.close()


class TestCaptureRelease(unittest.TestCase):
    pass


devices = get_selected_cuda_test_devices()
# these tests allocate during capture
mempool_devices = get_selected_cuda_test_devices_with_mempool()

add_function_test(
    TestCaptureRelease, "test_pinned_array_del_during_capture", test_pinned_array_del_during_capture, devices=devices
)
add_function_test(
    TestCaptureRelease, "test_loaded_graph_del_during_capture", test_loaded_graph_del_during_capture, devices=devices
)
add_function_test(
    TestCaptureRelease,
    "test_invalid_free_during_capture_reports_error",
    test_invalid_free_during_capture_reports_error,
    devices=mempool_devices,
)
add_function_test(
    TestCaptureRelease,
    "test_duplicate_capture_inside_conditional",
    test_duplicate_capture_inside_conditional,
    devices=devices,
)
add_function_test(
    TestCaptureRelease,
    "test_external_failed_capture_reclaims_callback_backing",
    test_external_failed_capture_reclaims_callback_backing,
    devices=mempool_devices,
)
add_function_test(
    TestCaptureRelease,
    "test_release_other_device_during_capture_keeps_current_device",
    test_release_other_device_during_capture_keeps_current_device,
    devices=devices,
)
add_function_test(
    TestCaptureRelease,
    "test_multi_device_graph_release_keeps_current_device",
    test_multi_device_graph_release_keeps_current_device,
    devices=mempool_devices,
)
add_function_test(
    TestCaptureRelease,
    "test_unmap_releases_retired_external_module",
    test_unmap_releases_retired_external_module,
    devices=devices,
)
add_function_test(
    TestCaptureRelease, "test_capture_end_defers_module_unload", test_capture_end_defers_module_unload, devices=devices
)
add_function_test(
    TestCaptureRelease,
    "test_destroyed_context_discards_queued_releases",
    test_destroyed_context_discards_queued_releases,
    devices=devices,
)
add_function_test(
    TestCaptureRelease,
    "test_externally_destroyed_context_discards_queued_releases",
    test_destroyed_context_discards_queued_releases,
    devices=devices,
    external=True,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
