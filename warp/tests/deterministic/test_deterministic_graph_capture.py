# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import ctypes
import gc
import sys
import time
import unittest

import numpy as np

import warp as wp
import warp.tests.deterministic.test_deterministic_counter as counter_module
import warp.tests.deterministic.test_deterministic_scatter as scatter_module
from warp.tests.cuda.test_capture_release import _SecondaryContext
from warp.tests.deterministic.common import DeterministicTestBase, cuda_devices
from warp.tests.deterministic.test_deterministic_counter import counter_kernel, indexed_counter_kernel
from warp.tests.deterministic.test_deterministic_scatter import (
    _det_closure_transform_a,
    _make_deterministic_closure_kernel,
    func_scatter_add_kernel,
    scatter_add_kernel,
    sliced_2d_atomic_add_kernel,
    vec3_atomic_minmax_kernel,
)
from warp.tests.test_allocator import CountingAllocator
from warp.tests.unittest_utils import add_function_test


def _load_capture_modules(device, *kernels):
    for kernel in kernels:
        wp.load_module(module=kernel.module, device=device)


def test_record_cmd_deterministic_launch(test, device):
    """Verify ``record_cmd=True`` works for deterministic CUDA launches."""
    n = 128
    out_size = 8
    rng = np.random.default_rng(19)

    data_np = rng.random(n, dtype=np.float32)
    indices_np = rng.integers(0, out_size, size=n, dtype=np.int32)

    data = wp.array(data_np, dtype=wp.float32, device=device)
    indices = wp.array(indices_np, dtype=wp.int32, device=device)
    output = wp.zeros(out_size, dtype=wp.float32, device=device)

    cmd = wp.launch(
        scatter_add_kernel,
        dim=n,
        inputs=[data, indices],
        outputs=[output],
        device=device,
        record_cmd=True,
    )

    np.testing.assert_array_equal(output.numpy(), np.zeros(out_size, dtype=np.float32))

    cmd.launch()
    expected = output.numpy().copy()

    output_2 = wp.zeros(out_size, dtype=wp.float32, device=device)
    cmd.set_param_by_name("output", output_2)
    cmd.launch()

    np.testing.assert_array_equal(output_2.numpy(), expected)

    output_3 = wp.zeros(out_size, dtype=wp.float32, device=device)
    with test.assertRaisesRegex(wp.WarpDeterminismError, "raw ctypes"):
        cmd.set_param_by_name_from_ctype("output", output_3.__ctype__())

    cmd.set_param_by_name("output", output_3)
    cmd.launch()

    np.testing.assert_array_equal(output_3.numpy(), expected)

    alias = wp.array(ptr=output_3.ptr, shape=out_size, dtype=wp.int32, device=device)
    with test.assertRaisesRegex(wp.WarpDeterminismError, "raw ctypes"):
        cmd.set_param_by_name_from_ctype("dest_indices", alias.__ctype__())
    cmd.set_dim(out_size)
    output_3.zero_()
    cmd.set_param_by_name("dest_indices", alias)
    with test.assertRaisesRegex(wp.WarpDeterminismError, "overlaps argument 'dest_indices'"):
        cmd.launch()
    np.testing.assert_array_equal(output_3.numpy(), np.zeros(out_size))


def _capture_driver(test):
    try:
        driver = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
    except OSError:
        test.skipTest("CUDA driver library is unavailable")

    driver.cuStreamBeginCapture_v2.argtypes = [ctypes.c_void_p, ctypes.c_int]
    driver.cuStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    driver.cuGraphDestroy.argtypes = [ctypes.c_void_p]
    return driver


def test_external_capture_releases_deterministic_buffers(test, device):
    """Repeated external captures must release scratch without a Warp device sync."""
    if not device.is_mempool_supported:
        test.skipTest("Requires CUDA memory pool support")
    driver = _capture_driver(test)
    _check_external_capture_buffers(test, driver, device, device)
    peer = next((d for d in cuda_devices if d.ordinal != device.ordinal), None)
    if peer is not None:
        _check_external_capture_buffers(test, driver, device, peer)


def test_external_capture_custom_allocator_unmap(test, device):
    """Keep the original context mapped until the custom allocator releases its scratch."""
    driver = _capture_driver(test)
    other = _SecondaryContext(device)
    try:
        _check_custom_capture_buffers(test, driver, other.device)
    finally:
        scatter_add_kernel.module.unload()
        other.close()


def _scatter_launcher(device, stream):
    n = 1 << 16
    data = wp.ones(n, dtype=wp.float32, device=device)
    indices = wp.zeros(n, dtype=wp.int32, device=device)
    output = wp.zeros(1, dtype=wp.float32, device=device)

    def launch():
        wp.launch(scatter_add_kernel, dim=n, inputs=[data, indices], outputs=[output], stream=stream)

    launch()
    wp.synchronize_device(device)
    return launch


def _check_custom_capture_buffers(test, driver, device):
    allocator = CountingAllocator(device)
    with wp.ScopedDevice(device):
        stream = wp.get_stream(device)
        launch = _scatter_launcher(device, stream)
        graph = ctypes.c_void_p()
        test.assertEqual(driver.cuStreamBeginCapture_v2(stream.cuda_stream, 2), 0)
        try:
            try:
                with wp.ScopedCapture(stream=stream, external=True, force_module_load=False):
                    with wp.ScopedAllocator(device, allocator):
                        launch()
            finally:
                test.assertEqual(driver.cuStreamEndCapture(stream.cuda_stream, ctypes.byref(graph)), 0)
            test.assertGreater(allocator.alloc_count, 0)
            with test.assertRaisesRegex(RuntimeError, "custom allocator buffers"):
                wp.unmap_cuda_device(device.alias)
            test.assertIs(wp.get_device(device.alias), device)
            test.assertEqual(allocator.dealloc_count, 0)
        finally:
            if graph:
                test.assertEqual(driver.cuGraphDestroy(graph), 0)

        deadline = time.monotonic() + 10.0
        while True:
            wp.synchronize_device(device)
            if allocator.dealloc_count == allocator.alloc_count:
                break
            if time.monotonic() > deadline:
                test.fail("Custom allocator buffers were not released")
            time.sleep(0.01)


def _check_external_capture_buffers(test, driver, device, root):
    with wp.ScopedDevice(device), wp.ScopedMempool(device, enable=True):
        stream = wp.get_stream(device)
        root_stream = wp.get_stream(root)
        launch = _scatter_launcher(device, stream)
        baseline = wp.get_mempool_used_mem_current(device)
        core = wp._src.context.runtime.core
        samples = []
        # A caller can keep the Python scopes after destroying the CUDA graphs.
        scopes = []
        for _ in range(4):
            graph = ctypes.c_void_p()
            with wp.ScopedDevice(root):
                test.assertEqual(driver.cuStreamBeginCapture_v2(root_stream.cuda_stream, 1), 0)
                try:
                    with wp.ScopedCapture(stream=root_stream, external=True, force_module_load=False) as scope:
                        scopes.append(scope)
                        if root != device:
                            stream.wait_stream(root_stream)
                        launch()
                        if root != device:
                            root_stream.wait_stream(stream)
                finally:
                    result = driver.cuStreamEndCapture(root_stream.cuda_stream, ctypes.byref(graph))
                    pending = core.wp_cuda_pop_destroyed_external_captures(None, 0)
                    if graph:
                        test.assertEqual(driver.cuGraphDestroy(graph), 0)
                    test.assertEqual(result, 0)

            deadline = time.monotonic() + 10.0
            while core.wp_cuda_pop_destroyed_external_captures(None, 0) <= pending:
                if time.monotonic() > deadline:
                    test.fail("CUDA did not report graph destruction")
                time.sleep(0.01)
            # Let CUDA finish the frees without asking Warp to drain its queues.
            test.assertEqual(driver.cuCtxSynchronize(), 0)
            samples.append(wp.get_mempool_used_mem_current(device) - baseline)
        wp.synchronize_device(device)
        test.assertGreater(samples[0], 0)
        test.assertLessEqual(max(samples[1:]), samples[0], samples)


def test_graph_capture_deterministic_launch(test, device):
    """Verify deterministic scatter launches can be captured and replayed."""
    n = 256
    rng = np.random.default_rng(29)
    data_np = rng.random(n, dtype=np.float32)
    indices_np = rng.integers(0, 8, size=n, dtype=np.int32)

    data = wp.array(data_np, dtype=wp.float32, device=device)
    indices = wp.array(indices_np, dtype=wp.int32, device=device)
    output = wp.zeros(8, dtype=wp.float32, device=device)

    _load_capture_modules(device, scatter_add_kernel)
    wp.launch(scatter_add_kernel, dim=n, inputs=[data, indices], outputs=[output], device=device)
    output.zero_()

    with wp.ScopedCapture(device, force_module_load=False) as capture:
        wp.launch(scatter_add_kernel, dim=n, inputs=[data, indices], outputs=[output], device=device)

    test.assertGreater(len(capture.graph._deterministic_buffer_refs), 0)
    test.assertTrue(any(getattr(ref, "dtype", None) is wp.uint8 for ref in capture.graph._deterministic_buffer_refs))
    gc.collect()

    wp.capture_launch(capture.graph)
    first = output.numpy().copy()

    output.zero_()
    wp.capture_launch(capture.graph)
    second = output.numpy().copy()

    np.testing.assert_array_equal(first, second)


def test_graph_capture_sliced_array(test, device):
    """Verify deterministic sliced-array atomics can be captured and replayed."""
    # The graph suite enables run-to-run deterministic mode for the module that
    # defines the sliced-array kernel.
    test.assertEqual(wp.get_module_options(module=scatter_module)["deterministic"], wp.DeterministicMode.RUN_TO_RUN)

    n = 256
    rows, cols = 8, 8
    rng = np.random.default_rng(201)

    data_np = rng.random(n, dtype=np.float32)
    row_np = rng.integers(0, rows, size=n, dtype=np.int32)
    col_np = rng.integers(0, cols, size=n, dtype=np.int32)

    data = wp.array(data_np, dtype=wp.float32, device=device)
    row_idx = wp.array(row_np, dtype=wp.int32, device=device)
    col_idx = wp.array(col_np, dtype=wp.int32, device=device)
    output = wp.zeros(shape=(rows, cols), dtype=wp.float32, device=device)

    _load_capture_modules(device, sliced_2d_atomic_add_kernel)
    wp.launch(sliced_2d_atomic_add_kernel, dim=n, inputs=[data, row_idx, col_idx], outputs=[output], device=device)
    output.zero_()

    with wp.ScopedCapture(device, force_module_load=False) as capture:
        wp.launch(sliced_2d_atomic_add_kernel, dim=n, inputs=[data, row_idx, col_idx], outputs=[output], device=device)

    wp.capture_launch(capture.graph)
    first = output.numpy().copy()

    output.zero_()
    wp.capture_launch(capture.graph)
    second = output.numpy().copy()

    np.testing.assert_array_equal(first, second)


def test_graph_capture_deterministic_closure_kernel(test, device):
    """Verify deterministic closure kernels can be captured and replayed."""
    kernel = _make_deterministic_closure_kernel(_det_closure_transform_a)

    n = 256
    rng = np.random.default_rng(31)
    data_np = rng.random(n, dtype=np.float32)
    data = wp.array(data_np, dtype=wp.float32, device=device)
    output = wp.zeros(8, dtype=wp.float32, device=device)

    _load_capture_modules(device, kernel)
    wp.launch(kernel, dim=n, inputs=[data], outputs=[output], device=device)
    output.zero_()

    with wp.ScopedCapture(device, force_module_load=False) as capture:
        wp.launch(kernel, dim=n, inputs=[data], outputs=[output], device=device)

    wp.capture_launch(capture.graph)
    first = output.numpy().copy()

    output.zero_()
    wp.capture_launch(capture.graph)
    second = output.numpy().copy()

    np.testing.assert_array_equal(first, second)


def test_graph_capture_deterministic_func_kernel(test, device):
    """Verify deterministic ``@wp.func`` atomics remain capture-safe."""
    n = 256
    rng = np.random.default_rng(76)
    data_np = rng.random(n, dtype=np.float32)
    indices_np = rng.integers(0, 8, size=n, dtype=np.int32)

    data = wp.array(data_np, dtype=wp.float32, device=device)
    indices = wp.array(indices_np, dtype=wp.int32, device=device)
    output = wp.zeros(8, dtype=wp.float32, device=device)

    _load_capture_modules(device, func_scatter_add_kernel)
    wp.launch(func_scatter_add_kernel, dim=n, inputs=[data, indices], outputs=[output], device=device)
    output.zero_()

    with wp.ScopedCapture(device, force_module_load=False) as capture:
        wp.launch(func_scatter_add_kernel, dim=n, inputs=[data, indices], outputs=[output], device=device)

    wp.capture_launch(capture.graph)
    first = output.numpy().copy()

    output.zero_()
    wp.capture_launch(capture.graph)
    second = output.numpy().copy()

    np.testing.assert_array_equal(first, second)


def test_graph_capture_vec3_atomic_minmax(test, device):
    """Verify composite deterministic reductions remain capture-safe."""
    n = 512
    rng = np.random.default_rng(70)
    points_np = rng.standard_normal((n, 3), dtype=np.float32)
    points = wp.array(points_np, dtype=wp.vec3, device=device)

    out_min = wp.empty(1, dtype=wp.vec3, device=device)
    out_max = wp.empty(1, dtype=wp.vec3, device=device)
    min_init = wp.vec3(np.inf, np.inf, np.inf)
    max_init = wp.vec3(-np.inf, -np.inf, -np.inf)

    out_min.fill_(min_init)
    out_max.fill_(max_init)
    _load_capture_modules(device, vec3_atomic_minmax_kernel)
    wp.launch(vec3_atomic_minmax_kernel, dim=n, inputs=[points], outputs=[out_min, out_max], device=device)
    out_min.fill_(min_init)
    out_max.fill_(max_init)

    with wp.ScopedCapture(device, force_module_load=False) as capture:
        wp.launch(vec3_atomic_minmax_kernel, dim=n, inputs=[points], outputs=[out_min, out_max], device=device)

    wp.capture_launch(capture.graph)
    first_min = out_min.numpy().copy()
    first_max = out_max.numpy().copy()

    out_min.fill_(min_init)
    out_max.fill_(max_init)
    wp.capture_launch(capture.graph)
    second_min = out_min.numpy().copy()
    second_max = out_max.numpy().copy()

    np.testing.assert_array_equal(first_min, second_min)
    np.testing.assert_array_equal(first_max, second_max)


def test_graph_capture_consumed_return_counter(test, device):
    """Verify consumed-return atomic counters can be captured and replayed."""
    n = 64
    rng = np.random.default_rng(202)
    data_np = rng.random(n, dtype=np.float32)

    data = wp.array(data_np, dtype=wp.float32, device=device)
    counter = wp.zeros(1, dtype=wp.int32, device=device)
    output = wp.zeros(n, dtype=wp.float32, device=device)

    _load_capture_modules(device, counter_kernel)
    wp.launch(counter_kernel, dim=n, inputs=[data, counter], outputs=[output], device=device)
    counter.zero_()
    output.zero_()

    with wp.ScopedCapture(device, force_module_load=False) as capture:
        wp.launch(counter_kernel, dim=n, inputs=[data, counter], outputs=[output], device=device)

    wp.capture_launch(capture.graph)
    first_count = counter.numpy().copy()
    first = output.numpy().copy()

    counter.zero_()
    output.zero_()
    wp.capture_launch(capture.graph)
    second_count = counter.numpy().copy()
    second = output.numpy().copy()

    np.testing.assert_array_equal(first_count, second_count)
    np.testing.assert_array_equal(first, second)


def test_graph_capture_indexed_counter(test, device):
    """Verify data-dependent consumed-return counters can be captured and replayed."""
    n = 64
    bin_count = 4
    bins_np = (np.arange(n, dtype=np.int32) * 7) % bin_count
    values_np = np.arange(n, dtype=np.int32)

    values = wp.array(values_np, dtype=wp.int32, device=device)
    bins = wp.array(bins_np, dtype=wp.int32, device=device)
    counter = wp.zeros(bin_count, dtype=wp.int32, device=device)
    output = wp.full((bin_count, n), value=-1, dtype=wp.int32, device=device)

    _load_capture_modules(device, indexed_counter_kernel)
    wp.launch(indexed_counter_kernel, dim=n, inputs=[values, bins, counter], outputs=[output], device=device)
    counter.zero_()
    output.fill_(-1)

    with wp.ScopedCapture(device, force_module_load=False) as capture:
        wp.launch(indexed_counter_kernel, dim=n, inputs=[values, bins, counter], outputs=[output], device=device)

    wp.capture_launch(capture.graph)
    first_count = counter.numpy().copy()
    first = output.numpy().copy()

    counter.zero_()
    output.fill_(-1)
    wp.capture_launch(capture.graph)
    second_count = counter.numpy().copy()
    second = output.numpy().copy()

    np.testing.assert_array_equal(first_count, second_count)
    np.testing.assert_array_equal(first, second)


def test_counter_large_launch_rejected(test, device):
    """Verify counter prefix buffers fail clearly before oversized launches."""
    data = wp.ones(1, dtype=wp.float32, device=device)
    counter = wp.zeros(1, dtype=wp.int32, device=device)
    output = wp.zeros(1, dtype=wp.float32, device=device)

    with test.assertRaisesRegex(wp.WarpDeterminismError, "supports at most 2\\^31 - 1 threads"):
        wp.launch(counter_kernel, dim=(46341, 46341), inputs=[data, counter], outputs=[output], device=device)


def test_apic_capture_rejects_deterministic_cuda_kernel(test, device):
    """Verify APIC serialization fails explicitly for deterministic CUDA kernels."""
    n = 16
    data_np = np.ones(n, dtype=np.float32)
    indices_np = np.arange(n, dtype=np.int32) % 4

    data = wp.array(data_np, dtype=wp.float32, device=device)
    indices = wp.array(indices_np, dtype=wp.int32, device=device)
    output = wp.zeros(4, dtype=wp.float32, device=device)

    _load_capture_modules(device, scatter_add_kernel)
    wp.launch(scatter_add_kernel, dim=n, inputs=[data, indices], outputs=[output], device=device)
    output.zero_()

    with test.assertRaisesRegex(wp.WarpDeterminismError, "cannot serialize.*with APIC"):
        with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
            wp.launch(scatter_add_kernel, dim=n, inputs=[data, indices], outputs=[output], device=device)


@wp.kernel
def _decrement_iter_kernel(iters: wp.array[wp.int32]):
    """Decrement the loop counter used as the while-condition."""
    iters[0] = iters[0] - 1


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_capture_while_deterministic_scatter(test, device):
    """Verify deterministic scatter launches work inside conditional body graphs.

    CUDA forbids memory-allocation nodes inside conditional body graphs
    (``wp.capture_while``), so deterministic temporary buffers must be
    allocated outside the captured graph. This mirrors how MuJoCo Warp's
    solver launches kernels with atomics inside ``wp.capture_while``.
    """
    n = 256
    out_size = 8
    loop_iters = 3
    rng = np.random.default_rng(57)

    data_np = rng.random(n, dtype=np.float32)
    indices_np = rng.integers(0, out_size, size=n, dtype=np.int32)

    data = wp.array(data_np, dtype=wp.float32, device=device)
    indices = wp.array(indices_np, dtype=wp.int32, device=device)
    output = wp.zeros(out_size, dtype=wp.float32, device=device)
    iters = wp.zeros(1, dtype=wp.int32, device=device)

    # Warm up modules outside capture.
    _load_capture_modules(device, scatter_add_kernel, _decrement_iter_kernel)
    wp.launch(scatter_add_kernel, dim=n, inputs=[data, indices], outputs=[output], device=device)
    wp.launch(_decrement_iter_kernel, dim=1, inputs=[iters], device=device)
    output.zero_()

    def while_body():
        wp.launch(scatter_add_kernel, dim=n, inputs=[data, indices], outputs=[output], device=device)
        wp.launch(_decrement_iter_kernel, dim=1, inputs=[iters], device=device)

    iters.fill_(loop_iters)
    with wp.ScopedCapture(device, force_module_load=False) as capture:
        wp.capture_while(iters, while_body)

    def run_once():
        output.zero_()
        iters.fill_(loop_iters)
        wp.capture_launch(capture.graph)
        wp.synchronize_device(device)
        return output.numpy().copy()

    first = run_once()
    second = run_once()

    # The loop body must have executed exactly loop_iters times, with bit-equal replays.
    expected = np.zeros(out_size, dtype=np.float64)
    np.add.at(expected, indices_np, data_np.astype(np.float64))
    np.testing.assert_allclose(first, loop_iters * expected, rtol=1e-5)
    np.testing.assert_array_equal(first, second)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_capture_while_deterministic_counter(test, device):
    """Verify consumed-return counter atomics work inside conditional body graphs."""
    n = 64
    loop_iters = 2
    rng = np.random.default_rng(58)
    data_np = rng.random(n, dtype=np.float32)

    data = wp.array(data_np, dtype=wp.float32, device=device)
    counter = wp.zeros(1, dtype=wp.int32, device=device)
    output = wp.zeros(loop_iters * n, dtype=wp.float32, device=device)
    iters = wp.zeros(1, dtype=wp.int32, device=device)

    # Warm up modules outside capture.
    _load_capture_modules(device, counter_kernel, _decrement_iter_kernel)
    wp.launch(counter_kernel, dim=n, inputs=[data, counter], outputs=[output], device=device)
    wp.launch(_decrement_iter_kernel, dim=1, inputs=[iters], device=device)
    counter.zero_()
    output.zero_()

    def while_body():
        wp.launch(counter_kernel, dim=n, inputs=[data, counter], outputs=[output], device=device)
        wp.launch(_decrement_iter_kernel, dim=1, inputs=[iters], device=device)

    iters.fill_(loop_iters)
    with wp.ScopedCapture(device, force_module_load=False) as capture:
        wp.capture_while(iters, while_body)

    def run_once():
        counter.zero_()
        output.zero_()
        iters.fill_(loop_iters)
        wp.capture_launch(capture.graph)
        wp.synchronize_device(device)
        return counter.numpy().copy(), output.numpy().copy()

    first_count, first = run_once()
    second_count, second = run_once()

    test.assertEqual(int(first_count[0]), loop_iters * n)
    np.testing.assert_array_equal(first_count, second_count)
    np.testing.assert_array_equal(first, second)


class TestDeterministicGraph(DeterministicTestBase):
    """Test deterministic launches in CUDA graph capture paths."""

    deterministic_modules = (scatter_module, counter_module)


def _add(name, devices=cuda_devices):
    add_function_test(TestDeterministicGraph, name, globals()[name], devices=devices)


for _name in (
    "test_record_cmd_deterministic_launch",
    "test_graph_capture_deterministic_launch",
    "test_external_capture_releases_deterministic_buffers",
    "test_external_capture_custom_allocator_unmap",
    "test_graph_capture_sliced_array",
    "test_graph_capture_deterministic_closure_kernel",
    "test_graph_capture_deterministic_func_kernel",
    "test_graph_capture_vec3_atomic_minmax",
    "test_graph_capture_consumed_return_counter",
    "test_graph_capture_indexed_counter",
    "test_counter_large_launch_rejected",
    "test_apic_capture_rejects_deterministic_cuda_kernel",
    "test_capture_while_deterministic_scatter",
    "test_capture_while_deterministic_counter",
):
    _add(_name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
