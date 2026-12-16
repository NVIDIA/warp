# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import gc
import unittest

import numpy as np

import warp as wp
import warp.tests.deterministic.test_deterministic_counter as counter_module
import warp.tests.deterministic.test_deterministic_scatter as scatter_module
from warp._src.deterministic_prefix import SORT_PREFIX_MAX_COUNT, select_sort_prefix, sort_prefix_sizes_t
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


PREFIX_THREADS = 1024
PREFIX_MAX_RECORDS = 64
PREFIX_OUT_SIZE = 37


@wp.kernel(
    module="unique",
    module_options={
        "deterministic": wp.DeterministicMode.RUN_TO_RUN,
        "deterministic_max_records": PREFIX_MAX_RECORDS,
    },
)
def prefix_scatter_kernel(
    values: wp.array2d(dtype=wp.float32),
    targets: wp.array2d(dtype=wp.int32),
    counts: wp.array(dtype=wp.int32),
    output: wp.array(dtype=wp.float32),
):
    """Emit ``counts[tid]`` records, so the emitted total changes with ``counts``."""
    tid = wp.tid()
    for k in range(counts[tid]):
        wp.atomic_add(output, targets[tid, k], values[tid, k])


@wp.kernel(
    module="unique",
    module_options={
        "deterministic": wp.DeterministicMode.GPU_TO_GPU,
        "deterministic_max_records": PREFIX_MAX_RECORDS,
    },
)
def prefix_scatter_vec3_kernel(
    values: wp.array2d(dtype=wp.vec3),
    targets: wp.array2d(dtype=wp.int32),
    counts: wp.array(dtype=wp.int32),
    output: wp.array(dtype=wp.vec3),
):
    """Vector-valued variant of ``prefix_scatter_kernel`` in GPU-to-GPU mode."""
    tid = wp.tid()
    for k in range(counts[tid]):
        wp.atomic_add(output, targets[tid, k], values[tid, k])


@wp.kernel
def _copy_schedule_row_kernel(
    schedule: wp.array2d(dtype=wp.int32), iters: wp.array(dtype=wp.int32), counts: wp.array(dtype=wp.int32)
):
    """Load the per-thread record counts for the current loop iteration."""
    tid = wp.tid()
    counts[tid] = schedule[iters[0] - 1, tid]


def _counts_for_total(total, threads=PREFIX_THREADS):
    """Spread ``total`` records over ``threads`` threads, at most ``PREFIX_MAX_RECORDS`` each."""
    counts = np.full(threads, total // threads, dtype=np.int32)
    counts[: total % threads] += 1
    return counts


def _prefix_inputs(device, seed, dtype=wp.float32):
    """Values with exact cancellations and signed zeros, scattered over a few destinations."""
    rng = np.random.default_rng(seed)
    shape = (PREFIX_THREADS, PREFIX_MAX_RECORDS)
    if dtype is wp.vec3:
        values_np = rng.standard_normal((*shape, 3)).astype(np.float32)
    else:
        values_np = (rng.standard_normal(shape) * 10.0 ** rng.integers(-6, 7, size=shape)).astype(np.float32)
        values_np[:, 1::2] = -values_np[:, 0::2]
        values_np[:, 7::16] = -0.0
    targets_np = rng.integers(0, PREFIX_OUT_SIZE, size=shape, dtype=np.int32)
    return (
        wp.array(values_np, dtype=dtype, device=device),
        wp.array(targets_np, dtype=wp.int32, device=device),
    )


def _initial_output(device, dtype=wp.float32):
    """Return a destination that already holds values, including a negative zero."""
    rng = np.random.default_rng(5)
    if dtype is wp.vec3:
        return wp.array(rng.standard_normal((PREFIX_OUT_SIZE, 3)).astype(np.float32), dtype=wp.vec3, device=device)
    initial_np = rng.standard_normal(PREFIX_OUT_SIZE).astype(np.float32)
    initial_np[3] = -0.0
    return wp.array(initial_np, dtype=wp.float32, device=device)


def _bits(array):
    """Return an array's float32 contents as raw bits, so signed zeros compare unequal."""
    return array.numpy().view(np.uint32).copy()


def _eager_prefix_result(kernel, values, targets, counts_np, device, dtype=wp.float32):
    """Reduce the records for ``counts_np`` with an eager launch, which sorts exactly the emitted prefix."""
    counts = wp.array(counts_np, dtype=wp.int32, device=device)
    output = _initial_output(device, dtype)
    wp.launch(kernel, dim=len(counts_np), inputs=[values, targets, counts], outputs=[output], device=device)
    return _bits(output)


def _prefix_conditions(graph, prefix_count):
    """Return the graph's per-prefix selection flags, the int32 array with one entry per sort prefix."""
    flags = [
        ref
        for ref in graph._deterministic_buffer_refs
        if getattr(ref, "dtype", None) is wp.int32 and ref.shape == (prefix_count,)
    ]
    if len(flags) != 1:
        raise AssertionError(f"expected one selection-flag array of {prefix_count} entries, found {len(flags)}")
    return flags[0].numpy()


# Totals on both sides of every captured sort prefix for a 65,536-record buffer.
PREFIX_TOTALS = (0, 1, 1023, 1024, 1025, 4096, 4097, 16384, 16385, 65535, 65536)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_graph_capture_sort_prefix_matches_eager(test, device):
    """Verify one captured graph matches eager launches as the emitted record count changes between replays."""
    for kernel, dtype in ((prefix_scatter_kernel, wp.float32), (prefix_scatter_vec3_kernel, wp.vec3)):
        values, targets = _prefix_inputs(device, seed=41, dtype=dtype)
        counts = wp.zeros(PREFIX_THREADS, dtype=wp.int32, device=device)
        output = _initial_output(device, dtype)
        initial = _bits(output)
        _load_capture_modules(device, kernel)

        with wp.ScopedCapture(device, force_module_load=False, deterministic_sort_prefix=True) as capture:
            wp.launch(kernel, dim=PREFIX_THREADS, inputs=[values, targets, counts], outputs=[output], device=device)

        # The graph keeps one selection flag per sort prefix: 1024, 4096, 16384 and the 65,536-record capacity.
        test.assertTrue(
            any(
                getattr(ref, "dtype", None) is wp.int32 and ref.shape == (4,)
                for ref in capture.graph._deterministic_buffer_refs
            )
        )

        for total in (*PREFIX_TOTALS, *reversed(PREFIX_TOTALS)):
            counts_np = _counts_for_total(total)
            counts.assign(counts_np)
            output.assign(_initial_output(device, dtype))
            wp.capture_launch(capture.graph)
            replayed = _bits(output)

            np.testing.assert_array_equal(
                replayed,
                _eager_prefix_result(kernel, values, targets, counts_np, device, dtype),
                err_msg=f"{kernel.key} with {total} emitted records",
            )
            if total == 0:
                np.testing.assert_array_equal(replayed, initial)


def _graph_buffer(graph, dtype, shape):
    """Return the one array of ``dtype`` and ``shape`` the graph keeps alive, including inside scatter buffer tuples."""
    arrays = [
        item
        for ref in graph._deterministic_buffer_refs
        for item in (ref if isinstance(ref, tuple) else (ref,))
        if isinstance(item, wp.array)
    ]
    matches = [array for array in arrays if array.dtype is dtype and array.shape == shape]
    if len(matches) != 1:
        raise AssertionError(f"expected one {dtype.__name__} array of shape {shape}, found {len(matches)}")
    return matches[0]


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_graph_capture_sort_prefix_restores_sentinels(test, device):
    """Verify every replay leaves the whole record buffer as sentinel keys and zero values."""
    capacity = PREFIX_THREADS * PREFIX_MAX_RECORDS
    values, targets = _prefix_inputs(device, seed=43)
    counts = wp.zeros(PREFIX_THREADS, dtype=wp.int32, device=device)
    output = _initial_output(device)
    _load_capture_modules(device, prefix_scatter_kernel)

    with wp.ScopedCapture(device, force_module_load=False, deterministic_sort_prefix=True) as capture:
        wp.launch(
            prefix_scatter_kernel, dim=PREFIX_THREADS, inputs=[values, targets, counts], outputs=[output], device=device
        )

    record_keys = _graph_buffer(capture.graph, wp.int64, (capacity,))
    record_values = _graph_buffer(capture.graph, wp.float32, (capacity,))
    sentinel_keys = np.full(capacity, -1, dtype=np.int64)
    zero_bits = np.zeros(capacity, dtype=np.uint32)
    np.testing.assert_array_equal(record_keys.numpy(), sentinel_keys, err_msg="keys before the first replay")
    np.testing.assert_array_equal(_bits(record_values), zero_bits, err_msg="values before the first replay")

    # Large, zero, small and large again, so a stale record from any replay would reach a later one.
    for total in (capacity, 0, 1, capacity, 4097, 0, 16385):
        counts_np = _counts_for_total(total)
        counts.assign(counts_np)
        output.assign(_initial_output(device))
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(
            _bits(output),
            _eager_prefix_result(prefix_scatter_kernel, values, targets, counts_np, device),
            err_msg=f"output after {total} records",
        )
        np.testing.assert_array_equal(record_keys.numpy(), sentinel_keys, err_msg=f"keys after {total} records")
        np.testing.assert_array_equal(_bits(record_values), zero_bits, err_msg=f"values after {total} records")


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_graph_capture_sort_prefix_overflow(test, device):
    """Verify a replay that emits more records than the buffer holds still reduces the whole buffer."""
    n = 2048
    data = wp.ones(n, dtype=wp.float32, device=device)
    counts = wp.full(n, value=2, dtype=wp.int32, device=device)
    output = wp.zeros(1, dtype=wp.float32, device=device)
    _load_capture_modules(device, scatter_module.underprovisioned_loop_scatter_kernel)

    with wp.ScopedCapture(device, force_module_load=False, deterministic_sort_prefix=True) as capture:
        wp.launch(
            scatter_module.underprovisioned_loop_scatter_kernel,
            dim=n,
            inputs=[data, counts],
            outputs=[output],
            device=device,
        )

    wp.capture_launch(capture.graph)
    # One record per thread fits in the buffer; the second record of each thread overflows.
    np.testing.assert_array_equal(output.numpy(), np.array([n], dtype=np.float32))
    # The 2048-record buffer has prefixes 1024 and 2048; 4096 emitted records select the whole buffer.
    np.testing.assert_array_equal(_prefix_conditions(capture.graph, 2), np.array([0, 1], dtype=np.int32))

    counts.fill_(1)
    output.zero_()
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(output.numpy(), np.array([n], dtype=np.float32))
    np.testing.assert_array_equal(_prefix_conditions(capture.graph, 2), np.array([0, 1], dtype=np.int32))

    counts.zero_()
    counts[:1000].fill_(1)
    output.zero_()
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(output.numpy(), np.array([1000], dtype=np.float32))
    np.testing.assert_array_equal(_prefix_conditions(capture.graph, 2), np.array([1, 0], dtype=np.int32))


def test_select_sort_prefix_clamps_like_eager(test, device):
    """Verify the prefix selector treats negative and over-capacity counts as a full buffer, as eager launches do."""
    capacity = 2048
    sizes = [1024, capacity]
    padded = sizes + [capacity] * (SORT_PREFIX_MAX_COUNT - len(sizes))
    cases = {
        -(2**31): [0, 1],
        -5: [0, 1],
        -1: [0, 1],
        0: [0, 0],
        1: [1, 0],
        1024: [1, 0],
        1025: [0, 1],
        2048: [0, 1],
        2049: [0, 1],
        2**31 - 1: [0, 1],
    }
    for raw, expected in cases.items():
        counter = wp.array([raw], dtype=wp.int32, device=device)
        conditions = wp.full(len(sizes), value=7, dtype=wp.int32, device=device)
        wp.launch(
            select_sort_prefix,
            dim=len(sizes),
            inputs=[counter, capacity, sort_prefix_sizes_t(*padded)],
            outputs=[conditions],
            device=device,
        )
        np.testing.assert_array_equal(conditions.numpy(), np.array(expected, dtype=np.int32), err_msg=f"counter {raw}")


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_graph_capture_sort_prefix_non_geometric_capacity(test, device):
    """Verify a buffer whose capacity is not a geometric prefix size replays like eager launches near every boundary."""
    threads = 1000
    values, targets = _prefix_inputs(device, seed=53)
    counts = wp.zeros(threads, dtype=wp.int32, device=device)
    output = _initial_output(device)
    _load_capture_modules(device, prefix_scatter_kernel)

    with wp.ScopedCapture(device, force_module_load=False, deterministic_sort_prefix=True) as capture:
        wp.launch(prefix_scatter_kernel, dim=threads, inputs=[values, targets, counts], outputs=[output], device=device)

    # 1000 threads of 64 records give a 64,000-record buffer: prefixes 1024, 4096, 16384 and 64000.
    for total, expected_flags in (
        (0, [0, 0, 0, 0]),
        (16384, [0, 0, 1, 0]),
        (16385, [0, 0, 0, 1]),
        (63999, [0, 0, 0, 1]),
        (64000, [0, 0, 0, 1]),
        (4096, [0, 1, 0, 0]),
    ):
        counts_np = _counts_for_total(total, threads)
        counts.assign(counts_np)
        output.assign(_initial_output(device))
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(
            _bits(output),
            _eager_prefix_result(prefix_scatter_kernel, values, targets, counts_np, device),
            err_msg=f"{total} emitted records",
        )
        np.testing.assert_array_equal(_prefix_conditions(capture.graph, 4), np.array(expected_flags, dtype=np.int32))


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_capture_while_sort_prefix_on_joined_side_stream(test, device):
    """Verify a deterministic launch on a side stream joined inside a captured loop body replays like eager launches.

    This is the pattern MuJoCo-Warp's solver uses for its H update: the body forks
    a side stream with ``wp.ScopedStream``, launches there, and joins it back with
    ``wp.wait_stream`` before the next launch on the capturing stream.
    """
    totals = (4097, 0, 65536, 1)
    schedule_np = np.stack([_counts_for_total(total) for total in reversed(totals)])
    schedule = wp.array(schedule_np, dtype=wp.int32, device=device)
    values, targets = _prefix_inputs(device, seed=59)
    counts = wp.zeros(PREFIX_THREADS, dtype=wp.int32, device=device)
    iters = wp.zeros(1, dtype=wp.int32, device=device)
    output = _initial_output(device)
    side = wp.Stream(device)
    _load_capture_modules(device, prefix_scatter_kernel, _copy_schedule_row_kernel, _decrement_iter_kernel)

    def while_body():
        wp.launch(_copy_schedule_row_kernel, dim=PREFIX_THREADS, inputs=[schedule, iters, counts], device=device)
        with wp.ScopedStream(side):
            wp.launch(
                prefix_scatter_kernel,
                dim=PREFIX_THREADS,
                inputs=[values, targets, counts],
                outputs=[output],
                device=device,
            )
        wp.wait_stream(side)
        wp.launch(_decrement_iter_kernel, dim=1, inputs=[iters], device=device)

    iters.fill_(len(totals))
    with wp.ScopedCapture(device, force_module_load=False, deterministic_sort_prefix=True) as capture:
        wp.capture_while(iters, while_body)

    expected = _initial_output(device)
    for total in totals:
        wp.launch(
            prefix_scatter_kernel,
            dim=PREFIX_THREADS,
            inputs=[values, targets, wp.array(_counts_for_total(total), dtype=wp.int32, device=device)],
            outputs=[expected],
            device=device,
        )

    for _ in range(2):
        output.assign(_initial_output(device))
        iters.fill_(len(totals))
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(_bits(output), _bits(expected))
        # The last iteration emits one record, which selects the 1024-record prefix.
        np.testing.assert_array_equal(_prefix_conditions(capture.graph, 4), np.array([1, 0, 0, 0], dtype=np.int32))


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_capture_while_sort_prefix_changes_per_iteration(test, device):
    """Verify a captured sort prefix follows a record count that changes on every loop iteration."""
    totals = (65536, 1, 0, 4097, 1024)
    schedule_np = np.stack([_counts_for_total(total) for total in reversed(totals)])
    schedule = wp.array(schedule_np, dtype=wp.int32, device=device)
    values, targets = _prefix_inputs(device, seed=43)
    counts = wp.zeros(PREFIX_THREADS, dtype=wp.int32, device=device)
    iters = wp.zeros(1, dtype=wp.int32, device=device)
    output = _initial_output(device)
    _load_capture_modules(device, prefix_scatter_kernel, _copy_schedule_row_kernel, _decrement_iter_kernel)

    def while_body():
        wp.launch(_copy_schedule_row_kernel, dim=PREFIX_THREADS, inputs=[schedule, iters, counts], device=device)
        wp.launch(
            prefix_scatter_kernel, dim=PREFIX_THREADS, inputs=[values, targets, counts], outputs=[output], device=device
        )
        wp.launch(_decrement_iter_kernel, dim=1, inputs=[iters], device=device)

    iters.fill_(len(totals))
    with wp.ScopedCapture(device, force_module_load=False, deterministic_sort_prefix=True) as capture:
        wp.capture_while(iters, while_body)

    expected = _initial_output(device)
    for total in totals:
        wp.launch(
            prefix_scatter_kernel,
            dim=PREFIX_THREADS,
            inputs=[values, targets, wp.array(_counts_for_total(total), dtype=wp.int32, device=device)],
            outputs=[expected],
            device=device,
        )

    for _ in range(2):
        output.assign(_initial_output(device))
        iters.fill_(len(totals))
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(_bits(output), _bits(expected))
        # The last iteration emits exactly 1024 records, which still fit the smallest prefix.
        np.testing.assert_array_equal(_prefix_conditions(capture.graph, 4), np.array([1, 0, 0, 0], dtype=np.int32))


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_graph_capture_sort_prefix_concurrent_graphs(test, device):
    """Verify graphs replayed together on two streams, and a graph destroyed meanwhile, keep separate buffers."""
    values, targets = _prefix_inputs(device, seed=47)
    streams = (wp.Stream(device), wp.Stream(device))
    count_totals = (65536, 4097)
    counts = [wp.array(_counts_for_total(total), dtype=wp.int32, device=device) for total in count_totals]
    outputs = [_initial_output(device) for _ in streams]
    _load_capture_modules(device, prefix_scatter_kernel)

    def capture_on(stream, counts_arr, output):
        with wp.ScopedCapture(
            device, stream=stream, force_module_load=False, deterministic_sort_prefix=True
        ) as capture:
            wp.launch(
                prefix_scatter_kernel,
                dim=PREFIX_THREADS,
                inputs=[values, targets, counts_arr],
                outputs=[output],
                stream=stream,
            )
        return capture.graph

    graphs = [capture_on(*args) for args in zip(streams, counts, outputs, strict=True)]
    discarded = capture_on(streams[0], counts[1], _initial_output(device))
    del discarded
    gc.collect()

    expected = [
        _eager_prefix_result(prefix_scatter_kernel, values, targets, _counts_for_total(total), device)
        for total in count_totals
    ]
    for _ in range(3):
        for output in outputs:
            output.assign(_initial_output(device))
        wp.synchronize_device(device)
        for graph, stream in zip(graphs, streams, strict=True):
            wp.capture_launch(graph, stream=stream)
        wp.synchronize_device(device)
        for output, reference in zip(outputs, expected, strict=True):
            np.testing.assert_array_equal(_bits(output), reference)


def _has_prefix_flags(graph):
    """Return whether the graph keeps prefix selection flags, which only the prefix sort records."""
    return any(
        getattr(ref, "dtype", None) is wp.int32 and ref.shape == (4,) for ref in graph._deterministic_buffer_refs
    )


def _capture_prefix_scatter(device, values, targets, counts, output, **capture_options):
    """Capture one prefix scatter launch and return its graph."""
    with wp.ScopedCapture(device, force_module_load=False, **capture_options) as capture:
        wp.launch(
            prefix_scatter_kernel, dim=PREFIX_THREADS, inputs=[values, targets, counts], outputs=[output], device=device
        )
    return capture.graph


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_graph_capture_default_scatter_graph_is_branch(test, device):
    """Verify a default capture sorts the whole buffer and its graph serves as capture_if and capture_while Graph branches."""
    values, targets = _prefix_inputs(device, seed=61)
    counts_np = _counts_for_total(4097)
    counts = wp.array(counts_np, dtype=wp.int32, device=device)
    output = _initial_output(device)
    _load_capture_modules(device, prefix_scatter_kernel, _decrement_iter_kernel)
    inner = _capture_prefix_scatter(device, values, targets, counts, output)
    test.assertFalse(_has_prefix_flags(inner))

    flag = wp.ones(1, dtype=wp.int32, device=device)
    with wp.ScopedCapture(device, force_module_load=False) as branch_capture:
        wp.capture_if(flag, on_true=inner)
    output.assign(_initial_output(device))
    wp.capture_launch(branch_capture.graph)
    np.testing.assert_array_equal(
        _bits(output), _eager_prefix_result(prefix_scatter_kernel, values, targets, counts_np, device)
    )

    iters = wp.zeros(1, dtype=wp.int32, device=device)
    with wp.ScopedCapture(device, force_module_load=False) as body_capture:
        wp.launch(
            prefix_scatter_kernel, dim=PREFIX_THREADS, inputs=[values, targets, counts], outputs=[output], device=device
        )
        wp.launch(_decrement_iter_kernel, dim=1, inputs=[iters], device=device)
    with wp.ScopedCapture(device, force_module_load=False) as loop_capture:
        wp.capture_while(iters, body_capture.graph)
    output.assign(_initial_output(device))
    iters.fill_(3)
    wp.capture_launch(loop_capture.graph)

    expected = _initial_output(device)
    for _ in range(3):
        wp.launch(
            prefix_scatter_kernel,
            dim=PREFIX_THREADS,
            inputs=[values, targets, counts],
            outputs=[expected],
            device=device,
        )
    np.testing.assert_array_equal(_bits(output), _bits(expected))


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_graph_capture_sort_prefix_graph_branch_rejected(test, device):
    """Verify a graph captured with the prefix sort is refused as a Graph branch instead of replaying wrongly."""
    values, targets = _prefix_inputs(device, seed=67)
    counts = wp.array(_counts_for_total(4097), dtype=wp.int32, device=device)
    output = _initial_output(device)
    _load_capture_modules(device, prefix_scatter_kernel)
    inner = _capture_prefix_scatter(device, values, targets, counts, output, deterministic_sort_prefix=True)
    test.assertTrue(_has_prefix_flags(inner))

    flag = wp.ones(1, dtype=wp.int32, device=device)
    with test.assertRaisesRegex(RuntimeError, "conditional node"):
        with wp.ScopedCapture(device, force_module_load=False):
            wp.capture_if(flag, on_true=inner)
    with test.assertRaisesRegex(RuntimeError, "conditional node"):
        with wp.ScopedCapture(device, force_module_load=False):
            wp.capture_while(flag, inner)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_graph_capture_sort_prefix_setting_is_per_capture(test, device):
    """Verify two captures open at once keep their own setting, and both replay like eager launches."""
    values, targets = _prefix_inputs(device, seed=71)
    counts_np = _counts_for_total(16385)
    counts = wp.array(counts_np, dtype=wp.int32, device=device)
    streams = (wp.Stream(device), wp.Stream(device))
    outputs = [_initial_output(device) for _ in streams]
    _load_capture_modules(device, prefix_scatter_kernel)

    wp.capture_begin(device, stream=streams[0], force_module_load=False, deterministic_sort_prefix=True)
    wp.capture_begin(device, stream=streams[1], force_module_load=False)
    for stream, output in zip(streams, outputs, strict=True):
        wp.launch(
            prefix_scatter_kernel,
            dim=PREFIX_THREADS,
            inputs=[values, targets, counts],
            outputs=[output],
            stream=stream,
        )
    prefix_graph = wp.capture_end(device, stream=streams[0])
    whole_graph = wp.capture_end(device, stream=streams[1])

    test.assertTrue(_has_prefix_flags(prefix_graph))
    test.assertFalse(_has_prefix_flags(whole_graph))
    expected = _eager_prefix_result(prefix_scatter_kernel, values, targets, counts_np, device)
    for _ in range(2):
        for output in outputs:
            output.assign(_initial_output(device))
        wp.synchronize_device(device)
        wp.capture_launch(prefix_graph, stream=streams[0])
        wp.capture_launch(whole_graph, stream=streams[1])
        wp.synchronize_device(device)
        for output in outputs:
            np.testing.assert_array_equal(_bits(output), expected)


class TestDeterministicGraph(DeterministicTestBase):
    """Test deterministic launches in CUDA graph capture paths."""

    deterministic_modules = (scatter_module, counter_module)


def _add(name, devices=cuda_devices):
    add_function_test(TestDeterministicGraph, name, globals()[name], devices=devices)


for _name in (
    "test_record_cmd_deterministic_launch",
    "test_graph_capture_deterministic_launch",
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
    "test_graph_capture_sort_prefix_matches_eager",
    "test_graph_capture_sort_prefix_overflow",
    "test_graph_capture_sort_prefix_restores_sentinels",
    "test_capture_while_sort_prefix_changes_per_iteration",
    "test_graph_capture_sort_prefix_concurrent_graphs",
    "test_select_sort_prefix_clamps_like_eager",
    "test_graph_capture_sort_prefix_non_geometric_capacity",
    "test_capture_while_sort_prefix_on_joined_side_stream",
    "test_graph_capture_default_scatter_graph_is_branch",
    "test_graph_capture_sort_prefix_graph_branch_rejected",
    "test_graph_capture_sort_prefix_setting_is_per_capture",
):
    _add(_name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
