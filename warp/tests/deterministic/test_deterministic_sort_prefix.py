# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for captured deterministic launches that sort only the emitted record prefix."""

import gc
import unittest

import numpy as np

import warp as wp
import warp.tests.deterministic.test_deterministic_scatter as scatter_module
from warp._src.deterministic_prefix import SORT_PREFIX_MAX_COUNT, select_sort_prefix, sort_prefix_sizes_t
from warp.tests.deterministic.common import DeterministicTestBase, cuda_devices
from warp.tests.deterministic.test_deterministic_graph_capture import _decrement_iter_kernel, _load_capture_modules
from warp.tests.test_utils import _CudaDriverGraph
from warp.tests.unittest_utils import add_function_test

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
    values: wp.array2d[wp.float32],
    targets: wp.array2d[wp.int32],
    counts: wp.array[wp.int32],
    output: wp.array[wp.float32],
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
    values: wp.array2d[wp.vec3],
    targets: wp.array2d[wp.int32],
    counts: wp.array[wp.int32],
    output: wp.array[wp.vec3],
):
    """Vector-valued variant of ``prefix_scatter_kernel`` in GPU-to-GPU mode."""
    tid = wp.tid()
    for k in range(counts[tid]):
        wp.atomic_add(output, targets[tid, k], values[tid, k])


@wp.kernel
def _copy_schedule_row_kernel(schedule: wp.array2d[wp.int32], iters: wp.array[wp.int32], counts: wp.array[wp.int32]):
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


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_owned_capture_sort_prefix_modes(test, device):
    """Keep prefix selection through pause/resume and module-load/capture modes."""
    values, targets = _prefix_inputs(device, seed=79)
    counts_np = _counts_for_total(1)
    counts = wp.array(counts_np, dtype=wp.int32, device=device)
    output = _initial_output(device)
    _load_capture_modules(device, prefix_scatter_kernel)
    for mode, force_load in (
        (wp.CaptureMode.GLOBAL, None),
        (wp.CaptureMode.THREAD_LOCAL, False),
        (wp.CaptureMode.RELAXED, None),
    ):
        with test.subTest(capture_mode=mode, force_module_load=force_load):
            with wp.ScopedCapture(
                device=device, capture_mode=mode, force_module_load=force_load, deterministic_sort_prefix=True
            ) as capture:
                paused = wp._src.context.capture_pause(device=device)
                wp._src.context.capture_resume(paused, device=device)
                wp.launch(
                    prefix_scatter_kernel,
                    dim=PREFIX_THREADS,
                    inputs=[values, targets, counts],
                    outputs=[output],
                    device=device,
                )
            output.assign(_initial_output(device))
            wp.capture_launch(capture.graph)
            np.testing.assert_array_equal(
                _bits(output), _eager_prefix_result(prefix_scatter_kernel, values, targets, counts_np, device)
            )
            np.testing.assert_array_equal(_prefix_conditions(capture.graph, 4), [1, 0, 0, 0])

    with test.assertRaisesRegex(wp.WarpDeterminismError, "cannot serialize.*with APIC"):
        with wp.ScopedCapture(device=device, apic=True, deterministic_sort_prefix=True):
            wp.launch(
                prefix_scatter_kernel,
                dim=PREFIX_THREADS,
                inputs=[values, targets, counts],
                outputs=[output],
                device=device,
            )


def test_external_capture_sort_prefix_rejected(test, device):
    """Reject prefix sorting before either public API touches a foreign capture."""
    _load_capture_modules(device, _decrement_iter_kernel)
    with wp.ScopedDevice(device):
        stream = wp.get_stream(device)
        counter = wp.zeros(1, dtype=wp.int32, device=device)
        for scoped in (False, True):
            for apic in (False, True):
                with test.subTest(scoped=scoped, apic=apic):
                    owner = _CudaDriverGraph(test, stream)

                    def captured_work(scoped=scoped, apic=apic):
                        capture_id = wp._src.context.runtime.core.wp_cuda_stream_get_capture_id(stream.cuda_stream)
                        try:
                            with test.assertRaisesRegex(ValueError, "deterministic_sort_prefix.*external"):
                                if scoped:
                                    with wp.ScopedCapture(
                                        stream=stream, external=True, apic=apic, deterministic_sort_prefix=True
                                    ):
                                        pass
                                else:
                                    wp.capture_begin(
                                        stream=stream, external=True, apic=apic, deterministic_sort_prefix=True
                                    )
                            test.assertNotIn(stream, device.captures)
                            test.assertIsNone(wp._src.context.runtime._apic_capture)
                        finally:
                            # Clean up a registration if the rejection is missing, so the
                            # regression fails without contaminating subsequent captures.
                            if stream in device.captures:
                                wp.capture_end(stream=stream)
                        test.assertTrue(stream.is_capturing)
                        test.assertEqual(
                            wp._src.context.runtime.core.wp_cuda_stream_get_capture_id(stream.cuda_stream), capture_id
                        )
                        test.assertIsNone(wp._src.context.runtime._apic_capture)
                        wp.launch(_decrement_iter_kernel, dim=1, inputs=[counter], stream=stream)

                    try:
                        owner.capture(captured_work)
                        counter.fill_(3)
                        for expected in (2, 1, 0):
                            owner.launch()
                            np.testing.assert_array_equal(counter.numpy(), [expected])
                    finally:
                        owner.destroy()


def test_external_capture_default_scatter_replays(test, device):
    """Default deterministic scatter preserves foreign ownership through both APIs."""
    values, targets = _prefix_inputs(device, seed=73)
    counts = wp.zeros(PREFIX_THREADS, dtype=wp.int32, device=device)
    output = _initial_output(device)
    counter = wp.zeros(1, dtype=wp.int32, device=device)
    _load_capture_modules(device, prefix_scatter_kernel, _decrement_iter_kernel)
    with wp.ScopedDevice(device):
        stream = wp.get_stream(device)
        for scoped in (False, True):
            for capture_mode in (wp.CaptureMode.THREAD_LOCAL, wp.CaptureMode.RELAXED):
                with test.subTest(scoped=scoped, capture_mode=capture_mode):
                    owner = _CudaDriverGraph(test, stream)
                    graphs = []

                    def scatter():
                        wp.launch(
                            prefix_scatter_kernel,
                            dim=PREFIX_THREADS,
                            inputs=[values, targets, counts],
                            outputs=[output],
                            stream=stream,
                        )

                    def captured_work(scoped=scoped, capture_mode=capture_mode, graphs=graphs):
                        capture_id = wp._src.context.runtime.core.wp_cuda_stream_get_capture_id(stream.cuda_stream)
                        wp.launch(_decrement_iter_kernel, dim=1, inputs=[counter], stream=stream)
                        if scoped:
                            with wp.ScopedCapture(stream=stream, external=True, capture_mode=capture_mode) as capture:
                                scatter()
                            graphs.append(capture.graph)
                        else:
                            wp.capture_begin(stream=stream, external=True, capture_mode=capture_mode)
                            try:
                                scatter()
                            finally:
                                graphs.append(wp.capture_end(stream=stream))
                        test.assertTrue(stream.is_capturing)
                        test.assertEqual(
                            wp._src.context.runtime.core.wp_cuda_stream_get_capture_id(stream.cuda_stream), capture_id
                        )
                        test.assertFalse(_has_prefix_flags(graphs[0]))
                        wp.launch(_decrement_iter_kernel, dim=1, inputs=[counter], stream=stream)

                    try:
                        owner.capture(captured_work, capture_mode=capture_mode)
                        for total in (0, 1025, 16385):
                            counts_np = _counts_for_total(total)
                            counts.assign(counts_np)
                            output.assign(_initial_output(device))
                            counter.fill_(2)
                            owner.launch()
                            np.testing.assert_array_equal(counter.numpy(), [0])
                            np.testing.assert_array_equal(
                                _bits(output),
                                _eager_prefix_result(prefix_scatter_kernel, values, targets, counts_np, device),
                            )
                    finally:
                        owner.destroy()


class TestDeterministicSortPrefix(DeterministicTestBase):
    """Test captured deterministic launches that sort a prefix sized from the emitted records."""

    deterministic_modules = (scatter_module,)


def _add(name, devices=cuda_devices):
    add_function_test(TestDeterministicSortPrefix, name, globals()[name], devices=devices)


for _name in (
    "test_graph_capture_sort_prefix_matches_eager",
    "test_graph_capture_sort_prefix_restores_sentinels",
    "test_graph_capture_sort_prefix_overflow",
    "test_select_sort_prefix_clamps_like_eager",
    "test_graph_capture_sort_prefix_non_geometric_capacity",
    "test_capture_while_sort_prefix_on_joined_side_stream",
    "test_capture_while_sort_prefix_changes_per_iteration",
    "test_graph_capture_sort_prefix_concurrent_graphs",
    "test_graph_capture_default_scatter_graph_is_branch",
    "test_graph_capture_sort_prefix_graph_branch_rejected",
    "test_graph_capture_sort_prefix_setting_is_per_capture",
    "test_external_capture_sort_prefix_rejected",
    "test_external_capture_default_scatter_replays",
    "test_owned_capture_sort_prefix_modes",
):
    _add(_name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
