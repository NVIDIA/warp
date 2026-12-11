# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import threading
import unittest

import numpy as np

import warp as wp
from warp._src.utils import check_p2p
from warp.tests.unittest_utils import *


@wp.kernel
def inc(a: wp.array[float]):
    tid = wp.tid()
    a[tid] = a[tid] + 1.0


@wp.kernel
def inc_new(src: wp.array[float], dst: wp.array[float]):
    tid = wp.tid()
    dst[tid] = src[tid] + 1.0


@wp.kernel
def sum(a: wp.array[float], b: wp.array[float], c: wp.array[float]):
    tid = wp.tid()
    c[tid] = a[tid] + b[tid]


# number of elements to use for testing
N = 10 * 1024 * 1024


def test_stream_set(test, device):
    device = wp.get_device(device)

    old_stream = device.stream
    new_stream = wp.Stream(device)

    try:
        wp.set_stream(new_stream, device)

        test.assertTrue(device.has_stream)
        test.assertEqual(device.stream, new_stream)

    finally:
        # restore original stream
        wp.set_stream(old_stream, device)


def test_stream_arg_explicit_sync(test, device):
    a = wp.zeros(N, dtype=float, device=device)
    b = wp.full(N, 42, dtype=float, device=device)
    c = wp.empty(N, dtype=float, device=device)

    old_stream = wp.get_stream(device)
    new_stream = wp.Stream(device)

    # allocations need to be explicitly synced before launching work using stream arguments
    new_stream.wait_stream(old_stream)

    # launch work on new stream
    wp.launch(inc, dim=a.size, inputs=[a], stream=new_stream)
    wp.copy(b, a, stream=new_stream)
    wp.launch(inc, dim=a.size, inputs=[a], stream=new_stream)
    wp.copy(c, a, stream=new_stream)
    wp.launch(inc, dim=a.size, inputs=[a], stream=new_stream)

    assert_np_equal(a.numpy(), np.full(N, fill_value=3.0))
    assert_np_equal(b.numpy(), np.full(N, fill_value=1.0))
    assert_np_equal(c.numpy(), np.full(N, fill_value=2.0))


def test_stream_scope_implicit_sync(test, device):
    with wp.ScopedDevice(device):
        a = wp.zeros(N, dtype=float)
        b = wp.full(N, 42, dtype=float)
        c = wp.empty(N, dtype=float)

        old_stream = wp.get_stream()
        new_stream = wp.Stream()

        # launch work on new stream
        # allocations are implicitly synced when entering wp.ScopedStream
        with wp.ScopedStream(new_stream):
            assert wp.get_stream() == new_stream

            wp.launch(inc, dim=a.size, inputs=[a])
            wp.copy(b, a)
            wp.launch(inc, dim=a.size, inputs=[a])
            wp.copy(c, a)
            wp.launch(inc, dim=a.size, inputs=[a])

        assert wp.get_stream() == old_stream

        assert_np_equal(a.numpy(), np.full(N, fill_value=3.0))
        assert_np_equal(b.numpy(), np.full(N, fill_value=1.0))
        assert_np_equal(c.numpy(), np.full(N, fill_value=2.0))


def test_stream_arg_synchronize(test, device):
    a = wp.zeros(N, dtype=float, device=device)
    b = wp.empty(N, dtype=float, device=device)
    c = wp.empty(N, dtype=float, device=device)
    d = wp.empty(N, dtype=float, device=device)

    stream1 = wp.get_stream(device)
    stream2 = wp.Stream(device)
    stream3 = wp.Stream(device)

    wp.launch(inc, dim=N, inputs=[a], device=device)

    # b and c depend on a
    wp.synchronize_stream(stream1)
    wp.launch(inc_new, dim=N, inputs=[a, b], stream=stream2)
    wp.launch(inc_new, dim=N, inputs=[a, c], stream=stream3)

    # d depends on b and c
    wp.synchronize_stream(stream2)
    wp.synchronize_stream(stream3)
    wp.launch(sum, dim=N, inputs=[b, c, d], device=device)

    assert_np_equal(a.numpy(), np.full(N, fill_value=1.0))
    assert_np_equal(b.numpy(), np.full(N, fill_value=2.0))
    assert_np_equal(c.numpy(), np.full(N, fill_value=2.0))
    assert_np_equal(d.numpy(), np.full(N, fill_value=4.0))


def test_stream_arg_wait_event(test, device):
    a = wp.zeros(N, dtype=float, device=device)
    b = wp.empty(N, dtype=float, device=device)
    c = wp.empty(N, dtype=float, device=device)
    d = wp.empty(N, dtype=float, device=device)

    stream1 = wp.get_stream(device)
    stream2 = wp.Stream(device)
    stream3 = wp.Stream(device)

    event1 = wp.Event(device)
    event2 = wp.Event(device)
    event3 = wp.Event(device)

    wp.launch(inc, dim=N, inputs=[a], stream=stream1)
    stream1.record_event(event1)

    # b and c depend on a
    stream2.wait_event(event1)
    stream3.wait_event(event1)
    wp.launch(inc_new, dim=N, inputs=[a, b], stream=stream2)
    stream2.record_event(event2)
    wp.launch(inc_new, dim=N, inputs=[a, c], stream=stream3)
    stream3.record_event(event3)

    # d depends on b and c
    stream1.wait_event(event2)
    stream1.wait_event(event3)
    wp.launch(sum, dim=N, inputs=[b, c, d], stream=stream1)

    assert_np_equal(a.numpy(), np.full(N, fill_value=1.0))
    assert_np_equal(b.numpy(), np.full(N, fill_value=2.0))
    assert_np_equal(c.numpy(), np.full(N, fill_value=2.0))
    assert_np_equal(d.numpy(), np.full(N, fill_value=4.0))


def test_stream_arg_wait_stream(test, device):
    a = wp.zeros(N, dtype=float, device=device)
    b = wp.empty(N, dtype=float, device=device)
    c = wp.empty(N, dtype=float, device=device)
    d = wp.empty(N, dtype=float, device=device)

    stream1 = wp.get_stream(device)
    stream2 = wp.Stream(device)
    stream3 = wp.Stream(device)

    wp.launch(inc, dim=N, inputs=[a], stream=stream1)

    # b and c depend on a
    stream2.wait_stream(stream1)
    stream3.wait_stream(stream1)
    wp.launch(inc_new, dim=N, inputs=[a, b], stream=stream2)
    wp.launch(inc_new, dim=N, inputs=[a, c], stream=stream3)

    # d depends on b and c
    stream1.wait_stream(stream2)
    stream1.wait_stream(stream3)
    wp.launch(sum, dim=N, inputs=[b, c, d], stream=stream1)

    assert_np_equal(a.numpy(), np.full(N, fill_value=1.0))
    assert_np_equal(b.numpy(), np.full(N, fill_value=2.0))
    assert_np_equal(c.numpy(), np.full(N, fill_value=2.0))
    assert_np_equal(d.numpy(), np.full(N, fill_value=4.0))


def test_stream_scope_synchronize(test, device):
    with wp.ScopedDevice(device):
        a = wp.zeros(N, dtype=float)
        b = wp.empty(N, dtype=float)
        c = wp.empty(N, dtype=float)
        d = wp.empty(N, dtype=float)

        stream2 = wp.Stream()
        stream3 = wp.Stream()

        wp.launch(inc, dim=N, inputs=[a])

        # b and c depend on a
        wp.synchronize_stream()
        with wp.ScopedStream(stream2):
            wp.launch(inc_new, dim=N, inputs=[a, b])
        with wp.ScopedStream(stream3):
            wp.launch(inc_new, dim=N, inputs=[a, c])

        # d depends on b and c
        wp.synchronize_stream(stream2)
        wp.synchronize_stream(stream3)
        wp.launch(sum, dim=N, inputs=[b, c, d])

        assert_np_equal(a.numpy(), np.full(N, fill_value=1.0))
        assert_np_equal(b.numpy(), np.full(N, fill_value=2.0))
        assert_np_equal(c.numpy(), np.full(N, fill_value=2.0))
        assert_np_equal(d.numpy(), np.full(N, fill_value=4.0))


def test_stream_scope_wait_event(test, device):
    with wp.ScopedDevice(device):
        a = wp.zeros(N, dtype=float)
        b = wp.empty(N, dtype=float)
        c = wp.empty(N, dtype=float)
        d = wp.empty(N, dtype=float)

        stream2 = wp.Stream()
        stream3 = wp.Stream()

        event1 = wp.Event()
        event2 = wp.Event()
        event3 = wp.Event()

        wp.launch(inc, dim=N, inputs=[a])
        wp.record_event(event1)

        # b and c depend on a
        with wp.ScopedStream(stream2):
            wp.wait_event(event1)
            wp.launch(inc_new, dim=N, inputs=[a, b])
            wp.record_event(event2)
        with wp.ScopedStream(stream3):
            wp.wait_event(event1)
            wp.launch(inc_new, dim=N, inputs=[a, c])
            wp.record_event(event3)

        # d depends on b and c
        wp.wait_event(event2)
        wp.wait_event(event3)
        wp.launch(sum, dim=N, inputs=[b, c, d])

        assert_np_equal(a.numpy(), np.full(N, fill_value=1.0))
        assert_np_equal(b.numpy(), np.full(N, fill_value=2.0))
        assert_np_equal(c.numpy(), np.full(N, fill_value=2.0))
        assert_np_equal(d.numpy(), np.full(N, fill_value=4.0))


def test_stream_scope_wait_stream(test, device):
    with wp.ScopedDevice(device):
        a = wp.zeros(N, dtype=float)
        b = wp.empty(N, dtype=float)
        c = wp.empty(N, dtype=float)
        d = wp.empty(N, dtype=float)

        stream1 = wp.get_stream()
        stream2 = wp.Stream()
        stream3 = wp.Stream()

        wp.launch(inc, dim=N, inputs=[a])

        # b and c depend on a
        with wp.ScopedStream(stream2):
            wp.wait_stream(stream1)
            wp.launch(inc_new, dim=N, inputs=[a, b])
        with wp.ScopedStream(stream3):
            wp.wait_stream(stream1)
            wp.launch(inc_new, dim=N, inputs=[a, c])

        # d depends on b and c
        wp.wait_stream(stream2)
        wp.wait_stream(stream3)
        wp.launch(sum, dim=N, inputs=[b, c, d])

        assert_np_equal(a.numpy(), np.full(N, fill_value=1.0))
        assert_np_equal(b.numpy(), np.full(N, fill_value=2.0))
        assert_np_equal(c.numpy(), np.full(N, fill_value=2.0))
        assert_np_equal(d.numpy(), np.full(N, fill_value=4.0))


def test_event_synchronize(test, device):
    stream = wp.get_stream(device)

    a_host = wp.empty(N, dtype=float, device="cpu", pinned=True)
    b_host = wp.empty(N, dtype=float, device="cpu", pinned=True)

    # initialize GPU array and do an asynchronous readback
    a = wp.full(N, 17, dtype=float, device=device)
    wp.copy(a_host, a)
    a_event = stream.record_event()

    b = wp.full(N, 42, dtype=float, device=device)
    wp.copy(b_host, b)
    b_event = stream.record_event()

    wp.synchronize_event(a_event)
    assert_np_equal(a_host.numpy(), np.full(N, fill_value=17.0))

    wp.synchronize_event(b_event)
    assert_np_equal(b_host.numpy(), np.full(N, fill_value=42.0))


def test_event_elapsed_time(test, device):
    stream = wp.get_stream(device)
    e1 = wp.Event(device, enable_timing=True)
    e2 = wp.Event(device, enable_timing=True)

    a = wp.zeros(N, dtype=float, device=device)

    stream.record_event(e1)
    wp.launch(inc, dim=N, inputs=[a], device=device)
    stream.record_event(e2)

    elapsed = wp.get_event_elapsed_time(e1, e2)

    test.assertGreater(elapsed, 0)


def test_event_elapsed_time_graph(test, device):
    stream = wp.get_stream(device)
    e1 = wp.Event(device, enable_timing=True)
    e2 = wp.Event(device, enable_timing=True)

    a = wp.zeros(N, dtype=float, device=device)

    wp.load_module(device=device)

    with wp.ScopedCapture(device, force_module_load=False) as capture:
        stream.record_event(e1)
        wp.launch(inc, dim=N, inputs=[a], device=device)
        stream.record_event(e2)

    wp.capture_launch(capture.graph)

    wp.synchronize_device(device)

    elapsed = wp.get_event_elapsed_time(e1, e2)

    test.assertGreater(elapsed, 0)


def test_event_external(test, device):
    with wp.ScopedDevice(device):
        # event used to synchronize two graphs (external event)
        event = wp.Event()

        n = 1_000_000
        a = wp.zeros(n, dtype=float)
        b = wp.zeros(n, dtype=float)
        c = wp.zeros(n, dtype=float)

        with wp.ScopedCapture() as capture1:
            wp.launch(inc, dim=n, inputs=[a])
            wp.launch(inc, dim=n, inputs=[b])
            # record in first graph
            wp.record_event(event, external=True)

        with wp.ScopedCapture() as capture2:
            # wait in second graph
            wp.wait_event(event, external=True)
            wp.launch(sum, dim=n, inputs=[a, b, c])

        stream1 = wp.Stream()
        stream2 = wp.Stream()
        num_iters = 10

        for _ in range(num_iters):
            # Launch graphs on different streams, but they should be
            # synchronized using the external event.
            wp.capture_launch(capture1.graph, stream=stream1)
            wp.capture_launch(capture2.graph, stream=stream2)

        expected = np.full(n, 2 * num_iters, dtype=np.float32)
        assert_np_equal(c.numpy(), expected)


def test_stream_priority_basics(test, device):
    standard_stream = wp.Stream(device)
    test.assertEqual(standard_stream.priority, 0, "Default priority of streams must be 0.")

    # Create a high-priority stream with a priority value that is smaller than -1 (clamping expected)
    stream_hi = wp.Stream(device, priority=-100)

    # Create a low-priority stream with a priority value that is greater than 0 (clamping expected)
    stream_lo = wp.Stream(device, priority=100)

    if stream_lo.priority == stream_hi.priority:
        test.skipTest("Device must support stream priorities.")

    test.assertEqual(stream_hi.priority, -1)

    test.assertEqual(stream_lo.priority, 0)

    with test.assertRaises(TypeError):
        stream_invalid_priority = wp.Stream(device, priority=0.5)


def test_stream_priority_timings(test, device):
    total_size = 256 * 1024 * 1024
    each_size = 128 * 1024 * 1024

    array_lo = wp.zeros(total_size, dtype=wp.float32, device=device)
    array_hi = wp.zeros(total_size, dtype=wp.float32, device=device)

    stream_lo = wp.Stream(device, 0)
    stream_hi = wp.Stream(device, -1)

    if stream_lo.priority == stream_hi.priority:
        test.skipTest("Device must support stream priorities.")

    # Create some events
    start_lo_event = wp.Event(device, enable_timing=True)
    start_hi_event = wp.Event(device, enable_timing=True)
    end_lo_event = wp.Event(device, enable_timing=True)
    end_hi_event = wp.Event(device, enable_timing=True)

    wp.synchronize_device(device)

    stream_lo.record_event(start_lo_event)
    stream_hi.record_event(start_hi_event)

    for copy_offset in range(0, total_size, each_size):
        wp.copy(array_lo, array_lo, copy_offset, copy_offset, each_size, stream_lo)
        wp.copy(array_hi, array_hi, copy_offset, copy_offset, each_size, stream_hi)

    stream_lo.record_event(end_lo_event)
    stream_hi.record_event(end_hi_event)

    # get elapsed time between the two events
    elapsed_lo = wp.get_event_elapsed_time(start_lo_event, end_lo_event)
    elapsed_hi = wp.get_event_elapsed_time(start_hi_event, end_hi_event)

    test.assertLess(elapsed_hi, elapsed_lo, "Copies on higher-priority stream should be faster.")


@wp.kernel
def sum_threads(sum: wp.array[wp.uint64]):
    i = wp.tid()
    wp.atomic_add(sum, 0, wp.uint64(1))


def test_stream_event_is_complete(test, device):
    with wp.ScopedDevice(device):
        stream = wp.Stream()
        event = wp.Event()
        # No operations on stream, should be complete
        test.assertTrue(stream.is_complete)

        # Event not recorded yet, should be complete
        test.assertTrue(event.is_complete)

        a = wp.zeros(1, dtype=wp.uint64)

        threads = 1024 * 1024 * 64

        with wp.ScopedStream(stream):
            # Launch some work on the stream and reuse the event

            for iter in range(5):
                # Kernel takes about 1 ms to run on an RTX 3090
                wp.launch(sum_threads, dim=threads, outputs=[a])

                stream.record_event(event)

                # Kernel should still be running
                test.assertFalse(stream.is_complete)

                # Event should not be finished
                test.assertFalse(event.is_complete)

                # Force the stream operations to complete
                wp.synchronize_stream(stream)

                # Now all operations are complete
                test.assertTrue(stream.is_complete)
                test.assertTrue(event.is_complete)

                # Verify result
                test.assertEqual(a.numpy()[0], (iter + 1) * threads)


def test_graph_destroy_during_capture(test, device):
    with wp.ScopedDevice(device):
        n = 10
        a = wp.zeros(n, dtype=float)

        with wp.ScopedCapture() as capture1:
            wp.launch(inc, dim=n, inputs=[a])

        wp.capture_launch(capture1.graph)

        with wp.ScopedCapture() as capture2:
            del capture1  # <--- should be deferred
            wp.launch(inc, dim=n, inputs=[a])

        wp.capture_launch(capture2.graph)

        assert_np_equal(a.numpy(), np.full(n, 2, dtype=np.float32))


def test_stream_synchronize_cpu(test, _):
    with wp.ScopedDevice("cpu"):
        # this should not raise an exception (like wp.synchronize_device())
        wp.synchronize_stream()


def test_synchronize_during_capture(test, device):
    with wp.ScopedDevice(device):
        with test.assertRaisesRegex(RuntimeError, "Cannot synchronize device"):
            with wp.ScopedCapture():
                wp.synchronize()

        with test.assertRaisesRegex(RuntimeError, "Cannot synchronize device"):
            with wp.ScopedCapture():
                wp.synchronize_device()

        with test.assertRaisesRegex(RuntimeError, "Cannot synchronize stream"):
            with wp.ScopedCapture():
                wp.synchronize_stream()

        with test.assertRaisesRegex(RuntimeError, "Cannot synchronize event"):
            e = wp.Event(device)
            with wp.ScopedCapture():
                wp.synchronize_event(e)


devices = get_selected_cuda_test_devices()


class TestStreams(unittest.TestCase):
    def test_stream_exceptions(self):
        cpu_device = wp.get_device("cpu")

        # Can't set the stream on a CPU device
        with self.assertRaises(RuntimeError):
            stream0 = wp.Stream()
            cpu_device.stream = stream0

        # Can't create a stream on the CPU
        with self.assertRaises(RuntimeError):
            wp.Stream(device="cpu")

        # Can't create an event with CPU device
        with self.assertRaises(RuntimeError):
            wp.Event(device=cpu_device)

        # Can't get the stream on a CPU device
        with self.assertRaises(RuntimeError):
            cpu_stream = cpu_device.stream

    @unittest.skipUnless(len(wp.get_cuda_devices()) > 1, "Requires at least two CUDA devices")
    @unittest.skipUnless(check_p2p(), "Peer-to-Peer transfers not supported")
    def test_stream_arg_graph_mgpu(self):
        wp.load_module(device="cuda:0")
        wp.load_module(device="cuda:1")

        # Peer-to-peer copies are not possible during graph capture if the arrays were
        # allocated using pooled allocators and mempool access is not enabled.
        # Here, we force default CUDA allocators and pre-allocate the memory.
        with wp.ScopedMempool("cuda:0", False), wp.ScopedMempool("cuda:1", False):
            # resources on GPU 0
            stream0 = wp.get_stream("cuda:0")
            a0 = wp.zeros(N, dtype=float, device="cuda:0")
            b0 = wp.empty(N, dtype=float, device="cuda:0")
            c0 = wp.empty(N, dtype=float, device="cuda:0")

            # resources on GPU 1
            stream1 = wp.get_stream("cuda:1")
            a1 = wp.zeros(N, dtype=float, device="cuda:1")

            # start recording on stream0
            wp.capture_begin(stream=stream0, force_module_load=False)
            try:
                # branch into stream1
                stream1.wait_stream(stream0)

                # launch concurrent kernels on each stream
                wp.launch(inc, dim=N, inputs=[a0], stream=stream0)
                wp.launch(inc, dim=N, inputs=[a1], stream=stream1)

                # wait for stream1 to finish
                stream0.wait_stream(stream1)

                # copy values from stream1
                wp.copy(b0, a1, stream=stream0)

                # compute sum
                wp.launch(sum, dim=N, inputs=[a0, b0, c0], stream=stream0)
            finally:
                # finish recording on stream0
                g = wp.capture_end(stream=stream0)

            # replay
            num_iters = 10
            for _ in range(num_iters):
                wp.capture_launch(g, stream=stream0)

            # check results
            assert_np_equal(c0.numpy(), np.full(N, fill_value=2 * num_iters))

    @unittest.skipUnless(len(wp.get_cuda_devices()) > 1, "Requires at least two CUDA devices")
    @unittest.skipUnless(check_p2p(), "Peer-to-Peer transfers not supported")
    def test_stream_scope_graph_mgpu(self):
        wp.load_module(device="cuda:0")
        wp.load_module(device="cuda:1")

        # Peer-to-peer copies are not possible during graph capture if the arrays were
        # allocated using pooled allocators and mempool access is not enabled.
        # Here, we force default CUDA allocators and pre-allocate the memory.
        with wp.ScopedMempool("cuda:0", False), wp.ScopedMempool("cuda:1", False):
            # resources on GPU 0
            with wp.ScopedDevice("cuda:0"):
                stream0 = wp.get_stream()
                a0 = wp.zeros(N, dtype=float)
                b0 = wp.empty(N, dtype=float)
                c0 = wp.empty(N, dtype=float)

            # resources on GPU 1
            with wp.ScopedDevice("cuda:1"):
                stream1 = wp.get_stream()
                a1 = wp.zeros(N, dtype=float)

            # capture graph
            with wp.ScopedDevice("cuda:0"):
                # start recording
                wp.capture_begin(force_module_load=False)
                try:
                    with wp.ScopedDevice("cuda:1"):
                        # branch into stream1
                        wp.wait_stream(stream0)

                        wp.launch(inc, dim=N, inputs=[a1])

                    wp.launch(inc, dim=N, inputs=[a0])

                    # wait for stream1 to finish
                    wp.wait_stream(stream1)

                    # copy values from stream1
                    wp.copy(b0, a1)

                    # compute sum
                    wp.launch(sum, dim=N, inputs=[a0, b0, c0])
                finally:
                    # finish recording
                    g = wp.capture_end()

            # replay
            with wp.ScopedDevice("cuda:0"):
                num_iters = 10
                for _ in range(num_iters):
                    wp.capture_launch(g)

            # check results
            assert_np_equal(c0.numpy(), np.full(N, fill_value=2 * num_iters))

    def test_stream_new_del(self):
        """Delete a stream that was allocated without initialization."""
        instance = wp.Stream.__new__(wp.Stream)
        instance.__del__()

    def test_event_new_del(self):
        """Delete an event that was allocated without initialization."""
        instance = wp.Event.__new__(wp.Event)
        instance.__del__()


def test_stream_is_blocking(test, device):
    """Report Warp-created streams as blocking."""
    warp_stream = wp.Stream(device)
    test.assertTrue(warp_stream.is_blocking)

    # The default device stream is also blocking
    test.assertTrue(device.stream.is_blocking)

    # The null stream is also blocking
    test.assertTrue(device.null_stream.is_blocking)

    # When wrapping an external handle, is_blocking is lazily evaluated via the CUDA API.
    # Wrapping a known-blocking handle exercises this path and should still return True.
    wrapped = wp.Stream(device, cuda_stream=warp_stream.cuda_stream)
    test.assertIsNone(wrapped._is_blocking)  # not yet evaluated
    test.assertTrue(wrapped.is_blocking)  # triggers native query
    test.assertTrue(wrapped._is_blocking)  # now cached


def test_native_scratch_during_other_capture(test, device):
    """Release scan scratch while an unrelated stream captures a graph."""
    if not device.is_mempool_supported:
        test.skipTest("Without mempools, cudaMalloc() is not allowed during graph capture")

    capture_stream = wp.Stream(device)
    worker = wp.Stream(device)
    captured = wp.zeros(4, dtype=float, device=device)
    values = wp.array([3, 1, 4, 1], dtype=wp.int32, device=device)
    result = wp.empty_like(values)
    wp.synchronize_device(device)

    with wp.ScopedCapture(device, stream=capture_stream, capture_mode=wp.CaptureMode.RELAXED) as capture:
        wp.launch(inc, dim=4, inputs=[captured], stream=capture_stream)
        with wp.ScopedStream(worker, sync_enter=False):
            wp.utils.array_scan(values, result)

    wp.synchronize_stream(worker)
    np.testing.assert_array_equal(result.numpy(), [3, 4, 8, 9])
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(captured.numpy(), [1.0, 1.0, 1.0, 1.0])


def test_sort_cache_release_during_other_capture(test, device):
    """Release a stream's cached sort scratch while an unrelated stream captures a graph.

    The sort runs before the capture, so only the release of its cache happens during the capture,
    which must succeed without relaxing the capture mode.
    """
    sort_stream = wp.Stream(device)
    count = 4
    keys = wp.zeros(2 * count, dtype=wp.int32, device=device)
    values = wp.zeros(2 * count, dtype=wp.int32, device=device)
    with wp.ScopedStream(sort_stream):
        wp.utils.radix_sort_pairs(keys, values, count)
    wp.synchronize_device(device)

    capture_stream = wp.Stream(device)
    counts = wp.zeros(4, dtype=float, device=device)
    with wp.ScopedCapture(device, stream=capture_stream, capture_mode=wp.CaptureMode.THREAD_LOCAL) as capture:
        wp.launch(inc, dim=4, inputs=[counts], stream=capture_stream)
        del sort_stream  # releases its cached sort scratch
        wp.launch(inc, dim=4, inputs=[counts], stream=capture_stream)

    wp.capture_launch(capture.graph, stream=capture_stream)
    np.testing.assert_array_equal(counts.numpy(), [2.0, 2.0, 2.0, 2.0])


def test_numpy_from_threads(test, device):
    """Read CUDA arrays with numpy() from several threads at once.

    The reads must leave the device's current stream and the default device unchanged, so a graph
    capture on the current stream still works afterward.
    """
    stream = device.stream
    n = 16
    base = wp.full(n, 7.0, dtype=float, device=device)
    indices = wp.array(np.arange(n - 1, -1, -1, dtype=np.int32), device=device)
    arrays = [
        wp.full(n, 1.0, dtype=float, device=device),
        wp.full(n, 2.0, dtype=float, device=device),
        wp.indexedarray(base, [indices]),
        wp.indexedarray(base, [indices]),
    ]
    results = [None] * len(arrays)
    barrier = threading.Barrier(len(arrays))

    def read(i):
        barrier.wait()
        for _ in range(500):
            results[i] = arrays[i].numpy()

    try:
        with wp.ScopedDevice("cpu"):
            threads = [threading.Thread(target=read, args=(i,)) for i in range(len(arrays))]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            test.assertIs(device.stream, stream, "numpy() changed the device's current stream")
            test.assertTrue(wp.get_device().is_cpu, "numpy() changed the default device")

        for src, result in zip(arrays, results, strict=True):
            assert_np_equal(result, src.numpy())

        a = arrays[0]
        with wp.ScopedCapture(device) as capture:
            wp.launch(inc, dim=n, inputs=[a], device=device)
        wp.capture_launch(capture.graph)
        assert_np_equal(a.numpy(), np.full(n, 2.0, dtype=np.float32))
    finally:
        # don't leave the device on another stream for later tests
        wp.set_stream(stream, device)


add_function_test(TestStreams, "test_stream_set", test_stream_set, devices=devices)
add_function_test(TestStreams, "test_stream_arg_explicit_sync", test_stream_arg_explicit_sync, devices=devices)
add_function_test(TestStreams, "test_stream_scope_implicit_sync", test_stream_scope_implicit_sync, devices=devices)

add_function_test(TestStreams, "test_stream_arg_synchronize", test_stream_arg_synchronize, devices=devices)
add_function_test(TestStreams, "test_stream_arg_wait_event", test_stream_arg_wait_event, devices=devices)
add_function_test(TestStreams, "test_stream_arg_wait_stream", test_stream_arg_wait_stream, devices=devices)
add_function_test(TestStreams, "test_stream_scope_synchronize", test_stream_scope_synchronize, devices=devices)
add_function_test(TestStreams, "test_stream_scope_wait_event", test_stream_scope_wait_event, devices=devices)
add_function_test(TestStreams, "test_stream_scope_wait_stream", test_stream_scope_wait_stream, devices=devices)
add_function_test(TestStreams, "test_stream_priority_basics", test_stream_priority_basics, devices=devices)
add_function_test(TestStreams, "test_stream_priority_timings", test_stream_priority_timings, devices=devices)
add_function_test(TestStreams, "test_stream_event_is_complete", test_stream_event_is_complete, devices=devices)

add_function_test(TestStreams, "test_event_synchronize", test_event_synchronize, devices=devices)
add_function_test(TestStreams, "test_event_elapsed_time", test_event_elapsed_time, devices=devices)
add_function_test(TestStreams, "test_event_elapsed_time_graph", test_event_elapsed_time_graph, devices=devices)
add_function_test(TestStreams, "test_event_external", test_event_external, devices=devices)

add_function_test(TestStreams, "test_graph_destroy_during_capture", test_graph_destroy_during_capture, devices=devices)

add_function_test(TestStreams, "test_stream_synchronize_cpu", test_stream_synchronize_cpu, devices=None)
add_function_test(TestStreams, "test_synchronize_during_capture", test_synchronize_during_capture, devices=devices)
add_function_test(TestStreams, "test_stream_is_blocking", test_stream_is_blocking, devices=devices)

add_function_test(
    TestStreams, "test_native_scratch_during_other_capture", test_native_scratch_during_other_capture, devices=devices
)
add_function_test(
    TestStreams,
    "test_sort_cache_release_during_other_capture",
    test_sort_cache_release_during_other_capture,
    devices=devices,
)
add_function_test(TestStreams, "test_numpy_from_threads", test_numpy_from_threads, devices=devices)

if __name__ == "__main__":
    unittest.main(verbosity=2)
