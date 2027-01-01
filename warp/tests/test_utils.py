# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import ctypes
import gc
import io
import os
import subprocess
import sys
import unittest
import warnings
from unittest.mock import patch

from warp._src import context as _context
from warp._src import logger as _logger
from warp._src.logger import log_warning
from warp.tests.unittest_utils import *


@wp.kernel
def quat_between_vectors_kernel(
    a: wp.array[wp.vec3], b: wp.array[wp.vec3], rotations: wp.array[wp.quat], rotated: wp.array[wp.vec3]
):
    i = wp.tid()
    q = wp.quat_between_vectors(a[i], b[i])
    rotations[i] = q
    rotated[i] = wp.quat_rotate(q, wp.normalize(a[i]))


def test_quat_between_opposite_vectors(test, device):
    directions = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 2.0, 3.0], [-2.0, 5.0, -3.0], [1.0, 1.0, 1.0]],
        dtype=np.float32,
    )
    rng = np.random.default_rng(113)
    oblique = rng.normal(size=(256, 3)).astype(np.float32)
    roundoff_source = np.array([[-8633.081, -17956.49, 16955.676]], dtype=np.float32)
    roundoff_target = np.array([[500.75583, 1041.5536, -983.5022]], dtype=np.float32)
    sources = np.concatenate([directions, -2 * directions, 3.7 * oblique, roundoff_source])
    targets = np.concatenate([-directions, 2 * directions, -0.23 * oblique, roundoff_target])
    a = wp.array(sources, dtype=wp.vec3, device=device)
    b = wp.array(targets, dtype=wp.vec3, device=device)
    rotations = wp.empty(len(sources), dtype=wp.quat, device=device)
    rotated = wp.empty(len(sources), dtype=wp.vec3, device=device)
    wp.launch(quat_between_vectors_kernel, dim=len(sources), inputs=[a, b, rotations, rotated], device=device)
    expected = targets / np.linalg.norm(targets, axis=-1, keepdims=True)
    np.testing.assert_allclose(rotated.numpy(), expected, rtol=2e-6, atol=2e-6)
    q = rotations.numpy()
    np.testing.assert_allclose(np.linalg.norm(q, axis=-1), 1.0, rtol=2e-6)
    np.testing.assert_allclose(q[:, 3], 0.0, atol=2e-6)
    np.testing.assert_array_equal(a.numpy(), sources)
    np.testing.assert_array_equal(b.numpy(), targets)


def test_quat_between_vectors_preserves_regular_rotations(test, device):
    rng = np.random.default_rng(31)
    sources = rng.normal(size=(64, 3)).astype(np.float32)
    targets = rng.normal(size=(64, 3)).astype(np.float32)
    sources = np.concatenate([sources, [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]).astype(np.float32)
    targets = np.concatenate([targets, [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]]).astype(np.float32)
    a = wp.array(sources, dtype=wp.vec3, device=device)
    b = wp.array(targets, dtype=wp.vec3, device=device)
    q = wp.empty(len(sources), dtype=wp.quat, device=device)
    rotated = wp.empty(len(sources), dtype=wp.vec3, device=device)
    wp.launch(quat_between_vectors_kernel, dim=len(sources), inputs=[a, b, q, rotated], device=device)
    expected = targets[:65] / np.linalg.norm(targets[:65], axis=-1, keepdims=True)
    np.testing.assert_allclose(rotated.numpy()[:65], expected, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(q.numpy()[-3:], [[0.0, 0.0, 0.0, 1.0]] * 3, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(q.numpy(), axis=-1), 1.0, rtol=2e-6)


def test_quat_between_nearly_opposite_vectors_preserves_rotation_plane(test, device):
    """Nearly opposite vectors keep the rotation axis in their cross-product plane."""
    sources = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    targets = np.array([[0.0, 5.0e-7, -1.0]], dtype=np.float32)
    a = wp.array(sources, dtype=wp.vec3, device=device)
    b = wp.array(targets, dtype=wp.vec3, device=device)
    rotations = wp.empty(1, dtype=wp.quat, device=device)
    rotated = wp.empty(1, dtype=wp.vec3, device=device)

    wp.launch(quat_between_vectors_kernel, dim=1, inputs=[a, b, rotations, rotated], device=device)

    source = sources[0] / np.linalg.norm(sources[0])
    target = targets[0] / np.linalg.norm(targets[0])
    expected_axis = np.cross(source, target)
    expected_axis /= np.linalg.norm(expected_axis)
    quaternion_axis = rotations.numpy()[0, :3]
    quaternion_axis /= np.linalg.norm(quaternion_axis)

    np.testing.assert_allclose(abs(np.dot(quaternion_axis, expected_axis)), 1.0, rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(rotated.numpy()[0], target, rtol=2e-6, atol=2e-6)


def test_array_scan(test, device):
    rng = np.random.default_rng(123)

    dtype_cases = (
        (wp.int32, np.int32, 0),
        (wp.int64, np.int64, 0),
        (wp.float32, np.float32, 1e-3),
        (wp.float64, np.float64, 1e-12),
    )

    for wp_dtype, np_dtype, tolerance in dtype_cases:
        if np.issubdtype(np_dtype, np.integer):
            values = rng.integers(-1000, high=1000, size=100000, dtype=np_dtype)
        else:
            values = rng.uniform(low=-1e6, high=1e6, size=100000).astype(np_dtype)

        expected = np.cumsum(values)

        values = wp.array(values, dtype=wp_dtype, device=device)
        result_inc = wp.zeros_like(values)
        result_exc = wp.zeros_like(values)

        wp.utils.array_scan(values, result_inc, True)
        wp.utils.array_scan(values, result_exc, False)

        result_inc = result_inc.numpy().squeeze()
        result_exc = result_exc.numpy().squeeze()
        error_inc = np.max(np.abs(result_inc - expected)) / abs(expected[-1])
        error_exc = max(np.max(np.abs(result_exc[1:] - expected[:-1])), abs(result_exc[0])) / abs(expected[-2])

        test.assertTrue(error_inc <= tolerance)
        test.assertTrue(error_exc <= tolerance)


def test_array_scan_vector(test, device):
    rng = np.random.default_rng(123)

    dtype_cases = (
        (wp.vec3i, np.int32, 0),
        (wp.vec3l, np.int64, 0),
        (wp.vec3f, np.float32, 1e-3),
        (wp.vec3d, np.float64, 1e-12),
    )

    for wp_dtype, np_dtype, tolerance in dtype_cases:
        if np.issubdtype(np_dtype, np.integer):
            values = rng.integers(-1000, high=1000, size=(100000, 3), dtype=np_dtype)
        else:
            values = rng.uniform(low=-1e6, high=1e6, size=(100000, 3)).astype(np_dtype)

        expected = np.cumsum(values, axis=0)

        values = wp.array(values, dtype=wp_dtype, device=device)
        result_inc = wp.zeros_like(values)
        result_exc = wp.zeros_like(values)

        wp.utils.array_scan(values, result_inc, True)
        wp.utils.array_scan(values, result_exc, False)

        result_inc = result_inc.numpy()
        result_exc = result_exc.numpy()
        error_inc = np.max(np.abs(result_inc - expected)) / np.max(np.abs(expected[-1]))
        error_exc = max(np.max(np.abs(result_exc[1:] - expected[:-1])), np.max(np.abs(result_exc[0]))) / np.max(
            np.abs(expected[-2])
        )

        test.assertTrue(error_inc <= tolerance)
        test.assertTrue(error_exc <= tolerance)


def test_array_scan_strided_views(test, device):
    """Write array-scan results only through a strided output view."""
    scalar_values = np.array((6, -3, 5, 0, -2, 8), dtype=np.int64)
    scalar_base = np.zeros(scalar_values.size * 2, dtype=np.int64)
    scalar_base[::2] = scalar_values

    scalar_values_base = wp.array(scalar_base, dtype=wp.int64, device=device)
    values = scalar_values_base[::2]  # Create a non-contiguous Warp array view.

    sentinel = np.int64(-12345)
    result_inc_base = wp.array(np.full_like(scalar_base, sentinel), dtype=wp.int64, device=device)
    result_exc_base = wp.array(np.full_like(scalar_base, sentinel), dtype=wp.int64, device=device)

    result_inc = result_inc_base[::2]
    result_exc = result_exc_base[::2]

    wp.utils.array_scan(values, result_inc, True)
    wp.utils.array_scan(values, result_exc, False)

    result_inc_base = result_inc_base.numpy()
    result_exc_base = result_exc_base.numpy()
    expected_inc = np.cumsum(scalar_values)
    expected_exc = np.zeros_like(scalar_values)
    expected_exc[1:] = expected_inc[:-1]

    np.testing.assert_array_equal(result_inc_base[::2], expected_inc)
    np.testing.assert_array_equal(result_exc_base[::2], expected_exc)
    np.testing.assert_array_equal(result_inc_base[1::2], sentinel)
    np.testing.assert_array_equal(result_exc_base[1::2], sentinel)

    vector_values = np.array(
        (
            (2.0, -1.0, 4.0),
            (0.5, 3.0, -2.0),
            (-1.5, 0.0, 5.0),
            (4.0, -2.0, 1.0),
        ),
        dtype=np.float64,
    )
    vector_base = np.zeros((vector_values.shape[0] * 2, 3), dtype=np.float64)
    vector_base[1::2] = vector_values

    vector_values_base = wp.array(vector_base, dtype=wp.vec3d, device=device)
    values = vector_values_base[1::2]  # Create a non-contiguous Warp array view.

    sentinel = -999.0
    result_inc_base = wp.array(np.full(vector_base.shape, sentinel, dtype=np.float64), dtype=wp.vec3d, device=device)
    result_exc_base = wp.array(np.full(vector_base.shape, sentinel, dtype=np.float64), dtype=wp.vec3d, device=device)

    result_inc = result_inc_base[1::2]
    result_exc = result_exc_base[1::2]

    wp.utils.array_scan(values, result_inc, True)
    wp.utils.array_scan(values, result_exc, False)

    result_inc_base = result_inc_base.numpy()
    result_exc_base = result_exc_base.numpy()
    expected_inc = np.cumsum(vector_values, axis=0)
    expected_exc = np.zeros_like(vector_values)
    expected_exc[1:] = expected_inc[:-1]

    np.testing.assert_allclose(result_inc_base[1::2], expected_inc)
    np.testing.assert_allclose(result_exc_base[1::2], expected_exc)
    np.testing.assert_allclose(result_inc_base[::2], sentinel)
    np.testing.assert_allclose(result_exc_base[::2], sentinel)


def test_array_scan_stride_range(test, device):
    """Reject scan strides that don't fit the native int32 argument instead of wrapping them."""
    # A byte stride of 2**32 + 4 wraps to 4 when truncated, so a missing range
    # check scans in-bounds elements instead of crashing.
    wrapping_stride = 2**32 + 4
    expected = np.arange(8, dtype=np.int32)
    backing = wp.array(expected, dtype=int, device=device)
    view = wp.array(ptr=backing.ptr, dtype=int, shape=(2,), strides=(wrapping_stride,), capacity=32, device=device)
    contiguous = wp.full(2, -1, dtype=int, device=device)

    # Check the input and the output separately, so a check that only looks at one of them fails.
    with test.assertRaisesRegex(ValueError, rf"array_scan\(\) .*got {wrapping_stride} bytes"):
        wp.utils.array_scan(view, contiguous)

    np.testing.assert_array_equal(contiguous.numpy(), [-1, -1])

    with test.assertRaisesRegex(ValueError, rf"array_scan\(\) .*got {wrapping_stride} bytes"):
        wp.utils.array_scan(contiguous, view)

    np.testing.assert_array_equal(backing.numpy(), expected)


def test_array_scan_single_element_stride_range(test, device):
    """Accept any stride when scanning a single element, since only index 0 is read."""
    backing = wp.array(np.arange(1, 9, dtype=np.int32), dtype=int, device=device)
    single = wp.array(ptr=backing.ptr, dtype=int, shape=(1,), strides=(2**32 + 4,), capacity=32, device=device)
    out = wp.zeros(1, dtype=int, device=device)

    wp.utils.array_scan(single, out)
    np.testing.assert_array_equal(out.numpy(), [1])


def test_array_scan_empty(test, device):
    values = wp.array((), dtype=int, device=device)
    result = wp.array((), dtype=int, device=device)
    wp.utils.array_scan(values, result)


def test_array_scan_error_sizes_mismatch(test, device):
    values = wp.zeros(123, dtype=int, device=device)
    result = wp.zeros(234, dtype=int, device=device)
    with test.assertRaisesRegex(
        RuntimeError,
        r"In and out array storage sizes do not match \(123 vs 234\)$",
    ):
        wp.utils.array_scan(values, result, True)


def test_array_scan_error_dtypes_mismatch(test, device):
    values = wp.zeros(123, dtype=int, device=device)
    result = wp.zeros(123, dtype=float, device=device)
    with test.assertRaisesRegex(
        RuntimeError,
        r"In and out array data types do not match \(int32 vs float32\)$",
    ):
        wp.utils.array_scan(values, result, True)


def test_array_scan_error_unsupported_dtype(test, device):
    values = wp.zeros(123, dtype=wp.vec3h, device=device)
    result = wp.zeros(123, dtype=wp.vec3h, device=device)
    with test.assertRaisesRegex(
        RuntimeError,
        r"Unsupported data type: vec3h$",
    ):
        wp.utils.array_scan(values, result, True)


def test_array_scan_error_device_failure_is_reported(test, device):
    """Verify that a failed device scan raises instead of leaving the output silently unwritten."""
    values = wp.zeros(16, dtype=wp.int32, device=device)
    result = wp.zeros(16, dtype=wp.int32, device=device)

    with (
        patch.object(_context.runtime.core, "wp_array_scan_int_device", lambda *args: False),
        test.assertRaises(RuntimeError),
    ):
        wp.utils.array_scan(values, result, True)


def _scan_temp_storage(count, dtype, device, temp_dtype=wp.uint8):
    nbytes = wp.utils.array_scan_temp_storage_size(count, dtype, device)
    itemsize = wp._src.types.type_size_in_bytes(temp_dtype)
    return wp.empty((nbytes + itemsize - 1) // itemsize, dtype=temp_dtype, device=device)


def test_array_scan_temp_storage(test, device):
    """Verify scans with caller-provided temporary storage match NumPy for all supported types."""
    rng = np.random.default_rng(42)
    n = 4097

    for dtype in (wp.int32, wp.int64, wp.float32, wp.float64, wp.vec3, wp.vec2i):
        length = wp._src.types.type_size(dtype)
        np_type = wp.dtype_to_numpy(wp._src.types.type_scalar_type(dtype))
        values_np = rng.integers(0, 5, size=(n, length)).astype(np_type)
        if length == 1:
            values_np = values_np.reshape(n)
        values = wp.array(values_np, dtype=dtype, device=device)
        result = wp.empty_like(values)

        # One buffer serves both scan kinds and every vector component.
        temp = _scan_temp_storage(n, dtype, device)
        for inclusive in (True, False):
            wp.utils.array_scan(values, result, inclusive=inclusive, temp_storage=temp)
            expected = np.cumsum(values_np, axis=0)
            if not inclusive:
                expected = expected - values_np
            np.testing.assert_allclose(result.numpy(), expected, err_msg=f"{dtype}, inclusive={inclusive}")


def test_array_scan_temp_storage_reuse(test, device):
    """Verify a buffer sized for the largest scan serves smaller scans, whatever its data type."""
    max_n = 100000
    temp = _scan_temp_storage(max_n, wp.float64, device, temp_dtype=wp.int64)

    for n in (1, 129, 4097, 65537, max_n):
        values_np = np.arange(n, dtype=np.float64) % 7
        values = wp.array(values_np, dtype=wp.float64, device=device)
        result = wp.empty_like(values)
        wp.utils.array_scan(values, result, inclusive=False, temp_storage=temp)
        np.testing.assert_allclose(result.numpy(), np.cumsum(values_np) - values_np)


def test_array_scan_temp_storage_size(test, device):
    for alias, dtype in ((int, wp.int32), (float, wp.float32)):
        for count in (0, 4096):
            with test.subTest(alias=alias, count=count):
                test.assertEqual(
                    wp.utils.array_scan_temp_storage_size(count, alias, device),
                    wp.utils.array_scan_temp_storage_size(count, dtype, device),
                )

    for dtype in (wp.int32, wp.int64, wp.float32, wp.float64):
        test.assertEqual(wp.utils.array_scan_temp_storage_size(0, dtype, device), 0)

        sizes = [wp.utils.array_scan_temp_storage_size(n, dtype, device) for n in (1, 1000, 100000, 10000000)]
        if device.is_cpu:
            test.assertEqual(sizes, [0, 0, 0, 0])
        else:
            test.assertGreater(sizes[0], 0)
            test.assertEqual(sizes, sorted(sizes))

        # Vector types scan their components one after another with the same storage.
        vec_type = wp.types.vector(3, dtype)
        test.assertEqual(
            wp.utils.array_scan_temp_storage_size(1000, vec_type, device),
            wp.utils.array_scan_temp_storage_size(1000, dtype, device),
        )

    with test.assertRaisesRegex(ValueError, r"count must be in the range"):
        wp.utils.array_scan_temp_storage_size(-1, wp.int32, device)

    with test.assertRaisesRegex(ValueError, r"count must be in the range"):
        wp.utils.array_scan_temp_storage_size(2**31, wp.int32, device)

    # The largest count the native scan accepts can be sized without allocating.
    largest = wp.utils.array_scan_temp_storage_size(2**31 - 1, wp.float64, device)
    test.assertGreaterEqual(largest, wp.utils.array_scan_temp_storage_size(10000000, wp.float64, device))

    # The query targets the given device, not the current one.
    expected = wp.utils.array_scan_temp_storage_size(4097, wp.int32, device)
    with wp.ScopedDevice("cpu"):
        test.assertEqual(wp.utils.array_scan_temp_storage_size(4097, wp.int32, device), expected)

    with test.assertRaisesRegex(RuntimeError, r"Unsupported data type: vec3h$"):
        wp.utils.array_scan_temp_storage_size(10, wp.vec3h, device)


def test_array_scan_temp_storage_errors(test, device):
    n = 1000
    values = wp.zeros(n, dtype=wp.int32, device=device)
    result = wp.zeros_like(values)
    required = wp.utils.array_scan_temp_storage_size(n, wp.int32, device)

    with test.assertRaisesRegex(RuntimeError, r"temp_storage must be a Warp array, got ndarray$"):
        wp.utils.array_scan(values, result, temp_storage=np.zeros(required, dtype=np.uint8))

    strided = wp.empty(2 * max(required, 8), dtype=wp.uint8, device=device)[::2]
    with test.assertRaisesRegex(RuntimeError, r"temp_storage must be contiguous$"):
        wp.utils.array_scan(values, result, temp_storage=strided)

    if device.is_cpu:
        # CPU scans need no storage, so any CPU buffer is accepted.
        wp.utils.array_scan(values, result, temp_storage=wp.empty(0, dtype=wp.uint8, device=device))
        return

    pattern = rf"temporary storage is too small: {required} bytes required, {{}} bytes provided$"
    with suppress_native_error_output(), test.assertRaisesRegex(RuntimeError, pattern.format(required - 1)):
        wp.utils.array_scan(values, result, temp_storage=wp.empty(required - 1, dtype=wp.uint8, device=device))

    with test.assertRaisesRegex(RuntimeError, pattern.format(0)):
        wp.utils.array_scan(values, result, temp_storage=wp.empty(0, dtype=wp.uint8, device=device))

    with test.assertRaisesRegex(RuntimeError, r"temp_storage device does not match the array device"):
        wp.utils.array_scan(values, result, temp_storage=wp.empty(required, dtype=wp.uint8, device="cpu"))


def test_array_scan_temp_storage_capture_while(test, device):
    """Verify a scan with caller-provided storage inside a conditional body graph, where allocations are rejected."""
    if not wp.is_conditional_graph_supported():
        test.skipTest("Conditional graph nodes not supported")

    n = 4097
    counts_np = (np.arange(n) % 5).astype(np.int32)
    counts = wp.array(counts_np, dtype=wp.int32, device=device)
    offsets = wp.zeros_like(counts)
    temp = _scan_temp_storage(n, wp.int32, device)
    counter = wp.empty(1, dtype=wp.int32, device=device)

    @wp.kernel
    def decrement_counter(c: wp.array[wp.int32]):
        c[0] = c[0] - 1

    def body():
        wp.utils.array_scan(counts, offsets, inclusive=False, temp_storage=temp)
        wp.launch(decrement_counter, dim=1, inputs=[counter], device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        counter.fill_(1)
        wp.capture_while(counter, while_body=body)

    for _ in range(2):
        offsets.zero_()
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(offsets.numpy(), np.cumsum(counts_np) - counts_np)


class _CudaDriverGraph:
    """Captures a CUDA graph through the driver API, as a framework other than Warp would."""

    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1

    def __init__(self, test, stream):
        try:
            self.cuda = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        except OSError:
            test.skipTest("CUDA driver library not found")

        cuda = self.cuda
        cuda.cuStreamBeginCapture_v2.argtypes = [ctypes.c_void_p, ctypes.c_int]
        cuda.cuStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        cuda.cuGraphInstantiateWithFlags.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_ulonglong,
        ]
        cuda.cuGraphLaunch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cuda.cuGraphExecDestroy.argtypes = [ctypes.c_void_p]
        cuda.cuGraphDestroy.argtypes = [ctypes.c_void_p]

        self.test = test
        self.stream = ctypes.c_void_p(stream.cuda_stream)
        self.graph = ctypes.c_void_p()
        self.graph_exec = ctypes.c_void_p()

    def capture(self, func):
        """Run ``func`` inside a driver-level capture and instantiate the resulting graph."""
        self.test.assertEqual(
            self.cuda.cuStreamBeginCapture_v2(self.stream, self.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), 0
        )
        try:
            func()
        finally:
            end_result = self.cuda.cuStreamEndCapture(self.stream, ctypes.byref(self.graph))
        self.test.assertEqual(end_result, 0, "cuStreamEndCapture failed")
        self.test.assertEqual(self.cuda.cuGraphInstantiateWithFlags(ctypes.byref(self.graph_exec), self.graph, 0), 0)

    def launch(self):
        self.test.assertEqual(self.cuda.cuGraphLaunch(self.graph_exec, self.stream), 0)

    def destroy(self):
        if self.graph_exec:
            self.cuda.cuGraphExecDestroy(self.graph_exec)
        if self.graph:
            self.cuda.cuGraphDestroy(self.graph)


@wp.kernel
def _scan_test_decrement_counter(c: wp.array[wp.int32]):
    c[0] = c[0] - 1


def _exclusive_scan_np(values):
    return np.cumsum(values, axis=0, dtype=values.dtype) - values


def _run_foreign_capture_scan(test, device, register_with_warp, conditional):
    """Run scans with caller-provided storage in a CUDA capture that Warp did not start.

    Replays the graph several times with new input so the captured scan must
    read the input and the temporary storage at replay time.
    """
    if conditional and not wp.is_conditional_graph_supported():
        test.skipTest("Conditional graph nodes not supported")

    n = 4097
    rng = np.random.default_rng(7)
    counts = wp.zeros(n, dtype=wp.int32, device=device)
    offsets = wp.zeros_like(counts)
    temp = _scan_temp_storage(n, wp.int32, device)
    counter = wp.zeros(1, dtype=wp.int32, device=device)

    def scan():
        wp.utils.array_scan(counts, offsets, inclusive=False, temp_storage=temp)

    def body():
        scan()
        wp.launch(_scan_test_decrement_counter, dim=1, inputs=[counter], device=device)

    def captured_work():
        if register_with_warp:
            wp.capture_begin(device=device, force_module_load=False, external=True)
        try:
            if conditional:
                counter.fill_(2)
                wp.capture_while(counter, while_body=body)
            else:
                scan()
        finally:
            if register_with_warp:
                wp.capture_end(device=device)

    wp.load_module(device=device)
    driver_graph = _CudaDriverGraph(test, device.stream)
    try:
        driver_graph.capture(captured_work)
        for _ in range(3):
            counts_np = rng.integers(0, 5, size=n).astype(np.int32)
            counts.assign(counts_np)
            offsets.zero_()
            driver_graph.launch()
            np.testing.assert_array_equal(offsets.numpy(), _exclusive_scan_np(counts_np))
    finally:
        driver_graph.destroy()


def test_array_scan_temp_storage_foreign_capture(test, device):
    """Verify a scan in a capture that Warp did not start and does not know about."""
    _run_foreign_capture_scan(test, device, register_with_warp=False, conditional=False)


def test_array_scan_temp_storage_foreign_capture_registered(test, device):
    """Verify a scan in a foreign capture registered with ``wp.capture_begin(external=True)``."""
    _run_foreign_capture_scan(test, device, register_with_warp=True, conditional=False)


def test_array_scan_temp_storage_foreign_capture_while(test, device):
    """Verify a scan in a conditional body nested in a foreign capture registered with Warp."""
    _run_foreign_capture_scan(test, device, register_with_warp=True, conditional=True)


def test_array_scan_temp_storage_capture_if(test, device):
    """Verify a scan with caller-provided storage in both branches of a ``wp.capture_if``."""
    if not wp.is_conditional_graph_supported():
        test.skipTest("Conditional graph nodes not supported")

    n = 1025
    values_np = (np.arange(n) % 7).astype(np.float32)
    values = wp.array(values_np, dtype=wp.float32, device=device)
    result = wp.zeros_like(values)
    temp = _scan_temp_storage(n, wp.float32, device)
    cond = wp.zeros(1, dtype=wp.int32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        wp.capture_if(
            cond,
            on_true=lambda: wp.utils.array_scan(values, result, inclusive=True, temp_storage=temp),
            on_false=lambda: wp.utils.array_scan(values, result, inclusive=False, temp_storage=temp),
        )

    for flag, expected in ((1, np.cumsum(values_np)), (0, _exclusive_scan_np(values_np))):
        cond.fill_(flag)
        result.zero_()
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(result.numpy(), expected)


def test_array_scan_temp_storage_capture_while_multiple_scans(test, device):
    """Verify several scans of mixed types and sizes sharing one buffer across loop iterations.

    Mirrors a solver step in a conditional body that runs several exclusive
    scans on preallocated scratch.
    """
    if not wp.is_conditional_graph_supported():
        test.skipTest("Conditional graph nodes not supported")

    rng = np.random.default_rng(11)
    specs = [(129, wp.int32), (4097, wp.int32), (65537, wp.int64), (1000, wp.float64), (300, wp.vec3)]

    inputs = []
    for n, dtype in specs:
        length = wp._src.types.type_size(dtype)
        np_type = wp.dtype_to_numpy(wp._src.types.type_scalar_type(dtype))
        shape = (n, length) if length > 1 else (n,)
        # Small values keep the repeated scans exact in every type.
        values_np = rng.integers(0, 2, size=shape).astype(np_type)
        inputs.append((values_np, wp.array(values_np, dtype=dtype, device=device)))
    outputs = [wp.zeros_like(values) for _, values in inputs]

    # One buffer serves every scan when sized for the largest requirement.
    nbytes = max(wp.utils.array_scan_temp_storage_size(n, dtype, device) for n, dtype in specs)
    temp = wp.empty(nbytes, dtype=wp.uint8, device=device)

    iterations = 2
    counter = wp.zeros(1, dtype=wp.int32, device=device)

    def body():
        # Each iteration scans the previous iteration's output, so stale
        # temporary storage between scans would corrupt the result.
        for (_, values), result in zip(inputs, outputs, strict=True):
            wp.utils.array_scan(values, result, inclusive=False, temp_storage=temp)
            wp.copy(values, result)
        wp.launch(_scan_test_decrement_counter, dim=1, inputs=[counter], device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        counter.fill_(iterations)
        wp.capture_while(counter, while_body=body)

    wp.capture_launch(capture.graph)

    for (values_np, _), result in zip(inputs, outputs, strict=True):
        expected = values_np
        for _ in range(iterations):
            expected = _exclusive_scan_np(expected)
        np.testing.assert_allclose(result.numpy(), expected)


def test_array_scan_temp_storage_graph_replay(test, device):
    """Verify a top-level capture with caller-provided storage replays against updated input."""
    n = 65537
    rng = np.random.default_rng(3)
    values = wp.zeros(n, dtype=wp.int32, device=device)
    result = wp.zeros_like(values)
    temp = _scan_temp_storage(n, wp.int32, device)

    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        wp.utils.array_scan(values, result, inclusive=False, temp_storage=temp)

    for _ in range(3):
        values_np = rng.integers(0, 5, size=n).astype(np.int32)
        values.assign(values_np)
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(result.numpy(), _exclusive_scan_np(values_np))


def test_array_scan_temp_storage_streams(test, device):
    """Verify concurrent scans on separate streams, each with its own buffer."""
    n = 262145
    num_streams = 4
    rng = np.random.default_rng(5)
    streams = [wp.Stream(device) for _ in range(num_streams)]

    values_np = [rng.integers(0, 5, size=n).astype(np.int32) for _ in range(num_streams)]
    values = [wp.array(v, dtype=wp.int32, device=device) for v in values_np]
    results = [wp.zeros_like(v) for v in values]
    temps = [_scan_temp_storage(n, wp.int32, device) for _ in range(num_streams)]

    main_stream = device.stream
    for stream in streams:
        stream.wait_stream(main_stream)
    for i, stream in enumerate(streams):
        with wp.ScopedStream(stream):
            for _ in range(4):
                wp.utils.array_scan(values[i], results[i], inclusive=True, temp_storage=temps[i])
    for stream in streams:
        main_stream.wait_stream(stream)

    for v, r in zip(values_np, results, strict=True):
        np.testing.assert_array_equal(r.numpy(), np.cumsum(v))


def test_radix_sort_pairs(test, device):
    keyTypes = [int, wp.uint32, wp.float32, wp.int64, wp.uint64, wp.float64]

    for keyType in keyTypes:
        keys = wp.array((7, 2, 8, 4, 1, 6, 5, 3, 0, 0, 0, 0, 0, 0, 0, 0), dtype=keyType, device=device)
        values = wp.array((1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0), dtype=int, device=device)
        wp.utils.radix_sort_pairs(keys, values, 8)
        assert_np_equal(keys.numpy()[:8], np.array((1, 2, 3, 4, 5, 6, 7, 8)))
        assert_np_equal(values.numpy()[:8], np.array((5, 2, 8, 4, 7, 6, 1, 3)))


def test_radix_sort_pairs_signed_keys(test, device):
    keyTypes = [int, wp.int64]

    for keyType in keyTypes:
        keys = wp.array((-1, 7, -8, 0, 4, -3, 2, 10, 0, 0, 0, 0, 0, 0, 0, 0), dtype=keyType, device=device)
        values = wp.array((1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0), dtype=int, device=device)
        wp.utils.radix_sort_pairs(keys, values, 8)
        assert_np_equal(keys.numpy()[:8], np.array((-8, -3, -1, 0, 2, 4, 7, 10)))
        assert_np_equal(values.numpy()[:8], np.array((3, 6, 1, 4, 7, 5, 2, 8)))


def test_radix_sort_pairs_bit_range(test, device):
    keyTypes = [int, wp.uint32, wp.int64, wp.uint64]

    for keyType in keyTypes:
        keys = wp.array((8, 1, 10, 3, 4, 5, 6, 7, 0, 0, 0, 0, 0, 0, 0, 0), dtype=keyType, device=device)
        values = wp.array((1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0), dtype=int, device=device)
        wp.utils.radix_sort_pairs(keys, values, 8, end_bit=2)
        assert_np_equal(keys.numpy()[:8], np.array((8, 4, 1, 5, 10, 6, 3, 7)))
        assert_np_equal(values.numpy()[:8], np.array((1, 5, 2, 6, 3, 7, 4, 8)))


def test_radix_sort_pairs_value_types(test, device):
    valueTypes = [wp.uint32, wp.float32, wp.int64, wp.uint64, wp.float64]

    for valueType in valueTypes:
        keys = wp.array((7, 2, 8, 4, 1, 6, 5, 3, 0, 0, 0, 0, 0, 0, 0, 0), dtype=int, device=device)
        values = wp.array((1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0), dtype=valueType, device=device)
        wp.utils.radix_sort_pairs(keys, values, 8)
        assert_np_equal(keys.numpy()[:8], np.array((1, 2, 3, 4, 5, 6, 7, 8)))
        assert_np_equal(values.numpy()[:8], np.array((5, 2, 8, 4, 7, 6, 1, 3)))


def test_radix_sort_pairs_64_bit_keys_8_byte_values(test, device):
    """Preserve duplicate 64-bit keys and eight-byte payloads during radix sort."""
    cases = (
        (
            wp.int64,
            np.array((5, -(2**40), -7, 0, 2**40, -7, 5), dtype=np.int64),
            wp.uint64,
            np.array((2**48 + 1, 2**48 + 2, 2**48 + 3, 2**48 + 4, 2**48 + 5, 2**48 + 6, 2**48 + 7), dtype=np.uint64),
        ),
        (
            wp.uint64,
            np.array((2**63 + 3, 11, 2**63 + 3, 0, 2**40, 11, 2**63 + 2), dtype=np.uint64),
            wp.float64,
            np.array((10.25, -5.5, 20.5, 0.0, 7.75, 11.125, -13.5), dtype=np.float64),
        ),
    )

    for key_type, keys, value_type, values in cases:
        with test.subTest(key_type=key_type, value_type=value_type):
            count = keys.size
            # radix_sort_pairs() uses the second half of each array as scratch storage.
            key_storage = np.zeros(count * 2, dtype=keys.dtype)
            value_storage = np.zeros(count * 2, dtype=values.dtype)
            key_storage[:count] = keys
            value_storage[:count] = values

            wp_keys = wp.array(key_storage, dtype=key_type, device=device)
            wp_values = wp.array(value_storage, dtype=value_type, device=device)
            wp.utils.radix_sort_pairs(wp_keys, wp_values, count)

            order = np.argsort(keys, kind="stable")
            np.testing.assert_array_equal(wp_keys.numpy()[:count], keys[order])
            if np.issubdtype(values.dtype, np.floating):
                np.testing.assert_allclose(wp_values.numpy()[:count], values[order])
            else:
                np.testing.assert_array_equal(wp_values.numpy()[:count], values[order])


def test_radix_sort_pairs_error_non_contiguous(test, device):
    values = wp.array(tuple(range(16)), dtype=int, device=device)
    keys = wp.array(tuple(range(16)), dtype=int, device=device)[::2]

    with test.assertRaisesRegex(
        RuntimeError,
        r"radix_sort_pairs\(\) requires a contiguous keys array, got non-contiguous keys with data types: int32, int32$",
    ):
        wp.utils.radix_sort_pairs(keys, values, 4)

    keys = wp.array(tuple(range(16)), dtype=int, device=device)
    values = wp.array(tuple(range(16)), dtype=int, device=device)[::2]

    with test.assertRaisesRegex(
        RuntimeError,
        r"radix_sort_pairs\(\) requires a contiguous values array, got non-contiguous values with data types: int32, int32$",
    ):
        wp.utils.radix_sort_pairs(keys, values, 4)


def _make_radix_sort_arrays(rng, count, device):
    # radix_sort_pairs() uses the second half of each array as scratch storage
    keys_np = rng.integers(0, 2**40, size=count, dtype=np.int64)
    values_np = np.arange(count, dtype=np.int32)
    keys = wp.zeros(2 * count, dtype=wp.int64, device=device)
    values = wp.zeros(2 * count, dtype=wp.int32, device=device)
    return keys_np, values_np, keys, values


def _upload_radix_sort_arrays(keys_np, values_np, keys, values):
    count = len(keys_np)
    keys.assign(np.concatenate([keys_np, np.zeros(count, dtype=keys_np.dtype)]))
    values.assign(np.concatenate([values_np, np.zeros(count, dtype=values_np.dtype)]))


def _check_radix_sort_arrays(keys_np, values_np, keys, values):
    count = len(keys_np)
    order = np.argsort(keys_np, kind="stable")
    np.testing.assert_array_equal(keys.numpy()[:count], keys_np[order])
    np.testing.assert_array_equal(values.numpy()[:count], values_np[order])


def test_radix_sort_pairs_graph_capture(test, device):
    """Verify captured sorts that grow the scratch buffer mid-capture replay correctly."""
    rng = np.random.default_rng(123)
    n_small, n_large = 2500, 100000

    ks_np, vs_np, ks, vs = _make_radix_sort_arrays(rng, n_small, device)
    kl_np, vl_np, kl, vl = _make_radix_sort_arrays(rng, n_large, device)

    # seed the global scratch buffer with a small sort
    wp.utils.radix_sort_pairs(ks, vs, n_small)

    with wp.ScopedCapture(device, force_module_load=False) as capture:
        wp.utils.radix_sort_pairs(ks, vs, n_small)
        wp.utils.radix_sort_pairs(kl, vl, n_large)  # needs bigger scratch mid-capture

    for _ in range(3):
        _upload_radix_sort_arrays(ks_np, vs_np, ks, vs)
        _upload_radix_sort_arrays(kl_np, vl_np, kl, vl)
        wp.capture_launch(capture.graph)
        _check_radix_sort_arrays(ks_np, vs_np, ks, vs)
        _check_radix_sort_arrays(kl_np, vl_np, kl, vl)

    # grow the global scratch buffer outside the capture, then relaunch the graph
    kh_np, vh_np, kh, vh = _make_radix_sort_arrays(rng, 4 * n_large, device)
    _upload_radix_sort_arrays(kh_np, vh_np, kh, vh)
    wp.utils.radix_sort_pairs(kh, vh, 4 * n_large)

    _upload_radix_sort_arrays(ks_np, vs_np, ks, vs)
    _upload_radix_sort_arrays(kl_np, vl_np, kl, vl)
    wp.capture_launch(capture.graph)
    _check_radix_sort_arrays(ks_np, vs_np, ks, vs)
    _check_radix_sort_arrays(kl_np, vl_np, kl, vl)

    # delete the graph, then keep sorting
    del capture
    gc.collect()
    _upload_radix_sort_arrays(kl_np, vl_np, kl, vl)
    wp.utils.radix_sort_pairs(kl, vl, n_large)
    _check_radix_sort_arrays(kl_np, vl_np, kl, vl)


def test_radix_sort_pairs_graph_capture_independent_graphs(test, device):
    """Verify each captured graph keeps working after other graphs and sorts resize scratch."""
    rng = np.random.default_rng(123)
    n_a, n_b = 2500, 100000

    ka_np, va_np, ka, va = _make_radix_sort_arrays(rng, n_a, device)
    kb_np, vb_np, kb, vb = _make_radix_sort_arrays(rng, n_b, device)

    with wp.ScopedCapture(device, force_module_load=False) as capture_a:
        wp.utils.radix_sort_pairs(ka, va, n_a)

    with wp.ScopedCapture(device, force_module_load=False) as capture_b:
        wp.utils.radix_sort_pairs(kb, vb, n_b)

    for _ in range(2):
        _upload_radix_sort_arrays(ka_np, va_np, ka, va)
        _upload_radix_sort_arrays(kb_np, vb_np, kb, vb)
        wp.capture_launch(capture_a.graph)
        wp.capture_launch(capture_b.graph)
        _check_radix_sort_arrays(ka_np, va_np, ka, va)
        _check_radix_sort_arrays(kb_np, vb_np, kb, vb)

    # destroying one graph must not affect the other
    del capture_b
    gc.collect()
    _upload_radix_sort_arrays(ka_np, va_np, ka, va)
    wp.capture_launch(capture_a.graph)
    _check_radix_sort_arrays(ka_np, va_np, ka, va)


def test_radix_sort_pairs_foreign_capture(test, device):
    """Verify sorts that grow and reuse scratch memory in a capture that Warp does not know about."""
    rng = np.random.default_rng(123)
    n_small, n_large = 2500, 100000

    ks_np, vs_np, ks, vs = _make_radix_sort_arrays(rng, n_small, device)
    kl_np, vl_np, kl, vl = _make_radix_sort_arrays(rng, n_large, device)

    def captured_work():
        wp.utils.radix_sort_pairs(ks, vs, n_small)
        wp.utils.radix_sort_pairs(kl, vl, n_large)  # needs bigger scratch mid-capture
        wp.utils.radix_sort_pairs(ks, vs, n_small)  # fits in the bigger scratch

    driver_graph = _CudaDriverGraph(test, device.stream)
    try:
        driver_graph.capture(captured_work)
        for _ in range(3):
            _upload_radix_sort_arrays(ks_np, vs_np, ks, vs)
            _upload_radix_sort_arrays(kl_np, vl_np, kl, vl)
            driver_graph.launch()
            _check_radix_sort_arrays(ks_np, vs_np, ks, vs)
            _check_radix_sort_arrays(kl_np, vl_np, kl, vl)
    finally:
        driver_graph.destroy()


def test_radix_sort_pairs_capture_while(test, device):
    """Verify sorts inside a conditional body graph, where graph allocations are not permitted."""
    if not wp.is_conditional_graph_supported():
        test.skipTest("Conditional graph nodes not supported")

    rng = np.random.default_rng(123)
    n = 100000

    kl_np, vl_np, kl, vl = _make_radix_sort_arrays(rng, n, device)

    counter = wp.empty(1, dtype=wp.int32, device=device)

    @wp.kernel
    def decrement_counter(c: wp.array[wp.int32]):
        c[0] = c[0] - 1

    def body():
        wp.utils.radix_sort_pairs(kl, vl, n)
        wp.launch(decrement_counter, dim=1, inputs=[counter], device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        counter.fill_(1)
        wp.capture_while(counter, while_body=body)

    for _ in range(2):
        _upload_radix_sort_arrays(kl_np, vl_np, kl, vl)
        wp.capture_launch(capture.graph)
        _check_radix_sort_arrays(kl_np, vl_np, kl, vl)


def test_radix_sort_pairs_graph_capture_stream_destruction(test, device):
    """Verify destroying the capture stream does not free scratch a graph still uses."""
    rng = np.random.default_rng(123)
    n = 100000

    k_np, v_np, k, v = _make_radix_sort_arrays(rng, n, device)

    stream = wp.Stream(device)
    with wp.ScopedStream(stream):
        # seed the stream's scratch buffer, then capture a sort on the same stream
        _upload_radix_sort_arrays(k_np, v_np, k, v)
        wp.utils.radix_sort_pairs(k, v, n)

        with wp.ScopedCapture(device, stream=stream, force_module_load=False) as capture:
            wp.utils.radix_sort_pairs(k, v, n)

    # the sort outside the capture may still be using the arrays that are uploaded again below
    wp.synchronize_stream(stream)

    # destroying the stream releases its cached scratch buffer
    graph = capture.graph
    del capture, stream
    gc.collect()

    for _ in range(2):
        _upload_radix_sort_arrays(k_np, v_np, k, v)
        wp.capture_launch(graph)
        _check_radix_sort_arrays(k_np, v_np, k, v)


def test_radix_sort_pairs_graph_capture_pause(test, device):
    """Verify growing the scratch buffer while a capture is paused preserves the paused graph."""
    # capture pause/resume requires CUDA 12.4+, same as conditional graph nodes
    if not wp.is_conditional_graph_supported():
        test.skipTest("Graph capture pause/resume not supported")

    from warp._src.context import capture_pause, capture_resume  # noqa: PLC0415

    rng = np.random.default_rng(123)
    n_small, n_large = 2500, 100000

    ks_np, vs_np, ks, vs = _make_radix_sort_arrays(rng, n_small, device)
    kl_np, vl_np, kl, vl = _make_radix_sort_arrays(rng, n_large, device)
    kp_np, vp_np, kp, vp = _make_radix_sort_arrays(rng, n_large, device)  # sorted while paused

    # seed the scratch buffer with a small sort
    _upload_radix_sort_arrays(ks_np, vs_np, ks, vs)
    wp.utils.radix_sort_pairs(ks, vs, n_small)

    _upload_radix_sort_arrays(kp_np, vp_np, kp, vp)

    wp.capture_begin(device, force_module_load=False)
    try:
        wp.utils.radix_sort_pairs(ks, vs, n_small)
        paused_graph = capture_pause(device=device)
        # grow the scratch buffer while the capture is paused
        wp.utils.radix_sort_pairs(kp, vp, n_large)
        capture_resume(paused_graph, device=device)
        wp.utils.radix_sort_pairs(kl, vl, n_large)
    finally:
        graph = wp.capture_end(device)

    # the sort issued while paused executed immediately
    _check_radix_sort_arrays(kp_np, vp_np, kp, vp)

    for _ in range(2):
        _upload_radix_sort_arrays(ks_np, vs_np, ks, vs)
        _upload_radix_sort_arrays(kl_np, vl_np, kl, vl)
        wp.capture_launch(graph)
        _check_radix_sort_arrays(ks_np, vs_np, ks, vs)
        _check_radix_sort_arrays(kl_np, vl_np, kl, vl)


def test_radix_sort_pairs_capture_if_forked_stream(test, device):
    """Verify conditional body sorts on the main and a forked stream do not leak scratch buffers."""
    if not wp.is_conditional_graph_supported():
        test.skipTest("Conditional graph nodes not supported")

    from warp._src.context import runtime  # noqa: PLC0415

    rng = np.random.default_rng(123)
    n = 100000

    ka_np, va_np, ka, va = _make_radix_sort_arrays(rng, n, device)
    kb_np, vb_np, kb, vb = _make_radix_sort_arrays(rng, n, device)

    main_stream = device.stream
    forked_stream = wp.Stream(device)
    fork_event = wp.Event(device)
    join_event = wp.Event(device)
    condition = wp.ones(1, dtype=wp.int32, device=device)

    def sort_on_both_streams():
        # sort on a forked stream and on the main stream within the conditional body
        forked_stream.wait_stream(main_stream, event=fork_event)
        with wp.ScopedStream(forked_stream):
            wp.utils.radix_sort_pairs(ka, va, n)
        wp.utils.radix_sort_pairs(kb, vb, n)
        main_stream.wait_stream(forked_stream, event=join_event)

    # warm up non-sort allocations before enabling allocation tracking
    _upload_radix_sort_arrays(ka_np, va_np, ka, va)
    _upload_radix_sort_arrays(kb_np, vb_np, kb, vb)
    wp.synchronize_device(device)

    core = runtime.core
    core.wp_alloc_tracker_enable(1)
    try:
        core.wp_alloc_tracker_reset()

        with wp.ScopedCapture(device=device, stream=main_stream, force_module_load=False) as capture:
            wp.capture_if(condition, on_true=sort_on_both_streams, stream=main_stream)

        wp.capture_launch(capture.graph)
        _check_radix_sort_arrays(ka_np, va_np, ka, va)
        _check_radix_sort_arrays(kb_np, vb_np, kb, vb)

        # destroying the graph must release the scratch buffers allocated during capture
        del capture
        gc.collect()
        wp.synchronize_device(device)
        test.assertEqual(core.wp_alloc_tracker_get_live_count(), 0)
    finally:
        core.wp_alloc_tracker_enable(0)


def test_radix_sort_pairs_graph_capture_multi_stream(test, device):
    """Verify sorts on multiple forked streams within a single graph capture."""
    rng = np.random.default_rng(123)
    n = 100000

    ka_np, va_np, ka, va = _make_radix_sort_arrays(rng, n, device)
    kb_np, vb_np, kb, vb = _make_radix_sort_arrays(rng, n, device)
    kc_np, vc_np, kc, vc = _make_radix_sort_arrays(rng, n, device)

    main_stream = device.stream
    stream_b = wp.Stream(device)
    stream_c = wp.Stream(device)
    fork_event_b = wp.Event(device)
    fork_event_c = wp.Event(device)
    join_event_b = wp.Event(device)
    join_event_c = wp.Event(device)

    with wp.ScopedCapture(device=device, stream=main_stream, force_module_load=False) as capture:
        # fork two streams that sort in parallel graph branches
        stream_b.wait_stream(main_stream, event=fork_event_b)
        stream_c.wait_stream(main_stream, event=fork_event_c)
        with wp.ScopedStream(stream_b):
            wp.utils.radix_sort_pairs(kb, vb, n)
        with wp.ScopedStream(stream_c):
            wp.utils.radix_sort_pairs(kc, vc, n)
        main_stream.wait_stream(stream_b, event=join_event_b)
        main_stream.wait_stream(stream_c, event=join_event_c)
        # and one sort on the main stream after the join
        wp.utils.radix_sort_pairs(ka, va, n)

    for _ in range(2):
        _upload_radix_sort_arrays(ka_np, va_np, ka, va)
        _upload_radix_sort_arrays(kb_np, vb_np, kb, vb)
        _upload_radix_sort_arrays(kc_np, vc_np, kc, vc)
        wp.capture_launch(capture.graph)
        _check_radix_sort_arrays(ka_np, va_np, ka, va)
        _check_radix_sort_arrays(kb_np, vb_np, kb, vb)
        _check_radix_sort_arrays(kc_np, vc_np, kc, vc)


def test_segmented_sort_pairs_graph_capture(test, device):
    """Verify segmented sorts that grow the scratch buffer mid-capture replay correctly."""
    rng = np.random.default_rng(123)
    n_small, n_large = 1000, 50000

    def make_arrays(count):
        keys_np = rng.random(count, dtype=np.float32)
        values_np = np.arange(count, dtype=np.int32)
        starts_np = np.array([0, count // 2], dtype=np.int32)
        ends_np = np.array([count // 2, count], dtype=np.int32)
        keys = wp.zeros(2 * count, dtype=wp.float32, device=device)
        values = wp.zeros(2 * count, dtype=wp.int32, device=device)
        starts = wp.array(starts_np, dtype=wp.int32, device=device)
        ends = wp.array(ends_np, dtype=wp.int32, device=device)
        return keys_np, values_np, starts_np, ends_np, keys, values, starts, ends

    def reset_sort_inputs(keys_np, values_np, keys, values):
        count = len(keys_np)
        keys.assign(np.concatenate([keys_np, np.zeros(count, dtype=np.float32)]))
        values.assign(np.concatenate([values_np, np.zeros(count, dtype=np.int32)]))

    def assert_sort_results(keys_np, values_np, starts_np, ends_np, keys, values):
        count = len(keys_np)
        expected_keys = keys_np.copy()
        expected_values = values_np.copy()
        for s, e in zip(starts_np, ends_np, strict=True):
            order = np.argsort(keys_np[s:e], kind="stable")
            expected_keys[s:e] = keys_np[s:e][order]
            expected_values[s:e] = values_np[s:e][order]
        np.testing.assert_array_equal(keys.numpy()[:count], expected_keys)
        np.testing.assert_array_equal(values.numpy()[:count], expected_values)

    small = make_arrays(n_small)
    large = make_arrays(n_large)

    # seed the global scratch buffer with a small sort
    reset_sort_inputs(small[0], small[1], small[4], small[5])
    wp.utils.segmented_sort_pairs(small[4], small[5], n_small, small[6], small[7])

    with wp.ScopedCapture(device, force_module_load=False) as capture:
        wp.utils.segmented_sort_pairs(small[4], small[5], n_small, small[6], small[7])
        wp.utils.segmented_sort_pairs(large[4], large[5], n_large, large[6], large[7])

    for _ in range(2):
        reset_sort_inputs(small[0], small[1], small[4], small[5])
        reset_sort_inputs(large[0], large[1], large[4], large[5])
        wp.capture_launch(capture.graph)
        assert_sort_results(*small[:4], small[4], small[5])
        assert_sort_results(*large[:4], large[4], large[5])


def test_segmented_sort_pairs(test, device):
    keyTypes = [int, wp.float32]

    for keyType in keyTypes:
        keys = wp.array((7, 2, 8, 4, 1, 6, 5, 3, 0, 0, 0, 0, 0, 0, 0, 0), dtype=keyType, device=device)
        values = wp.array((1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0), dtype=int, device=device)
        wp.utils.segmented_sort_pairs(
            keys,
            values,
            8,
            wp.array((0, 4), dtype=int, device=device),
            wp.array((4, 8), dtype=int, device=device),
        )
        assert_np_equal(keys.numpy()[:8], np.array((2, 4, 7, 8, 1, 3, 5, 6)))
        assert_np_equal(values.numpy()[:8], np.array((2, 4, 1, 3, 5, 8, 7, 6)))


def test_radix_sort_pairs_empty(test, device):
    keyTypes = [int, wp.uint32, wp.float32, wp.int64, wp.uint64, wp.float64]

    for keyType in keyTypes:
        keys = wp.array((), dtype=keyType, device=device)
        values = wp.array((), dtype=int, device=device)
        wp.utils.radix_sort_pairs(keys, values, 0)


def test_segmented_sort_pairs_empty(test, device):
    """Accept an empty segmented sort for each supported key type."""
    keyTypes = [int, wp.float32]

    for keyType in keyTypes:
        keys = wp.array((), dtype=keyType, device=device)
        values = wp.array((), dtype=int, device=device)
        wp.utils.segmented_sort_pairs(
            keys, values, 0, wp.array((), dtype=int, device=device), wp.array((), dtype=int, device=device)
        )


def test_segmented_sort_pairs_no_segments(test, device):
    """Leave the inputs unchanged when one offset defines no segments."""
    # ``count=1`` requires two elements of sort storage, while one inferred
    # offset produces zero ranges and therefore no work.
    keys = wp.array((2, 1), dtype=int, device=device)
    values = wp.array((20, 10), dtype=int, device=device)
    segment_offsets = wp.array((0,), dtype=int, device=device)

    wp.utils.segmented_sort_pairs(keys, values, 1, segment_offsets)

    np.testing.assert_array_equal(keys.numpy(), np.array((2, 1)))
    np.testing.assert_array_equal(values.numpy(), np.array((20, 10)))


def test_radix_sort_pairs_error_insufficient_storage(test, device):
    keyTypes = [int, wp.uint32, wp.float32, wp.int64, wp.uint64, wp.float64]

    for keyType in keyTypes:
        keys = wp.array((1, 2, 3), dtype=keyType, device=device)
        values = wp.array((1, 2, 3), dtype=int, device=device)
        with test.assertRaisesRegex(
            RuntimeError,
            r"Keys and values array storage must be large enough to contain 2\*count elements$",
        ):
            wp.utils.radix_sort_pairs(keys, values, 3)


def test_segmented_sort_pairs_error_insufficient_storage(test, device):
    keyTypes = [int, wp.float32]

    for keyType in keyTypes:
        keys = wp.array((1, 2, 3), dtype=keyType, device=device)
        values = wp.array((1, 2, 3), dtype=int, device=device)
        with test.assertRaisesRegex(
            RuntimeError,
            r"Array storage must be large enough to contain 2\*count elements$",
        ):
            wp.utils.segmented_sort_pairs(
                keys,
                values,
                3,
                wp.array((0,), dtype=int, device=device),
                wp.array((3,), dtype=int, device=device),
            )


def test_segmented_sort_pairs_error_negative_count(test, device):
    """Reject a negative element count before dispatching the sort."""
    keys = wp.zeros(2, dtype=int, device=device)
    values = wp.zeros(2, dtype=int, device=device)
    segment_starts = wp.array((0,), dtype=int, device=device)
    segment_ends = wp.array((0,), dtype=int, device=device)

    with test.assertRaisesRegex(ValueError, r"count must be non-negative, got -1$"):
        wp.utils.segmented_sort_pairs(keys, values, -1, segment_starts, segment_ends)


def test_segmented_sort_pairs_error_non_integer_count(test, device):
    """Reject counts that do not represent an integer element count."""
    keys = wp.zeros(2, dtype=int, device=device)
    values = wp.zeros(2, dtype=int, device=device)
    segment_starts = wp.array((0,), dtype=int, device=device)
    segment_ends = wp.array((0,), dtype=int, device=device)

    for count in (1.5, True):
        with test.subTest(count=count), test.assertRaisesRegex(TypeError, r"count must be an integer"):
            wp.utils.segmented_sort_pairs(keys, values, count, segment_starts, segment_ends)


def test_segmented_sort_pairs_error_count_exceeds_int32(test, device):
    """Reject a count that exceeds the native signed integer range."""
    keys = wp.zeros(2, dtype=int, device=device)
    values = wp.zeros(2, dtype=int, device=device)
    segment_starts = wp.array((0,), dtype=int, device=device)
    segment_ends = wp.array((0,), dtype=int, device=device)

    # ``1 << 31`` is exactly one past the largest signed 32-bit value accepted
    # by the native API.
    with test.assertRaisesRegex(ValueError, r"count must not exceed 2147483647, got 2147483648$"):
        wp.utils.segmented_sort_pairs(keys, values, 1 << 31, segment_starts, segment_ends)


def test_segmented_sort_pairs_error_segment_size_mismatch(test, device):
    """Reject explicit start and end arrays with different lengths."""
    keys = wp.zeros(8, dtype=int, device=device)
    values = wp.zeros(8, dtype=int, device=device)
    segment_starts = wp.array((0, 2), dtype=int, device=device)
    segment_ends = wp.array((2,), dtype=int, device=device)

    with test.assertRaisesRegex(
        RuntimeError,
        r"segment_start_indices and segment_end_indices must have the same size \(2 vs 1\)$",
    ):
        wp.utils.segmented_sort_pairs(keys, values, 4, segment_starts, segment_ends)


def test_segmented_sort_pairs_error_multidimensional_segments(test, device):
    """Reject multidimensional segment-index arrays before deriving native pointers.

    In inferred-end mode, slicing a multidimensional array with ``[1:]`` moves
    by one row rather than one element. The extra backing row keeps the old
    erroneous native read inside the allocation, making this regression test
    fail safely instead of risking a process crash.
    """
    keys = wp.zeros(8, dtype=int, device=device)
    values = wp.zeros(8, dtype=int, device=device)
    # The first two rows are the rejected view. The final row safely backs the
    # extra end-offset read performed by the pre-fix inferred slice.
    segment_storage = wp.array(np.array(((0, 1), (2, 3), (4, 4)), dtype=np.int32), device=device)
    segment_starts = segment_storage[:2]

    with test.assertRaisesRegex(RuntimeError, r"segment_start_indices must be one-dimensional"):
        wp.utils.segmented_sort_pairs(keys, values, 4, segment_starts)

    segment_ends = wp.array(np.array(((2, 4),), dtype=np.int32), device=device)
    with test.assertRaisesRegex(RuntimeError, r"segment_end_indices must be one-dimensional"):
        wp.utils.segmented_sort_pairs(keys, values, 4, wp.array((0, 2), dtype=int, device=device), segment_ends)


def test_segmented_sort_pairs_error_non_contiguous(test, device):
    """Reject each non-contiguous array accepted by the segmented-sort interface."""
    contiguous = wp.zeros(2, dtype=int, device=device)
    segment_starts = wp.array((0,), dtype=int, device=device)
    segment_ends = wp.array((1,), dtype=int, device=device)

    keys = wp.zeros(4, dtype=int, device=device)[::2]
    with test.assertRaisesRegex(RuntimeError, r"requires a contiguous keys array"):
        wp.utils.segmented_sort_pairs(keys, contiguous, 1, segment_starts, segment_ends)

    values = wp.zeros(4, dtype=int, device=device)[::2]
    with test.assertRaisesRegex(RuntimeError, r"requires a contiguous values array"):
        wp.utils.segmented_sort_pairs(contiguous, values, 1, segment_starts, segment_ends)

    segment_starts = wp.array((0, 1), dtype=int, device=device)[::2]
    with test.assertRaisesRegex(RuntimeError, r"requires a contiguous segment_start_indices array"):
        wp.utils.segmented_sort_pairs(contiguous, contiguous, 1, segment_starts, segment_ends)

    segment_starts = wp.array((0,), dtype=int, device=device)
    segment_ends = wp.array((1, 1), dtype=int, device=device)[::2]
    with test.assertRaisesRegex(RuntimeError, r"requires a contiguous segment_end_indices array"):
        wp.utils.segmented_sort_pairs(contiguous, contiguous, 1, segment_starts, segment_ends)


@contextlib.contextmanager
def suppress_native_error_output():
    """Suppress native error output while asserting an expected failure."""
    from warp._src.context import runtime  # noqa: PLC0415

    saved_error_output = runtime.core.wp_is_error_output_enabled()
    runtime.core.wp_set_error_output_enabled(False)
    try:
        yield
    finally:
        runtime.core.wp_set_error_output_enabled(saved_error_output)


def test_segmented_sort_pairs_invalid_ranges(test, device):
    """Reject malformed CPU ranges and treat their CUDA counterparts as empty.

    Exercise both supported key types and each independent range violation.
    CPU reports the malformed range, while CUDA must leave the entire backing
    allocation unchanged without synchronously copying offsets to the host.
    """
    invalid_ranges = (
        (-2, -1),  # Both bounds are negative.
        (-2, 0),  # Only the start is negative.
        (4, 5),  # The end exceeds ``count=4``.
        (3, 2),  # The end precedes the start.
    )

    for key_type in (int, wp.float32):
        for start, end in invalid_ranges:
            with test.subTest(key_type=key_type, start=start, end=end):
                # Start the sort view four elements into a larger allocation.
                # This kept pre-fix negative offsets inside sentinel storage
                # during the RED run and lets the test detect any stray writes.
                key_storage = wp.array(tuple(range(20)), dtype=key_type, device=device)
                value_storage = wp.array(tuple(range(100, 120)), dtype=int, device=device)
                keys = key_storage[4:]
                values = value_storage[4:]
                segment_starts = wp.array((start,), dtype=int, device=device)
                segment_ends = wp.array((end,), dtype=int, device=device)

                if device.is_cpu:
                    with suppress_native_error_output():
                        with test.assertRaisesRegex(ValueError, r"Invalid segment range at index 0"):
                            wp.utils.segmented_sort_pairs(keys, values, 4, segment_starts, segment_ends)
                else:
                    expected_keys = key_storage.numpy()
                    expected_values = value_storage.numpy()
                    wp.utils.segmented_sort_pairs(keys, values, 4, segment_starts, segment_ends)
                    np.testing.assert_array_equal(key_storage.numpy(), expected_keys)
                    np.testing.assert_array_equal(value_storage.numpy(), expected_values)


def test_segmented_sort_pairs_invalid_inferred_range(test, device):
    """Handle a valid range followed by an inferred range that exceeds the count.

    The offsets define valid ``[0, 2)`` and invalid ``[2, 5)`` ranges for
    ``count=4``. This verifies that CUDA still sorts the valid range while
    treating only the invalid range as empty; CPU reports its segment index.
    """
    # The first half holds sortable pairs and the second half is the required
    # radix-sort scratch storage.
    keys = wp.array((2, 1, 4, 3, 0, 0, 0, 0), dtype=int, device=device)
    values = wp.array((20, 10, 40, 30, 0, 0, 0, 0), dtype=int, device=device)
    segment_offsets = wp.array((0, 2, 5), dtype=int, device=device)

    if device.is_cpu:
        with suppress_native_error_output():
            with test.assertRaisesRegex(ValueError, r"Invalid segment range at index 1"):
                wp.utils.segmented_sort_pairs(keys, values, 4, segment_offsets)
    else:
        wp.utils.segmented_sort_pairs(keys, values, 4, segment_offsets)
        np.testing.assert_array_equal(keys.numpy()[:4], np.array((1, 2, 4, 3)))
        np.testing.assert_array_equal(values.numpy()[:4], np.array((10, 20, 40, 30)))


def test_radix_sort_pairs_error_unsupported_dtype(test, device):
    keyTypes = [wp.int32, wp.uint32, wp.float32, wp.int64, wp.uint64, wp.float64]

    for keyType in keyTypes:
        keys = wp.array((1.0, 2.0, 3.0), dtype=keyType, device=device)
        values = wp.array((1.0, 2.0, 3.0), dtype=wp.float16, device=device)
        with test.assertRaisesRegex(
            RuntimeError,
            rf"Unsupported keys and values data types: {keyType.__name__}, float16$",
        ):
            wp.utils.radix_sort_pairs(keys, values, 1)


def test_radix_sort_pairs_error_invalid_bit_range(test, device):
    keys = wp.array((1, 2, 3, 0, 0, 0), dtype=int, device=device)
    values = wp.array((1, 2, 3, 0, 0, 0), dtype=int, device=device)

    with test.assertRaisesRegex(RuntimeError, r"Invalid radix sort bit range \[4, 2\) for 32-bit keys$"):
        wp.utils.radix_sort_pairs(keys, values, 3, begin_bit=4, end_bit=2)

    with test.assertRaisesRegex(RuntimeError, r"Invalid radix sort bit range \[0, 33\) for 32-bit keys$"):
        wp.utils.radix_sort_pairs(keys, values, 3, end_bit=33)


def test_segmented_sort_pairs_error_unsupported_dtype(test, device):
    keyTypes = [wp.int32, wp.float32]

    for keyType in keyTypes:
        keys = wp.array((1.0, 2.0, 3.0), dtype=keyType, device=device)
        values = wp.array((1.0, 2.0, 3.0), dtype=float, device=device)
        with test.assertRaisesRegex(
            RuntimeError,
            rf"Unsupported data type: {keyType.__name__}$",
        ):
            wp.utils.segmented_sort_pairs(
                keys,
                values,
                1,
                wp.array((0,), dtype=int, device=device),
                wp.array((3,), dtype=int, device=device),
            )


def test_array_sum(test, device):
    """Verify sums returned on the host or written to an output array."""
    for dtype in (wp.float32, wp.float64):
        with test.subTest(dtype=dtype):
            values = wp.array((1.0, 2.0, 3.0), dtype=dtype, device=device)
            test.assertEqual(wp.utils.array_sum(values), 6.0)

            values = wp.array((1.0, 2.0, 3.0), dtype=dtype, device=device)
            result = wp.empty(shape=(1,), dtype=dtype, device=device)
            wp.utils.array_sum(values, out=result)
            test.assertEqual(result.numpy()[0], 6.0)


def test_array_sum_strided_views(test, device):
    """Reduce strided views and logical prefixes with host and array outputs."""
    for dtype in (wp.float32, wp.float64):
        base = wp.array((1.0, 100.0, 2.0, 200.0, 3.0, 300.0), dtype=dtype, device=device)
        matrix = wp.array(((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)), dtype=dtype, device=device)
        for values in (base[::2], matrix.transpose(), matrix[:, ::2]):
            for count in (None, values.size, 2):
                with test.subTest(dtype=dtype, shape=values.shape, strides=values.strides, count=count):
                    expected = np.sum(values.numpy().flatten()[:count])
                    test.assertEqual(wp.utils.array_sum(values, value_count=count), expected)

                    result = wp.empty(shape=(1,), dtype=dtype, device=device)
                    wp.utils.array_sum(values, out=result, value_count=count)
                    test.assertEqual(result.numpy()[0], expected)


def test_array_sum_inner_compact_views(test, device):
    """Reduce compact transposed inputs without copying their storage."""
    for dtype in (wp.float32, wp.float64):
        values = wp.array(((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)), dtype=dtype, device=device).transpose()
        other = wp.array(((7.0, 8.0, 9.0), (10.0, 11.0, 12.0)), dtype=dtype, device=device).transpose()
        sum_out = wp.empty(1, dtype=dtype, device=device)
        inner_out = wp.empty(1, dtype=dtype, device=device)

        for count in (None, values.size):
            with test.subTest(dtype=dtype, count=count):
                with patch.object(wp, "copy", wraps=wp.copy) as copy:
                    wp.utils.array_sum(values, out=sum_out, value_count=count)
                    wp.utils.array_inner(values, other, out=inner_out, count=count)
                    copy.assert_not_called()

                test.assertEqual(sum_out.numpy()[0], 21.0)
                test.assertEqual(inner_out.numpy()[0], 217.0)


def test_array_sum_error_count_exceeds_size(test, device):
    """Reject sum counts exceeding the logical array or reduction axis."""
    for dtype in (wp.float32, wp.float64, wp.vec3, wp.mat22):
        # Padding keeps a missing count guard from overrunning the allocation.
        base = wp.zeros(24, dtype=dtype, device=device)
        for values in (base[:6].reshape((2, 3)), base[:0].reshape((0, 3)), base[:0].reshape((2, 0))):
            for axis in (None, 0, 1, -1, -2):
                limit = values.size if axis is None else values.shape[axis]
                with test.subTest(dtype=dtype, shape=values.shape, axis=axis):
                    with test.assertRaisesRegex(RuntimeError, r"array_sum\(\).*value_count.*exceed"):
                        wp.utils.array_sum(values, value_count=limit + 1, axis=axis)


def test_array_sum_error_out_dtype_mismatch(test, device):
    """Reject sum output arrays whose data type differs from the input."""
    values = wp.array((1.0, 2.0, 3.0), dtype=wp.float32, device=device)
    result = wp.empty(shape=(1,), dtype=wp.float64, device=device)
    with test.assertRaisesRegex(
        RuntimeError,
        r"out array should have type float32$",
    ):
        wp.utils.array_sum(values, out=result)


def test_array_sum_inner_strided_composite_views(test, device):
    """Reduce strided vector and matrix views by logical element count."""
    for dtype in (wp.vec3, wp.mat22):
        data = np.arange(6 * wp._src.types.type_size(dtype), dtype=np.float32).reshape((6, *dtype._shape_))
        base = wp.array(data, dtype=dtype, device=device)
        values = base[::2]
        for count in (None, 2):
            with test.subTest(dtype=dtype, count=count):
                expected = data[::2][:count]
                np.testing.assert_array_equal(wp.utils.array_sum(values, value_count=count), expected.sum(axis=0))
                test.assertEqual(wp.utils.array_inner(values, values, count=count), np.sum(expected * expected))


def test_array_sum_inner_strided_graph(test, device):
    """Replay strided reductions in a CUDA graph after updating input data."""
    base = wp.array((1.0, 100.0, 2.0, 200.0, 3.0, 300.0), dtype=wp.float32, device=device)
    values = base[::2]
    other = wp.array((4.0, 5.0, 6.0), dtype=wp.float32, device=device)
    sum_out = wp.empty(1, dtype=wp.float32, device=device)
    inner_out = wp.empty(1, dtype=wp.float32, device=device)

    with wp.ScopedCapture(device=device, apic=False, force_module_load=False) as capture:
        wp.utils.array_sum(values, out=sum_out)
        wp.utils.array_inner(values, other, out=inner_out)

    wp.capture_launch(capture.graph)
    test.assertEqual(sum_out.numpy()[0], 6.0)
    test.assertEqual(inner_out.numpy()[0], 32.0)

    base.assign((7.0, 100.0, 8.0, 200.0, 9.0, 300.0))
    wp.capture_launch(capture.graph)
    test.assertEqual(sum_out.numpy()[0], 24.0)
    test.assertEqual(inner_out.numpy()[0], 122.0)


def test_array_sum_error_out_shape_mismatch(test, device):
    """Reject sum output arrays with an incompatible shape."""
    values = wp.array((1.0, 2.0, 3.0), dtype=wp.float32, device=device)
    result = wp.empty(shape=(2,), dtype=wp.float32, device=device)
    with test.assertRaisesRegex(
        RuntimeError,
        r"out array should have shape \(1,\)$",
    ):
        wp.utils.array_sum(values, out=result)


def test_array_sum_error_unsupported_dtype(test, device):
    values = wp.array((1, 2, 3), dtype=int, device=device)
    with test.assertRaisesRegex(
        RuntimeError,
        r"Unsupported data type: int32$",
    ):
        wp.utils.array_sum(values)


def test_array_inner(test, device):
    """Verify scalar and vector inner products with host and array outputs."""
    for dtype in (wp.float32, wp.float64, wp.vec3):
        a = wp.array((1.0, 2.0, 3.0), dtype=dtype, device=device)
        b = wp.array((1.0, 2.0, 3.0), dtype=dtype, device=device)
        test.assertEqual(wp.utils.array_inner(a, b), 14.0)

        a = wp.array((1.0, 2.0, 3.0), dtype=dtype, device=device)
        b = wp.array((1.0, 2.0, 3.0), dtype=dtype, device=device)
        result = wp.empty(shape=(1,), dtype=wp._src.types.type_scalar_type(dtype), device=device)
        wp.utils.array_inner(a, b, out=result)
        test.assertEqual(result.numpy()[0], 14.0)

    # test with different instances of same type
    a = wp.array((1.0, 2.0, 3.0), dtype=wp.vec3, device=device)
    b = wp.array((1.0, 2.0, 3.0), dtype=wp.types.vector(3, float), device=device)
    test.assertEqual(wp.utils.array_inner(a, b), 14.0)


def test_array_inner_strided_views(test, device):
    """Reduce strided operands and logical prefixes with host and array outputs."""
    for dtype in (wp.float32, wp.float64):
        base = wp.array((1.0, 100.0, 2.0, 200.0, 3.0, 300.0), dtype=dtype, device=device)
        matrix = wp.array(((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)), dtype=dtype, device=device)
        for view in (base[::2], matrix.transpose(), matrix[:, ::2]):
            contiguous = wp.array(view.numpy() + 1, dtype=dtype, device=device)
            for a, b in ((view, view), (view, contiguous), (contiguous, view)):
                for count in (None, view.size, 2):
                    with test.subTest(
                        dtype=dtype, shape=a.shape, a_strides=a.strides, b_strides=b.strides, count=count
                    ):
                        expected = np.dot(a.numpy().flatten()[:count], b.numpy().flatten()[:count])
                        test.assertEqual(wp.utils.array_inner(a, b, count=count), expected)

                        result = wp.empty(shape=(1,), dtype=dtype, device=device)
                        wp.utils.array_inner(a, b, out=result, count=count)
                        test.assertEqual(result.numpy()[0], expected)


def test_array_inner_error_count_exceeds_size(test, device):
    """Reject inner-product counts exceeding the logical array or reduction axis."""
    for dtype in (wp.float32, wp.float64, wp.vec3, wp.mat22):
        # Padding keeps a missing count guard from overrunning the allocation.
        base = wp.zeros(24, dtype=dtype, device=device)
        for values in (base[:6].reshape((2, 3)), base[:0].reshape((0, 3)), base[:0].reshape((2, 0))):
            for axis in (None, 0, 1, -1, -2):
                limit = values.size if axis is None else values.shape[axis]
                with test.subTest(dtype=dtype, shape=values.shape, axis=axis):
                    with test.assertRaisesRegex(RuntimeError, r"array_inner\(\).*count.*exceed"):
                        wp.utils.array_inner(values, values, count=limit + 1, axis=axis)


def test_array_inner_error_shapes_mismatch(test, device):
    """Verify that ``array_inner()`` rejects mismatched input shapes."""
    cases = (
        ((2,), (3,), {}),
        ((2, 3), (6,), {}),
        ((2, 3), (6,), {"axis": 1}),
        ((2, 3), (6,), {"count": 0}),
        ((0, 3), (3, 0), {}),
    )

    for a_shape, b_shape, kwargs in cases:
        with test.subTest(a_shape=a_shape, b_shape=b_shape, kwargs=kwargs):
            a = wp.empty(a_shape, dtype=wp.float32, device=device)
            b = wp.empty(b_shape, dtype=wp.float32, device=device)

            with test.assertRaises(ValueError) as raises:
                wp.utils.array_inner(a, b, **kwargs)

            test.assertEqual(
                str(raises.exception),
                f"array_inner() arguments must have the same shape, got {a_shape} and {b_shape}",
            )


def test_array_inner_error_dtypes_mismatch(test, device):
    a = wp.array((1.0, 2.0, 3.0), dtype=wp.float32, device=device)
    b = wp.array((1.0, 2.0, 3.0), dtype=wp.float64, device=device)
    with test.assertRaisesRegex(
        RuntimeError,
        r"A and b array data types do not match \(float32 vs float64\)$",
    ):
        wp.utils.array_inner(a, b)


def test_array_inner_error_out_dtype_mismatch(test, device):
    a = wp.array((1.0, 2.0, 3.0), dtype=wp.float32, device=device)
    b = wp.array((1.0, 2.0, 3.0), dtype=wp.float32, device=device)
    result = wp.empty(shape=(1,), dtype=wp.float64, device=device)
    with test.assertRaisesRegex(
        RuntimeError,
        r"out array should have type float32$",
    ):
        wp.utils.array_inner(a, b, result)


def test_array_inner_error_out_shape_mismatch(test, device):
    a = wp.array((1.0, 2.0, 3.0), dtype=wp.float32, device=device)
    b = wp.array((1.0, 2.0, 3.0), dtype=wp.float32, device=device)
    result = wp.empty(shape=(2,), dtype=wp.float32, device=device)
    with test.assertRaisesRegex(
        RuntimeError,
        r"out array should have shape \(1,\)$",
    ):
        wp.utils.array_inner(a, b, result)


def test_array_inner_error_unsupported_dtype(test, device):
    a = wp.array((1, 2, 3), dtype=int, device=device)
    b = wp.array((1, 2, 3), dtype=int, device=device)
    with test.assertRaisesRegex(
        RuntimeError,
        r"Unsupported data type: int32$",
    ):
        wp.utils.array_inner(a, b)


def test_array_cast(test, device):
    values = wp.array((1, 2, 3), dtype=int, device=device)
    result = wp.empty(3, dtype=float, device=device)
    wp.utils.array_cast(values, result)
    test.assertEqual(result.dtype, wp.float32)
    test.assertEqual(result.shape, (3,))
    assert_np_equal(result.numpy(), np.array((1.0, 2.0, 3.0), dtype=float))

    values = wp.array((1, 2, 3, 4), dtype=int, device=device)
    result = wp.empty((2, 2), dtype=float, device=device)
    wp.utils.array_cast(values, result)
    test.assertEqual(result.dtype, wp.float32)
    test.assertEqual(result.shape, (2, 2))
    assert_np_equal(result.numpy(), np.array(((1.0, 2.0), (3.0, 4.0)), dtype=float))

    values = wp.array(((1, 2), (3, 4)), dtype=wp.vec2, device=device)
    result = wp.zeros(2, dtype=float, device=device)
    wp.utils.array_cast(values, result, count=1)
    test.assertEqual(result.dtype, wp.float32)
    test.assertEqual(result.shape, (2,))
    assert_np_equal(result.numpy(), np.array((1.0, 2.0), dtype=float))

    values = wp.array(((1, 2), (3, 4)), dtype=int, device=device)
    result = wp.zeros((2, 2), dtype=int, device=device)
    wp.utils.array_cast(values, result)
    test.assertEqual(result.dtype, wp.int32)
    test.assertEqual(result.shape, (2, 2))
    assert_np_equal(result.numpy(), np.array(((1, 2), (3, 4)), dtype=int))


def test_array_cast_multidim(test, device):
    for shape in ((3, 4), (2, 3, 2), (2, 1, 3, 2)):
        expected = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        values = wp.array(expected, dtype=wp.float32, device=device)
        result = wp.zeros(shape, dtype=wp.float64, device=device)
        wp.utils.array_cast(values, result)
        test.assertEqual(result.dtype, wp.float64)
        test.assertEqual(result.shape, shape)
        assert_np_equal(result.numpy(), expected.astype(np.float64))

    # A one-dimensional cast still works after the multi-dimensional ones.
    values = wp.array((1.5, 2.5), dtype=wp.float32, device=device)
    result = wp.zeros(2, dtype=wp.int32, device=device)
    wp.utils.array_cast(values, result)
    assert_np_equal(result.numpy(), np.array((1, 2), dtype=np.int32))


def test_array_cast_error_shape_mismatch(test, device):
    values = wp.zeros((2, 3), dtype=wp.float32, device=device)
    result = wp.zeros((3, 2), dtype=wp.float64, device=device)
    with test.assertRaisesRegex(
        RuntimeError,
        r"Array shapes do not match \(\(2, 3\) vs \(3, 2\)\)$",
    ):
        wp.utils.array_cast(values, result)


def test_array_cast_error_count_exceeds_size(test, device):
    values = wp.array(np.arange(1, 11, dtype=np.float32), device=device)
    result = wp.zeros(10, dtype=wp.int32, device=device)
    with test.assertRaisesRegex(
        RuntimeError,
        r"Cast count \(10\) exceeds the input size \(10\) or output size \(3\)$",
    ):
        wp.utils.array_cast(values, result[:3])

    with test.assertRaisesRegex(
        RuntimeError,
        r"Cast count \(5\) exceeds the input size \(3\) or output size \(10\)$",
    ):
        wp.utils.array_cast(values[:3], result, count=5)

    # Nothing may be written past the end of the output view.
    assert_np_equal(result.numpy(), np.zeros(10, dtype=np.int32))


def test_array_cast_error_unsupported_partial_cast(test, device):
    values = wp.array(((1, 2), (3, 4)), dtype=int, device=device)
    result = wp.zeros((2, 2), dtype=float, device=device)
    with test.assertRaisesRegex(
        RuntimeError,
        r"Partial cast is not supported for arrays with more than one dimension$",
    ):
        wp.utils.array_cast(values, result, count=1)


def parenthesized_multiline_lambda():
    # qd is intentionally unused to match a two-argument callback signature.
    # fmt: off
    return lambda q, qd: (
        q[0] == 0.0
        and q[1] == 0.0
    )
    # fmt: on


devices = get_test_devices()
cuda_devices = get_cuda_test_devices()


class TestUtils(unittest.TestCase):
    def test_create_warp_function_parenthesized_multiline_lambda(self):
        original_fn = parenthesized_multiline_lambda()
        created_fn, _ = wp.utils.create_warp_function(original_fn)

        self.assertTrue(callable(created_fn))
        q = (0.0, 0.0)
        qd = (0.0, 0.0)
        self.assertEqual(original_fn(q, qd), created_fn(q, qd))

    def test_create_warp_function_name_is_deterministic(self):
        script = (
            "import warp as wp\n"
            "from warp.tests.test_utils import parenthesized_multiline_lambda\n"
            "created_fn, _ = wp.utils.create_warp_function(parenthesized_multiline_lambda())\n"
            'print(f"created-function-key:{created_fn.key}")\n'
        )
        marker = "created-function-key:"
        keys = []

        for seed in ("1", "2"):
            env = os.environ.copy()
            env["PYTHONHASHSEED"] = seed
            result = subprocess.run(
                [sys.executable, "-c", script],
                check=False,
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertEqual(
                result.returncode,
                0,
                msg=f"Subprocess failed for PYTHONHASHSEED={seed}:\n{result.stderr}",
            )
            matching_lines = [line for line in result.stdout.splitlines() if line.startswith(marker)]
            self.assertEqual(
                len(matching_lines),
                1,
                msg=f"Expected one function-key marker in subprocess output:\n{result.stdout}",
            )
            keys.append(matching_lines[0].removeprefix(marker))

        self.assertEqual(keys[0], keys[1])
        self.assertRegex(keys[0], r"^func_[0-9a-f]{16}$")

    def test_warn(self):
        # Clear any state from prior tests in the same process.
        _logger._warnings_seen.clear()

        # Multiple warnings get printed out each time.
        with contextlib.redirect_stderr(io.StringIO()) as f:
            log_warning("hello, world!")
            log_warning("hello, world!")

        expected = "Warp UserWarning: hello, world!\nWarp UserWarning: hello, world!\n"

        self.assertEqual(f.getvalue(), expected)

        # Multiple similar DeprecationWarnings with once=True get printed out only once.
        with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()) as f:
            warnings.simplefilter("always")
            log_warning("once_msg_utils_test", category=DeprecationWarning, once=True)
            log_warning("once_msg_utils_test", category=DeprecationWarning, once=True)

        expected = "Warp DeprecationWarning: once_msg_utils_test\n"

        self.assertEqual(f.getvalue(), expected)

        # Clear once-seen state for next sub-test.
        _logger._warnings_seen.clear()

        # Multiple different DeprecationWarnings with once=True get printed out each time.
        with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()) as f:
            warnings.simplefilter("always")
            log_warning("foo_once_utils_test", category=DeprecationWarning, once=True)
            log_warning("bar_once_utils_test", category=DeprecationWarning, once=True)

        expected = "Warp DeprecationWarning: foo_once_utils_test\nWarp DeprecationWarning: bar_once_utils_test\n"

        self.assertEqual(f.getvalue(), expected)

    def test_transform_expand(self):
        t = (1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0)
        self.assertEqual(
            wp.transform_expand(t),
            wp.transformf(p=(1.0, 2.0, 3.0), q=(4.0, 3.0, 2.0, 1.0)),
        )

    @unittest.skipUnless(wp.is_cuda_available(), "Requires CUDA")
    def test_array_scan_error_devices_mismatch(self):
        values = wp.zeros(123, dtype=int, device="cpu")
        result = wp.zeros_like(values, device="cuda:0")
        with self.assertRaisesRegex(
            RuntimeError,
            r"In and out array storage devices do not match \(cpu vs cuda:0\)$",
        ):
            wp.utils.array_scan(values, result, True)

    @unittest.skipUnless(wp.is_cuda_available(), "Requires CUDA")
    def test_radix_sort_pairs_error_devices_mismatch(self):
        keys = wp.array((1, 2, 3), dtype=int, device="cpu")
        values = wp.array((1, 2, 3), dtype=int, device="cuda:0")
        with self.assertRaisesRegex(
            RuntimeError,
            r"Keys and values array storage devices do not match \(cpu vs cuda:0\)$",
        ):
            wp.utils.radix_sort_pairs(keys, values, 1)

    @unittest.skipUnless(wp.is_cuda_available(), "Requires CUDA")
    def test_segmented_sort_pairs_error_devices_mismatch(self):
        """Reject segment-index arrays stored on a different device."""
        # Use a zero count to prove device validation runs before the no-op
        # return and without requiring cross-device data buffers.
        keys = wp.array((), dtype=int, device="cpu")
        values = wp.array((), dtype=int, device="cpu")
        segment_starts = wp.array((), dtype=int, device="cuda:0")
        segment_ends = wp.array((), dtype=int, device="cuda:0")

        with self.assertRaisesRegex(
            RuntimeError,
            r"Keys, values, and segment index array storage devices must match$",
        ):
            wp.utils.segmented_sort_pairs(keys, values, 0, segment_starts, segment_ends)

    def test_segmented_sort_pairs_cpu_error_preserves_inputs(self):
        """Reject a later invalid range before sorting an earlier valid range."""
        keys_np = np.array((2, 1, 4, 3, 0, 0, 0, 0), dtype=np.int32)
        values_np = np.array((20, 10, 40, 30, 0, 0, 0, 0), dtype=np.int32)
        keys = wp.array(keys_np, device="cpu")
        values = wp.array(values_np, device="cpu")
        segment_starts = wp.array((0, 2), dtype=wp.int32, device="cpu")
        segment_ends = wp.array((2, 5), dtype=wp.int32, device="cpu")

        with suppress_native_error_output():
            with self.assertRaisesRegex(ValueError, r"Invalid segment range at index 1"):
                wp.utils.segmented_sort_pairs(keys, values, 4, segment_starts, segment_ends)

        np.testing.assert_array_equal(keys.numpy(), keys_np)
        np.testing.assert_array_equal(values.numpy(), values_np)

    @unittest.skipUnless(wp.is_cuda_available(), "Requires CUDA")
    def test_array_inner_error_out_device_mismatch(self):
        a = wp.array((1.0, 2.0, 3.0), dtype=wp.float32, device="cpu")
        b = wp.array((1.0, 2.0, 3.0), dtype=wp.float32, device="cpu")
        result = wp.empty(shape=(1,), dtype=wp.float32, device="cuda:0")
        with self.assertRaisesRegex(
            RuntimeError,
            r"out storage device should match values array$",
        ):
            wp.utils.array_inner(a, b, result)

    @unittest.skipUnless(wp.is_cuda_available(), "Requires CUDA")
    def test_array_sum_error_out_device_mismatch(self):
        values = wp.array((1.0, 2.0, 3.0), dtype=wp.float32, device="cpu")
        result = wp.empty(shape=(1,), dtype=wp.float32, device="cuda:0")
        with self.assertRaisesRegex(
            RuntimeError,
            r"out storage device should match values array$",
        ):
            wp.utils.array_sum(values, out=result)

    @unittest.skipUnless(wp.is_cuda_available(), "Requires CUDA")
    def test_array_inner_error_devices_mismatch(self):
        a = wp.array((1.0, 2.0, 3.0), dtype=wp.float32, device="cpu")
        b = wp.array((1.0, 2.0, 3.0), dtype=wp.float32, device="cuda:0")
        with self.assertRaisesRegex(
            RuntimeError,
            r"A and b array storage devices do not match \(cpu vs cuda:0\)$",
        ):
            wp.utils.array_inner(a, b)

    @unittest.skipUnless(wp.is_cuda_available(), "Requires CUDA")
    def test_array_cast_error_devices_mismatch(self):
        values = wp.array((1, 2, 3), dtype=int, device="cpu")
        result = wp.empty(3, dtype=float, device="cuda:0")
        with self.assertRaisesRegex(
            RuntimeError,
            r"Array storage devices do not match \(cpu vs cuda:0\)$",
        ):
            wp.utils.array_cast(values, result)

    def test_mesh_adjacency(self):
        triangles = (
            (0, 3, 1),
            (0, 2, 3),
        )
        adj = wp._src.utils.MeshAdjacency(triangles, len(triangles))
        expected_edges = {
            (0, 3): (0, 3, 1, 2, 0, 1),
            (1, 3): (3, 1, 0, -1, 0, -1),
            (0, 1): (1, 0, 3, -1, 0, -1),
            (0, 2): (0, 2, 3, -1, 1, -1),
            (2, 3): (2, 3, 0, -1, 1, -1),
        }
        edges = {k: (e.v0, e.v1, e.o0, e.o1, e.f0, e.f1) for k, e in adj.edges.items()}
        self.assertDictEqual(edges, expected_edges)

    def test_mesh_adjacency_error_manifold(self):
        triangles = (
            (0, 3, 1),
            (0, 2, 3),
            (3, 0, 1),
        )

        with contextlib.redirect_stdout(io.StringIO()) as f:
            wp._src.utils.MeshAdjacency(triangles, len(triangles))

        self.assertEqual(f.getvalue(), "Detected non-manifold edge\n")

    def test_scoped_timer(self):
        with contextlib.redirect_stdout(io.StringIO()) as f:
            with wp.ScopedTimer("hello"):
                pass

        self.assertRegex(f.getvalue(), r"^hello took \d+\.\d+ ms$")

        with contextlib.redirect_stdout(io.StringIO()) as f:
            with wp.ScopedTimer("hello", detailed=True):
                pass

        self.assertRegex(f.getvalue(), r"^         \d+ function calls in \d+\.\d+ seconds")
        self.assertRegex(f.getvalue(), r"hello took \d+\.\d+ ms$")

    @unittest.skipUnless(wp.is_cuda_available(), "Requires CUDA")
    def test_scoped_timer_cuda_timing(self):
        """Verify ``ScopedTimer`` returns usable CUDA memory-copy timing results."""
        src = wp.ones(16, dtype=wp.float32, device="cuda:0")
        dst = wp.zeros_like(src)

        with wp.ScopedTimer("copy", print=False, synchronize=True, cuda_filter=wp.TIMING_MEMCPY) as timer:
            wp.copy(dst, src)

        self.assertEqual(len(timer.timing_results), 1)
        result = timer.timing_results[0]
        self.assertEqual(result.device, wp.get_device("cuda:0"))
        self.assertEqual(result.name, "memcpy DtoD")
        self.assertEqual(result.filter, wp.TIMING_MEMCPY)
        self.assertGreaterEqual(result.elapsed, 0.0)


add_function_test(TestUtils, "test_array_scan", test_array_scan, devices=devices)
add_function_test(TestUtils, "test_array_scan_vector", test_array_scan_vector, devices=devices)
add_function_test(TestUtils, "test_array_scan_strided_views", test_array_scan_strided_views, devices=devices)
add_function_test(TestUtils, "test_array_scan_stride_range", test_array_scan_stride_range, devices=devices)
add_function_test(
    TestUtils,
    "test_array_scan_single_element_stride_range",
    test_array_scan_single_element_stride_range,
    devices=devices,
)
add_function_test(TestUtils, "test_array_scan_empty", test_array_scan_empty, devices=devices)
add_function_test(
    TestUtils, "test_array_scan_error_sizes_mismatch", test_array_scan_error_sizes_mismatch, devices=devices
)
add_function_test(
    TestUtils, "test_array_scan_error_dtypes_mismatch", test_array_scan_error_dtypes_mismatch, devices=devices
)
add_function_test(
    TestUtils, "test_array_scan_error_unsupported_dtype", test_array_scan_error_unsupported_dtype, devices=devices
)
add_function_test(TestUtils, "test_array_scan_temp_storage", test_array_scan_temp_storage, devices=devices)
add_function_test(TestUtils, "test_array_scan_temp_storage_reuse", test_array_scan_temp_storage_reuse, devices=devices)
add_function_test(TestUtils, "test_array_scan_temp_storage_size", test_array_scan_temp_storage_size, devices=devices)
add_function_test(
    TestUtils, "test_array_scan_temp_storage_errors", test_array_scan_temp_storage_errors, devices=devices
)
add_function_test(
    TestUtils,
    "test_array_scan_temp_storage_capture_while",
    test_array_scan_temp_storage_capture_while,
    devices=get_selected_cuda_test_devices(),
)
add_function_test(
    TestUtils,
    "test_array_scan_temp_storage_foreign_capture",
    test_array_scan_temp_storage_foreign_capture,
    devices=get_selected_cuda_test_devices(),
)
add_function_test(
    TestUtils,
    "test_array_scan_temp_storage_foreign_capture_registered",
    test_array_scan_temp_storage_foreign_capture_registered,
    devices=get_selected_cuda_test_devices(),
)
add_function_test(
    TestUtils,
    "test_array_scan_temp_storage_foreign_capture_while",
    test_array_scan_temp_storage_foreign_capture_while,
    devices=get_selected_cuda_test_devices(),
)
add_function_test(
    TestUtils,
    "test_array_scan_temp_storage_capture_if",
    test_array_scan_temp_storage_capture_if,
    devices=get_selected_cuda_test_devices(),
)
add_function_test(
    TestUtils,
    "test_array_scan_temp_storage_capture_while_multiple_scans",
    test_array_scan_temp_storage_capture_while_multiple_scans,
    devices=get_selected_cuda_test_devices(),
)
add_function_test(
    TestUtils,
    "test_array_scan_temp_storage_graph_replay",
    test_array_scan_temp_storage_graph_replay,
    devices=get_selected_cuda_test_devices(),
)
add_function_test(
    TestUtils,
    "test_array_scan_temp_storage_streams",
    test_array_scan_temp_storage_streams,
    devices=get_selected_cuda_test_devices(),
)
add_function_test(TestUtils, "test_radix_sort_pairs", test_radix_sort_pairs, devices=devices)
add_function_test(
    TestUtils,
    "test_radix_sort_pairs_graph_capture",
    test_radix_sort_pairs_graph_capture,
    devices=get_selected_cuda_test_devices(),
)
add_function_test(
    TestUtils,
    "test_radix_sort_pairs_graph_capture_independent_graphs",
    test_radix_sort_pairs_graph_capture_independent_graphs,
    devices=get_selected_cuda_test_devices(),
)
add_function_test(
    TestUtils,
    "test_radix_sort_pairs_foreign_capture",
    test_radix_sort_pairs_foreign_capture,
    devices=get_selected_cuda_test_devices(),
    check_output=False,  # Warp warns on stderr about the untracked scratch.
)
add_function_test(
    TestUtils,
    "test_radix_sort_pairs_capture_if_forked_stream",
    test_radix_sort_pairs_capture_if_forked_stream,
    devices=get_selected_cuda_test_devices(),
)
add_function_test(
    TestUtils,
    "test_radix_sort_pairs_graph_capture_multi_stream",
    test_radix_sort_pairs_graph_capture_multi_stream,
    devices=get_selected_cuda_test_devices(),
)
add_function_test(
    TestUtils,
    "test_radix_sort_pairs_capture_while",
    test_radix_sort_pairs_capture_while,
    devices=get_selected_cuda_test_devices(),
)
add_function_test(
    TestUtils,
    "test_radix_sort_pairs_graph_capture_stream_destruction",
    test_radix_sort_pairs_graph_capture_stream_destruction,
    devices=get_selected_cuda_test_devices(),
)
add_function_test(
    TestUtils,
    "test_radix_sort_pairs_graph_capture_pause",
    test_radix_sort_pairs_graph_capture_pause,
    devices=get_selected_cuda_test_devices(),
)
add_function_test(
    TestUtils,
    "test_segmented_sort_pairs_graph_capture",
    test_segmented_sort_pairs_graph_capture,
    devices=get_selected_cuda_test_devices(),
)
add_function_test(TestUtils, "test_radix_sort_pairs_signed_keys", test_radix_sort_pairs_signed_keys, devices=devices)
add_function_test(TestUtils, "test_radix_sort_pairs_bit_range", test_radix_sort_pairs_bit_range, devices=devices)
add_function_test(TestUtils, "test_radix_sort_pairs_value_types", test_radix_sort_pairs_value_types, devices=devices)
add_function_test(
    TestUtils,
    "test_radix_sort_pairs_64_bit_keys_8_byte_values",
    test_radix_sort_pairs_64_bit_keys_8_byte_values,
    devices=devices,
)
add_function_test(TestUtils, "test_radix_sort_pairs_empty", test_radix_sort_pairs_empty, devices=devices)
add_function_test(
    TestUtils,
    "test_radix_sort_pairs_error_insufficient_storage",
    test_radix_sort_pairs_error_insufficient_storage,
    devices=devices,
)
add_function_test(
    TestUtils,
    "test_radix_sort_pairs_error_unsupported_dtype",
    test_radix_sort_pairs_error_unsupported_dtype,
    devices=devices,
)
add_function_test(
    TestUtils,
    "test_radix_sort_pairs_error_invalid_bit_range",
    test_radix_sort_pairs_error_invalid_bit_range,
    devices=devices,
)
add_function_test(
    TestUtils,
    "test_radix_sort_pairs_error_non_contiguous",
    test_radix_sort_pairs_error_non_contiguous,
    devices=devices,
)
add_function_test(TestUtils, "test_segmented_sort_pairs", test_segmented_sort_pairs, devices=devices)
add_function_test(TestUtils, "test_segmented_sort_pairs_empty", test_segmented_sort_pairs_empty, devices=devices)
add_function_test(
    TestUtils, "test_segmented_sort_pairs_no_segments", test_segmented_sort_pairs_no_segments, devices=devices
)
add_function_test(
    TestUtils,
    "test_segmented_sort_pairs_error_insufficient_storage",
    test_segmented_sort_pairs_error_insufficient_storage,
    devices=devices,
)
add_function_test(
    TestUtils,
    "test_segmented_sort_pairs_error_negative_count",
    test_segmented_sort_pairs_error_negative_count,
    devices=devices,
)
add_function_test(
    TestUtils,
    "test_segmented_sort_pairs_error_non_integer_count",
    test_segmented_sort_pairs_error_non_integer_count,
    devices=devices,
)
add_function_test(
    TestUtils,
    "test_segmented_sort_pairs_error_count_exceeds_int32",
    test_segmented_sort_pairs_error_count_exceeds_int32,
    devices=devices,
)
add_function_test(
    TestUtils,
    "test_segmented_sort_pairs_error_segment_size_mismatch",
    test_segmented_sort_pairs_error_segment_size_mismatch,
    devices=devices,
)
add_function_test(
    TestUtils,
    "test_segmented_sort_pairs_error_multidimensional_segments",
    test_segmented_sort_pairs_error_multidimensional_segments,
    devices=devices,
)
add_function_test(
    TestUtils,
    "test_segmented_sort_pairs_error_non_contiguous",
    test_segmented_sort_pairs_error_non_contiguous,
    devices=devices,
)
add_function_test(
    TestUtils,
    "test_segmented_sort_pairs_invalid_ranges",
    test_segmented_sort_pairs_invalid_ranges,
    devices=devices,
)
add_function_test(
    TestUtils,
    "test_segmented_sort_pairs_invalid_inferred_range",
    test_segmented_sort_pairs_invalid_inferred_range,
    devices=devices,
)
add_function_test(
    TestUtils,
    "test_segmented_sort_pairs_error_unsupported_dtype",
    test_segmented_sort_pairs_error_unsupported_dtype,
    devices=devices,
)
add_function_test(TestUtils, "test_array_sum", test_array_sum, devices=devices)
add_function_test(
    TestUtils, "test_array_sum_error_count_exceeds_size", test_array_sum_error_count_exceeds_size, devices=devices
)
add_function_test(TestUtils, "test_array_sum_strided_views", test_array_sum_strided_views, devices=devices)
add_function_test(TestUtils, "test_array_sum_inner_compact_views", test_array_sum_inner_compact_views, devices=devices)
add_function_test(
    TestUtils,
    "test_array_sum_inner_strided_composite_views",
    test_array_sum_inner_strided_composite_views,
    devices=devices,
)
add_function_test(
    TestUtils,
    "test_array_sum_inner_strided_graph",
    test_array_sum_inner_strided_graph,
    devices=get_cuda_test_devices_with_mempool(),
)
add_function_test(
    TestUtils, "test_array_sum_error_out_dtype_mismatch", test_array_sum_error_out_dtype_mismatch, devices=devices
)
add_function_test(
    TestUtils, "test_array_sum_error_out_shape_mismatch", test_array_sum_error_out_shape_mismatch, devices=devices
)
add_function_test(
    TestUtils, "test_array_sum_error_unsupported_dtype", test_array_sum_error_unsupported_dtype, devices=devices
)
add_function_test(TestUtils, "test_array_inner", test_array_inner, devices=devices)
add_function_test(
    TestUtils, "test_array_inner_error_count_exceeds_size", test_array_inner_error_count_exceeds_size, devices=devices
)
add_function_test(TestUtils, "test_array_inner_strided_views", test_array_inner_strided_views, devices=devices)
add_function_test(
    TestUtils, "test_array_inner_error_shapes_mismatch", test_array_inner_error_shapes_mismatch, devices=devices
)
add_function_test(
    TestUtils, "test_array_inner_error_dtypes_mismatch", test_array_inner_error_dtypes_mismatch, devices=devices
)
add_function_test(
    TestUtils, "test_array_inner_error_out_dtype_mismatch", test_array_inner_error_out_dtype_mismatch, devices=devices
)
add_function_test(
    TestUtils, "test_array_inner_error_out_shape_mismatch", test_array_inner_error_out_shape_mismatch, devices=devices
)
add_function_test(
    TestUtils, "test_array_inner_error_unsupported_dtype", test_array_inner_error_unsupported_dtype, devices=devices
)
add_function_test(TestUtils, "test_array_cast", test_array_cast, devices=devices)
add_function_test(TestUtils, "test_array_cast_multidim", test_array_cast_multidim, devices=devices)
add_function_test(
    TestUtils, "test_array_cast_error_shape_mismatch", test_array_cast_error_shape_mismatch, devices=devices
)
add_function_test(
    TestUtils, "test_array_cast_error_count_exceeds_size", test_array_cast_error_count_exceeds_size, devices=devices
)
add_function_test(
    TestUtils,
    "test_array_scan_error_device_failure_is_reported",
    test_array_scan_error_device_failure_is_reported,
    devices=cuda_devices,
)
add_function_test(
    TestUtils,
    "test_array_cast_error_unsupported_partial_cast",
    test_array_cast_error_unsupported_partial_cast,
    devices=devices,
)


add_function_test(TestUtils, "test_quat_between_opposite_vectors", test_quat_between_opposite_vectors, devices=devices)
add_function_test(
    TestUtils,
    "test_quat_between_nearly_opposite_vectors_preserves_rotation_plane",
    test_quat_between_nearly_opposite_vectors_preserves_rotation_plane,
    devices=devices,
)
add_function_test(
    TestUtils,
    "test_quat_between_vectors_preserves_regular_rotations",
    test_quat_between_vectors_preserves_regular_rotations,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
