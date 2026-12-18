# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import re
import tempfile
import time
import unittest
from contextlib import nullcontext

import numpy as np

import warp as wp
from warp._src.context import DeviceLike
from warp.sparse import bsr_compress, bsr_from_triplets
from warp.tests.unittest_utils import *
from warp.tests.unittest_utils import _limited_native_pool, _require_limited_native_pool


@wp.kernel
def multiply_by_one_kernel(array: wp.array[wp.float32]):
    tid = wp.tid()
    array[tid] = array[tid] * 1.0


def launch_multiply_by_one(array: wp.array[wp.float32]):
    wp.launch(multiply_by_one_kernel, dim=array.size, inputs=[array])


@wp.kernel
def multiply_by_two_kernel(array: wp.array[wp.float32]):
    tid = wp.tid()
    array[tid] = array[tid] * 2.0


def launch_multiply_by_two(array: wp.array[wp.float32]):
    wp.launch(multiply_by_two_kernel, dim=array.size, inputs=[array])


@wp.kernel
def multiply_by_two_kernel_limited(array: wp.array[wp.float32], condition: wp.array[wp.int32], limit: float):
    tid = wp.tid()
    array[tid] = array[tid] * 2.0

    # set termination condition if limit exceeded
    if array[tid] > limit:
        condition[0] = 0


def launch_multiply_by_two_until_limit(array: wp.array[wp.float32], cond: wp.array[wp.int32], limit: float):
    wp.launch(multiply_by_two_kernel_limited, dim=array.size, inputs=[array, cond, limit])


@wp.kernel
def multiply_by_three_kernel(array: wp.array[wp.float32]):
    tid = wp.tid()
    array[tid] = array[tid] * 3.0


def launch_multiply_by_three(array: wp.array[wp.float32]):
    wp.launch(multiply_by_three_kernel, dim=array.size, inputs=[array])


@wp.kernel
def multiply_by_five_kernel(array: wp.array[wp.float32]):
    tid = wp.tid()
    array[tid] = array[tid] * 5.0


def launch_multiply_by_five(array: wp.array[wp.float32]):
    wp.launch(multiply_by_five_kernel, dim=array.size, inputs=[array])


@wp.kernel
def multiply_by_seven_kernel(array: wp.array[wp.float32]):
    tid = wp.tid()
    array[tid] = array[tid] * 7.0


def launch_multiply_by_seven(array: wp.array[wp.float32]):
    wp.launch(multiply_by_seven_kernel, dim=array.size, inputs=[array])


@wp.kernel
def multiply_by_eleven_kernel(array: wp.array[wp.float32]):
    tid = wp.tid()
    array[tid] = array[tid] * 11.0


def launch_multiply_by_eleven(array: wp.array[wp.float32]):
    wp.launch(multiply_by_eleven_kernel, dim=array.size, inputs=[array])


@wp.kernel
def multiply_by_thirteen_kernel(array: wp.array[wp.float32]):
    tid = wp.tid()
    array[tid] = array[tid] * 13.0


def launch_multiply_by_thirteen(array: wp.array[wp.float32]):
    wp.launch(multiply_by_thirteen_kernel, dim=array.size, inputs=[array])


def launch_multiply_by_two_or_thirteen(array: wp.array[wp.float32], cond: wp.array[wp.int32]):
    wp.capture_if(
        cond,
        lambda: launch_multiply_by_two(array),
        lambda: launch_multiply_by_thirteen(array),
    )


def launch_multiply_by_three_or_eleven(array: wp.array[wp.float32], cond: wp.array[wp.int32]):
    wp.capture_if(
        cond,
        lambda: launch_multiply_by_three(array),
        lambda: launch_multiply_by_eleven(array),
    )


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_if_capture(test, device):
    assert device.is_cuda

    with wp.ScopedDevice(device):
        array = wp.zeros(4, dtype=wp.float32)
        condition = wp.zeros(1, dtype=wp.int32)

        # preload module before graph capture
        wp.load_module(device=device)

        # capture graph
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_if(
                condition,
                launch_multiply_by_two,
                array=array,
            )

        # test different conditions
        for cond in [0, 1]:
            array.assign([1.0, 2.0, 3.0, 4.0])
            condition.assign([cond])

            wp.capture_launch(capture.graph)

            if cond == 0:
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            else:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


def test_if_capture_with_subgraph(test, device):
    if device.is_cuda and not wp.is_conditional_graph_supported():
        test.skipTest("Conditional graph nodes not supported")

    with wp.ScopedDevice(device):
        array = wp.zeros(4, dtype=wp.float32)
        condition = wp.zeros(1, dtype=wp.int32)

        # preload module before graph capture
        wp.load_module(device=device)

        # capture if branch graph
        with wp.ScopedCapture(force_module_load=False) as if_capture:
            launch_multiply_by_two(array)

        # capture main graph
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_if(
                condition,
                if_capture.graph,
                array=array,
            )

        # test different conditions
        for cond in [0, 1]:
            array.assign([1.0, 2.0, 3.0, 4.0])
            condition.assign([cond])

            wp.capture_launch(capture.graph)

            if cond == 0:
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            else:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


def test_if_nocapture(test, device):
    with wp.ScopedDevice(device):
        # test different conditions
        for cond in [0, 1]:
            array = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32)
            condition = wp.array([cond], dtype=wp.int32)

            wp.capture_if(
                condition,
                launch_multiply_by_two,
                array=array,
            )

            if cond == 0:
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            else:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


def test_if_with_subgraph(test, device):
    assert device.is_cuda

    with wp.ScopedDevice(device):
        # test different conditions
        for cond in [0, 1]:
            array = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32)
            condition = wp.array([cond], dtype=wp.int32)

            # capture if branch graph
            with wp.ScopedCapture(force_module_load=False) as if_capture:
                launch_multiply_by_two(array)

            wp.capture_if(
                condition,
                if_capture.graph,
            )

            if cond == 0:
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            else:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_if_else_capture(test, device):
    assert device.is_cuda

    with wp.ScopedDevice(device):
        array = wp.zeros(4, dtype=wp.float32)
        condition = wp.zeros(1, dtype=wp.int32)

        # preload module before graph capture
        wp.load_module(device=device)

        # capture graph
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_if(
                condition,
                launch_multiply_by_two,
                launch_multiply_by_three,
                array=array,
            )

        # test different conditions
        for cond in [0, 1]:
            array.assign([1.0, 2.0, 3.0, 4.0])
            condition.assign([cond])

            wp.capture_launch(capture.graph)

            if cond == 0:
                expected = np.array([3.0, 6.0, 9.0, 12.0], dtype=np.float32)
            else:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


def test_if_else_capture_with_subgraph(test, device):
    if device.is_cuda and not wp.is_conditional_graph_supported():
        test.skipTest("Conditional graph nodes not supported")

    with wp.ScopedDevice(device):
        array = wp.zeros(4, dtype=wp.float32)
        condition = wp.zeros(1, dtype=wp.int32)

        # preload module before graph capture
        wp.load_module(device=device)

        with wp.ScopedCapture(force_module_load=False) as capture_true:
            launch_multiply_by_two(array)

        with wp.ScopedCapture(force_module_load=False) as capture_false:
            launch_multiply_by_three(array)

        # capture graph
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_if(
                condition,
                capture_true.graph,
                capture_false.graph,
                array=array,
            )

            launch_multiply_by_one(array)

        # test different conditions
        for cond in [0, 1]:
            array.assign([1.0, 2.0, 3.0, 4.0])
            condition.assign([cond])

            wp.capture_launch(capture.graph)

            if cond == 0:
                expected = np.array([3.0, 6.0, 9.0, 12.0], dtype=np.float32)
            else:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


def test_if_else_nocapture(test, device):
    with wp.ScopedDevice(device):
        # test different conditions
        for cond in [0, 1]:
            array = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32)
            condition = wp.array([cond], dtype=wp.int32)

            wp.capture_if(
                condition,
                launch_multiply_by_two,
                launch_multiply_by_three,
                array=array,
            )

            if cond == 0:
                expected = np.array([3.0, 6.0, 9.0, 12.0], dtype=np.float32)
            else:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


def test_if_else_with_subgraph(test, device):
    with wp.ScopedDevice(device):
        # test different conditions
        for cond in [0, 1]:
            array = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32)
            condition = wp.array([cond], dtype=wp.int32)

            # capture if-true branch graph
            with wp.ScopedCapture(force_module_load=False) as if_true_capture:
                launch_multiply_by_two(array)
            if_true_graph = if_true_capture.graph

            # capture if-false branch graph
            with wp.ScopedCapture(force_module_load=False) as if_false_capture:
                launch_multiply_by_three(array)
            if_false_graph = if_false_capture.graph

            wp.capture_if(
                condition,
                if_true_graph,
                if_false_graph,
            )

            if cond == 0:
                expected = np.array([3.0, 6.0, 9.0, 12.0], dtype=np.float32)
            else:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_else_capture(test, device):
    assert device.is_cuda

    with wp.ScopedDevice(device):
        array = wp.zeros(4, dtype=wp.float32)
        condition = wp.zeros(1, dtype=wp.int32)

        # preload module before graph capture
        wp.load_module(device=device)

        # capture graph
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_if(
                condition,
                on_false=launch_multiply_by_two,
                array=array,
            )

        # test different conditions
        for cond in [0, 1]:
            array.assign([1.0, 2.0, 3.0, 4.0])
            condition.assign([cond])

            wp.capture_launch(capture.graph)

            if cond == 0:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)
            else:
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


def test_else_capture_with_subgraph(test, device):
    if device.is_cuda and not wp.is_conditional_graph_supported():
        test.skipTest("Conditional graph nodes not supported")

    with wp.ScopedDevice(device):
        array = wp.zeros(4, dtype=wp.float32)
        condition = wp.zeros(1, dtype=wp.int32)

        # preload module before graph capture
        wp.load_module(device=device)

        # capture subgraph for multiply by two
        with wp.ScopedCapture(force_module_load=False) as multiply_capture:
            launch_multiply_by_two(array=array)
        multiply_graph = multiply_capture.graph

        # capture main graph
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_if(
                condition,
                on_false=multiply_graph,
                array=array,
            )

        # test different conditions
        for cond in [0, 1]:
            array.assign([1.0, 2.0, 3.0, 4.0])
            condition.assign([cond])

            wp.capture_launch(capture.graph)

            if cond == 0:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)
            else:
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


def test_else_nocapture(test, device):
    with wp.ScopedDevice(device):
        # test different conditions
        for cond in [0, 1]:
            array = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32)
            condition = wp.array([cond], dtype=wp.int32)

            wp.capture_if(
                condition,
                on_false=launch_multiply_by_two,
                array=array,
            )

            if cond == 0:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)
            else:
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


def test_else_with_subgraph(test, device):
    assert device.is_cuda

    with wp.ScopedDevice(device):
        # test different conditions
        for cond in [0, 1]:
            array = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32)
            condition = wp.array([cond], dtype=wp.int32)

            # capture else branch graph
            with wp.ScopedCapture(force_module_load=False) as else_capture:
                launch_multiply_by_two(array)
            else_graph = else_capture.graph

            wp.capture_if(
                condition,
                on_false=else_graph,
            )

            if cond == 0:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)
            else:
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_while_capture(test, device):
    assert device.is_cuda

    with wp.ScopedDevice(device):
        array = wp.zeros(4, dtype=wp.float32)
        condition = wp.zeros(1, dtype=wp.int32)

        # preload module before graph capture
        wp.load_module(device=device)

        # capture graph
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_while(
                condition,
                launch_multiply_by_two_until_limit,
                array=array,
                cond=condition,
                limit=1000,
            )

        # test different conditions
        for cond in [0, 1]:
            array.assign([1.0, 2.0, 3.0, 4.0])
            condition.assign([cond])

            wp.capture_launch(capture.graph)

            # Check the output matches expected values
            if cond == 0:
                # No iterations executed since condition was false
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            else:
                # Multiple iterations until limit reached
                expected = np.array([256.0, 512.0, 768.0, 1024.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


def test_while_capture_with_subgraph(test, device):
    if device.is_cuda and not wp.is_conditional_graph_supported():
        test.skipTest("Conditional graph nodes not supported")

    with wp.ScopedDevice(device):
        array = wp.zeros(4, dtype=wp.float32)
        condition = wp.zeros(1, dtype=wp.int32)

        # preload module before graph capture
        wp.load_module(device=device)

        # capture subgraph for body of while loop
        with wp.ScopedCapture(force_module_load=False) as body_capture:
            launch_multiply_by_two_until_limit(array=array, cond=condition, limit=1000)

        # capture main graph with while node
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_while(
                condition,
                body_capture.graph,
                array=array,
                cond=condition,
                limit=1000,
            )

        # test different conditions
        for cond in [0, 1]:
            array.assign([1.0, 2.0, 3.0, 4.0])
            condition.assign([cond])

            wp.capture_launch(capture.graph)

            # Check the output matches expected values
            if cond == 0:
                # No iterations executed since condition was false
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            else:
                # Multiple iterations until limit reached
                expected = np.array([256.0, 512.0, 768.0, 1024.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


def test_while_nocapture(test, device):
    with wp.ScopedDevice(device):
        # test different conditions
        for cond in [0, 1]:
            array = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32)
            condition = wp.array([cond], dtype=wp.int32)

            wp.capture_while(
                condition,
                launch_multiply_by_two_until_limit,
                array=array,
                cond=condition,
                limit=1000,
            )

            # Check the output matches expected values
            if cond == 0:
                # No iterations executed since condition was false
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            else:
                # Multiple iterations until limit reached
                expected = np.array([256.0, 512.0, 768.0, 1024.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


def test_while_with_subgraph(test, device):
    with wp.ScopedDevice(device):
        # test different conditions
        for cond in [0, 1]:
            array = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32)
            condition = wp.array([cond], dtype=wp.int32)

            # capture body graph
            with wp.ScopedCapture(force_module_load=False) as body_capture:
                launch_multiply_by_two_until_limit(array=array, cond=condition, limit=1000)
            body_graph = body_capture.graph

            wp.capture_while(
                condition,
                body_graph,
            )

            # Check the output matches expected values
            if cond == 0:
                # No iterations executed since condition was false
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            else:
                # Multiple iterations until limit reached
                expected = np.array([256.0, 512.0, 768.0, 1024.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_complex_capture(test, device):
    assert device.is_cuda

    with wp.ScopedDevice(device):
        # data array
        array = wp.zeros(4, dtype=wp.float32)

        # condition arrays
        condition1 = wp.zeros(1, dtype=wp.int32)
        condition2 = wp.zeros(1, dtype=wp.int32)
        while_condition = wp.zeros(1, dtype=wp.int32)

        limit = 1000

        # preload module before graph capture
        wp.load_module(device=device)

        # capture graph
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_while(
                while_condition,
                launch_multiply_by_two_until_limit,
                array=array,
                cond=while_condition,
                limit=limit,
            )

            launch_multiply_by_seven(array)

            wp.capture_if(
                condition1,
                launch_multiply_by_two_or_thirteen,  # nested if-else
                launch_multiply_by_three_or_eleven,  # nested if-else
                array=array,
                cond=condition2,
            )

            launch_multiply_by_five(array)

        # test different conditions
        for cond1 in [0, 1]:
            for cond2 in [0, 1]:
                for while_cond in [0, 1]:
                    # reset data
                    array.assign([1.0, 2.0, 3.0, 4.0])

                    # set conditions
                    condition1.assign([cond1])
                    condition2.assign([cond2])
                    while_condition.assign([while_cond])

                    # launch the graph
                    wp.capture_launch(capture.graph)

                    # calculate expected values based on conditions
                    base = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
                    cond = while_cond
                    while cond != 0:
                        base = 2 * base
                        # set cond to zero if any value exceeds limit
                        if np.any(base > limit):
                            cond = 0

                    # multiply by 7
                    base *= 7.0

                    # apply nested conditions
                    if cond1:
                        if cond2:
                            base *= 2.0  # multiply by 2
                        else:
                            base *= 13.0  # multiply by 13
                    else:
                        if cond2:
                            base *= 3.0  # multiply by 3
                        else:
                            base *= 11.0  # multiply by 11

                    # multiply by 5
                    base *= 5.0

                    if not np.array_equal(array.numpy(), base):
                        # print(f"Conditions: while_cond={while_cond}, cond1={cond1}, cond2={cond2}, limit={limit}")
                        np.testing.assert_array_equal(array.numpy(), base)


def test_complex_capture_with_subgraphs(test, device):
    if device.is_cuda and not wp.is_conditional_graph_supported():
        test.skipTest("Conditional graph nodes not supported")

    with wp.ScopedDevice(device):
        # data array
        array = wp.zeros(4, dtype=wp.float32)

        # condition arrays
        condition1 = wp.zeros(1, dtype=wp.int32)
        while_condition = wp.zeros(1, dtype=wp.int32)

        limit = 1000

        # preload module before graph capture
        wp.load_module(device=device)

        # capture subgraphs
        with wp.ScopedCapture(force_module_load=False) as while_capture:
            launch_multiply_by_two_until_limit(array, while_condition, limit)
        while_graph = while_capture.graph

        with wp.ScopedCapture(force_module_load=False) as if_true_capture:
            launch_multiply_by_two(array)
            launch_multiply_by_thirteen(array)
        if_true_graph = if_true_capture.graph

        with wp.ScopedCapture(force_module_load=False) as if_false_capture:
            launch_multiply_by_three(array)
            launch_multiply_by_eleven(array)
        if_false_graph = if_false_capture.graph

        # capture main graph
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_while(while_condition, while_graph)

            launch_multiply_by_seven(array)

            wp.capture_if(condition1, if_true_graph, if_false_graph)

            launch_multiply_by_five(array)

        # test different conditions
        for cond1 in [0, 1]:
            for while_cond in [0, 1]:
                # reset data
                array.assign([1.0, 2.0, 3.0, 4.0])

                # set conditions
                condition1.assign([cond1])
                while_condition.assign([while_cond])

                # launch the graph
                wp.capture_launch(capture.graph)

                # calculate expected values based on conditions
                base = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
                cond = while_cond
                while cond != 0:
                    base = 2 * base
                    # set cond to zero if any value exceeds limit
                    if np.any(base > limit):
                        cond = 0

                # multiply by 7
                base *= 7.0

                # apply nested conditions
                if cond1:
                    base *= 2.0  # multiply by 2
                    base *= 13.0  # multiply by 13
                else:
                    base *= 3.0  # multiply by 3
                    base *= 11.0  # multiply by 11

                # multiply by 5
                base *= 5.0

                if not np.array_equal(array.numpy(), base):
                    # print(f"Conditions: while_cond={while_cond}, cond1={cond1}, cond2={cond2}, limit={limit}")
                    np.testing.assert_array_equal(array.numpy(), base)


def test_complex_nocapture(test, device):
    with wp.ScopedDevice(device):
        limit = 1000

        # test different conditions
        for cond1 in [0, 1]:
            for cond2 in [0, 1]:
                for while_cond in [0, 1]:
                    # set data
                    array = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32)

                    # set conditions
                    condition1 = wp.array([cond1], dtype=wp.int32)
                    condition2 = wp.array([cond2], dtype=wp.int32)
                    while_condition = wp.array([while_cond], dtype=wp.int32)

                    wp.capture_while(
                        while_condition,
                        launch_multiply_by_two_until_limit,
                        array=array,
                        cond=while_condition,
                        limit=limit,
                    )

                    launch_multiply_by_seven(array)

                    wp.capture_if(
                        condition1,
                        launch_multiply_by_two_or_thirteen,  # nested if-else
                        launch_multiply_by_three_or_eleven,  # nested if-else
                        array=array,
                        cond=condition2,
                    )

                    launch_multiply_by_five(array)

                    # calculate expected values based on conditions
                    base = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
                    cond = while_cond
                    while cond != 0:
                        base = 2 * base
                        # set cond to zero if any value exceeds limit
                        if np.any(base > limit):
                            cond = 0

                    # multiply by 7
                    base *= 7.0

                    # apply nested conditions
                    if cond1:
                        if cond2:
                            base *= 2.0  # multiply by 2
                        else:
                            base *= 13.0  # multiply by 13
                    else:
                        if cond2:
                            base *= 3.0  # multiply by 3
                        else:
                            base *= 11.0  # multiply by 11

                    # multiply by 5
                    base *= 5.0

                    if not np.array_equal(array.numpy(), base):
                        # print(f"Conditions: while_cond={while_cond}, cond1={cond1}, cond2={cond2}, limit={limit}")
                        np.testing.assert_array_equal(array.numpy(), base)


def test_complex_with_subgraphs(test, device):
    with wp.ScopedDevice(device):
        limit = 1000

        # test different conditions
        for cond1 in [0, 1]:
            for while_cond in [0, 1]:
                # set data
                array = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32)

                # set conditions
                condition1 = wp.array([cond1], dtype=wp.int32)
                while_condition = wp.array([while_cond], dtype=wp.int32)

                # capture while loop body graph
                with wp.ScopedCapture(force_module_load=False) as while_body_capture:
                    launch_multiply_by_two_until_limit(array=array, cond=while_condition, limit=limit)
                while_body_graph = while_body_capture.graph

                # capture nested if-else true branch
                with wp.ScopedCapture(force_module_load=False) as if_true_capture:
                    launch_multiply_by_two(array=array)
                    launch_multiply_by_thirteen(array=array)
                if_true_graph = if_true_capture.graph

                # capture nested if-else false branch
                with wp.ScopedCapture(force_module_load=False) as if_false_capture:
                    launch_multiply_by_three(array=array)
                    launch_multiply_by_eleven(array=array)
                if_false_graph = if_false_capture.graph

                wp.capture_while(
                    while_condition,
                    while_body_graph,
                )

                launch_multiply_by_seven(array)

                wp.capture_if(
                    condition1,
                    if_true_graph,
                    if_false_graph,
                )

                launch_multiply_by_five(array)

                # calculate expected values based on conditions
                base = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
                cond = while_cond
                while cond != 0:
                    base = 2 * base
                    # set cond to zero if any value exceeds limit
                    if np.any(base > limit):
                        cond = 0

                # multiply by 7
                base *= 7.0

                # apply nested conditions
                if cond1:
                    base *= 2.0  # multiply by 2
                    base *= 13.0  # multiply by 13
                else:
                    base *= 3.0  # multiply by 3
                    base *= 11.0  # multiply by 11

                # multiply by 5
                base *= 5.0

                if not np.array_equal(array.numpy(), base):
                    # print(f"Conditions: while_cond={while_cond}, cond1={cond1}, cond2={cond2}, limit={limit}")
                    np.testing.assert_array_equal(array.numpy(), base)


def test_graph_debug_dot_print(test, device):
    """Test debug graph output in DOT format."""
    array = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        wp.launch(multiply_by_two_kernel, dim=array.size, inputs=[array], device=device)
        wp.launch(multiply_by_three_kernel, dim=array.size, inputs=[array], device=device)
        wp.launch(multiply_by_five_kernel, dim=array.size, inputs=[array], device=device)
        wp.launch(multiply_by_seven_kernel, dim=array.size, inputs=[array], device=device)

    with tempfile.TemporaryDirectory() as temp_dir:
        dot_path = os.path.join(temp_dir, "test_graph.dot")
        wp.capture_debug_dot_print(capture.graph, dot_path, verbose=True)
        with open(dot_path) as dot_file:
            dot = dot_file.read()

    test.assertTrue(dot.startswith("digraph"))
    test.assertRegex(dot, r"multiply_by_two_kernel_[0-9a-f]+_cuda_kernel_forward")
    test.assertRegex(dot, r"multiply_by_three_kernel_[0-9a-f]+_cuda_kernel_forward")
    test.assertRegex(dot, r"multiply_by_five_kernel_[0-9a-f]+_cuda_kernel_forward")
    test.assertRegex(dot, r"multiply_by_seven_kernel_[0-9a-f]+_cuda_kernel_forward")


# ================================================================================================================
# freeing parent-graph allocations during body capture
# ================================================================================================================


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_free_during_body_capture(test, device):
    """Test freeing a parent-graph allocation while a conditional body graph is being captured.

    Dropping the last reference to an array allocated in the parent graph while a
    conditional body graph is being captured must not add a free node to the body
    graph or latch a CUDA error. The allocation is retained for the lifetime of the
    graph instead.
    """
    with wp.ScopedDevice(device):
        # preload module before graph capture
        wp.load_module(device=device)

        for branch in ("on_true", "on_false", "while"):
            array = wp.zeros(4, dtype=wp.float32)
            condition = wp.zeros(1, dtype=wp.int32)
            holder = {}

            def if_body(holder=holder, array=array):
                launch_multiply_by_two(array)
                holder.pop("temp")  # drop the last reference during body capture

            def while_body(holder=holder, array=array, condition=condition):
                launch_multiply_by_two_until_limit(array, condition, 16.0)
                holder.pop("temp")  # drop the last reference during body capture

            stderr_capture = StdErrCapture()
            stderr_capture.begin()
            try:
                with wp.ScopedCapture(force_module_load=False) as capture:
                    # allocated in the parent graph, freed during body capture
                    holder["temp"] = wp.zeros(1024, dtype=wp.float32)
                    launch_multiply_by_one(holder["temp"])
                    if branch == "on_true":
                        wp.capture_if(condition, on_true=if_body)
                    elif branch == "on_false":
                        wp.capture_if(condition, on_false=if_body)
                    else:
                        wp.capture_while(condition, while_body=while_body)
            finally:
                output = stderr_capture.end()

            test.assertEqual(output, "", f"unexpected stderr output during capture ({branch}): {output}")

            # test different conditions
            for cond in [0, 1]:
                array.assign([1.0, 2.0, 3.0, 4.0])
                condition.assign([cond])

                wp.capture_launch(capture.graph)

                if branch == "on_true":
                    factor = 2.0 if cond else 1.0
                    expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32) * factor
                elif branch == "on_false":
                    factor = 1.0 if cond else 2.0
                    expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32) * factor
                else:
                    if cond:
                        # multiplied by two until an element exceeds the limit of 16
                        expected = np.array([8.0, 16.0, 24.0, 32.0], dtype=np.float32)
                    else:
                        expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

                np.testing.assert_array_equal(array.numpy(), expected)

            # a latched CUDA error would poison this non-contiguous clone
            src = wp.zeros((8, 8), dtype=wp.float32)
            clone = wp.clone(src[::2])
            wp.synchronize_device()
            test.assertEqual(clone.shape, (4, 8))


@wp.kernel
def write_value_kernel(values: wp.array[wp.int32], index: int, value: int):
    values[index] = value


@wp.kernel
def add_value_and_stop_kernel(
    values: wp.array[wp.int32], source: int, destination: int, amount: int, condition: wp.array[wp.int32]
):
    values[destination] = values[source] + amount
    condition[0] = 0


@wp.kernel
def count_down_kernel(counter: wp.array[wp.int32], condition: wp.array[wp.int32]):
    counter[0] = counter[0] - 1
    if counter[0] <= 0:
        condition[0] = 0


@wp.kernel
def add_value_kernel(values: wp.array[wp.int32], source: int, destination: int, amount: int):
    values[destination] = values[source] + amount


@wp.kernel
def sum_values_kernel(values: wp.array[wp.int32], first: int, last: int, destination: int):
    total = int(0)
    for i in range(first, last):
        total += values[i]
    values[destination] = total


def launch_add_value_and_stop(values, source, destination, amount, cond):
    wp.launch(add_value_and_stop_kernel, dim=1, inputs=[values, source, destination, amount, cond])


def launch_add_value(values, source, destination, amount):
    wp.launch(add_value_kernel, dim=1, inputs=[values, source, destination, amount])


def _assert_post_conditional_dependencies(test, graph):
    """Check that the write after the conditional depends only on it and that the final sum waits for both streams."""
    with tempfile.TemporaryDirectory() as temp_dir:
        dot_path = os.path.join(temp_dir, "graph.dot")
        wp.capture_debug_dot_print(graph, dot_path, verbose=False)
        with open(dot_path) as dot_file:
            dot = dot_file.read()

    # The first cluster is the top-level graph; the others are conditional bodies.
    top_level = dot.split("subgraph cluster_")[1]
    labels = {}
    for node, label in re.findall(r'"(\w+)"\[[^\]]*?label="(.*?)"\];', top_level, re.DOTALL):
        labels[node] = "conditional" if "CONDITIONAL" in label else label.split("\n")[1]
    dependencies = {node: [] for node in labels}
    for source, target in re.findall(r'"(\w+)" -> "(\w+)";', top_level):
        dependencies[target].append(source)

    def is_write(node):
        """Return whether ``node`` launches ``write_value_kernel``."""
        return labels[node].startswith("write_value_kernel")

    post_writes = []
    for node, sources in dependencies.items():
        if is_write(node) and any(labels[source] == "conditional" for source in sources):
            post_writes.append(node)
    test.assertEqual(len(post_writes), 1)
    test.assertEqual(len(dependencies[post_writes[0]]), 1)

    sum_nodes = [node for node in labels if labels[node].startswith("sum_values_kernel")]
    test.assertEqual(len(sum_nodes), 1)
    sum_sources = dependencies[sum_nodes[0]]
    test.assertEqual(len(sum_sources), 2)
    test.assertIn(post_writes[0], sum_sources)
    test.assertTrue(all(is_write(source) for source in sum_sources))

    # Stream B's write is the sum's other input, and nothing before the post-conditional write may depend on it.
    stream_b_write = sum_sources[0] if sum_sources[1] == post_writes[0] else sum_sources[1]
    ancestors = set()
    pending = list(dependencies[post_writes[0]])
    while pending:
        node = pending.pop()
        if node not in ancestors:
            ancestors.add(node)
            pending.extend(dependencies[node])
    test.assertNotIn(stream_b_write, ancestors)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_while_capture_with_unjoined_stream(test, device):
    """Capture a while loop while a forked stream still has unjoined work; ending the parent capture used to fail."""
    with wp.ScopedDevice(device):
        stream_a = wp.get_stream()
        stream_b = wp.Stream()

        values = wp.zeros(5, dtype=wp.int32)
        condition = wp.zeros(1, dtype=wp.int32)

        wp.load_module(device=device)

        with wp.ScopedCapture(force_module_load=False) as body_capture:
            launch_add_value_and_stop(values, 0, 2, 10, condition)

        for body_kind in ("callable", "graph"):
            with wp.ScopedCapture(stream=stream_a, force_module_load=False) as capture:
                with wp.ScopedStream(stream_a):
                    wp.launch(write_value_kernel, dim=1, inputs=[values, 0, 1])

                # stream B is joined only after the loop
                with wp.ScopedStream(stream_b):
                    wp.wait_stream(stream_a)
                    wp.launch(write_value_kernel, dim=1, inputs=[values, 1, 2])

                with wp.ScopedStream(stream_a):
                    if body_kind == "callable":
                        wp.capture_while(
                            condition,
                            launch_add_value_and_stop,
                            values=values,
                            source=0,
                            destination=2,
                            amount=10,
                            cond=condition,
                        )
                    else:
                        wp.capture_while(condition, body_capture.graph)
                    wp.launch(write_value_kernel, dim=1, inputs=[values, 3, 4])
                    wp.wait_stream(stream_b)
                    wp.launch(sum_values_kernel, dim=1, inputs=[values, 1, 4, 4])

            _assert_post_conditional_dependencies(test, capture.graph)

            for cond in [0, 1]:
                values.zero_()
                condition.assign([cond])
                wp.capture_launch(capture.graph, stream=stream_a)

                expected = np.array([1, 2, 11, 4, 17] if cond else [1, 2, 0, 4, 6], dtype=np.int32)
                np.testing.assert_array_equal(values.numpy(), expected, err_msg=f"{body_kind} body, condition {cond}")


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_while_capture_on_participant_stream(test, device):
    """Capture while loops on the origin stream and on a forked stream; the forked stream's loop used to run eagerly."""
    with wp.ScopedDevice(device):
        stream_a = wp.get_stream()
        stream_b = wp.Stream()

        values = wp.zeros(5, dtype=wp.int32)
        condition_a = wp.zeros(1, dtype=wp.int32)
        condition_b = wp.zeros(1, dtype=wp.int32)

        wp.load_module(device=device)

        with wp.ScopedCapture(stream=stream_a, force_module_load=False) as capture:
            with wp.ScopedStream(stream_a):
                wp.launch(write_value_kernel, dim=1, inputs=[values, 0, 1])

            with wp.ScopedStream(stream_b):
                wp.wait_stream(stream_a)
                wp.launch(write_value_kernel, dim=1, inputs=[values, 1, 2])

            with wp.ScopedStream(stream_a):
                wp.capture_while(
                    condition_a,
                    launch_add_value_and_stop,
                    values=values,
                    source=0,
                    destination=2,
                    amount=10,
                    cond=condition_a,
                )

            with wp.ScopedStream(stream_b):
                wp.capture_while(
                    condition_b,
                    launch_add_value_and_stop,
                    values=values,
                    source=1,
                    destination=3,
                    amount=20,
                    cond=condition_b,
                )
                wp.wait_stream(stream_a)
                wp.launch(sum_values_kernel, dim=1, inputs=[values, 2, 4, 4])

        values.zero_()
        condition_a.assign([1])
        condition_b.assign([1])
        wp.capture_launch(capture.graph, stream=stream_a)

        np.testing.assert_array_equal(values.numpy(), np.array([1, 2, 11, 22, 33], dtype=np.int32))


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_while_body_uses_outer_stream(test, device):
    """Fork and join a stream inside a while body through the outer stream object while another stream is unjoined."""
    with wp.ScopedDevice(device):
        stream_a = wp.get_stream()
        stream_b = wp.Stream()
        stream_c = wp.Stream()

        values = wp.zeros(5, dtype=wp.int32)
        condition = wp.zeros(1, dtype=wp.int32)

        def fork_and_join_in_body():
            stream_c.wait_stream(stream_a)
            wp.launch(add_value_kernel, dim=1, inputs=[values, 0, 2, 10], stream=stream_c)
            stream_a.wait_stream(stream_c)
            wp.launch(add_value_and_stop_kernel, dim=1, inputs=[values, 2, 3, 20, condition], stream=stream_a)

        wp.load_module(device=device)

        with wp.ScopedCapture(stream=stream_a, force_module_load=False) as capture:
            wp.launch(write_value_kernel, dim=1, inputs=[values, 0, 1], stream=stream_a)

            stream_b.wait_stream(stream_a)
            wp.launch(write_value_kernel, dim=1, inputs=[values, 1, 2], stream=stream_b)

            wp.capture_while(condition, fork_and_join_in_body, stream=stream_a)

            stream_a.wait_stream(stream_b)
            wp.launch(sum_values_kernel, dim=1, inputs=[values, 0, 4, 4], stream=stream_a)

        values.zero_()
        condition.assign([1])
        wp.capture_launch(capture.graph, stream=stream_a)

        np.testing.assert_array_equal(values.numpy(), np.array([1, 2, 11, 31, 45], dtype=np.int32))


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_if_else_capture_with_unjoined_stream(test, device):
    """Capture an if/else while a forked stream still has unjoined work; ending the parent capture used to fail."""
    with wp.ScopedDevice(device):
        stream_a = wp.get_stream()
        stream_b = wp.Stream()

        values = wp.zeros(5, dtype=wp.int32)
        condition = wp.zeros(1, dtype=wp.int32)

        wp.load_module(device=device)

        with wp.ScopedCapture(stream=stream_a, force_module_load=False) as capture:
            with wp.ScopedStream(stream_a):
                wp.launch(write_value_kernel, dim=1, inputs=[values, 0, 1])

            with wp.ScopedStream(stream_b):
                wp.wait_stream(stream_a)
                wp.launch(write_value_kernel, dim=1, inputs=[values, 1, 2])

            with wp.ScopedStream(stream_a):
                wp.capture_if(
                    condition,
                    on_true=lambda: launch_add_value(values, 0, 2, 10),
                    on_false=lambda: launch_add_value(values, 0, 2, 100),
                )
                wp.launch(write_value_kernel, dim=1, inputs=[values, 3, 4])
                wp.wait_stream(stream_b)
                wp.launch(sum_values_kernel, dim=1, inputs=[values, 1, 4, 4])

        _assert_post_conditional_dependencies(test, capture.graph)

        for cond in [0, 1]:
            values.zero_()
            condition.assign([cond])
            wp.capture_launch(capture.graph, stream=stream_a)

            expected = np.array([1, 2, 11, 4, 17] if cond else [1, 2, 101, 4, 107], dtype=np.int32)
            np.testing.assert_array_equal(values.numpy(), expected, err_msg=f"condition {cond}")


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_while_body_pauses_capture(test, device):
    """Pause capture inside a while body to upload host data, as warp.fem does; the upload used to fail with error 900."""
    from warp._src.context import capture_pause, capture_resume, runtime  # noqa: PLC0415

    with wp.ScopedDevice(device):
        values = wp.zeros(4, dtype=wp.int32)
        condition = wp.zeros(1, dtype=wp.int32)
        uploads = []

        def body_with_pause():
            paused_graph = capture_pause()
            uploads.append(wp.array(np.arange(4, dtype=np.int32) * 10))
            capture_resume(paused_graph)
            wp.copy(values, uploads[-1])
            launch_add_value_and_stop(values, 1, 2, 5, condition)

        wp.load_module(device=device)

        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_while(condition, body_with_pause)
            # the parent capture must still be registered so later launches retain their modules
            parent_graph = device.captures[wp.get_stream()]
            test.assertIs(runtime.captures.get(parent_graph.capture_id), parent_graph)
            launch_add_value(values, 2, 3, 1)

        test.assertEqual(len(runtime.captures), 0)
        for cond in (0, 1):
            values.zero_()
            condition.assign([cond])
            wp.capture_launch(capture.graph)
            expected = [0, 10, 15, 16] if cond else [0, 0, 0, 1]
            np.testing.assert_array_equal(
                values.numpy(), np.array(expected, dtype=np.int32), err_msg=f"condition {cond}"
            )


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_while_body_error_after_pause(test, device):
    """A body that raises while its capture is paused reports its own error and leaves later captures working."""
    from warp._src.context import capture_pause  # noqa: PLC0415

    with wp.ScopedDevice(device):
        values = wp.zeros(4, dtype=wp.int32)
        condition = wp.zeros(1, dtype=wp.int32)

        def body_raising_while_paused():
            capture_pause()
            raise ValueError("body failed while paused")

        wp.load_module(device=device)

        with test.assertRaisesRegex(ValueError, "body failed while paused"):
            with suppress_native_error_output():
                with wp.ScopedCapture(force_module_load=False):
                    wp.capture_while(condition, body_raising_while_paused)
        test.assertFalse(device.is_capturing)

        # allocations outside a capture and a new capture with a loop still work
        scratch = wp.zeros(4, dtype=wp.int32)
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_while(
                condition, launch_add_value_and_stop, values=values, source=0, destination=1, amount=3, cond=condition
            )
        condition.assign([1])
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(values.numpy(), np.array([0, 3, 0, 0], dtype=np.int32))
        test.assertEqual(scratch.numpy().sum(), 0)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_while_sorts_on_parallel_streams(test, device):
    """Sort in two while loops that run in parallel; their bodies used to share one sort scratch buffer."""
    rng = np.random.default_rng(42)
    count = 1 << 18

    with wp.ScopedDevice(device):
        stream_a = wp.get_stream()
        stream_b = wp.Stream()
        keys_np = [rng.integers(0, 1 << 30, count, dtype=np.int32) for _ in range(2)]
        sources = [wp.array(np.concatenate([keys, keys]), dtype=wp.int32) for keys in keys_np]
        keys = [wp.empty(2 * count, dtype=wp.int32) for _ in range(2)]
        values = [wp.empty(2 * count, dtype=wp.int32) for _ in range(2)]
        conditions = [wp.zeros(1, dtype=wp.int32) for _ in range(2)]

        def sort_and_stop(index):
            wp.utils.radix_sort_pairs(keys[index], values[index], count)
            wp.launch(add_value_and_stop_kernel, dim=1, inputs=[values[index], 0, 0, 0, conditions[index]])

        wp.load_module(device=device)

        with wp.ScopedCapture(stream=stream_a, force_module_load=False) as capture:
            stream_b.wait_stream(stream_a)
            wp.capture_while(conditions[0], sort_and_stop, stream=stream_a, index=0)
            with wp.ScopedStream(stream_b, sync_enter=False):
                wp.capture_while(conditions[1], sort_and_stop, stream=stream_b, index=1)
            stream_a.wait_stream(stream_b)

        for _ in range(5):
            for index in range(2):
                wp.copy(keys[index], sources[index])
                conditions[index].assign([1])
            wp.capture_launch(capture.graph, stream=stream_a)
            wp.synchronize_device(device)
            for index in range(2):
                np.testing.assert_array_equal(keys[index].numpy()[:count], np.sort(keys_np[index]))


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_while_sorts_on_shared_helper_stream(test, device):
    """Sort on one helper stream from two while loops that run in parallel; their sorts used to share a scratch buffer."""
    rng = np.random.default_rng(7)
    count = 1 << 18

    with wp.ScopedDevice(device):
        stream_a = wp.get_stream()
        stream_b = wp.Stream()
        helper_stream = wp.Stream()
        keys_np = [rng.integers(0, 1 << 30, count, dtype=np.int32) for _ in range(2)]
        sources = [wp.array(np.concatenate([keys, keys]), dtype=wp.int32) for keys in keys_np]
        keys = [wp.empty(2 * count, dtype=wp.int32) for _ in range(2)]
        values = [wp.empty(2 * count, dtype=wp.int32) for _ in range(2)]
        conditions = [wp.zeros(1, dtype=wp.int32) for _ in range(2)]
        counters = [wp.zeros(1, dtype=wp.int32) for _ in range(2)]

        def sort_on_helper_and_count_down(index):
            body_stream = wp.get_stream()
            helper_stream.wait_stream(body_stream)
            with wp.ScopedStream(helper_stream, sync_enter=False):
                wp.copy(keys[index], sources[index])
                wp.utils.radix_sort_pairs(keys[index], values[index], count)
            body_stream.wait_stream(helper_stream)
            wp.launch(count_down_kernel, dim=1, inputs=[counters[index], conditions[index]])

        wp.load_module(device=device)

        with wp.ScopedCapture(stream=stream_a, force_module_load=False) as capture:
            stream_b.wait_stream(stream_a)
            wp.capture_while(conditions[0], sort_on_helper_and_count_down, stream=stream_a, index=0)
            wp.capture_while(conditions[1], sort_on_helper_and_count_down, stream=stream_b, index=1)
            stream_a.wait_stream(stream_b)

        # Several iterations per loop make the two loops' sorts overlap in time.
        for _ in range(5):
            for index in range(2):
                conditions[index].assign([1])
                counters[index].assign([4])
            wp.capture_launch(capture.graph, stream=stream_a)
            wp.synchronize_device(device)
            for index in range(2):
                np.testing.assert_array_equal(keys[index].numpy()[:count], np.sort(keys_np[index]))


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_nested_while_sorts_on_shared_helper_stream(test, device):
    """Nested while loops that sort on one helper stream inside two parallel loops get separate scratch; they used to share one."""
    count = 1 << 20

    with wp.ScopedDevice(device):
        if not wp.is_mempool_enabled(device):
            test.skipTest("Memory pool not enabled")
        stream_a = wp.get_stream()
        stream_b = wp.Stream()
        helper_stream = wp.Stream()
        keys = [wp.zeros(2 * count, dtype=wp.int32) for _ in range(2)]
        values = [wp.zeros(2 * count, dtype=wp.int32) for _ in range(2)]
        conditions = [wp.zeros(1, dtype=wp.int32) for _ in range(2)]

        def sort_and_stop(index):
            wp.utils.radix_sort_pairs(keys[index], values[index], count)
            wp.launch(add_value_and_stop_kernel, dim=1, inputs=[values[index], 0, 0, 0, conditions[index]])

        def loop_on_helper_and_stop(index):
            body_stream = wp.get_stream()
            helper_stream.wait_stream(body_stream)
            with wp.ScopedStream(helper_stream, sync_enter=False):
                wp.capture_while(conditions[index], sort_and_stop, index=index)
            body_stream.wait_stream(helper_stream)
            wp.launch(add_value_and_stop_kernel, dim=1, inputs=[values[index], 0, 0, 0, conditions[index]])

        wp.load_module(device=device)

        def capture_memory(loop_count):
            """Return the pool memory held by a graph with ``loop_count`` parallel outer loops."""
            wp.synchronize_device(device)
            before = wp.get_mempool_used_mem_current(device)
            with wp.ScopedCapture(stream=stream_a, force_module_load=False) as capture:
                stream_b.wait_stream(stream_a)
                wp.capture_while(conditions[0], loop_on_helper_and_stop, stream=stream_a, index=0)
                if loop_count == 2:
                    wp.capture_while(conditions[1], loop_on_helper_and_stop, stream=stream_b, index=1)
                stream_a.wait_stream(stream_b)
            wp.synchronize_device(device)
            used = wp.get_mempool_used_mem_current(device) - before
            del capture
            return used

        # The graphs are never launched: sorts that share scratch while running in parallel can hang.
        one_loop = capture_memory(1)
        test.assertGreater(one_loop, 0)
        two_loops = capture_memory(2)
        test.assertGreater(two_loops, 1.5 * one_loop)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_if_body_on_joined_stream_uses_it_as_current(test, device):
    """A capture_if body on a joined stream sends current-stream launches into the body; they used to run unconditionally."""
    with wp.ScopedDevice(device):
        stream_a = wp.get_stream()
        stream_b = wp.Stream()
        condition = wp.zeros(1, dtype=wp.int32)
        values = wp.zeros(2, dtype=wp.int32)

        def write_on_current_stream():
            wp.launch(write_value_kernel, dim=1, inputs=[values, 0, 7])

        wp.load_module(device=device)

        with wp.ScopedCapture(stream=stream_a, force_module_load=False) as capture:
            stream_b.wait_stream(stream_a)
            wp.capture_if(condition, on_true=write_on_current_stream, stream=stream_b)
            test.assertIs(wp.get_stream(), stream_a)
            stream_a.wait_stream(stream_b)

        wp.capture_launch(capture.graph, stream=stream_a)
        np.testing.assert_array_equal(values.numpy(), np.array([0, 0], dtype=np.int32))
        condition.assign([1])
        wp.capture_launch(capture.graph, stream=stream_a)
        np.testing.assert_array_equal(values.numpy(), np.array([7, 0], dtype=np.int32))


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_while_body_keeps_stream_priority(test, device):
    """A while body issued on a high-priority stream is captured at that priority, not the default one."""
    with wp.ScopedDevice(device):
        high_priority_stream = wp.Stream(priority=-1)
        if high_priority_stream.priority == 0:
            test.skipTest("Stream priorities not supported")
        condition = wp.zeros(1, dtype=wp.int32)
        values = wp.zeros(4, dtype=wp.int32)
        body_priorities = []

        def record_priority():
            body_priorities.append(wp.get_stream().priority)
            launch_add_value_and_stop(values, 0, 1, 1, condition)

        wp.load_module(device=device)

        with wp.ScopedStream(high_priority_stream):
            with wp.ScopedCapture(force_module_load=False):
                wp.capture_while(condition, record_priority)

        test.assertEqual(body_priorities, [high_priority_stream.priority])


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_while_body_changes_current_stream(test, device):
    """A stream made current inside a while body stays current natively too; cleanup used to reset only the native stream."""
    from warp._src.context import runtime  # noqa: PLC0415

    with wp.ScopedDevice(device):
        stream_a = wp.get_stream()
        other_stream = wp.Stream()
        condition = wp.zeros(1, dtype=wp.int32)
        values = wp.zeros(4, dtype=wp.int32)

        def switch_stream_in_body():
            launch_add_value_and_stop(values, 0, 1, 1, condition)
            wp.set_stream(other_stream, sync=False)

        wp.load_module(device=device)

        try:
            with wp.ScopedCapture(stream=stream_a, force_module_load=False):
                wp.capture_while(condition, switch_stream_in_body, stream=stream_a)
                test.assertIs(wp.get_stream(), other_stream)
                test.assertEqual(runtime.core.wp_cuda_context_get_stream(device.context), other_stream.cuda_stream)
                wp.set_stream(stream_a, sync=False)
        finally:
            wp.set_stream(stream_a, sync=False)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_while_body_rejects_enclosing_stream_with_apic(test, device):
    """With apic=True, a body that launches on a stream of the enclosing capture raises; the launch used to be left out of the recording."""
    with wp.ScopedDevice(device):
        stream_a = wp.get_stream()
        stream_b = wp.Stream()
        condition = wp.zeros(1, dtype=wp.int32)
        values = wp.zeros(4, dtype=wp.int32)

        def launch_on_enclosing_stream():
            wp.launch(write_value_kernel, dim=1, inputs=[values, 0, 1], stream=stream_a)

        wp.load_module(device=device)

        with test.assertRaisesRegex(RuntimeError, "enclosing capture"):
            with suppress_native_error_output():
                with wp.ScopedCapture(stream=stream_a, apic=True, force_module_load=False):
                    stream_b.wait_stream(stream_a)
                    wp.capture_while(condition, launch_on_enclosing_stream, stream=stream_b)
                    stream_a.wait_stream(stream_b)
        test.assertFalse(device.is_capturing)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_while_paused_body_rejects_enclosing_stream_with_apic(test, device):
    """With apic=True, a paused body that launches on a stream of the enclosing capture raises; the launch used to go unrecorded."""
    from warp._src.context import capture_pause, capture_resume  # noqa: PLC0415

    with wp.ScopedDevice(device):
        stream_a = wp.get_stream()
        stream_b = wp.Stream()
        condition = wp.zeros(1, dtype=wp.int32)
        values = wp.zeros(4, dtype=wp.int32)

        def launch_on_enclosing_stream_while_paused():
            graph = capture_pause()
            wp.launch(write_value_kernel, dim=1, inputs=[values, 0, 1], stream=stream_a)
            capture_resume(graph)

        wp.load_module(device=device)

        with test.assertRaisesRegex(RuntimeError, "enclosing capture"):
            with suppress_native_error_output():
                with wp.ScopedCapture(stream=stream_a, apic=True, force_module_load=False):
                    stream_b.wait_stream(stream_a)
                    wp.capture_while(condition, launch_on_enclosing_stream_while_paused, stream=stream_b)
                    stream_a.wait_stream(stream_b)
        test.assertFalse(device.is_capturing)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_while_body_copy_rejects_enclosing_stream_with_apic(test, device):
    """With apic=True, a body that copies on a stream of the enclosing capture raises; the copy used to go unrecorded."""
    with wp.ScopedDevice(device):
        stream_a = wp.get_stream()
        stream_b = wp.Stream()
        condition = wp.zeros(1, dtype=wp.int32)
        source = wp.ones(4, dtype=wp.int32)
        destination = wp.zeros(4, dtype=wp.int32)

        def copy_on_enclosing_stream():
            wp.copy(destination, source, stream=stream_a)

        wp.load_module(device=device)

        with test.assertRaisesRegex(RuntimeError, "enclosing capture"):
            with suppress_native_error_output():
                with wp.ScopedCapture(stream=stream_a, apic=True, force_module_load=False):
                    stream_b.wait_stream(stream_a)
                    wp.capture_while(condition, copy_on_enclosing_stream, stream=stream_b)
                    stream_a.wait_stream(stream_b)
        test.assertFalse(device.is_capturing)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_while_paused_body_synchronizes_its_stream(test, device):
    """A body can synchronize its own stream while its capture is paused; this used to raise because the outer capture stayed open."""
    from warp._src.context import capture_pause, capture_resume  # noqa: PLC0415

    with wp.ScopedDevice(device):
        stream_a = wp.get_stream()
        stream_b = wp.Stream()
        condition = wp.zeros(1, dtype=wp.int32)
        values = wp.zeros(4, dtype=wp.int32)

        def synchronize_while_paused():
            graph = capture_pause()
            wp.synchronize_stream(wp.get_stream())
            capture_resume(graph)
            launch_add_value_and_stop(values, 0, 1, 5, condition)

        wp.load_module(device=device)

        with wp.ScopedCapture(stream=stream_a, force_module_load=False) as capture:
            stream_b.wait_stream(stream_a)
            wp.capture_while(condition, synchronize_while_paused, stream=stream_b)
            stream_a.wait_stream(stream_b)

        condition.assign([1])
        wp.capture_launch(capture.graph, stream=stream_a)
        np.testing.assert_array_equal(values.numpy(), np.array([0, 5, 0, 0], dtype=np.int32))


class _BodyInterrupt(BaseException):
    """Stands in for KeyboardInterrupt in a conditional body."""


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_while_body_interrupt_rolls_back_apic_branch(test, device):
    """An interrupt in a while body leaves the body's launches out of the APIC recording; they used to stay in the outer recording."""
    with wp.ScopedDevice(device):
        condition = wp.zeros(1, dtype=wp.int32)
        values = wp.zeros(4, dtype=wp.int32)

        def launch_then_interrupt():
            wp.launch(write_value_kernel, dim=1, inputs=[values, 1, 2])
            raise _BodyInterrupt()

        wp.load_module(device=device)

        with wp.ScopedCapture(apic=True, force_module_load=False) as baseline:
            wp.launch(write_value_kernel, dim=1, inputs=[values, 0, 1])

        with wp.ScopedCapture(apic=True, force_module_load=False) as capture:
            wp.launch(write_value_kernel, dim=1, inputs=[values, 0, 1])
            with test.assertRaises(_BodyInterrupt):
                wp.capture_while(condition, launch_then_interrupt)

        test.assertEqual(capture.graph._apic_capture.operation_count, baseline.graph._apic_capture.operation_count)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_while_body_error_while_paused_keeps_apic_recording(test, device):
    """With apic=True, work after a body that failed while paused is still recorded; recording used to stay off."""
    from warp._src.context import capture_pause  # noqa: PLC0415

    with wp.ScopedDevice(device):
        condition = wp.zeros(1, dtype=wp.int32)
        values = wp.zeros(4, dtype=wp.int32)

        def fail_while_paused():
            capture_pause()
            raise ValueError("body failed while paused")

        wp.load_module(device=device)

        with wp.ScopedCapture(apic=True, force_module_load=False) as baseline:
            wp.launch(write_value_kernel, dim=1, inputs=[values, 0, 1])
            wp.launch(write_value_kernel, dim=1, inputs=[values, 1, 2])

        with suppress_native_error_output():
            with wp.ScopedCapture(apic=True, force_module_load=False) as capture:
                wp.launch(write_value_kernel, dim=1, inputs=[values, 0, 1])
                with test.assertRaisesRegex(ValueError, "body failed while paused"):
                    wp.capture_while(condition, fail_while_paused)
                wp.launch(write_value_kernel, dim=1, inputs=[values, 1, 2])

        test.assertEqual(capture.graph._apic_capture.operation_count, baseline.graph._apic_capture.operation_count)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_while_body_fill_rejects_enclosing_stream_with_apic(test, device):
    """With apic=True, a body that zeroes an array on a stream of the enclosing capture raises; the memset used to go unrecorded."""
    with wp.ScopedDevice(device):
        stream_a = wp.get_stream()
        stream_b = wp.Stream()
        condition = wp.zeros(1, dtype=wp.int32)
        values = wp.ones(4, dtype=wp.int32)

        def zero_on_enclosing_stream():
            with wp.ScopedStream(stream_a, sync_enter=False):
                values.zero_()

        wp.load_module(device=device)

        with test.assertRaisesRegex(RuntimeError, "enclosing capture"):
            with suppress_native_error_output():
                with wp.ScopedCapture(stream=stream_a, apic=True, force_module_load=False):
                    stream_b.wait_stream(stream_a)
                    wp.capture_while(condition, zero_on_enclosing_stream, stream=stream_b)
                    stream_a.wait_stream(stream_b)
        test.assertFalse(device.is_capturing)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_nested_while_on_body_stream_with_enclosing_current_apic(test, device):
    """With apic=True, a nested loop on the body stream works while an enclosing stream is current; it used to raise."""
    with wp.ScopedDevice(device):
        stream_a = wp.get_stream()
        stream_b = wp.Stream()
        outer_condition = wp.zeros(1, dtype=wp.int32)
        inner_condition = wp.zeros(1, dtype=wp.int32)
        values = wp.zeros(4, dtype=wp.int32)

        def nested_loop_with_enclosing_current():
            body_stream = wp.get_stream()
            with wp.ScopedStream(stream_a, sync_enter=False):
                wp.capture_while(
                    inner_condition,
                    launch_add_value_and_stop,
                    stream=body_stream,
                    values=values,
                    source=0,
                    destination=1,
                    amount=3,
                    cond=inner_condition,
                )
            launch_add_value_and_stop(values, 1, 2, 4, outer_condition)

        wp.load_module(device=device)

        with wp.ScopedCapture(stream=stream_a, apic=True, force_module_load=False) as capture:
            stream_b.wait_stream(stream_a)
            wp.capture_while(outer_condition, nested_loop_with_enclosing_current, stream=stream_b)
            stream_a.wait_stream(stream_b)

        outer_condition.assign([1])
        inner_condition.assign([1])
        wp.capture_launch(capture.graph, stream=stream_a)
        np.testing.assert_array_equal(values.numpy(), np.array([0, 3, 7, 0], dtype=np.int32))


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_sequential_while_sorts_share_scratch(test, device):
    """Sorts in while loops that run one after another share one scratch buffer instead of keeping one per loop."""
    count = 1 << 20

    with wp.ScopedDevice(device):
        if not wp.is_mempool_enabled(device):
            test.skipTest("Memory pool not enabled")
        keys = wp.zeros(2 * count, dtype=wp.int32)
        values = wp.zeros(2 * count, dtype=wp.int32)
        condition = wp.zeros(1, dtype=wp.int32)

        def sort_and_stop():
            wp.utils.radix_sort_pairs(keys, values, count)
            wp.launch(add_value_and_stop_kernel, dim=1, inputs=[values, 0, 0, 0, condition])

        wp.load_module(device=device)

        def capture_memory(loop_count):
            """Return the pool memory held by a graph with ``loop_count`` sorting while loops."""
            wp.synchronize_device(device)
            before = wp.get_mempool_used_mem_current(device)
            with wp.ScopedCapture(force_module_load=False) as capture:
                for _ in range(loop_count):
                    wp.capture_while(condition, sort_and_stop)
            wp.synchronize_device(device)
            used = wp.get_mempool_used_mem_current(device) - before
            del capture
            return used

        one_loop = capture_memory(1)
        test.assertGreater(one_loop, 0)
        six_loops = capture_memory(6)
        test.assertLess(six_loops, 2 * one_loop)


# ================================================================================================================
# test exceptions
# ================================================================================================================


# Separately captured child graphs still cannot contain allocation nodes.
def body_with_alloc():
    wp.zeros(10)


def _assert_mempool_reclaimed(test, device, baseline):
    # CUDA synchronization cannot wait for user-object destructors. Drain callbacks
    # as they arrive, as in test_capture_release._drain_graph_destroy_callbacks.
    deadline = time.monotonic() + 10.0
    while True:
        wp.synchronize_device(device)
        used = wp.get_mempool_used_mem_current(device)
        if used <= baseline:
            return
        if time.monotonic() >= deadline:
            test.assertLessEqual(used, baseline, "Graph-owned backing was not reclaimed")
        time.sleep(0.01)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_body_allocation_lifetime(test, device: DeviceLike):
    """Callable bodies own persistent backing across replay and either destruction order."""
    with wp.ScopedDevice(device):
        wp.load_module(device=device)
        for branch in ("on_true", "on_false", "while"):
            for release_array_first in (False, True):
                with test.subTest(branch=branch, release_array_first=release_array_first):
                    condition = wp.zeros(1, dtype=wp.int32)
                    result = wp.zeros(4, dtype=wp.float32)
                    holder = {}
                    wp.synchronize_device()
                    baseline = wp.get_mempool_used_mem_current(device)

                    def body(result=result, holder=holder, condition=condition):
                        temporary = wp.empty_like(result)
                        temporary.fill_(2.0)
                        launch_multiply_by_two(temporary)
                        wp.copy(result, temporary)
                        holder["temporary"] = temporary
                        condition.zero_()

                    with wp.ScopedCapture(force_module_load=False) as capture:
                        if branch == "on_true":
                            wp.capture_if(condition, on_true=body)
                        elif branch == "on_false":
                            wp.capture_if(condition, on_false=body)
                        else:
                            wp.capture_while(condition, while_body=body)
                        if release_array_first:
                            # Drop the array after resuming the parent capture: no free
                            # node may be recorded for the body's persistent backing.
                            holder.clear()
                    for cond in (0, 1, 0, 1):
                        result.fill_(1.0)
                        condition.assign([cond])
                        wp.capture_launch(capture.graph)
                        executed = not cond if branch == "on_false" else bool(cond)
                        np.testing.assert_array_equal(result.numpy(), np.full(4, 4.0 if executed else 1.0))

                    # If the array outlives its graph, its backing must remain usable.
                    del capture
                    wp.synchronize_device()
                    if not release_array_first:
                        holder["temporary"].fill_(3.0)
                        np.testing.assert_array_equal(holder["temporary"].numpy(), np.full(4, 3.0))
                        holder.clear()
                    _assert_mempool_reclaimed(test, device, baseline)
                    del body  # Drop default-argument references before the next baseline.


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_failed_body_allocation_lifetime(test, device: DeviceLike):
    """Callback aborts and failed capture ends preserve live scratch without leaking dropped scratch."""
    with wp.ScopedDevice(device):
        wp.load_module(device=device)
        condition = wp.ones(1, dtype=wp.int32)
        result = wp.zeros(4, dtype=wp.float32)
        inline_type = wp.types.vector(length=992, dtype=wp.float32)
        large_type = wp.types.vector(length=1000, dtype=wp.float32)
        inline_result = wp.empty(2, dtype=inline_type)
        large_result = wp.empty(2, dtype=large_type)
        # The inline limit works in a callback; larger values still work in the parent graph.
        with wp.ScopedCapture(force_module_load=False) as fill_capture:
            large_result.fill_(large_type(7.0))
            wp.capture_if(condition, on_true=lambda: inline_result.fill_(inline_type(3.0)))
        wp.capture_launch(fill_capture.graph)
        np.testing.assert_array_equal(large_result.numpy(), np.full((2, 1000), 7.0, dtype=np.float32))
        np.testing.assert_array_equal(inline_result.numpy(), np.full((2, 992), 3.0, dtype=np.float32))
        # Keep fill_capture alive so its deferred release cannot affect the baselines.
        for failure in ("callback", "capture_end", "large_fill"):
            for retain_array in (False, True):
                with test.subTest(failure=failure, retain_array=retain_array):
                    wp.synchronize_device()
                    baseline = wp.get_mempool_used_mem_current(device)
                    holder = {}

                    def body(retain_array=retain_array, holder=holder, failure=failure):
                        temporary = wp.empty_like(result)
                        temporary.fill_(2.0)
                        if retain_array:
                            holder["temporary"] = temporary
                        if failure == "callback":
                            raise ValueError("rejected callback")
                        if failure == "large_fill":
                            large_result.fill_(large_type(7.0))

                    error = ValueError if failure == "callback" else RuntimeError
                    message = {
                        "callback": "rejected callback",
                        "capture_end": "CUDA graph capture failed",
                        "large_fill": "pageable host memory",
                    }[failure]
                    stderr = StdErrCapture()
                    stderr.begin()
                    try:
                        with test.assertRaisesRegex(error, message):
                            with wp.ScopedCapture(
                                force_module_load=False, capture_mode=wp.CaptureMode.THREAD_LOCAL
                            ) as capture:
                                # Expected native stderr can reach CheckOutput's stdout capture on Windows.
                                with suppress_native_error_output() if failure == "large_fill" else nullcontext():
                                    wp.capture_if(condition, on_true=body)
                                if failure == "capture_end":
                                    # Invalidate only the parent; keep its conditional body valid during teardown.
                                    with suppress_native_error_output():
                                        test.assertFalse(
                                            wp._src.context.runtime.core.wp_cuda_context_synchronize(device.context)
                                        )
                    finally:
                        diagnostics = stderr.end()
                    test.assertNotIn("invalid argument", diagnostics)
                    test.assertFalse(device.is_capturing)
                    # A callback exception may finalize a partial graph. Never replay an aborted capture.
                    del capture
                    if retain_array:
                        holder["temporary"].fill_(3.0)
                        np.testing.assert_array_equal(holder["temporary"].numpy(), np.full(4, 3.0))
                        holder.clear()
                    _assert_mempool_reclaimed(test, device, baseline)
                    with wp.ScopedCapture(force_module_load=False) as recovery:
                        result.fill_(5.0)
                    wp.capture_launch(recovery.graph)
                    np.testing.assert_array_equal(result.numpy(), np.full(4, 5.0))


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_scratch_allocation_failure_aborts_capture(test, device):
    """Failed CUDA scratch allocations cannot publish a conditional graph."""
    _require_limited_native_pool(test, device)
    if run_test_in_subprocess(test, timeout=120):
        return

    with wp.ScopedDevice(device), wp.ScopedMempool(device, enable=True):
        condition = wp.ones(1, dtype=wp.int32)
        values = wp.array([1, 1, 2, 2], dtype=wp.int32)
        run_values = wp.empty_like(values)
        run_lengths = wp.empty_like(values)
        run_count = wp.full(1, -123, dtype=wp.int32)
        floats = wp.array([1.0, 2.0], dtype=wp.float32)
        total = wp.full(1, -123.0, dtype=wp.float32)
        keys = wp.array([3, 1, 4, 2, 0, 0, 0, 0], dtype=wp.int32)
        indices = wp.empty_like(keys)
        segments = wp.array([0, 4], dtype=wp.int32)
        matrix = bsr_from_triplets(2, 2, values[:2], values[:2], floats)
        points = wp.array([(0, 0, 0), (1, 0, 0)], dtype=wp.vec3i)
        volume = wp.Volume.allocate_by_voxels(points, voxel_size=1.0, max_active_voxels=4)

        operations = (
            ("runlength_encode", lambda: wp.utils.runlength_encode(values, run_values, run_lengths, run_count)),
            ("array_sum", lambda: wp.utils.array_sum(floats, out=total)),
            ("array_inner", lambda: wp.utils.array_inner(floats, floats, out=total)),
            ("radix_sort_pairs", lambda: wp.utils.radix_sort_pairs(keys, indices, 4)),
            ("segmented_sort_pairs", lambda: wp.utils.segmented_sort_pairs(keys, indices, 4, segments)),
            ("BSR compression", lambda: bsr_compress(matrix, inplace=True)),
            ("rebuild volume", lambda: volume.rebuild(points)),
        )
        for operation, body in operations:
            with test.subTest(operation=operation), _limited_native_pool(test, device, 32 << 20):
                filler = wp.empty(32 << 20, dtype=wp.uint8)
                try:
                    with suppress_native_error_output():
                        # Catch the operation's exception inside capture to also check that
                        # capture_end refuses to publish a partial conditional graph.
                        with test.assertRaisesRegex(RuntimeError, "conditional graph allocation failed"):
                            with wp.ScopedCapture(force_module_load=False) as capture:
                                with test.assertRaisesRegex(RuntimeError, "out of memory"):
                                    wp.capture_if(condition, on_true=body)
                    test.assertIsNone(capture.graph)
                    test.assertFalse(device.is_capturing)
                finally:
                    del filler

        np.testing.assert_array_equal(run_count.numpy(), [-123])
        np.testing.assert_array_equal(total.numpy(), [-123.0])
        with wp.ScopedCapture(force_module_load=False) as recovery:
            for _, body in operations:
                wp.capture_if(condition, on_true=body)
        wp.capture_launch(recovery.graph)
        np.testing.assert_array_equal(run_count.numpy(), [2])
        np.testing.assert_array_equal(total.numpy(), [5.0])
        np.testing.assert_array_equal(keys.numpy()[:4], [1, 2, 3, 4])
        test.assertEqual(volume.get_active_stats()[0], 2)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_error_alloc_if_subgraph(test, device):
    with wp.ScopedDevice(device):
        # capture body subgraph
        with wp.ScopedCapture() as body_capture:
            body_with_alloc()

        cond = wp.ones(1, dtype=wp.int32)
        with (
            suppress_native_error_output(),
            test.assertRaisesRegex(
                RuntimeError, r"Child graph contains an unsupported operation \(memory allocation\)"
            ),
        ):
            with wp.ScopedCapture():
                wp.capture_if(condition=cond, on_true=body_capture.graph)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_error_alloc_else_subgraph(test, device):
    with wp.ScopedDevice(device):
        # capture body subgraph
        with wp.ScopedCapture() as body_capture:
            body_with_alloc()

        cond = wp.ones(1, dtype=wp.int32)
        with (
            suppress_native_error_output(),
            test.assertRaisesRegex(
                RuntimeError, r"Child graph contains an unsupported operation \(memory allocation\)"
            ),
        ):
            with wp.ScopedCapture():
                wp.capture_if(condition=cond, on_false=body_capture.graph)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_error_alloc_while_subgraph(test, device):
    with wp.ScopedDevice(device):
        # capture body subgraph
        with wp.ScopedCapture() as body_capture:
            body_with_alloc()

        cond = wp.ones(1, dtype=wp.int32)
        with (
            suppress_native_error_output(),
            test.assertRaisesRegex(
                RuntimeError, r"Child graph contains an unsupported operation \(memory allocation\)"
            ),
        ):
            with wp.ScopedCapture():
                wp.capture_while(condition=cond, while_body=body_capture.graph)


devices = get_test_devices()
cuda_devices = get_cuda_test_devices()
cuda_devices_with_mempool = get_cuda_test_devices_with_mempool()


class TestConditionalCaptures(unittest.TestCase):
    pass


# tests with graph capture
add_function_test(TestConditionalCaptures, "test_if_capture", test_if_capture, devices=cuda_devices)
add_function_test(
    TestConditionalCaptures, "test_if_capture_with_subgraph", test_if_capture_with_subgraph, devices=devices
)
add_function_test(TestConditionalCaptures, "test_if_else_capture", test_if_else_capture, devices=cuda_devices)
add_function_test(
    TestConditionalCaptures,
    "test_if_else_capture_with_subgraph",
    test_if_else_capture_with_subgraph,
    devices=devices,
)
add_function_test(TestConditionalCaptures, "test_else_capture", test_else_capture, devices=cuda_devices)
add_function_test(
    TestConditionalCaptures, "test_else_capture_with_subgraph", test_else_capture_with_subgraph, devices=devices
)
add_function_test(TestConditionalCaptures, "test_while_capture", test_while_capture, devices=cuda_devices)
add_function_test(
    TestConditionalCaptures, "test_while_capture_with_subgraph", test_while_capture_with_subgraph, devices=devices
)
add_function_test(TestConditionalCaptures, "test_complex_capture", test_complex_capture, devices=cuda_devices)
add_function_test(
    TestConditionalCaptures,
    "test_complex_capture_with_subgraphs",
    test_complex_capture_with_subgraphs,
    devices=devices,
)


# tests without graph capture
add_function_test(TestConditionalCaptures, "test_if_nocapture", test_if_nocapture, devices=devices)
add_function_test(TestConditionalCaptures, "test_if_with_subgraph", test_if_with_subgraph, devices=cuda_devices)
add_function_test(TestConditionalCaptures, "test_if_else_nocapture", test_if_else_nocapture, devices=devices)
add_function_test(
    TestConditionalCaptures, "test_if_else_with_subgraph", test_if_else_with_subgraph, devices=cuda_devices
)
add_function_test(TestConditionalCaptures, "test_else_nocapture", test_else_nocapture, devices=devices)
add_function_test(TestConditionalCaptures, "test_else_with_subgraph", test_else_with_subgraph, devices=cuda_devices)
add_function_test(TestConditionalCaptures, "test_while_nocapture", test_while_nocapture, devices=devices)
add_function_test(TestConditionalCaptures, "test_while_with_subgraph", test_while_with_subgraph, devices=cuda_devices)
add_function_test(TestConditionalCaptures, "test_complex_nocapture", test_complex_nocapture, devices=devices)
add_function_test(
    TestConditionalCaptures,
    "test_complex_with_subgraphs",
    test_complex_with_subgraphs,
    devices=cuda_devices,
)


add_function_test(
    TestConditionalCaptures, "test_graph_debug_dot_print", test_graph_debug_dot_print, devices=cuda_devices
)

add_function_test(
    TestConditionalCaptures,
    "test_free_during_body_capture",
    test_free_during_body_capture,
    devices=cuda_devices_with_mempool,
)

add_function_test(
    TestConditionalCaptures,
    "test_body_allocation_lifetime",
    test_body_allocation_lifetime,
    devices=cuda_devices_with_mempool,
)
add_function_test(
    TestConditionalCaptures,
    "test_failed_body_allocation_lifetime",
    test_failed_body_allocation_lifetime,
    devices=cuda_devices_with_mempool,
)
add_function_test(
    TestConditionalCaptures,
    "test_error_alloc_if_subgraph",
    test_error_alloc_if_subgraph,
    devices=cuda_devices_with_mempool,
)
add_function_test(
    TestConditionalCaptures,
    "test_error_alloc_else_subgraph",
    test_error_alloc_else_subgraph,
    devices=cuda_devices_with_mempool,
)
add_function_test(
    TestConditionalCaptures,
    "test_error_alloc_while_subgraph",
    test_error_alloc_while_subgraph,
    devices=cuda_devices_with_mempool,
)


add_function_test(
    TestConditionalCaptures,
    "test_scratch_allocation_failure_aborts_capture",
    test_scratch_allocation_failure_aborts_capture,
    devices=cuda_devices_with_mempool,
)

add_function_test(
    TestConditionalCaptures,
    "test_while_capture_with_unjoined_stream",
    test_while_capture_with_unjoined_stream,
    devices=cuda_devices,
)
add_function_test(
    TestConditionalCaptures,
    "test_while_capture_on_participant_stream",
    test_while_capture_on_participant_stream,
    devices=cuda_devices,
)
add_function_test(
    TestConditionalCaptures,
    "test_while_body_uses_outer_stream",
    test_while_body_uses_outer_stream,
    devices=cuda_devices,
)
add_function_test(
    TestConditionalCaptures,
    "test_while_body_pauses_capture",
    test_while_body_pauses_capture,
    devices=cuda_devices,
)
add_function_test(
    TestConditionalCaptures,
    "test_while_body_error_after_pause",
    test_while_body_error_after_pause,
    devices=cuda_devices,
)
add_function_test(
    TestConditionalCaptures,
    "test_while_sorts_on_parallel_streams",
    test_while_sorts_on_parallel_streams,
    devices=cuda_devices,
)
add_function_test(
    TestConditionalCaptures,
    "test_while_body_keeps_stream_priority",
    test_while_body_keeps_stream_priority,
    devices=cuda_devices,
)
add_function_test(
    TestConditionalCaptures,
    "test_while_body_changes_current_stream",
    test_while_body_changes_current_stream,
    devices=cuda_devices,
)
add_function_test(
    TestConditionalCaptures,
    "test_while_body_rejects_enclosing_stream_with_apic",
    test_while_body_rejects_enclosing_stream_with_apic,
    devices=cuda_devices,
)
add_function_test(
    TestConditionalCaptures,
    "test_while_sorts_on_shared_helper_stream",
    test_while_sorts_on_shared_helper_stream,
    devices=cuda_devices,
)
add_function_test(
    TestConditionalCaptures,
    "test_nested_while_sorts_on_shared_helper_stream",
    test_nested_while_sorts_on_shared_helper_stream,
    devices=cuda_devices,
)
add_function_test(
    TestConditionalCaptures,
    "test_if_body_on_joined_stream_uses_it_as_current",
    test_if_body_on_joined_stream_uses_it_as_current,
    devices=cuda_devices,
)
add_function_test(
    TestConditionalCaptures,
    "test_while_paused_body_rejects_enclosing_stream_with_apic",
    test_while_paused_body_rejects_enclosing_stream_with_apic,
    devices=cuda_devices,
)
add_function_test(
    TestConditionalCaptures,
    "test_while_body_copy_rejects_enclosing_stream_with_apic",
    test_while_body_copy_rejects_enclosing_stream_with_apic,
    devices=cuda_devices,
)
add_function_test(
    TestConditionalCaptures,
    "test_while_paused_body_synchronizes_its_stream",
    test_while_paused_body_synchronizes_its_stream,
    devices=cuda_devices,
)
add_function_test(
    TestConditionalCaptures,
    "test_while_body_interrupt_rolls_back_apic_branch",
    test_while_body_interrupt_rolls_back_apic_branch,
    devices=cuda_devices,
)
add_function_test(
    TestConditionalCaptures,
    "test_while_body_error_while_paused_keeps_apic_recording",
    test_while_body_error_while_paused_keeps_apic_recording,
    devices=cuda_devices,
)
add_function_test(
    TestConditionalCaptures,
    "test_while_body_fill_rejects_enclosing_stream_with_apic",
    test_while_body_fill_rejects_enclosing_stream_with_apic,
    devices=cuda_devices,
)
add_function_test(
    TestConditionalCaptures,
    "test_nested_while_on_body_stream_with_enclosing_current_apic",
    test_nested_while_on_body_stream_with_enclosing_current_apic,
    devices=cuda_devices,
)
add_function_test(
    TestConditionalCaptures,
    "test_sequential_while_sorts_share_scratch",
    test_sequential_while_sorts_share_scratch,
    devices=cuda_devices,
)
add_function_test(
    TestConditionalCaptures,
    "test_if_else_capture_with_unjoined_stream",
    test_if_else_capture_with_unjoined_stream,
    devices=cuda_devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
