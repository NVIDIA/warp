# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
import unittest
from functools import cache
from typing import Any, NamedTuple

import numpy as np

import warp as wp
from warp.tests.unittest_utils import *


@wp.kernel
def kernel_1d(a: wp.array[int]):
    i = wp.tid()

    wp.expect_eq(a[i], wp.tid())

    a[i] = a[i] * 2
    wp.atomic_add(a, i, 1)

    wp.expect_eq(a[i], wp.tid() * 2 + 1)


def test_1d(test, device):
    dim_x = 4

    a = np.arange(0, dim_x, dtype=np.int32)

    arr = wp.array(a, device=device)

    test.assertEqual(arr.shape, a.shape)
    test.assertEqual(arr.size, a.size)
    test.assertEqual(arr.ndim, a.ndim)

    with CheckOutput(test):
        wp.launch(kernel_1d, dim=arr.size, inputs=[arr], device=device)


@wp.kernel
def kernel_2d(a: wp.array2d[int], m: int, n: int):
    i = wp.tid() // n
    j = wp.tid() % n

    wp.expect_eq(a[i, j], wp.tid())
    wp.expect_eq(a[i][j], wp.tid())

    a[i, j] = a[i, j] * 2
    wp.atomic_add(a, i, j, 1)

    wp.expect_eq(a[i, j], wp.tid() * 2 + 1)


def test_2d(test, device):
    dim_x = 4
    dim_y = 2

    a = np.arange(0, dim_x * dim_y, dtype=np.int32)
    a = a.reshape(dim_x, dim_y)

    arr = wp.array(a, device=device)

    test.assertEqual(arr.shape, a.shape)
    test.assertEqual(arr.size, a.size)
    test.assertEqual(arr.ndim, a.ndim)

    with CheckOutput(test):
        wp.launch(kernel_2d, dim=arr.size, inputs=[arr, dim_x, dim_y], device=device)


@wp.kernel
def kernel_3d(a: wp.array3d[int], m: int, n: int, o: int):
    i = wp.tid() // (n * o)
    j = wp.tid() % (n * o) // o
    k = wp.tid() % o

    wp.expect_eq(a[i, j, k], wp.tid())
    wp.expect_eq(a[i][j][k], wp.tid())

    a[i, j, k] = a[i, j, k] * 2
    a[i][j][k] = a[i][j][k] * 2
    wp.atomic_add(a, i, j, k, 1)

    wp.expect_eq(a[i, j, k], wp.tid() * 4 + 1)


def test_3d(test, device):
    dim_x = 8
    dim_y = 4
    dim_z = 2

    a = np.arange(0, dim_x * dim_y * dim_z, dtype=np.int32)
    a = a.reshape(dim_x, dim_y, dim_z)

    arr = wp.array(a, device=device)

    test.assertEqual(arr.shape, a.shape)
    test.assertEqual(arr.size, a.size)
    test.assertEqual(arr.ndim, a.ndim)

    with CheckOutput(test):
        wp.launch(kernel_3d, dim=arr.size, inputs=[arr, dim_x, dim_y, dim_z], device=device)


@wp.kernel
def kernel_4d(a: wp.array4d[int], m: int, n: int, o: int, p: int):
    i = wp.tid() // (n * o * p)
    j = wp.tid() % (n * o * p) // (o * p)
    k = wp.tid() % (o * p) / p
    l = wp.tid() % p

    wp.expect_eq(a[i, j, k, l], wp.tid())
    wp.expect_eq(a[i][j][k][l], wp.tid())


def test_4d(test, device):
    dim_x = 16
    dim_y = 8
    dim_z = 4
    dim_w = 2

    a = np.arange(0, dim_x * dim_y * dim_z * dim_w, dtype=np.int32)
    a = a.reshape(dim_x, dim_y, dim_z, dim_w)

    arr = wp.array(a, device=device)

    test.assertEqual(arr.shape, a.shape)
    test.assertEqual(arr.size, a.size)
    test.assertEqual(arr.ndim, a.ndim)

    with CheckOutput(test):
        wp.launch(kernel_4d, dim=arr.size, inputs=[arr, dim_x, dim_y, dim_z, dim_w], device=device)


@wp.kernel
def kernel_4d_transposed(a: wp.array4d[int], m: int, n: int, o: int, p: int):
    i = wp.tid() // (n * o * p)
    j = wp.tid() % (n * o * p) // (o * p)
    k = wp.tid() % (o * p) / p
    l = wp.tid() % p

    wp.expect_eq(a[l, k, j, i], wp.tid())
    wp.expect_eq(a[l][k][j][i], wp.tid())


def test_4d_transposed(test, device):
    dim_x = 16
    dim_y = 8
    dim_z = 4
    dim_w = 2

    a = np.arange(0, dim_x * dim_y * dim_z * dim_w, dtype=np.int32)
    a = a.reshape(dim_x, dim_y, dim_z, dim_w)

    arr = wp.array(a, device=device)

    # Transpose the array manually, as using the wp.array() constructor with arr.T would make it contiguous first
    a_T = a.T
    arr_T = wp.array(
        dtype=arr.dtype,
        shape=a_T.shape,
        strides=a_T.__array_interface__["strides"],
        capacity=arr.capacity,
        ptr=arr.ptr,
        requires_grad=arr.requires_grad,
        device=device,
    )

    test.assertFalse(arr_T.is_contiguous)
    test.assertEqual(arr_T.shape, a_T.shape)
    test.assertEqual(arr_T.strides, a_T.__array_interface__["strides"])
    test.assertEqual(arr_T.size, a_T.size)
    test.assertEqual(arr_T.ndim, a_T.ndim)

    with CheckOutput(test):
        wp.launch(kernel_4d_transposed, dim=arr_T.size, inputs=[arr_T, dim_x, dim_y, dim_z, dim_w], device=device)


@wp.kernel
def lower_bound_kernel(values: wp.array[float], arr: wp.array[float], indices: wp.array[int]):
    tid = wp.tid()

    indices[tid] = wp.lower_bound(arr, values[tid])


def test_lower_bound(test, device):
    arr = wp.array(np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=float), dtype=float, device=device)
    values = wp.array(np.array([-0.1, 0.0, 2.5, 4.0, 5.0, 5.5], dtype=float), dtype=float, device=device)
    indices = wp.zeros(6, dtype=int, device=device)

    wp.launch(kernel=lower_bound_kernel, dim=6, inputs=[values, arr, indices], device=device)

    test.assertTrue((np.array([0, 0, 3, 4, 5, 5]) == indices.numpy()).all())


@wp.kernel
def f1(arr: wp.array[float]):
    wp.expect_eq(arr.shape[0], 10)


@wp.kernel
def f2(arr: wp.array2d[float]):
    wp.expect_eq(arr.shape[0], 10)
    wp.expect_eq(arr.shape[1], 20)

    slice = arr[0]
    wp.expect_eq(slice.shape[0], 20)


@wp.kernel
def f3(arr: wp.array3d[float]):
    wp.expect_eq(arr.shape[0], 10)
    wp.expect_eq(arr.shape[1], 20)
    wp.expect_eq(arr.shape[2], 30)

    slice = arr[0, 0]
    wp.expect_eq(slice.shape[0], 30)


@wp.kernel
def f4(arr: wp.array4d[float]):
    wp.expect_eq(arr.shape[0], 10)
    wp.expect_eq(arr.shape[1], 20)
    wp.expect_eq(arr.shape[2], 30)
    wp.expect_eq(arr.shape[3], 40)

    slice = arr[0, 0, 0]
    wp.expect_eq(slice.shape[0], 40)


def test_shape(test, device):
    with CheckOutput(test):
        a1 = wp.zeros(dtype=float, shape=10, device=device)
        wp.launch(f1, dim=1, inputs=[a1], device=device)

        a2 = wp.zeros(dtype=float, shape=(10, 20), device=device)
        wp.launch(f2, dim=1, inputs=[a2], device=device)

        a3 = wp.zeros(dtype=float, shape=(10, 20, 30), device=device)
        wp.launch(f3, dim=1, inputs=[a3], device=device)

        a4 = wp.zeros(dtype=float, shape=(10, 20, 30, 40), device=device)
        wp.launch(f4, dim=1, inputs=[a4], device=device)


def test_negative_shape(test, device):
    with test.assertRaisesRegex(ValueError, "Array shapes must be non-negative"):
        _ = wp.zeros(shape=-1, dtype=int, device=device)

    with test.assertRaisesRegex(ValueError, "Array shapes must be non-negative"):
        _ = wp.zeros(shape=-(2**32), dtype=int, device=device)

    with test.assertRaisesRegex(ValueError, "Array shapes must be non-negative"):
        _ = wp.zeros(shape=(10, -1), dtype=int, device=device)


@wp.kernel
def sum_array(arr: wp.array[float], loss: wp.array[float]):
    tid = wp.tid()
    wp.atomic_add(loss, 0, arr[tid])


def test_flatten(test, device):
    np_arr = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], dtype=float)
    arr = wp.array(np_arr, dtype=float, shape=np_arr.shape, device=device, requires_grad=True)
    arr_flat = arr.flatten()
    arr_comp = wp.array(np_arr.flatten(), dtype=float, device=device)
    assert_array_equal(arr_flat, arr_comp)

    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        wp.launch(kernel=sum_array, dim=len(arr_flat), inputs=[arr_flat, loss], device=device)

    tape.backward(loss=loss)
    grad = tape.gradients[arr_flat]

    ones = wp.array(
        np.ones(
            (8,),
            dtype=float,
        ),
        dtype=float,
        device=device,
    )
    assert_array_equal(grad, ones)
    test.assertEqual(loss.numpy()[0], 36)


def test_reshape(test, device):
    np_arr = np.arange(6, dtype=float)
    arr = wp.array(np_arr, dtype=float, device=device, requires_grad=True)
    arr_reshaped = arr.reshape((3, 2))
    arr_comp = wp.array(np_arr.reshape((3, 2)), dtype=float, device=device)
    assert_array_equal(arr_reshaped, arr_comp)

    arr_reshaped = arr_reshaped.reshape(6)
    assert_array_equal(arr_reshaped, arr)

    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        wp.launch(kernel=sum_array, dim=len(arr_reshaped), inputs=[arr_reshaped, loss], device=device)

    tape.backward(loss=loss)
    grad = tape.gradients[arr_reshaped]

    ones = wp.array(
        np.ones(
            (6,),
            dtype=float,
        ),
        dtype=float,
        device=device,
    )
    assert_array_equal(grad, ones)
    test.assertEqual(loss.numpy()[0], 15)

    np_arr = np.arange(6, dtype=float)
    arr = wp.array(np_arr, dtype=float, device=device)
    arr_infer = arr.reshape((-1, 3))
    arr_comp = wp.array(np_arr.reshape((-1, 3)), dtype=float, device=device)
    assert_array_equal(arr_infer, arr_comp)

    with test.assertRaisesRegex(
        RuntimeError,
        r"cannot reshape array of shape \(6,\) \(size 6\) into shape \(4, 2\) \(size 8\)",
    ):
        arr.reshape((4, 2))


@wp.kernel
def compare_stepped_window_a(x: wp.array2d[float]):
    wp.expect_eq(x[0, 0], 1.0)
    wp.expect_eq(x[0, 1], 2.0)
    wp.expect_eq(x[1, 0], 9.0)
    wp.expect_eq(x[1, 1], 10.0)


@wp.kernel
def compare_stepped_window_b(x: wp.array2d[float]):
    wp.expect_eq(x[0, 0], 3.0)
    wp.expect_eq(x[0, 1], 4.0)
    wp.expect_eq(x[1, 0], 7.0)
    wp.expect_eq(x[1, 1], 8.0)
    wp.expect_eq(x[2, 0], 11.0)
    wp.expect_eq(x[2, 1], 12.0)


def test_slicing(test, device):
    np_arr = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]], [[9, 10], [11, 12]]], dtype=float)
    arr = wp.array(np_arr, dtype=float, shape=np_arr.shape, device=device, requires_grad=True)

    slice_a = arr[1, :, :]  # test indexing
    slice_b = arr[1:2, :, :]  # test slicing
    slice_c = arr[-1, :, :]  # test negative indexing
    slice_d = arr[-2:-1, :, :]  # test negative slicing
    slice_e = arr[-1:3, :, :]  # test mixed slicing
    slice_e2 = slice_e[0, 0, :]  # test 2x slicing
    slice_f = arr[0:3:2, 0, :]  # test step
    slice_g = arr[1:1, :0, -1:-1]  # test empty slice

    assert_array_equal(slice_a, wp.array(np_arr[1, :, :], dtype=float, device=device))
    assert_array_equal(slice_b, wp.array(np_arr[1:2, :, :], dtype=float, device=device))
    assert_array_equal(slice_c, wp.array(np_arr[-1, :, :], dtype=float, device=device))
    assert_array_equal(slice_d, wp.array(np_arr[-2:-1, :, :], dtype=float, device=device))
    assert_array_equal(slice_e, wp.array(np_arr[-1:3, :, :], dtype=float, device=device))
    assert_array_equal(slice_e2, wp.array(np_arr[2, 0, :], dtype=float, device=device))
    assert slice_g.shape == np_arr[1:1, :0, -1:-1].shape == (0, 0, 0)

    # wp does not support copying from/to non-contiguous arrays
    # stepped windows must read on the device the original array was created on
    wp.launch(kernel=compare_stepped_window_a, dim=1, inputs=[slice_f], device=device)

    slice_flat = slice_b.flatten()
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        wp.launch(kernel=sum_array, dim=len(slice_flat), inputs=[slice_flat, loss], device=device)

    tape.backward(loss=loss)
    grad = tape.gradients[slice_flat]

    ones = wp.array(
        np.ones(
            (4,),
            dtype=float,
        ),
        dtype=float,
        device=device,
    )
    assert_array_equal(grad, ones)
    test.assertEqual(loss.numpy()[0], 26)

    index_a = arr[1]
    index_b = arr[2, 1]
    index_c = arr[1, :]
    index_d = arr[:, 1]

    assert_array_equal(index_a, wp.array(np_arr[1], dtype=float, device=device))
    assert_array_equal(index_b, wp.array(np_arr[2, 1], dtype=float, device=device))
    assert_array_equal(index_c, wp.array(np_arr[1, :], dtype=float, device=device))
    wp.launch(kernel=compare_stepped_window_b, dim=1, inputs=[index_d], device=device)

    np_arr = np.zeros(10, dtype=int)
    wp_arr = wp.array(np_arr, dtype=int, device=device)

    assert_array_equal(wp_arr[:5], wp.array(np_arr[:5], dtype=int, device=device))
    assert_array_equal(wp_arr[1:5], wp.array(np_arr[1:5], dtype=int, device=device))
    assert_array_equal(wp_arr[-9:-5:1], wp.array(np_arr[-9:-5:1], dtype=int, device=device))
    assert_array_equal(wp_arr[:5,], wp.array(np_arr[:5], dtype=int, device=device))


@wp.kernel
def scale_reversed_kernel(x: wp.array[float], y: wp.array[float]):
    tid = wp.tid()
    y[tid] = x[tid] * float(tid + 1)


@wp.kernel
def copy_reversed_in_kernel(x: wp.array2d[float], y: wp.array2d[float]):
    i, j = wp.tid()
    view = x[::-1, ::-2]
    y[i, j] = view[i, j]


def test_slicing_negative_step(test, device):
    for length in (1, 2, 5):
        np_arr = np.arange(length, dtype=np.float32)
        arr = wp.array(np_arr, dtype=float, device=device)
        bounds = [None, *range(-length, length)]
        for start in bounds:
            for stop in [*bounds, length]:
                for step in (-1, -2, -3, -7):
                    key = slice(start, stop, step)
                    with test.subTest(length=length, key=key):
                        view = arr[key]
                        expected = np_arr[key]
                        test.assertEqual(view.shape, expected.shape)
                        assert_np_equal(view.numpy(), expected)


def test_slicing_negative_step_2d(test, device):
    np_arr = np.arange(20, dtype=np.float32).reshape(4, 5)
    arr = wp.array(np_arr, dtype=float, device=device)

    for key in (
        np.s_[::-1],
        np.s_[:, ::-1],
        np.s_[::-1, ::-2],
        np.s_[1, ::-1],
        np.s_[::-1, 2],
        np.s_[-1:0:-2, 1:4],
        np.s_[::2, 3::-1],
    ):
        with test.subTest(key=key):
            assert_np_equal(arr[key].numpy(), np_arr[key])

    assert_np_equal(arr[::-1][::-1].numpy(), np_arr)
    assert_np_equal(arr[::-1][1:3].numpy(), np_arr[::-1][1:3])

    view = arr[::-1, ::-2]
    result = wp.zeros(view.shape, dtype=float, device=device)
    wp.launch(copy_reversed_in_kernel, dim=view.shape, inputs=[arr], outputs=[result], device=device)
    assert_np_equal(view.numpy(), result.numpy())


def test_slicing_negative_step_write(test, device):
    np_arr = np.arange(20, dtype=np.float32).reshape(4, 5)
    arr = wp.array(np_arr, dtype=float, device=device)

    arr[::-1, ::-2].fill_(-1.0)
    np_arr[::-1, ::-2] = -1.0
    assert_np_equal(arr.numpy(), np_arr)

    values = np.arange(5, dtype=np.float32) + 100.0
    wp.copy(arr[2, ::-1], wp.array(values, dtype=float, device=device))
    np_arr[2, ::-1] = values
    assert_np_equal(arr.numpy(), np_arr)


def test_slicing_negative_step_grad(test, device):
    x = wp.array(np.arange(5, dtype=np.float32), dtype=float, device=device, requires_grad=True)
    y = wp.zeros(3, dtype=float, device=device, requires_grad=True)

    tape = wp.Tape()
    with tape:
        wp.launch(scale_reversed_kernel, dim=3, inputs=[x[::-2]], outputs=[y], device=device)
    assert_np_equal(y.numpy(), np.array([4.0, 4.0, 0.0], dtype=np.float32))

    tape.backward(grads={y: wp.ones_like(y)})
    assert_np_equal(x.grad.numpy(), np.array([3.0, 0.0, 2.0, 0.0, 1.0], dtype=np.float32))


def test_slicing_negative_step_out_of_bounds(test, device):
    arr = wp.zeros(5, dtype=float, device=device)

    for key in (slice(5, None, -1), slice(-6, None, -1), slice(None, 6, -1), slice(None, -6, -1)):
        with test.subTest(key=key), test.assertRaisesRegex(RuntimeError, "Invalid indexing in slice"):
            arr[key]


def test_view(test, device):
    with test.subTest(msg="scalars"):
        np_arr_a = np.arange(1, 10, 1, dtype=np.uint32)
        np_arr_b = np.arange(1, 10, 1, dtype=np.float32)
        np_arr_c = np.arange(1, 10, 1, dtype=np.uint16)
        np_arr_d = np.arange(1, 10, 1, dtype=np.float16)

        wp_arr_a = wp.array(np_arr_a, dtype=wp.uint32, device=device)
        wp_arr_b = wp.array(np_arr_b, dtype=wp.float32, device=device)
        wp_arr_c = wp.array(np_arr_a, dtype=wp.uint16, device=device)
        wp_arr_d = wp.array(np_arr_b, dtype=wp.float16, device=device)

        assert_np_equal(wp_arr_a.view(dtype=wp.float32).numpy(), np_arr_a.view(dtype=np.float32))
        assert_np_equal(wp_arr_b.view(dtype=wp.uint32).numpy(), np_arr_b.view(dtype=np.uint32))
        assert_np_equal(wp_arr_c.view(dtype=wp.float16).numpy(), np_arr_c.view(dtype=np.float16))
        assert_np_equal(wp_arr_d.view(dtype=wp.uint16).numpy(), np_arr_d.view(dtype=np.uint16))

        with test.assertRaisesRegex(
            TypeError,
            "cannot create an array view with dtype uint16 from source dtype float32: "
            "source dtype has size 4 bytes, but target dtype has size 2 bytes",
        ):
            wp_arr_b.view(dtype=wp.uint16)

    with test.subTest(msg="vectors"):
        np_arr = np.arange(16, dtype=np.float32).reshape((4, 4))

        wp_arr_v = wp.array(np_arr, dtype=wp.vec4, device=device)
        wp_arr_q = wp.array(np_arr, dtype=wp.quat, device=device)
        wp_arr_m = wp.array(np_arr, dtype=wp.mat22, device=device)

        assert_array_equal(wp_arr_v.view(dtype=wp.quat), wp_arr_q)
        assert_array_equal(wp_arr_v.view(dtype=wp.mat22), wp_arr_m)
        assert_array_equal(wp_arr_q.view(dtype=wp.vec4), wp_arr_v)
        assert_array_equal(wp_arr_q.view(dtype=wp.mat22), wp_arr_m)
        assert_array_equal(wp_arr_m.view(dtype=wp.vec4), wp_arr_v)
        assert_array_equal(wp_arr_m.view(dtype=wp.quat), wp_arr_q)

    with test.subTest(msg="vectors to scalars"):
        np_arr_v = np.arange(16, dtype=np.float32).reshape((4, 4))
        np_arr_m = np.arange(16, dtype=np.float32).reshape((4, 2, 2))

        wp_arr_v = wp.array(np_arr_v, dtype=wp.vec4, device=device)
        wp_arr_m = wp.array(np_arr_m, dtype=wp.mat22, device=device)
        test.assertEqual(wp_arr_v.shape, (4,))
        test.assertEqual(wp_arr_m.shape, (4,))

        wp_arr_vs = wp_arr_v.view(dtype=float)
        wp_arr_ms = wp_arr_m.view(dtype=float)
        test.assertEqual(wp_arr_vs.shape, (4, 4))
        test.assertEqual(wp_arr_ms.shape, (4, 2, 2))

        assert_np_equal(wp_arr_v.numpy(), wp_arr_vs.numpy())
        assert_np_equal(wp_arr_m.numpy(), wp_arr_ms.numpy())

        with test.assertRaisesRegex(
            TypeError,
            "cannot create an array view with dtype float64 from source dtype vec4f: "
            "source scalar dtype float32 has size 4 bytes, but target dtype has size 8 bytes",
        ):
            wp_arr_v.view(dtype=wp.float64)

    with test.subTest(msg="scalars to vectors"):
        np_arr_v = np.arange(16, dtype=np.float32).reshape((4, 4))
        np_arr_m = np.arange(16, dtype=np.float32).reshape((4, 2, 2))

        wp_arr_fv = wp.array(np_arr_v, dtype=float, device=device)
        wp_arr_fm = wp.array(np_arr_m, dtype=float, device=device)
        test.assertEqual(wp_arr_fv.shape, (4, 4))
        test.assertEqual(wp_arr_fm.shape, (4, 2, 2))

        wp_arr_v = wp_arr_fv.view(dtype=wp.vec4)
        wp_arr_m = wp_arr_fm.view(dtype=wp.mat22)
        test.assertEqual(wp_arr_v.shape, (4,))
        test.assertEqual(wp_arr_m.shape, (4,))

        assert_np_equal(wp_arr_v.numpy(), wp_arr_fv.numpy())
        assert_np_equal(wp_arr_m.numpy(), wp_arr_fm.numpy())

        with test.assertRaisesRegex(
            TypeError,
            "cannot create an array view with dtype vec4d from source dtype float32: "
            "source dtype has size 4 bytes, but target scalar dtype float64 has size 8 bytes",
        ):
            wp_arr_fv.view(dtype=wp.vec4d)

        # corner case - single vector or matrix
        wp_arr_fv1 = wp.array([1, 2, 3, 4], dtype=float, device=device)
        wp_arr_fm1 = wp.array([[1, 2], [3, 4]], dtype=float, device=device)
        test.assertEqual(wp_arr_fv1.shape, (4,))
        test.assertEqual(wp_arr_fm1.shape, (2, 2))

        # Warp doesn't support 0-dimensional arrays, so results are 1D arrays with one element
        wp_arr_v1 = wp_arr_fv1.view(dtype=wp.vec4)
        wp_arr_m1 = wp_arr_fm1.view(dtype=wp.mat22)
        test.assertEqual(wp_arr_v1.shape, (1,))
        test.assertEqual(wp_arr_m1.shape, (1,))

        assert_np_equal(wp_arr_v1.numpy().squeeze(), wp_arr_fv1.numpy())
        assert_np_equal(wp_arr_m1.numpy().squeeze(), wp_arr_fm1.numpy())


def test_clone_adjoint(test, device):
    state_in = wp.from_numpy(
        np.array([1.0, 2.0, 3.0]).astype(np.float32), dtype=wp.float32, requires_grad=True, device=device
    )

    tape = wp.Tape()
    with tape:
        state_out = wp.clone(state_in)

    grads = {state_out: wp.from_numpy(np.array([1.0, 1.0, 1.0]).astype(np.float32), dtype=wp.float32, device=device)}
    tape.backward(grads=grads)

    assert_np_equal(state_in.grad.numpy(), np.array([1.0, 1.0, 1.0]).astype(np.float32))


def test_assign_adjoint(test, device):
    state_in = wp.from_numpy(
        np.array([1.0, 2.0, 3.0]).astype(np.float32), dtype=wp.float32, requires_grad=True, device=device
    )
    state_out = wp.zeros(state_in.shape, dtype=wp.float32, requires_grad=True, device=device)

    tape = wp.Tape()
    with tape:
        state_out.assign(state_in)

    grads = {state_out: wp.from_numpy(np.array([1.0, 1.0, 1.0]).astype(np.float32), dtype=wp.float32, device=device)}
    tape.backward(grads=grads)

    assert_np_equal(state_in.grad.numpy(), np.array([1.0, 1.0, 1.0]).astype(np.float32))


@wp.kernel
def compare_2darrays(x: wp.array2d[float], y: wp.array2d[float], z: wp.array2d[int]):
    i, j = wp.tid()

    if x[i, j] == y[i, j]:
        z[i, j] = 1


@wp.kernel
def compare_3darrays(x: wp.array3d[float], y: wp.array3d[float], z: wp.array3d[int]):
    i, j, k = wp.tid()

    if x[i, j, k] == y[i, j, k]:
        z[i, j, k] = 1


def test_transpose(test, device):
    """Test default transposition of a nonsquare two-dimensional array.

    Warp does not support copying to or from noncontiguous arrays, so check the
    result in a kernel.
    """
    np_arr = np.array([[1, 2], [3, 4], [5, 6]], dtype=float)
    arr = wp.array(np_arr, dtype=float, device=device)
    arr_transpose = arr.transpose()
    arr_compare = wp.array(np_arr.transpose(), dtype=float, device=device)
    check = wp.zeros(shape=(2, 3), dtype=int, device=device)

    wp.launch(compare_2darrays, dim=(2, 3), inputs=[arr_transpose, arr_compare, check], device=device)
    assert_np_equal(check.numpy(), np.ones((2, 3), dtype=int))

    # test transpose in square 3d case
    # wp does not support copying from/to non-contiguous arrays so check in kernel
    np_arr = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]], [[9, 10], [11, 12]]], dtype=float)
    arr = wp.array3d(np_arr, dtype=float, shape=np_arr.shape, device=device, requires_grad=True)
    arr_transpose = arr.transpose((0, 2, 1))
    arr_compare = wp.array3d(np_arr.transpose((0, 2, 1)), dtype=float, device=device)
    check = wp.zeros(shape=(3, 2, 2), dtype=int, device=device)

    wp.launch(compare_3darrays, dim=(3, 2, 2), inputs=[arr_transpose, arr_compare, check], device=device)
    assert_np_equal(check.numpy(), np.ones((3, 2, 2), dtype=int))

    # test transpose in square 3d case without axes supplied
    arr_transpose = arr.transpose()
    arr_compare = wp.array3d(np_arr.transpose(), dtype=float, device=device)
    check = wp.zeros(shape=(2, 2, 3), dtype=int, device=device)

    wp.launch(compare_3darrays, dim=(2, 2, 3), inputs=[arr_transpose, arr_compare, check], device=device)
    assert_np_equal(check.numpy(), np.ones((2, 2, 3), dtype=int))

    # test transpose in 1d case (should be noop)
    np_arr = np.array([1, 2, 3], dtype=float)
    arr = wp.array(np_arr, dtype=float, device=device)

    assert_np_equal(arr.transpose().numpy(), np_arr.transpose())


def test_fill_scalar(test, device):
    dim_x = 4

    for nptype, wptype in wp._src.types.np_dtype_to_warp_type.items():
        a1 = wp.zeros(dim_x, dtype=wptype, device=device)
        a2 = wp.zeros((dim_x, dim_x), dtype=wptype, device=device)
        a3 = wp.zeros((dim_x, dim_x, dim_x), dtype=wptype, device=device)
        a4 = wp.zeros((dim_x, dim_x, dim_x, dim_x), dtype=wptype, device=device)

        assert_np_equal(a1.numpy(), np.zeros(a1.shape, dtype=nptype))
        assert_np_equal(a2.numpy(), np.zeros(a2.shape, dtype=nptype))
        assert_np_equal(a3.numpy(), np.zeros(a3.shape, dtype=nptype))
        assert_np_equal(a4.numpy(), np.zeros(a4.shape, dtype=nptype))

        # fill with int value
        fill_value = 42

        a1.fill_(fill_value)
        a2.fill_(fill_value)
        a3.fill_(fill_value)
        a4.fill_(fill_value)

        assert_np_equal(a1.numpy(), np.full(a1.shape, fill_value, dtype=nptype))
        assert_np_equal(a2.numpy(), np.full(a2.shape, fill_value, dtype=nptype))
        assert_np_equal(a3.numpy(), np.full(a3.shape, fill_value, dtype=nptype))
        assert_np_equal(a4.numpy(), np.full(a4.shape, fill_value, dtype=nptype))

        a1.zero_()
        a2.zero_()
        a3.zero_()
        a4.zero_()

        assert_np_equal(a1.numpy(), np.zeros(a1.shape, dtype=nptype))
        assert_np_equal(a2.numpy(), np.zeros(a2.shape, dtype=nptype))
        assert_np_equal(a3.numpy(), np.zeros(a3.shape, dtype=nptype))
        assert_np_equal(a4.numpy(), np.zeros(a4.shape, dtype=nptype))

        if wptype in wp._src.types.float_types:
            # fill with float value
            fill_value = 13.37

            a1.fill_(fill_value)
            a2.fill_(fill_value)
            a3.fill_(fill_value)
            a4.fill_(fill_value)

            assert_np_equal(a1.numpy(), np.full(a1.shape, fill_value, dtype=nptype))
            assert_np_equal(a2.numpy(), np.full(a2.shape, fill_value, dtype=nptype))
            assert_np_equal(a3.numpy(), np.full(a3.shape, fill_value, dtype=nptype))
            assert_np_equal(a4.numpy(), np.full(a4.shape, fill_value, dtype=nptype))

        # fill with Warp scalar value
        fill_value = wptype(17)

        a1.fill_(fill_value)
        a2.fill_(fill_value)
        a3.fill_(fill_value)
        a4.fill_(fill_value)

        assert_np_equal(a1.numpy(), np.full(a1.shape, fill_value.value, dtype=nptype))
        assert_np_equal(a2.numpy(), np.full(a2.shape, fill_value.value, dtype=nptype))
        assert_np_equal(a3.numpy(), np.full(a3.shape, fill_value.value, dtype=nptype))
        assert_np_equal(a4.numpy(), np.full(a4.shape, fill_value.value, dtype=nptype))


def test_fill_vector(test, device):
    """Fill a vector array with scalar and vector values."""

    dim_x = 4

    for nptype, wptype in wp._src.types.np_dtype_to_warp_type.items():
        # vector types
        vector_types = [
            wp.types.vector(2, wptype),
            wp.types.vector(3, wptype),
            wp.types.vector(4, wptype),
            wp.types.vector(5, wptype),
        ]

        for vec_type in vector_types:
            vec_len = vec_type._length_

            a1 = wp.zeros(dim_x, dtype=vec_type, device=device)
            a2 = wp.zeros((dim_x, dim_x), dtype=vec_type, device=device)
            a3 = wp.zeros((dim_x, dim_x, dim_x), dtype=vec_type, device=device)
            a4 = wp.zeros((dim_x, dim_x, dim_x, dim_x), dtype=vec_type, device=device)

            assert_np_equal(a1.numpy(), np.zeros((*a1.shape, vec_len), dtype=nptype))
            assert_np_equal(a2.numpy(), np.zeros((*a2.shape, vec_len), dtype=nptype))
            assert_np_equal(a3.numpy(), np.zeros((*a3.shape, vec_len), dtype=nptype))
            assert_np_equal(a4.numpy(), np.zeros((*a4.shape, vec_len), dtype=nptype))

            # fill with int scalar
            fill_value = 42

            a1.fill_(fill_value)
            a2.fill_(fill_value)
            a3.fill_(fill_value)
            a4.fill_(fill_value)

            assert_np_equal(a1.numpy(), np.full((*a1.shape, vec_len), fill_value, dtype=nptype))
            assert_np_equal(a2.numpy(), np.full((*a2.shape, vec_len), fill_value, dtype=nptype))
            assert_np_equal(a3.numpy(), np.full((*a3.shape, vec_len), fill_value, dtype=nptype))
            assert_np_equal(a4.numpy(), np.full((*a4.shape, vec_len), fill_value, dtype=nptype))

            # test zeroing
            a1.zero_()
            a2.zero_()
            a3.zero_()
            a4.zero_()

            assert_np_equal(a1.numpy(), np.zeros((*a1.shape, vec_len), dtype=nptype))
            assert_np_equal(a2.numpy(), np.zeros((*a2.shape, vec_len), dtype=nptype))
            assert_np_equal(a3.numpy(), np.zeros((*a3.shape, vec_len), dtype=nptype))
            assert_np_equal(a4.numpy(), np.zeros((*a4.shape, vec_len), dtype=nptype))

            # vector values can be passed as a list, numpy array, or Warp vector instance
            fill_list = [17, 42, 99, 101, 127][:vec_len]
            fill_arr = np.array(fill_list, dtype=nptype)
            fill_vec = vec_type(fill_list)

            expected1 = np.tile(fill_arr, a1.size).reshape((*a1.shape, vec_len))
            expected2 = np.tile(fill_arr, a2.size).reshape((*a2.shape, vec_len))
            expected3 = np.tile(fill_arr, a3.size).reshape((*a3.shape, vec_len))
            expected4 = np.tile(fill_arr, a4.size).reshape((*a4.shape, vec_len))

            # fill with list of vector length
            a1.fill_(fill_list)
            a2.fill_(fill_list)
            a3.fill_(fill_list)
            a4.fill_(fill_list)

            assert_np_equal(a1.numpy(), expected1)
            assert_np_equal(a2.numpy(), expected2)
            assert_np_equal(a3.numpy(), expected3)
            assert_np_equal(a4.numpy(), expected4)

            # clear
            a1.zero_()
            a2.zero_()
            a3.zero_()
            a4.zero_()

            # fill with numpy array of vector length
            a1.fill_(fill_arr)
            a2.fill_(fill_arr)
            a3.fill_(fill_arr)
            a4.fill_(fill_arr)

            assert_np_equal(a1.numpy(), expected1)
            assert_np_equal(a2.numpy(), expected2)
            assert_np_equal(a3.numpy(), expected3)
            assert_np_equal(a4.numpy(), expected4)

            # clear
            a1.zero_()
            a2.zero_()
            a3.zero_()
            a4.zero_()

            # fill with vec instance
            a1.fill_(fill_vec)
            a2.fill_(fill_vec)
            a3.fill_(fill_vec)
            a4.fill_(fill_vec)

            assert_np_equal(a1.numpy(), expected1)
            assert_np_equal(a2.numpy(), expected2)
            assert_np_equal(a3.numpy(), expected3)
            assert_np_equal(a4.numpy(), expected4)

            if wptype in wp._src.types.float_types:
                # fill with float scalar
                fill_value = 13.37

                a1.fill_(fill_value)
                a2.fill_(fill_value)
                a3.fill_(fill_value)
                a4.fill_(fill_value)

                assert_np_equal(a1.numpy(), np.full((*a1.shape, vec_len), fill_value, dtype=nptype))
                assert_np_equal(a2.numpy(), np.full((*a2.shape, vec_len), fill_value, dtype=nptype))
                assert_np_equal(a3.numpy(), np.full((*a3.shape, vec_len), fill_value, dtype=nptype))
                assert_np_equal(a4.numpy(), np.full((*a4.shape, vec_len), fill_value, dtype=nptype))

                # fill with float list of vector length
                fill_list = [-2.5, -1.25, 1.25, 2.5, 5.0][:vec_len]

                a1.fill_(fill_list)
                a2.fill_(fill_list)
                a3.fill_(fill_list)
                a4.fill_(fill_list)

                expected1 = np.tile(np.array(fill_list, dtype=nptype), a1.size).reshape((*a1.shape, vec_len))
                expected2 = np.tile(np.array(fill_list, dtype=nptype), a2.size).reshape((*a2.shape, vec_len))
                expected3 = np.tile(np.array(fill_list, dtype=nptype), a3.size).reshape((*a3.shape, vec_len))
                expected4 = np.tile(np.array(fill_list, dtype=nptype), a4.size).reshape((*a4.shape, vec_len))

                assert_np_equal(a1.numpy(), expected1)
                assert_np_equal(a2.numpy(), expected2)
                assert_np_equal(a3.numpy(), expected3)
                assert_np_equal(a4.numpy(), expected4)


def test_fill_matrix(test, device):
    """Fill a matrix array with scalar and matrix values."""

    dim_x = 4

    for nptype, wptype in wp._src.types.np_dtype_to_warp_type.items():
        # matrix types
        matrix_types = [
            # square matrices
            wp.types.matrix((2, 2), wptype),
            wp.types.matrix((3, 3), wptype),
            wp.types.matrix((4, 4), wptype),
            wp.types.matrix((5, 5), wptype),
            # non-square matrices
            wp.types.matrix((2, 3), wptype),
            wp.types.matrix((3, 2), wptype),
            wp.types.matrix((3, 4), wptype),
            wp.types.matrix((4, 3), wptype),
        ]

        for mat_type in matrix_types:
            mat_len = mat_type._length_
            mat_shape = mat_type._shape_

            a1 = wp.zeros(dim_x, dtype=mat_type, device=device)
            a2 = wp.zeros((dim_x, dim_x), dtype=mat_type, device=device)
            a3 = wp.zeros((dim_x, dim_x, dim_x), dtype=mat_type, device=device)
            a4 = wp.zeros((dim_x, dim_x, dim_x, dim_x), dtype=mat_type, device=device)

            assert_np_equal(a1.numpy(), np.zeros((*a1.shape, *mat_shape), dtype=nptype))
            assert_np_equal(a2.numpy(), np.zeros((*a2.shape, *mat_shape), dtype=nptype))
            assert_np_equal(a3.numpy(), np.zeros((*a3.shape, *mat_shape), dtype=nptype))
            assert_np_equal(a4.numpy(), np.zeros((*a4.shape, *mat_shape), dtype=nptype))

            # fill with scalar
            fill_value = 42

            a1.fill_(fill_value)
            a2.fill_(fill_value)
            a3.fill_(fill_value)
            a4.fill_(fill_value)

            assert_np_equal(a1.numpy(), np.full((*a1.shape, *mat_shape), fill_value, dtype=nptype))
            assert_np_equal(a2.numpy(), np.full((*a2.shape, *mat_shape), fill_value, dtype=nptype))
            assert_np_equal(a3.numpy(), np.full((*a3.shape, *mat_shape), fill_value, dtype=nptype))
            assert_np_equal(a4.numpy(), np.full((*a4.shape, *mat_shape), fill_value, dtype=nptype))

            # test zeroing
            a1.zero_()
            a2.zero_()
            a3.zero_()
            a4.zero_()

            assert_np_equal(a1.numpy(), np.zeros((*a1.shape, *mat_shape), dtype=nptype))
            assert_np_equal(a2.numpy(), np.zeros((*a2.shape, *mat_shape), dtype=nptype))
            assert_np_equal(a3.numpy(), np.zeros((*a3.shape, *mat_shape), dtype=nptype))
            assert_np_equal(a4.numpy(), np.zeros((*a4.shape, *mat_shape), dtype=nptype))

            # matrix values can be passed as a 1d numpy array, 2d numpy array, flat list, nested list, or Warp matrix instance
            if wptype != wp.bool:
                fill_arr1 = np.arange(mat_len, dtype=nptype)
            else:
                fill_arr1 = np.ones(mat_len, dtype=nptype)
            fill_arr2 = fill_arr1.reshape(mat_shape)
            fill_list1 = list(fill_arr1)
            fill_list2 = [list(row) for row in fill_arr2]
            fill_mat = mat_type(fill_arr1)

            expected1 = np.tile(fill_arr1, a1.size).reshape((*a1.shape, *mat_shape))
            expected2 = np.tile(fill_arr1, a2.size).reshape((*a2.shape, *mat_shape))
            expected3 = np.tile(fill_arr1, a3.size).reshape((*a3.shape, *mat_shape))
            expected4 = np.tile(fill_arr1, a4.size).reshape((*a4.shape, *mat_shape))

            # fill with 1d numpy array
            a1.fill_(fill_arr1)
            a2.fill_(fill_arr1)
            a3.fill_(fill_arr1)
            a4.fill_(fill_arr1)

            assert_np_equal(a1.numpy(), expected1)
            assert_np_equal(a2.numpy(), expected2)
            assert_np_equal(a3.numpy(), expected3)
            assert_np_equal(a4.numpy(), expected4)

            # clear
            a1.zero_()
            a2.zero_()
            a3.zero_()
            a4.zero_()

            # fill with 2d numpy array
            a1.fill_(fill_arr2)
            a2.fill_(fill_arr2)
            a3.fill_(fill_arr2)
            a4.fill_(fill_arr2)

            assert_np_equal(a1.numpy(), expected1)
            assert_np_equal(a2.numpy(), expected2)
            assert_np_equal(a3.numpy(), expected3)
            assert_np_equal(a4.numpy(), expected4)

            # clear
            a1.zero_()
            a2.zero_()
            a3.zero_()
            a4.zero_()

            # fill with flat list
            a1.fill_(fill_list1)
            a2.fill_(fill_list1)
            a3.fill_(fill_list1)
            a4.fill_(fill_list1)

            assert_np_equal(a1.numpy(), expected1)
            assert_np_equal(a2.numpy(), expected2)
            assert_np_equal(a3.numpy(), expected3)
            assert_np_equal(a4.numpy(), expected4)

            # clear
            a1.zero_()
            a2.zero_()
            a3.zero_()
            a4.zero_()

            # fill with nested list
            a1.fill_(fill_list2)
            a2.fill_(fill_list2)
            a3.fill_(fill_list2)
            a4.fill_(fill_list2)

            assert_np_equal(a1.numpy(), expected1)
            assert_np_equal(a2.numpy(), expected2)
            assert_np_equal(a3.numpy(), expected3)
            assert_np_equal(a4.numpy(), expected4)

            # clear
            a1.zero_()
            a2.zero_()
            a3.zero_()
            a4.zero_()

            # fill with mat instance
            a1.fill_(fill_mat)
            a2.fill_(fill_mat)
            a3.fill_(fill_mat)
            a4.fill_(fill_mat)

            assert_np_equal(a1.numpy(), expected1)
            assert_np_equal(a2.numpy(), expected2)
            assert_np_equal(a3.numpy(), expected3)
            assert_np_equal(a4.numpy(), expected4)


@wp.struct
class FillStruct:
    # scalar members (make sure to test float16)
    i1: wp.int8
    i2: wp.int16
    i4: wp.int32
    i8: wp.int64
    f2: wp.float16
    f4: wp.float32
    f8: wp.float16
    # vector members (make sure to test vectors of float16)
    v2: wp.types.vector(2, wp.int64)
    v3: wp.types.vector(3, wp.float32)
    v4: wp.types.vector(4, wp.float16)
    v5: wp.types.vector(5, wp.uint8)
    # matrix members (make sure to test matrices of float16)
    m2: wp.types.matrix((2, 2), wp.float64)
    m3: wp.types.matrix((3, 3), wp.int32)
    m4: wp.types.matrix((4, 4), wp.float16)
    m5: wp.types.matrix((5, 5), wp.int8)
    # arrays
    a1: wp.array[float]
    a2: wp.array2d[float]
    a3: wp.array3d[float]
    a4: wp.array4d[float]


def test_fill_struct(test, device):
    dim_x = 4

    nptype = FillStruct.numpy_dtype()

    a1 = wp.zeros(dim_x, dtype=FillStruct, device=device)
    a2 = wp.zeros((dim_x, dim_x), dtype=FillStruct, device=device)
    a3 = wp.zeros((dim_x, dim_x, dim_x), dtype=FillStruct, device=device)
    a4 = wp.zeros((dim_x, dim_x, dim_x, dim_x), dtype=FillStruct, device=device)

    assert_np_equal(a1.numpy(), np.zeros(a1.shape, dtype=nptype))
    assert_np_equal(a2.numpy(), np.zeros(a2.shape, dtype=nptype))
    assert_np_equal(a3.numpy(), np.zeros(a3.shape, dtype=nptype))
    assert_np_equal(a4.numpy(), np.zeros(a4.shape, dtype=nptype))

    s = FillStruct()

    # fill with default struct value (should be all zeros)
    a1.fill_(s)
    a2.fill_(s)
    a3.fill_(s)
    a4.fill_(s)

    assert_np_equal(a1.numpy(), np.zeros(a1.shape, dtype=nptype))
    assert_np_equal(a2.numpy(), np.zeros(a2.shape, dtype=nptype))
    assert_np_equal(a3.numpy(), np.zeros(a3.shape, dtype=nptype))
    assert_np_equal(a4.numpy(), np.zeros(a4.shape, dtype=nptype))

    # scalars
    s.i1 = -17
    s.i2 = 42
    s.i4 = 99
    s.i8 = 101
    s.f2 = -1.25
    s.f4 = 13.37
    s.f8 = 0.125
    # vectors
    s.v2 = [21, 22]
    s.v3 = [31, 32, 33]
    s.v4 = [41, 42, 43, 44]
    s.v5 = [51, 52, 53, 54, 55]
    # matrices
    s.m2 = [[61, 62]] * 2
    s.m3 = [[71, 72, 73]] * 3
    s.m4 = [[81, 82, 83, 84]] * 4
    s.m5 = [[91, 92, 93, 94, 95]] * 5
    # arrays
    s.a1 = wp.zeros((2,) * 1, dtype=float, device=device)
    s.a2 = wp.zeros((2,) * 2, dtype=float, device=device)
    s.a3 = wp.zeros((2,) * 3, dtype=float, device=device)
    s.a4 = wp.zeros((2,) * 4, dtype=float, device=device)

    # fill with custom struct value
    a1.fill_(s)
    a2.fill_(s)
    a3.fill_(s)
    a4.fill_(s)

    ns = s.numpy_value()

    expected1 = np.empty(a1.shape, dtype=nptype)
    expected2 = np.empty(a2.shape, dtype=nptype)
    expected3 = np.empty(a3.shape, dtype=nptype)
    expected4 = np.empty(a4.shape, dtype=nptype)

    expected1.fill(ns)
    expected2.fill(ns)
    expected3.fill(ns)
    expected4.fill(ns)

    assert_np_equal(a1.numpy(), expected1)
    assert_np_equal(a2.numpy(), expected2)
    assert_np_equal(a3.numpy(), expected3)
    assert_np_equal(a4.numpy(), expected4)

    # test clearing
    a1.zero_()
    a2.zero_()
    a3.zero_()
    a4.zero_()

    assert_np_equal(a1.numpy(), np.zeros(a1.shape, dtype=nptype))
    assert_np_equal(a2.numpy(), np.zeros(a2.shape, dtype=nptype))
    assert_np_equal(a3.numpy(), np.zeros(a3.shape, dtype=nptype))
    assert_np_equal(a4.numpy(), np.zeros(a4.shape, dtype=nptype))


def test_fill_slices(test, device):
    """Test filling and zeroing noncontiguous array slices.

    A representative data type is sufficient because other tests cover vectors,
    matrices, and structs.
    """

    dim_x = 8

    for nptype, wptype in wp._src.types.np_dtype_to_warp_type.items():
        a1 = wp.zeros(dim_x, dtype=wptype, device=device)
        a2 = wp.zeros((dim_x, dim_x), dtype=wptype, device=device)
        a3 = wp.zeros((dim_x, dim_x, dim_x), dtype=wptype, device=device)
        a4 = wp.zeros((dim_x, dim_x, dim_x, dim_x), dtype=wptype, device=device)

        assert_np_equal(a1.numpy(), np.zeros(a1.shape, dtype=nptype))
        assert_np_equal(a2.numpy(), np.zeros(a2.shape, dtype=nptype))
        assert_np_equal(a3.numpy(), np.zeros(a3.shape, dtype=nptype))
        assert_np_equal(a4.numpy(), np.zeros(a4.shape, dtype=nptype))

        # partition each array into even and odd slices
        a1a = a1[::2]
        a1b = a1[1::2]
        a2a = a2[::2]
        a2b = a2[1::2]
        a3a = a3[::2]
        a3b = a3[1::2]
        a4a = a4[::2]
        a4b = a4[1::2]

        # fill even slices
        fill_a = 17
        a1a.fill_(fill_a)
        a2a.fill_(fill_a)
        a3a.fill_(fill_a)
        a4a.fill_(fill_a)

        # ensure filled slices are correct
        assert_np_equal(a1a.numpy(), np.full(a1a.shape, fill_a, dtype=nptype))
        assert_np_equal(a2a.numpy(), np.full(a2a.shape, fill_a, dtype=nptype))
        assert_np_equal(a3a.numpy(), np.full(a3a.shape, fill_a, dtype=nptype))
        assert_np_equal(a4a.numpy(), np.full(a4a.shape, fill_a, dtype=nptype))

        # ensure unfilled slices are unaffected
        assert_np_equal(a1b.numpy(), np.zeros(a1b.shape, dtype=nptype))
        assert_np_equal(a2b.numpy(), np.zeros(a2b.shape, dtype=nptype))
        assert_np_equal(a3b.numpy(), np.zeros(a3b.shape, dtype=nptype))
        assert_np_equal(a4b.numpy(), np.zeros(a4b.shape, dtype=nptype))

        # fill odd slices
        fill_b = 42
        a1b.fill_(fill_b)
        a2b.fill_(fill_b)
        a3b.fill_(fill_b)
        a4b.fill_(fill_b)

        # ensure filled slices are correct
        assert_np_equal(a1b.numpy(), np.full(a1b.shape, fill_b, dtype=nptype))
        assert_np_equal(a2b.numpy(), np.full(a2b.shape, fill_b, dtype=nptype))
        assert_np_equal(a3b.numpy(), np.full(a3b.shape, fill_b, dtype=nptype))
        assert_np_equal(a4b.numpy(), np.full(a4b.shape, fill_b, dtype=nptype))

        # ensure unfilled slices are unaffected
        assert_np_equal(a1a.numpy(), np.full(a1a.shape, fill_a, dtype=nptype))
        assert_np_equal(a2a.numpy(), np.full(a2a.shape, fill_a, dtype=nptype))
        assert_np_equal(a3a.numpy(), np.full(a3a.shape, fill_a, dtype=nptype))
        assert_np_equal(a4a.numpy(), np.full(a4a.shape, fill_a, dtype=nptype))

        # clear even slices
        a1a.zero_()
        a2a.zero_()
        a3a.zero_()
        a4a.zero_()

        # ensure cleared slices are correct
        assert_np_equal(a1a.numpy(), np.zeros(a1a.shape, dtype=nptype))
        assert_np_equal(a2a.numpy(), np.zeros(a2a.shape, dtype=nptype))
        assert_np_equal(a3a.numpy(), np.zeros(a3a.shape, dtype=nptype))
        assert_np_equal(a4a.numpy(), np.zeros(a4a.shape, dtype=nptype))

        # ensure uncleared slices are unaffected
        assert_np_equal(a1b.numpy(), np.full(a1b.shape, fill_b, dtype=nptype))
        assert_np_equal(a2b.numpy(), np.full(a2b.shape, fill_b, dtype=nptype))
        assert_np_equal(a3b.numpy(), np.full(a3b.shape, fill_b, dtype=nptype))
        assert_np_equal(a4b.numpy(), np.full(a4b.shape, fill_b, dtype=nptype))

        # re-fill even slices
        a1a.fill_(fill_a)
        a2a.fill_(fill_a)
        a3a.fill_(fill_a)
        a4a.fill_(fill_a)

        # clear odd slices
        a1b.zero_()
        a2b.zero_()
        a3b.zero_()
        a4b.zero_()

        # ensure cleared slices are correct
        assert_np_equal(a1b.numpy(), np.zeros(a1b.shape, dtype=nptype))
        assert_np_equal(a2b.numpy(), np.zeros(a2b.shape, dtype=nptype))
        assert_np_equal(a3b.numpy(), np.zeros(a3b.shape, dtype=nptype))
        assert_np_equal(a4b.numpy(), np.zeros(a4b.shape, dtype=nptype))

        # ensure uncleared slices are unaffected
        assert_np_equal(a1a.numpy(), np.full(a1a.shape, fill_a, dtype=nptype))
        assert_np_equal(a2a.numpy(), np.full(a2a.shape, fill_a, dtype=nptype))
        assert_np_equal(a3a.numpy(), np.full(a3a.shape, fill_a, dtype=nptype))
        assert_np_equal(a4a.numpy(), np.full(a4a.shape, fill_a, dtype=nptype))


def test_full_scalar(test, device):
    dim = 4

    for ndim in range(1, 5):
        shape = (dim,) * ndim

        for nptype, wptype in wp._src.types.np_dtype_to_warp_type.items():
            # fill with int value and specific dtype
            fill_value = 42
            a = wp.full(shape, fill_value, dtype=wptype, device=device)
            na = a.numpy()

            test.assertEqual(a.shape, shape)
            test.assertEqual(a.dtype, wptype)
            test.assertEqual(na.shape, shape)
            test.assertEqual(na.dtype, nptype)
            assert_np_equal(na, np.full(shape, fill_value, dtype=nptype))

            if wptype in wp._src.types.float_types:
                # fill with float value and specific dtype
                fill_value = 13.37
                a = wp.full(shape, fill_value, dtype=wptype, device=device)
                na = a.numpy()

                test.assertEqual(a.shape, shape)
                test.assertEqual(a.dtype, wptype)
                test.assertEqual(na.shape, shape)
                test.assertEqual(na.dtype, nptype)
                assert_np_equal(na, np.full(shape, fill_value, dtype=nptype))

        # fill with int value and automatically inferred dtype
        fill_value = 42
        a = wp.full(shape, fill_value, device=device)
        na = a.numpy()

        test.assertEqual(a.shape, shape)
        test.assertEqual(a.dtype, wp.int32)
        test.assertEqual(na.shape, shape)
        test.assertEqual(na.dtype, np.int32)
        assert_np_equal(na, np.full(shape, fill_value, dtype=np.int32))

        # fill with float value and automatically inferred dtype
        fill_value = 13.37
        a = wp.full(shape, fill_value, device=device)
        na = a.numpy()

        test.assertEqual(a.shape, shape)
        test.assertEqual(a.dtype, wp.float32)
        test.assertEqual(na.shape, shape)
        test.assertEqual(na.dtype, np.float32)
        assert_np_equal(na, np.full(shape, fill_value, dtype=np.float32))


def test_full_vector(test, device):
    dim = 4

    for ndim in range(1, 5):
        shape = (dim,) * ndim

        # full from scalar
        for veclen in [2, 3, 4, 5]:
            npshape = (*shape, veclen)

            for nptype, wptype in wp._src.types.np_dtype_to_warp_type.items():
                vectype = wp.types.vector(veclen, wptype)

                # fill with scalar int value and specific dtype
                fill_value = 42
                a = wp.full(shape, fill_value, dtype=vectype, device=device)
                na = a.numpy()

                test.assertEqual(a.shape, shape)
                test.assertEqual(a.dtype, vectype)
                test.assertEqual(na.shape, npshape)
                test.assertEqual(na.dtype, nptype)
                assert_np_equal(na, np.full(a.size * veclen, fill_value, dtype=nptype).reshape(npshape))

                if wptype in wp._src.types.float_types:
                    # fill with scalar float value and specific dtype
                    fill_value = 13.37
                    a = wp.full(shape, fill_value, dtype=vectype, device=device)
                    na = a.numpy()

                    test.assertEqual(a.shape, shape)
                    test.assertEqual(a.dtype, vectype)
                    test.assertEqual(na.shape, npshape)
                    test.assertEqual(na.dtype, nptype)
                    assert_np_equal(na, np.full(a.size * veclen, fill_value, dtype=nptype).reshape(npshape))

                # fill with vector value and specific dtype
                fill_vec = vectype(42)
                a = wp.full(shape, fill_vec, dtype=vectype, device=device)
                na = a.numpy()

                test.assertEqual(a.shape, shape)
                test.assertEqual(a.dtype, vectype)
                test.assertEqual(na.shape, npshape)
                test.assertEqual(na.dtype, nptype)
                assert_np_equal(na, np.full(a.size * veclen, 42, dtype=nptype).reshape(npshape))

                # fill with vector value and automatically inferred dtype
                a = wp.full(shape, fill_vec, device=device)
                na = a.numpy()

                test.assertEqual(a.shape, shape)
                test.assertEqual(a.dtype, vectype)
                test.assertEqual(na.shape, npshape)
                test.assertEqual(na.dtype, nptype)
                assert_np_equal(na, np.full(a.size * veclen, 42, dtype=nptype).reshape(npshape))

        fill_lists = [
            [17, 42],
            [17, 42, 99],
            [17, 42, 99, 101],
            [17, 42, 99, 101, 127],
        ]

        # full from list and numpy array
        for fill_list in fill_lists:
            veclen = len(fill_list)
            npshape = (*shape, veclen)

            for nptype, wptype in wp._src.types.np_dtype_to_warp_type.items():
                vectype = wp.types.vector(veclen, wptype)

                # fill with list and specific dtype
                a = wp.full(shape, fill_list, dtype=vectype, device=device)
                na = a.numpy()

                test.assertEqual(a.shape, shape)
                test.assertEqual(a.dtype, vectype)
                test.assertEqual(na.shape, npshape)
                test.assertEqual(na.dtype, nptype)

                expected = np.tile(np.array(fill_list, dtype=nptype), a.size).reshape(npshape)
                assert_np_equal(na, expected)

                fill_arr = np.array(fill_list, dtype=nptype)

                # fill with numpy array and specific dtype
                a = wp.full(shape, fill_arr, dtype=vectype, device=device)
                na = a.numpy()

                test.assertEqual(a.shape, shape)
                test.assertEqual(a.dtype, vectype)
                test.assertEqual(na.shape, npshape)
                test.assertEqual(na.dtype, nptype)
                assert_np_equal(na, expected)

                # fill with numpy array and automatically infer dtype
                a = wp.full(shape, fill_arr, device=device)
                na = a.numpy()

                test.assertEqual(a.shape, shape)
                test.assertTrue(wp.types.types_equal(a.dtype, vectype))
                test.assertEqual(na.shape, npshape)
                test.assertEqual(na.dtype, nptype)
                assert_np_equal(na, expected)

            # fill with list and automatically infer dtype
            a = wp.full(shape, fill_list, device=device)
            na = a.numpy()

            test.assertEqual(a.shape, shape)

            # check that the inferred dtype is a vector
            # Note that we cannot guarantee the scalar type, because it depends on numpy and may vary by platform
            # (e.g. int64 on Linux and int32 on Windows).
            test.assertEqual(a.dtype._wp_generic_type_str_, "vec_t")
            test.assertEqual(a.dtype._length_, veclen)

            expected = np.tile(np.array(fill_list), a.size).reshape(npshape)
            assert_np_equal(na, expected)


def test_full_matrix(test, device):
    dim = 4

    for ndim in range(1, 5):
        shape = (dim,) * ndim

        for nptype, wptype in wp._src.types.np_dtype_to_warp_type.items():
            matrix_types = [
                # square matrices
                wp.types.matrix((2, 2), wptype),
                wp.types.matrix((3, 3), wptype),
                wp.types.matrix((4, 4), wptype),
                wp.types.matrix((5, 5), wptype),
                # non-square matrices
                wp.types.matrix((2, 3), wptype),
                wp.types.matrix((3, 2), wptype),
                wp.types.matrix((3, 4), wptype),
                wp.types.matrix((4, 3), wptype),
            ]

            for mattype in matrix_types:
                npshape = (*shape, *mattype._shape_)

                # fill with scalar int value and specific dtype
                fill_value = 42
                a = wp.full(shape, fill_value, dtype=mattype, device=device)
                na = a.numpy()

                test.assertEqual(a.shape, shape)
                test.assertEqual(a.dtype, mattype)
                test.assertEqual(na.shape, npshape)
                test.assertEqual(na.dtype, nptype)
                assert_np_equal(na, np.full(a.size * mattype._length_, fill_value, dtype=nptype).reshape(npshape))

                if wptype in wp._src.types.float_types:
                    # fill with scalar float value and specific dtype
                    fill_value = 13.37
                    a = wp.full(shape, fill_value, dtype=mattype, device=device)
                    na = a.numpy()

                    test.assertEqual(a.shape, shape)
                    test.assertEqual(a.dtype, mattype)
                    test.assertEqual(na.shape, npshape)
                    test.assertEqual(na.dtype, nptype)
                    assert_np_equal(na, np.full(a.size * mattype._length_, fill_value, dtype=nptype).reshape(npshape))

                # fill with matrix value and specific dtype
                fill_mat = mattype(42)
                a = wp.full(shape, fill_mat, dtype=mattype, device=device)
                na = a.numpy()

                test.assertEqual(a.shape, shape)
                test.assertEqual(a.dtype, mattype)
                test.assertEqual(na.shape, npshape)
                test.assertEqual(na.dtype, nptype)
                assert_np_equal(na, np.full(a.size * mattype._length_, 42, dtype=nptype).reshape(npshape))

                # fill with matrix value and automatically inferred dtype
                fill_mat = mattype(42)
                a = wp.full(shape, fill_mat, device=device)
                na = a.numpy()

                test.assertEqual(a.shape, shape)
                test.assertEqual(a.dtype, mattype)
                test.assertEqual(na.shape, npshape)
                test.assertEqual(na.dtype, nptype)
                assert_np_equal(na, np.full(a.size * mattype._length_, 42, dtype=nptype).reshape(npshape))

                # fill with 1d numpy array and specific dtype
                if wptype != wp.bool:
                    fill_arr1d = np.arange(mattype._length_, dtype=nptype)
                else:
                    fill_arr1d = np.ones(mattype._length_, dtype=nptype)
                a = wp.full(shape, fill_arr1d, dtype=mattype, device=device)
                na = a.numpy()

                test.assertEqual(a.shape, shape)
                test.assertEqual(a.dtype, mattype)
                test.assertEqual(na.shape, npshape)
                test.assertEqual(na.dtype, nptype)

                expected = np.tile(fill_arr1d, a.size).reshape(npshape)
                assert_np_equal(na, expected)

                # fill with 2d numpy array and specific dtype
                fill_arr2d = fill_arr1d.reshape(mattype._shape_)
                a = wp.full(shape, fill_arr2d, dtype=mattype, device=device)
                na = a.numpy()

                test.assertEqual(a.shape, shape)
                test.assertEqual(a.dtype, mattype)
                test.assertEqual(na.shape, npshape)
                test.assertEqual(na.dtype, nptype)
                assert_np_equal(na, expected)

                # fill with 2d numpy array and automatically infer dtype
                a = wp.full(shape, fill_arr2d, device=device)
                na = a.numpy()

                test.assertEqual(a.shape, shape)
                test.assertTrue(wp.types.types_equal(a.dtype, mattype))
                test.assertEqual(na.shape, npshape)
                test.assertEqual(na.dtype, nptype)
                assert_np_equal(na, expected)

                # fill with flat list and specific dtype
                fill_list1d = list(fill_arr1d)
                a = wp.full(shape, fill_list1d, dtype=mattype, device=device)
                na = a.numpy()

                test.assertEqual(a.shape, shape)
                test.assertEqual(a.dtype, mattype)
                test.assertEqual(na.shape, npshape)
                test.assertEqual(na.dtype, nptype)
                assert_np_equal(na, expected)

                # fill with nested list and specific dtype
                fill_list2d = [list(row) for row in fill_arr2d]
                a = wp.full(shape, fill_list2d, dtype=mattype, device=device)
                na = a.numpy()

                test.assertEqual(a.shape, shape)
                test.assertEqual(a.dtype, mattype)
                test.assertEqual(na.shape, npshape)
                test.assertEqual(na.dtype, nptype)
                assert_np_equal(na, expected)

        mat_lists = [
            # square matrices
            [[1, 2], [3, 4]],
            [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
            [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]],
            # non-square matrices
            [[1, 2, 3, 4], [5, 6, 7, 8]],
            [[1, 2], [3, 4], [5, 6], [7, 8]],
        ]

        # fill with nested lists and automatically infer dtype
        for fill_list in mat_lists:
            num_rows = len(fill_list)
            num_cols = len(fill_list[0])
            npshape = (*shape, num_rows, num_cols)

            a = wp.full(shape, fill_list, device=device)
            na = a.numpy()

            test.assertEqual(a.shape, shape)

            # check that the inferred dtype is a correctly shaped matrix
            # Note that we cannot guarantee the scalar type, because it depends on numpy and may vary by platform
            # (e.g. int64 on Linux and int32 on Windows).
            test.assertEqual(a.dtype._wp_generic_type_str_, "mat_t")
            test.assertEqual(a.dtype._shape_, (num_rows, num_cols))

            expected = np.tile(np.array(fill_list).flatten(), a.size).reshape(npshape)
            assert_np_equal(na, expected)


def test_full_struct(test, device):
    dim = 4

    for ndim in range(1, 5):
        shape = (dim,) * ndim

        s = FillStruct()

        # fill with default struct (should be zeros)
        a = wp.full(shape, s, dtype=FillStruct, device=device)
        na = a.numpy()

        test.assertEqual(a.shape, shape)
        test.assertEqual(a.dtype, FillStruct)
        test.assertEqual(na.shape, shape)
        test.assertEqual(na.dtype, FillStruct.numpy_dtype())
        assert_np_equal(na, np.zeros(a.shape, dtype=FillStruct.numpy_dtype()))

        # scalars
        s.i1 = -17
        s.i2 = 42
        s.i4 = 99
        s.i8 = 101
        s.f2 = -1.25
        s.f4 = 13.37
        s.f8 = 0.125
        # vectors
        s.v2 = [21, 22]
        s.v3 = [31, 32, 33]
        s.v4 = [41, 42, 43, 44]
        s.v5 = [51, 52, 53, 54, 55]
        # matrices
        s.m2 = [[61, 62]] * 2
        s.m3 = [[71, 72, 73]] * 3
        s.m4 = [[81, 82, 83, 84]] * 4
        s.m5 = [[91, 92, 93, 94, 95]] * 5
        # arrays
        s.a1 = wp.zeros((2,) * 1, dtype=float, device=device)
        s.a2 = wp.zeros((2,) * 2, dtype=float, device=device)
        s.a3 = wp.zeros((2,) * 3, dtype=float, device=device)
        s.a4 = wp.zeros((2,) * 4, dtype=float, device=device)

        # fill with initialized struct and explicit dtype
        a = wp.full(shape, s, dtype=FillStruct, device=device)
        na = a.numpy()

        test.assertEqual(a.shape, shape)
        test.assertEqual(a.dtype, FillStruct)
        test.assertEqual(na.shape, shape)
        test.assertEqual(na.dtype, FillStruct.numpy_dtype())

        expected = np.empty(shape, dtype=FillStruct.numpy_dtype())
        expected.fill(s.numpy_value())
        assert_np_equal(na, expected)

        # fill with initialized struct and automatically inferred dtype
        a = wp.full(shape, s, device=device)
        na = a.numpy()

        test.assertEqual(a.shape, shape)
        test.assertEqual(a.dtype, FillStruct)
        test.assertEqual(na.shape, shape)
        test.assertEqual(na.dtype, FillStruct.numpy_dtype())
        assert_np_equal(na, expected)


def test_ones_scalar(test, device):
    dim = 4

    for ndim in range(1, 5):
        shape = (dim,) * ndim

        for nptype, wptype in wp._src.types.np_dtype_to_warp_type.items():
            a = wp.ones(shape, dtype=wptype, device=device)
            na = a.numpy()

            test.assertEqual(a.shape, shape)
            test.assertEqual(a.dtype, wptype)
            test.assertEqual(na.shape, shape)
            test.assertEqual(na.dtype, nptype)
            assert_np_equal(na, np.ones(shape, dtype=nptype))


def test_ones_vector(test, device):
    dim = 4

    for ndim in range(1, 5):
        shape = (dim,) * ndim

        for veclen in [2, 3, 4, 5]:
            npshape = (*shape, veclen)

            for nptype, wptype in wp._src.types.np_dtype_to_warp_type.items():
                vectype = wp.types.vector(veclen, wptype)

                a = wp.ones(shape, dtype=vectype, device=device)
                na = a.numpy()

                test.assertEqual(a.shape, shape)
                test.assertEqual(a.dtype, vectype)
                test.assertEqual(na.shape, npshape)
                test.assertEqual(na.dtype, nptype)
                assert_np_equal(na, np.ones(npshape, dtype=nptype))


def test_ones_matrix(test, device):
    dim = 4

    for ndim in range(1, 5):
        shape = (dim,) * ndim

        for nptype, wptype in wp._src.types.np_dtype_to_warp_type.items():
            matrix_types = [
                # square matrices
                wp.types.matrix((2, 2), wptype),
                wp.types.matrix((3, 3), wptype),
                wp.types.matrix((4, 4), wptype),
                wp.types.matrix((5, 5), wptype),
                # non-square matrices
                wp.types.matrix((2, 3), wptype),
                wp.types.matrix((3, 2), wptype),
                wp.types.matrix((3, 4), wptype),
                wp.types.matrix((4, 3), wptype),
            ]

            for mattype in matrix_types:
                npshape = (*shape, *mattype._shape_)

                a = wp.ones(shape, dtype=mattype, device=device)
                na = a.numpy()

                test.assertEqual(a.shape, shape)
                test.assertEqual(a.dtype, mattype)
                test.assertEqual(na.shape, npshape)
                test.assertEqual(na.dtype, nptype)
                assert_np_equal(na, np.ones(npshape, dtype=nptype))


def test_ones_like_scalar(test, device):
    dim = 4

    for ndim in range(1, 5):
        shape = (dim,) * ndim

        for nptype, wptype in wp._src.types.np_dtype_to_warp_type.items():
            # source array
            a = wp.zeros(shape, dtype=wptype, device=device)
            na = a.numpy()
            test.assertEqual(a.shape, shape)
            test.assertEqual(a.dtype, wptype)
            test.assertEqual(na.shape, shape)
            test.assertEqual(na.dtype, nptype)
            assert_np_equal(na, np.zeros(shape, dtype=nptype))

            # ones array
            b = wp.ones_like(a)
            nb = b.numpy()
            test.assertEqual(b.shape, shape)
            test.assertEqual(b.dtype, wptype)
            test.assertEqual(nb.shape, shape)
            test.assertEqual(nb.dtype, nptype)
            assert_np_equal(nb, np.ones(shape, dtype=nptype))


def test_ones_like_vector(test, device):
    dim = 4

    for ndim in range(1, 5):
        shape = (dim,) * ndim

        for veclen in [2, 3, 4, 5]:
            npshape = (*shape, veclen)

            for nptype, wptype in wp._src.types.np_dtype_to_warp_type.items():
                vectype = wp.types.vector(veclen, wptype)

                # source array
                a = wp.zeros(shape, dtype=vectype, device=device)
                na = a.numpy()
                test.assertEqual(a.shape, shape)
                test.assertEqual(a.dtype, vectype)
                test.assertEqual(na.shape, npshape)
                test.assertEqual(na.dtype, nptype)
                assert_np_equal(na, np.zeros(npshape, dtype=nptype))

                # ones array
                b = wp.ones_like(a)
                nb = b.numpy()
                test.assertEqual(b.shape, shape)
                test.assertEqual(b.dtype, vectype)
                test.assertEqual(nb.shape, npshape)
                test.assertEqual(nb.dtype, nptype)
                assert_np_equal(nb, np.ones(npshape, dtype=nptype))


def test_ones_like_matrix(test, device):
    dim = 4

    for ndim in range(1, 5):
        shape = (dim,) * ndim

        for nptype, wptype in wp._src.types.np_dtype_to_warp_type.items():
            matrix_types = [
                # square matrices
                wp.types.matrix((2, 2), wptype),
                wp.types.matrix((3, 3), wptype),
                wp.types.matrix((4, 4), wptype),
                wp.types.matrix((5, 5), wptype),
                # non-square matrices
                wp.types.matrix((2, 3), wptype),
                wp.types.matrix((3, 2), wptype),
                wp.types.matrix((3, 4), wptype),
                wp.types.matrix((4, 3), wptype),
            ]

            for mattype in matrix_types:
                npshape = (*shape, *mattype._shape_)

                # source array
                a = wp.zeros(shape, dtype=mattype, device=device)
                na = a.numpy()
                test.assertEqual(a.shape, shape)
                test.assertEqual(a.dtype, mattype)
                test.assertEqual(na.shape, npshape)
                test.assertEqual(na.dtype, nptype)
                assert_np_equal(na, np.zeros(npshape, dtype=nptype))

                # ones array
                b = wp.ones_like(a)
                nb = b.numpy()
                test.assertEqual(b.shape, shape)
                test.assertEqual(b.dtype, mattype)
                test.assertEqual(nb.shape, npshape)
                test.assertEqual(nb.dtype, nptype)
                assert_np_equal(nb, np.ones(npshape, dtype=nptype))


def test_round_trip(test, device):
    rng = np.random.default_rng(123)
    dim_x = 4

    for nptype, wptype in wp._src.types.np_dtype_to_warp_type.items():
        a_np = rng.standard_normal(size=dim_x).astype(nptype)
        a = wp.array(a_np, device=device)
        test.assertEqual(a.dtype, wptype)

        assert_np_equal(a.numpy(), a_np)

        v_np = rng.standard_normal(size=(dim_x, 3)).astype(nptype)
        v = wp.array(v_np, dtype=wp.types.vector(3, wptype), device=device)

        assert_np_equal(v.numpy(), v_np)


def test_empty_array(test, device):
    """Test common operations on empty arrays."""

    def test_empty_ops(ndim, nrows, ncols, wptype, nptype):
        shape = (0,) * ndim
        dtype_shape = ()

        if wptype in wp._src.types.scalar_types:
            # scalar, vector, or matrix
            if ncols > 0:
                if nrows > 0:
                    wptype = wp.types.matrix((nrows, ncols), wptype)
                else:
                    wptype = wp.types.vector(ncols, wptype)
                dtype_shape = wptype._shape_
            fill_value = wptype(42)
        else:
            # struct
            fill_value = wptype()

        # create a zero-sized array
        a = wp.empty(shape, dtype=wptype, device=device, requires_grad=True)

        test.assertEqual(a.ptr, None)
        test.assertEqual(a.size, 0)
        test.assertEqual(a.shape, shape)
        test.assertEqual(a.grad.ptr, None)
        test.assertEqual(a.grad.size, 0)
        test.assertEqual(a.grad.shape, shape)

        # all of these methods should succeed with zero-sized arrays
        a.zero_()
        a.fill_(fill_value)
        b = a.flatten()
        b = a.reshape((0,))
        b = a.transpose()
        b = a.contiguous()

        b = wp.empty_like(a)
        b = wp.zeros_like(a)
        b = wp.full_like(a, fill_value)
        b = wp.clone(a)

        wp.copy(a, b)
        a.assign(b)

        na = a.numpy()
        test.assertEqual(na.size, 0)
        test.assertEqual(na.shape, (*shape, *dtype_shape))
        test.assertEqual(na.dtype, nptype)

        test.assertEqual(a.list(), [])

    for ndim in range(1, 5):
        # test with scalars, vectors, and matrices
        for nptype, wptype in wp._src.types.np_dtype_to_warp_type.items():
            # scalars
            test_empty_ops(ndim, 0, 0, wptype, nptype)

            for ncols in [2, 3, 4, 5]:
                # vectors
                test_empty_ops(ndim, 0, ncols, wptype, nptype)
                # square matrices
                test_empty_ops(ndim, ncols, ncols, wptype, nptype)

            # non-square matrices
            test_empty_ops(ndim, 2, 3, wptype, nptype)
            test_empty_ops(ndim, 3, 2, wptype, nptype)
            test_empty_ops(ndim, 3, 4, wptype, nptype)
            test_empty_ops(ndim, 4, 3, wptype, nptype)

        # test with structs
        test_empty_ops(ndim, 0, 0, FillStruct, FillStruct.numpy_dtype())


def test_empty_from_numpy(test, device):
    """Wrap an empty NumPy array as a Warp array."""

    def test_empty_from_data(ndim, nrows, ncols, wptype, nptype):
        shape = (0,) * ndim
        dtype_shape = ()

        if ncols > 0:
            if nrows > 0:
                wptype = wp.types.matrix((nrows, ncols), wptype)
            else:
                wptype = wp.types.vector(ncols, wptype)
            dtype_shape = wptype._shape_

        npshape = (*shape, *dtype_shape)

        na = np.empty(npshape, dtype=nptype)
        a = wp.array(na, dtype=wptype, device=device)
        test.assertEqual(a.size, 0)
        test.assertEqual(a.shape, shape)

    for ndim in range(1, 5):
        # test with scalars, vectors, and matrices
        for nptype, wptype in wp._src.types.np_dtype_to_warp_type.items():
            # scalars
            test_empty_from_data(ndim, 0, 0, wptype, nptype)

            for ncols in [2, 3, 4, 5]:
                # vectors
                test_empty_from_data(ndim, 0, ncols, wptype, nptype)
                # square matrices
                test_empty_from_data(ndim, ncols, ncols, wptype, nptype)

            # non-square matrices
            test_empty_from_data(ndim, 2, 3, wptype, nptype)
            test_empty_from_data(ndim, 3, 2, wptype, nptype)
            test_empty_from_data(ndim, 3, 4, wptype, nptype)
            test_empty_from_data(ndim, 4, 3, wptype, nptype)


def test_empty_from_list(test, device):
    """Create a Warp array from an empty Python list."""

    def test_empty_from_data(nrows, ncols, wptype):
        if ncols > 0:
            if nrows > 0:
                wptype = wp.types.matrix((nrows, ncols), wptype)
            else:
                wptype = wp.types.vector(ncols, wptype)

        a = wp.array([], dtype=wptype, device=device)
        test.assertEqual(a.size, 0)
        test.assertEqual(a.shape, (0,))

    # test with scalars, vectors, and matrices
    for wptype in wp._src.types.scalar_types:
        # scalars
        test_empty_from_data(0, 0, wptype)

        for ncols in [2, 3, 4, 5]:
            # vectors
            test_empty_from_data(0, ncols, wptype)
            # square matrices
            test_empty_from_data(ncols, ncols, wptype)

        # non-square matrices
        test_empty_from_data(2, 3, wptype)
        test_empty_from_data(3, 2, wptype)
        test_empty_from_data(3, 4, wptype)
        test_empty_from_data(4, 3, wptype)


def test_to_list_scalar(test, device):
    dim = 3
    fill_value = 42

    for ndim in range(1, 5):
        shape = (dim,) * ndim

        for wptype in wp._src.types.scalar_types:
            a = wp.full(shape, fill_value, dtype=wptype, device=device)
            l = a.list()

            test.assertEqual(len(l), a.size)
            test.assertTrue(all(x == fill_value for x in l))


def test_to_list_vector(test, device):
    dim = 3

    for ndim in range(1, 5):
        shape = (dim,) * ndim

        for veclen in [2, 3, 4, 5]:
            for wptype in wp._src.types.scalar_types:
                vectype = wp.types.vector(veclen, wptype)
                fill_value = vectype(42)

                a = wp.full(shape, fill_value, dtype=vectype, device=device)
                l = a.list()

                test.assertEqual(len(l), a.size)
                test.assertTrue(all(x == fill_value for x in l))

                # Verify that elements are Warp vector instances, not NumPy arrays
                test.assertIsInstance(l[0], vectype, f"Expected {vectype} instance, got {type(l[0])}")
                # Verify it's a ctypes.Array (base class for Warp vectors)
                test.assertIsInstance(l[0], ctypes.Array, "Vector should be a ctypes.Array instance")


def test_to_list_matrix(test, device):
    dim = 3

    for ndim in range(1, 5):
        shape = (dim,) * ndim

        for wptype in wp._src.types.scalar_types:
            matrix_types = [
                # square matrices
                wp.types.matrix((2, 2), wptype),
                wp.types.matrix((3, 3), wptype),
                wp.types.matrix((4, 4), wptype),
                wp.types.matrix((5, 5), wptype),
                # non-square matrices
                wp.types.matrix((2, 3), wptype),
                wp.types.matrix((3, 2), wptype),
                wp.types.matrix((3, 4), wptype),
                wp.types.matrix((4, 3), wptype),
            ]

            for mattype in matrix_types:
                fill_value = mattype(42)

                a = wp.full(shape, fill_value, dtype=mattype, device=device)
                l = a.list()

                test.assertEqual(len(l), a.size)
                test.assertTrue(all(x == fill_value for x in l))

                # Verify that elements are Warp matrix instances
                test.assertIsInstance(l[0], mattype, f"Expected {mattype} instance, got {type(l[0])}")
                # Verify it's a ctypes.Array (base class for Warp matrices)
                test.assertIsInstance(l[0], ctypes.Array, "Matrix should be a ctypes.Array instance")


def test_to_list_struct(test, device):
    @wp.struct
    class Inner:
        h: wp.float16
        v: wp.vec3

    @wp.struct
    class ListStruct:
        i: int
        f: float
        h: wp.float16
        vi: wp.vec2i
        vf: wp.vec3f
        vh: wp.vec4h
        mi: wp.types.matrix((2, 2), int)
        mf: wp.types.matrix((3, 3), float)
        mh: wp.types.matrix((4, 4), wp.float16)
        inner: Inner
        a1: wp.array[int]
        a2: wp.array2d[float]
        a3: wp.array3d[wp.float16]
        bool: wp.bool

    dim = 3

    s = ListStruct()
    s.i = 42
    s.f = 2.5
    s.h = -1.25
    s.vi = wp.vec2i(1, 2)
    s.vf = wp.vec3f(0.1, 0.2, 0.3)
    s.vh = wp.vec4h(1.0, 2.0, 3.0, 4.0)
    s.mi = [[1, 2], [3, 4]]
    s.mf = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    s.mh = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]
    s.inner = Inner()
    s.inner.h = 1.5
    s.inner.v = [1, 2, 3]
    s.a1 = wp.empty(1, dtype=int, device=device)
    s.a2 = wp.empty((1, 1), dtype=float, device=device)
    s.a3 = wp.empty((1, 1, 1), dtype=wp.float16, device=device)
    s.bool = True

    for ndim in range(1, 5):
        shape = (dim,) * ndim

        a = wp.full(shape, s, dtype=ListStruct, device=device)
        l = a.list()

        for i in range(a.size):
            test.assertEqual(l[i].i, s.i)
            test.assertEqual(l[i].f, s.f)
            test.assertEqual(l[i].h, s.h)
            test.assertEqual(l[i].vi, s.vi)
            test.assertEqual(l[i].vf, s.vf)
            test.assertEqual(l[i].vh, s.vh)
            test.assertEqual(l[i].mi, s.mi)
            test.assertEqual(l[i].mf, s.mf)
            test.assertEqual(l[i].mh, s.mh)
            test.assertEqual(l[i].bool, s.bool)
            test.assertEqual(l[i].inner.h, s.inner.h)
            test.assertEqual(l[i].inner.v, s.inner.v)
            test.assertEqual(l[i].a1.dtype, s.a1.dtype)
            test.assertEqual(l[i].a1.ndim, s.a1.ndim)
            test.assertEqual(l[i].a2.dtype, s.a2.dtype)
            test.assertEqual(l[i].a2.ndim, s.a2.ndim)
            test.assertEqual(l[i].a3.dtype, s.a3.dtype)
            test.assertEqual(l[i].a3.ndim, s.a3.ndim)


def test_to_list_python_types(test, device):
    """Test that array.list() returns Python native types, not NumPy types."""
    # Test integer types
    a_int32 = wp.full((5,), 42, dtype=wp.int32, device=device)
    l_int32 = a_int32.list()
    for elem in l_int32:
        test.assertIsInstance(elem, int, f"Expected int, got {type(elem)}")
        test.assertNotIsInstance(elem, np.integer, f"Got NumPy type {type(elem)} instead of Python int")

    # Test float types
    a_float32 = wp.full((5,), 3.14, dtype=wp.float32, device=device)
    l_float32 = a_float32.list()
    for elem in l_float32:
        test.assertIsInstance(elem, float, f"Expected float, got {type(elem)}")
        test.assertNotIsInstance(elem, np.floating, f"Got NumPy type {type(elem)} instead of Python float")

    # Test bool type
    a_bool = wp.full((5,), True, dtype=wp.bool, device=device)
    l_bool = a_bool.list()
    for elem in l_bool:
        test.assertIsInstance(elem, bool, f"Expected bool, got {type(elem)}")
        test.assertNotIsInstance(elem, np.bool_, f"Got NumPy type {type(elem)} instead of Python bool")

    # Test multiple dimensions
    a_2d = wp.full((3, 4), 99, dtype=wp.int64, device=device)
    l_2d = a_2d.list()
    for elem in l_2d:
        test.assertIsInstance(elem, int, f"Expected int for 2D array, got {type(elem)}")
        test.assertNotIsInstance(elem, np.integer, f"Got NumPy type {type(elem)} for 2D array")


@wp.kernel
def kernel_array_to_bool(array_null: wp.array[float], array_valid: wp.array[float]):
    if not array_null:
        # always succeed
        wp.expect_eq(0, 0)
    else:
        # force failure
        wp.expect_eq(1, 2)

    if array_valid:
        # always succeed
        wp.expect_eq(0, 0)
    else:
        # force failure
        wp.expect_eq(1, 2)


def test_array_to_bool(test, device):
    arr = wp.zeros(8, dtype=float, device=device)

    wp.launch(kernel_array_to_bool, dim=1, inputs=[None, arr], device=device)


@wp.struct
class InputStruct:
    param1: int
    param2: float
    param3: wp.vec3
    param4: wp.array[float]


@wp.struct
class OutputStruct:
    param1: int
    param2: float
    param3: wp.vec3


@wp.kernel
def struct_array_kernel(inputs: wp.array[InputStruct], outputs: wp.array[OutputStruct]):
    tid = wp.tid()

    wp.expect_eq(inputs[tid].param1, tid)
    wp.expect_eq(inputs[tid].param2, float(tid * tid))

    wp.expect_eq(inputs[tid].param3[0], 1.0)
    wp.expect_eq(inputs[tid].param3[1], 2.0)
    wp.expect_eq(inputs[tid].param3[2], 3.0)

    wp.expect_eq(inputs[tid].param4[0], 1.0)
    wp.expect_eq(inputs[tid].param4[1], 2.0)
    wp.expect_eq(inputs[tid].param4[2], 3.0)

    o = OutputStruct()
    o.param1 = inputs[tid].param1
    o.param2 = inputs[tid].param2
    o.param3 = inputs[tid].param3

    outputs[tid] = o


def test_array_of_structs(test, device):
    num_items = 10

    l = []
    for i in range(num_items):
        s = InputStruct()
        s.param1 = i
        s.param2 = float(i * i)
        s.param3 = wp.vec3(1.0, 2.0, 3.0)
        s.param4 = wp.array([1.0, 2.0, 3.0], dtype=float, device=device)

        l.append(s)

    # initialize array from list of structs
    inputs = wp.array(l, dtype=InputStruct, device=device)
    outputs = wp.zeros(num_items, dtype=OutputStruct, device=device)

    # pass to our compute kernel
    wp.launch(struct_array_kernel, dim=num_items, inputs=[inputs, outputs], device=device)

    out_numpy = outputs.numpy()
    out_list = outputs.list()
    out_cptr = outputs.to("cpu").cptr()

    for i in range(num_items):
        test.assertEqual(out_numpy[i][0], l[i].param1)
        test.assertEqual(out_numpy[i][1], l[i].param2)
        assert_np_equal(out_numpy[i][2], np.array(l[i].param3))

        # test named slices of numpy structured array
        test.assertEqual(out_numpy["param1"][i], l[i].param1)
        test.assertEqual(out_numpy["param2"][i], l[i].param2)
        assert_np_equal(out_numpy["param3"][i], np.array(l[i].param3))

        test.assertEqual(out_list[i].param1, l[i].param1)
        test.assertEqual(out_list[i].param2, l[i].param2)
        test.assertEqual(out_list[i].param3, l[i].param3)

        test.assertEqual(out_cptr[i].param1, l[i].param1)
        test.assertEqual(out_cptr[i].param2, l[i].param2)
        test.assertEqual(out_cptr[i].param3, l[i].param3)


@wp.struct
class GradStruct:
    param1: int
    param2: float
    param3: wp.vec3


@wp.kernel
def test_array_of_structs_grad_kernel(inputs: wp.array[GradStruct], loss: wp.array[float]):
    tid = wp.tid()

    wp.atomic_add(loss, 0, inputs[tid].param2 * 2.0)


def test_array_of_structs_grad(test, device):
    num_items = 10

    l = []
    for i in range(num_items):
        g = GradStruct()
        g.param2 = float(i)

        l.append(g)

    a = wp.array(l, dtype=GradStruct, device=device, requires_grad=True)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch(test_array_of_structs_grad_kernel, dim=num_items, inputs=[a, loss], device=device)

    tape.backward(loss)

    grads = a.grad.numpy()
    assert_np_equal(grads["param2"], np.full(num_items, 2.0, dtype=np.float32))


@wp.struct
class NumpyStruct:
    x: int
    v: wp.vec3


def test_array_of_structs_from_numpy(test, device):
    num_items = 10

    na = np.zeros(num_items, dtype=NumpyStruct.numpy_dtype())
    na["x"] = 17
    na["v"] = (1, 2, 3)

    a = wp.array(data=na, dtype=NumpyStruct, device=device)

    assert_np_equal(a.numpy(), na)


def test_array_of_structs_roundtrip(test, device):
    num_items = 10

    value = NumpyStruct()
    value.x = 17
    value.v = wp.vec3(1.0, 2.0, 3.0)

    # create Warp structured array
    a = wp.full(num_items, value, device=device)

    # convert to NumPy structured array
    na = a.numpy()

    expected = np.zeros(num_items, dtype=NumpyStruct.numpy_dtype())
    expected["x"] = value.x
    expected["v"] = value.v

    assert_np_equal(na, expected)

    # modify a field
    na["x"] = 42

    # convert back to Warp array
    a = wp.from_numpy(na, NumpyStruct, device=device)

    expected["x"] = 42

    assert_np_equal(a.numpy(), expected)


def test_array_from_numpy(test, device):
    arr = np.array((1.0, 2.0, 3.0), dtype=float)

    result = wp.from_numpy(arr, device=device)
    expected = wp.array((1.0, 2.0, 3.0), dtype=wp.float32, shape=(3,))
    assert_np_equal(result.numpy(), expected.numpy())

    result = wp.from_numpy(arr, dtype=wp.vec3, device=device)
    expected = wp.array(((1.0, 2.0, 3.0),), dtype=wp.vec3, shape=(1,))
    assert_np_equal(result.numpy(), expected.numpy())

    # --------------------------------------------------------------------------

    arr = np.array(((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)), dtype=float)

    result = wp.from_numpy(arr, device=device)
    expected = wp.array(((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)), dtype=wp.vec3, shape=(2,))
    assert_np_equal(result.numpy(), expected.numpy())

    result = wp.from_numpy(arr, dtype=wp.float32, device=device)
    expected = wp.array(((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)), dtype=wp.float32, shape=(2, 3))
    assert_np_equal(result.numpy(), expected.numpy())

    result = wp.from_numpy(arr, dtype=wp.float32, shape=(6,), device=device)
    expected = wp.array((1.0, 2.0, 3.0, 4.0, 5.0, 6.0), dtype=wp.float32, shape=(6,))
    assert_np_equal(result.numpy(), expected.numpy())

    # --------------------------------------------------------------------------

    arr = np.array(
        (
            (
                (1.0, 2.0, 3.0, 4.0),
                (2.0, 3.0, 4.0, 5.0),
                (3.0, 4.0, 5.0, 6.0),
                (4.0, 5.0, 6.0, 7.0),
            ),
            (
                (2.0, 3.0, 4.0, 5.0),
                (3.0, 4.0, 5.0, 6.0),
                (4.0, 5.0, 6.0, 7.0),
                (5.0, 6.0, 7.0, 8.0),
            ),
        ),
        dtype=float,
    )

    result = wp.from_numpy(arr, device=device)
    expected = wp.array(
        (
            (
                (1.0, 2.0, 3.0, 4.0),
                (2.0, 3.0, 4.0, 5.0),
                (3.0, 4.0, 5.0, 6.0),
                (4.0, 5.0, 6.0, 7.0),
            ),
            (
                (2.0, 3.0, 4.0, 5.0),
                (3.0, 4.0, 5.0, 6.0),
                (4.0, 5.0, 6.0, 7.0),
                (5.0, 6.0, 7.0, 8.0),
            ),
        ),
        dtype=wp.mat44,
        shape=(2,),
    )
    assert_np_equal(result.numpy(), expected.numpy())

    result = wp.from_numpy(arr, dtype=wp.float32, device=device)
    expected = wp.array(
        (
            (
                (1.0, 2.0, 3.0, 4.0),
                (2.0, 3.0, 4.0, 5.0),
                (3.0, 4.0, 5.0, 6.0),
                (4.0, 5.0, 6.0, 7.0),
            ),
            (
                (2.0, 3.0, 4.0, 5.0),
                (3.0, 4.0, 5.0, 6.0),
                (4.0, 5.0, 6.0, 7.0),
                (5.0, 6.0, 7.0, 8.0),
            ),
        ),
        dtype=wp.float32,
        shape=(2, 4, 4),
    )
    assert_np_equal(result.numpy(), expected.numpy())

    result = wp.from_numpy(arr, dtype=wp.vec4, device=device).reshape((8,))  # Reshape from (2, 4)
    expected = wp.array(
        (
            (1.0, 2.0, 3.0, 4.0),
            (2.0, 3.0, 4.0, 5.0),
            (3.0, 4.0, 5.0, 6.0),
            (4.0, 5.0, 6.0, 7.0),
            (2.0, 3.0, 4.0, 5.0),
            (3.0, 4.0, 5.0, 6.0),
            (4.0, 5.0, 6.0, 7.0),
            (5.0, 6.0, 7.0, 8.0),
        ),
        dtype=wp.vec4,
        shape=(8,),
    )
    assert_np_equal(result.numpy(), expected.numpy())

    result = wp.from_numpy(arr, dtype=wp.float32, shape=(32,), device=device)
    expected = wp.array(
        (
            1.0,
            2.0,
            3.0,
            4.0,
            2.0,
            3.0,
            4.0,
            5.0,
            3.0,
            4.0,
            5.0,
            6.0,
            4.0,
            5.0,
            6.0,
            7.0,
            2.0,
            3.0,
            4.0,
            5.0,
            3.0,
            4.0,
            5.0,
            6.0,
            4.0,
            5.0,
            6.0,
            7.0,
            5.0,
            6.0,
            7.0,
            8.0,
        ),
        dtype=wp.float32,
        shape=(32,),
    )
    assert_np_equal(result.numpy(), expected.numpy())


def test_array_aliasing_from_numpy(test, device):
    device = wp.get_device(device)
    assert device.is_cpu

    a_np = np.ones(8, dtype=np.int32)
    a_wp = wp.array(a_np, dtype=int, copy=False, device=device)
    test.assertIs(a_wp._ref, a_np)  # check that some ref is kept to original array
    test.assertEqual(a_wp.ptr, a_np.ctypes.data)

    a_np_2 = a_wp.numpy()
    test.assertTrue((a_np_2 == 1).all())

    # updating source array should update aliased array
    a_np.fill(2)
    test.assertTrue((a_np_2 == 2).all())

    # trying to alias from a different type should do a copy
    # do it twice to check that the copy buffer is not being reused for different arrays

    b_np = np.ones(8, dtype=np.int64)
    c_np = np.zeros(8, dtype=np.int64)
    b_wp = wp.array(b_np, dtype=int, copy=False, device=device)
    c_wp = wp.array(c_np, dtype=int, copy=False, device=device)

    test.assertNotEqual(b_wp.ptr, b_np.ctypes.data)
    test.assertNotEqual(b_wp.ptr, c_wp.ptr)

    b_np_2 = b_wp.numpy()
    c_np_2 = c_wp.numpy()
    test.assertTrue((b_np_2 == 1).all())
    test.assertTrue((c_np_2 == 0).all())


def test_array_from_cai(test, device):
    import torch  # noqa: PLC0415

    @wp.kernel
    def first_row_plus_one(x: wp.array2d[float]):
        i, j = wp.tid()
        if i == 0:
            x[i, j] += 1.0

    # start with torch tensor
    arr = torch.zeros((3, 3))
    torch_device = wp.device_to_torch(device)
    arr_torch = arr.to(torch_device)

    # wrap as warp array via __cuda_array_interface__
    arr_warp = wp.array(arr_torch, device=device)

    wp.launch(kernel=first_row_plus_one, dim=(3, 3), inputs=[arr_warp], device=device)

    # re-wrap as torch array
    arr_torch = wp.to_torch(arr_warp)

    # transpose
    arr_torch = torch.as_strided(arr_torch, size=(3, 3), stride=(arr_torch.stride(1), arr_torch.stride(0)))

    # re-wrap as warp array with new strides
    arr_warp = wp.array(arr_torch, device=device)

    wp.launch(kernel=first_row_plus_one, dim=(3, 3), inputs=[arr_warp], device=device)

    assert_np_equal(arr_warp.numpy(), np.array([[2, 1, 1], [1, 0, 0], [1, 0, 0]]))


def test_array_from_data(test, device):
    with wp.ScopedDevice(device):
        # =========================================
        # scalars, reshaping

        data = np.arange(12, dtype=np.float32).reshape((3, 4))
        src = wp.array(data)

        assert src.device == device

        dtypes = [Any, wp.float32]
        shapes = [None, (3, 4), (12,), (3, 2, 2)]

        for dtype in dtypes:
            for shape in shapes:
                with test.subTest(msg=f"scalar, dtype={dtype}, shape={shape}"):
                    dst = wp.array(src, dtype=dtype, shape=shape)
                    assert dst.device == src.device
                    if dtype is Any:
                        assert dst.dtype == src.dtype
                    else:
                        assert dst.dtype == dtype
                    if shape is None:
                        assert dst.shape == src.shape
                        assert_np_equal(dst.numpy(), data)
                    else:
                        assert dst.shape == shape
                        assert_np_equal(dst.numpy(), data.reshape(shape))

        # =========================================
        # vectors, reshaping

        with test.subTest(msg="vector, single"):
            data = np.arange(3, dtype=np.float32)
            src = wp.array(data)
            dst = wp.array(src, dtype=wp.vec3)
            assert dst.dtype == wp.vec3
            assert dst.shape == (1,)
            assert_np_equal(dst.numpy(), data.reshape((1, 3)))

        with test.subTest(msg="vector, multiple in 1d"):
            data = np.arange(12, dtype=np.float32)
            src = wp.array(data)
            dst = wp.array(src, dtype=wp.vec3)
            assert dst.dtype == wp.vec3
            assert dst.shape == (4,)
            assert_np_equal(dst.numpy(), data.reshape((4, 3)))

        with test.subTest(msg="vector, singles in 2d"):
            data = np.arange(12, dtype=np.float32).reshape((4, 3))
            src = wp.array(data)
            dst = wp.array(src, dtype=wp.vec3)
            assert dst.dtype == wp.vec3
            assert dst.shape == (4,)
            assert_np_equal(dst.numpy(), data.reshape((4, 3)))

        with test.subTest(msg="vector, multiples in 2d"):
            data = np.arange(24, dtype=np.float32).reshape((4, 6))
            src = wp.array(data)
            dst = wp.array(src, dtype=wp.vec3)
            assert dst.dtype == wp.vec3
            assert dst.shape == (4, 2)
            assert_np_equal(dst.numpy(), data.reshape((4, 2, 3)))

        with test.subTest(msg="vector, singles in 2d, reshape"):
            data = np.arange(12, dtype=np.float32).reshape((4, 3))
            src = wp.array(data)
            dst = wp.array(src, dtype=wp.vec3, shape=(2, 2))
            assert dst.dtype == wp.vec3
            assert dst.shape == (2, 2)
            assert_np_equal(dst.numpy(), data.reshape((2, 2, 3)))

        with test.subTest(msg="vector, multiples in 2d, reshape"):
            data = np.arange(24, dtype=np.float32).reshape((4, 6))
            src = wp.array(data)
            dst = wp.array(src, dtype=wp.vec3, shape=(2, 2, 2))
            assert dst.dtype == wp.vec3
            assert dst.shape == (2, 2, 2)
            assert_np_equal(dst.numpy(), data.reshape((2, 2, 2, 3)))

        # =========================================
        # matrices, reshaping

        with test.subTest(msg="matrix, single in 2d"):
            # one 2x2 matrix in a 2d array
            data = np.arange(4, dtype=np.float32).reshape((2, 2))
            src = wp.array(data)
            dst = wp.array(src, dtype=wp.mat22)
            assert dst.dtype == wp.mat22
            assert dst.shape == (1,)
            assert_np_equal(dst.numpy(), data.reshape((1, 2, 2)))

        with test.subTest(msg="matrix, single in 1d"):
            # 2x2 matrix in a 1d array
            data = np.arange(4, dtype=np.float32)
            src = wp.array(data)
            dst = wp.array(src, dtype=wp.mat22)
            assert dst.dtype == wp.mat22
            assert dst.shape == (1,)
            assert_np_equal(dst.numpy(), data.reshape((1, 2, 2)))

        with test.subTest(msg="matrix, multiples in 1d"):
            # 3 2x2 matrices in a 1d array
            data = np.arange(12, dtype=np.float32)
            src = wp.array(data)
            dst = wp.array(src, dtype=wp.mat22)
            assert dst.dtype == wp.mat22
            assert dst.shape == (3,)
            assert_np_equal(dst.numpy(), data.reshape((3, 2, 2)))

        with test.subTest(msg="matrix, multiples in 1d, reshape"):
            # 4 2x2 matrices in a 1d array
            data = np.arange(16, dtype=np.float32)
            src = wp.array(data)
            dst = wp.array(src, dtype=wp.mat22, shape=(4,))
            assert dst.dtype == wp.mat22
            assert dst.shape == (4,)
            assert_np_equal(dst.numpy(), data.reshape((4, 2, 2)))

        with test.subTest(msg="matrix, multiples in 2d"):
            # 3 2x2 matrices in a 2d array
            data = np.arange(12, dtype=np.float32).reshape((3, 4))
            src = wp.array(data)
            dst = wp.array(src, dtype=wp.mat22)
            assert dst.dtype == wp.mat22
            assert dst.shape == (3,)
            assert_np_equal(dst.numpy(), data.reshape((3, 2, 2)))

        with test.subTest(msg="matrix, multiples in 2d, reshape"):
            # 4 2x2 matrices in a 2d array
            data = np.arange(16, dtype=np.float32).reshape((4, 4))
            src = wp.array(data)
            dst = wp.array(src, dtype=wp.mat22, shape=(2, 2))
            assert dst.dtype == wp.mat22
            assert dst.shape == (2, 2)
            assert_np_equal(dst.numpy(), data.reshape((2, 2, 2, 2)))

        with test.subTest(msg="matrix, multiples in 3d"):
            # 3 2x2 matrices in a 3d array
            data = np.arange(12, dtype=np.float32).reshape((3, 2, 2))
            src = wp.array(data)
            dst = wp.array(src, dtype=wp.mat22)
            assert dst.dtype == wp.mat22
            assert dst.shape == (3,)
            assert_np_equal(dst.numpy(), data.reshape((3, 2, 2)))

        with test.subTest(msg="matrix, multiples in 3d, reshape"):
            # 4 2x2 matrices in a 3d array
            data = np.arange(16, dtype=np.float32).reshape((4, 2, 2))
            src = wp.array(data)
            dst = wp.array(src, dtype=wp.mat22, shape=(2, 2))
            assert dst.dtype == wp.mat22
            assert dst.shape == (2, 2)
            assert_np_equal(dst.numpy(), data.reshape((2, 2, 2, 2)))

        # =========================================
        # vectors and matrices in strided arrays

        with test.subTest(msg="vector, singles in 2d, strided"):
            # 4 vec3 in strided 2d array
            data = np.arange(20, dtype=np.float32).reshape((4, 5))
            src = wp.array(data)[:, 2:]  # source with strides
            dst = wp.array(src, dtype=wp.vec3)
            assert dst.dtype == wp.vec3
            assert dst.shape == (4,)
            expected = np.array(
                [
                    [2, 3, 4],
                    [7, 8, 9],
                    [12, 13, 14],
                    [17, 18, 19],
                ],
                dtype=np.float32,
            )
            assert_np_equal(dst.numpy(), expected)

        with test.subTest(msg="vector, multiples in 2d, strided"):
            # 4 vec3 in strided 2d array
            data = np.arange(14, dtype=np.float32).reshape((2, 7))
            src = wp.array(data)[:, 1:]  # source with strides
            dst = wp.array(src, dtype=wp.vec3)
            assert dst.dtype == wp.vec3
            assert dst.shape == (2, 2)
            expected = np.array(
                [
                    [
                        [1, 2, 3],
                        [4, 5, 6],
                    ],
                    [
                        [8, 9, 10],
                        [11, 12, 13],
                    ],
                ],
                dtype=np.float32,
            )
            assert_np_equal(dst.numpy(), expected)

        with test.subTest(msg="matrix, multiples in 2d, strided"):
            # 3 2x2 matrices in a 2d array
            data = np.arange(15, dtype=np.float32).reshape((3, 5))
            src = wp.array(data)[:, 1:]  # source with strides
            dst = wp.array(src, dtype=wp.mat22)
            assert dst.dtype == wp.mat22
            assert dst.shape == (3,)
            expected = np.array(
                [
                    [
                        [1, 2],
                        [3, 4],
                    ],
                    [
                        [6, 7],
                        [8, 9],
                    ],
                    [
                        [11, 12],
                        [13, 14],
                    ],
                ],
                dtype=np.float32,
            )
            assert_np_equal(dst.numpy(), expected)

        with test.subTest(msg="matrix, multiples in 3d, strided"):
            # 3 2x2 matrices in a 3d array
            data = np.arange(18, dtype=np.float32).reshape((3, 3, 2))
            src = wp.array(data)[:, 1:]  # source with strides
            dst = wp.array(src, dtype=wp.mat22)
            assert dst.dtype == wp.mat22
            assert dst.shape == (3,)
            expected = np.array(
                [
                    [
                        [2, 3],
                        [4, 5],
                    ],
                    [
                        [8, 9],
                        [10, 11],
                    ],
                    [
                        [14, 15],
                        [16, 17],
                    ],
                ],
                dtype=np.float32,
            )
            assert_np_equal(dst.numpy(), expected)


def test_array_from_contiguous_data(test, device):
    """Copy contiguous data into a new array that doesn't share the input's memory."""
    rows = ((1.0, 2.0, 3.0), (-4.0, 0.5, 6.0))
    expected = np.array(rows, dtype=np.float32)

    arr = wp.array(list(rows), dtype=wp.vec3, device=device)
    test.assertEqual(arr.shape, (2,))
    assert_np_equal(arr.numpy(), expected)

    arr = wp.array([wp.vec3(*row) for row in rows], dtype=wp.vec3, device=device)
    test.assertEqual(arr.shape, (2,))
    assert_np_equal(arr.numpy(), expected)

    source = np.array(rows, dtype=np.float32)
    arr = wp.array(source, dtype=wp.vec3, device=device)
    source[0, 0] = 100.0
    test.assertEqual(arr.shape, (2,))
    assert_np_equal(arr.numpy(), expected)

    source = np.array((1, -2, 3, 4), dtype=np.int64)
    arr = wp.array(source, dtype=wp.int64, device=device)
    source[1] = 100
    test.assertEqual(arr.shape, (4,))
    assert_np_equal(arr.numpy(), np.array((1, -2, 3, 4), dtype=np.int64))


def test_array_from_noncontiguous_data(test, device):
    """Copy data whose layout differs from the new array's into it."""
    source = np.arange(24, dtype=np.float32).reshape(4, 6)

    arr = wp.array(source[:, ::2], dtype=wp.float32, device=device)
    test.assertEqual(arr.shape, (4, 3))
    assert_np_equal(arr.numpy(), np.arange(24, dtype=np.float32).reshape(4, 6)[:, ::2])

    arr = wp.array(np.asfortranarray(source), dtype=wp.float32, device=device)
    test.assertEqual(arr.shape, (4, 6))
    assert_np_equal(arr.numpy(), np.arange(24, dtype=np.float32).reshape(4, 6))

    arr = wp.array(source.reshape(8, 3)[::2], dtype=wp.vec3, device=device)
    test.assertEqual(arr.shape, (4,))
    assert_np_equal(arr.numpy(), np.arange(24, dtype=np.float32).reshape(8, 3)[::2])


def test_array_from_empty_data(test, device):
    """Build empty arrays from empty data."""
    arr = wp.array([], dtype=wp.float32, device=device)
    test.assertEqual(arr.shape, (0,))
    test.assertEqual(arr.size, 0)

    arr = wp.array(np.empty((0, 3), dtype=np.float32), dtype=wp.vec3, device=device)
    test.assertEqual(arr.shape, (0,))
    test.assertEqual(arr.size, 0)


def test_array_from_composite_sequences(test, device):
    """Build arrays from Python sequences of vectors, quaternions, matrices, and transforms of every scalar type."""

    def read_float64(arr):
        values = arr.numpy()
        if getattr(arr.dtype, "_wp_scalar_type_", arr.dtype) is wp.bfloat16:
            # bfloat16 arrays convert to NumPy as ml_dtypes.bfloat16 when installed, otherwise as their raw uint16 bits.
            values = (values.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        return values.astype(np.float64)

    for scalar_type in (*wp._src.types.scalar_types, wp.bool):
        if scalar_type in wp._src.types.float_types:
            # Exact in every float type, and the float16 and bfloat16 bits differ from the values.
            vec_values = (1.0, -2.0, 0.25)
            mat_values = (1.0, -2.0, 0.25, 3.5, -0.125, 6.0)
            quat_values = (0.5, -0.25, 0.125, 1.0)
        elif scalar_type is wp.bool:
            vec_values = (True, False, False)
            mat_values = (True, False, True, True, False, False)
        else:
            vec_values = (1, 2, 3)
            mat_values = (1, 2, 3, 4, 5, 6)

        other_scalar_type = wp.float64 if scalar_type is wp.float32 else wp.float32
        cases = (
            (wp.types.vector(3, scalar_type), wp.types.vector(3, other_scalar_type), vec_values),
            (wp.types.matrix((2, 3), scalar_type), wp.types.matrix((2, 3), other_scalar_type), mat_values),
        )
        if scalar_type in wp._src.types.float_types:
            cases += (
                (wp.types.quaternion(scalar_type), wp.types.quaternion(other_scalar_type), quat_values),
                (
                    wp.types.transformation(scalar_type),
                    wp.types.transformation(other_scalar_type),
                    (*vec_values, *quat_values),
                ),
            )

        for dtype, other_dtype, values in cases:
            type_name = wp.types.type_repr(dtype)
            reversed_values = tuple(reversed(values))
            a = dtype(*values)
            b = dtype(*reversed_values)
            expected_a = np.array(values, dtype=np.float64).reshape(dtype._shape_)
            expected_b = np.array(reversed_values, dtype=np.float64).reshape(dtype._shape_)

            with test.subTest(msg=f"{type_name}, list"):
                arr = wp.array([a, b], dtype=dtype, device=device)
                test.assertEqual(arr.dtype, dtype)
                test.assertEqual(arr.shape, (2,))
                assert_np_equal(read_float64(arr), np.stack((expected_a, expected_b)))

            with test.subTest(msg=f"{type_name}, long list"):
                arr = wp.array([a, b] * 20, dtype=dtype, device=device)
                test.assertEqual(arr.shape, (40,))
                assert_np_equal(read_float64(arr), np.stack((expected_a, expected_b) * 20))

            with test.subTest(msg=f"{type_name}, list of one value"):
                arr = wp.array([a], dtype=dtype, device=device)
                test.assertEqual(arr.shape, (1,))
                assert_np_equal(read_float64(arr), expected_a[np.newaxis])

            with test.subTest(msg=f"{type_name}, tuple"):
                arr = wp.array((a, b), dtype=dtype, device=device)
                test.assertEqual(arr.shape, (2,))
                assert_np_equal(read_float64(arr), np.stack((expected_a, expected_b)))

            with test.subTest(msg=f"{type_name}, single value"):
                arr = wp.array(a, dtype=dtype, device=device)
                test.assertEqual(arr.shape, (1,))
                assert_np_equal(read_float64(arr), expected_a[np.newaxis])

            with test.subTest(msg=f"{type_name}, nested lists"):
                arr = wp.array([[a, b], [b, a]], dtype=dtype, device=device)
                test.assertEqual(arr.shape, (2, 2))
                assert_np_equal(read_float64(arr), np.array([[expected_a, expected_b], [expected_b, expected_a]]))

            with test.subTest(msg=f"{type_name}, long nested lists"):
                arr = wp.array([[a, b, a], [b, a, b]] * 10, dtype=dtype, device=device)
                test.assertEqual(arr.shape, (20, 3))
                assert_np_equal(
                    read_float64(arr),
                    np.array([[expected_a, expected_b, expected_a], [expected_b, expected_a, expected_b]] * 10),
                )

            with test.subTest(msg=f"{type_name}, deeply nested tuples"):
                arr = wp.array((((a, b), (b, a)),) * 10, dtype=dtype, device=device)
                test.assertEqual(arr.shape, (10, 2, 2))
                assert_np_equal(
                    read_float64(arr), np.array((((expected_a, expected_b), (expected_b, expected_a)),) * 10)
                )

            with test.subTest(msg=f"{type_name}, inhomogeneous nested lists"):
                with test.assertRaises(RuntimeError):
                    wp.array([[a, b] * 10, [a, b] * 9 + [a]], dtype=dtype, device=device)
                with test.assertRaises(RuntimeError):
                    wp.array([[a, b] * 9 + [a], [a, b] * 10], dtype=dtype, device=device)

            with test.subTest(msg=f"{type_name}, after a tuple of scalars"):
                arr = wp.array([reversed_values, a], dtype=dtype, device=device)
                test.assertEqual(arr.shape, (2,))
                assert_np_equal(read_float64(arr), np.stack((expected_b, expected_a)))

            with test.subTest(msg=f"{type_name}, after a value of another type"):
                arr = wp.array([other_dtype(*reversed_values), a], dtype=dtype, device=device)
                test.assertEqual(arr.shape, (2,))
                assert_np_equal(read_float64(arr), np.stack((expected_b, expected_a)))

            with test.subTest(msg=f"{type_name}, to {wp.types.type_repr(other_dtype)}"):
                arr = wp.array([a, b], dtype=other_dtype, device=device)
                test.assertEqual(arr.shape, (2,))
                assert_np_equal(read_float64(arr), np.stack((expected_a, expected_b)))

            with test.subTest(msg=f"{type_name}, to {scalar_type.__name__}"):
                arr = wp.array([a, b], dtype=scalar_type, device=device)
                test.assertEqual(arr.dtype, scalar_type)
                assert_np_equal(read_float64(arr).flatten(), np.concatenate((expected_a, expected_b), axis=None))

            with test.subTest(msg=f"{type_name}, long list to bfloat16"):
                arr = wp.array([a, b] * 20, dtype=wp.bfloat16, device=device)
                test.assertEqual(arr.dtype, wp.bfloat16)
                assert_np_equal(read_float64(arr).flatten(), np.concatenate((expected_a, expected_b) * 20, axis=None))

            if scalar_type is not wp.bfloat16:
                # NumPy has no bfloat16 type to infer.
                with test.subTest(msg=f"{type_name}, inferred dtype"):
                    arr = wp.array([a, b], device=device)
                    test.assertEqual(arr.dtype, scalar_type)
                    assert_np_equal(read_float64(arr).flatten(), np.concatenate((expected_a, expected_b), axis=None))


def test_array_from_composite_sequences_in_batches(test, device):
    """Build arrays from sequences of vectors that are too long to copy in one batch."""
    count = 2 * wp._src.types._COMPOSITE_JOIN_BATCH_COUNT + 1
    values = (wp.vec3f(1.0, 2.0, 3.0), wp.vec3f(4.0, 5.0, 6.0), wp.vec3f(7.0, 8.0, 9.0))
    # A pattern whose period doesn't divide the batch count, so a batch out of place would show.
    expected = np.tile(np.array(values, dtype=np.float32), (count // 3 + 1, 1))[:count]

    arr = wp.array(list(values) * (count // 3) + list(values[: count % 3]), dtype=wp.vec3f, device=device)
    test.assertEqual(arr.shape, (count,))
    assert_np_equal(arr.numpy(), expected)

    rows = count // 3
    arr = wp.array([list(values)] * rows, dtype=wp.vec3f, device=device)
    test.assertEqual(arr.shape, (rows, 3))
    assert_np_equal(arr.numpy(), np.tile(np.array(values, dtype=np.float32), (rows, 1, 1)))


class ReadCountingSequence:
    """A sequence that is neither a list nor a tuple, and that counts the reads of each item."""

    def __init__(self, items):
        self.items = tuple(items)
        self.reads = [0] * len(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        self.reads[index] += 1
        return item


def test_array_from_custom_sequences(test, device):
    """Build arrays from float16 and bfloat16 vectors held in sequences other than lists and tuples."""

    def read_float64(arr):
        values = arr.numpy()
        if getattr(arr.dtype, "_wp_scalar_type_", arr.dtype) is wp.bfloat16:
            # bfloat16 arrays convert to NumPy as ml_dtypes.bfloat16 when installed, otherwise as their raw uint16 bits.
            values = (values.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        return values.astype(np.float64)

    for scalar_type in (wp.float16, wp.bfloat16):
        vec3 = wp.types.vector(3, scalar_type)
        type_name = wp.types.type_repr(vec3)
        a = vec3(1.0, -2.0, 0.25)
        b = vec3(0.25, -2.0, 1.0)
        expected_a = np.array((1.0, -2.0, 0.25))
        expected_b = np.array((0.25, -2.0, 1.0))

        with test.subTest(msg=f"{type_name}, custom sequence"):
            arr = wp.array(ReadCountingSequence((a, b)), dtype=vec3, device=device)
            test.assertEqual(arr.shape, (2,))
            assert_np_equal(read_float64(arr), np.stack((expected_a, expected_b)))

        with test.subTest(msg=f"{type_name}, long custom sequence"):
            arr = wp.array(ReadCountingSequence((a, b) * 20), dtype=vec3, device=device)
            test.assertEqual(arr.shape, (40,))
            assert_np_equal(read_float64(arr), np.stack((expected_a, expected_b) * 20))

        with test.subTest(msg=f"{type_name}, list of custom sequences"):
            arr = wp.array([ReadCountingSequence((a, b)), ReadCountingSequence((b, a))], dtype=vec3, device=device)
            test.assertEqual(arr.shape, (2, 2))
            assert_np_equal(read_float64(arr), np.array(((expected_a, expected_b), (expected_b, expected_a))))

        with test.subTest(msg=f"{type_name}, custom sequence after a list"):
            arr = wp.array([[a, b], ReadCountingSequence((b, a))], dtype=vec3, device=device)
            test.assertEqual(arr.shape, (2, 2))
            assert_np_equal(read_float64(arr), np.array(((expected_a, expected_b), (expected_b, expected_a))))

        with test.subTest(msg=f"{type_name}, nested custom sequences"):
            data = ReadCountingSequence((ReadCountingSequence((a, b)), ReadCountingSequence((b, a))))
            arr = wp.array(data, dtype=vec3, device=device)
            test.assertEqual(arr.shape, (2, 2))
            assert_np_equal(read_float64(arr), np.array(((expected_a, expected_b), (expected_b, expected_a))))

        with test.subTest(msg=f"{type_name}, to float32"):
            arr = wp.array(ReadCountingSequence((a, b)), dtype=wp.vec3f, device=device)
            assert_np_equal(arr.numpy(), np.stack((expected_a, expected_b)))

        with test.subTest(msg=f"{type_name}, each item read once"):
            inner = ReadCountingSequence((a, b))
            outer = ReadCountingSequence((inner, ReadCountingSequence((b, a))))
            wp.array(outer, dtype=vec3, device=device)
            test.assertEqual(outer.reads, [1, 1])
            test.assertEqual(inner.reads, [1, 1])

    with test.subTest(msg="vec3h, inferred dtype"):
        arr = wp.array(ReadCountingSequence((wp.vec3h(1.0, -2.0, 0.25),)), device=device)
        test.assertEqual(arr.dtype, wp.float16)
        assert_np_equal(arr.numpy().astype(np.float64), np.array(((1.0, -2.0, 0.25),)))


class ArrayLikeList(list):
    """A list that NumPy reads through its ``__array__()`` method rather than item by item."""

    def __init__(self, items, array):
        super().__init__(items)
        self.array = array

    def __array__(self, dtype=None, copy=None):
        return self.array if dtype is None else self.array.astype(dtype)


class ArrayWrapper:
    """An object that NumPy reads through its ``__array__()`` method."""

    def __init__(self, array):
        self.array = array

    def __array__(self, dtype=None, copy=None):
        return self.array if dtype is None else self.array.astype(dtype)


class ArrayInterfaceTuple(tuple):
    """A tuple that NumPy reads through its ``__array_interface__`` rather than item by item."""

    array = None

    @property
    def __array_interface__(self):
        return self.array.__array_interface__


def test_array_from_array_like_sequences(test, device):
    """Build arrays from list and tuple subclasses that NumPy reads through an array protocol."""

    with test.subTest(msg="long list of vec3f with __array__"):
        array = np.full((20, 3), 7.0, dtype=np.float32)
        arr = wp.array(ArrayLikeList([wp.vec3f(1.0, 2.0, 3.0)] * 20, array), dtype=wp.vec3f, device=device)
        test.assertEqual(arr.shape, (20,))
        assert_np_equal(arr.numpy(), array)

    with test.subTest(msg="list of vec3h with __array__"):
        array = np.full((2, 3), 7.0, dtype=np.float16)
        arr = wp.array(ArrayLikeList([wp.vec3h(1.0, -2.0, 0.25)] * 2, array), dtype=wp.vec3h, device=device)
        test.assertEqual(arr.shape, (2,))
        assert_np_equal(arr.numpy(), array)

    with test.subTest(msg="lists of vec3f with __array__ in a list"):
        array = np.full((20, 3), 7.0, dtype=np.float32)
        data = [
            ArrayLikeList([wp.vec3f(1.0, 2.0, 3.0)] * 20, array),
            ArrayLikeList([wp.vec3f(1.0, 2.0, 3.0)] * 20, array),
        ]
        arr = wp.array(data, dtype=wp.vec3f, device=device)
        test.assertEqual(arr.shape, (2, 20))
        assert_np_equal(arr.numpy(), np.stack((array, array)))

    with test.subTest(msg="lists of vec3h with __array__ after a list of vec3h"):
        array = np.full((2, 3), 7.0, dtype=np.float16)
        data = [[wp.vec3h(1.0, -2.0, 0.25)] * 2, ArrayLikeList([wp.vec3h(1.0, -2.0, 0.25)] * 2, array)]
        arr = wp.array(data, dtype=wp.vec3h, device=device)
        test.assertEqual(arr.shape, (2, 2))
        assert_np_equal(arr.numpy()[0], np.array(((1.0, -2.0, 0.25), (1.0, -2.0, 0.25)), dtype=np.float16))
        assert_np_equal(arr.numpy()[1], array)

    with test.subTest(msg="tuple of vec3h with __array_interface__"):
        data = ArrayInterfaceTuple((wp.vec3h(1.0, -2.0, 0.25),) * 2)
        data.array = np.full((2, 3), 7.0, dtype=np.float16)
        arr = wp.array(data, dtype=wp.vec3h, device=device)
        test.assertEqual(arr.shape, (2,))
        assert_np_equal(arr.numpy(), data.array)

    with test.subTest(msg="memoryviews of matrices"):
        matrices = [np.full((3, 3), i, dtype=np.float32) for i in range(20)]
        arr = wp.array([memoryview(m) for m in matrices], dtype=wp.mat33f, device=device)
        test.assertEqual(arr.shape, (20,))
        assert_np_equal(arr.numpy(), np.stack(matrices))

    with test.subTest(msg="__array__ wrappers of matrices"):
        matrices = [np.full((3, 3), i, dtype=np.float32) for i in range(20)]
        arr = wp.array([ArrayWrapper(m) for m in matrices], dtype=wp.mat33f, device=device)
        test.assertEqual(arr.shape, (20,))
        assert_np_equal(arr.numpy(), np.stack(matrices))

    with test.subTest(msg="memoryview beside a list of vec3h"):
        array = np.full((2, 3), 7.0, dtype=np.float16)
        data = [memoryview(array), [wp.vec3h(1.0, -2.0, 0.25)] * 2]
        arr = wp.array(data, dtype=wp.vec3h, device=device)
        test.assertEqual(arr.shape, (2, 2))
        assert_np_equal(arr.numpy()[0], array)
        assert_np_equal(arr.numpy()[1], np.array(((1.0, -2.0, 0.25), (1.0, -2.0, 0.25)), dtype=np.float16))

    with test.subTest(msg="__array__ wrapper beside a list of vec3h"):
        array = np.full((2, 3), 7.0, dtype=np.float16)
        data = [ArrayWrapper(array), [wp.vec3h(1.0, -2.0, 0.25)] * 2]
        arr = wp.array(data, dtype=wp.vec3h, device=device)
        test.assertEqual(arr.shape, (2, 2))
        assert_np_equal(arr.numpy()[0], array)
        assert_np_equal(arr.numpy()[1], np.array(((1.0, -2.0, 0.25), (1.0, -2.0, 0.25)), dtype=np.float16))

    with test.subTest(msg="empty list with __array__ before an empty tuple and a list of vec3f"):
        data = [ArrayLikeList([], np.empty((0, 3), dtype=np.float32)), (), [wp.vec3f(1.0, 2.0, 3.0)]]
        with test.assertRaisesRegex(RuntimeError, "inhomogeneous"):
            wp.array(data, dtype=wp.vec3f, device=device)

    with test.subTest(msg="plain list subclass of vec3h"):
        arr = wp.array(type("PlainList", (list,), {})([wp.vec3h(1.0, -2.0, 0.25)] * 2), dtype=wp.vec3h, device=device)
        test.assertEqual(arr.shape, (2,))
        assert_np_equal(arr.numpy(), np.array(((1.0, -2.0, 0.25), (1.0, -2.0, 0.25)), dtype=np.float16))


class Point3(NamedTuple):
    """A named tuple, which NumPy reads item by item like a tuple."""

    x: float
    y: float
    z: float


class VectorPair(NamedTuple):
    """A named tuple of two vectors."""

    a: Any
    b: Any


def test_array_from_sequence_subclasses(test, device):
    """Build arrays from list and tuple subclasses that NumPy reads item by item, like named tuples."""

    a = wp.vec3h(1.0, -2.0, 0.25)
    b = wp.vec3h(0.25, -2.0, 1.0)
    expected_a = np.array((1.0, -2.0, 0.25), dtype=np.float16)
    expected_b = np.array((0.25, -2.0, 1.0), dtype=np.float16)

    with test.subTest(msg="named tuples of floats"):
        points = [Point3(float(i), 1.0, 2.0) for i in range(20)]
        arr = wp.array(points, dtype=wp.vec3f, device=device)
        test.assertEqual(arr.shape, (20,))
        assert_np_equal(arr.numpy(), np.array([(float(i), 1.0, 2.0) for i in range(20)], dtype=np.float32))

    with test.subTest(msg="named tuples of floats before a vec3h"):
        arr = wp.array([Point3(1.0, -2.0, 0.25)] * 20 + [b], dtype=wp.vec3h, device=device)
        test.assertEqual(arr.shape, (21,))
        assert_np_equal(arr.numpy()[:20], np.stack((expected_a,) * 20))
        assert_np_equal(arr.numpy()[20], expected_b)

    with test.subTest(msg="named tuples of vec3h"):
        arr = wp.array([VectorPair(a, b)] * 20, dtype=wp.vec3h, device=device)
        test.assertEqual(arr.shape, (20, 2))
        assert_np_equal(arr.numpy(), np.stack((np.stack((expected_a, expected_b)),) * 20))

    with test.subTest(msg="named tuples of floats beside vec3h in lists"):
        arr = wp.array([[Point3(1.0, -2.0, 0.25), b]] * 10, dtype=wp.vec3h, device=device)
        test.assertEqual(arr.shape, (10, 2))
        assert_np_equal(arr.numpy(), np.stack((np.stack((expected_a, expected_b)),) * 10))

    with test.subTest(msg="list subclasses of vec3h in a list"):
        rows = [type("PlainList", (list,), {})((a, b))] * 10
        arr = wp.array(rows, dtype=wp.vec3h, device=device)
        test.assertEqual(arr.shape, (10, 2))
        assert_np_equal(arr.numpy(), np.stack((np.stack((expected_a, expected_b)),) * 10))


class SelfSequence:
    """A sequence, neither a list nor a tuple, whose only item is itself."""

    def __len__(self):
        return 1

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        return self


def test_array_from_self_referencing_sequences(test, device):
    """Reject sequences that contain themselves with NumPy's error, since they nest deeper than any array."""

    message = "setting an array element with a sequence"

    with test.subTest(msg="list"):
        data = []
        data.append(data)
        with test.assertRaisesRegex(RuntimeError, message):
            wp.array(data, dtype=wp.float32, device=device)

    with test.subTest(msg="list, inferred dtype"):
        data = []
        data.append(data)
        with test.assertRaisesRegex(RuntimeError, message):
            wp.array(data, device=device)

    with test.subTest(msg="list in a list"):
        data = [[]]
        data[0].append(data)
        with test.assertRaisesRegex(RuntimeError, message):
            wp.array(data, dtype=wp.float32, device=device)

    with test.subTest(msg="list subclass"):
        row = type("PlainList", (list,), {})()
        row.append(row)
        with test.assertRaisesRegex(RuntimeError, message):
            wp.array([row], dtype=wp.float32, device=device)

    with test.subTest(msg="custom sequence"):
        with test.assertRaisesRegex(RuntimeError, message):
            wp.array([SelfSequence()], dtype=wp.float32, device=device)

    with test.subTest(msg="vec3h beside the list that holds it"):
        data = [wp.vec3h(1.0, -2.0, 0.25)]
        data.append(data)
        with test.assertRaisesRegex(RuntimeError, message):
            wp.array(data, dtype=wp.vec3h, device=device)


@wp.kernel
def inplace_add_1d(x: wp.array[float], y: wp.array[float]):
    i = wp.tid()
    x[i] += y[i]


@wp.kernel
def inplace_add_2d(x: wp.array2d[float], y: wp.array2d[float]):
    i, j = wp.tid()
    x[i, j] += y[i, j]


@wp.kernel
def inplace_add_3d(x: wp.array3d[float], y: wp.array3d[float]):
    i, j, k = wp.tid()
    x[i, j, k] += y[i, j, k]


@wp.kernel
def inplace_add_4d(x: wp.array4d[float], y: wp.array4d[float]):
    i, j, k, l = wp.tid()
    x[i, j, k, l] += y[i, j, k, l]


@wp.kernel
def inplace_sub_1d(x: wp.array[float], y: wp.array[float]):
    i = wp.tid()
    x[i] -= y[i]


@wp.kernel
def inplace_sub_2d(x: wp.array2d[float], y: wp.array2d[float]):
    i, j = wp.tid()
    x[i, j] -= y[i, j]


@wp.kernel
def inplace_sub_3d(x: wp.array3d[float], y: wp.array3d[float]):
    i, j, k = wp.tid()
    x[i, j, k] -= y[i, j, k]


@wp.kernel
def inplace_sub_4d(x: wp.array4d[float], y: wp.array4d[float]):
    i, j, k, l = wp.tid()
    x[i, j, k, l] -= y[i, j, k, l]


@wp.kernel
def inplace_add_vecs(x: wp.array[wp.vec3], y: wp.array[wp.vec3]):
    i = wp.tid()
    x[i] += y[i]


@wp.kernel
def inplace_add_mats(x: wp.array[wp.mat33], y: wp.array[wp.mat33]):
    i = wp.tid()
    x[i] += y[i]


@wp.kernel
def inplace_add_rhs(x: wp.array[float], y: wp.array[float], z: wp.array[float]):
    i = wp.tid()
    a = y[i]
    a += x[i]
    wp.atomic_add(z, 0, a)


vec9 = wp.types.vector(length=9, dtype=float)


@wp.kernel
def inplace_add_custom_vec(x: wp.array[vec9], y: wp.array[vec9]):
    i = wp.tid()
    x[i] += y[i]
    x[i] += y[i]


def test_array_inplace_diff_ops(test, device):
    N = 3
    x1 = wp.ones(N, dtype=float, requires_grad=True, device=device)
    x2 = wp.ones((N, N), dtype=float, requires_grad=True, device=device)
    x3 = wp.ones((N, N, N), dtype=float, requires_grad=True, device=device)
    x4 = wp.ones((N, N, N, N), dtype=float, requires_grad=True, device=device)

    y1 = wp.clone(x1, requires_grad=True, device=device)
    y2 = wp.clone(x2, requires_grad=True, device=device)
    y3 = wp.clone(x3, requires_grad=True, device=device)
    y4 = wp.clone(x4, requires_grad=True, device=device)

    v1 = wp.ones(1, dtype=wp.vec3, requires_grad=True, device=device)
    v2 = wp.clone(v1, requires_grad=True, device=device)

    m1 = wp.ones(1, dtype=wp.mat33, requires_grad=True, device=device)
    m2 = wp.clone(m1, requires_grad=True, device=device)

    x = wp.ones(1, dtype=float, requires_grad=True, device=device)
    y = wp.clone(x, requires_grad=True, device=device)
    z = wp.zeros(1, dtype=float, requires_grad=True, device=device)

    np_ones_1d = np.ones(N, dtype=float)
    np_ones_2d = np.ones((N, N), dtype=float)
    np_ones_3d = np.ones((N, N, N), dtype=float)
    np_ones_4d = np.ones((N, N, N, N), dtype=float)

    np_twos_1d = np.full(N, 2.0, dtype=float)
    np_twos_2d = np.full((N, N), 2.0, dtype=float)
    np_twos_3d = np.full((N, N, N), 2.0, dtype=float)
    np_twos_4d = np.full((N, N, N, N), 2.0, dtype=float)

    tape = wp.Tape()
    with tape:
        wp.launch(inplace_add_1d, N, inputs=[x1, y1], device=device)
        wp.launch(inplace_add_2d, (N, N), inputs=[x2, y2], device=device)
        wp.launch(inplace_add_3d, (N, N, N), inputs=[x3, y3], device=device)
        wp.launch(inplace_add_4d, (N, N, N, N), inputs=[x4, y4], device=device)

    tape.backward(grads={x1: wp.ones_like(x1), x2: wp.ones_like(x2), x3: wp.ones_like(x3), x4: wp.ones_like(x4)})

    assert_np_equal(x1.grad.numpy(), np_ones_1d)
    assert_np_equal(x2.grad.numpy(), np_ones_2d)
    assert_np_equal(x3.grad.numpy(), np_ones_3d)
    assert_np_equal(x4.grad.numpy(), np_ones_4d)

    assert_np_equal(y1.grad.numpy(), np_ones_1d)
    assert_np_equal(y2.grad.numpy(), np_ones_2d)
    assert_np_equal(y3.grad.numpy(), np_ones_3d)
    assert_np_equal(y4.grad.numpy(), np_ones_4d)

    assert_np_equal(x1.numpy(), np_twos_1d)
    assert_np_equal(x2.numpy(), np_twos_2d)
    assert_np_equal(x3.numpy(), np_twos_3d)
    assert_np_equal(x4.numpy(), np_twos_4d)

    x1.grad.zero_()
    x2.grad.zero_()
    x3.grad.zero_()
    x4.grad.zero_()
    tape.reset()

    with tape:
        wp.launch(inplace_sub_1d, N, inputs=[x1, y1], device=device)
        wp.launch(inplace_sub_2d, (N, N), inputs=[x2, y2], device=device)
        wp.launch(inplace_sub_3d, (N, N, N), inputs=[x3, y3], device=device)
        wp.launch(inplace_sub_4d, (N, N, N, N), inputs=[x4, y4], device=device)

    tape.backward(grads={x1: wp.ones_like(x1), x2: wp.ones_like(x2), x3: wp.ones_like(x3), x4: wp.ones_like(x4)})

    assert_np_equal(x1.grad.numpy(), np_ones_1d)
    assert_np_equal(x2.grad.numpy(), np_ones_2d)
    assert_np_equal(x3.grad.numpy(), np_ones_3d)
    assert_np_equal(x4.grad.numpy(), np_ones_4d)

    assert_np_equal(y1.grad.numpy(), -np_ones_1d)
    assert_np_equal(y2.grad.numpy(), -np_ones_2d)
    assert_np_equal(y3.grad.numpy(), -np_ones_3d)
    assert_np_equal(y4.grad.numpy(), -np_ones_4d)

    assert_np_equal(x1.numpy(), np_ones_1d)
    assert_np_equal(x2.numpy(), np_ones_2d)
    assert_np_equal(x3.numpy(), np_ones_3d)
    assert_np_equal(x4.numpy(), np_ones_4d)

    x1.grad.zero_()
    x2.grad.zero_()
    x3.grad.zero_()
    x4.grad.zero_()
    tape.reset()

    with tape:
        wp.launch(inplace_add_vecs, 1, inputs=[v1, v2], device=device)
        wp.launch(inplace_add_mats, 1, inputs=[m1, m2], device=device)
        wp.launch(inplace_add_rhs, 1, inputs=[x, y, z], device=device)

    tape.backward(loss=z, grads={v1: wp.ones_like(v1, requires_grad=False), m1: wp.ones_like(m1, requires_grad=False)})

    assert_np_equal(v1.numpy(), np.full(shape=(1, 3), fill_value=2.0, dtype=float))
    assert_np_equal(v1.grad.numpy(), np.ones(shape=(1, 3), dtype=float))
    assert_np_equal(v2.grad.numpy(), np.ones(shape=(1, 3), dtype=float))

    assert_np_equal(m1.numpy(), np.full(shape=(1, 3, 3), fill_value=2.0, dtype=float))
    assert_np_equal(m1.grad.numpy(), np.ones(shape=(1, 3, 3), dtype=float))
    assert_np_equal(m2.grad.numpy(), np.ones(shape=(1, 3, 3), dtype=float))

    assert_np_equal(x.grad.numpy(), np.ones(1, dtype=float))
    assert_np_equal(y.grad.numpy(), np.ones(1, dtype=float))
    tape.reset()

    x = wp.zeros(1, dtype=vec9, requires_grad=True, device=device)
    y = wp.ones(1, dtype=vec9, requires_grad=True, device=device)

    with tape:
        wp.launch(inplace_add_custom_vec, 1, inputs=[x, y], device=device)

    tape.backward(grads={x: wp.ones_like(x)})

    assert_np_equal(x.numpy(), np.full((1, 9), 2.0, dtype=float))
    assert_np_equal(y.grad.numpy(), np.full((1, 9), 2.0, dtype=float))


@wp.kernel
def inplace_mul_1d(x: wp.array[float], y: wp.array[float]):
    i = wp.tid()
    x[i] *= y[i]


@wp.kernel
def inplace_div_1d(x: wp.array[float], y: wp.array[float]):
    i = wp.tid()
    x[i] /= y[i]


@wp.kernel
def inplace_add_non_atomic_types(x: wp.array[Any], y: wp.array[Any]):
    i = wp.tid()
    x[i] += y[i]


uint16vec3 = wp.types.vector(length=3, dtype=wp.uint16)

wp.overload(inplace_add_non_atomic_types, {"x": wp.array[wp.int8], "y": wp.array[wp.int8]})
wp.overload(inplace_add_non_atomic_types, {"x": wp.array[wp.uint8], "y": wp.array[wp.uint8]})
wp.overload(inplace_add_non_atomic_types, {"x": wp.array[wp.int16], "y": wp.array[wp.int16]})
wp.overload(inplace_add_non_atomic_types, {"x": wp.array[wp.uint16], "y": wp.array[wp.uint16]})
wp.overload(inplace_add_non_atomic_types, {"x": wp.array[wp.vec2b], "y": wp.array[wp.vec2b]})
wp.overload(inplace_add_non_atomic_types, {"x": wp.array[wp.vec2ub], "y": wp.array[wp.vec2ub]})
wp.overload(inplace_add_non_atomic_types, {"x": wp.array[wp.vec2s], "y": wp.array[wp.vec2s]})
wp.overload(inplace_add_non_atomic_types, {"x": wp.array[wp.vec2us], "y": wp.array[wp.vec2us]})
wp.overload(inplace_add_non_atomic_types, {"x": wp.array[uint16vec3], "y": wp.array[uint16vec3]})


def test_array_inplace_non_diff_ops(test, device):
    N = 3
    x1 = wp.full(N, value=10.0, dtype=float, device=device)
    y1 = wp.full(N, value=5.0, dtype=float, device=device)

    wp.launch(inplace_mul_1d, N, inputs=[x1, y1], device=device)
    assert_np_equal(x1.numpy(), np.full(N, fill_value=50.0, dtype=float))

    x1.fill_(10.0)
    y1.fill_(5.0)
    wp.launch(inplace_div_1d, N, inputs=[x1, y1], device=device)
    assert_np_equal(x1.numpy(), np.full(N, fill_value=2.0, dtype=float))

    for dtype in (*wp._src.types.non_atomic_types, wp.vec2b, wp.vec2ub, wp.vec2s, wp.vec2us, uint16vec3):
        x = wp.full(N, value=0, dtype=dtype, device=device)
        y = wp.full(N, value=1, dtype=dtype, device=device)

        wp.launch(inplace_add_non_atomic_types, N, inputs=[x, y], device=device)
        assert_np_equal(x.numpy(), y.numpy())


@wp.kernel
def inc_scalar(a: wp.array[float]):
    tid = wp.tid()
    a[tid] = a[tid] + 1.0


@wp.kernel
def inc_vector(a: wp.array[wp.vec3f]):
    tid = wp.tid()
    a[tid] = a[tid] + wp.vec3f(1.0)


@wp.kernel
def inc_matrix(a: wp.array[wp.mat22f]):
    tid = wp.tid()
    a[tid] = a[tid] + wp.mat22f(1.0)


def test_direct_from_numpy(test, device):
    """Pass NumPy arrays directly to Warp kernels."""

    n = 12

    s = np.arange(n, dtype=np.float32)
    v = np.arange(n, dtype=np.float32).reshape((n // 3, 3))
    m = np.arange(n, dtype=np.float32).reshape((n // 4, 2, 2))

    wp.launch(inc_scalar, dim=n, inputs=[s], device=device)
    wp.launch(inc_vector, dim=n // 3, inputs=[v], device=device)
    wp.launch(inc_matrix, dim=n // 4, inputs=[m], device=device)

    expected = np.arange(1, n + 1, dtype=np.float32)

    assert_np_equal(s, expected)
    assert_np_equal(v.reshape(n), expected)
    assert_np_equal(m.reshape(n), expected)


@wp.kernel
def kernel_array_from_ptr(arr_orig: wp.array2d[wp.float32]):
    arr = wp.array(ptr=arr_orig.ptr, shape=(2, 3), dtype=wp.float32)
    arr[0, 0] = 1.0
    arr[0, 1] = 2.0
    arr[0, 2] = 3.0


def test_kernel_array_from_ptr(test, device):
    arr = wp.zeros(shape=(2, 3), dtype=wp.float32, device=device)
    wp.launch(kernel_array_from_ptr, dim=(1,), inputs=(arr,), device=device)
    assert_np_equal(arr.numpy(), np.array(((1.0, 2.0, 3.0), (0.0, 0.0, 0.0))))


@wp.struct
class MyStruct:
    a: wp.float32
    b: wp.float32
    c: wp.float32


@wp.kernel
def kernel_array_from_ptr_struct(arr_orig: wp.array[MyStruct]):
    arr = wp.array(ptr=arr_orig.ptr, shape=(2,), dtype=MyStruct)
    arr[0].a = 1.0
    arr[0].b = 2.0
    arr[0].c = 3.0
    arr[1].a = 4.0
    arr[1].b = 5.0
    arr[1].c = 6.0


def test_kernel_array_from_ptr_struct(test, device):
    arr = wp.zeros(shape=(2,), dtype=MyStruct, device=device)
    wp.launch(kernel_array_from_ptr_struct, dim=(1,), inputs=(arr,), device=device)
    arr_np = arr.numpy()
    expected = np.zeros_like(arr_np)
    expected[0] = (1.0, 2.0, 3.0)
    expected[1] = (4.0, 5.0, 6.0)
    assert_np_equal(arr_np, expected)


@wp.kernel
def kernel_array_from_ptr_variable_shape(
    ptr: wp.uint64,
    shape_x: int,
    shape_y: int,
):
    arr = wp.array(ptr=ptr, shape=(shape_x, shape_y), dtype=wp.float32)
    arr[0, 0] = 1.0
    arr[0, 1] = 2.0
    if shape_y > 2:
        arr[0, 2] = 3.0


def test_kernel_array_from_ptr_variable_shape(test, device):
    arr = wp.zeros(shape=(2, 3), dtype=wp.float32, device=device)
    wp.launch(kernel_array_from_ptr_variable_shape, dim=(1,), inputs=(arr.ptr, 2, 2), device=device)
    assert_np_equal(arr.numpy(), np.array(((1.0, 2.0, 0.0), (0.0, 0.0, 0.0))))
    wp.launch(kernel_array_from_ptr_variable_shape, dim=(1,), inputs=(arr.ptr, 2, 3), device=device)
    assert_np_equal(arr.numpy(), np.array(((1.0, 2.0, 3.0), (0.0, 0.0, 0.0))))


def test_array_from_ptr_pinned_on_cuda(test, device):
    """Verify that an array wrapping CUDA device memory never reports pinned memory, a property of host memory."""
    source = wp.zeros(4, dtype=wp.float32, device=device)
    arr = wp.array(ptr=source.ptr, dtype=wp.float32, shape=4, device=device, pinned=True)
    test.assertFalse(arr.pinned)


def test_array_shape_int_promotion(test, device):
    """Promote NumPy integer shape elements before capacity calculations.

    Convert them to Python integers to prevent 32-bit overflow.
    """
    for dtype in (np.int32, np.int64):
        arr = wp.zeros(np.array([4, 3, 2], dtype=dtype), dtype=wp.float32, device=device)
        test.assertEqual(arr.shape, (4, 3, 2))
        for s in arr.shape:
            test.assertIsInstance(s, int)


@wp.kernel
def multiply_by_two(x: wp.array[float], y: wp.array[float]):
    i = wp.tid()
    a = x[i]
    b = 2.0 * a
    y[i] = b


@wp.kernel
def multiply_by_three(x: wp.array[float], y: wp.array[float]):
    i = wp.tid()
    c = x[i]
    d = 3.0 * c
    y[i] = d


@wp.kernel
def add_one(x: wp.array[float], y: wp.array[float]):
    i = wp.tid()
    y[i] = x[i] + 1.0


def test_array_overwrite(test, device):
    N = 10

    x_a = wp.ones(N, dtype=float, requires_grad=True, device=device)
    x_b = wp.ones(N, dtype=float, requires_grad=True, device=device)
    y = wp.zeros(N, dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch(multiply_by_two, dim=N, inputs=[x_a, y], device=device)
        wp.launch(multiply_by_three, dim=N, inputs=[x_b, y], device=device)

    tape.backward(grads={y: wp.ones_like(y)})

    assert_np_equal(y.numpy(), np.full(N, fill_value=3.0, dtype=float))
    assert_np_equal(x_a.grad.numpy(), np.zeros(N, dtype=float))
    assert_np_equal(x_b.grad.numpy(), np.full(N, fill_value=3.0, dtype=float))
    assert_np_equal(y.grad.numpy(), np.zeros(N, dtype=float))


def test_retain_grad(test, device):
    N = 10

    x_a = wp.ones(N, dtype=float, requires_grad=True, device=device)
    x_b = wp.ones(N, dtype=float, requires_grad=True, device=device)
    y = wp.zeros(N, dtype=float, requires_grad=True, retain_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch(multiply_by_two, dim=N, inputs=[x_a, y], device=device)
        wp.launch(multiply_by_three, dim=N, inputs=[x_b, y], device=device)

    tape.backward(grads={y: wp.ones_like(y)})

    # Final value is from the last write (multiply_by_three)
    assert_np_equal(y.numpy(), np.full(N, fill_value=3.0, dtype=float))
    # With retain_grad=True, y.grad is NOT zeroed between kernel2 and kernel1 backward,
    # so kernel1 also sees the gradient and propagates 2.0 * 1.0 = 2.0 to x_a.grad
    assert_np_equal(x_a.grad.numpy(), np.full(N, fill_value=2.0, dtype=float))
    # x_b.grad should be 3.0 (derivative of 3*x)
    assert_np_equal(x_b.grad.numpy(), np.full(N, fill_value=3.0, dtype=float))
    # y.grad should be preserved (not zeroed) because retain_grad=True
    assert_np_equal(y.grad.numpy(), np.ones(N, dtype=float))


def test_retain_grad_validation(test, device):
    """Reject ``retain_grad`` when ``requires_grad`` is disabled."""
    with test.assertRaises(ValueError):
        wp.zeros(10, dtype=float, retain_grad=True, device=device)

    # Setting retain_grad via property without requires_grad should raise
    arr = wp.zeros(10, dtype=float, device=device)
    with test.assertRaises(ValueError):
        arr.retain_grad = True

    # Setting retain_grad via property with requires_grad should work
    arr.requires_grad = True
    arr.retain_grad = True
    test.assertTrue(arr.retain_grad)

    # Setting requires_grad=False should clear retain_grad
    arr.requires_grad = False
    test.assertFalse(arr.retain_grad)


def test_retain_grad_intermediate(test, device):
    N = 10

    x = wp.ones(N, dtype=float, requires_grad=True, device=device)
    y = wp.zeros(N, dtype=float, requires_grad=True, retain_grad=True, device=device)
    z = wp.zeros(N, dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch(multiply_by_two, dim=N, inputs=[x, y], device=device)
        wp.launch(add_one, dim=N, inputs=[y, z], device=device)

    tape.backward(grads={z: wp.ones_like(z)})

    # z = y + 1 = 2*x + 1, so dz/dx = 2
    assert_np_equal(x.grad.numpy(), np.full(N, fill_value=2.0, dtype=float))
    # y.grad should be preserved because retain_grad=True
    # dz/dy = 1
    assert_np_equal(y.grad.numpy(), np.ones(N, dtype=float))


@wp.kernel
def scale_2d(x: wp.array2d[float], y: wp.array2d[float]):
    i, j = wp.tid()
    y[i, j] = 2.0 * x[i, j]


@wp.kernel
def offset_2d(x: wp.array2d[float], y: wp.array2d[float]):
    i, j = wp.tid()
    y[i, j] = x[i, j] + 1.0


@wp.kernel
def scale_slice_2d(x: wp.array[float], y: wp.array2d[float]):
    i = wp.tid()
    y_slice = y[0:1, :]
    y_slice[0, i] = 2.0 * x[i]


@wp.kernel
def offset_row_2d(x: wp.array2d[float], y: wp.array[float]):
    i = wp.tid()
    y[i] = x[0, i] + 1.0


def test_retain_grad_2d(test, device):
    M, N = 4, 3

    x = wp.ones((M, N), dtype=float, requires_grad=True, device=device)
    y = wp.zeros((M, N), dtype=float, requires_grad=True, retain_grad=True, device=device)
    z = wp.zeros((M, N), dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch(scale_2d, dim=(M, N), inputs=[x, y], device=device)
        wp.launch(offset_2d, dim=(M, N), inputs=[y, z], device=device)

    tape.backward(grads={z: wp.ones_like(z)})

    # z = y + 1 = 2*x + 1, so dz/dx = 2
    assert_np_equal(x.grad.numpy(), np.full((M, N), fill_value=2.0, dtype=float))
    # y.grad should be preserved because retain_grad=True; dz/dy = 1
    assert_np_equal(y.grad.numpy(), np.ones((M, N), dtype=float))


def test_retain_grad_slice_view_store(test, device):
    N = 4

    x = wp.ones(N, dtype=float, requires_grad=True, device=device)
    y = wp.zeros((1, N), dtype=float, requires_grad=True, retain_grad=True, device=device)
    z = wp.zeros(N, dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch(scale_slice_2d, dim=N, inputs=[x, y], device=device)
        wp.launch(offset_row_2d, dim=N, inputs=[y, z], device=device)

    tape.backward(grads={z: wp.ones_like(z)})

    assert_np_equal(x.grad.numpy(), np.full(N, fill_value=2.0, dtype=float))
    assert_np_equal(y.grad.numpy(), np.zeros((1, N), dtype=float))


def test_array_from_int32_domain(test, device):
    expected_shape = (1504, 1080, 520)
    arr = wp.zeros(np.array(expected_shape, dtype=np.int32), dtype=wp.float32, device=device)
    test.assertEqual(arr.shape, expected_shape)
    test.assertEqual(arr.dtype, wp.float32)


def test_array_from_int64_domain(test, device):
    expected_shape = (1504, 1080, 520)
    arr = wp.zeros(np.array(expected_shape, dtype=np.int64), dtype=wp.float32, device=device)
    test.assertEqual(arr.shape, expected_shape)
    test.assertEqual(arr.dtype, wp.float32)


def test_numpy_array_interface(test, device):
    """Convert between NumPy and Warp arrays through ``__array_interface__``.

    Cover every scalar type supported by both libraries on CPU.
    """

    n = 10

    scalar_types = wp._src.types.scalar_types

    for dtype in scalar_types:
        if dtype is wp.bfloat16:
            # bfloat16 has no native NumPy type; .numpy() returns uint16,
            # so the round trip cannot recover the original dtype.
            continue

        # test round trip
        a1 = wp.zeros(n, dtype=dtype, device="cpu")
        na = np.array(a1)
        a2 = wp.array(na, device="cpu")

        assert a1.dtype == a2.dtype
        assert a1.shape == a2.shape
        assert a1.strides == a2.strides


def test_numpy_array_interface_empty(test, device):
    """Verify that NumPy accepts an empty Warp array through the array interface."""
    a = wp.zeros((1, 0), dtype=wp.vec2f, device=device)

    test.assertNotEqual(a.__array_interface__["data"][0], 0)

    na = np.asarray(a)

    test.assertEqual(na.shape, (1, 0, 2))
    test.assertEqual(na.dtype, np.dtype(np.float32))
    test.assertEqual(na.strides, (0, 8, 4))


def test_numpy_array_conversion(test, device):
    """Verify that implicit NumPy conversion is limited to CPU arrays."""
    a = wp.zeros((2, 3), dtype=wp.float32, device=device)

    if device.is_cpu:
        na = np.asarray(a)

        test.assertEqual(na.shape, (2, 3))
        test.assertEqual(na.dtype, np.dtype(np.float32))
        test.assertTrue(np.shares_memory(na, a.numpy()))

        converted_na = np.asarray(a, dtype=np.float64)
        test.assertEqual(converted_na.shape, (2, 3))
        test.assertEqual(converted_na.dtype, np.dtype(np.float64))
        test.assertFalse(np.shares_memory(converted_na, na))

        no_copy_na = np.array(a, dtype=np.float32, copy=False)
        test.assertTrue(np.shares_memory(no_copy_na, na))

        copied_na = np.array(a, copy=True)
        test.assertFalse(np.shares_memory(copied_na, na))
        return

    na = a.numpy()

    np.testing.assert_array_equal(na, np.zeros((2, 3), dtype=np.float32))
    test.assertEqual(na.shape, (2, 3))
    test.assertEqual(na.dtype, np.dtype(np.float32))

    errors = []
    conversions = (
        ("default dtype", lambda: np.asarray(a)),
        ("requested dtype", lambda: np.asarray(a, dtype=np.float64)),
    )
    for label, convert in conversions:
        with test.subTest(label):
            with test.assertRaises(TypeError) as context:
                convert()
            errors.append(str(context.exception))

    test.assertEqual(errors[0], errors[1])
    test.assertIn(str(device), errors[0])
    test.assertIn("implicit NumPy conversion", errors[0])
    test.assertIn("array.numpy()", errors[0])


@wp.kernel
def kernel_indexing_types(
    arr_1d: wp.array[wp.int32],
    arr_2d: wp.array2d[wp.int32],
    arr_3d: wp.array3d[wp.int32],
    arr_4d: wp.array4d[wp.int32],
):
    x = arr_1d[wp.uint8(0)]
    y = arr_1d[wp.int16(1)]
    z = arr_1d[wp.uint32(2)]
    w = arr_1d[wp.int64(3)]

    x = arr_2d[wp.uint8(0), wp.uint8(0)]
    y = arr_2d[wp.int16(1), wp.int16(1)]
    z = arr_2d[wp.uint32(2), wp.uint32(2)]
    w = arr_2d[wp.int64(3), wp.int64(3)]

    x = arr_3d[wp.uint8(0), wp.uint8(0), wp.uint8(0)]
    y = arr_3d[wp.int16(1), wp.int16(1), wp.int16(1)]
    z = arr_3d[wp.uint32(2), wp.uint32(2), wp.uint32(2)]
    w = arr_3d[wp.int64(3), wp.int64(3), wp.int64(3)]

    x = arr_4d[wp.uint8(0), wp.uint8(0), wp.uint8(0), wp.uint8(0)]
    y = arr_4d[wp.int16(1), wp.int16(1), wp.int16(1), wp.int16(1)]
    z = arr_4d[wp.uint32(2), wp.uint32(2), wp.uint32(2), wp.uint32(2)]
    w = arr_4d[wp.int64(3), wp.int64(3), wp.int64(3), wp.int64(3)]

    arr_1d[wp.uint8(0)] = 123
    arr_1d[wp.int16(1)] = 123
    arr_1d[wp.uint32(2)] = 123
    arr_1d[wp.int64(3)] = 123

    arr_2d[wp.uint8(0), wp.uint8(0)] = 123
    arr_2d[wp.int16(1), wp.int16(1)] = 123
    arr_2d[wp.uint32(2), wp.uint32(2)] = 123
    arr_2d[wp.int64(3), wp.int64(3)] = 123

    arr_3d[wp.uint8(0), wp.uint8(0), wp.uint8(0)] = 123
    arr_3d[wp.int16(1), wp.int16(1), wp.int16(1)] = 123
    arr_3d[wp.uint32(2), wp.uint32(2), wp.uint32(2)] = 123
    arr_3d[wp.int64(3), wp.int64(3), wp.int64(3)] = 123

    arr_4d[wp.uint8(0), wp.uint8(0), wp.uint8(0), wp.uint8(0)] = 123
    arr_4d[wp.int16(1), wp.int16(1), wp.int16(1), wp.int16(1)] = 123
    arr_4d[wp.uint32(2), wp.uint32(2), wp.uint32(2), wp.uint32(2)] = 123
    arr_4d[wp.int64(3), wp.int64(3), wp.int64(3), wp.int64(3)] = 123

    wp.atomic_add(arr_1d, wp.uint8(0), 123)
    wp.atomic_sub(arr_1d, wp.int16(1), 123)
    wp.atomic_min(arr_1d, wp.uint32(2), 123)
    wp.atomic_max(arr_1d, wp.int64(3), 123)

    wp.atomic_add(arr_2d, wp.uint8(0), wp.uint8(0), 123)
    wp.atomic_sub(arr_2d, wp.int16(1), wp.int16(1), 123)
    wp.atomic_min(arr_2d, wp.uint32(2), wp.uint32(2), 123)
    wp.atomic_max(arr_2d, wp.int64(3), wp.int64(3), 123)

    wp.atomic_add(arr_3d, wp.uint8(0), wp.uint8(0), wp.uint8(0), 123)
    wp.atomic_sub(arr_3d, wp.int16(1), wp.int16(1), wp.int16(1), 123)
    wp.atomic_min(arr_3d, wp.uint32(2), wp.uint32(2), wp.uint32(2), 123)
    wp.atomic_max(arr_3d, wp.int64(3), wp.int64(3), wp.int64(3), 123)

    wp.atomic_add(arr_4d, wp.uint8(0), wp.uint8(0), wp.uint8(0), wp.uint8(0), 123)
    wp.atomic_sub(arr_4d, wp.int16(1), wp.int16(1), wp.int16(1), wp.int16(1), 123)
    wp.atomic_min(arr_4d, wp.uint32(2), wp.uint32(2), wp.uint32(2), wp.uint32(2), 123)
    wp.atomic_max(arr_4d, wp.int64(3), wp.int64(3), wp.int64(3), wp.int64(3), 123)


def test_indexing_types(test, device):
    arr_1d = wp.zeros(shape=(4,), dtype=wp.int32, device=device)
    arr_2d = wp.zeros(shape=(4, 4), dtype=wp.int32, device=device)
    arr_3d = wp.zeros(shape=(4, 4, 4), dtype=wp.int32, device=device)
    arr_4d = wp.zeros(shape=(4, 4, 4, 4), dtype=wp.int32, device=device)
    wp.launch(
        kernel=kernel_indexing_types,
        dim=1,
        inputs=(arr_1d, arr_2d, arr_3d, arr_4d),
        device=device,
    )


def test_alloc_strides(test, device):
    def test_transposed(shape, dtype):
        # allocate without specifying strides
        a1 = wp.zeros(shape, dtype=dtype)

        # allocate with contiguous strides
        strides = wp._src.types.strides_from_shape(shape, dtype)
        a2 = wp.zeros(shape, dtype=dtype, strides=strides)

        # allocate with transposed (reversed) shape/strides
        rshape = shape[::-1]
        rstrides = strides[::-1]
        a3 = wp.zeros(rshape, dtype=dtype, strides=rstrides)

        # ensure that correct capacity was allocated
        assert a2.capacity == a1.capacity
        assert a3.capacity == a1.capacity

    with wp.ScopedDevice(device):
        shapes = [(5, 5), (5, 3), (3, 5), (2, 3, 4), (4, 2, 3), (3, 2, 4)]
        for shape in shapes:
            with test.subTest(msg=f"shape={shape}"):
                test_transposed(shape, wp.int8)
                test_transposed(shape, wp.float32)
                test_transposed(shape, wp.vec3)

        # Allocate gapped layouts whose required capacity includes contributions from multiple strides.
        stride_cases = [
            ((3, 3), (16, 12)),
            ((2, 3, 4), (40, 16, 4)),
        ]
        for shape, strides in stride_cases:
            with test.subTest(msg=f"shape={shape}, strides={strides}"):
                a = wp.empty(shape, dtype=wp.int32, strides=strides)
                expected_capacity = np.dtype(np.int32).itemsize + sum(
                    (dim - 1) * stride for dim, stride in zip(shape, strides, strict=True)
                )
                test.assertEqual(a.capacity, expected_capacity)

        # allocate an empty array with custom strides
        a = wp.empty((0, 3), dtype=wp.int32, strides=(4, 16))
        test.assertEqual(a.capacity, 0)
        test.assertIsNone(a.ptr)

        # wrong number of strides should be rejected during construction
        with test.assertRaisesRegex(ValueError, "Invalid number of strides, expected 2 strides, got 1"):
            wp.empty((0, 3), dtype=wp.int32, strides=(4,))

        # allocating with negative strides is unsupported
        with test.assertRaisesRegex(NotImplementedError, "Negative strides"):
            wp.empty((3, 3), dtype=wp.int32, strides=(16, -4))


def test_casting(test, device):
    idxs = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
    idxs = wp.array(idxs, device=device, dtype=wp.int32).reshape((-1, 3))
    idxs = wp.array(idxs, shape=idxs.shape[0], dtype=wp.vec3i, device=device)
    assert idxs.dtype is wp.vec3i
    assert idxs.shape == (4,)
    assert idxs.strides == (12,)


@wp.kernel
def array_len_kernel(
    a1: wp.array[int],
    a2: wp.array3d[float],
    out: wp.array[int],
):
    length = len(a1)
    wp.expect_eq(len(a1), 123)
    out[0] = len(a1)

    length = len(a2)
    wp.expect_eq(len(a2), 2)
    out[1] = len(a2)


def test_array_len(test, device):
    a1 = wp.zeros(123, dtype=int, device=device)
    a2 = wp.zeros((2, 3, 4), dtype=float, device=device)
    out = wp.empty(2, dtype=int, device=device)
    wp.launch(
        array_len_kernel,
        dim=(1,),
        inputs=(
            a1,
            a2,
        ),
        outputs=(out,),
        device=device,
    )

    test.assertEqual(out.numpy()[0], 123)
    test.assertEqual(out.numpy()[1], 2)


def test_cuda_interface_conversion(test, device):
    class MyArrayInterface:
        def __init__(self, data, npdtype):
            self.data = np.array(data, dtype=npdtype)
            self.__array_interface__ = self.data.__array_interface__
            self.__cuda_array_interface__ = self.data.__array_interface__
            self.__len__ = self.data.__len__

    array = MyArrayInterface((1, 2, 3), np.int8)
    wp_array = wp.array(array, dtype=wp.int8, device=device)
    assert wp_array.ptr != 0

    array = MyArrayInterface((1, 2, 3), np.float32)
    wp_array = wp.array(array, dtype=wp.float32, device=device)
    assert wp_array.ptr != 0

    array = MyArrayInterface((1, 2, 3), np.float32)
    wp_array = wp.array(array, dtype=wp.vec3, device=device)
    assert wp_array.ptr != 0

    array = MyArrayInterface((1, 2, 3, 4), np.float32)
    wp_array = wp.array(array, dtype=wp.mat22, device=device)
    assert wp_array.ptr != 0


@wp.kernel
def test_array1d_slicing_kernel(arr: wp.array1d[int]):
    sub = arr[:3]
    wp.expect_eq(sub.ndim, 1)
    wp.expect_eq(sub.shape[0], 3)
    wp.expect_eq(sub.shape[1], 0)
    wp.expect_eq(sub[0], 0)
    wp.expect_eq(sub[2], 2)

    sub = arr[3:5]
    wp.expect_eq(sub.ndim, 1)
    wp.expect_eq(sub.shape[0], 2)
    wp.expect_eq(sub.shape[1], 0)
    wp.expect_eq(sub[0], 3)
    wp.expect_eq(sub[1], 4)

    sub = arr[3::-1]
    wp.expect_eq(sub.ndim, 1)
    wp.expect_eq(sub.shape[0], 4)
    wp.expect_eq(sub.shape[1], 0)
    wp.expect_eq(sub[0], 3)
    wp.expect_eq(sub[3], 0)

    sub = arr[::-3]
    sub = sub[::2]
    wp.expect_eq(sub.ndim, 1)
    wp.expect_eq(sub.shape[0], 3)
    wp.expect_eq(sub.shape[1], 0)
    wp.expect_eq(sub[0], 15)
    wp.expect_eq(sub[2], 3)


def test_array1d_slicing(test, device):
    arr = wp.array(tuple(range(16)), dtype=int, device=device)
    wp.launch(test_array1d_slicing_kernel, dim=1, inputs=(arr,), device=device)


@wp.kernel
def test_array2d_slicing_kernel(arr: wp.array2d[int]):
    sub = arr[:2]
    wp.expect_eq(sub.ndim, 2)
    wp.expect_eq(sub.shape[0], 2)
    wp.expect_eq(sub.shape[1], 4)
    wp.expect_eq(sub.shape[2], 0)
    wp.expect_eq(sub[0, 0], 0)
    wp.expect_eq(sub[1, 3], 7)

    sub = arr[:2, 1]
    wp.expect_eq(sub.ndim, 1)
    wp.expect_eq(sub.shape[0], 2)
    wp.expect_eq(sub.shape[1], 0)
    wp.expect_eq(sub[0], 1)
    wp.expect_eq(sub[1], 5)

    sub = arr[-4, :3]
    wp.expect_eq(sub.ndim, 1)
    wp.expect_eq(sub.shape[0], 3)
    wp.expect_eq(sub.shape[1], 0)
    wp.expect_eq(sub[0], 16)
    wp.expect_eq(sub[2], 18)

    sub = arr[3:5, 3:1:-1]
    wp.expect_eq(sub.ndim, 2)
    wp.expect_eq(sub.shape[0], 2)
    wp.expect_eq(sub.shape[1], 2)
    wp.expect_eq(sub.shape[2], 0)
    wp.expect_eq(sub[0, 0], 15)
    wp.expect_eq(sub[1, 1], 18)

    sub = arr[::4]
    sub = sub[:, ::-3]
    wp.expect_eq(sub.ndim, 2)
    wp.expect_eq(sub.shape[0], 2)
    wp.expect_eq(sub.shape[1], 2)
    wp.expect_eq(sub.shape[2], 0)
    wp.expect_eq(sub[0, 0], 3)
    wp.expect_eq(sub[1, 1], 16)


def test_array2d_slicing(test, device):
    arr = wp.array(tuple(range(32)), dtype=int, shape=(8, 4), device=device)
    wp.launch(test_array2d_slicing_kernel, dim=1, inputs=(arr,), device=device)


# Keep the fatal-path subprocess from compiling the entire test_array module.
@wp.kernel(module="unique")
def dynamic_array_slice_kernel(
    array: wp.array2d[int],
    start: int,
    stop: int,
    step: int,
    output: wp.array[int],
):
    view = array[start:stop:step, 1]
    output[0] = view.shape[0]
    output[1] = view[0]
    output[2] = view[view.shape[0] - 1]


def test_dynamic_array_slice(test, device):
    """Verify that dynamic array slices handle positive and negative runtime steps."""
    array = wp.array(tuple(range(18)), dtype=int, shape=(6, 3), device=device)
    cases = (
        ("positive", 1, 6, 2, np.array([3, 4, 16], dtype=np.int32)),
        ("negative", 5, 0, -2, np.array([3, 16, 4], dtype=np.int32)),
    )

    for name, start, stop, step, expected in cases:
        with test.subTest(name=name):
            output = wp.empty(3, dtype=int, device=device)
            wp.launch(
                dynamic_array_slice_kernel,
                dim=1,
                inputs=[array, start, stop, step, output],
                device=device,
            )
            np.testing.assert_array_equal(output.numpy(), expected)


def _trigger_runtime_zero_step(device_alias: str):
    """Trigger a runtime zero-step array slice on the requested device."""
    with wp.ScopedDevice(device_alias):
        array = wp.array(tuple(range(18)), dtype=int, shape=(6, 3))
        output = wp.empty(3, dtype=int)
        wp.launch(dynamic_array_slice_kernel, dim=1, inputs=[array, 0, 6, 0, output])
        wp.synchronize_device()


def _run_runtime_zero_step_subprocess(device_alias: str, timeout: int = 120):
    """Run a runtime zero-step slice in an isolated child process.

    CPU execution aborts, while CUDA execution leaves the context unusable
    after trapping.
    """
    return run_python_subprocess(
        "import sys; from warp.tests.test_array import _trigger_runtime_zero_step; "
        "_trigger_runtime_zero_step(sys.argv[1])",
        device_alias,
        timeout=timeout,
        hide_gpu=device_alias == "cpu",
    )


def test_array_runtime_zero_step(test, device):
    """Verify that runtime zero-step array slices fail on each backend.

    Run each case in a subprocess because the CPU path aborts and the CUDA
    path leaves the context unusable after trapping.
    """
    if sys.platform == "win32" and device.is_cuda:
        test.skipTest(
            "Skip on Windows because the intentional CUDA trap may destabilize release-qualification systems."
        )

    result = _run_runtime_zero_step_subprocess(device.alias)
    output = result.stdout + result.stderr
    test.assertRegex(output, "slice step cannot be zero")
    if device.is_cuda:
        test.assertRegex(output, "Warp CUDA error")
    else:
        test.assertNotEqual(result.returncode, 0)


@wp.kernel
def test_array3d_slicing_kernel(arr: wp.array3d[int]):
    sub = arr[-1:]
    wp.expect_eq(sub.ndim, 3)
    wp.expect_eq(sub.shape[0], 1)
    wp.expect_eq(sub.shape[1], 8)
    wp.expect_eq(sub.shape[2], 4)
    wp.expect_eq(sub.shape[3], 0)
    wp.expect_eq(sub[0, 0, 0], 32)
    wp.expect_eq(sub[0, 7, 3], 63)

    sub = arr[:2, -3]
    wp.expect_eq(sub.ndim, 2)
    wp.expect_eq(sub.shape[0], 2)
    wp.expect_eq(sub.shape[1], 4)
    wp.expect_eq(sub.shape[2], 0)
    wp.expect_eq(sub[0, 0], 20)
    wp.expect_eq(sub[1, 3], 55)

    sub = arr[1, 2:]
    wp.expect_eq(sub.ndim, 2)
    wp.expect_eq(sub.shape[0], 6)
    wp.expect_eq(sub.shape[1], 4)
    wp.expect_eq(sub.shape[2], 0)
    wp.expect_eq(sub[0, 0], 40)
    wp.expect_eq(sub[5, 3], 63)

    sub = arr[:1, 3:1:-1]
    wp.expect_eq(sub.ndim, 3)
    wp.expect_eq(sub.shape[0], 1)
    wp.expect_eq(sub.shape[1], 2)
    wp.expect_eq(sub.shape[2], 4)
    wp.expect_eq(sub.shape[3], 0)
    wp.expect_eq(sub[0, 0, 0], 12)
    wp.expect_eq(sub[0, 1, 3], 11)

    sub = arr[::-2, 1, 3]
    wp.expect_eq(sub.ndim, 1)
    wp.expect_eq(sub.shape[0], 1)
    wp.expect_eq(sub.shape[1], 0)
    wp.expect_eq(sub[0], 39)

    sub = arr[0, 2:5, -3]
    wp.expect_eq(sub.ndim, 1)
    wp.expect_eq(sub.shape[0], 3)
    wp.expect_eq(sub.shape[1], 0)
    wp.expect_eq(sub[0], 9)
    wp.expect_eq(sub[2], 17)

    sub = arr[0, -2, ::2]
    wp.expect_eq(sub.ndim, 1)
    wp.expect_eq(sub.shape[0], 2)
    wp.expect_eq(sub.shape[1], 0)
    wp.expect_eq(sub[0], 24)
    wp.expect_eq(sub[1], 26)

    sub = arr[-1:, :5:2, 0]
    wp.expect_eq(sub.ndim, 2)
    wp.expect_eq(sub.shape[0], 1)
    wp.expect_eq(sub.shape[1], 3)
    wp.expect_eq(sub.shape[2], 0)
    wp.expect_eq(sub[0, 0], 32)
    wp.expect_eq(sub[0, 2], 48)

    sub = arr[:, 0, ::2]
    wp.expect_eq(sub.ndim, 2)
    wp.expect_eq(sub.shape[0], 2)
    wp.expect_eq(sub.shape[1], 2)
    wp.expect_eq(sub.shape[2], 0)
    wp.expect_eq(sub[0, 0], 0)
    wp.expect_eq(sub[1, 1], 34)

    sub = arr[1, ::-4, ::-3]
    wp.expect_eq(sub.ndim, 2)
    wp.expect_eq(sub.shape[0], 2)
    wp.expect_eq(sub.shape[1], 2)
    wp.expect_eq(sub.shape[2], 0)
    wp.expect_eq(sub[0, 0], 63)
    wp.expect_eq(sub[1, 1], 44)

    sub = arr[::2, :3:, -2:]
    wp.expect_eq(sub.ndim, 3)
    wp.expect_eq(sub.shape[0], 1)
    wp.expect_eq(sub.shape[1], 3)
    wp.expect_eq(sub.shape[2], 2)
    wp.expect_eq(sub.shape[3], 0)
    wp.expect_eq(sub[0, 0, 0], 2)
    wp.expect_eq(sub[0, 2, 1], 11)

    sub = arr[:, :1]
    sub = sub[:, :, :2]
    wp.expect_eq(sub.ndim, 3)
    wp.expect_eq(sub.shape[0], 2)
    wp.expect_eq(sub.shape[1], 1)
    wp.expect_eq(sub.shape[2], 2)
    wp.expect_eq(sub.shape[3], 0)
    wp.expect_eq(sub[0, 0, 0], 0)
    wp.expect_eq(sub[1, 0, 1], 33)


def test_array3d_slicing(test, device):
    arr = wp.array(tuple(range(64)), dtype=int, shape=(2, 8, 4), device=device)
    wp.launch(test_array3d_slicing_kernel, dim=1, inputs=(arr,), device=device)


@wp.kernel
def test_array4d_slicing_kernel(arr: wp.array4d[int]):
    sub = arr[:1]
    wp.expect_eq(sub.ndim, 4)
    wp.expect_eq(sub.shape[0], 1)
    wp.expect_eq(sub.shape[1], 2)
    wp.expect_eq(sub.shape[2], 2)
    wp.expect_eq(sub.shape[3], 4)
    wp.expect_eq(sub[0, 0, 0, 0], 0)
    wp.expect_eq(sub[0, 1, 1, 3], 15)

    sub = arr[2:, 0]
    wp.expect_eq(sub.ndim, 3)
    wp.expect_eq(sub.shape[0], 2)
    wp.expect_eq(sub.shape[1], 2)
    wp.expect_eq(sub.shape[2], 4)
    wp.expect_eq(sub.shape[3], 0)
    wp.expect_eq(sub[0, 0, 0], 32)
    wp.expect_eq(sub[1, 1, 3], 55)

    sub = arr[-1, -1:]
    wp.expect_eq(sub.ndim, 3)
    wp.expect_eq(sub.shape[0], 1)
    wp.expect_eq(sub.shape[1], 2)
    wp.expect_eq(sub.shape[2], 4)
    wp.expect_eq(sub.shape[3], 0)
    wp.expect_eq(sub[0, 0, 0], 56)
    wp.expect_eq(sub[0, 1, 3], 63)

    sub = arr[3:4, :1]
    wp.expect_eq(sub.ndim, 4)
    wp.expect_eq(sub.shape[0], 1)
    wp.expect_eq(sub.shape[1], 1)
    wp.expect_eq(sub.shape[2], 2)
    wp.expect_eq(sub.shape[3], 4)
    wp.expect_eq(sub[0, 0, 0, 0], 48)
    wp.expect_eq(sub[0, 0, 1, 3], 55)

    sub = arr[2::, 0, -1]
    wp.expect_eq(sub.ndim, 2)
    wp.expect_eq(sub.shape[0], 2)
    wp.expect_eq(sub.shape[1], 4)
    wp.expect_eq(sub.shape[2], 0)
    wp.expect_eq(sub[0, 0], 36)
    wp.expect_eq(sub[1, 3], 55)

    sub = arr[-2, ::2, -2]
    wp.expect_eq(sub.ndim, 2)
    wp.expect_eq(sub.shape[0], 1)
    wp.expect_eq(sub.shape[1], 4)
    wp.expect_eq(sub.shape[2], 0)
    wp.expect_eq(sub[0, 0], 32)
    wp.expect_eq(sub[0, 3], 35)

    sub = arr[1, -1, ::-3]
    wp.expect_eq(sub.ndim, 2)
    wp.expect_eq(sub.shape[0], 1)
    wp.expect_eq(sub.shape[1], 4)
    wp.expect_eq(sub.shape[2], 0)
    wp.expect_eq(sub[0, 0], 28)
    wp.expect_eq(sub[0, 3], 31)

    sub = arr[1::2, :-1, 0]
    wp.expect_eq(sub.ndim, 3)
    wp.expect_eq(sub.shape[0], 2)
    wp.expect_eq(sub.shape[1], 1)
    wp.expect_eq(sub.shape[2], 4)
    wp.expect_eq(sub.shape[3], 0)
    wp.expect_eq(sub[0, 0, 0], 16)
    wp.expect_eq(sub[1, 0, 3], 51)

    sub = arr[:2, 1, 1:]
    wp.expect_eq(sub.ndim, 3)
    wp.expect_eq(sub.shape[0], 2)
    wp.expect_eq(sub.shape[1], 1)
    wp.expect_eq(sub.shape[2], 4)
    wp.expect_eq(sub.shape[3], 0)
    wp.expect_eq(sub[0, 0, 0], 12)
    wp.expect_eq(sub[1, 0, 3], 31)

    sub = arr[-1, :1, ::-3]
    wp.expect_eq(sub.ndim, 3)
    wp.expect_eq(sub.shape[0], 1)
    wp.expect_eq(sub.shape[1], 1)
    wp.expect_eq(sub.shape[2], 4)
    wp.expect_eq(sub.shape[3], 0)
    wp.expect_eq(sub[0, 0, 0], 52)
    wp.expect_eq(sub[0, 0, 3], 55)

    sub = arr[::-4, :1, 1:]
    wp.expect_eq(sub.ndim, 4)
    wp.expect_eq(sub.shape[0], 1)
    wp.expect_eq(sub.shape[1], 1)
    wp.expect_eq(sub.shape[2], 1)
    wp.expect_eq(sub.shape[3], 4)
    wp.expect_eq(sub[0, 0, 0, 0], 52)
    wp.expect_eq(sub[0, 0, 0, 3], 55)

    sub = arr[:2, 0, 1, 2]
    wp.expect_eq(sub.ndim, 1)
    wp.expect_eq(sub.shape[0], 2)
    wp.expect_eq(sub.shape[1], 0)
    wp.expect_eq(sub[0], 6)
    wp.expect_eq(sub[1], 22)

    sub = arr[-3, ::2, 0, 2]
    wp.expect_eq(sub.ndim, 1)
    wp.expect_eq(sub.shape[0], 1)
    wp.expect_eq(sub.shape[1], 0)
    wp.expect_eq(sub[0], 18)

    sub = arr[2, 0, :-1, 1]
    wp.expect_eq(sub.ndim, 1)
    wp.expect_eq(sub.shape[0], 1)
    wp.expect_eq(sub.shape[1], 0)
    wp.expect_eq(sub[0], 33)

    sub = arr[1, 0, 1, :]
    wp.expect_eq(sub.ndim, 1)
    wp.expect_eq(sub.shape[0], 4)
    wp.expect_eq(sub.shape[1], 0)
    wp.expect_eq(sub[0], 20)
    wp.expect_eq(sub[3], 23)

    sub = arr[1:, :2, 1, -3]
    wp.expect_eq(sub.ndim, 2)
    wp.expect_eq(sub.shape[0], 3)
    wp.expect_eq(sub.shape[1], 2)
    wp.expect_eq(sub.shape[2], 0)
    wp.expect_eq(sub[0, 0], 21)
    wp.expect_eq(sub[2, 1], 61)

    sub = arr[2:, 0, :2, 1]
    wp.expect_eq(sub.ndim, 2)
    wp.expect_eq(sub.shape[0], 2)
    wp.expect_eq(sub.shape[1], 2)
    wp.expect_eq(sub.shape[2], 0)
    wp.expect_eq(sub[0, 0], 33)
    wp.expect_eq(sub[1, 1], 53)

    sub = arr[::-2, 0, 0, ::3]
    wp.expect_eq(sub.ndim, 2)
    wp.expect_eq(sub.shape[0], 2)
    wp.expect_eq(sub.shape[1], 2)
    wp.expect_eq(sub.shape[2], 0)
    wp.expect_eq(sub[0, 0], 48)
    wp.expect_eq(sub[1, 1], 19)

    sub = arr[-2, 1:2, ::-1, 0]
    wp.expect_eq(sub.ndim, 2)
    wp.expect_eq(sub.shape[0], 1)
    wp.expect_eq(sub.shape[1], 2)
    wp.expect_eq(sub.shape[2], 0)
    wp.expect_eq(sub[0, 0], 44)
    wp.expect_eq(sub[0, 1], 40)

    sub = arr[1, :2, 0, ::-2]
    wp.expect_eq(sub.ndim, 2)
    wp.expect_eq(sub.shape[0], 2)
    wp.expect_eq(sub.shape[1], 2)
    wp.expect_eq(sub.shape[2], 0)
    wp.expect_eq(sub[0, 0], 19)
    wp.expect_eq(sub[1, 1], 25)

    sub = arr[-1, 0, ::3, -4:-1]
    wp.expect_eq(sub.ndim, 2)
    wp.expect_eq(sub.shape[0], 1)
    wp.expect_eq(sub.shape[1], 3)
    wp.expect_eq(sub.shape[2], 0)
    wp.expect_eq(sub[0, 0], 48)
    wp.expect_eq(sub[0, 2], 50)

    sub = arr[-2:, 1:2, ::3, 1]
    wp.expect_eq(sub.ndim, 3)
    wp.expect_eq(sub.shape[0], 2)
    wp.expect_eq(sub.shape[1], 1)
    wp.expect_eq(sub.shape[2], 1)
    wp.expect_eq(sub.shape[3], 0)
    wp.expect_eq(sub[0, 0, 0], 41)
    wp.expect_eq(sub[1, 0, 0], 57)

    sub = arr[:1, :, 1, -2:]
    wp.expect_eq(sub.ndim, 3)
    wp.expect_eq(sub.shape[0], 1)
    wp.expect_eq(sub.shape[1], 2)
    wp.expect_eq(sub.shape[2], 2)
    wp.expect_eq(sub.shape[3], 0)
    wp.expect_eq(sub[0, 0, 0], 6)
    wp.expect_eq(sub[0, 1, 1], 15)

    sub = arr[:2:-1, 0, -1:, ::-1]
    wp.expect_eq(sub.ndim, 3)
    wp.expect_eq(sub.shape[0], 1)
    wp.expect_eq(sub.shape[1], 1)
    wp.expect_eq(sub.shape[2], 4)
    wp.expect_eq(sub.shape[3], 0)
    wp.expect_eq(sub[0, 0, 0], 55)
    wp.expect_eq(sub[0, 0, 3], 52)

    sub = arr[-2, ::-1, -2:, 1:3]
    wp.expect_eq(sub.ndim, 3)
    wp.expect_eq(sub.shape[0], 2)
    wp.expect_eq(sub.shape[1], 2)
    wp.expect_eq(sub.shape[2], 2)
    wp.expect_eq(sub.shape[3], 0)
    wp.expect_eq(sub[0, 0, 0], 41)
    wp.expect_eq(sub[1, 1, 1], 38)

    sub = arr[:2, 1:, 1:, :-2]
    wp.expect_eq(sub.ndim, 4)
    wp.expect_eq(sub.shape[0], 2)
    wp.expect_eq(sub.shape[1], 1)
    wp.expect_eq(sub.shape[2], 1)
    wp.expect_eq(sub.shape[3], 2)
    wp.expect_eq(sub[0, 0, 0, 0], 12)
    wp.expect_eq(sub[1, 0, 0, 1], 29)

    sub = arr[-2:, 1, ::-1]
    sub = sub[::2]
    wp.expect_eq(sub.ndim, 3)
    wp.expect_eq(sub.shape[0], 1)
    wp.expect_eq(sub.shape[1], 2)
    wp.expect_eq(sub.shape[2], 4)
    wp.expect_eq(sub.shape[3], 0)
    wp.expect_eq(sub[0, 0, 0], 44)
    wp.expect_eq(sub[0, 1, 3], 43)


def test_array4d_slicing(test, device):
    arr = wp.array(tuple(range(64)), dtype=int, shape=(4, 2, 2, 4), device=device)
    wp.launch(test_array4d_slicing_kernel, dim=1, inputs=(arr,), device=device)


def test_graph_fill_vecmat(test, device):
    """Make sure the fill value persists with the graph."""

    def _fill_vecmat(vecmat_arr, scalar_value):
        # fill array with a local/temporary value, which must be retained by the graph
        vecmat_arr.fill_(vecmat_arr.dtype(scalar_value))

    def _run_tests(arrays):
        # create captures using temporary fill values, different for each array
        captures = []
        for i, arr in enumerate(arrays):
            scalar_value = i + 1
            with wp.ScopedCapture(force_module_load=False) as capture:
                _fill_vecmat(arr, scalar_value)
            captures.append(capture)

        # make sure each graph fills its array with the correct value
        for i, arr in enumerate(arrays):
            with test.subTest(msg=f"array type={type(arr)}, dtype={arr.dtype}"):
                wp.capture_launch(captures[i].graph)

                expected_scalar_value = i + 1
                np_dtype = wp.dtype_to_numpy(arr.dtype._wp_scalar_type_)
                np_shape = (*arr.shape, *arr.dtype._shape_)
                expected = np.full(np_shape, expected_scalar_value, dtype=np_dtype)

                assert_np_equal(arr.numpy(), expected)

    with wp.ScopedDevice(device):
        # create arrays with different vector/matrix types
        n = 1000
        contiguous_arrays = []
        strided_arrays = []
        indexed_arrays = []
        indices = wp.array(np.arange(n, dtype=np.int32))
        for vectype in wp._src.types.vector_types:
            contiguous_arrays.append(wp.zeros(n, dtype=vectype))
            strided_arrays.append(wp.zeros(n * 2, dtype=vectype)[::2])
            indexed_arrays.append(wp.zeros(n, dtype=vectype)[indices])

        # test the different array types
        _run_tests(contiguous_arrays)
        _run_tests(strided_arrays)
        _run_tests(indexed_arrays)


@wp.struct
class WideAccessStruct:
    a: wp.vec3
    b: float


@wp.struct
class WideAccessStructU64:
    a: wp.uint64
    b: wp.uint64


WIDE_ACCESS_TYPES = (
    wp.vec2,
    wp.vec4,
    wp.quat,
    wp.mat44,
    wp.spatial_vector,
    wp.vec2d,
    wp.vec2h,
    wp.vec4h,
    wp.vec4ub,
    wp.vec2ul,
    wp.vec3,
    wp.types.vector(10, wp.float16),
    wp.types.matrix((3, 3), wp.float16),
    WideAccessStruct,
    WideAccessStructU64,
)
WIDE_ACCESS_SCALARS = {WideAccessStruct: wp.float32, WideAccessStructU64: wp.uint64}


@wp.kernel
def copy_elements(src: wp.array[Any], dst: wp.array[Any]):
    i = wp.tid()
    dst[i] = src[i]


@wp.kernel
def copy_elements_loop(src: wp.array[Any], dst: wp.array[Any], count: int):
    i = wp.tid()
    for j in range(i * count, wp.min((i + 1) * count, dst.shape[0])):
        dst[j] = src[j]


@wp.kernel
def copy_elements_2d(src: wp.array2d[Any], dst: wp.array2d[Any]):
    i, j = wp.tid()
    dst[i, j] = src[i, j]


@wp.kernel
def copy_elements_indexed(src: wp.indexedarray[Any], dst: wp.indexedarray[Any]):
    i = wp.tid()
    dst[i] = src[i]


for _dtype in WIDE_ACCESS_TYPES:
    wp.overload(copy_elements, {"src": wp.array[_dtype], "dst": wp.array[_dtype]})
    wp.overload(copy_elements_loop, {"src": wp.array[_dtype], "dst": wp.array[_dtype], "count": int})
    wp.overload(copy_elements_2d, {"src": wp.array2d[_dtype], "dst": wp.array2d[_dtype]})
    if _dtype not in WIDE_ACCESS_SCALARS:
        wp.overload(copy_elements_indexed, {"src": wp.indexedarray[_dtype], "dst": wp.indexedarray[_dtype]})


def _wide_access_case(dtype, device, nbytes):
    """Return the element and scalar sizes, source bytes, and source and destination buffers."""
    size = wp._src.types.type_size_in_bytes(dtype)
    scalar_type = WIDE_ACCESS_SCALARS.get(dtype) or dtype._wp_scalar_type_
    scalar_size = wp._src.types.type_size_in_bytes(scalar_type)
    count = nbytes // scalar_size + 1
    src_bytes = (np.arange(count) % 251).astype(wp.dtype_to_numpy(scalar_type)).view(np.uint8)[:nbytes]
    src_buf = wp.array(src_bytes, dtype=wp.uint8, device=device)
    dst_buf = wp.zeros(nbytes, dtype=wp.uint8, device=device)
    return size, scalar_size, src_bytes, src_buf, dst_buf


def test_array_wide_access(test, device):
    # Elements are loaded and stored as wide words only where the alignment allows it, so aligned,
    # misaligned and irregularly strided arrays must all be copied exactly.
    n = 100
    count = 4
    for dtype in WIDE_ACCESS_TYPES:
        size, scalar_size, *_ = _wide_access_case(dtype, device, 0)
        layouts = {
            "aligned": (0, 0, size),
            "offset": (scalar_size, scalar_size, size),
            "odd stride": (0, 0, size + scalar_size),
            "padded stride": (0, 0, size + 16),
            "aligned to offset": (0, scalar_size, size),
            "offset to aligned": (scalar_size, 0, size),
        }
        for layout, (src_offset, dst_offset, stride) in layouts.items():
            nbytes = max(src_offset, dst_offset) + n * stride
            for kernel, dim, extra in ((copy_elements, n, []), (copy_elements_loop, (n + count - 1) // count, [count])):
                with test.subTest(dtype=dtype.__name__, layout=layout, kernel=kernel.key):
                    _, _, src_bytes, src_buf, dst_buf = _wide_access_case(dtype, device, nbytes)
                    src = wp.array(ptr=src_buf.ptr + src_offset, dtype=dtype, shape=n, strides=(stride,), device=device)
                    dst = wp.array(ptr=dst_buf.ptr + dst_offset, dtype=dtype, shape=n, strides=(stride,), device=device)
                    wp.launch(kernel, dim=dim, inputs=[src, dst, *extra], device=device)

                    expected = np.zeros(nbytes, dtype=np.uint8)
                    for i in range(n):
                        s, d = src_offset + i * stride, dst_offset + i * stride
                        expected[d : d + size] = src_bytes[s : s + size]
                    assert_np_equal(dst_buf.numpy(), expected)


def test_array_wide_access_2d(test, device):
    # The row stride decides whether all elements of a 2D array are aligned.
    rows, cols = 7, 5
    for dtype in WIDE_ACCESS_TYPES:
        size, scalar_size, *_ = _wide_access_case(dtype, device, 0)
        layouts = {
            "packed": (cols * size, size),
            "padded rows": (cols * size + scalar_size, size),
            "aligned padded rows": (cols * size + 16, size),
            "transposed": (size, rows * size),
        }
        for layout, strides in layouts.items():
            with test.subTest(dtype=dtype.__name__, layout=layout):
                nbytes = (rows - 1) * strides[0] + (cols - 1) * strides[1] + size
                _, _, src_bytes, src_buf, dst_buf = _wide_access_case(dtype, device, nbytes)
                src = wp.array(ptr=src_buf.ptr, dtype=dtype, shape=(rows, cols), strides=strides, device=device)
                dst = wp.array(ptr=dst_buf.ptr, dtype=dtype, shape=(rows, cols), strides=strides, device=device)
                wp.launch(copy_elements_2d, dim=(rows, cols), inputs=[src, dst], device=device)

                expected = np.zeros(nbytes, dtype=np.uint8)
                for i in range(rows):
                    for j in range(cols):
                        o = i * strides[0] + j * strides[1]
                        expected[o : o + size] = src_bytes[o : o + size]
                assert_np_equal(dst_buf.numpy(), expected)


def test_array_wide_access_indexed(test, device):
    # Indexed arrays take the wide path based on the alignment of the array they index.
    n = 20
    indices = np.arange(0, n, 2, dtype=np.int32)[::-1].copy()
    for dtype in WIDE_ACCESS_TYPES:
        if dtype in WIDE_ACCESS_SCALARS:
            continue
        size, scalar_size, *_ = _wide_access_case(dtype, device, 0)
        for layout, offset in {"aligned": 0, "offset": scalar_size}.items():
            with test.subTest(dtype=dtype.__name__, layout=layout):
                nbytes = offset + n * size
                _, _, src_bytes, src_buf, dst_buf = _wide_access_case(dtype, device, nbytes)
                src = wp.array(ptr=src_buf.ptr + offset, dtype=dtype, shape=n, device=device)
                dst = wp.array(ptr=dst_buf.ptr + offset, dtype=dtype, shape=n, device=device)
                index_array = wp.array(indices, dtype=int, device=device)
                wp.launch(
                    copy_elements_indexed,
                    dim=len(indices),
                    inputs=[wp.indexedarray(src, [index_array]), wp.indexedarray(dst, [index_array])],
                    device=device,
                )

                expected = np.zeros(nbytes, dtype=np.uint8)
                for i in indices:
                    o = offset + i * size
                    expected[o : o + size] = src_bytes[o : o + size]
                assert_np_equal(dst_buf.numpy(), expected)


@wp.struct
class WideAccessHolder:
    src: wp.array[wp.vec4]
    dst: wp.array[wp.vec4]


@wp.kernel
def copy_elements_per_thread_arrays(holders: wp.array[WideAccessHolder], n: int):
    i = wp.tid()
    h = holders[i % holders.shape[0]]
    j = i // holders.shape[0]
    if j < n:
        h.dst[j] = h.src[j]


def test_array_wide_access_per_thread_arrays(test, device):
    # Threads of a warp access different arrays, some aligned and some not.
    n = 16
    offsets = (0, 4, 0, 8, 4, 0, 12, 0)
    holders, cases = [], []
    for offset in offsets:
        nbytes = offset + n * 16
        _, _, src_bytes, src_buf, dst_buf = _wide_access_case(wp.vec4, device, nbytes)
        holder = WideAccessHolder()
        holder.src = wp.array(ptr=src_buf.ptr + offset, dtype=wp.vec4, shape=n, device=device)
        holder.dst = wp.array(ptr=dst_buf.ptr + offset, dtype=wp.vec4, shape=n, device=device)
        holders.append(holder)
        cases.append((offset, nbytes, src_bytes, src_buf, dst_buf))

    holder_array = wp.array(holders, dtype=WideAccessHolder, device=device)
    wp.launch(copy_elements_per_thread_arrays, dim=len(offsets) * n, inputs=[holder_array, n], device=device)

    for offset, nbytes, src_bytes, _, dst_buf in cases:
        with test.subTest(offset=offset):
            expected = np.zeros(nbytes, dtype=np.uint8)
            expected[offset:] = src_bytes[offset:]
            assert_np_equal(dst_buf.numpy(), expected)


@wp.kernel(module="unique")
def copy_vec4_wide_access_disabled(src: wp.array[wp.vec4], dst: wp.array[wp.vec4]):
    i = wp.tid()
    dst[i] = src[i]


def test_array_wide_access_disabled(test, device):
    # Arrays must still be copied exactly with wide accesses disabled. The kernel has its own module so
    # that rehashing it for the flag leaves other tests' modules unaffected.
    n = 64
    module = copy_vec4_wide_access_disabled.module
    saved = wp.config.enable_wide_array_access
    wp.config.enable_wide_array_access = False
    module.mark_modified()
    try:
        for offset in (0, 4):
            with test.subTest(offset=offset):
                nbytes = offset + n * 16
                _, _, src_bytes, src_buf, dst_buf = _wide_access_case(wp.vec4, device, nbytes)
                src = wp.array(ptr=src_buf.ptr + offset, dtype=wp.vec4, shape=n, device=device)
                dst = wp.array(ptr=dst_buf.ptr + offset, dtype=wp.vec4, shape=n, device=device)
                wp.launch(copy_vec4_wide_access_disabled, dim=n, inputs=[src, dst], device=device)

                expected = np.zeros(nbytes, dtype=np.uint8)
                expected[offset:] = src_bytes[offset:]
                assert_np_equal(dst_buf.numpy(), expected)
    finally:
        wp.config.enable_wide_array_access = saved
        module.mark_modified()


# A byte stride of 2**32 + 4 wraps to 4 when truncated to the native int32 stride,
# so a missing range check reads or writes in-bounds memory instead of crashing.
WRAPPING_STRIDE = 2**32 + 4


def _stride_range_view(backing, shape, strides, dtype=float):
    return wp.array(ptr=backing.ptr, dtype=dtype, shape=shape, strides=strides, capacity=32, device=backing.device)


@wp.kernel
def read_second_element(a: wp.array[float], out: wp.array[float]):
    out[0] = a[1]


@wp.kernel
def read_first_dim(a: wp.array[wp.uint8], out: wp.array[int]):
    out[0] = a.shape[0]


@wp.struct
class StrideRangeStruct:
    a: wp.array[float]


class _ArrayInterfaceObject:
    """Expose ``base``'s memory through ``__array_interface__`` with an arbitrary shape."""

    def __init__(self, base, shape):
        self.__array_interface__ = {
            "data": (base.ctypes.data, False),
            "shape": shape,
            "strides": None,
            "typestr": base.dtype.str,
            "version": 3,
        }


def test_array_descriptor_stride_range(test, device):
    """Reject strides outside the int32 range when building a native descriptor."""
    backing = wp.array(np.arange(8, dtype=np.float32), device=device)

    # Strides at the int32 bounds reach the native descriptor unchanged.
    largest = _stride_range_view(backing, (2,), (2**31 - 1,), dtype=wp.uint8)
    test.assertEqual(largest.__ctype__().strides[0], 2**31 - 1)

    smallest = _stride_range_view(backing, (2,), (-(2**31),), dtype=wp.uint8)
    test.assertEqual(smallest.__ctype__().strides[0], -(2**31))

    above = _stride_range_view(backing, (2,), (2**31,), dtype=wp.uint8)
    with test.assertRaisesRegex(ValueError, r"got 2147483648 bytes in dimension 0"):
        above.__ctype__()

    below = _stride_range_view(backing, (2,), (-(2**31) - 1,), dtype=wp.uint8)
    with test.assertRaisesRegex(ValueError, r"got -2147483649 bytes in dimension 0"):
        below.__ctype__()

    wrapping = _stride_range_view(backing, (2,), (WRAPPING_STRIDE,), dtype=wp.uint8)
    with test.assertRaisesRegex(ValueError, rf"got {WRAPPING_STRIDE} bytes in dimension 0"):
        wrapping.__ctype__()

    # A failed descriptor must not be cached.
    with test.assertRaisesRegex(ValueError, rf"got {WRAPPING_STRIDE} bytes in dimension 0"):
        wrapping.__ctype__()

    view = _stride_range_view(backing, (2, 2), (8, WRAPPING_STRIDE))
    with test.assertRaisesRegex(ValueError, rf"got {WRAPPING_STRIDE} bytes in dimension 1"):
        view.__ctype__()


def test_array_stride_range_launch(test, device):
    """Reject an out-of-range stride before launching a kernel."""
    backing = wp.array(np.arange(8, dtype=np.float32), device=device)
    view = _stride_range_view(backing, (2,), (WRAPPING_STRIDE,))
    out = wp.full(1, -1.0, dtype=float, device=device)

    with test.assertRaisesRegex(ValueError, "dimension 0"):
        wp.launch(read_second_element, dim=1, inputs=[view, out], device=device)

    assert_np_equal(out.numpy(), np.array([-1.0], dtype=np.float32))


def test_array_stride_range_copy_fill(test, device):
    """Reject an out-of-range stride before filling or copying, leaving memory untouched."""
    expected = np.arange(8, dtype=np.float32)
    backing = wp.array(expected, device=device)
    view = _stride_range_view(backing, (2,), (WRAPPING_STRIDE,))
    src = wp.full(2, 42.0, dtype=float, device=device)

    with test.assertRaisesRegex(ValueError, "dimension 0"):
        view.fill_(42.0)

    with test.assertRaisesRegex(ValueError, "dimension 0"):
        wp.copy(view, src)

    assert_np_equal(backing.numpy(), expected)


def test_array_stride_range_struct_and_indexed(test, device):
    """Reject an out-of-range stride in struct fields and indexed arrays."""
    backing = wp.array(np.arange(8, dtype=np.float32), device=device)
    view = _stride_range_view(backing, (2,), (WRAPPING_STRIDE,))

    s = StrideRangeStruct()
    with test.assertRaisesRegex(ValueError, "dimension 0"):
        s.a = view

    indices = wp.array([0, 1], dtype=int, device=device)
    indexed = wp.indexedarray(view, [indices])
    with test.assertRaisesRegex(ValueError, "dimension 0"):
        indexed.__ctype__()


@wp.kernel
def write_second_column(a: wp.array2d[float]):
    a[0, 1] = 7.0


def test_array_unused_stride_range(test, device):
    """Accept an oversized stride that only multiplies index 0, as on a dimension of size 1 or in an empty array."""
    backing = wp.zeros(8, dtype=float, device=device)

    # with one row, the row stride only ever multiplies row index 0
    row = wp.array(ptr=backing.ptr, dtype=float, shape=(1, 2), strides=(WRAPPING_STRIDE, 4), capacity=32, device=device)
    wp.launch(write_second_column, dim=1, inputs=[row], device=device)
    assert_np_equal(backing.numpy(), np.array([0.0, 7.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
    # the descriptor keeps the stride's low 32 bits, which native dense-layout checks compare against
    test.assertEqual(row.__ctype__().strides[0], 4)

    # without elements, no stride ever addresses memory
    empty = wp.array(ptr=backing.ptr, dtype=float, shape=(0, 2), strides=(4, 2**31), capacity=32, device=device)
    test.assertEqual(empty.__ctype__().ndim, 2)

    # a dimension of size 1 doesn't excuse an oversized stride on a used one
    used = wp.array(
        ptr=backing.ptr, dtype=float, shape=(2, 1), strides=(WRAPPING_STRIDE, 2**31), capacity=32, device=device
    )
    with test.assertRaisesRegex(ValueError, rf"got {WRAPPING_STRIDE} bytes in dimension 0"):
        used.__ctype__()


def test_array_slice_component_types(test, device):
    """Accept any integer type for slice components, and reject non-integers."""
    a = wp.array(np.arange(8, dtype=np.float32), device=device)

    assert_np_equal(a[: np.uint32(5) : np.int64(2)].numpy(), np.array([0.0, 2.0, 4.0], dtype=np.float32))
    assert_np_equal(a[np.int64(1) : np.uint8(7) : 2].numpy(), np.array([1.0, 3.0, 5.0], dtype=np.float32))

    with test.assertRaises(TypeError):
        a[::1.5]
    with test.assertRaises(TypeError):
        a[0.5:]
    with test.assertRaises(TypeError):
        a[:4.0]


def test_array_slice_numpy_integer_stride_range(test, device):
    """Compute sliced strides with Python ints, so NumPy-integer steps and strides can't wrap them."""
    backing = wp.zeros(8, dtype=wp.uint8, device=device)

    view = wp.array(ptr=backing.ptr, dtype=wp.uint8, shape=(5,), strides=(2**30,), capacity=8, device=device)
    numpy_step = view[:: np.int32(4)]
    test.assertEqual(numpy_step.strides, (2**32,))
    with test.assertRaisesRegex(ValueError, r"got 4294967296 bytes in dimension 0"):
        numpy_step.__ctype__()

    numpy_view = wp.array(
        ptr=backing.ptr, dtype=wp.uint8, shape=(5,), strides=(np.int32(2**30),), capacity=8, device=device
    )
    numpy_stride = numpy_view[::4]
    test.assertEqual(numpy_stride.strides, (2**32,))
    with test.assertRaisesRegex(ValueError, r"got 4294967296 bytes in dimension 0"):
        numpy_stride.__ctype__()


devices = get_test_devices()
cuda_devices = get_cuda_test_devices()


class TestArray(unittest.TestCase):
    def test_array_from_data_pinned(self):
        """Copy data into a new array in pinned memory."""
        if not wp.is_cuda_available():
            self.skipTest("Pinned memory needs CUDA")
        arr = wp.array([(1.0, 2.0, 3.0), (-4.0, 0.5, 6.0)], dtype=wp.vec3, device="cpu", pinned=True)
        self.assertTrue(arr.pinned)
        self.assertEqual(arr.shape, (2,))
        assert_np_equal(arr.numpy(), np.array(((1.0, 2.0, 3.0), (-4.0, 0.5, 6.0)), dtype=np.float32))

    def test_array_stride_range_interface(self):
        """Reject out-of-range strides in objects passed through ``__array_interface__``."""
        base = np.arange(8, dtype=np.float32)
        view = np.lib.stride_tricks.as_strided(base, shape=(2,), strides=(WRAPPING_STRIDE,))
        out = wp.full(1, -1.0, dtype=float, device="cpu")

        with self.assertRaisesRegex(ValueError, "dimension 0"):
            wp.launch(read_second_element, dim=1, inputs=[view, out], device="cpu")

        assert_np_equal(out.numpy(), np.array([-1.0], dtype=np.float32))

    def test_array_descriptor_shape_range(self):
        """Reject dimensions that don't fit in a signed 32-bit integer when building a native descriptor."""
        # torch, paddle, and JAX interop build descriptors directly from tensor shapes.
        largest = wp._src.types.array_t(data=0, grad=0, ndim=1, shape=(2**31 - 1,), strides=(1,))
        self.assertEqual(largest.shape[0], 2**31 - 1)

        with self.assertRaisesRegex(ValueError, r"got 2147483648 in dimension 0"):
            wp._src.types.array_t(data=0, grad=0, ndim=1, shape=(2**31,), strides=(1,))

        with self.assertRaisesRegex(ValueError, r"got -2147483649 in dimension 0"):
            wp._src.types.array_t(data=0, grad=0, ndim=1, shape=(-(2**31) - 1,), strides=(1,))

        with self.assertRaisesRegex(ValueError, r"got 2147483648 in dimension 1"):
            wp._src.types.array_t(data=0, grad=0, ndim=2, shape=(1, 2**31), strides=(1, 1))

    def test_array_interface_shape_range(self):
        """Reject dimensions that don't fit the native int32 shape in objects passed through ``__array_interface__``."""
        # Zero strides give arbitrarily large shapes without allocating them.
        base = np.zeros(8, dtype=np.uint8)
        out = wp.full(1, -7, dtype=int, device="cpu")

        largest = np.lib.stride_tricks.as_strided(base, shape=(2**31 - 1,), strides=(0,))
        wp.launch(read_first_dim, dim=1, inputs=[largest, out], device="cpu")
        assert_np_equal(out.numpy(), np.array([2**31 - 1]))

        out.fill_(-7)
        too_large = np.lib.stride_tricks.as_strided(base, shape=(2**31,), strides=(0,))
        with self.assertRaisesRegex(ValueError, r"got 2147483648 in dimension 0"):
            wp.launch(read_first_dim, dim=1, inputs=[too_large, out], device="cpu")

        # NumPy can't produce negative shapes, but other array-interface objects can.
        negative = _ArrayInterfaceObject(base, shape=(-1,))
        with self.assertRaisesRegex(ValueError, r"must be non-negative, got -1 in dimension 0"):
            wp.launch(read_first_dim, dim=1, inputs=[negative, out], device="cpu")

        # A value below -2**31 would wrap to a valid-looking positive dimension.
        wrapping = _ArrayInterfaceObject(base, shape=(-(2**32) + 5,))
        with self.assertRaisesRegex(ValueError, r"must be non-negative, got -4294967291 in dimension 0"):
            wp.launch(read_first_dim, dim=1, inputs=[wrapping, out], device="cpu")

        assert_np_equal(out.numpy(), np.array([-7]))

    def test_literal_zero_step_slice_in_kernel(self):
        """Verify that literal zero-step array slices fail during code generation.

        This validation occurs in device-independent Warp code generation, so
        use CPU rather than repeating the same frontend failure on each backend.
        """

        @wp.kernel(module="unique")
        def invalid_zero_step_slice_1d(a: wp.array[int]):
            view = a[0:2:0]

        @wp.kernel(module="unique")
        def invalid_zero_step_slice_2d(a: wp.array2d[int]):
            view = a[0:2:0]

        @wp.kernel(module="unique")
        def invalid_zero_step_slice_3d(a: wp.array3d[int]):
            view = a[0:2:0]

        @wp.kernel(module="unique")
        def invalid_zero_step_slice_4d(a: wp.array4d[int]):
            view = a[0:2:0]

        cases = (
            ("1d", invalid_zero_step_slice_1d, wp.zeros(2, dtype=int, device="cpu")),
            ("2d", invalid_zero_step_slice_2d, wp.zeros((2, 2), dtype=int, device="cpu")),
            ("3d", invalid_zero_step_slice_3d, wp.zeros((2, 2, 2), dtype=int, device="cpu")),
            ("4d", invalid_zero_step_slice_4d, wp.zeros((2, 2, 2, 2), dtype=int, device="cpu")),
        )

        for name, kernel, array in cases:
            with self.subTest(name=name):
                with self.assertRaisesRegex(wp.WarpCodegenValueError, "Slice step cannot be zero"):
                    wp.launch(kernel, dim=1, inputs=[array], device="cpu")

    def test_zero_step_slice_at_python_scope(self):
        """Verify that Python-scope zero-step array slices raise ``ValueError``."""
        array = wp.zeros(4, dtype=int, device="cpu")

        with self.assertRaisesRegex(ValueError, "slice step cannot be zero"):
            _ = array[::0]

    def test_array_new_del(self):
        """Delete an array that was allocated without initialization."""
        instance = wp.array.__new__(wp.array)
        instance.__del__()

    def test_int32_strides_large_ptr(self):
        """Test that slicing arrays with int32 strides and large pointer addresses works correctly.

        This tests a bug fix where ptr_offset was computed using np.int32 strides, causing
        overflow when added to a large pointer address (> 2^31 - 1).
        """
        # Use a simulated large pointer address that's guaranteed to be > max int32
        # This is safe because we're only testing pointer arithmetic in __getitem__,
        # not actually dereferencing the memory
        simulated_large_ptr = 140138692739072  # ~140 trillion, much larger than max int32 (2^31 - 1)

        # Create array with explicit int32 strides (simulating external source like PyTorch/TensorFlow)
        # Shape: [1024, 1024, 4], dtype: uint8
        # Strides: (4096, 4, 1) in bytes
        int32_strides = (np.int32(4096), np.int32(4), np.int32(1))

        test_array = wp.array(
            ptr=simulated_large_ptr,
            dtype=wp.uint8,
            shape=(1024, 1024, 4),
            strides=int32_strides,
            device="cpu",  # Use CPU to avoid GPU memory access issues with simulated ptr
        )

        # Verify array was created correctly
        self.assertEqual(test_array.ptr, simulated_large_ptr)
        self.assertEqual(test_array.shape, (1024, 1024, 4))

        # Test 1: Slice operation - this was causing OverflowError before the fix
        sliced = test_array[500:600, 500:600, :]
        expected_ptr = simulated_large_ptr + 500 * 4096 + 500 * 4
        self.assertEqual(sliced.ptr, expected_ptr)
        self.assertEqual(sliced.shape, (100, 100, 4))

        # Test 2: Integer indexing (reducing dimensions)
        indexed = test_array[1023, 1023, :]
        expected_ptr = simulated_large_ptr + 1023 * 4096 + 1023 * 4
        self.assertEqual(indexed.ptr, expected_ptr)
        self.assertEqual(indexed.shape, (4,))

        # Test 3: Mixed slice and integer indexing
        mixed = test_array[512, 100:200, :]
        expected_ptr = simulated_large_ptr + 512 * 4096 + 100 * 4
        self.assertEqual(mixed.ptr, expected_ptr)
        self.assertEqual(mixed.shape, (100, 4))

        # Test 4: Edge case - maximum valid indices
        max_indexed = test_array[1023, 1023, 3:]
        expected_ptr = simulated_large_ptr + 1023 * 4096 + 1023 * 4 + 3 * 1
        self.assertEqual(max_indexed.ptr, expected_ptr)

        # Test 5: Verify with different slice combinations
        sliced2 = test_array[0:512, 256:512, 2:4]
        expected_ptr = simulated_large_ptr + 0 * 4096 + 256 * 4 + 2 * 1
        self.assertEqual(sliced2.ptr, expected_ptr)
        self.assertEqual(sliced2.shape, (512, 256, 2))


add_function_test(TestArray, "test_shape", test_shape, devices=devices)
add_function_test(TestArray, "test_negative_shape", test_negative_shape, devices=devices)
add_function_test(TestArray, "test_flatten", test_flatten, devices=devices)
add_function_test(TestArray, "test_reshape", test_reshape, devices=devices)

add_function_test(TestArray, "test_slicing", test_slicing, devices=devices)
add_function_test(TestArray, "test_slicing_negative_step", test_slicing_negative_step, devices=devices)
add_function_test(TestArray, "test_slicing_negative_step_2d", test_slicing_negative_step_2d, devices=devices)
add_function_test(TestArray, "test_slicing_negative_step_write", test_slicing_negative_step_write, devices=devices)
add_function_test(TestArray, "test_slicing_negative_step_grad", test_slicing_negative_step_grad, devices=devices)
add_function_test(
    TestArray, "test_slicing_negative_step_out_of_bounds", test_slicing_negative_step_out_of_bounds, devices=devices
)
add_function_test(TestArray, "test_transpose", test_transpose, devices=devices)
add_function_test(TestArray, "test_view", test_view, devices=devices)
add_function_test(TestArray, "test_clone_adjoint", test_clone_adjoint, devices=devices)
add_function_test(TestArray, "test_assign_adjoint", test_assign_adjoint, devices=devices)

add_function_test(TestArray, "test_1d_array", test_1d, devices=devices)
add_function_test(TestArray, "test_2d_array", test_2d, devices=devices)
add_function_test(TestArray, "test_3d_array", test_3d, devices=devices)
add_function_test(TestArray, "test_4d_array", test_4d, devices=devices)
add_function_test(TestArray, "test_4d_array_transposed", test_4d_transposed, devices=devices)

add_function_test(TestArray, "test_fill_scalar", test_fill_scalar, devices=devices)
add_function_test(TestArray, "test_fill_vector", test_fill_vector, devices=devices)
add_function_test(TestArray, "test_fill_matrix", test_fill_matrix, devices=devices)
add_function_test(TestArray, "test_fill_struct", test_fill_struct, devices=devices)
add_function_test(TestArray, "test_fill_slices", test_fill_slices, devices=devices)
add_function_test(TestArray, "test_full_scalar", test_full_scalar, devices=devices)
add_function_test(TestArray, "test_full_vector", test_full_vector, devices=devices)
add_function_test(TestArray, "test_full_matrix", test_full_matrix, devices=devices)
add_function_test(TestArray, "test_full_struct", test_full_struct, devices=devices)
add_function_test(TestArray, "test_ones_scalar", test_ones_scalar, devices=devices)
add_function_test(TestArray, "test_ones_vector", test_ones_vector, devices=devices)
add_function_test(TestArray, "test_ones_matrix", test_ones_matrix, devices=devices)
add_function_test(TestArray, "test_ones_like_scalar", test_ones_like_scalar, devices=devices)
add_function_test(TestArray, "test_ones_like_vector", test_ones_like_vector, devices=devices)
add_function_test(TestArray, "test_ones_like_matrix", test_ones_like_matrix, devices=devices)
add_function_test(TestArray, "test_empty_array", test_empty_array, devices=devices)
add_function_test(TestArray, "test_empty_from_numpy", test_empty_from_numpy, devices=devices)
add_function_test(TestArray, "test_empty_from_list", test_empty_from_list, devices=devices)
add_function_test(TestArray, "test_to_list_scalar", test_to_list_scalar, devices=devices)
add_function_test(TestArray, "test_to_list_vector", test_to_list_vector, devices=devices)
add_function_test(TestArray, "test_to_list_matrix", test_to_list_matrix, devices=devices)
add_function_test(TestArray, "test_to_list_struct", test_to_list_struct, devices=devices)
add_function_test(TestArray, "test_to_list_python_types", test_to_list_python_types, devices=devices)

add_function_test(TestArray, "test_lower_bound", test_lower_bound, devices=devices)
add_function_test(TestArray, "test_round_trip", test_round_trip, devices=devices)
add_function_test(TestArray, "test_array_to_bool", test_array_to_bool, devices=devices)
add_function_test(TestArray, "test_array_of_structs", test_array_of_structs, devices=devices)
add_function_test(TestArray, "test_array_of_structs_grad", test_array_of_structs_grad, devices=devices)
add_function_test(TestArray, "test_array_of_structs_from_numpy", test_array_of_structs_from_numpy, devices=devices)
add_function_test(TestArray, "test_array_of_structs_roundtrip", test_array_of_structs_roundtrip, devices=devices)
add_function_test(TestArray, "test_array_from_numpy", test_array_from_numpy, devices=devices)
add_function_test(TestArray, "test_array_aliasing_from_numpy", test_array_aliasing_from_numpy, devices=["cpu"])
add_function_test(TestArray, "test_numpy_array_interface", test_numpy_array_interface, devices=["cpu"])
add_function_test(TestArray, "test_numpy_array_interface_empty", test_numpy_array_interface_empty, devices=["cpu"])
add_function_test(TestArray, "test_numpy_array_conversion", test_numpy_array_conversion, devices=devices)

add_function_test(TestArray, "test_array_inplace_diff_ops", test_array_inplace_diff_ops, devices=devices)
add_function_test(TestArray, "test_array_inplace_non_diff_ops", test_array_inplace_non_diff_ops, devices=devices)
add_function_test(TestArray, "test_direct_from_numpy", test_direct_from_numpy, devices=["cpu"])
add_function_test(TestArray, "test_kernel_array_from_ptr", test_kernel_array_from_ptr, devices=devices)
add_function_test(TestArray, "test_kernel_array_from_ptr_struct", test_kernel_array_from_ptr_struct, devices=devices)
add_function_test(
    TestArray, "test_kernel_array_from_ptr_variable_shape", test_kernel_array_from_ptr_variable_shape, devices=devices
)
add_function_test(
    TestArray, "test_array_from_ptr_pinned_on_cuda", test_array_from_ptr_pinned_on_cuda, devices=cuda_devices
)
add_function_test(TestArray, "test_array_overwrite", test_array_overwrite, devices=devices)
add_function_test(TestArray, "test_retain_grad", test_retain_grad, devices=devices)
add_function_test(TestArray, "test_retain_grad_validation", test_retain_grad_validation, devices=devices)
add_function_test(TestArray, "test_retain_grad_intermediate", test_retain_grad_intermediate, devices=devices)
add_function_test(TestArray, "test_retain_grad_2d", test_retain_grad_2d, devices=devices)
add_function_test(TestArray, "test_retain_grad_slice_view_store", test_retain_grad_slice_view_store, devices=devices)

add_function_test(TestArray, "test_array_shape_int_promotion", test_array_shape_int_promotion, devices=devices)
add_function_test(TestArray, "test_indexing_types", test_indexing_types, devices=devices)

add_function_test(TestArray, "test_alloc_strides", test_alloc_strides, devices=devices)
add_function_test(TestArray, "test_casting", test_casting, devices=devices)
add_function_test(TestArray, "test_array_len", test_array_len, devices=devices)
add_function_test(TestArray, "test_cuda_interface_conversion", test_cuda_interface_conversion, devices=devices)
add_function_test(TestArray, "test_array_from_data", test_array_from_data, devices=devices)
add_function_test(TestArray, "test_array_from_contiguous_data", test_array_from_contiguous_data, devices=devices)
add_function_test(TestArray, "test_array_from_noncontiguous_data", test_array_from_noncontiguous_data, devices=devices)
add_function_test(TestArray, "test_array_from_empty_data", test_array_from_empty_data, devices=devices)
add_function_test(
    TestArray, "test_array_from_composite_sequences", test_array_from_composite_sequences, devices=devices
)
add_function_test(TestArray, "test_array_from_custom_sequences", test_array_from_custom_sequences, devices=devices)
add_function_test(
    TestArray,
    "test_array_from_composite_sequences_in_batches",
    test_array_from_composite_sequences_in_batches,
    devices=devices,
)
add_function_test(
    TestArray, "test_array_from_array_like_sequences", test_array_from_array_like_sequences, devices=devices
)
add_function_test(
    TestArray, "test_array_from_sequence_subclasses", test_array_from_sequence_subclasses, devices=devices
)
add_function_test(
    TestArray,
    "test_array_from_self_referencing_sequences",
    test_array_from_self_referencing_sequences,
    devices=devices,
)

add_function_test(TestArray, "test_array1d_slicing", test_array1d_slicing, devices=devices)
add_function_test(TestArray, "test_array2d_slicing", test_array2d_slicing, devices=devices)
add_function_test(TestArray, "test_array3d_slicing", test_array3d_slicing, devices=devices)
add_function_test(TestArray, "test_array4d_slicing", test_array4d_slicing, devices=devices)
add_function_test(TestArray, "test_dynamic_array_slice", test_dynamic_array_slice, devices=devices)
add_function_test(TestArray, "test_array_runtime_zero_step", test_array_runtime_zero_step, devices=devices)
add_function_test(TestArray, "test_array_descriptor_stride_range", test_array_descriptor_stride_range, devices=devices)
add_function_test(TestArray, "test_array_stride_range_launch", test_array_stride_range_launch, devices=devices)
add_function_test(TestArray, "test_array_unused_stride_range", test_array_unused_stride_range, devices=devices)
add_function_test(TestArray, "test_array_slice_component_types", test_array_slice_component_types, devices=devices)
add_function_test(
    TestArray,
    "test_array_slice_numpy_integer_stride_range",
    test_array_slice_numpy_integer_stride_range,
    devices=devices,
)
add_function_test(TestArray, "test_array_stride_range_copy_fill", test_array_stride_range_copy_fill, devices=devices)
add_function_test(
    TestArray,
    "test_array_stride_range_struct_and_indexed",
    test_array_stride_range_struct_and_indexed,
    devices=devices,
)

add_function_test(TestArray, "test_graph_fill_vecmat", test_graph_fill_vecmat, devices=cuda_devices)
add_function_test(TestArray, "test_array_wide_access", test_array_wide_access, devices=devices)
add_function_test(TestArray, "test_array_wide_access_2d", test_array_wide_access_2d, devices=devices)
add_function_test(TestArray, "test_array_wide_access_indexed", test_array_wide_access_indexed, devices=devices)
add_function_test(
    TestArray, "test_array_wide_access_per_thread_arrays", test_array_wide_access_per_thread_arrays, devices=devices
)
add_function_test(TestArray, "test_array_wide_access_disabled", test_array_wide_access_disabled, devices=devices)

try:
    import torch

    torch_candidate_devices = get_test_devices()
    torch_cuda_candidate_devices = [device for device in torch_candidate_devices if device.is_cuda]

    @cache
    def _torch_device_error(device_alias):
        device = wp.get_device(device_alias)
        try:
            tensor = torch.arange(10, device=wp.device_to_torch(device))
            tensor += 1
        except Exception as error:
            return f"{type(error).__name__}: {error}"
        return None

    def _check_torch_device(test, device):
        device = wp.get_device(device)
        error = _torch_device_error(device.alias)
        if error is not None:
            test.skipTest(f"Torch is unavailable on Warp device '{device}': {error}")

    add_function_test(
        TestArray,
        "test_array_from_cai",
        test_array_from_cai,
        devices=torch_cuda_candidate_devices,
        device_check=_check_torch_device,
    )

except Exception as e:
    print(f"Skipping Array tests that use Torch due to exception: {e}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
