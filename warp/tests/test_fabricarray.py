# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import unittest
from typing import Any, Literal

import numpy as np

import warp as wp
from warp.tests.unittest_utils import *

# types to test fabric arrays
_fabric_types = [
    *wp._src.types.scalar_types,
    *[wp.types.vector(2, T) for T in wp._src.types.scalar_types],
    *[wp.types.vector(3, T) for T in wp._src.types.scalar_types],
    *[wp.types.vector(4, T) for T in wp._src.types.scalar_types],
    *[wp.types.matrix((2, 2), T) for T in wp._src.types.scalar_types],
    *[wp.types.matrix((3, 3), T) for T in wp._src.types.scalar_types],
    *[wp.types.matrix((4, 4), T) for T in wp._src.types.scalar_types],
    *[wp.types.quaternion(T) for T in wp._src.types.float_types],
]


def _warp_type_to_fabric(dtype, is_array=False):
    scalar_map = {
        wp.bool: "b",
        wp.int8: "i1",
        wp.int16: "i2",
        wp.int32: "i4",
        wp.int64: "i8",
        wp.uint8: "u1",
        wp.uint16: "u2",
        wp.uint32: "u4",
        wp.uint64: "u8",
        wp.float16: "f2",
        wp.float32: "f4",
        wp.float64: "f8",
    }

    if hasattr(dtype, "_wp_scalar_type_"):
        type_str = scalar_map[dtype._wp_scalar_type_]
        if len(dtype._shape_) == 1:
            role = "vector"
        else:
            role = "matrix"
    else:
        type_str = scalar_map[dtype]
        role = ""

    if is_array:
        array_depth = 1
    else:
        array_depth = 0

    return (True, type_str, dtype._length_, array_depth, role)


# returns a fabric array interface constructed from a regular array
def _create_fabric_array_interface(data: wp.array, attrib: str, bucket_sizes: list[int] | None = None, copy=False):
    assert isinstance(data, wp.array)
    assert data.ndim == 1

    assert isinstance(attrib, str)

    if copy:
        data = wp.clone(data)

    if bucket_sizes is not None:
        assert hasattr(bucket_sizes, "__len__")

        # verify total size
        total_size = 0
        for bucket_size in bucket_sizes:
            total_size += bucket_size

        if total_size != data.size:
            raise RuntimeError("Bucket sizes don't add up to the size of data array")

    elif data.size > 0:
        rng = np.random.default_rng(123)

        # generate random bucket sizes
        bucket_min = 1
        bucket_max = math.ceil(0.5 * data.size)
        total_size = data.size
        size_remaining = total_size

        bucket_sizes = []
        while size_remaining >= bucket_max:
            bucket_size = rng.integers(bucket_min, high=bucket_max, dtype=int)
            bucket_sizes.append(bucket_size)
            size_remaining -= bucket_size

        if size_remaining > 0:
            bucket_sizes.append(size_remaining)

    else:
        # empty data array
        bucket_sizes = []

    dtype_size = wp.types.type_size_in_bytes(data.dtype)
    p = int(data.ptr) if data.ptr else 0
    pointers = []
    counts = []
    for bucket_size in bucket_sizes:
        pointers.append(p)
        counts.append(bucket_size)
        p += bucket_size * dtype_size

    attrib_info = {}

    attrib_info["type"] = _warp_type_to_fabric(data.dtype)
    attrib_info["access"] = 2  # ReadWrite
    attrib_info["pointers"] = pointers
    attrib_info["counts"] = counts

    iface = {}
    iface["version"] = 1
    iface["device"] = str(data.device)
    iface["attribs"] = {attrib: attrib_info}
    iface["_ref"] = data  # backref to keep the array alive

    return iface


# returns a fabric array array interface constructed from a list of regular arrays
def _create_fabric_array_array_interface(data: list, attrib: str, bucket_sizes: list[int] | None = None):
    # data should be a list of arrays
    assert isinstance(data, list)

    num_arrays = len(data)
    assert num_arrays > 0

    device = data[0].device
    dtype = data[0].dtype

    assert isinstance(attrib, str)

    if bucket_sizes is not None:
        assert hasattr(bucket_sizes, "__len__")

        # verify total size
        total_size = 0
        for bucket_size in bucket_sizes:
            total_size += bucket_size

        if total_size != num_arrays:
            raise RuntimeError("Bucket sizes don't add up to the number of given arrays")

    else:
        rng = np.random.default_rng(123)

        # generate random bucket sizes
        bucket_min = 1
        bucket_max = math.ceil(0.5 * num_arrays)
        total_size = num_arrays
        size_remaining = total_size

        bucket_sizes = []
        while size_remaining >= bucket_max:
            bucket_size = rng.integers(bucket_min, high=bucket_max, dtype=int)
            bucket_sizes.append(bucket_size)
            size_remaining -= bucket_size

        if size_remaining > 0:
            bucket_sizes.append(size_remaining)

    # initialize array of pointers to arrays and their lengths
    _array_pointers = []
    _array_lengths = []
    for i in range(num_arrays):
        _array_pointers.append(data[i].ptr)
        _array_lengths.append(data[i].size)

    array_pointers = wp.array(_array_pointers, dtype=wp.uint64, device=device)
    pointer_size = wp.types.type_size_in_bytes(array_pointers.dtype)

    lengths = wp.array(_array_lengths, dtype=wp.uint64, device=device)
    length_size = wp.types.type_size_in_bytes(lengths.dtype)

    p_pointers = int(array_pointers.ptr)
    p_lengths = int(lengths.ptr)
    pointers = []
    counts = []
    array_lengths = []
    for bucket_size in bucket_sizes:
        pointers.append(p_pointers)
        counts.append(bucket_size)
        array_lengths.append(p_lengths)
        p_pointers += bucket_size * pointer_size
        p_lengths += bucket_size * length_size

    attrib_info = {}

    attrib_info["type"] = _warp_type_to_fabric(dtype, is_array=True)
    attrib_info["access"] = 2  # ReadWrite
    attrib_info["pointers"] = pointers
    attrib_info["counts"] = counts
    attrib_info["array_lengths"] = array_lengths

    iface = {}
    iface["version"] = 1
    iface["device"] = str(device)
    iface["attribs"] = {attrib: attrib_info}
    iface["_ref"] = data  # backref to keep the data arrays alive
    iface["_ref_pointers"] = array_pointers  # backref to keep the array pointers alive
    iface["_ref_lengths"] = lengths  # backref to keep the lengths array alive

    return iface


@wp.kernel
def fa_kernel(a: wp.fabricarray[float], expected: wp.array[float]):
    i = wp.tid()

    wp.expect_eq(a[i], expected[i])

    a[i] = 2.0 * a[i]

    wp.atomic_add(a, i, 1.0)

    wp.expect_eq(a[i], 2.0 * expected[i] + 1.0)


@wp.kernel
def fa_kernel_indexed(a: wp.indexedfabricarray[float], expected: wp.indexedarray[float]):
    i = wp.tid()

    wp.expect_eq(a[i], expected[i])

    a[i] = 2.0 * a[i]

    wp.atomic_add(a, i, 1.0)

    wp.expect_eq(a[i], 2.0 * expected[i] + 1.0)


@wp.struct
class FabricArrayStruct:
    values: wp.fabricarray[float]
    indexed_values: wp.indexedfabricarray[float]


@wp.struct
class NestedFabricArrayStruct:
    inner: FabricArrayStruct


@wp.struct
class FabricArrayTilePayload:
    values: wp.fabricarray[float]
    indexed_values: wp.indexedfabricarray[float]
    tag: int


@wp.kernel
def fa_struct_kernel(arg: FabricArrayStruct):
    i = wp.tid()

    arg.values[i] = arg.values[i] + 1.0
    arg.indexed_values[i] = arg.indexed_values[i] + 2.0


@wp.kernel
def fa_nested_struct_kernel(arg: NestedFabricArrayStruct):
    i = wp.tid()

    arg.inner.values[i] = arg.inner.values[i] + 1.0
    arg.inner.indexed_values[i] = arg.inner.indexed_values[i] + 2.0


@wp.kernel
def fa_struct_array_kernel(args: wp.array[FabricArrayStruct]):
    i = wp.tid()
    arg = args[0]

    arg.values[i] = arg.values[i] + 1.0
    arg.indexed_values[i] = arg.indexed_values[i] + 2.0


# Launched with its own block_dim, which would otherwise rebuild every kernel in this file for that block_dim.
@wp.kernel(enable_backward=False, module="unique")
def fa_struct_tile_sort_kernel(
    input: wp.array[FabricArrayTilePayload],
    sort_keys: wp.array[int],
    sorted_payloads: wp.array[FabricArrayTilePayload],
):
    keys = wp.tile_load(sort_keys, shape=8, storage="shared")
    values = wp.tile_load(input, shape=8, storage="shared")
    wp.tile_sort(keys, values)
    wp.tile_store(sorted_payloads, values)


@wp.kernel(enable_backward=False)
def fa_struct_tile_read_kernel(
    payloads: wp.array[FabricArrayTilePayload],
    values_out: wp.array[float],
    indexed_values_out: wp.array[float],
    tags_out: wp.array[int],
):
    i = wp.tid()
    payload = payloads[i]
    values_out[i] = payload.values[0]
    indexed_values_out[i] = payload.indexed_values[0]
    tags_out[i] = payload.tag


def _create_fabricarray_struct(device):
    """Create a struct and backing arrays for Fabric field tests."""
    values = np.arange(10, dtype=np.float32)
    values_array = wp.array(values, device=device)
    values_iface = _create_fabric_array_interface(values_array, "values", copy=True)
    fa = wp.fabricarray(data=values_iface, attrib="values")

    indexed_values = np.arange(10, 20, dtype=np.float32)
    indexed_values_array = wp.array(indexed_values, device=device)
    indexed_values_iface = _create_fabric_array_interface(indexed_values_array, "indexed_values", copy=True)
    indexed_fa = wp.fabricarray(data=indexed_values_iface, attrib="indexed_values")
    indices = wp.array([1, 3, 5, 7, 9], dtype=wp.int32, device=device)
    indexed_view = indexed_fa[indices]

    value = FabricArrayStruct()
    value.values = fa
    value.indexed_values = indexed_view

    # The interface dictionaries own the cloned backing arrays.
    keepalive = (values_iface, indexed_values_iface)
    return value, fa, indexed_fa, indices, values, indexed_values, keepalive


def test_fabricarray_kernel(test, device):
    data = wp.array(data=np.arange(100, dtype=np.float32), device=device)
    iface = _create_fabric_array_interface(data, "foo", copy=True)
    fa = wp.fabricarray(data=iface, attrib="foo")

    test.assertEqual(fa.dtype, data.dtype)
    test.assertEqual(fa.ndim, 1)
    test.assertEqual(fa.shape, data.shape)
    test.assertEqual(fa.size, data.size)

    wp.launch(fa_kernel, dim=fa.size, inputs=[fa, data], device=device)

    # reset data
    wp.copy(fa, data)

    # test indexed
    indices = wp.array(data=np.arange(1, data.size, 2, dtype=np.int32), device=device)
    ifa = fa[indices]
    idata = data[indices]

    test.assertEqual(ifa.dtype, idata.dtype)
    test.assertEqual(ifa.ndim, 1)
    test.assertEqual(ifa.shape, idata.shape)
    test.assertEqual(ifa.size, idata.size)

    wp.launch(fa_kernel_indexed, dim=ifa.size, inputs=[ifa, idata], device=device)


def test_fabricarray_in_struct(test, device):
    """Verify Fabric array fields can be accessed and mutated in kernels."""
    arg, fa, indexed_fa, indices, values, indexed_values, _keepalive = _create_fabricarray_struct(device)

    wp.launch(fa_struct_kernel, dim=arg.indexed_values.size, inputs=[arg], device=device)

    expected_values = values.copy()
    expected_values[: arg.indexed_values.size] += 1.0
    expected_indexed_values = indexed_values.copy()
    expected_indexed_values[indices.numpy()] += 2.0

    assert_np_equal(fa.numpy(), expected_values)
    assert_np_equal(indexed_fa.numpy(), expected_indexed_values)


def test_fabricarray_in_nested_struct(test, device):
    """Verify kernels access Fabric array fields through a nested struct."""
    inner, fa, indexed_fa, indices, values, indexed_values, _keepalive = _create_fabricarray_struct(device)
    arg = NestedFabricArrayStruct()
    arg.inner = inner

    wp.launch(fa_nested_struct_kernel, dim=inner.indexed_values.size, inputs=[arg], device=device)

    expected_values = values.copy()
    expected_values[: inner.indexed_values.size] += 1.0
    expected_indexed_values = indexed_values.copy()
    expected_indexed_values[indices.numpy()] += 2.0

    assert_np_equal(fa.numpy(), expected_values)
    assert_np_equal(indexed_fa.numpy(), expected_indexed_values)


def test_fabricarray_in_struct_array(test, device):
    """Verify kernels access Fabric array fields stored in a struct array."""
    value, fa, indexed_fa, indices, values, indexed_values, _keepalive = _create_fabricarray_struct(device)
    args = wp.array([value], dtype=FabricArrayStruct, device=device)

    wp.launch(fa_struct_array_kernel, dim=value.indexed_values.size, inputs=[args], device=device)

    expected_values = values.copy()
    expected_values[: value.indexed_values.size] += 1.0
    expected_indexed_values = indexed_values.copy()
    expected_indexed_values[indices.numpy()] += 2.0

    assert_np_equal(fa.numpy(), expected_values)
    assert_np_equal(indexed_fa.numpy(), expected_indexed_values)


def test_fabricarray_struct_tile_sort(test, device):
    """Verify tile sorting keeps Fabric descriptors associated with their struct payloads."""
    # Give each lane distinct values so stale descriptors remain visible after sorting.
    payloads = []
    # Fabric descriptors do not own their storage, so keep every backing object alive.
    keepalive = []
    for i in range(8):
        values_array = wp.array([100.0 + float(i)], dtype=float, device=device)
        values_iface = _create_fabric_array_interface(values_array, "values", bucket_sizes=[1])
        values = wp.fabricarray(data=values_iface, attrib="values")

        indexed_values_array = wp.array([200.0 + float(i), 300.0 + float(i)], dtype=float, device=device)
        indexed_values_iface = _create_fabric_array_interface(indexed_values_array, "indexed_values", bucket_sizes=[2])
        indexed_values = wp.fabricarray(data=indexed_values_iface, attrib="indexed_values")
        # Alternate indices to catch partial indexed-descriptor shuffles.
        indices = wp.array([i % 2], dtype=wp.int32, device=device)
        indexed_view = indexed_values[indices]

        payload = FabricArrayTilePayload()
        payload.values = values
        payload.indexed_values = indexed_view
        payload.tag = i
        payloads.append(payload)
        keepalive.append((values_iface, indexed_values_iface, values, indexed_values, indices, indexed_view))

    # Descending keys force tile_sort to reverse every payload lane.
    input_wp = wp.array(payloads, dtype=FabricArrayTilePayload, device=device)
    sort_keys = wp.array([7, 6, 5, 4, 3, 2, 1, 0], dtype=int, device=device)
    sorted_payloads = wp.empty(8, dtype=FabricArrayTilePayload, device=device)
    values_out = wp.empty(8, dtype=float, device=device)
    indexed_values_out = wp.empty(8, dtype=float, device=device)
    tags_out = wp.empty(8, dtype=int, device=device)

    wp.launch_tiled(
        fa_struct_tile_sort_kernel,
        dim=[1],
        inputs=[input_wp, sort_keys],
        outputs=[sorted_payloads],
        block_dim=32,
        device=device,
    )
    # Dereference the sorted descriptors in a separate kernel.
    wp.launch(
        fa_struct_tile_read_kernel,
        dim=8,
        inputs=[sorted_payloads],
        outputs=[values_out, indexed_values_out, tags_out],
        device=device,
    )

    # Both descriptor values must remain paired with the shuffled tag.
    assert_np_equal(
        values_out.numpy(), np.array([107.0, 106.0, 105.0, 104.0, 103.0, 102.0, 101.0, 100.0], dtype=np.float32)
    )
    assert_np_equal(
        indexed_values_out.numpy(),
        np.array([307.0, 206.0, 305.0, 204.0, 303.0, 202.0, 301.0, 200.0], dtype=np.float32),
    )
    assert_np_equal(tags_out.numpy(), np.array([7, 6, 5, 4, 3, 2, 1, 0], dtype=np.int32))


def test_fabricarray_in_struct_to(test, device):
    """Verify struct transfers preserve same-device Fabric array fields and reject cross-device transfers."""
    values_array = wp.array(np.arange(4, dtype=np.float32), device=device)
    values_iface = _create_fabric_array_interface(values_array, "values")
    fa = wp.fabricarray(data=values_iface, attrib="values")
    indices = wp.array([1, 3], dtype=wp.int32, device=device)
    indexed_fa = fa[indices]

    value = FabricArrayStruct()
    value.values = fa
    value.indexed_values = indexed_fa

    same_device_value = value.to(device)
    test.assertIs(same_device_value.values, fa)
    test.assertIs(same_device_value.indexed_values, indexed_fa)

    current_device = wp.get_device(device)
    if current_device.is_cpu:
        if not wp.is_cuda_available():
            return
        other_device = wp.get_cuda_device(0)
    else:
        other_device = wp.get_device("cpu")

    # Clear the other descriptor so each transfer reaches the intended field check.
    value.indexed_values = None
    with test.assertRaisesRegex(ValueError, r"Cannot move struct field 'values' containing a Warp Fabric array"):
        value.to(other_device)

    value.values = None
    value.indexed_values = indexed_fa
    with test.assertRaisesRegex(
        ValueError, r"Cannot move struct field 'indexed_values' containing a Warp indexed Fabric array"
    ):
        value.to(other_device)


@wp.kernel
def fa_generic_dtype_kernel(a: wp.fabricarray[Any], b: wp.fabricarray[Any]):
    i = wp.tid()
    b[i] = a[i] + a[i]


@wp.kernel
def fa_generic_dtype_kernel_indexed(a: wp.indexedfabricarray[Any], b: wp.indexedfabricarray[Any]):
    i = wp.tid()
    b[i] = a[i] + a[i]


def test_fabricarray_generic_dtype(test, device):
    for T in _fabric_types:
        if hasattr(T, "_wp_scalar_type_"):
            nptype = wp.dtype_to_numpy(T._wp_scalar_type_)
        else:
            nptype = wp.dtype_to_numpy(T)

        data = wp.array(data=np.arange(10, dtype=nptype), device=device)
        data_iface = _create_fabric_array_interface(data, "foo", copy=True)
        fa = wp.fabricarray(data=data_iface, attrib="foo")

        result = wp.zeros_like(data)
        result_iface = _create_fabric_array_interface(result, "foo", copy=True)
        fb = wp.fabricarray(data=result_iface, attrib="foo")

        test.assertEqual(fa.dtype, fb.dtype)
        test.assertEqual(fa.ndim, fb.ndim)
        test.assertEqual(fa.shape, fb.shape)
        test.assertEqual(fa.size, fb.size)

        wp.launch(fa_generic_dtype_kernel, dim=fa.size, inputs=[fa, fb], device=device)

        assert_np_equal(fb.numpy(), 2 * fa.numpy())

        # reset data
        wp.copy(fa, data)
        wp.copy(fb, result)

        # test indexed
        indices = wp.array(data=np.arange(1, data.size, 2, dtype=np.int32), device=device)
        ifa = fa[indices]
        ifb = fb[indices]

        test.assertEqual(ifa.dtype, ifb.dtype)
        test.assertEqual(ifa.ndim, ifb.ndim)
        test.assertEqual(ifa.shape, ifb.shape)
        test.assertEqual(ifa.size, ifb.size)

        wp.launch(fa_generic_dtype_kernel_indexed, dim=ifa.size, inputs=[ifa, ifb], device=device)

        assert_np_equal(ifb.numpy(), 2 * ifa.numpy())


@wp.kernel
def fa_generic_array_kernel(a: Any, b: Any):
    i = wp.tid()
    b[i] = a[i] + a[i]


def test_fabricarray_generic_array(test, device):
    for T in _fabric_types:
        if hasattr(T, "_wp_scalar_type_"):
            nptype = wp.dtype_to_numpy(T._wp_scalar_type_)
        else:
            nptype = wp.dtype_to_numpy(T)

        data = wp.array(data=np.arange(100, dtype=nptype), device=device)
        data_iface = _create_fabric_array_interface(data, "foo", copy=True)
        fa = wp.fabricarray(data=data_iface, attrib="foo")

        result = wp.zeros_like(data)
        result_iface = _create_fabric_array_interface(result, "foo", copy=True)
        fb = wp.fabricarray(data=result_iface, attrib="foo")

        test.assertEqual(fa.dtype, fb.dtype)
        test.assertEqual(fa.ndim, fb.ndim)
        test.assertEqual(fa.shape, fb.shape)
        test.assertEqual(fa.size, fb.size)

        wp.launch(fa_generic_array_kernel, dim=fa.size, inputs=[fa, fb], device=device)

        assert_np_equal(fb.numpy(), 2 * fa.numpy())

        # reset data
        wp.copy(fa, data)
        wp.copy(fb, result)

        # test indexed
        indices = wp.array(data=np.arange(1, data.size, 2, dtype=np.int32), device=device)
        ifa = fa[indices]
        ifb = fb[indices]

        test.assertEqual(ifa.dtype, ifb.dtype)
        test.assertEqual(ifa.ndim, ifb.ndim)
        test.assertEqual(ifa.shape, ifb.shape)
        test.assertEqual(ifa.size, ifb.size)

        wp.launch(fa_generic_array_kernel, dim=ifa.size, inputs=[ifa, ifb], device=device)

        assert_np_equal(ifb.numpy(), 2 * ifa.numpy())


def test_fabricarray_empty(test, device):
    """Test common operations on empty fabric arrays."""

    def test_empty_ops(nrows, ncols, wptype, nptype):
        # scalar, vector, or matrix
        if ncols > 0:
            if nrows > 0:
                wptype = wp.types.matrix((nrows, ncols), wptype)
            else:
                wptype = wp.types.vector(ncols, wptype)
            dtype_shape = wptype._shape_
        else:
            dtype_shape = ()

        fill_value = wptype(42)

        # create an empty data array
        data = wp.empty(0, dtype=wptype, device=device)
        iface = _create_fabric_array_interface(data, "foo", copy=True)
        fa = wp.fabricarray(data=iface, attrib="foo")

        test.assertEqual(fa.size, 0)
        test.assertEqual(fa.shape, (0,))

        # all of these methods should succeed with zero-sized arrays
        fa.zero_()
        fa.fill_(fill_value)
        fb = fa.contiguous()

        fb = wp.empty_like(fa)
        fb = wp.zeros_like(fa)
        fb = wp.full_like(fa, fill_value)
        fb = wp.clone(fa)

        wp.copy(fa, fb)
        fa.assign(fb)

        na = fa.numpy()
        test.assertEqual(na.size, 0)
        test.assertEqual(na.shape, (0, *dtype_shape))
        test.assertEqual(na.dtype, nptype)

        test.assertEqual(fa.list(), [])

        # test indexed

        # create a zero-sized array of indices
        indices = wp.empty(0, dtype=int, device=device)

        ifa = fa[indices]

        test.assertEqual(ifa.size, 0)
        test.assertEqual(ifa.shape, (0,))

        # all of these methods should succeed with zero-sized arrays
        ifa.zero_()
        ifa.fill_(fill_value)
        ifb = ifa.contiguous()

        ifb = wp.empty_like(ifa)
        ifb = wp.zeros_like(ifa)
        ifb = wp.full_like(ifa, fill_value)
        ifb = wp.clone(ifa)

        wp.copy(ifa, ifb)
        ifa.assign(ifb)

        na = ifa.numpy()
        test.assertEqual(na.size, 0)
        test.assertEqual(na.shape, (0, *dtype_shape))
        test.assertEqual(na.dtype, nptype)

        test.assertEqual(ifa.list(), [])

    # test with scalars, vectors, and matrices
    for nptype, wptype in wp._src.types.np_dtype_to_warp_type.items():
        # scalars
        test_empty_ops(0, 0, wptype, nptype)

        for ncols in [2, 3, 4, 5]:
            # vectors
            test_empty_ops(0, ncols, wptype, nptype)
            # square matrices (the Fabric interface only supports square matrices right now)
            test_empty_ops(ncols, ncols, wptype, nptype)


def test_fabricarray_fill_scalar(test, device):
    for nptype, wptype in wp._src.types.np_dtype_to_warp_type.items():
        # create a data array
        data = wp.zeros(100, dtype=wptype, device=device)
        iface = _create_fabric_array_interface(data, "foo", copy=True)
        fa = wp.fabricarray(data=iface, attrib="foo")

        assert_np_equal(fa.numpy(), np.zeros(fa.shape, dtype=nptype))

        # fill with int value
        fill_value = 42
        fa.fill_(fill_value)
        assert_np_equal(fa.numpy(), np.full(fa.shape, fill_value, dtype=nptype))

        fa.zero_()
        assert_np_equal(fa.numpy(), np.zeros(fa.shape, dtype=nptype))

        if wptype in wp._src.types.float_types:
            # fill with float value
            fill_value = 13.37
            fa.fill_(fill_value)
            assert_np_equal(fa.numpy(), np.full(fa.shape, fill_value, dtype=nptype))

        # fill with Warp scalar value
        fill_value = wptype(17)
        fa.fill_(fill_value)
        assert_np_equal(fa.numpy(), np.full(fa.shape, fill_value.value, dtype=nptype))

        # reset data
        wp.copy(fa, data)

        # test indexed
        indices1 = wp.array(data=np.arange(1, data.size, 2, dtype=np.int32), device=device)
        ifa = fa[indices1]

        # ensure that the other indices remain unchanged
        indices2 = wp.array(data=np.arange(0, data.size, 2, dtype=np.int32), device=device)
        ifb = fa[indices2]

        assert_np_equal(ifa.numpy(), np.zeros(ifa.shape, dtype=nptype))
        assert_np_equal(ifb.numpy(), np.zeros(ifb.shape, dtype=nptype))

        # fill with int value
        fill_value = 42
        ifa.fill_(fill_value)
        assert_np_equal(ifa.numpy(), np.full(ifa.shape, fill_value, dtype=nptype))
        assert_np_equal(ifb.numpy(), np.zeros(ifb.shape, dtype=nptype))

        ifa.zero_()
        assert_np_equal(ifa.numpy(), np.zeros(ifa.shape, dtype=nptype))
        assert_np_equal(ifb.numpy(), np.zeros(ifb.shape, dtype=nptype))

        if wptype in wp._src.types.float_types:
            # fill with float value
            fill_value = 13.37
            ifa.fill_(fill_value)
            assert_np_equal(ifa.numpy(), np.full(ifa.shape, fill_value, dtype=nptype))
            assert_np_equal(ifb.numpy(), np.zeros(ifb.shape, dtype=nptype))

        # fill with Warp scalar value
        fill_value = wptype(17)
        ifa.fill_(fill_value)
        assert_np_equal(ifa.numpy(), np.full(ifa.shape, fill_value.value, dtype=nptype))
        assert_np_equal(ifb.numpy(), np.zeros(ifb.shape, dtype=nptype))


def test_fabricarray_fill_vector(test, device):
    """Fill a fabric vector array with scalar and vector values."""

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

            data = wp.zeros(100, dtype=vec_type, device=device)
            iface = _create_fabric_array_interface(data, "foo", copy=True)
            fa = wp.fabricarray(data=iface, attrib="foo")

            assert_np_equal(fa.numpy(), np.zeros((*fa.shape, vec_len), dtype=nptype))

            # fill with int scalar
            fill_value = 42
            fa.fill_(fill_value)
            assert_np_equal(fa.numpy(), np.full((*fa.shape, vec_len), fill_value, dtype=nptype))

            # test zeroing
            fa.zero_()
            assert_np_equal(fa.numpy(), np.zeros((*fa.shape, vec_len), dtype=nptype))

            # vector values can be passed as a list, numpy array, or Warp vector instance
            fill_list = [17, 42, 99, 101, 127][:vec_len]
            fill_arr = np.array(fill_list, dtype=nptype)
            fill_vec = vec_type(fill_list)

            expected = np.tile(fill_arr, fa.size).reshape((*fa.shape, vec_len))

            # fill with list of vector length
            fa.fill_(fill_list)
            assert_np_equal(fa.numpy(), expected)

            # clear
            fa.zero_()

            # fill with numpy array of vector length
            fa.fill_(fill_arr)
            assert_np_equal(fa.numpy(), expected)

            # clear
            fa.zero_()

            # fill with vec instance
            fa.fill_(fill_vec)
            assert_np_equal(fa.numpy(), expected)

            if wptype in wp._src.types.float_types:
                # fill with float scalar
                fill_value = 13.37
                fa.fill_(fill_value)
                assert_np_equal(fa.numpy(), np.full((*fa.shape, vec_len), fill_value, dtype=nptype))

                # fill with float list of vector length
                fill_list = [-2.5, -1.25, 1.25, 2.5, 5.0][:vec_len]

                fa.fill_(fill_list)

                expected = np.tile(np.array(fill_list, dtype=nptype), fa.size).reshape((*fa.shape, vec_len))

                assert_np_equal(fa.numpy(), expected)

            # reset data
            wp.copy(fa, data)

            # test indexed
            indices1 = wp.array(data=np.arange(1, data.size, 2, dtype=np.int32), device=device)
            ifa = fa[indices1]

            # ensure that the other indices remain unchanged
            indices2 = wp.array(data=np.arange(0, data.size, 2, dtype=np.int32), device=device)
            ifb = fa[indices2]

            assert_np_equal(ifa.numpy(), np.zeros((*ifa.shape, vec_len), dtype=nptype))
            assert_np_equal(ifb.numpy(), np.zeros((*ifb.shape, vec_len), dtype=nptype))

            # fill with int scalar
            fill_value = 42
            ifa.fill_(fill_value)
            assert_np_equal(ifa.numpy(), np.full((*ifa.shape, vec_len), fill_value, dtype=nptype))
            assert_np_equal(ifb.numpy(), np.zeros((*ifb.shape, vec_len), dtype=nptype))

            # test zeroing
            ifa.zero_()
            assert_np_equal(ifa.numpy(), np.zeros((*ifa.shape, vec_len), dtype=nptype))
            assert_np_equal(ifb.numpy(), np.zeros((*ifb.shape, vec_len), dtype=nptype))

            # vector values can be passed as a list, numpy array, or Warp vector instance
            fill_list = [17, 42, 99, 101, 127][:vec_len]
            fill_arr = np.array(fill_list, dtype=nptype)
            fill_vec = vec_type(fill_list)

            expected = np.tile(fill_arr, ifa.size).reshape((*ifa.shape, vec_len))

            # fill with list of vector length
            ifa.fill_(fill_list)
            assert_np_equal(ifa.numpy(), expected)
            assert_np_equal(ifb.numpy(), np.zeros((*ifb.shape, vec_len), dtype=nptype))

            # clear
            ifa.zero_()

            # fill with numpy array of vector length
            ifa.fill_(fill_arr)
            assert_np_equal(ifa.numpy(), expected)
            assert_np_equal(ifb.numpy(), np.zeros((*ifb.shape, vec_len), dtype=nptype))

            # clear
            ifa.zero_()

            # fill with vec instance
            ifa.fill_(fill_vec)
            assert_np_equal(ifa.numpy(), expected)
            assert_np_equal(ifb.numpy(), np.zeros((*ifb.shape, vec_len), dtype=nptype))

            if wptype in wp._src.types.float_types:
                # fill with float scalar
                fill_value = 13.37
                ifa.fill_(fill_value)
                assert_np_equal(ifa.numpy(), np.full((*ifa.shape, vec_len), fill_value, dtype=nptype))
                assert_np_equal(ifb.numpy(), np.zeros((*ifb.shape, vec_len), dtype=nptype))

                # fill with float list of vector length
                fill_list = [-2.5, -1.25, 1.25, 2.5, 5.0][:vec_len]

                ifa.fill_(fill_list)

                expected = np.tile(np.array(fill_list, dtype=nptype), ifa.size).reshape((*ifa.shape, vec_len))

                assert_np_equal(ifa.numpy(), expected)
                assert_np_equal(ifb.numpy(), np.zeros((*ifb.shape, vec_len), dtype=nptype))


def test_fabricarray_fill_matrix(test, device):
    """Fill a fabric matrix array with scalar and matrix values."""

    for nptype, wptype in wp._src.types.np_dtype_to_warp_type.items():
        # matrix types
        matrix_types = [
            # square matrices only
            wp.types.matrix((2, 2), wptype),
            wp.types.matrix((3, 3), wptype),
            wp.types.matrix((4, 4), wptype),
            wp.types.matrix((5, 5), wptype),
        ]

        for mat_type in matrix_types:
            mat_len = mat_type._length_
            mat_shape = mat_type._shape_

            data = wp.zeros(100, dtype=mat_type, device=device)
            iface = _create_fabric_array_interface(data, "foo", copy=True)
            fa = wp.fabricarray(data=iface, attrib="foo")

            assert_np_equal(fa.numpy(), np.zeros((*fa.shape, *mat_shape), dtype=nptype))

            # fill with scalar
            fill_value = 42
            fa.fill_(fill_value)
            assert_np_equal(fa.numpy(), np.full((*fa.shape, *mat_shape), fill_value, dtype=nptype))

            # test zeroing
            fa.zero_()
            assert_np_equal(fa.numpy(), np.zeros((*fa.shape, *mat_shape), dtype=nptype))

            # matrix values can be passed as a 1d numpy array, 2d numpy array, flat list, nested list, or Warp matrix instance
            if wptype != wp.bool:
                fill_arr1 = np.arange(mat_len, dtype=nptype)
            else:
                fill_arr1 = np.ones(mat_len, dtype=nptype)

            fill_arr2 = fill_arr1.reshape(mat_shape)
            fill_list1 = list(fill_arr1)
            fill_list2 = [list(row) for row in fill_arr2]
            fill_mat = mat_type(fill_arr1)

            expected = np.tile(fill_arr1, fa.size).reshape((*fa.shape, *mat_shape))

            # fill with 1d numpy array
            fa.fill_(fill_arr1)
            assert_np_equal(fa.numpy(), expected)

            # clear
            fa.zero_()

            # fill with 2d numpy array
            fa.fill_(fill_arr2)
            assert_np_equal(fa.numpy(), expected)

            # clear
            fa.zero_()

            # fill with flat list
            fa.fill_(fill_list1)
            assert_np_equal(fa.numpy(), expected)

            # clear
            fa.zero_()

            # fill with nested list
            fa.fill_(fill_list2)
            assert_np_equal(fa.numpy(), expected)

            # clear
            fa.zero_()

            # fill with mat instance
            fa.fill_(fill_mat)
            assert_np_equal(fa.numpy(), expected)

            # reset data
            wp.copy(fa, data)

            # test indexed
            indices1 = wp.array(data=np.arange(1, data.size, 2, dtype=np.int32), device=device)
            ifa = fa[indices1]

            # ensure that the other indices remain unchanged
            indices2 = wp.array(data=np.arange(0, data.size, 2, dtype=np.int32), device=device)
            ifb = fa[indices2]

            assert_np_equal(ifa.numpy(), np.zeros((*ifa.shape, *mat_shape), dtype=nptype))
            assert_np_equal(ifb.numpy(), np.zeros((*ifb.shape, *mat_shape), dtype=nptype))

            # fill with scalar
            fill_value = 42
            ifa.fill_(fill_value)
            assert_np_equal(ifa.numpy(), np.full((*ifa.shape, *mat_shape), fill_value, dtype=nptype))
            assert_np_equal(ifb.numpy(), np.zeros((*ifb.shape, *mat_shape), dtype=nptype))

            # test zeroing
            ifa.zero_()
            assert_np_equal(ifa.numpy(), np.zeros((*ifa.shape, *mat_shape), dtype=nptype))
            assert_np_equal(ifb.numpy(), np.zeros((*ifb.shape, *mat_shape), dtype=nptype))

            # matrix values can be passed as a 1d numpy array, 2d numpy array, flat list, nested list, or Warp matrix instance
            if wptype != wp.bool:
                fill_arr1 = np.arange(mat_len, dtype=nptype)
            else:
                fill_arr1 = np.ones(mat_len, dtype=nptype)
            fill_arr2 = fill_arr1.reshape(mat_shape)
            fill_list1 = list(fill_arr1)
            fill_list2 = [list(row) for row in fill_arr2]
            fill_mat = mat_type(fill_arr1)

            expected = np.tile(fill_arr1, ifa.size).reshape((*ifa.shape, *mat_shape))

            # fill with 1d numpy array
            ifa.fill_(fill_arr1)
            assert_np_equal(ifa.numpy(), expected)
            assert_np_equal(ifb.numpy(), np.zeros((*ifb.shape, *mat_shape), dtype=nptype))

            # clear
            ifa.zero_()

            # fill with 2d numpy array
            ifa.fill_(fill_arr2)
            assert_np_equal(ifa.numpy(), expected)
            assert_np_equal(ifb.numpy(), np.zeros((*ifb.shape, *mat_shape), dtype=nptype))

            # clear
            ifa.zero_()

            # fill with flat list
            ifa.fill_(fill_list1)
            assert_np_equal(ifa.numpy(), expected)
            assert_np_equal(ifb.numpy(), np.zeros((*ifb.shape, *mat_shape), dtype=nptype))

            # clear
            ifa.zero_()

            # fill with nested list
            ifa.fill_(fill_list2)
            assert_np_equal(ifa.numpy(), expected)
            assert_np_equal(ifb.numpy(), np.zeros((*ifb.shape, *mat_shape), dtype=nptype))

            # clear
            ifa.zero_()

            # fill with mat instance
            ifa.fill_(fill_mat)
            assert_np_equal(ifa.numpy(), expected)
            assert_np_equal(ifb.numpy(), np.zeros((*ifb.shape, *mat_shape), dtype=nptype))


@wp.kernel
def fa_kernel_indexing_types(
    a: wp.fabricarray[wp.int32],
):
    x = a[wp.uint8(0)]
    y = a[wp.int16(1)]
    z = a[wp.uint32(2)]
    w = a[wp.int64(3)]

    a[wp.uint8(0)] = 123
    a[wp.int16(1)] = 123
    a[wp.uint32(2)] = 123
    a[wp.int64(3)] = 123

    wp.atomic_add(a, wp.uint8(0), 123)
    wp.atomic_sub(a, wp.int16(1), 123)
    # wp.atomic_min(a, wp.uint32(2), 123)
    # wp.atomic_max(a, wp.int64(3), 123)


def test_fabricarray_indexing_types(test, device):
    data = wp.zeros(shape=(4,), dtype=wp.int32, device=device)
    iface = _create_fabric_array_interface(data, "foo", copy=True)
    fa = wp.fabricarray(data=iface, attrib="foo")
    wp.launch(
        kernel=fa_kernel_indexing_types,
        dim=1,
        inputs=(fa,),
        device=device,
    )


def _make_layout_view(backing: wp.array, layout: str, offset: int, n: int) -> tuple[wp.array, np.ndarray]:
    """Return an ``n``-element view of ``backing`` and the backing position of each view element.

    The view starts at element ``offset``. ``layout`` is ``"contiguous"``, ``"strided"`` (every other
    element), or ``"reversed"`` (a negative stride).
    """
    if layout == "contiguous":
        return backing[offset : offset + n], offset + np.arange(n)
    if layout == "strided":
        return backing[offset : offset + 2 * n : 2], offset + 2 * np.arange(n)
    if layout == "reversed":
        elem_size = wp.types.type_size_in_bytes(backing.dtype)
        last = offset + n - 1
        view = wp.array(
            ptr=backing.ptr + last * elem_size,
            dtype=backing.dtype,
            shape=(n,),
            strides=(-elem_size,),
            device=backing.device,
        )
        return view, last - np.arange(n)
    raise ValueError(f"Unknown layout: {layout}")


def test_fabricarray_copy_views(test, device):
    """Copy between Fabric arrays and indexed or bare array views using each side's own indices and strides."""
    n = 8  # regular view length
    guard = 16  # elements on each side of a view's span, so stray accesses stay in bounds and are detected
    backing_size = 2 * guard + 2 * n
    reg_idx = [6, 0, 3, 5]  # indices into the regular view
    fab_idx = [1, 4, 7, 9]  # indices into the 10-element Fabric array, deliberately different from reg_idx
    fab10_buckets = [3, 4, 3]
    fab4_buckets = [1, 3]

    reg_indices = wp.array(reg_idx, dtype=int, device=device)
    fab_indices = wp.array(fab_idx, dtype=int, device=device)

    def make_values(count, dtype, start):
        # distinct non-zero values, shaped (count, length) for vector types
        length = dtype._length_
        values = np.arange(start, start + count * length, dtype=np.float32)
        return values.reshape(count, length) if length > 1 else values

    def make_fabric(data, bucket_sizes):
        iface = _create_fabric_array_interface(data, "foo", bucket_sizes=bucket_sizes)
        return wp.fabricarray(data=iface, attrib="foo")

    def make_regular(backing, layout, indexed):
        # four elements of a view of backing, picked through an index array or as a bare slice
        view, pos = _make_layout_view(backing, layout, guard, n)
        if indexed:
            return view[reg_indices], pos[reg_idx]
        return view[:4], pos[:4]

    for dtype in (wp.float32, wp.vec3):
        reg_values = make_values(backing_size, dtype, start=1)
        fab_values = make_values(10, dtype, start=1001)

        for layout in ("contiguous", "strided", "reversed"):
            for indexed in (True, False):
                with test.subTest(dtype=dtype.__name__, layout=layout, indexed=indexed, path="array->indexed_fabric"):
                    src_backing = wp.array(reg_values, dtype=dtype, device=device)
                    src, src_pos = make_regular(src_backing, layout, indexed)
                    dst_backing = wp.zeros(10, dtype=dtype, device=device)
                    wp.copy(make_fabric(dst_backing, fab10_buckets)[fab_indices], src)
                    expected = np.zeros_like(fab_values)
                    expected[fab_idx] = reg_values[src_pos]
                    np.testing.assert_array_equal(dst_backing.numpy(), expected)

                with test.subTest(dtype=dtype.__name__, layout=layout, indexed=indexed, path="array->fabric"):
                    src_backing = wp.array(reg_values, dtype=dtype, device=device)
                    src, src_pos = make_regular(src_backing, layout, indexed)
                    dst_backing = wp.zeros(4, dtype=dtype, device=device)
                    wp.copy(make_fabric(dst_backing, fab4_buckets), src)
                    expected = reg_values[src_pos]
                    np.testing.assert_array_equal(dst_backing.numpy(), expected)

                with test.subTest(dtype=dtype.__name__, layout=layout, indexed=indexed, path="fabric->array"):
                    src_data = wp.array(fab_values[:4], dtype=dtype, device=device)
                    dst_backing = wp.zeros(backing_size, dtype=dtype, device=device)
                    dst, dst_pos = make_regular(dst_backing, layout, indexed)
                    wp.copy(dst, make_fabric(src_data, fab4_buckets))
                    expected = np.zeros_like(reg_values)
                    expected[dst_pos] = fab_values[:4]
                    np.testing.assert_array_equal(dst_backing.numpy(), expected)

                with test.subTest(dtype=dtype.__name__, layout=layout, indexed=indexed, path="indexed_fabric->array"):
                    src_data = wp.array(fab_values, dtype=dtype, device=device)
                    dst_backing = wp.zeros(backing_size, dtype=dtype, device=device)
                    dst, dst_pos = make_regular(dst_backing, layout, indexed)
                    wp.copy(dst, make_fabric(src_data, fab10_buckets)[fab_indices])
                    expected = np.zeros_like(reg_values)
                    expected[dst_pos] = fab_values[fab_idx]
                    np.testing.assert_array_equal(dst_backing.numpy(), expected)


@wp.kernel
def fa_generic_sums_kernel(a: wp.fabricarrayarray(dtype=Any), sums: wp.array[Any]):
    i = wp.tid()

    # get sub-array using wp::view()
    row = a[i]

    # get sub-array length
    count = row.shape[0]

    # compute sub-array sum
    for j in range(count):
        sums[i] = sums[i] + row[j]


@wp.kernel
def fa_generic_sums_kernel_indexed(a: wp.indexedfabricarrayarray(dtype=Any), sums: wp.array[Any]):
    i = wp.tid()

    # get sub-array using wp::view()
    row = a[i]

    # get sub-array length
    count = row.shape[0]

    # compute sub-array sum
    for j in range(count):
        sums[i] = sums[i] + row[j]


@wp.kernel(module="unique")
def fabric_view_component_store(values: Any):
    row = values[0]
    row[0].x = 7.0


def test_fabricarrayarray_component_store(test, device):
    """Compile component stores through Fabric and indexed Fabric array views."""
    for indexed in (False, True):
        with test.subTest(indexed=indexed):
            rows = [wp.zeros(1, dtype=wp.vec3, device=device) for _ in range(2)]
            iface = _create_fabric_array_array_interface(rows, "values", bucket_sizes=[2])
            values = wp.fabricarrayarray(data=iface, attrib="values")
            if indexed:
                values = values[wp.array([1], dtype=int, device=device)]
            wp.launch(fabric_view_component_store, 1, [values], device=device)
            np.testing.assert_array_equal(rows[int(indexed)].numpy(), [[7.0, 0.0, 0.0]])
            np.testing.assert_array_equal(rows[1 - int(indexed)].numpy(), [[0.0, 0.0, 0.0]])


def test_fabricarrayarray(test, device):
    for T in _fabric_types:
        if hasattr(T, "_wp_scalar_type_"):
            nptype = wp.dtype_to_numpy(T._wp_scalar_type_)
        else:
            nptype = wp.dtype_to_numpy(T)

        n = 100

        min_length = 1
        max_length = 10
        arrays = []
        expected_sums = []
        expected_sums_indexed = []

        # generate data arrays
        length = min_length
        for i in range(n):
            if length > max_length:
                length = min_length

            na = np.arange(1, length + 1, dtype=nptype)

            arrays.append(wp.array(data=na, device=device))
            expected_sums.append(na.sum())

            # every second index
            if i % 2 == 0:
                expected_sums_indexed.append(na.sum())

            length += 1

        data_iface = _create_fabric_array_array_interface(arrays, "foo")
        fa = wp.fabricarrayarray(data=data_iface, attrib="foo")

        sums = wp.zeros_like(fa)

        test.assertEqual(fa.dtype, sums.dtype)
        test.assertEqual(fa.ndim, 2)
        test.assertEqual(sums.ndim, 1)
        test.assertEqual(fa.shape, sums.shape)
        test.assertEqual(fa.size, sums.size)

        wp.launch(fa_generic_sums_kernel, dim=fa.size, inputs=[fa, sums], device=device)

        assert_np_equal(sums.numpy(), np.array(expected_sums, dtype=nptype))

        # test indexed
        indices = wp.array(data=np.arange(0, n, 2, dtype=np.int32), device=device)
        ifa = fa[indices]

        sums = wp.zeros_like(ifa)

        test.assertEqual(ifa.dtype, sums.dtype)
        test.assertEqual(ifa.ndim, 2)
        test.assertEqual(sums.ndim, 1)
        test.assertEqual(ifa.shape, sums.shape)
        test.assertEqual(ifa.size, sums.size)

        wp.launch(fa_generic_sums_kernel_indexed, dim=ifa.size, inputs=[ifa, sums], device=device)

        assert_np_equal(sums.numpy(), np.array(expected_sums_indexed, dtype=nptype))


# explicit kernel overloads
for T in _fabric_types:
    wp.overload(fa_generic_dtype_kernel, [wp.fabricarray[T], wp.fabricarray[T]])
    wp.overload(fa_generic_dtype_kernel_indexed, [wp.indexedfabricarray[T], wp.indexedfabricarray[T]])

    wp.overload(fa_generic_array_kernel, [wp.fabricarray[T], wp.fabricarray[T]])
    wp.overload(fa_generic_array_kernel, [wp.indexedfabricarray[T], wp.indexedfabricarray[T]])

    wp.overload(fa_generic_sums_kernel, [wp.fabricarrayarray(dtype=T), wp.array[T]])
    wp.overload(fa_generic_sums_kernel_indexed, [wp.indexedfabricarrayarray(dtype=T), wp.array[T]])


devices = get_test_devices()
cuda_devices = get_cuda_test_devices()


class TestFabricArray(unittest.TestCase):
    def test_fabricarray_new_del(self):
        """Delete a fabric array that was allocated without initialization."""
        instance = wp.fabricarray.__new__(wp.fabricarray)
        instance.__del__()

    def test_fabricarray_rejects_malformed_type_metadata(self):
        data = wp.zeros(1, dtype=wp.float32, device="cpu")
        invalid_types = (
            ((True, "f4", 1, 0), r"must contain five elements, got 4: \(True, 'f4', 1, 0\)"),
            ((True, "f4", 6, 0, "matrix"), "must have a square element count, got 6"),
        )

        for type_info, error in invalid_types:
            with self.subTest(type_info=type_info):
                interface = _create_fabric_array_interface(data, "values", bucket_sizes=[1])
                interface["attribs"]["values"]["type"] = type_info
                with self.assertRaisesRegex(ValueError, error):
                    wp.fabricarray(data=interface, attrib="values")

    def test_fabricarray_struct_field_declaration(self):
        """Verify structs accept subscript and factory-style Fabric array fields."""

        @wp.struct
        class SubscriptFabricArrayStruct:
            values: wp.fabricarray[wp.float32]

        @wp.struct
        class SubscriptIndexedFabricArrayStruct:
            values: wp.indexedfabricarray[wp.float32]

        @wp.struct
        class FactoryStyleFabricArrayStruct:
            values: wp.fabricarray(dtype=wp.float32)

        @wp.struct
        class FactoryStyleIndexedFabricArrayStruct:
            values: wp.indexedfabricarray(dtype=wp.float32)

        struct_types = (
            SubscriptFabricArrayStruct,
            SubscriptIndexedFabricArrayStruct,
            FactoryStyleFabricArrayStruct,
            FactoryStyleIndexedFabricArrayStruct,
        )
        for struct_type in struct_types:
            with self.subTest(struct_type=struct_type.key):
                self.assertIsNone(struct_type().values)

    def test_fabricarray_struct_array_roundtrip(self):
        """Verify ``list()`` reconstructs Fabric field metadata that ``to()`` preserves."""
        values_array = wp.array(np.arange(4, dtype=np.float32), device="cpu")
        values_iface = _create_fabric_array_interface(values_array, "values", bucket_sizes=[2, 2])
        fa = wp.fabricarray(data=values_iface, attrib="values")
        indices = wp.array([1, 3], dtype=wp.int32, device="cpu")

        value = FabricArrayStruct()
        value.values = fa
        value.indexed_values = fa[indices]

        # list() reconstructs annotation stubs, so validate type metadata rather than backing storage.
        values = wp.array([value], dtype=FabricArrayStruct, device="cpu").list()

        self.assertEqual(len(values), 1)
        self.assertIsInstance(values[0].values, wp.fabricarray)
        self.assertEqual(values[0].values.dtype, wp.float32)
        self.assertEqual(values[0].values.ndim, 1)
        self.assertIsInstance(values[0].indexed_values, wp.indexedfabricarray)
        self.assertEqual(values[0].indexed_values.dtype, wp.float32)
        self.assertEqual(values[0].indexed_values.ndim, 1)

        copied = values[0].to("cpu")
        self.assertIs(copied.values, values[0].values)
        self.assertIs(copied.indexed_values, values[0].indexed_values)

    def test_fabricarray_struct_field_assignment_validation(self):
        """Verify Fabric array struct fields reject incompatible assignments."""

        # Check value type and dtype validation for both descriptor types.
        @wp.struct
        class IntFabricArrayStruct:
            values: wp.fabricarray[wp.int32]

        @wp.struct
        class IntIndexedFabricArrayStruct:
            values: wp.indexedfabricarray[wp.int32]

        wrong_dtype_array = wp.array([1.0], dtype=wp.float32, device="cpu")
        wrong_dtype_iface = _create_fabric_array_interface(wrong_dtype_array, "values", bucket_sizes=[1])
        wrong_dtype_fa = wp.fabricarray(data=wrong_dtype_iface, attrib="values")
        indices = wp.array([0], dtype=wp.int32, device="cpu")

        cases = (
            (
                IntFabricArrayStruct,
                wrong_dtype_fa,
                r"expects a Warp Fabric array, got list",
            ),
            (
                IntIndexedFabricArrayStruct,
                wrong_dtype_fa[indices],
                r"expects a Warp indexed Fabric array, got list",
            ),
        )

        for struct_type, wrong_dtype, non_array_error in cases:
            with self.subTest(struct_type=struct_type.key, error="non_array"):
                value = struct_type()
                with self.assertRaisesRegex(TypeError, non_array_error):
                    value.values = [1, 2, 3]

            with self.subTest(struct_type=struct_type.key, error="wrong_dtype"):
                value = struct_type()
                with self.assertRaisesRegex(TypeError, r"Struct field 'values' expects dtype int32, got float32"):
                    value.values = wrong_dtype

        # Check fixed and arbitrary dimensionality for both descriptor types.
        @wp.struct
        class FabricArray1DStruct:
            values: wp.fabricarray[wp.float32]

        @wp.struct
        class FabricArray2DStruct:
            values: wp.fabricarray[wp.float32, Literal[2]]

        @wp.struct
        class IndexedFabricArray1DStruct:
            values: wp.indexedfabricarray[wp.float32]

        @wp.struct
        class IndexedFabricArray2DStruct:
            values: wp.indexedfabricarray[wp.float32, Literal[2]]

        @wp.struct
        class AnyDimFabricArrayStruct:
            values: wp.fabricarray[wp.float32, Any]

        @wp.struct
        class AnyDimIndexedFabricArrayStruct:
            values: wp.indexedfabricarray[wp.float32, Any]

        # Use a 2D Fabric array to exercise mismatches in both directions.
        array_of_arrays = [
            wp.array([1.0, 2.0], dtype=wp.float32, device="cpu"),
            wp.array([3.0], dtype=wp.float32, device="cpu"),
        ]
        array_of_arrays_iface = _create_fabric_array_array_interface(array_of_arrays, "values", bucket_sizes=[2])
        fa_2d = wp.fabricarrayarray(data=array_of_arrays_iface, attrib="values")

        # Fixed-dimensional fields reject descriptors with the wrong rank.
        dimension_cases = (
            (FabricArray1DStruct, fa_2d, 1, 2),
            (FabricArray2DStruct, wrong_dtype_fa, 2, 1),
            (IndexedFabricArray1DStruct, fa_2d[indices], 1, 2),
            (IndexedFabricArray2DStruct, wrong_dtype_fa[indices], 2, 1),
        )

        for struct_type, array, expected_ndim, actual_ndim in dimension_cases:
            with self.subTest(struct_type=struct_type.key, error="wrong_ndim"):
                value = struct_type()
                with self.assertRaisesRegex(
                    TypeError,
                    rf"Struct field 'values' expects an array with {expected_ndim} dimension\(s\), "
                    rf"got {actual_ndim} dimension\(s\)",
                ):
                    value.values = array

        # Arbitrary-dimensional fields accept both 1D and 2D descriptors.
        any_dimension_cases = (
            (AnyDimFabricArrayStruct, wrong_dtype_fa),
            (AnyDimFabricArrayStruct, fa_2d),
            (AnyDimIndexedFabricArrayStruct, wrong_dtype_fa[indices]),
            (AnyDimIndexedFabricArrayStruct, fa_2d[indices]),
        )

        for struct_type, array in any_dimension_cases:
            with self.subTest(struct_type=struct_type.key, ndim=array.ndim):
                value = struct_type()
                value.values = array
                self.assertIs(value.values, array)

    def test_fabricarray_copy_rejected_during_cpu_capture(self):
        """Reject copies to and from Fabric arrays during CPU graph capture, which cannot record them yet."""
        device = wp.get_device("cpu")
        data = wp.array(np.arange(4, dtype=np.float32), device=device)
        fa = wp.fabricarray(data=_create_fabric_array_interface(data, "foo"), attrib="foo")
        dst = wp.zeros(4, dtype=wp.float32, device=device)

        with wp.ScopedCapture(device=device, force_module_load=False):
            with self.assertRaisesRegex(NotImplementedError, "wp.fabricarray"):
                wp.copy(dst, fa)
            with self.assertRaisesRegex(NotImplementedError, "wp.fabricarray"):
                wp.copy(fa, dst)


# fabric arrays
add_function_test(TestFabricArray, "test_fabricarray_kernel", test_fabricarray_kernel, devices=devices)
add_function_test(TestFabricArray, "test_fabricarray_in_struct", test_fabricarray_in_struct, devices=devices)
add_function_test(
    TestFabricArray, "test_fabricarray_in_nested_struct", test_fabricarray_in_nested_struct, devices=devices
)
add_function_test(
    TestFabricArray, "test_fabricarray_in_struct_array", test_fabricarray_in_struct_array, devices=devices
)
add_function_test(
    TestFabricArray, "test_fabricarray_struct_tile_sort", test_fabricarray_struct_tile_sort, devices=cuda_devices
)
add_function_test(TestFabricArray, "test_fabricarray_in_struct_to", test_fabricarray_in_struct_to, devices=devices)
add_function_test(TestFabricArray, "test_fabricarray_empty", test_fabricarray_empty, devices=devices)
add_function_test(TestFabricArray, "test_fabricarray_generic_dtype", test_fabricarray_generic_dtype, devices=devices)
add_function_test(TestFabricArray, "test_fabricarray_generic_array", test_fabricarray_generic_array, devices=devices)
add_function_test(TestFabricArray, "test_fabricarray_fill_scalar", test_fabricarray_fill_scalar, devices=devices)
add_function_test(TestFabricArray, "test_fabricarray_fill_vector", test_fabricarray_fill_vector, devices=devices)
add_function_test(TestFabricArray, "test_fabricarray_fill_matrix", test_fabricarray_fill_matrix, devices=devices)
add_function_test(TestFabricArray, "test_fabricarray_indexing_types", test_fabricarray_indexing_types, devices=devices)
add_function_test(TestFabricArray, "test_fabricarray_copy_views", test_fabricarray_copy_views, devices=devices)

# fabric arrays of arrays
add_function_test(TestFabricArray, "test_fabricarrayarray", test_fabricarrayarray, devices=devices)
add_function_test(
    TestFabricArray, "test_fabricarrayarray_component_store", test_fabricarrayarray_component_store, devices=devices
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
