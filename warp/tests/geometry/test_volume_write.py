# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np

import warp as wp
from warp.tests.unittest_utils import *


# Volume write tests
@wp.kernel
def test_volume_store_f(volume: wp.uint64, points: wp.array[wp.vec3]):
    tid = wp.tid()

    p = points[tid]
    i = int(p[0])
    j = int(p[1])
    k = int(p[2])

    wp.volume_store_f(volume, i, j, k, float(i + 100 * j + 10000 * k))


@wp.kernel
def test_volume_readback_f(volume: wp.uint64, points: wp.array[wp.vec3], values: wp.array[wp.float32]):
    tid = wp.tid()

    p = points[tid]
    i = int(p[0])
    j = int(p[1])
    k = int(p[2])

    values[tid] = wp.volume_lookup_f(volume, i, j, k)


@wp.kernel
def test_get_list_of_tiles(
    volume: wp.uint64,
    points_is: wp.array2d[wp.int32],
    points_ws: wp.array[wp.vec3],
    tiles_is: wp.array2d[wp.int32],
    tiles_ws: wp.array2d[wp.int32],
):
    tid = wp.tid()

    tiles_is[tid, 0] = points_is[tid, 0]
    tiles_is[tid, 1] = points_is[tid, 1]
    tiles_is[tid, 2] = points_is[tid, 2]

    q = wp.volume_world_to_index(volume, points_ws[tid])
    tiles_ws[tid, 0] = int(q[0] / 8.0) * 8
    tiles_ws[tid, 1] = int(q[1] / 8.0) * 8
    tiles_ws[tid, 2] = int(q[2] / 8.0) * 8


@wp.kernel
def test_volume_tile_store_f(volume: wp.uint64, tiles: wp.array2d[wp.int32]):
    tid = wp.tid()

    ti = tiles[tid, 0]
    tj = tiles[tid, 1]
    tk = tiles[tid, 2]

    for r in range(512):
        ii = ti + (r / 64) % 8
        jj = tj + (r / 8) % 8
        kk = tk + r % 8
        wp.volume_store_f(volume, ii, jj, kk, float(100 * ii + 10 * jj + kk))


@wp.kernel
def test_volume_tile_store_ws_f(volume: wp.uint64, tiles: wp.array[wp.vec3]):
    tid = wp.tid()

    q = wp.volume_world_to_index(volume, tiles[tid])
    ti = int(wp.round(q[0]))
    tj = int(wp.round(q[1]))
    tk = int(wp.round(q[2]))

    for r in range(512):
        ii = ti + (r / 64) % 8
        jj = tj + (r / 8) % 8
        kk = tk + r % 8
        wp.volume_store_f(volume, ii, jj, kk, float(100 * ii + 10 * jj + kk))


@wp.kernel
def test_volume_tile_readback_f(volume: wp.uint64, tiles: wp.array2d[wp.int32], values: wp.array[wp.float32]):
    tid = wp.tid()

    ti = tiles[tid, 0]
    tj = tiles[tid, 1]
    tk = tiles[tid, 2]

    for r in range(512):
        ii = ti + (r / 64) % 8
        jj = tj + (r / 8) % 8
        kk = tk + r % 8
        values[tid * 512 + r] = wp.volume_lookup_f(volume, ii, jj, kk)


@wp.kernel
def test_volume_tile_store_v(volume: wp.uint64, tiles: wp.array2d[wp.int32]):
    tid = wp.tid()

    ti = tiles[tid, 0]
    tj = tiles[tid, 1]
    tk = tiles[tid, 2]

    for r in range(512):
        ii = ti + (r / 64) % 8
        jj = tj + (r / 8) % 8
        kk = tk + r % 8
        wp.volume_store_v(volume, ii, jj, kk, wp.vec3(float(ii), float(jj), float(kk)))


@wp.kernel
def test_volume_tile_readback_v(volume: wp.uint64, tiles: wp.array2d[wp.int32], values: wp.array[wp.vec3]):
    tid = wp.tid()

    ti = tiles[tid, 0]
    tj = tiles[tid, 1]
    tk = tiles[tid, 2]

    for r in range(512):
        ii = ti + (r / 64) % 8
        jj = tj + (r / 8) % 8
        kk = tk + r % 8
        values[tid * 512 + r] = wp.volume_lookup_v(volume, ii, jj, kk)


@wp.kernel
def test_volume_tile_store_i(volume: wp.uint64, tiles: wp.array2d[wp.int32]):
    tid = wp.tid()

    ti = tiles[tid, 0]
    tj = tiles[tid, 1]
    tk = tiles[tid, 2]

    for r in range(512):
        ii = ti + (r / 64) % 8
        jj = tj + (r / 8) % 8
        kk = tk + r % 8
        wp.volume_store_i(volume, ii, jj, kk, 100 * ii + 10 * jj + kk)


@wp.kernel
def test_volume_tile_readback_i(volume: wp.uint64, tiles: wp.array2d[wp.int32], values: wp.array[wp.int32]):
    tid = wp.tid()

    ti = tiles[tid, 0]
    tj = tiles[tid, 1]
    tk = tiles[tid, 2]

    for r in range(512):
        ii = ti + (r / 64) % 8
        jj = tj + (r / 8) % 8
        kk = tk + r % 8
        values[tid * 512 + r] = wp.volume_lookup_i(volume, ii, jj, kk)


@wp.kernel
def test_volume_tile_store_v4(volume: wp.uint64, tiles: wp.array2d[wp.int32]):
    tid = wp.tid()

    ti = tiles[tid, 0]
    tj = tiles[tid, 1]
    tk = tiles[tid, 2]

    for r in range(512):
        ii = ti + (r / 64) % 8
        jj = tj + (r / 8) % 8
        kk = tk + r % 8
        wp.volume_store(volume, ii, jj, kk, wp.vec4(float(ii), float(jj), float(kk), float(100 * ii + 10 * jj + kk)))


@wp.kernel
def test_volume_tile_readback_v4(volume: wp.uint64, tiles: wp.array2d[wp.int32], values: wp.array[wp.vec4]):
    tid = wp.tid()

    ti = tiles[tid, 0]
    tj = tiles[tid, 1]
    tk = tiles[tid, 2]

    for r in range(512):
        ii = ti + (r / 64) % 8
        jj = tj + (r / 8) % 8
        kk = tk + r % 8
        values[tid * 512 + r] = wp.volume_lookup(volume, ii, jj, kk, dtype=wp.vec4)


@wp.kernel
def test_volume_tile_store_u32(volume: wp.uint64, tiles: wp.array2d[wp.int32]):
    tid = wp.tid()

    ti = tiles[tid, 0]
    tj = tiles[tid, 1]
    tk = tiles[tid, 2]

    for r in range(512):
        ii = ti + (r / 64) % 8
        jj = tj + (r / 8) % 8
        kk = tk + r % 8
        wp.volume_store(volume, ii, jj, kk, wp.uint32(tid * 512 + r + 17))


@wp.kernel
def test_volume_tile_readback_u32(volume: wp.uint64, tiles: wp.array2d[wp.int32], values: wp.array[wp.uint32]):
    tid = wp.tid()

    ti = tiles[tid, 0]
    tj = tiles[tid, 1]
    tk = tiles[tid, 2]

    for r in range(512):
        ii = ti + (r / 64) % 8
        jj = tj + (r / 8) % 8
        kk = tk + r % 8
        values[tid * 512 + r] = wp.volume_lookup(volume, ii, jj, kk, dtype=wp.uint32)


@wp.kernel
def test_volume_tile_store_i64(volume: wp.uint64, tiles: wp.array2d[wp.int32]):
    tid = wp.tid()

    ti = tiles[tid, 0]
    tj = tiles[tid, 1]
    tk = tiles[tid, 2]

    for r in range(512):
        ii = ti + (r / 64) % 8
        jj = tj + (r / 8) % 8
        kk = tk + r % 8
        wp.volume_store(volume, ii, jj, kk, wp.int64(1000000000000) + wp.int64(tid * 512 + r))


@wp.kernel
def test_volume_tile_readback_i64(volume: wp.uint64, tiles: wp.array2d[wp.int32], values: wp.array[wp.int64]):
    tid = wp.tid()

    ti = tiles[tid, 0]
    tj = tiles[tid, 1]
    tk = tiles[tid, 2]

    for r in range(512):
        ii = ti + (r / 64) % 8
        jj = tj + (r / 8) % 8
        kk = tk + r % 8
        values[tid * 512 + r] = wp.volume_lookup(volume, ii, jj, kk, dtype=wp.int64)


@wp.kernel
def test_volume_tile_store_f64(volume: wp.uint64, tiles: wp.array2d[wp.int32]):
    tid = wp.tid()

    ti = tiles[tid, 0]
    tj = tiles[tid, 1]
    tk = tiles[tid, 2]

    for r in range(512):
        ii = ti + (r / 64) % 8
        jj = tj + (r / 8) % 8
        kk = tk + r % 8
        wp.volume_store(
            volume,
            ii,
            jj,
            kk,
            wp.float64(ii) * wp.float64(0.25) + wp.float64(jj) * wp.float64(0.125) + wp.float64(kk),
        )


@wp.kernel
def test_volume_tile_readback_f64(volume: wp.uint64, tiles: wp.array2d[wp.int32], values: wp.array[wp.float64]):
    tid = wp.tid()

    ti = tiles[tid, 0]
    tj = tiles[tid, 1]
    tk = tiles[tid, 2]

    for r in range(512):
        ii = ti + (r / 64) % 8
        jj = tj + (r / 8) % 8
        kk = tk + r % 8
        values[tid * 512 + r] = wp.volume_lookup(volume, ii, jj, kk, dtype=wp.float64)


@wp.kernel
def test_volume_tile_store_v3d(volume: wp.uint64, tiles: wp.array2d[wp.int32]):
    tid = wp.tid()

    ti = tiles[tid, 0]
    tj = tiles[tid, 1]
    tk = tiles[tid, 2]

    for r in range(512):
        ii = ti + (r / 64) % 8
        jj = tj + (r / 8) % 8
        kk = tk + r % 8
        wp.volume_store(volume, ii, jj, kk, wp.vec3d(wp.float64(ii), wp.float64(jj * 2), wp.float64(kk * 3)))


@wp.kernel
def test_volume_tile_readback_v3d(volume: wp.uint64, tiles: wp.array2d[wp.int32], values: wp.array[wp.vec3d]):
    tid = wp.tid()

    ti = tiles[tid, 0]
    tj = tiles[tid, 1]
    tk = tiles[tid, 2]

    for r in range(512):
        ii = ti + (r / 64) % 8
        jj = tj + (r / 8) % 8
        kk = tk + r % 8
        values[tid * 512 + r] = wp.volume_lookup(volume, ii, jj, kk, dtype=wp.vec3d)


@wp.kernel
def test_volume_readback_index(volume: wp.uint64, points: wp.array2d[wp.int32], values: wp.array[wp.int32]):
    tid = wp.tid()

    values[tid] = wp.volume_lookup_index(volume, points[tid, 0], points[tid, 1], points[tid, 2])


@wp.kernel
def test_volume_voxel_count_kernel(volume: wp.uint64, values: wp.array[wp.int32]):
    values[0] = wp.volume_voxel_count(volume)


@wp.kernel
def test_volume_counts_kernel(
    voxel_volume: wp.uint64,
    index_tile_volume: wp.uint64,
    value_tile_volume: wp.uint64,
    values: wp.array[wp.int32],
):
    values[0] = wp.volume_voxel_count(voxel_volume)
    values[1] = wp.volume_voxel_count(index_tile_volume)
    values[2] = wp.volume_voxel_count(value_tile_volume)


def _sort_rows(values):
    return values[np.lexsort(values.T[::-1])]


def _unique_rows(values):
    return np.unique(_sort_rows(values), axis=0)


def _tile_voxels(tiles):
    voxels = np.empty((tiles.shape[0] * 512, 3), dtype=np.int32)
    for t, (ti, tj, tk) in enumerate(tiles):
        for r in range(512):
            voxels[t * 512 + r] = [ti + (r // 64) % 8, tj + (r // 8) % 8, tk + r % 8]
    return voxels


def _grid_parent_counts(voxels):
    leaf_count = len(_unique_rows((voxels // 8) * 8))
    lower_count = len(_unique_rows((voxels // 128) * 128))
    upper_count = len(_unique_rows((voxels // 4096) * 4096))
    return leaf_count, lower_count, upper_count


def _lookup_indices(volume, points, device):
    points_d = wp.array(points, dtype=wp.int32, device=device)
    values = wp.empty(points.shape[0], dtype=wp.int32, device=device)
    wp.launch(test_volume_readback_index, dim=points.shape[0], inputs=[volume.id, points_d, values], device=device)
    return values.numpy()


def _device_voxel_count(volume, device):
    values = wp.empty(1, dtype=wp.int32, device=device)
    wp.launch(test_volume_voxel_count_kernel, dim=1, inputs=[volume.id, values], device=device)
    return int(values.numpy()[0])


def test_volume_allocation(test, device):
    voxel_size = 0.125
    background_value = 123.456
    translation = wp.vec3(-12.3, 4.56, -789)

    axis = np.linspace(-11, 11, 23)
    points_ref = np.array([[x, y, z] for x in axis for y in axis for z in axis])
    values_ref = np.array([x + 100 * y + 10000 * z for x in axis for y in axis for z in axis])
    num_points = len(points_ref)
    bb_max = np.array([11, 11, 11])
    volume_a = wp.Volume.allocate(
        -bb_max,
        bb_max,
        voxel_size=voxel_size,
        bg_value=background_value,
        translation=translation,
        device=device,
    )
    volume_b = wp.Volume.allocate(
        -bb_max * voxel_size + translation,
        bb_max * voxel_size + translation,
        voxel_size=voxel_size,
        bg_value=background_value,
        translation=translation,
        points_in_world_space=True,
        device=device,
    )

    assert wp.types.types_equal(volume_a.dtype, wp.float32)
    assert wp.types.types_equal(volume_b.dtype, wp.float32)

    points = wp.array(points_ref, dtype=wp.vec3, device=device)
    values_a = wp.empty(num_points, dtype=wp.float32, device=device)
    values_b = wp.empty(num_points, dtype=wp.float32, device=device)
    wp.launch(test_volume_store_f, dim=num_points, inputs=[volume_a.id, points], device=device)
    wp.launch(test_volume_store_f, dim=num_points, inputs=[volume_b.id, points], device=device)
    wp.launch(test_volume_readback_f, dim=num_points, inputs=[volume_a.id, points, values_a], device=device)
    wp.launch(test_volume_readback_f, dim=num_points, inputs=[volume_b.id, points, values_b], device=device)

    np.testing.assert_equal(values_a.numpy(), values_ref)
    np.testing.assert_equal(values_b.numpy(), values_ref)


def test_volume_allocate_by_tiles_f(test, device):
    voxel_size = 0.125
    background_value = 123.456
    translation = wp.vec3(-12.3, 4.56, -789)

    num_tiles = 1000
    rng = np.random.default_rng(101215)
    tiles = rng.integers(-512, 512, size=(num_tiles, 3), dtype=np.int32)
    points_is = tiles * 8  # points in index space
    points_ws = points_is * voxel_size + translation  # points in world space

    values_ref = np.empty(num_tiles * 512)
    for t in range(num_tiles):
        ti, tj, tk = points_is[t]
        for i in range(8):
            for j in range(8):
                for k in range(8):
                    values_ref[t * 512 + i * 64 + j * 8 + k] = float(100 * (ti + i) + 10 * (tj + j) + (tk + k))

    points_is_d = wp.array(points_is, dtype=wp.int32, device=device)
    points_ws_d = wp.array(points_ws, dtype=wp.vec3, device=device)
    volume_a = wp.Volume.allocate_by_tiles(points_is_d, voxel_size, background_value, translation, device=device)
    volume_b = wp.Volume.allocate_by_tiles(points_ws_d, voxel_size, background_value, translation, device=device)

    assert wp.types.types_equal(volume_a.dtype, wp.float32)
    assert wp.types.types_equal(volume_b.dtype, wp.float32)

    values_a = wp.empty(num_tiles * 512, dtype=wp.float32, device=device)
    values_b = wp.empty(num_tiles * 512, dtype=wp.float32, device=device)

    wp.launch(test_volume_tile_store_f, dim=num_tiles, inputs=[volume_a.id, points_is_d], device=device)
    wp.launch(test_volume_tile_store_ws_f, dim=num_tiles, inputs=[volume_b.id, points_ws_d], device=device)
    wp.launch(test_volume_tile_readback_f, dim=num_tiles, inputs=[volume_a.id, points_is_d, values_a], device=device)
    wp.launch(test_volume_tile_readback_f, dim=num_tiles, inputs=[volume_b.id, points_is_d, values_b], device=device)

    np.testing.assert_equal(values_a.numpy(), values_ref)
    np.testing.assert_equal(values_b.numpy(), values_ref)


def test_volume_allocate_by_tiles_v(test, device):
    num_tiles = 1000
    rng = np.random.default_rng(101215)
    tiles = rng.integers(-512, 512, size=(num_tiles, 3), dtype=np.int32)
    points_is = tiles * 8

    values_ref = np.empty((len(tiles) * 512, 3))
    for t in range(len(tiles)):
        ti, tj, tk = points_is[t]
        for i in range(8):
            for j in range(8):
                for k in range(8):
                    values_ref[t * 512 + i * 64 + j * 8 + k] = [ti + i, tj + j, tk + k]

    points_d = wp.array(points_is, dtype=wp.int32, device=device)
    volume = wp.Volume.allocate_by_tiles(points_d, 0.1, wp.vec3(1, 2, 3), device=device)

    assert wp.types.types_equal(volume.dtype, wp.vec3)

    values = wp.empty(len(points_d) * 512, dtype=wp.vec3, device=device)

    wp.launch(test_volume_tile_store_v, dim=len(points_d), inputs=[volume.id, points_d], device=device)
    wp.launch(test_volume_tile_readback_v, dim=len(points_d), inputs=[volume.id, points_d, values], device=device)

    values_res = values.numpy()
    np.testing.assert_equal(values_res, values_ref)


def test_volume_allocate_by_tiles_index(test, device):
    num_tiles = 10
    rng = np.random.default_rng(101215)
    tiles = rng.integers(-512, 512, size=(num_tiles, 3), dtype=np.int32)
    points_is = tiles * 8

    points_d = wp.array(points_is, dtype=wp.int32, device=device)
    volume = wp.Volume.allocate_by_tiles(points_d, 0.1, bg_value=None, device=device)

    assert volume.is_index

    vol_tiles = volume.get_tiles().numpy() / 8
    vol_tile_sorted = vol_tiles[np.lexsort(vol_tiles.T[::-1])]
    vol_tile_unique = np.unique(vol_tile_sorted, axis=0)

    tile_sorted = tiles[np.lexsort(tiles.T[::-1])]
    tile_unique = np.unique(tile_sorted, axis=0)

    np.testing.assert_equal(tile_unique, vol_tile_unique)


def test_volume_allocate_by_tiles_additional_types(test, device):
    points_np = np.array(
        [
            [0, 0, 0],
            [8, 0, 0],
            [0, 8, 0],
            [0, 0, 128],
            [0, 0, 128],
            [128, 0, 0],
        ],
        dtype=np.int32,
    )
    tile_count, lower_count, upper_count = _grid_parent_counts(points_np)
    points_d = wp.array(points_np, dtype=wp.int32, device=device)

    def check_type(bg_value, dtype, store_kernel, readback_kernel, assert_values):
        status = wp.zeros(1, dtype=wp.uint32, device=device)
        volume_exact = wp.Volume.allocate_by_tiles(points_d, 1.0, bg_value, device=device)
        volume_rebuildable = wp.Volume.allocate_by_tiles(
            points_d,
            1.0,
            bg_value,
            device=device,
            rebuildable=True,
            max_tiles=tile_count,
            max_lower_nodes=lower_count,
            max_upper_nodes=upper_count,
            status=status,
        )

        test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
        assert wp.types.types_equal(volume_exact.dtype, dtype)
        assert wp.types.types_equal(volume_rebuildable.dtype, dtype)

        tiles = _sort_rows(volume_exact.get_tiles().numpy())
        tiles_d = wp.array(tiles, dtype=wp.int32, device=device)
        exact_values = wp.empty(tile_count * 512, dtype=dtype, device=device)
        rebuildable_values = wp.empty(tile_count * 512, dtype=dtype, device=device)

        wp.launch(store_kernel, dim=tile_count, inputs=[volume_exact.id, tiles_d], device=device)
        wp.launch(store_kernel, dim=tile_count, inputs=[volume_rebuildable.id, tiles_d], device=device)
        wp.launch(readback_kernel, dim=tile_count, inputs=[volume_exact.id, tiles_d, exact_values], device=device)
        wp.launch(
            readback_kernel, dim=tile_count, inputs=[volume_rebuildable.id, tiles_d, rebuildable_values], device=device
        )
        assert_values(rebuildable_values.numpy(), exact_values.numpy())

    check_type(
        wp.uint32(7),
        wp.uint32,
        test_volume_tile_store_u32,
        test_volume_tile_readback_u32,
        np.testing.assert_array_equal,
    )
    check_type(
        wp.int64(7),
        wp.int64,
        test_volume_tile_store_i64,
        test_volume_tile_readback_i64,
        np.testing.assert_array_equal,
    )
    check_type(
        wp.float64(7.0),
        wp.float64,
        test_volume_tile_store_f64,
        test_volume_tile_readback_f64,
        np.testing.assert_allclose,
    )
    check_type(
        wp.vec3d(1.0, 2.0, 3.0),
        wp.vec3d,
        test_volume_tile_store_v3d,
        test_volume_tile_readback_v3d,
        np.testing.assert_allclose,
    )


def test_volume_allocation_from_voxels(test, device):
    point_count = 387
    rng = np.random.default_rng(101215)

    # Create from world-space points
    points = wp.array(rng.uniform(5.0, 10.0, size=(point_count, 3)), dtype=float, device=device)

    volume = wp.Volume.allocate_by_voxels(
        voxel_points=points, voxel_size=0.25, translation=(0.0, 5.0, 10.0), device=device
    )

    assert volume.is_index

    test.assertNotEqual(volume.id, 0)

    test.assertAlmostEqual(volume.get_voxel_size(), (0.25, 0.25, 0.25))
    voxel_count = volume.get_voxel_count()
    test.assertGreaterEqual(point_count, voxel_count)
    test.assertGreaterEqual(voxel_count, 1)

    voxels = volume.get_voxels()

    # Check that world-to-index transform has been correctly applied
    voxel_low = np.min(voxels.numpy(), axis=0)
    voxel_up = np.max(voxels.numpy(), axis=0)
    np.testing.assert_array_less([19, -1, -21], voxel_low)
    np.testing.assert_array_less(voxel_up, [41, 21, 1])

    # Recreate the volume from ijk coords
    volume_from_ijk = wp.Volume.allocate_by_voxels(
        voxel_points=voxels, voxel_size=0.25, translation=(0.0, 5.0, 10.0), device=device
    )

    assert volume_from_ijk.is_index

    assert volume_from_ijk.get_voxel_count() == voxel_count
    ijk_voxels = volume_from_ijk.get_voxels().numpy()

    voxels = voxels.numpy()
    voxel_sorted = voxels[np.lexsort(voxels.T[::-1])]
    ijk_voxel_sorted = ijk_voxels[np.lexsort(ijk_voxels.T[::-1])]

    np.testing.assert_equal(voxel_sorted, ijk_voxel_sorted)

    expected_voxels = _sort_rows(np.array([[-1, -2, -3], [0, 0, 0], [1, 2, 3], [128, 0, 0]], dtype=np.int32))
    points_ws = wp.array(expected_voxels * 0.25 + np.array([0.0, 5.0, 10.0]), dtype=wp.vec3, device=device)
    volume_ws = wp.Volume.allocate_by_voxels(points_ws, voxel_size=0.25, translation=(0.0, 5.0, 10.0), device=device)
    np.testing.assert_array_equal(_sort_rows(volume_ws.get_voxels().numpy()), expected_voxels)


def test_volume_point_mask(test, device):
    voxel_points_np = np.array([[0, 0, 0], [1, 2, 3], [1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.int32)
    voxel_mask_np = np.array([1, 1, 0, 0, 1], dtype=np.int32)
    expected_voxels = _sort_rows(np.array([[0, 0, 0], [1, 2, 3], [7, 8, 9]], dtype=np.int32))
    voxel_points = wp.array(voxel_points_np, dtype=wp.int32, device=device)
    voxel_mask = wp.array(voxel_mask_np, dtype=wp.int32, device=device)

    voxel_volume = wp.Volume.allocate_by_voxels(voxel_points, voxel_size=1.0, device=device, point_mask=voxel_mask)
    np.testing.assert_array_equal(_sort_rows(voxel_volume.get_voxels().numpy()), expected_voxels)
    test.assertEqual(voxel_volume.get_voxel_count(), expected_voxels.shape[0])
    test.assertEqual(_device_voxel_count(voxel_volume, device), expected_voxels.shape[0])

    tile_points_np = np.array([[0, 0, 0], [8, 0, 0], [16, 0, 0], [16, 0, 0]], dtype=np.int32)
    tile_mask_np = np.array([1, 0, 1, 0], dtype=np.int32)
    expected_tiles = _sort_rows(np.array([[0, 0, 0], [16, 0, 0]], dtype=np.int32))
    tile_points = wp.array(tile_points_np, dtype=wp.int32, device=device)
    tile_mask = wp.array(tile_mask_np, dtype=wp.int32, device=device)

    tile_volume = wp.Volume.allocate_by_tiles(
        tile_points, voxel_size=1.0, bg_value=None, device=device, point_mask=tile_mask
    )
    np.testing.assert_array_equal(_sort_rows(tile_volume.get_tiles().numpy()), expected_tiles)
    test.assertEqual(tile_volume.get_voxel_count(), expected_tiles.shape[0] * 512)
    test.assertEqual(_device_voxel_count(tile_volume, device), expected_tiles.shape[0] * 512)

    _check_all_masked_volumes(test, device)


def _check_all_masked_volumes(test, device):
    points = wp.array([[0, 0, 0], [8, 0, 0]], dtype=wp.int32, device=device)
    all_masked = wp.zeros(points.shape[0], dtype=wp.int32, device=device)

    exact_voxel_volume = wp.Volume.allocate_by_voxels(points, voxel_size=1.0, device=device, point_mask=all_masked)
    test.assertEqual(exact_voxel_volume.get_active_stats(), wp.Volume.ActiveStats(0, 0, 0, 0))
    test.assertEqual(exact_voxel_volume.get_voxels().shape[0], 0)
    test.assertEqual(_device_voxel_count(exact_voxel_volume, device), 0)

    exact_tile_volume = wp.Volume.allocate_by_tiles(
        points, voxel_size=1.0, bg_value=1.0, device=device, point_mask=all_masked
    )
    test.assertEqual(exact_tile_volume.get_active_stats(), wp.Volume.ActiveStats(0, 0, 0, 0))
    test.assertEqual(exact_tile_volume.get_tiles().shape[0], 0)
    test.assertEqual(_device_voxel_count(exact_tile_volume, device), 0)

    status = wp.zeros(1, dtype=wp.uint32, device=device)
    rebuildable_volume = wp.Volume.allocate_by_voxels(
        points,
        voxel_size=1.0,
        device=device,
        rebuildable=True,
        max_active_voxels=2,
        max_leaf_nodes=2,
        max_lower_nodes=2,
        max_upper_nodes=2,
        status=status,
        point_mask=all_masked,
    )
    test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    test.assertEqual(rebuildable_volume.get_active_stats(), wp.Volume.ActiveStats(0, 0, 0, 0))
    test.assertEqual(_device_voxel_count(rebuildable_volume, device), 0)

    rebuildable_volume.rebuild(points, status=status)
    test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    test.assertEqual(rebuildable_volume.get_active_stats().voxel_count, 2)

    rebuildable_volume.rebuild(points, status=status, point_mask=all_masked)
    test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    test.assertEqual(rebuildable_volume.get_active_stats(), wp.Volume.ActiveStats(0, 0, 0, 0))
    test.assertEqual(_device_voxel_count(rebuildable_volume, device), 0)


def test_volume_voxel_count(test, device):
    points_np = np.array([[0, 0, 0], [1, 2, 3], [1, 2, 3], [4, 5, 6]], dtype=np.int32)
    active_voxels = _unique_rows(points_np)
    leaf_count, lower_count, upper_count = _grid_parent_counts(active_voxels)
    points = wp.array(points_np, dtype=wp.int32, device=device)
    status = wp.zeros(1, dtype=wp.uint32, device=device)

    exact_volume = wp.Volume.allocate_by_voxels(points, voxel_size=1.0, device=device)
    rebuildable_volume = wp.Volume.allocate_by_voxels(
        points,
        voxel_size=1.0,
        device=device,
        rebuildable=True,
        max_active_voxels=8,
        max_leaf_nodes=max(leaf_count, 2),
        max_lower_nodes=max(lower_count, 2),
        max_upper_nodes=max(upper_count, 2),
        status=status,
    )

    test.assertEqual(exact_volume.get_voxel_count(), active_voxels.shape[0])
    test.assertEqual(rebuildable_volume.get_voxel_count(), 8)
    test.assertEqual(_device_voxel_count(exact_volume, device), active_voxels.shape[0])
    test.assertEqual(_device_voxel_count(rebuildable_volume, device), active_voxels.shape[0])


def test_volume_rebuildable_setup_matches_exact_tiles(test, device):
    points_np = np.array(
        [
            [-1, -2, -3],
            [0, 0, 0],
            [1, 2, 3],
            [0, 8, 7],
            [0, 0, 128],
            [0, 0, 128],
            [128, 0, 0],
        ],
        dtype=np.int32,
    )
    tile_count, lower_count, upper_count = _grid_parent_counts(points_np)
    points_d = wp.array(points_np, dtype=wp.int32, device=device)

    status_f = wp.zeros(1, dtype=wp.uint32, device=device)
    volume_f_exact = wp.Volume.allocate_by_tiles(points_d, 1.0, 123.456, device=device)
    volume_f_rebuildable = wp.Volume.allocate_by_tiles(
        points_d,
        1.0,
        123.456,
        device=device,
        rebuildable=True,
        max_tiles=tile_count,
        max_lower_nodes=lower_count,
        max_upper_nodes=upper_count,
        status=status_f,
    )

    test.assertEqual(int(status_f.numpy()[0]), wp.Volume.REBUILD_SUCCESS)

    exact_tiles = _sort_rows(volume_f_exact.get_tiles().numpy())
    np.testing.assert_array_equal(exact_tiles, _unique_rows((points_np // 8) * 8))
    test.assertEqual(volume_f_exact.get_voxel_count(), tile_count * 512)
    rebuildable_tiles_out = wp.full((tile_count, 3), -999, dtype=wp.int32, device=device)
    volume_f_rebuildable.get_tiles(out=rebuildable_tiles_out)
    rebuildable_tiles = _sort_rows(_valid_coord_rows(rebuildable_tiles_out.numpy()))
    np.testing.assert_array_equal(rebuildable_tiles, exact_tiles)

    tiles_d = wp.array(exact_tiles, dtype=wp.int32, device=device)
    exact_values = wp.empty(tile_count * 512, dtype=wp.float32, device=device)
    rebuildable_values = wp.empty(tile_count * 512, dtype=wp.float32, device=device)
    wp.launch(test_volume_tile_store_f, dim=tile_count, inputs=[volume_f_exact.id, tiles_d], device=device)
    wp.launch(test_volume_tile_store_f, dim=tile_count, inputs=[volume_f_rebuildable.id, tiles_d], device=device)
    wp.launch(
        test_volume_tile_readback_f, dim=tile_count, inputs=[volume_f_exact.id, tiles_d, exact_values], device=device
    )
    wp.launch(
        test_volume_tile_readback_f,
        dim=tile_count,
        inputs=[volume_f_rebuildable.id, tiles_d, rebuildable_values],
        device=device,
    )
    np.testing.assert_array_equal(rebuildable_values.numpy(), exact_values.numpy())

    status_v = wp.zeros(1, dtype=wp.uint32, device=device)
    volume_v_exact = wp.Volume.allocate_by_tiles(points_d, 1.0, wp.vec3(1.0, 2.0, 3.0), device=device)
    volume_v_rebuildable = wp.Volume.allocate_by_tiles(
        points_d,
        1.0,
        wp.vec3(1.0, 2.0, 3.0),
        device=device,
        rebuildable=True,
        max_tiles=tile_count,
        max_lower_nodes=lower_count,
        max_upper_nodes=upper_count,
        status=status_v,
    )

    test.assertEqual(int(status_v.numpy()[0]), wp.Volume.REBUILD_SUCCESS)

    exact_vec_values = wp.empty(tile_count * 512, dtype=wp.vec3, device=device)
    rebuildable_vec_values = wp.empty(tile_count * 512, dtype=wp.vec3, device=device)
    wp.launch(test_volume_tile_store_v, dim=tile_count, inputs=[volume_v_exact.id, tiles_d], device=device)
    wp.launch(test_volume_tile_store_v, dim=tile_count, inputs=[volume_v_rebuildable.id, tiles_d], device=device)
    wp.launch(
        test_volume_tile_readback_v,
        dim=tile_count,
        inputs=[volume_v_exact.id, tiles_d, exact_vec_values],
        device=device,
    )
    wp.launch(
        test_volume_tile_readback_v,
        dim=tile_count,
        inputs=[volume_v_rebuildable.id, tiles_d, rebuildable_vec_values],
        device=device,
    )
    np.testing.assert_array_equal(rebuildable_vec_values.numpy(), exact_vec_values.numpy())

    status_i = wp.zeros(1, dtype=wp.uint32, device=device)
    volume_i_exact = wp.Volume.allocate_by_tiles(points_d, 1.0, int(7), device=device)
    volume_i_rebuildable = wp.Volume.allocate_by_tiles(
        points_d,
        1.0,
        int(7),
        device=device,
        rebuildable=True,
        max_tiles=tile_count,
        max_lower_nodes=lower_count,
        max_upper_nodes=upper_count,
        status=status_i,
    )

    test.assertEqual(int(status_i.numpy()[0]), wp.Volume.REBUILD_SUCCESS)

    exact_int_values = wp.empty(tile_count * 512, dtype=wp.int32, device=device)
    rebuildable_int_values = wp.empty(tile_count * 512, dtype=wp.int32, device=device)
    wp.launch(test_volume_tile_store_i, dim=tile_count, inputs=[volume_i_exact.id, tiles_d], device=device)
    wp.launch(test_volume_tile_store_i, dim=tile_count, inputs=[volume_i_rebuildable.id, tiles_d], device=device)
    wp.launch(
        test_volume_tile_readback_i,
        dim=tile_count,
        inputs=[volume_i_exact.id, tiles_d, exact_int_values],
        device=device,
    )
    wp.launch(
        test_volume_tile_readback_i,
        dim=tile_count,
        inputs=[volume_i_rebuildable.id, tiles_d, rebuildable_int_values],
        device=device,
    )
    np.testing.assert_array_equal(rebuildable_int_values.numpy(), exact_int_values.numpy())

    status_v4 = wp.zeros(1, dtype=wp.uint32, device=device)
    volume_v4_exact = wp.Volume.allocate_by_tiles(points_d, 1.0, wp.vec4(1.0, 2.0, 3.0, 4.0), device=device)
    volume_v4_rebuildable = wp.Volume.allocate_by_tiles(
        points_d,
        1.0,
        wp.vec4(1.0, 2.0, 3.0, 4.0),
        device=device,
        rebuildable=True,
        max_tiles=tile_count,
        max_lower_nodes=lower_count,
        max_upper_nodes=upper_count,
        status=status_v4,
    )

    test.assertEqual(int(status_v4.numpy()[0]), wp.Volume.REBUILD_SUCCESS)

    exact_vec4_values = wp.empty(tile_count * 512, dtype=wp.vec4, device=device)
    rebuildable_vec4_values = wp.empty(tile_count * 512, dtype=wp.vec4, device=device)
    wp.launch(test_volume_tile_store_v4, dim=tile_count, inputs=[volume_v4_exact.id, tiles_d], device=device)
    wp.launch(test_volume_tile_store_v4, dim=tile_count, inputs=[volume_v4_rebuildable.id, tiles_d], device=device)
    wp.launch(
        test_volume_tile_readback_v4,
        dim=tile_count,
        inputs=[volume_v4_exact.id, tiles_d, exact_vec4_values],
        device=device,
    )
    wp.launch(
        test_volume_tile_readback_v4,
        dim=tile_count,
        inputs=[volume_v4_rebuildable.id, tiles_d, rebuildable_vec4_values],
        device=device,
    )
    np.testing.assert_array_equal(rebuildable_vec4_values.numpy(), exact_vec4_values.numpy())

    status_index = wp.zeros(1, dtype=wp.uint32, device=device)
    volume_index_exact = wp.Volume.allocate_by_tiles(points_d, 1.0, bg_value=None, device=device)
    volume_index_rebuildable = wp.Volume.allocate_by_tiles(
        points_d,
        1.0,
        bg_value=None,
        device=device,
        rebuildable=True,
        max_tiles=tile_count,
        max_lower_nodes=lower_count,
        max_upper_nodes=upper_count,
        status=status_index,
    )

    test.assertEqual(int(status_index.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    np.testing.assert_array_equal(_sort_rows(volume_index_exact.get_tiles().numpy()), exact_tiles)

    tile_voxels = _tile_voxels(exact_tiles)
    inactive_voxels = np.array([[4096, 4096, 4096], [-4097, 0, 0], [0, 7, 128]], dtype=np.int32)
    query_voxels = np.vstack((tile_voxels, inactive_voxels))
    np.testing.assert_array_equal(
        _lookup_indices(volume_index_rebuildable, query_voxels, device),
        _lookup_indices(volume_index_exact, query_voxels, device),
    )


def test_volume_rebuild_tiles_mutable_background(test, device):
    points = wp.array([[0, 0, 0]], dtype=wp.int32, device=device)
    original_background = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    backgrounds = ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    volumes = []
    for background in backgrounds:
        status = wp.zeros(1, dtype=wp.uint32, device=device)
        volume = wp.Volume.allocate_by_tiles(
            points,
            voxel_size=1.0,
            bg_value=background,
            device=device,
            rebuildable=True,
            max_tiles=1,
            max_lower_nodes=1,
            max_upper_nodes=1,
            status=status,
        )
        volumes.append((volume, status, volume.get_grid_info()))

    backgrounds[0][0] = 10.0
    backgrounds[1].append(4.0)

    for volume, status, _ in volumes:
        volume.rebuild(points, status=status)

    for volume, status, original_info in volumes:
        test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
        test.assertTrue(wp.types.types_equal(volume.dtype, wp.vec3))
        rebuilt_info = volume.get_grid_info()
        test.assertEqual(rebuilt_info.type_str, original_info.type_str)
        test.assertEqual(rebuilt_info.size_in_bytes, original_info.size_in_bytes)

        rebuilt_values = wp.empty(512, dtype=wp.vec3, device=device)
        wp.launch(test_volume_tile_readback_v, dim=1, inputs=[volume.id, points, rebuilt_values], device=device)
        np.testing.assert_array_equal(rebuilt_values.numpy(), np.tile(original_background, (512, 1)))


def test_volume_rebuildable_setup_matches_exact_voxels(test, device):
    points_np = np.array(
        [
            [-1, -2, -3],
            [0, 0, 0],
            [1, 2, 3],
            [0, 8, 7],
            [0, 0, 128],
            [0, 0, 128],
            [128, 0, 0],
            [129, 0, 0],
        ],
        dtype=np.int32,
    )
    active_voxels = _unique_rows(points_np)
    leaf_count, lower_count, upper_count = _grid_parent_counts(active_voxels)
    points_d = wp.array(points_np, dtype=wp.int32, device=device)
    status = wp.zeros(1, dtype=wp.uint32, device=device)

    volume_exact = wp.Volume.allocate_by_voxels(points_d, 1.0, device=device)
    volume_rebuildable = wp.Volume.allocate_by_voxels(
        points_d,
        1.0,
        device=device,
        rebuildable=True,
        max_active_voxels=len(active_voxels),
        max_leaf_nodes=leaf_count,
        max_lower_nodes=lower_count,
        max_upper_nodes=upper_count,
        status=status,
    )

    test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    test.assertFalse(volume_exact.is_rebuildable)
    test.assertEqual(volume_exact.get_rebuild_info(), wp.Volume.RebuildInfo(None, 0, 0, 0, 0))
    test.assertEqual(
        volume_exact.get_active_stats(),
        wp.Volume.ActiveStats(len(active_voxels), leaf_count, lower_count, upper_count),
    )

    exact_voxels = _sort_rows(volume_exact.get_voxels().numpy())
    np.testing.assert_array_equal(exact_voxels, active_voxels)
    rebuildable_voxels_out = wp.full((len(active_voxels), 3), -999, dtype=wp.int32, device=device)
    volume_rebuildable.get_voxels(out=rebuildable_voxels_out)
    rebuildable_voxels = _sort_rows(_valid_coord_rows(rebuildable_voxels_out.numpy()))
    np.testing.assert_array_equal(rebuildable_voxels, exact_voxels)

    inactive_voxels = np.array([[4096, 4096, 4096], [-4097, 0, 0], [0, 7, 128]], dtype=np.int32)
    query_voxels = np.vstack((active_voxels, inactive_voxels))
    np.testing.assert_array_equal(
        _lookup_indices(volume_rebuildable, query_voxels, device),
        _lookup_indices(volume_exact, query_voxels, device),
    )


def _valid_coord_rows(values, sentinel=-999):
    return values[np.any(values != sentinel, axis=1)]


def _assert_no_active_tile_values(volume):
    # TreeData follows the 672-byte GridData; its three active tile counts start at byte 44.
    counts = np.frombuffer(volume.array().numpy(), dtype=np.uint32, count=3, offset=672 + 44)
    np.testing.assert_array_equal(counts, [0, 0, 0])


def test_volume_rebuild_tiles(test, device):
    """Verify that masked rebuilds of index and value tile volumes activate exactly the unmasked tiles.

    The rebuilds run eagerly on every device; the ``*_capture`` tests cover graph-captured rebuilds on CUDA.
    ``get_tiles(out=)`` writes into a ``-999``-filled array that is larger than the active tile count, so only the
    rows it writes are compared.
    """
    initial_tiles = wp.array([[0, 0, 0]], dtype=wp.int32, device=device)
    rebuild_tiles = wp.array(
        [[8, 0, 0], [8, 0, 0], [0, 16, 0], [0, 0, 128], [128, 0, 0]], dtype=wp.int32, device=device
    )
    tile_mask = wp.array([1, 0, 1, 0, 1], dtype=wp.int32, device=device)
    expected_tiles = _sort_rows(np.array([[0, 16, 0], [8, 0, 0], [128, 0, 0]], dtype=np.int32))

    index_status = wp.zeros(1, dtype=wp.uint32, device=device)
    index_volume = wp.Volume.allocate_by_tiles(
        initial_tiles,
        voxel_size=1.0,
        bg_value=None,
        device=device,
        rebuildable=True,
        max_tiles=4,
        max_lower_nodes=4,
        max_upper_nodes=4,
        status=index_status,
    )
    test.assertEqual(int(index_status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    test.assertEqual(index_volume.get_rebuild_info(), wp.Volume.RebuildInfo("tiles", 4 * 512, 4, 4, 4))
    test.assertEqual(index_volume.get_voxel_count(), 4 * 512)
    index_volume.rebuild(rebuild_tiles, status=index_status, point_mask=tile_mask)
    test.assertEqual(int(index_status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    leaf_count, lower_count, upper_count = _grid_parent_counts(_tile_voxels(expected_tiles))
    test.assertEqual(
        index_volume.get_active_stats(),
        wp.Volume.ActiveStats(expected_tiles.shape[0] * 512, leaf_count, lower_count, upper_count),
    )
    tiles = wp.full((4, 3), -999, dtype=wp.int32, device=device)
    index_volume.get_tiles(out=tiles)
    np.testing.assert_array_equal(_sort_rows(_valid_coord_rows(tiles.numpy())), expected_tiles)

    value_status = wp.zeros(1, dtype=wp.uint32, device=device)
    value_volume = wp.Volume.allocate_by_tiles(
        initial_tiles,
        voxel_size=1.0,
        bg_value=wp.float64(3.0),
        device=device,
        rebuildable=True,
        max_tiles=4,
        max_lower_nodes=4,
        max_upper_nodes=4,
        status=value_status,
    )
    test.assertTrue(wp.types.types_equal(value_volume.dtype, wp.float64))
    value_volume.rebuild(rebuild_tiles, status=value_status, point_mask=tile_mask)
    test.assertEqual(int(value_status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    value_tiles = wp.full((4, 3), -999, dtype=wp.int32, device=device)
    value_volume.get_tiles(out=value_tiles)
    np.testing.assert_array_equal(_sort_rows(_valid_coord_rows(value_tiles.numpy())), expected_tiles)
    _assert_no_active_tile_values(index_volume)
    _assert_no_active_tile_values(value_volume)


def test_volume_rebuild_voxels(test, device):
    """Verify that masked and anisotropic world-space voxel rebuilds activate exactly the expected voxels.

    The rebuilds run eagerly on every device; the ``*_capture`` tests cover graph-captured rebuilds on CUDA.
    ``get_voxels(out=)`` writes into a ``-999``-filled array that is larger than the active voxel count, so only the
    rows it writes are compared.
    """
    initial_voxels = wp.array([[0, 0, 0]], dtype=wp.int32, device=device)
    rebuild_voxels = wp.array([[1, 2, 3], [1, 2, 3], [4, 5, 6], [7, 8, 9], [11, 12, 13]], dtype=wp.int32, device=device)
    voxel_mask = wp.array([1, 1, 0, 1, 0], dtype=wp.int32, device=device)
    expected_voxels = _sort_rows(np.array([[1, 2, 3], [7, 8, 9]], dtype=np.int32))
    voxel_status = wp.zeros(1, dtype=wp.uint32, device=device)
    voxel_volume = wp.Volume.allocate_by_voxels(
        initial_voxels,
        voxel_size=1.0,
        device=device,
        rebuildable=True,
        max_active_voxels=4,
        max_leaf_nodes=4,
        max_lower_nodes=4,
        max_upper_nodes=4,
        status=voxel_status,
    )
    test.assertEqual(int(voxel_status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    test.assertEqual(voxel_volume.get_rebuild_info(), wp.Volume.RebuildInfo("voxels", 4, 4, 4, 4))
    test.assertEqual(voxel_volume.get_voxel_count(), 4)
    voxel_volume.rebuild(rebuild_voxels, status=voxel_status, point_mask=voxel_mask)
    test.assertEqual(int(voxel_status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    leaf_count, lower_count, upper_count = _grid_parent_counts(expected_voxels)
    test.assertEqual(
        voxel_volume.get_active_stats(),
        wp.Volume.ActiveStats(expected_voxels.shape[0], leaf_count, lower_count, upper_count),
    )
    voxels = wp.full((4, 3), -999, dtype=wp.int32, device=device)
    voxel_volume.get_voxels(out=voxels)
    np.testing.assert_array_equal(_sort_rows(_valid_coord_rows(voxels.numpy())), expected_voxels)
    _assert_no_active_tile_values(voxel_volume)

    voxel_size = (0.25, 0.5, 1.0)
    translation = wp.vec3(-1.0, 2.0, -3.0)
    points_ws = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32) * np.array(voxel_size) + np.array(translation)
    world_space_volume = wp.Volume.allocate_by_voxels(
        wp.array([[-1.0, 2.0, -3.0]], dtype=wp.vec3, device=device),
        voxel_size=voxel_size,
        translation=translation,
        device=device,
        rebuildable=True,
        max_active_voxels=4,
        max_leaf_nodes=4,
        max_lower_nodes=4,
        max_upper_nodes=4,
    )
    world_space_volume.rebuild(wp.array(points_ws, dtype=wp.vec3, device=device))
    world_voxels = wp.full((4, 3), -999, dtype=wp.int32, device=device)
    world_space_volume.get_voxels(out=world_voxels)
    np.testing.assert_array_equal(_sort_rows(_valid_coord_rows(world_voxels.numpy())), [[1, 2, 3], [4, 5, 6]])


def test_volume_empty_rebuildable_allocation(test, device):
    points = wp.empty((0, 3), dtype=wp.int32, device=device)
    status = wp.zeros(1, dtype=wp.uint32, device=device)
    for allocate, capacity in (
        (wp.Volume.allocate_by_tiles, {"max_tiles": 1}),
        (wp.Volume.allocate_by_voxels, {"max_active_voxels": 1}),
    ):
        with test.subTest(allocate=allocate.__name__):
            status.zero_()
            with test.assertRaisesRegex(RuntimeError, "Failed to create volume"):
                allocate(points, voxel_size=1.0, device=device, status=status, **capacity)
            test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_INVALID_INPUT)


def test_volume_rebuild_capacity_status(test, device):
    """Verify that exceeding the voxel capacity sets the capacity-exceeded status on rebuild and allocation.

    When the initial points already exceed the capacity, the volume keeps its requested capacity and its active
    voxel and node counts stay within it.
    """
    overflow_points = wp.array([[1, 2, 3], [4, 5, 6]], dtype=wp.int32, device=device)

    overflow_status = wp.zeros(1, dtype=wp.uint32, device=device)
    overflow_volume = wp.Volume.allocate_by_voxels(
        wp.array([[0, 0, 0]], dtype=wp.int32, device=device),
        voxel_size=1.0,
        device=device,
        rebuildable=True,
        max_active_voxels=1,
        max_leaf_nodes=1,
        max_lower_nodes=1,
        max_upper_nodes=1,
        status=overflow_status,
    )
    overflow_volume.rebuild(overflow_points, status=overflow_status)
    test.assertTrue(int(overflow_status.numpy()[0]) & wp.Volume.REBUILD_VOXEL_CAPACITY_EXCEEDED)

    initial_overflow_status = wp.zeros(1, dtype=wp.uint32, device=device)
    initial_overflow_volume = wp.Volume.allocate_by_voxels(
        overflow_points,
        voxel_size=1.0,
        device=device,
        rebuildable=True,
        max_active_voxels=1,
        max_leaf_nodes=1,
        max_lower_nodes=1,
        max_upper_nodes=1,
        status=initial_overflow_status,
    )
    test.assertTrue(int(initial_overflow_status.numpy()[0]) & wp.Volume.REBUILD_VOXEL_CAPACITY_EXCEEDED)
    test.assertEqual(initial_overflow_volume.get_rebuild_info(), wp.Volume.RebuildInfo("voxels", 1, 1, 1, 1))
    initial_overflow_stats = initial_overflow_volume.get_active_stats()
    test.assertLessEqual(initial_overflow_stats.voxel_count, 1)
    test.assertLessEqual(initial_overflow_stats.leaf_node_count, 1)
    test.assertLessEqual(initial_overflow_stats.lower_node_count, 1)
    test.assertLessEqual(initial_overflow_stats.upper_node_count, 1)
    test.assertLessEqual(_device_voxel_count(initial_overflow_volume, device), 1)


# Origins of the 20 upper nodes (4096^3 voxels each) that the upper-node tests fill, plus one whose points are all
# masked out. Twenty upper nodes need five bits for their index in the builders' sort keys, and outnumber the 16 recent
# upper keys that the host builder remembers.
_UPPER_NODE_ORIGINS = 4096 * np.array(
    [[i, j, k] for i in (-2, -1, 0, 1, 2) for j in (-1, 0) for k in (0, 1)], dtype=np.int32
)
_MASKED_UPPER_NODE_ORIGIN = np.array([-8192, -8192, -8192], dtype=np.int32)


def _upper_node_points(local_coords, masked_only_coords):
    """Return shuffled points and their mask for ``local_coords`` repeated in every upper node.

    Every upper node holds the same local coordinates, so sort keys from different upper nodes differ only in their
    upper-node bits. Each unmasked coordinate appears four times, one copy masked out. ``masked_only_coords`` and
    every coordinate in the masked upper node appear only masked out.
    """
    active = (_UPPER_NODE_ORIGINS[:, None, :] + local_coords[None, :, :]).reshape(-1, 3)
    masked_only = np.vstack((masked_only_coords, _MASKED_UPPER_NODE_ORIGIN + local_coords))
    points = np.vstack((np.repeat(active, 4, axis=0), np.repeat(masked_only, 2, axis=0))).astype(np.int32)
    mask = np.concatenate((np.tile([1, 1, 0, 1], len(active)), np.zeros(2 * len(masked_only)))).astype(np.int32)
    order = np.random.default_rng(1793).permutation(len(points))
    return points[order], mask[order]


def _check_voxel_volume(test, volume, expected_voxels, absent_voxels, device):
    leaf_count, lower_count, upper_count = _grid_parent_counts(expected_voxels)
    test.assertEqual(
        volume.get_active_stats(),
        wp.Volume.ActiveStats(len(expected_voxels), leaf_count, lower_count, upper_count),
    )
    voxels = volume.get_voxels().numpy()
    np.testing.assert_array_equal(_sort_rows(voxels), expected_voxels)
    np.testing.assert_array_equal(_lookup_indices(volume, voxels, device), np.arange(len(expected_voxels)))
    np.testing.assert_array_equal(_lookup_indices(volume, absent_voxels, device), np.full(len(absent_voxels), -1))


def test_volume_build_voxels_upper_nodes(test, device):
    """Verify voxel builds whose points span several upper nodes, repeat often, and are partly masked out.

    Exact allocation, rebuildable allocation, and rebuild must all activate exactly the unmasked voxels, and looking
    up each voxel returned by ``get_voxels()`` must return its position in that array.
    """
    local_voxels = np.array(
        [[0, 0, 0], [1, 2, 3], [7, 7, 7], [8, 0, 0], [127, 5, 9], [128, 64, 3], [2000, 100, 3000], [4095, 4095, 4095]],
        dtype=np.int32,
    )
    # One voxel in a leaf and lower node of its own, and one in a leaf shared with an unmasked voxel.
    masked_only_voxels = np.array([[3000, 3000, 3000], [-4094, 0, 0]], dtype=np.int32)
    points_np, mask_np = _upper_node_points(local_voxels, masked_only_voxels)
    expected_voxels = _unique_rows(points_np[mask_np != 0])
    absent_voxels = np.vstack((masked_only_voxels, _MASKED_UPPER_NODE_ORIGIN + local_voxels))
    leaf_count, lower_count, upper_count = _grid_parent_counts(expected_voxels)
    test.assertEqual(upper_count, 20)

    points = wp.array(points_np, dtype=wp.int32, device=device)
    mask = wp.array(mask_np, dtype=wp.int32, device=device)
    capacities = {
        "max_active_voxels": len(expected_voxels),
        "max_leaf_nodes": leaf_count,
        "max_lower_nodes": lower_count,
        "max_upper_nodes": upper_count,
    }

    exact_volume = wp.Volume.allocate_by_voxels(points, voxel_size=1.0, device=device, point_mask=mask)
    _check_voxel_volume(test, exact_volume, expected_voxels, absent_voxels, device)

    status = wp.zeros(1, dtype=wp.uint32, device=device)
    rebuildable_volume = wp.Volume.allocate_by_voxels(
        points, voxel_size=1.0, device=device, rebuildable=True, status=status, point_mask=mask, **capacities
    )
    test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    _check_voxel_volume(test, rebuildable_volume, expected_voxels, absent_voxels, device)

    rebuilt_volume = wp.Volume.allocate_by_voxels(
        wp.array([[0, 0, 0]], dtype=wp.int32, device=device),
        voxel_size=1.0,
        device=device,
        rebuildable=True,
        **capacities,
    )
    rebuilt_volume.rebuild(points, status=status, point_mask=mask)
    test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    _check_voxel_volume(test, rebuilt_volume, expected_voxels, absent_voxels, device)


def _check_tile_volume(test, volume, expected_tiles, absent_tiles, device):
    leaf_count, lower_count, upper_count = _grid_parent_counts(expected_tiles)
    test.assertEqual(
        volume.get_active_stats(),
        wp.Volume.ActiveStats(len(expected_tiles) * 512, leaf_count, lower_count, upper_count),
    )
    tiles = volume.get_tiles().numpy()
    np.testing.assert_array_equal(_sort_rows(tiles), expected_tiles)
    np.testing.assert_array_equal(_lookup_indices(volume, tiles, device), np.arange(len(expected_tiles)) * 512)
    np.testing.assert_array_equal(_lookup_indices(volume, absent_tiles, device), np.full(len(absent_tiles), -1))


def test_volume_build_tiles_upper_nodes(test, device):
    """Verify index tile builds whose points span several upper nodes, repeat often, and are partly masked out.

    Exact allocation, rebuildable allocation, and rebuild must all activate exactly the unmasked tiles, and looking
    up the origin of each tile returned by ``get_tiles()`` must return the first index of that tile.
    """
    local_tiles = np.array(
        [[0, 0, 0], [8, 0, 0], [120, 0, 8], [128, 64, 0], [2000, 96, 3000], [4088, 4088, 4088]], dtype=np.int32
    )
    # A tile in a lower node of its own.
    masked_only_tiles = np.array([[2992, 2992, 2992]], dtype=np.int32)
    points_np, mask_np = _upper_node_points(local_tiles, masked_only_tiles)
    expected_tiles = _unique_rows(points_np[mask_np != 0])
    absent_tiles = np.vstack((masked_only_tiles, _MASKED_UPPER_NODE_ORIGIN + local_tiles))
    leaf_count, lower_count, upper_count = _grid_parent_counts(expected_tiles)
    test.assertEqual(upper_count, 20)

    points = wp.array(points_np, dtype=wp.int32, device=device)
    mask = wp.array(mask_np, dtype=wp.int32, device=device)
    capacities = {"max_tiles": leaf_count, "max_lower_nodes": lower_count, "max_upper_nodes": upper_count}

    exact_volume = wp.Volume.allocate_by_tiles(points, voxel_size=1.0, bg_value=None, device=device, point_mask=mask)
    _check_tile_volume(test, exact_volume, expected_tiles, absent_tiles, device)

    status = wp.zeros(1, dtype=wp.uint32, device=device)
    rebuildable_volume = wp.Volume.allocate_by_tiles(
        points,
        voxel_size=1.0,
        bg_value=None,
        device=device,
        rebuildable=True,
        status=status,
        point_mask=mask,
        **capacities,
    )
    test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    _check_tile_volume(test, rebuildable_volume, expected_tiles, absent_tiles, device)

    rebuilt_volume = wp.Volume.allocate_by_tiles(
        wp.array([[0, 0, 0]], dtype=wp.int32, device=device),
        voxel_size=1.0,
        bg_value=None,
        device=device,
        rebuildable=True,
        **capacities,
    )
    rebuilt_volume.rebuild(points, status=status, point_mask=mask)
    test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    _check_tile_volume(test, rebuilt_volume, expected_tiles, absent_tiles, device)


def _allocate_voxels(points_np, device):
    return wp.Volume.allocate_by_voxels(
        wp.array(points_np, dtype=wp.int32, device=device), voxel_size=1.0, device=device
    )


def test_volume_build_voxels_key_edges(test, device):
    """Verify voxel builds whose sort keys sit at the edges of the host builder's key sort.

    The host builder sorts each voxel's 64-bit key 11 bits at a time, up to the highest bit any key sets. In each of
    the first three builds, two voxels share a leaf and a third sets key bit 11, 22, or 33, the first bit of a sort
    pass, while its lower bits fall between theirs, so a pass too few would split the shared leaf. The last build
    starts with points in the lowest upper node, whose key is 0.
    """
    lowest = np.iinfo(np.int32).min
    key_bit_11_voxels = np.array([[0, 0, 0], [0, 0, 2], [0, 0, 33]], dtype=np.int32)
    key_bit_22_voxels = np.array([[0, 0, 0], [0, 0, 2], [0, 0, 257]], dtype=np.int32)
    key_bit_33_voxels = np.array([[0, 0, 0], [0, 0, 2], [512, 0, 1]], dtype=np.int32)
    lowest_upper_node_voxels = np.array(
        [[lowest, lowest, lowest], [lowest + 1, lowest + 2, lowest + 3], [0, 0, 0]], dtype=np.int32
    )
    absent_voxels = np.array([[0, 0, 1], [lowest, lowest, lowest + 1]], dtype=np.int32)

    _check_voxel_volume(
        test, _allocate_voxels(key_bit_11_voxels, device), _sort_rows(key_bit_11_voxels), absent_voxels, device
    )
    _check_voxel_volume(
        test, _allocate_voxels(key_bit_22_voxels, device), _sort_rows(key_bit_22_voxels), absent_voxels, device
    )
    _check_voxel_volume(
        test, _allocate_voxels(key_bit_33_voxels, device), _sort_rows(key_bit_33_voxels), absent_voxels, device
    )
    _check_voxel_volume(
        test,
        _allocate_voxels(lowest_upper_node_voxels, device),
        _sort_rows(lowest_upper_node_voxels),
        absent_voxels,
        device,
    )


def test_volume_allocate_capacity_out_of_memory(test, device):
    """Verify that a rebuild capacity too large to allocate raises instead of crashing, and leaves the device usable.

    Reserving ``2**32 - 1`` upper nodes takes more than a petabyte, which no 64-bit address space or GPU can hold, so
    the allocation fails without touching memory.
    """
    points = wp.array([[0, 0, 0]], dtype=wp.int32, device=device)
    max_upper_nodes = 2**32 - 1
    message = r"Failed to allocate \d+ bytes .* 4294967295 upper nodes"

    with suppress_native_error_output():
        with test.assertRaisesRegex(RuntimeError, message):
            wp.Volume.allocate_by_voxels(points, voxel_size=1.0, device=device, max_upper_nodes=max_upper_nodes)
        with test.assertRaisesRegex(RuntimeError, message):
            wp.Volume.allocate_by_tiles(
                points, voxel_size=1.0, bg_value=0.0, device=device, max_upper_nodes=max_upper_nodes
            )
        with test.assertRaisesRegex(RuntimeError, message):
            wp.Volume.allocate_by_tiles(
                points, voxel_size=1.0, bg_value=None, device=device, max_upper_nodes=max_upper_nodes
            )

    # A retry with a capacity that fits must succeed without reporting the earlier failure
    retry_points = wp.array([[1, 2, 3]], dtype=wp.int32, device=device)
    capture = StdErrCapture()
    capture.begin()
    try:
        volume = wp.Volume.allocate_by_voxels(
            retry_points,
            voxel_size=1.0,
            device=device,
            max_active_voxels=1,
            max_leaf_nodes=1,
            max_lower_nodes=1,
            max_upper_nodes=1,
        )
        wp.synchronize_device(device)
    finally:
        output = capture.end()
    test.assertEqual(output, "")
    test.assertEqual(volume.get_active_stats(), wp.Volume.ActiveStats(1, 1, 1, 1))
    test.assertEqual(_device_voxel_count(volume, device), 1)
    np.testing.assert_array_equal(_lookup_indices(volume, np.array([[1, 2, 3]]), device), [0])


def test_volume_allocate_without_points(test, device):
    """Verify that allocating a volume, exact or rebuildable, from no points raises an error that names the point count.

    An earlier, unrelated allocation failure must not show up in the message. Rebuildable allocations also report
    ``Volume.REBUILD_INVALID_INPUT`` through ``status``.
    """
    points = wp.array([[0, 0, 0]], dtype=wp.int32, device=device)
    no_points = wp.empty((0, 3), dtype=wp.int32, device=device)
    message = r"needs between 1 and 2147483647 points, got 0"
    voxel_status = wp.zeros(1, dtype=wp.uint32, device=device)
    tile_status = wp.zeros(1, dtype=wp.uint32, device=device)
    index_tile_status = wp.zeros(1, dtype=wp.uint32, device=device)

    with suppress_native_error_output():
        with test.assertRaises(RuntimeError):
            wp.Volume.allocate_by_voxels(points, voxel_size=1.0, device=device, max_upper_nodes=2**32 - 1)
        with test.assertRaisesRegex(RuntimeError, message):
            wp.Volume.allocate_by_voxels(no_points, voxel_size=1.0, device=device)
        with test.assertRaisesRegex(RuntimeError, message):
            wp.Volume.allocate_by_tiles(no_points, voxel_size=1.0, bg_value=0.0, device=device)
        with test.assertRaisesRegex(RuntimeError, message):
            wp.Volume.allocate_by_tiles(no_points, voxel_size=1.0, bg_value=None, device=device)
        with test.assertRaisesRegex(RuntimeError, message):
            wp.Volume.allocate_by_voxels(
                no_points, voxel_size=1.0, device=device, max_active_voxels=4, status=voxel_status
            )
        with test.assertRaisesRegex(RuntimeError, message):
            wp.Volume.allocate_by_tiles(
                no_points, voxel_size=1.0, bg_value=0.0, device=device, max_tiles=2, status=tile_status
            )
        with test.assertRaisesRegex(RuntimeError, message):
            wp.Volume.allocate_by_tiles(
                no_points, voxel_size=1.0, bg_value=None, device=device, max_tiles=2, status=index_tile_status
            )

    test.assertEqual(int(voxel_status.numpy()[0]), wp.Volume.REBUILD_INVALID_INPUT)
    test.assertEqual(int(tile_status.numpy()[0]), wp.Volume.REBUILD_INVALID_INPUT)
    test.assertEqual(int(index_tile_status.numpy()[0]), wp.Volume.REBUILD_INVALID_INPUT)


def test_volume_allocate_capture(test, device):
    voxel_points = wp.array([[1, 2, 3], [4, 5, 6]], dtype=wp.int32, device=device)
    tile_points = wp.array([[0, 0, 0], [8, 0, 0]], dtype=wp.int32, device=device)
    counts = wp.zeros(3, dtype=wp.int32, device=device)

    volumes = {}
    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        volumes["voxels"] = wp.Volume.allocate_by_voxels(
            voxel_points,
            voxel_size=1.0,
            device=device,
            rebuildable=True,
            max_active_voxels=4,
            max_leaf_nodes=4,
            max_lower_nodes=4,
            max_upper_nodes=4,
        )
        volumes["index_tiles"] = wp.Volume.allocate_by_tiles(
            tile_points,
            voxel_size=1.0,
            bg_value=None,
            device=device,
            rebuildable=True,
            max_tiles=4,
            max_lower_nodes=4,
            max_upper_nodes=4,
        )
        volumes["value_tiles"] = wp.Volume.allocate_by_tiles(
            tile_points,
            voxel_size=1.0,
            bg_value=2.0,
            device=device,
            rebuildable=True,
            max_tiles=4,
            max_lower_nodes=4,
            max_upper_nodes=4,
        )
        wp.launch(
            test_volume_counts_kernel,
            dim=1,
            inputs=[
                volumes["voxels"].id,
                volumes["index_tiles"].id,
                volumes["value_tiles"].id,
                counts,
            ],
            device=device,
        )

    for _ in range(2):
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(counts.numpy(), np.array([2, 1024, 1024]))
        test.assertEqual(volumes["voxels"].get_active_stats().voxel_count, 2)
        test.assertEqual(volumes["index_tiles"].get_active_stats().leaf_node_count, 2)
        test.assertEqual(volumes["value_tiles"].get_active_stats().leaf_node_count, 2)


def test_volume_rebuild_tiles_capture(test, device):
    points_initial = wp.array([[0, 0, 0]], dtype=wp.int32, device=device)
    points_rebuild = wp.array([[8, 0, 0], [8, 0, 0], [0, 8, 0]], dtype=wp.int32, device=device)
    status = wp.zeros(1, dtype=wp.uint32, device=device)

    volume = wp.Volume.allocate_by_tiles(
        points_initial,
        voxel_size=1.0,
        bg_value=0.0,
        device=device,
        rebuildable=True,
        max_tiles=4,
        max_lower_nodes=4,
        max_upper_nodes=4,
        status=status,
    )

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        volume.rebuild(points_rebuild, status=status)

    wp.capture_launch(capture.graph)

    test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)

    tiles = wp.full((4, 3), -999, dtype=wp.int32, device=device)
    volume.get_tiles(out=tiles)
    tiles_np = _valid_coord_rows(tiles.numpy())
    tiles_np = tiles_np[np.lexsort(tiles_np.T[::-1])]
    np.testing.assert_array_equal(tiles_np, np.array([[0, 8, 0], [8, 0, 0]], dtype=np.int32))


def test_volume_rebuild_tiles_parent_key_capture(test, device):
    points_initial = wp.array([[0, 0, 0]], dtype=wp.int32, device=device)
    points_rebuild = wp.array([[0, 0, 0], [0, 0, 128], [0, 8, 0], [0, 0, 128]], dtype=wp.int32, device=device)
    status = wp.zeros(1, dtype=wp.uint32, device=device)

    volume = wp.Volume.allocate_by_tiles(
        points_initial,
        voxel_size=1.0,
        bg_value=0.0,
        device=device,
        rebuildable=True,
        max_tiles=3,
        max_lower_nodes=2,
        max_upper_nodes=1,
        status=status,
    )

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        volume.rebuild(points_rebuild, status=status)

    wp.capture_launch(capture.graph)

    test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)


def test_volume_rebuild_voxels_capture(test, device):
    points_initial = wp.array([[0, 0, 0]], dtype=wp.int32, device=device)
    points_rebuild = wp.array([[1, 2, 3], [1, 2, 3], [4, 5, 6]], dtype=wp.int32, device=device)
    status = wp.zeros(1, dtype=wp.uint32, device=device)

    volume = wp.Volume.allocate_by_voxels(
        points_initial,
        voxel_size=1.0,
        device=device,
        rebuildable=True,
        max_active_voxels=4,
        max_leaf_nodes=4,
        max_lower_nodes=4,
        max_upper_nodes=4,
        status=status,
    )

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        volume.rebuild(points_rebuild, status=status)

    wp.capture_launch(capture.graph)

    test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    test.assertEqual(volume.get_active_stats(), wp.Volume.ActiveStats(2, 1, 1, 1))

    voxels = wp.full((4, 3), -999, dtype=wp.int32, device=device)
    volume.get_voxels(out=voxels)
    voxels_np = _valid_coord_rows(voxels.numpy())
    voxels_np = voxels_np[np.lexsort(voxels_np.T[::-1])]
    np.testing.assert_array_equal(voxels_np, np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32))


def test_volume_rebuild_voxels_point_mask_capture(test, device):
    points_initial = wp.array([[0, 0, 0]], dtype=wp.int32, device=device)
    points_rebuild = wp.array([[1, 2, 3], [1, 2, 3], [4, 5, 6], [7, 8, 9], [11, 12, 13]], dtype=wp.int32, device=device)
    point_mask = wp.array([1, 1, 0, 1, 0], dtype=wp.int32, device=device)
    status = wp.zeros(1, dtype=wp.uint32, device=device)
    voxel_count = wp.empty(1, dtype=wp.int32, device=device)

    volume = wp.Volume.allocate_by_voxels(
        points_initial,
        voxel_size=1.0,
        device=device,
        rebuildable=True,
        max_active_voxels=4,
        max_leaf_nodes=4,
        max_lower_nodes=4,
        max_upper_nodes=4,
        status=status,
    )

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        volume.rebuild(points_rebuild, status=status, point_mask=point_mask)
        wp.launch(test_volume_voxel_count_kernel, dim=1, inputs=[volume.id, voxel_count], device=device)

    wp.capture_launch(capture.graph)

    test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    test.assertEqual(int(voxel_count.numpy()[0]), 2)

    voxels = wp.full((4, 3), -999, dtype=wp.int32, device=device)
    volume.get_voxels(out=voxels)
    voxels_np = _valid_coord_rows(voxels.numpy())
    voxels_np = voxels_np[np.lexsort(voxels_np.T[::-1])]
    np.testing.assert_array_equal(voxels_np, np.array([[1, 2, 3], [7, 8, 9]], dtype=np.int32))


def test_volume_rebuild_capacity_status_capture(test, device):
    points_initial = wp.array([[0, 0, 0]], dtype=wp.int32, device=device)
    tile_points_overflow = wp.array([[0, 0, 0], [8, 0, 0]], dtype=wp.int32, device=device)
    voxel_points_overflow = wp.array([[1, 2, 3], [4, 5, 6]], dtype=wp.int32, device=device)
    tile_status = wp.zeros(1, dtype=wp.uint32, device=device)
    voxel_status = wp.zeros(1, dtype=wp.uint32, device=device)

    tile_volume = wp.Volume.allocate_by_tiles(
        points_initial,
        voxel_size=1.0,
        bg_value=0.0,
        device=device,
        rebuildable=True,
        max_tiles=1,
        max_lower_nodes=1,
        max_upper_nodes=1,
        status=tile_status,
    )
    voxel_volume = wp.Volume.allocate_by_voxels(
        points_initial,
        voxel_size=1.0,
        device=device,
        rebuildable=True,
        max_active_voxels=1,
        max_leaf_nodes=1,
        max_lower_nodes=1,
        max_upper_nodes=1,
        status=voxel_status,
    )

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        tile_volume.rebuild(tile_points_overflow, status=tile_status)
        voxel_volume.rebuild(voxel_points_overflow, status=voxel_status)

    wp.capture_launch(capture.graph)

    test.assertTrue(int(tile_status.numpy()[0]) & wp.Volume.REBUILD_LEAF_CAPACITY_EXCEEDED)
    test.assertTrue(int(voxel_status.numpy()[0]) & wp.Volume.REBUILD_VOXEL_CAPACITY_EXCEEDED)


_STATUS_SENTINEL = 12345


def _rebuildable_tile_volume(bg_value, device, status=None):
    return wp.Volume.allocate_by_tiles(
        wp.array([[0, 0, 0]], dtype=wp.int32, device=device),
        voxel_size=1.0,
        bg_value=bg_value,
        device=device,
        rebuildable=True,
        max_tiles=2,
        max_lower_nodes=2,
        max_upper_nodes=2,
        status=status,
    )


def _rebuildable_voxel_volume(device, status=None):
    return wp.Volume.allocate_by_voxels(
        wp.array([[0, 0, 0]], dtype=wp.int32, device=device),
        voxel_size=1.0,
        device=device,
        rebuildable=True,
        max_active_voxels=2,
        max_leaf_nodes=2,
        max_lower_nodes=2,
        max_upper_nodes=2,
        status=status,
    )


def _active_tiles(volume, device):
    tiles = wp.full((2, 3), -999, dtype=wp.int32, device=device)
    volume.get_tiles(out=tiles)
    return _sort_rows(_valid_coord_rows(tiles.numpy()))


def _active_voxels(volume, device):
    voxels = wp.full((2, 3), -999, dtype=wp.int32, device=device)
    volume.get_voxels(out=voxels)
    return _sort_rows(_valid_coord_rows(voxels.numpy()))


def test_volume_rebuild_tiles_capture_replay(test, device):
    """Re-run a captured tile rebuild on every replay, against the points as they are at replay time."""
    wp.load_module(device=device)

    for bg_value in (0.0, None):
        with test.subTest(bg_value=bg_value):
            status = wp.full(1, _STATUS_SENTINEL, dtype=wp.uint32, device=device)
            points = wp.zeros((3, 3), dtype=wp.int32, device=device)
            src = wp.array([[0, 0, 0], [8, 0, 0], [8, 0, 0]], dtype=wp.int32, device=device)
            volume = _rebuildable_tile_volume(bg_value, device)

            with wp.ScopedCapture(device=device, force_module_load=False) as capture:
                wp.copy(points, src)
                volume.rebuild(points, status=status)

            # Nothing runs at capture time.
            test.assertEqual(int(status.numpy()[0]), _STATUS_SENTINEL)

            wp.capture_launch(capture.graph)
            test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
            np.testing.assert_array_equal(_active_tiles(volume, device), np.array([[0, 0, 0], [8, 0, 0]]))

            src.assign(np.array([[0, 0, 0], [8, 0, 0], [16, 0, 0]], dtype=np.int32))
            wp.capture_launch(capture.graph)
            test.assertTrue(int(status.numpy()[0]) & wp.Volume.REBUILD_LEAF_CAPACITY_EXCEEDED)

            src.assign(np.array([[0, 16, 0], [0, 16, 0], [0, 16, 0]], dtype=np.int32))
            wp.capture_launch(capture.graph)
            test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
            np.testing.assert_array_equal(_active_tiles(volume, device), np.array([[0, 16, 0]]))


def test_volume_rebuild_voxels_capture_replay(test, device):
    """Re-run a captured voxel rebuild on every replay, against the points as they are at replay time."""
    status = wp.full(1, _STATUS_SENTINEL, dtype=wp.uint32, device=device)
    points = wp.zeros((3, 3), dtype=wp.int32, device=device)
    src = wp.array([[1, 2, 3], [4, 5, 6], [4, 5, 6]], dtype=wp.int32, device=device)
    volume = _rebuildable_voxel_volume(device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        wp.copy(points, src)
        volume.rebuild(points, status=status)

    # Nothing runs at capture time.
    test.assertEqual(int(status.numpy()[0]), _STATUS_SENTINEL)

    wp.capture_launch(capture.graph)
    test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    np.testing.assert_array_equal(_active_voxels(volume, device), np.array([[1, 2, 3], [4, 5, 6]]))

    src.assign(np.array([[1, 2, 3], [4, 5, 6], [7, 7, 7]], dtype=np.int32))
    wp.capture_launch(capture.graph)
    test.assertTrue(int(status.numpy()[0]) & wp.Volume.REBUILD_VOXEL_CAPACITY_EXCEEDED)

    src.assign(np.array([[9, 9, 9], [9, 9, 9], [9, 9, 9]], dtype=np.int32))
    wp.capture_launch(capture.graph)
    test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    np.testing.assert_array_equal(_active_voxels(volume, device), np.array([[9, 9, 9]]))


def test_volume_rebuild_point_mask_capture_replay(test, device):
    """Read a captured rebuild's point mask at replay time."""
    points = wp.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=wp.int32, device=device)
    point_mask = wp.ones(3, dtype=wp.int32, device=device)
    volume = _rebuildable_voxel_volume(device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        volume.rebuild(points, point_mask=point_mask)

    point_mask.assign(np.array([1, 0, 1], dtype=np.int32))
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(_active_voxels(volume, device), np.array([[1, 2, 3], [7, 8, 9]]))

    point_mask.assign(np.array([0, 1, 0], dtype=np.int32))
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(_active_voxels(volume, device), np.array([[4, 5, 6]]))


def test_volume_get_tiles_capture_replay(test, device):
    """Read a volume's tiles at replay time when ``get_tiles()`` is captured after a rebuild."""
    points = wp.zeros((2, 3), dtype=wp.int32, device=device)
    src = wp.array([[0, 0, 0], [8, 0, 0]], dtype=wp.int32, device=device)
    tiles = wp.full((2, 3), -999, dtype=wp.int32, device=device)
    volume = _rebuildable_tile_volume(0.0, device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        tiles.fill_(-999)
        wp.copy(points, src)
        volume.rebuild(points)
        volume.get_tiles(out=tiles)

    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(_sort_rows(_valid_coord_rows(tiles.numpy())), np.array([[0, 0, 0], [8, 0, 0]]))

    src.assign(np.array([[0, 8, 0], [0, 8, 0]], dtype=np.int32))
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(_sort_rows(_valid_coord_rows(tiles.numpy())), np.array([[0, 8, 0]]))


def test_volume_get_voxels_capture_replay(test, device):
    """Read a volume's voxels at replay time when ``get_voxels()`` is captured after a rebuild."""
    points = wp.zeros((2, 3), dtype=wp.int32, device=device)
    src = wp.array([[1, 2, 3], [4, 5, 6]], dtype=wp.int32, device=device)
    voxels = wp.full((2, 3), -999, dtype=wp.int32, device=device)
    volume = _rebuildable_voxel_volume(device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        voxels.fill_(-999)
        wp.copy(points, src)
        volume.rebuild(points)
        volume.get_voxels(out=voxels)

    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(_sort_rows(_valid_coord_rows(voxels.numpy())), np.array([[1, 2, 3], [4, 5, 6]]))

    src.assign(np.array([[9, 9, 9], [9, 9, 9]], dtype=np.int32))
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(_sort_rows(_valid_coord_rows(voxels.numpy())), np.array([[9, 9, 9]]))


def test_volume_rebuild_world_space_capture_replay(test, device):
    """Replay a rebuild from world-space points through the volume's transform, restoring its background value.

    The points and the ``get_tiles()`` output are views at nonzero offsets into larger arrays.
    """
    volume = wp.Volume.allocate_by_tiles(
        wp.array([[50.0, 50.0, 50.0]], dtype=wp.vec3, device=device),
        voxel_size=0.5,
        translation=(4.0, 0.0, 0.0),
        bg_value=3.0,
        device=device,
        rebuildable=True,
        max_tiles=2,
        max_lower_nodes=2,
        max_upper_nodes=2,
    )
    # Index x = (x - 4) / 0.5: 4.25 maps to tile 0 and 12.25 to tile 16. Without the translation, the voxel size,
    # or the world-space flag, 12.25 maps to tile 8 or 24 instead.
    point_storage = wp.array(
        [[50.0, 50.0, 50.0], [4.25, 0.25, 0.25], [12.25, 0.25, 0.25], [50.0, 50.0, 50.0]],
        dtype=wp.vec3,
        device=device,
    )
    points = point_storage[1:3]
    tile_storage = wp.full((4, 3), -999, dtype=wp.int32, device=device)
    tiles = tile_storage[1:3]
    lookup_coords = wp.array([[17, 1, 1], [100, 100, 100]], dtype=wp.vec3, device=device)
    values = wp.zeros(2, dtype=wp.float32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        volume.rebuild(points)
        volume.get_tiles(out=tiles)
        wp.launch(test_volume_readback_f, dim=2, inputs=[volume.id, lookup_coords, values], device=device)

    wp.capture_launch(capture.graph)

    written_tiles = tile_storage.numpy()
    np.testing.assert_array_equal(written_tiles[0], np.array([-999, -999, -999]))
    np.testing.assert_array_equal(written_tiles[3], np.array([-999, -999, -999]))
    np.testing.assert_array_equal(_sort_rows(written_tiles[1:3]), np.array([[0, 0, 0], [16, 0, 0]]))
    # Both an active voxel and an inactive one read the background value the rebuild restores.
    np.testing.assert_array_equal(values.numpy(), np.array([3.0, 3.0], dtype=np.float32))


def test_volume_allocate_tiles_capture_replay(test, device):
    """Build a rebuildable tile volume allocated inside a capture from the points as they are at replay time."""
    wp.load_module(device=device)

    for bg_value in (0.0, None):
        with test.subTest(bg_value=bg_value):
            status = wp.full(1, _STATUS_SENTINEL, dtype=wp.uint32, device=device)
            points = wp.zeros((2, 3), dtype=wp.int32, device=device)
            src = wp.array([[0, 0, 0], [8, 0, 0]], dtype=wp.int32, device=device)

            with wp.ScopedCapture(device=device, force_module_load=False) as capture:
                wp.copy(points, src)
                volume = wp.Volume.allocate_by_tiles(
                    points,
                    voxel_size=1.0,
                    bg_value=bg_value,
                    device=device,
                    rebuildable=True,
                    max_tiles=2,
                    max_lower_nodes=2,
                    max_upper_nodes=2,
                    status=status,
                )

            # Nothing runs at capture time.
            test.assertEqual(int(status.numpy()[0]), _STATUS_SENTINEL)

            wp.capture_launch(capture.graph)
            test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
            np.testing.assert_array_equal(_active_tiles(volume, device), np.array([[0, 0, 0], [8, 0, 0]]))

            src.assign(np.array([[0, 16, 0], [0, 16, 0]], dtype=np.int32))
            wp.capture_launch(capture.graph)
            test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
            np.testing.assert_array_equal(_active_tiles(volume, device), np.array([[0, 16, 0]]))


def test_volume_allocate_tiles_capture_replay_overflow(test, device):
    """Leave a tile volume allocated inside a capture as an eager allocation does when its points overflow capacity."""
    points = wp.array([[3, 3, 3], [40, 40, 40]], dtype=wp.int32, device=device)
    allocate_args = {
        "voxel_size": 1.0,
        "bg_value": 0.0,
        "device": device,
        "rebuildable": True,
        "max_tiles": 1,
        "max_lower_nodes": 1,
        "max_upper_nodes": 1,
    }
    eager_status = wp.zeros(1, dtype=wp.uint32, device=device)
    eager_volume = wp.Volume.allocate_by_tiles(points, status=eager_status, **allocate_args)
    status = wp.zeros(1, dtype=wp.uint32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        volume = wp.Volume.allocate_by_tiles(points, status=status, **allocate_args)

    wp.capture_launch(capture.graph)
    test.assertTrue(int(status.numpy()[0]) & wp.Volume.REBUILD_LEAF_CAPACITY_EXCEEDED)
    test.assertEqual(int(status.numpy()[0]), int(eager_status.numpy()[0]))
    test.assertEqual(volume.get_active_stats(), eager_volume.get_active_stats())
    np.testing.assert_array_equal(_active_tiles(volume, device), _active_tiles(eager_volume, device))


def test_volume_allocate_voxels_capture_replay_overflow(test, device):
    """Leave a voxel volume allocated inside a capture as an eager allocation does when its points overflow capacity."""
    points = wp.array([[3, 3, 3], [40, 40, 40]], dtype=wp.int32, device=device)
    allocate_args = {
        "voxel_size": 1.0,
        "device": device,
        "rebuildable": True,
        "max_active_voxels": 1,
        "max_leaf_nodes": 1,
        "max_lower_nodes": 1,
        "max_upper_nodes": 1,
    }
    eager_status = wp.zeros(1, dtype=wp.uint32, device=device)
    eager_volume = wp.Volume.allocate_by_voxels(points, status=eager_status, **allocate_args)
    status = wp.zeros(1, dtype=wp.uint32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        volume = wp.Volume.allocate_by_voxels(points, status=status, **allocate_args)

    wp.capture_launch(capture.graph)
    test.assertTrue(int(status.numpy()[0]) & wp.Volume.REBUILD_VOXEL_CAPACITY_EXCEEDED)
    test.assertEqual(int(status.numpy()[0]), int(eager_status.numpy()[0]))
    test.assertEqual(volume.get_active_stats(), eager_volume.get_active_stats())
    np.testing.assert_array_equal(_active_voxels(volume, device), _active_voxels(eager_volume, device))


def test_volume_allocate_voxels_capture_replay(test, device):
    """Build a rebuildable voxel volume allocated inside a capture from the points as they are at replay time."""
    status = wp.full(1, _STATUS_SENTINEL, dtype=wp.uint32, device=device)
    points = wp.zeros((2, 3), dtype=wp.int32, device=device)
    src = wp.array([[1, 2, 3], [4, 5, 6]], dtype=wp.int32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        wp.copy(points, src)
        volume = wp.Volume.allocate_by_voxels(
            points,
            voxel_size=1.0,
            device=device,
            rebuildable=True,
            max_active_voxels=2,
            max_leaf_nodes=2,
            max_lower_nodes=2,
            max_upper_nodes=2,
            status=status,
        )

    # Nothing runs at capture time.
    test.assertEqual(int(status.numpy()[0]), _STATUS_SENTINEL)

    wp.capture_launch(capture.graph)
    test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    np.testing.assert_array_equal(_active_voxels(volume, device), np.array([[1, 2, 3], [4, 5, 6]]))

    src.assign(np.array([[9, 9, 9], [9, 9, 9]], dtype=np.int32))
    wp.capture_launch(capture.graph)
    test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    np.testing.assert_array_equal(_active_voxels(volume, device), np.array([[9, 9, 9]]))


devices = get_test_devices()
# CPU graphs record volume rebuilds; CUDA graphs need memory-pool allocation.
replay_capture_devices = get_test_devices_with_graph_capture_allocation()


class TestVolumeWrite(unittest.TestCase):
    def test_volume_rebuild_capture_if_replay(self):
        """Apply a rebuild recorded in a conditional branch only on the replays that take the branch."""
        # CUDA conditional graph bodies can't contain the memory allocations a CUDA rebuild makes.
        device = "cpu"
        points = wp.array([[4, 5, 6]], dtype=wp.int32, device=device)
        condition = wp.zeros(1, dtype=wp.int32, device=device)
        voxels = wp.full((2, 3), -999, dtype=wp.int32, device=device)
        volume = _rebuildable_voxel_volume(device)

        def rebuild():
            volume.rebuild(points)

        wp.load_module(device=device)
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            voxels.fill_(-999)
            wp.capture_if(condition, on_true=rebuild)
            volume.get_voxels(out=voxels)

        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(_sort_rows(_valid_coord_rows(voxels.numpy())), np.array([[0, 0, 0]]))

        condition.fill_(1)
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(_sort_rows(_valid_coord_rows(voxels.numpy())), np.array([[4, 5, 6]]))

    def test_volume_exact_allocate_cpu_capture_raises(self):
        """Reject exact (non-rebuildable) volume allocation during CPU graph capture.

        The build would never re-run on replay, and an exact allocation sizes its storage from the capture-time
        topology.
        """
        device = "cpu"
        points = wp.array([[1, 2, 3]], dtype=wp.int32, device=device)

        with self.assertRaisesRegex(
            NotImplementedError,
            r"wp\.Volume\.allocate_by_tiles\(\) without rebuild capacity cannot be recorded during CPU graph capture",
        ):
            with wp.ScopedCapture(device=device, force_module_load=False):
                wp.Volume.allocate_by_tiles(points, voxel_size=1.0, bg_value=0.0, device=device)

        with self.assertRaisesRegex(
            NotImplementedError,
            r"wp\.Volume\.allocate_by_voxels\(\) without rebuild capacity cannot be recorded during CPU graph capture",
        ):
            with wp.ScopedCapture(device=device, force_module_load=False):
                wp.Volume.allocate_by_voxels(points, voxel_size=1.0, device=device)


add_function_test(TestVolumeWrite, "test_volume_allocation", test_volume_allocation, devices=devices)
add_function_test(TestVolumeWrite, "test_volume_allocate_by_tiles_f", test_volume_allocate_by_tiles_f, devices=devices)
add_function_test(TestVolumeWrite, "test_volume_allocate_by_tiles_v", test_volume_allocate_by_tiles_v, devices=devices)
add_function_test(
    TestVolumeWrite, "test_volume_allocate_by_tiles_index", test_volume_allocate_by_tiles_index, devices=devices
)
add_function_test(
    TestVolumeWrite,
    "test_volume_allocate_by_tiles_additional_types",
    test_volume_allocate_by_tiles_additional_types,
    devices=devices,
)
add_function_test(
    TestVolumeWrite,
    "test_volume_allocation_from_voxels",
    test_volume_allocation_from_voxels,
    devices=devices,
)
add_function_test(TestVolumeWrite, "test_volume_point_mask", test_volume_point_mask, devices=devices)
add_function_test(TestVolumeWrite, "test_volume_voxel_count", test_volume_voxel_count, devices=devices)
add_function_test(
    TestVolumeWrite,
    "test_volume_rebuildable_setup_matches_exact_tiles",
    test_volume_rebuildable_setup_matches_exact_tiles,
    devices=devices,
)
add_function_test(
    TestVolumeWrite,
    "test_volume_rebuild_tiles_mutable_background",
    test_volume_rebuild_tiles_mutable_background,
    devices=devices,
)
add_function_test(
    TestVolumeWrite,
    "test_volume_rebuildable_setup_matches_exact_voxels",
    test_volume_rebuildable_setup_matches_exact_voxels,
    devices=devices,
)
add_function_test(TestVolumeWrite, "test_volume_rebuild_tiles", test_volume_rebuild_tiles, devices=devices)
add_function_test(TestVolumeWrite, "test_volume_rebuild_voxels", test_volume_rebuild_voxels, devices=devices)
add_function_test(
    TestVolumeWrite,
    "test_volume_empty_rebuildable_allocation",
    test_volume_empty_rebuildable_allocation,
    devices=devices,
)
add_function_test(
    TestVolumeWrite,
    "test_volume_rebuild_capacity_status",
    test_volume_rebuild_capacity_status,
    devices=devices,
)
add_function_test(
    TestVolumeWrite, "test_volume_build_voxels_upper_nodes", test_volume_build_voxels_upper_nodes, devices=devices
)
add_function_test(
    TestVolumeWrite, "test_volume_build_tiles_upper_nodes", test_volume_build_tiles_upper_nodes, devices=devices
)
add_function_test(
    TestVolumeWrite, "test_volume_build_voxels_key_edges", test_volume_build_voxels_key_edges, devices=devices
)
add_function_test(
    TestVolumeWrite,
    "test_volume_allocate_capacity_out_of_memory",
    test_volume_allocate_capacity_out_of_memory,
    devices=devices,
)
add_function_test(
    TestVolumeWrite,
    "test_volume_allocate_without_points",
    test_volume_allocate_without_points,
    devices=devices,
)
add_function_test(
    TestVolumeWrite,
    "test_volume_allocate_capture",
    test_volume_allocate_capture,
    devices=replay_capture_devices,
)
add_function_test(
    TestVolumeWrite,
    "test_volume_rebuild_tiles_capture",
    test_volume_rebuild_tiles_capture,
    devices=replay_capture_devices,
)
add_function_test(
    TestVolumeWrite,
    "test_volume_rebuild_tiles_parent_key_capture",
    test_volume_rebuild_tiles_parent_key_capture,
    devices=replay_capture_devices,
)
add_function_test(
    TestVolumeWrite,
    "test_volume_rebuild_voxels_capture",
    test_volume_rebuild_voxels_capture,
    devices=replay_capture_devices,
)
add_function_test(
    TestVolumeWrite,
    "test_volume_rebuild_voxels_point_mask_capture",
    test_volume_rebuild_voxels_point_mask_capture,
    devices=replay_capture_devices,
)
add_function_test(
    TestVolumeWrite,
    "test_volume_rebuild_capacity_status_capture",
    test_volume_rebuild_capacity_status_capture,
    devices=replay_capture_devices,
)
add_function_test(
    TestVolumeWrite,
    "test_volume_rebuild_tiles_capture_replay",
    test_volume_rebuild_tiles_capture_replay,
    devices=replay_capture_devices,
)
add_function_test(
    TestVolumeWrite,
    "test_volume_rebuild_voxels_capture_replay",
    test_volume_rebuild_voxels_capture_replay,
    devices=replay_capture_devices,
)
add_function_test(
    TestVolumeWrite,
    "test_volume_rebuild_point_mask_capture_replay",
    test_volume_rebuild_point_mask_capture_replay,
    devices=replay_capture_devices,
)
add_function_test(
    TestVolumeWrite,
    "test_volume_get_tiles_capture_replay",
    test_volume_get_tiles_capture_replay,
    devices=replay_capture_devices,
)
add_function_test(
    TestVolumeWrite,
    "test_volume_get_voxels_capture_replay",
    test_volume_get_voxels_capture_replay,
    devices=replay_capture_devices,
)
add_function_test(
    TestVolumeWrite,
    "test_volume_rebuild_world_space_capture_replay",
    test_volume_rebuild_world_space_capture_replay,
    devices=replay_capture_devices,
)
add_function_test(
    TestVolumeWrite,
    "test_volume_allocate_tiles_capture_replay",
    test_volume_allocate_tiles_capture_replay,
    devices=replay_capture_devices,
)
add_function_test(
    TestVolumeWrite,
    "test_volume_allocate_tiles_capture_replay_overflow",
    test_volume_allocate_tiles_capture_replay_overflow,
    devices=replay_capture_devices,
)
add_function_test(
    TestVolumeWrite,
    "test_volume_allocate_voxels_capture_replay_overflow",
    test_volume_allocate_voxels_capture_replay_overflow,
    devices=replay_capture_devices,
)
add_function_test(
    TestVolumeWrite,
    "test_volume_allocate_voxels_capture_replay",
    test_volume_allocate_voxels_capture_replay,
    devices=replay_capture_devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
