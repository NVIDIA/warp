# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import itertools
import unittest

import numpy as np

import warp as wp
from warp.tests.unittest_utils import *


@wp.kernel
def bvh_query_aabb(bvh_id: wp.uint64, lower: wp.vec3, upper: wp.vec3, bounds_intersected: wp.array[int]):
    query = wp.bvh_query_aabb(bvh_id, lower, upper)
    bounds_nr = int(0)

    while wp.bvh_query_next(query, bounds_nr):
        bounds_intersected[bounds_nr] = 1


@wp.kernel
def bvh_query_ray(bvh_id: wp.uint64, start: wp.vec3, dir: wp.vec3, bounds_intersected: wp.array[int]):
    query = wp.bvh_query_ray(bvh_id, start, dir)
    bounds_nr = int(0)

    while wp.bvh_query_next(query, bounds_nr):
        bounds_intersected[bounds_nr] = 1


@wp.kernel
def bvh_query_aabb_group(
    bvh_id: wp.uint64,
    lower: wp.vec3,
    upper: wp.vec3,
    group_ids: wp.array[int],
    bounds_intersected: wp.array[int],
):
    tid = wp.tid()
    root = wp.bvh_get_group_root(bvh_id, group_ids[tid])
    query = wp.bvh_query_aabb(bvh_id, lower, upper, root)
    bounds_nr = int(0)

    while wp.bvh_query_next(query, bounds_nr):
        bounds_intersected[bounds_nr] = 1


@wp.kernel
def bvh_query_ray_group(
    bvh_id: wp.uint64,
    start: wp.vec3,
    dir: wp.vec3,
    group_ids: wp.array[int],
    bounds_intersected: wp.array[int],
):
    tid = wp.tid()
    root = wp.bvh_get_group_root(bvh_id, group_ids[tid])
    query = wp.bvh_query_ray(bvh_id, start, dir, root)
    bounds_nr = int(0)

    while wp.bvh_query_next(query, bounds_nr):
        bounds_intersected[bounds_nr] = 1


@wp.kernel
def mesh_query_ray_group(
    mesh_id: wp.uint64,
    start: wp.vec3,
    direction: wp.vec3,
    group_id: int,
    face: wp.array[int],
):
    root = wp.mesh_get_group_root(mesh_id, group_id)
    hit = wp.mesh_query_ray(mesh_id, start, direction, 1.0e6, root)
    if hit.result:
        face[0] = hit.face


@wp.kernel
def get_group_root(bvh_id: wp.uint64, roots: wp.array[int]):
    tid = wp.tid()
    roots[tid] = wp.bvh_get_group_root(bvh_id, tid)


def aabb_overlap(a_lower, a_upper, b_lower, b_upper):
    if (
        a_lower[0] > b_upper[0]
        or a_lower[1] > b_upper[1]
        or a_lower[2] > b_upper[2]
        or a_upper[0] < b_lower[0]
        or a_upper[1] < b_lower[1]
        or a_upper[2] < b_lower[2]
    ):
        return 0
    else:
        return 1


def intersect_ray_aabb(start, rcp_dir, lower, upper):
    l1 = (lower[0] - start[0]) * rcp_dir[0]
    l2 = (upper[0] - start[0]) * rcp_dir[0]
    lmin = min(l1, l2)
    lmax = max(l1, l2)

    l1 = (lower[1] - start[1]) * rcp_dir[1]
    l2 = (upper[1] - start[1]) * rcp_dir[1]
    lmin = max(min(l1, l2), lmin)
    lmax = min(max(l1, l2), lmax)

    l1 = (lower[2] - start[2]) * rcp_dir[2]
    l2 = (upper[2] - start[2]) * rcp_dir[2]
    lmin = max(min(l1, l2), lmin)
    lmax = min(max(l1, l2), lmax)

    if lmax >= 0.0 and lmax >= lmin:
        return 1
    else:
        return 0


def test_bvh(test, type, device):
    rng = np.random.default_rng(123)

    if device.is_cpu:
        constructors = ["sah", "median"]
    else:
        constructors = ["sah", "median", "lbvh"]

    leaf_sizes = [1, 4]

    for leaf_size, constructor in itertools.product(leaf_sizes, constructors):
        num_bounds = 100
        lowers = rng.random(size=(num_bounds, 3)) * 5.0
        uppers = lowers + rng.random(size=(num_bounds, 3)) * 5.0

        device_lowers = wp.array(lowers, dtype=wp.vec3, device=device)
        device_uppers = wp.array(uppers, dtype=wp.vec3, device=device)

        # create simple group assignment to exercise grouped BVH
        num_groups = 5
        groups_np = rng.integers(0, num_groups - 1, size=num_bounds).astype(np.int32)
        device_groups = wp.array(groups_np, dtype=int, device=device)

        bvh = wp.Bvh(device_lowers, device_uppers, groups=device_groups, constructor=constructor, leaf_size=leaf_size)

        bounds_intersected = wp.zeros(shape=(num_bounds), dtype=int, device=device)
        bounds_intersected_group = wp.zeros(shape=(num_bounds), dtype=int, device=device)

        query_lower = wp.vec3(2.0, 2.0, 2.0)
        query_upper = wp.vec3(8.0, 8.0, 8.0)

        query_start = wp.vec3(0.0, 0.0, 0.0)
        query_dir = wp.normalize(wp.vec3(1.0, 1.0, 1.0))

        for test_case in range(3):
            if type == "AABB":
                wp.launch(
                    kernel=bvh_query_aabb,
                    dim=1,
                    inputs=[bvh.id, query_lower, query_upper, bounds_intersected],
                    device=device,
                )
            else:
                wp.launch(
                    kernel=bvh_query_ray,
                    dim=1,
                    inputs=[bvh.id, query_start, query_dir, bounds_intersected],
                    device=device,
                )

            device_intersected = bounds_intersected.numpy()
            for i in range(num_bounds):
                lower = lowers[i]
                upper = uppers[i]
                if type == "AABB":
                    host_intersected = aabb_overlap(lower, upper, query_lower, query_upper)
                else:
                    host_intersected = intersect_ray_aabb(query_start, 1.0 / query_dir, lower, upper)

                test.assertEqual(host_intersected, device_intersected[i])

            # verify grouped queries restrict to the group's subtree
            unique_groups = np.unique(groups_np)
            if type == "AABB":
                wp.launch(
                    kernel=bvh_query_aabb_group,
                    dim=len(unique_groups),
                    inputs=[
                        bvh.id,
                        query_lower,
                        query_upper,
                        wp.array(unique_groups, dtype=int, device=device),
                        bounds_intersected_group,
                    ],
                    device=device,
                )
            else:
                wp.launch(
                    kernel=bvh_query_ray_group,
                    dim=len(unique_groups),
                    inputs=[
                        bvh.id,
                        query_start,
                        query_dir,
                        wp.array(unique_groups, dtype=int, device=device),
                        bounds_intersected_group,
                    ],
                    device=device,
                )

            device_intersected_group = bounds_intersected_group.numpy()
            for i in range(num_bounds):
                lower = lowers[i]
                upper = uppers[i]
                if type == "AABB":
                    host_intersected = aabb_overlap(lower, upper, query_lower, query_upper)
                else:
                    host_intersected = intersect_ray_aabb(query_start, 1.0 / query_dir, lower, upper)
                test.assertEqual(host_intersected, device_intersected_group[i])

            # verify out of range group id returns -1 root and behaves like full-tree query
            out_of_range_gid = int(unique_groups.max() + 100)
            bounds_intersected_group.zero_()
            if type == "AABB":
                wp.launch(
                    kernel=bvh_query_aabb_group,
                    dim=1,
                    inputs=[
                        bvh.id,
                        query_lower,
                        query_upper,
                        wp.array([out_of_range_gid], dtype=int, device=device),
                        bounds_intersected_group,
                    ],
                    device=device,
                )
            else:
                wp.launch(
                    kernel=bvh_query_ray_group,
                    dim=1,
                    inputs=[
                        bvh.id,
                        query_start,
                        query_dir,
                        wp.array([out_of_range_gid], dtype=int, device=device),
                        bounds_intersected_group,
                    ],
                    device=device,
                )
            device_intersected_missing = bounds_intersected_group.numpy()
            test.assertTrue(np.array_equal(device_intersected_missing, device_intersected))

            if test_case == 0 or test_case == 1:
                lowers = rng.random(size=(num_bounds, 3)) * 5.0
                uppers = lowers + rng.random(size=(num_bounds, 3)) * 5.0
                wp.copy(device_lowers, wp.array(lowers, dtype=wp.vec3, device=device))
                wp.copy(device_uppers, wp.array(uppers, dtype=wp.vec3, device=device))
                bounds_intersected.zero_()
                bounds_intersected_group.zero_()

                if test_case == 0:
                    bvh.refit()
                else:
                    if device.is_cpu:
                        bvh.rebuild(constructor)
                    else:
                        bvh.rebuild()


def test_bvh_query_aabb(test, device):
    test_bvh(test, "AABB", device)


def test_bvh_query_ray(test, device):
    test_bvh(test, "ray", device)


@wp.kernel
def mesh_winding_number_signs(mesh_id: wp.uint64, points: wp.array[wp.vec3], signs: wp.array[float]):
    i = wp.tid()
    query = wp.mesh_query_point_sign_winding_number(mesh_id, points[i], 1.0e6)
    signs[i] = query.sign


@wp.kernel
def count_mesh_aabb_hits(mesh_id: wp.uint64, lower: wp.vec3, upper: wp.vec3, hit_counts: wp.array[int]):
    query = wp.mesh_query_aabb(mesh_id, lower, upper)
    face = int(0)

    while wp.mesh_query_aabb_next(query, face):
        wp.atomic_add(hit_counts, face, 1)


# Unit cube with outward-facing triangles; each group holds three of its sides.
CUBE_POINTS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.float32
)
CUBE_FACES = np.array(
    [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [3, 7, 6],
        [3, 6, 2],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ],
    dtype=np.int32,
)
CUBE_GROUPS = np.repeat(np.arange(2, dtype=np.int32), 6)


def grouped_cube_constructors(device):
    return ("sah", "median") if device.is_cpu else ("sah", "median", "lbvh")


def test_grouped_mesh_winding_number_sign(test, device):
    points = wp.array([[0.5, 0.5, 0.5], [2.0, 0.5, 0.5]], dtype=wp.vec3, device=device)

    for constructor in grouped_cube_constructors(device):
        with test.subTest(constructor=constructor):
            mesh = wp.Mesh(
                wp.array(CUBE_POINTS, dtype=wp.vec3, device=device),
                wp.array(CUBE_FACES.ravel(), dtype=int, device=device),
                support_winding_number=True,
                bvh_constructor=constructor,
                bvh_leaf_size=1,
                groups=wp.array(CUBE_GROUPS, dtype=int, device=device),
            )
            signs = wp.zeros(2, dtype=float, device=device)
            wp.launch(mesh_winding_number_signs, dim=2, inputs=[mesh.id, points, signs], device=device)
            signs = signs.numpy()

            test.assertEqual(signs[0], -1.0)
            test.assertEqual(signs[1], 1.0)


def test_grouped_mesh_refit_with_winding_number(test, device):
    offset = np.array([10.0, 0.0, 0.0], dtype=np.float32)

    for constructor in grouped_cube_constructors(device):
        with test.subTest(constructor=constructor):
            mesh = wp.Mesh(
                wp.array(CUBE_POINTS, dtype=wp.vec3, device=device),
                wp.array(CUBE_FACES.ravel(), dtype=int, device=device),
                support_winding_number=True,
                bvh_constructor=constructor,
                bvh_leaf_size=1,
                groups=wp.array(CUBE_GROUPS, dtype=int, device=device),
            )
            mesh.points.assign(CUBE_POINTS + offset)
            mesh.refit()

            hit_counts = wp.zeros(len(CUBE_FACES), dtype=int, device=device)
            wp.launch(
                count_mesh_aabb_hits,
                dim=1,
                inputs=[mesh.id, wp.vec3(offset - 0.25), wp.vec3(offset + 1.25), hit_counts],
                device=device,
            )
            assert_np_equal(hit_counts.numpy(), np.ones(len(CUBE_FACES), dtype=int))

            points = wp.array([offset + 0.5, offset + np.array([2.0, 0.5, 0.5])], dtype=wp.vec3, device=device)
            signs = wp.zeros(2, dtype=float, device=device)
            wp.launch(mesh_winding_number_signs, dim=2, inputs=[mesh.id, points, signs], device=device)
            signs = signs.numpy()

            test.assertEqual(signs[0], -1.0)
            test.assertEqual(signs[1], 1.0)


def test_heterogeneous_group_sizes(test, device):
    rng = np.random.default_rng(123)

    if device.is_cpu:
        constructors = ["sah", "median"]
    else:
        constructors = ["sah", "median", "lbvh"]

    num_bounds = 100
    num_groups = 10
    lowers = rng.random(size=(num_bounds, 3)) * 5.0
    uppers = lowers + rng.random(size=(num_bounds, 3)) * 5.0

    device_lowers = wp.array(lowers, dtype=wp.vec3, device=device)
    device_uppers = wp.array(uppers, dtype=wp.vec3, device=device)

    groups_np = np.repeat(np.arange(num_groups), num_bounds // num_groups).astype(np.int32)
    # Choose one group to have exactly one primitive
    index = rng.integers(0, num_bounds - 1, size=1).item()
    groups_np[index] = 10
    device_groups = wp.array(groups_np, dtype=int, device=device)

    for constructor in constructors:
        bvh = wp.Bvh(device_lowers, device_uppers, groups=device_groups, constructor=constructor)

        # Test that all group roots are positive
        roots = wp.zeros(shape=num_groups + 1, dtype=int, device=device)
        wp.launch(kernel=get_group_root, dim=num_groups + 1, inputs=[bvh.id, roots], device=device)
        roots_host = roots.numpy()
        test.assertTrue(np.all(roots_host >= 0))


def test_sparse_group_root_isolation(test, device):
    if device.is_cpu:
        constructors = ["sah", "median"]
    else:
        constructors = ["sah", "median", "lbvh"]

    leaf_sizes = [1, 4]

    lowers = wp.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [100.0, 0.0, 0.0],
            [102.0, 0.0, 0.0],
        ],
        dtype=wp.vec3,
        device=device,
    )
    uppers = wp.array(
        [
            [1.0, 1.0, 1.0],
            [3.0, 1.0, 1.0],
            [101.0, 1.0, 1.0],
            [103.0, 1.0, 1.0],
        ],
        dtype=wp.vec3,
        device=device,
    )
    points = wp.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [100.0, 0.0, 0.0],
            [101.0, 0.0, 0.0],
            [100.0, 1.0, 0.0],
            [102.0, 0.0, 0.0],
            [103.0, 0.0, 0.0],
            [102.0, 1.0, 0.0],
        ],
        dtype=wp.vec3,
        device=device,
    )
    indices = wp.array(np.arange(12, dtype=np.int32), dtype=int, device=device)

    for sparse_group_id in (2, np.iinfo(np.int32).max):
        groups = wp.array([0, 0, sparse_group_id, sparse_group_id], dtype=int, device=device)

        for leaf_size, constructor in itertools.product(leaf_sizes, constructors):
            bvh = wp.Bvh(lowers, uppers, groups=groups, constructor=constructor, leaf_size=leaf_size)
            mesh = wp.Mesh(
                points,
                indices,
                groups=groups,
                bvh_constructor=constructor,
                bvh_leaf_size=leaf_size,
            )

            for group_id, expected_hits, expected_face in (
                (0, [1, 1, 0, 0], -1),
                (sparse_group_id, [0, 0, 1, 1], 2),
            ):
                hits = wp.zeros(4, dtype=int, device=device)
                wp.launch(
                    bvh_query_aabb_group,
                    dim=1,
                    inputs=[
                        bvh.id,
                        wp.vec3(-10.0, -10.0, -10.0),
                        wp.vec3(200.0, 10.0, 10.0),
                        wp.array([group_id], dtype=int, device=device),
                    ],
                    outputs=[hits],
                    device=device,
                )
                np.testing.assert_array_equal(hits.numpy(), expected_hits)

                face = wp.full(1, -1, dtype=int, device=device)
                wp.launch(
                    mesh_query_ray_group,
                    dim=1,
                    inputs=[
                        mesh.id,
                        wp.vec3(100.2, 0.2, -1.0),
                        wp.vec3(0.0, 0.0, 1.0),
                        group_id,
                    ],
                    outputs=[face],
                    device=device,
                )
                test.assertEqual(int(face.numpy()[0]), expected_face)


def test_mixed_sign_group_root_isolation(test, device):
    """Find each group's root when group ids mix negative and non-negative values."""
    if device.is_cpu:
        constructors = ["sah", "median"]
    else:
        constructors = ["sah", "median", "lbvh"]

    leaf_sizes = [1, 4]

    # eight unit boxes along x, each with one triangle on its bottom face
    num_items = 8
    box_x = 2.0 * np.arange(num_items, dtype=np.float32)
    lowers_np = np.zeros((num_items, 3), dtype=np.float32)
    lowers_np[:, 0] = box_x
    points_np = np.repeat(lowers_np, 3, axis=0)
    points_np[1::3, 0] += 1.0
    points_np[2::3, 1] += 1.0

    lowers = wp.array(lowers_np, dtype=wp.vec3, device=device)
    uppers = wp.array(lowers_np + 1.0, dtype=wp.vec3, device=device)
    points = wp.array(points_np, dtype=wp.vec3, device=device)
    indices = wp.array(np.arange(3 * num_items, dtype=np.int32), dtype=int, device=device)

    int32_info = np.iinfo(np.int32)
    for group_ids in ((-2, -1, 0, 1), (int32_info.min, -1, 0, int32_info.max)):
        # two items per group, not in the order of the groups
        groups_np = np.array(group_ids, dtype=np.int32)[[2, 0, 3, 1, 0, 2, 1, 3]]
        groups = wp.array(groups_np, dtype=int, device=device)

        for leaf_size, constructor in itertools.product(leaf_sizes, constructors):
            bvh = wp.Bvh(lowers, uppers, groups=groups, constructor=constructor, leaf_size=leaf_size)
            mesh = wp.Mesh(
                points,
                indices,
                groups=groups,
                bvh_constructor=constructor,
                bvh_leaf_size=leaf_size,
            )

            # An in-place rebuild sorts the leaves again, on CUDA devices always with the LBVH constructor.
            # It is checked at leaf size 1 only, at which a rebuilt "sah" or "median" tree keeps its group roots.
            for rebuilt in (False, True) if leaf_size == 1 else (False,):
                if rebuilt:
                    bvh.rebuild()

                for group_id in group_ids:
                    with test.subTest(
                        group_ids=group_ids,
                        constructor=constructor,
                        leaf_size=leaf_size,
                        rebuilt=rebuilt,
                        group_id=group_id,
                    ):
                        hits = wp.zeros(num_items, dtype=int, device=device)
                        wp.launch(
                            bvh_query_aabb_group,
                            dim=1,
                            inputs=[
                                bvh.id,
                                wp.vec3(-10.0, -10.0, -10.0),
                                wp.vec3(200.0, 10.0, 10.0),
                                wp.array([group_id], dtype=int, device=device),
                            ],
                            outputs=[hits],
                            device=device,
                        )
                        np.testing.assert_array_equal(hits.numpy(), (groups_np == group_id).astype(int))

            # a ray through a triangle hits it only when the query starts from the root of the triangle's group
            for group_id in group_ids:
                with test.subTest(group_ids=group_ids, constructor=constructor, leaf_size=leaf_size, group_id=group_id):
                    in_group = groups_np == group_id
                    inside = int(np.flatnonzero(in_group)[0])
                    outside = int(np.flatnonzero(~in_group)[0])
                    for target, expected_face in ((inside, inside), (outside, -1)):
                        face = wp.full(1, -1, dtype=int, device=device)
                        wp.launch(
                            mesh_query_ray_group,
                            dim=1,
                            inputs=[
                                mesh.id,
                                wp.vec3(float(box_x[target]) + 0.2, 0.2, -1.0),
                                wp.vec3(0.0, 0.0, 1.0),
                                group_id,
                            ],
                            outputs=[face],
                            device=device,
                        )
                        test.assertEqual(int(face.numpy()[0]), expected_face)


def test_ray_hits_single_bound(test, device):
    """Hit a single-group, single-bound BVH with a ray query from any origin.

    A grouped BVH containing exactly one bound assigned to one group must report that bound as
    intersected for a ray passing through it, whether the ray starts outside the box or inside it.
    """
    num_bounds = 1
    lowers = ((0.5, -1.0, -1.0),) * num_bounds
    uppers = ((1.0, 1.0, 1.0),) * num_bounds

    device_lowers = wp.array(lowers, dtype=wp.vec3f, device=device)
    device_uppers = wp.array(uppers, dtype=wp.vec3f, device=device)

    # single bound with a single group
    groups = wp.array(np.array([0], dtype=np.int32), dtype=int, device=device)

    bvh = wp.Bvh(device_lowers, device_uppers, groups=groups)

    bounds_intersected = wp.zeros(shape=num_bounds, dtype=int, device=device)

    for x in (0.0, 0.75):
        query_start = wp.vec3(x, 0.0, 0.0)
        query_dir = wp.vec3(1.0, 0.0, 0.0)

        wp.launch(
            kernel=bvh_query_ray, dim=1, inputs=[bvh.id, query_start, query_dir, bounds_intersected], device=device
        )

        device_intersected = bounds_intersected.numpy()
        test.assertEqual(device_intersected.sum(), num_bounds)


def get_random_aabbs(
    n,
    center,
    relative_shift,
    relative_size,
    rng,
):
    centers = rng.uniform(-0.5, 0.5, size=n * 3).reshape(n, 3) * relative_shift + center
    diffs = 0.5 * rng.random(n * 3).reshape(n, 3) * relative_size

    lowers = centers - diffs
    uppers = centers + diffs

    return lowers, uppers


@wp.func
def min_vec3(a: wp.vec3, b: wp.vec3):
    return wp.vec3(wp.min(a[0], b[0]), wp.min(a[1], b[1]), wp.min(a[2], b[2]))


@wp.func
def max_vec3(a: wp.vec3, b: wp.vec3):
    return wp.vec3(wp.max(a[0], b[0]), wp.max(a[1], b[1]), wp.max(a[2], b[2]))


@wp.func
def intersect_aabb_aabb(a_lower: wp.vec3, a_upper: wp.vec3, b_lower: wp.vec3, b_upper: wp.vec3):
    if (
        a_lower[0] > b_upper[0]
        or a_lower[1] > b_upper[1]
        or a_lower[2] > b_upper[2]
        or a_upper[0] < b_lower[0]
        or a_upper[1] < b_lower[1]
        or a_upper[2] < b_lower[2]
    ):
        return False
    else:
        return True


@wp.kernel
def compute_num_contact_with_checksums_brutal(
    bvh_lowers: wp.array[wp.vec3],
    bvh_uppers: wp.array[wp.vec3],
    bvh_groups: wp.array[int],
    test_lowers: wp.array[wp.vec3],
    test_uppers: wp.array[wp.vec3],
    test_groups: wp.array[int],
    counts: wp.array[int],
    check_sums: wp.array[int],
):
    tid = wp.tid()

    test_upper = test_uppers[tid]
    test_lower = test_lowers[tid]
    test_group = test_groups[tid]

    check_sum = int(0)
    count = int(0)

    for bvh_box in range(bvh_groups.shape[0]):
        if intersect_aabb_aabb(test_lower, test_upper, bvh_lowers[bvh_box], bvh_uppers[bvh_box]):
            if test_group == bvh_groups[bvh_box]:
                check_sum = check_sum ^ bvh_box
                count = count + 1

    counts[tid] = count
    check_sums[tid] = check_sum


@wp.kernel
def compute_num_contact_with_checksums(
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    groups: wp.array[int],
    bvh_id: wp.uint64,
    counts: wp.array[int],
    check_sums: wp.array[int],
):
    tid = wp.tid()

    upper = uppers[tid]
    lower = lowers[tid]

    group_root = wp.bvh_get_group_root(bvh_id, groups[tid])
    query = wp.bvh_query_aabb(bvh_id, lower, upper, group_root)
    count = int(0)

    check_sum = int(0)
    index = int(0)
    while wp.bvh_query_next(query, index):
        check_sum = check_sum ^ index
        count += 1

    counts[tid] = count
    check_sums[tid] = check_sum


def test_capture_bvh_rebuild_grouped(test, device):
    with wp.ScopedDevice(device):
        rng = np.random.default_rng(123)

        num_item_bounds = 100000
        num_groups = 100
        item_bound_size = 0.01

        relative_shift = 2

        num_test_bounds = 10000
        test_bound_relative_size = 0.05

        center = np.array([0.0, 0.0, 0.0])

        item_lowers_np, item_uppers_np = get_random_aabbs(num_item_bounds, center, relative_shift, item_bound_size, rng)
        item_lowers = wp.array(item_lowers_np, dtype=wp.vec3)
        item_uppers = wp.array(item_uppers_np, dtype=wp.vec3)
        item_groups = wp.array(np.arange(num_item_bounds, dtype=np.int32) % num_groups, dtype=int)
        bvh_1 = wp.Bvh(item_lowers, item_uppers, groups=item_groups)
        item_lowers_2 = wp.zeros_like(item_lowers)
        item_uppers_2 = wp.zeros_like(item_lowers)

        test_lowers_np, test_uppers_np = get_random_aabbs(
            num_test_bounds, center, relative_shift, test_bound_relative_size, rng
        )
        test_lowers = wp.array(test_lowers_np, dtype=wp.vec3)
        test_uppers = wp.array(test_uppers_np, dtype=wp.vec3)
        test_groups = wp.array(np.arange(num_item_bounds, dtype=np.int32) % num_groups, dtype=int)

        item_lowers_2_np, item_uppers_2_np = get_random_aabbs(
            num_item_bounds,
            center,
            relative_shift,
            item_bound_size,
            rng,
        )
        item_lowers_2.assign(item_lowers_2_np)
        item_uppers_2.assign(item_uppers_2_np)

        counts_1 = wp.empty(n=num_test_bounds, dtype=int)
        checksums_1 = wp.empty(n=num_test_bounds, dtype=int)
        counts_2 = wp.empty(n=num_test_bounds, dtype=int)
        checksums_2 = wp.empty(n=num_test_bounds, dtype=int)
        counts_brutal = wp.empty(n=num_test_bounds, dtype=int)
        checksums_brutal = wp.empty(n=num_test_bounds, dtype=int)

        wp.load_module(device=device)
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.copy(item_lowers, item_lowers_2)
            wp.copy(item_uppers, item_uppers_2)
            bvh_1.rebuild()
            wp.launch(
                kernel=compute_num_contact_with_checksums,
                dim=num_test_bounds,
                inputs=[test_lowers, test_uppers, test_groups, bvh_1.id],
                outputs=[counts_1, checksums_1],
            )

        cuda_graph = capture.graph

        for _ in range(10):
            item_lowers_2_np, item_uppers_2_np = get_random_aabbs(
                num_item_bounds,
                center,
                relative_shift,
                item_bound_size,
                rng,
            )
            item_lowers_2.assign(item_lowers_2_np)
            item_uppers_2.assign(item_uppers_2_np)

            wp.capture_launch(cuda_graph)

            bvh_2 = wp.Bvh(item_lowers_2, item_uppers_2, groups=item_groups)
            wp.launch(
                kernel=compute_num_contact_with_checksums,
                dim=num_test_bounds,
                inputs=[test_lowers, test_uppers, test_groups, bvh_2.id],
                outputs=[counts_2, checksums_2],
                device=device,
            )

            assert_array_equal(counts_1, counts_2)
            assert_array_equal(checksums_1, checksums_2)

            wp.launch(
                kernel=compute_num_contact_with_checksums_brutal,
                dim=num_test_bounds,
                inputs=[item_lowers_2, item_uppers_2, item_groups, test_lowers, test_uppers, test_groups],
                outputs=[counts_brutal, checksums_brutal],
                device=device,
            )

            assert_array_equal(counts_1, counts_brutal)
            assert_array_equal(checksums_1, checksums_brutal)


devices = get_test_devices()
cuda_devices_with_mempool = get_cuda_test_devices_with_mempool()


class TestGroupedBvh(unittest.TestCase):
    def test_bvh_codegen_adjoints_with_select(self):
        def kernel_fn(bvh: wp.uint64):
            v = wp.vec3(0.0, 0.0, 0.0)
            bounds_nr = int(0)

            if True:
                query_1 = wp.bvh_query_aabb(bvh, v, v)
                query_2 = wp.bvh_query_ray(bvh, v, v)

                wp.bvh_query_next(query_1, bounds_nr)
                wp.bvh_query_next(query_2, bounds_nr)
            else:
                query_1 = wp.bvh_query_aabb(bvh, v, v)
                query_2 = wp.bvh_query_ray(bvh, v, v)

                wp.bvh_query_next(query_1, bounds_nr)
                wp.bvh_query_next(query_2, bounds_nr)

        wp.Kernel(func=kernel_fn)

    def test_bvh_new_del(self):
        """Delete a grouped BVH that was allocated without initialization."""
        instance = wp.Bvh.__new__(wp.Bvh)
        instance.__del__()


add_function_test(TestGroupedBvh, "test_grouped_bvh_aabb", test_bvh_query_aabb, devices=devices)
add_function_test(TestGroupedBvh, "test_grouped_bvh_ray", test_bvh_query_ray, devices=devices)
add_function_test(TestGroupedBvh, "test_grouped_ray_hits_single_bound", test_ray_hits_single_bound, devices=devices)
add_function_test(TestGroupedBvh, "test_heterogeneous_group_sizes", test_heterogeneous_group_sizes, devices=devices)
add_function_test(TestGroupedBvh, "test_sparse_group_root_isolation", test_sparse_group_root_isolation, devices=devices)
add_function_test(
    TestGroupedBvh, "test_mixed_sign_group_root_isolation", test_mixed_sign_group_root_isolation, devices=devices
)
add_function_test(
    TestGroupedBvh, "test_grouped_mesh_winding_number_sign", test_grouped_mesh_winding_number_sign, devices=devices
)
add_function_test(
    TestGroupedBvh,
    "test_grouped_mesh_refit_with_winding_number",
    test_grouped_mesh_refit_with_winding_number,
    devices=devices,
)

add_function_test(
    TestGroupedBvh,
    "test_grouped_capture_bvh_rebuild",
    test_capture_bvh_rebuild_grouped,
    devices=cuda_devices_with_mempool,
)

if __name__ == "__main__":
    unittest.main(verbosity=2)
