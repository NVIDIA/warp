# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import unittest

import numpy as np

import warp as wp
from warp.tests.unittest_utils import *


class _HostBvhHeader(ctypes.Structure):
    _fields_ = [
        ("node_lowers", ctypes.c_void_p),
        ("node_uppers", ctypes.c_void_p),
        ("node_parents", ctypes.POINTER(ctypes.c_int)),
        ("node_counts", ctypes.c_void_p),
        ("primitive_indices", ctypes.c_void_p),
        ("max_depth", ctypes.c_int),
        ("max_nodes", ctypes.c_int),
        ("num_nodes", ctypes.c_int),
    ]


def _host_bvh_depth(bvh, root=None):
    header = ctypes.cast(bvh.id, ctypes.POINTER(_HostBvhHeader)).contents
    deepest = 0
    for node in range(header.num_nodes):
        depth = 0
        ancestor = node
        while ancestor != root and header.node_parents[ancestor] != -1:
            depth += 1
            ancestor = header.node_parents[ancestor]
        if root is None or ancestor == root:
            deepest = max(deepest, depth)
    return deepest, header.max_depth


class _DeviceBvhHeader(ctypes.Structure):
    # prefix of the native BVH descriptor, through its root pointer (see warp/native/bvh.h)
    _fields_ = [
        ("node_lowers", ctypes.c_void_p),
        ("node_uppers", ctypes.c_void_p),
        ("node_parents", ctypes.c_void_p),
        ("node_counts", ctypes.c_void_p),
        ("primitive_indices", ctypes.c_void_p),
        ("max_depth", ctypes.c_int),
        ("max_nodes", ctypes.c_int),
        ("num_nodes", ctypes.c_int),
        ("num_leaf_nodes", ctypes.c_int),
        ("root", ctypes.c_void_p),
    ]


def _device_bvh_tree_stats(bvh):
    """Return (max depth, max leaf size) of the part of a CUDA BVH that a query from its root can reach."""
    device = bvh.device

    def read(ptr, count, dtype):
        return wp.array(ptr=int(ptr), shape=int(count), dtype=dtype, device=device, copy=False).numpy()

    header = _DeviceBvhHeader.from_buffer_copy(read(bvh.id, ctypes.sizeof(_DeviceBvhHeader), wp.uint8).tobytes())
    root = int(read(header.root, 1, wp.int32)[0])
    lowers = read(header.node_lowers, header.max_nodes * 4, wp.uint32).reshape(-1, 4)[:, 3]
    uppers = read(header.node_uppers, header.max_nodes * 4, wp.uint32).reshape(-1, 4)[:, 3]
    is_leaf = (lowers >> 31).astype(bool)
    left = (lowers & 0x7FFFFFFF).astype(np.int64)
    right = (uppers & 0x7FFFFFFF).astype(np.int64)

    frontier = np.array([root], dtype=np.int64)
    depth = 0
    max_depth = 0
    max_leaf_size = 0
    while frontier.size:
        max_depth = depth
        leaves = frontier[is_leaf[frontier]]
        if leaves.size:
            max_leaf_size = max(max_leaf_size, int((right[leaves] - left[leaves]).max()))
        inner = frontier[~is_leaf[frontier]]
        frontier = np.concatenate([left[inner], right[inner]])
        depth += 1
    return max_depth, max_leaf_size


@wp.kernel
def bvh_query_aabb(bvh_id: wp.uint64, lower: wp.vec3, upper: wp.vec3, bounds_intersected: wp.array[int]):
    query = wp.bvh_query_aabb(bvh_id, lower, upper)
    bounds_nr = int(0)

    while wp.bvh_query_next(query, bounds_nr):
        bounds_intersected[bounds_nr] = 1


@wp.kernel
def bvh_get_group_roots(bvh_id: wp.uint64, group_roots: wp.array[int]):
    group = wp.tid()
    group_roots[group] = wp.bvh_get_group_root(bvh_id, group)


@wp.kernel
def bvh_query_aabb_groups(
    bvh_id: wp.uint64,
    lower: wp.vec3,
    upper: wp.vec3,
    group_roots: wp.array[int],
    bounds_intersected: wp.array2d[int],
):
    group = wp.tid()
    query = wp.bvh_query_aabb(bvh_id, lower, upper, group_roots[group])
    bounds_nr = int(0)

    while wp.bvh_query_next(query, bounds_nr):
        bounds_intersected[group, bounds_nr] += 1


@wp.kernel
def bvh_query_ray(bvh_id: wp.uint64, start: wp.vec3, dir: wp.vec3, bounds_intersected: wp.array[int]):
    query = wp.bvh_query_ray(bvh_id, start, dir)
    bounds_nr = int(0)

    while wp.bvh_query_next(query, bounds_nr):
        bounds_intersected[bounds_nr] = 1


@wp.kernel
def bvh_query_sphere(bvh_id: wp.uint64, center: wp.vec3, radius: float, bounds_intersected: wp.array[int]):
    query = wp.bvh_query_sphere(bvh_id, center, radius)
    bounds_nr = int(0)

    while wp.bvh_query_next(query, bounds_nr):
        bounds_intersected[bounds_nr] = 1


@wp.kernel
def bvh_capsule_query(bvh_id: wp.uint64, p0: wp.vec3, p1: wp.vec3, radius: float, bounds_intersected: wp.array[int]):
    # capsule = ray (p0 -> p1) inflated by radius, bounded to the segment by max_dist = 1.0
    query = wp.bvh_query_capsule(bvh_id, p0, p1 - p0, radius)
    bounds_nr = int(0)

    while wp.bvh_query_next(query, bounds_nr, 1.0):
        bounds_intersected[bounds_nr] = 1


@wp.kernel
def bvh_query_runtime_ray_or_aabb(
    bvh_id: wp.uint64,
    use_ray: bool,
    lower: wp.vec3,
    upper: wp.vec3,
    start: wp.vec3,
    dir: wp.vec3,
    bounds_intersected: wp.array[int],
):
    # The kind is selected by a runtime branch, so the merged query decays to the
    # erased parent BvhQuery and iterates via the kind stored at construction.
    if use_ray:
        query = wp.bvh_query_ray(bvh_id, start, dir)
    else:
        query = wp.bvh_query_aabb(bvh_id, lower, upper)
    bounds_nr = int(0)

    while wp.bvh_query_next(query, bounds_nr):
        bounds_intersected[bounds_nr] = 1


@wp.kernel
def bvh_query_runtime_capsule_or_sphere(
    bvh_id: wp.uint64,
    use_capsule: bool,
    p0: wp.vec3,
    p1: wp.vec3,
    capsule_radius: float,
    center: wp.vec3,
    sphere_radius: float,
    bounds_intersected: wp.array[int],
):
    if use_capsule:
        query = wp.bvh_query_capsule(bvh_id, p0, p1 - p0, capsule_radius)
    else:
        query = wp.bvh_query_sphere(bvh_id, center, sphere_radius)
    bounds_nr = int(0)

    # max_dist = 1.0 bounds the capsule to its segment; sphere queries ignore it
    while wp.bvh_query_next(query, bounds_nr, 1.0):
        bounds_intersected[bounds_nr] = 1


@wp.func
def collect_bvh_hits(query: wp.BvhQuery, bounds_intersected: wp.array[int]):
    # Parameter annotated with the erased parent type: any concrete query kind is
    # accepted, and iteration dispatches on the kind stored at construction.
    bounds_nr = int(0)
    while wp.bvh_query_next(query, bounds_nr):
        bounds_intersected[bounds_nr] = 1


@wp.kernel
def bvh_query_ray_via_erased_func(bvh_id: wp.uint64, start: wp.vec3, dir: wp.vec3, bounds_intersected: wp.array[int]):
    query = wp.bvh_query_ray(bvh_id, start, dir)
    collect_bvh_hits(query, bounds_intersected)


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


def sphere_aabb_overlap(center, radius, lower, upper):
    # squared distance from center to the AABB <= radius^2
    sq = 0.0
    for i in range(3):
        if center[i] < lower[i]:
            sq += (lower[i] - center[i]) ** 2
        elif center[i] > upper[i]:
            sq += (center[i] - upper[i]) ** 2
    return 1 if sq <= radius * radius else 0


def segment_aabb_overlap(p0, p1, radius, lower, upper):
    # segment [p0, p1] vs the AABB inflated by radius (slab test clamped to [0, 1])
    lo = [lower[i] - radius for i in range(3)]
    hi = [upper[i] + radius for i in range(3)]
    d = [p1[i] - p0[i] for i in range(3)]
    tmin, tmax = 0.0, 1.0
    for i in range(3):
        if abs(d[i]) < 1e-8:
            if p0[i] < lo[i] or p0[i] > hi[i]:
                return 0
        else:
            ood = 1.0 / d[i]
            t1 = (lo[i] - p0[i]) * ood
            t2 = (hi[i] - p0[i]) * ood
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return 0
    return 1


@wp.kernel
def count_sphere_hits(bvh_id: wp.uint64, center: wp.vec3, radius: float, hits: wp.array[int]):
    q = wp.bvh_query_sphere(bvh_id, center, radius)
    idx = int(0)
    while wp.bvh_query_next(q, idx):
        wp.atomic_add(hits, 0, 1)


def test_bvh(test, type, device, leaf_size, constructor=None):
    rng = np.random.default_rng(123)

    num_bounds = 100
    lowers = rng.random(size=(num_bounds, 3)) * 5.0
    uppers = lowers + rng.random(size=(num_bounds, 3)) * 5.0

    device_lowers = wp.array(lowers, dtype=wp.vec3, device=device)
    device_uppers = wp.array(uppers, dtype=wp.vec3, device=device)

    bvh = wp.Bvh(device_lowers, device_uppers, constructor=constructor, leaf_size=leaf_size)

    bounds_intersected = wp.zeros(shape=(num_bounds), dtype=int, device=device)

    query_lower = wp.vec3(2.0, 2.0, 2.0)
    query_upper = wp.vec3(8.0, 8.0, 8.0)

    query_start = wp.vec3(0.0, 0.0, 0.0)
    query_dir = wp.normalize(wp.vec3(1.0, 1.0, 1.0))

    query_center = wp.vec3(5.0, 5.0, 5.0)
    query_radius = 3.0

    query_p0 = wp.vec3(0.0, 0.0, 0.0)
    query_p1 = wp.vec3(10.0, 10.0, 10.0)
    capsule_radius = 1.0

    for test_case in range(3):
        if type == "AABB":
            wp.launch(
                bvh_query_aabb,
                dim=1,
                inputs=[bvh.id, query_lower, query_upper, bounds_intersected],
                device=device,
            )
        elif type == "ray":
            wp.launch(bvh_query_ray, dim=1, inputs=[bvh.id, query_start, query_dir, bounds_intersected], device=device)
        elif type == "sphere":
            wp.launch(
                bvh_query_sphere, dim=1, inputs=[bvh.id, query_center, query_radius, bounds_intersected], device=device
            )
        else:  # capsule
            wp.launch(
                bvh_capsule_query,
                dim=1,
                inputs=[bvh.id, query_p0, query_p1, capsule_radius, bounds_intersected],
                device=device,
            )

        device_intersected = bounds_intersected.numpy()

        for i in range(num_bounds):
            lower = lowers[i]
            upper = uppers[i]
            if type == "AABB":
                host_intersected = aabb_overlap(lower, upper, query_lower, query_upper)
            elif type == "ray":
                host_intersected = intersect_ray_aabb(query_start, 1.0 / query_dir, lower, upper)
            elif type == "sphere":
                host_intersected = sphere_aabb_overlap(query_center, query_radius, lower, upper)
            else:  # capsule
                host_intersected = segment_aabb_overlap(query_p0, query_p1, capsule_radius, lower, upper)

            test.assertEqual(host_intersected, device_intersected[i])

        if test_case == 0 or test_case == 1:
            lowers = rng.random(size=(num_bounds, 3)) * 5.0
            uppers = lowers + rng.random(size=(num_bounds, 3)) * 5.0
            wp.copy(device_lowers, wp.array(lowers, dtype=wp.vec3, device=device))
            wp.copy(device_uppers, wp.array(uppers, dtype=wp.vec3, device=device))
            bounds_intersected.zero_()

            if test_case == 0:
                bvh.refit()
            else:
                bvh.rebuild()


def test_bvh_query_aabb(test, device):
    for leaf_size in [1, 2, 4]:
        test_bvh(test, "AABB", device, leaf_size)


def test_bvh_query_ray(test, device):
    for leaf_size in [1, 2, 4]:
        test_bvh(test, "ray", device, leaf_size)


def test_bvh_query_sphere(test, device):
    for leaf_size in [1, 2, 4]:
        test_bvh(test, "sphere", device, leaf_size)

    # Zero-radius sphere should behave like a point query (only bounds that contain the point).
    lowers = wp.array([(0.0, 0.0, 0.0), (2.0, 2.0, 2.0)], dtype=wp.vec3, device=device)
    uppers = wp.array([(1.0, 1.0, 1.0), (3.0, 3.0, 3.0)], dtype=wp.vec3, device=device)
    bvh = wp.Bvh(lowers, uppers)

    hit_count = wp.zeros(1, dtype=int, device=device)

    wp.launch(count_sphere_hits, dim=1, inputs=[bvh.id, wp.vec3(0.5, 0.5, 0.5), 0.0, hit_count], device=device)
    test.assertEqual(hit_count.numpy()[0], 1)


def test_bvh_query_capsule(test, device):
    """Validate conservative broad-phase BVH capsule queries.

    Inflating node AABBs by radius as an axis-aligned box never misses a primitive
    within radius of the segment but may return extra candidates near box corners.
    """
    for leaf_size in [1, 2, 4]:
        test_bvh(test, "capsule", device, leaf_size)


def test_bvh_cubql_constructor(test, device):
    if not wp.is_cubql_available():
        test.skipTest("cuBQL is not available")

    for leaf_size in [1, 2, 4]:
        test_bvh(test, "AABB", device, leaf_size, constructor="cubql")
        test_bvh(test, "ray", device, leaf_size, constructor="cubql")


def _runtime_kind_test_bvh(device):
    rng = np.random.default_rng(123)
    num_bounds = 100
    lowers = rng.random(size=(num_bounds, 3)) * 5.0
    uppers = lowers + rng.random(size=(num_bounds, 3)) * 5.0
    bvh = wp.Bvh(
        wp.array(lowers, dtype=wp.vec3, device=device),
        wp.array(uppers, dtype=wp.vec3, device=device),
    )
    return bvh, num_bounds


def test_bvh_query_runtime_kind(test, device):
    """Match static BVH queries when selecting the query kind at runtime."""
    bvh, num_bounds = _runtime_kind_test_bvh(device)

    query_lower = wp.vec3(2.0, 2.0, 2.0)
    query_upper = wp.vec3(8.0, 8.0, 8.0)
    query_start = wp.vec3(0.0, 0.0, 0.0)
    query_dir = wp.normalize(wp.vec3(1.0, 1.0, 1.0))
    query_p0 = wp.vec3(0.0, 0.0, 0.0)
    query_p1 = wp.vec3(10.0, 10.0, 10.0)
    capsule_radius = 1.0
    query_center = wp.vec3(5.0, 5.0, 5.0)
    sphere_radius = 3.0

    expected = wp.zeros(num_bounds, dtype=int, device=device)
    actual = wp.zeros(num_bounds, dtype=int, device=device)

    mixed_ray_or_aabb = [bvh.id, True, query_lower, query_upper, query_start, query_dir, actual]
    mixed_capsule_or_sphere = [
        bvh.id,
        True,
        query_p0,
        query_p1,
        capsule_radius,
        query_center,
        sphere_radius,
        actual,
    ]

    def check():
        reference = expected.numpy()
        test.assertGreater(reference.sum(), 0)
        np.testing.assert_array_equal(actual.numpy(), reference)
        expected.zero_()
        actual.zero_()

    wp.launch(bvh_query_ray, dim=1, inputs=[bvh.id, query_start, query_dir, expected], device=device)
    wp.launch(bvh_query_runtime_ray_or_aabb, dim=1, inputs=mixed_ray_or_aabb, device=device)
    check()

    mixed_ray_or_aabb[1] = False
    wp.launch(bvh_query_aabb, dim=1, inputs=[bvh.id, query_lower, query_upper, expected], device=device)
    wp.launch(bvh_query_runtime_ray_or_aabb, dim=1, inputs=mixed_ray_or_aabb, device=device)
    check()

    # capsule endpoint semantics (max_dist = 1.0 clamps to the segment) must survive
    # the erased path
    wp.launch(bvh_capsule_query, dim=1, inputs=[bvh.id, query_p0, query_p1, capsule_radius, expected], device=device)
    wp.launch(bvh_query_runtime_capsule_or_sphere, dim=1, inputs=mixed_capsule_or_sphere, device=device)
    check()

    mixed_capsule_or_sphere[1] = False
    wp.launch(bvh_query_sphere, dim=1, inputs=[bvh.id, query_center, sphere_radius, expected], device=device)
    wp.launch(bvh_query_runtime_capsule_or_sphere, dim=1, inputs=mixed_capsule_or_sphere, device=device)
    check()


def test_bvh_query_erased_func_param(test, device):
    """Preserve BVH traversal semantics through an erased function parameter."""
    bvh, num_bounds = _runtime_kind_test_bvh(device)

    query_start = wp.vec3(0.0, 0.0, 0.0)
    query_dir = wp.normalize(wp.vec3(1.0, 1.0, 1.0))

    expected = wp.zeros(num_bounds, dtype=int, device=device)
    actual = wp.zeros(num_bounds, dtype=int, device=device)

    wp.launch(bvh_query_ray, dim=1, inputs=[bvh.id, query_start, query_dir, expected], device=device)
    wp.launch(bvh_query_ray_via_erased_func, dim=1, inputs=[bvh.id, query_start, query_dir, actual], device=device)
    reference = expected.numpy()
    test.assertGreater(reference.sum(), 0)
    np.testing.assert_array_equal(actual.numpy(), reference)


def test_bvh_ray_query_inside_and_outside_bounds(test, device):
    """Verify BVH ray intersections for origins inside and outside the bounds.

    Previously, rays starting outside the bounds would fail to detect intersections.
    """
    # Create a single AABB spanning x=[0.5, 1.0], extending across y and z axes
    lowers = ((0.5, -1.0, -1.0),)
    uppers = ((1.0, 1.0, 1.0),)

    device_lowers = wp.array(lowers, dtype=wp.vec3f, device=device)
    device_uppers = wp.array(uppers, dtype=wp.vec3f, device=device)

    bvh = wp.Bvh(device_lowers, device_uppers)

    bounds_intersected = wp.zeros(shape=1, dtype=int, device=device)

    # Test both ray origins: outside (x=0.0) and inside (x=0.75) the AABB
    for x in (0.0, 0.75):
        query_start = wp.vec3(x, 0.0, 0.0)
        query_dir = wp.vec3(1.0, 0.0, 0.0)  # Ray pointing in +x direction

        wp.launch(bvh_query_ray, dim=1, inputs=[bvh.id, query_start, query_dir, bounds_intersected], device=device)

        device_intersected = bounds_intersected.numpy()
        # Both cases should detect the single intersection
        test.assertEqual(device_intersected.sum(), 1)


def test_bvh_refit_root_leaves(test, device):
    """Refit CUDA BVHs whose root is represented as a leaf.

    Single-node trees store the root leaf without a parent. LBVH can also pack
    the root into a leaf when ``leaf_size`` covers all primitives. The old and
    new AABBs occupy disjoint x-ranges, so the old query should miss after
    refit and the new query should hit the updated bounds.
    """
    old_single_lower = wp.vec3(0.0, 0.0, 0.0)
    old_single_upper = wp.vec3(1.0, 1.0, 1.0)
    new_single_lower = wp.vec3(2.0, 0.0, 0.0)
    new_single_upper = wp.vec3(3.0, 1.0, 1.0)

    cases = [
        (
            f"single_leaf_{constructor}",
            constructor,
            1,
            [old_single_lower],
            [old_single_upper],
            [new_single_lower],
            [new_single_upper],
            old_single_lower,
            old_single_upper,
            new_single_lower,
            new_single_upper,
            1,
        )
        for constructor in ("sah", "median", "lbvh")
    ]
    cases.append(
        (
            "packed_root_lbvh",
            "lbvh",
            2,
            [wp.vec3(0.0, 0.0, 0.0), wp.vec3(2.0, 0.0, 0.0)],
            [wp.vec3(1.0, 1.0, 1.0), wp.vec3(3.0, 1.0, 1.0)],
            [wp.vec3(4.0, 0.0, 0.0), wp.vec3(6.0, 0.0, 0.0)],
            [wp.vec3(5.0, 1.0, 1.0), wp.vec3(7.0, 1.0, 1.0)],
            wp.vec3(0.0, 0.0, 0.0),
            wp.vec3(3.0, 1.0, 1.0),
            wp.vec3(4.0, 0.0, 0.0),
            wp.vec3(7.0, 1.0, 1.0),
            2,
        )
    )

    for (
        name,
        constructor,
        leaf_size,
        old_lowers,
        old_uppers,
        new_lowers,
        new_uppers,
        old_query_lower,
        old_query_upper,
        new_query_lower,
        new_query_upper,
        expected_new_hits,
    ) in cases:
        with test.subTest(name=name):
            lowers = wp.array(old_lowers, dtype=wp.vec3, device=device)
            uppers = wp.array(old_uppers, dtype=wp.vec3, device=device)
            bvh = wp.Bvh(lowers, uppers, constructor=constructor, leaf_size=leaf_size)

            wp.copy(lowers, wp.array(new_lowers, dtype=wp.vec3, device=device))
            wp.copy(uppers, wp.array(new_uppers, dtype=wp.vec3, device=device))
            bvh.refit()

            bounds_intersected = wp.zeros(shape=len(old_lowers), dtype=int, device=device)
            wp.launch(
                bvh_query_aabb,
                dim=1,
                inputs=[bvh.id, old_query_lower, old_query_upper, bounds_intersected],
                device=device,
            )
            test.assertEqual(bounds_intersected.numpy().sum(), 0, f"Expected miss at old bounds ({name})")

            bounds_intersected.zero_()
            wp.launch(
                bvh_query_aabb,
                dim=1,
                inputs=[bvh.id, new_query_lower, new_query_upper, bounds_intersected],
                device=device,
            )
            test.assertEqual(
                bounds_intersected.numpy().sum(), expected_new_hits, f"Expected hits at refit bounds ({name})"
            )


def get_random_aabbs(n, center, relative_shift, relative_size, rng):
    centers = rng.uniform(-0.5, 0.5, size=n * 3).reshape(n, 3) * relative_shift + center
    diffs = 0.5 * rng.random(n * 3).reshape(n, 3) * relative_size

    lowers = centers - diffs
    uppers = centers + diffs

    return lowers, uppers


@wp.kernel
def compute_num_contact_with_checksums(
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    bvh_id: wp.uint64,
    counts: wp.array[int],
    check_sums: wp.array[int],
):
    tid = wp.tid()

    upper = uppers[tid]
    lower = lowers[tid]

    query = wp.bvh_query_aabb(bvh_id, lower, upper)
    count = int(0)

    check_sum = int(0)
    index = int(0)
    while wp.bvh_query_next(query, index):
        check_sum = check_sum ^ index
        count += 1

    counts[tid] = count
    check_sums[tid] = check_sum


@wp.kernel
def bvh_query_aabb_loop_with_break(
    bvh_id: wp.uint64,
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    hits: wp.array2d[int],
):
    for i in range(lowers.shape[0]):
        query = wp.bvh_query_aabb(bvh_id, lowers[i], uppers[i])
        index = int(0)
        while wp.bvh_query_next(query, index):
            # leave even queries unfinished
            if i % 2 == 0:
                break
            hits[i, index] += 1


def test_bvh_query_aabb_loop_with_break(test, device):
    """Check that BVH queries built in a loop find every hit after earlier queries stop early.

    An unfinished query must not leave traversal state behind that affects the queries after it.
    """
    rng = np.random.default_rng(123)
    num_items = 500
    num_queries = 32
    num_threads = 64

    item_lowers, item_uppers = get_random_aabbs(num_items, 0.0, 10.0, 1.0, rng)
    query_lowers, query_uppers = get_random_aabbs(num_queries, 0.0, 10.0, 6.0, rng)
    item_lowers, item_uppers = item_lowers.astype(np.float32), item_uppers.astype(np.float32)
    query_lowers, query_uppers = query_lowers.astype(np.float32), query_uppers.astype(np.float32)

    bvh = wp.Bvh(
        wp.array(item_lowers, dtype=wp.vec3, device=device),
        wp.array(item_uppers, dtype=wp.vec3, device=device),
    )
    hits = wp.zeros((num_queries, num_items), dtype=int, device=device)
    wp.launch(
        bvh_query_aabb_loop_with_break,
        dim=num_threads,
        inputs=[
            bvh.id,
            wp.array(query_lowers, dtype=wp.vec3, device=device),
            wp.array(query_uppers, dtype=wp.vec3, device=device),
            hits,
        ],
        device=device,
    )

    expected = np.all((query_lowers[:, None] <= item_uppers) & (query_uppers[:, None] >= item_lowers), axis=2)
    expected[::2] = False
    np.testing.assert_array_equal(hits.numpy(), expected * num_threads)


def test_capture_bvh_rebuild(test, device):
    with wp.ScopedDevice(device):
        rng = np.random.default_rng(123)

        num_item_bounds = 100000
        item_bound_size = 0.01

        relative_shift = 2

        num_test_bounds = 10000
        test_bound_relative_size = 0.05

        center = np.array([0.0, 0.0, 0.0])

        item_lowers_np, item_uppers_np = get_random_aabbs(num_item_bounds, center, relative_shift, item_bound_size, rng)
        item_lowers = wp.array(item_lowers_np, dtype=wp.vec3)
        item_uppers = wp.array(item_uppers_np, dtype=wp.vec3)
        bvh_1 = wp.Bvh(item_lowers, item_uppers)
        item_lowers_2 = wp.zeros_like(item_lowers)
        item_uppers_2 = wp.zeros_like(item_lowers)

        test_lowers_np, test_uppers_np = get_random_aabbs(
            num_test_bounds, center, relative_shift, test_bound_relative_size, rng
        )
        test_lowers = wp.array(test_lowers_np, dtype=wp.vec3)
        test_uppers = wp.array(test_uppers_np, dtype=wp.vec3)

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

        wp.load_module(device=device)
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.copy(item_lowers, item_lowers_2)
            wp.copy(item_uppers, item_uppers_2)
            bvh_1.rebuild()
            wp.launch(
                compute_num_contact_with_checksums,
                dim=num_test_bounds,
                inputs=[test_lowers, test_uppers, bvh_1.id],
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

            bvh_2 = wp.Bvh(item_lowers_2, item_uppers_2)
            wp.launch(
                compute_num_contact_with_checksums,
                dim=num_test_bounds,
                inputs=[test_lowers, test_uppers, bvh_2.id],
                outputs=[counts_2, checksums_2],
                device=device,
            )

            assert_array_equal(counts_1, counts_2)
            assert_array_equal(checksums_1, checksums_2)


@wp.kernel
def tile_bvh_query_aabb_kernel(
    bvh_id: wp.uint64,
    lower: wp.vec3,
    upper: wp.vec3,
    bounds_intersected: wp.array[int],
):
    query = wp.tile_bvh_query_aabb(bvh_id, lower, upper)

    while wp.tile_query_valid(query):
        result_tile = wp.tile_bvh_query_next(query)
        result_idx = wp.untile(result_tile)

        # Mark bounds as intersected using atomic add (skip -1 which means no result)
        # This ensures we can verify that each bound is only reported once
        if result_idx >= 0:
            wp.atomic_add(bounds_intersected, result_idx, 1)


@wp.kernel
def tile_bvh_query_ray_kernel(
    bvh_id: wp.uint64,
    start: wp.vec3,
    dir: wp.vec3,
    bounds_intersected: wp.array[int],
):
    query = wp.tile_bvh_query_ray(bvh_id, start, dir)

    while wp.tile_query_valid(query):
        result_tile = wp.tile_bvh_query_next(query)
        result_idx = wp.untile(result_tile)

        # Mark bounds as intersected using atomic add (skip -1 which means no result)
        # This ensures we can verify that each bound is only reported once
        if result_idx >= 0:
            wp.atomic_add(bounds_intersected, result_idx, 1)


def test_empty_bvh_queries(test, device):
    bounds = wp.empty(0, dtype=wp.vec3, device=device)
    bvh = wp.Bvh(bounds, bounds)
    hits = wp.zeros(1, dtype=int, device=device)
    inputs = [bvh.id, wp.vec3(-1.0), wp.vec3(1.0), hits]

    wp.launch(bvh_query_aabb, dim=1, inputs=inputs, device=device)
    test.assertEqual(hits.numpy()[0], 0)

    wp.launch_tiled(tile_bvh_query_aabb_kernel, dim=1, inputs=inputs, block_dim=32, device=device)
    test.assertEqual(hits.numpy()[0], 0)


def test_tile_bvh_query(test, device):
    """Test tile-based BVH query and compare with single-threaded version."""
    rng = np.random.default_rng(456)

    num_bounds = 100
    lowers = rng.random(size=(num_bounds, 3)) * 5.0
    uppers = lowers + rng.random(size=(num_bounds, 3)) * 5.0

    device_lowers = wp.array(lowers, dtype=wp.vec3, device=device)
    device_uppers = wp.array(uppers, dtype=wp.vec3, device=device)

    bvh = wp.Bvh(device_lowers, device_uppers)

    query_lower = wp.vec3(2.0, 2.0, 2.0)
    query_upper = wp.vec3(8.0, 8.0, 8.0)

    # Test with single-threaded version (ground truth)
    bounds_intersected_single = wp.zeros(shape=(num_bounds), dtype=int, device=device)
    wp.launch(
        kernel=bvh_query_aabb,
        dim=1,
        inputs=[bvh.id, query_lower, query_upper, bounds_intersected_single],
        device=device,
    )

    # Test with tile-based version
    block_dim = 64
    bounds_intersected_tile = wp.zeros(shape=(num_bounds), dtype=int, device=device)
    wp.launch_tiled(
        kernel=tile_bvh_query_aabb_kernel,
        dim=1,
        inputs=[bvh.id, query_lower, query_upper, bounds_intersected_tile],
        device=device,
        block_dim=block_dim,
    )

    # Compare results
    single_result = bounds_intersected_single.numpy()
    tile_result = bounds_intersected_tile.numpy()

    for i in range(num_bounds):
        test.assertEqual(
            single_result[i],
            tile_result[i],
            f"Mismatch at bound {i}: single={single_result[i]}, tile={tile_result[i]}",
        )

    # Verify against CPU ground truth
    for i in range(num_bounds):
        lower = lowers[i]
        upper = uppers[i]
        if (
            lower[0] < query_upper[0]
            and upper[0] > query_lower[0]
            and lower[1] < query_upper[1]
            and upper[1] > query_lower[1]
            and lower[2] < query_upper[2]
            and upper[2] > query_lower[2]
        ):
            test.assertEqual(tile_result[i], 1, f"Expected bound {i} to be intersected")
        else:
            test.assertEqual(tile_result[i], 0, f"Expected bound {i} to not be intersected")

    # Verify that no bound was reported more than once
    # (all values should be 0 or 1, never > 1)
    for i in range(num_bounds):
        test.assertIn(
            tile_result[i],
            [0, 1],
            f"Bound {i} was reported {tile_result[i]} times, expected 0 or 1. "
            "This indicates the parallel BVH query reported the same bound multiple times.",
        )

    # Also test tile_query_valid-based loop
    bounds_intersected_count = wp.zeros(shape=(num_bounds), dtype=int, device=device)
    wp.launch_tiled(
        kernel=tile_bvh_query_valid_aabb_kernel,
        dim=1,
        inputs=[bvh.id, query_lower, query_upper, bounds_intersected_count],
        device=device,
        block_dim=block_dim,
    )
    count_result = bounds_intersected_count.numpy()
    for i in range(num_bounds):
        test.assertEqual(
            single_result[i],
            count_result[i],
            f"tile_query_valid mismatch at bound {i}: single={single_result[i]}, count={count_result[i]}",
        )


def test_tile_bvh_query_ray(test, device):
    """Test tile-based BVH ray query and compare with single-threaded version."""
    rng = np.random.default_rng(789)

    num_bounds = 100
    lowers = rng.random(size=(num_bounds, 3)) * 5.0
    uppers = lowers + rng.random(size=(num_bounds, 3)) * 5.0

    device_lowers = wp.array(lowers, dtype=wp.vec3, device=device)
    device_uppers = wp.array(uppers, dtype=wp.vec3, device=device)

    bvh = wp.Bvh(device_lowers, device_uppers)

    query_start = wp.vec3(0.0, 0.0, 0.0)
    query_dir = wp.normalize(wp.vec3(1.0, 1.0, 1.0))

    # Test with single-threaded version (ground truth)
    bounds_intersected_single = wp.zeros(shape=(num_bounds), dtype=int, device=device)
    wp.launch(
        kernel=bvh_query_ray,
        dim=1,
        inputs=[bvh.id, query_start, query_dir, bounds_intersected_single],
        device=device,
    )

    # Test with tile-based version
    block_dim = 64
    bounds_intersected_tile = wp.zeros(shape=(num_bounds), dtype=int, device=device)
    wp.launch_tiled(
        kernel=tile_bvh_query_ray_kernel,
        dim=1,
        inputs=[bvh.id, query_start, query_dir, bounds_intersected_tile],
        device=device,
        block_dim=block_dim,
    )

    # Compare results
    single_result = bounds_intersected_single.numpy()
    tile_result = bounds_intersected_tile.numpy()

    for i in range(num_bounds):
        test.assertEqual(
            single_result[i],
            tile_result[i],
            f"Mismatch at bound {i}: single={single_result[i]}, tile={tile_result[i]}",
        )

    # Verify against CPU ground truth
    for i in range(num_bounds):
        lower = lowers[i]
        upper = uppers[i]
        host_intersected = intersect_ray_aabb(query_start, 1.0 / query_dir, lower, upper)
        test.assertEqual(tile_result[i], host_intersected, f"Expected bound {i} intersection to be {host_intersected}")

    # Verify that no bound was reported more than once
    # (all values should be 0 or 1, never > 1)
    for i in range(num_bounds):
        test.assertIn(
            tile_result[i],
            [0, 1],
            f"Bound {i} was reported {tile_result[i]} times, expected 0 or 1. "
            "This indicates the parallel BVH query reported the same bound multiple times.",
        )

    # Also test tile_query_valid-based loop
    bounds_intersected_count = wp.zeros(shape=(num_bounds), dtype=int, device=device)
    wp.launch_tiled(
        kernel=tile_bvh_query_valid_ray_kernel,
        dim=1,
        inputs=[bvh.id, query_start, query_dir, bounds_intersected_count],
        device=device,
        block_dim=block_dim,
    )
    count_result = bounds_intersected_count.numpy()
    for i in range(num_bounds):
        test.assertEqual(
            single_result[i],
            count_result[i],
            f"tile_query_valid mismatch at bound {i}: single={single_result[i]}, count={count_result[i]}",
        )


# Compatibility tests for the deprecated bvh_query_*_tiled() aliases.
@wp.kernel
def bvh_query_aabb_tiled_kernel(
    bvh_id: wp.uint64,
    lower: wp.vec3,
    upper: wp.vec3,
    bounds_intersected: wp.array[int],
):
    query = wp.bvh_query_aabb_tiled(bvh_id, lower, upper)

    while wp.tile_query_valid(query):
        result_tile = wp.bvh_query_next_tiled(query)
        result_idx = wp.untile(result_tile)

        # Mark bounds as intersected using atomic add (skip -1 which means no result)
        if result_idx >= 0:
            wp.atomic_add(bounds_intersected, result_idx, 1)


@wp.kernel
def bvh_query_ray_tiled_kernel(
    bvh_id: wp.uint64,
    start: wp.vec3,
    dir: wp.vec3,
    bounds_intersected: wp.array[int],
):
    query = wp.bvh_query_ray_tiled(bvh_id, start, dir)

    while wp.tile_query_valid(query):
        result_tile = wp.bvh_query_next_tiled(query)
        result_idx = wp.untile(result_tile)

        # Mark bounds as intersected using atomic add (skip -1 which means no result)
        if result_idx >= 0:
            wp.atomic_add(bounds_intersected, result_idx, 1)


def test_bvh_query_aabb_tiled(test, device):
    """Test the deprecated bvh_query_aabb_tiled() alias."""
    rng = np.random.default_rng(456)

    num_bounds = 100
    lowers = rng.random(size=(num_bounds, 3)) * 5.0
    uppers = lowers + rng.random(size=(num_bounds, 3)) * 5.0

    device_lowers = wp.array(lowers, dtype=wp.vec3, device=device)
    device_uppers = wp.array(uppers, dtype=wp.vec3, device=device)

    bvh = wp.Bvh(device_lowers, device_uppers)

    query_lower = wp.vec3(2.0, 2.0, 2.0)
    query_upper = wp.vec3(8.0, 8.0, 8.0)

    # Test with single-threaded version (ground truth)
    bounds_intersected_single = wp.zeros(shape=(num_bounds), dtype=int, device=device)
    wp.launch(
        kernel=bvh_query_aabb,
        dim=1,
        inputs=[bvh.id, query_lower, query_upper, bounds_intersected_single],
        device=device,
    )

    # Test with new tiled API
    block_dim = 64
    bounds_intersected_tiled = wp.zeros(shape=(num_bounds), dtype=int, device=device)
    wp.launch_tiled(
        kernel=bvh_query_aabb_tiled_kernel,
        dim=1,
        inputs=[bvh.id, query_lower, query_upper, bounds_intersected_tiled],
        device=device,
        block_dim=block_dim,
    )

    # Compare results
    single_result = bounds_intersected_single.numpy()
    tiled_result = bounds_intersected_tiled.numpy()

    for i in range(num_bounds):
        test.assertEqual(
            single_result[i],
            tiled_result[i],
            f"Mismatch at bound {i}: single={single_result[i]}, tiled={tiled_result[i]}",
        )

    # Verify against CPU ground truth
    for i in range(num_bounds):
        lower = lowers[i]
        upper = uppers[i]
        if (
            lower[0] < query_upper[0]
            and upper[0] > query_lower[0]
            and lower[1] < query_upper[1]
            and upper[1] > query_lower[1]
            and lower[2] < query_upper[2]
            and upper[2] > query_lower[2]
        ):
            test.assertEqual(tiled_result[i], 1, f"Expected bound {i} to be intersected")
        else:
            test.assertEqual(tiled_result[i], 0, f"Expected bound {i} to not be intersected")

    # Verify that no bound was reported more than once
    for i in range(num_bounds):
        test.assertIn(
            tiled_result[i],
            [0, 1],
            f"Bound {i} was reported {tiled_result[i]} times, expected 0 or 1. "
            "This indicates the parallel BVH query reported the same bound multiple times.",
        )


def test_bvh_query_ray_tiled(test, device):
    """Test the deprecated bvh_query_ray_tiled() alias."""
    rng = np.random.default_rng(789)

    num_bounds = 100
    lowers = rng.random(size=(num_bounds, 3)) * 5.0
    uppers = lowers + rng.random(size=(num_bounds, 3)) * 5.0

    device_lowers = wp.array(lowers, dtype=wp.vec3, device=device)
    device_uppers = wp.array(uppers, dtype=wp.vec3, device=device)

    bvh = wp.Bvh(device_lowers, device_uppers)

    query_start = wp.vec3(0.0, 0.0, 0.0)
    query_dir = wp.normalize(wp.vec3(1.0, 1.0, 1.0))

    # Test with single-threaded version (ground truth)
    bounds_intersected_single = wp.zeros(shape=(num_bounds), dtype=int, device=device)
    wp.launch(
        kernel=bvh_query_ray,
        dim=1,
        inputs=[bvh.id, query_start, query_dir, bounds_intersected_single],
        device=device,
    )

    # Test with new tiled API
    block_dim = 64
    bounds_intersected_tiled = wp.zeros(shape=(num_bounds), dtype=int, device=device)
    wp.launch_tiled(
        kernel=bvh_query_ray_tiled_kernel,
        dim=1,
        inputs=[bvh.id, query_start, query_dir, bounds_intersected_tiled],
        device=device,
        block_dim=block_dim,
    )

    # Compare results
    single_result = bounds_intersected_single.numpy()
    tiled_result = bounds_intersected_tiled.numpy()

    for i in range(num_bounds):
        test.assertEqual(
            single_result[i],
            tiled_result[i],
            f"Mismatch at bound {i}: single={single_result[i]}, tiled={tiled_result[i]}",
        )

    # Verify against CPU ground truth
    for i in range(num_bounds):
        lower = lowers[i]
        upper = uppers[i]
        host_intersected = intersect_ray_aabb(query_start, 1.0 / query_dir, lower, upper)
        test.assertEqual(tiled_result[i], host_intersected, f"Expected bound {i} intersection to be {host_intersected}")

    # Verify that no bound was reported more than once
    for i in range(num_bounds):
        test.assertIn(
            tiled_result[i],
            [0, 1],
            f"Bound {i} was reported {tiled_result[i]} times, expected 0 or 1. "
            "This indicates the parallel BVH query reported the same bound multiple times.",
        )


@wp.kernel
def tile_bvh_query_valid_aabb_kernel(
    bvh_id: wp.uint64,
    lower: wp.vec3,
    upper: wp.vec3,
    bounds_intersected: wp.array[int],
):
    query = wp.tile_bvh_query_aabb(bvh_id, lower, upper)

    while wp.tile_query_valid(query):
        result_tile = wp.tile_bvh_query_next(query)
        result_idx = wp.untile(result_tile)

        if result_idx >= 0:
            wp.atomic_add(bounds_intersected, result_idx, 1)


@wp.kernel
def tile_bvh_query_valid_ray_kernel(
    bvh_id: wp.uint64,
    start: wp.vec3,
    dir: wp.vec3,
    bounds_intersected: wp.array[int],
):
    query = wp.tile_bvh_query_ray(bvh_id, start, dir)

    while wp.tile_query_valid(query):
        result_tile = wp.tile_bvh_query_next(query)
        result_idx = wp.untile(result_tile)

        if result_idx >= 0:
            wp.atomic_add(bounds_intersected, result_idx, 1)


@wp.kernel
def tile_bvh_query_aabb_batch_kernel(
    bvh_id: wp.uint64,
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    counts: wp.array[int],
    checksums: wp.array[wp.int64],
):
    q = wp.tid()
    query = wp.tile_bvh_query_aabb(bvh_id, lowers[q], uppers[q])

    while wp.tile_query_valid(query):
        result_idx = wp.untile(wp.tile_bvh_query_next(query))
        if result_idx >= 0:
            wp.atomic_add(counts, q, 1)
            wp.atomic_add(checksums, q, wp.int64(result_idx))


@wp.kernel
def bvh_query_aabb_batch_kernel(
    bvh_id: wp.uint64,
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    counts: wp.array[int],
    checksums: wp.array[wp.int64],
):
    q = wp.tid()
    query = wp.bvh_query_aabb(bvh_id, lowers[q], uppers[q])

    index = int(0)
    while wp.bvh_query_next(query, index):
        counts[q] += 1
        checksums[q] += wp.int64(index)


def test_tile_bvh_query_aabb_dense(test, device):
    """Query boxes overlapping many items must not overflow the tile traversal stack."""
    # Triangle bounds of a UV sphere with 59,168 triangles
    rings = 172
    theta = np.linspace(0.0, np.pi, rings + 1)
    phi = np.linspace(0.0, 2.0 * np.pi, rings, endpoint=False)
    t, p = np.meshgrid(theta, phi, indexing="ij")
    points = np.stack((np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)), axis=-1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(rings), np.arange(rings), indexing="ij")
    a = i * rings + j
    b = i * rings + (j + 1) % rings
    indices = np.concatenate((np.stack((a, a + rings, b), axis=-1), np.stack((b, a + rings, b + rings), axis=-1)))
    triangles = points[indices.reshape(-1, 3)]
    item_lowers = wp.array(triangles.min(axis=1), dtype=wp.vec3, device=device)
    item_uppers = wp.array(triangles.max(axis=1), dtype=wp.vec3, device=device)

    rng = np.random.default_rng(42)
    num_queries = 4096
    centers = rng.uniform(-2.5, 2.5, size=(num_queries, 3))
    half_extents = rng.uniform(0.4, 2.5, size=(num_queries, 3))
    lowers = wp.array(centers - half_extents, dtype=wp.vec3, device=device)
    uppers = wp.array(centers + half_extents, dtype=wp.vec3, device=device)

    constructors = ["sah", "median", "lbvh"]
    if wp.is_cubql_available():
        constructors.append("cubql")

    for constructor in constructors:
        bvh = wp.Bvh(item_lowers, item_uppers, constructor=constructor)

        expected_counts = wp.zeros(num_queries, dtype=int, device=device)
        expected_checksums = wp.zeros(num_queries, dtype=wp.int64, device=device)
        wp.launch(
            bvh_query_aabb_batch_kernel,
            dim=num_queries,
            inputs=[bvh.id, lowers, uppers, expected_counts, expected_checksums],
            device=device,
        )

        # Also cover a block size that is not a power of two
        for block_dim in (256, 96):
            counts = wp.zeros(num_queries, dtype=int, device=device)
            checksums = wp.zeros(num_queries, dtype=wp.int64, device=device)
            wp.launch_tiled(
                tile_bvh_query_aabb_batch_kernel,
                dim=num_queries,
                inputs=[bvh.id, lowers, uppers, counts, checksums],
                device=device,
                block_dim=block_dim,
            )
            msg = f"constructor={constructor}, block_dim={block_dim}"
            np.testing.assert_array_equal(counts.numpy(), expected_counts.numpy(), err_msg=msg)
            np.testing.assert_array_equal(checksums.numpy(), expected_checksums.numpy(), err_msg=msg)


def test_tile_bvh_query_ray_dense(test, device):
    """A ray hitting every item must not overflow the tile traversal stack."""
    # 65,536 boxes along the x-axis, all crossed by one ray
    num_items = 65536
    rng = np.random.default_rng(42)
    x = np.sort(rng.uniform(0.0, num_items, size=num_items))
    lowers = np.stack((x, rng.uniform(-1.0, -0.1, num_items), rng.uniform(-1.0, -0.1, num_items)), axis=1)
    uppers = np.stack((x + 0.5, rng.uniform(0.1, 1.0, num_items), rng.uniform(0.1, 1.0, num_items)), axis=1)
    item_lowers = wp.array(lowers, dtype=wp.vec3, device=device)
    item_uppers = wp.array(uppers, dtype=wp.vec3, device=device)
    start = wp.vec3(-1.0, 0.0, 0.0)
    direction = wp.vec3(1.0, 0.0, 0.0)

    constructors = ["sah", "median", "lbvh"]
    if wp.is_cubql_available():
        constructors.append("cubql")

    for constructor in constructors:
        bvh = wp.Bvh(item_lowers, item_uppers, constructor=constructor)

        expected = wp.zeros(num_items, dtype=int, device=device)
        wp.launch(bvh_query_ray, dim=1, inputs=[bvh.id, start, direction, expected], device=device)
        expected = expected.numpy()
        test.assertEqual(expected.sum(), num_items)

        # Also cover a block size that is not a power of two
        for block_dim in (256, 96):
            bounds_intersected = wp.zeros(num_items, dtype=int, device=device)
            wp.launch_tiled(
                tile_bvh_query_ray_kernel,
                dim=1,
                inputs=[bvh.id, start, direction, bounds_intersected],
                device=device,
                block_dim=block_dim,
            )
            np.testing.assert_array_equal(
                bounds_intersected.numpy(), expected, err_msg=f"constructor={constructor}, block_dim={block_dim}"
            )


def test_bvh_construction_cpu_capture_raises(test, device):
    """Reject building a BVH during CPU graph capture, where the build would never re-run on replay."""
    lowers = wp.array([(0.0, 0.0, 0.0)], dtype=wp.vec3, device=device)
    uppers = wp.array([(1.0, 1.0, 1.0)], dtype=wp.vec3, device=device)

    with test.assertRaisesRegex(NotImplementedError, r"wp\.Bvh\(\) cannot be recorded during CPU graph capture"):
        with wp.ScopedCapture(device=device, force_module_load=False):
            wp.Bvh(lowers, uppers)

    # The capture ended cleanly, so eager construction works again.
    bvh = wp.Bvh(lowers, uppers)
    test.assertNotEqual(bvh.id, 0)


def test_lbvh_equal_keys_balanced(test, device):
    """Split primitives that share one Morton code into a balanced subtree, not a chain."""
    for count in (33, 4096):
        lowers = wp.zeros(count, dtype=wp.vec3, device=device)
        uppers = wp.array(np.ones((count, 3), dtype=np.float32), dtype=wp.vec3, device=device)
        bvh = wp.Bvh(lowers, uppers, constructor="lbvh", leaf_size=1)
        depth, max_leaf = _device_bvh_tree_stats(bvh)
        # a balanced split of a run of equal keys needs about log2(count) levels, a chain count - 1
        test.assertLessEqual(depth, int(np.ceil(np.log2(count))) + 2)
        # no leaf was forced by the depth limit, so every leaf holds leaf_size items
        test.assertEqual(max_leaf, 1)

        bounds_intersected = wp.zeros(count, dtype=int, device=device)
        wp.launch(
            bvh_query_aabb,
            dim=1,
            inputs=[bvh.id, wp.vec3(-1.0, -1.0, -1.0), wp.vec3(2.0, 2.0, 2.0), bounds_intersected],
            device=device,
        )
        test.assertEqual(int(bounds_intersected.numpy().sum()), count)


def test_lbvh_mixed_scale_leaves(test, device):
    """Keep the small primitives of a scene that mixes very different scales out of depth-limited leaves."""
    rng = np.random.default_rng(7)
    num_small = 20000
    # 20k boxes of 10 micrometers inside a 1 mm cube, and two 24 m boxes around them (like a mesh in a wind tunnel):
    # a cell of the Morton grid over the 24 m is far larger than the cube, so the small boxes can share one code
    small_lowers = rng.random((num_small, 3)).astype(np.float32) * 1.0e-3
    small_uppers = small_lowers + np.float32(1.0e-5)
    big_lowers = np.array([[-12.0, -4.5, -2.0], [-12.0, -4.5, 1.9]], dtype=np.float32)
    big_uppers = np.array([[12.0, 4.5, -1.9], [12.0, 4.5, 2.0]], dtype=np.float32)
    lowers_np = np.vstack([small_lowers, big_lowers])
    uppers_np = np.vstack([small_uppers, big_uppers])
    lowers = wp.array(lowers_np, dtype=wp.vec3, device=device)
    uppers = wp.array(uppers_np, dtype=wp.vec3, device=device)

    bvh = wp.Bvh(lowers, uppers, constructor="lbvh", leaf_size=1)
    depth, max_leaf = _device_bvh_tree_stats(bvh)
    test.assertLess(depth, 32)
    # a chain of boxes that share one code would end at the depth limit in one packed leaf of thousands of items
    test.assertEqual(max_leaf, 1)

    # queries agree with a brute-force check
    query_lower = np.array([0.25e-3, 0.25e-3, 0.25e-3], dtype=np.float32)
    query_upper = np.array([0.5e-3, 0.5e-3, 0.5e-3], dtype=np.float32)
    bounds_intersected = wp.zeros(len(lowers_np), dtype=int, device=device)
    wp.launch(
        bvh_query_aabb,
        dim=1,
        inputs=[bvh.id, wp.vec3(*query_lower), wp.vec3(*query_upper), bounds_intersected],
        device=device,
    )
    expected = np.array(
        [aabb_overlap(lowers_np[i], uppers_np[i], query_lower, query_upper) for i in range(len(lowers_np))]
    )
    assert_np_equal(bounds_intersected.numpy().astype(bool), expected)


devices = get_test_devices()
cuda_devices = get_cuda_test_devices()
cuda_devices_with_mempool = get_cuda_test_devices_with_mempool()


class TestBvh(unittest.TestCase):
    def test_sah_depth_fits_query_stack(self):
        """Verify SAH traversal depth from global and group roots fits the query stack."""
        # Skewed bounds make SAH repeatedly split off a small outer group.
        count = 300
        x = np.exp(np.linspace(-70.0, 0.0, count)).astype(np.float32)
        lowers = np.zeros((count, 3), dtype=np.float32)
        uppers = np.ones((count, 3), dtype=np.float32)
        lowers[:, 0] = x
        uppers[:, 0] = x * np.float32(1.001)

        ungrouped_depth = None
        for num_groups in (0, 1, 4, 16):
            with self.subTest(num_groups=num_groups):
                if num_groups:
                    extra_count = num_groups - 1
                    mesh_lowers = np.vstack((lowers, np.tile([-1.0, 0.0, 0.0], (extra_count, 1)))).astype(np.float32)
                    mesh_uppers = np.vstack((uppers, np.tile([-0.5, 1.0, 1.0], (extra_count, 1)))).astype(np.float32)
                    group_ids = np.concatenate(
                        (np.zeros(count, dtype=np.int32), np.arange(1, num_groups, dtype=np.int32))
                    )
                    groups = wp.array(group_ids, dtype=int, device="cpu")
                else:
                    mesh_lowers = lowers
                    mesh_uppers = uppers
                    groups = None

                bvh = wp.Bvh(
                    wp.array(mesh_lowers, dtype=wp.vec3, device="cpu"),
                    wp.array(mesh_uppers, dtype=wp.vec3, device="cpu"),
                    groups=groups,
                    constructor="sah",
                    leaf_size=1,
                )
                depth, recorded_depth = _host_bvh_depth(bvh)

                if num_groups:
                    roots = wp.full(num_groups, -1, dtype=int, device="cpu")
                    wp.launch(bvh_get_group_roots, dim=num_groups, inputs=[bvh.id, roots], device="cpu")
                    for group, root in enumerate(roots.numpy()):
                        self.assertGreaterEqual(root, 0)
                        group_depth, _ = _host_bvh_depth(bvh, root)
                        self.assertLessEqual(group_depth, 31)
                        if group == 0:
                            # Additional groups must not reduce this subtree's depth budget.
                            self.assertEqual(group_depth, ungrouped_depth)
                    self.assertEqual(recorded_depth, ungrouped_depth)
                    if num_groups > 1:
                        self.assertGreater(depth, ungrouped_depth)
                    hits = wp.zeros((num_groups, len(mesh_lowers)), dtype=int, device="cpu")
                    wp.launch(
                        bvh_query_aabb_groups,
                        dim=num_groups,
                        inputs=[bvh.id, wp.vec3(-2.0, -1.0, -1.0), wp.vec3(2.0, 2.0, 2.0), roots, hits],
                        device="cpu",
                    )
                    expected_hits = (np.arange(num_groups)[:, None] == group_ids[None, :]).astype(np.int32)
                    np.testing.assert_array_equal(hits.numpy(), expected_hits)
                else:
                    ungrouped_depth = depth
                    self.assertEqual(depth, 31)
                    self.assertEqual(recorded_depth, depth)
                    hits = wp.zeros(len(mesh_lowers), dtype=int, device="cpu")
                    wp.launch(
                        bvh_query_aabb,
                        dim=1,
                        inputs=[bvh.id, wp.vec3(-2.0, -1.0, -1.0), wp.vec3(2.0, 2.0, 2.0), hits],
                        device="cpu",
                    )
                    np.testing.assert_array_equal(hits.numpy(), np.ones(len(mesh_lowers), dtype=np.int32))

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
        """Delete a BVH that was allocated without initialization."""
        instance = wp.Bvh.__new__(wp.Bvh)
        instance.__del__()

    def test_bvh_cubql_groups_error(self):
        lowers = wp.array([wp.vec3(0.0, 0.0, 0.0)], dtype=wp.vec3, device="cpu")
        uppers = wp.array([wp.vec3(1.0, 1.0, 1.0)], dtype=wp.vec3, device="cpu")
        groups = wp.array([0], dtype=int, device="cpu")

        with self.assertRaisesRegex(RuntimeError, "Grouped BVHs"):
            wp.Bvh(lowers, uppers, constructor="cubql", groups=groups)


add_function_test(TestBvh, "test_bvh_aabb", test_bvh_query_aabb, devices=devices)
add_function_test(
    TestBvh,
    "test_bvh_construction_cpu_capture_raises",
    test_bvh_construction_cpu_capture_raises,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(TestBvh, "test_bvh_ray", test_bvh_query_ray, devices=devices)
add_function_test(TestBvh, "test_bvh_sphere", test_bvh_query_sphere, devices=devices)
add_function_test(TestBvh, "test_bvh_capsule", test_bvh_query_capsule, devices=devices)
add_function_test(TestBvh, "test_bvh_cubql_constructor", test_bvh_cubql_constructor, devices=devices)
add_function_test(TestBvh, "test_bvh_query_aabb_loop_with_break", test_bvh_query_aabb_loop_with_break, devices=devices)
add_function_test(TestBvh, "test_bvh_query_runtime_kind", test_bvh_query_runtime_kind, devices=devices)
add_function_test(TestBvh, "test_bvh_query_erased_func_param", test_bvh_query_erased_func_param, devices=devices)
add_function_test(
    TestBvh,
    "test_bvh_ray_query_inside_and_outside_bounds",
    test_bvh_ray_query_inside_and_outside_bounds,
    devices=devices,
)
add_function_test(TestBvh, "test_bvh_refit_root_leaves", test_bvh_refit_root_leaves, devices=cuda_devices)
add_function_test(TestBvh, "test_empty_bvh_queries", test_empty_bvh_queries, devices=devices)
add_function_test(TestBvh, "test_lbvh_equal_keys_balanced", test_lbvh_equal_keys_balanced, devices=cuda_devices)
add_function_test(TestBvh, "test_lbvh_mixed_scale_leaves", test_lbvh_mixed_scale_leaves, devices=cuda_devices)
add_function_test(TestBvh, "test_tile_bvh_query_aabb", test_tile_bvh_query, devices=devices)
add_function_test(TestBvh, "test_tile_bvh_query_ray", test_tile_bvh_query_ray, devices=devices)
add_function_test(TestBvh, "test_tile_bvh_query_aabb_dense", test_tile_bvh_query_aabb_dense, devices=cuda_devices)
add_function_test(TestBvh, "test_tile_bvh_query_ray_dense", test_tile_bvh_query_ray_dense, devices=cuda_devices)

# Compatibility tests for the deprecated bvh_query_*_tiled() aliases.
add_function_test(TestBvh, "test_bvh_query_aabb_tiled", test_bvh_query_aabb_tiled, devices=devices)
add_function_test(TestBvh, "test_bvh_query_ray_tiled", test_bvh_query_ray_tiled, devices=devices)

for name, func in (
    ("test_tile_bvh_query_aabb", test_tile_bvh_query),
    ("test_tile_bvh_query_ray", test_tile_bvh_query_ray),
    ("test_bvh_query_aabb_tiled", test_bvh_query_aabb_tiled),
    ("test_bvh_query_ray_tiled", test_bvh_query_ray_tiled),
):
    add_function_test(
        TestBvh,
        f"{name}_cpu_blocks",
        func,
        devices=["cpu"] if wp.is_cpu_available() else [],
        enable_cpu_blocks=True,
    )

add_function_test(TestBvh, "test_capture_bvh_rebuild", test_capture_bvh_rebuild, devices=cuda_devices_with_mempool)

if __name__ == "__main__":
    unittest.main(verbosity=2)
