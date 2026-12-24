# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import contextlib
import ctypes
import gc
import itertools
import sys
import unittest
import weakref
from contextlib import contextmanager
from unittest import mock

import numpy as np

import warp as wp
from warp.tests.geometry.test_mesh_query_point import sample_mesh_query_sign_normal
from warp.tests.unittest_utils import *
from warp.tests.unittest_utils import _limited_native_pool, _require_limited_native_pool

# fmt: off

POINT_POSITIONS = (
    ( 0.5, -0.5,  0.5),
    (-0.5, -0.5,  0.5),
    ( 0.5,  0.5,  0.5),
    (-0.5,  0.5,  0.5),
    (-0.5, -0.5, -0.5),
    ( 0.5, -0.5, -0.5),
    (-0.5,  0.5, -0.5),
    ( 0.5,  0.5, -0.5),
)

# Right-hand winding order. This corresponds to USD's (and others).
RIGHT_HANDED_FACE_VERTEX_INDICES = (
    0, 3, 1,
    0, 2, 3,
    4, 7, 5,
    4, 6, 7,
    6, 2, 7,
    6, 3, 2,
    5, 1, 4,
    5, 0, 1,
    5, 2, 0,
    5, 7, 2,
    1, 6, 4,
    1, 3, 6,
)


# Left-hand winding order. This corresponds to Houdini's (and others).
LEFT_HANDED_FACE_VERTEX_INDICES = (
    0, 1, 3,
    0, 3, 2,
    4, 5, 7,
    4, 7, 6,
    6, 7, 2,
    6, 2, 3,
    5, 4, 1,
    5, 1, 0,
    5, 0, 2,
    5, 2, 7,
    1, 4, 6,
    1, 6, 3,
)

# fmt: on

POINT_COUNT = 8
VERTEX_COUNT = 36
FACE_COUNT = 12


@wp.kernel(enable_backward=False)
def read_points_kernel(
    mesh_id: wp.uint64,
    out_points: wp.array[wp.vec3],
):
    tid = wp.tid()
    mesh = wp.mesh_get(mesh_id)
    out_points[tid] = mesh.points[tid]


@wp.kernel(enable_backward=False)
def read_indices_kernel(
    mesh_id: wp.uint64,
    out_indices: wp.array[int],
):
    tid = wp.tid()
    mesh = wp.mesh_get(mesh_id)
    out_indices[tid * 3 + 0] = mesh.indices[tid * 3 + 0]
    out_indices[tid * 3 + 1] = mesh.indices[tid * 3 + 1]
    out_indices[tid * 3 + 2] = mesh.indices[tid * 3 + 2]


def test_mesh_zero_triangles(test, device):
    """Construct a mesh that has no triangles."""
    points = wp.array(POINT_POSITIONS, dtype=wp.vec3, device=device)
    mesh = wp.Mesh(points, wp.empty(0, dtype=int, device=device))
    # An invalid access by a device kernel is reported at the next synchronization.
    wp.synchronize_device(device)
    test.assertEqual(mesh.indices.shape[0], 0)


def test_mesh_read_properties(test, device):
    if device.is_cpu:
        constructors = ["sah", "median"]
    else:
        constructors = ["sah", "median", "lbvh"]

    for constructor in constructors:
        points = wp.array(POINT_POSITIONS, dtype=wp.vec3, device=device)
        indices = wp.array(RIGHT_HANDED_FACE_VERTEX_INDICES, dtype=int, device=device)
        mesh = wp.Mesh(points=points, indices=indices, bvh_constructor=constructor)

        assert mesh.points.size == POINT_COUNT
        assert mesh.indices.size == VERTEX_COUNT
        assert int(mesh.indices.size / 3) == FACE_COUNT

        out_points = wp.empty(POINT_COUNT, dtype=wp.vec3, device=device)
        wp.launch(read_points_kernel, dim=POINT_COUNT, inputs=[mesh.id], outputs=[out_points], device=device)
        assert_np_equal(out_points.numpy(), np.array(POINT_POSITIONS))

        out_indices = wp.empty(VERTEX_COUNT, dtype=int, device=device)
        wp.launch(read_indices_kernel, dim=FACE_COUNT, inputs=[mesh.id], outputs=[out_indices], device=device)
        assert_np_equal(out_indices.numpy(), np.array(RIGHT_HANDED_FACE_VERTEX_INDICES))


@wp.kernel(enable_backward=False)
def query_point_kernel(
    mesh_id: wp.uint64,
    expected_sign: float,
):
    point = wp.vec3(0.1, 0.2, 0.3)
    expected_pos = wp.vec3(0.1, 0.2, 0.5)

    sign = float(0.0)
    face = int(0)
    bary_u = float(0.0)
    bary_v = float(0.0)

    wp.mesh_query_point(mesh_id, point, 1e6, sign, face, bary_u, bary_v)
    pos = wp.mesh_eval_position(mesh_id, face, bary_u, bary_v)

    wp.expect_eq(wp.sign(sign), expected_sign)
    wp.expect_eq(face, 1)
    wp.expect_near(wp.length(pos - expected_pos), 0.0)


def test_mesh_query_point(test, device):
    if device.is_cpu:
        constructors = ["sah", "median"]
    else:
        constructors = ["sah", "median", "lbvh"]

    for constructor in constructors:
        points = wp.array(POINT_POSITIONS, dtype=wp.vec3, device=device)

        indices = wp.array(RIGHT_HANDED_FACE_VERTEX_INDICES, dtype=int, device=device)
        mesh = wp.Mesh(points=points, indices=indices, bvh_constructor=constructor)
        expected_sign = -1.0
        wp.launch(query_point_kernel, dim=1, inputs=[mesh.id, expected_sign], device=device)

        indices = wp.array(LEFT_HANDED_FACE_VERTEX_INDICES, dtype=int, device=device)
        mesh = wp.Mesh(points=points, indices=indices)
        expected_sign = 1.0
        wp.launch(query_point_kernel, dim=1, inputs=[mesh.id, expected_sign], device=device)


@wp.kernel(enable_backward=False)
def query_ray_kernel(
    mesh_id: wp.uint64,
    expected_sign: float,
):
    start = wp.vec3(0.1, 0.2, 0.3)
    dir = wp.normalize(wp.vec3(-1.2, 2.3, -3.4))
    expected_t = 0.557828
    expected_pos = wp.vec3(-0.0565217, 0.5, -0.143478)

    t = float(0.0)
    bary_u = float(0.0)
    bary_v = float(0.0)
    sign = float(0.0)
    normal = wp.vec3(0.0, 0.0, 0.0)
    face = int(0)

    wp.mesh_query_ray(
        mesh_id,
        start,
        dir,
        1e6,
        t,
        bary_u,
        bary_v,
        sign,
        normal,
        face,
    )
    pos = wp.mesh_eval_position(mesh_id, face, bary_u, bary_v)

    wp.expect_near(t, expected_t)
    wp.expect_near(t, wp.length(pos - start), 1e-6)
    wp.expect_eq(wp.sign(sign), expected_sign)
    wp.expect_eq(face, 4)
    wp.expect_near(wp.length(pos - expected_pos), 0.0, 1e-6)


@wp.kernel(enable_backward=False)
def query_ray_group_kernel(
    mesh_id: wp.uint64,
):
    start = wp.vec3(0.1, 0.2, 0.3)
    dir = wp.normalize(wp.vec3(-1.2, 2.3, -3.4))
    expected_t = 0.557828

    t = float(0.0)
    bary_u = float(0.0)
    bary_v = float(0.0)
    sign = float(0.0)
    normal = wp.vec3(0.0, 0.0, 0.0)
    face = int(0)
    root = -1

    hit = wp.mesh_query_ray(
        mesh_id,
        start,
        dir,
        1e6,
        t,
        bary_u,
        bary_v,
        sign,
        normal,
        face,
        root,
    )

    wp.expect_eq(hit, True)
    wp.expect_near(t, expected_t)


def test_mesh_query_ray(test, device):
    if device.is_cpu:
        constructors = ["sah", "median"]
    else:
        constructors = ["sah", "median", "lbvh"]

    if wp.is_cubql_available():
        constructors.append("cubql")

    leaf_sizes = [1, 2, 4]

    for leaf_size, constructor in itertools.product(leaf_sizes, constructors):
        points = wp.array(POINT_POSITIONS, dtype=wp.vec3, device=device)

        indices = wp.array(RIGHT_HANDED_FACE_VERTEX_INDICES, dtype=int, device=device)
        mesh = wp.Mesh(points=points, indices=indices, bvh_constructor=constructor, bvh_leaf_size=leaf_size)
        expected_sign = -1.0
        wp.launch(
            query_ray_kernel,
            dim=1,
            inputs=[
                mesh.id,
                expected_sign,
            ],
            device=device,
        )

        indices = wp.array(LEFT_HANDED_FACE_VERTEX_INDICES, dtype=int, device=device)
        mesh = wp.Mesh(points=points, indices=indices)
        expected_sign = 1.0
        wp.launch(
            query_ray_kernel,
            dim=1,
            inputs=[
                mesh.id,
                expected_sign,
            ],
            device=device,
        )


def test_grouped_mesh_query_ray(test, device):
    if device.is_cpu:
        constructors = ["sah", "median"]
    else:
        constructors = ["sah", "median", "lbvh"]

    leaf_sizes = [1, 2, 4]

    points = wp.array(POINT_POSITIONS, dtype=wp.vec3, device=device)
    indices = wp.array(RIGHT_HANDED_FACE_VERTEX_INDICES, dtype=int, device=device)
    same_group = wp.zeros(FACE_COUNT, dtype=int, device=device)
    different_group = np.ones(FACE_COUNT)
    different_group[: FACE_COUNT // 2] = 0
    different_group = wp.array(different_group, dtype=int, device=device)

    # Test that group construction maintains the same behavior as non-grouped construction
    for leaf_size, constructor in itertools.product(leaf_sizes, constructors):
        mesh = wp.Mesh(points=points, indices=indices, bvh_constructor=constructor, bvh_leaf_size=leaf_size)
        wp.launch(query_ray_group_kernel, dim=1, inputs=[mesh.id], device=device)

        mesh = wp.Mesh(
            points=points, indices=indices, groups=same_group, bvh_constructor=constructor, bvh_leaf_size=leaf_size
        )
        wp.launch(query_ray_group_kernel, dim=1, inputs=[mesh.id], device=device)

        mesh = wp.Mesh(
            points=points, indices=indices, groups=different_group, bvh_constructor=constructor, bvh_leaf_size=leaf_size
        )
        wp.launch(query_ray_group_kernel, dim=1, inputs=[mesh.id], device=device)

        wp.synchronize_device(device)


@wp.kernel(enable_backward=False)
def query_ray_hit_kernel(
    mesh_id: wp.uint64,
    origin: wp.vec3,
    direction: wp.vec3,
    hit_result: wp.array[wp.int32],
):
    t = float(0.0)
    bary_u = float(0.0)
    bary_v = float(0.0)
    sign = float(0.0)
    normal = wp.vec3(0.0, 0.0, 0.0)
    face = int(0)

    hit = wp.mesh_query_ray(mesh_id, origin, direction, 1e6, t, bary_u, bary_v, sign, normal, face)
    if hit:
        hit_result[0] = 1
    else:
        hit_result[0] = 0


def test_mesh_indices_read_only(test, device):
    """Reject assigning a different index array to a mesh."""
    points = wp.array(POINT_POSITIONS, dtype=wp.vec3, device=device)
    indices = wp.array(RIGHT_HANDED_FACE_VERTEX_INDICES, dtype=int, device=device)
    mesh = wp.Mesh(points, indices)
    replacement = wp.array(LEFT_HANDED_FACE_VERTEX_INDICES, dtype=int, device=device)
    with test.assertRaisesRegex(AttributeError, "read-only"):
        mesh.indices = replacement
    test.assertIs(mesh.indices, indices)
    # The mesh keeps the array that its queries read alive.
    reference = weakref.ref(indices)
    del indices
    gc.collect()
    test.assertIs(mesh.indices, reference())


@wp.kernel(enable_backward=False)
def query_distance_kernel(mesh_id: wp.uint64, point: wp.vec3, max_dist: float, distance: wp.array[float]):
    query = wp.mesh_query_point_no_sign(mesh_id, point, max_dist)
    distance[0] = -1.0
    if query.result:
        distance[0] = wp.length(point - wp.mesh_eval_position(mesh_id, query.face, query.u, query.v))


def test_mesh_indices_edit_in_place(test, device):
    """Find a triangle moved by an in-place index edit once the mesh is refit."""
    # Two triangles ten units apart share one vertex array, and the mesh starts as the first.
    points = wp.array(
        [(0, 0, 0), (1, 0, 0), (0, 1, 0), (10, 0, 0), (11, 0, 0), (10, 1, 0)], dtype=wp.vec3, device=device
    )
    mesh = wp.Mesh(points, wp.array([0, 1, 2], dtype=int, device=device))
    mesh.indices.assign([3, 4, 5])
    mesh.refit()
    distance = wp.zeros(1, dtype=float, device=device)
    for point, expected in ((wp.vec3(10.25, 0.25, 0.5), 0.5), (wp.vec3(0.25, 0.25, 0.5), -1.0)):
        wp.launch(query_distance_kernel, 1, inputs=[mesh.id, point, 1.0, distance], device=device)
        test.assertAlmostEqual(float(distance.numpy()[0]), expected, places=5)


def test_mesh_refit(test, device):
    if device.is_cpu:
        constructors = ["sah", "median"]
    else:
        constructors = ["sah", "median", "lbvh"]

    if wp.is_cubql_available():
        constructors.append("cubql")

    # Ray aimed at the origin — hits the unit cube centered there
    origin = wp.vec3(0.0, 5.0, 0.0)
    direction = wp.vec3(0.0, -1.0, 0.0)
    offset = wp.vec3(10.0, 0.0, 0.0)

    for constructor in constructors:
        points_np = np.array(POINT_POSITIONS, dtype=np.float32)
        points = wp.array(points_np, dtype=wp.vec3, device=device)
        indices = wp.array(RIGHT_HANDED_FACE_VERTEX_INDICES, dtype=int, device=device)
        mesh = wp.Mesh(points=points, indices=indices, bvh_constructor=constructor)

        hit_result = wp.zeros(1, dtype=wp.int32, device=device)

        # Ray should hit the original mesh at the origin
        wp.launch(query_ray_hit_kernel, dim=1, inputs=[mesh.id, origin, direction, hit_result], device=device)
        test.assertEqual(hit_result.numpy()[0], 1, f"Expected hit at origin ({constructor})")

        # Move the mesh, refit, and shoot at the new location
        moved_origin = wp.vec3(origin.x + offset.x, origin.y + offset.y, origin.z + offset.z)
        points_np += np.array([offset.x, offset.y, offset.z], dtype=np.float32)
        wp.copy(points, wp.array(points_np, dtype=wp.vec3, device=device))
        mesh.refit()

        # Ray at the new location should hit
        wp.launch(query_ray_hit_kernel, dim=1, inputs=[mesh.id, moved_origin, direction, hit_result], device=device)
        test.assertEqual(hit_result.numpy()[0], 1, f"Expected hit at moved location after refit ({constructor})")

        # Ray at the old location should miss
        wp.launch(query_ray_hit_kernel, dim=1, inputs=[mesh.id, origin, direction, hit_result], device=device)
        test.assertEqual(hit_result.numpy()[0], 0, f"Expected miss at origin after move ({constructor})")


def test_mesh_refit_graph(test, device):
    if device.is_cpu:
        constructors = ["sah", "median"]
    else:
        constructors = ["sah", "median", "lbvh"]

    for constructor in constructors:
        points = wp.array(POINT_POSITIONS, dtype=wp.vec3, device=device)

        indices = wp.array(RIGHT_HANDED_FACE_VERTEX_INDICES, dtype=int, device=device)
        mesh = wp.Mesh(points=points, indices=indices, bvh_constructor=constructor)

        wp.capture_begin(device, force_module_load=False)
        try:
            mesh.refit()
        finally:
            graph = wp.capture_end(device)

        # replay
        num_iters = 10
        for _ in range(num_iters):
            wp.capture_launch(graph)

        wp.synchronize_device(device)


@wp.kernel(enable_backward=False)
def count_aabb_hits_kernel(
    mesh_id: wp.uint64,
    lower: wp.vec3,
    upper: wp.vec3,
    hits: wp.array[wp.int32],
    slot: int,
):
    query = wp.mesh_query_aabb(mesh_id, lower, upper)
    face = int(0)
    while wp.mesh_query_aabb_next(query, face):
        wp.atomic_add(hits, slot, 1)


@wp.kernel(enable_backward=False)
def eval_velocity_kernel(
    mesh_id: wp.uint64,
    out: wp.array[wp.vec3],
    slot: int,
):
    out[slot] = wp.mesh_eval_velocity(mesh_id, 0, 0.25, 0.25)


def _triangle_at(x):
    """Return the points of a unit right triangle in the z=0 plane, offset by ``x`` along the x axis."""
    return np.array([[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.0]], dtype=np.float32)


def _launch_count_aabb_hits(mesh, x, hits, slot, device):
    """Count the triangles overlapping a box around the triangle placed by ``_triangle_at(x)``."""
    wp.launch(
        count_aabb_hits_kernel,
        dim=1,
        inputs=[mesh.id, wp.vec3(x - 0.5, -0.5, -0.5), wp.vec3(x + 1.5, 1.5, 0.5), hits, slot],
        device=device,
    )


def test_mesh_refit_capture_replay(test, device, conditional=False):
    """Verify that ordinary and conditional graph replays refit against the current points."""
    if conditional and not wp.is_conditional_graph_supported():
        test.skipTest("Conditional graph nodes not supported")
    condition = wp.ones(1, dtype=wp.int32, device=device) if conditional else None

    if device.is_cpu:
        constructors = ["sah", "median"]
    else:
        constructors = ["sah", "median", "lbvh"]

    wp.load_module(device=device)

    for constructor in constructors:
        for support_winding_number in (False, True):
            with test.subTest(constructor=constructor, support_winding_number=support_winding_number):
                points = wp.array(_triangle_at(0.0), dtype=wp.vec3, device=device)
                src = wp.array(_triangle_at(10.0), dtype=wp.vec3, device=device)
                indices = wp.array([0, 1, 2], dtype=wp.int32, device=device)
                hits = wp.zeros(2, dtype=wp.int32, device=device)
                mesh = wp.Mesh(
                    points=points,
                    indices=indices,
                    support_winding_number=support_winding_number,
                    bvh_constructor=constructor,
                )

                with wp.ScopedCapture(device=device, force_module_load=False) as capture:
                    hits.zero_()
                    wp.copy(points, src)
                    if conditional:
                        wp.capture_if(condition, on_true=mesh.refit)
                    else:
                        mesh.refit()
                    _launch_count_aabb_hits(mesh, 0.0, hits, 0, device)
                    _launch_count_aabb_hits(mesh, 10.0, hits, 1, device)

                wp.capture_launch(capture.graph)
                np.testing.assert_array_equal(hits.numpy(), np.array([0, 1], dtype=np.int32))

                src.assign(_triangle_at(0.0))
                wp.capture_launch(capture.graph)
                np.testing.assert_array_equal(hits.numpy(), np.array([1, 0], dtype=np.int32))


def test_mesh_points_setter_capture_replay(test, device):
    """Apply a captured points assignment on every replay, in capture order."""
    points = wp.array(_triangle_at(0.0), dtype=wp.vec3, device=device)
    new_points = wp.array(_triangle_at(-50.0), dtype=wp.vec3, device=device)
    src = wp.array(_triangle_at(10.0), dtype=wp.vec3, device=device)
    indices = wp.array([0, 1, 2], dtype=wp.int32, device=device)
    hits = wp.zeros(3, dtype=wp.int32, device=device)
    read_points = wp.zeros(3, dtype=wp.vec3, device=device)
    mesh = wp.Mesh(points=points, indices=indices)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        hits.zero_()
        _launch_count_aabb_hits(mesh, 0.0, hits, 0, device)
        wp.copy(new_points, src)
        mesh.points = new_points
        _launch_count_aabb_hits(mesh, 10.0, hits, 1, device)
        _launch_count_aabb_hits(mesh, 20.0, hits, 2, device)

    test.assertIs(mesh.points, new_points)

    # Nothing runs before the first replay: the mesh still reads its original points.
    wp.launch(read_points_kernel, dim=3, inputs=[mesh.id, read_points], device=device)
    np.testing.assert_array_equal(read_points.numpy(), _triangle_at(0.0))

    # The query recorded before the assignment sees the original points; the one after sees the copied ones.
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(hits.numpy(), np.array([1, 1, 0], dtype=np.int32))
    wp.launch(read_points_kernel, dim=3, inputs=[mesh.id, read_points], device=device)
    np.testing.assert_array_equal(read_points.numpy(), _triangle_at(10.0))

    # The second replay refits against the replay-time contents of the new points.
    src.assign(_triangle_at(20.0))
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(hits.numpy(), np.array([0, 0, 1], dtype=np.int32))


def test_mesh_velocities_setter_capture_replay(test, device):
    """Apply a captured velocities assignment on every replay, in capture order."""
    points = wp.array(_triangle_at(0.0), dtype=wp.vec3, device=device)
    indices = wp.array([0, 1, 2], dtype=wp.int32, device=device)
    velocities = wp.full(3, wp.vec3(1.0, 0.0, 0.0), dtype=wp.vec3, device=device)
    new_velocities = wp.full(3, wp.vec3(0.0, 2.0, 0.0), dtype=wp.vec3, device=device)
    src = wp.full(3, wp.vec3(0.0, 0.0, 3.0), dtype=wp.vec3, device=device)
    out = wp.zeros(2, dtype=wp.vec3, device=device)
    mesh = wp.Mesh(points=points, indices=indices, velocities=velocities)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        wp.launch(eval_velocity_kernel, dim=1, inputs=[mesh.id, out, 0], device=device)
        wp.copy(new_velocities, src)
        mesh.velocities = new_velocities
        wp.launch(eval_velocity_kernel, dim=1, inputs=[mesh.id, out, 1], device=device)

    test.assertIs(mesh.velocities, new_velocities)

    # Nothing runs before the first replay: the mesh still reads its original velocities.
    wp.launch(eval_velocity_kernel, dim=1, inputs=[mesh.id, out, 0], device=device)
    np.testing.assert_array_equal(out.numpy()[0], np.array([1.0, 0.0, 0.0], dtype=np.float32))

    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(out.numpy()[0], np.array([1.0, 0.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(out.numpy()[1], np.array([0.0, 0.0, 3.0], dtype=np.float32))


def test_mesh_points_setter_capture_if_replay(test, device):
    """Apply a points assignment recorded in a conditional branch only on the replays that take the branch.

    The assigned points are a view at a nonzero offset into a larger array, which the replay must resolve.
    """
    points = wp.array(_triangle_at(0.0), dtype=wp.vec3, device=device)
    storage = wp.array(np.concatenate((_triangle_at(-50.0), _triangle_at(10.0))), dtype=wp.vec3, device=device)
    new_points = storage[3:]
    indices = wp.array([0, 1, 2], dtype=wp.int32, device=device)
    condition = wp.zeros(1, dtype=wp.int32, device=device)
    hits = wp.zeros(1, dtype=wp.int32, device=device)
    read_points = wp.zeros(3, dtype=wp.vec3, device=device)
    mesh = wp.Mesh(points=points, indices=indices)

    def assign_points():
        mesh.points = new_points

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        hits.zero_()
        wp.capture_if(condition, on_true=assign_points)
        wp.launch(read_points_kernel, dim=3, inputs=[mesh.id, read_points], device=device)
        _launch_count_aabb_hits(mesh, 10.0, hits, 0, device)

    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(read_points.numpy(), _triangle_at(0.0))
    np.testing.assert_array_equal(hits.numpy(), np.array([0], dtype=np.int32))

    condition.fill_(1)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(read_points.numpy(), _triangle_at(10.0))
    np.testing.assert_array_equal(hits.numpy(), np.array([1], dtype=np.int32))


@wp.kernel
def write_points_kernel(mesh_id: wp.uint64, values: wp.array[wp.vec3]):
    tid = wp.tid()
    mesh = wp.mesh_get(mesh_id)
    mesh.points[tid] = values[tid]


@wp.kernel
def write_velocities_kernel(mesh_id: wp.uint64, values: wp.array[wp.vec3]):
    tid = wp.tid()
    mesh = wp.mesh_get(mesh_id)
    mesh.velocities[tid] = values[tid]


def test_mesh_points_setter_capture_keeps_retain_grad(test, device):
    """Replay a captured points assignment with the assigned array's ``retain_grad`` flag.

    The backward pass of a kernel that writes the mesh points clears their gradient unless the flag is set.
    """
    indices = wp.array([0, 1, 2], dtype=wp.int32, device=device)
    kept_mesh = wp.Mesh(points=wp.array(_triangle_at(0.0), dtype=wp.vec3, device=device), indices=indices)
    cleared_mesh = wp.Mesh(points=wp.array(_triangle_at(0.0), dtype=wp.vec3, device=device), indices=indices)
    kept_points = wp.array(_triangle_at(10.0), dtype=wp.vec3, device=device, requires_grad=True)
    kept_points.retain_grad = True
    cleared_points = wp.array(_triangle_at(10.0), dtype=wp.vec3, device=device, requires_grad=True)
    kept_values = wp.zeros(3, dtype=wp.vec3, device=device, requires_grad=True)
    cleared_values = wp.zeros(3, dtype=wp.vec3, device=device, requires_grad=True)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        kept_mesh.points = kept_points
        cleared_mesh.points = cleared_points
    wp.capture_launch(capture.graph)

    tape = wp.Tape()
    with tape:
        wp.launch(write_points_kernel, dim=3, inputs=[kept_mesh.id, kept_values], device=device)
        wp.launch(write_points_kernel, dim=3, inputs=[cleared_mesh.id, cleared_values], device=device)
    ones = np.ones((3, 3), dtype=np.float32)
    tape.backward(
        grads={
            kept_points: wp.array(ones, dtype=wp.vec3, device=device),
            cleared_points: wp.array(ones, dtype=wp.vec3, device=device),
        }
    )

    # The adjoints read each gradient through the replayed mesh descriptor...
    np.testing.assert_array_equal(kept_values.grad.numpy(), ones)
    np.testing.assert_array_equal(cleared_values.grad.numpy(), ones)
    # ...and cleared only the one without retain_grad.
    np.testing.assert_array_equal(kept_points.grad.numpy(), ones)
    np.testing.assert_array_equal(cleared_points.grad.numpy(), np.zeros((3, 3), dtype=np.float32))


def test_mesh_velocities_setter_capture_keeps_retain_grad(test, device):
    """Replay a captured velocities assignment with the assigned array's ``retain_grad`` flag.

    The backward pass of a kernel that writes the mesh velocities clears their gradient unless the flag is set.
    """
    indices = wp.array([0, 1, 2], dtype=wp.int32, device=device)
    kept_mesh = wp.Mesh(
        points=wp.array(_triangle_at(0.0), dtype=wp.vec3, device=device),
        indices=indices,
        velocities=wp.zeros(3, dtype=wp.vec3, device=device),
    )
    cleared_mesh = wp.Mesh(
        points=wp.array(_triangle_at(0.0), dtype=wp.vec3, device=device),
        indices=indices,
        velocities=wp.zeros(3, dtype=wp.vec3, device=device),
    )
    kept_velocities = wp.zeros(3, dtype=wp.vec3, device=device, requires_grad=True)
    kept_velocities.retain_grad = True
    cleared_velocities = wp.zeros(3, dtype=wp.vec3, device=device, requires_grad=True)
    kept_values = wp.zeros(3, dtype=wp.vec3, device=device, requires_grad=True)
    cleared_values = wp.zeros(3, dtype=wp.vec3, device=device, requires_grad=True)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        kept_mesh.velocities = kept_velocities
        cleared_mesh.velocities = cleared_velocities
    wp.capture_launch(capture.graph)

    tape = wp.Tape()
    with tape:
        wp.launch(write_velocities_kernel, dim=3, inputs=[kept_mesh.id, kept_values], device=device)
        wp.launch(write_velocities_kernel, dim=3, inputs=[cleared_mesh.id, cleared_values], device=device)
    ones = np.ones((3, 3), dtype=np.float32)
    tape.backward(
        grads={
            kept_velocities: wp.array(ones, dtype=wp.vec3, device=device),
            cleared_velocities: wp.array(ones, dtype=wp.vec3, device=device),
        }
    )

    # The adjoints read each gradient through the replayed mesh descriptor...
    np.testing.assert_array_equal(kept_values.grad.numpy(), ones)
    np.testing.assert_array_equal(cleared_values.grad.numpy(), ones)
    # ...and cleared only the one without retain_grad.
    np.testing.assert_array_equal(kept_velocities.grad.numpy(), ones)
    np.testing.assert_array_equal(cleared_velocities.grad.numpy(), np.zeros((3, 3), dtype=np.float32))


def test_mesh_cpu_construction_during_cuda_capture(test, device):
    """Build a CPU mesh eagerly while a CUDA graph capture is active: the CPU-capture check is device-scoped."""
    points = wp.array(_triangle_at(0.0), dtype=wp.vec3, device="cpu")
    indices = wp.array([0, 1, 2], dtype=wp.int32, device="cpu")

    with wp.ScopedCapture(device=device, force_module_load=False):
        mesh = wp.Mesh(points=points, indices=indices)

    test.assertNotEqual(mesh.id, 0)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_mesh_construction_out_of_memory(test, device):
    """Stop at the first failed device allocation and leave CUDA usable."""
    _require_limited_native_pool(test, device)
    if run_test_in_subprocess(test):
        return

    with wp.ScopedDevice(device), wp.ScopedMempool(device, enable=True):
        points = wp.array(_triangle_at(0.0), dtype=wp.vec3)
        indices = wp.array([0, 1, 2], dtype=wp.int32)
        condition = wp.ones(1, dtype=wp.int32)

        def construct_mesh():
            with test.assertRaisesRegex(RuntimeError, r"Failed to create mesh: .*out of memory"):
                wp.Mesh(points=points, indices=indices)

        pool_bytes = 32 << 20
        with _limited_native_pool(test, device, pool_bytes):
            filler = wp.empty(pool_bytes, dtype=wp.uint8)
            # Capturing native stderr is unreliable on Windows.
            stderr = StdErrCapture() if sys.platform != "win32" else None
            if stderr is not None:
                stderr.begin()
            try:
                # Conditional bodies allocate backing memory during capture,
                # so we can trigger OOM without running the graph.
                with test.assertRaisesRegex(RuntimeError, "conditional graph allocation failed"):
                    with wp.ScopedCapture(force_module_load=False):
                        wp.capture_if(condition, on_true=construct_mesh)
            finally:
                diagnostics = stderr.end() if stderr is not None else None
                del filler

        mesh = wp.Mesh(points=points, indices=indices, support_winding_number=True)
        hits = wp.zeros(1, dtype=wp.int32)
        _launch_count_aabb_hits(mesh, 0.0, hits, 0, device)
        np.testing.assert_array_equal(hits.numpy(), [1])
        if diagnostics is not None:
            # A second allocation attempt against the full pool would log another OOM.
            test.assertEqual(diagnostics.count("out of memory"), 1, diagnostics)


@contextmanager
def _non_blocking_cuda_stream_handle(test):
    """Own an external stream in the current CUDA context."""
    driver = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    driver.cuStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    driver.cuStreamDestroy_v2.argtypes = [ctypes.c_void_p]
    handle = ctypes.c_void_p()
    cu_stream_non_blocking = 1
    test.assertEqual(driver.cuStreamCreate(ctypes.byref(handle), cu_stream_non_blocking), 0)
    try:
        yield handle.value
    finally:
        test.assertEqual(driver.cuStreamDestroy_v2(handle), 0)


def test_mesh_partial_construction_out_of_memory(test, device, headroom, expected_allocations):
    """Report OOM after partial mesh allocation on a non-default stream and leave CUDA usable."""
    _require_limited_native_pool(test, device)
    if run_test_in_subprocess(test, timeout=120):
        return

    with wp.ScopedDevice(device), wp.ScopedMempool(device, enable=True):
        pool_bytes = 32 << 20
        # Each bounds array takes just under 1 MiB, so only the first fits.
        num_tris = ((2 << 20) - 1024) // (2 * wp.types.type_size_in_bytes(wp.vec3))
        points = wp.array(_triangle_at(0.0), dtype=wp.vec3)
        indices = wp.array(np.tile(np.arange(3, dtype=np.int32), num_tris), dtype=wp.int32)
        core = device.runtime.core
        stream = wp.Stream(device)
        with _limited_native_pool(test, device, pool_bytes), wp.ScopedStream(stream):
            filler = wp.empty(pool_bytes - headroom, dtype=wp.uint8)
            try:
                with wp.ScopedMemoryTracker(print=False):
                    before = core.wp_alloc_tracker_get_total_alloc_count()
                    with test.assertRaisesRegex(RuntimeError, r"Failed to create mesh: .*out of memory"):
                        wp.Mesh(points=points, indices=indices)
                    test.assertEqual(core.wp_alloc_tracker_get_total_alloc_count() - before, expected_allocations)
            finally:
                del filler

        mesh = wp.Mesh(points=points, indices=indices[:3], support_winding_number=True)
        hits = wp.zeros(1, dtype=wp.int32)
        _launch_count_aabb_hits(mesh, 0.0, hits, 0, device)
        np.testing.assert_array_equal(hits.numpy(), [1])


def test_mesh_scan_out_of_memory(test, device):
    """Leave CUDA usable when the mesh scan runs out of memory on a borrowed stream.

    Use Compute Sanitizer memcheck with ``--track-stream-ordered-races all`` and
    ``--target-processes all`` to detect unordered frees of the bounds buffer.
    Set ``--report-api-errors no`` for the intentional allocation failure.
    """
    _require_limited_native_pool(test, device)
    if run_test_in_subprocess(test, timeout=120):
        return

    with wp.ScopedDevice(device), wp.ScopedMempool(device, enable=True):
        pool_bytes = 32 << 20
        headroom = 2 << 20
        # Leave room for the bounds and descriptor but not the scan scratch.
        num_tris = (headroom - 1024) // (2 * wp.types.type_size_in_bytes(wp.vec3))
        points = wp.array(_triangle_at(0.0), dtype=wp.vec3)
        indices = wp.array(np.tile(np.arange(3, dtype=np.int32), num_tris), dtype=wp.int32)

        with _non_blocking_cuda_stream_handle(test) as handle, _limited_native_pool(test, device, pool_bytes):
            # Keep the filler's allocation ordered with its legacy-stream free.
            filler = wp.empty(pool_bytes - headroom, dtype=wp.uint8)
            stream = wp.Stream(device, cuda_stream=handle)
            try:
                test.assertFalse(stream.is_blocking)
                with (
                    wp.ScopedStream(stream),
                    wp.ScopedTimer("mesh construction", print=False, cuda_filter=wp.TIMING_KERNEL_BUILTIN) as timer,
                ):
                    with test.assertRaisesRegex(RuntimeError, r"Failed to create mesh: .*out of memory"):
                        wp.Mesh(points=points, indices=indices)

                # The scan must fail between these two launches for cleanup to
                # run with edge-length work already submitted to the stream.
                launches = {result.name for result in timer.timing_results}
                test.assertIn("builtin kernel compute_mesh_edge_lengths", launches)
                test.assertNotIn("builtin kernel compute_average_mesh_edge_length", launches)
            finally:
                del stream
                del filler

        mesh = wp.Mesh(points=points, indices=indices[:3], support_winding_number=True)
        hits = wp.zeros(1, dtype=wp.int32)
        _launch_count_aabb_hits(mesh, 0.0, hits, 0, device)
        np.testing.assert_array_equal(hits.numpy(), [1])


def _opposing_triangles(device):
    # The query projects onto the closer triangle's vertex and the farther triangle's interior.
    # Their opposing normals have different weights when both faces contribute to the sign.
    points = wp.array(
        [(0.25, 0.25, 0), (1.25, 0.25, 0), (0.25, 1.25, 0), (0, 0, -0.0008), (0, 1, -0.0008), (1, 0, -0.0008)],
        dtype=wp.vec3,
        device=device,
    )
    indices = wp.array([0, 1, 2, 3, 4, 5], dtype=wp.int32, device=device)
    return points, indices


def _normal_sign_query_arrays(device):
    return (
        wp.array([(0.25, 0.25, 0.1)], dtype=wp.vec3, device=device),
        wp.empty(1, dtype=int, device=device),
        wp.empty(1, dtype=float, device=device),
        wp.empty(1, dtype=float, device=device),
    )


def test_mesh_refit_out_of_memory(test, device):
    """Verify that refit and points assignment raise on CUDA OOM and preserve mesh queries."""
    _require_limited_native_pool(test, device)
    if run_test_in_subprocess(test):
        return

    with wp.ScopedDevice(device), wp.ScopedMempool(device, enable=True):
        new_points = wp.array(np.tile(_triangle_at(10.0), (2, 1)), dtype=wp.vec3)
        wp.load_module(device=device)
        for replace_points in (False, True):
            with test.subTest(replace_points=replace_points):
                points, indices = _opposing_triangles(device)
                mesh = wp.Mesh(points, indices)
                hits = wp.zeros(2, dtype=wp.int32)
                query_points, faces, signs, distances = _normal_sign_query_arrays(device)
                query_inputs = [mesh.id, query_points, faces, signs, distances]
                wp.launch(sample_mesh_query_sign_normal, dim=1, inputs=query_inputs, device=device)
                sign_before = signs.numpy()

                pool_bytes = 32 << 20
                with _limited_native_pool(test, device, pool_bytes):
                    filler = wp.empty(pool_bytes, dtype=wp.uint8)
                    try:
                        with test.assertRaisesRegex(RuntimeError, "out of memory"):
                            if replace_points:
                                mesh.points = new_points
                            else:
                                mesh.refit()

                        np.testing.assert_array_equal(mesh.points.numpy(), points.numpy())
                        _launch_count_aabb_hits(mesh, 0.0, hits, 0, device)
                        wp.launch(sample_mesh_query_sign_normal, dim=1, inputs=query_inputs, device=device)
                        np.testing.assert_array_equal(hits.numpy(), [2, 0])
                        np.testing.assert_array_equal(signs.numpy(), sign_before)
                    finally:
                        del filler

                if replace_points:
                    mesh.points = new_points
                else:
                    wp.copy(points, new_points)
                    mesh.refit()
                _launch_count_aabb_hits(mesh, 10.0, hits, 1, device)
                np.testing.assert_array_equal(hits.numpy(), [2, 2])


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_empty_mesh_refit_with_full_pool(test, device):
    """Refit an empty CUDA mesh in a conditional graph with a full memory pool."""
    _require_limited_native_pool(test, device)
    if run_test_in_subprocess(test):
        return

    with wp.ScopedDevice(device), wp.ScopedMempool(device, enable=True):
        mesh = wp.Mesh(wp.empty(0, dtype=wp.vec3), wp.empty(0, dtype=wp.int32))
        condition = wp.ones(1, dtype=wp.int32)
        pool_bytes = 32 << 20
        with _limited_native_pool(test, device, pool_bytes):
            filler = wp.empty(pool_bytes, dtype=wp.uint8)
            try:
                with wp.ScopedCapture(force_module_load=False) as capture:
                    wp.capture_if(condition, on_true=mesh.refit)
                wp.capture_launch(capture.graph)
            finally:
                del filler


def test_mesh_velocities_keep_normal_sign(test, device):
    """Verify that replacing mesh velocities preserves the sign of a normal-sign query."""
    points, indices = _opposing_triangles(device)
    mesh = wp.Mesh(points, indices, velocities=wp.zeros_like(points))
    velocity = wp.zeros(1, dtype=wp.vec3, device=device)
    query_points, faces, signs, distances = _normal_sign_query_arrays(device)
    query_inputs = [mesh.id, query_points, faces, signs, distances]
    wp.launch(sample_mesh_query_sign_normal, dim=1, inputs=query_inputs, device=device)
    sign_before = signs.numpy()

    mesh.velocities = wp.full_like(points, wp.vec3(1.0, 2.0, 3.0))
    wp.launch(eval_velocity_kernel, dim=1, inputs=[mesh.id, velocity, 0], device=device)
    wp.launch(sample_mesh_query_sign_normal, dim=1, inputs=query_inputs, device=device)
    np.testing.assert_array_equal(velocity.numpy(), [[1.0, 2.0, 3.0]])
    np.testing.assert_array_equal(signs.numpy(), sign_before)


def test_mesh_exceptions(test, device):
    """Reject mesh points and indices located on different devices."""
    with test.assertRaises(RuntimeError):
        points = wp.array(POINT_POSITIONS, dtype=wp.vec3, device="cpu")
        indices = wp.array(RIGHT_HANDED_FACE_VERTEX_INDICES, dtype=int, device=device)
        wp.Mesh(points=points, indices=indices)

    # points must be vec3
    with test.assertRaises(RuntimeError):
        points = wp.array(POINT_POSITIONS, dtype=wp.vec3d, device=device)
        indices = wp.array(RIGHT_HANDED_FACE_VERTEX_INDICES, dtype=int, device=device)
        wp.Mesh(points=points, indices=indices)

    # velocities must be vec3
    with test.assertRaises(RuntimeError):
        points = wp.array(POINT_POSITIONS, dtype=wp.vec3, device=device)
        velocities = wp.zeros(points.shape, dtype=wp.vec3d, device=device)
        indices = wp.array(RIGHT_HANDED_FACE_VERTEX_INDICES, dtype=int, device=device)
        wp.Mesh(points=points, indices=indices, velocities=velocities)

    # indices must be int32
    with test.assertRaises(RuntimeError):
        points = wp.array(POINT_POSITIONS, dtype=wp.vec3, device=device)
        indices = wp.array(RIGHT_HANDED_FACE_VERTEX_INDICES, dtype=wp.int64, device=device)
        wp.Mesh(points=points, indices=indices)

    # indices must be 1d
    with test.assertRaises(RuntimeError):
        points = wp.array(POINT_POSITIONS, dtype=wp.vec3, device=device)
        indices = wp.array(RIGHT_HANDED_FACE_VERTEX_INDICES, dtype=int, device=device)
        indices = indices.reshape((3, -1))
        wp.Mesh(points=points, indices=indices)

    # grouped queries are not supported with the cuBQL constructor
    with test.assertRaises(RuntimeError):
        points = wp.array(POINT_POSITIONS, dtype=wp.vec3, device=device)
        indices = wp.array(RIGHT_HANDED_FACE_VERTEX_INDICES, dtype=int, device=device)
        groups = wp.zeros(FACE_COUNT, dtype=int, device=device)
        wp.Mesh(points=points, indices=indices, groups=groups, bvh_constructor="cubql")

    # winding number support is not available with the cuBQL constructor
    with test.assertRaises(RuntimeError):
        points = wp.array(POINT_POSITIONS, dtype=wp.vec3, device=device)
        indices = wp.array(RIGHT_HANDED_FACE_VERTEX_INDICES, dtype=int, device=device)
        wp.Mesh(points=points, indices=indices, support_winding_number=True, bvh_constructor="cubql")

    # unknown bvh_constructor string raises ValueError
    with test.assertRaises(ValueError):
        points = wp.array(POINT_POSITIONS, dtype=wp.vec3, device=device)
        indices = wp.array(RIGHT_HANDED_FACE_VERTEX_INDICES, dtype=int, device=device)
        wp.Mesh(points=points, indices=indices, bvh_constructor="cuqbl")


def test_mesh_indices_not_multiple_of_3(test, device):
    """Reject index arrays that don't describe whole triangles."""
    points = wp.array(POINT_POSITIONS, dtype=wp.vec3, device=device)
    for indices in ([0, 1, 2, 3], [0, 1]):
        with test.subTest(num_indices=len(indices)):
            with test.assertRaisesRegex(RuntimeError, rf"multiple of 3, got {len(indices)}"):
                wp.Mesh(points=points, indices=wp.array(indices, dtype=wp.int32, device=device))


def _make_points_view(device):
    """Return 4 points viewing ``parent[1:5]``.

    Out-of-range indices such as 4 or -1 then read the sentinels in ``parent``
    instead of unmapped memory, so unvalidated code builds a mesh rather than
    crashing the test process.
    """
    parent = np.zeros((8, 3), dtype=np.float32)
    parent[0] = (1000.0, 1000.0, 1000.0)
    parent[1:5] = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    parent[5] = (1000.0, 1000.0, 1000.0)
    parent = wp.array(parent, dtype=wp.vec3, device=device)
    return parent, parent[1:5]


@contextlib.contextmanager
def _debug_mode():
    """Set ``wp.config.mode`` to ``"debug"`` for the duration of the block."""
    saved_mode = wp.config.mode
    wp.config.mode = "debug"
    try:
        yield
    finally:
        wp.config.mode = saved_mode


def _make_two_triangle_points(device, shift=0.0):
    """Return points for triangles at x=``shift`` and x=``10 + shift``, viewing ``parent[1:7]``.

    Out-of-range indices such as 6 or -1 then read the sentinels in ``parent``
    instead of unmapped memory, so code that doesn't check them computes wrong
    bounds rather than crashing the test process.
    """
    sentinel = np.full((1, 3), 1000.0, dtype=np.float32)
    parent = np.concatenate((sentinel, _triangle_at(shift), _triangle_at(10.0 + shift), sentinel))
    parent = wp.array(parent, dtype=wp.vec3, device=device)
    return parent, parent[1:7]


def _count_two_triangle_hits(mesh, device):
    """Count the triangles overlapping the boxes around x=0, 10, 100, and 110."""
    hits = wp.zeros(4, dtype=wp.int32, device=device)
    _launch_count_aabb_hits(mesh, 0.0, hits, 0, device)
    _launch_count_aabb_hits(mesh, 10.0, hits, 1, device)
    _launch_count_aabb_hits(mesh, 100.0, hits, 2, device)
    _launch_count_aabb_hits(mesh, 110.0, hits, 3, device)
    return hits.numpy()


def test_mesh_create_index_out_of_range_cuda_debug(test, device):
    """Raise on the first out-of-range index at construction on CUDA in debug mode, leaving the device usable."""
    _parent, points = _make_two_triangle_points(device)
    past_end = wp.array([0, 1, 2, 3, 7, 6], dtype=wp.int32, device=device)
    negative = wp.array([0, 1, 2, -1, 4, 5], dtype=wp.int32, device=device)

    with _debug_mode(), suppress_native_error_output():
        with test.assertRaisesRegex(
            RuntimeError, r"Failed to create mesh: .*index 7 at position 4 is out of range \[0, 6\)"
        ):
            wp.Mesh(points=points, indices=past_end)
        with test.assertRaisesRegex(
            RuntimeError, r"Failed to create mesh: .*index -1 at position 3 is out of range \[0, 6\)"
        ):
            wp.Mesh(points=points, indices=negative)

    mesh = wp.Mesh(points=points, indices=wp.array([0, 1, 2, 3, 4, 5], dtype=wp.int32, device=device))
    np.testing.assert_array_equal(_count_two_triangle_hits(mesh, device), np.array([1, 1, 0, 0], dtype=np.int32))


def test_mesh_refit_index_out_of_range_cuda_debug(test, device):
    """Raise on an out-of-range index at refit on CUDA in debug mode, before any refit kernel runs."""
    _parent, points = _make_two_triangle_points(device)
    indices = wp.array([0, 1, 2, 3, 4, 5], dtype=wp.int32, device=device)
    mesh = wp.Mesh(points=points, indices=indices)

    # Move the points in place: a refit that ran would move the bounds with them.
    _moved_parent, moved_points = _make_two_triangle_points(device, shift=100.0)
    points.assign(moved_points)
    indices.assign(np.array([0, 1, 2, 3, 4, 6], dtype=np.int32))
    with _debug_mode(), suppress_native_error_output():
        with test.assertRaisesRegex(
            RuntimeError, r"Failed to refit mesh: .*index 6 at position 5 is out of range \[0, 6\)"
        ):
            mesh.refit()

    indices.assign(np.array([0, 1, 2, 3, 4, 5], dtype=np.int32))
    np.testing.assert_array_equal(_count_two_triangle_hits(mesh, device), np.array([1, 1, 0, 0], dtype=np.int32))


def test_mesh_points_setter_index_out_of_range_cuda_debug(test, device):
    """Raise on an out-of-range index at points assignment on CUDA in debug mode, keeping the old points."""
    _parent, points = _make_two_triangle_points(device)
    indices = wp.array([0, 1, 2, 3, 4, 5], dtype=wp.int32, device=device)
    mesh = wp.Mesh(points=points, indices=indices)

    _new_parent, new_points = _make_two_triangle_points(device, shift=100.0)
    indices.assign(np.array([0, 1, 2, 3, 4, 6], dtype=np.int32))
    with _debug_mode(), suppress_native_error_output():
        with test.assertRaisesRegex(
            RuntimeError, r"Failed to set mesh points: .*index 6 at position 5 is out of range \[0, 6\)"
        ):
            mesh.points = new_points

    test.assertIs(mesh.points, points)
    indices.assign(np.array([0, 1, 2, 3, 4, 5], dtype=np.int32))
    np.testing.assert_array_equal(_count_two_triangle_hits(mesh, device), np.array([1, 1, 0, 0], dtype=np.int32))

    # A refit reads the points the native mesh holds, which must still be the old ones.
    mesh.refit()
    np.testing.assert_array_equal(_count_two_triangle_hits(mesh, device), np.array([1, 1, 0, 0], dtype=np.int32))


def test_mesh_points_setter_cuda_error_keeps_new_points(test, device):
    """Hold the new points when a CUDA error is reported after the native mesh switched to them."""
    _parent, points = _make_two_triangle_points(device)
    indices = wp.array([0, 1, 2, 3, 4, 5], dtype=wp.int32, device=device)
    mesh = wp.Mesh(points=points, indices=indices)

    _new_parent, new_points = _make_two_triangle_points(device, shift=100.0)
    cuda_error = RuntimeError("CUDA error 700 detected")
    with mock.patch.object(wp._src.context.runtime, "verify_cuda_device", side_effect=cuda_error):
        with test.assertRaisesRegex(RuntimeError, "CUDA error 700 detected"):
            mesh.points = new_points

    # The native mesh reads the new points, so the mesh must keep them alive.
    np.testing.assert_array_equal(_count_two_triangle_hits(mesh, device), np.array([0, 0, 1, 1], dtype=np.int32))
    test.assertIs(mesh.points, new_points)


def test_mesh_refit_capture_skips_index_check_cuda_debug(test, device):
    """Skip the index check when capturing a refit on CUDA in debug mode, since it reads its result back."""
    _parent, points = _make_two_triangle_points(device)
    indices = wp.array([0, 1, 2, 3, 4, 5], dtype=wp.int32, device=device)
    mesh = wp.Mesh(points=points, indices=indices)
    core = wp._src.context.runtime.core

    with _debug_mode(), mock.patch.object(core, "wp_mesh_check_indices_device", return_value=1) as check:
        mesh.refit()
        test.assertEqual(check.call_count, 1)

        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            mesh.refit()
        test.assertEqual(check.call_count, 1)

    _moved_parent, moved_points = _make_two_triangle_points(device, shift=100.0)
    points.assign(moved_points)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(_count_two_triangle_hits(mesh, device), np.array([0, 0, 1, 1], dtype=np.int32))


devices = get_test_devices()
cuda_devices_with_mempool = get_selected_cuda_test_devices_with_mempool()


class TestMesh(unittest.TestCase):
    def test_mesh_new_del(self):
        """Delete a mesh that was allocated without initialization."""
        instance = wp.Mesh.__new__(wp.Mesh)
        instance.__del__()

    def test_mesh_create_raises_on_native_failure(self):
        points = wp.array(POINT_POSITIONS, dtype=wp.vec3, device="cpu")
        indices = wp.array(RIGHT_HANDED_FACE_VERTEX_INDICES, dtype=int, device="cpu")
        runtime = wp._src.context.runtime

        with (
            mock.patch.object(runtime.core, "wp_mesh_create_host", return_value=0),
            mock.patch.object(runtime, "get_error_string", return_value="native failure"),
        ):
            with self.assertRaisesRegex(RuntimeError, "Failed to create mesh: native failure"):
                wp.Mesh(points=points, indices=indices)

    def test_mesh_refit_raises_on_native_device_failure(self):
        mesh = wp.Mesh.__new__(wp.Mesh)
        mesh.id = 123
        mesh.device = mock.Mock(is_cpu=False)
        # The debug-mode index check reads the points and indices before refitting.
        mesh._points = wp.array(POINT_POSITIONS, dtype=wp.vec3, device="cpu")
        mesh._indices = wp.array(RIGHT_HANDED_FACE_VERTEX_INDICES, dtype=int, device="cpu")
        mesh.runtime = mock.Mock()
        mesh.runtime.core.wp_mesh_refit_device.return_value = 0
        mesh.runtime.get_error_string.return_value = "native refit failure"

        with self.assertRaisesRegex(RuntimeError, "Failed to refit mesh: native refit failure"):
            mesh.refit()

    def test_mesh_points_setter_raises_on_native_device_failure(self):
        points = wp.array(POINT_POSITIONS, dtype=wp.vec3, device="cpu")
        points_new = wp.array(POINT_POSITIONS, dtype=wp.vec3, device="cpu")

        mesh = wp.Mesh.__new__(wp.Mesh)
        mesh.id = 123
        mesh.device = mock.Mock(is_cpu=False)
        mesh._points = points
        # The debug-mode index check reads the indices before setting the points.
        mesh._indices = wp.array(RIGHT_HANDED_FACE_VERTEX_INDICES, dtype=int, device="cpu")
        mesh.runtime = mock.Mock()
        mesh.runtime.core.wp_mesh_set_points_device.return_value = 0
        mesh.runtime.get_error_string.return_value = "native refit failure"

        with self.assertRaisesRegex(RuntimeError, "Failed to set mesh points: native refit failure"):
            mesh.points = points_new

    def test_mesh_points_setter_capture_keeps_replaced_points_alive(self):
        """Keep the points a captured assignment replaces alive while the native mesh can still read them.

        The assignment takes effect only at replay, so until then the mesh keeps reading the replaced points, even if
        the graph is destroyed without being launched.
        """
        device = "cpu"
        indices = wp.array([0, 1, 2], dtype=wp.int32, device=device)
        mesh = wp.Mesh(points=wp.array(_triangle_at(0.0), dtype=wp.vec3, device=device), indices=indices)
        replaced_points = weakref.ref(mesh.points)
        read_points = wp.zeros(3, dtype=wp.vec3, device=device)

        wp.load_module(device=device)
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            mesh.points = wp.array(_triangle_at(10.0), dtype=wp.vec3, device=device)

        gc.collect()
        self.assertIsNotNone(replaced_points())

        del capture
        gc.collect()
        self.assertIsNotNone(replaced_points())
        wp.launch(read_points_kernel, dim=3, inputs=[mesh.id, read_points], device=device)
        np.testing.assert_array_equal(read_points.numpy(), _triangle_at(0.0))

    def test_mesh_points_setter_capture_keeps_replayed_points_alive(self):
        """Keep the points a replay assigns alive while the native mesh reads them, even after the graph is destroyed.

        An eager assignment made between capture and replay doesn't stop the replay from repointing the mesh.
        """
        device = "cpu"
        points = wp.array(_triangle_at(0.0), dtype=wp.vec3, device=device)
        indices = wp.array([0, 1, 2], dtype=wp.int32, device=device)
        mesh = wp.Mesh(points=points, indices=indices)
        replayed_points = wp.array(_triangle_at(10.0), dtype=wp.vec3, device=device)
        replayed_points_ref = weakref.ref(replayed_points)
        read_points = wp.zeros(3, dtype=wp.vec3, device=device)

        wp.load_module(device=device)
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            mesh.points = replayed_points
        del replayed_points

        mesh.points = points
        wp.capture_launch(capture.graph)
        del capture
        gc.collect()

        self.assertIsNotNone(replayed_points_ref())
        wp.launch(read_points_kernel, dim=3, inputs=[mesh.id, read_points], device=device)
        np.testing.assert_array_equal(read_points.numpy(), _triangle_at(10.0))

        # An eager assignment repoints the mesh, so nothing can read the replayed points anymore.
        mesh.points = points
        gc.collect()
        self.assertIsNone(replayed_points_ref())

    def test_mesh_points_setter_recapture_releases_unread_points(self):
        """Release the points of destroyed graphs once the native mesh stops reading them, instead of accumulating them."""
        device = "cpu"
        indices = wp.array([0, 1, 2], dtype=wp.int32, device=device)
        points = wp.array(_triangle_at(0.0), dtype=wp.vec3, device=device)
        mesh = wp.Mesh(points=points, indices=indices)
        assigned_points_refs = []

        wp.load_module(device=device)
        for i in range(4):
            assigned_points = wp.array(_triangle_at(10.0 * (i + 1)), dtype=wp.vec3, device=device)
            assigned_points_refs.append(weakref.ref(assigned_points))
            with wp.ScopedCapture(device=device, force_module_load=False) as capture:
                mesh.points = assigned_points
            wp.capture_launch(capture.graph)
            del assigned_points, capture
            gc.collect()

        # The last two capture rounds may still be read through the native mesh; the earlier ones may not.
        self.assertIsNone(assigned_points_refs[0]())
        self.assertIsNone(assigned_points_refs[1]())

        mesh.points = points
        gc.collect()
        self.assertIsNone(assigned_points_refs[2]())
        self.assertIsNone(assigned_points_refs[3]())

    def test_mesh_velocities_setter_capture_keeps_replaced_velocities_alive(self):
        """Keep the velocities a captured assignment replaces alive while the native mesh can still read them."""
        device = "cpu"
        points = wp.array(_triangle_at(0.0), dtype=wp.vec3, device=device)
        indices = wp.array([0, 1, 2], dtype=wp.int32, device=device)
        mesh = wp.Mesh(
            points=points,
            indices=indices,
            velocities=wp.full(3, wp.vec3(1.0, 0.0, 0.0), dtype=wp.vec3, device=device),
        )
        replaced_velocities = weakref.ref(mesh.velocities)
        out = wp.zeros(1, dtype=wp.vec3, device=device)

        wp.load_module(device=device)
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            mesh.velocities = wp.full(3, wp.vec3(0.0, 2.0, 0.0), dtype=wp.vec3, device=device)

        gc.collect()
        self.assertIsNotNone(replaced_velocities())

        del capture
        gc.collect()
        self.assertIsNotNone(replaced_velocities())
        wp.launch(eval_velocity_kernel, dim=1, inputs=[mesh.id, out, 0], device=device)
        np.testing.assert_array_equal(out.numpy()[0], np.array([1.0, 0.0, 0.0], dtype=np.float32))

    def test_mesh_construction_cpu_capture_raises(self):
        """Reject building a mesh during CPU graph capture, where the build would never re-run on replay."""
        device = "cpu"
        points = wp.array(_triangle_at(0.0), dtype=wp.vec3, device=device)
        indices = wp.array([0, 1, 2], dtype=wp.int32, device=device)

        with self.assertRaisesRegex(NotImplementedError, r"wp\.Mesh\(\) cannot be recorded during CPU graph capture"):
            with wp.ScopedCapture(device=device, force_module_load=False):
                wp.Mesh(points=points, indices=indices)

        # The capture ended cleanly, so eager construction works again.
        mesh = wp.Mesh(points=points, indices=indices)
        self.assertNotEqual(mesh.id, 0)

    def test_mesh_create_index_out_of_range_cpu(self):
        """Reject a triangle index past the last point on every CPU construction path."""
        _parent, points = _make_points_view("cpu")
        configs = [("sah", False), ("median", False), ("sah", True)]
        if wp.is_cubql_available():
            configs.append(("cubql", False))

        for constructor, winding in configs:
            with self.subTest(constructor=constructor, support_winding_number=winding):
                # The bad index is the last slot of the last triangle.
                indices = wp.array([0, 1, 2, 3, 0, 4], dtype=wp.int32, device="cpu")
                with suppress_native_error_output():
                    with self.assertRaisesRegex(
                        RuntimeError, r"Failed to create mesh: .*index 4 at position 5 .*\[0, 4\)"
                    ):
                        wp.Mesh(
                            points=points,
                            indices=indices,
                            bvh_constructor=constructor,
                            support_winding_number=winding,
                        )

    def test_mesh_create_negative_index_cpu(self):
        """Reject a negative triangle index instead of reading before the points."""
        _parent, points = _make_points_view("cpu")
        indices = wp.array([0, 1, 2, -1, 1, 2], dtype=wp.int32, device="cpu")
        with suppress_native_error_output():
            with self.assertRaisesRegex(RuntimeError, r"Failed to create mesh: .*index -1 at position 3 .*\[0, 4\)"):
                wp.Mesh(points=points, indices=indices)

    def test_mesh_refit_index_out_of_range_cpu(self):
        """Reject indices edited in place to be out of range when refitting."""
        for winding in (False, True):
            with self.subTest(support_winding_number=winding):
                _parent, points = _make_points_view("cpu")
                indices = wp.array([0, 1, 2], dtype=wp.int32, device="cpu")
                mesh = wp.Mesh(points=points, indices=indices, support_winding_number=winding)

                indices.assign(np.array([0, 1, 4], dtype=np.int32))
                with suppress_native_error_output():
                    with self.assertRaisesRegex(
                        RuntimeError, r"Failed to refit mesh: .*index 4 at position 2 .*\[0, 4\)"
                    ):
                        mesh.refit()

    def test_mesh_refit_negative_index_cpu(self):
        """Reject negative indices edited in place when refitting."""
        for winding in (False, True):
            with self.subTest(support_winding_number=winding):
                _parent, points = _make_points_view("cpu")
                indices = wp.array([0, 1, 2], dtype=wp.int32, device="cpu")
                mesh = wp.Mesh(points=points, indices=indices, support_winding_number=winding)

                indices.assign(np.array([-1, 1, 2], dtype=np.int32))
                with suppress_native_error_output():
                    with self.assertRaisesRegex(
                        RuntimeError, r"Failed to refit mesh: .*index -1 at position 0 .*\[0, 4\)"
                    ):
                        mesh.refit()

    def test_mesh_set_points_index_out_of_range_cpu(self):
        """Reject out-of-range indices when assigning new points, leaving the mesh unchanged."""
        _parent, points = _make_points_view("cpu")
        indices = wp.array([0, 1, 2], dtype=wp.int32, device="cpu")
        mesh = wp.Mesh(points=points, indices=indices)

        indices.assign(np.array([0, 4, 2], dtype=np.int32))
        new_points = wp.array(points.numpy() + 10.0, dtype=wp.vec3, device="cpu")
        with suppress_native_error_output():
            with self.assertRaisesRegex(RuntimeError, r"Failed to set mesh points: .*index 4 at position 1 .*\[0, 4\)"):
                mesh.points = new_points

        # The failed assignment must not replace the points on either the Python or the native side,
        # or the mesh would pair new points with bounds built from the old ones.
        self.assertIs(mesh.points, points)
        native_points = wp.empty(len(points), dtype=wp.vec3, device="cpu")
        wp.launch(read_points_kernel, dim=len(points), inputs=[mesh.id, native_points], device="cpu")
        np.testing.assert_array_equal(native_points.numpy(), points.numpy())

    def test_mesh_set_points_negative_index_cpu(self):
        """Reject negative indices when assigning new points, leaving the mesh unchanged."""
        _parent, points = _make_points_view("cpu")
        indices = wp.array([0, 1, 2], dtype=wp.int32, device="cpu")
        mesh = wp.Mesh(points=points, indices=indices)

        indices.assign(np.array([0, 1, -1], dtype=np.int32))
        new_points = wp.array(points.numpy() + 10.0, dtype=wp.vec3, device="cpu")
        with suppress_native_error_output():
            with self.assertRaisesRegex(
                RuntimeError, r"Failed to set mesh points: .*index -1 at position 2 .*\[0, 4\)"
            ):
                mesh.points = new_points

        self.assertIs(mesh.points, points)
        native_points = wp.empty(len(points), dtype=wp.vec3, device="cpu")
        wp.launch(read_points_kernel, dim=len(points), inputs=[mesh.id, native_points], device="cpu")
        np.testing.assert_array_equal(native_points.numpy(), points.numpy())

    def test_mesh_set_points_index_out_of_range_keeps_bounds_cpu(self):
        """Keep the triangle bounds that queries read when an assignment fails past the first triangle."""
        device = "cpu"
        points = wp.array(np.concatenate((_triangle_at(0.0), _triangle_at(10.0))), dtype=wp.vec3, device=device)
        indices = wp.array([0, 1, 2, 3, 4, 5], dtype=wp.int32, device=device)
        mesh = wp.Mesh(points=points, indices=indices)

        # The bad index is in the second triangle, so the refit processes the first one before failing.
        indices.assign(np.array([0, 1, 2, 3, 4, 6], dtype=np.int32))
        new_points = wp.array(points.numpy() + 100.0, dtype=wp.vec3, device=device)
        with suppress_native_error_output():
            with self.assertRaisesRegex(RuntimeError, r"Failed to set mesh points: .*index 6 at position 5 .*\[0, 6\)"):
                mesh.points = new_points

        indices.assign(np.array([0, 1, 2, 3, 4, 5], dtype=np.int32))
        hits = wp.zeros(2, dtype=wp.int32, device=device)
        _launch_count_aabb_hits(mesh, 0.0, hits, 0, device)
        _launch_count_aabb_hits(mesh, 10.0, hits, 1, device)
        np.testing.assert_array_equal(hits.numpy(), np.array([1, 1], dtype=np.int32))

    def test_mesh_set_points_index_out_of_range_keeps_edited_triangle_bounds_cpu(self):
        """Keep the bounds of a triangle whose indices were edited when an assignment fails on a later one."""
        device = "cpu"
        points = wp.array(np.concatenate((_triangle_at(0.0), _triangle_at(10.0))), dtype=wp.vec3, device=device)
        indices = wp.array([0, 1, 2, 3, 4, 5], dtype=wp.int32, device=device)
        mesh = wp.Mesh(points=points, indices=indices)

        # The first triangle now names the second one's points, and the bad index is in the second triangle.
        indices.assign(np.array([3, 4, 5, 3, 4, 6], dtype=np.int32))
        new_points = wp.array(points.numpy() + 100.0, dtype=wp.vec3, device=device)
        with suppress_native_error_output():
            with self.assertRaisesRegex(RuntimeError, r"Failed to set mesh points: .*index 6 at position 5 .*\[0, 6\)"):
                mesh.points = new_points

        self.assertIs(mesh.points, points)
        indices.assign(np.array([0, 1, 2, 3, 4, 5], dtype=np.int32))
        np.testing.assert_array_equal(_count_two_triangle_hits(mesh, device), np.array([1, 1, 0, 0], dtype=np.int32))

    def test_mesh_refit_capture_replay_index_out_of_range_cpu(self):
        """Reject indices edited in place to be out of range when replaying a captured refit."""
        device = "cpu"
        points = wp.array(_triangle_at(0.0), dtype=wp.vec3, device=device)
        indices = wp.array([0, 1, 2], dtype=wp.int32, device=device)
        mesh = wp.Mesh(points=points, indices=indices)

        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            mesh.refit()

        indices.assign(np.array([0, 3, 2], dtype=np.int32))
        with suppress_native_error_output():
            with self.assertRaisesRegex(RuntimeError, r"CPU graph replay failed: .*index 3 at position 1 .*\[0, 3\)"):
                wp.capture_launch(capture.graph)

    def test_mesh_points_setter_capture_replay_index_out_of_range_cpu(self):
        """Reject out-of-range indices when replaying a captured points assignment, leaving the native points unchanged."""
        device = "cpu"
        points = wp.array(_triangle_at(0.0), dtype=wp.vec3, device=device)
        indices = wp.array([0, 1, 2], dtype=wp.int32, device=device)
        mesh = wp.Mesh(points=points, indices=indices)
        new_points = wp.array(_triangle_at(10.0), dtype=wp.vec3, device=device)

        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            mesh.points = new_points

        indices.assign(np.array([0, 1, -1], dtype=np.int32))
        with suppress_native_error_output():
            with self.assertRaisesRegex(RuntimeError, r"CPU graph replay failed: .*index -1 at position 2 .*\[0, 3\)"):
                wp.capture_launch(capture.graph)

        # The native mesh must keep reading the old points, which its bounds were built from.
        native_points = wp.empty(3, dtype=wp.vec3, device=device)
        wp.launch(read_points_kernel, dim=3, inputs=[mesh.id, native_points], device=device)
        np.testing.assert_array_equal(native_points.numpy(), _triangle_at(0.0))


add_function_test(TestMesh, "test_mesh_read_properties", test_mesh_read_properties, devices=devices)
add_function_test(TestMesh, "test_mesh_zero_triangles", test_mesh_zero_triangles, devices=devices)
add_function_test(TestMesh, "test_mesh_query_point", test_mesh_query_point, devices=devices)
add_function_test(TestMesh, "test_mesh_query_ray", test_mesh_query_ray, devices=devices)
add_function_test(TestMesh, "test_grouped_mesh_query_ray", test_grouped_mesh_query_ray, devices=devices)
add_function_test(TestMesh, "test_mesh_refit", test_mesh_refit, devices=devices)
add_function_test(TestMesh, "test_mesh_indices_read_only", test_mesh_indices_read_only, devices=devices)
add_function_test(TestMesh, "test_mesh_indices_edit_in_place", test_mesh_indices_edit_in_place, devices=devices)
add_function_test(TestMesh, "test_mesh_refit_graph", test_mesh_refit_graph, devices=cuda_devices_with_mempool)
add_function_test(TestMesh, "test_mesh_indices_not_multiple_of_3", test_mesh_indices_not_multiple_of_3, devices=devices)
add_function_test(
    TestMesh,
    "test_mesh_refit_capture_replay",
    test_mesh_refit_capture_replay,
    devices=get_test_devices_with_graph_capture_allocation(),
)
add_function_test(
    TestMesh,
    "test_mesh_refit_conditional_capture_replay",
    test_mesh_refit_capture_replay,
    devices=cuda_devices_with_mempool,
    conditional=True,
)
# CUDA is excluded until the CUDA setters stop capturing a copy from a stack descriptor (mesh.cu).
add_function_test(
    TestMesh,
    "test_mesh_points_setter_capture_replay",
    test_mesh_points_setter_capture_replay,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestMesh,
    "test_mesh_velocities_setter_capture_replay",
    test_mesh_velocities_setter_capture_replay,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestMesh,
    "test_mesh_points_setter_capture_if_replay",
    test_mesh_points_setter_capture_if_replay,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestMesh,
    "test_mesh_points_setter_capture_keeps_retain_grad",
    test_mesh_points_setter_capture_keeps_retain_grad,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestMesh,
    "test_mesh_velocities_setter_capture_keeps_retain_grad",
    test_mesh_velocities_setter_capture_keeps_retain_grad,
    devices=[d for d in devices if d.is_cpu],
)
add_function_test(
    TestMesh,
    "test_mesh_cpu_construction_during_cuda_capture",
    test_mesh_cpu_construction_during_cuda_capture,
    devices=cuda_devices_with_mempool,
)
add_function_test(
    TestMesh,
    "test_mesh_construction_out_of_memory",
    test_mesh_construction_out_of_memory,
    devices=cuda_devices_with_mempool,
    check_output=False,
)
add_function_test(
    TestMesh,
    "test_mesh_upper_bounds_out_of_memory",
    test_mesh_partial_construction_out_of_memory,
    devices=cuda_devices_with_mempool,
    check_output=False,
    headroom=1 << 20,
    expected_allocations=1,
)
add_function_test(
    TestMesh,
    "test_mesh_scan_out_of_memory",
    test_mesh_scan_out_of_memory,
    devices=cuda_devices_with_mempool,
    check_output=False,
)
add_function_test(
    TestMesh,
    "test_mesh_refit_out_of_memory",
    test_mesh_refit_out_of_memory,
    devices=cuda_devices_with_mempool,
    check_output=False,
)
add_function_test(
    TestMesh,
    "test_empty_mesh_refit_with_full_pool",
    test_empty_mesh_refit_with_full_pool,
    devices=cuda_devices_with_mempool,
    check_output=False,
)
add_function_test(
    TestMesh,
    "test_mesh_velocities_keep_normal_sign",
    test_mesh_velocities_keep_normal_sign,
    devices=get_selected_cuda_test_devices(),
)
add_function_test(
    TestMesh,
    "test_mesh_create_index_out_of_range_cuda_debug",
    test_mesh_create_index_out_of_range_cuda_debug,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestMesh,
    "test_mesh_refit_index_out_of_range_cuda_debug",
    test_mesh_refit_index_out_of_range_cuda_debug,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestMesh,
    "test_mesh_points_setter_index_out_of_range_cuda_debug",
    test_mesh_points_setter_index_out_of_range_cuda_debug,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestMesh,
    "test_mesh_points_setter_cuda_error_keeps_new_points",
    test_mesh_points_setter_cuda_error_keeps_new_points,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestMesh,
    "test_mesh_refit_capture_skips_index_check_cuda_debug",
    test_mesh_refit_capture_skips_index_check_cuda_debug,
    devices=cuda_devices_with_mempool,
)
add_function_test(TestMesh, "test_mesh_exceptions", test_mesh_exceptions, devices=get_selected_cuda_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
