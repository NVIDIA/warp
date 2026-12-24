# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import inspect
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from typing import Any

import numpy as np

import warp as wp
import warp.geometry
from warp.tests.unittest_utils import (
    StdOutCapture,
    add_function_test,
    get_test_devices,
    suppress_native_error_output,
)


@wp.kernel
def topology_query_kernel(
    mesh: wp.handle,
    points: wp.array[wp.vec3],
    radius: float,
    valid: wp.array[int],
    signs: wp.array[float],
    closest: wp.array[wp.vec3],
):
    tid = wp.tid()
    query = wp.geometry.mesh_query_point_sign_normal_with_topology(mesh, points[tid], radius)
    valid[tid] = int(query.result)
    signs[tid] = query.sign
    if query.result:
        closest[tid] = wp.mesh_eval_position(mesh, query.face, query.u, query.v)


@wp.kernel(module="unique", module_options={"mode": "debug", "enable_backward": False})
def topology_query_debug_kernel(mesh: wp.handle, point: wp.vec3, valid: wp.array[int]):
    query = wp.geometry.mesh_query_point_sign_normal_with_topology(mesh, point, 10.0)
    valid[0] = int(query.result)


@wp.kernel
def read_adjacency_kernel(mesh_id: wp.handle, neighbors: wp.array[int]):
    mesh = wp.mesh_get(mesh_id)
    neighbors[wp.tid()] = mesh.triangle_neighbors[wp.tid()]


@wp.kernel
def legacy_query_kernel(mesh: wp.handle, points: wp.array[wp.vec3], signs: wp.array[float]):
    tid = wp.tid()
    signs[tid] = wp.mesh_query_point_sign_normal(mesh, points[tid], 10.0).sign


@wp.kernel
def topology_gradient_kernel(mesh: wp.handle, point: wp.array[wp.vec3], weights: wp.array[float]):
    query = wp.geometry.mesh_query_point_sign_normal_with_topology(mesh, point[0], 10.0)
    weights[0] = query.u + 2.0 * query.v


@wp.kernel
def pseudonormal_kernel(
    points: wp.array[Any],
    indices: wp.array[int],
    neighbors: wp.array[int],
    faces: wp.array[int],
    features: wp.array[int],
    offsets: wp.array[Any],
    signs: wp.array[Any],
):
    tid = wp.tid()
    signs[tid] = wp.geometry.pseudonormal_sign(points, indices, neighbors, faces[tid], features[tid], offsets[tid])


def assert_debug_only_message(test, message, output):
    """Check that only kernels compiled in debug mode printed the query's ``message``."""
    if wp.config.mode != "debug":
        test.assertNotIn("mesh_query_point_sign_normal_with_topology", output)
    elif sys.platform != "win32":  # the capture of kernel output is unreliable on Windows
        test.assertIn(message, output)


def make_tetrahedron(device):
    points = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=wp.vec3, device=device)
    indices = wp.array([0, 2, 1, 0, 3, 2, 0, 1, 3, 1, 2, 3], dtype=int, device=device)
    return wp.Mesh(points, indices, support_sign_normal_with_topology=True)


def query_mesh(mesh, points, radius=10.0):
    points = wp.array(points, dtype=wp.vec3, device=mesh.device)
    valid = wp.empty(len(points), dtype=int, device=mesh.device)
    signs = wp.empty(len(points), device=mesh.device)
    closest = wp.zeros(len(points), dtype=wp.vec3, device=mesh.device)
    wp.launch(
        topology_query_kernel, len(points), inputs=[mesh.id, points, radius, valid, signs, closest], device=mesh.device
    )
    return valid.numpy(), signs.numpy(), closest.numpy()


def query_mesh_captured(mesh, points):
    """Query the mesh and also return everything the query printed."""
    capture = StdOutCapture()
    capture.begin()
    try:
        results = query_mesh(mesh, points)
        wp.synchronize_device(mesh.device)  # flush device output before the capture ends
    finally:
        output = capture.end()
    return *results, output


def test_topology_sign_tetrahedron(test, device):
    """Exclude unrelated nearby features from the pseudonormal sum."""
    mesh = make_tetrahedron(device)
    coordinates = np.linspace(-1.0, 2.1, 31, dtype=np.float32)
    points = np.stack(np.meshgrid(coordinates, coordinates, coordinates), axis=-1).reshape(-1, 3)
    # Keep away from the surface so all expected signs are unambiguous.
    points = points[np.min(np.abs(np.column_stack((points, points.sum(axis=1) - 1.0))), axis=1) > 1.0e-4]
    points = np.vstack(([[1.15, 1.2, 2.1], [0.1, 0.1, 0.1], [-1, -1, -1]], points))
    expected = np.where(np.all(points > 0, axis=1) & (points.sum(axis=1) < 1), -1.0, 1.0)
    for permutation in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        indices = mesh.indices.numpy().reshape(-1, 3)[:, permutation].copy()
        mesh.indices.assign(indices.flatten())
        mesh.refit(rebuild_topology=True)
        valid, signs, _ = query_mesh(mesh, points)
        np.testing.assert_array_equal(valid, 1)
        np.testing.assert_array_equal(signs, expected)
    legacy = wp.empty(1, device=device)
    wp.launch(
        legacy_query_kernel,
        1,
        inputs=[mesh.id, wp.array(points[:1], dtype=wp.vec3, device=device), legacy],
        device=device,
    )
    test.assertEqual(legacy.numpy()[0], -1.0)


def test_topology_sign_fans(test, device):
    """Accumulate complete closed and boundary vertex fans from every starting face."""
    for closed in (False, True):
        count = 37
        angles = np.linspace(0, 2 * np.pi if closed else 1.5 * np.pi, count, endpoint=not closed)
        vertices = np.vstack(([0, 0, 0], np.column_stack((np.cos(angles), np.sin(angles), 0.3 * np.sin(3 * angles)))))
        faces = np.array(
            [[0, i + 1, (i + 1) % count + 1] for i in range(count if closed else count - 1)], dtype=np.int32
        )
        indices = wp.array(faces.flatten(), dtype=int, device=device)
        neighbors = wp.geometry.tri_tri_adjacency(
            indices.reshape((-1, 3)), vertex_count=len(vertices), return_neighbor_edge_indices=False
        ).flatten()
        edges_a = vertices[faces[:, 1]]
        edges_b = vertices[faces[:, 2]]
        cross_edges = np.cross(edges_a, edges_b)
        normals = cross_edges / np.linalg.norm(cross_edges, axis=1)[:, None]
        corner_angles = np.arctan2(np.linalg.norm(cross_edges, axis=1), np.sum(edges_a * edges_b, axis=1))
        normal = np.sum(normals * corner_angles[:, None], axis=0)
        rng = np.random.default_rng(32)
        offsets = rng.normal(size=(len(faces), 3))
        for vector_type, scalar_type in ((wp.vec3, wp.float32), (wp.vec3d, wp.float64)):
            points = wp.array(vertices, dtype=vector_type, device=device)
            output = wp.empty(len(faces), dtype=scalar_type, device=device)
            wp.launch(
                pseudonormal_kernel,
                len(faces),
                inputs=[
                    points,
                    indices,
                    neighbors,
                    wp.array(np.arange(len(faces)), dtype=int, device=device),
                    wp.full(len(faces), wp.geometry.TriangleFeature.VERTEX_0, dtype=int, device=device),
                    wp.array(offsets, dtype=vector_type, device=device),
                    output,
                ],
                device=device,
            )
            np.testing.assert_array_equal(output.numpy(), np.where(offsets @ normal >= 0, 1.0, -1.0))


def test_pseudonormal_precision(test, device):
    """Preserve double precision in face, edge, and vertex classification."""
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    faces = np.array([[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]], dtype=np.int32)
    indices = wp.array(faces.flatten(), dtype=int, device=device)
    neighbors = wp.geometry.tri_tri_adjacency(
        indices.reshape((-1, 3)), vertex_count=len(vertices), return_neighbor_edge_indices=False
    ).flatten()
    # The corners of a face that span each of its features.
    feature_corners = {
        wp.geometry.TriangleFeature.VERTEX_0: [0],
        wp.geometry.TriangleFeature.VERTEX_1: [1],
        wp.geometry.TriangleFeature.VERTEX_2: [2],
        wp.geometry.TriangleFeature.EDGE_01: [0, 1],
        wp.geometry.TriangleFeature.EDGE_02: [0, 2],
        wp.geometry.TriangleFeature.EDGE_12: [1, 2],
        wp.geometry.TriangleFeature.FACE: [0, 1, 2],
    }
    offsets = np.vstack((np.random.default_rng(17).normal(size=(8, 3)), np.zeros((1, 3))))
    query_faces = []
    query_features = []
    query_offsets = []
    expected = []
    for face, corners in enumerate(faces):
        for feature, spanned in feature_corners.items():
            feature_vertices = corners[spanned]
            normal = np.zeros(3)
            for triangle in faces:
                if not all(vertex in triangle for vertex in feature_vertices):
                    continue
                oriented_triangle = triangle
                if len(feature_vertices) == 1:
                    oriented_triangle = np.roll(triangle, -int(np.flatnonzero(triangle == feature_vertices[0])[0]))
                a, b, c = vertices[oriented_triangle]
                cross_edges = np.cross(b - a, c - a)
                weight = (
                    np.arctan2(np.linalg.norm(cross_edges), (b - a) @ (c - a)) if len(feature_vertices) == 1 else 1.0
                )
                normal += weight * cross_edges / np.linalg.norm(cross_edges)
            for offset in offsets:
                query_faces.append(face)
                query_features.append(int(feature))
                query_offsets.append(offset)
                expected.append(1.0 if normal @ offset >= 0 else -1.0)
    for vector_type, scalar_type in ((wp.vec3, wp.float32), (wp.vec3d, wp.float64)):
        transforms = [(1.0, 0.0)]
        if scalar_type == wp.float64:
            # These coordinates collapse, underflow, or overflow if evaluated in float32.
            transforms += [(1.0, 2.0**40), (1.0e-60, 0.0), (1.0e60, 0.0)]
        for scale, translation in transforms:
            output = wp.empty(len(expected), dtype=scalar_type, device=device)
            wp.launch(
                pseudonormal_kernel,
                len(expected),
                inputs=[
                    wp.array(vertices * scale + translation, dtype=vector_type, device=device),
                    indices,
                    neighbors,
                    wp.array(query_faces, dtype=int, device=device),
                    wp.array(query_features, dtype=int, device=device),
                    wp.array(query_offsets, dtype=vector_type, device=device),
                    output,
                ],
                device=device,
            )
            np.testing.assert_array_equal(output.numpy(), expected)


def test_pseudonormal_undefined(test, device):
    """Return NaN in both precisions when no pseudonormal can be formed."""
    for vector_type, scalar_type in ((wp.vec3, wp.float32), (wp.vec3d, wp.float64)):
        for vertices, faces, adjacency, feature in (
            # The adjacency length differs from the index length.
            ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], [], wp.geometry.TriangleFeature.FACE),
            # A collapsed face has a zero normal.
            ([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [0, 1, 2], [-1, -1, -1], wp.geometry.TriangleFeature.FACE),
            # The second face names itself as a neighbor, so the fan around vertex 0 never closes.
            (
                [[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0]],
                [0, 1, 2, 0, 2, 3],
                [-1, 1, -1, -1, 1, 0],
                wp.geometry.TriangleFeature.VERTEX_0,
            ),
            # The feature is not a TriangleFeature value.
            ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], [-1, -1, -1], 7),
            ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], [-1, -1, -1], -1),
        ):
            signs = wp.zeros(1, dtype=scalar_type, device=device)
            wp.launch(
                pseudonormal_kernel,
                1,
                inputs=[
                    wp.array(vertices, dtype=vector_type, device=device),
                    wp.array(faces, dtype=int, device=device),
                    wp.array(adjacency, dtype=int, device=device),
                    wp.array([0], dtype=int, device=device),
                    wp.array([int(feature)], dtype=int, device=device),
                    wp.array([[0, 0, 1]], dtype=vector_type, device=device),
                    signs,
                ],
                device=device,
            )
            np.testing.assert_array_equal(np.isnan(signs.numpy()), True)


def test_topology_sign_refit(test, device):
    """Preserve adjacency for point updates and explicitly rebuild it after index edits."""
    mesh = make_tetrahedron(device)
    positions = wp.array([[1.15, 1.2, 2.1], [0.1, 0.1, 0.1]], dtype=wp.vec3, device=device)
    valid = wp.empty(2, dtype=int, device=device)
    signs = wp.empty(2, device=device)
    closest = wp.empty(2, dtype=wp.vec3, device=device)
    # Warm up all kernels used inside the capture.
    mesh.refit(rebuild_topology=True)
    wp.launch(topology_query_kernel, 2, inputs=[mesh.id, positions, 10.0, valid, signs, closest], device=device)
    actual_adjacency = wp.empty(len(mesh.indices), dtype=int, device=device)
    wp.launch(read_adjacency_kernel, len(mesh.indices), inputs=[mesh.id, actual_adjacency], device=device)
    original_adjacency = actual_adjacency.numpy().copy()

    def rebuild_topology_and_query():
        mesh.refit(rebuild_topology=True)
        wp.launch(topology_query_kernel, 2, inputs=[mesh.id, positions, 10.0, valid, signs, closest], device=device)

    # Rebuilding the adjacency allocates, so capturing that refit on CUDA needs the
    # device's memory pool. Without the pool, the same steps run outside a capture.
    capture_refits = device.is_cpu or wp.is_mempool_enabled(device)
    if capture_refits:
        with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as topology_capture:
            rebuild_topology_and_query()
        with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as points_capture:
            mesh.refit()

    def refit_points():
        if capture_refits:
            wp.capture_launch(points_capture.graph)
        else:
            mesh.refit()

    # A different index array is rejected, and the error names the refit that this mesh needs.
    with test.assertRaisesRegex(AttributeError, r"refit\(rebuild_topology=True\)"):
        mesh.indices = wp.clone(mesh.indices)

    # Stage index edits to make an unintended adjacency rebuild observable.
    # Defer signed queries until the explicit topology rebuild below.
    mesh.indices.assign(mesh.indices.numpy().reshape(-1, 3)[[1, 0, 2, 3]].flatten())
    expected_adjacency = (
        wp.geometry.tri_tri_adjacency(mesh.indices.reshape((-1, 3)), vertex_count=4, return_neighbor_edge_indices=False)
        .numpy()
        .flatten()
    )
    test.assertFalse(np.array_equal(expected_adjacency, original_adjacency))
    refit_points()
    wp.launch(read_adjacency_kernel, len(mesh.indices), inputs=[mesh.id, actual_adjacency], device=device)
    np.testing.assert_array_equal(actual_adjacency.numpy(), original_adjacency)
    mesh.points = wp.array(mesh.points.numpy() + np.array([3, 0, 0]), dtype=wp.vec3, device=device)
    wp.launch(read_adjacency_kernel, len(mesh.indices), inputs=[mesh.id, actual_adjacency], device=device)
    np.testing.assert_array_equal(actual_adjacency.numpy(), original_adjacency)

    if capture_refits:
        wp.capture_launch(topology_capture.graph)
    else:
        rebuild_topology_and_query()
    np.testing.assert_array_equal(signs.numpy(), [1.0, 1.0])
    mesh.points.assign(mesh.points.numpy() - [3, 0, 0])
    refit_points()
    wp.launch(topology_query_kernel, 2, inputs=[mesh.id, positions, 10.0, valid, signs, closest], device=device)
    np.testing.assert_array_equal(signs.numpy(), [1.0, -1.0])
    wp.launch(read_adjacency_kernel, len(mesh.indices), inputs=[mesh.id, actual_adjacency], device=device)
    np.testing.assert_array_equal(actual_adjacency.numpy(), expected_adjacency)
    mesh.points = wp.array(mesh.points.numpy() + np.array([3, 0, 0]), dtype=wp.vec3, device=device)
    np.testing.assert_array_equal(query_mesh(mesh, positions.numpy())[1], [1.0, 1.0])
    if capture_refits:
        with tempfile.TemporaryDirectory() as directory:
            with suppress_native_error_output(), test.assertRaisesRegex(RuntimeError, r"wp\.Mesh\.refit\(\)"):
                wp.capture_save(topology_capture.graph, str(Path(directory) / "refit"))


def test_topology_sign_translated(test, device):
    """Keep the sign and the query radius when the mesh and the query point sit far from the origin."""
    vertices = np.array([[0, 0, 0], [4, -1, -3], [1, 3, -4], [0, 0, -4]], dtype=np.float64)
    indices = wp.array([0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2], dtype=int, device=device)
    # Inside the tetrahedron, about 0.036 from its surface. At 1e6 the float32 spacing is 0.0625,
    # so a closest point rounded in mesh coordinates would land on the query point.
    inside = np.array([[0.5, 0.25, -0.8125]])
    for shift in (0.0, 1.0e6):
        mesh = wp.Mesh(
            wp.array(vertices + shift, dtype=wp.vec3, device=device), indices, support_sign_normal_with_topology=True
        )
        valid, signs, _ = query_mesh(mesh, inside + shift)
        np.testing.assert_array_equal(valid, 1)
        np.testing.assert_array_equal(signs, -1.0)
        np.testing.assert_array_equal(query_mesh(mesh, inside + shift, 0.02)[0], 0)
        np.testing.assert_array_equal(query_mesh(mesh, inside + shift, 0.05)[0], 1)


def test_topology_sign_corner_order(test, device):
    """Return the same hits whichever corner of the closest triangle is listed first."""
    for vertices, point, miss_radius, hit_radius, closest in (
        # The closest feature is the vertex at the origin, about 1.56e-8 away. An offset formed from
        # a corner one unit away would round the displacement to zero.
        ([[1, 1, 0], [0, 0, 0], [-1, 1, 0]], [1.0e-8, -1.2e-8, 0], 1.4e-8, 1.7e-8, [0, 0, 0]),
        # The closest feature is the edge on the diagonal, about 1e-5 away, and the third corner is
        # far from it. The point lies inside the bounding box, so only the triangle test can reject it.
        (
            [[-1000, 1000, 0], [-1, -1, 0], [1, 1, 0]],
            [0.25 + 7.0e-6, 0.25 - 7.0e-6, 0],
            0.5e-5,
            2.0e-5,
            [0.25, 0.25, 0],
        ),
    ):
        points = wp.array(vertices, dtype=wp.vec3, device=device)
        # The closest point is evaluated from all three corners, so it is as accurate as the largest one.
        tolerance = 1.0e-6 * np.abs(vertices).max()
        for order in ([0, 1, 2], [1, 2, 0], [2, 0, 1]):
            mesh = wp.Mesh(points, wp.array(order, dtype=int, device=device), support_sign_normal_with_topology=True)
            np.testing.assert_array_equal(query_mesh(mesh, [point], miss_radius)[0], 0, err_msg=f"order {order}")
            valid, _, hit = query_mesh(mesh, [point], hit_radius)
            np.testing.assert_array_equal(valid, 1, err_msg=f"order {order}")
            np.testing.assert_allclose(hit, [closest], atol=tolerance, err_msg=f"order {order}")


def test_topology_sign_thin_and_radius(test, device):
    """Retain thin faces while respecting strict query radii and collapsed faces."""
    points = wp.array([[0, 0, 0], [1, 0, 0], [0, 1.0e-7, 0]], dtype=wp.vec3, device=device)
    indices = wp.array([0, 1, 2], dtype=int, device=device)
    mesh = wp.Mesh(points, indices, support_sign_normal_with_topology=True)
    valid, signs, closest = query_mesh(mesh, [[0.25, 2.5e-8, 1.0]], 2.0)
    np.testing.assert_array_equal(valid, 1)
    np.testing.assert_array_equal(signs, 1.0)
    np.testing.assert_allclose(closest, [[0.25, 2.5e-8, 0.0]], rtol=1e-5, atol=1e-12)
    for radius in (1.0, 0.0, -1.0):
        np.testing.assert_array_equal(query_mesh(mesh, [[0.25, 2.5e-8, 1.0]], radius)[0], 0)
    mesh.points.assign([[0, 0, 0], [1, 0, 0], [2, 0, 0]])
    mesh.refit()
    np.testing.assert_array_equal(query_mesh(mesh, [[0, 0, 1]])[0], 0)


def test_topology_sign_gradient(test, device):
    """Differentiate closest barycentrics in face, edge, and vertex regions."""
    mesh = wp.Mesh(
        wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=wp.vec3, device=device),
        wp.array([0, 1, 2], dtype=int, device=device),
        support_sign_normal_with_topology=True,
    )
    for position, expected in (([0.2, 0.3, 1], [1, -1, 0]), ([0.4, -1, 1], [1, 0, 0]), ([-1, -1, 1], [0, 0, 0])):
        point = wp.array([position], dtype=wp.vec3, device=device, requires_grad=True)
        weights = wp.zeros(1, device=device, requires_grad=True)
        with wp.Tape() as tape:
            wp.launch(topology_gradient_kernel, 1, inputs=[mesh.id, point, weights], device=device)
        tape.backward(weights)
        np.testing.assert_allclose(point.grad.numpy(), [expected], atol=1e-5)


def test_topology_sign_undefined(test, device):
    """Return the closest point with a NaN sign where the pseudonormal is undefined."""
    vertices = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=wp.vec3, device=device)
    # Two coincident faces with opposite orientations: their normals cancel on the shared edges.
    mesh = wp.Mesh(
        vertices, wp.array([0, 1, 2, 0, 2, 1], dtype=int, device=device), support_sign_normal_with_topology=True
    )
    valid, signs, closest, output = query_mesh_captured(mesh, [[0.5, -1.0, 0.0]])
    np.testing.assert_array_equal(valid, 1)
    np.testing.assert_array_equal(np.isnan(signs), True)
    np.testing.assert_allclose(closest, [[0.5, 0.0, 0.0]], atol=1e-6)
    assert_debug_only_message(test, "undefined sign at face", output)

    # A mesh built without topology support has no sign to return.
    mesh = wp.Mesh(vertices, wp.array([0, 1, 2], dtype=int, device=device))
    valid, _, _, output = query_mesh_captured(mesh, [[0.5, -1.0, 0.0]])
    np.testing.assert_array_equal(valid, 0)
    assert_debug_only_message(test, "requires support_sign_normal_with_topology=True", output)

    empty = wp.Mesh(vertices, wp.empty(0, dtype=int, device=device), support_sign_normal_with_topology=True)
    np.testing.assert_array_equal(query_mesh(empty, [[0, 0, 1]])[0], 0)


class TestMeshQueryPointTopology(unittest.TestCase):
    @unittest.skipIf(sys.platform == "win32", "The capture of kernel output is unreliable on Windows")
    def test_topology_sign_debug_messages(self):
        """Print a message for missing topology support and for a NaN sign in debug mode."""
        vertices = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=wp.vec3, device="cpu")
        for faces, support, message, expected_valid in (
            ([0, 1, 2], False, "requires support_sign_normal_with_topology=True", 0),
            ([0, 1, 2, 0, 2, 1], True, "undefined sign at face", 1),
        ):
            mesh = wp.Mesh(
                vertices, wp.array(faces, dtype=int, device="cpu"), support_sign_normal_with_topology=support
            )
            valid = wp.zeros(1, dtype=int, device="cpu")
            capture = StdOutCapture()
            capture.begin()
            try:
                wp.launch(
                    topology_query_debug_kernel, 1, inputs=[mesh.id, wp.vec3(0.5, -1.0, 0.0), valid], device="cpu"
                )
            finally:
                output = capture.end()
            self.assertEqual(valid.numpy()[0], expected_valid)
            self.assertIn(message, output)

    def test_topology_index_out_of_range(self):
        """Reject an out-of-range index before building adjacency from the indices."""
        points = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=wp.vec3, device="cpu")
        with suppress_native_error_output():
            with self.assertRaisesRegex(RuntimeError, r"Failed to create mesh: .*index 4 at position 11 .*\[0, 4\)"):
                wp.Mesh(
                    points,
                    wp.array([0, 2, 1, 0, 3, 2, 0, 1, 3, 1, 2, 4], dtype=int, device="cpu"),
                    support_sign_normal_with_topology=True,
                )

        mesh = make_tetrahedron("cpu")
        adjacency = wp.empty(len(mesh.indices), dtype=int, device="cpu")
        wp.launch(read_adjacency_kernel, len(adjacency), inputs=[mesh.id, adjacency], device="cpu")
        expected = adjacency.numpy().copy()
        # Swap the first two faces, which changes the adjacency, and put the last index out of range.
        mesh.indices.assign([0, 3, 2, 0, 2, 1, 0, 1, 3, 1, 2, 4])
        with suppress_native_error_output():
            with self.assertRaisesRegex(RuntimeError, r"Failed to refit mesh: .*index 4 at position 11 .*\[0, 4\)"):
                mesh.refit(rebuild_topology=True)
        # The adjacency is not rebuilt from indices that the refit rejected.
        wp.launch(read_adjacency_kernel, len(adjacency), inputs=[mesh.id, adjacency], device="cpu")
        np.testing.assert_array_equal(adjacency.numpy(), expected)

    def test_pseudonormal_callback_cache(self):
        """Invalidate cached queries when only their pseudonormal callback changes."""
        wrapper = inspect.getsource(wp.geometry.mesh_query_point_sign_normal_with_topology.func)
        callback = textwrap.dedent("""\
            import sys
            import numpy as np
            import warp as wp
            wp.config.enable_cuda = False

            @wp.func
            def pseudonormal_sign(
                points: wp.array[wp.vec3], indices: wp.array[int], neighbors: wp.array[int],
                face: int, feature: int, offset: wp.vec3,
            ):
                return SIGN
            """)
        query = textwrap.dedent("""\
            @wp.kernel
            def callback_query_kernel(mesh: wp.handle, signs: wp.array[float]):
                signs[0] = mesh_query_point_sign_normal_with_topology(mesh, wp.vec3(0, 0, 1), 10.0).sign

            points = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=wp.vec3, device="cpu")
            indices = wp.array([0, 1, 2], dtype=int, device="cpu")
            mesh = wp.Mesh(points, indices, support_sign_normal_with_topology=True)
            signs = wp.empty(1, device="cpu")
            wp.launch(callback_query_kernel, 1, inputs=[mesh.id, signs], device="cpu")
            np.testing.assert_array_equal(signs.numpy(), [float(sys.argv[1])])
            """)
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "callback_query.py"
            for sign in (1.0, -1.0):
                script.write_text(callback.replace("SIGN", repr(sign)) + "\n" + wrapper + "\n" + query)
                result = subprocess.run(
                    [sys.executable, str(script), str(sign)], capture_output=True, text=True, timeout=60, check=False
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


for test_function in (
    test_topology_sign_tetrahedron,
    test_topology_sign_fans,
    test_pseudonormal_precision,
    test_pseudonormal_undefined,
    test_topology_sign_refit,
    test_topology_sign_translated,
    test_topology_sign_corner_order,
    test_topology_sign_thin_and_radius,
    test_topology_sign_gradient,
    test_topology_sign_undefined,
):
    add_function_test(
        TestMeshQueryPointTopology,
        test_function.__name__,
        test_function,
        devices=get_test_devices(),
        # Kernels compiled in debug mode print for an undefined sign; the test checks the output itself.
        check_output=test_function is not test_topology_sign_undefined,
    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
