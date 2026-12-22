# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate pseudonormals using the incidence of the selected closest feature."""

from typing import Any

import warp as wp
from warp._src.geometry.closest import TriangleFeature


@wp.func
def _face_normal(points: wp.array[Any], indices: wp.array[int], face: int):
    a = points[indices[3 * face]]
    b = points[indices[3 * face + 1]]
    c = points[indices[3 * face + 2]]
    return wp.normalize(wp.cross(b - a, c - a))


@wp.func
def _pseudonormal_sign(
    points: wp.array[Any],
    indices: wp.array[int],
    triangle_neighbors: wp.array[int],
    face: int,
    feature: int,
    offset: Any,
):
    zero = type(offset[0])(0.0)
    if triangle_neighbors.shape[0] != indices.shape[0]:
        return type(offset[0])(wp.nan)
    # Any other feature value leaves the normal at zero, which is reported as NaN below.
    normal = type(offset)(zero)
    if feature == TriangleFeature.FACE:
        normal = _face_normal(points, indices, face)
    elif feature >= TriangleFeature.EDGE_01 and feature <= TriangleFeature.EDGE_12:
        # The adjacency is indexed by the corner opposite the edge: 2 for EDGE_01, 1 for EDGE_02, 0 for EDGE_12.
        edge = TriangleFeature.EDGE_12 - feature
        normal = _face_normal(points, indices, face)
        neighbor = triangle_neighbors[3 * face + edge]
        if neighbor >= 0:
            normal += _face_normal(points, indices, neighbor)
    elif feature >= TriangleFeature.VERTEX_0 and feature <= TriangleFeature.VERTEX_2:
        corner = feature
        vertex = indices[3 * face + corner]
        current = face
        previous = int(-1)
        first_edge = (corner + 1) % 3
        other_edge = (corner + 2) % 3
        reversed_fan = bool(False)
        # A manifold vertex is a cycle or a path. For a path, visit both sides
        # of the starting triangle without counting the starting face twice.
        for step in range(indices.shape[0] // 3):
            local = int(0)
            if indices[3 * current + 1] == vertex:
                local = 1
            elif indices[3 * current + 2] == vertex:
                local = 2
            a = points[vertex]
            b = points[indices[3 * current + (local + 1) % 3]]
            c = points[indices[3 * current + (local + 2) % 3]]
            ab = b - a
            ac = c - a
            cross_edges = wp.cross(ab, ac)
            angle = wp.atan2(wp.length(cross_edges), wp.dot(ab, ac))
            normal += angle * wp.normalize(cross_edges)

            next_face = triangle_neighbors[3 * current + (local + 1) % 3]
            if current != face and next_face == previous:
                next_face = triangle_neighbors[3 * current + (local + 2) % 3]
            if current == face:
                next_face = triangle_neighbors[3 * face + first_edge]
            if next_face == face:
                break
            previous = current
            current = next_face
            if current == -1:
                if reversed_fan:
                    break
                reversed_fan = True
                previous = face
                current = triangle_neighbors[3 * face + other_edge]
                if current == -1:
                    break
            if step == indices.shape[0] // 3 - 1:
                # the fan did not close: the adjacency does not describe a manifold vertex
                return type(offset[0])(wp.nan)

    if not wp.isfinite(normal) or wp.length_sq(normal) == zero:
        return type(offset[0])(wp.nan)
    return wp.where(wp.dot(normal, offset) >= zero, type(offset[0])(1.0), type(offset[0])(-1.0))


@wp.func
def pseudonormal_sign(
    points: wp.array[wp.vec3],
    indices: wp.array[int],
    triangle_neighbors: wp.array[int],
    face: int,
    feature: int,
    offset: wp.vec3,
) -> float:
    """Classify a point using the pseudonormal of its closest mesh feature.

    ``feature`` names the part of ``face`` that holds the closest point: one of
    its vertices, one of its edges, or its interior. The sign is taken from the
    normals of the faces that share that feature: the face itself, the two
    faces of an edge, or every face around a vertex, weighted by its corner
    angle. No geometric epsilon is used.

    Triangles must be consistently oriented and vertex- and edge-manifold. The
    positive side is the one the face normals point to. Inside/outside
    classification therefore requires a closed, nonintersecting surface whose
    faces are wound counterclockwise when seen from outside; a mesh wound the
    other way gives the opposite signs. On an open surface the result describes
    the local oriented side.

    Use either ``vec3`` or ``vec3d`` consistently for positions and offset.
    Arithmetic and the returned scalar use the corresponding
    precision. Double precision requires a caller-supplied closest feature;
    :class:`warp.Mesh` queries use single precision.

    Args:
        points: Vertex positions as a one-dimensional array of ``vec3`` or
            ``vec3d`` values.
        indices: Flattened triangle vertex indices, with three ``int32`` values
            per face. Each index must refer to a vertex in ``points``.
        triangle_neighbors: Flattened ``int32`` triangle adjacency with the
            same length as ``indices``, as returned by
            ``wp.geometry.tri_tri_adjacency(indices.reshape((-1, 3)), vertex_count=len(points), return_neighbor_edge_indices=False).flatten()``.
            Entry ``3 * f + c`` is the face across the edge opposite
            corner ``c`` of face ``f``, or -1 at a boundary.
        face: Index of the closest triangle, in ``[0, len(indices) // 3)``.
        feature: Feature of ``face`` that holds the closest point, as a
            :class:`warp.geometry.TriangleFeature` value.
            :func:`warp.geometry.closest_point_point_tri` returns it when given
            the query point and the three vertices of ``face`` in the order of
            ``indices``.
        offset: Query point minus the closest point, in mesh coordinates,
            with the same vector type as ``points``.

    Returns:
        ``-1.0`` on the inside and ``1.0`` on the outside, including a zero dot
        product. Returns NaN if the pseudonormal is undefined, ``feature`` is
        not a :class:`warp.geometry.TriangleFeature` value, the adjacency and
        index lengths differ, or the adjacency fan cannot be traversed. The
        return type is ``float32`` for ``vec3`` inputs and
        ``float64`` for ``vec3d`` inputs. The sign is not differentiable.

    Example:

        .. testcode::

            import warp.geometry

            @wp.kernel
            def classify_face_side(
                points: wp.array[wp.vec3], indices: wp.array[int],
                neighbors: wp.array[int], query: wp.vec3, signs: wp.array[float],
            ):
                v0 = points[indices[0]]
                v1 = points[indices[1]]
                v2 = points[indices[2]]
                bary, distance_squared, feature = wp.geometry.closest_point_point_tri(query, v0, v1, v2)
                closest = v0 + (bary[0] * (v1 - v0) + bary[1] * (v2 - v0))
                signs[0] = wp.geometry.pseudonormal_sign(points, indices, neighbors, 0, feature, query - closest)

            vertices = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=wp.vec3)
            faces = wp.array([0, 1, 2], dtype=wp.int32)
            neighbors = wp.geometry.tri_tri_adjacency(
                faces.reshape((-1, 3)), vertex_count=3, return_neighbor_edge_indices=False
            ).flatten()
            signs = wp.zeros(1)
            wp.launch(classify_face_side, 1, inputs=[vertices, faces, neighbors, wp.vec3(0.25, 0.25, 1.0), signs])
            print(signs.numpy())

        .. testoutput::

            [1.]
    """
    return _pseudonormal_sign(points, indices, triangle_neighbors, face, feature, offset)


@wp.func
def pseudonormal_sign(
    points: wp.array[wp.vec3d],
    indices: wp.array[int],
    triangle_neighbors: wp.array[int],
    face: int,
    feature: int,
    offset: wp.vec3d,
) -> wp.float64:
    """Classify a point using the pseudonormal of its closest mesh feature, in double precision.

    See the ``wp.geometry.pseudonormal_sign(points, indices, triangle_neighbors, face, feature, wp.vec3(...))``
    overload, which takes a ``wp.array[wp.vec3]`` of positions, for the mesh
    requirements and a usage example.

    Args:
        points: Vertex positions as a one-dimensional array of ``vec3d`` values.
        indices: Flattened triangle vertex indices, with three ``int32`` values
            per face. Each index must refer to a vertex in ``points``.
        triangle_neighbors: Flattened ``int32`` triangle adjacency with the
            same length as ``indices``, as returned by
            ``wp.geometry.tri_tri_adjacency(indices.reshape((-1, 3)), vertex_count=len(points), return_neighbor_edge_indices=False).flatten()``.
            Entry ``3 * f + c`` is the face across the edge opposite
            corner ``c`` of face ``f``, or -1 at a boundary.
        face: Index of the closest triangle, in ``[0, len(indices) // 3)``.
        feature: Feature of ``face`` that holds the closest point, as a
            :class:`warp.geometry.TriangleFeature` value.
            :func:`warp.geometry.closest_point_point_tri` returns it when given
            the query point and the three vertices of ``face`` in the order of
            ``indices``.
        offset: Query point minus the closest point, in mesh coordinates, as a
            ``vec3d``.

    Returns:
        ``-1.0`` on the inside and ``1.0`` on the outside, as a ``float64``,
        including a zero dot product. Returns NaN if the pseudonormal is
        undefined, ``feature`` is not a :class:`warp.geometry.TriangleFeature`
        value, the adjacency and index lengths differ, or the adjacency fan
        cannot be traversed. The sign is not differentiable.
    """
    return _pseudonormal_sign(points, indices, triangle_neighbors, face, feature, offset)


@wp.func
def mesh_query_point_sign_normal_with_topology(id: wp.uint64, point: wp.vec3, max_dist: float):
    """Find the closest point and classify its side using mesh topology.

    The mesh must be constructed with ``support_sign_normal_with_topology=True``.
    Triangles must be consistently oriented, vertex- and edge-manifold, with shared
    vertices represented by shared indices. A mesh whose triangles do not share
    vertex indices (a triangle soup) gives incorrect signs without a diagnostic;
    weld its vertices first. Inside/outside classification requires a closed,
    non-self-intersecting surface whose faces are wound counterclockwise when
    seen from outside; a mesh wound the other way gives the opposite signs.
    Open surfaces give a local side.
    Triangles with zero computed squared area are excluded from the search.

    The closest feature selects its incident face normals without a geometric
    epsilon. Normals and vertex angles are evaluated at query time. Call
    :meth:`warp.Mesh.refit` after editing points, and with
    ``rebuild_topology=True`` after editing indices. Floating-point
    degeneracies and nearly equal distances can still affect classification.
    Sliver triangles can cause cancellation in the single-precision closest-feature
    calculation and produce incorrect signs, even on otherwise valid closed meshes.
    Gradients of the barycentric coordinates with respect to ``point`` are
    supported away from feature transitions; the sign is discrete.

    Args:
        id: Mesh identifier.
        point: Query point in the mesh's local space.
        max_dist: Strict upper bound on the distance to the closest point.

    Returns:
        A :class:`warp.MeshQueryPoint`. ``result`` is true when a face is strictly
        closer than ``max_dist``. ``face``, ``u`` and ``v`` then identify the closest
        point, as for :func:`warp.mesh_query_point_no_sign`. ``sign`` is -1 inside
        and +1 outside (including a zero dot product), or NaN when the pseudonormal
        of the closest feature is undefined or the stored adjacency cannot be
        traversed. A mesh built without topology support, a nonpositive radius and
        an empty mesh return ``result=False``. Kernels compiled in debug mode print
        a message for a mesh without topology support and for a NaN sign.

    Example:

        .. testcode::

            import warp.geometry

            @wp.kernel
            def classify_topology(mesh_id: wp.handle, signs: wp.array[float]):
                query = wp.geometry.mesh_query_point_sign_normal_with_topology(
                    mesh_id, wp.vec3(0.1, 0.1, 0.1), 10.0
                )
                signs[0] = query.sign

            points = wp.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1]], dtype=wp.vec3)
            indices = wp.array([0,2,1, 0,3,2, 0,1,3, 1,2,3], dtype=wp.int32)
            mesh = wp.Mesh(points, indices, support_sign_normal_with_topology=True)
            signs = wp.zeros(1)
            wp.launch(classify_topology, 1, inputs=[mesh.id, signs])
            print(signs.numpy())

        .. testoutput::

            [-1.]"""
    # Bind the callable locally so its implementation participates in the kernel cache key.
    pseudonormal_callback = pseudonormal_sign
    return wp._mesh_query_point_sign_normal_with_topology(id, point, max_dist, pseudonormal_callback)


wp._src.context.register_api_function(pseudonormal_sign, module="warp.geometry", differentiable=False)
wp._src.context.register_api_function(mesh_query_point_sign_normal_with_topology, module="warp.geometry")
