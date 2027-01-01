# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
import platform
import unittest
from unittest.mock import patch

import numpy as np

import warp as wp
import warp.fem as fem
from warp._src.fem import utils as fem_utils
from warp._src.fem.geometry.closest_point import project_on_tet_at_origin, project_on_tri_at_origin
from warp.fem import Coords, Domain, Sample, integrand, make_free_sample
from warp.fem.utils import grid_to_hexes, grid_to_quads, grid_to_tets, grid_to_tris
from warp.tests.unittest_utils import *


class _CacheIdentityHexmesh(fem.Hexmesh):
    """Provide an isolated evaluator-cache namespace for cache identity tests."""


def _gen_trimesh(Nx, Ny):
    x = np.linspace(0.0, 1.0, Nx + 1)
    y = np.linspace(0.0, 1.0, Ny + 1)

    positions = np.transpose(np.meshgrid(x, y, indexing="ij"), axes=(1, 2, 0)).reshape(-1, 2)

    vidx = grid_to_tris(Nx, Ny)

    return wp.array(positions, dtype=wp.vec2), wp.array(vidx, dtype=int)


def _gen_quadmesh(N):
    x = np.linspace(0.0, 1.0, N + 1)
    y = np.linspace(0.0, 1.0, N + 1)

    positions = np.transpose(np.meshgrid(x, y, indexing="ij"), axes=(1, 2, 0)).reshape(-1, 2)

    vidx = grid_to_quads(N, N)

    return wp.array(positions, dtype=wp.vec2), wp.array(vidx, dtype=int)


def _gen_tetmesh(Nx, Ny, Nz):
    x = np.linspace(0.0, 1.0, Nx + 1)
    y = np.linspace(0.0, 1.0, Ny + 1)
    z = np.linspace(0.0, 1.0, Nz + 1)

    positions = np.transpose(np.meshgrid(x, y, z, indexing="ij"), axes=(1, 2, 3, 0)).reshape(-1, 3)

    vidx = grid_to_tets(Nx, Ny, Nz)

    return wp.array(positions, dtype=wp.vec3), wp.array(vidx, dtype=int)


def _gen_hexmesh(N):
    x = np.linspace(0.0, 1.0, N + 1)
    y = np.linspace(0.0, 1.0, N + 1)
    z = np.linspace(0.0, 1.0, N + 1)

    positions = np.transpose(np.meshgrid(x, y, z, indexing="ij"), axes=(1, 2, 3, 0)).reshape(-1, 3)

    vidx = grid_to_hexes(N, N, N)

    return wp.array(positions, dtype=wp.vec3), wp.array(vidx, dtype=int)


@fem.integrand(kernel_options={"enable_backward": False})
def _test_geo_cells(
    s: fem.Sample,
    domain: fem.Domain,
    cell_measures: wp.array[float],
):
    wp.atomic_add(cell_measures, s.element_index, fem.measure(domain, s) * s.qp_weight)


@fem.integrand(kernel_options={"enable_backward": False})
def _cell_position(s: fem.Sample, domain: fem.Domain):
    return domain(s)


@fem.integrand(kernel_options={"enable_backward": False, "max_unroll": 2})
def _test_cell_lookup(s: fem.Sample, domain: fem.Domain, cell_filter: wp.array[int]):
    pos = domain(s)

    s_guess = fem.lookup(domain, pos, s)
    wp.expect_eq(s_guess.element_index, s.element_index)
    wp.expect_near(domain(s_guess), pos, 0.001)

    s_noguess = fem.lookup(domain, pos)
    wp.expect_eq(s_noguess.element_index, s.element_index)
    wp.expect_near(domain(s_noguess), pos, 0.001)

    # Filtered lookup
    max_dist = 10.0
    filter_target = 1
    s_filter = fem.lookup(domain, pos, max_dist, cell_filter, filter_target)
    wp.expect_eq(s_filter.element_index, 0)

    if s.element_index != 0:
        # test closest point optimality
        pos_f = domain(s_filter)
        pos_f += 0.1 * (pos - pos_f)
        coord_proj, _sq_dist = fem.element_closest_point(domain, s_filter.element_index, pos_f)
        wp.expect_near(coord_proj, s_filter.element_coords, 0.001)

    # test that extrapolated coordinates yield back correct position
    s_filter.element_coords = fem.element_coordinates(domain, s_filter.element_index, pos)
    wp.expect_near(domain(s_filter), pos, 0.001)


@fem.integrand(kernel_options={"enable_backward": False, "max_unroll": 1})
def _test_guess_lookup_radius(s: fem.Sample, domain: fem.Domain):
    pos = domain(s)
    pos[0] += 2.0

    s_guess = fem.lookup(domain, pos, s)
    wp.expect_neq(s_guess.element_index, fem.NULL_ELEMENT_INDEX)


@fem.integrand(kernel_options={"enable_backward": False, "max_unroll": 1})
def _nanogrid_nearby_lookup_indices(
    s: fem.Sample,
    domain: fem.Domain,
    pos: wp.vec3,
    cell_filter: wp.array[int],
    filter_target: int,
):
    """Return nearby-cell indices from each lookup overload for comparison."""
    lookup = fem.lookup(domain, pos, 0.25)
    filtered = fem.lookup(domain, pos, 0.25, cell_filter, filter_target)
    guessed = fem.lookup(domain, pos, s)
    explicit_env = fem.lookup(domain, pos, 0.25, 0)
    return wp.vec4i(lookup.element_index, filtered.element_index, guessed.element_index, explicit_env.element_index)


@fem.integrand(kernel_options={"enable_backward": False, "max_unroll": 1})
def _test_geo_sides(
    s: fem.Sample,
    domain: fem.Domain,
    ref_measure: float,
    cell_center: fem.Coords,
    side_measures: wp.array[float],
):
    side_index = s.element_index
    coords = s.element_coords

    cells = fem.cells(domain)

    inner_s = fem.to_inner_cell(domain, s)
    outer_s = fem.to_outer_cell(domain, s)

    pos_side = domain(s)
    pos_inner = cells(inner_s)
    pos_outer = cells(outer_s)

    for k in range(type(pos_side).length):
        wp.expect_near(pos_side[k], pos_inner[k], 0.0001)
        wp.expect_near(pos_side[k], pos_outer[k], 0.0001)

    inner_side_s = fem.to_cell_side(domain, inner_s, side_index)
    outer_side_s = fem.to_cell_side(domain, outer_s, side_index)

    wp.expect_near(coords, inner_side_s.element_coords, 0.0001)
    wp.expect_near(coords, outer_side_s.element_coords, 0.0001)
    wp.expect_near(coords, fem.element_coordinates(domain, side_index, pos_side), 0.001)

    # The inner cell center lies off the side, so its closest point on the side is at a
    # positive world-space distance, no farther than the current side point
    center_pos = cells(fem.make_free_sample(inner_s.element_index, cell_center))
    proj_coords, proj_dist_sq = fem.element_closest_point(domain, side_index, center_pos)
    proj_pos = domain(fem.make_free_sample(side_index, proj_coords))
    wp.expect_near(proj_dist_sq, wp.length_sq(center_pos - proj_pos), 0.0001)
    wp.expect_eq(proj_dist_sq > 0.0, True)
    wp.expect_eq(proj_dist_sq <= wp.length_sq(center_pos - pos_side) + 0.0001, True)

    area = fem.measure(domain, s)
    wp.atomic_add(side_measures, side_index, area * s.qp_weight)

    F = fem.deformation_gradient(domain, s)
    F_det = fem.Geometry._element_measure(F)
    wp.expect_near(F_det * ref_measure, area)


@fem.integrand(kernel_options={"enable_backward": False, "max_unroll": 1})
def _test_side_normals(
    s: fem.Sample,
    domain: fem.Domain,
):
    # test consistency of side normal, measure, and deformation gradient
    F = fem.deformation_gradient(domain, s)

    nor = fem.normal(domain, s)
    F_cross = fem.Geometry._element_normal(F)

    for k in range(type(nor).length):
        wp.expect_near(F_cross[k], nor[k], 0.0001)


def _launch_test_geometry_kernel(geo: fem.Geometry, device):
    cell_measures = wp.zeros(dtype=float, device=device, shape=geo.cell_count())
    cell_quadrature = fem.RegularQuadrature(fem.Cells(geo), order=2)

    side_measures = wp.zeros(dtype=float, device=device, shape=geo.side_count())
    side_quadrature = fem.RegularQuadrature(fem.Sides(geo), order=2)

    with wp.ScopedDevice(device):
        fem.interpolate(_test_geo_cells, at=cell_quadrature, values={"cell_measures": cell_measures})

        cell_filter = np.zeros(geo.cell_count(), dtype=int)
        cell_filter[0] = 1
        cell_filter = wp.array(cell_filter, dtype=int)
        fem.interpolate(_test_cell_lookup, at=cell_quadrature, values={"cell_filter": cell_filter})

        fem.interpolate(
            _test_geo_sides,
            at=side_quadrature,
            values={
                "side_measures": side_measures,
                "ref_measure": geo.reference_side().prototype.measure(),
                "cell_center": fem.Coords(*geo.reference_cell().prototype.center()),
            },
        )

        if geo.side_normal is not None:
            fem.interpolate(_test_side_normals, at=side_quadrature)

    return side_measures, cell_measures


def test_grid_2d(test, device):
    N = 3

    geo = fem.Grid2D(res=wp.vec2i(N))

    test.assertEqual(geo.cell_count(), N**2)
    test.assertEqual(geo.vertex_count(), (N + 1) ** 2)
    test.assertEqual(geo.side_count(), 2 * (N + 1) * N)
    test.assertEqual(geo.boundary_side_count(), 4 * N)

    side_measures, cell_measures = _launch_test_geometry_kernel(geo, device)

    assert_np_equal(side_measures.numpy(), np.full(side_measures.shape, 1.0 / (N)), tol=1.0e-4)
    assert_np_equal(cell_measures.numpy(), np.full(cell_measures.shape, 1.0 / (N**2)), tol=1.0e-4)


def test_triangle_mesh(test, device):
    N = 3

    with wp.ScopedDevice(device):
        positions, tri_vidx = _gen_trimesh(N, N)

    geo = fem.Trimesh2D(tri_vertex_indices=tri_vidx, positions=positions, build_bvh=True)

    test.assertEqual(geo.cell_count(), 2 * (N) ** 2)
    test.assertEqual(geo.vertex_count(), (N + 1) ** 2)
    test.assertEqual(geo.side_count(), 2 * (N + 1) * N + (N**2))
    test.assertEqual(geo.boundary_side_count(), 4 * N)

    side_measures, cell_measures = _launch_test_geometry_kernel(geo, device)

    assert_np_equal(cell_measures.numpy(), np.full(cell_measures.shape, 0.5 / (N**2)), tol=1.0e-4)
    test.assertAlmostEqual(np.sum(side_measures.numpy()), 2 * (N + 1) + N * math.sqrt(2.0), places=4)

    # 3d

    positions = positions.numpy()
    positions = np.hstack((positions, np.ones((positions.shape[0], 1))))
    positions = wp.array(positions, device=device, dtype=wp.vec3)

    geo = fem.Trimesh3D(tri_vertex_indices=tri_vidx, positions=positions, build_bvh=True)

    test.assertEqual(geo.cell_count(), 2 * (N) ** 2)
    test.assertEqual(geo.vertex_count(), (N + 1) ** 2)
    test.assertEqual(geo.side_count(), 2 * (N + 1) * N + (N**2))
    test.assertEqual(geo.boundary_side_count(), 4 * N)

    side_measures, cell_measures = _launch_test_geometry_kernel(geo, device)

    assert_np_equal(cell_measures.numpy(), np.full(cell_measures.shape, 0.5 / (N**2)), tol=1.0e-4)
    test.assertAlmostEqual(np.sum(side_measures.numpy()), 2 * (N + 1) + N * math.sqrt(2.0), places=4)


def test_mesh_rejects_invalid_vertex_indices(test, device):
    """Verify that mesh constructors reject out-of-range vertex indices."""
    mesh_cases = (
        ("Trimesh", fem.Trimesh2D, "tri_vertex_indices", wp.vec2, 3),
        ("Quadmesh", fem.Quadmesh2D, "quad_vertex_indices", wp.vec2, 4),
        ("Tetmesh", fem.Tetmesh, "tet_vertex_indices", wp.vec3, 4),
        ("Hexmesh", fem.Hexmesh, "hex_vertex_indices", wp.vec3, 8),
    )

    for mesh_name, mesh_type, index_arg_name, position_dtype, vertex_count in mesh_cases:
        positions = wp.zeros(vertex_count, dtype=position_dtype, device=device)
        for invalid_index in (-1, vertex_count, (1 << 31) - 2, fem.NULL_NODE_INDEX):
            vertex_indices = list(range(vertex_count))
            invalid_position = vertex_count - 1
            vertex_indices[invalid_position] = invalid_index
            connectivity = wp.array([vertex_indices], dtype=int, device=device)

            with test.subTest(mesh=mesh_name, invalid_index=invalid_index):
                with test.assertRaises(ValueError) as context:
                    mesh_type(**{index_arg_name: connectivity, "positions": positions})
                message = str(context.exception)
                test.assertIn(f"Vertex index {invalid_index}", message)
                test.assertIn(f"flattened array index {invalid_position}", message)
                test.assertIn(f"expected a value in [0, {vertex_count})", message)


def test_compress_node_indices_ignores_out_of_range_values(test, device):
    """Verify that node-index compression ignores invalid values without overrunning offsets."""
    backing_offsets = wp.full(12, -99, dtype=int, device=device)
    node_offsets = wp.array(ptr=backing_offsets.ptr, shape=(4,), dtype=int, device=device, copy=False)
    node_indices = wp.array([0, 1, 2, 3, 4, 5, -1], dtype=int, device=device)

    _, sorted_indices, unique_count, unique_indices = fem_utils.compress_node_indices(
        3, node_indices, node_offsets=node_offsets, return_unique_nodes=True
    )

    np.testing.assert_array_equal(node_offsets.numpy(), [0, 1, 2, 3])
    np.testing.assert_array_equal(backing_offsets.numpy()[4:], np.full(8, -99))
    test.assertEqual(unique_count.numpy()[0], 3)
    np.testing.assert_array_equal(unique_indices.numpy()[:3], [0, 1, 2])

    sorted_indices.release()
    unique_count.release()
    unique_indices.release()


def test_validate_indices_in_range_rejects_invalid_values(test, device):
    """Verify that generic index validation rejects values beyond the upper bound."""
    indices = wp.array([0, 2, 3], dtype=int, device=device)

    with test.assertRaisesRegex(
        ValueError,
        r"Particle index 3 at flattened array index 2 is out of bounds; expected a value in \[0, 3\)",
    ):
        fem_utils.validate_indices_in_range(3, indices, index_name="Particle")


def test_quad_mesh(test, device):
    N = 3

    with wp.ScopedDevice(device):
        positions, quad_vidx = _gen_quadmesh(N)

    geo = fem.Quadmesh2D(quad_vertex_indices=quad_vidx, positions=positions, build_bvh=True)

    test.assertEqual(geo.cell_count(), N**2)
    test.assertEqual(geo.vertex_count(), (N + 1) ** 2)
    test.assertEqual(geo.side_count(), 2 * (N + 1) * N)
    test.assertEqual(geo.boundary_side_count(), 4 * N)

    side_measures, cell_measures = _launch_test_geometry_kernel(geo, device)

    assert_np_equal(side_measures.numpy(), np.full(side_measures.shape, 1.0 / (N)), tol=1.0e-4)
    assert_np_equal(cell_measures.numpy(), np.full(cell_measures.shape, 1.0 / (N**2)), tol=1.0e-4)

    # 3d

    positions = positions.numpy()
    positions = np.hstack((positions, np.ones((positions.shape[0], 1))))
    positions = wp.array(positions, device=device, dtype=wp.vec3)

    geo = fem.Quadmesh3D(quad_vertex_indices=quad_vidx, positions=positions, build_bvh=True)

    test.assertEqual(geo.cell_count(), N**2)
    test.assertEqual(geo.vertex_count(), (N + 1) ** 2)
    test.assertEqual(geo.side_count(), 2 * (N + 1) * N)
    test.assertEqual(geo.boundary_side_count(), 4 * N)

    side_measures, cell_measures = _launch_test_geometry_kernel(geo, device)

    assert_np_equal(side_measures.numpy(), np.full(side_measures.shape, 1.0 / (N)), tol=1.0e-4)
    assert_np_equal(cell_measures.numpy(), np.full(cell_measures.shape, 1.0 / (N**2)), tol=1.0e-4)


def test_mesh_guess_lookup_radius(test, device):
    with wp.ScopedDevice(device):
        positions, tri_vidx = _gen_trimesh(1, 1)
        geo = fem.Trimesh2D(tri_vertex_indices=tri_vidx, positions=positions)
        geo.build_bvh(device)

        quadrature = fem.RegularQuadrature(fem.Cells(geo), order=1)
        fem.interpolate(_test_guess_lookup_radius, at=quadrature)


def test_grid_3d(test, device):
    N = 3

    geo = fem.Grid3D(res=wp.vec3i(N))

    test.assertEqual(geo.cell_count(), (N) ** 3)
    test.assertEqual(geo.vertex_count(), (N + 1) ** 3)
    test.assertEqual(geo.side_count(), 3 * (N + 1) * N**2)
    test.assertEqual(geo.boundary_side_count(), 6 * N * N)
    test.assertEqual(geo.edge_count(), 3 * N * (N + 1) ** 2)

    side_measures, cell_measures = _launch_test_geometry_kernel(geo, device)

    assert_np_equal(side_measures.numpy(), np.full(side_measures.shape, 1.0 / (N**2)), tol=1.0e-4)
    assert_np_equal(cell_measures.numpy(), np.full(cell_measures.shape, 1.0 / (N**3)), tol=1.0e-4)

    # Unequal, non-unit cell sizes, with query points beyond the side edges
    geo = fem.Grid3D(res=wp.vec3i(2, 3, 4), bounds_hi=wp.vec3(0.5, 0.9, 1.6))
    with wp.ScopedDevice(device):
        fem.interpolate(
            _test_side_closest_point_min,
            at=fem.RegularQuadrature(fem.Sides(geo), order=0),
            values={"offset": wp.vec3(0.3, -0.25, 0.45)},
        )


def test_tet_mesh(test, device):
    N = 3

    with wp.ScopedDevice(device):
        positions, tet_vidx = _gen_tetmesh(N, N, N)

    geo = fem.Tetmesh(tet_vertex_indices=tet_vidx, positions=positions, build_bvh=True)

    test.assertEqual(geo.cell_count(), 5 * (N) ** 3)
    test.assertEqual(geo.vertex_count(), (N + 1) ** 3)
    test.assertEqual(geo.side_count(), 6 * (N + 1) * N**2 + (N**3) * 4)
    test.assertEqual(geo.boundary_side_count(), 12 * N * N)
    test.assertEqual(geo.edge_count(), 3 * N * (N + 1) * (2 * N + 1))

    side_measures, cell_measures = _launch_test_geometry_kernel(geo, device)

    test.assertAlmostEqual(np.sum(cell_measures.numpy()), 1.0, places=4)
    test.assertAlmostEqual(np.sum(side_measures.numpy()), 0.5 * 6 * (N + 1) + N * 2 * math.sqrt(3.0), places=4)


def test_hex_mesh(test, device):
    N = 3

    with wp.ScopedDevice(device):
        positions, tet_vidx = _gen_hexmesh(N)

    geo = fem.Hexmesh(hex_vertex_indices=tet_vidx, positions=positions, build_bvh=True)

    test.assertEqual(geo.cell_count(), (N) ** 3)
    test.assertEqual(geo.vertex_count(), (N + 1) ** 3)
    test.assertEqual(geo.side_count(), 3 * (N + 1) * N**2)
    test.assertEqual(geo.boundary_side_count(), 6 * N * N)
    test.assertEqual(geo.edge_count(), 3 * N * (N + 1) ** 2)

    side_measures, cell_measures = _launch_test_geometry_kernel(geo, device)

    assert_np_equal(side_measures.numpy(), np.full(side_measures.shape, 1.0 / (N**2)), tol=1.0e-4)
    assert_np_equal(cell_measures.numpy(), np.full(cell_measures.shape, 1.0 / (N**3)), tol=1.0e-4)


def test_hex_mesh_evaluation_mode_identity(test, device):
    """Verify that Hexmesh evaluation modes do not share cached evaluators."""
    with wp.ScopedDevice(device):
        # Distort vertex 6 so the general trilinear center differs from the parallelepiped shortcut.
        positions = wp.array(
            [
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (1.0, 1.0, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, 0.0, 1.0),
                (1.0, 0.0, 1.0),
                (2.0, 2.0, 2.0),
                (0.0, 1.0, 1.0),
            ],
            dtype=wp.vec3,
            device=device,
        )
        vertex_indices = wp.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=int, device=device)

        # Prime the isolated cache namespace with the shortcut before constructing the general mesh.
        _CacheIdentityHexmesh(vertex_indices, positions, assume_parallelepiped_cells=True)
        general_mesh = _CacheIdentityHexmesh(vertex_indices, positions, assume_parallelepiped_cells=False)

        quadrature = fem.RegularQuadrature(fem.Cells(general_mesh), order=0)
        sampled_position = wp.empty(1, dtype=wp.vec3, device=device)
        fem.interpolate(_cell_position, dest=sampled_position, at=quadrature)

        np.testing.assert_allclose(sampled_position.numpy(), [[0.625, 0.625, 0.625]])


def test_nanogrid(test, device):
    N = 8

    points = wp.array([[0.5, 0.5, 0.5]], dtype=float, device=device)
    volume = wp.Volume.allocate_by_tiles(
        tile_points=points, voxel_size=1.0 / N, translation=(0.0, 0.0, 0.0), bg_value=None, device=device
    )

    geo = fem.Nanogrid(volume)

    test.assertEqual(geo.cell_count(), (N) ** 3)
    test.assertEqual(geo.vertex_count(), (N + 1) ** 3)
    test.assertEqual(geo.side_count(), 3 * (N + 1) * N**2)
    test.assertEqual(geo.boundary_side_count(), 6 * N * N)
    test.assertEqual(geo.edge_count(), 3 * N * (N + 1) ** 2)

    side_measures, cell_measures = _launch_test_geometry_kernel(geo, device)

    assert_np_equal(side_measures.numpy(), np.full(side_measures.shape, 1.0 / (N**2)), tol=1.0e-4)
    assert_np_equal(cell_measures.numpy(), np.full(cell_measures.shape, 1.0 / (N**3)), tol=1.0e-4)


@fem.integrand
def _expect_local_min(domain: fem.Domain, element_index: int, pos: wp.vec3, coords: fem.Coords, dist_sq: float):
    # Nearby points of the element, including clamped ones on its boundary, are no closer
    h = 0.05
    tol = 1.0e-4 * dist_sq
    for a in range(-1, 2):
        for b in range(-1, 2):
            for c in range(-1, 2):
                delta = wp.vec3(float(a), float(b), float(c)) * h
                if coords[2] == 0.0 and c == 0:
                    delta[2] = 0.0
                pert = wp.min(wp.max(coords + delta, wp.vec3(0.0)), wp.vec3(1.0))
                pert_dist_sq = wp.length_sq(pos - domain(fem.make_free_sample(element_index, pert)))
                wp.expect_eq(pert_dist_sq >= dist_sq - tol, True)


@fem.integrand(kernel_options={"enable_backward": False, "max_unroll": 1})
def _test_cell_closest_point_min(s: fem.Sample, domain: fem.Domain, cell_ids: wp.array[int], offset: wp.vec3):
    pos = domain(s) + offset
    coords, dist_sq = fem.element_closest_point(domain, s.element_index, pos)
    wp.expect_near(dist_sq, wp.length_sq(pos - domain(fem.make_free_sample(s.element_index, coords))), 1.0e-6)
    _expect_local_min(domain, s.element_index, pos, coords, dist_sq)

    # Restricting the lookup to this cell exercises its closest-point search
    s_lookup = fem.lookup(domain, pos, 10.0, cell_ids, s.element_index)
    wp.expect_eq(s_lookup.element_index, s.element_index)
    wp.expect_near(s_lookup.element_coords, coords, 1.0e-3)

    # An unrestricted lookup finds the closest of all cells, even when that cell is barely within max_dist
    min_dist_sq = dist_sq
    for cell in range(cell_ids.shape[0]):
        _, cell_dist_sq = fem.element_closest_point(domain, cell, pos)
        min_dist_sq = wp.min(min_dist_sq, cell_dist_sq)
    s_any = fem.lookup(domain, pos, 1.05 * wp.sqrt(min_dist_sq) + 1.0e-4)
    wp.expect_neq(s_any.element_index, fem.NULL_ELEMENT_INDEX)
    if s_any.element_index != fem.NULL_ELEMENT_INDEX:
        _, any_dist_sq = fem.element_closest_point(domain, s_any.element_index, pos)
        wp.expect_eq(any_dist_sq <= min_dist_sq * 1.0001 + 1.0e-8, True)


@fem.integrand(kernel_options={"enable_backward": False, "max_unroll": 1})
def _test_side_closest_point_min(s: fem.Sample, domain: fem.Domain, offset: wp.vec3):
    pos = domain(s) + offset
    coords, dist_sq = fem.element_closest_point(domain, s.element_index, pos)
    wp.expect_near(dist_sq, wp.length_sq(pos - domain(fem.make_free_sample(s.element_index, coords))), 1.0e-6)
    wp.expect_eq(coords[2], 0.0)
    _expect_local_min(domain, s.element_index, pos, coords, dist_sq)


def test_nanogrid_sheared_closest_point(test, device):
    """Closest points on cells and sides of a sheared Nanogrid are true minimizers, including for lookups."""

    def make_geo(transform):
        tiles = wp.array([[0, 0, 0]], dtype=wp.vec3i, device=device)
        volume = wp.Volume.allocate_by_tiles(tile_points=tiles, transform=transform, bg_value=None, device=device)
        return fem.Nanogrid(volume)

    c, s = np.cos(0.5), np.sin(0.5)
    rotated = make_geo(np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.diag([0.1, 0.15, 0.125]))
    test.assertNotIn("sheared", rotated.name)

    # Shear between two short axes is detected next to a much longer one
    stretched = make_geo(np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2000.0]]) * 0.01)
    test.assertIn("sheared", stretched.name)

    geo = make_geo(np.array([[1.0, 0.6, 0.0], [0.0, 1.0, 0.3], [0.0, 0.0, 1.0]]) * 0.125)
    test.assertIn("sheared", geo.name)

    offset = wp.vec3(0.25, -0.125, 0.1875)
    cell_ids = wp.array(np.arange(geo.cell_count()), dtype=int, device=device)
    with wp.ScopedDevice(device):
        fem.interpolate(
            _test_cell_closest_point_min,
            at=fem.RegularQuadrature(fem.Cells(geo), order=0),
            values={"cell_ids": cell_ids, "offset": offset},
        )
        fem.interpolate(
            _test_side_closest_point_min,
            at=fem.RegularQuadrature(fem.Sides(geo), order=0),
            values={"offset": offset},
        )


@wp.kernel
def _nanogrid_volume_counts(cell_grid: wp.uint64, vertex_grid: wp.uint64, counts: wp.array[wp.int32]):
    counts[0] = wp.volume_voxel_count(cell_grid)
    counts[1] = wp.volume_voxel_count(vertex_grid)


def _make_capturable_nanogrid_spaces(geo):
    return {
        "q1": fem.make_polynomial_space(geo, degree=1),
        "q2": fem.make_polynomial_space(geo, degree=2),
        "q3": fem.make_polynomial_space(geo, degree=3),
        "b2": fem.make_polynomial_space(geo, degree=2, element_basis=fem.ElementBasis.BSPLINE),
        "b3": fem.make_polynomial_space(geo, degree=3, element_basis=fem.ElementBasis.BSPLINE),
        "s2": fem.make_polynomial_space(geo, degree=2, element_basis=fem.ElementBasis.SERENDIPITY),
        "d0": fem.make_polynomial_space(geo, degree=0, discontinuous=True),
    }


def _assert_capturable_nanogrid_spaces(test, geo, spaces):
    expected_node_counts = {"q1": 32, "q2": 108, "q3": 256, "b2": 256, "b3": 256, "s2": 80, "d0": 4}
    for space_name, expected_node_count in expected_node_counts.items():
        test.assertEqual(spaces[space_name].topology.node_count(), expected_node_count)

    test.assertEqual(spaces["q1"].topology._vertex_grid, geo.vertex_grid.id)
    for space_name in ("q2", "q3"):
        test.assertEqual(spaces[space_name].topology._edge_grid, geo.edge_grid.id)
        test.assertEqual(spaces[space_name].topology._face_grid, geo._topology_face_grid.id)
    test.assertEqual(spaces["s2"].topology._edge_grid, geo.edge_grid.id)
    test.assertTrue(spaces["b2"].topology._padded_node_grid.is_rebuildable)
    test.assertTrue(spaces["b3"].topology._padded_node_grid.is_rebuildable)
    test.assertEqual(geo.edge_grid.get_active_stats().voxel_count, 32)
    test.assertEqual(geo._topology_face_grid.get_active_stats().voxel_count, 17)
    test.assertEqual(spaces["b2"].topology._padded_node_grid.get_active_stats().voxel_count, 112)
    test.assertEqual(spaces["b3"].topology._padded_node_grid.get_active_stats().voxel_count, 112)


def test_nanogrid_rebuild(test, device):
    points_initial = wp.array([[0, 0, 0]], dtype=wp.int32, device=device)
    points_rebuild = wp.array([[0, 0, 0], [1, 0, 0], [1, 0, 0], [3, 0, 0], [4, 0, 0]], dtype=wp.int32, device=device)
    point_mask = wp.array([1, 1, 0, 1, 0], dtype=wp.int32, device=device)
    status = wp.zeros(1, dtype=wp.uint32, device=device)
    counts = wp.empty(2, dtype=wp.int32, device=device)

    empty_volume = wp.Volume.allocate_by_voxels(
        points_initial,
        voxel_size=1.0,
        device=device,
        point_mask=wp.zeros(1, dtype=wp.int32, device=device),
    )
    with test.assertRaisesRegex(ValueError, "Nanogrid requires at least one active cell"):
        fem.Nanogrid(empty_volume)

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

    fixed_geo = fem.Nanogrid(volume, rebuildable=False)
    test.assertEqual(fixed_geo.cell_count(), 1)
    with test.assertRaisesRegex(RuntimeError, "not constructed in rebuildable mode"):
        fixed_geo.rebuild_topology_from_cells()

    with test.assertRaisesRegex(RuntimeError, "require a rebuildable Volume"):
        fem.Nanogrid(wp.Volume.allocate_by_voxels(points_initial, voxel_size=1.0, device=device), rebuildable=True)

    geo = fem.Nanogrid(volume, rebuildable=True)

    geo.rebuild(points_rebuild, status=status, point_mask=point_mask)
    wp.launch(_nanogrid_volume_counts, dim=1, inputs=[geo.cell_grid.id, geo.vertex_grid.id, counts], device=device)
    wp.synchronize_device(device)

    test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    test.assertEqual(geo.cell_count(), 4)
    test.assertEqual(geo.vertex_count(), 32)
    np.testing.assert_array_equal(counts.numpy(), np.array([3, 20]))
    test.assertEqual(geo.side_count(), 17)
    test.assertEqual(geo.boundary_side_count(), 16)

    spaces = _make_capturable_nanogrid_spaces(geo)
    _assert_capturable_nanogrid_spaces(test, geo, spaces)

    geo.rebuild(wp.array([[100, 0, 0]], dtype=wp.int32, device=device), status=status)
    for space in spaces.values():
        space.topology.rebuild()
    wp.synchronize_device(device)

    test.assertEqual(geo.cell_grid.get_active_stats().voxel_count, 1)
    test.assertEqual(geo.side_count(), 6)
    test.assertEqual(geo.boundary_side_count(), 6)
    with wp.ScopedDevice(device):
        test.assertTrue(np.all(spaces["b2"].topology.element_node_indices().numpy()[0] >= 0))
        test.assertTrue(np.all(spaces["b3"].topology.element_node_indices().numpy()[0] >= 0))

    env_offsets = wp.array([[0, 0, 0], [5, 0, 0]], dtype=wp.vec3i, device=device)
    env_initial = wp.array([[0, 0, 0], [5, 0, 0]], dtype=wp.int32, device=device)
    env_status = wp.zeros(1, dtype=wp.uint32, device=device)
    env_volume = wp.Volume.allocate_by_voxels(
        env_initial,
        voxel_size=1.0,
        device=device,
        rebuildable=True,
        max_active_voxels=4,
        max_leaf_nodes=4,
        max_lower_nodes=4,
        max_upper_nodes=4,
        status=env_status,
    )
    env_geo = fem.Nanogrid(
        env_volume,
        cell_env=wp.array([0, 1, 0, 0], dtype=int, device=device),
        env_offsets=env_offsets,
        rebuildable=True,
    )
    env_rebuild = wp.array([[1, 0, 0], [0, 0, 0], [1, 0, 0]], dtype=wp.int32, device=device)

    with test.assertRaisesRegex(ValueError, "point_envs is required"):
        env_geo.rebuild(env_rebuild, status=env_status)

    env_geo.rebuild(
        env_rebuild,
        point_envs=wp.array([0, 1, 1], dtype=wp.int32, device=device),
        status=env_status,
    )
    wp.synchronize_device(device)

    test.assertEqual(int(env_status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    active_count = env_geo.cell_grid.get_active_stats().voxel_count
    env_voxels = wp.full((env_geo.cell_count(), 3), -999, dtype=wp.int32, device=device)
    env_geo.cell_grid.get_voxels(out=env_voxels)
    env_by_voxel = {
        tuple(voxel): int(env)
        for voxel, env in zip(env_voxels.numpy()[:active_count], env_geo.cell_env.numpy()[:active_count], strict=True)
    }
    test.assertEqual(env_by_voxel[(1, 0, 0)], 0)
    test.assertEqual(env_by_voxel[(5, 0, 0)], 1)
    test.assertEqual(env_by_voxel[(6, 0, 0)], 1)


def test_nanogrid_rebuild_capture(test, device):
    points_initial = wp.array([[0, 0, 0]], dtype=wp.int32, device=device)
    points_rebuild = wp.array([[0, 0, 0], [1, 0, 0], [1, 0, 0], [3, 0, 0], [4, 0, 0]], dtype=wp.int32, device=device)
    point_mask = wp.array([1, 1, 0, 1, 0], dtype=wp.int32, device=device)
    status = wp.zeros(1, dtype=wp.uint32, device=device)
    counts = wp.empty(2, dtype=wp.int32, device=device)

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
    geo = fem.Nanogrid(volume, rebuildable=True)
    vertex_grid_id = geo.vertex_grid.id

    test.assertEqual(geo.cell_count(), 4)
    test.assertEqual(geo.vertex_count(), 32)

    wp.launch(_nanogrid_volume_counts, dim=1, inputs=[geo.cell_grid.id, geo.vertex_grid.id, counts], device=device)
    wp.synchronize_device(device)
    np.testing.assert_array_equal(counts.numpy(), np.array([1, 8]))

    captured_spaces = {}
    wp.load_module(device=device)
    wp.load_module(module="warp.fem.geometry.nanogrid", device=device)
    wp.load_module(module="warp.fem.space.nanogrid_function_space", device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        volume.rebuild(points_rebuild, status=status, point_mask=point_mask)
        geo.rebuild_topology_from_cells()
        captured_spaces.update(_make_capturable_nanogrid_spaces(geo))
        for space in captured_spaces.values():
            space.topology.rebuild()
        wp.launch(_nanogrid_volume_counts, dim=1, inputs=[geo.cell_grid.id, geo.vertex_grid.id, counts], device=device)

    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)

    test.assertEqual(int(status.numpy()[0]), wp.Volume.REBUILD_SUCCESS)
    test.assertEqual(geo.vertex_grid.id, vertex_grid_id)
    np.testing.assert_array_equal(counts.numpy(), np.array([3, 20]))

    _assert_capturable_nanogrid_spaces(test, geo, captured_spaces)

    cell_mask = wp.zeros(geo.cell_count(), dtype=int, device=device)
    cell_mask[:3].fill_(1)
    geo_partition = fem.ExplicitGeometryPartition(geo, cell_mask, max_cell_count=3, max_side_count=0)
    test.assertEqual(geo_partition.cell_count(), 3)

    voxels = wp.full((geo.cell_count(), 3), -999, dtype=wp.int32, device=device)
    geo.cell_grid.get_voxels(out=voxels)
    voxels_np = voxels.numpy()
    voxels_np = voxels_np[np.any(voxels_np != -999, axis=1)]
    voxels_np = voxels_np[np.lexsort(voxels_np.T[::-1])]
    np.testing.assert_array_equal(voxels_np, np.array([[0, 0, 0], [1, 0, 0], [3, 0, 0]], dtype=np.int32))


def test_nanogrid_guess_lookup_radius(test, device):
    with wp.ScopedDevice(device):
        voxel = wp.array([[0, 0, 0]], dtype=int, device=device)
        volume = wp.Volume.allocate_by_voxels(voxel, 1.0, device=device)
        geo = fem.Nanogrid(volume)

        quadrature = fem.RegularQuadrature(fem.Cells(geo), order=1)
        fem.interpolate(_test_guess_lookup_radius, at=quadrature)


def test_nanogrid_single_env_nearby_lookup(test, device):
    """Find nearby cells at negative coordinates without an explicit environment index."""
    with wp.ScopedDevice(device):
        for grid_type in ("regular", "rebuildable", "adaptive"):
            for axis in range(3):
                # Keep one positive-coordinate control per grid type.
                coordinates = (-2, -1, 1) if axis == 0 else (-2, -1)
                for coordinate in coordinates:
                    cell = np.zeros((1, 3), dtype=np.int32)
                    cell[0, axis] = coordinate
                    points = wp.array(cell, dtype=wp.vec3i, device=device)
                    env_indices = wp.zeros(1, dtype=int, device=device)
                    if grid_type == "adaptive":
                        geo = fem.AdaptiveNanogrid.from_environment_voxels(
                            points,
                            wp.zeros(1, dtype=wp.uint8, device=device),
                            env_indices,
                            1,
                            level_count=1,
                            env_offsets=[[0, 0, 0]],
                            voxel_size=1.0,
                            device=device,
                        )
                    else:
                        geo = fem.Nanogrid.from_environment_voxels(
                            points,
                            env_indices,
                            1,
                            env_offsets=[[0, 0, 0]],
                            voxel_size=1.0,
                            rebuildable=grid_type == "rebuildable",
                            max_active_voxels=1 if grid_type == "rebuildable" else None,
                            device=device,
                        )
                    domain = fem.Cells(geo)
                    quadrature = fem.RegularQuadrature(domain, order=0)
                    cell_filter = wp.ones(1, dtype=int, device=device)
                    indices = wp.empty(1, dtype=wp.vec4i, device=device)

                    directions = (-1, 1) if coordinate < 0 else (1,)
                    for direction in directions:
                        with test.subTest(grid_type=grid_type, axis=axis, coordinate=coordinate, direction=direction):
                            pos = np.zeros(3, dtype=np.float32)
                            pos[axis] = coordinate + direction * 0.6
                            positions = wp.array([pos], dtype=wp.vec3, device=device)
                            pic = fem.PicQuadrature(domain, positions=positions, max_dist=0.25)
                            values = {"pos": wp.vec3(*pos), "cell_filter": cell_filter, "filter_target": 1}
                            fem.interpolate(_nanogrid_nearby_lookup_indices, dest=indices, at=quadrature, values=values)
                            np.testing.assert_array_equal(indices.numpy(), [[0, 0, 0, 0]])
                            np.testing.assert_array_equal(pic.cell_indices.numpy(), [0])

                            # Check environment parity and filter rejection once per grid type.
                            if axis == 0 and coordinate == -1 and direction == 1:
                                pic_explicit_env = fem.PicQuadrature(
                                    domain, positions=positions, env_indices=env_indices, max_dist=0.25
                                )
                                np.testing.assert_array_equal(pic_explicit_env.cell_indices.numpy(), [0])

                                values["filter_target"] = 0
                                fem.interpolate(
                                    _nanogrid_nearby_lookup_indices, dest=indices, at=quadrature, values=values
                                )
                                np.testing.assert_array_equal(indices.numpy(), [[0, -1, 0, 0]])


@wp.func
def _refinement_field(x: wp.vec3):
    return 4.0 * (wp.length(x) - 0.5)


def test_adaptive_nanogrid(test, device):
    # 3 res-1 voxels, 8 res-0 voxels

    if platform.system() == "Windows":
        test.skipTest("Skipping test due to NVRTC bug on Windows")

    res0 = wp.array(
        [
            [2, 2, 0],
            [2, 3, 0],
            [3, 2, 0],
            [3, 3, 0],
            [2, 2, 1],
            [2, 3, 1],
            [3, 2, 1],
            [3, 3, 1],
        ],
        dtype=int,
        device=device,
    )
    res1 = wp.array(
        [
            [0, 0, 0],
            [0, 1, 0],
            [1, 0, 0],
            [1, 1, 0],
        ],
        dtype=int,
        device=device,
    )
    grid0 = wp.Volume.allocate_by_voxels(res0, 0.5, device=device)
    grid1 = wp.Volume.allocate_by_voxels(res1, 1.0, device=device)
    geo = fem.adaptive_nanogrid_from_hierarchy([grid0, grid1])

    test.assertEqual(geo.cell_count(), 3 + 8)
    test.assertEqual(geo.vertex_count(), 2 * 9 + 27 - 8)
    test.assertEqual(geo.side_count(), 2 * 4 + 6 * 2 + (3 * (2 + 1) * 2**2 - 6))
    test.assertEqual(geo.boundary_side_count(), 2 * 4 + 4 * 2 + (4 * 4 - 4))
    # test.assertEqual(geo.edge_count(), 6 * 4 + 9 + (3 * 2 * (2 + 1) ** 2 - 12))
    test.assertEqual(geo.stacked_face_count(), geo.side_count() + 2)
    test.assertEqual(geo.stacked_edge_count(), 6 * 4 + 9 + (3 * 2 * (2 + 1) ** 2 - 12) + 7)

    incidence = geo.side_facet_incidence()
    test.assertIs(incidence, geo.side_facet_incidence())
    test.assertEqual(incidence.facets_per_cell, 6)
    offsets = incidence.facet_side_offsets.numpy()
    facet_sides = incidence.facet_side_indices.numpy()
    inner_cells = incidence.inner_cell.numpy()
    outer_cells = incidence.outer_cell.numpy()
    inner_facets = incidence.inner_facet.numpy()
    outer_facets = incidence.outer_facet.numpy()
    test.assertEqual(len(offsets), 6 * geo.cell_count() + 1)
    test.assertTrue(np.any(np.diff(offsets) > 1))  # A coarse facet has several sides.
    test.assertEqual(np.count_nonzero(outer_cells < 0), geo.boundary_side_count())
    for cell_facet in range(6 * geo.cell_count()):
        test.assertGreater(offsets[cell_facet + 1], offsets[cell_facet])
        cell, local_facet = divmod(cell_facet, 6)
        for side in facet_sides[offsets[cell_facet] : offsets[cell_facet + 1]]:
            test.assertTrue(
                (inner_cells[side] == cell and inner_facets[side] == local_facet)
                or (outer_cells[side] == cell and outer_facets[side] == local_facet)
            )
    np.testing.assert_array_equal(
        np.bincount(facet_sides, minlength=geo.side_count()),
        np.where(outer_cells < 0, 1, 2),
    )

    side_measures, cell_measures = _launch_test_geometry_kernel(geo, device)

    test.assertAlmostEqual(np.sum(cell_measures.numpy()), 4.0, places=4)
    test.assertAlmostEqual(np.sum(side_measures.numpy()), 20 + 3.0, places=4)

    # Test with non-graded geometry
    ref_field = fem.ImplicitField(fem.Cells(geo), func=_refinement_field)
    non_graded_geo = fem.adaptive_nanogrid_from_field(grid1, level_count=3, refinement_field=ref_field)
    _launch_test_geometry_kernel(non_graded_geo, device)
    _assert_adaptive_side_facet_coverage(test, non_graded_geo, non_graded_geo.side_facet_incidence())

    # Test automatic grading
    graded_geo = fem.adaptive_nanogrid_from_field(grid1, level_count=3, refinement_field=ref_field, grading="face")
    test.assertEqual(non_graded_geo.cell_count() + 7, graded_geo.cell_count())
    _assert_adaptive_side_facet_coverage(test, graded_geo, graded_geo.side_facet_incidence())


def _assert_adaptive_side_facet_coverage(test, geometry, incidence):
    side_origins = geometry._face_ijk.numpy()
    side_flags = geometry._face_flags.numpy()
    cell_origins = geometry._cell_ijk.numpy()
    cell_levels = geometry._cell_level.numpy()
    offsets = incidence.facet_side_offsets.numpy()
    facet_sides = incidence.facet_side_indices.numpy()

    for cell in range(geometry.cell_count()):
        cell_size = 1 << int(cell_levels[cell])
        for facet in range(6):
            axis = facet // 2
            covered = np.zeros((cell_size, cell_size), dtype=int)
            tangents = [a for a in range(3) if a != axis]
            for side in facet_sides[offsets[6 * cell + facet] : offsets[6 * cell + facet + 1]]:
                side_origin = side_origins[side]
                side_size = 1 << (int(side_flags[side]) >> 4)
                test.assertEqual(side_origin[axis], cell_origins[cell, axis] + (facet % 2) * cell_size)
                start = [int(side_origin[a] - cell_origins[cell, a]) for a in tangents]
                test.assertTrue(all(0 <= s and s + side_size <= cell_size for s in start))
                covered[start[0] : start[0] + side_size, start[1] : start[1] + side_size] += 1
            np.testing.assert_array_equal(covered, np.ones_like(covered))


def test_adaptive_nanogrid_sparse_side_facets(test, device):
    geometry = fem.AdaptiveNanogrid.from_environment_voxels(
        points=wp.array([[0, 0, 0], [2, 0, 0]], dtype=wp.vec3i, device=device),
        cell_levels=wp.array([1, 0], dtype=wp.uint8, device=device),
        point_envs=wp.zeros(2, dtype=wp.int32, device=device),
        env_count=1,
        level_count=2,
        device=device,
    )
    geometry.side_count()
    with patch.object(wp.array, "numpy", side_effect=AssertionError("side-facet construction read back an array")):
        incidence = geometry.side_facet_incidence()
    _assert_adaptive_side_facet_coverage(test, geometry, incidence)


def test_adaptive_nanogrid_three_level_side_facets(test, device):
    base = [(4 * i, 4 * j, 4 * k) for i, j, k in np.ndindex(2, 2, 2) if (i, j, k) != (1, 0, 0)]
    middle = [(4 + 2 * i, 2 * j, 2 * k) for i, j, k in np.ndindex(2, 2, 2) if (i, j, k) != (0, 1, 0)]
    fine = [(4 + i, 2 + j, k) for i, j, k in np.ndindex(2, 2, 2)]
    points = wp.array(base + middle + fine, dtype=wp.vec3i, device=device)
    levels = wp.array([2] * len(base) + [1] * len(middle) + [0] * len(fine), dtype=wp.uint8, device=device)
    geometry = fem.AdaptiveNanogrid.from_environment_voxels(
        points=points,
        cell_levels=levels,
        point_envs=wp.zeros(len(base) + len(middle) + len(fine), dtype=wp.int32, device=device),
        env_count=1,
        level_count=3,
        device=device,
    )
    _assert_adaptive_side_facet_coverage(test, geometry, geometry.side_facet_incidence())


@integrand
def _unit_integrand(s: Sample):
    return 1.0


@integrand
def _cell_volume_form(s: Sample, v: fem.Field):
    return v(s)


@integrand
def _outward_normal_component(s: Sample, domain: Domain, axis: int):
    return fem.normal(domain, s)[axis]


@wp.func
def _shell_refinement(x: wp.vec3):
    return wp.abs(wp.length(x - wp.vec3(4.0)) - 2.5) / 4.0


def _assert_adaptive_side_areas(test, geometry):
    """Sides tile every cell facet exactly once and the boundary is closed."""
    side_area = float(fem.integrate(_unit_integrand, domain=fem.Sides(geometry), output_dtype=float))
    boundary = fem.BoundarySides(geometry)
    boundary_area = float(fem.integrate(_unit_integrand, domain=boundary, output_dtype=float))
    normal_sum = [
        float(fem.integrate(_outward_normal_component, domain=boundary, values={"axis": axis}, output_dtype=float))
        for axis in range(3)
    ]
    np.testing.assert_allclose(normal_sum, 0.0, atol=1.0e-4 * boundary_area)

    # Interior sides are covered by a facet of each of their two cells, boundary sides by one
    cells = fem.Cells(geometry)
    volumes = fem.integrate(
        _cell_volume_form, fields={"v": fem.make_test(fem.make_polynomial_space(geometry, degree=0), domain=cells)}
    ).numpy()
    facet_area = 6.0 * float(np.sum(volumes ** (2.0 / 3.0)))
    np.testing.assert_allclose(side_area, 0.5 * (facet_area + boundary_area), rtol=1.0e-5)
    return side_area, boundary_area


def test_adaptive_nanogrid_side_areas(test, device):
    with wp.ScopedDevice(device):
        # A coarse cell next to a single fine cell: the shared side is the fine facet
        geometry = fem.AdaptiveNanogrid.from_environment_voxels(
            points=wp.array([[0, 0, 0], [2, 0, 0]], dtype=wp.vec3i),
            cell_levels=wp.array([1, 0], dtype=wp.uint8),
            point_envs=wp.zeros(2, dtype=wp.int32),
            env_count=1,
            level_count=2,
        )
        side_area, boundary_area = _assert_adaptive_side_areas(test, geometry)
        test.assertAlmostEqual(boundary_area, 24.0 - 1.0 + 6.0 - 1.0, places=4)
        test.assertAlmostEqual(side_area, boundary_area + 1.0, places=4)

        # Three levels with missing cells, and a grid refined without grading
        base = [(4 * i, 4 * j, 4 * k) for i, j, k in np.ndindex(2, 2, 2) if (i, j, k) != (1, 0, 0)]
        middle = [(4 + 2 * i, 2 * j, 2 * k) for i, j, k in np.ndindex(2, 2, 2) if (i, j, k) != (0, 1, 0)]
        fine = [(4 + i, 2 + j, k) for i, j, k in np.ndindex(2, 2, 2)]
        geometry = fem.AdaptiveNanogrid.from_environment_voxels(
            points=wp.array(base + middle + fine, dtype=wp.vec3i),
            cell_levels=wp.array([2] * len(base) + [1] * len(middle) + [0] * len(fine), dtype=wp.uint8),
            point_envs=wp.zeros(len(base) + len(middle) + len(fine), dtype=wp.int32),
            env_count=1,
            level_count=3,
        )
        _assert_adaptive_side_areas(test, geometry)

        volume = wp.Volume.allocate(min=[0, 0, 0], max=[7, 7, 7], voxel_size=1.0, bg_value=None)
        refinement = fem.ImplicitField(fem.Cells(fem.Nanogrid(volume)), func=_shell_refinement)
        geometry = fem.adaptive_nanogrid_from_field(volume, level_count=3, refinement_field=refinement)
        _assert_adaptive_side_areas(test, geometry)


@integrand
def _rigid_deformation_field(s: Sample, domain: Domain, translation: wp.vec3, rotation: wp.vec3, scale: float):
    q = wp.quat_from_axis_angle(wp.normalize(rotation), wp.length(rotation))
    return translation + scale * wp.quat_rotate(q, domain(s)) - domain(s)


def test_deformed_geometry(test, device):
    N = 3

    translation = [1.0, 2.0, 3.0]
    rotation = [0.0, math.pi / 4.0, 0.0]
    scale = 2.0

    with wp.ScopedDevice(device):
        positions, tet_vidx = _gen_tetmesh(N, N, N)

        geo = fem.Tetmesh(tet_vertex_indices=tet_vidx, positions=positions)

        vector_space = fem.make_polynomial_space(geo, dtype=wp.vec3, degree=2)
        pos_field = vector_space.make_field()
        fem.interpolate(
            _rigid_deformation_field,
            dest=pos_field,
            values={"translation": translation, "rotation": rotation, "scale": scale},
        )

        deformed_geo = pos_field.make_deformed_geometry()

        # rigidly-deformed geometry

        test.assertEqual(geo.cell_count(), 5 * (N) ** 3)
        test.assertEqual(geo.vertex_count(), (N + 1) ** 3)
        test.assertEqual(geo.side_count(), 6 * (N + 1) * N**2 + (N**3) * 4)
        test.assertEqual(geo.boundary_side_count(), 12 * N * N)

        deformed_geo.build_bvh()
        side_measures, cell_measures = _launch_test_geometry_kernel(deformed_geo, device)

        test.assertAlmostEqual(
            np.sum(cell_measures.numpy()), scale**3, places=4, msg=f"cell_measures = {cell_measures.numpy()}"
        )
        test.assertAlmostEqual(
            np.sum(side_measures.numpy()), scale**2 * (0.5 * 6 * (N + 1) + N * 2 * math.sqrt(3.0)), places=4
        )

        @fem.cache.dynamic_kernel(suffix=deformed_geo.name, kernel_options={"enable_backward": False})
        def _test_deformed_geometry_normal(
            geo_index_arg: geo.SideIndexArg, geo_arg: geo.SideArg, def_arg: deformed_geo.SideArg, rotation: wp.vec3
        ):
            i = wp.tid()
            side_index = deformed_geo.boundary_side_index(geo_index_arg, i)

            s = make_free_sample(side_index, Coords(0.5, 0.5, 0.0))
            geo_n = geo.side_normal(geo_arg, s)
            def_n = deformed_geo.side_normal(def_arg, s)

            q = wp.quat_from_axis_angle(wp.normalize(rotation), wp.length(rotation))
            wp.expect_near(wp.quat_rotate(q, geo_n), def_n, 0.001)

        wp.launch(
            _test_deformed_geometry_normal,
            dim=geo.boundary_side_count(),
            inputs=[
                geo.side_index_arg_value(wp.get_device()),
                geo.side_arg_value(wp.get_device()),
                deformed_geo.side_arg_value(wp.get_device()),
                rotation,
            ],
        )


@integrand
def _rigid_deformation_field_2d(s: Sample, domain: Domain, translation: wp.vec2, rotation: float, scale: float):
    """Compute rigid 2D deformation displacement."""
    x = domain(s)
    c = wp.cos(rotation)
    s_rot = wp.sin(rotation)
    rot_x = wp.vec2(c * x[0] - s_rot * x[1], s_rot * x[0] + c * x[1])
    return translation + scale * rot_x - x


@fem.integrand(kernel_options={"enable_backward": False})
def _test_deformed_2d_cell_lookup(s: fem.Sample, domain: fem.Domain):
    """Verify lookup queries with and without initial guess."""
    pos = domain(s)

    s_guess = fem.lookup(domain, pos, s)
    wp.expect_eq(s_guess.element_index, s.element_index)
    wp.expect_near(domain(s_guess), pos, 0.001)

    s_noguess = fem.lookup(domain, pos)
    wp.expect_eq(s_noguess.element_index, s.element_index)
    wp.expect_near(domain(s_noguess), pos, 0.001)


def test_deformed_geometry_2d(test, device):
    """Verify BVH construction and cell lookups on two-dimensional deformed geometry."""
    N = 3

    translation = wp.vec2(1.0, 2.0)
    rotation = math.pi / 4.0
    scale = 2.0

    with wp.ScopedDevice(device):
        positions, tri_vidx = _gen_trimesh(N, N)
        geo = fem.Trimesh2D(tri_vertex_indices=tri_vidx, positions=positions)

        vector_space = fem.make_polynomial_space(geo, dtype=wp.vec2, degree=2)
        pos_field = vector_space.make_field()
        fem.interpolate(
            _rigid_deformation_field_2d,
            dest=pos_field,
            values={"translation": translation, "rotation": rotation, "scale": scale},
        )

        deformed_geo = pos_field.make_deformed_geometry()

        test.assertEqual(geo.cell_count(), 2 * N * N)
        test.assertEqual(geo.vertex_count(), (N + 1) ** 2)

        test.assertFalse(deformed_geo.supports_cell_lookup(device))
        deformed_geo.build_bvh()
        test.assertTrue(deformed_geo.supports_cell_lookup(device))

        cell_measures = wp.zeros(dtype=float, device=device, shape=deformed_geo.cell_count())
        cell_quadrature = fem.RegularQuadrature(fem.Cells(deformed_geo), order=2)
        fem.interpolate(_test_geo_cells, at=cell_quadrature, values={"cell_measures": cell_measures})

        test.assertAlmostEqual(
            np.sum(cell_measures.numpy()), scale**2, places=4, msg=f"cell_measures = {cell_measures.numpy()}"
        )

        fem.interpolate(_test_deformed_2d_cell_lookup, at=cell_quadrature)

        deformed_geo_auto = fem.geometry.DeformedGeometry(pos_field, build_bvh=True)
        test.assertTrue(deformed_geo_auto.supports_cell_lookup(device))


@fem.integrand
def _test_tri_closest_point(
    s: fem.Sample,
    domain: fem.Domain,
    query_points: wp.array[wp.vec2],
    out_coords: wp.array[Coords],
    out_dist_sq: wp.array[float],
):
    q = query_points[s.qp_index]
    coords, dist_sq = fem.element_closest_point(domain, 0, q)
    out_coords[s.qp_index] = coords
    out_dist_sq[s.qp_index] = dist_sq


def test_deformed_triangle_exterior_closest_point(test, device):
    """Verify DeformedGeometry closest-point projection on a triangle matches Trimesh2D across exterior regions."""
    with wp.ScopedDevice(device):
        positions = wp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=wp.vec2, device=device)
        tri_vidx = wp.array([[0, 1, 2]], dtype=int, device=device)
        geo = fem.Trimesh2D(tri_vertex_indices=tri_vidx, positions=positions)
        geo.build_bvh()

        zero_disp = fem.make_polynomial_space(geo, dtype=wp.vec2, degree=1).make_field()
        dgeo = zero_disp.make_deformed_geometry(relative=True)
        dgeo.build_bvh()

        query_points = wp.array(
            [
                [0.99, 0.99],  # outside hypotenuse (p1-p2)
                [0.5, -0.5],  # outside edge p0-p1
                [-0.5, 0.5],  # outside edge p0-p2
                [-0.5, -0.5],  # outside vertex p0
                [1.5, -0.2],  # outside vertex p1
                [-0.2, 1.5],  # outside vertex p2
                [0.25, 0.25],  # interior
            ],
            dtype=wp.vec2,
            device=device,
        )
        n = query_points.shape[0]
        d_coords = wp.empty(n, dtype=Coords, device=device)
        d_dist = wp.empty(n, dtype=float, device=device)
        r_coords = wp.empty(n, dtype=Coords, device=device)
        r_dist = wp.empty(n, dtype=float, device=device)

        pic_d = fem.PicQuadrature(fem.Cells(dgeo), positions=wp.zeros(n, dtype=wp.vec2, device=device))
        fem.interpolate(
            _test_tri_closest_point,
            at=pic_d,
            values={
                "query_points": query_points,
                "out_coords": d_coords,
                "out_dist_sq": d_dist,
            },
        )
        pic_r = fem.PicQuadrature(fem.Cells(geo), positions=wp.zeros(n, dtype=wp.vec2, device=device))
        fem.interpolate(
            _test_tri_closest_point,
            at=pic_r,
            values={
                "query_points": query_points,
                "out_coords": r_coords,
                "out_dist_sq": r_dist,
            },
        )

        assert_np_equal(d_coords.numpy(), r_coords.numpy(), tol=1.0e-4)
        assert_np_equal(d_dist.numpy(), r_dist.numpy(), tol=1.0e-4)


def _simplex_lattice(n, dim):
    if dim == 2:
        # Barycentric coordinates
        return [(1.0 - (i + j) / n, i / n, j / n) for i in range(n + 1) for j in range(n + 1 - i)]
    return [(i / n, j / n, k / n) for i in range(n + 1) for j in range(n + 1 - i) for k in range(n + 1 - i - j)]


def test_deformed_geometry_curved_cell_bounds(test, device):
    rng = np.random.default_rng(123)

    with wp.ScopedDevice(device):
        for dim in (2, 3):
            if dim == 2:
                positions, vidx = _gen_trimesh(3, 3)
                geo = fem.Trimesh2D(tri_vertex_indices=vidx, positions=positions)
                h = 1.0 / 3.0
                dense_res = 20
            else:
                positions, vidx = _gen_tetmesh(2, 2, 2)
                geo = fem.Tetmesh(tet_vertex_indices=vidx, positions=positions)
                h = 0.5
                dense_res = 12

            vec_type = wp.types.vector(length=dim, dtype=float)
            dense_coords = np.array(_simplex_lattice(dense_res, dim), dtype=np.float32)
            cell_count = geo.cell_count()
            sample_count = len(dense_coords)

            # Curve cubic cells by moving the edge and face nodes; the vertices stay in place
            space = fem.make_polynomial_space(geo, degree=3, dtype=vec_type)
            displacement = rng.uniform(-h, h, size=(space.node_count(), dim))
            displacement[: geo.vertex_count()] = 0.0

            field = space.make_field()
            field.dof_values = wp.array(displacement, dtype=vec_type)
            deformed_geo = field.make_deformed_geometry(relative=True)

            lower = wp.empty(cell_count, dtype=wp.vec3)
            upper = wp.empty(cell_count, dtype=wp.vec3)
            wp.launch(
                deformed_geo.compute_cell_bounds,
                dim=cell_count,
                inputs=[deformed_geo.cell_arg_value(device)],
                outputs=[lower, upper],
            )

            # Positions on a dense lattice of each deformed cell
            points = wp.array(np.tile(dense_coords, (cell_count, 1, 1)), dtype=Coords)
            weights = wp.ones((cell_count, sample_count), dtype=float)
            dense_quadrature = fem.ExplicitQuadrature(fem.Cells(deformed_geo), points, weights)
            dense_pos = wp.empty(cell_count * sample_count, dtype=vec_type)
            fem.interpolate(_identity_position, dest=dense_pos, at=dense_quadrature)
            dense_pos = dense_pos.numpy().reshape(cell_count, sample_count, dim)

            tol = 1.0e-5
            np.testing.assert_array_less(lower.numpy()[:, :dim] - tol, dense_pos.min(axis=1))
            np.testing.assert_array_less(dense_pos.max(axis=1), upper.numpy()[:, :dim] + tol)


@integrand
def _identity_position(s: Sample, domain: Domain):
    return domain(s)


def test_deformed_geometry_codimensional(test, device):
    N = 3

    translation = [1.0, 2.0, 3.0]
    rotation = [0.0, math.pi / 4.0, 0.0]
    scale = 2.0

    with wp.ScopedDevice(device):
        # Test with Trimesh3d (different space and cell dimensions)
        positions, tri_vidx = _gen_trimesh(N, N)
        positions = positions.numpy()
        positions = np.hstack((positions, np.ones((positions.shape[0], 1))))
        positions = wp.array(positions, device=device, dtype=wp.vec3)

        geo = fem.Trimesh3D(tri_vertex_indices=tri_vidx, positions=positions)

        vector_space = fem.make_polynomial_space(geo, dtype=wp.vec3, degree=1)
        pos_field = vector_space.make_field()
        fem.interpolate(
            _rigid_deformation_field,
            dest=pos_field,
            values={"translation": translation, "rotation": rotation, "scale": scale},
        )

        deformed_geo = pos_field.make_deformed_geometry()

        @fem.cache.dynamic_kernel(suffix=deformed_geo.name, kernel_options={"enable_backward": False})
        def _test_deformed_geometry_normal_codimensional(
            geo_arg: geo.CellArg, def_arg: deformed_geo.CellArg, rotation: wp.vec3
        ):
            i = wp.tid()

            s = make_free_sample(i, Coords(0.5, 0.5, 0.0))
            geo_n = geo.cell_normal(geo_arg, s)
            def_n = deformed_geo.cell_normal(def_arg, s)

            q = wp.quat_from_axis_angle(wp.normalize(rotation), wp.length(rotation))
            wp.expect_near(wp.quat_rotate(q, geo_n), def_n, 0.001)

        wp.launch(
            _test_deformed_geometry_normal_codimensional,
            dim=geo.cell_count(),
            inputs=[
                geo.cell_arg_value(wp.get_device()),
                deformed_geo.cell_arg_value(wp.get_device()),
                rotation,
            ],
        )


@wp.kernel
def _test_closest_point_on_tri_kernel(
    e0: wp.vec2,
    e1: wp.vec2,
    points: wp.array[wp.vec2],
    sq_dist: wp.array[float],
    coords: wp.array[Coords],
):
    i = wp.tid()
    d2, c = project_on_tri_at_origin(points[i], e0, e1)
    sq_dist[i] = d2
    coords[i] = c


@wp.kernel
def _test_closest_point_on_tet_kernel(
    e0: wp.vec3,
    e1: wp.vec3,
    e2: wp.vec3,
    points: wp.array[wp.vec3],
    sq_dist: wp.array[float],
    coords: wp.array[Coords],
):
    i = wp.tid()
    d2, c = project_on_tet_at_origin(points[i], e0, e1, e2)
    sq_dist[i] = d2
    coords[i] = c


def test_closest_point_queries(test, device):
    """Test basic closest-point lookup queries."""
    e0 = wp.vec2(2.0, 0.0)
    e1 = wp.vec2(0.0, 2.0)

    points = wp.array(
        (
            [-1.0, -1.0],
            [0.5, 0.5],
            [1.0, 1.0],
            [2.0, 2.0],
        ),
        dtype=wp.vec2,
        device=device,
    )
    expected_sq_dist = np.array([2.0, 0.0, 0.0, 2.0])
    expected_coords = np.array([[1.0, 0.0, 0.0], [0.5, 0.25, 0.25], [0.0, 0.5, 0.5], [0.0, 0.5, 0.5]])

    sq_dist = wp.empty(shape=points.shape, dtype=float, device=device)
    coords = wp.empty(shape=points.shape, dtype=Coords, device=device)
    wp.launch(
        _test_closest_point_on_tri_kernel, dim=points.shape, device=device, inputs=[e0, e1, points, sq_dist, coords]
    )

    assert_np_equal(coords.numpy(), expected_coords)
    assert_np_equal(sq_dist.numpy(), expected_sq_dist)

    # Tet

    e0 = wp.vec3(3.0, 0.0, 0.0)
    e1 = wp.vec3(0.0, 3.0, 0.0)
    e2 = wp.vec3(0.0, 0.0, 3.0)

    points = wp.array(
        (
            [-1.0, -1.0, -1.0],
            [0.5, 0.5, 0.5],
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0],
        ),
        dtype=wp.vec3,
        device=device,
    )
    expected_sq_dist = np.array([3.0, 0.0, 0.0, 3.0])
    expected_coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0],
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        ]
    )

    sq_dist = wp.empty(shape=points.shape, dtype=float, device=device)
    coords = wp.empty(shape=points.shape, dtype=Coords, device=device)
    wp.launch(
        _test_closest_point_on_tet_kernel, dim=points.shape, device=device, inputs=[e0, e1, e2, points, sq_dist, coords]
    )

    assert_np_equal(coords.numpy(), expected_coords, tol=1.0e-4)
    assert_np_equal(sq_dist.numpy(), expected_sq_dist, tol=1.0e-4)


# -- Device setup and test registration --

devices = get_test_devices()
cuda_devices = get_selected_cuda_test_devices()
capture_allocation_devices = [device for device in get_test_devices_with_graph_capture_allocation() if device.is_cuda]


class TestFemGeometry(unittest.TestCase):
    pass


add_function_test(TestFemGeometry, "test_grid_2d", test_grid_2d, devices=devices)
add_function_test(TestFemGeometry, "test_triangle_mesh", test_triangle_mesh, devices=devices)
add_function_test(
    TestFemGeometry,
    "test_mesh_rejects_invalid_vertex_indices",
    test_mesh_rejects_invalid_vertex_indices,
    devices=devices,
)
add_function_test(
    TestFemGeometry,
    "test_compress_node_indices_ignores_out_of_range_values",
    test_compress_node_indices_ignores_out_of_range_values,
    devices=devices,
)
add_function_test(
    TestFemGeometry,
    "test_validate_indices_in_range_rejects_invalid_values",
    test_validate_indices_in_range_rejects_invalid_values,
    devices=devices,
)
add_function_test(TestFemGeometry, "test_quad_mesh", test_quad_mesh, devices=devices)
add_function_test(TestFemGeometry, "test_mesh_guess_lookup_radius", test_mesh_guess_lookup_radius, devices=devices)
add_function_test(TestFemGeometry, "test_grid_3d", test_grid_3d, devices=devices)
add_function_test(TestFemGeometry, "test_tet_mesh", test_tet_mesh, devices=devices)
add_function_test(TestFemGeometry, "test_hex_mesh", test_hex_mesh, devices=devices)
add_function_test(
    TestFemGeometry, "test_hex_mesh_evaluation_mode_identity", test_hex_mesh_evaluation_mode_identity, devices=devices
)
add_function_test(TestFemGeometry, "test_nanogrid", test_nanogrid, devices=devices)
add_function_test(TestFemGeometry, "test_nanogrid_rebuild", test_nanogrid_rebuild, devices=devices)
add_function_test(
    TestFemGeometry, "test_nanogrid_sheared_closest_point", test_nanogrid_sheared_closest_point, devices=devices
)
add_function_test(
    TestFemGeometry,
    "test_nanogrid_rebuild_capture",
    test_nanogrid_rebuild_capture,
    devices=capture_allocation_devices,
)
add_function_test(
    TestFemGeometry, "test_nanogrid_guess_lookup_radius", test_nanogrid_guess_lookup_radius, devices=devices
)
add_function_test(
    TestFemGeometry,
    "test_nanogrid_single_env_nearby_lookup",
    test_nanogrid_single_env_nearby_lookup,
    devices=cuda_devices,
)
add_function_test(TestFemGeometry, "test_adaptive_nanogrid", test_adaptive_nanogrid, devices=devices)
add_function_test(
    TestFemGeometry,
    "test_adaptive_nanogrid_sparse_side_facets",
    test_adaptive_nanogrid_sparse_side_facets,
    devices=cuda_devices,
)
add_function_test(
    TestFemGeometry,
    "test_adaptive_nanogrid_three_level_side_facets",
    test_adaptive_nanogrid_three_level_side_facets,
    devices=cuda_devices,
)
add_function_test(
    TestFemGeometry, "test_adaptive_nanogrid_side_areas", test_adaptive_nanogrid_side_areas, devices=cuda_devices
)
add_function_test(TestFemGeometry, "test_deformed_geometry", test_deformed_geometry, devices=devices)
add_function_test(TestFemGeometry, "test_deformed_geometry_2d", test_deformed_geometry_2d, devices=devices)
add_function_test(
    TestFemGeometry,
    "test_deformed_triangle_exterior_closest_point",
    test_deformed_triangle_exterior_closest_point,
    devices=devices,
)
add_function_test(
    TestFemGeometry,
    "test_deformed_geometry_curved_cell_bounds",
    test_deformed_geometry_curved_cell_bounds,
    devices=devices,
)
add_function_test(
    TestFemGeometry, "test_deformed_geometry_codimensional", test_deformed_geometry_codimensional, devices=devices
)
add_function_test(TestFemGeometry, "test_closest_point_queries", test_closest_point_queries)

if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
