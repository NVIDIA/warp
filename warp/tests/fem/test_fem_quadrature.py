# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
import unittest
from itertools import permutations
from math import factorial
from typing import Any
from unittest.mock import patch

import numpy as np

import warp as wp
import warp.fem as fem
import warp.tests.fem.aux_test_function_cache_1 as function_cache_module_1
import warp.tests.fem.aux_test_function_cache_2 as function_cache_module_2
from warp._src.context import DeviceLike
from warp._src.fem.geometry.element import Cube, LinearEdge, Polynomial, Tetrahedron, Triangle
from warp._src.fem.operator import element_partition_index, node_partition_index
from warp.fem import Coords, Domain, Field, Sample, div, integrand
from warp.sparse import bsr_set_zero
from warp.tests.fem.utils import grad_field, linear_form, piecewise_constant
from warp.tests.unittest_utils import *


@integrand
def vector_divergence_form(s: Sample, u: Field, q: Field):
    return div(u, s) * q(s)


@wp.func
def _rbf_kernel_func(squared_dist: float, point_index: int, radius: float):
    return wp.exp(-squared_dist / (2.0 * radius * radius))


@wp.func
def _rbf_kernel_grad_func(squared_dist: float, point_index: int, radius: float):
    return -wp.exp(-squared_dist / (2.0 * radius * radius)) * (squared_dist / (2.0 * radius * radius))


@wp.func
def _invalid_rbf_kernel_func(squared_dist: int, point_index: int):
    return float(squared_dist + point_index)


@fem.integrand
def _bicubic(s: Sample, domain: Domain):
    x = domain(s)
    return wp.pow(x[0], 3.0) * wp.pow(x[1], 3.0)


@fem.integrand(kernel_options={"enable_backward": False})
def _value_at_node(domain: fem.Domain, s: fem.Sample, f: fem.Field, values: wp.array[float]):
    # lookup at node is ambiguous, check that partition_lookup retains sample on current partition
    s_partition = fem.partition_lookup(domain, domain(s))
    wp.expect_eq(s.element_index, s_partition.element_index)
    wp.expect_neq(element_partition_index(domain, s.element_index), fem.NULL_ELEMENT_INDEX)

    node_index = node_partition_index(f, s.qp_index)
    return values[node_index]


@fem.integrand(kernel_options={"enable_backward": False})
def _test_node_index(s: fem.Sample, u: fem.Field):
    wp.expect_eq(fem.node_index(u, s), s.qp_index)
    return 0.0


class _RepeatedLocalQuadrature(fem.Quadrature):
    """A rule whose local points share an evaluation index within each cell."""

    @property
    def name(self):
        return "RepeatedLocalQuadrature"

    def fill_arg(self, arg, device):
        pass

    def total_point_count(self):
        return self.domain.element_count()

    def max_points_per_element(self):
        return 2

    @wp.func
    def point_count(elt_arg: Any, qp_arg: Any, domain_element_index: int, geo_element_index: int):
        return 2

    @wp.func
    def point_coords(
        elt_arg: Any, qp_arg: Any, domain_element_index: int, geo_element_index: int, element_qp_index: int
    ):
        return wp.vec3(0.5)

    @wp.func
    def point_weight(
        elt_arg: Any, qp_arg: Any, domain_element_index: int, geo_element_index: int, element_qp_index: int
    ):
        return 0.5

    @wp.func
    def point_index(
        elt_arg: Any, qp_arg: Any, domain_element_index: int, geo_element_index: int, element_qp_index: int
    ):
        return domain_element_index

    point_evaluation_index = point_index


def test_regular_quadrature(test, device):
    for family in Polynomial:
        # test integrating monomials
        for degree in range(8):
            coords, weights = LinearEdge().instantiate_quadrature(degree, family=family)
            res = sum(w * pow(c[0], degree) for w, c in zip(weights, coords, strict=True))
            ref = 1.0 / (degree + 1)

            test.assertAlmostEqual(ref, res, places=4)

        # test integrating y^k1 (1 - x)^k2 on triangle using transformation to square
        for x_degree in range(4):
            for y_degree in range(4):
                coords, weights = Triangle().instantiate_quadrature(x_degree + y_degree, family=family)
                res = 0.5 * sum(
                    w * pow(1.0 - c[1], x_degree) * pow(c[2], y_degree) for w, c in zip(weights, coords, strict=True)
                )

                ref = 1.0 / ((x_degree + y_degree + 2) * (y_degree + 1))
                # print(x_degree, y_degree, family, len(coords), res, ref)
                test.assertAlmostEqual(ref, res, places=4)

        # test integrating x^k1 y^k2 z^k3 on tetrahedron using transformation to cube
        for degree in range(4):
            coords, weights = Tetrahedron().instantiate_quadrature(degree, family=family)
            for x_degree in range(degree + 1):
                for y_degree in range(degree + 1 - x_degree):
                    z_degree = degree - x_degree - y_degree
                    res = sum(
                        w * pow(c[0], x_degree) * pow(c[1], y_degree) * pow(c[2], z_degree)
                        for w, c in zip(weights, coords, strict=True)
                    )

                    # weights sum up to 1, so compare with the integral divided by the volume 1/6
                    ref = (
                        6.0
                        * math.factorial(x_degree)
                        * math.factorial(y_degree)
                        * math.factorial(z_degree)
                        / math.factorial(degree + 3)
                    )
                    test.assertAlmostEqual(ref, res, places=4)

    # test integrating y^k1 (1 - x)^k2 on triangle using direct formulas
    for x_degree in range(5):
        for y_degree in range(5):
            coords, weights = Triangle().instantiate_quadrature(x_degree + y_degree, family=None)
            res = 0.5 * sum(
                w * pow(1.0 - c[1], x_degree) * pow(c[2], y_degree) for w, c in zip(weights, coords, strict=True)
            )

            ref = 1.0 / ((x_degree + y_degree + 2) * (y_degree + 1))
            test.assertAlmostEqual(ref, res, places=4)


@integrand
def _monomial_integrand(s: Sample, domain: Domain, exponents: wp.vec3):
    x = domain(s)
    return wp.pow(x[0], exponents[0]) * wp.pow(x[1], exponents[1]) * wp.pow(x[2], exponents[2])


def test_tetrahedron_regular_quadrature_families(test, device):
    res = 2
    vtx = np.stack(
        np.meshgrid(*(np.linspace(0.0, 1.0, res + 1),) * 3, indexing="ij"),
        axis=-1,
    ).reshape(-1, 3)
    tets = fem.utils.grid_to_tets(res, res, res)

    with wp.ScopedDevice(device):
        geo = fem.Tetmesh(
            wp.array(tets, dtype=int),
            wp.array(vtx, dtype=wp.vec3),
            build_bvh=False,
        )
        domain = fem.Cells(geo)

        for family in (None, "xiao_gimbutas", "witherden_vincent"):
            for order in (3, 4, 7):
                with test.subTest(family=family, order=order):
                    quadrature = fem.RegularQuadrature(domain, order=order, family=family)
                    test.assertIn(str(family), quadrature.name)

                    # Mixed monomial of total degree ``order``; exact over the unit cube
                    a = order // 3
                    b = (order - a) // 2
                    c = order - a - b
                    val = fem.integrate(
                        _monomial_integrand,
                        quadrature=quadrature,
                        values={"exponents": wp.vec3(a, b, c)},
                        output_dtype=float,
                    )
                    expected = 1.0 / ((a + 1) * (b + 1) * (c + 1))
                    test.assertAlmostEqual(float(val), expected, delta=1.0e-5)

        boundary = fem.BoundarySides(geo)
        with test.assertRaisesRegex(ValueError, "Unsupported quadrature family"):
            fem.RegularQuadrature(boundary, order=3, family="witherden_vincent")


def test_point_basis(test, device):
    geo = fem.Grid2D(res=wp.vec2i(2))

    domain = fem.Cells(geo)

    quadrature = fem.RegularQuadrature(domain, order=2, family=fem.Polynomial.GAUSS_LEGENDRE)
    point_basis = fem.PointBasisSpace(quadrature)

    point_space = fem.make_collocated_function_space(point_basis)
    point_test = fem.make_test(point_space, domain=domain)

    # Sample at particle positions
    self_int = fem.integrate(linear_form, fields={"u": point_test}, assembly="nodal")
    test.assertAlmostEqual(np.sum(self_int.numpy()), 1.0, places=5)

    # Sampling outside of particle positions
    other_quadrature = fem.RegularQuadrature(domain, order=0, family=fem.Polynomial.GAUSS_LEGENDRE)
    other_int = fem.integrate(linear_form, quadrature=other_quadrature, fields={"u": point_test})

    test.assertAlmostEqual(np.sum(other_int.numpy()), 0.0, places=5)

    # test point basis with a finite-radius rbf kernel and varying points per element
    points = wp.array([[0.25, 0.33], [0.33, 0.25], [0.8, 0.8]], dtype=wp.vec2)
    neighbour_points_squared_dist = 2 * (0.25 - 0.33) ** 2  # dist between points in the same cell
    cell0_center_squared_dist = (0.25 - 0.33) ** 2  # dist with cell center
    cell3_center_squared_dist = 2.0 * (0.75 - 0.8) ** 2  # dist with cell center

    pic = fem.PicQuadrature(domain, positions=points)

    test.assertEqual(pic.active_cell_count(), 2)
    test.assertEqual(pic.total_point_count(), 3)
    test.assertEqual(pic.max_points_per_element(), 2)

    rbf_radius = 0.1
    point_basis = fem.PointBasisSpace(
        pic,
        kernel_func=_rbf_kernel_func,
        kernel_grad_func=_rbf_kernel_grad_func,
        kernel_values={"radius": rbf_radius},
        distance_space="world",
    )
    point_space = fem.make_collocated_function_space(point_basis)
    point_test = fem.make_test(point_space, domain=domain)
    test.assertEqual(point_test.space_restriction.node_count(), 3)

    self_int = fem.integrate(linear_form, fields={"u": point_test}, quadrature=pic)
    np.testing.assert_allclose(
        self_int.numpy(),
        [
            0.125 * (1.0 + _rbf_kernel_func(neighbour_points_squared_dist, 0, rbf_radius)),
            0.125 * (1.0 + _rbf_kernel_func(neighbour_points_squared_dist, 0, rbf_radius)),
            0.25,
        ],
        rtol=2.0e-7,
    )

    other_int = fem.integrate(linear_form, quadrature=other_quadrature, fields={"u": point_test})
    np.testing.assert_allclose(
        other_int.numpy(),
        [
            0.25 * _rbf_kernel_func(cell0_center_squared_dist, 0, rbf_radius),
            0.25 * _rbf_kernel_func(cell0_center_squared_dist, 0, rbf_radius),
            0.25 * _rbf_kernel_func(cell3_center_squared_dist, 0, rbf_radius),
        ],
    )

    # integration of bilinear form
    linear_vec_space = fem.make_polynomial_space(geo, dtype=wp.vec2)
    linear_test = fem.make_test(linear_vec_space)
    point_trial = fem.make_trial(point_space)

    mat = fem.integrate(
        vector_divergence_form, fields={"u": linear_test, "q": point_trial}, quadrature=pic, output_dtype=float
    )
    test.assertEqual(mat.nrow, 9)
    test.assertEqual(mat.ncol, 3)
    test.assertEqual(mat.nnz_sync(), 12)

    # test gradient
    bsr_set_zero(mat, rows_of_blocks=3, cols_of_blocks=3)
    fem.interpolate(
        grad_field,
        fields={"p": point_trial},
        dest=mat,
        dest_space=fem.make_collocated_function_space(point_basis, dtype=wp.vec2),
    )
    test.assertEqual(mat.nnz_sync(), 2)
    assert_np_equal(mat.columns[: mat.nnz].numpy(), [1, 0])

    delta_points = np.array([0.25 - 0.33, 0.33 - 0.25])
    ref_grad = 2.0 * _rbf_kernel_grad_func(neighbour_points_squared_dist, 0, rbf_radius) * delta_points
    np.testing.assert_allclose(
        mat.values[: mat.nnz].numpy().reshape(2, 2),
        np.array([ref_grad, -ref_grad], dtype=float),
        rtol=1.0e-6,
    )


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_conditional_restriction_rebuild(test, device: DeviceLike):
    with wp.ScopedDevice(device):
        if not device.is_mempool_enabled:
            test.skipTest("CUDA memory pools are required")

        domain = fem.Cells(fem.Grid3D(res=wp.vec3i(2, 1, 1)))
        quadrature = fem.PicQuadrature(
            domain,
            positions=(
                wp.array([0, 0, 1, -1], dtype=int),
                wp.array([[0.2, 0.3, 0.4], [0.4, 0.3, 0.4], [0.6, 0.3, 0.4], [0.0] * 3], dtype=wp.vec3),
            ),
        )
        # Original-point indexing keeps this on the general builder, including its cold sort scratch.
        basis = fem.PointBasisSpace(quadrature, max_nodes_per_element=4, use_evaluation_point_index=False)
        space = fem.make_collocated_function_space(basis)
        partition = fem.make_space_partition(space_topology=basis.topology)
        restriction = fem.make_space_restriction(space_partition=partition, domain=domain)
        point_test = fem.make_test(space, space_restriction=restriction)

        # Warm the kernels, then capture with an empty store so scratch must be allocated
        # inside the callback rather than borrowed from a previous rebuild.
        restriction.rebuild(device=device)
        initial = fem.integrate(linear_form, quadrature=quadrature, fields={"u": point_test})
        np.testing.assert_allclose(initial.numpy(), [0.25, 0.25, 0.5, 0.0], rtol=1.0e-6)
        store = fem.TemporaryStore()
        condition = wp.ones(1, dtype=int)

        def rebuild():
            restriction.rebuild(device=device, temporary_store=store)

        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_if(condition, on_true=rebuild)

        for offsets, incidences in (
            ([0, 1, 3], [0, 1, 1]),
            ([0, 2, 3], [0, 0, 1]),
        ):
            previous = restriction.node_arg_value(device).dof_element_indices.numpy()[:3].copy()
            quadrature.cell_particle_offsets.assign(np.array(offsets, dtype=np.int32))
            condition.zero_()
            wp.capture_launch(capture.graph)
            np.testing.assert_array_equal(restriction.node_arg_value(device).dof_element_indices.numpy()[:3], previous)
            condition.fill_(1)
            wp.capture_launch(capture.graph)
            np.testing.assert_array_equal(
                restriction.node_arg_value(device).dof_element_indices.numpy()[:3], incidences
            )

        # The quadrature's integration map and weights still describe the initial
        # binning, so check the integral after restoring the original offsets.
        result = fem.integrate(linear_form, quadrature=quadrature, fields={"u": point_test})
        np.testing.assert_allclose(result.numpy(), [0.25, 0.25, 0.5, 0.0], rtol=1.0e-6)


def test_point_basis_evaluation_restriction(test, device):
    with wp.ScopedDevice(device):
        geometry = fem.Grid3D(res=wp.vec3i(2, 1, 1), env_count=2)
        domain = fem.Cells(geometry)
        quadrature = fem.PicQuadrature(
            domain,
            positions=(
                wp.array([0, 0, 0, 2, 3, -1], dtype=int),
                wp.array(
                    [[0.2, 0.3, 0.4], [0.4, 0.3, 0.4], [0.6, 0.3, 0.4], [0.2, 0.3, 0.4], [0.3, 0.4, 0.5], [0.0] * 3],
                    dtype=wp.vec3,
                ),
            ),
        )
        partial_geometry = fem.LinearGeometryPartition(geometry, partition_rank=0, partition_count=2)
        store = fem.TemporaryStore()

        def check_restriction(restriction, incidences, compact=True):
            partition = restriction.space_partition
            node_arg = restriction.node_arg_value(restriction.partition_element_offsets().device)
            references = [
                (p, incidences[n]) for p, n in enumerate(partition.space_node_indices().numpy()) if n in incidences
            ]
            expected_offsets = np.zeros(partition.node_count() + 1, dtype=np.int32)
            for p, _ in references:
                expected_offsets[p + 1] = 1
            np.cumsum(expected_offsets, out=expected_offsets)
            np.testing.assert_array_equal(restriction.partition_element_offsets().numpy(), expected_offsets)
            # Keep the live counter buffer attached for subsequent captured replays.
            test.assertEqual(int(restriction._node_count_dev.numpy()[0]), len(references))
            np.testing.assert_array_equal(
                restriction.node_partition_indices().numpy()[: len(references)], [p for p, _ in references]
            )
            np.testing.assert_array_equal(
                node_arg.dof_element_indices.numpy()[: len(references)], [pair[0] for _, pair in references]
            )
            np.testing.assert_array_equal(
                node_arg.dof_indices_in_element.numpy()[: len(references)], [pair[1] for _, pair in references]
            )
            if compact:
                capacity = min(
                    partition.node_count(),
                    restriction.domain.element_count() * restriction.space_topology.MAX_NODES_PER_ELEMENT,
                )
                for output in (
                    restriction.node_partition_indices(),
                    node_arg.dof_element_indices,
                    node_arg.dof_indices_in_element,
                ):
                    test.assertLessEqual(output.shape[0], capacity)

        for partial in (False, True):
            for capacity in (8, 2, 1):
                basis = fem.PointBasisSpace(quadrature, max_nodes_per_element=capacity, use_evaluation_point_index=True)
                space = fem.make_collocated_function_space(basis)
                partition = fem.make_space_partition(
                    space_topology=basis.topology,
                    geometry_partition=partial_geometry if partial else domain.geometry_partition,
                    environment_first=True,
                    with_halo=False,
                    max_node_count=6,
                    temporary_store=store,
                )
                restriction = fem.make_space_restriction(
                    space_partition=partition, domain=domain, temporary_store=store
                )
                incidences = {n: (0, n) for n in range(min(capacity, 3))}
                if not partial:
                    incidences.update({3: (2, 0), 4: (3, 0)})
                check_restriction(restriction, incidences)
                point_test = fem.make_test(space, space_restriction=restriction)
                result = fem.integrate(linear_form, quadrature=quadrature, fields={"u": point_test}).numpy()
                expected = np.array(
                    [
                        0 if n not in incidences else 0.5 / (3 if n < 3 else 1)
                        for n in partition.space_node_indices().numpy()
                    ]
                )
                np.testing.assert_allclose(result, expected, rtol=1.0e-6)

                if partial and capacity == 1:
                    whole_partition = fem.make_space_partition(space_topology=basis.topology)
                    partial_restriction = fem.make_space_restriction(
                        space_partition=whole_partition,
                        domain=fem.Cells(partial_geometry),
                        temporary_store=store,
                    )
                    test.assertLess(partial_restriction.domain.element_count(), whole_partition.node_count())
                    check_restriction(partial_restriction, incidences)

                if not partial and capacity == 8:
                    # Reuse the restriction across zero, one, and many active nodes.
                    old_offsets = quadrature.cell_particle_offsets.numpy().copy()
                    for offsets, expected in (([0, 0, 0, 0, 0], {}), ([0, 0, 0, 0, 1], {0: (3, 0)})):
                        quadrature.cell_particle_offsets.assign(np.array(offsets, dtype=np.int32))
                        partition.rebuild(device=device, temporary_store=store)
                        restriction.rebuild(device=device, temporary_store=store)
                        check_restriction(restriction, expected)
                    quadrature.cell_particle_offsets.assign(old_offsets)
                    partition.rebuild(device=device, temporary_store=store)
                    restriction.rebuild(device=device, temporary_store=store)
                    check_restriction(restriction, incidences)

                    # Replacing restriction buffers must preserve arrays retained by callers.
                    retained_store = fem.TemporaryStore()
                    retained_restriction = fem.make_space_restriction(
                        space_partition=partition, domain=domain, temporary_store=retained_store
                    )
                    retained = (
                        retained_restriction.partition_element_offsets(),
                        retained_restriction.node_partition_indices(),
                    )
                    snapshots = [array.numpy().copy() for array in retained]
                    retained_restriction.space_partition = fem.make_space_partition(
                        space_topology=basis.topology, environment_first=True, max_node_count=1
                    )
                    test.assertLess(retained_restriction.space_partition.node_count(), partition.node_count())
                    retained_restriction.rebuild(device=device, temporary_store=retained_store)
                    scratch = retained_store.borrow(shape=retained[0].shape, dtype=int, device=device)
                    scratch.fill_(-1)
                    for array, snapshot in zip(retained, snapshots, strict=True):
                        np.testing.assert_array_equal(array.numpy(), snapshot)

                if device.is_cuda and not partial and capacity in (8, 1):
                    # Both builders must replace persistent buffers when the device changes.
                    for target in (wp.get_device("cpu"), device):
                        restriction.rebuild(device=target, temporary_store=store)
                        check_restriction(restriction, incidences)
                        test.assertEqual(restriction.partition_element_offsets().device, target)
                        test.assertEqual(restriction.node_arg_value(target).dof_element_indices.device, target)

                if device.is_cuda and not partial and capacity == 2:
                    for _ in range(2):
                        partition.rebuild(device=device, temporary_store=store)
                        restriction.rebuild(device=device, temporary_store=store)
                    # Warm scratch buffers make ordinary capture independent of callback allocation handling.
                    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
                        partition.rebuild(device=device, temporary_store=store)
                        restriction.rebuild(device=device, temporary_store=store)
                    old_offsets = quadrature.cell_particle_offsets.numpy().copy()
                    quadrature.cell_particle_offsets.assign(np.array([0, 1, 2, 4, 5], dtype=np.int32))
                    wp.capture_launch(capture.graph)
                    changed = {0: (0, 0), 1: (1, 0), 2: (2, 0), 3: (2, 1), 4: (3, 0)}
                    check_restriction(restriction, changed)
                    quadrature.cell_particle_offsets.assign(old_offsets)
                    wp.capture_launch(capture.graph)
                    check_restriction(restriction, incidences)

        # A subset domain retains the generic path and its domain-local cell indices.
        basis = fem.PointBasisSpace(quadrature, max_nodes_per_element=8, use_evaluation_point_index=True)
        partition = fem.make_space_partition(space_topology=basis.topology)
        subset = fem.Subdomain(domain, element_indices=wp.array([0, 3], dtype=int))
        restriction = fem.make_space_restriction(space_partition=partition, domain=subset, temporary_store=store)
        check_restriction(restriction, {0: (0, 0), 1: (0, 1), 2: (0, 2), 4: (1, 0)}, compact=False)

        # A deliberately smaller partition excludes otherwise valid point nodes.
        partition = fem.make_space_partition(
            space_topology=basis.topology, environment_first=True, max_node_count=1, temporary_store=store
        )
        test.assertEqual(partition.node_count(), 1)
        test.assertEqual(np.count_nonzero(np.isin(partition.space_node_indices().numpy(), np.arange(5))), 1)
        restriction = fem.make_space_restriction(space_partition=partition, domain=domain, temporary_store=store)
        check_restriction(restriction, {0: (0, 0), 1: (0, 1), 2: (0, 2), 3: (2, 0), 4: (3, 0)})


def test_discontinuous_restriction(test, device):
    with wp.ScopedDevice(device):
        geometry = fem.Grid2D(res=wp.vec2i(2, 1))
        domain = fem.Cells(geometry)
        discontinuous = fem.make_polynomial_space(geometry, degree=1, discontinuous=True)
        continuous = fem.make_polynomial_space(geometry, degree=1)
        # Built-in evaluation indices are unique; custom rules need not guarantee this.
        nodal = fem.NodalQuadrature(domain, continuous)
        point_basis = fem.PointBasisSpace(nodal)
        evaluation_basis = fem.PointBasisSpace(nodal, use_evaluation_point_index=True)
        repeated_basis = fem.PointBasisSpace(_RepeatedLocalQuadrature(domain), use_evaluation_point_index=True)
        test.assertFalse(point_basis.topology.has_unique_node_incidence())
        test.assertTrue(evaluation_basis.topology.has_unique_node_incidence())
        test.assertTrue(discontinuous.topology.has_unique_node_incidence())
        test.assertFalse(discontinuous.topology.trace().has_unique_node_incidence())

        for topology, cell_nodes in (
            (discontinuous.topology, [[0, 1, 2, 3], [4, 5, 6, 7]]),
            (evaluation_basis.topology, [[0, 1, 2, 3], [4, 5, 6, 7]]),
            (point_basis.topology, [[0, 1, 2, 3], [2, 3, 4, 5]]),
            (repeated_basis.topology, [[0, 0], [1, 1]]),
        ):
            for cells in ([0, 1], [1, 1]):
                # Explicit Subdomains can repeat cells and must retain every incidence.
                restricted_domain = (
                    domain if cells == [0, 1] else fem.Subdomain(domain, element_indices=wp.array(cells, dtype=int))
                )
                restriction = fem.make_space_restriction(space_topology=topology, domain=restricted_domain)
                expected = [[] for _ in range(topology.node_count())]
                for element, cell in enumerate(cells):
                    for local, node in enumerate(cell_nodes[cell]):
                        expected[node].append((element, local))
                offsets = np.concatenate(([0], np.cumsum([len(entries) for entries in expected])))
                np.testing.assert_array_equal(restriction.partition_element_offsets().numpy(), offsets)
                test.assertEqual(restriction.node_count_sync(), sum(bool(entries) for entries in expected))
                node_arg = restriction.node_arg_value(device)
                elements = node_arg.dof_element_indices.numpy()
                local_indices = node_arg.dof_indices_in_element.numpy()
                for node, entries in enumerate(expected):
                    actual = list(
                        zip(
                            elements[offsets[node] : offsets[node + 1]],
                            local_indices[offsets[node] : offsets[node + 1]],
                            strict=True,
                        )
                    )
                    test.assertEqual(sorted(actual), sorted(entries))

        def workspace_bytes(cell_count):
            large_geometry = fem.Grid2D(res=wp.vec2i(cell_count, 1))
            space = fem.make_polynomial_space(large_geometry, degree=1, discontinuous=True)
            partition = fem.make_space_partition(space_topology=space.topology)
            small_domain = fem.Cells(
                fem.LinearGeometryPartition(large_geometry, partition_rank=0, partition_count=cell_count)
            )
            # Exclude geometry and argument initialization from restriction workspace.
            fem.make_space_restriction(space_partition=partition, domain=small_domain)
            allocated = 0
            allocator = wp.get_device(device).get_allocator()
            allocate = allocator.allocate

            def record_allocation(size):
                nonlocal allocated
                allocated += size
                return allocate(size)

            store = fem.TemporaryStore()
            with patch.object(allocator, "allocate", record_allocation):
                restriction = fem.make_space_restriction(
                    space_partition=partition, domain=small_domain, temporary_store=store
                )
            test.assertEqual(restriction.node_count_sync(), 4)
            return partition.node_count(), allocated

        # For one selected cell, increasing the full partition only grows its offsets.
        small_nodes, small_bytes = workspace_bytes(16)
        large_nodes, large_bytes = workspace_bytes(32)
        test.assertLessEqual(large_bytes - small_bytes, (large_nodes - small_nodes) * wp.types.type_size_in_bytes(int))


def test_point_basis_gradient_identity(test, device):
    """Verify that point bases with different gradient functions do not share evaluators."""
    with wp.ScopedDevice(device):
        geo = fem.Grid2D(res=wp.vec2i(1))
        quadrature = fem.RegularQuadrature(fem.Cells(geo), order=0)
        kernel_values = {"radius": 1.0}

        # Prime the cache with a gradient-capable basis before constructing its gradientless sibling.
        fem.PointBasisSpace(
            quadrature,
            kernel_func=_rbf_kernel_func,
            kernel_grad_func=_rbf_kernel_grad_func,
            kernel_values=kernel_values,
        )
        basis_without_gradient = fem.PointBasisSpace(
            quadrature,
            kernel_func=_rbf_kernel_func,
            kernel_values=kernel_values,
        )

        point_field = fem.make_collocated_function_space(basis_without_gradient).make_field()
        point_field.dof_values.fill_(1.0)
        dest = fem.make_polynomial_space(geo, dtype=wp.vec2).make_field()
        fem.interpolate(grad_field, fields={"p": point_field}, dest=dest)

        np.testing.assert_array_equal(dest.dof_values.numpy(), np.zeros((4, 2)))


def test_point_basis_kernel_module_identity(test, device):
    """Verify that same-named kernels from different modules do not share evaluators."""
    with wp.ScopedDevice(device):
        geo = fem.Grid2D(res=wp.vec2i(1))
        quadrature = fem.RegularQuadrature(fem.Cells(geo), order=0)

        basis_one = fem.PointBasisSpace(quadrature, kernel_func=function_cache_module_1.point_kernel_func)
        basis_two = fem.PointBasisSpace(quadrature, kernel_func=function_cache_module_2.point_kernel_func)
        dest = fem.make_polynomial_space(geo).make_field()

        # Unit dofs make each result depend only on the selected constant-valued kernel.
        point_field_one = fem.make_collocated_function_space(basis_one).make_field()
        point_field_one.dof_values.fill_(1.0)
        fem.interpolate(point_field_one, dest=dest)
        np.testing.assert_array_equal(dest.dof_values.numpy(), np.ones(4))

        point_field_two = fem.make_collocated_function_space(basis_two).make_field()
        point_field_two.dof_values.fill_(1.0)
        fem.interpolate(point_field_two, dest=dest)
        np.testing.assert_array_equal(dest.dof_values.numpy(), np.full(4, 2.0))


def test_point_basis_gradient_module_identity(test, device):
    """Verify that same-named gradient kernels from different modules do not share evaluators."""
    with wp.ScopedDevice(device):
        geo = fem.Grid2D(res=wp.vec2i(1))
        quadrature = fem.RegularQuadrature(fem.Cells(geo), order=0)

        basis_one = fem.PointBasisSpace(
            quadrature,
            kernel_func=function_cache_module_1.point_kernel_func,
            kernel_grad_func=function_cache_module_1.point_kernel_grad_func,
        )
        basis_two = fem.PointBasisSpace(
            quadrature,
            kernel_func=function_cache_module_1.point_kernel_func,
            kernel_grad_func=function_cache_module_2.point_kernel_grad_func,
        )
        dest = fem.make_polynomial_space(geo, dtype=wp.vec2).make_field()

        # Unit dofs make the zero/nonzero result depend only on the selected gradient function.
        point_field_one = fem.make_collocated_function_space(basis_one).make_field()
        point_field_one.dof_values.fill_(1.0)
        fem.interpolate(grad_field, fields={"p": point_field_one}, dest=dest)
        np.testing.assert_array_equal(dest.dof_values.numpy(), np.zeros((4, 2)))

        point_field_two = fem.make_collocated_function_space(basis_two).make_field()
        point_field_two.dof_values.fill_(1.0)
        fem.interpolate(grad_field, fields={"p": point_field_two}, dest=dest)
        test.assertGreater(np.linalg.norm(dest.dof_values.numpy()), 0.0)


def test_particle_quadratures(test, device):
    geo = fem.Grid2D(res=wp.vec2i(2))

    domain = fem.Cells(geo)

    # Explicit quadrature
    points, weights = domain.reference_element().prototype.instantiate_quadrature(
        order=4, family=fem.Polynomial.GAUSS_LEGENDRE
    )
    points_per_cell = len(points)

    points = points * domain.element_count()
    weights = weights * domain.element_count()

    points = wp.array(points, shape=(domain.element_count(), points_per_cell), dtype=Coords, device=device)
    weights = wp.array(weights, shape=(domain.element_count(), points_per_cell), dtype=float, device=device)

    explicit_quadrature = fem.ExplicitQuadrature(domain, points, weights)

    test.assertEqual(explicit_quadrature.max_points_per_element(), points_per_cell)
    test.assertEqual(explicit_quadrature.total_point_count(), points_per_cell * geo.cell_count())

    # test integration accuracy
    val = fem.integrate(_bicubic, quadrature=explicit_quadrature)
    test.assertAlmostEqual(val, 1.0 / 16, places=5)

    # test indexing validity
    arr = wp.empty(explicit_quadrature.total_point_count(), dtype=float)
    fem.interpolate(piecewise_constant, dest=arr, at=explicit_quadrature)
    assert_np_equal(arr.numpy(), np.arange(geo.cell_count()).repeat(points_per_cell))

    # PIC quadrature
    element_indices = wp.array([3, 3, 2], dtype=int, device=device)
    element_coords = wp.array(
        [
            [0.25, 0.5, 0.0],
            [0.5, 0.25, 0.0],
            [0.5, 0.5, 0.0],
        ],
        dtype=Coords,
        device=device,
    )

    pic_quadrature = fem.PicQuadrature(domain, positions=(element_indices, element_coords))

    test.assertEqual(pic_quadrature.max_points_per_element(), 2)
    test.assertEqual(pic_quadrature.total_point_count(), 3)
    test.assertEqual(pic_quadrature.active_cell_count(), 2)

    # Test integration accuracy
    val = fem.integrate(piecewise_constant, quadrature=pic_quadrature)
    test.assertAlmostEqual(val, 1.25, places=5)

    # Test differentiability of PicQuadrature w.r.t positions and measures
    points = wp.array([[0.25, 0.33], [0.33, 0.25], [0.8, 0.8]], dtype=wp.vec2, device=device, requires_grad=True)
    measures = wp.ones(3, dtype=float, device=device, requires_grad=True)

    tape = wp.Tape()
    with tape:
        pic = fem.PicQuadrature(domain, positions=points, measures=measures, requires_grad=True)

    pic.arg_value(device).cell_particle_coords.grad.fill_(1.0)
    pic.arg_value(device).cell_particle_fraction.grad.fill_(1.0)
    tape.backward()

    assert_np_equal(points.grad.numpy(), np.full((3, 2), 2.0))  # == 1.0 / cell_size
    assert_np_equal(measures.grad.numpy(), np.full(3, 4.0))  # == 1.0 / cell_area


def test_pic_quadrature_cache_across_geometries(test, device):
    with wp.ScopedDevice(device):
        geometries = (
            (fem.Grid3D(res=wp.vec3i(2, 1, 1)), 0.5),
            (fem.Grid2D(res=wp.vec2i(2, 1), bounds_hi=wp.vec2(2.0, 2.0)), 2.0),
        )

        for geometry, expected_integral in geometries:
            domain = fem.Cells(geometry)
            quadrature = fem.PicQuadrature(
                domain,
                positions=(
                    wp.array([1], dtype=int, device=device),
                    wp.full(1, wp.vec3(0.5), dtype=wp.vec3, device=device),
                ),
            )

            basis = fem.PointBasisSpace(quadrature)
            space = fem.make_collocated_function_space(basis)
            restriction = fem.make_space_restriction(space_topology=space.topology, domain=domain)
            test.assertEqual(restriction.node_count(), 1)
            test.assertAlmostEqual(
                fem.integrate(piecewise_constant, quadrature=quadrature, domain=domain, device=device),
                expected_integral,
            )


def test_explicit_quadrature_cache_across_geometries(test, device):
    geometries = (
        (fem.Grid3D(res=wp.vec3i(2, 1, 1)), 0.5),
        (fem.Grid2D(res=wp.vec2i(2, 1), bounds_hi=wp.vec2(2.0, 2.0)), 2.0),
    )

    for geometry, expected_integral in geometries:
        domain = fem.Cells(geometry)
        points = wp.full((geometry.cell_count(), 1), wp.vec3(0.5), dtype=wp.vec3, device=device)
        weights = wp.full((geometry.cell_count(), 1), 1.0, dtype=float, device=device)
        quadrature = fem.ExplicitQuadrature(domain, points, weights)

        test.assertAlmostEqual(
            fem.integrate(piecewise_constant, quadrature=quadrature, domain=domain, device=device),
            expected_integral,
        )


def test_nodal_quadrature_cache_across_domains(test, device):
    geometry = fem.Grid2D(res=wp.vec2i(2))
    space = fem.make_polynomial_space(geometry, degree=1)
    whole_domain = fem.Cells(geometry)
    partition = fem.LinearGeometryPartition(geometry, 2, 4, device=device)
    partition_domain = fem.Cells(partition)

    for domain, expected_integral in ((whole_domain, 1.5), (partition_domain, 0.5)):
        quadrature = fem.NodalQuadrature(domain, space)
        test.assertAlmostEqual(
            fem.integrate(piecewise_constant, quadrature=quadrature, domain=domain, device=device),
            expected_integral,
        )


def test_gimp_quadrature(test, device):
    """Test GIMP quadrature for particles spanning multiple cells."""

    geo = fem.Grid2D(res=wp.vec2i(2))
    domain = fem.Cells(geo)

    # Let's define 2 particles, each contributing to multiple cells (4 total evaluations)
    # Particle 0 overlaps cells 0, 1; Particle 1 overlaps cells 2, 3
    cell_indices = wp.array(
        [[0, 1], [2, 3]],  # shape=(2,2)
        dtype=int,
        device=device,
    )
    coords = wp.array(
        [
            [[0.25, 0.25, 0.0], [0.75, 0.25, 0.0]],  # Particle 0 in cell 0 and 1
            [[0.25, 0.75, 0.0], [0.75, 0.75, 0.0]],  # Particle 1 in cell 2 and 3
        ],
        dtype=Coords,
        device=device,
    )
    # Each "particle fraction" gives what fraction of the measure is in each cell overlap
    # For simplicity, split evenly: each overlapping cell gets 50% of the particle measure
    particle_fraction = wp.array(
        [[0.5, 0.5], [0.5, 0.5]],  # shape=(2,2)
        dtype=float,
        device=device,
    )

    # Shape: (num_particles, elements_per_particle)
    gimp_quadrature = fem.PicQuadrature(
        domain,
        (cell_indices, coords, particle_fraction),
    )

    # There are 2 unique particles, 4 total evaluation points (2*2 overlaps).
    test.assertEqual(gimp_quadrature.total_point_count(), 2)
    test.assertEqual(gimp_quadrature.evaluation_point_count(), 4)
    test.assertEqual(gimp_quadrature.max_points_per_element(), 1)  # each (2x2) cell gets at most 1

    # Now let's check the mapping: for each evaluation we should get the right cell, coords, and weight
    # The cells each have 1 GIMP "particle overlap"
    offsets = gimp_quadrature.cell_particle_offsets.numpy()
    indices = gimp_quadrature.cell_particle_indices.numpy()
    fractions = gimp_quadrature._cell_particle_fraction.numpy()
    coords_flat = gimp_quadrature._cell_particle_coords.numpy()
    # Build map: For cell in range(geo.cell_count()), collect indices into evaluation points
    found = {}
    for cell in range(geo.cell_count()):
        lo = offsets[cell]
        hi = offsets[cell + 1]
        found[cell] = []
        for eval_idx in range(lo, hi):
            pi = indices[eval_idx]  # particle index (row in our 2x2 arrays)
            # Find the per-particle entry this cell matched for
            for j in range(cell_indices.shape[1]):
                if cell_indices.numpy()[pi, j] == cell:
                    found[cell].append(
                        {"particle": pi, "coords": coords.numpy()[pi, j], "fraction": particle_fraction.numpy()[pi, j]}
                    )
    # Cells 0,1,2,3 each should get one particle overlap
    assert all(len(v) == 1 for v in found.values())
    np.testing.assert_allclose(found[0][0]["coords"], [0.25, 0.25, 0.0], rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(found[1][0]["coords"], [0.75, 0.25, 0.0], rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(found[2][0]["coords"], [0.25, 0.75, 0.0], rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(found[3][0]["coords"], [0.75, 0.75, 0.0], rtol=1e-5, atol=1e-8)
    test.assertAlmostEqual(found[0][0]["fraction"], 0.5)
    test.assertAlmostEqual(found[1][0]["fraction"], 0.5)
    test.assertAlmostEqual(found[2][0]["fraction"], 0.5)
    test.assertAlmostEqual(found[3][0]["fraction"], 0.5)

    # Check that integration with GIMP quadrature works and returns correct result with constant function
    total_volume = fem.integrate(piecewise_constant, quadrature=gimp_quadrature)
    test.assertAlmostEqual(total_volume, 0.5 * (0 + 1 + 2 + 3) / 4.0, places=5)


def test_nodal_quadrature(test, device):
    geo = fem.Grid2D(res=wp.vec2i(2))

    domain = fem.Cells(geo)

    space = fem.make_polynomial_space(geo, degree=2, discontinuous=True, family=fem.Polynomial.GAUSS_LEGENDRE)
    nodal_quadrature = fem.NodalQuadrature(domain, space)

    test.assertEqual(nodal_quadrature.max_points_per_element(), 9)
    test.assertEqual(nodal_quadrature.total_point_count(), 9 * geo.cell_count())

    val = fem.integrate(_bicubic, quadrature=nodal_quadrature)
    test.assertAlmostEqual(val, 1.0 / 16, places=5)

    # test accessing data associated to a given node

    piecewise_constant_space = fem.make_polynomial_space(geo, degree=1)
    geo_partition = fem.LinearGeometryPartition(geo, 2, 4)
    assert geo_partition.cell_count() == 1

    space_partition = fem.make_space_partition(
        space_topology=piecewise_constant_space.topology, geometry_partition=geo_partition, with_halo=False
    )

    field = fem.make_discrete_field(piecewise_constant_space, space_partition=space_partition)

    partition_domain = fem.Cells(geo_partition)
    partition_nodal_quadrature = fem.NodalQuadrature(partition_domain, piecewise_constant_space)

    partition_node_values = wp.full(value=5.0, shape=space_partition.node_count(), dtype=float)
    val = fem.integrate(
        _value_at_node,
        quadrature=partition_nodal_quadrature,
        fields={"f": field},
        values={"values": partition_node_values},
    )
    test.assertAlmostEqual(val, 5.0 / geo.cell_count(), places=5)

    u_test = fem.make_test(space)
    fem.integrate(_test_node_index, assembly="nodal", fields={"u": u_test})


# -- Device setup and test registration --


class TestFemQuadrature(unittest.TestCase):
    def test_tetrahedron_quadrature_rules(self):
        """Verify exactness of tetrahedral rules and Witherden and Vincent symmetry."""
        families = (
            (None, (1, 4, 6, 11, 14, 23, 31, 43, 56, 73)),
            ("xiao_gimbutas", (1, 4, 6, 11, 14, 23, 31, 43, 56, 73)),
            ("witherden_vincent", (1, 4, 8, 14, 14, 24, 35, 46, 59, 81)),
        )
        for family, point_counts in families:
            for degree, point_count in enumerate(point_counts, start=1):
                with self.subTest(family=family, degree=degree):
                    coords, weights = Tetrahedron.instantiate_quadrature(degree, family=family)
                    points = np.asarray(coords)
                    weights = np.asarray(weights)
                    self.assertEqual(points.shape, (point_count, 3))
                    self.assertEqual(weights.shape, (point_count,))
                    self.assertTrue(np.all(points > 0.0))
                    self.assertTrue(np.all(points.sum(axis=1) < 1.0))
                    self.assertTrue(np.all(weights > 0.0))

                    # Integrals of x^i y^j z^k on the unit tetrahedron, normalized by its volume.
                    powers = [
                        (i, j, k)
                        for i in range(degree + 1)
                        for j in range(degree + 1 - i)
                        for k in range(degree + 1 - i - j)
                    ]
                    expected = [
                        6 * factorial(i) * factorial(j) * factorial(k) / factorial(i + j + k + 3) for i, j, k in powers
                    ]
                    monomials = np.prod(points[:, None, :] ** powers, axis=2)
                    np.testing.assert_allclose(weights @ monomials, expected, rtol=5.0e-14, atol=0.0)

                    if family == "witherden_vincent":
                        barycentric = np.column_stack((points, 1.0 - points.sum(axis=1)))
                        # All 24 vertex permutations must preserve the nodes and their weights.
                        # Match geometrically to allow for rounding in the fourth coordinate.
                        for permutation in permutations(range(4)):
                            with self.subTest(permutation=permutation):
                                permuted = barycentric[:, permutation]
                                distances = np.max(np.abs(permuted[:, None, :] - barycentric[None, :, :]), axis=2)
                                matches = np.argmin(distances, axis=1)
                                self.assertEqual(len(np.unique(matches)), point_count)
                                np.testing.assert_allclose(permuted, barycentric[matches], rtol=0.0, atol=2.0e-15)
                                np.testing.assert_allclose(weights, weights[matches], rtol=5.0e-14, atol=0.0)

    def test_tetrahedron_quadrature_family_validation(self):
        """Verify order bounds and that tetrahedral families are rejected on other elements."""
        for family in (None, "xiao_gimbutas", "witherden_vincent"):
            with self.subTest(family=family):
                coords, weights = Tetrahedron.instantiate_quadrature(0, family=family)
                np.testing.assert_allclose(np.asarray(coords), [[0.25, 0.25, 0.25]])
                np.testing.assert_allclose(np.asarray(weights), [1.0])

                with self.assertRaisesRegex(NotImplementedError, "up to order 10"):
                    Tetrahedron.instantiate_quadrature(11, family=family)

        for element in (Triangle, Cube, LinearEdge):
            for family in ("xiao_gimbutas", "witherden_vincent"):
                with self.subTest(element=element.__name__, family=family):
                    with self.assertRaisesRegex(ValueError, "Unsupported quadrature family"):
                        element.instantiate_quadrature(3, family=family)

        with self.assertRaisesRegex(ValueError, "Unsupported quadrature family"):
            Tetrahedron.instantiate_quadrature(3, family="witherden-vincent")

    def test_triangle_quadrature_exactness(self):
        """Verify that triangle rules integrate every monomial up to their order exactly."""
        # The tabulated default rules stop at order 8, so cover higher orders as well.
        for family in (None, Polynomial.GAUSS_LEGENDRE):
            for order in range(11):
                with self.subTest(family=family, order=order):
                    coords, weights = Triangle.instantiate_quadrature(order, family=family)
                    points = np.asarray(coords, dtype=np.float64)
                    weights = np.asarray(weights, dtype=np.float64)

                    powers = [(i, j) for i in range(order + 1) for j in range(order + 1 - i)]
                    # Integrals of x^i y^j on the reference triangle, whose measure is 1/2;
                    # the quadrature weights are normalized to sum to 1.
                    expected = [factorial(i) * factorial(j) / factorial(i + j + 2) for i, j in powers]
                    monomials = np.prod(points[:, None, :2] ** powers, axis=2)

                    np.testing.assert_allclose(0.5 * (weights @ monomials), expected, rtol=1.0e-12, atol=1.0e-15)

    def test_point_basis_rejects_invalid_kernel_argument_types(self):
        """Verify that invalid radial-kernel annotations report a type error."""
        with wp.ScopedDevice("cpu"):
            geo = fem.Grid2D(res=wp.vec2i(1))
            quadrature = fem.RegularQuadrature(fem.Cells(geo), order=0)

            with self.assertRaisesRegex(
                TypeError,
                r"Radial kernel '_invalid_rbf_kernel_func' argument types must be "
                r"\(float32, int32\), got \(int32, int32\)",
            ):
                fem.PointBasisSpace(quadrature, kernel_func=_invalid_rbf_kernel_func)


devices = get_test_devices()

add_function_test(TestFemQuadrature, "test_regular_quadrature", test_regular_quadrature)
add_function_test(
    TestFemQuadrature,
    "test_tetrahedron_regular_quadrature_families",
    test_tetrahedron_regular_quadrature_families,
    devices=devices,
)
add_function_test(TestFemQuadrature, "test_nodal_quadrature", test_nodal_quadrature)
add_function_test(
    TestFemQuadrature,
    "test_nodal_quadrature_cache_across_domains",
    test_nodal_quadrature_cache_across_domains,
    devices=devices,
)
add_function_test(TestFemQuadrature, "test_particle_quadratures", test_particle_quadratures)
add_function_test(
    TestFemQuadrature,
    "test_pic_quadrature_cache_across_geometries",
    test_pic_quadrature_cache_across_geometries,
    devices=devices,
)
add_function_test(
    TestFemQuadrature,
    "test_explicit_quadrature_cache_across_geometries",
    test_explicit_quadrature_cache_across_geometries,
    devices=devices,
)
add_function_test(TestFemQuadrature, "test_gimp_quadrature", test_gimp_quadrature)
add_function_test(TestFemQuadrature, "test_point_basis", test_point_basis)
add_function_test(
    TestFemQuadrature,
    "test_conditional_restriction_rebuild",
    test_conditional_restriction_rebuild,
    devices=get_cuda_test_devices_with_mempool(),
)
add_function_test(
    TestFemQuadrature,
    "test_point_basis_evaluation_restriction",
    test_point_basis_evaluation_restriction,
    devices=devices,
)
add_function_test(TestFemQuadrature, "test_discontinuous_restriction", test_discontinuous_restriction, devices=devices)
add_function_test(
    TestFemQuadrature, "test_point_basis_gradient_identity", test_point_basis_gradient_identity, devices=devices
)
add_function_test(
    TestFemQuadrature,
    "test_point_basis_kernel_module_identity",
    test_point_basis_kernel_module_identity,
    devices=devices,
)
add_function_test(
    TestFemQuadrature,
    "test_point_basis_gradient_module_identity",
    test_point_basis_gradient_module_identity,
    devices=devices,
)

if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
