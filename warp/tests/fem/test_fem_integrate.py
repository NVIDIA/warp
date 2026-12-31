# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
import unittest

import numpy as np

import warp as wp
import warp.fem as fem
from warp._src.fem.integrate import _fem_bsr_triplet_maps
from warp.examples.fem import utils as fem_example_utils
from warp.fem import (
    D,
    Domain,
    Field,
    Sample,
    curl,
    div,
    grad,
    integrand,
    normal,
)
from warp.fem.utils import grid_to_tets
from warp.sparse import bsr_copy, bsr_set_zero, bsr_zeros
from warp.tests.fem.utils import (
    bilinear_field,
    bilinear_form,
    grad_field,
    linear_form,
    piecewise_constant,
    scaled_linear_form,
)
from warp.tests.unittest_utils import *

# -- Local integrands/kernels used only by tests in this file --


@wp.kernel
def atomic_sum(v: wp.array[float], sum: wp.array[float]):
    i = wp.tid()
    wp.atomic_add(sum, 0, v[i])


@integrand
def vector_divergence_form(s: Sample, u: Field, q: Field):
    return div(u, s) * q(s)


@integrand
def vector_grad_form(s: Sample, u: Field, q: Field):
    return wp.dot(u(s), grad(q, s))


@integrand
def vector_boundary_form(domain: Domain, s: Sample, u: Field, q: Field):
    return wp.dot(u(s) * q(s), normal(domain, s))


@integrand
def tensor_divergence_form(s: Sample, tau: Field, v: Field):
    return wp.dot(div(tau, s), v(s))


@integrand
def tensor_grad_form(s: Sample, tau: Field, v: Field):
    return wp.ddot(wp.transpose(tau(s)), grad(v, s))


@integrand
def tensor_boundary_form(domain: Domain, s: Sample, tau: Field, v: Field):
    return wp.dot(tau(s) * v(s), normal(domain, s))


@integrand
def grad_decomposition(s: Sample, u: Field, v: Field):
    return wp.length_sq(grad(u, s) * v(s) - D(u, s) * v(s) - wp.cross(curl(u, s), v(s)))


@integrand
def scaled_bilinear_form(s: Sample, u: Field, v: Field, scale: wp.array[float]):
    return u(s) * v(s) * scale[0]


@integrand
def deterministic_bilinear_form(s: Sample, u: Field, v: Field):
    return u(s) * v(s)


@wp.func
def constant_point_kernel(distance_squared: float, point_index: int):
    return 1.0


@integrand
def indexed_scaled_linear_form(s: Sample, u: Field, scale: wp.array[float]):
    return u(s) * scale[0] * (1.0 + 0.125 * float(s.qp_index))


@integrand
def vector_component_form(s: Sample, v: Field):
    return v(s)[0]


@integrand
def first_sample_form(s: Sample, u: Field):
    return u(s) * float(s.element_index + 1)


@integrand
def unused_bilinear_form(s: Sample, u: Field, v: Field):
    return 0.0


# -- Test functions --


def test_integrate_gradient(test, device):
    with wp.ScopedDevice(device):
        # Grid geometry
        geo = fem.Grid2D(res=wp.vec2i(5))

        # Domain and function spaces
        domain = fem.Cells(geometry=geo)
        quadrature = fem.RegularQuadrature(domain=domain, order=3)

        scalar_space = fem.make_polynomial_space(geo, degree=3)

        u = scalar_space.make_field()
        u.dof_values = wp.zeros_like(u.dof_values, requires_grad=True)

        result = wp.empty(dtype=wp.float32, shape=(1), requires_grad=True)
        tape = wp.Tape()

        # forward pass
        with tape:
            fem.integrate(linear_form, quadrature=quadrature, fields={"u": u}, output=result)
        tape.backward(result)

        test_field = fem.make_test(space=scalar_space, domain=domain)

        u_adj = wp.empty_like(u.dof_values, requires_grad=True)
        scale = wp.ones(1, requires_grad=True)
        loss = wp.zeros(1, requires_grad=True)

        tape2 = wp.Tape()
        with tape2:
            fem.integrate(
                scaled_linear_form,
                quadrature=quadrature,
                fields={"u": test_field},
                values={"scale": scale},
                assembly="generic",
                output=u_adj,
            )
            wp.launch(atomic_sum, dim=u_adj.shape, inputs=[u_adj, loss])

        # gradient of scalar integral w.r.t dofs should be equal to linear form vector
        assert_np_equal(u_adj.numpy(), u.dof_values.grad.numpy(), tol=1.0e-8)
        test.assertAlmostEqual(loss.numpy()[0], 1.0, places=4)

        # Check gradient of linear form vec w.r.t value params
        tape.zero()
        tape2.backward(loss=loss)

        test.assertAlmostEqual(loss.numpy()[0], scale.grad.numpy()[0], places=4)
        tape2.zero()
        test.assertEqual(scale.grad.numpy()[0], 0.0)

        # Same, with dispatched assembly
        tape2.reset()
        loss.zero_()
        with tape2:
            fem.integrate(
                scaled_linear_form,
                quadrature=quadrature,
                fields={"u": test_field},
                values={"scale": scale},
                assembly="dispatch",
                output=u_adj,
            )
            wp.launch(atomic_sum, dim=u_adj.shape, inputs=[u_adj, loss])
        tape2.backward(loss=loss)
        test.assertAlmostEqual(loss.numpy()[0], scale.grad.numpy()[0], places=4)


def test_interpolate_gradient(test, device):
    with wp.ScopedDevice(device):
        # Quad mesh with single element
        # so we can test gradient with respect to vertex positions
        positions = wp.array([[0.0, 0.0], [0.0, 2.0], [2.0, 0.0], [2.0, 2.0]], dtype=wp.vec2, requires_grad=True)
        quads = wp.array([[0, 2, 3, 1]], dtype=int)
        geo = fem.Quadmesh2D(quads, positions)

        # Quadratic scalar space
        scalar_space = fem.make_polynomial_space(geo, degree=2)

        # Point-based vector space
        # So we can test gradient with respect to interpolation point position
        point_coords = wp.array([[[0.5, 0.5, 0.0]]], dtype=fem.Coords, requires_grad=True)
        point_quadrature = fem.ExplicitQuadrature(
            domain=fem.Cells(geo), points=point_coords, weights=wp.array([[1.0]], dtype=float)
        )
        interpolation_nodes = fem.PointBasisSpace(point_quadrature)
        vector_space = fem.make_collocated_function_space(interpolation_nodes, dtype=wp.vec2)

        # Initialize scalar field with known function
        scalar_field = scalar_space.make_field()
        scalar_field.dof_values.requires_grad = True
        fem.interpolate(bilinear_field, dest=scalar_field)

        # Interpolate gradient at center point
        vector_field = vector_space.make_field()
        vector_field.dof_values.requires_grad = True
        vector_field_restriction = fem.make_restriction(vector_field)
        tape = wp.Tape()
        with tape:
            fem.interpolate(
                grad_field,
                dest=vector_field_restriction,
                fields={"p": scalar_field},
                kernel_options={"enable_backward": True},
            )

        assert_np_equal(vector_field.dof_values.numpy(), np.array([[1.0, 1.0]]))

        vector_field.dof_values.grad.assign([1.0, 0.0])
        tape.backward()

        assert_np_equal(scalar_field.dof_values.grad.numpy(), np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5, 0.0, 0.5]))
        assert_np_equal(
            geo.positions.grad.numpy(),
            np.array(
                [
                    [0.25, 0.25],
                    [0.25, 0.25],
                    [-0.25, -0.25],
                    [-0.25, -0.25],
                ]
            ),
        )
        assert_np_equal(point_coords.grad.numpy(), np.array([[[0.0, 2.0, 0.0]]]))

        tape.zero()
        scalar_field.dof_values.grad.zero_()
        geo.positions.grad.zero_()
        point_coords.grad.zero_()

        vector_field.dof_values.grad.assign([0.0, 1.0])
        tape.backward()

        assert_np_equal(scalar_field.dof_values.grad.numpy(), np.array([0.0, 0.0, 0.0, 0.0, 0.0, -0.5, 0.0, 0.5, 0.0]))
        assert_np_equal(
            geo.positions.grad.numpy(),
            np.array(
                [
                    [0.25, 0.25],
                    [-0.25, -0.25],
                    [0.25, 0.25],
                    [-0.25, -0.25],
                ]
            ),
        )
        assert_np_equal(point_coords.grad.numpy(), np.array([[[2.0, 0.0, 0.0]]]))

        # Compare against jacobian at quadrature points
        scalar_trial = fem.make_trial(scalar_space)
        jacobian = bsr_zeros(
            rows_of_blocks=point_quadrature.total_point_count(),
            cols_of_blocks=scalar_space.node_count(),
            block_type=wp.types.matrix(shape=(2, 1), dtype=float),
        )
        fem.interpolate(
            grad_field,
            dest=jacobian,
            at=point_quadrature,
            fields={"p": scalar_trial},
            kernel_options={"enable_backward": False},
        )
        assert jacobian.nnz_sync() == 4  # one non-zero per cell center
        assert_np_equal((jacobian @ scalar_field.dof_values.grad).numpy(), [[0.0, 0.5]])

        # Compare against jacobian at nodes
        bsr_set_zero(jacobian)
        fem.interpolate(
            grad_field,
            dest=jacobian,
            dest_space=vector_space,
            at=vector_field_restriction.space_restriction,
            fields={"p": scalar_trial},
            kernel_options={"enable_backward": False},
        )
        assert jacobian.nnz_sync() == 4  # one non-zero per cell center
        assert_np_equal((jacobian @ scalar_field.dof_values.grad).numpy(), [[0.0, 0.5]])

        # Compare against jacobian at nodes (reduction="first")
        bsr_set_zero(jacobian)
        fem.interpolate(
            grad_field,
            dest=jacobian,
            dest_space=vector_space,
            at=vector_field_restriction.space_restriction,
            fields={"p": scalar_trial},
            kernel_options={"enable_backward": False},
            reduction="first",
        )
        assert jacobian.nnz_sync() == 4  # one non-zero per cell center
        assert_np_equal((jacobian @ scalar_field.dof_values.grad).numpy(), [[0.0, 0.5]])


def test_vector_divergence_theorem(test, device):
    rng = np.random.default_rng(123)

    with wp.ScopedDevice(device):
        # Grid geometry
        geo = fem.Grid2D(res=wp.vec2i(5))

        # Domain and function spaces
        interior = fem.Cells(geometry=geo)
        boundary = fem.BoundarySides(geometry=geo)

        vector_space = fem.make_polynomial_space(geo, degree=2, dtype=wp.vec2)
        scalar_space = fem.make_polynomial_space(geo, degree=1, dtype=float)

        u = vector_space.make_field()
        u.dof_values = rng.random(size=(u.dof_values.shape[0], 2))

        # Divergence theorem
        constant_one = scalar_space.make_field()
        constant_one.dof_values.fill_(1.0)

        interior_quadrature = fem.RegularQuadrature(domain=interior, order=vector_space.degree)
        boundary_quadrature = fem.RegularQuadrature(domain=boundary, order=vector_space.degree)
        div_int = fem.integrate(
            vector_divergence_form,
            quadrature=interior_quadrature,
            fields={"u": u, "q": constant_one},
            kernel_options={"enable_backward": False},
        )
        boundary_int = fem.integrate(
            vector_boundary_form,
            quadrature=boundary_quadrature,
            fields={"u": u.trace(), "q": constant_one.trace()},
            kernel_options={"enable_backward": False},
        )

        test.assertAlmostEqual(div_int, boundary_int, places=5)

        # Integration by parts
        q = scalar_space.make_field()
        q.dof_values = rng.random(size=q.dof_values.shape[0])

        interior_quadrature = fem.RegularQuadrature(domain=interior, order=vector_space.degree + scalar_space.degree)
        boundary_quadrature = fem.RegularQuadrature(domain=boundary, order=vector_space.degree + scalar_space.degree)
        div_int = fem.integrate(
            vector_divergence_form,
            quadrature=interior_quadrature,
            fields={"u": u, "q": q},
            kernel_options={"enable_backward": False},
        )
        grad_int = fem.integrate(
            vector_grad_form,
            quadrature=interior_quadrature,
            fields={"u": u, "q": q},
            kernel_options={"enable_backward": False},
        )
        boundary_int = fem.integrate(
            vector_boundary_form,
            quadrature=boundary_quadrature,
            fields={"u": u.trace(), "q": q.trace()},
            kernel_options={"enable_backward": False},
        )

        test.assertAlmostEqual(div_int + grad_int, boundary_int, places=5)


def test_tensor_divergence_theorem(test, device):
    rng = np.random.default_rng(123)

    with wp.ScopedDevice(device):
        # Grid geometry
        geo = fem.Grid2D(res=wp.vec2i(5))

        # Domain and function spaces
        interior = fem.Cells(geometry=geo)
        boundary = fem.BoundarySides(geometry=geo)

        tensor_space = fem.make_polynomial_space(geo, degree=2, dtype=wp.mat22)
        vector_space = fem.make_polynomial_space(geo, degree=1, dtype=wp.vec2)

        tau = tensor_space.make_field()
        tau.dof_values = rng.random(size=(tau.dof_values.shape[0], 2, 2))

        # Divergence theorem
        constant_vec = vector_space.make_field()
        constant_vec.dof_values.fill_(wp.vec2(0.5, 2.0))

        interior_quadrature = fem.RegularQuadrature(domain=interior, order=tensor_space.degree)
        boundary_quadrature = fem.RegularQuadrature(domain=boundary, order=tensor_space.degree)
        div_int = fem.integrate(
            tensor_divergence_form,
            quadrature=interior_quadrature,
            fields={"tau": tau, "v": constant_vec},
            kernel_options={"enable_backward": False},
        )
        boundary_int = fem.integrate(
            tensor_boundary_form,
            quadrature=boundary_quadrature,
            fields={"tau": tau.trace(), "v": constant_vec.trace()},
            kernel_options={"enable_backward": False},
        )

        test.assertAlmostEqual(div_int, boundary_int, places=5)

        # Integration by parts
        v = vector_space.make_field()
        v.dof_values = rng.random(size=(v.dof_values.shape[0], 2))

        interior_quadrature = fem.RegularQuadrature(domain=interior, order=tensor_space.degree + vector_space.degree)
        boundary_quadrature = fem.RegularQuadrature(domain=boundary, order=tensor_space.degree + vector_space.degree)
        div_int = fem.integrate(
            tensor_divergence_form,
            quadrature=interior_quadrature,
            fields={"tau": tau, "v": v},
            kernel_options={"enable_backward": False},
        )
        grad_int = fem.integrate(
            tensor_grad_form,
            quadrature=interior_quadrature,
            fields={"tau": tau, "v": v},
            kernel_options={"enable_backward": False},
        )
        boundary_int = fem.integrate(
            tensor_boundary_form,
            quadrature=boundary_quadrature,
            fields={"tau": tau.trace(), "v": v.trace()},
            kernel_options={"enable_backward": False},
        )

        test.assertAlmostEqual(div_int + grad_int, boundary_int, places=5)


def test_grad_decomposition(test, device):
    rng = np.random.default_rng(123)

    with wp.ScopedDevice(device):
        # Grid geometry
        geo = fem.Grid3D(res=wp.vec3i(5))

        # Domain and function spaces
        domain = fem.Cells(geometry=geo)
        quadrature = fem.RegularQuadrature(domain=domain, order=4)

        vector_space = fem.make_polynomial_space(geo, degree=2, dtype=wp.vec3)
        u = vector_space.make_field()

        u.dof_values = rng.random(size=(u.dof_values.shape[0], 3))

        err = fem.integrate(grad_decomposition, quadrature=quadrature, fields={"u": u, "v": u})
        test.assertLess(err, 1.0e-8)


def test_interpolate_reduction(test, device):
    """Test interpolation reduction modes on a discontinuous field."""
    with wp.ScopedDevice(device):
        N = 2  # 2x2 cells → 3x3 vertices
        geo = fem.Grid2D(res=wp.vec2i(N))
        space = fem.make_polynomial_space(geo, degree=1)  # Q1 nodes at vertices
        field = space.make_field()

        # Helper: compute neighbor element indices for a vertex (ix,iy)
        def neighbor_elements(ix, iy):
            iset = [i for i in (ix - 1, ix) if 0 <= i < N]
            jset = [j for j in (iy - 1, iy) if 0 <= j < N]
            return [j * N + i for j in jset for i in iset]

        # Precompute expectations for each reduction mode
        node_count = (N + 1) * (N + 1)

        def expected_array(mode):
            out = np.zeros(node_count, dtype=float)
            for iy in range(N + 1):
                for ix in range(N + 1):
                    neigh = neighbor_elements(ix, iy)
                    idx = iy * (N + 1) + ix  # row-major vertex indexing
                    if len(neigh) == 0:
                        out[idx] = 0.0
                        continue
                    if mode == "sum":
                        out[idx] = float(sum(neigh))
                    elif mode == "mean" or mode == "weighted_average":
                        out[idx] = float(sum(neigh)) / float(len(neigh))
                    elif mode == "max":
                        out[idx] = float(max(neigh))
                    elif mode == "min":
                        out[idx] = float(min(neigh))
                    elif mode == "first":
                        # Deterministic order in restriction: expect smallest element index first
                        out[idx] = float(min(neigh))
                    else:
                        raise ValueError("Unknown mode")
            return out

        # Run interpolation for each reduction and compare
        for mode in ("weighted_average", "mean", "sum", "max", "min", "first"):
            field.dof_values.zero_()
            fem.interpolate(piecewise_constant, dest=field, reduction=mode)
            got = field.dof_values.numpy()
            exp = expected_array(mode)
            assert_np_equal(got, exp, tol=1.0e-6)


def test_integrate_high_order(test, device):
    with wp.ScopedDevice(device):
        geo = fem.Grid3D(res=(1, 1, 1))
        space = fem.make_polynomial_space(geo, degree=4)
        test_field = fem.make_test(space)
        trial_field = fem.make_trial(space)

        # compare consistency of tile-based "dispatch" assembly and generic
        v0 = fem.integrate(
            linear_form, fields={"u": test_field}, assembly="dispatch", kernel_options={"enable_backward": False}
        )
        v1 = fem.integrate(
            linear_form, fields={"u": test_field}, assembly="generic", kernel_options={"enable_backward": False}
        )

        assert_np_equal(v0.numpy(), v1.numpy(), tol=1.0e-6)

        h0 = fem.integrate(
            bilinear_form,
            fields={"v": test_field, "u": trial_field},
            assembly="dispatch",
            kernel_options={"enable_backward": False},
        )
        h1 = fem.integrate(
            bilinear_form,
            fields={"v": test_field, "u": trial_field},
            assembly="generic",
            kernel_options={"enable_backward": False},
        )

        h0_nnz = h0.nnz_sync()
        h1_nnz = h1.nnz_sync()
        assert h0.shape == h1.shape
        assert h0_nnz == h1_nnz
        assert_array_equal(h0.offsets[: h0.nrow + 1], h1.offsets[: h1.nrow + 1])
        assert_array_equal(h0.columns[:h0_nnz], h1.columns[:h1_nnz])
        assert_np_equal(h0.values[:h0_nnz].numpy(), h1.values[:h1_nnz].numpy(), tol=1.0e-6)


def test_interpolate_first_row_compression(test, device):
    """Pack active rows and preserve first samples across restriction rebuilds."""
    with wp.ScopedDevice(device):
        geo = fem.Grid3D(res=wp.vec3i(4))
        indices = wp.array([1, 3, 5, 6], dtype=int)
        domain = fem.Subdomain(fem.Cells(geo), element_indices=indices)
        space = fem.make_polynomial_space(geo, degree=3, element_basis=fem.ElementBasis.SERENDIPITY)
        trial_space = fem.make_polynomial_space(geo, degree=1, discontinuous=True)
        trial = fem.make_trial(trial_space, domain=domain)
        store = fem.TemporaryStore()
        restriction = fem.make_space_restriction(space_topology=space.topology, domain=domain, temporary_store=store)
        reference = bsr_zeros(space.node_count(), trial_space.node_count(), block_type=float)

        def interpolate(matrix, construction, capacity="auto", output_topology="compact"):
            fem.interpolate(
                first_sample_form,
                dest=matrix,
                dest_space=space,
                at=restriction,
                fields={"u": trial},
                reduction="first",
                temporary_store=store,
                bsr_options={"construction": construction, "capacity": capacity, "topology": output_topology},
                kernel_options={"enable_backward": False},
            )

        for topology in ("compact", "padded"):
            with test.subTest(topology=topology):
                candidate = bsr_zeros(space.node_count(), trial_space.node_count(), block_type=float)
                # Warm both operations so capture never needs to load generated modules.
                restriction.rebuild(temporary_store=store)
                interpolate(candidate, "row_compress", output_topology=topology)
                capacity_bound = restriction.node_count() * trial_space.topology.MAX_NODES_PER_ELEMENT
                test.assertLessEqual(candidate.values.size, capacity_bound)
                graph = None
                if wp.get_device(device).is_cuda:
                    with wp.ScopedCapture(force_module_load=False) as capture:
                        restriction.rebuild(temporary_store=store)
                        interpolate(candidate, "row_compress", "reuse", topology)
                    graph = capture.graph
                for elements in ([1, 3, 5, 6], [0, 2, 4, 7], [-1, -1, -1, -1], [63, 62, 61, 60]):
                    indices.assign(np.array(elements, dtype=np.int32))
                    if graph is None:
                        restriction.rebuild(temporary_store=store)
                        interpolate(candidate, "row_compress", "reuse", topology)
                    else:
                        wp.capture_launch(graph)
                    interpolate(reference, "triplets")
                    count = reference.nnz_sync()
                    if topology == "padded":
                        expected_capacity = (
                            np.diff(reference.offsets.numpy()) > 0
                        ) * trial_space.topology.MAX_NODES_PER_ELEMENT
                        assert_np_equal(np.diff(candidate.offsets.numpy()), expected_capacity)
                    actual = bsr_copy(candidate) if topology == "padded" else candidate
                    test.assertEqual(actual.nnz_sync(), count)
                    test.assertEqual(actual.offsets.numpy().tobytes(), reference.offsets.numpy().tobytes())
                    test.assertEqual(
                        actual.columns.numpy()[:count].tobytes(), reference.columns.numpy()[:count].tobytes()
                    )
                    test.assertEqual(
                        actual.values.numpy()[:count].tobytes(), reference.values.numpy()[:count].tobytes()
                    )


def test_interpolate_first_gradient(test, device):
    """Differentiate the selected sample through compact and padded assembly."""
    with wp.ScopedDevice(device):
        geo = fem.Grid3D(res=wp.vec3i(4))
        domain = fem.Subdomain(fem.Cells(geo), element_indices=wp.array([1, 3, 5, 6], dtype=int))
        space = fem.make_polynomial_space(geo, degree=3, element_basis=fem.ElementBasis.SERENDIPITY)
        trial_space = fem.make_polynomial_space(geo, degree=1, discontinuous=True)
        restriction = fem.make_space_restriction(space_topology=space.topology, domain=domain)
        # Q1 basis functions sum to one at every selected destination node.
        expected = restriction.node_count_sync()
        # Sparse point trials force selection past empty neighbors and allow no eligible sample.
        point_cells = [21, 21, 42]
        quadrature = fem.PicQuadrature(
            fem.Cells(geo),
            positions=(wp.array(point_cells, dtype=int), wp.full(len(point_cells), wp.vec3(0.5), dtype=wp.vec3)),
        )
        point_trial_space = fem.make_collocated_function_space(
            fem.PointBasisSpace(quadrature, kernel_func=constant_point_kernel, max_nodes_per_element=3)
        )
        element_nodes = space.topology.element_node_indices().numpy()
        point_expected = sum(np.sum(1.0 + 0.125 * np.unique(element_nodes[cells])) for cells in ([21, 42], [21]))
        full_restriction = fem.make_space_restriction(space_topology=space.topology, domain=fem.Cells(geo))
        cases = (
            (trial_space, restriction, scaled_linear_form, expected),
            (point_trial_space, full_restriction, indexed_scaled_linear_form, point_expected),
        )
        for current_trial_space, current_restriction, form, expected in cases:
            trial = fem.make_trial(current_trial_space, domain=current_restriction.domain)
            for construction in ("triplets", "row_compress"):
                for topology in ("compact", "padded"):
                    with test.subTest(
                        trial_space=current_trial_space.name, construction=construction, topology=topology
                    ):
                        matrix = bsr_zeros(space.node_count(), current_trial_space.node_count(), block_type=float)
                        matrix.values = wp.empty(0, dtype=float, requires_grad=True)
                        scale = wp.array([2.0], dtype=float, requires_grad=True)
                        loss = wp.zeros(1, dtype=float, requires_grad=True)
                        with wp.Tape() as tape:
                            fem.interpolate(
                                form,
                                dest=matrix,
                                dest_space=space,
                                at=current_restriction,
                                fields={"u": trial},
                                values={"scale": scale},
                                reduction="first",
                                bsr_options={"construction": construction, "topology": topology},
                                kernel_options={"enable_backward": True},
                            )
                            compact = bsr_copy(matrix) if topology == "padded" else matrix
                            count = compact.nnz_sync()
                            wp.launch(atomic_sum, dim=count, inputs=[compact.values[:count], loss])
                        tape.backward(loss=loss)
                        assert_np_equal(loss.numpy(), np.array([2.0 * expected]), tol=1.0e-4)
                        assert_np_equal(scale.grad.numpy(), np.array([expected]), tol=1.0e-4)


def test_padded_sparse_assembly(test, device):
    with wp.ScopedDevice(device):
        geo = fem.Grid3D(res=(4, 4, 4))
        space = fem.make_polynomial_space(geo, degree=1)
        test_field = fem.make_test(space)
        trial_field = fem.make_trial(space)

        compact = fem.integrate(
            bilinear_form,
            fields={"v": test_field, "u": trial_field},
            output_dtype=float,
            assembly="generic",
            kernel_options={"enable_backward": False},
        )

        padded_options = {"topology": "padded"}
        padded_reuse_options = {"topology": "padded", "capacity": "reuse"}
        padded = fem.integrate(
            bilinear_form,
            fields={"v": test_field, "u": trial_field},
            output_dtype=float,
            assembly="generic",
            kernel_options={"enable_backward": False},
            bsr_options=padded_options,
        )
        test.assertEqual(padded.status_sync(), 0)

        x = wp.array(np.linspace(1.0, 2.0, compact.shape[1], dtype=np.float32), dtype=float, device=device)
        assert_np_equal((padded @ x).numpy(), (compact @ x).numpy(), tol=1.0e-5)

        padded_columns_ptr = padded.columns.ptr
        padded_values_ptr = padded.values.ptr
        fem.integrate(
            bilinear_form,
            fields={"v": test_field, "u": trial_field},
            output=padded,
            assembly="generic",
            kernel_options={"enable_backward": False},
            bsr_options=padded_reuse_options,
        )
        test.assertEqual(padded.status_sync(), 0)
        test.assertEqual(padded.columns.ptr, padded_columns_ptr)
        test.assertEqual(padded.values.ptr, padded_values_ptr)
        assert_np_equal((padded @ x).numpy(), (compact @ x).numpy(), tol=1.0e-5)

        with wp.ScopedCapture(force_module_load=False) as capture:
            fem.integrate(
                bilinear_form,
                fields={"v": test_field, "u": trial_field},
                output=padded,
                assembly="generic",
                kernel_options={"enable_backward": False},
                bsr_options=padded_reuse_options,
            )
        wp.capture_launch(capture.graph)
        test.assertEqual(padded.status_sync(), 0)
        test.assertEqual(padded.columns.ptr, padded_columns_ptr)
        test.assertEqual(padded.values.ptr, padded_values_ptr)
        assert_np_equal((padded @ x).numpy(), (compact @ x).numpy(), tol=1.0e-5)

        quadrature = fem.RegularQuadrature(fem.Cells(geo), order=1)
        jacobian_block_type = wp.types.matrix(shape=(3, 1), dtype=float)
        compact_jacobian = bsr_zeros(
            rows_of_blocks=quadrature.total_point_count(),
            cols_of_blocks=space.node_count(),
            block_type=jacobian_block_type,
            device=device,
        )
        padded_jacobian = bsr_zeros(
            rows_of_blocks=quadrature.total_point_count(),
            cols_of_blocks=space.node_count(),
            block_type=jacobian_block_type,
            device=device,
        )

        fem.interpolate(
            grad_field,
            dest=compact_jacobian,
            at=quadrature,
            fields={"p": trial_field},
            kernel_options={"enable_backward": False},
        )
        fem.interpolate(
            grad_field,
            dest=padded_jacobian,
            at=quadrature,
            fields={"p": trial_field},
            kernel_options={"enable_backward": False},
            bsr_options=padded_options,
        )
        test.assertEqual(padded_jacobian.status_sync(), 0)

        x = wp.array(np.linspace(1.0, 2.0, space.node_count(), dtype=np.float32), dtype=float, device=device)
        assert_np_equal((padded_jacobian @ x).numpy(), (compact_jacobian @ x).numpy(), tol=1.0e-5)

        padded_jacobian_columns_ptr = padded_jacobian.columns.ptr
        padded_jacobian_values_ptr = padded_jacobian.values.ptr
        fem.interpolate(
            grad_field,
            dest=padded_jacobian,
            at=quadrature,
            fields={"p": trial_field},
            kernel_options={"enable_backward": False},
            bsr_options=padded_reuse_options,
        )
        test.assertEqual(padded_jacobian.status_sync(), 0)
        test.assertEqual(padded_jacobian.columns.ptr, padded_jacobian_columns_ptr)
        test.assertEqual(padded_jacobian.values.ptr, padded_jacobian_values_ptr)
        assert_np_equal((padded_jacobian @ x).numpy(), (compact_jacobian @ x).numpy(), tol=1.0e-5)

        grad_geo = fem.Grid2D(res=wp.vec2i(2))
        grad_space = fem.make_polynomial_space(grad_geo, degree=1)
        grad_test = fem.make_test(grad_space)
        grad_trial = fem.make_trial(grad_space)
        scale = wp.ones(1, dtype=float, device=device, requires_grad=True)
        loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)

        reference = fem.integrate(
            scaled_bilinear_form,
            fields={"v": grad_test, "u": grad_trial},
            values={"scale": wp.ones(1, dtype=float, device=device)},
            output_dtype=float,
            assembly="generic",
        )

        row_compress = bsr_zeros(
            rows_of_blocks=grad_space.node_count(),
            cols_of_blocks=grad_space.node_count(),
            block_type=float,
            device=device,
        )
        row_compress.values = wp.empty(shape=(0,), dtype=float, device=device, requires_grad=True)

        with wp.Tape() as tape:
            fem.integrate(
                scaled_bilinear_form,
                fields={"v": grad_test, "u": grad_trial},
                values={"scale": scale},
                output=row_compress,
                assembly="generic",
                bsr_options={"construction": "row_compress"},
            )
            active_nnz = row_compress.nnz_sync()
            wp.launch(atomic_sum, dim=active_nnz, inputs=[row_compress.values[:active_nnz], loss])

        x = wp.array(np.linspace(1.0, 2.0, row_compress.shape[1], dtype=np.float32), dtype=float, device=device)
        assert_np_equal((row_compress @ x).numpy(), (reference @ x).numpy(), tol=1.0e-5)
        tape.backward(loss=loss)
        test.assertAlmostEqual(loss.numpy()[0], scale.grad.numpy()[0], places=4)


def test_mapped_sparse_assembly(test, device):
    with wp.ScopedDevice(device):
        geo = fem.Grid3D(res=(4, 4, 4))
        space = fem.make_polynomial_space(geo, degree=1)
        test_field = fem.make_test(space)
        trial_field = fem.make_trial(space)
        fields = {"v": test_field, "u": trial_field}
        kernel_options = {"enable_backward": False}

        reference = fem.integrate(
            bilinear_form,
            fields=fields,
            output_dtype=float,
            assembly="dispatch",
            kernel_options=kernel_options,
        )
        x = wp.array(np.linspace(1.0, 2.0, reference.shape[1], dtype=np.float32), dtype=float, device=device)
        expected = (reference @ x).numpy()
        contribution_count = (
            test_field.space_restriction.total_node_element_count() * trial_field.space.topology.MAX_NODES_PER_ELEMENT
        )

        for construction in ("mapped", "mapped_atomic"):
            with test.assertRaisesRegex(ValueError, "Mapped FEM assembly requires"):
                fem.integrate(
                    bilinear_form,
                    fields=fields,
                    output_dtype=float,
                    assembly="dispatch",
                    kernel_options=kernel_options,
                    bsr_options={"construction": construction, "prune_numerical_zeros": True},
                )

        for construction in ("mapped", "mapped_atomic"):
            options = {"construction": construction}
            reuse_options = {**options, "capacity": "reuse"}
            temporary_store = fem.TemporaryStore()
            mapped = fem.integrate(
                bilinear_form,
                fields=fields,
                output_dtype=float,
                assembly="dispatch",
                kernel_options=kernel_options,
                bsr_options=options,
                temporary_store=temporary_store,
            )

            # fem.integrate() does not synchronize; nnz stays at the contribution count upper bound
            test.assertEqual(mapped.nnz, contribution_count)

            columns_ptr = mapped.columns.ptr
            values_ptr = mapped.values.ptr
            first_map = _fem_bsr_triplet_maps[mapped]
            # Optional user-side synchronization, tightening launches of the reuse call below
            first_values = mapped.values.numpy()[: mapped.nnz_sync()].copy()
            test.assertLess(mapped.nnz, contribution_count)
            if construction == "mapped_atomic":
                mapped.values[mapped.nnz :].fill_(123.0)
            fem.integrate(
                bilinear_form,
                fields=fields,
                output=mapped,
                assembly="dispatch",
                kernel_options=kernel_options,
                bsr_options=reuse_options,
                temporary_store=temporary_store,
            )
            test.assertEqual(mapped.columns.ptr, columns_ptr)
            test.assertEqual(mapped.values.ptr, values_ptr)
            test.assertIs(_fem_bsr_triplet_maps[mapped], first_map)
            assert_np_equal((mapped @ x).numpy(), expected, tol=1.0e-5)
            if construction == "mapped":
                # Gather sums duplicates in the same order as bsr_set_from_triplets()
                np.testing.assert_array_equal(mapped.values.numpy()[: mapped.nnz], first_values)
            else:
                # Fused atomic reuse clears active blocks without touching unused capacity.
                assert_np_equal(
                    mapped.values.numpy()[mapped.nnz :],
                    np.full(mapped.values.shape[0] - mapped.nnz, 123.0),
                )

            # capacity='auto' rebuilds the map, e.g. after a topology change, reusing its storage
            first_map_ptrs = (
                first_map._triplet_blocks.ptr,
                first_map._block_ends.ptr,
                first_map._triplet_indices.ptr,
            )
            fem.integrate(
                bilinear_form,
                fields=fields,
                output=mapped,
                assembly="dispatch",
                kernel_options=kernel_options,
                bsr_options=options,
                temporary_store=temporary_store,
            )
            rebuilt_map = _fem_bsr_triplet_maps[mapped]
            test.assertIs(rebuilt_map, first_map)
            test.assertEqual(
                (rebuilt_map._triplet_blocks.ptr, rebuilt_map._block_ends.ptr, rebuilt_map._triplet_indices.ptr),
                first_map_ptrs,
            )
            assert_np_equal((mapped @ x).numpy(), expected, tol=1.0e-5)

            # Reuse with the unsynchronized upper bound
            test.assertEqual(mapped.nnz, contribution_count)
            with wp.ScopedCapture(force_module_load=False) as capture:
                fem.integrate(
                    bilinear_form,
                    fields=fields,
                    output=mapped,
                    assembly="dispatch",
                    kernel_options=kernel_options,
                    bsr_options=reuse_options,
                )
            wp.capture_launch(capture.graph)
            assert_np_equal((mapped @ x).numpy(), expected, tol=1.0e-5)

            if device.is_cuda:
                # The initial mapped assembly must also be capturable
                with wp.ScopedCapture(force_module_load=False) as capture:
                    capture_first = fem.integrate(
                        bilinear_form,
                        fields=fields,
                        output_dtype=float,
                        assembly="dispatch",
                        kernel_options=kernel_options,
                        bsr_options=options,
                    )
                wp.capture_launch(capture.graph)
                capture_first_map = _fem_bsr_triplet_maps[capture_first]
                test.assertEqual(capture_first_map.triplet_count, contribution_count)
                test.assertEqual(capture_first.nnz, contribution_count)
                assert_np_equal((capture_first @ x).numpy(), expected, tol=1.0e-5)

                # The map built during capture remains usable outside of the graph, after its destruction
                del capture
                fem.integrate(
                    bilinear_form,
                    fields=fields,
                    output=capture_first,
                    assembly="dispatch",
                    kernel_options=kernel_options,
                    bsr_options=reuse_options,
                )
                test.assertLessEqual(capture_first.nnz_sync(), contribution_count)
                assert_np_equal((capture_first @ x).numpy(), expected, tol=1.0e-5)

            if construction == "mapped":
                fem.integrate(
                    unused_bilinear_form,
                    fields=fields,
                    output=mapped,
                    assembly="dispatch",
                    kernel_options=kernel_options,
                    bsr_options=reuse_options,
                    temporary_store=temporary_store,
                )
                active_values = mapped.values.numpy()[: mapped.nnz_sync()]
                assert_np_equal(active_values, np.zeros_like(active_values))

        # Rewriting a mapped output through another FEM construction path invalidates its cached map.
        invalidated = fem.integrate(
            bilinear_form,
            fields=fields,
            output_dtype=float,
            assembly="dispatch",
            kernel_options=kernel_options,
            bsr_options={"construction": "mapped"},
        )
        test.assertIn(invalidated, _fem_bsr_triplet_maps)
        fem.integrate(
            bilinear_form,
            fields=fields,
            output=invalidated,
            assembly="dispatch",
            kernel_options=kernel_options,
            bsr_options={"construction": "triplets"},
        )
        test.assertNotIn(invalidated, _fem_bsr_triplet_maps)
        with test.assertRaisesRegex(RuntimeError, "requires output from an earlier mapped assembly"):
            fem.integrate(
                bilinear_form,
                fields=fields,
                output=invalidated,
                assembly="dispatch",
                kernel_options=kernel_options,
                bsr_options={"construction": "mapped", "capacity": "reuse"},
            )

        # Sparse interpolation also rewrites topology and invalidates a cached integration map.
        fem.integrate(
            bilinear_form,
            fields=fields,
            output=invalidated,
            assembly="dispatch",
            kernel_options=kernel_options,
            bsr_options={"construction": "mapped"},
        )
        test.assertIn(invalidated, _fem_bsr_triplet_maps)
        fem.interpolate(
            linear_form,
            dest=invalidated,
            dest_space=space,
            at=test_field.space_restriction,
            fields={"u": trial_field},
            kernel_options=kernel_options,
        )
        test.assertNotIn(invalidated, _fem_bsr_triplet_maps)

        # Exercise padded trial-node slots using a point topology with varying
        # node counts per element. Invalid contributions must use a negative
        # sentinel so the generic mapped-atomic kernel skips them.
        point_geo = fem.Grid2D(res=(2, 2))
        point_domain = fem.Cells(point_geo)
        points = wp.array([[0.25, 0.33], [0.33, 0.25], [0.8, 0.8]], dtype=wp.vec2, device=device)
        point_quadrature = fem.PicQuadrature(point_domain, positions=points)
        point_basis = fem.PointBasisSpace(point_quadrature)
        point_space = fem.make_collocated_function_space(point_basis)
        point_test = fem.make_test(point_space, domain=point_domain)
        point_trial = fem.make_trial(point_space, domain=point_domain)
        point_fields = {"v": point_test, "u": point_trial}

        point_reference = fem.integrate(
            bilinear_form,
            quadrature=point_quadrature,
            fields=point_fields,
            assembly="generic",
            kernel_options=kernel_options,
            bsr_options={"construction": "mapped"},
        )
        point_mapped = fem.integrate(
            bilinear_form,
            quadrature=point_quadrature,
            fields=point_fields,
            assembly="generic",
            kernel_options=kernel_options,
            bsr_options={"construction": "mapped_atomic"},
        )
        point_map = _fem_bsr_triplet_maps[point_mapped]
        test.assertTrue(np.any(point_map._triplet_blocks.numpy() == -1))

        # Reuse goes through the fused mapped-atomic kernel
        fem.integrate(
            bilinear_form,
            quadrature=point_quadrature,
            fields=point_fields,
            assembly="generic",
            kernel_options=kernel_options,
            output=point_mapped,
            bsr_options={"construction": "mapped_atomic", "capacity": "reuse"},
        )

        point_x = wp.array(
            np.linspace(1.0, 2.0, point_reference.shape[1], dtype=np.float32), dtype=float, device=device
        )
        assert_np_equal((point_mapped @ point_x).numpy(), (point_reference @ point_x).numpy(), tol=1.0e-5)

        # Nodal assembly
        nodal_reference = fem.integrate(
            bilinear_form, fields=fields, assembly="nodal", output_dtype=float, kernel_options=kernel_options
        )
        nodal_expected = (nodal_reference @ x).numpy()
        for construction in ("mapped", "mapped_atomic"):
            nodal_mapped = fem.integrate(
                bilinear_form,
                fields=fields,
                assembly="nodal",
                output_dtype=float,
                kernel_options=kernel_options,
                bsr_options={"construction": construction},
            )
            fem.integrate(
                bilinear_form,
                fields=fields,
                assembly="nodal",
                output=nodal_mapped,
                kernel_options=kernel_options,
                bsr_options={"construction": construction, "capacity": "reuse"},
            )
            assert_np_equal((nodal_mapped @ x).numpy(), nodal_expected, tol=1.0e-5)

        # Nodal assembly on a boundary restriction, whose host-side node count is an upper bound.
        # Synchronizing that count between the build and reuse calls must not invalidate the map.
        boundary = fem.BoundarySides(geo)
        for construction in ("mapped", "mapped_atomic"):
            boundary_test = fem.make_test(space, domain=boundary)
            boundary_fields = {"v": boundary_test, "u": fem.make_trial(space, domain=boundary)}
            boundary_reference = fem.integrate(
                bilinear_form,
                fields=boundary_fields,
                assembly="nodal",
                output_dtype=float,
                kernel_options=kernel_options,
            )
            boundary_mapped = fem.integrate(
                bilinear_form,
                fields=boundary_fields,
                assembly="nodal",
                output_dtype=float,
                kernel_options=kernel_options,
                bsr_options={"construction": construction},
            )
            restriction = boundary_test.space_restriction
            node_count_bound = restriction.node_count()
            test.assertLess(restriction.node_count_sync(), node_count_bound)
            fem.integrate(
                bilinear_form,
                fields=boundary_fields,
                assembly="nodal",
                output=boundary_mapped,
                kernel_options=kernel_options,
                bsr_options={"construction": construction, "capacity": "reuse"},
            )
            assert_np_equal((boundary_mapped @ x).numpy(), (boundary_reference @ x).numpy(), tol=1.0e-5)


def test_deterministic_mapped_sparse_assembly(test, device):
    """Keep ordinary FEM kernels free of deterministic scatter lowering."""
    with wp.ScopedDevice(device):
        geo = fem.Grid3D(res=(4, 4, 4))
        space = fem.make_polynomial_space(geo, degree=1)
        fields = {"v": fem.make_test(space), "u": fem.make_trial(space)}
        kernel_options = {
            "enable_backward": False,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            # A Q1 grid node is incident to at most eight cells. This keeps the
            # intentionally atomic variant valid while its dynamic loop is
            # lowered deterministically.
            "deterministic_max_records": 8,
        }

        reference = fem.integrate(
            deterministic_bilinear_form,
            fields=fields,
            output_dtype=float,
            assembly="generic",
            kernel_options=kernel_options,
        )

        plain_kernel = next(
            kernel for key, (kernel, _, _) in deterministic_bilinear_form.cached_kernels.items() if key[2][-1] is False
        )
        plain_kernel.module.load(device)
        test.assertFalse(plain_kernel.adj.det_meta.needs_deterministic)
        test.assertEqual(len(plain_kernel.adj.det_meta.scatter_targets), 0)

        mapped = fem.integrate(
            deterministic_bilinear_form,
            fields=fields,
            output_dtype=float,
            assembly="generic",
            kernel_options=kernel_options,
            bsr_options={"construction": "mapped_atomic"},
        )
        fem.integrate(
            deterministic_bilinear_form,
            fields=fields,
            output=mapped,
            assembly="generic",
            kernel_options=kernel_options,
            bsr_options={"construction": "mapped_atomic", "capacity": "reuse"},
        )

        atomic_kernel = next(
            kernel for key, (kernel, _, _) in deterministic_bilinear_form.cached_kernels.items() if key[2][-1] is True
        )
        atomic_kernel.module.load(device)
        test.assertTrue(atomic_kernel.adj.det_meta.needs_deterministic)
        test.assertEqual(len(atomic_kernel.adj.det_meta.scatter_targets), 1)

        x = wp.array(np.linspace(1.0, 2.0, reference.shape[1], dtype=np.float32), dtype=float, device=device)
        assert_np_equal((mapped @ x).numpy(), (reference @ x).numpy(), tol=1.0e-5)


def test_triplet_assembly_unused_restriction_slots(test, device):
    with wp.ScopedDevice(device):
        # The point-basis test restriction has more node-element slots than active references
        geo = fem.Grid2D(res=(2, 2))
        domain = fem.Cells(geo)
        points = wp.array([[0.25, 0.33], [0.33, 0.25], [0.8, 0.8]], dtype=wp.vec2)
        quadrature = fem.PicQuadrature(domain, positions=points)
        space = fem.make_collocated_function_space(fem.PointBasisSpace(quadrature))
        fields = {"v": fem.make_test(space, domain=domain), "u": fem.make_trial(space, domain=domain)}

        # Poison the temporaries that will be reused for triplet rows, columns and values
        temporary_store = fem.TemporaryStore()
        poisoned = [(fem.borrow_temporary(temporary_store, shape=(1024,), dtype=int), 0) for _ in range(2)]
        poisoned.append((fem.borrow_temporary(temporary_store, shape=(1024,), dtype=float), float("nan")))
        for temporary, poison in poisoned:
            temporary.fill_(poison)
            temporary.release()

        matrix = fem.integrate(
            bilinear_form,
            quadrature=quadrature,
            fields=fields,
            assembly="generic",
            bsr_options={"construction": "triplets"},
            temporary_store=temporary_store,
        )
        values = matrix.values.numpy()[: matrix.nnz_sync()]
        test.assertFalse(np.any(np.isnan(values)))
        assert_np_equal(values, np.array([0.125, 0.125, 0.25]))


def _check_integrate_capturability(device, bsr_options):
    A = bsr_zeros(0, 0, block_type=wp.float32, device=device)

    def test_body():
        geo = fem.Grid3D(res=(4, 4, 4))
        space = fem.make_polynomial_space(geo, degree=1)

        cell_mask = wp.zeros(geo.cell_count(), dtype=int, device=device)
        cell_mask[16:32].fill_(1)

        geo_partition = fem.ExplicitGeometryPartition(geo, cell_mask, max_cell_count=32, max_side_count=0)
        space_partition = fem.make_space_partition(
            space_topology=space.topology, geometry_partition=geo_partition, with_halo=False, max_node_count=64
        )

        test_field = fem.make_test(space, space_partition=space_partition)
        trial_field = fem.make_trial(space, space_partition=space_partition)
        bsr_set_zero(
            A,
            rows_of_blocks=test_field.space_partition.node_count(),
            cols_of_blocks=trial_field.space_partition.node_count(),
        )
        fem.integrate(
            bilinear_form,
            fields={"v": test_field, "u": trial_field},
            kernel_options={"enable_backward": False},
            output=A,
            bsr_options=bsr_options,
        )

    with wp.ScopedDevice(device):
        test_body()
        assert A.shape == (64, 64)
        nnz_ref = A.nnz_sync()
        values_ref = A.values.numpy()[:nnz_ref]
        columns_ref = A.columns.numpy()[:nnz_ref]
        bsr_set_zero(A)
        assert A.nnz_sync() == 0

        with wp.ScopedCapture(force_module_load=False) as capture:
            test_body()
        wp.capture_launch(capture.graph)
        assert A.nnz_sync() == nnz_ref
        assert_np_equal(A.values.numpy()[:nnz_ref], values_ref)
        assert_np_equal(A.columns.numpy()[:nnz_ref], columns_ref)


def test_capturability(test, device):
    _check_integrate_capturability(device, bsr_options=None)
    # Row compression assembles candidate blocks in place, then compresses them with bsr_compress().
    _check_integrate_capturability(device, bsr_options={"construction": "row_compress"})


def test_restriction_rebuild(test, device):
    with wp.ScopedDevice(device):
        geo = fem.Grid2D(res=wp.vec2i(4, 4))
        space = fem.make_polynomial_space(geo, degree=1)

        cell_mask = wp.zeros(geo.cell_count(), dtype=int, device=device)
        cell_mask[:2].fill_(1)
        geo_partition = fem.ExplicitGeometryPartition(geo, cell_mask)
        space_partition = fem.make_space_partition(
            space_topology=space.topology,
            geometry_partition=geo_partition,
            with_halo=False,
        )
        restriction = fem.make_space_restriction(
            space_partition=space_partition,
            domain=fem.Cells(geo_partition),
            device=device,
        )

        # Get NodeArg before rebuild.
        restriction.node_arg_value(device)

        # Rebuild dependent FEM objects after expanding the cell mask.
        cell_mask[:8].fill_(1)
        geo_partition.rebuild(cell_mask)
        space_partition.rebuild(device=device)
        restriction.rebuild(device=device)

        cached_node_arg = restriction.node_arg_value(device)

        # Check NodeArg is updated after rebuild.
        test.assertTrue(
            cached_node_arg.dof_partition_indices.ptr == restriction._dof_partition_indices.ptr,
            "NodeArg is stale after rebuild.",
        )

        cell_mask.zero_()
        geo_partition.rebuild(cell_mask)
        space_partition.rebuild(device=device)
        test.assertEqual(space_partition.node_count(), 0)


@integrand
def _value_grad_form(s: Sample, u: Field, v: Field):
    # values and gradients, not symmetric
    return u(s) * v(s) + grad(u, s)[0] * v(s) + wp.dot(grad(u, s), grad(v, s))


@integrand
def _curl_form(s: Sample, u: Field, v: Field):
    return wp.dot(u(s), v(s)) + wp.dot(curl(u, s), curl(v, s))


@integrand
def _vector_value_grad_form(s: Sample, u: Field, v: Field):
    return wp.dot(u(s), v(s)) + grad(u, s)[0, 1] * v(s)[2] + wp.ddot(D(u, s), D(v, s))


def _nedelec_tet_space():
    """Nédélec space on a tetrahedral mesh of the unit cube, with several value dofs per node dof."""
    x = np.linspace(0.0, 1.0, 3)
    positions = np.transpose(np.meshgrid(x, x, x, indexing="ij"), axes=(1, 2, 3, 0)).reshape(-1, 3)
    tets = wp.array(grid_to_tets(2, 2, 2), dtype=int)
    tet_geo = fem.Tetmesh(tets, wp.array(positions, dtype=wp.vec3))
    return fem.make_polynomial_space(tet_geo, degree=1, element_basis=fem.ElementBasis.NEDELEC_FIRST_KIND)


def _dense(m):
    m.nnz_sync()
    offsets, columns, values = m.offsets.numpy(), m.columns.numpy(), m.values.numpy()
    br, bc = m.block_shape
    dense = np.zeros((m.nrow * br, m.ncol * bc))
    for row in range(m.nrow):
        for k in range(offsets[row], offsets[row + 1]):
            dense[row * br : (row + 1) * br, columns[k] * bc : (columns[k] + 1) * bc] += np.reshape(values[k], (br, bc))
    return dense


def _grid_for_element_dispatch(cells_per_sm: float = 1.0):
    """Grid with at least ``cells_per_sm`` cells per multiprocessor of the current CUDA device.

    Dispatched bilinear assembly processes each element in one thread block only when there are at least as many
    elements as multiprocessors.
    """
    res = max(2, math.ceil((cells_per_sm * wp.get_device().sm_count) ** (1.0 / 3.0)))
    return fem.Grid3D(res=wp.vec3i(res))


def _explicit_gauss_quadrature(domain, points_per_axis: int):
    """Tensor-product Gauss-Legendre rule on hexahedra, given explicitly for each element.

    The points are the same in every element, but explicit quadratures do not declare it, so dispatched assembly
    evaluates shape functions in each element instead of tabulating them once.
    """
    x, w = np.polynomial.legendre.leggauss(points_per_axis)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    points = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1).reshape(-1, 3)
    weights = np.einsum("i,j,k->ijk", w, w, w).reshape(-1)
    element_count = domain.element_count()
    return fem.ExplicitQuadrature(
        domain,
        points=wp.array(np.tile(points, (element_count, 1, 1)), dtype=wp.vec3),
        weights=wp.array(np.tile(weights, (element_count, 1)), dtype=float),
    )


def _assert_same_action(test, actual, expected, tol=1.0e-5):
    """Compare two sparse matrices through their products with a random vector."""
    rng = np.random.default_rng(42)
    cols = expected.block_shape[1]
    values = rng.uniform(-1.0, 1.0, size=(expected.ncol, cols))
    if cols == 1:
        x = wp.array(values[:, 0], dtype=expected.scalar_type)
    else:
        x = wp.array(values, dtype=wp.types.vector(cols, expected.scalar_type))
    ref = (expected @ x).numpy()
    scale = np.max(np.abs(ref))
    test.assertGreater(scale, 0.0)
    np.testing.assert_allclose((actual @ x).numpy(), ref, rtol=0.0, atol=tol * scale)


def test_element_dispatch_assembly(test, device):
    """Dispatched bilinear assembly matches generic assembly on meshes with an element per multiprocessor."""

    def check(form, space, domain, quadrature, **kwargs):
        kwargs["fields"] = {"u": fem.make_trial(space, domain=domain), "v": fem.make_test(space, domain=domain)}
        kwargs["kernel_options"] = {"enable_backward": False}
        expected = fem.integrate(form, quadrature=quadrature, assembly="generic", **kwargs)
        actual = fem.integrate(form, quadrature=quadrature, assembly="dispatch", **kwargs)
        _assert_same_action(test, actual, expected)

    with wp.ScopedDevice(device):
        # Keep an element per multiprocessor once a third of the cells are masked out
        geo = _grid_for_element_dispatch(cells_per_sm=1.5)
        domain = fem.Cells(geo)

        # scalar space, non-symmetric form, on a subdomain, with mapped sparse construction
        space = fem.make_polynomial_space(geo, degree=2)
        mask = wp.array(np.arange(geo.cell_count()) % 3 != 1, dtype=int)
        subdomain = fem.Subdomain(domain, element_mask=mask)
        check(
            _value_grad_form,
            space,
            subdomain,
            # 4^3 quadrature points for 3^3 nodes, so that shape function tables are not square
            fem.RegularQuadrature(subdomain, order=6),
            bsr_options={"construction": "mapped"},
        )
        # same fields with a different accumulation type: kernels must not be shared with the previous check
        check(
            _value_grad_form,
            space,
            subdomain,
            fem.RegularQuadrature(subdomain, order=6),
            accumulate_dtype=wp.float32,
            bsr_options={"construction": "mapped"},
        )

        # shape functions evaluated in each element, with too many quadrature points for shared memory at once
        check(_value_grad_form, space, subdomain, _explicit_gauss_quadrature(subdomain, 4))

        # vector-valued shape functions: several value dofs per node dof
        nedelec = fem.make_polynomial_space(geo, degree=1, element_basis=fem.ElementBasis.NEDELEC_FIRST_KIND)
        check(_curl_form, nedelec, domain, fem.RegularQuadrature(domain, order=2))

        # vector space with several node dofs, particle quadrature with a varying number of points per cell
        vspace = fem.make_polynomial_space(geo, degree=1, dtype=wp.vec3)
        rng = np.random.default_rng(123)
        positions = wp.array(rng.uniform(0.01, 0.99, size=(2 * geo.cell_count(), 3)), dtype=wp.vec3)
        check(_vector_value_grad_form, vspace, domain, fem.PicQuadrature(domain, positions=positions))


def test_element_dispatch_pic_capture(test, device):
    """Capturing dispatched assembly with particle quadrature, with uneven particle counts and empty cells."""
    with wp.ScopedDevice(device):
        geo = _grid_for_element_dispatch()
        domain = fem.Cells(geo)
        space = fem.make_polynomial_space(geo, degree=1)
        fields = {"u": fem.make_trial(space, domain=domain), "v": fem.make_test(space, domain=domain)}

        positions = wp.array([(x, x, x) for x in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.65)], dtype=wp.vec3)
        quadrature = fem.PicQuadrature(domain, positions=positions)
        bsr_options = {"construction": "row_compress", "topology": "padded"}
        matrix = fem.integrate(
            bilinear_form,
            fields=fields,
            quadrature=quadrature,
            assembly="dispatch",
            bsr_options=bsr_options,
            kernel_options={"enable_backward": False},
        )
        expected = _dense(matrix)
        test.assertGreater(np.max(np.abs(expected)), 0.0)
        matrix.values.zero_()

        with wp.ScopedCapture(force_module_load=False) as capture:
            fem.integrate(
                bilinear_form,
                fields=fields,
                quadrature=quadrature,
                assembly="dispatch",
                output=matrix,
                bsr_options={**bsr_options, "capacity": "reuse"},
                kernel_options={"enable_backward": False},
            )
        wp.capture_launch(capture.graph)

        np.testing.assert_allclose(_dense(matrix), expected, rtol=1.0e-6, atol=1.0e-7)


@integrand
def side_dispatch_boundary_form(s: Sample, domain: Domain, u: Field, v: Field):
    n = normal(domain, s)
    return u(s) * v(s) + wp.dot(grad(u, s), n) * v(s)


@integrand
def side_dispatch_interior_form(s: Sample, domain: Domain, u: Field, v: Field):
    n = normal(domain, s)
    return (
        fem.jump(u, s) * fem.jump(v, s)
        - wp.dot(fem.grad_average(u, s), n) * fem.jump(v, s)
        + fem.outer(u, s) * fem.inner(v, s)
        + wp.dot(fem.grad_outer(u, s), n) * fem.outer(v, s)
    )


def test_element_dispatch_side_assembly(test, device):
    """Dispatched side assembly matches generic assembly, with a side per multiprocessor."""
    rng = np.random.default_rng(123)
    sm_count = wp.get_device(device).sm_count
    res_2d = max(3, math.ceil(math.sqrt(sm_count)))
    res_3d = max(2, math.ceil((sm_count / 12.0) ** (1.0 / 3.0)))

    def rotated_trimesh():
        positions, tri_vidx = fem_example_utils.gen_trimesh(res=wp.vec2i(res_2d))
        # Rotate triangle vertices to cover more edge orientations
        tri_vidx = tri_vidx.numpy()
        shift = rng.integers(0, 3, size=tri_vidx.shape[0])
        tri_vidx = np.array([np.roll(t, s) for t, s in zip(tri_vidx, shift, strict=True)])
        return fem.Trimesh2D(wp.array(tri_vidx, dtype=int), positions)

    def tetmesh():
        positions, tet_vidx = fem_example_utils.gen_tetmesh(res=wp.vec3i(res_3d))
        return fem.Tetmesh(tet_vidx, positions)

    with wp.ScopedDevice(device):
        for geo in (fem.Grid2D(res=wp.vec2i(res_2d, res_2d - 1)), rotated_trimesh(), tetmesh()):
            for degree, discontinuous in ((1, False), (2, True)):
                space = fem.make_polynomial_space(geo, degree=degree, discontinuous=discontinuous)

                for domain, form in (
                    (fem.BoundarySides(geo), side_dispatch_boundary_form),
                    (fem.Sides(geo), side_dispatch_interior_form if discontinuous else side_dispatch_boundary_form),
                ):
                    kwargs = {
                        "fields": {"u": fem.make_trial(space, domain=domain), "v": fem.make_test(space, domain=domain)},
                        "quadrature": fem.RegularQuadrature(domain, order=2 * degree),
                        "kernel_options": {"enable_backward": False},
                    }
                    expected = fem.integrate(form, assembly="generic", **kwargs)
                    actual = fem.integrate(form, assembly="dispatch", **kwargs)
                    _assert_same_action(test, actual, expected, tol=1.0e-4)


@integrand
def _linear_value_grad_form(s: Sample, domain: Domain, v: Field):
    x = domain(s)
    return wp.sin(3.0 * x[0]) * v(s) + x[1] * grad(v, s)[0]


@integrand
def _linear_vector_form(s: Sample, domain: Domain, v: Field):
    x = domain(s)
    return wp.dot(x, v(s)) + x[2] * div(v, s)


@integrand
def _linear_curl_form(s: Sample, domain: Domain, v: Field):
    return wp.dot(domain(s), v(s)) + curl(v, s)[0]


@integrand
def _linear_side_form(s: Sample, domain: Domain, v: Field):
    x = domain(s)
    n = normal(domain, s)
    return x[0] * fem.jump(v, s) + x[1] * fem.outer(v, s) + wp.dot(fem.grad_outer(v, s), n)


def test_linear_dispatch_assembly(test, device):
    """Dispatched linear-form assembly matches generic assembly."""

    def check(form, space, domain, quadrature, **kwargs):
        kwargs["fields"] = {"v": fem.make_test(space, domain=domain)}
        kwargs["kernel_options"] = {"enable_backward": False}
        ref = fem.integrate(form, quadrature=quadrature, assembly="generic", **kwargs).numpy()
        scale = np.max(np.abs(ref))
        test.assertGreater(scale, 0.0)

        res = fem.integrate(form, quadrature=quadrature, assembly="dispatch", **kwargs)
        np.testing.assert_allclose(res.numpy(), ref, rtol=0.0, atol=1.0e-5 * scale)

        # adding to an existing output
        fem.integrate(form, quadrature=quadrature, assembly="dispatch", output=res, add=True, **kwargs)
        np.testing.assert_allclose(res.numpy(), 2.0 * ref, rtol=0.0, atol=2.0e-5 * scale)

    with wp.ScopedDevice(device):
        geo = fem.Grid3D(res=wp.vec3i(2))
        domain = fem.Cells(geo)

        # scalar space on a subdomain, with float64 and float32 accumulation
        space = fem.make_polynomial_space(geo, degree=2)
        mask = wp.array(np.arange(geo.cell_count()) % 3 != 1, dtype=int)
        subdomain = fem.Subdomain(domain, element_mask=mask)
        quadrature = fem.RegularQuadrature(subdomain, order=6)
        check(_linear_value_grad_form, space, subdomain, quadrature)
        check(_linear_value_grad_form, space, subdomain, quadrature, accumulate_dtype=wp.float32)

        # many quadrature points per element on few elements, which CUDA devices split over the threads of a tile,
        # with shape functions tabulated once or evaluated in each element
        check(_linear_value_grad_form, space, subdomain, fem.RegularQuadrature(subdomain, order=9))
        check(_linear_value_grad_form, space, subdomain, _explicit_gauss_quadrature(subdomain, 5))

        # vector space with several node dofs, particle quadrature with a varying number of points per cell
        vspace = fem.make_polynomial_space(geo, degree=1, dtype=wp.vec3)
        rng = np.random.default_rng(123)
        positions = wp.array(rng.uniform(0.01, 0.99, size=(40, 3)), dtype=wp.vec3)
        check(_linear_vector_form, vspace, domain, fem.PicQuadrature(domain, positions=positions))

        # vector-valued shape functions: several value dofs per node dof
        nedelec = _nedelec_tet_space()
        tet_domain = fem.Cells(nedelec.geometry)
        check(_linear_curl_form, nedelec, tet_domain, fem.RegularQuadrature(tet_domain, order=2))

        # sides of a discontinuous space: nodes of both adjacent cells
        geo_2d = fem.Grid2D(res=wp.vec2i(3, 2))
        dg_space = fem.make_polynomial_space(geo_2d, degree=2, discontinuous=True)
        sides = fem.Sides(geo_2d)
        check(_linear_side_form, dg_space, sides, fem.RegularQuadrature(sides, order=4))


# -- Device setup and test registration --

devices = get_test_devices()
cuda_devices = get_selected_cuda_test_devices()
devices_with_graph_capture_allocation = get_test_devices_with_graph_capture_allocation()


def test_integrate_scalar_output_layouts(test, device):
    with wp.ScopedDevice(device):
        geo = fem.Grid2D(res=wp.vec2i(2, 2))
        space = fem.make_polynomial_space(geo, degree=1, dtype=wp.vec2)
        test_field = fem.make_test(space)
        node_count = space.node_count()
        dof_count = test_field.node_dof_count

        ref = fem.integrate(vector_component_form, fields={"v": test_field}).numpy()
        ref_flat = ref.reshape(node_count * dof_count)

        # flat scalar output, reinterpreted as (node_count, dof_count)
        out_flat = wp.zeros(node_count * dof_count, dtype=wp.float32)
        fem.integrate(vector_component_form, fields={"v": test_field}, output=out_flat)
        assert_np_equal(out_flat.numpy(), ref_flat, tol=1.0e-6)

        # 2d scalar output with matching last dimension
        out_2d = wp.zeros((node_count, dof_count), dtype=wp.float32)
        fem.integrate(vector_component_form, fields={"v": test_field}, output=out_2d)
        assert_np_equal(out_2d.numpy(), ref, tol=1.0e-6)

        # 2d scalar output with the wrong last dimension must be rejected, not written out of bounds
        out_narrow = wp.zeros((node_count, dof_count - 1), dtype=wp.float32)
        with test.assertRaisesRegex(RuntimeError, "last dimension must be of size 2"):
            fem.integrate(vector_component_form, fields={"v": test_field}, output=out_narrow)

        # flat scalar output that is too small must be rejected
        out_short = wp.zeros(node_count * dof_count - 1, dtype=wp.float32)
        with test.assertRaisesRegex(RuntimeError, f"at least {node_count * dof_count} entries"):
            fem.integrate(vector_component_form, fields={"v": test_field}, output=out_short)

        # flat scalar output must be contiguous, since it is reinterpreted through its pointer
        out_strided = wp.zeros(2 * node_count * dof_count, dtype=wp.float32)[::2]
        with test.assertRaisesRegex(RuntimeError, "must be contiguous"):
            fem.integrate(vector_component_form, fields={"v": test_field}, output=out_strided)

        # higher-dimensional scalar outputs are not reinterpreted
        out_3d = wp.zeros((node_count, dof_count, 1), dtype=wp.float32)
        with test.assertRaisesRegex(RuntimeError, "one- or two-dimensional"):
            fem.integrate(vector_component_form, fields={"v": test_field}, output=out_3d)


@integrand
def _test_at_field_nodes(s: Sample, w: Field, v: Field):
    total = float(0.0)
    for k in range(fem.node_count(w, s)):
        total += v(fem.at_node(w, s, k))
    return total


@integrand
def _test_times_field_node_values(s: Sample, w: Field, v: Field):
    total = float(0.0)
    for k in range(fem.node_count(w, s)):
        total += w(fem.at_node(w, s, k), k)
    return v(s) * total


@integrand
def _test_at_lookup(s: Sample, domain: Domain, v: Field):
    return v(fem.lookup(domain, domain(s)))


@integrand
def _test_at_free_sample(s: Sample, v: Field):
    return v(fem.make_free_sample(s.element_index, s.element_coords))


@integrand
def _vector_test_at_free_sample(s: Sample, v: Field):
    sample = fem.make_free_sample(s.element_index, s.element_coords)
    return wp.dot(v(sample), wp.vec2(1.0)) + wp.trace(grad(v, sample))


def test_lookup_test_field(test, device):
    """Test functions vanish at samples without a degree of freedom, such as those returned by lookup()."""
    with wp.ScopedDevice(device):
        geo = fem.Grid2D(res=wp.vec2i(3))
        space = fem.make_polynomial_space(geo, degree=1)
        test_field = fem.make_test(space)
        for form in (_test_at_lookup, _test_at_free_sample):
            for assembly in ("generic", "dispatch"):
                result = fem.integrate(form, fields={"v": test_field}, assembly=assembly)
                np.testing.assert_array_equal(result.numpy(), 0.0, err_msg=f"{form.name} {assembly}")

        # Vector-valued shape functions also vanish there
        for element_basis in (fem.ElementBasis.RAVIART_THOMAS, fem.ElementBasis.NEDELEC_FIRST_KIND):
            test_field = fem.make_test(fem.make_polynomial_space(geo, element_basis=element_basis))
            for assembly in ("generic", "dispatch"):
                result = fem.integrate(_vector_test_at_free_sample, fields={"v": test_field}, assembly=assembly)
                np.testing.assert_array_equal(result.numpy(), 0.0, err_msg=f"{element_basis} {assembly}")


def test_at_node_test_field(test, device):
    """Test functions are not defined at samples returned by at_node() on another field."""
    with wp.ScopedDevice(device):
        geo = fem.Grid2D(res=wp.vec2i(3))
        space = fem.make_polynomial_space(geo, degree=2)
        test_field = fem.make_test(space)
        field = space.make_field()
        fem.interpolate(bilinear_field, dest=field)
        fields = {"w": field, "v": test_field}

        # Reading another field at its nodes is fine, as long as the test function is evaluated at the sample itself
        generic = fem.integrate(_test_times_field_node_values, fields=fields, assembly="generic")
        dispatch = fem.integrate(_test_times_field_node_values, fields=fields, assembly="dispatch")
        np.testing.assert_allclose(dispatch.numpy(), generic.numpy(), rtol=1.0e-5, atol=1.0e-6)
        test.assertGreater(np.abs(generic.numpy()).max(), 0.0)

        # The sample returned by at_node() carries no test degree of freedom, so the test function vanishes there
        for assembly in ("generic", "dispatch"):
            result = fem.integrate(_test_at_field_nodes, fields=fields, assembly=assembly)
            np.testing.assert_array_equal(result.numpy(), 0.0, err_msg=assembly)


class TestFemIntegrate(unittest.TestCase):
    def test_make_space_partition_requires_space_topology(self):
        with self.assertRaisesRegex(TypeError, "missing 1 required positional argument: 'space_topology'"):
            fem.make_space_partition()

    def test_make_space_restriction_requires_space_source(self):
        with self.assertRaisesRegex(ValueError, "One of `space_partition` or `space_topology` must be provided"):
            fem.make_space_restriction()

    def test_removed_deprecated_fem_arguments(self):
        device = "cpu"

        with wp.ScopedDevice(device):
            geo = fem.Grid2D(res=wp.vec2i(2))
            domain = fem.Cells(geometry=geo)
            scalar_space = fem.make_polynomial_space(geo, degree=1)

            with self.assertRaisesRegex(TypeError, "unexpected keyword argument 'space'"):
                fem.make_space_partition(space=scalar_space)
            modern_partition = fem.make_space_partition(space_topology=scalar_space.topology)
            self.assertEqual(modern_partition.node_count(), scalar_space.node_count())

            with self.assertRaisesRegex(TypeError, "unexpected keyword argument 'space'"):
                fem.make_space_restriction(space=scalar_space, domain=domain)
            modern_restriction = fem.make_space_restriction(space_topology=scalar_space.topology, domain=domain)
            self.assertEqual(modern_restriction.node_count(), scalar_space.node_count())

            modern_field = scalar_space.make_field()
            with self.assertRaisesRegex(TypeError, "unexpected keyword argument 'domain'"):
                fem.interpolate(bilinear_field, dest=modern_field, domain=domain)
            fem.interpolate(bilinear_field, dest=modern_field, at=domain)

            quadrature = fem.RegularQuadrature(domain=domain, order=1)
            modern_values = wp.empty(quadrature.total_point_count(), dtype=float, device=device)
            with self.assertRaisesRegex(TypeError, "unexpected keyword argument 'quadrature'"):
                fem.interpolate(piecewise_constant, dest=modern_values, quadrature=quadrature)
            fem.interpolate(piecewise_constant, dest=modern_values, at=quadrature)


add_function_test(TestFemIntegrate, "test_integrate_gradient", test_integrate_gradient, devices=devices)
add_function_test(TestFemIntegrate, "test_interpolate_gradient", test_interpolate_gradient, devices=devices)
add_function_test(TestFemIntegrate, "test_interpolate_first_gradient", test_interpolate_first_gradient, devices=devices)
add_function_test(TestFemIntegrate, "test_vector_divergence_theorem", test_vector_divergence_theorem, devices=devices)
add_function_test(TestFemIntegrate, "test_tensor_divergence_theorem", test_tensor_divergence_theorem, devices=devices)
add_function_test(TestFemIntegrate, "test_grad_decomposition", test_grad_decomposition, devices=devices)
add_function_test(TestFemIntegrate, "test_integrate_high_order", test_integrate_high_order, devices=cuda_devices)
add_function_test(
    TestFemIntegrate, "test_integrate_scalar_output_layouts", test_integrate_scalar_output_layouts, devices=devices
)
add_function_test(TestFemIntegrate, "test_padded_sparse_assembly", test_padded_sparse_assembly, devices=cuda_devices)
add_function_test(TestFemIntegrate, "test_mapped_sparse_assembly", test_mapped_sparse_assembly, devices=devices)
add_function_test(
    TestFemIntegrate,
    "test_deterministic_mapped_sparse_assembly",
    test_deterministic_mapped_sparse_assembly,
    devices=devices,
)
add_function_test(
    TestFemIntegrate,
    "test_triplet_assembly_unused_restriction_slots",
    test_triplet_assembly_unused_restriction_slots,
    devices=devices,
)
add_function_test(TestFemIntegrate, "test_interpolate_reduction", test_interpolate_reduction, devices=devices)
add_function_test(
    TestFemIntegrate, "test_interpolate_first_row_compression", test_interpolate_first_row_compression, devices=devices
)
add_function_test(
    TestFemIntegrate, "test_element_dispatch_assembly", test_element_dispatch_assembly, devices=cuda_devices
)
add_function_test(
    TestFemIntegrate,
    "test_element_dispatch_pic_capture",
    test_element_dispatch_pic_capture,
    devices=[d for d in get_test_devices_with_graph_capture_allocation_and_cuda_graph_module_load() if d.is_cuda],
)
add_function_test(
    TestFemIntegrate, "test_capturability", test_capturability, devices=devices_with_graph_capture_allocation
)
add_function_test(TestFemIntegrate, "test_restriction_rebuild", test_restriction_rebuild, devices=devices)
add_function_test(TestFemIntegrate, "test_at_node_test_field", test_at_node_test_field, devices=devices)
add_function_test(TestFemIntegrate, "test_lookup_test_field", test_lookup_test_field, devices=devices)
add_function_test(
    TestFemIntegrate,
    "test_element_dispatch_side_assembly",
    test_element_dispatch_side_assembly,
    devices=cuda_devices,
)
add_function_test(TestFemIntegrate, "test_linear_dispatch_assembly", test_linear_dispatch_assembly, devices=devices)

if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
