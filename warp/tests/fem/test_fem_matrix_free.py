# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np

import warp as wp
import warp.examples.fem.utils as fem_example_utils
import warp.fem as fem
from warp._src.fem.matrix_free_tensor import _kernel_options_with_defaults
from warp.optim.linear import LinearOperator, cg
from warp.tests.unittest_utils import *


@fem.integrand
def _mixed_form(s: fem.Sample, u: fem.Field, v: fem.Field):
    # Non-symmetric combination of values and gradients
    g_u = fem.grad(u, s)
    g_v = fem.grad(v, s)
    return u(s) * v(s) + g_u[0] * v(s) - u(s) * g_v[1] + wp.dot(g_u, g_v)


@fem.integrand
def _elasticity_form(s: fem.Sample, u: fem.Field, v: fem.Field):
    return wp.ddot(fem.D(u, s), fem.D(v, s)) + fem.div(u, s) * fem.div(v, s) + wp.dot(u(s), v(s))


@fem.integrand
def _div_form(s: fem.Sample, u: fem.Field, q: fem.Field):
    return fem.div(u, s) * q(s)


@fem.integrand
def _mass_diffusion_form(s: fem.Sample, u: fem.Field, v: fem.Field):
    return u(s) * v(s) + wp.dot(fem.grad(u, s), fem.grad(v, s))


@fem.integrand
def _node_form(s: fem.Sample, domain: fem.Domain, u: fem.Field, v: fem.Field):
    return u(fem.at_node(v, s)) * v(s)


def _random_vector(rng, node_count, node_dof_count, scalar, device):
    if node_dof_count == 1:
        return wp.array(rng.standard_normal(node_count), dtype=scalar, device=device)
    return wp.array(
        rng.standard_normal((node_count, node_dof_count)),
        dtype=wp.types.vector(node_dof_count, scalar),
        device=device,
    )


def _check_against_assembled(test_case, form, test, trial, quadrature, device, tol):
    rng = np.random.default_rng(123)
    fields = {"u": trial, form.argspec.args[2]: test}

    A = fem.integrate(form, quadrature=quadrature, fields=fields, assembly="dispatch", device=device)
    op = fem.integrate(form, quadrature=quadrature, fields=fields, assembly="matrix_free", device=device)

    test_case.assertIsInstance(op, LinearOperator)
    test_case.assertEqual(op.shape, A.shape)
    test_case.assertEqual(op.dtype, A.dtype)

    scalar = A.scalar_type
    x = _random_vector(rng, A.ncol, A.block_shape[1], scalar, device)
    y = _random_vector(rng, A.nrow, A.block_shape[0], scalar, device)

    expected = wp.clone(y)
    wp.sparse.bsr_mv(A, x, expected, alpha=0.7, beta=-0.3)

    z = wp.empty_like(y)
    op.matvec(x, y, z, 0.7, -0.3)

    expected_np = expected.numpy()
    scale = np.max(np.abs(expected_np))
    np.testing.assert_allclose(z.numpy() / scale, expected_np / scale, atol=tol, rtol=0.0)

    # Output aliasing the input offset, with beta = 0
    op.matvec(x, y, y, 1.0, 0.0)
    wp.sparse.bsr_mv(A, x, expected, alpha=1.0, beta=0.0)
    expected_np = expected.numpy()
    scale = np.max(np.abs(expected_np))
    np.testing.assert_allclose(y.numpy() / scale, expected_np / scale, atol=tol, rtol=0.0)


def test_matrix_free_matvec(test, device):
    with wp.ScopedDevice(device):
        degree = 2

        # fp32 on a distorted hexahedral mesh, fp64 on a triangle mesh
        pos, hex_idx = fem_example_utils.gen_hexmesh(res=wp.vec3i(2))
        hex_pos = pos.numpy()
        hex_pos += 0.05 * np.sin(7.0 * hex_pos[:, [1, 2, 0]])
        pos, tri_idx = fem_example_utils.gen_trimesh(res=wp.vec2i(3))
        cases = (
            (fem.Hexmesh(hex_idx, wp.array(hex_pos, dtype=wp.vec3)), wp.float32, 1.0e-5, True),
            (fem.Trimesh2D(tri_idx, wp.array(pos.numpy(), dtype=wp.vec2d)), wp.float64, 1.0e-10, False),
        )

        for geo, scalar, tol, all_domains in cases:
            domain = fem.Cells(geo)
            quadrature = fem.RegularQuadrature(domain, order=2 * degree)

            space = fem.make_polynomial_space(geo, degree=degree, dtype=scalar)
            _check_against_assembled(
                test,
                _mixed_form,
                fem.make_test(space, domain=domain),
                fem.make_trial(space, domain=domain),
                quadrature,
                device,
                tol,
            )

            vspace = fem.make_polynomial_space(geo, degree=degree, dtype=wp.types.vector(geo.dimension, scalar))
            vtrial = fem.make_trial(vspace, domain=domain)
            _check_against_assembled(
                test, _elasticity_form, fem.make_test(vspace, domain=domain), vtrial, quadrature, device, tol
            )

            # Many quadrature points per element on few elements, which CUDA devices split over the threads of a tile
            _check_against_assembled(
                test,
                _elasticity_form,
                fem.make_test(vspace, domain=domain),
                vtrial,
                fem.RegularQuadrature(domain, order=9),
                device,
                tol,
            )

            # Rectangular operator with a lower-degree scalar test space
            qspace = fem.make_polynomial_space(geo, degree=degree - 1, dtype=scalar)
            _check_against_assembled(
                test, _div_form, fem.make_test(qspace, domain=domain), vtrial, quadrature, device, tol
            )

            if not all_domains:
                continue

            # Boundary sides
            sides = fem.BoundarySides(geo)
            _check_against_assembled(
                test,
                _mixed_form,
                fem.make_test(space, domain=sides),
                fem.make_trial(space, domain=sides),
                fem.RegularQuadrature(sides, order=2 * degree),
                device,
                tol,
            )

            # Space partition: rows and columns are partition nodes
            geo_partition = fem.LinearGeometryPartition(geo, partition_rank=1, partition_count=3)
            space_partition = fem.make_space_partition(space.topology, geo_partition, with_halo=False)
            partition_domain = fem.Cells(geo_partition)
            _check_against_assembled(
                test,
                _mixed_form,
                fem.make_test(space, space_partition=space_partition, domain=partition_domain),
                fem.make_trial(space, space_partition=space_partition, domain=partition_domain),
                fem.RegularQuadrature(partition_domain, order=2 * degree),
                device,
                tol,
            )


def test_matrix_free_cg(test, device):
    with wp.ScopedDevice(device):
        geo = fem.Grid3D(res=wp.vec3i(4), scalar_type=wp.float64)
        domain = fem.Cells(geo)
        space = fem.make_polynomial_space(geo, degree=2, dtype=wp.float64)
        fields = {"u": fem.make_trial(space, domain=domain), "v": fem.make_test(space, domain=domain)}

        A = fem.integrate(_mass_diffusion_form, fields=fields, assembly="dispatch")
        op = fem.integrate(_mass_diffusion_form, fields=fields, assembly="matrix_free")

        b = wp.array(np.random.default_rng(1).standard_normal(A.shape[0]), dtype=wp.float64)
        x_ref = wp.zeros_like(b)
        x = wp.zeros_like(b)

        # Uses CUDA graph capture of the solver iterations on CUDA devices
        cg(A, b, x_ref, tol=1.0e-10, maxiter=200)
        cg(op, b, x, tol=1.0e-10, maxiter=200)
        # The matrix-free application may sum the element contributions in a different order
        # (sum-factorized node pass for Grid3D), so the two CG trajectories differ by float
        # rounding amplified by the solver; both are converged to 1e-10.
        np.testing.assert_allclose(x.numpy(), x_ref.numpy(), rtol=1.0e-5, atol=1.0e-7)


def test_matrix_free_matvec_args(test, device):
    with wp.ScopedDevice(device):
        geo = fem.Grid2D(res=wp.vec2i(3))
        space = fem.make_polynomial_space(geo, degree=2, dtype=wp.vec2)
        fields = {"u": fem.make_trial(space), "v": fem.make_test(space)}
        op = fem.integrate(_elasticity_form, fields=fields, assembly="matrix_free")
        node_count = space.node_count()

        rng = np.random.default_rng(2)
        x = wp.array(rng.standard_normal((node_count, 2)), dtype=float)
        y_np = rng.standard_normal((node_count, 2)).astype(np.float32)
        y = wp.array(y_np, dtype=float)

        # With alpha zero, x is not read: non-finite input values must not reach the output
        x_nan = wp.full((node_count, 2), value=np.nan, dtype=float)
        z = wp.empty_like(y)
        op.matvec(x_nan, y, z, 0.0, 2.0)
        np.testing.assert_allclose(z.numpy(), 2.0 * y_np, rtol=1.0e-6)

        # Rows of a larger output array past the operator's size are left untouched
        z_ref = wp.empty_like(y)
        op.matvec(x, y, z_ref, 1.0, 0.5)
        z_large = wp.full((node_count + 3, 2), value=7.0, dtype=float)
        op.matvec(x, y, z_large, 1.0, 0.5)
        z_large_np = z_large.numpy()
        np.testing.assert_allclose(z_large_np[:node_count], z_ref.numpy(), rtol=1.0e-6)
        np.testing.assert_array_equal(z_large_np[node_count:], 7.0)


def test_matrix_free_errors(test, device):
    with wp.ScopedDevice(device):
        geo = fem.Grid2D(res=wp.vec2i(2))
        space = fem.make_polynomial_space(geo, degree=1)
        u = fem.make_trial(space)
        v = fem.make_test(space)

        @fem.integrand
        def linear_form(s: fem.Sample, v: fem.Field):
            return v(s)

        with test.assertRaisesRegex(ValueError, "bilinear form"):
            fem.integrate(linear_form, fields={"v": v}, assembly="matrix_free")

        with test.assertRaisesRegex(ValueError, "node operators"):
            fem.integrate(_node_form, fields={"u": u, "v": v}, assembly="matrix_free")

        A = fem.integrate(_mass_diffusion_form, fields={"u": u, "v": v})
        with test.assertRaisesRegex(ValueError, "output"):
            fem.integrate(_mass_diffusion_form, fields={"u": u, "v": v}, assembly="matrix_free", output=A)


def test_matrix_free_tensor_node(test, device):
    with wp.ScopedDevice(device):
        # Tensor-product cells use the sum-factorized node pass; everything else falls back
        geo = fem.Grid3D(res=wp.vec3i(4, 3, 2), scalar_type=wp.float32)
        for degree in (1, 2, 3):
            space = fem.make_polynomial_space(geo, degree=degree)
            domain = fem.Cells(geo)
            quadrature = fem.RegularQuadrature(domain, order=2 * degree)
            trial = fem.make_trial(space, domain=domain)
            test_field = fem.make_test(space, domain=domain)
            op = fem.integrate(
                _mass_diffusion_form,
                fields={"u": trial, "v": test_field},
                quadrature=quadrature,
                assembly="matrix_free",
            )
            test.assertEqual(op._matrix_free_node, "tensor_product")
            _check_against_assembled(test, _mass_diffusion_form, test_field, trial, quadrature, device, 1.0e-5)

            # Repeated calls with different inputs must not reuse stale per-element sums
            rng = np.random.default_rng(degree)
            x = wp.array(rng.standard_normal(op.shape[1]), dtype=space.dtype, device=device)
            z = wp.zeros(op.shape[0], dtype=space.dtype, device=device)
            op.matvec(x, z, z, 1.0, 0.0)
            x = wp.array(rng.standard_normal(op.shape[1]), dtype=space.dtype, device=device)
            op.matvec(x, z, z, 1.0, 0.0)
            assembled = fem.integrate(
                _mass_diffusion_form,
                fields={"u": trial, "v": test_field},
                quadrature=quadrature,
                assembly="dispatch",
            )
            expected = (assembled @ x).numpy()
            scale = max(np.abs(expected).max(), 1.0e-30)
            np.testing.assert_allclose(z.numpy() / scale, expected / scale, atol=1.0e-5, rtol=0.0)

        if device.is_cuda:
            # Building inside graph capture uses the tensor path: setup is host-only, no readback.
            space = fem.make_polynomial_space(geo, degree=2)
            domain = fem.Cells(geo)
            quadrature = fem.RegularQuadrature(domain, order=4)
            with wp.ScopedCapture(force_module_load=False) as capture:
                captured = fem.integrate(
                    _mass_diffusion_form,
                    fields={"u": fem.make_trial(space, domain=domain), "v": fem.make_test(space, domain=domain)},
                    quadrature=quadrature,
                    assembly="matrix_free",
                )
            wp.capture_launch(capture.graph)
            test.assertEqual(captured._matrix_free_node, "tensor_product")

        # 2D scalar spaces use the tensor path; vector-valued spaces keep the generic application
        geo2 = fem.Grid2D(res=wp.vec2i(3, 2))
        domain2 = fem.Cells(geo2)
        space2 = fem.make_polynomial_space(geo2, degree=2)
        quadrature2 = fem.RegularQuadrature(domain2, order=4)
        trial2 = fem.make_trial(space2, domain=domain2)
        test2 = fem.make_test(space2, domain=domain2)
        sop = fem.integrate(
            _mass_diffusion_form,
            fields={"u": trial2, "v": test2},
            quadrature=quadrature2,
            assembly="matrix_free",
        )
        test.assertEqual(sop._matrix_free_node, "tensor_product")
        _check_against_assembled(test, _mass_diffusion_form, test2, trial2, quadrature2, device, 1.0e-5)

        vspace = fem.make_polynomial_space(geo2, degree=2, dtype=wp.vec2)
        vop = fem.integrate(
            _elasticity_form,
            fields={"u": fem.make_trial(vspace), "v": fem.make_test(vspace)},
            assembly="matrix_free",
        )
        test.assertEqual(vop._matrix_free_node, "generic")

        # Hexmesh cells are tensor products too
        pos, hex_idx = fem_example_utils.gen_hexmesh(res=wp.vec3i(2))
        hex_pos = pos.numpy()
        hex_pos += 0.05 * np.sin(7.0 * hex_pos[:, [1, 2, 0]])
        hex_geo = fem.Hexmesh(hex_idx, wp.array(hex_pos, dtype=wp.vec3))
        hex_domain = fem.Cells(hex_geo)
        hex_space = fem.make_polynomial_space(hex_geo, degree=2)
        hex_quadrature = fem.RegularQuadrature(hex_domain, order=4)
        hex_trial = fem.make_trial(hex_space, domain=hex_domain)
        hex_test = fem.make_test(hex_space, domain=hex_domain)
        hex_op = fem.integrate(
            _mass_diffusion_form,
            fields={"u": hex_trial, "v": hex_test},
            quadrature=hex_quadrature,
            assembly="matrix_free",
        )
        test.assertEqual(hex_op._matrix_free_node, "tensor_product")
        _check_against_assembled(test, _mass_diffusion_form, hex_test, hex_trial, hex_quadrature, device, 1.0e-5)

        # Cap the 1D size so the unrolled kernel stays bounded; larger rules use the generic pass
        capped_space = fem.make_polynomial_space(geo, degree=2)
        capped_domain = fem.Cells(geo)
        capped_quadrature = fem.RegularQuadrature(capped_domain, order=6, family=fem.Polynomial.EQUISPACED_CLOSED)
        capped = fem.integrate(
            _mass_diffusion_form,
            fields={
                "u": fem.make_trial(capped_space, domain=capped_domain),
                "v": fem.make_test(capped_space, domain=capped_domain),
            },
            quadrature=capped_quadrature,
            assembly="matrix_free",
        )
        test.assertEqual(capped._matrix_free_node, "generic")

        # float64 uses the same tables with the geometry's scalar type
        geo64 = fem.Grid3D(res=wp.vec3i(3, 2, 2), scalar_type=wp.float64)
        space64 = fem.make_polynomial_space(geo64, degree=2)
        domain64 = fem.Cells(geo64)
        quadrature64 = fem.RegularQuadrature(domain64, order=4)
        trial64 = fem.make_trial(space64, domain=domain64)
        test64 = fem.make_test(space64, domain=domain64)
        op64 = fem.integrate(
            _mass_diffusion_form,
            fields={"u": trial64, "v": test64},
            quadrature=quadrature64,
            assembly="matrix_free",
        )
        test.assertEqual(op64._matrix_free_node, "tensor_product")
        _check_against_assembled(test, _mass_diffusion_form, test64, trial64, quadrature64, device, 1.0e-10)


def test_tensor_product_apis(test, device):
    with wp.ScopedDevice(device):
        geo = fem.Grid3D(res=wp.vec3i(2))
        space = fem.make_polynomial_space(geo, degree=2)
        nodes = space.basis.shape.tensor_product_nodes_1d()
        test.assertIsNotNone(nodes)
        test.assertEqual(nodes.size, 3)

        quadrature = fem.RegularQuadrature(fem.Cells(geo), order=4)
        points = quadrature.tensor_product_points_1d()
        test.assertIsNotNone(points)
        test.assertEqual(points.size, 3)

        geo2 = fem.Grid2D(res=wp.vec2i(2))
        space2 = fem.make_polynomial_space(geo2, degree=2)
        test.assertEqual(space2.basis.shape.tensor_product_nodes_1d().size, 3)
        test.assertEqual(fem.RegularQuadrature(fem.Cells(geo2), order=4).tensor_product_points_1d().size, 3)

        pos, tri_idx = fem_example_utils.gen_trimesh(res=wp.vec2i(2))
        tri_geo = fem.Trimesh2D(tri_idx, wp.array(pos.numpy(), dtype=wp.vec2d))
        tri_space = fem.make_polynomial_space(tri_geo, degree=2)
        test.assertIsNone(tri_space.basis.shape.tensor_product_nodes_1d())
        test.assertIsNone(fem.RegularQuadrature(fem.Cells(tri_geo), order=2).tensor_product_points_1d())

        # A custom quadrature that predates the tensor accessor must fall back, not raise
        class LegacyQuadrature(fem.RegularQuadrature):
            tensor_product_points_1d = fem.Quadrature.tensor_product_points_1d

        legacy_domain = fem.Cells(geo)
        legacy_quadrature = LegacyQuadrature(legacy_domain, order=4)
        test.assertIsNone(legacy_quadrature.tensor_product_points_1d())
        legacy_op = fem.integrate(
            _mass_diffusion_form,
            quadrature=legacy_quadrature,
            fields={
                "u": fem.make_trial(space, domain=legacy_domain),
                "v": fem.make_test(space, domain=legacy_domain),
            },
            assembly="matrix_free",
        )
        test.assertEqual(legacy_op._matrix_free_node, "generic")


def test_tensor_node_kernel_options(test, device):
    # The caller's enable_backward choice is inherited; the tensor kernel does not force it off
    test.assertNotIn("enable_backward", _kernel_options_with_defaults(None))
    test.assertTrue(_kernel_options_with_defaults({"enable_backward": True})["enable_backward"])
    test.assertFalse(_kernel_options_with_defaults({"enable_backward": False})["enable_backward"])
    test.assertEqual(_kernel_options_with_defaults(None)["max_unroll"], 1 << 14)


devices = get_test_devices()


class TestFemMatrixFree(unittest.TestCase):
    pass


add_function_test(TestFemMatrixFree, "test_matrix_free_matvec", test_matrix_free_matvec, devices=devices)
add_function_test(TestFemMatrixFree, "test_matrix_free_cg", test_matrix_free_cg, devices=devices)
add_function_test(TestFemMatrixFree, "test_matrix_free_matvec_args", test_matrix_free_matvec_args, devices=devices)
add_function_test(TestFemMatrixFree, "test_matrix_free_errors", test_matrix_free_errors, devices=devices)
add_function_test(TestFemMatrixFree, "test_matrix_free_tensor_node", test_matrix_free_tensor_node, devices=devices)
add_function_test(TestFemMatrixFree, "test_tensor_product_apis", test_tensor_product_apis, devices=devices)
add_function_test(
    TestFemMatrixFree, "test_tensor_node_kernel_options", test_tensor_node_kernel_options, devices=devices
)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
