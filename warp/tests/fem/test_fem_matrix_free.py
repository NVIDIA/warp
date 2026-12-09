# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np

import warp as wp
import warp.examples.fem.utils as fem_example_utils
import warp.fem as fem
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
        np.testing.assert_allclose(x.numpy(), x_ref.numpy(), rtol=1.0e-7, atol=1.0e-9)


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


devices = get_test_devices()


class TestFemMatrixFree(unittest.TestCase):
    pass


add_function_test(TestFemMatrixFree, "test_matrix_free_matvec", test_matrix_free_matvec, devices=devices)
add_function_test(TestFemMatrixFree, "test_matrix_free_cg", test_matrix_free_cg, devices=devices)
add_function_test(TestFemMatrixFree, "test_matrix_free_matvec_args", test_matrix_free_matvec_args, devices=devices)
add_function_test(TestFemMatrixFree, "test_matrix_free_errors", test_matrix_free_errors, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
