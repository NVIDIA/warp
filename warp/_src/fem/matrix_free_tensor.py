# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sum-factorized node pass for matrix-free bilinear operators.

The operator in :mod:`warp._src.fem.matrix_free` evaluates its integrand at quadrature points once and
keeps those values. This module replaces only the second application pass (accumulating the test-node
contributions over quadrature points) for cells whose test basis and quadrature are tensor products:
the one-dimensional tables are built directly from the basis and quadrature objects, with no runtime
probing or host readback. Anything that is not a tensor product returns ``None`` and the generic node
pass is used.

The quadrature-point values and the deterministic per-node summation are unchanged.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

import warp as wp
from warp._src.fem import cache
from warp._src.fem.domain import Cells, GeometryDomain
from warp._src.fem.field.virtual import LocalAdjointField, LocalTestField, supports_dispatch_basis_table
from warp._src.fem.polynomial import lagrange_scales
from warp._src.fem.quadrature import Quadrature
from warp._src.fem.types import NULL_ELEMENT_INDEX

# Bounds the fully unrolled kernel and its per-thread arrays for high degree or quadrature order.
_MAX_TENSOR_SIZE_1D = 6


@dataclass(frozen=True)
class TensorTables:
    """One-dimensional factorization of a tensor-product scalar basis at tensor-product quadrature points."""

    dimension: int
    node_count_1d: int
    point_count_1d: int
    values: np.ndarray  # (point_count_1d, node_count_1d)
    derivatives: np.ndarray  # (point_count_1d, node_count_1d) in reference coordinates


def _taylor_layout(field: LocalAdjointField):
    counts = field._TAYLOR_DOF_COUNTS
    offsets = field._TAYLOR_DOF_OFFSETS
    return (
        counts[LocalAdjointField.INNER_DOF],
        counts[LocalAdjointField.OUTER_DOF],
        counts[LocalAdjointField.INNER_GRAD_DOF],
        counts[LocalAdjointField.OUTER_GRAD_DOF],
        offsets[LocalAdjointField.INNER_DOF],
        offsets[LocalAdjointField.INNER_GRAD_DOF],
    )


def _lagrange_1d(nodes: np.ndarray, points: np.ndarray):
    """Evaluate the 1D Lagrange polynomials and their derivatives at ``points``."""
    n = nodes.size
    scales = lagrange_scales(nodes)
    values = np.ones((points.size, n))
    derivatives = np.zeros((points.size, n))
    for a in range(n):
        others = [b for b in range(n) if b != a]
        values[:, a] = (np.prod([points - nodes[b] for b in others], axis=0) if others else 1.0) * scales[a]
        for skip in others:
            rest = [b for b in others if b != skip]
            term = np.prod([points - nodes[b] for b in rest], axis=0) if rest else np.ones_like(points)
            derivatives[:, a] += term * scales[a]
    return values, derivatives


def tensor_product_tables(
    test: LocalTestField,
    quadrature: Quadrature,
    domain: GeometryDomain,
) -> TensorTables | None:
    """Factor the test basis into 1D tables, or return ``None`` if the fast path does not apply.

    The tables are built from the basis shape and the quadrature rule themselves: no probing, no host
    readback, and no fit tolerance. The trial field does not participate.
    """
    if not isinstance(domain, Cells):
        return None
    if not supports_dispatch_basis_table(test, quadrature):
        return None

    shape = getattr(test.space.basis, "shape", None)
    if shape is None:
        return None

    nodes_1d = shape.tensor_product_nodes_1d()
    points_1d = quadrature.tensor_product_points_1d()
    if nodes_1d is None or points_1d is None:
        return None

    nodes_1d = np.asarray(nodes_1d, dtype=np.float64)
    points_1d = np.asarray(points_1d, dtype=np.float64)
    if nodes_1d.size < 1 or points_1d.size < 1:
        return None
    if nodes_1d.size > _MAX_TENSOR_SIZE_1D or points_1d.size > _MAX_TENSOR_SIZE_1D:
        return None

    dimension = domain.reference_element().prototype.dimension
    if dimension not in (2, 3):
        return None
    if nodes_1d.size**dimension != test.space.topology.MAX_NODES_PER_ELEMENT:
        return None
    if test.value_dof_count != 1:
        return None

    inner, outer, inner_grad, outer_grad, _, _ = _taylor_layout(test)
    if outer != 0 or outer_grad != 0:
        return None
    if inner_grad not in (0, dimension):
        return None
    if inner + inner_grad == 0:
        return None

    values_1d, derivatives_1d = _lagrange_1d(nodes_1d, points_1d)
    return TensorTables(
        dimension=dimension,
        node_count_1d=int(nodes_1d.size),
        point_count_1d=int(points_1d.size),
        values=values_1d,
        derivatives=derivatives_1d,
    )


def _kernel_options_with_defaults(kernel_options: dict[str, Any] | None) -> dict[str, Any]:
    """Keep caller options; only fill in the defaults this kernel needs."""
    options = dict(kernel_options or {})
    # The node pass writes internal qp_values/node_sums temporaries that carry no gradients: a tape
    # backward through the operator leaves x.grad at zero on both the generic and tensor paths.
    # Disable the adjoint so the fully unrolled kernel is not compiled with backward code.
    options["enable_backward"] = False
    options.setdefault("max_unroll", 1 << 14)
    return options


def _tensor_node_types(test: LocalTestField, tables: TensorTables, domain: GeometryDomain):
    scalar_type = domain.geometry.scalar_type
    mat_qp = wp.types.matrix(shape=(tables.point_count_1d, tables.node_count_1d), dtype=scalar_type)
    qp_values_t = cache.cached_mat_type(shape=(test.TAYLOR_DOF_COUNT, test.value_dof_count), dtype=scalar_type)
    node_sum_t = cache.cached_vec_type(length=test.node_dof_count, dtype=scalar_type)
    return mat_qp, qp_values_t, node_sum_t


def _make_tensor_node_kernel_3d(
    tables: TensorTables,
    test: LocalTestField,
    quadrature: Quadrature,
    domain: GeometryDomain,
    kernel_options: dict[str, Any] | None = None,
):
    P = tables.node_count_1d
    Q = tables.point_count_1d
    NQ = Q**3

    test_inner, _, test_grad, _, test_inner_begin, test_grad_begin = _taylor_layout(test)
    scalar_type = domain.geometry.scalar_type
    mat_qp, qp_values_t, node_sum_t = _tensor_node_types(test, tables, domain)
    vec_q = wp.types.vector(length=NQ, dtype=scalar_type)
    vec_pqq = wp.types.vector(length=P * Q * Q, dtype=scalar_type)
    vec_ppq = wp.types.vector(length=P * P * Q, dtype=scalar_type)

    B = wp.constant(mat_qp(*tables.values.ravel().tolist()))
    D = wp.constant(mat_qp(*tables.derivatives.ravel().tolist()))

    @cache.dynamic_kernel(
        ("tensor_node_3d", test.name, quadrature.name, P, Q),
        kernel_options=_kernel_options_with_defaults(kernel_options),
    )
    def tensor_node_kernel(
        qp_arg: quadrature.Arg,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        element_offsets: wp.array2d[int],
        qp_values: wp.array[qp_values_t],
        node_sums: wp.array[node_sum_t],
    ):
        element = wp.tid()
        element_index = domain.element_index(domain_index_arg, element)
        if element_index == NULL_ELEMENT_INDEX:
            return

        fv = vec_q()
        fx = vec_q()
        fy = vec_q()
        fz = vec_q()
        for tq in range(wp.static(NQ)):
            qp_eval_index = quadrature.point_evaluation_index(domain_arg, qp_arg, element, element_index, tq)
            value = qp_values[qp_eval_index]
            if wp.static(test_inner != 0):
                fv[tq] = value[test_inner_begin, 0]
            if wp.static(test_grad != 0):
                fx[tq] = value[test_grad_begin + 0, 0]
                fy[tq] = value[test_grad_begin + 1, 0]
                fz[tq] = value[test_grad_begin + 2, 0]

        # transpose: quadrature points -> nodes
        tv = vec_pqq()
        ty = vec_pqq()
        tz = vec_pqq()
        for a in range(wp.static(P)):
            for qb in range(wp.static(Q)):
                for qc in range(wp.static(Q)):
                    k = (a * Q + qb) * Q + qc
                    for qa in range(wp.static(Q)):
                        tq = (qa * Q + qb) * Q + qc
                        tv[k] += B[qa, a] * fv[tq] + D[qa, a] * fx[tq]
                        ty[k] += B[qa, a] * fy[tq]
                        tz[k] += B[qa, a] * fz[tq]
        pv = vec_ppq()
        pz = vec_ppq()
        for a in range(wp.static(P)):
            for b in range(wp.static(P)):
                for qc in range(wp.static(Q)):
                    k = (a * P + b) * Q + qc
                    for qb in range(wp.static(Q)):
                        kk = (a * Q + qb) * Q + qc
                        pv[k] += B[qb, b] * tv[kk] + D[qb, b] * ty[kk]
                        pz[k] += B[qb, b] * tz[kk]
        for a in range(wp.static(P)):
            for b in range(wp.static(P)):
                for c in range(wp.static(P)):
                    offset = element_offsets[element, (a * P + b) * P + c]
                    if offset < 0:
                        continue
                    s = scalar_type(0.0)
                    for qc in range(wp.static(Q)):
                        k = (a * P + b) * Q + qc
                        s += B[qc, c] * pv[k] + D[qc, c] * pz[k]
                    out = node_sum_t()
                    out[0] = s
                    node_sums[offset] = out

    return tensor_node_kernel


def _make_tensor_node_kernel_2d(
    tables: TensorTables,
    test: LocalTestField,
    quadrature: Quadrature,
    domain: GeometryDomain,
    kernel_options: dict[str, Any] | None = None,
):
    P = tables.node_count_1d
    Q = tables.point_count_1d
    NQ = Q**2

    test_inner, _, test_grad, _, test_inner_begin, test_grad_begin = _taylor_layout(test)
    scalar_type = domain.geometry.scalar_type
    mat_qp, qp_values_t, node_sum_t = _tensor_node_types(test, tables, domain)
    vec_q = wp.types.vector(length=NQ, dtype=scalar_type)
    vec_pq = wp.types.vector(length=P * Q, dtype=scalar_type)

    B = wp.constant(mat_qp(*tables.values.ravel().tolist()))
    D = wp.constant(mat_qp(*tables.derivatives.ravel().tolist()))

    @cache.dynamic_kernel(
        ("tensor_node_2d", test.name, quadrature.name, P, Q),
        kernel_options=_kernel_options_with_defaults(kernel_options),
    )
    def tensor_node_kernel(
        qp_arg: quadrature.Arg,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        element_offsets: wp.array2d[int],
        qp_values: wp.array[qp_values_t],
        node_sums: wp.array[node_sum_t],
    ):
        element = wp.tid()
        element_index = domain.element_index(domain_index_arg, element)
        if element_index == NULL_ELEMENT_INDEX:
            return

        fv = vec_q()
        fx = vec_q()
        fy = vec_q()
        for tq in range(wp.static(NQ)):
            qp_eval_index = quadrature.point_evaluation_index(domain_arg, qp_arg, element, element_index, tq)
            value = qp_values[qp_eval_index]
            if wp.static(test_inner != 0):
                fv[tq] = value[test_inner_begin, 0]
            if wp.static(test_grad != 0):
                fx[tq] = value[test_grad_begin + 0, 0]
                fy[tq] = value[test_grad_begin + 1, 0]

        tv = vec_pq()
        ty = vec_pq()
        for a in range(wp.static(P)):
            for qb in range(wp.static(Q)):
                k = a * Q + qb
                for qa in range(wp.static(Q)):
                    tq = qa * Q + qb
                    tv[k] += B[qa, a] * fv[tq] + D[qa, a] * fx[tq]
                    ty[k] += B[qa, a] * fy[tq]

        for a in range(wp.static(P)):
            for b in range(wp.static(P)):
                offset = element_offsets[element, a * P + b]
                if offset < 0:
                    continue
                s = scalar_type(0.0)
                for qb in range(wp.static(Q)):
                    k = a * Q + qb
                    s += B[qb, b] * tv[k] + D[qb, b] * ty[k]
                out = node_sum_t()
                out[0] = s
                node_sums[offset] = out

    return tensor_node_kernel


def make_tensor_node_kernel(
    tables: TensorTables,
    test: LocalTestField,
    quadrature: Quadrature,
    domain: GeometryDomain,
    kernel_options: dict[str, Any] | None = None,
):
    """Make the sum-factorized node pass writing the operator's per-(element, node) sums."""
    if tables.dimension == 2:
        return _make_tensor_node_kernel_2d(tables, test, quadrature, domain, kernel_options=kernel_options)
    return _make_tensor_node_kernel_3d(tables, test, quadrature, domain, kernel_options=kernel_options)
