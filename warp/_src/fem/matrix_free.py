# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Matrix-free application of bilinear forms.

The operator built here reuses the first stage of dispatched assembly: the integrand is evaluated once at every
quadrature point for unit "Taylor" degrees of freedom of the test and trial fields (values and reference
gradients). Applying the operator to a vector then only needs the basis weights at quadrature points:

1. for each quadrature point, interpolate the trial-side Taylor values from the element's input coefficients and
   contract them with the stored integrand values;
2. for each (element, test node) pair, sum the products of the node's basis weights with these per-point values
   over the element's quadrature points;
3. for each test node, add up the sums of its elements.

The pair sums are stored at the pair's slot in the node-to-element lists of the test space restriction, and the
last step reads them in that fixed order, so results are deterministic and no atomics are needed.
"""

from typing import Any

import warp as wp
from warp._src.fem import cache
from warp._src.fem.domain import GeometryDomain
from warp._src.fem.field.virtual import (
    LocalTestField,
    LocalTrialField,
    borrow_dispatch_basis_table,
    borrow_dispatch_element_offsets,
    launch_linear_element_dispatch,
    make_dispatch_weights_func,
    make_linear_element_dispatch_kernel,
    make_linear_node_sum_dispatch_kernel,
    supports_dispatch_basis_table,
)
from warp._src.fem.matrix_free_tensor import make_tensor_node_kernel, tensor_product_tables
from warp._src.fem.quadrature import Quadrature
from warp._src.fem.space.restriction import borrow_element_partition_nodes
from warp._src.fem.types import NULL_ELEMENT_INDEX, NULL_NODE_INDEX
from warp._src.optim.linear import LinearOperator
from warp._src.types import type_is_vector, type_length, type_scalar_type


def _make_qp_kernel(
    test: LocalTestField,
    trial: LocalTrialField,
    quadrature: Quadrature,
    use_trial_table: bool,
    kernel_options: dict[str, Any] | None = None,
):
    """Kernel evaluating, at each quadrature point, the integrand values contracted with the interpolated input.

    One thread per quadrature evaluation point. The trial-side Taylor values (values and reference gradients of the
    input field) are interpolated from the element's input coefficients, then contracted with the integrand values
    stored by the first stage of dispatched assembly. The result, scaled by ``alpha``, is one value per test Taylor
    dof and test value dof.
    """
    domain = test.domain
    scalar_type = domain.geometry.scalar_type

    TRIAL_NODE_COUNT = trial.space.topology.MAX_NODES_PER_ELEMENT
    TRIAL_NODE_DOF_COUNT = trial.node_dof_count
    TRIAL_NODE_DOF_DIM = trial.value_dof_count // trial.node_dof_count
    TRIAL_VALUE_DOF_COUNT = trial.value_dof_count
    TEST_VALUE_DOF_COUNT = test.value_dof_count
    TEST_TAYLOR_DOF_COUNT = test.TAYLOR_DOF_COUNT
    TRIAL_TAYLOR_DOF_COUNT = trial.TAYLOR_DOF_COUNT

    trial_dof_vec = cache.cached_vec_type(length=TRIAL_TAYLOR_DOF_COUNT, dtype=scalar_type)
    trial_values_t = cache.cached_mat_type(shape=(TRIAL_VALUE_DOF_COUNT, TRIAL_TAYLOR_DOF_COUNT), dtype=scalar_type)
    qp_values_t = cache.cached_mat_type(shape=(TEST_TAYLOR_DOF_COUNT, TEST_VALUE_DOF_COUNT), dtype=scalar_type)

    trial_weights = make_dispatch_weights_func(trial)

    @cache.dynamic_kernel(
        suffix=(test.name, trial.name, quadrature.name, use_trial_table, "mf_qp"), kernel_options=kernel_options
    )
    def matrix_free_qp_kernel(
        qp_arg: quadrature.Arg,
        qp_element_index_arg: quadrature.ElementIndexArg,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        trial_basis_arg: trial.space.basis.BasisArg,
        trial_topo_arg: trial.space.topology.TopologyArg,
        trial_element_nodes: wp.array2d[int],
        trial_table: wp.array2d[trial_dof_vec],
        local_result: wp.array4d[scalar_type],
        alpha: scalar_type,
        x: wp.array2d[Any],
        qp_values: wp.array[qp_values_t],
    ):
        qp_eval_index = wp.tid()

        domain_element_index, qp = quadrature.evaluation_point_element_index(qp_element_index_arg, qp_eval_index)
        if domain_element_index == NULL_ELEMENT_INDEX:
            return

        element_index = domain.element_index(domain_index_arg, domain_element_index)
        if element_index == NULL_ELEMENT_INDEX:
            return

        if wp.static(not use_trial_table):
            coords = quadrature.point_coords(domain_arg, qp_arg, domain_element_index, element_index, qp)
            qp_index = quadrature.point_index(domain_arg, qp_arg, domain_element_index, element_index, qp)

        # Interpolate the trial Taylor values from the element's input coefficients
        u = trial_values_t()
        for n in range(TRIAL_NODE_COUNT):
            node_index = trial_element_nodes[domain_element_index, n]
            if node_index != NULL_NODE_INDEX:
                for val_dof in range(TRIAL_NODE_DOF_DIM):
                    if wp.static(use_trial_table):
                        w = trial_table[n, qp]
                    else:
                        w = trial_weights(
                            domain_arg, trial_topo_arg, trial_basis_arg, element_index, coords, n, qp_index
                        )[val_dof]
                    for node_dof in range(TRIAL_NODE_DOF_COUNT):
                        x_val = scalar_type(x[node_index, node_dof])
                        trial_dof = node_dof * TRIAL_NODE_DOF_DIM + val_dof
                        for b in range(TRIAL_TAYLOR_DOF_COUNT):
                            u[trial_dof, b] += x_val * w[b]

        # Contract with the integrand values at this point
        v = qp_values_t()
        for test_dof in range(TEST_VALUE_DOF_COUNT):
            for trial_dof in range(TRIAL_VALUE_DOF_COUNT):
                for a in range(TEST_TAYLOR_DOF_COUNT):
                    s = scalar_type(0.0)
                    for b in range(TRIAL_TAYLOR_DOF_COUNT):
                        s += (
                            local_result[test_dof, trial_dof, qp_eval_index, a * TRIAL_TAYLOR_DOF_COUNT + b]
                            * u[trial_dof, b]
                        )
                    v[a, test_dof] += s

        qp_values[qp_eval_index] = alpha * v

    return matrix_free_qp_kernel


@wp.kernel(module="unique")
def _scale_kernel(beta: Any, y: wp.array2d[Any], z: wp.array2d[Any]):
    i, j = wp.tid()
    if beta == z.dtype(0.0):
        z[i, j] = z.dtype(0.0)
    else:
        z[i, j] = beta * z.dtype(y[i, j])


def _as_node_dof_view(a: wp.array, node_count: int, node_dof_count: int, name: str) -> wp.array:
    """View ``a`` as a two-dimensional (node, node dof) array of scalars, as accepted by :func:`warp.sparse.bsr_mv`."""
    if not isinstance(a, wp.array):
        raise TypeError(f"'{name}' must be a Warp array")

    if a.ndim == 2:
        if a.shape[0] < node_count or a.shape[1] != node_dof_count or type_is_vector(a.dtype):
            raise ValueError(f"'{name}' must have shape ({node_count}, {node_dof_count}), got {a.shape}")
        # Rows past the operator's size are left untouched
        return a[:node_count]

    if a.ndim != 1:
        raise ValueError(f"'{name}' must be a one- or two-dimensional array")

    if type_is_vector(a.dtype):
        if type_length(a.dtype) != node_dof_count:
            raise ValueError(f"'{name}' vectors must have length {node_dof_count}")
        if a.shape[0] < node_count:
            raise ValueError(f"'{name}' must have at least {node_count} entries")
    elif a.shape[0] < node_count * node_dof_count:
        raise ValueError(f"'{name}' must have at least {node_count * node_dof_count} entries")

    if not a.is_contiguous:
        raise ValueError(f"'{name}' must be contiguous")

    return wp.array(
        ptr=a.ptr,
        shape=(node_count, node_dof_count),
        dtype=type_scalar_type(a.dtype),
        device=a.device,
        capacity=a.capacity,
    )


def build_matrix_free_operator(
    local_result: wp.array,
    domain: GeometryDomain,
    quadrature: Quadrature,
    test: LocalTestField,
    trial: LocalTrialField,
    output_dtype: type,
    device: wp.Device,
    kernel_options: dict[str, Any] | None,
    temporary_store: cache.TemporaryStore | None,
    test_tile_size: int = 1,
) -> LinearOperator:
    """Wrap the first stage of dispatched bilinear assembly in a linear operator.

    ``local_result`` holds the integrand values at each quadrature point, as returned by
    :func:`evaluate_bilinear_dispatch_integrand`, and is kept by the operator for its whole lifetime.
    The operator's storage is borrowed from ``temporary_store`` and returned to it when the operator is destroyed.
    ``test_tile_size`` is the number of threads per (element, test node) of the per-element sums over quadrature
    points, see :func:`make_linear_element_dispatch_kernel`.
    """
    scalar_type = domain.geometry.scalar_type
    qp_eval_count = quadrature.evaluation_point_count()

    test_node_count = test.space_partition.node_count()
    trial_node_count = trial.space_partition.node_count()
    test_node_dof_count = test.node_dof_count
    trial_node_dof_count = trial.node_dof_count

    if test_node_dof_count == 1 and trial_node_dof_count == 1:
        block_type = output_dtype
    else:
        block_type = cache.cached_mat_type(shape=(test_node_dof_count, trial_node_dof_count), dtype=output_dtype)

    tensor_tables = None
    tensor_node_kernel = None

    def make_operator(qp_pass=None, node_pass=None):
        def matvec(x: wp.array, y: wp.array, z: wp.array, alpha: float, beta: float):
            x_view = _as_node_dof_view(x, trial_node_count, trial_node_dof_count, "x")
            y_view = _as_node_dof_view(y, test_node_count, test_node_dof_count, "y")
            z_view = _as_node_dof_view(z, test_node_count, test_node_dof_count, "z")

            # Read the input before the output is overwritten, so that x and z may alias.
            if alpha != 0.0 and qp_pass is not None:
                qp_pass(x_view, alpha)

            if y_view.ptr != z_view.ptr or beta != 1.0:
                wp.launch(
                    _scale_kernel,
                    dim=z_view.shape,
                    inputs=[z_view.dtype(beta), y_view, z_view],
                    device=device,
                )

            if alpha != 0.0 and node_pass is not None:
                node_pass(z_view)

        return LinearOperator(
            shape=(test_node_count * test_node_dof_count, trial_node_count * trial_node_dof_count),
            dtype=block_type,
            device=device,
            matvec=matvec,
        )

    if test.TAYLOR_DOF_COUNT == 0 or trial.TAYLOR_DOF_COUNT == 0:
        return make_operator()

    qp_arg = quadrature.arg_value(device)
    qp_element_index_arg = quadrature.element_index_arg_value(device)
    domain_arg = domain.element_arg_value(device)
    domain_index_arg = domain.element_index_arg_value(device)
    test_arg = test.space_restriction.node_arg_value(device)
    test_basis_arg = test.space.basis.basis_arg_value(device)
    test_topo_arg = test.space.topology.topo_arg_value(device)
    trial_basis_arg = trial.space.basis.basis_arg_value(device)
    trial_topo_arg = trial.space.topology.topo_arg_value(device)

    use_test_table = supports_dispatch_basis_table(test, quadrature)
    use_trial_table = supports_dispatch_basis_table(trial, quadrature)

    # Storage held by the operator, returned to the temporary store when the operator is destroyed.
    qp_values = cache.borrow_temporary(
        temporary_store,
        shape=(qp_eval_count,),
        dtype=cache.cached_mat_type(shape=(test.TAYLOR_DOF_COUNT, test.value_dof_count), dtype=scalar_type),
        device=device,
    )
    node_sums = cache.borrow_temporary(
        temporary_store,
        shape=(test.space_restriction.total_node_element_count(),),
        dtype=cache.cached_vec_type(length=test.node_dof_count, dtype=scalar_type),
        device=device,
    )
    test_element_offsets = borrow_dispatch_element_offsets(test, test_arg, temporary_store, device, kernel_options)
    trial_element_nodes = borrow_element_partition_nodes(
        domain, trial.space.topology, trial.space_partition, temporary_store, device
    )

    # Sum-factorized node pass for tensor-product cells; declined unless the basis and quadrature are
    # tensor products. The qp pass is unchanged.
    tensor_tables = tensor_product_tables(test, quadrature, domain)
    if tensor_tables is not None:
        tensor_node_kernel = make_tensor_node_kernel(
            tensor_tables, test, quadrature, domain, kernel_options=kernel_options
        )

    # Test tables are read by quadrature point, trial tables by node. The tensor node pass does not use it.
    test_table = (
        borrow_dispatch_basis_table(
            test, quadrature, qp_arg, domain_arg, domain_index_arg, temporary_store, device, kernel_options
        )
        if tensor_tables is None and use_test_table
        else None
    )
    trial_table = (
        borrow_dispatch_basis_table(
            trial,
            quadrature,
            qp_arg,
            domain_arg,
            domain_index_arg,
            temporary_store,
            device,
            kernel_options,
            qp_major=False,
        )
        if use_trial_table
        else None
    )

    qp_kernel = _make_qp_kernel(test, trial, quadrature, use_trial_table, kernel_options)
    # Products are accumulated in the geometry's scalar type
    linear_element_kernel = make_linear_element_dispatch_kernel(
        test, quadrature, scalar_type, use_test_table, test_tile_size, kernel_options
    )
    node_sum_kernel = make_linear_node_sum_dispatch_kernel(test, scalar_type, kernel_options)

    def qp_pass(x: wp.array, alpha: float):
        # Per-point values from the input vector
        wp.launch(
            qp_kernel,
            dim=qp_eval_count,
            inputs=[
                qp_arg,
                qp_element_index_arg,
                domain_arg,
                domain_index_arg,
                trial_basis_arg,
                trial_topo_arg,
                trial_element_nodes,
                trial_table,
                local_result,
                scalar_type(alpha),
                x,
                qp_values,
            ],
            device=device,
        )

    def node_pass(z: wp.array):
        # Per (element, test node) sums over quadrature points, then per test node sums over elements
        if tensor_node_kernel is not None:
            wp.launch(
                tensor_node_kernel,
                dim=domain.element_count(),
                inputs=[
                    qp_arg,
                    domain_arg,
                    domain_index_arg,
                    test_element_offsets,
                    qp_values,
                    node_sums,
                ],
                device=device,
            )
            wp.launch(
                node_sum_kernel,
                dim=test.space_restriction.node_count(),
                inputs=[test_arg, node_sums, z],
                device=device,
            )
            return

        launch_linear_element_dispatch(
            linear_element_kernel,
            node_sum_kernel,
            test_tile_size,
            test,
            qp_arg,
            domain_arg,
            domain_index_arg,
            test_arg,
            test_basis_arg,
            test_topo_arg,
            test_element_offsets,
            test_table,
            qp_values,
            node_sums,
            z,
            device,
        )

    operator = make_operator(qp_pass, node_pass)
    # Application strategy, for tests and diagnostics
    operator._matrix_free_node = "tensor_product" if tensor_node_kernel is not None else "generic"
    return operator
