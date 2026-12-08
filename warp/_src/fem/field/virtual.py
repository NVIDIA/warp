# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from bisect import bisect_right
from functools import cached_property
from typing import Any, ClassVar, NamedTuple

import warp as wp
import warp._src.fem.operator as operator
from warp._src.fem import cache
from warp._src.fem.domain import GeometryDomain
from warp._src.fem.linalg import basis_coefficient, generalized_inner, generalized_outer
from warp._src.fem.quadrature import Quadrature
from warp._src.fem.space import FunctionSpace, SpacePartition, SpaceRestriction
from warp._src.fem.types import (
    NULL_DOF_INDEX,
    NULL_ELEMENT_INDEX,
    NULL_NODE_INDEX,
    DofIndex,
    ElementIndex,
    get_node_coord,
    get_node_index_in_element,
)
from warp._src.fem.utils import type_zero_element

from .field import SpaceField


@wp.func
def _dof_slots(dof: DofIndex):
    """Return the node and coordinate slots of a degree of freedom, and whether it is valid.

    Samples built by ``lookup()`` or by ``at_node()`` on other fields carry no test or trial
    degree of freedom (``NULL_DOF_INDEX``). Weight functions accept its -1 slots, as negative
    indices wrap within arrays and vectors, and the evaluators zero out the resulting weights
    so that the functions vanish there.
    """
    node = get_node_index_in_element(dof)
    return node, get_node_coord(dof), node >= 0


class AdjointField(SpaceField):
    """Adjoint of a discrete field with respect to its degrees of freedom."""

    _dynamic_attribute_constructors: ClassVar = {
        "EvalArg": lambda obj: obj._make_eval_arg(),
        "ElementEvalArg": lambda obj: obj._make_element_eval_arg(),
        "eval_degree": lambda obj: obj._make_eval_degree(),
        "eval_inner": lambda obj: obj._make_eval_inner(),
        "eval_grad_inner": lambda obj: obj._make_eval_grad_inner(),
        "eval_div_inner": lambda obj: obj._make_eval_div_inner(),
        "eval_outer": lambda obj: obj._make_eval_outer(),
        "eval_grad_outer": lambda obj: obj._make_eval_grad_outer(),
        "eval_div_outer": lambda obj: obj._make_eval_div_outer(),
        "node_count": lambda obj: obj._make_node_count(),
        "at_node": lambda obj: obj._make_at_node(),
        "node_index": lambda obj: obj._make_node_index(),
        "node_inner_weight": lambda obj: obj._make_node_inner_weight(),
        "node_outer_weight": lambda obj: obj._make_node_outer_weight(),
        "node_inner_weight_gradient": lambda obj: obj._make_node_inner_weight_gradient(),
        "node_outer_weight_gradient": lambda obj: obj._make_node_outer_weight_gradient(),
    }

    def __init__(self, space: FunctionSpace, space_partition: SpacePartition, domain: GeometryDomain):
        super().__init__(space, space_partition=space_partition)

        self.node_dof_count = self.space.NODE_DOF_COUNT
        self.value_dof_count = self.space.VALUE_DOF_COUNT
        self.domain = domain
        self.SampleType = domain.geometry.sample_type

        cache.setup_dynamic_attributes(self)

    def _make_eval_arg(self):
        @cache.dynamic_struct(suffix=self.name)
        class EvalArg:
            basis_arg: self.space.basis.BasisArg
            topo_arg: self.space.topology.TopologyArg

        return EvalArg

    @cache.cached_arg_value
    def eval_arg_value(self, device):
        return super().eval_arg_value(device)

    def fill_eval_arg(self, arg, device):
        self.space.basis.fill_basis_arg(arg.basis_arg, device)
        self.space.topology.fill_topo_arg(arg.topo_arg, device)

    @cached_property
    def name(self) -> str:
        return f"{self.__class__.__name__}{self.space.name}{self._space_partition.name}"

    def rebind(self, space: FunctionSpace, space_partition: SpacePartition, domain: GeometryDomain):
        """Rebind the field to a new space partition, space and domain.
        The new space topology and space must be of similar types as the current ones
        """

        if (
            space_partition.space_topology.name != self.space_partition.space_topology.name
            or space.name != self.space.name
        ):
            raise ValueError("Incompatible space and/or space partition")

        self._space = space
        self._space_partition = space_partition
        self.domain = domain

        self.eval_arg_value.invalidate(self)

    def _make_element_eval_arg(self):
        @cache.dynamic_struct(suffix=self.name)
        class ElementEvalArg:
            elt_arg: self.space.topology.ElementArg
            eval_arg: self.EvalArg

        return ElementEvalArg

    def _make_eval_inner(self):
        @cache.dynamic_func(suffix=self.name)
        def eval_test_inner(args: self.ElementEvalArg, s: self.SampleType):
            node, coord, valid = _dof_slots(self._get_dof(s))
            node_weight = self.space.basis.element_inner_weight(
                args.elt_arg,
                args.eval_arg.topo_arg,
                args.eval_arg.basis_arg,
                s.element_index,
                s.element_coords,
                node,
                s.qp_index,
            )
            node_weight = wp.where(valid, node_weight, type(node_weight)(0.0))
            local_value_map = self.space.local_value_map_inner(args.elt_arg, s.element_index, s.element_coords)
            dof_value = self.space.node_basis_element(coord)
            return self.space.space_value(dof_value, node_weight, local_value_map)

        return eval_test_inner

    def _make_eval_grad_inner(self):
        if not self.space.gradient_valid():
            return None

        @cache.dynamic_func(suffix=self.name)
        def eval_grad_inner(args: self.ElementEvalArg, s: self.SampleType):
            node, coord, valid = _dof_slots(self._get_dof(s))
            nabla_weight = self.space.basis.element_inner_weight_gradient(
                args.elt_arg,
                args.eval_arg.topo_arg,
                args.eval_arg.basis_arg,
                s.element_index,
                s.element_coords,
                node,
                s.qp_index,
            )
            nabla_weight = wp.where(valid, nabla_weight, type(nabla_weight)(0.0))
            grad_transform = self.space.element_inner_reference_gradient_transform(args.elt_arg, s)
            local_value_map = self.space.local_value_map_inner(args.elt_arg, s.element_index, s.element_coords)
            dof_value = self.space.node_basis_element(coord)
            return self.space.space_gradient(dof_value, nabla_weight * grad_transform, local_value_map)

        return eval_grad_inner

    def _make_eval_div_inner(self):
        if not self.space.divergence_valid():
            return None

        @cache.dynamic_func(suffix=self.name)
        def eval_div_inner(args: self.ElementEvalArg, s: self.SampleType):
            node, coord, valid = _dof_slots(self._get_dof(s))
            nabla_weight = self.space.basis.element_inner_weight_gradient(
                args.elt_arg,
                args.eval_arg.topo_arg,
                args.eval_arg.basis_arg,
                s.element_index,
                s.element_coords,
                node,
                s.qp_index,
            )
            nabla_weight = wp.where(valid, nabla_weight, type(nabla_weight)(0.0))
            grad_transform = self.space.element_inner_reference_gradient_transform(args.elt_arg, s)
            local_value_map = self.space.local_value_map_inner(args.elt_arg, s.element_index, s.element_coords)
            dof_value = self.space.node_basis_element(coord)
            return self.space.space_divergence(dof_value, nabla_weight * grad_transform, local_value_map)

        return eval_div_inner

    def _make_eval_outer(self):
        @cache.dynamic_func(suffix=self.name)
        def eval_test_outer(args: self.ElementEvalArg, s: self.SampleType):
            node, coord, valid = _dof_slots(self._get_dof(s))
            node_weight = self.space.basis.element_outer_weight(
                args.elt_arg,
                args.eval_arg.topo_arg,
                args.eval_arg.basis_arg,
                s.element_index,
                s.element_coords,
                node,
                s.qp_index,
            )
            node_weight = wp.where(valid, node_weight, type(node_weight)(0.0))
            local_value_map = self.space.local_value_map_outer(args.elt_arg, s.element_index, s.element_coords)
            dof_value = self.space.node_basis_element(coord)
            return self.space.space_value(dof_value, node_weight, local_value_map)

        return eval_test_outer

    def _make_eval_grad_outer(self):
        if not self.space.gradient_valid():
            return None

        @cache.dynamic_func(suffix=self.name)
        def eval_grad_outer(args: self.ElementEvalArg, s: self.SampleType):
            node, coord, valid = _dof_slots(self._get_dof(s))
            nabla_weight = self.space.basis.element_outer_weight_gradient(
                args.elt_arg,
                args.eval_arg.topo_arg,
                args.eval_arg.basis_arg,
                s.element_index,
                s.element_coords,
                node,
                s.qp_index,
            )
            nabla_weight = wp.where(valid, nabla_weight, type(nabla_weight)(0.0))
            grad_transform = self.space.element_outer_reference_gradient_transform(args.elt_arg, s)
            local_value_map = self.space.local_value_map_outer(args.elt_arg, s.element_index, s.element_coords)
            dof_value = self.space.node_basis_element(coord)
            return self.space.space_gradient(dof_value, nabla_weight * grad_transform, local_value_map)

        return eval_grad_outer

    def _make_eval_div_outer(self):
        if not self.space.divergence_valid():
            return None

        @cache.dynamic_func(suffix=self.name)
        def eval_div_outer(args: self.ElementEvalArg, s: self.SampleType):
            node, coord, valid = _dof_slots(self._get_dof(s))
            nabla_weight = self.space.basis.element_outer_weight_gradient(
                args.elt_arg,
                args.eval_arg.topo_arg,
                args.eval_arg.basis_arg,
                s.element_index,
                s.element_coords,
                node,
                s.qp_index,
            )
            nabla_weight = wp.where(valid, nabla_weight, type(nabla_weight)(0.0))
            grad_transform = self.space.element_outer_reference_gradient_transform(args.elt_arg, s)
            local_value_map = self.space.local_value_map_outer(args.elt_arg, s.element_index, s.element_coords)
            dof_value = self.space.node_basis_element(coord)
            return self.space.space_divergence(dof_value, nabla_weight * grad_transform, local_value_map)

        return eval_div_outer

    def _make_at_node(self):
        is_test_field = isinstance(self, TestField)

        @cache.dynamic_func(suffix=self.name)
        def at_node(args: self.ElementEvalArg, s: self.SampleType):
            node, coord, valid = _dof_slots(self._get_dof(s))
            if not valid:
                return s
            element_index, node_coords, owner_slot = self.space.basis.node_sample(
                args.elt_arg,
                args.eval_arg.topo_arg,
                args.eval_arg.basis_arg,
                s.element_index,
                node,
            )
            own_dof = DofIndex(owner_slot, coord)
            if wp.static(is_test_field):
                other_dof = s.trial_dof
            else:
                other_dof = s.test_dof
            if wp.static(self.space.basis.moves_node_samples):
                # The other slot refers to the original element of the other field's
                # topology, so it cannot follow the sample: evaluate that field to zero
                if element_index != s.element_index:
                    other_dof = NULL_DOF_INDEX

            if wp.static(is_test_field):
                return self.SampleType(element_index, node_coords, s.qp_index, s.qp_weight, own_dof, other_dof)
            return self.SampleType(element_index, node_coords, s.qp_index, s.qp_weight, other_dof, own_dof)

        return at_node

    def _make_node_index(self):
        @cache.dynamic_func(suffix=self.name)
        def node_index(args: self.ElementEvalArg, s: self.SampleType):
            node, _coord, valid = _dof_slots(self._get_dof(s))
            if not valid:
                return NULL_NODE_INDEX
            topo_arg = args.eval_arg.topo_arg
            return self.space.topology.element_node_index(args.elt_arg, topo_arg, s.element_index, node)

        return node_index

    def _make_node_count(self):
        @cache.dynamic_func(suffix=self.name)
        def node_count(args: self.ElementEvalArg, s: self.SampleType):
            topo_arg = args.eval_arg.topo_arg
            return self.space.topology.element_node_count(args.elt_arg, topo_arg, s.element_index)

        return node_count

    def _make_node_inner_weight(self):
        @cache.dynamic_func(suffix=self.name)
        def node_inner_weight(args: self.ElementEvalArg, s: self.SampleType):
            node, _coord, valid = _dof_slots(self._get_dof(s))
            node_weight = self.space.basis.element_inner_weight(
                args.elt_arg,
                args.eval_arg.topo_arg,
                args.eval_arg.basis_arg,
                s.element_index,
                s.element_coords,
                node,
                s.qp_index,
            )
            return wp.where(valid, node_weight, type(node_weight)(0.0))

        return node_inner_weight

    def _make_node_outer_weight(self):
        @cache.dynamic_func(suffix=self.name)
        def node_outer_weight(args: self.ElementEvalArg, s: self.SampleType):
            node, _coord, valid = _dof_slots(self._get_dof(s))
            node_weight = self.space.basis.element_outer_weight(
                args.elt_arg,
                args.eval_arg.topo_arg,
                args.eval_arg.basis_arg,
                s.element_index,
                s.element_coords,
                node,
                s.qp_index,
            )
            return wp.where(valid, node_weight, type(node_weight)(0.0))

        return node_outer_weight

    def _make_node_inner_weight_gradient(self):
        @cache.dynamic_func(suffix=self.name)
        def node_inner_weight_gradient(args: self.ElementEvalArg, s: self.SampleType):
            node, _coord, valid = _dof_slots(self._get_dof(s))
            node_weight_gradient = self.space.basis.element_inner_weight_gradient(
                args.elt_arg,
                args.eval_arg.topo_arg,
                args.eval_arg.basis_arg,
                s.element_index,
                s.element_coords,
                node,
                s.qp_index,
            )
            node_weight_gradient = wp.where(valid, node_weight_gradient, type(node_weight_gradient)(0.0))
            grad_transform = self.space.element_inner_reference_gradient_transform(args.elt_arg, s)
            return node_weight_gradient * grad_transform

        return node_inner_weight_gradient

    def _make_node_outer_weight_gradient(self):
        @cache.dynamic_func(suffix=self.name)
        def node_outer_weight_gradient(args: self.ElementEvalArg, s: self.SampleType):
            node, _coord, valid = _dof_slots(self._get_dof(s))
            node_weight_gradient = self.space.basis.element_outer_weight_gradient(
                args.elt_arg,
                args.eval_arg.topo_arg,
                args.eval_arg.basis_arg,
                s.element_index,
                s.element_coords,
                node,
                s.qp_index,
            )
            node_weight_gradient = wp.where(valid, node_weight_gradient, type(node_weight_gradient)(0.0))
            grad_transform = self.space.element_outer_reference_gradient_transform(args.elt_arg, s)
            return node_weight_gradient * grad_transform

        return node_outer_weight_gradient


class TestField(AdjointField):
    """Field defined over a space restriction that can be used as a test function.

    In order to reuse computations, it is possible to define the test field using a SpaceRestriction
    defined for a different value type than the test function value type, as long as the node topology is similar.
    """

    space_restriction: SpaceRestriction
    """Space restriction that defines the active test nodes."""

    def __init__(self, space: FunctionSpace, space_restriction: SpaceRestriction):
        if space_restriction.domain.dimension == space.dimension - 1:
            space = space.trace()

        if space_restriction.domain.dimension != space.dimension:
            raise ValueError("Incompatible space and domain dimensions")

        if space.topology != space_restriction.space_topology:
            raise ValueError("Incompatible space and space partition topologies")

        super().__init__(space, space_restriction.space_partition, space_restriction.domain)

        self.space_restriction = space_restriction

    def rebind(self, space: FunctionSpace, space_restriction: SpaceRestriction):
        """Rebind the test field to a new space restriction and space.
        The new space restriction and space must be of a similar type as the current ones
        """

        super().rebind(space, space_restriction.space_partition, space_restriction.domain)
        self.space_restriction = space_restriction

    @wp.func
    def _get_dof(s: Any):
        return s.test_dof


class TrialField(AdjointField):
    """Field defined over a domain that can be used as a trial function."""

    def __init__(
        self,
        space: FunctionSpace,
        space_partition: SpacePartition,
        domain: GeometryDomain,
    ):
        if domain.dimension == space.dimension - 1:
            space = space.trace()

        if domain.dimension != space.dimension:
            raise ValueError("Incompatible space and domain dimensions")

        if not space.topology.is_derived_from(space_partition.space_topology):
            raise ValueError("Incompatible space and space partition topologies")

        super().__init__(space, space_partition, domain)

    def partition_node_count(self) -> int:
        """Return the number of nodes in the associated space topology partition."""
        return self.space_partition.node_count()

    @wp.func
    def _get_dof(s: Any):
        return s.trial_dof


class LocalAdjointField(SpaceField):
    """
    A custom field specially for dispatched assembly.
    Stores adjoint and gradient adjoint at quadrature point locations.
    """

    INNER_DOF = wp.constant(0)
    OUTER_DOF = wp.constant(1)
    INNER_GRAD_DOF = wp.constant(2)
    OUTER_GRAD_DOF = wp.constant(3)
    DOF_TYPE_COUNT = wp.constant(4)

    _OP_DOF_MAP_CONTINUOUS: ClassVar[dict[operator.Operator, int]] = {
        operator.inner: INNER_DOF,
        operator.outer: INNER_DOF,
        operator.grad: INNER_GRAD_DOF,
        operator.grad_outer: OUTER_GRAD_DOF,
        operator.div: INNER_GRAD_DOF,
        operator.div_outer: OUTER_GRAD_DOF,
    }

    _OP_DOF_MAP_DISCONTINUOUS: ClassVar[dict[operator.Operator, int]] = {
        operator.inner: INNER_DOF,
        operator.outer: OUTER_DOF,
        operator.grad: INNER_GRAD_DOF,
        operator.grad_outer: OUTER_GRAD_DOF,
        operator.div: INNER_GRAD_DOF,
        operator.div_outer: OUTER_GRAD_DOF,
    }

    DofOffsets = wp.types.vector(length=DOF_TYPE_COUNT, dtype=int)

    @wp.struct
    class EvalArg:
        pass

    _dynamic_attribute_constructors: ClassVar = {
        "ElementEvalArg": lambda obj: obj._make_element_eval_arg(),
        "eval_degree": lambda obj: obj._make_eval_degree(),
        "_split_dof": lambda obj: obj._make_split_dof(),
        "eval_inner": lambda obj: obj._make_eval_inner(),
        "eval_grad_inner": lambda obj: obj._make_eval_grad_inner(),
        "eval_div_inner": lambda obj: obj._make_eval_div_inner(),
        "eval_outer": lambda obj: obj._make_eval_outer(),
        "eval_grad_outer": lambda obj: obj._make_eval_grad_outer(),
        "eval_div_outer": lambda obj: obj._make_eval_div_outer(),
    }

    def __init__(self, field: AdjointField):
        # if not isinstance(field.space, CollocatedFunctionSpace):
        #     raise NotImplementedError("Local assembly only implemented for collocated function spaces")

        super().__init__(field.space, space_partition=field.space_partition)
        self.global_field = field

        self.domain = self.global_field.domain
        self.SampleType = self.domain.geometry.sample_type
        self.node_dof_count = self.space.NODE_DOF_COUNT
        self.value_dof_count = self.space.VALUE_DOF_COUNT

        self._dof_suffix = ""
        self.at_node = None

        self._is_discontinuous = (self.space.basis.element_inner_weight != self.space.basis.element_outer_weight) or (
            self.space.basis.element_inner_weight_gradient != self.space.basis.element_outer_weight_gradient
        )

        self._TAYLOR_DOF_OFFSETS = LocalAdjointField.DofOffsets(0)
        self._TAYLOR_DOF_COUNTS = LocalAdjointField.DofOffsets(0)
        self.TAYLOR_DOF_COUNT = 0

        cache.setup_dynamic_attributes(self)

    def notify_operator_usage(self, ops: set[operator.Operator]):
        # Rebuild degrees-of-freedom offsets based on used operators

        operators_dof_map = (
            LocalAdjointField._OP_DOF_MAP_DISCONTINUOUS
            if self._is_discontinuous
            else LocalAdjointField._OP_DOF_MAP_CONTINUOUS
        )

        dof_counts = LocalAdjointField.DofOffsets(0)
        for op in ops:
            if op in operators_dof_map:
                dof_counts[operators_dof_map[op]] = 1

        grad_dim = self.geometry.cell_dimension
        dof_counts[LocalAdjointField.INNER_GRAD_DOF] *= grad_dim
        dof_counts[LocalAdjointField.OUTER_GRAD_DOF] *= grad_dim

        dof_offsets = LocalAdjointField.DofOffsets(0)
        for k in range(1, LocalAdjointField.DOF_TYPE_COUNT):
            dof_offsets[k] = dof_offsets[k - 1] + dof_counts[k - 1]

        self.TAYLOR_DOF_COUNT = wp.constant(dof_offsets[k] + dof_counts[k])

        self._TAYLOR_DOF_OFFSETS = dof_offsets
        self._TAYLOR_DOF_COUNTS = dof_counts

        self._dof_suffix = "".join(str(c) for c in dof_counts)
        cache.setup_dynamic_attributes(self)

    @property
    def name(self) -> str:
        return f"{self.global_field.name}_Taylor{self._dof_suffix}"

    def fill_eval_arg(self, arg, device):
        pass

    def _make_element_eval_arg(self):
        @cache.dynamic_struct(suffix=self.name)
        class ElementEvalArg:
            elt_arg: self.space.topology.ElementArg
            eval_arg: self.EvalArg

        return ElementEvalArg

    def _make_split_dof(self):
        TAYLOR_DOF_COUNT = self.TAYLOR_DOF_COUNT

        @cache.dynamic_func(suffix=str(TAYLOR_DOF_COUNT))
        def split_dof(dof_index: DofIndex, dof_begin: int):
            if dof_index == NULL_DOF_INDEX:
                # Samples without a test or trial degree of freedom evaluate to zero
                return 0, -1
            taylor_dof = get_node_index_in_element(dof_index) - dof_begin
            value_dof = get_node_coord(dof_index)
            return value_dof, taylor_dof

        return split_dof

    def _make_eval_inner(self):
        DOF_BEGIN = wp.constant(self._TAYLOR_DOF_OFFSETS[LocalAdjointField.INNER_DOF])
        zero_element = type_zero_element(self.dtype)

        @cache.dynamic_func(suffix=self.name)
        def eval_test_inner(args: self.ElementEvalArg, s: self.SampleType):
            value_dof, taylor_dof = self._split_dof(self._get_dof(s), DOF_BEGIN)

            local_value_map = self.space.local_value_map_inner(args.elt_arg, s.element_index, s.element_coords)
            dof_value = self.space.value_basis_element(value_dof, local_value_map)
            return wp.where(taylor_dof == 0, dof_value, zero_element())

        return eval_test_inner

    def _make_eval_grad_inner(self):
        if not self.gradient_valid():
            return None

        DOF_BEGIN = wp.constant(self._TAYLOR_DOF_OFFSETS[LocalAdjointField.INNER_GRAD_DOF])
        DOF_COUNT = wp.constant(self._TAYLOR_DOF_COUNTS[LocalAdjointField.INNER_GRAD_DOF])
        zero_element = type_zero_element(self.gradient_dtype)

        @cache.dynamic_func(suffix=self.name)
        def eval_nabla_test_inner(args: self.ElementEvalArg, s: self.SampleType):
            value_dof, taylor_dof = self._split_dof(self._get_dof(s), DOF_BEGIN)

            if taylor_dof < 0 or taylor_dof >= DOF_COUNT:
                return zero_element()

            grad_transform = self.space.element_inner_reference_gradient_transform(args.elt_arg, s)
            local_value_map = self.space.local_value_map_inner(args.elt_arg, s.element_index, s.element_coords)
            dof_value = self.space.value_basis_element(value_dof, local_value_map)
            return generalized_outer(dof_value, grad_transform[taylor_dof])

        return eval_nabla_test_inner

    def _make_eval_div_inner(self):
        if not self.divergence_valid():
            return None

        DOF_BEGIN = wp.constant(self._TAYLOR_DOF_OFFSETS[LocalAdjointField.INNER_GRAD_DOF])
        DOF_COUNT = wp.constant(self._TAYLOR_DOF_COUNTS[LocalAdjointField.INNER_GRAD_DOF])
        zero_element = type_zero_element(self.divergence_dtype)

        @cache.dynamic_func(suffix=self.name)
        def eval_div_test_inner(args: self.ElementEvalArg, s: self.SampleType):
            value_dof, taylor_dof = self._split_dof(self._get_dof(s), DOF_BEGIN)

            if taylor_dof < 0 or taylor_dof >= DOF_COUNT:
                return zero_element()

            grad_transform = self.space.element_inner_reference_gradient_transform(args.elt_arg, s)
            local_value_map = self.space.local_value_map_inner(args.elt_arg, s.element_index, s.element_coords)
            dof_value = self.space.value_basis_element(value_dof, local_value_map)
            return generalized_inner(dof_value, grad_transform[taylor_dof])

        return eval_div_test_inner

    def _make_eval_outer(self):
        if not self._is_discontinuous:
            return self.eval_inner

        DOF_BEGIN = wp.constant(self._TAYLOR_DOF_OFFSETS[LocalAdjointField.OUTER_DOF])
        zero_element = type_zero_element(self.dtype)

        @cache.dynamic_func(suffix=self.name)
        def eval_test_outer(args: self.ElementEvalArg, s: self.SampleType):
            value_dof, taylor_dof = self._split_dof(self._get_dof(s), DOF_BEGIN)

            local_value_map = self.space.local_value_map_outer(args.elt_arg, s.element_index, s.element_coords)
            dof_value = self.space.value_basis_element(value_dof, local_value_map)
            return wp.where(taylor_dof == 0, dof_value, zero_element())

        return eval_test_outer

    def _make_eval_grad_outer(self):
        if not self.gradient_valid():
            return None

        DOF_BEGIN = wp.constant(self._TAYLOR_DOF_OFFSETS[LocalAdjointField.OUTER_GRAD_DOF])
        DOF_COUNT = wp.constant(self._TAYLOR_DOF_COUNTS[LocalAdjointField.OUTER_GRAD_DOF])
        zero_element = type_zero_element(self.gradient_dtype)

        @cache.dynamic_func(suffix=self.name)
        def eval_nabla_test_outer(args: self.ElementEvalArg, s: self.SampleType):
            value_dof, taylor_dof = self._split_dof(self._get_dof(s), DOF_BEGIN)

            if taylor_dof < 0 or taylor_dof >= DOF_COUNT:
                return zero_element()

            grad_transform = self.space.element_outer_reference_gradient_transform(args.elt_arg, s)
            local_value_map = self.space.local_value_map_outer(args.elt_arg, s.element_index, s.element_coords)
            dof_value = self.space.value_basis_element(value_dof, local_value_map)
            return generalized_outer(dof_value, grad_transform[taylor_dof])

        return eval_nabla_test_outer

    def _make_eval_div_outer(self):
        if not self.divergence_valid():
            return None

        DOF_BEGIN = wp.constant(self._TAYLOR_DOF_OFFSETS[LocalAdjointField.OUTER_GRAD_DOF])
        DOF_COUNT = wp.constant(self._TAYLOR_DOF_COUNTS[LocalAdjointField.OUTER_GRAD_DOF])
        zero_element = type_zero_element(self.divergence_dtype)

        @cache.dynamic_func(suffix=self.name)
        def eval_div_test_outer(args: self.ElementEvalArg, s: self.SampleType):
            value_dof, taylor_dof = self._split_dof(self._get_dof(s), DOF_BEGIN)

            if taylor_dof < 0 or taylor_dof >= DOF_COUNT:
                return zero_element()

            grad_transform = self.space.element_outer_reference_gradient_transform(args.elt_arg, s)
            local_value_map = self.space.local_value_map_outer(args.elt_arg, s.element_index, s.element_coords)
            dof_value = self.space.value_basis_element(value_dof, local_value_map)
            return generalized_inner(dof_value, grad_transform[taylor_dof])

        return eval_div_test_outer


class LocalTestField(LocalAdjointField):
    """Local view of a :class:`TestField` for dispatched assembly.

    Args:
        test_field: Global test field to localize.
    """

    space_restriction: SpaceRestriction
    """Space restriction associated with the localized test field."""

    def __init__(self, test_field: TestField):
        super().__init__(test_field)
        self.space_restriction = test_field.space_restriction

    @wp.func
    def _get_dof(s: Any):
        return s.test_dof


class LocalTrialField(LocalAdjointField):
    def __init__(self, trial_field: TrialField):
        super().__init__(trial_field)

    @wp.func
    def _get_dof(s: Any):
        return s.trial_dof


def make_linear_element_dispatch_kernel(
    test: LocalTestField,
    quadrature: Quadrature,
    accumulate_dtype: type,
    use_test_table: bool,
    tile_size: int = 1,
    kernel_options: dict[str, Any] | None = None,
):
    """Kernel summing, for each (element, test node) pair, the node's basis weights times the per-point values over
    the element's quadrature points.

    Launched with shape ``(element count, max nodes per element, tile_size)``. Consecutive threads handle the nodes
    of the same element, so they read the same per-point values. With ``tile_size > 1``, the lanes of each tile split
    the element's quadrature points and their sums are added together at the end, which keeps the device busy when
    there are few elements with many quadrature points each.

    Per-point values are read as one ``(TAYLOR_DOF_COUNT, value_dof_count)`` matrix per evaluation point. Each pair's
    sum is stored at the pair's offset in the restriction's node-to-element lists (see
    :func:`borrow_dispatch_element_offsets`), to be added up per node by
    :func:`make_linear_node_sum_dispatch_kernel` in a fixed order, so results are deterministic.
    """
    domain = test.domain
    scalar_type = domain.geometry.scalar_type

    TEST_NODE_DOF_COUNT = test.node_dof_count
    TEST_NODE_DOF_DIM = test.value_dof_count // test.node_dof_count
    TEST_TAYLOR_DOF_COUNT = test.TAYLOR_DOF_COUNT

    test_dof_vec = cache.cached_vec_type(length=TEST_TAYLOR_DOF_COUNT, dtype=scalar_type)
    qp_values_t = cache.cached_mat_type(shape=(TEST_TAYLOR_DOF_COUNT, test.value_dof_count), dtype=scalar_type)
    node_sum_t = cache.cached_vec_type(length=TEST_NODE_DOF_COUNT, dtype=accumulate_dtype)

    test_weights = make_dispatch_weights_func(test)

    @cache.dynamic_kernel(
        suffix=(test.name, quadrature.name, cache.pod_type_key(accumulate_dtype), use_test_table, tile_size),
        kernel_options=kernel_options,
    )
    def dispatch_linear_element_kernel_fn(
        qp_arg: quadrature.Arg,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        test_basis_arg: test.space.basis.BasisArg,
        test_topo_arg: test.space.topology.TopologyArg,
        element_offsets: wp.array2d[int],
        test_table: wp.array2d[test_dof_vec],
        qp_values: wp.array[qp_values_t],
        node_sums: wp.array[node_sum_t],
    ):
        domain_element_index, node_in_element, lane = wp.tid()

        # Same for all lanes of a tile
        node_element_offset = element_offsets[domain_element_index, node_in_element]
        if node_element_offset < 0:
            return

        element_index = domain.element_index(domain_index_arg, domain_element_index)

        acc = node_sum_t()
        qp_point_count = quadrature.point_count(domain_arg, qp_arg, domain_element_index, element_index)
        for k in range(lane, qp_point_count, wp.static(tile_size)):
            qp_eval_index = quadrature.point_evaluation_index(
                domain_arg, qp_arg, domain_element_index, element_index, k
            )
            v = qp_values[qp_eval_index]

            if wp.static(use_test_table):
                # Element-independent weights of scalar shape functions, so a single value dof
                w = test_table[k, node_in_element]
            else:
                coords = quadrature.point_coords(domain_arg, qp_arg, domain_element_index, element_index, k)
                qp_index = quadrature.point_index(domain_arg, qp_arg, domain_element_index, element_index, k)
                w = test_weights(
                    domain_arg, test_topo_arg, test_basis_arg, element_index, coords, node_in_element, qp_index
                )

            for val_dof in range(TEST_NODE_DOF_DIM):
                for node_dof in range(TEST_NODE_DOF_COUNT):
                    test_dof = node_dof * TEST_NODE_DOF_DIM + val_dof
                    s = scalar_type(0.0)
                    for a in range(TEST_TAYLOR_DOF_COUNT):
                        if wp.static(use_test_table):
                            s += w[a] * v[a, test_dof]
                        else:
                            s += w[val_dof, a] * v[a, test_dof]
                    acc[node_dof] += accumulate_dtype(s)

        if wp.static(tile_size == 1):
            node_sums[node_element_offset] = acc
        else:
            tile_acc = wp.tile_sum(wp.tile(acc, preserve_type=True))[0]
            if lane == 0:
                node_sums[node_element_offset] = tile_acc

    return dispatch_linear_element_kernel_fn


def make_linear_node_sum_dispatch_kernel(
    test: LocalTestField,
    accumulate_dtype: type,
    kernel_options: dict[str, Any] | None = None,
):
    """Kernel adding to each test node the sums of all its elements, in the restriction's order.

    One thread per node of the test space restriction; reads the per (element, node) sums written by
    :func:`make_linear_element_dispatch_kernel` and adds their total to the node's row of ``result``.
    """
    space_restriction = test.space_restriction
    TEST_NODE_DOF_COUNT = test.node_dof_count
    node_sum_t = cache.cached_vec_type(length=TEST_NODE_DOF_COUNT, dtype=accumulate_dtype)

    @cache.dynamic_kernel(suffix=(test.name, cache.pod_type_key(accumulate_dtype)), kernel_options=kernel_options)
    def dispatch_linear_node_sum_kernel_fn(
        test_arg: space_restriction.NodeArg,
        node_sums: wp.array[node_sum_t],
        result: wp.array2d(dtype=Any),
    ):
        local_node_index = wp.tid()

        node_index = space_restriction.node_partition_index(test_arg, local_node_index)
        if node_index == NULL_NODE_INDEX:
            return

        element_beg, element_end = space_restriction.node_element_range(test_arg, node_index)

        acc = node_sum_t()
        for element_offset in range(element_beg, element_end):
            acc += node_sums[element_offset]

        for node_dof in range(TEST_NODE_DOF_COUNT):
            result[node_index, node_dof] += result.dtype(acc[node_dof])

    return dispatch_linear_node_sum_kernel_fn


def launch_linear_element_dispatch(
    element_kernel: wp.Kernel,
    node_sum_kernel: wp.Kernel,
    tile_size: int,
    test: LocalTestField,
    qp_arg,
    domain_arg,
    domain_index_arg,
    test_arg,
    test_basis_arg,
    test_topo_arg,
    element_offsets: wp.array,
    test_table: wp.array | None,
    qp_values: wp.array,
    node_sums: wp.array,
    result: wp.array,
    device,
):
    """Add to ``result`` the sums over quadrature points of the test basis weights times ``qp_values``.

    ``element_kernel`` and ``node_sum_kernel`` come from :func:`make_linear_element_dispatch_kernel` and
    :func:`make_linear_node_sum_dispatch_kernel`, ``element_offsets`` comes from
    :func:`borrow_dispatch_element_offsets`, and ``node_sums`` has one entry per node-element pair of the test space
    restriction.
    """
    wp.launch(
        kernel=element_kernel,
        dim=(*element_offsets.shape, tile_size),
        block_dim=tile_size if tile_size > 1 else None,
        inputs=[
            qp_arg,
            domain_arg,
            domain_index_arg,
            test_basis_arg,
            test_topo_arg,
            element_offsets,
            test_table,
            qp_values,
            node_sums,
        ],
        device=device,
    )
    wp.launch(
        kernel=node_sum_kernel,
        dim=test.space_restriction.node_count(),
        inputs=[test_arg, node_sums, result],
        device=device,
    )


def supports_dispatch_basis_table(field: LocalAdjointField, quadrature: Quadrature) -> bool:
    """Whether the Taylor weights of ``field`` at quadrature points can be tabulated once for all elements."""
    return (
        field.TAYLOR_DOF_COUNT > 0
        and field.space.basis.element_independent_weights
        and quadrature.element_independent_points
        and quadrature.max_points_per_element() is not None
    )


def make_dispatch_basis_table_kernel(
    field: LocalAdjointField,
    quadrature: Quadrature,
    kernel_options: dict[str, Any] | None = None,
    qp_major: bool = False,
):
    """Kernel tabulating the Taylor weights of ``field`` for each (node in element, quadrature point) pair.

    Only valid when :func:`supports_dispatch_basis_table` holds: weights are then evaluated on the first
    element of the domain and shared by all elements. The value degree of freedom is not part of the table,
    since scalar shape functions give the same weights for all of them.
    """
    domain = field.domain

    local_scalar_type = domain.geometry.scalar_type
    dof_vec = cache.cached_vec_type(length=field.TAYLOR_DOF_COUNT, dtype=local_scalar_type)

    basis = field.space.basis
    topology = field.space.topology
    weights = make_dispatch_weights_func(field)

    @cache.dynamic_kernel((field.name, quadrature.name, qp_major), kernel_options=kernel_options)
    def dispatch_basis_table_kernel_fn(
        qp_arg: quadrature.Arg,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        basis_arg: basis.BasisArg,
        topo_arg: topology.TopologyArg,
        table: wp.array2d[dof_vec],
    ):
        node, k = wp.tid()

        element_index = domain.element_index(domain_index_arg, 0)
        qp_index = quadrature.point_index(domain_arg, qp_arg, 0, element_index, k)
        coords = quadrature.point_coords(domain_arg, qp_arg, 0, element_index, k)

        # weights of the first value dof
        w = weights(domain_arg, topo_arg, basis_arg, element_index, coords, node, qp_index)[0]

        if wp.static(qp_major):
            table[k, node] = w
        else:
            table[node, k] = w

    return dispatch_basis_table_kernel_fn


def borrow_dispatch_basis_table(
    field: LocalAdjointField,
    quadrature: Quadrature,
    qp_arg,
    domain_arg,
    domain_index_arg,
    temporary_store: cache.TemporaryStore | None,
    device,
    kernel_options: dict[str, Any] | None = None,
    qp_major: bool = True,
) -> wp.array:
    """Borrow a table of the Taylor weights of ``field`` and fill it with :func:`make_dispatch_basis_table_kernel`.

    The table has one entry per (quadrature point, node in element) pair if ``qp_major``, per (node in element,
    quadrature point) pair otherwise. Only valid when :func:`supports_dispatch_basis_table` holds.
    """
    node_count = field.space.topology.MAX_NODES_PER_ELEMENT
    qp_count = quadrature.max_points_per_element()
    table = cache.borrow_temporary(
        temporary_store,
        shape=(qp_count, node_count) if qp_major else (node_count, qp_count),
        dtype=cache.cached_vec_type(length=field.TAYLOR_DOF_COUNT, dtype=field.domain.geometry.scalar_type),
        device=device,
    )

    if field.domain.element_count() > 0:
        wp.launch(
            kernel=make_dispatch_basis_table_kernel(field, quadrature, kernel_options, qp_major=qp_major),
            dim=(node_count, qp_count),
            inputs=[
                qp_arg,
                domain_arg,
                domain_index_arg,
                field.space.basis.basis_arg_value(device),
                field.space.topology.topo_arg_value(device),
                table,
            ],
            device=device,
        )
    return table


def evaluate_bilinear_dispatch_integrand(
    kernel: wp.Kernel,
    field_arg_values,
    value_struct_values,
    quadrature: Quadrature,
    test: LocalTestField,
    trial: LocalTrialField,
    temporary_store: cache.TemporaryStore | None,
    device,
    batched: bool = False,
    domain_arg=None,
    domain_index_arg=None,
) -> wp.array:
    """First stage of dispatched bilinear assembly: integrand values at each quadrature point.

    Borrows a ``(test value dof, trial value dof, evaluation point, test Taylor dof * trial Taylor dof)`` array and
    fills it with ``kernel``, the integrand kernel generated for local test and trial fields, evaluated for unit
    Taylor degrees of freedom.

    Args:
        batched: Whether ``kernel`` evaluates all local directions of a quadrature point in one thread.
        domain_arg: Domain element argument to pass instead of the test domain's own, for instance with array
            gradients stripped.
        domain_index_arg: Domain element index argument, as for ``domain_arg``.
    """
    domain = test.domain
    if domain_arg is None:
        domain_arg = domain.element_arg_value(device)
    if domain_index_arg is None:
        domain_index_arg = domain.element_index_arg_value(device)
    qp_eval_count = quadrature.evaluation_point_count()
    local_result = cache.borrow_temporary(
        temporary_store,
        shape=(
            test.value_dof_count,
            trial.value_dof_count,
            qp_eval_count,
            test.TAYLOR_DOF_COUNT * trial.TAYLOR_DOF_COUNT,
        ),
        dtype=domain.geometry.scalar_type,
        device=device,
    )
    wp.launch(
        kernel=kernel,
        dim=qp_eval_count
        if batched
        else (qp_eval_count, test.value_dof_count, trial.value_dof_count, trial.TAYLOR_DOF_COUNT),
        inputs=[
            quadrature.arg_value(device),
            quadrature.element_index_arg_value(device),
            domain_arg,
            domain_index_arg,
            field_arg_values,
            value_struct_values,
            local_result,
        ],
        device=device,
    )
    return local_result


def make_bilinear_dispatch_kernel(
    test: LocalTestField,
    trial: LocalTrialField,
    quadrature: Quadrature,
    accumulate_dtype: type,
    tile_size: int = 1,
    kernel_options: dict[str, Any] | None = None,
    fused_mapped_atomic: bool = False,
):
    global_test: TestField = test.global_field
    space_restriction = global_test.space_restriction
    domain = global_test.domain

    TEST_NODE_DOF_DIM = test.value_dof_count // test.node_dof_count
    TRIAL_NODE_DOF_DIM = trial.value_dof_count // trial.node_dof_count
    TEST_TRIAL_NODE_DOF_DIM = TEST_NODE_DOF_DIM * TRIAL_NODE_DOF_DIM

    TEST_NODE_DOF_COUNT = test.node_dof_count
    TRIAL_NODE_DOF_COUNT = trial.node_dof_count
    TEST_TAYLOR_DOF_COUNT = test.TAYLOR_DOF_COUNT
    TRIAL_TAYLOR_DOF_COUNT = trial.TAYLOR_DOF_COUNT

    local_scalar_type = domain.geometry.scalar_type

    val_t = cache.cached_mat_type(shape=(test.node_dof_count, trial.node_dof_count), dtype=accumulate_dtype)

    test_weights = make_dispatch_weights_func(test)
    trial_weights = make_dispatch_weights_func(trial)
    store_triplet_value = make_store_triplet_value_func(fused_mapped_atomic)

    @cache.dynamic_kernel(
        (
            trial.name,
            test.name,
            quadrature.name,
            cache.pod_type_key(accumulate_dtype),
            tile_size,
            fused_mapped_atomic,
        ),
        kernel_options=kernel_options,
    )
    def dispatch_bilinear_kernel_fn(
        qp_arg: quadrature.Arg,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        test_arg: test.space_restriction.NodeArg,
        test_basis_arg: test.space.basis.BasisArg,
        test_topo_arg: test.space.topology.TopologyArg,
        trial_partition_arg: trial.space_partition.PartitionArg,
        trial_basis_arg: trial.space.basis.BasisArg,
        trial_topo_arg: trial.space.topology.TopologyArg,
        max_nodes_per_element: int,
        local_result: wp.array4d(dtype=local_scalar_type),
        triplet_rows: wp.array(dtype=int),
        triplet_cols: wp.array(dtype=int),
        triplet_blocks: wp.array(dtype=int),
        triplet_values: wp.array3d(dtype=Any),
    ):
        test_node_offset, trial_node, lane = wp.tid()

        test_node_index = space_restriction.node_partition_index_from_element_offset(test_arg, test_node_offset)

        test_element_index = space_restriction.node_element_index(test_arg, test_node_offset)
        if test_element_index.domain_element_index == NULL_ELEMENT_INDEX:
            element_index = NULL_ELEMENT_INDEX
        else:
            element_index = domain.element_index(domain_index_arg, test_element_index.domain_element_index)

        if element_index == NULL_ELEMENT_INDEX:
            element_trial_node_count = 0
        else:
            element_trial_node_count = trial.space.topology.element_node_count(
                domain_arg, trial_topo_arg, element_index
            )

        if trial_node >= element_trial_node_count:
            block_offset = test_node_offset * max_nodes_per_element + trial_node
            store_triplet_indices(triplet_rows, triplet_cols, block_offset, NULL_NODE_INDEX, NULL_NODE_INDEX)
            return

        qp_point_count = quadrature.point_count(
            domain_arg, qp_arg, test_element_index.domain_element_index, element_index
        )
        qp_dof_count = qp_point_count * TEST_TRIAL_NODE_DOF_DIM

        test_node = test_element_index.node_index_in_element

        val_sum = val_t()

        for dof in range(lane, qp_dof_count, wp.static(tile_size)):
            k = dof // TEST_TRIAL_NODE_DOF_DIM
            test_trial_val_dof = dof - k * TEST_TRIAL_NODE_DOF_DIM
            test_val_dof = test_trial_val_dof // TRIAL_NODE_DOF_DIM
            trial_val_dof = test_trial_val_dof - test_val_dof * TRIAL_NODE_DOF_DIM

            qp_index = quadrature.point_index(
                domain_arg, qp_arg, test_element_index.domain_element_index, element_index, k
            )
            qp_eval_index = quadrature.point_evaluation_index(
                domain_arg, qp_arg, test_element_index.domain_element_index, element_index, k
            )
            coords = quadrature.point_coords(
                domain_arg, qp_arg, test_element_index.domain_element_index, element_index, k
            )

            # test and trial shape functions, for this pair of value dofs
            w_test = test_weights(
                domain_arg, test_topo_arg, test_basis_arg, element_index, coords, test_node, qp_index
            )[test_val_dof]
            w_trial = trial_weights(
                domain_arg, trial_topo_arg, trial_basis_arg, element_index, coords, trial_node, qp_index
            )[trial_val_dof]

            # triple product test @ qp @ trial
            for test_node_dof in range(TEST_NODE_DOF_COUNT):
                test_dof = test_node_dof * TEST_NODE_DOF_DIM + test_val_dof
                for trial_node_dof in range(TRIAL_NODE_DOF_COUNT):
                    dof_res = local_scalar_type(0.0)
                    trial_dof = trial_node_dof * TRIAL_NODE_DOF_DIM + trial_val_dof

                    for test_taylor_dof in range(TEST_TAYLOR_DOF_COUNT):
                        test_res = local_scalar_type(0.0)
                        for trial_taylor_dof in range(TRIAL_TAYLOR_DOF_COUNT):
                            taylor_dof = test_taylor_dof * TRIAL_TAYLOR_DOF_COUNT + trial_taylor_dof
                            test_res += (
                                local_result[test_dof, trial_dof, qp_eval_index, taylor_dof] * w_trial[trial_taylor_dof]
                            )
                        dof_res += w_test[test_taylor_dof] * test_res

                    val_sum[test_node_dof, trial_node_dof] += accumulate_dtype(dof_res)

        # write block value
        block_offset = test_node_offset * max_nodes_per_element + trial_node
        if wp.static(tile_size) > 1:
            val_sum = wp.tile_sum(wp.tile(val_sum, preserve_type=True))[0]

            for dof in range(lane, wp.static(TEST_NODE_DOF_COUNT * TRIAL_NODE_DOF_COUNT), wp.static(tile_size)):
                test_node_dof = dof // TRIAL_NODE_DOF_COUNT
                trial_node_dof = dof - TRIAL_NODE_DOF_COUNT * test_node_dof

                store_triplet_value(
                    triplet_blocks,
                    triplet_values,
                    block_offset,
                    test_node_dof,
                    trial_node_dof,
                    triplet_values.dtype(val_sum[test_node_dof, trial_node_dof]),
                )
        else:
            for test_node_dof in range(TEST_NODE_DOF_COUNT):
                for trial_node_dof in range(TRIAL_NODE_DOF_COUNT):
                    store_triplet_value(
                        triplet_blocks,
                        triplet_values,
                        block_offset,
                        test_node_dof,
                        trial_node_dof,
                        triplet_values.dtype(val_sum[test_node_dof, trial_node_dof]),
                    )

        # Set row and column indices
        if lane == 0:
            # Trial nodes past the element's node count returned early
            trial_node_index = trial.space_partition.partition_node_index(
                trial_partition_arg,
                trial.space.topology.element_node_index(domain_arg, trial_topo_arg, element_index, trial_node),
            )
            store_triplet_indices(triplet_rows, triplet_cols, block_offset, test_node_index, trial_node_index)

    return dispatch_bilinear_kernel_fn


class ElementDispatchPlan(NamedTuple):
    """Launch and chunking parameters of :func:`make_bilinear_element_dispatch_kernel`."""

    block_dim: int
    """Number of threads per element block."""
    test_chunk: int
    """Number of test nodes handled by each thread at once."""
    trial_chunk: int
    """Number of trial nodes handled by each thread at once."""
    qp_chunk: int
    """Number of quadrature points staged in shared memory at once."""
    use_test_table: bool
    """Whether test weights are read from a precomputed table instead of evaluated in the kernel."""
    use_trial_table: bool
    """Whether trial weights are read from a precomputed table instead of evaluated in the kernel."""
    evaluation_points_per_element: int | None
    """Stride between contiguous ranges of evaluation indices, when laid out regularly."""
    shared_bytes: int
    """Estimated shared memory per block, in bytes."""


_ELEMENT_DISPATCH_MAX_BLOCK_DIM = 256


def _round_up(x: int, multiple: int) -> int:
    return ((x + multiple - 1) // multiple) * multiple


def plan_element_dispatch(
    test: LocalTestField,
    trial: LocalTrialField,
    quadrature: Quadrature,
    use_test_table: bool,
    use_trial_table: bool,
    shared_budget: int,
    max_accumulators: int = 32,
    min_work_items: int = 32,
) -> ElementDispatchPlan | None:
    """Choose block size, node chunks and quadrature point chunk for the element dispatch kernel.

    Each thread of an element block handles one (chunk of trial nodes, chunk of test nodes) work item, so that
    values loaded once are reused for several node pairs. Node chunks grow, alternating test and trial, as long
    as the per-thread accumulators fit in ``max_accumulators`` and each element keeps ``min_work_items`` work items.
    Quadrature points are staged in shared memory by chunks small enough to fit ``shared_budget``.

    Args:
        test: Local test field.
        trial: Local trial field.
        quadrature: Quadrature formula.
        use_test_table: Whether test weights come from a precomputed table (otherwise staged in shared memory).
        use_trial_table: Whether trial weights come from a precomputed table (otherwise staged in shared memory).
        shared_budget: Maximum shared memory per block, in bytes.
        max_accumulators: Maximum number of scalar accumulators per thread.
        min_work_items: Minimum number of work items per element when choosing node chunks.

    Returns:
        The plan, or ``None`` if even a single quadrature point does not fit in ``shared_budget``.
    """

    evaluation_points_per_element = quadrature.evaluation_points_per_element()
    regular_evaluation = evaluation_points_per_element is not None
    qp_bound = evaluation_points_per_element if regular_evaluation else quadrature.evaluation_point_count()
    if not qp_bound:
        return None

    test_nodes = test.space.topology.MAX_NODES_PER_ELEMENT
    trial_nodes = trial.space.topology.MAX_NODES_PER_ELEMENT
    node_dof_pairs = test.node_dof_count * trial.node_dof_count

    def work_item_count(tc: int, rc: int) -> int:
        return ((test_nodes + tc - 1) // tc) * ((trial_nodes + rc - 1) // rc)

    test_chunk, trial_chunk = 1, 1
    grow_test_chunk, grow_trial_chunk = True, True
    while grow_test_chunk or grow_trial_chunk:
        # grow the smaller chunk first, test chunk on ties
        grow_test = grow_test_chunk and (test_chunk <= trial_chunk or not grow_trial_chunk)
        tc, rc = (2 * test_chunk, trial_chunk) if grow_test else (test_chunk, 2 * trial_chunk)
        if (
            tc <= test_nodes
            and rc <= trial_nodes
            and tc * rc * node_dof_pairs <= max_accumulators
            and work_item_count(tc, rc) >= min_work_items
        ):
            test_chunk, trial_chunk = tc, rc
        elif grow_test:
            grow_test_chunk = False
        else:
            grow_trial_chunk = False

    work_items = work_item_count(test_chunk, trial_chunk)
    block_dim = min(_ELEMENT_DISPATCH_MAX_BLOCK_DIM, _round_up(work_items, 32))

    scalar_size = wp.types.type_size_in_bytes(test.domain.geometry.scalar_type)
    test_dim = test.value_dof_count // test.node_dof_count
    trial_dim = trial.value_dof_count // trial.node_dof_count
    align = 16  # alignment of shared memory tiles

    def staged_bytes(qp_chunk: int) -> int:
        size = _round_up(
            test.value_dof_count
            * trial.value_dof_count
            * qp_chunk
            * test.TAYLOR_DOF_COUNT
            * trial.TAYLOR_DOF_COUNT
            * scalar_size,
            align,
        )
        if not use_test_table:
            entries = _round_up(qp_chunk * test_nodes, block_dim)
            size += _round_up(entries * test_dim * test.TAYLOR_DOF_COUNT * scalar_size, align)
        if not use_trial_table:
            entries = _round_up(qp_chunk * trial_nodes, block_dim)
            size += _round_up(entries * trial_dim * trial.TAYLOR_DOF_COUNT * scalar_size, align)
        if not regular_evaluation:
            size += _round_up(_round_up(qp_chunk, block_dim) * 4, align)
        # barrier tile, and per-thread allocator state kept in static shared memory
        return size + align + 4 * block_dim

    qp_chunk = qp_bound
    shared_bytes = staged_bytes(qp_chunk)
    if shared_bytes > shared_budget:
        # Staging size grows monotonically. Search for the largest chunk that fits.
        qp_chunk = bisect_right(range(1, qp_bound + 1), shared_budget, key=staged_bytes)
        if qp_chunk == 0:
            return None
        if regular_evaluation:
            # Balance the chunks when the quadrature provides a per-element bound.
            qp_chunk_count = (qp_bound + qp_chunk - 1) // qp_chunk
            qp_chunk = (qp_bound + qp_chunk_count - 1) // qp_chunk_count
        shared_bytes = staged_bytes(qp_chunk)

    return ElementDispatchPlan(
        block_dim=block_dim,
        test_chunk=test_chunk,
        trial_chunk=trial_chunk,
        qp_chunk=qp_chunk,
        use_test_table=use_test_table,
        use_trial_table=use_trial_table,
        evaluation_points_per_element=evaluation_points_per_element,
        shared_bytes=shared_bytes,
    )


def make_dispatch_weights_func(field: LocalAdjointField):
    """Function evaluating the Taylor weights of a node of ``field`` at a point of an element.

    Returns a matrix with one row per value degree of freedom of a node dof (several for vector-valued
    shape functions) and one column per Taylor dof.
    """
    INNER_COUNT = field._TAYLOR_DOF_COUNTS[LocalAdjointField.INNER_DOF]
    OUTER_COUNT = field._TAYLOR_DOF_COUNTS[LocalAdjointField.OUTER_DOF]
    INNER_GRAD_COUNT = field._TAYLOR_DOF_COUNTS[LocalAdjointField.INNER_GRAD_DOF]
    OUTER_GRAD_COUNT = field._TAYLOR_DOF_COUNTS[LocalAdjointField.OUTER_GRAD_DOF]

    INNER_BEGIN = field._TAYLOR_DOF_OFFSETS[LocalAdjointField.INNER_DOF]
    OUTER_BEGIN = field._TAYLOR_DOF_OFFSETS[LocalAdjointField.OUTER_DOF]
    INNER_GRAD_BEGIN = field._TAYLOR_DOF_OFFSETS[LocalAdjointField.INNER_GRAD_DOF]
    OUTER_GRAD_BEGIN = field._TAYLOR_DOF_OFFSETS[LocalAdjointField.OUTER_GRAD_DOF]

    NODE_DOF_DIM = field.value_dof_count // field.node_dof_count
    weights_t = cache.cached_mat_type(
        shape=(NODE_DOF_DIM, field.TAYLOR_DOF_COUNT), dtype=field.domain.geometry.scalar_type
    )

    basis = field.space.basis

    @cache.dynamic_func(suffix=(field.name, "dispatch_weights"))
    def dispatch_weights(
        domain_arg: field.domain.ElementArg,
        topo_arg: field.space.topology.TopologyArg,
        basis_arg: basis.BasisArg,
        element_index: ElementIndex,
        coords: Any,
        node: int,
        qp_index: int,
    ):
        w = weights_t()

        if wp.static(0 != INNER_COUNT):
            w_inner = basis.element_inner_weight(domain_arg, topo_arg, basis_arg, element_index, coords, node, qp_index)
            for val_dof in range(NODE_DOF_DIM):
                w[val_dof, INNER_BEGIN] = basis_coefficient(w_inner, val_dof)

        if wp.static(0 != OUTER_COUNT):
            w_outer = basis.element_outer_weight(domain_arg, topo_arg, basis_arg, element_index, coords, node, qp_index)
            for val_dof in range(NODE_DOF_DIM):
                w[val_dof, OUTER_BEGIN] = basis_coefficient(w_outer, val_dof)

        if wp.static(0 != INNER_GRAD_COUNT):
            w_grad_inner = basis.element_inner_weight_gradient(
                domain_arg, topo_arg, basis_arg, element_index, coords, node, qp_index
            )
            for val_dof in range(NODE_DOF_DIM):
                for grad_dof in range(INNER_GRAD_COUNT):
                    w[val_dof, INNER_GRAD_BEGIN + grad_dof] = basis_coefficient(w_grad_inner, val_dof, grad_dof)

        if wp.static(0 != OUTER_GRAD_COUNT):
            w_grad_outer = basis.element_outer_weight_gradient(
                domain_arg, topo_arg, basis_arg, element_index, coords, node, qp_index
            )
            for val_dof in range(NODE_DOF_DIM):
                for grad_dof in range(OUTER_GRAD_COUNT):
                    w[val_dof, OUTER_GRAD_BEGIN + grad_dof] = basis_coefficient(w_grad_outer, val_dof, grad_dof)

        return w

    return dispatch_weights


@wp.func
def store_triplet_indices(
    triplet_rows: wp.array[int],
    triplet_cols: wp.array[int],
    block_offset: int,
    row: int,
    col: int,
):
    """Store the row and column indices of a dispatched block, for the index arrays that are being filled."""
    if triplet_rows:
        triplet_rows[block_offset] = row
    if triplet_cols:
        triplet_cols[block_offset] = col


def make_store_triplet_value_func(fused_mapped_atomic: bool):
    """Function storing one entry of a dispatched block.

    With ``fused_mapped_atomic``, the entry is added to the matrix block that ``triplet_blocks`` maps it to, if any;
    otherwise it is written to the triplet values at ``block_offset``.
    """

    @cache.dynamic_func(suffix=("store_triplet_value", fused_mapped_atomic))
    def store_triplet_value(
        triplet_blocks: wp.array[int],
        triplet_values: wp.array3d[Any],
        block_offset: int,
        row_dof: int,
        col_dof: int,
        value: Any,
    ):
        if wp.static(fused_mapped_atomic):
            block_index = triplet_blocks[block_offset]
            if block_index >= 0:
                wp.atomic_add(triplet_values, block_index, row_dof, col_dof, value)
        else:
            triplet_values[block_offset, row_dof, col_dof] = value

    return store_triplet_value


def make_dispatch_element_offsets_kernel(
    test: LocalTestField,
    kernel_options: dict[str, Any] | None = None,
):
    """Kernel building the (element, test node in element) -> node-element offset map used by the element kernel.

    Offsets whose element is null get null row and column indices for all trial nodes, as in the pair kernel.
    """
    space_restriction = test.global_field.space_restriction

    @cache.dynamic_kernel(suffix=(test.name, "element_offsets"), kernel_options=kernel_options)
    def dispatch_element_offsets_kernel_fn(
        test_arg: test.space_restriction.NodeArg,
        max_trial_nodes: int,
        element_offsets: wp.array2d[int],
        triplet_rows: wp.array[int],
        triplet_cols: wp.array[int],
    ):
        test_node_offset = wp.tid()
        test_element_index = space_restriction.node_element_index(test_arg, test_node_offset)
        if test_element_index.domain_element_index == NULL_ELEMENT_INDEX:
            for trial_node in range(max_trial_nodes):
                block_offset = test_node_offset * max_trial_nodes + trial_node
                store_triplet_indices(triplet_rows, triplet_cols, block_offset, NULL_NODE_INDEX, NULL_NODE_INDEX)
            return

        element_offsets[test_element_index.domain_element_index, test_element_index.node_index_in_element] = (
            test_node_offset
        )

    return dispatch_element_offsets_kernel_fn


def borrow_dispatch_element_offsets(
    test: LocalTestField,
    test_arg,
    temporary_store: cache.TemporaryStore | None,
    device,
    kernel_options: dict[str, Any] | None = None,
    max_trial_nodes: int = 0,
    triplet_rows: wp.array | None = None,
    triplet_cols: wp.array | None = None,
) -> wp.array:
    """Borrow and fill the (domain element, test node in element) -> node-element offset map.

    The map has one row per domain element and one column per test node in an element, with -1 for absent nodes.
    When ``max_trial_nodes`` is positive, the triplet indices of node-element slots that have no element are also
    set to null.
    """
    element_offsets = cache.borrow_temporary(
        temporary_store,
        shape=(test.domain.element_count(), test.space.topology.MAX_NODES_PER_ELEMENT),
        dtype=int,
        device=device,
    )
    element_offsets.fill_(-1)
    wp.launch(
        kernel=make_dispatch_element_offsets_kernel(test, kernel_options),
        dim=test.space_restriction.total_node_element_count(),
        inputs=[test_arg, max_trial_nodes, element_offsets, triplet_rows, triplet_cols],
        device=device,
    )
    return element_offsets


def make_bilinear_element_dispatch_kernel(
    test: LocalTestField,
    trial: LocalTrialField,
    quadrature: Quadrature,
    accumulate_dtype: type,
    plan: ElementDispatchPlan,
    kernel_options: dict[str, Any] | None = None,
    fused_mapped_atomic: bool = False,
):
    """Bilinear dispatch with one block per element.

    The element's integrand values (``local_result``) are staged in shared memory by chunks of ``plan.qp_chunk``
    quadrature points. Each thread handles one (trial node, chunk of test nodes) work item, looping over work
    items when there are more than ``plan.block_dim``; the integrand-trial product at a quadrature point is
    reused for all test nodes of the chunk.

    Test and trial weights are either read from tables shared by all elements, in quadrature-point-major layout
    (see :func:`make_dispatch_basis_table_kernel`), or evaluated in the kernel: in that case, the block evaluates
    the weights of all nodes at the quadrature points of the current chunk once, and keeps them in shared memory.
    """
    global_test: TestField = test.global_field
    space_restriction = global_test.space_restriction
    domain = global_test.domain

    QP_CHUNK = plan.qp_chunk
    BLOCK_DIM = plan.block_dim
    TEST_CHUNK = plan.test_chunk
    USE_TEST_TABLE = plan.use_test_table
    USE_TRIAL_TABLE = plan.use_trial_table
    EVALUATION_POINTS_PER_ELEMENT = plan.evaluation_points_per_element
    REGULAR_EVALUATION = EVALUATION_POINTS_PER_ELEMENT is not None

    TEST_NODE_COUNT = test.space.topology.MAX_NODES_PER_ELEMENT
    TRIAL_NODE_COUNT = trial.space.topology.MAX_NODES_PER_ELEMENT
    TRIAL_CHUNK = plan.trial_chunk
    TEST_CHUNK_COUNT = (TEST_NODE_COUNT + TEST_CHUNK - 1) // TEST_CHUNK
    TRIAL_CHUNK_COUNT = (TRIAL_NODE_COUNT + TRIAL_CHUNK - 1) // TRIAL_CHUNK
    WORK_ITEM_COUNT = TRIAL_CHUNK_COUNT * TEST_CHUNK_COUNT

    TEST_NODE_DOF_COUNT = test.node_dof_count
    TRIAL_NODE_DOF_COUNT = trial.node_dof_count
    TEST_NODE_DOF_DIM = test.value_dof_count // test.node_dof_count
    TRIAL_NODE_DOF_DIM = trial.value_dof_count // trial.node_dof_count
    TEST_VALUE_DOF_COUNT = test.value_dof_count
    TRIAL_VALUE_DOF_COUNT = trial.value_dof_count
    TEST_TAYLOR_DOF_COUNT = test.TAYLOR_DOF_COUNT
    TRIAL_TAYLOR_DOF_COUNT = trial.TAYLOR_DOF_COUNT
    TAYLOR_PAIR_COUNT = TEST_TAYLOR_DOF_COUNT * TRIAL_TAYLOR_DOF_COUNT
    NODE_DOF_PAIR_COUNT = TEST_NODE_DOF_COUNT * TRIAL_NODE_DOF_COUNT

    if (USE_TEST_TABLE and TEST_NODE_DOF_DIM != 1) or (USE_TRIAL_TABLE and TRIAL_NODE_DOF_DIM != 1):
        raise ValueError("Weight tables require a single value dof per node dof")

    # Staged weights: one entry per (quadrature point in chunk, node), padded to a multiple of the block size
    TEST_STAGED_SIZE = _round_up(QP_CHUNK * TEST_NODE_COUNT, BLOCK_DIM)
    TRIAL_STAGED_SIZE = _round_up(QP_CHUNK * TRIAL_NODE_COUNT, BLOCK_DIM)
    QP_INDEX_SIZE = _round_up(QP_CHUNK, BLOCK_DIM)
    # Unused staging tiles are kept, with a single entry, so that the kernel signature does not change
    TEST_STAGED_TILE_SIZE = 1 if USE_TEST_TABLE else TEST_STAGED_SIZE
    TRIAL_STAGED_TILE_SIZE = 1 if USE_TRIAL_TABLE else TRIAL_STAGED_SIZE
    QP_INDEX_TILE_SIZE = 1 if REGULAR_EVALUATION else QP_INDEX_SIZE

    local_scalar_type = domain.geometry.scalar_type
    test_dof_vec = cache.cached_vec_type(length=TEST_TAYLOR_DOF_COUNT, dtype=local_scalar_type)
    trial_dof_vec = cache.cached_vec_type(length=TRIAL_TAYLOR_DOF_COUNT, dtype=local_scalar_type)
    test_weights_t = cache.cached_mat_type(shape=(TEST_NODE_DOF_DIM, TEST_TAYLOR_DOF_COUNT), dtype=local_scalar_type)
    trial_weights_t = cache.cached_mat_type(shape=(TRIAL_NODE_DOF_DIM, TRIAL_TAYLOR_DOF_COUNT), dtype=local_scalar_type)
    g_t = cache.cached_mat_type(
        shape=(TRIAL_CHUNK * NODE_DOF_PAIR_COUNT * TEST_NODE_DOF_DIM, TEST_TAYLOR_DOF_COUNT), dtype=local_scalar_type
    )
    ACC_LENGTH = TEST_CHUNK * TRIAL_CHUNK * NODE_DOF_PAIR_COUNT
    acc_t = cache.cached_vec_type(length=ACC_LENGTH, dtype=accumulate_dtype)

    store_triplet_value = make_store_triplet_value_func(fused_mapped_atomic)

    @cache.dynamic_func(
        suffix=(
            test.name,
            trial.name,
            TEST_CHUNK,
            TRIAL_CHUNK,
            cache.pod_type_key(accumulate_dtype),
            fused_mapped_atomic,
        )
    )
    def write_element_block(
        domain_arg: domain.ElementArg,
        test_arg: test.space_restriction.NodeArg,
        trial_partition_arg: trial.space_partition.PartitionArg,
        trial_topo_arg: trial.space.topology.TopologyArg,
        element_index: ElementIndex,
        element_trial_node_count: int,
        domain_element_index: ElementIndex,
        element_offsets: wp.array2d[int],
        test_begin: int,
        trial_node: int,
        trial_in_chunk: int,
        acc: acc_t,
        triplet_rows: wp.array[int],
        triplet_cols: wp.array[int],
        triplet_blocks: wp.array[int],
        triplet_values: wp.array3d[Any],
    ):
        # Write the blocks of one trial node and the test nodes of a chunk
        if trial_node < element_trial_node_count:
            trial_node_index = trial.space_partition.partition_node_index(
                trial_partition_arg,
                trial.space.topology.element_node_index(domain_arg, trial_topo_arg, element_index, trial_node),
            )
        else:
            trial_node_index = NULL_NODE_INDEX  # will get ignored when converting to bsr

        for c in range(TEST_CHUNK):
            test_node = test_begin + c
            if test_node < TEST_NODE_COUNT:
                test_node_offset = element_offsets[domain_element_index, test_node]
                if test_node_offset >= 0:
                    block_offset = test_node_offset * TRIAL_NODE_COUNT + trial_node
                    if trial_node_index != NULL_NODE_INDEX:
                        for test_node_dof in range(TEST_NODE_DOF_COUNT):
                            for trial_node_dof in range(TRIAL_NODE_DOF_COUNT):
                                acc_index = (
                                    (c * TRIAL_CHUNK + trial_in_chunk) * TEST_NODE_DOF_COUNT + test_node_dof
                                ) * TRIAL_NODE_DOF_COUNT + trial_node_dof
                                store_triplet_value(
                                    triplet_blocks,
                                    triplet_values,
                                    block_offset,
                                    test_node_dof,
                                    trial_node_dof,
                                    triplet_values.dtype(acc[acc_index]),
                                )

                    test_node_index = NULL_NODE_INDEX
                    if triplet_rows and trial_node_index != NULL_NODE_INDEX:
                        test_node_index = space_restriction.node_partition_index_from_element_offset(
                            test_arg, test_node_offset
                        )
                    store_triplet_indices(triplet_rows, triplet_cols, block_offset, test_node_index, trial_node_index)

    test_weights = make_dispatch_weights_func(test)
    trial_weights = make_dispatch_weights_func(trial)

    # Element kernel is never differentiated; skipping the backward pass also avoids doubling its shared memory
    kernel_options = {**(kernel_options or {}), "enable_backward": False}

    @cache.dynamic_kernel(
        (
            trial.name,
            test.name,
            quadrature.name,
            cache.pod_type_key(accumulate_dtype),
            tuple(plan),
            fused_mapped_atomic,
        ),
        kernel_options=kernel_options,
    )
    def dispatch_bilinear_element_kernel_fn(
        qp_arg: quadrature.Arg,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        test_arg: test.space_restriction.NodeArg,
        test_basis_arg: test.space.basis.BasisArg,
        test_topo_arg: test.space.topology.TopologyArg,
        trial_partition_arg: trial.space_partition.PartitionArg,
        trial_basis_arg: trial.space.basis.BasisArg,
        trial_topo_arg: trial.space.topology.TopologyArg,
        element_offsets: wp.array2d[int],
        local_result: wp.array4d[local_scalar_type],
        test_table: wp.array2d[test_dof_vec],
        trial_table: wp.array2d[trial_dof_vec],
        triplet_rows: wp.array[int],
        triplet_cols: wp.array[int],
        triplet_blocks: wp.array[int],
        triplet_values: wp.array3d[Any],
    ):
        domain_element_index, lane = wp.tid()

        # Whole block takes the same branch
        element_index = domain.element_index(domain_index_arg, domain_element_index)
        if element_index == NULL_ELEMENT_INDEX:
            return

        qp_count = quadrature.point_count(domain_arg, qp_arg, domain_element_index, element_index)
        element_test_node_count = test.space.topology.element_node_count(domain_arg, test_topo_arg, element_index)
        element_trial_node_count = trial.space.topology.element_node_count(domain_arg, trial_topo_arg, element_index)

        # Shared memory: integrand values and evaluated weights for the current chunk of quadrature points
        qp_values = wp.tile_zeros(
            shape=(TEST_VALUE_DOF_COUNT, TRIAL_VALUE_DOF_COUNT, QP_CHUNK, TAYLOR_PAIR_COUNT),
            dtype=local_scalar_type,
            storage="shared",
        )
        staged_test_weights = wp.tile_zeros(shape=(TEST_STAGED_TILE_SIZE,), dtype=test_weights_t, storage="shared")
        staged_trial_weights = wp.tile_zeros(
            shape=(TRIAL_STAGED_TILE_SIZE,),
            dtype=trial_weights_t,
            storage="shared",
        )
        qp_eval_indices = wp.tile_zeros(shape=(QP_INDEX_TILE_SIZE,), dtype=int, storage="shared")
        # Writing to this tile synchronizes the block
        barrier = wp.tile_zeros(shape=(1,), dtype=int, storage="shared")

        # Loop bounds below are runtime values on purpose: constant-bound loops that contain `wp.static()`
        # expressions are always unrolled, which would make the kernel very slow to compile
        block_dim = wp.block_dim()
        round_count = (WORK_ITEM_COUNT + block_dim - 1) // block_dim
        qp_chunk_count = (qp_count + QP_CHUNK - 1) // QP_CHUNK
        qp_index_rounds = (QP_CHUNK + block_dim - 1) // block_dim

        for work_round in range(round_count):
            work_item = work_round * BLOCK_DIM + lane
            # consecutive lanes handle consecutive trial nodes, so that writes are contiguous
            test_chunk = work_item // TRIAL_CHUNK_COUNT
            trial_chunk = work_item - test_chunk * TRIAL_CHUNK_COUNT
            test_begin = test_chunk * TEST_CHUNK

            acc = acc_t()

            for qp_chunk in range(qp_chunk_count):
                qp_begin = qp_chunk * QP_CHUNK
                chunk_point_count = wp.min(QP_CHUNK, qp_count - qp_begin)

                # Staged data is reused across rounds when there is a single chunk
                if qp_chunk_count > 1 or work_round == 0:
                    # wait until all threads are done reading the previous chunk
                    barrier[0] = 0

                    if wp.static(REGULAR_EVALUATION):
                        chunk_values = wp.tile_load(
                            local_result,
                            shape=(TEST_VALUE_DOF_COUNT, TRIAL_VALUE_DOF_COUNT, QP_CHUNK, TAYLOR_PAIR_COUNT),
                            offset=(0, 0, domain_element_index * EVALUATION_POINTS_PER_ELEMENT + qp_begin, 0),
                            storage="register",
                        )
                    else:
                        for r in range(qp_index_rounds):
                            k = qp_begin + r * BLOCK_DIM + lane
                            qp_eval_index = int(-1)
                            if k < qp_begin + chunk_point_count:
                                qp_eval_index = quadrature.point_evaluation_index(
                                    domain_arg, qp_arg, domain_element_index, element_index, k
                                )
                            wp.tile_assign(qp_eval_indices, wp.tile(qp_eval_index), offset=(r * BLOCK_DIM,))
                        chunk_values = wp.tile_load_indexed(
                            local_result,
                            indices=wp.tile_view(qp_eval_indices, offset=(0,), shape=(QP_CHUNK,)),
                            shape=(TEST_VALUE_DOF_COUNT, TRIAL_VALUE_DOF_COUNT, QP_CHUNK, TAYLOR_PAIR_COUNT),
                            offset=(0, 0, 0, 0),
                            axis=2,
                            storage="register",
                        )
                    wp.tile_assign(qp_values, chunk_values, offset=(0, 0, 0, 0))

                    if wp.static(not USE_TEST_TABLE):
                        test_fill_rounds = (chunk_point_count * TEST_NODE_COUNT + block_dim - 1) // block_dim
                        for r in range(test_fill_rounds):
                            entry = r * BLOCK_DIM + lane
                            k_in_chunk = entry // TEST_NODE_COUNT
                            node = entry - k_in_chunk * TEST_NODE_COUNT
                            k = qp_begin + k_in_chunk
                            w_test = test_weights_t()
                            if k_in_chunk < chunk_point_count and node < element_test_node_count:
                                coords = quadrature.point_coords(
                                    domain_arg, qp_arg, domain_element_index, element_index, k
                                )
                                qp_index = quadrature.point_index(
                                    domain_arg, qp_arg, domain_element_index, element_index, k
                                )
                                w_test = test_weights(
                                    domain_arg, test_topo_arg, test_basis_arg, element_index, coords, node, qp_index
                                )
                            wp.tile_assign(
                                staged_test_weights, wp.tile(w_test, preserve_type=True), offset=(r * BLOCK_DIM,)
                            )

                    if wp.static(not USE_TRIAL_TABLE):
                        trial_fill_rounds = (chunk_point_count * TRIAL_NODE_COUNT + block_dim - 1) // block_dim
                        for r in range(trial_fill_rounds):
                            entry = r * BLOCK_DIM + lane
                            k_in_chunk = entry // TRIAL_NODE_COUNT
                            node = entry - k_in_chunk * TRIAL_NODE_COUNT
                            k = qp_begin + k_in_chunk
                            w_trial = trial_weights_t()
                            if k_in_chunk < chunk_point_count and node < element_trial_node_count:
                                coords = quadrature.point_coords(
                                    domain_arg, qp_arg, domain_element_index, element_index, k
                                )
                                qp_index = quadrature.point_index(
                                    domain_arg, qp_arg, domain_element_index, element_index, k
                                )
                                w_trial = trial_weights(
                                    domain_arg, trial_topo_arg, trial_basis_arg, element_index, coords, node, qp_index
                                )
                            wp.tile_assign(
                                staged_trial_weights, wp.tile(w_trial, preserve_type=True), offset=(r * BLOCK_DIM,)
                            )

                if work_item < WORK_ITEM_COUNT:
                    for k_in_chunk in range(chunk_point_count):
                        k = qp_begin + k_in_chunk

                        # g = integrand values @ trial weights,
                        # for each (trial node in chunk, test node dof, trial node dof, test value dof)
                        g = g_t()
                        for j in range(wp.static(TRIAL_CHUNK)):
                            # Clamp so that reads stay in bounds; results of padded trial nodes are never written
                            trial_node = wp.min(trial_chunk + j * TRIAL_CHUNK_COUNT, TRIAL_NODE_COUNT - 1)
                            if wp.static(USE_TRIAL_TABLE):
                                w_trial = trial_table[k, trial_node]
                            else:
                                w_trial = staged_trial_weights[k_in_chunk * TRIAL_NODE_COUNT + trial_node]

                            for test_node_dof in range(TEST_NODE_DOF_COUNT):
                                for trial_node_dof in range(TRIAL_NODE_DOF_COUNT):
                                    row = (
                                        (j * TEST_NODE_DOF_COUNT + test_node_dof) * TRIAL_NODE_DOF_COUNT
                                        + trial_node_dof
                                    ) * TEST_NODE_DOF_DIM
                                    for test_val_dof in range(TEST_NODE_DOF_DIM):
                                        test_dof = test_node_dof * TEST_NODE_DOF_DIM + test_val_dof
                                        for test_taylor_dof in range(TEST_TAYLOR_DOF_COUNT):
                                            g_val = local_scalar_type(0.0)
                                            for trial_val_dof in range(TRIAL_NODE_DOF_DIM):
                                                trial_dof = trial_node_dof * TRIAL_NODE_DOF_DIM + trial_val_dof
                                                for trial_taylor_dof in range(TRIAL_TAYLOR_DOF_COUNT):
                                                    g_val += qp_values[
                                                        test_dof,
                                                        trial_dof,
                                                        k_in_chunk,
                                                        test_taylor_dof * TRIAL_TAYLOR_DOF_COUNT + trial_taylor_dof,
                                                    ] * basis_coefficient(w_trial, trial_val_dof, trial_taylor_dof)
                                            g[row + test_val_dof, test_taylor_dof] = g_val

                        for c in range(wp.static(TEST_CHUNK)):
                            # Clamp so that the last chunk stays in bounds; padded entries are never written
                            test_node = wp.min(test_begin + c, TEST_NODE_COUNT - 1)
                            if wp.static(USE_TEST_TABLE):
                                w_test = test_table[k, test_node]
                            else:
                                w_test = staged_test_weights[k_in_chunk * TEST_NODE_COUNT + test_node]

                            for d in range(wp.static(TRIAL_CHUNK * NODE_DOF_PAIR_COUNT)):
                                val = local_scalar_type(0.0)
                                for test_val_dof in range(TEST_NODE_DOF_DIM):
                                    for test_taylor_dof in range(TEST_TAYLOR_DOF_COUNT):
                                        val += (
                                            basis_coefficient(w_test, test_val_dof, test_taylor_dof)
                                            * g[d * TEST_NODE_DOF_DIM + test_val_dof, test_taylor_dof]
                                        )
                                acc[c * wp.static(TRIAL_CHUNK * NODE_DOF_PAIR_COUNT) + d] += accumulate_dtype(val)

            if work_item < WORK_ITEM_COUNT:
                for j in range(wp.static(TRIAL_CHUNK)):
                    trial_node = trial_chunk + j * TRIAL_CHUNK_COUNT
                    if trial_node < TRIAL_NODE_COUNT:
                        write_element_block(
                            domain_arg,
                            test_arg,
                            trial_partition_arg,
                            trial_topo_arg,
                            element_index,
                            element_trial_node_count,
                            domain_element_index,
                            element_offsets,
                            test_begin,
                            trial_node,
                            j,
                            acc,
                            triplet_rows,
                            triplet_cols,
                            triplet_blocks,
                            triplet_values,
                        )

    return dispatch_bilinear_element_kernel_fn
