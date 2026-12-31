# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from functools import cached_property
from typing import ClassVar

import warp as wp
from warp._src.fem import cache
from warp._src.fem.geometry import DeformedGeometry, Geometry
from warp._src.fem.types import NULL_ELEMENT_INDEX, NULL_NODE_INDEX, ElementIndex


class SpaceTopology:
    """
    Interface class for defining the topology of a function space.

    The topology only considers the indices of the nodes in each element, and as such,
    the connectivity pattern of the function space.
    It does not specify the actual location of the nodes within the elements, or the valuation function.
    """

    dimension: int
    """Embedding dimension of the function space."""

    MAX_NODES_PER_ELEMENT: int
    """maximum number of interpolation nodes per element of the geometry.

    .. note:: This will change to be defined per-element in future versions
    """

    ElementArg: type
    """Structure type holding the geometry element arguments passed to device functions.

    Assigned per instance from the underlying geometry.
    """

    _dynamic_attribute_constructors: ClassVar = {
        "element_node_count": lambda obj: obj._make_constant_element_node_count(),
        "element_node_sign": lambda obj: obj._make_constant_element_node_sign(),
        "side_neighbor_node_counts": lambda obj: obj._make_constant_side_neighbor_node_counts(),
    }

    @wp.struct
    class TopologyArg:
        """Structure containing arguments to be passed to device functions"""

        pass

    def __init__(self, geometry: Geometry, max_nodes_per_element: int):
        self._geometry = geometry
        self.dimension = geometry.dimension
        self.MAX_NODES_PER_ELEMENT = wp.constant(max_nodes_per_element)
        self.ElementArg = geometry.CellArg

        cache.setup_dynamic_attributes(self, cls=__class__)

    @property
    def geometry(self) -> Geometry:
        """Underlying geometry"""
        return self._geometry

    def node_count(self) -> int:
        """Number of nodes in the interpolation basis"""
        raise NotImplementedError

    def has_unique_node_incidence(self) -> bool:
        """Whether each node is guaranteed to belong to at most one cell.

        When ``True``, each node index occurs at most once across the local node
        lists of all geometry cells.

        The default is conservative: ``False`` also covers topologies that do not
        provide this guarantee, even if their current connectivity is discontinuous.
        """
        return False

    @cache.cached_arg_value
    def topo_arg_value(self, device) -> "TopologyArg":
        """Value of the topology argument structure to be passed to device functions"""
        arg = self.TopologyArg()
        self.fill_topo_arg(arg, device)
        return arg

    def fill_topo_arg(self, arg, device):
        """Fill topology arguments for device functions."""
        pass

    @cached_property
    def name(self):
        """Unique name of the topology."""
        return f"{self.__class__.__name__}_{self.geometry.name}_{self.MAX_NODES_PER_ELEMENT}"

    def __str__(self):
        return self.name

    @staticmethod
    def element_node_count(
        geo_arg: "SpaceTopology.ElementArg",
        topo_arg: "TopologyArg",
        element_index: ElementIndex,
    ) -> int:
        """Return the actual number of nodes in a given element."""
        raise NotImplementedError

    @staticmethod
    def element_node_index(
        geo_arg: "SpaceTopology.ElementArg",
        topo_arg: "TopologyArg",
        element_index: ElementIndex,
        node_index_in_elt: int,
    ) -> int:
        """Global node index for a given node in a given element"""
        raise NotImplementedError

    @staticmethod
    def side_neighbor_node_counts(
        side_arg: "SpaceTopology.ElementArg",
        topo_arg: "TopologyArg",
        side_index: ElementIndex,
    ) -> tuple[int, int]:
        """Return the number of nodes for both the inner and outer cells of a given sides."""
        raise NotImplementedError

    def element_node_indices(self, out: wp.array | None = None) -> wp.array:
        """Return a temporary array containing the global index for each node of each element."""

        @cache.dynamic_kernel(suffix=self.name, kernel_options={"enable_backward": False})
        def fill_element_node_indices(
            geo_cell_arg: self.geometry.CellArg,
            topo_arg: self.TopologyArg,
            element_node_indices: wp.array2d(dtype=int),
        ):
            element_index = wp.tid()

            max_nodes_per_element = element_node_indices.shape[1]
            element_node_count = wp.min(
                max_nodes_per_element, self.element_node_count(geo_cell_arg, topo_arg, element_index)
            )
            for n in range(element_node_count):
                element_node_indices[element_index, n] = self.element_node_index(
                    geo_cell_arg, topo_arg, element_index, n
                )
            for n in range(element_node_count, max_nodes_per_element):
                element_node_indices[element_index, n] = NULL_NODE_INDEX

        shape = (self.geometry.cell_count(), self.MAX_NODES_PER_ELEMENT)
        if out is None:
            element_node_indices = wp.empty(
                shape=shape,
                dtype=int,
            )
        else:
            if out.shape != shape or out.dtype != wp.int32:
                raise ValueError(f"Out element node indices array must have shape {shape} and data type 'int32'")
            element_node_indices = out

        wp.launch(
            dim=element_node_indices.shape[0],
            kernel=fill_element_node_indices,
            inputs=[
                self.geometry.cell_arg_value(device=element_node_indices.device),
                self.topo_arg_value(device=element_node_indices.device),
                element_node_indices,
            ],
            device=element_node_indices.device,
            # Integer output carries no gradients, so a tape has nothing to replay
            record_tape=False,
        )

        return element_node_indices

    # Interface generating trace space topology

    def trace(self) -> "TraceSpaceTopology":
        """Trace of the function space over lower-dimensional elements of the geometry"""

        return TraceSpaceTopology(self)

    @property
    def is_trace(self) -> bool:
        """Whether this topology is defined on the trace of the geometry"""
        return self.dimension == self.geometry.dimension - 1

    def full_space_topology(self) -> "SpaceTopology":
        """Return the full space topology from which this topology is derived."""
        return self

    def __eq__(self, other: "SpaceTopology") -> bool:
        """Check whether two topologies are compatible."""
        return self.geometry == other.geometry and self.name == other.name

    def is_derived_from(self, other: "SpaceTopology") -> bool:
        """Check whether two topologies are equal, or ``self`` is the trace of ``other``."""
        if self.dimension == other.dimension:
            return self == other
        if self.dimension + 1 == other.dimension:
            return self.full_space_topology() == other
        return False

    def _make_constant_element_node_count(self):
        NODES_PER_ELEMENT = wp.constant(self.MAX_NODES_PER_ELEMENT)

        @cache.dynamic_func(suffix=self.name)
        def constant_element_node_count(
            geo_arg: self.geometry.CellArg,
            topo_arg: self.TopologyArg,
            element_index: ElementIndex,
        ):
            return NODES_PER_ELEMENT

        return constant_element_node_count

    def _make_constant_side_neighbor_node_counts(self):
        NODES_PER_ELEMENT = wp.constant(self.MAX_NODES_PER_ELEMENT)

        @cache.dynamic_func(suffix=self.name)
        def constant_side_neighbor_node_counts(
            side_arg: self.geometry.SideArg,
            topo_arg: self.TopologyArg,
            element_index: ElementIndex,
        ):
            return NODES_PER_ELEMENT, NODES_PER_ELEMENT

        return constant_side_neighbor_node_counts

    def _make_constant_element_node_sign(self):
        @cache.dynamic_func(suffix=self.name)
        def constant_element_node_sign(
            geo_arg: self.geometry.CellArg,
            topo_arg: self.TopologyArg,
            element_index: ElementIndex,
            node_index_in_element: int,
        ):
            return 1.0

        return constant_element_node_sign

    def make_generic_side_neighbor_node_counts(self):
        """Variant of side neighbor node counts that can be used for topologies with varying node counts per element.
        Derived classes that override `element_node_count()` can leverage this for convenience.
        """

        @cache.dynamic_func(suffix=self.name)
        def side_neighbor_node_counts(
            side_arg: self.geometry.SideArg,
            topo_arg: self.TopologyArg,
            element_index: ElementIndex,
        ):
            inner_cell = self.geometry.side_inner_cell_index(side_arg, element_index)
            outer_cell = self.geometry.side_outer_cell_index(side_arg, element_index)
            cell_arg = self.geometry.side_to_cell_arg(side_arg)
            inner_count = self.element_node_count(cell_arg, topo_arg, inner_cell)
            outer_count = self.element_node_count(cell_arg, topo_arg, outer_cell)

            return inner_count, outer_count

        return side_neighbor_node_counts


class TraceSpaceTopology(SpaceTopology):
    """Auto-generated trace topology defining the node indices associated to the geometry sides."""

    _dynamic_attribute_constructors: ClassVar = {
        "inner_cell_index": lambda obj: obj._make_inner_cell_index(),
        "outer_cell_index": lambda obj: obj._make_outer_cell_index(),
        "neighbor_cell_index": lambda obj: obj._make_neighbor_cell_index(),
        "element_node_index": lambda obj: obj._make_element_node_index(),
        "element_node_count": lambda obj: obj._make_element_node_count(),
        "element_node_sign": lambda obj: obj._make_element_node_sign(),
    }

    def __init__(self, topo: SpaceTopology):
        self._topo = topo

        super().__init__(topo.geometry, 2 * topo.MAX_NODES_PER_ELEMENT)

        self.dimension = topo.dimension - 1
        self.ElementArg = topo.geometry.SideArg

        self.TopologyArg = topo.TopologyArg
        self.topo_arg_value = topo.topo_arg_value
        self.fill_topo_arg = topo.fill_topo_arg

        self.side_neighbor_node_counts = None
        cache.setup_dynamic_attributes(self, cls=__class__)

    def node_count(self) -> int:
        return self._topo.node_count()

    @cached_property
    def name(self):
        return f"{self._topo.name}_Trace"

    def _make_inner_cell_index(self):
        @cache.dynamic_func(suffix=self.name)
        def inner_cell_index(
            side_arg: self.geometry.SideArg,
            topo_arg: self.TopologyArg,
            element_index: ElementIndex,
            node_index_in_elt: int,
        ):
            inner_count, _outer_count = self._topo.side_neighbor_node_counts(side_arg, topo_arg, element_index)
            if node_index_in_elt >= inner_count:
                return NULL_ELEMENT_INDEX, NULL_NODE_INDEX
            return self.geometry.side_inner_cell_index(side_arg, element_index), node_index_in_elt

        return inner_cell_index

    def _make_outer_cell_index(self):
        @cache.dynamic_func(suffix=self.name)
        def outer_cell_index(
            side_arg: self.geometry.SideArg,
            topo_arg: self.TopologyArg,
            element_index: ElementIndex,
            node_index_in_elt: int,
        ):
            inner_count, _outer_count = self._topo.side_neighbor_node_counts(side_arg, topo_arg, element_index)
            if node_index_in_elt < inner_count:
                return NULL_ELEMENT_INDEX, NULL_NODE_INDEX
            return self.geometry.side_outer_cell_index(side_arg, element_index), node_index_in_elt - inner_count

        return outer_cell_index

    def _make_neighbor_cell_index(self):
        @cache.dynamic_func(suffix=self.name)
        def neighbor_cell_index(
            side_arg: self.geometry.SideArg,
            topo_arg: self.TopologyArg,
            element_index: ElementIndex,
            node_index_in_elt: int,
        ):
            inner_count, _outer_count = self._topo.side_neighbor_node_counts(side_arg, topo_arg, element_index)
            if node_index_in_elt < inner_count:
                return self.geometry.side_inner_cell_index(side_arg, element_index), node_index_in_elt

            return (
                self.geometry.side_outer_cell_index(side_arg, element_index),
                node_index_in_elt - inner_count,
            )

        return neighbor_cell_index

    def _make_element_node_count(self):
        @cache.dynamic_func(suffix=self.name)
        def trace_element_node_count(
            geo_side_arg: self.geometry.SideArg,
            topo_arg: self.TopologyArg,
            element_index: ElementIndex,
        ):
            inner_count, outer_count = self._topo.side_neighbor_node_counts(geo_side_arg, topo_arg, element_index)
            return inner_count + outer_count

        return trace_element_node_count

    def _make_element_node_index(self):
        @cache.dynamic_func(suffix=self.name)
        def trace_element_node_index(
            geo_side_arg: self.geometry.SideArg,
            topo_arg: self.TopologyArg,
            element_index: ElementIndex,
            node_index_in_elt: int,
        ):
            cell_index, index_in_cell = self.neighbor_cell_index(
                geo_side_arg, topo_arg, element_index, node_index_in_elt
            )

            geo_cell_arg = self.geometry.side_to_cell_arg(geo_side_arg)
            return self._topo.element_node_index(geo_cell_arg, topo_arg, cell_index, index_in_cell)

        return trace_element_node_index

    def _make_element_node_sign(self):
        @cache.dynamic_func(suffix=self.name)
        def trace_element_node_sign(
            geo_side_arg: self.geometry.SideArg,
            topo_arg: self.TopologyArg,
            element_index: ElementIndex,
            node_index_in_elt: int,
        ):
            cell_index, index_in_cell = self.neighbor_cell_index(
                geo_side_arg, topo_arg, element_index, node_index_in_elt
            )

            geo_cell_arg = self.geometry.side_to_cell_arg(geo_side_arg)
            return self._topo.element_node_sign(geo_cell_arg, topo_arg, cell_index, index_in_cell)

        return trace_element_node_sign

    def full_space_topology(self) -> SpaceTopology:
        """Return the full space topology from which this topology is derived."""
        return self._topo

    def __eq__(self, other: "TraceSpaceTopology") -> bool:
        return self._topo == other._topo


class RegularDiscontinuousSpaceTopologyMixin:
    """Helper for defining discontinuous topologies (per-element nodes)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.element_node_index = self._make_element_node_index()

    def node_count(self):
        return self.geometry.cell_count() * self.MAX_NODES_PER_ELEMENT

    def has_unique_node_incidence(self) -> bool:
        return True

    def rebuild(self) -> None:
        """Refresh this topology after rebuilding its geometry.

        Regular discontinuous topologies have no cached connectivity, so no additional work is required.
        """

    @cached_property
    def name(self):
        return f"{self.geometry.name}_D{self.MAX_NODES_PER_ELEMENT}"

    def _make_element_node_index(self):
        NODES_PER_ELEMENT = self.MAX_NODES_PER_ELEMENT

        @cache.dynamic_func(suffix=self.name)
        def element_node_index(
            elt_arg: self.geometry.CellArg,
            topo_arg: self.TopologyArg,
            element_index: ElementIndex,
            node_index_in_elt: int,
        ):
            return NODES_PER_ELEMENT * element_index + node_index_in_elt

        return element_node_index


class RegularDiscontinuousSpaceTopology(RegularDiscontinuousSpaceTopologyMixin, SpaceTopology):
    """Topology for generic discontinuous spaces."""

    pass


class DeformedGeometrySpaceTopology(SpaceTopology):
    _dynamic_attribute_constructors: ClassVar = {
        "element_node_index": lambda obj: obj._make_element_node_index(),
        "element_node_count": lambda obj: obj._make_element_node_count(),
        "element_node_sign": lambda obj: obj._make_element_node_sign(),
        "side_neighbor_node_counts": lambda obj: obj._make_side_neighbor_node_counts(),
    }

    def __init__(self, geometry: DeformedGeometry, base_topology: SpaceTopology):
        self.base = base_topology
        super().__init__(geometry, base_topology.MAX_NODES_PER_ELEMENT)

        self.node_count = self.base.node_count
        self.has_unique_node_incidence = self.base.has_unique_node_incidence
        self.topo_arg_value = self.base.topo_arg_value
        self.fill_topo_arg = self.base.fill_topo_arg
        self.TopologyArg = self.base.TopologyArg

        cache.setup_dynamic_attributes(self, cls=__class__)

    @cached_property
    def name(self):
        return f"{self.base.name}_{self.geometry.field.name}"

    def _make_element_node_index(self):
        @cache.dynamic_func(suffix=self.name)
        def element_node_index(
            elt_arg: self.geometry.CellArg,
            topo_arg: self.TopologyArg,
            element_index: ElementIndex,
            node_index_in_elt: int,
        ):
            return self.base.element_node_index(elt_arg.base_arg, topo_arg, element_index, node_index_in_elt)

        return element_node_index

    def _make_element_node_count(self):
        @cache.dynamic_func(suffix=self.name)
        def element_node_count(
            elt_arg: self.geometry.CellArg,
            topo_arg: self.TopologyArg,
            element_count: ElementIndex,
        ):
            return self.base.element_node_count(elt_arg.base_arg, topo_arg, element_count)

        return element_node_count

    def _make_side_neighbor_node_counts(self):
        @cache.dynamic_func(suffix=self.name)
        def side_neighbor_node_counts(
            side_arg: self.geometry.SideArg,
            topo_arg: self.TopologyArg,
            element_index: ElementIndex,
        ):
            inner_count, outer_count = self.base.side_neighbor_node_counts(side_arg.base_arg, topo_arg, element_index)
            return inner_count, outer_count

        return side_neighbor_node_counts

    def _make_element_node_sign(self):
        @cache.dynamic_func(suffix=self.name)
        def element_node_sign(
            elt_arg: self.geometry.CellArg,
            topo_arg: self.TopologyArg,
            element_index: ElementIndex,
            node_index_in_elt: int,
        ):
            return self.base.element_node_sign(elt_arg.base_arg, topo_arg, element_index, node_index_in_elt)

        return element_node_sign


def forward_base_topology(topology_class: type[SpaceTopology], geometry: Geometry, *args, **kwargs) -> SpaceTopology:
    """
    If `geometry` is *not* a :class:`DeformedGeometry`, constructs a normal instance of `topology_class` over `geometry`, forwarding additional arguments.

    If `geometry` *is* a :class:`DeformedGeometry`, constructs an instance of `topology_class` over the base (undeformed) geometry of `geometry`, then warp it
    in a :class:`DeformedGeometrySpaceTopology` forwarding the calls to the underlying topology.
    """

    if isinstance(geometry, DeformedGeometry):
        base_topo = topology_class(geometry.base, *args, **kwargs)
        return DeformedGeometrySpaceTopology(geometry, base_topo)

    return topology_class(geometry, *args, **kwargs)
