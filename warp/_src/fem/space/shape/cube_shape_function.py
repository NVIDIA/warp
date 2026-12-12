# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from typing import Any

import numpy as np

import warp as wp
from warp._src.fem import cache
from warp._src.fem.cache import cached_vec_type
from warp._src.fem.geometry import Grid3D
from warp._src.fem.polynomial import Polynomial, is_closed, lagrange_scales, quadrature_1d
from warp._src.fem.types import cached_coords_type
from warp._src.fem.utils import type_basis_element

from .shape_function import ShapeFunction
from .tet_shape_function import TetrahedronPolynomialShapeFunctions


class CubeShapeFunction(ShapeFunction):
    """Base class for shape functions defined on hexahedral (cube) elements."""

    VERTEX = 0
    EDGE = 1
    FACE = 2
    INTERIOR = 3

    @wp.func
    def _vertex_coords(vidx_in_cell: int):
        x = vidx_in_cell // 4
        y = (vidx_in_cell - 4 * x) // 2
        z = vidx_in_cell - 4 * x - 2 * y
        return wp.vec3i(x, y, z)

    @wp.func
    def _edge_coords(type_instance: int, index_in_side: int):
        return wp.vec3i(index_in_side + 1, (type_instance & 2) >> 1, type_instance & 1)

    @wp.func
    def _edge_axis(type_instance: int):
        return type_instance >> 2

    @wp.func
    def _face_offset(type_instance: int):
        return type_instance & 1

    @wp.func
    def _face_axis(type_instance: int):
        return type_instance >> 1


class CubeTripolynomialShapeFunctions(CubeShapeFunction):
    """Tripolynomial (tensor-product Lagrange) shape functions on hexahedral elements."""

    INTERPOLATORY = True

    def __init__(self, degree: int, family: Polynomial, scalar_type: type = wp.float32):
        self.family = family
        self.scalar_type = scalar_type
        self.CoordsType = cached_coords_type(scalar_type)

        self.ORDER = wp.constant(degree)
        self.NODES_PER_ELEMENT = wp.constant((degree + 1) ** 3)
        self.NODES_PER_SIDE = wp.constant((degree + 1) ** 2)

        if is_closed(self.family):
            self.VERTEX_NODE_COUNT = wp.constant(1)
            self.EDGE_NODE_COUNT = wp.constant(max(0, degree - 1))
            self.FACE_NODE_COUNT = wp.constant(max(0, degree - 1) ** 2)
            self.INTERIOR_NODE_COUNT = wp.constant(max(0, degree - 1) ** 3)
        else:
            self.VERTEX_NODE_COUNT = wp.constant(0)
            self.EDGE_NODE_COUNT = wp.constant(0)
            self.FACE_NODE_COUNT = wp.constant(0)
            self.INTERIOR_NODE_COUNT = self.NODES_PER_ELEMENT

        lobatto_coords, lobatto_weight = quadrature_1d(point_count=degree + 1, family=family)
        lagrange_scale = lagrange_scales(lobatto_coords)
        self._tensor_product_nodes_1d = np.asarray(lobatto_coords, dtype=np.float64)

        NodeVec = cache.cached_vec_type(length=degree + 1, dtype=scalar_type)
        self.LOBATTO_COORDS = wp.constant(NodeVec(lobatto_coords))
        self.LOBATTO_WEIGHT = wp.constant(NodeVec(lobatto_weight))
        self.LAGRANGE_SCALE = wp.constant(NodeVec(lagrange_scale))
        self.ORDER_PLUS_ONE = wp.constant(self.ORDER + 1)

        self._node_ijk = self._make_node_ijk()
        self.node_type_and_type_index = self._make_node_type_and_type_index()

        if degree > 2:
            self._face_node_ij = self._make_face_node_ij()
            self._linear_face_node_index = self._make_linear_face_node_index()

    @property
    def name(self) -> str:
        suffix = self._precision_suffix
        return f"Cube_Q{self.ORDER}_{self.family}{suffix}"

    def tensor_product_nodes_1d(self) -> np.ndarray | None:
        return self._tensor_product_nodes_1d

    @wp.func
    def _vertex_coords_f(vidx_in_cell: int):
        x = vidx_in_cell // 4
        y = (vidx_in_cell - 4 * x) // 2
        z = vidx_in_cell - 4 * x - 2 * y
        return wp.vec3(float(x), float(y), float(z))

    def _make_node_ijk(self):
        ORDER_PLUS_ONE = self.ORDER_PLUS_ONE

        def node_ijk(
            node_index_in_elt: int,
        ):
            # Element-local node indices are nonnegative and dimensions are positive, so truncating division is exact.
            node_i = node_index_in_elt / (ORDER_PLUS_ONE * ORDER_PLUS_ONE)
            node_jk = node_index_in_elt - ORDER_PLUS_ONE * ORDER_PLUS_ONE * node_i
            node_j = node_jk / ORDER_PLUS_ONE
            node_k = node_jk - ORDER_PLUS_ONE * node_j
            return node_i, node_j, node_k

        return cache.get_func(node_ijk, self.name)

    def _make_face_node_ij(self):
        ORDER_MINUS_ONE = wp.constant(self.ORDER - 1)

        def face_node_ij(
            face_node_index: int,
        ):
            node_i = face_node_index // ORDER_MINUS_ONE
            node_j = face_node_index - ORDER_MINUS_ONE * node_i
            return wp.vec2i(node_i, node_j)

        return cache.get_func(face_node_ij, self.name)

    def _make_linear_face_node_index(self):
        ORDER_MINUS_ONE = wp.constant(self.ORDER - 1)

        def linear_face_node_index(face_node_index: int, face_node_ij: wp.vec2i):
            return face_node_ij[0] * ORDER_MINUS_ONE + face_node_ij[1]

        return cache.get_func(linear_face_node_index, self.name)

    def _make_node_type_and_type_index(self):
        ORDER = self.ORDER

        @cache.dynamic_func(suffix=self.name)
        def node_type_and_type_index_open(
            node_index_in_elt: int,
        ):
            return CubeShapeFunction.INTERIOR, 0, node_index_in_elt

        @cache.dynamic_func(suffix=self.name)
        def node_type_and_type_index(
            node_index_in_elt: int,
        ):
            i, j, k = self._node_ijk(node_index_in_elt)

            zi = wp.where(i == 0, 1, 0)
            zj = wp.where(j == 0, 1, 0)
            zk = wp.where(k == 0, 1, 0)

            mi = wp.where(i == ORDER, 1, 0)
            mj = wp.where(j == ORDER, 1, 0)
            mk = wp.where(k == ORDER, 1, 0)

            if zi + mi == 1:
                if zj + mj == 1:
                    if zk + mk == 1:
                        # vertex
                        type_instance = mi * 4 + mj * 2 + mk
                        return CubeTripolynomialShapeFunctions.VERTEX, type_instance, 0

                    # z edge
                    type_instance = 8 + mi * 2 + mj
                    type_index = k - 1
                    return CubeTripolynomialShapeFunctions.EDGE, type_instance, type_index

                if zk + mk == 1:
                    # y edge
                    type_instance = 4 + mk * 2 + mi
                    type_index = j - 1
                    return CubeTripolynomialShapeFunctions.EDGE, type_instance, type_index

                # x face
                type_instance = mi
                type_index = (j - 1) * (ORDER - 1) + k - 1
                return CubeTripolynomialShapeFunctions.FACE, type_instance, type_index

            if zj + mj == 1:
                if zk + mk == 1:
                    # x edge
                    type_instance = mj * 2 + mk
                    type_index = i - 1
                    return CubeTripolynomialShapeFunctions.EDGE, type_instance, type_index

                # y face
                type_instance = 2 + mj
                type_index = (k - 1) * (ORDER - 1) + i - 1
                return CubeTripolynomialShapeFunctions.FACE, type_instance, type_index

            if zk + mk == 1:
                # z face
                type_instance = 4 + mk
                type_index = (i - 1) * (ORDER - 1) + j - 1
                return CubeTripolynomialShapeFunctions.FACE, type_instance, type_index

            type_index = ((i - 1) * (ORDER - 1) + (j - 1)) * (ORDER - 1) + k - 1
            return CubeTripolynomialShapeFunctions.INTERIOR, 0, type_index

        return node_type_and_type_index if is_closed(self.family) else node_type_and_type_index_open

    def make_node_coords_in_element(self):
        LOBATTO_COORDS = self.LOBATTO_COORDS
        CoordsType = self.CoordsType

        @cache.dynamic_func(suffix=self.name)
        def node_coords_in_element(
            node_index_in_elt: int,
        ):
            node_i, node_j, node_k = self._node_ijk(node_index_in_elt)
            return CoordsType(LOBATTO_COORDS[node_i], LOBATTO_COORDS[node_j], LOBATTO_COORDS[node_k])

        return node_coords_in_element

    def make_node_quadrature_weight(self):
        ORDER = self.ORDER
        LOBATTO_WEIGHT = self.LOBATTO_WEIGHT
        scalar = self.scalar_type

        def node_quadrature_weight(
            node_index_in_elt: int,
        ):
            node_i, node_j, node_k = self._node_ijk(node_index_in_elt)
            return LOBATTO_WEIGHT[node_i] * LOBATTO_WEIGHT[node_j] * LOBATTO_WEIGHT[node_k]

        LINEAR_WEIGHT = wp.constant(scalar(0.125))

        def node_quadrature_weight_linear(
            node_index_in_elt: int,
        ):
            return LINEAR_WEIGHT

        if ORDER == 1:
            return cache.get_func(node_quadrature_weight_linear, self.name)

        return cache.get_func(node_quadrature_weight, self.name)

    def make_trace_node_quadrature_weight(self):
        ORDER = self.ORDER
        LOBATTO_WEIGHT = self.LOBATTO_WEIGHT
        scalar = self.scalar_type

        def trace_node_quadrature_weight(
            node_index_in_elt: int,
        ):
            # We're either on a side interior or at a vertex
            # If we find one index at extremum, pick the two other

            node_i, node_j, node_k = self._node_ijk(node_index_in_elt)

            if node_i == 0 or node_i == ORDER:
                return LOBATTO_WEIGHT[node_j] * LOBATTO_WEIGHT[node_k]

            if node_j == 0 or node_j == ORDER:
                return LOBATTO_WEIGHT[node_i] * LOBATTO_WEIGHT[node_k]

            return LOBATTO_WEIGHT[node_i] * LOBATTO_WEIGHT[node_j]

        LINEAR_WEIGHT = wp.constant(scalar(0.25))

        def trace_node_quadrature_weight_linear(
            node_index_in_elt: int,
        ):
            return LINEAR_WEIGHT

        ZERO_WEIGHT = wp.constant(scalar(0.0))

        def trace_node_quadrature_weight_open(
            node_index_in_elt: int,
        ):
            return ZERO_WEIGHT

        if not is_closed(self.family):
            return cache.get_func(trace_node_quadrature_weight_open, self.name)

        if ORDER == 1:
            return cache.get_func(trace_node_quadrature_weight_linear, self.name)

        return cache.get_func(trace_node_quadrature_weight, self.name)

    def make_element_inner_weight(self):
        ORDER_PLUS_ONE = self.ORDER_PLUS_ONE
        LOBATTO_COORDS = self.LOBATTO_COORDS
        LAGRANGE_SCALE = self.LAGRANGE_SCALE
        scalar = self.scalar_type

        def element_inner_weight(
            coords: Any,
            node_index_in_elt: int,
        ):
            node_i, node_j, node_k = self._node_ijk(node_index_in_elt)

            w = scalar(1.0)
            for k in range(ORDER_PLUS_ONE):
                if k != node_i:
                    w *= coords[0] - LOBATTO_COORDS[k]
                if k != node_j:
                    w *= coords[1] - LOBATTO_COORDS[k]
                if k != node_k:
                    w *= coords[2] - LOBATTO_COORDS[k]

            w *= LAGRANGE_SCALE[node_i] * LAGRANGE_SCALE[node_j] * LAGRANGE_SCALE[node_k]

            return w

        def element_inner_weight_linear(
            coords: Any,
            node_index_in_elt: int,
        ):
            v = CubeTripolynomialShapeFunctions._vertex_coords_f(node_index_in_elt)

            wx = (scalar(1.0) - coords[0]) * (scalar(1.0) - scalar(v[0])) + scalar(v[0]) * coords[0]
            wy = (scalar(1.0) - coords[1]) * (scalar(1.0) - scalar(v[1])) + scalar(v[1]) * coords[1]
            wz = (scalar(1.0) - coords[2]) * (scalar(1.0) - scalar(v[2])) + scalar(v[2]) * coords[2]
            return wx * wy * wz

        if self.ORDER == 1 and is_closed(self.family):
            return cache.get_func(element_inner_weight_linear, self.name)

        return cache.get_func(element_inner_weight, self.name)

    def make_element_inner_weight_gradient(self):
        ORDER_PLUS_ONE = self.ORDER_PLUS_ONE
        LOBATTO_COORDS = self.LOBATTO_COORDS
        LAGRANGE_SCALE = self.LAGRANGE_SCALE
        scalar = self.scalar_type
        vec3_type = cached_vec_type(3, scalar)

        def element_inner_weight_gradient(
            coords: Any,
            node_index_in_elt: int,
        ):
            node_i, node_j, node_k = self._node_ijk(node_index_in_elt)

            prefix_xy = scalar(1.0)
            prefix_yz = scalar(1.0)
            prefix_zx = scalar(1.0)
            for k in range(ORDER_PLUS_ONE):
                if k != node_i:
                    prefix_yz *= coords[0] - LOBATTO_COORDS[k]
                if k != node_j:
                    prefix_zx *= coords[1] - LOBATTO_COORDS[k]
                if k != node_k:
                    prefix_xy *= coords[2] - LOBATTO_COORDS[k]

            prefix_x = prefix_zx * prefix_xy
            prefix_y = prefix_yz * prefix_xy
            prefix_z = prefix_zx * prefix_yz

            grad_x = scalar(0.0)
            grad_y = scalar(0.0)
            grad_z = scalar(0.0)

            for k in range(ORDER_PLUS_ONE):
                if k != node_i:
                    delta_x = coords[0] - LOBATTO_COORDS[k]
                    grad_x = grad_x * delta_x + prefix_x
                    prefix_x *= delta_x
                if k != node_j:
                    delta_y = coords[1] - LOBATTO_COORDS[k]
                    grad_y = grad_y * delta_y + prefix_y
                    prefix_y *= delta_y
                if k != node_k:
                    delta_z = coords[2] - LOBATTO_COORDS[k]
                    grad_z = grad_z * delta_z + prefix_z
                    prefix_z *= delta_z

            grad = (
                LAGRANGE_SCALE[node_i]
                * LAGRANGE_SCALE[node_j]
                * LAGRANGE_SCALE[node_k]
                * vec3_type(
                    grad_x,
                    grad_y,
                    grad_z,
                )
            )

            return grad

        def element_inner_weight_gradient_linear(
            coords: Any,
            node_index_in_elt: int,
        ):
            v = CubeTripolynomialShapeFunctions._vertex_coords_f(node_index_in_elt)

            wx = (scalar(1.0) - coords[0]) * (scalar(1.0) - scalar(v[0])) + scalar(v[0]) * coords[0]
            wy = (scalar(1.0) - coords[1]) * (scalar(1.0) - scalar(v[1])) + scalar(v[1]) * coords[1]
            wz = (scalar(1.0) - coords[2]) * (scalar(1.0) - scalar(v[2])) + scalar(v[2]) * coords[2]

            dx = scalar(2.0) * scalar(v[0]) - scalar(1.0)
            dy = scalar(2.0) * scalar(v[1]) - scalar(1.0)
            dz = scalar(2.0) * scalar(v[2]) - scalar(1.0)

            return vec3_type(dx * wy * wz, dy * wz * wx, dz * wx * wy)

        if self.ORDER == 1 and is_closed(self.family):
            return cache.get_func(element_inner_weight_gradient_linear, self.name)

        return cache.get_func(element_inner_weight_gradient, self.name)

    def make_node_dual_weight(self):
        return self._make_unit_node_dual_weight()

    def element_node_hexes(self):
        from warp._src.fem.utils import grid_to_hexes  # noqa: PLC0415

        return grid_to_hexes(self.ORDER, self.ORDER, self.ORDER)

    def element_node_tets(self):
        from warp._src.fem.utils import grid_to_tets  # noqa: PLC0415

        return grid_to_tets(self.ORDER, self.ORDER, self.ORDER)

    def element_vtk_cells(self):
        n = self.ORDER + 1

        # vertices
        cells = [
            [
                [0, 0, 0],
                [n - 1, 0, 0],
                [n - 1, n - 1, 0],
                [0, n - 1, 0],
                [0, 0, n - 1],
                [n - 1, 0, n - 1],
                [n - 1, n - 1, n - 1],
                [0, n - 1, n - 1],
            ]
        ]

        if self.ORDER == 1:
            cell_type = 12  # vtk_hexahedron
        else:
            middle = np.arange(1, n - 1)
            front = np.zeros(n - 2, dtype=int)
            back = np.full(n - 2, n - 1)

            # edges
            cells.append(np.column_stack((middle, front, front)))
            cells.append(np.column_stack((back, middle, front)))
            cells.append(np.column_stack((middle, back, front)))
            cells.append(np.column_stack((front, middle, front)))

            cells.append(np.column_stack((middle, front, back)))
            cells.append(np.column_stack((back, middle, back)))
            cells.append(np.column_stack((middle, back, back)))
            cells.append(np.column_stack((front, middle, back)))

            cells.append(np.column_stack((front, front, middle)))
            cells.append(np.column_stack((back, front, middle)))
            cells.append(np.column_stack((back, back, middle)))
            cells.append(np.column_stack((front, back, middle)))

            # faces

            face = np.meshgrid(middle, middle)
            front = np.zeros((n - 2) ** 2, dtype=int)
            back = np.full((n - 2) ** 2, n - 1)

            # YZ
            cells.append(
                np.column_stack((front, face[0].flatten(), face[1].flatten())),
            )
            cells.append(
                np.column_stack((back, face[0].flatten(), face[1].flatten())),
            )
            # XZ
            cells.append(
                np.column_stack((face[0].flatten(), front, face[1].flatten())),
            )
            cells.append(
                np.column_stack((face[0].flatten(), back, face[1].flatten())),
            )
            # XY
            cells.append(
                np.column_stack((face[0].flatten(), face[1].flatten(), front)),
            )
            cells.append(
                np.column_stack((face[0].flatten(), face[1].flatten(), back)),
            )

            # interior
            interior = np.meshgrid(middle, middle, middle)
            cells.append(
                np.column_stack((interior[0].flatten(), interior[1].flatten(), interior[2].flatten())),
            )

            cell_type = 72  # vtk_lagrange_hexahedron

        cells = np.concatenate(cells)
        cell_indices = cells[:, 0] * n * n + cells[:, 1] * n + cells[:, 2]

        return cell_indices[np.newaxis, :], np.array([cell_type], dtype=np.int8)


class CubeSerendipityShapeFunctions(CubeShapeFunction):
    """Serendipity element: a tensor product space without interior nodes.

    Edge shape functions are usual Lagrange shape functions times a bilinear function in the normal directions.
    Corner shape functions are trilinear shape functions times a function of (x^{d-1} + y^{d-1} + z^{d-1}).
    """

    INTERPOLATORY = True

    def __init__(self, degree: int, family: Polynomial, scalar_type: type = wp.float32):
        if not is_closed(family):
            raise ValueError("A closed polynomial family is required to define serendipity elements")

        if degree not in [2, 3]:
            raise NotImplementedError("Serendipity element only implemented for order 2 or 3")

        self.family = family
        self.scalar_type = scalar_type
        self.CoordsType = cached_coords_type(scalar_type)

        self.ORDER = wp.constant(degree)
        self.NODES_PER_ELEMENT = wp.constant(8 + 12 * (degree - 1))
        self.NODES_PER_SIDE = wp.constant(4 * degree)

        self.VERTEX_NODE_COUNT = wp.constant(1)
        self.EDGE_NODE_COUNT = wp.constant(degree - 1)
        self.FACE_NODE_COUNT = wp.constant(0)
        self.INTERIOR_NODE_COUNT = wp.constant(0)

        lobatto_coords, lobatto_weight = quadrature_1d(point_count=degree + 1, family=family)
        lagrange_scale = lagrange_scales(lobatto_coords)

        NodeVec = cache.cached_vec_type(length=degree + 1, dtype=scalar_type)
        self.LOBATTO_COORDS = wp.constant(NodeVec(lobatto_coords))
        self.LOBATTO_WEIGHT = wp.constant(NodeVec(lobatto_weight))
        self.LAGRANGE_SCALE = wp.constant(NodeVec(lagrange_scale))
        self.ORDER_PLUS_ONE = wp.constant(self.ORDER + 1)

        self.node_type_and_type_index = self._get_node_type_and_type_index()
        self._node_lobatto_indices = self._get_node_lobatto_indices()

    @property
    def name(self) -> str:
        suffix = self._precision_suffix
        return f"Cube_S{self.ORDER}_{self.family}{suffix}"

    def _get_node_type_and_type_index(self):
        @cache.dynamic_func(suffix=self.name)
        def node_type_and_index(
            node_index_in_elt: int,
        ):
            if node_index_in_elt < 8:
                return CubeShapeFunction.VERTEX, node_index_in_elt, 0

            edge_index = (node_index_in_elt - 8) // 3
            edge_axis = node_index_in_elt - 8 - 3 * edge_index

            index_in_edge = edge_index // 4
            edge_offset = edge_index - 4 * index_in_edge

            return CubeShapeFunction.EDGE, 4 * edge_axis + edge_offset, index_in_edge

        return node_type_and_index

    # @wp.func
    # def _cube_edge_index(node_type: int, type_index: int):
    #     index_in_side = type_index // 4
    #     side_offset = type_index - 4 * index_in_side

    #     return 4 * (node_type - CubeSerendipityShapeFunctions.EDGE_X) + side_offset, index_in_side

    def _get_node_lobatto_indices(self):
        ORDER = self.ORDER

        @cache.dynamic_func(suffix=self.name)
        def node_lobatto_indices(node_type: int, type_instance: int, type_index: int):
            if node_type == CubeSerendipityShapeFunctions.VERTEX:
                return CubeSerendipityShapeFunctions._vertex_coords(type_instance) * ORDER

            axis = CubeSerendipityShapeFunctions._edge_axis(type_instance)
            local_coords = CubeSerendipityShapeFunctions._edge_coords(type_instance, type_index)

            local_indices = wp.vec3i(local_coords[0], local_coords[1] * ORDER, local_coords[2] * ORDER)

            return Grid3D._local_to_world(axis, local_indices)

        return node_lobatto_indices

    def make_node_coords_in_element(self):
        LOBATTO_COORDS = self.LOBATTO_COORDS
        CoordsType = self.CoordsType

        @cache.dynamic_func(suffix=self.name)
        def node_coords_in_element(
            node_index_in_elt: int,
        ):
            node_type, type_instance, type_index = self.node_type_and_type_index(node_index_in_elt)
            node_coords = self._node_lobatto_indices(node_type, type_instance, type_index)
            return CoordsType(
                LOBATTO_COORDS[node_coords[0]], LOBATTO_COORDS[node_coords[1]], LOBATTO_COORDS[node_coords[2]]
            )

        return node_coords_in_element

    def make_node_quadrature_weight(self):
        scalar = self.scalar_type
        ORDER = self.ORDER
        VERTEX_WEIGHT = wp.constant(scalar(1.0 / (8 * ORDER * ORDER * ORDER)))
        EDGE_WEIGHT = wp.constant(scalar((1.0 - 1.0 / (ORDER * ORDER * ORDER)) / (12 * (ORDER - 1))))

        @cache.dynamic_func(suffix=self.name)
        def node_quadrature_weight(
            node_index_in_elt: int,
        ):
            node_type, _type_instance, _type_index = self.node_type_and_type_index(node_index_in_elt)
            if node_type == CubeSerendipityShapeFunctions.VERTEX:
                return VERTEX_WEIGHT

            return EDGE_WEIGHT

        return node_quadrature_weight

    def make_trace_node_quadrature_weight(self):
        scalar = self.scalar_type
        ORDER = self.ORDER
        VERTEX_WEIGHT = wp.constant(scalar(0.25 / (ORDER * ORDER)))
        EDGE_WEIGHT = wp.constant(scalar((0.25 - 0.25 / (ORDER * ORDER)) / (ORDER - 1)))

        @cache.dynamic_func(suffix=self.name)
        def trace_node_quadrature_weight(
            node_index_in_elt: int,
        ):
            node_type, _type_instance, _type_index = self.node_type_and_type_index(node_index_in_elt)
            if node_type == CubeSerendipityShapeFunctions.VERTEX:
                return VERTEX_WEIGHT

            return EDGE_WEIGHT

        return trace_node_quadrature_weight

    def make_element_inner_weight(self):
        ORDER = self.ORDER
        ORDER_PLUS_ONE = self.ORDER_PLUS_ONE
        scalar = self.scalar_type

        LOBATTO_COORDS = self.LOBATTO_COORDS
        LAGRANGE_SCALE = self.LAGRANGE_SCALE

        DEGREE_3_SPHERE_RAD = wp.constant(scalar(2 * 0.5**2 + (0.5 - float(LOBATTO_COORDS[1])) ** 2))
        DEGREE_3_SPHERE_SCALE = scalar(1.0 / (0.75 - float(DEGREE_3_SPHERE_RAD)))

        @cache.dynamic_func(suffix=self.name)
        def element_inner_weight(
            coords: Any,
            node_index_in_elt: int,
        ):
            node_type, type_instance, type_index = self.node_type_and_type_index(node_index_in_elt)

            if node_type == CubeSerendipityShapeFunctions.VERTEX:
                node_ijk = CubeSerendipityShapeFunctions._vertex_coords(type_instance)

                cx = wp.where(node_ijk[0] == 0, scalar(1.0) - coords[0], coords[0])
                cy = wp.where(node_ijk[1] == 0, scalar(1.0) - coords[1], coords[1])
                cz = wp.where(node_ijk[2] == 0, scalar(1.0) - coords[2], coords[2])

                w = cx * cy * cz

                if wp.static(ORDER == 2):
                    w *= cx + cy + cz - scalar(3.0) + LOBATTO_COORDS[1]
                    return w * LAGRANGE_SCALE[0]
                if wp.static(ORDER == 3):
                    w *= (
                        (cx - scalar(0.5)) * (cx - scalar(0.5))
                        + (cy - scalar(0.5)) * (cy - scalar(0.5))
                        + (cz - scalar(0.5)) * (cz - scalar(0.5))
                        - DEGREE_3_SPHERE_RAD
                    )
                    return w * DEGREE_3_SPHERE_SCALE

            axis = CubeSerendipityShapeFunctions._edge_axis(type_instance)

            node_all = CubeSerendipityShapeFunctions._edge_coords(type_instance, type_index)

            local_coords = Grid3D._world_to_local(axis, coords)

            w = scalar(1.0)
            w *= wp.where(node_all[1] == 0, scalar(1.0) - local_coords[1], local_coords[1])
            w *= wp.where(node_all[2] == 0, scalar(1.0) - local_coords[2], local_coords[2])

            for k in range(ORDER_PLUS_ONE):
                if k != node_all[0]:
                    w *= local_coords[0] - LOBATTO_COORDS[k]
            w *= LAGRANGE_SCALE[node_all[0]]

            return w

        return element_inner_weight

    def make_element_inner_weight_gradient(self):
        ORDER = self.ORDER
        ORDER_PLUS_ONE = self.ORDER_PLUS_ONE
        LOBATTO_COORDS = self.LOBATTO_COORDS
        LAGRANGE_SCALE = self.LAGRANGE_SCALE
        scalar = self.scalar_type
        vec3_type = cached_vec_type(3, scalar)

        DEGREE_3_SPHERE_RAD = wp.constant(scalar(2 * 0.5**2 + (0.5 - float(LOBATTO_COORDS[1])) ** 2))
        DEGREE_3_SPHERE_SCALE = scalar(1.0 / (0.75 - float(DEGREE_3_SPHERE_RAD)))

        @cache.dynamic_func(suffix=self.name)
        def element_inner_weight_gradient(
            coords: Any,
            node_index_in_elt: int,
        ):
            node_type, type_instance, type_index = self.node_type_and_type_index(node_index_in_elt)

            if node_type == CubeSerendipityShapeFunctions.VERTEX:
                node_ijk = CubeSerendipityShapeFunctions._vertex_coords(type_instance)

                cx = wp.where(node_ijk[0] == 0, scalar(1.0) - coords[0], coords[0])
                cy = wp.where(node_ijk[1] == 0, scalar(1.0) - coords[1], coords[1])
                cz = wp.where(node_ijk[2] == 0, scalar(1.0) - coords[2], coords[2])

                gx = wp.where(node_ijk[0] == 0, scalar(-1.0), scalar(1.0))
                gy = wp.where(node_ijk[1] == 0, scalar(-1.0), scalar(1.0))
                gz = wp.where(node_ijk[2] == 0, scalar(-1.0), scalar(1.0))

                if wp.static(ORDER == 2):
                    w = cx + cy + cz - scalar(3.0) + LOBATTO_COORDS[1]
                    grad_x = cy * cz * gx * (w + cx)
                    grad_y = cz * cx * gy * (w + cy)
                    grad_z = cx * cy * gz * (w + cz)

                    return vec3_type(grad_x, grad_y, grad_z) * LAGRANGE_SCALE[0]

                if wp.static(ORDER == 3):
                    w = (
                        (cx - scalar(0.5)) * (cx - scalar(0.5))
                        + (cy - scalar(0.5)) * (cy - scalar(0.5))
                        + (cz - scalar(0.5)) * (cz - scalar(0.5))
                        - DEGREE_3_SPHERE_RAD
                    )

                    dw_dcx = scalar(2.0) * cx - scalar(1.0)
                    dw_dcy = scalar(2.0) * cy - scalar(1.0)
                    dw_dcz = scalar(2.0) * cz - scalar(1.0)
                    grad_x = cy * cz * gx * (w + dw_dcx * cx)
                    grad_y = cz * cx * gy * (w + dw_dcy * cy)
                    grad_z = cx * cy * gz * (w + dw_dcz * cz)

                    return vec3_type(grad_x, grad_y, grad_z) * DEGREE_3_SPHERE_SCALE

            axis = CubeSerendipityShapeFunctions._edge_axis(type_instance)
            node_all = CubeSerendipityShapeFunctions._edge_coords(type_instance, type_index)

            local_coords = Grid3D._world_to_local(axis, coords)

            w_long = wp.where(node_all[1] == 0, scalar(1.0) - local_coords[1], local_coords[1])
            w_lat = wp.where(node_all[2] == 0, scalar(1.0) - local_coords[2], local_coords[2])

            g_long = wp.where(node_all[1] == 0, scalar(-1.0), scalar(1.0))
            g_lat = wp.where(node_all[2] == 0, scalar(-1.0), scalar(1.0))

            w_alt = LAGRANGE_SCALE[node_all[0]]
            g_alt = scalar(0.0)
            prefix_alt = LAGRANGE_SCALE[node_all[0]]
            for k in range(ORDER_PLUS_ONE):
                if k != node_all[0]:
                    delta_alt = local_coords[0] - LOBATTO_COORDS[k]
                    w_alt *= delta_alt
                    g_alt = g_alt * delta_alt + prefix_alt
                    prefix_alt *= delta_alt

            local_grad = vec3_type(g_alt * w_long * w_lat, w_alt * g_long * w_lat, w_alt * w_long * g_lat)

            return Grid3D._local_to_world(axis, local_grad)

        return element_inner_weight_gradient

    def make_node_dual_weight(self):
        return self._make_unit_node_dual_weight()

    def element_node_tets(self):
        from warp._src.fem.utils import grid_to_tets  # noqa: PLC0415

        if self.ORDER == 2:
            element_tets = np.array(
                [
                    [0, 8, 9, 10],
                    [1, 11, 10, 15],
                    [2, 9, 14, 13],
                    [3, 15, 13, 17],
                    [4, 12, 8, 16],
                    [5, 18, 16, 11],
                    [6, 14, 12, 19],
                    [7, 19, 18, 17],
                    [16, 12, 18, 11],
                    [8, 16, 12, 11],
                    [12, 19, 18, 14],
                    [14, 19, 17, 18],
                    [10, 9, 15, 8],
                    [10, 8, 11, 15],
                    [9, 13, 15, 14],
                    [13, 14, 17, 15],
                ]
            )

            middle_hex = np.array([8, 11, 9, 15, 12, 18, 14, 17])
            middle_tets = middle_hex[grid_to_tets(1, 1, 1)]

            return np.concatenate((element_tets, middle_tets))

        raise NotImplementedError()

    def element_vtk_cells(self):
        tets = np.array(self.element_node_tets())
        cell_type = 10  # VTK_TETRA

        return tets, np.full(tets.shape[0], cell_type, dtype=np.int8)


class CubeNonConformingPolynomialShapeFunctions(ShapeFunction):
    """Non-conforming polynomial shape functions on hexahedral elements using embedded tetrahedra."""

    INTERPOLATORY = True

    # embeds the largest regular tet centered at (0.5, 0.5, 0.5) into the reference cube

    _tet_height = 2.0 / 3.0
    _tet_side = math.sqrt(3.0 / 2.0) * _tet_height
    _tet_face_height = math.sqrt(3.0) / 2.0 * _tet_side

    _tet_to_cube = np.array(
        [
            [_tet_side, _tet_side / 2.0, _tet_side / 2.0],
            [0.0, _tet_face_height, _tet_face_height / 3.0],
            [0.0, 0.0, _tet_height],
        ]
    )

    _tet_offset_np = np.array([0.5 - 0.5 * _tet_side, 0.5 - _tet_face_height / 3.0, 0.5 - 0.25 * _tet_height])

    def __init__(self, degree: int, scalar_type: type = wp.float32):
        self.scalar_type = scalar_type
        self.CoordsType = cached_coords_type(scalar_type)
        self._tet_shape = TetrahedronPolynomialShapeFunctions(degree=degree, scalar_type=scalar_type)
        self.ORDER = self._tet_shape.ORDER
        self.NODES_PER_ELEMENT = self._tet_shape.NODES_PER_ELEMENT

        self.element_node_tets = self._tet_shape.element_node_tets
        self.element_vtk_cells = self._tet_shape.element_vtk_cells

    @property
    def name(self) -> str:
        suffix = self._precision_suffix
        return f"Cube_P{self.ORDER}d{suffix}"

    def make_node_coords_in_element(self):
        node_coords_in_tet = self._tet_shape.make_node_coords_in_element()
        scalar = self.scalar_type
        vec3_type = cache.cached_vec_type(3, scalar)
        mat33_type = cache.cached_mat_type((3, 3), scalar)

        TET_TO_CUBE = wp.constant(mat33_type(self._tet_to_cube))
        TET_OFFSET = wp.constant(vec3_type(self._tet_offset_np))

        @cache.dynamic_func(suffix=self.name)
        def node_coords_in_element(
            node_index_in_elt: int,
        ):
            tet_coords = node_coords_in_tet(node_index_in_elt)
            return TET_TO_CUBE * tet_coords + TET_OFFSET

        return node_coords_in_element

    def make_node_quadrature_weight(self):
        scalar = self.scalar_type
        WEIGHT = wp.constant(scalar(1.0 / self.NODES_PER_ELEMENT))

        @cache.dynamic_func(suffix=self.name)
        def node_uniform_quadrature_weight(
            node_index_in_elt: int,
        ):
            return WEIGHT

        return node_uniform_quadrature_weight

    def make_trace_node_quadrature_weight(self):
        scalar = self.scalar_type

        # Non-conforming, zero measure on sides

        ZERO = wp.constant(scalar(0.0))

        @cache.dynamic_func(suffix=self.name)
        def zero(node_index_in_elt: int):
            return ZERO

        return zero

    def make_element_inner_weight(self):
        tet_inner_weight = self._tet_shape.make_element_inner_weight()
        scalar = self.scalar_type
        vec3_type = cache.cached_vec_type(3, scalar)
        mat33_type = cache.cached_mat_type((3, 3), scalar)

        CUBE_TO_TET = wp.constant(mat33_type(np.linalg.inv(self._tet_to_cube)))
        TET_OFFSET = wp.constant(vec3_type(self._tet_offset_np))

        @cache.dynamic_func(suffix=self.name)
        def element_inner_weight(
            coords: Any,
            node_index_in_elt: int,
        ):
            tet_coords = CUBE_TO_TET * (coords - TET_OFFSET)

            return tet_inner_weight(tet_coords, node_index_in_elt)

        return element_inner_weight

    def make_element_inner_weight_gradient(self):
        tet_inner_weight_gradient = self._tet_shape.make_element_inner_weight_gradient()
        scalar = self.scalar_type
        vec3_type = cache.cached_vec_type(3, scalar)
        mat33_type = cache.cached_mat_type((3, 3), scalar)

        CUBE_TO_TET = wp.constant(mat33_type(np.linalg.inv(self._tet_to_cube)))
        TET_OFFSET = wp.constant(vec3_type(self._tet_offset_np))

        @cache.dynamic_func(suffix=self.name)
        def element_inner_weight_gradient(
            coords: Any,
            node_index_in_elt: int,
        ):
            tet_coords = CUBE_TO_TET * (coords - TET_OFFSET)
            grad = tet_inner_weight_gradient(tet_coords, node_index_in_elt)
            return wp.transpose(CUBE_TO_TET) * grad

        return element_inner_weight_gradient

    def make_node_dual_weight(self):
        return self._make_unit_node_dual_weight()


class CubeNedelecFirstKindShapeFunctions(CubeShapeFunction):
    """Nédélec first-kind (edge) shape functions on hexahedral elements for H(curl) spaces."""

    value = ShapeFunction.Value.CovariantVector

    def __init__(self, degree: int, scalar_type: type = wp.float32):
        self.scalar_type = scalar_type
        self.CoordsType = cached_coords_type(scalar_type)
        if degree != 1:
            raise NotImplementedError("Only linear Nédélec implemented right now")

        self.ORDER = wp.constant(degree)
        self.NODES_PER_ELEMENT = wp.constant(12)
        self.NODES_PER_SIDE = wp.constant(4)

        self.VERTEX_NODE_COUNT = wp.constant(0)
        self.EDGE_NODE_COUNT = wp.constant(1)
        self.FACE_NODE_COUNT = wp.constant(0)
        self.INTERIOR_NODE_COUNT = wp.constant(0)

        self.node_type_and_type_index = self._get_node_type_and_type_index()

    @property
    def name(self) -> str:
        suffix = self._precision_suffix
        return f"CubeN1_{self.ORDER}{suffix}"

    def _get_node_type_and_type_index(self):
        @cache.dynamic_func(suffix=self.name)
        def node_type_and_index(
            node_index_in_elt: int,
        ):
            return CubeShapeFunction.EDGE, node_index_in_elt, 0

        return node_type_and_index

    def make_node_coords_in_element(self):
        CoordsType = self.CoordsType
        scalar = self.scalar_type

        @cache.dynamic_func(suffix=self.name)
        def node_coords_in_element(
            node_index_in_elt: int,
        ):
            _node_type, type_instance, type_index = self.node_type_and_type_index(node_index_in_elt)
            axis = CubeShapeFunction._edge_axis(type_instance)
            local_indices = CubeShapeFunction._edge_coords(type_instance, type_index)

            local_coords = CoordsType(scalar(0.5), scalar(local_indices[1]), scalar(local_indices[2]))
            return Grid3D._local_to_world(axis, local_coords)

        return node_coords_in_element

    def make_node_quadrature_weight(self):
        scalar = self.scalar_type
        WEIGHT = wp.constant(scalar(1.0 / self.NODES_PER_ELEMENT))

        @cache.dynamic_func(suffix=self.name)
        def node_quadrature_weight(node_index_in_element: int):
            return WEIGHT

        return node_quadrature_weight

    def make_trace_node_quadrature_weight(self):
        scalar = self.scalar_type
        WEIGHT = wp.constant(scalar(1.0 / self.NODES_PER_SIDE))

        @cache.dynamic_func(suffix=self.name)
        def trace_node_quadrature_weight(node_index_in_element: int):
            return WEIGHT

        return trace_node_quadrature_weight

    def make_element_inner_weight(self):
        scalar = self.scalar_type
        vec3_type = cached_vec_type(3, scalar)

        @cache.dynamic_func(suffix=self.name)
        def element_inner_weight(
            coords: Any,
            node_index_in_elt: int,
        ):
            _node_type, type_instance, type_index = self.node_type_and_type_index(node_index_in_elt)

            axis = CubeShapeFunction._edge_axis(type_instance)

            local_coords = Grid3D._world_to_local(axis, coords)
            edge_coords = CubeShapeFunction._edge_coords(type_instance, type_index)

            a1 = scalar(2 * edge_coords[1] - 1)
            a2 = scalar(2 * edge_coords[2] - 1)
            b1 = scalar(1 - edge_coords[1])
            b2 = scalar(1 - edge_coords[2])

            local_w = vec3_type((b1 + a1 * local_coords[1]) * (b2 + a2 * local_coords[2]), scalar(0.0), scalar(0.0))
            return Grid3D._local_to_world(axis, local_w)

        return element_inner_weight

    def make_element_inner_weight_gradient(self):
        scalar = self.scalar_type
        vec3_type = cached_vec_type(3, scalar)
        mat33_type = cache.cached_mat_type((3, 3), scalar)

        @cache.dynamic_func(suffix=self.name)
        def element_inner_weight_gradient(
            coords: Any,
            node_index_in_elt: int,
        ):
            _node_type, type_instance, type_index = self.node_type_and_type_index(node_index_in_elt)

            axis = CubeShapeFunction._edge_axis(type_instance)

            local_coords = Grid3D._world_to_local(axis, coords)
            edge_coords = CubeShapeFunction._edge_coords(type_instance, type_index)

            a1 = scalar(2 * edge_coords[1] - 1)
            a2 = scalar(2 * edge_coords[2] - 1)
            b1 = scalar(1 - edge_coords[1])
            b2 = scalar(1 - edge_coords[2])

            local_gw = Grid3D._local_to_world(
                axis, vec3_type(scalar(0.0), a1 * (b2 + a2 * local_coords[2]), (b1 + a1 * local_coords[1]) * a2)
            )

            grad = mat33_type(scalar(0.0))
            grad[axis] = local_gw
            return grad

        return element_inner_weight_gradient

    def make_node_dual_weight(self):
        basis_element = type_basis_element(cached_vec_type(3, self.scalar_type))

        # The node weight at the node is the unit edge tangent, which is also its dual
        @cache.dynamic_func(suffix=self.name)
        def node_dual_weight(node_index_in_elt: int):
            _node_type, type_instance, _type_index = self.node_type_and_type_index(node_index_in_elt)
            return basis_element(CubeShapeFunction._edge_axis(type_instance))

        return node_dual_weight


class CubeRaviartThomasShapeFunctions(CubeShapeFunction):
    """Raviart-Thomas (face) shape functions on hexahedral elements for H(div) spaces."""

    value = ShapeFunction.Value.ContravariantVector

    def __init__(self, degree: int, scalar_type: type = wp.float32):
        self.scalar_type = scalar_type
        self.CoordsType = cached_coords_type(scalar_type)
        if degree != 1:
            raise NotImplementedError("Only linear Raviart Thomas implemented right now")

        self.ORDER = wp.constant(degree)
        self.NODES_PER_ELEMENT = wp.constant(6)
        self.NODES_PER_SIDE = wp.constant(1)

        self.VERTEX_NODE_COUNT = wp.constant(0)
        self.EDGE_NODE_COUNT = wp.constant(0)
        self.FACE_NODE_COUNT = wp.constant(1)
        self.INTERIOR_NODE_COUNT = wp.constant(0)

        self.node_type_and_type_index = self._get_node_type_and_type_index()

    @property
    def name(self) -> str:
        suffix = self._precision_suffix
        return f"CubeRT_{self.ORDER}{suffix}"

    def _get_node_type_and_type_index(self):
        @cache.dynamic_func(suffix=self.name)
        def node_type_and_index(
            node_index_in_elt: int,
        ):
            return CubeShapeFunction.FACE, node_index_in_elt, 0

        return node_type_and_index

    def make_node_coords_in_element(self):
        CoordsType = self.CoordsType
        scalar = self.scalar_type

        @cache.dynamic_func(suffix=self.name)
        def node_coords_in_element(
            node_index_in_elt: int,
        ):
            _node_type, type_instance, _type_index = self.node_type_and_type_index(node_index_in_elt)
            axis = CubeShapeFunction._face_axis(type_instance)
            offset = CubeShapeFunction._face_offset(type_instance)

            coords = CoordsType(scalar(0.5))
            coords[axis] = scalar(offset)
            return coords

        return node_coords_in_element

    def make_node_quadrature_weight(self):
        scalar = self.scalar_type
        WEIGHT = wp.constant(scalar(1.0 / self.NODES_PER_ELEMENT))

        @cache.dynamic_func(suffix=self.name)
        def node_quadrature_weight(node_index_in_element: int):
            return WEIGHT

        return node_quadrature_weight

    def make_trace_node_quadrature_weight(self):
        scalar = self.scalar_type
        WEIGHT = wp.constant(scalar(1.0 / self.NODES_PER_SIDE))

        @cache.dynamic_func(suffix=self.name)
        def trace_node_quadrature_weight(node_index_in_element: int):
            return WEIGHT

        return trace_node_quadrature_weight

    def make_element_inner_weight(self):
        scalar = self.scalar_type
        vec3_type = cached_vec_type(3, scalar)

        @cache.dynamic_func(suffix=self.name)
        def element_inner_weight(
            coords: Any,
            node_index_in_elt: int,
        ):
            _node_type, type_instance, _type_index = self.node_type_and_type_index(node_index_in_elt)

            axis = CubeShapeFunction._face_axis(type_instance)
            offset = CubeShapeFunction._face_offset(type_instance)

            a = scalar(2 * offset - 1)
            b = scalar(1 - offset)

            w = vec3_type(scalar(0.0))
            w[axis] = b + a * coords[axis]

            return w

        return element_inner_weight

    def make_element_inner_weight_gradient(self):
        scalar = self.scalar_type
        mat33_type = cache.cached_mat_type((3, 3), scalar)

        @cache.dynamic_func(suffix=self.name)
        def element_inner_weight_gradient(
            coords: Any,
            node_index_in_elt: int,
        ):
            _node_type, type_instance, _type_index = self.node_type_and_type_index(node_index_in_elt)

            axis = CubeShapeFunction._face_axis(type_instance)
            offset = CubeShapeFunction._face_offset(type_instance)

            a = scalar(2 * offset - 1)
            grad = mat33_type(scalar(0.0))
            grad[axis, axis] = a

            return grad

        return element_inner_weight_gradient

    def make_node_dual_weight(self):
        basis_element = type_basis_element(cached_vec_type(3, self.scalar_type))

        # The node weight at the node is the unit face normal, which is also its dual
        @cache.dynamic_func(suffix=self.name)
        def node_dual_weight(node_index_in_elt: int):
            _node_type, type_instance, _type_index = self.node_type_and_type_index(node_index_in_elt)
            return basis_element(CubeShapeFunction._face_axis(type_instance))

        return node_dual_weight


class CubeBSplineShapeFunctions(CubeShapeFunction):
    def __init__(self, degree: int, scalar_type: type = wp.float32):
        self.scalar_type = scalar_type
        self.CoordsType = cached_coords_type(scalar_type)
        if degree < 1 or degree > 3:
            raise ValueError("Only degrees 1, 2, and 3 are supported")

        self.ORDER = wp.constant(degree)

        self.PADDING = wp.constant(degree // 2)
        self.NODES_PER_DIM = wp.constant(2 * self.PADDING + 2)

        self.NODES_PER_ELEMENT = wp.constant(self.NODES_PER_DIM**3)
        self.NODES_PER_SIDE = wp.constant(4)

        self._node_ijk = self._make_node_ijk()

    @property
    def name(self) -> str:
        suffix = self._precision_suffix
        return f"CubeBSpline{self.ORDER}{suffix}"

    def _make_node_ijk(self):
        NODES_PER_DIM = self.NODES_PER_DIM
        PADDING = self.PADDING

        def node_ijk(
            node_index_in_elt: int,
        ):
            node_i = node_index_in_elt // (NODES_PER_DIM * NODES_PER_DIM)
            node_jk = node_index_in_elt - NODES_PER_DIM * NODES_PER_DIM * node_i
            node_j = node_jk // NODES_PER_DIM
            node_k = node_jk - NODES_PER_DIM * node_j
            return node_i - PADDING, node_j - PADDING, node_k - PADDING

        return cache.get_func(node_ijk, self.name)

    def make_node_coords_in_element(self):
        @cache.dynamic_func(suffix=self.name)
        def node_coords_in_element(
            node_index_in_elt: int,
        ):
            node_i, node_j, node_k = self._node_ijk(node_index_in_elt)
            return self.CoordsType(self.scalar_type(node_i), self.scalar_type(node_j), self.scalar_type(node_k))

        return node_coords_in_element

    def make_node_quadrature_weight(self):
        scalar = self.scalar_type
        WEIGHT = wp.constant(scalar(1.0 / self.NODES_PER_DIM**3))

        def node_quadrature_weight(
            node_index_in_elt: int,
        ):
            return WEIGHT

        return cache.get_func(node_quadrature_weight, self.name)

    def make_trace_node_quadrature_weight(self):
        scalar = self.scalar_type
        WEIGHT = wp.constant(scalar(1.0 / self.NODES_PER_DIM**2))

        def node_quadrature_weight(
            node_index_in_elt: int,
        ):
            return WEIGHT

        return cache.get_func(node_quadrature_weight, self.name)

    @wp.func
    def _linear_bspline_weight(x: float):
        a = wp.abs(x)
        return 1.0 - a

    @wp.func
    def _linear_bspline_weight(x: wp.float64):
        a = wp.abs(x)
        return wp.float64(1.0) - a

    @wp.func
    def _quadratic_bspline_weight(x: float):
        a = wp.abs(x)
        return wp.where(a < 0.5, 0.75 - a * a, wp.where(a < 1.5, 0.5 * (1.5 - a) * (1.5 - a), 0.0))

    @wp.func
    def _quadratic_bspline_weight(x: wp.float64):
        a = wp.abs(x)
        return wp.where(
            a < wp.float64(0.5),
            wp.float64(0.75) - a * a,
            wp.where(
                a < wp.float64(1.5), wp.float64(0.5) * (wp.float64(1.5) - a) * (wp.float64(1.5) - a), wp.float64(0.0)
            ),
        )

    @wp.func
    def _cubic_bspline_weight(x: float):
        a = wp.abs(x)
        return wp.where(
            a < 1.0,
            (0.5 * a - 1.0) * a * a + wp.static(2.0 / 3.0),
            wp.where(a < 2.0, (2.0 - a) * (2.0 - a) * (2.0 - a) / 6.0, 0.0),
        )

    @wp.func
    def _cubic_bspline_weight(x: wp.float64):
        a = wp.abs(x)
        return wp.where(
            a < wp.float64(1.0),
            (wp.float64(0.5) * a - wp.float64(1.0)) * a * a + wp.float64(wp.static(2.0 / 3.0)),
            wp.where(
                a < wp.float64(2.0),
                (wp.float64(2.0) - a) * (wp.float64(2.0) - a) * (wp.float64(2.0) - a) / wp.float64(6.0),
                wp.float64(0.0),
            ),
        )

    @wp.func
    def _linear_bspline_weight_gradient(x: float):
        return -wp.sign(x)

    @wp.func
    def _linear_bspline_weight_gradient(x: wp.float64):
        return -wp.sign(x)

    @wp.func
    def _quadratic_bspline_weight_gradient(x: float):
        a = wp.abs(x)
        return -wp.sign(x) * wp.where(a < 0.5, 2.0 * a, wp.where(a < 1.5, 1.5 - a, 0.0))

    @wp.func
    def _quadratic_bspline_weight_gradient(x: wp.float64):
        a = wp.abs(x)
        return -wp.sign(x) * wp.where(
            a < wp.float64(0.5),
            wp.float64(2.0) * a,
            wp.where(a < wp.float64(1.5), wp.float64(1.5) - a, wp.float64(0.0)),
        )

    @wp.func
    def _cubic_bspline_weight_gradient(x: float):
        a = wp.abs(x)
        return -wp.sign(x) * wp.where(a < 1.0, (2.0 - 1.5 * a) * a, wp.where(a < 2.0, 0.5 * (2.0 - a) * (2.0 - a), 0.0))

    @wp.func
    def _cubic_bspline_weight_gradient(x: wp.float64):
        a = wp.abs(x)
        return -wp.sign(x) * wp.where(
            a < wp.float64(1.0),
            (wp.float64(2.0) - wp.float64(1.5) * a) * a,
            wp.where(
                a < wp.float64(2.0), wp.float64(0.5) * (wp.float64(2.0) - a) * (wp.float64(2.0) - a), wp.float64(0.0)
            ),
        )

    def make_element_inner_weight(self):
        if self.ORDER == 1:
            weight_fn = CubeBSplineShapeFunctions._linear_bspline_weight
        elif self.ORDER == 2:
            weight_fn = CubeBSplineShapeFunctions._quadratic_bspline_weight
        elif self.ORDER == 3:
            weight_fn = CubeBSplineShapeFunctions._cubic_bspline_weight

        node_coords_in_element = self.make_node_coords_in_element()

        def element_inner_weight(
            coords: Any,
            node_index_in_elt: int,
        ):
            node_coords = node_coords_in_element(node_index_in_elt)
            node_delta = coords - node_coords

            wx = weight_fn(node_delta[0])
            wy = weight_fn(node_delta[1])
            wz = weight_fn(node_delta[2])
            return wx * wy * wz

        return cache.get_func(element_inner_weight, self.name)

    def make_element_inner_weight_gradient(self):
        if self.ORDER == 1:
            weight_fn = CubeBSplineShapeFunctions._linear_bspline_weight
            weight_gradient_fn = CubeBSplineShapeFunctions._linear_bspline_weight_gradient
        elif self.ORDER == 2:
            weight_fn = CubeBSplineShapeFunctions._quadratic_bspline_weight
            weight_gradient_fn = CubeBSplineShapeFunctions._quadratic_bspline_weight_gradient
        elif self.ORDER == 3:
            weight_fn = CubeBSplineShapeFunctions._cubic_bspline_weight
            weight_gradient_fn = CubeBSplineShapeFunctions._cubic_bspline_weight_gradient

        node_coords_in_element = self.make_node_coords_in_element()

        def element_inner_weight_gradient(
            coords: Any,
            node_index_in_elt: int,
        ):
            node_coords = node_coords_in_element(node_index_in_elt)
            node_delta = coords - node_coords

            wx = weight_fn(node_delta[0])
            wy = weight_fn(node_delta[1])
            wz = weight_fn(node_delta[2])

            dx = weight_gradient_fn(node_delta[0])
            dy = weight_gradient_fn(node_delta[1])
            dz = weight_gradient_fn(node_delta[2])

            return self.CoordsType(dx * wy * wz, dy * wz * wx, dz * wx * wy)

        return cache.get_func(element_inner_weight_gradient, self.name)

    def make_node_dual_weight(self):
        # B-splines do not interpolate node values, but using node values as dofs still reproduces linear fields
        return self._make_unit_node_dual_weight()

    def element_node_hexes(self):
        from warp._src.fem.utils import grid_to_hexes  # noqa: PLC0415

        whole_elt_hexes = grid_to_hexes(self.NODES_PER_DIM - 1, self.NODES_PER_DIM - 1, self.NODES_PER_DIM - 1)
        center_hex = whole_elt_hexes[whole_elt_hexes.shape[0] // 2]
        return center_hex[np.newaxis, :]

    def element_vtk_cells(self):
        hexes = np.array(self.element_node_hexes())
        cell_type = 12  # VTK_HEXAHEDRON

        return hexes, np.full(hexes.shape[0], cell_type, dtype=np.int8)
