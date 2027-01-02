# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Geometry processing operations.

This module provides functions to process 2D and 3D geometry and their
associated topological data structures (e.g., meshes), GPU-accelerated
isosurface extraction, and surface sampling.

Dense-grid isosurface backends take a 3-D ``wp.float32`` field sampled at grid
nodes and share the :class:`IsoSurfaceBase` interface, so they can be swapped
without changing calling code: :class:`IsoSurfaceMarchingCubes` produces
triangles, and :class:`IsoSurfaceNets` produces triangles or quads.

Sparse extraction skips the dense grid entirely. :func:`sparse_marching_cubes`
takes an implicit function and builds a Lipschitz octree around the level set,
so cost scales with surface area rather than volume. :func:`lipschitz_octree`
and :func:`sparse_marching_cubes_from_cells` expose its two stages separately.

The Python API includes array-level functions, such as :func:`swept_volume_mesh`,
that launch kernels over a whole mesh or grid. The kernel API includes Warp
functions, such as :func:`swept_volume_sdf`, that evaluate a single point and may
be called from your own :func:`warp.kernel` definitions and other Warp functions.

Surface sampling draws points on triangle meshes, either uniformly by area
(:func:`mesh_sample_uniform`, :class:`MeshSamplerUniform`) or as Poisson-disk
blue-noise sets (:func:`mesh_sample_poisson_disk`, :class:`MeshSamplerPoissonDisk`).

Usage:
    This module must be explicitly imported::

        import warp.geometry
"""

# isort: skip_file

# category: Python API

from warp._src.geometry.iso_surface import IsoSurfaceBase as IsoSurfaceBase
from warp._src.geometry.marching_cubes import IsoSurfaceMarchingCubes as IsoSurfaceMarchingCubes
from warp._src.geometry.surface_nets import IsoSurfaceNets as IsoSurfaceNets
from warp._src.geometry.sparse_marching_cubes import (
    lipschitz_octree as lipschitz_octree,
    sparse_marching_cubes as sparse_marching_cubes,
    sparse_marching_cubes_from_cells as sparse_marching_cubes_from_cells,
)
from warp._src.geometry import OBBMeasureType as OBBMeasureType
from warp._src.geometry import oriented_bounding_box as oriented_bounding_box
from warp._src.geometry import oriented_bounding_boxes as oriented_bounding_boxes
from warp._src.geometry import SweptVolumeSignMode as SweptVolumeSignMode
from warp._src.geometry import delaunay_edge_flip as delaunay_edge_flip
from warp._src.geometry import swept_volume_bounds as swept_volume_bounds
from warp._src.geometry import swept_volume_field as swept_volume_field
from warp._src.geometry import swept_volume_mesh as swept_volume_mesh

# Don't expose these quite yet in case we want to change the naming conventions.
# from warp._src.geometry import in_circle as in_circle
# from warp._src.geometry import signed_area as signed_area
from warp._src.geometry import tri_tri_adjacency as tri_tri_adjacency

from warp._src.geometry import MeshSample as MeshSample
from warp._src.geometry import MeshSamplerPoissonDisk as MeshSamplerPoissonDisk
from warp._src.geometry import MeshSamplerUniform as MeshSamplerUniform
from warp._src.geometry import MeshSamplerUniformArg as MeshSamplerUniformArg
from warp._src.geometry import mesh_sample_poisson_disk as mesh_sample_poisson_disk
from warp._src.geometry import mesh_sample_uniform as mesh_sample_uniform

# category: Kernel API

from warp._src.geometry.closest import SegmentFeature as SegmentFeature
from warp._src.geometry.closest import TriangleFeature as TriangleFeature
from warp._src.geometry.closest import closest_point_point_tri as closest_point_point_tri

from warp._src.geometry.closest import closest_point_seg_seg as closest_point_seg_seg
from warp._src.geometry.closest import closest_point_seg_tri as closest_point_seg_tri

from warp._src.geometry import find_triangle_neighbor_edge_index as find_triangle_neighbor_edge_index
from warp._src.geometry.intersect import intersect_aabb_aabb as intersect_aabb_aabb
from warp._src.geometry.intersect import intersect_seg_aabb as intersect_seg_aabb
from warp._src.geometry.intersect import intersect_seg_tri as intersect_seg_tri
from warp._src.geometry.intersect import intersect_tri_aabb as intersect_tri_aabb
from warp._src.geometry.intersect import intersect_tri_tri as intersect_tri_tri
from warp._src.geometry.intersect import intersect_tri_tri_self as intersect_tri_tri_self
from warp._src.geometry import super_fibonacci as super_fibonacci
from warp._src.geometry import swept_volume_sdf as swept_volume_sdf

from warp._src.geometry.pseudonormal import pseudonormal_sign as pseudonormal_sign
from warp._src.geometry.pseudonormal import (
    mesh_query_point_sign_normal_with_topology as mesh_query_point_sign_normal_with_topology,
)
from warp._src.geometry import draw_sample as draw_sample
from warp._src.geometry import embed_sample as embed_sample
