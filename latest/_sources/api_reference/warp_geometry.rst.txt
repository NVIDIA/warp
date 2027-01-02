warp.geometry
=============

.. automodule:: warp.geometry
   :no-members:

.. currentmodule:: warp.geometry

Python API
----------

.. autosummary::
   :nosignatures:
   :toctree: _generated

   IsoSurfaceBase
   IsoSurfaceMarchingCubes
   IsoSurfaceNets
   MeshSample
   MeshSamplerPoissonDisk
   MeshSamplerUniform
   MeshSamplerUniformArg
   OBBMeasureType
   SweptVolumeSignMode
   delaunay_edge_flip
   lipschitz_octree
   mesh_sample_poisson_disk
   mesh_sample_uniform
   oriented_bounding_box
   oriented_bounding_boxes
   sparse_marching_cubes
   sparse_marching_cubes_from_cells
   swept_volume_bounds
   swept_volume_field
   swept_volume_mesh
   tri_tri_adjacency

Kernel API
----------

.. autosummary::
   :nosignatures:
   :toctree: _generated

   SegmentFeature
   TriangleFeature
   closest_point_point_tri
   closest_point_seg_seg
   closest_point_seg_tri
   draw_sample
   embed_sample
   find_triangle_neighbor_edge_index
   intersect_aabb_aabb
   intersect_seg_aabb
   intersect_seg_tri
   intersect_tri_aabb
   intersect_tri_tri
   intersect_tri_tri_self
   mesh_query_point_sign_normal_with_topology
   pseudonormal_sign
   super_fibonacci
   swept_volume_sdf
