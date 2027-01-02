# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

import warp as wp
from warp._src.types import type_repr
from warp._src.utils import array_scan, array_scan_temp_storage_size, radix_sort_pairs

if TYPE_CHECKING:
    from warp._src.context import Device, DeviceLike


def _scan_storage(count: int, dtype: type, device: DeviceLike) -> wp.array | None:
    """Return temporary storage for an ``array_scan`` of ``count`` elements, or ``None`` on CPU."""
    size = array_scan_temp_storage_size(count, dtype, device=device)
    return wp.empty(size, dtype=wp.uint8, device=device) if size > 0 else None


##########################################################################
## Device functions and structs (reusable within kernels)
##
## These are **first-class** citizens: they operate on a single sample and
## may be called from within your own ``@wp.kernel`` definitions.
##########################################################################


@wp.struct
class MeshSample:
    """A point sampled on a triangle mesh, expressed as a face and barycentric coordinates.

    Recover the world-space position with :func:`embed_sample`.
    """

    face: wp.int32
    """Index of the sampled triangle (a face of the mesh)."""

    uv: wp.vec2
    """Barycentric coordinates ``(u, v)`` of the sample within :attr:`face`: the weights of
    the face's first and second vertices, with ``1 - u - v`` on the third. This matches
    :func:`warp.mesh_eval_position`."""


@wp.struct
class MeshSamplerUniformArg:
    """Kernel argument holding the data of a :class:`MeshSamplerUniform`, passed to :func:`draw_sample`.

    It bundles the mesh vertices and triangle indices with the cumulative area
    distribution needed to pick a triangle with probability proportional to its
    area. Obtain an instance from :attr:`MeshSamplerUniform.arg` and pass it as a
    kernel argument.
    """

    vertices: wp.array[wp.vec3]
    """Vertex positions of the mesh being sampled."""

    indices: wp.array2d[wp.int32]
    """Triangle vertex indices of the mesh, with shape ``(num_triangles, 3)``."""

    cdf: wp.array[wp.float64]
    """Normalized cumulative distribution over triangle areas, ending at ``1``."""


@wp.func
def embed_sample(vertices: wp.array[wp.vec3], indices: wp.array2d[wp.int32], sample: MeshSample) -> wp.vec3:
    """Return the 3D position of a sample on a triangle mesh.

    A sample is an intrinsic location on the surface, a face plus barycentric
    coordinates. This maps it to where that point lies in space for the given
    vertex positions, so samples drawn once can follow a mesh whose vertices
    move. The barycentric convention matches :func:`warp.mesh_eval_position`, so
    a sample's ``face`` and ``uv`` can also be passed to the mesh builtins of a
    :class:`warp.Mesh` built from the same vertices and indices.

    Gradients propagate to ``vertices`` and to the barycentric coordinates of
    ``sample``.

    Args:
        vertices: Vertex positions of the mesh.
        indices: Triangle vertex indices of the mesh with shape
            ``(num_triangles, 3)``, such as :attr:`MeshSamplerUniform.indices`
            or :attr:`MeshSamplerPoissonDisk.indices`.
        sample: Sample to evaluate, holding a face index and barycentric coordinates.

    Returns:
        The position of ``sample`` on the surface for the vertex positions in
        ``vertices``.
    """
    p0 = vertices[indices[sample.face, 0]]
    p1 = vertices[indices[sample.face, 1]]
    p2 = vertices[indices[sample.face, 2]]
    u = sample.uv[0]
    v = sample.uv[1]
    # Same convention as wp.mesh_eval_position().
    return p0 * u + p1 * v + p2 * (1.0 - u - v)


@wp.func
def curvature_corrected_distance(p1: wp.vec3, n1: wp.vec3, p2: wp.vec3, n2: wp.vec3) -> wp.float32:
    """Approximate the geodesic (on-surface) distance between two surface points.

    This is *not* a true geodesic (no mesh connectivity or shortest-path solve);
    it corrects the Euclidean chord by the amount the surface normal turns between
    the two points, using the fast normal-based estimate of Bowers et al.
    (SIGGRAPH Asia 2010). It needs only the two points and their unit surface
    normals, and integrates the differential arc length of a curve whose normal
    turns linearly from ``n1`` to ``n2`` along the connecting direction. The
    estimate is never smaller than the Euclidean distance, equals it on a flat
    region (``n1 == n2``), and is *exact* on a sphere -- but it models the surface
    between the points as a single constant-curvature arc, so it is only reliable
    when the points are close relative to the surface's curvature (the regime the
    Poisson-disk conflict test uses it in).

    Args:
        p1: First surface point.
        n1: Unit surface normal at ``p1``.
        p2: Second surface point.
        n2: Unit surface normal at ``p2``.

    Returns:
        The approximate geodesic distance ``dg >= ||p2 - p1||``.
    """
    d = p2 - p1
    de = wp.length(d)
    if de == 0.0:
        return 0.0
    v = d / de
    c1 = wp.clamp(wp.dot(n1, v), -1.0, 1.0)
    c2 = wp.clamp(wp.dot(n2, v), -1.0, 1.0)
    denom = c1 - c2
    if wp.abs(denom) < 1.0e-6:
        # Limit c2 -> c1: dg = de / sqrt(1 - c1^2). Guard the near-fold case where
        # the normal aligns with the connecting direction (distance -> large).
        s = wp.max(1.0 - c1 * c1, 1.0e-12)
        return de / wp.sqrt(s)
    return de * (wp.asin(c1) - wp.asin(c2)) / denom


# Scale that places the second ``randf`` draw (a multiple of 2**-24 in [0, 1)) below the
# 24 bits of the first. One draw alone resolves the cumulative distribution only to 2**-24.
_FACE_RANDOM_LOW_SCALE = wp.constant(wp.float64(5.9604644775390625e-8))  # 2**-24


@wp.func
def draw_sample(state: wp.uint32, sampler: MeshSamplerUniformArg) -> MeshSample:
    """Draw one point uniformly over the surface of a mesh.

    A triangle is chosen with probability proportional to its area via a binary
    search of the cumulative distribution in ``sampler``, then a point is drawn
    uniformly within that triangle. Callable from within a :func:`warp.kernel`.

    The caller's ``state`` is left unchanged, so calling this function again with
    the same ``state`` returns the same sample. To draw several independent
    samples, offset ``state`` by one per draw, for example ``state + wp.uint32(i)``
    for the ``i``-th draw. Offset it the same way before a random built-in such as
    :func:`warp.randf` draws from it; otherwise the built-in returns the random
    number that selected the triangle.

    Both random numbers that select the triangle are derived from the 32-bit
    ``state``, so a triangle holding a fraction ``p`` of the total area is
    selected by about ``p * 2**32`` of the possible states. The relative error
    of that count is typically below ``2**-28 / p``, which is
    ``num_triangles * 2**-28`` for equal-area triangles: about 0.4% for a
    million triangles. Triangles holding less than about ``2**-28`` of the
    total area may never be selected.

    Args:
        state: Random number generator state, for example from
            :func:`warp.rand_init`.
        sampler: Sampler data, :attr:`MeshSamplerUniform.arg` passed as a kernel
            argument.

    Returns:
        The sampled :class:`MeshSample` (a triangle index and barycentrics).
    """
    # ``state`` is passed by value, so the draws below advance only this
    # function's copy of it.
    high = wp.randf(state)
    low = wp.randf(state)
    r = wp.float64(high) + wp.float64(low) * _FACE_RANDOM_LOW_SCALE

    num_faces = sampler.cdf.shape[0]
    face = wp.lower_bound(sampler.cdf, r)
    # Triangle ``i`` owns the half-open interval ``[cdf[i - 1], cdf[i])``, so a draw
    # exactly on a CDF value belongs to the next triangle. This also skips any
    # zero-area triangles, whose CDF value equals their predecessor's.
    while face < num_faces - 1 and sampler.cdf[face] <= r:
        face += 1

    sample = MeshSample()
    sample.face = wp.min(face, num_faces - 1)
    sample.uv = wp.sample_triangle(state)
    return sample


# register API functions so they appear in the documentation

wp._src.context.register_api_function(
    embed_sample,
    module="warp.geometry",
    differentiable=True,
)
wp._src.context.register_api_function(
    draw_sample,
    module="warp.geometry",
    differentiable=False,
)


##########################################################################
## Array-level operations and the host-side sampler
##########################################################################


# Codes written to the device-side error flag. The highest code wins when several are
# raised, so root causes (invalid areas) outrank their consequences (a bad total).
_ERROR_NONE = 0
_ERROR_GRID_AXES = 1
_ERROR_GRID_CELLS = 2
_ERROR_ZERO_AREA = 3
_ERROR_INVALID_AREAS = 4
_ERROR_INVALID_VERTICES = 5
_ERROR_INDEX_RANGE = 6


@wp.kernel(enable_backward=False)
def _check_indices_kernel(
    indices: wp.array2d[wp.int32],
    num_vertices: wp.int32,
    out_error: wp.array[wp.int32],
):
    tri, corner = wp.tid()
    index = indices[tri, corner]
    if index < 0 or index >= num_vertices:
        wp.atomic_max(out_error, 0, 6)  # _ERROR_INDEX_RANGE


@wp.kernel(enable_backward=False)
def _triangle_areas_kernel(
    points: wp.array[wp.vec3],
    indices: wp.array2d[wp.int32],
    out_areas: wp.array[wp.float64],
    out_error: wp.array[wp.int32],
):
    tri = wp.tid()
    v0 = points[indices[tri, 0]]
    v1 = points[indices[tri, 1]]
    v2 = points[indices[tri, 2]]
    area = 0.5 * wp.length(wp.cross(v1 - v0, v2 - v0))
    if not wp.isfinite(area):
        wp.atomic_max(out_error, 0, 4)  # _ERROR_INVALID_AREAS
    out_areas[tri] = wp.float64(area)


@wp.kernel(enable_backward=False)
def _convert_areas_kernel(
    vertices: wp.array[wp.vec3],
    indices: wp.array2d[wp.int32],
    areas: wp.array[wp.float32],
    out_areas: wp.array[wp.float64],
    out_error: wp.array[wp.int32],
):
    # Supplied areas say nothing about the vertices, so check those as well: a computed
    # area is non-finite when a vertex is, but a supplied one stays valid.
    tri = wp.tid()
    for corner in range(3):
        if not wp.isfinite(vertices[indices[tri, corner]]):
            wp.atomic_max(out_error, 0, 5)  # _ERROR_INVALID_VERTICES
    area = areas[tri]
    if area < 0.0 or not wp.isfinite(area):
        wp.atomic_max(out_error, 0, 4)  # _ERROR_INVALID_AREAS
    out_areas[tri] = wp.float64(area)


@wp.kernel(enable_backward=False)
def _normalize_cdf_kernel(
    cumulative: wp.array[wp.float64],
    out_cdf: wp.array[wp.float64],
    out_error: wp.array[wp.int32],
):
    tri = wp.tid()
    total = cumulative[cumulative.shape[0] - 1]
    if total > wp.float64(0.0) and wp.isfinite(total):
        out_cdf[tri] = cumulative[tri] / total
    else:
        out_cdf[tri] = wp.float64(1.0)
        wp.atomic_max(out_error, 0, 3)  # _ERROR_ZERO_AREA


@wp.kernel(enable_backward=False)
def _store_total_area_kernel(cumulative: wp.array[wp.float64], out_total_area: wp.array[wp.float64]):
    out_total_area[0] = cumulative[cumulative.shape[0] - 1]


@wp.kernel(enable_backward=False)
def _draw_kernel(
    sampler: MeshSamplerUniformArg,
    seed: wp.int32,
    out_faces: wp.array[wp.int32],
    out_uv: wp.array[wp.vec2],
    out_points: wp.array[wp.vec3],
):
    tid = wp.tid()
    sample = draw_sample(wp.rand_init(seed, tid), sampler)
    out_faces[tid] = sample.face
    out_uv[tid] = sample.uv
    out_points[tid] = embed_sample(sampler.vertices, sampler.indices, sample)


def _check_array(name: str, arr: wp.array, dtype: type, device: Device) -> None:
    """Raise unless the :class:`warp.array` ``arr`` has data type ``dtype`` and lives on ``device``."""
    if arr.dtype != dtype:
        raise TypeError(f"`{name}` must be an array of `{type_repr(dtype)}`, but got `{type_repr(arr.dtype)}`.")
    if arr.device != device:
        raise ValueError(f"`{name}` is on device {arr.device}, but must be on the device of the sampler ({device}).")


def _as_vec3_array(vertices, device: Device) -> wp.array:
    """Return vertex positions as a 1D ``vec3`` array on ``device``, using a :class:`warp.array` in place."""
    if isinstance(vertices, wp.array):
        _check_array("vertices", vertices, wp.vec3, device)
        if vertices.ndim != 1:
            raise ValueError(f"`vertices` must be a 1D array of `vec3f`, but got shape {vertices.shape}.")
        return vertices
    return wp.array(np.asarray(vertices, dtype=np.float32).reshape(-1, 3), dtype=wp.vec3, device=device)


def _as_index_array(indices, device: Device) -> wp.array:
    """Return triangle indices as an ``int32`` array of shape ``(num_triangles, 3)`` on ``device``."""
    if isinstance(indices, wp.array):
        _check_array("indices", indices, wp.int32, device)
    else:
        indices = np.asarray(indices, dtype=np.int32)
    shape = indices.shape
    if len(shape) == 2:
        valid = shape[1] == 3
    else:
        valid = len(shape) == 1 and shape[0] % 3 == 0
    if not valid:
        raise ValueError(
            f"`indices` must contain a multiple of 3 indices (flat or (num_triangles, 3)), got shape {tuple(shape)}."
        )
    if isinstance(indices, wp.array):
        return indices if len(shape) == 2 else indices.reshape((-1, 3))
    return wp.array(indices.reshape(-1, 3), dtype=wp.int32, device=device)


def _as_area_array(face_areas, device: Device) -> wp.array:
    """Return per-triangle areas as a 1D ``float32`` array on ``device``, using a :class:`warp.array` in place."""
    if isinstance(face_areas, wp.array):
        _check_array("face_areas", face_areas, wp.float32, device)
        return face_areas if face_areas.ndim == 1 else face_areas.flatten()
    return wp.array(np.asarray(face_areas, dtype=np.float32).reshape(-1), dtype=wp.float32, device=device)


def _raise_for_error(code: int, *, supplied_areas: bool = False, radius: float | None = None) -> None:
    """Raise the ``ValueError`` matching a device-side error code (a no-op for ``0``)."""
    if code == _ERROR_NONE:
        return
    if code == _ERROR_INDEX_RANGE:
        raise ValueError("`indices` must be non-negative and less than the number of vertices.")
    if code == _ERROR_INVALID_VERTICES:
        raise ValueError("Vertex positions must be finite.")
    if code == _ERROR_INVALID_AREAS:
        if supplied_areas:
            raise ValueError("`face_areas` must be non-negative and finite.")
        raise ValueError("Triangle areas must be finite; check that the vertex positions are finite.")
    if code == _ERROR_ZERO_AREA:
        raise ValueError("The mesh has zero total surface area, so there is nothing to sample.")
    if code == _ERROR_GRID_AXES:
        raise ValueError(
            f"`radius` ({radius}) is too small for the mesh extent: the spatial grid would need more than "
            f"{np.iinfo(np.int32).max} cells along an axis."
        )
    if code == _ERROR_GRID_CELLS:
        raise ValueError(
            f"`radius` ({radius}) is too small for the mesh extent: the flattened cell ids of the spatial grid "
            "would overflow."
        )
    raise ValueError(f"Unknown sampling error code {code}.")


class MeshSamplerUniform:
    """Draw points uniformly over the surface of a triangle mesh.

    The sampler weights each triangle by its area so that samples are spread
    evenly across the surface even when the tessellation is non-uniform. It
    precomputes a cumulative area distribution (CDF) once at construction; each
    subsequent draw is a binary search plus a within-triangle sample.

    Two ways to draw are provided:

    * :meth:`sample` (host side) launches a kernel and returns arrays of faces,
      barycentric coordinates and positions -- convenient for one-shot sampling.
    * :func:`draw_sample` (device side) samples a single point from within your own
      kernel, given a random number generator state and the sampler's :attr:`arg`.

    When the vertex positions move but the triangles do not, :meth:`update`
    rebuilds the area distribution from the new positions without any host
    synchronization, so it can be recorded in a CUDA graph. A
    :class:`warp.array` passed as ``vertices``, ``indices`` or ``face_areas`` is
    used in place, so :meth:`update` reads its current contents. An array-like
    is copied to ``device`` once; the copy of the vertex positions is
    available as :attr:`vertices`.

    Methods whose names end in ``_sync`` read results back to the host, so they
    synchronize the device and cannot run during CUDA graph capture. Nothing else
    synchronizes after construction.

    Args:
        vertices: Vertex positions, either a :class:`warp.array` of
            :class:`warp.vec3` on ``device`` or an array-like of shape
            ``(num_vertices, 3)``.
        indices: Triangle vertex indices, either a :class:`warp.array` of
            :class:`warp.int32` on ``device`` or an array-like, with shape
            ``(num_triangles, 3)`` or flat with length ``3 * num_triangles``.
        face_areas: Optional per-triangle areas of length ``num_triangles``,
            either a :class:`warp.array` of :class:`warp.float32` on ``device``
            or an array-like. Supply them to reuse areas the caller already has;
            when ``None`` they are computed from ``vertices`` and ``indices``.
            They are not compared with the mesh, and a triangle is drawn in
            proportion to the value given for it.
        device: Device on which to build the sampler. Defaults to the device of
            ``vertices`` when it is a :class:`warp.array`, otherwise the current
            device.

    Raises:
        TypeError: If a :class:`warp.array` argument does not have the data type
            listed above.
        ValueError: If a :class:`warp.array` argument is not on ``device``, if
            ``indices`` does not describe at least one triangle or refers to a
            vertex that does not exist, if a vertex position of a triangle is not
            finite, or if the areas are negative, non-finite or zero in total.

    Examples:
        Draw points on a unit square made of two triangles.

        >>> import warp as wp
        >>> import warp.geometry as geo
        >>> vertices = wp.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=wp.vec3)
        >>> indices = wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32)
        >>> sampler = geo.MeshSamplerUniform(vertices, indices)
        >>> sampler.total_area_sync()
        1.0
        >>> faces, uv, points = sampler.sample(1000, seed=0)
        >>> points.shape
        (1000,)

        To draw from within a kernel instead, pass :attr:`arg` to it:

        .. code-block:: python

            @wp.kernel
            def sample_kernel(
                sampler: geo.MeshSamplerUniformArg,
                seed: int,
                out_points: wp.array[wp.vec3],
            ):
                tid = wp.tid()
                sample = geo.draw_sample(wp.rand_init(seed, tid), sampler)
                out_points[tid] = geo.embed_sample(
                    sampler.vertices,
                    sampler.indices,
                    sample,
                )


            wp.launch(sample_kernel, dim=1000, inputs=[sampler.arg, 0], outputs=[points])
    """

    def __init__(self, vertices, indices, *, face_areas=None, device: DeviceLike | None = None):
        if device is None:
            device = vertices.device if isinstance(vertices, wp.array) else wp.get_device()
        self._device = wp.get_device(device)

        self._vertices = _as_vec3_array(vertices, self._device)
        self._indices = _as_index_array(indices, self._device)
        self._num_triangles = self._indices.shape[0]
        if self._num_triangles == 0:
            raise ValueError("`indices` must describe at least one triangle.")

        self._face_areas = None
        if face_areas is not None:
            self._face_areas = _as_area_array(face_areas, self._device)
            if self._face_areas.shape[0] != self._num_triangles:
                raise ValueError(
                    f"`face_areas` must have length num_triangles ({self._num_triangles}), "
                    f"got {self._face_areas.shape[0]}."
                )

        # Workspace for the area distribution, allocated once so that ``update`` never
        # allocates. ``_error`` collects device-side error codes (see ``_ERROR_*``).
        self._areas = wp.empty(self._num_triangles, dtype=wp.float64, device=self._device)
        self._cumulative = wp.empty(self._num_triangles, dtype=wp.float64, device=self._device)
        # Preallocated so that the scan in update() allocates nothing on CUDA.
        self._scan_storage = _scan_storage(self._num_triangles, wp.float64, self._device)
        self._cdf = wp.empty(self._num_triangles, dtype=wp.float64, device=self._device)
        self._total_area = wp.zeros(1, dtype=wp.float64, device=self._device)
        self._error = wp.zeros(1, dtype=wp.int32, device=self._device)

        # The indices are fixed from here on, so one check before the first kernel that
        # reads vertices through them is enough.
        wp.launch(
            _check_indices_kernel,
            dim=self._indices.shape,
            inputs=[self._indices, self._vertices.shape[0]],
            outputs=[self._error],
            device=self._device,
        )
        self.validate_sync()

        self._arg = MeshSamplerUniformArg()
        self._arg.vertices = self._vertices
        self._arg.indices = self._indices
        self._arg.cdf = self._cdf

        self.update()
        # Raise now, rather than on first use, if the input was invalid.
        self.validate_sync()

    @property
    def device(self) -> Device:
        """Device on which the sampler lives."""
        return self._device

    @property
    def vertices(self) -> wp.array:
        """Vertex positions being sampled, a :class:`warp.array` of :class:`warp.vec3`.

        Change the positions in place, then call :meth:`update`.
        """
        return self._vertices

    @property
    def indices(self) -> wp.array:
        """Triangle vertex indices, a :class:`warp.array` of :class:`warp.int32` with shape ``(num_triangles, 3)``."""
        return self._indices

    @property
    def num_triangles(self) -> int:
        """Number of triangles in the mesh."""
        return self._num_triangles

    @property
    def cdf(self) -> wp.array:
        """Normalized cumulative distribution over triangle areas, a :class:`warp.array` of :class:`warp.float64`."""
        return self._cdf

    @property
    def total_area(self) -> wp.array:
        """Current total surface area, a :class:`warp.array` of :class:`warp.float64` and shape ``(1,)``.

        :meth:`update` refreshes it on the device; :meth:`total_area_sync` reads it on the host.
        """
        return self._total_area

    @property
    def arg(self) -> MeshSamplerUniformArg:
        """Sampler data to pass to kernels that call :func:`draw_sample`."""
        return self._arg

    def validate_sync(self) -> None:
        """Raise ``ValueError`` if the latest :meth:`update` found invalid input, synchronizing the device.

        :meth:`update` cannot raise because it never reads back to the host, so it
        records invalid input on the device instead, and this method reads it.
        """
        _raise_for_error(int(self._error.numpy()[0]), supplied_areas=self._face_areas is not None)

    def total_area_sync(self) -> float:
        """Return the current total surface area on the host, synchronizing the device.

        Raises:
            ValueError: If the latest :meth:`update` found invalid input.
        """
        self.validate_sync()
        return float(self._total_area.numpy()[0])

    def update(self) -> None:
        """Rebuild the area distribution from the current vertex positions.

        Call this after the vertex positions (or a ``face_areas`` array supplied at
        construction) have changed in place while the triangles stay the same.
        It launches only device work and allocates nothing, so it can be captured
        in a CUDA graph. Invalid input, such as non-finite vertex positions or a zero
        total area, is recorded on the device and raised by :meth:`validate_sync`.
        :attr:`total_area` receives the new total area.
        """
        self._error.zero_()
        if self._face_areas is None:
            wp.launch(
                _triangle_areas_kernel,
                dim=self._num_triangles,
                inputs=[self._vertices, self._indices],
                outputs=[self._areas, self._error],
                device=self._device,
            )
        else:
            wp.launch(
                _convert_areas_kernel,
                dim=self._num_triangles,
                inputs=[self._vertices, self._indices, self._face_areas],
                outputs=[self._areas, self._error],
                device=self._device,
            )
        array_scan(self._areas, self._cumulative, inclusive=True, temp_storage=self._scan_storage)
        wp.launch(
            _normalize_cdf_kernel,
            dim=self._num_triangles,
            inputs=[self._cumulative],
            outputs=[self._cdf, self._error],
            device=self._device,
        )
        wp.launch(
            _store_total_area_kernel,
            dim=1,
            inputs=[self._cumulative],
            outputs=[self._total_area],
            device=self._device,
        )

    def sample(
        self,
        num_samples: int,
        *,
        seed: int = 0,
        out_faces: wp.array | None = None,
        out_uv: wp.array | None = None,
        out_points: wp.array | None = None,
    ) -> tuple[wp.array, wp.array, wp.array]:
        """Draw ``num_samples`` points uniformly over the mesh surface.

        The outputs carry no gradient. To differentiate sample positions with
        respect to the vertex positions, evaluate them with :func:`embed_sample`
        in your own kernel.

        Args:
            num_samples: Number of points to draw.
            seed: Seed for the random number generator. Different seeds give
                independent sample sets.
            out_faces: Optional output array of :class:`warp.int32` and length
                ``num_samples`` for the sampled face indices. Allocated if
                ``None``.
            out_uv: Optional output array of :class:`warp.vec2` and length
                ``num_samples`` for the barycentric coordinates. Allocated if
                ``None``.
            out_points: Optional output array of :class:`warp.vec3` and length
                ``num_samples`` for the sample positions. Allocated if ``None``.

        Returns:
            A tuple ``(faces, uv, points)`` giving each sample's triangle index,
            barycentric coordinates within that triangle (as in
            :class:`MeshSample`) and position on the surface for the current
            vertex positions, in the same layout as :func:`mesh_sample_uniform`.
        """
        if out_faces is None:
            out_faces = wp.empty(num_samples, dtype=wp.int32, device=self._device)
        if out_uv is None:
            out_uv = wp.empty(num_samples, dtype=wp.vec2, device=self._device)
        if out_points is None:
            out_points = wp.empty(num_samples, dtype=wp.vec3, device=self._device)

        for name, out in (("out_faces", out_faces), ("out_uv", out_uv), ("out_points", out_points)):
            if out.shape != (num_samples,):
                raise ValueError(f"{name} must have shape ({num_samples},), got {out.shape}")
            if out.device != self._device:
                raise ValueError(f"{name} must be on device {self._device}, got {out.device}")

        wp.launch(
            _draw_kernel,
            dim=num_samples,
            inputs=[self._arg, seed],
            outputs=[out_faces, out_uv, out_points],
            device=self._device,
        )
        return out_faces, out_uv, out_points


def mesh_sample_uniform(
    vertices,
    indices,
    num_samples: int,
    *,
    seed: int = 0,
    face_areas=None,
    device: DeviceLike | None = None,
) -> tuple[wp.array, wp.array, wp.array]:
    """Sample points uniformly over the surface of a triangle mesh.

    Each triangle is chosen with probability proportional to its area, then a
    point is drawn uniformly within it, so the samples are spread evenly across
    the surface regardless of how the mesh is tessellated. This is a convenience
    wrapper that builds a :class:`MeshSamplerUniform` and samples once; construct a
    :class:`MeshSamplerUniform` directly to amortize the setup over many draws.

    Args:
        vertices: Vertex positions, either a :class:`warp.array` of
            :class:`warp.vec3` on ``device`` or an array-like of shape
            ``(num_vertices, 3)``.
        indices: Triangle vertex indices, either a :class:`warp.array` of
            :class:`warp.int32` on ``device`` or an array-like, with shape
            ``(num_triangles, 3)`` or flat with length ``3 * num_triangles``.
        num_samples: Number of points to draw.
        seed: Seed for the random number generator.
        face_areas: Optional precomputed per-triangle areas, forwarded to
            :class:`MeshSamplerUniform`.
        device: Device on which to run. Defaults to the device of ``vertices``
            when it is a :class:`warp.array`, otherwise the current device.

    Returns:
        A tuple ``(faces, uv, points)`` of :class:`warp.array` giving each sample's
        triangle index, barycentric coordinates (as in :class:`MeshSample`) and
        position, in the same layout as :func:`mesh_sample_poisson_disk`. The
        arrays carry no gradient.

    Examples:
        Draw points on a unit square made of two triangles.

        >>> import warp as wp
        >>> import warp.geometry as geo
        >>> vertices = wp.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=wp.vec3)
        >>> indices = wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32)
        >>> faces, uv, points = geo.mesh_sample_uniform(vertices, indices, 1000, seed=0)
        >>> points.shape
        (1000,)
    """
    sampler = MeshSamplerUniform(vertices, indices, face_areas=face_areas, device=device)
    return sampler.sample(num_samples, seed=seed)


##########################################################################
## Parallel Poisson-disk (blue-noise) sampling on surfaces
##
## Bowers, Wang, Wei and Maletz, "Parallel Poisson Disk Sampling with
## Spectrum Analysis on Surfaces", ACM SIGGRAPH Asia 2010.
##########################################################################

# Candidate status values used by the parallel maximal-independent-set solver.
_POISSON_ACTIVE = wp.constant(wp.int32(0))
_POISSON_ACCEPTED = wp.constant(wp.int32(1))


@wp.kernel(enable_backward=False)
def _poisson_priority_kernel(seed: wp.int32, out_priority: wp.array[wp.float32]):
    # The candidate draw seeds its generator with ``(seed, tid)``. Salting the seed here
    # gives the priority its own stream; otherwise a candidate's priority would equal the
    # random number that selected its face, which tracks the face index.
    tid = wp.tid()
    rng = wp.rand_init(seed ^ 1540483477, tid)
    out_priority[tid] = wp.randf(rng)


@wp.kernel(enable_backward=False)
def _poisson_mask_kernel(status: wp.array[wp.int32], error: wp.array[wp.int32], out_mask: wp.array[wp.int32]):
    tid = wp.tid()
    if status[tid] == _POISSON_ACCEPTED and error[0] == 0:
        out_mask[tid] = 1
    else:
        out_mask[tid] = 0


@wp.kernel(enable_backward=False)
def _poisson_count_kernel(offsets: wp.array[wp.int32], error: wp.array[wp.int32], out_count: wp.array[wp.int32]):
    # ``offsets`` is the inclusive prefix sum of the accepted mask, so its last entry is
    # the number of samples. An invalid input yields no samples.
    if error[0] == 0:
        out_count[0] = offsets[offsets.shape[0] - 1]
    else:
        out_count[0] = 0


@wp.kernel(enable_backward=False)
def _poisson_compact_kernel(
    mask: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    in_faces: wp.array[wp.int32],
    in_uv: wp.array[wp.vec2],
    in_points: wp.array[wp.vec3],
    out_faces: wp.array[wp.int32],
    out_uv: wp.array[wp.vec2],
    out_points: wp.array[wp.vec3],
):
    # ``offsets`` is an inclusive prefix sum of the accepted mask, so a selected
    # candidate writes to slot ``offsets[tid] - 1``.
    tid = wp.tid()
    if mask[tid] == 1:
        idx = offsets[tid] - 1
        out_faces[idx] = in_faces[tid]
        out_uv[idx] = in_uv[tid]
        out_points[idx] = in_points[tid]


##########################################################################
## Single-entry spatial hash + phase groups (the paper's Euclidean path)
##
## Following Bowers et al., the grid cell edge is ``radius / sqrt(3)`` so a
## cell's diagonal equals ``radius``: two points in one cell are always closer
## than ``radius``, hence a cell holds at most one accepted sample. Only the
## few cells that actually contain candidates are ever stored, in a compact
## spatial hash keyed by the integer cell id (``key % table_size`` with linear
## probing) -- so memory scales with the sampled *surface*, not the 3D bounding
## volume. Conflicts span at most ``ceil(sqrt(3)) = 2`` cells, so a candidate
## checks a 5x5x5 block of the hash. Cells are resolved in 27 phase groups
## (coordinates modulo 3): two cells of the same group are at least 3 cells
## apart, so samples accepted within one group can never conflict, and each
## group is one fully parallel pass.
##########################################################################

_POISSON_SEARCH = wp.constant(wp.int32(2))
_POISSON_PERIOD = wp.constant(wp.int32(3))
_POISSON_EMPTY = wp.constant(wp.int64(-1))  # empty hash slot (cell ids are >= 0)


@wp.struct
class _PoissonGrid:
    """Geometry of the spatial grid, kept on the device so that it can follow moving vertices."""

    lo: wp.vec3d
    inv_mu: wp.float64
    dims: wp.vec3i


@wp.func
def _cell_coord(p: wp.vec3, grid: _PoissonGrid) -> wp.vec3i:
    # Subtract the grid origin in float64 *before* scaling: in float32, a mesh far from
    # the origin (or with widely separated parts) can place nearby points more than the
    # conflict-search distance apart in cell coordinates and hide a conflict.
    zero = wp.int64(0)
    cx = wp.clamp(wp.int64((wp.float64(p[0]) - grid.lo[0]) * grid.inv_mu), zero, wp.int64(grid.dims[0] - 1))
    cy = wp.clamp(wp.int64((wp.float64(p[1]) - grid.lo[1]) * grid.inv_mu), zero, wp.int64(grid.dims[1] - 1))
    cz = wp.clamp(wp.int64((wp.float64(p[2]) - grid.lo[2]) * grid.inv_mu), zero, wp.int64(grid.dims[2] - 1))
    return wp.vec3i(wp.int32(cx), wp.int32(cy), wp.int32(cz))


@wp.func
def _cell_id(cx: wp.int32, cy: wp.int32, cz: wp.int32, grid: _PoissonGrid) -> wp.int64:
    # 64-bit so the id space can exceed 2^31 for fine grids on large meshes.
    return (wp.int64(cz) * wp.int64(grid.dims[1]) + wp.int64(cy)) * wp.int64(grid.dims[0]) + wp.int64(cx)


@wp.func
def _cell_phase(c: wp.vec3i) -> wp.int32:
    return (c[2] % _POISSON_PERIOD) * 9 + (c[1] % _POISSON_PERIOD) * 3 + (c[0] % _POISSON_PERIOD)


@wp.func
def _hash_slot0(key: wp.int64, table_size: wp.int32) -> wp.int32:
    # A multiplicative mix keeps sequential cell ids from clustering under linear
    # probing, then reduce into ``[0, table_size)``.
    # The mix runs in uint64, where overflow wraps by definition: in int64 it overflows,
    # which is undefined, once cell ids pass about 3.5e9.
    m = wp.uint64(key) * wp.uint64(2654435761)
    m = m ^ (m >> wp.uint64(21))
    return wp.int32(m % wp.uint64(table_size))


@wp.func
def _hash_find(key: wp.int64, table_size: wp.int32, slot_key: wp.array[wp.int64]) -> wp.int32:
    # Return the slot holding ``key``, or -1 if the cell is absent (empty slot).
    slot = _hash_slot0(key, table_size)
    for _ in range(table_size):
        cur = slot_key[slot]
        if cur == key:
            return slot
        if cur == _POISSON_EMPTY:
            return -1
        slot = slot + 1
        if slot >= table_size:
            slot = 0
    return -1


@wp.kernel(enable_backward=False)
def _poisson_hash_insert_kernel(
    points: wp.array[wp.vec3],
    grid: wp.array[_PoissonGrid],
    table_size: wp.int32,
    slot_key: wp.array[wp.int64],
):
    # Insert each candidate's cell id once (deduplicated by CAS on an empty slot).
    tid = wp.tid()
    g = grid[0]
    c = _cell_coord(points[tid], g)
    key = _cell_id(c[0], c[1], c[2], g)
    slot = _hash_slot0(key, table_size)
    for _ in range(table_size):
        cur = slot_key[slot]
        if cur == key:
            return
        if cur == _POISSON_EMPTY:
            old = wp.atomic_cas(slot_key, slot, _POISSON_EMPTY, key)
            if old == _POISSON_EMPTY or old == key:
                return
        slot = slot + 1
        if slot >= table_size:
            slot = 0


@wp.kernel(enable_backward=False)
def _poisson_setup_kernel(
    points: wp.array[wp.vec3],
    grid: wp.array[_PoissonGrid],
    table_size: wp.int32,
    slot_key: wp.array[wp.int64],
    out_slot: wp.array[wp.int32],
    out_phase: wp.array[wp.int32],
):
    # Cache each candidate's hash slot and phase group so the phase passes below
    # avoid recomputing them.
    tid = wp.tid()
    g = grid[0]
    c = _cell_coord(points[tid], g)
    out_slot[tid] = _hash_find(_cell_id(c[0], c[1], c[2], g), table_size, slot_key)
    out_phase[tid] = _cell_phase(c)


@wp.func
def _cell_free(
    pos: wp.vec3,
    c: wp.vec3i,
    grid: _PoissonGrid,
    table_size: wp.int32,
    slot_key: wp.array[wp.int64],
    slot_sample: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    r_sq: wp.float32,
) -> bool:
    # True if no accepted sample in the surrounding 5x5x5 block is within radius.
    for dz in range(-_POISSON_SEARCH, _POISSON_SEARCH + 1):
        nz = c[2] + dz
        if nz >= 0 and nz < grid.dims[2]:
            for dy in range(-_POISSON_SEARCH, _POISSON_SEARCH + 1):
                ny = c[1] + dy
                if ny >= 0 and ny < grid.dims[1]:
                    for dx in range(-_POISSON_SEARCH, _POISSON_SEARCH + 1):
                        nx = c[0] + dx
                        if nx >= 0 and nx < grid.dims[0]:
                            slot = _hash_find(_cell_id(nx, ny, nz, grid), table_size, slot_key)
                            if slot >= 0:
                                s = slot_sample[slot]
                                if s >= 0:
                                    d = points[s] - pos
                                    if wp.dot(d, d) < r_sq:
                                        return False
    return True


@wp.kernel(enable_backward=False)
def _poisson_phase_max_kernel(
    phase: wp.int32,
    points: wp.array[wp.vec3],
    grid: wp.array[_PoissonGrid],
    table_size: wp.int32,
    radius: wp.float32,
    slot_key: wp.array[wp.int64],
    slot_sample: wp.array[wp.int32],
    cand_slot: wp.array[wp.int32],
    cand_phase: wp.array[wp.int32],
    priority: wp.array[wp.float32],
    status: wp.array[wp.int32],
    free: wp.array[wp.int32],
    cell_best: wp.array[wp.float32],
):
    tid = wp.tid()
    if status[tid] != _POISSON_ACTIVE or cand_phase[tid] != phase:
        return
    g = grid[0]
    p = points[tid]
    c = _cell_coord(p, g)
    if _cell_free(p, c, g, table_size, slot_key, slot_sample, points, radius * radius):
        free[tid] = 1
        wp.atomic_max(cell_best, cand_slot[tid], priority[tid])
    else:
        free[tid] = 0


@wp.kernel(enable_backward=False)
def _poisson_phase_pick_kernel(
    phase: wp.int32,
    cand_slot: wp.array[wp.int32],
    cand_phase: wp.array[wp.int32],
    priority: wp.array[wp.float32],
    status: wp.array[wp.int32],
    free: wp.array[wp.int32],
    cell_best: wp.array[wp.float32],
    cell_winner: wp.array[wp.int32],
):
    # Among conflict-free candidates sharing the winning priority in a cell, the
    # lowest index claims it (a deterministic tie-break).
    tid = wp.tid()
    if status[tid] != _POISSON_ACTIVE or cand_phase[tid] != phase or free[tid] == 0:
        return
    slot = cand_slot[tid]
    if priority[tid] == cell_best[slot]:
        wp.atomic_min(cell_winner, slot, tid)


@wp.kernel(enable_backward=False)
def _poisson_phase_accept_kernel(
    phase: wp.int32,
    cand_slot: wp.array[wp.int32],
    cand_phase: wp.array[wp.int32],
    status: wp.array[wp.int32],
    free: wp.array[wp.int32],
    cell_winner: wp.array[wp.int32],
    slot_sample: wp.array[wp.int32],
):
    tid = wp.tid()
    if status[tid] != _POISSON_ACTIVE or cand_phase[tid] != phase or free[tid] == 0:
        return
    slot = cand_slot[tid]
    if cell_winner[slot] == tid:
        slot_sample[slot] = tid
        status[tid] = _POISSON_ACCEPTED


##########################################################################
## Curvature-corrected variant (optional): identical single-entry hash + phase
## groups, but the conflict test uses the curvature-corrected distance instead of
## the Euclidean one. Two points in one cell can be farther apart than ``radius`` in
## this metric, but a cell still holds at most one sample, so the result keeps the
## spacing without always being maximal.
## Only the "free" (conflict-check) kernel differs; the pick and
## accept passes are shared. It is a separate kernel with its own arguments, so
## the Euclidean kernels above take no extra arguments and gain no branch (the
## solver picks which kernel to launch).
##########################################################################


@wp.func
def _cell_free_curvature_corrected(
    pos: wp.vec3,
    normal: wp.vec3,
    c: wp.vec3i,
    grid: _PoissonGrid,
    table_size: wp.int32,
    slot_key: wp.array[wp.int64],
    slot_sample: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    radius: wp.float32,
    r_sq: wp.float32,
) -> bool:
    # As _cell_free, but a Euclidean-close accepted sample only conflicts when its
    # curvature-corrected distance is also below the radius. That distance is never
    # smaller than the Euclidean one, so the cheap Euclidean test still prunes
    # everything beyond the radius first.
    for dz in range(-_POISSON_SEARCH, _POISSON_SEARCH + 1):
        nz = c[2] + dz
        if nz >= 0 and nz < grid.dims[2]:
            for dy in range(-_POISSON_SEARCH, _POISSON_SEARCH + 1):
                ny = c[1] + dy
                if ny >= 0 and ny < grid.dims[1]:
                    for dx in range(-_POISSON_SEARCH, _POISSON_SEARCH + 1):
                        nx = c[0] + dx
                        if nx >= 0 and nx < grid.dims[0]:
                            slot = _hash_find(_cell_id(nx, ny, nz, grid), table_size, slot_key)
                            if slot >= 0:
                                s = slot_sample[slot]
                                if s >= 0:
                                    d = points[s] - pos
                                    if wp.dot(d, d) < r_sq:
                                        if curvature_corrected_distance(pos, normal, points[s], normals[s]) < radius:
                                            return False
    return True


@wp.kernel(enable_backward=False)
def _poisson_phase_max_curvature_corrected_kernel(
    phase: wp.int32,
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    grid: wp.array[_PoissonGrid],
    table_size: wp.int32,
    radius: wp.float32,
    slot_key: wp.array[wp.int64],
    slot_sample: wp.array[wp.int32],
    cand_slot: wp.array[wp.int32],
    cand_phase: wp.array[wp.int32],
    priority: wp.array[wp.float32],
    status: wp.array[wp.int32],
    free: wp.array[wp.int32],
    cell_best: wp.array[wp.float32],
):
    tid = wp.tid()
    if status[tid] != _POISSON_ACTIVE or cand_phase[tid] != phase:
        return
    g = grid[0]
    p = points[tid]
    c = _cell_coord(p, g)
    if _cell_free_curvature_corrected(
        p, normals[tid], c, g, table_size, slot_key, slot_sample, points, normals, radius, radius * radius
    ):
        free[tid] = 1
        wp.atomic_max(cell_best, cand_slot[tid], priority[tid])
    else:
        free[tid] = 0


@wp.kernel(enable_backward=False)
def _eval_normals_kernel(
    points: wp.array[wp.vec3],
    indices: wp.array2d[wp.int32],
    faces: wp.array[wp.int32],
    out_normals: wp.array[wp.vec3],
):
    tid = wp.tid()
    f = faces[tid]
    p0 = points[indices[f, 0]]
    p1 = points[indices[f, 1]]
    p2 = points[indices[f, 2]]
    out_normals[tid] = wp.normalize(wp.cross(p1 - p0, p2 - p0))


@wp.kernel(enable_backward=False)
def _bounds_kernel(
    points: wp.array[wp.vec3],
    out_lo: wp.array[wp.float32],
    out_hi: wp.array[wp.float32],
):
    tid = wp.tid()
    p = points[tid]
    for k in range(3):
        wp.atomic_min(out_lo, k, p[k])
        wp.atomic_max(out_hi, k, p[k])


@wp.kernel(enable_backward=False)
def _poisson_grid_kernel(
    bounds_lo: wp.array[wp.float32],
    bounds_hi: wp.array[wp.float32],
    inv_mu: wp.float64,
    out_grid: wp.array[_PoissonGrid],
    out_error: wp.array[wp.int32],
):
    # Derive the grid from the candidate bounds on the device, so the whole solve needs no
    # host read-back and can follow moving vertices. An oversized grid is recorded in the
    # error flag (and replaced by a single cell) instead of raising.
    grid = _PoissonGrid()
    grid.inv_mu = inv_mu
    grid.lo = wp.vec3d(wp.float64(bounds_lo[0]), wp.float64(bounds_lo[1]), wp.float64(bounds_lo[2]))
    max_axis = wp.float64(2147483647.0)
    max_cells = wp.float64(9.2e18)  # just below the int64 limit on flattened cell ids
    cells = wp.vec3d(wp.float64(1.0), wp.float64(1.0), wp.float64(1.0))
    valid = True
    total = wp.float64(1.0)
    for k in range(3):
        count = wp.ceil((wp.float64(bounds_hi[k]) - grid.lo[k]) * inv_mu) + wp.float64(1.0)
        if not (count <= max_axis):  # also rejects NaN
            valid = False
            wp.atomic_max(out_error, 0, 1)  # _ERROR_GRID_AXES
        else:
            cells[k] = wp.max(count, wp.float64(1.0))
        total = total * cells[k]
    if valid and total > max_cells:
        valid = False
        wp.atomic_max(out_error, 0, 2)  # _ERROR_GRID_CELLS
    if valid:
        grid.dims = wp.vec3i(wp.int32(cells[0]), wp.int32(cells[1]), wp.int32(cells[2]))
    else:
        grid.dims = wp.vec3i(1, 1, 1)
    out_grid[0] = grid


@wp.kernel(enable_backward=False)
def _poisson_cellid_kernel(
    points: wp.array[wp.vec3],
    grid: wp.array[_PoissonGrid],
    out_cellid: wp.array[wp.int64],
):
    tid = wp.tid()
    g = grid[0]
    c = _cell_coord(points[tid], g)
    out_cellid[tid] = _cell_id(c[0], c[1], c[2], g)


@wp.kernel(enable_backward=False)
def _poisson_iota_kernel(out: wp.array[wp.int32]):
    tid = wp.tid()
    out[tid] = tid


@wp.kernel(enable_backward=False)
def _poisson_gather_kernel(
    order: wp.array[wp.int32],
    in_points: wp.array[wp.vec3],
    in_faces: wp.array[wp.int32],
    in_uv: wp.array[wp.vec2],
    in_priority: wp.array[wp.float32],
    out_points: wp.array[wp.vec3],
    out_faces: wp.array[wp.int32],
    out_uv: wp.array[wp.vec2],
    out_priority: wp.array[wp.float32],
):
    tid = wp.tid()
    j = order[tid]
    out_points[tid] = in_points[j]
    out_faces[tid] = in_faces[j]
    out_uv[tid] = in_uv[j]
    out_priority[tid] = in_priority[j]


# Extension seam: this sampler is radius-driven (count emergent). A future
# count-driven strategy (e.g. weighted sample elimination to an exact count)
# should slot in additively -- keep ``radius`` widen-able to optional and reserve
# the keyword ``num_points`` for the target count, so that it can be added without
# deprecating anything.
class MeshSamplerPoissonDisk:
    """Draw a Poisson-disk (blue-noise) point set over a triangle mesh surface.

    Sampling is driven by a target ``radius``: no two returned samples are closer
    than ``radius``, and with the default metric the set is *maximal* -- no further
    candidate could be added without violating that spacing (so the sample count is
    emergent, not specified). The distribution therefore has the characteristic blue-noise
    spectrum -- suppressed low frequencies and no structured aliasing -- which
    makes it well suited to stippling, scattering, remeshing seeds, and
    Monte-Carlo integration.

    The sampler follows Bowers et al., *"Parallel Poisson Disk Sampling with
    Spectrum Analysis on Surfaces"* (SIGGRAPH Asia 2010): it draws a dense pool of
    area-weighted candidates with :class:`MeshSamplerUniform`, then resolves conflicts
    entirely in parallel as a priority-based maximal independent set over the
    graph connecting candidates closer than ``radius``.

    By default ``radius`` is a Euclidean distance, which is close to the distance
    along the surface when ``radius`` is small relative to the surface's
    curvature and thickness. Two samples on opposite sides of a thin feature are
    close in space but far apart along the surface, so the Euclidean metric
    places fewer samples there. Setting ``metric`` to ``"curvature_corrected"``
    lengthens the distance between two samples by how much the surface normal
    turns between them, at the cost of a normal per candidate and a slightly
    heavier conflict test. The correction is an estimate from the two positions
    and normals, not a geodesic distance: the two sides of a feature are sampled
    independently only when the feature is thicker than about ``0.7 * radius``,
    and a feature thinner than about ``0.4 * radius`` is sampled almost as with
    the Euclidean metric. With this metric the set is not always maximal: where
    parts of the surface that face different ways lie closer together than
    ``radius``, a candidate that keeps the spacing can be left out.

    The sample arrays :attr:`points`, :attr:`faces` and :attr:`uv`, and the
    one-element arrays :attr:`sample_count` and :attr:`total_area`, stay on the
    device and never synchronize, so device code and CUDA graphs can use them
    directly. Methods whose names end in ``_sync`` read results back to the
    host: :meth:`sample_count_sync` for the sample count, :meth:`total_area_sync`
    for the area and :meth:`validate_sync` for invalid input. They synchronize
    the device and cannot run during CUDA graph capture.

    **Moving vertices and CUDA graphs.** :meth:`update` re-runs the whole pipeline on
    the current vertex positions with no host synchronization, so it can be captured
    in a CUDA graph and replayed each frame while the vertices move in place. The graph
    owns the scratch memory of the sort that :meth:`update` runs. If the capture was
    started outside Warp, register it with ``wp.capture_begin(external=True)``;
    otherwise that memory is never freed. The triangle connectivity, ``radius``, ``metric`` and
    ``num_candidates`` are fixed at construction, and the seed is fixed when the
    graph is captured. Because the candidate count is fixed, pass an explicit
    ``num_candidates`` when the mesh area may change a lot. Pass ``vertices`` as a
    :class:`warp.array` so that the sampler reads it in place.

    **Memory.** The sampler keeps a workspace of roughly ``150 * num_candidates`` bytes
    (candidates, a sorted copy, and the spatial hash) for as long as it lives, and
    :meth:`update` reuses it.

    Args:
        vertices: Vertex positions, either a :class:`warp.array` of
            :class:`warp.vec3` on ``device`` or an array-like of shape
            ``(num_vertices, 3)``.
        indices: Triangle vertex indices, either a :class:`warp.array` of
            :class:`warp.int32` on ``device`` or an array-like, with shape
            ``(num_triangles, 3)`` or flat with length ``3 * num_triangles``.
        radius: Minimum distance between any two samples, measured with ``metric``.
        num_candidates: Size of the candidate pool. If ``None``, it is set to
            ``candidate_multiplier`` times the theoretical maximal sample count.
        candidate_multiplier: Oversampling factor used when ``num_candidates`` is
            ``None``. Larger values give a denser, more nearly maximal result at
            higher cost.
        seed: Seed for candidate generation and priorities. Fixing it makes the
            result deterministic.
        metric: Distance in which ``radius`` is measured: ``"euclidean"`` for the
            straight-line distance, or ``"curvature_corrected"`` for the
            normal-based estimate of the distance along the surface described
            above.
        face_areas: Optional precomputed per-triangle areas forwarded to the
            internal :class:`MeshSamplerUniform`; computed from the mesh when ``None``.
        device: Device on which to run. Defaults to the device of ``vertices``
            when it is a :class:`warp.array`, otherwise the current device.

    Raises:
        TypeError: If a :class:`warp.array` argument does not have the data type
            listed above.
        ValueError: If ``radius``, ``num_candidates`` or ``metric`` is invalid, if
            a :class:`warp.array` argument is not on ``device``, or if the mesh
            is invalid for :class:`MeshSamplerUniform`.

    Attributes:
        seed: Seed that :meth:`update` uses when it is called without one. Assign
            it to change the samples drawn by later updates.

    Examples:
        Sample a unit square made of two triangles with a spacing of 0.1.

        >>> import warp as wp
        >>> import warp.geometry as geo
        >>> vertices = wp.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=wp.vec3)
        >>> indices = wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32)
        >>> sampler = geo.MeshSamplerPoissonDisk(vertices, indices, radius=0.1)
        >>> count = sampler.sample_count_sync()
        >>> points = sampler.points[:count]  # the arrays have room for every candidate
        >>> points.shape == (count,)
        True

        The samples can follow the mesh as its vertices move, without sampling
        again, by evaluating their positions with :func:`embed_sample`:

        .. code-block:: python

            @wp.kernel
            def embed_kernel(
                vertices: wp.array[wp.vec3],
                indices: wp.array2d[wp.int32],
                faces: wp.array[wp.int32],
                uv: wp.array[wp.vec2],
                out_points: wp.array[wp.vec3],
            ):
                tid = wp.tid()
                sample = geo.MeshSample()
                sample.face = faces[tid]
                sample.uv = uv[tid]
                out_points[tid] = geo.embed_sample(vertices, indices, sample)


            wp.launch(
                embed_kernel,
                dim=count,
                inputs=[sampler.vertices, sampler.indices, sampler.faces, sampler.uv],
                outputs=[points],
            )
    """

    def __init__(
        self,
        vertices,
        indices,
        radius: float,
        *,
        num_candidates: int | None = None,
        candidate_multiplier: float = 12.0,
        seed: int = 0,
        metric: Literal["euclidean", "curvature_corrected"] = "euclidean",
        face_areas=None,
        device: DeviceLike | None = None,
    ):
        if not (0.0 < radius < float("inf")):
            raise ValueError(f"`radius` must be positive and finite, got {radius}.")
        if num_candidates is not None and num_candidates < 1:
            raise ValueError(f"`num_candidates` must be at least 1, got {num_candidates}.")
        if metric not in ("euclidean", "curvature_corrected"):
            raise ValueError(f"`metric` must be 'euclidean' or 'curvature_corrected', got {metric!r}.")

        self._sampler = MeshSamplerUniform(vertices, indices, face_areas=face_areas, device=device)
        self._device = self._sampler.device
        self._radius = float(radius)
        self._metric = metric
        self._curvature_corrected = metric == "curvature_corrected"
        self.seed = int(seed)

        # Theoretical maximal count assumes hexagonal packing of disks of radius
        # ``radius / 2``, i.e. one sample per ``sqrt(3)/2 * radius^2`` of area.
        n_est = self._sampler.total_area_sync() / (0.8660254037844386 * self._radius * self._radius)
        if num_candidates is None:
            num_candidates = int(max(1.0, candidate_multiplier * n_est))
        self._num_candidates = int(num_candidates)
        if 2 * self._num_candidates + 1 > np.iinfo(np.int32).max:
            raise ValueError(
                f"`num_candidates` ({self._num_candidates}) is too large: the spatial hash needs "
                "2 * num_candidates + 1 slots, which must fit in a 32-bit integer."
            )

        # The cell edge is ``radius / sqrt(3)`` (diagonal ``radius``), giving at most one
        # sample per cell.
        self._inv_mu = float(1.7320508075688772 / self._radius)
        self._allocate_workspace()

        self.update()
        # Raise now, rather than on first use, if the input was invalid.
        self.validate_sync()

    @property
    def device(self) -> Device:
        """Device on which the sampler lives."""
        return self._device

    @property
    def radius(self) -> float:
        """Minimum distance between any two samples, fixed at construction."""
        return self._radius

    @property
    def metric(self) -> Literal["euclidean", "curvature_corrected"]:
        """Distance in which :attr:`radius` is measured, fixed at construction."""
        return self._metric

    @property
    def num_candidates(self) -> int:
        """Size of the candidate pool and capacity of the sample arrays, fixed at construction."""
        return self._num_candidates

    @property
    def vertices(self) -> wp.array:
        """Vertex positions being sampled, a :class:`warp.array` of :class:`warp.vec3`.

        Change the positions in place, then call :meth:`update`.
        """
        return self._sampler.vertices

    @property
    def indices(self) -> wp.array:
        """Triangle vertex indices, a :class:`warp.array` of :class:`warp.int32` with shape ``(num_triangles, 3)``."""
        return self._sampler.indices

    @property
    def points(self) -> wp.array:
        """Sample positions, a :class:`warp.array` of :class:`warp.vec3` with capacity :attr:`num_candidates`.

        Only the first :attr:`sample_count` entries are valid.
        """
        return self._points

    @property
    def faces(self) -> wp.array:
        """Sample face indices, a :class:`warp.array` of :class:`warp.int32` laid out like :attr:`points`."""
        return self._faces

    @property
    def uv(self) -> wp.array:
        """Sample barycentric coordinates (as in :class:`MeshSample`), a :class:`warp.array` of :class:`warp.vec2` laid out like :attr:`points`."""
        return self._uv

    @property
    def sample_count(self) -> wp.array:
        """Number of valid samples after the latest update, a :class:`warp.array` of :class:`warp.int32` and shape ``(1,)``."""
        return self._sample_count

    @property
    def total_area(self) -> wp.array:
        """Current total surface area, a :class:`warp.array` of :class:`warp.float64` and shape ``(1,)``."""
        return self._sampler.total_area

    def _allocate_workspace(self) -> None:
        """Allocate every array :meth:`update` uses, so that updating creates none."""
        n = self._num_candidates
        table_size = 2 * n + 1
        device = self._device

        # Candidates in generation order.
        self._cand_points = wp.empty(n, dtype=wp.vec3, device=device)
        self._cand_faces = wp.empty(n, dtype=wp.int32, device=device)
        self._cand_uv = wp.empty(n, dtype=wp.vec2, device=device)
        self._priority = wp.empty(n, dtype=wp.float32, device=device)

        # Grid geometry, derived from the candidate bounds on the device.
        self._bounds_lo = wp.empty(3, dtype=wp.float32, device=device)
        self._bounds_hi = wp.empty(3, dtype=wp.float32, device=device)
        self._grid = wp.empty(1, dtype=_PoissonGrid, device=device)

        # Candidates sorted by grid cell. radix_sort_pairs needs 2*n storage for both
        # keys and values.
        self._sort_keys = wp.empty(2 * n, dtype=wp.int64, device=device)
        self._sort_order = wp.empty(2 * n, dtype=wp.int32, device=device)
        self._sorted_points = wp.empty(n, dtype=wp.vec3, device=device)
        self._sorted_faces = wp.empty(n, dtype=wp.int32, device=device)
        self._sorted_uv = wp.empty(n, dtype=wp.vec2, device=device)
        self._sorted_priority = wp.empty(n, dtype=wp.float32, device=device)
        self._sorted_normals = wp.empty(n, dtype=wp.vec3, device=device) if self._curvature_corrected else None

        # Single-entry spatial hash and per-candidate solver state.
        self._slot_key = wp.empty(table_size, dtype=wp.int64, device=device)
        self._slot_sample = wp.empty(table_size, dtype=wp.int32, device=device)
        self._cell_best = wp.empty(table_size, dtype=wp.float32, device=device)
        self._cell_winner = wp.empty(table_size, dtype=wp.int32, device=device)
        self._cand_slot = wp.empty(n, dtype=wp.int32, device=device)
        self._cand_phase = wp.empty(n, dtype=wp.int32, device=device)
        self._status = wp.empty(n, dtype=wp.int32, device=device)
        self._free = wp.empty(n, dtype=wp.int32, device=device)

        # Compaction.
        self._mask = wp.empty(n, dtype=wp.int32, device=device)
        self._offsets = wp.empty(n, dtype=wp.int32, device=device)
        # Preallocated so that the scan in update() allocates nothing on CUDA.
        self._scan_storage = _scan_storage(n, wp.int32, device)
        self._points = wp.empty(n, dtype=wp.vec3, device=device)
        self._faces = wp.empty(n, dtype=wp.int32, device=device)
        self._uv = wp.empty(n, dtype=wp.vec2, device=device)
        self._sample_count = wp.zeros(1, dtype=wp.int32, device=device)

    def update(self, seed: int | None = None) -> None:
        """Re-run the sampling on the current vertex positions.

        Call this after the vertex positions have changed in place while the
        triangles stay the same. It launches only device work and never reads back to
        the host, so it can be recorded in a CUDA graph. Replaying the graph repeats the
        same ``seed``, which keeps the sample set coherent from frame to frame as the
        mesh moves. The class description covers captures started outside Warp.

        Invalid input, such as non-finite vertex positions or a ``radius`` too small
        for the mesh extent, cannot be raised from here. It is recorded on the device,
        yields no samples, and is raised as ``ValueError`` by :meth:`validate_sync`,
        :meth:`sample_count_sync` or :meth:`total_area_sync`.

        Args:
            seed: Seed for candidate generation and priorities. Defaults to
                :attr:`seed`. A seed passed here applies to this call only and does
                not change :attr:`seed`.
        """
        seed = self.seed if seed is None else int(seed)
        n = self._num_candidates
        device = self._device
        sampler = self._sampler

        # Stage 0: rebuild the area distribution from the current vertex positions.
        sampler.update()

        # Stage 1: dense area-weighted candidate pool and its world positions.
        sampler.sample(n, seed=seed, out_faces=self._cand_faces, out_uv=self._cand_uv, out_points=self._cand_points)
        wp.launch(_poisson_priority_kernel, dim=n, inputs=[seed], outputs=[self._priority], device=device)

        # Stage 2: grid geometry from the candidate bounds, then the cell sort. Candidates lie
        # on the triangles, so a vertex that no triangle uses does not enlarge the grid.
        self._bounds_lo.fill_(1.0e30)
        self._bounds_hi.fill_(-1.0e30)
        wp.launch(
            _bounds_kernel,
            dim=n,
            inputs=[self._cand_points],
            outputs=[self._bounds_lo, self._bounds_hi],
            device=device,
        )
        wp.launch(
            _poisson_grid_kernel,
            dim=1,
            inputs=[self._bounds_lo, self._bounds_hi, self._inv_mu],
            outputs=[self._grid, sampler._error],
            device=device,
        )
        self._sort_by_cell()

        # The curvature-corrected metric also needs a surface (face) normal per candidate. Evaluate
        # it after the sort, directly from the sorted faces, so it lines up with the
        # sorted candidates without a separate gather.
        if self._curvature_corrected:
            wp.launch(
                _eval_normals_kernel,
                dim=n,
                inputs=[sampler.vertices, sampler.indices, self._sorted_faces],
                outputs=[self._sorted_normals],
                device=device,
            )

        # Stage 3: parallel conflict resolution.
        self._solve_hash(seed)

        # Stage 4: compact accepted candidates into the output buffers.
        self._compact()

    def _sort_by_cell(self) -> None:
        """Sort the candidates by grid cell so that spatially adjacent candidates are
        processed together. The phase passes are memory-bound on random hash lookups;
        ordering candidates by cell makes neighboring threads read overlapping 5x5x5
        blocks, which turns those lookups into cache hits and roughly halves the solve
        time. This mirrors the paper's step of sorting the point cloud by cell id."""
        n = self._num_candidates
        device = self._device
        wp.launch(
            _poisson_cellid_kernel,
            dim=n,
            inputs=[self._cand_points, self._grid],
            outputs=[self._sort_keys],
            device=device,
        )
        wp.launch(_poisson_iota_kernel, dim=n, outputs=[self._sort_order], device=device)
        radix_sort_pairs(self._sort_keys, self._sort_order, count=n)
        wp.launch(
            _poisson_gather_kernel,
            dim=n,
            inputs=[self._sort_order, self._cand_points, self._cand_faces, self._cand_uv, self._priority],
            outputs=[self._sorted_points, self._sorted_faces, self._sorted_uv, self._sorted_priority],
            device=device,
        )

    def _solve_hash(self, seed: int) -> None:
        """Single-entry spatial hash + 27 phase groups. Uses the conflict kernel of
        the sampler's metric.

        Memory scales with the sampled surface (only non-empty cells are stored),
        and every conflict check reads a constant 5x5x5 block of the hash.
        """
        n = self._num_candidates
        device = self._device
        # The table holds at least twice the candidate count, which bounds the load factor
        # below 1/2 (distinct cells <= candidates), so linear probing stays short.
        table_size = 2 * n + 1

        self._slot_key.fill_(-1)  # -1 = empty
        self._slot_sample.fill_(-1)
        # Each cell's hash slot belongs to exactly one phase group, so a slot is
        # written in only one of the 27 passes. The per-cell election scratch can
        # therefore be initialized once, not reset per phase.
        self._cell_best.fill_(-1.0)
        self._cell_winner.fill_(n)
        self._status.zero_()
        self._free.zero_()

        wp.launch(
            _poisson_hash_insert_kernel,
            dim=n,
            inputs=[self._sorted_points, self._grid, table_size],
            outputs=[self._slot_key],
            device=device,
        )
        wp.launch(
            _poisson_setup_kernel,
            dim=n,
            inputs=[self._sorted_points, self._grid, table_size, self._slot_key],
            outputs=[self._cand_slot, self._cand_phase],
            device=device,
        )

        # Process the 27 phase groups in a seed-dependent random order to avoid
        # directional bias, as recommended in the paper.
        # NumPy rejects negative seeds, so pass the 32 bits that wp.rand_init() uses.
        rng = np.random.default_rng(seed & 0xFFFFFFFF)
        phase_order = rng.permutation(27)
        for phase_index in phase_order:
            phase = int(phase_index)
            if self._curvature_corrected:
                wp.launch(
                    _poisson_phase_max_curvature_corrected_kernel,
                    dim=n,
                    inputs=[
                        phase,
                        self._sorted_points,
                        self._sorted_normals,
                        self._grid,
                        table_size,
                        self._radius,
                        self._slot_key,
                        self._slot_sample,
                        self._cand_slot,
                        self._cand_phase,
                        self._sorted_priority,
                        self._status,
                        self._free,
                        self._cell_best,
                    ],
                    device=device,
                )
            else:
                wp.launch(
                    _poisson_phase_max_kernel,
                    dim=n,
                    inputs=[
                        phase,
                        self._sorted_points,
                        self._grid,
                        table_size,
                        self._radius,
                        self._slot_key,
                        self._slot_sample,
                        self._cand_slot,
                        self._cand_phase,
                        self._sorted_priority,
                        self._status,
                        self._free,
                        self._cell_best,
                    ],
                    device=device,
                )
            wp.launch(
                _poisson_phase_pick_kernel,
                dim=n,
                inputs=[
                    phase,
                    self._cand_slot,
                    self._cand_phase,
                    self._sorted_priority,
                    self._status,
                    self._free,
                    self._cell_best,
                    self._cell_winner,
                ],
                device=device,
            )
            wp.launch(
                _poisson_phase_accept_kernel,
                dim=n,
                inputs=[
                    phase,
                    self._cand_slot,
                    self._cand_phase,
                    self._status,
                    self._free,
                    self._cell_winner,
                    self._slot_sample,
                ],
                device=device,
            )

    def _compact(self) -> None:
        """Pack the accepted candidates at the front of the output buffers and record their count."""
        n = self._num_candidates
        device = self._device
        error = self._sampler._error
        wp.launch(_poisson_mask_kernel, dim=n, inputs=[self._status, error], outputs=[self._mask], device=device)
        array_scan(self._mask, self._offsets, inclusive=True, temp_storage=self._scan_storage)
        wp.launch(
            _poisson_count_kernel, dim=1, inputs=[self._offsets, error], outputs=[self._sample_count], device=device
        )
        wp.launch(
            _poisson_compact_kernel,
            dim=n,
            inputs=[self._mask, self._offsets, self._sorted_faces, self._sorted_uv, self._sorted_points],
            outputs=[self._faces, self._uv, self._points],
            device=device,
        )

    def validate_sync(self) -> None:
        """Raise ``ValueError`` if the latest :meth:`update` found invalid input, synchronizing the device.

        :meth:`update` cannot raise because it never reads back to the host, so it
        records invalid input on the device instead, and this method reads it.
        """
        _raise_for_error(
            int(self._sampler._error.numpy()[0]),
            supplied_areas=self._sampler._face_areas is not None,
            radius=self._radius,
        )

    def sample_count_sync(self) -> int:
        """Return the number of valid samples after the latest :meth:`update`, synchronizing the device.

        Raises:
            ValueError: If the latest :meth:`update` found invalid input.
        """
        self.validate_sync()
        return int(self._sample_count.numpy()[0])

    def total_area_sync(self) -> float:
        """Return the current total surface area on the host, synchronizing the device.

        Raises:
            ValueError: If the latest :meth:`update` found invalid input.
        """
        self.validate_sync()
        return float(self._sampler.total_area.numpy()[0])


def mesh_sample_poisson_disk(
    vertices,
    indices,
    radius: float,
    *,
    num_candidates: int | None = None,
    candidate_multiplier: float = 12.0,
    seed: int = 0,
    metric: Literal["euclidean", "curvature_corrected"] = "euclidean",
    face_areas=None,
    device: DeviceLike | None = None,
) -> tuple[wp.array, wp.array, wp.array]:
    """Sample a Poisson-disk (blue-noise) point set over a triangle mesh surface.

    Sampling is driven by a target ``radius``: no two returned samples are closer
    than ``radius``, and the number of samples follows from it. This is a
    convenience wrapper that builds a :class:`MeshSamplerPoissonDisk` and reads back
    its sample count, so it synchronizes the device; construct the class directly to
    inspect the sampler, sample again as the vertices move or avoid synchronization.

    Args:
        vertices: Vertex positions, either a :class:`warp.array` of
            :class:`warp.vec3` on ``device`` or an array-like of shape
            ``(num_vertices, 3)``.
        indices: Triangle vertex indices, either a :class:`warp.array` of
            :class:`warp.int32` on ``device`` or an array-like, with shape
            ``(num_triangles, 3)`` or flat with length ``3 * num_triangles``.
        radius: Minimum distance between any two samples, measured with ``metric``.
        num_candidates: Size of the candidate pool. If ``None``, it is set to
            ``candidate_multiplier`` times the theoretical maximal sample count.
        candidate_multiplier: Oversampling factor used when ``num_candidates`` is
            ``None``.
        seed: Seed for candidate generation and priorities.
        metric: Distance in which ``radius`` is measured: ``"euclidean"`` for the
            straight-line distance, or ``"curvature_corrected"`` for a
            normal-based estimate of the distance along the surface. The estimate
            samples the two sides of a thin feature independently only when the
            feature is thicker than about ``0.7 * radius``. See
            :class:`MeshSamplerPoissonDisk`.
        face_areas: Optional precomputed per-triangle areas, forwarded to
            :class:`MeshSamplerUniform`. See :class:`MeshSamplerPoissonDisk`.
        device: Device on which to run. Defaults to the device of ``vertices``
            when it is a :class:`warp.array`, otherwise the current device.

    Returns:
        A tuple ``(faces, uv, points)`` of newly allocated :class:`warp.array`,
        one entry per sample, giving the face index, barycentric coordinates (as
        in :class:`MeshSample`) and position of each sample. The arrays carry no
        gradient.

    Examples:
        Sample a unit square made of two triangles with a spacing of 0.1.

        >>> import warp as wp
        >>> import warp.geometry as geo
        >>> vertices = wp.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=wp.vec3)
        >>> indices = wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32)
        >>> faces, uv, points = geo.mesh_sample_poisson_disk(vertices, indices, radius=0.1)
        >>> faces.shape == uv.shape == points.shape
        True
    """
    sampler = MeshSamplerPoissonDisk(
        vertices,
        indices,
        radius,
        metric=metric,
        face_areas=face_areas,
        num_candidates=num_candidates,
        candidate_multiplier=candidate_multiplier,
        seed=seed,
        device=device,
    )
    count = sampler.sample_count_sync()
    # Copy the samples out of the sampler's buffers, which have room for every candidate
    # and would otherwise stay allocated for as long as the returned arrays.
    return wp.clone(sampler.faces[:count]), wp.clone(sampler.uv[:count]), wp.clone(sampler.points[:count])
