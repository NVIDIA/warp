# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parallel Poisson-disk surface sampling: warp.geometry.mesh_sample_poisson_disk and MeshSamplerPoissonDisk."""

import unittest

import numpy as np

import warp as wp
import warp.geometry as geo
from warp._src.geometry.sampling import _hash_slot0, curvature_corrected_distance
from warp.tests.unittest_utils import *


def _valid(sampler, name):
    """Return the valid prefix of a Poisson-disk sampler's ``points``, ``faces`` or ``uv`` on the host."""
    return getattr(sampler, name).numpy()[: sampler.sample_count_sync()]


def _plane(n=64, size=2.0):
    """Build a flat square mesh of ``size x size`` in the z=0 plane."""
    xs = np.linspace(0.0, size, n)
    xv, yv = np.meshgrid(xs, xs, indexing="ij")
    points = np.stack([xv, yv, np.zeros_like(xv)], axis=-1).reshape(-1, 3).astype(np.float32)
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            b = (i + 1) * n + j
            c = (i + 1) * n + (j + 1)
            d = i * n + (j + 1)
            faces.extend([a, b, c, a, c, d])
    return points, np.array(faces, dtype=np.int32), size * size


def _icosphere(subdiv=3, radius=2.0):
    """Build a subdivided icosphere of the given radius, centered at the origin."""
    t = (1.0 + np.sqrt(5.0)) / 2.0
    verts = [
        [-1, t, 0],
        [1, t, 0],
        [-1, -t, 0],
        [1, -t, 0],
        [0, -1, t],
        [0, 1, t],
        [0, -1, -t],
        [0, 1, -t],
        [t, 0, -1],
        [t, 0, 1],
        [-t, 0, -1],
        [-t, 0, 1],
    ]
    faces = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ]
    verts = [np.array(v, dtype=np.float64) for v in verts]
    for _ in range(subdiv):
        mid: dict = {}
        new_faces = []

        def midpoint(a, b, mid=mid):
            key = (min(a, b), max(a, b))
            if key not in mid:
                mid[key] = len(verts)
                verts.append((verts[a] + verts[b]) * 0.5)
            return mid[key]

        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_faces += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        faces = new_faces
    v = np.array(verts)
    v = (v / np.linalg.norm(v, axis=1, keepdims=True) * radius).astype(np.float32)
    return v, np.array(faces, dtype=np.int32).reshape(-1)


def _two_sheets(n=40, size=1.0, gap=0.065):
    """Two disjoint parallel unit sheets a distance ``gap`` apart (a thin slab).

    They have opposite winding, so their normals face each other.
    """

    def sheet(z, flip):
        xs = np.linspace(0.0, size, n)
        xv, yv = np.meshgrid(xs, xs, indexing="ij")
        pts = np.stack([xv, yv, np.full_like(xv, z)], axis=-1).reshape(-1, 3).astype(np.float32)
        f = []
        for i in range(n - 1):
            for j in range(n - 1):
                a, b = i * n + j, (i + 1) * n + j
                c, d = (i + 1) * n + (j + 1), i * n + (j + 1)
                f += [a, c, b, a, d, c] if flip else [a, b, c, a, c, d]
        return pts, np.array(f, dtype=np.int32)

    p0, f0 = sheet(0.0, False)
    p1, f1 = sheet(gap, True)
    return np.vstack([p0, p1]), np.concatenate([f0, f1 + len(p0)])


@wp.kernel
def _curvature_corrected_distance_kernel(
    p1: wp.array[wp.vec3],
    n1: wp.array[wp.vec3],
    p2: wp.array[wp.vec3],
    n2: wp.array[wp.vec3],
    out: wp.array[wp.float32],
):
    i = wp.tid()
    out[i] = curvature_corrected_distance(p1[i], n1[i], p2[i], n2[i])


def _min_pairwise_distance(pts: np.ndarray, radius: float) -> float:
    """Return the smallest distance between any two distinct points.

    Uses a uniform cell hash so it stays cheap for large point sets. The cell is at
    least ``radius`` wide, so any pair closer than ``radius`` lies in the same or an
    adjacent cell and is never missed.
    """
    if len(pts) < 2:
        return np.inf
    # Cell size = a rough spacing estimate; a point's nearest neighbor is in its
    # own or an adjacent cell.
    span = pts.max(axis=0) - pts.min(axis=0)
    approx = max(np.mean(span) / max(len(pts) ** (1.0 / 2.0), 1.0), 1e-6)
    cell = max(radius, approx)
    keys = np.floor((pts - pts.min(axis=0)) / cell).astype(np.int64)
    buckets: dict = {}
    for idx, k in enumerate(map(tuple, keys)):
        buckets.setdefault(k, []).append(idx)
    best = np.inf
    for (cx, cy, cz), members in buckets.items():
        near = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    near.extend(buckets.get((cx + dx, cy + dy, cz + dz), ()))
        a = pts[members]
        b = pts[near]
        d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
        d[np.equal.outer(members, near)] = np.inf
        if d.size:
            best = min(best, float(d.min()))
    return best


def _pair_correlation(points: np.ndarray, area: float, r_max: float, num_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the bin-center radii and the pair-correlation function of points on a surface.

    The function is the density of point pairs at each separation, normalized so
    that uniformly random points give 1 at every separation.
    """
    distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    distances = distances[~np.eye(len(points), dtype=bool)]
    counts, edges = np.histogram(distances, bins=num_bins, range=(0.0, r_max))
    radii = 0.5 * (edges[:-1] + edges[1:])
    expected = len(points) * (len(points) / area) * 2.0 * np.pi * radii * (r_max / num_bins)
    return radii, counts / expected


@wp.kernel
def _embed_kernel(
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


def test_returns_valid_output(test, device):
    points, faces, _ = _plane(48, 2.0)
    f, uv, pos = geo.mesh_sample_poisson_disk(points, faces, radius=0.12, seed=0, device=device)

    test.assertEqual(f.dtype, wp.int32)
    test.assertEqual(uv.dtype, wp.vec2)
    test.assertEqual(pos.dtype, wp.vec3)
    test.assertEqual(f.shape[0], pos.shape[0])
    test.assertGreater(pos.shape[0], 0)

    uvn = uv.numpy()
    test.assertTrue(np.all(uvn >= 0.0))
    test.assertTrue(np.all(uvn[:, 0] + uvn[:, 1] <= 1.0 + 1e-4))
    # A planar mesh: all samples lie in the plane.
    np.testing.assert_allclose(pos.numpy()[:, 2], 0.0, atol=1e-6)


def test_minimum_distance(test, device):
    # The defining property: no two samples are closer than the radius.
    points, faces, _ = _plane(64, 2.0)
    radius = 0.1
    _, _, pos = geo.mesh_sample_poisson_disk(points, faces, radius=radius, seed=3, device=device)
    mind = _min_pairwise_distance(pos.numpy(), radius)
    test.assertGreaterEqual(mind, radius - 1e-4)


def test_maximal_coverage(test, device):
    # Maximality: essentially every point of the surface is within `radius` of a
    # sample, so no further sample could be inserted.
    points, faces, _ = _plane(64, 2.0)
    radius = 0.1
    sampler = geo.MeshSamplerPoissonDisk(points, faces, radius=radius, seed=2, device=device)
    _, _, probe = geo.mesh_sample_uniform(points, faces, 20000, seed=99, device=device)

    S = _valid(sampler, "points")
    U = probe.numpy()
    # Nearest sample distance for each probe point, computed in blocks.
    covered = 0
    block = 2000
    for i in range(0, len(U), block):
        d = np.linalg.norm(U[i : i + block, None, :] - S[None, :, :], axis=-1).min(axis=1)
        covered += int(np.sum(d < radius))
    frac = covered / len(U)
    test.assertGreater(frac, 0.95)


def test_determinism(test, device):
    points, faces, _ = _plane(48, 2.0)
    a = geo.MeshSamplerPoissonDisk(points, faces, radius=0.12, seed=7, device=device)
    b = geo.MeshSamplerPoissonDisk(points, faces, radius=0.12, seed=7, device=device)
    c = geo.MeshSamplerPoissonDisk(points, faces, radius=0.12, seed=8, device=device)

    test.assertEqual(a.sample_count_sync(), b.sample_count_sync())
    np.testing.assert_array_equal(_valid(a, "points"), _valid(b, "points"))
    # A different seed gives a different set.
    test.assertTrue(
        a.sample_count_sync() != c.sample_count_sync() or not np.array_equal(_valid(a, "points"), _valid(c, "points"))
    )


def test_radius_controls_count(test, device):
    # Halving the radius should roughly quadruple the sample count on a plane.
    points, faces, _ = _plane(64, 2.0)
    n_big = geo.MeshSamplerPoissonDisk(points, faces, radius=0.2, seed=0, device=device).sample_count_sync()
    n_small = geo.MeshSamplerPoissonDisk(points, faces, radius=0.1, seed=0, device=device).sample_count_sync()
    test.assertGreater(n_small, n_big)
    # Count tracks 1/radius^2; expect roughly 4x within a generous band.
    test.assertGreater(n_small / n_big, 2.5)
    test.assertLess(n_small / n_big, 6.0)


def test_count_near_theoretical(test, device):
    # The sample count should be a sizable fraction of the hexagonal-packing max.
    points, faces, area = _plane(80, 2.0)
    radius = 0.08
    n = geo.MeshSamplerPoissonDisk(points, faces, radius=radius, seed=1, device=device).sample_count_sync()
    n_max = area / (0.8660254 * radius * radius)
    ratio = n / n_max
    test.assertGreater(ratio, 0.4)
    test.assertLessEqual(ratio, 1.0 + 1e-6)


def test_pair_correlation_blue_noise(test, device):
    points, faces, area = _plane(80, 2.0)
    radius = 0.08
    sampler = geo.MeshSamplerPoissonDisk(points, faces, radius=radius, seed=5, device=device)
    r, g = _pair_correlation(_valid(sampler, "points"), area, r_max=6.0 * radius, num_bins=40)

    # No pairs closer than the radius: g is ~0 well inside the Poisson disk.
    inside = g[r < 0.85 * radius]
    test.assertLess(float(inside.mean()), 0.05)
    # A blue-noise peak appears just past the radius.
    test.assertGreater(float(g.max()), 1.1)


def test_invalid_radius_raises(test, device):
    points, faces, _ = _plane(16, 1.0)
    with test.assertRaises(ValueError):
        geo.MeshSamplerPoissonDisk(points, faces, radius=0.0, device=device)


def test_invalid_num_candidates_raises(test, device):
    points, faces, _ = _plane(16, 1.0)
    with test.assertRaises(ValueError):
        geo.MeshSamplerPoissonDisk(points, faces, radius=0.1, num_candidates=0, device=device)


def test_function_matches_class(test, device):
    # The convenience function and the class must share defaults, so identical
    # arguments and seed give identical results.
    points, faces, _ = _plane(48, 2.0)
    f, uv, pos = geo.mesh_sample_poisson_disk(points, faces, radius=0.12, seed=1, device=device)
    sampler = geo.MeshSamplerPoissonDisk(points, faces, radius=0.12, seed=1, device=device)
    np.testing.assert_array_equal(f.numpy(), _valid(sampler, "faces"))
    np.testing.assert_array_equal(pos.numpy(), _valid(sampler, "points"))
    np.testing.assert_array_equal(uv.numpy(), _valid(sampler, "uv"))


def test_grid_overflow_raises(test, device):
    """Raise ValueError when the flattened spatial-grid cell ids would overflow int64."""
    # Each axis fits int32 (about 1.7e9 cells) but their product does not fit int64.
    points = np.array([[0, 0, 0], [1.0e6, 0, 0], [0, 1.0e6, 1.0e6]], dtype=np.float32)
    faces = np.array([0, 1, 2], dtype=np.int32)
    with test.assertRaises(ValueError):
        geo.mesh_sample_poisson_disk(points, faces, radius=1.0e-3, num_candidates=16, device=device)


def test_unused_vertex_is_ignored(test, device):
    """Draw the same samples when the vertex array also holds a distant vertex that no triangle uses."""
    points, faces, _ = _plane(16, 1.0)
    padded = np.vstack([points, [[1.0e12, 1.0e12, 1.0e12]]])
    _, _, expected = geo.mesh_sample_poisson_disk(points, faces, radius=0.1, device=device)
    _, _, sampled = geo.mesh_sample_poisson_disk(padded, faces, radius=0.1, device=device)
    np.testing.assert_array_equal(sampled.numpy(), expected.numpy())


def _moved(points, scale, shift):
    """Return ``points`` scaled by ``scale`` and translated by ``shift``."""
    return (np.asarray(points) * scale + np.asarray(shift)).astype(np.float32)


def test_priority_is_independent_of_face_selection(test, device):
    """Keep accepted samples centered in their grid cells, not biased by face order."""
    # Faces of a row-major plane are ordered by position, so a priority that reused the
    # random number selecting each face would favor candidates at one side of every cell.
    points, faces, _ = _plane(128, 1.0)
    radius = 0.01
    sampler = geo.MeshSamplerPoissonDisk(points, faces, radius, seed=0, device=device)
    samples = _valid(sampler, "points").astype(np.float64)
    cell = radius / np.sqrt(3.0)
    fraction = ((samples[:, :2] - points[:, :2].min(axis=0)) / cell) % 1.0
    np.testing.assert_allclose(fraction.mean(axis=0), [0.5, 0.5], atol=0.035)


def test_separated_components_keep_spacing(test, device):
    """Keep samples at least the radius apart on components that are far from each other."""
    square = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    offset = np.array([-1.0e6, 0.0, 0.0], dtype=np.float32)
    points = np.vstack([square, square + offset]).astype(np.float32)
    faces = np.array([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7], dtype=np.int32)
    radius = 0.05
    sampler = geo.MeshSamplerPoissonDisk(points, faces, radius, num_candidates=12000, seed=0, device=device)
    samples = _valid(sampler, "points").astype(np.float64)
    distances = np.linalg.norm(samples[:, None] - samples[None, :], axis=-1)
    np.fill_diagonal(distances, np.inf)
    test.assertEqual(np.count_nonzero(distances < radius - 1.0e-6), 0)


def test_negative_seed(test, device):
    """Accept a negative seed, at construction and for one update, which keeps the sampler's own seed."""
    points, faces, _ = _plane(16, 1.0)
    expected = geo.MeshSamplerPoissonDisk(points, faces, 0.1, seed=-1, device=device)
    sampler = geo.MeshSamplerPoissonDisk(points, faces, 0.1, seed=1, device=device)
    sampler.update(seed=-1)
    np.testing.assert_array_equal(_valid(sampler, "points"), _valid(expected, "points"))
    test.assertEqual(sampler.seed, 1)


def test_update_matches_rebuild(test, device):
    """Match a freshly built sampler after the vertices move in place."""
    points, faces, _ = _plane(48, 2.0)
    vertices = wp.array(points, dtype=wp.vec3, device=device)
    sampler = geo.MeshSamplerPoissonDisk(vertices, faces, 0.1, num_candidates=6000, seed=3, device=device)

    moved = _moved(points, 1.5, [0.25, -1.0, 2.0])
    vertices.assign(moved)
    sampler.update()

    rebuilt = geo.MeshSamplerPoissonDisk(moved, faces, 0.1, num_candidates=6000, seed=3, device=device)
    test.assertEqual(sampler.sample_count_sync(), rebuilt.sample_count_sync())
    np.testing.assert_array_equal(_valid(sampler, "faces"), _valid(rebuilt, "faces"))
    np.testing.assert_allclose(_valid(sampler, "points"), _valid(rebuilt, "points"), atol=1.0e-6)


def test_update_in_cuda_graph(test, device):
    """Replay a captured update on vertices that have moved, matching a rebuild."""
    points, faces, _ = _plane(48, 2.0)
    vertices = wp.array(points, dtype=wp.vec3, device=device)
    sampler = geo.MeshSamplerPoissonDisk(vertices, faces, 0.1, num_candidates=6000, seed=3, device=device)

    # Load the module that holds the captured kernels up front; loading during capture
    # crashes on CUDA drivers older than 12.3.
    wp.load_module("warp.geometry.sampling", device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        sampler.update()

    for scale in (1.5, 0.75):
        moved = _moved(points, scale, [0.25, -1.0, 2.0])
        vertices.assign(moved)
        wp.capture_launch(capture.graph)

        rebuilt = geo.MeshSamplerPoissonDisk(moved, faces, 0.1, num_candidates=6000, seed=3, device=device)
        test.assertEqual(sampler.sample_count_sync(), rebuilt.sample_count_sync())
        np.testing.assert_array_equal(_valid(sampler, "faces"), _valid(rebuilt, "faces"))
        np.testing.assert_allclose(_valid(sampler, "points"), _valid(rebuilt, "points"), atol=1.0e-6)


def test_update_reports_invalid_vertices_on_read(test, device):
    """Raise ValueError when a vertex becomes non-finite, on the next host read."""
    points, faces, _ = _plane(16, 1.0)
    vertices = wp.array(points, dtype=wp.vec3, device=device)
    sampler = geo.MeshSamplerPoissonDisk(vertices, faces, 0.1, num_candidates=1000, device=device)

    broken = points.copy()
    broken[5, 0] = np.nan
    vertices.assign(broken)
    sampler.update()
    with test.assertRaises(ValueError):
        sampler.sample_count_sync()
    with test.assertRaises(ValueError):
        sampler.validate_sync()

    vertices.assign(points)
    sampler.update()
    test.assertGreater(sampler.sample_count_sync(), 0)


def test_total_area_follows_update(test, device):
    """Refresh the device-side total area on update, readable on the host through total_area_sync."""
    points, faces, area = _plane(16, 1.0)
    vertices = wp.array(points, dtype=wp.vec3, device=device)
    sampler = geo.MeshSamplerPoissonDisk(vertices, faces, 0.1, num_candidates=1000, device=device)
    np.testing.assert_allclose(sampler.total_area.numpy(), [area], rtol=1.0e-6)

    vertices.assign(_moved(points, 2.0, [0.0, 0.0, 0.0]))
    sampler.update()
    np.testing.assert_allclose(sampler.total_area.numpy(), [4.0 * area], rtol=1.0e-6)
    test.assertAlmostEqual(sampler.total_area_sync(), 4.0 * area, places=5)


def test_sample_arrays_hold_valid_prefix(test, device):
    """Keep full-capacity sample arrays on the device, with the valid count in sample_count."""
    points, faces, _ = _plane(32, 1.0)
    sampler = geo.MeshSamplerPoissonDisk(points, faces, 0.1, device=device)
    count = sampler.sample_count_sync()
    test.assertEqual(count, int(sampler.sample_count.numpy()[0]))
    test.assertGreater(count, 0)
    for name in ("points", "faces", "uv"):
        test.assertEqual(getattr(sampler, name).shape[0], sampler.num_candidates)
    _, _, pos = geo.mesh_sample_poisson_disk(points, faces, 0.1, device=device)
    test.assertEqual(pos.shape[0], count)
    np.testing.assert_array_equal(pos.numpy(), sampler.points.numpy()[:count])


def test_curvature_corrected_distance_exact_on_sphere(test, device):
    # The estimate is exact on a sphere: it equals the arc length R*theta.
    R = 3.0
    rng = np.random.default_rng(0)
    a = rng.standard_normal((2000, 3))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = rng.standard_normal((2000, 3))
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    p1 = wp.array(R * a, dtype=wp.vec3, device=device)
    p2 = wp.array(R * b, dtype=wp.vec3, device=device)
    n1 = wp.array(a.astype(np.float32), dtype=wp.vec3, device=device)
    n2 = wp.array(b.astype(np.float32), dtype=wp.vec3, device=device)
    out = wp.empty(2000, dtype=wp.float32, device=device)
    wp.launch(_curvature_corrected_distance_kernel, dim=2000, inputs=[p1, n1, p2, n2], outputs=[out], device=device)

    true_geodesic = R * np.arccos(np.clip(np.sum(a * b, axis=1), -1.0, 1.0))
    np.testing.assert_allclose(out.numpy(), true_geodesic, rtol=2e-5, atol=1e-4)


def test_curvature_corrected_flat_equals_euclidean(test, device):
    # On a flat sheet the normals are constant, so the correction vanishes and the
    # result should match the Euclidean sampler exactly for the same seed.
    points, faces, _ = _plane(48, 2.0)
    e = geo.MeshSamplerPoissonDisk(points, faces, radius=0.12, seed=3, metric="euclidean", device=device)
    c = geo.MeshSamplerPoissonDisk(points, faces, radius=0.12, seed=3, metric="curvature_corrected", device=device)
    test.assertEqual(e.metric, "euclidean")
    test.assertEqual(c.metric, "curvature_corrected")
    test.assertEqual(e.sample_count_sync(), c.sample_count_sync())
    np.testing.assert_array_equal(_valid(e, "points"), _valid(c, "points"))


def test_curvature_corrected_spacing_on_sphere(test, device):
    # On a sphere the estimate is exact, so samples drawn with the curvature-corrected
    # metric must be at least `radius` apart in geodesic distance (arc length).
    R = 2.0
    verts, faces = _icosphere(subdiv=4, radius=R)
    radius = 0.35
    sampler = geo.MeshSamplerPoissonDisk(
        verts, faces, radius=radius, seed=0, metric="curvature_corrected", device=device
    )
    P = _valid(sampler, "points")
    test.assertGreater(sampler.sample_count_sync(), 0)
    dirs = P / np.linalg.norm(P, axis=1, keepdims=True)
    # Nearest-neighbor geodesic distance for each sample.
    for i in range(0, len(P), 512):
        block = dirs[i : i + 512]
        cos = np.clip(block @ dirs.T, -1.0, 1.0)
        cos[np.arange(len(block)), np.arange(i, i + len(block))] = -1.0  # exclude self
        nn_geo = R * np.arccos(cos.max(axis=1))
        test.assertGreaterEqual(float(nn_geo.min()), radius - 2e-2)


def test_curvature_corrected_separates_thin_feature(test, device):
    """Place more samples on a thin slab with the curvature-corrected metric than with the Euclidean one."""
    # The gap is 0.65 of the radius: wide enough for the correction to stop most
    # conflicts between the two sheets, which the Euclidean metric keeps.
    radius = 0.1
    points, faces = _two_sheets(n=40, size=1.0, gap=0.065)
    counts = {
        metric: geo.MeshSamplerPoissonDisk(
            points, faces, radius=radius, seed=0, metric=metric, device=device
        ).sample_count_sync()
        for metric in ("euclidean", "curvature_corrected")
    }
    test.assertGreater(counts["curvature_corrected"], 1.1 * counts["euclidean"])


def test_invalid_metric_raises(test, device):
    """Raise ValueError for a metric the sampler does not provide."""
    points, faces, _ = _plane(16, 1.0)
    with test.assertRaisesRegex(ValueError, "metric"):
        geo.MeshSamplerPoissonDisk(points, faces, radius=0.1, metric="geodesic", device=device)


def test_fixed_settings_are_read_only(test, device):
    """Reject assignment to settings fixed at construction, and apply an assigned seed on update."""
    points, faces, _ = _plane(32, 1.0)
    sampler = geo.MeshSamplerPoissonDisk(points, faces, 0.1, seed=1, device=device)
    for name, value in (("radius", 0.2), ("metric", "curvature_corrected"), ("num_candidates", 10)):
        with test.assertRaises(AttributeError):
            setattr(sampler, name, value)

    sampler.seed = 5
    sampler.update()
    rebuilt = geo.MeshSamplerPoissonDisk(points, faces, 0.1, seed=5, device=device)
    np.testing.assert_array_equal(_valid(sampler, "points"), _valid(rebuilt, "points"))


def test_embed_sample_follows_moved_vertices(test, device):
    """Evaluate Poisson-disk samples on moved vertices from the sampler's public arrays."""
    points, faces, _ = _plane(32, 1.0)
    vertices = wp.array(points, dtype=wp.vec3, device=device)
    sampler = geo.MeshSamplerPoissonDisk(vertices, faces, 0.1, device=device)
    count = sampler.sample_count_sync()
    sampled = _valid(sampler, "points")
    embedded = wp.empty(count, dtype=wp.vec3, device=device)
    inputs = [sampler.vertices, sampler.indices, sampler.faces, sampler.uv]

    wp.launch(_embed_kernel, dim=count, inputs=inputs, outputs=[embedded], device=device)
    np.testing.assert_allclose(embedded.numpy(), sampled, atol=1.0e-6)

    # The same samples follow the vertices without another update.
    shift = np.array([0.5, -1.0, 2.0], dtype=np.float32)
    vertices.assign(points + shift)
    wp.launch(_embed_kernel, dim=count, inputs=inputs, outputs=[embedded], device=device)
    np.testing.assert_allclose(embedded.numpy(), sampled + shift, atol=1.0e-6)


def test_function_returns_arrays_sized_to_samples(test, device):
    """Hold only the memory of the returned samples, not of the candidate pool they were drawn from."""
    points, faces, _ = _plane(32, 1.0)
    vertices = wp.array(points, dtype=wp.vec3, device=device)
    indices = wp.array(faces, dtype=wp.int32, device=device)

    used = wp.get_mempool_used_mem_current(device)
    f, uv, pos = geo.mesh_sample_poisson_disk(vertices, indices, 0.01, device=device)
    held = wp.get_mempool_used_mem_current(device) - used

    count = pos.shape[0]
    test.assertEqual((f.shape[0], uv.shape[0]), (count, count))
    # A face index, barycentric coordinates and a position take 24 bytes per sample.
    # The candidate pool has room for over 20 times as many entries.
    test.assertLess(held, 4 * 24 * count)


def test_face_areas_forwarded(test, device):
    # face_areas passes through to the internal MeshSamplerUniform; supplying the true
    # areas must reproduce the default result for the same seed.
    points, faces, _ = _plane(48, 2.0)
    tri = faces.reshape(-1, 3)
    v0, v1, v2 = points[tri[:, 0]], points[tri[:, 1]], points[tri[:, 2]]
    areas = (0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)).astype(np.float32)

    default = geo.MeshSamplerPoissonDisk(points, faces, radius=0.12, seed=0, device=device)
    provided = geo.MeshSamplerPoissonDisk(points, faces, radius=0.12, seed=0, face_areas=areas, device=device)
    test.assertEqual(default.sample_count_sync(), provided.sample_count_sync())
    np.testing.assert_array_equal(_valid(default, "points"), _valid(provided, "points"))


def test_scale_regression(test, device):
    # Regression at scale: a fine radius drives a large candidate pool (~10^6 on
    # CUDA), verifying the sampler still returns a valid, maximal set at size.
    n = 96 if device.is_cpu else 200
    radius = 0.06 if device.is_cpu else 0.02
    points, faces, area = _plane(n, 4.0)

    sampler = geo.MeshSamplerPoissonDisk(points, faces, radius=radius, seed=0, device=device)

    num = sampler.sample_count_sync()
    n_max = area / (0.8660254 * radius * radius)
    test.assertGreater(num, 0)
    test.assertLessEqual(num / n_max, 1.0 + 1e-6)
    # The blue-noise minimum-distance property must still hold at scale.
    mind = _min_pairwise_distance(_valid(sampler, "points"), radius)
    test.assertGreaterEqual(mind, radius - 1e-4)


@wp.kernel
def _hash_slot_kernel(keys: wp.array[wp.int64], table_size: wp.int32, slots: wp.array[wp.int32]):
    i = wp.tid()
    slots[i] = _hash_slot0(keys[i], table_size)


def test_hash_slots_for_large_cell_ids(test, device):
    """Hash cell ids past the int64 overflow of the multiplicative mix into valid slots."""
    table_size = 1021
    small = [0, 1, 2, 12345, 3_000_000_000]
    large = [3_500_000_000, 10**12, 10**14, 2**62 + 7]
    keys = wp.array(small + large, dtype=wp.int64, device=device)
    slots = wp.empty(len(small) + len(large), dtype=wp.int32, device=device)
    wp.launch(_hash_slot_kernel, dim=len(small) + len(large), inputs=[keys, table_size], outputs=[slots], device=device)
    got = slots.numpy()

    def reference(key):
        m = (key * 2654435761) % 2**64
        return (m ^ (m >> 21)) % table_size

    # Below the overflow the slots are the ones the previous int64 mix gave, so tables built
    # for ordinary scenes are unchanged; above it they stay in range.
    np.testing.assert_array_equal(got, [reference(k) for k in small + large])
    test.assertTrue(np.all((got >= 0) & (got < table_size)))


@wp.kernel
def _decrement_counter_kernel(counter: wp.array[wp.int32]):
    counter[0] = counter[0] - 1


def test_update_in_conditional_graph(test, device):
    """Replay update() captured in a conditional graph body, where CUDA rejects allocations."""
    if not wp.is_conditional_graph_supported():
        test.skipTest("Conditional graph nodes not supported")
    points, faces, _ = _plane(48, 2.0)
    vertices = wp.array(points, dtype=wp.vec3, device=device)
    sampler = geo.MeshSamplerPoissonDisk(vertices, faces, radius=0.12, seed=7, device=device)
    expected = _valid(sampler, "points")
    counter = wp.empty(1, dtype=wp.int32, device=device)

    def body():
        sampler.update()
        wp.launch(_decrement_counter_kernel, dim=1, inputs=[counter], device=device)

    wp.load_module("warp.geometry.sampling", device=device)
    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        counter.fill_(1)
        wp.capture_while(counter, while_body=body)
    wp.capture_launch(capture.graph)

    # Replaying with the same seed on the same vertices reproduces the samples.
    np.testing.assert_array_equal(_valid(sampler, "points"), expected)


devices = get_test_devices()
cuda_devices_with_mempool = get_cuda_test_devices_with_mempool()


class TestGeometryPoisson(unittest.TestCase):
    pass


add_function_test(TestGeometryPoisson, "test_returns_valid_output", test_returns_valid_output, devices=devices)
add_function_test(TestGeometryPoisson, "test_minimum_distance", test_minimum_distance, devices=devices)
add_function_test(TestGeometryPoisson, "test_maximal_coverage", test_maximal_coverage, devices=devices)
add_function_test(TestGeometryPoisson, "test_determinism", test_determinism, devices=devices)
add_function_test(TestGeometryPoisson, "test_radius_controls_count", test_radius_controls_count, devices=devices)
add_function_test(TestGeometryPoisson, "test_count_near_theoretical", test_count_near_theoretical, devices=devices)
add_function_test(
    TestGeometryPoisson, "test_pair_correlation_blue_noise", test_pair_correlation_blue_noise, devices=devices
)
add_function_test(TestGeometryPoisson, "test_invalid_radius_raises", test_invalid_radius_raises, devices=devices)
add_function_test(
    TestGeometryPoisson, "test_invalid_num_candidates_raises", test_invalid_num_candidates_raises, devices=devices
)
add_function_test(TestGeometryPoisson, "test_function_matches_class", test_function_matches_class, devices=devices)
add_function_test(TestGeometryPoisson, "test_face_areas_forwarded", test_face_areas_forwarded, devices=devices)
add_function_test(
    TestGeometryPoisson, "test_hash_slots_for_large_cell_ids", test_hash_slots_for_large_cell_ids, devices=devices
)
add_function_test(
    TestGeometryPoisson,
    "test_update_in_conditional_graph",
    test_update_in_conditional_graph,
    devices=cuda_devices_with_mempool,
)
add_function_test(
    TestGeometryPoisson,
    "test_curvature_corrected_distance_exact_on_sphere",
    test_curvature_corrected_distance_exact_on_sphere,
    devices=devices,
)
add_function_test(
    TestGeometryPoisson,
    "test_curvature_corrected_flat_equals_euclidean",
    test_curvature_corrected_flat_equals_euclidean,
    devices=devices,
)
add_function_test(
    TestGeometryPoisson,
    "test_curvature_corrected_spacing_on_sphere",
    test_curvature_corrected_spacing_on_sphere,
    devices=devices,
)
add_function_test(
    TestGeometryPoisson,
    "test_curvature_corrected_separates_thin_feature",
    test_curvature_corrected_separates_thin_feature,
    devices=devices,
)
add_function_test(TestGeometryPoisson, "test_invalid_metric_raises", test_invalid_metric_raises, devices=devices)
add_function_test(
    TestGeometryPoisson, "test_fixed_settings_are_read_only", test_fixed_settings_are_read_only, devices=devices
)
add_function_test(
    TestGeometryPoisson,
    "test_embed_sample_follows_moved_vertices",
    test_embed_sample_follows_moved_vertices,
    devices=devices,
)
add_function_test(
    TestGeometryPoisson,
    "test_function_returns_arrays_sized_to_samples",
    test_function_returns_arrays_sized_to_samples,
    devices=cuda_devices_with_mempool,
)
add_function_test(
    TestGeometryPoisson,
    "test_priority_is_independent_of_face_selection",
    test_priority_is_independent_of_face_selection,
    devices=devices,
)
add_function_test(
    TestGeometryPoisson,
    "test_separated_components_keep_spacing",
    test_separated_components_keep_spacing,
    devices=devices,
)
add_function_test(TestGeometryPoisson, "test_negative_seed", test_negative_seed, devices=devices)
add_function_test(TestGeometryPoisson, "test_update_matches_rebuild", test_update_matches_rebuild, devices=devices)
add_function_test(
    TestGeometryPoisson, "test_update_in_cuda_graph", test_update_in_cuda_graph, devices=cuda_devices_with_mempool
)
add_function_test(
    TestGeometryPoisson,
    "test_update_reports_invalid_vertices_on_read",
    test_update_reports_invalid_vertices_on_read,
    devices=devices,
)
add_function_test(
    TestGeometryPoisson, "test_total_area_follows_update", test_total_area_follows_update, devices=devices
)
add_function_test(
    TestGeometryPoisson, "test_sample_arrays_hold_valid_prefix", test_sample_arrays_hold_valid_prefix, devices=devices
)
add_function_test(TestGeometryPoisson, "test_grid_overflow_raises", test_grid_overflow_raises, devices=devices)
add_function_test(TestGeometryPoisson, "test_unused_vertex_is_ignored", test_unused_vertex_is_ignored, devices=devices)
add_function_test(TestGeometryPoisson, "test_scale_regression", test_scale_regression, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
