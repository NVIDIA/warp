# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Closest-point queries against an exact oracle, and their gradients."""

import unittest
from fractions import Fraction
from itertools import combinations, permutations
from typing import Any

import numpy as np

import warp as wp
import warp.autograd
import warp.geometry
from warp.tests.unittest_utils import add_function_test, get_test_devices

# Number of points of the first and of the second shape of each query.
SHAPES = {"point_tri": (1, 3), "seg_seg": (2, 2), "seg_tri": (2, 3)}
KINDS = {name: index for index, name in enumerate(SHAPES)}
# Feature of a segment or a triangle from the vertices that carry a positive weight.
FEATURES = {
    2: {(0,): 0, (1,): 1, (0, 1): 2},
    3: {(0,): 0, (1,): 1, (2,): 2, (0, 1): 3, (0, 2): 4, (1, 2): 5, (0, 1, 2): 6},
}


@wp.kernel
def query_kernel(
    points: wp.array2d[Any],
    kind: int,
    coordinates: wp.array2d[Any],
    distances: wp.array[Any],
    features: wp.array2d[int],
):
    # Each row of points holds the first shape, then the second. The coordinates
    # are the segment parameters, then the two triangle weights. The features of
    # the first and of the second shape go in that order.
    i = wp.tid()
    if kind == 0:
        bary, d2, feature = wp.geometry.closest_point_point_tri(points[i, 0], points[i, 1], points[i, 2], points[i, 3])
        coordinates[i, 0] = bary[0]
        coordinates[i, 1] = bary[1]
        distances[i] = d2
        features[i, 1] = feature
    elif kind == 1:
        s, t, d2, p_feature, q_feature = wp.geometry.closest_point_seg_seg(
            points[i, 0], points[i, 1], points[i, 2], points[i, 3]
        )
        coordinates[i, 0] = s
        coordinates[i, 1] = t
        distances[i] = d2
        features[i, 0] = p_feature
        features[i, 1] = q_feature
    else:
        t, bary, d2, seg_feature, tri_feature = wp.geometry.closest_point_seg_tri(
            points[i, 0], points[i, 1], points[i, 2], points[i, 3], points[i, 4]
        )
        coordinates[i, 0] = t
        coordinates[i, 1] = bary[0]
        coordinates[i, 2] = bary[1]
        distances[i] = d2
        features[i, 0] = seg_feature
        features[i, 1] = tri_feature


for vector, scalar in ((wp.vec3, wp.float32), (wp.vec3d, wp.float64)):
    wp.overload(query_kernel, [wp.array2d[vector], int, wp.array2d[scalar], wp.array[scalar], wp.array2d[int]])


def launch_query(kind, points, device, dtype, requires_grad=False):
    """Return the kernel inputs and outputs for one launch of a query on rows of points."""
    vector, scalar = (wp.vec3, wp.float32) if dtype == np.float32 else (wp.vec3d, wp.float64)
    data = wp.array(np.asarray(points, dtype=dtype), dtype=vector, device=device, requires_grad=requires_grad)
    n = data.shape[0]
    outputs = [
        wp.zeros((n, 3), dtype=scalar, device=device, requires_grad=requires_grad),
        wp.zeros(n, dtype=scalar, device=device, requires_grad=requires_grad),
        wp.zeros((n, 2), dtype=int, device=device),
    ]
    return [data, KINDS[kind]], outputs


def evaluate(kind, points, device, dtype):
    """Return the coordinates, squared distances and features of a query on rows of points."""
    inputs, outputs = launch_query(kind, points, device, dtype)
    wp.launch(query_kernel, len(points), inputs=inputs, outputs=outputs, device=device)
    return [output.numpy() for output in outputs]


def solve_exact(matrix, rhs):
    """Solve a rational linear system by Gaussian elimination; return ``None`` if it is singular."""
    n = len(rhs)
    rows = [[*row, rhs[i]] for i, row in enumerate(matrix)]
    for j in range(n):
        pivot = next((i for i in range(j, n) if rows[i][j]), None)
        if pivot is None:
            return None
        rows[j], rows[pivot] = rows[pivot], rows[j]
        rows[j] = [x / rows[j][j] for x in rows[j]]
        for i in range(n):
            if i != j:
                rows[i] = [x - rows[i][j] * y for x, y in zip(rows[i], rows[j], strict=True)]
    return [row[-1] for row in rows]


def exact_closest(first, second):
    """Return the squared distance of two simplices, the weights of a closest pair, and whether they are unique.

    Enumerates the active sets of the convex quadratic program in rational
    arithmetic on the given floats, independently of the queries' region tests.
    """
    shapes = [[[Fraction(float(x)) for x in point] for point in shape] for shape in (first, second)]
    best, unique = None, True
    for na in range(1, len(first) + 1):
        for ia in combinations(range(len(first)), na):
            for nb in range(1, len(second) + 1):
                for ib in combinations(range(len(second)), nb):
                    r = [shapes[0][ia[0]][k] - shapes[1][ib[0]][k] for k in range(3)]
                    columns = [[shapes[0][j][k] - shapes[0][ia[0]][k] for k in range(3)] for j in ia[1:]]
                    columns += [[shapes[1][ib[0]][k] - shapes[1][j][k] for k in range(3)] for j in ib[1:]]
                    z = []
                    if columns:
                        gram = [[sum(x * y for x, y in zip(a, b, strict=True)) for b in columns] for a in columns]
                        z = solve_exact(gram, [-sum(x * y for x, y in zip(a, r, strict=True)) for a in columns])
                        if z is None or min(z) < 0 or sum(z[: na - 1]) > 1 or sum(z[na - 1 :]) > 1:
                            continue
                        r = [r[k] + sum(z[j] * columns[j][k] for j in range(len(columns))) for k in range(3)]
                    weights = [[Fraction(0)] * len(first), [Fraction(0)] * len(second)]
                    for shape, indices, part in ((0, ia, z[: na - 1]), (1, ib, z[na - 1 :])):
                        weights[shape][indices[0]] = 1 - sum(part)
                        for j, value in zip(indices[1:], part, strict=True):
                            weights[shape][j] = value
                    d2 = sum(x * x for x in r)
                    if best is None or d2 < best[0]:
                        best, unique = (d2, weights), True
                    elif d2 == best[0] and weights != best[1]:
                        unique = False
    return float(best[0]), [np.array(w, dtype=np.float64) for w in best[1]], unique


def check(test, kind, cases, device, dtypes=(np.float32, np.float64)):
    """Compare a query with the exact oracle on rows of points."""
    first, second = SHAPES[kind]
    feature = wp.geometry.TriangleFeature
    for dtype in dtypes:
        tol = 4e-6 if dtype == np.float32 else 2e-13
        points = np.asarray(cases, dtype=dtype)
        coordinates, distances, features = evaluate(kind, points, device, dtype)
        test.assertTrue(np.isfinite(coordinates).all() and np.isfinite(distances).all())
        test.assertTrue((coordinates >= 0).all() and (coordinates <= 1).all())
        # A segment feature is its parameter: exactly zero, exactly one, or between.
        for column in range(first - 1 + (second == 2)):
            parameter = coordinates[:, column]
            np.testing.assert_array_equal(
                features[:, column], np.where(parameter == 0, 0, np.where(parameter == 1, 1, 2))
            )
        if second == 3:
            # A triangle weight is exactly zero where the feature does not involve its vertex.
            v, w, tri = coordinates[:, first - 1], coordinates[:, first], features[:, 1]
            test.assertTrue((v + w <= 1 + tol).all())
            test.assertFalse(v[np.isin(tri, (feature.VERTEX_0, feature.VERTEX_2, feature.EDGE_02))].any())
            test.assertFalse(w[np.isin(tri, (feature.VERTEX_0, feature.VERTEX_1, feature.EDGE_01))].any())
        for i, case in enumerate(points.astype(np.float64)):
            shapes = (case[:first], case[first:])
            expected_d2, expected_weights, unique = exact_closest(*shapes)
            scale2 = max(np.sum((case - case[0]) ** 2, axis=1).max(), expected_d2)
            message = f"{kind} {np.dtype(dtype).name} case {i}: {case.tolist()}"
            test.assertLessEqual(abs(float(distances[i]) - expected_d2), tol * scale2, msg=message)
            c = coordinates[i].astype(np.float64)
            v, w = c[first - 1], c[first]
            weights = [
                np.array([1.0]) if first == 1 else np.array([1 - c[0], c[0]]),
                np.array([1 - c[1], c[1]]) if second == 2 else np.array([1 - v - w, v, w]),
            ]
            # The returned witnesses are as far apart as the returned distance says.
            gap = weights[0] @ shapes[0] - weights[1] @ shapes[1]
            test.assertLessEqual(abs(gap @ gap - expected_d2), tol * scale2, msg=message)
            if unique:
                if kind == "point_tri":
                    np.testing.assert_allclose(
                        weights[1] @ shapes[1],
                        expected_weights[1] @ shapes[1],
                        atol=tol * np.sqrt(scale2),
                        err_msg=message,
                    )
                expected = [FEATURES[len(w)][tuple(np.flatnonzero(w > 0))] for w in expected_weights if len(w) > 1]
                test.assertEqual(features[i, 2 - len(expected) :].tolist(), expected, msg=message)


def test_closest_point_tri_regions(test, device):
    """Classify a query point in each of the seven regions of a triangle."""
    tri = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    points = ([-1, -1, 1], [2, -1, 1], [-1, 2, 1], [0.25, -1, 1], [-1, 0.25, 1], [1, 1, 1], [0.25, 0.25, 1])
    check(test, "point_tri", [[p, *order] for p in points for order in permutations(tri)], device)


def test_closest_special_cases(test, device):
    """Handle degenerate, thin, parallel, piercing and boundary inputs."""
    tri = [[0, 0, 0], [2, 0, 0], [0, 2, 0]]
    thin = [[0, 0, 0], [1, 0, 0], [0.5, 1e-7, 0]]
    cases = {
        "point_tri": [
            [[0.5, 1, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],  # a triangle collapsed to a point
            [[0.5, 1, 0], [0, 0, 0], [1, 0, 0], [2, 0, 0]],  # a collinear triangle
            [[0.5, 2.5e-8, 0.125], *thin],  # above the face of a thin triangle
            [[0.5, -1, 1], *thin],  # beside its long edge
            [[1, 0, 1], *tri],  # exactly above an edge
            # On an open edge, closer to a vertex than the weights resolve: they round to those of the vertex.
            [[-(2.0**-60), -1, 0.5], [-1, 0, 0], [0, 0, 0], [-1, 1, 0]],
            [[0, 0, 1], *tri],  # exactly above a vertex
            # Beyond the midpoint of an edge so short that the projections onto the other two edges cannot resolve it.
            [[2, 2.0**-21, 0], [0, 0, 0], [1, 0, 0], [1, 2.0**-20, 0]],
            [[2, 2.0**-31, 0], [0, 0, 0], [1, 0, 0], [1, 2.0**-30, 0]],
        ],
        "seg_seg": [
            [[-1, 0, 0], [1, 0, 0], [0, -1, 1], [0, 1, 1]],  # crossing above each other
            [[0, 0, 0], [2, 0, 0], [1, 0, 1], [3, 0, 1]],  # parallel and overlapping
            [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]],  # collinear and apart
            [[-1, 0, 0], [1, 0, 0], [0, 0, 2], [0, 0, 1]],  # an endpoint over an interior
            [[0, 0, 0], [0, 0, 0], [-1, 0, 1], [1, 0, 1]],  # a zero-length segment
            [[1, 2, 3], [1, 2, 3], [1, 2, 3], [1, 2, 3]],  # two coincident points
        ],
        "seg_tri": [
            [[0.5, 0.5, -1], [0.5, 0.5, 1], *tri],  # piercing the face
            [[1, 0, -1], [1, 0, 1], *tri],  # piercing an edge
            [[0, 0, -1], [0, 0, 1], *tri],  # piercing a vertex
            [[-1, 0.25, 1], [0.5, 0.25, 1], *tri],  # parallel to the face and partly above it
            [[-1, 0.25, 0], [0.5, 0.25, 0], *tri],  # coplanar and overlapping
            [[3, 3, 0], [4, 4, 0], *tri],  # coplanar and apart
            [[0.5, 0.5, 3], [0.5, 0.5, 1], *tri],  # an endpoint over the face
            [[0.5, 2.5e-8, -1], [0.5, 2.5e-8, 1], *thin],  # piercing a thin triangle
            [[0, 0, 1], [1, 0, 1], [0, 0, 0], [1, 0, 0], [2, 0, 0]],  # above a collinear triangle
        ],
    }
    for kind, rows in cases.items():
        check(test, kind, rows, device)


def test_closest_random(test, device):
    """Agree with the exact oracle on random and on grid-aligned inputs."""
    rng = np.random.default_rng(25)
    for kind, (first, second) in SHAPES.items():
        shape = (16, first + second, 3)
        # Grid-aligned points make exact ties and degenerate shapes common.
        check(test, kind, np.concatenate((rng.normal(size=shape), rng.integers(-4, 5, size=shape) * 0.25)), device)


def test_closest_scales(test, device):
    """Stay accurate at small and large input scales."""
    tri = [[0, 0, 0], [2, 0, 0], [0, 2, 0]]
    thin = [[0, 0, 0], [1, 0, 0], [0.5, 1e-3, 0]]
    cases = {
        "point_tri": [
            [[0.5, 2.5e-4, 0.125], *thin],
            [[0.5, -1e-3, 1], *thin],
            [[-1, 0, 0], *thin],
            [[0.5, 0.5, 1], *tri],
        ],
        "seg_seg": [[[-1, 0, 0], [1, 0, 0], [0, -1, 1], [0, 1, 1]], [[0, 0, 0], [1, 0, 0], [2, 1, 0], [3, 3, 1]]],
        "seg_tri": [[[0.5, 0.5, -1], [0.5, 0.5, 1], *tri], [[3, 0.5, 1], [4, 2, 3], *tri]],
    }
    # The point-triangle query rescales triangles outside 1e-4 to 1e4 in float32
    # and outside 1e-32 to 1e32 in float64. The segment queries do not rescale,
    # and these scales are inside their float32 range.
    for kind, float32_exponents, float64_exponents in (
        ("point_tri", (-15, 15), (-90, 90)),
        ("seg_seg", (-9, 8), (-9, 8)),
        ("seg_tri", (-9, 8), (-9, 8)),
    ):
        for dtype, exponents in ((np.float32, float32_exponents), (np.float64, float64_exponents)):
            rows = [np.array(row) * 10.0**exponent for row in cases[kind] for exponent in exponents]
            check(test, kind, rows, device, dtypes=(dtype,))


def test_closest_point_tri_far_point(test, device):
    """Treat a small triangle with a far query point like the same shape at a larger scale."""
    # A triangle this small is scaled up for the products of its own edges. A
    # query point this far away already makes the products of edges and offsets
    # large, and scaling those up as well would overflow float32. Multiplying
    # every coordinate by a power of two is exact, so the feature and weights
    # must equal those of an enlarged copy whose triangle needs no rescaling.
    rng = np.random.default_rng(5150)
    cases = []
    for size in (1e-5, 1e-7):
        for distance in (1e6, 1e8):
            for _ in range(8):
                direction = rng.normal(size=3)
                direction /= np.linalg.norm(direction)
                cases.append([direction * distance, *(rng.normal(size=(3, 3)) * size)])
    enlarge = 2.0**20
    for dtype in (np.float32, np.float64):
        small = np.asarray(cases, dtype=dtype)
        coordinates, distances, features = evaluate("point_tri", small, device, dtype)
        enlarged = evaluate("point_tri", small * dtype(enlarge), device, dtype)
        np.testing.assert_array_equal(features, enlarged[2])
        np.testing.assert_array_equal(coordinates, enlarged[0])
        np.testing.assert_array_equal(distances.astype(np.float64) * enlarge**2, enlarged[1])


def test_closest_edge_next_to_vertex(test, device):
    """Return the open edge when the closest triangle point is next to a vertex."""
    # The closest triangle point lies on the open edge far-corner, a small
    # offset from corner. The other edge through corner is closest at corner
    # itself, at a squared distance equal to within rounding, so the rounded
    # distances cannot tell the two apart.
    far, corner, third = (-1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (-1.0, 1.0, 0.0)
    cases = []
    for tri in permutations((far, corner, third)):
        for y in (0.125, 1.0):
            for z in (-0.75, 1.5):
                start = (-(2.0**-16), -y, z)
                cases.append([start, (start[0], -y - 1.0, z + np.sign(z)), *tri])
    check(test, "seg_tri", cases, device)


def test_closest_gradients(test, device):
    """Match finite differences for the gradients of each query."""
    tri = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    big = [[0, 0, 0], [2, 0, 0], [0, 2, 0]]
    width = 5e-3
    cases = {
        # One point in each region of a triangle, then one above the face of a thin triangle.
        "point_tri": [
            *([p, *tri] for p in ([0.2, 0.3, 0.7], [0.3, -0.4, 0.6], [-0.4, 0.3, 0.6], [0.8, 0.9, 0.6])),
            *([p, *tri] for p in ([-0.3, -0.4, 0.7], [1.4, -0.1, 0.7], [-0.1, 1.4, 0.7])),
            [[0.4, 0.3 * width, width], [0, 0, 0], [1, 0, 0], [0.5, width, 0]],
        ],
        "seg_seg": [
            [[0, 0, 0], [2, 0, 0], [0.7, -1, 1], [0.7, 1, 1]],
            [[-1, 0, 0], [1, 0, 0], [0.2, 0.3, 1], [0.4, 0.5, 2]],
        ],
        # An endpoint over the face, a closest point on an edge, and a segment that pierces the face.
        "seg_tri": [
            [[0.3, 0.4, 1], [0.5, 0.6, 2], *big],
            [[2, 1, 1], [3, 2, 2], *big],
            [[0.3, 0.4, -1], [0.5, 0.6, 2], *big],
        ],
    }
    for kind, rows in cases.items():
        for dtype, eps, atol, rtol in ((np.float32, 2e-4, 5e-3, 2e-2), (np.float64, 1e-6, 1e-6, 1e-6)):
            inputs, outputs = launch_query(kind, rows, device, dtype, requires_grad=True)
            passed = wp.autograd.gradcheck(
                query_kernel,
                dim=len(rows),
                inputs=inputs,
                outputs=outputs,
                eps=eps,
                atol=atol,
                rtol=rtol,
                raise_exception=False,
                show_summary=False,
            )
            test.assertTrue(passed, msg=f"{kind} {np.dtype(dtype).name}")


class TestClosest(unittest.TestCase):
    def test_closest_python_scope(self):
        """Call the queries from Python scope."""
        segment, triangle = wp.geometry.SegmentFeature, wp.geometry.TriangleFeature
        for vec in (wp.vec3, wp.vec3d):
            tri = [vec(0, 0, 0), vec(1, 0, 0), vec(0, 1, 0)]
            result = wp.geometry.closest_point_seg_seg(vec(-1, 0, 0), vec(1, 0, 0), vec(0, 0, 1), vec(0, 0, 2))
            self.assertEqual(result[3:], (segment.EDGE, segment.VERTEX_0))
            _, _, feature = wp.geometry.closest_point_point_tri(vec(0.25, -1, 1), *tri)
            self.assertEqual(feature, triangle.EDGE_01)
            # Segments whose closest triangle point is on the face, on each edge, and at a vertex.
            for start, end, expected in (
                ((0.25, 0.25, 1), (0.25, 0.25, 3), triangle.FACE),
                ((0.25, -1, 1), (0.25, -2, 2), triangle.EDGE_01),
                ((2, 2, 1), (3, 3, 2), triangle.EDGE_12),
                ((-1, 0.5, 1), (-2, 0.5, 2), triangle.EDGE_02),
                ((-1, -1, 1), (-2, -2, 2), triangle.VERTEX_0),
            ):
                result = wp.geometry.closest_point_seg_tri(vec(*start), vec(*end), *tri)
                self.assertEqual(result[3:], (segment.VERTEX_0, expected))


for function in (
    test_closest_point_tri_regions,
    test_closest_special_cases,
    test_closest_random,
    test_closest_scales,
    test_closest_point_tri_far_point,
    test_closest_edge_next_to_vertex,
    test_closest_gradients,
):
    add_function_test(TestClosest, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
