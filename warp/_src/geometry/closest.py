# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Closest pairs on closed simplices, evaluated by finite feature tests."""

import enum
from typing import Any

import warp as wp
from warp._src.context import register_api_function


class SegmentFeature(enum.IntEnum):
    """Segment feature containing a closest point in its relative interior.

    :func:`closest_point_seg_seg` and :func:`closest_point_seg_tri` return these values.
    """

    VERTEX_0 = 0
    """Segment start."""
    VERTEX_1 = 1
    """Segment end."""
    EDGE = 2
    """Open segment between the two endpoints."""


class TriangleFeature(enum.IntEnum):
    """Triangle feature containing a closest point in its relative interior.

    :func:`closest_point_point_tri` and :func:`closest_point_seg_tri` return these values.
    """

    VERTEX_0 = 0
    """Vertex ``v0``."""
    VERTEX_1 = 1
    """Vertex ``v1``."""
    VERTEX_2 = 2
    """Vertex ``v2``."""
    EDGE_01 = 3
    """Open edge between ``v0`` and ``v1``."""
    EDGE_02 = 4
    """Open edge between ``v0`` and ``v2``."""
    EDGE_12 = 5
    """Open edge between ``v1`` and ``v2``."""
    FACE = 6
    """Open face interior."""


@wp.func(inline=True)
def _segment_feature(s: Any):
    # Clamping returns its bounds exactly, so an endpoint is a parameter of
    # exactly zero (VERTEX_0, 0) or one (VERTEX_1, 1). Anything else is EDGE (2).
    # Arithmetic keeps the queries callable from Python, where wp.where is not.
    return int(s > type(s)(0.0)) * (2 - int(s == type(s)(1.0)))


@wp.func(inline=True)
def _triangle_feature(u: Any, v: Any, w: Any):
    # The feature spanned by the vertices with a positive weight.
    zero = type(u)(0.0)
    # Support masks 1, 2, 4 name vertices; 3, 5, 6 name edges; 7 names the face.
    mask = int(u > zero) + 2 * int(v > zero) + 4 * int(w > zero)
    return mask - 1 + int(mask == 3) - int(mask == 4)


@wp.func(inline=True)
def _segment_pair_directed(p0: Any, p1: Any, q0: Any, v: Any, e: Any):
    # The second segment is q0 + t * v, with squared length e.
    zero = type(p0[0])(0.0)
    one = type(p0[0])(1.0)
    u = p1 - p0
    r = p0 - q0
    a = wp.dot(u, u)
    f = wp.dot(v, r)
    s = zero
    t = zero
    if a == zero:
        if e > zero:
            t = wp.clamp(f / e, zero, one)
    elif e == zero:
        s = wp.clamp(-wp.dot(u, r) / a, zero, one)
    else:
        b = wp.dot(u, v)
        c = wp.dot(u, r)
        # A cross product avoids subtracting nearly equal squared dot products
        # for near-parallel segments. In particular, do not collapse short or
        # nearly parallel but nondegenerate inputs with an absolute epsilon.
        n = wp.cross(u, v)
        denom = wp.dot(n, n)
        if denom > zero:
            s = wp.clamp(wp.dot(wp.cross(v, r), n) / denom, zero, one)
        t = (b * s + f) / e
        if t < zero:
            t = zero
            s = wp.clamp(-c / a, zero, one)
        elif t > one:
            t = one
            s = wp.clamp((b - c) / a, zero, one)
    delta = r + s * u - t * v
    return s, t, wp.dot(delta, delta)


@wp.func(inline=True)
def _segment_pair(p0: Any, p1: Any, q0: Any, q1: Any):
    v = q1 - q0
    s, t, d2 = _segment_pair_directed(p0, p1, q0, v, wp.dot(v, v))
    return s, t, d2, _segment_feature(s), _segment_feature(t)


@wp.func(inline=True)
def closest_point_seg_seg(p0: wp.vec3, p1: wp.vec3, q0: wp.vec3, q1: wp.vec3):
    """Return closest-point parameters, squared distance and features between two closed segments.

    Overloads accept ``vec3`` or ``vec3d`` points. A zero-length segment is
    treated as a point. When several pairs are equally close, the returned pair
    depends on the order of the inputs. No distance or length tolerance is
    applied.

    Inputs and intermediate products must be representable in the chosen
    precision. The query multiplies four input lengths together. In float32,
    segment lengths below about 1e-10 or above about 1e9 can make those
    products underflow or overflow, and the returned pair may then not be the
    closest one; use the ``vec3d`` overload for such inputs.

    The parameters and squared distance are differentiable away from feature
    changes and ties; the integer features are not differentiable. When several
    pairs are equally close, gradients of the closest-point parameters and
    squared distance can depend on which pair the query returns. Gradients of
    the parameters are not damped for nearly parallel segments, unlike those of
    :func:`warp.closest_point_edge_edge`, and can be large. Finite forward
    results do not guarantee finite intermediate products in reverse mode,
    particularly at extreme scales.

    Args:
        p0: First segment start.
        p1: First segment end.
        q0: Second segment start.
        q1: Second segment end.

    Returns:
        Tuple ``(s, t, distance_squared, p_feature, q_feature)``. ``s`` and
        ``t`` lie in [0, 1] and give the closest points
        ``p0 + s * (p1 - p0)`` and ``q0 + t * (q1 - q0)``; a zero-length
        segment has parameter zero. ``distance_squared`` is the squared
        distance between the two points. ``p_feature`` and ``q_feature`` are
        integer :class:`SegmentFeature` values for the closest point on the
        first and second segment: ``VERTEX_0`` where the parameter is exactly
        zero, ``VERTEX_1`` where it is exactly one, and ``EDGE`` otherwise.

    Example:
        >>> import warp as wp
        >>> import warp.geometry
        >>> p0, p1 = wp.vec3(-1.0, 0.0, 1.0), wp.vec3(1.0, 0.0, 1.0)
        >>> q0, q1 = wp.vec3(0.0, -1.0, 0.0), wp.vec3(0.0, 3.0, 0.0)
        >>> s, t, distance_squared, p_feature, q_feature = (
        ...     wp.geometry.closest_point_seg_seg(p0, p1, q0, q1)
        ... )
        >>> s, t, distance_squared
        (0.5, 0.25, 1.0)
        >>> p0 + s * (p1 - p0)  # closest point on the first segment
        vec3f([0.0, 0.0, 1.0])
        >>> q0 + t * (q1 - q0)  # closest point on the second segment
        vec3f([0.0, 0.0, 0.0])
        >>> wp.geometry.SegmentFeature(p_feature), wp.geometry.SegmentFeature(q_feature)
        (<SegmentFeature.EDGE: 2>, <SegmentFeature.EDGE: 2>)
    """
    return _segment_pair(p0, p1, q0, q1)


@wp.func(inline=True)
def closest_point_seg_seg(p0: wp.vec3d, p1: wp.vec3d, q0: wp.vec3d, q1: wp.vec3d):
    """Double-precision overload of :func:`warp.geometry.closest_point_seg_seg`."""
    return _segment_pair(p0, p1, q0, q1)


@wp.func(inline=True)
def _segment_triangle(p: Any, q: Any, a: Any, b: Any, c: Any):
    # Returns the weights of b and c as two scalars; the public overloads pack them.
    zero = type(a[0])(0.0)
    one = type(a[0])(1.0)
    ab = b - a
    ac = c - a
    direction = q - p
    n = wp.cross(ab, ac)
    nn = wp.dot(n, n)
    if nn > zero:
        # The closest point on the segment to the supporting plane is globally
        # optimal if its projection lies in the triangle. Otherwise a closest
        # pair exists on a triangle edge (also when parallel to the plane).
        height = wp.dot(n, p - a)
        slope = wp.dot(n, direction)
        t = zero
        if slope != zero:
            t = wp.clamp(-height / slope, zero, one)
        offset = (p - a) + t * direction
        v = wp.dot(wp.cross(offset, ac), n) / nn
        w = wp.dot(wp.cross(ab, offset), n) / nn
        # Test the weight of a itself: v + w <= 1 can hold after rounding
        # while one - v - w is still slightly negative.
        u = one - v - w
        if u >= zero and v >= zero and w >= zero:
            delta = v * ab + w * ac - offset
            # A projection exactly on the boundary has a zero weight, and with
            # it the lower-dimensional feature.
            return t, v, w, wp.dot(delta, delta), _segment_feature(t), _triangle_feature(u, v, w)

    # The three edge queries share the segment, so form its squared length once.
    length_sq = wp.dot(direction, direction)
    # Take the best of edges ab, bc and ca, in that order, by one rule. A
    # candidate at a vertex that an earlier edge has already examined is
    # skipped. Any other candidate replaces the current best if the best sits
    # at a vertex of the candidate's edge, or if the candidate is strictly
    # closer.
    #
    # The vertex condition is what keeps an open-edge minimum next to a vertex.
    # An edge's closest point is never farther than either of its vertices, but
    # next to a vertex the two rounded squared distances agree to within
    # rounding, and comparing them alone could keep the vertex. The conditional
    # expressions compile to selects, which keeps these tests free of branches,
    # and unlike wp.where() they can also be called from Python.
    #
    # Edge ab: no vertex has been examined yet.
    s, t, best = _segment_pair_directed(a, b, p, direction, length_sq)
    v = s
    w = zero
    feature = (
        TriangleFeature.VERTEX_0 if s == zero else (TriangleFeature.VERTEX_1 if s == one else TriangleFeature.EDGE_01)
    )
    # Edge bc: vertex b has been examined, and the best sits at a vertex of bc
    # only if it is b itself (s == one).
    edge_s, edge_t, d2 = _segment_pair_directed(b, c, p, direction, length_sq)
    take = edge_s > zero and (s == one or d2 < best)
    v = one - edge_s if take else v
    w = edge_s if take else w
    feature = (TriangleFeature.VERTEX_2 if edge_s == one else TriangleFeature.EDGE_12) if take else feature
    t = edge_t if take else t
    best = d2 if take else best
    # Edge ca: vertices c and a have both been examined, and the best sits at
    # one of them exactly when its weight of b is zero.
    edge_s, edge_t, d2 = _segment_pair_directed(c, a, p, direction, length_sq)
    take = edge_s > zero and edge_s < one and (v == zero or d2 < best)
    v = zero if take else v
    w = one - edge_s if take else w
    feature = TriangleFeature.EDGE_02 if take else feature
    t = edge_t if take else t
    best = d2 if take else best
    return t, v, w, best, _segment_feature(t), feature


@wp.func(inline=True)
def closest_point_seg_tri(p0: wp.vec3, p1: wp.vec3, v0: wp.vec3, v1: wp.vec3, v2: wp.vec3):
    """Return closest-point coordinates, squared distance and features for a segment and triangle.

    Overloads accept ``vec3`` or ``vec3d`` points. The query covers segments
    that pierce the triangle, lie in its plane, or touch its boundary. A
    degenerate triangle is treated as the union of its edges. When several
    pairs are equally close, the returned pair depends on the order of the
    inputs. No geometric tolerance is applied.

    The closest point on the triangle is
    ``v0 + (bary[0] * (v1 - v0) + bary[1] * (v2 - v0))``. Keep the parentheses
    when evaluating it: in that grouping it costs the least, less than the
    ungrouped sum and less than a weighted sum of the three vertices.

    Next to a triangle vertex, a closest point on an open edge is resolved down
    to about one unit in the last place of the edge length. Closer to the vertex
    than that, the query can return the vertex itself. Inputs and intermediate
    products must be representable in the chosen precision. The query multiplies
    four input lengths together. In float32, segment or triangle edge lengths
    below about 1e-10 or above about 1e9 can make those products underflow or
    overflow, and the returned pair may then not be the closest one; use the
    ``vec3d`` overload for such inputs.

    The coordinates and squared distance are differentiable away from feature
    changes and ties; the integer features are not differentiable. When several
    pairs are equally close, gradients of the closest-point coordinates and
    squared distance can depend on which pair the query returns. Gradients of
    the coordinates are not damped where the segment is nearly parallel to the
    triangle or to one of its edges, and can be large. Finite forward results do
    not guarantee finite intermediate products in reverse mode, particularly at
    extreme scales.

    Args:
        p0: Segment start.
        p1: Segment end.
        v0: First triangle vertex.
        v1: Second triangle vertex.
        v2: Third triangle vertex.

    Returns:
        Tuple ``(t, bary, distance_squared, seg_feature, tri_feature)``. ``t``
        lies in [0, 1] and gives the closest point on the segment,
        ``p0 + t * (p1 - p0)``. ``bary`` holds the barycentric weights of
        ``v1`` and ``v2`` for the closest point on the triangle; they are
        nonnegative and their sum is at most one up to rounding. The weight of
        ``v0`` is ``1 - bary[0] - bary[1]``, which need not be exactly zero on
        the edge opposite ``v0``. ``distance_squared`` is the squared distance
        between the two points. ``seg_feature`` is the integer
        :class:`SegmentFeature` of the closest point on the segment:
        ``VERTEX_0`` where ``t`` is exactly zero, ``VERTEX_1`` where it is
        exactly one, and ``EDGE`` otherwise. ``tri_feature`` is the integer
        :class:`TriangleFeature` of the vertex, open edge, or open face that
        holds the closest point on the triangle.

    Example:
        >>> import warp as wp
        >>> import warp.geometry
        >>> p0, p1 = wp.vec3(1.0, -1.0, -1.0), wp.vec3(1.0, -1.0, 3.0)
        >>> v0, v1, v2 = (
        ...     wp.vec3(0.0, 0.0, 0.0),
        ...     wp.vec3(2.0, 0.0, 0.0),
        ...     wp.vec3(0.0, 2.0, 0.0),
        ... )
        >>> t, bary, distance_squared, seg_feature, tri_feature = (
        ...     wp.geometry.closest_point_seg_tri(p0, p1, v0, v1, v2)
        ... )
        >>> t, bary, distance_squared
        (0.25, vec2f([0.5, 0.0]), 1.0)
        >>> p0 + t * (p1 - p0)  # closest point on the segment
        vec3f([1.0, -1.0, 0.0])
        >>> v0 + (bary[0] * (v1 - v0) + bary[1] * (v2 - v0))  # closest point on triangle
        vec3f([1.0, 0.0, 0.0])
        >>> (
        ...     wp.geometry.SegmentFeature(seg_feature),
        ...     wp.geometry.TriangleFeature(tri_feature),
        ... )
        (<SegmentFeature.EDGE: 2>, <TriangleFeature.EDGE_01: 3>)
    """
    t, v, w, d2, seg_feature, tri_feature = _segment_triangle(p0, p1, v0, v1, v2)
    return t, wp.vec2(v, w), d2, seg_feature, tri_feature


@wp.func(inline=True)
def closest_point_seg_tri(p0: wp.vec3d, p1: wp.vec3d, v0: wp.vec3d, v1: wp.vec3d, v2: wp.vec3d):
    """Double-precision overload of :func:`warp.geometry.closest_point_seg_tri`."""
    t, v, w, d2, seg_feature, tri_feature = _segment_triangle(p0, p1, v0, v1, v2)
    return t, wp.vec2d(v, w), d2, seg_feature, tri_feature


# Each overload replaces the function's docstring; restore the documented one for help().
closest_point_seg_seg.__doc__ = closest_point_seg_seg.doc
closest_point_seg_tri.__doc__ = closest_point_seg_tri.doc
register_api_function(closest_point_seg_seg, module="warp.geometry", python_callable=True, differentiable=True)
register_api_function(closest_point_seg_tri, module="warp.geometry", python_callable=True, differentiable=True)


@wp.func(inline=True)
def _point_triangle(p: Any, a: Any, b: Any, c: Any, small: Any, large: Any, up: Any, down: Any):
    # Returns the weights of b and c as two scalars; the public overloads pack them.
    # Triangles smaller than small or larger than large are rescaled by the
    # powers of two up and down. The four depend on the exponent range of the
    # scalar type, so each public overload passes its own.
    zero = type(a[0])(0.0)
    one = type(a[0])(1.0)
    ab0 = b - a
    ac0 = c - a
    ap0 = p - a
    size = wp.max(wp.max(wp.abs(ab0)), wp.max(wp.abs(ac0)))
    # Exact powers of two change exponent range without rounding the shape.
    # These thresholds choose arithmetic, not a geometric degeneracy cutoff.
    factor = one
    if size < small:
        # The region tests multiply an edge by an offset from the query point.
        # A far point keeps those products large on its own, and scaling them
        # up as well would overflow.
        if size * wp.max(wp.abs(ap0)) < small * small:
            factor = up
    elif size > large:
        factor = down
    ab = ab0 * factor
    ac = ac0 * factor
    ap = ap0 * factor
    bp = (p - b) * factor
    cp = (p - c) * factor
    n0 = wp.cross(ab, ac)
    ns = wp.max(wp.abs(n0))
    n = n0
    if ns > zero and ns < small * small:
        n = n0 * (up * up)
    elif ns > large * large:
        n = n0 * (down * down)
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    # Project onto BC directly rather than forming d4 - d3 and d5 - d6: those
    # differences cancel when BC is short relative to AB and AC.
    bc = (c - b) * factor
    bc_b = wp.dot(bc, bp)
    bc_c = -wp.dot(bc, cp)
    # Keep the established region determinants on well-shaped triangles.
    # Cross products avoid their cancellation on slivers; no feature is discarded.
    sliver = ns < type(a[0])(0.01) * (size * factor) * (size * factor)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    if sliver:
        vc = wp.dot(wp.cross(ab, ap), n)
        vb = wp.dot(wp.cross(ap, ac), n)
        va = wp.dot(wp.cross(bp, cp), n)
    weights = type(a)(va, vb, vc)
    # Only three positive area weights are the open face. A zero weight is a
    # boundary point and goes to the vertex and edge regions, so that every
    # region below sets the feature along with its weights.
    feature = int(TriangleFeature.FACE)
    if va <= zero or vb <= zero or vc <= zero:
        if d1 <= zero and d2 <= zero:
            weights = type(a)(one, zero, zero)
            feature = TriangleFeature.VERTEX_0
        elif d3 >= zero and bc_b <= zero:
            weights = type(a)(zero, one, zero)
            feature = TriangleFeature.VERTEX_1
        elif d6 >= zero and bc_c <= zero:
            weights = type(a)(zero, zero, one)
            feature = TriangleFeature.VERTEX_2
        elif vc <= zero and d1 >= zero and d3 <= zero and d1 > d3:
            weights = type(a)(-d3, d1, zero)
            feature = TriangleFeature.EDGE_01
        elif vb <= zero and d2 >= zero and d6 <= zero and d2 > d6:
            weights = type(a)(-d6, zero, d2)
            feature = TriangleFeature.EDGE_02
        elif va <= zero and bc_b >= zero and bc_c >= zero and (bc_b > zero or bc_c > zero):
            weights = type(a)(zero, bc_c, bc_b)
            feature = TriangleFeature.EDGE_12
        else:
            # Rounding left the point outside the face and outside every vertex
            # and edge region. Keep the nonnegative part of the area weights;
            # only here is the feature read back from them. No positive weight
            # means the result below is vertex a.
            weights = wp.max(weights, type(a)(zero))
            feature = wp.max(_triangle_feature(weights[0], weights[1], weights[2]), 0)
    elif sliver:
        # On slivers, separately computed area weights lose their shared
        # long-edge coordinate. Recover that coordinate with a dot projection.
        denominator = wp.dot(n0, n)
        ab2 = wp.dot(ab, ab)
        ac2 = wp.dot(ac, ac)
        abac = wp.dot(ab, ac)
        v = zero
        w = zero
        if ab2 >= ac2:
            w = vc / denominator
            v = (d1 - w * abac) / ab2
        else:
            v = vb / denominator
            w = (d2 - v * abac) / ac2
        u = one - v - w
        # Build the whole vector. Assigning a component of a vector a second
        # time invalidates its gradient.
        weights = type(a)(wp.max(u, zero), wp.max(v, zero), wp.max(w, zero))
    # Share one reciprocal across all feature regions.
    # Do not skip it just because total rounds to one: its derivative can be nonzero.
    total = weights[0] + weights[1] + weights[2]
    b1 = zero
    b2 = zero
    if total > zero:
        inv_total = one / total
        b1 = weights[1] * inv_total
        b2 = weights[2] * inv_total
    delta = b1 * ab0 + b2 * ac0 - ap0
    return b1, b2, wp.dot(delta, delta), feature


@wp.func(inline=True)
def closest_point_point_tri(p: wp.vec3, v0: wp.vec3, v1: wp.vec3, v2: wp.vec3):
    """Return the closest point on a closed triangle and the triangle feature that holds it.

    Overloads accept ``vec3`` or ``vec3d`` points. No geometric tolerance is
    applied. Boundary points select the lower-dimensional feature.
    Floating-point rounding can change classifications near a boundary.
    Degenerate triangles are treated as closed edges, with deterministic
    input-order tie breaking. At a degenerate triangle, different barycentric
    representations can name different features at the same physical point.

    The closest point is ``v0 + (bary[0] * (v1 - v0) + bary[1] * (v2 - v0))``.
    Keep the parentheses when evaluating it: in that grouping it costs the
    least, less than the ungrouped sum and less than a weighted sum of the three
    vertices.

    Inputs and intermediate differences and products must be representable in
    the chosen precision. A query point much farther away than the triangle is
    large cannot resolve the triangle. Beyond about 1e7 triangle sizes in
    float32, its offsets to the three vertices agree to within rounding. The
    returned feature and weights can then name any part of the triangle,
    including the face, and can differ between devices. The squared distance
    stays accurate.

    The coordinates and squared distance are differentiable away from feature
    changes and ties; the integer feature is not differentiable. Finite forward
    values do not guarantee finite reverse-mode intermediate values at extreme
    scales.

    Args:
        p: Query point.
        v0: First triangle vertex.
        v1: Second triangle vertex.
        v2: Third triangle vertex.

    Returns:
        Tuple ``(bary, distance_squared, feature)``. ``bary`` holds the
        barycentric weights of ``v1`` and ``v2`` for the closest point; they are
        nonnegative and their sum is at most one up to rounding. The weight of
        ``v0`` is ``1 - bary[0] - bary[1]``, which need not be exactly zero on
        the edge opposite ``v0``. ``distance_squared`` is the squared distance
        from ``p`` to the closest point. ``feature`` is the integer
        :class:`TriangleFeature` of the vertex, open edge, or open face that
        holds the closest point. A weight of ``v1`` or ``v2`` is exactly zero
        where ``feature`` does not involve that vertex; a weight of a vertex
        that ``feature`` does involve can round to zero.

    Example:
        >>> import warp as wp
        >>> import warp.geometry
        >>> p = wp.vec3(0.5, 1.0, 2.0)
        >>> v0, v1, v2 = (
        ...     wp.vec3(0.0, 0.0, 0.0),
        ...     wp.vec3(2.0, 0.0, 0.0),
        ...     wp.vec3(0.0, 2.0, 0.0),
        ... )
        >>> bary, distance_squared, feature = wp.geometry.closest_point_point_tri(
        ...     p, v0, v1, v2
        ... )
        >>> bary, distance_squared
        (vec2f([0.25, 0.5]), 4.0)
        >>> v0 + (bary[0] * (v1 - v0) + bary[1] * (v2 - v0))  # closest point on triangle
        vec3f([0.5, 1.0, 0.0])
        >>> wp.geometry.TriangleFeature(feature)
        <TriangleFeature.FACE: 6>
    """
    # Sizes from 1e-4 to 1e4 are not rescaled; the factors are 2^32 and 2^-32.
    v, w, d2, feature = _point_triangle(
        p,
        v0,
        v1,
        v2,
        wp.float32(1.0e-4),
        wp.float32(1.0e4),
        wp.float32(4294967296.0),
        wp.float32(2.3283064365386963e-10),
    )
    return wp.vec2(v, w), d2, feature


@wp.func(inline=True)
def closest_point_point_tri(p: wp.vec3d, v0: wp.vec3d, v1: wp.vec3d, v2: wp.vec3d):
    """Double-precision overload of :func:`warp.geometry.closest_point_point_tri`."""
    # Sizes from 1e-32 to 1e32 are not rescaled; the factors are 2^256 and 2^-256.
    v, w, d2, feature = _point_triangle(
        p,
        v0,
        v1,
        v2,
        wp.float64(1.0e-32),
        wp.float64(1.0e32),
        wp.float64(1.157920892373162e77),
        wp.float64(8.636168555094445e-78),
    )
    return wp.vec2d(v, w), d2, feature


closest_point_point_tri.__doc__ = closest_point_point_tri.doc
register_api_function(closest_point_point_tri, module="warp.geometry", python_callable=True, differentiable=True)
