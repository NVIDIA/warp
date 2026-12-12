# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import warp as wp

"""
Math helper functions for vector norms, quaternions, and transforms.
"""


__all__ = [
    "norm_huber",
    "norm_l1",
    "norm_l2",
    "norm_pseudo_huber",
    "quat_from_euler",
    "quat_to_euler",
    "quat_to_rpy",
    "quat_twist",
    "quat_twist_angle",
    "quat_twist_angle_signed",
    "smooth_normalize",
    "transform_compose",
    "transform_decompose",
    "transform_from_matrix",
    "transform_to_matrix",
    "transform_twist",
    "transform_wrench",
    "velocity_at_point",
]


@wp.func
def norm_l1(v: Any) -> float:
    """Compute the L1 norm of a vector v.

    .. math:: \\|v\\|_1 = \\sum_i |v_i|

    Args:
        v (Vector[Float, Any]): The vector to compute the L1 norm of.

    Returns:
        float: The L1 norm of the vector.
    """
    n = type(v[0])(0.0)
    for i in range(len(v)):
        n += wp.abs(v[i])
    return n


@wp.func
def norm_l2(v: Any) -> float:
    """Compute the L2 norm of a vector v.

    .. math:: \\|v\\|_2 = \\sqrt{\\sum_i v_i^2}

    Args:
        v (Vector[Float, Any]): The vector to compute the L2 norm of.

    Returns:
        float: The L2 norm of the vector.
    """
    return wp.length(v)


@wp.func
def norm_huber(v: Any, delta: Any = 1.0) -> float:
    """Compute the Huber norm of a vector v with a given delta.

    .. math::
        H(v) = \\begin{cases} \\frac{1}{2} \\|v\\|^2 & \\text{if } \\|v\\| \\leq \\delta \\\\ \\delta(\\|v\\| - \\frac{1}{2}\\delta) & \\text{otherwise} \\end{cases}

    .. image:: /img/norm_huber.svg
        :align: center

    Args:
        v (Vector[Float, Any]): The vector to compute the Huber norm of.
        delta (float): The threshold value.

    Returns:
        float: The Huber norm of the vector.
    """
    a = wp.dot(v, v)
    # Compare the primal value so forward-mode jets retain their derivatives.
    primal = wp.value(a)
    delta_t = type(primal)(delta)
    half = type(primal)(0.5)
    if primal <= delta_t * delta_t:
        return half * a
    return delta_t * (wp.sqrt(a) - half * delta_t)


@wp.func
def norm_pseudo_huber(v: Any, delta: Any = 1.0) -> float:
    """Compute the "pseudo" Huber norm of a vector v with a given delta.

    .. math::
        H^\\prime(v) = \\delta \\sqrt{1 + \\frac{\\|v\\|^2}{\\delta^2}}

    .. image:: /img/norm_pseudo_huber.svg
        :align: center

    Args:
        v (Vector[Float, Any]): The vector to compute the Huber norm of.
        delta (float): The threshold value.

    Returns:
        float: The Huber norm of the vector.
    """
    # Use the primal value's type so forward-mode jets can pass a plain threshold.
    primal = wp.value(v[0])
    delta_t = type(primal)(delta)
    one = type(primal)(1.0)
    a = wp.dot(v, v)
    if wp.abs(delta_t) >= one:
        # Divide twice instead of forming delta * delta, which overflows float16
        # for large thresholds even when the result is representable.
        return delta_t * wp.sqrt(one + (a / delta_t) / delta_t)
    # a / delta * delta would overflow for tiny thresholds, so keep the sum under the root.
    return (delta_t / wp.abs(delta_t)) * wp.sqrt(a + delta_t * delta_t)


@wp.func
def smooth_normalize(v: Any, delta: Any = 1.0) -> Any:
    """Normalize a vector using the pseudo-Huber norm.

    See :func:`norm_pseudo_huber`.

    .. math::
        \\frac{v}{H^\\prime(v)}

    Args:
        v (Vector[Float, Any]): The vector to normalize.
        delta (float): The threshold value.

    Returns:
        Vector[Float, Any]: The normalized vector.
    """
    return v / norm_pseudo_huber(v, delta)


@wp.func
def velocity_at_point(qd: wp.spatial_vector, r: wp.vec3) -> wp.vec3:
    """Evaluate the linear velocity of an offset point on a rigid body.

    Given a spatial twist ``qd = (w, v)`` and a point offset ``r`` from the twist
    origin, this computes:

    .. math::
       v_p = v + w \\times r

    Args:
        qd: Spatial velocity ``(angular, linear)`` of the reference frame.
        r: Point position relative to the same frame origin.

    Returns:
        wp.vec3: Linear velocity of the point.
    """
    return wp.spatial_bottom(qd) + wp.cross(wp.spatial_top(qd), r)


@wp.func
def quat_twist(axis: wp.vec3, q: wp.quat) -> wp.quat:
    """Return the twist component of ``q`` about ``axis``.

    A swing-twist decomposition splits a rotation into a twist about ``axis`` and a swing about an
    axis perpendicular to ``axis``.

    Args:
        axis: Twist axis, with unit length.
        q: Rotation quaternion.

    Returns:
        wp.quat: Unit twist quaternion. It is unspecified when ``q`` is a rotation of 180 degrees
        about an axis perpendicular to ``axis``.
    """
    a = wp.vec3(q[0], q[1], q[2])
    proj = wp.dot(a, axis)
    a = proj * axis
    return wp.normalize(wp.quat(a[0], a[1], a[2], q[3]))


@wp.func
def quat_twist_angle(axis: wp.vec3, q: wp.quat) -> float:
    """Return the unsigned twist magnitude in radians of ``q`` around ``axis``.

    This discards the sign of the twist, so rotations by ``+theta`` and
    ``-theta`` around ``axis`` return the same value. Use
    :func:`quat_twist_angle_signed` when the direction of rotation around
    ``axis`` matters.

    Args:
        axis: Twist axis, with unit length.
        q: Rotation quaternion.

    Returns:
        float: Unsigned twist angle in radians, in ``[0, pi]`` if ``q[3] >= 0`` and
        in ``(pi, 2*pi]`` otherwise, so ``q`` and ``-q`` can return different
        angles even though they represent the same rotation. It is unspecified
        when ``q`` is a rotation of 180 degrees about an axis perpendicular to
        ``axis``.
    """
    vector = wp.vec3(q[0], q[1], q[2])
    sin_half = wp.abs(wp.dot(axis, vector))
    return 2.0 * wp.atan2(sin_half, q[3])


@wp.func
def quat_twist_angle_signed(axis: wp.vec3, q: wp.quat) -> float:
    """Return the signed twist angle in radians of ``q`` around ``axis``.

    Unlike :func:`quat_twist_angle`, this preserves the sign of the twist, so
    rotations by ``+theta`` and ``-theta`` around ``axis`` return opposite
    values. Positive angles follow the right-hand rule about ``axis``.

    Args:
        axis: Twist axis, with unit length.
        q: Rotation quaternion.

    Returns:
        float: Signed twist angle in radians, in ``[-pi, pi]`` if ``q[3] >= 0`` and
        in ``[-2*pi, 2*pi]`` otherwise, so ``q`` and ``-q`` can return different
        angles even though they represent the same rotation. It is unspecified
        when ``q`` is a rotation of 180 degrees about an axis perpendicular to
        ``axis``.
    """
    vector = wp.vec3(q[0], q[1], q[2])
    sin_half = wp.dot(axis, vector)
    return 2.0 * wp.atan2(sin_half, q[3])


@wp.func
def quat_to_rpy(q: wp.quat) -> wp.vec3:
    """Return the roll, pitch, and yaw angles in radians of the rotation ``q``.

    This is the inverse of :func:`~warp.quat_rpy`, which applies roll, pitch, and yaw in that order
    about the fixed ``x``, ``y``, and ``z`` axes (extrinsic x-y-z).

    Near gimbal lock, where pitch approaches ``pi/2`` or ``-pi/2``, the returned roll and yaw are
    inaccurate and might not reproduce ``q``. ``quat_to_euler(q, 0, 1, 2)`` uses the same
    convention and handles gimbal lock.

    Args:
        q: Rotation quaternion, with unit length.

    Returns:
        wp.vec3: ``(roll, pitch, yaw)`` in radians, with roll and yaw in ``[-pi, pi]`` and pitch in
        ``[-pi/2, pi/2]``.
    """

    x = q[0]
    y = q[1]
    z = q[2]
    w = q[3]
    t0 = 2.0 * (w * x + y * z)
    t1 = 1.0 - 2.0 * (x * x + y * y)
    roll_x = wp.atan2(t0, t1)

    t2 = 2.0 * (w * y - z * x)
    t2 = wp.clamp(t2, -1.0, 1.0)
    pitch_y = wp.asin(t2)

    t3 = 2.0 * (w * z + x * y)
    t4 = 1.0 - 2.0 * (y * y + z * z)
    yaw_z = wp.atan2(t3, t4)

    return wp.vec3(roll_x, pitch_y, yaw_z)


@wp.func
def quat_to_euler(q: wp.quat, i: int, j: int, k: int) -> wp.vec3:
    """Return the Euler angles in radians of the rotation ``q`` for an axis sequence.

    The result uses the same conventions as :func:`quat_from_euler`:
    rotations about the fixed axes ``i``, ``j``, and ``k``, in that order. For
    Tait-Bryan sequences (``i != k``),
    ``quat_from_euler(quat_to_euler(q, i, j, k), i, j, k)`` represents the same
    rotation as ``q``, including at gimbal lock, where the angles about ``i``
    and ``k`` are not unique.

    .. caution::

        For proper Euler sequences (``i == k``), :func:`quat_from_euler` cannot
        invert the result: it reads both the first and the third angle from
        ``e[i]``, but this function stores the third angle in another slot.

    Args:
        q: Rotation quaternion.
        i: Index of the first axis, in ``{0, 1, 2}``.
        j: Index of the second axis, in ``{0, 1, 2}`` and different from ``i``.
        k: Index of the third axis, in ``{0, 1, 2}`` and different from ``j``.

    Returns:
        wp.vec3: Euler angles ``e`` in radians. For Tait-Bryan sequences, ``e``
        is indexed by axis: ``e[0]`` is the angle about X, ``e[1]`` about Y, and
        ``e[2]`` about Z. For proper Euler sequences, ``e[i]`` holds the first
        angle, ``e[j]`` the second, and ``e[3 - i - j]`` the third, which is
        also about axis ``i``. The second angle is in ``[-pi/2, pi/2]`` for
        Tait-Bryan sequences and in ``[0, pi]`` for proper Euler sequences. The
        first and third angles are in ``[-2*pi, 2*pi]``.
    """
    # The conversion formula below is derived for scalar-first quaternions
    # q = (w, x, y, z). Warp stores quaternions as (x, y, z, w), so remap
    # indices into a temporary scalar-first layout before applying it.
    q0 = q[3]
    q1 = q[0]
    q2 = q[1]
    q3 = q[2]

    # i, j, k are assumed to follow 1-based indexing in the original
    # derivation; convert from Warp's 0-based axis indices.
    i += 1
    j += 1
    k += 1
    not_proper = True
    if i == k:
        not_proper = False
        k = 6 - i - j  # because i + j + k = 1 + 2 + 3 = 6
    e = float((i - j) * (j - k) * (k - i)) / 2.0  # Levi-Civita symbol
    a = q0
    b = q1
    c = q1
    d = q1 * e

    if i == 2:
        b = q2
    elif i == 3:
        b = q3

    if j == 2:
        c = q2
    elif j == 3:
        c = q3

    if k == 2:
        d = q2 * e
    elif k == 3:
        d = q3 * e

    if not_proper:
        qj = q1
        qk = q1
        qi = q1
        if j == 2:
            qj = q2
        elif j == 3:
            qj = q3
        if k == 2:
            qk = q2
        elif k == 3:
            qk = q3
        if i == 2:
            qi = q2
        elif i == 3:
            qi = q3

        a -= qj
        b += qk * e
        c += q0
        d -= qi
    t2 = wp.acos(2.0 * (a * a + b * b) / (a * a + b * b + c * c + d * d) - 1.0)
    tp = wp.atan2(b, a)
    tm = wp.atan2(d, c)
    t1 = 0.0
    t3 = 0.0
    if wp.abs(t2) < 1e-6:
        t3 = 2.0 * tp - t1
    elif wp.abs(t2 - wp.pi) < 1e-6:
        t3 = 2.0 * tm + t1
    else:
        t1 = tp - tm
        t3 = tp + tm
    if not_proper:
        t2 -= wp.HALF_PI
        t3 *= e

    # Place the solved angles back into (x, y, z) by axis index.
    # This keeps round-trips stable for Tait-Bryan orders:
    # quat_from_euler(quat_to_euler(q, i, j, k), i, j, k) ~= q.
    ex = t1
    ey = t2
    ez = t3
    if i == 2:
        ex = t2
        ey = t1
    elif i == 3:
        ex = t3
        ez = t1

    if j == 1:
        ex = t2
    elif j == 2:
        ey = t2
    else:
        ez = t2

    if k == 1:
        ex = t3
    elif k == 2:
        ey = t3
    else:
        ez = t3

    return wp.vec3(ex, ey, ez)


@wp.func
def quat_from_euler(e: wp.vec3, i: int, j: int, k: int) -> wp.quat:
    """Return the rotation quaternion for Euler angles in radians and an axis sequence.

    The rotations about axes ``i``, ``j``, and ``k`` are applied in that order
    about the fixed axes (extrinsic), which is equivalent to applying them in
    the order ``k``, ``j``, ``i`` about the rotating axes (intrinsic). For
    example, ``quat_from_euler(e, 0, 1, 2)`` equals
    ``quat_rpy(e[0], e[1], e[2])``.

    For proper Euler sequences (``i == k``), ``e[i]`` is used for both the
    first and the third rotation.

    Args:
        e: Euler angles in radians, indexed by axis, not by sequence position:
            ``e[0]`` is the angle about X, ``e[1]`` about Y, and ``e[2]`` about Z.
        i: Index of the first axis, in ``{0, 1, 2}``.
        j: Index of the second axis, in ``{0, 1, 2}`` and different from ``i``.
        k: Index of the third axis, in ``{0, 1, 2}`` and different from ``j``.

    Returns:
        wp.quat: Unit quaternion ``qk * qj * qi``, where ``qi`` is the rotation
        of ``e[i]`` about axis ``i``, and similarly for ``qj`` and ``qk``.
    """
    ei = e[i]
    ej = e[j]
    ek = e[k]

    hi = 0.5 * ei
    hj = 0.5 * ej
    hk = 0.5 * ek

    qi = wp.quat(0.0, 0.0, 0.0, 1.0)
    qj = wp.quat(0.0, 0.0, 0.0, 1.0)
    qk = wp.quat(0.0, 0.0, 0.0, 1.0)

    si = wp.sin(hi)
    sj = wp.sin(hj)
    sk = wp.sin(hk)
    ci = wp.cos(hi)
    cj = wp.cos(hj)
    ck = wp.cos(hk)

    if i == 0:
        qi = wp.quat(si, 0.0, 0.0, ci)
    elif i == 1:
        qi = wp.quat(0.0, si, 0.0, ci)
    else:
        qi = wp.quat(0.0, 0.0, si, ci)

    if j == 0:
        qj = wp.quat(sj, 0.0, 0.0, cj)
    elif j == 1:
        qj = wp.quat(0.0, sj, 0.0, cj)
    else:
        qj = wp.quat(0.0, 0.0, sj, cj)

    if k == 0:
        qk = wp.quat(sk, 0.0, 0.0, ck)
    elif k == 1:
        qk = wp.quat(0.0, sk, 0.0, ck)
    else:
        qk = wp.quat(0.0, 0.0, sk, ck)

    # For extrinsic rotations about fixed axes i -> j -> k, quaternion
    # composition is q = q_k * q_j * q_i.
    return wp.mul(qk, wp.mul(qj, qi))


@wp.func
def transform_twist(t: wp.transform, x: wp.spatial_vector) -> wp.spatial_vector:
    """Transform a spatial twist between coordinate frames.

    For transform ``t = (R, p)`` and twist ``x = (w, v)``, the mapped twist is:

    .. math::
       w' = R w,\\quad v' = R v + p \\times w'

    Args:
        t: Rigid transform from source frame to destination frame.
        x: Spatial twist ``(angular, linear)`` expressed in the source frame.

    Returns:
        wp.spatial_vector: Twist expressed in the destination frame.
    """

    q = wp.transform_get_rotation(t)
    p = wp.transform_get_translation(t)

    w = wp.spatial_top(x)
    v = wp.spatial_bottom(x)

    w = wp.quat_rotate(q, w)
    v = wp.quat_rotate(q, v) + wp.cross(p, w)

    return wp.spatial_vector(w, v)


@wp.func
def transform_wrench(t: wp.transform, x: wp.spatial_vector) -> wp.spatial_vector:
    """Transform a spatial wrench between coordinate frames.

    For transform ``t = (R, p)`` and wrench ``x = (tau, f)``, the mapped wrench is:

    .. math::
       f' = R f,\\quad \\tau' = R \\tau + p \\times f'

    Args:
        t: Rigid transform from source frame to destination frame.
        x: Spatial wrench ``(torque, force)`` expressed in the source frame.

    Returns:
        wp.spatial_vector: Wrench expressed in the destination frame.
    """

    q = wp.transform_get_rotation(t)
    p = wp.transform_get_translation(t)

    tau = wp.spatial_top(x)
    f = wp.spatial_bottom(x)

    f = wp.quat_rotate(q, f)
    tau = wp.quat_rotate(q, tau) + wp.cross(p, f)

    return wp.spatial_vector(tau, f)


def create_transform_from_matrix_func(dtype):
    mat44 = wp._src.types.matrix((4, 4), dtype)
    vec3 = wp._src.types.vector(3, dtype)
    transform = wp._src.types.transformation(dtype)

    def transform_from_matrix(mat: mat44) -> transform:
        """Construct a transformation from a 4x4 matrix.

        .. math::
            M = \\begin{bmatrix}
            R_{00} & R_{01} & R_{02} & p_x \\\\
            R_{10} & R_{11} & R_{12} & p_y \\\\
            R_{20} & R_{21} & R_{22} & p_z \\\\
            0 & 0 & 0 & 1
            \\end{bmatrix}

        Where:

        * :math:`R` is the 3x3 rotation matrix extracted from the rotational part of the input matrix.
        * :math:`p` is the 3D position vector :math:`[p_x, p_y, p_z]` extracted from the input matrix.

        Args:
            mat (Matrix[Float, 4, 4]): Matrix to convert.

        Returns:
            Transformation[Float]: The transformation.
        """
        p = vec3(mat[0][3], mat[1][3], mat[2][3])
        q = wp.quat_from_matrix(mat)
        return transform(p, q)

    return transform_from_matrix


transform_from_matrix = wp.func(
    create_transform_from_matrix_func(wp.float32),
    name="transform_from_matrix",
)
wp.func(
    create_transform_from_matrix_func(wp.float16),
    name="transform_from_matrix",
)
wp.func(
    create_transform_from_matrix_func(wp.float64),
    name="transform_from_matrix",
)


def create_transform_to_matrix_func(dtype):
    mat44 = wp._src.types.matrix((4, 4), dtype)
    transform = wp._src.types.transformation(dtype)

    def transform_to_matrix(xform: transform) -> mat44:
        """Convert a transformation to a 4x4 matrix.

        .. math::
            M = \\begin{bmatrix}
            R_{00} & R_{01} & R_{02} & p_x \\\\
            R_{10} & R_{11} & R_{12} & p_y \\\\
            R_{20} & R_{21} & R_{22} & p_z \\\\
            0 & 0 & 0 & 1
            \\end{bmatrix}

        Where:

        * :math:`R` is the 3x3 rotation matrix created from the orientation quaternion of the input transform.
        * :math:`p` is the 3D position vector :math:`[p_x, p_y, p_z]` of the input transform.

        Args:
            xform (Transformation[Float]): Transformation to convert.

        Returns:
            Matrix[Float, 4, 4]: The matrix.
        """
        p = wp.transform_get_translation(xform)
        q = wp.transform_get_rotation(xform)
        rot = wp.quat_to_matrix(q)
        # fmt: off
        return mat44(
            rot[0][0], rot[0][1], rot[0][2], p[0],
            rot[1][0], rot[1][1], rot[1][2], p[1],
            rot[2][0], rot[2][1], rot[2][2], p[2],
            dtype(0.0), dtype(0.0), dtype(0.0), dtype(1.0),
        )
        # fmt: on

    return transform_to_matrix


transform_to_matrix = wp.func(
    create_transform_to_matrix_func(wp.float32),
    name="transform_to_matrix",
)
wp.func(
    create_transform_to_matrix_func(wp.float16),
    name="transform_to_matrix",
)
wp.func(
    create_transform_to_matrix_func(wp.float64),
    name="transform_to_matrix",
)


def create_transform_compose_func(dtype):
    mat44 = wp._src.types.matrix((4, 4), dtype)
    quat = wp._src.types.quaternion(dtype)
    vec3 = wp._src.types.vector(3, dtype)

    def transform_compose(position: vec3, rotation: quat, scale: vec3):
        """Compose a 4x4 transformation matrix from a 3D position, quaternion orientation, and 3D scale.

        .. math::
            M = \\begin{bmatrix}
            s_x R_{00} & s_y R_{01} & s_z R_{02} & p_x \\\\
            s_x R_{10} & s_y R_{11} & s_z R_{12} & p_y \\\\
            s_x R_{20} & s_y R_{21} & s_z R_{22} & p_z \\\\
            0 & 0 & 0 & 1
            \\end{bmatrix}

        Where:

        * :math:`R` is the 3x3 rotation matrix created from the input quaternion orientation.
        * :math:`p` is the input 3D position vector :math:`[p_x, p_y, p_z]`.
        * :math:`s` is the input 3D scale vector :math:`[s_x, s_y, s_z]`.

        Args:
            position (Vector[Float, 3]): The 3D position vector.
            rotation (Quaternion[Float]): The quaternion orientation.
            scale (Vector[Float, 3]): The 3D scale vector.

        Returns:
            Matrix[Float, 4, 4]: The transformation matrix.
        """
        R = wp.quat_to_matrix(rotation)
        # fmt: off
        return mat44(
            scale[0] * R[0,0], scale[1] * R[0,1], scale[2] * R[0,2], position[0],
            scale[0] * R[1,0], scale[1] * R[1,1], scale[2] * R[1,2], position[1],
            scale[0] * R[2,0], scale[1] * R[2,1], scale[2] * R[2,2], position[2],
            dtype(0.0), dtype(0.0), dtype(0.0), dtype(1.0),
        )
        # fmt: on

    return transform_compose


transform_compose = wp.func(
    create_transform_compose_func(wp.float32),
    name="transform_compose",
)
wp.func(
    create_transform_compose_func(wp.float16),
    name="transform_compose",
)
wp.func(
    create_transform_compose_func(wp.float64),
    name="transform_compose",
)


def create_transform_decompose_func(dtype):
    mat44 = wp._src.types.matrix((4, 4), dtype)
    vec3 = wp._src.types.vector(3, dtype)
    mat33 = wp._src.types.matrix((3, 3), dtype)
    zero = dtype(0.0)

    def transform_decompose(m: mat44):
        """Decompose a 4x4 transformation matrix into 3D position, quaternion orientation, and 3D scale.

        .. math::
            M = \\begin{bmatrix}
            s_x R_{00} & s_y R_{01} & s_z R_{02} & p_x \\\\
            s_x R_{10} & s_y R_{11} & s_z R_{12} & p_y \\\\
            s_x R_{20} & s_y R_{21} & s_z R_{22} & p_z \\\\
            0 & 0 & 0 & 1
            \\end{bmatrix}

        Where:

        * :math:`R` is the 3x3 rotation matrix extracted from the input matrix after removing scale.
        * :math:`p` is the 3D position vector :math:`[p_x, p_y, p_z]` extracted from the input matrix.
        * :math:`s` is the 3D scale vector :math:`[s_x, s_y, s_z]` extracted from the input matrix.

        Args:
            m (Matrix[Float, 4, 4]): The matrix to decompose.

        Returns:
            Tuple[Vector[Float, 3], Quaternion[Float], Vector[Float, 3]]: A tuple containing the position vector, quaternion orientation, and scale vector.
        """
        # extract position
        position = vec3(m[0, 3], m[1, 3], m[2, 3])
        # extract rotation matrix components
        r00, r01, r02 = m[0, 0], m[0, 1], m[0, 2]
        r10, r11, r12 = m[1, 0], m[1, 1], m[1, 2]
        r20, r21, r22 = m[2, 0], m[2, 1], m[2, 2]
        # get scale magnitudes
        sx = wp.sqrt(r00 * r00 + r10 * r10 + r20 * r20)
        sy = wp.sqrt(r01 * r01 + r11 * r11 + r21 * r21)
        sz = wp.sqrt(r02 * r02 + r12 * r12 + r22 * r22)
        # normalize rotation matrix components
        if sx != zero:
            r00 /= sx
            r10 /= sx
            r20 /= sx
        if sy != zero:
            r01 /= sy
            r11 /= sy
            r21 /= sy
        if sz != zero:
            r02 /= sz
            r12 /= sz
            r22 /= sz
        # extract rotation (quaternion)
        rotation = wp.quat_from_matrix(mat33(r00, r01, r02, r10, r11, r12, r20, r21, r22))
        # extract scale
        scale = vec3(sx, sy, sz)
        return position, rotation, scale

    return transform_decompose


transform_decompose = wp.func(
    create_transform_decompose_func(wp.float32),
    name="transform_decompose",
)
wp.func(
    create_transform_decompose_func(wp.float16),
    name="transform_decompose",
)
wp.func(
    create_transform_decompose_func(wp.float64),
    name="transform_decompose",
)


# register API functions so they appear in the documentation

wp._src.context.register_api_function(
    norm_l1,
    group="Vector Math",
    python_callable=True,
    differentiable=True,
)
wp._src.context.register_api_function(
    norm_l2,
    group="Vector Math",
    python_callable=True,
    differentiable=True,
)
wp._src.context.register_api_function(
    norm_huber,
    group="Vector Math",
    python_callable=True,
    differentiable=True,
)
wp._src.context.register_api_function(
    norm_pseudo_huber,
    group="Vector Math",
    python_callable=True,
    differentiable=True,
)
wp._src.context.register_api_function(
    smooth_normalize,
    group="Vector Math",
    python_callable=True,
    differentiable=True,
)
wp._src.context.register_api_function(
    quat_from_euler,
    group="Quaternion Math",
    python_callable=True,
    differentiable=True,
)
wp._src.context.register_api_function(
    quat_to_euler,
    group="Quaternion Math",
    python_callable=True,
    differentiable=True,
)
wp._src.context.register_api_function(
    quat_to_rpy,
    group="Quaternion Math",
    python_callable=True,
    differentiable=True,
)
wp._src.context.register_api_function(
    quat_twist,
    group="Quaternion Math",
    python_callable=True,
    differentiable=True,
)
wp._src.context.register_api_function(
    quat_twist_angle,
    group="Quaternion Math",
    python_callable=True,
    differentiable=True,
)
wp._src.context.register_api_function(
    quat_twist_angle_signed,
    group="Quaternion Math",
    python_callable=True,
    differentiable=True,
)
wp._src.context.register_api_function(
    velocity_at_point,
    group="Spatial Math",
    python_callable=True,
    differentiable=True,
)
wp._src.context.register_api_function(
    transform_from_matrix,
    group="Transformations",
    python_callable=True,
    differentiable=True,
)
wp._src.context.register_api_function(
    transform_to_matrix,
    group="Transformations",
    python_callable=True,
    differentiable=True,
)
wp._src.context.register_api_function(
    transform_compose,
    group="Transformations",
    python_callable=True,
    differentiable=True,
)
wp._src.context.register_api_function(
    transform_decompose,
    group="Transformations",
    python_callable=True,
    differentiable=True,
)
wp._src.context.register_api_function(
    transform_twist,
    group="Spatial Math",
    python_callable=False,
    differentiable=True,
)
wp._src.context.register_api_function(
    transform_wrench,
    group="Spatial Math",
    python_callable=False,
    differentiable=True,
)
