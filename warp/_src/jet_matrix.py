# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Matrix types and operations for second-order jet spaces."""

from functools import cache

import warp as wp
from warp._src.context import builtin_functions
from warp._src.jet import (
    _component_index,
    _eig3_gap,
    _range_safe_compute_type,
    _register,
    _svd2_angles,
    _svd3_weights,
    _svd_epsilon,
)
from warp._src.types import matrix, vector


def _mixed(jet_a, plain_a, jet_b, plain_b):
    return ((jet_a, jet_b), (jet_a, plain_b), (plain_a, jet_b))


def make_matrix_types(width, dtype, Scalar, Vec2, Vec3, constant_vec2, constant_vec3):
    # Rows reuse all the component arithmetic and indexing of second-order vectors.
    @wp.struct
    class Jet2Mat22:
        r0: Vec2
        r1: Vec2

    @wp.struct
    class Jet2Mat23:
        r0: Vec3
        r1: Vec3

    @wp.struct
    class Jet2Mat32:
        r0: Vec2
        r1: Vec2
        r2: Vec2

    @wp.struct
    class Jet2Mat33:
        r0: Vec3
        r1: Vec3
        r2: Vec3

    @wp.func(inline=True)
    def make_mat22(c0: Vec2, c1: Vec2):
        return Jet2Mat22(Vec2(c0.x, c1.x), Vec2(c0.y, c1.y))

    @wp.func(inline=True)
    def make_mat23(c0: Vec2, c1: Vec2, c2: Vec2):
        return Jet2Mat23(Vec3(c0.x, c1.x, c2.x), Vec3(c0.y, c1.y, c2.y))

    @wp.func(inline=True)
    def make_mat32(c0: Vec3, c1: Vec3):
        return Jet2Mat32(Vec2(c0.x, c1.x), Vec2(c0.y, c1.y), Vec2(c0.z, c1.z))

    @wp.func(inline=True)
    def make_mat33(c0: Vec3, c1: Vec3, c2: Vec3):
        return Jet2Mat33(Vec3(c0.x, c1.x, c2.x), Vec3(c0.y, c1.y, c2.y), Vec3(c0.z, c1.z, c2.z))

    from_cols = {(2, 2): make_mat22, (2, 3): make_mat23, (3, 2): make_mat32, (3, 3): make_mat33}
    matrices = {(2, 2): Jet2Mat22, (2, 3): Jet2Mat23, (3, 2): Jet2Mat32, (3, 3): Jet2Mat33}
    vectors = {2: Vec2, 3: Vec3}

    @wp.func
    def cofactor_term(entry: Scalar, b: Scalar, c: Scalar, d: Scalar, e: Scalar):
        # The derivative of the determinant with respect to an entry is its
        # cofactor. Only the cofactor's first derivatives enter the Hessian.
        cof = b.value * c.value - d.value * e.value
        dcof = b.grad * c.value + b.value * c.grad - d.grad * e.value - d.value * e.grad
        return Scalar(entry.value * cof, entry.grad * cof, entry.hess * cof + wp.outer(entry.grad, dcof))

    @wp.func
    def cofactor_row(a: Vec3, b: Vec3, c: Vec3):
        return (
            cofactor_term(a.x, b.y, c.z, b.z, c.y)
            + cofactor_term(a.y, b.z, c.x, b.x, c.z)
            + cofactor_term(a.z, b.x, c.y, b.y, c.x)
        )

    @wp.func
    def determinant(a: Jet2Mat22):
        return a.r0.x * a.r1.y - a.r0.y * a.r1.x

    @wp.func
    def determinant(a: Jet2Mat33):
        # Expanding along any one row gives the value. All three rows
        # contribute derivatives when the input varies.
        x = cofactor_row(a.r0, a.r1, a.r2)
        y = cofactor_row(a.r1, a.r2, a.r0)
        z = cofactor_row(a.r2, a.r0, a.r1)
        return Scalar(x.value, x.grad + y.grad + z.grad, x.hess + y.hess + z.hess)

    _register("determinant", determinant)

    def register_shape(rows, cols):
        Mat = matrices[rows, cols]
        transpose_rows = from_cols[cols, rows]
        Row, Col = vectors[cols], vectors[rows]
        Native = matrix((rows, cols), dtype)
        NativeRow, NativeCol = vector(cols, dtype), vector(rows, dtype)
        constant_row = constant_vec2 if cols == 2 else constant_vec3
        Index = wp.vec2i if rows == 2 else wp.vec3i

        @wp.func
        def row_index(i: int):
            if wp.static(rows == 2):
                return Index(0, 1)[i]
            else:
                return Index(0, 1, 2)[i]

        @wp.func
        def extract(a: Mat, i: int):
            r = row_index(i)
            if r == 0:
                return a.r0
            if wp.static(rows == 3):
                if r == 2:
                    return a.r2
            return a.r1

        @wp.func
        def extract(a: Mat, i: int, j: int):
            row = a[i]
            return row[j]

        @wp.func
        def assign_copy(a: Mat, i: int, value: Row):
            r = _component_index(i, rows)
            if wp.static(rows == 2):
                if r == 0:
                    return Mat(value, a.r1)
                return Mat(a.r0, value)
            else:
                if r == 0:
                    return Mat(value, a.r1, a.r2)
                if r == 1:
                    return Mat(a.r0, value, a.r2)
                return Mat(a.r0, a.r1, value)

        @wp.func
        def assign_copy(a: Mat, i: int, value: NativeRow):
            return assign_copy(a, i, constant_row(value))

        def register_entry_assignment(Value):
            @wp.func
            def set_entry(a: Mat, i: int, j: int, value: Value):
                row = a[i]
                row[j] = value
                return assign_copy(a, i, row)

            _register("assign_copy", set_entry)

        register_entry_assignment(Scalar)
        register_entry_assignment(dtype)
        _register("extract", extract)
        _register("assign_copy", assign_copy)

        @wp.func
        def transpose(a: Mat):
            if wp.static(rows == 2):
                return transpose_rows(a.r0, a.r1)
            else:
                return transpose_rows(a.r0, a.r1, a.r2)

        @wp.func
        def neg(x: Mat):
            if wp.static(rows == 2):
                return Mat(-x.r0, -x.r1)
            else:
                return Mat(-x.r0, -x.r1, -x.r2)

        @wp.func
        def pos(x: Mat):
            return x

        _register("transpose", transpose)
        _register("neg", neg)
        _register("pos", pos)

        def register_row_op(name, A, B, scalar_a=False, scalar_b=False):
            op = builtin_functions[name]

            @wp.func(name=f"jet2_mat_{name}")
            def apply(a: A, b: B):
                m = Mat()
                for r in range(wp.static(rows)):
                    if wp.static(scalar_a):
                        m[r] = op(a, b[r])
                    elif wp.static(scalar_b):
                        m[r] = op(a[r], b)
                    else:
                        m[r] = op(a[r], b[r])
                return m

            _register(name, apply)

        for A, B in _mixed(Mat, Native, Mat, Native):
            for name in ("add", "sub", "cw_mul", "cw_div"):
                register_row_op(name, A, B)

        for M, S in _mixed(Mat, Native, Scalar, dtype):
            register_row_op("mul", M, S, scalar_b=True)
            register_row_op("div", M, S, scalar_b=True)
            register_row_op("mul", S, M, scalar_a=True)

        def register_ddot(A, B):
            @wp.func
            def ddot(a: A, b: B):
                s = wp.dot(a[0], b[0]) + wp.dot(a[1], b[1])
                if wp.static(rows == 3):
                    s += wp.dot(a[2], b[2])
                return s

            _register("ddot", ddot)

        def register_outer(A, B):
            @wp.func
            def outer(a: A, b: B):
                if wp.static(rows == 2):
                    return Mat(a[0] * b, a[1] * b)
                else:
                    return Mat(a[0] * b, a[1] * b, a[2] * b)

            _register("outer", outer)

        def register_matvec(A, B):
            @wp.func
            def matvec(a: A, b: B):
                if wp.static(rows == 2):
                    return Col(wp.dot(a[0], b), wp.dot(a[1], b))
                else:
                    return Col(wp.dot(a[0], b), wp.dot(a[1], b), wp.dot(a[2], b))

            _register("mul", matvec)

        def register_vecmat(A, B):
            @wp.func
            def vecmat(a: A, b: B):
                v = a[0] * b[0] + a[1] * b[1]
                if wp.static(rows == 3):
                    v += a[2] * b[2]
                return v

            _register("mul", vecmat)

        def register_matmul(A, B, Result):
            @wp.func
            def matmul(a: A, b: B):
                if wp.static(rows == 2):
                    return Result(a[0] * b, a[1] * b)
                else:
                    return Result(a[0] * b, a[1] * b, a[2] * b)

            _register("mul", matmul)

        for A, B in _mixed(Mat, Native, Mat, Native):
            register_ddot(A, B)
        for A, B in _mixed(Col, NativeCol, Row, NativeRow):
            register_outer(A, B)
        for A, B in _mixed(Mat, Native, Row, NativeRow):
            register_matvec(A, B)
        for A, B in _mixed(Col, NativeCol, Mat, Native):
            register_vecmat(A, B)
        for n in (2, 3):
            for A, B in _mixed(Mat, Native, matrices[cols, n], matrix((cols, n), dtype)):
                register_matmul(A, B, matrices[rows, n])

        if rows == cols:

            @wp.func
            def get_diag(mat: Mat):
                if wp.static(rows == 2):
                    return Row(mat.r0.x, mat.r1.y)
                else:
                    return Row(mat.r0.x, mat.r1.y, mat.r2.z)

            @wp.func
            def diag(vec: Row):
                z = Scalar()
                if wp.static(rows == 2):
                    return Mat(Row(vec.x, z), Row(z, vec.y))
                else:
                    return Mat(Row(vec.x, z, z), Row(z, vec.y, z), Row(z, z, vec.z))

            @wp.func
            def trace(a: Mat):
                s = a.r0.x + a.r1.y
                if wp.static(rows == 3):
                    s += a.r2.z
                return s

            @wp.func
            def inverse(a: Mat):
                det = determinant(a)
                if det.value == dtype(0.0):
                    return Mat()
                if wp.static(rows == 2):
                    return Mat(Row(a.r1.y, -a.r0.y), Row(-a.r1.x, a.r0.x)) / det
                else:
                    cof = Mat(wp.cross(a.r1, a.r2), wp.cross(a.r2, a.r0), wp.cross(a.r0, a.r1))
                    return wp.transpose(cof) / det

            for name, fn in (
                ("get_diag", get_diag),
                ("diag", diag),
                ("trace", trace),
                ("inverse", inverse),
            ):
                _register(name, fn)

    for shape in matrices:
        register_shape(*shape)

    @wp.func
    def skew(vec: Vec3):
        z = Scalar()
        return Jet2Mat33(Vec3(z, -vec.z, vec.y), Vec3(vec.z, z, -vec.x), Vec3(-vec.y, vec.x, z))

    _register("skew", skew)

    for name, n in (("svd2", 2), ("svd3", 3), ("eig3", 3)):
        _register_decomposition(name, n, width, dtype, Scalar, vectors[n], matrices[n, n])

    return {
        "mat22": Jet2Mat22,
        "mat23": Jet2Mat23,
        "mat32": Jet2Mat32,
        "mat33": Jet2Mat33,
        "make_mat22": make_mat22,
        "make_mat23": make_mat23,
        "make_mat32": make_mat32,
        "make_mat33": make_mat33,
    }


def _register_decomposition(name, n, width, dtype, Scalar, Vec, Mat):
    # Construct the first-order specialization only for kernels which call this
    # decomposition. A first-order jet of dA/dq has one row of A's Hessian as
    # its gradient, so differentiating the factor JVP yields a whole Hessian row.
    @cache
    def implementation():
        return _decomposition(name, n, width, dtype, Scalar, Vec, Mat)

    @wp.func(name=f"jet2_{name}")
    def decompose(A: Mat):
        return wp.static(implementation())(A)

    outputs = (Mat, Vec) if name == "eig3" else (Mat, Vec, Mat)
    decompose.value_func = lambda arg_types, arg_values: outputs
    _register(name, decompose)


def _decomposition(name, n, width, dtype, Scalar, Vec, Mat):
    J = wp.JetSpace(width, dtype=dtype)
    Compute = _range_safe_compute_type(dtype)
    W = wp.JetSpace(width, dtype=Compute)
    Native = matrix((n, n), dtype)
    WideMat = matrix((n, n), Compute)
    WideVec = vector(n, Compute)
    First = J.jet_type(Native)
    Wide = W.jet_type(WideMat)
    WideV = W.jet_type(WideVec)
    Grad = J.grad_type(Native)
    WideGrad = W.grad_type(WideMat)
    WideVGrad = W.grad_type(WideVec)
    Hess = matrix((width, width), dtype)
    MatrixHess = matrix((n * n * width, width), dtype)
    VectorHess = matrix((n * width, width), dtype)
    eigen = name == "eig3"
    eps = _svd_epsilon(dtype)

    @wp.func
    def primal(a: Mat):
        v = Native()
        g = Grad()
        for r in range(wp.static(n)):
            for c in range(wp.static(n)):
                entry = a[r, c]
                v[r, c] = entry.value
                g[r * n + c] = entry.grad
        return First(v, g)

    @wp.func
    def partial(a: Mat, q: int):
        v = WideMat()
        g = WideGrad()
        for r in range(wp.static(n)):
            for c in range(wp.static(n)):
                entry = a[r, c]
                v[r, c] = Compute(entry.grad[q])
                g[r * n + c] = W.grad_type_scalar(entry.hess[q])
        return Wide(v, g)

    @wp.func
    def svd3_pair(si: W.scalar, sj: W.scalar, pij: W.scalar, pji: W.scalar):
        u, v = _svd3_weights(si, sj, Compute(1.0), Compute(eps))
        return u * pij + v * pji, v * pij + u * pji

    @wp.func
    def rotations(s: WideV, P: Wide):
        # Angular velocities in the factor bases. Differentiating these
        # expressions also differentiates the (clamped) spectral gaps.
        z = W.constant(Compute(0.0))
        if wp.static(eigen):
            floor = W.constant(Compute(1.0e-6))
            g01 = _eig3_gap(s[1] - s[0], floor, Compute(0.0))
            g02 = _eig3_gap(s[2] - s[0], floor, Compute(0.0))
            g12 = _eig3_gap(s[2] - s[1], floor, Compute(0.0))
            k = W.make_mat33(
                W.make_vec3(z, -P[1, 0] / g01, -P[2, 0] / g02),
                W.make_vec3(P[0, 1] / g01, z, -P[2, 1] / g12),
                W.make_vec3(P[0, 2] / g02, P[1, 2] / g12, z),
            )
            return k, k
        elif wp.static(n == 2):
            total = s[0] + s[1]
            diff = s[0] - s[1]
            u, v = _svd2_angles(P[0, 1], P[1, 0], total, diff, Compute(eps), z, Compute(2.0))
            return W.make_mat22(W.make_vec2(z, -u), W.make_vec2(u, z)), W.make_mat22(
                W.make_vec2(z, -v), W.make_vec2(v, z)
            )
        else:
            u01, v01 = svd3_pair(s[0], s[1], P[0, 1], P[1, 0])
            u02, v02 = svd3_pair(s[0], s[2], P[0, 2], P[2, 0])
            u12, v12 = svd3_pair(s[1], s[2], P[1, 2], P[2, 1])
            return wp.skew(W.make_vec3(-u12, u02, -u01)), wp.skew(W.make_vec3(-v12, v02, -v01))

    @wp.func
    def assemble_matrix(f: First, h: MatrixHess):
        m = Mat()
        for r in range(wp.static(n)):
            for c in range(wp.static(n)):
                k = r * n + c
                block = Hess()
                for q in range(wp.static(width)):
                    block[q] = h[k * width + q]
                m[r, c] = Scalar(f.value[r, c], f.grad[k], block)
        return m

    FirstVec = J.jet_type(vector(n, dtype))

    @wp.func
    def assemble_vector(f: FirstVec, h: VectorHess):
        v = Vec()
        for k in range(wp.static(n)):
            block = Hess()
            for q in range(wp.static(width)):
                block[q] = h[k * width + q]
            v[k] = Scalar(f.value[k], f.grad[k], block)
        return v

    @wp.func
    def decompose(a: Mat):
        f = primal(a)
        if wp.static(eigen):
            u, s = wp.eig3(f)
            v = u
        elif wp.static(n == 2):
            u, s, v = wp.svd2(f)
        else:
            u, s, v = wp.svd3(f)
        U = Wide(WideMat(u.value), WideGrad(u.grad))
        V = Wide(WideMat(v.value), WideGrad(v.grad))
        S = WideV(WideVec(s.value), WideVGrad(s.grad))
        ut = wp.transpose(U)
        hu = MatrixHess()
        hv = MatrixHess()
        hs = VectorHess()
        # Keep one copy of the factor JVP in the generated kernel for all
        # Hessian rows, including spaces wide enough to seed a whole matrix.
        q = int(0)
        while q < wp.static(width):
            p = ut * partial(a, q) * V
            ku, kv = rotations(S, p)
            du = U * ku
            if wp.static(not eigen):
                dv = V * kv
            for r in range(wp.static(n)):
                hs[r * width + q] = J.grad_type_scalar(p.grad[r * n + r])
                for c in range(wp.static(n)):
                    k = r * n + c
                    hu[k * width + q] = J.grad_type_scalar(du.grad[k])
                    if wp.static(not eigen):
                        hv[k * width + q] = J.grad_type_scalar(dv.grad[k])
            q += 1
        if wp.static(eigen):
            return assemble_matrix(u, hu), assemble_vector(s, hs)
        else:
            return assemble_matrix(u, hu), assemble_vector(s, hs), assemble_matrix(v, hv)

    return decompose
