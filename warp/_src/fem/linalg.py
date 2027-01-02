# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import warp as wp
from warp._src.types import type_scalar_type


@wp.func
def generalized_outer(x: wp.types.vector(Any, wp.Scalar), y: wp.types.vector(Any, wp.Scalar)):
    """Compute a generalized outer product.

    Args:
        x: Vector input.
        y: Vector input.

    Returns:
        Matrix (``x y^T``).
    """
    return wp.outer(x, y)


@wp.func
def generalized_outer(x: wp.Scalar, y: wp.types.vector(Any, wp.Scalar)):
    """Compute a generalized outer product.

    Args:
        x: Scalar input.
        y: Vector input.

    Returns:
        Vector (``x y``).
    """
    return x * y


@wp.func
def generalized_outer(x: wp.types.vector(Any, wp.Scalar), y: wp.Scalar):
    """Compute a generalized outer product.

    Args:
        x: Vector input.
        y: Scalar input.

    Returns:
        Vector (``x y``).
    """
    return x * y


@wp.func
def generalized_outer(x: wp.quatf, y: wp.types.vector(Any, wp.Scalar)):
    """Compute a generalized outer product.

    Args:
        x: Quaternion input.
        y: Vector input.

    Returns:
        Matrix (``x y^T``).
    """
    return generalized_outer(wp.vec4(x[0], x[1], x[2], x[3]), y)


@wp.func
def generalized_inner(x: wp.types.vector(Any, wp.Scalar), y: wp.types.vector(Any, wp.Scalar)):
    """Compute a generalized inner product.

    Args:
        x: Vector input.
        y: Vector input.

    Returns:
        Scalar (``y^T x``).
    """
    return wp.dot(x, y)


@wp.func
def generalized_inner(x: wp.Scalar, y: wp.Scalar):
    """Compute a generalized inner product.

    Args:
        x: Scalar input.
        y: Scalar input.

    Returns:
        Scalar (``x y``).
    """
    return x * y


@wp.func
def generalized_inner(x: wp.types.matrix((Any, Any), wp.Scalar), y: wp.types.vector(Any, wp.Scalar)):
    """Compute a generalized inner product.

    Args:
        x: Matrix input.
        y: Vector input.

    Returns:
        Vector (``y^T x``).
    """
    return y @ x


@wp.func
def generalized_inner(x: wp.types.vector(Any, wp.Scalar), y: wp.types.matrix((Any, Any), wp.Scalar)):
    """Compute a generalized inner product.

    Args:
        x: Vector input.
        y: Matrix input.

    Returns:
        Vector (``x^T y``).
    """
    return x @ y


@wp.func
def generalized_inner(x: wp.types.matrix((Any, Any), wp.Scalar), y: wp.types.matrix((Any, Any), wp.Scalar)):
    """Compute a generalized inner product.

    Args:
        x: Matrix input.
        y: Matrix input.

    Returns:
        Scalar (``x : y``).
    """
    return wp.ddot(x, y)


@wp.func
def basis_coefficient(val: wp.Scalar, i: int):
    return val


@wp.func
def basis_coefficient(val: wp.types.matrix((Any, Any), wp.Scalar), i: int):
    cols = int(type(val[0]).length)
    row = i // cols
    col = i - row * cols
    return val[row, col]


@wp.func
def basis_coefficient(val: Any, i: int):
    return val[i]


@wp.func
def basis_coefficient(val: wp.types.vector(Any, wp.Scalar), i: int, j: int):
    # treat as row vector
    return val[j]


@wp.func
def basis_coefficient(val: wp.types.matrix((Any, Any), wp.Scalar), i: int, j: int):
    return val[i, j]


@wp.func
def symmetric_part(x: Any):
    """Symmetric part of a square tensor."""
    return x.dtype(0.5) * (x + wp.transpose(x))


@wp.func
def spherical_part(x: wp.types.matrix((2, 2), wp.Scalar)):
    """Spherical part of a square tensor."""
    return x.dtype(0.5) * wp.trace(x) * wp.identity(n=2, dtype=x.dtype)


@wp.func
def spherical_part(x: wp.types.matrix((3, 3), wp.Scalar)):
    """Spherical part of a square tensor."""
    return (wp.trace(x) / x.dtype(3.0)) * wp.identity(n=3, dtype=x.dtype)


@wp.func
def skew_part(x: wp.types.matrix((2, 2), wp.Scalar)):
    """Skew part of a 2x2 tensor as corresponding rotation angle."""
    return x.dtype(0.5) * (x[1, 0] - x[0, 1])


@wp.func
def skew_part(x: wp.types.matrix((3, 3), wp.Scalar)):
    """Skew part of a 3x3 tensor as the corresponding rotation vector."""
    a = x.dtype(0.5) * (x[2, 1] - x[1, 2])
    b = x.dtype(0.5) * (x[0, 2] - x[2, 0])
    c = x.dtype(0.5) * (x[1, 0] - x[0, 1])
    return type(x[0])(a, b, c)


@wp.func
def _sqrt_min_normal(_value: wp.float16):
    # sqrt(HALF_MIN) = sqrt(2^-14) = 2^-7; below this, squaring may underflow.
    return wp.float16(0.0078125)


@wp.func
def _sqrt_min_normal(_value: wp.bfloat16):
    # sqrt(min normal) = sqrt(2^-126) = 2^-63; below this, squaring may underflow.
    return wp.bfloat16(1.0842021724855044e-19)


@wp.func
def _sqrt_min_normal(_value: wp.float32):
    # sqrt(FLT_MIN) = sqrt(2^-126) = 2^-63; below this, squaring may underflow.
    return wp.float32(1.0842021724855044e-19)


@wp.func
def _sqrt_min_normal(_value: wp.float64):
    # sqrt(DBL_MIN) = sqrt(2^-1022) = 2^-511; below this, squaring may underflow.
    return wp.float64(1.4916681462400413e-154)


@wp.func
def _householder_reflection(x: Any, pivot: int):
    """Build a Householder reflection, scaling only to avoid underflow."""
    zero = x.dtype(0.0)
    two = x.dtype(2.0)

    norm = wp.length(x)
    if norm < _sqrt_min_normal(x[0]):
        scale = wp.max(wp.abs(x))
        if scale == zero:
            return x, zero
        x /= scale
        norm = wp.length(x)

    alpha = norm * wp.sign(x[pivot])
    x[pivot] += alpha
    return x, two / wp.length_sq(x)


@wp.func
def householder_qr_decomposition(A: Any):
    """
    QR decomposition of a square matrix using Householder reflections

    Returns Q and R such that Q R = A, Q orthonormal (such that QQ^T = Id), R upper triangular
    """

    x = type(A[0])()
    Q = wp.identity(n=type(x).length, dtype=A.dtype)

    zero = x.dtype(0.0)
    for i in range(type(x).length):
        for k in range(type(x).length):
            x[k] = wp.where(k < i, zero, A[k, i])

        x, two_over_x_sq = _householder_reflection(x, i)

        A -= wp.outer(two_over_x_sq * x, x * A)
        Q -= wp.outer(Q * x, two_over_x_sq * x)

    return Q, A


@wp.func
def householder_make_hessenberg(A: Any):
    """Transform a square matrix to Hessenberg form (single lower diagonal) using Householder reflections.

    Returns:
        Q and H such that Q H Q^T = A, Q orthonormal, H under Hessenberg form
        If A is symmetric, H will be tridiagonal
    """

    x = type(A[0])()
    Q = wp.identity(n=type(x).length, dtype=A.dtype)

    zero = x.dtype(0.0)
    for i in range(1, type(x).length):
        for k in range(type(x).length):
            x[k] = wp.where(k < i, zero, A[k, i - 1])

        x, two_over_x_sq = _householder_reflection(x, i)

        # apply on both sides
        A -= wp.outer(two_over_x_sq * x, x * A)
        A -= wp.outer(A * x, two_over_x_sq * x)
        Q -= wp.outer(Q * x, two_over_x_sq * x)

    return Q, A


@wp.func
def solve_triangular(R: Any, b: Any):
    """Solve for R x = b where R is an upper triangular matrix.

    Returns x
    """
    zero = b.dtype(0)
    x = type(b)(b.dtype(0))
    for i in range(b.length, 0, -1):
        j = i - 1
        r = b[j] - wp.dot(R[j], x)
        x[j] = wp.where(R[j, j] == zero, zero, r / R[j, j])

    return x


@wp.func
def inverse_qr(A: Any):
    """Compute the inverse of a square matrix using QR factorization.

    Args:
        A: Square matrix to invert.

    Returns:
        Inverse of ``A``.
    """

    Q, R = householder_qr_decomposition(A)

    A_inv = type(A)()
    for i in range(type(A[0]).length):
        A_inv[i] = solve_triangular(R, Q[i])  # ith column of Q^T

    return wp.transpose(A_inv)


@wp.func
def _wilkinson_shift(a: Any, b: Any, c: Any):
    # Wilkinson shift: estimate eigenvalue of 2x2 symmetric matrix [a, c, c, b]
    if c == type(a)(0.0):
        return b

    half = type(a)(0.5)
    d = half * (a - b)
    root = wp.sqrt(d * d + c * c)
    if root < _sqrt_min_normal(a):
        scale = wp.max(wp.abs(d), wp.abs(c))
        d_scaled = d / scale
        c_scaled = c / scale
        root = scale * wp.sqrt(d_scaled * d_scaled + c_scaled * c_scaled)

    return b - c * (c / (d + wp.copysign(root, d)))


@wp.func
def _givens_rotation(a: Any, b: Any):
    # Givens rotation [[c -s], [s c]] such that sa+cb =0
    zero = type(a)(0.0)
    one = type(a)(1.0)

    if b == zero:
        # id rotation
        return one, zero

    norm = wp.sqrt(a * a + b * b)
    if norm < _sqrt_min_normal(a):
        scale = wp.max(wp.abs(a), wp.abs(b))
        a /= scale
        b /= scale
        norm = wp.sqrt(a * a + b * b)

    inv_norm = one / norm
    return a * inv_norm, -b * inv_norm


@wp.func
def _dtype_epsilon(_value: wp.float16):
    return wp.float16(0.0009765625)


@wp.func
def _dtype_epsilon(_value: wp.bfloat16):
    return wp.bfloat16(0.0078125)


@wp.func
def _dtype_epsilon(_value: wp.float32):
    return wp.float32(1.1920928955078125e-7)


@wp.func
def _dtype_epsilon(_value: wp.float64):
    return wp.float64(2.220446049250313e-16)


@wp.func
def _is_negligible_coupling(e: Any, a: Any, b: Any, tol: Any, eps: Any):
    abs_e = wp.abs(e)
    abs_sum = wp.abs(a) + wp.abs(b)
    if abs_e <= tol * abs_sum:
        return True
    # The tests below are bounded by eps * abs_sum; exit early to skip the square roots
    if abs_e > eps * abs_sum:
        return False

    # Relative to the diagonal geometric mean; the eps^2 floor lets couplings to exactly-zero diagonal terms deflate
    return abs_e <= wp.max(eps * wp.sqrt(wp.abs(a)) * wp.sqrt(wp.abs(b)), eps * eps * abs_sum)


@wp.func
def tridiagonal_symmetric_eigenvalues_qr(D: Any, L: Any, Q: Any, tol: Any):
    """
    Compute the eigenvalues and eigen vectors of a symmetric tridiagonal matrix using the
    Symmetric tridiagonal QR algorithm with implicit Wilkinson shift

    Args:
        D: Main diagonal of the matrix
        L: Lower diagonal of the matrix, indexed such that L[i] = A[i+1, i]
        Q: Initialization for the eigenvectors, useful if a pre-transformation has been applied, otherwise may be identity
        tol: Tolerance on off-diagonal terms, relative to their neighboring diagonal terms. Tolerances below the
            machine epsilon of the scalar type fall back to the tightest attainable criterion.

    Returns a tuple (D: vector of eigenvalues, P: matrix with one eigenvector per row) such that A = P^T D P


    Ref: Arbenz P, Numerical Methods for Solving Large Scale Eigenvalue Problems, Chapter 4 (QR algorithm, Mar 13, 2018)
    """

    two = D.dtype(2.0)
    m = int(D.length)
    eps = _dtype_epsilon(D[0])

    # Normalize so that rotations within blocks of small magnitude do not underflow;
    # clamping to the smallest normal value keeps the inverse finite for subnormal inputs
    scale = wp.max(wp.max(wp.abs(D)), wp.max(wp.abs(L)))
    if scale == D.dtype(0.0):
        return D, Q
    scale = wp.max(scale, _sqrt_min_normal(scale) * _sqrt_min_normal(scale))
    inv_scale = D.dtype(1.0) / scale
    D = D * inv_scale
    L = L * inv_scale

    start = int(0)
    y = D.dtype(0.0)  # moving buldge
    x = D.dtype(0.0)  # coeff atop buldge

    for _ in range(32 * m):  # failsafe, usually converges faster than that
        # Zero negligible couplings; rotations never touch couplings outside their block, so these stay zero
        converged = bool(True)
        for k in range(m - 1):
            if _is_negligible_coupling(L[k], D[k], D[k + 1], tol, eps):
                L[k] = D.dtype(0.0)
            else:
                converged = False

        if converged:
            break

        # Iterate over all independent (deflated) blocks
        end = int(-1)

        for k in range(m - 1):
            if k >= end:
                # Check if new block is starting
                if k == end or L[k] == D.dtype(0.0):
                    continue

                # Find end of block
                start = k
                end = start + 1
                while end + 1 < m:
                    if L[end] == D.dtype(0.0):
                        break
                    end += 1

                # Wilkinson shift (an eigenvalue of the last 2x2 block)
                shift = _wilkinson_shift(D[end - 1], D[end], L[end - 1])

                # start with eliminating lower diag of first column of shifted matrix
                # (i.e. first step of explicit QR factorization)
                # Then all further steps eliminate the buldge (second diag) of the non-shifted matrix
                x = D[start] - shift
                y = L[start]

            c, s = _givens_rotation(x, y)

            # Apply Givens rotation on both sides of tridiagonal matrix

            # middle block
            d = D[k] - D[k + 1]
            z = (two * c * L[k] + d * s) * s
            D[k] -= z
            D[k + 1] += z
            L[k] = d * c * s + (c * c - s * s) * L[k]

            if k > start:
                L[k - 1] = c * x - s * y

            x = L[k]
            y = -s * L[k + 1]  # new buldge
            L[k + 1] *= c

            # apply givens rotation on left of Q
            # note: Q is transposed compared to usual impls, as Warp makes it easier to index rows
            Qk0 = Q[k]
            Qk1 = Q[k + 1]
            Q[k] = c * Qk0 - s * Qk1
            Q[k + 1] = c * Qk1 + s * Qk0

    return D * scale, Q


@wp.func
def symmetric_eigenvalues_qr(A: Any, tol: Any):
    """
    Compute the eigenvalues and eigen vectors of a square symmetric matrix A using the QR algorithm

    Args:
        A: square symmetric matrix
        tol: Tolerance on off-diagonal terms, relative to their neighboring diagonal terms. Tolerances below the
            machine epsilon of the scalar type fall back to the tightest attainable criterion.

    Returns a tuple (D: vector of eigenvalues, P: matrix with one eigenvector per row) such that A = P^T D P
    """

    # Put A under Hessenberg form (tridiagonal)
    Q, H = householder_make_hessenberg(A)

    # tridiagonal storage for H
    D = wp.get_diag(H)
    L = type(D)(A.dtype(0.0))
    for i in range(1, type(D).length):
        L[i - 1] = H[i, i - 1]

    Qt = wp.transpose(Q)
    ev, P = tridiagonal_symmetric_eigenvalues_qr(D, L, Qt, tol)
    return ev, P


def _same_array_view(a: wp.array, b: wp.array) -> bool:
    return a is b or (
        a.device == b.device and a.dtype == b.dtype and a.ptr == b.ptr and a.shape == b.shape and a.strides == b.strides
    )


def array_axpy(x: wp.array, y: wp.array, alpha: float = 1.0, beta: float = 1.0):
    """Compute ``y = alpha*x + beta*y``."""
    from warp._src.context import runtime  # noqa: PLC0415

    dtype = type_scalar_type(y.dtype)

    alpha = dtype(alpha)
    beta = dtype(beta)

    if x.shape != y.shape or x.device != y.device:
        raise ValueError("x and y arrays must have the same shape and device")

    # array_axpy requires a custom adjoint; unfortunately we cannot use `wp.func_grad`
    # as generic functions are not supported yet. Instead we use a non-differentiable kernel
    # and record a custom adjoint function on the tape.

    # temporarily disable tape to avoid printing warning that kernel is not differentiable
    (tape, runtime.tape) = (runtime.tape, None)
    wp.launch(kernel=_array_axpy_kernel, dim=x.shape, device=x.device, inputs=[x, y, alpha, beta])
    runtime.tape = tape

    if tape is not None and (x.requires_grad or y.requires_grad):
        arrays = [a for a in (x, y) if isinstance(a, wp.array) and a.grad is not None]

        def backward_axpy():
            (active_tape, runtime.tape) = (runtime.tape, None)
            try:
                for arr in (x, y):
                    if arr.grad is not None:
                        tape.gradients[arr] = arr.grad

                x_grad = x.grad
                y_grad = y.grad

                if x_grad is not None and y_grad is not None and _same_array_view(x_grad, y_grad):
                    # y = (alpha + beta) * x -> adj_x = (alpha + beta) * adj_y
                    x_dtype = type_scalar_type(x_grad.dtype)
                    scale = x_dtype(alpha) + x_dtype(beta)
                    if scale == x_dtype(0.0):
                        x_grad.zero_()
                    else:
                        wp.launch(
                            kernel=_array_axpy_kernel,
                            dim=x_grad.shape,
                            device=x_grad.device,
                            inputs=[x_grad, x_grad, x_dtype(0.0), scale],
                        )
                    return

                # adj_x += adj_y * alpha
                if x_grad is not None and y_grad is not None and alpha != dtype(0.0):
                    x_dtype = type_scalar_type(x_grad.dtype)
                    wp.launch(
                        kernel=_array_axpy_kernel,
                        dim=x_grad.shape,
                        device=x_grad.device,
                        inputs=[y_grad, x_grad, x_dtype(alpha), x_dtype(1.0)],
                    )

                # adj_y = adj_y * beta
                if y_grad is not None and beta != dtype(1.0):
                    if beta == dtype(0.0):
                        y_grad.zero_()
                    else:
                        y_dtype = type_scalar_type(y_grad.dtype)
                        wp.launch(
                            kernel=_array_axpy_kernel,
                            dim=y_grad.shape,
                            device=y_grad.device,
                            inputs=[y_grad, y_grad, y_dtype(0.0), y_dtype(beta)],
                        )
            finally:
                runtime.tape = active_tape

        tape.record_func(backward_axpy, arrays=arrays)


@wp.kernel(enable_backward=False)
def _array_axpy_kernel(x: wp.array[Any], y: wp.array[Any], alpha: Any, beta: Any):
    i = wp.tid()
    y[i] = beta * y[i] + alpha * y.dtype(x[i])


# register API functions so they appear in the documentation

wp._src.context.register_api_function(
    generalized_inner,
    module="warp.fem.linalg",
)
wp._src.context.register_api_function(
    generalized_outer,
    module="warp.fem.linalg",
)
wp._src.context.register_api_function(
    householder_make_hessenberg,
    module="warp.fem.linalg",
)
wp._src.context.register_api_function(
    householder_qr_decomposition,
    module="warp.fem.linalg",
)
wp._src.context.register_api_function(
    inverse_qr,
    module="warp.fem.linalg",
)
wp._src.context.register_api_function(
    skew_part,
    module="warp.fem.linalg",
)
wp._src.context.register_api_function(
    solve_triangular,
    module="warp.fem.linalg",
)
wp._src.context.register_api_function(
    spherical_part,
    module="warp.fem.linalg",
)
wp._src.context.register_api_function(
    symmetric_eigenvalues_qr,
    module="warp.fem.linalg",
)
wp._src.context.register_api_function(
    symmetric_part,
    module="warp.fem.linalg",
)
wp._src.context.register_api_function(
    tridiagonal_symmetric_eigenvalues_qr,
    module="warp.fem.linalg",
)
