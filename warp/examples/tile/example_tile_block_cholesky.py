# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Tile Block Cholesky
#
# Shows how to write a kernel computing a blocked Cholesky factorization
# of a symmetric positive definite matrix using Warp Tile APIs.
# Several equation systems can be solved at once by assigning one
# thread block to each system.
#
###########################################################################

import sys
from collections.abc import Sequence
from functools import cache

import numpy as np

import warp as wp

wp.set_module_options({"enable_backward": False})


@cache
def create_blocked_cholesky_func(block_size: int):
    @wp.func
    def blocked_cholesky_func(
        A: wp.array2d[float],
        L: wp.array2d[float],
        active_matrix_size: int,
        tid_block: int,
    ):
        """Compute the Cholesky factorization of a symmetric positive definite matrix ``A`` in blocks.

        It returns a lower-triangular matrix ``L`` such that ``A = L L^T``.

        ``A`` is assumed to support block reading.
        ``tid_block`` is the index of the calling thread within its thread block.
        """
        num_threads_per_block = wp.block_dim()

        # Round up active_matrix_size to next multiple of block_size
        n = ((active_matrix_size + block_size - 1) // block_size) * block_size

        # Process the matrix in blocks along its leading dimension.
        for k in range(0, n, block_size):
            end = k + block_size

            # Load current diagonal block A[k:end, k:end]
            # and update with contributions from previously computed blocks.
            A_kk_tile = wp.tile_load(A, shape=(block_size, block_size), offset=(k, k), storage="shared")
            # The following if pads the matrix if it is not divisible by block_size
            if k + block_size > active_matrix_size:
                num_tile_elements = block_size * block_size
                num_iterations = (num_tile_elements + num_threads_per_block - 1) // num_threads_per_block

                for i in range(num_iterations):
                    linear_index = tid_block + i * num_threads_per_block
                    linear_index = linear_index % num_tile_elements
                    row = linear_index // block_size
                    col = linear_index % block_size
                    value = A_kk_tile[row, col]
                    if k + row >= active_matrix_size or k + col >= active_matrix_size:
                        value = wp.where(row == col, float(1), float(0))
                    A_kk_tile[row, col] = value

            if k > 0:
                for j in range(0, k, block_size):
                    L_block = wp.tile_load(L, shape=(block_size, block_size), offset=(k, j))
                    L_block_T = wp.tile_transpose(L_block)
                    wp.tile_matmul(L_block, L_block_T, A_kk_tile, alpha=-1.0)

            # Compute the Cholesky factorization for the block
            L_kk_tile = wp.tile_cholesky(A_kk_tile)
            wp.tile_store(L, L_kk_tile, offset=(k, k))

            # Process the blocks below the current block
            for i in range(end, n, block_size):
                A_ik_tile = wp.tile_load(A, shape=(block_size, block_size), offset=(i, k), storage="shared")
                # The following if pads the matrix if it is not divisible by block_size
                if i + block_size > active_matrix_size or k + block_size > active_matrix_size:
                    num_tile_elements = block_size * block_size
                    num_iterations = (num_tile_elements + num_threads_per_block - 1) // num_threads_per_block

                    for ii in range(num_iterations):
                        linear_index = tid_block + ii * num_threads_per_block
                        linear_index = linear_index % num_tile_elements
                        row = linear_index // block_size
                        col = linear_index % block_size
                        value = A_ik_tile[row, col]
                        if i + row >= active_matrix_size or k + col >= active_matrix_size:
                            value = wp.where(i + row == k + col, float(1), float(0))
                        A_ik_tile[row, col] = value

                if k > 0:
                    for j in range(0, k, block_size):
                        L_tile = wp.tile_load(L, shape=(block_size, block_size), offset=(i, j))
                        L_2_tile = wp.tile_load(L, shape=(block_size, block_size), offset=(k, j))
                        L_T_tile = wp.tile_transpose(L_2_tile)
                        wp.tile_matmul(L_tile, L_T_tile, A_ik_tile, alpha=-1.0)

                t = wp.tile_transpose(A_ik_tile)
                wp.tile_lower_solve_inplace(L_kk_tile, t)
                sol_tile = wp.tile_transpose(t)

                wp.tile_store(L, sol_tile, offset=(i, k))

    return blocked_cholesky_func


@cache
def create_blocked_cholesky_kernel(block_size: int):
    blocked_cholesky_func = create_blocked_cholesky_func(block_size)

    @wp.kernel
    def blocked_cholesky_kernel(
        A: wp.array2d[float],
        L: wp.array2d[float],
        active_matrix_size_arr: wp.array[int],
    ):
        """Compute the Cholesky factorization ``A = L L^T`` of a single matrix."""
        _tid, tid_block = wp.tid()

        blocked_cholesky_func(A, L, active_matrix_size_arr[0], tid_block)

    return blocked_cholesky_kernel


@cache
def create_batched_blocked_cholesky_kernel(block_size: int):
    blocked_cholesky_func = create_blocked_cholesky_func(block_size)

    @wp.kernel
    def batched_blocked_cholesky_kernel(
        A: wp.array3d[float],
        L: wp.array3d[float],
        active_matrix_size_arr: wp.array[int],
    ):
        """Compute the Cholesky factorizations ``A[i] = L[i] L[i]^T`` of a batch of matrices.

        Each thread block factorizes one matrix.
        """
        batch_index, tid_block = wp.tid()

        blocked_cholesky_func(A[batch_index], L[batch_index], active_matrix_size_arr[batch_index], tid_block)

    return batched_blocked_cholesky_kernel


@cache
def create_blocked_cholesky_solve_func(block_size: int):
    @wp.func
    def blocked_cholesky_solve_func(
        L: wp.array2d[float],
        b: wp.array2d[float],
        x: wp.array2d[float],
        y: wp.array2d[float],
        active_matrix_size: int,
    ):
        """Solve ``A x = b`` given the Cholesky factor ``L (A = L L^T)`` using blocked forward and backward substitution.

        ``b`` must be a 2-D column vector.
        """

        # Round up active_matrix_size to next multiple of block_size
        n = ((active_matrix_size + block_size - 1) // block_size) * block_size

        # Forward substitution: solve L y = b
        for i in range(0, n, block_size):
            i_end = i + block_size
            rhs_tile = wp.tile_load(b, shape=(block_size, 1), offset=(i, 0))
            if i > 0:
                for j in range(0, i, block_size):
                    L_block = wp.tile_load(L, shape=(block_size, block_size), offset=(i, j))
                    y_block = wp.tile_load(y, shape=(block_size, 1), offset=(j, 0))
                    wp.tile_matmul(L_block, y_block, rhs_tile, alpha=-1.0)
            L_tile = wp.tile_load(L, shape=(block_size, block_size), offset=(i, i))
            wp.tile_lower_solve_inplace(L_tile, rhs_tile)
            wp.tile_store(y, rhs_tile, offset=(i, 0))

        # Backward substitution: solve L^T x = y
        for i in range(n - block_size, -1, -block_size):
            i_start = i
            i_end = i_start + block_size
            rhs_tile = wp.tile_load(y, shape=(block_size, 1), offset=(i_start, 0))
            if i_end < n:
                for j in range(i_end, n, block_size):
                    L_tile = wp.tile_load(L, shape=(block_size, block_size), offset=(j, i_start))
                    L_T_tile = wp.tile_transpose(L_tile)
                    x_tile = wp.tile_load(x, shape=(block_size, 1), offset=(j, 0))
                    wp.tile_matmul(L_T_tile, x_tile, rhs_tile, alpha=-1.0)
            L_tile = wp.tile_load(L, shape=(block_size, block_size), offset=(i_start, i_start))
            wp.tile_upper_solve_inplace(wp.tile_transpose(L_tile), rhs_tile)
            wp.tile_store(x, rhs_tile, offset=(i_start, 0))

    return blocked_cholesky_solve_func


@cache
def create_blocked_cholesky_solve_kernel(block_size: int):
    blocked_cholesky_solve_func = create_blocked_cholesky_solve_func(block_size)

    @wp.kernel
    def blocked_cholesky_solve_kernel(
        L: wp.array2d[float],
        b: wp.array2d[float],
        x: wp.array2d[float],
        y: wp.array2d[float],
        active_matrix_size_arr: wp.array[int],
    ):
        """Solve ``A x = b`` for a single right-hand side given the Cholesky factor ``L``."""
        blocked_cholesky_solve_func(L, b, x, y, active_matrix_size_arr[0])

    return blocked_cholesky_solve_kernel


@cache
def create_batched_blocked_cholesky_solve_kernel(block_size: int):
    blocked_cholesky_solve_func = create_blocked_cholesky_solve_func(block_size)

    @wp.kernel
    def batched_blocked_cholesky_solve_kernel(
        L: wp.array3d[float],
        b: wp.array3d[float],
        x: wp.array3d[float],
        y: wp.array3d[float],
        active_matrix_size_arr: wp.array[int],
    ):
        """Solve ``A[i] x[i] = b[i]`` for a batch of systems given the Cholesky factors ``L[i]``.

        Each thread block solves one system.
        """
        batch_index, _tid_block = wp.tid()

        blocked_cholesky_solve_func(
            L[batch_index], b[batch_index], x[batch_index], y[batch_index], active_matrix_size_arr[batch_index]
        )

    return batched_blocked_cholesky_solve_kernel


class BlockCholeskySolver:
    """A class for solving linear systems using the Cholesky factorization.

    Args:
        max_num_equations: Largest number of equations of a system.
        block_size: Size of the square blocks in which the matrices are processed.
        device: Device on which the workspace is allocated and the kernels are launched.
        batch_size: Number of independent equation systems that are factorized and solved
            at once, one per thread block. If ``None``, a single system is solved and all
            arrays are passed without a batch dimension. Otherwise, all arrays have a
            leading dimension of this size.
    """

    def __init__(self, max_num_equations: int, block_size=16, device="cuda", batch_size: int | None = None):
        if batch_size is not None and batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        # Round up max_num_equations to next multiple of block_size
        max_num_equations = ((max_num_equations + block_size - 1) // block_size) * block_size

        self.max_num_equations = max_num_equations
        self.device = device
        self.batch_size = batch_size

        self.num_threads_per_block_factorize = 128
        self.num_threads_per_block_solve = 64
        self.active_matrix_size_int = -1

        self.block_size = block_size
        if batch_size is None:
            self.num_systems = 1
            batch_shape = ()
            self.cholesky_kernel = create_blocked_cholesky_kernel(block_size)
            self.solve_kernel = create_blocked_cholesky_solve_kernel(block_size)
        else:
            self.num_systems = batch_size
            batch_shape = (batch_size,)
            self.cholesky_kernel = create_batched_blocked_cholesky_kernel(block_size)
            self.solve_kernel = create_batched_blocked_cholesky_solve_kernel(block_size)

        # Allocate workspace arrays for factorization and solve
        self.L = wp.zeros(
            shape=(*batch_shape, self.max_num_equations, self.max_num_equations), dtype=float, device=self.device
        )
        # temp memory
        self.y = wp.zeros(shape=(*batch_shape, self.max_num_equations, 1), dtype=float, device=self.device)
        self.active_matrix_size = wp.zeros(
            shape=(self.num_systems,), dtype=int, device=self.device
        )  # array to hold the active matrix size of each system
        self.active_matrix_size_external = None

    def _check_batch_shape(self, arr: wp.array, name: str):
        """Verify that ``arr`` has the batch dimension expected by the kernels."""
        if self.batch_size is None:
            if arr.ndim != 2:
                raise ValueError(f"Matrix {name} must be 2-D, got shape {arr.shape}")
        elif arr.ndim != 3 or arr.shape[0] != self.batch_size:
            raise ValueError(
                f"Matrix {name} must be 3-D with a leading dimension of {self.batch_size}, got shape {arr.shape}"
            )

    def factorize(self, A: wp.array2d[float] | wp.array3d[float], num_active_equations: int | Sequence[int]):
        """Compute the Cholesky factorization of a symmetric positive definite matrix ``A`` in blocks.

        It returns a lower-triangular matrix ``L`` such that ``A = L L^T``.

        Args:
            A: Matrix with shape ``(n, n)``, or matrices with shape ``(batch_size, n, n)`` when batching.
            num_active_equations: Number of equations of the system. When batching, either a single
                value used for all systems or one value per system.
        """

        if np.ndim(num_active_equations) == 0:
            active_sizes = [int(num_active_equations)] * self.num_systems
        else:
            active_sizes = [int(size) for size in num_active_equations]
            if len(active_sizes) != self.num_systems:
                raise ValueError(
                    f"num_active_equations must have one entry per system ({self.num_systems}), got {len(active_sizes)}"
                )

        if min(active_sizes) < 0:
            raise ValueError(f"num_active_equations must be non-negative, got {num_active_equations}")
        if max(active_sizes) > self.max_num_equations:
            raise ValueError(
                f"num_active_equations must not exceed {self.max_num_equations}, got {num_active_equations}"
            )

        # The largest system determines the required array sizes
        padded_n = ((max(active_sizes) + self.block_size - 1) // self.block_size) * self.block_size

        # Verify input dimensions before the active sizes are changed
        self._check_batch_shape(A, "A")
        if A.shape[-2] != A.shape[-1]:
            raise ValueError(f"Matrix A must be square, got shape {A.shape}")
        if A.shape[-1] < padded_n:
            raise ValueError(
                f"Matrix A must be at least ({padded_n}, {padded_n}) to accommodate padding, got shape {A.shape}"
            )

        self.active_matrix_size.zero_()
        wp.copy(self.active_matrix_size, wp.array(active_sizes, dtype=int, device=self.device))

        self.factorize_dynamic(A, self.active_matrix_size)

        self.active_matrix_size_external = None
        self.active_matrix_size_int = max(active_sizes)

    def factorize_dynamic(self, A: wp.array2d[float] | wp.array3d[float], num_active_equations: wp.array[int]):
        """Compute the Cholesky factorization of a symmetric positive definite matrix ``A`` in blocks.

        It returns a lower-triangular matrix ``L`` such that ``A = L L^T``.

        Args:
            A: Matrix with shape ``(n, n)``, or matrices with shape ``(batch_size, n, n)`` when batching.
            num_active_equations: Number of equations of each system, one entry per system.
        """

        self._check_batch_shape(A, "A")
        if num_active_equations.shape[0] < self.num_systems:
            raise ValueError(
                f"num_active_equations must have at least one entry per system ({self.num_systems}), "
                f"got shape {num_active_equations.shape}"
            )

        self.active_matrix_size_external = num_active_equations
        self.active_matrix_size_int = -1

        # One thread block per equation system
        wp.launch_tiled(
            self.cholesky_kernel,
            dim=self.num_systems,
            inputs=[A, self.L, num_active_equations],
            block_dim=self.num_threads_per_block_factorize,
            device=self.device,
        )

    def solve(self, rhs: wp.array2d[float] | wp.array3d[float], result: wp.array2d[float] | wp.array3d[float]):
        """Solve ``A x = b`` given the Cholesky factor ``L (A = L L^T)`` using blocked forward and backward substitution.

        ``b`` must be a column vector, or a batch of column vectors when batching.

        Args:
            rhs: Right-hand side ``b`` with shape ``(n, 1)``, or ``(batch_size, n, 1)`` when batching.
            result: Solution ``x`` with the same shape as ``rhs``.
        """

        self._check_batch_shape(rhs, "b")
        self._check_batch_shape(result, "result")

        # Do safety checks but they can only be done if the matrix size is known on the host
        if self.active_matrix_size_int > 0:
            n = self.active_matrix_size_int
            padded_n = ((n + self.block_size - 1) // self.block_size) * self.block_size

            # Verify input dimensions
            if rhs.shape[-1] != 1:
                raise ValueError(f"Matrix b must be a column vector with one column, got shape {rhs.shape}")
            if rhs.shape[-2] < padded_n:
                raise ValueError(
                    f"Matrix b must be at least ({padded_n}, 1) to accommodate padding, got shape {rhs.shape}"
                )

            if result.shape[-1] != 1:
                raise ValueError(f"Matrix result must be a column vector with one column, got shape {result.shape}")
            if result.shape[-2] < padded_n:
                raise ValueError(
                    f"Matrix result must be at least ({padded_n}, 1) to accommodate padding, got shape {result.shape}"
                )

        if self.active_matrix_size_external is not None:
            matrix_size = self.active_matrix_size_external
        else:
            matrix_size = self.active_matrix_size

        # Then solve the system using blocked_cholesky_solve kernel
        wp.launch_tiled(
            self.solve_kernel,
            dim=self.num_systems,
            inputs=[self.L, rhs, result, self.y, matrix_size],
            block_dim=self.num_threads_per_block_solve,
            device=self.device,
        )


class CholeskySolverNumPy:
    """A class for solving linear systems using the Cholesky factorization."""

    def __init__(self, max_num_equations: int):
        self.max_num_equations = max_num_equations
        self.num_active_equations = 0

        # Allocate workspace arrays for factorization and solve
        self.L = np.zeros((self.max_num_equations, self.max_num_equations))
        self.y = np.zeros((self.max_num_equations, 1))  # temp memory

    def factorize(self, A: np.ndarray, num_active_equations: int):
        """Compute the Cholesky factorization of a symmetric positive definite matrix ``A``.

        It returns a lower-triangular matrix ``L`` such that ``A = L L^T``.
        """
        if num_active_equations < 0:
            raise ValueError(f"num_active_equations must be non-negative, got {num_active_equations}")
        if num_active_equations > self.max_num_equations:
            raise ValueError(
                f"num_active_equations must not exceed {self.max_num_equations}, got {num_active_equations}"
            )

        self.num_active_equations = num_active_equations

        # Verify input dimensions
        if A.shape[0] != A.shape[1]:
            raise ValueError(f"Matrix A must be square, got shape {A.shape}")
        if A.shape[0] < num_active_equations:
            raise ValueError(
                f"Matrix A must be at least ({num_active_equations}, {num_active_equations}), got shape {A.shape}"
            )

        # Compute Cholesky factorization
        self.L[:num_active_equations, :num_active_equations] = np.linalg.cholesky(
            A[:num_active_equations, :num_active_equations]
        )

    def solve(self, rhs: np.ndarray, result: np.ndarray):
        """Solve ``A x = b`` given the Cholesky factor ``L (A = L L^T)`` using forward and backward substitution.

        ``b`` must be a 2-D column vector.
        """
        if self.num_active_equations > self.max_num_equations:
            raise ValueError(
                f"num_active_equations must not exceed {self.max_num_equations}, got {self.num_active_equations}"
            )

        n = self.num_active_equations

        # Verify input dimensions
        if rhs.ndim != 2 or rhs.shape[1] != 1:
            raise ValueError(f"Matrix b must be a column vector with one column, got shape {rhs.shape}")
        if rhs.shape[0] < n:
            raise ValueError(f"Matrix b must be at least ({n}, 1), got shape {rhs.shape}")

        if result.ndim != 2 or result.shape[1] != 1:
            raise ValueError(f"Matrix result must be a column vector with one column, got shape {result.shape}")
        if result.shape[0] < n:
            raise ValueError(f"Matrix result must be at least ({n}, 1), got shape {result.shape}")

        # Forward substitution: L y = b
        self.y[:n] = np.linalg.solve(self.L[:n, :n], rhs[:n])

        # Backward substitution: L^T x = y
        result[:n] = np.linalg.solve(self.L[:n, :n].T, self.y[:n])


def test_cholesky_solver(n, warp_solver: BlockCholeskySolver, headless: bool = False, device: str = "cuda"):
    # Create a symmetric positive definite matrix
    rng = np.random.default_rng(0)
    A_full = rng.standard_normal((n, n))
    A_full = A_full @ A_full.T + n * np.eye(n)  # ensure SPD
    block_size = warp_solver.block_size

    # Pad matrix to make it divisible by block_size
    padded_n = ((n + block_size - 1) // block_size) * block_size
    padding = padded_n - n

    if padding > 0:
        # Pad the original matrix with random values while maintaining SPD
        A_padded = rng.standard_normal((padded_n, padded_n))
        A_padded[:n, :n] = A_full
        padding_block = rng.standard_normal((padding, padding))
        padding_block = padding_block @ padding_block.T + padding * np.eye(padding)
        A_padded[n:, n:] = padding_block
        A_padded[n:, :n] = rng.standard_normal((padding, n))
        A_padded[:n, n:] = A_padded[n:, :n].T  # Maintain symmetry
    else:
        A_padded = A_full

    # Create random RHS vector and pad
    b = rng.standard_normal(n)
    b_padded = rng.standard_normal(padded_n)
    b_padded[:n] = b

    # NumPy reference solution
    x = np.linalg.solve(A_full, b)
    L_full = np.linalg.cholesky(A_full)

    # Verify NumPy solution
    err = np.linalg.norm(A_full - L_full @ L_full.T)
    res_norm = np.linalg.norm(b - A_full @ x)

    if not headless:
        print("\nSolving with NumPy:")
        print(f"Cholesky factorization error: {err:.3e}")
        print(f"Solution residual norm: {res_norm:.3e}")

    # Initialize Warp arrays
    A_wp = wp.array(A_padded, dtype=float, device=device)
    b_wp = wp.array(b_padded, dtype=float, device=device).reshape((padded_n, 1))
    x_wp = wp.zeros_like(b_wp)

    # Create and use the Cholesky solver
    warp_solver.factorize(A_wp, n)
    warp_solver.solve(b_wp, x_wp)
    wp.synchronize()

    # Get result back to CPU and verify
    x_warp = x_wp.numpy()[:n].squeeze()
    L_warp = warp_solver.L.numpy()

    # Verify Warp solution
    err_warp = np.linalg.norm(A_full - L_warp[:n, :n] @ L_warp[:n, :n].T)
    res_norm_warp = np.linalg.norm(b - A_full @ x_warp)
    diff_norm = np.linalg.norm(x - x_warp)

    if not headless:
        print("\nSolving with Warp kernels:")
        print(f"Warp Cholesky factorization error: {err_warp:.3e}")
        print(f"Warp solution residual norm: {res_norm_warp:.3e}")
        print(f"Difference between CPU and GPU solutions: {diff_norm:.3e}")


def test_batched_cholesky_solver(
    sizes: Sequence[int], block_size: int = 16, headless: bool = False, device: str = "cuda"
):
    """Factorize and solve one equation system per entry of ``sizes`` at once."""
    rng = np.random.default_rng(0)
    batch_size = len(sizes)
    padded_n = ((max(sizes) + block_size - 1) // block_size) * block_size

    # All systems are stored in arrays of the same shape.
    # A system only occupies the leading part of its slice, the rest is ignored by the solver.
    A_batch = np.zeros((batch_size, padded_n, padded_n))
    b_batch = np.zeros((batch_size, padded_n, 1))
    for i, n in enumerate(sizes):
        A_full = rng.standard_normal((n, n))
        A_batch[i, :n, :n] = A_full @ A_full.T + n * np.eye(n)  # ensure SPD
        b_batch[i, :n, 0] = rng.standard_normal(n)

    # Initialize Warp arrays
    A_wp = wp.array(A_batch, dtype=float, device=device)
    b_wp = wp.array(b_batch, dtype=float, device=device)
    x_wp = wp.zeros_like(b_wp)

    # Create and use the batched Cholesky solver, one launch factorizes or solves all systems
    warp_solver = BlockCholeskySolver(max(sizes), block_size=block_size, device=device, batch_size=batch_size)
    warp_solver.factorize(A_wp, sizes)
    warp_solver.solve(b_wp, x_wp)
    wp.synchronize()

    # Get result back to CPU and verify
    x_warp = x_wp.numpy()
    L_warp = warp_solver.L.numpy()

    for i, n in enumerate(sizes):
        A_full = A_batch[i, :n, :n]
        b = b_batch[i, :n, 0]
        x = np.linalg.solve(A_full, b)

        err_warp = np.linalg.norm(A_full - L_warp[i, :n, :n] @ L_warp[i, :n, :n].T)
        res_norm_warp = np.linalg.norm(b - A_full @ x_warp[i, :n, 0])
        diff_norm = np.linalg.norm(x - x_warp[i, :n, 0])

        if not headless:
            print(f"\nSystem {i} of the batch with size n = {n}:")
            print(f"Warp Cholesky factorization error: {err_warp:.3e}")
            print(f"Warp solution residual norm: {res_norm_warp:.3e}")
            print(f"Difference between CPU and GPU solutions: {diff_norm:.3e}")


@wp.kernel
def assign_int_kernel(arr: wp.array[int], value: int):
    """Assign an integer value into the first element of an array."""
    arr[0] = value


def test_cholesky_solver_graph_capture(device):
    max_equations = 1000

    # Create random SPD matrix A and random RHS b
    rng = np.random.default_rng(42)
    A_np = rng.standard_normal((max_equations, max_equations))
    A_np = A_np @ A_np.T + np.eye(max_equations) * max_equations  # Make SPD
    b_np = rng.standard_normal((max_equations, 1))

    with wp.ScopedDevice(device):
        warp_solver = BlockCholeskySolver(max_equations, block_size=32)

        # Create Warp arrays
        # Round up dimensions to next multiple of block size
        block_size = warp_solver.block_size
        padded_n = ((max_equations + block_size - 1) // block_size) * block_size

        # Create padded arrays initialized with zeros
        A_padded = np.zeros((padded_n, padded_n), dtype=np.float32)
        b_padded = np.zeros((padded_n, 1), dtype=np.float32)

        # Copy original data into padded arrays
        A_padded[:max_equations, :max_equations] = A_np
        b_padded[:max_equations, :] = b_np

        # Create Warp arrays from padded numpy arrays
        A_wp = wp.array(A_padded, dtype=float, ndim=2)
        b_wp = wp.array(b_padded, dtype=float, ndim=2)

        # Create result array
        x_wp = wp.zeros_like(b_wp)
        # Create array for equation system size
        n_wp = wp.array([1], dtype=int)

        # Create a stream for graph capture
        stream = wp.Stream(device)

        with wp.ScopedStream(stream):
            # Begin graph capture
            wp.capture_begin()
            try:
                # Loop through different system sizes
                for n in range(1, max_equations + 1):
                    # Update system size
                    wp.launch(assign_int_kernel, dim=1, inputs=[n_wp, n])

                    # Factorize A
                    warp_solver.factorize_dynamic(A_wp, n_wp)

                    # Solve system
                    warp_solver.solve(b_wp, x_wp)

            finally:
                # End graph capture
                graph = wp.capture_end()

            # Run the captured graph
            with wp.ScopedTimer("Launch graph", cuda_filter=wp.TIMING_GRAPH):
                wp.capture_launch(graph, stream=stream)

            wp.synchronize()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--device", type=str, default=None, help="Override the default Warp device.")
    parser.add_argument("--graph-capture", action="store_true", help="Test graph capture.")
    parser.add_argument("-N", type=int, default=8, help="Number of matrices to test.")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run in headless mode, suppressing output.",
    )

    args = parser.parse_known_args()[0]

    device = wp.get_device(args.device)

    if args.graph_capture and device.is_cuda:
        test_cholesky_solver_graph_capture(args.device)
        print("Graph capture complete")
        sys.exit(0)

    with wp.ScopedDevice(args.device):
        # Test equation sys sizes
        sizes = [32, 70, 128, 192, 257, 320, 401, 1000]
        N = min(len(sizes), args.N)
        sizes = sizes[:N]

        # Initialize solver once with max size
        warp_solver = BlockCholeskySolver(max(sizes), block_size=16, device=args.device)

        for n in sizes:
            if not args.headless:
                print(f"\nTesting system size n = {n}")

            test_cholesky_solver(n, warp_solver, args.headless, args.device)

        # Solve systems of all sizes again, this time at once
        if not args.headless:
            print(f"\nTesting a batch of {len(sizes)} systems with sizes n = {sizes}")

        test_batched_cholesky_solver(sizes, 16, args.headless, args.device)
