# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The three minimizers: :class:`GaussNewton`, :class:`LevenbergMarquardt` and
:class:`AugmentedLagrangian` (always with Levenberg-Marquardt inner solves).

Constructing one validates the problem, generates and compiles the device code (cached per
problem structure) and allocates the only memory the user does not own: per-problem solver
state, options and results. A call (:meth:`solve`, or :attr:`minimize` inside a user kernel) only
launches: nothing is allocated, copied or compiled per call.
"""

from __future__ import annotations

import warp as wp

from ._codegen import Generator
from ._layout import Layout, build_layout, configuration_key
from ._native import (
    DEFAULT_OPTIONS,
    OPTIONS_STRUCT,
    Kind,
    NativeConfig,
    Result,
    Start,
    Storage,
    cusolverdx_available,
    register,
    solve_state_bytes,
)
from ._problem import Problem

# Configuration key -> generated namespace (Args, the problem's functions, minimize, solve).
_generated: dict = {}

_SHARED_MEMORY_MARGIN = 1024  # bytes left for Warp's own per-block shared memory


class Options:
    """The options of one minimizer, in device memory. Setting a field uploads it, so CUDA graphs
    captured earlier see the new value on replay. ``al.options.lm`` holds the inner LM options."""

    def __init__(self, device_array: wp.array, host, path: tuple = ()):
        object.__setattr__(self, "_device", device_array)
        object.__setattr__(self, "_host", host)
        object.__setattr__(self, "_path", path)

    def _node(self):
        node = self._host
        for name in self._path:
            node = getattr(node, name)
        return node

    def __getattr__(self, name):
        value = getattr(self._node(), name)
        if isinstance(value, wp._src.codegen.StructInstance):
            return Options(self._device, self._host, (*self._path, name))
        return value

    def __setattr__(self, name, value):
        node = self._node()
        if not hasattr(node, name):
            raise AttributeError(f"Options: no option {name!r}. Fix: see the {type(node).__name__} fields.")
        setattr(node, name, value)
        # Write the nested struct back into its parents, then upload the whole struct.
        for depth in range(len(self._path), 0, -1):
            parent = self._host
            for part in self._path[: depth - 1]:
                parent = getattr(parent, part)
            setattr(parent, self._path[depth - 1], node)
            node = parent
        upload = wp.array([self._host], dtype=self._device.dtype, device=self._device.device)
        wp.copy(self._device, upload)

    def __repr__(self) -> str:
        node = self._node()
        fields = ", ".join(f"{k}={getattr(node, k)!r}" for k in node._cls.vars)
        return f"Options({fields})"


_TILE_DIMS = (4, 8, 16, 32)


def _default_block_dim(layout: Layout) -> int:
    """Lanes for the widest parallel step: the factor instances, or the n² entries of the normal
    equations and the Cholesky updates (about 16 per lane). Rounded to 32, between 32 and 128."""
    s = layout.sizes
    work = max(s.factors + s.constraints, s.tangent * s.tangent // 16)
    return max(32, min(128, (work + 31) // 32 * 32))


def _default_tile_dim(layout: Layout) -> int:
    """Threads per problem for execution="tile": about one per 4 factor instances or per 8 entries
    of the n x n system, as a power of two in [4, 32] (measured: PnP 16, calibration 32, arm IK 8)."""
    s = layout.sizes
    work = max((s.factors + s.constraints) / 4, s.tangent * s.tangent / 8)
    tile = 4
    while tile < 32 and tile < work:
        tile *= 2
    return tile


class _Minimizer:
    """Shared by the three minimizers; see :class:`LevenbergMarquardt` for the members."""

    _kind: Kind

    def __init__(
        self,
        problem: Problem,
        *,
        execution: str = "block",
        block_dim: int | None = None,
        tile_dim: int | None = None,
        jacobian_storage: str = "dense",
        linear_solver: str | None = None,
        **options,
    ):
        if not isinstance(problem, Problem):
            raise TypeError(
                f"{type(self).__name__}.__init__: expected an ls.Problem (got {type(problem).__name__}). "
                "Fix: build the problem with ls.Problem() and add_factor()."
            )
        layout = build_layout(problem, self._kind)
        self.storage = self._check_storage(jacobian_storage)
        """How the normal equations are built (:class:`Storage`)."""
        self.linear_solver = self._check_linear_solver(linear_solver, execution)
        """``"cholesky"`` (built in) or ``"cusolverdx"``."""
        block_dim, tile_dim = self._check_execution(layout, execution, block_dim, tile_dim)
        self.execution = execution
        """``"block"``: one problem per thread block; ``"tile"``: one per tile of :attr:`tile_dim`
        threads, several per block; ``"thread"``: one per thread (tiny problems)."""
        self.problem = problem
        self.num_problems = layout.num_problems
        self.block_dim = block_dim
        """Threads per block: pass it to ``wp.launch_tiled`` when calling :attr:`minimize` (1 for
        ``execution="thread"``: launch one thread per problem with ``wp.launch``)."""
        self.tile_dim = tile_dim
        """Threads per problem: :attr:`block_dim` for ``"block"``, 1 for ``"thread"``."""
        self.problems_per_block = block_dim // tile_dim if execution == "tile" else 1
        """Problems solved by one block (``"tile"``): in a user kernel launched with
        ``wp.launch_tiled(dim=[ceil(N / problems_per_block)], block_dim=block_dim)``, block i,
        lane l solves problem ``i * problems_per_block + l // tile_dim``."""
        self.sizes = layout.sizes
        """The problem's Shape: its blocks and derived sizes (tangent n, residuals m, states,
        instances, constraint residuals)."""
        if execution != "thread":
            self._check_shared_memory(layout)

        namespace = self._generate(layout)
        self.Args = namespace["Args"]
        """The generated struct type: annotate a kernel parameter with it."""
        self.minimize = namespace["minimize"]
        """``minimize(args, index, iteration_budget, start_mode) -> ls.Result``: a collective device
        function for the user's own kernels (launched with ``wp.launch_tiled`` and
        :attr:`block_dim`; every thread of the problem's block or tile calls it). Warp compiles a
        module for one block size: kernels for minimizers with different :attr:`block_dim` belong
        in different modules (e.g. ``@wp.kernel(module="unique")``). With ``execution="tile"``,
        the tiles of a block share its shared memory by one layout, so a module may call tiled
        minimizers with one ``tile_dim`` and scratch size only (an error says so when it is built)."""
        self.source = namespace["__source__"]
        """The generated Warp source (for reading and debugging)."""
        self._solve_kernel = namespace["solve"]

        device = layout.device
        options_struct = OPTIONS_STRUCT[self._kind]
        host = self._default_options(options_struct)
        self._options_array = wp.array([host], dtype=options_struct, device=device)
        self.options = Options(self._options_array, host)
        """Run-time options in device memory (see :class:`Options`)."""
        for name, value in options.items():
            setattr(self.options, name, value)

        self.result = wp.zeros(self.num_problems, dtype=Result, device=device)
        """``wp.array(dtype=ls.Result)``: the outcome of the last call, per problem."""
        self._solve_state = wp.zeros(
            self.num_problems * solve_state_bytes(self._kind, layout.sizes), dtype=wp.uint8, device=device
        )
        self._no_mask = wp.empty(0, dtype=wp.int32, device=device)

        self.args = self.Args()
        """The ``Args`` instance bound to the problem's arrays: pass it to kernels calling
        :attr:`minimize`."""
        for name, array in layout.arrays.items():
            setattr(self.args, name, array)
        self.args.options = self._options_array
        self.args.solve_state = self._solve_state
        self.args.result = self.result
        self.device = device

    def solve(
        self,
        iteration_budget: int | None = None,
        start_mode: Start = Start.AUTO,
        problem_mask: wp.array | None = None,
        stream=None,
    ):
        """Minimizes every problem: one kernel launch, no host synchronization.

        Args:
            iteration_budget: Most iterations in this call (default: until the solve stops);
                resume with ``start_mode=ls.Start.CONTINUE``. ``max_num_iterations`` still caps
                the total across calls.
            start_mode: What to keep from the previous call on each problem (:class:`Start`).
            problem_mask: Optional int32 array ``(N,)``: problems with 0 are skipped and left
                untouched.
            stream: The stream to launch on (default: the device's current stream).
        """
        if problem_mask is None:
            problem_mask = self._no_mask
        elif (
            not isinstance(problem_mask, wp.array)
            or problem_mask.dtype != wp.int32
            or problem_mask.shape != (self.num_problems,)
        ):
            raise TypeError(
                f"{type(self).__name__}.solve: problem_mask must be an int32 array of shape ({self.num_problems},) "
                f"(got {problem_mask!r}). Fix: pass one 0/1 entry per problem."
            )
        budget = 0x7FFFFFFF if iteration_budget is None else int(iteration_budget)
        inputs = [self.args, problem_mask, int(start_mode), budget]
        if self.execution == "thread":
            wp.launch(self._solve_kernel, dim=self.num_problems, inputs=inputs, device=self.device, stream=stream)
        else:
            blocks = (self.num_problems + self.problems_per_block - 1) // self.problems_per_block
            wp.launch_tiled(
                self._solve_kernel,
                dim=[blocks],
                inputs=inputs,
                block_dim=self.block_dim,
                device=self.device,
                stream=stream,
            )

    # -----------------------------------------------------------------------------------------

    def _default_options(self, options_struct):
        host = options_struct()
        defaults = dict(DEFAULT_OPTIONS[self._kind])
        if self._kind == Kind.AUGMENTED_LAGRANGIAN:
            inner = OPTIONS_STRUCT[Kind.LEVENBERG_MARQUARDT]()
            for name, value in DEFAULT_OPTIONS[Kind.LEVENBERG_MARQUARDT].items():
                setattr(inner, name, value)
            host.lm = inner
        for name, value in defaults.items():
            setattr(host, name, value)
        return host

    def _check_storage(self, storage: str) -> Storage:
        choices = {"dense": Storage.DENSE, "accumulate": Storage.ACCUMULATE}
        if storage not in choices:
            raise ValueError(
                f"{type(self).__name__}.__init__: unknown jacobian_storage (got {storage!r}, expected 'dense' or "
                "'accumulate'). Fix: 'accumulate' builds H from each factor's block (no Jacobian stored); 'dense' "
                "keeps the Jacobian and is bitwise reproducible."
            )
        return choices[storage]

    def _check_execution(self, layout: Layout, execution: str, block_dim, tile_dim) -> tuple[int, int]:
        """(threads per block, threads per problem) for the execution."""
        name = type(self).__name__
        if execution not in ("block", "tile", "thread"):
            raise ValueError(
                f"{name}.__init__: unknown execution (got {execution!r}, expected 'block', 'tile' or 'thread'). "
                "Fix: 'block' solves one problem per thread block, 'tile' one per tile of tile_dim threads (several "
                "per block, for small problems), 'thread' one per thread (tiny problems)."
            )
        if execution == "thread":
            if block_dim not in (None, 1) or tile_dim not in (None, 1):
                raise ValueError(
                    f"{name}.__init__: block_dim and tile_dim do not apply to execution='thread' (got "
                    f"block_dim={block_dim}, tile_dim={tile_dim}). Fix: leave them out."
                )
            return 1, 1
        if execution == "block":
            if tile_dim is not None:
                raise ValueError(
                    f"{name}.__init__: tile_dim applies to execution='tile' only (got tile_dim={tile_dim}). "
                    "Fix: leave it out, or use execution='tile'."
                )
            block_dim = _default_block_dim(layout) if block_dim is None else block_dim
            tile_dim = block_dim
        else:
            tile_dim = _default_tile_dim(layout) if tile_dim is None else tile_dim
            if tile_dim not in _TILE_DIMS:
                raise ValueError(
                    f"{name}.__init__: tile_dim must be one of {_TILE_DIMS} (got {tile_dim}). Fix: pass e.g. tile_dim=16."
                )
            # One warp per block: shared memory, not the block size, limits the problems per SM,
            # and small blocks fill the SMs most evenly (measured on PnP, calibration and IK).
            block_dim = 32 if block_dim is None else block_dim
            if block_dim % tile_dim != 0:
                raise ValueError(
                    f"{name}.__init__: block_dim must be a multiple of tile_dim (got {block_dim} and {tile_dim}). "
                    "Fix: pass e.g. block_dim=128."
                )
        if block_dim % 32 != 0 or not 32 <= block_dim <= 1024:
            raise ValueError(
                f"{name}.__init__: block_dim must be a multiple of 32 in [32, 1024] (got {block_dim}). "
                "Fix: pass e.g. block_dim=64."
            )
        return block_dim, tile_dim

    def _check_linear_solver(self, solver: str | None, execution: str) -> str:
        if solver is None:
            # Measured: cuSolverDx is 1.3x (n = 6) to 2.7x (n = 72) faster than the built-in
            # Cholesky on whole blocks; tiles and threads have only the built-in one.
            solver = "cusolverdx" if execution == "block" else "cholesky"
            if solver == "cusolverdx" and not cusolverdx_available():
                raise ValueError(
                    f"{type(self).__name__}.__init__: execution='block' solves with cuSolverDx by default, but this "
                    "Warp build has no MathDx. Fix: pass linear_solver='cholesky' (built in, slower), or use a Warp "
                    "build with libmathdx."
                )
        if solver not in ("cholesky", "cusolverdx"):
            raise ValueError(
                f"{type(self).__name__}.__init__: unknown linear_solver (got {solver!r}, expected 'cholesky' or "
                "'cusolverdx'). Fix: pass one of them."
            )
        if solver == "cusolverdx" and execution != "block":
            raise ValueError(
                f"{type(self).__name__}.__init__: cuSolverDx works on whole thread blocks (got "
                f"execution={execution!r}). Fix: use execution='block', or linear_solver='cholesky'."
            )
        if solver == "cusolverdx" and not cusolverdx_available():
            raise ValueError(
                f"{type(self).__name__}.__init__: this Warp build has no MathDx (cuSolverDx). "
                "Fix: use linear_solver='cholesky', or a Warp build with libmathdx."
            )
        return solver

    def _config(self, layout: Layout, functions: tuple = ()) -> NativeConfig:
        return NativeConfig(
            self._kind, layout.sizes, self.storage, self.block_dim, self.tile_dim, self.linear_solver, functions
        )

    def _check_shared_memory(self, layout: Layout) -> None:
        config = self._config(layout)
        needed = config.shared_bytes()
        available = layout.device.max_shared_memory_per_block - _SHARED_MEMORY_MARGIN
        if needed > available:
            s = layout.sizes
            per_block = f" ({config.problems_per_block} problems per block)" if config.problems_per_block > 1 else ""
            raise ValueError(
                f"{type(self).__name__}.__init__: scratch exceeds shared memory (got {needed:,} B{per_block} for "
                f"n={s.tangent}, m={s.residuals + s.constraint_residuals}, expected ≤ {available:,} B on "
                f"{layout.device}). Fix: jacobian_storage='accumulate', fewer unknowns or residuals per problem, "
                "a smaller block_dim, or (execution='tile') fewer problems per block."
            )

    def _generate(self, layout: Layout) -> dict:
        key = (
            *configuration_key(layout, self._kind, self.block_dim),
            self.tile_dim,
            int(self.storage),
            self.linear_solver,
        )
        namespace = _generated.get(key)
        if namespace is None:
            namespace = Generator(layout, self._kind, key, self.tile_dim, self.problems_per_block).generate()
            names = ("load", "store", "plus", "bound", "linearize_terms", "constrain_terms")
            register(namespace["Args"], self._config(layout, tuple(namespace[f] for f in names)))
            _generated[key] = namespace
        return namespace


class GaussNewton(_Minimizer):
    """Gauss-Newton: ``(H + εI) δ = -g``; a step is taken iff the cost decreases.

    Options: ``max_num_iterations``, ``state_tolerance``, ``cost_tolerance``, ``regularization``.
    """

    _kind = Kind.GAUSS_NEWTON


class LevenbergMarquardt(_Minimizer):
    """Levenberg-Marquardt: ``(H + λD) δ = -g``, with ``D = max(diag H, min_diagonal)``.

    Args:
        problem: The :class:`Problem` (no constraints).
        execution: ``"block"`` (one problem per thread block, the default), ``"tile"`` (one per tile
            of ``tile_dim`` threads, ``block_dim // tile_dim`` per block: small problems) or
            ``"thread"`` (one per thread: tiny problems).
        block_dim: Threads per block (default: from the problem's size for ``"block"``; for
            ``"tile"``, see ``tile_dim``).
        tile_dim: Threads per problem for ``"tile"``: 4, 8, 16 or 32 (default: from the problem's
            size). The default ``block_dim`` for tiles is 32 (one warp).
        jacobian_storage: ``"dense"`` (default) or ``"accumulate"`` (:class:`Storage`).
        linear_solver: ``"cusolverdx"`` (the default for ``"block"``; whole blocks only) or
            ``"cholesky"`` (built in; the default and only choice for ``"tile"`` and ``"thread"``).
        **options: Initial option values (see :class:`Options`), e.g. ``max_num_iterations=20``.

    Members: :meth:`solve`, :attr:`minimize`, :attr:`Args`, :attr:`args`, :attr:`options`,
    :attr:`result`, :attr:`block_dim`, :attr:`tile_dim`, :attr:`problems_per_block`.
    """

    _kind = Kind.LEVENBERG_MARQUARDT


class AugmentedLagrangian(_Minimizer):
    """Augmented Lagrangian for equality and inequality constraints, with Levenberg-Marquardt
    inner solves. ``options.lm`` holds the inner options; the outer options are
    ``max_outer_iterations``, ``constraint_tolerance``, ``initial_penalty``, ``penalty_growth``,
    ``max_penalty`` and ``violation_decrease``. The iteration budget counts inner steps."""

    _kind = Kind.AUGMENTED_LAGRANGIAN
