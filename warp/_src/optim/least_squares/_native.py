# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The bridge to the cuNLSDx minimizers (warp/native/cunlsdx_warp.h).

This module owns everything whose layout must match C++:

* the options structs and :class:`Result`, Warp mirrors of the cuNLSDx structs (same field order
  and types, so the native side reads them in place);
* the byte sizes of each minimizer's per-problem ``SolveState`` and per-call scratch;
* the internal builtin ``cunlsdx_minimize``, which hands the generated problem (Warp functions
  for the states, the bounds and the terms) to the native minimizer.

Sizes computed here are checked against C++ with ``static_assert`` when a kernel compiles.
"""

from __future__ import annotations

import ctypes
import enum
import typing
import weakref
from dataclasses import dataclass

import warp as wp
from warp._src import build as wp_build
from warp._src import builtins as wp_builtins  # the cuSolverDx enum tables
from warp._src import context
from warp._src.codegen import Var

_FLOAT = 4  # bytes of every field: the C++ structs hold only int32 and float32


class Kind(enum.IntEnum):
    """Which cuNLSDx minimizer runs (cunlsdx_glue::Kind)."""

    GAUSS_NEWTON = 0
    LEVENBERG_MARQUARDT = 1
    AUGMENTED_LAGRANGIAN = 2


class Start(enum.IntEnum):
    """What a call keeps from the previous call on the same problem (cunlsdx::Start)."""

    AUTO = 0
    """``FRESH`` for a problem never solved, else ``WARM``. The usual choice."""
    FRESH = 1
    """Reset the solver state from the options."""
    WARM = 2
    """Keep the damping (and AL multipliers, penalties); restart the counters."""
    CONTINUE = 3
    """Keep everything: resume a solve that an iteration budget cut short."""


class Termination(enum.IntEnum):
    """Why a problem stopped (cunlsdx::Termination; the values of cuNLS's TerminationReason)."""

    NOT_DETERMINED = 0
    NO_FREE_STATES = 1
    COST_TOLERANCE = 2
    STATE_TOLERANCE = 3
    RELATIVE_REDUCTION_TOLERANCE = 4
    NO_COST_DECREASE = 5
    MAX_ITERATIONS = 6
    MAX_REJECTED_STEPS = 7
    INFEASIBLE = 8
    NON_FINITE_STEP = 9
    NON_FINITE_COST = 10


@wp.struct
class Result:
    """The outcome of one call for one problem (mirrors cunlsdx::Result)."""

    termination: wp.int32
    """A :class:`Termination` code; ``NOT_DETERMINED`` while the solve continues."""
    iterations: wp.int32
    """Steps since the solve started (all calls)."""
    outer_iterations: wp.int32
    """Augmented Lagrangian: multiplier updates so far; else 0."""
    initial_cost: wp.float32
    """Cost at the start of the call."""
    final_cost: wp.float32
    """Cost at the end of the call."""
    max_violation: wp.float32
    """Augmented Lagrangian: largest constraint violation; else 0."""


@wp.struct
class GaussNewtonOptions:
    """Mirrors cunlsdx::GaussNewtonOptions."""

    max_num_iterations: wp.int32
    state_tolerance: wp.float32
    cost_tolerance: wp.float32
    regularization: wp.float32


@wp.struct
class LevenbergMarquardtOptions:
    """Mirrors cunlsdx::LevenbergMarquardtOptions."""

    max_num_iterations: wp.int32
    max_consecutive_rejected_steps: wp.int32
    state_tolerance: wp.float32
    cost_tolerance: wp.float32
    relative_reduction_tolerance: wp.float32
    min_gain_ratio: wp.float32
    initial_damping: wp.float32
    min_damping: wp.float32
    max_damping: wp.float32
    damping_increase: wp.float32
    damping_decrease: wp.float32
    good_gain_ratio: wp.float32
    min_diagonal: wp.float32


@wp.struct
class AugmentedLagrangianOptions:
    """Mirrors cunlsdx::AugmentedLagrangianOptions (``lm``: the inner solves' options)."""

    lm: LevenbergMarquardtOptions
    max_outer_iterations: wp.int32
    constraint_tolerance: wp.float32
    initial_penalty: wp.float32
    penalty_growth: wp.float32
    max_penalty: wp.float32
    violation_decrease: wp.float32


# The C++ defaults (cunlsdx/options.cuh), applied to a fresh options struct.
DEFAULT_OPTIONS = {
    Kind.GAUSS_NEWTON: {
        "max_num_iterations": 50,
        "state_tolerance": 1e-10,
        "cost_tolerance": 1e-10,
        "regularization": 1e-6,
    },
    Kind.LEVENBERG_MARQUARDT: {
        "max_num_iterations": 50,
        "max_consecutive_rejected_steps": 10,
        "state_tolerance": 1e-10,
        "cost_tolerance": 1e-10,
        "relative_reduction_tolerance": 1e-7,
        "min_gain_ratio": 1e-3,
        "initial_damping": 1e-4,
        "min_damping": 1e-6,
        "max_damping": 1e10,
        "damping_increase": 2.0,
        "damping_decrease": 0.5,
        "good_gain_ratio": 0.75,
        "min_diagonal": 1e-6,
    },
    Kind.AUGMENTED_LAGRANGIAN: {
        "max_outer_iterations": 20,
        "constraint_tolerance": 1e-4,
        "initial_penalty": 10.0,
        "penalty_growth": 10.0,
        "max_penalty": 1e8,
        "violation_decrease": 0.25,
    },
}

OPTIONS_STRUCT = {
    Kind.GAUSS_NEWTON: GaussNewtonOptions,
    Kind.LEVENBERG_MARQUARDT: LevenbergMarquardtOptions,
    Kind.AUGMENTED_LAGRANGIAN: AugmentedLagrangianOptions,
}


@dataclass(frozen=True)
class Sizes:
    """The blocks of one problem (cunlsdx::Shape) and the sizes derived from them.

    ``state_blocks``: ``(count, ambient, tangent)`` per state group; ``factor_blocks``:
    ``(count, residual_dim, columns)`` per factor term; ``constraint_blocks``:
    ``(inequality, count, residual_dim, columns)`` per constraint term. Blocks are in layout order,
    which is also the order of their states, instances and residuals."""

    state_blocks: tuple
    factor_blocks: tuple
    constraint_blocks: tuple
    bounded: bool

    @property
    def tangent(self) -> int:
        return sum(c * t for c, _, t in self.state_blocks)

    @property
    def ambient(self) -> int:
        return sum(c * a for c, a, _ in self.state_blocks)

    @property
    def states(self) -> int:
        return sum(c for c, _, _ in self.state_blocks)

    @property
    def factors(self) -> int:
        return sum(c for c, _, _ in self.factor_blocks)

    @property
    def residuals(self) -> int:
        return sum(c * d for c, d, _ in self.factor_blocks)

    @property
    def constraints(self) -> int:
        return sum(c for _, c, _, _ in self.constraint_blocks)

    @property
    def constraint_residuals(self) -> int:
        return sum(c * d for _, c, d, _ in self.constraint_blocks)

    @property
    def max_residual_dim(self) -> int:
        return max(d for *_, d, _ in self.factor_blocks + self.constraint_blocks)

    @property
    def max_columns(self) -> int:
        return max(k for *_, k in self.factor_blocks + self.constraint_blocks)

    def template_ints(self) -> tuple:
        """NS, NF, NC, then the blocks back to back (cunlsdx_glue::ShapeOf)."""
        flat = [len(self.state_blocks), len(self.factor_blocks), len(self.constraint_blocks)]
        for block in self.state_blocks + self.factor_blocks + self.constraint_blocks:
            flat.extend(int(v) for v in block)
        return tuple(flat)


class Storage(enum.IntEnum):
    """How the normal equations are built (cunlsdx::Storage)."""

    DENSE = 0
    """Scatter instance blocks into a dense Jacobian, then H = JᵀJ. Bitwise reproducible."""
    ACCUMULATE = 1
    """Add each instance's JᵀJ and Jᵀr straight into H and g: no Jacobian stored, work follows the
    sparsity of J. Not bitwise reproducible (shared-memory atomics)."""


def solve_state_bytes(kind: Kind, sizes: Sizes) -> int:
    """sizeof(Minimizer::SolveState). Gauss-Newton: three counters. Levenberg-Marquardt: λ and four
    counters. Augmented Lagrangian: its LM state, five counters and three floats per constraint
    residual."""
    if kind == Kind.GAUSS_NEWTON:
        return 3 * _FLOAT
    levenberg_marquardt = 5 * _FLOAT
    if kind == Kind.LEVENBERG_MARQUARDT:
        return levenberg_marquardt
    return levenberg_marquardt + 5 * _FLOAT + 3 * sizes.constraint_residuals * _FLOAT


def _round16(size: int) -> int:
    return (size + 15) // 16 * 16


def scratch_bytes(kind: Kind, sizes: Sizes, storage: Storage, group: int, linear_solver: str = "cholesky") -> int:
    """Minimizer::scratch_bytes for one problem: the cunlsdx::detail::Workspace of the (augmented)
    problem, rounded to 16 bytes, then the linear solver's scratch (cuSolverDx: its status int).
    ``group`` is the threads per problem (1 for one problem per thread)."""
    residuals, factors = sizes.residuals, sizes.factors
    if kind == Kind.AUGMENTED_LAGRANGIAN:
        residuals += sizes.constraint_residuals
        factors += sizes.constraints
    n = sizes.tangent
    packed = n * (n + 1) // 2
    accumulate = storage == Storage.ACCUMULATE
    floats = (
        2 * sizes.ambient
        + (0 if accumulate else residuals + residuals * n)
        + (2 if accumulate else 1) * packed
        + n * n
        + (2 if accumulate else 1) * n
        + 7 * n
        + 2 * factors
        + group
    )
    size = _round16(floats * _FLOAT) + (16 if linear_solver == "cusolverdx" else 0)
    if kind == Kind.AUGMENTED_LAGRANGIAN:
        size = _round16(size + (sizes.constraint_residuals + group) * _FLOAT)
    return size


@dataclass
class NativeConfig:
    """What the builtin needs to emit one minimizer: its kind, sizes, storage, execution, linear
    solver and generated problem."""

    kind: Kind
    sizes: Sizes
    storage: Storage
    block_dim: int  # threads per block (1: one problem per thread)
    tile_dim: int  # threads per problem (block_dim: one problem per block; 1: per thread)
    linear_solver: str  # "cholesky" (built in) or "cusolverdx"
    functions: tuple  # load, store, plus, bound, linearize_terms, constrain_terms (Warp functions)

    @property
    def problems_per_block(self) -> int:
        return max(self.block_dim // self.tile_dim, 1)

    def scratch_bytes(self) -> int:
        """Scratch of one problem."""
        return scratch_bytes(self.kind, self.sizes, self.storage, self.tile_dim, self.linear_solver)

    def shared_bytes(self) -> int:
        """Shared memory of one block: a scratch slice per problem (none for one per thread)."""
        return 0 if self.tile_dim == 1 else self.problems_per_block * self.scratch_bytes()

    def template_args(self) -> tuple:
        return (
            int(self.kind),
            int(self.storage),
            self.block_dim,
            self.tile_dim,
            int(self.sizes.bounded),
            solve_state_bytes(self.kind, self.sizes),
            self.scratch_bytes(),
            ctypes.sizeof(OPTIONS_STRUCT[self.kind].ctype),
            *self.sizes.template_ints(),
        )


# The generated Args struct type of each minimizer configuration -> its NativeConfig.
_CONFIGS: dict = {}


def register(args_struct, config: NativeConfig) -> None:
    """Attaches a native configuration to a generated Args struct type."""
    _CONFIGS[args_struct] = config


def cusolverdx_available() -> bool:
    """Whether this Warp build links libmathdx (cuSolverDx LTOs can be built)."""
    return bool(context.runtime.core.wp_is_mathdx_enabled())


def _cholesky_ltos(config: NativeConfig, options, builder) -> tuple:
    """cuSolverDx potrf and potrs LTOs for the n x n system (row-major, lower triangle), built for
    the minimizer's block; returns their symbols (as Vars) and the LTO data."""
    if options["block_dim"] != config.block_dim:
        raise ValueError(
            f"cunlsdx_minimize: the kernel's block_dim ({options['block_dim']}) differs from the minimizer's "
            f"({config.block_dim}). Fix: launch with block_dim=minimizer.block_dim."
        )
    n = config.sizes.tangent
    dtype, precision = wp_builtins.cusolver_type_map[wp.float32]
    symbols, ltos = [], []
    for solver, parameters in (("potrf", f"({dtype}*, int*)"), ("potrs", f"({dtype}*, {dtype}*)")):
        symbol, lto = wp_build.build_lto_solver(
            n,
            n,
            1,
            solver,
            wp_builtins.cusolver_function_map[solver],
            wp_builtins.cusolver_side_map["-"],
            wp_builtins.cusolver_diag_map["-"],
            "rowmajor",
            "rowmajor",
            wp_builtins.cusolver_fill_mode_map["lower"],
            options["output_arch"],
            precision,
            config.block_dim,
            parameters,
            builder,
            smem_estimate_bytes=config.shared_bytes(),
        )
        symbols.append(Var(symbol, str, False, True, False))
        ltos.append(lto)
    return tuple(symbols), ltos


# Module builder -> the (tile_dim, scratch bytes) of the tiled minimizers its kernels call.
_TILE_LAYOUTS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _check_tile_layout(config: NativeConfig, builder) -> None:
    """The tiles of a block find their scratch slices at tile index x scratch bytes, so tiles that
    run minimizers with different slice layouts would overwrite each other's scratch. Warp sizes
    shared memory per kernel and cannot tell which tiles take which branch, so a module may call
    tiled minimizers of one layout only."""
    if builder is None or config.problems_per_block == 1:
        return
    layout = (config.tile_dim, config.scratch_bytes())
    first = _TILE_LAYOUTS.setdefault(builder, layout)
    if layout != first:
        raise ValueError(
            "minimize: the tiles of one block need one scratch layout, but this module calls tiled minimizers "
            f"with different layouts (got tile_dim={layout[0]} with {layout[1]} scratch bytes per problem, "
            f"expected tile_dim={first[0]} with {first[1]} bytes, as in an earlier call). Fix: call each "
            'minimizer from kernels of its own module, e.g. @wp.kernel(module="unique").'
        )


def _dispatch(input_types, return_type, output_list, bound_args, options, builder):
    args = bound_args["args"]
    config = _CONFIGS[args.type]
    _check_tile_layout(config, builder)
    cusolver = config.linear_solver == "cusolverdx" and options.get("output_arch") is not None
    if cusolver:
        solvers, ltos = _cholesky_ltos(config, options, builder)
    else:
        solvers, ltos = (0, 0), []  # the built-in Cholesky
    func_args = (
        *solvers,
        *config.functions,
        args,
        bound_args["index"],
        bound_args["start_mode"],
        bound_args["iteration_budget"],
    )
    return func_args, config.template_args(), ltos, config.shared_bytes()


context.add_builtin(
    "cunlsdx_minimize",
    input_types={"args": typing.Any, "index": int, "start_mode": int, "iteration_budget": int},
    value_type=None,
    lto_dispatch_func=_dispatch,
    namespace="wp::cunlsdx_glue::",
    native_func="minimize",
    export=False,
    hidden=True,
    is_differentiable=False,
    skip_replay=True,
    doc="Internal: runs a cuNLSDx minimizer on one problem (warp.optim.least_squares).",
)

minimize_builtin = context.builtin_functions["cunlsdx_minimize"]
"""The builtin itself, for generated code: ``minimize_builtin(args, index, start_mode, iteration_budget)``."""
