# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The bridge to the cuNLSDx minimizers (warp/native/cunlsdx_warp.h).

This module owns everything whose layout must match C++:

* the options structs and :class:`Result`, Warp mirrors of the cuNLSDx structs (same field order
  and types, so the native side reads them in place);
* the byte sizes of each minimizer's per-problem ``SolveState`` and per-call scratch;
* the internal builtin ``cunlsdx_minimize``, which hands a generated evaluator (six Warp
  functions) to the native minimizer.

Sizes computed here are checked against C++ with ``static_assert`` when a kernel compiles.
"""

from __future__ import annotations

import ctypes
import enum
import typing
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
        "regularization": 1e-9,
    },
    Kind.LEVENBERG_MARQUARDT: {
        "max_num_iterations": 50,
        "max_consecutive_rejected_steps": 10,
        "state_tolerance": 1e-10,
        "cost_tolerance": 1e-10,
        "relative_reduction_tolerance": 1e-7,
        "min_gain_ratio": 1e-3,
        "initial_damping": 1e-4,
        "min_damping": 1e-10,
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
    """The compile-time sizes of one problem (cunlsdx::Shape)."""

    tangent: int
    ambient: int
    rows: int
    states: int
    factors: int
    equality_rows: int
    inequality_rows: int
    constraints: int
    bounded: bool
    max_rows: int  # most rows of one instance
    max_columns: int  # most Jacobian columns of one instance

    @property
    def constraint_rows(self) -> int:
        return self.equality_rows + self.inequality_rows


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
    row."""
    if kind == Kind.GAUSS_NEWTON:
        return 3 * _FLOAT
    levenberg_marquardt = 5 * _FLOAT
    if kind == Kind.LEVENBERG_MARQUARDT:
        return levenberg_marquardt
    return levenberg_marquardt + 5 * _FLOAT + 3 * sizes.constraint_rows * _FLOAT


def scratch_bytes(kind: Kind, sizes: Sizes, storage: Storage, block_dim: int) -> int:
    """Minimizer::scratch_bytes: the cunlsdx::detail::Workspace of the (augmented) problem.
    ``block_dim`` is the threads per problem (1 for one problem per thread)."""
    rows, items = sizes.rows, sizes.factors
    if kind == Kind.AUGMENTED_LAGRANGIAN:
        rows += sizes.constraint_rows
        items += sizes.constraints
    n = sizes.tangent
    packed = n * (n + 1) // 2
    accumulate = storage == Storage.ACCUMULATE
    floats = (
        2 * sizes.ambient
        + (0 if accumulate else rows + rows * n)
        + (2 if accumulate else 1) * packed
        + n * n
        + (2 if accumulate else 1) * n
        + 6 * n
        + 2 * items
        + block_dim
    )
    if kind == Kind.AUGMENTED_LAGRANGIAN:
        floats += sizes.constraint_rows + block_dim
    return floats * _FLOAT


@dataclass
class NativeConfig:
    """What the builtin needs to emit one minimizer: its kind, sizes, storage, linear solver and
    generated evaluator."""

    kind: Kind
    sizes: Sizes
    storage: Storage
    block_dim: int
    linear_solver: str  # "cholesky" (built in) or "cusolverdx"
    functions: tuple  # load, store, plus, linearize, constrain, bound (Warp functions)

    def scratch_bytes(self) -> int:
        return scratch_bytes(self.kind, self.sizes, self.storage, self.block_dim)

    def template_args(self) -> tuple:
        s = self.sizes
        return (
            int(self.kind),
            s.tangent,
            s.ambient,
            s.rows,
            s.states,
            s.factors,
            s.equality_rows,
            s.inequality_rows,
            s.constraints,
            int(s.bounded),
            s.max_rows,
            s.max_columns,
            int(self.storage),
            self.block_dim,
            solve_state_bytes(self.kind, s),
            self.scratch_bytes(),
            ctypes.sizeof(OPTIONS_STRUCT[self.kind].ctype),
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
            smem_estimate_bytes=config.scratch_bytes(),
        )
        symbols.append(Var(symbol, str, False, True, False))
        ltos.append(lto)
    return tuple(symbols), ltos


def _dispatch(input_types, return_type, output_list, bound_args, options, builder):
    args = bound_args["args"]
    config = _CONFIGS[args.type]
    cusolver = config.linear_solver == "cusolverdx" and options.get("output_arch") is not None
    if cusolver:
        solvers, ltos = _cholesky_ltos(config, options, builder)
    else:
        solvers, ltos = (0, 0), []  # the built-in Cholesky
    func_args = (*solvers, *config.functions, args, bound_args["problem"], bound_args["start"], bound_args["budget"])
    # One problem per thread keeps its scratch in local memory: no shared memory to reserve.
    shared = 0 if config.block_dim == 1 else config.scratch_bytes()
    return func_args, config.template_args(), ltos, shared


context.add_builtin(
    "cunlsdx_minimize",
    input_types={"args": typing.Any, "problem": int, "start": int, "budget": int},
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
"""The builtin itself, for generated code: ``minimize_builtin(args, problem, start, budget)``."""
