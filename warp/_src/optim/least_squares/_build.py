# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build inputs (the cuNLSDx headers and the C++ adapter) and the cuNLSDx built-ins:
every adapter function is registered as a Warp built-in, so the solver's kernels are Warp Python."""

import os
from typing import Any

import warp as wp
import warp.experimental.build as wpb

# ---------------------------------------------------------------------------------------------
# Build inputs: the cuNLSDx headers and the adapter
# ---------------------------------------------------------------------------------------------

_ADAPTER_DIR = os.path.dirname(os.path.abspath(__file__))
_ADAPTER = "cunlsdx_adapter.h"
# The cuNLSDx headers ship with Warp (warp/native/cunlsdx, unpacked from a cuNLS release archive
# by tools/update_cunlsdx.py); CUNLSDX_INCLUDE_DIR points at another copy (a cuNLS checkout's
# cunlsdx/include) for development.
_BUNDLED_INCLUDE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(_ADAPTER_DIR))), "native", "cunlsdx"
)
_prepared: set[int] = set()  # ids of the modules that have the build inputs


def _include_dir() -> str:
    path = os.environ.get("CUNLSDX_INCLUDE_DIR") or _BUNDLED_INCLUDE_DIR
    if not os.path.isfile(os.path.join(path, "cunlsdx", "cunlsdx.cuh")):
        raise RuntimeError(
            f"warp.optim.least_squares: no cuNLSDx headers in {path} (got no cunlsdx/cunlsdx.cuh). "
            "Fix: unset CUNLSDX_INCLUDE_DIR to use the headers shipped with Warp, or point it at a cuNLS "
            "checkout's cunlsdx/include."
        )
    return os.path.abspath(path)


def _build_options() -> wp.ModuleBuildOptions:
    include_dir = _include_dir()
    # Every header is a build dependency (content-hashed): edited or updated headers recompile the
    # kernels instead of reusing a stale cache.
    headers = [
        os.path.join(_ADAPTER_DIR, _ADAPTER),
        *sorted(
            os.path.join(root, name)
            for root, _, names in os.walk(os.path.join(include_dir, "cunlsdx"))
            for name in names
            if name.endswith((".h", ".cuh"))
        ),
    ]
    return wp.ModuleBuildOptions(
        extra_cuda_include_dirs=[include_dir, _ADAPTER_DIR],
        extra_cuda_preamble=f'#include "{_ADAPTER}"\n',
        extra_build_dependencies=headers,
    )


def _prepare(kernel: wp.Kernel) -> wp.Kernel:
    """Gives a kernel's module the cuNLSDx build inputs (merged with any it has), once."""
    module = kernel.module
    if id(module) not in _prepared:
        current = wp.get_module_options(module).get("extra_build_options")
        options = _build_options() if current is None else current.merged(_build_options())
        # The solver differentiates analytically (cuNLSDx Jacobians), never through Warp; built-ins
        # with reference outputs also require it.
        wp.set_module_options({"extra_build_options": options, "enable_backward": False}, module=module)
        _prepared.add(id(module))
    return kernel


# ---------------------------------------------------------------------------------------------
# Types and built-ins
# ---------------------------------------------------------------------------------------------

_vectors: dict[int, Any] = {}
_matrices: dict[tuple[int, int], Any] = {}


def _vec(n: int):
    if n not in _vectors:
        _vectors[n] = wp.types.vector(length=n, dtype=wp.float32)
    return _vectors[n]


def _mat(rows: int, cols: int):
    if (rows, cols) not in _matrices:
        _matrices[(rows, cols)] = wp.types.matrix(shape=(rows, cols), dtype=wp.float32)
    return _matrices[(rows, cols)]


def _builtin(name: str, inputs: dict, value_type: Any = None, native: str | None = None):
    """Registers adapter function ``warp_ls::<native or name>`` as the Warp built-in ``cunlsdx_<name>``."""
    return wpb.add_builtin(f"cunlsdx_{name}", inputs, value_type, native_name=f"warp_ls::{native or name}")


_diagonal_damping_term = _builtin(
    "diagonal_damping_term", {"undamped_diagonal": float, "damping_factor": float, "min_diagonal": float}, float
)
_I, _F = wp.ref[int], wp.ref[float]
_STATE = {"cost": _F, "active": _I, "rejected": _I, "outcome": _I, "termination": _I, "iterations": _I}
_step_begin = _builtin("step_begin", {"cost_tolerance": float, "frozen": int, **_STATE})
_step_decide = _builtin(
    "step_decide",
    {
        "gauss_newton": int,
        **dict.fromkeys(
            (
                "initial_lambda",
                "lambda_min",
                "lambda_max",
                "lambda_upscale",
                "lambda_downscale",
                "lambda_downscale_threshold",
                "min_diagonal",
                "state_tolerance",
                "cost_tolerance",
                "relative_reduction_tolerance",
                "step_accept_threshold",
            ),
            float,
        ),
        "max_rejected": int,
        **dict.fromkeys(
            (
                "new_cost",
                "actual_reduction",
                "step_squared",
                "diag_weight",
                "matrix_weight",
                "gradient_squared",
                "new_gradient_squared",
            ),
            float,
        ),
        "lam": _F,
        **_STATE,
    },
    int,
)
_step_finish = _builtin("step_finish", {"active": int, "termination": _I})
_project_to_box = _builtin("project_to_box", {"x": float, "lower": float, "upper": float}, float)
_held_at_bound = _builtin("held_at_bound", {"x": float, "lower": float, "upper": float, "direction": float}, int)
_al_update_row = _builtin(
    "al_update_row", {"c": float, "inequality": int, "penalty": float, "update": int, "multiplier": _F}, float
)
_al_update_group = _builtin(
    "al_update_group",
    {
        "violation": float,
        "tolerance": float,
        "at_cap": int,
        "violation_decrease": float,
        "penalty_increase": float,
        "max_penalty": float,
        "stagnation": float,
        "prev_violation": _F,
        "penalty": _F,
        "stalled": _I,
    },
)

# Termination codes (OptimizationResult.reason): cuNLSDx step::Termination, then the augmented Lagrangian's.
_MAX_ITERATIONS = 6
_FEASIBLE = 10
_PENALTY_STALLED = 11
_MAX_OUTER_ITERATIONS = 12


def _loss_builtins(m: int, cols: int):
    """The loss built-ins of items with m residuals and cols Jacobian columns (one overload each)."""
    V, J = _vec(m), _mat(m, cols)
    loss = {"kind": int, "a": float, "b": float}
    apply_loss = _builtin("apply_loss", {**loss, "r": wp.ref[V], "J": wp.ref[J]}, float)
    apply_loss_residual = _builtin("apply_loss_residual", {**loss, "r": wp.ref[V]}, float)
    return apply_loss, apply_loss_residual


def _al_builtins(m: int, cols: int):
    """The augmented-Lagrangian built-ins of constraint items with m rows and cols columns."""
    V, J = _vec(m), _mat(m, cols)
    al_item = _builtin("al_item", {"c": wp.ref[V], "J": wp.ref[J], "lam": V, "rho": float, "inequality": int})
    al_residual = _builtin("al_residual", {"c": wp.ref[V], "lam": V, "rho": float, "inequality": int})
    return al_item, al_residual
