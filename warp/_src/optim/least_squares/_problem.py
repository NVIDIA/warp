# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Describing a problem: states, data, factors and constraints over the user's own arrays.

The leading dimension of every array is the problem index. What an argument of a factor means
follows from its Python type:

* :class:`States`, or ``states[index]``: unknowns, solved in place;
* a ``wp.array`` with leading dimension N: per-problem data; ``(N, K)`` gives K values;
* a ``wp.array`` with leading dimension 1: data shared by all problems;
* a Python number or Warp value: a compile-time constant.

Connectivity is run-time data: ``states[index]`` reads through an int32 ``(1, K)`` index array,
shared by the batch, that the user may rewrite between calls without recompiling. An index out of
range switches its factor instance off.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass, field

import warp as wp
from warp._src import types as wp_types

from . import factors as _factors
from ._manifolds import Manifold, default_manifold

# ---------------------------------------------------------------------------------------------
# Jacobian modes and losses


@dataclass(frozen=True)
class Autodiff:
    """Jacobian by Warp autodiff: reverse mode, one adjoint pass per residual row."""

    mode: str = "reverse"

    def __post_init__(self):
        if self.mode != "reverse":
            raise NotImplementedError(
                f"Autodiff: mode {self.mode!r} is not implemented yet (expected 'reverse'). "
                "Fix: use ls.Autodiff(), an analytic Jacobian or ls.Numeric()."
            )


@dataclass(frozen=True)
class Numeric:
    """Jacobian by central differences on the manifold, ``(r(x ⊞ hε) - r(x ⊞ -hε)) / 2h``."""

    step: float = 1e-3

    def __post_init__(self):
        if not (isinstance(self.step, (int, float)) and math.isfinite(self.step) and self.step > 0):
            raise ValueError(
                f"Numeric: step must be a positive finite number (got {self.step!r}). Fix: pass e.g. ls.Numeric(1e-3)."
            )


@dataclass(frozen=True)
class Loss:
    """A robust loss rho(s) of the squared row norm s; see :mod:`._losses` for the functions."""

    name: str
    scale: float

    def __post_init__(self):
        if not (math.isfinite(self.scale) and self.scale > 0):
            raise ValueError(
                f"{self.name}: the loss scale must be a positive finite number (got {self.scale!r}). "
                "Fix: pass the residual norm where the loss starts to discount, e.g. 1.0."
            )


def Huber(scale: float) -> Loss:
    """Quadratic up to |r| = scale, linear beyond."""
    return Loss("huber", float(scale))


def Cauchy(scale: float) -> Loss:
    """rho(s) = a² log(1 + s/a²)."""
    return Loss("cauchy", float(scale))


def SoftL1(scale: float) -> Loss:
    """rho(s) = 2a² (sqrt(1 + s/a²) - 1), evaluated as 2s / (sqrt(1 + s/a²) + 1)."""
    return Loss("soft_l1", float(scale))


def Arctan(scale: float) -> Loss:
    """rho(s) = a atan(s/a)."""
    return Loss("arctan", float(scale))


# ---------------------------------------------------------------------------------------------
# States and inputs


def _check_array(array, what: str):
    if not isinstance(array, wp.array):
        raise TypeError(f"{what}: expected a wp.array (got {type(array).__name__}). Fix: pass a Warp array.")
    if not array.device.is_cuda:
        raise ValueError(
            f"{what}: arrays must be on a CUDA device (got {array.device}). Fix: allocate it with device='cuda'."
        )
    if array.ndim not in (1, 2):
        raise ValueError(
            f"{what}: arrays have one or two dimensions (got shape {array.shape}, expected (N,) or (N, K)). "
            "Fix: reshape the array."
        )


class States:
    """Marks a user array as unknowns. The minimizer reads it at the start of a call and writes
    the solution back at the end.

    Args:
        array: ``(N,)`` (one state per problem) or ``(N, S)`` (S states per problem). For a
            ``Vector(n)`` manifold, a ``(N, n)`` float array is read as one vector per problem.
        manifold: Defaults to the dtype's: float/vecN → Euclidean, quat → SO3, transform → SE3.
        lower, upper: Box bounds for Euclidean states: a number, a value of the storage dtype, or
            an array shaped like ``array`` with leading dimension N or 1.
    """

    def __init__(self, array, manifold: Manifold | None = None, *, lower=None, upper=None):
        _check_array(array, "States.__init__")
        if any(stride == 0 and size > 1 for size, stride in zip(array.shape, array.strides, strict=True)):
            raise ValueError(
                f"States.__init__: the array repeats elements (a zero stride over a dimension longer than 1, got "
                f"shape {array.shape}, strides {array.strides}), so "
                "several unknowns would share memory. Fix: pass an array with distinct elements, e.g. a copy."
            )
        if manifold is None:
            manifold = default_manifold(array.dtype)
        self.array = array
        self.manifold = manifold
        self.num_problems = array.shape[0]
        if wp_types.types_equal(array.dtype, manifold.storage):
            self.flat = False
            self.slots = array.shape[1] if array.ndim == 2 else 1
        elif (
            manifold.euclidean and array.dtype == wp.float32 and array.ndim == 2 and array.shape[1] == manifold.ambient
        ):
            self.flat = True  # (N, n) floats read as one vector per problem
            self.slots = 1
        else:
            raise TypeError(
                f"States.__init__: the array's dtype does not match the manifold (got {wp_types.type_repr(array.dtype)} "
                f"with shape {array.shape}, expected {wp_types.type_repr(manifold.storage)} for {manifold}). "
                "Fix: pass an array of the manifold's storage dtype, or the matching manifold."
            )
        if (lower is not None or upper is not None) and not manifold.euclidean:
            raise ValueError(
                f"States.__init__: box bounds need a Euclidean manifold (got {manifold}). "
                "Fix: bound only vector or scalar states."
            )
        for bound, name in ((lower, "lower"), (upper, "upper")):
            self._check_bound(bound, name)
        self.lower = lower
        self.upper = upper
        self._owned_indices: list = []  # keep convenience index arrays alive

    def _check_bound(self, bound, name: str) -> None:
        """A bound is None, a number, a value of the storage dtype, or an array read like the
        states: leading dimension N or 1, on the states' device."""
        if bound is None or isinstance(bound, (int, float)):
            return
        if not isinstance(bound, wp.array):
            # A constant is one value of the manifold's storage type, also for flat states.
            if wp_types.types_equal(type(bound), self.manifold.storage):
                return
            raise TypeError(
                f"States.__init__: {name} must be a number, a {wp_types.type_repr(self.manifold.storage)} or an "
                f"array (got {type(bound).__name__}). Fix: pass one of these."
            )
        # An array is read like the states: floats for (N, n) float states, else the storage type.
        storage = wp.float32 if self.flat else self.manifold.storage
        if bound.device != self.array.device:
            raise ValueError(
                f"States.__init__: {name} is on {bound.device} but the states are on {self.array.device}. "
                "Fix: allocate the bound array on the states' device."
            )
        expected = self.array.shape[1:]
        if (
            not wp_types.types_equal(bound.dtype, storage)
            or bound.shape[0] not in (1, self.num_problems)
            or bound.shape[1:] != expected
        ):
            raise ValueError(
                f"States.__init__: {name} must be a {wp_types.type_repr(storage)} array of shape "
                f"({self.num_problems} or 1{''.join(f', {d}' for d in expected)}) (got {wp_types.type_repr(bound.dtype)} "
                f"with shape {bound.shape}). Fix: shape it like the states, with one row per problem or one shared row."
            )

    @property
    def bounded(self) -> bool:
        return self.lower is not None or self.upper is not None

    def __getitem__(self, index) -> IndexedStates:
        """``states[index]``: read through an int32 index array of shape ``(1, K)``, one
        connectivity shared by the whole batch (per-problem ``(N, K)`` index arrays are not
        supported yet). A Python int or list becomes a ``(1, K)`` index array. An index outside
        ``[0, S)`` (S states per problem) switches its factor instance off."""
        if isinstance(index, int):
            index = [index]
        if isinstance(index, (list, tuple)):
            if not index:
                raise ValueError("States.__getitem__: the index list is empty. Fix: pass at least one index.")
            index = wp.array([list(index)], dtype=wp.int32, device=self.array.device)
            self._owned_indices.append(index)
        if not isinstance(index, wp.array) or index.dtype != wp.int32 or index.ndim != 2:
            raise TypeError(
                "States.__getitem__: an index must be an int, a list of ints, or a 2-D int32 wp.array "
                f"(got {index!r}). Fix: pass wp.array(..., dtype=wp.int32) shaped (1, K); reshape((1, -1)) "
                "turns a 1-D array into one."
            )
        return IndexedStates(self, index)

    def __repr__(self) -> str:
        return f"States({self.manifold}, shape={self.array.shape})"


@dataclass
class IndexedStates:
    """``states[index]``: instance k of problem i reads state ``index[0 or i, k]``."""

    states: States
    index: wp.array


class Data:
    """Wraps a data array so it can be read through an index: ``ls.Data(points)[idx]``."""

    def __init__(self, array):
        _check_array(array, "Data.__init__")
        if array.ndim != 2:
            raise ValueError(
                f"Data.__init__: data read through an index has shape (N or 1, M) (got {array.shape}). "
                "Fix: pass a 2-D array, e.g. points.reshape((1, -1)) for points shared by the batch."
            )
        self.array = array

    def __getitem__(self, index) -> IndexedData:
        if not isinstance(index, wp.array) or index.dtype != wp.int32 or index.ndim != 2:
            raise TypeError(
                f"Data.__getitem__: the index must be a 2-D int32 wp.array (got {index!r}). "
                "Fix: pass an index array shaped (1, K)."
            )
        return IndexedData(self.array, index)


@dataclass
class IndexedData:
    array: wp.array
    index: wp.array


# ---------------------------------------------------------------------------------------------
# Factors and constraints


def _return_type(fn):
    hints = typing.get_type_hints(fn.func) if hasattr(fn, "func") else {}
    value = hints.get("return")
    if value is None:
        raise TypeError(
            f"Problem: {fn.key} has no return annotation. Fix: annotate the residual, e.g. '-> wp.vec2' or '-> float'."
        )
    return value


def residual_dim_of(value_type) -> int:
    """Residual dimension of a residual of this type: 1 for float, the length for a vector."""
    if value_type in (float, wp.float32):
        return 1
    if wp_types.type_is_vector(value_type) and value_type._wp_scalar_type_ == wp.float32:
        return value_type._length_
    raise TypeError(
        f"Problem: a residual returns float or a float vector (got {wp_types.type_repr(value_type)}). "
        "Fix: return wp.vecN or float."
    )


@dataclass
class Term:
    """One factor or constraint: a residual function and its bound inputs."""

    fn: typing.Any
    inputs: list
    kind: str  # "factor", "equality" or "inequality"
    loss: Loss | None = None
    weight: float = 1.0
    jacobian: typing.Any = field(default_factory=Autodiff)
    active: typing.Any = None  # None, a bool/int array (N, K) or (1, K), or a @wp.func
    residual_dim: int = 0

    def index(self, j: int) -> wp.array:
        """The index array of input j (for ``states[int]`` / ``states[list]`` conveniences)."""
        item = self.inputs[j]
        if not isinstance(item, (IndexedStates, IndexedData)):
            raise ValueError(f"Term.index: input {j} is not indexed (got {item!r}).")
        return item.index


def _default_jacobian(fn, inputs):
    """A built-in's analytic Jacobian when exactly the inputs it differentiates are states."""
    analytic, differentiated = _factors.ANALYTIC_JACOBIANS.get(fn, (None, ()))
    states = tuple(j for j, item in enumerate(inputs) if isinstance(item, (States, IndexedStates)))
    return analytic if analytic is not None and states == differentiated else Autodiff()


class Problem:
    """A collection of factors and constraints. States and data are found through their inputs."""

    def __init__(self):
        self.terms: list[Term] = []

    def add_factor(
        self, fn, *inputs, loss: Loss | None = None, weight: float = 1.0, jacobian=None, active=None
    ) -> Term:
        """Adds ½rho(|w·r|²) for every instance of ``fn(*inputs)``.

        Args:
            fn: A typed ``@wp.func`` returning ``float`` or ``wp.vecN``.
            inputs: One per parameter of ``fn``, in order (see the module docstring).
            loss: A robust loss (``ls.Huber``, ``ls.Cauchy``, ``ls.SoftL1``, ``ls.Arctan``).
            weight: A constant scale of the residual.
            jacobian: ``ls.Autodiff()`` (default), ``ls.Numeric(step)``, or a ``@wp.func`` with
                the same parameters returning the (residual dim) x Σtangent Jacobian.
            active: An int32/bool array ``(N, K)`` or ``(1, K)``; zero switches an instance off.
        """
        return self._add(
            Term(fn, list(inputs), "factor", loss, float(weight), jacobian or _default_jacobian(fn, inputs), active)
        )

    def add_constraint(self, fn, *inputs, kind: str = "equality", jacobian=None, active=None) -> Term:
        """Adds ``fn(*inputs) = 0`` (``kind="equality"``) or ``<= 0`` (``"inequality"``).
        Constraints need :class:`AugmentedLagrangian`."""
        if kind not in ("equality", "inequality"):
            raise ValueError(
                f"Problem.add_constraint: unknown kind (got {kind!r}, expected 'equality' or 'inequality'). "
                "Fix: pass kind='equality' or kind='inequality'."
            )
        return self._add(Term(fn, list(inputs), kind, None, 1.0, jacobian or Autodiff(), active))

    def _add(self, term: Term) -> Term:
        if not isinstance(term.fn, wp._src.context.Function):
            raise TypeError(
                f"Problem.add_{'factor' if term.kind == 'factor' else 'constraint'}: the residual must be a @wp.func "
                f"(got {type(term.fn).__name__}). Fix: decorate it with @wp.func."
            )
        params = list(term.fn.input_types)
        if len(params) != len(term.inputs):
            raise TypeError(
                f"Problem: {term.fn.key} takes {len(params)} inputs (got {len(term.inputs)}). "
                "Fix: pass one input per parameter, in order."
            )
        term.residual_dim = residual_dim_of(_return_type(term.fn))
        self.terms.append(term)
        return term

    @property
    def factors(self) -> list[Term]:
        return [t for t in self.terms if t.kind == "factor"]

    @property
    def constraints(self) -> list[Term]:
        # In the order they were added: each is one Equalities or Inequalities block of the Shape.
        return [t for t in self.terms if t.kind != "factor"]
