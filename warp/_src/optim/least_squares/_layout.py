# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""From a :class:`Problem` to its layout: state groups and their offsets, how every factor input
is read, the instance ranges, the blocks of the cuNLSDx Shape, and the configuration key that
decides when compiled code can be reused.

The layout holds no code; :mod:`._codegen` turns it into Warp functions.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, field

import warp as wp
from warp._src import types as wp_types

from ._native import Kind, Sizes
from ._problem import IndexedData, IndexedStates, Problem, States, Term


@dataclass
class StateGroup:
    """One States object: its slots in the problem's state vector."""

    states: States
    name: str  # Args field of the array
    first_slot: int  # global slot index of its slot 0
    ambient_offset: int  # offset of its slot 0 in x (storage floats)
    tangent_offset: int  # offset of its slot 0 in δ (tangent coordinates)

    @property
    def slots(self) -> int:
        return self.states.slots

    @property
    def manifold(self):
        return self.states.manifold


@dataclass
class Binding:
    """How one input of a term is read for instance k of problem p."""

    kind: str  # "state", "data" or "constant"
    value_type: typing.Any  # the Warp type passed to the residual
    group: StateGroup | None = None  # state inputs
    array_name: str | None = None  # data inputs: Args field
    array: wp.array | None = None
    index_name: str | None = None  # indexed inputs: Args field of the index array
    per_problem: bool = False  # data: leading dimension N (else 1)
    per_instance: bool = False  # reads [.., k] (or through the index)
    constant_name: str | None = None
    constant: typing.Any = None


@dataclass
class TermLayout:
    """One factor or constraint with its bindings and instances: one block of the Shape."""

    term: Term
    name: str
    bindings: list[Binding]
    count: int  # instances per problem (K)
    first_item: int  # global index of instance 0 among factors (or among constraints)
    active_name: str | None = None
    active_per_problem: bool = False

    @property
    def block_columns(self) -> int:
        """Jacobian columns of one instance: Σ tangent of its state inputs."""
        return sum(b.group.manifold.tangent for b in self.bindings if b.kind == "state")


@dataclass
class Layout:
    groups: list[StateGroup]
    factors: list[TermLayout]
    constraints: list[TermLayout]
    sizes: Sizes
    num_problems: int
    arrays: dict = field(default_factory=dict)  # Args field -> wp.array
    constants: dict = field(default_factory=dict)  # name -> constant value

    @property
    def device(self):
        return self.groups[0].states.array.device


def _is_constant(value) -> bool:
    return isinstance(value, (int, float)) or wp_types.is_value(type(value)) or wp_types.type_is_vector(type(value))


def _constant_type(value):
    if isinstance(value, (int, float)):
        return wp.float32
    return type(value)


def build_layout(problem: Problem, kind: Kind) -> Layout:
    """Analyses the problem. Raises with a fix on any inconsistency."""
    if not problem.terms:
        raise ValueError("Problem: no factors were added. Fix: call problem.add_factor(...).")
    if kind != Kind.AUGMENTED_LAGRANGIAN and problem.constraints:
        raise ValueError(
            f"{kind.name.title().replace('_', '')}.__init__: the problem has constraints "
            f"(got {len(problem.constraints)} constraint terms, expected 0). Fix: use ls.AugmentedLagrangian(problem)."
        )
    if kind == Kind.AUGMENTED_LAGRANGIAN and not problem.constraints:
        raise ValueError(
            "AugmentedLagrangian.__init__: the problem has no constraints. Fix: use ls.LevenbergMarquardt(problem)."
        )

    layout = Layout([], [], [], None, 0)
    groups: dict[int, StateGroup] = {}

    def group_of(states: States) -> StateGroup:
        if id(states) not in groups:
            for g in layout.groups:
                if _overlap(g.states.array, states.array):
                    raise ValueError(
                        "Problem: two ls.States wrap overlapping memory (the same array, or views of it), so "
                        "the minimizer would solve them as independent unknowns and write both back. "
                        "Fix: create one ls.States per array and index it (states[i]) to read a state in "
                        "several places."
                    )
            first_slot = sum(g.slots for g in layout.groups)
            ambient = sum(g.slots * g.manifold.ambient for g in layout.groups)
            tangent = sum(g.slots * g.manifold.tangent for g in layout.groups)
            group = StateGroup(states, f"st{len(layout.groups)}", first_slot, ambient, tangent)
            groups[id(states)] = group
            layout.groups.append(group)
            layout.arrays[group.name] = states.array
        return groups[id(states)]

    # States first: their N is the batch size.
    for term in problem.terms:
        for item in term.inputs:
            if isinstance(item, (States, IndexedStates)):
                group_of(item if isinstance(item, States) else item.states)
    if not layout.groups:
        raise ValueError("Problem: no input of any factor is ls.States. Fix: wrap the unknowns with ls.States(array).")
    n = layout.groups[0].states.num_problems
    for g in layout.groups:
        if g.states.num_problems != n:
            raise ValueError(
                f"Problem: states disagree on the number of problems (got {g.states.num_problems}, expected {n}). "
                "Fix: give every States array the same leading dimension."
            )
        if g.states.array.device != layout.device:
            raise ValueError("Problem: all arrays must be on one device. Fix: allocate them on the same CUDA device.")
    layout.num_problems = n

    factor_items = 0
    constraint_items = 0
    for t, term in enumerate(problem.factors + problem.constraints):
        name = f"t{t}"
        bindings, count = _bind_inputs(term, name, layout, group_of)
        is_factor = term.kind == "factor"
        first_item = factor_items if is_factor else constraint_items
        entry = TermLayout(term, name, bindings, count, first_item)
        _bind_active(term, entry, layout)
        if is_factor:
            factor_items += count
            layout.factors.append(entry)
        else:
            constraint_items += count
            layout.constraints.append(entry)

    for g in layout.groups:
        for bound, which in ((g.states.lower, "lo"), (g.states.upper, "hi")):
            if isinstance(bound, wp.array):
                layout.arrays[f"{which}{g.name}"] = bound
    _check_no_aliasing(layout)
    # One Shape block per state group and per term, in layout order (the order of their states,
    # instances and residuals in the generated functions).
    layout.sizes = Sizes(
        state_blocks=tuple((g.slots, g.manifold.ambient, g.manifold.tangent) for g in layout.groups),
        factor_blocks=tuple((t.count, t.term.residual_dim, max(t.block_columns, 1)) for t in layout.factors),
        constraint_blocks=tuple(
            (int(t.term.kind == "inequality"), t.count, t.term.residual_dim, max(t.block_columns, 1))
            for t in layout.constraints
        ),
        bounded=any(g.states.bounded for g in layout.groups),
    )
    return layout


def _bind_inputs(term: Term, name: str, layout: Layout, group_of) -> tuple[list[Binding], int]:
    """One Binding per input, and the instance count K all multi-valued inputs agree on."""
    params = list(term.fn.input_types.items())
    bindings = []
    counts = set()
    for j, item in enumerate(term.inputs):
        where = f"Problem.add_{'factor' if term.kind == 'factor' else 'constraint'}: input {j} of {term.fn.key}"
        if isinstance(item, (States, IndexedStates)):
            states = item if isinstance(item, States) else item.states
            binding = Binding("state", states.manifold.storage, group=group_of(states))
            if isinstance(item, IndexedStates):
                _check_index(item.index, layout.num_problems or states.num_problems, where)
                _check_device(item.index, layout, where)
                binding.index_name = f"{name}_i{j}"
                layout.arrays[binding.index_name] = item.index
                # One index broadcasts to every instance, like numpy; K indices give K instances.
                binding.per_instance = item.index.shape[1] > 1
                if binding.per_instance:
                    counts.add(item.index.shape[1])
            elif states.slots > 1:
                binding.per_instance = True
                counts.add(states.slots)
        elif isinstance(item, (wp.array, IndexedData)):
            array = item if isinstance(item, wp.array) else item.array
            _check_device(array, layout, where)
            leading = array.shape[0]
            if leading not in (1, layout.num_problems):
                raise ValueError(
                    f"{where} has leading dimension {leading} but the states have {layout.num_problems} problems "
                    f"(got {leading}, expected {layout.num_problems} or 1). Fix: allocate one row per problem, or "
                    "reshape((1, -1)) to share it."
                )
            binding = Binding("data", array.dtype, array_name=f"{name}_d{j}", array=array)
            binding.per_problem = leading == layout.num_problems and layout.num_problems > 1
            layout.arrays[binding.array_name] = array
            if isinstance(item, IndexedData):
                _check_index(item.index, layout.num_problems, where)
                _check_device(item.index, layout, where)
                binding.index_name = f"{name}_i{j}"
                layout.arrays[binding.index_name] = item.index
                binding.per_instance = item.index.shape[1] > 1
                if binding.per_instance:
                    counts.add(item.index.shape[1])
            elif array.ndim == 2:
                binding.per_instance = True
                counts.add(array.shape[1])
        elif _is_constant(item):
            binding = Binding("constant", _constant_type(item), constant_name=f"{name}_c{j}", constant=item)
            layout.constants[binding.constant_name] = wp.float32(item) if isinstance(item, (int, float)) else item
        else:
            raise TypeError(
                f"{where} is not a States, an array or a constant (got {type(item).__name__}). "
                "Fix: pass ls.States(...), a wp.array, or a number / Warp value."
            )
        expected = params[j][1]
        if not wp_types.types_equal(binding.value_type, expected):
            raise TypeError(
                f"{where} has type {wp_types.type_repr(binding.value_type)} but the parameter "
                f"'{params[j][0]}' expects {wp_types.type_repr(expected)}. Fix: pass a matching input."
            )
        bindings.append(binding)
    if len(counts) > 1:
        raise ValueError(
            f"Problem: the inputs of {term.fn.key} disagree on the instance count (got {sorted(counts)}, "
            "expected one K). Fix: pass arrays with the same second dimension, or index arrays of one length."
        )
    return bindings, counts.pop() if counts else 1


def _extent(array: wp.array) -> tuple[int, int]:
    """The byte range [first, last) an array's elements occupy (strides may be negative)."""
    low = high = 0
    for size, stride in zip(array.shape, array.strides, strict=True):
        offset = max(size - 1, 0) * stride
        low += min(offset, 0)
        high += max(offset, 0)
    return array.ptr + low, array.ptr + high + wp_types.type_size_in_bytes(array.dtype)


def _overlap(a: wp.array, b: wp.array) -> bool:
    """Whether two arrays on one device share memory (by their byte ranges: interleaved views of
    one buffer count as overlapping)."""
    if a.device != b.device:
        return False
    a0, a1 = _extent(a)
    b0, b1 = _extent(b)
    return a0 < b1 and b0 < a1


def _check_no_aliasing(layout: Layout) -> None:
    """No input may share memory with the states: the minimizer writes the states back while other
    problems of the same launch still read their inputs."""
    states = {g.name for g in layout.groups}
    for name, array in layout.arrays.items():
        if name in states:
            continue
        for g in layout.groups:
            if _overlap(array, g.states.array):
                raise ValueError(
                    f"Problem: an input array (Args field {name!r}, shape {array.shape}) shares memory with the "
                    f"{wp_types.type_repr(g.states.array.dtype)} states of shape {g.states.array.shape}, which the "
                    "minimizer writes back during the solve. Fix: pass a copy of the input (array.clone()), or "
                    "read it as a state."
                )


def _check_device(array: wp.array, layout: Layout, where: str) -> None:
    if array.device != layout.device:
        raise ValueError(
            f"{where} is on {array.device} but the states are on {layout.device}. "
            "Fix: allocate every array of a problem on the same CUDA device."
        )


def _check_index(index: wp.array, num_problems: int, where: str) -> None:
    if index.shape[0] != 1:
        raise ValueError(
            f"{where}: index array has one row per problem (got shape {index.shape}, expected (1, K)). "
            "Fix: per-problem connectivity is not supported in v1; share one structure across the batch, and use "
            "active= for per-problem differences."
        )
    if index.ndim != 2 or index.shape[1] < 1:
        raise ValueError(
            f"{where}: index array has no entries (got shape {index.shape}, expected (1, K) with K >= 1). "
            "Fix: pass at least one index; switch instances off with active= instead."
        )


def _bind_active(term: Term, entry: TermLayout, layout: Layout) -> None:
    active = term.active
    if active is None:
        return
    if not isinstance(active, wp.array) or active.dtype not in (wp.int32, wp.bool):
        raise TypeError(
            f"Problem: active= must be an int32 or bool wp.array shaped (N, K) or (1, K) (got {active!r}). "
            "Fix: pass a mask array."
        )
    _check_device(active, layout, f"Problem: active= of {term.fn.key}")
    leading = active.shape[0]
    columns = active.shape[1] if active.ndim == 2 else 1
    if leading not in (1, layout.num_problems) or columns != entry.count:
        raise ValueError(
            f"Problem: active= of {term.fn.key} has shape {active.shape} (expected ({layout.num_problems} or 1, "
            f"{entry.count})). Fix: one entry per instance."
        )
    entry.active_name = f"{entry.name}_a"
    entry.active_per_problem = leading == layout.num_problems and layout.num_problems > 1
    layout.arrays[entry.active_name] = active


def configuration_key(layout: Layout, kind: Kind, block_dim: int) -> tuple:
    """Everything that shapes the generated code, and nothing else: no array identities, no N, no
    index values. Two problems with equal keys share their compiled code. Functions and manifolds
    are held by the key itself (not by id(), which Python may reuse once they are freed)."""
    groups = tuple(
        (
            g.manifold,
            wp_types.type_repr(g.states.array.dtype),
            g.states.array.ndim,
            g.slots,
            g.states.flat,
            _bound_key(g.states.lower, layout),
            _bound_key(g.states.upper, layout),
        )
        for g in layout.groups
    )
    terms = tuple(
        (
            t.term.fn,
            t.term.kind,
            t.term.loss,
            t.term.weight,
            t.term.jacobian,
            t.count,
            _mask_key(t, layout),
            tuple(
                (
                    b.kind,
                    wp_types.type_repr(b.value_type),
                    b.group.name if b.group else None,
                    b.index_name is not None,
                    b.per_problem,
                    b.per_instance,
                    b.array.ndim if b.array is not None else None,
                    repr(b.constant) if b.kind == "constant" else None,
                )
                for b in t.bindings
            ),
        )
        for t in layout.factors + layout.constraints
    )
    return (int(kind), block_dim, groups, terms, layout.num_problems > 1)


def _mask_key(t: TermLayout, layout: Layout):
    """An active= mask shapes the code through its dtype, rank and whether it is per problem."""
    if t.active_name is None:
        return None
    mask = layout.arrays[t.active_name]
    return (wp_types.type_repr(mask.dtype), mask.ndim, t.active_per_problem)


def _bound_key(bound, layout: Layout):
    if bound is None:
        return None
    if isinstance(bound, wp.array):
        return ("array", bound.ndim, bound.shape[0] == layout.num_problems and layout.num_problems > 1)
    return ("constant", repr(bound))
