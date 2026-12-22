# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Code generation: from a :class:`Layout` to Warp source for one problem structure.

Generated, per configuration (see ``configuration_key``):

* ``Args``: a ``@wp.struct`` holding every bound array, plus the minimizer's own memory
  (``options``, ``solve_state``, ``result``);
* the parts of a cuNLSDx Problem, ``@wp.func``s the native minimizer calls back:
  ``load``/``store`` (states ↔ scratch) and ``plus`` (x ⊞ δ per state), ``bound`` (box bounds of
  one tangent coordinate), one ``term_<t>`` per factor or constraint (one instance: residuals,
  Jacobian, cost), reached through ``linearize_terms`` / ``constrain_terms`` by block;
* ``minimize(args, index, iteration_budget, start_mode)``: the device function users call in their
  own kernels, and the ``solve`` kernel behind ``minimizer.solve()``.

Only functions, types and capacities are baked into the source. Which states an instance reads
comes from index arrays at run time.

The source is registered with :mod:`linecache`, so Warp reads and hashes it like any other code.
"""

from __future__ import annotations

import hashlib
import inspect
import linecache
import sys
import types
import typing

import warp as wp
from warp._src import types as wp_types

from . import _losses
from ._layout import Binding, Layout, StateGroup, TermLayout
from ._manifolds import Manifold
from ._native import OPTIONS_STRUCT, Kind, Result, minimize_builtin
from ._problem import Autodiff, Numeric


def _is_scalar(storage) -> bool:
    """A float state (read and written as a float), as opposed to a one-element vector."""
    return storage in (float, wp.float32)


def _stable(value) -> str:
    """A description of a configuration key that is the same in every run: functions by module,
    name and source, manifolds by their parts (repr() and id() hold addresses)."""
    if isinstance(value, tuple):
        return "(" + ", ".join(_stable(v) for v in value) + ")"
    if isinstance(value, wp._src.context.Function):
        try:
            source = inspect.getsource(value.func)
        except (OSError, TypeError):
            source = ""
        digest = hashlib.sha1(source.encode()).hexdigest()[:12]
        return f"{value.func.__module__}.{value.func.__qualname__}:{digest}"
    if isinstance(value, Manifold):
        return (
            f"Manifold({value.name}, {wp_types.type_repr(value.storage)}, {value.tangent}, "
            f"{_stable(value.plus)}, {value.euclidean})"
        )
    return repr(value)


# Module name -> configuration key, so two different keys with one stable name stay apart.
_module_names: dict = {}


def _module_digest(key: tuple) -> str:
    """The generated module's name: stable across runs (Warp's disk cache then finds its
    compiled code), and unique within this process."""
    base = hashlib.sha1(_stable(key).encode()).hexdigest()[:12]
    digest, suffix = base, 1
    while _module_names.setdefault(digest, key) != key:
        suffix += 1
        digest = f"{base}_{suffix}"
    return digest


class _Source:
    """Accumulates indented source lines."""

    def __init__(self):
        self.lines: list[str] = []

    def __call__(self, line: str = "", indent: int = 0) -> None:
        self.lines.append("    " * indent + line)

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


class Generator:
    """Writes the source for one layout and executes it into a namespace."""

    def __init__(self, layout: Layout, kind: Kind, key: tuple, tile_dim: int, problems_per_block: int):
        self.layout = layout
        self.kind = kind
        self.tile_dim = tile_dim  # threads per problem (1: one per thread)
        self.problems_per_block = problems_per_block  # > 1: tile execution
        self.n = layout.sizes.tangent
        self.digest = _module_digest(key)
        self.namespace: dict = {
            "wp": wp,
            "Result": Result,
            "Options": OPTIONS_STRUCT[kind],
            "minimize_builtin": minimize_builtin,
            "INF": float("inf"),
            **_losses.FUNCTIONS,
        }
        self.src = _Source()

    # -----------------------------------------------------------------------------------------
    # Names bound into the namespace

    def _bind(self, name: str, value) -> str:
        self.namespace[name] = value
        return name

    def _type_name(self, name: str, warp_type) -> str:
        return self._bind(f"T_{name}", warp_type)

    # -----------------------------------------------------------------------------------------

    def generate(self) -> dict:
        """Returns the namespace holding Args, load, store, plus, bound, term_<t> (one per factor
        and constraint), linearize_terms, constrain_terms, minimize and solve. It is a real module (in sys.modules), so Warp resolves its annotations
        and source like any other."""
        self._args_struct()
        for g in self.layout.groups:
            self._storage_helpers(g)
        self._load_store()
        self._plus()
        for t in self.layout.factors + self.layout.constraints:
            self._term(t)
        self._terms_of_block("linearize_terms", self.layout.factors)
        self._terms_of_block("constrain_terms", self.layout.constraints)
        self._bound()
        self._entry_points()

        source = self.src.text()
        filename = f"<warp-least-squares-{self.digest}>"
        linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
        name = f"warp._src.optim.least_squares.generated_{self.digest}"
        module = types.ModuleType(name)
        module.__dict__.update(self.namespace)
        module.__dict__["__source__"] = source
        sys.modules[name] = module
        exec(compile(source, filename, "exec"), module.__dict__)
        return module.__dict__

    # -----------------------------------------------------------------------------------------
    # Args

    def _args_struct(self) -> None:
        src = self.src
        src("@wp.struct")
        src("class Args:")
        for name, array in self.layout.arrays.items():
            dtype = self._type_name(name, array.dtype)
            src(f"{name}: wp.array(dtype={dtype}, ndim={array.ndim})", 1)
        src("options: wp.array(dtype=Options)", 1)
        src("solve_state: wp.array(dtype=wp.uint8)", 1)
        src("result: wp.array(dtype=Result)", 1)
        src()

    # -----------------------------------------------------------------------------------------
    # States: storage <-> scratch floats

    def _storage_helpers(self, g: StateGroup) -> None:
        """read_<g>(x, o) -> storage and write_<g>(x, o, v) over scratch floats, and
        tangent_<g>(d, o) -> the tangent vector of one slot."""
        src = self.src
        m = g.manifold
        storage = self._type_name(f"{g.name}_storage", m.storage)
        tangent = self._type_name(f"{g.name}_tangent", m.tangent_type)
        self._bind(f"plus_{g.name}", m.plus)
        src("@wp.func")
        src(f"def read_{g.name}(x: wp.array(dtype=float), o: int) -> {storage}:")
        if _is_scalar(m.storage):
            src("return x[o]", 1)
        elif wp_types.type_is_transformation(m.storage):
            src(
                "return wp.transform(wp.vec3(x[o], x[o + 1], x[o + 2]), wp.quat(x[o + 3], x[o + 4], x[o + 5], x[o + 6]))",
                1,
            )
        elif wp_types.type_is_quaternion(m.storage):
            src("return wp.quat(x[o], x[o + 1], x[o + 2], x[o + 3])", 1)
        else:
            src(f"v = {storage}()", 1)
            src(f"for i in range({m.ambient}):", 1)
            src("v[i] = x[o + i]", 2)
            src("return v", 1)
        src()
        src("@wp.func")
        src(f"def write_{g.name}(x: wp.array(dtype=float), o: int, v: {storage}):")
        if _is_scalar(m.storage):
            src("x[o] = v", 1)
        elif wp_types.type_is_transformation(m.storage):
            src("p = wp.transform_get_translation(v)", 1)
            src("q = wp.transform_get_rotation(v)", 1)
            src("for i in range(3):", 1)
            src("x[o + i] = p[i]", 2)
            src("for i in range(4):", 1)
            src("x[o + 3 + i] = q[i]", 2)
        else:
            src(f"for i in range({m.ambient}):", 1)
            src("x[o + i] = v[i]", 2)
        src()
        src("@wp.func")
        src(f"def tangent_{g.name}(d: wp.array(dtype=float), o: int) -> {tangent}:")
        src(f"t = {tangent}()", 1)
        src(f"for i in range({m.tangent}):", 1)
        src("t[i] = d[o + i]", 2)
        src("return t", 1)
        src()

    def _slot_ranges(self):
        for g in self.layout.groups:
            yield g, g.first_slot, g.first_slot + g.slots

    def _load_store(self) -> None:
        src = self.src
        for direction in ("load", "store"):
            src("@wp.func")
            src(f"def {direction}(args: Args, p: int, s: int, x: wp.array(dtype=float)):")
            for g, first, end in self._slot_ranges():
                m = g.manifold
                src(f"if s < {end}:", 1)
                src(f"slot = s - {first}", 2)
                src(f"o = {g.ambient_offset} + slot * {m.ambient}", 2)
                if g.states.flat:  # (N, n) floats: copy row p
                    copy = (
                        f"x[o + i] = args.{g.name}[p, i]" if direction == "load" else f"args.{g.name}[p, i] = x[o + i]"
                    )
                    src(f"for i in range({m.ambient}):", 2)
                    src(copy, 3)
                else:
                    element = f"args.{g.name}[p, slot]" if g.states.array.ndim == 2 else f"args.{g.name}[p]"
                    if direction == "load":
                        src(f"write_{g.name}(x, o, {element})", 2)
                    else:
                        src(f"{element} = read_{g.name}(x, o)", 2)
                src("return", 2)
            src()

    def _plus(self) -> None:
        src = self.src
        src("@wp.func")
        src(
            "def plus(args: Args, s: int, x: wp.array(dtype=float), d: wp.array(dtype=float), y: wp.array(dtype=float)):"
        )
        for g, first, end in self._slot_ranges():
            m = g.manifold
            src(f"if s < {end}:", 1)
            src(f"slot = s - {first}", 2)
            src(f"o = {g.ambient_offset} + slot * {m.ambient}", 2)
            # Variables keep one type per function in Warp: name the step per group.
            src(f"step_{g.name} = tangent_{g.name}(d, {g.tangent_offset} + slot * {m.tangent})", 2)
            src(f"write_{g.name}(y, o, plus_{g.name}(read_{g.name}(x, o), step_{g.name}))", 2)
            src("return", 2)
        src()

    # -----------------------------------------------------------------------------------------
    # Factors and constraints

    def _read_input(self, t: TermLayout, j: int, b: Binding) -> list[str]:
        """Statements that set v<j> (and, for states, col<j>: its first Jacobian column)."""
        pp = "p" if b.per_problem else "0"
        if b.kind == "constant":
            self._bind(b.constant_name, self.layout.constants[b.constant_name])
            return [f"v{j} = {b.constant_name}"]
        k = "k" if b.per_instance else "0"  # a single index broadcasts to every instance
        # Index values are run-time data: an index outside its array (or state group) switches the
        # instance off instead of reading another location (another problem's scratch, for states).
        off = ["    meta[0] = 0", "    return 0.0"]
        if b.kind == "data":
            if b.index_name:
                return [
                    f"index{j} = args.{b.index_name}[0, {k}]",
                    f"if index{j} < 0 or index{j} >= args.{b.array_name}.shape[1]:",
                    *off,
                    f"v{j} = args.{b.array_name}[{pp}, index{j}]",
                ]
            if b.per_instance:
                element = f"args.{b.array_name}[{pp}, k]"
            else:
                element = f"args.{b.array_name}[{pp}]"
            return [f"v{j} = {element}"]
        g = b.group
        m = g.manifold
        if b.index_name:
            slot = f"args.{b.index_name}[0, {k}]"
        elif b.per_instance:
            slot = "k"
        else:
            slot = "0"
        guard = [f"if slot{j} < 0 or slot{j} >= {g.slots}:", *off] if b.index_name else []
        return [
            f"slot{j} = {slot}",
            *guard,
            f"v{j} = read_{g.name}(x, {g.ambient_offset} + slot{j} * {m.ambient})",
            f"col{j} = {g.tangent_offset} + slot{j} * {m.tangent}",
        ]

    def _term(self, t: TermLayout) -> None:
        """term_<t>(args, p, k, x, out_r, out_J, out_cols, meta, want) -> cost: one instance.
        Writes its residuals (with weight and loss for factors), the Jacobian over its own columns
        (column = offset of the state input + tangent coordinate), the tangent coordinate of each
        column, and meta = (active, columns). Which residuals it owns comes from the Shape.
        Constraints return 0."""
        src = self.src
        term = t.term
        is_factor = term.kind == "factor"
        dim = term.residual_dim
        fn = self._bind(f"F_{t.name}", term.fn)
        states = [j for j, b in enumerate(t.bindings) if b.kind == "state"]
        args = ", ".join(f"v{j}" for j in range(len(t.bindings)))

        if isinstance(term.jacobian, Autodiff):
            self._perturbed(t, fn, states)

        src("@wp.func")
        src(f"def term_{t.name}({self._BLOCK_PARAMS}) -> float:")
        if t.active_name:
            pp = "p" if t.active_per_problem else "0"
            index = f"[{pp}, k]" if self.layout.arrays[t.active_name].ndim == 2 else f"[{pp}]"
            src(f"if not args.{t.active_name}{index}:", 1)
            src("meta[0] = 0", 2)
            src("return 0.0", 2)
        for j, b in enumerate(t.bindings):
            for line in self._read_input(t, j, b):
                src(line, 1)
        src("meta[0] = 1", 1)
        src(f"meta[1] = {t.block_columns}", 1)
        for j, offset in self._block_offsets(t, states).items():
            src(f"for c in range({t.bindings[j].group.manifold.tangent}):", 1)
            src(f"out_cols[{offset} + c] = col{j} + c", 2)
        src(f"res = {fn}({args})", 1)
        if is_factor:
            # Weight and robust loss: the residuals and the Jacobian are scaled by w·√rho'(s).
            squared = "res * res" if dim == 1 else "wp.dot(res, res)"
            src(f"s = {term.weight * term.weight!r} * {squared}", 1)
            if term.loss is None:
                src("rho = s", 1)
                src(f"scale = {term.weight!r}", 1)
            else:
                src(f"weight = loss_{term.loss.name}(s, {term.loss.scale!r})", 1)
                src("rho = weight[0]", 1)
                src(f"scale = {term.weight!r} * weight[1]", 1)
        else:
            src("scale = 1.0", 1)
        src(f"for i in range({dim}):", 1)
        src("out_r[i] = scale * res" + ("" if dim == 1 else "[i]"), 2)
        src("if want != 0:", 1)
        self._jacobian(t, fn, states, 2)
        src("return 0.5 * rho" if is_factor else "return 0.0", 1)
        src()

    _BLOCK_PARAMS = (
        "args: Args, p: int, k: int, x: wp.array(dtype=float), out_r: wp.array(dtype=float), "
        "out_J: wp.array(dtype=float), out_cols: wp.array(dtype=wp.int32), meta: wp.array(dtype=wp.int32), "
        "want: int"
    )

    @staticmethod
    def _block_offsets(t: TermLayout, states: list[int]) -> dict[int, int]:
        """The first block column of each state input: state inputs in order, tangents back to back."""
        offsets, offset = {}, 0
        for j in states:
            offsets[j] = offset
            offset += t.bindings[j].group.manifold.tangent
        return offsets

    def _write_jacobian(self, row: str, column: str, value: str, indent: int) -> None:
        stride = self.layout.sizes.max_columns
        self.src(f"out_J[({row}) * {stride} + {column}] = scale * {value}", indent)

    def _jacobian(self, t: TermLayout, fn: str, states: list[int], indent: int) -> None:
        src = self.src
        term = t.term
        dim = term.residual_dim
        groups = {j: t.bindings[j].group for j in states}
        offsets = self._block_offsets(t, states)
        if not states:
            src("pass", indent)
            return
        if isinstance(term.jacobian, Numeric):
            h = float(term.jacobian.step)
            for j in states:
                g = groups[j]
                tangent = self._type_name(f"{g.name}_tangent", g.manifold.tangent_type)
                # One step variable per state input: Warp keeps one type per local variable, and
                # the inputs' tangents differ in size.
                src(f"for c in range({g.manifold.tangent}):", indent)
                src(f"step{j} = {tangent}()", indent + 1)
                src(f"step{j}[c] = {h!r}", indent + 1)
                forward = self._call_perturbed(fn, t, j, f"step{j}")
                backward = self._call_perturbed(fn, t, j, f"-step{j}")
                src(f"diff{j} = ({forward} - {backward}) / {2.0 * h!r}", indent + 1)
                src(f"for i in range({dim}):", indent + 1)
                self._write_jacobian("i", f"{offsets[j]} + c", f"diff{j}" + ("" if dim == 1 else "[i]"), indent + 2)
        elif isinstance(term.jacobian, Autodiff):
            weight = "float" if dim == 1 else self._type_name(f"{t.name}_weights", wp.types.vector(dim, wp.float32))
            zeros = ", ".join(
                f"{self._type_name(f'{groups[j].name}_tangent', groups[j].manifold.tangent_type)}()" for j in states
            )
            outputs = [f"_g{i}" for i in range(len(t.bindings))] + [f"g{j}" for j in states] + ["_gw"]
            src(f"for i in range({dim}):", indent)
            if dim == 1:
                src("w = 1.0", indent + 1)
            else:
                src(f"w = {weight}()", indent + 1)
                src("w[i] = 1.0", indent + 1)
            args = ", ".join(f"v{i}" for i in range(len(t.bindings)))
            src(f"{', '.join(outputs)} = wp.grad(perturbed_{t.name})({args}, {zeros}, w)", indent + 1)
            for j in states:
                src(f"for c in range({groups[j].manifold.tangent}):", indent + 1)
                self._write_jacobian("i", f"{offsets[j]} + c", f"g{j}[c]", indent + 2)
        else:  # analytic: a matrix (residual dim) x Σtangent (or a vector for one residual)
            self._check_analytic(t, states)
            jac = self._bind(f"J_{t.name}", term.jacobian)
            args = ", ".join(f"v{i}" for i in range(len(t.bindings)))
            src(f"jm = {jac}({args})", indent)
            offset = 0
            for j in states:
                tangent = groups[j].manifold.tangent
                src(f"for c in range({tangent}):", indent)
                src(f"for i in range({dim}):", indent + 1)
                value = (
                    f"jm[c + {offset}]"
                    if dim == 1 and not self._is_matrix_jacobian(term.jacobian)
                    else f"jm[i, c + {offset}]"
                )
                self._write_jacobian("i", f"{offsets[j]} + c", value, indent + 2)
                offset += tangent

    @staticmethod
    def _call_perturbed(fn: str, t: TermLayout, j: int, step: str) -> str:
        """``fn(...)`` with input j moved by ``step`` on its manifold."""
        group = t.bindings[j].group.name
        args = (f"plus_{group}(v{i}, {step})" if i == j else f"v{i}" for i in range(len(t.bindings)))
        return f"{fn}({', '.join(args)})"

    @staticmethod
    def _is_matrix_jacobian(fn) -> bool:
        return wp_types.type_is_matrix(typing.get_type_hints(fn.func).get("return"))

    @staticmethod
    def _check_analytic(t: TermLayout, states: list[int]) -> None:
        """The analytic Jacobian must be (residual dim) x Σtangent of the state inputs (a vector for one
        residual)."""
        returns = typing.get_type_hints(t.term.jacobian.func).get("return")
        columns = sum(t.bindings[j].group.manifold.tangent for j in states)
        dim = t.term.residual_dim
        if wp_types.type_is_matrix(returns):
            shape = tuple(returns._shape_)
        elif wp_types.type_is_vector(returns) and dim == 1:
            shape = (1, returns._length_)
        else:
            shape = None
        if shape != (dim, columns):
            raise TypeError(
                f"Problem: the Jacobian of {t.term.fn.key} returns {wp_types.type_repr(returns)} but its state inputs "
                f"need {dim} x {columns} (residual dim x Σ tangent). Fix: return wp.types.matrix(({dim}, {columns})), "
                "or use ls.Autodiff()."
            )

    def _perturbed(self, t: TermLayout, fn: str, states: list[int]) -> None:
        """perturbed_<t>(v..., d<j>..., w) = w · fn(..., v<j> ⊞ d<j>, ...): its gradient in d<j>
        at d = 0 is row w of the Jacobian."""
        src = self.src
        dim = t.term.residual_dim
        params = []
        for j, b in enumerate(t.bindings):
            params.append(f"v{j}: {self._type_name(f'{t.name}_in{j}', b.value_type)}")
        for j in states:
            g = t.bindings[j].group
            params.append(f"d{j}: {self._type_name(f'{g.name}_tangent', g.manifold.tangent_type)}")
        weight = "float" if dim == 1 else self._type_name(f"{t.name}_weights", wp.types.vector(dim, wp.float32))
        params.append(f"w: {weight}")
        call = ", ".join(
            f"plus_{t.bindings[j].group.name}(v{j}, d{j})" if j in states else f"v{j}" for j in range(len(t.bindings))
        )
        src("@wp.func")
        src(f"def perturbed_{t.name}({', '.join(params)}) -> float:")
        src(f"return w * {fn}({call})" if dim == 1 else f"return wp.dot(w, {fn}({call}))", 1)
        src()

    def _terms_of_block(self, name: str, terms: list[TermLayout]) -> None:
        """name(args, p, block, k, ...) -> float: instance k of term `block` (inactive if none).

        The native Problem holds one factor per block, and each calls this with its own block
        index. Routing every term through one function gives each term a single call site, so
        nvcc inlines it (a term called from several places is emitted out of line, with its Args
        copied to local memory on every call)."""
        src = self.src
        src("@wp.func")
        src(f"def {name}({self._BLOCK_PARAMS.replace('k: int', 'block: int, k: int')}) -> float:")
        for b, t in enumerate(terms):
            src(f"if block == {b}:", 1)
            src(f"return term_{t.name}(args, p, k, x, out_r, out_J, out_cols, meta, want)", 2)
        src("meta[0] = 0", 1)
        src("return 0.0", 1)
        src()

    # -----------------------------------------------------------------------------------------
    # Bounds

    def _bound_value(self, g: StateGroup, bound, which: str) -> str:
        """Expression of the bound of coordinate c of slot `slot` of group g for problem p."""
        if bound is None:
            return "-INF" if which == "lo" else "INF"
        if isinstance(bound, wp.array):
            field = f"args.{which}{g.name}"
            pp = "p" if bound.shape[0] == self.layout.num_problems and self.layout.num_problems > 1 else "0"
            if g.states.flat:
                return f"{field}[{pp}, c]"
            element = f"{field}[{pp}, slot]" if bound.ndim == 2 else f"{field}[{pp}]"
            return element if _is_scalar(g.manifold.storage) else f"{element}[c]"
        if isinstance(bound, (int, float)):
            return repr(float(bound))
        name = self._bind(f"{which}_{g.name}_value", bound)
        return f"{name}[c]"

    def _bound(self) -> None:
        src = self.src
        src("@wp.func")
        src("def bound(args: Args, p: int, i: int, x: wp.array(dtype=float)) -> wp.vec3:")
        for g in self.layout.groups:
            if not g.states.bounded:
                continue
            m = g.manifold
            end = g.tangent_offset + g.slots * m.tangent
            src(f"if i >= {g.tangent_offset} and i < {end}:", 1)
            src(f"slot = (i - {g.tangent_offset}) // {m.tangent}", 2)
            src(f"c = (i - {g.tangent_offset}) % {m.tangent}", 2)
            src(f"value = x[{g.ambient_offset} + slot * {m.ambient} + c]", 2)
            lower = self._bound_value(g, g.states.lower, "lo")
            upper = self._bound_value(g, g.states.upper, "hi")
            src(f"return wp.vec3({lower}, {upper}, value)", 2)
        src("return wp.vec3(-INF, INF, 0.0)", 1)
        src()

    # -----------------------------------------------------------------------------------------
    # Entry points

    def _entry_points(self) -> None:
        src = self.src
        src("@wp.func")
        src("def minimize(args: Args, index: int, iteration_budget: int, start_mode: int) -> Result:")
        src("minimize_builtin(args, index, start_mode, iteration_budget)", 1)
        src("return args.result[index]", 1)
        src()
        src("@wp.kernel(enable_backward=False)")
        src("def solve(args: Args, problem_mask: wp.array(dtype=wp.int32), start_mode: int, iteration_budget: int):")
        if self.tile_dim == 1:  # one problem per thread (plain launch)
            src("index = wp.tid()", 1)
        elif self.problems_per_block == 1:  # one per thread block (tiled launch)
            src("index, _lane = wp.tid()", 1)
        else:  # one per tile of the block; the last block may have tiles without a problem
            src("block, lane = wp.tid()", 1)
            src(f"index = block * {self.problems_per_block} + lane // {self.tile_dim}", 1)
            src("if index >= args.result.shape[0]:", 1)
            src("return", 2)
        src("if problem_mask.shape[0] > 0:", 1)
        src("if problem_mask[index] == 0:", 2)
        src("return", 3)
        src("minimize_builtin(args, index, start_mode, iteration_budget)", 1)
        src()
