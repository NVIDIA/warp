# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import ctypes
import inspect
import math
import textwrap
import weakref
from collections.abc import Callable
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, NamedTuple

import warp as wp
import warp._src.fem.operator as operator
from warp._src.codegen import Struct, StructInstance, get_annotations, resolve_closure_or_global
from warp._src.context import capture_pause, capture_resume, is_conditional_graph_supported
from warp._src.deterministic import det_buffer_allocation_scope
from warp._src.fem import cache
from warp._src.fem.domain import GeometryDomain
from warp._src.fem.field import (
    DiscreteField,
    FieldLike,
    FieldRestriction,
    GeometryField,
    LocalTestField,
    LocalTrialField,
    TestField,
    TrialField,
    make_restriction,
)
from warp._src.fem.field.bound import _BATCHED_DOF_INDEX, BoundField, _JetLayout
from warp._src.fem.field.virtual import (
    ElementDispatchPlan,
    borrow_dispatch_basis_table,
    borrow_dispatch_element_offsets,
    evaluate_bilinear_dispatch_integrand,
    launch_linear_element_dispatch,
    make_bilinear_dispatch_kernel,
    make_bilinear_element_dispatch_kernel,
    make_linear_element_dispatch_kernel,
    make_linear_node_sum_dispatch_kernel,
    plan_element_dispatch,
    supports_dispatch_basis_table,
)
from warp._src.fem.linalg import array_axpy, basis_coefficient
from warp._src.fem.matrix_free import build_matrix_free_operator
from warp._src.fem.operator import (
    Integrand,
    Operator,
    integrand,
)
from warp._src.fem.quadrature import Quadrature, RegularQuadrature
from warp._src.fem.space import FunctionSpace, SpaceRestriction, make_space_restriction
from warp._src.fem.types import (
    NULL_DOF_INDEX,
    NULL_ELEMENT_INDEX,
    NULL_NODE_INDEX,
    OUTSIDE,
    DofIndex,
    Domain,
    Field,
    Sample,
    make_free_sample,
)
from warp._src.fem.utils import type_zero_element
from warp._src.logger import log_warning
from warp._src.types import (
    array_t,
    concrete_array_type,
    is_array,
    type_length,
    type_repr,
    type_scalar_type,
    type_size,
    type_to_warp,
)
from warp._src.utils import array_cast, array_scan
from warp.sparse import (
    BsrMatrix,
    BsrTripletMap,
    bsr_axpy,
    bsr_compress,
    bsr_set_from_mapped_values,
    bsr_set_from_triplets,
    bsr_set_zero,
    bsr_zeros,
)

__all__ = ["integrate", "interpolate"]


def _normalize_differentiation_options(
    differentiation: str | None, options: dict[str, Any] | None, *, trial_required: bool
) -> dict[str, float] | None:
    if differentiation is None:
        if options is not None:
            raise ValueError("differentiation_options requires a differentiation method")
        return None

    if differentiation in ("jets", "reverse_over_forward"):
        if options:
            raise ValueError(f"{differentiation} differentiation does not take options")
        return None

    if differentiation != "finite_difference":
        raise ValueError(f"Unsupported FEM differentiation method: {differentiation!r}")
    if not isinstance(options, dict):
        raise TypeError("finite_difference requires a differentiation_options dictionary")

    required = {"test_step", "trial_step"} if trial_required else {"test_step"}
    allowed = {"test_step", "trial_step"}
    missing = required - options.keys()
    extra = options.keys() - allowed
    if missing or extra:
        raise ValueError(
            f"finite_difference options require {sorted(required)}; missing={sorted(missing)}, extra={sorted(extra)}"
        )

    normalized = {}
    for name, step in options.items():
        if isinstance(step, bool) or not isinstance(step, (int, float)) or not math.isfinite(step) or step <= 0:
            raise ValueError(f"{name} must be a positive finite number")
        normalized[name] = float(step)
    return normalized


_BSR_CAPACITY_AUTO = "auto"
_BSR_CAPACITY_REUSE = "reuse"

_BSR_CONSTRUCTION_AUTO = "auto"
_BSR_CONSTRUCTION_TRIPLETS = "triplets"
_BSR_CONSTRUCTION_ROW_COMPRESS = "row_compress"

_BSR_CONSTRUCTION_MAPPED = "mapped"
_BSR_CONSTRUCTION_MAPPED_ATOMIC = "mapped_atomic"
_fem_bsr_triplet_maps = weakref.WeakKeyDictionary()


@contextmanager
def _persistent_allocation_scope(device, capturing):
    """Allocate retained FEM state outside a live CUDA graph."""
    # CUDA capture pause/resume and conditional graph nodes share the same
    # CUDA Toolkit and driver 12.4 requirement.
    can_pause_capture = capturing and is_conditional_graph_supported()
    if can_pause_capture:
        paused_graph = capture_pause(device=device)
        try:
            yield
        finally:
            capture_resume(paused_graph, device=device)
    else:
        with det_buffer_allocation_scope(device, capturing):
            yield


def _bsr_values_as_3d_array(values: wp.array, block_shape: tuple[int, int]) -> wp.array:
    return wp.array(
        ptr=values.ptr,
        capacity=values.capacity,
        device=values.device,
        dtype=type_scalar_type(values.dtype),
        shape=(values.shape[0], *block_shape),
        grad=None if values.grad is None else _bsr_values_as_3d_array(values.grad, block_shape),
    )


def _normalize_fem_bsr_options(bsr_options: dict[str, Any] | None) -> tuple[dict[str, Any], str, str]:
    sparse_options = dict(bsr_options or {})

    capacity = sparse_options.pop("capacity", _BSR_CAPACITY_AUTO)
    if capacity not in (_BSR_CAPACITY_AUTO, _BSR_CAPACITY_REUSE):
        raise ValueError(
            f"Unsupported BSR capacity policy: {capacity}. Expected '{_BSR_CAPACITY_AUTO}' or '{_BSR_CAPACITY_REUSE}'"
        )

    construction = sparse_options.pop("construction", _BSR_CONSTRUCTION_TRIPLETS)
    supported_construction = (
        _BSR_CONSTRUCTION_AUTO,
        _BSR_CONSTRUCTION_TRIPLETS,
        _BSR_CONSTRUCTION_ROW_COMPRESS,
        _BSR_CONSTRUCTION_MAPPED,
        _BSR_CONSTRUCTION_MAPPED_ATOMIC,
    )
    if construction not in supported_construction:
        raise ValueError(
            f"Unsupported BSR construction policy: {construction}. Expected '{_BSR_CONSTRUCTION_AUTO}', "
            f"'{_BSR_CONSTRUCTION_TRIPLETS}', '{_BSR_CONSTRUCTION_ROW_COMPRESS}', "
            f"'{_BSR_CONSTRUCTION_MAPPED}', or '{_BSR_CONSTRUCTION_MAPPED_ATOMIC}'"
        )

    if "inplace" in sparse_options:
        raise ValueError(
            "fem.integrate() and fem.interpolate() choose bsr_compress(inplace=...) from output values "
            "gradient requirements; use bsr_options['construction'] to select row compression"
        )

    return sparse_options, capacity, construction


def _require_bsr_capacity(bsr: BsrMatrix, nnz: int, operation: str):
    if bsr.columns.size < nnz or bsr.values.size < nnz:
        raise RuntimeError(
            f"{operation} with bsr_options['capacity']='reuse' requires existing BSR storage for at least "
            f"{nnz} blocks, got columns={bsr.columns.size} and values={bsr.values.size}"
        )


def _resolve_path(func, node):
    """
    Resolves variable and path from ast node/attribute (adapted from warp._src.codegen)
    """

    modules = []

    while isinstance(node, ast.Attribute):
        modules.append(node.attr)
        node = node.value

    if isinstance(node, ast.Name):
        modules.append(node.id)

    # reverse list since ast presents it backward order
    path = [*reversed(modules)]

    if len(path) == 0:
        return None, path

    expr = resolve_closure_or_global(func, path[0])

    for name in path[1:]:
        if expr is not None:
            expr = getattr(expr, name, None)

    return expr, path


class IntegrandVisitor(ast.NodeTransformer):
    class FieldInfo(NamedTuple):
        field: FieldLike
        abstract_type: type
        concrete_type: type
        root_arg_name: str
        local_arg_name: str

    def __init__(
        self,
        integrand: Integrand,
        field_info: dict[str, FieldInfo],
    ):
        self._integrand = integrand
        self._field_symbols = field_info.copy()
        self._field_nodes = {}
        self._field_arg_annotation_nodes = {}

    @staticmethod
    def _build_field_info(integrand: Integrand, field_args: dict[str, FieldLike]):
        def get_concrete_type(field: FieldLike | Domain):
            if isinstance(field, FieldLike):
                return field.ElementEvalArg
            elif isinstance(field, GeometryDomain):
                return field.DomainArg
            return field.ElementArg

        return {
            name: IntegrandVisitor.FieldInfo(
                field=field,
                abstract_type=integrand.argspec.annotations[name],
                concrete_type=get_concrete_type(field),
                root_arg_name=name,
                local_arg_name=name,
            )
            for name, field in field_args.items()
        }

    def _get_field_info(self, node: ast.expr):
        field_info = self._field_nodes.get(node)
        if field_info is None and isinstance(node, ast.Name):
            field_info = self._field_symbols.get(node.id)

        return field_info

    def visit_Call(self, call: ast.Call):
        call = self.generic_visit(call)

        callee = getattr(call.func, "id", None)
        if callee in self._field_symbols:
            # Shortcut for evaluating fields as f(x...)
            field_info = self._field_symbols[callee]

            # Replace with default call operator
            default_operator = field_info.abstract_type.call_operator

            self._process_operator_call(call, callee, default_operator, field_info)

            return call

        func, _ = _resolve_path(self._integrand.func, call.func)

        if isinstance(func, Operator) and len(call.args) > 0:
            # Evaluating operators as op(field, x, ...)
            field_info = self._get_field_info(call.args[0])
            if field_info is not None:
                replacement = self._process_operator_call(call, func, func, field_info)
                if replacement is not None:
                    return replacement

                if func.field_result:
                    try:
                        res = func.field_result(field_info.field)
                    except (AttributeError, NotImplementedError) as e:
                        raise TypeError(
                            f"Operator `{func.func.__name__}` is not defined for {field_info.abstract_type.__name__} {field_info.field.name}"
                        ) from e

                    self._field_nodes[call] = IntegrandVisitor.FieldInfo(
                        field=res[0],
                        abstract_type=res[1],
                        concrete_type=res[2],
                        local_arg_name=field_info.local_arg_name,
                        root_arg_name=f"{field_info.root_arg_name}.{func.name}",
                    )

        if isinstance(func, Integrand):
            callee_field_args = self._get_callee_field_args(func, call.args)
            self._process_integrand_call(call, func, callee_field_args)

        # print(ast.dump(call, indent=4))

        return call

    def visit_Assign(self, node: ast.Assign):
        node = self.generic_visit(node)

        # Check if we're assigning a field
        src_field_info = self._get_field_info(node.value)
        if src_field_info is not None:
            if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                raise NotImplementedError("warp.fem Fields and Domains may only be assigned to simple variables")

            self._field_symbols[node.targets[0].id] = src_field_info

        return node

    def visit_FunctionDef(self, node: ast.FunctionDef):
        # record field arg annotation nodes
        for arg in node.args.args:
            self._field_arg_annotation_nodes[arg.arg] = arg.annotation

        return self.generic_visit(node)

    def _get_callee_field_args(self, callee: Integrand, args: list[ast.AST]):
        # Get field types for call site arguments
        call_site_field_args: list[IntegrandVisitor.FieldInfo] = []
        for arg in args:
            field_info = self._get_field_info(arg)
            if field_info is not None:
                call_site_field_args.append(field_info)

        call_site_field_args.reverse()

        # Pass to callee in same order
        callee_field_args = {}
        for arg in callee.argspec.args:
            arg_type = callee.argspec.annotations[arg]
            if arg_type in (Field, Domain):
                passed_field_info = call_site_field_args.pop()
                if passed_field_info.abstract_type != arg_type:
                    raise TypeError(
                        f"Attempting to pass a {passed_field_info.abstract_type.__name__} to argument '{arg}' of '{callee.name}' expecting a {arg_type.__name__}"
                    )
                callee_field_args[arg] = IntegrandVisitor.FieldInfo(
                    field=passed_field_info.field,
                    abstract_type=passed_field_info.abstract_type,
                    concrete_type=passed_field_info.concrete_type,
                    local_arg_name=arg,
                    root_arg_name=passed_field_info.root_arg_name,
                )

        return callee_field_args


class IntegrandOperatorParser(IntegrandVisitor):
    def __init__(self, integrand: Integrand, field_info: dict[str, IntegrandVisitor.FieldInfo], callback: Callable):
        super().__init__(integrand, field_info)
        self._operator_callback = callback

    def _process_operator_call(
        self, call: ast.Call, callee: str | Operator, operator: Operator, field_info: IntegrandVisitor.FieldInfo
    ):
        self._operator_callback(field_info, operator)

    def _process_integrand_call(
        self, call: ast.Call, callee: Integrand, callee_field_args: dict[str, IntegrandVisitor.FieldInfo]
    ):
        callee_field_args = self._get_callee_field_args(callee, call.args)
        callee_parser = IntegrandOperatorParser(callee, callee_field_args, callback=self._operator_callback)
        callee_parser._apply()

    def _apply(self):
        source = textwrap.dedent(inspect.getsource(self._integrand.func))
        tree = ast.parse(source)
        self.visit(tree)

    @staticmethod
    def apply(
        integrand: Integrand, field_args: dict[str, FieldLike], operator_callback: Callable | None = None
    ) -> wp.Function:
        field_info = IntegrandVisitor._build_field_info(integrand, field_args)
        IntegrandOperatorParser(integrand, field_info, callback=operator_callback)._apply()


class IntegrandTransformer(IntegrandVisitor):
    def _process_operator_call(
        self, call: ast.Call, callee: str | Operator, operator: Operator, field_info: IntegrandVisitor.FieldInfo
    ):
        field = field_info.field

        try:
            # Retrieve the function pointer corresponding to the operator implementation for the field type
            pointer = operator.resolver(field)
        except (AttributeError, NotImplementedError) as e:
            raise TypeError(
                f"Operator `{operator.func.__name__}` is not defined for {field_info.abstract_type.__name__} {field.name}"
            ) from e

        # Type-returning operator (e.g. scalar_type): replace the call node with a type reference
        if isinstance(pointer, type):
            if pointer == wp.float64:
                return ast.Attribute(value=ast.Name(id="wp", ctx=ast.Load()), attr="float64", ctx=ast.Load())
            if pointer == wp.float32 or pointer == float:
                return ast.Name(id="float", ctx=ast.Load())
            raise TypeError(f"Operator `{operator.func.__name__}` returned unrecognized type {pointer}")

        if not isinstance(pointer, wp.Function):
            raise TypeError(
                f"Operator `{operator.func.__name__}` is not defined for {field_info.abstract_type.__name__} {field.name}"
            )

        # Save the pointer as an attribute than can be accessed from the calling scope
        # (use the annotation node of the argument this field is constructed from)
        callee_node = self._field_arg_annotation_nodes[field_info.local_arg_name]
        setattr(self._field_symbols[field_info.local_arg_name].abstract_type, pointer.key, pointer)
        call.func = ast.Attribute(value=callee_node, attr=pointer.key, ctx=ast.Load())

        # For shortcut default operator syntax, insert callee as first argument
        if not isinstance(callee, Operator):
            call.args = [ast.Name(id=callee, ctx=ast.Load()), *call.args]

        # replace first argument with selected attribute
        if operator.attr:
            call.args[0] = ast.Attribute(value=call.args[0], attr=operator.attr)

        return None

    def _process_integrand_call(
        self, call: ast.Call, callee: Integrand, callee_field_args: dict[str, IntegrandVisitor.FieldInfo]
    ):
        callee_field_args = self._get_callee_field_args(callee, call.args)
        transformer = IntegrandTransformer(callee, callee_field_args)
        key = transformer._apply(sample_type=self._sample_type).key
        call.func = ast.Attribute(
            value=call.func,
            attr=key,
            ctx=ast.Load(),
        )

    def _apply(self, sample_type=None) -> wp.Function:
        self._sample_type = sample_type
        # Transform field evaluation calls
        field_info = self._field_symbols

        # Specialize field argument types
        argspec = self._integrand.argspec
        annotations = argspec.annotations | {name: f.concrete_type for name, f in field_info.items()}

        # Substitute Sample type with geometry-specific SampleType when needed
        if sample_type is not None and sample_type is not Sample:
            for name, ann in list(annotations.items()):
                if ann is Sample:
                    annotations[name] = sample_type

        suffix = "_".join([f.field.name for f in field_info.values()])
        if sample_type is not None and sample_type is not Sample:
            suffix += f"_{getattr(sample_type, 'key', id(sample_type))}"
        func = cache.get_integrand_function(
            integrand=self._integrand,
            suffix=suffix,
            annotations=annotations,
            code_transformers=[self],
        )

        # func = self._integrand.module.functions[func.key] #no longer needed?
        setattr(self._integrand, func.key, func)

        return func

    @staticmethod
    def apply(integrand: Integrand, field_args: dict[str, FieldLike], sample_type=None) -> wp.Function:
        field_info = IntegrandVisitor._build_field_info(integrand, field_args)
        return IntegrandTransformer(integrand, field_info)._apply(sample_type=sample_type)


class IntegrandArguments(NamedTuple):
    field_args: dict[str, FieldLike | GeometryDomain]
    value_args: dict[str, Any]
    domain_name: str
    sample_name: str
    test_name: str
    trial_name: str
    test: TestField | None
    trial: TrialField | None


def _parse_integrand_arguments(
    integrand: Integrand,
    fields: dict[str, FieldLike],
):
    # parse argument types
    field_args = {}
    value_args = {}

    domain_name = None
    sample_name = None
    test_name = None
    trial_name = None
    test = None
    trial = None

    argspec = integrand.argspec
    for arg, arg_type in argspec.annotations.items():
        if arg_type == Field:
            try:
                field = fields[arg]
            except KeyError as err:
                raise ValueError(f"Missing field for argument '{arg}' of integrand '{integrand.name}'") from err

            if isinstance(field, TestField):
                if test_name is not None:
                    raise ValueError(f"More than one test field argument: '{test_name}' and '{arg}'")
                test_name = arg
                test = field
            elif isinstance(field, TrialField):
                if trial_name is not None:
                    raise ValueError(f"More than one trial field argument: '{trial_name}' and '{arg}'")
                trial_name = arg
                trial = field
            elif isinstance(field, BoundField):
                if field.test is not None:
                    if test_name is not None:
                        raise ValueError(f"More than one test field argument: '{test_name}' and '{arg}'")
                    test_name = arg
                    test = field.test
                if field.trial is not None:
                    if trial_name is not None:
                        raise ValueError(f"More than one trial field argument: '{trial_name}' and '{arg}'")
                    trial_name = arg
                    trial = field.trial
            elif not isinstance(field, FieldLike):
                raise ValueError(f"Passed field argument '{arg}' is not a proper Field")

            field_args[arg] = field
            continue

        if arg in fields:
            raise ValueError(
                f"Cannot pass a field argument to '{arg}' of '{integrand.name}' which is not of type 'Field'"
            )

        if arg_type == Domain:
            if domain_name is not None:
                raise SyntaxError(f"Integrand '{integrand.name}' must have at most one argument of type Domain")
            domain_name = arg
        elif arg_type == Sample:
            if sample_name is not None:
                raise SyntaxError(f"Integrand '{integrand.name}' must have at most one argument of type Sample")
            sample_name = arg
        else:
            value_args[arg] = arg_type

    return IntegrandArguments(field_args, value_args, domain_name, sample_name, test_name, trial_name, test, trial)


def _check_field_compat(integrand: Integrand, arguments: IntegrandArguments, domain: GeometryDomain):
    # Check field compatibility
    for name, field in arguments.field_args.items():
        if isinstance(field, GeometryField) and domain is not None:
            if field.geometry != domain.geometry:
                raise ValueError(f"Field '{name}' must be defined on the same geometry as the integration domain")
            if field.element_kind != domain.element_kind:
                raise ValueError(
                    f"Field '{name}' is not defined on the same kind of elements (cells or sides) as the integration domain. Maybe a forgotten `.trace()`?"
                )


def _find_integrand_operators(integrand: Integrand, field_args: dict[str, FieldLike]):
    if integrand.operators is None:
        # Integrands operator dictionary does not depend on concrete field type,
        # so only needs to be built once per integrand

        operators = {}

        def operator_callback(field: IntegrandVisitor.FieldInfo, op: Operator):
            if field.root_arg_name in operators:
                operators[field.root_arg_name].add(op)
            else:
                operators[field.root_arg_name] = {op}

        IntegrandOperatorParser.apply(integrand, field_args, operator_callback=operator_callback)

        integrand.operators = operators


def _check_local_directions(
    integrand: Integrand,
    arguments: IntegrandArguments,
    test: LocalTestField,
    trial: LocalTrialField | None,
) -> tuple[int, int]:
    """Fix the local layouts of dispatched directions and return their test and trial component counts."""
    # Notifying the local fields again with the same operators later leaves their layouts unchanged
    test.notify_operator_usage(integrand.operators.get(arguments.test_name, set()))
    test_count = test.TAYLOR_DOF_COUNT * test.value_dof_count
    trial_count = 0
    if trial is not None:
        trial.notify_operator_usage(integrand.operators.get(arguments.trial_name, set()))
        trial_count = trial.TAYLOR_DOF_COUNT * trial.value_dof_count
    if (trial_count if trial is not None else test_count) == 0:
        raise ValueError(f"{integrand.name}: the energy does not evaluate its bound test or trial directions")
    return test_count, trial_count


def _make_batched_jet_layout(
    arguments: IntegrandArguments,
    test: LocalTestField,
    trial: LocalTrialField | None,
    test_count: int,
    trial_count: int,
) -> _JetLayout:
    """Assign one jet direction to each local component of the dispatched test and trial fields."""
    if trial is None:
        return _JetLayout(width=test_count, test_offset=0, trial_offset=0, batched=True)
    # The same local functions perturbing the same binding are a single set of directions
    shared = arguments.test_name == arguments.trial_name and test.space == trial.space
    width, trial_offset = (test_count, 0) if shared else (test_count + trial_count, test_count)
    return _JetLayout(width=width, test_offset=0, trial_offset=trial_offset, shared=shared, batched=True)


def _check_jet_operators(integrand: Integrand, field_args: dict[str, FieldLike]):
    for name, field in field_args.items():
        if not isinstance(field, BoundField):
            continue
        for op in integrand.operators.get(name, ()):
            try:
                pointer = op.resolver(field)
            except (AttributeError, NotImplementedError):
                # Not a field evaluation; leave the error, if any, to kernel generation
                continue
            if pointer is None:
                raise NotImplementedError(
                    f"{integrand.name}: operator `{op.func.__name__}` on bound field '{name}' cannot be evaluated "
                    "as a jet. Residuals support scalar, vec2, vec3, mat22, mat33, mat23, and mat32 values; "
                    "tangents support scalar, vec2, and vec3 values only."
                )


def _check_domain_operators(integrand: Integrand, domain: GeometryDomain, domain_argument_name: str, device):
    domain_operators = integrand.operators.get(domain_argument_name, ())
    if (
        operator.lookup in domain_operators or operator.partition_lookup in domain_operators
    ) and not domain.supports_lookup(device):
        log_warning(
            f"{integrand.name}: using lookup() operator on a '{domain.geometry.name}.{domain.element_kind.name}' domain that does not support it. "
            "If relevant, check that the geometry's BVH has been built for this device (see `Geometry.build_bvh()`, `Geometry.update_bvh()`)."
        )


def _notify_operator_usage(
    integrand: Integrand,
    field_args: dict[str, FieldLike],
):
    for arg, field in field_args.items():
        field.notify_operator_usage(integrand.operators.get(arg, set()))


def _gen_field_struct(field_args: dict[str, FieldLike]):
    class Fields:
        pass

    annotations = get_annotations(Fields)

    for name, arg in field_args.items():
        if isinstance(arg, GeometryDomain):
            continue
        setattr(Fields, name, arg.EvalArg())
        annotations[name] = arg.EvalArg

    try:
        Fields.__annotations__ = annotations
    except AttributeError:
        Fields.__dict__.__annotations__ = annotations

    suffix = "_".join([f"{name}_{arg_struct.cls.__qualname__}" for name, arg_struct in annotations.items()])

    return cache.get_struct(Fields, suffix=suffix)


def _get_trial_arg():
    pass


def _get_test_arg():
    pass


class PassFieldArgsToIntegrand(ast.NodeTransformer):
    def __init__(
        self,
        arg_names: list[str],
        parsed_args: IntegrandArguments,
        integrand_func: wp.Function,
        func_name: str = "integrand_func",
        fields_var_name: str = "fields",
        values_var_name: str = "values",
        domain_var_name: str = "domain_arg",
        domain_index_var_name: str = "domain_index_arg",
        sample_var_name: str = "sample",
        field_wrappers_attr: str = "_field_wrappers",
    ):
        self._arg_names = arg_names
        self._field_args = parsed_args.field_args
        self._value_args = parsed_args.value_args
        self._domain_name = parsed_args.domain_name
        self._sample_name = parsed_args.sample_name
        self._test_name = parsed_args.test_name
        self._trial_name = parsed_args.trial_name
        self._func_name = func_name
        self._fields_var_name = fields_var_name
        self._values_var_name = values_var_name
        self._domain_var_name = domain_var_name
        self._domain_index_var_name = domain_index_var_name
        self._sample_var_name = sample_var_name

        self._field_wrappers_attr = field_wrappers_attr
        self._register_integrand_field_wrappers(integrand_func, parsed_args.field_args)

    class _FieldWrappers:
        pass

    def _register_integrand_field_wrappers(self, integrand_func: wp.Function, fields: dict[str, FieldLike]):
        # Mechanism to pass the geometry argument only once to the root kernel
        # Field wrappers are used to forward it to all fields in nested integrand calls
        field_wrappers = PassFieldArgsToIntegrand._FieldWrappers()
        for name, field in fields.items():
            if isinstance(field, FieldLike):
                setattr(field_wrappers, name, field.ElementEvalArg)
            elif isinstance(field, GeometryDomain):
                setattr(field_wrappers, name, field.DomainArg)
        setattr(integrand_func, self._field_wrappers_attr, field_wrappers)

    def _emit_field_wrapper_call(self, field_name, *data_arguments):
        return ast.Call(
            func=ast.Attribute(
                value=ast.Attribute(
                    value=ast.Name(id=self._func_name, ctx=ast.Load()),
                    attr=self._field_wrappers_attr,
                    ctx=ast.Load(),
                ),
                attr=field_name,
                ctx=ast.Load(),
            ),
            args=[
                ast.Name(id=self._domain_var_name, ctx=ast.Load()),
                *data_arguments,
            ],
            keywords=[],
        )

    def visit_Call(self, call: ast.Call):
        call = self.generic_visit(call)

        callee = getattr(call.func, "id", None)

        if callee == self._func_name:
            # Replace function arguments with our generated structs
            call.args.clear()
            for arg in self._arg_names:
                if arg == self._domain_name:
                    call.args.append(
                        self._emit_field_wrapper_call(
                            arg,
                            ast.Name(id=self._domain_index_var_name, ctx=ast.Load()),
                        )
                    )

                elif arg == self._sample_name:
                    call.args.append(
                        ast.Name(id=self._sample_var_name, ctx=ast.Load()),
                    )
                elif arg in self._field_args:
                    call.args.append(
                        self._emit_field_wrapper_call(
                            arg,
                            ast.Attribute(
                                value=ast.Name(id=self._fields_var_name, ctx=ast.Load()),
                                attr=arg,
                                ctx=ast.Load(),
                            ),
                        )
                    )
                elif arg in self._value_args:
                    call.args.append(
                        ast.Attribute(
                            value=ast.Name(id=self._values_var_name, ctx=ast.Load()),
                            attr=arg,
                            ctx=ast.Load(),
                        )
                    )
                else:
                    raise RuntimeError(f"Unhandled argument {arg}")
            # print(ast.dump(call, indent=4))
        elif callee == _get_test_arg.__name__:
            # print(ast.dump(call, indent=4))
            call = ast.Attribute(
                value=ast.Name(id=self._fields_var_name, ctx=ast.Load()),
                attr=self._test_name,
                ctx=ast.Load(),
            )
            if isinstance(self._field_args[self._test_name], BoundField):
                call = ast.Attribute(value=call, attr="test", ctx=ast.Load())
        elif callee == _get_trial_arg.__name__:
            # print(ast.dump(call, indent=4))
            call = ast.Attribute(
                value=ast.Name(id=self._fields_var_name, ctx=ast.Load()),
                attr=self._trial_name,
                ctx=ast.Load(),
            )
            if isinstance(self._field_args[self._trial_name], BoundField):
                call = ast.Attribute(value=call, attr="trial", ctx=ast.Load())

        return call


def _set_fd_coefficients(fields, test_coeff, trial_coeff):
    """Marker expanded into bound-field assignments during code generation."""
    raise RuntimeError("Finite-difference coefficient marker must be expanded")


def _fill_fd_caches(fields, domain_arg, sample, fillers):
    """Marker expanded into bound-field current-value cache fills during code generation."""
    raise RuntimeError("Finite-difference cache marker must be expanded")


class _SetFiniteDifferenceCoefficients(ast.NodeTransformer):
    def __init__(self, field_names: tuple[str, ...]):
        self.field_names = field_names

    def visit_Expr(self, node: ast.Expr):
        call = node.value
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            return self.generic_visit(node)
        if call.func.id == _fill_fd_caches.__name__:
            # fields.<name> = fillers.<name>(domain_arg, fields.<name>, sample)
            fields, domain_arg, sample, fillers = call.args
            return [
                ast.Assign(
                    targets=[ast.Attribute(value=fields, attr=name, ctx=ast.Store())],
                    value=ast.Call(
                        func=ast.Attribute(value=fillers, attr=name, ctx=ast.Load()),
                        args=[domain_arg, ast.Attribute(value=fields, attr=name, ctx=ast.Load()), sample],
                        keywords=[],
                    ),
                )
                for name in self.field_names
            ]
        if call.func.id != _set_fd_coefficients.__name__:
            return self.generic_visit(node)

        return [
            ast.Assign(
                targets=[
                    ast.Attribute(
                        value=ast.Attribute(
                            value=ast.Name(id="perturbed_fields", ctx=ast.Load()), attr=name, ctx=ast.Load()
                        ),
                        attr=coeff_name,
                        ctx=ast.Store(),
                    )
                ],
                value=coeff_value,
            )
            for name in self.field_names
            for coeff_name, coeff_value in (("test_coeff", call.args[1]), ("trial_coeff", call.args[2]))
        ]


class _PassDifferentiatedIntegrandToKernel(PassFieldArgsToIntegrand):
    def visit_Call(self, call: ast.Call):
        if isinstance(call.func, ast.Name) and call.func.id == self._func_name:
            call.args = [
                ast.Name(id=self._sample_var_name, ctx=ast.Load()),
                ast.Name(id=self._domain_var_name, ctx=ast.Load()),
                ast.Name(id=self._domain_index_var_name, ctx=ast.Load()),
                ast.Name(id=self._fields_var_name, ctx=ast.Load()),
                ast.Name(id=self._values_var_name, ctx=ast.Load()),
            ]
            return call
        return super().visit_Call(call)


def _make_finite_difference_integrand(
    integrand: Integrand,
    integrand_func: wp.Function,
    arguments: IntegrandArguments,
    domain: GeometryDomain,
    FieldStruct: Struct,
    ValueStruct: Struct,
):
    bound_names = tuple(name for name, field in arguments.field_args.items() if isinstance(field, BoundField))
    transformers = [
        _SetFiniteDifferenceCoefficients(bound_names),
        PassFieldArgsToIntegrand(
            arg_names=integrand.argspec.args,
            parsed_args=arguments,
            integrand_func=integrand_func,
            fields_var_name="perturbed_fields",
        ),
    ]
    suffix = (
        integrand.name,
        tuple((name, field.name) for name, field in arguments.field_args.items()),
        "finite_difference",
        arguments.trial is not None,
        domain.name,
    )
    SampleType = domain.geometry.sample_type
    ScalarType = domain.geometry.scalar_type

    # Field values are evaluated once per sample and shared by the perturbed energy evaluations
    cache_fillers = SimpleNamespace(**{name: arguments.field_args[name].fill_cache for name in bound_names})

    if arguments.trial is None:

        @cache.dynamic_func(suffix=suffix, code_transformers=transformers)
        def finite_difference_integrand(
            sample: SampleType,
            domain_arg: domain.ElementArg,
            domain_index_arg: domain.ElementIndexArg,
            fields: FieldStruct,
            values: ValueStruct,
        ):
            perturbed_fields = fields
            _fill_fd_caches(perturbed_fields, domain_arg, sample, cache_fillers)
            _set_fd_coefficients(perturbed_fields, values._fd_test_step, ScalarType(0.0))
            positive = integrand_func(sample, perturbed_fields, values)
            _set_fd_coefficients(perturbed_fields, -values._fd_test_step, ScalarType(0.0))
            negative = integrand_func(sample, perturbed_fields, values)
            return (positive - negative) / (ScalarType(2.0) * values._fd_test_step)
    else:

        @cache.dynamic_func(suffix=suffix, code_transformers=transformers)
        def finite_difference_integrand(
            sample: SampleType,
            domain_arg: domain.ElementArg,
            domain_index_arg: domain.ElementIndexArg,
            fields: FieldStruct,
            values: ValueStruct,
        ):
            perturbed_fields = fields
            _fill_fd_caches(perturbed_fields, domain_arg, sample, cache_fillers)
            _set_fd_coefficients(perturbed_fields, values._fd_test_step, values._fd_trial_step)
            pp = integrand_func(sample, perturbed_fields, values)
            _set_fd_coefficients(perturbed_fields, values._fd_test_step, -values._fd_trial_step)
            plus_minus = integrand_func(sample, perturbed_fields, values)
            _set_fd_coefficients(perturbed_fields, -values._fd_test_step, values._fd_trial_step)
            minus_plus = integrand_func(sample, perturbed_fields, values)
            _set_fd_coefficients(perturbed_fields, -values._fd_test_step, -values._fd_trial_step)
            nn = integrand_func(sample, perturbed_fields, values)
            return (pp - plus_minus - minus_plus + nn) / (
                ScalarType(4.0) * values._fd_test_step * values._fd_trial_step
            )

    return finite_difference_integrand


class _RenameBindingPlaceholders(ast.NodeTransformer):
    """Replace the ``_rof_test`` and ``_rof_trial`` placeholder members of a field struct by binding names."""

    def __init__(self, test_name: str, trial_name: str):
        self.names = {"_rof_test": test_name, "_rof_trial": trial_name}

    def visit_Attribute(self, node: ast.Attribute):
        self.generic_visit(node)
        if node.attr in self.names:
            node.attr = self.names[node.attr]
        return node


def _clear_array_gradients(value: ctypes.Structure) -> bool:
    """Zero the gradient pointer of every array embedded in a ctypes struct; return whether any was set."""
    if isinstance(value, array_t):
        had_gradient = value.grad != 0
        value.grad = 0
        return had_gradient
    cleared = False
    for name, field_type in value._fields_:
        if issubclass(field_type, ctypes.Structure):
            cleared |= _clear_array_gradients(getattr(value, name))
    return cleared


def _without_array_gradients(value: Any) -> Any:
    """Return a copy of a struct argument whose arrays have no gradient buffers, or ``value`` if it has none.

    The reverse sweep that reverse-over-forward tangents run inside the kernel has no adjoint buffers for array
    arguments, so Warp accumulates array adjoints into the arrays' own ``grad`` buffers. The tangent does not
    depend on those adjoints, so the kernel gets arrays without gradients and leaves the user's gradients untouched.
    """
    if not isinstance(value, StructInstance):
        return value
    copy = value._cls()
    copy.assign(value)
    return copy if _clear_array_gradients(copy._ctype) else value


def _make_reverse_over_forward_integrand(
    integrand: Integrand,
    integrand_func: wp.Function,
    arguments: IntegrandArguments,
    domain: GeometryDomain,
    FieldStruct: Struct,
    ValueStruct: Struct,
    batched: bool,
):
    """Return a function giving the tangent of an energy at a quadrature point.

    Under generic assembly, it returns the single entry for the sample's test and trial degrees of freedom,
    differentiating in reverse w.r.t. one scalar coefficient. Under dispatch assembly (``batched``), it returns
    the ``test_count x trial_count`` local tangent block, as described below.

    For each local trial component ``j``, the energy is evaluated over width-1 jets whose derivative follows
    that component, giving the directional derivative ``D_j(a)`` of the energy at ``current + sum_i a[i] * test_i``.
    Differentiating ``D_j`` in reverse with :func:`wp.grad` w.r.t. the coefficients ``a``, at ``a = 0``, gives
    column ``j`` of the tangent block for all local test components at once.
    """
    # Argument parsing allows a single binding with a test direction and a single one with a trial direction
    test_binding = arguments.field_args[arguments.test_name]
    trial_binding = arguments.field_args[arguments.trial_name]
    SampleType = domain.geometry.sample_type
    ScalarType = domain.geometry.scalar_type
    rename = _RenameBindingPlaceholders(arguments.test_name, arguments.trial_name)

    suffix = (
        integrand.name,
        tuple((name, field.name) for name, field in arguments.field_args.items()),
        "reverse_over_forward",
        domain.name,
    )

    @cache.dynamic_func(
        suffix=suffix,
        code_transformers=[
            PassFieldArgsToIntegrand(
                arg_names=integrand.argspec.args,
                parsed_args=arguments,
                integrand_func=integrand_func,
            )
        ],
    )
    def directional_derivative(
        sample: SampleType,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        fields: FieldStruct,
        values: ValueStruct,
    ):
        # Derivative coefficient of the width-1 energy jet: the energy's variation along the trial component
        return integrand_func(sample, fields, values).grad[0]

    if not batched:
        # Field and direction values are gathered once per sample, outside the differentiated function
        bound_names = tuple(name for name, field in arguments.field_args.items() if isinstance(field, BoundField))
        cache_fillers = SimpleNamespace(**{name: arguments.field_args[name].fill_cache for name in bound_names})

        @cache.dynamic_func(
            suffix=suffix,
            code_transformers=[_SetFiniteDifferenceCoefficients(bound_names), rename],
        )
        def pair_integrand(
            sample: SampleType,
            domain_arg: domain.ElementArg,
            domain_index_arg: domain.ElementIndexArg,
            fields: FieldStruct,
            values: ValueStruct,
        ):
            seeded_fields = fields
            _fill_fd_caches(seeded_fields, domain_arg, sample, cache_fillers)
            seeded_fields._rof_test.test_coeff = ScalarType(0.0)
            _adj_sample, _adj_domain, _adj_domain_index, adj_fields, _adj_values = wp.grad(directional_derivative)(
                sample, domain_arg, domain_index_arg, seeded_fields, values
            )
            return adj_fields._rof_test.test_coeff

        return pair_integrand

    test_count = test_binding.test_direction_count
    trial_count = trial_binding.trial_direction_count
    CoefficientsType = test_binding.EvalArg.vars["a"].type
    TangentType = cache.cached_mat_type(shape=(test_count, trial_count), dtype=ScalarType)

    @cache.dynamic_func(suffix=suffix, code_transformers=[rename])
    def reverse_over_forward_integrand(
        sample: SampleType,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        fields: FieldStruct,
        values: ValueStruct,
    ):
        tangent = TangentType()
        for trial_dof in range(trial_count):
            seeded_fields = fields
            seeded_fields._rof_trial.trial_index = trial_dof
            seeded_fields._rof_test.a = CoefficientsType()
            _adj_sample, _adj_domain, _adj_domain_index, adj_fields, _adj_values = wp.grad(directional_derivative)(
                sample, domain_arg, domain_index_arg, seeded_fields, values
            )
            column = adj_fields._rof_test.a
            for test_dof in range(test_count):
                tangent[test_dof, trial_dof] = ScalarType(column[test_dof])
        return tangent

    return reverse_over_forward_integrand


def _make_jet_integrand(
    integrand: Integrand,
    integrand_func: wp.Function,
    arguments: IntegrandArguments,
    domain: GeometryDomain,
    FieldStruct: Struct,
    ValueStruct: Struct,
    batched: bool,
):
    transformers = [
        PassFieldArgsToIntegrand(
            arg_names=integrand.argspec.args,
            parsed_args=arguments,
            integrand_func=integrand_func,
        ),
    ]
    suffix = (
        integrand.name,
        tuple((name, field.name) for name, field in arguments.field_args.items()),
        "jets",
        arguments.trial is not None,
        batched,
        domain.name,
    )
    SampleType = domain.geometry.sample_type

    # Batched integrands return every derivative; per-pair ones the single entry for the sample's directions
    if arguments.trial is None:

        @cache.dynamic_func(suffix=suffix, code_transformers=transformers)
        def jet_integrand(
            sample: SampleType,
            domain_arg: domain.ElementArg,
            domain_index_arg: domain.ElementIndexArg,
            fields: FieldStruct,
            values: ValueStruct,
        ):
            if wp.static(batched):
                return integrand_func(sample, fields, values).grad
            else:
                return integrand_func(sample, fields, values).grad[0]
    else:

        @cache.dynamic_func(suffix=suffix, code_transformers=transformers)
        def jet_integrand(
            sample: SampleType,
            domain_arg: domain.ElementArg,
            domain_index_arg: domain.ElementIndexArg,
            fields: FieldStruct,
            values: ValueStruct,
        ):
            if wp.static(batched):
                return integrand_func(sample, fields, values).hess
            else:
                return integrand_func(sample, fields, values).hess[0, 1]

    return jet_integrand


_INTEGRATE_CONSTANT_TILE_SIZE = 256


def get_integrate_constant_kernel(
    integrand_func: wp.Function,
    domain: GeometryDomain,
    quadrature: Quadrature,
    FieldStruct: Struct,
    ValueStruct: Struct,
    accumulate_dtype,
    tile_size: int = _INTEGRATE_CONSTANT_TILE_SIZE,
):
    zero_element = type_zero_element(accumulate_dtype)
    SampleType = domain.geometry.sample_type

    def integrate_kernel_fn(
        qp_count: int,
        qp_arg: quadrature.Arg,
        qp_element_index_arg: quadrature.ElementIndexArg,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        fields: FieldStruct,
        values: ValueStruct,
        result: wp.array(dtype=accumulate_dtype),
    ):
        block_index, lane = wp.tid()
        qp_eval_index = block_index * tile_size + lane

        if qp_eval_index >= qp_count:
            domain_element_index, qp = NULL_ELEMENT_INDEX, 0
        else:
            domain_element_index, qp = quadrature.evaluation_point_element_index(qp_element_index_arg, qp_eval_index)

        if domain_element_index == NULL_ELEMENT_INDEX:
            element_index = NULL_ELEMENT_INDEX
        else:
            element_index = domain.element_index(domain_index_arg, domain_element_index)

        if element_index == NULL_ELEMENT_INDEX:
            val = zero_element()
        else:
            qp_coords = quadrature.point_coords(domain_arg, qp_arg, domain_element_index, element_index, qp)
            qp_weight = quadrature.point_weight(domain_arg, qp_arg, domain_element_index, element_index, qp)
            qp_index = quadrature.point_index(domain_arg, qp_arg, domain_element_index, element_index, qp)

            test_dof_index = NULL_DOF_INDEX
            trial_dof_index = NULL_DOF_INDEX

            sample = SampleType(element_index, qp_coords, qp_index, qp_weight, test_dof_index, trial_dof_index)
            vol = domain.element_measure(domain_arg, sample)

            val = accumulate_dtype(qp_weight * vol) * accumulate_dtype(integrand_func(sample, fields, values))

        tile_integral = wp.tile_sum(wp.tile(val))
        wp.tile_atomic_add(result, tile_integral, offset=0)

    return integrate_kernel_fn


def get_integrate_linear_kernel(
    integrand_func: wp.Function,
    domain: GeometryDomain,
    quadrature: Quadrature,
    FieldStruct: Struct,
    ValueStruct: Struct,
    test: TestField,
    output_dtype,
    accumulate_dtype,
):
    SampleType = domain.geometry.sample_type

    def integrate_kernel_fn(
        qp_arg: quadrature.Arg,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        test_arg: test.space_restriction.NodeArg,
        fields: FieldStruct,
        values: ValueStruct,
        result: wp.array2d(dtype=output_dtype),
    ):
        local_node_index, test_dof = wp.tid()
        node_index = test.space_restriction.node_partition_index(test_arg, local_node_index)
        if node_index == NULL_NODE_INDEX:
            return

        element_beg, element_end = test.space_restriction.node_element_range(test_arg, node_index)

        trial_dof_index = NULL_DOF_INDEX

        val_sum = accumulate_dtype(0.0)

        for n in range(element_beg, element_end):
            node_element_index = test.space_restriction.node_element_index(test_arg, n)
            element_index = domain.element_index(domain_index_arg, node_element_index.domain_element_index)

            test_dof_index = DofIndex(node_element_index.node_index_in_element, test_dof)

            qp_point_count = quadrature.point_count(
                domain_arg, qp_arg, node_element_index.domain_element_index, element_index
            )
            for k in range(qp_point_count):
                qp_index = quadrature.point_index(
                    domain_arg, qp_arg, node_element_index.domain_element_index, element_index, k
                )
                qp_coords = quadrature.point_coords(
                    domain_arg, qp_arg, node_element_index.domain_element_index, element_index, k
                )
                qp_weight = quadrature.point_weight(
                    domain_arg, qp_arg, node_element_index.domain_element_index, element_index, k
                )

                vol = domain.element_measure(domain_arg, make_free_sample(element_index, qp_coords))

                sample = SampleType(element_index, qp_coords, qp_index, qp_weight, test_dof_index, trial_dof_index)
                val = integrand_func(sample, fields, values)

                val_sum += accumulate_dtype(qp_weight * vol) * accumulate_dtype(val)

        result[node_index, test_dof] += output_dtype(val_sum)

    return integrate_kernel_fn


def get_integrate_linear_nodal_kernel(
    integrand_func: wp.Function,
    domain: GeometryDomain,
    FieldStruct: Struct,
    ValueStruct: Struct,
    test: TestField,
    output_dtype,
    accumulate_dtype,
):
    SampleType = domain.geometry.sample_type

    def integrate_kernel_fn(
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        test_restriction_arg: test.space_restriction.NodeArg,
        fields: FieldStruct,
        values: ValueStruct,
        result: wp.array2d(dtype=output_dtype),
    ):
        local_node_index, dof = wp.tid()

        partition_node_index = test.space_restriction.node_partition_index(test_restriction_arg, local_node_index)
        if partition_node_index == NULL_NODE_INDEX:
            return

        element_beg, element_end = test.space_restriction.node_element_range(test_restriction_arg, partition_node_index)

        test_topo_arg = _get_test_arg().topo_arg
        test_basis_arg = _get_test_arg().basis_arg
        trial_dof_index = NULL_DOF_INDEX

        val_sum = accumulate_dtype(0.0)

        for n in range(element_beg, element_end):
            node_element_index = test.space_restriction.node_element_index(test_restriction_arg, n)
            element_index = domain.element_index(domain_index_arg, node_element_index.domain_element_index)

            if n == element_beg:
                node_index = test.space.topology.element_node_index(
                    domain_arg, test_topo_arg, element_index, node_element_index.node_index_in_element
                )

            coords = test.space.basis.node_coords_in_element(
                domain_arg,
                test_topo_arg,
                test_basis_arg,
                element_index,
                node_element_index.node_index_in_element,
            )

            if coords[0] != OUTSIDE:
                node_weight = test.space.basis.node_quadrature_weight(
                    domain_arg,
                    test_topo_arg,
                    test_basis_arg,
                    element_index,
                    node_element_index.node_index_in_element,
                )

                test_dof_index = DofIndex(node_element_index.node_index_in_element, dof)

                sample = SampleType(
                    element_index,
                    coords,
                    node_index,
                    node_weight,
                    test_dof_index,
                    trial_dof_index,
                )
                vol = domain.element_measure(domain_arg, sample)
                val = integrand_func(sample, fields, values)

                val_sum += accumulate_dtype(node_weight * vol) * accumulate_dtype(val)

        result[partition_node_index, dof] += output_dtype(val_sum)

    return integrate_kernel_fn


def get_integrate_linear_local_kernel(
    integrand_func: wp.Function,
    domain: GeometryDomain,
    quadrature: Quadrature,
    FieldStruct: Struct,
    ValueStruct: Struct,
    test: LocalTestField,
):
    SampleType = domain.geometry.sample_type
    local_scalar_type = domain.geometry.scalar_type

    def integrate_kernel_fn(
        qp_arg: quadrature.Arg,
        qp_element_index_arg: quadrature.ElementIndexArg,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        fields: FieldStruct,
        values: ValueStruct,
        result: wp.array3d(dtype=local_scalar_type),
    ):
        qp_eval_index, taylor_dof, test_dof = wp.tid()
        domain_element_index, qp = quadrature.evaluation_point_element_index(qp_element_index_arg, qp_eval_index)

        if domain_element_index == NULL_ELEMENT_INDEX:
            return

        element_index = domain.element_index(domain_index_arg, domain_element_index)
        if element_index == NULL_ELEMENT_INDEX:
            return

        qp_coords = quadrature.point_coords(domain_arg, qp_arg, domain_element_index, element_index, qp)
        qp_weight = quadrature.point_weight(domain_arg, qp_arg, domain_element_index, element_index, qp)
        qp_index = quadrature.point_index(domain_arg, qp_arg, domain_element_index, element_index, qp)

        vol = domain.element_measure(domain_arg, make_free_sample(element_index, qp_coords))

        trial_dof_index = NULL_DOF_INDEX
        test_dof_index = DofIndex(taylor_dof, test_dof)

        sample = SampleType(element_index, qp_coords, qp_index, qp_weight, test_dof_index, trial_dof_index)
        val = integrand_func(sample, fields, values)
        result[qp_eval_index, taylor_dof, test_dof] = qp_weight * vol * local_scalar_type(val)

    return integrate_kernel_fn


def get_integrate_linear_batched_local_kernel(
    integrand_func: wp.Function,
    domain: GeometryDomain,
    quadrature: Quadrature,
    FieldStruct: Struct,
    ValueStruct: Struct,
    test: LocalTestField,
    test_offset: int,
):
    """Evaluate a differentiated energy once per quadrature point and store its derivative along every local test component.

    The integrand returns a vector indexed by ``test_offset + taylor_dof * value_dof_count + value_dof``.
    """
    SampleType = domain.geometry.sample_type
    local_scalar_type = domain.geometry.scalar_type
    TEST_TAYLOR_DOF_COUNT = test.TAYLOR_DOF_COUNT
    TEST_VALUE_DOF_COUNT = test.value_dof_count
    TEST_OFFSET = test_offset

    def integrate_kernel_fn(
        qp_arg: quadrature.Arg,
        qp_element_index_arg: quadrature.ElementIndexArg,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        fields: FieldStruct,
        values: ValueStruct,
        result: wp.array3d(dtype=local_scalar_type),
    ):
        qp_eval_index = wp.tid()
        domain_element_index, qp = quadrature.evaluation_point_element_index(qp_element_index_arg, qp_eval_index)

        if domain_element_index == NULL_ELEMENT_INDEX:
            return

        element_index = domain.element_index(domain_index_arg, domain_element_index)
        if element_index == NULL_ELEMENT_INDEX:
            return

        qp_coords = quadrature.point_coords(domain_arg, qp_arg, domain_element_index, element_index, qp)
        qp_weight = quadrature.point_weight(domain_arg, qp_arg, domain_element_index, element_index, qp)
        qp_index = quadrature.point_index(domain_arg, qp_arg, domain_element_index, element_index, qp)

        qp_vol = qp_weight * domain.element_measure(domain_arg, make_free_sample(element_index, qp_coords))

        sample = SampleType(element_index, qp_coords, qp_index, qp_weight, _BATCHED_DOF_INDEX, NULL_DOF_INDEX)
        gradient = integrand_func(sample, fields, values)
        for taylor_dof in range(TEST_TAYLOR_DOF_COUNT):
            for test_dof in range(TEST_VALUE_DOF_COUNT):
                direction = TEST_OFFSET + taylor_dof * TEST_VALUE_DOF_COUNT + test_dof
                result[qp_eval_index, taylor_dof, test_dof] = qp_vol * local_scalar_type(gradient[direction])

    return integrate_kernel_fn


def get_integrate_bilinear_batched_local_kernel(
    integrand_func: wp.Function,
    domain: GeometryDomain,
    quadrature: Quadrature,
    FieldStruct: Struct,
    ValueStruct: Struct,
    test: LocalTestField,
    trial: LocalTrialField,
    test_offset: int,
    trial_offset: int,
):
    """Evaluate a differentiated energy once per quadrature point and store its second derivatives over the local test and trial components.

    The integrand returns a matrix whose rows and columns are indexed like the vector of
    :func:`get_integrate_linear_batched_local_kernel`, from ``test_offset`` and ``trial_offset``.
    """
    SampleType = domain.geometry.sample_type
    local_scalar_type = domain.geometry.scalar_type
    TEST_TAYLOR_DOF_COUNT = test.TAYLOR_DOF_COUNT
    TEST_VALUE_DOF_COUNT = test.value_dof_count
    TRIAL_TAYLOR_DOF_COUNT = trial.TAYLOR_DOF_COUNT
    TRIAL_VALUE_DOF_COUNT = trial.value_dof_count
    TEST_OFFSET = test_offset
    TRIAL_OFFSET = trial_offset

    def integrate_kernel_fn(
        qp_arg: quadrature.Arg,
        qp_element_index_arg: quadrature.ElementIndexArg,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        fields: FieldStruct,
        values: ValueStruct,
        result: wp.array4d(dtype=local_scalar_type),
    ):
        qp_eval_index = wp.tid()
        domain_element_index, qp = quadrature.evaluation_point_element_index(qp_element_index_arg, qp_eval_index)

        if domain_element_index == NULL_ELEMENT_INDEX:
            return

        element_index = domain.element_index(domain_index_arg, domain_element_index)
        if element_index == NULL_ELEMENT_INDEX:
            return

        qp_coords = quadrature.point_coords(domain_arg, qp_arg, domain_element_index, element_index, qp)
        qp_weight = quadrature.point_weight(domain_arg, qp_arg, domain_element_index, element_index, qp)
        qp_index = quadrature.point_index(domain_arg, qp_arg, domain_element_index, element_index, qp)

        qp_vol = qp_weight * domain.element_measure(domain_arg, make_free_sample(element_index, qp_coords))

        sample = SampleType(element_index, qp_coords, qp_index, qp_weight, _BATCHED_DOF_INDEX, _BATCHED_DOF_INDEX)
        hessian = integrand_func(sample, fields, values)
        for test_taylor_dof in range(TEST_TAYLOR_DOF_COUNT):
            for trial_taylor_dof in range(TRIAL_TAYLOR_DOF_COUNT):
                taylor_dof = test_taylor_dof * TRIAL_TAYLOR_DOF_COUNT + trial_taylor_dof
                for test_dof in range(TEST_VALUE_DOF_COUNT):
                    row = TEST_OFFSET + test_taylor_dof * TEST_VALUE_DOF_COUNT + test_dof
                    for trial_dof in range(TRIAL_VALUE_DOF_COUNT):
                        col = TRIAL_OFFSET + trial_taylor_dof * TRIAL_VALUE_DOF_COUNT + trial_dof
                        result[test_dof, trial_dof, qp_eval_index, taylor_dof] = qp_vol * local_scalar_type(
                            hessian[row, col]
                        )

    return integrate_kernel_fn


def get_integrate_bilinear_kernel(
    integrand_func: wp.Function,
    domain: GeometryDomain,
    quadrature: Quadrature,
    FieldStruct: Struct,
    ValueStruct: Struct,
    test: TestField,
    trial: TrialField,
    output_dtype,
    accumulate_dtype,
    fused_mapped_atomic: bool,
):
    SampleType = domain.geometry.sample_type

    def integrate_kernel_fn(
        qp_arg: quadrature.Arg,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        test_arg: test.space_restriction.NodeArg,
        trial_partition_arg: trial.space_partition.PartitionArg,
        max_nodes_per_element: int,
        fields: FieldStruct,
        values: ValueStruct,
        triplet_rows: wp.array(dtype=int),
        triplet_cols: wp.array(dtype=int),
        triplet_blocks: wp.array(dtype=int),
        triplet_values: wp.array3d(dtype=output_dtype),
    ):
        test_local_node_index, trial_node, test_dof, trial_dof = wp.tid()

        test_node_index = test.space_restriction.node_partition_index(test_arg, test_local_node_index)
        if test_node_index == NULL_NODE_INDEX:
            return

        element_beg, element_end = test.space_restriction.node_element_range(test_arg, test_node_index)

        trial_dof_index = DofIndex(trial_node, trial_dof)
        trial_topology_arg = _get_trial_arg().topo_arg

        for element in range(element_beg, element_end):
            test_element_index = test.space_restriction.node_element_index(test_arg, element)
            element_index = domain.element_index(domain_index_arg, test_element_index.domain_element_index)

            element_trial_node_count = trial.space.topology.element_node_count(
                domain_arg, trial_topology_arg, element_index
            )
            qp_point_count = wp.where(
                trial_node < element_trial_node_count,
                quadrature.point_count(domain_arg, qp_arg, test_element_index.domain_element_index, element_index),
                0,
            )

            test_dof_index = DofIndex(
                test_element_index.node_index_in_element,
                test_dof,
            )

            val_sum = accumulate_dtype(0.0)

            for k in range(qp_point_count):
                qp_index = quadrature.point_index(
                    domain_arg, qp_arg, test_element_index.domain_element_index, element_index, k
                )
                coords = quadrature.point_coords(
                    domain_arg, qp_arg, test_element_index.domain_element_index, element_index, k
                )

                qp_weight = quadrature.point_weight(
                    domain_arg, qp_arg, test_element_index.domain_element_index, element_index, k
                )
                vol = domain.element_measure(domain_arg, make_free_sample(element_index, coords))

                sample = SampleType(
                    element_index,
                    coords,
                    qp_index,
                    qp_weight,
                    test_dof_index,
                    trial_dof_index,
                )
                val = integrand_func(sample, fields, values)
                val_sum += accumulate_dtype(qp_weight * vol) * accumulate_dtype(val)

            block_offset = element * max_nodes_per_element + trial_node
            if wp.static(fused_mapped_atomic):
                block_index = triplet_blocks[block_offset]
                if block_index >= 0:
                    wp.atomic_add(triplet_values, block_index, test_dof, trial_dof, output_dtype(val_sum))
            else:
                triplet_values[block_offset, test_dof, trial_dof] = output_dtype(val_sum)

            # Set row and column indices
            if test_dof == 0 and trial_dof == 0:
                if trial_node < element_trial_node_count:
                    trial_node_index = trial.space_partition.partition_node_index(
                        trial_partition_arg,
                        trial.space.topology.element_node_index(
                            domain_arg, trial_topology_arg, element_index, trial_node
                        ),
                    )
                else:
                    trial_node_index = NULL_NODE_INDEX  # will get ignored when converting to bsr
                if triplet_rows:
                    triplet_rows[block_offset] = test_node_index
                if triplet_cols:
                    triplet_cols[block_offset] = trial_node_index

    return integrate_kernel_fn


def get_integrate_bilinear_nodal_kernel(
    integrand_func: wp.Function,
    domain: GeometryDomain,
    FieldStruct: Struct,
    ValueStruct: Struct,
    test: TestField,
    output_dtype,
    accumulate_dtype,
    fused_mapped_atomic: bool,
):
    SampleType = domain.geometry.sample_type

    def integrate_kernel_fn(
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        test_restriction_arg: test.space_restriction.NodeArg,
        fields: FieldStruct,
        values: ValueStruct,
        triplet_rows: wp.array(dtype=int),
        triplet_cols: wp.array(dtype=int),
        triplet_blocks: wp.array(dtype=int),
        triplet_values: wp.array3d(dtype=output_dtype),
    ):
        local_node_index, test_dof, trial_dof = wp.tid()

        partition_node_index = test.space_restriction.node_partition_index(test_restriction_arg, local_node_index)
        if partition_node_index == NULL_NODE_INDEX:
            if triplet_rows:
                triplet_rows[local_node_index] = -1
            if triplet_cols:
                triplet_cols[local_node_index] = -1
            return

        element_beg, element_end = test.space_restriction.node_element_range(test_restriction_arg, partition_node_index)

        test_topo_arg = _get_test_arg().topo_arg
        test_basis_arg = _get_test_arg().basis_arg

        val_sum = accumulate_dtype(0.0)

        for n in range(element_beg, element_end):
            node_element_index = test.space_restriction.node_element_index(test_restriction_arg, n)
            element_index = domain.element_index(domain_index_arg, node_element_index.domain_element_index)

            if n == element_beg:
                node_index = test.space.topology.element_node_index(
                    domain_arg, test_topo_arg, element_index, node_element_index.node_index_in_element
                )

            coords = test.space.basis.node_coords_in_element(
                domain_arg,
                test_topo_arg,
                test_basis_arg,
                element_index,
                node_element_index.node_index_in_element,
            )

            if coords[0] != OUTSIDE:
                node_weight = test.space.basis.node_quadrature_weight(
                    domain_arg,
                    test_topo_arg,
                    test_basis_arg,
                    element_index,
                    node_element_index.node_index_in_element,
                )

                test_dof_index = DofIndex(node_element_index.node_index_in_element, test_dof)
                trial_dof_index = DofIndex(node_element_index.node_index_in_element, trial_dof)

                sample = SampleType(
                    element_index,
                    coords,
                    node_index,
                    node_weight,
                    test_dof_index,
                    trial_dof_index,
                )
                vol = domain.element_measure(domain_arg, sample)
                val = integrand_func(sample, fields, values)

                val_sum += accumulate_dtype(node_weight * vol) * accumulate_dtype(val)

        if wp.static(fused_mapped_atomic):
            block_index = triplet_blocks[local_node_index]
            if block_index >= 0:
                wp.atomic_add(triplet_values, block_index, test_dof, trial_dof, output_dtype(val_sum))
        else:
            triplet_values[local_node_index, test_dof, trial_dof] = output_dtype(val_sum)
        if triplet_rows:
            triplet_rows[local_node_index] = partition_node_index
        if triplet_cols:
            triplet_cols[local_node_index] = partition_node_index

    return integrate_kernel_fn


def get_integrate_bilinear_local_kernel(
    integrand_func: wp.Function,
    domain: GeometryDomain,
    quadrature: Quadrature,
    FieldStruct: Struct,
    ValueStruct: Struct,
    test: LocalTestField,
    trial: LocalTrialField,
):
    TEST_TAYLOR_DOF_COUNT = test.TAYLOR_DOF_COUNT
    TRIAL_TAYLOR_DOF_COUNT = trial.TAYLOR_DOF_COUNT
    SampleType = domain.geometry.sample_type
    local_scalar_type = domain.geometry.scalar_type

    def integrate_kernel_fn(
        qp_arg: quadrature.Arg,
        qp_element_index_arg: quadrature.ElementIndexArg,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        fields: FieldStruct,
        values: ValueStruct,
        result: wp.array4d(dtype=local_scalar_type),
    ):
        qp_eval_index, test_dof, trial_dof, trial_taylor_dof = wp.tid()

        domain_element_index, qp = quadrature.evaluation_point_element_index(qp_element_index_arg, qp_eval_index)
        if domain_element_index == NULL_ELEMENT_INDEX:
            return

        element_index = domain.element_index(domain_index_arg, domain_element_index)
        if element_index == NULL_ELEMENT_INDEX:
            return

        qp_coords = quadrature.point_coords(domain_arg, qp_arg, domain_element_index, element_index, qp)
        qp_weight = quadrature.point_weight(domain_arg, qp_arg, domain_element_index, element_index, qp)
        qp_index = quadrature.point_index(domain_arg, qp_arg, domain_element_index, element_index, qp)

        vol = domain.element_measure(domain_arg, make_free_sample(element_index, qp_coords))
        qp_vol = vol * qp_weight

        trial_dof_index = DofIndex(trial_taylor_dof, trial_dof)

        for test_taylor_dof in range(TEST_TAYLOR_DOF_COUNT):
            taylor_dof = test_taylor_dof * TRIAL_TAYLOR_DOF_COUNT + trial_taylor_dof

            test_dof_index = DofIndex(test_taylor_dof, test_dof)

            sample = SampleType(element_index, qp_coords, qp_index, qp_weight, test_dof_index, trial_dof_index)
            val = integrand_func(sample, fields, values)
            result[test_dof, trial_dof, qp_eval_index, taylor_dof] = qp_vol * local_scalar_type(val)

    return integrate_kernel_fn


def _generate_integrate_kernel(
    integrand: Integrand,
    domain: GeometryDomain,
    quadrature: Quadrature,
    arguments: IntegrandArguments,
    test: TestField | None,
    trial: TrialField | None,
    output_dtype: type,
    accumulate_dtype: type,
    fused_mapped_atomic: bool,
    differentiation: str | None = None,
    jet_layout: _JetLayout | None = None,
    batched_local: bool = False,
    kernel_options: dict[str, Any] | None = None,
) -> wp.Kernel:
    output_dtype = type_scalar_type(output_dtype)

    if differentiation == "reverse_over_forward":
        # The reverse sweeps run inside the kernel; the kernel itself is never differentiated
        kernel_options = {"enable_backward": False, **(kernel_options or {})}

    _notify_operator_usage(integrand, arguments.field_args)

    # Check if kernel exist in cache
    field_names = tuple((k, f.name) for k, f in arguments.field_args.items())
    kernel_suffix = (
        "itg",
        field_names,
        cache.pod_type_key(output_dtype),
        cache.pod_type_key(accumulate_dtype),
        differentiation if differentiation is not None else "ordinary",
        fused_mapped_atomic,
    )

    if quadrature is not None:
        kernel_suffix = (quadrature.name, *kernel_suffix)

    kernel, field_arg_values, value_struct_values = cache.get_integrand_kernel(
        integrand=integrand,
        suffix=kernel_suffix,
        kernel_options=kernel_options,
    )
    if kernel is not None:
        return kernel, field_arg_values, value_struct_values

    FieldStruct = _gen_field_struct(arguments.field_args)
    value_types = arguments.value_args.copy()
    if differentiation == "finite_difference":
        value_types["_fd_test_step"] = domain.geometry.scalar_type
        if trial is not None:
            value_types["_fd_trial_step"] = domain.geometry.scalar_type
    ValueStruct = cache.get_argument_struct(value_types)

    # Not found in cache, transform integrand and generate kernel
    _check_field_compat(integrand, arguments, domain)

    integrand_func = IntegrandTransformer.apply(
        integrand, arguments.field_args, sample_type=domain.geometry.sample_type
    )

    # Reverse-over-forward returns the local tangent block alone, without jet offsets
    test_offset, trial_offset = (jet_layout.test_offset, jet_layout.trial_offset) if jet_layout else (0, 0)

    if differentiation == "finite_difference":
        integrand_func = _make_finite_difference_integrand(
            integrand, integrand_func, arguments, domain, FieldStruct, ValueStruct
        )
    elif differentiation == "jets":
        integrand_func = _make_jet_integrand(
            integrand, integrand_func, arguments, domain, FieldStruct, ValueStruct, batched=batched_local
        )
    elif differentiation == "reverse_over_forward":
        integrand_func = _make_reverse_over_forward_integrand(
            integrand, integrand_func, arguments, domain, FieldStruct, ValueStruct, batched=batched_local
        )

    nodal = quadrature is None

    if test is None and trial is None:
        integrate_kernel_fn = get_integrate_constant_kernel(
            integrand_func,
            domain,
            quadrature,
            FieldStruct,
            ValueStruct,
            accumulate_dtype=accumulate_dtype,
        )
    elif trial is None:
        if nodal:
            integrate_kernel_fn = get_integrate_linear_nodal_kernel(
                integrand_func,
                domain,
                FieldStruct,
                ValueStruct,
                test=test,
                output_dtype=output_dtype,
                accumulate_dtype=accumulate_dtype,
            )
        elif batched_local:
            integrate_kernel_fn = get_integrate_linear_batched_local_kernel(
                integrand_func, domain, quadrature, FieldStruct, ValueStruct, test=test, test_offset=test_offset
            )
        elif isinstance(test, LocalTestField):
            integrate_kernel_fn = get_integrate_linear_local_kernel(
                integrand_func,
                domain,
                quadrature,
                FieldStruct,
                ValueStruct,
                test=test,
            )
        else:
            integrate_kernel_fn = get_integrate_linear_kernel(
                integrand_func,
                domain,
                quadrature,
                FieldStruct,
                ValueStruct,
                test=test,
                output_dtype=output_dtype,
                accumulate_dtype=accumulate_dtype,
            )
    else:
        if nodal:
            integrate_kernel_fn = get_integrate_bilinear_nodal_kernel(
                integrand_func,
                domain,
                FieldStruct,
                ValueStruct,
                test=test,
                output_dtype=output_dtype,
                accumulate_dtype=accumulate_dtype,
                fused_mapped_atomic=fused_mapped_atomic,
            )
        elif batched_local:
            integrate_kernel_fn = get_integrate_bilinear_batched_local_kernel(
                integrand_func,
                domain,
                quadrature,
                FieldStruct,
                ValueStruct,
                test=test,
                trial=trial,
                test_offset=test_offset,
                trial_offset=trial_offset,
            )
        elif isinstance(test, LocalTestField):
            integrate_kernel_fn = get_integrate_bilinear_local_kernel(
                integrand_func,
                domain,
                quadrature,
                FieldStruct,
                ValueStruct,
                test=test,
                trial=trial,
            )
        else:
            integrate_kernel_fn = get_integrate_bilinear_kernel(
                integrand_func,
                domain,
                quadrature,
                FieldStruct,
                ValueStruct,
                test=test,
                trial=trial,
                output_dtype=output_dtype,
                accumulate_dtype=accumulate_dtype,
                fused_mapped_atomic=fused_mapped_atomic,
            )

    kernel, _FieldStruct, _ValueStruct = cache.get_integrand_kernel(
        integrand=integrand,
        kernel_fn=integrate_kernel_fn,
        suffix=kernel_suffix,
        kernel_options=kernel_options,
        code_transformers=[
            (_PassDifferentiatedIntegrandToKernel if differentiation is not None else PassFieldArgsToIntegrand)(
                arg_names=integrand.argspec.args, parsed_args=arguments, integrand_func=integrand_func
            )
        ],
        FieldStruct=FieldStruct,
        ValueStruct=ValueStruct,
    )

    return kernel, FieldStruct(), ValueStruct()


def _plan_element_dispatch(
    test: LocalTestField,
    trial: LocalTrialField,
    quadrature: Quadrature,
    device,
):
    """Return launch parameters for the per-element dispatch kernel, or ``None`` to use the pair kernel."""

    if not device.is_cuda or test.TAYLOR_DOF_COUNT * trial.TAYLOR_DOF_COUNT == 0:
        return None

    # With fewer (test node, trial node) pairs per element than a hexahedron of degree 1 (where both kernels
    # perform about the same), a block has too few work items and the pair kernel is preferred
    pair_count = test.space.topology.MAX_NODES_PER_ELEMENT * trial.space.topology.MAX_NODES_PER_ELEMENT
    if pair_count < _ELEMENT_DISPATCH_MIN_NODE_PAIRS:
        return None

    # The per-element kernel runs one block per element: with few elements, most of the device stays idle,
    # while the pair kernel spreads node pairs (and, with tiles, quadrature points) over all threads
    if test.domain.element_count() < _ELEMENT_DISPATCH_MIN_BLOCKS_PER_SM * device.sm_count:
        return None

    # Shared memory is allocated dynamically by tile kernels, so blocks may use up to the device's opt-in limit.
    # Staying well below it keeps several blocks resident per multiprocessor; larger elements are chunked.
    return plan_element_dispatch(
        test,
        trial,
        quadrature,
        use_test_table=supports_dispatch_basis_table(test, quadrature),
        use_trial_table=supports_dispatch_basis_table(trial, quadrature),
        shared_budget=min(_ELEMENT_DISPATCH_SHARED_BUDGET, device.max_shared_memory_per_block),
    )


_ELEMENT_DISPATCH_SHARED_BUDGET = 48 * 1024
_ELEMENT_DISPATCH_MIN_NODE_PAIRS = 64
_ELEMENT_DISPATCH_MIN_BLOCKS_PER_SM = 1

_DISPATCH_TILE_SIZE = 32
"""Number of threads sharing the quadrature points of a node pair (bilinear) or element node (linear)."""
_DISPATCH_TILE_MIN_POINTS = 3 * _DISPATCH_TILE_SIZE
"""Average number of quadrature points per element above which tiles are considered."""
_LINEAR_DISPATCH_TILE_MAX_WORK_PER_SM = 256
"""Number of (element, test node, node dof) items per multiprocessor below which linear dispatch uses tiles."""


def _linear_dispatch_tile_size(test: LocalTestField, quadrature: Quadrature, device) -> int:
    """Number of threads per (element, test node) for :func:`make_linear_element_dispatch_kernel`."""

    if not device.is_cuda:
        return 1

    # One thread per (element, node) is best whenever there is enough work to fill the device. With little work
    # but many quadrature points per element, splitting the points over the threads of a tile keeps the device
    # busy. Tiles are whole blocks, so they are wasteful otherwise.
    element_count = test.domain.element_count()
    if quadrature.evaluation_point_count() < _DISPATCH_TILE_MIN_POINTS * element_count:
        return 1
    work = element_count * test.space.topology.MAX_NODES_PER_ELEMENT * test.node_dof_count
    if work >= _LINEAR_DISPATCH_TILE_MAX_WORK_PER_SM * device.sm_count:
        return 1
    return _DISPATCH_TILE_SIZE


class _DispatchKernels(NamedTuple):
    """Kernels of the second stage of dispatched assembly, which sums quadrature point values into nodes."""

    dispatch_kernel: wp.Kernel | None
    """Bilinear (test node, trial node) pair kernel, or ``None`` when the bilinear element kernel is used.
    For linear forms, kernel adding up the per (element, node) sums of ``element_kernel`` for each node."""
    tile_size: int
    """Number of threads per node pair of ``dispatch_kernel`` (bilinear forms) or per (element, node) of
    ``element_kernel`` (linear forms)."""
    element_kernel: wp.Kernel | None = None
    """Bilinear kernel processing each element in one block, or linear kernel summing over each element's
    quadrature points for each of its nodes."""
    element_plan: ElementDispatchPlan | None = None
    """Launch parameters of the bilinear ``element_kernel``."""


def _generate_auxiliary_kernels(
    quadrature: Quadrature,
    test: TestField | None,
    trial: TrialField | None,
    accumulate_dtype: type,
    fused_mapped_atomic: bool,
    device,
    kernel_options: dict[str, Any] | None = None,
) -> _DispatchKernels | None:
    if test is None or not isinstance(test, LocalTestField):
        return None

    # For dispatched assembly, generate additional kernels

    if trial is None:
        # Sums over each element's quadrature points for each of its test nodes, then over each node's elements
        use_test_table = supports_dispatch_basis_table(test, quadrature)
        tile_size = _linear_dispatch_tile_size(test, quadrature, device)
        return _DispatchKernels(
            dispatch_kernel=make_linear_node_sum_dispatch_kernel(test, accumulate_dtype, kernel_options),
            tile_size=tile_size,
            element_kernel=make_linear_element_dispatch_kernel(
                test, quadrature, accumulate_dtype, use_test_table, tile_size, kernel_options
            ),
        )

    # Heuristic to use tiles for "long" quadratures
    dispatch_tile_size = _DISPATCH_TILE_SIZE
    if (
        not device.is_cuda
        or quadrature.evaluation_point_count() < _DISPATCH_TILE_MIN_POINTS * test.domain.element_count()
    ):
        dispatch_tile_size = 1

    element_plan = _plan_element_dispatch(test, trial, quadrature, device)
    if element_plan is not None:
        return _DispatchKernels(
            dispatch_kernel=None,
            tile_size=1,
            element_kernel=make_bilinear_element_dispatch_kernel(
                test,
                trial,
                quadrature,
                accumulate_dtype,
                element_plan,
                kernel_options=kernel_options,
                fused_mapped_atomic=fused_mapped_atomic,
            ),
            element_plan=element_plan,
        )

    dispatch_kernel = make_bilinear_dispatch_kernel(
        test,
        trial,
        quadrature,
        accumulate_dtype,
        dispatch_tile_size,
        kernel_options=kernel_options,
        fused_mapped_atomic=fused_mapped_atomic,
    )
    return _DispatchKernels(dispatch_kernel, dispatch_tile_size)


def _release_temporaries(*temporaries):
    for temporary in temporaries:
        if temporary is not None:
            temporary.release()


def _fill_integrand_arguments(
    integrand: Integrand,
    fields: dict[str, Any],
    values: dict[str, Any],
    field_arg_values: StructInstance,
    value_struct_values: StructInstance,
    device,
):
    """Fill the field and value argument structs of an integrand kernel."""
    for k, v in fields.items():
        if not isinstance(v, GeometryDomain):
            v.fill_eval_arg(getattr(field_arg_values, k), device=device)
    cache.populate_argument_struct(value_struct_values, values, func_name=integrand.name)


def _array_view(array, shape, dtype):
    return wp.array(
        data=None,
        ptr=array.ptr,
        capacity=array.capacity,
        device=array.device,
        shape=shape,
        dtype=dtype,
        grad=None if array.grad is None else _array_view(array.grad, shape, dtype),
    )


@wp.kernel(enable_backward=False)
def _fill_integrate_bsr_offsets_from_row_groups(
    row_count: int,
    row_offsets: wp.array(dtype=int),
    row_capacity: int,
    dest_offsets: wp.array(dtype=int),
    dest_row_counts: wp.array(dtype=int),
):
    row = wp.tid()

    offset = row_offsets[row] * row_capacity
    dest_offsets[row] = offset
    if row > 0:
        dest_row_counts[row - 1] = offset - row_offsets[row - 1] * row_capacity


@wp.kernel(enable_backward=False)
def _fill_bsr_offsets_with_uniform_capacity(
    row_count: int,
    row_capacity: int,
    dest_offsets: wp.array(dtype=int),
    dest_row_counts: wp.array(dtype=int),
):
    row = wp.tid()

    offset = row * row_capacity
    dest_offsets[row] = offset
    if row > 0:
        dest_row_counts[row - 1] = row_capacity


@wp.kernel(enable_backward=False)
def _count_integrate_bsr_rows_from_sorted_rows(
    row_count: int,
    valid_row_count: int,
    rows: wp.array(dtype=int),
    row_counts: wp.array(dtype=int),
):
    row = wp.tid()

    if row == row_count:
        row_counts[row] = 0
        return

    row_limit = valid_row_count
    if row_limit > rows.shape[0]:
        row_limit = rows.shape[0]

    if row_limit == 0:
        row_counts[row] = 0
        return

    # wp.lower_bound() clamps to arr_end - 1; bump the result to row_limit when
    # the value is larger than all in-range elements.
    beg_idx = wp.lower_bound(rows, 0, row_limit, row)
    row_beg = wp.where(rows[beg_idx] < row, row_limit, beg_idx)
    end_idx = wp.lower_bound(rows, 0, row_limit, row + 1)
    row_end = wp.where(rows[end_idx] < row + 1, row_limit, end_idx)
    row_counts[row] = row_end - row_beg


def _launch_integrate_kernel(
    integrand: Integrand,
    kernel: wp.Kernel,
    auxiliary_kernels: _DispatchKernels | None,
    field_arg_values: StructInstance,
    value_struct_values: StructInstance,
    domain: GeometryDomain,
    quadrature: Quadrature,
    test: TestField | None,
    trial: TrialField | None,
    fields: dict[str, FieldLike],
    values: dict[str, Any],
    differentiation_options: dict[str, float] | None,
    batched_local: bool,
    accumulate_dtype: type,
    temporary_store: cache.TemporaryStore | None,
    output_dtype: type,
    output: wp.array | BsrMatrix | None,
    add_to_output: bool,
    bsr_options: dict[str, Any] | None,
    device,
    kernel_options: dict[str, Any] | None,
    reverse_over_forward: bool = False,
    matrix_free: bool = False,
):
    # Set-up launch arguments
    domain_elt_arg = domain.element_arg_value(device=device)
    domain_elt_index_arg = domain.element_index_arg_value(device=device)

    if quadrature is not None:
        qp_arg = quadrature.arg_value(device=device)

    if differentiation_options is not None:
        values = values | {"_fd_test_step": differentiation_options["test_step"]}
        if trial is not None:
            values["_fd_trial_step"] = differentiation_options["trial_step"]
    _fill_integrand_arguments(integrand, fields, values, field_arg_values, value_struct_values, device)

    if reverse_over_forward:
        # Arguments of the function that the kernel differentiates in reverse
        domain_elt_arg = _without_array_gradients(domain_elt_arg)
        domain_elt_index_arg = _without_array_gradients(domain_elt_index_arg)
        field_arg_values = _without_array_gradients(field_arg_values)
        value_struct_values = _without_array_gradients(value_struct_values)

    # Constant form
    if test is None and trial is None:
        if output is not None and output.dtype == accumulate_dtype:
            if output.size < 1:
                raise RuntimeError("Output array must be of size at least 1")
            accumulate_array = output
        else:
            accumulate_array = cache.borrow_temporary(
                shape=(1),
                device=device,
                dtype=accumulate_dtype,
                temporary_store=temporary_store,
                requires_grad=output is not None and output.requires_grad,
            )

        if output != accumulate_array or not add_to_output:
            accumulate_array.zero_()

        qp_count = quadrature.evaluation_point_count()
        tile_size = _INTEGRATE_CONSTANT_TILE_SIZE
        block_count = (qp_count + tile_size - 1) // tile_size
        wp.launch(
            kernel=kernel,
            dim=(block_count, tile_size),
            block_dim=tile_size,
            inputs=[
                qp_count,
                qp_arg,
                quadrature.element_index_arg_value(device),
                domain_elt_arg,
                domain_elt_index_arg,
                field_arg_values,
                value_struct_values,
                accumulate_array,
            ],
            device=device,
        )

        if output == accumulate_array:
            return output
        if output is None:
            result = accumulate_array.numpy()[0]
            accumulate_array.release()
            return result

        if add_to_output:
            # accumulate dtype is distinct from output dtype
            array_axpy(x=accumulate_array, y=output)
        else:
            array_cast(in_array=accumulate_array, out_array=output)
        accumulate_array.release()
        return output

    test_arg = test.space_restriction.node_arg_value(device=device)
    nodal = quadrature is None

    # Linear form
    if trial is None:
        # If an output array is provided with the correct type, accumulate directly into it
        # Otherwise, grab a temporary array
        if output is None:
            if type_size(output_dtype) == test.node_dof_count:
                output_shape = (test.space_partition.node_count(),)
            elif type_size(output_dtype) == 1:
                output_shape = (test.space_partition.node_count(), test.node_dof_count)
            else:
                raise RuntimeError(
                    f"Incompatible output type {type_repr(output_dtype)}, must be scalar or vector of length {test.node_dof_count}"
                )

            output = cache.borrow_temporary(
                temporary_store=temporary_store,
                shape=output_shape,
                dtype=output_dtype,
                device=device,
            )

        else:
            if output.shape[0] < test.space_partition.node_count():
                raise RuntimeError(f"Output array must have at least {test.space_partition.node_count()} rows")

            output_dtype = output.dtype
            if type_size(output_dtype) != test.node_dof_count:
                if type_size(output_dtype) != 1:
                    raise RuntimeError(
                        f"Incompatible output type {type_repr(output_dtype)}, must be scalar or vector of length {test.node_dof_count}"
                    )
                if output.ndim == 2:
                    if output.shape[1] != test.node_dof_count:
                        raise RuntimeError(
                            f"Incompatible output array shape, last dimension must be of size {test.node_dof_count}"
                        )
                elif output.ndim == 1:
                    if output.shape[0] < test.space_partition.node_count() * test.node_dof_count:
                        raise RuntimeError(
                            f"Output array must have at least {test.space_partition.node_count() * test.node_dof_count} entries"
                        )
                    if not output.is_contiguous:
                        raise RuntimeError("Flat scalar output arrays must be contiguous")
                else:
                    raise RuntimeError("Incompatible output array shape, expected a one- or two-dimensional array")

        # Launch the integration on the kernel on a 2d scalar view of the actual array
        if not add_to_output:
            output.zero_()

        output_view = (
            output
            if output.ndim == 2
            else _array_view(
                output,
                shape=(test.space_partition.node_count(), test.node_dof_count),
                dtype=type_scalar_type(output_dtype),
            )
        )

        if nodal:
            wp.launch(
                kernel=kernel,
                dim=(test.space_restriction.node_count(), test.node_dof_count),
                inputs=[
                    domain_elt_arg,
                    domain_elt_index_arg,
                    test_arg,
                    field_arg_values,
                    value_struct_values,
                    output_view,
                ],
                device=device,
            )
        elif isinstance(test, LocalTestField):
            local_scalar_type = domain.geometry.scalar_type
            local_result = cache.borrow_temporary(
                temporary_store=temporary_store,
                device=device,
                requires_grad=output.requires_grad,
                shape=(quadrature.evaluation_point_count(), test.TAYLOR_DOF_COUNT, test.value_dof_count),
                dtype=local_scalar_type,
            )

            wp.launch(
                kernel=kernel,
                dim=local_result.shape[0] if batched_local else local_result.shape,
                inputs=[
                    qp_arg,
                    quadrature.element_index_arg_value(device),
                    domain_elt_arg,
                    domain_elt_index_arg,
                    field_arg_values,
                    value_struct_values,
                    local_result,
                ],
                device=device,
            )

            if test.TAYLOR_DOF_COUNT == 0:
                log_warning(
                    f"Test field is never evaluated in integrand '{integrand.name}', result will be zero",
                    category=UserWarning,
                    stacklevel=2,
                )
            else:
                test_table = (
                    borrow_dispatch_basis_table(
                        test,
                        quadrature,
                        qp_arg,
                        domain_elt_arg,
                        domain_elt_index_arg,
                        temporary_store,
                        device,
                        kernel_options,
                    )
                    if supports_dispatch_basis_table(test, quadrature)
                    else None
                )
                element_offsets = borrow_dispatch_element_offsets(
                    test, test_arg, temporary_store, device, kernel_options
                )

                node_sums = cache.borrow_temporary(
                    temporary_store,
                    shape=(test.space_restriction.total_node_element_count(),),
                    dtype=cache.cached_vec_type(length=test.node_dof_count, dtype=accumulate_dtype),
                    requires_grad=output.requires_grad,
                    device=device,
                )

                # One (Taylor dof, test value dof) matrix per evaluation point
                qp_values = _array_view(
                    local_result,
                    shape=(local_result.shape[0],),
                    dtype=cache.cached_mat_type(
                        shape=(test.TAYLOR_DOF_COUNT, test.value_dof_count), dtype=local_scalar_type
                    ),
                )

                launch_linear_element_dispatch(
                    auxiliary_kernels.element_kernel,
                    auxiliary_kernels.dispatch_kernel,
                    auxiliary_kernels.tile_size,
                    test,
                    qp_arg,
                    domain_elt_arg,
                    domain_elt_index_arg,
                    test_arg,
                    test.space.basis.basis_arg_value(device),
                    test.space.topology.topo_arg_value(device),
                    element_offsets,
                    test_table,
                    qp_values,
                    node_sums,
                    output_view,
                    device,
                )

                _release_temporaries(node_sums, element_offsets, test_table)

            local_result.release()

        else:
            wp.launch(
                kernel=kernel,
                dim=(test.space_restriction.node_count(), test.node_dof_count),
                inputs=[
                    qp_arg,
                    domain_elt_arg,
                    domain_elt_index_arg,
                    test_arg,
                    field_arg_values,
                    value_struct_values,
                    output_view,
                ],
                device=device,
            )

        return output

    # Bilinear form

    if isinstance(test, LocalTestField):
        # First stage of dispatched assembly, shared with matrix-free operators
        local_result = evaluate_bilinear_dispatch_integrand(
            kernel,
            field_arg_values,
            value_struct_values,
            quadrature,
            test,
            trial,
            temporary_store,
            device,
            batched=batched_local,
            domain_arg=domain_elt_arg,
            domain_index_arg=domain_elt_index_arg,
        )

        if matrix_free:
            if test.TAYLOR_DOF_COUNT * trial.TAYLOR_DOF_COUNT == 0:
                log_warning(
                    f"Test and/or trial fields are never evaluated in integrand '{integrand.name}', operator will be zero",
                    category=UserWarning,
                    stacklevel=2,
                )
            # The operator sums in the geometry's scalar type, regardless of accumulate_dtype
            return build_matrix_free_operator(
                local_result=local_result,
                domain=domain,
                quadrature=quadrature,
                test=test,
                trial=trial,
                output_dtype=output_dtype,
                device=device,
                kernel_options=kernel_options,
                temporary_store=temporary_store,
                test_tile_size=_linear_dispatch_tile_size(test, quadrature, device),
            )

    if test.node_dof_count == 1 and trial.node_dof_count == 1:
        block_type = output_dtype
    else:
        block_type = cache.cached_mat_type(shape=(test.node_dof_count, trial.node_dof_count), dtype=output_dtype)

    if nodal:
        nnz = test.space_restriction.node_count()
    else:
        nnz = test.space_restriction.total_node_element_count() * trial.space.topology.MAX_NODES_PER_ELEMENT

    if output is not None:
        if output.nrow != test.space_partition.node_count() or output.ncol != trial.space_partition.node_count():
            raise RuntimeError(
                f"Output matrix must have {test.space_partition.node_count()} rows and {trial.space_partition.node_count()} columns of blocks"
            )
        if output.block_shape != getattr(block_type, "_shape_", (1, 1)):
            raise RuntimeError(f"Output matrix blocks must have shape {getattr(block_type, '_shape_', (1, 1))}")

    sparse_bsr_options, capacity_policy, construction_policy = _normalize_fem_bsr_options(bsr_options)
    topology = sparse_bsr_options.get("topology", "compact")
    padded_bsr = topology == "padded"

    if capacity_policy == _BSR_CAPACITY_REUSE:
        if add_to_output:
            raise RuntimeError("fem.integrate() does not support bsr_options['capacity']='reuse' with add=True")
        if output is None:
            raise RuntimeError("fem.integrate() with bsr_options['capacity']='reuse' requires an output matrix")

    output_values_require_grad = isinstance(output, BsrMatrix) and output.values.requires_grad
    row_compress_bsr = construction_policy in (_BSR_CONSTRUCTION_ROW_COMPRESS, _BSR_CONSTRUCTION_AUTO)
    mapped_bsr = construction_policy in (_BSR_CONSTRUCTION_MAPPED, _BSR_CONSTRUCTION_MAPPED_ATOMIC)

    if mapped_bsr and topology != "compact":
        raise ValueError("Mapped FEM assembly requires bsr_options['topology']='compact'")
    if mapped_bsr and add_to_output:
        raise NotImplementedError("Mapped FEM assembly does not support add=True")
    if mapped_bsr and sparse_bsr_options.get("prune_numerical_zeros", False):
        raise ValueError("Mapped FEM assembly requires bsr_options['prune_numerical_zeros']=False")
    if isinstance(output, BsrMatrix) and not mapped_bsr:
        # A non-mapped assembly may rewrite the matrix topology in place while
        # retaining the same arrays. Invalidate any cached contribution map so
        # later mapped reuse fails instead of silently using stale block indices.
        _fem_bsr_triplet_maps.pop(output, None)

    # If we're doing row-local compression or padded assembly,
    # we need to pre-compute per-row capacity.
    bsr_result = None if add_to_output else output

    if row_compress_bsr or padded_bsr:
        precomputed_offsets_topology = "compact" if nodal else "padded"

        if bsr_result is None:
            bsr_result = bsr_zeros(
                rows_of_blocks=test.space_partition.node_count(),
                cols_of_blocks=trial.space_partition.node_count(),
                block_type=block_type,
                device=device,
                topology=precomputed_offsets_topology,
            )
        else:
            bsr_set_zero(bsr_result, topology=precomputed_offsets_topology)

        if nodal:
            wp.launch(
                _count_integrate_bsr_rows_from_sorted_rows,
                dim=bsr_result.nrow + 1,
                device=bsr_result.device,
                inputs=[bsr_result.nrow, nnz, test.space_restriction.node_partition_indices(), bsr_result.offsets],
            )
            array_scan(in_array=bsr_result.offsets, out_array=bsr_result.offsets, inclusive=False)
        else:
            wp.launch(
                _fill_integrate_bsr_offsets_from_row_groups,
                dim=bsr_result.nrow + 1,
                device=bsr_result.device,
                inputs=[
                    bsr_result.nrow,
                    test.space_restriction.partition_element_offsets(),
                    trial.space.topology.MAX_NODES_PER_ELEMENT,
                    bsr_result.offsets,
                    bsr_result.row_counts,
                ],
            )
        if capacity_policy == _BSR_CAPACITY_AUTO:
            bsr_result.notify_nnz_changed(nnz=nnz)
        else:
            _require_bsr_capacity(bsr_result, nnz, "fem.integrate()")
            bsr_result.nnz = nnz
    elif bsr_result is None:
        bsr_args = {
            "rows_of_blocks": test.space_partition.node_count(),
            "cols_of_blocks": trial.space_partition.node_count(),
            "block_type": block_type,
            "device": device,
        }
        if mapped_bsr and device.is_cuda and device.is_capturing:
            # The returned matrix outlives the graph just like its cached map.
            # Allocate its retained storage outside capture so destroying the
            # setup graph does not invalidate later capacity="reuse" calls.
            with _persistent_allocation_scope(device, capturing=True):
                bsr_result = bsr_zeros(**bsr_args, nnz_capacity=nnz)
        else:
            bsr_result = bsr_zeros(**bsr_args)

    # Mapped assembly: the first call (or any call with capacity='auto') goes through the regular
    # triplet path and records the triplet-to-block map; calls with capacity='reuse' then only
    # update values through that map.
    triplet_map = None
    if mapped_bsr and capacity_policy == _BSR_CAPACITY_REUSE:
        triplet_map = _fem_bsr_triplet_maps.get(bsr_result)
        if triplet_map is None:
            raise RuntimeError(
                "Mapped FEM assembly with bsr_options['capacity']='reuse' requires output from an earlier mapped assembly"
            )
        triplet_map.validate(bsr_result)
        if nnz > triplet_map.triplet_count:
            raise RuntimeError(
                "Mapped FEM assembly contribution count exceeds the one used to build the map; "
                "rebuild it with bsr_options['capacity']='auto'"
            )
        # The contribution count is a host-side upper bound, which may have been tightened since
        # the map was built (e.g., by space_restriction.node_count_sync()). Keep the map's layout;
        # the extra slots belong to inactive nodes and are mapped to -1.
        nnz = triplet_map.triplet_count
    elif mapped_bsr:
        # The map topology must not depend on the values of the first assembly
        sparse_bsr_options.setdefault("prune_numerical_zeros", False)

    fused_mapped_atomic = construction_policy == _BSR_CONSTRUCTION_MAPPED_ATOMIC and triplet_map is not None

    if row_compress_bsr:
        triplet_rows = None
        triplet_cols = bsr_result.columns[:nnz]
        triplet_values = _bsr_values_as_3d_array(bsr_result.values[:nnz], bsr_result.block_shape)
    else:
        if fused_mapped_atomic:
            triplet_rows = None
            triplet_cols = None
            triplet_values = _bsr_values_as_3d_array(bsr_result.values[: bsr_result.nnz], bsr_result.block_shape)
            triplet_values.zero_()
        else:
            if triplet_map is None:
                triplet_rows = cache.borrow_temporary(temporary_store, shape=(nnz,), dtype=int, device=device)
                triplet_cols = cache.borrow_temporary(temporary_store, shape=(nnz,), dtype=int, device=device)
            else:
                triplet_rows = None
                triplet_cols = None
            triplet_values = cache.borrow_temporary(
                temporary_store,
                shape=(
                    nnz,
                    test.node_dof_count,
                    trial.node_dof_count,
                ),
                dtype=output_dtype,
                device=device,
            )

    if nodal:
        wp.launch(
            kernel=kernel,
            dim=(nnz, test.node_dof_count, trial.node_dof_count),
            inputs=[
                domain_elt_arg,
                domain_elt_index_arg,
                test_arg,
                field_arg_values,
                value_struct_values,
                triplet_rows,
                triplet_cols,
                triplet_map._triplet_blocks if fused_mapped_atomic else None,
                triplet_values,
            ],
            device=device,
        )
    elif isinstance(test, LocalTestField):
        if test.TAYLOR_DOF_COUNT * trial.TAYLOR_DOF_COUNT == 0:
            log_warning(
                f"Test and/or trial fields are never evaluated in integrand '{integrand.name}', result will be zero",
                category=UserWarning,
                stacklevel=2,
            )
            if triplet_map is not None and not fused_mapped_atomic:
                triplet_values.zero_()
            if triplet_rows is not None:
                triplet_rows.fill_(-1)
            if triplet_cols is not None:
                triplet_cols.fill_(-1)
        else:
            trial_partition_arg = trial.space_partition.partition_arg_value(device)

            # Arguments shared by the element and pair kernels
            field_inputs = [
                qp_arg,
                domain_elt_arg,
                domain_elt_index_arg,
                test_arg,
                test.space.basis.basis_arg_value(device),
                test.space.topology.topo_arg_value(device),
                trial_partition_arg,
                trial.space.basis.basis_arg_value(device),
                trial.space.topology.topo_arg_value(device),
            ]
            triplet_outputs = [
                triplet_rows,
                triplet_cols,
                triplet_map._triplet_blocks if fused_mapped_atomic else None,
                triplet_values,
            ]
            max_trial_nodes = trial.space.topology.MAX_NODES_PER_ELEMENT

            if auxiliary_kernels.element_kernel is not None:
                plan = auxiliary_kernels.element_plan

                # Element-independent weights, tabulated once
                basis_tables = [
                    borrow_dispatch_basis_table(
                        field,
                        quadrature,
                        qp_arg,
                        domain_elt_arg,
                        domain_elt_index_arg,
                        temporary_store,
                        device,
                        kernel_options,
                    )
                    if use_table
                    else None
                    for field, use_table in ((test, plan.use_test_table), (trial, plan.use_trial_table))
                ]
                element_offsets = borrow_dispatch_element_offsets(
                    test,
                    test_arg,
                    temporary_store,
                    device,
                    kernel_options,
                    max_trial_nodes=max_trial_nodes,
                    triplet_rows=triplet_rows,
                    triplet_cols=triplet_cols,
                )
                wp.launch(
                    kernel=auxiliary_kernels.element_kernel,
                    dim=(domain.element_count(), plan.block_dim),
                    block_dim=plan.block_dim,
                    inputs=[*field_inputs, element_offsets, local_result, *basis_tables, *triplet_outputs],
                    device=device,
                )
                _release_temporaries(element_offsets, *basis_tables)
            else:
                dispatch_tile_size = auxiliary_kernels.tile_size
                wp.launch(
                    kernel=auxiliary_kernels.dispatch_kernel,
                    dim=(test.space_restriction.total_node_element_count(), max_trial_nodes, dispatch_tile_size),
                    block_dim=dispatch_tile_size if dispatch_tile_size > 1 else None,
                    inputs=[*field_inputs, max_trial_nodes, local_result, *triplet_outputs],
                    device=device,
                )

        local_result.release()

    else:
        if triplet_cols is not None and not row_compress_bsr:
            # The kernel only writes the node-element slots of active test nodes,
            # and the restriction may have more slots than active references
            triplet_cols.fill_(NULL_NODE_INDEX)

        trial_partition_arg = trial.space_partition.partition_arg_value(device)
        wp.launch(
            kernel=kernel,
            dim=(
                test.space_restriction.node_count(),
                trial.space.topology.MAX_NODES_PER_ELEMENT,
                test.node_dof_count,
                trial.node_dof_count,
            ),
            inputs=[
                qp_arg,
                domain_elt_arg,
                domain_elt_index_arg,
                test_arg,
                trial_partition_arg,
                trial.space.topology.MAX_NODES_PER_ELEMENT,
                field_arg_values,
                value_struct_values,
                triplet_rows,
                triplet_cols,
                triplet_map._triplet_blocks if fused_mapped_atomic else None,
                triplet_values,
            ],
            device=device,
        )

    if row_compress_bsr:
        bsr_compress(bsr_result, inplace=not output_values_require_grad, **sparse_bsr_options)
    else:
        if not fused_mapped_atomic:
            if triplet_map is not None:
                bsr_set_from_mapped_values(bsr_result, triplet_map, triplet_values, reduction="gather")
            else:
                if capacity_policy == _BSR_CAPACITY_REUSE and topology == "compact":
                    _require_bsr_capacity(bsr_result, nnz, "fem.integrate()")
                built_map = None
                if mapped_bsr:
                    # Rebuild the cached map in place when possible. Otherwise, allocate new storage:
                    # the map is retained by _fem_bsr_triplet_maps, so its storage must not be owned
                    # by a captured graph. Only the allocation leaves the graph; the map is still built
                    # by captured work.
                    built_map = _fem_bsr_triplet_maps.get(bsr_result)
                    if built_map is None or built_map.capacity < nnz:
                        with _persistent_allocation_scope(device, device.is_cuda and device.is_capturing):
                            built_map = BsrTripletMap(capacity=nnz, device=device)
                bsr_set_from_triplets(
                    bsr_result,
                    rows=triplet_rows,
                    columns=triplet_cols,
                    values=triplet_values,
                    build_mapping=built_map,
                    **sparse_bsr_options,
                )
                if mapped_bsr:
                    _fem_bsr_triplet_maps[bsr_result] = built_map

        if triplet_rows is not None:
            triplet_rows.release()
        if not fused_mapped_atomic:
            triplet_values.release()
        if triplet_cols is not None:
            triplet_cols.release()

    if add_to_output:
        bsr_axpy(y=output, x=bsr_result, topology=topology)
    else:
        output = bsr_result

    return output


_NODE_OPERATORS = {
    operator.at_node,
    operator.node_count,
    operator.node_index,
    operator.node_inner_weight,
    operator.node_outer_weight,
    operator.node_inner_weight_gradient,
    operator.node_outer_weight_gradient,
}


def _pick_assembly_strategy(assembly: str | None, operators: dict[str, set[Operator]], arguments: IntegrandArguments):
    if assembly is not None:
        if assembly not in ("generic", "nodal", "dispatch", "matrix_free"):
            raise ValueError(f"Invalid assembly strategy'{assembly}'")
        return assembly

    test_operators = operators.get(arguments.test_name, set())
    trial_operators = operators.get(arguments.trial_name, set())

    uses_virtual_node_operator = _NODE_OPERATORS & (test_operators | trial_operators)

    return "generic" if uses_virtual_node_operator else "dispatch"


def _check_matrix_free_arguments(
    integrand: Integrand,
    arguments: IntegrandArguments,
    trial: TrialField | None,
    output: Any,
    add: bool,
    bsr_options: dict[str, Any] | None,
):
    if trial is None:
        raise ValueError("assembly='matrix_free' requires a bilinear form, with both test and trial fields")
    if output is not None or add:
        raise ValueError("assembly='matrix_free' returns a new linear operator and does not accept 'output' or 'add'")
    if bsr_options is not None:
        raise ValueError("assembly='matrix_free' does not build a sparse matrix and does not accept 'bsr_options'")

    test_operators = integrand.operators.get(arguments.test_name, set())
    trial_operators = integrand.operators.get(arguments.trial_name, set())
    node_operators = _NODE_OPERATORS & (test_operators | trial_operators)
    if node_operators:
        names = ", ".join(sorted(op.name for op in node_operators))
        raise ValueError(
            f"assembly='matrix_free' cannot evaluate node operators ({names}) on test or trial fields in integrand "
            f"'{integrand.name}'; use 'generic' or 'nodal' assembly instead"
        )


def integrate(
    integrand: Integrand,
    domain: GeometryDomain | None = None,
    quadrature: Quadrature | None = None,
    fields: dict[str, FieldLike] | None = None,
    values: dict[str, Any] | None = None,
    accumulate_dtype: type = wp.float64,
    output_dtype: type | None = None,
    output: BsrMatrix | wp.array | None = None,
    device=None,
    temporary_store: cache.TemporaryStore | None = None,
    kernel_options: dict[str, Any] | None = None,
    assembly: str | None = None,
    add: bool = False,
    bsr_options: dict[str, Any] | None = None,
    differentiation: str | None = None,
    differentiation_options: dict[str, Any] | None = None,
):
    """
    Integrates a constant, linear or bilinear form, and returns a scalar, array, or sparse matrix, respectively.

    With ``assembly="matrix_free"``, bilinear forms are returned as a :class:`warp.optim.linear.LinearOperator`
    instead of a sparse matrix. Rebuild the operator when the integrand inputs, geometry, spaces, or quadrature
    change. Applications reuse the same scratch storage and must run serially when using CUDA streams.

    Args:
        integrand: Form to be integrated, must have :func:`integrand` decorator
        domain: Integration domain. If None, deduced from fields
        quadrature: Quadrature formula. If None, deduced from domain and fields degree.
        fields: Discrete, test, trial, and bound fields to be passed to the integrand. Keys in the dictionary must match integrand parameter names.
        values: Additional variable values to be passed to the integrand, can be of any type accepted by warp kernel launches. Keys in the dictionary must match integrand parameter names.
        temporary_store: shared pool from which to allocate temporary arrays
        accumulate_dtype: Scalar type to be used for accumulating integration samples
        output: Sparse matrix or warp array into which to store the result of the integration.
          For linear forms the array must hold at least ``node_count`` rows, where ``node_count`` is the number of
          nodes in the test field's space partition. If the test field has ``node_dof_count`` degrees of freedom per
          node, the accepted layouts are: a contiguous 1-D array of vectors of length ``node_dof_count``; a 2-D
          scalar array with at least ``node_count`` rows and exactly ``node_dof_count`` columns; or a contiguous 1-D
          scalar array with at least ``node_count * node_dof_count`` entries, which is interpreted as the flattened
          2-D layout. 1-D outputs are reinterpreted as a 2-D view of the underlying memory, so strided (non-contiguous)
          1-D vector arrays are not supported. Any other scalar layout (a mismatched last dimension, an undersized or
          non-contiguous flat array, or more than two dimensions) raises ``RuntimeError`` before the integration is
          launched.
        output_dtype: Scalar type for returned results if `output` is not provided. If None, defaults to the geometry's scalar type (``wp.float32`` or ``wp.float64``)
        device: Device on which to perform the integration
        kernel_options: Overloaded options to be passed to the kernel builder (e.g, ``{"enable_backward": True}``)
        assembly: Specifies the strategy for assembling the integrated vector or matrix:
            - "nodal": For linear or bilinear forms, use the test function nodes as the quadrature points. Assumes Lagrange interpolation functions are used, and no differential or DG operator is evaluated on the test or trial functions.
            - "generic": Single-pass integration and shape-function evaluation. Makes no assumption about the integrand's content, but may lead to many redundant computations.
            - "dispatch": For linear or bilinear forms, first evaluate the form at quadrature points then dispatch to nodes in a second pass. More efficient for integrands that are expensive to evaluate. Incompatible with `at_node` and `node_index` operators on test or trial functions.
            - "matrix_free": For bilinear forms only, evaluate the form at quadrature points as in "dispatch", but instead of assembling a sparse matrix, return a :class:`warp.optim.linear.LinearOperator` that applies the form to vectors (for instance in :func:`warp.optim.linear.cg`). The operator has the same shape and accepts the same vectors as the matrix that "dispatch" would assemble, and stores the per-quadrature-point values for its whole lifetime. Sums are computed in the geometry's scalar type, regardless of ``accumulate_dtype``. The operator must be rebuilt when the geometry, spaces, quadrature, fields or values change; it must not be applied concurrently on several CUDA streams, and if built during CUDA graph capture, it may only be used within that capture. Has the same restrictions as "dispatch", and cannot be combined with ``output``, ``add`` or ``bsr_options``.
            - `None` (default): Automatically picks a suitable assembly strategy (either "generic" or "dispatch")
        add: If True and `output` is provided, add the integration result to `output` instead of replacing its content
        bsr_options: Additional options to be passed to the sparse matrix construction algorithm.
          See :func:`warp.sparse.bsr_set_from_triplets()` and :func:`warp.sparse.bsr_compress()`.
          In addition to sparse options, ``capacity="auto"`` allows FEM to grow sparse storage as needed, while
          ``capacity="reuse"`` requires existing ``output`` arrays to be large enough and does not grow them.
          Omitting ``construction`` uses ``"triplets"``. ``construction="auto"`` opts into automatic
          selection of a suitable construction method, whose choices may change in future releases;
          currently it uses row compression for bilinear assembly when possible.
          ``construction="triplets"`` forces temporary COO triplet construction, while
          ``construction="row_compress"`` forces row-ordered candidate writes followed by
          :func:`warp.sparse.bsr_compress()`. For row compression, :func:`warp.sparse.bsr_compress()`
          uses ``inplace=False`` when ``output.values.requires_grad`` is true; non-differentiable outputs use
          in-place compression for the lowest memory overhead.
          ``construction="mapped"`` assembles from triplets and caches the resulting triplet-to-block map
          (see ``build_mapping`` in :func:`warp.sparse.bsr_set_from_triplets`) when ``capacity="auto"``;
          calls with ``capacity="reuse"`` on the same output matrix then skip topology construction and
          perform atomic-free gather reduction through the cached map.
          ``construction="mapped_atomic"`` reuses the same map and fuses atomic accumulation directly into
          the integration kernel, avoiding temporary triplet-value storage. Its floating-point
          accumulation order is non-deterministic; use ``construction="mapped"`` when run-to-run
          deterministic reduction is required.
          Both mapped policies require compact topology. They are intended for repeated assembly whose mesh,
          spaces, restrictions, and quadrature topology remain unchanged; call again with ``capacity="auto"``
          to rebuild the map after any of those change. Building the map does not synchronize with the host;
          calling ``output.nnz_sync()`` once after it has been built tightens the launch dimensions of
          subsequent mapped assemblies.
          Between mapped calls, no other operation may modify the output matrix, including another
          :func:`integrate` or :func:`interpolate` call writing through a different assembly strategy, and
          the mapped assembly strategy must remain unchanged. Non-mapped FEM writes invalidate the cached map,
          but in-place changes made by custom kernels or external libraries cannot be detected; violating this
          requirement has undefined behavior.
        differentiation: Method for differentiating an energy with bound fields, one of
            ``"finite_difference"``, ``"jets"``, or ``"reverse_over_forward"``. Jets evaluate the bound fields as
            forward-mode :func:`warp.JetSpace` values, so the energy and any function it calls must accept jets, for
            instance by using ``Any`` argument types. Tangent matrices use :func:`warp.JetSpace2`, which
            supports scalar and vector values but not matrices, such as the gradient of a vector field.
            ``"reverse_over_forward"`` computes residuals like ``"jets"``. Tangent matrices instead use
            first-order jets along each local trial component and differentiate them in reverse with
            :func:`warp.grad`, so matrix values are supported and the state per quadrature point grows linearly,
            not quadratically, with the number of local components. Generic assembly differentiates one test and
            trial pair at a time. These tangents cannot be recorded on a :class:`warp.Tape`, and leave the
            gradient buffers of the arrays they read untouched.
        differentiation_options: Method-specific options. ``"jets"`` and ``"reverse_over_forward"`` take no options. For ``"finite_difference"``,
            ``test_step`` is required and ``trial_step`` is required for a tangent matrix.
            Any supplied steps must be positive finite numbers. The steps
            are applied at runtime and do not affect kernel specialization. Centered second
            differences can lose accuracy through cancellation, especially with float32 fields.
    """
    if fields is None:
        fields = {}

    if values is None:
        values = {}

    device = wp.get_device(device)

    if not isinstance(integrand, Integrand):
        raise ValueError("integrand must be tagged with @warp.fem.integrand decorator")

    # test, test_name, trial, trial_name = _get_test_and_trial_fields(fields)
    arguments = _parse_integrand_arguments(integrand, fields)
    differentiation_options = _normalize_differentiation_options(
        differentiation, differentiation_options, trial_required=arguments.trial is not None
    )

    bound_fields = [field for field in arguments.field_args.values() if isinstance(field, BoundField)]
    if bound_fields and differentiation is None:
        raise ValueError("Bound fields require an explicit differentiation method")
    if differentiation is not None:
        if not bound_fields:
            raise ValueError("Energy differentiation requires at least one bound field")
        if any(isinstance(field, (TestField, TrialField)) for field in arguments.field_args.values()):
            raise ValueError("Differentiated energy forms cannot mix bound and unbound test or trial fields")
    if differentiation == "reverse_over_forward" and arguments.trial is None:
        # Residuals are one forward pass; reverse mode only enters for tangents
        differentiation = "jets"
    if differentiation == "finite_difference":
        reserved = {"_fd_test_step", "_fd_trial_step"}
        if reserved.intersection(values) or reserved.intersection(arguments.value_args):
            raise ValueError("Integrand parameters and values cannot use reserved finite-difference step names")
    elif differentiation == "reverse_over_forward":
        if wp._src.context.runtime.tape is not None:
            raise RuntimeError(
                "reverse_over_forward tangents cannot be recorded on a wp.Tape, since their kernels run a reverse "
                "sweep internally and have no backward pass"
            )
        # Tangents only; the reverse sweep needs an output to differentiate, and residuals need none
        for name, field in arguments.field_args.items():
            if isinstance(field, BoundField):
                arguments.field_args[name] = field._with_reverse_over_forward()
    elif differentiation == "jets":
        # First-order jets give residuals; tangents need the mixed second derivative
        jet_order = 1 if arguments.trial is None else 2
        for name, field in arguments.field_args.items():
            if isinstance(field, BoundField):
                arguments.field_args[name] = field._with_jets(jet_order)

    test = arguments.test
    trial = arguments.trial
    if trial is not None:
        if test is None:
            raise ValueError("A trial field cannot be provided without a test field")
        if test.domain != trial.domain:
            raise ValueError("Incompatible test and trial domains")

    if domain is None:
        if quadrature is not None:
            domain = quadrature.domain
        elif test is not None:
            domain = test.domain

    if domain is None:
        raise ValueError("Must provide at least one of domain, quadrature, or test field")
    if test is not None and domain != test.domain:
        raise NotImplementedError("Mixing integration and test domain is not supported yet")

    if add and output is None:
        raise ValueError("An 'output' array or matrix needs to be provided for add=True")

    if arguments.domain_name is not None:
        arguments.field_args[arguments.domain_name] = domain

    _find_integrand_operators(integrand, arguments.field_args)
    _check_domain_operators(integrand, domain, arguments.domain_name, device)
    if differentiation == "jets":
        _check_jet_operators(integrand, arguments.field_args)

    if bound_fields and assembly == "nodal":
        raise NotImplementedError("Bound-field differentiation supports generic and dispatch assembly only")
    assembly = _pick_assembly_strategy(assembly, arguments=arguments, operators=integrand.operators)
    # print("assembly for ", integrand.name, ":", strategy)

    jet_layout = None
    # Jets and reverse-over-forward evaluate dispatched energies once per quadrature point
    batched_local = False

    matrix_free = assembly == "matrix_free"
    if matrix_free:
        _check_matrix_free_arguments(integrand, arguments, trial, output, add, bsr_options)
        assembly = "dispatch"

    if assembly == "dispatch":
        if test is not None:
            test = LocalTestField(test)
        if trial is not None:
            trial = LocalTrialField(trial)
        if bound_fields:
            if differentiation in ("jets", "reverse_over_forward"):
                batched_local = True
                test_count, trial_count = _check_local_directions(integrand, arguments, test, trial)
                if differentiation == "jets":
                    jet_layout = _make_batched_jet_layout(arguments, test, trial, test_count, trial_count)
            # Directions live inside bindings, which keep evaluating the current field
            for name, field in arguments.field_args.items():
                if isinstance(field, BoundField):
                    arguments.field_args[name] = field._rebind(
                        test if field.test is not None else None,
                        trial if field.trial is not None else None,
                        jet_layout,
                    )
        else:
            if test is not None:
                arguments.field_args[arguments.test_name] = test
            if trial is not None:
                arguments.field_args[arguments.trial_name] = trial

    if assembly == "nodal":
        if quadrature is not None:
            raise ValueError("Cannot specify quadrature for nodal integration")

        if test is None:
            raise ValueError("Nodal integration requires specifying a test function")

        if not test.space.basis.supports_nodal_assembly or (
            trial is not None and not trial.space.basis.supports_nodal_assembly
        ):
            raise ValueError(
                "Nodal assembly is not supported for a constrained basis, since hanging nodes are not nodes of "
                "this basis. For Dirichlet projectors and values, assemble with assembly='nodal' on a function "
                "space built from the basis's 'raw_basis', then restrict the results with its "
                "'reduce_dirichlet_projector()' and 'gather_independent_values()' methods. For other forms, use "
                "generic or dispatch assembly"
            )

        if trial is not None and test.space_partition != trial.space_partition:
            raise ValueError(
                "Bilinear nodal integration requires test and trial to be defined on the same function space"
            )
    else:
        if quadrature is None:
            order = sum(field.degree for field in fields.values())
            quadrature = RegularQuadrature(domain=domain, order=order)
        elif domain != quadrature.domain:
            raise ValueError("Incompatible integration and quadrature domain")

    # Canonicalize types
    accumulate_dtype = type_to_warp(accumulate_dtype)
    if output is not None:
        if isinstance(output, BsrMatrix):
            output_dtype = output.scalar_type
        else:
            output_dtype = output.dtype
    elif output_dtype is None:
        output_dtype = type_to_warp(domain.geometry.scalar_type)
    else:
        output_dtype = type_to_warp(output_dtype)

    fused_mapped_atomic = (
        trial is not None
        and bsr_options is not None
        and bsr_options.get("construction") == _BSR_CONSTRUCTION_MAPPED_ATOMIC
        and bsr_options.get("capacity", _BSR_CAPACITY_AUTO) == _BSR_CAPACITY_REUSE
    )
    integrate_kernel_fused_atomic = fused_mapped_atomic and not isinstance(test, LocalTestField)

    kernel, field_arg_values, value_struct_values = _generate_integrate_kernel(
        integrand=integrand,
        domain=domain,
        quadrature=quadrature,
        arguments=arguments,
        test=test,
        trial=trial,
        accumulate_dtype=accumulate_dtype,
        differentiation=differentiation,
        jet_layout=jet_layout,
        batched_local=batched_local,
        output_dtype=output_dtype,
        fused_mapped_atomic=integrate_kernel_fused_atomic,
        kernel_options=kernel_options,
    )

    auxiliary_kernels = (
        None
        if matrix_free
        else _generate_auxiliary_kernels(
            quadrature=quadrature,
            test=test,
            trial=trial,
            accumulate_dtype=accumulate_dtype,
            fused_mapped_atomic=fused_mapped_atomic,
            device=device,
            kernel_options=kernel_options,
        )
    )

    return _launch_integrate_kernel(
        integrand=integrand,
        kernel=kernel,
        auxiliary_kernels=auxiliary_kernels,
        field_arg_values=field_arg_values,
        value_struct_values=value_struct_values,
        domain=domain,
        quadrature=quadrature,
        test=test,
        trial=trial,
        fields=arguments.field_args,
        values=values,
        differentiation_options=differentiation_options,
        batched_local=batched_local,
        accumulate_dtype=accumulate_dtype,
        temporary_store=temporary_store,
        output_dtype=output_dtype,
        output=output,
        add_to_output=add,
        bsr_options=bsr_options,
        device=device,
        kernel_options=kernel_options,
        reverse_over_forward=differentiation == "reverse_over_forward",
        matrix_free=matrix_free,
    )


def get_interpolate_at_nodes_function(
    integrand_func: wp.Function,
    domain: GeometryDomain,
    FieldStruct: Struct,
    ValueStruct: Struct,
    space_restriction: SpaceRestriction,
    dest_basis: FunctionSpace,
    dest_dtype: type | None,
    reduction: str,
):
    SampleType = domain.geometry.sample_type
    local_scalar_type = domain.geometry.scalar_type

    if dest_dtype is None:
        zero_value = float
    else:
        zero_value = type_zero_element(dest_dtype)

    def interpolate_at_nodes_fn(
        element_beg: int,
        element_end: int,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        dest_node_arg: space_restriction.NodeArg,
        dest_basis_arg: dest_basis.BasisArg,
        dest_topo_arg: dest_basis.topology.TopologyArg,
        fields: FieldStruct,
        values: ValueStruct,
    ):
        test_dof_index = NULL_DOF_INDEX
        trial_dof_index = NULL_DOF_INDEX
        node_weight = local_scalar_type(1.0)

        # Volume-weighted average across elements
        # Superfluous if the interpolated function is continuous, but helpful for visualizing discontinuous spaces

        weight_sum = local_scalar_type(0.0)
        val_sum = zero_value()

        for n in range(element_beg, element_end):
            node_element_index = space_restriction.node_element_index(dest_node_arg, n)
            element_index = domain.element_index(domain_index_arg, node_element_index.domain_element_index)

            if n == element_beg:
                node_index = dest_basis.topology.element_node_index(
                    domain_arg,
                    dest_topo_arg,
                    element_index,
                    node_element_index.node_index_in_element,
                )

            coords = dest_basis.node_coords_in_element(
                domain_arg,
                dest_topo_arg,
                dest_basis_arg,
                element_index,
                node_element_index.node_index_in_element,
            )

            if coords[0] != OUTSIDE:
                sample = SampleType(
                    element_index,
                    coords,
                    node_index,
                    node_weight,
                    test_dof_index,
                    trial_dof_index,
                )

                if wp.static(dest_dtype is None):
                    integrand_func(sample, fields, values)
                    if wp.static(reduction == "first"):
                        break
                else:
                    val = dest_dtype(integrand_func(sample, fields, values))

                    if wp.static(reduction == "weighted_average"):
                        vol = domain.element_measure(domain_arg, sample)
                        weight_sum += vol
                        val_sum += vol * val
                    elif wp.static(reduction == "mean"):
                        val_sum += val
                        weight_sum += local_scalar_type(1.0)
                    elif wp.static(reduction == "sum"):
                        val_sum += val
                        weight_sum = local_scalar_type(1.0)
                    elif wp.static(reduction == "max"):
                        val_sum = wp.where(weight_sum > local_scalar_type(0.0), wp.max(val_sum, val), val)
                        weight_sum = local_scalar_type(1.0)
                    elif wp.static(reduction == "min"):
                        val_sum = wp.where(weight_sum > local_scalar_type(0.0), wp.min(val_sum, val), val)
                        weight_sum = local_scalar_type(1.0)
                    elif wp.static(reduction == "first"):
                        val_sum = val
                        weight_sum = local_scalar_type(1.0)
                        break
                    else:
                        raise ValueError("Unsupported reduction method")  # codegen error

        return val_sum, weight_sum

    return interpolate_at_nodes_fn


def _get_dof_value_function(
    space: FunctionSpace,
):
    @cache.dynamic_func(suffix=space.name)
    def _get_dof_value(
        elt_arg: space.topology.ElementArg,
        topo_arg: space.topology.TopologyArg,
        basis_arg: space.basis.BasisArg,
        element_index: int,
        node_index_in_element: int,
        space_value: Any,
    ):
        node_coords = space.basis.node_coords_in_element(
            elt_arg, topo_arg, basis_arg, element_index, node_index_in_element
        )
        node_dual_weight = space.basis.node_dual_weight(
            elt_arg, topo_arg, basis_arg, element_index, node_index_in_element
        )
        local_inverse_value_map = space.local_inverse_value_map_inner(elt_arg, element_index, node_coords)
        dof_value = space.dof_value(space_value, node_dual_weight, local_inverse_value_map)

        return dof_value

    return _get_dof_value


def get_interpolate_at_nodes_kernel(
    interpolate_at_nodes_fn: wp.Function,
    domain: GeometryDomain,
    FieldStruct: Struct,
    ValueStruct: Struct,
    space_restriction: SpaceRestriction,
    dest_space: FunctionSpace,
    dest: DiscreteField | wp.array | None,
):
    if isinstance(dest, DiscreteField):
        dest_arg_type = dest.EvalArg
    elif dest is None:
        dest_arg_type = wp.array(dtype=wp.float32)  # arbitrary
    else:
        dest_arg_type = wp.array(dtype=dest.dtype)

    @wp.func
    def _find_node_in_element(
        element_beg: int,
        element_end: int,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        dest_node_arg: space_restriction.NodeArg,
        dest_basis_arg: dest_space.basis.BasisArg,
        dest_topo_arg: dest_space.topology.TopologyArg,
    ):
        for n in range(element_beg, element_end):
            node_element_index = space_restriction.node_element_index(dest_node_arg, n)
            element_index = domain.element_index(domain_index_arg, node_element_index.domain_element_index)
            coords = dest_space.basis.node_coords_in_element(
                domain_arg,
                dest_topo_arg,
                dest_basis_arg,
                element_index,
                node_element_index.node_index_in_element,
            )
            if coords[0] != OUTSIDE:
                return element_index, node_element_index.node_index_in_element

        return NULL_ELEMENT_INDEX, NULL_NODE_INDEX

    dof_value_fn = _get_dof_value_function(dest_space)

    def interpolate_at_nodes_kernel_fn(
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        dest_node_arg: space_restriction.NodeArg,
        dest_basis_arg: dest_space.basis.BasisArg,
        dest_topo_arg: dest_space.topology.TopologyArg,
        dest_arg: dest_arg_type,
        fields: FieldStruct,
        values: ValueStruct,
    ):
        local_node_index = wp.tid()

        partition_node_index = space_restriction.node_partition_index(dest_node_arg, local_node_index)
        if partition_node_index == NULL_NODE_INDEX:
            return

        element_beg, element_end = space_restriction.node_element_range(dest_node_arg, partition_node_index)
        val_sum, weight_sum = interpolate_at_nodes_fn(
            element_beg,
            element_end,
            domain_arg,
            domain_index_arg,
            dest_node_arg,
            dest_basis_arg,
            dest_topo_arg,
            fields,
            values,
        )

        if wp.static(dest is None):
            return

        if weight_sum > 0.0:
            # Grab first element containing node; there must be at least one since vol_sum != 0
            element_index, node_index_in_element = _find_node_in_element(
                element_beg, element_end, domain_arg, domain_index_arg, dest_node_arg, dest_basis_arg, dest_topo_arg
            )

            dof_value = dof_value_fn(
                domain_arg,
                dest_topo_arg,
                dest_basis_arg,
                element_index,
                node_index_in_element,
                val_sum / weight_sum,
            )

            if wp.static(isinstance(dest, DiscreteField)):
                dest.set_node_value(
                    dest_arg,
                    partition_node_index,
                    dof_value,
                )
            else:
                dest_arg[partition_node_index] = dof_value

    return interpolate_at_nodes_kernel_fn


def get_interpolate_jacobian_at_nodes_kernel(
    integrand_func: wp.Function,
    domain: GeometryDomain,
    FieldStruct: Struct,
    ValueStruct: Struct,
    space_restriction: SpaceRestriction,
    dest_space: FunctionSpace,
    trial: TrialField,
    reduction: str,
):
    SampleType = domain.geometry.sample_type
    local_scalar_type = domain.geometry.scalar_type
    VALUE_SIZE = type_length(dest_space.dof_dtype)
    value_type = type_scalar_type(dest_space.dof_dtype)

    @wp.func
    def get_node_total_weight(
        element_beg: int,
        element_end: int,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        dest_node_arg: space_restriction.NodeArg,
        dest_basis_arg: dest_space.basis.BasisArg,
        dest_topo_arg: dest_space.topology.TopologyArg,
    ):
        vol_sum = local_scalar_type(0.0)
        for n in range(element_beg, element_end):
            node_element_index = space_restriction.node_element_index(dest_node_arg, n)
            element_index = domain.element_index(domain_index_arg, node_element_index.domain_element_index)

            coords = dest_space.basis.node_coords_in_element(
                domain_arg,
                dest_topo_arg,
                dest_basis_arg,
                element_index,
                node_element_index.node_index_in_element,
            )

            if coords[0] != OUTSIDE:
                sample = make_free_sample(element_index, coords)
                if wp.static(reduction == "weighted_average"):
                    vol = domain.element_measure(domain_arg, sample)
                    vol_sum += vol
                elif wp.static(reduction == "mean"):
                    vol_sum += local_scalar_type(1.0)

        return vol_sum

    @wp.func
    def first_sample_element_index(
        element_beg: int,
        element_end: int,
        trial_node: int,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        dest_node_arg: space_restriction.NodeArg,
        dest_basis_arg: dest_space.basis.BasisArg,
        dest_topo_arg: dest_space.topology.TopologyArg,
        trial_topo_arg: trial.space.topology.TopologyArg,
    ):
        for n in range(element_beg, element_end):
            node_element_index = space_restriction.node_element_index(dest_node_arg, n)
            element_index = domain.element_index(domain_index_arg, node_element_index.domain_element_index)
            if trial_node < trial.space.topology.element_node_count(domain_arg, trial_topo_arg, element_index):
                coords = dest_space.basis.node_coords_in_element(
                    domain_arg,
                    dest_topo_arg,
                    dest_basis_arg,
                    element_index,
                    node_element_index.node_index_in_element,
                )
                if coords[0] != OUTSIDE:
                    return n
        return element_end

    dof_value_fn = _get_dof_value_function(dest_space)

    def interpolate_jacobian_kernel_fn(
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        trial_partition_arg: trial.space_partition.PartitionArg,
        max_nodes_per_element: int,
        dest_node_arg: space_restriction.NodeArg,
        dest_basis_arg: dest_space.basis.BasisArg,
        dest_topo_arg: dest_space.topology.TopologyArg,
        fields: FieldStruct,
        values: ValueStruct,
        triplet_rows: wp.array(dtype=int),
        row_offsets: wp.array[int],
        triplet_cols: wp.array(dtype=int),
        triplet_values: wp.array3d(dtype=value_type),
    ):
        local_node_index, trial_node, trial_dof = wp.tid()

        partition_node_index = space_restriction.node_partition_index(dest_node_arg, local_node_index)
        if partition_node_index == NULL_NODE_INDEX:
            return

        element_beg, element_end = space_restriction.node_element_range(dest_node_arg, partition_node_index)

        if wp.static(reduction in ("weighted_average", "mean")):
            weight_sum = get_node_total_weight(
                element_beg,
                element_end,
                domain_arg,
                domain_index_arg,
                dest_node_arg,
                dest_basis_arg,
                dest_topo_arg,
            )

        test_dof_index = NULL_DOF_INDEX
        trial_dof_index = DofIndex(trial_node, trial_dof)
        trial_topo_arg = _get_trial_arg().topo_arg
        node_weight = local_scalar_type(1.0)

        if wp.static(reduction == "first"):
            # Evaluate only the selected entry; a break would skip its backward replay.
            element_beg = first_sample_element_index(
                element_beg,
                element_end,
                trial_node,
                domain_arg,
                domain_index_arg,
                dest_node_arg,
                dest_basis_arg,
                dest_topo_arg,
                trial_topo_arg,
            )
            element_end = wp.min(element_beg + 1, element_end)

        for n in range(element_beg, element_end):
            node_element_index = space_restriction.node_element_index(dest_node_arg, n)
            element_index = domain.element_index(domain_index_arg, node_element_index.domain_element_index)

            if n == element_beg:
                node_index = dest_space.topology.element_node_index(
                    domain_arg,
                    dest_topo_arg,
                    element_index,
                    node_element_index.node_index_in_element,
                )

            element_trial_node_count = trial.space.topology.element_node_count(
                domain_arg, trial_topo_arg, element_index
            )

            if trial_node >= element_trial_node_count:
                continue

            coords = dest_space.basis.node_coords_in_element(
                domain_arg,
                dest_topo_arg,
                dest_basis_arg,
                element_index,
                node_element_index.node_index_in_element,
            )

            if coords[0] == OUTSIDE:
                continue

            sample = SampleType(
                element_index,
                coords,
                node_index,
                node_weight,
                test_dof_index,
                trial_dof_index,
            )
            val = integrand_func(sample, fields, values)

            dof_value = dof_value_fn(
                domain_arg,
                dest_topo_arg,
                dest_basis_arg,
                element_index,
                node_element_index.node_index_in_element,
                val,
            )

            if wp.static(reduction == "first"):
                # COO storage is restriction-ordered; BSR capacity is packed by partition row.
                row_offset = (
                    local_node_index * max_nodes_per_element if triplet_rows else row_offsets[partition_node_index]
                )
                block_offset = row_offset + trial_node
            else:
                if wp.static(reduction == "weighted_average"):
                    vol = domain.element_measure(domain_arg, sample)
                    dof_value *= vol / weight_sum
                elif wp.static(reduction == "mean"):
                    dof_value /= weight_sum

                block_offset = n * max_nodes_per_element + trial_node

            for k in range(VALUE_SIZE):
                triplet_values[block_offset, k, trial_dof] = basis_coefficient(dof_value, k)

            if trial_dof == 0:
                trial_node_index = trial.space_partition.partition_node_index(
                    trial_partition_arg,
                    trial.space.topology.element_node_index(domain_arg, trial_topo_arg, element_index, trial_node),
                )
                if triplet_rows:
                    triplet_rows[block_offset] = partition_node_index
                triplet_cols[block_offset] = trial_node_index

    return interpolate_jacobian_kernel_fn


def get_interpolate_at_quadrature_kernel(
    integrand_func: wp.Function,
    domain: GeometryDomain,
    quadrature: Quadrature,
    FieldStruct: Struct,
    ValueStruct: Struct,
    value_type: type | None,
):
    SampleType = domain.geometry.sample_type

    def interpolate_at_quadrature_kernel_fn(
        qp_arg: quadrature.Arg,
        qp_element_index_arg: quadrature.ElementIndexArg,
        domain_arg: quadrature.domain.ElementArg,
        domain_index_arg: quadrature.domain.ElementIndexArg,
        fields: FieldStruct,
        values: ValueStruct,
        result: wp.array(dtype=wp.float32 if value_type is None else value_type),
    ):
        qp_eval_index = wp.tid()
        domain_element_index, qp = quadrature.evaluation_point_element_index(qp_element_index_arg, qp_eval_index)
        if domain_element_index == NULL_ELEMENT_INDEX:
            return

        element_index = domain.element_index(domain_index_arg, domain_element_index)
        if element_index == NULL_ELEMENT_INDEX:
            return

        test_dof_index = NULL_DOF_INDEX
        trial_dof_index = NULL_DOF_INDEX

        coords = quadrature.point_coords(domain_arg, qp_arg, domain_element_index, element_index, qp)
        qp_weight = quadrature.point_weight(domain_arg, qp_arg, domain_element_index, element_index, qp)
        qp_index = quadrature.point_index(domain_arg, qp_arg, domain_element_index, element_index, qp)

        sample = SampleType(element_index, coords, qp_index, qp_weight, test_dof_index, trial_dof_index)

        if wp.static(value_type is None):
            integrand_func(sample, fields, values)
        else:
            result[qp_index] = integrand_func(sample, fields, values)

    return interpolate_at_quadrature_kernel_fn


def get_interpolate_jacobian_at_quadrature_kernel(
    integrand_func: wp.Function,
    domain: GeometryDomain,
    quadrature: Quadrature,
    FieldStruct: Struct,
    ValueStruct: Struct,
    trial: TrialField,
    value_size: int,
    value_type: type,
):
    VALUE_SIZE = wp.constant(value_size)
    SampleType = domain.geometry.sample_type

    def interpolate_jacobian_kernel_fn(
        qp_arg: quadrature.Arg,
        qp_element_index_arg: quadrature.ElementIndexArg,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        trial_partition_arg: trial.space_partition.PartitionArg,
        trial_topology_arg: trial.space_partition.space_topology.TopologyArg,
        max_nodes_per_element: int,
        fields: FieldStruct,
        values: ValueStruct,
        triplet_rows: wp.array(dtype=int),
        triplet_cols: wp.array(dtype=int),
        triplet_values: wp.array3d(dtype=value_type),
    ):
        qp_eval_index, trial_node, trial_dof = wp.tid()
        domain_element_index, qp = quadrature.evaluation_point_element_index(qp_element_index_arg, qp_eval_index)
        if domain_element_index == NULL_ELEMENT_INDEX:
            return

        element_index = domain.element_index(domain_index_arg, domain_element_index)
        if element_index == NULL_ELEMENT_INDEX:
            return

        element_trial_node_count = trial.space.topology.element_node_count(
            domain_arg, trial_topology_arg, element_index
        )

        qp_coords = quadrature.point_coords(domain_arg, qp_arg, domain_element_index, element_index, qp)
        qp_weight = quadrature.point_weight(domain_arg, qp_arg, domain_element_index, element_index, qp)
        qp_index = quadrature.point_index(domain_arg, qp_arg, domain_element_index, element_index, qp)

        block_offset = qp_index * max_nodes_per_element + trial_node

        test_dof_index = NULL_DOF_INDEX
        trial_dof_index = DofIndex(trial_node, trial_dof)

        sample = SampleType(element_index, qp_coords, qp_index, qp_weight, test_dof_index, trial_dof_index)
        val = integrand_func(sample, fields, values)

        for k in range(VALUE_SIZE):
            triplet_values[block_offset, k, trial_dof] = basis_coefficient(val, k)

        if trial_dof == 0:
            if trial_node < element_trial_node_count:
                trial_node_index = trial.space_partition.partition_node_index(
                    trial_partition_arg,
                    trial.space.topology.element_node_index(domain_arg, trial_topology_arg, element_index, trial_node),
                )
            else:
                trial_node_index = NULL_NODE_INDEX  # will get ignored when converting to bsr
            if triplet_rows:
                triplet_rows[block_offset] = qp_index
            triplet_cols[block_offset] = trial_node_index

    return interpolate_jacobian_kernel_fn


def get_interpolate_free_kernel(
    integrand_func: wp.Function,
    domain: GeometryDomain,
    FieldStruct: Struct,
    ValueStruct: Struct,
    value_type: type,
):
    SampleType = domain.geometry.sample_type
    CoordsType = domain.geometry.coords_type
    scalar = domain.geometry.scalar_type

    def interpolate_free_nonvalued_kernel_fn(
        dim: int,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        fields: FieldStruct,
        values: ValueStruct,
        result: wp.array(dtype=float),
    ):
        qp_index = wp.tid()
        qp_weight = scalar(1.0) / scalar(dim)
        element_index = NULL_ELEMENT_INDEX
        coords = CoordsType(scalar(OUTSIDE))

        test_dof_index = NULL_DOF_INDEX
        trial_dof_index = NULL_DOF_INDEX

        sample = SampleType(element_index, coords, qp_index, qp_weight, test_dof_index, trial_dof_index)
        integrand_func(sample, fields, values)

    def interpolate_free_kernel_fn(
        dim: int,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        fields: FieldStruct,
        values: ValueStruct,
        result: wp.array(dtype=value_type),
    ):
        qp_index = wp.tid()
        qp_weight = scalar(1.0) / scalar(dim)
        element_index = NULL_ELEMENT_INDEX
        coords = CoordsType(scalar(OUTSIDE))

        test_dof_index = NULL_DOF_INDEX
        trial_dof_index = NULL_DOF_INDEX

        sample = SampleType(element_index, coords, qp_index, qp_weight, test_dof_index, trial_dof_index)

        result[qp_index] = integrand_func(sample, fields, values)

    return interpolate_free_nonvalued_kernel_fn if value_type is None else interpolate_free_kernel_fn


def _generate_interpolate_kernel(
    integrand: Integrand,
    domain: GeometryDomain,
    dest: DiscreteField | wp.array | BsrMatrix | None,
    dest_space: FunctionSpace | None,
    space_restriction: SpaceRestriction | None,
    quadrature: Quadrature | None,
    reduction: str,
    arguments: IntegrandArguments,
    kernel_options: dict[str, Any] | None = None,
) -> wp.Kernel:
    _notify_operator_usage(integrand, arguments.field_args)

    # Check if kernel exist in cache
    field_names = tuple((k, f.name) for k, f in arguments.field_args.items())

    kernel_suffix = ("itp", *field_names, domain.name, concrete_array_type(dest).__name__)

    if space_restriction is not None:
        kernel_suffix = (kernel_suffix, space_restriction.space_partition.name, reduction)
    elif quadrature is not None:
        kernel_suffix = (kernel_suffix, quadrature.name)

    if dest_space is None:
        dest_dtype = dest.dtype if dest else None
        type_str = cache.pod_type_key(dest_dtype) if dest_dtype else ""
        kernel_suffix = (kernel_suffix, type_str)
    else:
        dest_dtype = dest_space.dtype if dest else None
        kernel_suffix = (kernel_suffix, dest_space.name)

    if arguments.trial_name:
        trial = arguments.field_args[arguments.trial_name]
        kernel_suffix = (kernel_suffix, trial.name)
    else:
        trial = None

    kernel, field_arg_values, value_struct_values = cache.get_integrand_kernel(
        integrand=integrand,
        suffix=kernel_suffix,
        kernel_options=kernel_options,
    )
    if kernel is not None:
        return kernel, field_arg_values, value_struct_values

    # Generate field struct
    FieldStruct = _gen_field_struct(arguments.field_args)
    ValueStruct = cache.get_argument_struct(arguments.value_args)

    # Not found in cache, transform integrand and generate kernel
    _check_field_compat(integrand, arguments, domain)

    integrand_func = IntegrandTransformer.apply(
        integrand, arguments.field_args, sample_type=domain.geometry.sample_type
    )

    # Generate interpolation kernel
    if space_restriction is not None:
        if dest_space.element_kind != domain.element_kind:
            raise ValueError(
                f"Incompatible space and domain element kinds for space restriction in interpolation of {integrand.name}. Maybe a missing `.trace()`?"
            )
        if dest_space.geometry != domain.geometry:
            raise ValueError(
                f"Incompatible space and domain geometries for space restriction in interpolation of {integrand.name}"
            )

        if trial is None:
            # need to split into kernel + function for differentiability
            interpolate_fn = get_interpolate_at_nodes_function(
                integrand_func,
                domain,
                FieldStruct=FieldStruct,
                ValueStruct=ValueStruct,
                space_restriction=space_restriction,
                dest_basis=dest_space.basis,
                dest_dtype=dest_dtype,
                reduction=reduction,
            )

            interpolate_fn = cache.get_integrand_function(
                integrand=integrand,
                func=interpolate_fn,
                suffix=kernel_suffix,
                code_transformers=[
                    PassFieldArgsToIntegrand(
                        arg_names=integrand.argspec.args, parsed_args=arguments, integrand_func=integrand_func
                    )
                ],
            )

            interpolate_kernel_fn = get_interpolate_at_nodes_kernel(
                interpolate_fn,
                domain,
                FieldStruct=FieldStruct,
                ValueStruct=ValueStruct,
                space_restriction=space_restriction,
                dest_space=dest_space,
                dest=dest,
            )
        else:
            interpolate_kernel_fn = get_interpolate_jacobian_at_nodes_kernel(
                integrand_func,
                domain,
                FieldStruct=FieldStruct,
                ValueStruct=ValueStruct,
                space_restriction=space_restriction,
                reduction=reduction,
                dest_space=dest_space,
                trial=trial,
            )
    elif quadrature is not None:
        if trial is None:
            interpolate_kernel_fn = get_interpolate_at_quadrature_kernel(
                integrand_func,
                domain=domain,
                quadrature=quadrature,
                value_type=dest_dtype,
                FieldStruct=FieldStruct,
                ValueStruct=ValueStruct,
            )
        else:
            interpolate_kernel_fn = get_interpolate_jacobian_at_quadrature_kernel(
                integrand_func,
                domain=domain,
                quadrature=quadrature,
                FieldStruct=FieldStruct,
                ValueStruct=ValueStruct,
                trial=trial,
                value_size=dest.block_shape[0],
                value_type=dest.scalar_type,
            )
    else:
        interpolate_kernel_fn = get_interpolate_free_kernel(
            integrand_func,
            domain=domain,
            value_type=dest_dtype,
            FieldStruct=FieldStruct,
            ValueStruct=ValueStruct,
        )

    kernel, _FieldStruct, _ValueStruct = cache.get_integrand_kernel(
        integrand=integrand,
        kernel_fn=interpolate_kernel_fn,
        suffix=kernel_suffix,
        kernel_options=kernel_options,
        code_transformers=[
            PassFieldArgsToIntegrand(
                arg_names=integrand.argspec.args, parsed_args=arguments, integrand_func=integrand_func
            )
        ],
        FieldStruct=FieldStruct,
        ValueStruct=ValueStruct,
    )

    return kernel, FieldStruct(), ValueStruct()


def _allocate_interpolate_jacobian_triplets(
    evaluation_point_count: int,
    point_index_count: int,
    trial: TrialField,
    dest: BsrMatrix,
    temporary_store: cache.TemporaryStore | None,
):
    _validate_interpolate_jacobian_dest(
        point_index_count=point_index_count,
        trial=trial,
        dest=dest,
    )

    nnz = evaluation_point_count * trial.space.topology.MAX_NODES_PER_ELEMENT

    device = dest.device
    triplet_rows = cache.borrow_temporary(temporary_store, shape=(nnz,), dtype=int, device=device)
    triplet_cols = cache.borrow_temporary(temporary_store, shape=(nnz,), dtype=int, device=device)
    triplet_values = cache.borrow_temporary(
        temporary_store,
        dtype=dest.scalar_type,
        shape=(nnz, *dest.block_shape),
        device=device,
        requires_grad=dest.values.requires_grad,
    )
    triplet_rows.fill_(-1)
    return triplet_rows, triplet_cols, triplet_values


def _validate_interpolate_jacobian_dest(
    point_index_count: int,
    trial: TrialField,
    dest: BsrMatrix,
):
    if dest.nrow != point_index_count or dest.ncol != trial.space_partition.node_count():
        raise RuntimeError(
            f"'dest' matrix must have {point_index_count} rows and {trial.space_partition.node_count()} columns of blocks"
        )
    if dest.block_shape[1] != trial.node_dof_count:
        raise RuntimeError(f"'dest' matrix blocks must have {trial.node_dof_count} columns")


@wp.kernel(enable_backward=False)
def _fill_interpolate_bsr_row_capacities(
    partition_node_indices: wp.array[int],
    max_nodes_per_element: int,
    row_capacities: wp.array[int],
):
    row = partition_node_indices[wp.tid()]
    if row != NULL_NODE_INDEX:
        row_capacities[row] = max_nodes_per_element


def _interpolate_jacobian_row_compress_storage(
    dest: BsrMatrix,
    capacity_nnz: int,
    capacity_policy: str,
):
    if capacity_policy == _BSR_CAPACITY_AUTO:
        dest.notify_nnz_changed(nnz=capacity_nnz)
    else:
        _require_bsr_capacity(dest, capacity_nnz, "fem.interpolate()")
        dest.nnz = capacity_nnz

    candidate_columns = dest.columns[:capacity_nnz]
    candidate_columns.fill_(-1)
    candidate_values = _bsr_values_as_3d_array(dest.values[:capacity_nnz], dest.block_shape)
    return None, candidate_columns, candidate_values


def _launch_interpolate_kernel(
    integrand: Integrand,
    kernel: wp.kernel,
    field_arg_values: StructInstance,
    value_struct_values: StructInstance,
    domain: GeometryDomain,
    dest: DiscreteField | wp.array | BsrMatrix | None,
    dest_space: FunctionSpace | None,
    space_restriction: SpaceRestriction | None,
    quadrature: Quadrature | None,
    reduction: str,
    dim: int,
    trial: TrialField | None,
    fields: dict[str, FieldLike],
    values: dict[str, Any],
    temporary_store: cache.TemporaryStore | None,
    bsr_options: dict[str, Any] | None,
    device,
) -> wp.Kernel:
    # Set-up launch arguments
    elt_arg = domain.element_arg_value(device=device)
    elt_index_arg = domain.element_index_arg_value(device=device)

    sparse_bsr_options, capacity_policy, construction_policy = _normalize_fem_bsr_options(bsr_options)
    if construction_policy in (_BSR_CONSTRUCTION_MAPPED, _BSR_CONSTRUCTION_MAPPED_ATOMIC):
        raise NotImplementedError(
            "Mapped BSR construction is currently supported by fem.integrate() bilinear assembly only"
        )
    if isinstance(dest, BsrMatrix):
        # Sparse interpolation may rewrite topology data without replacing its
        # arrays, which invalidates any contribution map cached by integrate().
        _fem_bsr_triplet_maps.pop(dest, None)
    topology = sparse_bsr_options.get("topology", "compact")
    padded_bsr = topology == "padded"
    dest_values_require_grad = isinstance(dest, BsrMatrix) and dest.values.requires_grad
    row_compress_bsr = construction_policy in (_BSR_CONSTRUCTION_ROW_COMPRESS, _BSR_CONSTRUCTION_AUTO)

    _fill_integrand_arguments(integrand, fields, values, field_arg_values, value_struct_values, device)

    if space_restriction is not None:
        dest_space_restriction_arg = space_restriction.node_arg_value(device=device)
        dest_basis_arg = dest_space.basis.basis_arg_value(device=device)
        dest_topo_arg = dest_space.topology.topo_arg_value(device=device)

        interpolation_point_count = space_restriction.node_count()

        if trial is None:
            if isinstance(dest, DiscreteField):
                dest_eval_arg = dest.eval_arg_value(device=device)
            else:
                dest_eval_arg = dest

            wp.launch(
                kernel=kernel,
                dim=interpolation_point_count,
                inputs=[
                    elt_arg,
                    elt_index_arg,
                    dest_space_restriction_arg,
                    dest_basis_arg,
                    dest_topo_arg,
                    dest_eval_arg,
                    field_arg_values,
                    value_struct_values,
                ],
                device=device,
            )
        else:
            trial_partition_arg = trial.space_partition.partition_arg_value(device)
            trial_topology_arg = trial.space_partition.space_topology.topo_arg_value(device)
            max_nodes_per_element = trial.space.topology.MAX_NODES_PER_ELEMENT
            evaluation_point_count = (
                space_restriction.node_count() if reduction == "first" else space_restriction.total_node_element_count()
            )

            if row_compress_bsr:
                _validate_interpolate_jacobian_dest(
                    point_index_count=space_restriction.space_partition.node_count(),
                    trial=trial,
                    dest=dest,
                )
                if reduction == "first":
                    capacity_nnz = evaluation_point_count * max_nodes_per_element
                    if capacity_policy == _BSR_CAPACITY_REUSE:
                        _require_bsr_capacity(dest, capacity_nnz, "fem.interpolate()")
                    row_capacities = cache.borrow_temporary(temporary_store, shape=dest.nrow, dtype=int, device=device)
                    row_capacities.zero_()
                    wp.launch(
                        _fill_interpolate_bsr_row_capacities,
                        dim=interpolation_point_count,
                        inputs=[space_restriction.node_partition_indices(), max_nodes_per_element],
                        outputs=[row_capacities],
                        device=device,
                        record_tape=False,
                    )
                    bsr_set_zero(dest, topology="padded", row_capacity=row_capacities, nnz_capacity=capacity_nnz)
                    wp.copy(dest.row_counts, row_capacities)
                    row_capacities.release()
                else:
                    capacity_nnz = evaluation_point_count * max_nodes_per_element
                    bsr_set_zero(dest, topology="padded")
                    wp.launch(
                        _fill_integrate_bsr_offsets_from_row_groups,
                        dim=dest.nrow + 1,
                        device=dest.device,
                        inputs=[
                            dest.nrow,
                            space_restriction.partition_element_offsets(),
                            max_nodes_per_element,
                            dest.offsets,
                            dest.row_counts,
                        ],
                    )
                triplet_rows, triplet_cols, triplet_values = _interpolate_jacobian_row_compress_storage(
                    dest=dest,
                    capacity_nnz=capacity_nnz,
                    capacity_policy=capacity_policy,
                )
            else:
                triplet_rows, triplet_cols, triplet_values = _allocate_interpolate_jacobian_triplets(
                    evaluation_point_count=evaluation_point_count,
                    point_index_count=space_restriction.space_partition.node_count(),
                    trial=trial,
                    dest=dest,
                    temporary_store=temporary_store,
                )

                if padded_bsr:
                    capacity_nnz = space_restriction.total_node_element_count() * max_nodes_per_element
                    bsr_set_zero(dest, topology="padded")
                    wp.launch(
                        _fill_integrate_bsr_offsets_from_row_groups,
                        dim=dest.nrow + 1,
                        device=dest.device,
                        inputs=[
                            dest.nrow,
                            space_restriction.partition_element_offsets(),
                            max_nodes_per_element,
                            dest.offsets,
                            dest.row_counts,
                        ],
                    )
                    if capacity_policy == _BSR_CAPACITY_AUTO:
                        dest.notify_nnz_changed(nnz=capacity_nnz)
                    else:
                        _require_bsr_capacity(dest, capacity_nnz, "fem.interpolate()")
                        dest.nnz = capacity_nnz
                elif capacity_policy == _BSR_CAPACITY_REUSE:
                    _require_bsr_capacity(dest, evaluation_point_count * max_nodes_per_element, "fem.interpolate()")

            row_offsets = None
            if row_compress_bsr and reduction == "first":
                # Compression rewrites offsets; retain the candidate layout for backward.
                row_offsets = wp.clone(dest.offsets) if dest_values_require_grad else dest.offsets

            wp.launch(
                kernel=kernel,
                dim=(interpolation_point_count, max_nodes_per_element, trial.node_dof_count),
                inputs=[
                    elt_arg,
                    elt_index_arg,
                    trial_partition_arg,
                    max_nodes_per_element,
                    dest_space_restriction_arg,
                    dest_basis_arg,
                    dest_topo_arg,
                    field_arg_values,
                    value_struct_values,
                    triplet_rows,
                    row_offsets,
                    triplet_cols,
                    triplet_values,
                ],
                device=device,
            )

            if row_compress_bsr:
                bsr_compress(dest, inplace=not dest_values_require_grad, **sparse_bsr_options)
            else:
                bsr_set_from_triplets(dest, triplet_rows, triplet_cols, triplet_values, **sparse_bsr_options)

                triplet_rows.release()
                triplet_values.release()
                triplet_cols.release()

        return

    if quadrature is None:
        if dest is not None and (not is_array(dest) or dest.shape[0] != dim):
            raise ValueError(f"dest must be a warp array with {dim} rows")

        wp.launch(
            kernel=kernel,
            dim=dim,
            inputs=[dim, elt_arg, elt_index_arg, field_arg_values, value_struct_values, dest],
            device=device,
        )
        return

    qp_arg = quadrature.arg_value(device)
    qp_eval_count = quadrature.evaluation_point_count()
    qp_index_count = quadrature.total_point_count()

    if qp_eval_count != qp_index_count and dest is not None:
        log_warning(
            f"Quadrature used for interpolation of {integrand.name} has different number of evaluation and indexed points, this may lead to incorrect results",
            category=UserWarning,
            stacklevel=2,
        )

    qp_element_index_arg = quadrature.element_index_arg_value(device)
    if trial is None:
        if dest is not None and (not is_array(dest) or dest.shape[0] != qp_index_count):
            raise ValueError(f"dest must be a warp array with {qp_index_count} rows")

        wp.launch(
            kernel=kernel,
            dim=qp_eval_count,
            inputs=[qp_arg, qp_element_index_arg, elt_arg, elt_index_arg, field_arg_values, value_struct_values, dest],
            device=device,
        )
        return

    trial_partition_arg = trial.space_partition.partition_arg_value(device)
    trial_topology_arg = trial.space_partition.space_topology.topo_arg_value(device)
    max_nodes_per_element = trial.space.topology.MAX_NODES_PER_ELEMENT

    if row_compress_bsr and qp_eval_count != qp_index_count and not padded_bsr:
        if construction_policy == _BSR_CONSTRUCTION_AUTO:
            row_compress_bsr = False
        else:
            raise RuntimeError(
                "fem.interpolate() with bsr_options['construction']='row_compress' requires a quadrature with "
                "matching evaluation and indexed point counts"
            )

    if padded_bsr and qp_eval_count != qp_index_count:
        raise RuntimeError(
            "fem.interpolate() with bsr_options['topology']='padded' requires a quadrature with matching evaluation "
            "and indexed point counts"
        )

    if row_compress_bsr:
        _validate_interpolate_jacobian_dest(point_index_count=qp_index_count, trial=trial, dest=dest)
        capacity_nnz = qp_index_count * max_nodes_per_element
        bsr_set_zero(dest, topology="padded")
        wp.launch(
            _fill_bsr_offsets_with_uniform_capacity,
            dim=dest.nrow + 1,
            device=dest.device,
            inputs=[dest.nrow, max_nodes_per_element, dest.offsets, dest.row_counts],
        )
        triplet_rows, triplet_cols, triplet_values = _interpolate_jacobian_row_compress_storage(
            dest=dest,
            capacity_nnz=capacity_nnz,
            capacity_policy=capacity_policy,
        )
    else:
        triplet_rows, triplet_cols, triplet_values = _allocate_interpolate_jacobian_triplets(
            evaluation_point_count=qp_eval_count,
            point_index_count=qp_index_count,
            trial=trial,
            dest=dest,
            temporary_store=temporary_store,
        )

        if padded_bsr:
            capacity_nnz = qp_index_count * max_nodes_per_element
            bsr_set_zero(dest, topology="padded")
            wp.launch(
                _fill_bsr_offsets_with_uniform_capacity,
                dim=dest.nrow + 1,
                device=dest.device,
                inputs=[dest.nrow, max_nodes_per_element, dest.offsets, dest.row_counts],
            )
            if capacity_policy == _BSR_CAPACITY_AUTO:
                dest.notify_nnz_changed(nnz=capacity_nnz)
            else:
                _require_bsr_capacity(dest, capacity_nnz, "fem.interpolate()")
                dest.nnz = capacity_nnz
        elif capacity_policy == _BSR_CAPACITY_REUSE:
            _require_bsr_capacity(dest, qp_eval_count * max_nodes_per_element, "fem.interpolate()")

    wp.launch(
        kernel=kernel,
        dim=(qp_eval_count, max_nodes_per_element, trial.node_dof_count),
        inputs=[
            qp_arg,
            qp_element_index_arg,
            elt_arg,
            elt_index_arg,
            trial_partition_arg,
            trial_topology_arg,
            max_nodes_per_element,
            field_arg_values,
            value_struct_values,
            triplet_rows,
            triplet_cols,
            triplet_values,
        ],
        device=device,
    )

    if row_compress_bsr:
        bsr_compress(dest, inplace=not dest_values_require_grad, **sparse_bsr_options)
    else:
        bsr_set_from_triplets(dest, triplet_rows, triplet_cols, triplet_values, **sparse_bsr_options)

        triplet_rows.release()
        triplet_values.release()
        triplet_cols.release()


@integrand
def _identity_field(field: Field, s: Sample):
    return field(s)


def interpolate(
    integrand: Integrand | FieldLike,
    dest: DiscreteField | FieldRestriction | wp.array | BsrMatrix | None = None,
    at: Quadrature | SpaceRestriction | GeometryDomain | None = None,
    dest_space: FunctionSpace | None = None,
    dim: int | None = None,
    fields: dict[str, FieldLike] | None = None,
    values: dict[str, Any] | None = None,
    reduction: str = "weighted_average",
    device=None,
    kernel_options: dict[str, Any] | None = None,
    temporary_store: cache.TemporaryStore | None = None,
    bsr_options: dict[str, Any] | None = None,
):
    """
    Interpolates a function at a finite set of sample points and optionally assigns the result to a discrete field, raw warp array, or sparse matrix.

    Interpolation can be performed either at nodes of a function space (or a restriction of), typically used to set values of a discrete field,
    or at arbitrary points in a domain, for instance using a quadrature formula.

    Args:
        integrand: Function to be interpolated: either a function with :func:`warp.fem.integrand` decorator or a field
        dest: Where to store the interpolation result. Can be either

         - a :class:`DiscreteField`, or restriction of a discrete field to a domain (from :func:`make_restriction`);
         - a normal warp ``array``;
         - a sparse matrix (:class:`warp.sparse.BsrMatrix`). This will compute the Jacobian of `integrand`, assuming one of the passed fields is a trial field,
            and that the result is a linear function of the trial field;
         - ``None``, meaning the integrand will be evaluated at the interpolation sample points, but the result will be discarded.
        at: Location of the interpolation samples. Can be either

         - a :class:`SpaceRestriction`, in which case interpolation will be performed at each node of `dest_space` in the restriction's domain.
         - a :class:`Quadrature`, in which case interpolation will be performed at each quadrature point.
         - a :class:`GeometryDomain`. In this case, interpolation will be performed:

              * at each of the domain's nodes, if `dest` is a field or `dest_space` is provided;
              * at an arbitrary number of samples, in the domain if `dim` is provided;
              * at each of the domain's elements, otherwise).
         - ``None``, in which case it will be inferred from `dest` or `dest_space`, when possible.
        dest_space: When interpolating at nodes, the function space that defines the degree of freedom basis.
          If `dest` is a :class:`DiscreteField`, or a :class:`FieldRestriction`, this will be inferred from the space of the field.
        dim: If `dest` is an array or ``None``, and `at` is a :class:`GeometryDomain`, the number of arbitrary samples at which to interpolate.
           In this case, the ``Sample`` passed to the `integrand` will be invalid, but the sample point index ``s.qp_index`` can be used to define custom interpolation logic.
        fields: Discrete fields to be passed to the integrand. Keys in the dictionary must match integrand parameters names.
        values: Additional variable values to be passed to the integrand, can be of any type accepted by warp kernel launches. Keys in the dictionary must match integrand parameter names.
        reduction: Reduction method to be used for interpolation at nodes shared by several elements. Can be one of "weighted_average", "mean", "sum", "max", "min", "first".
            Default to "weighted_average", meaning measure-weighted average over neighboring elements. If the interpolated field is continuous, meaning that the returned value
            is identical regardless of the element used for evaluation, all reduction methods should be equivalent but "first" will have the lowest computational cost.
        device: Device on which to perform the interpolation
        kernel_options: Overloaded options to be passed to the kernel builder (e.g, ``{"enable_backward": True}``)
        temporary_store: shared pool from which to allocate temporary arrays
        bsr_options: Additional options to be passed to the sparse matrix construction algorithm.
          See :func:`warp.sparse.bsr_set_from_triplets()` and :func:`warp.sparse.bsr_compress()`.
          In addition to sparse options, ``capacity="auto"`` allows FEM to grow sparse storage as needed, while
          ``capacity="reuse"`` requires existing ``dest`` arrays to be large enough and does not grow them.
          Omitting ``construction`` uses ``"triplets"``. ``construction="auto"`` opts into automatic
          selection of a suitable construction method, whose choices may change in future releases;
          currently it uses row compression when supported and falls back to triplets for unsupported
          interpolation cases.
          ``construction="triplets"`` forces temporary COO triplet construction, while
          ``construction="row_compress"`` forces row-ordered candidate writes followed by
          :func:`warp.sparse.bsr_compress()`. Non-differentiable outputs use in-place compression for the
          lowest memory overhead. At nodes, ``reduction="first"`` evaluates the same owning element as triplet
          construction and packs one trial-element stencil per active restriction node. Storage is bounded by
          the restriction node-count upper bound times the trial stencil size, without a device readback.
          Row compression for quadrature interpolation requires matching evaluation and
          indexed point counts.
    """

    if isinstance(integrand, FieldLike):
        fields = {"field": integrand}
        values = {}
        integrand = _identity_field

    if fields is None:
        fields = {}

    if values is None:
        values = {}

    device = wp.get_device(device)

    if not isinstance(integrand, Integrand):
        raise ValueError("integrand must be tagged with @integrand decorator")

    arguments = _parse_integrand_arguments(integrand, fields)
    if arguments.test_name:
        raise ValueError(f"Test field '{arguments.test_name}' maybe not be used for interpolation")
    if arguments.trial_name and not isinstance(dest, BsrMatrix):
        raise ValueError(
            f"Interpolation using trial field '{arguments.trial_name}' requires 'dest' to be a `warp.sparse.BsrMatrix`"
        )

    trial = arguments.field_args.get(arguments.trial_name, None)

    # convert to one of the three main location types: space_restriction, quadrature, or int
    quadrature: Quadrature | None = None
    domain: GeometryDomain | None = None
    if isinstance(dest, FieldRestriction):
        # interpolate at the nodes of the field restriction
        space_restriction = dest.space_restriction
        dest = dest.field
        dest_space = dest.space
        domain = space_restriction.domain
        dim = None
    elif isinstance(at, SpaceRestriction):
        # interpolate at the nodes of the space restriction
        if isinstance(dest, DiscreteField):
            dest = make_restriction(field=dest, space_restriction=at).field
            dest_space = dest.space
        elif dest_space is None:
            raise ValueError("`dest_space` must be provided when interpolating at nodes of a space restriction")
        space_restriction = at
        domain = space_restriction.domain
        dim = None
    elif isinstance(at, Quadrature):
        # interpolate at quadrature points
        quadrature = at
        domain = quadrature.domain
        dim = None
        space_restriction = None
    else:
        if isinstance(at, GeometryDomain):
            domain = at
        elif trial is not None:
            domain = trial.domain

        if isinstance(dest, DiscreteField):
            # interpolate at field nodes on domain (or full geo if domain is None)
            dest = make_restriction(dest, domain=domain)
            space_restriction = dest.space_restriction
            domain = space_restriction.domain
            dest = dest.field
            dest_space = dest.space
            dim = None
        elif dest_space is not None:
            # interpolate at dest_space nodes on domain (or full geo if domain is None)
            space_restriction = make_space_restriction(space_topology=dest_space.topology, domain=domain)
            domain = space_restriction.domain
            dim = None
        elif domain is None:
            raise ValueError(
                f"Unable to determine interpolation domain from provided arguments `dest` '{dest}', `at` '{at}'"
            )
        elif dim is None:
            # interpolate on each domain element
            quadrature = RegularQuadrature(domain, order=0)
            space_restriction = None
        else:
            # interpolate at `dim` arbitrary samples in the domain
            space_restriction = None

    # here:
    # - domain is not None
    # - exactly one of space_restriction, quadrature, or dim is not None
    # - dest is a DiscreteField, wp.array, BsrMatrix or None

    if arguments.domain_name:
        arguments.field_args[arguments.domain_name] = domain

    _find_integrand_operators(integrand, arguments.field_args)
    _check_domain_operators(integrand, domain, arguments.domain_name, device)

    kernel, field_struct, value_struct = _generate_interpolate_kernel(
        integrand=integrand,
        domain=domain,
        dest=dest,
        dest_space=dest_space,
        space_restriction=space_restriction,
        quadrature=quadrature,
        reduction=reduction,
        arguments=arguments,
        kernel_options=kernel_options,
    )

    return _launch_interpolate_kernel(
        integrand=integrand,
        kernel=kernel,
        field_arg_values=field_struct,
        value_struct_values=value_struct,
        domain=domain,
        dest=dest,
        dest_space=dest_space,
        space_restriction=space_restriction,
        quadrature=quadrature,
        reduction=reduction,
        dim=dim,
        trial=trial,
        fields=arguments.field_args,
        values=values,
        temporary_store=temporary_store,
        bsr_options=bsr_options,
        device=device,
    )
