# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Implementation of the experimental external-compilation registration API."""

import ctypes as _ctypes
import hashlib as _hashlib
import inspect as _inspect
import re as _re
import sys as _sys
from collections.abc import Callable as _Callable
from collections.abc import Mapping as _Mapping
from dataclasses import dataclass as _dataclass
from types import ModuleType as _ModuleType
from typing import Literal as _Literal
from typing import get_type_hints as _get_type_hints

from warp._src import types as _types
from warp._src.context import Function as _Function
from warp._src.context import add_builtin as _add_builtin
from warp._src.context import builtin_functions as _builtin_functions
from warp._src.types import _native_value_types as _native_value_types
from warp._src.types import get_type_code as _get_type_code
from warp._src.types import is_reference as _is_reference
from warp._src.types import strip_reference as _strip_reference
from warp._src.types import type_repr as _type_repr
from warp._src.types import type_size_in_bytes as _type_size_in_bytes
from warp._src.types import type_to_warp as _type_to_warp

__all__ = ["add_builtin", "add_native_type", "native_func", "native_type"]

_NATIVE_NAME_RE = _re.compile(r"^(?:::)?[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*$")
_native_types_by_name = {}
# ctypes has no distinct half-precision float representation: c_uint16 must
# infer uint16, while float16 and bfloat16 require an explicit field mapping.
_CTYPES_SCALAR_TYPES = {
    dtype._type_: dtype for dtype in (*_types.int_types, _types.float32, _types.float64, _types.bool)
}


@_dataclass(frozen=True)
class _NativeTypeInfo:
    native_name: str
    fields: tuple[tuple[str, type], ...] | None
    initializer: str | None
    size: int
    alignment: int
    field_offsets: tuple[tuple[str, int], ...]
    type_code: str


def _native_type_info_contract(info: _NativeTypeInfo) -> tuple:
    """Return reload-stable native type metadata for compatibility checks."""
    fields = None
    if info.fields is not None:
        fields = tuple((name, _get_type_code(dtype)) for name, dtype in info.fields)
    return (
        info.native_name,
        fields,
        info.initializer,
        info.size,
        info.alignment,
        info.field_offsets,
        info.type_code,
    )


def _split_native_name(native_name: str) -> tuple[str, str]:
    """Split an exact qualified C++ function name into namespace and function."""
    global_qualified = native_name.startswith("::")
    parts = native_name.removeprefix("::").split("::")
    function_name = parts.pop()
    namespace = "::".join(parts)
    if namespace:
        namespace += "::"
    if global_qualified:
        namespace = "::" + namespace
    return namespace, function_name


def _type_contract_code(dtype: type | None) -> str:
    """Return the stable Warp-visible identity of an extension value type."""
    if dtype is None:
        return "void"
    return _get_type_code(_type_to_warp(dtype))


def _signature_contract(input_types: _Mapping[str, type], value_type: type | None) -> tuple:
    """Return an ordered, reload-stable external builtin signature."""
    inputs = tuple((param, _type_contract_code(dtype)) for param, dtype in input_types.items())
    return inputs, _type_contract_code(value_type)


def add_builtin(
    name: str,
    input_types: _Mapping[str, type] | None = None,
    value_type: type | None = None,
    *,
    native_name: str | None = None,
    is_differentiable: bool = False,
    adjoint_uses_forward_output: bool = False,
    module: str | _ModuleType | None = None,
    is_global: bool = False,
    doc: str = "",
) -> _Function:
    """Register an external C++ function for use in Warp kernels.

    Experimental: this API may change without deprecation in future releases.

    Overloads are grouped by the calling Python module by default. Export or
    import the returned handle as a Python module attribute to call it in kernels.
    Use ``is_global=True`` to register in the shared Warp kernel namespace.
    Calling a registered function directly from Python is not supported.
    Overloads must differ in their parameter types or the order of those types.
    Changing only parameter names, return types, or reference qualifiers does
    not distinguish overloads. Exact duplicate registrations return the existing handle.

    External calls may run again during backward replay, even with
    ``is_differentiable=False``. Stateful operations need replay-safe behavior;
    calls to external functions with mutable reference parameters (``wp.ref[T]``)
    require ``enable_backward=False`` or a wrapper with both
    :func:`warp.func_grad` and :func:`warp.func_replay`.

    See :doc:`External Function Gradients </user_guide/programming_model/cpp_cuda_workflows>`
    for C++ adjoint signatures and custom gradient/replay examples.

    Args:
        name: Name used to call the function from Warp kernels.
        input_types: Ordered mapping from parameter names to Warp types.
            Use ``wp.ref[T]`` for C++ ``T&`` parameters; callers must pass
            addressable storage, such as an array element or mutable local.
        value_type: Warp return type, or ``None`` for a function returning
            ``void``.
        native_name: Exact qualified C++ function name. When omitted,
            ``wp::<name>`` is used.
        is_differentiable: Whether the external header provides a C++ adjoint.
            Warp does not infer derivatives from C++ code. Reference inputs
            require a custom gradient/replay wrapper instead.
        adjoint_uses_forward_output: Whether the C++ adjoint takes an extra
            argument containing the forward result, after the original inputs.
            Warp recomputes this result during backward execution. Requires
            ``is_differentiable=True`` and a non-void return type. For example:

            .. code-block:: cpp

                // False
                void adj_root(float x, float& adj_x, float adj_result);
                // True
                void adj_root(float x, float result, float& adj_x, float adj_result);
        module: Python module object or dotted module name that owns the
            overload set. Defaults to the module that directly calls this
            function. Pass it explicitly when registering on behalf of an addon.
        is_global: Register in the shared Warp kernel namespace for use as
            ``wp.<name>`` or to extend an existing Warp operation. Cannot be
            combined with ``module``.
        doc: Description of the function.

    Returns:
        The canonical Warp function containing the registered overload.
    """
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError(f"name must be a valid Python identifier, got {name!r}")
    if not isinstance(is_global, bool):
        raise TypeError("is_global must be a bool")
    if is_global:
        if module is not None:
            raise ValueError("module cannot be combined with is_global=True")
        registration_key = name
    else:
        if isinstance(module, _ModuleType):
            module = module.__name__
        if module is None:
            module = _sys._getframe(1).f_globals.get("__name__", "__main__")
        elif not isinstance(module, str) or not all(part.isidentifier() for part in module.split(".")):
            raise ValueError(f"module must be a Python module or dotted module name, got {module!r}")
        registration_key = f"{module}.{name}"

    if input_types is None:
        input_types = {}
    if not isinstance(input_types, _Mapping):
        raise TypeError(f"input_types must be a mapping or None, got {type(input_types).__name__}")
    if not all(isinstance(param, str) and param.isidentifier() for param in input_types):
        raise ValueError("input_types keys must be valid Python identifiers")
    if not isinstance(is_differentiable, bool):
        raise TypeError("is_differentiable must be a bool")
    if not isinstance(adjoint_uses_forward_output, bool):
        raise TypeError("adjoint_uses_forward_output must be a bool")
    if adjoint_uses_forward_output and (not is_differentiable or value_type is None):
        raise ValueError("adjoint_uses_forward_output requires a differentiable function with a non-void return type")
    if not isinstance(doc, str):
        raise TypeError(f"doc must be a str, got {type(doc).__name__}")

    if native_name is None:
        native_name = f"wp::{name}"
    if not isinstance(native_name, str) or not _NATIVE_NAME_RE.fullmatch(native_name):
        raise ValueError(f"native_name must be a qualified C++ identifier, got {native_name!r}")

    canonical_input_types = {param: _type_to_warp(dtype) for param, dtype in input_types.items()}
    canonical_value_type = _type_to_warp(value_type) if value_type is not None else None
    if is_differentiable and any(_is_reference(dtype) for dtype in canonical_input_types.values()):
        raise ValueError(
            "Differentiable external functions with wp.ref[T] inputs require a @wp.func_grad/@wp.func_replay wrapper"
        )
    signature = _signature_contract(canonical_input_types, canonical_value_type)
    dispatch_types = tuple(_type_contract_code(_strip_reference(dtype)) for dtype in canonical_input_types.values())
    namespace, native_func = _split_native_name(native_name)
    external_contract = (signature, namespace, native_func, is_differentiable, adjoint_uses_forward_output)

    existing = _builtin_functions.get(registration_key)
    if existing is not None:
        for overload in existing.overloads:
            overload_signature = _signature_contract(overload.input_types, overload.value_type)
            overload_dispatch_types = tuple(
                _type_contract_code(_strip_reference(dtype)) for dtype in overload.input_types.values()
            )
            if overload_dispatch_types == dispatch_types:
                if (
                    overload_signature == signature
                    and getattr(overload, "_external_builtin_contract", None) == external_contract
                    and overload.namespace == namespace
                    and overload.native_func == native_func
                ):
                    overload._external_builtin_contract = external_contract
                    existing._has_external_builtin_contract = True
                    return existing
                raise RuntimeError(
                    f"Cannot register conflicting external builtin overload '{registration_key}' "
                    f"with input types {canonical_input_types!r}"
                )

    _add_builtin(
        registration_key,
        input_types=canonical_input_types,
        value_type=canonical_value_type,
        doc=doc,
        namespace=namespace,
        export=False,
        hidden=True,
        is_differentiable=is_differentiable,
        require_original_output_arg=adjoint_uses_forward_output,
        native_func=native_func,
    )
    function = _builtin_functions[registration_key]
    for overload in function.overloads:
        if (
            _signature_contract(overload.input_types, overload.value_type) == signature
            and overload.namespace == namespace
            and overload.native_func == native_func
        ):
            overload._external_builtin_contract = external_contract
            function._has_external_builtin_contract = True
            break
    return function


def native_func(
    *,
    native_name: str,
    is_differentiable: bool = False,
    adjoint_uses_forward_output: bool = False,
    is_global: bool = False,
) -> _Callable[[_Callable], _Function]:
    """Declare an external C++ function using an annotated Python stub.

    The stub provides the Warp name, owning Python module, parameter and
    return types, and docstring. Its body is ignored. Use ordinary annotated
    parameters without defaults, and annotate void functions with ``-> None``.
    Repeating the name in the same module adds an overload.
    See :func:`warp.experimental.build.add_builtin` for calling and replay rules.

    Args:
        native_name: Exact qualified C++ function name.
        is_differentiable: Whether the external header provides a C++ adjoint.
        adjoint_uses_forward_output: Whether the C++ adjoint receives the forward result.
        is_global: Register the overload in the shared Warp kernel namespace.

    Returns:
        A decorator that replaces the stub with the registered Warp function.
    """

    def register(fn: _Callable) -> _Function:
        annotations = _get_type_hints(fn)
        if "return" not in annotations:
            raise TypeError(f"Native function '{fn.__qualname__}' requires a return annotation")
        value_type = annotations["return"]
        input_types = {}
        for param in _inspect.signature(fn).parameters.values():
            if param.kind != _inspect.Parameter.POSITIONAL_OR_KEYWORD or param.default is not _inspect.Parameter.empty:
                raise TypeError(
                    f"Native function parameter '{param.name}' must be positional-or-keyword without a default"
                )
            if param.name not in annotations:
                raise TypeError(f"Native function parameter '{param.name}' requires a type annotation")
            input_types[param.name] = annotations[param.name]

        return add_builtin(
            fn.__name__,
            input_types,
            None if value_type is type(None) else value_type,
            native_name=native_name,
            is_differentiable=is_differentiable,
            adjoint_uses_forward_output=adjoint_uses_forward_output,
            is_global=is_global,
            module=None if is_global else fn.__module__,
            doc=fn.__doc__ or "",
        )

    return register


def native_type(*, native_name: str, initializer: str | None = None) -> _Callable[[type], type[_ctypes.Structure]]:
    """Declare the host layout and Warp fields of an external C++ value type.

    Annotate fields in C++ declaration order on a plain Python class. Warp
    scalar and composite types and previously registered native types are
    supported. Fields starting with an underscore occupy storage but are
    hidden from kernels. These fields also accept ctypes storage types, such
    as ``ctypes.c_void_p`` for a pointer.

    Args:
        native_name: Exact qualified C++ type name.
        initializer: Kernel construction policy. See
            :func:`warp.experimental.build.add_native_type` for supported modes.

    Returns:
        A decorator that produces a registered :class:`ctypes.Structure` subclass.
    """

    def register(cls: type) -> type[_ctypes.Structure]:
        if type(cls) is not type or cls.__bases__ != (object,) or "__slots__" in vars(cls):
            raise TypeError("@native_type requires a plain class without base classes or slots")

        storage = []
        exposed = {}
        for name, annotation in _get_type_hints(cls).items():
            if name in vars(cls):
                raise TypeError(f"Native field {cls.__qualname__}.{name} cannot have a class value")
            dtype = _type_to_warp(annotation)
            if dtype in _types.scalar_and_bool_types or dtype is _types.handle:
                ctype = dtype._type_
            elif _types.is_native_type(dtype) or _types.type_is_composite(dtype):
                ctype = dtype
            elif name.startswith("_"):
                # ctypes validates raw storage types when creating the layout.
                ctype = annotation
            else:
                raise TypeError(f"Native field {cls.__qualname__}.{name} requires a Warp value type")
            storage.append((name, ctype))
            if not name.startswith("_"):
                exposed[name] = dtype

        ctype = type(
            cls.__name__,
            (cls, _ctypes.Structure),
            {
                "__module__": cls.__module__,
                "__qualname__": cls.__qualname__,
                "__doc__": cls.__doc__,
                "_fields_": storage,
            },
        )
        return add_native_type(ctype, native_name=native_name, fields=exposed or None, initializer=initializer)

    return register


def add_native_type(
    ctype: type[_ctypes.Structure],
    *,
    native_name: str,
    fields: _Mapping[str, type] | _Literal["auto"] | None = None,
    initializer: str | None = None,
) -> type[_ctypes.Structure]:
    """Register an external C++ value type for use in Warp kernels.

    Experimental: this API may change without deprecation in future releases.

    The Python type must be a :class:`ctypes.Structure` with the same size,
    alignment, and field layout as the C++ type. Warp verifies the size and
    alignment during compilation. CPU compilation also verifies exposed field
    offsets; CUDA compilation verifies exposed field sizes. The C++ type must
    be standard-layout and trivially copyable. Equivalent registrations for the
    same C++ name share one native type identity, even when their Python classes
    differ. Warp accepts these classes interchangeably at native argument and
    array boundaries; ctypes construction in Python still follows ctypes rules.

    Args:
        ctype: Host ABI description and Python value class.
        native_name: Exact qualified C++ type name.
        fields: Ordered mapping of public C++ data members to Warp types.
            Set to ``"auto"`` to infer every ctypes field in declaration order:
            booleans, integers, floats, doubles, and previously registered native
            types are supported. Pointers, fixed-size arrays, unregistered nested
            structures, and inherited ctypes layouts require an explicit mapping
            or a flat descriptor. Omit this for an opaque value type.
        initializer: Set to ``"aggregate"`` to allow construction from all
            fields in kernels. In this mode, ``fields`` must list every ctypes
            field in declaration order. Default construction and explicit
            value copies are independent of this policy. Value copies in
            kernels require C++ copy assignment. The caller owns any resources
            referenced by pointer fields and must keep them alive while kernels use them.

    Returns:
        ``ctype``, which is used directly as the Warp annotation and array
        ``dtype``.
    """
    if not isinstance(ctype, type) or not issubclass(ctype, _ctypes.Structure):
        raise TypeError(f"ctype must be a ctypes.Structure subclass, got {ctype!r}")
    if not isinstance(native_name, str) or not _NATIVE_NAME_RE.fullmatch(native_name):
        raise ValueError(f"native_name must be a qualified C++ identifier, got {native_name!r}")
    infer_fields = isinstance(fields, str) and fields == "auto"
    if fields is not None and not infer_fields and not isinstance(fields, _Mapping):
        raise TypeError(f"fields must be a mapping, 'auto', or None, got {fields!r}")
    if initializer not in (None, "aggregate"):
        raise ValueError("initializer must be None or 'aggregate'")
    if initializer == "aggregate" and fields is None:
        raise ValueError("initializer='aggregate' requires exposed fields")

    declared_fields = {}
    for field in getattr(ctype, "_fields_", ()):
        if len(field) != 2:
            raise TypeError("Bit-field ctypes layouts are not supported for native value types")
        declared_fields[field[0]] = field[1]

    if infer_fields:
        if any("_fields_" in base.__dict__ for base in ctype.__mro__[1:]):
            raise TypeError("fields='auto' does not support inherited ctypes fields; use a flat ctypes.Structure")
        fields = {}
        for name, storage_type in declared_fields.items():
            dtype = _CTYPES_SCALAR_TYPES.get(storage_type)
            if dtype is None and storage_type in _native_value_types:
                dtype = storage_type
            if dtype is None:
                raise TypeError(
                    f"Cannot infer Warp type for native field {name!r} from {storage_type.__name__}; "
                    "use an explicit fields mapping or fields=None for an opaque type"
                )
            fields[name] = dtype

    canonical_fields = None
    field_offsets = ()
    if fields is not None:
        canonical = []
        offsets = []
        for name, dtype in fields.items():
            if not isinstance(name, str) or not name.isidentifier():
                raise ValueError(f"fields keys must be valid C++ identifiers, got {name!r}")
            if name not in declared_fields:
                raise ValueError(f"Exposed field {name!r} is not present in {ctype.__name__}._fields_")
            canonical_dtype = _type_to_warp(dtype)
            try:
                dtype_size = _type_size_in_bytes(canonical_dtype)
                _ = _get_type_code(canonical_dtype)
            except Exception as e:
                raise TypeError(f"Invalid Warp type for native field {name!r}: {_type_repr(canonical_dtype)}") from e
            storage_size = _ctypes.sizeof(declared_fields[name])
            if dtype_size != storage_size:
                raise ValueError(
                    f"Native field {name!r} maps to {_type_repr(canonical_dtype)} ({dtype_size} bytes), "
                    f"but its ctypes storage is {storage_size} bytes"
                )
            canonical.append((name, canonical_dtype))
            offsets.append((name, getattr(ctype, name).offset))
        canonical_fields = tuple(canonical)
        field_offsets = tuple(offsets)

    if initializer == "aggregate":
        declared_field_names = tuple(declared_fields)
        exposed_field_names = tuple(name for name, _ in canonical_fields)
        if exposed_field_names != declared_field_names:
            raise ValueError(
                "initializer='aggregate' requires fields to list every ctypes field in declaration order; "
                f"expected {declared_field_names!r}, got {exposed_field_names!r}"
            )

    schema = _hashlib.sha256()
    schema.update(native_name.encode())
    schema.update(f":{_ctypes.sizeof(ctype)}:{_ctypes.alignment(ctype)}:{initializer}".encode())
    if canonical_fields is not None:
        for (name, dtype), (_, offset) in zip(canonical_fields, field_offsets, strict=True):
            schema.update(f":{name}:{_get_type_code(dtype)}:{offset}".encode())

    info = _NativeTypeInfo(
        native_name=native_name,
        fields=canonical_fields,
        initializer=initializer,
        size=_ctypes.sizeof(ctype),
        alignment=_ctypes.alignment(ctype),
        field_offsets=field_offsets,
        type_code=schema.hexdigest()[:16],
    )

    existing = getattr(ctype, "_wp_native_type_", None)
    if existing is not None:
        if _native_type_info_contract(existing) == _native_type_info_contract(info):
            _native_value_types.add(ctype)
            return ctype
        raise RuntimeError(f"Cannot register conflicting definitions for native type {ctype.__name__!r}")

    named_type = _native_types_by_name.get(native_name)
    if named_type is not None and named_type is not ctype:
        if _native_type_info_contract(named_type._wp_native_type_) != _native_type_info_contract(info):
            raise RuntimeError(
                f"Native C++ type name {native_name!r} is already registered with a different definition"
            )
        info = named_type._wp_native_type_

    # Field metadata deliberately follows the same small protocol as Warp
    # structs, allowing existing attribute code generation to stay generic.
    from warp._src.codegen import Var as _Var  # noqa: PLC0415

    ctype._wp_native_type_ = info
    ctype._wp_native_vars_ = (
        {} if canonical_fields is None else {name: _Var(name, dtype) for name, dtype in canonical_fields}
    )
    _native_value_types.add(ctype)
    _native_types_by_name.setdefault(native_name, ctype)
    return ctype
