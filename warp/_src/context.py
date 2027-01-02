# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import builtins
import collections
import ctypes
import enum
import functools
import hashlib
import importlib
import importlib.metadata
import inspect
import io
import itertools
import json
import math
import operator
import os
import platform
import re
import shutil
import sys
import tempfile
import textwrap
import threading
import traceback
import types
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from copy import copy as shallowcopy
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    NamedTuple,
    NoReturn,
    ParamSpec,
    Protocol,
    TypeVar,
    get_args,
    get_origin,
    runtime_checkable,
)
from typing import (
    overload as typing_overload,
)

from warp._src.build_architecture import machine_architecture

if TYPE_CHECKING:
    from warp._src.apic.capture import APICapture
    from warp._src.deterministic import DeterministicMeta


import numpy as np

import warp
import warp._src.build
import warp._src.codegen
import warp._src.module_registry
import warp.config
from warp._src.codegen import WarpCodegenError, WarpCodegenTypeError, _codegen_lock, synchronized
from warp._src.function_dispatch import get_warp_function_callsite, warp_function
from warp._src.logger import get_logger, log_debug, log_error, log_info, log_warning
from warp._src.texture import Texture1D, Texture2D, Texture3D, texture1d_t, texture2d_t, texture3d_t
from warp._src.types import LAUNCH_MAX_DIMS, Array, LaunchBounds, array_t, launch_bounds_t, type_repr

_KERNEL_RETURN_ERROR = (
    "Warp kernels cannot return values. Write results to output arguments, "
    "and omit the return annotation or use `-> None`."
)

warp_home = os.path.realpath(os.path.join(os.path.dirname(__file__), ".."))

# must match warp.h
WP_CURRENT_STREAM = 0xFFFFFFFFFFFFFFFF


class CudaMemcpyKind(enum.IntEnum):
    H2H = 0
    H2D = 1
    D2H = 2
    D2D = 3
    Default = 4


class CaptureMode(enum.IntEnum):
    """CUDA stream capture mode; mirrors ``cudaStreamCaptureMode``.

    Controls how strictly CUDA rejects capture-unsafe runtime APIs while a
    capture is active. ``RELAXED`` is typically required when composing with
    libraries that perform lazy / capture-unsafe runtime calls (e.g. context
    initialization) during the capture.

    The default mode used by :func:`capture_begin` and :class:`~warp.ScopedCapture`
    is :attr:`THREAD_LOCAL`, which preserves the historical Warp behavior.
    """

    GLOBAL = 0
    """Capture-unsafe runtime APIs called from *any* thread invalidate the
    capture. This is the strictest mode and matches
    ``cudaStreamCaptureModeGlobal``."""

    THREAD_LOCAL = 1
    """Capture-unsafe runtime APIs called from the *capturing thread*
    invalidate the capture, but other threads are unaffected. Matches
    ``cudaStreamCaptureModeThreadLocal``. This is the default Warp uses."""

    RELAXED = 2
    """Capture-unsafe runtime APIs are tolerated and do not invalidate the
    capture. Matches ``cudaStreamCaptureModeRelaxed``. Useful when composing
    with libraries that still perform lazy / capture-unsafe CUDA runtime
    calls (e.g. ``cudaFree(0)`` during lazy context / allocator init) during
    the capture."""


# represents either a built-in or user-defined function


def create_value_func(type):
    def value_func(arg_types, arg_values):
        hint_origin = getattr(type, "__origin__", None)
        if hint_origin is not None and issubclass(hint_origin, tuple):
            return type.__args__

        return type

    return value_func


def get_function_args(func):
    """Ensure that all function arguments are annotated and return a dictionary mapping from argument name to its type."""
    argspec = warp._src.codegen.get_full_arg_spec(func)

    # use source-level argument annotations
    if len(argspec.annotations) < len(argspec.args):
        raise RuntimeError(f"Incomplete argument annotations on function {func.__qualname__}")
    return argspec.annotations


complex_type_hints = (Any, Callable, tuple)
sequence_types = (list, tuple)


class timing_result_t(ctypes.Structure):
    """CUDA timing struct for fetching values from C++."""

    _fields_ = (
        ("context", ctypes.c_void_p),
        ("name", ctypes.c_char_p),
        ("flag", ctypes.c_int),
        ("elapsed", ctypes.c_float),
    )


class det_scatter_buf_t(ctypes.Structure):
    _fields_ = [
        ("keys", ctypes.c_void_p),
        ("vals", ctypes.c_void_p),
        ("count", ctypes.c_void_p),
        ("capacity", ctypes.c_int),
    ]


class det_accum_buf_t(ctypes.Structure):
    """Native superaccumulator buffer layout for exact float accumulation."""

    _fields_ = [
        ("limbs", ctypes.c_void_p),
        ("flags", ctypes.c_void_p),
        ("num_scalars", ctypes.c_int32),
    ]


class det_counter_buf_t(ctypes.Structure):
    """Native counter buffer layout, including replay-validation state."""

    _fields_ = [
        ("keys", ctypes.c_void_p),
        ("values", ctypes.c_void_p),
        ("destinations", ctypes.c_void_p),
        ("prefixes", ctypes.c_void_p),
        ("record_slots", ctypes.c_void_p),
        ("cursors", ctypes.c_void_p),
        ("count", ctypes.c_void_p),
        ("capacity", ctypes.c_int),
        ("records_per_thread", ctypes.c_int),
        ("target", array_t),
        ("target_size", ctypes.c_int),
    ]


function_key_counts: dict[str, int] = {}


def generate_unique_function_identifier(key: str) -> str:
    # Generate unique identifiers for user-defined functions in native code.
    # - Prevents conflicts when a function is redefined and old versions are still in use.
    # - Prevents conflicts between multiple closures returned from the same function.
    # - Prevents conflicts between identically named functions from different modules.
    #
    # Currently, we generate a unique id when a new Function is created, which produces
    # globally unique identifiers.
    #
    # NOTE:
    #   We could move this to the Module class for generating unique identifiers at module scope,
    #   but then we need another solution for preventing conflicts across modules (e.g., different namespaces).
    #   That would requires more Python code, generate more native code, and would be slightly slower
    #   with no clear advantages over globally-unique identifiers (non-global shared state is still shared state).
    #
    # TODO:
    #   Kernels and structs use unique identifiers based on their hash.  Using hash-based identifiers
    #   for functions would allow filtering out duplicate identical functions during codegen,
    #   like we do with kernels and structs.  This is worth investigating further, but might require
    #   additional refactoring.  For example, the code that deals with custom gradient and replay functions
    #   requires matching function names, but these special functions get created before the hash
    #   for the parent function can be computed.  In addition to these complications, computing hashes
    #   for all function instances would increase the cost of module hashing when generic functions
    #   are involved (currently we only hash the generic templates, which is sufficient).

    unique_id = function_key_counts.get(key, 0)
    function_key_counts[key] = unique_id + 1
    return f"{key}_{unique_id}"


class Function:
    """Represents a Warp function decorated with :func:`@wp.func <warp.func>`.

    Functions can be called from kernels or other Warp functions.
    """

    def __init__(
        self,
        func: Callable | None,
        key: str,
        namespace: str,
        input_types: dict[str, type | TypeVar] | None = None,
        value_type: type | None = None,
        value_func: Callable[[Mapping[str, type], Mapping[str, Any]], type] | None = None,
        export_func: Callable[[dict[str, type]], dict[str, type]] | None = None,
        dispatch_func: Callable | None = None,
        lto_dispatch_func: Callable | None = None,
        module: Module | None = None,
        variadic: bool = False,
        initializer_list_func: Callable[[dict[str, Any], type], bool] | None = None,
        export: bool = False,
        source: str | None = None,
        doc: str = "",
        group: str = "",
        hidden: bool = False,
        skip_replay: bool = False,
        is_differentiable: bool = True,
        generic: bool = False,
        native_func: str | None = None,
        defaults: dict[str, Any] | None = None,
        custom_replay_func: Function | None = None,
        native_snippet: str | None = None,
        adj_native_snippet: str | None = None,
        replay_snippet: str | None = None,
        skip_forward_codegen: bool = False,
        skip_reverse_codegen: bool = False,
        custom_reverse_num_input_args: int = -1,
        custom_reverse_mode: bool = False,
        overloaded_annotations: dict[str, type] | None = None,
        code_transformers: list[ast.NodeTransformer] | None = None,
        skip_adding_overload: bool = False,
        require_original_output_arg: bool = False,
        scope_locals: dict[str, Any] | None = None,
        inline_hint: Literal["noinline", "forceinline"] | None = None,
        adjoint_uses_template_args: bool = False,
    ):
        if code_transformers is None:
            code_transformers = []

        self.func = func  # points to Python function decorated with @wp.func, may be None for builtins
        self.key = key
        self.namespace = namespace
        self.value_type = value_type
        self.value_func = value_func  # a function that takes a list of args and a list of templates and returns the value type, e.g.: load(array, index) returns the type of value being loaded
        self.export_func = export_func
        self.dispatch_func = dispatch_func
        self.lto_dispatch_func = lto_dispatch_func
        self.adjoint_uses_template_args = adjoint_uses_template_args
        self.input_types = {}
        self.export = export
        self.doc = doc
        self.__doc__ = doc  # necessary for autodoc/autosummary
        self.group = group
        self.module = module
        self.variadic = variadic  # function can take arbitrary number of inputs, e.g.: printf()
        self.defaults = {} if defaults is None else defaults
        # Function instance for a custom implementation of the replay pass
        self.custom_replay_func = custom_replay_func
        self.native_snippet = native_snippet
        self.adj_native_snippet = adj_native_snippet
        self.replay_snippet = replay_snippet
        self.custom_grad_func: Function | None = None
        self.require_original_output_arg = require_original_output_arg
        self.inline_hint = inline_hint
        self.generic_parent = None  # generic function that was used to instantiate this overload

        if initializer_list_func is None:
            self.initializer_list_func = lambda x, y: False
        else:
            self.initializer_list_func = (
                initializer_list_func  # True if the arguments should be emitted as an initializer list in the c++ code
            )
        self.hidden = hidden  # function will not be listed in docs
        self.skip_replay = (
            skip_replay  # whether operation will be performed during the forward replay in the backward pass
        )
        self.is_differentiable = is_differentiable  # whether a corresponding adjoint exists for this builtin in Warp
        self.generic = generic
        self.mangled_name: str | None = None
        # Parameter naming the scalar type to instantiate the native function with, for built-ins
        # whose exported signature carries no argument implying it. See
        # `get_template_scalar_param()`, and the scalar type it defaults to.
        self.template_scalar_param: str | None = None
        self.template_scalar_default: type | None = None

        # allow registering functions with a different name in Python and native code
        if native_func is None:
            if func is None:
                # builtin function
                self.native_func = key
            else:
                # user functions need unique identifiers to avoid conflicts
                self.native_func = generate_unique_function_identifier(key)
        else:
            self.native_func = native_func

        # Canonical identity supplied by the public external-builtin registration
        # API. Ordinary builtins leave this unset so their historical hashes remain
        # unchanged.
        self._external_builtin_contract = None
        self._has_external_builtin_contract = False

        if func:
            # user-defined function

            # generic and concrete overload lookups by type signature
            self.user_templates: dict[str, Function] = {}
            self.user_overloads: dict[str, Function] = {}

            # user defined (Python) function
            self.adj = warp._src.codegen.Adjoint(
                func,
                source=source,
                is_user_function=True,
                skip_forward_codegen=skip_forward_codegen,
                skip_reverse_codegen=skip_reverse_codegen,
                custom_reverse_num_input_args=custom_reverse_num_input_args,
                custom_reverse_mode=custom_reverse_mode,
                overload_annotations=overloaded_annotations,
                transformers=code_transformers,
            )

            # record input types
            for name, arg_type in self.adj.arg_types.items():
                if name == "return":
                    self.value_func = create_value_func(arg_type)

                else:
                    self.input_types[name] = arg_type

            # Record any default parameter values.
            if not self.defaults:
                signature = inspect.signature(func)
                self.defaults = {k: v.default for k, v in signature.parameters.items() if v.default is not v.empty}

        else:
            # builtin function

            # embedded linked list of all overloads
            # the builtin_functions dictionary holds the list head for a given key (func name)
            self.overloads: list[Function] = []

            # builtin (native) function, canonicalize argument types
            if input_types is not None:
                for k, v in input_types.items():
                    self.input_types[k] = warp._src.types.type_to_warp(v)

            self.template_scalar_param = get_template_scalar_param(self)
            if self.template_scalar_param is not None:
                # The scalar to instantiate with when the parameter is left out is the one carried
                # by the result type the built-in falls back to, or that type itself when it is
                # already a scalar.
                default_type = self.value_func(self.export_func(self.input_types), None)
                self.template_scalar_default = getattr(default_type, "_wp_scalar_type_", default_type)

            # Cache the mangled name, naming the instantiation that a call leaving the scalar type
            # out resolves to, so that it always names a symbol the generated header defines.
            if self.export and self.is_simple():
                if self.template_scalar_param is None:
                    self.mangled_name = self.mangle()
                else:
                    self.mangled_name = self.mangle(self.template_scalar_default)

        if not skip_adding_overload:
            self.add_overload(self)

        # Store a description of the function's signature that can be used
        # to resolve a bunch of positional/keyword/variadic arguments against,
        # in a way that is compatible with Python's semantics.
        signature_params = []
        signature_default_param_kind = inspect.Parameter.POSITIONAL_OR_KEYWORD
        for raw_param_name in self.input_types.keys():
            if raw_param_name.startswith("**"):
                param_name = raw_param_name.removeprefix("**")
                param_kind = inspect.Parameter.VAR_KEYWORD
            elif raw_param_name.startswith("*"):
                param_name = raw_param_name.removeprefix("*")
                param_kind = inspect.Parameter.VAR_POSITIONAL

                # Once a variadic argument like `*args` is found, any following
                # arguments need to be passed using keywords.
                signature_default_param_kind = inspect.Parameter.KEYWORD_ONLY
            else:
                param_name = raw_param_name
                param_kind = signature_default_param_kind

            param = inspect.Parameter(
                param_name, param_kind, default=self.defaults.get(param_name, inspect.Parameter.empty)
            )
            signature_params.append(param)
        self.signature = inspect.Signature(signature_params)

        # Generic built-ins expand each logical Python signature into many
        # concrete type specializations. This lightweight key captures the
        # binding shape and default argument types without repeatedly hashing
        # the full ``inspect.Signature`` while resolving those specializations.
        self._call_shape = tuple(
            (
                param.name,
                param.kind,
                inspect.Parameter.empty if param.default is inspect.Parameter.empty else type(param.default),
            )
            for param in signature_params
        )

        # scope for resolving overloads, the locals() where the function is defined
        if scope_locals is None:
            scope_locals = inspect.currentframe().f_back.f_locals

        # add to current module
        if module:
            module.register_function(self, scope_locals, skip_adding_overload)

    # What the calls of this built-in resolved to so far, by the types and
    # keywords of their arguments: the function to invoke and how to complete
    # its arguments, or `False` for a call to resolve every time. See
    # `_call_builtin_resolving_once()`.
    _resolved_calls: dict | None = None

    def _call_builtin_resolving_once(self, args, kwargs):
        """Call this built-in, resolving the call only the first time.

        A call resolves to the same overload and defaults whenever its
        arguments have the same types and keywords. So it's resolved once,
        remembered in ``_resolved_calls``, then looked up from there. Most
        calls end at that lookup.

        The dispatch hooks must not be overridden: the caller checks it.
        """
        calls = self._resolved_calls
        if calls is None:
            # The first call of this built-in, or the first since it gained
            # an overload.
            calls = self._resolved_calls = {}
            _builtins_with_resolved_calls.add(weakref.ref(self, _builtins_with_resolved_calls.discard))

        # The common keys are spelled out to keep each call cheap.
        if kwargs:
            key = (
                tuple(kwargs),
                *[type(x) for x in args],
                # A type given by keyword can name a scalar type, which
                # selects the overload by its value.
                *[(x,) if isinstance(x, type) else type(x) for x in kwargs.values()],
            )
        # Most calls take one or two arguments, so test for those first.
        elif len(args) == 1:
            key = type(args[0])
        elif len(args) == 2:
            key = (type(args[0]), type(args[1]))
        elif len(args) == 3:
            key = (type(args[0]), type(args[1]), type(args[2]))
        elif not args:
            key = ()
        else:
            key = tuple([type(x) for x in args])

        call = calls.get(key)
        if call:
            if kwargs:
                invoke, default_args, keyword_indices = call
                rest = list(default_args)
                for i, name in keyword_indices:
                    rest[i] = kwargs[name]

                return invoke((*args, *rest))

            invoke, default_args = call
            return invoke(args + default_args)

        builtin_desc, bound_args = self._resolve_builtin_call(*args, **kwargs)
        if key not in calls:
            # Remember how this call resolved, for the lookup above.
            arg_count = len(builtin_desc.arg_types)
            if len(args) > arg_count:
                # A positional argument past the ones that the C function
                # takes, such as one naming a scalar type, takes part in the
                # resolution by its value: resolve such calls every time.
                calls[key] = False
            elif not kwargs:
                # The bound arguments are the given ones followed by the
                # defaults of the selected overload.
                calls[key] = (builtin_desc.invoke, bound_args[len(args) : arg_count])
            else:
                # Past the positional arguments come the defaults, and the
                # keyword arguments to write over them. A keyword past the
                # arguments that the C function takes only selects the
                # overload.
                default_args = list(bound_args[len(args) : arg_count])
                keyword_indices = []
                names = tuple((builtin_desc.binding_signature or self.signature).parameters)
                for name in kwargs:
                    i = names.index(name) - len(args)
                    if i < len(default_args):
                        default_args[i] = None
                        keyword_indices.append((i, name))

                calls[key] = (builtin_desc.invoke, tuple(default_args), tuple(keyword_indices))

        return call_builtin_from_desc(builtin_desc, bound_args)

    def __call__(self, *args, **kwargs):
        """Call this function from the CPython interpreter.

        This is used to call built-in or user functions from the CPython
        interpreter, rather than from within a kernel.
        """

        # The test of `is_builtin()`, spelled out to spare each call a method call.
        if self.func is None and self.mangled_name:
            # Fuse resolution and invocation only while the standard dispatch hooks are unmodified.
            # Subclasses and overrides on the class or instance use get_builtin() and call_builtin() below.
            if (
                type(self) is Function
                and Function.get_builtin is _DEFAULT_FUNCTION_GET_BUILTIN
                and Function.call_builtin is _DEFAULT_FUNCTION_CALL_BUILTIN
                and "get_builtin" not in self.__dict__
                and "call_builtin" not in self.__dict__
            ):
                return self._call_builtin_resolving_once(args, kwargs)

            builtin_desc = self.get_builtin(*args, **kwargs)
            return self.call_builtin(builtin_desc, *args, **kwargs)

        if hasattr(self, "user_overloads") and len(self.user_overloads):
            # user-defined function with overloads
            bound_args = self.signature.bind(*args, **kwargs)
            if self.defaults:
                warp._src.codegen.apply_defaults(bound_args, self.defaults)

            arguments = tuple(bound_args.arguments.values())
            arg_types = []
            for arg_name, argument in bound_args.arguments.items():
                # Runtime arrays own or reference allocations; keep only their native types in overload caches.
                # Normalize before get_arg_type() can interpret an array mixin as a Python sequence.
                try:
                    normalized = warp._src.types._normalize_array_argument_type(argument)
                except TypeError as error:
                    raise TypeError(f"Error calling function '{self.key}', argument '{arg_name}': {error}") from error
                arg_types.append(warp._src.codegen.get_arg_type(normalized))

            overload = self.get_overload(tuple(arg_types), {})
            if overload is not None:
                template_types = list(overload.input_types.values())
                arg_names = list(overload.input_types.keys())

                if len(arguments) != len(template_types):
                    raise RuntimeError(
                        f"Invalid number of arguments for function '{self.key}', "
                        f"expected {len(template_types)}, got {len(arguments)}"
                    )

                inference_arguments = []
                inference_template_types = []
                inference_arg_names = []
                for argument, template_type, arg_name in zip(arguments, template_types, arg_names, strict=True):
                    # Function objects do not have an ordinary Warp value type. Overload
                    # selection already validated Function-annotated slots, so exclude them
                    # from value argument inference at Python scope.
                    if warp._src.types.is_warp_function_annotation(template_type) and isinstance(argument, Function):
                        continue

                    inference_arguments.append(argument)
                    inference_template_types.append(template_type)
                    inference_arg_names.append(arg_name)

                # Attempt to unify ordinary argument types with function template types.
                try:
                    warp._src.types.infer_argument_types(
                        inference_arguments,
                        inference_template_types,
                        inference_arg_names,
                    )
                except TypeError as error:
                    raise TypeError(f"Error calling function '{self.key}': {error}") from error
                return overload.func(*arguments)

            # We got here without ever calling an overload.func
            raise RuntimeError(f"Error calling function '{self.key}', no overload found for arguments {args}")

        # user-defined function with no overloads
        if self.func is None:
            raise RuntimeError(f"Error calling function '{self.key}', function is undefined")

        # this function has no overloads, call it like a plain Python function
        return self.func(*args, **kwargs)

    def is_builtin(self) -> bool:
        return self.func is None

    def is_simple(self) -> bool:
        if self.variadic:
            return False

        # only export simple types that don't use arrays
        for v in self.input_types.values():
            if warp._src.types.is_array(v) or v in complex_type_hints:
                return False

        return True

    def mangle(self, *template_args: type) -> str:
        """Build a mangled name for the C-exported function, e.g.: ``builtin_normalize_vec3()``.

        A built-in that instantiates its native function from a parameter rather than from its
        runtime arguments is exported once per instantiation, so ``template_args`` selects which of
        those names to build.
        """

        name = "wp_builtin_" + self.key

        # Runtime arguments that are to be passed to the function, not its template signature.
        if self.export_func is not None:
            func_args = self.export_func(self.input_types)
        else:
            func_args = self.input_types

        types = []
        for t in func_args.values():
            types.append(t.__name__)

        types.extend(t.__name__ for t in template_args)

        return "_".join([name, *types])

    @staticmethod
    def _get_signature_ignoring_references(f: Function) -> str:
        return warp._src.types.get_signature(
            [warp._src.types.strip_reference(t) for t in f.input_types.values()],
            func_name=f.key,
            arg_names=list(f.input_types.keys()),
        )

    def add_overload(self, f: Function) -> None:
        if self.is_builtin():
            # Keep the exported overloads by the types of the arguments of
            # their C function, as calls look them up, see `_find_overloads()`.
            # A built-in adds itself first, and has nothing to look up while
            # it's alone.
            if f is not self:
                index = self._overloads_by_arg_types
                if index is None:
                    index = self._overloads_by_arg_types = {}
                    added = (*self.overloads, f)
                else:
                    added = (f,)

                for overload in added:
                    if overload.mangled_name is not None and not overload.generic:
                        arg_types = tuple([_get_builtin_arg_type(x) for x in get_export_args(overload).values()])
                        index.setdefault(arg_types, []).append(overload)

            # todo: note that it is an error to add two functions
            # with the exact same signature as this would cause compile
            # errors during compile time. We should check here if there
            # is a previously created function with the same signature
            self.overloads.append(f)

            # make sure variadic overloads appear last so non variadic
            # ones are matched first:
            self.overloads.sort(key=operator.attrgetter("variadic"))

            if self._resolved_calls is not None:
                # A new overload can change how the calls resolved so far
                # resolve. Replace the dict rather than clearing it: a call
                # that another thread is resolving meanwhile then writes its
                # result to the old dict, which no call reads anymore.
                self._resolved_calls = None

        else:
            # get function signature based on the input types
            sig = warp._src.types.get_signature(
                list(f.input_types.values()), func_name=f.key, arg_names=list(f.input_types.keys())
            )
            sig_without_refs = self._get_signature_ignoring_references(f)
            existing_overloads = itertools.chain(self.user_overloads.values(), self.user_templates.values())
            for overload in existing_overloads:
                existing_sig = warp._src.types.get_signature(
                    list(overload.input_types.values()),
                    func_name=overload.key,
                    arg_names=list(overload.input_types.keys()),
                )
                if existing_sig == sig:
                    continue

                if self._get_signature_ignoring_references(overload) == sig_without_refs:
                    raise RuntimeError(
                        f"Cannot overload Warp function '{self.key}' with signatures that differ only by "
                        "`wp.ref[T]`; use distinct value types or a different function name."
                    )

            # check if generic
            if warp._src.types.is_generic_signature(sig):
                self.user_templates[sig] = f
            else:
                self.user_overloads[sig] = f

    def get_overload(self, arg_types: list[type], kwarg_types: Mapping[str, type]) -> Function | None:
        # Two passes: exact type matches first, then let concrete query-kind
        # arguments bind to parameters typed as their erased parent, so a
        # parent-typed overload can never steal a call from a specialized one.
        if self.is_builtin():
            for allow_erasure in (False, True):
                for f in self.overloads:
                    if warp._src.codegen.func_match_args(f, arg_types, kwarg_types, allow_erasure=allow_erasure):
                        # Operations such as tile_map() resolve their function argument here.
                        # Validate external-adjoint support using the actual argument types,
                        # since a generic signature may hide unsupported native types.
                        if getattr(f, "_external_builtin_contract", None) is not None and f.is_differentiable:
                            warp._src.codegen.Adjoint.validate_external_adjoint(f, (*arg_types, *kwarg_types.values()))
                        return f
            return None

        for allow_erasure in (False, True):
            for f in self.user_overloads.values():
                if warp._src.codegen.func_match_args(f, arg_types, kwarg_types, allow_erasure=allow_erasure):
                    return f

        for f in self.user_templates.values():
            if not warp._src.codegen.func_match_args(f, arg_types, kwarg_types):
                continue

            acceptable_arg_num = len(f.input_types) - len(f.defaults) <= len(arg_types) <= len(f.input_types)
            if not acceptable_arg_num:
                continue

            # try to match the given types to the function template types
            template_types = list(f.input_types.values())
            args_matched = True

            for i in range(len(arg_types)):
                # Function annotations stay type-erased here because
                # specialization handles the concrete function target.
                if warp._src.types.is_warp_function_annotation(template_types[i]) and isinstance(
                    arg_types[i], Function
                ):
                    continue

                if not warp._src.types.type_matches_template(arg_types[i], template_types[i]):
                    args_matched = False
                    break

            if args_matched:
                # instantiate this function with the specified argument types

                arg_names = f.input_types.keys()
                overload_annotations = {}
                for name, arg_type, template_type in zip(arg_names, arg_types, template_types, strict=False):
                    if warp._src.types.is_warp_function_annotation(template_type) and isinstance(arg_type, Function):
                        overload_annotations[name] = template_type
                    else:
                        overload_annotations[name] = arg_type

                # add defaults
                for k, d in f.defaults.items():
                    if k not in overload_annotations:
                        template_type = f.input_types[k]
                        default_type = warp._src.types.strip_reference(warp._src.codegen.get_arg_type(d))
                        if warp._src.types.is_warp_function_annotation(template_type) and isinstance(
                            default_type, Function
                        ):
                            overload_annotations[k] = template_type
                        else:
                            overload_annotations[k] = default_type

                ovl = shallowcopy(f)
                ovl.adj = warp._src.codegen.Adjoint(f.func, overload_annotations, source=f.adj.source)
                ovl.input_types = overload_annotations
                ovl.value_func = None
                ovl.generic_parent = f

                sig = warp._src.types.get_signature(
                    list(overload_annotations.values()), func_name=self.key, arg_names=list(overload_annotations.keys())
                )
                self.user_overloads[sig] = ovl

                return ovl

        # failed  to find overload
        return None

    # The exported overloads of this built-in by the types of the arguments of
    # their C function, filled as overloads are added. `None` for a built-in
    # with a single overload.
    _overloads_by_arg_types: dict[tuple[type, ...], list[Function]] | None = None

    def _find_overloads(self, param_types: tuple[type, ...]) -> Iterable[Function]:
        """Return the overloads to try for parameters of the given types, starting with the ones taking them.

        A parameter matches an argument of an overload's C function when its
        type is the argument's or stands for it, see
        ``_get_builtin_arg_type()``. Each overload takes concrete types of its
        own, so the overloads taking these types are looked up rather than
        each overload tried in turn: many built-ins have over a hundred.

        All the overloads follow the ones found, in case these are rejected
        for another reason than their types. They are returned alone when
        none is found.
        """
        index = self._overloads_by_arg_types
        if index is None:
            return self.overloads

        arg_types = _builtin_arg_types
        try:
            found = index.get(tuple([arg_types[x] for x in param_types]))
        except KeyError:
            found = index.get(tuple([_get_builtin_arg_type(x) for x in param_types]))

        if found is None:
            return self.overloads

        return itertools.chain(found, self.overloads)

    # How many arguments given by position bind to the signature as they are,
    # worked out on the first call. See `_bind_builtin_args()`.
    _positional_arg_counts: range | None = None

    def _bind_builtin_args(self, args: tuple, kwargs: Mapping[str, Any]) -> inspect.BoundArguments:
        """Bind the arguments of a call to the signature of this built-in, as ``self.signature.bind()`` does.

        Arguments all given by position bind to the leading parameters as they
        are, without the cost of the general binding.
        """
        counts = self._positional_arg_counts
        if counts is None:
            # From the parameters without a default to all of them, or none
            # when a parameter can't be given by position.
            required_count = 0
            for _, kind, default in self._call_shape:
                if kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD:
                    counts = range(0)
                    break

                if default is inspect.Parameter.empty:
                    required_count += 1
            else:
                counts = range(required_count, len(self._call_shape) + 1)

            self._positional_arg_counts = counts

        if kwargs or not counts:
            return self.signature.bind(*args, **kwargs)

        if len(args) not in counts:
            raise TypeError(f"expected {counts.start} to {counts.stop - 1} positional arguments but got {len(args)}")

        return inspect.BoundArguments(self.signature, dict(zip(self.signature.parameters, args, strict=False)))

    def get_builtin(self, *args, **kwargs) -> BuiltinCallDesc:
        """Resolve a Python-scope built-in call and return its invariant descriptor."""
        return self._resolve_builtin_call(*args, **kwargs)[0]

    def _resolve_builtin_call(self, *args, **kwargs) -> tuple[BuiltinCallDesc, tuple[Any, ...]]:
        """Resolve a Python-scope built-in call and bind its invocation arguments."""
        # Preserve the primary signature as a fast path and as a keyword alias
        # for compatible overloads that use different parameter names.
        try:
            bound_args = self._bind_builtin_args(args, kwargs)
        except TypeError:
            pass
        else:
            primary_supplied_arguments = None
            primary_default_indices = None
            if self.defaults:
                # Keep caller-supplied arguments to validate and apply a later overload's own defaults.
                primary_supplied_arguments = bound_args.arguments
                default_args = {k: v for k, v in self.defaults.items() if k not in bound_args.arguments}
                warp._src.codegen.apply_defaults(bound_args, default_args)

            bound_arg_types = tuple([type(x) for x in bound_args.arguments.values()])
            scalar = None if self.template_scalar_param is None else get_requested_scalar(self, bound_args)

            for overload in self._find_overloads(bound_arg_types):
                if overload.generic:
                    continue

                desc = get_builtin_call_desc(overload, bound_arg_types, scalar)
                if desc is not None:
                    # Do not let primary-signature defaults satisfy required parameters on another overload.
                    if overload is not self and primary_supplied_arguments is not None:
                        if primary_default_indices is None:
                            primary_default_indices = tuple(
                                index
                                for index, name in enumerate(self.signature.parameters)
                                if name not in primary_supplied_arguments and name in self.defaults
                            )
                        if primary_default_indices:
                            overload_default_indices = {index for index, _ in desc.overload_defaults_by_index}
                            if not all(index in overload_default_indices for index in primary_default_indices):
                                continue

                    if overload is self:
                        return desc, tuple(bound_args.arguments.values())

                    # A fallback reached through the primary signature can have different defaults.
                    if primary_supplied_arguments is None:
                        return desc, tuple(bound_args.arguments.values())

                    # Use the selected overload's defaults with only the caller-supplied values.
                    return desc, _get_builtin_call_args(desc, self.signature, primary_supplied_arguments)

        # Fall back to signatures that accept different argument counts or
        # overload-specific parameter names. Bind once per distinct call shape
        # because many concrete type specializations share each call shape. The
        # primary shape was already exhausted above, whether its binding
        # succeeded or failed, so do not revisit its overloads.
        bindings_by_call_shape: dict[
            tuple,
            tuple[tuple[type, ...], inspect.Signature, type | None, dict[str, Any]] | None,
        ] = {self._call_shape: None}
        for overload in self.overloads:
            if overload.generic:
                continue

            call_shape = overload._call_shape
            if call_shape in bindings_by_call_shape:
                cached_binding = bindings_by_call_shape[call_shape]
                if cached_binding is None:
                    continue
                bound_arg_types, binding_signature, scalar, supplied_arguments = cached_binding
            else:
                try:
                    bound_args = overload._bind_builtin_args(args, kwargs)
                except TypeError:
                    bindings_by_call_shape[call_shape] = None
                    continue

                # Keep caller-supplied values separate from temporary defaults used for matching.
                # ``apply_defaults()`` replaces this mapping rather than mutating it.
                supplied_arguments = bound_args.arguments
                if overload.defaults:
                    # Populate the bound arguments with any default values.
                    default_args = {k: v for k, v in overload.defaults.items() if k not in bound_args.arguments}
                    warp._src.codegen.apply_defaults(bound_args, default_args)

                bound_arg_types = tuple([type(x) for x in bound_args.arguments.values()])
                binding_signature = overload.signature
                scalar = None if overload.template_scalar_param is None else get_requested_scalar(overload, bound_args)
                bindings_by_call_shape[call_shape] = (
                    bound_arg_types,
                    binding_signature,
                    scalar,
                    supplied_arguments,
                )

            desc = get_builtin_call_desc(overload, bound_arg_types, scalar)
            if desc is not None:
                return desc._replace(binding_signature=binding_signature), _get_builtin_call_args(
                    desc, binding_signature, supplied_arguments
                )

        # overload resolution or call failed
        raise RuntimeError(
            f"Couldn't find a function '{self.key}' compatible with "
            f"the arguments '{', '.join(type(x).__name__ for x in args + tuple(kwargs.values()))}'"
        )

    def call_builtin(self, desc: BuiltinCallDesc, *args, **kwargs) -> Any:
        binding_signature = desc.binding_signature or self.signature
        bound_args = binding_signature.bind(*args, **kwargs)
        if desc.overload_defaults_by_index:
            call_args = _get_builtin_call_args(desc, binding_signature, bound_args.arguments)
        else:
            call_args = tuple(bound_args.arguments.values())
        return call_builtin_from_desc(desc, call_args)

    def build(self, builder: ModuleBuilder | None, default_builder_options=None):
        self.adj.build(builder, default_builder_options)

        # complete the function return type after we have analyzed it (inferred from return statement in ast)
        if not self.value_func:

            def wrap(adj):
                def value_type(arg_types, arg_values):
                    if adj.return_var is None or len(adj.return_var) == 0:
                        return None
                    if len(adj.return_var) == 1:
                        return adj.return_var[0].type
                    else:
                        return [v.type for v in adj.return_var]

                return value_type

            self.value_func = wrap(self.adj)

    def __repr__(self):
        inputs_str = ", ".join([f"{k}: {warp._src.types.type_repr(v)}" for k, v in self.input_types.items()])
        return f"<Function {self.key}({inputs_str})>"


# The type that the overloads of built-ins take for each type of parameter
# seen so far, see `_get_builtin_arg_type()`. Python and NumPy scalars stand
# for Warp ones, as `get_builtin_call_desc()` matches them.
_builtin_arg_types: dict[type, type] = {
    float: warp._src.types.float32,
    int: warp._src.types.int32,
    bool: warp._src.types.bool,
    **{k: v for k, v in warp._src.types.np_dtype_to_warp_type.items() if isinstance(k, type)},
}


def _get_builtin_arg_type(param_type: type) -> type:
    """Return the type that the overloads of built-ins take for a parameter of the given type.

    A vector, matrix, quaternion, or transform type stands for the named type
    with the same shape and scalar type, such as ``wp.vec3f``: the type that
    this one derives from, as ``wp.quat_identity()`` returns, and its
    subclasses. Any other type only stands for itself.
    """
    arg_type = _builtin_arg_types.get(param_type)
    if arg_type is None:
        arg_type = param_type
        generic_type = getattr(param_type, "_wp_generic_type_hint_", None)
        if generic_type is not None:
            arg_type = generic_vtypes_by_params.get((generic_type, tuple(param_type._wp_type_params_)), param_type)

        _builtin_arg_types[param_type] = arg_type

    return arg_type


_DEFAULT_FUNCTION_GET_BUILTIN = Function.get_builtin
_DEFAULT_FUNCTION_CALL_BUILTIN = Function.call_builtin


class UnsupportedScalarType:
    """Placeholder standing in for an argument that names no type at all."""


def get_requested_scalar(f: Function, bound_args: inspect.BoundArguments) -> type | None:
    """Return the argument naming a call's scalar type, as a type so that it can be cached.

    Only for a built-in that has a ``template_scalar_param``; callers check that first so that
    resolving the overloads of any other built-in costs nothing.
    """
    scalar = bound_args.arguments.get(f.template_scalar_param)
    if scalar is None or isinstance(scalar, type):
        return scalar

    # Values that name no type at all still need a hashable stand-in for the descriptor cache.
    return UnsupportedScalarType


def get_builtin_type(return_type: type) -> type:
    # The return_type might just be vector_t(length=3,dtype=wp.float32), so we've got to match that
    # in the list of hard coded types so it knows it's returning one of them:
    if warp._src.types.type_is_composite(return_type):
        return_type_match = generic_vtypes_by_params.get(
            (return_type._wp_generic_type_hint_, tuple(return_type._wp_type_params_))
        )
        if return_type_match is None:
            raise RuntimeError("No match")

        return return_type_match

    return return_type


def _create_builtin_scalar_reader(value_type: type) -> Callable[[Any], Any] | None:
    """Return a function that converts the value read from a built-in's scalar result.

    ``None`` is returned when the value is the result itself.
    """
    if value_type in warp._src.types.native_scalar_types:
        # Return Python native values for backward compatibility.
        return None

    if value_type is warp._src.types.float16:
        bits_to_float = warp._src.types.half_bits_to_float
    elif value_type is warp._src.types.bfloat16:
        bits_to_float = warp._src.types.bfloat16_bits_to_float
    else:
        bits_to_float = None

    def read(value):
        if bits_to_float is not None:
            value = bits_to_float(value)

        if warp.config.legacy_scalar_return_types:
            # Pre-1.12 behavior: return a Python built-in scalar for every dtype.
            return value

        # Return the expected Warp scalar type for non-native types.
        return value_type(value)

    return read


class BuiltinCallDesc(NamedTuple):
    """Descriptor containing all invariant data needed to call a built-in C function."""

    # Calls the C function and returns its result, given a sequence of the
    # arguments that the function takes, as passed at Python scope.
    invoke: Callable[[Sequence], Any]
    arg_types: Sequence[type]  # Types passed to `add_builtin()` or defined by the `export_func` callback.
    value_type: Any  # Return type.
    binding_signature: inspect.Signature | None = None  # Optional override; None uses the primary signature.
    # Keep these pairs in a tuple so the collection cannot be changed after the
    # descriptor is created. The indices let us apply defaults to signatures
    # that use different parameter names.
    overload_defaults_by_index: tuple[tuple[int, Any], ...] = ()


def _get_builtin_call_args(
    builtin_desc: BuiltinCallDesc,
    binding_signature: inspect.Signature,
    supplied_arguments: Mapping[str, Any],
) -> tuple[Any, ...]:
    """Return call arguments with defaults from the selected overload.

    ``supplied_arguments`` must come from ``binding_signature.bind()`` so
    its values are in signature order when no defaults need to be added.
    """
    binding_param_names = tuple(binding_signature.parameters)
    default_args = {
        binding_param_names[index]: value
        for index, value in builtin_desc.overload_defaults_by_index
        if binding_param_names[index] not in supplied_arguments
    }
    if not default_args:
        return tuple(supplied_arguments.values())

    bound_args = inspect.BoundArguments(binding_signature, supplied_arguments)
    warp._src.codegen.apply_defaults(bound_args, default_args)
    return tuple(bound_args.arguments.values())


def _create_builtin_invoker(symbol: str, arg_types: Sequence[type], value_type: Any) -> Callable[[Sequence], Any]:
    """Return a function that calls a built-in C function and returns its result.

    The returned function takes a sequence of the C function's arguments, as
    passed at Python scope, and raises a ``ValueError`` when given more or
    fewer than there are ``arg_types``.

    Everything that only depends on the built-in is worked out here, so that
    a call only converts its scalar arguments and allocates its result.
    """
    # Use a function pointer of our own, so that setting its return type has
    # no effect on the one that `runtime.core` hands out to other callers.
    c_func = warp._src.context.runtime.core[symbol]
    c_func.restype = None

    # How to pack each argument into its C type, or `None` to pass it as is:
    # ctypes passes an array, which every built-in Warp type is, as a pointer
    # to its storage.
    converters = []
    for arg_type in arg_types:
        if issubclass(arg_type, ctypes.Array):
            converters.append(None)
        elif arg_type is warp._src.types.float16:
            converters.append(lambda x, ctype=arg_type._type_: ctype(warp._src.types.float_to_half_bits(x)))
        elif arg_type is warp._src.types.bfloat16:
            converters.append(lambda x, ctype=arg_type._type_: ctype(warp._src.types.float_to_bfloat16_bits(x)))
        else:
            converters.append(arg_type._type_)

    # Checking for a sequence goes through the machinery of abstract classes,
    # which is slow the first time: tell a tuple, a list, or a type apart
    # before resorting to it.
    if value_type is None:
        value_types = ()
    elif isinstance(value_type, (tuple, list)) or (
        not isinstance(value_type, type) and isinstance(value_type, Sequence)
    ):
        value_types = tuple(value_type)
    else:
        value_types = (value_type,)

    value_ctypes = tuple([warp._src.types.type_ctype(x) for x in value_types])

    arg_count = len(converters)
    result_count = len(value_ctypes)
    byref = ctypes.byref

    # Most built-ins take up to three arguments and return one value. Each of
    # these shapes gets a function of its own, which unpacks its arguments,
    # checking their count on the way, and spells out the call. Compiling a
    # function for every shape instead would make the first calls slower.
    if result_count == 1 and arg_count <= 3 and issubclass(value_ctypes[0], ctypes.Array):
        # A built-in Warp type. The C function writes every component, so the
        # result is allocated without initializing it.
        result_ctype = value_ctypes[0]
        new = result_ctype.__new__
        c0, c1, c2 = (*converters, None, None, None)[:3]

        if arg_count == 0:

            def invoke(params):
                () = params
                ret = new(result_ctype)
                c_func(ret)
                return ret

        elif arg_count == 1:

            def invoke(params):
                (a0,) = params
                ret = new(result_ctype)
                c_func(a0 if c0 is None else c0(a0), ret)
                return ret

        elif arg_count == 2:

            def invoke(params):
                a0, a1 = params
                ret = new(result_ctype)
                c_func(a0 if c0 is None else c0(a0), a1 if c1 is None else c1(a1), ret)
                return ret

        else:

            def invoke(params):
                a0, a1, a2 = params
                ret = new(result_ctype)
                c_func(a0 if c0 is None else c0(a0), a1 if c1 is None else c1(a1), a2 if c2 is None else c2(a2), ret)
                return ret

        return invoke

    if result_count == 1 and 1 <= arg_count <= 3 and not issubclass(value_ctypes[0], ctypes.Structure):
        # A scalar. Hardly any built-in returns one without taking arguments.
        result_ctype = value_ctypes[0]
        read = _create_builtin_scalar_reader(value_types[0])
        c0, c1, c2 = (*converters, None, None)[:3]

        if arg_count == 1:

            def invoke(params):
                (a0,) = params
                ret = result_ctype()
                c_func(a0 if c0 is None else c0(a0), byref(ret))
                return ret.value if read is None else read(ret.value)

        elif arg_count == 2:

            def invoke(params):
                a0, a1 = params
                ret = result_ctype()
                c_func(a0 if c0 is None else c0(a0), a1 if c1 is None else c1(a1), byref(ret))
                return ret.value if read is None else read(ret.value)

        else:

            def invoke(params):
                a0, a1, a2 = params
                ret = result_ctype()
                c_func(
                    a0 if c0 is None else c0(a0), a1 if c1 is None else c1(a1), a2 if c2 is None else c2(a2), byref(ret)
                )
                return ret.value if read is None else read(ret.value)

        return invoke

    # Any other shape: more arguments, no result, several results, or a structure.
    conversions = tuple([(i, x) for i, x in enumerate(converters) if x is not None])

    # How to allocate each result, and whether to pass it by reference.
    allocators = tuple([(x.__new__, x, not issubclass(x, ctypes.Array)) for x in value_ctypes])

    # How to read each scalar result. Other results are returned as they are.
    readers = tuple(
        [
            (i, _create_builtin_scalar_reader(x))
            for i, (x, y) in enumerate(zip(value_types, value_ctypes, strict=True))
            if not issubclass(y, (ctypes.Array, ctypes.Structure))
        ]
    )

    def invoke(params):
        c_params = list(params)
        if len(c_params) != arg_count:
            raise ValueError(f"expected {arg_count} arguments but got {len(c_params)}")

        for i, convert in conversions:
            c_params[i] = convert(c_params[i])

        rets = []
        for new, result_ctype, passes_by_ref in allocators:
            ret = new(result_ctype)
            rets.append(ret)
            c_params.append(byref(ret) if passes_by_ref else ret)

        c_func(*c_params)

        for i, read in readers:
            value = rets[i].value
            rets[i] = value if read is None else read(value)

        if result_count == 1:
            return rets[0]

        return tuple(rets) if rets else None

    return invoke


@functools.cache
def get_builtin_call_desc(
    func: Function,
    param_types: Sequence,
    scalar: type | None = None,
) -> BuiltinCallDesc | None:
    """
    Extract any invariant that can be cached to optimize calls to a built-in
    function, as long as parameters with the same types are passed.

    If the function signature is not compatible with the given parameters,
    ``None`` is returned.
    """
    init()

    if func.mangled_name is None or func.generic:
        return None

    if len(func.input_types) != len(param_types):
        return None

    if func.template_scalar_param is None:
        if scalar is not None:
            return None
    elif scalar is None:
        # The built-in's own default applies.
        scalar = func.template_scalar_default
    else:
        # A scalar type is spelled as a Warp type, or as one of Python's `float`, `int`, and `bool`
        # standing in for its Warp counterpart as in kernels. Anything else, or a type this
        # built-in cannot be instantiated with, matches no overload.
        scalar = warp._src.types.type_to_warp(scalar)
        if scalar not in get_template_scalars(func):
            return None

    func_args = get_export_args(func)

    arg_types = []
    for i, (_, arg_type) in enumerate(func_args.items()):
        param_type = param_types[i]

        if issubclass(param_type, ctypes.Array):
            if not issubclass(arg_type, ctypes.Array):
                return None

            # The given parameter is also a built-in Warp type, so we only need
            # to make sure that it matches with the argument.
            if param_type is not arg_type and not warp._src.types.types_equal(param_type, arg_type):
                return None
        elif issubclass(arg_type, ctypes.Array) or not (
            issubclass(param_type, arg_type)
            or (param_type is float and arg_type is warp._src.types.float32)
            or (param_type is int and arg_type is warp._src.types.int32)
            or (param_type is bool and arg_type is warp._src.types.bool)
            or warp._src.types.np_dtype_to_warp_type.get(param_type, None) is arg_type
        ):
            # Checking for a sequence goes through the machinery of abstract
            # classes, so it's only done to report a parameter that doesn't
            # match: the calls that resolve don't pay for it.
            if issubclass(param_type, Sequence):
                raise TypeError(
                    "Built-in functions cannot be called with non-Warp array types, "
                    "such as lists, tuples, and NumPy arrays. Use a Warp type "
                    "such as `wp.vec`, `wp.mat`, `wp.quat`, or `wp.transform`."
                )

            return None

        arg_types.append(arg_type)

    # Validate the export only once the parameters match, since most overloads tried are rejected
    # above. A mangled name already implies an exported overload with simple types, so only the
    # result type remains to check.
    value_type = get_export_value_type(func, func_args, scalar)
    if not is_exportable_value_type(value_type):
        return None

    # Retrieve the built-in function from Warp's dll only after confirming that
    # this overload is exported and compatible with the given parameters. A built-in that names
    # the scalar type to instantiate with has one symbol per type, named after the scalar that
    # `export_builtin()` instantiated it with rather than after the result type, which is free to
    # be anything.
    if func.template_scalar_param is None or scalar is func.template_scalar_default:
        symbol = func.mangled_name
    else:
        symbol = func.mangle(scalar)

    invoke = _create_builtin_invoker(symbol, arg_types, value_type)

    overload_defaults_by_index = ()
    if func.defaults:
        overload_defaults_by_index = tuple(
            [(i, func.defaults[name]) for i, name in enumerate(func.signature.parameters) if name in func.defaults]
        )

    return BuiltinCallDesc(
        invoke,
        arg_types,
        value_type,
        overload_defaults_by_index=overload_defaults_by_index,
    )


# Weak references to the built-ins that have had a `Function._resolved_calls`.
# Listing the built-ins rather than their dicts keeps none of those that
# `Function.add_overload()` replaced.
_builtins_with_resolved_calls: set[weakref.ref[Function]] = set()

_clear_builtin_call_descs = get_builtin_call_desc.cache_clear


def _clear_builtin_call_caches() -> None:
    """Clear the cache of ``get_builtin_call_desc()`` along with the calls resolved from it."""
    _clear_builtin_call_descs()
    # Go through a copy: the set changes when another thread makes a
    # built-in's first call, and when a built-in is collected.
    for ref in _builtins_with_resolved_calls.copy():
        func = ref()
        if func is not None:
            calls = func._resolved_calls
            if calls is not None:
                calls.clear()


# The resolved calls come from the descriptors, so they go when those do.
get_builtin_call_desc.cache_clear = _clear_builtin_call_caches


def call_builtin_from_desc(
    builtin_desc: BuiltinCallDesc,
    params: Sequence,
) -> Any:
    """Call a C function using its descriptor.

    Given built-in invariants returned by `get_builtin_call_desc()`,
    this packs the given parameters to their corresponding C types, and calls
    the underlying C function.
    """
    # Parameters past the ones that the C function takes, such as one naming
    # a scalar type, only select the overload.
    return builtin_desc.invoke(params[: len(builtin_desc.arg_types)])


_SMEM_MITIGATION_MSG = (
    "Warp reserves shared memory for every tile expression in the kernel, including tiles that are no longer "
    "live. Reduce the number of tile expressions, shrink the tiles, or lower block_dim. See "
    "https://nvidia.github.io/warp/stable/user_guide/programming_model/tiles.html#tile-shared-memory-budget"
)


def _smem_shortfall_clause(block_dim: int, requested: int, static: int, device_max: int) -> str | None:
    """Describe the gap between a dynamic shared memory request and the budget a kernel can reach.

    The returned clause is meant to follow a lead-in naming the request, as in
    ``f"requests {requested} bytes, {clause}"``. ``device_max`` is the device's opt-in maximum and
    ``static`` is the loaded kernel's static shared memory, or ``-1`` when the driver query failed.

    Returns ``None`` when the static size is unknown or the request actually fits, so callers keep
    their generic message instead of blaming shared memory for an unrelated driver failure.
    """
    if static < 0:
        return None

    available = device_max - static
    if requested <= available:
        return None

    return (
        f"but only {available} bytes are available at block_dim={block_dim} (device limit {device_max} "
        f"bytes, minus {static} bytes of static shared memory this kernel reserves)"
    )


class KernelHooks:
    def __init__(
        self,
        forward,
        backward,
        forward_smem_bytes=0,
        backward_smem_bytes=0,
        cluster_dim=1,
        det_launch_meta: DeterministicMeta | None = None,
        forward_smem_shortfall: str | None = None,
        backward_smem_shortfall: str | None = None,
    ):
        self.forward = forward
        self.backward = backward

        self.forward_smem_bytes = forward_smem_bytes
        self.backward_smem_bytes = backward_smem_bytes

        # Shortfall clause for a direction whose dynamic shared memory could not be configured,
        # or None when it configured cleanly. Formatted once here because every input is fixed
        # for the life of this ModuleExec, so the launch failure path re-derives nothing.
        self.forward_smem_shortfall = forward_smem_shortfall
        self.backward_smem_shortfall = backward_smem_shortfall

        # Effective CUDA Thread Block Cluster size baked into the loaded
        # CUfunction(s): the requested cluster_dim when the compile target carries
        # the attribute, otherwise 1. Resolved once here so the launch hot path
        # reads a single attribute instead of recomputing it per call.
        self.cluster_dim = cluster_dim

        # Launch metadata for this module variant; kernel.adj.det_meta is
        # codegen scratch and may describe a different variant.
        self.det_launch_meta = det_launch_meta


# Hardware upper bound for the non-portable cluster range (9-16), valid on
# Hopper and Blackwell. The usable maximum for a given kernel and device is
# queried at runtime via get_cuda_max_cluster_dim().
_MAX_CLUSTER_SIZE = 16


def _normalize_enable_cuda_smem_spilling(value) -> bool:
    """Validate an ``enable_cuda_smem_spilling`` decorator value."""
    if not isinstance(value, bool):
        raise TypeError(f"enable_cuda_smem_spilling must be a bool, got {type(value).__name__}: {value!r}")

    return value


def _normalize_cuda_max_registers(value) -> int:
    """Validate and canonicalize a ``cuda_max_registers`` decorator value."""
    if isinstance(value, bool):
        raise TypeError(f"cuda_max_registers must be a positive int, got bool {value!r}")
    if not isinstance(value, int):
        raise TypeError(f"cuda_max_registers must be a positive int, got {type(value).__name__}: {value!r}")
    if value < 1:
        raise ValueError(f"cuda_max_registers must be >= 1, got {value!r}")

    return value


def _normalize_cluster_dim(value) -> int:
    """Validate and canonicalize a ``cluster_dim`` decorator value.

    Warp launches CUDA kernels with a 1D hardware grid, so ``cluster_dim`` is a
    scalar CTA count. Codegen maps ``N`` to CUDA ``__cluster_dims__(N, 1, 1)``.

    Returns the canonical positive ``int`` value.

    Raises ``ValueError`` (or ``TypeError`` for non-numeric input) on any
    invalid value.
    """
    if isinstance(value, bool):
        # bool is a subclass of int; reject early to avoid surprising values.
        raise TypeError(f"cluster_dim must be an int CTA count, got bool {value!r}")
    if not isinstance(value, int):
        raise TypeError(
            "cluster_dim must be an int CTA count; Warp uses a 1D hardware launch grid and does not "
            f"support multidimensional CUDA cluster shapes, got {type(value).__name__}: {value!r}"
        )
    if value < 1:
        raise ValueError(f"cluster_dim must be >= 1, got {value!r}")
    if value > _MAX_CLUSTER_SIZE:
        raise ValueError(f"cluster_dim must be <= {_MAX_CLUSTER_SIZE} (Hopper non-portable cap), got {value!r}")

    return value


def _get_kernel_cluster_dim(kernel) -> int:
    """Return the normalized cluster_dim from merged module/kernel options.

    Hot path: most kernels never set cluster_dim, so probe both dicts directly
    instead of building a merged dict. Kernel-level values are pre-normalized at
    decoration time (see ``_normalize_cluster_dim`` in the decorator) and can be
    trusted as-is. Module-level overrides bypass the decorator (e.g.
    ``set_module_options``), so they are validated here on first launch.
    """
    cd = kernel.options.get("cluster_dim")
    if cd is not None:
        return cd
    cd = kernel.module.options.get("cluster_dim", 1)
    return cd if cd == 1 else _normalize_cluster_dim(cd)


def _cluster_dim_target_status(device_arch: int | None, compile_arch: int | None) -> str:
    """Classify how a ``cluster_dim > 1`` request maps to a compile target.

    Thread block clusters require a compile target of sm90+. Below that, the
    ``WP_CLUSTER_DIMS`` macro (guarded by ``__CUDA_ARCH__ >= 900`` in codegen)
    expands to nothing, so the requested ``__cluster_dims__`` attribute silently
    vanishes from the generated kernel.

    Args:
        device_arch: Compute capability of the backing device, or ``None`` for
            an ahead-of-time compile with no backing device.
        compile_arch: Compute capability the module is (being) compiled for.

    Returns:
        ``"active"`` -- the compile target supports clusters (>= sm90); the
        cluster attribute is present and should be configured on the CUfunction.

        ``"ignored"`` -- a genuine sub-cluster *device* (arch < 90) compiling its
        own code. Clustering is silently dropped so portable code that sets
        ``cluster_dim`` still runs unclustered on older hardware.

        ``"dropped"`` -- the target is below sm90 but this is not a genuine
        sub-cluster device: either a cluster-capable device compiled for a lower
        target (e.g. ``warp.config.ptx_target_arch < 90``) or an AOT compile with
        no backing device. The requested cluster attribute would silently vanish,
        so callers should raise instead of reasoning about clustering that is not
        present in the binary.
    """
    if compile_arch is not None and compile_arch >= 90:
        return "active"
    if device_arch is not None and device_arch < 90:
        return "ignored"
    return "dropped"


def _validate_cluster_launch(cluster_dim: int, dim: int, block_dim: int, max_blocks: int) -> None:
    """Reject clustered launches whose grid is not a clean multiple of ``cluster_dim``.

    Warp kernels run their body only while ``_idx < dim``, so a launch grid padded
    beyond ``ceil(dim / block_dim)`` would launch CTAs that join their cluster but
    skip the body, leaving cluster collectives (distributed shared memory, cluster
    barriers) waiting on peers that never participate. Rather than pad, require the
    block count to be cluster-aligned and fail with a clear error otherwise.
    """
    if cluster_dim <= 1:
        return

    if 0 < max_blocks < cluster_dim:
        raise ValueError(
            f"Clustered kernel launches require max_blocks to be 0 or at least cluster_dim; "
            f"got max_blocks={max_blocks}, cluster_dim={cluster_dim}"
        )

    num_blocks = (dim + block_dim - 1) // block_dim
    if num_blocks % cluster_dim != 0:
        raise ValueError(
            f"Clustered kernel launch requires the block count ceil(dim / block_dim) to be a "
            f"multiple of cluster_dim; got {num_blocks} blocks (dim={dim}, block_dim={block_dim}) "
            f"for cluster_dim={cluster_dim}. Pad the launch dimension up to a whole number of "
            f"clusters and guard out-of-range threads in the kernel (e.g. `if tid >= n: return`)."
        )


# caches source and compiled entry points for a kernel (will be populated after module loads)
class Kernel:
    """Warp kernel object, typically created by decorating a Python function with :func:`@wp.kernel <warp.kernel>`.

    Kernels can be launched on CPU or GPU devices using :func:`warp.launch`.
    """

    def __init__(self, func, key=None, module=None, options=None, code_transformers=None, source=None):
        self.func = func

        if module is None:
            self.module = _get_module(func.__module__, func.__qualname__)
        else:
            self.module = module

        if key is None:
            self.key = warp._src.codegen.make_full_qualified_name(func)
        else:
            self.key = key

        self.options = {} if options is None else options

        # Cached so wp.launch() can reject non-Warp entry points without a dict lookup
        # on every launch.
        self.uses_warp_entry_point_abi = self.options.get("entry_point_abi", "warp") == "warp"

        if code_transformers is None:
            code_transformers = []

        self.adj = warp._src.codegen.Adjoint(func, transformers=code_transformers, source=source)
        self.return_annotation = self.adj.arg_types.pop("return", None)
        if self.return_annotation is types.NoneType:
            self.return_annotation = None

        # check if generic
        self.is_generic = False
        for arg_type in self.adj.arg_types.values():
            if warp._src.types.type_is_generic(arg_type):
                self.is_generic = True
                break

        # unique signature (used to differentiate instances of generic kernels during codegen)
        self.sig = ""

        # known overloads for generic kernels, indexed by type signature
        self.overloads = {}

        # generic kernel that was used to instantiate this overload
        self.generic_parent = None

        # argument indices by name
        self.arg_indices = {a.label: i for i, a in enumerate(self.adj.args)}

        # hash and mangled name will be computed when the module is built
        self._hash: bytes | None = None
        self._mangled_name: str | None = None

        # effective grid_stride, resolved with the hash when the module is built and read at launch
        self.grid_stride: bool | None = None

        # cache for invoke() struct types (avoids dynamic type() calls)
        self._invoke_cache = {}

        if self.module:
            self.module.register_kernel(self)

    def infer_argument_types(self, args):
        template_types = list(self.adj.arg_types.values())

        if len(args) != len(template_types):
            raise RuntimeError(f"Invalid number of arguments for kernel {self.key}")

        arg_names = list(self.adj.arg_types.keys())

        try:
            return warp._src.types.infer_argument_types(args, template_types, arg_names)
        except TypeError as error:
            raise TypeError(f"Error launching kernel '{self.key}': {error}") from error

    def add_overload(self, arg_types):
        if len(arg_types) != len(self.adj.arg_types):
            raise RuntimeError(f"Invalid number of arguments for kernel {self.key}")

        # Callers such as optimizers pass live arrays as descriptors. Never retain those allocations
        # or application subclass identities in the compiler's specialization types.
        arg_names = list(self.adj.arg_types.keys())
        normalized_types = []
        for arg_name, arg_type in zip(arg_names, arg_types, strict=True):
            try:
                normalized_types.append(warp._src.types._normalize_array_argument_type(arg_type))
            except TypeError as error:
                raise TypeError(f"Kernel '{self.key}', argument '{arg_name}': {error}") from error
        return self._add_normalized_overload(normalized_types)

    def _add_normalized_overload(self, arg_types):
        """Look up or create an overload from already normalized compiler types."""

        # get a type signature from the given argument types
        sig = warp._src.types.get_signature(arg_types, func_name=self.key)
        ovl = self.overloads.get(sig)
        if ovl is not None:
            # return the existing overload matching the signature
            return ovl

        # Log that we're creating a new overload (will trigger module hash change and recompilation)
        log_debug(f"[Kernel.add_overload] Creating new overload for {self.key}: {sig}")

        arg_names = list(self.adj.arg_types.keys())
        template_types = list(self.adj.arg_types.values())

        # make sure all argument types are concrete and match the kernel parameters
        for i in range(len(arg_types)):
            if not warp._src.types.type_matches_template(arg_types[i], template_types[i]):
                if warp._src.types.type_is_generic(arg_types[i]):
                    raise TypeError(
                        f"Kernel {self.key} argument '{arg_names[i]}' cannot be generic, got {type_repr(arg_types[i])}"
                    )
                else:
                    raise TypeError(
                        f"Kernel {self.key} argument '{arg_names[i]}' type mismatch: expected {type_repr(template_types[i])}, got {type_repr(arg_types[i])}"
                    )

        overload_annotations = dict(zip(arg_names, arg_types, strict=True))

        # instantiate this kernel with the given argument types
        ovl = shallowcopy(self)
        ovl.adj = warp._src.codegen.Adjoint(self.func, overload_annotations, source=self.adj.source)
        ovl.is_generic = False
        ovl.overloads = {}
        ovl.sig = sig
        ovl.generic_parent = self

        self.overloads[sig] = ovl

        self.module.mark_modified()

        return ovl

    def get_overload(self, arg_types):
        sig = warp._src.types.get_signature(arg_types, func_name=self.key)
        return self.overloads.get(sig)

    @property
    def hash(self) -> bytes | None:
        return self._hash

    @hash.setter
    @synchronized(_codegen_lock)
    def hash(self, value: bytes | None) -> None:
        self._hash = value
        # The mangled name includes the hash, so invalidate the derived cache.
        self._mangled_name = None

    @synchronized(_codegen_lock)
    def get_mangled_name(self, *, kernel_hash: bytes | None = None) -> str:
        # An explicit hash can belong to a different variant than self.hash,
        # so it must neither read nor update the shared mangled-name cache.
        if kernel_hash is None and self._mangled_name is not None:
            return self._mangled_name

        if self.module.options["strip_hash"]:
            name = self.key
        else:
            active_hash = self.hash if kernel_hash is None else kernel_hash
            if active_hash is None:
                raise RuntimeError(f"Missing hash for kernel {self.key} in module {self.module.name}")

            # TODO: allow customizing the number of hash characters used
            hash_suffix = active_hash.hex()[:8]

            name = f"{self.key}_{hash_suffix}"

        if kernel_hash is None:
            self._mangled_name = name
        return name

    def __call__(self, *args, **kwargs):
        # we implement this function only to ensure Kernel is a callable object
        # so that we can document Warp kernels in the same way as Python functions
        # annotated by @wp.kernel (see functools.update_wrapper())
        raise NotImplementedError("Kernel.__call__() is not implemented, please use wp.launch() instead")


# ----------------------

# Type variables for the @func decorator overloads below.
# ParamSpec preserves the decorated function's signature for static type checkers,
# so IDEs show the original parameters instead of generic (*args, **kwargs).
_FuncParams = ParamSpec("_FuncParams")
_FuncReturn = TypeVar("_FuncReturn")


@typing_overload
def func(f: Callable[_FuncParams, _FuncReturn]) -> Callable[_FuncParams, _FuncReturn]:
    """Register a Warp function (bare decorator: ``@wp.func``)."""
    ...


@typing_overload
def func(
    f: None = None,
    *,
    name: str | None = None,
    module: Module | Literal["unique"] | str | None = None,
    inline: bool | None = None,
) -> Callable[[Callable[_FuncParams, _FuncReturn]], Callable[_FuncParams, _FuncReturn]]:
    """Register a Warp function (decorator with arguments: ``@wp.func(...)``)."""
    ...


def func(
    f: Callable | None = None,
    *,
    name: str | None = None,
    module: Module | Literal["unique"] | str | None = None,
    inline: bool | None = None,
):
    """Decorator to define a Warp function callable from kernels and other Warp functions.

    Args:
        f: The Python callable to register as a Warp function.
        name: Sets the function key used for registration and native code
            generation. If ``None``, Warp derives the key from ``f``.
        module: The Warp module in which to register the function. If ``None``,
            Warp infers the module from ``f``. Pass ``"unique"`` to create a
            new module, or a string to register the function in a named module.
        inline: Whether the function is inlined into its call sites. ``None``
            leaves the choice to the backend compiler. ``True`` requires
            inlining (CUDA ``__forceinline__``), overriding the compiler's own
            heuristic. ``False`` keeps the function out of line (CUDA
            ``__noinline__``).

    The inline hint covers the generated adjoint as well as the forward function, and is
    lowered per backend so the decorated function stays valid for CPU and CUDA.

    See also:
        :func:`warp.kernel` for defining kernels that can be launched on devices.
    """

    if inline is not None and not isinstance(inline, bool):
        raise TypeError(f"inline must be a bool or None, got {type(inline).__name__}: {inline!r}")

    inline_hint = None if inline is None else ("forceinline" if inline else "noinline")

    frame = inspect.currentframe()
    try:
        if frame is None or frame.f_back is None:
            scope_locals = {}
        else:
            scope_locals = frame.f_back.f_locals
    finally:
        # Avoid a reference cycle that would retain the caller stack.
        del frame

    def wrapper(f, *args, **kwargs):
        if name is None:
            key = warp._src.codegen.make_full_qualified_name(f)
        else:
            key = name

        if module is None:
            m = _get_module(f.__module__, f.__qualname__)
        elif module == "unique":
            m = Module(f.__name__, None)
        elif isinstance(module, str):
            m = get_module(module)
        else:
            m = module

        doc = getattr(f, "__doc__", "") or ""
        Function(
            func=f,
            key=key,
            namespace="",
            module=m,
            value_func=None,
            scope_locals=scope_locals,
            doc=doc.strip(),
            inline_hint=inline_hint,
        )  # value_type not known yet, will be inferred during Adjoint.build()

        # use the top of the list of overloads for this key
        g = m.functions[key]
        # copy over the function attributes, including docstring
        return functools.update_wrapper(g, f)

    if f is None:
        # Arguments were passed to the decorator.
        return wrapper

    return wrapper(f)


def func_native(snippet: str, adj_snippet: str | None = None, replay_snippet: str | None = None):
    """Register a Warp function implemented by a native C++/CUDA snippet.

    ``@wp.func_native`` is an escape hatch for operations that are easier to
    express in native code than in Warp's kernel language, such as CUDA
    intrinsics, shared-memory synchronization patterns, or small C++ helper
    expressions. The decorated Python function is a typed stub: its argument
    names become the variable names available inside the snippet, and its body
    should be ``...``.

    Args:
        snippet: Native C++/CUDA code inserted into the generated forward
            function body.
        adj_snippet: Optional native code inserted into the generated adjoint
            function body. Use ``adj_``-prefixed argument names, and ``adj_ret``
            for the adjoint of a return value.
        replay_snippet: Optional native code used when Warp replays the forward
            function while executing the generated backward pass. Use this when
            replaying ``snippet`` would repeat an unsafe side effect, such as
            incrementing an atomic counter.

    Returns:
        A decorator that registers the typed stub as a Warp function.

    Note:
        Compute thread indices in the calling kernel or function and pass them
        explicitly; snippets cannot call :func:`wp.tid() <warp.tid>`.
        Pure C++ snippets can be used by CPU kernels, while CUDA-specific
        constructs require CUDA kernels. If the snippet returns a value, the
        Python stub must declare the return type. Struct return values are not
        supported.

    Example:
        Insert a native element-wise operation:

        .. code-block:: python

            snippet = "out[tid] = x[tid] + 1.0f;"


            @wp.func_native(snippet)
            def increment(
                x: wp.array[wp.float32],
                out: wp.array[wp.float32],
                tid: int,
            ): ...


            @wp.kernel
            def kernel(x: wp.array[wp.float32], out: wp.array[wp.float32]):
                tid = wp.tid()
                increment(x, out, tid)

        Use CUDA shared memory:

        This pattern assumes the kernel is launched with ``block_dim=128``.

        .. code-block:: python

            snippet = '''
                int local_tid = threadIdx.x;
                __shared__ int values[128];
                values[local_tid] = arr[tid];
                __syncthreads();
                out[tid] = values[127 - local_tid];
                '''


            @wp.func_native(snippet)
            def reverse_block(arr: wp.array[int], out: wp.array[int], tid: int): ...

        Provide an adjoint snippet for differentiability:

        .. code-block:: python

            snippet = "out[tid] = 2.0f * x[tid] + y[tid];"
            adj_snippet = '''
                adj_x[tid] += 2.0f * adj_out[tid];
                adj_y[tid] += adj_out[tid];
                '''


            @wp.func_native(snippet=snippet, adj_snippet=adj_snippet)
            def axpy(
                x: wp.array[wp.float32],
                y: wp.array[wp.float32],
                out: wp.array[wp.float32],
                tid: int,
            ): ...

    See Also:
        :ref:`Native Snippets in Warp Kernels <native_functions>`
    """

    frame = inspect.currentframe()
    try:
        if frame is None or frame.f_back is None:
            scope_locals = {}
        else:
            scope_locals = frame.f_back.f_locals
    finally:
        # Avoid a reference cycle that would retain the caller stack.
        del frame

    def snippet_func(f: Callable) -> Callable:
        name = warp._src.codegen.make_full_qualified_name(f)

        m = _get_module(f.__module__, f.__qualname__)
        Function(
            func=f,
            key=name,
            namespace="",
            module=m,
            native_snippet=snippet,
            adj_native_snippet=adj_snippet,
            replay_snippet=replay_snippet,
            scope_locals=scope_locals,
        )  # value_type not known yet, will be inferred during Adjoint.build()
        g = m.functions[name]
        # copy over the function attributes, including docstring
        return functools.update_wrapper(g, f)

    return snippet_func


def func_grad(forward_fn):
    """
    Decorator to register a custom gradient function for a given forward function.
    The function signature must correspond to one of the function overloads in the following way:
    the first part of the input arguments are the original input variables with the same types as their
    corresponding arguments in the original function, and the second part of the input arguments are the
    adjoint variables of the output variables (if available) of the original function with the same types as the
    output variables. The function must not return anything.
    """

    def wrapper(grad_fn):
        generic = any(warp._src.types.type_is_generic(x) for x in forward_fn.input_types.values())
        if generic:
            raise RuntimeError(
                f"Cannot define custom grad definition for {forward_fn.key} since functions with generic input arguments are not yet supported."
            )

        reverse_args = {}
        reverse_args.update(forward_fn.input_types)

        # create temporary Adjoint instance to analyze the function signature
        adj = warp._src.codegen.Adjoint(
            grad_fn, skip_forward_codegen=True, skip_reverse_codegen=False, transformers=forward_fn.adj.transformers
        )

        from warp._src.types import types_equal  # noqa: PLC0415

        grad_args = adj.args
        grad_sig = warp._src.types.get_signature([arg.type for arg in grad_args], func_name=forward_fn.key)

        generic = any(warp._src.types.type_is_generic(x.type) for x in grad_args)
        if generic:
            raise RuntimeError(
                f"Cannot define custom grad definition for {forward_fn.key} since the provided grad function has generic input arguments."
            )

        def match_function(f):
            # check whether the function overload f matches the signature of the provided gradient function
            if not hasattr(f.adj, "return_var"):
                # we have to temporarily build this function to figure out its return type(s);
                # note that we do not have a ModuleBuilder instance here at this wrapping stage, hence we
                # have to create a dummy builder; inject output_arch since tile built-in dispatch reads it
                builder = ModuleBuilder(Module("dummy", None), f.module.options | {"output_arch": None})
                f.adj.build(builder)
            expected_args = list(f.input_types.items())
            if f.adj.return_var is not None:
                expected_args += [(f"adj_ret_{var.label}", var.type) for var in f.adj.return_var]
            if len(grad_args) != len(expected_args):
                return False
            if any(
                not types_equal(a.type, exp_type) for a, (_, exp_type) in zip(grad_args, expected_args, strict=True)
            ):
                return False
            return True

        def add_custom_grad(f: Function):
            # register custom gradient function
            f.custom_grad_func = Function(
                grad_fn,
                key=f.key,
                native_func=f.native_func,
                namespace=f.namespace,
                input_types=reverse_args,
                value_func=None,
                module=f.module,
                skip_forward_codegen=True,
                custom_reverse_mode=True,
                custom_reverse_num_input_args=len(f.input_types),
                skip_adding_overload=False,
                code_transformers=f.adj.transformers,
                inline_hint=f.inline_hint,
            )
            f.adj.skip_reverse_codegen = True

        if hasattr(forward_fn, "user_overloads") and len(forward_fn.user_overloads):
            # find matching overload for which this grad function is defined
            for sig, f in forward_fn.user_overloads.items():
                if not grad_sig.startswith(sig):
                    continue
                if match_function(f):
                    add_custom_grad(f)
                    return grad_fn
            raise RuntimeError(
                f"No function overload found for gradient function {grad_fn.__qualname__} for function {forward_fn.key}"
            )
        else:
            # resolve return variables
            forward_fn.build(None, forward_fn.module.options)

            expected_args = list(forward_fn.input_types.items())
            if forward_fn.adj.return_var is not None:
                expected_args += [(f"adj_ret_{var.label}", var.type) for var in forward_fn.adj.return_var]

            # check if the signature matches this function
            if match_function(forward_fn):
                add_custom_grad(forward_fn)
            else:
                raise RuntimeError(
                    f"Gradient function {grad_fn.__qualname__} for function {forward_fn.key} has an incorrect signature. The arguments must match the "
                    "forward function arguments plus the adjoint variables corresponding to the return variables:"
                    f"\n{', '.join(f'{nt[0]}: {nt[1].__name__}' for nt in expected_args)}"
                )

        return grad_fn

    return wrapper


def func_replay(forward_fn):
    """
    Decorator to register a custom replay function for a given forward function.
    The replay function is the function version that is called in the forward phase of the backward pass (replay mode) and corresponds to the forward function by default.
    The provided function has to match the signature of one of the original forward function overloads.
    """

    def wrapper(replay_fn):
        generic = any(warp._src.types.type_is_generic(x) for x in forward_fn.input_types.values())
        if generic:
            raise RuntimeError(
                f"Cannot define custom replay definition for {forward_fn.key} since functions with generic input arguments are not yet supported."
            )

        args = get_function_args(replay_fn)
        arg_types = list(args.values())
        generic = any(warp._src.types.type_is_generic(x) for x in arg_types)
        if generic:
            raise RuntimeError(
                f"Cannot define custom replay definition for {forward_fn.key} since the provided replay function has generic input arguments."
            )

        f = forward_fn.get_overload(arg_types, {})
        if f is None:
            inputs_str = ", ".join([f"{k}: {v.__name__}" for k, v in args.items()])
            raise RuntimeError(
                f"Could not find forward definition of function {forward_fn.key} that matches custom replay definition with arguments:\n{inputs_str}"
            )
        f.custom_replay_func = Function(
            replay_fn,
            key=f"replay_{f.key}",
            namespace=f.namespace,
            input_types=f.input_types,
            value_func=f.value_func,
            export_func=f.export_func,
            dispatch_func=f.dispatch_func,
            module=f.module,
            skip_reverse_codegen=True,
            skip_adding_overload=True,
            code_transformers=f.adj.transformers,
            inline_hint=f.inline_hint,
        )
        return replay_fn

    return wrapper


class GradWrapper:
    """Wrapper returned by warp.grad() that enables function gradient computation in the forward pass.

    When this wrapper is called with the same arguments as the original function,
    it generates code that computes the gradient of the function's outputs with
    respect to its inputs, assuming an adjoint return value of 1.0.

    This class should not be instantiated directly. Use ``warp.grad(func)`` instead.
    """

    def __init__(self, func: Function):
        self.func = func

    def __call__(self, *args, **kwargs):
        # This should never be called at Python runtime
        raise RuntimeError("grad() wrapper can only be called inside Warp kernels and functions.")

    def __repr__(self):
        return f"GradWrapper({self.func.key})"


def grad(func: Callable) -> GradWrapper:
    """Return a callable that computes the gradient of the given function.

    When called with the same arguments as the original function, returns
    the gradients for each input.

    Args:
        func: A Warp function (decorated with :func:`@wp.func <warp.func>` or a builtin).

    Returns:
        A callable that, when called with the function's inputs, returns
        the gradient(s) for each input. If the function has a single input,
        returns a single gradient value. If the function has multiple inputs,
        returns a tuple of gradients.

    Example::

        import warp as wp


        @wp.func
        def square(x: float):
            return x * x


        @wp.kernel
        def my_kernel(x: wp.array[float], grad_x: wp.array[float]):
            tid = wp.tid()
            # Compute d(x*x)/d(x) = 2*x
            grad_x[tid] = wp.grad(square)(x[tid])


        # For functions with multiple inputs:
        @wp.kernel
        def kernel2(
            a: wp.array[float],
            b: wp.array[float],
            grad_a: wp.array[float],
            grad_b: wp.array[float],
        ):
            tid = wp.tid()
            db, da = wp.grad(wp.atan2)(b[tid], a[tid])
            grad_a[tid] = da
            grad_b[tid] = db

    Note:
        When used in a regular Warp function or kernel, ``grad()`` calls
        are forward-only and do NOT participate in Warp's automatic differentiation.
        If you use ``grad()`` in a kernel with ``enable_backward=True``, the
        gradient call will be treated as a constant in the backward pass (no
        gradients will flow through it).

        However, ``grad()`` **can** be used inside custom gradient functions
        decorated with ``@warp.func_grad``, which participate in the backward pass.

    """
    if isinstance(func, Function):
        return GradWrapper(func)

    raise TypeError(f"grad() expects a Warp function, got {type(func)}")


def kernel(
    f: Callable | None = None,
    *,
    name: str | None = None,
    enable_backward: bool | None = None,
    launch_bounds: tuple[int, ...] | int | None = None,
    cuda_max_registers: int | None = None,
    enable_cuda_smem_spilling: bool | None = None,
    cluster_dim: int | None = None,
    module: Module | Literal["unique"] | str | None = None,
    module_options: dict[str, Any] | None = None,
    entry_point_abi: Literal["warp", "external_constant_params"] | None = None,
    grid_stride: bool | None = None,
):
    """
    Decorator to register a Warp kernel from a Python function.
    The function must be defined with type annotations for all arguments.
    The function must not return anything.

    Example::

        @wp.kernel
        def my_kernel(a: wp.array[float], b: wp.array[float]):
            tid = wp.tid()
            b[tid] = a[tid] + 1.0


        @wp.kernel(enable_backward=False)
        def my_kernel_no_backward(a: wp.array2d[float], x: float):
            # the backward pass will not be generated
            i, j = wp.tid()
            a[i, j] = x


        @wp.kernel(module="unique")
        def my_kernel_unique_module(a: wp.array[float], b: wp.array[float]):
            tid = wp.tid()
            b[tid] = a[tid] + 1.0


        @wp.kernel(launch_bounds=(256, 1))
        def my_kernel_with_launch_bounds(a: wp.array[float]):
            # CUDA __launch_bounds__ will be set to (256, 1)
            tid = wp.tid()
            a[tid] = a[tid] * 2.0


        @wp.kernel(cuda_max_registers=64)
        def my_kernel_with_cuda_max_registers(a: wp.array[float]):
            # CUDA __maxnreg__(64) will be set when supported
            tid = wp.tid()
            a[tid] = a[tid] * 2.0


        @wp.kernel(enable_cuda_smem_spilling=True, launch_bounds=256)
        def my_kernel_with_cuda_smem_spilling(a: wp.array[float]):
            # CUDA 13+ may use shared memory for register spills
            tid = wp.tid()
            a[tid] = a[tid] * 2.0


        @wp.kernel(module_options={"fast_math": True}, module="unique")
        def my_kernel_fast(a: wp.array[float], b: wp.array[float]):
            # fast_math is a module-level option, so module="unique" is required
            tid = wp.tid()
            b[tid] = a[tid] + 1.0

    Args:
        f: The function to be registered as a kernel.
        name: Sets the kernel key used for registration and native code
            generation. If ``None``, Warp derives the key from ``f``. A custom
            name must be a valid C++ identifier. When ``strip_hash=True``, Warp
            uses the key without a hash suffix as the base of the generated
            native entry-point names.
        enable_backward: If False, the backward pass will not be
            generated.
        launch_bounds: CUDA ``__launch_bounds__`` attribute for the
            kernel. Can be an int (``maxThreadsPerBlock``) or a tuple
            of 1-2 ints ``(maxThreadsPerBlock,
            minBlocksPerMultiprocessor)``. Only applies to CUDA
            kernels. Note: The ``block_dim`` parameter in
            :func:`warp.launch` must not exceed the
            ``maxThreadsPerBlock`` value specified here.
        cuda_max_registers: CUDA ``__maxnreg__`` attribute specifying the maximum
            number of registers allocated per thread. ``cuda_max_registers`` must
            be a positive int and cannot be combined with ``launch_bounds``. The
            ``cuda_max_registers`` option applies only to CUDA kernels and is ignored
            when Warp was built with CUDA Toolkit earlier than 12.4 or when
            ``wp.config.llvm_cuda`` is ``True``.
        enable_cuda_smem_spilling: If ``True``, allow the CUDA Toolkit used to
            build Warp, when version 13.0 or later, to use shared memory for
            register spills. Warp applies ``enable_cuda_smem_spilling`` independently
            to the forward and backward kernels and silently ignores the option when
            an entry point uses dynamic shared memory, on CPU, with older CUDA
            Toolkits, in unsupported device-debug compilation, or when
            ``wp.config.llvm_cuda`` is ``True``. Explicit ``launch_bounds`` are
            recommended to avoid over-allocating shared memory and reducing occupancy.
        cluster_dim: CUDA Thread Block Cluster size as a 1D CTA count.
            Warp emits CUDA ``__cluster_dims__(cluster_dim, 1, 1)`` because
            kernels use a 1D hardware launch grid. Must be a positive int <= 16
            (Hopper non-portable cap). Default ``1`` means no clustering. Only
            effective on devices with compute capability >= 9.0; silently
            ignored on older archs and on CPU. See
            :func:`warp.get_cuda_max_cluster_dim`.
        module: The :class:`warp.Module` or module name to register the kernel in.
            With ``"unique"``, Warp selects a module for the kernel and its dependencies.
            Equivalent declarations can share the same kernel object when their
            references and static expressions are already resolved. With ``None``,
            Warp infers the module from the Python function.
        module_options: A dict of module-level compilation options
            (e.g. ``fast_math``, ``mode``, ``max_unroll``,
            ``deterministic``, ``deterministic_max_records``) that are
            applied to the kernel's module. Requires
            ``module="unique"``; raises ``ValueError`` otherwise.
            For shared modules, use :func:`warp.set_module_options`
            instead. See :func:`warp.set_module_options` for the full
            list of supported options.
        entry_point_abi: Experimental entry-point ABI. ``"warp"`` (the
            default) is supported by CPU and CUDA and emits the regular
            :func:`warp.launch`-compatible kernel signature.
            ``"external_constant_params"`` is supported by CUDA only; it emits
            a no-argument external entry point and binds the kernel's single
            Warp struct argument to the constant-memory symbol ``params``. It
            cannot be launched with :func:`warp.launch` and requires
            ``enable_backward=False``. This API may change in future releases.
        grid_stride: Whether to emit a grid-stride loop. ``False`` opts
            into a lean launch (no grid-stride loop) with lower per-thread
            overhead and register pressure, but the block count cannot be
            capped: launching it with ``max_blocks > 0`` raises. ``None``
            defers to the ``"default_grid_stride"`` module option, then
            :data:`warp.config.default_grid_stride`.

    Returns:
        The registered kernel.
    """

    def wrapper(f, *args, **kwargs):
        kernel_options = {}

        if name is None:
            key = warp._src.codegen.make_full_qualified_name(f)
        else:
            if not isinstance(name, str):
                raise TypeError(f"name must be a str, got {type(name)}")
            if not warp._src.codegen.is_valid_cpp_identifier(name):
                raise ValueError("name must be a non-empty valid C++ identifier matching [A-Za-z_][A-Za-z0-9_]*")
            key = name

        if enable_backward is not None:
            kernel_options["enable_backward"] = enable_backward

        if launch_bounds is not None:
            kernel_options["launch_bounds"] = launch_bounds

        if entry_point_abi is not None:
            if entry_point_abi not in ("warp", "external_constant_params"):
                raise ValueError(
                    f"entry_point_abi must be 'warp' or 'external_constant_params', got {entry_point_abi!r}"
                )
            if entry_point_abi != "warp":
                kernel_options["entry_point_abi"] = entry_point_abi

        if entry_point_abi == "external_constant_params" and enable_backward is not False:
            raise ValueError("entry_point_abi='external_constant_params' requires enable_backward=False")

        if cuda_max_registers is not None:
            if launch_bounds is not None:
                raise ValueError("cuda_max_registers and launch_bounds cannot be specified together")
            kernel_options["cuda_max_registers"] = _normalize_cuda_max_registers(cuda_max_registers)

        if enable_cuda_smem_spilling is not None and _normalize_enable_cuda_smem_spilling(enable_cuda_smem_spilling):
            kernel_options["enable_cuda_smem_spilling"] = True

        if grid_stride is not None:
            kernel_options["grid_stride"] = bool(grid_stride)

        if cluster_dim is not None:
            kernel_options["cluster_dim"] = _normalize_cluster_dim(cluster_dim)

        # Resolve the module for this kernel
        if module is None:
            # Default: infer module from the function's Python module
            m = _get_module(f.__module__, f.__qualname__)
        elif module == "unique":
            # Create a new temporary module that will be renamed based on hash.
            m = Module(name or f.__name__, None)
            m.defer_reference_scan = True
        elif isinstance(module, str):
            # Look up module by name
            m = get_module(module)
        else:
            # Use the provided Module object directly
            m = module

        # Apply module_options to the unique module's options dict
        if module_options is not None:
            if not isinstance(module_options, dict):
                raise TypeError(
                    f"@wp.kernel for '{f.__name__}': module_options must be a dict, "
                    f"got {type(module_options).__name__}."
                )
            if module != "unique":
                raise ValueError(
                    f"@wp.kernel for '{f.__name__}': module_options requires module=\"unique\". "
                    "Use wp.set_module_options() to set module-level options for a shared module."
                )
            if module_options:
                unknown = sorted(set(module_options) - set(m.options))
                if unknown:
                    raise ValueError(
                        f"@wp.kernel for '{f.__name__}': unknown module_options: "
                        f"{', '.join(repr(k) for k in unknown)}. "
                        f"Valid options are: {', '.join(repr(k) for k in sorted(m.options))}."
                    )
                m.options.update(module_options)

        # Create the kernel object and register it with the module
        k = Kernel(
            func=f,
            key=key,
            module=m,
            options=kernel_options,
        )

        if module == "unique":
            module_hash = m._get_unique_declaration_hash(k)
            m.defer_reference_scan = False
            if module_hash is None:
                with _late_module_lock:
                    m.name = f"{_LATE_MODULE_PREFIX}{k.key}:{next(_late_module_ids):x}"
                    _late_modules[m.name] = m
                return functools.update_wrapper(k, f)

            if m._late_unique_key is None:
                m.name = f"{k.key}_{module_hash.hex()[:8]}"
                existing_module = user_modules.get(m.name)
                if existing_module is None:
                    m._find_references(k.adj)
                    existing_module = user_modules.setdefault(m.name, m)
            else:
                # Scoped declarations share while live. Their globals may belong
                # to a dynamically loaded Python module that has since gone away.
                m.name = f"{_LATE_MODULE_PREFIX}{k.key}:scope:{module_hash.hex()}"
                existing_module = _lookup_registered_module(m.name)
                if existing_module is None:
                    m._find_references(k.adj)
                    with _late_module_lock:
                        existing_module = _late_modules.setdefault(m.name, m)
            if existing_module is not m:
                log_debug(f"[wp.kernel] Reusing existing unique module: {k.module.name}")

                # This temporary module is discarded below. It may already have
                # registered dependency edges during registration/hash resolution,
                # so unlink it before returning the canonical kernel.
                k.module._detach_references()

                # The kernel must already exist in the module (same hash means same content)
                existing_kernel_same_key = existing_module.kernels.get(k.key)
                if existing_kernel_same_key is None:
                    raise RuntimeError(
                        f"Internal error: Found existing unique module '{k.module.name}' "
                        f"but kernel '{k.key}' does not exist in it. This indicates a "
                        f"problem with module or kernel registration."
                    )

                # Generic overloads and compiled variants belong to the registered kernel.
                if warp.config.log_level <= warp.LOG_DEBUG:
                    # Show number of overloads if this is a generic kernel
                    overload_info = ""
                    if existing_kernel_same_key.is_generic:
                        num_overloads = len(existing_kernel_same_key.overloads)
                        overload_info = (
                            f" (generic kernel with {num_overloads} overload{'s' if num_overloads != 1 else ''})"
                        )
                    log_debug(f"[wp.kernel]   Reusing existing kernel object for {k.key}{overload_info}")
                k = existing_kernel_same_key
            else:
                log_debug(f"[wp.kernel] Created new unique module: {k.module.name}")

        k = functools.update_wrapper(k, f)
        return k

    if f is None:
        # Arguments were passed to the decorator.
        return wrapper

    return wrapper(f)


# decorator to register struct, @struct
def struct(
    c: type,
    *,
    module: Module | Literal["unique"] | str | None = None,
) -> warp._src.codegen.Struct:
    """Decorator to define a Warp struct for use in kernels and functions.

    Structs allow grouping related data fields that can be passed to
    :func:`@wp.kernel <warp.kernel>` and :func:`@wp.func <warp.func>` decorated functions.
    """

    def wrapper(c, *args, **kwargs):
        if module is None:
            m = _get_module(c.__module__, c.__qualname__)
        elif module == "unique":
            m = Module(c.__name__, None)
        elif isinstance(module, str):
            m = get_module(module)
        else:
            m = module
        s = warp._src.codegen.Struct(key=warp._src.codegen.make_full_qualified_name(c), cls=c, module=m)
        s = functools.update_wrapper(s, c)
        return s

    if c is None:
        # Arguments were passed to the decorator.
        return wrapper

    return wrapper(c)


def overload(kernel: Kernel | Callable, arg_types: dict[str, Any] | list[Any] | None = None) -> Kernel:
    """Overload a generic kernel with the given argument types.

    Can be called directly or used as a function decorator.

    Args:
        kernel: The generic kernel to be instantiated with concrete types.
        arg_types: A list of concrete argument types for the kernel or a
            dictionary specifying generic argument names as keys and concrete
            types as variables.
    """
    if isinstance(kernel, Kernel):
        # handle cases where user calls us directly, e.g. wp.overload(kernel, [args...])

        if not kernel.is_generic:
            raise RuntimeError(f"Only generic kernels can be overloaded.  Kernel {kernel.key} is not generic")

        if isinstance(arg_types, list):
            arg_list = arg_types
        elif isinstance(arg_types, dict):
            # substitute named args
            arg_list = [a.type for a in kernel.adj.args]
            for arg_name, arg_type in arg_types.items():
                idx = kernel.arg_indices.get(arg_name)
                if idx is None:
                    raise RuntimeError(f"Invalid argument name '{arg_name}' in overload of kernel {kernel.key}")
                arg_list[idx] = arg_type
        elif arg_types is None:
            arg_list = []
        else:
            raise TypeError("Kernel overload types must be given in a list or dict")

        # return new kernel overload
        return kernel.add_overload(arg_list)

    elif isinstance(kernel, types.FunctionType):
        # handle cases where user calls us as a function decorator (@wp.overload)

        # ensure this function name corresponds to a kernel
        fn = kernel
        module = get_module(fn.__module__)
        kernel = module._find_kernel(fn)
        if kernel is None:
            raise RuntimeError(f"Failed to find a kernel named '{fn.__name__}' in module {fn.__module__}")

        if not kernel.is_generic:
            raise RuntimeError(f"Only generic kernels can be overloaded.  Kernel {kernel.key} is not generic")

        # ensure the function is defined without a body, only ellipsis (...), pass, or a string expression
        # TODO: show we allow defining a new body for kernel overloads?
        source = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(source)
        if not tree.body or not isinstance(tree.body[0], ast.FunctionDef):
            node_type = type(tree.body[0]).__name__ if tree.body else "no statements"
            raise WarpCodegenError(
                f"Kernel overload '{fn.__name__}' must begin with a function definition, got {node_type}"
            )
        func_body = tree.body[0].body
        for node in func_body:
            if isinstance(node, ast.Pass):
                continue
            elif isinstance(node, ast.Expr):
                # Python 3.8+ uses ast.Constant for strings and Ellipsis
                # Python 3.14+ removed ast.Str and ast.Ellipsis (deprecated since 3.8)
                if isinstance(node.value, ast.Constant) and (
                    isinstance(node.value.value, str) or node.value.value is ...
                ):
                    continue
            raise RuntimeError(
                "Illegal statement in kernel overload definition.  Only pass, ellipsis (...), comments, or docstrings are allowed"
            )

        # ensure all arguments are annotated
        argspec = warp._src.codegen.get_full_arg_spec(fn)
        if len(argspec.annotations) < len(argspec.args):
            raise RuntimeError(f"Incomplete argument annotations on kernel overload {fn.__name__}")

        # get type annotation list
        arg_list = []
        for arg_name, arg_type in argspec.annotations.items():
            if arg_name == "return":
                if arg_type is not None and arg_type is not types.NoneType:
                    raise TypeError(
                        "Return annotations are not allowed on @wp.overload stubs; "
                        "omit the return annotation or use `-> None`."
                    )
            else:
                arg_list.append(arg_type)

        # add new overload, but we must return the original kernel from @wp.overload decorator!
        kernel.add_overload(arg_list)
        return kernel

    else:
        raise RuntimeError("wp.overload() called with invalid argument!")


# native functions that are part of the Warp API
builtin_functions: dict[str, Function] = {}


class ApiFunctionRegistration(NamedTuple):
    """Describe where a Python-implemented Warp function is documented.

    Signatures and implementation remain owned by ``function``. A ``None``
    capability makes no support claim.
    """

    public_name: str
    function: Function
    module: str | None
    """Public module exporting the function, or ``None`` for a built-in."""
    python_callable: bool | None = None
    differentiable: bool | None = None


# Documentation records of Python-implemented Warp functions, keyed by public name.
# Compiler lookup continues to use builtin_functions exclusively.
api_functions: dict[str, ApiFunctionRegistration] = {}


def get_generic_vtypes():
    # get a list of existing generic vector types (includes matrices and stuff)
    # so we can match arguments against them:
    generic_vtypes = tuple(x for x in warp._src.types.vector_types if hasattr(x, "_wp_generic_type_str_"))

    # deduplicate identical types:
    typedict = {(t._wp_generic_type_str_, str(t._wp_type_params_)): t for t in generic_vtypes}
    return tuple(typedict[k] for k in sorted(typedict.keys()))


generic_vtypes = get_generic_vtypes()


def get_generic_vtypes_by_params(vtypes):
    # Index the types by what `get_builtin_type()` matches on, keeping the first match in order, so
    # resolving a result type does not scan every type on each cold built-in call.
    index = {}
    for t in vtypes:
        index.setdefault((t._wp_generic_type_hint_, tuple(t._wp_type_params_)), t)
    return index


generic_vtypes_by_params = get_generic_vtypes_by_params(generic_vtypes)


scalar_types = {}
scalar_types.update({x: x for x in warp._src.types.scalar_types})
scalar_types.update({x: x._wp_scalar_type_ for x in warp._src.types.vector_types})


def add_builtin(
    key: str,
    input_types: dict[str, type | TypeVar] | None = None,
    constraint: Callable[[Mapping[str, type]], bool] | None = None,
    value_type: type | None = None,
    value_func: Callable | None = None,
    export_func: Callable | None = None,
    dispatch_func: Callable | None = None,
    lto_dispatch_func: Callable | None = None,
    doc: str = "",
    namespace: str = "wp::",
    variadic: bool = False,
    initializer_list_func=None,
    export: bool = True,
    group: str = "Other",
    hidden: bool = False,
    skip_replay: bool = False,
    is_differentiable: bool = True,
    native_func: str | None = None,
    defaults: dict[str, Any] | None = None,
    require_original_output_arg: bool = False,
    adjoint_uses_template_args: bool = False,
):
    """Register a new built-in function.

    This is an internal helper. External packages that rely on it must import
    it from the private :mod:`warp._src.context` module.

    Args:
        key: Function name. Multiple overloaded functions can be registered
            under the same name as long as their signature differ.
        input_types: Signature of the user-facing function.
            Variadic arguments are supported by prefixing the parameter names
            with asterisks as in `*args` and `**kwargs`. Generic arguments are
            supported with types such as `Any`, `Float`, `Scalar`, etc.
        constraint: For functions that define generic arguments and
            are to be exported, this callback is used to specify whether some
            combination of inferred arguments are valid or not.
        value_type: Type returned by the function.
        value_func: Callback used to specify the return type when
            `value_type` isn't enough.
        export_func: Callback used during the context stage to specify
            the signature of the underlying C++ function, not accounting for
            the template parameters.
            If not provided, `input_types` is used.
        dispatch_func: Callback used during the codegen stage to specify
            the runtime and template arguments to be passed to the underlying C++
            function. In other words, this allows defining a mapping between
            the signatures of the user-facing and the C++ functions, and even to
            dynamically create new arguments on the fly.
            The arguments returned must be of type `codegen.Var`.
            If not provided, all arguments passed by the users when calling
            the built-in are passed as-is as runtime arguments to the C++ function.
        lto_dispatch_func: Same as dispatch_func, but takes an 'option' dict
            as extra argument (indicating tile_size and target architecture) and returns
            an LTO-IR buffer as extra return value
        doc: Used to generate the Python's docstring and the HTML documentation.
        namespace: Namespace for the underlying C++ function.
        variadic: Whether the function declares variadic arguments.
        initializer_list_func: Callback to determine whether to use the
            initializer list syntax when passing the arguments to the underlying
            C++ function.
        export: Whether the function is to be exposed to the Python
            interpreter so that it becomes available from within the `warp`
            module.
        group: Classification used for the documentation.
        hidden: Whether to add that function into the documentation.
        skip_replay: Whether operation will be performed during
            the forward replay in the backward pass.
        is_differentiable: Whether a corresponding adjoint exists for this function in Warp.
        native_func: Name of the underlying C++ function.
        defaults: Default values for the parameters defined in `input_types`.
        require_original_output_arg: Used during the codegen stage to
            specify whether an adjoint parameter corresponding to the return
            value should be included in the signature of the backward function.
        adjoint_uses_template_args: Pass the dispatch template arguments to the native adjoint.
    """
    if input_types is None:
        input_types = {}

    # wrap simple single-type functions with a value_func()
    if value_func is None:

        def value_func(arg_types, arg_values):
            return value_type

    if initializer_list_func is None:

        def initializer_list_func(args, return_type):
            return False

    if defaults is None:
        defaults = {}

    # Add specialized versions of this builtin if it's generic by matching arguments against
    # hard coded types. We do this so you can use hard coded warp types outside kernels:
    if export_func is not None:
        func_arg_types = export_func(input_types)
    else:
        func_arg_types = input_types

    generic = False
    for x in func_arg_types.values():
        if warp._src.types.type_is_generic(x):
            generic = True
            break

    if generic and export:
        # collect the parent type names of all the generic arguments:
        genericset = set()
        for t in func_arg_types.values():
            if warp._src.types.type_is_composite(t):
                genericset.add(t._wp_generic_type_hint_)
            elif warp._src.types.type_is_generic_scalar(t):
                genericset.add(t)

        # for each of those type names, get a list of all hard coded types derived
        # from them:
        gtypes = []
        for t in genericset:
            if t is warp._src.types.Float:
                value = warp._src.types.float_types
            elif t == warp._src.types.Scalar:
                value = warp._src.types.scalar_types
            elif t == warp._src.types.Int:
                value = warp._src.types.int_types
            else:
                value = tuple(x for x in generic_vtypes if x._wp_generic_type_hint_ == t)

            gtypes.append((t, value))

        # find the scalar data types supported by all the arguments by intersecting
        # sets:
        scalartypes = tuple({scalar_types[x] for x in v} for _, v in gtypes)
        if scalartypes:
            scalartypes = set.intersection(*scalartypes)
        scalartypes = sorted(scalartypes, key=str)

        # generate function calls for each of these scalar types:
        for stype in scalartypes:
            # find concrete types for this scalar type (eg if the scalar type is float32
            # this dict will look something like this:
            # {"vec":[wp.vec2,wp.vec3,wp.vec4], "mat":[wp.mat22,wp.mat33,wp.mat44]})
            consistenttypes = {k: tuple(x for x in v if scalar_types[x] == stype) for k, v in gtypes}

            # gotta try generating function calls for all combinations of these argument types
            # now.
            typelists = []
            for param in input_types.values():
                if warp._src.types.type_is_generic_scalar(param):
                    l = (stype,)
                elif warp._src.types.type_is_composite(param):
                    l = tuple(
                        x
                        for x in consistenttypes[param._wp_generic_type_hint_]
                        if warp._src.types.types_equal_generic(param, x)
                    )
                else:
                    l = (param,)

                typelists.append(l)

            for arg_types in itertools.product(*typelists):
                concrete_arg_types = dict(zip(input_types.keys(), arg_types, strict=True))

                # Some of these argument lists won't work, eg if the function is mul(), we won't be
                # able to do a matrix vector multiplication for a mat22 and a vec3. The `constraint`
                # function determines which combinations are valid:
                if constraint:
                    if constraint(concrete_arg_types) is False:
                        continue

                return_type = value_func(concrete_arg_types, None)

                try:
                    if isinstance(return_type, Sequence):
                        return_type = tuple(get_builtin_type(x) for x in return_type)
                    else:
                        return_type = get_builtin_type(return_type)
                except RuntimeError:
                    continue

                # finally we can generate a function call for these concrete types:
                add_builtin(
                    key,
                    input_types=concrete_arg_types,
                    value_type=return_type,
                    value_func=value_func if return_type is Any else None,
                    export_func=export_func,
                    dispatch_func=dispatch_func,
                    lto_dispatch_func=lto_dispatch_func,
                    doc=doc,
                    namespace=namespace,
                    variadic=variadic,
                    initializer_list_func=initializer_list_func,
                    export=export,
                    group=group,
                    hidden=True,
                    skip_replay=skip_replay,
                    is_differentiable=is_differentiable,
                    native_func=native_func,
                    adjoint_uses_template_args=adjoint_uses_template_args,
                    defaults=defaults,
                    require_original_output_arg=require_original_output_arg,
                )

    func = Function(
        func=None,
        key=key,
        namespace=namespace,
        input_types=input_types,
        value_type=value_type,
        value_func=value_func,
        export_func=export_func,
        dispatch_func=dispatch_func,
        lto_dispatch_func=lto_dispatch_func,
        variadic=variadic,
        initializer_list_func=initializer_list_func,
        export=export,
        doc=doc,
        group=group,
        hidden=hidden,
        skip_replay=skip_replay,
        is_differentiable=is_differentiable,
        generic=generic,
        native_func=native_func,
        adjoint_uses_template_args=adjoint_uses_template_args,
        defaults=defaults,
        require_original_output_arg=require_original_output_arg,
    )

    if key in builtin_functions:
        builtin_functions[key].add_overload(func)
    else:
        builtin_functions[key] = func

        # export means the function will be added to the `warp` module namespace
        # so that users can call it directly from the Python interpreter
        if export:
            if hasattr(warp, key):
                # check that we haven't already created something at this location
                # if it's just an overload stub for auto-complete then overwrite it
                if getattr(warp, key).__name__ != "_overload_dummy":
                    raise RuntimeError(
                        f"Trying to register builtin function '{key}' that would overwrite existing object."
                    )

            setattr(warp, key, func)


def register_api_function(
    function: Function,
    group: str | None = None,
    hidden: bool = False,
    *,
    module: str | None = None,
    python_callable: bool | None = None,
    differentiable: bool | None = None,
):
    """Register a Warp function as part of the Warp API so that it appears in the documentation.

    By default, the function is registered as a built-in: the Built-Ins page lists it
    under ``group``, and kernels can also call it by its bare name. An existing
    built-in with the same key is replaced.

    If ``module`` is given, the function is documented on that module's API reference
    page instead, and kernels call it through the module like any other imported Warp
    function. The caller must export the function from ``module`` under its key.

    Args:
        function: Warp function to register.
        group: Built-Ins section listing the function, ``"Other"`` if omitted.
            Only applies to built-ins.
        hidden: Whether to omit the function from the documentation. Only applies
            to built-ins.
        module: Public module exporting the function, such as ``"warp.geometry"``.
        python_callable: Whether every overload can be called at the Python scope.
            ``None`` makes no claim.
        differentiable: Whether every overload propagates gradients in reverse mode.
            ``None`` makes no claim. This does not change code generation.

    Raises:
        ValueError: If ``group`` or ``hidden`` is combined with ``module``, or if
            ``module`` is given for a function without a Python implementation.
        RuntimeError: If the function is already registered for ``module``.
    """
    if module is None:
        function.group = "Other" if group is None else group
        function.hidden = hidden
        builtin_functions[function.key] = function
        public_name = f"warp.{function.key}"
    else:
        if group is not None or hidden:
            raise ValueError("The `group` and `hidden` arguments only apply to built-ins, registered without `module`.")
        if function.func is None:
            raise ValueError(f"The function '{function.key}' has no Python implementation to document.")
        public_name = f"{module}.{function.key}"
        if public_name in api_functions:
            raise RuntimeError(f"An API function named '{public_name}' is already registered.")

    api_functions[public_name] = ApiFunctionRegistration(public_name, function, module, python_callable, differentiable)


user_modules: dict[str, Module] = {}
_LATE_MODULE_PREFIX = "<warp-late>:"
_late_modules: weakref.WeakValueDictionary[str, Module] = weakref.WeakValueDictionary()
_late_module_ids = itertools.count()
_late_module_lock = threading.RLock()
_cpu_exec_ids = itertools.count()
# Counts the calls to Module.mark_modified() on any module, so that a hash can tell whether it is already stale.
_modification_count = 0


def _lookup_registered_module(name: str) -> Module | None:
    module = user_modules.get(name)
    if module is None:
        with _late_module_lock:
            module = _late_modules.get(name)
    return module


def _registered_modules() -> dict[str, Module]:
    """Take strong references so modules stay live throughout a traversal."""
    modules = user_modules.copy()
    with _late_module_lock:
        modules.update(_late_modules.items())
    return modules


def get_module(name: str) -> Module:
    """Return or create the Warp module associated with a given name.

    Each Warp module tracks kernels, functions, and structs defined within it.
    If an ordinary named module does not exist, a new one is created.
    Generated unique module names can be looked up while their modules are live.

    Args:
        name: Name of the module to retrieve or create.

    Returns:
        The :class:`Module` object associated with the given name.

    See Also:
        :func:`load_module`, :func:`force_load`
    """
    if name is not None and name.startswith(_LATE_MODULE_PREFIX):
        module = _lookup_registered_module(name)
        if module is None:
            raise RuntimeError(f"Unique Warp module '{name}' is no longer available.")
        return module
    return _get_module(name)


def _get_module(name: str, qualname: str | None = None) -> Module:
    """Return or create the Warp module a construct should be registered into.

    ``name`` is the construct's source Python module (``__module__``); top-down
    declarations (see ``warp._src.module_registry``) may redirect it to a different
    Warp module. ``qualname`` is the construct's ``__qualname__``, used to honor
    handpicked ``register_module_constructs`` declarations.
    """
    # some modules might be manually imported using `importlib` without being
    # registered into `sys.modules`
    parent = sys.modules.get(name, None)
    parent_loader = None if parent is None else parent.__loader__

    # Resolve the target Warp module name from top-down declarations (see
    # `warp._src.module_registry`), defaulting to the source module name.
    name = warp._src.module_registry.resolve_module_name(name, qualname)
    # Functions defined in an execution namespace without __name__ have no source module name.
    if name is not None and name.startswith(_LATE_MODULE_PREFIX):
        raise ValueError(f"'{name}' is reserved for generated Warp modules.")

    old_module = user_modules.get(name)
    if old_module is not None:
        # Check if the Warp module was created using a different loader object; if so,
        # we assume the file has changed and we recreate the module to clear out old
        # kernels / functions. This only applies to construct registration (the
        # decorator path passes ``qualname``)—a bare ``get_module()`` lookup
        # (``qualname is None``) must never clear state. In particular, looking up a
        # source-populated Warp module by its public name (e.g. ``"warp.optim.linear"``)
        # resolves here carrying the public wrapper's loader, which differs from the
        # source module's loader; without this guard that lookup would wipe the module.
        if qualname is not None and old_module.loader is not parent_loader:
            # Unload the old module and recursively unload all of its dependents.
            # This ensures that dependent modules will be re-hashed and reloaded on next launch.
            # The visited set tracks modules already visited to avoid circular references.
            def unload_recursive(module, visited):
                module.unload()
                visited.add(module)
                # A copy: another thread's first launch can add a dependent meanwhile.
                for d in tuple(module.dependents):
                    if d not in visited:
                        unload_recursive(d, visited)

            unload_recursive(old_module, visited=set())

            # clear out old kernels, funcs, struct definitions
            old_module.kernels = {}
            old_module.functions = {}
            old_module.structs = {}
            old_module.loader = parent_loader

        return old_module

    return user_modules.setdefault(name, Module(name, parent_loader))


def _resolve_cpu_compiler_flags(module_flags, config_flags):
    """Return the effective CPU compiler flags string (never None).

    Resolves ``None`` at the module level to the config value, and ``None``
    at the config level to ``"-march=native"`` with LLVM defaults.

    When ``warp-clang`` itself was built with AddressSanitizer, ``-fsanitize=address``
    is appended automatically so JIT-compiled CPU kernels are instrumented to match the
    host: the kernel's ``__asan_*`` callbacks and the host share one in-process runtime
    and shadow memory. The flag also feeds the module hash, so instrumented and
    non-instrumented objects never collide in the kernel cache.
    """
    flags = module_flags if module_flags is not None else config_flags
    flags = flags if flags is not None else "-march=native"

    # runtime is None until wp.init(). Module hashing can happen during import
    # for module="unique" kernels, so option resolution must not force initialization.
    host_sanitizer = getattr(runtime, "clang_sanitizer", "")

    # Asking for ASan instrumentation without an ASan-built warp-clang would produce
    # kernels whose __asan_* references cannot resolve at load time. Fail loudly instead.
    # Warp supports one active sanitizer at a time, so ASan is recognized only as the
    # standalone token emitted by this path and by build_lib.py --sanitize=address.
    has_address_sanitizer = "-fsanitize=address" in flags.split()

    # Defer while the sanitizer status is unknown. wp.init() invalidates pre-init
    # hashes/options so this check runs again once runtime.clang_sanitizer is known.
    if has_address_sanitizer and host_sanitizer != "address" and runtime is not None:
        raise RuntimeError(
            "JIT AddressSanitizer support requires a warp-clang library built with "
            "AddressSanitizer. Rebuild Warp with `build_lib.py --sanitize=address`, or "
            "remove `-fsanitize=address` from the CPU compiler flags."
        )

    if host_sanitizer == "address" and not has_address_sanitizer:
        flags = f"{flags} -fsanitize=address".strip()

    return flags


def _normalize_extra_preamble(preamble: str) -> str:
    if preamble and not preamble.endswith("\n"):
        return preamble + "\n"
    return preamble


class ModuleBuildOptions:
    """Extra build options for a Warp module.

    Experimental: this API may change in future releases.

    Example::

        build_options = wp.ModuleBuildOptions(
            extra_cuda_include_dirs=["/path/to/include"]
        )
        wp.set_module_options({"extra_build_options": build_options})

    Changes to an instance take effect when it is passed to
    :func:`warp.set_module_options`. After modifying an instance, call
    :func:`warp.set_module_options` again so Warp invalidates the module's
    cached compilation state. Use :meth:`merged` to combine options from
    multiple addons without modifying either input.

    Args:
        extra_cuda_include_dirs: Extra include directories used only when
            compiling CUDA modules. Each entry must be an absolute path to an
            existing directory.
        extra_cpu_include_dirs: Extra include directories used only when
            compiling CPU modules. Each entry must be an absolute path to an
            existing directory.
        extra_cuda_preamble: Extra CUDA source inserted after Warp's headers and
            before codegen-only cast macros and the generated code, so it may
            use Warp's public macros and ordinary C++ casts.
        extra_cpu_preamble: Extra CPU source inserted after Warp's headers and
            before codegen-only cast macros and the generated code, so it may
            use Warp's public macros and ordinary C++ casts.
        extra_build_dependencies: Files whose contents are hashed into the
            module hash. Each entry must be an absolute path to an existing
            file. Contents are re-read when the module hash is recomputed
            (after :func:`warp.set_module_options` or in a new process), not
            on every launch.
    """

    def __init__(
        self,
        *,
        extra_cuda_include_dirs: Sequence[str | os.PathLike[str]] | None = None,
        extra_cpu_include_dirs: Sequence[str | os.PathLike[str]] | None = None,
        extra_cuda_preamble: str = "",
        extra_cpu_preamble: str = "",
        extra_build_dependencies: Sequence[str | os.PathLike[str]] | None = None,
    ):
        if not isinstance(extra_cuda_preamble, str):
            raise TypeError(f"extra_cuda_preamble must be a str, got {type(extra_cuda_preamble).__name__}")
        if not isinstance(extra_cpu_preamble, str):
            raise TypeError(f"extra_cpu_preamble must be a str, got {type(extra_cpu_preamble).__name__}")
        self.extra_cuda_include_dirs = list(extra_cuda_include_dirs) if extra_cuda_include_dirs is not None else []
        self.extra_cpu_include_dirs = list(extra_cpu_include_dirs) if extra_cpu_include_dirs is not None else []
        self.extra_cuda_preamble = extra_cuda_preamble
        self.extra_cpu_preamble = extra_cpu_preamble
        self.extra_build_dependencies = list(extra_build_dependencies) if extra_build_dependencies is not None else []

    def merged(self, *others: ModuleBuildOptions) -> ModuleBuildOptions:
        """Return build options formed by appending one or more option sets.

        Include directories and dependencies retain their first occurrence.
        Preambles are concatenated in argument order with a newline between
        non-empty values.

        Args:
            *others: Additional build options to append.

        Returns:
            A new options instance. The inputs are not modified.
        """

        def append_unique(target, additions):
            existing = {os.fspath(value) for value in target}
            for value in additions:
                key = os.fspath(value)
                if key not in existing:
                    target.append(value)
                    existing.add(key)

        def append_preamble(first, second):
            if not first:
                return second
            if not second:
                return first
            return _normalize_extra_preamble(first) + second

        cuda_include_dirs = list(self.extra_cuda_include_dirs)
        cpu_include_dirs = list(self.extra_cpu_include_dirs)
        cuda_preamble = self.extra_cuda_preamble
        cpu_preamble = self.extra_cpu_preamble
        dependencies = list(self.extra_build_dependencies)

        for other in others:
            if not isinstance(other, ModuleBuildOptions):
                raise TypeError(f"others must contain ModuleBuildOptions instances, got {type(other).__name__}")
            append_unique(cuda_include_dirs, other.extra_cuda_include_dirs)
            append_unique(cpu_include_dirs, other.extra_cpu_include_dirs)
            cuda_preamble = append_preamble(cuda_preamble, other.extra_cuda_preamble)
            cpu_preamble = append_preamble(cpu_preamble, other.extra_cpu_preamble)
            append_unique(dependencies, other.extra_build_dependencies)

        return ModuleBuildOptions(
            extra_cuda_include_dirs=cuda_include_dirs,
            extra_cpu_include_dirs=cpu_include_dirs,
            extra_cuda_preamble=cuda_preamble,
            extra_cpu_preamble=cpu_preamble,
            extra_build_dependencies=dependencies,
        )


def _resolve_build_dependencies(dependencies: Sequence[str | os.PathLike[str]]) -> tuple[tuple[str, str], ...]:
    """Return normalized dependency paths and their content hashes."""
    resolved = []
    invalid = []
    for entry in dependencies:
        path = os.fspath(entry)
        if not os.path.isabs(path):
            invalid.append(f"{path!r} (not absolute)")
            continue
        path = os.path.realpath(path)
        if not os.path.isfile(path):
            invalid.append(f"{path!r} (not a file)")
            continue
        with open(path, "rb") as dependency_file:
            digest = hashlib.sha256(dependency_file.read()).hexdigest()
        resolved.append((path, digest))
    if invalid:
        raise ValueError("extra_build_dependencies entries must be absolute existing files: " + ", ".join(invalid))
    return tuple(resolved)


def _uses_march_native(flags: str) -> bool:
    """Check whether ``-march=native`` appears as a distinct flag."""
    return "-march=native" in flags.split()


# Cached CPU feature set — computed once from LLVM after the native library is loaded.
_cpu_feature_set_cache: frozenset[str] | None = None


def _get_cpu_feature_set() -> frozenset[str]:
    """Return the set of enabled ISA features on the host CPU.

    The result is cached once the native library call completes (even if no
    features are detected).  Returns an uncached empty frozenset when the
    LLVM native library is unavailable, allowing a successful retry after
    initialization.
    """
    global _cpu_feature_set_cache
    if _cpu_feature_set_cache is not None:
        return _cpu_feature_set_cache

    if runtime is None or runtime.llvm is None:
        return frozenset()

    features_ptr = runtime.llvm.wp_get_host_cpu_features()
    features_str = features_ptr.decode("utf-8") if features_ptr else ""
    if features_str:
        _cpu_feature_set_cache = frozenset(features_str.split(","))
    else:
        _cpu_feature_set_cache = frozenset()
    return _cpu_feature_set_cache


# Cached CPU toolchain version — computed once after the native library is loaded.
_cpu_toolchain_version_cache: str | None = None


def _get_cpu_toolchain_version() -> str:
    """Return the LLVM version used by the CPU compiler, or an empty string if unavailable.

    The version is cached only after the LLVM native library is available,
    allowing a successful retry after initialization.
    """
    global _cpu_toolchain_version_cache
    if _cpu_toolchain_version_cache is not None:
        return _cpu_toolchain_version_cache

    if runtime is None or runtime.llvm is None:
        return ""

    _cpu_toolchain_version_cache = runtime.get_llvm_version()
    return _cpu_toolchain_version_cache


# Cached CPU target triple, computed once after the native library is loaded.
_cpu_target_triple_cache: str | None = None


def _get_cpu_target_triple() -> str:
    """Return the LLVM target triple used for CPU code generation, or an empty string if unavailable.

    The triple is cached only after the LLVM native library is available,
    allowing a successful retry after initialization.
    """
    global _cpu_target_triple_cache
    if _cpu_target_triple_cache is not None:
        return _cpu_target_triple_cache

    if runtime is None or runtime.llvm is None:
        return ""

    _cpu_target_triple_cache = runtime.llvm.wp_get_cpu_target_triple().decode("utf-8")
    return _cpu_target_triple_cache


def _get_cpu_target_hash(resolved_flags: str) -> str:
    """Return a short hash identifying the CPU compilation target.

    Args:
        resolved_flags: Resolved CPU compiler flags for the module.

    Returns:
        An eight-character hash of the LLVM version, the target triple, and,
        for ``-march=native``, host ISA features. Returns an empty string when
        the LLVM native library is unavailable.
    """
    llvm_version = _get_cpu_toolchain_version()
    if not llvm_version:
        return ""

    # The cache directory is per Warp version, so rebuilds of one version share it.
    # Advance the tag when a warp-clang change makes objects from earlier builds
    # unsafe to load, so that they are compiled again.
    tag = "warp-cpu-target-v2"

    # The triple keeps objects for different architectures and operating systems
    # apart in a shared cache. Without -march=native, nothing else here depends on the host.
    identity = [tag, f"llvm:{llvm_version}", f"triple:{_get_cpu_target_triple()}"]
    if _uses_march_native(resolved_flags):
        features = ",".join(sorted(_get_cpu_feature_set()))
        identity.append(f"isa:{features}")

    return hashlib.sha256("\n".join(identity).encode()).hexdigest()[:8]


def _get_host_cpu_name() -> str:
    """Return the host CPU model name as detected by LLVM."""
    if runtime is None or runtime.llvm is None:
        return "unknown"
    name_ptr = runtime.llvm.wp_get_host_cpu_name()
    return name_ptr.decode("utf-8") if name_ptr else "unknown"


def _verify_library_version(lib, library_name: str, version_symbol: str, expected: str) -> None:
    """Verify a loaded native library's version matches the expected Warp version.

    Looks up ``version_symbol`` on the loaded library ``lib``, sets its ctypes signature, calls
    it, and compares the result to ``expected``. This is a verifier, called for its
    raise-on-mismatch effect, not an accessor. Only call it when the library is loaded; library
    absence (e.g. ``self.llvm is None``) is the caller's concern.

    Args:
        lib: The loaded native library (a ctypes ``CDLL``).
        library_name: Short library name used in messages (e.g. ``"warp"`` or ``"warp-clang"``).
        version_symbol: Name of the exported no-argument function returning the version as bytes
            (e.g. ``"wp_version"`` or ``"wp_warp_clang_version"``).
        expected: The expected version (``warp.config.version``).

    Raises:
        RuntimeError: If the version cannot be read (missing symbol, NULL/empty return, or a
            failed call/decode) or if the decoded version does not match ``expected``.
    """
    version_fn = getattr(lib, version_symbol, None)
    if version_fn is None:
        raise RuntimeError(f"The {library_name} native library does not export the version symbol '{version_symbol}'.")
    version_fn.argtypes = []
    version_fn.restype = ctypes.c_char_p

    try:
        version_ptr = version_fn()
        loaded = version_ptr.decode("utf-8") if version_ptr else ""
    except Exception as e:
        raise RuntimeError(f"Failed to read the {library_name} native library version.") from e

    if not loaded:
        raise RuntimeError(f"The {library_name} native library returned an empty version string.")

    if loaded != expected:
        raise RuntimeError(
            f"Version mismatch detected in the {library_name} native library.\n"
            f"  Expected Warp version: {expected}\n"
            f"  Loaded {library_name} library version: {loaded}\n"
            f"  This may occur due to environment variables or multiple Warp installations.\n"
            f"  Rebuild or reinstall Warp so the native library matches the Python package."
        )


# ModuleHasher computes the module hash based on all the kernels, module options,
# and build configuration.  For each kernel, it computes a deep hash by recursively
# hashing all referenced functions, structs, and constants, even those defined in
# other modules.  The module hash is computed in the constructor and can be retrieved
# using get_hash().  In addition, the ModuleHasher takes care of filtering out
# duplicate kernels for codegen (see get_unique_kernels()).
class ModuleHasher:
    def __init__(self, kernels, options, *, check_bindings=False):
        self.check_bindings = check_bindings
        self.needs_private_declaration = False
        self.fallbacks = []
        # Hashing another block-size variant can change the shared Kernel.hash
        # (e.g. when deferred statics depend on tile lengths). Preserve this
        # variant's hashes so executables can resolve their own compiled symbols.
        # Weak keys avoid keeping otherwise-unused duplicate kernels alive.
        self.kernel_hashes = weakref.WeakKeyDictionary()

        # cache function hashes to avoid hashing multiple times
        self.function_hashes = {}  # (function: hash)

        # avoid recursive spiral of doom (e.g., function calling an overload of itself)
        self.functions_in_progress = set()

        # all unique kernels for codegen, filtered by hash
        self.unique_kernels = {}  # (hash: kernel)

        # start hashing the module
        ch = hashlib.sha256()

        # module grid-stride default; hash_kernel folds each kernel's effective value
        default_grid_stride = options.get("default_grid_stride", False)

        # hash all kernels: non-generic kernels are hashed directly,
        # generic kernels are hashed via their instantiated overloads
        for kernel in kernels:
            if kernel.is_generic:
                # Hashing covers only the overloads, never the generic kernel's own adjoint, so run
                # the dependency scan that its registration deferred here.
                kernel.adj.run_pending_reference_scans()
                for ovl in kernel.overloads.values():
                    old_hash = ovl.hash
                    ovl.hash = self.hash_kernel(ovl, default_grid_stride)
                    self.kernel_hashes[ovl] = ovl.hash
                    # Only log hash changes when old hash was not None (unexpected changes)
                    if warp.config.log_level <= warp.LOG_DEBUG and old_hash is not None and old_hash != ovl.hash:
                        old_str = old_hash.hex()[:8]
                        new_str = ovl.hash.hex()[:8] if ovl.hash else "None"
                        log_debug(f"[ModuleHasher] Generic kernel hash changed: {ovl.key} ({old_str} -> {new_str})")
            else:
                old_hash = kernel.hash
                kernel.hash = self.hash_kernel(kernel, default_grid_stride)
                self.kernel_hashes[kernel] = kernel.hash
                # Only log hash changes when old hash was not None (unexpected changes)
                if warp.config.log_level <= warp.LOG_DEBUG and old_hash is not None and old_hash != kernel.hash:
                    old_str = old_hash.hex()[:8]
                    new_str = kernel.hash.hex()[:8] if kernel.hash else "None"
                    log_debug(f"[ModuleHasher] Kernel hash changed: {kernel.key} ({old_str} -> {new_str})")

        # Canonicalize the unique codegen roots using the same full content digest
        # that defines module identity. ModuleBuilder consumes this ordered view.
        self.unique_kernels = dict(sorted(self.unique_kernels.items()))

        # include all unique kernels in the module hash
        for kernel_hash in self.unique_kernels:
            ch.update(kernel_hash)

        # configuration parameters
        for opt in sorted(options.keys()):
            s = f"{opt}:{options[opt]}"
            ch.update(bytes(s, "utf-8"))

        # Note: cuda_output defaults to None in the options dict and is not
        # resolved before hashing, so modules with different cuda_output
        # configs get the same hash. This is fine because cuda_output only
        # affects the output filename (.ptx vs .cubin), not the binary
        # content — different values produce different cache files.
        # Options that affect the binary content (like mode) must be
        # resolved in resolve_options() so the hash distinguishes them.

        # save the module hash
        self.hash = ch.digest()

    def hash_unique_declaration(self, kernel: Kernel) -> bytes:
        """Add the generic kernel declaration to an otherwise empty module hash."""
        if not kernel.is_generic:
            return self.hash
        ch = hashlib.sha256(self.hash)
        self._hash_kernel_identity(ch, kernel)
        return ch.digest()

    def hash_kernel(self, kernel: Kernel, default_grid_stride: bool) -> bytes:
        # NOTE: We only hash non-generic kernels, so we don't traverse kernel overloads here.

        ch = hashlib.sha256()
        self._hash_kernel_identity(ch, kernel)

        # Record the resolved grid_stride for launches to read. No separate salt: an explicit choice
        # rides on kernel.options, an inherited default on the "default_grid_stride" module option.
        kernel.grid_stride = warp._src.codegen.resolve_grid_stride(kernel.options, default_grid_stride)

        h = ch.digest()

        self.unique_kernels[h] = kernel

        return h

    def _hash_kernel_identity(self, ch, kernel: Kernel) -> None:
        # Hash a kernel's content identity. Shared by hash_kernel() and the unique-module salt so the
        # two can't drift. Options change generated code, so fold them by value, sorted for determinism.
        # Values are stringified, so option types need a deterministic str() (scalars, tuples of scalars,
        # bools, etc.); avoid options whose str() is id-based (e.g. "<object at 0x...>"), stable within a
        # process but not across runs.
        ch.update(bytes(kernel.key, "utf-8"))
        for opt in sorted(kernel.options):
            ch.update(bytes(f"{opt}:{kernel.options[opt]}", "utf-8"))
        ch.update(self.hash_adjoint(kernel.adj))
        ch.update(self._hash_kernel_return_annotation(kernel))

    @staticmethod
    def _hash_kernel_return_annotation(kernel: Kernel) -> bytes:
        # Kernels still cannot return values. Hash non-None return annotations
        # so an aliased invalid annotation cannot reuse a valid unique-module
        # kernel before build-time validation rejects it.
        if kernel.return_annotation is None:
            return b""

        try:
            annotation = warp._src.types.get_type_code(kernel.return_annotation)
        except TypeError:
            annotation = repr(kernel.return_annotation)

        return bytes(f"return:{annotation}", "utf-8")

    def hash_function(self, func: Function) -> bytes:
        # NOTE: This method hashes all possible overloads that a function call could resolve to.
        # The exact overload will be resolved at build time, when the argument types are known.

        h = self.function_hashes.get(func)
        if h is not None:
            return h

        self.functions_in_progress.add(func)

        ch = hashlib.sha256()

        ch.update(bytes(func.key, "utf-8"))

        # include all concrete and generic overloads
        overloads: dict[str, Function] = func.user_overloads | func.user_templates
        for sig in sorted(overloads.keys()):
            ovl = overloads[sig]

            # skip instantiations of generic functions
            if ovl.generic_parent is not None:
                continue

            # adjoint
            ch.update(self.hash_adjoint(ovl.adj))

            # custom bits
            if ovl.custom_grad_func:
                ch.update(self.hash_adjoint(ovl.custom_grad_func.adj))
            if ovl.custom_replay_func:
                ch.update(self.hash_adjoint(ovl.custom_replay_func.adj))
            if ovl.replay_snippet:
                ch.update(bytes(ovl.replay_snippet, "utf-8"))
            if ovl.native_snippet:
                ch.update(bytes(ovl.native_snippet, "utf-8"))
            if ovl.adj_native_snippet:
                ch.update(bytes(ovl.adj_native_snippet, "utf-8"))

            # the inline hint changes the generated C++/CUDA, so it belongs in the cache key
            if ovl.inline_hint:
                ch.update(bytes(ovl.inline_hint, "utf-8"))

            # A call that omits an argument compiles its default into the caller. The default
            # can be captured from a closure, so the source text does not determine it.
            for name, value in ovl.defaults.items():
                if value is not None:
                    default_bytes = self.get_default_bytes(value)
                    ch.update(bytes(name, "utf-8"))
                    # The length keeps the bytes of one default, which can be any string, from
                    # reading as the start of the next parameter.
                    ch.update(len(default_bytes).to_bytes(8, "little"))
                    ch.update(default_bytes)

        h = ch.digest()

        self.function_hashes[func] = h

        self.functions_in_progress.remove(func)

        return h

    @staticmethod
    def hash_builtin_function(func: Function) -> bytes:
        """Hash the identity of a built-in function that affects generated code.

        Built-in function targets do not add module dependency edges, but they
        still change generated code. Including their stable identity in the
        module hash prevents a cached module compiled for one built-in target
        from being reused after the target changes.

        Args:
            func: Built-in function to hash.

        Returns:
            Digest bytes representing the built-in function identity.
        """

        ch = hashlib.sha256()

        ch.update(bytes("builtin", "utf-8"))
        ch.update(bytes(func.key, "utf-8"))
        ch.update(bytes(func.native_func, "utf-8"))

        # Most Warp builtins rely on the versioned cache directory. Builtins
        # with LTO dispatch or a templated adjoint affect reverse-call codegen, so include
        # their overload dispatch metadata in the module hash.
        if any(
            overload.adjoint_uses_template_args or overload.lto_dispatch_func is not None for overload in func.overloads
        ):
            dispatch = tuple(
                (overload.native_func, overload.adjoint_uses_template_args, overload.is_differentiable)
                for overload in func.overloads
            )
            ch.update(repr(dispatch).encode("utf-8"))

        external_contracts = (
            overload._external_builtin_contract
            for overload in func.overloads
            if overload._external_builtin_contract is not None
        )
        for contract in sorted(external_contracts):
            ch.update(repr(contract).encode("utf-8"))

        return ch.digest()

    def hash_adjoint(self, adj: warp._src.codegen.Adjoint) -> bytes:
        # NOTE: We don't cache adjoint hashes, because adjoints are always unique.
        # Even instances of generic kernels and functions have unique adjoints with
        # different argument types.

        ch = hashlib.sha256()

        # source
        ch.update(bytes(adj.source, "utf-8"))

        # args
        for arg in adj.arg_types.keys():
            arg_type = adj.arg_types[arg]
            s = f"{arg}:{warp._src.types.get_type_code(arg_type)}"
            ch.update(bytes(s, "utf-8"))

            # hash struct types
            if isinstance(arg_type, warp._src.codegen.Struct):
                ch.update(arg_type.hash)
            elif warp._src.types.is_array(arg_type) and isinstance(arg_type.dtype, warp._src.codegen.Struct):
                ch.update(arg_type.dtype.hash)

        # NOTE: get_references() only captures closure variables that resolve to Warp
        # Function, Struct, or value types (scalars, vectors, matrices, etc.). Non-Warp Python objects (lists,
        # dicts, custom classes) captured by closures are not included in the hash.
        # Users should wrap such values with wp.static() to make them visible.
        # find referenced constants, types, and functions
        binding_check = warp._src.codegen._ReferenceBindings() if self.check_bindings else None
        constants, types, functions, bindings = adj.get_references(binding_check=binding_check)
        if binding_check is not None:
            self.needs_private_declaration |= binding_check.incomplete
            if binding_check.fallback_names:
                # A global defined after decoration shadows the builtin only in its
                # own namespace. Namespace identity is for in-process reuse only.
                self.fallbacks.append((adj.func.__globals__, binding_check.fallback_names))
                ch.update(f"globals:{id(adj.func.__globals__)}".encode())

        # hash referenced constants
        for name, value in constants.items():
            ch.update(bytes(name, "utf-8"))
            ch.update(self.get_constant_bytes(value))

        # hash wp.static() expressions (declaration-time + deferred codegen-time)
        for k, v in itertools.chain(adj.resolved_static_expressions.items(), adj.deferred_static_expressions):
            ch.update(bytes(k, "utf-8"))
            if isinstance(v, Function):
                if v.is_builtin():
                    ch.update(self.hash_builtin_function(v))
                elif v not in self.functions_in_progress:
                    ch.update(self.hash_function(v))
            else:
                ch.update(self.get_constant_bytes(v))

        # hash referenced types
        for t in types.keys():
            ch.update(bytes(warp._src.types.get_type_code(t), "utf-8"))

        # hash referenced functions
        for f in functions.keys():
            if f not in self.functions_in_progress:
                if f.is_builtin():
                    ch.update(self.hash_builtin_function(f))
                else:
                    ch.update(self.hash_function(f))

        # hash which function, wp.grad() handle, or type each closure or global name denotes
        for name, obj in bindings.items():
            ch.update(bytes(name, "utf-8"))
            ch.update(self.get_binding_bytes(obj))

        return ch.digest()

    def get_binding_bytes(self, obj) -> bytes:
        """Identify the function, ``wp.grad()`` handle, or type that a name denotes."""
        if isinstance(obj, GradWrapper):
            return b"grad:" + self.get_binding_bytes(obj.func)
        if isinstance(obj, Function):
            if obj.is_builtin():
                return self.hash_builtin_function(obj)
            if obj in self.functions_in_progress:
                # a recursive reference; the function's own hash covers its body
                return bytes(obj.key, "utf-8")
            return self.hash_function(obj)
        return bytes(warp._src.types.get_type_code(obj), "utf-8")

    def get_default_bytes(self, value) -> bytes:
        """Identify the default value of a function parameter."""
        if warp._src.codegen._is_code_binding(value):
            return self.get_binding_bytes(value)
        if warp._src.types.is_value(value) or warp._src.types.is_struct(value):
            return self.get_constant_bytes(value)
        if type(value) is str:
            # A call that omits the argument compiles the string in as a literal.
            return b"str:" + value.encode("unicode-escape")
        # Not a value that a call can compile in: a call that omits the argument fails during
        # code generation, and one that passes it never reads the default. Name the type only.
        # ``repr()`` would run user code that can raise, and can embed an address that changes
        # between processes.
        value_type = type(value)
        return f"{value_type.__module__}.{value_type.__qualname__}".encode()

    def get_constant_bytes(self, value) -> bytes:
        """Identify a captured constant by its Warp type and stored value."""
        if warp._src.types.is_struct(value):
            # The schema includes the struct's own identity and nested field types.
            return value._cls.hash + bytes(value._ctype)

        value_type = type(value)
        if isinstance(value, int):
            # Preserve bool's distinct type and hash IntEnum and IntFlag as integers.
            value_type = builtins.bool if value_type is builtins.bool else int
            storage = bytes(ctypes.c_int(value))
        elif isinstance(value, float):
            value_type = float
            storage = bytes(ctypes.c_float(value))
        elif isinstance(value, warp._src.types.scalar_and_bool_types):
            if value_type not in warp._src.types.simple_type_codes:
                # Closure scanning can see subclasses even in branches removed by wp.static().
                value_type = next(
                    base for base in value_type.__mro__[1:] if base in warp._src.types.scalar_and_bool_types
                )
            if value_type in (warp._src.types.float16, warp._src.types.bfloat16):
                storage = bytes(ctypes.c_float(value.value))
            else:
                storage = bytes(value._type_(value.value))
        elif hasattr(value, "_wp_scalar_type_"):
            # bfloat16 composite values do not export their storage as a buffer.
            storage = ctypes.string_at(ctypes.addressof(value), ctypes.sizeof(value))
        elif warp._src.types.is_native_type(value_type):
            storage = bytes(value)
        else:
            raise TypeError(f"Invalid constant type: {value_type}")

        return warp._src.types.get_type_code(value_type).encode("utf-8") + storage

    def get_hash(self) -> bytes:
        return self.hash

    def get_unique_kernels(self):
        return self.unique_kernels.values()


class ModuleBuilder:
    def __init__(self, module, options, hasher=None, *, target: str | None = None):
        # None means backend-neutral analysis, such as resolving deferred wp.static() expressions.
        self.target = target
        self.options = options
        self.module = module

        if hasher is None:
            hasher = ModuleHasher(module._get_live_kernels(), options)

        # A different block-size variant may have changed the shared
        # Kernel.hash since this hasher was cached. Emit this variant's symbols.
        for kernel_hash, kernel in hasher.unique_kernels.items():
            kernel.hash = kernel_hash

        self.kernels = hasher.get_unique_kernels()

        # Whether the LTO-backed builtins that functions call get their adjoint LTOs, see lto_enable_backward().
        # A builder without kernels only serves to infer types.
        self.function_adjoint_ltos = bool(self.kernels) and all(
            (options | kernel.options)["enable_backward"] for kernel in self.kernels
        )
        self._build()
        if any(adj.emits_adjoint() for adj in self.adjoints_without_adjoint_ltos):
            # The adjoint of a function whose builtins left out adjoint LTOs is emitted after all. Build
            # everything again instead of patching that function in place: its callers were built against
            # it, and a second build matches one that knew what reaches the function from the start.
            self.function_adjoint_ltos = True
            self._build()

    def _build(self):
        """Build the kernels and every function they reach, starting from an empty builder state."""
        self.functions: dict[Function, None] = {}  # functions built so far, callees before callers (ordered set)
        self.wp_grad_targets: set[Function] = set()  # Functions requested by wp.grad() in this build.
        self.structs: dict[warp._src.codegen.Struct, None] = {}  # structs to emit, in dependency order (ordered set)
        self.native_types: dict[type, None] = {}  # native types whose layout the generated code checks (ordered set)
        self.deferred_functions: list[Function] = []  # custom gradient and replay functions, built after the kernels
        self.fatbins: dict[str, bytes] = {}  # map from library name to fatbin, to add at link time
        self.ltoirs: dict[str, bytes] = {}  # map from lto symbol to lto binary
        self.ltoirs_decl: dict[str, str] = {}  # map from lto symbol to lto forward declaration
        self.shared_memory_bytes: dict[str, int] = {}  # map from lto symbol to shared memory requirements
        # adjoints of the code whose LTO-backed builtins left out adjoint LTOs
        self.adjoints_without_adjoint_ltos: set[warp._src.codegen.Adjoint] = set()
        # errors that only apply to a function if its adjoint is emitted, see adjoint_unsupported()
        self.adjoint_errors: list[tuple[warp._src.codegen.Adjoint, Exception]] = []

        # build all unique kernels
        for kernel in self.kernels:
            self.build_kernel(kernel)

        # build deferred functions
        for func in self.deferred_functions:
            self.build_function(func)

        # propagate used_by_backward_kernel now that the full call graph is known
        self._propagate_used_by_backward_kernel()

        # a function's adjoint is emitted or not as of now, which decides whether its errors apply
        for adj, error in self.adjoint_errors:
            if adj.emits_adjoint():
                raise error

        # propagate callee replay/reverse shared-memory needs into backward-kernel sizing
        self._propagate_backward_shared_memory()

    def build_struct_recursive(self, struct: warp._src.codegen.Struct):
        structs = []

        stack = [struct]
        while stack:
            s = stack.pop()

            structs.append(s)

            for var in s.vars.values():
                if isinstance(var.type, warp._src.codegen.Struct):
                    stack.append(var.type)
                elif warp._src.types.is_array(var.type) and isinstance(var.type.dtype, warp._src.codegen.Struct):
                    stack.append(var.type.dtype)

        # Build them in reverse to generate a correct dependency order.
        for s in reversed(structs):
            self.build_struct(s)

    def build_struct(self, struct):
        self.structs[struct] = None
        for var in struct.vars.values():
            self._collect_native_types(var.type)

    def _collect_native_types(self, var_type):
        var_type = warp._src.codegen.strip_reference(var_type)
        if warp._src.types.is_native_type(var_type):
            if var_type not in self.native_types:
                self.native_types[var_type] = None
                info = var_type._wp_native_type_
                if info.fields is not None:
                    for _, field_type in info.fields:
                        self._collect_native_types(field_type)
        elif warp._src.types.is_array(var_type):
            self._collect_native_types(var_type.dtype)
        elif isinstance(var_type, warp._src.codegen.Struct):
            for var in var_type.vars.values():
                self._collect_native_types(var.type)
        elif isinstance(var_type, warp._src.types.tuple_t):
            for field_type in var_type.types:
                self._collect_native_types(field_type)

    @staticmethod
    def _kernel_has_invalid_return_annotation(kernel):
        return kernel.return_annotation is not None

    @staticmethod
    def _kernel_has_value_return(kernel):
        func_def = kernel.adj.tree.body[0]
        stack = list(func_def.body)
        while stack:
            node = stack.pop()
            if isinstance(node, ast.Return):
                if node.value is not None:
                    return True
                continue
            elif isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef, ast.Lambda, ast.ClassDef)):
                continue

            stack.extend(ast.iter_child_nodes(node))

        return False

    def _collect_struct_dependencies(self, struct_type, struct_hashes):
        struct_type = warp._src.codegen.strip_reference(struct_type)
        if not isinstance(struct_type, warp._src.codegen.Struct):
            return

        if struct_type.hash in struct_hashes:
            return

        struct_hashes.add(struct_type.hash)
        for var in struct_type.vars.values():
            self._collect_struct_dependencies(var.type, struct_hashes)

    def _collect_tile_helper_structs_from_type(self, var_type, struct_hashes):
        var_type = warp._src.codegen.strip_reference(var_type)
        if warp._src.types.is_tile(var_type) or warp._src.types.is_tile_stack(var_type):
            self._collect_struct_dependencies(var_type.dtype, struct_hashes)

    def _get_tile_helper_struct_hashes(self):
        struct_hashes = set()

        def visit_var(var):
            self._collect_tile_helper_structs_from_type(var.type, struct_hashes)

        def visit_adjoint(adj):
            for var in adj.variables:
                visit_var(var)
            if adj.return_var is not None:
                if isinstance(adj.return_var, Sequence) and not isinstance(adj.return_var, (str, bytes)):
                    for var in adj.return_var:
                        visit_var(var)
                else:
                    visit_var(adj.return_var)

        for kernel in self.kernels:
            visit_adjoint(kernel.adj)
        for func in self.functions.keys():
            visit_adjoint(func.adj)

        return struct_hashes

    def build_kernel(self, kernel):
        options = self.options | kernel.options
        kernel.adj.used_by_backward_kernel = options["enable_backward"]

        if self._kernel_has_invalid_return_annotation(kernel) or self._kernel_has_value_return(kernel):
            raise WarpCodegenTypeError(f"'{kernel.key}': {_KERNEL_RETURN_ERROR}")

        kernel.adj.build(self)
        for var in (*kernel.adj.args, *kernel.adj.variables):
            self._collect_native_types(var.type)
        self.module._cache_kernel_tid_extent_limit(kernel, self.options["block_dim"])

        if kernel.adj.return_var is not None:
            raise WarpCodegenTypeError(f"'{kernel.key}': {_KERNEL_RETURN_ERROR}")

    def build_function(self, func):
        if func in self.functions:
            return
        else:
            func.build(self)
            for var in (*func.adj.args, *func.adj.variables):
                self._collect_native_types(var.type)

            # use dict to preserve import order
            self.functions[func] = None

            # Discover callbacks for every entry path, including function-valued
            # arguments and wp.grad(), before post-build validation and sizing.
            for callback in (func.custom_grad_func, func.custom_replay_func):
                if callback is not None:
                    self.deferred_functions.append(callback)

    def lto_enable_backward(self, adj: warp._src.codegen.Adjoint) -> bool:
        """Return whether LTO-backed builtins called from ``adj`` need their adjoint LTOs.

        A kernel answers with its own ``enable_backward`` setting, which :meth:`build_kernel`
        stores in ``used_by_backward_kernel``. All functions share one answer, because what
        reaches a function is only known once the whole module is built.
        """
        if self._is_kernel(adj):
            return adj.used_by_backward_kernel
        return self.function_adjoint_ltos

    def adjoint_unsupported(self, adj: warp._src.codegen.Adjoint, error: Exception) -> None:
        """Take an error that only applies if the adjoint of ``adj`` is emitted.

        A kernel knows, so its error is raised now. A function only knows once the whole module
        is built, so :meth:`_build` raises its error then, if the function's adjoint is emitted.
        """
        if self._is_kernel(adj):
            raise error from None
        self.adjoint_errors.append((adj, adj.with_location(error)))

    def _is_kernel(self, adj: warp._src.codegen.Adjoint) -> bool:
        # match kernels by identity: the overloads of a generic @wp.func do not set is_user_function
        return any(kernel.adj is adj for kernel in self.kernels)

    def _propagate_used_by_backward_kernel(self):
        # build_function() memoizes, so a helper built from a forward-only path before a backward
        # kernel reaches it keeps its callees stubbed; re-propagate across the graph to a fixpoint.
        for func in self.functions:
            # Recompute from this build's wp.grad() calls: Function objects can
            # survive a previous build, including one that failed validation.
            func.adj.force_adjoint_codegen = func in self.wp_grad_targets
            func.adj.used_by_backward_kernel = func.adj.force_adjoint_codegen
        worklist = [kernel.adj for kernel in self.kernels if kernel.adj.used_by_backward_kernel]
        worklist.extend(func.adj for func in self.wp_grad_targets)
        # worklist algorithm: an adj is enqueued only on a False->True flip, so the loop exits even on cycles
        while worklist:
            adj = worklist.pop()
            for callee in adj.called_user_functions:
                if not callee.adj.used_by_backward_kernel:
                    callee.adj.used_by_backward_kernel = True
                    worklist.append(callee.adj)
        self._validate_backward_calls()

        # Backward use is final now. Ordinary reference callees still require
        # a manual adjoint; external references are checked by replay path above.
        for obj in (*self.kernels, *self.functions):
            adj = obj.adj
            if not adj.used_by_backward_kernel:
                continue
            for callee in adj.unvalidated_ref_calls:
                if getattr(callee, "_external_builtin_contract", None) is not None:
                    continue
                if adj.has_manual_ref_adjoint(callee):
                    continue
                scope = "function" if adj.is_user_function else "kernel"
                raise WarpCodegenError(
                    f"In {scope} '{adj.fun_name}': "
                    f"Cannot call '{callee.key}' with wp.ref[T] parameters from a backward-enabled "
                    "kernel. Use enable_backward=False on the kernel, or switch to @wp.func_native "
                    "with adj_snippet for a manually written adjoint."
                )

    def _validate_backward_calls(self):
        """Validate derivative support and mutations along backward execution calls.

        Replaying an ordinary function executes its original body, including
        nested forward calls. Custom callbacks own their mutation semantics;
        explicit wp.grad() requests inside them remain independent roots.
        """
        worklist = [(kernel.adj, False) for kernel in self.kernels if kernel.adj.used_by_backward_kernel]
        worklist.extend((func.adj, False) for func in self.wp_grad_targets if func.custom_grad_func is None)
        visited = set()
        while worklist:
            adj, forward = worklist.pop()
            if (adj, forward) in visited:
                continue
            visited.add((adj, forward))
            if forward:
                calls = [(callee, False) for callee in (*adj.unvalidated_ref_calls, *adj.called_user_functions)]
            else:
                block = adj.blocks[0]
                calls = block.replay_calls | block.reverse_calls
            for callee, reverse in calls:
                if (
                    reverse
                    and not callee.is_builtin()
                    and not adj.supports_native_adjoint(
                        callee, callee.input_types.values(), (var.type for var in callee.adj.return_var or ())
                    )
                ):
                    raise WarpCodegenError(
                        f"Cannot automatically differentiate '{callee.key}': mixed native/ordinary outputs or native "
                        "snippets with native context require an explicit custom gradient."
                    )
                if getattr(callee, "_external_builtin_contract", None) is not None and any(
                    warp._src.types.is_reference(typ) for typ in callee.input_types.values()
                ):
                    scope = "function" if adj.is_user_function else "kernel"
                    raise WarpCodegenError(
                        f"In {scope} '{adj.fun_name}': "
                        f"Cannot automatically differentiate or replay external function '{callee.key}' "
                        "with wp.ref[T] parameters: backward replay could repeat mutations. "
                        "Use enable_backward=False, or provide a wrapper with both "
                        "@wp.func_grad and @wp.func_replay."
                    )
                if not callee.is_builtin() and (not reverse or callee.custom_grad_func is None):
                    worklist.append((callee.adj, not reverse))

    def _propagate_backward_shared_memory(self):
        # a backward call site replays the callee's forward, then calls its reverse; the two frames
        # pop between the calls, so the larger one bounds the contribution. Custom grad/replay
        # bodies are forward-emitted with no gradient buffers, hence counted once
        adjs = [obj.adj for obj in (*self.functions, *self.kernels)]

        # one pass in callees-before-callers order reaches the fixpoint: build_function()
        # registers a function only after its callees finished building, so self.functions
        # insertion order is topological, and kernels are roots
        folded = set()
        # this pass changes no tile storage, so one memo serves every call edge
        forward_totals = {}
        for adj in adjs:
            required = adj.max_required_extra_shared_memory_backward
            for callee in adj.called_user_functions:
                if callee.custom_replay_func is not None:
                    replay = callee.custom_replay_func.adj.get_total_required_shared(forward_totals)
                else:
                    replay = callee.adj.get_total_required_shared(forward_totals)
                if callee.custom_grad_func is not None:
                    reverse = callee.custom_grad_func.adj.get_total_required_shared(forward_totals)
                elif callee.adj not in folded:
                    # fail loudly instead of silently under-reserving
                    raise RuntimeError(
                        f"Cannot size backward shared memory for '{adj.fun_name}': callee '{callee.key}' was not "
                        "sized first; the call graph should be acyclic and functions registered callees-first"
                    )
                else:
                    reverse = callee.adj.get_total_required_shared_backward()
                # max: the replay frame pops before the reverse frame pushes, so the two never coexist
                required = max(required, replay, reverse)
            adj.max_required_extra_shared_memory_backward = required
            folded.add(adj)

    def build_meta(self):
        meta = {}

        for kernel in self.kernels:
            forward_name = warp._src.codegen.cuda_kernel_forward_name(kernel)
            backward_name = warp._src.codegen.cuda_kernel_backward_name(kernel)
            options = self.options | kernel.options

            meta[forward_name + "_smem_bytes"] = kernel.adj.get_total_required_shared()
            if options["enable_backward"] and options.get("entry_point_abi", "warp") == "warp":
                meta[backward_name + "_smem_bytes"] = kernel.adj.get_total_required_shared_backward()

        return meta

    def get_link_inputs(self):
        """Return deterministic snapshots of native link inputs."""
        return (
            [self.ltoirs[key] for key in sorted(self.ltoirs)],
            [self.fatbins[key] for key in sorted(self.fatbins)],
        )

    def _codegen_functions(self, functions, device, forward_only=False, reverse_only=False):
        """Helper to generate code for a list of functions.

        Args:
            functions: Iterable of functions to generate code for
            device: Target device ('cpu' or 'cuda')
            forward_only: If True, generate only forward code
            reverse_only: If True, generate only reverse/adjoint code

        Returns:
            Generated C++ source code as a string
        """
        source = ""
        for func in functions:
            if func.native_snippet is None:
                source += warp._src.codegen.codegen_func(
                    func.adj,
                    c_func_name=func.native_func,
                    device=device,
                    options=self.options,
                    forward_only=forward_only,
                    reverse_only=reverse_only,
                    inline_hint=func.inline_hint,
                )
            else:
                source += warp._src.codegen.codegen_snippet(
                    func.adj,
                    name=func.native_func,
                    snippet=func.native_snippet,
                    adj_snippet=func.adj_native_snippet,
                    replay_snippet=func.replay_snippet,
                    forward_only=forward_only,
                    reverse_only=reverse_only,
                )
        return source

    def codegen(self, device):
        source = ""
        constant_params_ctype = None

        if device != "cpu":
            for kernel in self.kernels:
                if kernel.options.get("entry_point_abi") != "external_constant_params":
                    continue
                arg = kernel.adj.args[0] if len(kernel.adj.args) == 1 else None
                if arg is None or not warp._src.codegen.is_external_constant_params_arg(arg):
                    raise WarpCodegenTypeError(
                        f"Kernel '{kernel.key}' with entry_point_abi='external_constant_params' must take exactly "
                        "one Warp struct argument."
                    )
                ctype = arg.ctype()
                if constant_params_ctype is None:
                    constant_params_ctype = ctype
                elif constant_params_ctype != ctype:
                    raise WarpCodegenTypeError(
                        f"Kernel '{kernel.key}' uses constant params type {ctype}, "
                        f"but this module already declared params with {constant_params_ctype}."
                    )

        # Verify the host ctypes contract against the actual external C++ type.
        if any(native_type._wp_native_type_.fields for native_type in self.native_types):
            source += (
                "template <typename T, typename U> struct wp_external_type_is_same { "
                "static constexpr bool value = false; };\n"
                "template <typename T> struct wp_external_type_is_same<T, T> { "
                "static constexpr bool value = true; };\n"
            )
        for native_type in self.native_types:
            info = native_type._wp_native_type_
            message_name = info.native_name.replace('"', '\\"')
            source += (
                f"static_assert(__is_trivially_copyable({info.native_name}), "
                f'"Native type {message_name} must be trivially copyable");\n'
                f"static_assert(__is_standard_layout({info.native_name}), "
                f'"Native type {message_name} must be standard-layout");\n'
                f"static_assert(sizeof({info.native_name}) == {info.size}, "
                f'"Native type {message_name} has an incompatible size");\n'
                f"static_assert(alignof({info.native_name}) == {info.alignment}, "
                f'"Native type {message_name} has an incompatible alignment");\n'
            )
            field_types = dict(info.fields or ())
            for field_name, offset in info.field_offsets:
                field_type = field_types[field_name]
                field_ctype = warp._src.codegen.Var.type_to_ctype(field_type)
                source += (
                    "static_assert(wp_external_type_is_same<"
                    f"decltype((({info.native_name}*)0)->{field_name}), {field_ctype}>::value, "
                    f'"Native field {message_name}::{field_name} has an incompatible type");\n'
                )
                if device == "cpu":
                    source += (
                        f"static_assert(__builtin_offsetof({info.native_name}, {field_name}) == {offset}, "
                        f'"Native field {message_name}::{field_name} has an incompatible offset");\n'
                    )
                else:
                    field_size = warp._src.types.type_size_in_bytes(field_type)
                    source += (
                        f"static_assert(sizeof((({info.native_name}*)0)->{field_name}) == {field_size}, "
                        f'"Native field {message_name}::{field_name} has an incompatible size");\n'
                    )

        # Mark source whose binary links LTO-IR or fatbin inputs. The source alone
        # cannot rebuild such a binary, and APIC source fallback rejects it by
        # looking for this directive (see _apic_prepare_cuda_source).
        if self.ltoirs or self.fatbins or self.ltoirs_decl:
            source += f"#define {_APIC_LINK_INPUTS_MARKER} 1\n"

        # code-gen LTO forward declarations
        if len(self.ltoirs_decl) > 0:
            source += 'extern "C" {\n'
            # IMPORTANT: Sort by symbol so LTO discovery order cannot change the generated source.
            for symbol in sorted(self.ltoirs_decl):
                source += self.ltoirs_decl[symbol] + "\n"
            source += "}\n"

        # code-gen structs
        tile_helper_structs = self._get_tile_helper_struct_hashes()
        visited_structs = set()
        for struct in self.structs.keys():
            # avoid emitting duplicates
            if struct.hash not in visited_structs:
                source += warp._src.codegen.codegen_struct(
                    struct,
                    include_tile_helpers=struct.hash in tile_helper_structs,
                )
                visited_structs.add(struct.hash)

        if constant_params_ctype is not None:
            source += (
                f'extern "C" {{\n__constant__ __align__(alignof({constant_params_ctype})) '
                f"unsigned char params[sizeof({constant_params_ctype})];\n}}\n"
            )

        # Three-pass code generation:
        # Pass 1: Forward functions that don't use wp.grad()
        # Pass 2: All adjoint functions (custom grads before auto-adjoints)
        # Pass 3: Forward functions that use wp.grad() (these call adjoints, so must come after pass 2)
        #         Note: Functions using wp.grad() don't have adjoints generated.

        # Separate functions into those that use grad() and those that don't
        grad_functions = [f for f in self.functions.keys() if f.adj.uses_grad_call]
        non_grad_functions = [f for f in self.functions.keys() if not f.adj.uses_grad_call]

        # Pass 1: Forward functions that don't use grad()
        source += self._codegen_functions(non_grad_functions, device, forward_only=True)

        # Pass 2: Reverse/adjoint functions with custom grads sorted before auto-adjoints
        # Build set of functions that ARE custom gradients (decorated with @wp.func_grad)
        # Note: f.custom_grad_func tells us if f HAS a custom gradient, but we need to know
        # which functions ARE custom gradients themselves (i.e., appear as someone's custom_grad_func)
        # Note: Functions that use wp.grad() don't have adjoints generated (their reverse calls
        # are skipped in add_call since the gradient of a gradient call is not supported)
        custom_grad_set = {f.custom_grad_func for f in non_grad_functions if f.custom_grad_func is not None}

        # Separate functions that ARE custom grads from all others, preserving original order
        custom_grad_functions = [f for f in non_grad_functions if f in custom_grad_set]
        other_functions = [f for f in non_grad_functions if f not in custom_grad_set]

        # Generate adjoints: custom grads first, then other functions
        # This ensures custom grads are defined before any auto-adjoints that call them
        source += self._codegen_functions(custom_grad_functions + other_functions, device, reverse_only=True)

        # Pass 3: Forward functions that use wp.grad()
        # These must come after pass 2 because they call adjoint functions
        source += self._codegen_functions(grad_functions, device, forward_only=True)

        for kernel in self.kernels:
            source += warp._src.codegen.codegen_kernel(kernel, device=device, options=self.options)
            source += warp._src.codegen.codegen_module(kernel, device=device, options=self.options)

        # Detect whether this module uses bfloat16; if not, define WP_NO_BFLOAT16
        # to skip compiling bfloat16 overloads in builtin.h (significant LLVM speedup).
        type_defines = "" if "bfloat16" in source else "#define WP_NO_BFLOAT16\n"
        if not self.options.get("enable_wide_array_access", True):
            type_defines += "#define WP_NO_WIDE_ARRAY_ACCESS\n"

        # add headers
        #
        # The extra preamble goes *after* Warp's module header so external headers can use
        # Warp's macros (CUDA_CALLABLE and friends) and so the CPU and CUDA backends agree.
        # Codegen-only cast macros follow the preamble so they do not rewrite ordinary C++
        # function-style casts in external headers.
        if device == "cpu":
            extra_preamble = self.options.get("extra_cpu_preamble", "")
            module_header = warp._src.codegen.cpu_module_header.format(block_dim=self.options["block_dim"])
        else:
            extra_preamble = self.options.get("extra_cuda_preamble", "")
            module_header = warp._src.codegen.cuda_module_header.format(block_dim=self.options["block_dim"])

        source = type_defines + module_header + extra_preamble + warp._src.codegen.codegen_cast_macros + source

        return source


# ModuleExec holds the compiled executable code for a specific device.
# It can be used to obtain kernel hooks on that device and serves
# as a reference-counted wrapper of the loaded module.
# Clients can keep a reference to a ModuleExec object to prevent the
# executable code from being unloaded prematurely.
# For example, the Graph class retains references to all the CUDA modules
# needed by a graph.  This ensures that graphs remain valid even if
# the original Modules get reloaded.
class ModuleExec:
    def __new__(cls, *args, **kwargs):
        instance = super().__new__(cls)
        instance.handle = None
        return instance

    def __init__(
        self,
        handle,
        module_hash,
        device,
        meta,
        block_dim: int,
        compile_arch: int | None = None,
        det_launch_meta_map: dict[str, DeterministicMeta] | None = None,
        kernel_hashes: Mapping[Kernel, bytes] | None = None,
        binary_path: str | None = None,
        cuda_compile_artifact: dict | None = None,
    ):
        self.handle = handle
        self.module_hash = module_hash
        self.device = device
        self.kernel_hooks = {}
        self.kernel_names = weakref.WeakKeyDictionary(
            (kernel, kernel.get_mangled_name(kernel_hash=kernel_hash))
            for kernel, kernel_hash in (kernel_hashes.items() if kernel_hashes is not None else ())
        )
        self.meta = meta
        self.block_dim = block_dim
        self.det_launch_meta_map = det_launch_meta_map if det_launch_meta_map is not None else {}
        # Compute capability the loaded binary was actually compiled for (None for
        # CPU). Cluster classification must use this frozen target, not the current
        # global config, which can change after the module is loaded.
        self.compile_arch = compile_arch
        # Exact artifact selected by Module.load(). APIC capture must not
        # reconstruct this path or its compile recipe from mutable module or
        # global configuration after the executable has been retained.
        self.binary_path = binary_path
        self.cuda_compile_artifact = cuda_compile_artifact

    # release the loaded module
    def __del__(self):
        if self.handle is not None:
            try:
                if self.device.is_cuda:
                    # use CUDA context guard to avoid side effects during garbage collection
                    with self.device.context_guard:
                        runtime.core.wp_cuda_unload_module(self.device.context, self.handle)
                else:
                    runtime.llvm.wp_unload_obj(self.handle.encode("utf-8"))
            except (TypeError, AttributeError):
                # Suppress TypeError and AttributeError when callables become None during shutdown
                pass

    def get_kernel_mangled_name(self, kernel: Kernel) -> str:
        """Return the kernel's symbol identity in this executable's variant."""
        name = self.kernel_names.get(kernel)
        if name is None:
            # An equivalent kernel can be registered after this executable was
            # loaded, invalidating module hashers. Resolve this variant's hash;
            # the kernel's current hash may belong to another block size.
            kernel.module.get_module_hash(self.block_dim)
            kernel_hash = kernel.module.hashers[self.block_dim].kernel_hashes[kernel]
            name = kernel.get_mangled_name(kernel_hash=kernel_hash)
            self.kernel_names[kernel] = name
        return name

    def _get_forward_cuda_kernel(self, kernel):
        """Return the forward CUDA function without initializing launch hooks.

        CUDA function-property queries use this path instead of ``get_kernel_hooks()`` so that inspection does not
        configure dynamic shared-memory or thread-block cluster attributes. The caller must retain this ``ModuleExec``
        while using the returned raw CUDA function handle.
        """
        name = self.get_kernel_mangled_name(kernel)

        hooks = self.kernel_hooks.get(name)
        if hooks is not None:
            return hooks.forward

        forward_name = warp._src.codegen.cuda_kernel_forward_name(kernel, name=name)
        return runtime.core.wp_cuda_get_kernel(self.device.context, self.handle, forward_name.encode("utf-8"))

    # lookup and cache kernel entry points
    def get_kernel_hooks(self, kernel) -> KernelHooks:
        # Key by the mangled name (compiled-symbol identity), not kernel.adj, which pinned one
        # Adjoint per closure-recreated kernel -- a leak the live-kernel WeakSet can't reclaim.
        # Keep symbol identity tied to this executable, even if another variant
        # has changed the shared Kernel.hash. New equivalent kernels can reuse it.
        name = self.get_kernel_mangled_name(kernel)

        hooks = self.kernel_hooks.get(name)
        if hooks is not None:
            return hooks

        options = kernel.module.options | kernel.options

        if self.device.is_cuda:
            if options.get("entry_point_abi", "warp") != "warp":
                raise RuntimeError(
                    f"Kernel '{kernel.key}' uses entry_point_abi='{options['entry_point_abi']}' and cannot be launched with wp.launch()."
                )

            forward_name = warp._src.codegen.cuda_kernel_forward_name(kernel, name=name)
            forward_kernel = runtime.core.wp_cuda_get_kernel(
                self.device.context, self.handle, forward_name.encode("utf-8")
            )

            if options["enable_backward"]:
                backward_name = warp._src.codegen.cuda_kernel_backward_name(kernel, name=name)
                backward_kernel = runtime.core.wp_cuda_get_kernel(
                    self.device.context, self.handle, backward_name.encode("utf-8")
                )
            else:
                backward_kernel = None

            # look up the required shared memory size for each kernel from module metadata
            forward_smem_bytes = self.meta[forward_name + "_smem_bytes"]
            backward_smem_bytes = self.meta[backward_name + "_smem_bytes"] if options["enable_backward"] else 0

            # configure kernels maximum shared memory size
            max_smem_bytes = self.device.max_shared_memory_per_block

            def configure_smem(kernel_func, direction: str, requested: int) -> str | None:
                """Configure dynamic shared memory, warning and returning a shortfall clause on failure."""
                if runtime.core.wp_cuda_configure_kernel_shared_memory(kernel_func, requested):
                    return None

                static_smem_bytes = runtime.core.wp_cuda_get_kernel_static_shared_memory(
                    self.device.context, kernel_func
                )
                shortfall = _smem_shortfall_clause(self.block_dim, requested, static_smem_bytes, max_smem_bytes)
                if shortfall is None:
                    # The driver rejected the request for some reason other than overflow, or the
                    # static size is unknown, so there is no budget to report.
                    log_warning(
                        f"Failed to configure {requested} bytes of dynamic shared memory for kernel "
                        f"'{kernel.key}' ({direction}) on {self.device.alias}."
                    )
                    return None

                log_warning(
                    f"Failed to configure dynamic shared memory for kernel '{kernel.key}' ({direction}) on "
                    f"{self.device.alias}: requests {requested} bytes, {shortfall}."
                )
                return shortfall

            forward_smem_shortfall = configure_smem(forward_kernel, "forward", forward_smem_bytes)
            backward_smem_shortfall = (
                configure_smem(backward_kernel, "backward", backward_smem_bytes) if options["enable_backward"] else None
            )

            # Resolve the effective cluster_dim once here (cached on the hooks)
            # and configure the cluster attribute on the loaded CUfunction(s).
            # status: "active" configures the attribute, "ignored" stays
            # unclustered, "dropped" raises; see _cluster_dim_target_status.
            effective_cluster_dim = 1
            cluster_dim = _normalize_cluster_dim(options.get("cluster_dim", 1))
            if cluster_dim != 1:
                # Classify against the target the loaded binary was compiled for,
                # frozen on this ModuleExec at load time. Re-reading the global
                # config here would misclassify an already-loaded module if the
                # config changed between load and first launch.
                compile_arch = self.compile_arch
                status = _cluster_dim_target_status(self.device.arch, compile_arch)
                if status == "dropped":
                    raise RuntimeError(
                        f"Kernel {forward_name!r} requests cluster_dim={cluster_dim} on {self.device.alias} "
                        f"(sm_{self.device.arch}), but the module was compiled for sm_{compile_arch}, where "
                        f"thread block clusters are unavailable and the cluster attribute is dropped. Raise "
                        f"warp.config.ptx_target_arch to >= 90 or build CUBIN for this device to use "
                        f"clustering, or remove cluster_dim."
                    )
                if status == "active":
                    effective_cluster_dim = cluster_dim
                    if not runtime.core.wp_cuda_set_kernel_cluster_attrs(forward_kernel, cluster_dim, 1, 1):
                        log_warning(
                            f"Failed to set cluster attributes on {forward_name} for "
                            f"cluster_dim={cluster_dim}; launches may fail on this device"
                        )
                    if options["enable_backward"] and not runtime.core.wp_cuda_set_kernel_cluster_attrs(
                        backward_kernel, cluster_dim, 1, 1
                    ):
                        log_warning(
                            f"Failed to set cluster attributes on {backward_name} for "
                            f"cluster_dim={cluster_dim}; launches may fail on this device"
                        )

            hooks = KernelHooks(
                forward_kernel,
                backward_kernel,
                forward_smem_bytes,
                backward_smem_bytes,
                cluster_dim=effective_cluster_dim,
                det_launch_meta=self.det_launch_meta_map.get(name),
                forward_smem_shortfall=forward_smem_shortfall,
                backward_smem_shortfall=backward_smem_shortfall,
            )

        else:
            func = ctypes.CFUNCTYPE(None)
            forward = (
                func(runtime.llvm.wp_lookup(self.handle.encode("utf-8"), (name + "_cpu_forward").encode("utf-8")))
                or None
            )

            if options["enable_backward"]:
                backward = (
                    func(runtime.llvm.wp_lookup(self.handle.encode("utf-8"), (name + "_cpu_backward").encode("utf-8")))
                    or None
                )
            else:
                backward = None

            hooks = KernelHooks(forward, backward, det_launch_meta=self.det_launch_meta_map.get(name))

        self.kernel_hooks[name] = hooks
        return hooks


def _check_and_raise_long_path_error(e: FileNotFoundError):
    """Check if the error is due to a Windows long path and provide work-around instructions if it is.

    ``FileNotFoundError.filename`` may legitimately be ``None`` when the originating
    API does not supply a path.  Guard against that to avoid masking the original
    error with a ``TypeError``.
    """
    filename = getattr(e, "filename", None)

    # Fast-exit when this is clearly not a legacy-path limitation:
    if filename is None or len(filename) < 260 or os.name != "nt" or filename.startswith("\\\\?\\"):
        raise e

    raise RuntimeError(
        f"File path '{e.filename}' exceeds 259 characters, long-path support is required for this operation. "
        "See https://learn.microsoft.com/en-us/windows/win32/fileio/maximum-file-path-limitation for more information."
    ) from e


def _raise_recorded_build_error(build_error: Exception) -> NoReturn:
    """Re-raise a build error recorded by an earlier failed build.

    Raising the recorded exception itself appends the current frames to its
    ``__traceback__`` every time, so a kernel relaunched in a loop accumulates
    one traceback per attempt. Building a fresh instance avoids that. If the
    type cannot be rebuilt from its ``args``, re-raise the original and accept
    the growing traceback, since reporting the real error matters more.
    """
    try:
        replay = type(build_error)(*build_error.args)
    except Exception:
        raise build_error from None

    raise replay from None


def _clear_error_frames(error: BaseException) -> None:
    """Clear the local variables of the finished frames in an error's traceback.

    IPython keeps the last exception for ``%debug``, and so does the interactive
    interpreter. The frames of a failed module build reference the module's
    kernels, and a kernel that is still referenced stays in its module. Without
    clearing them, a notebook cell that fixes the kernel that failed would leave
    the failed definition in the module, failing every later build until the
    notebook restarts. The traceback itself, and the frames still running, are
    kept.
    """
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        traceback.clear_frames(error.__traceback__)
        error = error.__cause__ or error.__context__


# -----------------------------------------------------
# stores all functions and kernels for a Python module
# creates a hash of the function to use for checking
# build cache
class Module:
    """Warp module containing kernels and functions to be compiled."""

    def __init__(self, name: str | None, loader=None):
        self.name = name if name is not None else "None"

        self.loader = loader

        # lookup the latest versions of kernels, functions, and structs by key
        self.kernels = {}  # (key: kernel)
        self.functions = {}  # (key: function)
        self.structs = {}  # (key: struct)

        # Set of all "live" kernels in this module, i.e., kernels that still have references.
        # We keep a weak reference to every kernel ever created in this module and rely on Python GC
        # to release kernels that no longer have any references (in user code or internal bookkeeping).
        # The difference between `live_kernels` and `kernels` is that `live_kernels` may contain
        # multiple kernels with the same key (which is essential to support closures), while `kernels`
        # only holds the latest kernel for each key.  When the module is built, we compute the hash
        # of each kernel in `live_kernels` and filter out duplicates for codegen.
        self._live_kernels = weakref.WeakSet()

        # executable modules currently loaded
        self.execs = {}  # ((device.context, blockdim): ModuleExec)

        # (device context, block_dim) variants whose build failed, mapped to the error that failed it
        self.failed_builds = {}

        # hash data, including the module hash. Module may store multiple hashes (one per block_dim used)
        self.hashers = {}
        self.resolved_options = {}
        self._tid_extent_limits = {}

        # Set while a module="unique" module awaits its dedup decision: the dependency scan
        # runs only if the module is kept, so a duplicate never creates edges to detach.
        self.defer_reference_scan = False
        self._late_unique_key: str | None = None
        self._builtin_fallbacks = ()
        self.has_unresolved_static_expressions = False

        self.options = {
            "max_unroll": warp.config.max_unroll,
            "enable_backward": warp.config.enable_backward,
            "enable_mathdx_gemm": None,
            "enable_mathdx_solver": None,
            "enable_mathdx_fft": None,
            "fast_math": False,
            "fuse_fp": True,
            "lineinfo": warp.config.lineinfo,
            "cuda_output": None,  # supported values: "ptx", "cubin", or None (automatic)
            "mode": None,
            "optimization_level": None,
            "cpu_compiler_flags": None,
            "block_dim": 256,
            "compile_time_trace": warp.config.compile_time_trace,
            "strip_hash": False,
            "extra_build_options": None,
            "deterministic": warp.config.deterministic,
            "deterministic_max_records": warp.config.deterministic_max_records,
            "default_grid_stride": None,  # None means inherit warp.config.default_grid_stride
        }

        # Module dependencies are determined by scanning each function
        # and kernel for references to external functions and structs.
        #
        # The dependency mechanism works for both static and dynamic (runtime) modifications.
        # When a module is reloaded at runtime, we recursively unload all of its
        # dependents, so that they will be re-hashed and reloaded on the next launch.
        # -> See ``get_module()``

        # Dependency edges are bidirectional: if A.references contains B, then
        # B.dependents must contain A. Modules discarded during registration must
        # call _detach_references() before becoming unreachable.
        self.references = set()  # modules whose content we depend on
        self.dependents: weakref.WeakSet[Module] = weakref.WeakSet()

    def resolve_options(self, config, block_dim: int | None = None) -> dict:
        """Return a fully-resolved copy of the module options.

        Resolves ``None`` sentinels by falling back to ``config`` values and
        hardcoded defaults. Also includes global config flags that affect
        compilation, so downstream consumers never need to read config directly.

        When ``block_dim`` is supplied, it overrides ``self.options["block_dim"]``
        in the returned dict. This lets ``Module.load`` resolve a per-load
        ``block_dim`` variant without mutating the module-level default.
        """
        options = dict(self.options)
        if block_dim is not None:
            options["block_dim"] = block_dim

        # Resolve None-means-inherit options
        if options["mode"] is None:
            options["mode"] = config.mode
        if options["optimization_level"] is None:
            options["optimization_level"] = config.optimization_level
        if "cluster_dim" in options:
            options["cluster_dim"] = _normalize_cluster_dim(options["cluster_dim"])
        # None means "use target-specific default": O2 for CPU, O3 for CUDA.
        # Resolved at compile time in _compile() so the hash distinguishes
        # explicit levels from the default.
        options["cpu_compiler_flags"] = _resolve_cpu_compiler_flags(
            options["cpu_compiler_flags"], config.cpu_compiler_flags
        )

        # Resolve None-means-inherit for enable_mathdx_* flags
        if options["enable_mathdx_gemm"] is None:
            options["enable_mathdx_gemm"] = config.enable_mathdx_gemm
        if options["enable_mathdx_solver"] is None:
            options["enable_mathdx_solver"] = config.enable_mathdx_solver
        if options["enable_mathdx_fft"] is None:
            options["enable_mathdx_fft"] = config.enable_mathdx_fft

        if not isinstance(options["deterministic"], warp.config.DeterministicMode):
            raise ValueError(f"deterministic must be a warp.DeterministicMode value, got {options['deterministic']!r}")

        deterministic_max_records = options["deterministic_max_records"]
        if isinstance(deterministic_max_records, bool):
            raise TypeError("deterministic_max_records must be a non-negative integer, got bool")
        try:
            deterministic_max_records = operator.index(deterministic_max_records)
        except TypeError as e:
            raise TypeError(
                "deterministic_max_records must be a non-negative integer, "
                f"got {type(deterministic_max_records).__name__}"
            ) from e
        if deterministic_max_records < 0:
            raise ValueError(f"deterministic_max_records must be non-negative, got {deterministic_max_records}")
        options["deterministic_max_records"] = deterministic_max_records

        if options["default_grid_stride"] is None:
            options["default_grid_stride"] = config.default_grid_stride

        # Fold in global config flags that affect compilation
        options["verify_fp"] = config.verify_fp
        options["line_directives"] = config.line_directives
        options["enable_vector_component_overwrites"] = config.enable_vector_component_overwrites
        options["enable_wide_array_access"] = config.enable_wide_array_access
        options["llvm_cuda"] = config.llvm_cuda
        options["use_precompiled_headers"] = config.use_precompiled_headers
        options["verify_autograd_array_access"] = config.verify_autograd_array_access
        extra_build_options = options.pop("extra_build_options")
        if extra_build_options is None:
            extra_build_options = ModuleBuildOptions()
        if not isinstance(extra_build_options, ModuleBuildOptions):
            raise TypeError(
                "Module option 'extra_build_options' must be a ModuleBuildOptions instance, "
                f"got {type(extra_build_options).__name__}."
            )
        options["extra_cuda_include_dirs"] = tuple(
            os.fspath(path) for path in extra_build_options.extra_cuda_include_dirs
        )
        options["extra_cpu_include_dirs"] = tuple(
            os.fspath(path) for path in extra_build_options.extra_cpu_include_dirs
        )
        options["extra_cuda_preamble"] = _normalize_extra_preamble(extra_build_options.extra_cuda_preamble)
        options["extra_cpu_preamble"] = _normalize_extra_preamble(extra_build_options.extra_cpu_preamble)
        options["extra_build_dependencies"] = _resolve_build_dependencies(extra_build_options.extra_build_dependencies)

        # Resolve None-means-autodetect for enable_tiles_in_stack_memory
        enable_tiles = config.enable_tiles_in_stack_memory
        if enable_tiles is None:
            enable_tiles = machine_architecture() == "aarch64"
        options["enable_tiles_in_stack_memory"] = enable_tiles

        return options

    def register_struct(self, struct):
        self.structs[struct.key] = struct

        # for a reload of module on next launch
        self.mark_modified()

    def register_kernel(self, kernel):
        # keep a reference to the latest version
        self.kernels[kernel.key] = kernel

        # track all kernel objects, even if they are duplicates
        self._live_kernels.add(kernel)

        # Check for unresolved static expressions in the kernel.
        if kernel.adj.has_unresolved_static_expressions:
            self.has_unresolved_static_expressions = True

        if not self.defer_reference_scan:
            kernel.adj.schedule_reference_scan(self)

        # for a reload of module on next launch
        self.mark_modified()

    def register_function(self, func, scope_locals, skip_adding_overload=False):
        # check for another Function with the same name in the same scope
        obj = scope_locals.get(func.func.__name__)
        if isinstance(obj, Function):
            func_existing = obj
        else:
            func_existing = None

        # keep a reference to the latest version
        self.functions[func.key] = func_existing or func

        if func_existing:
            # Check whether the new function's signature match any that has
            # already been registered. If so, then we simply override it, as
            # Python would do it, otherwise we register it as a new overload.
            sig = warp._src.types.get_signature(
                func.input_types.values(),
                func_name=func.key,
                arg_names=list(func.input_types.keys()),
            )
            sig_existing = warp._src.types.get_signature(
                func_existing.input_types.values(),
                func_name=func_existing.key,
                arg_names=list(func_existing.input_types.keys()),
            )
            if sig == sig_existing:
                # replace the top-level function, but keep existing overloads

                # copy generic overloads
                func.user_templates = func_existing.user_templates.copy()

                # copy concrete overloads
                if warp._src.types.is_generic_signature(sig):
                    # skip overloads that were instantiated from the function being replaced
                    for k, v in func_existing.user_overloads.items():
                        if v.generic_parent != func_existing:
                            func.user_overloads[k] = v
                    func.user_templates[sig] = func
                else:
                    func.user_overloads = func_existing.user_overloads.copy()
                    func.user_overloads[sig] = func

                self.functions[func.key] = func
            elif not skip_adding_overload:
                # check if this is a generic overload that replaces an existing one
                if warp._src.types.is_generic_signature(sig):
                    old_generic = func_existing.user_templates.get(sig)
                    if old_generic is not None:
                        # purge any concrete overloads that were instantiated from the old one
                        for k, v in list(func_existing.user_overloads.items()):
                            if v.generic_parent == old_generic:
                                del func_existing.user_overloads[k]
                func_existing.add_overload(func)

        # Check for unresolved static expressions in the function.
        if func.adj.has_unresolved_static_expressions:
            self.has_unresolved_static_expressions = True

        func.adj.schedule_reference_scan(self)

        # for a reload of module on next launch
        self.mark_modified()

    def _get_live_kernels(self):
        # Return a list of kernels that still have references.
        # We return a regular list instead of the WeakSet to avoid undesirable issues
        # if kernels are garbage collected before the caller is done using this list.
        # Note that we should avoid retaining strong references to kernels unnecessarily
        # so that Python GC can release kernels that no longer have user references.
        # It is tempting to call gc.collect() here to force garbage collection,
        # but this can have undesirable consequences (e.g., GC during graph capture),
        # so we should avoid it as a general rule.  Instead, we rely on Python's
        # reference counting GC to collect kernels that have gone out of scope.
        return list(self._live_kernels)

    def _detach_references(self):
        """Remove this module from the dependent sets of modules it references."""
        for ref in tuple(self.references):
            ref.dependents.discard(self)
        self.references.clear()

    # find kernel corresponding to a Python function
    def _find_kernel(self, func):
        qualname = warp._src.codegen.make_full_qualified_name(func)
        kernel = self.kernels.get(qualname)
        if kernel is not None:
            return kernel

        # A custom registration key does not change the decorated function's Python-qualified
        # name, which is what the decorator form of @wp.overload has available for lookup.
        # Kernel factories give every kernel they produce the same qualified name, so refuse
        # to guess rather than silently binding the overload to an arbitrary one.
        matches = [k for k in self.kernels.values() if warp._src.codegen.make_full_qualified_name(k.func) == qualname]
        if len(matches) > 1:
            keys = ", ".join(repr(k.key) for k in matches)
            raise RuntimeError(
                f"Ambiguous kernel lookup for '{qualname}': it matches several custom-named kernels ({keys}). "
                "Pass the kernel object to wp.overload() instead of using the decorator form."
            )
        if matches:
            return matches[0]

        return None

    # collect all referenced functions / structs
    # given the AST of a function or kernel
    def _find_references(self, adj):
        def add_ref(ref):
            if ref is not self:
                self.references.add(ref)
                ref.dependents.add(self)

        def add_ref_to_python_module(python_module):
            # A lookup that stops at a Python module found it without the function looked up, as
            # after a reload of a file where the function was renamed. Depend on that module's
            # Warp module, so that the reload that brings the function back unloads this module,
            # which then builds again on its next launch.
            name = warp._src.module_registry.resolve_module_name(python_module.__name__)
            ref = user_modules.get(name)
            if ref is not None:
                add_ref(ref)

        callable_arg_values = getattr(adj, "callable_arg_values", None) or {}
        syntax = adj.syntax()
        local_variables = syntax.assigned_name_ids

        # scan for function calls and for the functions that names denote. ``references``
        # shares a single AST traversal with Adjoint.get_references.
        call_funcs = {}
        arg_names = adj.arg_types
        warp_roots = {}  # per root name of a dotted path, whether it is the Warp namespace
        for node, key in syntax.references:
            node_type = type(node)
            if node_type is ast.Call:
                if isinstance(node.func, ast.Name) and node.func.id in local_variables:
                    continue
                try:
                    # try to resolve the function
                    func = warp._src.codegen.resolve_reference_call_func_once(
                        adj, node, key, call_funcs, callable_arg_values
                    )

                    # if this is a user-defined function, add a module reference
                    if isinstance(func, warp._src.context.Function) and func.module is not None:
                        add_ref(func.module)
                    elif isinstance(func, types.ModuleType):
                        add_ref_to_python_module(func)

                    if isinstance(func, warp._src.context.Function) and not func.is_builtin():
                        # Function targets can come from arguments or defaults;
                        # either way their modules must invalidate this module.
                        for callable_func in warp._src.codegen.iter_call_callable_arg_targets(
                            adj, func, node, callable_arg_values
                        ):
                            if not callable_func.is_builtin() and callable_func.module is not None:
                                add_ref(callable_func.module)

                except Exception:
                    # Lookups may fail for builtins, but that's ok.
                    # Lookups may also fail for functions in this module that haven't been imported yet,
                    # and that's ok too (not an external reference).
                    pass

            elif node_type is ast.Name or node_type is ast.Attribute:
                # A function can be referenced without being called by name: bound to a local
                # (``f = mod.func``), wrapped in a handle (``g = wp.grad(f)``), or passed as an
                # argument of a call through such a local (``g(op, x)``). Resolve every closure
                # or global name so the dependency on the function's module is registered, as
                # Adjoint.get_references does for the module hash. Without this, reloading that
                # module would not unload the dependent kernel and a stale executable could be
                # reused.
                if key is None or key in call_funcs:
                    # not a dotted name or a callee that the branch above resolved
                    continue
                root, _, rest = key.partition(".")
                if root in local_variables or root in arg_names:
                    continue
                try:
                    if node_type is ast.Name:
                        obj = adj.resolve_external_reference(key)
                    else:
                        in_warp = warp_roots.get(root)
                        if in_warp is None:
                            in_warp = warp_roots[root] = adj.resolve_external_reference(root) is warp
                        if in_warp and "." not in rest:
                            # most dotted names are built-ins and types of the Warp namespace
                            obj = getattr(warp, rest, None)
                        else:
                            obj, path = adj.resolve_static_expression(node, eval_types=False)
                            if isinstance(obj, types.ModuleType) and obj is adj.resolve_path(path[:-1]):
                                # the lookup stopped at a module that lacks the last name
                                add_ref_to_python_module(obj)
                    if isinstance(obj, GradWrapper):
                        obj = obj.func
                    if isinstance(obj, Function) and obj.module is not None:
                        add_ref(obj.module)
                except Exception:
                    # as above: the name may not be defined yet
                    pass

        # scan for structs
        for arg in adj.args:
            if isinstance(arg.type, warp._src.codegen.Struct) and arg.type.module is not None:
                add_ref(arg.type.module)

    def _look_up_names(self, kernels, *, check_bindings: bool = False) -> None:
        """Look up every name referenced by ``kernels`` and by the functions they call.

        A lookup can run code, such as the import behind a package's lazy attribute, and that
        code can wait for ``_codegen_lock``, as the declaration of a ``module="unique"`` kernel
        does. A thread that looked such a name up while holding that lock would deadlock with
        the one that imports. So the first lookup of each name runs here, before the hash takes
        the lock, once per function. Nothing found here is kept: the hash looks every name up
        again.

        This visits the functions that :class:`ModuleHasher` hashes. It declares nothing: unlike
        the hash, it doesn't resolve calls, only the names in them.
        """
        stack = []
        for kernel in kernels:
            # the hash scans a generic kernel for its dependencies, and hashes its overloads
            stack.append(kernel.adj)
            stack.extend(overload.adj for overload in kernel.overloads.values())

        # Marked only once every function reachable from them is done too, so that another
        # thread never skips a function whose callees are still being looked up here.
        visited = set()
        followed = set()  # the functions whose overloads were added to the stack
        while stack:
            adj = stack.pop()
            if adj._names_looked_up or adj in visited:
                continue
            visited.add(adj)
            try:
                syntax = adj.syntax(check_bindings=check_bindings)
            except Exception:
                # a source that can't be parsed raises from the hash
                continue

            names = syntax.external_names
            if names is None:
                # Kept with the syntax, which the adjoints of one source share: a factory declares
                # the same kernel many times. The function that a call runs, and those it takes
                # as arguments, are among the names, so the calls themselves are left out.
                local_variables = syntax.assigned_name_ids
                arg_names = adj.arg_types
                names = []
                for node, key in syntax.references:
                    if key is None or type(node) is ast.Call:
                        continue
                    root, _, rest = key.partition(".")
                    if root not in local_variables and root not in arg_names:
                        names.append((node, key, root, rest))
                names = syntax.external_names = tuple(names)

            warp_roots = {}  # per root name of a dotted path, whether it is the Warp namespace
            found = [*adj.resolved_static_expressions.values()]
            for node, key, root, rest in names:
                try:
                    if not rest:
                        found.append(adj.resolve_external_reference(key))
                    else:
                        in_warp = warp_roots.get(root)
                        if in_warp is None:
                            in_warp = warp_roots[root] = adj.resolve_external_reference(root) is warp
                        if not in_warp or "." in rest:
                            # a name of the Warp namespace runs no code of the user's
                            found.append(adj.resolve_static_expression(node, eval_types=False)[0])
                except Exception:
                    # the name may not be defined yet
                    pass

            while found:
                obj = found.pop()
                func = obj.func if isinstance(obj, GradWrapper) else obj
                if not isinstance(func, Function) or func.is_builtin() or func in followed:
                    continue
                followed.add(func)
                for overload in (func.user_overloads | func.user_templates).values():
                    if overload.generic_parent is not None:
                        # an instance of a generic function: the hash covers the generic one
                        continue
                    stack.append(overload.adj)
                    # a parameter's default can be a function, which a call that omits it runs
                    found.extend(overload.defaults.values())
                    if overload.custom_grad_func:
                        stack.append(overload.custom_grad_func.adj)
                    if overload.custom_replay_func:
                        stack.append(overload.custom_replay_func.adj)

        for adj in visited:
            adj._names_looked_up = True

    def _get_unique_declaration_hash(self, kernel):
        """Choose whether a unique declaration can reuse a registered kernel.

        A missing binding needs a private module. An implicit builtin lookup can
        share within the same Python globals, but its artifact key must wait for
        the build. Fully bound declarations use the content hash directly.
        """
        # the module was created for this declaration: it holds no other kernel
        self._look_up_names((kernel,), check_bindings=True)

        with _codegen_lock:
            block_dim = self.options["block_dim"]
            options = self.resolve_options(warp.config, block_dim=block_dim)
            hasher = ModuleHasher(self._get_live_kernels(), options, check_bindings=True)
            module_hash = hasher.hash_unique_declaration(kernel)
            if hasher.needs_private_declaration or kernel.adj.has_unresolved_static_expressions:
                self._late_unique_key = kernel.key
                return None
            if hasher.fallbacks:
                self._builtin_fallbacks = hasher.fallbacks
                self._late_unique_key = kernel.key
                return module_hash
            self.hashers[block_dim] = hasher
            self.resolved_options[block_dim] = options
            return module_hash

    def hash_module(self) -> bytes:
        """Get the hash of the module for the current block_dim.

        This function always creates a new ``ModuleHasher`` and computes the hash.
        """
        self._look_up_names(self._get_live_kernels())

        with _codegen_lock:
            block_dim = self.options["block_dim"]
            if self._late_unique_key is not None:
                self.hashers.pop(block_dim, None)
                return self.get_module_hash(block_dim)

            hasher, options = self._create_hasher()
            self.hashers[block_dim] = hasher
            self.resolved_options[block_dim] = options
            return hasher.get_hash()

    def _create_hasher(self, block_dim: int | None = None) -> tuple[ModuleHasher, dict]:
        """Hash the module's kernels for a block_dim variant, and return the hasher with its options.

        A lookup made while hashing can run code that declares kernels or functions, as a package's
        lazy attribute does: in this module, which the hash then misses, or in another one, after
        the hash folded in what that one declared before. So hash again when any module changed
        meanwhile. A lookup that declares something on every access never settles, so the last of
        a few attempts stands.
        """
        for _ in range(3):
            modification_count = _modification_count
            options = self.resolve_options(warp.config, block_dim=block_dim)
            hasher = ModuleHasher(self._get_live_kernels(), options)
            if _modification_count == modification_count:
                break
        return hasher, options

    def get_module_hash(self, block_dim: int | None = None) -> bytes:
        """Get the hash of the module for a block_dim variant.

        If ``block_dim`` is ``None``, use the module-level default. If the
        variant hash has not been computed yet, compute and cache it.
        """
        if block_dim is None:
            block_dim = self.options["block_dim"]

        if block_dim not in self.hashers:
            self._look_up_names(self._get_live_kernels())

        with _codegen_lock:
            if block_dim in self.hashers and not self.has_unresolved_static_expressions:
                return self.hashers[block_dim].get_hash()

            options = self.resolve_options(warp.config, block_dim=block_dim)
            # If all implicit builtins still resolve as at declaration, ordinary
            # hashing suffices. A shadowing definition introduces a late dependency.
            needs_validation = self._late_unique_key is not None and (
                not self._builtin_fallbacks
                or any(name in namespace for namespace, names in self._builtin_fallbacks for name in names)
            )
            if needs_validation or self.has_unresolved_static_expressions:
                builder = ModuleBuilder(self, options | {"output_arch": None})
                if self._late_unique_key is not None:
                    # Registration could not see these dependencies before the helper was defined.
                    owners = {func.module for func in builder.functions}
                    owners.update(struct.module for struct in builder.structs)
                    for owner in owners:
                        if owner is not None and owner is not self:
                            self.references.add(owner)
                            owner.dependents.add(self)
                self.has_unresolved_static_expressions = False

            hasher, options = self._create_hasher(block_dim)
            self.hashers[block_dim] = hasher
            self.resolved_options[block_dim] = options
            return hasher.get_hash()

    def _cache_kernel_tid_extent_limit(self, kernel: Kernel, block_dim: int) -> None:
        """Cache exact ``wp.tid()`` metadata from the kernel's latest build."""
        limit = warp._src.codegen._TID_MAX_EXTENT if kernel.adj.uses_tid else None
        self._tid_extent_limits[(block_dim, kernel.hash)] = limit

    @synchronized(_codegen_lock)
    def _get_kernel_tid_extent_limit(self, kernel: Kernel, block_dim: int | None = None) -> int | None:
        """Return exact ``wp.tid()`` metadata for a module variant.

        Held under ``_codegen_lock`` so another variant cannot rebuild the shared
        kernel adjoint between ``kernel.adj.build()`` and caching its
        ``uses_tid`` result.
        """
        if block_dim is None:
            block_dim = self.options["block_dim"]

        self.get_module_hash(block_dim)
        kernel.hash = self.hashers[block_dim].kernel_hashes[kernel]
        cache_key = (block_dim, kernel.hash)

        if cache_key not in self._tid_extent_limits:
            builder_options = self.resolved_options[block_dim] | {"output_arch": None}
            kernel.adj.build(None, builder_options)
            self._cache_kernel_tid_extent_limit(kernel, block_dim)

        return self._tid_extent_limits[cache_key]

    def _snapshot_deterministic_metadata(
        self, block_dim: int, options: dict, rebuild: bool
    ) -> dict[str, DeterministicMeta]:
        """Capture per-kernel launch metadata for the module variant being loaded, keyed by mangled name.

        ``rebuild`` is False after a fresh compile, which already built the
        adjoints with these options; ``output_arch=None`` avoids firing tile LTO.
        """
        if options.get("deterministic") == warp.config.DeterministicMode.NOT_GUARANTEED:
            return {}

        hasher = self.hashers.get(block_dim)
        if hasher is None:
            return {}

        builder_options = options | {"output_arch": None}
        snapshot = {}
        with _codegen_lock:
            for kernel_hash, kernel in hasher.unique_kernels.items():
                if rebuild:
                    kernel.adj.build(None, builder_options)
                snapshot[kernel.get_mangled_name(kernel_hash=kernel_hash)] = kernel.adj.det_meta
        return snapshot

    def _use_ptx(self, device) -> bool:
        return device.get_cuda_output_format(self.options.get("cuda_output")) == "ptx"

    def get_module_identifier(self, block_dim: int | None = None) -> str:
        """Get an abbreviated module name to use for directories and files in the cache.

        Depending on the setting of the ``"strip_hash"`` option for this module,
        the module identifier might include a content-dependent hash as a suffix.
        """
        if self._late_unique_key is not None:
            # The resolved build identifies this unique module even when its symbols are stripped.
            module_hash = self.get_module_hash(block_dim)
            return f"wp_{self._late_unique_key}_late_{module_hash.hex()[:16]}"
        if self.options["strip_hash"]:
            return f"wp_{self.name}"
        return f"wp_{self.name}_{self.get_module_hash(block_dim).hex()[:7]}"

    def _get_compile_arch(self, device: Device | None = None) -> int | None:
        if device is None:
            device = runtime.get_device()

        return device.get_cuda_compile_arch()

    def _get_compile_output_name(
        self,
        device: Device | None,
        output_arch: int | None = None,
        arch_suffix: str = "",
        use_ptx: bool | None = None,
        block_dim: int | None = None,
    ) -> str:
        """Get the filename to use for the compiled module binary.

        This is only the filename, e.g. ``wp___main___0340cd1.sm86.ptx`` or
        ``wp___main___0340cd1.sm90a.cubin`` when an arch suffix is active.
        It should be used to form a path.

        For CPU targets, a short hash of the LLVM version and target triple is
        included in the filename. When compiling with ``-march=native``, the hash
        also includes the host CPU's ISA features (e.g.
        ``wp___main___0340cd1.cpu1a2b3c4d.o``).
        This distinguishes incompatible CPU objects without affecting the shared
        module directory and its CUDA caches.
        """
        module_name_short = self.get_module_identifier(block_dim=block_dim)

        if device and device.is_cpu:
            resolved_flags = _resolve_cpu_compiler_flags(
                self.options["cpu_compiler_flags"], warp.config.cpu_compiler_flags
            )
            cpu_target_hash = _get_cpu_target_hash(resolved_flags)
            if cpu_target_hash:
                return f"{module_name_short}.cpu{cpu_target_hash}.o"
            return f"{module_name_short}.o"

        # For CUDA compilation, we must have an architecture.
        final_arch = output_arch
        if final_arch is None:
            if device:
                # Infer the architecture from the device
                final_arch = self._get_compile_arch(device)
            else:
                raise ValueError(
                    "Either 'device' or 'output_arch' must be provided to determine compilation architecture"
                )

        # Determine if we should compile to PTX or CUBIN
        if use_ptx is None:
            if device:
                use_ptx = self._use_ptx(device)
            else:
                init()
                use_ptx = final_arch not in runtime.nvrtc_supported_archs

        # Resolve the arch suffix if the caller passed an empty string
        if not arch_suffix:
            if device:
                arch_suffix = device._get_cuda_arch_suffix(final_arch)
            else:
                arch_suffix = ""

        if use_ptx:
            output_name = f"{module_name_short}.sm{final_arch}{arch_suffix}.ptx"
        else:
            output_name = f"{module_name_short}.sm{final_arch}{arch_suffix}.cubin"

        return output_name

    def _get_meta_name(self, block_dim: int | None = None) -> str:
        """Get the filename to use for the module metadata file.

        This is only the filename. It should be used to form a path.
        """
        return f"{self.get_module_identifier(block_dim=block_dim)}.meta"

    def _snapshot_cuda_compile_artifact(self, binary_path: str, output_arch: int, options: dict) -> dict:
        """Retain source identity and resolved options without reading generated CUDA source."""
        module_name = self.get_module_identifier(block_dim=options["block_dim"])
        output_name = os.path.basename(binary_path)
        variant = re.fullmatch(rf"{re.escape(module_name)}\.sm{output_arch}(a|f)?\.(ptx|cubin)", output_name)
        source_path = os.path.join(os.path.dirname(binary_path), module_name + ".cu")
        try:
            source_stat = _apic_source_identity(os.stat(source_path))
        except OSError:
            source_stat = None

        fallback_reason = "available"
        if options["strip_hash"] or self.options["strip_hash"] or variant is None:
            # Unhashed or arbitrary binaries may have been built from different
            # source/options before this load. Current options cannot verify them.
            # The live option names the binary, so check it as well as the frozen one.
            fallback_reason = "unverified_binary"
        elif options["extra_cuda_include_dirs"]:
            fallback_reason = "external_includes"
        elif options["llvm_cuda"]:
            fallback_reason = "llvm_cuda"

        return {
            "source_path": source_path,
            "source_stat": source_stat,
            "source_filename": os.path.splitext(output_name)[0] + ".cu",
            "arch_suffix": (variant.group(1) or "") if variant else "",
            "fallback_reason": fallback_reason,
            "recipe": {
                "debug": options["mode"] == "debug",
                "optimization_level": options["optimization_level"] if options["optimization_level"] is not None else 3,
                "verify_fp": options["verify_fp"],
                "fast_math": options["fast_math"],
                "fuse_fp": options["fuse_fp"],
                "lineinfo": options["lineinfo"],
            },
        }

    @staticmethod
    def _write_meta(output_meta_path: str | os.PathLike, meta: dict) -> None:
        """Write deterministic module metadata."""
        with open(output_meta_path, "w") as meta_file:
            json.dump(meta, meta_file, sort_keys=True)

    def _record_build_failure(self, device, is_cpu: bool, active_block_dim: int, error: Exception) -> None:
        """Record the error that failed this module's build for a device variant."""
        if is_cpu:
            self.failed_builds[(None, active_block_dim)] = error
        elif device:
            self.failed_builds[(device.context, active_block_dim)] = error

    @synchronized(_codegen_lock)
    def _run_codegen(self, options: dict, is_cpu: bool) -> tuple[str, str, dict, list, list]:
        """Run the Python-side codegen window.

        Returns ``(source, ext, meta, ltoirs, fatbins)``: the emitted C++/CUDA
        source, its file extension, the metadata dict, and snapshots of the
        builder's LTO-IR and fatbin collections.

        Held under ``_codegen_lock`` so concurrent ``Module._compile`` callers
        cannot interleave ``adj.build`` writes and ``codegen()`` reads on a
        shared ``@wp.func``'s Adjoint state. The expensive NVRTC / NVCC /
        Clang invocation runs after this returns, so N modules still compile
        in parallel -- only the cheap codegen window serialises.
        """
        builder = ModuleBuilder(
            self,
            options,
            hasher=self.hashers.get(options["block_dim"], None),
            target="cpu" if is_cpu else "cuda",
        )
        if is_cpu:
            ext = "cpp"
            source = builder.codegen("cpu")
        else:
            ext = "cu"
            source = builder.codegen("cuda")
        meta = builder.build_meta()
        ltoirs, fatbins = builder.get_link_inputs()
        return source, ext, meta, ltoirs, fatbins

    def _compile(
        self,
        device: Device | None = None,
        output_dir: str | os.PathLike | None = None,
        output_name: str | None = None,
        output_arch: int | None = None,
        use_ptx: bool | None = None,
        options: dict | None = None,
    ) -> bool:
        """Compile this module for a specific device.

        Note that this function only generates and compiles code. The resulting
        binary is not loaded into the runtime.

        Args:
            device: The device to compile the module for.
            output_dir: The directory to write the compiled module to.
            output_name: The name of the compiled module binary file.
            output_arch: The architecture to compile the module for.
            use_ptx: Whether to compile to PTX instead of CUBIN. If ``None``,
                auto-determined from the device and architecture.
            options: Resolved module options dict. If ``None``, resolved from
                current config.

        Returns:
            ``True`` if compilation was performed, ``False`` if a cached
            binary already exists and compilation was skipped.
        """
        if options is None:
            options = self.resolve_options(warp.config)
            # Output names come from the cached hash of this variant. If the
            # configuration changed after hashing, rehash so the artifact name
            # describes the options this compile uses; APIC source fallback
            # relies on a hashed name identifying its compile options.
            with _codegen_lock:
                cached_options = self.resolved_options.get(options["block_dim"])
                if cached_options is not None and cached_options != options:
                    self.mark_modified()

        if output_arch is None:
            output_arch = self._get_compile_arch(device)  # Will remain at None if device is CPU

        # output_arch is None for CPU targets, set to a SM architecture for CUDA
        is_cpu = output_arch is None

        options = options | {"output_arch": output_arch}

        # Reject cluster_dim > 1 when the compile target drops the cluster
        # attribute (status == "dropped"); see _cluster_dim_target_status.
        if not is_cpu and output_arch < 90:
            device_arch = device.arch if device is not None else None
            if _cluster_dim_target_status(device_arch, output_arch) == "dropped":
                # Validate the same live unique-kernel set that codegen emits.
                # self.kernels keeps only the latest kernel per key, so a kernel
                # redefined with the same key can leave an older *live* clustered
                # kernel that still generates WP_CLUSTER_DIMS yet would be missed
                # by self.kernels.values().
                cluster_hasher = ModuleHasher(self._get_live_kernels(), options)
                for kernel in cluster_hasher.get_unique_kernels():
                    cluster_dim = _get_kernel_cluster_dim(kernel)
                    if cluster_dim > 1:
                        target = "this ahead-of-time compile" if device is None else device.alias
                        raise RuntimeError(
                            f"Kernel {kernel.key!r} requests cluster_dim={cluster_dim}, but {target} is "
                            f"compiling for sm_{output_arch}, where thread block clusters are unavailable and "
                            f"the cluster attribute is dropped. Compile for sm_90 or higher (raise "
                            f"warp.config.ptx_target_arch to >= 90, target a cluster-capable arch, or build "
                            f"CUBIN for a cluster-capable device) to use clustering, or remove cluster_dim."
                        )

        # ``options`` is the resolved dict for the active block_dim variant
        # (set by ``Module.load`` via ``resolve_options(block_dim=...)``). Use
        # it for every cache-path lookup below so the .meta filename and
        # module dir line up with the variant being compiled -- not the
        # module-level default in ``self.options["block_dim"]``.
        active_block_dim = options["block_dim"]

        # Resolve the arch suffix once for both the output filename and the build call
        if not is_cpu:
            init()
            arch_suffix = _validate_cuda_arch_suffix(
                output_arch,
                device_arch=device.arch if device else output_arch,
                toolkit_version=runtime.toolkit_version,
                device_name=device.alias if device else None,
            )
        else:
            arch_suffix = ""

        if output_name is None:
            output_name = self._get_compile_output_name(
                device, output_arch, arch_suffix, use_ptx, block_dim=active_block_dim
            )

        # Resolve output directory early so we can check for cached binaries
        module_name_short = self.get_module_identifier(block_dim=active_block_dim)

        if output_dir is None:
            output_dir = os.path.join(warp.config.kernel_cache_dir, f"{module_name_short}")
        else:
            output_dir = os.fspath(output_dir)

        # Skip compilation if the binary and metadata are already cached
        # (forced rebuild when verifying autograd array access)
        if (
            warp.config.cache_kernels
            and not options.get("verify_autograd_array_access", False)
            and os.path.exists(os.path.join(output_dir, output_name))
            and os.path.exists(os.path.join(output_dir, self._get_meta_name(block_dim=active_block_dim)))
        ):
            return False

        # Python codegen window -- runs serialised under ``_codegen_lock``
        # inside ``_run_codegen``. Snapshots all builder state needed by
        # the native compile below, so the native step (the dominant cost)
        # runs unlocked and parallelises across N modules.
        #
        # A kernel that fails here fails the module, exactly as a native
        # compile error does. The module is the compilation unit, so a
        # successful build has to mean every kernel in it built; dropping the
        # failing kernel and continuing would leave the module claiming
        # kernels its binary does not contain.
        try:
            source_str, source_code_ext, meta, ltoir_values, fatbin_values = self._run_codegen(options, is_cpu)
        except Exception as e:
            self._record_build_failure(device, is_cpu, active_block_dim, e)
            raise

        meta_path = os.path.join(output_dir, self._get_meta_name(block_dim=active_block_dim))

        build_dir = os.path.normpath(output_dir) + f"_p{os.getpid()}_t{threading.get_ident()}"

        # dir may exist from previous attempts / runs / archs
        Path(build_dir).mkdir(parents=True, exist_ok=True)

        mode = options["mode"]
        opt = options["optimization_level"]
        if opt is None:
            # Default to O2 for CPU, O3 for CUDA
            opt = 2 if is_cpu else 3

        if opt != 3 and not is_cpu and runtime.toolkit_version is not None and runtime.toolkit_version < (12, 9):
            log_warning("Optimization level other than 3 has no effect on CUDA versions prior to 12.9.", once=True)

        if (
            opt == 0
            and not is_cpu
            and not options["llvm_cuda"]
            and runtime.toolkit_version is not None
            and runtime.toolkit_version >= (13, 1)
        ):
            log_warning(
                "CUDA Toolkit 13.1 and newer have an NVRTC compiler issue that makes Warp optimization level 0 "
                "unsafe; using optimization level 1 instead.",
                once=True,
            )

        # Keep the documented architecture-neutral source filename used by AOT
        # workflows. APIC reads this file only when source fallback is requested.
        source_code_path = os.path.join(build_dir, f"{module_name_short}.{source_code_ext}")
        try:
            with open(source_code_path, "w", encoding="utf-8") as source_file:
                source_file.write(source_str)
        except FileNotFoundError as e:
            # Same reasoning as the native build below: record whichever error the caller
            # sees, so a module that could not write its source replays that on later launches.
            try:
                _check_and_raise_long_path_error(e)
            except Exception as reported:
                self._record_build_failure(device, is_cpu, active_block_dim, reported)
                raise

        output_path = os.path.join(build_dir, output_name)

        try:
            if is_cpu:
                # build object code
                with warp.ScopedTimer("Compile x86", active=warp.config.log_level <= warp.LOG_DEBUG):
                    warp._src.build.build_cpu(
                        output_path,
                        source_code_path,
                        mode=mode,
                        fast_math=options["fast_math"],
                        verify_fp=options["verify_fp"],
                        fuse_fp=options["fuse_fp"],
                        extra_flags=options["cpu_compiler_flags"],
                        optimization_level=opt,
                        verbose=warp.config.log_level <= warp.LOG_DEBUG,
                        use_precompiled_headers=options["use_precompiled_headers"],
                        pch_dir=runtime.get_clang_pch_dir() if options["use_precompiled_headers"] else None,
                        block_dim=options["block_dim"],
                        enable_tiles_in_stack_memory=options["enable_tiles_in_stack_memory"],
                        extra_include_dirs=options["extra_cpu_include_dirs"],
                    )
            else:
                # generate PTX or CUBIN
                with warp.ScopedTimer(
                    f"Compile CUDA (arch={options['output_arch']}{arch_suffix}, mode={mode}, block_dim={options['block_dim']})",
                    active=warp.config.log_level <= warp.LOG_DEBUG,
                ):
                    warp._src.build.build_cuda(
                        source_code_path,
                        options["output_arch"],
                        output_path,
                        config=mode,
                        optimization_level=opt,
                        verify_fp=options["verify_fp"],
                        fast_math=options["fast_math"],
                        fuse_fp=options["fuse_fp"],
                        lineinfo=options["lineinfo"],
                        compile_time_trace=options["compile_time_trace"],
                        ltoirs=ltoir_values,
                        fatbins=fatbin_values,
                        arch_suffix=arch_suffix,
                        pch_dir=runtime.get_nvrtc_pch_dir(),
                        llvm_cuda=options["llvm_cuda"],
                        use_precompiled_headers=options["use_precompiled_headers"],
                        extra_include_dirs=options["extra_cuda_include_dirs"],
                    )

        except Exception as e:
            # ``_check_and_raise_long_path_error`` always raises, either ``e`` itself or a
            # clearer error naming the Windows path limit. Catch whichever it raises so the
            # module records the error the caller actually sees; letting it escape from here
            # would leave the failure unrecorded and rebuild the module on every later launch.
            if isinstance(e, FileNotFoundError):
                try:
                    _check_and_raise_long_path_error(e)
                except Exception as reported:
                    self._record_build_failure(device, is_cpu, active_block_dim, reported)
                    raise

            self._record_build_failure(device, is_cpu, active_block_dim, e)

            raise (e)

        # ------------------------------------------------------------
        # write meta data (already produced by ``_run_codegen`` above)

        output_meta_path = os.path.join(build_dir, self._get_meta_name(block_dim=active_block_dim))

        self._write_meta(output_meta_path, meta)

        # -----------------------------------------------------------
        # update cache

        # try to move process outputs to cache
        warp._src.build.safe_rename(build_dir, output_dir)

        if os.path.exists(output_dir):
            # final object binary path
            binary_path = os.path.join(output_dir, output_name)

            if not os.path.exists(binary_path) or self.options["strip_hash"]:
                # copy our output file to the destination module
                # this is necessary in case different processes
                # have different GPU architectures / devices
                try:
                    os.replace(output_path, binary_path)
                except OSError:
                    # another process likely updated the module dir first
                    pass

            if not os.path.exists(meta_path) or self.options["strip_hash"]:
                # copy our output file to the destination module
                # this is necessary in case different processes
                # have different GPU architectures / devices
                try:
                    os.replace(output_meta_path, meta_path)
                except OSError:
                    # another process likely updated the module dir first
                    pass

            try:
                final_source_path = os.path.join(output_dir, os.path.basename(source_code_path))
                if not os.path.exists(final_source_path) or self.options["strip_hash"]:
                    os.replace(source_code_path, final_source_path)
            except OSError:
                # another process likely updated the module dir first
                pass
            except Exception as e:
                # We don't need source_code_path to be copied successfully to proceed, so warn and keep running
                log_warning(f"Exception when renaming {source_code_path}: {e}")

            # clean up build_dir used for this process regardless
            shutil.rmtree(build_dir, ignore_errors=True)

        return True

    def load(
        self,
        device,
        block_dim: int | None = None,
        binary_path: os.PathLike | None = None,
        output_arch: int | None = None,
        meta_path: os.PathLike | None = None,
    ) -> ModuleExec | None:
        device = runtime.get_device(device)

        # Resolve the active block_dim without mutating self.options.
        # Module.options["block_dim"] is the documented per-module default
        # (settable via wp.set_module_options); per-load variants flow
        # through active_block_dim and are stored on ModuleExec, so a CPU
        # launch's block_dim=1 override cannot retarget later CUDA preloads.
        active_block_dim = block_dim if block_dim is not None else self.options["block_dim"]

        # check if executable module is already loaded and not stale
        exec = self.execs.get((device.context, active_block_dim))
        if exec is not None:
            current_hash = self.get_module_hash(active_block_dim)
            if exec.module_hash == current_hash or (self.options["strip_hash"] and self._late_unique_key is None):
                return exec
            # else: Hash mismatch means module changed, need to recompile
            if warp.config.log_level <= warp.LOG_DEBUG:
                old_str = exec.module_hash.hex()[:8] if exec.module_hash else "None"
                new_str = current_hash.hex()[:8] if current_hash else "None"
                log_debug(f"[Module.load] Module hash changed, recompiling: {self.name} ({old_str} -> {new_str})")

        # An unspecialized generic kernel contributes no code to a preload.
        if self._late_unique_key is not None and not any(
            not kernel.is_generic or kernel.overloads for kernel in self._get_live_kernels()
        ):
            return None

        # A module that failed to build reports that failure for every kernel in it,
        # until mark_modified() clears the record and lets the module build again.
        build_error = self.failed_builds.get((device.context, active_block_dim))
        if build_error is not None:
            _raise_recorded_build_error(build_error)

        module_hash = self.get_module_hash(active_block_dim)
        options = self.resolved_options[active_block_dim]

        # use a unique module path using the module short hash
        module_name_short = self.get_module_identifier(active_block_dim)

        module_load_timer_name = (
            f"Module {self.name} {module_hash.hex()[:7]} load on device '{device}'"
            if self.options["strip_hash"] is False
            else f"Module {self.name} load on device '{device}'"
        )
        module_load_diagnostics = (
            f"device='{device}', block_dim={active_block_dim}, module_hash={module_hash.hex()[:7]}"
        )

        if warp.config.log_level <= warp.LOG_DEBUG:
            module_load_timer_name += f" (block_dim={active_block_dim})"

        with warp.ScopedTimer(
            module_load_timer_name,
            active=warp.config.log_level <= warp.LOG_INFO,
        ) as module_load_timer:
            # -----------------------------------------------------------
            # Determine binary path and build if necessary

            compiled = False
            if binary_path:
                # We will never re-codegen or re-compile in this situation
                # The expected files must already exist
                binary_path = os.fspath(binary_path)

                if device.is_cuda and output_arch is None:
                    raise ValueError("'output_arch' must be provided if a 'binary_path' is provided")

                if meta_path is None:
                    raise ValueError("'meta_path' must be provided if a 'binary_path' is provided")

                if not os.path.exists(binary_path):
                    module_load_timer.extra_msg = " (error)"
                    raise FileNotFoundError(f"Binary file {binary_path} does not exist")
                else:
                    module_load_timer.extra_msg = " (cached)"
            else:
                output_name = self._get_compile_output_name(device, block_dim=active_block_dim)
                output_arch = self._get_compile_arch(device)

                module_dir = os.path.join(warp.config.kernel_cache_dir, module_name_short)
                meta_path = os.path.join(module_dir, self._get_meta_name(block_dim=active_block_dim))
                binary_path = os.path.join(module_dir, output_name)

                try:
                    compiled = self._compile(device, module_dir, output_name, output_arch, options=options)
                except Exception as e:
                    module_load_timer.extra_msg = " (error)"
                    raise e

                module_load_timer.extra_msg = " (compiled)" if compiled else " (cached)"

            det_launch_meta_map = self._snapshot_deterministic_metadata(active_block_dim, options, rebuild=not compiled)

            # -----------------------------------------------------------
            # Load CPU or CUDA binary

            if os.path.exists(meta_path):
                with open(meta_path) as meta_file:
                    meta = json.load(meta_file)
            else:
                raise FileNotFoundError(f"Module metadata file {meta_path} was not found in the cache")

            cuda_compile_artifact = None
            if device.is_cuda:
                cuda_compile_artifact = self._snapshot_cuda_compile_artifact(binary_path, output_arch, options)

            if device.is_cpu:
                # A loaded executable can outlive its module and its registry entry.
                module_handle = f"wp_{self.name}_{next(_cpu_exec_ids)}"
                if (
                    runtime.llvm.wp_load_obj(
                        binary_path.encode("utf-8"),
                        module_handle.encode("utf-8"),
                        warp.config.legacy_cpu_linker,
                    )
                    != 0
                ):
                    raise Exception(f"Failed to load CPU module '{self.name}' ({module_load_diagnostics})")
                module_exec = ModuleExec(
                    module_handle,
                    module_hash,
                    device,
                    meta,
                    active_block_dim,
                    output_arch,
                    det_launch_meta_map,
                    self.hashers[active_block_dim].kernel_hashes,
                    binary_path=binary_path,
                )
                self.execs[(None, active_block_dim)] = module_exec

            elif device.is_cuda:
                cuda_module = warp._src.build.load_cuda(binary_path, device)
                if cuda_module is not None:
                    module_exec = ModuleExec(
                        cuda_module,
                        module_hash,
                        device,
                        meta,
                        active_block_dim,
                        output_arch,
                        det_launch_meta_map,
                        self.hashers[active_block_dim].kernel_hashes,
                        binary_path=binary_path,
                        cuda_compile_artifact=cuda_compile_artifact,
                    )
                    self.execs[(device.context, active_block_dim)] = module_exec
                else:
                    module_load_timer.extra_msg = " (error)"
                    raise Exception(f"Failed to load CUDA module '{self.name}' ({module_load_diagnostics})")

        return module_exec

    def unload(self):
        # force rehashing on next load
        self.mark_modified()

        # clear loaded modules
        self.execs = {}

    def _set_strip_hash(self, value: bool) -> None:
        if self.options["strip_hash"] == value:
            return

        # Loaded kernel symbols depend on this option, so discard stale executables.
        self.options["strip_hash"] = value
        for kernel in self._get_live_kernels():
            kernel._mangled_name = None
            for overload in kernel.overloads.values():
                overload._mangled_name = None
        self.unload()

    def mark_modified(self):
        global _modification_count
        _modification_count += 1

        # clear hash data
        self.hashers = {}
        self.resolved_options = {}
        self._tid_extent_limits = {}

        # clear build failures
        self.failed_builds = {}

    # lookup kernel entry points based on name, called after compilation / module load
    def get_kernel_hooks(self, kernel, device: Device) -> KernelHooks:
        module_exec = self.execs.get((device.context, self.options["block_dim"]))
        if module_exec is not None:
            if warp.config.log_level <= warp.LOG_DEBUG:
                kernel_hash_str = kernel.hash.hex()[:8] if kernel.hash else "None"
                log_debug(f"[Module.get_kernel_hooks] Looking up kernel: {kernel.key} (hash: {kernel_hash_str})")
            return module_exec.get_kernel_hooks(kernel)
        else:
            raise RuntimeError(f"Module is not loaded on device {device}")


# -------------------------------------------
# execution context


@runtime_checkable
class Allocator(Protocol):
    """Protocol for custom memory allocators.

    Any object with ``allocate`` and ``deallocate`` methods matching
    these signatures can be used as a Warp allocator. Allocators with a fixed
    allocation memory class may expose a ``memory_kind`` attribute.
    """

    def allocate(self, size_in_bytes: int) -> int:
        """Allocate memory and return a device pointer as an ``int``."""
        ...

    def deallocate(self, ptr: int, size_in_bytes: int) -> None:
        """Free previously allocated memory."""
        ...


class _ArrayAccessStatus(enum.Enum):
    ACCESSIBLE = enum.auto()
    INACCESSIBLE = enum.auto()
    UNKNOWN = enum.auto()


class MemoryKind(enum.IntEnum):
    """Observed memory kind backing a Warp array.

    This describes the memory class reported by Warp and CUDA pointer
    attributes. It does not describe current physical residency, migration
    state, synchronization state, or whether a specific device can access the
    array. Use :func:`can_access` for access checks.
    """

    # Values must match wp_memory_kind in warp/native/warp.h.
    UNKNOWN = 0
    """Memory kind that Warp cannot classify."""

    HOST = 1
    """Default host memory."""

    PINNED = 2
    """Pinned or CUDA-registered host memory."""

    CUDA_DEVICE = 3
    """CUDA device memory that is not classified as managed or mempool memory."""

    CUDA_MEMPOOL = 4
    """CUDA memory-pool allocation."""

    CUDA_MANAGED = 5
    """CUDA managed-memory allocation."""


_LAUNCH_ARRAY_ACCESS_WARNING_CACHE_SIZE = 1024
_launch_array_access_warnings_seen: collections.OrderedDict[tuple[str, str, str, str], None] = collections.OrderedDict()


def _validate_allocator(allocator):
    if allocator is None:
        return
    # Protocol isinstance only checks attribute presence, not that they are callable —
    # an object with allocate=None or allocate=42 would otherwise pass and fail later
    # in array.__del__ where exceptions are swallowed.
    if (
        not isinstance(allocator, Allocator)
        or not callable(getattr(allocator, "allocate", None))
        or not callable(getattr(allocator, "deallocate", None))
    ):
        raise TypeError(
            f"allocator must implement the Allocator protocol "
            f"(allocate(size_in_bytes) -> int, deallocate(ptr, size_in_bytes) -> None), "
            f"got {type(allocator)!r}"
        )


def _capture_alloc_tag():
    """Walk the Python stack to find the first frame outside the ``warp`` package.

    Returns a compact string like ``"array[vec3f, 1000] : example.py:3 : my_func()"``.

    Uses ``sys._getframe()`` instead of ``inspect.stack()`` to avoid the
    overhead of reading source files and constructing ``FrameInfo`` objects.
    """
    import sys  # noqa: PLC0415

    frame = None
    try:
        frame = sys._getframe(1)
    except ValueError:
        return "(python)"

    array_info = ""
    callsite = get_warp_function_callsite()
    while frame is not None:
        co = frame.f_code
        if not array_info and co.co_name == "__init__" and warp._src.types.is_array(frame.f_locals.get("self")):
            shape = frame.f_locals.get("shape")
            dtype = frame.f_locals.get("dtype")
            if dtype is not None:
                dtype_str = warp._src.types.type_repr(dtype)
                if shape is not None:
                    shape_list = list(shape) if hasattr(shape, "__iter__") else [shape]
                    if len(shape_list) == 1:
                        array_info = f"array[{dtype_str}, {shape_list[0]}]"
                    else:
                        array_info = f"array[{dtype_str}, {tuple(shape_list)}]"
                else:
                    array_info = f"array[{dtype_str}]"

        package = (frame.f_globals.get("__package__") or "").split(".")
        if package[0] != "warp" or (len(package) > 1 and package[1] == "examples"):
            filename, lineno, function = callsite or (co.co_filename, frame.f_lineno, co.co_name)
            parts = []
            if array_info:
                parts.append(array_info)
            parts.append(f"{os.path.basename(filename)}:{lineno}")
            parts.append(f"{function}()")
            return " : ".join(parts)

        frame = frame.f_back

    return "(python)"


def _set_alloc_tag_if_tracking(ptr):
    """Associate a Python call-site tag with a tracked allocation identified by pointer."""
    if runtime.core.wp_alloc_tracker_is_enabled() and ptr:
        try:
            runtime.core.wp_alloc_tracker_set_tag(ptr, _capture_alloc_tag().encode())
        except Exception:
            pass


class CpuDefaultAllocator:
    deallocate_requires_context_guard = False
    memory_kind = MemoryKind.HOST

    def __init__(self, device):
        if not device.is_cpu:
            raise ValueError(f"CpuDefaultAllocator requires a CPU device, got '{device}'")

    def allocate(self, size_in_bytes):
        ptr = runtime.core.wp_alloc_host(size_in_bytes, None)
        if not ptr:
            raise RuntimeError(f"Failed to allocate {size_in_bytes} bytes on device 'cpu'")
        _set_alloc_tag_if_tracking(ptr)
        return ptr

    def deallocate(self, ptr, size_in_bytes):
        runtime.core.wp_free_host(ptr)


class CpuPinnedAllocator:
    deallocate_requires_context_guard = False
    memory_kind = MemoryKind.PINNED

    def __init__(self, device):
        if not device.is_cpu:
            raise ValueError(f"CpuPinnedAllocator requires a CPU device, got '{device}'")
        self.device = device

    def allocate(self, size_in_bytes):
        ptr = runtime.core.wp_alloc_pinned(size_in_bytes, None)
        if not ptr:
            raise RuntimeError(f"Failed to allocate {size_in_bytes} bytes on device '{self.device}'")
        _set_alloc_tag_if_tracking(ptr)
        return ptr

    def deallocate(self, ptr, size_in_bytes):
        runtime.core.wp_free_pinned(ptr)


class CudaDefaultAllocator:
    deallocate_requires_context_guard = True
    memory_kind = MemoryKind.CUDA_DEVICE

    def __init__(self, device):
        if not device.is_cuda:
            raise ValueError(f"CudaDefaultAllocator requires a CUDA device, got '{device}'")
        self.device = device

    def allocate(self, size_in_bytes):
        ptr = runtime.core.wp_alloc_device_default(self.device.context, size_in_bytes, None)
        # If the allocation fails, check if graph capture is active to raise an informative error.
        # We delay the capture check to avoid overhead.
        if not ptr:
            reason = ""
            if self.device.is_capturing:
                if not _is_graph_capture_allocation_supported(self.device):
                    reason = (
                        ":  "
                        f"Failed to allocate memory during graph capture because memory pools are not supported "
                        f"on device '{self.device}'.  Try pre-allocating memory before capture begins."
                    )
                elif not _is_graph_capture_allocation_enabled(self.device):
                    reason = (
                        ":  "
                        f"Failed to allocate memory during graph capture because memory pools are not enabled "
                        f"on device '{self.device}'.  Try calling wp.set_mempool_enabled('{self.device}', True) before capture begins."
                    )
            raise RuntimeError(f"Failed to allocate {size_in_bytes} bytes on device '{self.device}'{reason}")
        _set_alloc_tag_if_tracking(ptr)
        return ptr

    def deallocate(self, ptr, size_in_bytes):
        runtime.core.wp_free_device_default(self.device.context, ptr)


class CudaMempoolAllocator:
    deallocate_requires_context_guard = True
    memory_kind = MemoryKind.CUDA_MEMPOOL

    def __init__(self, device):
        if not device.is_cuda:
            raise ValueError(f"CudaMempoolAllocator requires a CUDA device, got '{device}'")
        if not device.is_mempool_supported:
            raise RuntimeError(f"CudaMempoolAllocator requires memory pool support on CUDA device '{device}'")
        self.device = device

    def allocate(self, size_in_bytes):
        ptr = runtime.core.wp_alloc_device_async(self.device.context, size_in_bytes, WP_CURRENT_STREAM, None)
        if not ptr:
            raise RuntimeError(f"Failed to allocate {size_in_bytes} bytes on device '{self.device}'")
        _set_alloc_tag_if_tracking(ptr)
        return ptr

    def deallocate(self, ptr, size_in_bytes):
        runtime.core.wp_free_device_async(self.device.context, ptr, None)


class CudaManagedAllocator:
    """Allocator that creates CUDA managed-memory arrays.

    The allocator object is not bound to one CUDA device and can be reused
    across devices. Each allocation still happens under a specific CUDA context,
    and that context's device must support CUDA managed memory. Warp pushes the
    target CUDA context before invoking ``allocate()``. Direct calls to
    ``allocate()`` require an active CUDA context.

    Managed allocation uses ``cudaMallocManaged()``. Allocate managed arrays
    before CUDA graph capture begins and reuse the existing arrays inside
    captured work for maximum CUDA compatibility.
    """

    deallocate_requires_context_guard = False
    memory_kind = MemoryKind.CUDA_MANAGED

    def allocate(self, size_in_bytes):
        init()

        context = runtime.core.wp_cuda_context_get_current()
        if not context:
            raise RuntimeError("CudaManagedAllocator.allocate() requires an active CUDA context")

        device = runtime.get_current_cuda_device()
        if not device.is_cuda:
            raise RuntimeError("CudaManagedAllocator requires a current CUDA device")
        if not device.is_managed_memory_supported:
            raise RuntimeError(f"CudaManagedAllocator requires CUDA managed memory support on device '{device}'")

        ptr = runtime.core.wp_alloc_device_managed(context, size_in_bytes, None)
        if not ptr:
            reason = ""
            native_error = runtime.get_error_string()
            if native_error:
                reason = f": {native_error}"
            raise RuntimeError(
                f"Failed to allocate {size_in_bytes} bytes with CudaManagedAllocator on device '{device}'{reason}"
            )

        _set_alloc_tag_if_tracking(ptr)
        return ptr

    def deallocate(self, ptr, size_in_bytes):
        init()

        if not ptr:
            return

        # cudaFree() is valid for cudaMallocManaged() allocations, so managed
        # deallocation can use the same native path as default CUDA allocations.
        runtime.core.wp_free_device_default(None, ptr)


class ContextGuard:
    def __init__(self, device):
        self.device = device

    def __enter__(self):
        if self.device.is_cuda:
            runtime.core.wp_cuda_context_push_current(self.device.context)
        elif is_cuda_driver_initialized():
            self.saved_context = runtime.core.wp_cuda_context_get_current()

    def __exit__(self, exc_type, exc_value, traceback):
        if self.device.is_cuda:
            runtime.core.wp_cuda_context_pop_current()
        elif is_cuda_driver_initialized():
            runtime.core.wp_cuda_context_set_current(self.saved_context)


class Event:
    """A CUDA event that can be recorded onto a stream.

    Events can be used for device-side synchronization, which do not block
    the host thread.
    """

    # event creation flags
    class Flags:
        DEFAULT = 0x0
        BLOCKING_SYNC = 0x1
        DISABLE_TIMING = 0x2
        INTERPROCESS = 0x4

    def __new__(cls, *args, **kwargs):
        """Create a new event instance."""
        instance = super().__new__(cls)
        instance.owner = False
        return instance

    def __init__(
        self, device: DeviceLike = None, cuda_event=None, enable_timing: bool = False, interprocess: bool = False
    ):
        """Initialize the event on a CUDA device.

        Args:
            device: The CUDA device whose streams this event may be recorded onto.
              If ``None``, then the current default device will be used.
            cuda_event: A pointer to a previously allocated CUDA event. If
              `None`, then a new event will be allocated on the associated device.
            enable_timing: If ``True`` this event will record timing data.
              :func:`~warp.get_event_elapsed_time` can be used to measure the
              time between two events created with ``enable_timing=True`` and
              recorded onto streams.
            interprocess: If ``True`` this event may be used as an interprocess event.

        Raises:
            RuntimeError: The event could not be created.
            ValueError: The combination of ``enable_timing=True`` and
                ``interprocess=True`` is not allowed.
        """

        device = get_device(device)
        if not device.is_cuda:
            raise RuntimeError(f"Device {device} is not a CUDA device")

        self.device = device
        self.enable_timing = enable_timing

        if cuda_event is not None:
            self.cuda_event = cuda_event
        else:
            flags = Event.Flags.DEFAULT
            if not enable_timing:
                flags |= Event.Flags.DISABLE_TIMING
            if interprocess:
                if enable_timing:
                    raise ValueError("The combination of 'enable_timing=True' and 'interprocess=True' is not allowed.")
                flags |= Event.Flags.INTERPROCESS

            self.cuda_event = runtime.core.wp_cuda_event_create(device.context, flags)
            if not self.cuda_event:
                raise RuntimeError(f"Failed to create event on device {device}")
            self.owner = True

    def ipc_handle(self) -> bytes:
        """Return a CUDA IPC handle of the event as a 64-byte ``bytes`` object.

        The event must have been created with ``interprocess=True`` in order to
        obtain a valid interprocess handle.

        IPC is currently only supported on Linux.

        Example:
            Create an event and get its IPC handle::

                e1 = wp.Event(interprocess=True)
                event_handle = e1.ipc_handle()

        Raises:
            RuntimeError: Device does not support IPC.
        """

        if self.device.is_ipc_supported is not False:
            # Allocate a buffer for the data (64-element char array)
            ipc_handle_buffer = (ctypes.c_char * 64)()

            warp._src.context.runtime.core.wp_cuda_ipc_get_event_handle(
                self.device.context, self.cuda_event, ipc_handle_buffer
            )

            if ipc_handle_buffer.raw == bytes(64):
                log_warning("IPC event handle appears to be invalid. Was interprocess=True used?")

            return ipc_handle_buffer.raw

        else:
            raise RuntimeError(f"Device {self.device} does not support IPC.")

    @property
    def is_complete(self) -> bool:
        """A boolean indicating whether all work on the stream when the event was recorded has completed.

        This property may not be accessed during a graph capture on any stream.
        """

        result_code = runtime.core.wp_cuda_event_query(self.cuda_event)

        return result_code == 0

    def __del__(self):
        if not self.owner:
            return

        try:
            runtime.core.wp_cuda_event_destroy(self.cuda_event)
        except (TypeError, AttributeError):
            # Suppress TypeError and AttributeError when callables become None during shutdown
            pass


class Stream:
    """CUDA stream wrapper for managing asynchronous GPU operations.

    See also:
        :func:`warp.get_stream`, :func:`warp.set_stream`, :class:`warp.ScopedStream`
    """

    def __new__(cls, *args, **kwargs):
        instance = super().__new__(cls)
        instance.cuda_stream = None
        instance.owner = False
        return instance

    def __init__(self, device: Device | str | None = None, priority: int = 0, **kwargs):
        """Initialize the stream on a device with an optional specified priority.

        Args:
            device: The CUDA device on which this stream will be created.
            priority: An optional integer specifying the requested stream priority.
              Can be -1 (high priority) or 0 (low/default priority).
              Values outside this range will be clamped.
            cuda_stream (int): A optional external stream handle passed as an
              integer. The caller is responsible for ensuring that the external
              stream does not get destroyed while it is referenced by this
              object.

        Raises:
            RuntimeError: If function is called before Warp has completed
              initialization with a ``device`` that is not an instance of
              :class:`~warp._src.context.Device`.
            RuntimeError: ``device`` is not a CUDA Device.
            RuntimeError: The stream could not be created on the device.
            TypeError: The requested stream priority is not an integer.
        """
        # event used internally for synchronization (cached to avoid creating temporary events)
        self._cached_event = None

        # we can't use get_device() if called during init, but we can use an explicit Device arg
        if runtime is not None:
            device = runtime.get_device(device)
        elif not isinstance(device, Device):
            raise RuntimeError(
                "A Device object is required when creating a stream before or during Warp initialization"
            )

        if not device.is_cuda:
            raise RuntimeError(f"Device {device} is not a CUDA device")

        self.device = device

        # we pass cuda_stream through kwargs because cuda_stream=None is actually a valid value (CUDA default stream)
        if "cuda_stream" in kwargs:
            self.cuda_stream = kwargs["cuda_stream"]
            self._is_blocking = None
            device.runtime.core.wp_cuda_stream_register(device.context, self.cuda_stream)
        else:
            if not isinstance(priority, int):
                raise TypeError("Stream priority must be an integer.")
            clamped_priority = max(-1, min(priority, 0))  # Only support two priority levels
            self.cuda_stream = device.runtime.core.wp_cuda_stream_create(device.context, clamped_priority)
            self._is_blocking = True

            if not self.cuda_stream:
                raise RuntimeError(f"Failed to create stream on device {device}")
            self.owner = True

    def __del__(self):
        if not self.cuda_stream:
            return

        try:
            if getattr(self, "_det_accum_pool", None) or getattr(self, "_det_accum_ready_event", None) is not None:
                from warp._src.deterministic import _drain_accum_pool  # noqa: PLC0415

                _drain_accum_pool(self.device, self)
            if self.owner:
                runtime.core.wp_cuda_stream_destroy(self.device.context, self.cuda_stream)
            else:
                runtime.core.wp_cuda_stream_unregister(self.device.context, self.cuda_stream)
        except (TypeError, AttributeError, ImportError):
            # Suppress errors when modules or callables become None during shutdown
            pass

    def __cuda_stream__(self):
        # CUDA Stream Protocol: https://nvidia.github.io/cuda-python/cuda-core/latest/interoperability.html#cuda-stream-protocol
        return (0, int(self.cuda_stream) if self.cuda_stream else 0)

    @property
    def cached_event(self) -> Event:
        if self._cached_event is None:
            self._cached_event = Event(self.device)
        return self._cached_event

    def record_event(self, event: Event | None = None, external: bool = False) -> Event:
        """Record an event onto the stream.

        Args:
            event: A warp.Event instance to be recorded onto the stream. If not
                provided, an :class:`~warp.Event` on the same device will be created.
            external: Whether this is an external event during graph capture. This
                argument has no effect outside of graph capture.

        Raises:
            RuntimeError: The provided :class:`~warp.Event` is from a different device than
                the recording stream.
        """
        if event is None:
            event = Event(self.device)
        elif event.device != self.device:
            raise RuntimeError(
                f"Event from device {event.device} cannot be recorded on stream from device {self.device}"
            )

        runtime.core.wp_cuda_event_record(event.cuda_event, self.cuda_stream, external or event.enable_timing)

        return event

    def wait_event(self, event: Event, external: bool = False):
        """Make all future work in this stream wait until ``event`` has completed.

        This function does not block the host thread.

        Args:
            event: :class:`Event` instance to wait for.
            external: Whether this is an external event during graph capture. This
                argument has no effect outside of graph capture.
        """
        runtime.core.wp_cuda_stream_wait_event(self.cuda_stream, event.cuda_event, external)

    def wait_stream(self, other_stream: Stream, event: Event | None = None, external: bool = False):
        """Record an event on ``other_stream`` and make this stream wait on it.

        All work added to this stream after this function has been called will
        delay their execution until all preceding commands in ``other_stream``
        have completed.

        This function does not block the host thread.

        Args:
            other_stream: The stream on which the calling stream will wait for
                previously issued commands to complete before executing subsequent
                commands.
            event: An optional :class:`Event` instance that will be used to
                record an event onto ``other_stream``. If ``None``, an internally
                managed :class:`Event` instance will be used.
            external: Whether this is an external event during graph capture. This
                argument has no effect outside of graph capture.
        """

        if event is None:
            event = other_stream.cached_event

        runtime.core.wp_cuda_stream_wait_stream(self.cuda_stream, other_stream.cuda_stream, event.cuda_event, external)

    @property
    def is_complete(self) -> bool:
        """A boolean indicating whether all work on the stream has completed.

        This property may not be accessed during a graph capture on any stream.
        """

        result_code = runtime.core.wp_cuda_stream_query(self.cuda_stream)

        return result_code == 0

    @property
    def is_capturing(self) -> bool:
        """A boolean indicating whether a graph capture is currently ongoing on this stream."""
        return bool(runtime.core.wp_cuda_stream_is_capturing(self.cuda_stream))

    @property
    def is_blocking(self) -> bool:
        """A boolean indicating whether the stream is blocking or non-blocking.

        See :ref:`nonblocking_streams` for more information.
        """
        if self._is_blocking is None:
            self._is_blocking = bool(runtime.core.wp_cuda_stream_is_blocking(self.cuda_stream))
        return self._is_blocking

    @property
    def priority(self) -> int:
        """An integer representing the priority of the stream."""
        return runtime.core.wp_cuda_stream_get_priority(self.cuda_stream)


class Device:
    """A device to allocate Warp arrays and to launch kernels on.

    Attributes:
        ordinal (int): A Warp-specific label for the device. ``-1`` for CPU devices.
        name (str): A label for the device. By default, CPU devices will be named according to the processor name,
            or ``"CPU"`` if the processor name cannot be determined.
        arch (int): The compute capability version number calculated as ``10 * major + minor``.
            ``0`` for CPU devices.
        sm_count (int): The number of streaming multiprocessors on the CUDA device.
            ``0`` for CPU devices.
        max_shared_memory_per_block (int): The device's opt-in maximum shared memory per block
            in bytes (via ``cuFuncSetAttribute``). A kernel's usable dynamic shared memory is
            lower than this by the static shared memory the kernel reserves per block, which
            grows with ``block_dim``. See :ref:`tile_shared_memory_budget` for how to size tiles
            against it. ``0`` for CPU devices.
        is_uva (bool): Indicates whether the device supports unified addressing.
            ``False`` for CPU devices.
        is_cpu_memory_access_from_gpu_supported (bool): Indicates whether GPU kernels on this device can directly
            access CPU memory. ``False`` for CPU devices.
        is_gpu_memory_access_from_cpu_supported (bool): Indicates whether CPU code can directly access CUDA managed
            memory physically resident on this device without migration. This does not imply that Warp arrays
            allocated on CUDA devices are CPU-accessible: Warp's built-in CUDA allocators do not create CUDA
            managed-memory allocations. ``False`` for CPU devices.
        is_cpu_gpu_atomic_supported (bool): Indicates whether the CUDA device reports native CPU/GPU atomic
            hardware capability. This is not a guarantee that Warp ``wp.atomic_*`` operations can be used
            concurrently from CPU and GPU kernels; current CPU-side Warp atomics are not hardware atomics.
            ``False`` for CPU devices.
        is_managed_memory_supported (bool): Indicates whether the CUDA device supports managed-memory allocations.
            ``False`` for CPU devices.
        is_concurrent_managed_access_supported (bool): Indicates whether the CUDA device supports concurrent managed
            memory access. ``False`` for CPU devices.
        is_cubin_supported (bool): Indicates whether Warp's version of NVRTC can directly
            generate CUDA binary files (cubin) for this device's architecture. ``False`` for CPU devices.
        is_mempool_supported (bool): Indicates whether the device supports using the ``cuMemAllocAsync`` and
            ``cuMemPool`` family of APIs for stream-ordered memory allocations. ``False`` for CPU devices.
        is_ipc_supported (Optional[bool]): Indicates whether the device supports IPC.

            - ``True`` if supported.
            - ``False`` if not supported.
            - ``None`` if IPC support could not be determined.

        is_primary (bool): Indicates whether this device's CUDA context is also the device's primary context.
        uuid (str): The UUID of the CUDA device. The UUID is in the same format used by ``nvidia-smi -L``.
            ``None`` for CPU devices.
        pci_bus_id (str): An identifier for the CUDA device in the format ``[domain]:[bus]:[device]``, in which
            ``domain``, ``bus``, and ``device`` are all hexadecimal values. ``None`` for CPU devices.
    """

    def __init__(self, runtime, alias, ordinal=-1, is_primary=False, context=None):
        self.runtime = runtime
        self.alias = alias
        self.ordinal = ordinal
        self.is_primary = is_primary

        # context can be None to avoid acquiring primary contexts until the device is used
        self._context = context

        # if the device context is not primary, it cannot be None
        if ordinal != -1 and not is_primary:
            if context is None:
                raise RuntimeError(
                    f"A non-primary CUDA device requires a valid context, got context=None for device ordinal {ordinal}"
                )

        # streams will be created when context is acquired
        self._stream = None
        self.null_stream = None

        # maps streams to started graph captures
        self.captures = {}

        self.context_guard = ContextGuard(self)

        if self.ordinal == -1:
            # CPU device
            self.name = platform.processor() or "CPU"
            self.arch = 0
            self.sm_count = 0
            self.max_shared_memory_per_block = 0
            self.is_uva = False
            self.is_cpu_memory_access_from_gpu_supported = False
            self.is_gpu_memory_access_from_cpu_supported = False
            self.is_cpu_gpu_atomic_supported = False
            self.is_managed_memory_supported = False
            self.is_concurrent_managed_access_supported = False
            self.is_mempool_supported = False
            self.is_mempool_enabled = False
            self.is_ipc_supported = False  # TODO: Support IPC for CPU arrays
            self.is_cubin_supported = False
            self.uuid = None
            self.pci_bus_id = None

            # TODO: add more device-specific dispatch functions
            self.memset = runtime.core.wp_memset_host
            self.memtile = runtime.core.wp_memtile_host

            self.default_allocator = CpuDefaultAllocator(self)
            self.pinned_allocator = CpuPinnedAllocator(self)

        elif ordinal >= 0 and ordinal < runtime.core.wp_cuda_device_get_count():
            # CUDA device
            self.name = runtime.core.wp_cuda_device_get_name(ordinal).decode()
            self.arch = runtime.core.wp_cuda_device_get_arch(ordinal)
            self.sm_count = runtime.core.wp_cuda_device_get_sm_count(ordinal)
            self.max_shared_memory_per_block = runtime.core.wp_cuda_device_get_max_shared_memory(ordinal)
            self.is_uva = runtime.core.wp_cuda_device_is_uva(ordinal) > 0
            self.is_cpu_memory_access_from_gpu_supported = (
                runtime.core.wp_cuda_device_get_pageable_memory_access(ordinal) > 0
            )
            self.is_gpu_memory_access_from_cpu_supported = (
                runtime.core.wp_cuda_device_get_direct_managed_mem_access_from_host(ordinal) > 0
            )
            self.is_cpu_gpu_atomic_supported = runtime.core.wp_cuda_device_get_host_native_atomic_supported(ordinal) > 0
            self.is_managed_memory_supported = runtime.core.wp_cuda_device_get_managed_memory_supported(ordinal) > 0
            self.is_concurrent_managed_access_supported = (
                runtime.core.wp_cuda_device_get_concurrent_managed_access_supported(ordinal) > 0
            )
            self.is_mempool_supported = runtime.core.wp_cuda_device_is_mempool_supported(ordinal) > 0
            if platform.system() == "Linux":
                # Use None when IPC support cannot be determined
                ipc_support_api_query = runtime.core.wp_cuda_device_is_ipc_supported(ordinal)
                self.is_ipc_supported = bool(ipc_support_api_query) if ipc_support_api_query >= 0 else None
            else:
                self.is_ipc_supported = False
            if warp.config.enable_mempools_at_init:
                # enable if supported
                self.is_mempool_enabled = self.is_mempool_supported
            else:
                self.is_mempool_enabled = False

            uuid_buffer = (ctypes.c_char * 16)()
            runtime.core.wp_cuda_device_get_uuid(ordinal, uuid_buffer)
            uuid_byte_str = bytes(uuid_buffer).hex()
            self.uuid = f"GPU-{uuid_byte_str[0:8]}-{uuid_byte_str[8:12]}-{uuid_byte_str[12:16]}-{uuid_byte_str[16:20]}-{uuid_byte_str[20:]}"

            pci_domain_id = runtime.core.wp_cuda_device_get_pci_domain_id(ordinal)
            pci_bus_id = runtime.core.wp_cuda_device_get_pci_bus_id(ordinal)
            pci_device_id = runtime.core.wp_cuda_device_get_pci_device_id(ordinal)
            # Named to match the CUDA API function cudaDeviceGetPCIBusId
            self.pci_bus_id = f"{pci_domain_id:08X}:{pci_bus_id:02X}:{pci_device_id:02X}"

            self.default_allocator = CudaDefaultAllocator(self)
            if self.is_mempool_supported:
                self.mempool_allocator = CudaMempoolAllocator(self)
            else:
                self.mempool_allocator = None

            # set current allocator
            if self.is_mempool_enabled:
                self.current_allocator = self.mempool_allocator
            else:
                self.current_allocator = self.default_allocator

            self._custom_allocator = None

            # check whether our NVRTC can generate CUBINs for this architecture
            self.is_cubin_supported = self.arch in runtime.nvrtc_supported_archs

            # initialize streams unless context acquisition is postponed
            if self._context is not None:
                self._init_streams()

            # TODO: add more device-specific dispatch functions
            # Pass 0xFFFFFFFFFFFFFFFF (WP_CURRENT_STREAM sentinel) so C++ uses the context's current stream.
            self.memset = lambda ptr, value, size: runtime.core.wp_memset_device(
                self.context, ptr, value, size, ctypes.c_void_p(0xFFFFFFFFFFFFFFFF)
            )
            self.memtile = lambda ptr, src, srcsize, reps: runtime.core.wp_memtile_device(
                self.context, ptr, src, srcsize, reps
            )

        else:
            raise RuntimeError(f"Invalid device ordinal ({ordinal})'")

    def get_allocator(self, pinned: bool = False):
        """Get the memory allocator for this device.

        For CUDA devices, returns the custom allocator if one has been set via
        :func:`set_device_allocator` or :func:`set_cuda_allocator`, otherwise
        returns the device's current built-in allocator.

        Args:
            pinned: If ``True``, an allocator for pinned memory will be
              returned. Only applicable to CPU devices; ignored on CUDA
              devices.
        """
        if self.is_cuda:
            if self._custom_allocator is not None:
                return self._custom_allocator
            return self.current_allocator
        else:
            if pinned:
                return self.pinned_allocator
            else:
                return self.default_allocator

    def _init_streams(self):
        """Initialize the device's current stream and the device's null stream."""
        # create a stream for asynchronous work
        self.set_stream(Stream(self))

        # CUDA default stream for some synchronous operations
        self.null_stream = Stream(self, cuda_stream=None)

    @property
    def is_cpu(self) -> bool:
        """A boolean indicating whether the device is a CPU device."""
        return self.ordinal < 0

    @property
    def is_cuda(self) -> bool:
        """A boolean indicating whether the device is a CUDA device."""
        return self.ordinal >= 0

    @property
    def is_capturing(self) -> bool:
        """A boolean indicating whether this device is currently capturing a graph.

        For CUDA devices this reflects CUDA stream capture; for the CPU device it reflects
        an active CPU graph capture (which uses APIC recording, not a CUDA stream).
        """
        if self.is_cuda and self.stream is not None:
            # There is no CUDA API to check if graph capture was started on a device, so we
            # can't tell if a capture was started by external code on a different stream.
            # The best we can do is check whether a graph capture was started by Warp on this
            # device and whether the current stream is capturing.
            return self.captures or self.stream.is_capturing
        # CPU device: APIC graph capture does not use a CUDA stream. Reflect the active APIC
        # recording state so is_capturing is consistent with Warp's internal capture detection
        # (runtime._apic_capture) and capture-safe code paths that branch on is_capturing
        # behave identically on CPU and CUDA. Match the capture's target device so a CUDA
        # capture (e.g. a deferred one, which also sets the global runtime._apic_capture) does
        # not make the CPU device report as capturing.
        return _get_apic_capture_for_device(self) is not None

    @property
    def context(self):
        """The context associated with the device."""
        if self._context is not None:
            return self._context
        elif self.is_primary:
            # acquire primary context on demand
            prev_context = runtime.core.wp_cuda_context_get_current()
            self._context = self.runtime.core.wp_cuda_device_get_primary_context(self.ordinal)
            if self._context is None:
                runtime.core.wp_cuda_context_set_current(prev_context)
                raise RuntimeError(f"Failed to acquire primary context for device {self}")
            self.runtime.context_map[self._context] = self
            # initialize streams
            self._init_streams()
            runtime.core.wp_cuda_context_set_current(prev_context)
        return self._context

    @property
    def has_context(self) -> bool:
        """A boolean indicating whether the device has a CUDA context associated with it."""
        return self._context is not None

    @property
    def stream(self) -> Stream:
        """The stream associated with a CUDA device.

        Raises:
            RuntimeError: The device is not a CUDA device.
        """
        if self.context:
            return self._stream
        else:
            raise RuntimeError(f"Device {self} is not a CUDA device")

    @stream.setter
    def stream(self, stream):
        self.set_stream(stream)

    def set_stream(self, stream: Stream, sync: bool = True) -> None:
        """Set the current stream for this CUDA device.

        The current stream will be used by default for all kernel launches and
        memory operations on this device.

        If this is an external stream, the caller is responsible for
        guaranteeing the lifetime of the stream.

        Consider using :class:`warp.ScopedStream` instead.

        Args:
            stream: The stream to set as this device's current stream.
            sync: If ``True``, then ``stream`` will perform a device-side
              synchronization with the device's previous current stream.
        """
        if self.is_cuda:
            if stream.device != self:
                raise RuntimeError(f"Stream from device {stream.device} cannot be used on device {self}")

            self.runtime.core.wp_cuda_context_set_stream(self.context, stream.cuda_stream, int(sync))
            self._stream = stream
        else:
            raise RuntimeError(f"Device {self} is not a CUDA device")

    @property
    def has_stream(self) -> bool:
        """A boolean indicating whether the device has a stream associated with it."""
        return self._stream is not None

    @property
    def total_memory(self) -> int:
        """The total amount of device memory available in bytes.

        Querying memory information for the CPU device requires the `psutil` package to be installed
        and will return 0 otherwise.
        """
        if self.is_cuda:
            total_mem = ctypes.c_size_t()
            self.runtime.core.wp_cuda_device_get_memory_info(self.ordinal, None, ctypes.byref(total_mem))
            return total_mem.value
        else:
            try:
                import psutil  # noqa: PLC0415

                return psutil.virtual_memory().total
            except ModuleNotFoundError:
                log_warning(
                    "Please install the 'psutil' package to query CPU memory information.",
                    category=UserWarning,
                    stacklevel=2,
                    once=True,
                )
                return 0

    @property
    def free_memory(self) -> int:
        """The amount of memory on the device that is free according to the OS in bytes.

        Querying memory information for the CPU device requires the `psutil` package to be installed
        and will return 0 otherwise.
        """
        if self.is_cuda:
            free_mem = ctypes.c_size_t()
            self.runtime.core.wp_cuda_device_get_memory_info(self.ordinal, ctypes.byref(free_mem), None)
            return free_mem.value
        else:
            try:
                import psutil  # noqa: PLC0415

                return psutil.virtual_memory().free
            except ModuleNotFoundError:
                log_warning(
                    "Please install the 'psutil' package to query CPU memory information.",
                    category=UserWarning,
                    stacklevel=2,
                    once=True,
                )
                return 0

    def __str__(self):
        return self.alias

    def __repr__(self):
        return f"'{self.alias}'"

    def __eq__(self, other):
        if self is other:
            return True
        elif isinstance(other, Device):
            return self.context == other.context
        elif isinstance(other, str):
            if other == "cuda":
                return self == self.runtime.get_current_cuda_device()
            else:
                return other == self.alias
        else:
            return False

    def make_current(self):
        if self.context is not None:
            self.runtime.core.wp_cuda_context_set_current(self.context)

    def can_access(self, other):
        """Return whether this device can access the current built-in allocator for another device.

        This is a coarse device-level query. It does not inspect a specific allocation, so it does not answer
        whether an existing array can be accessed. Use :func:`warp.can_access` when memory-kind-specific Warp array
        logic is needed, such as for pinned CPU arrays or CUDA memory-pool allocations.
        """

        # TODO: this function should be redesigned in terms of (device, resource).
        # - a device can access any resource on the same device
        # - a CUDA device can access CPU memory when the device supports it
        # - a CUDA device can access another CUDA device's current built-in allocator when its
        #   corresponding access mode is enabled
        other = self.runtime.get_device(other)

        if self.context == other.context:
            return True

        if self.is_cuda and other.is_cpu:
            return self.is_cpu_memory_access_from_gpu_supported

        if self.is_cpu and other.is_cuda:
            # Warp's built-in CUDA allocators do not create managed-memory allocations.
            return False

        if self.is_cuda and other.is_cuda:
            if other.is_mempool_enabled:
                return is_mempool_access_enabled(other, self)
            return is_peer_access_enabled(other, self)

        return False

    def get_cuda_output_format(self, preferred_cuda_output: str | None = None) -> str | None:
        """Determine the CUDA output format to use for this device.

        This method is intended for internal use by Warp's compilation system.
        External users should not need to call this method directly.

        It determines whether to use PTX or CUBIN output based on device capabilities,
        caller preferences, and runtime constraints.

        Args:
            preferred_cuda_output: Caller's preferred format (``"ptx"``, ``"cubin"``, or ``None``).
                If ``None``, falls back to global config or automatic determination.

        Returns:
            ``"ptx"``, ``"cubin"``, or ``None`` for CPU devices.
        """

        if self.is_cpu:
            # CPU devices don't use CUDA compilation
            return None

        if not self.is_cubin_supported:
            return "ptx"

        # Use provided preference or fall back to global config
        if preferred_cuda_output is None:
            preferred_cuda_output = warp.config.cuda_output

        if preferred_cuda_output is not None:
            # Caller specified a preference, use it if supported
            if preferred_cuda_output in ("ptx", "cubin"):
                return preferred_cuda_output
            else:
                # Invalid preference, fall back to automatic determination
                pass

        # Determine automatically: Older drivers may not be able to handle PTX generated using newer CUDA Toolkits,
        # in which case we fall back on generating CUBIN modules
        return (
            "ptx"
            if self.runtime.driver_version is not None
            and self.runtime.toolkit_version is not None
            and self.runtime.driver_version >= self.runtime.toolkit_version
            else "cubin"
        )

    def get_cuda_compile_arch(self) -> int | None:
        """Get the CUDA architecture to use when compiling code for this device.

        This method is intended for internal use by Warp's compilation system.
        External users should not need to call this method directly.

        Determines the appropriate compute capability version to use when compiling
        CUDA kernels for this device. The architecture depends on the device's
        CUDA output format preference and available target architectures.

        For PTX output format, uses the minimum of the device's architecture and
        the configured PTX target architecture to ensure compatibility.
        For CUBIN output format, uses the device's exact architecture.

        Returns:
            The compute capability version (e.g., 75 for ``sm_75``) to use for compilation,
            or ``None`` for CPU devices which don't use CUDA compilation.
        """
        if self.is_cpu:
            return None

        _validate_cuda_device_arch(self.arch, self.runtime.toolkit_version, self.alias)

        if self.get_cuda_output_format() == "ptx":
            # use the default PTX arch if the device supports it
            if warp.config.ptx_target_arch is not None:
                output_arch = min(self.arch, warp.config.ptx_target_arch)
            else:
                output_arch = min(self.arch, runtime.default_ptx_arch)
        else:
            output_arch = self.arch

        return output_arch

    def _get_cuda_arch_suffix(self, output_arch: int) -> str:
        """Return the validated arch suffix for this device."""
        return _validate_cuda_arch_suffix(
            output_arch,
            device_arch=self.arch,
            toolkit_version=self.runtime.toolkit_version,
            device_name=self.alias,
        )


def _validate_cuda_device_arch(
    device_arch: int,
    toolkit_version: tuple[int, int] | None,
    device_name: str | None = None,
) -> None:
    """Validate that the CUDA toolkit supports the device architecture.

    Args:
        device_arch: The compute capability version, such as 75 for ``sm_75``.
        toolkit_version: The CUDA toolkit version as ``(major, minor)``, or ``None``.
        device_name: The device name to include in error messages.

    Raises:
        RuntimeError: If the device architecture is unsupported by the CUDA toolkit.
    """
    if toolkit_version is not None and toolkit_version >= (13, 0) and device_arch < 75:
        device_label = f" (device {device_name})" if device_name else ""
        raise RuntimeError(
            f"CUDA {toolkit_version[0]}.{toolkit_version[1]} requires sm_75 or higher, "
            f"but sm_{device_arch}{device_label} was specified. "
            "Use a CUDA 12 build of Warp on this GPU."
        )


def _validate_cuda_arch_suffix(
    output_arch: int,
    device_arch: int,
    toolkit_version: tuple[int, int] | None,
    device_name: str | None = None,
) -> str:
    """Validate :data:`warp.config.cuda_arch_suffix` and return the suffix string.

    This is a device-independent validation function used by both the device
    compilation path (:meth:`Device._get_cuda_arch_suffix`) and the AOT path.

    Args:
        output_arch: The architecture that will be used for compilation.
        device_arch: The architecture of the target device (or the AOT target).
        toolkit_version: The CUDA toolkit version as ``(major, minor)``, or ``None``.
        device_name: Optional device name for error messages.

    Returns:
        The validated suffix string (``"a"``, ``"f"``, or ``""``).

    Raises:
        RuntimeError: If the suffix is invalid for the target architecture or toolkit.
    """
    suffix = warp.config.cuda_arch_suffix
    if suffix is None:
        return ""

    if suffix not in ("a", "f"):
        raise RuntimeError(f'Invalid cuda_arch_suffix {suffix!r}. Must be None, "a", or "f".')

    arch_label = f" (device {device_name})" if device_name else ""

    if suffix == "a" and device_arch < 90:
        raise RuntimeError(
            f'cuda_arch_suffix="a" requires sm_90 or higher, but sm_{device_arch}{arch_label} was specified.'
        )

    if suffix == "f":
        if device_arch < 100:
            raise RuntimeError(
                f'cuda_arch_suffix="f" requires sm_100 or higher, but sm_{device_arch}{arch_label} was specified.'
            )
        if toolkit_version is not None and toolkit_version < (12, 9):
            raise RuntimeError(
                f'cuda_arch_suffix="f" requires CUDA toolkit 12.9 or higher, but toolkit version is {toolkit_version[0]}.{toolkit_version[1]}.'
            )

    if suffix == "a" and output_arch != device_arch:
        raise RuntimeError(
            f'cuda_arch_suffix="a" requires compiling for the exact device architecture (sm_{device_arch}), '
            f"but output architecture is sm_{output_arch}."
        )

    if suffix == "f" and output_arch // 10 != device_arch // 10:
        raise RuntimeError(
            f'cuda_arch_suffix="f" requires the output architecture to be in the same GPU family '
            f"as the device. sm_{device_arch} and output sm_{output_arch} belong to different families."
        )

    return suffix


DeviceLike = Device | str | None
"""Annotation for arguments that Warp resolves to a :class:`~warp.Device`.

A ``DeviceLike`` value can be:

- A :class:`~warp.Device` object, used as is.
- A device alias, such as ``"cpu"``, ``"cuda:0"``, or an alias registered with
  :func:`~warp.map_cuda_device`. The alias ``"cuda"`` refers to the current CUDA device.
- ``None``, which refers to the default device. Some functions may document a
  different meaning for ``None``.

:func:`~warp.get_device` returns the :class:`~warp.Device` that a value refers to.
See :ref:`devices` for the available aliases and how to change the default device.
"""


class CaptureDependency:
    """A handle to a dependency of the next captured operation.

    Handles are returned by :func:`wp.capture_get_dependencies` and passed back to
    :func:`wp.capture_set_dependencies`; there is no other way to obtain one. A handle is valid only during the
    capture that issued it: :func:`wp.capture_set_dependencies` rejects a handle of another capture, including the
    capture of the body of :func:`wp.capture_if` or :func:`wp.capture_while`, which records into a graph of its
    own.

    Handles are immutable. They can be compared and hashed: two handles are equal when they name the same
    dependency of the same capture.
    """

    __slots__ = ("_capture_id", "_node")

    def __new__(cls, *args, **kwargs):
        raise TypeError("CaptureDependency handles are returned by wp.capture_get_dependencies()")

    @classmethod
    def _create(cls, capture_id: int, node: int) -> CaptureDependency:
        """Create the handle of ``node`` (a ``cudaGraphNode_t``) in the capture ``capture_id``."""
        handle = object.__new__(cls)
        object.__setattr__(handle, "_capture_id", int(capture_id))
        object.__setattr__(handle, "_node", int(node))
        return handle

    @property
    def cuda_node(self) -> int | None:
        """The CUDA graph node pointer as an integer, or ``None`` if this dependency has no CUDA node.

        The pointer is borrowed from the graph. Use it only during the capture that issued this handle.
        """
        return self._node

    def __setattr__(self, name, value):
        raise AttributeError("CaptureDependency is immutable")

    def __delattr__(self, name):
        raise AttributeError("CaptureDependency is immutable")

    def __eq__(self, other):
        if not isinstance(other, CaptureDependency):
            return NotImplemented
        return self._capture_id == other._capture_id and self._node == other._node

    def __hash__(self):
        return hash((self._capture_id, self._node))

    def __repr__(self):
        return "<CaptureDependency>"


class Graph:
    """A handle to a captured graph of Warp operations.

    Instances are returned by :func:`wp.capture_end` (after recording with
    :func:`wp.capture_begin` or via :class:`wp.ScopedCapture`), by
    :func:`wp.capture_load` (after deserializing a ``.wrp`` file written by
    :func:`wp.capture_save`), or by :func:`wp.capture_load_from_bytes` (after
    deserializing the same data from memory). Use :func:`wp.capture_launch` to
    replay any of them.

    Graphs returned by :func:`wp.capture_load` or
    :func:`wp.capture_load_from_bytes` additionally expose parameter binding
    through :meth:`set_param`, :meth:`get_param`, and :meth:`get_param_ptr`.
    These methods raise :class:`RuntimeError` on graphs obtained from
    :func:`wp.capture_end`. Use :attr:`is_loaded` to distinguish the two cases
    at runtime.
    """

    def __init__(self, device: Device, capture_id: int = 0):
        self.device = device
        self.capture_id = capture_id
        self.module_execs: set[ModuleExec] = set()
        self._deterministic_buffer_refs: list[Any] = []
        self._deterministic_capture_error: str | None = None
        self._deterministic_replay_streams: dict[int, weakref.ref[Stream]] = {}
        self._deterministic_replay_events: dict[int, Any] = {}
        self._deterministic_retired_replay_events: list[Any] = []
        self._deterministic_replay_untracked = False
        self.graph_exec: ctypes.c_void_p | None = None
        self.graph: ctypes.c_void_p | None = None

        # APIC recording state
        self.apic: bool = False  # Whether APIC serialization is allowed
        self.apic_state: ctypes.c_void_p | None = None  # C++ APICState*
        self._apic_capture = None  # APICapture instance
        self._apic_recording_suspended: bool = False
        # Graph branches recorded into this CPU graph; their APIC states must
        # outlive this graph's replay.
        self._apic_child_graphs: list[Graph] = []

        # APIC loaded graph (from .wrp file)
        self._native_graph: ctypes.c_void_p | None = None  # APICGraph*
        self._params: dict = {}  # name -> {"size": int}

    def __del__(self):
        try:
            # Clean up APIC capture state
            if hasattr(self, "_apic_capture") and self._apic_capture is not None:
                self._apic_capture.destroy()
        except (TypeError, AttributeError):
            pass

        if not hasattr(self, "device"):
            return

        try:
            # Unload LLVM modules loaded for CPU APIC graphs
            if hasattr(self, "_llvm_handles") and self._llvm_handles and runtime.llvm is not None:
                for h in self._llvm_handles:
                    runtime.llvm.wp_unload_obj(h.encode("utf-8"))
        except (TypeError, AttributeError):
            pass

        try:
            # Clean up APIC loaded graph
            if hasattr(self, "_native_graph") and self._native_graph is not None:
                with self.device.context_guard:
                    runtime.core.wp_apic_destroy_graph(self._native_graph)
        except (TypeError, AttributeError):
            pass

        # For loaded APIC graphs, the C++ APICGraph owns the CUDA graph.
        # Don't double-free it here.
        if hasattr(self, "_native_graph") and self._native_graph is not None:
            return

        if not hasattr(self, "graph") or not self.graph:
            return

        try:
            # use CUDA context guard to avoid side effects during garbage collection
            with self.device.context_guard:
                runtime.core.wp_cuda_graph_destroy(self.device.context, self.graph)
                if hasattr(self, "graph_exec") and self.graph_exec is not None:
                    runtime.core.wp_cuda_graph_exec_destroy(self.device.context, self.graph_exec)
            if getattr(self, "_deterministic_buffer_refs", None):
                from warp._src.deterministic import _release_graph_deterministic_buffers  # noqa: PLC0415

                _release_graph_deterministic_buffers(self)
        except (TypeError, AttributeError, ImportError):
            # Suppress errors when modules or callables become None during shutdown
            pass

    # retain executable CUDA modules used by this graph, which prevents them from being unloaded
    def _retain_module_exec(self, module_exec: ModuleExec):
        self.module_execs.add(module_exec)

    def _validate_param_array(self, name: str, arr) -> None:
        if not warp._src.types.is_array(arr):
            raise TypeError(f"Expected a Warp array for parameter '{name}', got {type(arr).__name__}")
        if arr.device != self.device:
            raise ValueError(
                f"Array device mismatch for parameter '{name}': graph is on {self.device}, array is on {arr.device}"
            )

    def set_param(self, name: str, arr) -> None:
        """Copy array data into a named parameter region of a loaded graph.

        Args:
            name: The parameter name as registered in :func:`wp.capture_save`
                (via its ``inputs`` or ``outputs`` argument).
            arr: A Warp :class:`array` on the same device as the graph. The
                array's underlying memory is copied into the parameter region.

        Raises:
            RuntimeError: If this graph was not loaded from a ``.wrp`` file
                (use :attr:`is_loaded` to check), or if the runtime fails to
                copy the data (including when ``arr``'s capacity does not match
                the registered parameter size).
            TypeError: If ``arr`` is not a Warp array.
            ValueError: If ``arr`` is on a different device than the graph.

        Example:
            Load a graph and update an input parameter before each replay::

                graph = wp.capture_load("simulation", device="cuda")
                new_positions = wp.array(data, dtype=wp.vec3, device="cuda")

                graph.set_param("positions", new_positions)
                wp.capture_launch(graph)
        """
        if self._native_graph is None:
            raise RuntimeError("set_param() is only supported on loaded APIC graphs")
        self._validate_param_array(name, arr)
        result = runtime.core.wp_apic_set_param(
            self._native_graph,
            name.encode("utf-8"),
            ctypes.c_void_p(arr.ptr),
            arr.capacity,
        )
        if not result:
            raise RuntimeError(f"Failed to set parameter '{name}': {runtime.get_error_string()}")

    def get_param(self, name: str, arr) -> None:
        """Copy data from a named parameter region of a loaded graph into an array.

        Args:
            name: The parameter name as registered in :func:`wp.capture_save`
                (via its ``inputs`` or ``outputs`` argument).
            arr: A Warp :class:`array` on the same device as the graph. The
                parameter region is copied into the array's underlying memory.

        Raises:
            RuntimeError: If this graph was not loaded from a ``.wrp`` file
                (use :attr:`is_loaded` to check), or if the runtime fails to
                copy the data (including when ``arr``'s capacity does not match
                the registered parameter size).
            TypeError: If ``arr`` is not a Warp array.
            ValueError: If ``arr`` is on a different device than the graph.

        Example:
            Read an output parameter back after a replay::

                output = wp.empty(N, dtype=wp.vec3, device="cuda")
                wp.capture_launch(graph)
                graph.get_param("results", output)
        """
        if self._native_graph is None:
            raise RuntimeError("get_param() is only supported on loaded APIC graphs")
        self._validate_param_array(name, arr)
        result = runtime.core.wp_apic_get_param(
            self._native_graph,
            name.encode("utf-8"),
            ctypes.c_void_p(arr.ptr),
            arr.capacity,
        )
        if not result:
            raise RuntimeError(f"Failed to get parameter '{name}': {runtime.get_error_string()}")

    def get_param_ptr(self, name: str):
        """Return the address of a named parameter region in a loaded graph.

        The returned address is a host pointer for a CPU graph and a device
        pointer for a CUDA graph. It is owned by the graph and remains valid
        until the graph is destroyed. This is useful for zero-copy interop with
        other libraries or for implementing custom replay loops in C++ via the
        ``wp_apic_*`` C API.

        Args:
            name: The parameter name registered when the graph was saved.

        Returns:
            The address (as an integer) of the parameter region, or ``None`` if
            ``name`` is not a registered parameter.

        Raises:
            RuntimeError: If this graph was not loaded from a ``.wrp`` file
                (use :attr:`is_loaded` to check).
        """
        if self._native_graph is None:
            raise RuntimeError("get_param_ptr() is only supported on loaded APIC graphs")
        return runtime.core.wp_apic_get_param_ptr(self._native_graph, name.encode("utf-8"))

    @property
    def params(self) -> dict:
        """Mapping of parameter name to binding metadata for a loaded graph.

        Each value is a dict with a single ``"size"`` key giving the parameter
        region's size in bytes. Empty for graphs that were not loaded with
        :func:`wp.capture_load` or :func:`wp.capture_load_from_bytes`.

        Returns:
            A dict of the form ``{"param_name": {"size": int}, ...}``.
        """
        return dict(self._params)

    @property
    def is_loaded(self) -> bool:
        """``True`` if this graph was loaded with :func:`wp.capture_load` or :func:`wp.capture_load_from_bytes`.

        Use this to distinguish graphs returned by :func:`wp.capture_load` or
        :func:`wp.capture_load_from_bytes` (which support :meth:`set_param`,
        :meth:`get_param`, and :meth:`get_param_ptr`) from graphs returned by
        :func:`wp.capture_end` (which do not).
        """
        return self._native_graph is not None


class Runtime:
    def __init__(self):
        if platform.system() == "Darwin" and machine_architecture() == "x86_64":
            raise RuntimeError(
                "Warp no longer supports Intel-based macOS (x86_64). "
                "Please use Warp 1.9.x or earlier for Intel Mac support, "
                "or upgrade to Apple Silicon hardware (ARM64)."
            )

        bin_path = os.path.join(warp_home, "bin")

        if os.name == "nt":
            # Python >= 3.8 this method to add dll search paths
            os.add_dll_directory(bin_path)

            warp_lib = os.path.join(bin_path, "warp.dll")
            llvm_lib = os.path.join(bin_path, "warp-clang.dll")

        elif sys.platform == "darwin":
            warp_lib = os.path.join(bin_path, "libwarp.dylib")
            llvm_lib = os.path.join(bin_path, "libwarp-clang.dylib")

        else:
            warp_lib = os.path.join(bin_path, "warp.so")
            llvm_lib = os.path.join(bin_path, "warp-clang.so")

        self.core = self.load_dll(warp_lib)

        # Verify the core library version before exercising any other native ABI.
        _verify_library_version(self.core, "warp", "wp_version", warp.config.version)

        if os.path.exists(llvm_lib):
            self.llvm = self.load_dll(llvm_lib)

            # Verify the warp-clang version before exercising any other native ABI.
            _verify_library_version(self.llvm, "warp-clang", "wp_warp_clang_version", warp.config.version)

            # setup c-types for warp-clang.dll
            self.llvm.wp_lookup.restype = ctypes.c_uint64

            self.llvm.wp_load_obj.argtypes = [
                ctypes.c_char_p,  # object_file
                ctypes.c_char_p,  # module_name
                ctypes.c_bool,  # use_legacy_linker
            ]
            self.llvm.wp_load_obj.restype = ctypes.c_int

            self.llvm.wp_load_obj_from_bytes.argtypes = [
                ctypes.c_void_p,  # data
                ctypes.c_size_t,  # size
                ctypes.c_char_p,  # module_name
                ctypes.c_bool,  # use_legacy_linker
            ]
            self.llvm.wp_load_obj_from_bytes.restype = ctypes.c_int

            self.llvm.wp_compile_cpp.argtypes = [
                ctypes.c_char_p,  # cpp_src
                ctypes.c_char_p,  # input_file
                ctypes.c_char_p,  # include_dir
                ctypes.c_char_p,  # output_file
                ctypes.c_bool,  # debug
                ctypes.c_bool,  # verify_fp
                ctypes.c_bool,  # fuse_fp
                ctypes.c_bool,  # tiles_in_stack_memory
                ctypes.POINTER(ctypes.c_char_p),  # extra_flags
                ctypes.c_int,  # optimization_level
                ctypes.c_bool,  # verbose
                ctypes.c_bool,  # use_precompiled_headers
                ctypes.c_char_p,  # pch_dir
                ctypes.c_int,  # block_dim
            ]
            self.llvm.wp_compile_cpp.restype = ctypes.c_int

            self.llvm.wp_compile_cuda.argtypes = [
                ctypes.c_char_p,  # cuda_src
                ctypes.c_char_p,  # input_file
                ctypes.c_char_p,  # include_dir
                ctypes.c_int,  # num_cuda_include_dirs
                ctypes.POINTER(ctypes.c_char_p),  # cuda_include_dirs
                ctypes.c_char_p,  # output_file
                ctypes.c_bool,  # debug
            ]
            self.llvm.wp_compile_cuda.restype = ctypes.c_int

            self.llvm.wp_llvm_version.argtypes = []
            self.llvm.wp_llvm_version.restype = ctypes.c_char_p

            self.llvm.wp_get_cpu_target_triple.argtypes = []
            self.llvm.wp_get_cpu_target_triple.restype = ctypes.c_char_p

            self.llvm.wp_get_host_cpu_name.argtypes = []
            self.llvm.wp_get_host_cpu_name.restype = ctypes.c_char_p

            self.llvm.wp_get_host_cpu_features.argtypes = []
            self.llvm.wp_get_host_cpu_features.restype = ctypes.c_char_p

            self.core.wp_cpu_block_runtime_get_api.argtypes = []
            self.core.wp_cpu_block_runtime_get_api.restype = ctypes.c_void_p
            self.llvm.wp_llvm_set_cpu_block_runtime.argtypes = [ctypes.c_void_p]
            self.llvm.wp_llvm_set_cpu_block_runtime.restype = ctypes.c_int
            if not self.llvm.wp_llvm_set_cpu_block_runtime(self.core.wp_cpu_block_runtime_get_api()):
                raise RuntimeError("Failed to bind the Warp CPU block runtime to warp-clang")

            # The clang_sanitizer property calls wp_warp_clang_sanitizer on demand.
            self.llvm.wp_warp_clang_sanitizer.argtypes = []
            self.llvm.wp_warp_clang_sanitizer.restype = ctypes.c_char_p
        else:
            self.llvm = None

        # maps capture ids to graphs
        self.captures = {}

        # APIC capture state (set during capture_begin, cleared at capture_end)
        self._apic_capture = None
        self._apic_graph = None

        # setup c-types for warp.dll
        try:
            self.core.wp_get_error_string.argtypes = []
            self.core.wp_get_error_string.restype = ctypes.c_char_p
            self.core.wp_take_cpu_block_error.argtypes = []
            self.core.wp_take_cpu_block_error.restype = ctypes.c_char_p
            self.core.wp_set_error_output_enabled.argtypes = [ctypes.c_int]
            self.core.wp_set_error_output_enabled.restype = None
            self.core.wp_is_error_output_enabled.argtypes = []
            self.core.wp_is_error_output_enabled.restype = ctypes.c_int

            self.core.wp_alloc_host.argtypes = [ctypes.c_size_t, ctypes.c_char_p]
            self.core.wp_alloc_host.restype = ctypes.c_void_p
            self.core.wp_alloc_pinned.argtypes = [ctypes.c_size_t, ctypes.c_char_p]
            self.core.wp_alloc_pinned.restype = ctypes.c_void_p
            self.core.wp_alloc_device.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
            self.core.wp_alloc_device.restype = ctypes.c_void_p
            self.core.wp_alloc_device_default.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
            self.core.wp_alloc_device_default.restype = ctypes.c_void_p
            self.core.wp_alloc_device_async.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_char_p,
            ]
            self.core.wp_alloc_device_async.restype = ctypes.c_void_p
            self.core.wp_alloc_device_managed.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
            self.core.wp_alloc_device_managed.restype = ctypes.c_void_p

            self.core.wp_float_to_half_bits.argtypes = [ctypes.c_float]
            self.core.wp_float_to_half_bits.restype = ctypes.c_uint16
            self.core.wp_half_bits_to_float.argtypes = [ctypes.c_uint16]
            self.core.wp_half_bits_to_float.restype = ctypes.c_float

            self.core.wp_float_to_bfloat16_bits.argtypes = [ctypes.c_float]
            self.core.wp_float_to_bfloat16_bits.restype = ctypes.c_uint16
            self.core.wp_bfloat16_bits_to_float.argtypes = [ctypes.c_uint16]
            self.core.wp_bfloat16_bits_to_float.restype = ctypes.c_float

            self.core.wp_free_host.argtypes = [ctypes.c_void_p]
            self.core.wp_free_host.restype = None
            self.core.wp_free_pinned.argtypes = [ctypes.c_void_p]
            self.core.wp_free_pinned.restype = None
            self.core.wp_free_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_free_device.restype = None
            self.core.wp_free_device_default.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_free_device_default.restype = None
            self.core.wp_free_device_async.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_free_device_async.restype = None
            self.core.wp_free_device_on_stream.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_free_device_on_stream.restype = ctypes.c_bool
            self.core.wp_free_device_after_events.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_int,
            ]
            self.core.wp_free_device_after_events.restype = ctypes.c_bool

            self.core.wp_alloc_tracker_enable.argtypes = [ctypes.c_int]
            self.core.wp_alloc_tracker_enable.restype = None
            self.core.wp_alloc_tracker_is_enabled.argtypes = []
            self.core.wp_alloc_tracker_is_enabled.restype = ctypes.c_int
            self.core.wp_alloc_tracker_reset.argtypes = []
            self.core.wp_alloc_tracker_reset.restype = None
            self.core.wp_alloc_tracker_set_tag.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            self.core.wp_alloc_tracker_set_tag.restype = None
            self.core.wp_alloc_tracker_push_scope.argtypes = [ctypes.c_char_p]
            self.core.wp_alloc_tracker_push_scope.restype = None
            self.core.wp_alloc_tracker_pop_scope.argtypes = []
            self.core.wp_alloc_tracker_pop_scope.restype = None
            self.core.wp_alloc_tracker_report.argtypes = [
                ctypes.POINTER(ctypes.c_char),
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_alloc_tracker_report.restype = ctypes.c_size_t
            self.core.wp_alloc_tracker_get_current_bytes.argtypes = []
            self.core.wp_alloc_tracker_get_current_bytes.restype = ctypes.c_size_t
            self.core.wp_alloc_tracker_get_peak_bytes.argtypes = []
            self.core.wp_alloc_tracker_get_peak_bytes.restype = ctypes.c_size_t
            self.core.wp_alloc_tracker_get_total_alloc_count.argtypes = []
            self.core.wp_alloc_tracker_get_total_alloc_count.restype = ctypes.c_size_t
            self.core.wp_alloc_tracker_get_total_alloc_bytes.argtypes = []
            self.core.wp_alloc_tracker_get_total_alloc_bytes.restype = ctypes.c_size_t
            self.core.wp_alloc_tracker_get_live_count.argtypes = []
            self.core.wp_alloc_tracker_get_live_count.restype = ctypes.c_int

            self.core.wp_xla_ffi_hash_buffers.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            self.core.wp_xla_ffi_hash_buffers.restype = None

            self.core.wp_memset_host.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
            self.core.wp_memset_host.restype = ctypes.c_bool
            self.core.wp_memset_device.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_size_t,
                ctypes.c_void_p,
            ]
            self.core.wp_memset_device.restype = ctypes.c_bool

            self.core.wp_memtile_host.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
            self.core.wp_memtile_host.restype = None
            self.core.wp_memtile_device.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_size_t,
            ]
            self.core.wp_memtile_device.restype = None

            self.core.wp_memcpy_h2h.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            self.core.wp_memcpy_h2h.restype = ctypes.c_bool
            self.core.wp_memcpy_h2d.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
            ]
            self.core.wp_memcpy_h2d.restype = ctypes.c_bool
            self.core.wp_memcpy_d2h.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
            ]
            self.core.wp_memcpy_d2h.restype = ctypes.c_bool
            self.core.wp_memcpy_d2d.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
            ]
            self.core.wp_memcpy_d2d.restype = ctypes.c_bool
            self.core.wp_memcpy_p2p.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
            ]
            self.core.wp_memcpy_p2p.restype = ctypes.c_bool

            self.core.wp_memcpy_batch.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
            ]
            self.core.wp_memcpy_batch.restype = ctypes.c_bool

            # ---- APIC (API Capture) bindings ----
            from warp._src.apic.types import APICCudaCompileRecipe, APICLaunchInfo, APICModuleBytes  # noqa: PLC0415

            self.core.wp_apic_create_state.argtypes = []
            self.core.wp_apic_create_state.restype = ctypes.c_void_p
            self.core.wp_apic_destroy_state.argtypes = [ctypes.c_void_p]
            self.core.wp_apic_destroy_state.restype = None
            self.core.wp_apic_begin_recording.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
            self.core.wp_apic_begin_recording.restype = None
            self.core.wp_apic_end_recording.argtypes = [ctypes.c_void_p]
            self.core.wp_apic_end_recording.restype = None
            self.core.wp_apic_set_cuda_context.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_apic_set_cuda_context.restype = None
            self.core.wp_apic_get_recording_state.argtypes = []
            self.core.wp_apic_get_recording_state.restype = ctypes.c_void_p
            self.core.wp_apic_get_cuda_recording_state.argtypes = [ctypes.c_void_p]
            self.core.wp_apic_get_cuda_recording_state.restype = ctypes.c_void_p
            self.core.wp_apic_is_recording_stream.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_apic_is_recording_stream.restype = ctypes.c_bool
            self.core.wp_apic_get_operation_count.argtypes = [ctypes.c_void_p]
            self.core.wp_apic_get_operation_count.restype = ctypes.c_uint32
            self.core.wp_apic_begin_branch.argtypes = [ctypes.c_void_p]
            self.core.wp_apic_begin_branch.restype = ctypes.c_void_p
            self.core.wp_apic_end_branch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_apic_end_branch.restype = ctypes.c_void_p
            self.core.wp_apic_free_branch_body.argtypes = [ctypes.c_void_p]
            self.core.wp_apic_free_branch_body.restype = None
            self.core.wp_apic_record_conditional.argtypes = [
                ctypes.c_void_p,  # state
                ctypes.c_int,  # op_type
                ctypes.c_int32,  # cond_region_id
                ctypes.c_uint64,  # cond_offset
                ctypes.c_void_p,  # branch_a (consumed)
                ctypes.c_void_p,  # branch_b (consumed)
            ]
            self.core.wp_apic_record_conditional.restype = None
            self.core.wp_apic_state_has_conditional.argtypes = [ctypes.c_void_p]
            self.core.wp_apic_state_has_conditional.restype = ctypes.c_bool
            self.core.wp_apic_record_child_graph.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_apic_record_child_graph.restype = ctypes.c_bool
            self.core.wp_apic_register_memory_region_by_ptr.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint32,
            ]
            self.core.wp_apic_register_memory_region_by_ptr.restype = ctypes.c_uint32
            self.core.wp_cpu_launch_kernel.argtypes = [
                ctypes.c_void_p,  # func
                ctypes.c_void_p,  # bounds
                ctypes.c_void_p,  # args
                ctypes.c_void_p,  # adj_args
                ctypes.POINTER(APICLaunchInfo),  # apic_info
            ]
            self.core.wp_cpu_launch_kernel.restype = None
            self.core.wp_apic_register_cpu_kernel.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,  # kernel_key
                ctypes.c_char_p,  # module_hash (disambiguates same-key kernels)
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            self.core.wp_apic_register_cpu_kernel.restype = None
            self.core.wp_apic_cpu_replay_state.argtypes = [ctypes.c_void_p]
            self.core.wp_apic_cpu_replay_state.restype = ctypes.c_bool
            self.core.wp_apic_cpu_replay_graph.argtypes = [ctypes.c_void_p]
            self.core.wp_apic_cpu_replay_graph.restype = ctypes.c_bool
            self.core.wp_apic_debug_dot_print_state.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
            self.core.wp_apic_debug_dot_print_state.restype = ctypes.c_bool
            self.core.wp_apic_debug_dot_print_graph.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
            self.core.wp_apic_debug_dot_print_graph.restype = ctypes.c_bool

            # APIC serialization bindings
            self.core.wp_apic_register_module.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_int,
            ]
            self.core.wp_apic_register_module.restype = None
            self.core.wp_apic_register_cuda_module_artifacts.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(APICCudaCompileRecipe),
            ]
            self.core.wp_apic_register_cuda_module_artifacts.restype = None
            self.core.wp_apic_register_kernel.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_apic_register_kernel.restype = None
            self.core.wp_apic_register_binding.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
            self.core.wp_apic_register_binding.restype = None
            self.core.wp_apic_register_ptr_location.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
            ]
            self.core.wp_apic_register_ptr_location.restype = None
            self.core.wp_apic_register_memory_region.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint64,
                ctypes.c_uint32,
                ctypes.c_void_p,
            ]
            self.core.wp_apic_register_memory_region.restype = None
            self.core.wp_apic_register_mesh.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
            self.core.wp_apic_register_mesh.restype = ctypes.c_bool
            self.core.wp_apic_is_mesh.argtypes = [ctypes.c_uint64]
            self.core.wp_apic_is_mesh.restype = ctypes.c_bool
            self.core.wp_apic_state_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p]
            self.core.wp_apic_state_save.restype = ctypes.c_bool

            # APIC loading bindings
            self.core.wp_apic_load_graph.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
            self.core.wp_apic_load_graph.restype = ctypes.c_void_p
            self.core.wp_apic_load_graph_from_bytes.argtypes = [
                ctypes.c_void_p,  # context
                ctypes.c_void_p,  # data
                ctypes.c_size_t,  # size
                ctypes.POINTER(APICModuleBytes),  # modules
                ctypes.c_uint32,  # num_modules
                ctypes.c_int,  # device_type
            ]
            self.core.wp_apic_load_graph_from_bytes.restype = ctypes.c_void_p

            self.core.wp_apic_load_graph_ex.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_char_p,
            ]
            self.core.wp_apic_load_graph_ex.restype = ctypes.c_void_p
            self.core.wp_apic_destroy_graph.argtypes = [ctypes.c_void_p]
            self.core.wp_apic_destroy_graph.restype = None
            self.core.wp_apic_register_loaded_cpu_kernel.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            self.core.wp_apic_register_loaded_cpu_kernel.restype = None
            self.core.wp_apic_get_num_kernels.argtypes = [ctypes.c_void_p]
            self.core.wp_apic_get_num_kernels.restype = ctypes.c_int
            self.core.wp_apic_get_kernel_key.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self.core.wp_apic_get_kernel_key.restype = ctypes.c_char_p
            self.core.wp_apic_get_kernel_module_hash.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self.core.wp_apic_get_kernel_module_hash.restype = ctypes.c_char_p
            self.core.wp_apic_get_kernel_module_binary_filename.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self.core.wp_apic_get_kernel_module_binary_filename.restype = ctypes.c_char_p
            self.core.wp_apic_get_kernel_forward_name.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self.core.wp_apic_get_kernel_forward_name.restype = ctypes.c_char_p
            self.core.wp_apic_get_kernel_backward_name.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self.core.wp_apic_get_kernel_backward_name.restype = ctypes.c_char_p
            self.core.wp_apic_set_param.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t]
            self.core.wp_apic_set_param.restype = ctypes.c_bool
            self.core.wp_apic_get_param.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t]
            self.core.wp_apic_get_param.restype = ctypes.c_bool
            self.core.wp_apic_get_param_ptr.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            self.core.wp_apic_get_param_ptr.restype = ctypes.c_void_p
            self.core.wp_apic_get_cuda_graph.argtypes = [ctypes.c_void_p]
            self.core.wp_apic_get_cuda_graph.restype = ctypes.c_void_p
            self.core.wp_apic_get_cuda_graph_exec.argtypes = [ctypes.c_void_p]
            self.core.wp_apic_get_cuda_graph_exec.restype = ctypes.c_void_p
            self.core.wp_apic_get_num_params.argtypes = [ctypes.c_void_p]
            self.core.wp_apic_get_num_params.restype = ctypes.c_int
            self.core.wp_apic_get_param_name.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self.core.wp_apic_get_param_name.restype = ctypes.c_char_p
            self.core.wp_apic_get_param_size.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            self.core.wp_apic_get_param_size.restype = ctypes.c_size_t

            self.core.wp_array_copy_host.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_array_copy_host.restype = ctypes.c_bool
            self.core.wp_array_copy_device.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_array_copy_device.restype = ctypes.c_bool

            self.core.wp_array_fill_host.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
            self.core.wp_array_fill_host.restype = None
            self.core.wp_array_fill_device.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_int,
            ]
            self.core.wp_array_fill_device.restype = None

            self.core.wp_array_sum_double_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_array_sum_float_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_array_sum_double_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_array_sum_double_device.restype = ctypes.c_bool
            self.core.wp_array_sum_float_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_array_sum_float_device.restype = ctypes.c_bool

            self.core.wp_array_inner_double_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_array_inner_float_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_array_inner_float_accum_double_host.argtypes = self.core.wp_array_inner_float_host.argtypes
            self.core.wp_array_inner_float_accum_double_host.restype = None
            self.core.wp_array_inner_double_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_array_inner_double_device.restype = ctypes.c_bool
            self.core.wp_array_inner_float_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_array_inner_float_device.restype = ctypes.c_bool
            self.core.wp_array_inner_float_accum_double_device.argtypes = self.core.wp_array_inner_float_device.argtypes
            self.core.wp_array_inner_float_accum_double_device.restype = ctypes.c_bool

            self.core.wp_array_scan_int_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_bool,
            ]
            self.core.wp_array_scan_int64_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_bool,
            ]
            self.core.wp_array_scan_float_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_bool,
            ]
            self.core.wp_array_scan_double_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_bool,
            ]
            self.core.wp_array_scan_int_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_bool,
                ctypes.c_uint64,
                ctypes.c_size_t,
            ]
            self.core.wp_array_scan_int_device.restype = ctypes.c_bool
            self.core.wp_array_scan_int_device_temp_storage_size.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            self.core.wp_array_scan_int_device_temp_storage_size.restype = ctypes.c_bool
            self.core.wp_array_scan_int64_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_bool,
                ctypes.c_uint64,
                ctypes.c_size_t,
            ]
            self.core.wp_array_scan_int64_device.restype = ctypes.c_bool
            self.core.wp_array_scan_int64_device_temp_storage_size.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            self.core.wp_array_scan_int64_device_temp_storage_size.restype = ctypes.c_bool
            self.core.wp_array_scan_float_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_bool,
                ctypes.c_uint64,
                ctypes.c_size_t,
            ]
            self.core.wp_array_scan_float_device.restype = ctypes.c_bool
            self.core.wp_array_scan_float_device_temp_storage_size.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            self.core.wp_array_scan_float_device_temp_storage_size.restype = ctypes.c_bool
            self.core.wp_array_scan_double_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_bool,
                ctypes.c_uint64,
                ctypes.c_size_t,
            ]
            self.core.wp_array_scan_double_device.restype = ctypes.c_bool
            self.core.wp_array_scan_double_device_temp_storage_size.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            self.core.wp_array_scan_double_device_temp_storage_size.restype = ctypes.c_bool

            self.core.wp_radix_sort_pairs_int_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_radix_sort_pairs_int_host.restype = None
            self.core.wp_radix_sort_pairs_int_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_radix_sort_pairs_int_device.restype = ctypes.c_bool

            self.core.wp_radix_sort_pairs_uint_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_radix_sort_pairs_uint_host.restype = None
            self.core.wp_radix_sort_pairs_uint_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_radix_sort_pairs_uint_device.restype = ctypes.c_bool

            self.core.wp_radix_sort_pairs_float_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_radix_sort_pairs_float_host.restype = None
            self.core.wp_radix_sort_pairs_float_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_radix_sort_pairs_float_device.restype = ctypes.c_bool

            self.core.wp_radix_sort_pairs_double_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_radix_sort_pairs_double_host.restype = None
            self.core.wp_radix_sort_pairs_double_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_radix_sort_pairs_double_device.restype = ctypes.c_bool

            self.core.wp_radix_sort_pairs_int64_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_radix_sort_pairs_int64_host.restype = None
            self.core.wp_radix_sort_pairs_int64_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_radix_sort_pairs_int64_device.restype = ctypes.c_bool

            self.core.wp_radix_sort_pairs_uint64_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_radix_sort_pairs_uint64_host.restype = None
            self.core.wp_radix_sort_pairs_uint64_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_radix_sort_pairs_uint64_device.restype = ctypes.c_bool

            self.core.wp_segmented_sort_pairs_int_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
            ]
            self.core.wp_segmented_sort_pairs_int_host.restype = ctypes.c_bool
            self.core.wp_segmented_sort_pairs_int_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
            ]
            self.core.wp_segmented_sort_pairs_int_device.restype = ctypes.c_bool

            self.core.wp_segmented_sort_pairs_float_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
            ]
            self.core.wp_segmented_sort_pairs_float_host.restype = ctypes.c_bool
            self.core.wp_segmented_sort_pairs_float_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
            ]
            self.core.wp_segmented_sort_pairs_float_device.restype = ctypes.c_bool

            self.core.wp_runlength_encode_int_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
            ]
            self.core.wp_runlength_encode_int_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
            ]
            self.core.wp_runlength_encode_int_device.restype = ctypes.c_bool

            # Deterministic mode: sort scatter records and apply
            # component-wise segmented reduction for scalar/composite values.
            self.core.wp_deterministic_sort_reduce_workspace_size.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_deterministic_sort_reduce_workspace_size.restype = ctypes.c_size_t

            self.core.wp_deterministic_sort_reduce_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.c_size_t,
            ]
            self.core.wp_deterministic_sort_reduce_device.restype = None
            self.core.wp_deterministic_counter_scan_workspace_size.argtypes = [
                ctypes.c_int,
            ]
            self.core.wp_deterministic_counter_scan_workspace_size.restype = ctypes.c_size_t
            self.core.wp_deterministic_counter_scan_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.c_size_t,
            ]
            self.core.wp_deterministic_counter_scan_device.restype = None
            self.core.wp_deterministic_counter_writeback_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
            ]
            self.core.wp_deterministic_counter_writeback_device.restype = None
            self.core.wp_deterministic_counter_validate_replay_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.c_int,
            ]
            self.core.wp_deterministic_counter_validate_replay_device.restype = None
            self.core.wp_deterministic_accum_finalize_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
            self.core.wp_deterministic_accum_finalize_device.restype = ctypes.c_bool

            self.core.wp_bvh_create_host.restype = ctypes.c_uint64
            self.core.wp_bvh_create_host.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_int,
            ]

            self.core.wp_bvh_create_device.restype = ctypes.c_uint64
            self.core.wp_bvh_create_device.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_int,
            ]

            self.core.wp_bvh_destroy_host.argtypes = [ctypes.c_uint64]
            self.core.wp_bvh_destroy_device.argtypes = [ctypes.c_uint64]

            self.core.wp_bvh_refit_host.argtypes = [ctypes.c_uint64]
            self.core.wp_bvh_rebuild_host.argtypes = [ctypes.c_uint64, ctypes.c_int]
            self.core.wp_bvh_refit_device.argtypes = [ctypes.c_uint64]
            self.core.wp_bvh_rebuild_device.argtypes = [ctypes.c_uint64]

            self.core.wp_mesh_create_host.restype = ctypes.c_uint64
            self.core.wp_mesh_create_host.argtypes = [
                warp._src.types.array_t,
                warp._src.types.array_t,
                warp._src.types.array_t,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_int,
                warp._src.types.array_t,
            ]

            self.core.wp_mesh_create_device.restype = ctypes.c_uint64
            self.core.wp_mesh_create_device.argtypes = [
                ctypes.c_void_p,
                warp._src.types.array_t,
                warp._src.types.array_t,
                warp._src.types.array_t,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_int,
                warp._src.types.array_t,
            ]

            self.core.wp_mesh_destroy_host.argtypes = [ctypes.c_uint64]
            self.core.wp_mesh_destroy_device.argtypes = [ctypes.c_uint64]
            self.core.wp_mesh_check_indices_device.argtypes = [ctypes.c_void_p, warp._src.types.array_t, ctypes.c_int]
            self.core.wp_mesh_check_indices_device.restype = ctypes.c_int

            self.core.wp_mesh_refit_host.argtypes = [ctypes.c_uint64]
            self.core.wp_mesh_refit_host.restype = ctypes.c_int
            self.core.wp_mesh_refit_device.argtypes = [ctypes.c_uint64]
            self.core.wp_mesh_refit_device.restype = ctypes.c_int

            self.core.wp_mesh_set_points_host.argtypes = [ctypes.c_uint64, warp._src.types.array_t]
            self.core.wp_mesh_set_points_host.restype = ctypes.c_int
            self.core.wp_mesh_set_points_device.argtypes = [ctypes.c_uint64, warp._src.types.array_t]
            self.core.wp_mesh_set_points_device.restype = ctypes.c_int

            self.core.wp_mesh_set_velocities_host.argtypes = [ctypes.c_uint64, warp._src.types.array_t]
            self.core.wp_mesh_set_velocities_device.argtypes = [ctypes.c_uint64, warp._src.types.array_t]

            self.core.wp_mesh_get_points_ptr_host.argtypes = [ctypes.c_uint64]
            self.core.wp_mesh_get_points_ptr_host.restype = ctypes.c_uint64
            self.core.wp_mesh_get_velocities_ptr_host.argtypes = [ctypes.c_uint64]
            self.core.wp_mesh_get_velocities_ptr_host.restype = ctypes.c_uint64

            # Hash grid (type arg matches HashGridTypeId enum in hashgrid.cpp)
            self.core.wp_hash_grid_create_host.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            self.core.wp_hash_grid_create_host.restype = ctypes.c_uint64
            self.core.wp_hash_grid_destroy_host.argtypes = [ctypes.c_uint64, ctypes.c_int]
            self.core.wp_hash_grid_update_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_double,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            self.core.wp_hash_grid_reserve_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_bool,
            ]

            self.core.wp_hash_grid_create_device.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_hash_grid_create_device.restype = ctypes.c_uint64
            self.core.wp_hash_grid_destroy_device.argtypes = [ctypes.c_uint64, ctypes.c_int]
            self.core.wp_hash_grid_update_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_double,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            self.core.wp_hash_grid_reserve_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_bool,
            ]

            self.core.wp_volume_validate_host.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
            self.core.wp_volume_validate_host.restype = ctypes.c_int
            self.core.wp_volume_create_host.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_bool, ctypes.c_bool]
            self.core.wp_volume_create_host.restype = ctypes.c_uint64
            self.core.wp_volume_get_tiles_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_void_p,
            ]
            self.core.wp_volume_get_voxels_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_void_p,
            ]
            self.core.wp_volume_destroy_host.argtypes = [ctypes.c_uint64]
            self.core.wp_volume_from_tiles_host.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_float * 9,
                ctypes.c_float * 3,
                ctypes.c_bool,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_char_p,
                ctypes.c_bool,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
            ]
            self.core.wp_volume_from_tiles_host.restype = ctypes.c_uint64
            self.core.wp_volume_index_from_tiles_host.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_float * 9,
                ctypes.c_float * 3,
                ctypes.c_bool,
                ctypes.c_bool,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
            ]
            self.core.wp_volume_index_from_tiles_host.restype = ctypes.c_uint64
            self.core.wp_volume_from_active_voxels_host.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_float * 9,
                ctypes.c_float * 3,
                ctypes.c_bool,
                ctypes.c_bool,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
            ]
            self.core.wp_volume_from_active_voxels_host.restype = ctypes.c_uint64
            self.core.wp_volume_rebuild_from_tiles_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_float * 9,
                ctypes.c_float * 3,
                ctypes.c_bool,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_char_p,
                ctypes.c_void_p,
            ]
            self.core.wp_volume_rebuild_from_tiles_host.restype = None
            self.core.wp_volume_index_rebuild_from_tiles_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_float * 9,
                ctypes.c_float * 3,
                ctypes.c_bool,
                ctypes.c_void_p,
            ]
            self.core.wp_volume_index_rebuild_from_tiles_host.restype = None
            self.core.wp_volume_rebuild_from_active_voxels_host.argtypes = [
                ctypes.c_uint64,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_float * 9,
                ctypes.c_float * 3,
                ctypes.c_bool,
                ctypes.c_void_p,
            ]
            self.core.wp_volume_rebuild_from_active_voxels_host.restype = None

            self.core.wp_volume_create_device.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_bool,
                ctypes.c_bool,
            ]
            self.core.wp_volume_create_device.restype = ctypes.c_uint64
            self.core.wp_volume_get_tiles_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_void_p,
            ]
            self.core.wp_volume_get_voxels_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_void_p,
            ]
            self.core.wp_volume_destroy_device.argtypes = [ctypes.c_uint64]

            self.core.wp_volume_from_tiles_device.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_float * 9,
                ctypes.c_float * 3,
                ctypes.c_bool,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_char_p,
                ctypes.c_bool,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
            ]
            self.core.wp_volume_from_tiles_device.restype = ctypes.c_uint64
            self.core.wp_volume_index_from_tiles_device.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_float * 9,
                ctypes.c_float * 3,
                ctypes.c_bool,
                ctypes.c_bool,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
            ]
            self.core.wp_volume_index_from_tiles_device.restype = ctypes.c_uint64
            self.core.wp_volume_from_active_voxels_device.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_float * 9,
                ctypes.c_float * 3,
                ctypes.c_bool,
                ctypes.c_bool,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
            ]
            self.core.wp_volume_from_active_voxels_device.restype = ctypes.c_uint64
            self.core.wp_volume_rebuild_from_tiles_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_float * 9,
                ctypes.c_float * 3,
                ctypes.c_bool,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_char_p,
                ctypes.c_void_p,
            ]
            self.core.wp_volume_rebuild_from_tiles_device.restype = ctypes.c_bool
            self.core.wp_volume_index_rebuild_from_tiles_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_float * 9,
                ctypes.c_float * 3,
                ctypes.c_bool,
                ctypes.c_void_p,
            ]
            self.core.wp_volume_index_rebuild_from_tiles_device.restype = ctypes.c_bool
            self.core.wp_volume_rebuild_from_active_voxels_device.argtypes = [
                ctypes.c_uint64,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_float * 9,
                ctypes.c_float * 3,
                ctypes.c_bool,
                ctypes.c_void_p,
            ]
            self.core.wp_volume_rebuild_from_active_voxels_device.restype = ctypes.c_bool

            self.core.wp_volume_get_buffer_info.argtypes = [
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            self.core.wp_volume_get_voxel_size.argtypes = [
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
            ]
            self.core.wp_volume_get_tile_and_voxel_count.argtypes = [
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            self.core.wp_volume_get_active_stats.argtypes = [
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
            ]
            self.core.wp_volume_get_active_stats.restype = None
            self.core.wp_volume_get_grid_info.argtypes = [
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_float * 3,
                ctypes.c_float * 9,
                ctypes.c_char * 16,
            ]
            self.core.wp_volume_get_grid_info.restype = ctypes.c_void_p
            self.core.wp_volume_get_blind_data_count.argtypes = [
                ctypes.c_uint64,
            ]
            self.core.wp_volume_get_blind_data_count.restype = ctypes.c_uint64
            self.core.wp_volume_get_blind_data_info.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_char * 16,
            ]
            self.core.wp_volume_get_blind_data_info.restype = ctypes.c_void_p

            self.core.wp_texture_create_device.argtypes = [
                ctypes.c_void_p,  # context
                ctypes.c_int,  # ndim
                ctypes.POINTER(ctypes.c_int),  # shape [ndim]
                ctypes.c_int,  # num_channels
                ctypes.c_int,  # dtype
                ctypes.c_bool,  # surface_access
                ctypes.c_int,  # num_mip_levels
            ]
            self.core.wp_texture_create_device.restype = ctypes.c_uint64

            self.core.wp_texture_destroy_device.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_bool]
            self.core.wp_texture_destroy_device.restype = None

            self.core.wp_texture_get_mip_level_array_device.argtypes = [
                ctypes.c_void_p,  # context
                ctypes.c_uint64,  # mipmap_array_handle
                ctypes.c_int,  # level
            ]
            self.core.wp_texture_get_mip_level_array_device.restype = ctypes.c_uint64

            self.core.wp_texture_create_host.argtypes = [
                ctypes.c_int,  # ndim
                ctypes.c_int,  # num_mip_levels
                ctypes.POINTER(ctypes.c_int),  # mip_widths
                ctypes.POINTER(ctypes.c_int),  # mip_heights
                ctypes.POINTER(ctypes.c_int),  # mip_depths
                ctypes.c_int,  # num_channels
                ctypes.c_int,  # dtype
                ctypes.c_int,  # filter_mode
                ctypes.c_int,  # mip_filter_mode
                ctypes.POINTER(ctypes.c_int),  # address_modes [ndim]
                ctypes.c_bool,  # use_normalized_coords
                ctypes.POINTER(ctypes.c_void_p),  # mip_data_ptrs_out (void**)
            ]
            self.core.wp_texture_create_host.restype = ctypes.c_uint64

            self.core.wp_texture_destroy_host.argtypes = [ctypes.c_uint64]
            self.core.wp_texture_destroy_host.restype = None

            self.core.wp_texture_object_create_device.argtypes = [
                ctypes.c_void_p,  # context
                ctypes.c_uint64,  # array_handle
                ctypes.c_int,  # ndim
                ctypes.c_int,  # filter_mode
                ctypes.c_int,  # mip_filter_mode
                ctypes.POINTER(ctypes.c_int),  # address_modes [ndim]
                ctypes.c_bool,  # use_normalized_coords
                ctypes.c_int,  # num_mip_levels
            ]
            self.core.wp_texture_object_create_device.restype = ctypes.c_uint64

            self.core.wp_texture_object_destroy_device.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
            self.core.wp_texture_object_destroy_device.restype = None

            self.core.wp_surface_object_create_device.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
            self.core.wp_surface_object_create_device.restype = ctypes.c_uint64

            self.core.wp_surface_object_destroy_device.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
            self.core.wp_surface_object_destroy_device.restype = None

            self.core.wp_texture_copy_device.argtypes = [
                ctypes.c_void_p,  # context
                ctypes.c_uint,  # width_bytes
                ctypes.c_uint,  # height
                ctypes.c_uint,  # depth
                ctypes.c_int,  # dst_memory_type
                ctypes.c_uint64,  # dst_handle
                ctypes.c_uint,  # dst_pitch
                ctypes.c_uint,  # dst_height
                ctypes.c_int,  # src_memory_type
                ctypes.c_uint64,  # src_handle
                ctypes.c_uint,  # src_pitch
                ctypes.c_uint,  # src_height
                ctypes.c_void_p,  # stream
            ]
            self.core.wp_texture_copy_device.restype = ctypes.c_bool

            self.core.wp_texture_descriptor_from_cuda_array.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_void_p,
            ]
            self.core.wp_texture_descriptor_from_cuda_array.restype = ctypes.c_bool

            bsr_matrix_from_triplets_argtypes = [
                ctypes.c_int,  # block_size
                ctypes.c_int,  # scalar size in bytes
                ctypes.c_int,  # row_count
                ctypes.c_int,  # col_count
                ctypes.c_int,  # nnz_upper_bound
                ctypes.POINTER(ctypes.c_int),  # tpl_nnz
                ctypes.POINTER(ctypes.c_int),  # tpl_rows
                ctypes.POINTER(ctypes.c_int),  # tpl_cols
                ctypes.c_void_p,  # tpl_values
                ctypes.c_uint64,  # zero_value_mask
                ctypes.c_bool,  # masked
                ctypes.POINTER(ctypes.c_int),  # prefix sum of block count to sum for each bsr block
                ctypes.POINTER(ctypes.c_int),  # indices to ptriplet blocks to sum for each bsr block
                ctypes.POINTER(ctypes.c_int),  # bsr_offsets
                ctypes.POINTER(ctypes.c_int),  # bsr_row_counts
                ctypes.POINTER(ctypes.c_int),  # bsr_columns
            ]

            self.core.wp_bsr_matrix_from_triplets_host.argtypes = bsr_matrix_from_triplets_argtypes
            self.core.wp_bsr_matrix_from_triplets_device.restype = ctypes.c_bool
            self.core.wp_bsr_matrix_from_triplets_device.argtypes = bsr_matrix_from_triplets_argtypes

            bsr_transpose_argtypes = [
                ctypes.c_int,  # row_count
                ctypes.c_int,  # col count
                ctypes.c_int,  # nnz
                ctypes.POINTER(ctypes.c_int),  # bsr_offsets
                ctypes.POINTER(ctypes.c_int),  # bsr_row_counts
                ctypes.POINTER(ctypes.c_int),  # bsr_columns
                ctypes.POINTER(ctypes.c_int),  # transposed_bsr_offsets
                ctypes.POINTER(ctypes.c_int),  # transposed_bsr_row_counts
                ctypes.POINTER(ctypes.c_int),  # transposed_bsr_columns
                ctypes.POINTER(ctypes.c_int),  # src to dest block map
                ctypes.POINTER(ctypes.c_int),  # status
            ]
            self.core.wp_bsr_transpose_host.argtypes = bsr_transpose_argtypes
            self.core.wp_bsr_transpose_device.restype = ctypes.c_bool
            self.core.wp_bsr_transpose_device.argtypes = bsr_transpose_argtypes

            bsr_compress_inplace_argtypes = [
                ctypes.c_int,  # row_count
                ctypes.c_int,  # col_count
                ctypes.c_int,  # block_size
                ctypes.c_int,  # scalar size in bytes
                ctypes.c_int,  # scalar type code
                ctypes.c_int,  # nnz_upper_bound
                ctypes.c_bool,  # prune_numerical_zeros
                ctypes.c_uint64,  # zero_value_mask
                ctypes.c_bool,  # make_compact
                ctypes.POINTER(ctypes.c_int),  # bsr_offsets
                ctypes.POINTER(ctypes.c_int),  # bsr_row_counts
                ctypes.POINTER(ctypes.c_int),  # bsr_columns
                ctypes.c_void_p,  # bsr_values
                ctypes.c_bool,  # compress_values
            ]
            self.core.wp_bsr_compress_inplace_host.argtypes = bsr_compress_inplace_argtypes
            self.core.wp_bsr_compress_inplace_device.restype = ctypes.c_bool
            self.core.wp_bsr_compress_inplace_device.argtypes = bsr_compress_inplace_argtypes

            self.core.wp_is_cuda_enabled.argtypes = None
            self.core.wp_is_cuda_enabled.restype = ctypes.c_int
            self.core.wp_is_cuda_compatibility_enabled.argtypes = None
            self.core.wp_is_cuda_compatibility_enabled.restype = ctypes.c_int
            self.core.wp_is_mathdx_enabled.argtypes = None
            self.core.wp_is_mathdx_enabled.restype = ctypes.c_int
            self.core.wp_is_debug_enabled.argtypes = None
            self.core.wp_is_debug_enabled.restype = ctypes.c_int

            self.core.wp_cuda_driver_version.argtypes = None
            self.core.wp_cuda_driver_version.restype = ctypes.c_int
            self.core.wp_cuda_toolkit_version.argtypes = None
            self.core.wp_cuda_toolkit_version.restype = ctypes.c_int
            self.core.wp_cuda_driver_is_initialized.argtypes = None
            self.core.wp_cuda_driver_is_initialized.restype = ctypes.c_bool

            self.core.wp_nvrtc_supported_arch_count.argtypes = None
            self.core.wp_nvrtc_supported_arch_count.restype = ctypes.c_int
            self.core.wp_nvrtc_supported_archs.argtypes = [ctypes.POINTER(ctypes.c_int)]
            self.core.wp_nvrtc_supported_archs.restype = None

            self.core.wp_cuda_device_get_count.argtypes = None
            self.core.wp_cuda_device_get_count.restype = ctypes.c_int
            self.core.wp_cuda_device_get_primary_context.argtypes = [ctypes.c_int]
            self.core.wp_cuda_device_get_primary_context.restype = ctypes.c_void_p
            self.core.wp_cuda_device_get_name.argtypes = [ctypes.c_int]
            self.core.wp_cuda_device_get_name.restype = ctypes.c_char_p
            self.core.wp_cuda_device_get_arch.argtypes = [ctypes.c_int]
            self.core.wp_cuda_device_get_arch.restype = ctypes.c_int
            self.core.wp_cuda_device_get_sm_count.argtypes = [ctypes.c_int]
            self.core.wp_cuda_device_get_sm_count.restype = ctypes.c_int
            self.core.wp_cuda_device_get_max_shared_memory.argtypes = [ctypes.c_int]
            self.core.wp_cuda_device_get_max_shared_memory.restype = ctypes.c_int
            self.core.wp_cuda_device_is_uva.argtypes = [ctypes.c_int]
            self.core.wp_cuda_device_is_uva.restype = ctypes.c_int
            self.core.wp_cuda_device_get_pageable_memory_access.argtypes = [ctypes.c_int]
            self.core.wp_cuda_device_get_pageable_memory_access.restype = ctypes.c_int
            self.core.wp_cuda_device_get_direct_managed_mem_access_from_host.argtypes = [ctypes.c_int]
            self.core.wp_cuda_device_get_direct_managed_mem_access_from_host.restype = ctypes.c_int
            self.core.wp_cuda_device_get_host_native_atomic_supported.argtypes = [ctypes.c_int]
            self.core.wp_cuda_device_get_host_native_atomic_supported.restype = ctypes.c_int
            self.core.wp_cuda_device_get_managed_memory_supported.argtypes = [ctypes.c_int]
            self.core.wp_cuda_device_get_managed_memory_supported.restype = ctypes.c_int
            self.core.wp_cuda_device_get_concurrent_managed_access_supported.argtypes = [ctypes.c_int]
            self.core.wp_cuda_device_get_concurrent_managed_access_supported.restype = ctypes.c_int
            self.core.wp_cuda_pointer_get_memory_kind.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_cuda_pointer_get_memory_kind.restype = ctypes.c_int
            self.core.wp_cuda_device_is_mempool_supported.argtypes = [ctypes.c_int]
            self.core.wp_cuda_device_is_mempool_supported.restype = ctypes.c_int
            self.core.wp_cuda_device_is_ipc_supported.argtypes = [ctypes.c_int]
            self.core.wp_cuda_device_is_ipc_supported.restype = ctypes.c_int
            self.core.wp_cuda_device_set_mempool_release_threshold.argtypes = [ctypes.c_int, ctypes.c_uint64]
            self.core.wp_cuda_device_set_mempool_release_threshold.restype = ctypes.c_int
            self.core.wp_cuda_device_get_mempool_release_threshold.argtypes = [ctypes.c_int]
            self.core.wp_cuda_device_get_mempool_release_threshold.restype = ctypes.c_uint64
            self.core.wp_cuda_device_get_mempool_used_mem_current.argtypes = [ctypes.c_int]
            self.core.wp_cuda_device_get_mempool_used_mem_current.restype = ctypes.c_uint64
            self.core.wp_cuda_device_get_mempool_used_mem_high.argtypes = [ctypes.c_int]
            self.core.wp_cuda_device_get_mempool_used_mem_high.restype = ctypes.c_uint64
            self.core.wp_cuda_device_reset_mempool_used_mem_high.argtypes = [ctypes.c_int]
            self.core.wp_cuda_device_reset_mempool_used_mem_high.restype = ctypes.c_int
            self.core.wp_cuda_device_get_graph_mem_current.argtypes = [ctypes.c_int]
            self.core.wp_cuda_device_get_graph_mem_current.restype = ctypes.c_uint64
            self.core.wp_cuda_device_graph_mem_trim.argtypes = [ctypes.c_int]
            self.core.wp_cuda_device_graph_mem_trim.restype = None
            self.core.wp_cuda_device_get_memory_info.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_cuda_device_get_memory_info.restype = None
            self.core.wp_cuda_device_get_uuid.argtypes = [ctypes.c_int, ctypes.c_char * 16]
            self.core.wp_cuda_device_get_uuid.restype = None
            self.core.wp_cuda_device_get_pci_domain_id.argtypes = [ctypes.c_int]
            self.core.wp_cuda_device_get_pci_domain_id.restype = ctypes.c_int
            self.core.wp_cuda_device_get_pci_bus_id.argtypes = [ctypes.c_int]
            self.core.wp_cuda_device_get_pci_bus_id.restype = ctypes.c_int
            self.core.wp_cuda_device_get_pci_device_id.argtypes = [ctypes.c_int]
            self.core.wp_cuda_device_get_pci_device_id.restype = ctypes.c_int

            self.core.wp_cuda_context_get_current.argtypes = None
            self.core.wp_cuda_context_get_current.restype = ctypes.c_void_p
            self.core.wp_cuda_context_set_current.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_context_set_current.restype = None
            self.core.wp_cuda_context_push_current.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_context_push_current.restype = None
            self.core.wp_cuda_context_pop_current.argtypes = None
            self.core.wp_cuda_context_pop_current.restype = None
            self.core.wp_cuda_context_create.argtypes = [ctypes.c_int]
            self.core.wp_cuda_context_create.restype = ctypes.c_void_p
            self.core.wp_cuda_context_destroy.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_context_destroy.restype = None
            self.core.wp_cuda_context_synchronize.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_context_synchronize.restype = ctypes.c_bool
            self.core.wp_cuda_context_check.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_context_check.restype = ctypes.c_uint64

            self.core.wp_cuda_profiler_start.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_profiler_start.restype = ctypes.c_bool
            self.core.wp_cuda_profiler_stop.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_profiler_stop.restype = ctypes.c_bool

            self.core.wp_cuda_context_get_device_ordinal.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_context_get_device_ordinal.restype = ctypes.c_int
            self.core.wp_cuda_context_is_primary.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_context_is_primary.restype = ctypes.c_int
            self.core.wp_cuda_context_get_stream.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_context_get_stream.restype = ctypes.c_void_p
            self.core.wp_cuda_context_set_stream.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
            self.core.wp_cuda_context_set_stream.restype = None

            # peer access
            self.core.wp_cuda_is_peer_access_supported.argtypes = [ctypes.c_int, ctypes.c_int]
            self.core.wp_cuda_is_peer_access_supported.restype = ctypes.c_int
            self.core.wp_cuda_is_peer_access_enabled.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_cuda_is_peer_access_enabled.restype = ctypes.c_int
            self.core.wp_cuda_set_peer_access_enabled.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
            self.core.wp_cuda_set_peer_access_enabled.restype = ctypes.c_int
            self.core.wp_cuda_is_mempool_access_enabled.argtypes = [ctypes.c_int, ctypes.c_int]
            self.core.wp_cuda_is_mempool_access_enabled.restype = ctypes.c_int
            self.core.wp_cuda_set_mempool_access_enabled.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
            self.core.wp_cuda_set_mempool_access_enabled.restype = ctypes.c_int

            # inter-process communication
            self.core.wp_cuda_ipc_get_mem_handle.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char)]
            self.core.wp_cuda_ipc_get_mem_handle.restype = None
            self.core.wp_cuda_ipc_open_mem_handle.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char)]
            self.core.wp_cuda_ipc_open_mem_handle.restype = ctypes.c_void_p
            self.core.wp_cuda_ipc_close_mem_handle.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_ipc_close_mem_handle.restype = None
            self.core.wp_cuda_ipc_get_event_handle.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_char),
            ]
            self.core.wp_cuda_ipc_get_event_handle.restype = None
            self.core.wp_cuda_ipc_open_event_handle.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char)]
            self.core.wp_cuda_ipc_open_event_handle.restype = ctypes.c_void_p

            self.core.wp_cuda_stream_create.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self.core.wp_cuda_stream_create.restype = ctypes.c_void_p
            self.core.wp_cuda_stream_destroy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_cuda_stream_destroy.restype = None
            self.core.wp_cuda_stream_query.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_stream_query.restype = ctypes.c_int
            self.core.wp_cuda_stream_register.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_cuda_stream_register.restype = None
            self.core.wp_cuda_stream_unregister.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_cuda_stream_unregister.restype = None
            self.core.wp_cuda_stream_synchronize.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_stream_synchronize.restype = ctypes.c_bool
            self.core.wp_cuda_stream_wait_event.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool]
            self.core.wp_cuda_stream_wait_event.restype = None
            self.core.wp_cuda_stream_wait_stream.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_bool,
            ]
            self.core.wp_cuda_stream_wait_stream.restype = None
            self.core.wp_cuda_stream_is_capturing.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_stream_is_capturing.restype = ctypes.c_int
            self.core.wp_cuda_stream_is_blocking.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_stream_is_blocking.restype = ctypes.c_int
            self.core.wp_cuda_thread_exchange_capture_mode.argtypes = [ctypes.c_int]
            self.core.wp_cuda_thread_exchange_capture_mode.restype = ctypes.c_int
            self.core.wp_cuda_stream_get_capture_id.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_stream_get_capture_id.restype = ctypes.c_uint64
            self.core.wp_cuda_stream_get_capture_dependencies.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_size_t),
            ]
            self.core.wp_cuda_stream_get_capture_dependencies.restype = ctypes.c_bool
            self.core.wp_cuda_stream_set_capture_dependencies.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_size_t,
            ]
            self.core.wp_cuda_stream_set_capture_dependencies.restype = ctypes.c_bool
            self.core.wp_cuda_stream_get_priority.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_stream_get_priority.restype = ctypes.c_int

            self.core.wp_cuda_event_create.argtypes = [ctypes.c_void_p, ctypes.c_uint]
            self.core.wp_cuda_event_create.restype = ctypes.c_void_p
            self.core.wp_cuda_event_destroy.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_event_destroy.restype = None
            self.core.wp_cuda_event_query.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_event_query.restype = ctypes.c_int
            self.core.wp_cuda_event_record.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool]
            self.core.wp_cuda_event_record.restype = ctypes.c_bool
            self.core.wp_cuda_event_synchronize.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_event_synchronize.restype = ctypes.c_bool
            self.core.wp_cuda_event_elapsed_time.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_cuda_event_elapsed_time.restype = ctypes.c_float

            self.core.wp_cuda_graph_begin_capture.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.core.wp_cuda_graph_begin_capture.restype = ctypes.c_bool
            self.core.wp_cuda_graph_end_capture.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self.core.wp_cuda_graph_end_capture.restype = ctypes.c_bool

            self.core.wp_cuda_graph_create_exec.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self.core.wp_cuda_graph_create_exec.restype = ctypes.c_bool

            self.core.wp_capture_debug_dot_print.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
            self.core.wp_capture_debug_dot_print.restype = ctypes.c_bool

            self.core.wp_cuda_graph_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_cuda_graph_launch.restype = ctypes.c_bool
            self.core.wp_cuda_graph_exec_destroy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_cuda_graph_exec_destroy.restype = ctypes.c_bool

            self.core.wp_cuda_graph_destroy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_cuda_graph_destroy.restype = ctypes.c_bool

            self.core.wp_cuda_graph_insert_if_else.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_bool,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self.core.wp_cuda_graph_insert_if_else.restype = ctypes.c_bool

            self.core.wp_cuda_graph_insert_while.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_bool,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            self.core.wp_cuda_graph_insert_while.restype = ctypes.c_bool

            self.core.wp_cuda_graph_set_condition.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_bool,
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_uint64,
            ]
            self.core.wp_cuda_graph_set_condition.restype = ctypes.c_bool

            self.core.wp_cuda_graph_pause_capture.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self.core.wp_cuda_graph_pause_capture.restype = ctypes.c_bool

            self.core.wp_cuda_graph_resume_capture.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            self.core.wp_cuda_graph_resume_capture.restype = ctypes.c_bool

            self.core.wp_cuda_graph_insert_child_graph.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            self.core.wp_cuda_graph_insert_child_graph.restype = ctypes.c_bool

            self.core.wp_cuda_graph_check_conditional_body.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_graph_check_conditional_body.restype = ctypes.c_bool

            self.core.wp_cuda_graph_insert_memcpy.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
            ]
            self.core.wp_cuda_graph_insert_memcpy.restype = ctypes.c_void_p

            self.core.wp_cuda_graph_insert_memcpy_batch.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
            self.core.wp_cuda_graph_insert_memcpy_batch.restype = ctypes.c_bool

            self.core.wp_cuda_graph_update_memcpy.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
            ]
            self.core.wp_cuda_graph_update_memcpy.restype = ctypes.c_bool

            self.core.wp_cuda_graph_update_memcpy_batch.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
            ]
            self.core.wp_cuda_graph_update_memcpy_batch.restype = ctypes.c_bool

            self.core.wp_cuda_graph_insert_alloc_node.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            self.core.wp_cuda_graph_insert_alloc_node.restype = ctypes.c_void_p
            self.core.wp_cuda_graph_insert_free_node.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_cuda_graph_insert_free_node.restype = ctypes.c_void_p
            self.core.wp_cuda_graph_insert_empty_node.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_graph_insert_empty_node.restype = ctypes.c_void_p
            self.core.wp_cuda_graph_node_depends_on.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_cuda_graph_node_depends_on.restype = ctypes.c_int
            self.core.wp_cuda_graph_alloc_query.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_cuda_graph_alloc_query.restype = ctypes.c_int

            self.core.wp_cuda_compile_program.argtypes = [
                ctypes.c_char_p,  # cuda_src
                ctypes.c_char_p,  # program name
                ctypes.c_int,  # arch
                ctypes.c_char_p,  # arch_suffix
                ctypes.c_char_p,  # include_dir
                ctypes.c_int,  # num_cuda_include_dirs
                ctypes.POINTER(ctypes.c_char_p),  # cuda include dirs
                ctypes.c_bool,  # debug
                ctypes.c_int,  # optimization_level
                ctypes.c_bool,  # verbose
                ctypes.c_bool,  # verify_fp
                ctypes.c_bool,  # fast_math
                ctypes.c_bool,  # fuse_fp
                ctypes.c_bool,  # lineinfo
                ctypes.c_bool,  # compile_time_trace
                ctypes.c_bool,  # precompiled_headers
                ctypes.c_char_p,  # output_path
                ctypes.c_char_p,  # kernel_cache_dir
                ctypes.c_size_t,  # num_ltoirs
                ctypes.POINTER(ctypes.c_char_p),  # ltoirs
                ctypes.POINTER(ctypes.c_size_t),  # ltoir_sizes
                ctypes.POINTER(ctypes.c_int),  # ltoir_input_types, each of type nvJitLinkInputType
            ]
            self.core.wp_cuda_compile_program.restype = ctypes.c_size_t

            self.core.wp_cuda_compile_fft.argtypes = [
                ctypes.c_char_p,  # lto
                ctypes.c_char_p,  # function name
                ctypes.c_int,  # num include dirs
                ctypes.POINTER(ctypes.c_char_p),  # include dirs
                ctypes.c_char_p,  # mathdx include dir
                ctypes.c_int,  # arch
                ctypes.c_int,  # size
                ctypes.c_int,  # ept
                ctypes.c_int,  # direction
                ctypes.c_int,  # precision
                ctypes.POINTER(ctypes.c_int),  # smem (out)
            ]
            self.core.wp_cuda_compile_fft.restype = ctypes.c_bool

            self.core.wp_cuda_compile_dot.argtypes = [
                ctypes.c_char_p,  # lto
                ctypes.c_char_p,  # function name
                ctypes.c_int,  # num include dirs
                ctypes.POINTER(ctypes.c_char_p),  # include dirs
                ctypes.c_char_p,  # mathdx include dir
                ctypes.c_int,  # arch
                ctypes.c_int,  # M
                ctypes.c_int,  # N
                ctypes.c_int,  # K
                ctypes.c_int,  # a_precision
                ctypes.c_int,  # b_precision
                ctypes.c_int,  # c_precision
                ctypes.c_int,  # type
                ctypes.c_int,  # a_arrangement
                ctypes.c_int,  # b_arrangement
                ctypes.c_int,  # c_arrangement
                ctypes.c_int,  # num threads
                ctypes.c_int,  # lda
                ctypes.c_int,  # ldb
                ctypes.c_int,  # ldc
                ctypes.c_int,  # alignment_A (bytes; the operator is set only when all three are > 0)
                ctypes.c_int,  # alignment_B
                ctypes.c_int,  # alignment_C
                ctypes.c_int,  # enable_static_block_dim (0/1)
                ctypes.c_int,  # suppress_errors (0/1): no error print when cuBLASDx rejects the configuration
            ]
            self.core.wp_cuda_compile_dot.restype = ctypes.c_bool

            self.core.wp_cuda_compile_solver.argtypes = [
                ctypes.c_char_p,  # universal fatbin
                ctypes.c_char_p,  # lto
                ctypes.c_char_p,  # function name
                ctypes.c_int,  # num include dirs
                ctypes.POINTER(ctypes.c_char_p),  # include dirs
                ctypes.c_char_p,  # mathdx include dir
                ctypes.c_int,  # arch
                ctypes.c_int,  # M
                ctypes.c_int,  # N
                ctypes.c_int,  # NRHS
                ctypes.c_int,  # function
                ctypes.c_int,  # side
                ctypes.c_int,  # diag
                ctypes.c_int,  # precision
                ctypes.c_int,  # a_arrangement
                ctypes.c_int,  # b_arrangement
                ctypes.c_int,  # fill_mode
                ctypes.c_int,  # num threads
            ]
            self.core.wp_cuda_compile_solver.restype = ctypes.c_bool

            self.core.wp_cuda_load_module.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            self.core.wp_cuda_load_module.restype = ctypes.c_void_p

            self.core.wp_cuda_unload_module.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_cuda_unload_module.restype = None

            self.core.wp_cuda_get_kernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
            self.core.wp_cuda_get_kernel.restype = ctypes.c_void_p

            self.core.wp_cuda_get_max_shared_memory.argtypes = [ctypes.c_void_p]
            self.core.wp_cuda_get_max_shared_memory.restype = ctypes.c_int

            self.core.wp_cuda_configure_kernel_shared_memory.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self.core.wp_cuda_configure_kernel_shared_memory.restype = ctypes.c_bool

            self.core.wp_cuda_get_kernel_static_shared_memory.argtypes = [
                ctypes.c_void_p,  # context
                ctypes.c_void_p,  # kernel (CUfunction)
            ]
            self.core.wp_cuda_get_kernel_static_shared_memory.restype = ctypes.c_int

            self.core.wp_cuda_get_kernel_properties.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_int,
            ]
            self.core.wp_cuda_get_kernel_properties.restype = ctypes.c_bool

            self.core.wp_cuda_set_kernel_cluster_attrs.argtypes = [
                ctypes.c_void_p,  # kernel (CUfunction)
                ctypes.c_int,  # cx
                ctypes.c_int,  # cy
                ctypes.c_int,  # cz
            ]
            self.core.wp_cuda_set_kernel_cluster_attrs.restype = ctypes.c_bool

            self.core.wp_cuda_get_max_cluster_dim.argtypes = [
                ctypes.c_void_p,  # context
                ctypes.c_void_p,  # kernel (CUfunction)
                ctypes.c_int,  # block_dim
                ctypes.c_int,  # dynamic_smem_bytes
            ]
            self.core.wp_cuda_get_max_cluster_dim.restype = ctypes.c_int

            self.core.wp_cuda_get_suggested_block_size.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
            ]
            self.core.wp_cuda_get_suggested_block_size.restype = ctypes.c_bool

            self.core.wp_cuda_launch_kernel.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,  # max_blocks
                ctypes.c_int,  # block_dim
                ctypes.c_int,  # grid_stride (1 = grid-stride loop kernel, 0 = lean 3D kernel)
                ctypes.c_int,  # cluster_dim
                ctypes.c_int,  # shared_memory_bytes
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
                ctypes.c_void_p,  # const APICLaunchInfo* (NULL when not recording)
            ]
            self.core.wp_cuda_launch_kernel.restype = ctypes.c_size_t

            self.core.wp_cuda_graphics_map.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_cuda_graphics_map.restype = ctypes.c_bool
            self.core.wp_cuda_graphics_unmap.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_cuda_graphics_unmap.restype = None
            self.core.wp_cuda_graphics_device_ptr_and_size.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_size_t),
            ]
            self.core.wp_cuda_graphics_device_ptr_and_size.restype = None
            self.core.wp_cuda_graphics_register_gl_buffer.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint]
            self.core.wp_cuda_graphics_register_gl_buffer.restype = ctypes.c_void_p
            self.core.wp_cuda_graphics_register_gl_image.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint,
            ]
            self.core.wp_cuda_graphics_register_gl_image.restype = ctypes.c_void_p
            self.core.wp_cuda_graphics_sub_resource_get_mapped_array.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.c_uint,
            ]
            self.core.wp_cuda_graphics_sub_resource_get_mapped_array.restype = ctypes.c_uint64
            self.core.wp_cuda_graphics_unregister_resource.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.core.wp_cuda_graphics_unregister_resource.restype = None

            self.core.wp_cuda_timing_begin.argtypes = [ctypes.c_int]
            self.core.wp_cuda_timing_begin.restype = None
            self.core.wp_cuda_timing_get_result_count.argtypes = []
            self.core.wp_cuda_timing_get_result_count.restype = int
            self.core.wp_cuda_timing_end.argtypes = [ctypes.POINTER(timing_result_t), ctypes.c_int]
            self.core.wp_cuda_timing_end.restype = None

            self.core.wp_graph_coloring.argtypes = [
                ctypes.c_int,
                warp._src.types.array_t,
                ctypes.c_int,
                warp._src.types.array_t,
            ]
            self.core.wp_graph_coloring.restype = ctypes.c_int

            self.core.wp_balance_coloring.argtypes = [
                ctypes.c_int,
                warp._src.types.array_t,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_int,
                warp._src.types.array_t,
                ctypes.POINTER(ctypes.c_int),
            ]
            self.core.wp_balance_coloring.restype = ctypes.c_float

            self.core.wp_init.argtypes = [ctypes.c_char_p]
            self.core.wp_init.restype = ctypes.c_int

        except AttributeError as e:
            raise RuntimeError(f"Setting C-types for {warp_lib} failed. It may need rebuilding.") from e

        # Diagnostics query functions
        for name, restype in [
            ("wp_nanovdb_version", ctypes.c_char_p),
            ("wp_host_compiler_version", ctypes.c_char_p),
            ("wp_libmathdx_version", ctypes.c_char_p),
            ("wp_nvrtc_version", ctypes.c_int),
            ("wp_is_cubql_enabled", ctypes.c_int),
            ("wp_is_verify_fp_enabled", ctypes.c_int),
            ("wp_is_fast_math_enabled", ctypes.c_int),
        ]:
            getattr(self.core, name).argtypes = []
            getattr(self.core, name).restype = restype

        # Initialize with version verification
        error = self.core.wp_init(warp.config.version.encode("utf-8"))

        if error != 0:
            native_error_ptr = self.core.wp_get_error_string()
            native_error = native_error_ptr.decode("utf-8") if native_error_ptr else "unknown"
            raise RuntimeError(
                f"Warp initialization failed with error code {error} for Warp version {warp.config.version}: "
                f"{native_error}"
            )

        self.device_map = {}  # device lookup by alias
        self.context_map = {}  # device lookup by context

        # register CPU device
        cpu_name = platform.processor()
        if not cpu_name:
            cpu_name = "CPU"
        self.cpu_device = Device(self, "cpu")
        self.device_map["cpu"] = self.cpu_device
        self.context_map[None] = self.cpu_device

        self.is_cuda_enabled = bool(self.core.wp_is_cuda_enabled())
        self.is_cuda_compatibility_enabled = bool(self.core.wp_is_cuda_compatibility_enabled())

        self.toolkit_version = None  # CTK version used to build the core lib
        self.driver_version = None  # installed driver version
        self.min_driver_version = None  # minimum required driver version

        self._pch_dirs: dict[int, tempfile.TemporaryDirectory] = {}
        self._pch_dirs_lock = threading.Lock()

        self.cuda_devices = []
        self.cuda_primary_devices = []
        self.cuda_peer_access_enabled = {}
        self.cuda_mempool_access_enabled = {}
        self.nvrtc_supported_archs = set()

        cuda_device_count = 0

        if self.is_cuda_enabled:
            # get CUDA Toolkit and driver versions
            toolkit_version = self.core.wp_cuda_toolkit_version()
            self.toolkit_version = (toolkit_version // 1000, (toolkit_version % 1000) // 10)

            if self.core.wp_cuda_driver_is_initialized():
                # save versions as tuples, e.g., (12, 4)
                driver_version = self.core.wp_cuda_driver_version()
                self.driver_version = (driver_version // 1000, (driver_version % 1000) // 10)
            else:
                self.driver_version = None

            # determine minimum required driver version
            if self.is_cuda_compatibility_enabled:
                # we can rely on minor version compatibility, but 11.4 is the absolute minimum required from the driver
                if self.toolkit_version[0] > 11:
                    self.min_driver_version = (self.toolkit_version[0], 0)
                else:
                    self.min_driver_version = (11, 4)
            else:
                # we can't rely on minor version compatibility, so the driver can't be older than the toolkit
                self.min_driver_version = self.toolkit_version

            # NVRTC is statically linked — arch query works without a driver
            num_archs = self.core.wp_nvrtc_supported_arch_count()
            if num_archs > 0:
                archs = (ctypes.c_int * num_archs)()
                self.core.wp_nvrtc_supported_archs(archs)
                self.nvrtc_supported_archs = set(archs)

            # device enumeration requires the CUDA driver
            if self.driver_version is not None and self.driver_version >= self.min_driver_version:
                # get CUDA device count
                cuda_device_count = self.core.wp_cuda_device_get_count()

                # register primary CUDA devices
                for i in range(cuda_device_count):
                    alias = f"cuda:{i}"
                    device = Device(self, alias, ordinal=i, is_primary=True)
                    self.cuda_devices.append(device)
                    self.cuda_primary_devices.append(device)
                    self.device_map[alias] = device

                # count known non-primary contexts on each physical device so we can
                # give them reasonable aliases (e.g., "cuda:0.0", "cuda:0.1")
                self.cuda_custom_context_count = [0] * cuda_device_count

        # set default device
        if cuda_device_count > 0:
            # stick with the current cuda context, if one is bound
            initial_context = self.core.wp_cuda_context_get_current()
            if initial_context is not None:
                self.set_default_device("cuda")
                # if this is a non-primary context that was just registered, update the device count
                cuda_device_count = len(self.cuda_devices)
            else:
                self.set_default_device("cuda:0")

            # the minimum PTX architecture that supports all of Warp's features
            self.default_ptx_arch = 75

            # Update the default PTX architecture based on devices present in the system.
            # Use the lowest architecture among devices that meet the minimum architecture requirement.
            # Devices below the required minimum will use the highest architecture they support.
            try:
                self.default_ptx_arch = min(
                    d.arch
                    for d in self.cuda_devices
                    if d.arch >= self.default_ptx_arch and d.arch in self.nvrtc_supported_archs
                )
            except ValueError:
                pass  # no eligible NVRTC-supported arch ≥ default, retain existing
        else:
            self.set_default_device("cpu")
            if self.nvrtc_supported_archs:
                # NVRTC available but no devices/driver — enable offline compilation
                self.default_ptx_arch = warp.config.ptx_target_arch if warp.config.ptx_target_arch is not None else 75
            else:
                self.default_ptx_arch = None

        # initialize kernel cache
        warp._src.build.init_kernel_cache(warp.config.kernel_cache_dir)

        # global tape
        self.tape = None

        # print device and version information
        if warp.config.log_level <= warp.LOG_INFO:
            greeting = []

            greeting.append(f"Warp {warp.config.version} initialized:")

            # Add git commit hash to greeting if available
            if warp.config._git_commit_hash is not None:
                greeting.append(f"   Git commit: {warp.config._git_commit_hash}")

            if cuda_device_count > 0:
                # print CUDA version info
                greeting.append(
                    f"   CUDA Toolkit {self.toolkit_version[0]}.{self.toolkit_version[1]}, Driver {self.driver_version[0]}.{self.driver_version[1]}"
                )
            else:
                # briefly explain lack of CUDA devices
                if not self.is_cuda_enabled:
                    # Warp was compiled without CUDA support
                    greeting.append("   CUDA not enabled in this build")
                elif self.driver_version is None:
                    if self.nvrtc_supported_archs:
                        greeting.append(
                            f"   CUDA Toolkit {self.toolkit_version[0]}.{self.toolkit_version[1]}"
                            ", CUDA driver not available (NVRTC compilation available)"
                        )
                    else:
                        greeting.append("   CUDA driver not found or failed to initialize")
                elif self.driver_version < self.min_driver_version:
                    # insufficient CUDA driver version
                    greeting.append(
                        f"   CUDA Toolkit {self.toolkit_version[0]}.{self.toolkit_version[1]}, Driver {self.driver_version[0]}.{self.driver_version[1]}"
                        " (insufficient CUDA driver version!)"
                    )
                else:
                    # CUDA is supported, but no devices are available
                    greeting.append("   CUDA devices not available")
            greeting.append("   Devices:")
            alias_str = f'"{self.cpu_device.alias}"'
            name_str = f'"{self.cpu_device.name}"'
            greeting.append(f"     {alias_str:10s} : {name_str}")
            for cuda_device in self.cuda_devices:
                alias_str = f'"{cuda_device.alias}"'
                if cuda_device.is_primary:
                    name_str = f'"{cuda_device.name}"'
                    arch_str = f"sm_{cuda_device.arch}"
                    mem_str = f"{cuda_device.total_memory / 1024 / 1024 / 1024:.0f} GiB"
                    if cuda_device.is_mempool_supported:
                        if cuda_device.is_mempool_enabled:
                            mempool_str = "mempool enabled"
                        else:
                            mempool_str = "mempool supported"
                    else:
                        mempool_str = "mempool not supported"
                    greeting.append(f"     {alias_str:10s} : {name_str} ({mem_str}, {arch_str}, {mempool_str})")
                else:
                    primary_alias_str = f'"{self.cuda_primary_devices[cuda_device.ordinal].alias}"'
                    greeting.append(f"     {alias_str:10s} : Non-primary context on device {primary_alias_str}")
            if cuda_device_count > 1:
                # check peer access support
                access_matrix = []
                all_accessible = True
                none_accessible = True
                for i in range(cuda_device_count):
                    target_device = self.cuda_devices[i]
                    access_vector = []
                    for j in range(cuda_device_count):
                        if i == j:
                            access_vector.append(1)
                        else:
                            peer_device = self.cuda_devices[j]
                            can_access = self.core.wp_cuda_is_peer_access_supported(
                                target_device.ordinal, peer_device.ordinal
                            )
                            access_vector.append(can_access)
                            all_accessible = all_accessible and can_access
                            none_accessible = none_accessible and not can_access
                    access_matrix.append(access_vector)
                greeting.append("   CUDA peer access:")
                if all_accessible:
                    greeting.append("     Supported fully (all-directional)")
                elif none_accessible:
                    greeting.append("     Not supported")
                else:
                    greeting.append("     Supported partially (see access matrix)")
                    # print access matrix
                    for i in range(cuda_device_count):
                        alias_str = f'"{self.cuda_devices[i].alias}"'
                        greeting.append(f"     {alias_str:10s} : {access_matrix[i]}")
            greeting.append("   Kernel cache:")
            greeting.append(f"     {warp.config.kernel_cache_dir}")

            log_info("\n".join(greeting))

        if cuda_device_count > 0:
            # ensure initialization did not change the initial context (e.g. querying available memory)
            self.core.wp_cuda_context_set_current(initial_context)

            # detect possible misconfiguration of the system
            devices_without_uva = []
            devices_without_mempool = []
            for cuda_device in self.cuda_primary_devices:
                if not cuda_device.is_uva:
                    devices_without_uva.append(cuda_device)
                if not cuda_device.is_mempool_supported:
                    devices_without_mempool.append(cuda_device)

            if devices_without_uva:
                # This should not happen on any system officially supported by Warp.  UVA is not available
                # on 32-bit Windows, which we don't support.  Nonetheless, we should check and report a
                # warning out of abundance of caution.  It may help with debugging a broken VM setup etc.
                log_warning(
                    f"\n   Support for Unified Virtual Addressing (UVA) was not detected on devices {devices_without_uva}."
                )
            if devices_without_mempool:
                log_warning(
                    f"\n   Support for CUDA memory pools was not detected on devices {devices_without_mempool}."
                    "\n   This prevents memory allocations in CUDA graphs and may result in poor performance."
                    "\n   Is the UVM driver enabled?"
                )

        elif self.is_cuda_enabled:
            # Report a warning about insufficient driver version.  The warning should appear even in quiet mode
            # when the greeting message is suppressed.  Also try to provide guidance for resolving the situation.
            if self.driver_version is not None and self.driver_version < self.min_driver_version:
                msg = []
                msg.append("\n   Insufficient CUDA driver version.")
                msg.append(
                    f"The minimum required CUDA driver version is {self.min_driver_version[0]}.{self.min_driver_version[1]}, "
                    f"but the installed CUDA driver version is {self.driver_version[0]}.{self.driver_version[1]}."
                )
                msg.append("Visit https://nvidia.github.io/warp/stable/user_guide/installation.html for guidance.")
                log_warning("\n   ".join(msg))

    def _get_or_create_pch_dir(self) -> str:
        """Return a per-thread temporary directory for precompiled header files.

        Both NVRTC (CUDA) and Clang (CPU) precompiled headers share the same
        directory. Callers are responsible for checking preconditions before
        calling this method.
        """
        tid = threading.get_ident()
        with self._pch_dirs_lock:
            if tid not in self._pch_dirs:
                self._pch_dirs[tid] = tempfile.TemporaryDirectory(prefix="wp_pch_")
            return self._pch_dirs[tid].name

    def get_nvrtc_pch_dir(self) -> str | None:
        """Return a per-thread temporary directory for NVRTC precompiled header files.

        Returns ``None`` when CUDA is not enabled or the toolkit version is
        13.0+ (CUDA 13 manages PCH directories internally).
        """
        if self.toolkit_version is None or self.toolkit_version >= (13, 0):
            return None
        return self._get_or_create_pch_dir()

    def get_clang_pch_dir(self) -> str | None:
        """Return a per-thread temporary directory for Clang precompiled header files.

        Warp does not discover or reuse directories created by earlier runtime instances.

        Returns ``None`` when ``warp-clang`` is not loaded.
        """
        if self.llvm is None:
            return None
        return self._get_or_create_pch_dir()

    def get_error_string(self):
        return self.core.wp_get_error_string().decode("utf-8")

    def get_warp_version(self) -> str:
        """Get the version of the Warp core library.

        Returns:
            Version string.
        """
        return self.core.wp_version().decode("utf-8")

    def get_warp_clang_version(self) -> str:
        """Get the version of the Warp CPU compilation backend (uses LLVM/Clang).

        Note: This returns the version of the warp-clang library, not the version
        of the LLVM/Clang compiler that is statically linked into it.

        Returns:
            Version string, or "unknown" if the warp-clang library is not present.
        """
        if self.llvm is None:
            return "unknown"

        return self.llvm.wp_warp_clang_version().decode("utf-8")

    def get_llvm_version(self) -> str:
        """Get the LLVM version statically linked into the warp-clang library.

        Returns:
            Version string (e.g., ``"22.0.0"``), or ``"unknown"`` if the warp-clang
            library is not present.
        """
        if self.llvm is None:
            return "unknown"

        return self.llvm.wp_llvm_version().decode("utf-8")

    def get_nanovdb_version(self) -> str:
        """Get the NanoVDB version bundled with Warp.

        Returns:
            Version string (e.g., ``"32.8.0"``), or ``"unknown"`` if unavailable.
        """
        try:
            version_ptr = self.core.wp_nanovdb_version()
            if version_ptr:
                return version_ptr.decode("utf-8")
        except (AttributeError, OSError, UnicodeDecodeError):
            pass

        return "unknown"

    def get_host_compiler_version(self) -> str:
        """Get the host C++ compiler version used to build Warp.

        Returns:
            Version string (e.g., ``"GCC 13.3.0"``), or ``"unknown"`` if unavailable.
        """
        try:
            version_ptr = self.core.wp_host_compiler_version()
            if version_ptr:
                return version_ptr.decode("utf-8")
        except (AttributeError, OSError, UnicodeDecodeError):
            pass

        return "unknown"

    def get_libmathdx_version(self) -> str:
        """Get the libmathdx version.

        Returns:
            Version string (e.g., ``"0.3.0"``), or empty string if MathDx is not enabled.
        """
        try:
            version_ptr = self.core.wp_libmathdx_version()
            if version_ptr:
                return version_ptr.decode("utf-8")
        except (AttributeError, OSError, UnicodeDecodeError):
            pass

        return ""

    def get_nvrtc_version(self) -> tuple[int, int] | None:
        """Get the NVRTC version.

        Returns:
            A tuple of ``(major, minor)`` version numbers, or ``None`` if CUDA is not available.
        """
        try:
            encoded = self.core.wp_nvrtc_version()
            if encoded > 0:
                return (encoded // 1000, (encoded % 1000) // 10)
        except (AttributeError, OSError):
            pass

        return None

    @property
    def clang_sanitizer(self) -> str:
        """Sanitizer ``warp-clang`` was built with (e.g. ``"address"``), or ``""`` if none / no LLVM."""
        if self.llvm is None:
            return ""
        return self.llvm.wp_warp_clang_sanitizer().decode("utf-8")

    def load_dll(self, dll_path):
        try:
            dll = ctypes.CDLL(dll_path, winmode=0)
        except OSError as e:
            if "GLIBCXX" in str(e):
                raise RuntimeError(
                    f"Failed to load the shared library '{dll_path}'.\n"
                    "The execution environment's libstdc++ runtime is older than the version the Warp library was built for.\n"
                    "See https://nvidia.github.io/warp/stable/user_guide/installation.html#conda-environments for details."
                ) from e
            else:
                raise RuntimeError(f"Failed to load the shared library '{dll_path}'") from e
        return dll

    def get_device(self, ident: DeviceLike = None) -> Device:
        # special cases
        if type(ident) is Device:
            return ident
        elif ident is None:
            return self.default_device

        # string lookup
        device = self.device_map.get(ident)
        if device is not None:
            return device
        elif ident == "cuda":
            return self.get_current_cuda_device()

        raise ValueError(f"Invalid device identifier: {ident}")

    def set_default_device(self, ident: DeviceLike) -> None:
        self.default_device = self.get_device(ident)

    def get_current_cuda_device(self) -> Device:
        current_context = self.core.wp_cuda_context_get_current()
        if current_context is not None:
            current_device = self.context_map.get(current_context)
            if current_device is not None:
                # this is a known device
                return current_device
            elif self.core.wp_cuda_context_is_primary(current_context):
                # this is a primary context that we haven't used yet
                ordinal = self.core.wp_cuda_context_get_device_ordinal(current_context)
                device = self.cuda_devices[ordinal]
                self.context_map[current_context] = device
                return device
            else:
                # this is an unseen non-primary context, register it as a new device with a unique alias
                ordinal = self.core.wp_cuda_context_get_device_ordinal(current_context)
                alias = f"cuda:{ordinal}.{self.cuda_custom_context_count[ordinal]}"
                self.cuda_custom_context_count[ordinal] += 1
                return self.map_cuda_device(alias, current_context)
        elif self.default_device.is_cuda:
            return self.default_device
        elif self.cuda_devices:
            return self.cuda_devices[0]
        else:
            # CUDA is not available
            if not self.is_cuda_enabled:
                raise RuntimeError('"cuda" device requested but this build of Warp does not support CUDA')
            else:
                raise RuntimeError('"cuda" device requested but CUDA is not supported by the hardware or driver')

    def rename_device(self, device, alias) -> Device:
        del self.device_map[device.alias]
        device.alias = alias
        self.device_map[alias] = device
        return device

    def map_cuda_device(self, alias, context=None) -> Device:
        if context is None:
            context = self.core.wp_cuda_context_get_current()
            if context is None:
                raise RuntimeError(f"Unable to determine CUDA context for device alias '{alias}'")

        # check if this alias already exists
        if alias in self.device_map:
            device = self.device_map[alias]
            if context == device.context:
                # device already exists with the same alias, that's fine
                return device
            else:
                raise RuntimeError(f"Device alias '{alias}' already exists")

        # check if this context already has an associated Warp device
        if context in self.context_map:
            # rename the device
            device = self.context_map[context]
            return self.rename_device(device, alias)
        else:
            # it's an unmapped context

            # get the device ordinal
            ordinal = self.core.wp_cuda_context_get_device_ordinal(context)

            # check if this is a primary context (we could get here if it's a device that hasn't been used yet)
            if self.core.wp_cuda_context_is_primary(context):
                # rename the device
                device = self.cuda_primary_devices[ordinal]
                return self.rename_device(device, alias)
            else:
                # create a new Warp device for this context
                device = Device(self, alias, ordinal=ordinal, is_primary=False, context=context)

                self.device_map[alias] = device
                self.context_map[context] = device
                self.cuda_devices.append(device)

                return device

    def unmap_cuda_device(self, alias) -> None:
        device = self.device_map.get(alias)

        # make sure the alias refers to a CUDA device
        if device is None or not device.is_cuda:
            raise RuntimeError(f"Invalid CUDA device alias '{alias}'")

        target_context = device.context
        target_ordinal = device.ordinal

        del self.device_map[alias]
        del self.context_map[target_context]
        self.cuda_devices.remove(device)

        for key in list(self.cuda_peer_access_enabled):
            if target_context in key:
                del self.cuda_peer_access_enabled[key]

        for key in list(self.cuda_mempool_access_enabled):
            if target_ordinal in key:
                del self.cuda_mempool_access_enabled[key]

    def verify_cuda_device(self, device: DeviceLike = None) -> None:
        if warp.config.verify_cuda:
            device = runtime.get_device(device)
            if not device.is_cuda:
                return

            err = self.core.wp_cuda_context_check(device.context)
            if err != 0:
                raise RuntimeError(f"CUDA error {err} detected on device {device}: {self.get_error_string()}")


# global entry points
def is_cpu_available() -> bool:
    """Check whether CPU execution is available.

    Returns:
        ``True`` if CPU execution is supported (LLVM backend is loaded), ``False`` otherwise.

    See Also:
        :func:`is_cuda_available`, :func:`is_device_available`
    """
    init()

    return runtime.llvm is not None


def get_cpu_kernel_cache_key(*, cpu_compiler_flags: str | None = None) -> str:
    """Return a key identifying the CPU compilation target for naming external kernel caches.

    The key combines the Warp version, operating system, and CPU architecture
    with the target hash from Warp's CPU object filenames.
    That hash covers the LLVM version, plus the host CPU's ISA features
    when the resolved flags contain ``-march=native``.
    This function does not compile kernels or require CUDA.

    For immutable CI caches, also include a hash of application dependencies and source.
    Individual modules still use their own hashes for source and compilation options.
    Do not parse the returned string; its format and value may change
    between Warp releases as cache compatibility rules evolve.

    Args:
        cpu_compiler_flags: CPU compiler flags for the target to identify.
            ``None`` inherits :attr:`warp.config.cpu_compiler_flags` at call time,
            including its fallback to ``-march=native``.
            An empty string selects a generic CPU target.
            This argument does not change the compiler configuration.
            For a cache that mixes native and generic modules, pass ``"-march=native"``.

    Returns:
        A nonempty string identifying the CPU compilation target,
        such as ``"1.19.0-Linux-x86_64-1a2b3c4d"``.

    Raises:
        RuntimeError: The LLVM backend required for CPU compilation is unavailable.
        RuntimeError: The CPU compiler flags include ``-fsanitize=address``,
            but the ``warp-clang`` library was not built with AddressSanitizer.

    Example:
        Save and restore CPU kernels in a target-specific archive::

            import shutil
            from pathlib import Path

            import warp as wp

            archive = (
                Path("kernel-caches") / f"warp-cpu-{wp.get_cpu_kernel_cache_key()}.zip"
            )

            if archive.exists():
                shutil.unpack_archive(archive, wp.config.kernel_cache_dir)

            # Run your CPU kernels here, then save the updated cache.
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.make_archive(
                str(archive.with_suffix("")), "zip", wp.config.kernel_cache_dir
            )

        Persist ``kernel-caches`` across runs. This example updates one archive
        per target; append a dependency and source hash for immutable caches.
    """
    init()
    if runtime.llvm is None:
        raise RuntimeError("Cannot identify the CPU cache target because the LLVM backend is unavailable.")

    resolved_flags = _resolve_cpu_compiler_flags(cpu_compiler_flags, warp.config.cpu_compiler_flags)
    target_hash = _get_cpu_target_hash(resolved_flags)
    return f"{warp.config.version}-{platform.system()}-{machine_architecture()}-{target_hash}"


def is_cuda_available() -> bool:
    """Check whether CUDA execution is available.

    Returns:
        ``True`` if at least one CUDA device is available, ``False`` otherwise.

    See Also:
        :func:`is_cpu_available`, :func:`is_device_available`, :func:`get_cuda_device_count`
    """
    return get_cuda_device_count() > 0


def is_device_available(device: Device) -> bool:
    """Check whether a device is available in the current environment.

    Parameters:
        device: The :class:`~warp._src.context.Device` to check.

    Returns:
        ``True`` if the device is in the list returned by :func:`get_devices`, ``False`` otherwise.

    See Also:
        :func:`get_devices`, :func:`get_device`, :func:`is_cpu_available`, :func:`is_cuda_available`
    """
    return device in get_devices()


def is_cuda_driver_initialized() -> bool:
    """Return ``True`` if the CUDA driver is initialized.

    This is a stricter test than ``is_cuda_available()`` since a CUDA driver
    call to ``cuCtxGetCurrent`` is made, and the result is compared to
    `CUDA_SUCCESS`. Note that `CUDA_SUCCESS` is returned by ``cuCtxGetCurrent``
    even if there is no context bound to the calling CPU thread.

    This can be helpful in cases in which ``cuInit()`` was called before a fork.
    """
    init()

    return runtime.core.wp_cuda_driver_is_initialized()


def is_cubql_available() -> bool:
    """Check whether the cuBQL BVH builder is available.

    Returns:
        ``True`` if the native library was compiled with cuBQL support, ``False`` otherwise.

    See Also:
        :func:`is_cuda_available`
    """
    init()

    return bool(runtime.core.wp_is_cubql_enabled())


def get_cuda_supported_archs() -> list[int]:
    """Return a sorted list of CUDA compute architectures that can be used as compilation targets.

    The returned architectures represent the compute capabilities that Warp's NVRTC compiler
    can generate code for. These values correspond to CUDA compute capability versions
    (e.g., 75 for ``sm_75``, 80 for ``sm_80``, 90 for ``sm_90``).

    Returns:
        A sorted list of architecture values from lowest to highest, or an empty list
        if CUDA is not available or no architectures are supported.
    """
    init()

    if runtime.is_cuda_enabled:
        return sorted(runtime.nvrtc_supported_archs)
    else:
        return []


def get_devices() -> list[Device]:
    """Return a list of devices supported in this environment."""

    init()

    devices = []
    if is_cpu_available():
        devices.append(runtime.cpu_device)
    for cuda_device in runtime.cuda_devices:
        devices.append(cuda_device)
    return devices


def get_cuda_device_count() -> int:
    """Return the number of CUDA devices supported in this environment."""

    init()

    return len(runtime.cuda_devices)


def get_cuda_device(ordinal: int | None = None) -> Device:
    """Return the CUDA device with the given ordinal or the current CUDA device if ordinal is ``None``."""

    init()

    if ordinal is None:
        return runtime.get_current_cuda_device()
    else:
        return runtime.cuda_devices[ordinal]


def get_cuda_devices() -> list[Device]:
    """Return a list of CUDA devices supported in this environment."""

    init()

    return runtime.cuda_devices


def get_preferred_device() -> Device:
    """Return the preferred compute device, ``cuda:0`` if available and ``cpu`` otherwise."""

    init()

    if is_cuda_available():
        return runtime.cuda_devices[0]
    elif is_cpu_available():
        return runtime.cpu_device
    else:
        return None


def get_device(ident: DeviceLike = None) -> Device:
    """Return the device identified by the argument."""

    init()

    return runtime.get_device(ident)


def set_device(ident: DeviceLike) -> None:
    """Set the default device identified by the argument."""

    init()

    device = runtime.get_device(ident)
    runtime.set_default_device(device)
    device.make_current()


def map_cuda_device(alias: str, context: ctypes.c_void_p | None = None) -> Device:
    """Assign a device alias to a CUDA context.

    This function can be used to create a wp.Device for an external CUDA context.
    If a wp.Device already exists for the given context, it's alias will change to the given value.

    Args:
        alias: A unique string to identify the device.
        context: A CUDA context pointer (CUcontext).  If None, the currently bound CUDA context will be used.

    Returns:
        The associated wp.Device.
    """

    init()

    return runtime.map_cuda_device(alias, context)


def unmap_cuda_device(alias: str) -> None:
    """Remove a CUDA device with the given alias."""

    init()

    runtime.unmap_cuda_device(alias)


def _is_graph_capture_allocation_supported(device: DeviceLike) -> bool:
    """Whether ``device`` can allocate memory during a graph capture.

    This is the capability the capture / allocation code paths actually need, kept
    separate from the public memory-pool API. CUDA requires a memory pool because
    ``cudaMalloc`` is not capture-safe, so the answer derives from mempool support.
    CPU/APIC capture allocates through the host allocator and stays valid via APIC
    region tracking + retention, so allocation during capture is always supported.
    """
    device = runtime.get_device(device)
    if device.is_cpu:
        return True
    return device.is_mempool_supported


def _is_graph_capture_allocation_enabled(device: DeviceLike) -> bool:
    """Whether allocation during a graph capture is currently enabled on ``device``.

    CUDA derives this from whether its memory pool is enabled (the pool allocator must
    be active for ``cudaMallocAsync`` during capture); CPU is always enabled because
    host allocation needs no pool.
    """
    device = runtime.get_device(device)
    if device.is_cpu:
        return True
    return device.is_mempool_enabled


def is_mempool_supported(device: DeviceLike) -> bool:
    """Check if CUDA memory pool allocators are available on the device.

    Parameters:
        device: The :class:`~warp._src.context.Device` or device identifier
          for which the query is to be performed.
          If ``None``, the default device will be used.
    """

    init()

    device = runtime.get_device(device)

    return device.is_mempool_supported


def is_mempool_enabled(device: DeviceLike) -> bool:
    """Check if CUDA memory pool allocators are enabled on the device.

    Parameters:
        device: The :class:`~warp._src.context.Device` or device identifier
          for which the query is to be performed.
          If ``None``, the default device will be used.
    """

    init()

    device = runtime.get_device(device)

    return device.is_mempool_enabled


def get_cuda_max_cluster_dim(
    kernel,
    device: DeviceLike = None,
    *,
    block_dim: int | None = None,
    dynamic_smem_bytes: int = 0,
) -> int:
    """Return the maximum ``cluster_dim`` *kernel* can launch with on *device*.

    Probes the CUDA driver via ``cuOccupancyMaxActiveClusters`` for cluster
    sizes from 16 down to 2 and returns the largest one the driver reports as
    launchable. The result reflects actual hardware capability: integrated
    Hopper+ SoCs (NVIDIA Thor sm_110, formerly sm_101; DGX Spark sm_121) cap at
    the portable 8, while discrete Hopper and Blackwell GPUs typically support 16.

    For a plain kernel (no ``cluster_dim`` declared) the result is the
    device's true cluster limit. For a kernel with ``cluster_dim`` declared,
    the driver only accepts that declared size, so the function returns the
    declared value when the device supports it, or ``1`` when it does not.

    Args:
        kernel: A ``@wp.kernel``-decorated kernel instance.
        device: Target device. Defaults to the current device.
        block_dim: Threads per block at launch. If ``None``, uses the kernel
            module's ``block_dim`` option.
        dynamic_smem_bytes: Dynamic shared memory bytes used at launch.

    Returns:
        The maximum ``cluster_dim`` as a 1D CTA count. Returns ``1`` on devices
        with compute capability < 9.0, on non-CUDA devices, and on driver error.
    """
    init()

    device = runtime.get_device(device)
    if not device.is_cuda or device.arch < 90:
        return 1

    if block_dim is None:
        block_dim = kernel.module.options["block_dim"]

    try:
        module_exec = kernel.module.load(device, block_dim)
        if module_exec is None:
            return 1

        hooks = module_exec.get_kernel_hooks(kernel)
        forward_handle = hooks.forward
        if not forward_handle:
            return 1

        return int(
            runtime.core.wp_cuda_get_max_cluster_dim(
                device.context, forward_handle, int(block_dim), int(dynamic_smem_bytes)
            )
        )
    except Exception as error:
        _clear_error_frames(error)
        # this frame is still running, so drop its own reference
        del kernel
        raise


def set_mempool_enabled(device: DeviceLike, enable: bool) -> None:
    """Enable or disable CUDA memory pool allocators on the device.

    Pooled allocators are typically faster and allow allocating memory during graph capture.

    They should generally be enabled, but there is a rare caveat.  Copying data between different GPUs
    may fail during graph capture if the memory was allocated using pooled allocators and memory pool
    access is not enabled between the two GPUs.  This is an internal CUDA limitation that is not related
    to Warp.  The preferred solution is to enable memory pool access using :func:`set_mempool_access_enabled`.
    If peer access is not supported, then the default CUDA allocators must be used to pre-allocate the memory
    prior to graph capture.

    Parameters:
        device: The :class:`~warp._src.context.Device` or device identifier
          for which the operation is to be performed.
          If ``None``, the default device will be used.
    """

    init()

    device = runtime.get_device(device)

    if device.is_cuda:
        if enable:
            if not device.is_mempool_supported:
                raise RuntimeError(f"Device {device} does not support memory pools")
            device.current_allocator = device.mempool_allocator
            device.is_mempool_enabled = True
        else:
            device.current_allocator = device.default_allocator
            device.is_mempool_enabled = False
    else:
        if enable:
            raise ValueError("Memory pools are only supported on CUDA devices")


def set_cuda_allocator(allocator: Allocator | None) -> None:
    """Set the memory allocator for all CUDA devices.

    Any object with ``allocate(size_in_bytes) -> int`` and
    ``deallocate(ptr, size_in_bytes)`` methods can be used.

    Pass ``None`` to restore the built-in allocator.

    Args:
        allocator: An :class:`Allocator`-compatible object, or ``None``.
    """
    init()
    _validate_allocator(allocator)
    devices = get_cuda_devices()
    if not devices:
        raise RuntimeError("set_cuda_allocator: no CUDA devices available")
    for device in devices:
        device._custom_allocator = allocator


def set_device_allocator(device: DeviceLike, allocator: Allocator | None) -> None:
    """Set the memory allocator for a specific CUDA device.

    Pass ``None`` to restore the built-in allocator.

    Args:
        device: The CUDA device.
        allocator: An :class:`Allocator`-compatible object, or ``None``.
    """
    init()
    device = runtime.get_device(device)
    if not device.is_cuda:
        raise RuntimeError("Custom allocators are only supported on CUDA devices")
    _validate_allocator(allocator)
    device._custom_allocator = allocator


def get_device_allocator(device: DeviceLike) -> Allocator:
    """Get the current effective memory allocator for a device.

    For CUDA devices, returns the custom allocator if one has been set via
    :func:`set_device_allocator` or :func:`set_cuda_allocator`, otherwise
    returns the device's current built-in allocator.

    For CPU devices, returns the default host memory allocator.

    Args:
        device: The device to query.

    Returns:
        The current allocator for the device.
    """
    init()
    device = runtime.get_device(device)
    return device.get_allocator()


def set_mempool_release_threshold(device: DeviceLike, threshold: int | float) -> None:
    """Set the CUDA memory pool release threshold on the device.

    This is the amount of reserved memory to hold onto before trying to release memory back to the OS.
    When more than this amount of bytes is held by the memory pool, the allocator will try to release
    memory back to the OS on the next call to stream, event, or device synchronize.

    Values between 0 and 1 are interpreted as fractions of available memory.  For example, 0.5 means
    half of the device's physical memory.  Greater values are interpreted as an absolute number of bytes.
    For example, 1024**3 means one GiB of memory.

    Parameters:
        device: The :class:`~warp._src.context.Device` or device identifier
          for which the operation is to be performed.
          If ``None``, the default device will be used.
        threshold: An integer representing a number of bytes, or a ``float`` between 0 and 1,
          specifying the desired release threshold.

    Raises:
        ValueError: If ``device`` is not a CUDA device.
        RuntimeError: If ``device`` is a CUDA device, but does not support memory pools.
        RuntimeError: Failed to set the memory pool release threshold.
    """

    init()

    device = runtime.get_device(device)

    if not device.is_cuda:
        raise ValueError("Memory pools are only supported on CUDA devices")

    if not device.is_mempool_supported:
        raise RuntimeError(f"Device {device} does not support memory pools")

    if threshold < 0:
        threshold = 0
    elif threshold > 0 and threshold <= 1:
        threshold = int(threshold * device.total_memory)

    if not runtime.core.wp_cuda_device_set_mempool_release_threshold(device.ordinal, threshold):
        raise RuntimeError(f"Failed to set memory pool release threshold for device {device}")


def get_mempool_release_threshold(device: DeviceLike = None) -> int:
    """Get the CUDA memory pool release threshold on the device.

    Parameters:
        device: The :class:`~warp._src.context.Device` or device identifier
          for which the query is to be performed.
          If ``None``, the default device will be used.

    Returns:
        The memory pool release threshold in bytes.

    Raises:
        ValueError: If ``device`` is not a CUDA device.
        RuntimeError: If ``device`` is a CUDA device, but does not support memory pools.
    """

    init()

    device = runtime.get_device(device)

    if not device.is_cuda:
        raise ValueError("Memory pools are only supported on CUDA devices")

    if not device.is_mempool_supported:
        raise RuntimeError(f"Device {device} does not support memory pools")

    return runtime.core.wp_cuda_device_get_mempool_release_threshold(device.ordinal)


def get_mempool_used_mem_current(device: DeviceLike = None) -> int:
    """Get the amount of memory from the device's memory pool that is currently in use by the application.

    Parameters:
        device: The :class:`~warp._src.context.Device` or device identifier
          for which the query is to be performed.
          If ``None``, the default device will be used.

    Returns:
        The amount of memory used in bytes.

    Raises:
        ValueError: If ``device`` is not a CUDA device.
        RuntimeError: If ``device`` is a CUDA device, but does not support memory pools.
    """

    init()

    device = runtime.get_device(device)

    if not device.is_cuda:
        raise ValueError("Memory pools are only supported on CUDA devices")

    if not device.is_mempool_supported:
        raise RuntimeError(f"Device {device} does not support memory pools")

    return runtime.core.wp_cuda_device_get_mempool_used_mem_current(device.ordinal)


def get_mempool_used_mem_high(device: DeviceLike = None) -> int:
    """Get the application's memory usage high-water mark from the device's CUDA memory pool.

    Parameters:
        device: The :class:`~warp._src.context.Device` or device identifier
          for which the query is to be performed.
          If ``None``, the default device will be used.

    Returns:
        The high-water mark of memory used from the memory pool in bytes.

    Raises:
        ValueError: If ``device`` is not a CUDA device.
        RuntimeError: If ``device`` is a CUDA device, but does not support memory pools.
    """

    init()

    device = runtime.get_device(device)

    if not device.is_cuda:
        raise ValueError("Memory pools are only supported on CUDA devices")

    if not device.is_mempool_supported:
        raise RuntimeError(f"Device {device} does not support memory pools")

    return runtime.core.wp_cuda_device_get_mempool_used_mem_high(device.ordinal)


def reset_mempool_used_mem_high(device: DeviceLike = None) -> None:
    """Reset the application's memory usage high-water mark for the device's CUDA memory pool.

    This sets the high-water mark reported by :func:`warp.get_mempool_used_mem_high`
    to the amount of memory currently in use.  The reset affects all users of the pool
    and does not free memory or synchronize the device.

    Parameters:
        device: The :class:`~warp._src.context.Device` or device identifier
          for which the operation is to be performed.
          If ``None``, the default device will be used.

    Raises:
        ValueError: If ``device`` is not a CUDA device.
        RuntimeError: If ``device`` is a CUDA device, but does not support memory pools.
        RuntimeError: Failed to reset the memory pool high-water mark.

    Example:
        Measure the extra memory needed for a temporary depth buffer at two
        resolutions on the default CUDA device.

        .. doctest::
            :skipif: not wp.is_mempool_enabled(wp.get_device())

            >>> wp.synchronize_device()
            >>> for size in (1024, 512):
            ...     baseline = wp.get_mempool_used_mem_current()
            ...     wp.reset_mempool_used_mem_high()
            ...     depth = wp.zeros((size, size), dtype=wp.float32)
            ...     del depth
            ...     wp.synchronize_device()
            ...     peak = wp.get_mempool_used_mem_high()
            ...     print(f"{size}x{size}: {(peak - baseline) // 2**20} MiB above baseline")
            1024x1024: 4 MiB above baseline
            512x512: 1 MiB above baseline
    """

    init()

    device = runtime.get_device(device)

    if not device.is_cuda:
        raise ValueError("Memory pools are only supported on CUDA devices")

    if not device.is_mempool_supported:
        raise RuntimeError(f"Device {device} does not support memory pools")

    if not runtime.core.wp_cuda_device_reset_mempool_used_mem_high(device.ordinal):
        raise RuntimeError(f"Failed to reset memory pool high-water mark for device {device}")


def is_peer_access_supported(target_device: DeviceLike, peer_device: DeviceLike) -> bool:
    """Check if ``peer_device`` can directly access the memory of ``target_device`` on this system.

    This applies to memory allocated using default CUDA allocators.  For memory allocated using
    CUDA pooled allocators, use :func:`is_mempool_access_supported()`.

    Returns:
        A Boolean value indicating if this peer access is supported by the system.
    """

    init()

    target_device = runtime.get_device(target_device)
    peer_device = runtime.get_device(peer_device)

    if not target_device.is_cuda or not peer_device.is_cuda:
        return False

    return bool(runtime.core.wp_cuda_is_peer_access_supported(target_device.ordinal, peer_device.ordinal))


def _peer_access_cache_key(target_device: Device, peer_device: Device):
    return target_device.context, peer_device.context


def _mempool_access_cache_key(target_device: Device, peer_device: Device):
    return target_device.ordinal, peer_device.ordinal


def is_peer_access_enabled(target_device: DeviceLike, peer_device: DeviceLike) -> bool:
    """Check if ``peer_device`` can currently access the memory of ``target_device``.

    This applies to memory allocated using default CUDA allocators.  For memory allocated using
    CUDA pooled allocators, use :func:`is_mempool_access_enabled()`.

    Returns:
        A Boolean value indicating if this peer access is currently enabled.
    """

    init()

    target_device = runtime.get_device(target_device)
    peer_device = runtime.get_device(peer_device)

    if not target_device.is_cuda or not peer_device.is_cuda:
        return False

    if target_device.context == peer_device.context:
        return True

    key = _peer_access_cache_key(target_device, peer_device)
    if peer_device.is_capturing:
        return runtime.cuda_peer_access_enabled.get(key, False)

    enabled = bool(runtime.core.wp_cuda_is_peer_access_enabled(target_device.context, peer_device.context))
    runtime.cuda_peer_access_enabled[key] = enabled

    return enabled


def _set_cached_peer_access_enabled(target_device: Device, peer_device: Device, enable: bool) -> None:
    if target_device.is_cuda and peer_device.is_cuda and target_device.context != peer_device.context:
        runtime.cuda_peer_access_enabled[_peer_access_cache_key(target_device, peer_device)] = enable


def set_peer_access_enabled(target_device: DeviceLike, peer_device: DeviceLike, enable: bool) -> None:
    """Enable or disable direct access from ``peer_device`` to the memory of ``target_device``.

    Enabling peer access can improve the speed of peer-to-peer memory transfers, but can have
    a negative impact on memory consumption and allocation performance.

    This applies to memory allocated using default CUDA allocators.  For memory allocated using
    CUDA pooled allocators, use :func:`set_mempool_access_enabled()`.
    """

    init()

    target_device = runtime.get_device(target_device)
    peer_device = runtime.get_device(peer_device)

    if not target_device.is_cuda or not peer_device.is_cuda:
        _set_cached_peer_access_enabled(target_device, peer_device, False)
        if enable:
            raise ValueError("Peer access is only supported between CUDA devices")
        else:
            return

    if not is_peer_access_supported(target_device, peer_device):
        _set_cached_peer_access_enabled(target_device, peer_device, False)
        if enable:
            raise RuntimeError(f"Device {peer_device} cannot access device {target_device}")
        else:
            return

    if not runtime.core.wp_cuda_set_peer_access_enabled(target_device.context, peer_device.context, int(enable)):
        action = "enable" if enable else "disable"
        raise RuntimeError(f"Failed to {action} peer access from device {peer_device} to device {target_device}")

    _set_cached_peer_access_enabled(target_device, peer_device, enable)


def is_mempool_access_supported(target_device: DeviceLike, peer_device: DeviceLike) -> bool:
    """Check if ``peer_device`` can directly access the memory pool of ``target_device``.

    If mempool access is possible, it can be managed using :func:`set_mempool_access_enabled()`
    and :func:`is_mempool_access_enabled()`.

    Returns:
        A Boolean value indicating if this memory pool access is supported by the system.
    """

    init()

    target_device = runtime.get_device(target_device)
    peer_device = runtime.get_device(peer_device)

    return target_device.is_mempool_supported and is_peer_access_supported(target_device, peer_device)


def is_mempool_access_enabled(target_device: DeviceLike, peer_device: DeviceLike) -> bool:
    """Check if ``peer_device`` can currently access the memory pool of ``target_device``.

    This applies to memory allocated using CUDA pooled allocators.  For memory allocated using
    default CUDA allocators, use :func:`is_peer_access_enabled()`.

    Returns:
        A Boolean value indicating if this peer access is currently enabled.
    """

    init()

    target_device = runtime.get_device(target_device)
    peer_device = runtime.get_device(peer_device)

    if not peer_device.is_cuda or not target_device.is_cuda or not target_device.is_mempool_supported:
        return False

    if target_device == peer_device:
        return True

    key = _mempool_access_cache_key(target_device, peer_device)
    if peer_device.is_capturing:
        return runtime.cuda_mempool_access_enabled.get(key, False)

    enabled = bool(runtime.core.wp_cuda_is_mempool_access_enabled(target_device.ordinal, peer_device.ordinal))
    runtime.cuda_mempool_access_enabled[key] = enabled

    return enabled


def _set_cached_mempool_access_enabled(target_device: Device, peer_device: Device, enable: bool) -> None:
    if target_device.is_cuda and peer_device.is_cuda and target_device != peer_device:
        runtime.cuda_mempool_access_enabled[_mempool_access_cache_key(target_device, peer_device)] = enable


def set_mempool_access_enabled(target_device: DeviceLike, peer_device: DeviceLike, enable: bool) -> None:
    """Enable or disable access from ``peer_device`` to the memory pool of ``target_device``.

    This applies to memory allocated using CUDA pooled allocators.  For memory allocated using
    default CUDA allocators, use :func:`set_peer_access_enabled()`.
    """

    init()

    target_device = runtime.get_device(target_device)
    peer_device = runtime.get_device(peer_device)

    if not target_device.is_cuda or not peer_device.is_cuda:
        _set_cached_mempool_access_enabled(target_device, peer_device, False)
        if enable:
            raise ValueError("Memory pool access is only supported between CUDA devices")
        else:
            return

    if not target_device.is_mempool_supported:
        _set_cached_mempool_access_enabled(target_device, peer_device, False)
        if enable:
            raise RuntimeError(f"Device {target_device} does not support memory pools")
        else:
            return

    if not is_peer_access_supported(target_device, peer_device):
        _set_cached_mempool_access_enabled(target_device, peer_device, False)
        if enable:
            raise RuntimeError(f"Device {peer_device} cannot access device {target_device}")
        else:
            return

    if not runtime.core.wp_cuda_set_mempool_access_enabled(target_device.ordinal, peer_device.ordinal, int(enable)):
        action = "enable" if enable else "disable"
        raise RuntimeError(f"Failed to {action} memory pool access from device {peer_device} to device {target_device}")

    _set_cached_mempool_access_enabled(target_device, peer_device, enable)


def get_stream(device: DeviceLike = None) -> Stream:
    """Return the stream currently used by the given device.

    Args:
        device: An optional :class:`Device` instance or device alias
          (e.g. "cuda:0") for which the current stream will be returned.
          If ``None``, the default device will be used.

    Raises:
        RuntimeError: The device is not a CUDA device.
    """

    return get_device(device).stream


def set_stream(stream: Stream, device: DeviceLike = None, sync: bool = False) -> None:
    """Convenience function for calling :meth:`Device.set_stream` on the given ``device``.

    Args:
        device: An optional :class:`Device` instance or device alias
          (e.g. "cuda:0") for which the current stream is to be replaced with
          ``stream``. If ``None``, the default device will be used.
        stream: The stream to set as this device's current stream.
        sync: If ``True``, then ``stream`` will perform a device-side
          synchronization with the device's previous current stream.
    """

    get_device(device).set_stream(stream, sync=sync)


def record_event(event: Event | None = None, external: bool = False):
    """Convenience function for calling :meth:`Stream.record_event` on the current stream.

    Args:
        event: :class:`Event` instance to record. If ``None``, a new :class:`Event`
            instance will be created.
        external: Whether this is an external event during graph capture. This
            argument has no effect outside of graph capture.

    Returns:
        The recorded event.
    """

    return get_stream().record_event(event, external=external)


def wait_event(event: Event, external: bool = False):
    """Convenience function for calling :meth:`Stream.wait_event` on the current stream.

    Args:
        event: :class:`Event` instance to wait for.
        external: Whether this is an external event during graph capture. This
            argument has no effect outside of graph capture.
    """

    get_stream().wait_event(event, external=external)


def get_event_elapsed_time(start_event: Event, end_event: Event, synchronize: bool = True):
    """Get the elapsed time between two recorded events.

    Both events must have been previously recorded with
    :func:`~warp.record_event()` or :meth:`warp.Stream.record_event()`.

    If ``synchronize`` is False, the caller must ensure that device execution has reached ``end_event``
    prior to calling ``get_event_elapsed_time()``.

    Args:
        start_event: The start event.
        end_event: The end event.
        synchronize: Whether Warp should synchronize on the ``end_event``.

    Returns:
        The elapsed time in milliseconds. Note that the CUDA event timing resolution is about 0.5 microseconds,
        so short operations may appear longer than actual.
    """

    # ensure the end_event is reached
    if synchronize:
        synchronize_event(end_event)

    return runtime.core.wp_cuda_event_elapsed_time(start_event.cuda_event, end_event.cuda_event)


def wait_stream(other_stream: Stream, event: Event | None = None, external: bool = False):
    """Convenience function for calling :meth:`Stream.wait_stream` on the current stream.

    Args:
        other_stream: The stream on which the calling stream will wait for
            previously issued commands to complete before executing subsequent
            commands.
        event: An optional :class:`Event` instance that will be used to
            record an event onto ``other_stream``. If ``None``, an internally
            managed :class:`Event` instance will be used.
        external: Whether this is an external event during graph capture. This
            argument has no effect outside of graph capture.
    """

    get_stream().wait_stream(other_stream, event=event, external=external)


class RegisteredGLBuffer:
    """
    Helper class to register a GL buffer with CUDA so that it can be mapped to a Warp array.

    Example usage::

        import warp as wp
        import numpy as np
        from pyglet.gl import *

        wp.init()

        # create a GL buffer
        gl_buffer_id = GLuint()
        glGenBuffers(1, gl_buffer_id)

        # copy some data to the GL buffer
        glBindBuffer(GL_ARRAY_BUFFER, gl_buffer_id)
        gl_data = np.arange(1024, dtype=np.float32)
        glBufferData(
            GL_ARRAY_BUFFER, gl_data.nbytes, gl_data.ctypes.data, GL_DYNAMIC_DRAW
        )
        glBindBuffer(GL_ARRAY_BUFFER, 0)

        # register the GL buffer with CUDA
        cuda_gl_buffer = wp.RegisteredGLBuffer(gl_buffer_id)

        # map the GL buffer to a Warp array
        arr = cuda_gl_buffer.map(dtype=wp.float32, shape=(1024,))
        # launch a Warp kernel to manipulate or read the array
        wp.launch(my_kernel, dim=1024, inputs=[arr])
        # unmap the GL buffer
        cuda_gl_buffer.unmap()
    """

    NONE = 0x00
    """
    Flag that specifies no hints about how this resource will be used.
    It is therefore assumed that this resource will be
    read from and written to by CUDA. This is the default value.
    """

    READ_ONLY = 0x01
    """
    Flag that specifies that CUDA will not write to this resource.
    """

    WRITE_DISCARD = 0x02
    """
    Flag that specifies that CUDA will not read from this resource and will write over the
    entire contents of the resource, so none of the data previously
    stored in the resource will be preserved.
    """

    __fallback_warning_shown = False

    def __new__(cls, *args, **kwargs):
        instance = super().__new__(cls)
        instance.resource = None
        return instance

    def __init__(self, gl_buffer_id: int, device: DeviceLike = None, flags: int = NONE, fallback_to_copy: bool = True):
        """
        Args:
            gl_buffer_id: The OpenGL buffer id (GLuint).
            device: The device to register the buffer with.  If None, the current device will be used.
            flags: A combination of the flags constants :attr:`NONE`, :attr:`READ_ONLY`, and :attr:`WRITE_DISCARD`.
            fallback_to_copy: If True and CUDA/OpenGL interop is not available, fall back to copy operations between the Warp array and the OpenGL buffer. Otherwise, a ``RuntimeError`` will be raised.

        Note:

            The ``fallback_to_copy`` option (to use copy operations if CUDA graphics interop functionality is not available) requires pyglet version 2.0 or later. Install via ``pip install pyglet==2.*``.
        """
        self.gl_buffer_id = gl_buffer_id
        self.device = get_device(device)
        self.context = self.device.context
        self.flags = flags
        self.fallback_to_copy = fallback_to_copy
        self.resource = runtime.core.wp_cuda_graphics_register_gl_buffer(self.context, gl_buffer_id, flags)
        if self.resource is None:
            if self.fallback_to_copy:
                self.warp_buffer = None
                self.warp_buffer_cpu = None
                if not RegisteredGLBuffer.__fallback_warning_shown:
                    log_warning(
                        "Could not register GL buffer since CUDA/OpenGL interoperability is not available. Falling back to copy operations between the Warp array and the OpenGL buffer.",
                    )
                    RegisteredGLBuffer.__fallback_warning_shown = True
            else:
                raise RuntimeError(f"Failed to register OpenGL buffer {gl_buffer_id} with CUDA")

    def __del__(self):
        if not self.resource:
            return

        try:
            # use CUDA context guard to avoid side effects during garbage collection
            with self.device.context_guard:
                runtime.core.wp_cuda_graphics_unregister_resource(self.context, self.resource)
        except (TypeError, AttributeError):
            # Suppress TypeError and AttributeError when callables become None during shutdown
            pass

    def map(self, dtype, shape) -> warp.array:
        """Map the OpenGL buffer to a Warp array.

        Args:
            dtype: The type of each element in the array.
            shape: The shape of the array.

        Returns:
            A Warp array object representing the mapped OpenGL buffer.
        """
        if self.resource is not None:
            runtime.core.wp_cuda_graphics_map(self.context, self.resource)
            ptr = ctypes.c_uint64(0)
            size = ctypes.c_size_t(0)
            runtime.core.wp_cuda_graphics_device_ptr_and_size(
                self.context, self.resource, ctypes.byref(ptr), ctypes.byref(size)
            )
            return warp.array(ptr=ptr.value, dtype=dtype, shape=shape, device=self.device)
        elif self.fallback_to_copy:
            if self.warp_buffer is None or self.warp_buffer.dtype != dtype or self.warp_buffer.shape != shape:
                self.warp_buffer = warp.empty(shape, dtype, device=self.device)
                self.warp_buffer_cpu = warp.empty(shape, dtype, device="cpu", pinned=True)

            if self.flags == self.READ_ONLY or self.flags == self.NONE:
                # copy from OpenGL buffer to Warp array
                from pyglet import gl  # noqa: PLC0415

                gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.gl_buffer_id)
                nbytes = self.warp_buffer.size * warp._src.types.type_size_in_bytes(dtype)
                gl.glGetBufferSubData(gl.GL_ARRAY_BUFFER, 0, nbytes, self.warp_buffer_cpu.ptr)
                gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
                warp.copy(self.warp_buffer, self.warp_buffer_cpu)
            return self.warp_buffer

        return None

    def unmap(self):
        """Unmap the OpenGL buffer."""
        if self.resource is not None:
            runtime.core.wp_cuda_graphics_unmap(self.context, self.resource)
        elif self.fallback_to_copy:
            if self.warp_buffer is None:
                raise RuntimeError("RegisteredGLBuffer first has to be mapped")

            if self.flags == self.WRITE_DISCARD or self.flags == self.NONE:
                # copy from Warp array to OpenGL buffer
                from pyglet import gl  # noqa: PLC0415

                gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.gl_buffer_id)
                buffer = self.warp_buffer.numpy()
                gl.glBufferData(gl.GL_ARRAY_BUFFER, buffer.nbytes, buffer.ctypes.data, gl.GL_DYNAMIC_DRAW)
                gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)


def zeros(
    shape: int | tuple[int, ...] | list[int] | None = None,
    dtype: type = float,
    device: DeviceLike = None,
    requires_grad: bool = False,
    pinned: bool = False,
    retain_grad: bool = False,
    **kwargs,
) -> warp.array:
    """Return a zero-initialized array.

    Args:
        shape: Array dimensions
        dtype: Type of each element, e.g.: warp.vec3, warp.mat33, etc
        device: Device that array will live on
        requires_grad: Whether the array will be tracked for back propagation
        pinned: Whether the array uses pinned host memory (only applicable to CPU arrays)
        retain_grad: Whether to preserve gradients during backward instead of zeroing after read

    Returns:
        A warp.array object representing the allocation
    """

    arr = empty(
        shape=shape,
        dtype=dtype,
        device=device,
        requires_grad=requires_grad,
        pinned=pinned,
        retain_grad=retain_grad,
        **kwargs,
    )

    arr.zero_()

    return arr


@warp_function
def zeros_like(
    src: Array,
    device: DeviceLike = None,
    requires_grad: bool | None = None,
    pinned: bool | None = None,
    retain_grad: bool = False,
) -> warp.array:
    """Return a zero-initialized array with the same type and dimension of another array.

    Args:
        src: The template array to use for shape, data type, and device
        device: The device where the new array will be created (defaults to src.device)
        requires_grad: Whether the array will be tracked for back propagation
        pinned: Whether the array uses pinned host memory (only applicable to CPU arrays)
        retain_grad: Whether to preserve gradients during backward instead of zeroing after read

    Returns:
        A warp.array object representing the allocation
    """

    arr = empty_like(src, device=device, requires_grad=requires_grad, pinned=pinned, retain_grad=retain_grad)

    arr.zero_()

    return arr


def ones(
    shape: int | tuple[int, ...] | list[int] | None = None,
    dtype: type = float,
    device: DeviceLike = None,
    requires_grad: bool = False,
    pinned: bool = False,
    retain_grad: bool = False,
    **kwargs,
) -> warp.array:
    """Return a one-initialized array.

    Args:
        shape: Array dimensions
        dtype: Type of each element, e.g.: warp.vec3, warp.mat33, etc
        device: Device that array will live on
        requires_grad: Whether the array will be tracked for back propagation
        pinned: Whether the array uses pinned host memory (only applicable to CPU arrays)
        retain_grad: Whether to preserve gradients during backward instead of zeroing after read

    Returns:
        A warp.array object representing the allocation
    """

    return full(
        shape=shape,
        value=1,
        dtype=dtype,
        device=device,
        requires_grad=requires_grad,
        pinned=pinned,
        retain_grad=retain_grad,
        **kwargs,
    )


@warp_function
def ones_like(
    src: Array,
    device: DeviceLike = None,
    requires_grad: bool | None = None,
    pinned: bool | None = None,
    retain_grad: bool = False,
) -> warp.array:
    """Return a one-initialized array with the same type and dimension of another array.

    Args:
        src: The template array to use for shape, data type, and device
        device: The device where the new array will be created (defaults to src.device)
        requires_grad: Whether the array will be tracked for back propagation
        pinned: Whether the array uses pinned host memory (only applicable to CPU arrays)
        retain_grad: Whether to preserve gradients during backward instead of zeroing after read

    Returns:
        A warp.array object representing the allocation
    """

    return full_like(src, 1, device=device, requires_grad=requires_grad, pinned=pinned, retain_grad=retain_grad)


def full(
    shape: int | tuple[int, ...] | list[int] | None = None,
    value: Any = 0,
    dtype: type | None = None,
    device: DeviceLike = None,
    requires_grad: bool = False,
    pinned: bool = False,
    retain_grad: bool = False,
    **kwargs,
) -> warp.array:
    """Return an array with all elements initialized to the given value.

    Args:
        shape: Array dimensions
        value: Element value
        dtype: Type of each element, e.g.: float, warp.vec3, warp.mat33, etc
        device: Device that array will live on
        requires_grad: Whether the array will be tracked for back propagation
        pinned: Whether the array uses pinned host memory (only applicable to CPU arrays)
        retain_grad: Whether to preserve gradients during backward instead of zeroing after read

    Returns:
        A warp.array object representing the allocation
    """

    if dtype is None:
        # determine dtype from value
        value_type = type(value)
        if value_type == int:
            dtype = warp.int32
        elif value_type == float:
            dtype = warp.float32
        elif value_type == bool:
            dtype = warp.bool
        elif value_type in warp._src.types.scalar_types or hasattr(value_type, "_wp_scalar_type_"):
            dtype = value_type
        elif warp._src.types.is_struct(value):
            dtype = value._cls
        elif hasattr(value, "__len__"):
            # a sequence, assume it's a vector or matrix value
            try:
                # try to convert to a numpy array first
                na = np.asarray(value)
            except Exception as e:
                raise ValueError(f"Failed to interpret the value as a vector or matrix: {e}") from e

            # determine the scalar type
            scalar_type = warp._src.types.np_dtype_to_warp_type.get(na.dtype)
            if scalar_type is None:
                raise ValueError(f"Failed to convert {na.dtype} to a Warp data type")

            # determine if vector or matrix
            if na.ndim == 1:
                dtype = warp._src.types.vector(na.size, scalar_type)
            elif na.ndim == 2:
                dtype = warp._src.types.matrix(na.shape, scalar_type)
            else:
                raise ValueError("Values with more than two dimensions are not supported")
        else:
            raise ValueError(f"Invalid value type for Warp array: {value_type}")

    arr = empty(
        shape=shape,
        dtype=dtype,
        device=device,
        requires_grad=requires_grad,
        pinned=pinned,
        retain_grad=retain_grad,
        **kwargs,
    )

    arr.fill_(value)

    return arr


@warp_function
def full_like(
    src: Array,
    value: Any,
    device: DeviceLike = None,
    requires_grad: bool | None = None,
    pinned: bool | None = None,
    retain_grad: bool = False,
) -> warp.array:
    """Return an array with all elements initialized to the given value with the same type and dimension of another array.

    Args:
        src: The template array to use for shape, data type, and device
        value: Element value
        device: The device where the new array will be created (defaults to src.device)
        requires_grad: Whether the array will be tracked for back propagation
        pinned: Whether the array uses pinned host memory (only applicable to CPU arrays)
        retain_grad: Whether to preserve gradients during backward instead of zeroing after read

    Returns:
        A warp.array object representing the allocation
    """

    arr = empty_like(src, device=device, requires_grad=requires_grad, pinned=pinned, retain_grad=retain_grad)

    arr.fill_(value)

    return arr


@warp_function
def clone(
    src: warp.array,
    device: DeviceLike = None,
    requires_grad: bool | None = None,
    pinned: bool | None = None,
    retain_grad: bool = False,
) -> warp.array:
    """Clone an existing array, allocating a copy of the src memory.

    Args:
        src: The source array to copy
        device: The device where the new array will be created (defaults to src.device)
        requires_grad: Whether the array will be tracked for back propagation
        pinned: Whether the array uses pinned host memory (only applicable to CPU arrays)
        retain_grad: Whether to preserve gradients during backward instead of zeroing after read

    Returns:
        A warp.array object representing the allocation
    """

    arr = empty_like(src, device=device, requires_grad=requires_grad, pinned=pinned, retain_grad=retain_grad)

    warp.copy(arr, src)

    return arr


def empty(
    shape: int | tuple[int, ...] | list[int] | None = None,
    dtype: type = float,
    device: DeviceLike = None,
    requires_grad: bool = False,
    pinned: bool = False,
    retain_grad: bool = False,
    **kwargs,
) -> warp.array:
    """Return an uninitialized array.

    Args:
        shape: Array dimensions
        dtype: Type of each element, e.g.: `warp.vec3`, `warp.mat33`, etc
        device: Device that array will live on
        requires_grad: Whether the array will be tracked for back propagation
        pinned: Whether the array uses pinned host memory (only applicable to CPU arrays)
        retain_grad: Whether to preserve gradients during backward instead of zeroing after read

    Returns:
        A warp.array object representing the allocation
    """

    # backwards compatibility for case where users called wp.empty(n=length, ...)
    if "n" in kwargs:
        shape = (kwargs["n"],)
        del kwargs["n"]

    # ensure shape is specified, even if creating a zero-sized array
    if shape is None:
        shape = 0

    arr = warp.array(
        shape=shape,
        dtype=dtype,
        device=device,
        requires_grad=requires_grad,
        pinned=pinned,
        retain_grad=retain_grad,
        **kwargs,
    )

    # During APIC capture, register the region immediately so that subsequent
    # operations (zero_(), fill_(), copy()) can be recorded in the byte stream.
    # track_array marks the region transient if this array was allocated by the
    # active capture (see array._init_new / APICapture.track_array).
    if runtime._apic_capture is not None:
        runtime._apic_capture.track_array(arr)

    return arr


@warp_function
def empty_like(
    src: Array,
    device: DeviceLike = None,
    requires_grad: bool | None = None,
    pinned: bool | None = None,
    retain_grad: bool = False,
) -> warp.array:
    """Return an uninitialized array with the same type and dimension of another array.

    Args:
        src: The template array to use for shape, data type, and device
        device: The device where the new array will be created (defaults to src.device)
        requires_grad: Whether the array will be tracked for back propagation
        pinned: Whether the array uses pinned host memory (only applicable to CPU arrays)
        retain_grad: Whether to preserve gradients during backward instead of zeroing after read

    Returns:
        A warp.array object representing the allocation
    """

    if device is None:
        device = src.device

    if requires_grad is None:
        if hasattr(src, "requires_grad"):
            requires_grad = src.requires_grad
        else:
            requires_grad = False

    if pinned is None:
        if hasattr(src, "pinned"):
            pinned = src.pinned
        else:
            pinned = False

    arr = empty(
        shape=src.shape,
        dtype=src.dtype,
        device=device,
        requires_grad=requires_grad,
        pinned=pinned,
        retain_grad=retain_grad,
    )
    return arr


@warp_function
def from_numpy(
    arr: np.ndarray,
    dtype: type | None = None,
    shape: Sequence[int] | None = None,
    device: DeviceLike = None,
    requires_grad: bool = False,
    retain_grad: bool = False,
) -> warp.array:
    """Return a Warp array created from a NumPy array.

    Args:
        arr: The NumPy array providing the data to construct the Warp array.
        dtype: The data type of the new Warp array. If this is not provided, the data type will be inferred.
        shape: The shape of the Warp array.
        device: The device on which the Warp array will be constructed.
        requires_grad: Whether gradients will be tracked for this array.
        retain_grad: Whether to preserve gradients during backward instead of zeroing after read

    Raises:
        RuntimeError: The data type of the NumPy array is not supported.
    """
    if dtype is None:
        base_type = warp._src.types.np_dtype_to_warp_type.get(arr.dtype)
        if base_type is None:
            raise RuntimeError(f"Unsupported NumPy data type '{arr.dtype}'.")

        dim_count = len(arr.shape)
        if dim_count == 2:
            dtype = warp._src.types.vector(length=arr.shape[1], dtype=base_type)
        elif dim_count == 3:
            dtype = warp._src.types.matrix(shape=(arr.shape[1], arr.shape[2]), dtype=base_type)
        else:
            dtype = base_type

    return warp.array(
        data=arr,
        dtype=dtype,
        shape=shape,
        device=device,
        requires_grad=requires_grad,
        retain_grad=retain_grad,
    )


def _get_array_allocator(value: warp.array) -> Allocator | None:
    """Return the allocator backing ``value``, following Warp array views to their owner."""

    while warp._src.types.is_array(value):
        allocator = getattr(value, "_allocator", None)
        if allocator is not None:
            return allocator
        value = getattr(value, "_ref", None)

    return None


def _get_array_memory_kind(value: warp.array) -> MemoryKind:
    """Return observed memory kind for ``value``, following views to their owner."""

    while warp._src.types.is_array(value):
        ref = getattr(value, "_ref", None)
        if ref is not None and warp._src.types.is_array(ref):
            value = ref
            continue

        cached_memory_kind = getattr(value, "_memory_kind", None)
        if cached_memory_kind is not None:
            return cached_memory_kind

        device = getattr(value, "device", None)
        if device is None:
            return MemoryKind.UNKNOWN

        if device.is_cpu:
            memory_kind = MemoryKind.PINNED if getattr(value, "pinned", False) else MemoryKind.HOST
            value._memory_kind = memory_kind
            return memory_kind

        ptr = getattr(value, "ptr", None)
        if ptr is None:
            return MemoryKind.UNKNOWN

        if device.is_cuda:
            with device.context_guard:
                native_kind = runtime.core.wp_cuda_pointer_get_memory_kind(device.context, ptr)
            try:
                memory_kind = MemoryKind(native_kind)
            except ValueError:
                memory_kind = MemoryKind.UNKNOWN
            value._memory_kind = memory_kind
            return memory_kind

        return MemoryKind.UNKNOWN

    return MemoryKind.UNKNOWN


def can_access(device: DeviceLike, resource) -> bool:
    """Return whether ``device`` can directly access ``resource``.

    In this release, ``resource`` must be a concrete Warp array. The query uses the resource's observed memory kind
    where available, including CUDA managed, CUDA device, CUDA mempool, and pinned host memory, and returns ``False``
    when access cannot be verified.

    Args:
        device: The device that needs to access ``resource``.
        resource: The resource to query. Concrete Warp array instances such as :class:`warp.array` and
            :class:`warp.indexedarray` are currently supported.

    Returns:
        ``True`` if Warp can verify that ``device`` can directly access ``resource``, otherwise ``False``.

    Raises:
        TypeError: If ``resource`` is not a concrete Warp array.
    """

    device = runtime.get_device(device)

    if not warp._src.types.is_array(resource) or getattr(resource, "device", None) is None:
        raise TypeError("wp.can_access() only supports concrete Warp arrays in this release")

    return _is_array_accessible_from_device(resource, device)


def _is_array_accessible_from_device(value: warp.array, device: Device) -> bool:
    """Return whether ``device`` can directly access ``value`` as a kernel argument."""

    return _classify_array_access_from_device(value, device) == _ArrayAccessStatus.ACCESSIBLE


def _classify_array_access_from_device(value: warp.array, device: Device) -> _ArrayAccessStatus:
    """Classify whether ``device`` can directly access ``value`` as a kernel argument."""

    access_status = _ArrayAccessStatus.ACCESSIBLE
    for backing_array in _iter_array_access_backing_arrays(value):
        backing_access_status = _classify_single_array_access_from_device(backing_array, device)
        if backing_access_status == _ArrayAccessStatus.INACCESSIBLE:
            return _ArrayAccessStatus.INACCESSIBLE
        if backing_access_status == _ArrayAccessStatus.UNKNOWN:
            access_status = _ArrayAccessStatus.UNKNOWN

    return access_status


def _iter_array_access_backing_arrays(value: warp.array):
    """Yield every concrete array pointer that backs ``value`` as a kernel argument."""

    if isinstance(value, warp.indexedarray) and value.data is not None:
        yield value.data
        for index_array in value.indices:
            if index_array is not None:
                yield index_array
        return

    yield value


def _classify_single_array_access_from_device(value: warp.array, device: Device) -> _ArrayAccessStatus:
    """Classify whether ``device`` can directly access one concrete array allocation."""

    device = runtime.get_device(device)
    value_device = value.device

    if device.context == value_device.context:
        return _ArrayAccessStatus.ACCESSIBLE

    memory_kind = _get_array_memory_kind(value)

    if device.is_cuda and value_device.is_cpu:
        if value.pinned and device.is_uva:
            return _ArrayAccessStatus.ACCESSIBLE
        if device.is_cpu_memory_access_from_gpu_supported:
            return _ArrayAccessStatus.ACCESSIBLE
        return _ArrayAccessStatus.INACCESSIBLE

    if device.is_cpu and value_device.is_cuda:
        if memory_kind == MemoryKind.CUDA_MANAGED:
            if (
                value_device.is_concurrent_managed_access_supported
                or value_device.is_gpu_memory_access_from_cpu_supported
            ):
                return _ArrayAccessStatus.ACCESSIBLE
            return _ArrayAccessStatus.INACCESSIBLE
        if memory_kind in (MemoryKind.CUDA_DEVICE, MemoryKind.CUDA_MEMPOOL):
            return _ArrayAccessStatus.INACCESSIBLE

        # Custom and externally wrapped CUDA allocations may use memory kinds
        # that Warp cannot classify yet.
        return _ArrayAccessStatus.UNKNOWN

    if device.is_cuda and value_device.is_cuda:
        if memory_kind == MemoryKind.CUDA_MANAGED:
            if device.is_managed_memory_supported and value_device.is_managed_memory_supported:
                return _ArrayAccessStatus.ACCESSIBLE
            return _ArrayAccessStatus.INACCESSIBLE
        if memory_kind == MemoryKind.CUDA_MEMPOOL:
            allocator = _get_array_allocator(value)
            if not isinstance(allocator, CudaMempoolAllocator):
                # is_mempool_access_enabled() checks Warp's/default device pool. Externally wrapped or custom
                # mempool pointers may come from another pool whose access flags Warp did not query.
                return _ArrayAccessStatus.UNKNOWN
            if is_mempool_access_enabled(value_device, device):
                return _ArrayAccessStatus.ACCESSIBLE
            return _ArrayAccessStatus.INACCESSIBLE
        if memory_kind == MemoryKind.CUDA_DEVICE:
            if is_peer_access_enabled(value_device, device):
                return _ArrayAccessStatus.ACCESSIBLE
            return _ArrayAccessStatus.INACCESSIBLE

        # Unclassified memory kinds do not expose enough information for launch
        # array access checks to choose the correct access API.
        return _ArrayAccessStatus.UNKNOWN

    return _ArrayAccessStatus.INACCESSIBLE


def _format_array_memory_kind(value: warp.array) -> str:
    kind_names = []
    for backing_array in _iter_array_access_backing_arrays(value):
        kind_name = _get_array_memory_kind(backing_array).name
        if kind_name not in kind_names:
            kind_names.append(kind_name)

    if len(kind_names) == 1:
        return f"memory_kind={kind_names[0]}"

    return f"memory_kinds=[{', '.join(kind_names)}]"


def _raise_launch_array_access_error(
    kernel,
    arg_name: str,
    value: warp.array,
    device: Device,
    mode: warp.config.LaunchArrayAccessMode,
) -> None:
    memory_kind = _format_array_memory_kind(value)
    if mode == warp.config.LaunchArrayAccessMode.STRICT:
        # STRICT rejects any off-device array, even one the launch device could access.
        raise RuntimeError(
            f"Error launching kernel '{kernel.key}' on device='{device}': "
            "warp.config.LaunchArrayAccessMode.STRICT requires every Warp array argument "
            f"to be allocated on the launch device, but argument '{arg_name}' is on "
            f"device={value.device} ({memory_kind}). Move the array to '{device}', or use "
            "warp.config.LaunchArrayAccessMode.CHECKED to allow the launch when the launch "
            "device can access this allocation."
        )
    else:
        # CHECKED only reaches here once the array is classified as inaccessible.
        raise RuntimeError(
            f"Error launching kernel '{kernel.key}', trying to launch on device='{device}', "
            f"but input array for argument '{arg_name}' is on device={value.device} ({memory_kind}), "
            f"whose memory is not accessible or cannot be verified as accessible from "
            f"'{device}'. Move the array to '{device}', enable the required peer/mempool/coherent access, "
            f"or set warp.config.launch_array_access_mode = warp.config.LaunchArrayAccessMode.RELAXED "
            f"only if this launch is valid for the hardware and memory kind."
        )


def _warn_unknown_launch_array_access(kernel, arg_name: str, value: warp.array, device: Device) -> None:
    key = (kernel.key, arg_name, value.device.alias, device.alias)
    if key in _launch_array_access_warnings_seen:
        _launch_array_access_warnings_seen.move_to_end(key)
        return

    _launch_array_access_warnings_seen[key] = None
    if len(_launch_array_access_warnings_seen) > _LAUNCH_ARRAY_ACCESS_WARNING_CACHE_SIZE:
        _launch_array_access_warnings_seen.popitem(last=False)

    log_warning(
        f"warp.config.LaunchArrayAccessMode.CHECKED cannot verify cross-device access for kernel '{kernel.key}' "
        f"argument '{arg_name}' from device={value.device} to launch device='{device}' "
        f"({_format_array_memory_kind(value)}): Warp cannot verify access requirements for this memory kind or allocation. "
        "The launch will proceed but may result in errors. Use warp.config.LaunchArrayAccessMode.STRICT to reject this launch, or "
        "warp.config.LaunchArrayAccessMode.RELAXED to suppress this diagnostic.",
        category=UserWarning,
        stacklevel=3,
    )


def _validate_launch_array_access(kernel, arg_name: str, value: warp.array, device: Device) -> None:
    mode = warp.config.launch_array_access_mode

    if value.device == device:
        return

    if mode == warp.config.LaunchArrayAccessMode.STRICT:
        _raise_launch_array_access_error(kernel, arg_name, value, device, mode)
    elif mode == warp.config.LaunchArrayAccessMode.CHECKED:
        access_status = _classify_array_access_from_device(value, device)
        if access_status == _ArrayAccessStatus.INACCESSIBLE:
            _raise_launch_array_access_error(kernel, arg_name, value, device, mode)
        elif access_status == _ArrayAccessStatus.UNKNOWN:
            _warn_unknown_launch_array_access(kernel, arg_name, value, device)
        return
    else:
        raise ValueError(
            f"warp.config.launch_array_access_mode must be a warp.config.LaunchArrayAccessMode value, got {mode!r}"
        )


def event_from_ipc_handle(handle, device: DeviceLike = None) -> Event:
    """Create an event from an IPC handle.

    Args:
        handle: The interprocess event handle for an existing CUDA event.
        device: Device to associate with the event.

    Returns:
        An event created from the interprocess event handle ``handle``.

    Raises:
        RuntimeError: IPC is not supported on ``device``.
    """

    try:
        # Performance note: try first, ask questions later
        device = warp._src.context.runtime.get_device(device)
    except Exception:
        # Fallback to using the public API for retrieving the device,
        # which takes take of initializing Warp if needed.
        device = warp._src.context.get_device(device)

    if device.is_ipc_supported is False:
        raise RuntimeError(f"IPC is not supported on device {device}.")

    event = Event(
        device=device, cuda_event=warp._src.context.runtime.core.wp_cuda_ipc_open_event_handle(device.context, handle)
    )
    # Events created from IPC handles must be freed with cuEventDestroy
    event.owner = True

    return event


# given a kernel destination argument type and a value convert
#  to a c-type that can be passed to a kernel
def pack_arg(kernel, arg_type, arg_name, value, device, adjoint=False):
    device = runtime.get_device(device)

    if warp._src.types.is_array(arg_type):
        if value is None:
            # allow for NULL arrays
            return arg_type.__ctype__()

        elif isinstance(value, warp._src.types.array_t):
            # accept array descriptors verbatim
            return value

        else:
            # check for array type
            # - in forward passes, array types have to match
            # - in backward passes, indexed array gradients are regular arrays
            expected_family = warp.array if adjoint else warp._src.types.concrete_array_type(arg_type)
            if type(value) is expected_family:
                # Keep ordinary built-in arrays on the existing fast path.
                value_family = expected_family
            else:
                try:
                    value_family = warp._src.types._resolve_array_family(value)
                except TypeError as e:
                    adj = "adjoint " if adjoint else ""
                    raise RuntimeError(f"Error launching kernel '{kernel.key}', {adj}argument '{arg_name}': {e}") from e
            array_matches = value_family is expected_family

            if not array_matches:
                # if a regular Warp array is required, try converting from __cuda_array_interface__ or __array_interface__
                if value_family is None and warp._src.types.matches_array_class(arg_type, warp.array):
                    if device.is_cuda:
                        # check for __cuda_array_interface__
                        try:
                            interface = value.__cuda_array_interface__
                        except AttributeError:
                            pass
                        else:
                            return warp._src.types.array_ctype_from_interface(
                                interface, dtype=arg_type.dtype, owner=value
                            )
                    else:
                        # check for __array_interface__
                        try:
                            interface = value.__array_interface__
                        except AttributeError:
                            pass
                        else:
                            return warp._src.types.array_ctype_from_interface(
                                interface, dtype=arg_type.dtype, owner=value
                            )
                        # check for __array__() method, e.g. Torch CPU tensors
                        try:
                            interface = value.__array__().__array_interface__
                        except AttributeError:
                            pass
                        else:
                            return warp._src.types.array_ctype_from_interface(
                                interface, dtype=arg_type.dtype, owner=value
                            )

                adj = "adjoint " if adjoint else ""
                raise RuntimeError(
                    f"Error launching kernel '{kernel.key}', {adj}argument '{arg_name}' expects an array of type {warp._src.types.type_repr(arg_type)}, but passed value has type {type(value).__name__}."
                )

            # check subtype
            if not warp._src.types.types_equal(value.dtype, arg_type.dtype):
                adj = "adjoint " if adjoint else ""
                raise RuntimeError(
                    f"Error launching kernel '{kernel.key}', {adj}argument '{arg_name}' expects an array with dtype={arg_type.dtype} but passed array has dtype={value.dtype}."
                )

            # check dimensions
            if value.ndim != arg_type.ndim:
                adj = "adjoint " if adjoint else ""
                raise RuntimeError(
                    f"Error launching kernel '{kernel.key}', {adj}argument '{arg_name}' expects an array with {arg_type.ndim} dimension(s) but the passed array has {value.ndim} dimension(s)."
                )

            # Optional diagnostic check for mixed-device launches. By default, array pointers are passed
            # through and the hardware access rules determine whether the launch is valid.
            if warp.config.launch_array_access_mode != warp.config.LaunchArrayAccessMode.RELAXED:
                _validate_launch_array_access(kernel, arg_name, value, device)

            if type(value) is expected_family:
                return value.__ctype__()
            try:
                return warp._src.types._validate_array_subclass_descriptor(
                    value, value.__ctype__(), expected_family, arg_type.ndim
                )
            except Exception as e:
                adj = "adjoint " if adjoint else ""
                raise RuntimeError(f"Error launching kernel '{kernel.key}', {adj}argument '{arg_name}': {e}") from e

    # Handle Texture1D, Texture2D and Texture3D types (when used as type annotations)
    elif arg_type is Texture1D:
        if value is None:
            return texture1d_t()
        if isinstance(value, Texture1D):
            return value.__ctype__()
        if isinstance(value, texture1d_t):
            return value
        raise RuntimeError(
            f"Error launching kernel '{kernel.key}', argument '{arg_name}' expects Texture1D "
            f"but got {type(value).__name__}"
        )

    elif arg_type is Texture2D:
        if value is None:
            return texture2d_t()
        if isinstance(value, Texture2D):
            return value.__ctype__()
        if isinstance(value, texture2d_t):
            return value
        raise RuntimeError(
            f"Error launching kernel '{kernel.key}', argument '{arg_name}' expects Texture2D "
            f"but got {type(value).__name__}"
        )

    elif arg_type is Texture3D:
        if value is None:
            return texture3d_t()
        if isinstance(value, Texture3D):
            return value.__ctype__()
        if isinstance(value, texture3d_t):
            return value
        raise RuntimeError(
            f"Error launching kernel '{kernel.key}', argument '{arg_name}' expects Texture3D "
            f"but got {type(value).__name__}"
        )

    elif isinstance(arg_type, warp._src.codegen.Struct):
        if value is None:
            raise RuntimeError(
                f"Error launching kernel '{kernel.key}', argument '{arg_name}' expects {arg_type.key} but got None"
            )
        return value.__ctype__()

    # try to convert to a value type (vec3, mat33, etc)
    elif issubclass(arg_type, ctypes.Array):
        # simple value types don't have gradient arrays, but native built-in signatures still expect a non-null adjoint value of the correct type
        if value is None and adjoint:
            return arg_type(0)
        if warp._src.types.types_equal(type(value), arg_type):
            return value
        else:
            if isinstance(value, (bool, warp.bool, np.bool_, np.integer, np.floating)):
                log_warning(
                    f"Implicit conversion from a value of type `{type(value).__name__}` to the composite type "
                    f"`{type_str(arg_type)}` for kernel parameter '{arg_name}' is deprecated. "
                    f"Construct the value explicitly, e.g.: `{type_str(arg_type)}(...)`.",
                    category=DeprecationWarning,
                    stacklevel=4,
                )
                # Normalize values so transformations broadcast like the other composite types.
                value = float(value) if isinstance(value, np.floating) else int(value)
            elif value is not None and not hasattr(value, "__len__"):
                raise RuntimeError(
                    f"Error launching kernel '{kernel.key}', argument '{arg_name}' expects "
                    f"{type_str(arg_type)} but got a single value of type {type(value).__name__}. "
                    f"Construct the value explicitly, e.g.: {type_str(arg_type)}(...)."
                )
            # try constructing the required value from the argument (handles tuple / list, Gf.Vec3 case)
            try:
                return arg_type(value)
            except Exception as e:
                raise ValueError(f"Failed to convert argument for param {arg_name} to {type_str(arg_type)}") from e

    elif issubclass(arg_type, ctypes.Structure):
        # Native types are always ctypes structures, so scalar arguments can skip this check.
        if warp._src.types.is_native_type(arg_type):
            return warp._src.types.native_value_to_ctype(value, arg_type)
        # ctypes Structure types (like texture1d_t, texture2d_t, texture3d_t)
        if isinstance(value, arg_type):
            # Already the correct ctypes structure, pass directly
            return value
        # Check if value is a Texture object that needs conversion
        if arg_type is texture1d_t and isinstance(value, Texture1D):
            # check device
            if value.device != device:
                raise RuntimeError(
                    f"Error launching kernel '{kernel.key}', trying to launch on device='{device}', "
                    f"but input texture for argument '{arg_name}' is on device={value.device}."
                )
            return value.__ctype__()
        if arg_type is texture2d_t and isinstance(value, Texture2D):
            # check device
            if value.device != device:
                raise RuntimeError(
                    f"Error launching kernel '{kernel.key}', trying to launch on device='{device}', "
                    f"but input texture for argument '{arg_name}' is on device={value.device}."
                )
            return value.__ctype__()
        if arg_type is texture3d_t and isinstance(value, Texture3D):
            # check device
            if value.device != device:
                raise RuntimeError(
                    f"Error launching kernel '{kernel.key}', trying to launch on device='{device}', "
                    f"but input texture for argument '{arg_name}' is on device={value.device}."
                )
            return value.__ctype__()
        raise RuntimeError(
            f"Error launching kernel '{kernel.key}', argument '{arg_name}' expects {arg_type.__name__} "
            f"but got {type(value).__name__}"
        )

    elif isinstance(value, arg_type):
        try:
            # try to pack as a scalar type
            if arg_type is warp._src.types.float16:
                return arg_type._type_(warp._src.types.float_to_half_bits(value.value))
            elif arg_type is warp._src.types.bfloat16:
                return arg_type._type_(warp._src.types.float_to_bfloat16_bits(value.value))
            else:
                return arg_type._type_(value.value)
        except Exception as e:
            raise RuntimeError(
                "Error launching kernel, unable to pack kernel parameter type "
                f"{type(value)} for param {arg_name}, expected {arg_type}"
            ) from e

    else:
        # scalar args don't have gradient arrays, but native built-in signatures still expect a non-null scalar adjoint
        if value is None and adjoint:
            return arg_type._type_(0)
        try:
            # try to pack as a scalar type
            if arg_type is warp._src.types.float16:
                return arg_type._type_(warp._src.types.float_to_half_bits(value))
            elif arg_type is warp._src.types.bfloat16:
                return arg_type._type_(warp._src.types.float_to_bfloat16_bits(value))
            else:
                return arg_type._type_(value)
        except Exception as e:
            raise RuntimeError(
                "Error launching kernel, unable to pack kernel parameter type "
                f"{type(value)} for param {arg_name}, expected {arg_type}"
            ) from e


def _build_cpu_args_structs(kernel, hooks, params, adjoint):
    """Build the ArgsStruct (and AdjArgsStruct) for a CPU kernel launch.

    Reuses the same struct-building logic as ``invoke()`` but returns the structs
    instead of calling the kernel, so they can be passed to ``wp_cpu_launch_kernel``.
    """
    param_types = tuple(type(p) for p in params[1:])
    cache_key = (param_types, adjoint)

    cached = kernel._invoke_cache.get(cache_key)
    if cached is not None:
        if adjoint:
            ArgsStruct, AdjArgsStruct, fields, adj_fields = cached
        else:
            ArgsStruct, fields = cached

        args = ArgsStruct()
        for i, field in enumerate(fields):
            setattr(args, field[0], params[1 + i])

        if not adjoint:
            return args, None

        adj_args = AdjArgsStruct()
        for i, field in enumerate(adj_fields):
            setattr(adj_args, field[0], params[1 + len(fields) + i])
        return args, adj_args

    # Slow path: build struct types and cache
    fields = []
    for i in range(len(kernel.adj.args)):
        arg_name = kernel.adj.args[i].label
        field = (arg_name, type(params[1 + i]))
        fields.append(field)

    ArgsStruct = type("ArgsStruct", (ctypes.Structure,), {"_fields_": fields})
    args = ArgsStruct()
    for i, field in enumerate(fields):
        setattr(args, field[0], params[1 + i])

    if not adjoint:
        kernel._invoke_cache[cache_key] = (ArgsStruct, fields)
        return args, None

    adj_fields = []
    for i in range(len(kernel.adj.args)):
        arg_name = kernel.adj.args[i].label
        field = (arg_name, type(params[1 + len(fields) + i]))
        adj_fields.append(field)

    AdjArgsStruct = type("AdjArgsStruct", (ctypes.Structure,), {"_fields_": adj_fields})
    adj_args = AdjArgsStruct()
    for i, field in enumerate(adj_fields):
        setattr(adj_args, field[0], params[1 + len(fields) + i])

    kernel._invoke_cache[cache_key] = (ArgsStruct, AdjArgsStruct, fields, adj_fields)
    return args, adj_args


def _launch_cpu_kernel_apic(kernel, hooks, params, adjoint, bounds, apic_info) -> None:
    """Pass a CPU launch to ``wp_cpu_launch_kernel()`` with its APIC launch info.

    While this thread records a capture, native code records the launch without
    running it, so it needs neither the argument structs nor the entry point.
    """
    if runtime.core.wp_apic_get_recording_state():
        runtime.core.wp_cpu_launch_kernel(None, ctypes.byref(bounds), None, None, ctypes.byref(apic_info))
        return

    args_struct, adj_args_struct = _build_cpu_args_structs(kernel, hooks, params, adjoint)
    func = hooks.backward if adjoint else hooks.forward
    runtime.core.wp_cpu_launch_kernel(
        ctypes.cast(func, ctypes.c_void_p),
        ctypes.byref(bounds),
        ctypes.byref(args_struct) if args_struct is not None else None,
        ctypes.byref(adj_args_struct) if adj_args_struct is not None else None,
        ctypes.byref(apic_info),
    )


# invoke a CPU kernel by passing the parameters as a ctypes structure
def invoke(kernel, hooks, params: Sequence[Any], adjoint: bool):
    # Build cache key from parameter types
    param_types = tuple(type(p) for p in params[1:])  # skip launch bounds
    cache_key = (param_types, adjoint)

    cached = kernel._invoke_cache.get(cache_key)
    if cached is not None:
        # Fast path: use cached struct types
        if adjoint:
            ArgsStruct, AdjArgsStruct, fields, adj_fields = cached
        else:
            ArgsStruct, fields = cached

        args = ArgsStruct()
        for i, field in enumerate(fields):
            setattr(args, field[0], params[1 + i])

        if not adjoint:
            hooks.forward(ctypes.byref(params[0]), ctypes.byref(args))
        else:
            adj_args = AdjArgsStruct()
            for i, field in enumerate(adj_fields):
                setattr(adj_args, field[0], params[1 + len(fields) + i])
            hooks.backward(ctypes.byref(params[0]), ctypes.byref(args), ctypes.byref(adj_args))
        return

    # Slow path: build struct types and cache them
    fields = []
    for i in range(0, len(kernel.adj.args)):
        arg_name = kernel.adj.args[i].label
        field = (arg_name, type(params[1 + i]))  # skip the first argument, which is the launch bounds
        fields.append(field)

    ArgsStruct = type("ArgsStruct", (ctypes.Structure,), {"_fields_": fields})

    args = ArgsStruct()
    for i, field in enumerate(fields):
        name = field[0]
        setattr(args, name, params[1 + i])

    if not adjoint:
        kernel._invoke_cache[cache_key] = (ArgsStruct, fields)
        hooks.forward(ctypes.byref(params[0]), ctypes.byref(args))

    # for adjoint kernels the adjoint arguments are passed through a second struct
    else:
        adj_fields = []

        for i in range(0, len(kernel.adj.args)):
            arg_name = kernel.adj.args[i].label
            field = (arg_name, type(params[1 + len(fields) + i]))  # skip the first argument, which is the launch bounds
            adj_fields.append(field)

        AdjArgsStruct = type("AdjArgsStruct", (ctypes.Structure,), {"_fields_": adj_fields})

        adj_args = AdjArgsStruct()
        for i, field in enumerate(adj_fields):
            name = field[0]
            setattr(adj_args, name, params[1 + len(fields) + i])

        kernel._invoke_cache[cache_key] = (ArgsStruct, AdjArgsStruct, fields, adj_fields)
        hooks.backward(ctypes.byref(params[0]), ctypes.byref(args), ctypes.byref(adj_args))


def invoke_cpu_blocks(kernel, hooks, params: Sequence[Any], adjoint: bool):
    """Invoke a cooperative CPU kernel and surface recoverable dispatcher errors."""
    args, adj_args = _build_cpu_args_structs(kernel, hooks, params, adjoint)
    runtime.core.wp_take_cpu_block_error()
    if adjoint:
        hooks.backward(ctypes.byref(params[0]), ctypes.byref(args), ctypes.byref(adj_args))
    else:
        hooks.forward(ctypes.byref(params[0]), ctypes.byref(args))

    block_error = runtime.core.wp_take_cpu_block_error()
    if block_error:
        message = block_error.decode("utf-8", errors="replace")
        raise RuntimeError(f"Error launching kernel '{kernel.key}' on device 'cpu': {message}")


def _build_cuda_kernel_params(params: Sequence[Any]):
    kernel_args = [ctypes.c_void_p(ctypes.addressof(x)) for x in params]
    return (ctypes.c_void_p * len(kernel_args))(*kernel_args)


def _raise_cuda_launch_error(kernel: Kernel, device: Device, hooks: KernelHooks, adjoint: bool) -> None:
    """Raise a RuntimeError describing a failed CUDA kernel launch.

    Call only on the failure path (``if wp_cuda_launch_kernel(...):``) so the
    success path -- the overwhelming majority of launches -- never enters this
    function. The seven call sites must keep the launch+raise inlined and in sync.

    A kernel whose dynamic shared memory could not be configured fails every launch, since
    the same byte count goes to ``cuLaunchKernel``. The load-time warning fires only once
    because hooks are cached, so this is the only diagnostic from the second launch onward.
    """
    direction = "backward" if adjoint else "forward"
    shortfall = hooks.backward_smem_shortfall if adjoint else hooks.forward_smem_shortfall
    if shortfall is not None:
        raise RuntimeError(
            f"Error launching kernel: {kernel.key} on device {device}: the {direction} kernel requests "
            f"{hooks.backward_smem_bytes if adjoint else hooks.forward_smem_bytes} bytes of dynamic shared "
            f"memory, {shortfall}. {_SMEM_MITIGATION_MSG}"
        )

    err = runtime.get_error_string()
    raise RuntimeError(f"Error launching kernel: {kernel.key} on device {device}: {err}")


class Launch:
    """Represent all data required for a kernel launch so that launches can be replayed quickly.

    Users should not directly instantiate this class, instead use
    ``wp.launch(..., record_cmd=True)`` to record a launch.
    """

    def __init__(
        self,
        kernel,
        device: Device,
        hooks: KernelHooks | None = None,
        params: Sequence[Any] | None = None,
        params_addr: Sequence[ctypes.c_void_p] | None = None,
        bounds: LaunchBounds | None = None,
        max_blocks: int = 0,
        block_dim: int | None = None,
        adjoint: bool = False,
        fwd_args: list[Any] | None = None,
        adj_args: list[Any] | None = None,
    ):
        block_dim = _resolve_launch_block_dim(device, block_dim)

        # retain the module executable so it doesn't get unloaded
        self.module_exec = kernel.module.load(device, block_dim)
        if not self.module_exec:
            raise RuntimeError(f"Failed to load module {kernel.module.name} on device {device}")

        # if not specified look up hooks
        if not hooks:
            hooks = self.module_exec.get_kernel_hooks(kernel)

        # if not specified set a zero bound sized to match the compiled kernel
        if not bounds:
            bounds = launch_bounds_t((0,) * kernel.adj.kernel_dim)

        # cluster_dim is resolved and cached on the hooks at load time; the only
        # per-launch cluster work is the alignment guards, which short-circuit
        # for the common unclustered case.
        _validate_cluster_launch(hooks.cluster_dim, bounds.size, block_dim, max_blocks)

        # if not specified then build a list of default value params for args
        if not params:
            params = []
            params.append(bounds)

            # Pack forward parameters
            for a in kernel.adj.args:
                if warp._src.types.is_array(a.type):
                    params.append(a.type.__ctype__())
                elif isinstance(a.type, warp._src.codegen.Struct):
                    params.append(a.type().__ctype__())
                elif warp._src.types.type_is_composite(a.type):
                    # composite types cannot be built from a single value implicitly
                    params.append(a.type(0))
                else:
                    params.append(pack_arg(kernel, a.type, a.label, 0, device, False))

            # Pack adjoint parameters if adjoint=True
            if adjoint:
                for a in kernel.adj.args:
                    if warp._src.types.is_array(a.type):
                        params.append(a.type.__ctype__())
                    elif isinstance(a.type, warp._src.codegen.Struct):
                        params.append(a.type().__ctype__())
                    elif warp._src.types.type_is_composite(a.type):
                        # composite types cannot be built from a single value implicitly
                        params.append(a.type(0))
                    else:
                        # For primitive types in adjoint mode, initialize with 0
                        params.append(pack_arg(kernel, a.type, a.label, 0, device, True))

            # Create array of parameter addresses
            params_addr = _build_cuda_kernel_params(params)

        self.kernel = kernel
        self.hooks = hooks
        self.params = params
        self.params_addr = params_addr
        self.device: Device = device
        """The device to launch on.
        This should not be changed after the launch object is created.
        """

        self.bounds: LaunchBounds = bounds
        """The launch bounds. Update with :meth:`set_dim`."""

        self.max_blocks: int = max_blocks
        """The maximum number of CUDA thread blocks to use."""

        self.block_dim: int = block_dim
        """The number of threads per block."""

        self.cluster_dim: int = hooks.cluster_dim
        """The number of CUDA thread blocks per Thread Block Cluster."""

        self.adjoint: bool = adjoint
        """Whether to run the adjoint kernel instead of the forward kernel."""

        self.grid_stride: bool = kernel.grid_stride
        """Whether the kernel uses a grid-stride loop (vs the lean 3D launch). Selects the grid shape."""

        # Original (unpacked) kernel arguments, retained so that replaying this
        # launch under an active APIC CPU capture can record an
        # APIC_OP_KERNEL_LAUNCH op (build_launch_info needs the warp.array
        # objects to emit data-pointer relocations). None when the launch was
        # built without explicit args (e.g. the default-params path); such a
        # launch falls back to direct execution and is not APIC-recordable.
        self.fwd_args = fwd_args
        self.adj_args = adj_args

    def set_dim(self, dim: int | list[int] | tuple[int, ...]):
        """Set the launch dimensions.

        Args:
            dim: The dimensions of the launch.

        Raises:
            ValueError: If ``dim`` is invalid, a launch with a nonzero thread count has an extent
                represented by ``wp.tid()`` greater than ``2**31``, or the resized grid is
                incompatible with the launch's CUDA thread-block cluster configuration.
            RuntimeError: If the kernel is not grid-stride and the new dimensions exceed the lean 3D
                grid capacity (~7e16 work items). Decorate the kernel with
                ``@wp.kernel(grid_stride=True)`` to support launch dimensions this large.
        """
        dim, total_dim_size = _normalize_launch_dim(dim)
        _validate_kernel_tid_extents(self.kernel, dim, total_dim_size, self.block_dim)
        new_bounds = _build_launch_bounds_from_tuple(dim, self.kernel.adj.kernel_dim)

        # Guard the impossible lean-grid overflow so a resize fails clearly instead of silently
        # dropping work items (matching wp.launch()).
        if not self.device.is_cpu and not self.grid_stride:
            max_lean_blocks = _lean_grid_max_blocks(self.block_dim)
            if _cuda_grid_blocks(new_bounds.size, self.block_dim) > max_lean_blocks:
                raise RuntimeError(
                    f"Kernel '{self.kernel.key}' set_dim() requires dim.size={new_bounds.size} "
                    f"(block_dim={self.block_dim}), exceeding the lean 3D grid capacity of "
                    f"{max_lean_blocks * (self.block_dim if self.block_dim > 0 else 256)} work items. "
                    f"Decorate the kernel with @wp.kernel(grid_stride=True) to launch dimensions this large."
                )

        self.bounds = new_bounds

        # Re-validate cluster alignment for the new shape: the constructor checked
        # the original dim, but a relaunch with a misaligned dim would otherwise
        # only be caught by the native backstop as an opaque CUDA error. This is
        # off the hot replay path (launch() does not re-validate) and short-
        # circuits for the common unclustered case.
        _validate_cluster_launch(self.cluster_dim, self.bounds.size, self.block_dim, self.max_blocks)

        # launch bounds always at index 0
        self.params[0] = self.bounds

        # for CUDA kernels we need to update the address to each arg
        if self.params_addr:
            self.params_addr[0] = ctypes.c_void_p(ctypes.addressof(self.bounds))

    def set_param_at_index(self, index: int, value: Any, adjoint: bool = False):
        """Set a kernel parameter at an index.

        Args:
            index: The index of the param to set.
            value: The value to set the param to.
        """
        arg_type = self.kernel.adj.args[index].type
        arg_name = self.kernel.adj.args[index].label

        carg = pack_arg(self.kernel, arg_type, arg_name, value, self.device, adjoint)

        if adjoint:
            params_index = index + len(self.kernel.adj.args) + 1
        else:
            params_index = index + 1

        self.params[params_index] = carg

        # for CUDA kernels we need to update the address to each arg
        if self.params_addr:
            self.params_addr[params_index] = ctypes.c_void_p(ctypes.addressof(carg))

        # Keep the retained original args in sync with the packed params. Under an
        # APIC capture, build_launch_info derives data-pointer relocations from the
        # unpacked fwd_args/adj_args (warp.array objects), so leaving them stale
        # would replay the original array and silently ignore this update.
        if adjoint:
            if self.adj_args is not None:
                self.adj_args[index] = value
        elif self.fwd_args is not None:
            self.fwd_args[index] = value

    def set_param_at_index_from_ctype(self, index: int, value: ctypes.Structure | int | float, adjoint: bool = False):
        """Set a kernel parameter at an index without any type conversion.

        Args:
            index: The index of the param to set.
            value: The value to set the param to.
            adjoint: If ``True``, target the adjoint half of the param packet.

        Note:
            This method does not perform warp-level type conversion, so it should not be
            used on array-typed parameters during CPU graph capture. APIC relocation
            metadata requires the original ``warp.array`` objects stored in ``fwd_args``
            to track region IDs; passing a raw ctype struct bypasses that. Use
            ``set_param_at_index()`` instead when a CPU graph capture is active.
        """
        if adjoint:
            params_index = index + len(self.kernel.adj.args) + 1
        else:
            params_index = index + 1

        if isinstance(value, ctypes.Structure):
            # not sure how to directly assign struct->struct without reallocating using ctypes
            self.params[params_index] = value

            # for CUDA kernels we need to update the address to each arg
            if self.params_addr:
                self.params_addr[params_index] = ctypes.c_void_p(ctypes.addressof(value))

        else:
            self.params[params_index].__init__(value)

        # Keep fwd_args in sync so _apic_record_cpu() does not see a stale warp
        # array from a prior set_param_at_index() call. For non-array parameters
        # this is a no-op with respect to APIC (the relocation walker ignores
        # original_value for scalars and structs that contain no array fields).
        if self.fwd_args is not None:
            self.fwd_args[index] = value

    def set_param_by_name(self, name: str, value: Any, adjoint: bool = False):
        """Set a kernel parameter by argument name.

        Args:
            name: The name of the argument to set.
            value: The value to set the argument to.
            adjoint: If ``True``, set the adjoint of this parameter instead of the forward parameter.
        """
        for i, arg in enumerate(self.kernel.adj.args):
            if arg.label == name:
                self.set_param_at_index(i, value, adjoint)
                return

        raise ValueError(f"Argument '{name}' not found in kernel '{self.kernel.key}'")

    def set_param_by_name_from_ctype(self, name: str, value: ctypes.Structure):
        """Set a kernel parameter by argument name with no type conversions.

        Args:
            name: The name of the argument to set.
            value: The value to set the argument to.
        """
        # lookup argument index
        for i, arg in enumerate(self.kernel.adj.args):
            if arg.label == name:
                self.set_param_at_index_from_ctype(i, value)

    def set_params(self, values: Sequence[Any]):
        """Set all parameters.

        Args:
            values: A list of values to set the params to.
        """
        for i, v in enumerate(values):
            self.set_param_at_index(i, v)

    def set_params_from_ctypes(self, values: Sequence[ctypes.Structure]):
        """Set all parameters without performing type-conversions.

        Args:
            values: A list of ctypes or basic int / float types.
        """
        for i, v in enumerate(values):
            self.set_param_at_index_from_ctype(i, v)

    def _apic_record_cpu(self) -> None:
        """Record this launch as an APIC_OP_KERNEL_LAUNCH during a CPU capture.

        Mirrors the recording branch of ``wp.launch`` for CPU: builds the
        per-launch ``APICLaunchInfo`` from the current (possibly
        ``set_param_at_index``-updated) ``params`` plus the retained
        ``fwd_args`` and routes through ``wp_cpu_launch_kernel`` so the launch
        enters the byte stream and replays. Calling the kernel hook directly
        (``invoke``) is invisible to the byte stream and would be dropped on
        replay.
        """
        apic_capture = runtime._apic_capture
        if runtime._apic_graph is not None:
            runtime._apic_graph._retain_module_exec(self.module_exec)
        apic_info = apic_capture.build_launch_info(
            self.kernel,
            self.module_exec,
            self.hooks,
            self.params,
            self.fwd_args,
            self.adjoint,
            adj_args=self.adj_args if self.adjoint else None,
        )
        _launch_cpu_kernel_apic(self.kernel, self.hooks, self.params, self.adjoint, self.bounds, apic_info)

    def launch(self, stream: Stream | None = None) -> None:
        """Launch the kernel.

        Args:
            stream: The stream to launch on.
        """
        if self.device.is_cpu:
            apic_capture = _get_apic_capture_for_device(self.device)
            if apic_capture is not None:
                # Under an active APIC CPU capture, record the launch so it
                # replays from the byte stream. fwd_args is required to emit
                # data-pointer relocations; raise rather than silently skipping
                # the record and falling through to a non-captured invoke().
                if self.fwd_args is None:
                    raise RuntimeError(
                        "Cannot record kernel launch under CPU APIC capture: "
                        "retained argument list is unavailable. "
                        "Use wp.launch() to create a capturable launch command."
                    )
                self._apic_record_cpu()
            elif self.block_dim > 1:
                invoke_cpu_blocks(self.kernel, self.hooks, self.params, self.adjoint)
            else:
                invoke(self.kernel, self.hooks, self.params, self.adjoint)
        else:
            if stream is None:
                stream = self.device.stream

            # If the stream is capturing, we retain the CUDA module so that it doesn't get unloaded
            # before the captured graph is released.
            if len(runtime.captures) > 0 and runtime.core.wp_cuda_stream_is_capturing(stream.cuda_stream):
                capture_id = runtime.core.wp_cuda_stream_get_capture_id(stream.cuda_stream)
                graph = runtime.captures.get(capture_id)
                if graph is not None:
                    graph._retain_module_exec(self.module_exec)

            # Under an active CUDA APIC capture, record this reusable launch into
            # the byte stream (mirrors _apic_record_cpu) so it replays on the CUDA
            # byte-stream path; the live launch still issues onto the captured
            # stream (record-and-execute). fwd_args is required to emit
            # data-pointer relocations; when it is unavailable the launch falls
            # back to a non-recorded execution.
            apic_capture = _get_apic_capture_for_device(self.device, stream)
            apic_info = None
            apic_info_ptr = None
            if apic_capture is not None and self.fwd_args is not None:
                apic_info = apic_capture.build_launch_info(
                    self.kernel,
                    self.module_exec,
                    self.hooks,
                    self.params,
                    self.fwd_args,
                    self.adjoint,
                    adj_args=self.adj_args if self.adjoint else None,
                )
                apic_info_ptr = ctypes.byref(apic_info)

            if self.adjoint:
                if runtime.core.wp_cuda_launch_kernel(
                    self.device.context,
                    self.hooks.backward,
                    self.bounds.size,
                    self.max_blocks,
                    self.block_dim,
                    int(self.grid_stride),
                    self.cluster_dim,
                    self.hooks.backward_smem_bytes,
                    self.params_addr,
                    stream.cuda_stream,
                    apic_info_ptr,
                ):
                    _raise_cuda_launch_error(self.kernel, self.device, self.hooks, True)
            else:
                if runtime.core.wp_cuda_launch_kernel(
                    self.device.context,
                    self.hooks.forward,
                    self.bounds.size,
                    self.max_blocks,
                    self.block_dim,
                    int(self.grid_stride),
                    self.cluster_dim,
                    self.hooks.forward_smem_bytes,
                    self.params_addr,
                    stream.cuda_stream,
                    apic_info_ptr,
                ):
                    _raise_cuda_launch_error(self.kernel, self.device, self.hooks, False)


def _cuda_grid_blocks(total_dim_size: int, block_dim: int) -> int:
    """Number of thread blocks a launch of ``total_dim_size`` threads needs at ``block_dim``.

    ``block_dim`` is clamped to 256 when non-positive, matching the native launcher, so the count
    reflects the grid the kernel is actually launched with. Compared against
    :func:`_lean_grid_max_blocks` to detect a launch exceeding even the lean 3D grid.
    """
    if block_dim <= 0:
        block_dim = 256
    return (total_dim_size + block_dim - 1) // block_dim


def _lean_grid_max_blocks(block_dim: int) -> int:
    """Max blocks the lean (grid_stride=False) grid can address: ``(2**24 // block_dim) * 65535**2``,
    i.e. ~2**24 * 65535**2 ≈ 7.2e16 work items -- far beyond any real launch. launch()/set_dim() raise
    above this rather than silently drop the overflow threads. ``block_dim`` clamps to 256 to match the
    launcher.
    """
    if block_dim <= 0:
        block_dim = 256
    return ((1 << 24) // block_dim) * 65535 * 65535


def _canonicalize_dim(dim: int | Sequence[int]) -> tuple[int, ...]:
    """Convert a launch dimension into a tuple of Python integers.

    ``dim`` may be a scalar integer-like object or any iterable of integer-like
    extents. Values that are not already ``int`` are converted with
    ``operator.index()`` so objects such as NumPy integer scalars are accepted
    while non-integral values fail with the standard indexing error.

    Args:
        dim: Scalar or sequence describing the launch extents.

    Returns:
        A tuple containing one extent per launch dimension.
    """
    if isinstance(dim, int):
        return (dim,)

    if isinstance(dim, tuple):
        if all(isinstance(extent, int) for extent in dim):
            return dim
        return tuple(operator.index(extent) for extent in dim)

    try:
        iterator = iter(dim)
    except TypeError:
        return (operator.index(dim),)

    return tuple(extent if isinstance(extent, int) else operator.index(extent) for extent in iterator)


def _validate_launch_dim(dim: tuple[int, ...]) -> None:
    if len(dim) > LAUNCH_MAX_DIMS:
        raise ValueError(f"Launch dimensions must have at most {LAUNCH_MAX_DIMS} dimensions")


def _normalize_launch_dim(dim: int | Sequence[int]) -> tuple[tuple[int, ...], int]:
    """Validate launch dimensions and compute the total thread count.

    This is the common normalization path for kernel launches and recorded
    launch bounds. It first canonicalizes ``dim`` to a tuple, verifies that the
    number of dimensions fits Warp's launch limit, rejects negative extents, and
    multiplies the extents to produce the total number of launched threads.

    Args:
        dim: Scalar or sequence describing the launch extents.

    Returns:
        A tuple containing the normalized launch extents and their product.

    Raises:
        ValueError: If too many dimensions are provided or any extent is
            negative.
    """
    dim = _canonicalize_dim(dim)
    _validate_launch_dim(dim)

    total = 1
    for extent in dim:
        if extent < 0:
            raise ValueError("Launch dimensions must be non-negative")
        total *= extent

    return dim, total


def _build_launch_bounds_from_tuple(dim: tuple[int, ...], kernel_dim: int) -> LaunchBounds:
    """Build launch bounds while preserving legacy ``wp.tid()`` aliasing.

    Missing trailing dimensions are padded with 1. Extra trailing dimensions
    are folded into ``coord_mult`` so those threads share the same coordinate
    tuple, matching the legacy non-templated launch-bounds behavior.
    """
    padded = dim + (1,) * max(0, kernel_dim - len(dim))
    kept = padded[:kernel_dim]
    extras = padded[kernel_dim:]

    bounds = launch_bounds_t(kept)
    if extras:
        coord_mult = 1
        for extent in extras:
            coord_mult *= extent

        bounds.coord_mult = coord_mult
        bounds.size *= coord_mult

    return bounds


def _validate_kernel_tid_extents(
    kernel: Kernel,
    dim: tuple[int, ...],
    total_dim_size: int,
    block_dim: int | None,
) -> None:
    """Validate launch extents represented by ``wp.tid()``, resolving exact metadata only when needed."""
    candidate = kernel.adj.tid_extent_limit_candidate
    if total_dim_size <= candidate:
        return

    oversized = next(
        ((axis, extent) for axis, extent in enumerate(dim[: kernel.adj.kernel_dim]) if extent > candidate),
        None,
    )
    if oversized is None or kernel.module._get_kernel_tid_extent_limit(kernel, block_dim) is None:
        return

    axis, extent = oversized
    raise ValueError(
        f"Warp cannot launch a kernel using wp.tid() with extent {extent} in dimension {axis}. "
        f"wp.tid() returns signed 32-bit coordinates and supports extents up to {candidate}."
    )


def _build_kernel_launch_bounds(
    dim: int | Sequence[int],
    kernel: Kernel,
    block_dim: int | None = None,
) -> LaunchBounds:
    """Build launch bounds using exact ``wp.tid()`` metadata when required."""
    dim, total_dim_size = _normalize_launch_dim(dim)
    _validate_kernel_tid_extents(kernel, dim, total_dim_size, block_dim)
    return _build_launch_bounds_from_tuple(dim, kernel.adj.kernel_dim)


class _ResolvedBlockDim(int):
    """Mark an already-resolved block dimension passed through internal replay paths."""


def _resolve_launch_block_dim(device: Device, block_dim: int | None, *, enable_cpu_blocks: bool | None = None) -> int:
    """Resolve a requested launch block dimension for ``device``.

    CPU block dimensions greater than one are opt-in and capped at the CUDA
    architectural maximum used by the cooperative scheduler. CUDA resolution
    retains its existing default and non-positive-value behavior.

    ``enable_cpu_blocks`` overrides the current configuration so paired launches
    can retain the CPU execution policy captured when their wrapper was created.
    """
    if isinstance(block_dim, _ResolvedBlockDim):
        return int(block_dim)

    if block_dim is None or block_dim <= 0:
        block_dim = 256

    if not device.is_cpu:
        return block_dim

    if block_dim > 1024:
        raise ValueError(f"block_dim must be at most 1024 on CPU, got {block_dim}")

    if enable_cpu_blocks is None:
        enable_cpu_blocks = warp.config.enable_cpu_blocks

    if block_dim == 1 or not enable_cpu_blocks:
        return 1

    if getattr(runtime, "clang_sanitizer", "") == "address":
        raise NotImplementedError(
            "Cooperative CPU fibers do not support AddressSanitizer builds. "
            "Use block_dim=1 or rebuild Warp without AddressSanitizer."
        )

    return block_dim


@warp_function(sequence_parameters=("inputs", "outputs", "adj_inputs", "adj_outputs"))
def launch(
    kernel,
    dim: int | Sequence[int],
    inputs: Sequence = [],
    outputs: Sequence = [],
    adj_inputs: Sequence = [],
    adj_outputs: Sequence = [],
    device: DeviceLike = None,
    stream: Stream | None = None,
    adjoint: bool = False,
    record_tape: bool = True,
    record_cmd: bool = False,
    max_blocks: int = 0,
    block_dim: int | None = None,
):
    """Launch a Warp kernel on the target device

    Kernel launches are asynchronous with respect to the calling Python thread.

    The default ``wp.config.LaunchArrayAccessMode.RELAXED`` mode does not check
    whether array arguments are accessible from the launch device. Cross-device
    access depends on the access direction, memory kind, and system
    capabilities. An inaccessible array may cause a segmentation fault in a
    CPU kernel or a CUDA illegal memory access. Set
    :attr:`warp.config.launch_array_access_mode` to
    ``wp.config.LaunchArrayAccessMode.CHECKED`` to detect known-invalid
    accesses before launch. Use ``wp.config.LaunchArrayAccessMode.STRICT`` to
    require every Warp array argument to be allocated on the launch device,
    including cross-device allocations the hardware could access. See
    :ref:`launch_array_access_checks` for details and limitations.

    Args:
        kernel: The name of a Warp kernel function, decorated with the :func:`@wp.kernel <warp.kernel>` decorator
        dim: The number of threads to launch the kernel, can be an integer or a
          sequence of integers with a maximum of 4 dimensions.
        inputs: The input parameters to the kernel (optional)
        outputs: The output parameters (optional)
        adj_inputs: The adjoint inputs (optional)
        adj_outputs: The adjoint outputs (optional)
        device: The device to launch on.
        stream: The stream to launch on.
        adjoint: Whether to run forward or backward pass (typically use ``False``).
        record_tape: When ``True``, the launch will be recorded the global
          :class:`warp.Tape` object when present.
        record_cmd: When ``True``, the launch will return a :class:`Launch`
          object. The launch will not occur until the user calls
          :meth:`Launch.launch()`.
        max_blocks: The maximum number of CUDA thread blocks to use.
          Requires a grid-stride loop, which is the default. Launching a
          kernel that opted into the lean launch path with
          ``@wp.kernel(grid_stride=False)`` and ``max_blocks > 0`` raises
          a ``RuntimeError``.
        block_dim: The requested number of threads per block. An omitted or
          non-positive value defaults to 256 on CUDA. On CPU, it defaults to
          256 when :attr:`warp.config.enable_cpu_blocks` is ``True`` and to 1
          otherwise. Explicit CPU values from 2 through 1024 are honored when
          the setting is enabled and otherwise resolve to 1. An explicit 1
          selects one logical thread per block on either device.
    """

    init()

    # if stream is specified, use the associated device
    if stream is not None:
        device = stream.device
    else:
        device = runtime.get_device(device)

    block_dim = _resolve_launch_block_dim(device, block_dim)

    # check function is a Kernel
    if not isinstance(kernel, Kernel):
        raise RuntimeError("Error launching kernel, can only launch functions decorated with @wp.kernel.")

    # debugging aid
    if warp.config.print_launches:
        get_logger().info(f"kernel: {kernel.key} dim: {dim} inputs: {inputs} outputs: {outputs} device: {device}")

    if not kernel.uses_warp_entry_point_abi:
        raise RuntimeError(
            f"Kernel '{kernel.key}' uses entry_point_abi='{kernel.options['entry_point_abi']}' "
            "and cannot be launched with wp.launch()."
        )

    dim, total_dim_size = _normalize_launch_dim(dim)

    if total_dim_size > 0:
        fwd_args = []
        fwd_args.extend(inputs)
        fwd_args.extend(outputs)

        adj_args = []
        adj_args.extend(adj_inputs)
        adj_args.extend(adj_outputs)

        if (len(fwd_args)) != (len(kernel.adj.args)):
            raise RuntimeError(
                f"Error launching kernel '{kernel.key}', passed {len(fwd_args)} arguments but kernel requires {len(kernel.adj.args)}."
            )

        # if it's a generic kernel, infer the required overload from the arguments
        if kernel.is_generic:
            fwd_types = kernel.infer_argument_types(fwd_args)
            kernel = kernel._add_normalized_overload(fwd_types)

        # delay load modules, including new overload if needed
        try:
            module_exec = kernel.module.load(device, block_dim)
        except Exception as error:
            _clear_error_frames(error)
            # this frame is still running, so drop its own reference
            del kernel
            raise

        if not module_exec:
            return

        if not kernel.grid_stride and not device.is_cpu:
            if max_blocks > 0:
                raise RuntimeError(
                    f"Kernel '{kernel.key}' was launched with max_blocks={max_blocks}, but it was compiled "
                    f"without a grid-stride loop (grid_stride=False); capping the block count requires a "
                    f"grid-stride loop. Opt the kernel into grid-stride via @wp.kernel(grid_stride=True), the "
                    f'"default_grid_stride" module option, or wp.config.default_grid_stride=True; or drop '
                    f"max_blocks."
                )

            # Fail clearly on the (practically unreachable) lean-grid overflow instead of dropping threads.
            max_lean_blocks = _lean_grid_max_blocks(block_dim)
            if _cuda_grid_blocks(total_dim_size, block_dim) > max_lean_blocks:
                raise RuntimeError(
                    f"Kernel '{kernel.key}' was launched with dim.size={total_dim_size} (block_dim={block_dim}), "
                    f"exceeding the lean 3D grid capacity of {max_lean_blocks * block_dim} work items. Use "
                    f"@wp.kernel(grid_stride=True) to launch dimensions this large."
                )

        _validate_kernel_tid_extents(kernel, dim, total_dim_size, block_dim)
        bounds = _build_launch_bounds_from_tuple(dim, kernel.adj.kernel_dim)

        # first param is the number of threads
        params = [bounds]

        # converts arguments to kernel's expected ctypes and packs into params
        def pack_args(args, params, adjoint=False):
            for i, a in enumerate(args):
                arg_type = kernel.adj.args[i].type
                arg_name = kernel.adj.args[i].label

                params.append(pack_arg(kernel, arg_type, arg_name, a, device, adjoint))

        # late bind
        hooks = module_exec.get_kernel_hooks(kernel)

        pack_args(fwd_args, params, adjoint=False)
        pack_args(adj_args, params, adjoint=True)

        # Deterministic mode: redirect to the launcher that supplies the hidden
        # deterministic buffers. Backward kernels use the same path so generated
        # tape adjoints can reduce gradient atomics in a fixed order.
        det_meta = hooks.det_launch_meta
        counter_replay_targets = getattr(det_meta, "counter_replay_targets", ())
        if adjoint and det_meta is not None and det_meta.needs_deterministic and counter_replay_targets:
            from warp._src.deterministic import unsupported_consumed_counter_backward_error  # noqa: PLC0415

            raise unsupported_consumed_counter_backward_error(kernel.key)
        if det_meta is not None and det_meta.needs_deterministic and device.is_cuda:
            from warp._src.deterministic import create_deterministic_launch, launch_deterministic  # noqa: PLC0415

            launch_hook = hooks.backward if adjoint else hooks.forward
            launch_kind = "backward" if adjoint else "forward"
            if launch_hook is None:
                raise RuntimeError(
                    f"Failed to find {launch_kind} kernel '{kernel.key}' from module '{kernel.module.name}' for device '{device}'"
                )
            if stream is None:
                stream = device.stream
            if record_cmd:
                return create_deterministic_launch(
                    kernel=kernel,
                    device=device,
                    det_meta=det_meta,
                    fwd_args=fwd_args,
                    adj_args=adj_args,
                    hooks=hooks,
                    params=params,
                    bounds=bounds,
                    max_blocks=max_blocks,
                    block_dim=block_dim,
                    adjoint=adjoint,
                )
            launch_deterministic(
                kernel,
                hooks,
                params,
                bounds,
                device,
                stream,
                max_blocks,
                block_dim,
                det_meta,
                fwd_args,
                adj_args=adj_args,
                adjoint=adjoint,
                module_exec=module_exec,
            )

        # run kernel
        elif device.is_cpu:
            if adjoint:
                if hooks.backward is None:
                    raise RuntimeError(
                        f"Failed to find backward kernel '{kernel.key}' from module '{kernel.module.name}' for device '{device}'"
                    )

            else:
                if hooks.forward is None:
                    raise RuntimeError(
                        f"Failed to find forward kernel '{kernel.key}' from module '{kernel.module.name}' for device '{device}'"
                    )

            if record_cmd:
                launch = Launch(
                    kernel=kernel,
                    hooks=hooks,
                    params=params,
                    params_addr=None,
                    bounds=bounds,
                    device=device,
                    block_dim=block_dim,
                    adjoint=adjoint,
                    fwd_args=fwd_args,
                    adj_args=adj_args,
                )
                return launch

            # Record into the APIC byte stream only when a CPU APIC capture
            # targets this device. runtime._apic_capture is global, so guard on
            # the capture's device (mirrors the CUDA launch paths below); a CPU
            # launch during an unrelated CUDA capture must execute normally.
            apic_capture = _get_apic_capture_for_device(device)
            if apic_capture is not None:
                # Retain the module_exec on the graph so its LLVM shared object
                # (and therefore the kernel function pointers stored in
                # APICCPUKernel) stays alive until the graph is destroyed.
                if runtime._apic_graph is not None:
                    runtime._apic_graph._retain_module_exec(module_exec)
                # Route through C++, which records the launch on the capturing thread
                apic_info = apic_capture.build_launch_info(
                    kernel,
                    module_exec,
                    hooks,
                    params,
                    fwd_args,
                    adjoint,
                    adj_args=adj_args if adjoint else None,
                )
                _launch_cpu_kernel_apic(kernel, hooks, params, adjoint, bounds, apic_info)
            elif block_dim > 1:
                invoke_cpu_blocks(kernel, hooks, params, adjoint)
            else:
                invoke(kernel, hooks, params, adjoint)

        else:
            kernel_args = [ctypes.c_void_p(ctypes.addressof(x)) for x in params]
            kernel_params = (ctypes.c_void_p * len(kernel_args))(*kernel_args)

            # cluster_dim is resolved and cached on the hooks at load time; the
            # only per-launch cluster work is the alignment guards, which
            # short-circuit for the common unclustered case. Kept on the CUDA
            # path so CPU launches pay nothing for a CUDA-only feature.
            cluster_dim = hooks.cluster_dim
            _validate_cluster_launch(cluster_dim, bounds.size, block_dim, max_blocks)

            if stream is None:
                stream = device.stream

            # If the stream is capturing, we retain the CUDA module so that it doesn't get unloaded
            # before the captured graph is released.
            if len(runtime.captures) > 0 and runtime.core.wp_cuda_stream_is_capturing(stream.cuda_stream):
                capture_id = runtime.core.wp_cuda_stream_get_capture_id(stream.cuda_stream)
                graph = runtime.captures.get(capture_id)
                if graph is not None:
                    graph._retain_module_exec(module_exec)

            if adjoint:
                if hooks.backward is None:
                    raise RuntimeError(
                        f"Failed to find backward kernel '{kernel.key}' from module '{kernel.module.name}' for device '{device}'"
                    )

                if record_cmd:
                    launch = Launch(
                        kernel=kernel,
                        hooks=hooks,
                        params=params,
                        params_addr=kernel_params,
                        bounds=bounds,
                        device=device,
                        max_blocks=max_blocks,
                        block_dim=block_dim,
                        adjoint=adjoint,
                        fwd_args=fwd_args,
                        adj_args=adj_args,
                    )
                    return launch
                else:
                    # Build APIC info if a CUDA APIC capture is active so the
                    # adjoint launch is recorded into the byte stream. The CUDA
                    # rebuild replays is_forward=0 launches with their adjoint
                    # parameter block (record-and-execute: the live launch still
                    # issues onto the captured stream).
                    apic_info_ptr = None
                    apic_capture = _get_apic_capture_for_device(device, stream)
                    if apic_capture is not None:
                        apic_info = apic_capture.build_launch_info(
                            kernel,
                            module_exec,
                            hooks,
                            params,
                            fwd_args,
                            True,
                            adj_args=adj_args,
                        )
                        apic_info_ptr = ctypes.byref(apic_info)
                    if runtime.core.wp_cuda_launch_kernel(
                        device.context,
                        hooks.backward,
                        bounds.size,
                        max_blocks,
                        block_dim,
                        int(kernel.grid_stride),
                        cluster_dim,
                        hooks.backward_smem_bytes,
                        kernel_params,
                        stream.cuda_stream,
                        apic_info_ptr,
                    ):
                        _raise_cuda_launch_error(kernel, device, hooks, True)

            else:
                if hooks.forward is None:
                    raise RuntimeError(
                        f"Failed to find forward kernel '{kernel.key}' from module '{kernel.module.name}' for device '{device}'"
                    )

                if record_cmd:
                    launch = Launch(
                        kernel=kernel,
                        hooks=hooks,
                        params=params,
                        params_addr=kernel_params,
                        bounds=bounds,
                        device=device,
                        max_blocks=max_blocks,
                        block_dim=block_dim,
                        fwd_args=fwd_args,
                    )
                    return launch
                else:
                    # Build APIC info if CUDA APIC capture is active
                    apic_info_ptr = None
                    apic_capture = _get_apic_capture_for_device(device, stream)
                    if apic_capture is not None:
                        apic_info = apic_capture.build_launch_info(
                            kernel,
                            module_exec,
                            hooks,
                            params,
                            fwd_args,
                            False,
                        )
                        apic_info_ptr = ctypes.byref(apic_info)
                    if runtime.core.wp_cuda_launch_kernel(
                        device.context,
                        hooks.forward,
                        bounds.size,
                        max_blocks,
                        block_dim,
                        int(kernel.grid_stride),
                        cluster_dim,
                        hooks.forward_smem_bytes,
                        kernel_params,
                        stream.cuda_stream,
                        apic_info_ptr,
                    ):
                        _raise_cuda_launch_error(kernel, device, hooks, False)

            try:
                runtime.verify_cuda_device(device)
            except Exception as e:
                log_error(f"Error launching kernel: {kernel.key} on device {device}: {e}")
                raise

    # record on tape if one is active; creating a command records nothing, also when its size is zero
    if runtime.tape and record_tape and not record_cmd:
        # record file, lineno, func as metadata
        callsite = get_warp_function_callsite()
        if callsite is None:
            frame = inspect.currentframe().f_back
            try:
                # Disabled overrides leave forwarding wrappers on the stack.
                while frame.f_globals.get("__name__") == "warp._src.function_dispatch":
                    frame = frame.f_back
                callsite = frame.f_code.co_filename, frame.f_lineno, frame.f_code.co_name
            finally:
                del frame
        caller = {"file": callsite[0], "lineno": callsite[1], "func": callsite[2]}
        runtime.tape.record_launch(
            kernel, dim, max_blocks, inputs, outputs, device, block_dim, metadata={"caller": caller}
        )

        # detect illegal inter-kernel read/write access patterns if verification flag is set
        if warp.config.verify_autograd_array_access:
            runtime.tape._check_kernel_array_access(kernel, fwd_args)


@warp_function(sequence_parameters=("inputs", "outputs", "adj_inputs", "adj_outputs"), signature=launch)
def launch_tiled(*args, **kwargs):
    """A helper method for launching a grid with an extra trailing dimension equal to the block size.

    For example, to launch a 2D grid, where each element has 64 threads assigned you would use the following:

    .. code-block:: python

        wp.launch_tiled(kernel, [M, N], inputs=[...], block_dim=64)

    Which is equivalent to the following:

    .. code-block:: python

        wp.launch(kernel, [M, N, 64], inputs=[...], block_dim=64)

    Inside your kernel code you can retrieve the first two indices of the thread as usual, ignoring the implicit third dimension if desired:

    .. code-block:: python

        @wp.kernel
        def compute()

            i, j = wp.tid()

            ...

    The required ``block_dim`` argument is appended to the launch dimensions.
    On CPU, values from 2 through 1024 are effective only when
    :attr:`warp.config.enable_cpu_blocks` is ``True``; otherwise they resolve
    to 1. ``None`` and non-positive values select 256 on CUDA, and 256 on CPU
    when the setting is enabled or 1 when it is disabled.
    """

    # promote dim to a list in case it was passed as a scalar or tuple
    if "dim" not in kwargs:
        raise RuntimeError("Launch dimensions 'dim' argument should be passed via. keyword args for wp.launch_tiled()")

    if "block_dim" not in kwargs:
        raise RuntimeError(
            "Launch block dimension 'block_dim' argument should be passed via. keyword args for wp.launch_tiled()"
        )

    stream = kwargs.get("stream", args[7] if len(args) > 7 else None)
    if stream is not None:
        device = stream.device
    else:
        device = runtime.get_device(kwargs.get("device", args[6] if len(args) > 6 else None))

    # Resolve before adding the trailing lane dimension so non-positive requests
    # append the effective block size rather than making the launch empty.
    kwargs["block_dim"] = _resolve_launch_block_dim(device, kwargs["block_dim"])

    dim = _canonicalize_dim(kwargs["dim"])

    if len(dim) > 3:
        raise RuntimeError("wp.launch_tiled() requires a grid with fewer than 4 dimensions")

    # add trailing dimension
    kwargs["dim"] = [*dim, kwargs["block_dim"]]

    # forward to original launch method
    try:
        return launch(*args, **kwargs)
    except Exception as error:
        _clear_error_frames(error)
        # this frame is still running, so drop its own references
        del args, kwargs
        raise


def _resolve_cuda_kernel_forward_entry_point(kernel, device, block_dim, api_name):
    """Resolve the forward CUDA kernel entry point used by inspection queries.

    Public CUDA kernel-inspection APIs use this helper to validate their shared
    arguments and load the requested block-dimension module variant. It
    returns the ``ModuleExec`` with the raw ``CUfunction`` handle so the
    caller can keep the owning module loaded until the CUDA property query
    completes.
    """
    init()

    if not isinstance(kernel, Kernel):
        raise TypeError(f"{api_name}() expected a wp.Kernel, got {type(kernel)}")

    if kernel.is_generic:
        raise RuntimeError(
            f"{api_name}() requires a concrete overload of generic kernel '{kernel.key}'; "
            "create one with wp.overload() and pass the returned kernel"
        )

    device = runtime.get_device(device)
    if not device.is_cuda:
        raise RuntimeError(f"{api_name}() requires a CUDA device, got '{device}'")

    if block_dim is None:
        resolved_block_dim = kernel.module.options["block_dim"]
    else:
        if isinstance(block_dim, bool):
            raise ValueError(f"block_dim must be a positive integer, got {block_dim!r}")
        try:
            resolved_block_dim = operator.index(block_dim)
        except TypeError:
            raise ValueError(f"block_dim must be a positive integer, got {block_dim!r}") from None
        if resolved_block_dim <= 0:
            raise ValueError(f"block_dim must be a positive integer, got {block_dim!r}")

    try:
        module_exec = kernel.module.load(device, resolved_block_dim)
    except Exception as error:
        raise RuntimeError(
            f"Failed to load CUDA kernel '{kernel.key}' on device '{device}' with block_dim={resolved_block_dim}"
        ) from error

    if module_exec is None:
        raise RuntimeError(
            f"Failed to load CUDA kernel '{kernel.key}' on device '{device}' with block_dim={resolved_block_dim}"
        )

    forward_handle = module_exec._get_forward_cuda_kernel(kernel)
    if forward_handle is None:
        raise RuntimeError(
            f"Failed to load forward CUDA kernel '{kernel.key}' on device '{device}' "
            f"with block_dim={resolved_block_dim}"
        )

    return device, module_exec, forward_handle, resolved_block_dim


# Keep the count and order synchronized with wp_cuda_get_kernel_properties() in warp/native/warp.cu.
_CUDA_KERNEL_PROPERTY_KEYS = ("register_count", "local_memory_size")


def get_cuda_kernel_properties(
    kernel,
    device: DeviceLike = None,
    block_dim: int | None = None,
) -> dict[str, int]:
    """Return properties of a compiled CUDA kernel.

    Args:
        kernel: A concrete ``@wp.kernel``-decorated kernel or explicitly
            constructed :class:`warp.Kernel`. For a generic kernel, pass an
            overload returned by :func:`warp.overload`.
        device: The target CUDA device. If ``None``, use the default device,
            which must be CUDA.
        block_dim: Threads per block for the compiled variant. If ``None``,
            use the kernel module default.

    Returns:
        The complete dictionary of exposed CUDA kernel properties. It contains
        ``"register_count"`` in registers per thread and ``"local_memory_size"``
        in bytes per thread. Values may vary with the device, CUDA toolchain,
        Warp version, compilation options, and ``block_dim``. Future Warp releases
        may add keys.

    Raises:
        TypeError: If ``kernel`` is not a Warp kernel.
        ValueError: If ``device`` is not a valid device identifier or
            ``block_dim`` is not a positive integer.
        RuntimeError: If ``kernel`` is generic, ``device`` is not a CUDA
            device, or loading or the native query fails.
    """
    try:
        device, _module_exec, forward_handle, resolved_block_dim = _resolve_cuda_kernel_forward_entry_point(
            kernel, device, block_dim, "get_cuda_kernel_properties"
        )
    except Exception as error:
        _clear_error_frames(error)
        # this frame is still running, so drop its own reference
        del kernel
        raise

    property_count = len(_CUDA_KERNEL_PROPERTY_KEYS)
    property_values = (ctypes.c_int * property_count)()

    if not runtime.core.wp_cuda_get_kernel_properties(device.context, forward_handle, property_values, property_count):
        err = runtime.get_error_string()
        raise RuntimeError(
            f"Failed to query CUDA kernel properties for kernel '{kernel.key}' "
            f"on device '{device}' with block_dim={resolved_block_dim}: {err}"
        )

    return dict(zip(_CUDA_KERNEL_PROPERTY_KEYS, property_values, strict=True))


def get_suggested_block_size(kernel, device: DeviceLike = None) -> tuple[int, int]:
    """Suggest a CUDA block size that maximizes occupancy for a kernel.

    Queries the CUDA driver's occupancy API
    (``cuOccupancyMaxPotentialBlockSize``) to find the block size that
    maximizes per-SM occupancy and the minimum number of blocks needed to
    fully utilize all SMs on the device. The kernel's shared memory
    requirements are accounted for automatically.

    Because this optimizes per-SM occupancy, the suggested ``block_size``
    tends to be large. For small launch dimensions, a smaller block size
    may perform better because it distributes more blocks across SMs.
    Compare your grid size (``ceil(N / block_size)``) against
    ``min_grid_size`` to check whether the launch is large enough to
    benefit from the suggestion.

    For background on CUDA occupancy, see
    https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html

    Example:
        Querying and using the launch configuration for a SAXPY kernel::

            @wp.kernel
            def saxpy(alpha: float, x: wp.array[float], y: wp.array[float]):
                i = wp.tid()
                y[i] = alpha * x[i] + y[i]


            n = 1000000
            x = wp.ones(n, dtype=float)
            y = wp.zeros(n, dtype=float)

            block_size, min_grid_size = wp.get_suggested_block_size(saxpy)
            wp.launch(saxpy, dim=n, inputs=[2.0, x, y], block_dim=block_size)

    Args:
        kernel: A concrete :class:`warp.Kernel` object, created with
            ``@wp.kernel`` or the :class:`warp.Kernel` constructor. For a
            generic kernel, pass an overload returned by :func:`warp.overload`.
        device: The target device. If ``device`` is ``None``, Warp uses the default device.
            For CPU devices, ``get_suggested_block_size()`` returns ``(1, 1)``.

    Returns:
        A tuple ``(block_size, min_grid_size)`` where ``block_size`` is the
        number of threads per block that maximizes occupancy and
        ``min_grid_size`` is the minimum number of blocks needed to fully
        utilize all SMs on the device.

    Raises:
        TypeError: If ``kernel`` is not a Warp kernel.
        ValueError: If ``device`` is not a valid device identifier.
        RuntimeError: If ``kernel`` is a generic kernel parent on a CUDA
            device or the CUDA occupancy query fails.
    """
    init()

    if not isinstance(kernel, Kernel):
        raise TypeError(f"get_suggested_block_size() expected a wp.Kernel, got {type(kernel)}")

    device = runtime.get_device(device)

    if not device.is_cuda:
        return (1, 1)

    if kernel.is_generic:
        raise RuntimeError(
            f"get_suggested_block_size() requires a concrete overload of generic kernel '{kernel.key}'; "
            "create one with wp.overload() and pass the returned kernel"
        )

    options = kernel.module.options | kernel.options
    try:
        if options.get("entry_point_abi", "warp") == "external_constant_params":
            # External constant-params kernels reject shared-memory tiles during
            # code generation, so occupancy only needs the raw entry point.
            device, _module_exec, forward, _resolved_block_dim = _resolve_cuda_kernel_forward_entry_point(
                kernel, device, None, "get_suggested_block_size"
            )
            forward_smem_bytes = 0
            forward_smem_shortfall = None
        else:
            module_exec = kernel.module.load(device)

            if module_exec is None:
                raise RuntimeError(f"Failed to load module for kernel '{kernel.key}' on device '{device}'")

            hooks = module_exec.get_kernel_hooks(kernel)
            if hooks is None or hooks.forward is None:
                raise RuntimeError(f"Failed to load kernel '{kernel.key}' on device '{device}'")

            forward = hooks.forward
            forward_smem_bytes = hooks.forward_smem_bytes
            forward_smem_shortfall = hooks.forward_smem_shortfall
    except Exception as error:
        _clear_error_frames(error)
        # this frame is still running, so drop its own reference
        del kernel
        raise

    block_size = ctypes.c_int(0)
    min_grid_size = ctypes.c_int(0)
    success = runtime.core.wp_cuda_get_suggested_block_size(
        device.context,
        forward,
        forward_smem_bytes,
        ctypes.byref(block_size),
        ctypes.byref(min_grid_size),
    )
    if not success:
        if forward_smem_shortfall is not None:
            raise RuntimeError(
                f"CUDA occupancy query failed for kernel '{kernel.key}' on device '{device}': the forward "
                f"kernel requests {forward_smem_bytes} bytes of dynamic shared memory, "
                f"{forward_smem_shortfall}. {_SMEM_MITIGATION_MSG}"
            )

        err = runtime.get_error_string()
        raise RuntimeError(f"CUDA occupancy query failed for kernel '{kernel.key}' on device '{device}': {err}")

    return (block_size.value, min_grid_size.value)


def _retry_deterministic_scratch_frees(synchronized_device: Device | None = None):
    """Release deterministic scratch whose frees were deferred until the work using it completes.

    Args:
        synchronized_device: A device whose outstanding work has just been synchronized.
    """
    from warp._src import deterministic  # noqa: PLC0415

    if deterministic._det_pending_frees:
        deterministic._retry_pending_frees(synchronized_device)


def synchronize():
    """Manually synchronize the calling CPU thread with any outstanding CUDA work on all devices

    This method allows the host application code to ensure that any kernel launches
    or memory copies have completed.

    Raises:
        RuntimeError: If graph capture is active on a device, or if CUDA reports an
            error from outstanding work. Warp synchronizes the remaining devices
            before raising the first error.
    """

    if is_cuda_driver_initialized():
        # save the original context to avoid side effects
        saved_context = runtime.core.wp_cuda_context_get_current()

        error = None
        try:
            # TODO: only synchronize devices that have outstanding work
            for device in runtime.cuda_devices:
                # avoid creating primary context if the device has not been used yet
                if device.has_context:
                    if device.is_capturing:
                        raise RuntimeError(f"Cannot synchronize device {device} while graph capture is active")

                    if runtime.core.wp_cuda_context_synchronize(device.context):
                        _retry_deterministic_scratch_frees(device)
                    elif error is None:
                        # read the error string before synchronizing the next device replaces it
                        error = f"Failed to synchronize device {device}: {runtime.get_error_string()}"
        finally:
            # restore the original context to avoid side effects
            runtime.core.wp_cuda_context_set_current(saved_context)

        if error is not None:
            raise RuntimeError(error)


def synchronize_device(device: DeviceLike = None):
    """Synchronize the calling CPU thread with any outstanding CUDA work on the specified device

    This function allows the host application code to ensure that all kernel launches
    and memory copies have completed on the device.

    Args:
        device: Device to synchronize.

    Raises:
        RuntimeError: If graph capture is active on the device, or if CUDA reports an
            error from outstanding work.
    """

    device = runtime.get_device(device)
    if device.is_cuda:
        if device.is_capturing:
            raise RuntimeError(f"Cannot synchronize device {device} while graph capture is active")

        if not runtime.core.wp_cuda_context_synchronize(device.context):
            raise RuntimeError(f"Failed to synchronize device {device}: {runtime.get_error_string()}")

        _retry_deterministic_scratch_frees(device)


def synchronize_stream(stream_or_device: Stream | DeviceLike = None):
    """Synchronize the calling CPU thread with any outstanding CUDA work on the specified stream.

    This function allows the host application code to ensure that all kernel launches
    and memory copies have completed on the stream.

    Args:
        stream_or_device: `wp.Stream` or a device.  If the argument is a device, synchronize the device's current stream.

    Raises:
        RuntimeError: If graph capture is active on the stream's device, or if CUDA
            reports an error from outstanding work.
    """

    if isinstance(stream_or_device, Stream):
        stream = stream_or_device
    else:
        device = runtime.get_device(stream_or_device)
        stream = device.stream if device.is_cuda else None

    if stream is not None:
        if stream.device.is_capturing:
            raise RuntimeError("Cannot synchronize stream while graph capture is active")
        if not runtime.core.wp_cuda_stream_synchronize(stream.cuda_stream):
            raise RuntimeError(f"Failed to synchronize stream on device {stream.device}: {runtime.get_error_string()}")

        _retry_deterministic_scratch_frees()


def cuda_profiler_start(device: DeviceLike = None):
    """Begin CUDA profiler data collection.

    This is equivalent to the driver API ``cuProfilerStart`` and operates on the CUDA
    context of ``device`` (the current device by default) rather than process-wide.
    Configure Nsight Systems with ``--capture-range=cudaProfilerApi`` or Nsight
    Compute with ``--profile-from-start off`` to restrict data collection to the
    selected region. The attached profiler and its configuration determine which
    activity is collected, including CUDA API calls, allocations, transfers, kernels,
    and synchronization.

    Example:
        .. code-block:: python

            wp.cuda_profiler_start()
            run_workload()
            wp.cuda_profiler_stop()

    Has no effect on CPU-only builds or when ``device`` is not a CUDA device. Profiler
    control is not reference-counted, so nested or overlapping start/stop calls on the
    same context are not tracked—each call maps directly to the underlying CUDA call.

    Args:
        device: Device whose CUDA context profiling is started for.
    """

    init()

    device = runtime.get_device(device)
    if not device.is_cuda:
        return
    if not runtime.core.wp_cuda_profiler_start(device.context):
        raise RuntimeError(f"cuda_profiler_start failed: {runtime.get_error_string()}")


def cuda_profiler_stop(device: DeviceLike = None):
    """End CUDA profiler data collection.

    This is equivalent to the driver API ``cuProfilerStop`` and operates on the CUDA
    context of ``device`` (the current device by default). See :func:`cuda_profiler_start`.

    Args:
        device: Device whose CUDA context profiling is stopped for.
    """

    init()

    device = runtime.get_device(device)
    if not device.is_cuda:
        return
    if not runtime.core.wp_cuda_profiler_stop(device.context):
        raise RuntimeError(f"cuda_profiler_stop failed: {runtime.get_error_string()}")


def synchronize_event(event: Event):
    """Synchronize the calling CPU thread with an event recorded on a CUDA stream.

    This function allows the host application code to ensure that a specific synchronization point was reached.

    Args:
        event: Event to wait for.

    Raises:
        RuntimeError: If graph capture is active on the event's device, or if CUDA
            reports an error from outstanding work.
    """

    if event.device.is_capturing:
        raise RuntimeError("Cannot synchronize event while graph capture is active")

    if not runtime.core.wp_cuda_event_synchronize(event.cuda_event):
        raise RuntimeError(f"Failed to synchronize event on device {event.device}: {runtime.get_error_string()}")


def force_load(
    device: Device | str | list[Device] | list[str] | None = None,
    modules: list[Module] | None = None,
    block_dim: int | None = None,
    max_workers: int | None = None,
):
    """Force user-defined kernels to be compiled and loaded (low-level API).

    This is a lower-level function that accepts an explicit list of Warp :class:`Module`
    objects. For most use cases, prefer :func:`load_module`, which provides a more
    convenient interface for loading modules by name or Python module reference.

    Use this function when you:

    - Need to load multiple specific modules at once
    - Already have :class:`Module` objects to work with
    - Want to load all modules containing Warp code (by passing ``modules=None``)

    Args:
        device: The device or list of devices to load the modules on. If ``None``,
            load on all devices.
        modules: List of Warp :class:`Module` objects to load. If ``None``,
            load all imported modules that contain Warp code.
        block_dim: The requested number of threads per block. CPU values follow
            :attr:`warp.config.enable_cpu_blocks` and the CPU launch limit. If
            omitted, reuse variants already loaded on each device; otherwise,
            use the CPU launch default or the CUDA module default.
        max_workers: The maximum number of parallel threads to use for loading modules. ``0`` means serial loading.
            If ``None``, ```warp.config.load_module_max_workers`` determines the default.
    """
    context_saved = is_cuda_driver_initialized()
    if context_saved:
        # save original context to avoid side effects
        saved_context = runtime.core.wp_cuda_context_get_current()

    if device is None:
        devices = get_devices()
    elif isinstance(device, list):
        devices = [get_device(device_item) for device_item in device]
    else:
        devices = [get_device(device)]

    if modules is None:
        modules = list(_registered_modules().values())

    if max_workers is None:
        if warp.config.load_module_max_workers is None:
            # determine a reasonable default
            max_workers = min(os.cpu_count(), 4)
        else:
            max_workers = warp.config.load_module_max_workers

    # Copy each module's loaded variant keys before the loads below mutate
    # m.execs (the parallel path writes it concurrently).
    loaded_variants = {m: tuple(m.execs) for m in modules}

    def _load_block_dims(m: Module, d: Device) -> list[int | None]:
        # With no explicit block_dim, preload the variants already loaded on
        # this device rather than the module-level default, so we don't
        # compile a default-block_dim variant the caller never requested.
        # Filtering by context keeps this device-scoped (a CPU block_dim never
        # leaks into a CUDA preload).
        if block_dim is not None:
            return [_resolve_launch_block_dim(d, block_dim)]
        loaded = [dim for (ctx, dim) in loaded_variants[m] if ctx == d.context]
        if loaded:
            return loaded

        # A fresh CPU preload must match an ordinary launch's default under
        # enable_cpu_blocks. CUDA retains the module-level default;
        # compile-only clients use it to select a non-default specialization.
        default = None if d.is_cpu else m.options["block_dim"]
        return [_resolve_launch_block_dim(d, default)]

    # Always restore the caller's CUDA context, even if module loading fails.
    try:
        if max_workers <= 1 or (len(devices) * len(modules)) == 1:
            # serial loading; avoid the overhead of using a thread pool
            for d in devices:
                for m in modules:
                    for dim in _load_block_dims(m, d):
                        m.load(d, block_dim=dim)
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = []
                for d in devices:
                    for m in modules:
                        for dim in _load_block_dims(m, d):
                            futures.append(executor.submit(m.load, d, block_dim=dim))

                for future in futures:
                    future.result()
    except Exception as error:
        _clear_error_frames(error)
        raise
    finally:
        if context_saved:
            # restore original context to avoid side effects
            runtime.core.wp_cuda_context_set_current(saved_context)


def _get_caller_module_name(stack_level: int = 1) -> str:
    """Return the fully qualified module name of the caller.

    Uses a multi-step fallback chain so that callers running under
    ``runpy.run_module()`` (e.g. ``python -m pkg.example``) are handled
    correctly even when the module is not yet registered in
    ``sys.modules``.

    Args:
        stack_level: How many frames to walk up from **this** function.
            Callers that are themselves one level above the user code
            should pass ``2`` (one for this helper, one for the wrapper).

    Returns:
        The fully qualified name of the caller's module.

    Raises:
        RuntimeError: If the calling module cannot be determined.
    """
    frame = sys._getframe(stack_level)
    try:
        # 1. Use the frame's __name__, which is what Python assigns to
        #    f.__module__ for functions defined in this scope.  This ensures
        #    consistency with ``@wp.kernel`` (which reads ``f.__module__``).
        #    In particular, under ``runpy.run_module(..., run_name="__main__")``
        #    the frame's __name__ is "__main__" even though
        #    ``inspect.getmodule()`` would find the pre-imported module under
        #    its real qualified name.
        name = frame.f_globals.get("__name__")
        if name and name != "__main__":
            return name

        # 2. If __name__ is "__main__", this may be a regular script or a
        #    module executed via ``python -m``.  Accept it—the @wp.kernel
        #    decorator will also see "__main__" as f.__module__.
        if name == "__main__":
            return name

        # 3. runpy sets __spec__ on the executed namespace even before the
        #    module is registered in sys.modules.
        spec = frame.f_globals.get("__spec__")
        if spec is not None and spec.name:
            return spec.name

        # 4. Standard lookup — works when the module is in sys.modules.
        m = inspect.getmodule(frame)
        if m is not None:
            return m.__name__

        # 5. Match the caller's filename against sys.modules entries.
        filename = frame.f_code.co_filename
        if filename:
            filename = os.path.realpath(filename)
            for mod in list(sys.modules.values()):
                mod_file = getattr(mod, "__file__", None)
                if mod_file and os.path.realpath(mod_file) == filename:
                    return mod.__name__

        raise RuntimeError(
            f"Could not determine the calling module (frame file: {frame.f_code.co_filename!r}). "
            "This can happen when code is executed via runpy.run_module() before the module "
            "is registered in sys.modules. Pass the module explicitly using the 'module' "
            "parameter, e.g. wp.set_module_options({...}, module=<your_module>)."
        )
    finally:
        del frame


def load_module(
    module: Module | types.ModuleType | str | None = None,
    device: Device | str | list[Device] | list[str] | None = None,
    recursive: bool = False,
    block_dim: int | None = None,
    max_workers: int | None = None,
):
    """Force a user-defined module to be compiled and loaded.

    This is the recommended way to explicitly load modules that contain Warp code.
    It accepts Python module references (module object, module name string, or Warp
    :class:`Module`) and provides convenient options for loading submodules recursively.

    Modules containing Warp code are typically loaded automatically on first kernel launch,
    so this function is mainly useful for:

    - Preloading modules to avoid JIT compilation delays during runtime
    - Loading modules in controlled environments (e.g. testing, profiling)
    - Ensuring modules are compiled before specific operations (e.g. CUDA graph capture)
    - Loading a module hierarchy with the ``recursive`` option

    The Python module must be imported and contain at least one Warp kernel,
    function, or struct definition to be loadable.

    Args:
        module: The module to load. Can be a Python module object, module name string,
            or Warp :class:`Module`. If ``None``, loads the module that called this function.
        device: The device or list of devices to load the module on. If ``None``, load on all devices.
        recursive: Whether to load submodules. For example, if the given module is
            ``warp.optim``, this also loads every registered ``warp.optim.*``
            submodule containing ``@wp.kernel``, ``@wp.func``, or ``@wp.struct``
            definitions.
        block_dim: The requested number of threads per block. CPU values follow
            :attr:`warp.config.enable_cpu_blocks` and the CPU launch limit. If
            omitted, reuse variants already loaded on each device; otherwise,
            use the CPU launch default or the CUDA module default.
        max_workers: The maximum number of parallel threads to use for loading modules. ``0`` means serial loading.
            If ``None``, ```warp.config.load_module_max_workers`` determines the default.

    Raises:
        RuntimeError: If the specified module does not contain any Warp kernels, functions,
            or structs, or has not been imported yet.
        TypeError: If the module argument is not a valid module type.
    """
    if module is None:
        # if module not specified, use the module that called us
        module_name = _get_caller_module_name(stack_level=2)
    elif isinstance(module, Module):
        module_name = module.name
    elif isinstance(module, types.ModuleType):
        module_name = module.__name__
    elif isinstance(module, str):
        module_name = module
    else:
        raise TypeError(f"Argument must be a module, got {type(module)}")

    modules = []

    # add the given module, if found
    if isinstance(module, Module):
        # this ensures that we can load "unique" or procedural modules, which aren't added to `user_modules` by name
        modules.append(module)
    else:
        m = _lookup_registered_module(module_name)
        if m is not None:
            modules.append(m)

    # add submodules, if recursive
    if recursive:
        prefix = module_name + "."
        for name, mod in _registered_modules().items():
            if name.startswith(prefix):
                modules.append(mod)

    if not modules:
        raise RuntimeError(
            f"Module '{module_name}' does not contain any Warp kernels, functions, or structs, "
            "or has not been imported yet."
        )

    force_load(device=device, modules=modules, block_dim=block_dim, max_workers=max_workers)


def _resolve_module(module: Module | types.ModuleType | str) -> Module:
    """Resolve a module from a string, Module, or types.ModuleType.

    Args:
        module: The module to resolve.

    Returns:
        The resolved module.

    Raises:
        TypeError: If the module argument is not a Module, a types.ModuleType, or a string.
    """

    if isinstance(module, str):
        module_object = get_module(module)
    elif isinstance(module, Module):
        module_object = module
    elif isinstance(module, types.ModuleType):
        module_object = get_module(module.__name__)
    else:
        raise TypeError(f"Argument 'module' must be a Module or a string, got {type(module)}")

    return module_object


def _get_module_artifact_path(
    module: Module,
    device: Device | None,
    output_arch: int | None,
    module_dir: str | os.PathLike | None,
    use_ptx: bool | None,
) -> Path:
    active_block_dim = module.options["block_dim"]

    if output_arch is None:
        output_arch = module._get_compile_arch(device)

    if output_arch is None:
        output_name = module._get_compile_output_name(device, None, use_ptx=use_ptx, block_dim=active_block_dim)
    else:
        arch_suffix = _validate_cuda_arch_suffix(
            output_arch,
            device_arch=device.arch if device is not None else output_arch,
            toolkit_version=runtime.toolkit_version,
            device_name=device.alias if device is not None else None,
        )
        output_name = module._get_compile_output_name(
            device,
            output_arch,
            arch_suffix=arch_suffix,
            use_ptx=use_ptx,
            block_dim=active_block_dim,
        )

    if module_dir is None:
        output_dir = Path(warp.config.kernel_cache_dir) / module.get_module_identifier(block_dim=active_block_dim)
    else:
        output_dir = Path(module_dir)

    return output_dir / output_name


def compile_aot_module(
    module: Module | types.ModuleType | str,
    device: Device | str | list[Device] | list[str] | None = None,
    arch: int | Iterable[int] | None = None,
    module_dir: str | os.PathLike | None = None,
    use_ptx: bool | None = None,
    strip_hash: bool | None = None,
) -> list[Path]:
    """Compile a module (ahead of time) for a given device.

    Args:
        module: The module to compile.
        device: The device or devices to compile the module for. If ``None``,
          and ``arch`` is not specified, compile the module for the current device.
        arch: The architecture or architectures to compile the module for. If ``None``,
          the architecture to compile for will be inferred from the current device.
        module_dir: The directory to save the source, meta, and compiled files to.
          If not specified, the module will be compiled to the default cache directory.
        use_ptx: Whether to compile the module to PTX. This setting is only used
          when compiling modules for the GPU. If ``None``, Warp will decide an
          appropriate setting based on the runtime environment.
        strip_hash: Whether to strip the hash from the module and kernel names.
          Setting this value to ``True`` or ``False`` will update the module's
          ``"strip_hash"`` option. If left at ``None``, the current value will
          be used.

          Warning: Do not enable ``strip_hash`` for modules that contain generic
          kernels. Generic kernels compile to multiple overloads, and the
          per-overload hash is required to distinguish them. Stripping the hash
          in this case will cause the module to fail to compile.

    Raises:
        TypeError: If the module argument is not a Module, a types.ModuleType, or a string.

    Returns:
        The paths to the compiled artifacts, in target order. The exact artifact paths and their
        ordering are experimental and may change without deprecation in future releases.
    """

    if is_cuda_driver_initialized():
        # save original context to avoid side effects
        saved_context = runtime.core.wp_cuda_context_get_current()

    module_object = _resolve_module(module)

    if strip_hash is not None:
        module_object._set_strip_hash(strip_hash)

    # Validate generic kernels for AOT compilation
    strip_hash_enabled = module_object.options.get("strip_hash", False)

    # Find problematic generic kernels
    no_overloads = []
    multiple_overloads_with_strip_hash = []
    compilable_kernel_count = 0

    for key, kernel in module_object.kernels.items():
        if not kernel.is_generic:
            # Non-generic kernels are always compilable
            compilable_kernel_count += 1
            continue

        num_overloads = len(kernel.overloads)
        if num_overloads == 0:
            no_overloads.append(key)
        else:
            # Generic kernel with at least one overload is compilable
            compilable_kernel_count += 1
            if num_overloads > 1 and strip_hash_enabled:
                multiple_overloads_with_strip_hash.append(key)

    # Check if there are no compilable kernels
    if compilable_kernel_count == 0:
        raise RuntimeError(
            "Cannot compile module: No compilable kernels found in the module. "
            "The module must contain at least one non-generic kernel or a generic kernel with overloads."
        )

    # Warn if there are generic kernels without overloads
    if no_overloads:
        log_warning(
            f"Generic kernels without overloads will be skipped during AOT compilation. "
            f"Add overloads using wp.overload() or the @wp.overload decorator to compile them. "
            f"Kernels without overloads: {', '.join(no_overloads)}",
            category=UserWarning,
            stacklevel=2,
        )

    if multiple_overloads_with_strip_hash:
        raise RuntimeError(
            f"Cannot use strip_hash=True with generic kernels that have multiple overloads. "
            f"Generic kernel overloads require unique hash suffixes to avoid name collisions. "
            f"Use strip_hash=False or ensure each generic kernel has only one overload. "
            f"Kernels: {', '.join(multiple_overloads_with_strip_hash)}"
        )

    # Warn when producing non-portable CPU AOT modules
    resolved_cpu_flags = _resolve_cpu_compiler_flags(
        module_object.options["cpu_compiler_flags"], warp.config.cpu_compiler_flags
    )
    aot_targets_cpu = False
    if device is None and not arch:
        # Default device — check if it's CPU
        aot_targets_cpu = get_device().is_cpu
    elif isinstance(device, list):
        aot_targets_cpu = any(get_device(d).is_cpu for d in device)
    elif device is not None:
        aot_targets_cpu = get_device(device).is_cpu

    if aot_targets_cpu and _uses_march_native(resolved_cpu_flags):
        log_warning(
            "compile_aot_module: CPU module is being compiled with -march=native. "
            "The result requires this CPU's instruction set extensions "
            "and may not run on CPUs with fewer features. "
            "Set cpu_compiler_flags='' for a portable build.",
            category=UserWarning,
            stacklevel=2,
            once=True,
        )

    if device is None and arch:
        # User provided no device, but an arch, so we will not compile for the default device
        devices = []
    elif isinstance(device, list):
        devices = [get_device(device_item) for device_item in device]
    else:
        devices = [get_device(device)]

    artifact_paths = []

    for d in devices:
        module_object._compile(d, module_dir, use_ptx=use_ptx)
        artifact_paths.append(_get_module_artifact_path(module_object, d, None, module_dir, use_ptx))

    if arch:
        if isinstance(arch, str) or not hasattr(arch, "__iter__"):
            arch = [arch]

        for arch_value in arch:
            module_object._compile(None, module_dir, output_arch=arch_value, use_ptx=use_ptx)
            artifact_paths.append(_get_module_artifact_path(module_object, None, arch_value, module_dir, use_ptx))

    if is_cuda_available():
        # restore original context to avoid side effects
        runtime.core.wp_cuda_context_set_current(saved_context)

    return artifact_paths


def load_aot_module(
    module: Module | types.ModuleType | str,
    device: Device | str | list[Device] | list[str] | None = None,
    arch: int | None = None,
    module_dir: str | os.PathLike | None = None,
    use_ptx: bool | None = None,
    strip_hash: bool | None = None,
) -> None:
    """Load a previously compiled module (ahead of time).

    Args:
        module: The module to load.
        device: The device or devices to load the module on. If ``None``,
          load the module for the current device.
        arch: The architecture to load the module for on all devices.
          If ``None``, the architecture to load for will be inferred from the
          current device.
        module_dir: The directory to load the module from.
          If not specified, the module will be loaded from the default cache directory.
        use_ptx: Whether to load the module from PTX. This setting is only used
          when loading modules for the GPU. If ``None`` on a CUDA device, Warp will
          try both PTX and CUBIN (PTX first) and load the first that exists.
          If neither exists, a ``FileNotFoundError`` is raised listing all
          attempted paths.
        strip_hash: Whether to strip the hash from the module and kernel names.
          Setting this value to ``True`` or ``False`` will update the module's
          ``"strip_hash"`` option. If left at ``None``, the current value will
          be used.

          Warning: Do not enable ``strip_hash`` for modules that contain generic
          kernels. Generic kernels compile to multiple overloads, and the
          per-overload hash is required to distinguish them. Stripping the hash
          in this case will cause the module to fail to compile.

    Raises:
        FileNotFoundError: If no matching binary is found. When ``use_ptx`` is
          ``None`` on a CUDA device, both PTX and CUBIN candidates are tried
          before raising.
        TypeError: If the module argument is not a Module, a types.ModuleType, or a string.
    """

    if is_cuda_driver_initialized():
        # save original context to avoid side effects
        saved_context = runtime.core.wp_cuda_context_get_current()

    if device is None:
        devices = [runtime.get_device()]
    elif isinstance(device, list):
        devices = [get_device(device_item) for device_item in device]
    else:
        devices = [get_device(device)]

    module_object = _resolve_module(module)

    if strip_hash is not None:
        module_object._set_strip_hash(strip_hash)

    if module_dir is None:
        module_dir = os.path.join(warp.config.kernel_cache_dir, module_object.get_module_identifier())
    else:
        module_dir = os.fspath(module_dir)

    for d in devices:
        # Identify the files in the cache to load
        if arch is None:
            output_arch = module_object._get_compile_arch(d)
        else:
            output_arch = arch

        meta_path = os.path.join(module_dir, module_object._get_meta_name())

        # Determine candidate binaries to try
        tried_paths = []
        binary_path = None
        if d.is_cuda and use_ptx is None:
            candidate_flags = (True, False)  # try PTX first, then CUBIN
        else:
            candidate_flags = (use_ptx,)

        for candidate_use_ptx in candidate_flags:
            candidate_path = os.path.join(
                module_dir, module_object._get_compile_output_name(d, output_arch, use_ptx=candidate_use_ptx)
            )
            tried_paths.append(candidate_path)
            if os.path.exists(candidate_path):
                binary_path = candidate_path
                break

        if binary_path is None:
            raise FileNotFoundError(f"Binary file not found. Tried: {', '.join(tried_paths)}")

        module_object.load(
            d,
            block_dim=module_object.options["block_dim"],
            binary_path=binary_path,
            output_arch=output_arch,
            meta_path=meta_path,
        )

    if is_cuda_available():
        # restore original context to avoid side effects
        runtime.core.wp_cuda_context_set_current(saved_context)


def set_module_options(options: dict[str, Any], module: Any = None):
    """Set options for the current module.

    Options can be used to control runtime compilation and code-generation
    for the current module individually. Available options are listed below.

    * **max_unroll**: The maximum fixed-size loop to unroll, defaults to the value of ``warp.config.max_unroll``.
    * **enable_backward**: Whether to generate the backward pass for kernels, defaults to the value of ``warp.config.enable_backward``.
    * **enable_mathdx_gemm**: Use libmathdx (cuBLASDx) for ``tile_matmul`` on GPU. If ``None`` (the default), defers to ``warp.config.enable_mathdx_gemm`` at compile time.
    * **enable_mathdx_solver**: Use libmathdx (cuSolverDx) for ``tile_lu``, ``tile_cholesky``, ``tile_cholesky_solve``, ``tile_lower_solve``, and ``tile_upper_solve`` on GPU. If ``None`` (the default), defers to ``warp.config.enable_mathdx_solver`` at compile time.
    * **enable_mathdx_fft**: Use libmathdx (cuFFTDx) for ``tile_fft`` / ``tile_ifft`` on GPU. If ``None`` (the default), defers to ``warp.config.enable_mathdx_fft`` at compile time.
    * **fast_math**: Enable fast math for CUDA compilation, defaults to ``False``. CPU compilation currently ignores this option.
    * **fuse_fp**: Enable floating-point contraction (FMA fusion) during compilation, defaults to ``True``.
    * **lineinfo**: Emit line-number debug info for CUDA kernels, defaults to the value of ``warp.config.lineinfo``.
    * **cuda_output**: CUDA compilation output format: ``"ptx"``, ``"cubin"``, or ``None`` (automatic), defaults to ``None``.
    * **mode**: The compilation mode to use, can be ``"debug"`` or ``"release"``, defaults to the value of ``warp.config.mode``.
    * **optimization_level**: Compiler optimization level (0-3). When ``None``, falls back to ``warp.config.optimization_level``; if that is also ``None``, uses target-specific defaults (``-O2`` for CPU, ``-O3`` for CUDA).
    * **cpu_compiler_flags**: CPU compiler flags (see ``warp.config.cpu_compiler_flags``), defaults to the global config value when ``None``.
    * **deterministic**: Determinism guarantee for supported atomic operations. Accepted values are ``warp.DeterministicMode.NOT_GUARANTEED``, ``warp.DeterministicMode.RUN_TO_RUN``, ``warp.DeterministicMode.GPU_TO_GPU``, and ``warp.DeterministicMode.EXACT_ACCUM``. Defaults to the value of ``warp.config.deterministic`` when the module is created.
    * **deterministic_max_records**: Per-target, per-thread upper bound for deterministic scatter records. Defaults to ``0``, which means use the code-generated lower bound only. This is useful when dynamic loops or repeated visits to the same atomic site can emit more records than static analysis can prove.
    * **block_dim**: The default number of threads to assign to each block, defaults to ``256``.
    * **compile_time_trace**: Enable compile-time tracing, defaults to the value of ``warp.config.compile_time_trace``.
    * **strip_hash**: Omit the content hash from compiled kernel file names, defaults to ``False``.
    * **extra_build_options**: The ``extra_build_options`` option is experimental and accepts a
      :class:`warp.ModuleBuildOptions` instance that provides extra build inputs for CPU and CUDA
      modules. The default is ``None``.
    * **default_grid_stride**: Whether kernels in this module that do not set ``grid_stride`` explicitly compile with a grid-stride loop. When ``None`` (the default), defers to ``warp.config.default_grid_stride`` (which defaults to grid-stride); set ``False`` to opt the module's kernels into the lean launch. A per-kernel ``@wp.kernel(grid_stride=...)`` always takes precedence.

    Args:

        options: Set of key-value option pairs
    """

    if isinstance(module, Module):
        module_object = module
    else:
        if module is None:
            module_name = _get_caller_module_name(stack_level=2)
        elif isinstance(module, str):
            module_name = module
        else:
            module_name = module.__name__
        module_object = get_module(module_name)
    if "strip_hash" in options:
        module_object._set_strip_hash(options["strip_hash"])
    module_object.options.update(options)
    module_object.mark_modified()


def get_module_options(module: Any = None) -> dict[str, Any]:
    """Return a list of options for the current module."""
    if isinstance(module, Module):
        return module.options
    if module is None:
        module_name = _get_caller_module_name(stack_level=2)
    elif isinstance(module, str):
        module_name = module
    else:
        module_name = module.__name__
    return get_module(module_name).options


def _unregister_capture(device: Device, stream: Stream, graph: Graph):
    """Unregister a graph capture from the device and runtime.

    This should be called when a graph capture is no longer active, either because it completed or was paused.
    The graph should only be registered while it is actively capturing.

    Args:
        device: The CUDA device the graph was being captured on
        stream: The CUDA stream the graph was being captured on
        graph: The Graph object that was being captured
    """
    del device.captures[stream]
    del runtime.captures[graph.capture_id]


def _register_capture(device: Device, stream: Stream, graph: Graph, capture_id: int):
    """Register a graph capture with the device and runtime.

    Makes the graph discoverable through its capture_id so that _retain_module_exec() can be called
    when launching kernels during graph capture. This ensures modules are retained until graph execution completes.

    Args:
        device: The CUDA device the graph is being captured on
        stream: The CUDA stream the graph is being captured on
        graph: The Graph object being captured
        capture_id: Unique identifier for this graph capture
    """
    # add to ongoing captures on the device
    device.captures[stream] = graph

    # add to lookup table by globally unique capture id
    runtime.captures[capture_id] = graph


def _get_apic_capture_for_device(device: Device, stream: Stream | None = None) -> APICapture | None:
    """Return the active APIC capture if an operation on ``device`` and ``stream`` belongs to it, else ``None``.

    ``runtime._apic_capture`` is a global shared across CPU and CUDA captures, so
    device-scoped call sites (launch, copy, conditionals, region tracking) must
    confirm it targets the op's device before recording. On CUDA, the operation's
    stream must also be part of the capture: an operation on a stream outside it
    runs right away and isn't in the live graph, so it must not be recorded either.

    Args:
        device: The device the operation runs on.
        stream: The CUDA stream the operation runs on. Defaults to the device's
            current stream. Ignored on CPU.
    """
    apic_capture = runtime._apic_capture if runtime is not None else None
    if apic_capture is None or apic_capture.device != device:
        return None
    if device.is_cuda:
        if stream is None:
            stream = device.stream
        cuda_stream = stream.cuda_stream
        # The capture stream is in the capture while Warp records it, so only other
        # streams need the native query, which costs more than the rest of this check.
        if cuda_stream != apic_capture.capture_cuda_stream and not runtime.core.wp_apic_is_recording_stream(
            apic_capture.apic_state, cuda_stream
        ):
            return None
    return apic_capture


def _raise_if_cpu_capturing(device: Device, op_name: str) -> None:
    """Raise :exc:`NotImplementedError` if a CPU graph capture is recording on ``device``.

    CPU graph capture is record-only: a host operation without an APIC record would run once, at record time,
    against capture-time data, and never re-run on replay.
    """
    if device.is_cpu and _get_apic_capture_for_device(device) is not None:
        raise NotImplementedError(
            f"{op_name} cannot be recorded during CPU graph capture; call it before capture_begin()"
        )


def capture_begin(
    device: DeviceLike = None,
    stream: Stream | None = None,
    force_module_load: bool | None = None,
    external: bool = False,
    apic: bool = False,
    capture_mode: CaptureMode = CaptureMode.THREAD_LOCAL,
):
    """Begin capture of a graph.

    Records supported Warp operations subsequently issued on the selected
    device. On CUDA devices, the CUDA driver captures operations into a CUDA
    graph. On CPU devices, operations are recorded into an API Capture (APIC)
    operation stream, which :func:`capture_launch` replays in C++.

    If ``apic=True``, APIC recording is also performed alongside CUDA graph
    capture, and the result can be serialized to a ``.wrp`` file via
    :func:`capture_save`. The flag has no effect on CPU (recording is always on
    there) beyond gating whether :func:`capture_save` is allowed.

    Args:
        device: The device to capture on (CUDA or CPU).
        stream: The CUDA stream to capture on (CUDA only).
        force_module_load: Whether to force loading of all kernels before capture.
          In general it is better to use :func:`~warp.load_module()` to selectively load kernels.
          When running with CUDA drivers that support CUDA 12.3 or newer, this option is not recommended to be set to
          ``True`` because kernels can be loaded during graph capture on more recent drivers. If this argument is
          ``None``, then the behavior inherits from ``wp.config.enable_graph_capture_module_load_by_default`` if the
          driver is older than CUDA 12.3.
        external: Whether the capture was already started externally (CUDA only).
          The ``capture_mode`` argument should specify the mode that was used to
          initiate the external capture.
        apic: Whether to allow :func:`capture_save` on the captured graph. On
          CUDA this also enables APIC operation-stream recording during the
          capture; on CPU, recording happens regardless because it is the only
          replay mechanism.
        capture_mode: The :class:`~warp.CaptureMode` (i.e.
          ``cudaStreamCaptureMode``) used when Warp opens the capture.
          Defaults to :attr:`CaptureMode.THREAD_LOCAL`. Use
          :attr:`CaptureMode.RELAXED` when composing with libraries that
          may call capture-unsafe CUDA runtime APIs during the capture
          (e.g. lazy context initialization). Ignored on CPU devices.
    """
    # IMPORTANT: Keep imports out of capture_begin's shared path. Some hosts retain import
    # tracebacks, which can keep large objects in caller frames alive.
    if stream is not None:
        device = stream.device
    else:
        device = runtime.get_device(device)

    # Reject nested captures
    if runtime._apic_capture is not None:
        raise RuntimeError("Graph capture already in progress")

    # ---- CPU capture path ----
    if device.is_cpu:
        from warp._src.apic.capture import APICapture  # noqa: PLC0415

        if force_module_load:
            force_load(device)

        # CPU always records (needed for CPU graph replay)
        apic_capture = APICapture(device, runtime, apic_savable=apic)
        apic_capture.begin_recording()

        try:
            graph = Graph(device)
            graph.apic = apic
            graph.apic_state = apic_capture.apic_state
            graph._apic_capture = apic_capture

            # Store in runtime so launch() can find it
            runtime._apic_capture = apic_capture
            runtime._apic_graph = graph
        except Exception:
            apic_capture.end_recording()
            apic_capture.destroy()
            raise
        return

    # ---- CUDA capture path ----
    if force_module_load is None:
        if runtime.driver_version is not None and runtime.driver_version >= (12, 3):
            # Driver versions 12.3 and can compile modules during graph capture
            force_module_load = False
        else:
            force_module_load = warp.config.enable_graph_capture_module_load_by_default

    if warp.config.verify_cuda:
        raise RuntimeError("Cannot use CUDA error verification during graph capture")

    if stream is None:
        stream = device.stream

    # Create APIC recording state if requested
    apic_capture = None
    if apic:
        from warp._src.apic.capture import APICapture  # noqa: PLC0415

        apic_capture = APICapture(device, runtime, apic_savable=True)
        apic_capture.begin_recording(stream)

    try:
        if external:
            # make sure the stream is already capturing
            if not stream.is_capturing:
                raise RuntimeError("External capture reported, but the stream is not capturing")
        else:
            # make sure the stream is not capturing yet
            if stream.is_capturing:
                raise RuntimeError("Graph capture already in progress on this stream")

            if force_module_load:
                force_load(device)

        if not runtime.core.wp_cuda_graph_begin_capture(
            device.context, stream.cuda_stream, int(external), int(CaptureMode(capture_mode))
        ):
            raise RuntimeError(runtime.get_error_string())
    except Exception:
        if apic_capture is not None:
            apic_capture.end_recording()
            apic_capture.destroy()
        raise

    capture_id = runtime.core.wp_cuda_stream_get_capture_id(stream.cuda_stream)
    graph = Graph(device, capture_id)

    # Attach APIC capture state if recording
    if apic_capture is not None:
        apic_capture._cuda_capture_id = capture_id
        graph.apic = True
        graph.apic_state = apic_capture.apic_state
        graph._apic_capture = apic_capture
        runtime._apic_capture = apic_capture
        runtime._apic_graph = graph

    _register_capture(device, stream, graph, capture_id)


def capture_end(device: DeviceLike = None, stream: Stream | None = None) -> Graph:
    """End the capture of a graph.

    Args:
        device: The device where capture began
        stream: The CUDA stream where capture began (CUDA only)

    Returns:
        A :class:`Graph` object that can be launched with :func:`~warp.capture_launch()`
    """

    # ---- CPU capture path ----
    if runtime._apic_graph is not None and runtime._apic_graph.device.is_cpu:
        graph = runtime._apic_graph
        apic_capture = graph._apic_capture
        if apic_capture is not None:
            apic_capture.end_recording()
        graph._apic_recording_suspended = False  # an ended graph is not resumable
        runtime._apic_capture = None
        runtime._apic_graph = None
        return graph

    if stream is not None:
        device = stream.device
    else:
        device = runtime.get_device(device)
        if not device.is_cuda:
            raise RuntimeError("Must be a CUDA device")
        stream = device.stream

    # get the graph being captured
    graph = device.captures.get(stream)

    if graph is None:
        raise RuntimeError("Graph capture is not active on this stream")

    _unregister_capture(device, stream, graph)

    # get the graph executable
    g = ctypes.c_void_p()
    result = runtime.core.wp_cuda_graph_end_capture(device.context, stream.cuda_stream, ctypes.byref(g))

    # End APIC recording regardless of capture success
    if graph._apic_capture is not None:
        graph._apic_capture.end_recording()
        runtime._apic_capture = None
        runtime._apic_graph = None

    if not result:
        # Native failure cleanup already releases any unpublished capture graph.
        graph.graph = None
        # A concrete error should've already been reported, so we don't need to go into details here
        raise RuntimeError(f"CUDA graph capture failed. {runtime.get_error_string()}")

    # Scratch frees deferred while this capture was active can be retried now.
    _retry_deterministic_scratch_frees()

    if graph._deterministic_capture_error is not None:
        from warp._src.deterministic import WarpDeterminismError  # noqa: PLC0415

        if g.value:
            with device.context_guard:
                runtime.core.wp_cuda_graph_destroy(device.context, g)
            graph._deterministic_buffer_refs.clear()
        graph.graph = None
        raise WarpDeterminismError(graph._deterministic_capture_error)

    # set the graph executable
    graph.graph = g
    graph.graph_exec = None  # Lazy initialization

    return graph


def capture_debug_dot_print(graph: Graph, path: str, verbose: bool = True):
    """Export a graph to a DOT file for visualization.

    For a CUDA graph, the file is CUDA's own export of the graph. For a CPU graph, it lists the
    operations the capture recorded, in the same layout: each graph is a cluster of nodes in
    capture order, and the bodies of :func:`~warp.capture_if()` and :func:`~warp.capture_while()`,
    including :class:`Graph` branches, are clusters of their own.

    Args:
        graph: A :class:`Graph` as returned by :func:`~warp.capture_end()`,
          :func:`~warp.capture_load()`, or :func:`~warp.capture_load_from_bytes()`.
        path: Path to save the DOT file.
        verbose: Whether to include additional debug information in the output. For a CPU
          graph, this adds each kernel launch's thread count, launch bounds, module hash, and
          parameter count, and the memory regions that memory operations and conditions use.
          Operations on the same region use the same allocation. The launch bounds are the
          extents that ``wp.tid()`` ranges over. Launch dimensions beyond the kernel's thread
          indices add threads without changing the bounds, so a kernel with one thread index
          launched with ``dim=(2, 3)`` has bounds ``(2)`` and 6 threads.

    Raises:
        RuntimeError: If the DOT file can't be written, or if a CUDA graph loaded with
          :func:`~warp.capture_load()` or :func:`~warp.capture_load_from_bytes()` can't be built.
        ValueError: If ``path`` contains a null character.
    """
    # Native code reads the path up to its first null character, and would write there.
    if "\0" in path:
        raise ValueError(f"Graph debug dot print error: embedded null character in path {path!r}")

    if graph.device.is_cpu:
        flags = 1 if verbose else 0
        if graph._native_graph is not None:
            exported = runtime.core.wp_apic_debug_dot_print_graph(graph._native_graph, path.encode(), flags)
        else:
            exported = runtime.core.wp_apic_debug_dot_print_state(graph.apic_state, path.encode(), flags)
        if not exported:
            raise RuntimeError(f"Graph debug dot print error: {runtime.get_error_string()}")
        return

    # A loaded graph builds its CUDA graph on first launch; build it now if needed.
    if not graph.graph and graph._native_graph is not None:
        cuda_graph = runtime.core.wp_apic_get_cuda_graph(graph._native_graph)
        if not cuda_graph:
            raise RuntimeError(f"Failed to build CUDA graph from APIC: {runtime.get_error_string()}")
        graph.graph = ctypes.c_void_p(cuda_graph)

    if not runtime.core.wp_capture_debug_dot_print(graph.graph, path.encode(), 1 if verbose else 0):
        raise RuntimeError(f"Graph debug dot print error: {runtime.get_error_string()}")


def assert_conditional_graph_support():
    if runtime is None:
        init()

    if runtime.toolkit_version is None or runtime.toolkit_version < (12, 4):
        raise RuntimeError("Warp must be built with CUDA Toolkit 12.4+ to enable conditional graph nodes")

    if runtime.driver_version is None:
        raise RuntimeError("Conditional graph nodes require CUDA driver 12.4+, but no CUDA driver was found")

    if runtime.driver_version < (12, 4):
        raise RuntimeError("Conditional graph nodes require CUDA driver 12.4+")


def is_conditional_graph_supported() -> bool:
    """Check whether conditional graph nodes are supported.

    Conditional graph nodes require a CUDA driver 12.4+ and Warp to be built with CUDA Toolkit 12.4+.

    Returns:
        ``True`` if both the CUDA Toolkit and driver versions are at least 12.4, ``False`` otherwise.
    """
    if runtime is None:
        init()

    return (
        runtime.toolkit_version is not None
        and runtime.toolkit_version >= (12, 4)
        and runtime.driver_version is not None
        and runtime.driver_version >= (12, 4)
    )


def capture_get_dependencies(device: DeviceLike = None, stream: Stream | None = None) -> tuple[CaptureDependency, ...]:
    """Return the nodes the next operation captured on a stream will depend on.

    During CUDA graph capture, operations depend on the stream's current dependency set and then replace it with
    themselves. Together with :func:`capture_set_dependencies`, this lets one stream capture independent branches:

    .. code-block:: python

        with wp.ScopedCapture() as capture:
            fork = wp.capture_get_dependencies()
            tails = []
            for a in arrays:
                wp.capture_set_dependencies(fork)
                wp.launch(work, dim=n, inputs=[a])
                tails += wp.capture_get_dependencies()
            # join branches before work that reads all of them
            wp.capture_set_dependencies(tails)
            wp.launch(combine, dim=n, inputs=arrays)

    The returned :class:`CaptureDependency` handles are valid only during this active capture. The caller owns the
    ordering between branches; unordered operations may run concurrently.

    Args:
        device: The CUDA device whose current stream is queried, if ``stream`` is ``None``.
        stream: The capturing CUDA stream. If ``None``, use the current stream of ``device``.

    Returns:
        The capture dependency node handles, in CUDA's order.

    Raises:
        RuntimeError: If the stream is not capturing.
        RuntimeError: If ``stream`` is omitted and ``device`` is not a CUDA device.
    """
    if runtime is None:
        init()

    if stream is None:
        device = runtime.get_device(device)
        if not device.is_cuda:
            raise RuntimeError("Must be a CUDA device")
        stream = device.stream

    count = ctypes.c_size_t()
    query = runtime.core.wp_cuda_stream_get_capture_dependencies
    if not query(stream.device.context, stream.cuda_stream, None, ctypes.byref(count)):
        raise RuntimeError(runtime.get_error_string())
    nodes = (ctypes.c_void_p * count.value)()
    if count.value and not query(stream.device.context, stream.cuda_stream, nodes, ctypes.byref(count)):
        raise RuntimeError(runtime.get_error_string())
    capture_id = runtime.core.wp_cuda_stream_get_capture_id(stream.cuda_stream)
    return tuple(CaptureDependency._create(capture_id, node) for node in nodes[: count.value])


def capture_set_dependencies(
    dependencies: Sequence[CaptureDependency], device: DeviceLike = None, stream: Stream | None = None
) -> None:
    """Replace the nodes the next operation captured on a stream will depend on.

    ``dependencies`` must be :class:`CaptureDependency` handles returned by :func:`capture_get_dependencies` during the
    active capture. A handle from another capture is rejected. Later operations depend only on these nodes, so
    operations from the same dependency set form independent branches. An empty sequence makes the next operation a
    root, and a node listed several times counts once. A graph launch completes when all branches complete, whether
    or not they were joined.

    A capture started with ``apic=True`` refuses this call: a saved graph does not keep dependency sets, so the
    graph loaded from it would order work that the live graph left independent.

    Args:
        dependencies: Handles from this capture. An empty sequence makes the next operation a root.
        device: The CUDA device whose current stream is updated, if ``stream`` is ``None``.
        stream: The capturing CUDA stream. If ``None``, use the current stream of ``device``.

    Raises:
        TypeError: If ``dependencies`` contains anything but :class:`CaptureDependency` handles.
        RuntimeError: If the stream is not capturing or a node belongs to another capture.
        RuntimeError: If the capture was started with ``apic=True``.
        RuntimeError: If ``stream`` is omitted and ``device`` is not a CUDA device.
    """
    if runtime is None:
        init()

    if stream is None:
        device = runtime.get_device(device)
        if not device.is_cuda:
            raise RuntimeError("Must be a CUDA device")
        stream = device.stream

    if _get_apic_capture_for_device(stream.device, stream) is not None:
        raise RuntimeError(
            "capture_set_dependencies() is not supported in a capture started with apic=True: "
            "a saved graph does not keep dependency sets"
        )

    dependencies = tuple(dependencies)
    for node in dependencies:
        if not isinstance(node, CaptureDependency):
            raise TypeError(
                "capture_set_dependencies() expects CaptureDependency handles returned by capture_get_dependencies(), "
                f"got {type(node).__name__}"
            )
    if dependencies:
        # zero when the stream is not capturing, which the native call reports
        capture_id = runtime.core.wp_cuda_stream_get_capture_id(stream.cuda_stream)
        if capture_id and any(node._capture_id != capture_id for node in dependencies):
            raise RuntimeError(
                "capture_set_dependencies() was given a node of another capture; "
                "use handles returned by capture_get_dependencies() during the capture that is active on the stream"
            )
    array = (ctypes.c_void_p * len(dependencies))(*(node._node for node in dependencies))
    if not runtime.core.wp_cuda_stream_set_capture_dependencies(
        stream.device.context, stream.cuda_stream, array, len(dependencies)
    ):
        raise RuntimeError(runtime.get_error_string())


def capture_pause(
    device: DeviceLike = None,
    stream: Stream | None = None,
    *,
    _suspend_apic_recording: bool = True,
) -> Graph:
    """Suspend capture, preserving the CUDA stream's dependencies for the matching resume."""
    # ---- CPU APIC capture path ----
    # A CPU APIC capture has no CUDA stream to pause; suspend byte-stream
    # recording instead so host operations performed while paused (e.g. creating
    # cached FEM quadrature arrays) are not recorded into the graph. Resume
    # continues appending to the same stream.
    if runtime._apic_graph is not None and runtime._apic_graph.device.is_cpu:
        graph = runtime._apic_graph
        apic_capture = graph._apic_capture
        if apic_capture is not None:
            apic_capture.end_recording()
        graph._apic_recording_suspended = True
        runtime._apic_capture = None
        runtime._apic_graph = None
        return graph

    if stream is not None:
        device = stream.device
    else:
        device = runtime.get_device(device)
        if not device.is_cuda:
            raise RuntimeError("Must be a CUDA device")
        stream = device.stream

    # get the graph being captured
    graph = device.captures.get(stream)

    if graph is None:
        raise RuntimeError("Graph capture is not active on this stream")

    _unregister_capture(device, stream, graph)

    g = ctypes.c_void_p()
    if not runtime.core.wp_cuda_graph_pause_capture(device.context, stream.cuda_stream, ctypes.byref(g)):
        raise RuntimeError(runtime.get_error_string())

    graph.graph = g

    if _suspend_apic_recording and graph._apic_capture is not None:
        graph._apic_capture.end_recording()
        graph._apic_recording_suspended = True
        runtime._apic_capture = None
        runtime._apic_graph = None
    else:
        graph._apic_recording_suspended = False

    return graph


def capture_resume(
    graph: Graph,
    device: DeviceLike = None,
    stream: Stream | None = None,
    *,
    _resume_apic_recording: bool = True,
):
    """Resume a paused capture, or enter a new conditional body using its existing leaf nodes."""
    # ---- CPU APIC capture path ---- (mirror of capture_pause)
    if graph is not None and graph.device.is_cpu and graph._apic_capture is not None:
        # After capture_end() the graph keeps _apic_capture for replay, so guard
        # against resuming a finished (never-paused) graph and restarting
        # recording on it.
        if not getattr(graph, "_apic_recording_suspended", False):
            raise RuntimeError("CPU graph capture is not paused")
        runtime._apic_capture = graph._apic_capture
        runtime._apic_graph = graph
        graph._apic_capture.begin_recording()
        graph._apic_recording_suspended = False
        return

    if stream is not None:
        device = stream.device
    else:
        device = runtime.get_device(device)
        if not device.is_cuda:
            raise RuntimeError("Must be a CUDA device")
        stream = device.stream

    if not runtime.core.wp_cuda_graph_resume_capture(device.context, stream.cuda_stream, graph.graph):
        raise RuntimeError(runtime.get_error_string())

    capture_id = runtime.core.wp_cuda_stream_get_capture_id(stream.cuda_stream)
    graph.capture_id = capture_id

    _register_capture(device, stream, graph, capture_id)

    if _resume_apic_recording and graph._apic_recording_suspended and graph._apic_capture is not None:
        runtime._apic_capture = graph._apic_capture
        runtime._apic_graph = graph
        graph._apic_capture.begin_recording(stream)
        graph._apic_recording_suspended = False


# reusable pinned readback buffer for conditions; waiting for its copy releases the GIL, so a lock guards it
condition_host = None
condition_host_lock = threading.Lock()


def _apic_record_child_graph(graph: Graph):
    """Record a CPU ``Graph`` branch and retain it for replay."""
    if graph._native_graph is not None:
        raise NotImplementedError(
            "A Graph loaded with capture_load() cannot be a capture_if()/capture_while() branch during CPU capture"
        )
    outer = runtime._apic_graph
    if graph.device != outer.device:
        raise RuntimeError(
            f"A capture_if()/capture_while() branch Graph captured on device '{graph.device}' cannot run in a "
            f"capture on device '{outer.device}'"
        )
    if graph is outer or graph._apic_recording_suspended or graph.apic_state is None:
        raise RuntimeError("A capture_if()/capture_while() branch Graph is still being captured; end its capture first")
    if runtime.core.wp_apic_state_has_conditional(graph.apic_state):
        # CUDA child graph nodes cannot contain conditional nodes, and CPU capture
        # should not compose graphs in ways CUDA capture cannot.
        raise NotImplementedError(
            "Using a Graph that contains capture_if() or capture_while() as a capture_if()/capture_while() branch "
            "is not yet supported, as in CUDA graph capture; nest conditionals with callable branches instead."
        )
    if not runtime.core.wp_apic_record_child_graph(runtime._apic_capture.apic_state, graph.apic_state):
        raise RuntimeError(runtime.get_error_string())
    if graph not in outer._apic_child_graphs:
        outer._apic_child_graphs.append(graph)


def _apic_capture_branch(callback, **kwargs):
    """Run ``callback`` with the APIC byte stream redirected into a fresh
    sub-stream. Returns the branch body (an opaque void* owned by C++,
    consumed by ``wp_apic_record_conditional``).

    Kernel launches, memcpy, and memset are recorded but not executed under
    an active APIC capture (wp_cpu_launch_kernel / wp_memcpy_* skip the
    execute path when ``g_apic_state`` is set), so the branch body's
    side-effects on tracked arrays only land at replay time. This matches
    CUDA graph capture semantics. A :class:`Graph` branch records a single
    child-graph operation that replays it.
    """
    apic_capture = runtime._apic_capture
    start = runtime.core.wp_apic_begin_branch(apic_capture.apic_state)
    try:
        if isinstance(callback, Graph):
            _apic_record_child_graph(callback)
        elif isinstance(callback, Callable):
            callback(**kwargs)
        else:
            raise TypeError("branch must be a Callable or a Graph")
    except Exception:
        # Free the body we'd otherwise leak.
        body = runtime.core.wp_apic_end_branch(apic_capture.apic_state, start)
        runtime.core.wp_apic_free_branch_body(body)
        raise
    return runtime.core.wp_apic_end_branch(apic_capture.apic_state, start)


def _apic_record_capture_if(condition, on_true, on_false, **kwargs):
    from warp._src.apic.types import APIC_OP_IF  # noqa: PLC0415

    apic_capture = runtime._apic_capture
    cond_region_id, cond_offset = apic_capture.track_array(condition)
    if cond_region_id < 0:
        raise RuntimeError("capture_if(): condition array could not be tracked for APIC capture (null pointer?)")
    branch_a = ctypes.c_void_p()
    branch_b = ctypes.c_void_p()
    try:
        if on_true is not None:
            branch_a.value = _apic_capture_branch(on_true, **kwargs)
        if on_false is not None:
            branch_b.value = _apic_capture_branch(on_false, **kwargs)
    except Exception:
        if branch_a.value:
            runtime.core.wp_apic_free_branch_body(branch_a)
        if branch_b.value:
            runtime.core.wp_apic_free_branch_body(branch_b)
        raise
    runtime.core.wp_apic_record_conditional(
        apic_capture.apic_state, APIC_OP_IF, cond_region_id, cond_offset, branch_a, branch_b
    )


def _apic_record_capture_while(condition, while_body, **kwargs):
    from warp._src.apic.types import APIC_OP_WHILE  # noqa: PLC0415

    apic_capture = runtime._apic_capture
    cond_region_id, cond_offset = apic_capture.track_array(condition)
    if cond_region_id < 0:
        raise RuntimeError("capture_while(): condition array could not be tracked for APIC capture (null pointer?)")
    body = ctypes.c_void_p()
    try:
        body.value = _apic_capture_branch(while_body, **kwargs)
    except Exception:
        if body.value:
            runtime.core.wp_apic_free_branch_body(body)
        raise
    runtime.core.wp_apic_record_conditional(
        apic_capture.apic_state, APIC_OP_WHILE, cond_region_id, cond_offset, body, None
    )


def capture_if(
    condition: warp.array[int],
    on_true: Callable | Graph | None = None,
    on_false: Callable | Graph | None = None,
    stream: Stream = None,
    **kwargs,
):
    """Create a dynamic branch based on a condition.

    The condition value is retrieved from the first element of the ``condition`` array.

    This function is particularly useful during graph capture, but can be used without graph capture as well.
    CUDA 12.4+ is required for CUDA graph conditional nodes. A :class:`Graph` branch must be a finished capture
    on the same device as ``condition`` and must not itself contain :func:`capture_if` or :func:`capture_while`.
    CUDA captures with ``apic=True`` do not yet support :class:`Graph` branches, and CPU captures do not yet
    support a :class:`Graph` from :func:`capture_load`. :func:`capture_save` rejects a CPU graph that records a
    :class:`Graph` branch.

    With CUDA memory pools enabled, arrays created in a callback body receive persistent backing at capture
    time. The backing is retained until both the array and its owning graph are released; it is reused on
    every replay. Separately captured :class:`Graph` bodies must not contain memory allocation nodes.

    CUDA conditional bodies cannot copy to or from pageable host memory. In particular, :meth:`warp.array.fill_`
    values larger than 3968 bytes require unsupported staging and are rejected during conditional capture.
    Such fills remain supported in a top-level capture.

    Args:
        condition: Warp array holding the condition value.
        on_true: A callback function or :class:`Graph` to execute if the condition is True.
        on_false: A callback function or :class:`Graph` to execute if the condition is False.
        stream: The CUDA stream where the condition was written. If None, use the current stream on the device where ``condition`` resides.

    Any additional keyword arguments are forwarded to the callback functions.
    """

    # if neither the IF branch nor the ELSE branch is specified, it's a no-op
    if on_true is None and on_false is None:
        return

    # check condition data type
    if not isinstance(condition, warp.array) or condition.dtype is not warp.int32:
        raise TypeError("Condition must be a Warp array of int32 with a single element")

    device = condition.device

    # determine the stream and whether a graph capture is active
    if device.is_cuda:
        if stream is None:
            stream = device.stream
        graph = device.captures.get(stream)
    else:
        graph = None

    # Under CPU APIC capture, record an APIC_OP_IF op with the two branches
    # captured as nested sub-streams. wp_cpu_launch_kernel / wp_memcpy_*
    # skip execution while recording is live, so the callback's side
    # effects on tracked arrays only land at replay time (matches CUDA
    # graph capture semantics).
    apic_capture = _get_apic_capture_for_device(device)
    if device.is_cpu and apic_capture is not None:
        _apic_record_capture_if(condition, on_true, on_false, **kwargs)
        return

    if graph is None:
        # if no graph is active, just execute the correct branch directly
        if device.is_cuda:
            # use a pinned buffer for condition readback to host
            global condition_host
            with condition_host_lock:
                if condition_host is None:
                    condition_host = warp.empty(1, dtype=int, device="cpu", pinned=True)
                warp.copy(condition_host, condition, stream=stream)
                warp.synchronize_stream(stream)
                condition_value = bool(ctypes.cast(condition_host.ptr, ctypes.POINTER(ctypes.c_int32)).contents)
        else:
            condition_value = bool(ctypes.cast(condition.ptr, ctypes.POINTER(ctypes.c_int32)).contents)

        if condition_value:
            if on_true is not None:
                if isinstance(on_true, Callable):
                    on_true(**kwargs)
                elif isinstance(on_true, Graph):
                    capture_launch(on_true, stream=stream)
                else:
                    raise TypeError("on_true must be a Callable or a Graph")
        else:
            if on_false is not None:
                if isinstance(on_false, Callable):
                    on_false(**kwargs)
                elif isinstance(on_false, Graph):
                    capture_launch(on_false, stream=stream)
                else:
                    raise TypeError("on_false must be a Callable or a Graph")

        return

    # ensure conditional graph nodes are supported
    assert_conditional_graph_support()

    # Under a CUDA APIC capture, record an APIC_OP_IF op alongside building the
    # live conditional nodes (record-and-execute). Each branch callback runs
    # exactly once: its kernel launches are captured into the native body graph
    # AND recorded into an APIC branch sub-stream (the launch hook records while a
    # CUDA APIC capture is active), so a saved .wrp can rebuild the conditional.
    # Graph branches are not yet supported under APIC capture.
    apic_capture = _get_apic_capture_for_device(device, stream)
    apic_recording = apic_capture is not None
    cond_region_id = -1
    cond_offset = 0
    if apic_recording:
        if (on_true is not None and not isinstance(on_true, Callable)) or (
            on_false is not None and not isinstance(on_false, Callable)
        ):
            raise NotImplementedError(
                "APIC capture_if with Graph branches is not yet implemented; pass a Callable instead"
            )
        cond_region_id, cond_offset = apic_capture.track_array(condition)
        if cond_region_id < 0:
            raise RuntimeError("capture_if(): condition array could not be tracked for APIC capture (null pointer?)")

    # insert conditional node
    graph_on_true = ctypes.c_void_p()
    graph_on_false = ctypes.c_void_p()
    if not runtime.core.wp_cuda_graph_insert_if_else(
        device.context,
        stream.cuda_stream,
        device.get_cuda_compile_arch(),
        device.get_cuda_output_format() == "ptx",
        ctypes.cast(condition.ptr, ctypes.POINTER(ctypes.c_int32)),
        None if on_true is None else ctypes.byref(graph_on_true),
        None if on_false is None else ctypes.byref(graph_on_false),
    ):
        raise RuntimeError(runtime.get_error_string())

    # pause capturing parent graph
    main_graph = capture_pause(stream=stream, _suspend_apic_recording=False)
    # store the pointer to the cuda graph to restore it later
    main_graph_ptr = main_graph.graph

    branch_a = ctypes.c_void_p()
    branch_b = ctypes.c_void_p()
    # Begin handles are hoisted so the except can roll back a branch begun but not yet
    # ended (body raised before wp_apic_end_branch). branch_capture_active tracks whether
    # a branch sub-capture is currently live, so cleanup knows whether it must
    # capture_pause(stream) before restoring the parent graph and resuming its capture.
    branch_a_start = None
    branch_b_start = None
    branch_capture_active = False
    try:
        # capture if-graph
        if on_true is not None:
            # temporarily repurpose the main_graph python object such that all dependencies
            # added through _retain_module_exec() end up in the correct python graph object
            main_graph.graph = graph_on_true
            branch_a_start = runtime.core.wp_apic_begin_branch(apic_capture.apic_state) if apic_recording else None
            capture_resume(main_graph, stream=stream, _resume_apic_recording=False)
            branch_capture_active = True
            if isinstance(on_true, Callable):
                on_true(**kwargs)
            elif isinstance(on_true, Graph):
                if not runtime.core.wp_cuda_graph_insert_child_graph(
                    device.context,
                    stream.cuda_stream,
                    on_true.graph,
                ):
                    raise RuntimeError(runtime.get_error_string())
            else:
                raise TypeError("on_true must be a Callable or a Graph")
            capture_pause(stream=stream, _suspend_apic_recording=False)
            branch_capture_active = False
            if apic_recording:
                branch_a.value = runtime.core.wp_apic_end_branch(apic_capture.apic_state, branch_a_start)

            # check the if-body graph
            if not runtime.core.wp_cuda_graph_check_conditional_body(graph_on_true):
                raise RuntimeError(runtime.get_error_string())

        # capture else-graph
        if on_false is not None:
            # temporarily repurpose the main_graph python object such that all dependencies
            # added through _retain_module_exec() end up in the correct python graph object
            main_graph.graph = graph_on_false
            branch_b_start = runtime.core.wp_apic_begin_branch(apic_capture.apic_state) if apic_recording else None
            capture_resume(main_graph, stream=stream, _resume_apic_recording=False)
            branch_capture_active = True
            if isinstance(on_false, Callable):
                on_false(**kwargs)
            elif isinstance(on_false, Graph):
                if not runtime.core.wp_cuda_graph_insert_child_graph(
                    device.context,
                    stream.cuda_stream,
                    on_false.graph,
                ):
                    raise RuntimeError(runtime.get_error_string())
            else:
                raise TypeError("on_false must be a Callable or a Graph")
            capture_pause(stream=stream, _suspend_apic_recording=False)
            branch_capture_active = False
            if apic_recording:
                branch_b.value = runtime.core.wp_apic_end_branch(apic_capture.apic_state, branch_b_start)

            # check the else-body graph
            if not runtime.core.wp_cuda_graph_check_conditional_body(graph_on_false):
                raise RuntimeError(runtime.get_error_string())
    except Exception:
        # Roll back any branch begun-but-not-ended (so its partial ops leave the main
        # stream) and free the extracted bodies, so APIC branch state does not leak.
        if apic_recording:
            if not branch_a.value and branch_a_start is not None:
                branch_a.value = runtime.core.wp_apic_end_branch(apic_capture.apic_state, branch_a_start)
            if branch_a.value:
                runtime.core.wp_apic_free_branch_body(branch_a)
            if not branch_b.value and branch_b_start is not None:
                branch_b.value = runtime.core.wp_apic_end_branch(apic_capture.apic_state, branch_b_start)
            if branch_b.value:
                runtime.core.wp_apic_free_branch_body(branch_b)
        # Leave the stream/graph consistent so the outer capture tears down cleanly: if a
        # branch sub-capture was still live, stop it; restore the python graph object;
        # resume the parent capture. Full recovery is impossible (the parent already holds
        # the conditional node), so this is best-effort -- guard each step so a secondary
        # failure cannot mask the original exception.
        if branch_capture_active:
            try:
                capture_pause(stream=stream, _suspend_apic_recording=False)
            except Exception:
                pass
        main_graph.graph = main_graph_ptr
        try:
            capture_resume(main_graph, stream=stream, _resume_apic_recording=False)
        except Exception:
            pass
        raise

    # restore the main graph to its original state
    main_graph.graph = main_graph_ptr

    # resume capturing parent graph
    capture_resume(main_graph, stream=stream, _resume_apic_recording=False)

    if apic_recording:
        from warp._src.apic.types import APIC_OP_IF  # noqa: PLC0415

        runtime.core.wp_apic_record_conditional(
            apic_capture.apic_state, APIC_OP_IF, cond_region_id, cond_offset, branch_a, branch_b
        )


def capture_while(condition: warp.array[int], while_body: Callable | Graph, stream: Stream | None = None, **kwargs):
    """Create a dynamic loop based on a condition.

    The condition value is retrieved from the first element of the ``condition`` array.

    The ``while_body`` callback is responsible for updating the condition value so the loop can terminate.
    During a CUDA graph capture the condition is read once everything the body recorded has completed, including
    branches that the body recorded with :func:`capture_set_dependencies` and did not join.

    This function is particularly useful during graph capture, but can be used without graph capture as well.
    CUDA 12.4+ is required for CUDA graph conditional nodes. A :class:`Graph` loop body must be a finished
    capture on the same device as ``condition`` and must not itself contain :func:`capture_if` or
    :func:`capture_while`. CUDA captures with ``apic=True`` do not yet support a :class:`Graph` loop body, and
    CPU captures do not yet support a :class:`Graph` from :func:`capture_load`. :func:`capture_save` rejects a
    CPU graph that records a :class:`Graph` loop body.

    CUDA callback-body allocations follow the persistent backing and lifetime rules of :func:`capture_if`.

    Args:
        condition: Warp array holding the condition value.
        while_body: A callback function or :class:`Graph` to execute while the loop condition is True.
        stream: The CUDA stream where the condition was written. If None, use the current stream on the device where ``condition`` resides.

    Any additional keyword arguments are forwarded to the callback function.
    """

    # check condition data type
    if not isinstance(condition, warp.array) or condition.dtype is not warp.int32:
        raise TypeError("Condition must be a Warp array of int32 with a single element")

    device = condition.device

    # determine the stream and whether a graph capture is active
    if device.is_cuda:
        if stream is None:
            stream = device.stream
        graph = device.captures.get(stream)
    else:
        graph = None

    # Under CPU APIC capture, record an APIC_OP_WHILE op with the body
    # captured as a nested sub-stream. See capture_if() above for why the
    # callback's side effects only land at replay time.
    apic_capture = _get_apic_capture_for_device(device)
    if device.is_cpu and apic_capture is not None:
        _apic_record_capture_while(condition, while_body, **kwargs)
        return

    if graph is None:
        # since no graph is active, just execute the kernels directly
        while True:
            if device.is_cuda:
                # use a pinned buffer for condition readback to host
                global condition_host
                with condition_host_lock:
                    if condition_host is None:
                        condition_host = warp.empty(1, dtype=int, device="cpu", pinned=True)
                    warp.copy(condition_host, condition, stream=stream)
                    warp.synchronize_stream(stream)
                    condition_value = bool(ctypes.cast(condition_host.ptr, ctypes.POINTER(ctypes.c_int32)).contents)
            else:
                condition_value = bool(ctypes.cast(condition.ptr, ctypes.POINTER(ctypes.c_int32)).contents)

            if condition_value:
                if isinstance(while_body, Callable):
                    while_body(**kwargs)
                elif isinstance(while_body, Graph):
                    capture_launch(while_body, stream=stream)
                else:
                    raise TypeError("while_body must be a callable or a graph")

            else:
                break

        return

    # ensure conditional graph nodes are supported
    assert_conditional_graph_support()

    # Under a CUDA APIC capture, record an APIC_OP_WHILE op alongside building the
    # live while-node (record-and-execute). The body callback runs exactly once:
    # its kernel launches are captured into the native body graph AND recorded
    # into an APIC branch sub-stream (the set_condition kernel is launched
    # internally and is not APIC-recorded -- the rebuild re-issues it after the
    # body). Graph bodies are not yet supported under APIC capture.
    apic_capture = _get_apic_capture_for_device(device, stream)
    apic_recording = apic_capture is not None
    cond_region_id = -1
    cond_offset = 0
    if apic_recording:
        if not isinstance(while_body, Callable):
            raise NotImplementedError(
                "APIC capture_while with a Graph body is not yet implemented; pass a Callable instead"
            )
        cond_region_id, cond_offset = apic_capture.track_array(condition)
        if cond_region_id < 0:
            raise RuntimeError("capture_while(): condition array could not be tracked for APIC capture (null pointer?)")

    # insert conditional while-node
    body_graph = ctypes.c_void_p()
    cond_handle = ctypes.c_uint64()
    if not runtime.core.wp_cuda_graph_insert_while(
        device.context,
        stream.cuda_stream,
        device.get_cuda_compile_arch(),
        device.get_cuda_output_format() == "ptx",
        ctypes.cast(condition.ptr, ctypes.POINTER(ctypes.c_int32)),
        ctypes.byref(body_graph),
        ctypes.byref(cond_handle),
    ):
        raise RuntimeError(runtime.get_error_string())

    # pause capturing parent graph and start capturing child graph
    main_graph = capture_pause(stream=stream, _suspend_apic_recording=False)
    # store the pointer to the cuda graph to restore it later
    main_graph_ptr = main_graph.graph

    # temporarily repurpose the main_graph python object such that all dependencies
    # added through _retain_module_exec() end up in the correct python graph object
    main_graph.graph = body_graph
    body = ctypes.c_void_p()
    branch_start = runtime.core.wp_apic_begin_branch(apic_capture.apic_state) if apic_recording else None
    # Track whether the body sub-capture is currently live, so the except knows whether
    # it must capture_pause(stream) before restoring the parent graph and resuming it.
    body_capture_active = False
    try:
        capture_resume(main_graph, stream=stream, _resume_apic_recording=False)
        body_capture_active = True

        # capture while-body
        if isinstance(while_body, Callable):
            while_body(**kwargs)
        elif isinstance(while_body, Graph):
            if not runtime.core.wp_cuda_graph_insert_child_graph(
                device.context,
                stream.cuda_stream,
                while_body.graph,
            ):
                raise RuntimeError(runtime.get_error_string())
        else:
            raise TypeError("while_body must be a callable or a graph")

        # update condition
        if not runtime.core.wp_cuda_graph_set_condition(
            device.context,
            stream.cuda_stream,
            device.get_cuda_compile_arch(),
            device.get_cuda_output_format() == "ptx",
            ctypes.cast(condition.ptr, ctypes.POINTER(ctypes.c_int32)),
            cond_handle,
        ):
            raise RuntimeError(runtime.get_error_string())

        # stop capturing while-body
        capture_pause(stream=stream, _suspend_apic_recording=False)
        body_capture_active = False

        if apic_recording:
            body.value = runtime.core.wp_apic_end_branch(apic_capture.apic_state, branch_start)

        # check the while-body graph
        if not runtime.core.wp_cuda_graph_check_conditional_body(body_graph):
            raise RuntimeError(runtime.get_error_string())
    except Exception:
        # Mirror capture_if: don't leak the recorded branch body on failure. If
        # the body was begun but not ended (e.g. while_body raised), end it now
        # so the partial branch ops are rolled back out of the main stream, then
        # free the extracted body.
        if apic_recording:
            if not body.value and branch_start is not None:
                body.value = runtime.core.wp_apic_end_branch(apic_capture.apic_state, branch_start)
            if body.value:
                runtime.core.wp_apic_free_branch_body(body)
        # Leave the stream/graph consistent so the outer capture tears down cleanly: if the
        # body sub-capture was still live, stop it; restore the python graph object; resume
        # the parent capture. Full recovery is impossible (the parent already holds the
        # while node), so this is best-effort -- guard each step so a secondary failure
        # cannot mask the original exception.
        if body_capture_active:
            try:
                capture_pause(stream=stream, _suspend_apic_recording=False)
            except Exception:
                pass
        main_graph.graph = main_graph_ptr
        try:
            capture_resume(main_graph, stream=stream, _resume_apic_recording=False)
        except Exception:
            pass
        raise

    # restore the main graph to its original state
    main_graph.graph = main_graph_ptr
    capture_resume(main_graph, stream=stream, _resume_apic_recording=False)

    if apic_recording:
        from warp._src.apic.types import APIC_OP_WHILE  # noqa: PLC0415

        runtime.core.wp_apic_record_conditional(
            apic_capture.apic_state, APIC_OP_WHILE, cond_region_id, cond_offset, body, None
        )


def capture_launch(graph: Graph, stream: Stream | None = None):
    """Launch a previously captured graph.

    For CUDA graphs, this launches via ``cudaGraphLaunch()``.
    For CPU graphs, this replays recorded operations in a C++ loop inside Warp.

    Args:
        graph: A :class:`Graph` returned by :func:`~warp.capture_end()` or
          :func:`~warp.capture_load()`.
        stream: A :class:`Stream` to launch the graph on (CUDA only)

    Raises:
        RuntimeError: If ``graph`` is a CPU graph and a CPU graph capture is
          recording, or if the launch fails, for example when a CUDA graph is
          launched on a stream that is being captured.
    """

    if graph.device.is_cpu and _get_apic_capture_for_device(graph.device) is not None:
        # Replaying here would re-record the graph through the capture hooks,
        # dropping kernel launches and fixing conditionals at capture time.
        # CUDA graph launches on a capturing stream fail as well.
        raise RuntimeError(
            "Cannot launch a CPU graph during a CPU graph capture; "
            "launch it outside the capture or issue its operations inside the capture."
        )

    # ---- APIC loaded graph path ----
    if graph._native_graph is not None:
        # CPU loaded graph: replay directly from byte stream
        if graph.device.is_cpu:
            if not runtime.core.wp_apic_cpu_replay_graph(graph._native_graph):
                raise RuntimeError(f"CPU graph replay failed: {runtime.get_error_string()}")
            return

        # CUDA loaded graph: use cudaGraphLaunch
        if stream is not None:
            device = stream.device
        else:
            device = graph.device
            stream = device.stream

        if graph.graph_exec is None:
            graph.graph = ctypes.c_void_p(runtime.core.wp_apic_get_cuda_graph(graph._native_graph))
            graph.graph_exec = ctypes.c_void_p(runtime.core.wp_apic_get_cuda_graph_exec(graph._native_graph))
            if not graph.graph_exec:
                raise RuntimeError(f"Failed to build CUDA graph from APIC: {runtime.get_error_string()}")

        if not runtime.core.wp_cuda_graph_launch(graph.graph_exec, stream.cuda_stream):
            raise RuntimeError(f"Graph launch error: {runtime.get_error_string()}")
        return

    # ---- CPU graph path (live capture) ----
    if graph.device.is_cpu and graph.apic_state is not None:
        if not runtime.core.wp_apic_cpu_replay_state(graph.apic_state):
            raise RuntimeError(f"CPU graph replay failed: {runtime.get_error_string() or 'no operations recorded'}")
        return

    # ---- CUDA graph path ----
    if stream is not None:
        if stream.device != graph.device:
            raise RuntimeError(f"Cannot launch graph from device {graph.device} on stream from device {stream.device}")
        device = stream.device
    else:
        device = graph.device
        stream = device.stream

    if graph.graph_exec is None:
        g = ctypes.c_void_p()
        result = runtime.core.wp_cuda_graph_create_exec(
            graph.device.context, stream.cuda_stream, graph.graph, ctypes.byref(g)
        )
        if not result:
            raise RuntimeError(f"Graph creation error: {runtime.get_error_string()}")
        graph.graph_exec = g

    if not runtime.core.wp_cuda_graph_launch(graph.graph_exec, stream.cuda_stream):
        raise RuntimeError(f"Graph launch error: {runtime.get_error_string()}")

    if graph._deterministic_buffer_refs:
        from warp._src.deterministic import _record_graph_replay_stream  # noqa: PLC0415

        _record_graph_replay_stream(graph, stream)


# Preprocessor directive that ModuleBuilder emits into generated CUDA source
# whose binary links LTO-IR or fatbin inputs (see ModuleBuilder.codegen).
_APIC_LINK_INPUTS_MARKER = "WP_LTO_LINK_INPUTS"


def _apic_source_identity(source_stat: os.stat_result) -> tuple[int, ...]:
    """Return file identity and change metadata without access-time changes."""
    # Windows stat() and fstat() can disagree on st_ctime. Creation time is
    # consistent where available; modification time and size detect writes.
    change_time = getattr(source_stat, "st_birthtime_ns", 0) if sys.platform == "win32" else source_stat.st_ctime_ns
    return (
        source_stat.st_dev,
        source_stat.st_ino,
        source_stat.st_size,
        source_stat.st_mtime_ns,
        change_time,
    )


def _apic_prepare_cuda_source(info: dict):
    """Validate and retain a CUDA module's source and exact compile recipe for export."""
    from warp._src.apic.types import (  # noqa: PLC0415
        APIC_CUDA_ARCH_SUFFIX_A,
        APIC_CUDA_ARCH_SUFFIX_F,
        APIC_CUDA_ARCH_SUFFIX_NONE,
        APICCudaCompileRecipe,
    )

    artifact = info.get("cuda_compile_artifact")
    if not isinstance(artifact, dict):
        raise ValueError("the exact source compile recipe is unavailable")

    reasons = []
    fallback_reason = artifact.get("fallback_reason")
    if fallback_reason != "available":
        reasons.append(
            {
                "external_includes": "external CUDA includes are required",
                "llvm_cuda": "the module used the LLVM CUDA backend",
                "unverified_binary": (
                    "the binary's source compile recipe cannot be verified because the module uses "
                    "strip_hash=True or the binary name does not match its hashed module identifier and target"
                ),
            }.get(
                fallback_reason if isinstance(fallback_reason, str) else None,
                "the exact source compile recipe is unavailable",
            )
        )

    recipe = APICCudaCompileRecipe()
    recipe_info = artifact.get("recipe")
    try:
        if not isinstance(recipe_info, dict):
            raise ValueError("missing recipe")
        for field in ("debug", "verify_fp", "fast_math", "fuse_fp", "lineinfo"):
            value = recipe_info[field]
            if not isinstance(value, (bool, int)) or value not in (False, True):
                raise ValueError(f"invalid {field}")
            setattr(recipe, field, value)
        optimization_level = recipe_info["optimization_level"]
        if not isinstance(optimization_level, int) or optimization_level not in range(4):
            raise ValueError("invalid optimization level")
        recipe.optimization_level = optimization_level
        recipe.arch_suffix = {
            "": APIC_CUDA_ARCH_SUFFIX_NONE,
            "a": APIC_CUDA_ARCH_SUFFIX_A,
            "f": APIC_CUDA_ARCH_SUFFIX_F,
        }[artifact.get("arch_suffix")]
        compile_arch = info["module_exec"].compile_arch
        if (recipe.arch_suffix == APIC_CUDA_ARCH_SUFFIX_A and compile_arch < 90) or (
            recipe.arch_suffix == APIC_CUDA_ARCH_SUFFIX_F and compile_arch < 100
        ):
            raise ValueError("invalid architecture suffix for the module target")
    except (KeyError, TypeError, ValueError) as error:
        reasons.append(f"the source compile recipe is invalid ({error})")

    source_filename = artifact.get("source_filename")
    if (
        not isinstance(source_filename, str)
        or not source_filename.endswith(".cu")
        or any(separator in source_filename for separator in ("/", "\\", ":", "\0"))
    ):
        reasons.append("the source filename is invalid")

    source_data = None
    source_digest = None
    source_path = artifact.get("source_path")
    source_stat = artifact.get("source_stat")
    source_recovery = (
        "restore source known to match the binary or force a rebuild of the binary and generated source together, "
        "then reload the module and capture again"
    )
    if not source_path:
        reasons.append("the source file is unavailable (no generated source path was recorded)")
    elif source_stat is None:
        # The identity is frozen at module load, so a later appearance of the
        # file cannot be associated with the loaded binary.
        reasons.append(f"the generated source {source_path} was missing when the module was loaded; {source_recovery}")
    else:
        changed = None
        try:
            with open(source_path, "rb") as source_file:
                if _apic_source_identity(os.fstat(source_file.fileno())) != source_stat:
                    changed = "after the module was loaded"
                else:
                    data = source_file.read()
                    if (
                        _apic_source_identity(os.fstat(source_file.fileno())) != source_stat
                        or _apic_source_identity(os.stat(source_path)) != source_stat
                    ):
                        changed = "while it was being read"
                    else:
                        source_data = data
        except (OSError, TypeError, ValueError) as error:
            reasons.append(f"the source file is unavailable ({error})")
        if changed is not None:
            reasons.append(f"the generated source {source_path} changed {changed}; {source_recovery}")
        if source_data is not None:
            source_digest = hashlib.sha256(source_data).hexdigest()

    if source_data is not None:
        # User preambles and native snippets can include host-local headers even
        # without extra include directories. Compiler-provided angle includes
        # remain guest-compiler dependencies; quoted includes must be bundled.
        source_text = re.sub(rb"\\\r?\n", b"", source_data)
        source_text = re.sub(
            rb'(?:u8|u|U|L)?R"(?P<delimiter>[^ ()\\\t\r\n]{0,16})\(.*?\)(?P=delimiter)"'
            rb'|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|/\*.*?\*/|//[^\r\n]*',
            lambda match: (
                re.sub(rb"[^\r\n]", b" ", match.group())
                if match.group().startswith(b"/") or match.group("delimiter") is not None
                else match.group()
            ),
            source_text,
            flags=re.DOTALL,
        )
        # Binaries that link MathDx LTO-IR or fatbin inputs cannot be rebuilt from
        # source alone. ModuleBuilder marks their source with a directive; source
        # generated before the marker existed is recognized by the MathDx symbol
        # prefixes of its LTO forward declarations (see build.py).
        marker = re.escape(_APIC_LINK_INPUTS_MARKER.encode())
        if re.search(rb"^[ \t]*#[ \t]*define[ \t]+" + marker + rb"\b", source_text, re.MULTILINE) or re.search(
            rb'\bextern\s*"C"\s*\{[^{}]*?\bvoid\s+(?:dot|fft|getrf|potrf|potrs|trsm)_\w+\s*\([^{};]*\)\s*;',
            source_text,
        ):
            reasons.append("external link inputs are required (generated source declares LTO-IR or fatbin inputs)")
        native_dir = os.path.realpath(os.path.join(warp_home, "native"))
        for directive in re.finditer(rb"^\s*#\s*(include_next|include)\b([^\r\n]*)", source_text, re.MULTILINE):
            operand = directive.group(2).strip().decode("utf-8", errors="replace")
            header = re.fullmatch(r'"([^"\n]+)"|<([^>\n]+)>', operand)
            if directive.group(1) == b"include_next" or header is None:
                reasons.append(f"the source include {operand!r} cannot be resolved from bundled headers")
                continue
            header_name = header.group(1) or header.group(2)
            normalized_header = header_name.replace("\\", "/")
            if normalized_header.startswith("/") or ":" in normalized_header or ".." in normalized_header.split("/"):
                reasons.append(f"external CUDA includes are required ({header_name})")
            elif header.group(1) is not None and not os.path.isfile(os.path.join(native_dir, normalized_header)):
                reasons.append(f"external CUDA includes are required ({header_name})")

    if reasons:
        raise ValueError("; ".join(reasons))
    return source_filename, source_data, source_digest, recipe


def capture_save(
    graph: Graph,
    path: str,
    inputs: dict | None = None,
    outputs: dict | None = None,
    source_fallback: bool = False,
):
    """Serialize a captured graph to a ``.wrp`` file for later replay.

    The graph must have been captured with ``apic=True``. For graphs containing
    recorded kernels, the ``.wrp`` file and its companion ``_modules`` directory
    must be kept together. Set ``source_fallback=True`` to retain generated
    CUDA source so a loader can compile a local module when the packaged PTX
    or CUBIN is incompatible. Otherwise, only compiled binaries are exported.

    Args:
        graph: A :class:`Graph` captured with ``apic=True``.
        path: Output path. Warp adds the ``.wrp`` extension if needed and creates
          ``<stem>.wrp`` and ``<stem>_modules/``.
        inputs: Named input arrays (e.g., ``{"positions": pos_array}``).
        outputs: Named output arrays (e.g., ``{"results": result_array}``).
        source_fallback: Whether to package CUDA source and its compile recipe
          for recompilation on the replay device. Every captured CUDA module
          needs its generated ``.cu`` file, unchanged since the module was
          loaded, beside the module binary, and a hashed binary name
          (``strip_hash=True`` modules are not supported). Known blockers are
          reported together before writing the artifact. Guest hardware,
          driver, and compiler compatibility is checked at load time.

    Raises:
        RuntimeError: If ``source_fallback=True`` and any captured CUDA module
          has missing or changed generated source, an unverified binary name
          (for example, ``strip_hash=True``), or a source-recompilation
          dependency that cannot be packaged: caller-provided CUDA include
          directories, LLVM-CUDA compilation, or LTO-IR/fatbin link inputs.

    If the same array appears in both ``inputs`` and ``outputs`` (e.g., for
    in-place operations), both names will refer to the same memory region.
    Updating either via ``set_param`` on the loaded graph affects the same data.
    Each name binds the array's entire base allocation rather than a view
    offset. Arrays passed to ``set_param`` and ``get_param`` must have the same
    byte capacity as that serialized region.
    """
    import os  # noqa: PLC0415
    import shutil  # noqa: PLC0415

    from warp._src.apic.types import (  # noqa: PLC0415
        APIC_CUDA_BINARY_CUBIN,
        APIC_CUDA_BINARY_NONE,
        APIC_CUDA_BINARY_PTX,
        APIC_CUDA_FALLBACK_AVAILABLE,
        APIC_CUDA_FALLBACK_SOURCE_UNAVAILABLE,
        APICCudaCompileRecipe,
    )

    if not graph.apic:
        raise RuntimeError(
            "Graph was not captured with apic=True. Pass apic=True to capture_begin() or ScopedCapture()."
        )

    apic_capture = graph._apic_capture
    if apic_capture is None or graph.apic_state is None:
        raise RuntimeError("Graph has no APIC recording state.")

    state = graph.apic_state

    cuda_sources = {}
    if source_fallback and graph.device.is_cuda:
        source_errors = []
        for module_hash, info in apic_capture.collected_modules.items():
            try:
                cuda_sources[module_hash] = _apic_prepare_cuda_source(info)
            except ValueError as error:
                source_errors.append(f"{info['module_name']} ({module_hash}): {error}")
        if source_errors:
            raise RuntimeError(
                "APIC: Cannot save with source_fallback=True because CUDA source recompilation is unavailable "
                "for the following modules:\n" + "\n".join(sorted(source_errors))
            )

    def _enc(s):
        """Encode a string for C API calls."""
        if isinstance(s, bytes):
            return s
        return s.encode("utf-8")

    # Register module metadata with C++
    for module_hash, info in apic_capture.collected_modules.items():
        module_name = info["module_name"]
        binary_filename = info["binary_filename"]

        runtime.core.wp_apic_register_module(
            state,
            _enc(module_hash),
            _enc(module_name),
            _enc(binary_filename),
            info["module_exec"].compile_arch if graph.device.is_cuda else 0,
        )

    # Register kernel metadata
    for info in apic_capture.collected_kernels.values():
        runtime.core.wp_apic_register_kernel(
            state,
            _enc(info["kernel_key"]),
            _enc(info["module_hash"]),
            _enc(info["forward_name"]),
            _enc(info["backward_name"]),
            info["forward_smem_bytes"],
            info["backward_smem_bytes"],
            info["block_dim"],
        )

    # Register named bindings
    if inputs:
        for name, arr in inputs.items():
            region_id = apic_capture.get_region_id(arr)
            runtime.core.wp_apic_register_binding(state, name.encode("utf-8"), region_id)
    if outputs:
        for name, arr in outputs.items():
            region_id = apic_capture.get_region_id(arr)
            runtime.core.wp_apic_register_binding(state, name.encode("utf-8"), region_id)

    # Snapshot memory: copy device data to host and register with C++. Meshes
    # referenced only through handles stored in a snapshot are collected here so
    # they are serialized alongside the meshes passed as kernel arguments.
    # Independent wrappers can share a native region ID with different capacities.
    # Keep the largest extent so handle scans cover all views and a smaller alias
    # cannot overwrite the region's saved data.
    snapshot_regions = {}
    for region_id, base_ptr, capacity, _base in apic_capture._regions.values():
        if region_id not in snapshot_regions or capacity > snapshot_regions[region_id][1]:
            snapshot_regions[region_id] = (base_ptr, capacity)

    mesh_ids = set(apic_capture.collected_mesh_ids)
    for region_id, (base_ptr, capacity) in snapshot_regions.items():
        if graph.device.is_cuda:
            if region_id in apic_capture._transient_regions:
                # Allocated during capture (graph-scoped): its backing is gone now
                # and its content is regenerated on replay. Serialize the size only
                # and skip the device-to-host copy (which would fail and poison the
                # CUDA context for the rebuild).
                runtime.core.wp_apic_register_memory_region(state, region_id, capacity, 1, ctypes.c_void_p(0))
                continue
            # D2H copy for device memory
            host_buf = (ctypes.c_uint8 * capacity)()
            ok = runtime.core.wp_memcpy_d2h(
                graph.device.context,
                ctypes.addressof(host_buf),
                ctypes.c_void_p(base_ptr),
                capacity,
                graph.device.stream.cuda_stream,
            )
            warp.synchronize_device(graph.device)
            if not ok:
                # Graph-scoped (capture-time) allocations are handled above via the
                # transient-region branch (size-only, regenerated on replay). Any
                # non-transient region whose memory is not host-readable here is
                # unexpected: saving it size-only would silently drop its initial data
                # and corrupt the replay, so fail loudly instead.
                raise RuntimeError(
                    f"APIC: region {region_id} could not be snapshotted for capture_save "
                    f"(device-to-host copy failed for a non-transient region); the saved "
                    f"graph would be missing this region's initial data."
                )
            runtime.core.wp_apic_register_memory_region(
                state,
                region_id,
                capacity,
                1,
                ctypes.addressof(host_buf),
            )
            mesh_ids.update(apic_capture.collect_region_mesh_ids(region_id, ctypes.addressof(host_buf), capacity))
        else:
            # CPU memory: pass pointer directly
            runtime.core.wp_apic_register_memory_region(
                state,
                region_id,
                capacity,
                1,
                ctypes.c_void_p(base_ptr),
            )
            mesh_ids.update(apic_capture.collect_region_mesh_ids(region_id, base_ptr, capacity))

    # Stage both artifact components on the destination filesystem. Export or
    # serialization failures must leave any previously saved graph intact.
    wrp_path = os.path.abspath(path if path.endswith(".wrp") else path + ".wrp")
    modules_dir = wrp_path[:-4] + "_modules"
    output_dir = os.path.dirname(wrp_path)
    os.makedirs(output_dir, exist_ok=True)
    staging_dir = tempfile.mkdtemp(prefix=".warp-apic-", dir=output_dir)
    cleanup_staging = True
    try:
        staged_wrp_path = os.path.join(staging_dir, "capture.wrp")
        staged_modules_dir = os.path.join(staging_dir, "capture_modules")
        os.makedirs(staged_modules_dir)

        for module_hash, info in apic_capture.collected_modules.items():
            binary_path = info.get("binary_path")
            binary_filename = info["binary_filename"]

            if binary_path and os.path.exists(binary_path):
                exported_binary_path = os.path.join(staged_modules_dir, binary_filename)
                shutil.copy2(binary_path, exported_binary_path)
            else:
                raise RuntimeError(
                    f"APIC: Could not find compiled binary for module {info['module_name']} "
                    f"at {binary_path}. Ensure modules are compiled before calling capture_save()."
                )

            if not graph.device.is_cuda:
                continue

            binary_digest = ""
            binary_kind = APIC_CUDA_BINARY_NONE
            source_filename = ""
            source_digest = ""
            fallback_reason = APIC_CUDA_FALLBACK_SOURCE_UNAVAILABLE
            recipe = APICCudaCompileRecipe()

            if source_fallback:
                with open(exported_binary_path, "rb") as binary_file:
                    binary_digest = hashlib.sha256(binary_file.read()).hexdigest()
                binary_kind = APIC_CUDA_BINARY_PTX if binary_filename.endswith(".ptx") else APIC_CUDA_BINARY_CUBIN
                source_filename, source_data, source_digest, recipe = cuda_sources[module_hash]
                with open(os.path.join(staged_modules_dir, source_filename), "wb") as source_file:
                    source_file.write(source_data)
                fallback_reason = APIC_CUDA_FALLBACK_AVAILABLE

            # Clear an earlier opted-in save when re-saving in binary-only mode.
            # The freshly staged directory also excludes obsolete source files.
            runtime.core.wp_apic_register_cuda_module_artifacts(
                state,
                _enc(module_hash),
                _enc(binary_digest),
                _enc(source_filename),
                _enc(source_digest),
                binary_kind,
                fallback_reason,
                ctypes.byref(recipe),
            )

        # Preserve registration failures, but let serialization report a more specific
        # unsupported operation first. Neither failure may publish the staged artifact.
        registration_error = None
        for mesh_id in mesh_ids:
            if not runtime.core.wp_apic_register_mesh(state, ctypes.c_uint64(mesh_id)):
                if registration_error is None:
                    native_error = runtime.get_error_string()
                    if runtime.core.wp_apic_is_mesh(ctypes.c_uint64(mesh_id)):
                        registration_error = (
                            f"APIC: failed to register live wp.Mesh ID 0x{mesh_id:x} for capture_save(). {native_error}"
                        )
                    else:
                        registration_error = (
                            "APIC: capture_save() can only serialize live wp.Mesh resources. "
                            f"Handle 0x{mesh_id:x}, passed as a wp.handle kernel argument or struct field, is invalid, "
                            "expired, or refers to an unsupported resource such as wp.Volume, wp.Bvh, or wp.HashGrid."
                        )

        target_arch = graph.device.get_cuda_compile_arch() if graph.device.is_cuda else 0
        context = graph.device.context if graph.device.is_cuda else None
        result = runtime.core.wp_apic_state_save(state, staged_wrp_path.encode("utf-8"), target_arch, context)
        if not result:
            raise RuntimeError(f"Failed to save APIC graph to {wrp_path}. {runtime.get_error_string()}")
        if registration_error is not None:
            raise RuntimeError(registration_error)

        # Publish only after all writes succeed. Retain the old companion
        # directory until the final .wrp replacement commits the new artifact.
        previous_modules_dir = os.path.join(staging_dir, "previous_modules")
        had_previous_modules = os.path.lexists(modules_dir)
        if had_previous_modules:
            os.replace(modules_dir, previous_modules_dir)
        published_modules = False
        try:
            os.replace(staged_modules_dir, modules_dir)
            published_modules = True
            os.replace(staged_wrp_path, wrp_path)
        except OSError:
            try:
                if published_modules:
                    os.replace(modules_dir, staged_modules_dir)
                if had_previous_modules:
                    os.replace(previous_modules_dir, modules_dir)
            except OSError as error:
                # A second filesystem failure must not destroy the recovery
                # copy while cleaning up the staging directory.
                cleanup_staging = False
                raise RuntimeError(
                    "APIC: Failed to restore the previous artifact after publication failed. "
                    f"Recovery files have been preserved at {staging_dir}."
                ) from error
            raise
    finally:
        if cleanup_staging:
            shutil.rmtree(staging_dir, ignore_errors=True)


def _apic_wrap_loaded_graph(native_graph, device: Device) -> Graph:
    """Wrap a native ``APICGraph*`` in a :class:`Graph` and record its parameter bindings."""
    graph = Graph(device)
    graph._native_graph = native_graph

    num_params = runtime.core.wp_apic_get_num_params(native_graph)
    for i in range(num_params):
        name = runtime.core.wp_apic_get_param_name(native_graph, i).decode("utf-8")
        size = runtime.core.wp_apic_get_param_size(native_graph, name.encode("utf-8"))
        graph._params[name] = {"size": size}
    return graph


def capture_load(path: str, device: DeviceLike = None) -> Graph:
    """Load a serialized graph from a ``.wrp`` file.

    For graphs containing recorded kernels, the companion
    ``<stem>_modules/`` directory created by :func:`capture_save` must remain
    next to the file. ``device`` must have the same device family (CPU or CUDA)
    as the saved graph. CUDA loading prefers a compatible packaged or cached
    module, then compiles retained generated source for the selected device.
    To load a graph whose files are already in memory, use
    :func:`capture_load_from_bytes`.

    Args:
        path: Path to the ``.wrp`` file (extension added automatically if missing).
        device: The device to load the graph onto (CPU or CUDA).

    Returns:
        A :class:`Graph` object that can be launched with :func:`capture_launch`.
    """
    device = get_device(device)
    wrp_path = path if path.endswith(".wrp") else path + ".wrp"

    device_type = 1 if device.is_cpu else 0
    context = device.context if device.is_cuda else None

    if device.is_cuda:
        native_graph = runtime.core.wp_apic_load_graph_ex(
            context,
            wrp_path.encode("utf-8"),
            device_type,
            os.path.join(warp_home, "native").encode("utf-8"),
        )
    else:
        native_graph = runtime.core.wp_apic_load_graph(context, wrp_path.encode("utf-8"), device_type)
    if not native_graph:
        raise RuntimeError(f"Failed to load APIC graph from {wrp_path}: {runtime.get_error_string()}")

    graph = _apic_wrap_loaded_graph(native_graph, device)
    if device.is_cpu:
        # Load .o modules via LLVM and resolve kernel function pointers
        base_name = wrp_path[:-4]
        graph._llvm_handles = _apic_load_cpu_modules(
            native_graph, _apic_cpu_objects_in_dir(base_name + "_modules"), base_name + "_modules"
        )
    return graph


def _apic_bytes_view(data, what: str) -> np.ndarray:
    """Return a zero-copy ``uint8`` view of a bytes-like object for native calls.

    Raises:
        TypeError: If ``data`` does not support the buffer protocol.
        ValueError: If ``data`` is not C-contiguous.
    """
    try:
        view = memoryview(data)
    except TypeError:
        raise TypeError(f"{what} must be a bytes-like object, got {type(data).__name__}") from None
    if not view.c_contiguous:
        raise ValueError(f"{what} must be a C-contiguous buffer")
    return np.frombuffer(view.cast("B"), dtype=np.uint8)


def capture_load_from_bytes(
    data,
    modules: Mapping[str, Any] | None = None,
    device: DeviceLike = None,
) -> Graph:
    """Load a serialized graph from in-memory bytes.

    ``data`` holds the contents of a ``.wrp`` file written by
    :func:`capture_save`, and ``modules`` holds the contents of the files in
    its companion ``<stem>_modules/`` directory. The returned graph behaves the
    same as one returned by :func:`capture_load`. Warp copies everything it
    needs while loading, so the caller may release the buffers once this
    returns.

    Args:
        data: The ``.wrp`` file contents as a bytes-like object, such as
          :class:`bytes`, :class:`bytearray`, :class:`memoryview`, or a
          C-contiguous NumPy array.
        modules: Maps each module filename written to ``<stem>_modules/`` by
          :func:`capture_save`, without a directory prefix, to the file's
          contents as a bytes-like object. Entries the graph does not use are
          ignored. May be omitted when the graph launches no kernels.
        device: The device to load the graph onto. Must have the same device
          family (CPU or CUDA) as the saved graph.

    Returns:
        A :class:`Graph` object that can be launched with :func:`capture_launch`.

    Raises:
        TypeError: If ``data`` or a module's contents are not bytes-like,
          ``modules`` is not a mapping, or a module name is not a string.
        ValueError: If ``data`` or a module's contents are not a C-contiguous
          buffer.
        RuntimeError: If ``data`` is malformed, or a module the graph uses is
          missing or fails to load.
    """
    from warp._src.apic.types import APICModuleBytes  # noqa: PLC0415

    device = get_device(device)

    if modules is None:
        modules = {}
    elif not isinstance(modules, Mapping):
        raise TypeError(f"modules must be a mapping from filename to bytes, got {type(modules).__name__}")

    wrp = _apic_bytes_view(data, "data")
    module_views = {}
    for filename, contents in modules.items():
        if not isinstance(filename, str):
            raise TypeError(f"Module names must be strings, got {type(filename).__name__}")
        module_views[filename] = _apic_bytes_view(contents, f"Module '{filename}'")

    encoded_names = [filename.encode("utf-8") for filename in module_views]
    native_modules = (APICModuleBytes * len(module_views))()
    for entry, name, view in zip(native_modules, encoded_names, module_views.values(), strict=True):
        entry.filename = name
        entry.data = view.ctypes.data
        entry.size = view.nbytes

    native_graph = runtime.core.wp_apic_load_graph_from_bytes(
        device.context if device.is_cuda else None,
        wrp.ctypes.data,
        wrp.nbytes,
        native_modules,
        len(module_views),
        1 if device.is_cpu else 0,
    )
    if not native_graph:
        raise RuntimeError(f"Failed to load APIC graph from bytes: {runtime.get_error_string()}")

    graph = _apic_wrap_loaded_graph(native_graph, device)
    if device.is_cpu:
        objects = {}
        for filename in _apic_recorded_module_filenames(native_graph):
            if filename not in module_views:
                raise RuntimeError(f"Failed to load APIC graph from bytes: module {filename} was not provided")
            objects[filename] = module_views[filename]
        graph._llvm_handles = _apic_load_cpu_modules(native_graph, objects, "the provided modules")
    return graph


def _apic_cpu_objects_in_dir(modules_dir: str) -> dict[str, str]:
    """Return the CPU object files in a ``_modules`` directory, keyed by filename."""
    if not os.path.isdir(modules_dir):
        return {}
    return {
        filename: os.path.join(modules_dir, filename) for filename in os.listdir(modules_dir) if filename.endswith(".o")
    }


def _apic_recorded_module_filenames(native_graph) -> list[str]:
    """Return the distinct module filenames recorded for a loaded graph's kernels."""
    filenames = []
    for i in range(runtime.core.wp_apic_get_num_kernels(native_graph)):
        filename = runtime.core.wp_apic_get_kernel_module_binary_filename(native_graph, i)
        if filename:
            name = filename.decode("utf-8")
            if name not in filenames:
                filenames.append(name)
    return filenames


# Each loaded CPU graph gets its own LLVM JIT dylib names. Without a per-load
# prefix, two loads of the same capture would register dylibs with the same
# name, and unloading one graph's dylib would remove code the other still calls.
_apic_cpu_load_ids = itertools.count()


def _apic_load_cpu_modules(native_graph, objects: Mapping[str, str | np.ndarray], origin: str) -> list[str]:
    """Load CPU object files for a loaded graph and register its kernel function pointers.

    Args:
        native_graph: The ``APICGraph*`` returned by the native loader.
        objects: Maps each object filename to its path on disk or to its
          contents as a ``uint8`` array.
        origin: Where the objects came from, for error messages.

    Returns:
        List of LLVM handle names that were loaded (for cleanup via wp_unload_obj).
    """
    if runtime.llvm is None:
        raise RuntimeError(
            "Loading CPU APIC graphs requires the warp-clang backend, but it is not available in this build."
        )

    load_id = next(_apic_cpu_load_ids)
    loaded_handles = {}  # object filename -> handle string
    try:
        for filename, source in objects.items():
            handle = f"wp_apic_{load_id}_{os.path.splitext(filename)[0]}"
            if isinstance(source, str):
                result = runtime.llvm.wp_load_obj(
                    source.encode("utf-8"), handle.encode("utf-8"), warp.config.legacy_cpu_linker
                )
            else:
                result = runtime.llvm.wp_load_obj_from_bytes(
                    source.ctypes.data, source.nbytes, handle.encode("utf-8"), warp.config.legacy_cpu_linker
                )
            if result != 0:
                raise RuntimeError(f"Failed to load CPU module: {source if isinstance(source, str) else filename}")
            # The module hash is embedded in the filename (e.g. wp_name_hash.o)
            loaded_handles[filename] = handle

        # Query kernel metadata from the loaded C++ graph and resolve function pointers
        num_kernels = runtime.core.wp_apic_get_num_kernels(native_graph)

        if not loaded_handles and num_kernels > 0:
            raise RuntimeError(
                f"No CPU modules found in {origin}, but the graph contains {num_kernels} kernel(s). "
                "Ensure the .wrp file and its _modules directory are intact."
            )
        for i in range(num_kernels):
            kernel_key = runtime.core.wp_apic_get_kernel_key(native_graph, i)
            if not kernel_key:
                continue
            module_hash = runtime.core.wp_apic_get_kernel_module_hash(native_graph, i)
            module_binary_filename = runtime.core.wp_apic_get_kernel_module_binary_filename(native_graph, i)
            forward_name = runtime.core.wp_apic_get_kernel_forward_name(native_graph, i)
            backward_name = runtime.core.wp_apic_get_kernel_backward_name(native_graph, i)

            if not forward_name:
                continue

            # Prefer the object file recorded for this kernel's module. Fall back
            # to scanning all handles for compatibility with older metadata.
            handles = None
            if module_binary_filename:
                handle = loaded_handles.get(module_binary_filename.decode("utf-8"))
                if handle:
                    handles = (handle,)
            if handles is None:
                handles = loaded_handles.values()

            forward_fn = 0
            backward_fn = 0
            for handle in handles:
                fwd = runtime.llvm.wp_lookup(handle.encode("utf-8"), forward_name)
                if fwd:
                    forward_fn = fwd
                    if backward_name:
                        backward_fn = runtime.llvm.wp_lookup(handle.encode("utf-8"), backward_name)
                    break

            if not forward_fn:
                kernel_name = kernel_key.decode("utf-8")
                module_name = module_binary_filename.decode("utf-8") if module_binary_filename else "<unknown>"
                raise RuntimeError(
                    f"Failed to resolve CPU kernel '{kernel_name}' from module '{module_name}' in {origin}"
                )

            runtime.core.wp_apic_register_loaded_cpu_kernel(
                native_graph,
                kernel_key,
                module_hash,
                ctypes.c_void_p(forward_fn),
                ctypes.c_void_p(backward_fn) if backward_fn else None,
            )
    except BaseException:
        # Unload what was loaded so a failed load leaves no JIT state behind.
        for handle in loaded_handles.values():
            runtime.llvm.wp_unload_obj(handle.encode("utf-8"))
        raise

    return list(loaded_handles.values())


def _copy_caller_location() -> tuple[str, int] | tuple[None, None]:
    """Return the filename and line of the first stack frame outside ``warp._src``.

    Used to attribute ``verify_autograd_array_access`` warnings to the user's
    call site; returns ``(None, None)`` if no such frame exists.
    """
    callsite = get_warp_function_callsite()
    if callsite is not None:
        return callsite[:2]
    src_dir = os.path.dirname(__file__) + os.sep
    frame = sys._getframe(1)
    while frame is not None and frame.f_code.co_filename.startswith(src_dir):
        frame = frame.f_back
    if frame is None:
        return None, None
    return frame.f_code.co_filename, frame.f_lineno


def _apic_track_host_copy(apic_capture: APICapture, dest: warp.array, src: warp.array) -> None:
    """Register the operands of a copy between non-contiguous CPU arrays with a CPU graph capture.

    The capture records the copy as one operation that addresses the underlying array and
    the index arrays of each operand through the capture's memory regions, which keep them
    alive for replay. Operands that recording doesn't support yet raise before anything is
    registered.

    Args:
        apic_capture: The CPU graph capture that records the copy.
        dest: The destination, a contiguous or strided :class:`warp.array` or a :class:`warp.indexedarray`.
        src: The source, a contiguous or strided :class:`warp.array` or a :class:`warp.indexedarray`. At
            least one of the two operands is strided or indexed.

    Raises:
        NotImplementedError: If an operand is a Fabric array, has a negative stride, or has a
            non-contiguous index array, or if the capture is saveable (``apic=True``).
    """
    for arr in (dest, src):
        if isinstance(arr, (warp.fabricarray, warp.indexedfabricarray)):
            raise NotImplementedError(
                "CPU graph capture does not yet support wp.copy() to or from wp.fabricarray or "
                "wp.indexedfabricarray; copy the underlying contiguous arrays first or move the copy outside "
                "the capture."
            )
    operands = [(arr.data, arr.indices) if isinstance(arr, warp.indexedarray) else (arr, ()) for arr in (dest, src)]
    if any(stride < 0 for data, _ in operands for stride in data.strides):
        raise NotImplementedError(
            "CPU graph capture does not yet support wp.copy() between non-contiguous arrays with negative "
            "strides; move the copy outside the capture."
        )
    # Saving the record is not supported yet, and saving would snapshot the operands' regions, which
    # can reach past a strided view's memory.
    if apic_capture.apic_savable:
        raise NotImplementedError(
            "Saveable CPU graph capture (apic=True) does not yet support wp.copy() between non-contiguous "
            "arrays; use apic=False for a live-only graph or move the copy outside the capture."
        )
    # The record keeps only a region and an offset per index array, and copies read an index array as
    # adjacent int32 values, eagerly too, so a non-contiguous index array would select the wrong elements.
    # Saveable captures raise first, as a contiguous index array wouldn't make the copy saveable.
    if any(
        index_array is not None and not index_array.is_contiguous for _, indices in operands for index_array in indices
    ):
        raise NotImplementedError(
            "CPU graph capture does not yet support wp.copy() through a non-contiguous index array, such as a "
            "stepped or reversed view. Copies read index arrays as adjacent int32 values, so use a contiguous "
            "index array, for example indices.contiguous()."
        )
    for data, indices in operands:
        apic_capture.track_array(data)
        for index_array in indices:
            apic_capture.track_array(index_array)


@warp_function
def copy(
    dest: warp.array,
    src: warp.array,
    dest_offset: int = 0,
    src_offset: int = 0,
    count: int = 0,
    stream: Stream | None = None,
):
    """Copy array contents from `src` to `dest`.

    Args:
        dest: Destination array, must be at least as large as source buffer
        src: Source array
        dest_offset: Non-negative element offset in the destination array
        src_offset: Non-negative element offset in the source array
        count: Number of array elements to copy (must be non-negative; copies all elements if set to 0)
        stream: The stream on which to perform the copy

    The stream, if specified, can be from any device.  If the stream is omitted, then Warp selects a stream based on the following rules:
    (1) If the destination array is on a CUDA device, use the current stream on the destination device.
    (2) Otherwise, if the source array is on a CUDA device, use the current stream on the source device.

    If neither source nor destination are on a CUDA device, no stream is used for the copy.

    The source and destination arrays must have the same element size in bytes; a copy between arrays
    whose element sizes differ raises an error.

    When the source or destination is non-contiguous (e.g. a strided slice), ``dest_offset``, ``src_offset``, and
    ``count`` are only supported for one-dimensional arrays; using them with multi-dimensional non-contiguous,
    indexed, or Fabric arrays raises an error.
    """
    from warp._src.context import runtime  # noqa: PLC0415

    if not warp._src.types.is_array(src) or not warp._src.types.is_array(dest):
        raise RuntimeError("Copy source and destination must be arrays")

    # Validate the offsets and count before any pointer arithmetic or device work.
    # operator.index() accepts Python and NumPy integers and rejects non-integers
    # (e.g. floats), matching how launch extents are validated elsewhere.
    try:
        src_offset = operator.index(src_offset)
        dest_offset = operator.index(dest_offset)
        count = operator.index(count)
    except TypeError as e:
        raise RuntimeError("Copy src_offset, dest_offset, and count must be integers") from e

    if src_offset < 0:
        raise RuntimeError(f"Source offset must be non-negative, got {src_offset}")

    if dest_offset < 0:
        raise RuntimeError(f"Destination offset must be non-negative, got {dest_offset}")

    if count < 0:
        raise RuntimeError(f"Copy count must be non-negative, got {count}")

    # backwards compatibility, if count is zero then copy entire src array
    if count == 0:
        count = src.size

    if count == 0:
        return

    # figure out the stream for the copy
    if stream is None:
        if dest.device.is_cuda:
            stream = dest.device.stream
        elif src.device.is_cuda:
            stream = src.device.stream

    # APIC cannot reproduce a host-to-device (or peer) transfer into the captured
    # device on replay: wp_memcpy_h2d / wp_memcpy_p2p are not recorded into the byte
    # stream and the source is not retained, so a saved/replayed graph would leave the
    # destination uninitialized. Reject rather than silently corrupt. (Same-device D2D
    # is recorded; D2H is rejected separately below.)
    if (
        dest.device.is_cuda
        and src.device != dest.device
        and _get_apic_capture_for_device(dest.device, stream) is not None
    ):
        raise NotImplementedError(
            "APIC capture does not support host-to-device (or peer) copies into the "
            "captured device during capture (e.g. wp.array(data=..., device='cuda') or "
            "wp.copy() from a host array): the transfer is not recorded and cannot be "
            "reproduced on replay. Allocate and initialize the array before the capture, "
            "or populate it with a recorded kernel or fill_()."
        )

    # APIC cannot yet round-trip a device-to-host copy: wp_memcpy_d2h is not recorded
    # into the byte stream, and the .wrp region model has no host-destination regions
    # (capture_load allocates every region with cudaMalloc, and track_array ignores
    # arrays whose device differs from the capture device). Reject loudly so a saved
    # graph never silently omits the copy; full D2H support is a separate mixed
    # host/device region design.
    if src.device.is_cuda and dest.device.is_cpu and _get_apic_capture_for_device(src.device, stream) is not None:
        raise NotImplementedError(
            "APIC capture does not yet support device-to-host wp.copy() during capture "
            "(CUDA save/load has no host-destination region model yet); move the readback "
            "outside the captured region."
        )

    # A CPU graph capture records copies between CPU arrays only. A copy between a
    # non-contiguous CPU array and another device's array would need a staging copy
    # of the CPU array that the capture records instead of running it.
    if src.device != dest.device:
        for arr in (src, dest):
            if arr.device.is_cpu and not arr.is_contiguous and _get_apic_capture_for_device(arr.device) is not None:
                raise NotImplementedError(
                    "CPU graph capture does not yet support wp.copy() between a non-contiguous CPU array and an "
                    "array on another device; move the copy outside the capture."
                )

    # Copying between different devices requires contiguous arrays.  If the arrays
    # are not contiguous, we must use temporary staging buffers for the transfer.
    # TODO: We can skip the staging if device access is enabled.
    if src.device != dest.device:
        # If the source is not contiguous, make a contiguous copy on the source device.
        if not src.is_contiguous:
            # FIXME: We can't use a temporary CPU allocation during graph capture,
            # because launching the graph will crash after the allocation is
            # garbage-collected.
            if src.device.is_cpu and stream.is_capturing:
                raise RuntimeError("Failed to allocate a CPU staging buffer during graph capture")
            # This involves an allocation and a kernel launch, which must run on the source device.
            if src.device.is_cuda and stream != src.device.stream:
                src.device.stream.wait_stream(stream)
                src = src.contiguous()
                stream.wait_stream(src.device.stream)
            else:
                src = src.contiguous()

        # The source is now contiguous.  If the destination is not contiguous,
        # clone a contiguous copy on the destination device.
        if not dest.is_contiguous:
            # FIXME: We can't use a temporary CPU allocation during graph capture,
            # because launching the graph will crash after the allocation is
            # garbage-collected.
            if dest.device.is_cpu and stream.is_capturing:
                raise RuntimeError("Failed to allocate a CPU staging buffer during graph capture")
            # The allocation must run on the destination device
            if dest.device.is_cuda and stream != dest.device.stream:
                dest.device.stream.wait_stream(stream)
                tmp = empty_like(src, device=dest.device)
                stream.wait_stream(dest.device.stream)
            else:
                tmp = empty_like(src, device=dest.device)
            # Run the copy on the stream given by the caller
            copy(tmp, src, stream=stream)
            src = tmp

    if src.is_contiguous and dest.is_contiguous:
        if warp._src.types.type_size_in_bytes(src.dtype) != warp._src.types.type_size_in_bytes(dest.dtype):
            raise RuntimeError(
                "Incompatible array data types: "
                f"destination dtype={warp._src.types.type_repr(dest.dtype)}, "
                f"source dtype={warp._src.types.type_repr(src.dtype)}"
            )

        bytes_to_copy = count * warp._src.types.type_size_in_bytes(src.dtype)

        src_size_in_bytes = src.size * warp._src.types.type_size_in_bytes(src.dtype)
        dst_size_in_bytes = dest.size * warp._src.types.type_size_in_bytes(dest.dtype)

        src_offset_in_bytes = src_offset * warp._src.types.type_size_in_bytes(src.dtype)
        dst_offset_in_bytes = dest_offset * warp._src.types.type_size_in_bytes(dest.dtype)

        src_ptr = src.ptr + src_offset_in_bytes
        dst_ptr = dest.ptr + dst_offset_in_bytes

        if src_offset_in_bytes + bytes_to_copy > src_size_in_bytes:
            raise RuntimeError(
                f"Trying to copy source buffer with size ({bytes_to_copy}) from offset ({src_offset_in_bytes}) is larger than source size ({src_size_in_bytes})"
            )

        if dst_offset_in_bytes + bytes_to_copy > dst_size_in_bytes:
            raise RuntimeError(
                f"Trying to copy source buffer with size ({bytes_to_copy}) to offset ({dst_offset_in_bytes}) is larger than destination size ({dst_size_in_bytes})"
            )

        # Track arrays for APIC recording (so C++ hooks can resolve pointers to region IDs)
        if runtime._apic_capture is not None:
            runtime._apic_capture.track_array(src)
            runtime._apic_capture.track_array(dest)

        if dest.device.is_cuda:
            if src.device.is_cuda:
                if src.device == dest.device:
                    result = runtime.core.wp_memcpy_d2d(
                        dest.device.context, dst_ptr, src_ptr, bytes_to_copy, stream.cuda_stream
                    )
                else:
                    result = runtime.core.wp_memcpy_p2p(
                        dest.device.context, dst_ptr, src.device.context, src_ptr, bytes_to_copy, stream.cuda_stream
                    )
                    # Order src.device.stream after the peer copy.  If src is a staging buffer
                    # created above via src.contiguous(), its Python reference dies when this
                    # function returns, triggering cudaFreeAsync on src.device's null stream.
                    # That free is only ordered against src.device's streams, not against the
                    # peer DMA pending on `stream` (the dest device's stream), so without this
                    # barrier the src mempool can recycle the buffer while the DMA is still
                    # reading it.  The race is easiest to hit when P2P is not available, because
                    # cuMemcpyPeerAsync then stages through host memory and widens the window
                    # between enqueue and the device-side read.
                    if stream != src.device.stream:
                        src.device.stream.wait_stream(stream)
            else:
                result = runtime.core.wp_memcpy_h2d(
                    dest.device.context, dst_ptr, src_ptr, bytes_to_copy, stream.cuda_stream
                )
        else:
            if src.device.is_cuda:
                result = runtime.core.wp_memcpy_d2h(
                    src.device.context, dst_ptr, src_ptr, bytes_to_copy, stream.cuda_stream
                )
            else:
                result = runtime.core.wp_memcpy_h2h(dst_ptr, src_ptr, bytes_to_copy)

        if not result:
            raise RuntimeError(f"Warp copy error: {runtime.get_error_string()}")

    else:
        # handle non-contiguous arrays

        # Apply the element offsets and count by slicing into strided views.  The
        # contiguous path above handles them via flat pointer arithmetic, but the
        # native non-contiguous copy walks the full array shape and would
        # otherwise ignore them.  The test below is True whenever the copy does
        # not span the full extent of *both* arrays (note count has been
        # defaulted to src.size above); a full-array copy of equally-shaped arrays
        # leaves the historical behavior (and the gradient recursion) unchanged.
        src_nc = src
        dest_nc = dest
        if src_offset != 0 or dest_offset != 0 or count != src.size or count != dest.size:
            if not isinstance(src, warp.array) or not isinstance(dest, warp.array):
                raise RuntimeError(
                    "dest_offset, src_offset, and count are not supported when copying to/from "
                    "non-contiguous indexed or Fabric arrays"
                )
            if src.ndim != 1 or dest.ndim != 1:
                raise RuntimeError(
                    "dest_offset, src_offset, and count are only supported for 1-D non-contiguous arrays"
                )
            if src_offset + count > src.size:
                raise RuntimeError(
                    f"Trying to copy a range of {count} element(s) from source offset ({src_offset}) "
                    f"exceeds the source size ({src.size})"
                )
            if dest_offset + count > dest.size:
                raise RuntimeError(
                    f"Trying to copy a range of {count} element(s) to destination offset ({dest_offset}) "
                    f"exceeds the destination size ({dest.size})"
                )
            src_nc = src[src_offset : src_offset + count]
            dest_nc = dest[dest_offset : dest_offset + count]

        if src_nc.shape != dest_nc.shape:
            raise RuntimeError(
                f"Incompatible array shapes: destination shape={dest_nc.shape}, source shape={src_nc.shape}"
            )

        src_elem_size = warp._src.types.type_size_in_bytes(src_nc.dtype)
        dst_elem_size = warp._src.types.type_size_in_bytes(dest_nc.dtype)

        if src_elem_size != dst_elem_size:
            raise RuntimeError(
                "Incompatible array data types: "
                f"destination dtype={warp._src.types.type_repr(dest_nc.dtype)}, "
                f"source dtype={warp._src.types.type_repr(src_nc.dtype)}"
            )

        # can't copy to/from fabric arrays of arrays, because they are jagged arrays of arbitrary lengths
        # TODO?
        if (isinstance(src_nc, (warp.fabricarray, warp.indexedfabricarray)) and src_nc.ndim > 1) or (
            isinstance(dest_nc, (warp.fabricarray, warp.indexedfabricarray)) and dest_nc.ndim > 1
        ):
            raise RuntimeError("Copying to/from Fabric arrays of arrays is not supported")

        src_desc = src_nc.__ctype__()
        dst_desc = dest_nc.__ctype__()
        src_ptr = ctypes.pointer(src_desc)
        dst_ptr = ctypes.pointer(dst_desc)
        src_type = warp._src.types.array_type_id(src_nc)
        dst_type = warp._src.types.array_type_id(dest_nc)

        if dest.device.is_cuda:
            # The non-contiguous device copy path (wp_array_copy_device) launches copy
            # kernels but does not record into the APIC byte stream yet, so a saved graph
            # would silently drop it. Surface the limitation now instead of producing
            # wrong output at replay. The copy runs on the destination's current stream,
            # which first waits on ``stream`` when they differ, so it lands in the capture
            # if either stream is part of it.
            if _get_apic_capture_for_device(dest.device, stream) is not None or (
                stream != dest.device.stream and _get_apic_capture_for_device(dest.device) is not None
            ):
                raise NotImplementedError(
                    "APIC capture does not yet support wp.copy() between non-contiguous CUDA arrays "
                    "(strided / indexed / fabric); copy the underlying contiguous arrays first or "
                    "move the copy outside the capture."
                )
            # This work involves a kernel launch, so it must run on the destination device.
            # If the copy stream is different, we need to synchronize it.
            if stream == dest.device.stream:
                result = runtime.core.wp_array_copy_device(
                    dest.device.context, dst_ptr, src_ptr, dst_type, src_type, src_elem_size
                )
            else:
                dest.device.stream.wait_stream(stream)
                result = runtime.core.wp_array_copy_device(
                    dest.device.context, dst_ptr, src_ptr, dst_type, src_type, src_elem_size
                )
                stream.wait_stream(dest.device.stream)
        else:
            # During a CPU graph capture, the native copy records an array-copy operation
            # instead of copying.
            apic_capture = _get_apic_capture_for_device(dest.device)
            if apic_capture is not None:
                _apic_track_host_copy(apic_capture, dest_nc, src_nc)
            result = runtime.core.wp_array_copy_host(dst_ptr, src_ptr, dst_type, src_type, src_elem_size)

        if not result:
            raise RuntimeError(f"Warp copy error: {runtime.get_error_string()}")

    # copy gradient, if needed
    if hasattr(src, "grad") and src.grad is not None and hasattr(dest, "grad") and dest.grad is not None:
        copy(dest.grad, src.grad, dest_offset=dest_offset, src_offset=src_offset, count=count, stream=stream)

        if runtime.tape:
            runtime.tape.record_func(
                backward=lambda: adj_copy(
                    dest.grad,
                    src.grad,
                    dest_offset=dest_offset,
                    src_offset=src_offset,
                    count=count,
                    stream=stream,
                    # resolved at backward time so later changes to the flag are honored
                    dest_retain_grad=dest.retain_grad,
                ),
                arrays=[dest, src],
            )
            if warp.config.verify_autograd_array_access:
                if dest._is_read:
                    # only pay for the stack walk when a warning will fire
                    filename, lineno = _copy_caller_location()
                    if filename is not None:
                        dest.mark_write(operation="an array copy", filename=filename, lineno=lineno)
                    else:
                        dest.mark_write()
                src.mark_read()


def _address_ranges_overlap(a: warp.array, b: warp.array) -> bool:
    """Return whether the byte extents of two array views may overlap.

    Conservative: views that interleave without actually colliding, and views
    with non-positive strides (broadcast or reversed), are reported as
    overlapping so they route to the byte-copy adjoint.
    """
    if not all(all(stride > 0 for stride in arr.strides) for arr in (a, b)):
        return True

    def byte_range(arr):
        """Return the half-open byte interval spanned by the view."""
        last = sum((s - 1) * st for s, st in zip(arr.shape, arr.strides, strict=True))
        return arr.ptr, arr.ptr + last + warp._src.types.type_size_in_bytes(arr.dtype)

    a_lo, a_hi = byte_range(a)
    b_lo, b_hi = byte_range(b)
    return a_lo < b_hi and b_lo < a_hi


def _launch_adj_copy_add(a: warp.array, b: warp.array):
    """Add ``b`` elementwise into ``a`` using ``wp.map()``'s generated-kernel cache.

    Launched explicitly so the launch is never recorded onto an active tape
    (a nested backward pass must not append operations to an outer tape).
    """
    from warp._src.utils import map as _map  # noqa: PLC0415 (utils imports context at module level)

    add_kernel = _map(warp.add, a, b, out=a, return_kernel=True)
    launch(add_kernel, dim=a.shape, inputs=[a, b], outputs=[a], device=a.device, record_tape=False)


def _copy_adjoint_dtypes_addable(adj_src: warp.array, adj_dest: warp.array) -> bool:
    """Return whether the copied adjoints can be accumulated elementwise.

    Args:
        adj_src: Source array adjoint.
        adj_dest: Destination array adjoint.

    Returns:
        Whether the adjoints have matching non-boolean value dtypes supported by
        ``wp.add``.
    """
    return (
        # addable value dtypes only; wp.add has no overloads for bool scalars/composites
        warp._src.types.type_is_value(adj_src.dtype)
        and warp._src.types.type_scalar_type(adj_src.dtype) not in (bool, warp._src.types.bool)
        # types_equal, not identity: vector dtypes are not interned across spellings
        and warp._src.types.types_equal(adj_src.dtype, adj_dest.dtype)
    )


def _adj_copy_fallback_reason(
    adj_dest: warp.array,
    adj_src: warp.array,
    stream: Stream | None,
    regions: tuple[warp.array, warp.array] | None,
) -> str:
    """Return the user-facing reason a copy adjoint is not fully tracked.

    Args:
        adj_dest: Destination array adjoint.
        adj_src: Source array adjoint.
        stream: Stream recorded for the forward copy.
        regions: Resolved source and destination gradient regions, if available.

    Returns:
        A short copy-pattern description for warning text.
    """
    if not _copy_adjoint_dtypes_addable(adj_src, adj_dest):
        return "copy between unsupported gradient dtypes"

    if adj_src.device != adj_dest.device:
        if adj_src.device.is_cuda and adj_dest.device.is_cuda:
            return "CUDA peer copy"
        if regions is not None and any(not region.is_contiguous for region in regions):
            return "non-contiguous CPU/CUDA copy"
        if stream is not None:
            cuda_device = None
            if adj_src.device.is_cpu and adj_dest.device.is_cuda:
                cuda_device = adj_dest.device
            elif adj_src.device.is_cuda and adj_dest.device.is_cpu:
                cuda_device = adj_src.device
            if cuda_device is not None and stream.device != cuda_device:
                return "CPU/CUDA copy recorded on a stream from another device"
        return "cross-device copy"

    if regions is None:
        return "copy with unsupported view or offset layout"
    if any(not region.is_contiguous for region in regions):
        return "non-contiguous copy"
    if stream is not None and stream.device != adj_src.device:
        return "copy recorded on a stream from another device"
    if _address_ranges_overlap(*regions):
        return "overlapping copy"
    return "unsupported copy"


def _warn_adj_copy_fallback(reason: str):
    """Warn once when a recorded copy adjoint is not fully tracked."""
    log_warning(
        f"A tape-recorded wp.copy() encountered a copy pattern whose gradients cannot yet be fully tracked "
        f"({reason}). "
        "The backward pass may overwrite existing source gradients or fail to clear gradients from "
        "overwritten destination values.",
        category=UserWarning,
        stacklevel=5,
        once=True,
    )


def _resolve_adj_copy_windows(adj_src: warp.array, adj_dest: warp.array, dest_offset: int, src_offset: int, count: int):
    """Resolve the copied window on each adjoint as a pair of views, or ``None``.

    The adjoint kernel indexes logically, so strided views work directly; ``copy()``
    constrains the possible windows to what the views can express: flat element
    offsets on contiguous arrays, logical element offsets on 1D arrays, and
    full-array copies only when a multi-dimensional array is non-contiguous.
    """
    if adj_src.is_contiguous and adj_dest.is_contiguous:
        return (
            adj_src.flatten()[src_offset : src_offset + count],
            adj_dest.flatten()[dest_offset : dest_offset + count],
        )
    if adj_src.ndim == 1 and adj_dest.ndim == 1:
        return adj_src[src_offset : src_offset + count], adj_dest[dest_offset : dest_offset + count]
    if adj_src.shape == adj_dest.shape:
        return adj_src, adj_dest
    return None


def _adj_copy_add_cross_device_cpu_cuda(
    src_region: warp.array,
    dest_region: warp.array,
    stream: Stream | None,
    dest_retain_grad: bool,
):
    """Accumulate a CPU/CUDA copy adjoint through a source-device temporary.

    Args:
        src_region: Source-gradient region that receives the accumulated adjoint.
        dest_region: Destination-gradient region that provides the incoming adjoint.
        stream: CUDA stream recorded for the forward copy, or ``None`` to use
            the copy's CUDA endpoint stream.
        dest_retain_grad: Whether to preserve ``dest_region`` after propagation.
    """
    if stream is None:
        copy_stream = src_region.device.stream if src_region.device.is_cuda else dest_region.device.stream
    else:
        copy_stream = stream

    if copy_stream.is_capturing:
        raise RuntimeError("Cannot run CPU/CUDA wp.copy() adjoints during CUDA graph capture")

    incoming = empty_like(src_region, requires_grad=False)

    # If the recorded copy stream is not the device's current stream, make it wait
    # for any gradient producers already queued on the current stream before
    # extracting the destination adjoint.
    scope_stream = copy_stream if copy_stream is not copy_stream.device.stream else None
    with warp.ScopedStream(scope_stream, sync_enter=True, sync_exit=False):
        copy(incoming, dest_region, stream=copy_stream)

    # Host/device transfers cannot be composed with a CPU add by CUDA events, and
    # CPU destination gradients must not be zeroed while an H2D read is pending.
    synchronize_stream(copy_stream)

    _launch_adj_copy_add(src_region, incoming)

    if not dest_retain_grad:
        dest_region.zero_()


def adj_copy(
    adj_dest: warp.array,
    adj_src: warp.array,
    dest_offset: int,
    src_offset: int,
    count: int,
    stream: Stream = None,
    dest_retain_grad: bool = False,
):
    """Copy adjoint operation for wp.copy() calls on the tape.

    For non-overlapping same-device copies and contiguous CPU/CUDA copies of
    addable numeric matching dtypes whose recorded stream (if any) belongs to the
    copy's CUDA endpoint, the adjoint accumulates the destination region's
    adjoint into the source region's adjoint (the source may have other consumers
    whose contributions land first in the reverse pass and must not be
    overwritten) and then consumes (zeroes) the destination region, matching
    kernel-adjoint final-write-wins semantics; destinations with
    ``retain_grad=True`` keep their gradient. CPU/CUDA copy adjoints are not
    CUDA-graph-capturable.

    All other copies — CUDA peer copies, non-contiguous CPU/CUDA copies,
    struct/boolean or reinterpreting dtypes, overlapping same-device regions, or
    streams from another device — keep the previous byte-copy adjoint (overwrite
    the source region's adjoint, no consumption).

    Args:
        adj_dest: Destination array adjoint
        adj_src: Source array adjoint
        dest_offset: Element offset of the copied region in the destination array
        src_offset: Element offset of the copied region in the source array
        count: Number of elements the forward copy transferred; a zero count is a
          no-op (the recording call site resolves copy()'s full-copy default before
          recording)
        stream: The stream on which the copy was performed in the forward pass
        dest_retain_grad: Whether the destination array retains its gradient
          (``retain_grad=True``), which skips zeroing the destination gradient after
          propagation on the accumulation path
    """
    if adj_src.size == 0 or count == 0:
        return

    if (
        adj_src.device == adj_dest.device
        and (stream is None or stream.device == adj_src.device)
        and _copy_adjoint_dtypes_addable(adj_src, adj_dest)
    ):
        regions = _resolve_adj_copy_windows(adj_src, adj_dest, dest_offset, src_offset, count)
        if regions is not None and not _address_ranges_overlap(*regions):
            src_region, dest_region = regions
            # ScopedStream events order the add and the zeroing against the rest of
            # the backward pass when the copy was recorded on a non-current stream
            scope_stream = stream if stream is not None and stream is not adj_src.device.stream else None
            with warp.ScopedStream(scope_stream, sync_enter=True, sync_exit=True):
                _launch_adj_copy_add(src_region, dest_region)
                if not dest_retain_grad:
                    dest_region.zero_()
            return

    if adj_src.device != adj_dest.device and _copy_adjoint_dtypes_addable(adj_src, adj_dest):
        cuda_device = None
        if adj_src.device.is_cpu and adj_dest.device.is_cuda:
            cuda_device = adj_dest.device
        elif adj_src.device.is_cuda and adj_dest.device.is_cpu:
            cuda_device = adj_src.device

        if cuda_device is not None and (stream is None or stream.device == cuda_device):
            regions = _resolve_adj_copy_windows(adj_src, adj_dest, dest_offset, src_offset, count)
            if regions is not None and all(region.is_contiguous for region in regions):
                src_region, dest_region = regions
                _adj_copy_add_cross_device_cpu_cuda(src_region, dest_region, stream, dest_retain_grad)
                return

    # offsets swapped relative to the forward call
    regions = _resolve_adj_copy_windows(adj_src, adj_dest, dest_offset, src_offset, count)
    _warn_adj_copy_fallback(_adj_copy_fallback_reason(adj_dest, adj_src, stream, regions))
    copy(adj_src, adj_dest, dest_offset=src_offset, src_offset=dest_offset, count=count, stream=stream)


def type_str(t, scalar_override=None):
    """Render ``t`` as a type annotation.

    Args:
        t: The type to render.
        scalar_override: When given, replaces the scalar type of a generic value
            or tile type, so a result type can be parameterized by a ``dtype``
            argument. Nested parameters are rendered unchanged.
    """
    if t is None:
        return "None"
    elif t == Any:
        return "Any"
    elif warp._src.types.is_warp_function_annotation(t):
        return "Function"
    elif isinstance(t, int):
        return f"Literal[{t}]"
    elif isinstance(t, (list, tuple)):
        return "tuple[" + ", ".join(map(type_str, t)) + "]"
    elif warp._src.types.matches_array_class(t, warp.array):
        return f"Array[{type_str(t.dtype)}]"
    elif warp._src.types.matches_array_class(t, warp.indexedarray):
        return f"IndexedArray[{type_str(t.dtype)}]"
    elif warp._src.types.matches_array_class(t, warp.fabricarray):
        return f"FabricArray[{type_str(t.dtype)}]"
    elif warp._src.types.matches_array_class(t, warp.indexedfabricarray):
        return f"IndexedFabricArray[{type_str(t.dtype)}]"
    elif hasattr(t, "_wp_generic_type_hint_"):
        generic_type = t._wp_generic_type_hint_

        # for concrete vec/mat types use the short name, unless the scalar is
        # being replaced, which the short name cannot express
        if t in warp._src.types.vector_types and scalar_override is None:
            return t.__name__

        scalar = scalar_override if scalar_override is not None else type_str(t._wp_scalar_type_)

        # for generic vector / matrix type use a Generic type hint (dtype-first order)
        if generic_type == warp._src.types.Vector:
            return f"Vector[{scalar}, {type_str(t._wp_type_params_[0])}]"
        elif generic_type == warp._src.types.Quaternion:
            return f"Quaternion[{scalar}]"
        elif generic_type == warp._src.types.Matrix:
            return f"Matrix[{scalar}, {type_str(t._wp_type_params_[0])}, {type_str(t._wp_type_params_[1])}]"
        elif generic_type == warp._src.types.Transformation:
            return f"Transformation[{scalar}]"

        raise TypeError("Invalid vector or matrix dimensions")
    elif get_origin(t) in (list, tuple):
        origin = get_origin(t)
        args = get_args(t)
        if args:
            args_repr = ", ".join(type_str(x) for x in args)
            return f"{origin.__name__}[{args_repr}]"
        else:
            return f"{origin.__name__}"
    elif t is Ellipsis:
        return "..."
    elif warp._src.types.is_tile(t):
        scalar = scalar_override if scalar_override is not None else type_str(t.dtype)
        return f"Tile[{scalar}, {type_str(t.shape)}]"
    elif warp._src.types.is_tile_stack(t):
        return f"TileStack[{type_str(t.dtype)}, {type_str(t.capacity)}]"
    elif warp._src.types.type_is_hash_grid_query(t):
        return t._wp_public_name_

    return t.__name__


def format_default_value(value) -> str:
    """Render a built-in's registered default value as Python source.

    Shared by the stub generator and the documentation configuration so that both
    display the value that :func:`Function.__call__` and the code generator
    actually substitute. A registered ``None`` is an internal omission sentinel,
    so it renders as ``...`` rather than implying that callers may pass ``None``.

    ``repr()`` alone is not sufficient: non-finite floats render as the bare names
    ``inf`` and ``nan``, which are unbound in a stub; type objects render as
    ``<class 'float'>``, which is not an expression; and Warp scalar instances need
    their concrete type constructor.

    Args:
        value: A value taken from :attr:`Function.defaults`.

    Returns:
        A stub default expression. Concrete values evaluate in the stub's
        namespace; the omission sentinel renders as ``...``.
    """
    if value is None:
        return "..."

    if isinstance(value, (bool, int)):
        # ``bool`` is a subclass of ``int``; ``repr()`` is exact for both.
        return repr(value)

    if isinstance(value, str):
        # Match the repository's double-quote style, falling back to ``repr()``
        # for the escapes it handles correctly.
        if '"' not in value and "\\" not in value and value.isprintable():
            return f'"{value}"'
        return repr(value)

    if isinstance(value, type):
        try:
            return type_str(value)
        except Exception as e:
            raise TypeError(f"Cannot render default type {value!r}") from e

    if type(value) in warp._src.types.scalar_and_bool_types:
        return f"{type(value).__name__}({format_default_value(value.value)})"

    if isinstance(value, float):
        if math.isnan(value):
            return 'float("nan")'
        if math.isinf(value):
            return 'float("inf")' if value > 0.0 else 'float("-inf")'
        return repr(value)

    raise TypeError(f"Cannot render default value {value!r}")


def ctype_ret_str(t):
    try:
        return get_builtin_type(t).__name__
    except RuntimeError:
        # Composite types without a named alias, such as `bfloat16` quaternions, are spelled with
        # the native template they instantiate, the way code generation already spells them. Doing
        # it here by hand would drop the length or the shape the template also carries.
        return warp._src.codegen.Var.dtype_to_ctype(t)


def get_template_scalar_param(f: Function) -> str | None:
    """Return the parameter naming the scalar type to instantiate the native function with.

    The native function of a built-in is a template, and its scalar type normally comes from the
    runtime arguments the exported signature carries. When ``export_func`` leaves that signature
    empty, nothing implies it, so a parameter has to name it: ``wp.quat_identity(dtype=wp.float64)``
    passes no value, only a type. Such a parameter is spelled as a template argument in the
    generated header and mangled into the symbol name, one symbol per scalar type it accepts.

    This is the export layer's counterpart to the ``template_args`` that a ``dispatch_func`` hands
    to code generation, which is where kernels have always taken the same type from.
    """
    if not f.export or f.export_func is None or f.export_func(f.input_types):
        return None

    params = tuple(f.input_types)
    if not params:
        return None

    # Exporting a built-in instantiates its native function ahead of time, once per combination of
    # the parameters left compile-time, so a single one naming a scalar type is the only shape with
    # few enough of them. A built-in taking a length or a shape has no such bound, which is why
    # `wp.vector()` and `wp.zeros()` are registered with `export=False`.
    if len(params) != 1 or not warp._src.types.type_is_generic_scalar(f.input_types[params[0]]):
        raise RuntimeError(
            f"Built-in '{f.key}' exports no runtime argument but takes {', '.join(params)}. Give it a single "
            "parameter naming a scalar type, or register it with `export=False`."
        )

    return params[0]


def get_template_scalars(f: Function) -> tuple[type, ...]:
    """Return the scalar types a built-in's template scalar parameter accepts."""
    generic_type = f.input_types[f.template_scalar_param]
    if generic_type is warp._src.types.Float:
        return warp._src.types.float_types
    if generic_type is warp._src.types.Int:
        return warp._src.types.int_types

    return warp._src.types.scalar_types


def get_export_args(f: Function) -> Mapping[str, type]:
    """Return the runtime arguments passed to a built-in's native function, not its template signature."""
    if f.export_func is not None:
        return f.export_func(f.input_types)

    return f.input_types


def get_export_value_type(f: Function, func_args: Mapping[str, type], scalar: type | None = None) -> Any:
    """Return the result type of a built-in's native function for the given runtime arguments."""
    # todo: construct a default value for each of the functions args
    # so we can generate the return type for overloaded functions
    if scalar is None:
        return f.value_func(func_args, None)

    return f.value_func({**func_args, f.template_scalar_param: scalar}, None)


def is_exportable_value_type(value_type: Any) -> bool:
    """Return whether a native function can return a value of this type to Python."""
    if value_type is None or (isinstance(value_type, tuple) and len(value_type) > 1):
        return True

    try:
        ctype_ret_str(value_type)
    except Exception:
        return False

    return True


def resolve_exported_function_sig(f, scalar=None):
    if not f.export or f.generic:
        return None

    # only export simple types that don't use arrays or templated types
    if not f.is_simple():
        return None

    func_args = get_export_args(f)
    return_type = get_export_value_type(f, func_args, scalar)
    if not is_exportable_value_type(return_type):
        return None

    return (func_args, return_type)


def export_stubs(file):  # pragma: no cover
    """Generate stub file for auto-complete of builtin functions."""
    # =========================================================================
    # Step 1: Parse __init__.py to identify Python API imports and conflicts
    # =========================================================================
    # Use warp_home (defined at module level) for robust path resolution
    init_path = os.path.join(warp_home, "__init__.py")
    with open(init_path, encoding="utf-8") as f:
        init_content = f.read()

    tree = ast.parse(init_content)

    # Collect all imports: symbol_name -> (module_path, original_name, is_relative)
    python_api_imports: dict[str, tuple[str, str, bool]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            is_relative = node.level > 0
            for alias in node.names:
                if alias.name == "*":
                    # Expand wildcard imports to get actual symbol names
                    try:
                        if is_relative:
                            full_module = "warp" + ("." + module if module else "")
                        else:
                            full_module = module
                        mod = importlib.import_module(full_module)
                        # Use __all__ if defined, otherwise public names
                        names = getattr(mod, "__all__", [n for n in dir(mod) if not n.startswith("_")])
                        for sym_name in names:
                            python_api_imports[sym_name] = (module, sym_name, is_relative)
                    except ImportError:
                        pass
                else:
                    name = alias.asname if alias.asname else alias.name
                    original = alias.name
                    python_api_imports[name] = (module, original, is_relative)

    # Identify conflicts: symbols in both Python API and kernel builtins
    conflicts = set(python_api_imports.keys()) & set(builtin_functions.keys())

    # Cache Python API objects for conflicting symbols (avoids duplicate imports)
    python_api_objects: dict[str, Any] = {}
    for name in conflicts:
        module_path, original_name, is_relative = python_api_imports[name]
        try:
            if is_relative:
                # Relative import from warp/__init__.py
                # e.g., "from . import config" -> import warp, getattr(warp, "config")
                abs_module = "warp" + ("." + module_path if module_path else "")
                mod = importlib.import_module(abs_module)
            else:
                mod = importlib.import_module(module_path)
            python_api_objects[name] = getattr(mod, original_name, None)
        except (ImportError, AttributeError):
            python_api_objects[name] = None

    # Scalar type names (re-export always sufficient)
    scalar_type_names = {t.__name__ for t in warp._src.types.scalar_and_bool_types}

    def is_codegen_internal_class(obj) -> bool:
        """Check if a class is primarily for internal code generation.

        Classes with callable ctype() or cinit() methods are internal types
        used during code generation, not meant for direct Python runtime use.
        """
        if not inspect.isclass(obj):
            return False
        ctype_attr = getattr(obj, "ctype", None)
        cinit_attr = getattr(obj, "cinit", None)
        return callable(ctype_attr) or callable(cinit_attr)

    def prefers_builtin_stub(name: str) -> bool:
        """Check if kernel builtin stubs should be preferred over Python API re-export.

        Returns True for symbols where:
        - Python API is a class (not a function) that's not a scalar type
        - All kernel builtin overloads have export=False (kernel-only)
        - Either the class is for internal code generation (e.g., tile),
          or multiple overloads exist (constructor pattern, e.g., spatial_vector)
        """
        obj = python_api_objects.get(name)
        if not inspect.isclass(obj) or name in scalar_type_names:
            return False

        builtin = builtin_functions.get(name)
        if builtin is None or not hasattr(builtin, "overloads"):
            return False

        # All overloads must be kernel-only (not exported to Python runtime)
        if not all(not overload.export for overload in builtin.overloads):
            return False

        # Prefer builtin if it's a codegen-internal class or has multiple constructor overloads
        return is_codegen_internal_class(obj) or len(builtin.overloads) > 1

    prefer_builtin = {name for name in conflicts if prefers_builtin_stub(name)}

    def needs_merged_stubs(name: str) -> bool:
        """Check if symbol needs merged @overload stubs (Python + kernel signatures)."""
        obj = python_api_objects.get(name)
        if obj is None or inspect.isclass(obj) or name in scalar_type_names:
            return False

        builtin = builtin_functions.get(name)
        if builtin is None or builtin.hidden:
            return False

        # Compare parameter counts
        try:
            sig = inspect.signature(obj)
            py_count = sum(
                1
                for p in sig.parameters.values()
                if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            )
        except (ValueError, TypeError):
            return False

        kernel_count = len(builtin.input_types or {})
        return abs(py_count - kernel_count) > 1

    # Categorize conflicts
    function_conflicts = {name for name in conflicts if needs_merged_stubs(name)}
    reexport_only = conflicts - function_conflicts - prefer_builtin

    # =========================================================================
    # Step 2: Write header
    # =========================================================================
    print(
        """# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
""",
        file=file,
    )
    print(
        "# Autogenerated file, do not edit, this file provides stubs for builtins autocomplete in VSCode, PyCharm, etc",
        file=file,
    )
    print("", file=file)
    print("import builtins as _builtins", file=file)
    print("from collections.abc import Callable, Sequence", file=file)
    print("from typing import Any, Generic, Literal, TypeVar", file=file)
    print("from typing import overload as over", file=file)
    print(file=file)
    print("from warp._src.types import Float as Float", file=file)
    print("from warp._src.types import Int as Int", file=file)
    print("from warp._src.types import Scalar as Scalar", file=file)

    # =========================================================================
    # Step 2b: Pre-classify __init__.py lines into imports vs. other content
    # =========================================================================
    # Pattern to match: "from module import name as name" or "from module import name"
    import_pattern = re.compile(r"from\s+(\S+)\s+import\s+(\w+)(?:\s+as\s+(\w+))?")

    # Types that will have class stubs generated below (skip their imports to avoid duplicates).
    # Uses vector_types from warp._src.types, excluding spatial types which don't get class stubs.
    class_stub_types = {t.__name__ for t in warp._src.types.vector_types if not t.__name__.startswith("spatial_")}

    # Type aliases already imported in the header (skip to avoid duplicates) or undesired
    skip_imported_types = {"Int", "Float", "Scalar", "_register_module_source"}

    init_lines = init_content.split("\n")
    init_import_lines = []
    init_other_lines = []

    skip_runtime_dunder_getattr = False
    for line in init_lines:
        if skip_runtime_dunder_getattr:
            if line and not line[0].isspace():
                skip_runtime_dunder_getattr = False
            else:
                continue

        if line.startswith("#"):
            continue  # Skip comment lines from __init__.py

        if line.startswith("def __getattr__("):
            skip_runtime_dunder_getattr = True
            continue

        if line.startswith("_register_module_source("):
            continue

        # Check if this line is a top-level import statement (no leading whitespace).
        # Indented imports inside function bodies (e.g., in __getattr__) are not top-level imports.
        is_top_level = not line or not line[0].isspace()
        is_import = is_top_level and (import_pattern.search(line) or line.startswith("import ") or "import *" in line)

        if is_import:
            import_line = line
            match = import_pattern.search(line)
            if match:
                original_name = match.group(2)
                alias_name = match.group(3) if match.group(3) else original_name
                if alias_name in function_conflicts:
                    # Skip this import - we'll generate merged stubs later
                    init_other_lines.append(f"# Skipped: {line.strip()} (merged stubs generated below)")
                    continue
                if alias_name in prefer_builtin:
                    # Skip this import - kernel builtin stubs are preferred
                    init_other_lines.append(f"# Skipped: {line.strip()} (kernel builtin stubs preferred)")
                    continue
                if alias_name in class_stub_types:
                    # Skip this import - class stubs are generated below
                    continue
                if alias_name in skip_imported_types:
                    # Skip this import - already imported in header for generic class definitions or undesired
                    continue
            init_import_lines.append(import_line)
        else:
            init_other_lines.append(line)

    # Emit __init__.py import lines right after the header imports (before TypeVars/class stubs)
    # so that all module-level imports appear at the top of the stub file (avoids E402).
    print(file=file)
    for line in init_import_lines:
        print(line, file=file)

    # =========================================================================
    # Step 2c/2d: TypeVar declarations and Generic class stubs
    # =========================================================================
    # type hints, these need to be mirrored into the stubs file
    print('Length = TypeVar("Length", bound=int)', file=file)
    print('Rows = TypeVar("Rows", bound=int)', file=file)
    print('Cols = TypeVar("Cols", bound=int)', file=file)
    print('DType = TypeVar("DType")', file=file)
    # A ``dtype`` argument names a type, and must not share a TypeVar with the
    # value parameters it accompanies, or passing both would report a conflict.
    for _tv, _declared in (("DTypeFloat", warp._src.types.Float), ("DTypeScalar", warp._src.types.Scalar)):
        _constraints = ", ".join(t.__name__ for t in _declared.__constraints__)
        print(f'{_tv} = TypeVar("{_tv}", {_constraints})', file=file)
    # NDim uses PEP 696 default so type checkers accept both array[dtype] and array[dtype, ndim]
    print('NDim = TypeVar("NDim", bound=int, default=int)', file=file)
    print('Shape = TypeVar("Shape")', file=file)
    print('Capacity = TypeVar("Capacity", bound=int)', file=file)

    # Generic type stubs - must be proper class definitions, not type alias assignments.
    # Using "class Foo(Generic[...]): ..." syntax makes these valid types for Mypy.
    print("class Vector(Generic[Scalar, Length]): ...", file=file)
    print("class Matrix(Generic[Scalar, Rows, Cols]): ...", file=file)
    print("class Quaternion(Generic[Float]): ...", file=file)
    print("class Transformation(Generic[Float]): ...", file=file)
    print("class Array(Generic[DType, NDim]): ...", file=file)
    print("class FabricArray(Generic[DType, NDim]): ...", file=file)
    print("class IndexedFabricArray(Generic[DType, NDim]): ...", file=file)
    print("class Tile(Generic[DType, Shape]): ...", file=file)
    print("class TileStack(Generic[DType, Capacity]): ...", file=file)

    # =========================================================================
    # Step 3: Emit __init__.py non-import lines (docstring, __version__, __getattr__, etc.)
    # =========================================================================
    prev_blank = False
    for line in init_other_lines:
        if not line.strip():
            if prev_blank:
                continue
            prev_blank = True
        else:
            prev_blank = False
        print(line, file=file)

    print(file=file)

    # Line-length limit matching pyproject.toml [tool.ruff] line-length.
    _LINE_LENGTH = 120
    emitted_default_params = set()

    def _write_def(name, args, return_str, indent=""):
        """Write a def line, wrapping one-param-per-line if it exceeds _LINE_LENGTH."""
        args_str = ", ".join(args)
        line = f"{indent}def {name}({args_str}){return_str}:"
        if len(line) <= _LINE_LENGTH:
            print(line, file=file)
        else:
            inner = indent + "    "
            print(f"{indent}def {name}(", file=file)
            for arg in args:
                print(f"{inner}{arg},", file=file)
            print(f"{indent}){return_str}:", file=file)

    # Rewrite private codegen dispatch subtypes to their public parents in generated stubs.
    # These underscore-prefixed types are implementation details for Warp's internal type
    # dispatch and must not appear in the public API surface (__init__.pyi).
    from warp._src.types import (  # noqa: PLC0415
        BvhQuery,
        MeshQuery,
        _BvhQueryAabb,
        _BvhQueryCapsule,
        _BvhQueryRay,
        _BvhQuerySphere,
        _MeshQuerySphere,
    )

    # MeshQueryAABB is intentionally absent: it is a public concrete kind
    # (subclass of MeshQuery) and appears in stubs under its own name.
    _private_to_public = {
        _BvhQueryAabb: BvhQuery,
        _BvhQueryRay: BvhQuery,
        _BvhQueryCapsule: BvhQuery,
        _BvhQuerySphere: BvhQuery,
        _MeshQuerySphere: MeshQuery,
    }

    def get_return_type(f):
        """Return the result type a built-in reports when optional type arguments are omitted."""
        return_type = f.value_type
        if f.value_func:
            try:
                return_type = f.value_func(None, None)
            except Exception:
                pass  # Keep f.value_type as fallback
        if not isinstance(return_type, list):
            return_type = _private_to_public.get(return_type, return_type)
        return return_type

    def get_return_type_str(f):
        """Get the return type string for a builtin function."""
        return type_str(get_return_type(f))

    def dtype_typevar_name(constraint):
        """Return the stub TypeVar standing for a ``dtype`` parameter's type object."""
        if constraint is warp._src.types.Float:
            return "DTypeFloat"
        if constraint is warp._src.types.Scalar:
            return "DTypeScalar"
        return None

    # The Python literal type a built-in parameter also admits, keyed by the Warp
    # type that literal canonicalizes to -- exactly ``native_scalar_types``. Only
    # those parameters accept a literal; other concrete scalar parameters require
    # an explicit Warp value and stay narrow.
    python_scalar_names = {
        warp._src.types.type_to_warp(python_type): name
        for python_type, name in ((float, "float"), (int, "int"), (bool, "_builtins.bool"))
    }

    def constructor_scalar_family(t):
        """Return the Python literal type accepted by a value constructor.

        ``_cast_scalar_constant()`` casts a literal to the constructor's target
        precision, so a literal is accepted at any width.
        """
        types = warp._src.types
        if t in types.float_types:
            return python_scalar_names[types.float32]
        if t in types.int_types:
            return python_scalar_names[types.int32]
        if t is types.bool:
            return python_scalar_names[types.bool]
        return None

    def param_type_str(t):
        """Render a built-in parameter annotation.

        Only parameters are widened; ``type_str`` stays shared and unchanged so
        return types and the published documentation keep narrow annotations.
        """
        family = python_scalar_names.get(t)
        if family is None:
            return type_str(t)
        return f"{type_str(t)} | {family}"

    def constructor_param_type_str(t):
        """Render a value-constructor parameter that casts Python constants."""
        family = constructor_scalar_family(t)
        if family is None:
            return type_str(t)
        return f"{type_str(t)} | {family}"

    def typevar_default_family(t, value):
        """Return the Python type a constrained TypeVar must admit to carry ``value``.

        ``Float``, ``Int``, and ``Scalar`` are constrained TypeVars whose
        constraints already include the corresponding Python type, but a type
        checker still rejects a concrete default on a TypeVar-annotated
        parameter. Naming that constraint in the annotation makes the default
        expressible without accepting anything Warp does not already accept.
        """
        constraints = getattr(t, "__constraints__", ())
        value_type = type(value)
        if value_type not in constraints:
            return None
        # Warp's ``bool`` shadows the built-in inside the stub's namespace.
        return "_builtins.bool" if value_type is bool else value_type.__name__

    def format_params(f, annotations, omit_defaults=()):
        """Render a stub parameter list, appending each registered default value.

        Args:
            f: The built-in whose ``defaults`` supply the values.
            annotations: The rendered annotation per ``input_types`` key.
            omit_defaults: Parameter names whose registered defaults should not
                be emitted in this signature variant.

        Returns:
            The list of ``name: annotation`` entries, with ``= value`` appended
            wherever a default is registered.
        """
        params = []
        defaulted = False
        keyword_only = False
        for key, annotation in annotations.items():
            # ``input_types`` keeps the ``*``/``**`` prefix of a variadic
            # parameter, but ``defaults`` is keyed by the bare name.
            name = key.lstrip("*")

            if key.startswith("*"):
                if name in f.defaults:
                    raise RuntimeError(
                        f"Built-in '{f.key}' registers a default for the variadic parameter '{key}', "
                        "which cannot be expressed in a stub signature."
                    )
                params.append(f"{key}: {annotation}")
                # Everything after a variadic parameter is keyword-only, where a
                # required parameter may follow a defaulted one.
                keyword_only = True
                continue

            if name not in f.defaults or name in omit_defaults:
                if defaulted and not keyword_only:
                    if name not in omit_defaults:
                        raise RuntimeError(
                            f"Built-in '{f.key}' registers a default for a positional parameter preceding the "
                            f"required parameter '{key}', which cannot be expressed in a stub signature."
                        )
                    # This parameter's default is deliberately suppressed, so mark
                    # it keyword-only rather than leaving an unrepresentable order.
                    params.append("*")
                    keyword_only = True
                params.append(f"{key}: {annotation}")
                continue

            value = f.defaults[name]
            rendered = annotation
            if value is not None:
                family = typevar_default_family(f.input_types[key], value)
                if family is not None and family not in [x.strip() for x in annotation.split("|")]:
                    rendered = f"{annotation} | {family}"
            params.append(f"{key}: {rendered} = {format_default_value(value)}")
            emitted_default_params.add((f.key, name))
            defaulted = True

        return params

    def format_param_variants(f, annotations, omit_defaults=()):
        """Render variants that preserve positional calls when defaults are omitted.

        Suppressing a positional parameter's default can leave it after another
        defaulted parameter, which Python syntax cannot express. The
        keyword-capable variant inserts ``*`` in that case. A second variant
        suppresses the preceding defaults too, preserving the runtime's fully
        positional call.

        Args:
            f: The built-in whose ``defaults`` supply the values.
            annotations: The rendered annotation per ``input_types`` key.
            omit_defaults: Parameter names whose registered defaults should not
                be emitted.

        Returns:
            One or two rendered parameter lists.
        """
        omit_defaults = set(omit_defaults)
        variants = []

        positional_keys = []
        for key in annotations:
            if key.startswith("*"):
                break
            positional_keys.append(key)

        last_omitted = max(
            (i for i, key in enumerate(positional_keys) if key.lstrip("*") in omit_defaults),
            default=None,
        )
        if last_omitted is not None:
            preceding_defaults = {
                key.lstrip("*") for key in positional_keys[:last_omitted] if key.lstrip("*") in f.defaults
            }
            positional_omissions = omit_defaults | preceding_defaults
            if positional_omissions != omit_defaults:
                variants.append(format_params(f, annotations, omit_defaults=positional_omissions))

        variants.append(format_params(f, annotations, omit_defaults=omit_defaults))
        return variants

    def write_stub(key, args, return_str, doc, use_overload):
        if use_overload:
            print("@over", file=file)
        _write_def(key, args, return_str)
        print(f'    """{doc.rstrip()}"""', file=file)
        print("    ...\n", file=file)

    def add_builtin_function_stub(f, use_overload=True, type_overrides=None):
        if f.hidden:  # or f.generic:
            return

        # A ``type_overrides`` entry is a union produced by
        # ``_merge_overloads_by_union``, which has already widened it.
        annotations = {
            k: (
                type_overrides[k]
                if type_overrides and k in type_overrides
                else param_type_str(_private_to_public.get(v, v))
            )
            for k, v in f.input_types.items()
        }
        return_type = get_return_type(f)

        # A ``dtype`` argument names a type and selects the result type, which a
        # single signature cannot express: omitting it yields the documented
        # result, while passing it parameterizes that result. Emit one overload
        # for each so both are typed correctly.
        dtype_typevar = dtype_typevar_name(f.input_types.get("dtype"))
        parameterized = type_str(return_type, scalar_override=dtype_typevar) if dtype_typevar else None
        if parameterized is not None and dtype_typevar not in parameterized:
            parameterized = None  # the result type has no scalar slot to parameterize

        if parameterized is None:
            write_stub(f.key, format_params(f, annotations), f" -> {type_str(return_type)}", f.doc, use_overload)
            return

        # The omitted case comes first, matching how the documented signature
        # reads; a call passing ``dtype`` falls through to the second overload.
        variants = []
        if "dtype" in f.defaults:
            omitted = {k: v for k, v in annotations.items() if k != "dtype"}
            variants.append((format_params(f, omitted), type_str(return_type)))
            # The overload pair is how the registered default is expressed.
            emitted_default_params.add((f.key, "dtype"))

        explicit = {**annotations, "dtype": f"type[{dtype_typevar}]"}
        variants.extend((args, parameterized) for args in format_param_variants(f, explicit, omit_defaults={"dtype"}))

        for args, rt_str in variants:
            write_stub(f.key, args, f" -> {rt_str}", f.doc, use_overload or len(variants) > 1)

    def add_merged_builtin_function_stub(overloads):
        """Generate a single stub with union return type for overloads with identical input_types.

        This is used for functions like wp.tid() where the return type depends on
        usage context (unpacking syntax) rather than input parameters, which type
        checkers cannot distinguish between.
        """
        first = overloads[0]

        # Warn if doc strings differ
        if not all(f.doc == first.doc for f in overloads):
            log_warning(
                f"Merging overloads for '{first.key}' with differing docstrings. "
                "Consider aligning docstrings for consistency.",
                stacklevel=3,
            )

        # Collect unique return types from all overloads (preserving order)
        seen = set()
        return_types = []
        for f in overloads:
            rt_str = get_return_type_str(f)
            if rt_str is not None and rt_str not in seen:
                seen.add(rt_str)
                return_types.append(rt_str)

        args = format_params(
            first,
            {k: param_type_str(_private_to_public.get(v, v)) for k, v in first.input_types.items()},
        )
        return_str = " -> " + " | ".join(return_types) if return_types else ""
        _write_def(first.key, args, return_str)
        print(f'    """{first.doc.rstrip()}"""', file=file)
        print("    ...\n", file=file)

    def add_vector_type_stub(cls, label):
        cls_name = cls.__name__
        # Component and fill-value parameters are widened; ``Sequence`` element
        # types stay narrow, so both renderings are needed here.
        scalar_type_name = constructor_param_type_str(cls._wp_scalar_type_)
        narrow_scalar_name = type_str(cls._wp_scalar_type_)

        print(f"class {cls_name}:", file=file)

        print("    @over", file=file)
        _write_def("__init__", ["self"], " -> None", indent="    ")
        print(f'        """Construct a zero-initialized {label}."""', file=file)
        print("        ...\n", file=file)

        print("    @over", file=file)
        _write_def("__init__", ["self", f"other: {cls_name}"], " -> None", indent="    ")
        print(f'        """Construct a {label} by copy."""', file=file)
        print("        ...\n", file=file)

        args = ["self"] + [f"{x}: {scalar_type_name}" for x in "xyzw"[: cls._length_]]
        print("    @over", file=file)
        _write_def("__init__", args, " -> None", indent="    ")
        print(f'        """Construct a {label} from its component values."""', file=file)
        print("        ...\n", file=file)

        print("    @over", file=file)
        _write_def("__init__", ["self", f"args: Sequence[{narrow_scalar_name}]"], " -> None", indent="    ")
        print(f'        """Construct a {label} from a sequence of values."""', file=file)
        print("        ...\n", file=file)

        print("    @over", file=file)
        _write_def("__init__", ["self", f"value: {scalar_type_name}"], " -> None", indent="    ")
        print(f'        """Construct a {label} filled with a value."""', file=file)
        print("        ...\n", file=file)

    def add_matrix_type_stub(cls, label):
        cls_name = cls.__name__
        # Component and fill-value parameters are widened; ``Sequence`` element
        # types stay narrow, so both renderings are needed here.
        scalar_type_name = constructor_param_type_str(cls._wp_scalar_type_)
        narrow_scalar_name = type_str(cls._wp_scalar_type_)
        scalar_short_name = warp._src.types.scalar_short_name(cls._wp_scalar_type_)

        print(f"class {cls_name}:", file=file)

        print("    @over", file=file)
        _write_def("__init__", ["self"], " -> None", indent="    ")
        print(f'        """Construct a zero-initialized {label}."""', file=file)
        print("        ...\n", file=file)

        print("    @over", file=file)
        _write_def("__init__", ["self", f"other: {cls_name}"], " -> None", indent="    ")
        print(f'        """Construct a {label} by copy."""', file=file)
        print("        ...\n", file=file)

        args = ["self"] + [f"m{i}{j}: {scalar_type_name}" for i in range(cls._shape_[0]) for j in range(cls._shape_[1])]
        print("    @over", file=file)
        _write_def("__init__", args, " -> None", indent="    ")
        print(f'        """Construct a {label} from its component values."""', file=file)
        print("        ...\n", file=file)

        args = ["self"] + [f"v{i}: vec{cls._shape_[0]}{scalar_short_name}" for i in range(cls._shape_[0])]
        print("    @over", file=file)
        _write_def("__init__", args, " -> None", indent="    ")
        print(f'        """Construct a {label} from its row vectors."""', file=file)
        print("        ...\n", file=file)

        print("    @over", file=file)
        _write_def("__init__", ["self", f"args: Sequence[{narrow_scalar_name}]"], " -> None", indent="    ")
        print(f'        """Construct a {label} from a sequence of values."""', file=file)
        print("        ...\n", file=file)

        print("    @over", file=file)
        _write_def("__init__", ["self", f"value: {scalar_type_name}"], " -> None", indent="    ")
        print(f'        """Construct a {label} filled with a value."""', file=file)
        print("        ...\n", file=file)

    def add_transform_type_stub(cls, label):
        cls_name = cls.__name__
        # Component and fill-value parameters are widened; ``Sequence`` element
        # types stay narrow, so both renderings are needed here.
        scalar_type_name = constructor_param_type_str(cls._wp_scalar_type_)
        narrow_scalar_name = type_str(cls._wp_scalar_type_)
        scalar_short_name = warp._src.types.scalar_short_name(cls._wp_scalar_type_)

        print(f"class {cls_name}:", file=file)

        print("    @over", file=file)
        _write_def("__init__", ["self"], " -> None", indent="    ")
        print(f'        """Construct a zero-initialized {label}."""', file=file)
        print("        ...\n", file=file)

        print("    @over", file=file)
        _write_def("__init__", ["self", f"other: {cls_name}"], " -> None", indent="    ")
        print(f'        """Construct a {label} by copy."""', file=file)
        print("        ...\n", file=file)

        print("    @over", file=file)
        _write_def(
            "__init__",
            ["self", f"p: vec3{scalar_short_name}", f"q: quat{scalar_short_name}"],
            " -> None",
            indent="    ",
        )
        print(f'        """Construct a {label} from its p and q components."""', file=file)
        print("        ...\n", file=file)

        args = [
            "self",
            *[f"p{x}: {scalar_type_name}" for x in "xyz"],
            *[f"q{x}: {scalar_type_name}" for x in "xyzw"],
        ]
        print("    @over", file=file)
        _write_def("__init__", args, " -> None", indent="    ")
        print(f'        """Construct a {label} from its component values."""', file=file)
        print("        ...\n", file=file)

        print("    @over", file=file)
        _write_def(
            "__init__",
            ["self", f"p: Sequence[{narrow_scalar_name}]", f"q: Sequence[{narrow_scalar_name}]"],
            " -> None",
            indent="    ",
        )
        print(f'        """Construct a {label} from two sequences of values."""', file=file)
        print("        ...\n", file=file)

        print("    @over", file=file)
        _write_def("__init__", ["self", f"value: {scalar_type_name}"], " -> None", indent="    ")
        print(f'        """Construct a {label} filled with a value."""', file=file)
        print("        ...\n", file=file)

    # Vector types.
    suffixes = ("h", "f", "d", "b", "ub", "s", "us", "i", "ui", "l", "ul")
    for length in (2, 3, 4):
        for suffix in suffixes:
            cls = getattr(warp._src.types, f"vec{length}{suffix}")
            add_vector_type_stub(cls, "vector")

    # Matrix types.
    suffixes = ("h", "f", "d")
    for length in (2, 3, 4):
        shape = f"{length}{length}"
        for suffix in suffixes:
            cls = getattr(warp._src.types, f"mat{shape}{suffix}")
            add_matrix_type_stub(cls, "matrix")

    # Quaternion types.
    suffixes = ("h", "f", "d")
    for suffix in suffixes:
        cls = getattr(warp._src.types, f"quat{suffix}")
        add_vector_type_stub(cls, "quaternion")

    # Transformation types.
    suffixes = ("h", "f", "d")
    for suffix in suffixes:
        cls = getattr(warp._src.types, f"transform{suffix}")
        add_transform_type_stub(cls, "transformation")

    # =========================================================================
    # Step 4: Generate merged stubs for function conflicts
    # =========================================================================
    def format_annotation(ann) -> str:
        """Format a type annotation for stubs, cleaning up module prefixes."""
        # Handle string annotations directly (PEP 563)
        if isinstance(ann, str):
            s = ann
        else:
            s = inspect.formatannotation(ann)
        # Clean up module prefixes
        s = s.replace("warp._src.types.", "").replace("warp._src.context.", "")
        s = s.replace("warp.", "").replace("typing.", "")
        # NoneType -> None
        s = s.replace("NoneType", "None")
        # Avoid shadowing warp's bool type
        s = re.sub(r"\bbool\b", "_builtins.bool", s)
        return s

    if function_conflicts:
        print("\n# " + "=" * 70, file=file)
        print("# Merged stubs for symbols with both Python API and kernel-scope versions", file=file)
        print("# " + "=" * 70 + "\n", file=file)

    for name in sorted(function_conflicts):
        python_func = python_api_objects[name]
        builtin = builtin_functions[name]

        # Python API overload
        try:
            sig = inspect.signature(python_func)
        except (ValueError, TypeError):
            sig = None
        if sig is not None:
            params = []
            for pname, param in sig.parameters.items():
                if param.kind == inspect.Parameter.VAR_POSITIONAL:
                    s = f"*{pname}"
                elif param.kind == inspect.Parameter.VAR_KEYWORD:
                    s = f"**{pname}"
                else:
                    s = pname
                if param.annotation is not inspect.Parameter.empty:
                    s += f": {format_annotation(param.annotation)}"
                if param.default is not inspect.Parameter.empty:
                    if isinstance(param.default, (type, str)):
                        default_str = format_annotation(param.default)
                    else:
                        default_str = repr(param.default)
                    s += f" = {default_str}"
                params.append(s)
            ret = ""
            if sig.return_annotation is not inspect.Parameter.empty:
                ret = f" -> {format_annotation(sig.return_annotation)}"
            doc = (python_func.__doc__ or "").strip().split("\n")[0] or "Python API version."
            print("@over", file=file)
            _write_def(name, params, ret)
            print(f'    """{doc}"""', file=file)
            print("    ...\n", file=file)

        # Kernel-scope overloads
        for f in getattr(builtin, "overloads", [builtin]):
            if not getattr(f, "hidden", False):
                add_builtin_function_stub(f)

    # =========================================================================
    # Step 5: Generate stubs for non-conflicting builtins
    # =========================================================================

    def _merge_overloads_by_union(overloads):
        """Merge overloads that differ in only one parameter into a Union type.

        When 3+ overloads share parameter names, return type, and all parameter
        types except at one position, they are collapsed into a single overload
        with a ``Union`` at that position.  This prevents mypy
        ``overload-cannot-match`` errors when ``--follow-imports=silent`` causes
        imported types to degenerate to ``Any``.

        Returns ``[(function, type_overrides_or_None), ...]``.
        """
        if len(overloads) < 2:
            return [(f, None) for f in overloads]

        # Group overloads by (param_names, return_type)
        groups = collections.defaultdict(list)
        for f in overloads:
            key = (tuple(f.input_types.keys()), get_return_type_str(f))
            groups[key].append(f)

        merged = set()  # ids of overloads consumed by a merge
        result = []

        for f in overloads:
            if id(f) in merged:
                continue

            key = (tuple(f.input_types.keys()), get_return_type_str(f))
            group = groups[key]

            if len(group) >= 3:
                # Find parameter positions where types differ (after public type rewriting)
                def _pub(t):
                    return type_str(_private_to_public.get(t, t))

                varying = [p for p in f.input_types if len({_pub(g.input_types[p]) for g in group}) > 1]
                if len(varying) == 1:
                    vp = varying[0]
                    # Widen from every contributing type object: a merged union
                    # may mix scalar families, so the Python counterpart of each
                    # is appended once, after the Warp members.
                    members = list(dict.fromkeys(_pub(g.input_types[vp]) for g in group))
                    families = list(
                        dict.fromkeys(
                            family
                            for g in group
                            if (
                                family := python_scalar_names.get(
                                    _private_to_public.get(g.input_types[vp], g.input_types[vp])
                                )
                            )
                            is not None
                        )
                    )
                    union = " | ".join(members + families)
                    result.append((f, {vp: union}))
                    merged.update(id(g) for g in group)
                    continue

            result.append((f, None))

        # After public type rendering, distinct internal overloads may share the
        # same stub signature. Keep the first generated signature.
        seen_signatures = set()
        deduped = []
        for f, type_overrides in result:
            # Key on exactly the annotation strings the emitter renders, so that
            # widening cannot make two distinct stub signatures collide silently.
            args = tuple(
                (
                    k,
                    type_overrides[k]
                    if type_overrides and k in type_overrides
                    else param_type_str(_private_to_public.get(v, v)),
                )
                for k, v in f.input_types.items()
            )
            sig = (args, get_return_type_str(f))
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)
            deduped.append((f, type_overrides))

        result = deduped

        return result

    # Types considered "generic" for overload sorting — specific types (Vector,
    # Matrix, etc.) must come before these so mypy doesn't flag them as
    # unreachable.
    _generic_types = {
        warp._src.types.Scalar,
        warp._src.types.Float,
        warp._src.types.Int,
        Any,
        bool,
        int,
        float,
        str,
    }

    for g in builtin_functions.values():
        # Skip conflicts - already handled above
        if g.key in reexport_only:
            continue  # Python API re-export is sufficient
        if g.key in function_conflicts:
            continue  # Already generated merged stubs

        if hasattr(g, "overloads"):
            # Only use @overload decorator when there are multiple non-hidden overloads
            non_hidden_overloads = [f for f in g.overloads if not f.hidden]

            if len(non_hidden_overloads) > 1:
                # Check if all overloads have identical input_types.
                # This indicates overloads that differ only in return type based on
                # usage context (e.g., wp.tid()), which type checkers can't distinguish.
                # These should be merged into a single function with a union return type.
                first = non_hidden_overloads[0]
                first_inputs = tuple(sorted(first.input_types.items()))
                all_same_inputs = all(
                    tuple(sorted(f.input_types.items())) == first_inputs for f in non_hidden_overloads
                )

                if all_same_inputs:
                    add_merged_builtin_function_stub(non_hidden_overloads)
                    continue

            # Otherwise emit separate @overload stubs as usual
            use_overload = len(non_hidden_overloads) > 1

            # Sort specific overloads before generic ones for mypy
            if use_overload:
                non_hidden_overloads.sort(key=lambda f: sum(v in _generic_types for v in f.input_types.values()))

            # Merge overloads that differ in only one parameter position
            stubs = _merge_overloads_by_union(non_hidden_overloads)
            use_overload = len(stubs) > 1

            for f, type_overrides in stubs:
                add_builtin_function_stub(f, use_overload=use_overload, type_overrides=type_overrides)
        elif isinstance(g, Function):
            # Single function without overloads - no @overload decorator needed
            add_builtin_function_stub(g, use_overload=False)

    expected_default_params = set()
    registered_default_values = {}
    for key, builtin in builtin_functions.items():
        for overload in getattr(builtin, "overloads", [builtin]):
            if overload.hidden:
                continue
            for name, value in overload.defaults.items():
                default_key = (key, name)
                previous = registered_default_values.setdefault(default_key, value)
                if type(previous) is not type(value) or format_default_value(previous) != format_default_value(value):
                    raise RuntimeError(
                        f"Visible overloads of built-in '{key}' register conflicting defaults for '{name}': "
                        f"{previous!r} and {value!r}"
                    )

                if key not in reexport_only:
                    expected_default_params.add(default_key)
                    continue

                python_func = python_api_objects[key]
                try:
                    parameter = inspect.signature(python_func).parameters[name]
                except (KeyError, TypeError, ValueError) as e:
                    raise RuntimeError(
                        f"Built-in '{key}' relies on its Python re-export for default '{name}', "
                        "but that parameter is not inspectable"
                    ) from e
                if parameter.default is inspect.Parameter.empty or parameter.default != value:
                    raise RuntimeError(
                        f"Built-in '{key}' registers default {name}={value!r}, but its Python re-export "
                        f"uses {parameter.default!r}"
                    )

    missing_defaults = expected_default_params - emitted_default_params
    if missing_defaults:
        rendered = ", ".join(f"{key}.{name}" for key, name in sorted(missing_defaults))
        raise RuntimeError(f"Registered built-in defaults were not emitted in the stub: {rendered}")


def export_builtin(file: io.TextIOBase, f: Function, scalar: type | None):  # pragma: no cover
    """Write the C wrapper exposing one built-in overload to the Python interpreter.

    ``scalar`` names the type to instantiate the native function with, for built-ins whose runtime
    arguments do not imply it; it is spelled as a template argument since nothing else supplies it.
    """

    def ctype_arg_str(t):
        if isinstance(t, int):
            return "int"
        elif isinstance(t, float):
            return "float"
        elif t in warp._src.types.vector_types:
            return f"{t.__name__}&"
        else:
            return t.__name__

    sig = resolve_exported_function_sig(f, scalar)
    if sig is None:
        return

    func_args, return_type = sig

    name = f.mangle() if scalar is None else f.mangle(scalar)
    call = f"wp::{f.key}" if scalar is None else f"wp::{f.key}<{scalar.__name__}>"
    args = ", ".join(f"{ctype_arg_str(v)} {k}" for k, v in func_args.items())
    params = ", ".join(func_args.keys())

    if return_type is None:
        # void function
        file.write(f"WP_API void {name}({args}) {{ {call}({params}); }}\n")
    elif isinstance(return_type, tuple) and len(return_type) > 1:
        # multiple return value function using output parameters
        outputs = tuple(f"{ctype_ret_str(x)}& ret_{i}" for i, x in enumerate(return_type))
        output_params = ", ".join(f"ret_{i}" for i in range(len(outputs)))
        if args:
            file.write(f"WP_API void {name}({args}, {', '.join(outputs)}) {{ {call}({params}, {output_params}); }}\n")
        else:
            file.write(f"WP_API void {name}({', '.join(outputs)}) {{ {call}({params}, {output_params}); }}\n")
    else:
        # single return value function
        return_str = ctype_ret_str(return_type)
        if args:
            file.write(f"WP_API void {name}({args}, {return_str}* ret) {{ *ret = {call}({params}); }}\n")
        else:
            file.write(f"WP_API void {name}({return_str}* ret) {{ *ret = {call}({params}); }}\n")


def export_builtins(file: io.TextIOBase):  # pragma: no cover
    file.write("// This file is auto-generated by build_lib.py - do not edit manually\n")
    file.write("// clang-format off\n\n")
    file.write("namespace wp {\n\n")
    file.write('extern "C" {\n\n')

    for g in builtin_functions.values():
        if not hasattr(g, "overloads"):
            continue
        for f in g.overloads:
            # A built-in that names the scalar type to instantiate its native function with is
            # exported once per scalar type, since no runtime argument implies it.
            scalars = (None,) if f.template_scalar_param is None else get_template_scalars(f)
            for scalar in scalars:
                export_builtin(file, f, scalar)

    file.write('\n}  // extern "C"\n\n')
    file.write("}  // namespace wp\n")
    file.write("\n// clang-format on\n")


# initialize global runtime
runtime = None


def init():
    """Initialize the Warp runtime. This function must be called before any other API call. If an error occurs an exception will be raised."""
    global runtime

    if runtime is None:
        runtime = Runtime()
        for module in _registered_modules().values():
            # Module hashes/options may have been computed before Runtime existed,
            # when clang_sanitizer was unknown. Recompute them after init so
            # sanitizer-dependent CPU flags participate in hashes and compile options.
            module.mark_modified()

    if warp.config.track_memory and not runtime.core.wp_alloc_tracker_is_enabled():
        import atexit  # noqa: PLC0415

        runtime.core.wp_alloc_tracker_enable(1)
        runtime.core.wp_alloc_tracker_push_scope(b"global")
        atexit.register(_stop_global_alloc_tracking)


def _stop_global_alloc_tracking():
    """Disable tracking on interpreter shutdown."""
    try:
        if runtime is not None and runtime.core.wp_alloc_tracker_is_enabled():
            runtime.core.wp_alloc_tracker_pop_scope()
            runtime.core.wp_alloc_tracker_enable(0)
    except (TypeError, AttributeError, OSError):
        pass


def alloc_tracker_report_text(sort_order: int, max_items: int) -> str:
    """Return an allocation tracker report from the native caller-owned buffer API.

    The native API returns the required byte count excluding the null terminator.
    """
    cap = 64 * 1024

    while True:
        buf = ctypes.create_string_buffer(cap)
        needed = runtime.core.wp_alloc_tracker_report(buf, cap, sort_order, max_items)
        if needed < cap:
            return buf.value.decode("utf-8")

        cap = needed + 1


def print_memory_report(file=None, sort="size", max_items=10):
    """Print a report of all currently tracked memory allocations.

    Requires :attr:`warp.config.track_memory` to be ``True`` (set before
    :func:`warp.init`), or an active :class:`~warp.ScopedMemoryTracker`.
    Concurrent calls produce serialized snapshots of the global tracker
    state.

    Args:
        file: File object to write to (defaults to ``sys.stdout``).
        sort: Sort order for live allocations: ``"size"`` (default, largest
            first) or ``"chronological"`` (oldest first).
        max_items: Maximum number of individual allocations shown per
            category (default ``10``).

    Raises:
        ValueError: If ``sort`` is not ``"size"`` or ``"chronological"``.
        RuntimeError: If allocation tracking is not active.
    """
    if sort not in ("size", "chronological"):
        raise ValueError(f"Invalid sort order {sort!r}; expected 'size' or 'chronological'")

    if runtime is None:
        init()
    if not runtime.core.wp_alloc_tracker_is_enabled():
        raise RuntimeError(
            "Allocation tracking is not active. "
            "Set wp.config.track_memory = True before calling wp.init(), "
            "or use wp.ScopedMemoryTracker as a context manager."
        )
    sort_order = 1 if sort == "chronological" else 0
    text = alloc_tracker_report_text(sort_order, max_items)
    if text:
        print(text, file=file or sys.stdout, end="")


def get_warp_version():
    """Query the version of the loaded native core library (warp.dll/.so).

    Returns:
        Version string.
    """
    if runtime is None:
        init()
    return runtime.get_warp_version()


def get_warp_clang_version():
    """Query the version of the loaded CPU compilation backend library (warp-clang.dll/.so).

    Returns:
        Version string.
    """
    if runtime is None:
        init()
    return runtime.get_warp_clang_version()


def get_cuda_toolkit_version() -> tuple[int, int] | None:
    """Return the CUDA Toolkit version used to build the Warp native library.

    Returns:
        A tuple of ``(major, minor)`` version numbers (e.g., ``(12, 4)`` for CUDA 12.4),
        or ``None`` if CUDA support is not available.

    See Also:
        :func:`get_cuda_driver_version`
    """
    if runtime is None:
        init()
    return runtime.toolkit_version


def get_cuda_driver_version() -> tuple[int, int] | None:
    """Return the CUDA driver version installed on the system.

    Returns:
        A tuple of ``(major, minor)`` version numbers (e.g., ``(12, 4)`` for CUDA 12.4),
        or ``None`` if the CUDA driver is not available or not initialized.

    See Also:
        :func:`get_cuda_toolkit_version`
    """
    if runtime is None:
        init()
    return runtime.driver_version


def get_llvm_version() -> str:
    """Return the LLVM version statically linked into the warp-clang library.

    Returns:
        Version string (e.g., ``"22.0.0"``), or ``"unknown"`` if unavailable.
    """
    if runtime is None:
        init()
    return runtime.get_llvm_version()


def get_nanovdb_version() -> str:
    """Return the NanoVDB version bundled with Warp.

    Returns:
        Version string (e.g., ``"32.8.0"``), or ``"unknown"`` if unavailable.
    """
    if runtime is None:
        init()
    return runtime.get_nanovdb_version()


def get_host_compiler_version() -> str:
    """Return the host C++ compiler version used to build the Warp native library.

    Returns:
        Version string (e.g., ``"GCC 13.3.0"``), or ``"unknown"`` if unavailable.
    """
    if runtime is None:
        init()
    return runtime.get_host_compiler_version()


def get_libmathdx_version() -> tuple[int, int, int] | None:
    """Return the libmathdx version used by Warp.

    Returns:
        A tuple of ``(major, minor, patch)`` version numbers (e.g., ``(0, 3, 0)``),
        or ``None`` if MathDx is not enabled or its version is unavailable.
    """
    if runtime is None:
        init()
    version = runtime.get_libmathdx_version()
    if not version:
        return None
    major, minor, patch = version.split(".")
    return int(major), int(minor), int(patch)


def get_nvrtc_version() -> tuple[int, int] | None:
    """Return the NVRTC (NVIDIA Runtime Compiler) version.

    Returns:
        A tuple of ``(major, minor)`` version numbers, or ``None`` if CUDA is not available.
    """
    if runtime is None:
        init()
    return runtime.get_nvrtc_version()


def print_diagnostics() -> dict:
    """Print a comprehensive snapshot of the Warp build and runtime environment.

    This is useful for debugging, bug reports, and CI diagnostics.

    .. versionadded:: 1.12.0

    Returns:
        A dictionary containing all reported information for programmatic access.
    """
    # If runtime not yet initialized, suppress the init greeting since
    # diagnostics output already subsumes all greeting info.
    if runtime is None:
        from warp._src.utils import ScopedLogLevel  # noqa: PLC0415

        with ScopedLogLevel(warp.LOG_WARNING):
            init()

    def _version_str(ver):
        """Format a (major, minor) version tuple as 'major.minor', or None."""
        return f"{ver[0]}.{ver[1]}" if ver is not None else None

    def _build_flag(name):
        """Query a boolean build flag from the native library."""
        return bool(getattr(runtime.core, f"wp_is_{name}_enabled")())

    info = {}

    # Software versions
    info["warp_python"] = warp.config.version
    info["warp_native"] = runtime.get_warp_version()

    llvm_ver = runtime.get_llvm_version()
    clang_ver = runtime.get_warp_clang_version()
    info["warp_clang"] = f"{clang_ver} (LLVM {llvm_ver})" if llvm_ver != "unknown" else clang_ver
    info["llvm"] = llvm_ver

    info["numpy"] = np.__version__

    # Optional interop framework versions (lightweight, avoids importing the frameworks)
    for pkg_name in ("torch", "jax", "jaxlib"):
        try:
            info[pkg_name] = importlib.metadata.version(pkg_name)
        except importlib.metadata.PackageNotFoundError:
            pass

    info["python"] = sys.version
    info["platform"] = platform.platform()

    git_commit = getattr(warp.config, "_git_commit_hash", None)
    if git_commit is not None:
        info["git_commit"] = git_commit

    # CUDA & library info
    info["cuda_enabled"] = runtime.is_cuda_enabled
    info["cuda_toolkit"] = _version_str(runtime.toolkit_version)
    info["cuda_driver"] = _version_str(runtime.driver_version)
    info["nvrtc"] = _version_str(runtime.get_nvrtc_version())
    info["cuda_compatibility"] = runtime.is_cuda_compatibility_enabled

    info["mathdx_enabled"] = bool(runtime.core.wp_is_mathdx_enabled())
    libmathdx_ver = runtime.get_libmathdx_version()
    info["libmathdx"] = libmathdx_ver if libmathdx_ver else None

    info["cubql_enabled"] = _build_flag("cubql")

    info["nanovdb"] = runtime.get_nanovdb_version()
    info["host_compiler"] = runtime.get_host_compiler_version()

    info["cpu_name"] = _get_host_cpu_name()
    info["cpu_features"] = sorted(_get_cpu_feature_set())

    # Build flags
    info["debug"] = _build_flag("debug")
    info["verify_fp"] = _build_flag("verify_fp")
    info["fast_math"] = _build_flag("fast_math")
    info["sanitizer"] = runtime.clang_sanitizer

    # Devices
    devices = []
    devices.append({"alias": runtime.cpu_device.alias, "name": runtime.cpu_device.name})
    for cuda_device in runtime.cuda_devices:
        if not cuda_device.is_primary:
            continue
        devices.append(
            {
                "alias": cuda_device.alias,
                "name": cuda_device.name,
                "arch": f"sm_{cuda_device.arch}",
                "sm_count": cuda_device.sm_count,
                "memory_gb": round(cuda_device.total_memory / (1024**3), 1),
                "mempool_enabled": cuda_device.is_mempool_enabled if cuda_device.is_mempool_supported else False,
                "is_cpu_memory_access_from_gpu_supported": cuda_device.is_cpu_memory_access_from_gpu_supported,
                "is_gpu_memory_access_from_cpu_supported": cuda_device.is_gpu_memory_access_from_cpu_supported,
                "is_cpu_gpu_atomic_supported": cuda_device.is_cpu_gpu_atomic_supported,
                "pci_bus_id": cuda_device.pci_bus_id,
            }
        )
    info["devices"] = devices

    # Format and print
    w = 18  # label column width inside sections
    lines = []

    def _field(label, value, indent=2):
        lines.append(f"{' ' * indent}{label:<{w}}{value}")

    def _section(title):
        if lines:
            lines.append("")
        lines.append(title)

    _section("Software")
    _field("Warp (package):", info["warp_python"])
    _field("Warp (core):", info["warp_native"])
    _field("warp-clang:", info["warp_clang"])
    _field("NumPy:", info["numpy"])
    if "torch" in info:
        _field("PyTorch:", info["torch"])
    if "jax" in info:
        _field("JAX:", info["jax"])
    if "jaxlib" in info:
        _field("jaxlib:", info["jaxlib"])
    _field("Python:", info["python"])
    _field("Platform:", info["platform"])
    if "git_commit" in info:
        _field("Git commit:", info["git_commit"])

    _section("CUDA")
    _field("Enabled:", info["cuda_enabled"])
    if info["cuda_toolkit"] is not None:
        _field("Toolkit:", info["cuda_toolkit"])
    if info["cuda_driver"] is not None:
        _field("Driver:", info["cuda_driver"])
    if info["nvrtc"] is not None:
        _field("NVRTC:", info["nvrtc"])
    _field("Forward compat:", info["cuda_compatibility"])

    _section("Libraries")
    _field("MathDx:", info["libmathdx"] if info["mathdx_enabled"] and info["libmathdx"] else "not available")
    _field("cuBQL:", "enabled" if info["cubql_enabled"] else "not available")
    _field("NanoVDB:", info["nanovdb"])

    _section("Build")
    _field("Compiler:", info["host_compiler"])
    _field("Debug:", info["debug"])
    _field("Verify FP:", info["verify_fp"])
    _field("Fast math:", info["fast_math"])
    _field("Sanitizer:", info["sanitizer"] or "none")

    _section("CPU")
    _field("Model:", info["cpu_name"])
    _field("ISA features:", len(info["cpu_features"]))
    if info["cpu_features"]:
        # Show first few features for quick reference
        preview = ", ".join(info["cpu_features"][:8])
        if len(info["cpu_features"]) > 8:
            preview += ", ..."
        _field("", preview, indent=4)

    _section("Devices")
    for dev in devices:
        lines.append(f"  {dev['alias']}")
        _field("Name:", dev["name"], indent=4)
        if "arch" in dev:
            _field("Memory:", f"{dev['memory_gb']} GiB", indent=4)
            _field("Arch:", dev["arch"], indent=4)
            _field("SMs:", dev["sm_count"], indent=4)
            _field("PCI:", dev["pci_bus_id"], indent=4)
            _field("Mempool:", "enabled" if dev["mempool_enabled"] else "disabled", indent=4)
            _field("GPU->CPU mem:", dev["is_cpu_memory_access_from_gpu_supported"], indent=4)
            _field("CPU->GPU mem:", dev["is_gpu_memory_access_from_cpu_supported"], indent=4)
            _field("CPU/GPU atomics:", dev["is_cpu_gpu_atomic_supported"], indent=4)
    lines.append("")

    print("\n".join(lines))

    return info
