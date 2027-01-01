# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import builtins
import functools
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

import warp._src.build
import warp._src.context
from warp._src.codegen import AdjointUnsupportedError, Var, get_arg_value
from warp._src.logger import log_warning
from warp._src.types import *
from warp._src.types import _BvhQueryAabb, _BvhQueryCapsule, _BvhQueryRay, _BvhQuerySphere, _MeshQuerySphere

from .context import add_builtin


def seq_check_equal(seq_1, seq_2):
    if not isinstance(seq_1, Sequence) or not isinstance(seq_2, Sequence):
        return False

    if len(seq_1) != len(seq_2):
        return False

    return all(x == y for x, y in zip(seq_1, seq_2, strict=True))


def sametypes(arg_types: Mapping[str, Any]):
    arg_types_iter = iter(arg_types.values())
    arg_type_0 = next(arg_types_iter)
    return all(types_equal(arg_type_0, t) for t in arg_types_iter)


def sametypes_create_value_func(default: TypeVar):
    def fn(arg_types, arg_values):
        if arg_types is None:
            return default

        if not sametypes(arg_types):
            raise RuntimeError(f"Input types must be the same, got {[type_repr(t) for t in arg_types.values()]}")

        arg_type_0 = next(iter(arg_types.values()))
        return arg_type_0

    return fn


def extract_tuple(arg, as_constant=False):
    if isinstance(arg, Var):
        if isinstance(arg.type, warp._src.types.tuple_t):
            out = arg.type.values
        else:
            out = (arg,)
    elif isinstance(arg, warp._src.types.tuple_t):
        out = arg.values
    elif not isinstance(arg, Sequence):
        out = (arg,)
    else:
        out = arg

    if as_constant:
        return tuple(x.constant if isinstance(x, Var) else x for x in out)

    return out


def static_len_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return int

    length = warp._src.types.type_length(arg_types["a"])
    return Var(None, type=int, constant=length)


# ---------------------------------
# Scalar Math

add_builtin(
    "min",
    input_types={"a": Scalar, "b": Scalar},
    value_func=sametypes_create_value_func(Scalar),
    doc="""Compute the minimum value.

    On float types, NaN is treated as missing (C ``fmin`` semantics): the
    operation returns the non-NaN operand when exactly one is NaN, and NaN
    only when both are NaN.""",
    group="Scalar Math",
)

add_builtin(
    "max",
    input_types={"a": Scalar, "b": Scalar},
    value_func=sametypes_create_value_func(Scalar),
    doc="""Compute the maximum value.

    On float types, NaN is treated as missing (C ``fmax`` semantics): the
    operation returns the non-NaN operand when exactly one is NaN, and NaN
    only when both are NaN.""",
    group="Scalar Math",
)

add_builtin(
    "clamp",
    input_types={"x": Scalar, "low": Scalar, "high": Scalar},
    value_func=sametypes_create_value_func(Scalar),
    doc="""Clamp the value of ``x`` to the range [low, high].

    Equivalent to ``wp.min(wp.max(low, x), high)``. On float types this means
    NaN values of ``x`` produce ``wp.min(low, high)`` rather than propagating
    NaN.""",
    group="Scalar Math",
)

add_builtin(
    "abs",
    input_types={"x": Scalar},
    value_func=sametypes_create_value_func(Scalar),
    doc="Compute the absolute value of ``x``.",
    group="Scalar Math",
)
add_builtin(
    "sign",
    input_types={"x": Scalar},
    value_func=sametypes_create_value_func(Scalar),
    doc="""Compute the sign of ``x``.

    Returns:
        -1 if ``x`` < 0 and 1 otherwise.""",
    group="Scalar Math",
    is_differentiable=False,
)

add_builtin(
    "value",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="""Return the value of a scalar jet without its derivatives, or a plain float unchanged.

    .. admonition:: Experimental

        Forward-mode jets are experimental and subject to change without a formal deprecation
        cycle. See :func:`warp.JetSpace`.

    Comparisons such as ``a < b`` are not defined on jets, so a function written
    generically over plain floats and jets compares ``wp.value(a) < wp.value(b)``
    instead. A branch chosen this way carries the derivative of the branch taken.

    The signatures listed here take plain floats. Each space
    ``J = wp.JetSpace(...)`` or ``J = wp.JetSpace2(...)`` adds one that takes a
    scalar jet of that space, an instance of ``J.scalar`` such as ``J.seed(1.5)``
    (not the space ``J`` itself), and returns its ``value`` field.

    The result carries no forward-mode derivatives, but ``wp.value()`` is not a
    stop-gradient: in reverse mode it is the identity, so a :class:`warp.Tape` or
    :func:`warp.grad` still differentiates through it.

    Args:
        x: A ``float16``, ``float32`` or ``float64`` scalar, or a scalar jet
            (an instance of ``J.scalar`` for a jet space ``J``).

    Returns:
        ``x`` itself for a plain float, otherwise the jet's ``value`` field,
        a plain float of the jet's dtype.

    Example:

        Branch on a value in a function that takes plain floats and scalar jets alike:

        .. testcode::

            J = wp.JetSpace(1)

            @wp.func
            def ramp_squared(x: Any):
                if wp.value(x) > 0.0:
                    return x * x
                return 0.0 * x

            @wp.kernel
            def ramp_kernel(out: wp.array[float]):
                x = J.seed(1.5)
                y = ramp_squared(x)  # a jet
                out[0] = wp.value(y)  # its value, a plain float
                out[1] = y.grad[0]  # its derivative, d(x**2)/dx = 2x
                out[2] = ramp_squared(1.5)  # the same function on a plain float

            out = wp.zeros(3, dtype=float)
            wp.launch(ramp_kernel, dim=1, outputs=[out])
            print(out.numpy())

        .. testoutput::

            [2.25 3.   2.25]""",
    group="Scalar Math",
)

add_builtin(
    "copysign",
    input_types={"x": Float, "y": Float},
    value_func=sametypes_create_value_func(Float),
    doc="""Return a value with the magnitude of ``x`` and the sign of ``y``.

    For example, ``wp.copysign(3.0, -1.0)`` returns ``-3.0`` and
    ``wp.copysign(-3.0, 1.0)`` returns ``3.0``. Useful for forcing a
    specific sign on a result whose signed-zero behavior is otherwise
    implementation-defined (e.g. ``wp.min(-0.0, +0.0)``).""",
    group="Scalar Math",
)

add_builtin(
    "step",
    input_types={"x": Scalar},
    value_func=sametypes_create_value_func(Scalar),
    doc="Compute 1.0 if ``x`` < 0.0, otherwise 0.0.",
    group="Scalar Math",
    is_differentiable=False,
)
add_builtin(
    "nonzero",
    input_types={"x": Scalar},
    value_func=sametypes_create_value_func(Scalar),
    doc="Compute 1.0 if ``x`` is not equal to zero, otherwise 0.0.",
    group="Scalar Math",
    is_differentiable=False,
)

add_builtin(
    "bit_count",
    input_types={"x": Int},
    value_type=int32,
    doc="""Return the number of set bits in an integer.

    Signed inputs use their two's-complement representation, including the sign
    bit. In contrast, Python's ``int.bit_count()`` counts set bits in the
    absolute value, so the results can differ for negative inputs.

    Args:
        x: A signed or unsigned scalar integer of 8, 16, 32, or 64 bits.
            Python ``int`` inputs are treated as ``int32``.

    Returns:
        The number of set bits in the fixed-width binary representation of ``x``.

    Example:
        >>> wp.bit_count(45)
        4
        >>> wp.bit_count(wp.int8(-1))
        8
        >>> wp.bit_count(wp.int64(-1))
        64
        >>> (-1).bit_count()  # Python counts bits in the absolute value.
        1""",
    group="Scalar Math",
    is_differentiable=False,
)

add_builtin(
    "sin",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="Compute the sine of ``x`` in radians.",
    group="Scalar Math",
)
add_builtin(
    "cos",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="Compute the cosine of ``x`` in radians.",
    group="Scalar Math",
)
add_builtin(
    "acos",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="""Compute arccos of ``x`` in radians.

    Inputs are automatically clamped to [-1.0, 1.0].""",
    group="Scalar Math",
)
add_builtin(
    "asin",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="""Compute arcsin of ``x`` in radians.

    Inputs are automatically clamped to [-1.0, 1.0].""",
    group="Scalar Math",
)
add_builtin(
    "sqrt",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="""Compute the square root of ``x``, where ``x`` is nonnegative.

    The derivative is infinite at ``x == 0``. Warp uses a zero gradient there instead,
    both in reverse mode and in forward-mode jets (:func:`warp.JetSpace`).""",
    group="Scalar Math",
    require_original_output_arg=True,
)
add_builtin(
    "rsqrt",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="""Compute the reciprocal square root of a positive floating-point value.

    The result has the same type as ``x`` and a maximum error of 2 ULP for
    supported floating-point types.

    Float64 jet Hessians and their derivatives can overflow or underflow at
    extreme scales, even when the final result is representable.

    Example:
        >>> import warp as wp
        >>> wp.rsqrt(4.0)
        0.5
    """,
    group="Scalar Math",
    require_original_output_arg=True,
)
add_builtin(
    "cbrt",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="Compute the cube root of ``x``.",
    group="Scalar Math",
    require_original_output_arg=True,
)
add_builtin(
    "tan",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="Compute the tangent of ``x`` in radians.",
    group="Scalar Math",
)
add_builtin(
    "atan",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="Compute the arctangent of ``x`` in radians.",
    group="Scalar Math",
)
add_builtin(
    "atan2",
    input_types={"y": Float, "x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="Compute the 2-argument arctangent, atan2, of the point ``(x, y)`` in radians.",
    group="Scalar Math",
)
add_builtin(
    "sinh",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="Compute the sinh of ``x``.",
    group="Scalar Math",
)
add_builtin(
    "cosh",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="Compute the cosh of ``x``.",
    group="Scalar Math",
)
add_builtin(
    "tanh",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="Compute the tanh of ``x``.",
    group="Scalar Math",
    require_original_output_arg=True,
)
add_builtin(
    "degrees",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="Convert ``x`` from radians into degrees.",
    group="Scalar Math",
)
add_builtin(
    "radians",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="Convert ``x`` from degrees into radians.",
    group="Scalar Math",
)

add_builtin(
    "log",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="Compute the natural logarithm (base-e) of ``x``, where ``x`` is positive.",
    group="Scalar Math",
)
add_builtin(
    "log2",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="Compute the binary logarithm (base-2) of ``x``, where ``x`` is positive.",
    group="Scalar Math",
)
add_builtin(
    "log10",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="Compute the common logarithm (base-10) of ``x``, where ``x`` is positive.",
    group="Scalar Math",
)
add_builtin(
    "exp",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="Compute the value of the exponential function :math:`e^x`.",
    group="Scalar Math",
    require_original_output_arg=True,
)
add_builtin(
    "expm1",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="""Return ``exp(x) - 1`` with improved accuracy near zero.

    Args:
        x: The exponent.

    Returns:
        In Warp kernels and functions, the result has the same dtype as ``x``.
        At Python scope, Python ``float`` and ``wp.float32`` inputs return a
        Python ``float``. The ``wp.float16``, ``wp.bfloat16``, and
        ``wp.float64`` overloads return Warp scalars of the corresponding type.

    Example:
        >>> print(f"{wp.expm1(-1.0e-8):.6g}")
        -1e-08
    """,
    group="Scalar Math",
)
add_builtin(
    "pow",
    input_types={"x": Float, "y": Float},
    value_func=sametypes_create_value_func(Float),
    doc="Compute ``x`` raised to the power of ``y``.",
    group="Scalar Math",
    require_original_output_arg=True,
)
add_builtin(
    "erf",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="Compute the error function of ``x``.",
    group="Scalar Math",
)
add_builtin(
    "erfc",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="Compute the complementary error function of ``x``.",
    group="Scalar Math",
)
add_builtin(
    "erfinv",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="Compute the inverse error function of ``x``.",
    group="Scalar Math",
    require_original_output_arg=True,
)
add_builtin(
    "erfcinv",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="Compute the inverse complementary error function of ``x``.",
    group="Scalar Math",
    require_original_output_arg=True,
)
add_builtin(
    "round",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    group="Scalar Math",
    doc="""Compute the nearest integer value to ``x``, rounding halfway cases away from zero.

    This is the most intuitive form of rounding in the colloquial sense, but can be slower than other options like
    :func:`~warp._src.lang.rint`.
    Differs from :func:`numpy.round`, which behaves the same way as :obj:`numpy.rint`.""",
    is_differentiable=False,
)

add_builtin(
    "rint",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    group="Scalar Math",
    doc="""Compute the nearest integer value to ``x``, rounding halfway cases to nearest even integer.

    It is generally faster than :func:`~warp._src.lang.round`.
    Equivalent to :obj:`numpy.rint`.""",
    is_differentiable=False,
)

add_builtin(
    "trunc",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    group="Scalar Math",
    doc="""Compute the nearest integer that is closer to zero than ``x``.

    In other words, it discards the fractional part of ``x``.
    It is similar to casting ``float(int(a))``, but preserves the negative sign when ``x`` is in the range [-0.0, -1.0).
    Equivalent to :obj:`numpy.trunc` and :func:`numpy.fix`.""",
    is_differentiable=False,
)

add_builtin(
    "floor",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    group="Scalar Math",
    doc="""Compute the largest integer that is less than or equal to ``x``.""",
    is_differentiable=False,
)

add_builtin(
    "ceil",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    group="Scalar Math",
    doc="""Compute the smallest integer that is greater than or equal to ``x``.""",
    is_differentiable=False,
)

add_builtin(
    "frac",
    input_types={"x": Float},
    value_func=sametypes_create_value_func(Float),
    group="Scalar Math",
    doc="""Retrieve the fractional part of ``x``.

    In other words, it discards the integer part of ``x`` and is equivalent to ``x - trunc(x)``.""",
    is_differentiable=False,
)


add_builtin(
    "isfinite",
    input_types={"a": Float},
    value_type=builtins.bool,
    group="Scalar Math",
    doc="Check if ``a`` is finite.",
    is_differentiable=False,
)
add_builtin(
    "isfinite",
    input_types={"a": vector(length=Any, dtype=Float)},
    value_type=builtins.bool,
    group="Vector Math",
    doc="Check if all elements of ``a`` are finite.",
    is_differentiable=False,
)
add_builtin(
    "isfinite",
    input_types={"a": quaternion(dtype=Float)},
    value_type=builtins.bool,
    group="Vector Math",
    doc="Check if all elements of ``a`` are finite.",
    is_differentiable=False,
)
add_builtin(
    "isfinite",
    input_types={"a": matrix(shape=(Any, Any), dtype=Float)},
    value_type=builtins.bool,
    group="Vector Math",
    doc="Check if all elements of ``a`` are finite.",
    is_differentiable=False,
)

add_builtin(
    "isnan",
    input_types={"a": Float},
    value_type=builtins.bool,
    group="Scalar Math",
    doc="Check if ``a`` is NaN.",
    is_differentiable=False,
)
add_builtin(
    "isnan",
    input_types={"a": vector(length=Any, dtype=Float)},
    value_type=builtins.bool,
    group="Vector Math",
    doc="Check if any element of ``a`` is NaN.",
    is_differentiable=False,
)
add_builtin(
    "isnan",
    input_types={"a": quaternion(dtype=Float)},
    value_type=builtins.bool,
    group="Vector Math",
    doc="Check if any element of ``a`` is NaN.",
    is_differentiable=False,
)
add_builtin(
    "isnan",
    input_types={"a": matrix(shape=(Any, Any), dtype=Float)},
    value_type=builtins.bool,
    group="Vector Math",
    doc="Check if any element of ``a`` is NaN.",
    is_differentiable=False,
)

add_builtin(
    "isinf",
    input_types={"a": Float},
    value_type=builtins.bool,
    group="Scalar Math",
    doc="Check if ``a`` is positive or negative infinity.",
    is_differentiable=False,
)
add_builtin(
    "isinf",
    input_types={"a": vector(length=Any, dtype=Float)},
    value_type=builtins.bool,
    group="Vector Math",
    doc="Check if any element of ``a`` is positive or negative infinity.",
    is_differentiable=False,
)
add_builtin(
    "isinf",
    input_types={"a": quaternion(dtype=Float)},
    value_type=builtins.bool,
    group="Vector Math",
    doc="Check if any element of ``a`` is positive or negative infinity.",
    is_differentiable=False,
)
add_builtin(
    "isinf",
    input_types={"a": matrix(shape=(Any, Any), dtype=Float)},
    value_type=builtins.bool,
    group="Vector Math",
    doc="Check if any element of ``a`` is positive or negative infinity.",
    is_differentiable=False,
)


def _cast_scalar_constant(arg, target_dtype):
    """Cast a scalar constant Var to ``target_dtype`` for typed constructors.

    When a typed constructor like ``vec3d()`` receives float literal arguments,
    the literals have already been canonicalized to ``float32`` by
    ``Var.__init__``.  This function creates a new ``Var`` at the target
    precision, preserving the original Python float/int value so the emitted
    C++ declaration uses full precision (e.g. ``wp::float64`` instead of
    ``wp::float32``).

    Returns the original *arg* unchanged when no cast is needed.
    """
    if not isinstance(arg, Var):
        return arg
    if arg.type == target_dtype:
        return arg
    if arg.constant is None:
        return arg
    if arg.type not in scalar_types and arg.type not in (bool,):
        return arg

    raw = arg.constant
    if type(raw) in scalar_types:
        raw = raw.value

    return Var(None, type=target_dtype, constant=target_dtype(raw))


def _check_vars_match_dtype(arg_values, arg_types, dtype, msg):
    """Validate that runtime variables in constructor args match *dtype*.

    Compile-time constants (non-``Var`` values) are accepted regardless of
    their inferred type — ``_cast_scalar_constant`` in the dispatch function
    will cast them to *dtype*.  Runtime variables must already have a type
    that satisfies ``scalars_equal(arg_type, dtype)``.

    Handles both variadic constructors (with an ``"args"`` key) and
    named-parameter constructors (e.g. quaternion's ``x``, ``y``, ``z``,
    ``w``).  Only ``"dtype"``, ``"length"``, and ``"shape"`` are skipped —
    other non-scalar keys (e.g. ``"p"``, ``"q"`` in transformation) are
    deliberately included so that compound ``Var`` arguments still trigger
    the type error.
    """
    skip_keys = {"dtype", "length", "shape"}
    if "args" in arg_values:
        values = arg_values["args"]
    else:
        values = tuple(v for k, v in arg_values.items() if k not in skip_keys)

    for t, v in zip(arg_types, values, strict=True):
        if not isinstance(v, Var):
            continue  # compile-time constant — will be cast in dispatch
        # Extract the scalar type from compound types (vec, mat, quat).
        scalar_t = getattr(t, "_wp_scalar_type_", t)
        if not warp._src.types.scalars_equal(scalar_t, dtype):
            raise RuntimeError(msg)


def scalar_infer_type(arg_types: Mapping[str, type] | tuple[type, ...] | None):
    if arg_types is None:
        return Scalar

    if isinstance(arg_types, Mapping):
        arg_types = tuple(arg_types.values())

    scalar_types = set()
    for t in arg_types:
        if hasattr(t, "_wp_scalar_type_"):
            scalar_types.add(t._wp_scalar_type_)
        elif t in scalar_and_bool_types:
            scalar_types.add(t)

    if len(scalar_types) > 1:
        raise RuntimeError(
            f"Couldn't figure out return type as arguments have multiple precisions: {list(scalar_types)}"
        )
    return next(iter(scalar_types))


def scalar_sametypes_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return Scalar

    if not sametypes(arg_types):
        raise RuntimeError(f"Input types must be exactly the same, got {[type_repr(t) for t in arg_types.values()]}")

    return scalar_infer_type(arg_types)


def float_infer_type(arg_types: Mapping[str, type]):
    if arg_types is None:
        return Float

    return scalar_infer_type(arg_types)


def float_sametypes_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return Float

    return scalar_sametypes_value_func(arg_types, arg_values)


# ---------------------------------
# Vector Math

add_builtin(
    "dot",
    input_types={"a": vector(length=Any, dtype=Scalar), "b": vector(length=Any, dtype=Scalar)},
    constraint=sametypes,
    value_func=scalar_sametypes_value_func,
    group="Vector Math",
    doc="""Compute the dot product.""",
)
add_builtin(
    "ddot",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "b": matrix(shape=(Any, Any), dtype=Scalar)},
    constraint=sametypes,
    value_func=scalar_sametypes_value_func,
    group="Vector Math",
    doc="Compute the double dot product between two matrices.",
)

add_builtin(
    "min",
    input_types={"a": vector(length=Any, dtype=Scalar), "b": vector(length=Any, dtype=Scalar)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(vector(length=Any, dtype=Scalar)),
    doc="""Compute the minimum value.

    Returns:
        The element-wise minimum of ``a`` and ``b``.""",
    group="Vector Math",
)
add_builtin(
    "max",
    input_types={"a": vector(length=Any, dtype=Scalar), "b": vector(length=Any, dtype=Scalar)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(vector(length=Any, dtype=Scalar)),
    doc="""Compute the maximum value.

    Returns:
        The element-wise maximum of ``a`` and ``b``.""",
    group="Vector Math",
)

add_builtin(
    "min",
    input_types={"a": vector(length=Any, dtype=Scalar)},
    value_func=scalar_sametypes_value_func,
    doc="""Compute the minimum value.

    On float types, NaN elements are treated as missing (C ``fmin`` semantics);
    the reduction returns the smallest non-NaN element, or NaN only if every
    element is NaN.

    Returns:
        The minimum element of ``a``.""",
    group="Vector Math",
)
add_builtin(
    "max",
    input_types={"a": vector(length=Any, dtype=Scalar)},
    value_func=scalar_sametypes_value_func,
    doc="""Compute the maximum value.

    On float types, NaN elements are treated as missing (C ``fmax`` semantics);
    the reduction returns the largest non-NaN element, or NaN only if every
    element is NaN.

    Returns:
        The maximum element of ``a``.""",
    group="Vector Math",
)

add_builtin(
    "argmin",
    input_types={"a": vector(length=Any, dtype=Scalar)},
    value_func=lambda arg_types, arg_values: warp.uint32,
    doc="""Compute the index of the minimum element of vector ``a``.

    On float types, NaN elements are skipped; the result is the index of the
    smallest non-NaN element. If every element is NaN, returns ``0``.""",
    group="Vector Math",
    is_differentiable=False,
)
add_builtin(
    "argmax",
    input_types={"a": vector(length=Any, dtype=Scalar)},
    value_func=lambda arg_types, arg_values: warp.uint32,
    doc="""Compute the index of the maximum element of vector ``a``.

    On float types, NaN elements are skipped; the result is the index of the
    largest non-NaN element. If every element is NaN, returns ``0``.""",
    group="Vector Math",
    is_differentiable=False,
)

add_builtin(
    "abs",
    input_types={"x": vector(length=Any, dtype=Scalar)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(vector(length=Any, dtype=Scalar)),
    doc="""Compute the absolute value of ``x``.

    Returns:
        The element-wise absolute value of ``x``.""",
    group="Vector Math",
)

add_builtin(
    "sign",
    input_types={"x": vector(length=Any, dtype=Scalar)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(vector(length=Any, dtype=Scalar)),
    doc="""Compute the sign of ``x``.

    Returns:
        -1 for negative elements of ``x`` and 1 otherwise.""",
    group="Vector Math",
    is_differentiable=False,
)


def outer_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return matrix(shape=(Any, Any), dtype=Scalar)

    arg_type_values = tuple(arg_types.values())
    scalarType = scalar_infer_type(arg_type_values)
    vectorLengths = tuple(t._length_ for t in arg_type_values)
    return matrix(shape=(vectorLengths), dtype=scalarType)


add_builtin(
    "outer",
    input_types={"a": vector(length=Any, dtype=Scalar), "b": vector(length=Any, dtype=Scalar)},
    value_func=outer_value_func,
    group="Vector Math",
    doc="Compute the outer product ``a*b^T`` for two vectors.",
)

add_builtin(
    "cross",
    input_types={"a": vector(length=3, dtype=Scalar), "b": vector(length=3, dtype=Scalar)},
    value_func=sametypes_create_value_func(vector(length=3, dtype=Scalar)),
    group="Vector Math",
    doc="Compute the cross product of two 3D vectors.",
)
add_builtin(
    "skew",
    input_types={"vec": vector(length=3, dtype=Scalar)},
    value_func=lambda arg_types, arg_values: (
        matrix(shape=(3, 3), dtype=Scalar)
        if arg_types is None
        else matrix(shape=(3, 3), dtype=arg_types["vec"]._wp_scalar_type_)
    ),
    group="Vector Math",
    doc="Compute the skew-symmetric 3x3 matrix for a 3D vector ``vec``.",
)

add_builtin(
    "length",
    input_types={"a": vector(length=Any, dtype=Float)},
    value_func=float_sametypes_value_func,
    group="Vector Math",
    doc="""Compute the length of ``a``.

    Compute the length of a floating-point vector.""",
    require_original_output_arg=True,
)
add_builtin(
    "length",
    input_types={"a": quaternion(dtype=Float)},
    value_func=float_sametypes_value_func,
    group="Vector Math",
    doc="""Compute the length of ``a``.

    Compute the length of a quaternion.""",
    require_original_output_arg=True,
)
add_builtin(
    "length_sq",
    input_types={"a": vector(length=Any, dtype=Scalar)},
    value_func=scalar_sametypes_value_func,
    group="Vector Math",
    doc="""Compute the squared length of ``a``.

    Compute the squared length of a vector.""",
)
add_builtin(
    "length_sq",
    input_types={"a": quaternion(dtype=Float)},
    value_func=float_sametypes_value_func,
    group="Vector Math",
    doc="""Compute the squared length of ``a``.

    Compute the squared length of a quaternion.""",
)
add_builtin(
    "normalize",
    input_types={"a": vector(length=Any, dtype=Float)},
    value_func=sametypes_create_value_func(vector(length=Any, dtype=Float)),
    group="Vector Math",
    doc="""Compute the normalized value of ``a``.

    If ``length(a)`` is 0, the zero vector is returned.""",
    require_original_output_arg=True,
)
add_builtin(
    "normalize",
    input_types={"a": quaternion(dtype=Float)},
    value_func=sametypes_create_value_func(quaternion(dtype=Float)),
    group="Vector Math",
    doc="""Compute the normalized value of ``a``.

    If ``length(a)`` is 0, the identity quaternion ``(0, 0, 0, 1)`` is returned.""",
)

add_builtin(
    "transpose",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar)},
    value_func=lambda arg_types, arg_values: (
        matrix(shape=(Any, Any), dtype=Scalar)
        if arg_types is None
        else matrix(shape=(arg_types["a"]._shape_[1], arg_types["a"]._shape_[0]), dtype=arg_types["a"]._wp_scalar_type_)
    ),
    group="Vector Math",
    doc="Compute the transpose of matrix ``a``.",
)


def inverse_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return matrix(shape=(Any, Any), dtype=Float)

    return arg_types["a"]


add_builtin(
    "inverse",
    input_types={"a": matrix(shape=(2, 2), dtype=Float)},
    value_func=inverse_value_func,
    group="Vector Math",
    doc="""Return the inverse of a matrix.

    Nearly singular inputs can amplify rounding errors and produce large
    gradients. Use a well-conditioned matrix for differentiation, and check
    that the product of the input and returned matrix is close to the identity
    when numerical accuracy is required.

    Args:
        a: Matrix to invert. Must be nonsingular.

    Returns:
        The inverse matrix, whose product with the input is the identity in
        exact arithmetic.

    Example:

        Invert a matrix and inspect the result:

        .. testcode::

            matrix = wp.mat22(2.0, 1.0, 1.0, 2.0)
            inverse = wp.inverse(matrix)
            print(np.round(np.asarray(inverse).reshape(2, 2), 3))

        .. testoutput::

            [[ 0.667 -0.333]
             [-0.333  0.667]]""",
    require_original_output_arg=True,
)

add_builtin(
    "inverse",
    input_types={"a": matrix(shape=(3, 3), dtype=Float)},
    value_func=inverse_value_func,
    group="Vector Math",
    doc="""Return the inverse of a 3x3 matrix.

    See the ``wp.inverse(wp.mat22(...))`` overload for numerical and autodiff guidance.

    Args:
        a: Matrix to invert. Must be nonsingular.

    Returns:
        The inverse matrix, whose product with the input is the identity in
        exact arithmetic.""",
    require_original_output_arg=True,
)

add_builtin(
    "inverse",
    input_types={"a": matrix(shape=(4, 4), dtype=Float)},
    value_func=inverse_value_func,
    group="Vector Math",
    doc="""Return the inverse of a 4x4 matrix.

    See the ``wp.inverse(wp.mat22(...))`` overload for numerical and autodiff guidance.

    Args:
        a: Matrix to invert. Must be nonsingular.

    Returns:
        The inverse matrix, whose product with the input is the identity in
        exact arithmetic.""",
    require_original_output_arg=True,
)

add_builtin(
    "inverse_approx",
    input_types={"a": matrix(shape=(2, 2), dtype=Float)},
    value_func=inverse_value_func,
    native_func="approx_inverse",
    group="Vector Math",
    doc="""Return an approximate inverse of a matrix.

    On GPU, this function may be faster than :func:`warp.inverse`, but its
    result and gradients may be less accurate. For double-precision matrices,
    even well-conditioned inputs can yield roughly single-precision accuracy.
    Use :func:`warp.inverse` when double-precision accuracy matters. On CPU,
    both functions currently use the same inversion method.

    Nearly singular inputs can amplify rounding errors and produce large
    gradients. Use a well-conditioned matrix for differentiation, and check
    that the product of the input and returned matrix is close to the identity
    before relying on the result.

    Args:
        a: Matrix to invert. Must be nonsingular.

    Returns:
        A matrix whose product with the input approximates the identity.

    Example:

        Invert a matrix in a kernel and inspect the result:

        .. testcode::

            @wp.kernel
            def approximate_matrix_inverses(
                matrices: wp.array[wp.mat22],
                inverses: wp.array[wp.mat22],
            ):
                i = wp.tid()
                inverses[i] = wp.inverse_approx(matrices[i])

            matrices = wp.array([wp.mat22(2.0, 1.0, 1.0, 2.0)], dtype=wp.mat22)
            inverses = wp.empty_like(matrices)
            wp.launch(
                approximate_matrix_inverses,
                dim=1,
                inputs=[matrices],
                outputs=[inverses],
            )
            inverse = inverses.numpy()[0]
            print(np.round(inverse, 3))

        .. testoutput::

            [[ 0.667 -0.333]
             [-0.333  0.667]]""",
    require_original_output_arg=True,
    export=False,
)

add_builtin(
    "inverse_approx",
    input_types={"a": matrix(shape=(3, 3), dtype=Float)},
    value_func=inverse_value_func,
    native_func="approx_inverse",
    group="Vector Math",
    doc="""Return an approximate inverse of a 3x3 matrix.

    See the ``wp.inverse_approx(wp.mat22(...))`` overload for device behavior, numerical accuracy,
    and autodiff guidance.

    Args:
        a: Matrix to invert. Must be nonsingular.

    Returns:
        A matrix whose product with the input approximates the identity.""",
    require_original_output_arg=True,
    export=False,
)

add_builtin(
    "inverse_approx",
    input_types={"a": matrix(shape=(4, 4), dtype=Float)},
    value_func=inverse_value_func,
    native_func="approx_inverse",
    group="Vector Math",
    doc="""Return an approximate inverse of a 4x4 matrix.

    See the ``wp.inverse_approx(wp.mat22(...))`` overload for device behavior, numerical accuracy,
    and autodiff guidance.

    Args:
        a: Matrix to invert. Must be nonsingular.

    Returns:
        A matrix whose product with the input approximates the identity.""",
    require_original_output_arg=True,
    export=False,
)


def determinant_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return Float

    return arg_types["a"]._wp_scalar_type_


add_builtin(
    "determinant",
    input_types={"a": matrix(shape=(2, 2), dtype=Float)},
    value_func=determinant_value_func,
    group="Vector Math",
    doc="""Compute the determinant of matrix ``a``.""",
)

add_builtin(
    "determinant",
    input_types={"a": matrix(shape=(3, 3), dtype=Float)},
    value_func=determinant_value_func,
    group="Vector Math",
    doc="""Compute the determinant of matrix ``a``.""",
)

add_builtin(
    "determinant",
    input_types={"a": matrix(shape=(4, 4), dtype=Float)},
    value_func=determinant_value_func,
    group="Vector Math",
    doc="""Compute the determinant of matrix ``a``.""",
)


def trace_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return Scalar

    if arg_types["a"]._shape_[0] != arg_types["a"]._shape_[1]:
        raise RuntimeError(f"Matrix shape is {arg_types['a']._shape_}. Cannot find the trace of non square matrices")
    return arg_types["a"]._wp_scalar_type_


add_builtin(
    "trace",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar)},
    value_func=trace_value_func,
    group="Vector Math",
    doc="Compute the trace of matrix ``a``.",
)


def diag_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return matrix(shape=(Any, Any), dtype=Scalar)

    return matrix(shape=(arg_types["vec"]._length_, arg_types["vec"]._length_), dtype=arg_types["vec"]._wp_scalar_type_)


add_builtin(
    "diag",
    input_types={"vec": vector(length=Any, dtype=Scalar)},
    value_func=diag_value_func,
    group="Vector Math",
    doc="Construct a matrix with the components of vector ``vec`` on the diagonal.",
)


def get_diag_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return vector(length=(Any), dtype=Scalar)

    if arg_types["mat"]._shape_[0] != arg_types["mat"]._shape_[1]:
        raise RuntimeError(
            f"Matrix shape is {arg_types['mat']._shape_}; get_diag is only available for square matrices."
        )
    return vector(length=arg_types["mat"]._shape_[0], dtype=arg_types["mat"]._wp_scalar_type_)


add_builtin(
    "get_diag",
    input_types={"mat": matrix(shape=(Any, Any), dtype=Scalar)},
    value_func=get_diag_value_func,
    group="Vector Math",
    doc="Extract a vector containing the diagonal elements of square matrix ``mat``.",
)

add_builtin(
    "cw_mul",
    input_types={"a": vector(length=Any, dtype=Scalar), "b": vector(length=Any, dtype=Scalar)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(vector(length=Any, dtype=Scalar)),
    group="Vector Math",
    doc="""Compute the component-wise product of ``a`` and ``b``.""",
)
add_builtin(
    "cw_div",
    input_types={"a": vector(length=Any, dtype=Scalar), "b": vector(length=Any, dtype=Scalar)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(vector(length=Any, dtype=Scalar)),
    group="Vector Math",
    doc="""Compute the component-wise division of ``a`` by ``b``.""",
    require_original_output_arg=True,
)

add_builtin(
    "cw_mul",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "b": matrix(shape=(Any, Any), dtype=Scalar)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(matrix(shape=(Any, Any), dtype=Scalar)),
    group="Vector Math",
    doc="""Compute the component-wise product of ``a`` and ``b``.""",
)
add_builtin(
    "cw_div",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "b": matrix(shape=(Any, Any), dtype=Scalar)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(matrix(shape=(Any, Any), dtype=Scalar)),
    group="Vector Math",
    doc="""Compute the component-wise division of ``a`` by ``b``.""",
    require_original_output_arg=True,
)


# scalar type constructors between all storage / compute types
scalar_types_all = [*scalar_types, bool, int, float]
for t in scalar_types_all:
    for u in scalar_types_all:
        add_builtin(
            t.__name__,
            input_types={"a": u},
            value_type=t,
            doc="",
            hidden=True,
            group="Scalar Math",
            export=False,
            namespace="wp::" if t is not bool else "",
            is_differentiable=type_is_float(t),
        )


def vector_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return vector(length=Any, dtype=Scalar)

    length = arg_values.get("length", None)
    dtype = arg_values.get("dtype", None)

    variadic_arg_types = arg_types.get("args", ())
    variadic_arg_count = len(variadic_arg_types)
    if variadic_arg_count == 0:
        # Zero-initialization, e.g.: `wp.vecXX()`, `wp.vector(length=2, dtype=wp.float16)`.
        if length is None:
            raise RuntimeError("the `length` argument must be specified when zero-initializing a vector")

        if dtype is None:
            dtype = float32
    elif variadic_arg_count == 1:
        value_type = variadic_arg_types[0]
        if type_is_vector(value_type):
            # Copy constructor, e.g.: `wp.vecXX(other_vec)`, `wp.vector(other_vec)`.
            if length is None:
                length = value_type._length_
            elif value_type._length_ != length:
                raise RuntimeError(
                    f"incompatible vector of length {length} given when copy constructing "
                    f"a vector of length {value_type._length_}"
                )

            if dtype is None:
                dtype = value_type._wp_scalar_type_
        else:
            # Initialization by filling a value, e.g.: `wp.vecXX(123)`,
            # `wp.vector(123, length=2)`.
            if length is None:
                raise RuntimeError("the `length` argument must be specified when filling a vector with a value")

            if dtype is None:
                dtype = value_type
            elif not warp._src.types.scalars_equal(value_type, dtype):
                _check_vars_match_dtype(
                    arg_values,
                    variadic_arg_types,
                    dtype,
                    f"the value used to fill this vector is expected to be of the type `{dtype.__name__}`",
                )
    else:
        # Initializing by value, e.g.: `wp.vec2(1, 2)`, `wp.vector(1, 2, length=2)`.
        if length is None:
            length = variadic_arg_count
        elif length != variadic_arg_count:
            raise RuntimeError(
                f"incompatible number of values given ({variadic_arg_count}) "
                f"when constructing a vector of length {length}"
            )

        if dtype is not None:
            # dtype is known from a typed constructor (e.g. vec3d).
            # Constants will be cast in dispatch; just validate variables.
            _check_vars_match_dtype(
                arg_values,
                variadic_arg_types,
                dtype,
                f"all values used to initialize this vector are expected to be of the type `{dtype.__name__}`",
            )
        else:
            try:
                dtype = scalar_infer_type(variadic_arg_types)
            except RuntimeError:
                raise RuntimeError("all values given when constructing a vector must have the same type") from None

    if length is None:
        raise RuntimeError("could not infer the `length` argument when calling the `wp.types.vector()` function")

    if dtype is None:
        raise RuntimeError("could not infer the `dtype` argument when calling the `wp.types.vector()` function")

    return vector(length=length, dtype=dtype)


def vector_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    # We're in the codegen stage where we emit the code calling the built-in.
    # Further validate the given argument values if needed and map them
    # to the underlying C++ function's runtime and template params.

    length = return_type._length_
    dtype = return_type._wp_scalar_type_

    variadic_args = args.get("args", ())

    # Cast scalar constant args to the target dtype so that the emitted
    # C++ declarations preserve full precision (e.g. wp::float64 instead of
    # wp::float32 for vec3d literals).
    func_args = tuple(_cast_scalar_constant(a, dtype) for a in variadic_args)
    template_args = (length, dtype)
    return (func_args, template_args)


add_builtin(
    "vector",
    input_types={"*args": Scalar, "length": int, "dtype": Scalar},
    defaults={"length": None, "dtype": None},
    variadic=True,
    initializer_list_func=lambda arg_types, arg_values: len(arg_types.get("args", ())) > 4,
    value_func=vector_value_func,
    export_func=lambda input_types: {k: v for k, v in input_types.items() if k not in ("length", "dtype")},
    dispatch_func=vector_dispatch_func,
    native_func="vec_t",
    doc="""Construct a vector of given length and dtype.

    If no arguments are given, the vector is zero-initialized.""",
    group="Vector Math",
    export=False,
)


def matrix_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return matrix(shape=(Any, Any), dtype=Scalar)

    shape = arg_values.get("shape", None)
    dtype = arg_values.get("dtype", None)

    variadic_arg_types = arg_types.get("args", ())
    variadic_arg_count = len(variadic_arg_types)
    if variadic_arg_count == 0:
        # Zero-initialization, e.g.: `wp.matXX()`, `wp.matrix(shape=(2, 2), dtype=wp.float16)`.
        if shape is None:
            raise RuntimeError("the `shape` argument must be specified when zero-initializing a matrix")

        if dtype is None:
            dtype = float32
    elif variadic_arg_count == 1:
        value_type = variadic_arg_types[0]
        if type_is_matrix(value_type):
            # Copy constructor, e.g.: `wp.matXX(other_mat)`, `wp.matrix(other_mat)`.
            if shape is None:
                shape = value_type._shape_
            elif not seq_check_equal(value_type._shape_, shape):
                raise RuntimeError(
                    f"incompatible matrix of shape {tuple(shape)} given when copy constructing "
                    f"a matrix of shape {tuple(value_type._shape_)}"
                )

            if dtype is None:
                dtype = value_type._wp_scalar_type_
        else:
            # Initialization by filling a value, e.g.: `wp.matXX(123)`,
            # `wp.matrix(123, shape=(2, 2))`.
            if shape is None:
                raise RuntimeError("the `shape` argument must be specified when filling a matrix with a value")

            if dtype is None:
                dtype = value_type
            elif not warp._src.types.scalars_equal(value_type, dtype):
                _check_vars_match_dtype(
                    arg_values,
                    variadic_arg_types,
                    dtype,
                    f"the value used to fill this matrix is expected to be of the type `{dtype.__name__}`",
                )
    else:
        # Initializing by value, e.g.: `wp.mat22(1, 2, 3, 4)`, `wp.matrix(1, 2, 3, 4, shape=(2, 2))`.
        if shape is None:
            raise RuntimeError("the `shape` argument must be specified when initializing a matrix by value")

        if all(type_is_vector(x) for x in variadic_arg_types):
            raise TypeError(
                "Passing vectors to `wp.matrix()` isn't supported, use `wp.matrix_from_rows()` or `wp.matrix_from_cols()` instead."
            )
        elif shape[0] * shape[1] != variadic_arg_count:
            raise RuntimeError(
                f"incompatible number of values given ({variadic_arg_count}) "
                f"when constructing a matrix of shape {tuple(shape)}"
            )

        if dtype is not None:
            _check_vars_match_dtype(
                arg_values,
                variadic_arg_types,
                dtype,
                f"all values used to initialize this matrix are expected to be of the type `{dtype.__name__}`",
            )
        else:
            try:
                dtype = scalar_infer_type(variadic_arg_types)
            except RuntimeError:
                raise RuntimeError("all values given when constructing a matrix must have the same type") from None

    if shape is None:
        raise RuntimeError("could not infer the `shape` argument when calling the `wp.types.matrix()` function")

    if dtype is None:
        raise RuntimeError("could not infer the `dtype` argument when calling the `wp.types.matrix()` function")

    return matrix(shape=shape, dtype=dtype)


def matrix_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    # We're in the codegen stage where we emit the code calling the built-in.
    # Further validate the given argument values if needed and map them
    # to the underlying C++ function's runtime and template params.

    shape = return_type._shape_
    dtype = return_type._wp_scalar_type_

    variadic_args = args.get("args", ())

    func_args = tuple(_cast_scalar_constant(a, dtype) for a in variadic_args)
    template_args = (*shape, dtype)
    return (func_args, template_args)


# only use initializer list if matrix size < 5x5, or for scalar construction
def matrix_initializer_list_func(args, return_type):
    shape = return_type._shape_

    variadic_args = args.get("args", ())
    variadic_arg_count = len(variadic_args)
    return not (
        variadic_arg_count <= 1  # zero/fill initialization
        or (shape[0] == shape[1] and shape[1] < 5)  # value construction for small matrices
    )


add_builtin(
    "matrix",
    input_types={"*args": Scalar, "shape": tuple[int, int], "dtype": Scalar},
    defaults={"shape": None, "dtype": None},
    variadic=True,
    value_func=matrix_value_func,
    export_func=lambda input_types: {k: v for k, v in input_types.items() if k not in ("shape", "dtype")},
    dispatch_func=matrix_dispatch_func,
    initializer_list_func=matrix_initializer_list_func,
    native_func="mat_t",
    doc="""Construct a matrix.

    Construct a matrix with the given shape and dtype.

    If no positional arguments are given, the matrix is zero-initialized.""",
    group="Vector Math",
    export=False,
)


def matrix_from_vecs_create_value_func(cols: bool):
    def fn(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
        if arg_types is None:
            return matrix(shape=(Any, Any), dtype=Scalar)

        variadic_arg_types = arg_types.get("args", ())
        variadic_arg_count = len(variadic_arg_types)

        if not all(type_is_vector(x) for x in variadic_arg_types):
            raise RuntimeError("all arguments are expected to be vectors")

        length = variadic_arg_types[0]._length_
        if any(x._length_ != length for x in variadic_arg_types):
            raise RuntimeError("all vectors are expected to have the same length")

        dtype = variadic_arg_types[0]._wp_scalar_type_
        if any(x._wp_scalar_type_ != dtype for x in variadic_arg_types):
            raise RuntimeError("all vectors are expected to have the same dtype")

        shape = (length, variadic_arg_count) if cols else (variadic_arg_count, length)
        return matrix(shape=shape, dtype=dtype)

    return fn


def matrix_from_vecs_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    # We're in the codegen stage where we emit the code calling the built-in.
    # Further validate the given argument values if needed and map them
    # to the underlying C++ function's runtime and template params.

    shape = return_type._shape_
    dtype = return_type._wp_scalar_type_

    variadic_args = args.get("args", ())

    func_args = variadic_args

    if shape in ((2, 2), (3, 3), (4, 4)):
        # Template specializations exist for these shapes, don't pass them
        # as template parameters.
        template_args = (dtype,)
    else:
        template_args = (*shape, dtype)

    return (func_args, template_args)


def matrix_from_vecs_initializer_list_func(args, return_type):
    shape = return_type._shape_

    return shape[0] != shape[1] or shape[0] > 4


add_builtin(
    "matrix_from_cols",
    input_types={"*args": vector(length=Any, dtype=Scalar)},
    variadic=True,
    value_func=matrix_from_vecs_create_value_func(cols=True),
    dispatch_func=matrix_from_vecs_dispatch_func,
    initializer_list_func=matrix_from_vecs_initializer_list_func,
    native_func="matrix_from_cols",
    doc="Construct a matrix with each vector argument as a column.",
    group="Vector Math",
    export=False,
)

add_builtin(
    "matrix_from_rows",
    input_types={"*args": vector(length=Any, dtype=Scalar)},
    variadic=True,
    value_func=matrix_from_vecs_create_value_func(cols=False),
    dispatch_func=matrix_from_vecs_dispatch_func,
    initializer_list_func=matrix_from_vecs_initializer_list_func,
    native_func="matrix_from_rows",
    doc="Construct a matrix with each vector argument as a row.",
    group="Vector Math",
    export=False,
)


def identity_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return matrix(shape=(Any, Any), dtype=Scalar)

    n = arg_values["n"]
    dtype = arg_values["dtype"]

    if n is None:
        raise RuntimeError("'n' must be a constant when calling identity()")

    return matrix(shape=(n, n), dtype=dtype)


def identity_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    # We're in the codegen stage where we emit the code calling the built-in.
    # Further validate the given argument values if needed and map them
    # to the underlying C++ function's runtime and template params.

    shape = return_type._shape_
    dtype = return_type._wp_scalar_type_

    func_args = ()
    template_args = (shape[0], dtype)
    return (func_args, template_args)


add_builtin(
    "identity",
    input_types={"n": int, "dtype": Scalar},
    value_func=identity_value_func,
    export_func=lambda input_types: {k: v for k, v in input_types.items() if k != "dtype"},
    dispatch_func=identity_dispatch_func,
    doc="Create an identity matrix with shape=(n,n) with the type given by ``dtype``.",
    group="Vector Math",
    export=False,
    is_differentiable=False,
)


def matrix_transform_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return matrix(shape=(4, 4), dtype=Float)

    raise RuntimeError(
        "the built-in `wp.types.matrix()` to construct a 4x4 matrix from a 3D position, quaternion, "
        "and 3D scale vector has been removed in favor of `wp.transform_compose()`."
    )


add_builtin(
    "matrix",
    input_types={
        "pos": vector(length=3, dtype=Float),
        "rot": quaternion(dtype=Float),
        "scale": vector(length=3, dtype=Float),
        "dtype": Float,
    },
    defaults={"dtype": None},
    value_func=matrix_transform_value_func,
    export_func=lambda input_types: {k: v for k, v in input_types.items() if k != "dtype"},
    native_func="mat_t",
    doc="""Construct a matrix.

    Construct a 4x4 transformation matrix that applies the transformations as
    ``Translation(pos)*Rotation(rot)*Scaling(scale)`` when applied to column vectors, i.e.: ``y = (TRS)*x``.

    .. versionremoved:: 1.10
        This function has been removed in favor of :func:`~warp._src.lang.transform_compose`.

    .. deprecated:: 1.8""",
    group="Vector Math",
    export=False,
)


def svd3_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return (
            matrix(shape=(3, 3), dtype=Float),
            vector(length=3, dtype=Float),
            matrix(shape=(3, 3), dtype=Float),
        )

    dtype = arg_types["A"]._wp_scalar_type_
    return (
        matrix(shape=(3, 3), dtype=dtype),
        vector(length=3, dtype=dtype),
        matrix(shape=(3, 3), dtype=dtype),
    )


add_builtin(
    "svd3",
    input_types={"A": matrix(shape=(3, 3), dtype=Float)},
    value_func=svd3_value_func,
    group="Vector Math",
    doc="""Compute the singular value decomposition of a 3x3 matrix.

    Multiplying any two corresponding column pairs of ``U`` and ``V`` by
    ``-1`` produces an equivalent factorization.

    When components of ``sigma`` have equal magnitudes, the corresponding
    singular vectors are not unique.

    Derivatives of individual singular vectors are not uniquely defined at
    repeated magnitudes and may be numerically unstable when the magnitudes are
    close.

    The decomposition is a finite-precision approximation. It currently uses a
    fixed number of Jacobi iterations rather than a convergence tolerance.
    Check the orthogonality of ``U`` and ``V`` and the reconstruction error
    when accuracy is critical.

    Args:
        A: Matrix to decompose.

    Returns:
        A tuple ``(U, sigma, V)`` such that
        ``A = U * wp.diag(sigma) * wp.transpose(V)``. ``U`` and ``V`` are
        orthogonal matrices with determinant ``+1`` whose columns are the left
        and right singular vectors, respectively. The components of ``sigma``
        are sorted by decreasing magnitude. The first two components are
        nonnegative; for a nonsingular matrix, ``sigma[2]`` has the sign of
        ``wp.determinant(A)``.

    Example:

        Separate an orientation-reversing deformation gradient into signed
        principal stretches and a proper rotation:

        .. testcode::

            @wp.kernel
            def decompose_deformations(
                deformation_gradients: wp.array[wp.mat33],
                signed_stretches: wp.array[wp.vec3],
                rotations: wp.array[wp.mat33],
            ):
                i = wp.tid()
                U, sigma, V = wp.svd3(deformation_gradients[i])
                signed_stretches[i] = sigma
                rotations[i] = U * wp.transpose(V)

            deformation_gradients = wp.array(
                [
                    wp.mat33(
                        2.598076, -1.0, 0.0,
                        1.5, 1.732051, 0.0,
                        0.0, 0.0, -1.0,
                    )
                ],
                dtype=wp.mat33,
            )
            signed_stretches = wp.empty(1, dtype=wp.vec3)
            rotations = wp.empty(1, dtype=wp.mat33)

            wp.launch(
                decompose_deformations,
                dim=1,
                inputs=[deformation_gradients],
                outputs=[signed_stretches, rotations],
            )

            print(f"Signed stretches: {np.round(signed_stretches.numpy()[0], 3)}")
            print(f"Rotation:\\n{np.round(rotations.numpy()[0], 3)}")

        .. testoutput::

            Signed stretches: [ 3.  2. -1.]
            Rotation:
            [[ 0.866 -0.5    0.   ]
             [ 0.5    0.866  0.   ]
             [ 0.     0.     1.   ]]""",
)

add_builtin(
    "svd3",
    input_types={
        "A": matrix(shape=(3, 3), dtype=Float),
        "U": matrix(shape=(3, 3), dtype=Float),
        "sigma": vector(length=3, dtype=Float),
        "V": matrix(shape=(3, 3), dtype=Float),
    },
    value_type=None,
    group="Vector Math",
    export=False,
    doc="""Compute the singular value decomposition of a 3x3 matrix and store the
    factors in caller-provided output arguments.

    See the ``wp.svd3(A)`` overload for the factorization convention, numerical behavior, and
    autodiff guidance.

    Args:
        A: Matrix to decompose.
        U: Output matrix for the left singular vectors.
        sigma: Output vector for the signed singular values.
        V: Output matrix for the right singular vectors.

    Example:

        Store the singular value decomposition of ``A`` in ``U``, ``sigma``, and ``V``:

        .. code-block:: python

            @wp.kernel
            def compute_svd3(A: wp.mat33):
                U = wp.mat33()
                sigma = wp.vec3()
                V = wp.mat33()

                wp.svd3(A, U, sigma, V)""",
)


def svd2_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return (
            matrix(shape=(2, 2), dtype=Float),
            vector(length=2, dtype=Float),
            matrix(shape=(2, 2), dtype=Float),
        )

    dtype = arg_types["A"]._wp_scalar_type_
    return (
        matrix(shape=(2, 2), dtype=dtype),
        vector(length=2, dtype=dtype),
        matrix(shape=(2, 2), dtype=dtype),
    )


add_builtin(
    "svd2",
    input_types={"A": matrix(shape=(2, 2), dtype=Float)},
    value_func=svd2_value_func,
    group="Vector Math",
    doc="""Compute the singular value decomposition of a 2x2 matrix.

    Singular values are nonnegative and sorted from largest to smallest.
    Corresponding columns of ``U`` and ``V`` may be negated together without
    changing the factorization. When singular values repeat, the associated
    singular vectors are not uniquely determined.

    Derivatives of individual singular vectors are not uniquely defined when
    singular values repeat and may be numerically unstable when singular values
    are close.

    Args:
        A: Matrix to decompose.

    Returns:
        A tuple ``(U, sigma, V)`` such that
        ``A = U * wp.diag(sigma) * wp.transpose(V)``. ``U`` and ``V`` are
        orthogonal matrices whose columns are the left and right singular vectors,
        respectively, and ``sigma`` contains the singular values.

    Example:

        Compute the singular values and polar factor of a matrix:

        .. testcode::

            @wp.kernel
            def compute_polar_factors(
                matrices: wp.array[wp.mat22],
                singular_values: wp.array[wp.vec2],
                polar_factors: wp.array[wp.mat22],
            ):
                i = wp.tid()
                U, sigma, V = wp.svd2(matrices[i])
                singular_values[i] = sigma
                polar_factors[i] = U * wp.transpose(V)

            matrices = wp.array([wp.mat22(3.0, 0.0, 4.0, 5.0)], dtype=wp.mat22)
            singular_values = wp.empty(1, dtype=wp.vec2)
            polar_factors = wp.empty(1, dtype=wp.mat22)

            wp.launch(
                compute_polar_factors,
                dim=1,
                inputs=[matrices],
                outputs=[singular_values, polar_factors],
            )

            print(f"Singular values: {np.round(singular_values.numpy()[0], 3)}")
            print(f"Polar factor:\\n{np.round(polar_factors.numpy()[0], 3)}")

        .. testoutput::

            Singular values: [6.708 2.236]
            Polar factor:
            [[ 0.894 -0.447]
             [ 0.447  0.894]]""",
)

add_builtin(
    "svd2",
    input_types={
        "A": matrix(shape=(2, 2), dtype=Float),
        "U": matrix(shape=(2, 2), dtype=Float),
        "sigma": vector(length=2, dtype=Float),
        "V": matrix(shape=(2, 2), dtype=Float),
    },
    value_type=None,
    group="Vector Math",
    export=False,
    doc="""Compute the singular value decomposition of a 2x2 matrix and store the
    factors in caller-provided output arguments.

    See the ``wp.svd2(A)`` overload for the factorization convention, numerical behavior, and
    autodiff guidance.

    Args:
        A: Matrix to decompose.
        U: Output matrix for the left singular vectors.
        sigma: Output vector for the singular values.
        V: Output matrix for the right singular vectors.

    Example:

        Store the singular value decomposition of ``A`` in ``U``, ``sigma``, and ``V``:

        .. code-block:: python

            @wp.kernel
            def compute_svd2(A: wp.mat22):
                U = wp.mat22()
                sigma = wp.vec2()
                V = wp.mat22()

                wp.svd2(A, U, sigma, V)""",
)


def qr3_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return (
            matrix(shape=(3, 3), dtype=Float),
            matrix(shape=(3, 3), dtype=Float),
        )

    dtype = arg_types["A"]._wp_scalar_type_
    return (
        matrix(shape=(3, 3), dtype=dtype),
        matrix(shape=(3, 3), dtype=dtype),
    )


add_builtin(
    "qr3",
    input_types={"A": matrix(shape=(3, 3), dtype=Float)},
    value_func=qr3_value_func,
    group="Vector Math",
    doc="""Compute the QR decomposition of a 3x3 matrix.

    For rank-deficient ``A``, more than one pair of ``Q`` and ``R`` may
    satisfy ``A = Q * R``.

    Autodiff requires ``A`` to have full rank. Gradients involve the inverse of
    ``R`` and may be numerically unstable when a diagonal entry of ``R`` is
    small relative to the others.

    The decomposition is a finite-precision approximation. Check the
    orthogonality of ``Q``, triangularity of ``R``, and reconstruction error
    when accuracy is critical.

    Args:
        A: Matrix to decompose.

    Returns:
        A tuple ``(Q, R)`` such that ``A = Q * R``. ``Q`` is an orthogonal
        matrix with determinant ``+1``. ``R`` is upper triangular.
        Because ``Q`` has determinant ``+1``, ``R`` may contain a negative
        diagonal entry when ``A`` has negative determinant.

    Example:

        Orthonormalize the columns of a left-handed coordinate frame while
        recording the reflection in ``R``:

        .. testcode::

            @wp.kernel
            def orthonormalize_frames(
                frames: wp.array[wp.mat33],
                orthonormal_frames: wp.array[wp.mat33],
                coefficients: wp.array[wp.mat33],
            ):
                i = wp.tid()
                Q, R = wp.qr3(frames[i])
                orthonormal_frames[i] = Q
                coefficients[i] = R

            frames = wp.array(
                [
                    wp.mat33(
                        1.0, 1.0, 0.0,
                        1.0, 0.0, 1.0,
                        0.0, 1.0, 1.0,
                    )
                ],
                dtype=wp.mat33,
            )
            orthonormal_frames = wp.empty(1, dtype=wp.mat33)
            coefficients = wp.empty(1, dtype=wp.mat33)

            wp.launch(
                orthonormalize_frames,
                dim=1,
                inputs=[frames],
                outputs=[orthonormal_frames, coefficients],
            )

            print(f"Orthonormal frame:\\n{np.round(orthonormal_frames.numpy()[0], 3)}")
            print(f"R diagonal: {np.round(np.diag(coefficients.numpy()[0]), 3)}")

        .. testoutput::

            Orthonormal frame:
            [[ 0.707  0.408  0.577]
             [ 0.707 -0.408 -0.577]
             [ 0.     0.816 -0.577]]
            R diagonal: [ 1.414  1.225 -1.155]""",
)

add_builtin(
    "qr3",
    input_types={
        "A": matrix(shape=(3, 3), dtype=Float),
        "Q": matrix(shape=(3, 3), dtype=Float),
        "R": matrix(shape=(3, 3), dtype=Float),
    },
    value_type=None,
    group="Vector Math",
    export=False,
    doc="""Compute the QR decomposition of a 3x3 matrix and store the factors in
    caller-provided output arguments.

    See the ``wp.qr3(A)`` overload for the factorization convention, numerical behavior, and
    autodiff guidance.

    Args:
        A: Matrix to decompose.
        Q: Output orthogonal matrix.
        R: Output upper-triangular matrix.

    Example:

        Store the QR decomposition of ``A`` in ``Q`` and ``R``:

        .. code-block:: python

            @wp.kernel
            def compute_qr3(A: wp.mat33):
                Q = wp.mat33()
                R = wp.mat33()

                wp.qr3(A, Q, R)""",
)


def eig3_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return (matrix(shape=(3, 3), dtype=Float), vector(length=3, dtype=Float))

    dtype = arg_types["A"]._wp_scalar_type_
    return (
        matrix(shape=(3, 3), dtype=dtype),
        vector(length=3, dtype=dtype),
    )


add_builtin(
    "eig3",
    input_types={"A": matrix(shape=(3, 3), dtype=Float)},
    value_func=eig3_value_func,
    group="Vector Math",
    doc="""Compute the eigendecomposition of a symmetric 3x3 matrix.

    Do not rely on a particular ordering of the eigenvalues, signs of the
    eigenvectors, or a specific eigenvector basis when eigenvalues repeat.

    Autodiff supports smooth losses that depend only on the eigenvalues ``d``
    and are unchanged by reordering its components. Examples include the sum
    of the eigenvalues and their sum of squares. These losses can be
    differentiated even when eigenvalues repeat.

    Repeated eigenvalues make the corresponding eigenvectors non-unique.
    Losses that require a particular eigenvector may therefore have no
    well-defined gradient. Losses that select an individual eigenvalue may
    also be nondifferentiable when eigenvalues repeat.

    Currently, gradients through the eigenvector matrix ``Q`` may be unreliable
    when eigenvalues are close or repeated. Check gradients for the inputs
    and precision you use before relying on eigenvector-dependent losses.

    The current implementation uses a fixed number of Jacobi iterations.
    Check reconstruction and orthogonality when accuracy is critical.

    Args:
        A: Symmetric matrix to decompose.

    Returns:
        A tuple ``(Q, d)`` such that
        ``A = Q * wp.diag(d) * wp.transpose(Q)`` up to numerical error.
        The columns of ``Q`` form a right-handed orthonormal eigenvector
        basis, paired with the corresponding eigenvalues in ``d``.

    Example:

        Decompose a symmetric matrix and reconstruct it from its eigenpairs:

        .. testcode::

            @wp.kernel
            def decompose_symmetric_matrices(
                matrices: wp.array[wp.mat33],
                eigenvectors: wp.array[wp.mat33],
                eigenvalues: wp.array[wp.vec3],
            ):
                i = wp.tid()
                Q, d = wp.eig3(matrices[i])
                eigenvectors[i] = Q
                eigenvalues[i] = d

            matrices = wp.array(
                [wp.mat33(4.0, 1.0, 2.0, 1.0, 3.0, 1.0, 2.0, 1.0, 5.0)],
                dtype=wp.mat33,
            )
            eigenvectors = wp.empty(1, dtype=wp.mat33)
            eigenvalues = wp.empty(1, dtype=wp.vec3)

            wp.launch(
                decompose_symmetric_matrices,
                dim=1,
                inputs=[matrices],
                outputs=[eigenvectors, eigenvalues],
            )

            Q = eigenvectors.numpy()[0]
            d = eigenvalues.numpy()[0]
            print(np.round(Q @ np.diag(d) @ Q.T, 3))

        .. testoutput::

            [[4. 1. 2.]
             [1. 3. 1.]
             [2. 1. 5.]]""",
)

add_builtin(
    "eig3",
    input_types={
        "A": matrix(shape=(3, 3), dtype=Float),
        "Q": matrix(shape=(3, 3), dtype=Float),
        "d": vector(length=3, dtype=Float),
    },
    value_type=None,
    group="Vector Math",
    export=False,
    doc="""Compute the eigendecomposition of a symmetric 3x3 matrix and store
    the eigenpairs in caller-provided output arguments.

    See the ``wp.eig3(A)`` overload for the factorization convention, numerical behavior, and
    autodiff guidance.

    Args:
        A: Symmetric matrix to decompose.
        Q: Output matrix whose columns are eigenvectors.
        d: Output vector of the corresponding eigenvalues.

    Example:

        Store the eigenpairs of ``A`` in ``Q`` and ``d``:

        .. code-block:: python

            @wp.kernel
            def compute_eig3(A: wp.mat33):
                Q = wp.mat33()
                d = wp.vec3()

                wp.eig3(A, Q, d)""",
)

# ---------------------------------
# Quaternion Math


def quaternion_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return quaternion(dtype=Float)

    dtype = arg_values.get("dtype", None)

    variadic_arg_types = tuple(v for k, v in arg_types.items() if k != "dtype")
    variadic_arg_count = len(variadic_arg_types)

    if variadic_arg_count == 0:
        # Zero-initialization, e.g.: `wp.quat()`, `wp.quaternion(dtype=wp.float16)`.
        if dtype is None:
            dtype = float32
        elif dtype not in float_types:
            raise RuntimeError(
                f"a float type is expected when zero-initializing a quaternion but got `{type(dtype).__name__}` instead"
            )
    elif variadic_arg_count == 1:
        if type_is_quaternion(variadic_arg_types[0]):
            # Copy constructor, e.g.: `wp.quat(other_vec)`, `wp.quaternion(other_vec)`.
            in_quat = variadic_arg_types[0]
            if dtype is None:
                dtype = in_quat._wp_scalar_type_
    else:
        if dtype is not None:
            _check_vars_match_dtype(
                arg_values,
                variadic_arg_types,
                dtype,
                f"all values used to initialize this quaternion are expected to be of the type `{dtype.__name__}`",
            )
        else:
            try:
                value_type = scalar_infer_type(variadic_arg_types)
            except RuntimeError:
                raise RuntimeError("all values given when constructing a quaternion must have the same type") from None
            dtype = value_type

    if dtype is None:
        raise RuntimeError("could not infer the `dtype` argument when calling the `wp.types.quaternion()` function")

    return quaternion(dtype=dtype)


def quaternion_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    # We're in the codegen stage where we emit the code calling the built-in.
    # Further validate the given argument values if needed and map them
    # to the underlying C++ function's runtime and template params.

    dtype = return_type._wp_scalar_type_

    variadic_args = tuple(v for k, v in args.items() if k != "dtype")

    func_args = tuple(_cast_scalar_constant(a, dtype) for a in variadic_args)
    template_args = (dtype,)
    return (func_args, template_args)


add_builtin(
    "quaternion",
    input_types={"dtype": Float},
    defaults={"dtype": None},
    value_func=quaternion_value_func,
    export_func=lambda input_types: {k: v for k, v in input_types.items() if k != "dtype"},
    dispatch_func=quaternion_dispatch_func,
    native_func="quat_t",
    group="Quaternion Math",
    doc="""Construct a zero-initialized quaternion.

    Quaternions store their components in ``(x, y, z, w)`` order, where ``x``, ``y``, and ``z`` form
    the vector (imaginary) part and ``w`` is the scalar (real) part. For the identity rotation, use
    :func:`~warp.quat_identity`.

    Args:
        dtype: Scalar type of the components. Defaults to ``float32``.

    Returns:
        The quaternion ``(0, 0, 0, 0)``.""",
    export=False,
)
add_builtin(
    "quaternion",
    input_types={"x": Float, "y": Float, "z": Float, "w": Float, "dtype": Float},
    defaults={"dtype": None},
    value_func=quaternion_value_func,
    export_func=lambda input_types: {k: v for k, v in input_types.items() if k != "dtype"},
    dispatch_func=quaternion_dispatch_func,
    native_func="quat_t",
    group="Quaternion Math",
    doc="""Construct a quaternion from its components.

    All arguments must have the same scalar type, which must match ``dtype`` when it is given.

    Args:
        x: ``x`` component of the vector (imaginary) part.
        y: ``y`` component of the vector (imaginary) part.
        z: ``z`` component of the vector (imaginary) part.
        w: Scalar (real) part.
        dtype: Scalar type of the components, inferred from the other arguments when omitted.

    Returns:
        The quaternion ``(x, y, z, w)``.""",
    export=False,
)
add_builtin(
    "quaternion",
    input_types={"ijk": vector(length=3, dtype=Float), "real": Float, "dtype": Float},
    defaults={"dtype": None},
    value_func=quaternion_value_func,
    export_func=lambda input_types: {k: v for k, v in input_types.items() if k != "dtype"},
    dispatch_func=quaternion_dispatch_func,
    native_func="quat_t",
    group="Quaternion Math",
    doc="""Construct a quaternion from its vector and scalar parts.

    All arguments must have the same scalar type, which must match ``dtype`` when it is given.

    Args:
        ijk: Vector (imaginary) part, stored as the ``x``, ``y``, and ``z`` components.
        real: Scalar (real) part, stored as the ``w`` component.
        dtype: Scalar type of the components, inferred from the other arguments when omitted.

    Returns:
        The quaternion ``(ijk[0], ijk[1], ijk[2], real)``.""",
    export=False,
)

add_builtin(
    "quaternion",
    input_types={"quat": quaternion(dtype=Float), "dtype": Float},
    defaults={"dtype": None},
    value_func=quaternion_value_func,
    export_func=lambda input_types: {k: v for k, v in input_types.items() if k != "dtype"},
    dispatch_func=quaternion_dispatch_func,
    native_func="quat_t",
    group="Quaternion Math",
    doc="""Construct a copy of a quaternion, optionally converting its scalar type.

    Args:
        quat: Quaternion to copy.
        dtype: Scalar type of the result. Defaults to the scalar type of ``quat``.

    Returns:
        A quaternion with the components of ``quat``, converted to ``dtype``.""",
    export=False,
)


def quat_identity_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        # return quaternion(dtype=Float)
        return quatf

    dtype = arg_types.get("dtype", float32)
    return quaternion(dtype=dtype)


def quat_identity_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    # We're in the codegen stage where we emit the code calling the built-in.
    # Further validate the given argument values if needed and map them
    # to the underlying C++ function's runtime and template params.

    dtype = return_type._wp_scalar_type_

    func_args = ()
    template_args = (dtype,)
    return (func_args, template_args)


add_builtin(
    "quat_identity",
    input_types={"dtype": Float},
    defaults={"dtype": None},
    value_func=quat_identity_value_func,
    export_func=lambda input_types: {},
    dispatch_func=quat_identity_dispatch_func,
    group="Quaternion Math",
    doc="""Construct the identity quaternion.

    Args:
        dtype: Scalar type of the components. Defaults to ``float32``.

    Returns:
        The quaternion ``(0, 0, 0, 1)``.""",
    export=True,
    is_differentiable=False,
)

add_builtin(
    "quat_from_axis_angle",
    input_types={"axis": vector(length=3, dtype=Float), "angle": Float},
    value_func=lambda arg_types, arg_values: quaternion(dtype=float_infer_type(arg_types)),
    group="Quaternion Math",
    doc="""Return the quaternion for a rotation of ``angle`` radians about ``axis``.

    Positive angles follow the right-hand rule: a rotation of ``pi / 2`` about the ``z`` axis maps
    the ``x`` axis onto the ``y`` axis.

    Args:
        axis: Rotation axis, with unit length.
        angle: Rotation angle in radians.

    Returns:
        The quaternion ``(axis * sin(angle / 2), cos(angle / 2))`` in ``(x, y, z, w)`` order.""",
)


def quat_to_axis_angle_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return (vector(length=3, dtype=Float), Float)

    dtype = arg_types["quat"]._wp_scalar_type_
    return (vector(length=3, dtype=dtype), dtype)


add_builtin(
    "quat_to_axis_angle",
    input_types={"quat": quaternion(dtype=Float)},
    value_func=quat_to_axis_angle_value_func,
    group="Quaternion Math",
    doc="""Return the rotation axis and angle in radians represented by ``quat``.

    Args:
        quat: Rotation quaternion to convert.

    Returns:
        A tuple ``(axis, angle)`` such that ``quat_from_axis_angle(axis, angle)`` equals
        ``normalize(quat)`` or ``-normalize(quat)``. ``angle`` is in radians, in ``[0, pi]``. ``axis``
        is unspecified when ``angle`` is zero, and its sign is unspecified when ``angle`` is ``pi``.""",
)

add_builtin(
    "quat_to_axis_angle",
    input_types={"quat": quaternion(dtype=Float), "axis": vector(length=3, dtype=Float), "angle": Float},
    value_type=None,
    group="Quaternion Math",
    doc="""Compute the rotation axis and angle in radians represented by ``quat`` and store them in
    caller-provided output arguments.

    Args:
        quat: Rotation quaternion to convert.
        axis: Output rotation axis. It is unspecified when ``angle`` is zero, and its sign is
            unspecified when ``angle`` is ``pi``.
        angle: Output rotation angle in radians, in ``[0, pi]``.""",
    export=False,
)


add_builtin(
    "quat_from_matrix",
    input_types={"mat": matrix(shape=(3, 3), dtype=Float)},
    value_func=lambda arg_types, arg_values: quaternion(dtype=float_infer_type(arg_types)),
    group="Quaternion Math",
    doc="""Return the rotation quaternion of the rotation matrix ``mat``.

    Args:
        mat: Rotation matrix that rotates column vectors as ``mat @ v``. It must be orthonormal with a
            determinant of ``+1``; otherwise, the result is unspecified. Matrices using row-vector
            conventions must be transposed first.

    Returns:
        A unit quaternion ``q`` such that ``quat_to_matrix(q)`` equals ``mat``. The sign of ``q`` is
        unspecified.""",
)
add_builtin(
    "quat_from_matrix",
    input_types={"mat": matrix(shape=(4, 4), dtype=Float)},
    value_func=lambda arg_types, arg_values: quaternion(dtype=float_infer_type(arg_types)),
    group="Quaternion Math",
    doc="""Return the rotation quaternion of the top-left 3x3 block of ``mat``.

    Args:
        mat: Transformation matrix whose top-left 3x3 block rotates column vectors. That block must be
            orthonormal with a determinant of ``+1``; otherwise, the result is unspecified. The
            remaining entries, such as a translation, are ignored.

    Returns:
        A unit quaternion ``q`` such that ``quat_to_matrix(q)`` equals the top-left 3x3 block of
        ``mat``. The sign of ``q`` is unspecified.""",
)
add_builtin(
    "quat_rpy",
    input_types={"roll": Float, "pitch": Float, "yaw": Float},
    value_func=lambda arg_types, arg_values: quaternion(dtype=float_infer_type(arg_types)),
    group="Quaternion Math",
    doc="""Return the rotation quaternion for the given roll, pitch, and yaw angles in radians.

    The rotations are applied in the order roll, pitch, yaw about the fixed axes (extrinsic x-y-z),
    which is equivalent to applying yaw, pitch, and then roll about the rotating axes
    (intrinsic z-y'-x'').

    Args:
        roll: Rotation angle about the ``x`` axis, in radians.
        pitch: Rotation angle about the ``y`` axis, in radians.
        yaw: Rotation angle about the ``z`` axis, in radians.

    Returns:
        The unit quaternion ``qz * qy * qx``, where ``qx``, ``qy``, and ``qz`` are the rotations of
        ``roll``, ``pitch``, and ``yaw`` about their axes.

    Example:

        .. testcode::

            @wp.kernel
            def orient(points: wp.array[wp.vec3], out: wp.array[wp.vec3]):
                i = wp.tid()
                # quarter turn about x (roll), then a quarter turn about z (yaw)
                q = wp.quat_rpy(wp.pi / 2.0, 0.0, wp.pi / 2.0)
                out[i] = wp.quat_rotate(q, points[i])

            # roll maps (1, 2, 3) to (1, -3, 2), then yaw maps that to (3, 1, 2)
            points = wp.array([wp.vec3(1.0, 2.0, 3.0)], dtype=wp.vec3)
            out = wp.empty(1, dtype=wp.vec3)
            wp.launch(orient, dim=1, inputs=[points], outputs=[out])
            print(np.round(out.numpy(), 3))

        .. testoutput::

            [[3. 1. 2.]]""",
)
add_builtin(
    "quat_inverse",
    input_types={"quat": quaternion(dtype=Float)},
    value_func=lambda arg_types, arg_values: quaternion(dtype=float_infer_type(arg_types)),
    group="Quaternion Math",
    doc="""Return the conjugate of ``quat``, which is its inverse when ``quat`` has unit length.

    For a nonzero quaternion without unit length, the multiplicative inverse is
    ``quat_inverse(quat) / length_sq(quat)``.

    Args:
        quat: Quaternion to conjugate.

    Returns:
        The quaternion ``(-quat[0], -quat[1], -quat[2], quat[3])``.""",
)
add_builtin(
    "quat_rotate",
    input_types={"quat": quaternion(dtype=Float), "vec": vector(length=3, dtype=Float)},
    value_func=lambda arg_types, arg_values: vector(length=3, dtype=float_infer_type(arg_types)),
    group="Quaternion Math",
    doc="""Return ``vec`` rotated by the rotation that ``quat`` represents.

    Quaternion products apply rotations from right to left, so ``quat_rotate(a * b, vec)`` equals
    ``quat_rotate(a, quat_rotate(b, vec))``.

    Args:
        quat: Rotation quaternion, with unit length. Gradient updates do not preserve its unit
            length, so re-normalize it after each update.
        vec: Vector to rotate.

    Returns:
        The rotated vector, equal to ``quat_to_matrix(quat) @ vec``.""",
)
add_builtin(
    "quat_rotate_inv",
    input_types={"quat": quaternion(dtype=Float), "vec": vector(length=3, dtype=Float)},
    value_func=lambda arg_types, arg_values: vector(length=3, dtype=float_infer_type(arg_types)),
    group="Quaternion Math",
    doc="""Return ``vec`` rotated by the inverse of the rotation that ``quat`` represents.

    For example, if ``quat`` rotates vectors from a body's local frame into world space, this maps a
    world-space vector into the body's local frame.

    Args:
        quat: Rotation quaternion, with unit length. Gradient updates do not preserve its unit
            length, so re-normalize it after each update.
        vec: Vector to rotate.

    Returns:
        The rotated vector, equal to ``quat_rotate(quat_inverse(quat), vec)``.""",
)
add_builtin(
    "quat_slerp",
    input_types={"a": quaternion(dtype=Float), "b": quaternion(dtype=Float), "t": Float},
    value_func=lambda arg_types, arg_values: quaternion(dtype=float_infer_type(arg_types)),
    group="Quaternion Math",
    doc="""Return the spherical linear interpolation (slerp) between the rotations ``a`` and ``b``.

    The result follows the shortest arc between the two rotations at a constant angular rate. When
    ``dot(a, b)`` is zero, the rotations differ by 180 degrees and the shortest arc is not unique.
    Near that case, small changes to the inputs can reverse the direction of the interpolation.

    Args:
        a: Rotation at ``t = 0``, with unit length. Gradient updates do not preserve its unit length,
            so re-normalize it after each update.
        b: Rotation at ``t = 1``, nonzero.
        t: Interpolation parameter in ``[0, 1]``.

    Returns:
        The interpolated unit quaternion. It equals ``a`` at ``t = 0``. At ``t = 1``, it equals
        ``normalize(b)`` when ``dot(a, b) >= 0`` and ``-normalize(b)`` otherwise.

    Example:

        .. testcode::

            @wp.kernel
            def interpolate(a: wp.quat, b: wp.quat, t: wp.array[float], out: wp.array[wp.quat]):
                i = wp.tid()
                out[i] = wp.quat_slerp(a, b, t[i])

            # identity to a quarter turn about z
            a = wp.quat_identity()
            b = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), wp.pi / 2.0)
            t = wp.array([0.0, 0.5, 1.0], dtype=float)
            out = wp.empty(3, dtype=wp.quat)

            wp.launch(interpolate, dim=3, inputs=[a, b, t], outputs=[out])
            print(np.round(out.numpy(), 3))

            # -b is the same rotation as b, so the interpolation is unchanged
            wp.launch(interpolate, dim=3, inputs=[a, -b, t], outputs=[out])
            print(np.round(out.numpy(), 3))

        .. testoutput::

            [[0.    0.    0.    1.   ]
             [0.    0.    0.383 0.924]
             [0.    0.    0.707 0.707]]
            [[0.    0.    0.    1.   ]
             [0.    0.    0.383 0.924]
             [0.    0.    0.707 0.707]]""",
    require_original_output_arg=True,
)
add_builtin(
    "quat_to_matrix",
    input_types={"quat": quaternion(dtype=Float)},
    value_func=lambda arg_types, arg_values: matrix(shape=(3, 3), dtype=float_infer_type(arg_types)),
    group="Quaternion Math",
    doc="""Return the 3x3 rotation matrix of the rotation that ``quat`` represents.

    Args:
        quat: Rotation quaternion, with unit length. Gradient updates do not preserve its unit
            length, so re-normalize it after each update.

    Returns:
        The rotation matrix ``m`` that rotates column vectors, such that ``m @ v`` equals
        ``quat_rotate(quat, v)``.""",
)

add_builtin(
    "dot",
    input_types={"a": quaternion(dtype=Float), "b": quaternion(dtype=Float)},
    value_func=float_sametypes_value_func,
    group="Quaternion Math",
    doc="""Return the dot product of the four components of ``a`` and ``b``.

    Args:
        a: First quaternion.
        b: Second quaternion.

    Returns:
        The scalar dot product. For unit quaternions, ``abs(dot(a, b))`` is the cosine of half the
        angle of the rotation from ``a`` to ``b``, and a negative value means that ``-b`` is closer to
        ``a`` than ``b`` is.""",
)
# ---------------------------------
# Transformations


def transformation_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return transformation(dtype=Float)

    dtype = arg_values.get("dtype", None)

    variadic_arg_types = arg_types.get("args", ())
    variadic_arg_count = len(variadic_arg_types)
    if variadic_arg_count == 0:
        # Zero-initialization, e.g.: `wp.transform()`, `wp.transformation(dtype=wp.float16)`.
        if dtype is None:
            dtype = float32
    elif variadic_arg_count == 1:
        value_type = variadic_arg_types[0]
        if type_is_transformation(value_type):
            # Copy constructor, e.g.: `wp.transform(other_xform)`,
            # `wp.transformation(other_xform)`.
            source_dtype = value_type._wp_scalar_type_
            if dtype is None:
                dtype = source_dtype
            elif not warp._src.types.scalars_equal(source_dtype, dtype):
                raise RuntimeError(
                    "copy constructing a transform requires matching source and target dtypes, "
                    f"got `{source_dtype.__name__}` and `{dtype.__name__}`"
                )
        else:
            # Initialization by filling a value, e.g.: `wp.transform(123)`,
            # `wp.transformation(123)`.
            if dtype is None:
                dtype = value_type
            elif not warp._src.types.scalars_equal(value_type, dtype):
                _check_vars_match_dtype(
                    arg_values,
                    variadic_arg_types,
                    dtype,
                    f"the value used to fill this transform is expected to be of the type `{dtype.__name__}`",
                )
    elif variadic_arg_count == 7:
        # Initializing by value, e.g.: `wp.transform(1, 2, 3, 4, 5, 6, 7)`.
        if dtype is not None:
            _check_vars_match_dtype(
                arg_values,
                variadic_arg_types,
                dtype,
                f"all values used to initialize this transform are expected to be of the type `{dtype.__name__}`",
            )
        else:
            try:
                dtype = scalar_infer_type(variadic_arg_types)
            except RuntimeError:
                raise RuntimeError("all values given when constructing a transform must have the same type") from None
    else:
        raise RuntimeError(
            f"incompatible number of values given ({variadic_arg_count}) "
            "when constructing a transform; expected 0, 1, or 7"
        )

    if dtype is None:
        raise RuntimeError("could not infer the `dtype` argument when calling the `wp.transform()` function")

    return transformation(dtype=dtype)


def transformation_pq_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return transformation(dtype=Float)

    try:
        value_type = float_infer_type(arg_types)
    except RuntimeError:
        raise RuntimeError(
            "all values given when constructing a transformation matrix must have the same type"
        ) from None

    dtype = arg_values.get("dtype", None)
    if dtype is None:
        dtype = value_type
    elif not warp._src.types.scalars_equal(value_type, dtype):
        raise RuntimeError(
            f"all values used to initialize this transformation matrix are expected to be of the type `{dtype.__name__}`"
        )

    return transformation(dtype=dtype)


def transformation_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    # We're in the codegen stage where we emit the code calling the built-in.
    # Further validate the given argument values if needed and map them
    # to the underlying C++ function's runtime and template params.

    dtype = return_type._wp_scalar_type_

    variadic_args = args.get("args")

    if variadic_args is not None:
        # Variadic overload, e.g.: `wp.transform(1.5)`, `wp.transform(1, 2, 3, 4, 5, 6, 7)`.
        func_args = tuple(_cast_scalar_constant(a, dtype) for a in variadic_args)
    else:
        # `p`/`q` overload, e.g.: `wp.transform(wp.vec3(), wp.quat())`.
        func_args = tuple(v for k, v in args.items() if k != "dtype")
        if "p" in args and "q" not in args:
            quat_ident = warp._src.codegen.Var(
                label=None, type=quaternion(dtype=dtype), constant=quaternion(dtype=dtype)(0, 0, 0, 1)
            )
            func_args += (quat_ident,)

    template_args = (dtype,)
    return (func_args, template_args)


add_builtin(
    "transformation",
    input_types={"p": vector(length=3, dtype=Float), "q": quaternion(dtype=Float), "dtype": Float},
    defaults={"q": None, "dtype": None},
    value_func=transformation_pq_value_func,
    export_func=lambda input_types: {k: v for k, v in input_types.items() if k != "dtype"},
    dispatch_func=transformation_dispatch_func,
    native_func="transform_t",
    group="Transformations",
    doc="""Construct a transformation from translation ``p`` and rotation ``q``.

    ``q`` is not normalized; transform operations assume it has unit length and may distort
    otherwise. Autodiff treats the four quaternion components as independent variables and does not
    enforce unit length. Re-normalize ``q`` after applying gradient updates, or use a unit-length
    parameterization.

    All arguments must have the same scalar type. For construction in the Python scope, use
    :class:`warp.transform`, :class:`warp.transformh`, or :class:`warp.transformd`.

    Args:
        p: Translation vector in ``(x, y, z)`` order, added after applying the rotation.
        q: Rotation quaternion in ``(x, y, z, w)`` order, applied before the translation. It must
            have unit length.
        dtype: Scalar type of the components, inferred from ``p`` and ``q`` when omitted.

    Returns:
        The transformation, stored as ``(p.x, p.y, p.z, q.x, q.y, q.z, q.w)``, which maps ``x`` to
        ``quat_rotate(q, x) + p``.

    Example:

        .. testcode::

            @wp.kernel
            def make_transforms(out: wp.array[wp.transform]):
                q = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), wp.pi / 2.0)
                out[0] = wp.transformation(wp.vec3(1.0, 2.0, 3.0), q)
                out[1] = wp.transformation(wp.vec3(1.0, 2.0, 3.0))  # identity rotation
                out[2] = wp.transformation(1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0)  # from components

            out = wp.empty(3, dtype=wp.transform)
            wp.launch(make_transforms, dim=1, outputs=[out])
            print(np.round(out.numpy(), 3))

        .. testoutput::

            [[1.    2.    3.    0.    0.    0.707 0.707]
             [1.    2.    3.    0.    0.    0.    1.   ]
             [1.    2.    3.    0.    0.    0.    1.   ]]""",
    export=False,
)


add_builtin(
    "transformation",
    input_types={"*args": Float, "dtype": Float},
    defaults={"dtype": None},
    variadic=True,
    initializer_list_func=lambda arg_types, arg_values: len(arg_types.get("args", ())) > 1,
    value_func=transformation_value_func,
    export_func=lambda input_types: {k: v for k, v in input_types.items() if k not in ("dtype")},
    dispatch_func=transformation_dispatch_func,
    native_func="transform_t",
    doc="""Construct a transformation from component values.

    One scalar fills all seven components. Seven scalars specify ``(px, py, pz, qx, qy, qz, qw)``
    and must have the same type. With no arguments, all components are zero, including the
    quaternion; use :func:`~warp.transform_identity` for an identity.

    See the ``wp.transformation(p, q)`` overload for an example.

    Args:
        args: No arguments, one scalar, or seven scalar components.
        dtype: Scalar type of the components, inferred from the arguments when omitted.

    Returns:
        The transformation.""",
    group="Spatial Math",
    export=False,
)


def transform_identity_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        # return transformation(dtype=Float)
        return transformf

    dtype = arg_types.get("dtype", float32)
    return transformation(dtype=dtype)


def transform_identity_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    # We're in the codegen stage where we emit the code calling the built-in.
    # Further validate the given argument values if needed and map them
    # to the underlying C++ function's runtime and template params.

    dtype = return_type._wp_scalar_type_

    func_args = ()
    template_args = (dtype,)
    return (func_args, template_args)


add_builtin(
    "transform_identity",
    input_types={"dtype": Float},
    defaults={"dtype": None},
    value_func=transform_identity_value_func,
    export_func=lambda input_types: {},
    dispatch_func=transform_identity_dispatch_func,
    group="Transformations",
    doc="""Construct an identity transform with zero translation and identity rotation.

    The result is neutral under composition and leaves points and vectors unchanged. Unlike a
    zero-argument :func:`~warp.transformation`, it contains a valid rotation quaternion.

    Args:
        dtype: Scalar type of the components. Defaults to ``float32``.

    Returns:
        The identity transformation.

    Example:

        .. testcode::

            @wp.kernel
            def reset(out: wp.array[wp.transform]):
                i = wp.tid()
                out[i] = wp.transform_identity()

            out = wp.empty(2, dtype=wp.transform)
            wp.launch(reset, dim=out.shape, outputs=[out])
            print(out.numpy())

        .. testoutput::

            [[0. 0. 0. 0. 0. 0. 1.]
             [0. 0. 0. 0. 0. 0. 1.]]""",
    export=True,
    is_differentiable=False,
)

add_builtin(
    "transform_get_translation",
    input_types={"xform": transformation(dtype=Float)},
    value_func=lambda arg_types, arg_values: vector(length=3, dtype=float_infer_type(arg_types)),
    group="Transformations",
    doc="""Return the translation component of ``xform`` (``xform.p``).

    Args:
        xform: Transformation to read from.

    Returns:
        The translation from components 0 through 2 of ``xform``, as a 3D vector of the same scalar
        type as ``xform``.

    Example:

        .. testcode::

            @wp.kernel
            def split(
                xforms: wp.array[wp.transform],
                translations: wp.array[wp.vec3],
                rotations: wp.array[wp.quat],
            ):
                i = wp.tid()
                translations[i] = wp.transform_get_translation(xforms[i])
                rotations[i] = wp.transform_get_rotation(xforms[i])

            xform = wp.transform(wp.vec3(1.0, 2.0, 3.0), wp.quat_rpy(0.0, 0.0, wp.pi / 2.0))
            xforms = wp.array([xform], dtype=wp.transform)
            translations = wp.empty(1, dtype=wp.vec3)
            rotations = wp.empty(1, dtype=wp.quat)
            wp.launch(split, dim=1, inputs=[xforms], outputs=[translations, rotations])
            print(np.round(translations.numpy(), 3))
            print(np.round(rotations.numpy(), 3))

        .. testoutput::

            [[1. 2. 3.]]
            [[0.    0.    0.707 0.707]]""",
)
add_builtin(
    "transform_get_rotation",
    input_types={"xform": transformation(dtype=Float)},
    value_func=lambda arg_types, arg_values: quaternion(dtype=float_infer_type(arg_types)),
    group="Transformations",
    doc="""Return the rotation component of ``xform`` (``xform.q``).

    The quaternion is returned as stored, in ``(x, y, z, w)`` order, without normalization.

    Args:
        xform: Transformation to read from.

    Returns:
        The rotation from components 3 through 6 of ``xform``, as a quaternion of the same scalar
        type as ``xform``.

    See :func:`~warp.transform_get_translation` for a usage example.""",
)
add_builtin(
    "transform_set_translation",
    input_types={"xform": transformation(dtype=Float), "p": vector(length=3, dtype=Float)},
    value_type=None,
    group="Transformations",
    doc="""Set the translational part of the transform ``xform`` in place, leaving its rotation unchanged.

    In a kernel, ``xform.p = p`` is equivalent.

    Do not pass an array element directly: ``wp.transform_set_translation(xforms[i], p)`` modifies
    a discarded copy and contributes no gradients. Use ``xforms[i].p = p``, or load, modify, and
    store the element.

    Args:
        xform: Transformation to modify in place.
        p: New translation.

    Example:

        .. testcode::

            @wp.kernel
            def offset(xforms: wp.array[wp.transform], out: wp.array[wp.transform]):
                i = wp.tid()
                xform = xforms[i]
                wp.transform_set_translation(xform, wp.vec3(0.0, 0.0, 1.0))
                wp.transform_set_rotation(xform, wp.quat_identity())
                out[i] = xform

            xform = wp.transform(wp.vec3(1.0, 2.0, 3.0), wp.quat_rpy(0.0, 0.0, wp.pi / 2.0))
            xforms = wp.array([xform], dtype=wp.transform)
            out = wp.empty(1, dtype=wp.transform)
            wp.launch(offset, dim=1, inputs=[xforms], outputs=[out])
            print(np.round(out.numpy(), 3))

        .. testoutput::

            [[0. 0. 1. 0. 0. 0. 1.]]""",
)
add_builtin(
    "transform_set_rotation",
    input_types={"xform": transformation(dtype=Float), "q": quaternion(dtype=Float)},
    value_type=None,
    group="Transformations",
    doc="""Set the rotational part of the transform ``xform`` in place, leaving its translation unchanged.

    ``q`` is not normalized. In a kernel, ``xform.q = q`` is equivalent. See
    :func:`~warp.transform_set_translation` for the array-element caveat.

    Args:
        xform: Transformation to modify in place.
        q: New rotation, expected to be a unit quaternion in ``(x, y, z, w)`` order.

    See :func:`~warp.transform_set_translation` for a usage example.""",
)
# performs a copy internally if wp.config.enable_vector_component_overwrites is True
add_builtin(
    "transform_set_translation_copy",
    input_types={"xform": transformation(dtype=Float), "p": vector(length=3, dtype=Float)},
    value_type=transformation(dtype=Float),
    group="Transformations",
    doc="""Return a copy of the transform ``xform`` with its translational part set to ``p``.

    Counterpart of :func:`~warp.transform_set_translation` for the copy-on-write lowering selected
    by ``wp.config.enable_vector_component_overwrites``.

    .. note::

        Currently unusable: the return type is declared generic, so it never resolves to the scalar
        type of ``xform`` and the result cannot be stored or passed on. No lowering emits this
        built-in today.

    Args:
        xform: Transformation to copy.
        p: New translation of the copy.

    Returns:
        The modified copy.""",
    hidden=True,
    export=False,
)
# performs a copy internally if wp.config.enable_vector_component_overwrites is True
add_builtin(
    "transform_set_rotation_copy",
    input_types={"xform": transformation(dtype=Float), "q": quaternion(dtype=Float)},
    value_type=transformation(dtype=Float),
    group="Transformations",
    doc="""Return a copy of the transform ``xform`` with its rotational part set to ``q``.

    ``q`` is not normalized. Counterpart of :func:`~warp.transform_set_rotation` for the
    copy-on-write lowering selected by ``wp.config.enable_vector_component_overwrites``, and subject
    to the same limitation as :func:`~warp.transform_set_translation_copy`: currently unusable,
    since its return type never resolves to the scalar type of ``xform``.

    Args:
        xform: Transformation to copy.
        q: New rotation of the copy, expected to be a unit quaternion in ``(x, y, z, w)`` order.

    Returns:
        The modified copy.""",
    hidden=True,
    export=False,
)
add_builtin(
    "transform_multiply",
    input_types={"a": transformation(dtype=Float), "b": transformation(dtype=Float)},
    value_func=lambda arg_types, arg_values: transformation(dtype=float_infer_type(arg_types)),
    group="Transformations",
    doc="""Return the composition of transformations ``a`` and ``b``, applying ``b`` before ``a``.

    With unit quaternions, the operation is associative but not commutative, and
    ``transform_point(a * b, x) == transform_point(a, transform_point(b, x))``. Non-unit
    quaternions may distort and invalidate these identities.

    Args:
        a: Outer transformation, applied second.
        b: Inner transformation, applied first.

    Returns:
        The composed transformation, with translation ``a.p + quat_rotate(a.q, b.p)`` and rotation
        ``a.q * b.q``.

    Example:

        .. testcode::

            @wp.kernel
            def compose(
                a: wp.array[wp.transform], b: wp.array[wp.transform], out: wp.array[wp.transform]
            ):
                i = wp.tid()
                out[i] = wp.transform_multiply(a[i], b[i])

            # a turns a quarter turn about the z axis and shifts along x, b only shifts along x
            a = wp.array([wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_rpy(0.0, 0.0, wp.pi / 2.0))],
                         dtype=wp.transform)
            b = wp.array([wp.transform(wp.vec3(2.0, 0.0, 0.0), wp.quat_identity())], dtype=wp.transform)
            out = wp.empty(1, dtype=wp.transform)
            wp.launch(compose, dim=1, inputs=[a, b], outputs=[out])
            print(np.round(out.numpy(), 3))

        .. testoutput::

            [[1.    2.    0.    0.    0.    0.707 0.707]]""",
)
add_builtin(
    "transform_point",
    input_types={"xform": transformation(dtype=Float), "point": vector(length=3, dtype=Float)},
    value_func=lambda arg_types, arg_values: vector(length=3, dtype=float_infer_type(arg_types)),
    group="Transformations",
    doc="""Return ``point`` transformed by ``xform``, with rotation applied before translation.

    ``xform.q`` must have unit length; otherwise the result may distort. Use
    :func:`~warp.transform_vector` to transform directions.

    Args:
        xform: Transformation to apply.
        point: Point to transform.

    Returns:
        ``quat_rotate(xform.q, point) + xform.p``, equivalent to using homogeneous coordinate
        ``w = 1``.

    Example:

        .. testcode::

            @wp.kernel
            def apply(
                xform: wp.transform,
                points: wp.array[wp.vec3],
                out_points: wp.array[wp.vec3],
                out_vectors: wp.array[wp.vec3],
            ):
                i = wp.tid()
                out_points[i] = wp.transform_point(xform, points[i])
                out_vectors[i] = wp.transform_vector(xform, points[i])

            xform = wp.transform(wp.vec3(0.0, 0.0, 5.0), wp.quat_rpy(0.0, 0.0, wp.pi / 2.0))
            points = wp.array([wp.vec3(1.0, 2.0, 0.0)], dtype=wp.vec3)
            out_points = wp.empty(1, dtype=wp.vec3)
            out_vectors = wp.empty(1, dtype=wp.vec3)
            wp.launch(apply, dim=1, inputs=[xform, points], outputs=[out_points, out_vectors])
            print(np.round(out_points.numpy(), 3))  # rotated and translated
            print(np.round(out_vectors.numpy(), 3))  # rotated only

        .. testoutput::

            [[-2.  1.  5.]]
            [[-2.  1.  0.]]""",
)
add_builtin(
    "transform_point",
    input_types={"mat": matrix(shape=(4, 4), dtype=Float), "point": vector(length=3, dtype=Float)},
    value_func=lambda arg_types, arg_values: vector(length=3, dtype=float_infer_type(arg_types)),
    group="Vector Math",
    doc="""Return ``point`` transformed by the 4x4 matrix ``mat``, using homogeneous coordinate ``w = 1``.

    The fourth component is discarded without a perspective divide. Matrices that use row-vector
    conventions, such as those from USD, must be transposed. Use :func:`~warp.transform_vector` to
    transform directions.

    Args:
        mat: Transformation matrix, applied to a column vector.
        point: Point to transform.

    Returns:
        The first three components of ``mat * (point.x, point.y, point.z, 1)``.

    Example:

        .. testcode::

            @wp.kernel
            def apply(
                mat: wp.mat44,
                points: wp.array[wp.vec3],
                out_points: wp.array[wp.vec3],
                out_vectors: wp.array[wp.vec3],
            ):
                i = wp.tid()
                out_points[i] = wp.transform_point(mat, points[i])
                out_vectors[i] = wp.transform_vector(mat, points[i])

            # scale by 2 along x and translate by 5 along z
            mat = wp.mat44(2.0, 0.0, 0.0, 0.0,
                           0.0, 1.0, 0.0, 0.0,
                           0.0, 0.0, 1.0, 5.0,
                           0.0, 0.0, 0.0, 1.0)
            points = wp.array([wp.vec3(1.0, 2.0, 3.0)], dtype=wp.vec3)
            out_points = wp.empty(1, dtype=wp.vec3)
            out_vectors = wp.empty(1, dtype=wp.vec3)
            wp.launch(apply, dim=1, inputs=[mat, points], outputs=[out_points, out_vectors])
            print(out_points.numpy())  # translation included
            print(out_vectors.numpy())  # translation ignored

        .. testoutput::

            [[2. 2. 8.]]
            [[2. 2. 3.]]""",
)
add_builtin(
    "transform_vector",
    input_types={"xform": transformation(dtype=Float), "vec": vector(length=3, dtype=Float)},
    value_func=lambda arg_types, arg_values: vector(length=3, dtype=float_infer_type(arg_types)),
    group="Transformations",
    doc="""Return ``vec`` transformed by the rotation of ``xform``, ignoring its translation.

    ``xform.q`` must have unit length; otherwise the result may distort. Use
    :func:`~warp.transform_point` to transform positions.

    Args:
        xform: Transformation whose rotation is applied.
        vec: Direction vector to transform, which need not be normalized.

    Returns:
        ``quat_rotate(xform.q, vec)``, equivalent to using homogeneous coordinate ``w = 0``.

    See :func:`~warp.transform_point` for a usage example.""",
)
add_builtin(
    "transform_vector",
    input_types={"mat": matrix(shape=(4, 4), dtype=Float), "vec": vector(length=3, dtype=Float)},
    value_func=lambda arg_types, arg_values: vector(length=3, dtype=float_infer_type(arg_types)),
    group="Vector Math",
    doc="""Return ``vec`` transformed by the 4x4 matrix ``mat``, using homogeneous coordinate ``w = 0``.

    Matrices that use row-vector conventions, such as those from USD, must be transposed. When
    ``mat`` contains non-uniform scale, transform normals using the inverse transpose of its
    upper-left 3x3 linear component, then normalize the result. Use :func:`~warp.transform_point`
    to transform positions.

    Args:
        mat: Transformation matrix, applied to a column vector.
        vec: Direction vector to transform, which need not be normalized.

    Returns:
        The first three components of ``mat * (vec.x, vec.y, vec.z, 0)``, ignoring translation.

    See :func:`~warp.transform_point` for a usage example.""",
)
add_builtin(
    "transform_inverse",
    input_types={"xform": transformation(dtype=Float)},
    value_func=sametypes_create_value_func(transformation(dtype=Float)),
    group="Transformations",
    doc="""Return the inverse of ``xform``.

    The inverse maps points transformed by ``xform`` back to their original coordinate frame.
    Because :func:`~warp.quat_inverse` returns the conjugate, ``xform.q`` must have unit length;
    normalize it first if needed.

    Args:
        xform: Transformation to invert. Its rotation quaternion must have unit length.

    Returns:
        The inverse transformation, with rotation ``quat_inverse(xform.q)`` and translation
        ``-quat_rotate(quat_inverse(xform.q), xform.p)``.

    Example:

        .. testcode::

            @wp.kernel
            def to_local(
                xform: wp.transform, points: wp.array[wp.vec3], out: wp.array[wp.vec3]
            ):
                i = wp.tid()
                out[i] = wp.transform_point(wp.transform_inverse(xform), points[i])

            xform = wp.transform(wp.vec3(0.0, 0.0, 5.0), wp.quat_rpy(0.0, 0.0, wp.pi / 2.0))
            points = wp.array([wp.vec3(-2.0, 1.0, 8.0)], dtype=wp.vec3)
            out = wp.empty(1, dtype=wp.vec3)
            wp.launch(to_local, dim=1, inputs=[xform, points], outputs=[out])
            print(np.round(out.numpy(), 3))

        .. testoutput::

            [[1. 2. 3.]]""",
)
# ---------------------------------
# Spatial Math


def spatial_vector_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return vector(length=6, dtype=Float)

    dtype = arg_values.get("dtype", None)

    variadic_arg_types = tuple(v for k, v in arg_types.items() if k != "dtype")
    variadic_arg_count = len(variadic_arg_types)
    if variadic_arg_count == 0:
        if dtype is None:
            dtype = float32
    elif variadic_arg_count == 2:
        if any(not type_is_vector(x) for x in variadic_arg_types) or any(x._length_ != 3 for x in variadic_arg_types):
            raise RuntimeError("arguments `w` and `v` are expected to be vectors of length 3")
    elif variadic_arg_count != 6:
        raise RuntimeError("2 vectors or 6 scalar values are expected when constructing a spatial vector")

    if variadic_arg_count:
        try:
            value_type = float_infer_type(variadic_arg_types)
        except RuntimeError:
            raise RuntimeError("all values given when constructing a spatial vector must have the same type") from None

        if dtype is None:
            dtype = value_type
        elif not warp._src.types.scalars_equal(value_type, dtype):
            raise RuntimeError(
                f"all values used to initialize this spatial vector are expected to be of the type `{dtype.__name__}`"
            )

    return vector(length=6, dtype=dtype)


def spatial_vector_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    # We're in the codegen stage where we emit the code calling the built-in.
    # Further validate the given argument values if needed and map them
    # to the underlying C++ function's runtime and template params.

    length = return_type._length_
    dtype = return_type._wp_scalar_type_

    variadic_args = tuple(v for k, v in args.items() if k != "dtype")

    func_args = variadic_args
    template_args = (length, dtype)
    return (func_args, template_args)


add_builtin(
    "spatial_vector",
    input_types={"dtype": Float},
    defaults={"dtype": None},
    value_func=spatial_vector_value_func,
    export_func=lambda input_types: {k: v for k, v in input_types.items() if k != "dtype"},
    dispatch_func=spatial_vector_dispatch_func,
    native_func="vec_t",
    group="Spatial Math",
    doc="""Return a zero 6D spatial vector.

    See the ``wp.spatial_vector(w, v)`` overload for an example.

    Args:
        dtype: Scalar type of the components. Defaults to ``float32``.

    Returns:
        The zero spatial vector.""",
    export=False,
)


add_builtin(
    "spatial_vector",
    input_types={"w": vector(length=3, dtype=Float), "v": vector(length=3, dtype=Float), "dtype": Float},
    defaults={"dtype": None},
    value_func=spatial_vector_value_func,
    export_func=lambda input_types: {k: v for k, v in input_types.items() if k != "dtype"},
    dispatch_func=spatial_vector_dispatch_func,
    native_func="vec_t",
    group="Spatial Math",
    doc="""Construct a 6D spatial vector from the two 3D vectors ``w`` and ``v``.

    A spatial vector can represent a twist ``(angular velocity, linear velocity)`` or a wrench
    ``(torque, force)``. Warp does not distinguish these interpretations at the type level. Both
    vectors must have the same scalar type.

    Args:
        w: First 3D part: angular velocity for a twist or torque for a wrench.
        v: Last 3D part: linear velocity for a twist or force for a wrench.
        dtype: Scalar type of the components, inferred from ``w`` and ``v`` when omitted.

    Returns:
        The spatial vector ``(w.x, w.y, w.z, v.x, v.y, v.z)``.

    Example:

        .. testcode::

            @wp.kernel
            def make_twists(out: wp.array[wp.spatial_vector]):
                # spinning about the z axis while moving along x
                out[0] = wp.spatial_vector(wp.vec3(0.0, 0.0, 2.0), wp.vec3(1.0, 0.0, 0.0))
                out[1] = wp.spatial_vector(0.0, 0.0, 2.0, 1.0, 0.0, 0.0)

            out = wp.empty(2, dtype=wp.spatial_vector)
            wp.launch(make_twists, dim=1, outputs=[out])
            print(out.numpy())

        .. testoutput::

            [[0. 0. 2. 1. 0. 0.]
             [0. 0. 2. 1. 0. 0.]]""",
    export=False,
)

add_builtin(
    "spatial_vector",
    input_types={"wx": Float, "wy": Float, "wz": Float, "vx": Float, "vy": Float, "vz": Float, "dtype": Float},
    defaults={"dtype": None},
    initializer_list_func=lambda arg_types, arg_values: True,
    value_func=spatial_vector_value_func,
    export_func=lambda input_types: {k: v for k, v in input_types.items() if k != "dtype"},
    dispatch_func=spatial_vector_dispatch_func,
    native_func="vec_t",
    group="Spatial Math",
    doc="""Construct a 6D spatial vector from six scalar components.

    See the ``wp.spatial_vector(w, v)`` overload for the twist and wrench interpretations. All
    values must have the same scalar type.

    Args:
        wx: First component of the first 3D part.
        wy: Second component of the first 3D part.
        wz: Third component of the first 3D part.
        vx: First component of the last 3D part.
        vy: Second component of the last 3D part.
        vz: Third component of the last 3D part.
        dtype: Scalar type of the components, inferred from the arguments when omitted.

    Returns:
        The spatial vector ``(wx, wy, wz, vx, vy, vz)``.

    See the ``wp.spatial_vector(w, v)`` overload for an example.""",
    export=False,
)


add_builtin(
    "spatial_adjoint",
    input_types={"r": matrix(shape=(3, 3), dtype=Float), "s": matrix(shape=(3, 3), dtype=Float)},
    value_func=lambda arg_types, arg_values: matrix(shape=(6, 6), dtype=float_infer_type(arg_types)),
    group="Spatial Math",
    doc="""Construct a 6x6 spatial matrix from the two 3x3 blocks ``r`` and ``s``.

    For a rigid transform ``(R, p)``, setting ``r = R`` and ``s = skew(p) * R`` constructs the
    matrix that maps twist ``(w, v)`` to ``(R * w, cross(p, R * w) + R * v)``. Wrenches transform
    differently from twists; use :func:`~warp.transform_wrench` to transform them.

    Args:
        r: Block placed on both diagonals.
        s: Block placed in the lower-left corner.

    Returns:
        The 6x6 block matrix ``[[r, 0], [s, r]]``.

    Example:

        .. testcode::

            @wp.kernel
            def build(out: wp.array[wp.spatial_matrix]):
                r = wp.mat33(1.0, 0.0, 0.0,
                             0.0, 1.0, 0.0,
                             0.0, 0.0, 1.0)
                s = wp.mat33(0.0, -3.0, 2.0,
                             3.0, 0.0, -1.0,
                             -2.0, 1.0, 0.0)
                out[0] = wp.spatial_adjoint(r, s)

            out = wp.empty(1, dtype=wp.spatial_matrix)
            wp.launch(build, dim=1, outputs=[out])
            print(out.numpy()[0])

        .. testoutput::

            [[ 1.  0.  0.  0.  0.  0.]
             [ 0.  1.  0.  0.  0.  0.]
             [ 0.  0.  1.  0.  0.  0.]
             [ 0. -3.  2.  1.  0.  0.]
             [ 3.  0. -1.  0.  1.  0.]
             [-2.  1.  0.  0.  0.  1.]]""",
    export=False,
)
add_builtin(
    "spatial_dot",
    input_types={"a": vector(length=6, dtype=Float), "b": vector(length=6, dtype=Float)},
    value_func=float_sametypes_value_func,
    group="Spatial Math",
    doc="""Return the dot product of two 6D spatial vectors.

    A wrench dotted with a twist gives instantaneous power. Both arguments must have the same
    scalar type.

    Args:
        a: First spatial vector.
        b: Second spatial vector.

    Returns:
        The dot product, as a scalar of the same type as the arguments.

    Example:

        .. testcode::

            @wp.kernel
            def compute_power(
                twists: wp.array[wp.spatial_vector],
                wrenches: wp.array[wp.spatial_vector],
                out: wp.array[float],
            ):
                i = wp.tid()
                out[i] = wp.spatial_dot(wrenches[i], twists[i])

            # spinning at 2 rad/s about z under a torque of 3 N.m about z
            twists = wp.array([wp.spatial_vector(0.0, 0.0, 2.0, 1.0, 0.0, 0.0)], dtype=wp.spatial_vector)
            wrenches = wp.array([wp.spatial_vector(0.0, 0.0, 3.0, 0.0, 0.0, 0.0)], dtype=wp.spatial_vector)
            out = wp.empty(1, dtype=float)
            wp.launch(compute_power, dim=1, inputs=[twists, wrenches], outputs=[out])
            print(out.numpy())

        .. testoutput::

            [6.]""",
)
add_builtin(
    "spatial_cross",
    input_types={"a": vector(length=6, dtype=Float), "b": vector(length=6, dtype=Float)},
    value_func=sametypes_create_value_func(vector(length=6, dtype=Float)),
    group="Spatial Math",
    doc="""Return the spatial cross product of ``a`` and ``b``, treating both as twists.

    The operation is antisymmetric: ``spatial_cross(a, b) == -spatial_cross(b, a)``. It computes
    velocity-product terms used in spatial-acceleration calculations for moving coordinate frames.
    Use :func:`~warp.spatial_cross_dual` when ``b`` is a wrench. Both arguments must have the same
    scalar type.

    Args:
        a: First spatial vector, interpreted as a twist.
        b: Second spatial vector, interpreted as a twist.

    Returns:
        The spatial vector ``(w_a x w_b, v_a x w_b + w_a x v_b)``, where
        ``a = (w_a, v_a)`` and ``b = (w_b, v_b)``.

    Example:

        .. testcode::

            @wp.kernel
            def compute_spatial_cross(
                a: wp.array[wp.spatial_vector],
                b: wp.array[wp.spatial_vector],
                out: wp.array[wp.spatial_vector],
            ):
                i = wp.tid()
                out[i] = wp.spatial_cross(a[i], b[i])

            a = wp.array([wp.spatial_vector(0.0, 0.0, 1.0, 0.0, 0.0, 0.0)], dtype=wp.spatial_vector)
            b = wp.array([wp.spatial_vector(0.0, 0.0, 0.0, 1.0, 0.0, 0.0)], dtype=wp.spatial_vector)
            out = wp.empty(1, dtype=wp.spatial_vector)
            wp.launch(compute_spatial_cross, dim=1, inputs=[a, b], outputs=[out])
            print(out.numpy())

        .. testoutput::

            [[0. 0. 0. 0. 1. 0.]]""",
)
add_builtin(
    "spatial_cross_dual",
    input_types={"a": vector(length=6, dtype=Float), "b": vector(length=6, dtype=Float)},
    value_func=sametypes_create_value_func(vector(length=6, dtype=Float)),
    group="Spatial Math",
    doc="""Return the spatial force cross product of twist ``a`` and wrench ``b``.

    This is the wrench counterpart of :func:`~warp.spatial_cross`: the second operand and result are
    both wrenches. "Dual" refers to the wrench-twist dot product, which computes mechanical power.
    The operation is not antisymmetric, so its operands are not interchangeable. Both arguments
    must have the same scalar type.

    Args:
        a: Twist represented as a spatial vector.
        b: Wrench represented as a spatial vector.

    Returns:
        The wrench ``(w x n + v x f, w x f)``, where ``a = (w, v)`` and ``b = (n, f)``.

    Example:

        .. testcode::

            @wp.kernel
            def compute_spatial_cross_dual(
                twists: wp.array[wp.spatial_vector],
                wrenches: wp.array[wp.spatial_vector],
                out: wp.array[wp.spatial_vector],
            ):
                i = wp.tid()
                out[i] = wp.spatial_cross_dual(twists[i], wrenches[i])

            twists = wp.array([wp.spatial_vector(0.0, 0.0, 1.0, 1.0, 0.0, 0.0)], dtype=wp.spatial_vector)
            wrenches = wp.array([wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 1.0, 0.0)], dtype=wp.spatial_vector)
            out = wp.empty(1, dtype=wp.spatial_vector)
            wp.launch(compute_spatial_cross_dual, dim=1, inputs=[twists, wrenches], outputs=[out])
            print(out.numpy())

        .. testoutput::

            [[ 0.  0.  1. -1.  0.  0.]]""",
)

add_builtin(
    "spatial_top",
    input_types={"svec": vector(length=6, dtype=Float)},
    value_func=lambda arg_types, arg_values: (
        vector(length=3, dtype=Float)
        if arg_types is None
        else vector(length=3, dtype=arg_types["svec"]._wp_scalar_type_)
    ),
    group="Spatial Math",
    doc="""Return the angular velocity or torque stored in ``svec``.

    See :func:`~warp.spatial_bottom` to access the linear velocity or force stored in components 3
    through 5.

    Args:
        svec: Spatial vector to read from.

    Returns:
        The angular velocity or torque from components 0 through 2 of ``svec``, as a 3D vector of
        the same scalar type.

    Example:

        .. testcode::

            @wp.kernel
            def split(
                twists: wp.array[wp.spatial_vector],
                angular: wp.array[wp.vec3],
                linear: wp.array[wp.vec3],
            ):
                i = wp.tid()
                angular[i] = wp.spatial_top(twists[i])
                linear[i] = wp.spatial_bottom(twists[i])

            twists = wp.array([wp.spatial_vector(0.0, 0.0, 2.0, 1.0, 0.0, 0.0)], dtype=wp.spatial_vector)
            angular = wp.empty(1, dtype=wp.vec3)
            linear = wp.empty(1, dtype=wp.vec3)
            wp.launch(split, dim=1, inputs=[twists], outputs=[angular, linear])
            print(angular.numpy())
            print(linear.numpy())

        .. testoutput::

            [[0. 0. 2.]]
            [[1. 0. 0.]]""",
)
add_builtin(
    "spatial_bottom",
    input_types={"svec": vector(length=6, dtype=Float)},
    value_func=lambda arg_types, arg_values: (
        vector(length=3, dtype=Float)
        if arg_types is None
        else vector(length=3, dtype=arg_types["svec"]._wp_scalar_type_)
    ),
    group="Spatial Math",
    doc="""Return the linear velocity or force stored in ``svec``.

    See :func:`~warp.spatial_top` to access the angular velocity or torque stored in components 0
    through 2.

    Args:
        svec: Spatial vector to read from.

    Returns:
        Components 3 through 5 of ``svec``, as a 3D vector of the same scalar type.

    See :func:`~warp.spatial_top` for a usage example.""",
)

# ------------------
# Tile-based primitives


def tile_zeros_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    shape = extract_tuple(arg_values["shape"], as_constant=True)

    if None in shape:
        raise ValueError("Tile functions require shape to be a compile time constant.")

    if "dtype" not in arg_values:
        raise TypeError("tile_zeros() missing required keyword argument 'dtype'")

    if "storage" not in arg_values:
        raise TypeError("tile_zeros() missing required keyword argument 'storage'")

    if arg_values["storage"] not in {"shared", "register"}:
        raise ValueError(f"Invalid value for 'storage': {arg_values['storage']!r}. Expected 'shared' or 'register'.")

    dtype = arg_values["dtype"]

    return tile(dtype=dtype, shape=shape, storage=arg_values["storage"])


def tile_zeros_dispatch_func(arg_types: Mapping[str, type], return_type: Any, arg_values: Mapping[str, Var]):
    shape = extract_tuple(arg_values["shape"], as_constant=True)

    if None in shape:
        raise ValueError("Tile functions require shape to be a compile time constant.")

    dtype_var = arg_values["dtype"]
    dtype = dtype_var.constant if isinstance(dtype_var, Var) else dtype_var

    template_args = []
    template_args.append(dtype)
    template_args.extend(shape)

    return ([], template_args)


add_builtin(
    "tile_zeros",
    input_types={"shape": tuple[int, ...], "dtype": Any, "storage": str},
    defaults={"storage": "register", "dtype": float},
    value_func=tile_zeros_value_func,
    dispatch_func=tile_zeros_dispatch_func,
    variadic=False,
    is_differentiable=False,
    doc="""Allocate a tile of zero-initialized items.

    Every element is set to the zero value of ``dtype``. Scalar, vector, matrix, and
    Warp struct element types are all zero-filled component-wise.

    Args:
        shape: Shape of the output tile. Must be a compile-time constant.
        dtype: Data type of output tile's elements. Must be a compile-time constant.
        storage: The storage location for the tile: ``"register"`` for registers or
            ``"shared"`` for shared memory. Must be a compile-time constant.

    Returns:
        A zero-initialized tile with the requested shape and data type.

    Example:

        .. testcode::

            @wp.kernel
            def add_tiles(a: wp.array[float], b: wp.array[float], out: wp.array[float]):
                total = wp.tile_zeros(shape=(4,), dtype=float)
                total += wp.tile_load(a, shape=(4,))
                total += wp.tile_load(b, shape=(4,))
                wp.tile_store(out, total)

            a = wp.array([1.0, 2.0, 3.0, 4.0], dtype=float)
            b = wp.array([10.0, 20.0, 30.0, 40.0], dtype=float)
            out = wp.zeros(4, dtype=float)

            wp.launch_tiled(add_tiles, dim=1, inputs=[a, b], outputs=[out], block_dim=2)

            print(out.numpy())

        .. testoutput::

            [11. 22. 33. 44.]""",
    group="Tile Primitives",
    export=False,
)

# overload for scalar shape
add_builtin(
    "tile_zeros",
    input_types={"shape": int, "dtype": Any, "storage": str},
    defaults={"storage": "register", "dtype": float},
    value_func=tile_zeros_value_func,
    dispatch_func=tile_zeros_dispatch_func,
    variadic=False,
    is_differentiable=False,
    doc="""Allocate a tile of zero-initialized items.

    Overload for 1D tiles: ``shape`` is the number of elements, equivalent to passing ``(shape,)``.
    See the ``wp.tile_zeros(shape=(m, n))`` overload for usage details and an example.""",
    group="Tile Primitives",
    export=False,
)


def tile_ones_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    shape = extract_tuple(arg_values["shape"], as_constant=True)

    if None in shape:
        raise ValueError("Tile functions require shape to be a compile time constant.")

    if "dtype" not in arg_values:
        raise TypeError("tile_ones() missing required keyword argument 'dtype'")

    if "storage" not in arg_values:
        raise TypeError("tile_ones() missing required keyword argument 'storage'")

    if arg_values["storage"] not in {"shared", "register"}:
        raise ValueError(f"Invalid value for 'storage': {arg_values['storage']!r}. Expected 'shared' or 'register'.")

    dtype = arg_values["dtype"]
    if type_is_struct(dtype):
        raise TypeError("tile_ones() does not support Warp struct dtypes; use tile_full() with an explicit value")

    return tile(dtype=dtype, shape=shape, storage=arg_values["storage"])


def tile_ones_dispatch_func(arg_types: Mapping[str, type], return_type: Any, arg_values: Mapping[str, Var]):
    shape = extract_tuple(arg_values["shape"], as_constant=True)

    if None in shape:
        raise ValueError("Tile functions require shape to be a compile time constant.")

    dtype_var = arg_values["dtype"]
    dtype = dtype_var.constant if isinstance(dtype_var, Var) else dtype_var

    template_args = []
    template_args.append(dtype)
    template_args.extend(shape)

    return ([], template_args)


add_builtin(
    "tile_ones",
    input_types={"shape": tuple[int, ...], "dtype": Any, "storage": str},
    defaults={"dtype": float, "storage": "register"},
    value_func=tile_ones_value_func,
    dispatch_func=tile_ones_dispatch_func,
    is_differentiable=False,
    doc="""Allocate a tile of one-initialized items.

    Every element is initialized with ``dtype(1)``. For vector and matrix element types
    this sets *every* component to one - it does not produce an identity matrix. For
    quaternion element types ``dtype(1)`` sets only the first component, giving
    ``(1, 0, 0, 0)``. Warp struct element types are rejected; use
    :func:`~warp.tile_full` with a value of the struct type instead.

    Args:
        shape: Shape of the output tile. Must be a compile-time constant.
        dtype: Data type of output tile's elements. Must be a compile-time constant.
        storage: The storage location for the tile: ``"register"`` for registers or
            ``"shared"`` for shared memory. Must be a compile-time constant.

    Returns:
        A tile with the requested shape whose elements are all ``dtype(1)``.

    Example:

        .. testcode::

            @wp.kernel
            def multiply_tiles(a: wp.array[float], b: wp.array[float], out: wp.array[float]):
                total = wp.tile_ones(shape=(4,), dtype=float)
                total *= wp.tile_load(a, shape=(4,))
                total *= wp.tile_load(b, shape=(4,))
                wp.tile_store(out, total)

            a = wp.array([1.0, 2.0, 3.0, 4.0], dtype=float)
            b = wp.array([10.0, 20.0, 30.0, 40.0], dtype=float)
            out = wp.zeros(4, dtype=float)

            wp.launch_tiled(multiply_tiles, dim=1, inputs=[a, b], outputs=[out], block_dim=2)

            print(out.numpy())

        .. testoutput::

            [ 10.  40.  90. 160.]""",
    group="Tile Primitives",
    export=False,
)

# overload for scalar shape
add_builtin(
    "tile_ones",
    input_types={"shape": int, "dtype": Any, "storage": str},
    defaults={"dtype": float, "storage": "register"},
    value_func=tile_ones_value_func,
    dispatch_func=tile_ones_dispatch_func,
    is_differentiable=False,
    doc="""Allocate a tile of one-initialized items.

    Overload for 1D tiles: ``shape`` is the number of elements, equivalent to passing ``(shape,)``.
    See the ``wp.tile_ones(shape=(m, n))`` overload for usage details and an example.""",
    group="Tile Primitives",
    export=False,
)


def tile_empty_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    shape = extract_tuple(arg_values["shape"], as_constant=True)

    if None in shape:
        raise ValueError("Tile functions require shape to be a compile time constant.")

    if "dtype" not in arg_values:
        raise TypeError("tile_empty() missing required keyword argument 'dtype'")

    if "storage" not in arg_values:
        raise TypeError("tile_empty() missing required keyword argument 'storage'")

    if arg_values["storage"] not in {"shared", "register"}:
        raise ValueError(f"Invalid value for 'storage': {arg_values['storage']!r}. Expected 'shared' or 'register'.")

    dtype = arg_values["dtype"]

    return tile(dtype=dtype, shape=shape, storage=arg_values["storage"])


def tile_empty_dispatch_func(arg_types: Mapping[str, type], return_type: Any, arg_values: Mapping[str, Var]):
    shape = extract_tuple(arg_values["shape"], as_constant=True)

    if None in shape:
        raise ValueError("Tile functions require shape to be a compile time constant.")

    dtype_var = arg_values["dtype"]
    dtype = dtype_var.constant if isinstance(dtype_var, Var) else dtype_var

    template_args = []
    template_args.append(dtype)
    template_args.extend(shape)

    return ([], template_args)


add_builtin(
    "tile_empty",
    input_types={"shape": tuple[int, ...], "dtype": Any, "storage": str},
    defaults={"storage": "register", "dtype": float},
    value_func=tile_empty_value_func,
    dispatch_func=tile_empty_dispatch_func,
    variadic=False,
    is_differentiable=False,
    doc="""Allocate a tile of uninitialized items.

    The tile's contents are undefined; overwrite every element before any read. This
    matches the semantics of ``numpy.empty``.

    Because it skips initialization, ``tile_empty`` can avoid unnecessary stores
    when every element will be overwritten, especially for ``"shared"`` tiles. For
    accumulator patterns (``a += ...``), use :func:`~warp.tile_zeros` instead.

    Args:
        shape: Shape of the output tile. Must be a compile-time constant.
        dtype: Data type of output tile's elements. Must be a compile-time constant.
        storage: The storage location for the tile: ``"register"`` for registers or
            ``"shared"`` for shared memory. Must be a compile-time constant.

    Returns:
        An uninitialized tile with the requested shape and data type.

    Example:

        .. testcode::

            @wp.kernel
            def concatenate(a: wp.array[float], b: wp.array[float], out: wp.array[float]):
                # every element is written below, so skipping initialization is safe
                t = wp.tile_empty(shape=(8,), dtype=float, storage="shared")
                wp.tile_assign(t, wp.tile_load(a, shape=(4,)), offset=(0,))
                wp.tile_assign(t, wp.tile_load(b, shape=(4,)), offset=(4,))
                wp.tile_store(out, t)

            a = wp.array([1.0, 2.0, 3.0, 4.0], dtype=float)
            b = wp.array([10.0, 20.0, 30.0, 40.0], dtype=float)
            out = wp.zeros(8, dtype=float)

            wp.launch_tiled(concatenate, dim=1, inputs=[a, b], outputs=[out], block_dim=4)

            print(out.numpy())

        .. testoutput::

            [ 1.  2.  3.  4. 10. 20. 30. 40.]""",
    group="Tile Primitives",
    export=False,
)

# overload for scalar shape
add_builtin(
    "tile_empty",
    input_types={"shape": int, "dtype": Any, "storage": str},
    defaults={"storage": "register", "dtype": float},
    value_func=tile_empty_value_func,
    dispatch_func=tile_empty_dispatch_func,
    variadic=False,
    is_differentiable=False,
    doc="""Allocate a tile of uninitialized items.

    Overload for 1D tiles: ``shape`` is the number of elements, equivalent to passing ``(shape,)``.
    See the ``wp.tile_empty(shape=(m, n))`` overload for usage details and an example.""",
    group="Tile Primitives",
    export=False,
)


def tile_full_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    shape = extract_tuple(arg_values["shape"], as_constant=True)

    if None in shape:
        raise ValueError("Tile functions require shape to be a compile time constant.")

    if "value" not in arg_values:
        raise TypeError("tile_full() missing required keyword argument 'value'")

    if "storage" not in arg_values:
        raise TypeError("tile_full() missing required keyword argument 'storage'")

    if arg_values["storage"] not in {"shared", "register"}:
        raise ValueError(f"Invalid value for 'storage': {arg_values['storage']!r}. Expected 'shared' or 'register'.")

    value_type = arg_types["value"]

    # default the element type to the type of the value being stored, otherwise a
    # fixed default would silently convert the value or fail to compile natively
    dtype = arg_values.get("dtype")
    if dtype is None:
        dtype = value_type

    if type_is_struct(dtype) and not types_equal(value_type, dtype):
        raise TypeError(
            f"tile_full() value must have dtype {type_repr(dtype)} when filling Warp struct tile elements, got {type_repr(value_type)}"
        )
    if (type_is_composite(value_type) or type_is_struct(value_type)) and not types_equal(value_type, dtype):
        raise TypeError(
            f"tile_full() cannot convert a composite or Warp struct value of type {type_repr(value_type)} "
            f"to tile element type {type_repr(dtype)}"
        )

    return tile(dtype=dtype, shape=shape, storage=arg_values["storage"])


def tile_full_dispatch_func(arg_types: Mapping[str, type], return_type: Any, arg_values: Mapping[str, Var]):
    shape = extract_tuple(arg_values["shape"], as_constant=True)

    if None in shape:
        raise ValueError("Tile functions require shape to be a compile time constant.")

    value = arg_values["value"]

    func_args = [value]

    # `tile_full_value_func()` resolved the element type, including the case where
    # `dtype` was omitted and defaulted to the type of `value`
    template_args = []
    template_args.append(return_type.dtype)
    template_args.extend(shape)

    return (func_args, template_args)


add_builtin(
    "tile_full",
    input_types={"shape": tuple[int, ...], "value": Any, "dtype": Any, "storage": str},
    defaults={"dtype": None, "storage": "register"},
    value_func=tile_full_value_func,
    dispatch_func=tile_full_dispatch_func,
    is_differentiable=False,
    doc="""Allocate a tile filled with the specified value.

    Every element is initialized with ``value``. Omitting ``dtype`` gives a tile whose
    element type is the type of ``value``. When ``dtype`` is provided, a scalar ``value``
    is converted to it; a composite or Warp struct ``value`` must already have that type.

    Args:
        shape: Shape of the output tile. Must be a compile-time constant.
        value: Value to fill the tile with.
        dtype: Data type of output tile's elements. Must be a compile-time constant.
        storage: The storage location for the tile: ``"register"`` for registers or
            ``"shared"`` for shared memory. Must be a compile-time constant.

    Returns:
        A tile with the requested shape and data type filled with ``value``.

    Example:

        .. testcode::

            @wp.kernel
            def clamp_below(x: wp.array[float], out: wp.array[float]):
                lo = wp.tile_full(shape=(4,), value=2.0, dtype=float)
                t = wp.tile_load(x, shape=(4,))
                wp.tile_store(out, wp.tile_map(wp.max, t, lo))

            x = wp.array([1.0, 2.0, 3.0, 4.0], dtype=float)
            out = wp.zeros(4, dtype=float)

            wp.launch_tiled(clamp_below, dim=1, inputs=[x], outputs=[out], block_dim=2)

            print(out.numpy())

        .. testoutput::

            [2. 2. 3. 4.]""",
    group="Tile Primitives",
    export=False,
)


# overload for scalar shape
add_builtin(
    "tile_full",
    input_types={"shape": int, "value": Any, "dtype": Any, "storage": str},
    defaults={"dtype": None, "storage": "register"},
    value_func=tile_full_value_func,
    dispatch_func=tile_full_dispatch_func,
    is_differentiable=False,
    doc="""Allocate a tile filled with the specified value.

    Overload for 1D tiles: ``shape`` is the number of elements, equivalent to passing ``(shape,)``.
    See the ``wp.tile_full(shape=(m, n), value=value)`` overload for usage details and an
    example.""",
    group="Tile Primitives",
    export=False,
)


def tile_from_thread_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    shape = extract_tuple(arg_values["shape"], as_constant=True)

    if None in shape:
        raise ValueError("Tile functions require shape to be a compile time constant.")

    if "value" not in arg_values:
        raise TypeError("tile_from_thread() missing required keyword argument 'value'")

    if "thread_idx" not in arg_values:
        raise TypeError("tile_from_thread() missing required keyword argument 'thread_idx'")

    if arg_values["storage"] not in {"shared", "register"}:
        raise ValueError(f"Invalid value for 'storage': {arg_values['storage']!r}. Expected 'shared' or 'register'.")

    return tile(dtype=arg_types["value"], shape=shape, storage=arg_values["storage"])


def tile_from_thread_dispatch_func(arg_types: Mapping[str, type], return_type: Any, arg_values: Mapping[str, Var]):
    shape = extract_tuple(arg_values["shape"], as_constant=True)

    func_args = [arg_values["value"], arg_values["thread_idx"]]
    template_args = [return_type.dtype, *shape]

    return (func_args, template_args)


add_builtin(
    "tile_from_thread",
    input_types={"shape": tuple[int, ...], "value": Any, "thread_idx": int, "storage": str},
    defaults={"storage": "register"},
    value_func=tile_from_thread_value_func,
    dispatch_func=tile_from_thread_dispatch_func,
    is_differentiable=False,
    doc="""Allocate a tile filled with a value from a specific thread.

    This function broadcasts one thread's value to all threads in the block, then
    creates a tile filled with that broadcast value. It is useful for sharing a
    computed result (e.g. from an atomic operation) with the whole block. Every thread
    in the block must call this function.

    ``thread_idx`` is block-local: each block broadcasts from its own lane
    ``thread_idx``, and it must satisfy ``0 <= thread_idx < wp.block_dim()``. The
    resulting tile's data type is the type of ``value``.

    On CPU the effective block width is ``1`` unless
    ``wp.config.enable_cpu_blocks`` is enabled. When enabled, the requested block
    width is honored and this function broadcasts from the selected CPU lane.

    On a partial CPU block, ``thread_idx`` must identify an active lane. If the
    selected lane is inactive, no producer executes and the result is undefined.
    See :ref:`CPU Tile Semantics <cpu_tile_semantics>` for definitions of partial
    CPU blocks and active lanes.

    Args:
        shape: Shape of the output tile. Must be a compile-time constant.
        value: Per-thread value; only the value from ``thread_idx`` is used.
        thread_idx: Block-local index of the thread whose value should fill the tile.
            Must have the same value in every thread of the block.
        storage: The storage location for the tile: ``"register"`` for registers or
            ``"shared"`` for shared memory. Must be a compile-time constant.

    Returns:
        A tile with the requested shape, with the data type of ``value``, in which
        every element holds the value broadcast from ``thread_idx``.

    Example:

        Broadcasting a per-block scale factor read by a single thread. Because the
        value is read by thread ``0``, this kernel produces the same result on CPU
        and GPU.

        .. testcode::

            TILE_SIZE = 4
            TILE_THREADS = 2

            @wp.kernel
            def scale_block(scales: wp.array[float], out: wp.array[float]):
                block, lane = wp.tid()

                # only thread 0 reads the per-block scale factor
                s = float(0.0)
                if lane == 0:
                    s = scales[block]

                # broadcast thread 0's value to the whole block
                scale = wp.tile_from_thread(shape=(TILE_SIZE,), value=s, thread_idx=0)
                t = wp.tile_arange(TILE_SIZE, dtype=float)

                wp.tile_store(out, scale * t, offset=(block * TILE_SIZE,))

            scales = wp.array([1.0, 10.0], dtype=float)
            out = wp.zeros(8, dtype=float)

            wp.launch_tiled(scale_block, dim=[2], inputs=[scales], outputs=[out], block_dim=TILE_THREADS)

            print(out.numpy())

        .. testoutput::

            [ 0.  1.  2.  3.  0. 10. 20. 30.]""",
    group="Tile Primitives",
    export=False,
)


# overload for scalar shape
add_builtin(
    "tile_from_thread",
    input_types={"shape": int, "value": Any, "thread_idx": int, "storage": str},
    defaults={"storage": "register"},
    value_func=tile_from_thread_value_func,
    dispatch_func=tile_from_thread_dispatch_func,
    is_differentiable=False,
    doc="""Allocate a tile filled with a value from a specific thread.

    Overload for 1D tiles: ``shape`` is the number of elements, equivalent to passing ``(shape,)``.
    See the ``wp.tile_from_thread(shape=(m, n), value=value, thread_idx=thread_idx)`` overload for
    usage details and an example.

    On a partial CPU block, ``thread_idx`` must identify an active lane. If the
    selected lane is inactive, no producer executes and the result is undefined.
    See :ref:`CPU Tile Semantics <cpu_tile_semantics>` for definitions of partial
    CPU blocks and active lanes.""",
    group="Tile Primitives",
    export=False,
)


def tile_randi_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    shape = extract_tuple(arg_values["shape"], as_constant=True)

    if None in shape:
        raise ValueError("Tile functions require shape to be a compile time constant.")

    if "rng" not in arg_values:
        raise TypeError("tile_randi() missing required keyword argument 'rng'")

    if "storage" not in arg_values:
        raise TypeError("tile_randi() missing required keyword argument 'storage'")

    if arg_values["storage"] not in {"shared", "register"}:
        raise ValueError(f"Invalid value for 'storage': {arg_values['storage']!r}. Expected 'shared' or 'register'.")

    return tile(dtype=int, shape=shape, storage=arg_values["storage"])


def tile_randi_dispatch_func(arg_types: Mapping[str, type], return_type: Any, arg_values: Mapping[str, Var]):
    shape = extract_tuple(arg_values["shape"], as_constant=True)

    if None in shape:
        raise ValueError("Tile functions require shape to be a compile time constant.")

    rng = arg_values["rng"]

    func_args = [rng]

    has_min = "min" in arg_values
    has_max = "max" in arg_values

    if has_min != has_max:
        raise KeyError("Both 'min' and 'max' must be provided together")

    if has_min and has_max:
        min_val = arg_values["min"].constant
        max_val = arg_values["max"].constant

        if isinstance(min_val, int) and isinstance(max_val, int):
            if not (-(1 << 31) <= min_val < 1 << 31 and -(1 << 31) <= max_val < 1 << 31):
                raise ValueError("tile_randi() min and max must be representable as int32")
            if max_val <= min_val:
                raise ValueError("tile_randi() max must be greater than min")
            func_args.append(min_val)
            func_args.append(max_val)
        else:
            raise TypeError("'min' and 'max' must both be integers")

    template_args = []
    template_args.extend(shape)

    return (func_args, template_args)


add_builtin(
    "tile_randi",
    input_types={"shape": tuple[int, ...], "rng": uint32, "storage": str},
    defaults={"storage": "register"},
    value_func=tile_randi_value_func,
    dispatch_func=tile_randi_dispatch_func,
    is_differentiable=False,
    doc="""Generate a tile of random integers.

    Each element is drawn with :func:`~warp.randi` using ``rng``. Values are deterministic
    for a fixed kernel, device, and ``block_dim`` given the same ``rng``, but are not
    portable across ``block_dim`` values or between CPU and GPU (see
    :ref:`CPU Tile Semantics <cpu_tile_semantics>`).

    The call leaves ``rng`` unchanged, so two calls with the same ``rng`` in the same
    thread produce identical tiles. Pass a different ``rng`` (for example a
    :func:`~warp.rand_init` offset that is unique per block) to get different values.

    Args:
        shape: Shape of the output tile. Must be a compile-time constant.
        rng: Random number generator state, typically from :func:`~warp.rand_init`.
        storage: The storage location for the tile: ``"register"`` for registers or
            ``"shared"`` for shared memory. Must be a compile-time constant.

    Returns:
        A tile of ``int32`` elements with the requested shape, each in the range
        ``[-2^31, 2^31)`` as for :func:`~warp.randi`.

    Example:

        .. testcode::
            :skipif: wp.get_device() == "cpu" or wp.get_cuda_device_count() == 0

            TILE_M, TILE_N = 2, 2
            M, N = 2, 2
            seed = 42

            @wp.kernel
            def generate_random_integers(seed: int, x: wp.array2d[int]):
                i, j = wp.tid()
                # one distinct RNG offset per block
                rng = wp.rand_init(seed, i * N + j)
                t = wp.tile_randi(shape=(TILE_M, TILE_N), rng=rng)
                wp.tile_store(x, t, offset=(i * TILE_M, j * TILE_N))

            x = wp.zeros(shape=(M * TILE_M, N * TILE_N), dtype=int)

            wp.launch_tiled(generate_random_integers, dim=[M, N], inputs=[seed], outputs=[x], block_dim=8)

            print(x.numpy())

        .. testoutput::

            [[  798497746  1803297529  -955788638    17806966]
             [ 1788185933  1320194893  2073257406 -2009156320]
             [ -257534450 -1138585923  1145322783  -321794125]
             [-2096177388 -1835610841  1159339128  -652221052]]

        The values above are those produced on a CUDA device; a CPU launch of the same
        kernel generates a different sequence.""",
    group="Tile Primitives",
    export=False,
)

# overload for scalar shape
add_builtin(
    "tile_randi",
    input_types={"shape": int, "rng": uint32, "storage": str},
    defaults={"storage": "register"},
    value_func=tile_randi_value_func,
    dispatch_func=tile_randi_dispatch_func,
    is_differentiable=False,
    doc="""Generate a tile of random integers.

    Overload for 1D tiles: ``shape`` is the number of elements, equivalent to passing ``(shape,)``.
    See the ``wp.tile_randi(shape=(m, n), rng=rng)`` overload for usage details and an example.""",
    group="Tile Primitives",
    export=False,
)

add_builtin(
    "tile_randi",
    input_types={"shape": tuple[int, ...], "rng": uint32, "min": int, "max": int, "storage": str},
    defaults={"storage": "register"},
    value_func=tile_randi_value_func,
    dispatch_func=tile_randi_dispatch_func,
    is_differentiable=False,
    doc="""Generate a tile of random integers in the range ``[min, max)``.

    See the ``wp.tile_randi(shape=(m, n), rng=rng)`` overload for reproducibility details and a
    usage example.

    Args:
        shape: Shape of the output tile. Must be a compile-time constant.
        rng: Random number generator state, typically from :func:`~warp.rand_init`.
        min: Minimum value (inclusive). Must be a compile-time integer constant
            representable as ``int32``.
        max: Maximum value (exclusive). Must be a compile-time integer constant
            representable as ``int32`` and strictly greater than ``min``.
        storage: The storage location for the tile: ``"register"`` for registers or
            ``"shared"`` for shared memory. Must be a compile-time constant.

    Returns:
        A tile of ``int32`` elements with the requested shape, each in
        ``[min, max)``.""",
    group="Tile Primitives",
    export=False,
)

# overload for scalar shape
add_builtin(
    "tile_randi",
    input_types={"shape": int, "rng": uint32, "min": int, "max": int, "storage": str},
    defaults={"storage": "register"},
    value_func=tile_randi_value_func,
    dispatch_func=tile_randi_dispatch_func,
    is_differentiable=False,
    doc="""Generate a tile of random integers in the range ``[min, max)``.

    Overload for 1D tiles: ``shape`` is the number of elements, equivalent to passing ``(shape,)``.
    See the ``wp.tile_randi(shape=(m, n), rng=rng, min=lo, max=hi)`` overload for usage details.""",
    group="Tile Primitives",
    export=False,
)


def tile_randf_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    shape = extract_tuple(arg_values["shape"], as_constant=True)

    if None in shape:
        raise ValueError("Tile functions require shape to be a compile time constant.")

    if "rng" not in arg_values:
        raise TypeError("tile_randf() missing required keyword argument 'rng'")

    if "storage" not in arg_values:
        raise TypeError("tile_randf() missing required keyword argument 'storage'")

    if arg_values["storage"] not in {"shared", "register"}:
        raise ValueError(f"Invalid value for 'storage': {arg_values['storage']!r}. Expected 'shared' or 'register'.")

    return tile(dtype=float, shape=shape, storage=arg_values["storage"])


def tile_randf_dispatch_func(arg_types: Mapping[str, type], return_type: Any, arg_values: Mapping[str, Var]):
    shape = extract_tuple(arg_values["shape"], as_constant=True)

    if None in shape:
        raise ValueError("Tile functions require shape to be a compile time constant.")

    rng = arg_values["rng"]

    func_args = [rng]

    has_min = "min" in arg_values
    has_max = "max" in arg_values

    if has_min != has_max:
        raise KeyError("Both 'min' and 'max' must be provided together")

    if has_min and has_max:
        min_val = arg_values["min"].constant
        max_val = arg_values["max"].constant

        if isinstance(min_val, float) and isinstance(max_val, float):
            native_min = float32._type_(min_val).value
            native_max = float32._type_(max_val).value
            if not native_max > native_min:
                raise ValueError("tile_randf() max must be greater than min")
            func_args.append(native_min)
            func_args.append(native_max)
        else:
            raise TypeError("'min' and 'max' must both be floats")

    template_args = []
    template_args.extend(shape)

    return (func_args, template_args)


add_builtin(
    "tile_randf",
    input_types={"shape": tuple[int, ...], "rng": uint32, "storage": str},
    defaults={"storage": "register"},
    value_func=tile_randf_value_func,
    dispatch_func=tile_randf_dispatch_func,
    is_differentiable=False,
    doc="""Generate a tile of random floats.

    Each element is drawn with :func:`~warp.randf` using ``rng``. Values are deterministic
    for a fixed kernel, device, and ``block_dim`` given the same ``rng``, but are not
    portable across ``block_dim`` values or between CPU and GPU (see
    :ref:`CPU Tile Semantics <cpu_tile_semantics>`).

    The call leaves ``rng`` unchanged, so two calls with the same ``rng`` in the same
    thread produce identical tiles. Pass a different ``rng`` (for example a
    :func:`~warp.rand_init` offset that is unique per block) to get different values.

    Args:
        shape: Shape of the output tile. Must be a compile-time constant.
        rng: Random number generator state, typically from :func:`~warp.rand_init`.
        storage: The storage location for the tile: ``"register"`` for registers or
            ``"shared"`` for shared memory. Must be a compile-time constant.

    Returns:
        A tile of ``float32`` elements with the requested shape, each in ``[0, 1)``.

    Example:

        .. testcode::
            :skipif: wp.get_device() == "cpu" or wp.get_cuda_device_count() == 0

            TILE_M, TILE_N = 2, 2
            M, N = 2, 2
            seed = 42

            @wp.kernel
            def generate_random_floats(seed: int, x: wp.array2d[float]):
                i, j = wp.tid()
                # one distinct RNG offset per block
                rng = wp.rand_init(seed, i * N + j)
                t = wp.tile_randf(shape=(TILE_M, TILE_N), rng=rng)
                wp.tile_store(x, t, offset=(i * TILE_M, j * TILE_N))

            x = wp.zeros(shape=(M * TILE_M, N * TILE_N), dtype=float)

            wp.launch_tiled(generate_random_floats, dim=[M, N], inputs=[seed], outputs=[x], block_dim=8)

            print(x.numpy())

        .. testoutput::

            [[0.1859147  0.41986287 0.7774631  0.00414598]
             [0.41634446 0.3073818  0.4827178  0.53220683]
             [0.9400381  0.73490226 0.26666623 0.9250764 ]
             [0.51194566 0.57261354 0.26992965 0.8481429 ]]

        The values above are those produced on a CUDA device; a CPU launch of the same
        kernel generates a different sequence.""",
    group="Tile Primitives",
    export=False,
)

# overload for scalar shape
add_builtin(
    "tile_randf",
    input_types={"shape": int, "rng": uint32, "storage": str},
    defaults={"storage": "register"},
    value_func=tile_randf_value_func,
    dispatch_func=tile_randf_dispatch_func,
    is_differentiable=False,
    doc="""Generate a tile of random floats.

    Overload for 1D tiles: ``shape`` is the number of elements, equivalent to passing ``(shape,)``.
    See the ``wp.tile_randf(shape=(m, n), rng=rng)`` overload for usage details and an example.""",
    group="Tile Primitives",
    export=False,
)

add_builtin(
    "tile_randf",
    input_types={"shape": tuple[int, ...], "rng": uint32, "min": float, "max": float, "storage": str},
    defaults={"storage": "register"},
    value_func=tile_randf_value_func,
    dispatch_func=tile_randf_dispatch_func,
    is_differentiable=False,
    doc="""Generate a tile of random floats in the range ``[min, max)``.

    See the ``wp.tile_randf(shape=(m, n), rng=rng)`` overload for reproducibility details and a
    usage example.

    Args:
        shape: Shape of the output tile. Must be a compile-time constant.
        rng: Random number generator state, typically from :func:`~warp.rand_init`.
        min: Minimum value (inclusive). Must be a compile-time floating-point constant;
            it is interpreted at ``float32`` precision.
        max: Maximum value (exclusive). Must be a compile-time floating-point constant
            that remains greater than ``min`` after both are converted to ``float32``.
        storage: The storage location for the tile: ``"register"`` for registers or
            ``"shared"`` for shared memory. Must be a compile-time constant.

    Returns:
        A tile of ``float32`` elements with the requested shape, each in
        ``[min, max)``.""",
    group="Tile Primitives",
    export=False,
)

# overload for scalar shape
add_builtin(
    "tile_randf",
    input_types={"shape": int, "rng": uint32, "min": float, "max": float, "storage": str},
    defaults={"storage": "register"},
    value_func=tile_randf_value_func,
    dispatch_func=tile_randf_dispatch_func,
    is_differentiable=False,
    doc="""Generate a tile of random floats in the range ``[min, max)``.

    Overload for 1D tiles: ``shape`` is the number of elements, equivalent to passing ``(shape,)``.
    See the ``wp.tile_randf(shape=(m, n), rng=rng, min=lo, max=hi)`` overload for usage details.""",
    group="Tile Primitives",
    export=False,
)


def _represent_float(value, dtype):
    """Return ``value`` as represented by the floating-point type ``dtype``."""
    if isinstance(value, builtins.int):
        # Round the integer straight to the output type. Converting to a double first would round
        # twice, which can land on the wrong side of a tie and shift the element count by one.
        # An integer too wide for these types raises, and is reported by the caller: code
        # generation could not emit it as a literal either.
        integer = np.int64(value) if value < 0 else np.uint64(value)
        value = (np.float64(integer) if dtype is float64 else np.float32(integer)).item()
    else:
        value = builtins.float(value)

    if dtype is float16:
        return half_bits_to_float(float_to_half_bits(value))
    if dtype is bfloat16:
        return bfloat16_bits_to_float(float_to_bfloat16_bits(value))
    return dtype._type_(value).value


def _tile_arange_range_value(name, value, dtype):
    """Return a ``tile_arange()`` range argument as represented by ``dtype``.

    The native range is evaluated at the output element type, so the element count has to be
    derived from that representation rather than from the caller's Python value. Raise a
    ``ValueError`` naming *name* when the value has no representation in ``dtype``.
    """
    if type(value) in scalar_types:
        # A `wp.constant()` argument arrives wrapped in its Warp scalar type.
        value = value.value

    written = value
    out_of_range = f"tile_arange() {name}={written} is out of range for the output type {type_repr(dtype)}"

    if type_is_int(dtype):
        if isinstance(value, float):
            if not value.is_integer():
                raise ValueError(
                    f"tile_arange() {name}={written} has a fractional part, which the integer "
                    f"output type {type_repr(dtype)} cannot represent"
                )
            value = int(value)
        try:
            represented = dtype._type_(value).value
        except (OverflowError, TypeError) as e:
            # ctypes wraps a value that does not fit rather than reporting it, so compare the
            # round trip below; only a value too large to convert at all raises here.
            raise ValueError(out_of_range) from e
        if represented != value:
            raise ValueError(out_of_range)
        return value

    # The dtype is a numeric scalar, so anything not an integer type is a floating-point one.
    try:
        was_finite = not isinstance(value, builtins.float) or math.isfinite(value)
        represented = _represent_float(value, dtype)
    except OverflowError as e:
        # The output type may well hold this value; what fails is carrying it as an integer.
        # Rounding it exactly needs an integer type at least as wide, and code generation would
        # not be able to emit a literal that wide either, so point at the spelling that works.
        raise ValueError(
            f"tile_arange() {name}={written} is too wide to use as an integer bound; write it as "
            f"a floating-point literal to build a {type_repr(dtype)} range"
        ) from e
    if was_finite and not math.isfinite(represented):
        raise ValueError(out_of_range)
    return represented


def tile_arange_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    # Result when the optional `dtype` argument is omitted, as used by doc builds
    # and the type stubs. `tile_arange()` defaults to `float`, unlike the value
    # constructors, which infer `dtype` from their arguments.
    if arg_types is None:
        return tile(dtype=float32, shape=tuple[int])

    if "args" not in arg_values:
        raise TypeError("tile_arange() requires at least one positional argument specifying the range")

    args = arg_values["args"]
    if len(args) > 3:
        raise TypeError(f"tile_arange() accepts at most 3 positional arguments, got {len(args)}")

    start = 0
    stop = 0
    step = 1

    if len(args) == 1:
        start = 0
        stop = args[0]

    elif len(args) == 2:
        start = args[0]
        stop = args[1]

    elif len(args) == 3:
        start = args[0]
        stop = args[1]
        step = args[2]

    for name, value in (("start", start), ("stop", stop), ("step", step)):
        # A runtime value reaches the value function as a Var rather than as None, so testing for
        # None alone let it through to the arithmetic below and surface as an internal TypeError.
        if value is None or isinstance(value, Var):
            raise RuntimeError(f"tile_arange() arguments must be compile time constants, but {name} is not")

    if "dtype" in arg_values:
        dtype = arg_values["dtype"]
    else:
        dtype = float

    dtype = type_to_warp(dtype)

    # tile_arange() is variadic, which bypasses the Scalar dtype constraint enforced by overload
    # matching, so check the element type here: a linear range only has meaning for a numeric
    # scalar, and a struct, vector, or bool would either fail to compile in the native
    # tile_arange() or fill the tile with values the range never described.
    if not type_is_scalar(dtype):
        raise TypeError(f"tile_arange() requires a numeric scalar dtype, but got {type_repr(dtype)}")

    if arg_values["storage"] not in {"shared", "register"}:
        raise ValueError(f"Invalid value for 'storage': {arg_values['storage']!r}. Expected 'shared' or 'register'.")

    # The native range is evaluated at the output element type, so interpret the Python-side
    # values the same way before sizing the tile. A float32 range, for instance, is counted from
    # the values float32 can hold, not from the wider ones the caller wrote them as.
    start = _tile_arange_range_value("start", start, dtype)
    stop = _tile_arange_range_value("stop", stop, dtype)
    step = _tile_arange_range_value("step", step, dtype)

    if step == 0:
        raise ValueError("tile_arange() step cannot be zero")

    if (step > 0 and start >= stop) or (step < 0 and start <= stop):
        raise ValueError(
            f"tile_arange() requires a non-empty range, but start={start}, stop={stop}, "
            f"step={step} produces no elements; zero-length tile dimensions are not supported."
        )

    # arange() covers the half-open interval [start, stop), so the element count is the ceiling
    # of the span divided by the step. Truncating instead drops the final element whenever the
    # span is not an exact multiple of the step, e.g. (0, 10, 3) -> [0, 3, 6].
    if type_is_int(dtype):
        # Exact integer ceil division, so a range wider than the float mantissa keeps the element
        # that a double-precision quotient would round away.
        n = -((stop - start) // -step)
    else:
        # Represent the quotient at the output type as well. Rounding the operands alone leaves it
        # a hair above an exact integer -- (0.0, 0.3, 0.1) divides to 3.0000000003 in float32 --
        # and ceiling that would add an element past the stop.
        quotient = _represent_float((stop - start) / step, dtype)
        if not math.isfinite(quotient):
            # A step small enough to overflow the quotient describes no tile anyone can build.
            raise ValueError(
                f"tile_arange() start={start}, stop={stop}, step={step} spans more elements than "
                f"can be counted; the step is too small for the range."
            )

        n = math.ceil(quotient)

    # A correctly directed nonempty range always contains `start`, even when rounding drives
    # its positive quotient to zero at the output precision.
    n = max(1, n)

    return tile(dtype=dtype, shape=(n,), storage=arg_values["storage"])


def tile_arange_dispatch_func(arg_types: Mapping[str, type], return_type: Any, arg_values: Mapping[str, Var]):
    size, dtype = return_type.size, return_type.dtype

    template_args = []
    template_args.append(dtype)
    template_args.append(size)

    if "args" not in arg_values:
        raise TypeError("tile_arange() requires at least one positional argument specifying the range")

    args = arg_values["args"]

    if len(args) == 1:
        start = warp._src.codegen.Var(label=None, type=return_type.dtype, constant=0)
        stop = args[0]
        step = warp._src.codegen.Var(label=None, type=return_type.dtype, constant=1)
    elif len(args) == 2:
        start = args[0]
        stop = args[1]
        step = warp._src.codegen.Var(label=None, type=return_type.dtype, constant=1)
    else:
        # The value function runs first and has already rejected every other arity.
        start, stop, step = args

    # The native tile_arange() takes all three range arguments at the output element type. Cast
    # the constants explicitly so a wide literal is not narrowed through its inferred type.
    start = _cast_scalar_constant(start, dtype)
    stop = _cast_scalar_constant(stop, dtype)
    step = _cast_scalar_constant(step, dtype)

    function_args = []
    function_args.append(start)
    function_args.append(stop)
    function_args.append(step)

    return (function_args, template_args)


add_builtin(
    "tile_arange",
    input_types={"*args": Scalar, "dtype": Scalar, "storage": str},
    defaults={"dtype": None, "storage": "register"},
    value_func=tile_arange_value_func,
    dispatch_func=tile_arange_dispatch_func,
    variadic=True,
    is_differentiable=False,
    doc="""Generate a 1D tile of linearly spaced elements.

    The range follows the half-open interval ``[start, stop)`` and holds
    ``ceil((stop - start) / step)`` elements. For example, ``tile_arange(0, 10, 3)`` yields
    ``[0, 3, 6, 9]``.

    The interval excludes ``stop``, except when ``step`` is non-integral and floating-point
    round-off affects the number of elements.

    The range is interpreted at the output element type: each argument must be representable
    there, so an integer ``dtype`` rejects a fractional bound, and a floating-point range is
    counted from its rounded values rather than from the wider ones it was written as.

    A zero ``step`` raises an error, as does a range spanning no elements, such as
    ``tile_arange(5, 5)`` or ``tile_arange(0, 10, -1)``, because zero-length tile dimensions
    are not supported.

    Args:
        args: Positional compile-time constants specifying the range:

            - ``(stop,)``: Use ``0`` for ``start`` and ``1`` for ``step``.
            - ``(start, stop)``: Use ``1`` for ``step``.
            - ``(start, stop, step)``: Use the supplied ``start``, ``stop``, and ``step``.
        dtype: Data type of output tile's elements. Defaults to ``float`` even when the
            range arguments are integers; pass ``dtype=int`` for an integer tile. Must
            be a compile-time constant and a numeric scalar type.
        storage: The storage location for the tile: ``"register"`` for registers or
            ``"shared"`` for shared memory. Must be a compile-time constant.

    Returns:
        A tile with ``shape=(n,)`` holding the linearly spaced elements.

    Example:

        .. testcode::

            @wp.kernel
            def store_ranges(out: wp.array[int]):
                a = wp.tile_arange(4, dtype=int)
                b = wp.tile_arange(9, 0, -3, dtype=int)
                wp.tile_store(out, a)
                wp.tile_store(out, b, offset=(4,))

            out = wp.zeros(7, dtype=int)

            wp.launch_tiled(store_ranges, dim=1, outputs=[out], block_dim=4)

            print(out.numpy())

        .. testoutput::

            [0 1 2 3 9 6 3]""",
    group="Tile Primitives",
    export=False,
)


def tile_load_tuple_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    a = arg_types["a"]

    shape = extract_tuple(arg_values["shape"], as_constant=True)

    if None in shape:
        raise ValueError("Tile functions require shape to be a compile time constant.")

    if "offset" in arg_values:
        offset = extract_tuple(arg_values["offset"])
    else:
        offset = (0,) * a.ndim

    if a.ndim != len(shape):
        raise ValueError(
            f"tile_load() array argument must have same number of dimensions as the tile shape, trying to perform an {len(shape)} dimensional load from an array with {a.ndim} dimensions."
        )

    if a.ndim != len(offset):
        raise ValueError(
            f"tile_load() offset argument must have the same number of dimensions as the array to load from, got {len(offset)} indices for an array with {a.ndim} dimensions"
        )

    if arg_values["storage"] not in {"shared", "register"}:
        raise ValueError(f"Invalid value for 'storage': {arg_values['storage']!r}. Expected 'shared' or 'register'.")

    if arg_values.get("aligned"):
        if arg_values["storage"] == "register":
            log_warning(
                "tile_load() with aligned=True has no effect for storage='register'. "
                "The aligned parameter only affects shared memory tiles."
            )
        elif arg_values["storage"] == "shared" and len(shape) < 2:
            log_warning(
                "tile_load() with aligned=True has no effect for 1D shared tiles. "
                "The vectorized path requires 2D+ tiles."
            )

    return tile(dtype=a.dtype, shape=shape, storage=arg_values["storage"])


def tile_load_tuple_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    a = args["a"]
    shape = extract_tuple(args["shape"], as_constant=True)
    bounds_check = args["bounds_check"]
    aligned = args["aligned"]

    if None in shape:
        raise ValueError("Tile functions require shape to be a compile time constant.")

    if "offset" in args:
        offset = extract_tuple(args["offset"])
    else:
        offset = (0,) * a.type.ndim

    func_args = (a, *offset)
    # Force aligned=False for register tiles — the template arg only affects shared tiles
    # and passing True would generate a needless distinct instantiation.
    aligned_val = aligned.constant if return_type.storage == "shared" else False
    template_args = (return_type.dtype, bounds_check.constant, aligned_val, *shape)

    return (func_args, template_args)


add_builtin(
    "tile_load",
    input_types={
        "a": array(dtype=Any),
        "shape": tuple[int, ...],
        "offset": tuple[int, ...],
        "storage": str,
        "bounds_check": builtins.bool,
        "aligned": builtins.bool,
    },
    value_func=tile_load_tuple_value_func,
    dispatch_func=tile_load_tuple_dispatch_func,
    defaults={"offset": None, "storage": "register", "bounds_check": True, "aligned": False},
    variadic=False,
    doc="""Load a tile from a global memory array.

    This is a cooperative operation: the threads of the block divide the copy between
    them, so every thread must reach the call. Tile element ``(i, j, ...)`` is read from
    ``a[offset[0] + i, offset[1] + j, ...]``.

    With ``"shared"`` storage, every thread in the block can access every tile element.
    With ``"register"`` storage, the tile elements are distributed across the block's
    threads. ``shape``, ``storage``, ``bounds_check``, and ``aligned`` must be compile-time
    constants.

    Args:
        a: The source array in global memory
        shape: Shape of the tile to load, must have the same number of dimensions as ``a``
        offset: Offset in the source array to begin reading from, one value per dimension
            of ``a``; may be a runtime value.
        storage: The storage location for the tile: ``"register"`` for registers
            or ``"shared"`` for shared memory.
        bounds_check: Whether to treat a source coordinate at or past the array's upper
            extent on any axis as out of bounds; such elements read as zero. When False,
            all source coordinates must be in bounds.
        aligned: If True, the caller guarantees that the source address at ``offset`` is
            16-byte aligned and that the load meets the contiguity, shape, stride, and
            bounds requirements in :ref:`vectorized_tile_loads`. This optimization
            applies only to 2D or higher shared-memory tiles.

    Returns:
        A tile with shape as specified and data type the same as the source array.

    Example:

        .. testcode::

            TILE_M, TILE_N = 4, 4
            TILE_THREADS = 8

            @wp.kernel
            def copy_tiles(a: wp.array2d[float], b: wp.array2d[float]):
                i, j = wp.tid()
                # The rightmost tiles extend past the array bounds; those elements read as zero
                t = wp.tile_load(a, shape=(TILE_M, TILE_N), offset=(i * TILE_M, j * TILE_N))
                wp.tile_store(b, t, offset=(i * TILE_M, j * TILE_N))

            a = wp.array(np.arange(1, 21, dtype=np.float32).reshape(4, 5), dtype=float)
            b = wp.zeros((4, 8), dtype=float)
            wp.launch_tiled(copy_tiles, dim=(1, 2), inputs=[a], outputs=[b], block_dim=TILE_THREADS)
            print(b.numpy())

        .. testoutput::

            [[ 1.  2.  3.  4.  5.  0.  0.  0.]
             [ 6.  7.  8.  9. 10.  0.  0.  0.]
             [11. 12. 13. 14. 15.  0.  0.  0.]
             [16. 17. 18. 19. 20.  0.  0.  0.]]
    """,
    group="Tile Primitives",
    export=False,
)

# overload for scalar shape
add_builtin(
    "tile_load",
    input_types={
        "a": array(dtype=Any),
        "shape": int,
        "offset": int,
        "storage": str,
        "bounds_check": builtins.bool,
        "aligned": builtins.bool,
    },
    value_func=tile_load_tuple_value_func,
    dispatch_func=tile_load_tuple_dispatch_func,
    defaults={"offset": None, "storage": "register", "bounds_check": True, "aligned": False},
    doc="""Load a 1D tile from a 1D global memory array.

    Overload for a scalar ``shape`` and ``offset``, equivalent to passing one-element
    tuples. For usage details and an example, see the
    ``wp.tile_load(a, shape=(m, n), offset=(i, j))`` overload.""",
    group="Tile Primitives",
    export=False,
)


def tile_load_indexed_tuple_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    a = arg_types["a"]

    indices_tile = arg_types["indices"]
    indices_tile.storage = "shared"  # force to shared

    axis = arg_values["axis"]
    if axis >= a.ndim:
        raise ValueError(f"tile_load_indexed() axis argument must be valid axis of array {a}, got {axis}.")

    indices_tile_dim = len(indices_tile.shape)
    if indices_tile_dim != 1:
        raise ValueError(
            f"tile_load_indexed() indices argument must be a 1D tile, got {indices_tile_dim} dimensions instead."
        )

    shape = extract_tuple(arg_values["shape"], as_constant=True)

    if None in shape:
        raise ValueError("Tile functions require shape to be a compile time constant.")

    num_indices = indices_tile.shape[0]
    if num_indices != shape[axis]:
        raise ValueError(
            "The number of elements in the 1D indices tile must match the output tile shape along the specified axis."
        )

    if "offset" in arg_values:
        offset = extract_tuple(arg_values["offset"])
    else:
        offset = (0,) * a.ndim

    if a.ndim != len(shape):
        raise ValueError(
            f"tile_load_indexed() array argument must have same number of dimensions as the tile shape, trying to perform an {len(shape)} dimensional load from an array with {a.ndim} dimensions."
        )

    if a.ndim != len(offset):
        raise ValueError(
            f"tile_load_indexed() offset argument must have the same number of dimensions as the array to load from, got {len(offset)} indices for an array with {a.ndim} dimensions"
        )

    if arg_values["storage"] not in {"shared", "register"}:
        raise ValueError(f"Invalid value for 'storage': {arg_values['storage']!r}. Expected 'shared' or 'register'.")

    return tile(dtype=a.dtype, shape=shape, storage=arg_values["storage"])


def tile_load_indexed_tuple_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    a = args["a"]
    indices_tile = args["indices"]
    axis = args["axis"]

    shape = extract_tuple(args["shape"], as_constant=True)

    if None in shape:
        raise ValueError("Tile functions require shape to be a compile time constant.")

    if "offset" in args:
        offset = extract_tuple(args["offset"])
    else:
        offset = (0,) * a.type.ndim

    func_args = (a, indices_tile, axis, *offset)
    template_args = shape

    return (func_args, template_args)


add_builtin(
    "tile_load_indexed",
    input_types={
        "a": array(dtype=Any),
        "indices": tile(dtype=int, shape=tuple[int]),
        "shape": tuple[int, ...],
        "offset": tuple[int, ...],
        "axis": int,
        "storage": str,
    },
    value_func=tile_load_indexed_tuple_value_func,
    dispatch_func=tile_load_indexed_tuple_dispatch_func,
    defaults={"offset": None, "axis": 0, "storage": "register"},
    variadic=False,
    doc="""Load a tile from a global memory array, gathering along one axis through a 1D tile of indices.

    Cooperative operation: every thread of the block must reach the call. Tile element
    ``c`` is read from ``a`` at ``offset[d] + c[d]`` along every dimension ``d`` other
    than ``axis``, and at ``offset[axis] + indices[c[axis]]`` along ``axis``. Every
    coordinate is checked against both the lower and upper array bounds: an element whose
    source index is negative or past the end of ``a`` reads as zero, so ``-1`` can be used
    as a padding sentinel without a physical zero row.

    ``shape``, ``axis``, and ``storage`` must be compile-time constants. In a backward
    pass the adjoint of the returned tile is atomically accumulated into ``a.grad`` at
    the same gathered locations.

    Args:
        a: The source array in global memory
        indices: A 1D tile of ``int32`` indices into ``a`` along ``axis``. It must hold
            exactly ``shape[axis]`` values and is always placed in shared memory (a
            register tile passed here is promoted).
        shape: Shape of the tile to load, must have the same number of dimensions as ``a``,
            and along ``axis`` the same number of elements as the ``indices`` tile
        offset: Offset in the source array to begin reading from, one value per dimension
            of ``a``; the entry for ``axis`` is added to each index; may be a runtime value.
        axis: Axis of ``a`` that the indices refer to
        storage: The storage location for the tile: ``"register"`` for registers
            or ``"shared"`` for shared memory.

    Returns:
        A tile with shape as specified and data type the same as the source array.

    Example:

        This example gathers the even-numbered rows of a 2D array.

        .. testcode::

            TILE_M, TILE_N = 2, 4
            TILE_THREADS = 4

            @wp.kernel
            def gather_even_rows(x: wp.array2d[float], y: wp.array2d[float]):
                # gather rows 0, 2, 4, ... of `x`
                rows = wp.tile_arange(TILE_M, dtype=int) * 2
                t = wp.tile_load_indexed(x, indices=rows, shape=(TILE_M, TILE_N), axis=0)
                wp.tile_store(y, t)

            x = wp.array(np.arange(1, 17, dtype=np.float32).reshape(4, 4), dtype=float)
            y = wp.zeros((2, 4), dtype=float)
            wp.launch_tiled(gather_even_rows, dim=1, inputs=[x], outputs=[y], block_dim=TILE_THREADS)
            print(y.numpy())

        .. testoutput::

            [[ 1.  2.  3.  4.]
             [ 9. 10. 11. 12.]]
    """,
    group="Tile Primitives",
    export=False,
)


def tile_store_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return None

    a = arg_types["a"]
    t = arg_types["t"]

    if "offset" in arg_types:
        c = extract_tuple(arg_values["offset"])
    else:
        c = (0,) * a.ndim

    if len(c) != a.ndim:
        raise ValueError(
            f"tile_store() 'a' argument must have {len(c)} dimensions, "
            f"calculated based on the provided offset arguments, but got {a.ndim} dimensions."
        )

    if len(t.shape) != a.ndim:
        raise ValueError(
            f"tile_store() 'a' argument must have the same number of dimensions as the 't' argument, "
            f"but got {a.ndim} dimensions for 'a' and {len(t.shape)} dimensions for 't'"
        )

    if not types_equal(arg_types["a"].dtype, arg_types["t"].dtype):
        raise TypeError(
            f"tile_store() 'a' and 't' arguments must have the same dtype, got {arg_types['a'].dtype} and {arg_types['t'].dtype}"
        )

    if arg_values.get("aligned"):
        if t.storage == "register":
            log_warning(
                "tile_store() with aligned=True has no effect for register tiles. "
                "The aligned parameter only affects shared memory tiles."
            )
        elif t.storage == "shared" and len(t.shape) < 2:
            log_warning(
                "tile_store() with aligned=True has no effect for 1D shared tiles. "
                "The vectorized path requires 2D+ tiles."
            )

    return None


def tile_store_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    a = args["a"]
    t = args["t"]
    bounds_check = args["bounds_check"]
    aligned = args["aligned"]

    if "offset" in args:
        offset = extract_tuple(args["offset"])
    else:
        offset = (0,) * a.type.ndim

    func_args = (a, *offset, t)
    aligned_val = aligned.constant if t.type.storage == "shared" else False
    template_args = (a.type.dtype, bounds_check.constant, aligned_val)

    return (func_args, template_args)


add_builtin(
    "tile_store",
    input_types={
        "a": array(dtype=Any),
        "t": tile(dtype=Any, shape=tuple[int, ...]),
        "offset": tuple[int, ...],
        "bounds_check": builtins.bool,
        "aligned": builtins.bool,
    },
    value_func=tile_store_value_func,
    dispatch_func=tile_store_dispatch_func,
    defaults={"offset": None, "bounds_check": True, "aligned": False},
    variadic=False,
    skip_replay=True,
    doc="""Store a tile to a global memory array.

    This is a cooperative operation: the threads of the block divide the copy between
    them, so every thread must reach the call. Element ``(i, j, ...)`` of ``t`` is written
    to ``a[offset[0] + i, offset[1] + j, ...]``. No barrier is issued by the store itself.

    The elements of ``a`` covered by the tile are overwritten. ``bounds_check`` and
    ``aligned`` must be compile-time constants. The backward pass accumulates gradients
    from the written region into the adjoint of ``t``, then clears those entries from
    ``a.grad``.

    Args:
        a: The destination array in global memory
        t: The source tile to store data from, must have the same data type and number of
            dimensions as the destination array
        offset: Offset in the destination array, one value per dimension of ``a``; may be
            a runtime value.
        bounds_check: Whether to treat a destination coordinate at or past the array's
            upper extent on any axis as out of bounds; such writes are skipped. When
            False, all destination coordinates must be in bounds.
        aligned: If True, the caller guarantees that the destination address at ``offset``
            is 16-byte aligned and that the store meets the contiguity, shape, stride, and
            bounds requirements in
            :ref:`vectorized tile loads and stores <vectorized_tile_loads>`. This
            optimization applies only to 2D or higher shared-memory tiles.

    Example:

        .. testcode::

            TILE_M, TILE_N = 2, 2
            TILE_THREADS = 2

            @wp.kernel
            def scale_tiles(a: wp.array2d[float], b: wp.array2d[float]):
                i, j = wp.tid()
                t = wp.tile_load(a, shape=(TILE_M, TILE_N), offset=(i * TILE_M, j * TILE_N))
                # `b` is smaller than `a`, so elements that fall outside it are dropped
                wp.tile_store(b, t * 2.0, offset=(i * TILE_M, j * TILE_N))

            a = wp.array(np.arange(1, 17, dtype=np.float32).reshape(4, 4), dtype=float)
            b = wp.zeros((3, 3), dtype=float)
            wp.launch_tiled(scale_tiles, dim=(2, 2), inputs=[a], outputs=[b], block_dim=TILE_THREADS)
            print(b.numpy())

        .. testoutput::

            [[ 2.  4.  6.]
             [10. 12. 14.]
             [18. 20. 22.]]
    """,
    group="Tile Primitives",
    export=False,
)

# overload for scalar offset
add_builtin(
    "tile_store",
    input_types={
        "a": array(dtype=Any),
        "t": tile(dtype=Any, shape=tuple[int, ...]),
        "offset": int,
        "bounds_check": builtins.bool,
        "aligned": builtins.bool,
    },
    value_func=tile_store_value_func,
    dispatch_func=tile_store_dispatch_func,
    defaults={"offset": None, "bounds_check": True, "aligned": False},
    variadic=False,
    skip_replay=True,
    doc="""Store a 1D tile to a 1D global memory array.

    Overload for a scalar ``offset``, equivalent to passing a one-element tuple. For
    usage details and an example, see the ``wp.tile_store(a, t, offset=(i, j))`` overload.""",
    group="Tile Primitives",
    export=False,
)


def tile_store_indexed_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return None

    a = arg_types["a"]
    t = arg_types["t"]
    indices_tile = arg_types["indices"]
    indices_tile.storage = "shared"  # force to shared

    axis = arg_values["axis"]
    if axis >= a.ndim:
        raise ValueError(f"tile_store_indexed() axis argument must be valid axis of array {a}, got {axis}.")

    indices_tile_dim = len(indices_tile.shape)
    if indices_tile_dim != 1:
        raise ValueError(
            f"tile_store_indexed() indices argument must be a 1D tile, got {indices_tile_dim} dimensions instead."
        )

    num_indices = indices_tile.shape[0]
    if num_indices != t.shape[axis]:
        raise ValueError(
            "The number of elements in the 1D indices tile must match the input tile shape along the specified axis."
        )

    if "offset" in arg_types:
        c = extract_tuple(arg_values["offset"])
    else:
        c = (0,) * a.ndim

    if len(c) != a.ndim:
        raise ValueError(
            f"tile_store_indexed() 'a' argument must have {len(c)} dimensions, "
            f"calculated based on the provided offset arguments, but got {a.ndim} dimensions."
        )

    if len(t.shape) != a.ndim:
        raise ValueError(
            f"tile_store_indexed() 'a' argument must have the same number of dimensions as the 't' argument, "
            f"but got {a.ndim} dimensions for 'a' and {len(t.shape)} dimensions for 't'"
        )

    if not types_equal(arg_types["a"].dtype, arg_types["t"].dtype):
        raise TypeError(
            f"tile_store_indexed() 'a' and 't' arguments must have the same dtype, got {arg_types['a'].dtype} and {arg_types['t'].dtype}"
        )

    return None


def tile_store_indexed_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    a = args["a"]
    indices_tile = args["indices"]
    axis = args["axis"]
    t = args["t"]

    if "offset" in args:
        offset = extract_tuple(args["offset"])
    else:
        offset = (0,) * a.type.ndim

    func_args = (a, indices_tile, axis, *offset, t)
    template_args = []

    return (func_args, template_args)


add_builtin(
    "tile_store_indexed",
    input_types={
        "a": array(dtype=Any),
        "indices": tile(dtype=int, shape=tuple[int]),
        "t": tile(dtype=Any, shape=tuple[int, ...]),
        "offset": tuple[int, ...],
        "axis": int,
    },
    value_func=tile_store_indexed_value_func,
    dispatch_func=tile_store_indexed_dispatch_func,
    defaults={"offset": None, "axis": 0},
    variadic=False,
    skip_replay=True,
    doc="""Store a tile to a global memory array, scattering along one axis through a 1D tile of indices.

    Cooperative operation: every thread of the block must reach the call. Element ``c``
    of ``t`` is written to ``a`` at ``offset[d] + c[d]`` along every dimension ``d``
    other than ``axis``, and at
    ``offset[axis] + indices[c[axis]]`` along ``axis``. Every coordinate is checked
    against both the lower and upper array bounds: an element whose destination index is
    negative or past the end of ``a`` is skipped, so ``-1`` can be used to discard a
    slice.

    The selected elements of ``a`` are overwritten. Each destination must be selected by
    at most one element — duplicate indices race. ``axis`` must be a compile-time
    constant. The backward pass accumulates gradients at the written destinations into
    the adjoint of ``t``, then clears those entries from ``a.grad``.

    Args:
        a: The destination array in global memory
        indices: A 1D tile of ``int32`` indices into ``a`` along ``axis``. It must hold
            exactly ``t.shape[axis]`` values and is always placed in shared memory (a
            register tile passed here is promoted).
        t: The source tile to store data from, must have the same data type and number of
            dimensions as the destination array, and along ``axis`` the same number of
            elements as the ``indices`` tile
        offset: Offset in the destination array, one value per dimension of ``a``. The
            entry for ``axis`` is added to each index; may be a runtime value.
        axis: Axis of ``a`` that the indices refer to

    Example:

        This example writes the rows of a tile to the even-numbered rows of a 2D array.

        .. testcode::

            TILE_M, TILE_N = 2, 4
            TILE_THREADS = 4

            @wp.kernel
            def scatter_even_rows(x: wp.array2d[float], y: wp.array2d[float]):
                t = wp.tile_load(x, shape=(TILE_M, TILE_N))
                # tile row k is written to row 2*k of `y`
                rows = wp.tile_arange(TILE_M, dtype=int) * 2
                wp.tile_store_indexed(y, indices=rows, t=t, axis=0)

            x = wp.array(np.arange(1, 9, dtype=np.float32).reshape(2, 4), dtype=float)
            y = wp.zeros((4, 4), dtype=float)
            wp.launch_tiled(scatter_even_rows, dim=1, inputs=[x], outputs=[y], block_dim=TILE_THREADS)
            print(y.numpy())

        .. testoutput::

            [[1. 2. 3. 4.]
             [0. 0. 0. 0.]
             [5. 6. 7. 8.]
             [0. 0. 0. 0.]]
    """,
    group="Tile Primitives",
    export=False,
)


def check_tile_atomic_add_dtype(dtype, fn_name):
    # Mirror the wp.atomic_add() constraint: only scalar leaf types with a CUDA atomicAdd
    # overload may be accumulated. Struct tiles are allowed; their generated helper carries
    # fields whose scalar type has no atomic add rather than accumulating them.
    if type_is_struct(dtype):
        return
    scalar_type = getattr(dtype, "_wp_scalar_type_", dtype)
    supported_atomic_types = (*SUPPORTED_ATOMIC_TYPES, warp.float16, warp.bfloat16)
    if not any(types_equal_generic(scalar_type, x) for x in supported_atomic_types):
        raise RuntimeError(
            f"{fn_name}() only supports tiles with [u]int32, [u]int64, float16, bfloat16, float32, "
            f"or float64 as the underlying scalar type, but got {type_repr(dtype)}"
        )


def tile_atomic_add_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    a = arg_types["a"]
    t = arg_types["t"]

    if "offset" in arg_types:
        c = extract_tuple(arg_values["offset"])
    else:
        c = (0,) * a.ndim

    if len(c) != a.ndim:
        raise ValueError(
            f"tile_atomic_add() 'a' argument must have {len(c)} dimensions, "
            f"calculated based on the provided offset arguments, but got {a.ndim} dimensions."
        )

    if a.ndim != len(t.shape):
        raise ValueError(
            f"tile_atomic_add() 'a' argument must have the same number of dimensions as the 't' argument, "
            f"but got {a.ndim} dimensions for 'a' and {len(t.shape)} dimensions for 't'"
        )

    if not types_equal(arg_types["a"].dtype, arg_types["t"].dtype):
        raise TypeError(
            f"tile_atomic_add() 'a' and 't' arguments must have the same dtype, got {arg_types['a'].dtype} and {arg_types['t'].dtype}"
        )

    check_tile_atomic_add_dtype(t.dtype, "tile_atomic_add")

    return tile(
        dtype=arg_types["t"].dtype,
        shape=arg_types["t"].shape,
        storage=arg_types["t"].storage,
    )


def tile_atomic_add_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    a = args["a"]
    t = args["t"]
    bounds_check = args["bounds_check"]

    if "offset" in args:
        offset = extract_tuple(args["offset"])
    else:
        offset = (0,) * a.type.ndim

    func_args = (a, *offset, t)
    template_args = (a.type.dtype, bounds_check.constant)

    return (func_args, template_args)


add_builtin(
    "tile_atomic_add",
    input_types={
        "a": array(dtype=Any),
        "t": tile(dtype=Any, shape=tuple[int, ...]),
        "offset": tuple[int, ...],
        "bounds_check": builtins.bool,
    },
    value_func=tile_atomic_add_value_func,
    dispatch_func=tile_atomic_add_dispatch_func,
    defaults={"offset": None, "bounds_check": True},
    variadic=False,
    skip_replay=True,
    doc="""Atomically add a tile onto the array ``a`` and return the values it replaced.

    This is a cooperative operation: the threads of the block divide the work between
    them, so every thread must reach the call. Element ``(i, j, ...)`` of ``t`` is added
    atomically to ``a[offset[0] + i, offset[1] + j, ...]`` and the destination's previous
    value is placed in the returned tile. No barrier is issued by the call itself.

    Only the individual element updates are atomic. Concurrent updates from other threads
    or blocks are interleaved in an unspecified order, so the returned values — and, for
    floating-point types, the rounding of the accumulated result — are not reproducible.
    For Warp struct elements, only fields whose underlying scalar type supports atomic
    addition are updated. Boolean, narrow-integer, array, and other non-atomic fields
    remain unchanged, although their previous values are still present in the returned
    tile.

    In a backward pass the gradients of the updated region of ``a`` are accumulated into
    the adjoint of ``t`` and left in place in ``a.grad``; the adjoint of the returned tile
    is not propagated.

    Args:
        a: Array in global memory, must have the same ``dtype`` as the input tile. Its
            underlying scalar type must be one that supports atomic addition: ``int32``,
            ``uint32``, ``int64``, ``uint64``, ``float16``, ``bfloat16``, ``float32``, or
            ``float64``.
        t: Source tile to add to the destination array
        offset: Offset in the destination array, one value per dimension of ``a``; may be
            a runtime value.
        bounds_check: Whether to treat a destination coordinate at or past the array's
            upper extent on any axis as out of bounds; such updates are skipped. Must be
            a compile-time constant.

    Returns:
        A tile with the same shape, data type and storage as ``t``, holding the value each
        destination element had before the addition. Passing a shared ``t`` therefore
        allocates a second shared-memory tile for the result.

    Example:

        .. testcode::

            TILE_THREADS = 2

            @wp.kernel
            def accumulate(x: wp.array2d[float], totals: wp.array2d[float], previous: wp.array2d[float]):
                t = wp.tile_load(x, shape=(2, 2))
                # `p` holds what `totals` contained before the addition
                p = wp.tile_atomic_add(totals, t)
                wp.tile_store(previous, p)

            x = wp.array(np.arange(1, 5, dtype=np.float32).reshape(2, 2), dtype=float)
            totals = wp.array(np.arange(4, dtype=np.float32).reshape(2, 2), dtype=float)
            previous = wp.zeros((2, 2), dtype=float)
            wp.launch_tiled(accumulate, dim=1, inputs=[x], outputs=[totals, previous], block_dim=TILE_THREADS)
            print(totals.numpy())
            print(previous.numpy())

        .. testoutput::

            [[1. 3.]
             [5. 7.]]
            [[0. 1.]
             [2. 3.]]
    """,
    group="Tile Primitives",
    export=False,
)

# overload for scalar offset
add_builtin(
    "tile_atomic_add",
    input_types={
        "a": array(dtype=Any),
        "t": tile(dtype=Any, shape=tuple[int, ...]),
        "offset": int,
        "bounds_check": builtins.bool,
    },
    value_func=tile_atomic_add_value_func,
    dispatch_func=tile_atomic_add_dispatch_func,
    defaults={"offset": None, "bounds_check": True},
    variadic=False,
    skip_replay=True,
    doc="""Atomically add a 1D tile onto the 1D array ``a`` and return the values it replaced.

    Overload for a scalar ``offset``, equivalent to passing a one-element tuple. For
    usage details and an example, see the ``wp.tile_atomic_add(a, t, offset=(i, j))`` overload.""",
    group="Tile Primitives",
    export=False,
)


def tile_atomic_add_indexed_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    a = arg_types["a"]
    t = arg_types["t"]
    indices_tile = arg_types["indices"]
    indices_tile.storage = "shared"  # force to shared

    axis = arg_values["axis"]
    if axis >= a.ndim:
        raise ValueError(f"tile_atomic_add_indexed() axis argument must be valid axis of array {a}, got {axis}.")

    indices_tile_dim = len(indices_tile.shape)
    if indices_tile_dim != 1:
        raise ValueError(
            f"tile_atomic_add_indexed() indices argument must be a 1D tile, got {indices_tile_dim} dimensions instead."
        )

    num_indices = indices_tile.shape[0]
    if num_indices != t.shape[axis]:
        raise ValueError(
            "The number of elements in the 1D indices tile must match the input tile shape along the specified axis."
        )

    if "offset" in arg_types:
        c = extract_tuple(arg_values["offset"])
    else:
        c = (0,) * a.ndim

    if len(c) != a.ndim:
        raise ValueError(
            f"tile_atomic_add_indexed() 'a' argument must have {len(c)} dimensions, "
            f"calculated based on the provided offset arguments, but got {a.ndim} dimensions."
        )

    if len(t.shape) != a.ndim:
        raise ValueError(
            f"tile_atomic_add_indexed() 'a' argument must have the same number of dimensions as the 't' argument, "
            f"but got {a.ndim} dimensions for 'a' and {len(t.shape)} dimensions for 't'"
        )

    if not types_equal(arg_types["a"].dtype, arg_types["t"].dtype):
        raise TypeError(
            f"tile_atomic_add_indexed() 'a' and 't' arguments must have the same dtype, got {arg_types['a'].dtype} and {arg_types['t'].dtype}"
        )

    check_tile_atomic_add_dtype(t.dtype, "tile_atomic_add_indexed")

    return tile(dtype=t.dtype, shape=t.shape, storage=t.storage)


def tile_atomic_add_indexed_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    a = args["a"]
    indices_tile = args["indices"]
    axis = args["axis"]
    t = args["t"]

    if "offset" in args:
        offset = extract_tuple(args["offset"])
    else:
        offset = (0,) * a.type.ndim

    func_args = (a, indices_tile, axis, *offset, t)
    template_args = []

    return (func_args, template_args)


add_builtin(
    "tile_atomic_add_indexed",
    input_types={
        "a": array(dtype=Any),
        "indices": tile(dtype=int, shape=tuple[int]),
        "t": tile(dtype=Any, shape=tuple[int, ...]),
        "offset": tuple[int, ...],
        "axis": int,
    },
    value_func=tile_atomic_add_indexed_value_func,
    dispatch_func=tile_atomic_add_indexed_dispatch_func,
    defaults={"offset": None, "axis": 0},
    variadic=False,
    skip_replay=True,
    doc="""Atomically add a tile onto a global memory array, scattering along one axis through a 1D tile of indices.

    Cooperative operation: every thread of the block must reach the call. Element ``c``
    of ``t`` is added atomically to ``a`` at ``offset[d] + c[d]`` along every dimension
    ``d`` other than ``axis``, and at
    ``offset[axis] + indices[c[axis]]`` along ``axis``, and the destination's previous
    value is placed in the returned tile. Every coordinate is checked against both the
    lower and upper array bounds: an element whose destination index is negative or past
    the end of ``a`` is skipped.

    Repeated indices are allowed and accumulate, which is what makes this useful for
    segmented or row-wise reductions. Only the individual element updates are atomic.
    When repeated indices or concurrent updates target the same destination, their order
    is unspecified. In those cases, the returned values — and, for floating-point types,
    the rounding of the accumulated result — are not reproducible.

    For Warp struct elements, only fields whose underlying scalar type supports atomic
    addition are updated. Boolean, narrow-integer, array, and other non-atomic fields
    remain unchanged, although their previous values are still present in the returned
    tile.

    In a backward pass the gradients of the updated elements of ``a`` are accumulated
    into the adjoint of ``t`` and left in place in ``a.grad``; the adjoint of the returned
    tile is not propagated.

    Args:
        a: The destination array in global memory, must have the same ``dtype`` as the
            input tile. Its underlying scalar type must be one that supports atomic
            addition: ``int32``, ``uint32``, ``int64``, ``uint64``, ``float16``,
            ``bfloat16``, ``float32``, or ``float64``.
        indices: A 1D tile of ``int32`` indices into ``a`` along ``axis``. It must hold
            exactly ``t.shape[axis]`` values and is always placed in shared memory (a
            register tile passed here is promoted).
        t: The source tile to add to the destination array, must have the same data type
            and number of dimensions as the destination array, and along ``axis`` the same
            number of elements as the ``indices`` tile
        offset: Offset in the destination array, one value per dimension of ``a``. The
            entry for ``axis`` is added to each index; may be a runtime value.
        axis: Axis of ``a`` that the indices refer to. Must be a compile-time constant.

    Returns:
        A tile with the same shape, data type and storage as ``t``, holding the value each
        updated destination element had before the addition. Passing a shared ``t``
        therefore allocates a second shared-memory tile for the result.

    Example:

        This example accumulates the rows of a tile into the even-numbered rows of a 2D array.

        .. testcode::

            TILE_M, TILE_N = 2, 4
            TILE_THREADS = 4

            @wp.kernel
            def accumulate_even_rows(x: wp.array2d[float], y: wp.array2d[float], previous: wp.array2d[float]):
                t = wp.tile_load(x, shape=(TILE_M, TILE_N))
                # tile row k accumulates into row 2*k of `y`
                rows = wp.tile_arange(TILE_M, dtype=int) * 2
                p = wp.tile_atomic_add_indexed(y, indices=rows, t=t, axis=0)
                wp.tile_store(previous, p)

            x = wp.array(np.arange(1, 9, dtype=np.float32).reshape(2, 4), dtype=float)
            y = wp.array(np.arange(16, dtype=np.float32).reshape(4, 4), dtype=float)
            previous = wp.zeros((2, 4), dtype=float)
            wp.launch_tiled(accumulate_even_rows, dim=1, inputs=[x], outputs=[y, previous], block_dim=TILE_THREADS)
            print(y.numpy())
            print(previous.numpy())

        .. testoutput::

            [[ 1.  3.  5.  7.]
             [ 4.  5.  6.  7.]
             [13. 15. 17. 19.]
             [12. 13. 14. 15.]]
            [[ 0.  1.  2.  3.]
             [ 8.  9. 10. 11.]]
    """,
    group="Tile Primitives",
    export=False,
)


def _tile_slice_length(start, stop, step):
    """Number of elements produced by a slice with already-resolved bounds.

    ``start``/``stop`` are expected to be the concrete (non-sentinel) values
    produced by ``_normalize_tile_slice``, so no additional index wrapping is
    performed here. Supports negative steps (reversed views).
    """
    if step > 0:
        return max(0, (stop - start + step - 1) // step)
    return max(0, (start - stop + (-step) - 1) // (-step))


def _tile_slice_bound(v):
    """Resolve a slice bound to a Python int, requiring a compile-time constant.

    Bounds may be plain ints (subscript lowering, ``SLICE_BEGIN``/``SLICE_END``
    sentinels) or constant ``Var``s (an explicit ``wp.tile_view(t, offset=(slice(n
    - 1, ...),))`` where the bound is a constant expression). A runtime (non-constant)
    bound cannot be used because the view shape must be known at code-gen time.
    """
    if isinstance(v, Var):
        if v.constant is None:
            raise ValueError("tile_view() slice bounds must be compile-time constants.")
        v = v.constant
    if not isinstance(v, int):
        raise ValueError(f"tile_view() slice bounds must be integers, got {type_repr(v)}.")
    return v


def _normalize_tile_slice(start, stop, step, length, start_omitted=False, stop_omitted=False):
    """Resolve raw slice bounds against ``length`` following CPython ``slice.indices``.

    ``start_omitted``/``stop_omitted`` preserve whether a subscript left the bound
    open, so explicit bounds equal to ``SLICE_BEGIN``/``SLICE_END`` remain ordinary
    integer bounds. Returns concrete, clamped ``(start, stop, step)`` matching NumPy
    for both positive and negative steps, so subscript syntax (``t[0:-1]``) and
    explicit ``wp.tile_view()`` slice offsets (``wp.tile_view(t, offset=(slice(0,
    -1, 1),))``) normalize identically. This mirrors ``Adjoint.eval_const_slice`` in
    the code generator.
    """
    start, stop, step = _tile_slice_bound(start), _tile_slice_bound(stop), _tile_slice_bound(step)

    if step == 0:
        raise ValueError("tile_view() slice step cannot be zero.")

    # CPython slice.indices() clamp bounds: [0, length] for a positive step,
    # [-1, length-1] for a negative step (so a reversed slice can reach index 0).
    lower, upper = (0, length) if step > 0 else (-1, length - 1)

    def resolve(value, default, omitted):
        if omitted:
            return default
        if value < 0:
            return max(value + length, lower)
        return min(value, upper)

    start = resolve(start, lower if step > 0 else upper, start_omitted)
    stop = resolve(stop, upper if step > 0 else lower, stop_omitted)
    return (start, stop, step)


def _normalize_tile_slice_type(slice_type, length):
    return _normalize_tile_slice(
        slice_type.start,
        slice_type.stop,
        slice_type.step,
        length,
        getattr(slice_type, "start_omitted", False),
        getattr(slice_type, "stop_omitted", False),
    )


def _tile_slice_index_type(v):
    """Return the Warp type of a tile-view index (int or ``slice_t``).

    References are stripped so a runtime index loaded from an array (e.g.
    ``t[indices[0], :]``, represented as ``wp.ref[int32]`` during code generation)
    validates and dispatches like a plain integer; the dispatched reference is
    loaded to its value at the call site.
    """
    return strip_reference(v.type) if isinstance(v, Var) else v


def tile_view_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    tile_type = arg_types["t"]
    parent_shape = tile_type.shape
    parent_strides = tile_type.strides
    ndim = len(parent_shape)

    offset = extract_tuple(arg_values["offset"])

    if len(offset) > ndim:
        raise ValueError(f"tile_view() specified too many indices {len(offset)} > {ndim}")

    index_types = [_tile_slice_index_type(v) for v in offset]
    has_slice = any(is_slice(t) for t in index_types)

    for dim, (entry, idx_type) in enumerate(zip(offset, index_types, strict=True)):
        # Each offset entry must be an integer (a Warp integer Var or a plain
        # Python constant) or a slice; the native tile_coord() would otherwise
        # silently truncate e.g. a float offset to int.
        if is_slice(idx_type) or isinstance(idx_type, int) or type_is_int(idx_type):
            # An explicit tile_view() offset is a raw source coordinate, so a
            # constant that lands outside the parent axis would read out of bounds.
            # Unlike subscript indexing (which wraps negatives, e.g. t[-1], and
            # rejects out-of-range constants), the explicit offset is not wrapped,
            # so range-check the constant case here for parity instead of silently
            # reading out of bounds. Runtime offsets fall through to the debug-only
            # bounds check (they cannot be validated at code-gen time).
            const = entry.constant if isinstance(entry, Var) else entry
            if isinstance(const, int) and not (0 <= const < parent_shape[dim]):
                raise ValueError(
                    f"tile_view() integer offset {const} is out of bounds for axis {dim} with size "
                    f"{parent_shape[dim]}; negative offsets are only wrapped for subscript indexing "
                    f"(e.g. t[-1, :]), not explicit tile_view() calls."
                )
            continue
        raise ValueError(f"tile_view() offset entries must be integers or slices, got {type_repr(idx_type)}")

    # force source tile to shared memory
    tile_type.storage = "shared"

    if has_slice:
        if arg_values.get("shape") is not None:
            # The view shape is inferred from the slice bounds; accepting an
            # explicit shape here would silently ignore it.
            raise ValueError(
                "tile_view() does not support specifying 'shape' together with a slice-containing "
                "'offset'; the view shape is inferred from the slice bounds."
            )
        # slice syntax path, e.g.: t[a:b, :], t[::2, :], t[5, :]. Slices produce a
        # (possibly strided or reversed) sub-range; integer indices collapse their
        # dimension (NumPy semantics). Unspecified trailing dimensions are kept in full.
        shape = []
        strides = []
        for dim in range(ndim):
            if dim < len(index_types):
                idx_type = index_types[dim]
                if is_slice(idx_type):
                    n_start, n_stop, n_step = _normalize_tile_slice_type(idx_type, parent_shape[dim])
                    length = _tile_slice_length(n_start, n_stop, n_step)
                    shape.append(length)
                    strides.append(parent_strides[dim] * n_step)
                # integer index: collapse this dimension (contributes only an offset)
            else:
                shape.append(parent_shape[dim])
                strides.append(parent_strides[dim])

        if len(shape) == 0:
            raise ValueError("tile_view() slice resulted in a scalar; use tile_extract() for element access")

        if any(dim_len == 0 for dim_len in shape):
            # A zero-length axis (e.g. t[4:4, :] or an out-of-range slice clamped
            # to empty) cannot be instantiated as a native tile type; reject it
            # here with a clear message instead of a cryptic build failure.
            raise ValueError(
                f"tile_view() slice produced an empty tile with shape {tuple(shape)}; "
                f"zero-length tile dimensions are not supported."
            )
    elif "shape" in arg_values:
        # if shape is specified take it directly, e.g.:
        # tile_view(t, offset=(i,j), shape=(m,n))
        shape = extract_tuple(arg_values["shape"], as_constant=True)
        strides = parent_strides

        if len(shape) != ndim:
            raise ValueError(
                f"tile_view() if shape is specified it must have same number of dimensions as source tile, expected {ndim}, got {len(shape)}"
            )

        # The origin was range-checked above, but the extent must fit as well: the
        # native tile_view() only forms an aliased pointer into the parent storage,
        # so a view reaching past the end of an axis would silently read (and, when
        # assigned through, write) whatever shared memory follows. The slice path
        # cannot express this because its extents are clamped to the parent. Only
        # constant offsets can be checked here; runtime offsets cannot be validated
        # at code-gen time.
        for dim, extent in enumerate(shape):
            if isinstance(extent, int) and extent <= 0:
                # Mirror the slice path, which rejects empty tiles; a zero or
                # negative extent would otherwise reach the tile type constructor
                # as a nonsensical dimension size.
                raise ValueError(f"tile_view() shape must contain positive extents, got {extent} for axis {dim}")
            entry = offset[dim] if dim < len(offset) else 0
            const = entry.constant if isinstance(entry, Var) else entry
            if not isinstance(const, int) or not isinstance(extent, int):
                continue
            if const + extent > parent_shape[dim]:
                raise ValueError(
                    f"tile_view() shape {extent} at offset {const} is out of bounds for axis {dim} "
                    f"with size {parent_shape[dim]}; the view must lie within the source tile."
                )
    else:
        # if not specified, then take output shape from unspecified src dimensions
        # e.g.: tile[i] will return a whole row of a 2D tile
        shape = parent_shape[len(offset) :]
        strides = parent_strides[len(offset) :]

    if len(shape) != len(strides):
        raise RuntimeError(
            f"tile_view() shape and strides must have the same rank, got shape rank {len(shape)} "
            f"and stride rank {len(strides)}"
        )

    output = tile(
        dtype=tile_type.dtype,
        shape=tuple(shape),
        strides=tuple(strides),
        layout=tile_type.layout,
        storage="shared",
        owner=False,
    )
    return output


def tile_view_dispatch_func(arg_types: Mapping[str, type], return_type: Any, arg_values: Mapping[str, Var]):
    tile = arg_values["t"]
    coord = extract_tuple(arg_values["offset"])

    # Build the source-space coordinate of the view origin. Slices contribute
    # their (compile-time constant) start; integer indices contribute their value
    # (which may be a runtime variable); unspecified dimensions default to 0.
    view_coord = [0] * len(tile.type.shape)
    for i, idx in enumerate(coord):
        idx_type = _tile_slice_index_type(idx)
        if is_slice(idx_type):
            n_start, _, _ = _normalize_tile_slice_type(idx_type, tile.type.shape[i])
            view_coord[i] = Var(None, type=int, constant=n_start)
        else:
            view_coord[i] = idx

    func_args = (tile, *view_coord)
    template_args = (return_type,)

    return (func_args, template_args)


add_builtin(
    "tile_view",
    # `offset` is a bare tuple so it can carry either integer offsets (explicit API)
    # or a mix of integers and slices (subscript syntax lowered by the code generator).
    input_types={"t": tile(dtype=Any, shape=tuple[int, ...]), "offset": tuple, "shape": tuple[int, ...]},
    value_func=tile_view_value_func,
    dispatch_func=tile_view_dispatch_func,
    defaults={"shape": None},
    variadic=False,
    doc="""Return a view of a tile.

    The view aliases the source tile: writing through it modifies ``t``. Taking a view
    requires shared storage, but the view itself is non-owning and allocates no additional
    storage.

    Two forms are supported:

    * When ``shape`` is omitted, entries in ``offset`` map from left to right to the
      dimensions of ``t``. Integer entries select and remove dimensions; for example,
      ``wp.tile_view(t, offset=(i,))`` on an ``(M, N)`` tile returns row ``i`` with
      ``shape=(N,)``. Python ``slice`` entries select ranges and retain dimensions, with
      each extent determined by its slice. Omitted trailing dimensions are retained in
      full. Tile subscript syntax such as ``t[2:4, ::-1]`` produces this form.
    * When ``shape`` is provided, ``offset`` gives the origin of a rectangular view and
      ``shape`` gives its extent. In this form, supplied ``offset`` entries must be
      integers; slices are not allowed.

    Args:
        t: Input tile to take a view of
        offset: Integer indices, Python ``slice`` objects, or a mix describing the part of
            ``t`` to view. Integer entries may be runtime values; constant integer entries
            must lie within the corresponding dimension of ``t``. Runtime integer bounds
            are checked in debug mode; in all modes, out-of-range values are invalid.
            Slice bounds and steps must be compile-time constants; negative bounds and
            steps are supported. Use subscript syntax such as ``t[-1, :]`` for negative
            integer indexing.
        shape: Extent of the view, with one entry per dimension of ``t``. Entries must be
            compile-time constants, and for every dimension ``d``,
            ``offset[d] + shape[d]`` must not exceed ``t.shape[d]``. Only valid when
            ``offset`` contains no slices.

    Returns:
        A non-owning tile that aliases ``t``, with dimensions given by ``shape``, by the
        inferred slice extents, or by the source dimensions that ``offset`` did not name.

    Example:

        .. testcode::

            @wp.kernel
            def replace_rows(a: wp.array2d[float], out: wp.array2d[float]):
                t = wp.tile_load(a, shape=(4, 4))

                # the view aliases t, so writing through it updates t
                rows = wp.tile_view(t, offset=(2, 0), shape=(2, 4))
                values = wp.tile_arange(100.0, 108.0, 1.0, dtype=float)
                wp.tile_assign(rows, wp.tile_reshape(values, shape=(2, 4)))

                wp.tile_store(out, t)

            a = wp.array(np.arange(16, dtype=np.float32).reshape(4, 4), dtype=float)
            out = wp.zeros((4, 4), dtype=float)

            wp.launch_tiled(replace_rows, dim=1, inputs=[a], outputs=[out], block_dim=8)

            print(out.numpy())

        .. testoutput::

            [[  0.   1.   2.   3.]
             [  4.   5.   6.   7.]
             [100. 101. 102. 103.]
             [104. 105. 106. 107.]]""",
    group="Tile Primitives",
    is_differentiable=False,
    export=False,
)


def _tile_slice_indexed_axis(indices, parent_shape):
    """Resolve the gather axis and index tile from an advanced-index expression.

    ``indices`` is the tuple of subscript indices; exactly one must be a 1D integer
    index tile (the gather axis) and every other entry must be a full ``:`` slice.
    Returns ``(axis, index_tile_var)``.
    """
    axis = None
    index_tile = None
    for dim, v in enumerate(indices):
        idx_type = _tile_slice_index_type(v)
        if is_tile(idx_type):
            if axis is not None:
                raise ValueError("Tile indexing supports exactly one 1D integer index tile.")
            if len(idx_type.shape) != 1:
                raise ValueError(
                    f"Tile indexing requires a 1D integer index tile, got {len(idx_type.shape)} dimensions."
                )
            if not type_is_int(idx_type.dtype):
                raise ValueError(f"Tile indexing requires an integer index tile, got dtype {idx_type.dtype.__name__}.")
            axis = dim
            index_tile = v
        elif is_slice(idx_type):
            n_start, n_stop, n_step = _normalize_tile_slice_type(idx_type, parent_shape[dim])
            length = _tile_slice_length(n_start, n_stop, n_step)
            if not (n_start == 0 and n_step == 1 and length == parent_shape[dim]):
                raise ValueError(
                    "Tile indexing with an integer index tile requires ':' on all other axes, e.g. `t[indices, :]`."
                )
        else:
            raise ValueError("Tile indexing entries must be a 1D integer index tile or full slices ':'.")

    if axis is None:
        raise ValueError("Tile indexing requires an integer index tile.")

    return axis, index_tile


def tile_slice_indexed_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    tile_type = arg_types["t"]
    parent_shape = tile_type.shape

    indices = extract_tuple(arg_values["indices"])
    if len(indices) > len(parent_shape):
        raise ValueError(f"tile indexing specified too many indices {len(indices)} > {len(parent_shape)}")

    axis, index_tile = _tile_slice_indexed_axis(indices, parent_shape)
    index_tile_type = _tile_slice_index_type(index_tile)

    # gather reads from the source tile in shared memory, and the index tile is
    # addressed via shared linear indexing
    tile_type.storage = "shared"
    index_tile_type.storage = "shared"

    if index_tile_type.shape[0] == 0:
        # An empty index tile would produce a zero-length axis, which cannot be
        # instantiated as a native tile type; reject it with a clear message
        # instead of a cryptic build failure (mirrors tile_view()).
        raise ValueError("tile indexing requires a non-empty index tile.")

    shape = list(parent_shape)
    shape[axis] = index_tile_type.shape[0]

    return tile(dtype=tile_type.dtype, shape=tuple(shape), storage="register")


def tile_slice_indexed_dispatch_func(arg_types: Mapping[str, type], return_type: Any, arg_values: Mapping[str, Var]):
    src = arg_values["t"]
    indices = extract_tuple(arg_values["indices"])
    axis, index_tile = _tile_slice_indexed_axis(indices, src.type.shape)

    func_args = (src, index_tile, Var(None, type=int, constant=axis))
    template_args = return_type.shape

    return (func_args, template_args)


add_builtin(
    "tile_slice_indexed",
    input_types={"t": tile(dtype=Any, shape=tuple[int, ...]), "indices": tuple},
    value_func=tile_slice_indexed_value_func,
    dispatch_func=tile_slice_indexed_dispatch_func,
    variadic=False,
    doc="""Gather elements of a tile along a single axis using a 1D tile of integer indices.

    This implements the advanced-indexing syntax ``t[indices, :]``.

    The current implementation places the source and index tiles in shared memory, where
    they count against the block's shared-memory budget (see
    :ref:`tile_shared_memory_budget`).

    Unlike :func:`~warp.tile_view`, the result is a copy, so writing to it leaves ``t``
    unchanged. Negative indices count from the end of the indexed axis
    (``-1`` selects the last element); indices beyond either end are invalid. Indices may
    repeat; duplicate indices accumulate their gradients atomically in the backward pass.

    Args:
        t: Input tile to gather from
        indices: Advanced-indexing subscript tuple. Exactly one entry must be a non-empty
            1D integer index tile; every other entry must be a full ``:`` slice. Trailing
            axes may be omitted.

    Returns:
        A tile with the shape of ``t``, except along the gathered axis where the extent
        equals the number of indices.

    Example:

        .. testcode::

            @wp.kernel
            def gather_rows(a: wp.array2d[float], indices: wp.array[int], out: wp.array2d[float]):
                t = wp.tile_load(a, shape=(4, 4))
                i = wp.tile_load(indices, shape=3)

                wp.tile_store(out, t[i, :])

            a = wp.array(np.arange(1, 17, dtype=np.float32).reshape(4, 4), dtype=float)
            indices = wp.array([3, 0, -1], dtype=int)
            out = wp.zeros((3, 4), dtype=float)

            wp.launch_tiled(gather_rows, dim=1, inputs=[a, indices], outputs=[out], block_dim=8)

            print(out.numpy())

        .. testoutput::

            [[13. 14. 15. 16.]
             [ 1.  2.  3.  4.]
             [13. 14. 15. 16.]]""",
    group="Tile Primitives",
    export=False,
)


def tile_squeeze_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    tile_type = arg_types["t"]
    shape = tile_type.shape
    strides = tile_type.strides
    ndim = len(shape)

    if "axis" in arg_values:
        axis = arg_values["axis"]

        if not isinstance(axis, Sequence):
            # promote to tuple
            axis = (axis,)

        for a in axis:
            if a < -ndim or a >= ndim:
                raise ValueError(f"tile_squeeze() axis {a} is out of bounds for tile with {ndim} dimensions")

        # promote negative indices to their positive equivalents
        axis = tuple([a if a >= 0 else a + ndim for a in axis])

        # validate that specified axes are size 1
        for a in axis:
            if shape[a] != 1:
                raise ValueError(
                    f"Cannot select an axis to squeeze out which has size not equal to one, axis={a}, size={shape[a]}"
                )

        # build new shape by skipping specified axes (if size is 1)
        new_shape = tuple(dim for i, dim in enumerate(shape) if i not in axis)
        new_strides = tuple(stride for i, stride in enumerate(strides) if i not in axis)

    else:
        # no axis specified: remove all singleton dimensions
        new_shape = tuple(dim for dim in shape if dim != 1)
        new_strides = tuple(stride for i, stride in enumerate(strides) if shape[i] != 1)

    # force source tile to shared memory
    tile_type.storage = "shared"

    output = tile(
        dtype=tile_type.dtype,
        shape=new_shape,
        strides=new_strides,
        layout=tile_type.layout,
        storage="shared",
        owner=False,
    )
    return output


def tile_squeeze_dispatch_func(arg_types: Mapping[str, type], return_type: Any, arg_values: Mapping[str, Var]):
    source_tile = arg_values["t"]

    return ((source_tile,), (return_type,))


add_builtin(
    "tile_squeeze",
    input_types={"t": tile(dtype=Any, shape=tuple[int, ...]), "axis": tuple[int, ...]},
    defaults={"axis": None},
    value_func=tile_squeeze_value_func,
    dispatch_func=tile_squeeze_dispatch_func,
    variadic=False,
    doc="""Return a view of a tile with dimensions of length one removed.

    The view aliases the source tile, so writing through it modifies ``t``. Taking the
    view requires shared storage, but the view itself is non-owning and allocates no
    additional storage.

    Args:
        t: Input tile to squeeze
        axis: Axis or axes to remove, as a compile-time constant. If omitted, all
            dimensions of ``t`` with extent one are removed. Each specified axis must
            refer to a dimension of ``t`` with extent one. Negative axes count from the
            end.

    Returns:
        A non-owning tile that aliases ``t`` with all, or the selected, dimensions of
        length one removed.

    Example:

        .. testcode::

            @wp.kernel
            def remove_singleton_dims(a: wp.array3d[float], out: wp.array[float]):
                t = wp.tile_load(a, shape=(1, 4, 1))
                s = wp.tile_squeeze(t)

                wp.tile_store(out, s)

            a = wp.array(np.arange(1, 5, dtype=np.float32).reshape(1, 4, 1), dtype=float)
            out = wp.zeros(4, dtype=float)

            wp.launch_tiled(remove_singleton_dims, dim=1, inputs=[a], outputs=[out], block_dim=2)

            print(out.numpy())

        .. testoutput::

            [1. 2. 3. 4.]""",
    group="Tile Primitives",
    export=False,
)


def tile_reshape_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    tile_type = arg_types["t"]

    # Reshape aliases the source pointer with dense strides, so the source
    # layout must itself be dense (in its own layout order). A strided or
    # reversed view (e.g. t[::2, :] or t[::-1, :]) would silently reinterpret
    # unrelated elements, or read outside the allocation entirely.
    dense_type = tile(dtype=tile_type.dtype, shape=tile_type.shape, layout=tile_type.layout)
    if tuple(tile_type.strides) != tuple(dense_type.strides):
        raise ValueError(
            f"tile_reshape() requires a contiguous tile; a tile view with shape {tuple(tile_type.shape)} and "
            f"strides {tuple(tile_type.strides)} cannot be reshaped in place. Copy the view into a new tile "
            f"first, e.g. with wp.tile_assign()."
        )

    # calculate total size of tile_type
    size = 1
    for s in tile_type.shape:
        size *= int(s)

    shape = extract_tuple(arg_values["shape"], as_constant=True)

    if None in shape:
        raise ValueError("Tile functions require shape to be a compile time constant.")

    # check for -1 dimension and reformat
    if -1 in shape:
        idx = size
        denom = 1
        minus_one_count = 0
        for i, d in enumerate(shape):
            if d == -1:
                idx = i
                minus_one_count += 1
            else:
                denom *= d
        if minus_one_count > 1:
            raise RuntimeError("Cannot infer shape if more than one index is -1.")
        new_shape = list(shape)
        new_shape[idx] = int(size / denom)
        shape = tuple(new_shape)

    # calculate total size of new shape
    new_size = 1
    for s in shape:
        new_size *= int(s)

    if new_size != size:
        raise ValueError(f"New shape {shape} has total size {new_size} which does not match original size {size}")

    # compute new strides matching shape
    strides = []
    stride = 1
    for s in reversed(shape):
        strides.append(stride)
        stride *= s
    strides = tuple(reversed(strides))

    # force source tile to shared memory
    tile_type.storage = "shared"

    output = tile(
        dtype=tile_type.dtype, shape=shape, strides=strides, layout=tile_type.layout, storage="shared", owner=False
    )
    return output


def tile_reshape_dispatch_func(arg_types: Mapping[str, type], return_type: Any, arg_values: Mapping[str, Var]):
    tile = arg_values["t"]

    return ((tile,), (return_type,))


add_builtin(
    "tile_reshape",
    input_types={"t": tile(dtype=Any, shape=tuple[int, ...]), "shape": tuple[int, ...]},
    value_func=tile_reshape_value_func,
    dispatch_func=tile_reshape_dispatch_func,
    variadic=False,
    doc="""Return a view of a tile with a new shape.

    The view aliases the source tile, so writing through it modifies ``t``. Taking the
    view requires shared storage, but the view itself is non-owning and allocates no
    additional storage.

    Elements keep their order in memory, which for a row-major layout matches
    :func:`numpy.reshape`.

    Args:
        t: Input tile to reshape. Must be contiguous in memory, not a strided or reversed
            view. Copy it into a new tile with :func:`~warp.tile_assign` first if needed.
        shape: New shape, whose total number of elements must match ``t``. Entries must
            be compile-time constants; at most one may be ``-1``, which is inferred from
            the others.

    Returns:
        A non-owning tile that aliases ``t`` with the requested shape.

    Example:

        .. testcode::

            @wp.kernel
            def reshape_matrix(a: wp.array2d[float], out: wp.array2d[float]):
                t = wp.tile_load(a, shape=(2, 4))
                r = wp.tile_reshape(t, shape=(4, -1))

                wp.tile_store(out, r)

            a = wp.array(np.arange(1, 9, dtype=np.float32).reshape(2, 4), dtype=float)
            out = wp.zeros((4, 2), dtype=float)

            wp.launch_tiled(reshape_matrix, dim=1, inputs=[a], outputs=[out], block_dim=4)

            print(out.numpy())

        .. testoutput::

            [[1. 2.]
             [3. 4.]
             [5. 6.]
             [7. 8.]]""",
    group="Tile Primitives",
    export=False,
)


def tile_astype_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    tile_type = arg_types["t"]
    dtype = arg_values["dtype"]

    return tile(dtype=dtype, shape=tile_type.shape)


def tile_astype_dispatch_func(arg_types: Mapping[str, type], return_type: Any, arg_values: Mapping[str, Var]):
    tile = arg_values["t"]

    return ((tile,), (return_type,))


add_builtin(
    "tile_astype",
    input_types={"t": tile(dtype=Scalar, shape=tuple[int, ...]), "dtype": Scalar},
    value_func=tile_astype_value_func,
    dispatch_func=tile_astype_dispatch_func,
    variadic=False,
    doc="""Return a tile converted to a different scalar type.

    Floating-point values converted to integers are truncated toward zero when the
    truncated value is representable by the destination type.

    Gradients only propagate when both the source and destination types are
    floating-point; a conversion involving an integer type contributes no gradient.

    Args:
        t: Input tile, whose element type must be a scalar
        dtype: Scalar data type of the returned tile

    Returns:
        A new tile with the same shape as ``t``, holding the converted values.

    Example:

        .. testcode::

            @wp.kernel
            def truncate_values(a: wp.array[float], out: wp.array[int]):
                t = wp.tile_load(a, shape=4)
                i = wp.tile_astype(t, dtype=wp.int32)

                wp.tile_store(out, i)

            a = wp.array([-1.7, -0.5, 0.5, 2.7], dtype=float)
            out = wp.zeros(4, dtype=int)

            wp.launch_tiled(truncate_values, dim=1, inputs=[a], outputs=[out], block_dim=2)

            print(out.numpy())

        .. testoutput::

            [-1  0  0  2]""",
    group="Tile Primitives",
    export=False,
)


def tile_assign_value_func(arg_types, arg_values):
    if arg_types is None:
        return None

    dst_type = arg_types["dst"]
    src_type = arg_types.get("src")

    # When both operands are tiles (tile_assign), enforce rank compatibility.
    # For scalar/element-wise assign overloads where src is non-tile, skip this
    # check and just force dst to shared as before.
    if src_type is not None and is_tile(src_type):
        if len(dst_type.shape) != len(src_type.shape):
            raise ValueError(
                f"tile_assign() destination and source tiles must have the same rank, "
                f"got {len(dst_type.shape)} and {len(src_type.shape)}"
            )

        # When no offset is given the source is written at the origin, so it must
        # fit within the destination along every axis. With an explicit (possibly
        # runtime) offset the fit cannot be verified here and is a caller
        # precondition (checked only in debug builds).
        if "offset" not in arg_values or arg_values["offset"] is None:
            for dim in range(len(dst_type.shape)):
                if src_type.shape[dim] > dst_type.shape[dim]:
                    raise ValueError(
                        f"tile_assign() source tile of shape {tuple(src_type.shape)} does not fit "
                        f"within destination tile of shape {tuple(dst_type.shape)}"
                    )

    # For matrix-dtype tiles, also accept one extra index for row-assign:
    # assign(dst, i0, ..., iR, row_idx, src_vec) where src is a vector
    # matching the matrix row length.
    if src_type is not None and not is_tile(src_type) and type_is_matrix(dst_type.dtype):
        # num_indices = total args - dst - src
        num_indices = len(arg_types) - 2
        tile_shape = dst_type.shape
        if num_indices == len(tile_shape) + 1:
            _check_tile_matrix_row_value(src_type, dst_type.dtype, "tile row-assign")

    # force the destination tile to shared memory
    dst_type.storage = "shared"
    return None


def tile_assign_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    dst = args["dst"]
    src = args["src"]

    if "offset" in args:
        offset = extract_tuple(args["offset"])
    else:
        offset = (0,) * len(dst.type.shape)

    func_args = (dst, src, *offset)
    template_args = []

    return (func_args, template_args)


add_builtin(
    "tile_assign",
    input_types={
        "dst": tile(dtype=Any, shape=tuple[int, ...]),
        "src": tile(dtype=Any, shape=tuple[int, ...]),
        "offset": tuple[int, ...],
    },
    value_func=tile_assign_value_func,
    dispatch_func=tile_assign_dispatch_func,
    defaults={"offset": None},
    doc="""Copy a tile into a subrange of a destination tile.

    ``dst`` is modified in place and requires shared storage.

    When ``src`` and ``dst`` have different element types, each element is converted
    following C++ conversion rules. Overlapping source and destination regions assign
    like NumPy; ``t[1:] = t[:-1]`` shifts the tile.

    In a backward pass, gradients from the overwritten region of ``dst`` are accumulated
    into the adjoint of ``src``, then cleared from that region of ``dst``.

    Args:
        dst: Destination tile, modified in place. Must have the same number of dimensions
            as ``src``.
        src: Source tile. Must fit inside ``dst`` at ``offset`` along every axis.
        offset: Coordinate in ``dst`` at which to write ``src``. If omitted, ``src`` is
            written at the origin. Must have one entry per dimension of ``dst`` and may
            contain runtime values.

    Example:

        .. testcode::

            @wp.kernel
            def insert_values(a: wp.array[float], out: wp.array[float]):
                dst = wp.tile_full(shape=6, value=-1.0, dtype=float)
                src = wp.tile_load(a, shape=3)

                wp.tile_assign(dst, src, offset=(2,))

                wp.tile_store(out, dst)

            a = wp.array([1.0, 2.0, 3.0], dtype=float)
            out = wp.zeros(6, dtype=float)

            wp.launch_tiled(insert_values, dim=1, inputs=[a], outputs=[out], block_dim=4)

            print(out.numpy())

        .. testoutput::

            [-1. -1.  1.  2.  3. -1.]""",
    group="Tile Primitives",
    export=False,
)

# handles expressions like tile[i,j] = 1.0
add_builtin(
    "assign",
    input_types={"dst": tile(dtype=Any, shape=tuple[int]), "i": int, "src": Any},
    value_func=tile_assign_value_func,
    group="Tile Primitives",
    export=False,
    hidden=True,
)

add_builtin(
    "assign",
    input_types={"dst": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "j": int, "src": Any},
    value_func=tile_assign_value_func,
    group="Tile Primitives",
    export=False,
    hidden=True,
)

add_builtin(
    "assign",
    input_types={"dst": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "j": int, "k": int, "src": Any},
    value_func=tile_assign_value_func,
    group="Tile Primitives",
    export=False,
    hidden=True,
)

add_builtin(
    "assign",
    input_types={
        "dst": tile(dtype=Any, shape=tuple[int, ...]),
        "i": int,
        "j": int,
        "k": int,
        "l": int,
        "src": Any,
    },
    value_func=tile_assign_value_func,
    group="Tile Primitives",
    export=False,
    hidden=True,
)

add_builtin(
    "assign",
    input_types={
        "dst": tile(dtype=Any, shape=tuple[int, ...]),
        "i": int,
        "j": int,
        "k": int,
        "l": int,
        "m": int,
        "src": Any,
    },
    value_func=tile_assign_value_func,
    group="Tile Primitives",
    export=False,
    hidden=True,
)

add_builtin(
    "assign",
    input_types={
        "dst": tile(dtype=Any, shape=tuple[int, int, int, int]),
        "i": int,
        "j": int,
        "k": int,
        "l": int,
        "m": int,
        "n": int,
        "src": Any,
    },
    value_func=tile_assign_value_func,
    group="Tile Primitives",
    export=False,
    hidden=True,
)


def tile_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Any, shape=tuple)

    if len(arg_types) > 2:
        raise TypeError(f"tile() takes 1 positional argument and 1 optional argument but {len(arg_types)} were given")

    preserve_type = arg_values["preserve_type"]

    if preserve_type:
        dtype = arg_types["x"]
        shape = (warp._src.codegen.options["block_dim"],)

        return tile(dtype=dtype, shape=shape)

    else:
        if type_is_vector(arg_types["x"]):
            dtype = arg_types["x"]._wp_scalar_type_
            length = arg_types["x"]._shape_[0]
            shape = (length, warp._src.codegen.options["block_dim"])
        elif type_is_quaternion(arg_types["x"]):
            dtype = arg_types["x"]._wp_scalar_type_
            shape = (4, warp._src.codegen.options["block_dim"])
        elif type_is_matrix(arg_types["x"]):
            dtype = arg_types["x"]._wp_scalar_type_
            rows = arg_types["x"]._shape_[0]
            cols = arg_types["x"]._shape_[1]
            shape = (rows, cols, warp._src.codegen.options["block_dim"])
        else:
            dtype = arg_types["x"]
            shape = (warp._src.codegen.options["block_dim"],)

        return tile(dtype=dtype, shape=shape)


def tile_dispatch_func(arg_types: Mapping[str, type], return_type: Any, arg_values: Mapping[str, Var]):
    x = arg_values["x"]
    x_type = strip_reference(x.type)
    preserve_type = get_arg_value(arg_values["preserve_type"])

    if preserve_type:
        dtype = x_type
        return ((x,), (dtype,))

    else:
        if type_is_vector(x_type):
            dtype = x_type._wp_scalar_type_
            length = x_type._shape_[0]
            return ((x,), (dtype, length))
        elif type_is_quaternion(x_type):
            dtype = x_type._wp_scalar_type_
            return ((x,), (dtype, 4))
        elif type_is_matrix(x_type):
            dtype = x_type._wp_scalar_type_
            rows = x_type._shape_[0]
            cols = x_type._shape_[1]
            return ((x,), (rows, cols, dtype))
        else:
            dtype = x_type
            return ((x,), (dtype,))


add_builtin(
    "tile",
    input_types={"x": Any, "preserve_type": bool},
    value_func=tile_value_func,
    dispatch_func=tile_dispatch_func,
    variadic=True,
    defaults={"preserve_type": False},
    doc="""Construct a new tile from per-thread kernel values.

    This function converts values computed using scalar kernel code to a tile
    representation for input into collective operations. Each thread of the block
    contributes one value, so the tile's trailing dimension is always ``block_dim``:

    * If the input value is a scalar, then the resulting tile has ``shape=(block_dim,)``
    * If the input value is a vector, then the resulting tile has
      ``shape=(length(vector), block_dim)``
    * If the input value is a vector, and ``preserve_type=True``, then the resulting
      tile has ``dtype=vector`` and ``shape=(block_dim,)``
    * If the input value is a matrix, then the resulting tile has
      ``shape=(rows, cols, block_dim)``
    * If the input value is a matrix, and ``preserve_type=True``, then the resulting
      tile has ``dtype=matrix`` and ``shape=(block_dim,)``

    Quaternion values are supported with ``preserve_type=True``. Use
    :func:`~warp.untile` to convert the tile back to per-thread values.

    Every thread of the block must reach this call. On CPU, the effective block width
    is ``1`` when :attr:`warp.config.enable_cpu_blocks` is ``False``, so scalar inputs
    produce a one-element tile. When enabled, the block width defaults to 256 and
    honors explicit block dimensions; the tile's trailing dimension follows that
    effective width. See :ref:`CPU Tile Semantics <cpu_tile_semantics>`.

    Args:
        x: A per-thread local value, e.g. scalar, vector, or matrix.
        preserve_type: If true, the tile will have the same data type as the input value.
            Must be a compile-time constant.

    Returns:
        If ``preserve_type=True``, a tile of type ``x.type`` of length ``block_dim``.
        Otherwise, an N-dimensional tile such that the first N-1 dimensions match the
        shape of ``x`` and the final dimension is of size ``block_dim``.

    Example:

        This example shows how to create a linear sequence from thread variables.

        .. testcode::
            :skipif: wp.get_device() == "cpu" or wp.get_cuda_device_count() == 0

            @wp.kernel
            def store_doubled_thread_indices(out: wp.array[int]):
                i = wp.tid()
                t = wp.tile(i * 2)
                wp.tile_store(out, t)

            out = wp.zeros(16, dtype=int)

            wp.launch(store_doubled_thread_indices, dim=16, outputs=[out], block_dim=16)

            print(out.numpy())

        .. testoutput::

            [ 0  2  4  6  8 10 12 14 16 18 20 22 24 26 28 30]""",
    group="Tile Primitives",
    export=False,
)


def untile_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return Any

    if len(arg_types) != 1:
        raise TypeError(f"untile() takes exactly 1 positional argument but {len(arg_types)} were given")

    t = arg_types["a"]

    if not is_tile(t):
        raise TypeError(f"untile() argument must be a tile, got {t!r}")

    if t.shape[-1] != warp._src.codegen.options["block_dim"]:
        raise ValueError(
            f"untile() argument last dimension {t.shape[-1]} does not match the expected block width {warp._src.codegen.options['block_dim']}"
        )

    if len(t.shape) == 1:
        return t.dtype
    elif len(t.shape) == 2:
        return warp._src.types.vector(t.shape[0], t.dtype)
    elif len(t.shape) == 3:
        return warp._src.types.matrix((t.shape[0], t.shape[1]), t.dtype)
    else:
        raise ValueError(f"untile() argument must have a positive size in dimension 0, but got {t.shape[0]}")


add_builtin(
    "untile",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...])},
    value_func=untile_value_func,
    variadic=True,
    doc="""Convert a tile back to per-thread values.

    This function converts a block-wide tile back to per-thread values.

    * If the input tile is 1D, then the resulting value will be a per-thread scalar
    * If the input tile is 2D, then the resulting value will be a per-thread vector of length M

    Args:
        a: A tile with dimensions ``shape=(M, block_dim)``

    Returns:
        A single value per-thread with the same data type as the tile.

    Example:

        This example shows how to create a linear sequence from thread variables:

        .. code-block:: python

            @wp.kernel
            def compute():
                i = wp.tid()

                # create block-wide tile
                t = wp.tile(i)*2

                # convert back to per-thread values
                s = wp.untile(t)

                print(s)

            wp.launch(compute, dim=16, inputs=[], block_dim=16)

        .. code-block:: text

            0
            2
            4
            6
            8
            ...
    """,
    group="Tile Primitives",
    export=False,
)


def tile_extract_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return Any

    # force the input tile to shared memory
    arg_types["a"].storage = "shared"

    # count the number of indices (all parameters except the tile "a")
    num_indices = len(arg_types) - 1
    tile_dtype = arg_types["a"].dtype
    tile_shape = arg_types["a"].shape

    if type_is_vector(tile_dtype):
        if num_indices == len(tile_shape):
            return tile_dtype
        elif num_indices == len(tile_shape) + 1:
            return tile_dtype._wp_scalar_type_
        else:
            raise IndexError(
                f"tile_extract: incorrect number of indices ({num_indices}) for tile shape {tuple(tile_shape)}"
            )
    elif type_is_matrix(tile_dtype):
        if num_indices == len(tile_shape):
            return tile_dtype
        elif num_indices == len(tile_shape) + 1:
            # row extract: returns a vector of length = matrix column count
            return vector(length=tile_dtype._shape_[1], dtype=tile_dtype._wp_scalar_type_)
        elif num_indices == len(tile_shape) + 2:
            return tile_dtype._wp_scalar_type_
        else:
            raise IndexError(
                f"tile_extract: incorrect number of indices ({num_indices}) for matrix tile shape {tuple(tile_shape)}"
            )
    else:
        # scalar element: index count must exactly match tile rank
        if num_indices == len(tile_shape):
            return tile_dtype
        raise IndexError(
            f"tile_extract: incorrect number of indices ({num_indices}) for tile shape {tuple(tile_shape)}"
        )


add_builtin(
    "tile_extract",
    input_types={"a": tile(dtype=Any, shape=tuple[int]), "i": int},
    value_func=tile_extract_value_func,
    variadic=False,
    doc="""Extract a single element from a tile.

    Each calling thread receives the element at the index it passes, so a block-uniform
    index gives every thread the same value while a per-thread index gives each thread its
    own element. The current implementation places ``a`` in shared memory before
    extraction, where it counts against the block's shared-memory budget (see
    :ref:`tile_shared_memory_budget`).

    Pass one index per tile dimension to read the element itself. A tile of vectors
    accepts one extra index, which selects a scalar component. A tile of matrices accepts
    one extra index, which returns the corresponding row as a vector, or two, which select
    a scalar element.

    Args:
        a: Tile to extract the element from. All index arguments may be runtime values.
        i: Index along the first dimension of ``a``. May be a runtime value. It must be
            non-negative and less than that dimension's extent.

    Returns:
        The element at index ``i`` of a 1D tile, with the same data type as the tile's
        elements.

    Example:

        .. testcode::

            @wp.kernel
            def shift_right(a: wp.array[float], out: wp.array[float]):
                block, lane = wp.tid()
                t = wp.tile_load(a, shape=5)

                # the index is block-uniform and may differ between blocks
                value = wp.tile_extract(t, block + 1)
                if lane == 0:
                    out[block] = value

            a = wp.array(np.arange(5, dtype=np.float32) * 10.0, dtype=float)
            out = wp.zeros(4, dtype=float)

            wp.launch_tiled(shift_right, dim=4, inputs=[a], outputs=[out], block_dim=4)

            print(out.numpy())

        .. testoutput::

            [10. 20. 30. 40.]""",
    group="Tile Primitives",
    export=False,
)

add_builtin(
    "tile_extract",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "j": int},
    value_func=tile_extract_value_func,
    variadic=False,
    doc="""Extract a single element from a tile.

    Two-index overload: both indices select an element of a 2D tile, or ``i`` indexes a
    1D tile of vectors and ``j`` selects a component of that vector, or ``i`` indexes a
    1D tile of matrices and ``j`` selects a row of that matrix. See the
    ``wp.tile_extract(a, i)`` overload for usage details and an example.

    Args:
        a: Tile to extract the element from. All index arguments may be runtime values.
        i: Index along the first dimension
        j: Index along the second dimension, or vector component index,
            or matrix row index

    Returns:
        The element at ``(i, j)`` of a 2D tile, with the same data type as the tile's
        elements; the scalar component ``j`` of the vector element at ``i``; or row ``j``
        of the matrix element at ``i``, as a vector.""",
    group="Tile Primitives",
    export=False,
)

add_builtin(
    "tile_extract",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "j": int, "k": int},
    value_func=tile_extract_value_func,
    variadic=False,
    doc="""Extract a single element from a tile.

    Three-index overload: the indices select an element of a 3D tile, a component from a
    2D tile of vectors, a row from a 2D tile of matrices, or an entry from a 1D tile of
    matrices. See the ``wp.tile_extract(a, i)`` overload for usage details and an example.

    Args:
        a: Tile to extract the element from. All index arguments may be runtime values.
        i: Index along the first dimension
        j: Index along the second dimension, or first matrix index
        k: Index along the third dimension, or vector index, or second
            matrix index

    Returns:
        The selected tile element, vector component, matrix row, or matrix entry. A matrix
        row is returned as a vector; a vector component or matrix entry is returned as a
        scalar.""",
    group="Tile Primitives",
    export=False,
)

add_builtin(
    "tile_extract",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "j": int, "k": int, "l": int},
    value_func=tile_extract_value_func,
    variadic=False,
    doc="""Extract a single element from a tile.

    Four-index overload: the indices select an element of a 4D tile, a component from a
    3D tile of vectors, a row from a 3D tile of matrices, or an entry from a 2D tile of
    matrices. See the ``wp.tile_extract(a, i)`` overload for usage details and an example.

    Args:
        a: Tile to extract the element from. All index arguments may be runtime values.
        i: Index along the first dimension
        j: Index along the second dimension
        k: Index along the third dimension, or first matrix index
        l: Index along the fourth dimension, or vector index, or second
            matrix index

    Returns:
        The selected tile element, vector component, matrix row, or matrix entry. A matrix
        row is returned as a vector; a vector component or matrix entry is returned as a
        scalar.""",
    group="Tile Primitives",
    export=False,
)

add_builtin(
    "tile_extract",
    input_types={
        "a": tile(dtype=Any, shape=tuple[int, ...]),
        "i": int,
        "j": int,
        "k": int,
        "l": int,
        "m": int,
    },
    value_func=tile_extract_value_func,
    variadic=False,
    doc="""Extract a single element from a tile.

    Five-index overload: the indices select an element of a 5D tile, a component from a
    4D tile of vectors, a row from a 4D tile of matrices, or an entry from a 3D tile of
    matrices. See the ``wp.tile_extract(a, i)`` overload for usage details and an example.

    Args:
        a: Tile to extract the element from. All index arguments may be runtime values.
        i: Index along the first dimension
        j: Index along the second dimension
        k: Index along the third dimension
        l: Index along the fourth dimension, or first matrix index
        m: Vector index, or second matrix index

    Returns:
        The selected tile element, vector component, matrix row, or matrix entry. A matrix
        row is returned as a vector; a vector component or matrix entry is returned as a
        scalar.""",
    group="Tile Primitives",
    export=False,
)

add_builtin(
    "tile_extract",
    input_types={
        "a": tile(dtype=Any, shape=tuple[int, int, int, int]),
        "i": int,
        "j": int,
        "k": int,
        "l": int,
        "m": int,
        "n": int,
    },
    value_func=tile_extract_value_func,
    variadic=False,
    doc="""Extract a single element from a tile.

    Six-index overload: the indices select an element of a 4D tile of matrices,
    followed by a row and a column index. See the ``wp.tile_extract(a, i)`` overload for usage
    details and an example.

    Args:
        a: Tile to extract the element from
        i: Index along the first dimension
        j: Index along the second dimension
        k: Index along the third dimension
        l: Index along the fourth dimension
        m: First matrix index
        n: Second matrix index

    Returns:
        The scalar component ``(m, n)`` of the matrix element at the specified tile
        indices.""",
    group="Tile Primitives",
    export=False,
)


def tile_scatter_add_value_func(arg_types, arg_values):
    if arg_types is None:
        return None

    t = arg_types["a"]
    if not is_tile(t):
        raise TypeError(f"tile_scatter_add() 'a' argument must be a tile, got {t!r}")

    t.storage = "shared"

    num_indices = sum(1 for k in arg_types if k in {"i", "j", "k", "l"})
    if num_indices != len(t.shape):
        raise IndexError(
            f"tile_scatter_add: incorrect number of indices ({num_indices}) for tile shape {tuple(t.shape)}"
        )

    value_type = arg_types["value"]
    if not types_equal(t.dtype, value_type):
        raise TypeError(
            f"tile_scatter_add() 'value' type must match tile dtype, got {value_type} and tile dtype {t.dtype}"
        )

    return None


def tile_scatter_add_dispatch_func(input_types, return_type, args):
    atomic = args["atomic"]
    if atomic.constant is None:
        raise ValueError(
            "tile_scatter_add() 'atomic' must be a compile-time constant (True or False), not a runtime variable"
        )
    idx_names = [x for x in "ijkl" if args.get(x) is not None]
    func_args = (args["a"], *(args[x] for x in idx_names), args["value"], args["has_value"])
    if atomic.constant is False:
        template_args = (False,)
    else:
        template_args = ()
    return (func_args, template_args)


add_builtin(
    "tile_scatter_add",
    input_types={
        "a": tile(dtype=Any, shape=tuple[int, ...]),
        "i": int,
        "value": Any,
        "has_value": builtins.bool,
        "atomic": builtins.bool,
    },
    value_func=tile_scatter_add_value_func,
    dispatch_func=tile_scatter_add_dispatch_func,
    defaults={"atomic": True},
    doc="""Scatter-add a per-thread value into a shared-memory tile.

    This is a cooperative operation, so every thread in the block must call it. Threads
    with ``has_value=True`` add ``value`` at index ``i``; threads with nothing to add pass
    ``has_value=False``. Threads that collide on an index are applied in an unspecified
    order, so for floating-point values the rounding of the accumulated result is not
    reproducible. The updates are available to subsequent tile operations when the call
    returns.

    Because the values come from individual threads, the result depends on
    ``block_dim`` and differs on CPU, which runs a single lane per block (see
    :ref:`cpu_tile_semantics`). In a backward pass the adjoint of ``value`` picks up the
    tile's gradient at ``i``.

    For Warp struct elements, only fields whose underlying scalar type supports addition
    are accumulated. Boolean, narrow-integer, array, and other non-accumulating fields
    remain unchanged.

    Args:
        a: Tile to scatter-add into. It is always placed in shared memory; a register tile
            passed here is promoted.
        i: Index of the element to add to. Must be valid when ``has_value`` is ``True``.
        value: The value to add (must match the tile's dtype).
        has_value: Whether this thread should perform the add.
        atomic: If True, accumulate with an atomic add. Pass False — a compile-time
            constant — only when you can guarantee that no two threads of the block target
            the same index in this call: a plain read-modify-write is then used and
            conflicting updates are lost.

    Example:

        .. testcode::
            :skipif: wp.get_cuda_device_count() == 0

            @wp.kernel
            def histogram(data: wp.array[float], bins_out: wp.array[float]):
                _block, i = wp.tid()
                bins = wp.tile_zeros(shape=4, dtype=float, storage="shared")
                # bin values in [0, 8) into four bins of width 2
                b = int(data[i] / 2.0)
                wp.tile_scatter_add(bins, b, 1.0, True)
                wp.tile_store(bins_out, bins)

            data = wp.array([0.5, 2.0, 3.0, 4.0, 4.5, 5.5, 6.0, 7.0], dtype=float)
            bins_out = wp.zeros(4, dtype=float)
            wp.launch_tiled(histogram, dim=1, inputs=[data], outputs=[bins_out], block_dim=8)
            print(bins_out.numpy())

        .. testoutput::

            [1. 2. 3. 2.]
    """,
    group="Tile Primitives",
    export=False,
)
add_builtin(
    "tile_scatter_add",
    input_types={
        "a": tile(dtype=Any, shape=tuple[int, ...]),
        "i": int,
        "j": int,
        "value": Any,
        "has_value": builtins.bool,
        "atomic": builtins.bool,
    },
    value_func=tile_scatter_add_value_func,
    dispatch_func=tile_scatter_add_dispatch_func,
    defaults={"atomic": True},
    group="Tile Primitives",
    export=False,
    doc="""Scatter-add a per-thread value into a 2D shared-memory tile.

    Overload taking one index per tile dimension. For usage details and an example,
    see the ``wp.tile_scatter_add(a, i, value, has_value)`` overload.""",
)
add_builtin(
    "tile_scatter_add",
    input_types={
        "a": tile(dtype=Any, shape=tuple[int, ...]),
        "i": int,
        "j": int,
        "k": int,
        "value": Any,
        "has_value": builtins.bool,
        "atomic": builtins.bool,
    },
    value_func=tile_scatter_add_value_func,
    dispatch_func=tile_scatter_add_dispatch_func,
    defaults={"atomic": True},
    group="Tile Primitives",
    export=False,
    doc="""Scatter-add a per-thread value into a 3D shared-memory tile.

    Overload taking one index per tile dimension. For usage details and an example,
    see the ``wp.tile_scatter_add(a, i, value, has_value)`` overload.""",
)
add_builtin(
    "tile_scatter_add",
    input_types={
        "a": tile(dtype=Any, shape=tuple[int, ...]),
        "i": int,
        "j": int,
        "k": int,
        "l": int,
        "value": Any,
        "has_value": builtins.bool,
        "atomic": builtins.bool,
    },
    value_func=tile_scatter_add_value_func,
    dispatch_func=tile_scatter_add_dispatch_func,
    defaults={"atomic": True},
    group="Tile Primitives",
    export=False,
    doc="""Scatter-add a per-thread value into a 4D shared-memory tile.

    Overload taking one index per tile dimension. For usage details and an example,
    see the ``wp.tile_scatter_add(a, i, value, has_value)`` overload.""",
)


def tile_scatter_masked_value_func(arg_types, arg_values):
    if arg_types is None:
        return None

    t = arg_types["a"]
    if not is_tile(t):
        raise TypeError(f"tile_scatter_masked() 'a' argument must be a tile, got {t!r}")

    t.storage = "shared"

    num_indices = len(arg_types) - 3  # subtract 'a', 'value', 'has_value'
    if num_indices != len(t.shape):
        raise IndexError(
            f"tile_scatter_masked() incorrect number of indices ({num_indices}) for tile shape {tuple(t.shape)}"
        )

    value_type = arg_types["value"]
    if not types_equal(t.dtype, value_type):
        raise TypeError(
            f"tile_scatter_masked() 'value' type must match tile dtype, got {value_type} and tile dtype {t.dtype}"
        )

    return None


add_builtin(
    "tile_scatter_masked",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "value": Any, "has_value": builtins.bool},
    value_func=tile_scatter_masked_value_func,
    doc="""Write a per-thread value into a shared-memory tile.

    This is a cooperative operation, so every thread in the block must call it. Threads
    with ``has_value=True`` write ``value`` at index ``i``; threads with nothing to write
    pass ``has_value=False``. The writes are available to subsequent tile operations when
    the call returns.

    Each index must be written by at most one thread per call; conflicting writes are
    undefined. Use :func:`~warp.tile_scatter_add` when several threads may target the same
    index.

    Because the values come from individual threads, the result depends on ``block_dim``
    and differs on CPU, which runs a single lane per block (see
    :ref:`cpu_tile_semantics`). In a backward pass the adjoint of ``value`` takes the
    tile's gradient at ``i``, which is then cleared.

    Args:
        a: Tile to write into; a register tile is promoted to shared memory.
        i: Index of the element to write. Must be valid when ``has_value`` is ``True``.
        value: The value to write (must match the tile's dtype).
        has_value: Whether this thread should perform the write.

    Example:

        .. testcode::
            :skipif: wp.get_cuda_device_count() == 0

            @wp.kernel
            def reverse_lanes(src: wp.array[int], dst: wp.array[int]):
                _block, i = wp.tid()
                t = wp.tile_zeros(shape=8, dtype=int, storage="shared")
                # a permutation: every slot is written by exactly one thread
                wp.tile_scatter_masked(t, 7 - i, src[i], True)
                wp.tile_store(dst, t)

            src = wp.array(np.arange(1, 9), dtype=int)
            dst = wp.zeros(8, dtype=int)
            wp.launch_tiled(reverse_lanes, dim=1, inputs=[src], outputs=[dst], block_dim=8)
            print(dst.numpy())

        .. testoutput::

            [8 7 6 5 4 3 2 1]
    """,
    group="Tile Primitives",
    export=False,
)
add_builtin(
    "tile_scatter_masked",
    input_types={
        "a": tile(dtype=Any, shape=tuple[int, ...]),
        "i": int,
        "j": int,
        "value": Any,
        "has_value": builtins.bool,
    },
    value_func=tile_scatter_masked_value_func,
    group="Tile Primitives",
    export=False,
    doc="""Write a per-thread value into a 2D shared-memory tile.

    Overload taking one index per tile dimension. For usage details and an example,
    see the ``wp.tile_scatter_masked(a, i, value, has_value)`` overload.""",
)
add_builtin(
    "tile_scatter_masked",
    input_types={
        "a": tile(dtype=Any, shape=tuple[int, ...]),
        "i": int,
        "j": int,
        "k": int,
        "value": Any,
        "has_value": builtins.bool,
    },
    value_func=tile_scatter_masked_value_func,
    group="Tile Primitives",
    export=False,
    doc="""Write a per-thread value into a 3D shared-memory tile.

    Overload taking one index per tile dimension. For usage details and an example,
    see the ``wp.tile_scatter_masked(a, i, value, has_value)`` overload.""",
)
add_builtin(
    "tile_scatter_masked",
    input_types={
        "a": tile(dtype=Any, shape=tuple[int, ...]),
        "i": int,
        "j": int,
        "k": int,
        "l": int,
        "value": Any,
        "has_value": builtins.bool,
    },
    value_func=tile_scatter_masked_value_func,
    group="Tile Primitives",
    export=False,
    doc="""Write a per-thread value into a 4D shared-memory tile.

    Overload taking one index per tile dimension. For usage details and an example,
    see the ``wp.tile_scatter_masked(a, i, value, has_value)`` overload.""",
)


def tile_inplace_value_func(arg_types, arg_values):
    if arg_types is None:
        return None

    if not types_equal(arg_types["a"].dtype, arg_types["value"]):
        raise TypeError(
            f"'value' must have the same dtype as target tile for inplace ops, got {arg_types['a'].dtype} and {arg_types['value']}"
        )

    # force the input tile to shared memory
    # as inplace addition/subtraction relies on shared memory atomics
    arg_types["a"].storage = "shared"

    return None


def _check_tile_matrix_row_value(value_type, tile_dtype, op_name):
    row_type = tile_dtype._wp_row_type_
    if not type_is_vector(value_type) or not types_equal(value_type, row_type):
        raise TypeError(
            f"{op_name}: expected a vector source of type {type_repr(row_type)} for matrix-dtype tile row, "
            f"got {type_repr(value_type)}"
        )


def tile_inplace_tile_value_func(arg_types, arg_values):
    if arg_types is None:
        return None

    a = arg_types["a"]
    b = arg_types["b"]

    if not is_tile(a):
        raise TypeError(f"Tile inplace operator left-hand side must be a tile, got {a!r}")
    if not is_tile(b):
        raise TypeError(f"Tile inplace operator right-hand side must be a tile, got {b!r}")

    if a.shape != b.shape:
        raise ValueError(f"Tile inplace arguments must have the same shape, got {a.shape} and {b.shape}")

    if not types_equal(a.dtype, b.dtype):
        raise TypeError(f"Tile inplace arguments must have the same dtype, got {a.dtype} and {b.dtype}")

    return None


def tile_inplace_bitwise_value_func(arg_types, arg_values):
    if arg_types is not None and type_is_struct(arg_types["a"].dtype):
        raise TypeError("Tile bitwise inplace operators do not support Warp struct tile elements")

    return tile_inplace_value_func(arg_types, arg_values)


def tile_inplace_tile_bitwise_value_func(arg_types, arg_values):
    if arg_types is not None and type_is_struct(arg_types["a"].dtype):
        raise TypeError("Tile bitwise inplace operators do not support Warp struct tile elements")

    return tile_inplace_tile_value_func(arg_types, arg_values)


add_builtin(
    "tile_add_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "value": Any},
    value_func=tile_inplace_value_func,
    group="Tile Primitives",
    hidden=True,
    export=False,
)
add_builtin(
    "tile_add_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "j": int, "value": Any},
    value_func=tile_inplace_value_func,
    group="Tile Primitives",
    hidden=True,
    export=False,
)
add_builtin(
    "tile_add_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "j": int, "k": int, "value": Any},
    value_func=tile_inplace_value_func,
    group="Tile Primitives",
    hidden=True,
    export=False,
)
add_builtin(
    "tile_add_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "j": int, "k": int, "l": int, "value": Any},
    value_func=tile_inplace_value_func,
    group="Tile Primitives",
    hidden=True,
    export=False,
)

add_builtin(
    "tile_sub_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "value": Any},
    value_func=tile_inplace_value_func,
    group="Tile Primitives",
    hidden=True,
    export=False,
)
add_builtin(
    "tile_sub_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "j": int, "value": Any},
    value_func=tile_inplace_value_func,
    group="Tile Primitives",
    hidden=True,
    export=False,
)
add_builtin(
    "tile_sub_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "j": int, "k": int, "value": Any},
    value_func=tile_inplace_value_func,
    group="Tile Primitives",
    hidden=True,
    export=False,
)
add_builtin(
    "tile_sub_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "j": int, "k": int, "l": int, "value": Any},
    value_func=tile_inplace_value_func,
    group="Tile Primitives",
    hidden=True,
    export=False,
)

add_builtin(
    "tile_bit_and_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "value": Any},
    value_func=tile_inplace_bitwise_value_func,
    group="Tile Primitives",
    hidden=True,
    export=False,
    is_differentiable=False,
)
add_builtin(
    "tile_bit_and_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "j": int, "value": Any},
    value_func=tile_inplace_bitwise_value_func,
    group="Tile Primitives",
    hidden=True,
    export=False,
    is_differentiable=False,
)
add_builtin(
    "tile_bit_and_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "j": int, "k": int, "value": Any},
    value_func=tile_inplace_bitwise_value_func,
    group="Tile Primitives",
    hidden=True,
    export=False,
    is_differentiable=False,
)
add_builtin(
    "tile_bit_and_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "j": int, "k": int, "l": int, "value": Any},
    value_func=tile_inplace_bitwise_value_func,
    group="Tile Primitives",
    hidden=True,
    export=False,
    is_differentiable=False,
)

add_builtin(
    "tile_bit_or_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "value": Any},
    value_func=tile_inplace_bitwise_value_func,
    group="Tile Primitives",
    hidden=True,
    export=False,
    is_differentiable=False,
)
add_builtin(
    "tile_bit_or_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "j": int, "value": Any},
    value_func=tile_inplace_bitwise_value_func,
    group="Tile Primitives",
    hidden=True,
    export=False,
    is_differentiable=False,
)
add_builtin(
    "tile_bit_or_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "j": int, "k": int, "value": Any},
    value_func=tile_inplace_bitwise_value_func,
    group="Tile Primitives",
    hidden=True,
    export=False,
    is_differentiable=False,
)
add_builtin(
    "tile_bit_or_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "j": int, "k": int, "l": int, "value": Any},
    value_func=tile_inplace_bitwise_value_func,
    group="Tile Primitives",
    hidden=True,
    export=False,
    is_differentiable=False,
)

add_builtin(
    "tile_bit_xor_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "value": Any},
    value_func=tile_inplace_bitwise_value_func,
    group="Tile Primitives",
    hidden=True,
    export=False,
    is_differentiable=False,
)
add_builtin(
    "tile_bit_xor_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "j": int, "value": Any},
    value_func=tile_inplace_bitwise_value_func,
    group="Tile Primitives",
    hidden=True,
    export=False,
    is_differentiable=False,
)
add_builtin(
    "tile_bit_xor_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "j": int, "k": int, "value": Any},
    value_func=tile_inplace_bitwise_value_func,
    group="Tile Primitives",
    hidden=True,
    export=False,
    is_differentiable=False,
)
add_builtin(
    "tile_bit_xor_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "i": int, "j": int, "k": int, "l": int, "value": Any},
    value_func=tile_inplace_bitwise_value_func,
    group="Tile Primitives",
    hidden=True,
    export=False,
    is_differentiable=False,
)


def tile_transpose_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, int])

    if len(arg_types) != 1:
        raise TypeError(f"tile_transpose() takes exactly 1 positional argument but {len(arg_types)} were given")

    t = arg_types["a"]

    if not is_tile(t):
        raise TypeError(f"tile_transpose() argument must be a tile, got {t!r}")

    layout = None

    # flip layout
    if t.layout == "rowmajor":
        layout = "colmajor"
    elif t.layout == "colmajor":
        layout = "rowmajor"

    # force the input tile to shared memory
    t.storage = "shared"

    return tile(
        dtype=t.dtype,
        shape=t.shape[::-1],
        storage=t.storage,
        strides=t.strides[::-1],
        layout=layout,
        owner=False,
    )


add_builtin(
    "tile_transpose",
    input_types={"a": tile(dtype=Any, shape=tuple[int, int])},
    value_func=tile_transpose_value_func,
    variadic=True,
    doc="""Transpose a 2D tile.

    The result aliases ``a`` with reversed shape, so writing through it modifies ``a``.
    The current implementation places ``a`` in shared memory before transposing. The
    result is non-owning and allocates no additional storage.

    Args:
        a: 2D tile to transpose with ``shape=(M,N)``

    Returns:
        A non-owning tile with ``shape=(N,M)`` that aliases ``a``.

    Example:

        .. testcode::

            @wp.kernel
            def transpose_matrix(a: wp.array2d[float], out: wp.array2d[float]):
                t = wp.tile_load(a, shape=(2, 3))

                wp.tile_store(out, wp.tile_transpose(t))

            a = wp.array(np.arange(1, 7, dtype=np.float32).reshape(2, 3), dtype=float)
            out = wp.zeros((3, 2), dtype=float)

            wp.launch_tiled(transpose_matrix, dim=1, inputs=[a], outputs=[out], block_dim=4)

            print(out.numpy())

        .. testoutput::

            [[1. 4.]
             [2. 5.]
             [3. 6.]]""",
    group="Tile Primitives",
    export=False,
)


def tile_broadcast_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    t = arg_types["a"]

    # target shape and strides
    target_shape = extract_tuple(arg_values["shape"], as_constant=True)

    if None in target_shape:
        raise ValueError("Tile functions require shape to be a compile time constant.")
    if not 1 <= len(target_shape) <= 4:
        raise ValueError(f"tile_broadcast() output must have between one and four dimensions, got {len(target_shape)}")

    target_strides = [0] * len(target_shape)

    offset = len(target_shape) - len(t.shape)

    # compute target strides
    for i in reversed(range(len(target_shape))):
        j = i - offset

        if j < 0:
            target_strides[i] = 0
        else:
            # try to broadcast each dimension
            if t.shape[j] == 1:
                target_strides[i] = 0
            elif t.shape[j] == target_shape[i]:
                target_strides[i] = t.strides[j]
            else:
                raise ValueError(
                    f"tile_broadcast() cannot broadcast dimension {t.shape[j]} into {target_shape[i]} at index {i}"
                )

    # force the input tile to shared memory
    t.storage = "shared"

    return tile(dtype=t.dtype, shape=target_shape, storage=t.storage, strides=target_strides, owner=False)


def tile_broadcast_dispatch_func(arg_types: Mapping[str, type], return_type: Any, arg_values: Mapping[str, Var]):
    tile = arg_values["a"]

    if len(return_type.shape) != len(return_type.strides):
        raise RuntimeError(
            f"tile_broadcast() shape and strides must have the same rank, got shape rank {len(return_type.shape)} "
            f"and stride rank {len(return_type.strides)}"
        )
    if not 1 <= len(return_type.shape) <= 4:
        raise RuntimeError(
            f"tile_broadcast() output must have between one and four dimensions, got {len(return_type.shape)}"
        )
    template_args = [*return_type.shape, *return_type.strides]

    return ((tile,), template_args)


add_builtin(
    "tile_broadcast",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "shape": tuple[int, ...]},
    value_func=tile_broadcast_value_func,
    dispatch_func=tile_broadcast_dispatch_func,
    variadic=False,
    doc="""Broadcast a tile to a larger shape.

    Broadcasting follows :func:`numpy.broadcast_to`: the shapes are aligned from the
    right, each source dimension must either match the target or have length one, and
    leading dimensions may be added. It is one-way, to the explicit target ``shape``,
    which must have between one and four dimensions.

    The result aliases ``a`` instead of copying it. The current implementation places
    ``a`` in shared memory; the result is non-owning and allocates no additional storage.
    The result is writable, but every position along a broadcast dimension refers to the
    same element of ``a``, so a write updates all of them. Concurrent or collective
    writes of different values through aliased positions race; treat the view as read-only
    unless each underlying element has exactly one writer.

    Args:
        a: Tile to broadcast
        shape: The shape to broadcast to, whose entries must be compile-time constants
            and which must have at least as many dimensions as ``a``

    Returns:
        A non-owning tile with the broadcast shape that aliases ``a``.

    Example:

        .. testcode::

            @wp.kernel
            def repeat_row(a: wp.array[float], out: wp.array2d[float]):
                t = wp.tile_load(a, shape=3)
                b = wp.tile_broadcast(t, shape=(2, 3))

                wp.tile_store(out, b)

            a = wp.array([1.0, 2.0, 3.0], dtype=float)
            out = wp.zeros((2, 3), dtype=float)

            wp.launch_tiled(repeat_row, dim=1, inputs=[a], outputs=[out], block_dim=4)

            print(out.numpy())

        .. testoutput::

            [[1. 2. 3.]
             [1. 2. 3.]]""",
    group="Tile Primitives",
    export=False,
)


def tile_sum_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Any, shape=(1,))

    if len(arg_types) != 1:
        raise TypeError(f"tile_sum() takes exactly 1 positional argument but {len(arg_types)} were given")

    a = arg_types["a"]

    if not is_tile(a):
        raise TypeError(f"tile_sum() argument must be a tile, got {a!r}")

    return tile(dtype=a.dtype, shape=(1,))


add_builtin(
    "tile_sum",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...])},
    value_func=tile_sum_value_func,
    variadic=True,
    doc="""Compute the sum of all elements of a tile.

    This is a cooperative operation: the threads of the block divide the work between
    them, so every thread must reach the call.

    The reduction covers every element of ``a`` regardless of its rank. Elements are
    combined in an unspecified order, so a floating-point sum may vary with ``block_dim``
    and between CPU and GPU.

    Args:
        a: The tile to sum. Any element type supporting addition is accepted, including
            vector and matrix elements.

    Returns:
        A shape-``(1,)`` register tile holding the sum. Read the value with ``[0]``, or
        write it out with :func:`~warp.tile_store`.

    Example:

        .. testcode::

            @wp.kernel
            def sum_elements(x: wp.array2d[float], s: wp.array[float]):
                t = wp.tile_load(x, shape=(2, 3))
                wp.tile_store(s, wp.tile_sum(t))

            x = wp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=float)
            s = wp.zeros(1, dtype=float)

            wp.launch_tiled(sum_elements, dim=1, inputs=[x], outputs=[s], block_dim=4)

            print(s.numpy())

        .. testoutput::

            [21.]""",
    group="Tile Primitives",
    export=False,
)


def tile_dot_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Any, shape=(1,))

    a = arg_types["a"]
    b = arg_types["b"]

    if not is_tile(a):
        raise TypeError(f"tile_dot() first argument must be a tile, got {a!r}")
    if not is_tile(b):
        raise TypeError(f"tile_dot() second argument must be a tile, got {b!r}")
    if a.shape != b.shape:
        raise TypeError(f"tile_dot() arguments must have the same shape, got {a.shape} and {b.shape}")
    if not types_equal(a.dtype, b.dtype):
        raise TypeError(f"tile_dot() arguments must have the same dtype, got {a.dtype} and {b.dtype}")
    if type_is_struct(a.dtype):
        raise TypeError("tile_dot() does not support Warp struct tile elements")

    return tile(dtype=type_scalar_type(a.dtype), shape=(1,))


add_builtin(
    "tile_dot",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "b": tile(dtype=Any, shape=tuple[int, ...])},
    value_func=tile_dot_value_func,
    doc="""Compute the dot product of two tiles.

    This is a cooperative operation: the threads of the block divide the work between
    them, so every thread must reach the call.

    Contracts corresponding elements and sums the results over the whole tile. For scalar
    tiles this is the standard dot product; for vector tiles each pair is contracted with
    :func:`~warp.dot`; for matrix tiles it is the Frobenius inner product.

    Mathematically equivalent to ``wp.tile_sum(a * b)`` for scalar tiles,
    ``wp.tile_sum(wp.tile_map(wp.dot, a, b))`` for vector tiles, and
    ``wp.tile_sum(wp.tile_map(wp.ddot, a, b))`` for matrix tiles, but without the
    intermediate tile those forms would materialize. The summation order is not
    guaranteed to match, so floating-point results may differ in the last bits.

    Args:
        a: First tile operand.
        b: Second tile operand with the same shape and dtype as ``a``. The element type
            must be scalar, vector, or matrix.

    Returns:
        A shape-``(1,)`` register tile holding the result, with the scalar type of the
        operands' elements. Read the value with ``[0]``.

    Example:

        .. testcode::

            @wp.kernel
            def dot_product(a: wp.array[float], b: wp.array[float], out: wp.array[float]):
                ta = wp.tile_load(a, shape=4)
                tb = wp.tile_load(b, shape=4)
                wp.tile_store(out, wp.tile_dot(ta, tb))

            a = wp.array([1.0, 2.0, 3.0, 4.0], dtype=float)
            b = wp.array([10.0, 20.0, 30.0, 40.0], dtype=float)
            out = wp.zeros(1, dtype=float)

            wp.launch_tiled(dot_product, dim=1, inputs=[a, b], outputs=[out], block_dim=2)

            print(out.numpy())

        .. testoutput::

            [300.]""",
    group="Tile Primitives",
    export=False,
)


def tile_axpy_value_func(arg_types, arg_values):
    if arg_types is None:
        return None

    alpha = arg_types["alpha"]
    src = arg_types["src"]
    dest = arg_types["dest"]

    if not is_tile(src):
        raise TypeError(f"tile_axpy() 'src' argument must be a tile, got {src!r}")
    if not is_tile(dest):
        raise TypeError(f"tile_axpy() 'dest' argument must be a tile, got {dest!r}")
    if dest.shape != src.shape:
        raise TypeError(f"tile_axpy() 'dest' and 'src' must have the same shape, got {dest.shape} and {src.shape}")
    if not types_equal(dest.dtype, src.dtype):
        raise TypeError(f"tile_axpy() 'dest' and 'src' must have the same dtype, got {dest.dtype} and {src.dtype}")
    if type_is_struct(dest.dtype):
        raise TypeError("tile_axpy() does not support Warp struct tile elements")
    if is_tile(alpha):
        raise TypeError(f"tile_axpy() 'alpha' must be a scalar, got tile {alpha!r}")
    if not type_is_scalar(alpha):
        raise TypeError(f"tile_axpy() 'alpha' must be a scalar type, got {alpha}")
    tile_scalar = type_scalar_type(dest.dtype)
    if not types_equal(tile_scalar, alpha):
        raise TypeError(
            f"tile_axpy() 'alpha' must match the tile's scalar type, got {alpha} for tile scalar type {tile_scalar}"
        )

    return None


add_builtin(
    "tile_axpy",
    input_types={
        "alpha": Any,
        "src": tile(dtype=Any, shape=tuple[int, ...]),
        "dest": tile(dtype=Any, shape=tuple[int, ...]),
    },
    value_func=tile_axpy_value_func,
    doc="""Scale ``src`` by ``alpha`` and accumulate it into ``dest``, in place.

    This is a cooperative operation: the threads of the block divide the work between
    them, so every thread must reach the call.

    Updates ``dest`` element-wise as ``dest += alpha * src`` without materializing the
    scaled tile. Either tile may be in register or shared storage.

    Args:
        alpha: Scalar multiplier. Must match the tiles' underlying scalar type, for
            example a :class:`warp.float32` value for a ``vec3f`` tile.
        src: Source tile with the same shape and dtype as ``dest``. The element type must
            be scalar, vector, or matrix.
        dest: Destination tile, modified in place.

    Example:

        .. testcode::

            @wp.kernel
            def scale_and_accumulate(src: wp.array[float], dest: wp.array[float]):
                s = wp.tile_load(src, shape=4)
                d = wp.tile_load(dest, shape=4)
                wp.tile_axpy(2.0, s, d)
                wp.tile_store(dest, d)

            src = wp.array([10.0, 20.0, 30.0, 40.0], dtype=float)
            dest = wp.array([1.0, 2.0, 3.0, 4.0], dtype=float)

            wp.launch_tiled(scale_and_accumulate, dim=1, inputs=[src], outputs=[dest], block_dim=2)

            print(dest.numpy())

        .. testoutput::

            [21. 42. 63. 84.]""",
    group="Tile Primitives",
    export=False,
)


def tile_sum_axis_value_func(arg_types, arg_values):
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    a = arg_types["a"]

    if not is_tile(a):
        raise TypeError(f"tile_sum() 'a' argument must be a tile, got {a!r}")

    # force input tile to shared
    a.storage = "shared"

    axis = arg_values["axis"]
    shape = a.shape

    if axis < 0 or axis >= len(shape):
        raise ValueError(f"tile_sum() axis {axis} is out of bounds for tile with {len(shape)} dimensions")

    # shape is identical less the axis reduction is along
    if len(shape) > 1:
        new_shape = shape[:axis] + shape[axis + 1 :]
    else:
        new_shape = (1,)

    return tile(dtype=a.dtype, shape=new_shape)


def tile_sum_axis_dispatch_func(arg_types: Mapping[str, type], return_type: Any, arg_values: Mapping[str, Var]):
    tile = arg_values["a"]
    axis_var = arg_values["axis"]
    if not hasattr(axis_var, "constant") or axis_var.constant is None:
        raise ValueError("tile_sum() axis must be a compile-time constant")
    axis = axis_var.constant

    return ((tile,), (axis,))


add_builtin(
    "tile_sum",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "axis": int},
    value_func=tile_sum_axis_value_func,
    dispatch_func=tile_sum_axis_dispatch_func,
    native_func="tile_sum_axis",
    adjoint_uses_template_args=True,
    doc="""Compute the sum of the tile elements along one axis.

    This is a cooperative operation: the threads of the block divide the work between
    them, so every thread must reach the call.

    Reduces over ``axis``, producing a tile with that dimension removed. The input tile is
    placed in shared memory automatically, so it counts against the block's shared-memory
    budget (see :ref:`tile_shared_memory_budget`) even when the input uses register
    storage. Elements are combined in an unspecified order, so a floating-point sum may
    vary with ``block_dim`` and between CPU and GPU.

    Args:
        a: The input tile.
        axis: The axis to reduce over. Must be a compile-time constant in
            ``[0, len(shape))``.

    Returns:
        A register tile with the same dtype as ``a``. For an input with two or more dimensions,
        the result has the shape of ``a`` with ``axis`` removed. For a one-dimensional input,
        it has shape ``(1,)``.

    Example:

        .. testcode::

            @wp.kernel
            def sum_rows_and_columns(x: wp.array2d[float], row_sums: wp.array[float], col_sums: wp.array[float]):
                t = wp.tile_load(x, shape=(2, 3))
                # axis=1 sums along each row, axis=0 down each column
                wp.tile_store(row_sums, wp.tile_sum(t, axis=1))
                wp.tile_store(col_sums, wp.tile_sum(t, axis=0))

            x = wp.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]], dtype=float)
            row_sums = wp.zeros(2, dtype=float)
            col_sums = wp.zeros(3, dtype=float)

            wp.launch_tiled(sum_rows_and_columns, dim=1, inputs=[x], outputs=[row_sums, col_sums], block_dim=4)

            print(row_sums.numpy())
            print(col_sums.numpy())

        .. testoutput::

            [ 6. 60.]
            [11. 22. 33.]""",
    group="Tile Primitives",
    export=False,
)


def tile_sort_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return None

    if len(arg_types) != 2:
        raise TypeError(
            f"tile_sort() takes exactly 2 positional arguments (keys and values) but {len(arg_types)} were given"
        )

    a = arg_types["keys"]
    b = arg_types["values"]

    if not is_tile(a):
        raise TypeError(f"First tile_sort() argument must be a tile, got {a!r}")

    if not is_tile(b):
        raise TypeError(f"Second tile_sort() argument must be a tile, got {b!r}")

    if not (
        a.dtype is warp.float32
        or a.dtype is warp.int32
        or a.dtype is warp.uint32
        or a.dtype is warp.int64
        or a.dtype is warp.uint64
    ):
        raise TypeError(
            f"First tile_sort() argument must be a tile of type float32, int32, uint32, int64, or uint64, got {a.dtype}"
        )

    # set the storage type to the inputs to shared
    a.storage = "shared"
    b.storage = "shared"

    if len(a.shape) != len(b.shape):
        raise ValueError(
            f"tile_sort() shapes must have the same number of dimensions, got {len(a.shape)} and {len(b.shape)}"
        )

    for i in range(len(a.shape)):
        if a.shape[i] != b.shape[i]:
            raise ValueError(f"tile_sort() shapes do not match on dimension {i}, got {a.shape} and {b.shape}")

    return None


add_builtin(
    "tile_sort",
    input_types={
        "keys": tile(dtype=Any, shape=tuple[int, ...]),
        "values": tile(dtype=Any, shape=tuple[int, ...]),
    },
    value_func=tile_sort_value_func,
    variadic=True,
    doc="""Sort two tiles in place, in ascending order of ``keys``.

    This is a cooperative operation: the threads of the block divide the work between
    them, so every thread must reach the call.

    Both tiles are permuted together, so ``values`` acts as a payload that follows its
    key. The sort is not stable: the relative order of equal keys is
    unspecified and differs between CPU and GPU. Multi-dimensional tiles are sorted as
    their flattened row-major sequence. Both tiles are placed in shared memory whatever
    storage they were created with, so they count against the block's shared-memory
    budget (see :ref:`tile_shared_memory_budget`).

    On CUDA devices, prefer a ``block_dim`` that is a multiple of 32 for better sorting
    performance. Other block dimensions are supported but may be slower.

    Args:
        keys: Tile of sort keys, permuted in place. Supported key types:
            :class:`warp.float32`, :class:`warp.int32`, :class:`warp.uint32`,
            :class:`warp.int64`, :class:`warp.uint64`.
        values: Payload tile, permuted in place. Must have the same shape as ``keys``;
            any element type is accepted.

    Example:

        .. testcode::

            @wp.kernel
            def sort_pairs(k: wp.array[float], v: wp.array[int]):
                keys = wp.tile_load(k, shape=4)
                values = wp.tile_load(v, shape=4)
                wp.tile_sort(keys, values)
                wp.tile_store(k, keys)
                wp.tile_store(v, values)

            keys = wp.array([5.0, 3.0, 8.0, 1.0], dtype=float)
            values = wp.array([0, 1, 2, 3], dtype=int)

            wp.launch_tiled(sort_pairs, dim=1, outputs=[keys, values], block_dim=32)

            print(keys.numpy())
            print(values.numpy())

        .. testoutput::

            [1. 3. 5. 8.]
            [3 1 0 2]""",
    group="Tile Primitives",
    export=False,
    is_differentiable=False,
)


def tile_min_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Scalar, shape=(1,))

    if len(arg_types) != 1:
        raise TypeError(f"tile_min() takes exactly 1 positional argument but {len(arg_types)} were given")

    a = arg_types["a"]

    if not is_tile(a):
        raise TypeError(f"tile_min() argument must be a tile, got {a!r}")

    # tile_min() is variadic, which bypasses the Scalar dtype constraint enforced by
    # overload matching, so reject struct tiles explicitly: there is no canonical
    # ordering for a struct and the native reduction would fail to compile.
    if type_is_struct(a.dtype):
        raise TypeError("tile_min() does not support Warp struct tile elements")

    return tile(dtype=a.dtype, shape=(1,))


add_builtin(
    "tile_min",
    input_types={"a": tile(dtype=Scalar, shape=tuple[int, ...])},
    value_func=tile_min_value_func,
    variadic=True,
    doc="""Compute the minimum of all elements of a tile.

    This is a cooperative operation: the threads of the block divide the work between
    them, so every thread must reach the call.

    The reduction covers every element of ``a`` regardless of its rank. Floating-point
    comparisons follow C ``fmin`` semantics: a NaN element is treated as missing.

    Args:
        a: The tile to reduce. Must have a scalar element type.

    Returns:
        A shape-``(1,)`` register tile holding the minimum. Read the value with ``[0]``.

    Example:

        .. testcode::

            @wp.kernel
            def find_min(x: wp.array2d[float], lo: wp.array[float]):
                t = wp.tile_load(x, shape=(2, 4))
                wp.tile_store(lo, wp.tile_min(t))

            x = wp.array([[3.0, 7.0, 4.0, 9.0], [5.0, 1.0, 2.0, 6.0]], dtype=float)
            lo = wp.zeros(1, dtype=float)

            wp.launch_tiled(find_min, dim=1, inputs=[x], outputs=[lo], block_dim=4)

            print(lo.numpy())

        .. testoutput::

            [1.]""",
    group="Tile Primitives",
    export=False,
    is_differentiable=False,
)


def tile_argmin_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Int, shape=(1,))

    if len(arg_types) != 1:
        raise TypeError(f"tile_argmin() takes exactly 1 positional argument but {len(arg_types)} were given")

    a = arg_types["a"]

    if not is_tile(a):
        raise TypeError(f"tile_argmin() argument must be a tile, got {a!r}")

    # tile_argmin() is variadic, which bypasses the Scalar dtype constraint enforced by
    # overload matching, so reject struct tiles explicitly: there is no canonical
    # ordering for a struct and the native reduction would fail to compile.
    if type_is_struct(a.dtype):
        raise TypeError("tile_argmin() does not support Warp struct tile elements")

    return tile(dtype=warp.int32, shape=(1,))


add_builtin(
    "tile_argmin",
    input_types={"a": tile(dtype=Scalar, shape=tuple[int, ...])},
    value_func=tile_argmin_value_func,
    variadic=True,
    doc="""Compute the index of the minimum element of a tile.

    This is a cooperative operation: the threads of the block divide the work between
    them, so every thread must reach the call.

    The index is the row-major linear index into the flattened tile, so in a shape-``(2, 4)``
    tile the element at row 1, column 1 has index 5. If several elements are equal minima,
    which of their indices is returned is unspecified: it depends on ``block_dim`` and on
    the device.

    Currently, if ``a`` contains NaN, the returned index may point to a NaN element and may
    not match :func:`~warp.tile_min`.

    Args:
        a: The tile to reduce. Must have a scalar element type.

    Returns:
        A shape-``(1,)`` register tile of :class:`warp.int32` holding the index. Read the
        value with ``[0]``.

    Example:

        .. testcode::

            @wp.kernel
            def locate_min(x: wp.array2d[float], i: wp.array[int]):
                t = wp.tile_load(x, shape=(2, 4))
                wp.tile_store(i, wp.tile_argmin(t))

            x = wp.array([[3.0, 7.0, 4.0, 9.0], [5.0, 0.0, 2.0, 6.0]], dtype=float)
            i = wp.zeros(1, dtype=int)

            wp.launch_tiled(locate_min, dim=1, inputs=[x], outputs=[i], block_dim=4)

            # the minimum 0.0 sits at row 1, column 1, i.e. linear index 5
            print(i.numpy())

        .. testoutput::

            [5]""",
    group="Tile Primitives",
    export=False,
    is_differentiable=False,
)


def tile_max_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Scalar, shape=(1,))

    if len(arg_types) != 1:
        raise TypeError(f"tile_max() takes exactly 1 positional argument but {len(arg_types)} were given")

    a = arg_types["a"]

    if not is_tile(a):
        raise TypeError(f"tile_max() argument must be a tile, got {a!r}")

    return tile(dtype=a.dtype, shape=(1,))


add_builtin(
    "tile_max",
    input_types={"a": tile(dtype=Scalar, shape=tuple[int, ...])},
    value_func=tile_max_value_func,
    variadic=False,
    doc="""Compute the maximum of all elements of a tile.

    This is a cooperative operation: the threads of the block divide the work between
    them, so every thread must reach the call.

    The reduction covers every element of ``a`` regardless of its rank. Floating-point
    comparisons follow C ``fmax`` semantics: a NaN element is treated as missing.

    Args:
        a: The tile to reduce. Must have a scalar element type.

    Returns:
        A shape-``(1,)`` register tile holding the maximum. Read the value with ``[0]``.

    See :func:`~warp.tile_min` for an analogous usage example.""",
    group="Tile Primitives",
    export=False,
    is_differentiable=False,
)


def tile_argmax_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Int, shape=(1,))

    if len(arg_types) != 1:
        raise TypeError(f"tile_argmax() takes exactly 1 positional argument but {len(arg_types)} were given")

    a = arg_types["a"]

    if not is_tile(a):
        raise TypeError(f"tile_argmax() argument must be a tile, got {a!r}")

    return tile(dtype=warp.int32, shape=(1,))


add_builtin(
    "tile_argmax",
    input_types={"a": tile(dtype=Scalar, shape=tuple[int, ...])},
    value_func=tile_argmax_value_func,
    variadic=False,
    doc="""Compute the index of the maximum element of a tile.

    This is a cooperative operation: the threads of the block divide the work between
    them, so every thread must reach the call.

    The index is the row-major linear index into the flattened tile, so in a shape-``(2, 4)``
    tile the element at row 1, column 1 has index 5. If several elements are equal maxima,
    which of their indices is returned is unspecified: it depends on ``block_dim`` and on
    the device.

    Currently, if ``a`` contains NaN, the returned index may point to a NaN element and may
    not match :func:`~warp.tile_max`.

    Args:
        a: The tile to reduce. Must have a scalar element type.

    Returns:
        A shape-``(1,)`` register tile of :class:`warp.int32` holding the index. Read the
        value with ``[0]``.

    See :func:`~warp.tile_argmin` for an analogous usage example.""",
    group="Tile Primitives",
    export=False,
    is_differentiable=False,
)


def tile_reduce_value_func(arg_types, arg_values):
    if arg_types is None:
        return tile(dtype=Any, shape=(1,))

    a = arg_types["a"]

    if not is_tile(a):
        raise TypeError(f"tile_reduce() 'a' argument must be a tile, got {a!r}")

    # Struct element types require the reduction operator to have an overload that both
    # accepts and returns the struct; otherwise codegen emits an unsupported native call
    # (e.g. wp::min on a struct) that fails to compile, or silently reinterprets a
    # mismatched return type as the struct. Resolve and validate the overload up front so
    # either problem surfaces as a clean Python error. Scalar dtypes keep their existing
    # behavior (their builtin operator overloads always resolve in codegen).
    if type_is_struct(a.dtype) and arg_values is not None and "op" in arg_values:
        op = arg_values["op"]
        overload = _get_tile_map_overload(
            op,
            [a.dtype, a.dtype],
            f"tile_reduce() operator {op} has no overload accepting Warp struct tile element type {type_repr(a.dtype)}",
        )

        if overload.value_func is None:
            overload.build(None)

        param_names = iter(overload.input_types)
        param_a, param_b = next(param_names), next(param_names)
        return_type = overload.value_func({param_a: a.dtype, param_b: a.dtype}, None)

        if not types_equal(return_type, a.dtype):
            raise TypeError(
                f"tile_reduce() operator {op} must return the tile element type {type_repr(a.dtype)}, "
                f"got {type_repr(return_type)}"
            )

    return tile(dtype=a.dtype, shape=(1,))


add_builtin(
    "tile_reduce",
    input_types={"op": Callable, "a": tile(dtype=Any, shape=tuple[int, ...])},
    value_func=tile_reduce_value_func,
    native_func="tile_reduce",
    doc="""Apply a custom reduction operator across all elements of a tile.

    This is a cooperative operation: the threads of the block divide the work between
    them, so every thread must reach the call.

    Elements of ``a`` are combined in an unspecified order, so ``op`` must be associative
    and commutative for the result to be well defined; a non-commutative operator such as
    :func:`~warp.sub` gives different answers for different values of ``block_dim`` and on
    different devices.

    Args:
        op: Callable taking two elements of the tile's dtype and returning one value of
            the same type. May be a Warp built-in such as :func:`~warp.add` or a
            user-defined function decorated with ``@wp.func``.
        a: The input tile. The operator, or one of its overloads, must accept the tile's
            element type.

    Returns:
        A shape-``(1,)`` register tile with the same dtype as ``a``. Read the value with
        ``[0]``.

    Example:

        .. testcode::

            @wp.kernel
            def multiply_elements(x: wp.array[int], out: wp.array[int]):
                t = wp.tile_load(x, shape=4)
                wp.tile_store(out, wp.tile_reduce(wp.mul, t))

            x = wp.array([3, 7, 4, 9], dtype=int)
            out = wp.zeros(1, dtype=int)

            wp.launch_tiled(multiply_elements, dim=1, inputs=[x], outputs=[out], block_dim=2)

            print(out.numpy())

        .. testoutput::

            [756]""",
    group="Tile Primitives",
    export=False,
    is_differentiable=False,
)


def tile_reduce_axis_value_func(arg_types, arg_values):
    if arg_types is None:
        return tile(dtype=Scalar, shape=tuple[int, ...])

    a = arg_types["a"]

    if not is_tile(a):
        raise TypeError(f"tile_reduce() 'a' argument must be a tile, got {a!r}")

    # force input tile to shared memory
    a.storage = "shared"

    axis = arg_values["axis"]
    shape = a.shape

    if axis < 0 or axis >= len(shape):
        raise ValueError(f"tile_reduce() axis {axis} is out of bounds for tile with {len(shape)} dimensions")

    # shape is identical less the axis reduction is along
    if len(shape) > 1:
        new_shape = shape[:axis] + shape[axis + 1 :]
    else:
        new_shape = (1,)

    return tile(dtype=a.dtype, shape=new_shape)


def tile_reduce_axis_dispatch_func(arg_types: Mapping[str, type], return_type: Any, arg_values: Mapping[str, Var]):
    op = arg_values["op"]
    tile_arg = arg_values["a"]
    axis_var = arg_values["axis"]
    if not hasattr(axis_var, "constant") or axis_var.constant is None:
        raise ValueError("tile_reduce() axis must be a compile-time constant")

    dtype = tile_arg.type.dtype
    op_name = op.native_func if op.module is None else None
    has_identity = op_name in ("add", "mul", "min", "max")

    if op_name == "mul":
        identity_value = 1
    elif op_name == "min":
        if dtype in float_types:
            identity_value = math.inf
        else:
            identity_value = {
                int8: 127,
                uint8: 255,
                int16: 32767,
                uint16: 65535,
                int32: 2147483647,
                uint32: 4294967295,
                int64: 9223372036854775807,
                uint64: 18446744073709551615,
            }[dtype]
    elif op_name == "max":
        if dtype in float_types:
            identity_value = -math.inf
        else:
            identity_value = {
                int8: -128,
                uint8: 0,
                int16: -32768,
                uint16: 0,
                int32: -2147483648,
                uint32: 0,
                int64: -9223372036854775808,
                uint64: 0,
            }[dtype]
    else:
        # Addition and unknown custom operations use zero as the transported
        # value. Native code rejects an empty slice for custom operators.
        identity_value = 0

    identity = Var(None, type=dtype, constant=dtype(identity_value))
    identity_is_valid = Var(None, type=bool, constant=has_identity)
    return ((op, tile_arg, axis_var, identity, identity_is_valid), ())


add_builtin(
    "tile_reduce",
    input_types={"op": Callable, "a": tile(dtype=Scalar, shape=tuple[int, ...]), "axis": int},
    value_func=tile_reduce_axis_value_func,
    dispatch_func=tile_reduce_axis_dispatch_func,
    native_func="tile_reduce_axis",
    doc="""Apply a custom reduction operator along one axis of a tile.

    This is a cooperative operation: the threads of the block divide the work between
    them, so every thread must reach the call.

    Reduces over ``axis``. Each slice is folded with ``op`` in an unspecified order, so
    ``op`` must be associative and commutative for the result to be well defined. The
    input tile is placed in shared memory automatically, so it counts against the block's
    shared-memory budget (see :ref:`tile_shared_memory_budget`) even when the input uses
    register storage.

    Args:
        op: Callable taking two elements of the tile's dtype and returning one value of
            the same type. May be a Warp built-in such as :func:`~warp.add` or a
            user-defined function decorated with ``@wp.func``.
        a: The input tile. Must have a scalar element type, unlike the whole-tile form,
            which also accepts vector and matrix elements. The operator, or one of its
            overloads, must accept the tile's element type.
        axis: The axis to reduce over. Must be a compile-time constant in
            ``[0, len(shape))``.

    Returns:
        A register tile with the same dtype as ``a``. For an input with two or more dimensions,
        the result has the shape of ``a`` with ``axis`` removed. For a one-dimensional input,
        it has shape ``(1,)``.

    On a partial CPU block, a slice with no active values returns the operation's identity for
    ``wp.add``, ``wp.mul``, ``wp.min``, and ``wp.max``. Other operators have no declared
    identity, so an empty slice triggers an assertion instead of returning an arbitrary value.
    See :ref:`CPU Tile Semantics <cpu_tile_semantics>` for definitions of partial
    CPU blocks and active lanes.

    Example:

        .. testcode::

            @wp.kernel
            def row_products(x: wp.array2d[float], p: wp.array[float]):
                t = wp.tile_load(x, shape=(2, 3))
                wp.tile_store(p, wp.tile_reduce(wp.mul, t, axis=1))

            x = wp.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]], dtype=float)
            p = wp.zeros(2, dtype=float)

            wp.launch_tiled(row_products, dim=1, inputs=[x], outputs=[p], block_dim=4)

            print(p.numpy())

        .. testoutput::

            [   6. 6000.]""",
    group="Tile Primitives",
    export=False,
    is_differentiable=False,
)


def tile_scan_inclusive_value_func(arg_types, arg_values):
    # Return type is the same as input type
    if arg_types is None:
        return tile(dtype=Scalar, shape=tuple[int, ...])

    if len(arg_types) != 1:
        raise TypeError(f"tile_scan_inclusive() takes exactly 1 positional argument but {len(arg_types)} were given")

    a = arg_types["a"]

    if not is_tile(a):
        raise TypeError(f"tile_scan_inclusive() argument must be a tile, got {a!r}")

    # Only allow float32, int32, or uint32 for scan (like tile_sort)
    if not (a.dtype is warp.float32 or a.dtype is warp.int32 or a.dtype is warp.uint32):
        raise TypeError(
            f"tile_scan_inclusive() argument must be a tile of type float32, int32, or uint32, got {a.dtype}"
        )

    return tile(dtype=a.dtype, shape=a.shape)


add_builtin(
    "tile_scan_inclusive",
    input_types={"a": tile(dtype=Scalar, shape=tuple[int, ...])},
    value_func=tile_scan_inclusive_value_func,
    native_func="tile_scan_inclusive",
    doc="""Return a new tile containing the inclusive prefix sums of a tile.

    This is a cooperative operation: the threads of the block divide the work between
    them, so every thread must reach the call.

    Element ``i`` of the result is the sum of input elements ``0`` through ``i``.
    A multi-dimensional tile is scanned over its flattened row-major sequence and the
    result keeps the input shape. On CUDA, this operation reserves a tile's worth of shared
    memory (see :ref:`tile_shared_memory_budget`).

    Args:
        a: The input tile. Must be a tile of :class:`warp.float32`, :class:`warp.int32`,
            or :class:`warp.uint32`.

    Returns:
        A register tile with the same shape and dtype as ``a``.

    Example:

        .. testcode::

            @wp.kernel
            def running_totals(x: wp.array[float], out: wp.array[float]):
                t = wp.tile_load(x, shape=4)
                wp.tile_store(out, wp.tile_scan_inclusive(t))

            x = wp.array([3.0, 1.0, 4.0, 2.0], dtype=float)
            out = wp.zeros(4, dtype=float)

            wp.launch_tiled(running_totals, dim=1, inputs=[x], outputs=[out], block_dim=2)

            print(out.numpy())

        .. testoutput::

            [ 3.  4.  8. 10.]""",
    group="Tile Primitives",
    export=False,
    is_differentiable=False,
)


def tile_scan_exclusive_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Scalar, shape=tuple[int, ...])

    if len(arg_types) != 1:
        raise TypeError(f"tile_scan_exclusive() takes exactly 1 positional argument but {len(arg_types)} were given")

    a = arg_types["a"]

    if not is_tile(a):
        raise TypeError(f"tile_scan_exclusive() argument must be a tile, got {a!r}")

    # Only allow float32, int32, or uint32 for scan (like tile_sort)
    if not (a.dtype is warp.float32 or a.dtype is warp.int32 or a.dtype is warp.uint32):
        raise TypeError(
            f"tile_scan_exclusive() argument must be a tile of type float32, int32, or uint32, got {a.dtype}"
        )

    return tile(dtype=a.dtype, shape=a.shape)


add_builtin(
    "tile_scan_exclusive",
    input_types={"a": tile(dtype=Scalar, shape=tuple[int, ...])},
    value_func=tile_scan_exclusive_value_func,
    native_func="tile_scan_exclusive",
    doc="""Return a new tile containing the exclusive prefix sums of a tile.

    This is a cooperative operation: the threads of the block divide the work between
    them, so every thread must reach the call.

    Element ``i`` of the result is the sum of input elements ``0`` through ``i - 1``, so
    element ``0`` is zero. A multi-dimensional tile is scanned over its flattened
    row-major sequence and the result keeps the input shape. On CUDA, this operation reserves
    a tile's worth of shared memory (see :ref:`tile_shared_memory_budget`).

    Args:
        a: The input tile. Must be a tile of :class:`warp.float32`, :class:`warp.int32`,
            or :class:`warp.uint32`.

    Returns:
        A register tile with the same shape and dtype as ``a``.

    See :func:`~warp.tile_scan_inclusive` for a usage example.""",
    group="Tile Primitives",
    export=False,
    is_differentiable=False,
)


def tile_scan_max_inclusive_value_func(arg_types, arg_values):
    # Return type is the same as input type
    if arg_types is None:
        return tile(dtype=Scalar, shape=tuple[int, ...])

    if len(arg_types) != 1:
        raise TypeError(
            f"tile_scan_max_inclusive() takes exactly 1 positional argument but {len(arg_types)} were given"
        )

    a = arg_types["a"]

    if not is_tile(a):
        raise TypeError(f"tile_scan_max_inclusive() argument must be a tile, got {a!r}")

    # Only allow float32, int32, or uint32 for scan
    if not (a.dtype is warp.float32 or a.dtype is warp.int32 or a.dtype is warp.uint32):
        raise TypeError(
            f"tile_scan_max_inclusive() argument must be a tile of type float32, int32, or uint32, got {a.dtype}"
        )

    return tile(dtype=a.dtype, shape=a.shape)


add_builtin(
    "tile_scan_max_inclusive",
    input_types={"a": tile(dtype=Scalar, shape=tuple[int, ...])},
    value_func=tile_scan_max_inclusive_value_func,
    native_func="tile_scan_max_inclusive",
    doc="""Return a new tile containing the inclusive prefix maxima of a tile.

    This is a cooperative operation: the threads of the block divide the work between
    them, so every thread must reach the call.

    Element ``i`` of the result is the maximum of input elements ``0`` through ``i``.
    Comparisons follow C ``fmax`` semantics.
    A multi-dimensional tile is scanned over its flattened row-major sequence and the
    result keeps the input shape. On CUDA, this operation reserves a tile's worth of shared
    memory (see :ref:`tile_shared_memory_budget`).

    Args:
        a: The input tile, with dtype :class:`warp.float32`, :class:`warp.int32`, or
            :class:`warp.uint32`.

    Returns:
        A register tile with the same shape and dtype as ``a``.

    See :func:`~warp.tile_scan_inclusive` for a usage example.""",
    group="Tile Primitives",
    export=False,
    is_differentiable=False,
)


def tile_scan_min_inclusive_value_func(arg_types, arg_values):
    # Return type is the same as input type
    if arg_types is None:
        return tile(dtype=Scalar, shape=tuple[int, ...])

    if len(arg_types) != 1:
        raise TypeError(
            f"tile_scan_min_inclusive() takes exactly 1 positional argument but {len(arg_types)} were given"
        )

    a = arg_types["a"]

    if not is_tile(a):
        raise TypeError(f"tile_scan_min_inclusive() argument must be a tile, got {a!r}")

    # Only allow float32, int32, or uint32 for scan
    if not (a.dtype is warp.float32 or a.dtype is warp.int32 or a.dtype is warp.uint32):
        raise TypeError(
            f"tile_scan_min_inclusive() argument must be a tile of type float32, int32, or uint32, got {a.dtype}"
        )

    return tile(dtype=a.dtype, shape=a.shape)


add_builtin(
    "tile_scan_min_inclusive",
    input_types={"a": tile(dtype=Scalar, shape=tuple[int, ...])},
    value_func=tile_scan_min_inclusive_value_func,
    native_func="tile_scan_min_inclusive",
    doc="""Return a new tile containing the inclusive prefix minima of a tile.

    This is a cooperative operation: the threads of the block divide the work between
    them, so every thread must reach the call.

    Element ``i`` of the result is the minimum of input elements ``0`` through ``i``.
    Comparisons follow C ``fmin`` semantics.
    A multi-dimensional tile is scanned over its flattened row-major sequence and the
    result keeps the input shape. On CUDA, this operation reserves a tile's worth of shared
    memory (see :ref:`tile_shared_memory_budget`).

    Args:
        a: The input tile, with dtype :class:`warp.float32`, :class:`warp.int32`, or
            :class:`warp.uint32`.

    Returns:
        A register tile with the same shape and dtype as ``a``.

    See :func:`~warp.tile_scan_inclusive` for a usage example.""",
    group="Tile Primitives",
    export=False,
    is_differentiable=False,
)


# maps


def _is_tile_map_element_type_supported(t):
    return type_is_scalar(t) or type_is_vector(t) or type_is_matrix(t) or type_is_struct(t)


def _get_tile_map_overload(op, dtypes, message):
    try:
        overload = op.get_overload(dtypes, {})
    except KeyError as exc:
        raise RuntimeError(message) from exc

    if overload is None:
        raise RuntimeError(message)

    return overload


# does type propagation for load()
def tile_unary_map_value_func(arg_types, arg_values):
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    a = arg_types["a"]

    if not is_tile(a):
        raise TypeError(f"tile_map() 'a' argument must be a tile, got {a!r}")

    if "op" in arg_values:
        op = arg_values["op"]
        overload = _get_tile_map_overload(
            op, [a.dtype], f"No overload of {op} found for tile element type {type_repr(a.dtype)}"
        )

        # build the right overload on demand
        if overload.value_func is None:
            overload.build(None)

        param_name = next(iter(overload.input_types))
        value_type = overload.value_func({param_name: a.dtype}, None)

        if not _is_tile_map_element_type_supported(value_type):
            raise TypeError(f"Operator {op} returns unsupported type {type_repr(value_type)} for a tile element")

        return tile(dtype=value_type, shape=a.shape)

    else:
        return tile(dtype=a.dtype, shape=a.shape)


def tile_unary_map_dispatch_func(arg_types: Mapping[str, type], return_type: Any, arg_values: Mapping[str, Var]):
    op = arg_values["op"]
    tile_a = arg_values["a"]

    overload = op.get_overload([tile_a.type.dtype], {})

    return ((overload, tile_a), ())


add_builtin(
    "tile_map",
    input_types={"op": Callable, "a": tile(dtype=Any, shape=tuple[int, ...])},
    value_func=tile_unary_map_value_func,
    dispatch_func=tile_unary_map_dispatch_func,
    # variadic=True,
    native_func="tile_unary_map",
    doc="""Return a new tile by applying a function to each element of a tile.

    This is a cooperative operation: the threads of the block divide the work between
    them, so every thread must reach the call.

    ``op`` may be a Warp built-in or a user function declared with
    :func:`@wp.func <warp.func>`, and it does not have to preserve the element type: the
    result's data type is ``op``'s return type, which must be a scalar, vector, matrix, or
    Warp struct.

    Args:
        op: A callable function that accepts one argument and returns one value. May be a user
            function or Warp built-in.
        a: The input tile. The operator, or one of its overloads, must accept the tile's element type.

    Returns:
        A register tile with the same dimensions as the input tile. Its datatype is specified by the return type of ``op``.

    Example:

        .. testcode::

            @wp.kernel
            def apply_sin(out: wp.array[float]):
                t = wp.tile_arange(1.0, 5.0, 1.0, dtype=float)
                s = wp.tile_map(wp.sin, t)

                wp.tile_store(out, s)

            out = wp.zeros(4, dtype=float)

            wp.launch_tiled(apply_sin, dim=1, outputs=[out], block_dim=2)

            print(np.round(out.numpy(), 4))

        .. testoutput::

            [ 0.8415  0.9093  0.1411 -0.7568]""",
    group="Tile Primitives",
    export=False,
)


def tile_binary_map_value_func(arg_types, arg_values):
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    a = arg_types["a"]
    b = arg_types["b"]

    # 'a' must be a tile
    if not is_tile(a):
        raise TypeError(f"tile_map() 'a' argument must be a tile, got {a!r}")

    # 'b' can be a tile or a non-tile constant (scalar/vec/mat)
    b_is_tile = is_tile(b)

    if b_is_tile:
        # If both are tiles, shapes must match
        if len(a.shape) != len(b.shape):
            raise ValueError(
                f"tile_map() shapes must have the same number of dimensions, got {len(a.shape)} and {len(b.shape)}"
            )

        for i in range(len(a.shape)):
            if a.shape[i] != b.shape[i]:
                raise ValueError(f"tile_map() shapes do not match on dimension {i}, got {a.shape} and {b.shape}")

        b_dtype = b.dtype
    else:
        # b is a non-tile constant, validate it's a supported type
        if not _is_tile_map_element_type_supported(b):
            raise TypeError(
                f"tile_map() 'b' argument must be a tile, scalar, vector, matrix, or Warp struct, got {b!r}"
            )
        b_dtype = b

    if "op" in arg_values:
        op = arg_values["op"]
        overload = _get_tile_map_overload(
            op,
            [a.dtype, b_dtype],
            f"No overload of {op} found for tile element types {type_repr(a.dtype)}, {type_repr(b_dtype)}",
        )

        # build the right overload on demand
        if overload.value_func is None:
            overload.build(None)

        param_names = iter(overload.input_types)
        param_a_name, param_b_name = next(param_names), next(param_names)
        value_type = overload.value_func({param_a_name: a.dtype, param_b_name: b_dtype}, None)

        if not _is_tile_map_element_type_supported(value_type):
            raise TypeError(f"Operator {op} returns unsupported type {type_repr(value_type)} for a tile element")

        return tile(dtype=value_type, shape=a.shape)

    else:
        # ensure types equal
        if not types_equal(a.dtype, b_dtype):
            raise TypeError(
                f"tile_map() arguments must have the same dtype for this operation, got {a.dtype} and {b_dtype}"
            )

        return tile(dtype=a.dtype, shape=a.shape)


def tile_binary_map_dispatch_func(arg_types: Mapping[str, type], return_type: Any, arg_values: Mapping[str, Var]):
    op = arg_values["op"]
    tile_a = arg_values["a"]
    arg_b = arg_values["b"]

    # Get dtype for b (either from tile or directly if it's a non-tile constant)
    b_type = arg_types["b"]
    b_dtype = b_type.dtype if is_tile(b_type) else b_type

    overload = op.get_overload([tile_a.type.dtype, b_dtype], {})

    return ((overload, tile_a, arg_b), ())


add_builtin(
    "tile_map",
    input_types={
        "op": Callable,
        "a": tile(dtype=Any, shape=tuple[int, ...]),
        "b": Any,
    },
    value_func=tile_binary_map_value_func,
    dispatch_func=tile_binary_map_dispatch_func,
    # variadic=True,
    native_func="tile_binary_map",
    doc="""Return a new tile by applying a two-argument function to each element of a tile.

    This is a cooperative operation: the threads of the block divide the work between
    them, so every thread must reach the call.

    The second argument can be a tile with the same dimensions as ``a``, whose elements
    are paired with those of ``a``, or a non-tile value (scalar, vector, matrix, or Warp
    struct, constant or runtime), which is broadcast across all elements.

    ``op`` may be a Warp built-in or a user function declared with
    :func:`@wp.func <warp.func>`. Its two arguments do not have to have the same type,
    as long as an overload accepting the element types of ``a`` and ``b`` exists. The result's
    data type is ``op``'s return type, which must be a scalar, vector, matrix, or Warp struct.

    When ``b`` is a non-tile runtime value, its adjoint is the sum of its per-element
    contributions across the mapped tile.

    Args:
        op: A callable function that accepts two arguments and returns one value. May be a user
            function or Warp built-in.
        a: The first input tile, the operator (or one of its overloads) must be able to accept the tile's dtype.
        b: Either a tile with matching dimensions, or a scalar/vector/matrix/Warp struct value.

    Returns:
        A register tile with the same dimensions as tile ``a``. Its datatype is specified by the return type of ``op``.

    Example:

        .. testcode::

            @wp.kernel
            def elementwise_max(out: wp.array[float]):
                a = wp.tile_arange(0.0, 5.0, 1.0, dtype=float)
                b = wp.tile_arange(4.0, -1.0, -1.0, dtype=float)

                s = wp.tile_map(wp.max, a, b)

                wp.tile_store(out, s)

            out = wp.zeros(5, dtype=float)

            wp.launch_tiled(elementwise_max, dim=1, outputs=[out], block_dim=3)

            print(out.numpy())

        .. testoutput::

            [4. 3. 2. 3. 4.]""",
    group="Tile Primitives",
    export=False,
)


def tile_n_map_value_func(arg_types, arg_values):
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    # 'a' is the first tile (required)
    a = arg_types["a"]
    if not is_tile(a):
        raise TypeError(f"tile_map() 'a' argument must be a tile, got {a!r}")

    # Get the variadic arguments from *args
    args = arg_types.get("args", ())

    # Build list of all argument types (a + args)
    all_args = [a, *list(args)]

    # Check that we have at least 3 total arguments for this variadic overload
    if len(all_args) < 3:
        raise ValueError(f"tile_map() with variadic args requires at least 3 arguments, got {len(all_args)}")

    # Validate each arg: if it's a tile, check shape matches; if not, must be scalar/vec/mat
    dtypes = [a.dtype]
    for i, arg in enumerate(args):
        if is_tile(arg):
            # Check shape matches first tile
            if len(arg.shape) != len(a.shape):
                raise ValueError(
                    f"tile_map() shapes must have the same number of dimensions, got {len(a.shape)} and {len(arg.shape)} for arguments 0 and {i + 1}"
                )
            for dim_idx in range(len(a.shape)):
                if arg.shape[dim_idx] != a.shape[dim_idx]:
                    raise ValueError(
                        f"tile_map() shapes do not match on dimension {dim_idx}, got {a.shape} and {arg.shape} for arguments 0 and {i + 1}"
                    )
            dtypes.append(arg.dtype)
        else:
            # Non-tile constant: validate it's a supported type
            if not _is_tile_map_element_type_supported(arg):
                raise TypeError(
                    f"tile_map() argument {i + 1} must be a tile, scalar, vector, matrix, or Warp struct, got {arg!r}"
                )
            dtypes.append(arg)

    if "op" not in arg_values:
        raise ValueError("tile_map() with variadic args requires an 'op' argument")

    op = arg_values["op"]

    dtype_strs = ", ".join(type_repr(dt) for dt in dtypes)
    overload = _get_tile_map_overload(op, dtypes, f"No overload of {op} found for tile element types {dtype_strs}")

    # build the right overload on demand
    if overload.value_func is None:
        overload.build(None)

    arg_type_map = dict(zip(overload.input_types, dtypes, strict=True))
    value_type = overload.value_func(arg_type_map, None)

    if not _is_tile_map_element_type_supported(value_type):
        raise TypeError(f"Operator {op} returns unsupported type {type_repr(value_type)} for a tile element")

    return tile(dtype=value_type, shape=a.shape)


def tile_n_map_dispatch_func(arg_types: Mapping[str, type], return_type: Any, arg_values: Mapping[str, Var]):
    op = arg_values["op"]
    tile_a = arg_values["a"]
    args = arg_values.get("args", ())

    # Get dtypes from the Vars themselves
    dtypes = [tile_a.type.dtype]
    for arg in args:
        arg_type = arg.type
        if is_tile(arg_type):
            dtypes.append(arg_type.dtype)
        else:
            dtypes.append(arg_type)

    overload = op.get_overload(dtypes, {})

    return ((overload, tile_a, *args), ())


add_builtin(
    "tile_map",
    input_types={"op": Callable, "a": tile(dtype=Any, shape=tuple[int, ...]), "*args": Any},
    value_func=tile_n_map_value_func,
    dispatch_func=tile_n_map_dispatch_func,
    variadic=True,
    native_func="tile_map",
    doc="""Return a new tile by applying a function of three to eight arguments element-wise.

    This is a cooperative operation: the threads of the block divide the work between
    them, so every thread must reach the call.

    The first argument ``a`` must be a tile and determines the output shape. Each
    additional argument can be a tile with the same dimensions as ``a`` or a non-tile
    value (scalar, vector, matrix, or Warp struct), which is broadcast across all elements.

    Unlike the ``wp.tile_map(op, a)`` and ``wp.tile_map(op, a, b)`` overloads, ``op`` must be
    a user function declared with :func:`@wp.func <warp.func>`; a built-in cannot be used here.
    The result's data type is ``op``'s return type, which must be a scalar, vector, matrix, or
    Warp struct.

    The adjoint of each non-tile runtime argument is the sum of its per-element
    contributions across the mapped tile.

    Args:
        op: A callable function that accepts N arguments and returns one value, must be a user function.
        a: The first input tile, determines the output shape.
        args: Additional arguments: tiles with matching dimensions, or scalar/vector/matrix/Warp struct values.

    Returns:
        A register tile with the same dimensions as tile ``a``. Its datatype is specified by the return type of ``op``.

    Example:

        .. testcode::

            @wp.func
            def weighted_sum(a: float, b: float, c: float) -> float:
                return 0.5 * a + 0.3 * b + 0.2 * c

            @wp.kernel
            def blend(out: wp.array[float]):
                a = wp.tile_arange(0.0, 5.0, 1.0, dtype=float)
                b = wp.tile_ones(shape=5, dtype=float)
                c = wp.tile_arange(1.0, 6.0, 1.0, dtype=float)

                s = wp.tile_map(weighted_sum, a, b, c)

                wp.tile_store(out, s)

            out = wp.zeros(5, dtype=float)

            wp.launch_tiled(blend, dim=1, outputs=[out], block_dim=3)

            print(np.round(out.numpy(), 4))

        .. testoutput::

            [0.5 1.2 1.9 2.6 3.3]""",
    group="Tile Primitives",
    export=False,
)


# ---------------------------------
# Linear Algebra

add_builtin(
    "dense_gemm",
    input_types={
        "m": int,
        "n": int,
        "p": int,
        "t1": int,
        "t2": int,
        "A": array(dtype=float),
        "B": array(dtype=float),
        "C": array(dtype=float),
    },
    value_type=None,
    doc="",
    group="Utility",
    hidden=True,
)

add_builtin(
    "dense_gemm_batched",
    input_types={
        "m": array(dtype=int),
        "n": array(dtype=int),
        "p": array(dtype=int),
        "t1": int,
        "t2": int,
        "A_start": array(dtype=int),
        "B_start": array(dtype=int),
        "C_start": array(dtype=int),
        "A": array(dtype=float),
        "B": array(dtype=float),
        "C": array(dtype=float),
    },
    value_type=None,
    doc="",
    group="Utility",
    hidden=True,
    is_differentiable=False,
)


add_builtin(
    "dense_chol",
    input_types={"n": int, "A": array(dtype=float), "regularization": float, "L": array(dtype=float)},
    value_type=None,
    doc="WIP",
    group="Utility",
    hidden=True,
    is_differentiable=False,
)

add_builtin(
    "dense_chol_batched",
    input_types={
        "A_start": array(dtype=int),
        "A_dim": array(dtype=int),
        "A": array(dtype=float),
        "regularization": float,
        "L": array(dtype=float),
    },
    value_type=None,
    doc="WIP",
    group="Utility",
    hidden=True,
    is_differentiable=False,
)

add_builtin(
    "dense_subs",
    input_types={"n": int, "L": array(dtype=float), "b": array(dtype=float), "x": array(dtype=float)},
    value_type=None,
    doc="WIP",
    group="Utility",
    hidden=True,
    is_differentiable=False,
)

add_builtin(
    "dense_solve",
    input_types={
        "n": int,
        "A": array(dtype=float),
        "L": array(dtype=float),
        "b": array(dtype=float),
        "x": array(dtype=float),
    },
    value_type=None,
    doc="WIP",
    group="Utility",
    hidden=True,
)

add_builtin(
    "dense_solve_batched",
    input_types={
        "b_start": array(dtype=int),
        "A_start": array(dtype=int),
        "A_dim": array(dtype=int),
        "A": array(dtype=float),
        "L": array(dtype=float),
        "b": array(dtype=float),
        "x": array(dtype=float),
    },
    value_type=None,
    doc="WIP",
    group="Utility",
    hidden=True,
    is_differentiable=False,
)


# ---------------------------------
# Geometry

add_builtin(
    "bvh_query_aabb",
    input_types={"id": uint64, "low": vec3, "high": vec3, "root": int},
    defaults={"root": -1},
    value_type=_BvhQueryAabb,
    group="Geometry",
    doc="""Construct an axis-aligned bounding box (AABB) query against a BVH.

    Returns a query that iterates over every item in the BVH whose stored bounding box overlaps
    the query box ``[low, high]``. Advance the query and read each result with :func:`bvh_query_next`.
    ``low`` and ``high`` are given in BVH space, i.e. the same coordinate space
    as the ``lowers``/``uppers`` arrays passed to :class:`warp.Bvh`.

    To restrict traversal to a subtree, set ``root`` to that node's index (for a grouped BVH the
    group root is obtained from :func:`bvh_get_group_root`). If ``root`` is -1,
    traversal starts at the BVH's global root.

    Args:
        id: The BVH identifier
        low: The lower bound of the query box, in BVH space
        high: The upper bound of the query box, in BVH space
        root: The node to begin the query from, or -1 for the BVH's global root

    Returns:
        A :class:`warp.BvhQuery`. It is opaque; pass it to :func:`bvh_query_next`,
        which writes the index of each overlapping item (an index into the arrays passed to :class:`warp.Bvh`)
        to its ``index`` argument.

    Example:

        .. testcode::

            @wp.kernel
            def query_region(bvh_id: wp.handle, lowers: wp.array[wp.vec3], uppers: wp.array[wp.vec3],
                             lo: wp.vec3, hi: wp.vec3, centers: wp.array[wp.vec3]):
                query = wp.bvh_query_aabb(bvh_id, lo, hi)
                item = int(0)
                while wp.bvh_query_next(query, item):
                    centers[item] = 0.5 * (lowers[item] + uppers[item])

            lowers = wp.array([[0, 0, 0], [2, 0, 0], [4, 0, 0]], dtype=wp.vec3)
            uppers = wp.array([[1, 1, 1], [3, 1, 1], [5, 1, 1]], dtype=wp.vec3)
            bvh = wp.Bvh(lowers=lowers, uppers=uppers)

            centers = wp.zeros(3, dtype=wp.vec3)  # center of each object whose box overlaps the region
            wp.launch(query_region, dim=1, inputs=[bvh.id, lowers, uppers, wp.vec3(0.5, 0.5, 0.5), wp.vec3(2.5, 0.5, 0.5)], outputs=[centers])
            print(centers.numpy().tolist())

        .. testoutput::

            [[0.5, 0.5, 0.5], [2.5, 0.5, 0.5], [0.0, 0.0, 0.0]]""",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "bvh_query_ray",
    input_types={"id": uint64, "start": vec3, "dir": vec3, "root": int},
    defaults={"root": -1},
    value_type=_BvhQueryRay,
    group="Geometry",
    doc="""Construct a ray query against a BVH.

    Returns a query that iterates over every item in the BVH whose stored bounding box is
    intersected by the ray. Advance the query and read each result with :func:`bvh_query_next`.
    ``start`` and ``dir`` are given in BVH space, i.e. the same coordinate space as
    the ``lowers``/``uppers`` arrays passed to :class:`warp.Bvh`. ``dir`` need not be normalized,
    but the ``max_dist`` cutoff of :func:`bvh_query_next` is measured in multiples of its length,
    so normalize it for ``max_dist`` to be a distance in BVH-space units. For capsule sweeps
    use :func:`bvh_query_capsule` instead.

    To restrict traversal to a subtree, set ``root`` to that node's index (for a grouped BVH the
    group root is obtained from :func:`bvh_get_group_root`). If ``root`` is -1,
    traversal starts at the BVH's global root.

    Args:
        id: The BVH identifier
        start: The ray origin, in BVH space
        dir: The ray direction, in BVH space (see above on normalization)
        root: The node to begin the query from, or -1 for the BVH's global root

    Returns:
        A :class:`warp.BvhQuery`. It is opaque; pass it to :func:`bvh_query_next`, which writes
        the index of each intersected item (an index into the arrays passed to :class:`warp.Bvh`)
        to its ``index`` argument.

    Example:

        .. testcode::

            @wp.kernel
            def cast_ray(bvh_id: wp.handle, lowers: wp.array[wp.vec3], uppers: wp.array[wp.vec3],
                         origin: wp.vec3, dir: wp.vec3, centers: wp.array[wp.vec3]):
                query = wp.bvh_query_ray(bvh_id, origin, dir)
                item = int(0)
                while wp.bvh_query_next(query, item):
                    centers[item] = 0.5 * (lowers[item] + uppers[item])

            lowers = wp.array([[0, 0, 0], [2, 0, 0], [4, 0, 0]], dtype=wp.vec3)
            uppers = wp.array([[1, 1, 1], [3, 1, 1], [5, 1, 1]], dtype=wp.vec3)
            bvh = wp.Bvh(lowers=lowers, uppers=uppers)

            centers = wp.zeros(3, dtype=wp.vec3)
            wp.launch(cast_ray, dim=1, inputs=[bvh.id, lowers, uppers, wp.vec3(-1.0, 0.5, 0.5), wp.vec3(1.0, 0.0, 0.0)], outputs=[centers])
            print(centers.numpy().tolist())

        .. testoutput::

            [[0.5, 0.5, 0.5], [2.5, 0.5, 0.5], [4.5, 0.5, 0.5]]""",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "bvh_query_capsule",
    input_types={"id": uint64, "start": vec3, "dir": vec3, "radius": float, "root": int},
    defaults={"root": -1},
    value_type=_BvhQueryCapsule,
    group="Geometry",
    doc="""Construct a conservative capsule sweep query against a BVH.

    Iterates over every BVH item whose stored bounding box overlaps the swept capsule. Each node's
    bounds are inflated by ``radius`` before the ray-slab test (an axis-aligned box inflation, not
    a true sphere cap), so the query never misses a primitive within ``radius`` of the segment but
    may return extra candidates near box corners.

    To sweep a closed capsule from ``p0`` to ``p1``, pass ``dir = p1 - p0`` (unnormalized) and
    ``max_dist = 1.0`` in :func:`bvh_query_next`; contact at both endpoints is included.
    A zero-length segment (``p0 == p1``) is not supported — use :func:`bvh_query_sphere` instead.
    A negative ``radius`` is clamped to zero. Advance results with :func:`bvh_query_next`.

    Args:
        id: The BVH identifier
        start: The segment start point (``p0``), in BVH space
        dir: The segment direction (``p1 - p0``), in BVH space
        radius: The capsule radius; negative values are clamped to zero
        root: The node to begin the query from, or -1 (default) for the BVH's global root

    Returns:
        A :class:`warp.BvhQuery`. It is opaque; pass it to :func:`bvh_query_next`.

    Example:

        .. testcode::

            @wp.kernel
            def capsule_sweep(bvh_id: wp.handle, p0: wp.vec3, p1: wp.vec3, radius: float,
                               count: wp.array[wp.int32]):
                query = wp.bvh_query_capsule(bvh_id, p0, p1 - p0, radius)
                item = int(0)
                while wp.bvh_query_next(query, item, 1.0):
                    wp.atomic_add(count, 0, 1)

            lowers = wp.array([[0.75, -1, -1]], dtype=wp.vec3)
            uppers = wp.array([[2.0,   1,  1]], dtype=wp.vec3)
            bvh = wp.Bvh(lowers=lowers, uppers=uppers)
            count = wp.zeros(1, dtype=wp.int32)
            wp.launch(capsule_sweep, dim=1,
                      inputs=[bvh.id, wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.5, 0.0, 0.0), 0.3, count])
            print(count.numpy()[0])

        .. testoutput::

            1""",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "bvh_query_sphere",
    input_types={"id": uint64, "center": vec3, "radius": float, "root": int},
    defaults={"root": -1},
    value_type=_BvhQuerySphere,
    group="Geometry",
    doc="""Construct a sphere query against a BVH object.

    Iterates over all items whose bounding box overlaps the sphere (exact sphere-AABB squared-distance
    test). Tangential contact (the nearest point on the AABB surface exactly on the sphere) is included.
    A negative ``radius`` is clamped to zero. This is a tighter broad-phase than padding a query AABB
    by the radius, since the sphere is inscribed in the padded box. Advance with :func:`bvh_query_next`.

    Args:
        id: The BVH identifier
        center: The center of the sphere in BVH space
        radius: The radius of the sphere; negative values are clamped to zero
        root: The node to begin the query from, or -1 (default) for the BVH's global root

    Returns:
        A :class:`warp.BvhQuery`. It is opaque; pass it to :func:`bvh_query_next`.

    Example:

        .. testcode::

            @wp.kernel
            def find_items_in_sphere(bvh_id: wp.handle, center: wp.vec3, radius: float,
                                     hits: wp.array[wp.int32]):
                query = wp.bvh_query_sphere(bvh_id, center, radius)
                item = int(0)
                while wp.bvh_query_next(query, item):
                    hits[item] = wp.int32(1)

            lowers = wp.array([[0, 0, 0], [2, 0, 0]], dtype=wp.vec3)
            uppers = wp.array([[1, 1, 1], [3, 1, 1]], dtype=wp.vec3)
            bvh = wp.Bvh(lowers=lowers, uppers=uppers)
            hits = wp.zeros(2, dtype=wp.int32)
            wp.launch(find_items_in_sphere, dim=1,
                      inputs=[bvh.id, wp.vec3(0.5, 0.5, 0.5), 0.6, hits])
            print(hits.numpy().tolist())

        .. testoutput::

            [1, 0]""",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "bvh_query_next",
    input_types={"query": _BvhQueryAabb, "index": int, "max_dist": float},
    defaults={"max_dist": math.inf},
    value_type=builtins.bool,
    group="Geometry",
    doc="""Advance a BVH query to the next overlapping item and report whether one was found.

    Call :func:`bvh_query_next` in a ``while`` loop together with :func:`bvh_query_aabb`,
    :func:`bvh_query_ray`, :func:`bvh_query_capsule`, or :func:`bvh_query_sphere`.

    For plain ray queries (:func:`bvh_query_ray`), ``max_dist`` bounds how far along the ray to
    look for intersections, measured in multiples of ``dir``'s length (so it is a distance only if
    ``dir`` was normalized). For capsule queries (:func:`bvh_query_capsule`), pass
    ``dir = p1 - p0`` (unnormalized) together with ``max_dist = 1.0`` to sweep from ``p0`` to
    ``p1``. ``max_dist`` has no effect on AABB or sphere queries.

    Note that increasing ``max_dist`` may miss intersections: a subtree already rejected for being
    beyond ``max_dist`` is never revisited, even if a later, larger ``max_dist`` would reach it. It
    is therefore only safe to monotonically *reduce* ``max_dist`` during a query.

    Args:
        query: The query to advance, from :func:`bvh_query_aabb`, :func:`bvh_query_ray`, :func:`bvh_query_capsule`, or :func:`bvh_query_sphere`
        index: Output; receives the index of the current overlapping item in the
            ``lowers``/``uppers`` arrays passed to :class:`warp.Bvh`.
        max_dist: For ray queries, the maximum distance along the ray to check for intersections
            (in multiples of ``dir``'s length). ``max_dist`` has no effect on AABB or sphere queries.

    Returns:
        ``True`` if another overlapping item was found (its index written to ``index``), ``False``
        if the query is exhausted. When the function returns ``False``, ``index`` is unchanged.

    Example:

        .. testcode::

            @wp.kernel
            def query_region(bvh_id: wp.handle, lowers: wp.array[wp.vec3], uppers: wp.array[wp.vec3],
                             lo: wp.vec3, hi: wp.vec3, centers: wp.array[wp.vec3]):
                query = wp.bvh_query_aabb(bvh_id, lo, hi)
                item = int(0)
                while wp.bvh_query_next(query, item):
                    centers[item] = 0.5 * (lowers[item] + uppers[item])

            lowers = wp.array([[0, 0, 0], [2, 0, 0], [4, 0, 0]], dtype=wp.vec3)
            uppers = wp.array([[1, 1, 1], [3, 1, 1], [5, 1, 1]], dtype=wp.vec3)
            bvh = wp.Bvh(lowers=lowers, uppers=uppers)

            centers = wp.zeros(3, dtype=wp.vec3)  # center of each object whose box overlaps the region
            wp.launch(query_region, dim=1, inputs=[bvh.id, lowers, uppers, wp.vec3(0.5, 0.5, 0.5), wp.vec3(2.5, 0.5, 0.5)], outputs=[centers])
            print(centers.numpy().tolist())

        .. testoutput::

            [[0.5, 0.5, 0.5], [2.5, 0.5, 0.5], [0.0, 0.0, 0.0]]""",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "bvh_query_next",
    input_types={"query": _BvhQueryRay, "index": int, "max_dist": float},
    defaults={"max_dist": math.inf},
    value_type=builtins.bool,
    group="Geometry",
    native_func="bvh_query_ray_next",
    doc="""Advance a :func:`bvh_query_ray` query to the next intersected item.""",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "bvh_query_next",
    input_types={"query": _BvhQueryCapsule, "index": int, "max_dist": float},
    defaults={"max_dist": math.inf},
    value_type=builtins.bool,
    group="Geometry",
    native_func="bvh_query_capsule_next",
    doc="""Advance a :func:`bvh_query_capsule` query to the next intersected item.""",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "bvh_query_next",
    input_types={"query": _BvhQuerySphere, "index": int, "max_dist": float},
    defaults={"max_dist": math.inf},
    value_type=builtins.bool,
    group="Geometry",
    native_func="bvh_query_sphere_next",
    doc="""Advance a :func:`bvh_query_sphere` query to the next intersected item.""",
    export=False,
    is_differentiable=False,
)

# Erased-parent overload: a query is typed BvhQuery only when its concrete kind is
# unknown at compile time (a branch merging two kinds, or a function parameter
# annotated with the parent type), so iteration dispatches on the stored kind.
# Overload resolution tries the exact kinds above first (see func_match_args), so
# statically-known queries never pay for this dispatch.
add_builtin(
    "bvh_query_next",
    input_types={"query": BvhQuery, "index": int, "max_dist": float},
    defaults={"max_dist": math.inf},
    value_type=builtins.bool,
    group="Geometry",
    native_func="bvh_query_next_dynamic",
    doc="""Advance a BVH query whose kind is selected at runtime to the next overlapping item.""",
    export=False,
    is_differentiable=False,
)


def _deprecated_tiled_alias_value_func(deprecated: str, replacement: str, value_func):
    """Return a value function that warns when a deprecated ``*_tiled`` alias is compiled.

    The warning is emitted from the value function rather than a dispatch function so that the
    aliases remain usable as :class:`warp.Function` callable parameters, which
    ``is_regular_builtin_callable_target()`` rejects for any built-in carrying a dispatch function.
    """

    def wrapper(arg_types, arg_values):
        # ``arg_types`` is None when the return type is queried outside of code generation, such as
        # during stub generation, so only warn for a real call site.
        if arg_types is not None:
            log_warning(
                f"wp.{deprecated}() is deprecated in Warp 1.18 and is targeted for removal in Warp 1.22. "
                f"Use wp.{replacement}() instead.",
                category=DeprecationWarning,
            )
        return value_func(arg_types, arg_values)

    return wrapper


# Deprecated aliases for the canonical tile_* query built-ins
add_builtin(
    "bvh_query_aabb_tiled",
    input_types={"id": uint64, "low": vec3, "high": vec3},
    value_func=_deprecated_tiled_alias_value_func(
        "bvh_query_aabb_tiled", "tile_bvh_query_aabb", lambda arg_types, arg_values: BvhQueryTiled
    ),
    group="Geometry",
    doc="""Construct an axis-aligned bounding box query against a :class:`warp.Bvh` for thread-block parallel traversal.

    Alias for :func:`~warp.tile_bvh_query_aabb`; see that function for usage details and
    an example.

    Args:
        id: The BVH identifier (must be the same for all threads in the block)
        low: The lower bound of the query box, in BVH space (must be the same for all threads in the block)
        high: The upper bound of the query box, in BVH space (must be the same for all threads in the block)

    Returns:
        A :class:`warp.BvhQueryTiled`.

    .. deprecated:: 1.18
        Use :func:`~warp.tile_bvh_query_aabb` instead.""",
    native_func="tile_bvh_query_aabb",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "bvh_query_ray_tiled",
    input_types={"id": uint64, "start": vec3, "dir": vec3},
    value_func=_deprecated_tiled_alias_value_func(
        "bvh_query_ray_tiled", "tile_bvh_query_ray", lambda arg_types, arg_values: BvhQueryTiled
    ),
    group="Geometry",
    doc="""Construct a ray query against a :class:`warp.Bvh` for thread-block parallel traversal.

    Alias for :func:`~warp.tile_bvh_query_ray`; see that function for usage details and
    an example.

    Args:
        id: The BVH identifier (must be the same for all threads in the block)
        start: The ray origin, in BVH space (must be the same for all threads in the block)
        dir: A nonzero ray direction in BVH space (must be the same for all threads in the block)

    Returns:
        A :class:`warp.BvhQueryTiled`.

    .. deprecated:: 1.18
        Use :func:`~warp.tile_bvh_query_ray` instead.""",
    native_func="tile_bvh_query_ray",
    export=False,
    is_differentiable=False,
)


def bvh_query_next_tiled_value_func(arg_types, arg_values):
    if arg_types is None:
        return tile(dtype=int, shape=tuple[int])

    # Return a register tile of ints with shape (block_dim,)
    block_dim = warp._src.codegen.options.get("block_dim", 256)
    return tile(dtype=int, shape=(block_dim,), storage="register")


def bvh_query_next_tiled_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    # This function needs to:
    # 1. Create a temporary per-thread int variable
    # 2. Call bvh_query_next_thread_block with query and the temp variable
    # 3. Wrap the temp variable in a tile
    # The actual implementation is handled via native_func
    query = args["query"]
    return ((query,), ())


add_builtin(
    "bvh_query_next_tiled",
    input_types={"query": BvhQueryTiled},
    value_func=_deprecated_tiled_alias_value_func(
        "bvh_query_next_tiled", "tile_bvh_query_next", bvh_query_next_tiled_value_func
    ),
    dispatch_func=bvh_query_next_tiled_dispatch_func,
    group="Geometry",
    doc="""Advance a thread-block parallel BVH query and return the next batch of results as a tile.

    Alias for :func:`~warp.tile_bvh_query_next`; see that function for usage details and
    an example.

    Args:
        query: A thread-block BVH query.

    Returns:
        A register tile with one result index per thread. Test each index for ``>= 0``.

    .. deprecated:: 1.18
        Use :func:`~warp.tile_bvh_query_next` instead.""",
    native_func="tile_bvh_query_next",
    export=False,
    is_differentiable=False,
)

# Canonical tile query built-ins
add_builtin(
    "tile_bvh_query_aabb",
    input_types={"id": uint64, "low": vec3, "high": vec3},
    value_type=BvhQueryTiled,
    group="Tile Primitives",
    doc="""Construct an axis-aligned bounding box query against a :class:`warp.Bvh` for thread-block parallel traversal.

    The whole block traverses one query cooperatively. Advance it with
    :func:`~warp.tile_bvh_query_next`, which hands every thread one result index per step
    in unspecified order. Guard the traversal loop with :func:`~warp.tile_query_valid`.

    Only one BVH query may be active per block; exhaust it before constructing another.

    Args:
        id: The BVH identifier (must be the same for all threads in the block)
        low: The lower bound of the query box, in BVH space (must be the same for all threads in the block)
        high: The upper bound of the query box, in BVH space (must be the same for all threads in the block)

    Returns:
        A :class:`warp.BvhQueryTiled` to advance with :func:`~warp.tile_bvh_query_next`.

    Example:

        .. testcode::

            @wp.kernel
            def overlapping_bounds(bvh_id: wp.handle, lo: wp.vec3, hi: wp.vec3, counts: wp.array[wp.int32]):
                query = wp.tile_bvh_query_aabb(bvh_id, lo, hi)
                while wp.tile_query_valid(query):
                    # one bound index per thread, negative where this thread has no result
                    bound = wp.untile(wp.tile_bvh_query_next(query))
                    if bound >= 0:
                        wp.atomic_add(counts, bound, 1)

            lowers = wp.array([[0, 0, 0], [2, 0, 0], [4, 0, 0]], dtype=wp.vec3)
            uppers = wp.array([[1, 1, 1], [3, 1, 1], [5, 1, 1]], dtype=wp.vec3)
            bvh = wp.Bvh(lowers=lowers, uppers=uppers)

            counts = wp.zeros(3, dtype=wp.int32)
            wp.launch_tiled(overlapping_bounds, dim=1,
                            inputs=[bvh.id, wp.vec3(-1.0, -1.0, -1.0), wp.vec3(2.5, 2.0, 2.0)],
                            outputs=[counts], block_dim=4)
            print("times each bound was reported:", counts.numpy().tolist())

        .. testoutput::

            times each bound was reported: [1, 1, 0]""",
    native_func="tile_bvh_query_aabb",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "tile_bvh_query_ray",
    input_types={"id": uint64, "start": vec3, "dir": vec3},
    value_type=BvhQueryTiled,
    group="Tile Primitives",
    doc="""Construct a ray query against a :class:`warp.Bvh` for thread-block parallel traversal.

    The whole block traverses one query cooperatively: advance it with
    :func:`~warp.tile_bvh_query_next` in a loop guarded by :func:`~warp.tile_query_valid`.
    Results are returned in unspecified order and are not sorted along the ray. The ray is
    one-sided and unbounded, so bounds entirely behind ``start`` are never reported and there is
    no maximum distance.

    Only one BVH query may be active per block; exhaust it before constructing another.

    Args:
        id: The BVH identifier (must be the same for all threads in the block)
        start: The ray origin, in BVH space (must be the same for all threads in the block)
        dir: A nonzero ray direction in BVH space; normalization is not required. Must be
            the same for all threads in the block.

    Returns:
        A :class:`warp.BvhQueryTiled` to advance with :func:`~warp.tile_bvh_query_next`.

    Example:

        .. testcode::

            @wp.kernel
            def bounds_along_ray(bvh_id: wp.handle, start: wp.vec3, dir: wp.vec3, counts: wp.array[wp.int32]):
                query = wp.tile_bvh_query_ray(bvh_id, start, dir)
                while wp.tile_query_valid(query):
                    bound = wp.untile(wp.tile_bvh_query_next(query))
                    if bound >= 0:
                        wp.atomic_add(counts, bound, 1)

            lowers = wp.array([[0, 0, 0], [2, 0, 0], [4, 0, 0]], dtype=wp.vec3)
            uppers = wp.array([[1, 1, 1], [3, 1, 1], [5, 1, 1]], dtype=wp.vec3)
            bvh = wp.Bvh(lowers=lowers, uppers=uppers)

            counts = wp.zeros(3, dtype=wp.int32)
            # an unnormalized ray that only meets the middle box
            wp.launch_tiled(bounds_along_ray, dim=1,
                            inputs=[bvh.id, wp.vec3(2.5, 0.5, -4.0), wp.vec3(0.0, 0.0, 8.0)],
                            outputs=[counts], block_dim=4)
            print("times each bound was reported:", counts.numpy().tolist())

        .. testoutput::

            times each bound was reported: [0, 1, 0]""",
    native_func="tile_bvh_query_ray",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "tile_bvh_query_next",
    input_types={"query": BvhQueryTiled},
    value_func=bvh_query_next_tiled_value_func,
    dispatch_func=bvh_query_next_tiled_dispatch_func,
    group="Tile Primitives",
    doc="""Advance a thread-block parallel BVH query and return the next batch of results as a tile.

    Every thread in the block must call this on each loop iteration. Guard the traversal
    loop with :func:`~warp.tile_query_valid` and test each returned index for ``>= 0``.

    Args:
        query: The query to advance, from :func:`~warp.tile_bvh_query_aabb` or
            :func:`~warp.tile_bvh_query_ray`

    Returns:
        A register tile of shape ``(block_dim,)`` and dtype ``int`` holding one result
        index per thread: the index of an overlapping bound into the ``lowers``/``uppers``
        arrays passed to :class:`warp.Bvh`, or a negative value when that thread has no
        result.

    See :func:`~warp.tile_bvh_query_aabb` for a usage example.""",
    native_func="tile_bvh_query_next",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "tile_query_valid",
    input_types={"query": BvhQueryTiled},
    value_type=bool,
    group="Tile Primitives",
    doc="""Return whether a thread-block parallel BVH query should continue.

    Guard the traversal loop with this function and test every index returned by
    :func:`~warp.tile_bvh_query_next` for ``>= 0``. Every thread must execute the same
    traversal loop.

    This built-in is also defined for the mesh queries built by :func:`~warp.tile_mesh_query_aabb`.

    Args:
        query: The query to test, from :func:`~warp.tile_bvh_query_aabb` or
            :func:`~warp.tile_bvh_query_ray`

    Returns:
        The same value for every thread in the block. ``True`` initially and after a
        result batch containing at least one nonnegative index; ``False`` after an
        all-negative batch.

    Example:

        .. testcode::

            @wp.kernel
            def mark_overlaps(bvh_id: wp.uint64, lo: wp.vec3, hi: wp.vec3, hits: wp.array[wp.int32]):
                query = wp.tile_bvh_query_aabb(bvh_id, lo, hi)
                while wp.tile_query_valid(query):
                    bound = wp.untile(wp.tile_bvh_query_next(query))
                    if bound >= 0:
                        hits[bound] = 1

            lowers = wp.array([[0, 0, 0], [2, 0, 0], [4, 0, 0]], dtype=wp.vec3)
            uppers = wp.array([[1, 1, 1], [3, 1, 1], [5, 1, 1]], dtype=wp.vec3)
            bvh = wp.Bvh(lowers=lowers, uppers=uppers)

            hits = wp.zeros(3, dtype=wp.int32)
            wp.launch_tiled(mark_overlaps, dim=1,
                            inputs=[bvh.id, wp.vec3(-1.0, -1.0, -1.0), wp.vec3(2.5, 2.0, 2.0)],
                            outputs=[hits], block_dim=4)
            print("overlaps:", hits.numpy().tolist())

        .. testoutput::

            overlaps: [1, 1, 0]""",
    native_func="tile_query_valid",
    export=False,
    is_differentiable=False,
)


# ---------------------------------------------------------
# Tile Stack
# ---------------------------------------------------------


def tile_stack_value_func(arg_types, arg_values):
    if arg_types is None:
        return tile_stack(dtype=Any, capacity=Any)

    if "dtype" not in arg_values:
        raise TypeError("tile_stack() missing required keyword argument 'dtype'")

    if "capacity" not in arg_values:
        raise TypeError("tile_stack() missing required keyword argument 'capacity'")

    capacity = arg_values["capacity"]
    if isinstance(capacity, Var):
        capacity = capacity.constant
    if capacity is None:
        raise ValueError("tile_stack() requires capacity to be a compile-time constant.")

    if isinstance(capacity, (builtins.bool, builtins.float, builtins.str)):
        raise ValueError(f"tile_stack() requires capacity to be a positive integer, got {capacity!r}")
    try:
        capacity = builtins.int(capacity)
    except (TypeError, ValueError):
        raise ValueError(f"tile_stack() requires capacity to be a positive integer, got {capacity!r}") from None
    if capacity <= 0:
        raise ValueError(f"tile_stack() requires capacity to be a positive integer, got {capacity!r}")

    return tile_stack(dtype=arg_values["dtype"], capacity=capacity)


def tile_stack_dispatch_func(arg_types, return_type, arg_values):
    # Match the tile_zeros pattern: pass dtype and capacity as template args.
    # The C++ tile_stack_init<T, Capacity>() returns int{}, triggering operator=(int)
    # on the already-allocated struct.
    dtype = arg_values["dtype"]
    capacity = arg_values["capacity"]
    if isinstance(capacity, Var):
        capacity = capacity.constant
    return ([], [dtype, capacity])


add_builtin(
    "tile_stack",
    input_types={"capacity": int, "dtype": Any},
    value_func=tile_stack_value_func,
    dispatch_func=tile_stack_dispatch_func,
    native_func="tile_stack_init",
    variadic=False,
    is_differentiable=False,
    doc="""Allocate a cooperative thread-block stack in shared memory.

    Every thread of the block sees the same stack: :func:`~warp.tile_stack_push` and
    :func:`~warp.tile_stack_pop` move up to one element per thread per call, and the element count
    is shared. Storage comes from the same block shared memory as tiles (see
    :ref:`tile_shared_memory_budget`). Every thread must reach the stack declaration, push, pop,
    and clear together. Only :func:`~warp.tile_stack_count` may be called from a single thread.

    Each push stores up to one value per thread; each pop returns up to one value per
    thread. Which thread gets which slot within a push or pop is unspecified.

    Values from a later push are popped before, or during the same pop as, values from an
    earlier push. Values from the same push may be popped in any order. When fewer elements
    remain than threads, one pop may return elements from more than one push together.

    Args:
        capacity: Maximum number of elements for the whole block (must be a positive compile-time
            constant)
        dtype: Data type of the stack elements

    Returns:
        An empty tile stack.

    Example:

        .. testcode::

            CAPACITY = wp.constant(8)
            NUM_ITEMS = wp.constant(8)

            @wp.kernel
            def compact_values(data: wp.array[int], out: wp.array[int], num: wp.array[int]):
                _i, lane = wp.tid()
                s = wp.tile_stack(capacity=CAPACITY, dtype=int)

                # one item per lane per step, so the kernel works for any block size
                for base in range(0, NUM_ITEMS, wp.block_dim()):
                    i = base + lane
                    value = int(-1)
                    keep = False
                    if i < NUM_ITEMS:
                        value = data[i]
                        keep = value > 5
                    wp.tile_stack_push(s, value, keep)

                if lane == 0:
                    num[0] = wp.tile_stack_count(s)

                while wp.tile_stack_count(s) > 0:
                    value, slot = wp.tile_stack_pop(s)
                    if slot >= 0:
                        out[slot] = value

            data = wp.array([1, 8, 3, 7, 2, 9, 4, 6], dtype=int)
            out = wp.zeros(8, dtype=int)
            num = wp.zeros(1, dtype=int)
            wp.launch_tiled(compact_values, dim=1, inputs=[data], outputs=[out, num], block_dim=4)

            n = num.numpy()[0]
            print(sorted(out.numpy()[:n].tolist()))

        .. testoutput::

            [6, 7, 8, 9]""",
    group="Tile Primitives",
    export=False,
)


def tile_stack_push_value_func(arg_types, arg_values):
    if arg_types is None:
        return int

    s_type = arg_types["s"]
    if not is_tile_stack(s_type):
        raise TypeError(f"tile_stack_push() first argument must be a tile_stack, got {s_type!r}")

    value_type = arg_types["value"]
    if not types_equal(value_type, s_type.dtype):
        raise TypeError(f"tile_stack_push() value type {value_type} does not match stack dtype {s_type.dtype}")

    return int


def tile_stack_push_dispatch_func(arg_types, return_type, arg_values):
    s = arg_values["s"]
    value = arg_values["value"]
    has_value = arg_values["has_value"]
    return ((s, value, has_value), [])


add_builtin(
    "tile_stack_push",
    input_types={"s": Any, "value": Any, "has_value": builtins.bool},
    value_func=tile_stack_push_value_func,
    dispatch_func=tile_stack_push_dispatch_func,
    variadic=False,
    is_differentiable=False,
    doc="""Push a value onto a tile stack.

    Every thread in the block must reach this call. Pushed values are visible to the whole block
    afterward.

    If more values are offered than the stack has room for, the surplus is dropped and the count
    saturates at ``capacity``.

    Args:
        s: The tile stack, from :func:`~warp.tile_stack`
        value: The value to push, of the stack's element type
        has_value: Whether this thread contributes a value

    Returns:
        The slot the value was written to, in ``[0, capacity - 1]``, or ``-1`` if ``has_value`` was
        ``False`` or the stack was full. While the stack has room, each contributing
        thread receives a distinct free slot, but which slot a given thread receives is
        unspecified. A thread that passed ``has_value=True`` and received ``-1`` had its
        value dropped.

    See :func:`~warp.tile_stack` for a usage example.""",
    group="Tile Primitives",
    export=False,
)


def tile_stack_pop_value_func(arg_types, arg_values):
    if arg_types is None:
        return (Any, int)

    s_type = arg_types["s"]
    if not is_tile_stack(s_type):
        raise TypeError(f"tile_stack_pop() argument must be a tile_stack, got {s_type!r}")

    return (s_type.dtype, int)


def tile_stack_pop_dispatch_func(arg_types, return_type, arg_values):
    s = arg_values["s"]
    return ((s,), [])


add_builtin(
    "tile_stack_pop",
    input_types={"s": Any},
    value_func=tile_stack_pop_value_func,
    dispatch_func=tile_stack_pop_dispatch_func,
    variadic=False,
    is_differentiable=False,
    doc="""Pop a value from a tile stack.

    Every thread in the block must reach this call. Popping an empty stack is harmless.

    Args:
        s: The tile stack, from :func:`~warp.tile_stack`

    Returns:
        A tuple ``(value, slot)``. Each thread receives at most one element. ``slot`` is
        the index of the slot the element was taken from, in ``[0, capacity - 1]``, or
        ``-1`` if the stack is empty or has no element left for that thread. Test ``slot``
        for ``>= 0`` before using ``value``. Which thread receives which element is
        unspecified; use ``slot`` rather than the thread index to place the result.

    See :func:`~warp.tile_stack` for a usage example.""",
    group="Tile Primitives",
    export=False,
)


def tile_stack_clear_value_func(arg_types, arg_values):
    if arg_types is None:
        return None

    s_type = arg_types["s"]
    if not is_tile_stack(s_type):
        raise TypeError(f"tile_stack_clear() argument must be a tile_stack, got {s_type!r}")

    return None


def tile_stack_clear_dispatch_func(arg_types, return_type, arg_values):
    s = arg_values["s"]
    return ((s,), [])


add_builtin(
    "tile_stack_clear",
    input_types={"s": Any},
    value_func=tile_stack_clear_value_func,
    dispatch_func=tile_stack_clear_dispatch_func,
    variadic=False,
    is_differentiable=False,
    doc="""Reset a tile stack to empty.

    The next push starts at slot 0. Every thread in the block must reach this call.

    Args:
        s: The tile stack, from :func:`~warp.tile_stack`

    See :func:`~warp.tile_stack` for a usage example.""",
    group="Tile Primitives",
    export=False,
)


def tile_stack_count_value_func(arg_types, arg_values):
    if arg_types is None:
        return int

    s_type = arg_types["s"]
    if not is_tile_stack(s_type):
        raise TypeError(f"tile_stack_count() argument must be a tile_stack, got {s_type!r}")

    return int


def tile_stack_count_dispatch_func(arg_types, return_type, arg_values):
    s = arg_values["s"]
    return ((s,), [])


add_builtin(
    "tile_stack_count",
    input_types={"s": Any},
    value_func=tile_stack_count_value_func,
    dispatch_func=tile_stack_count_dispatch_func,
    variadic=False,
    is_differentiable=False,
    doc="""Return the current number of elements in a tile stack.

    May be called by one thread or from divergent control flow. The value is uniform
    across the block and always lies in ``[0, capacity]``. Call it only after every
    thread has completed the same preceding push, pop, or clear.

    Args:
        s: The tile stack, from :func:`~warp.tile_stack`

    Returns:
        The current number of elements in the stack.

    See :func:`~warp.tile_stack` for a usage example.""",
    group="Tile Primitives",
    export=False,
)


add_builtin(
    "bvh_get_group_root",
    input_types={"id": uint64, "group": int},
    value_type=int,
    group="Geometry",
    doc="""Get the root of a group in a BVH.

    Args:
        id: The BVH identifier
        group: The group identifier

    Returns:
        The root node index for the specified group. If the group does not exist, returns ``-1``
            (sentinel for the BVH global root). Pass ``-1`` to BVH queries to traverse from the global root.

    Example:

        .. testcode::

            @wp.kernel
            def query_group(bvh_id: wp.handle, lowers: wp.array[wp.vec3], uppers: wp.array[wp.vec3],
                            lo: wp.vec3, hi: wp.vec3, centers: wp.array[wp.vec3]):
                root = wp.bvh_get_group_root(bvh_id, 1)  # restrict the query to group 1
                query = wp.bvh_query_aabb(bvh_id, lo, hi, root)
                item = int(0)
                while wp.bvh_query_next(query, item):
                    centers[item] = 0.5 * (lowers[item] + uppers[item])

            lowers = wp.array([[0, 0, 0], [2, 0, 0], [4, 0, 0]], dtype=wp.vec3)
            uppers = wp.array([[1, 1, 1], [3, 1, 1], [5, 1, 1]], dtype=wp.vec3)
            groups = wp.array([0, 0, 1], dtype=wp.int32)  # one group index per box (box 2 is alone in group 1)
            bvh = wp.Bvh(lowers=lowers, uppers=uppers, groups=groups)

            centers = wp.zeros(3, dtype=wp.vec3)
            wp.launch(query_group, dim=1, inputs=[bvh.id, lowers, uppers, wp.vec3(-1.0, -1.0, -1.0), wp.vec3(6.0, 6.0, 6.0)], outputs=[centers])
            print(centers.numpy().tolist())

        .. testoutput::

            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [4.5, 0.5, 0.5]]""",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "mesh_get_group_root",
    input_types={"id": uint64, "group": int},
    value_type=int,
    group="Geometry",
    doc="""Get the root of a group in a :class:`warp.Mesh`.

    Args:
        id: The mesh identifier
        group: The group identifier

    Returns:
        The root node index for the specified group. If the group does not exist, returns ``-1``
            (sentinel for the mesh's global root). Pass ``-1`` to mesh queries to traverse from the global root.

    Example:

        .. testcode::

            @wp.kernel
            def group1_only(mesh_id: wp.handle, origin: wp.vec3, dir: wp.vec3, out_face: wp.array[wp.int32]):
                root = wp.mesh_get_group_root(mesh_id, 1)
                hit = wp.mesh_query_ray(mesh_id, origin, dir, 1.0e6, root)
                if hit.result:
                    out_face[0] = hit.face

            points = wp.array([[0,0,0],[1,0,0],[0,1,0],  [0,0,5],[1,0,5],[0,1,5]], dtype=wp.vec3)
            indices = wp.array([0,1,2, 3,4,5], dtype=wp.int32)
            groups = wp.array([0, 1], dtype=wp.int32)
            mesh = wp.Mesh(points=points, indices=indices, groups=groups)

            out_face = wp.full(1, -1, dtype=wp.int32)
            wp.launch(group1_only, dim=1, inputs=[mesh.id, wp.vec3(0.1, 0.1, -1.0), wp.vec3(0.0, 0.0, 1.0)], outputs=[out_face])
            print("hit face:", out_face.numpy()[0])

        .. testoutput::

            hit face: 1""",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "mesh_query_point",
    input_types={
        "id": uint64,
        "point": vec3,
        "max_dist": float,
        "inside": float,
        "face": int,
        "bary_u": float,
        "bary_v": float,
    },
    value_type=builtins.bool,
    group="Geometry",
    doc="""Compute the closest point on the :class:`warp.Mesh` with identifier ``id`` to the given ``point`` in space.

    The sign of the distance (inside/outside) is determined by casting three axis-aligned rays from
    ``point`` and taking a majority vote over the orientation of the closest hit along each ray; a ray
    that misses the mesh counts as an outside vote. Classification therefore relies on consistent,
    outward-facing winding and assumes a watertight mesh, and it is relatively robust but more expensive
    than :func:`mesh_query_point_sign_normal`. Sign classification examines the whole mesh and is not
    bounded by ``max_dist``, which only limits the returned closest point. See the other
    ``mesh_query_point_*`` functions for alternative sign-determination methods.

    Triangles that are degenerate or nearly degenerate relative to their edge lengths are excluded from
    the closest-point search, so such a face can be skipped even when it satisfies the distance
    constraint. If every face satisfying the distance constraint is excluded, the query returns no result.

    Args:
        id: The mesh identifier
        point: The query point, in the mesh's local space
        max_dist: Maximum allowed distance to the returned closest point. The query returns no result if no face is strictly closer than this distance.
        inside: Returns a value < 0 if query point is inside the mesh, >=0 otherwise.
            Note that mesh must be watertight for this to be robust
        face: Returns the index of the closest face
        bary_u: Returns the barycentric u coordinate of the closest point
        bary_v: Returns the barycentric v coordinate of the closest point

    Returns:
        ``True`` if a point < ``max_dist`` is found.""",
    export=False,
    hidden=True,
)

add_builtin(
    "mesh_query_point",
    input_types={
        "id": uint64,
        "point": vec3,
        "max_dist": float,
    },
    value_type=MeshQueryPoint,
    group="Geometry",
    doc="""Compute the closest point on the :class:`warp.Mesh` with identifier ``id`` to the given ``point`` in space.

    The sign of the distance (inside/outside) is determined by casting three axis-aligned rays from
    ``point`` and taking a majority vote over the orientation of the closest hit along each ray; a ray
    that misses the mesh counts as an outside vote. Classification therefore relies on consistent,
    outward-facing winding and assumes a watertight mesh, and it is relatively robust but more expensive
    than :func:`mesh_query_point_sign_normal`. Sign classification examines the whole mesh and is not
    bounded by ``max_dist``, which only limits the returned closest point. See the other
    ``mesh_query_point_*`` functions for alternative sign-determination methods.

    Triangles that are degenerate or nearly degenerate relative to their edge lengths are excluded from
    the closest-point search, so such a face can be skipped even when it satisfies the distance
    constraint. If every face satisfying the distance constraint is excluded, the query returns no result.

    Args:
        id: The mesh identifier
        point: The query point, in the mesh's local space
        max_dist: Maximum allowed distance to the returned closest point. The query returns no result if no face is strictly closer than this distance.

    Returns:
        A :class:`warp.MeshQueryPoint`. Check ``result`` first (``True`` if a face within
        ``max_dist`` was found), then read ``sign`` (< 0 if ``point`` is inside the mesh, >= 0 if
        outside), ``face`` (index of the closest face), and the barycentric coordinates ``u`` and
        ``v`` of the closest point on that face. Pass ``face``, ``u`` and ``v`` to
        :func:`mesh_eval_position` to obtain the closest point's position.

    Example:

        .. testcode::

            @wp.kernel
            def nearest(mesh_id: wp.handle, p: wp.vec3, out_pos: wp.array[wp.vec3], out_inside: wp.array[wp.int32]):
                res = wp.mesh_query_point(mesh_id, p, 1.0e6)
                if res.result:
                    out_pos[0] = wp.mesh_eval_position(mesh_id, res.face, res.u, res.v)
                    out_inside[0] = wp.where(res.sign < 0.0, 1, 0)

            points = wp.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=wp.vec3)
            indices = wp.array([0,3,2, 0,2,1,  4,5,6, 4,6,7,  0,1,5, 0,5,4,
                                2,3,7, 2,7,6,  0,4,7, 0,7,3,  1,2,6, 1,6,5], dtype=wp.int32)
            mesh = wp.Mesh(points=points, indices=indices)

            out_pos = wp.zeros(1, dtype=wp.vec3)
            out_inside = wp.zeros(1, dtype=wp.int32)
            wp.launch(nearest, dim=1, inputs=[mesh.id, wp.vec3(0.5, 0.5, 0.25)], outputs=[out_pos, out_inside])
            print(out_pos.numpy()[0], "inside:", bool(out_inside.numpy()[0]))

        .. testoutput::

            [0.5 0.5 0. ] inside: True""",
    require_original_output_arg=True,
    export=False,
)

add_builtin(
    "mesh_query_point_sign_parity",
    input_types={
        "id": uint64,
        "point": vec3,
        "max_dist": float,
        "inside": float,
        "face": int,
        "bary_u": float,
        "bary_v": float,
        "n_sample": int,
        "perturbation_scale": float,
    },
    defaults={"n_sample": 1, "perturbation_scale": 0.1},
    value_type=builtins.bool,
    group="Geometry",
    doc="""Compute the closest point on the :class:`warp.Mesh` with identifier ``id`` to the given ``point`` in space.

    The sign of the distance (inside/outside) is determined by casting ``n_sample`` rays from ``point``
    and counting how many mesh faces each ray crosses. Sampling is deterministic: every call uses a
    fixed seed, so the same ``n_sample`` and ``perturbation_scale`` always produce the same ray
    directions. Each ray perturbs the base direction (1, 1, 1) by an offset drawn per axis from a
    uniform distribution over [``-perturbation_scale``, ``perturbation_scale``), which avoids
    degeneracies such as rays grazing shared edges or vertices.

    The point is classified as inside when at least half of the rays cross an odd number of faces. With
    an even ``n_sample`` an exact tie therefore counts as inside, so prefer a positive, odd ``n_sample``
    (larger values are more robust on imperfect meshes). A non-positive ``n_sample`` casts no rays and
    always classifies the point as inside. Sign classification examines the whole mesh and is not
    bounded by ``max_dist``, which only limits the returned closest point.

    Triangles that are degenerate or nearly degenerate relative to their edge lengths are excluded from
    the closest-point search, so such a face can be skipped even when it satisfies the distance
    constraint. If every face satisfying the distance constraint is excluded, the query returns no result.

    Args:
        id: The mesh identifier
        point: The query point, in the mesh's local space
        max_dist: Maximum allowed distance to the returned closest point. The query returns no result if no face is strictly closer than this distance.
        inside: Returns a value < 0 if query point is inside the mesh, >=0 otherwise.
            Note that mesh must be watertight for this to be robust
        face: Returns the index of the closest face
        bary_u: Returns the barycentric u coordinate of the closest point
        bary_v: Returns the barycentric v coordinate of the closest point
        n_sample: Number of rays used to classify the sign. Prefer a positive, odd value; larger values
            are more robust. A non-positive value casts no rays and classifies the point as inside.
        perturbation_scale: Scale of the perturbation.

    Returns:
        ``True`` if a point < ``max_dist`` is found.
""",
    export=False,
    hidden=True,
)

add_builtin(
    "mesh_query_point_sign_parity",
    input_types={
        "id": uint64,
        "point": vec3,
        "max_dist": float,
        "n_sample": int,
        "perturbation_scale": float,
    },
    defaults={"n_sample": 1, "perturbation_scale": 0.1},
    value_type=MeshQueryPoint,
    group="Geometry",
    doc="""Compute the closest point on the :class:`warp.Mesh` with identifier ``id`` to the given ``point`` in space.

    The sign of the distance (inside/outside) is determined by casting ``n_sample`` rays from ``point``
    and counting how many mesh faces each ray crosses. Sampling is deterministic: every call uses a
    fixed seed, so the same ``n_sample`` and ``perturbation_scale`` always produce the same ray
    directions. Each ray perturbs the base direction (1, 1, 1) by an offset drawn per axis from a
    uniform distribution over [``-perturbation_scale``, ``perturbation_scale``), which avoids
    degeneracies such as rays grazing shared edges or vertices.

    The point is classified as inside when at least half of the rays cross an odd number of faces. With
    an even ``n_sample`` an exact tie therefore counts as inside, so prefer a positive, odd ``n_sample``
    (larger values are more robust on imperfect meshes). A non-positive ``n_sample`` casts no rays and
    always classifies the point as inside. Sign classification examines the whole mesh and is not
    bounded by ``max_dist``, which only limits the returned closest point.

    Triangles that are degenerate or nearly degenerate relative to their edge lengths are excluded from
    the closest-point search, so such a face can be skipped even when it satisfies the distance
    constraint. If every face satisfying the distance constraint is excluded, the query returns no result.

    Args:
        id: The mesh identifier
        point: The query point, in the mesh's local space
        max_dist: Maximum allowed distance to the returned closest point. The query returns no result if no face is strictly closer than this distance.
        n_sample: Number of rays used to classify the sign. Prefer a positive, odd value; larger values
            are more robust. A non-positive value casts no rays and classifies the point as inside.
        perturbation_scale: Scale of the perturbation.

    Returns:
        A :class:`warp.MeshQueryPoint`. Check ``result`` first (``True`` if a face within
        ``max_dist`` was found), then read ``sign`` (< 0 if ``point`` is inside the mesh, >= 0 if
        outside), ``face`` (index of the closest face), and the barycentric coordinates ``u`` and
        ``v`` of the closest point on that face. Pass ``face``, ``u`` and ``v`` to
        :func:`mesh_eval_position` to obtain the closest point's position.

    Example:

        .. testcode::

            @wp.kernel
            def classify(mesh_id: wp.handle, p: wp.vec3, out_inside: wp.array[wp.int32]):
                res = wp.mesh_query_point_sign_parity(mesh_id, p, 1.0e6)
                if res.result:
                    out_inside[0] = wp.where(res.sign < 0.0, 1, 0)

            points = wp.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=wp.vec3)
            indices = wp.array([0,3,2, 0,2,1,  4,5,6, 4,6,7,  0,1,5, 0,5,4,
                                2,3,7, 2,7,6,  0,4,7, 0,7,3,  1,2,6, 1,6,5], dtype=wp.int32)
            mesh = wp.Mesh(points=points, indices=indices)

            out_inside = wp.zeros(1, dtype=wp.int32)
            wp.launch(classify, dim=1, inputs=[mesh.id, wp.vec3(0.5, 0.5, 0.5)], outputs=[out_inside])
            print("inside:", bool(out_inside.numpy()[0]))

        .. testoutput::

            inside: True""",
    require_original_output_arg=True,
    export=False,
)

add_builtin(
    "mesh_query_point_no_sign",
    input_types={
        "id": uint64,
        "point": vec3,
        "max_dist": float,
        "face": int,
        "bary_u": float,
        "bary_v": float,
    },
    value_type=builtins.bool,
    group="Geometry",
    doc="""Compute the closest point on the :class:`warp.Mesh` with identifier ``id`` to the given ``point`` in space.

    This method does not compute the sign of the point (inside/outside) which makes it faster than other point query methods.

    Triangles that are degenerate or nearly degenerate relative to their edge lengths are excluded from
    the closest-point search, so such a face can be skipped even when it satisfies the distance
    constraint. If every face satisfying the distance constraint is excluded, the query returns no result.

    Args:
        id: The mesh identifier
        point: The query point, in the mesh's local space
        max_dist: Maximum allowed distance to the returned closest point. The query returns no result if no face is strictly closer than this distance.
        face: Returns the index of the closest face
        bary_u: Returns the barycentric u coordinate of the closest point
        bary_v: Returns the barycentric v coordinate of the closest point

    Returns:
        ``True`` if a point < ``max_dist`` is found.""",
    export=False,
    hidden=True,
)

add_builtin(
    "mesh_query_point_no_sign",
    input_types={
        "id": uint64,
        "point": vec3,
        "max_dist": float,
    },
    value_type=MeshQueryPoint,
    group="Geometry",
    doc="""Compute the closest point on the :class:`warp.Mesh` with identifier ``id`` to the given ``point`` in space.

    This method does not compute the sign of the point (inside/outside) which makes it faster than other point query methods.

    Triangles that are degenerate or nearly degenerate relative to their edge lengths are excluded from
    the closest-point search, so such a face can be skipped even when it satisfies the distance
    constraint. If every face satisfying the distance constraint is excluded, the query returns no result.

    Args:
        id: The mesh identifier
        point: The query point, in the mesh's local space
        max_dist: Maximum allowed distance to the returned closest point. The query returns no result if no face is strictly closer than this distance.

    Returns:
        A :class:`warp.MeshQueryPoint`. Check ``result`` first, then read ``face`` (index of the
        closest face) and the barycentric coordinates ``u`` and ``v`` of the closest point. This
        method does not compute ``sign``. Pass ``face``, ``u`` and ``v`` to
        :func:`mesh_eval_position` to obtain the closest point's position.

    Example:

        .. testcode::

            @wp.kernel
            def nearest(mesh_id: wp.handle, p: wp.vec3, out_pos: wp.array[wp.vec3]):
                res = wp.mesh_query_point_no_sign(mesh_id, p, 1.0e6)
                if res.result:
                    out_pos[0] = wp.mesh_eval_position(mesh_id, res.face, res.u, res.v)

            points = wp.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=wp.vec3)
            indices = wp.array([0,3,2, 0,2,1,  4,5,6, 4,6,7,  0,1,5, 0,5,4,
                                2,3,7, 2,7,6,  0,4,7, 0,7,3,  1,2,6, 1,6,5], dtype=wp.int32)
            mesh = wp.Mesh(points=points, indices=indices)

            out_pos = wp.zeros(1, dtype=wp.vec3)
            wp.launch(nearest, dim=1, inputs=[mesh.id, wp.vec3(0.5, 0.5, 0.25)], outputs=[out_pos])
            print(out_pos.numpy()[0])

        .. testoutput::

            [0.5 0.5 0. ]""",
    require_original_output_arg=True,
    export=False,
)

add_builtin(
    "mesh_query_furthest_point_no_sign",
    input_types={
        "id": uint64,
        "point": vec3,
        "min_dist": float,
        "face": int,
        "bary_u": float,
        "bary_v": float,
    },
    value_type=builtins.bool,
    group="Geometry",
    doc="""Compute the furthest point on the :class:`warp.Mesh` with identifier ``id`` to the given point in space.

    This method does not compute the sign of the point (inside/outside).

    Triangles that are degenerate or nearly degenerate relative to their edge lengths are excluded from
    the furthest-point search, so such a face can be skipped even when it satisfies the distance
    constraint. If every face satisfying the distance constraint is excluded, the query returns no result.

    Args:
        id: The mesh identifier
        point: The query point, in the mesh's local space
        min_dist: Minimum allowed distance to the returned furthest point. The query returns no result if no face is strictly farther than this distance.
        face: Returns the index of the furthest face
        bary_u: Returns the barycentric u coordinate of the furthest point
        bary_v: Returns the barycentric v coordinate of the furthest point

    Returns:
        ``True`` if a point > ``min_dist`` is found.""",
    export=False,
    hidden=True,
)

add_builtin(
    "mesh_query_furthest_point_no_sign",
    input_types={
        "id": uint64,
        "point": vec3,
        "min_dist": float,
    },
    value_type=MeshQueryPoint,
    group="Geometry",
    doc="""Compute the furthest point on the :class:`warp.Mesh` with identifier ``id`` to the given point in space.

    This method does not compute the sign of the point (inside/outside).

    Triangles that are degenerate or nearly degenerate relative to their edge lengths are excluded from
    the furthest-point search, so such a face can be skipped even when it satisfies the distance
    constraint. If every face satisfying the distance constraint is excluded, the query returns no result.

    Args:
        id: The mesh identifier
        point: The query point, in the mesh's local space
        min_dist: Minimum allowed distance to the returned furthest point. The query returns no result if no face is strictly farther than this distance.

    Returns:
        A :class:`warp.MeshQueryPoint`. Check ``result`` first (``True`` if a face farther than
        ``min_dist`` was found), then read ``face`` (index of the furthest face) and the
        barycentric coordinates ``u`` and ``v`` of the furthest point. This method does not compute
        ``sign``. Pass ``face``, ``u`` and ``v`` to :func:`mesh_eval_position` to obtain its
        position.

    Example:

        .. testcode::

            @wp.kernel
            def farthest(mesh_id: wp.handle, p: wp.vec3, out_pos: wp.array[wp.vec3]):
                res = wp.mesh_query_furthest_point_no_sign(mesh_id, p, 0.0)
                if res.result:
                    out_pos[0] = wp.mesh_eval_position(mesh_id, res.face, res.u, res.v)

            points = wp.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=wp.vec3)
            indices = wp.array([0,3,2, 0,2,1,  4,5,6, 4,6,7,  0,1,5, 0,5,4,
                                2,3,7, 2,7,6,  0,4,7, 0,7,3,  1,2,6, 1,6,5], dtype=wp.int32)
            mesh = wp.Mesh(points=points, indices=indices)

            out_pos = wp.zeros(1, dtype=wp.vec3)
            wp.launch(farthest, dim=1, inputs=[mesh.id, wp.vec3(0.0, 0.0, 0.0)], outputs=[out_pos])
            print(out_pos.numpy()[0])

        .. testoutput::

            [1. 1. 1.]""",
    require_original_output_arg=True,
    export=False,
)

add_builtin(
    "_mesh_query_point_sign_normal_with_topology",
    input_types={"id": uint64, "point": vec3, "max_dist": float, "pseudonormal_sign": Callable},
    value_type=MeshQueryPoint,
    native_func="mesh_query_point_sign_normal_with_topology",
    group="Geometry",
    require_original_output_arg=True,
    export=False,
    hidden=True,
)


add_builtin(
    "mesh_query_point_sign_normal",
    input_types={
        "id": uint64,
        "point": vec3,
        "max_dist": float,
        "inside": float,
        "face": int,
        "bary_u": float,
        "bary_v": float,
        "epsilon": float,
    },
    defaults={"epsilon": 1.0e-3},
    value_type=builtins.bool,
    group="Geometry",
    doc="""Compute the closest point on the :class:`warp.Mesh` with identifier ``id`` to the given ``point`` in space.

    Identifies the sign of the distance (inside/outside) using the angle-weighted pseudo normal.
    Every face whose distance to the query point is within the ``epsilon`` tolerance of the closest distance
    contributes to the normal sum, even when its closest point lies on an unrelated feature. The sign can therefore
    be wrong even for well conditioned meshes that are closed and non-self-intersecting.
    It is comparatively fast to compute.

    Triangles that are degenerate or nearly degenerate relative to their edge lengths are excluded from
    the closest-point search, so such a face can be skipped even when it satisfies the distance
    constraint. If every face satisfying the distance constraint is excluded, the query returns no result.

    Args:
        id: The mesh identifier
        point: The query point, in the mesh's local space
        max_dist: Maximum allowed distance to the returned closest point. The query returns no result if no face is strictly closer than this distance.
        inside: Returns a value < 0 if query point is inside the mesh, >=0 otherwise.
            Note that the mesh must be closed for the sign to be meaningful
        face: Returns the index of the closest face
        bary_u: Returns the barycentric u coordinate of the closest point
        bary_v: Returns the barycentric v coordinate of the closest point
        epsilon: Epsilon treating distance values as equal, when locating the minimum distance vertex/face/edge, as a
            fraction of the average edge length, also for treating closest point as being on edge/vertex default 1e-3

    Returns:
        ``True`` if a point < ``max_dist`` is found.""",
    export=False,
    hidden=True,
)

add_builtin(
    "mesh_query_point_sign_normal",
    input_types={
        "id": uint64,
        "point": vec3,
        "max_dist": float,
        "epsilon": float,
    },
    defaults={"epsilon": 1.0e-3},
    value_type=MeshQueryPoint,
    group="Geometry",
    doc="""Compute the closest point on the :class:`warp.Mesh` with identifier ``id`` to the given ``point`` in space.

    Identifies the sign of the distance (inside/outside) using the angle-weighted pseudo normal.
    Every face whose distance to the query point is within the ``epsilon`` tolerance of the closest distance
    contributes to the normal sum, even when its closest point lies on an unrelated feature. The sign can therefore
    be wrong even for well conditioned meshes that are closed and non-self-intersecting.
    It is comparatively fast to compute.

    Triangles that are degenerate or nearly degenerate relative to their edge lengths are excluded from
    the closest-point search, so such a face can be skipped even when it satisfies the distance
    constraint. If every face satisfying the distance constraint is excluded, the query returns no result.

    Args:
        id: The mesh identifier
        point: The query point, in the mesh's local space
        max_dist: Maximum allowed distance to the returned closest point. The query returns no result if no face is strictly closer than this distance.
        epsilon: Epsilon treating distance values as equal, when locating the minimum distance vertex/face/edge, as a
            fraction of the average edge length, also for treating closest point as being on edge/vertex.

    Returns:
        A :class:`warp.MeshQueryPoint`. Check ``result`` first (``True`` if a face within
        ``max_dist`` was found), then read ``sign`` (< 0 if ``point`` is inside the mesh, >= 0 if
        outside), ``face`` (index of the closest face), and the barycentric coordinates ``u`` and
        ``v`` of the closest point on that face. Pass ``face``, ``u`` and ``v`` to
        :func:`mesh_eval_position` to obtain the closest point's position.

    Example:

        .. testcode::

            @wp.kernel
            def classify(mesh_id: wp.handle, p: wp.vec3, out_inside: wp.array[wp.int32]):
                res = wp.mesh_query_point_sign_normal(mesh_id, p, 1.0e6)
                if res.result:
                    out_inside[0] = wp.where(res.sign < 0.0, 1, 0)

            points = wp.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=wp.vec3)
            indices = wp.array([0,3,2, 0,2,1,  4,5,6, 4,6,7,  0,1,5, 0,5,4,
                                2,3,7, 2,7,6,  0,4,7, 0,7,3,  1,2,6, 1,6,5], dtype=wp.int32)
            mesh = wp.Mesh(points=points, indices=indices)

            out_inside = wp.zeros(1, dtype=wp.int32)
            wp.launch(classify, dim=1, inputs=[mesh.id, wp.vec3(0.5, 0.5, 0.5)], outputs=[out_inside])
            print("inside:", bool(out_inside.numpy()[0]))

        .. testoutput::

            inside: True""",
    require_original_output_arg=True,
    export=False,
)

add_builtin(
    "mesh_query_point_sign_winding_number",
    input_types={
        "id": uint64,
        "point": vec3,
        "max_dist": float,
        "inside": float,
        "face": int,
        "bary_u": float,
        "bary_v": float,
        "accuracy": float,
        "threshold": float,
    },
    defaults={"accuracy": 2.0, "threshold": 0.5},
    value_type=builtins.bool,
    group="Geometry",
    doc="""Compute the closest point on the :class:`warp.Mesh` with identifier ``id`` to the given point in space.

    Identifies the sign using the winding number of the mesh relative to the query point. This method of sign determination is robust for poorly conditioned meshes
    and provides a smooth approximation to sign even when the mesh is not watertight. This method is the most robust and accurate of the sign determination meshes
    but also the most expensive.

    .. note:: The :class:`warp.Mesh` must be constructed with ``support_winding_number=True`` to use
        the winding number for sign determination. If it was not, the sign silently falls back to the
        method used by :func:`mesh_query_point` (a majority vote over the orientation of the closest hit
        of three axis-aligned rays), which is robust only for watertight meshes with consistent winding;
        the closest point, face, and barycentric outputs are unaffected.

    Sign classification examines the whole mesh and is not bounded by ``max_dist``, which only limits the
    returned closest point.

    Triangles that are degenerate or nearly degenerate relative to their edge lengths are excluded from
    the closest-point search, so such a face can be skipped even when it satisfies the distance
    constraint. If every face satisfying the distance constraint is excluded, the query returns no result.

    Args:
        id: The mesh identifier
        point: The query point, in the mesh's local space
        max_dist: Maximum allowed distance to the returned closest point. The query returns no result if no face is strictly closer than this distance.
        inside: Returns a value < 0 if the query point is inside the mesh, >= 0 otherwise, as
            classified by the winding number (subject to the fallback described in the note above)
        face: Returns the index of the closest face
        bary_u: Returns the barycentric u coordinate of the closest point
        bary_v: Returns the barycentric v coordinate of the closest point
        accuracy: Accuracy for computing the winding number with fast winding number method utilizing second-order dipole approximation, default 2.0
        threshold: The threshold of the winding number to be considered inside, default 0.5

    Returns:
        ``True`` if a point < ``max_dist`` is found.""",
    export=False,
    hidden=True,
)

add_builtin(
    "mesh_query_point_sign_winding_number",
    input_types={
        "id": uint64,
        "point": vec3,
        "max_dist": float,
        "accuracy": float,
        "threshold": float,
    },
    defaults={"accuracy": 2.0, "threshold": 0.5},
    value_type=MeshQueryPoint,
    group="Geometry",
    doc="""Compute the closest point on the :class:`warp.Mesh` with identifier ``id`` to the given point in space.

    Identifies the sign using the winding number of the mesh relative to the query point. This method of sign determination is robust for poorly conditioned meshes
    and provides a smooth approximation to sign even when the mesh is not watertight. This method is the most robust and accurate of the sign determination meshes
    but also the most expensive.

    .. note:: The :class:`warp.Mesh` must be constructed with ``support_winding_number=True`` to use
        the winding number for sign determination. If it was not, the sign silently falls back to the
        method used by :func:`mesh_query_point` (a majority vote over the orientation of the closest hit
        of three axis-aligned rays), which is robust only for watertight meshes with consistent winding;
        the closest point, face, and barycentric outputs are unaffected.

    Sign classification examines the whole mesh and is not bounded by ``max_dist``, which only limits the
    returned closest point.

    Triangles that are degenerate or nearly degenerate relative to their edge lengths are excluded from
    the closest-point search, so such a face can be skipped even when it satisfies the distance
    constraint. If every face satisfying the distance constraint is excluded, the query returns no result.

    Args:
        id: The mesh identifier
        point: The query point, in the mesh's local space
        max_dist: Maximum allowed distance to the returned closest point. The query returns no result if no face is strictly closer than this distance.
        accuracy: Accuracy for computing the winding number with fast winding number method utilizing second-order dipole approximation
        threshold: The threshold of the winding number to be considered inside.

    Returns:
        A :class:`warp.MeshQueryPoint`. Check ``result`` first (``True`` if a face within
        ``max_dist`` was found), then read ``sign`` (< 0 if ``point`` is inside the mesh, >= 0 if
        outside), ``face`` (index of the closest face), and the barycentric coordinates ``u`` and
        ``v`` of the closest point on that face. Pass ``face``, ``u`` and ``v`` to
        :func:`mesh_eval_position` to obtain the closest point's position.

    Example:

        .. testcode::

            @wp.kernel
            def classify(mesh_id: wp.handle, p: wp.vec3, out_inside: wp.array[wp.int32]):
                res = wp.mesh_query_point_sign_winding_number(mesh_id, p, 1.0e6)
                if res.result:
                    out_inside[0] = wp.where(res.sign < 0.0, 1, 0)

            points = wp.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=wp.vec3)
            indices = wp.array([0,3,2, 0,2,1,  4,5,6, 4,6,7,  0,1,5, 0,5,4,
                                2,3,7, 2,7,6,  0,4,7, 0,7,3,  1,2,6, 1,6,5], dtype=wp.int32)
            mesh = wp.Mesh(points=points, indices=indices, support_winding_number=True)

            out_inside = wp.zeros(1, dtype=wp.int32)
            wp.launch(classify, dim=1, inputs=[mesh.id, wp.vec3(0.5, 0.5, 0.5)], outputs=[out_inside])
            print("inside:", bool(out_inside.numpy()[0]))

        .. testoutput::

            inside: True""",
    require_original_output_arg=True,
    export=False,
)

add_builtin(
    "mesh_query_ray",
    input_types={
        "id": uint64,
        "start": vec3,
        "dir": vec3,
        "max_t": float,
        "t": float,
        "bary_u": float,
        "bary_v": float,
        "sign": float,
        "normal": vec3,
        "face": int,
        "root": int,
    },
    defaults={"root": -1},
    value_type=builtins.bool,
    group="Geometry",
    doc="""Compute the closest ray hit on the :class:`warp.Mesh` with identifier ``id``, returns ``True`` if a hit < ``max_t`` is found.

    ``start`` and ``dir`` are given in the mesh's local space. ``dir`` need not be normalized, but
    ``max_t`` and the returned ``t`` are measured in multiples of its length, so normalize it for
    them to be distances in mesh-space units.

    The ``root`` parameter can be obtained using the :func:`mesh_get_group_root` function when creating a grouped mesh.
    When ``root`` is a valid (>=0) value, the traversal will be confined to the subtree starting from the root.
    If ``root`` is -1, traversal starts at the mesh's global root.
    The query will only traverse down from that node, limiting traversal to that subtree.

    Args:
        id: The mesh identifier
        start: The ray origin, in the mesh's local space
        dir: The ray direction, in the mesh's local space (see above on normalization)
        max_t: The maximum distance along the ray to check for intersections (in multiples of ``dir``'s length)
        root: The root node index for grouped BVH queries, or -1 for global root
        t: Returns the distance of the closest hit along the ray (in multiples of ``dir``'s length)
        bary_u: Returns the barycentric u coordinate of the closest hit
        bary_v: Returns the barycentric v coordinate of the closest hit
        sign: Returns a value > 0 if the ray hit in front of the face, < 0 otherwise
        normal: Returns the unit face normal, oriented by the face's winding order
        face: Returns the index of the hit face.""",
    export=False,
    hidden=True,
)

add_builtin(
    "mesh_query_ray",
    input_types={
        "id": uint64,
        "start": vec3,
        "dir": vec3,
        "max_t": float,
        "root": int,
    },
    defaults={"root": -1},
    value_type=MeshQueryRay,
    group="Geometry",
    doc="""Compute the closest ray hit on the :class:`warp.Mesh` with identifier ``id``.

    ``start`` and ``dir`` are given in the mesh's local space. ``dir`` need not be normalized, but
    ``max_t`` and the returned ``t`` are measured in multiples of its length, so normalize it for
    them to be distances in mesh-space units.

    The ``root`` parameter can be obtained using the :func:`mesh_get_group_root` function when creating a grouped mesh.
    When ``root`` is a valid (>=0) value, the traversal will be confined to the subtree starting from the root.
    If ``root`` is -1, traversal starts at the mesh's global root.

    Args:
        id: The mesh identifier
        start: The ray origin, in the mesh's local space
        dir: The ray direction, in the mesh's local space (see above on normalization)
        max_t: The maximum distance along the ray to check for intersections (in multiples of ``dir``'s length)
        root: The root node index for grouped BVH queries, or -1 for global root

    Returns:
        A :class:`warp.MeshQueryRay`. Check ``result`` first (``True`` if a hit within ``max_t`` was
        found), then read ``t`` (distance to the hit, in multiples of ``dir``'s length), ``face``
        (index of the hit face), ``normal`` (the unit face normal, oriented by the face's winding
        order), ``sign`` (> 0 if the ray hit the front of the face, < 0 the back), and the
        barycentric coordinates ``u`` and ``v`` of the hit. The hit position is ``start + t * dir``.

    Example:

        .. testcode::

            @wp.kernel
            def cast(mesh_id: wp.handle, origin: wp.vec3, dir: wp.vec3, out_t: wp.array[wp.float32], out_n: wp.array[wp.vec3]):
                hit = wp.mesh_query_ray(mesh_id, origin, dir, 1.0e6)
                if hit.result:
                    out_t[0] = hit.t
                    out_n[0] = hit.normal

            points = wp.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=wp.vec3)
            indices = wp.array([0,3,2, 0,2,1,  4,5,6, 4,6,7,  0,1,5, 0,5,4,
                                2,3,7, 2,7,6,  0,4,7, 0,7,3,  1,2,6, 1,6,5], dtype=wp.int32)
            mesh = wp.Mesh(points=points, indices=indices)

            out_t = wp.zeros(1, dtype=wp.float32)
            out_n = wp.zeros(1, dtype=wp.vec3)
            wp.launch(cast, dim=1, inputs=[mesh.id, wp.vec3(0.5, 0.5, -2.0), wp.vec3(0.0, 0.0, 1.0)], outputs=[out_t, out_n])
            print("t =", out_t.numpy()[0], "normal =", out_n.numpy()[0])

        .. testoutput::

            t = 2.0 normal = [ 0.  0. -1.]""",
    require_original_output_arg=True,
    export=False,
)

add_builtin(
    "mesh_query_ray_anyhit",
    input_types={
        "id": uint64,
        "start": vec3,
        "dir": vec3,
        "max_t": float,
        "root": int,
    },
    defaults={"root": -1},
    value_type=builtins.bool,
    group="Geometry",
    doc="""Check whether a ray hits the :class:`warp.Mesh` with identifier ``id``, without computing the closest hit.

    Returns as soon as any intersecting face within ``max_t`` is found, so it is cheaper than
    :func:`mesh_query_ray` when only the yes/no answer is needed. ``start`` and ``dir`` are given in
    the mesh's local space; ``max_t`` is measured in multiples of ``dir``'s length, so normalize
    ``dir`` for it to be a distance in mesh-space units.

    The ``root`` parameter can be obtained using the :func:`mesh_get_group_root` function when creating a grouped mesh.
    When ``root`` is a valid (>=0) value, the traversal will be confined to the subtree starting from the root.
    If ``root`` is -1, traversal starts at the mesh's global root.

    Args:
        id: The mesh identifier
        start: The ray origin, in the mesh's local space
        dir: The ray direction, in the mesh's local space
        max_t: The maximum distance along the ray to check for intersections (in multiples of ``dir``'s length)
        root: The root node index for grouped BVH queries, or -1 for global root

    Returns:
        ``True`` if the ray intersects any face within ``max_t``, ``False`` otherwise.

    Example:

        .. testcode::

            @wp.kernel
            def occluded(mesh_id: wp.handle, origin: wp.vec3, dir: wp.vec3, out_hit: wp.array[wp.int32]):
                out_hit[0] = wp.where(wp.mesh_query_ray_anyhit(mesh_id, origin, dir, 1.0e6), 1, 0)

            points = wp.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=wp.vec3)
            indices = wp.array([0,3,2, 0,2,1,  4,5,6, 4,6,7,  0,1,5, 0,5,4,
                                2,3,7, 2,7,6,  0,4,7, 0,7,3,  1,2,6, 1,6,5], dtype=wp.int32)
            mesh = wp.Mesh(points=points, indices=indices)

            out_hit = wp.zeros(1, dtype=wp.int32)
            wp.launch(occluded, dim=1, inputs=[mesh.id, wp.vec3(0.5, 0.5, -2.0), wp.vec3(0.0, 0.0, 1.0)], outputs=[out_hit])
            print("hit:", bool(out_hit.numpy()[0]))

        .. testoutput::

            hit: True""",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "mesh_query_ray_count_intersections",
    input_types={
        "id": uint64,
        "start": vec3,
        "dir": vec3,
        "root": int,
    },
    defaults={"root": -1},
    value_type=int,
    group="Geometry",
    doc="""Count the number of intersections between a ray and a :class:`warp.Mesh`.

    This function casts a ray through the mesh and counts all triangle intersections with ``t >= 0``.
    Unlike :func:`mesh_query_ray`, this function does not stop at the first hit and continues
    traversing to count all intersections along the entire ray.

    This function can be used to determine whether the ray origin lies inside a watertight, intersection-free mesh.
    An odd number of intersections indicates the origin is inside the mesh, while an even number indicates it is outside.

    The ``root`` parameter can be obtained using the :func:`mesh_get_group_root` function when creating a grouped mesh.
    When ``root`` is a valid (>=0) value, the traversal will be confined to the subtree starting from the root.
    If ``root`` is -1, traversal starts at the mesh's global root.

    Args:
        id: The mesh identifier
        start: The ray origin, in the mesh's local space
        dir: The ray direction, in the mesh's local space (only its direction matters; the count is independent of its length)
        root: The root node index for grouped BVH queries, or -1 for global root

    Returns:
        The number of intersections (with ``t >= 0``) between the ray and the mesh.

    Example:

        .. testcode::

            @wp.kernel
            def crossings(mesh_id: wp.handle, origin: wp.vec3, dir: wp.vec3, out_n: wp.array[wp.int32]):
                out_n[0] = wp.mesh_query_ray_count_intersections(mesh_id, origin, dir)

            points = wp.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=wp.vec3)
            indices = wp.array([0,3,2, 0,2,1,  4,5,6, 4,6,7,  0,1,5, 0,5,4,
                                2,3,7, 2,7,6,  0,4,7, 0,7,3,  1,2,6, 1,6,5], dtype=wp.int32)
            mesh = wp.Mesh(points=points, indices=indices)

            out_n = wp.zeros(1, dtype=wp.int32)
            wp.launch(crossings, dim=1, inputs=[mesh.id, wp.vec3(0.3, 0.6, -2.0), wp.vec3(0.0, 0.0, 1.0)], outputs=[out_n])
            print("crossings:", out_n.numpy()[0])

        .. testoutput::

            crossings: 2""",
    export=False,
    is_differentiable=False,
)


add_builtin(
    "mesh_get_bvh",
    input_types={"id": uint64},
    value_type=uint64,
    group="Geometry",
    doc="""Return the identifier of a mesh's internal BVH.

    The returned id can be passed directly to the ``bvh_query_*`` builtins (:func:`bvh_query_aabb`,
    :func:`bvh_query_ray`, :func:`bvh_query_capsule`, :func:`bvh_query_sphere`) to run broad-phase
    bounding-volume queries against
    the mesh's triangle BVH; the bound indices they return are triangle (face) indices. Works for all
    BVH backends (including ``"cubql"``), since cuBQL meshes are converted to Warp's native BVH layout.

    Args:
        id: The mesh identifier""",
    export=False,
    is_differentiable=False,
)


add_builtin(
    "mesh_query_aabb",
    input_types={"id": uint64, "low": vec3, "high": vec3},
    value_type=MeshQueryAABB,
    group="Geometry",
    doc="""Construct an axis-aligned bounding box (AABB) query against a :class:`warp.Mesh`.

    Returns a query that iterates over every triangle (face) whose own axis-aligned bounding box
    overlaps the query box ``[low, high]``, given in the mesh's local space. This is a
    broad-phase-only query: a reported face's triangle bounding box overlaps the box, but the
    triangle itself may not. Advance the query and read each result with :func:`mesh_query_next`.

    Args:
        id: The mesh identifier
        low: The lower bound of the query box, in the mesh's local space
        high: The upper bound of the query box, in the mesh's local space

    Returns:
        A :class:`warp.MeshQuery`. It is opaque; pass it to :func:`mesh_query_next`, which
        writes the index of each overlapping face to its ``index`` argument.

    Example:

        .. testcode::

            @wp.kernel
            def count_faces(mesh_id: wp.handle, lo: wp.vec3, hi: wp.vec3, out_count: wp.array[wp.int32]):
                query = wp.mesh_query_aabb(mesh_id, lo, hi)
                face = int(0)
                while wp.mesh_query_next(query, face):
                    wp.atomic_add(out_count, 0, 1)

            points = wp.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=wp.vec3)
            indices = wp.array([0,3,2, 0,2,1,  4,5,6, 4,6,7,  0,1,5, 0,5,4,
                                2,3,7, 2,7,6,  0,4,7, 0,7,3,  1,2,6, 1,6,5], dtype=wp.int32)
            mesh = wp.Mesh(points=points, indices=indices)

            out_count = wp.zeros(1, dtype=wp.int32)
            wp.launch(count_faces, dim=1, inputs=[mesh.id, wp.vec3(-1.0, -1.0, -1.0), wp.vec3(2.0, 2.0, 2.0)], outputs=[out_count])
            print("overlapping faces:", out_count.numpy()[0])

        .. testoutput::

            overlapping faces: 12""",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "mesh_query_sphere",
    input_types={"id": uint64, "center": vec3, "radius": float},
    value_type=_MeshQuerySphere,
    group="Geometry",
    doc="""Construct a sphere query against a :class:`warp.Mesh`.

    Iterates over mesh triangles that intersect a sphere. A broad phase uses an exact sphere-AABB test
    to find candidate triangles; a narrow phase keeps only those whose closest point on the triangle
    is within ``radius`` of ``center``. Tangential contact (closest point exactly on the sphere surface)
    is included. A negative ``radius`` is clamped to zero. Degenerate (zero-area) faces are handled by
    falling back to a closest-point-on-longest-edge test. Advance the query with :func:`mesh_query_next`.

    Args:
        id: The mesh identifier
        center: The center of the sphere in mesh space
        radius: The radius of the sphere; negative values are clamped to zero

    Example:

        .. testcode::

            @wp.kernel
            def find_tris_in_sphere(mesh_id: wp.handle, center: wp.vec3, radius: float,
                                    hits: wp.array[wp.int32]):
                query = wp.mesh_query_sphere(mesh_id, center, radius)
                face = int(0)
                while wp.mesh_query_next(query, face):
                    hits[face] = wp.int32(1)

            points = wp.array([[0,0,0],[1,0,0],[0,1,0]], dtype=wp.vec3)
            indices = wp.array([0,1,2], dtype=wp.int32)
            mesh = wp.Mesh(points=points, indices=indices)
            hits = wp.zeros(1, dtype=wp.int32)
            wp.launch(find_tris_in_sphere, dim=1,
                      inputs=[mesh.id, wp.vec3(0.1, 0.1, 0.0), 0.5, hits])
            print("hit:", hits.numpy()[0])

        .. testoutput::

            hit: 1""",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "mesh_query_next",
    input_types={"query": MeshQueryAABB, "index": int},
    value_type=builtins.bool,
    group="Geometry",
    doc="""Advance a mesh query to the next matching triangle and report whether one was found.

    What counts as a *match* depends on the query type:

    - :func:`mesh_query_aabb`: triangles whose bounding box overlaps the query box.
    - :func:`mesh_query_sphere`: triangles whose closest point to the sphere center is within the radius.

    Args:
        query: The query to advance, from :func:`mesh_query_aabb` or :func:`mesh_query_sphere`
        index: Output; receives the zero-based face index of the current result. The index is
            suitable for :func:`mesh_eval_position`, :func:`mesh_eval_face_normal`, and the other
            face-indexed functions.

    Returns:
        ``True`` if another matching triangle was found (its face index written to ``index``),
        ``False`` if the query is exhausted. When the function returns ``False``, ``index`` is
        unchanged.

    Example:

        .. testcode::

            @wp.kernel
            def count_faces(mesh_id: wp.handle, lo: wp.vec3, hi: wp.vec3, out_count: wp.array[wp.int32]):
                query = wp.mesh_query_aabb(mesh_id, lo, hi)
                face = int(0)
                while wp.mesh_query_next(query, face):
                    wp.atomic_add(out_count, 0, 1)

            points = wp.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=wp.vec3)
            indices = wp.array([0,3,2, 0,2,1,  4,5,6, 4,6,7,  0,1,5, 0,5,4,
                                2,3,7, 2,7,6,  0,4,7, 0,7,3,  1,2,6, 1,6,5], dtype=wp.int32)
            mesh = wp.Mesh(points=points, indices=indices)

            out_count = wp.zeros(1, dtype=wp.int32)
            wp.launch(count_faces, dim=1, inputs=[mesh.id, wp.vec3(-1.0, -1.0, -1.0), wp.vec3(2.0, 2.0, 2.0)], outputs=[out_count])
            print("overlapping faces:", out_count.numpy()[0])

        .. testoutput::

            overlapping faces: 12""",
    native_func="mesh_query_aabb_next",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "mesh_query_next",
    input_types={"query": _MeshQuerySphere, "index": int},
    value_type=builtins.bool,
    group="Geometry",
    doc="""Advance a sphere mesh query created by :func:`mesh_query_sphere` to the next matching triangle.""",
    native_func="mesh_query_sphere_next",
    export=False,
    is_differentiable=False,
)

# Erased-parent overload: a query is typed MeshQuery only when its concrete kind is
# unknown at compile time (a branch merging two kinds, or a function parameter
# annotated with the parent type), so iteration dispatches on the stored kind.
# Overload resolution tries the exact kinds above first (see func_match_args), so
# statically-known queries never pay for this dispatch.
add_builtin(
    "mesh_query_next",
    input_types={"query": MeshQuery, "index": int},
    value_type=builtins.bool,
    group="Geometry",
    doc="""Advance a mesh query whose kind is selected at runtime to the next matching triangle.""",
    native_func="mesh_query_next_dynamic",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "mesh_query_aabb_next",
    input_types={"query": MeshQueryAABB, "index": int},
    value_type=builtins.bool,
    group="Geometry",
    doc="""Advance an AABB or sphere mesh query to the next matching triangle.

    This function is retained for compatibility. Prefer :func:`mesh_query_next` for new code and
    query-type-independent traversal.

    Args:
        query: The query to advance
        index: Output; receives the zero-based face index of the current result

    Returns:
        ``True`` if another matching triangle was found, otherwise ``False``.""",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "mesh_query_aabb_next",
    input_types={"query": _MeshQuerySphere, "index": int},
    value_type=builtins.bool,
    group="Geometry",
    doc="""Advance an AABB or sphere mesh query to the next matching triangle.

    This function is retained for compatibility. Prefer :func:`mesh_query_next` for new code and
    query-type-independent traversal.

    Args:
        query: The query to advance
        index: Output; receives the zero-based face index of the current result

    Returns:
        ``True`` if another matching triangle was found, otherwise ``False``.""",
    native_func="mesh_query_sphere_next",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "mesh_query_aabb_next",
    input_types={"query": MeshQuery, "index": int},
    value_type=builtins.bool,
    group="Geometry",
    doc="""Advance an AABB or sphere mesh query to the next matching triangle.

    This function is retained for compatibility. Prefer :func:`mesh_query_next` for new code and
    query-type-independent traversal.

    Args:
        query: The query to advance
        index: Output; receives the zero-based face index of the current result

    Returns:
        ``True`` if another matching triangle was found, otherwise ``False``.""",
    native_func="mesh_query_next_dynamic",
    export=False,
    is_differentiable=False,
)

# Deprecated aliases for the canonical tile_* query built-ins
add_builtin(
    "mesh_query_aabb_tiled",
    input_types={"id": uint64, "low": vec3, "high": vec3},
    value_func=_deprecated_tiled_alias_value_func(
        "mesh_query_aabb_tiled", "tile_mesh_query_aabb", lambda arg_types, arg_values: MeshQueryAABBTiled
    ),
    group="Geometry",
    doc="""Construct an axis-aligned bounding box query against a :class:`warp.Mesh` for thread-block parallel traversal.

    Alias for :func:`~warp.tile_mesh_query_aabb`; see that function for usage details and
    an example.

    Args:
        id: The mesh identifier (must be the same for all threads in the block)
        low: The lower bound of the query box, in the mesh's local space (must be the same for all threads in the block)
        high: The upper bound of the query box, in the mesh's local space (must be the same for all threads in the block)

    Returns:
        A :class:`warp.MeshQueryAABBTiled`.

    .. deprecated:: 1.18
        Use :func:`~warp.tile_mesh_query_aabb` instead.""",
    native_func="tile_mesh_query_aabb",
    export=False,
    is_differentiable=False,
)


def mesh_query_aabb_next_tiled_value_func(arg_types, arg_values):
    if arg_types is None:
        return tile(dtype=int, shape=tuple[int])

    # Return a register tile of ints with shape (block_dim,)
    block_dim = warp._src.codegen.options.get("block_dim", 256)
    return tile(dtype=int, shape=(block_dim,), storage="register")


def mesh_query_aabb_next_tiled_dispatch_func(
    input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]
):
    # This function needs to:
    # 1. Create a temporary per-thread int variable
    # 2. Call mesh_query_aabb_next_thread_block with query and the temp variable
    # 3. Wrap the temp variable in a tile
    # The actual implementation is handled via native_func
    query = args["query"]
    return ((query,), ())


add_builtin(
    "mesh_query_aabb_next_tiled",
    input_types={"query": MeshQueryAABBTiled},
    value_func=_deprecated_tiled_alias_value_func(
        "mesh_query_aabb_next_tiled", "tile_mesh_query_aabb_next", mesh_query_aabb_next_tiled_value_func
    ),
    dispatch_func=mesh_query_aabb_next_tiled_dispatch_func,
    group="Geometry",
    doc="""Advance a thread-block parallel mesh AABB query and return the next batch of results as a tile.

    Alias for :func:`~warp.tile_mesh_query_aabb_next`; see that function for usage details
    and an example.

    Args:
        query: A thread-block mesh AABB query.

    Returns:
        A register tile with one face index per thread. Test each index for ``>= 0``.

    .. deprecated:: 1.18
        Use :func:`~warp.tile_mesh_query_aabb_next` instead.""",
    native_func="tile_mesh_query_aabb_next",
    export=False,
    is_differentiable=False,
)

# Canonical tile query built-ins
add_builtin(
    "tile_mesh_query_aabb",
    input_types={"id": uint64, "low": vec3, "high": vec3},
    value_type=MeshQueryAABBTiled,
    group="Tile Primitives",
    doc="""Construct an axis-aligned bounding box query against a :class:`warp.Mesh` for thread-block parallel traversal.

    The whole block traverses one query cooperatively. Advance it with
    :func:`~warp.tile_mesh_query_aabb_next`, which hands every thread one face index per
    step in unspecified order. Guard the traversal loop with
    :func:`~warp.tile_query_valid`. This is a broad-phase test on bounding boxes: a
    reported face's triangle may not actually intersect the box, so perform an exact test
    yourself if required.

    Only one mesh query may be active per block; exhaust it before constructing another.

    Args:
        id: The mesh identifier (must be the same for all threads in the block)
        low: The lower bound of the query box, in the mesh's local space (must be the same for all
            threads in the block)
        high: The upper bound of the query box, in the mesh's local space (must be the same for all
            threads in the block)

    Returns:
        A :class:`warp.MeshQueryAABBTiled` to advance with :func:`~warp.tile_mesh_query_aabb_next`.

    Example:

        .. testcode::

            @wp.kernel
            def overlapping_faces(mesh_id: wp.handle, lo: wp.vec3, hi: wp.vec3, counts: wp.array[wp.int32]):
                query = wp.tile_mesh_query_aabb(mesh_id, lo, hi)
                while wp.tile_query_valid(query):
                    # one face index per thread, negative where this thread has no result
                    face = wp.untile(wp.tile_mesh_query_aabb_next(query))
                    if face >= 0:
                        wp.atomic_add(counts, face, 1)

            points = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0], [3, 0, 0], [2, 1, 0]], dtype=wp.vec3)
            indices = wp.array([0, 1, 2, 3, 4, 5], dtype=wp.int32)
            mesh = wp.Mesh(points=points, indices=indices)

            counts = wp.zeros(2, dtype=wp.int32)
            wp.launch_tiled(overlapping_faces, dim=1,
                            inputs=[mesh.id, wp.vec3(-1.0, -1.0, -1.0), wp.vec3(0.5, 2.0, 1.0)],
                            outputs=[counts], block_dim=4)
            print("times each face was reported:", counts.numpy().tolist())

        .. testoutput::

            times each face was reported: [1, 0]""",
    native_func="tile_mesh_query_aabb",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "tile_mesh_query_aabb_next",
    input_types={"query": MeshQueryAABBTiled},
    value_func=mesh_query_aabb_next_tiled_value_func,
    dispatch_func=mesh_query_aabb_next_tiled_dispatch_func,
    group="Tile Primitives",
    doc="""Advance a thread-block parallel mesh AABB query and return the next batch of results as a tile.

    Every thread in the block must call this on each loop iteration. Guard the traversal
    loop with :func:`~warp.tile_query_valid` and test each returned index for ``>= 0``.

    Args:
        query: The query to advance, from :func:`~warp.tile_mesh_query_aabb`

    Returns:
        A register tile of shape ``(block_dim,)`` and dtype ``int`` holding one face index
        per thread: the index of an overlapping face, i.e. the triangle built from
        ``indices[3 * face]`` through ``indices[3 * face + 2]`` of the
        :class:`warp.Mesh`, or a negative value when that thread has no result.

    See :func:`~warp.tile_mesh_query_aabb` for a usage example.""",
    native_func="tile_mesh_query_aabb_next",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "tile_query_valid",
    input_types={"query": MeshQueryAABBTiled},
    value_type=bool,
    group="Tile Primitives",
    doc="""Return whether a thread-block parallel mesh AABB query should continue.

    This overload accepts a :class:`warp.MeshQueryAABBTiled`. See the
    ``wp.tile_query_valid(wp.tile_bvh_query_aabb(id, low, high))`` overload for the shared
    iteration protocol and a usage example; use :func:`~warp.tile_mesh_query_aabb_next` to advance
    this query.
    Always test each returned face index for ``>= 0``.

    Args:
        query: The query to test, from :func:`~warp.tile_mesh_query_aabb`

    Returns:
        The same value for every thread in the block. ``True`` initially and after a
        result batch containing at least one nonnegative index; ``False`` after an
        all-negative batch.""",
    native_func="tile_query_valid",
    export=False,
    is_differentiable=False,
)


add_builtin(
    "mesh_eval_position",
    input_types={"id": uint64, "face": int, "bary_u": float, "bary_v": float},
    value_type=vec3,
    group="Geometry",
    doc="""Evaluate the interpolated position on a face of the :class:`warp.Mesh` from barycentric coordinates.

    Linearly interpolates the face's three vertex positions: with the face's vertices ``v0``,
    ``v1``, ``v2``, returns ``v0 * bary_u + v1 * bary_v + v2 * (1 - bary_u - bary_v)``, in the
    mesh's local space. Use this to turn a ``face``/``u``/``v`` result from a mesh point or ray
    query back into a position.

    Args:
        id: The mesh identifier
        face: The face (triangle) index
        bary_u: Barycentric weight of the face's first vertex
        bary_v: Barycentric weight of the face's second vertex

    Returns:
        The interpolated position, in the mesh's local space.

    Example:

        .. testcode::

            @wp.kernel
            def centroid(mesh_id: wp.handle, out: wp.array[wp.vec3]):
                out[0] = wp.mesh_eval_position(mesh_id, 0, 1.0 / 3.0, 1.0 / 3.0)

            points = wp.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=wp.vec3)
            indices = wp.array([0,3,2, 0,2,1,  4,5,6, 4,6,7,  0,1,5, 0,5,4,
                                2,3,7, 2,7,6,  0,4,7, 0,7,3,  1,2,6, 1,6,5], dtype=wp.int32)
            mesh = wp.Mesh(points=points, indices=indices)

            out = wp.zeros(1, dtype=wp.vec3)
            wp.launch(centroid, dim=1, inputs=[mesh.id], outputs=[out])
            p = out.numpy()[0]
            print(f"({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})")

        .. testoutput::

            (0.333, 0.667, 0.000)""",
    export=False,
)

add_builtin(
    "mesh_eval_velocity",
    input_types={"id": uint64, "face": int, "bary_u": float, "bary_v": float},
    value_type=vec3,
    group="Geometry",
    doc="""Evaluate the interpolated velocity on a face of the :class:`warp.Mesh` from barycentric coordinates.

    Linearly interpolates the face's three per-vertex velocities the same way
    :func:`mesh_eval_position` interpolates positions:
    ``v0 * bary_u + v1 * bary_v + v2 * (1 - bary_u - bary_v)``. Requires the mesh to have been
    constructed with a ``velocities`` array; returns a zero vector otherwise.

    Args:
        id: The mesh identifier
        face: The face (triangle) index
        bary_u: Barycentric weight of the face's first vertex
        bary_v: Barycentric weight of the face's second vertex

    Returns:
        The interpolated velocity, or a zero vector if the mesh has no velocities.

    Example:

        .. testcode::

            @wp.kernel
            def vel_at(mesh_id: wp.handle, out: wp.array[wp.vec3]):
                out[0] = wp.mesh_eval_velocity(mesh_id, 0, 0.25, 0.25)

            points = wp.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=wp.vec3)
            indices = wp.array([0,3,2, 0,2,1,  4,5,6, 4,6,7,  0,1,5, 0,5,4,
                                2,3,7, 2,7,6,  0,4,7, 0,7,3,  1,2,6, 1,6,5], dtype=wp.int32)
            velocities = wp.array(np.tile([0.0, 0.0, 1.0], (8, 1)), dtype=wp.vec3)
            mesh = wp.Mesh(points=points, indices=indices, velocities=velocities)

            out = wp.zeros(1, dtype=wp.vec3)
            wp.launch(vel_at, dim=1, inputs=[mesh.id], outputs=[out])
            print(out.numpy()[0])

        .. testoutput::

            [0. 0. 1.]""",
    export=False,
)


# Shared runnable example for the default float32 hash-grid query builtins. It builds a float32 grid,
# so it is attached only to the float32 registrations; the float16/float64 overloads omit it.
_HASH_GRID_QUERY_EXAMPLE = """

    Example:

        .. testcode::

            @wp.kernel
            def count_neighbors(grid_id: wp.uint64, pts: wp.array[wp.vec3], radius: wp.float32, out_count: wp.array[wp.int32]):
                i = wp.tid()
                p = pts[i]
                query = wp.hash_grid_query(grid_id, p, radius)
                index = int(0)
                n = int(0)
                while wp.hash_grid_query_next(query, index):
                    if wp.length(p - pts[index]) <= radius:
                        n += 1
                out_count[i] = n

            points = wp.array([[0,0,0],[0.1,0,0],[0.5,0,0],[2.0,0,0]], dtype=wp.vec3)
            grid = wp.HashGrid(dim_x=8, dim_y=8, dim_z=8)
            grid.build(points=points, radius=0.3)

            out_count = wp.zeros(4, dtype=wp.int32)
            wp.launch(count_neighbors, dim=4, inputs=[grid.id, points, 0.3], outputs=[out_count])
            print(out_count.numpy())

        .. testoutput::

            [2 2 1 1]"""


# Hash grid query builtins for all precisions (float16, float32, float64)
def _add_hash_grid_query_builtins(vec_type, scalar_type, query_type, precision_doc=""):
    """Register the ``hash_grid_query`` and ``hash_grid_query_next`` builtins for one coordinate precision.

    The full runnable example is attached only to the default ``float32`` overload; the ``float16``
    and ``float64`` overloads get concise, type-specific documentation that points back to it, so
    their generated reference entries don't display an example that builds a ``float32`` grid and
    calls the ``float32`` overload.
    """
    doc_suffix = f" ({precision_doc} precision)" if precision_doc else ""
    example = "" if precision_doc else _HASH_GRID_QUERY_EXAMPLE
    default_query_call = "``wp.hash_grid_query(id, wp.vec3(...), max_dist)``"
    query_call = f"``wp.hash_grid_query(id, wp.{vec_type.__name__}(...), max_dist)``"

    # Query.

    if precision_doc:
        body = (
            f"The ``{precision_doc}`` overload of :func:`hash_grid_query`. Behavior and usage match the\n"
            f"    {default_query_call} overload; see it for details and a usage example."
        )
    else:
        body = (
            "Returns a query that iterates over candidate neighbors of ``point``: every point in the grid\n"
            "    cells overlapped by the box from ``point - max_dist`` to ``point + max_dist``. These are\n"
            "    *candidates* — the grid does not test distance, so some are farther than ``max_dist``; filter\n"
            "    by actual distance yourself. Advance the query and read each candidate's index with\n"
            "    :func:`hash_grid_query_next`. ``point`` must be in the same coordinate space as the points the\n"
            "    grid was built from (see :class:`warp.HashGrid`)."
        )

    doc = f"""Construct a point query against a :class:`warp.HashGrid`{doc_suffix}.

    {body}

    Args:
        id: The :class:`warp.HashGrid` identifier
        point: The query point
        max_dist: The query radius

    Returns:
        A hash-grid query object to pass to :func:`hash_grid_query_next`.{example}"""

    grouped_doc = f"""Construct a point query against a :class:`warp.HashGrid`, restricted to one point group{doc_suffix}.

    {body}

    If the grid was built with groups, only points whose group id equals ``group`` are returned as
    candidates; any ``int32`` value is a valid group id. Omit the ``group`` argument to visit all
    groups, matching ungrouped behavior. Unlike grouped BVH queries, grouped hash-grid queries do
    not require a root lookup; pass the group id directly.

    Args:
        id: The :class:`warp.HashGrid` identifier
        point: The query point
        max_dist: The query radius
        group: Restrict candidates to points built with this group id

    Returns:
        A hash-grid query object to pass to :func:`hash_grid_query_next`."""

    add_builtin(
        "hash_grid_query",
        input_types={"id": uint64, "point": vec_type, "max_dist": scalar_type},
        value_type=query_type,
        group="Geometry",
        doc=doc,
        export=False,
        is_differentiable=False,
    )

    add_builtin(
        "hash_grid_query",
        input_types={"id": uint64, "point": vec_type, "max_dist": scalar_type, "group": int},
        value_type=query_type,
        group="Geometry",
        doc=grouped_doc,
        export=False,
        is_differentiable=False,
    )

    # Query next.

    if precision_doc:
        body = (
            f"The ``{precision_doc}`` overload of :func:`hash_grid_query_next`, taking the query returned by\n"
            f"    the {query_call} overload. Behavior and usage match the\n"
            f"    ``wp.hash_grid_query_next(query, index)`` overload on a query from the\n"
            f"    {default_query_call} overload; see that ``hash_grid_query_next`` overload for details and a\n"
            f"    usage example."
        )
    else:
        body = (
            "Writes the candidate's index to ``index`` and returns ``True``; returns ``False`` once no\n"
            "    candidates remain (``index`` is then left unchanged). The index refers to the points the grid\n"
            "    was built from, in their original order. Candidates share a nearby grid cell and may lie farther\n"
            "    than the query radius, so test the actual distance yourself (see :func:`hash_grid_query`).\n"
            "    Supports query objects returned by :func:`wp.hash_grid_query() <warp.hash_grid_query>` for all\n"
            "    coordinate precisions."
        )

    doc = f"""Advance a hash grid query to the next candidate neighbor and report whether one was found{doc_suffix}.

    {body}

    Args:
        query: The query to advance, from :func:`hash_grid_query`
        index: Output; receives the index of the current candidate neighbor

    Returns:
        ``True`` if another candidate was found (its index written to ``index``), ``False`` if the
        query is exhausted.{example}"""

    add_builtin(
        "hash_grid_query_next",
        input_types={"query": query_type, "index": int},
        value_type=builtins.bool,
        group="Geometry",
        doc=doc,
        export=False,
        is_differentiable=False,
    )


_add_hash_grid_query_builtins(vec3, float, hash_grid_query_type(float32))
_add_hash_grid_query_builtins(vec3h, float16, hash_grid_query_type(float16), "float16")
_add_hash_grid_query_builtins(vec3d, float64, hash_grid_query_type(float64), "float64")

add_builtin(
    "hash_grid_point_id",
    input_types={"id": uint64, "index": int},
    value_type=int,
    group="Geometry",
    doc="""Return the original point index stored at a given position in the :class:`warp.HashGrid`'s spatially-sorted order.

    The grid sorts its points by cell so that points sharing a cell are adjacent. Given a position
    ``index`` in that sorted order (typically the thread index), this returns the corresponding
    index into the original points array. Looking points up in this order makes neighboring threads
    access nearby points, improving memory locality.

    Args:
        id: The :class:`warp.HashGrid` identifier
        index: A position in the grid's sorted order, in ``[0, number_of_points)``

    Returns:
        The corresponding index into the original points array, or -1 if the
        :class:`warp.HashGrid` has not been built/reserved.

    Example:

        .. testcode::

            @wp.kernel
            def gather(grid_id: wp.handle, pts: wp.array[wp.vec3], out: wp.array[wp.vec3]):
                i = wp.tid()
                # visit points in the grid's cell-sorted order for memory locality;
                # hash_grid_point_id maps sorted position i -> the original point index
                out[i] = pts[wp.hash_grid_point_id(grid_id, i)]

            points = wp.array([[0,0,0],[0.1,0,0],[0.5,0,0],[2.0,0,0]], dtype=wp.vec3)
            grid = wp.HashGrid(dim_x=8, dim_y=8, dim_z=8)
            grid.build(points=points, radius=0.3)

            out = wp.zeros(4, dtype=wp.vec3)
            wp.launch(gather, dim=4, inputs=[grid.id, points], outputs=[out])
            # every point is visited exactly once, so the gather is a permutation of the input
            print(sorted(out.numpy().tolist()) == sorted(points.numpy().tolist()))

        .. testoutput::

            True""",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "intersect_tri_tri",
    input_types={"v0": vec3, "v1": vec3, "v2": vec3, "u0": vec3, "u1": vec3, "u2": vec3},
    value_type=int,
    group="Geometry",
    doc="""Test whether two triangles ``(v0, v1, v2)`` and ``(u0, u1, u2)`` intersect, using Möller's method.

    All six vertices must be in the same coordinate space. Coplanar triangles are handled (an
    overlap within their common plane counts as an intersection). This single-precision overload
    may return incorrect results in near-degenerate cases; use the
    ``wp.intersect_tri_tri(v0, v1, v2, u0, u1, u2)`` overload with ``vec3d`` vertices for greater
    robustness.

    Returns:
        ``1`` if the triangles intersect, ``0`` otherwise.

    Example:

        .. testcode::

            @wp.kernel
            def tri_tri(out: wp.array[wp.int32]):
                a0, a1, a2 = wp.vec3(0.0, 0.0, 0.0), wp.vec3(2.0, 0.0, 0.0), wp.vec3(0.0, 2.0, 0.0)
                b0, b1, b2 = wp.vec3(1.0, 1.0, -1.0), wp.vec3(1.0, 1.0, 1.0), wp.vec3(1.0, -1.0, 0.0)
                out[0] = wp.intersect_tri_tri(a0, a1, a2, b0, b1, b2)

            out = wp.zeros(1, dtype=wp.int32)
            wp.launch(tri_tri, dim=1, inputs=[out])
            print("intersect:", out.numpy()[0])

        .. testoutput::

            intersect: 1""",
    export=False,
    is_differentiable=False,
)


add_builtin(
    "intersect_tri_tri",
    input_types={"v0": vec3d, "v1": vec3d, "v2": vec3d, "u0": vec3d, "u1": vec3d, "u2": vec3d},
    value_type=int,
    group="Geometry",
    doc="""Test whether two triangles ``(v0, v1, v2)`` and ``(u0, u1, u2)`` intersect, using Möller's method.

    All six vertices must be in the same coordinate space. Coplanar triangles are handled (an
    overlap within their common plane counts as an intersection). This double-precision overload is
    more accurate than the ``wp.intersect_tri_tri(v0, v1, v2, u0, u1, u2)`` overload with ``vec3``
    vertices.

    Returns:
        ``1`` if the triangles intersect, ``0`` otherwise.

    Example:

        .. testcode::

            @wp.kernel
            def tri_tri(out: wp.array[wp.int32]):
                a0, a1, a2 = wp.vec3d(0.0, 0.0, 0.0), wp.vec3d(2.0, 0.0, 0.0), wp.vec3d(0.0, 2.0, 0.0)
                b0, b1, b2 = wp.vec3d(1.0, 1.0, -1.0), wp.vec3d(1.0, 1.0, 1.0), wp.vec3d(1.0, -1.0, 0.0)
                out[0] = wp.intersect_tri_tri(a0, a1, a2, b0, b1, b2)

            out = wp.zeros(1, dtype=wp.int32)
            wp.launch(tri_tri, dim=1, inputs=[out])
            print("intersect:", out.numpy()[0])

        .. testoutput::

            intersect: 1""",
    export=False,
    is_differentiable=False,
)


add_builtin(
    "mesh_get",
    input_types={"id": uint64},
    value_type=Mesh,
    is_differentiable=False,
    group="Geometry",
    doc="""Retrieve the :class:`warp.Mesh` object identified by ``id``.

    Example:

        .. testcode::

            @wp.kernel
            def first_face_vertex(mesh_id: wp.handle, out: wp.array[wp.vec3]):
                m = wp.mesh_get(mesh_id)
                # the returned struct exposes the mesh arrays (points, indices, velocities)
                out[0] = m.points[m.indices[0]]  # position of the first face's first vertex

            points = wp.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=wp.vec3)
            indices = wp.array([0,3,2, 0,2,1,  4,5,6, 4,6,7,  0,1,5, 0,5,4,
                                2,3,7, 2,7,6,  0,4,7, 0,7,3,  1,2,6, 1,6,5], dtype=wp.int32)
            mesh = wp.Mesh(points=points, indices=indices)

            out = wp.zeros(1, dtype=wp.vec3)
            wp.launch(first_face_vertex, dim=1, inputs=[mesh.id], outputs=[out])
            print(out.numpy()[0])

        .. testoutput::

            [0. 0. 0.]""",
    export=False,
)

add_builtin(
    "mesh_eval_face_normal",
    input_types={"id": uint64, "face": int},
    value_type=vec3,
    group="Geometry",
    doc="""Evaluate the unit normal of a face of the :class:`warp.Mesh`.

    Returns the face's geometric normal, ``normalize(cross(v1 - v0, v2 - v0))`` for the face's
    vertices ``v0``, ``v1``, ``v2``, in the mesh's local space. Orientation follows the face's
    winding order.

    Args:
        id: The mesh identifier
        face: The face (triangle) index

    Returns:
        The unit-length face normal, in the mesh's local space.

    Example:

        .. testcode::

            @wp.kernel
            def face0_normal(mesh_id: wp.handle, out: wp.array[wp.vec3]):
                out[0] = wp.mesh_eval_face_normal(mesh_id, 0)

            points = wp.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=wp.vec3)
            indices = wp.array([0,3,2, 0,2,1,  4,5,6, 4,6,7,  0,1,5, 0,5,4,
                                2,3,7, 2,7,6,  0,4,7, 0,7,3,  1,2,6, 1,6,5], dtype=wp.int32)
            mesh = wp.Mesh(points=points, indices=indices)

            out = wp.zeros(1, dtype=wp.vec3)
            wp.launch(face0_normal, dim=1, inputs=[mesh.id], outputs=[out])
            print(out.numpy()[0])

        .. testoutput::

            [ 0.  0. -1.]""",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "mesh_get_point",
    input_types={"id": uint64, "index": int},
    value_type=vec3,
    group="Geometry",
    doc="""Look up the position of a face's vertex in the :class:`warp.Mesh`.

    ``index`` is a *face-vertex index*: a position in the mesh's index buffer, in
    ``[0, 3 * number_of_faces)``, where positions ``3*f``, ``3*f + 1``, ``3*f + 2`` belong to face
    ``f``. Returns the position of the vertex referenced there, i.e. ``points[indices[index]]``, in
    the mesh's local space. Use :func:`mesh_get_index` to obtain that vertex index itself.

    Args:
        id: The mesh identifier
        index: A face-vertex index, in ``[0, 3 * number_of_faces)``

    Returns:
        The referenced vertex's position, in the mesh's local space.

    Example:

        .. testcode::

            @wp.kernel
            def slot0(mesh_id: wp.handle, out: wp.array[wp.vec3]):
                out[0] = wp.mesh_get_point(mesh_id, 0)

            points = wp.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=wp.vec3)
            indices = wp.array([0,3,2, 0,2,1,  4,5,6, 4,6,7,  0,1,5, 0,5,4,
                                2,3,7, 2,7,6,  0,4,7, 0,7,3,  1,2,6, 1,6,5], dtype=wp.int32)
            mesh = wp.Mesh(points=points, indices=indices)

            out = wp.zeros(1, dtype=wp.vec3)
            wp.launch(slot0, dim=1, inputs=[mesh.id], outputs=[out])
            print(out.numpy()[0])

        .. testoutput::

            [0. 0. 0.]""",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "mesh_get_velocity",
    input_types={"id": uint64, "index": int},
    value_type=vec3,
    group="Geometry",
    doc="""Look up the velocity of a face's vertex in the :class:`warp.Mesh`.

    Like :func:`mesh_get_point`, ``index`` is a *face-vertex index* in ``[0, 3 * number_of_faces)``;
    returns the velocity of the vertex referenced there, i.e. ``velocities[indices[index]]``.
    Requires the mesh to have been constructed with a ``velocities`` array; returns a zero vector
    otherwise.

    Args:
        id: The mesh identifier
        index: A face-vertex index, in ``[0, 3 * number_of_faces)``

    Returns:
        The referenced vertex's velocity, or a zero vector if the mesh has no velocities.

    Example:

        .. testcode::

            @wp.kernel
            def slot0(mesh_id: wp.handle, out: wp.array[wp.vec3]):
                out[0] = wp.mesh_get_velocity(mesh_id, 0)

            points = wp.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=wp.vec3)
            indices = wp.array([0,3,2, 0,2,1,  4,5,6, 4,6,7,  0,1,5, 0,5,4,
                                2,3,7, 2,7,6,  0,4,7, 0,7,3,  1,2,6, 1,6,5], dtype=wp.int32)
            velocities = wp.array(np.tile([0.0, 0.0, 1.0], (8, 1)), dtype=wp.vec3)
            mesh = wp.Mesh(points=points, indices=indices, velocities=velocities)

            out = wp.zeros(1, dtype=wp.vec3)
            wp.launch(slot0, dim=1, inputs=[mesh.id], outputs=[out])
            print(out.numpy()[0])

        .. testoutput::

            [0. 0. 1.]""",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "mesh_get_index",
    input_types={"id": uint64, "index": int},
    value_type=int,
    group="Geometry",
    doc="""Look up the vertex index stored at a face-vertex position in the :class:`warp.Mesh`'s index buffer.

    ``index`` is a *face-vertex index* in ``[0, 3 * number_of_faces)``; returns the vertex index it
    stores (``indices[index]``), which in turn indexes the mesh's points array.

    Args:
        id: The mesh identifier
        index: A face-vertex index, in ``[0, 3 * number_of_faces)``

    Returns:
        The vertex index stored at that position.

    Example:

        .. testcode::

            @wp.kernel
            def face0_verts(mesh_id: wp.handle, out: wp.array[wp.int32]):
                out[0] = wp.mesh_get_index(mesh_id, 0)
                out[1] = wp.mesh_get_index(mesh_id, 1)
                out[2] = wp.mesh_get_index(mesh_id, 2)

            points = wp.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=wp.vec3)
            indices = wp.array([0,3,2, 0,2,1,  4,5,6, 4,6,7,  0,1,5, 0,5,4,
                                2,3,7, 2,7,6,  0,4,7, 0,7,3,  1,2,6, 1,6,5], dtype=wp.int32)
            mesh = wp.Mesh(points=points, indices=indices)

            out = wp.zeros(3, dtype=wp.int32)
            wp.launch(face0_verts, dim=1, inputs=[mesh.id], outputs=[out])
            print(out.numpy())

        .. testoutput::

            [0 3 2]""",
    export=False,
    is_differentiable=False,
)


add_builtin(
    "closest_point_edge_edge",
    input_types={"p1": vec3, "q1": vec3, "p2": vec3, "q2": vec3, "epsilon": float},
    value_type=vec3,
    group="Geometry",
    doc="""Find the closest points between two edges (line segments) ``[p1, q1]`` and ``[p2, q2]``.

    All four endpoints must be in the same coordinate space.

    Args:
        p1: Start point of the first edge
        q1: End point of the first edge
        p2: Start point of the second edge
        q2: End point of the second edge
        epsilon: An edge whose squared length is ``<= epsilon`` is treated as a single point
            (degenerate); its barycentric weight is then returned as 0.

    Returns:
        A ``vec3`` ``(s, t, d)``: ``s`` in [0, 1] is the barycentric weight of the closest point on
        the first edge (the point is ``p1 + s * (q1 - p1)``), ``t`` in [0, 1] is the barycentric
        weight on the second edge (``p2 + t * (q2 - p2)``), and ``d`` is the distance between those
        two closest points.

    Example:

        .. testcode::

            @wp.kernel
            def edge_edge(out: wp.array[wp.vec3]):
                p1, q1 = wp.vec3(0.0, 0.0, 0.0), wp.vec3(1.0, 0.0, 0.0)
                p2, q2 = wp.vec3(0.5, 1.0, 1.0), wp.vec3(0.5, 1.0, -1.0)
                out[0] = wp.closest_point_edge_edge(p1, q1, p2, q2, 1.0e-6)

            out = wp.zeros(1, dtype=wp.vec3)
            wp.launch(edge_edge, dim=1, inputs=[out])
            s, t, d = out.numpy()[0]
            print(f"s={s:.1f} t={t:.1f} d={d:.1f}")

        .. testoutput::

            s=0.5 t=0.5 d=1.0""",
    export=False,
)

# ---------------------------------
# Ranges

add_builtin(
    "range",
    input_types={"end": int},
    value_type=range_t,
    group="Utility",
    export=False,
    hidden=True,
    is_differentiable=False,
)
add_builtin(
    "range",
    input_types={"start": int, "end": int},
    value_type=range_t,
    group="Utility",
    export=False,
    hidden=True,
    is_differentiable=False,
)
add_builtin(
    "range",
    input_types={"start": int, "end": int, "step": int},
    value_type=range_t,
    group="Utility",
    export=False,
    hidden=True,
    is_differentiable=False,
)

# ---------------------------------
# Iterators

add_builtin(
    "iter_next",
    input_types={"range": range_t},
    value_type=int,
    group="Utility",
    export=False,
    hidden=True,
    is_differentiable=False,
)
for query_type in (
    hash_grid_query_type(float16),
    hash_grid_query_type(float32),
    hash_grid_query_type(float64),
):
    add_builtin(
        "iter_next",
        input_types={"query": query_type},
        value_type=int,
        group="Utility",
        export=False,
        hidden=True,
        is_differentiable=False,
    )
# All mesh query kinds share the iterator protocol: concrete kind types resolve to
# this registration via their erased parent (see func_match_args), and the shared
# native iter_cmp() dispatches on mesh_query_aabb_t::kind at runtime.
add_builtin(
    "iter_next",
    input_types={"query": MeshQuery},
    value_type=int,
    group="Utility",
    export=False,
    hidden=True,
    is_differentiable=False,
)

add_builtin(
    "reversed",
    input_types={"range": range_t},
    value_type=range_t,
    native_func="iter_reverse",
    group="Utility",
    doc="""Create the range in reversed order.""",
    export=False,
    hidden=True,
    is_differentiable=False,
)

# ---------------------------------
# Volumes

_volume_supported_value_types = {
    int32,
    int64,
    uint32,
    float32,
    float64,
    vec3f,
    vec3d,
    vec4f,
    vec4d,
}


def _is_volume_type_supported(dtype):
    for value_type in _volume_supported_value_types:
        if types_equal(value_type, dtype):
            return True
    return False


def _check_volume_type_is_supported(dtype):
    if not _is_volume_type_supported(dtype):
        raise RuntimeError(f"unsupported volume type `{type_repr(dtype)}`")


def check_volume_value_grad_compatibility(dtype, grad_dtype):
    if type_is_vector(dtype):
        expected = matrix(shape=(type_size(dtype), 3), dtype=type_scalar_type(dtype))
    else:
        expected = vector(length=3, dtype=dtype)

    if not types_equal(grad_dtype, expected):
        raise RuntimeError(f"Incompatible gradient type, expected {type_repr(expected)}, got {type_repr(grad_dtype)}")


def volume_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return Any

    dtype = arg_values["dtype"]
    _check_volume_type_is_supported(dtype)

    return dtype


def volume_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    # We're in the codegen stage where we emit the code calling the built-in.
    # Further validate the given argument values if needed and map them
    # to the underlying C++ function's runtime and template params.

    dtype = args["dtype"]

    func_args = tuple(v for k, v in args.items() if k != "dtype")
    template_args = (dtype,)
    return (func_args, template_args)


add_builtin(
    "volume_sample",
    input_types={"id": uint64, "uvw": vec3, "sampling_mode": int, "dtype": Any},
    value_func=volume_value_func,
    export_func=lambda input_types: {k: v for k, v in input_types.items() if k != "dtype"},
    dispatch_func=volume_dispatch_func,
    export=False,
    group="Volumes",
    doc="""Sample the volume of type ``dtype`` given by ``id`` at the index-space point ``uvw``.

    ``uvw`` is expressed in index space (voxel coordinates) and may be fractional; convert a
    world-space position first with :func:`~warp.volume_world_to_index`. ``sampling_mode`` must be
    :attr:`warp.Volume.CLOSEST` or :attr:`warp.Volume.LINEAR`. ``CLOSEST`` rounds each coordinate to
    the nearest voxel. Currently, exact halfway cases are rounded away from zero. Use ``CLOSEST``
    for integer data; ``LINEAR`` performs trilinear interpolation for floating-point scalar and
    vector data.

    ``dtype`` must match the volume's stored value type.

    For floating-point scalar and vector data, ``LINEAR`` sampling is differentiable with respect to
    ``uvw`` away from integer voxel planes. The field is not generally differentiable at those
    planes. Currently, the derivative comes from the cell on the positive side, but callers should
    not rely on that behavior. The derivative is zero for ``CLOSEST``. Currently, gradients are not
    propagated to the stored voxel values. To read values held in a separate array, use
    :func:`~warp.volume_sample_index`. See
    :class:`warp.Volume` and the :ref:`Volume sampling <volume_sampling>` user-guide examples.

    Args:
        id: The ``id`` of a :class:`warp.Volume` to sample.
        uvw: Sampling location in index space (voxel coordinates); may be fractional.
        sampling_mode: :attr:`warp.Volume.CLOSEST` or :attr:`warp.Volume.LINEAR`; use ``CLOSEST`` for
            integer data.
        dtype: Value type stored by the volume. ``dtype`` must be one of ``int32``, ``int64``,
            ``uint32``, ``float32``, ``float64``, :class:`warp.vec3f`, :class:`warp.vec3d`,
            :class:`warp.vec4f`, or :class:`warp.vec4d`.

    Returns:
        The sampled value of type ``dtype``. Locations without a stored value use the volume's
        background value.

    Example:

        .. testcode::

            @wp.kernel
            def sample(vid: wp.handle, out: wp.array[wp.float32]):
                p = wp.volume_world_to_index(vid, wp.vec3(0.5, 0.0, 0.0))
                out[0] = wp.volume_sample(vid, p, wp.Volume.LINEAR, dtype=float)

            values = np.zeros((2, 2, 2), dtype=np.float32)
            values[1, :, :] = 1.0  # f(i, j, k) = i
            volume = wp.Volume.load_from_numpy(values, voxel_size=1.0, bg_value=0.0)
            out = wp.zeros(1, dtype=wp.float32)
            wp.launch(sample, dim=1, inputs=[volume.id], outputs=[out])
            print(round(float(out.numpy()[0]), 1))

        .. testoutput::

            0.5""",
)


def volume_sample_grad_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return Any

    dtype = arg_values["dtype"]
    _check_volume_type_is_supported(dtype)

    check_volume_value_grad_compatibility(dtype, arg_types["grad"])

    return dtype


def volume_sample_grad_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    # We're in the codegen stage where we emit the code calling the built-in.
    # Further validate the given argument values if needed and map them
    # to the underlying C++ function's runtime and template params.

    dtype = args["dtype"]

    func_args = tuple(v for k, v in args.items() if k != "dtype")
    template_args = (dtype,)
    return (func_args, template_args)


add_builtin(
    "volume_sample_grad",
    input_types={"id": uint64, "uvw": vec3, "sampling_mode": int, "grad": Any, "dtype": Any},
    value_func=volume_sample_grad_value_func,
    export_func=lambda input_types: {k: v for k, v in input_types.items() if k != "dtype"},
    dispatch_func=volume_sample_grad_dispatch_func,
    export=False,
    group="Volumes",
    doc="""Sample the volume of type ``dtype`` given by ``id`` and its spatial gradient at the
    index-space point ``uvw``.

    Behaves like :func:`~warp.volume_sample`, additionally writing the gradient of the sampled value
    with respect to the index-space coordinates ``uvw`` into ``grad``. For a scalar ``dtype``,
    ``grad`` is a length-three vector with the same scalar type. For a supported N-component vector
    type, ``grad`` is an N-by-3 Jacobian matrix with one row per value component.

    For floating-point scalar and vector data under :attr:`warp.Volume.LINEAR`, this is the gradient
    of the trilinear interpolant away from integer voxel planes. The interpolant is not generally
    differentiable at those planes. Currently, the gradient comes from the cell on the positive
    side, but callers should not rely on that behavior. Under :attr:`warp.Volume.CLOSEST` the
    gradient is zero; use ``CLOSEST`` for integer data. The gradient is with respect to index-space
    coordinates, not world space.

    Args:
        id: The ``id`` of a :class:`warp.Volume` to sample.
        uvw: Sampling location in index space (voxel coordinates); may be fractional.
        sampling_mode: :attr:`warp.Volume.CLOSEST` or :attr:`warp.Volume.LINEAR`; use ``CLOSEST`` for
            integer data.
        grad: Output gradient of the sampled value with respect to ``uvw`` (see above for its shape).
        dtype: Value type stored by the volume (see :func:`~warp.volume_sample`).

    Returns:
        The sampled value of type ``dtype``.

    Example:

        .. testcode::

            @wp.kernel
            def sample_grad(vid: wp.handle, out: wp.array[wp.float32]):
                grad = wp.vec3()
                out[0] = wp.volume_sample_grad(vid, wp.vec3(0.5, 0.0, 0.0), wp.Volume.LINEAR, grad, dtype=float)
                out[1] = grad[0]

            values = np.zeros((2, 2, 2), dtype=np.float32)
            values[1, :, :] = 1.0  # f(i, j, k) = i
            volume = wp.Volume.load_from_numpy(values, voxel_size=1.0, bg_value=0.0)
            out = wp.zeros(2, dtype=wp.float32)
            wp.launch(sample_grad, dim=1, inputs=[volume.id], outputs=[out])
            print(round(float(out.numpy()[0]), 1), round(float(out.numpy()[1]), 1))

        .. testoutput::

            0.5 1.0""",
)


def volume_lookup_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return Any

    dtype = arg_values["dtype"]
    _check_volume_type_is_supported(dtype)

    return dtype


def volume_lookup_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    # We're in the codegen stage where we emit the code calling the built-in.
    # Further validate the given argument values if needed and map them
    # to the underlying C++ function's runtime and template params.

    dtype = args["dtype"]

    func_args = tuple(v for k, v in args.items() if k != "dtype")
    template_args = (dtype,)
    return (func_args, template_args)


add_builtin(
    "volume_lookup",
    input_types={"id": uint64, "i": int, "j": int, "k": int, "dtype": Any},
    value_type=int,
    value_func=volume_lookup_value_func,
    export_func=lambda input_types: {k: v for k, v in input_types.items() if k != "dtype"},
    dispatch_func=volume_lookup_dispatch_func,
    export=False,
    group="Volumes",
    doc="""Return the value of type ``dtype`` stored at the voxel with integer index-space coordinates
    ``i``, ``j``, ``k``, without interpolation.

    ``dtype`` must match the volume's stored value type. This function is not differentiable; use
    :func:`~warp.volume_sample` for interpolated reads of floating-point scalar and vector data.

    Args:
        id: The ``id`` of a :class:`warp.Volume`.
        i: Voxel coordinate along the first index-space axis (may be negative).
        j: Voxel coordinate along the second index-space axis (may be negative).
        k: Voxel coordinate along the third index-space axis (may be negative).
        dtype: Value type stored by the volume (see :func:`~warp.volume_sample`).

    Returns:
        The resolved voxel value of type ``dtype``: the stored value, or the volume's background
        value when the location has no stored value.

    Example:

        .. testcode::

            @wp.kernel
            def lookup(vid: wp.handle, out: wp.array[wp.float32]):
                out[0] = wp.volume_lookup(vid, 1, 0, 0, dtype=float)

            values = np.zeros((2, 2, 2), dtype=np.float32)
            values[1, :, :] = 1.0  # f(i, j, k) = i
            volume = wp.Volume.load_from_numpy(values, voxel_size=1.0, bg_value=0.0)
            out = wp.zeros(1, dtype=wp.float32)
            wp.launch(lookup, dim=1, inputs=[volume.id], outputs=[out])
            print(round(float(out.numpy()[0]), 1))

        .. testoutput::

            1.0""",
    is_differentiable=False,
)


def volume_store_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return None

    dtype = arg_types["value"]
    _check_volume_type_is_supported(dtype)

    return None


add_builtin(
    "volume_store",
    value_func=volume_store_value_func,
    input_types={"id": uint64, "i": int, "j": int, "k": int, "value": Any},
    export=False,
    group="Volumes",
    doc="""Store ``value`` at the voxel with integer index-space coordinates ``i``, ``j``, ``k``.

    ``value`` must match the volume's stored value type, and the coordinate must have leaf-level
    storage. Allocate leaf topology with :meth:`warp.Volume.allocate_by_tiles` before storing.
    The call does not allocate storage or activate voxels. This function is not differentiable.

    Args:
        id: The ``id`` of a :class:`warp.Volume` to modify.
        i: Voxel coordinate along the first index-space axis.
        j: Voxel coordinate along the second index-space axis.
        k: Voxel coordinate along the third index-space axis.
        value: Value to write; its type must match the volume's stored type.

    Example:

        .. testcode::

            @wp.kernel
            def store(vid: wp.handle):
                wp.volume_store(vid, 1, 2, 3, 4.0)

            @wp.kernel
            def lookup(vid: wp.handle, out: wp.array[wp.float32]):
                out[0] = wp.volume_lookup(vid, 1, 2, 3, dtype=float)

            volume = wp.Volume.load_from_numpy(np.zeros((2, 2, 2), dtype=np.float32), voxel_size=1.0, bg_value=0.0)
            out = wp.zeros(1, dtype=wp.float32)
            wp.launch(store, dim=1, inputs=[volume.id])
            wp.launch(lookup, dim=1, inputs=[volume.id], outputs=[out])
            print(round(float(out.numpy()[0]), 1))

        .. testoutput::

            4.0""",
    is_differentiable=False,
)

add_builtin(
    "volume_sample_f",
    input_types={"id": uint64, "uvw": vec3, "sampling_mode": int},
    value_type=float,
    group="Volumes",
    doc="""Sample the :class:`warp.float32` volume given by ``id`` at the index-space point ``uvw``.

    ``uvw`` is in index space (voxel coordinates) and may be fractional; ``sampling_mode`` must be
    :attr:`warp.Volume.CLOSEST` or :attr:`warp.Volume.LINEAR`. Sampling uses the resolved volume
    value (see :func:`~warp.volume_sample`). ``id`` must identify a ``float32`` volume. In kernels,
    ``volume_sample_f()`` is equivalent to :func:`~warp.volume_sample` with ``dtype=float``, which
    documents the coordinate-frame, value-resolution, boundary, and differentiability behavior.

    Returns:
        The sampled :class:`warp.float32` value.

    See :func:`~warp.volume_sample` for a usage example.""",
)

add_builtin(
    "volume_sample_grad_f",
    input_types={"id": uint64, "uvw": vec3, "sampling_mode": int, "grad": vec3},
    value_type=float,
    group="Volumes",
    doc="""Sample the :class:`warp.float32` volume given by ``id`` and its gradient at the
    index-space point ``uvw``.

    ``grad`` receives the gradient of the sampled value with respect to the index-space coordinates
    ``uvw`` (a :class:`warp.vec3`, zero for :attr:`warp.Volume.CLOSEST`). In kernels,
    ``volume_sample_grad_f()`` is equivalent to :func:`~warp.volume_sample_grad` with ``dtype=float``.

    Returns:
        The sampled :class:`warp.float32` value.

    See :func:`~warp.volume_sample_grad` for a usage example.""",
)

add_builtin(
    "volume_lookup_f",
    input_types={"id": uint64, "i": int, "j": int, "k": int},
    value_type=float,
    group="Volumes",
    doc="""Return the :class:`warp.float32` value of the voxel at integer index-space coordinates
    ``i``, ``j``, ``k``, without interpolation.

    ``id`` must identify a ``float32`` volume. This function is not differentiable. In kernels,
    ``volume_lookup_f()`` is equivalent to :func:`~warp.volume_lookup` with ``dtype=float``.

    See :func:`~warp.volume_lookup` for shared behavior and a usage example.

    Returns:
        The resolved :class:`warp.float32` voxel value.""",
    is_differentiable=False,
)

add_builtin(
    "volume_store_f",
    input_types={"id": uint64, "i": int, "j": int, "k": int, "value": float},
    group="Volumes",
    doc="""Store the :class:`warp.float32` ``value`` at the voxel with integer index-space coordinates
    ``i``, ``j``, ``k``.

    ``id`` must identify a ``float32`` volume, and the coordinate must have leaf-level storage.
    The call does not allocate storage or activate voxels. See :func:`~warp.volume_store`.
    This function is not differentiable.

    See :func:`~warp.volume_store` for a usage example.""",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "volume_sample_v",
    input_types={"id": uint64, "uvw": vec3, "sampling_mode": int},
    value_type=vec3,
    group="Volumes",
    doc="""Sample the vector (:class:`warp.vec3f`) volume given by ``id`` at the index-space point ``uvw``.

    ``uvw`` is in index space (voxel coordinates) and may be fractional; ``sampling_mode`` must be
    :attr:`warp.Volume.CLOSEST` or :attr:`warp.Volume.LINEAR` and is applied per component. Sampling
    uses the resolved volume value (see :func:`~warp.volume_sample`). ``id`` must identify a
    ``vec3f`` volume. In kernels, ``volume_sample_v()`` is equivalent to
    :func:`~warp.volume_sample` with ``dtype=warp.vec3f``.

    Returns:
        The sampled :class:`warp.vec3f` value.

    See :func:`~warp.volume_sample` for a usage example.""",
)

add_builtin(
    "volume_lookup_v",
    input_types={"id": uint64, "i": int, "j": int, "k": int},
    value_type=vec3,
    group="Volumes",
    doc="""Return the :class:`warp.vec3f` value of the voxel at integer index-space coordinates ``i``,
    ``j``, ``k``, without interpolation.

    ``id`` must identify a ``vec3f`` volume. This function is not differentiable. In kernels,
    ``volume_lookup_v()`` is equivalent to :func:`~warp.volume_lookup` with ``dtype=warp.vec3f``.

    See :func:`~warp.volume_lookup` for shared behavior and a usage example.

    Returns:
        The resolved :class:`warp.vec3f` voxel value.""",
    is_differentiable=False,
)

add_builtin(
    "volume_store_v",
    input_types={"id": uint64, "i": int, "j": int, "k": int, "value": vec3},
    group="Volumes",
    doc="""Store the :class:`warp.vec3f` ``value`` at the voxel with integer index-space coordinates
    ``i``, ``j``, ``k``.

    ``id`` must identify a ``vec3f`` volume, and the coordinate must have leaf-level storage.
    The call does not allocate storage or activate voxels. See :func:`~warp.volume_store`.
    This function is not differentiable.

    See :func:`~warp.volume_store` for a usage example.""",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "volume_sample_i",
    input_types={"id": uint64, "uvw": vec3},
    value_type=int,
    group="Volumes",
    doc="""Sample the :class:`warp.int32` volume given by ``id`` at the index-space point ``uvw``.

    Integer volumes only support nearest-voxel sampling, so there is no ``sampling_mode`` argument
    (:attr:`warp.Volume.CLOSEST` is always used). This function is not differentiable. ``uvw`` is
    in index space (voxel coordinates) and may be fractional; it is rounded to the nearest voxel.
    Currently, exact halfway cases are rounded away from zero. Sampling uses the resolved volume
    value (see :func:`~warp.volume_sample`). ``id`` must identify an ``int32`` volume.

    Returns:
        The sampled :class:`warp.int32` value.

    See :func:`~warp.volume_sample` for a usage example.""",
    is_differentiable=False,
)

add_builtin(
    "volume_lookup_i",
    input_types={"id": uint64, "i": int, "j": int, "k": int},
    value_type=int,
    group="Volumes",
    doc="""Return the :class:`warp.int32` value of the voxel at integer index-space coordinates ``i``,
    ``j``, ``k``, without interpolation.

    ``id`` must identify an ``int32`` volume. This function is not differentiable. In kernels,
    ``volume_lookup_i()`` is equivalent to :func:`~warp.volume_lookup` with ``dtype=warp.int32``.

    See :func:`~warp.volume_lookup` for shared behavior and a usage example.

    Returns:
        The resolved :class:`warp.int32` voxel value.""",
    is_differentiable=False,
)

add_builtin(
    "volume_store_i",
    input_types={"id": uint64, "i": int, "j": int, "k": int, "value": int},
    group="Volumes",
    doc="""Store the :class:`warp.int32` ``value`` at the voxel with integer index-space coordinates
    ``i``, ``j``, ``k``.

    ``id`` must identify an ``int32`` volume, and the coordinate must have leaf-level storage.
    The call does not allocate storage or activate voxels. See :func:`~warp.volume_store`.
    This function is not differentiable.

    See :func:`~warp.volume_store` for a usage example.""",
    export=False,
    is_differentiable=False,
)


def volume_sample_index_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return Any

    dtype = arg_types["voxel_data"].dtype

    _check_volume_type_is_supported(dtype)

    if not types_equal(dtype, arg_types["background"]):
        raise RuntimeError("the `voxel_data` array and the `background` value must have the same dtype")

    return dtype


add_builtin(
    "volume_sample_index",
    input_types={"id": uint64, "uvw": vec3, "sampling_mode": int, "voxel_data": array(dtype=Any), "background": Any},
    value_func=volume_sample_index_value_func,
    export=False,
    group="Volumes",
    doc="""Sample the volume given by ``id`` at the index-space point ``uvw``, reading voxel values from
    a separate ``voxel_data`` array.

    Each indexable voxel maps to a zero-based element of ``voxel_data``. ``background`` is used when
    a sampled location has no indexable voxel. This lets several fields share one topology. See
    :meth:`warp.Volume.allocate_by_voxels` and :func:`~warp.volume_lookup_index`.

    ``uvw`` is in index space (voxel coordinates) and may be fractional. Sampling modes and boundary
    conventions match :func:`~warp.volume_sample`; use ``CLOSEST`` for integer data. For
    floating-point scalar and vector data, ``LINEAR`` is differentiable with respect to ``uvw``,
    ``voxel_data``, and ``background``. See the
    :ref:`Volume sampling <volume_sampling>` user-guide examples.

    Args:
        id: The ``id`` of a :class:`warp.Volume` providing the topology and voxel indices.
        uvw: Sampling location in index space (voxel coordinates); may be fractional.
        sampling_mode: :attr:`warp.Volume.CLOSEST` or :attr:`warp.Volume.LINEAR`; use ``CLOSEST`` for
            integer data.
        voxel_data: Per-voxel values indexed by each voxel's linear index. The array must provide at
            least :func:`~warp.volume_voxel_count` entries; use
            :meth:`warp.Volume.get_voxel_count` when allocating it from Python. Its dtype must match
            ``background``.
        background: Value used when a sampled location has no indexable voxel; its dtype must match
            ``voxel_data``.

    Returns:
        The sampled value, of the same dtype as ``voxel_data``.

    Example:

        .. testcode::

            @wp.kernel
            def fill(vid: wp.handle, d: wp.array[wp.float32]):
                i, j, k = wp.tid()
                idx = wp.volume_lookup_index(vid, i, j, k)
                if idx >= 0:
                    d[idx] = wp.float32(i) * 10.0

            @wp.kernel
            def sample(vid: wp.handle, d: wp.array[wp.float32], out: wp.array[wp.float32]):
                out[0] = wp.volume_sample_index(vid, wp.vec3(0.5, 0.0, 0.0), wp.Volume.LINEAR, d, 0.0)

            voxels = wp.array([[0, 0, 0], [1, 0, 0]], dtype=wp.vec3i)
            volume = wp.Volume.allocate_by_voxels(voxels, voxel_size=1.0)
            data = wp.zeros(volume.get_voxel_count(), dtype=wp.float32)
            out = wp.zeros(1, dtype=wp.float32)
            wp.launch(fill, dim=(2, 1, 1), inputs=[volume.id, data])
            wp.launch(sample, dim=1, inputs=[volume.id, data], outputs=[out])
            print(round(float(out.numpy()[0]), 1))

        .. testoutput::

            5.0""",
)


def volume_sample_grad_index_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return Any

    dtype = arg_types["voxel_data"].dtype

    _check_volume_type_is_supported(dtype)

    if not types_equal(dtype, arg_types["background"]):
        raise RuntimeError("the `voxel_data` array and the `background` value must have the same dtype")

    check_volume_value_grad_compatibility(dtype, arg_types["grad"])

    return dtype


add_builtin(
    "volume_sample_grad_index",
    input_types={
        "id": uint64,
        "uvw": vec3,
        "sampling_mode": int,
        "voxel_data": array(dtype=Any),
        "background": Any,
        "grad": Any,
    },
    value_func=volume_sample_grad_index_value_func,
    export=False,
    group="Volumes",
    doc="""Sample the volume given by ``id`` and its spatial gradient at the index-space point ``uvw``,
    reading voxel values from a separate ``voxel_data`` array.

    Like :func:`~warp.volume_sample_index`, but also writes the gradient of the sampled value with
    respect to the index-space coordinates ``uvw`` into ``grad``. For scalar data, ``grad`` is a
    length-three vector with the same scalar type. For a supported N-component vector type, ``grad``
    is an N-by-3 Jacobian matrix with one row per value component.

    For floating-point scalar and vector data under :attr:`warp.Volume.LINEAR`, the function is
    differentiable with respect to ``uvw``, ``voxel_data``, and ``background`` away from integer
    voxel planes. The field is not generally differentiable at those planes. Currently, the
    gradient and reverse-mode derivative with respect to ``uvw`` come from the cell on the positive
    side, but callers should not rely on that behavior. Under :attr:`warp.Volume.CLOSEST`, ``grad``
    and the derivative with respect to ``uvw`` are zero; use ``CLOSEST`` for integer data.

    Args:
        id: The ``id`` of a :class:`warp.Volume` providing the topology and voxel indices.
        uvw: Sampling location in index space (voxel coordinates); may be fractional.
        sampling_mode: :attr:`warp.Volume.CLOSEST` or :attr:`warp.Volume.LINEAR`; use ``CLOSEST`` for
            integer data.
        voxel_data: Per-voxel values indexed by each voxel's linear index; shares the dtype of
            ``background``. See :func:`~warp.volume_sample_index` for sizing requirements.
        background: Value used when a sampled location has no indexable voxel; its dtype must match
            ``voxel_data``.
        grad: Output gradient of the sampled value with respect to ``uvw``.

    Returns:
        The sampled value, of the same dtype as ``voxel_data``.

    Example:

        .. testcode::

            @wp.kernel
            def fill(vid: wp.handle, d: wp.array[wp.float32]):
                i, j, k = wp.tid()
                idx = wp.volume_lookup_index(vid, i, j, k)
                if idx >= 0:
                    d[idx] = wp.float32(i) * 10.0

            @wp.kernel
            def sample_grad(vid: wp.handle, d: wp.array[wp.float32], out: wp.array[wp.float32]):
                grad = wp.vec3()
                out[0] = wp.volume_sample_grad_index(vid, wp.vec3(0.5, 0.0, 0.0), wp.Volume.LINEAR, d, 0.0, grad)
                out[1] = grad[0]

            voxels = wp.array([[0, 0, 0], [1, 0, 0]], dtype=wp.vec3i)
            volume = wp.Volume.allocate_by_voxels(voxels, voxel_size=1.0)
            data = wp.zeros(volume.get_voxel_count(), dtype=wp.float32)
            out = wp.zeros(2, dtype=wp.float32)
            wp.launch(fill, dim=(2, 1, 1), inputs=[volume.id, data])
            wp.launch(sample_grad, dim=1, inputs=[volume.id, data], outputs=[out])
            print(round(float(out.numpy()[0]), 1), round(float(out.numpy()[1]), 1))

        .. testoutput::

            5.0 10.0""",
)

add_builtin(
    "volume_lookup_index",
    input_types={"id": uint64, "i": int, "j": int, "k": int},
    value_type=int32,
    group="Volumes",
    doc="""Return the linear index associated with integer index-space coordinates ``i``, ``j``, ``k``.

    This function is not differentiable.

    Args:
        id: The ``id`` of a :class:`warp.Volume`.
        i: Voxel coordinate along the first index-space axis.
        j: Voxel coordinate along the second index-space axis.
        k: Voxel coordinate along the third index-space axis.

    Returns:
        The voxel's linear index in ``[0, volume_voxel_count(id))``, or ``-1`` when the coordinate
        is not indexable. Guard against ``-1`` before gathering from a per-voxel array.

    Example:

        .. testcode::

            @wp.kernel
            def lookup_index(vid: wp.handle, out: wp.array[wp.int32]):
                out[0] = wp.volume_lookup_index(vid, 1, 0, 0)

            voxels = wp.array([[0, 0, 0], [1, 0, 0]], dtype=wp.vec3i)
            volume = wp.Volume.allocate_by_voxels(voxels, voxel_size=1.0)
            out = wp.zeros(1, dtype=wp.int32)
            wp.launch(lookup_index, dim=1, inputs=[volume.id], outputs=[out])
            print(int(out.numpy()[0]))

        .. testoutput::

            1""",
    is_differentiable=False,
)

add_builtin(
    "volume_voxel_count",
    input_types={"id": uint64},
    value_type=int32,
    group="Volumes",
    doc="""Return the number of indexable voxels in the volume given by ``id``.

    :func:`~warp.volume_voxel_count` and :func:`~warp.volume_lookup_index` support volumes with at
    most ``2**31 - 1`` indexable voxels. This function is not differentiable.

    Args:
        id: The ``id`` of a :class:`warp.Volume`.

    Returns:
        The number of indexable voxels. This is the required size of a per-voxel ``voxel_data``
        array (as used by :func:`~warp.volume_sample_index`) and the exclusive upper bound of
        indices returned by :func:`~warp.volume_lookup_index`.

    Example:

        .. testcode::

            @wp.kernel
            def count(vid: wp.handle, out: wp.array[wp.int32]):
                out[0] = wp.volume_voxel_count(vid)

            voxels = wp.array([[0, 0, 0], [1, 0, 0]], dtype=wp.vec3i)
            volume = wp.Volume.allocate_by_voxels(voxels, voxel_size=1.0)
            out = wp.zeros(1, dtype=wp.int32)
            wp.launch(count, dim=1, inputs=[volume.id], outputs=[out])
            print(int(out.numpy()[0]))

        .. testoutput::

            2""",
    is_differentiable=False,
)

add_builtin(
    "volume_index_to_world",
    input_types={"id": uint64, "uvw": vec3},
    value_type=vec3,
    group="Volumes",
    doc="""Transform the point ``uvw`` from the volume's index space (voxel coordinates) to world space
    using the volume's affine index-to-world transform.

    Applies the full affine map, including translation. For direction vectors, use
    :func:`~warp.volume_index_to_world_dir` instead.

    Args:
        id: The ``id`` of a :class:`warp.Volume`.
        uvw: Point in index space.

    Returns:
        The transformed point in world space with ``float32`` precision.

    Example:

        .. testcode::

            @wp.kernel
            def to_world(vid: wp.handle, out: wp.array[wp.vec3]):
                out[0] = wp.volume_index_to_world(vid, wp.vec3(2.0, 0.0, 0.0))

            volume = wp.Volume.load_from_numpy(
                np.zeros((2, 2, 2), dtype=np.float32), min_world=(1.0, 2.0, 3.0), voxel_size=0.5, bg_value=0.0
            )
            out = wp.zeros(1, dtype=wp.vec3)
            wp.launch(to_world, dim=1, inputs=[volume.id], outputs=[out])
            p = out.numpy()[0]
            print(round(float(p[0]), 1), round(float(p[1]), 1), round(float(p[2]), 1))

        .. testoutput::

            2.0 2.0 3.0""",
)
add_builtin(
    "volume_world_to_index",
    input_types={"id": uint64, "xyz": vec3},
    value_type=vec3,
    group="Volumes",
    doc="""Transform the point ``xyz`` from world space to the volume's index space (voxel coordinates)
    using the inverse of the volume's affine index-to-world transform.

    Applies the full affine map, including translation; the result may be passed as the ``uvw``
    argument of the volume sampling built-ins such as :func:`~warp.volume_sample`. For direction
    vectors, use :func:`~warp.volume_world_to_index_dir` instead.

    Args:
        id: The ``id`` of a :class:`warp.Volume`.
        xyz: Point in world space.

    Returns:
        The transformed point in index space with ``float32`` precision.

    See :func:`~warp.volume_index_to_world` for a usage example.""",
)
add_builtin(
    "volume_index_to_world_dir",
    input_types={"id": uint64, "uvw": vec3},
    value_type=vec3,
    group="Volumes",
    doc="""Transform the direction ``uvw`` from the volume's index space to world space using the linear
    part of the volume's affine transform.

    For positions, use :func:`~warp.volume_index_to_world` instead.

    Args:
        id: The ``id`` of a :class:`warp.Volume`.
        uvw: Direction in index space.

    Returns:
        The transformed direction in world space with ``float32`` precision. Translation is not
        applied, and the vector is not renormalized, so a scaling transform changes its length.

    See :func:`~warp.volume_index_to_world` for a usage example.""",
)
add_builtin(
    "volume_world_to_index_dir",
    input_types={"id": uint64, "xyz": vec3},
    value_type=vec3,
    group="Volumes",
    doc="""Transform the direction ``xyz`` from world space to the volume's index space using the linear
    part of the volume's affine transform.

    For positions, use :func:`~warp.volume_world_to_index` instead.

    Args:
        id: The ``id`` of a :class:`warp.Volume`.
        xyz: Direction in world space.

    Returns:
        The transformed direction in index space with ``float32`` precision. Translation is not
        applied, and the vector is not renormalized.

    See :func:`~warp.volume_index_to_world` for a usage example.""",
)

# fp64 overloads for volume transform functions
add_builtin(
    "volume_index_to_world",
    input_types={"id": uint64, "uvw": vec3d},
    value_type=vec3d,
    group="Volumes",
    doc="""Transform the point ``uvw`` from the volume's index space (voxel coordinates) to world space
    using the volume's affine index-to-world transform (float64 precision).

    The ``float64`` overload of :func:`~warp.volume_index_to_world`. Behavior and usage match the
    ``wp.volume_index_to_world(id, wp.vec3(...))`` overload; see it for details and a usage
    example.""",
)
add_builtin(
    "volume_world_to_index",
    input_types={"id": uint64, "xyz": vec3d},
    value_type=vec3d,
    group="Volumes",
    doc="""Transform the point ``xyz`` from world space to the volume's index space (voxel coordinates)
    using the inverse of the volume's affine index-to-world transform (float64 precision).

    The ``float64`` overload of :func:`~warp.volume_world_to_index`. Behavior and usage match the
    ``wp.volume_world_to_index(id, wp.vec3(...))`` overload; see it for details.""",
)
add_builtin(
    "volume_index_to_world_dir",
    input_types={"id": uint64, "uvw": vec3d},
    value_type=vec3d,
    group="Volumes",
    doc="""Transform the direction ``uvw`` from the volume's index space to world space using the linear
    part of the volume's affine transform (float64 precision).

    The ``float64`` overload of :func:`~warp.volume_index_to_world_dir`. Behavior and usage
    match the ``wp.volume_index_to_world_dir(id, wp.vec3(...))`` overload; see it for details.""",
)
add_builtin(
    "volume_world_to_index_dir",
    input_types={"id": uint64, "xyz": vec3d},
    value_type=vec3d,
    group="Volumes",
    doc="""Transform the direction ``xyz`` from world space to the volume's index space using the linear
    part of the volume's affine transform (float64 precision).

    The ``float64`` overload of :func:`~warp.volume_world_to_index_dir`. Behavior and usage
    match the ``wp.volume_world_to_index_dir(id, wp.vec3(...))`` overload; see it for details.""",
)


# ---------------------------------
# Textures

_texture_supported_types = {float, vec2f, vec4f}


def _is_texture_type_supported(dtype):
    return dtype in _texture_supported_types


def _check_texture_type_is_supported(dtype):
    if not _is_texture_type_supported(dtype):
        raise RuntimeError(f"unsupported texture type `{type_repr(dtype)}`. Supported types: float, vec2f, vec4f")


def texture_sample_1d_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return Any

    dtype = arg_values["dtype"]
    _check_texture_type_is_supported(dtype)

    return dtype


def texture_sample_1d_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    dtype = args["dtype"]

    func_args = tuple(v for k, v in args.items() if k != "dtype")
    template_args = (dtype,)
    return (func_args, template_args)


# texture_sample for 1D textures with scalar coordinate
add_builtin(
    "texture_sample",
    input_types={"tex": Texture1D, "u": float, "dtype": Any, "lod": float},
    defaults={"lod": -1.0},
    value_func=texture_sample_1d_value_func,
    export_func=lambda input_types: {k: v for k, v in input_types.items() if k != "dtype"},
    dispatch_func=texture_sample_1d_dispatch_func,
    export=False,
    group="Textures",
    doc="""Sample the 1D texture at the given U coordinate.

    .. admonition:: Experimental

        The texture API is experimental and subject to change. See :class:`warp.Texture`.

    Args:
        tex: The 1D texture to sample.
        u: U coordinate. With ``normalized_coords=True``, texel ``i`` at a mip level of width
            ``level_width`` is centered at ``(i + 0.5) / level_width``. With
            ``normalized_coords=False``, texel ``i`` of a single-level texture is centered at
            ``i + 0.5``. Mipmapped textures should use normalized coordinates. Unnormalized
            coordinates for mipmapped textures are currently accepted only on the CPU backend and
            may be unsupported in a future release. Coordinates and filtering footprints beyond the
            texture are handled by its address mode.
        dtype: The return type, which selects how many channels are read: ``float`` (1 channel),
            :class:`warp.vec2f` (2), or :class:`warp.vec4f` (4). Use the type matching the texture's
            :attr:`~warp.Texture.num_channels`.
        lod: Mipmap level-of-detail as a float. The default selects mip level 0. Currently, any
            negative value also selects mip level 0. Nonnegative values are clamped to the
            texture's available mip-level range. Fractional values blend between neighbouring mip
            levels when ``mip_filter_mode`` is
            :attr:`warp.TextureFilterMode.LINEAR`; the coordinate is evaluated independently at
            each level used in the blend. Ignored for textures created with a single mip level.
            The ``lod`` adjoint is nonzero only for mipmapped textures with
            ``mip_filter_mode=TextureFilterMode.LINEAR`` and an unclamped, nonnegative LOD. At an
            unclamped integer LOD, the mip-blend derivative may differ on either side. Warp uses
            the derivative toward increasing LOD values. The LOD gradient is zero when the LOD is
            clamped.

    Returns:
        The sampled value of the specified ``dtype``. The backends normalize unsigned 8- and 16-bit
        integer data to ``[0, 1]`` and signed 8- and 16-bit integer data to ``[-1, 1]``.
        Signed and unsigned 32-bit integer data is converted numerically to ``float32`` without
        normalization and requires closest filtering within and between mip levels. Integers
        outside ``[-2**24, 2**24]`` may round during conversion. Floating-point texture data is
        returned as ``float32`` channel values without normalization.

    The filtering mode (:class:`warp.TextureFilterMode`) and the addressing of out-of-range
    coordinates (:class:`warp.TextureAddressMode`) are those set when the texture was created; see
    :class:`warp.Texture`. Currently, CUDA textures with unnormalized coordinates support only
    ``CLAMP`` and ``BORDER`` address modes. Use normalized coordinates with ``WRAP`` or ``MIRROR``.

    The backward pass propagates gradients to the sampling coordinates wherever the sample
    is locally linear. At interpolation-cell and address-mode boundaries the mathematical
    derivative is not unique, so Warp follows the branch selected by the forward sampler.
    With :attr:`warp.TextureFilterMode.CLOSEST` filtering the sampled value is piecewise
    constant in the coordinates, so coordinate gradients are zero. Gradients are not
    propagated to the texture data itself.

    Example:

        .. testcode::

            @wp.kernel
            def sample(t1: wp.Texture1D, t2: wp.Texture2D, t3: wp.Texture3D, out: wp.array[wp.float32]):
                out[0] = wp.texture_sample(t1, 1.0, dtype=float)                    # halfway between texels 0 and 1
                out[1] = wp.texture_sample(t2, wp.vec2(1.5, 0.5), dtype=float)      # texel (col 1, row 0)
                out[2] = wp.texture_sample(t3, wp.vec3(1.5, 0.5, 0.5), dtype=float) # texel (col 1, row 0, slice 0)

            data_1d = np.array([0.0, 10.0, 20.0, 30.0], dtype=np.float32)
            tex_1d = wp.Texture1D(data_1d, filter_mode=wp.TextureFilterMode.LINEAR, normalized_coords=False)

            data_2d = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
            tex_2d = wp.Texture2D(data_2d, filter_mode=wp.TextureFilterMode.CLOSEST, normalized_coords=False)

            data_3d = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
            tex_3d = wp.Texture3D(data_3d, filter_mode=wp.TextureFilterMode.CLOSEST, normalized_coords=False)

            out = wp.zeros(3, dtype=wp.float32)
            wp.launch(sample, dim=1, inputs=[tex_1d, tex_2d, tex_3d], outputs=[out])
            r = out.numpy()
            print(round(float(r[0]), 1), round(float(r[1]), 1), round(float(r[2]), 1))

        .. testoutput::

            5.0 1.0 1.0""",
    is_differentiable=True,
)


def texture_sample_2d_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return Any

    dtype = arg_values["dtype"]
    _check_texture_type_is_supported(dtype)

    return dtype


def texture_sample_2d_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    dtype = args["dtype"]

    func_args = tuple(v for k, v in args.items() if k != "dtype")
    template_args = (dtype,)
    return (func_args, template_args)


# texture_sample for 2D textures with vec2 coordinates
add_builtin(
    "texture_sample",
    input_types={"tex": Texture2D, "uv": vec2f, "dtype": Any, "lod": float},
    defaults={"lod": -1.0},
    value_func=texture_sample_2d_value_func,
    export_func=lambda input_types: {k: v for k, v in input_types.items() if k != "dtype"},
    dispatch_func=texture_sample_2d_dispatch_func,
    export=False,
    group="Textures",
    doc="""Sample the 2D texture at the given UV coordinates.

    .. admonition:: Experimental

        The texture API is experimental and subject to change. See :class:`warp.Texture`.

    Args:
        tex: The 2D texture to sample.
        uv: UV coordinates as a :class:`warp.vec2f`. With ``normalized_coords=True``, texel
            ``(i, j)`` at a mip level of size ``(level_width, level_height)`` is centered at
            ``((i + 0.5) / level_width, (j + 0.5) / level_height)``. With
            ``normalized_coords=False``, texel ``(i, j)`` of a single-level texture is centered at
            ``(i + 0.5, j + 0.5)``. Mipmapped textures should use normalized coordinates.
            Unnormalized coordinates for mipmapped textures are currently accepted only on the CPU
            backend and may be unsupported in a future release. Coordinates and filtering
            footprints beyond the texture are handled by its per-axis address modes.
        dtype: The return type, which selects how many channels are read: ``float`` (1 channel),
            :class:`warp.vec2f` (2), or :class:`warp.vec4f` (4). Use the type matching the texture's
            :attr:`~warp.Texture.num_channels`.
        lod: Mipmap level-of-detail as a float. The default selects mip level 0. Currently, any
            negative value also selects mip level 0. Nonnegative values are clamped to the
            texture's available mip-level range. Fractional values blend between neighbouring mip
            levels when ``mip_filter_mode`` is
            :attr:`warp.TextureFilterMode.LINEAR`; the coordinates are evaluated independently at
            each level used in the blend. Ignored for textures created with a single mip level.
            The ``lod`` adjoint is nonzero only for mipmapped textures with
            ``mip_filter_mode=TextureFilterMode.LINEAR`` and an unclamped, nonnegative LOD. At an
            unclamped integer LOD, the mip-blend derivative may differ on either side. Warp uses
            the derivative toward increasing LOD values. The LOD gradient is zero when the LOD is
            clamped.

    Returns:
        The sampled value of the specified ``dtype``. The backends normalize unsigned 8- and 16-bit
        integer data to ``[0, 1]`` and signed 8- and 16-bit integer data to ``[-1, 1]``.
        Signed and unsigned 32-bit integer data is converted numerically to ``float32`` without
        normalization and requires closest filtering within and between mip levels. Integers
        outside ``[-2**24, 2**24]`` may round during conversion. Floating-point texture data is
        returned as ``float32`` channel values without normalization.

    The filtering mode (:class:`warp.TextureFilterMode`) and the addressing of out-of-range
    coordinates (:class:`warp.TextureAddressMode`) are those set when the texture was created; see
    :class:`warp.Texture`. Currently, CUDA textures with unnormalized coordinates support only
    ``CLAMP`` and ``BORDER`` address modes. Use normalized coordinates with ``WRAP`` or ``MIRROR``.

    The backward pass propagates gradients to the sampling coordinates wherever the sample
    is locally linear. At interpolation-cell and address-mode boundaries the mathematical
    derivative is not unique, so Warp follows the branch selected by the forward sampler.
    With :attr:`warp.TextureFilterMode.CLOSEST` filtering the sampled value is piecewise
    constant in the coordinates, so coordinate gradients are zero. Gradients are not
    propagated to the texture data itself.""",
    is_differentiable=True,
)

# texture_sample for 2D textures with separate u, v coordinates
add_builtin(
    "texture_sample",
    input_types={"tex": Texture2D, "u": float, "v": float, "dtype": Any, "lod": float},
    defaults={"lod": -1.0},
    value_func=texture_sample_2d_value_func,
    export_func=lambda input_types: {k: v for k, v in input_types.items() if k != "dtype"},
    dispatch_func=texture_sample_2d_dispatch_func,
    export=False,
    group="Textures",
    doc="""Sample the 2D texture at the given UV coordinates.

    .. admonition:: Experimental

        The texture API is experimental and subject to change. See :class:`warp.Texture`.

    Args:
        tex: The 2D texture to sample.
        u: U coordinate. At a mip level of width ``level_width``, texel column ``i`` is centered at
            ``(i + 0.5) / level_width`` when ``normalized_coords=True``. With unnormalized
            coordinates, its center is ``i + 0.5`` in a single-level texture.
        v: V coordinate. At a mip level of height ``level_height``, texel row ``j`` is centered at
            ``(j + 0.5) / level_height`` when ``normalized_coords=True``. With unnormalized
            coordinates, its center is ``j + 0.5`` in a single-level texture. Mipmapped textures
            should use normalized coordinates. Unnormalized coordinates for mipmapped textures are
            currently accepted only on the CPU backend and may be unsupported in a future release.
            Coordinates and filtering footprints beyond the texture are handled by its per-axis
            address modes.
        dtype: The return type, which selects how many channels are read: ``float`` (1 channel),
            :class:`warp.vec2f` (2), or :class:`warp.vec4f` (4). Use the type matching the texture's
            :attr:`~warp.Texture.num_channels`.
        lod: Mipmap level-of-detail as a float. The default selects mip level 0. Currently, any
            negative value also selects mip level 0. Nonnegative values are clamped to the
            texture's available mip-level range. Fractional values blend between neighbouring mip
            levels when ``mip_filter_mode`` is
            :attr:`warp.TextureFilterMode.LINEAR`; the coordinates are evaluated independently at
            each level used in the blend. Ignored for textures created with a single mip level.
            The ``lod`` adjoint is nonzero only for mipmapped textures with
            ``mip_filter_mode=TextureFilterMode.LINEAR`` and an unclamped, nonnegative LOD. At an
            unclamped integer LOD, the mip-blend derivative may differ on either side. Warp uses
            the derivative toward increasing LOD values. The LOD gradient is zero when the LOD is
            clamped.

    Returns:
        The sampled value of the specified ``dtype``. The backends normalize unsigned 8- and 16-bit
        integer data to ``[0, 1]`` and signed 8- and 16-bit integer data to ``[-1, 1]``.
        Signed and unsigned 32-bit integer data is converted numerically to ``float32`` without
        normalization and requires closest filtering within and between mip levels. Integers
        outside ``[-2**24, 2**24]`` may round during conversion. Floating-point texture data is
        returned as ``float32`` channel values without normalization.

    The filtering mode (:class:`warp.TextureFilterMode`) and the addressing of out-of-range
    coordinates (:class:`warp.TextureAddressMode`) are those set when the texture was created; see
    :class:`warp.Texture`. Currently, CUDA textures with unnormalized coordinates support only
    ``CLAMP`` and ``BORDER`` address modes. Use normalized coordinates with ``WRAP`` or ``MIRROR``.

    The backward pass propagates gradients to the sampling coordinates wherever the sample
    is locally linear. At interpolation-cell and address-mode boundaries the mathematical
    derivative is not unique, so Warp follows the branch selected by the forward sampler.
    With :attr:`warp.TextureFilterMode.CLOSEST` filtering the sampled value is piecewise
    constant in the coordinates, so coordinate gradients are zero. Gradients are not
    propagated to the texture data itself.""",
    is_differentiable=True,
)


def texture_sample_3d_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return Any

    dtype = arg_values["dtype"]
    _check_texture_type_is_supported(dtype)

    return dtype


def texture_sample_3d_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    dtype = args["dtype"]

    func_args = tuple(v for k, v in args.items() if k != "dtype")
    template_args = (dtype,)
    return (func_args, template_args)


# texture_sample for 3D textures with vec3 coordinates
add_builtin(
    "texture_sample",
    input_types={"tex": Texture3D, "uvw": vec3f, "dtype": Any, "lod": float},
    defaults={"lod": -1.0},
    value_func=texture_sample_3d_value_func,
    export_func=lambda input_types: {k: v for k, v in input_types.items() if k != "dtype"},
    dispatch_func=texture_sample_3d_dispatch_func,
    export=False,
    group="Textures",
    doc="""Sample the 3D texture at the given UVW coordinates.

    .. admonition:: Experimental

        The texture API is experimental and subject to change. See :class:`warp.Texture`.

    Args:
        tex: The 3D texture to sample.
        uvw: UVW coordinates as a :class:`warp.vec3f`. With ``normalized_coords=True``, texel
            ``(i, j, k)`` at a mip level of size ``(level_width, level_height, level_depth)`` is
            centered at ``((i + 0.5) / level_width, (j + 0.5) / level_height, (k + 0.5) / level_depth)``.
            With ``normalized_coords=False``, texel ``(i, j, k)`` of a single-level texture is
            centered at ``(i + 0.5, j + 0.5, k + 0.5)``. Mipmapped textures should use normalized
            coordinates. Unnormalized coordinates for mipmapped textures are currently accepted
            only on the CPU backend and may be unsupported in a future release. Coordinates and
            filtering footprints beyond the texture are handled by its per-axis address modes.
        dtype: The return type, which selects how many channels are read: ``float`` (1 channel),
            :class:`warp.vec2f` (2), or :class:`warp.vec4f` (4). Use the type matching the texture's
            :attr:`~warp.Texture.num_channels`.
        lod: Mipmap level-of-detail as a float. The default selects mip level 0. Currently, any
            negative value also selects mip level 0. Nonnegative values are clamped to the
            texture's available mip-level range. Fractional values blend between neighbouring mip
            levels when ``mip_filter_mode`` is
            :attr:`warp.TextureFilterMode.LINEAR`; the coordinates are evaluated independently at
            each level used in the blend. Ignored for textures created with a single mip level.
            The ``lod`` adjoint is nonzero only for mipmapped textures with
            ``mip_filter_mode=TextureFilterMode.LINEAR`` and an unclamped, nonnegative LOD. At an
            unclamped integer LOD, the mip-blend derivative may differ on either side. Warp uses
            the derivative toward increasing LOD values. The LOD gradient is zero when the LOD is
            clamped.

    Returns:
        The sampled value of the specified ``dtype``. The backends normalize unsigned 8- and 16-bit
        integer data to ``[0, 1]`` and signed 8- and 16-bit integer data to ``[-1, 1]``.
        Signed and unsigned 32-bit integer data is converted numerically to ``float32`` without
        normalization and requires closest filtering within and between mip levels. Integers
        outside ``[-2**24, 2**24]`` may round during conversion. Floating-point texture data is
        returned as ``float32`` channel values without normalization.

    The filtering mode (:class:`warp.TextureFilterMode`) and the addressing of out-of-range
    coordinates (:class:`warp.TextureAddressMode`) are those set when the texture was created; see
    :class:`warp.Texture`. Currently, CUDA textures with unnormalized coordinates support only
    ``CLAMP`` and ``BORDER`` address modes. Use normalized coordinates with ``WRAP`` or ``MIRROR``.

    The backward pass propagates gradients to the sampling coordinates wherever the sample
    is locally linear. At interpolation-cell and address-mode boundaries the mathematical
    derivative is not unique, so Warp follows the branch selected by the forward sampler.
    With :attr:`warp.TextureFilterMode.CLOSEST` filtering the sampled value is piecewise
    constant in the coordinates, so coordinate gradients are zero. Gradients are not
    propagated to the texture data itself.""",
    is_differentiable=True,
)

# texture_sample for 3D textures with separate u, v, w coordinates
add_builtin(
    "texture_sample",
    input_types={"tex": Texture3D, "u": float, "v": float, "w": float, "dtype": Any, "lod": float},
    defaults={"lod": -1.0},
    value_func=texture_sample_3d_value_func,
    export_func=lambda input_types: {k: v for k, v in input_types.items() if k != "dtype"},
    dispatch_func=texture_sample_3d_dispatch_func,
    export=False,
    group="Textures",
    doc="""Sample the 3D texture at the given UVW coordinates.

    .. admonition:: Experimental

        The texture API is experimental and subject to change. See :class:`warp.Texture`.

    Args:
        tex: The 3D texture to sample.
        u: U coordinate. At a mip level of width ``level_width``, texel column ``i`` is centered at
            ``(i + 0.5) / level_width`` when ``normalized_coords=True``. With unnormalized
            coordinates, its center is ``i + 0.5`` in a single-level texture.
        v: V coordinate. At a mip level of height ``level_height``, texel row ``j`` is centered at
            ``(j + 0.5) / level_height`` when ``normalized_coords=True``. With unnormalized
            coordinates, its center is ``j + 0.5`` in a single-level texture.
        w: W coordinate. At a mip level of depth ``level_depth``, texel depth index ``k`` is centered
            at ``(k + 0.5) / level_depth`` when ``normalized_coords=True``. With unnormalized
            coordinates, its center is ``k + 0.5`` in a single-level texture. Mipmapped textures
            should use normalized coordinates. Unnormalized coordinates for mipmapped textures are
            currently accepted only on the CPU backend and may be unsupported in a future release.
            Coordinates and filtering footprints beyond the texture are handled by its per-axis
            address modes.
        dtype: The return type, which selects how many channels are read: ``float`` (1 channel),
            :class:`warp.vec2f` (2), or :class:`warp.vec4f` (4). Use the type matching the texture's
            :attr:`~warp.Texture.num_channels`.
        lod: Mipmap level-of-detail as a float. The default selects mip level 0. Currently, any
            negative value also selects mip level 0. Nonnegative values are clamped to the
            texture's available mip-level range. Fractional values blend between neighbouring mip
            levels when ``mip_filter_mode`` is
            :attr:`warp.TextureFilterMode.LINEAR`; the coordinates are evaluated independently at
            each level used in the blend. Ignored for textures created with a single mip level.
            The ``lod`` adjoint is nonzero only for mipmapped textures with
            ``mip_filter_mode=TextureFilterMode.LINEAR`` and an unclamped, nonnegative LOD. At an
            unclamped integer LOD, the mip-blend derivative may differ on either side. Warp uses
            the derivative toward increasing LOD values. The LOD gradient is zero when the LOD is
            clamped.

    Returns:
        The sampled value of the specified ``dtype``. The backends normalize unsigned 8- and 16-bit
        integer data to ``[0, 1]`` and signed 8- and 16-bit integer data to ``[-1, 1]``.
        Signed and unsigned 32-bit integer data is converted numerically to ``float32`` without
        normalization and requires closest filtering within and between mip levels. Integers
        outside ``[-2**24, 2**24]`` may round during conversion. Floating-point texture data is
        returned as ``float32`` channel values without normalization.

    The filtering mode (:class:`warp.TextureFilterMode`) and the addressing of out-of-range
    coordinates (:class:`warp.TextureAddressMode`) are those set when the texture was created; see
    :class:`warp.Texture`. Currently, CUDA textures with unnormalized coordinates support only
    ``CLAMP`` and ``BORDER`` address modes. Use normalized coordinates with ``WRAP`` or ``MIRROR``.

    The backward pass propagates gradients to the sampling coordinates wherever the sample
    is locally linear. At interpolation-cell and address-mode boundaries the mathematical
    derivative is not unique, so Warp follows the branch selected by the forward sampler.
    With :attr:`warp.TextureFilterMode.CLOSEST` filtering the sampled value is piecewise
    constant in the coordinates, so coordinate gradients are zero. Gradients are not
    propagated to the texture data itself.""",
    is_differentiable=True,
)


# ---------------------------------
# Random

add_builtin(
    "rand_init",
    input_types={"seed": int},
    value_type=uint32,
    group="Random",
    doc="""Initialize a random number generator (RNG) state from a seed.

    Warp's RNG is a stateless PCG hash (Jarzynski & Olano, 2020): ``rand_init``
    turns a seed into a 32-bit ``state`` that is passed to the ``rand*`` and
    ``sample_*`` built-ins. In a kernel, these built-ins advance ``state`` in place,
    so repeated calls on the same local variable return different values. When
    called directly from the Python scope, they do not modify ``state``: calling
    ``wp.randf(state)`` twice with the same ``state`` returns the same value both
    times. Results are deterministic and reproducible for a given seed and call
    order on every device.

    ``state`` is just a local value, not a persistent generator object: it lives
    only for the duration of the kernel invocation and does not carry over between
    launches. Re-launching with the same seed and per-thread offsets reproduces the
    same sequences. To draw different sequences across launches, change the seed or
    include a launch-specific value in the ``offset`` of the ``wp.rand_init(seed, offset)``
    overload. See
    :ref:`Avoiding Correlated Sequences <avoiding_correlated_sequences>` for examples.

    For parallel kernels, prefer the ``wp.rand_init(seed, offset)`` overload with a
    unique per-thread ``offset`` so each thread draws a distinct sequence. See
    the :ref:`Random Number Generation <random_number_generation>` user guide
    section for more details.

    Args:
        seed: Seed value used to derive the initial state.

    Returns:
        A 32-bit unsigned integer holding the initial RNG state.""",
    is_differentiable=False,
)

add_builtin(
    "rand_init",
    input_types={"seed": int, "offset": int},
    value_type=uint32,
    group="Random",
    doc="""Initialize a random number generator (RNG) state from a seed and an offset.

    Both ``seed`` and ``offset`` are hashed into the returned state. This is the
    recommended constructor for parallel kernels: share ``seed`` across the launch
    and pass a unique per-thread ``offset`` (typically ``wp.tid()``) so each thread
    starts from a distinct RNG state and avoids sharing the same sequence:

    .. code-block:: python

        @wp.kernel
        def sample_kernel(seed: int, out: wp.array[float]):
            tid = wp.tid()
            rng = wp.rand_init(seed, tid)
            out[tid] = wp.randf(rng)

    See the :ref:`Random Number Generation <random_number_generation>` user guide
    section for the RNG model and guidance on avoiding correlated sequences.

    Args:
        seed: Seed shared across a kernel launch.
        offset: Per-thread offset selecting a distinct sequence.

    Returns:
        A 32-bit unsigned integer holding the initial RNG state.""",
    is_differentiable=False,
)

add_builtin(
    "randi",
    input_types={"state": uint32},
    value_type=int,
    group="Random",
    doc="""Generate a uniform random 32-bit signed integer in the range [-2^31, 2^31).

    In a kernel, advances ``state`` in place, so successive calls return different
    values; called from the Python scope, it does not modify ``state``, so repeated
    calls with the same ``state`` return the same value (see :func:`rand_init`).""",
    is_differentiable=False,
)
add_builtin(
    "randi",
    input_types={"state": uint32, "low": int, "high": int},
    value_type=int,
    group="Random",
    doc="""Generate a uniform random integer in the range [low, high).

    In a kernel, advances ``state`` in place, so successive calls return different
    values; called from the Python scope, it does not modify ``state``, so repeated
    calls with the same ``state`` return the same value (see :func:`rand_init`).
    Requires ``high > low``. Uses modulo reduction, so the distribution is slightly
    biased toward lower values for very large ranges.""",
    is_differentiable=False,
)
add_builtin(
    "randu",
    input_types={"state": uint32},
    value_type=uint32,
    group="Random",
    doc="""Generate a uniform random unsigned 32-bit integer in the range [0, 2^32).

    In a kernel, advances ``state`` in place, so successive calls return different
    values; called from the Python scope, it does not modify ``state``, so repeated
    calls with the same ``state`` return the same value (see :func:`rand_init`).""",
    is_differentiable=False,
)
add_builtin(
    "randu",
    input_types={"state": uint32, "low": uint32, "high": uint32},
    value_type=uint32,
    group="Random",
    doc="""Generate a uniform random unsigned integer in the range [low, high).

    In a kernel, advances ``state`` in place, so successive calls return different
    values; called from the Python scope, it does not modify ``state``, so repeated
    calls with the same ``state`` return the same value (see :func:`rand_init`).
    Requires ``high > low``. Uses modulo reduction, so the distribution is slightly
    biased toward lower values for very large ranges.""",
    is_differentiable=False,
)
add_builtin(
    "randf",
    input_types={"state": uint32},
    value_type=float,
    group="Random",
    doc="""Generate a uniform random float in the range [0.0, 1.0).

    In a kernel, advances ``state`` in place, so successive calls return different
    values; called from the Python scope, it does not modify ``state``, so repeated
    calls with the same ``state`` return the same value (see :func:`rand_init`).
    Values are multiples of 2^-24, matching the 24 bits of precision in a 32-bit float.

    Random built-ins take an RNG ``state`` produced by :func:`rand_init`;
    initialize it once per thread, then draw values:

    .. code-block:: python

        @wp.kernel
        def random_floats(seed: int, out: wp.array[wp.vec2]):
            i = wp.tid()
            rng = wp.rand_init(seed, i)
            # Each call advances rng, so the two draws differ.
            out[i] = wp.vec2(wp.randf(rng), wp.randf(rng))

    :func:`randi`, :func:`randu`, and :func:`randn` are used the same way:
    initialize ``rng`` once with :func:`rand_init`, then pass it to each call.""",
    is_differentiable=False,
)
add_builtin(
    "randf",
    input_types={"state": uint32, "low": float, "high": float},
    value_type=float,
    group="Random",
    doc="""Generate a uniform random float in the range [low, high).

    In a kernel, advances ``state`` in place, so successive calls return different
    values; called from the Python scope, it does not modify ``state``, so repeated
    calls with the same ``state`` return the same value (see :func:`rand_init`).
    Equivalent to ``low + (high - low) * wp.randf(state)``.""",
    is_differentiable=False,
)
add_builtin(
    "randn",
    input_types={"state": uint32},
    value_type=float,
    group="Random",
    doc="""Sample the standard normal (Gaussian) distribution with mean 0 and variance 1.

    Uses the Box-Muller transform, consuming two uniform draws. In a kernel, this
    advances ``state`` in place; called from the Python scope, it does not modify
    ``state``, so repeated calls with the same ``state`` return the same value
    (see :func:`rand_init`). For a general normal, scale and shift the result:
    ``mean + stddev * wp.randn(state)``.""",
    is_differentiable=False,
)

add_builtin(
    "sample_cdf",
    input_types={"state": uint32, "cdf": array(dtype=float)},
    value_type=int,
    group="Random",
    doc="""Sample a discrete distribution by inverse-transform sampling of a CDF.

    Draws a uniform value ``u`` in [0.0, 1.0) and returns the index of the first
    entry of ``cdf`` greater than or equal to ``u`` via binary search. ``cdf`` must
    be a 1D, monotonically non-decreasing array normalized so its last element is
    1.0 (for example, a cumulative sum of non-negative weights divided by their
    total). The returned index lies in ``[0, len(cdf) - 1]`` and selects the
    sampled bin.

    Unlike the other random built-ins, this function is only callable from within
    kernels, where it advances ``state`` in place (see :func:`rand_init`).

    Build a normalized CDF in Python, then sample it inside a kernel:

    .. code-block:: python

        @wp.kernel
        def sample_bins(seed: int, cdf: wp.array[float], out: wp.array[int]):
            i = wp.tid()
            rng = wp.rand_init(seed, i)
            out[i] = wp.sample_cdf(rng, cdf)  # index in [0, len(cdf) - 1]

        weights = np.array([0.1, 0.4, 0.5], dtype=np.float32)
        cdf = wp.array(np.cumsum(weights) / weights.sum(), dtype=float)
        out = wp.empty(1000, dtype=int)
        wp.launch(sample_bins, dim=out.shape, inputs=[42, cdf], outputs=[out])

    Args:
        state: RNG state, advanced in place (see :func:`rand_init`).
        cdf: Normalized, non-decreasing cumulative distribution (1D float array).

    Returns:
        The sampled index into ``cdf``.""",
    is_differentiable=False,
)
add_builtin(
    "sample_triangle",
    input_types={"state": uint32},
    value_type=vec2,
    group="Random",
    doc="""Uniformly sample a point in a triangle, returned as barycentric coordinates.

    In a kernel, advances ``state`` in place; called from the Python scope, it does
    not modify ``state``, so repeated calls with the same ``state`` return the same
    point (see :func:`rand_init`). The third coordinate is ``w = 1 - u - v``; recover
    a point on a triangle with vertices ``a``, ``b``, ``c`` as ``u*a + v*b + w*c``:

    .. code-block:: python

        @wp.kernel
        def points_in_triangle(
            seed: int, a: wp.vec3, b: wp.vec3, c: wp.vec3, out: wp.array[wp.vec3]
        ):
            i = wp.tid()
            rng = wp.rand_init(seed, i)
            bary = wp.sample_triangle(rng)
            w = 1.0 - bary[0] - bary[1]
            out[i] = bary[0] * a + bary[1] * b + w * c

    Returns:
        The barycentric coordinates ``(u, v)`` of the sampled point.""",
    is_differentiable=False,
)
add_builtin(
    "sample_unit_ring",
    input_types={"state": uint32},
    value_type=vec2,
    group="Random",
    doc="""Uniformly sample a point on the unit circle (radius 1) in the xy-plane.

    Returns a ``vec2`` of unit length. In a kernel, advances ``state`` in
    place; called from the Python scope, it does not modify ``state``, so repeated
    calls with the same ``state`` return the same point (see :func:`rand_init`).""",
    is_differentiable=False,
)
add_builtin(
    "sample_unit_disk",
    input_types={"state": uint32},
    value_type=vec2,
    group="Random",
    doc="""Uniformly sample a point inside the unit disk (radius <= 1) in the xy-plane.

    Returns a ``vec2``. In a kernel, advances ``state`` in
    place; called from the Python scope, it does not modify ``state``, so repeated
    calls with the same ``state`` return the same point (see :func:`rand_init`).""",
    is_differentiable=False,
)
add_builtin(
    "sample_unit_sphere_surface",
    input_types={"state": uint32},
    value_type=vec3,
    group="Random",
    doc="""Uniformly sample a point on the surface of the unit sphere (radius 1).

    Returns a ``vec3`` of unit length. In a kernel, advances ``state`` in
    place; called from the Python scope, it does not modify ``state``, so repeated
    calls with the same ``state`` return the same point (see :func:`rand_init`).""",
    is_differentiable=False,
)
add_builtin(
    "sample_unit_sphere",
    input_types={"state": uint32},
    value_type=vec3,
    group="Random",
    doc="""Uniformly sample a point inside the unit ball (radius <= 1).

    Returns a ``vec3``. In a kernel, advances ``state`` in
    place; called from the Python scope, it does not modify ``state``, so repeated
    calls with the same ``state`` return the same point (see :func:`rand_init`).

    The other ``sample_unit_*`` helpers are called the same way (initialize ``rng``
    with :func:`rand_init`, then pass it), differing only in the domain they sample:

    .. code-block:: python

        @wp.kernel
        def random_points(seed: int, out: wp.array[wp.vec3]):
            i = wp.tid()
            rng = wp.rand_init(seed, i)
            out[i] = wp.sample_unit_sphere(rng)""",
    is_differentiable=False,
)
add_builtin(
    "sample_unit_hemisphere_surface",
    input_types={"state": uint32},
    value_type=vec3,
    group="Random",
    doc="""Uniformly sample a point on the surface of the unit hemisphere (radius 1, z >= 0).

    Returns a ``vec3`` of unit length. In a kernel, advances ``state`` in
    place; called from the Python scope, it does not modify ``state``, so repeated
    calls with the same ``state`` return the same point (see :func:`rand_init`).""",
    is_differentiable=False,
)
add_builtin(
    "sample_unit_hemisphere",
    input_types={"state": uint32},
    value_type=vec3,
    group="Random",
    doc="""Uniformly sample a point inside the unit hemisphere (radius <= 1, z >= 0).

    Returns a ``vec3``. In a kernel, advances ``state`` in
    place; called from the Python scope, it does not modify ``state``, so repeated
    calls with the same ``state`` return the same point (see :func:`rand_init`).""",
    is_differentiable=False,
)
add_builtin(
    "sample_unit_square",
    input_types={"state": uint32},
    value_type=vec2,
    group="Random",
    doc="""Uniformly sample a point in the unit square ``[-0.5, 0.5)^2``, centered at the origin.

    Returns a ``vec2``. In a kernel, advances ``state`` in
    place; called from the Python scope, it does not modify ``state``, so repeated
    calls with the same ``state`` return the same point (see :func:`rand_init`).""",
    is_differentiable=False,
)
add_builtin(
    "sample_unit_cube",
    input_types={"state": uint32},
    value_type=vec3,
    group="Random",
    doc="""Uniformly sample a point in the unit cube ``[-0.5, 0.5)^3``, centered at the origin.

    Returns a ``vec3``. In a kernel, advances ``state`` in
    place; called from the Python scope, it does not modify ``state``, so repeated
    calls with the same ``state`` return the same point (see :func:`rand_init`).""",
    is_differentiable=False,
)

add_builtin(
    "poisson",
    input_types={"state": uint32, "lam": float},
    value_type=uint32,
    group="Random",
    doc="""Generate a random sample from a Poisson distribution.

    In a kernel, advances ``state`` in place when ``lam > 0`` (and returns ``0``
    without consuming RNG state when ``lam == 0``); called from the Python scope, it
    does not modify ``state``, so repeated calls with the same ``state`` return the
    same count (see :func:`rand_init`). The returned count has mean and variance
    both equal to ``lam``.

    .. code-block:: python

        @wp.kernel
        def counts(seed: int, rate: float, out: wp.array[wp.uint32]):
            i = wp.tid()
            rng = wp.rand_init(seed, i)
            out[i] = wp.poisson(rng, rate)

    Args:
        state: RNG state; advanced in place when called in a kernel (see :func:`rand_init`).
        lam: Expected value (rate) of the distribution; must be non-negative.

    Returns:
        A ``uint32`` sample drawn from ``Poisson(lam)``.""",
    is_differentiable=False,
)

add_builtin(
    "noise",
    input_types={"state": uint32, "x": float},
    value_type=float,
    group="Random",
    doc="""Sample 1D non-periodic Perlin noise.

    Samples a smooth, deterministic field on an integer lattice with one cell per input
    unit. ``state`` selects the field and is not advanced. Scale the coordinate to
    change feature size and the result to change amplitude.

    The field is differentiable with respect to the coordinate. For a given Warp version
    and device backend, results are deterministic for fixed inputs. Exact values may differ
    between CPU and CUDA or change between Warp versions. Use :func:`pnoise` for periodic noise.

    When a coordinate component's magnitude reaches ``2^23`` (about 8.4e6), ``float32``
    spacing is at least one input unit, so the field may lose variation. Coordinate
    components must currently remain within the signed 32-bit lattice-index range.

    Args:
        state: RNG state that selects the noise field (see :func:`rand_init`); never advanced.
        x: Coordinate to sample. One noise feature spans one unit.

    Returns:
        The noise value at ``x``. Values across the field are centered on zero.

    Example:

        .. testcode::

            @wp.kernel
            def sample_noise(seed: int, coords: wp.array[float], values: wp.array[float]):
                tid = wp.tid()
                state = wp.rand_init(seed)
                values[tid] = wp.noise(state, coords[tid])

            coords = wp.array([0.5, 2.25, 4.75], dtype=float)
            values = wp.zeros(len(coords), dtype=float)

            wp.launch(sample_noise, dim=len(coords), inputs=[42, coords], outputs=[values])""",
)
add_builtin(
    "noise",
    input_types={"state": uint32, "xy": vec2},
    value_type=float,
    group="Random",
    doc="""Sample 2D non-periodic Perlin noise.

    See :func:`noise` for shared behavior, restrictions, and a usage example.

    Args:
        state: RNG state that selects the noise field (see :func:`rand_init`); never advanced.
        xy: Coordinate to sample. One noise feature spans one unit.

    Returns:
        The noise value at ``xy``.""",
)
add_builtin(
    "noise",
    input_types={"state": uint32, "xyz": vec3},
    value_type=float,
    group="Random",
    doc="""Sample 3D non-periodic Perlin noise.

    See :func:`noise` for shared behavior, restrictions, and a usage example.

    Args:
        state: RNG state that selects the noise field (see :func:`rand_init`); never advanced.
        xyz: Coordinate to sample. One noise feature spans one unit.

    Returns:
        The noise value at ``xyz``.""",
)
add_builtin(
    "noise",
    input_types={"state": uint32, "xyzt": vec4},
    value_type=float,
    group="Random",
    doc="""Sample 4D non-periodic Perlin noise.

    The fourth coordinate is commonly used as time to animate a 3D field. See
    :func:`noise` for shared behavior, restrictions, and a usage example.

    Args:
        state: RNG state that selects the noise field (see :func:`rand_init`); never advanced.
        xyzt: Coordinate to sample. One noise feature spans one unit.

    Returns:
        The noise value at ``xyzt``.""",
)

add_builtin(
    "pnoise",
    input_types={"state": uint32, "x": float, "px": int},
    value_type=float,
    group="Random",
    doc="""Sample 1D Perlin noise that repeats with an integer period.

    Wraps the :func:`noise` lattice every ``px`` cells, with one cell per input unit.
    ``state`` selects the field and is not advanced. Values have the same scale and
    determinism behavior as :func:`noise`.

    Period arguments must be positive. Negative coordinates are currently unsupported.
    The field is differentiable with respect to coordinates. Period arguments receive
    no Warp autodiff gradient.

    Args:
        state: RNG state that selects the noise field (see :func:`rand_init`); never advanced.
        x: Coordinate to sample. One noise feature spans one unit.
        px: Period along x, in units. ``px`` must be greater than zero.

    Returns:
        The noise value at ``x``.

    Example:

        .. testcode::

            @wp.kernel
            def sample_periodic_noise(seed: int, coords: wp.array[float], values: wp.array[float]):
                tid = wp.tid()
                state = wp.rand_init(seed)
                values[tid] = wp.pnoise(state, coords[tid], 4)

            # a point, then the same point shifted by one and by two periods
            coords = wp.array([0.75, 4.75, 8.75], dtype=float)
            values = wp.zeros(len(coords), dtype=float)

            wp.launch(sample_periodic_noise, dim=len(coords), inputs=[42, coords], outputs=[values])
            print(np.allclose(values.numpy(), values.numpy()[0]))

        .. testoutput::

            True""",
)
add_builtin(
    "pnoise",
    input_types={"state": uint32, "xy": vec2, "px": int, "py": int},
    value_type=float,
    group="Random",
    doc="""Sample 2D Perlin noise that repeats with an integer period.

    See :func:`pnoise` for shared behavior, restrictions, and a usage example.

    Args:
        state: RNG state that selects the noise field (see :func:`rand_init`); never advanced.
        xy: Coordinate to sample. One noise feature spans one unit.
        px: Period along x, in units. ``px`` must be greater than zero.
        py: Period along y, in units. ``py`` must be greater than zero.

    Returns:
        The noise value at ``xy``.""",
)
add_builtin(
    "pnoise",
    input_types={"state": uint32, "xyz": vec3, "px": int, "py": int, "pz": int},
    value_type=float,
    group="Random",
    doc="""Sample 3D Perlin noise that repeats with an integer period.

    See :func:`pnoise` for shared behavior, restrictions, and a usage example.

    Args:
        state: RNG state that selects the noise field (see :func:`rand_init`); never advanced.
        xyz: Coordinate to sample. One noise feature spans one unit.
        px: Period along x, in units. ``px`` must be greater than zero.
        py: Period along y, in units. ``py`` must be greater than zero.
        pz: Period along z, in units. ``pz`` must be greater than zero.

    Returns:
        The noise value at ``xyz``.""",
)
add_builtin(
    "pnoise",
    input_types={"state": uint32, "xyzt": vec4, "px": int, "py": int, "pz": int, "pt": int},
    value_type=float,
    group="Random",
    doc="""Sample 4D Perlin noise that repeats with an integer period.

    The fourth coordinate is commonly used as looping time. See :func:`pnoise` for
    shared behavior, restrictions, and a usage example.

    Args:
        state: RNG state that selects the noise field (see :func:`rand_init`); never advanced.
        xyzt: Coordinate to sample. One noise feature spans one unit.
        px: Period along x, in units. ``px`` must be greater than zero.
        py: Period along y, in units. ``py`` must be greater than zero.
        pz: Period along z, in units. ``pz`` must be greater than zero.
        pt: Period along the fourth axis, in units. ``pt`` must be greater than zero.

    Returns:
        The noise value at ``xyzt``.""",
)

add_builtin(
    "curlnoise",
    input_types={"state": uint32, "xy": vec2, "octaves": uint32, "lacunarity": float, "gain": float},
    defaults={"octaves": uint32(1), "lacunarity": 2.0, "gain": 0.5},
    value_type=vec2,
    group="Random",
    doc="""Sample a divergence-free 2D vector field derived from Perlin noise.

    Its continuous flow preserves area, although numerical advection may not.

    Octave ``i`` uses frequency ``lacunarity ** i`` and weight ``gain ** i``. With
    ``lacunarity > 1`` and ``0 < gain < 1``, later octaves add finer, weaker detail.
    Contributions may cancel, so magnitude is not monotonic in the octave controls.
    Scale the coordinate for feature size and the result for speed.

    ``state`` selects the field and is not advanced. For a given Warp version and device
    backend, results are deterministic for fixed inputs. Exact values may differ between
    CPU and CUDA or change between Warp versions. This function is differentiable with respect to
    the coordinate. Currently, ``lacunarity`` and ``gain`` receive no gradient.

    Args:
        state: RNG state that selects the noise field (see :func:`rand_init`); never advanced.
        xy: Coordinate to sample.
        octaves: Number of noise octaves to sum. Zero returns a zero vector.
        lacunarity: Frequency multiplier between successive octaves.
        gain: Amplitude multiplier between successive octaves.

    Returns:
        A rotated Perlin-noise gradient at ``xy``. The resulting vector field is analytically
        divergence-free. The vector is not normalized.

    Example:

        .. testcode::

            @wp.kernel
            def advect(seed: int, positions: wp.array[wp.vec2], dt: float):
                tid = wp.tid()
                state = wp.rand_init(seed)
                positions[tid] = positions[tid] + wp.curlnoise(state, positions[tid]) * dt

            positions = wp.array([[0.5, 0.5], [1.25, 2.0]], dtype=wp.vec2)

            wp.launch(advect, dim=len(positions), inputs=[42, positions, 0.1])""",
)
add_builtin(
    "curlnoise",
    input_types={"state": uint32, "xyz": vec3, "octaves": uint32, "lacunarity": float, "gain": float},
    defaults={"octaves": uint32(1), "lacunarity": 2.0, "gain": 0.5},
    value_type=vec3,
    group="Random",
    doc="""Sample a divergence-free 3D vector field derived from Perlin noise.

    See :func:`curlnoise` for shared behavior, restrictions, and a usage example.

    Args:
        state: RNG state that selects the noise field (see :func:`rand_init`); never advanced.
        xyz: Coordinate to sample.
        octaves: Number of noise octaves to sum. Zero returns a zero vector.
        lacunarity: Frequency multiplier between successive octaves.
        gain: Amplitude multiplier between successive octaves.

    Returns:
        A :class:`warp.vec3` containing the spatial curl of three Perlin-noise potentials at
        ``xyz``. The resulting vector field is divergence-free. The vector is not normalized.""",
)
add_builtin(
    "curlnoise",
    input_types={"state": uint32, "xyzt": vec4, "octaves": uint32, "lacunarity": float, "gain": float},
    defaults={"octaves": uint32(1), "lacunarity": 2.0, "gain": 0.5},
    value_type=vec3,
    group="Random",
    doc="""Sample a divergence-free 3D vector field that also varies along a fourth axis.

    The fourth input axis parametrizes the field and is commonly used as time. See
    :func:`curlnoise` for shared behavior, restrictions, and a usage example.

    Args:
        state: RNG state that selects the noise field (see :func:`rand_init`); never advanced.
        xyzt: Coordinate to sample, with the fourth component usually time.
        octaves: Number of noise octaves to sum. Zero returns a zero vector.
        lacunarity: Frequency multiplier between successive octaves.
        gain: Amplitude multiplier between successive octaves.

    Returns:
        A :class:`warp.vec3` containing the spatial curl of three Perlin-noise potentials at
        ``xyzt``. The vector field is divergence-free in the first three axes. The vector is not
        normalized.""",
)


def printf_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is not None:
        if len(arg_types.get("args", ())) > 32:
            raise RuntimeError("the maximum number of variadic arguments that can be passed to `printf` is 32")

    return None


def printf_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    # We're in the codegen stage where we emit the code calling the built-in.
    # Further validate the given argument values if needed and map them
    # to the underlying C++ function's runtime and template params.

    func_args = (args["fmt"], *args.get("args", ()))
    template_args = ()
    return (func_args, template_args)


# note printf calls directly to global CRT printf (no wp:: namespace prefix)
add_builtin(
    "printf",
    input_types={"fmt": str, "*args": Any},
    namespace="",
    variadic=True,
    value_func=printf_value_func,
    dispatch_func=printf_dispatch_func,
    group="Utility",
    doc="Allows printing formatted strings using C-style format specifiers.",
    is_differentiable=False,
)

add_builtin(
    "print",
    input_types={"value": Any},
    doc="Print a variable to stdout.",
    export=False,
    group="Utility",
)

add_builtin(
    "breakpoint",
    input_types={},
    doc="Trigger a debugger breakpoint.",
    export=False,
    group="Utility",
    namespace="",
    native_func="__debugbreak",
    is_differentiable=False,
)

# helpers
add_builtin(
    "tid",
    input_types={},
    value_type=int,
    export=False,
    group="Utility",
    doc="""Query the current thread index or indices.

    The return type is determined by the unpacking syntax used:

    - ``i = wp.tid()`` - Returns the first thread index as ``int``
    - ``i, j = wp.tid()`` - Returns the first two indices as ``tuple[int, int]``
    - ``i, j, k = wp.tid()`` - Returns the first three indices as ``tuple[int, int, int]``
    - ``i, j, k, l = wp.tid()`` - Returns all four indices as ``tuple[int, int, int, int]``

    The indices correspond to the thread's position in the kernel launch grid.
    If fewer indices are requested than the launch dimensionality, only the
    leading indices are returned.
    For multi-dimensional launches, the linear thread order is unraveled in
    row-major order, with the last launch dimension varying fastest.

    This function may not be called from user-defined Warp functions.""",
    namespace="",
    native_func="builtin_tid1d",
    is_differentiable=False,
)

add_builtin(
    "tid_linear",
    input_types={},
    value_type=int64,
    export=False,
    group="Utility",
    doc="""Return the current thread's linear index across the entire launch.

    Call this function inside a kernel launched by Warp.

    :func:`tid` supports extents up to ``2**31`` on each axis it returns, including in
    kernels that also call ``wp.tid_linear()``. Use ``wp.tid_linear()`` on its own to
    index launches with larger axis extents.

    Returns:
        The thread index in ``[0, N)``, where ``N`` is the product of the launch dimensions.
        For a multidimensional launch, this is the row-major flattened index, with the last
        dimension varying fastest.

    Example:

        .. testcode::

            @wp.kernel
            def write_linear_indices(out: wp.array2d[wp.int64]):
                i, j = wp.tid()
                out[i, j] = wp.tid_linear()

            out = wp.empty((3, 5), dtype=wp.int64)
            wp.launch(write_linear_indices, dim=out.shape, outputs=[out])
            print(out.numpy())

        .. testoutput::

            [[ 0  1  2  3  4]
             [ 5  6  7  8  9]
             [10 11 12 13 14]]""",
    is_differentiable=False,
)

add_builtin(
    "tid",
    input_types={},
    value_type=[int, int],
    group="Utility",
    doc="""Query the current thread index or indices.

    The return type is determined by the unpacking syntax used:

    - ``i = wp.tid()`` - Returns the first thread index as ``int``
    - ``i, j = wp.tid()`` - Returns the first two indices as ``tuple[int, int]``
    - ``i, j, k = wp.tid()`` - Returns the first three indices as ``tuple[int, int, int]``
    - ``i, j, k, l = wp.tid()`` - Returns all four indices as ``tuple[int, int, int, int]``

    The indices correspond to the thread's position in the kernel launch grid.
    If fewer indices are requested than the launch dimensionality, only the
    leading indices are returned.
    For multi-dimensional launches, the linear thread order is unraveled in
    row-major order, with the last launch dimension varying fastest.

    This function may not be called from user-defined Warp functions.""",
    namespace="",
    native_func="builtin_tid2d",
    is_differentiable=False,
)

add_builtin(
    "tid",
    input_types={},
    value_type=[int, int, int],
    group="Utility",
    doc="""Query the current thread index or indices.

    The return type is determined by the unpacking syntax used:

    - ``i = wp.tid()`` - Returns the first thread index as ``int``
    - ``i, j = wp.tid()`` - Returns the first two indices as ``tuple[int, int]``
    - ``i, j, k = wp.tid()`` - Returns the first three indices as ``tuple[int, int, int]``
    - ``i, j, k, l = wp.tid()`` - Returns all four indices as ``tuple[int, int, int, int]``

    The indices correspond to the thread's position in the kernel launch grid.
    If fewer indices are requested than the launch dimensionality, only the
    leading indices are returned.
    For multi-dimensional launches, the linear thread order is unraveled in
    row-major order, with the last launch dimension varying fastest.

    This function may not be called from user-defined Warp functions.""",
    namespace="",
    native_func="builtin_tid3d",
    is_differentiable=False,
)

add_builtin(
    "tid",
    input_types={},
    value_type=[int, int, int, int],
    group="Utility",
    doc="""Query the current thread index or indices.

    The return type is determined by the unpacking syntax used:

    - ``i = wp.tid()`` - Returns the first thread index as ``int``
    - ``i, j = wp.tid()`` - Returns the first two indices as ``tuple[int, int]``
    - ``i, j, k = wp.tid()`` - Returns the first three indices as ``tuple[int, int, int]``
    - ``i, j, k, l = wp.tid()`` - Returns all four indices as ``tuple[int, int, int, int]``

    The indices correspond to the thread's position in the kernel launch grid.
    If fewer indices are requested than the launch dimensionality, only the
    leading indices are returned.
    For multi-dimensional launches, the linear thread order is unraveled in
    row-major order, with the last launch dimension varying fastest.

    This function may not be called from user-defined Warp functions.""",
    namespace="",
    native_func="builtin_tid4d",
    is_differentiable=False,
)

add_builtin(
    "block_dim",
    input_types={},
    value_type=int,
    group="Utility",
    doc="Query the number of threads in the current block.",
    namespace="",
    native_func="builtin_block_dim",
    is_differentiable=False,
)


def copy_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    a = arg_types["a"]

    # if the input is a shared tile, we force a copy
    if is_tile(a) and a.storage == "shared":
        return tile(
            dtype=a.dtype,
            shape=a.shape,
            storage=a.storage,
            strides=a.strides,
            layout=a.layout,
            owner=True,
        )

    return a


add_builtin(
    "copy",
    input_types={"a": Any},
    value_func=copy_value_func,
    hidden=True,
    export=False,
    group="Utility",
)


add_builtin(
    "assign",
    input_types={"dest": Any, "src": Any},
    hidden=True,
    export=False,
    group="Utility",
)


def select_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return Any

    raise RuntimeError("wp.select() has been removed. Use wp.where(cond, value_if_true, value_if_false) instead.")


add_builtin(
    "select",
    input_types={"cond": builtins.bool, "value_if_false": Any, "value_if_true": Any},
    value_func=select_value_func,
    doc="""Select between two arguments, if ``cond`` is ``False`` then return ``value_if_false``, otherwise return ``value_if_true``.

    .. versionremoved:: 1.10
            Use :func:`where` instead, which has the more intuitive argument order:
            ``where(cond, value_if_true, value_if_false)``.

    .. deprecated:: 1.7""",
    group="Utility",
    is_differentiable=False,
)
for t in int_types:
    add_builtin(
        "select",
        input_types={"cond": t, "value_if_false": Any, "value_if_true": Any},
        value_func=select_value_func,
        doc="""Select between two arguments, if ``cond`` is ``False`` then return ``value_if_false``, otherwise return ``value_if_true``.

    .. versionremoved:: 1.10
            Use :func:`where` instead, which has the more intuitive argument order:
            ``where(cond, value_if_true, value_if_false)``.

    .. deprecated:: 1.7""",
        group="Utility",
        is_differentiable=False,
    )
add_builtin(
    "select",
    input_types={"arr": array(dtype=Any), "value_if_false": Any, "value_if_true": Any},
    value_func=select_value_func,
    doc="""Select between two arguments, if ``arr`` is null then return ``value_if_false``, otherwise return ``value_if_true``.

    .. versionremoved:: 1.10
            Use :func:`where` instead, which has the more intuitive argument order:
            ``where(arr, value_if_true, value_if_false)``.

    .. deprecated:: 1.7""",
    group="Utility",
    is_differentiable=False,
)


def where_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return Any

    v_true = arg_types["value_if_true"]
    v_false = arg_types["value_if_false"]

    if not types_equal(v_true, v_false):
        # Sibling query-kind types (or a concrete kind and its erased parent) merge
        # to the parent: the merged value's kind is only known at runtime, so
        # iteration dispatches on the kind stored in the query object.
        joined = type_erasure_join(v_true, v_false)
        if joined is not None:
            return joined
        raise RuntimeError(f"where() true value type ({v_true}) must be of the same type as the false type ({v_false})")

    if is_tile(v_false):
        if v_true.storage == "register":
            return v_true
        if v_false.storage == "register":
            return v_false

        # both v_true and v_false are shared
        return tile(
            dtype=v_true.dtype,
            shape=v_true.shape,
            storage=v_true.storage,
            strides=v_true.strides,
            layout=v_true.layout,
            owner=True,
        )

    return v_true


add_builtin(
    "where",
    input_types={"cond": builtins.bool, "value_if_true": Any, "value_if_false": Any},
    value_func=where_value_func,
    doc="Select between two arguments, if ``cond`` is ``True`` then return ``value_if_true``, otherwise return ``value_if_false``.",
    group="Utility",
)
for t in int_types:
    add_builtin(
        "where",
        input_types={"cond": t, "value_if_true": Any, "value_if_false": Any},
        value_func=where_value_func,
        doc="Select between two arguments, if ``cond`` is ``True`` then return ``value_if_true``, otherwise return ``value_if_false``.",
        group="Utility",
    )
add_builtin(
    "where",
    input_types={"arr": array(dtype=Any), "value_if_true": Any, "value_if_false": Any},
    value_func=where_value_func,
    doc="Select between two arguments, if ``arr`` is not null then return ``value_if_true``, otherwise return ``value_if_false``.",
    group="Utility",
)


def array_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return array(dtype=Scalar)

    dtype = arg_values["dtype"]
    shape = extract_tuple(arg_values["shape"], as_constant=False)
    return array(dtype=dtype, ndim=len(shape))


def array_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    # We're in the codegen stage where we emit the code calling the built-in.
    # Further validate the given argument values if needed and map them
    # to the underlying C++ function's runtime and template params.

    dtype = return_type.dtype
    shape = extract_tuple(args["shape"], as_constant=False)

    func_args = (args["ptr"], *shape)
    template_args = (dtype,)
    return (func_args, template_args)


add_builtin(
    "array",
    input_types={"ptr": warp.uint64, "shape": tuple[int, ...], "dtype": Any},
    value_func=array_value_func,
    export_func=lambda input_types: {k: v for k, v in input_types.items() if k != "dtype"},
    dispatch_func=array_dispatch_func,
    native_func="array_t",
    doc="Construct an array from a memory pointer, shape, and data type.",
    group="Utility",
    export=False,
    is_differentiable=False,
)


def fixedarray_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return fixedarray(dtype=Scalar)

    dtype = arg_values["dtype"]
    shape = extract_tuple(arg_values["shape"], as_constant=True)

    if None in shape:
        raise RuntimeError("the `shape` argument must be specified as a constant when creating a fixed-size array")

    return fixedarray(dtype=dtype, shape=shape)


def fixedarray_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    # We're in the codegen stage where we emit the code calling the built-in.
    # Further validate the given argument values if needed and map them
    # to the underlying C++ function's runtime and template params.

    dtype = return_type.dtype
    shape = extract_tuple(args["shape"], as_constant=True)

    size = math.prod(shape)

    func_args = shape
    template_args = (size, dtype)
    return (func_args, template_args)


add_builtin(
    "empty",
    input_types={"shape": tuple[int, ...], "dtype": Any},
    value_func=fixedarray_value_func,
    export_func=lambda input_types: {},
    dispatch_func=fixedarray_dispatch_func,
    native_func="fixedarray_empty",
    doc="""Create a fixed-size array of the given shape and dtype, leaving its data uninitialized.

    Use it instead of :func:`~warp._src.lang.zeros` when every element is written before being read.

    .. warning::

        Use it with caution: reading an element before it is written is undefined behavior.""",
    group="Utility",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "empty",
    input_types={"shape": int, "dtype": Any},
    value_func=fixedarray_value_func,
    export_func=lambda input_types: {},
    dispatch_func=fixedarray_dispatch_func,
    native_func="fixedarray_empty",
    doc="""Create a fixed-size array of the given length and dtype, leaving its data uninitialized.

    Use it instead of :func:`~warp._src.lang.zeros` when every element is written before being read.

    .. warning::

        Use it with caution: reading an element before it is written is undefined behavior.""",
    group="Utility",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "zeros",
    input_types={"shape": tuple[int, ...], "dtype": Any},
    value_func=fixedarray_value_func,
    export_func=lambda input_types: {},
    dispatch_func=fixedarray_dispatch_func,
    native_func="fixedarray_zeros",
    doc="Create a zero-initialized fixed-size array of the given shape and dtype.",
    group="Utility",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "zeros",
    input_types={"shape": int, "dtype": Any},
    value_func=fixedarray_value_func,
    export_func=lambda input_types: {},
    dispatch_func=fixedarray_dispatch_func,
    native_func="fixedarray_zeros",
    doc="Create a zero-initialized fixed-size array of the given length and dtype.",
    group="Utility",
    export=False,
    is_differentiable=False,
)


# does argument checking and type propagation for address()
def address_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    arr_type = arg_types["arr"]
    idx_types = tuple(arg_types[x] for x in "ijkl" if arg_types.get(x, None) is not None)

    if not is_array(arr_type):
        raise RuntimeError("address() first argument must be an array")

    idx_count = len(idx_types)

    if idx_count != arr_type.ndim:
        raise RuntimeError(
            f"The number of indices provided ({idx_count}) does not match the array dimensions ({arr_type.ndim}) for array load"
        )

    # check index types
    for t in idx_types:
        if not type_is_int(t):
            raise RuntimeError(f"address() index arguments must be of integer type, got index of type {type_repr(t)}")

    return Reference(arr_type.dtype)


for array_type in array_types:
    add_builtin(
        "address",
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "k": Int, "l": Int},
        constraint=sametypes,
        defaults={"j": None, "k": None, "l": None},
        hidden=True,
        value_func=address_value_func,
        group="Utility",
    )


# does argument checking and type propagation for view()
def view_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    arr_type = arg_types["arr"]
    idx_types = tuple(arg_types[x] for x in "ijkl" if arg_types.get(x, None) is not None)

    if not is_array(arr_type):
        raise RuntimeError("view() first argument must be an array")

    idx_count = len(idx_types)
    if idx_count > arr_type.ndim:
        raise RuntimeError(
            f"Trying to create an array view with {idx_count} indices, "
            f"but the array only has {arr_type.ndim} dimension(s). "
            f"Ensure that the argument type on the function or kernel specifies "
            f"the expected number of dimensions, e.g.: def func(param: wp.array3d[float]): ..."
        )

    has_slice = any(is_slice(x) for x in idx_types)
    if has_slice:
        # check index types
        for t in idx_types:
            if not (type_is_int(t) or is_slice(t)):
                raise RuntimeError(
                    f"view() index arguments must be of integer or slice types, got index of type {type_repr(t)}"
                )

        # Each integer index collapses one dimension.
        int_count = sum(type_is_int(x) for x in idx_types)
        ndim = arr_type.ndim - int_count
    else:
        if idx_count == arr_type.ndim:
            raise RuntimeError("Expected to call `address()` instead of `view()`")

        # check index types
        for t in idx_types:
            if not type_is_int(t):
                raise RuntimeError(
                    f"view() index arguments must be of integer or slice types, got index of type {type_repr(t)}"
                )

        # create an array view with leading dimensions removed
        ndim = arr_type.ndim - idx_count

    dtype = arr_type.dtype
    if (
        matches_array_class(arr_type, fabricarray)
        or matches_array_class(arr_type, indexedfabricarray)
        or isinstance(arr_type, fixedarray)
    ):
        # fabric and fixed arrays: return array attribute as a regular array
        return array(dtype=dtype, ndim=ndim)

    return type(arr_type)(dtype=dtype, ndim=ndim)


for array_type in array_types:
    add_builtin(
        "view",
        input_types={
            "arr": array_type(dtype=Any),
            "i": Any,
            "j": Any,
            "k": Any,
            "l": Any,
        },
        defaults={
            "j": None,
            "k": None,
            "l": None,
        },
        constraint=sametypes,
        hidden=True,
        value_func=view_value_func,
        group="Utility",
    )


# does argument checking and type propagation for array_store()
def array_store_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    arr_type = arg_types["arr"]
    value_type = arg_types["value"]
    idx_types = tuple(arg_types[x] for x in "ijkl" if arg_types.get(x, None) is not None)

    if not is_array(arr_type):
        raise RuntimeError("array_store() first argument must be an array")

    idx_count = len(idx_types)

    if idx_count != arr_type.ndim:
        raise RuntimeError(
            f"The number of indices provided ({idx_count}) does not match the array dimensions ({arr_type.ndim}) for array store"
        )

    # check index types
    for t in idx_types:
        if not type_is_int(t):
            raise RuntimeError(
                f"array_store() index arguments must be of integer type, got index of type {type_repr(t)}"
            )

    # check value type
    if not types_equal(arr_type.dtype, value_type):
        raise RuntimeError(
            f"array_store() value argument type ({type_repr(value_type)}) must be of the same type as the array ({type_repr(arr_type.dtype)})"
        )

    return None


for array_type in array_types:
    add_builtin(
        "array_store",
        input_types={"arr": array_type(dtype=Any), "i": Int, "value": Any},
        constraint=sametypes,
        hidden=True,
        value_func=array_store_value_func,
        skip_replay=True,
        group="Utility",
    )
    add_builtin(
        "array_store",
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "value": Any},
        constraint=sametypes,
        hidden=True,
        value_func=array_store_value_func,
        skip_replay=True,
        group="Utility",
    )
    add_builtin(
        "array_store",
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "k": Int, "value": Any},
        constraint=sametypes,
        hidden=True,
        value_func=array_store_value_func,
        skip_replay=True,
        group="Utility",
    )
    add_builtin(
        "array_store",
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "k": Int, "l": Int, "value": Any},
        constraint=sametypes,
        hidden=True,
        value_func=array_store_value_func,
        skip_replay=True,
        group="Utility",
    )


# does argument checking for store()
def store_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    # we already stripped the Reference from the argument type prior to this call
    if not types_equal(arg_types["address"], arg_types["value"]):
        raise RuntimeError(
            f"store() value argument type ({arg_types['value']}) must be of the same type as the reference"
        )

    return None


def store_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    func_args = (Reference(args["address"]), args["value"])
    template_args = ()
    return (func_args, template_args)


add_builtin(
    "store",
    input_types={"address": Any, "value": Any},
    value_func=store_value_func,
    dispatch_func=store_dispatch_func,
    hidden=True,
    skip_replay=True,
    group="Utility",
    is_differentiable=False,
)


def load_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    func_args = (Reference(args["address"]),)
    template_args = ()
    return (func_args, template_args)


add_builtin(
    "load",
    input_types={"address": Any},
    value_func=lambda arg_types, arg_values: arg_types["address"],
    dispatch_func=load_dispatch_func,
    hidden=True,
    group="Utility",
    is_differentiable=False,
)


def load_element_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    func_args = (Reference(args["address"]), args["source"], args["ndim"])
    template_args = ()
    return (func_args, template_args)


# Loads an array element whose address was taken from ``source`` with ``ndim`` indices, so that it can
# be loaded as wide words when the array is aligned.
add_builtin(
    "load",
    input_types={"address": Any, "source": Any, "ndim": int},
    value_func=lambda arg_types, arg_values: arg_types["address"],
    dispatch_func=load_element_dispatch_func,
    hidden=True,
    group="Utility",
    is_differentiable=False,
)


SUPPORTED_ATOMIC_TYPES = (
    warp.int32,
    warp.int64,
    warp.uint32,
    warp.uint64,
    warp.float32,
    warp.float64,
)


def atomic_op_constraint(arg_types: Mapping[str, Any]):
    idx_types = tuple(arg_types[x] for x in "ijkl" if arg_types.get(x, None) is not None)
    return all(types_equal(idx_types[0], t) for t in idx_types[1:]) and arg_types["arr"].ndim == len(idx_types)


def create_atomic_op_value_func(op: str):
    def fn(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
        if arg_types is None:
            return Any

        arr_type = arg_types["arr"]
        value_type = arg_types["value"]
        idx_types = tuple(arg_types[x] for x in "ijkl" if arg_types.get(x, None) is not None)

        if not is_array(arr_type):
            raise RuntimeError(f"atomic_{op}() first argument must be an array")

        idx_count = len(idx_types)

        if idx_count < arr_type.ndim:
            raise RuntimeError(
                f"Num indices < num dimensions for atomic_{op}(), this is a codegen error, should have generated a view instead"
            )

        if idx_count > arr_type.ndim:
            raise RuntimeError(
                f"Num indices > num dimensions for atomic_{op}(), received {idx_count}, but array only has {arr_type.ndim}"
            )

        # check index types
        for t in idx_types:
            if not type_is_int(t):
                raise RuntimeError(
                    f"atomic_{op}() index arguments must be of integer type, got index of type {type_repr(t)}"
                )

        # check value type
        if not types_equal(arr_type.dtype, value_type):
            raise RuntimeError(
                f"atomic_{op}() value argument type ({type_repr(value_type)}) must be of the same type as the array ({type_repr(arr_type.dtype)})"
            )

        scalar_type = getattr(arr_type.dtype, "_wp_scalar_type_", arr_type.dtype)
        if op in ("add", "sub"):
            supported_atomic_types = (*SUPPORTED_ATOMIC_TYPES, warp.float16, warp.bfloat16)
            if not any(types_equal_generic(scalar_type, x) for x in supported_atomic_types):
                raise RuntimeError(
                    f"atomic_{op}() operations only work on arrays with [u]int32, [u]int64, float16, bfloat16, float32, or float64 "
                    f"as the underlying scalar types, but got {type_repr(arr_type.dtype)} (with scalar type {type_repr(scalar_type)})"
                )
        elif op in ("min", "max"):
            supported_atomic_types = (*SUPPORTED_ATOMIC_TYPES, warp.bfloat16)
            if not any(types_equal_generic(scalar_type, x) for x in supported_atomic_types):
                raise RuntimeError(
                    f"atomic_{op}() operations only work on arrays with [u]int32, [u]int64, bfloat16, float32, or float64 "
                    f"as the underlying scalar types, but got {type_repr(arr_type.dtype)} (with scalar type {type_repr(scalar_type)})"
                )
        elif op in ("cas", "exch"):
            if not any(types_equal_generic(scalar_type, x) for x in SUPPORTED_ATOMIC_TYPES):
                raise RuntimeError(
                    f"atomic_{op}() operations only work on arrays with [u]int32, [u]int64, float32, or float64 "
                    f"as the underlying scalar types, but got {type_repr(arr_type.dtype)} (with scalar type {type_repr(scalar_type)})"
                )
        elif op in ("and", "or", "xor"):
            supported_atomic_types = (warp.int32, warp.int64, warp.uint32, warp.uint64)
            if not any(types_equal_generic(scalar_type, x) for x in supported_atomic_types):
                raise RuntimeError(
                    f"atomic_{op}() operations only work on arrays with [u]int32 or [u]int64 "
                    f"as the underlying scalar types, but got {type_repr(arr_type.dtype)} (with scalar type {type_repr(scalar_type)})"
                )
        else:
            raise NotImplementedError

        return arr_type.dtype

    return fn


def atomic_op_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    # as this is a codegen callback, we can mark the fact that this func writes to an array here
    if warp._src.codegen.options.get("verify_autograd_array_access", False):
        arr = args["arr"]
        arr.mark_write()

    func_args = tuple(args.values())
    # we don't need to specify template arguments for atomic ops
    template_args = ()

    return (func_args, template_args)


for array_type in array_types:
    # don't list fixed or indexed array operations explicitly in docs
    hidden = array_type in (indexedarray, fixedarray)

    add_builtin(
        "atomic_add",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("add"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically adds ``value`` onto ``arr[i]`` and returns the original value of ``arr[i]``.

        This function is automatically invoked when using the syntax ``arr[i] += value``.""",
        group="Utility",
        skip_replay=True,
    )
    add_builtin(
        "atomic_add",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("add"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically adds ``value`` onto ``arr[i,j]`` and returns the original value of ``arr[i,j]``.

        This function is automatically invoked when using the syntax ``arr[i,j] += value``.""",
        group="Utility",
        skip_replay=True,
    )
    add_builtin(
        "atomic_add",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "k": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("add"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically adds ``value`` onto ``arr[i,j,k]`` and returns the original value of ``arr[i,j,k]``.

        This function is automatically invoked when using the syntax ``arr[i,j,k] += value``.""",
        group="Utility",
        skip_replay=True,
    )
    add_builtin(
        "atomic_add",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "k": Int, "l": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("add"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically adds ``value`` onto ``arr[i,j,k,l]`` and returns the original value of ``arr[i,j,k,l]``.

        This function is automatically invoked when using the syntax ``arr[i,j,k,l] += value``.""",
        group="Utility",
        skip_replay=True,
    )

    add_builtin(
        "atomic_sub",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("sub"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically subtract a value from an array element in place.

        For composite dtypes (vectors, matrices, quaternions, and transforms),
        the update is atomic only per component. Another thread can observe
        ``arr[i]`` with only some of its components updated.

        On GPU, concurrent floating-point updates to the same element are
        applied in an unspecified order, so rounding can make the result differ
        between runs. Enable deterministic mode for reproducible results; see
        :ref:`determinism`. In deterministic mode, compiling a kernel that uses
        the returned value raises :class:`~warp.WarpDeterminismError`.

        This function does not support ``float16`` or ``bfloat16`` on GPUs
        with compute capability below 7.0, or ``float64`` below 6.0. Kernels
        compiled for those GPUs skip these updates without raising an error.
        Use ``float32`` on those GPUs instead.

        Currently, the backward pass does not recompute the returned value,
        so gradients that depend on it are incorrect. If the backward pass
        needs the returned value, for example as an index, save it to an
        array in the forward pass and return it from a custom replay
        function; see :ref:`custom-replay-function`. Even with a custom
        replay function, autodiff treats the returned value as a constant,
        so ``arr`` receives no gradient from expressions that use it.

        Args:
            arr: Array containing the element to update. Its scalar type must be
                ``int32``, ``uint32``, ``int64``, ``uint64``, ``float16``,
                ``bfloat16``, ``float32``, or ``float64``.
            i: Index of the element to update.
            value: Amount to subtract. ``value`` must have the same dtype as
                ``arr``.

        Returns:
            The value of ``arr[i]`` before this update. For composite dtypes, the
            result may not equal any value that ``arr[i]`` held at a single
            point in time.""",
        group="Utility",
        skip_replay=True,
    )
    add_builtin(
        "atomic_sub",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("sub"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically subtract a value from an array element in place.

        See the ``wp.atomic_sub(arr, i, value)`` overload for dtype, atomicity,
        determinism, and autodiff details.

        Args:
            arr: Array containing the element to update.
            i: First index of the element.
            j: Second index of the element.
            value: Amount to subtract. ``value`` must have the same dtype as
                ``arr``.

        Returns:
            The value of ``arr[i,j]`` before this update.""",
        group="Utility",
        skip_replay=True,
    )
    add_builtin(
        "atomic_sub",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "k": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("sub"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically subtract a value from an array element in place.

        See the ``wp.atomic_sub(arr, i, value)`` overload for dtype, atomicity,
        determinism, and autodiff details.

        Args:
            arr: Array containing the element to update.
            i: First index of the element.
            j: Second index of the element.
            k: Third index of the element.
            value: Amount to subtract. ``value`` must have the same dtype as
                ``arr``.

        Returns:
            The value of ``arr[i,j,k]`` before this update.""",
        group="Utility",
        skip_replay=True,
    )
    add_builtin(
        "atomic_sub",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "k": Int, "l": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("sub"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically subtract a value from an array element in place.

        See the ``wp.atomic_sub(arr, i, value)`` overload for dtype, atomicity,
        determinism, and autodiff details.

        Args:
            arr: Array containing the element to update.
            i: First index of the element.
            j: Second index of the element.
            k: Third index of the element.
            l: Fourth index of the element.
            value: Amount to subtract. ``value`` must have the same dtype as
                ``arr``.

        Returns:
            The value of ``arr[i,j,k,l]`` before this update.""",
        group="Utility",
        skip_replay=True,
    )

    add_builtin(
        "atomic_min",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("min"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Compute the minimum of ``value`` and ``arr[i]``, atomically update the array, and return the old value.

        The operation is only atomic on a per-component basis for vectors and matrices.""",
        group="Utility",
        skip_replay=True,
    )
    add_builtin(
        "atomic_min",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("min"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Compute the minimum of ``value`` and ``arr[i,j]``, atomically update the array, and return the old value.

        The operation is only atomic on a per-component basis for vectors and matrices.""",
        group="Utility",
        skip_replay=True,
    )
    add_builtin(
        "atomic_min",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "k": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("min"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Compute the minimum of ``value`` and ``arr[i,j,k]``, atomically update the array, and return the old value.

        The operation is only atomic on a per-component basis for vectors and matrices.""",
        group="Utility",
        skip_replay=True,
    )
    add_builtin(
        "atomic_min",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "k": Int, "l": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("min"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Compute the minimum of ``value`` and ``arr[i,j,k,l]``, atomically update the array, and return the old value.

        The operation is only atomic on a per-component basis for vectors and matrices.""",
        group="Utility",
        skip_replay=True,
    )

    add_builtin(
        "atomic_max",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("max"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Compute the maximum of ``value`` and ``arr[i]``, atomically update the array, and return the old value.

        The operation is only atomic on a per-component basis for vectors and matrices.""",
        group="Utility",
        skip_replay=True,
    )
    add_builtin(
        "atomic_max",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("max"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Compute the maximum of ``value`` and ``arr[i,j]``, atomically update the array, and return the old value.

        The operation is only atomic on a per-component basis for vectors and matrices.""",
        group="Utility",
        skip_replay=True,
    )
    add_builtin(
        "atomic_max",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "k": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("max"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Compute the maximum of ``value`` and ``arr[i,j,k]``, atomically update the array, and return the old value.

        The operation is only atomic on a per-component basis for vectors and matrices.""",
        group="Utility",
        skip_replay=True,
    )
    add_builtin(
        "atomic_max",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "k": Int, "l": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("max"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Compute the maximum of ``value`` and ``arr[i,j,k,l]``, atomically update the array, and return the old value.

        The operation is only atomic on a per-component basis for vectors and matrices.""",
        group="Utility",
        skip_replay=True,
    )

    add_builtin(
        "atomic_cas",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "compare": Any, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("cas"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically compare and swap ``value`` with ``arr[i]`` if ``arr[i]`` equals ``compare``, and return the old value.

        For float32 and float64, comparison uses bitwise equality rather than numerical equality.

        The operation is only atomic on a per-component basis for vectors and matrices.""",
        group="Utility",
        skip_replay=True,
        is_differentiable=False,
    )
    add_builtin(
        "atomic_cas",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "compare": Any, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("cas"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically compare and swap ``value`` with ``arr[i,j]`` if ``arr[i,j]`` equals ``compare``, and return the old value.

        For float32 and float64, comparison uses bitwise equality rather than numerical equality.

        The operation is only atomic on a per-component basis for vectors and matrices.""",
        group="Utility",
        skip_replay=True,
        is_differentiable=False,
    )
    add_builtin(
        "atomic_cas",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "k": Int, "compare": Any, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("cas"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically compare and swap ``value`` with ``arr[i,j,k]`` if ``arr[i,j,k]`` equals ``compare``, and return the old value.

        For float32 and float64, comparison uses bitwise equality rather than numerical equality.

        The operation is only atomic on a per-component basis for vectors and matrices.""",
        group="Utility",
        skip_replay=True,
        is_differentiable=False,
    )
    add_builtin(
        "atomic_cas",
        hidden=hidden,
        input_types={
            "arr": array_type(dtype=Any),
            "i": Int,
            "j": Int,
            "k": Int,
            "l": Int,
            "compare": Any,
            "value": Any,
        },
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("cas"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically compare and swap ``value`` with ``arr[i,j,k,l]`` if ``arr[i,j,k,l]`` equals ``compare``, and return the old value.

        For float32 and float64, comparison uses bitwise equality rather than numerical equality.

        The operation is only atomic on a per-component basis for vectors and matrices.""",
        group="Utility",
        skip_replay=True,
        is_differentiable=False,
    )

    add_builtin(
        "atomic_exch",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("exch"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically exchange ``value`` with ``arr[i]`` and return the old value.

        The operation is only atomic on a per-component basis for vectors and matrices.""",
        group="Utility",
        skip_replay=True,
        is_differentiable=False,
    )
    add_builtin(
        "atomic_exch",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("exch"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically exchange ``value`` with ``arr[i,j]`` and return the old value.

        The operation is only atomic on a per-component basis for vectors and matrices.""",
        group="Utility",
        skip_replay=True,
        is_differentiable=False,
    )
    add_builtin(
        "atomic_exch",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "k": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("exch"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically exchange ``value`` with ``arr[i,j,k]`` and return the old value.

        The operation is only atomic on a per-component basis for vectors and matrices.""",
        group="Utility",
        skip_replay=True,
        is_differentiable=False,
    )
    add_builtin(
        "atomic_exch",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "k": Int, "l": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("exch"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically exchange ``value`` with ``arr[i,j,k,l]`` and return the old value.

        The operation is only atomic on a per-component basis for vectors and matrices.""",
        group="Utility",
        skip_replay=True,
        is_differentiable=False,
    )

    add_builtin(
        "atomic_and",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("and"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically performs a bitwise AND between ``value`` and ``arr[i]``, atomically update the array, and return the old value.

        This function is automatically invoked when using the syntax ``arr[i] &= value``.""",
        group="Utility",
        skip_replay=True,
        is_differentiable=False,
    )
    add_builtin(
        "atomic_and",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("and"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically performs a bitwise AND between ``value`` and ``arr[i,j]``, atomically update the array, and return the old value.

        This function is automatically invoked when using the syntax ``arr[i,j] &= value``.""",
        group="Utility",
        skip_replay=True,
        is_differentiable=False,
    )
    add_builtin(
        "atomic_and",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "k": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("and"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically performs a bitwise AND between ``value`` and ``arr[i,j,k]``, atomically update the array, and return the old value.

        This function is automatically invoked when using the syntax ``arr[i,j,k] &= value``.""",
        group="Utility",
        skip_replay=True,
        is_differentiable=False,
    )
    add_builtin(
        "atomic_and",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "k": Int, "l": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("and"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically performs a bitwise AND between ``value`` and ``arr[i,j,k,l]``, atomically update the array, and return the old value.

        This function is automatically invoked when using the syntax ``arr[i,j,k,l] &= value``.""",
        group="Utility",
        skip_replay=True,
        is_differentiable=False,
    )

    add_builtin(
        "atomic_or",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("or"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically performs a bitwise OR between ``value`` and ``arr[i]``, atomically update the array, and return the old value.

        This function is automatically invoked when using the syntax ``arr[i] |= value``.""",
        group="Utility",
        skip_replay=True,
        is_differentiable=False,
    )
    add_builtin(
        "atomic_or",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("or"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically performs a bitwise OR between ``value`` and ``arr[i,j]``, atomically update the array, and return the old value.

        This function is automatically invoked when using the syntax ``arr[i,j] |= value``.""",
        group="Utility",
        skip_replay=True,
        is_differentiable=False,
    )
    add_builtin(
        "atomic_or",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "k": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("or"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically performs a bitwise OR between ``value`` and ``arr[i,j,k]``, atomically update the array, and return the old value.

        This function is automatically invoked when using the syntax ``arr[i,j,k] |= value``.""",
        group="Utility",
        skip_replay=True,
        is_differentiable=False,
    )
    add_builtin(
        "atomic_or",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "k": Int, "l": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("or"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically performs a bitwise OR between ``value`` and ``arr[i,j,k,l]``, atomically update the array, and return the old value.

        This function is automatically invoked when using the syntax ``arr[i,j,k,l] |= value``.""",
        group="Utility",
        skip_replay=True,
        is_differentiable=False,
    )

    add_builtin(
        "atomic_xor",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("xor"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically performs a bitwise XOR between ``value`` and ``arr[i]``, atomically update the array, and return the old value.

        This function is automatically invoked when using the syntax ``arr[i] ^= value``.""",
        group="Utility",
        skip_replay=True,
        is_differentiable=False,
    )
    add_builtin(
        "atomic_xor",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("xor"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically performs a bitwise XOR between ``value`` and ``arr[i,j]``, atomically update the array, and return the old value.

        This function is automatically invoked when using the syntax ``arr[i,j] ^= value``.""",
        group="Utility",
        skip_replay=True,
        is_differentiable=False,
    )
    add_builtin(
        "atomic_xor",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "k": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("xor"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically performs a bitwise XOR between ``value`` and ``arr[i,j,k]``, atomically update the array, and return the old value.

        This function is automatically invoked when using the syntax ``arr[i,j,k] ^= value``.""",
        group="Utility",
        skip_replay=True,
        is_differentiable=False,
    )
    add_builtin(
        "atomic_xor",
        hidden=hidden,
        input_types={"arr": array_type(dtype=Any), "i": Int, "j": Int, "k": Int, "l": Int, "value": Any},
        constraint=atomic_op_constraint,
        value_func=create_atomic_op_value_func("xor"),
        dispatch_func=atomic_op_dispatch_func,
        doc="""Atomically performs a bitwise XOR between ``value`` and ``arr[i,j,k,l]``, atomically update the array, and return the old value.

        This function is automatically invoked when using the syntax ``arr[i,j,k,l] ^= value``.""",
        group="Utility",
        skip_replay=True,
        is_differentiable=False,
    )


# used to index into builtin types, i.e.: y = vec3[1]
def vector_extract_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    vec_type = arg_types["a"]
    idx_type = arg_types["i"]

    if isinstance(idx_type, slice_t):
        length = idx_type.get_length(vec_type._length_)
        return vector(length=length, dtype=vec_type._wp_scalar_type_)

    return vec_type._wp_scalar_type_


def vector_extract_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    func_args = tuple(args.values())
    template_args = getattr(return_type, "_shape_", ())
    return (func_args, template_args)


add_builtin(
    "extract",
    input_types={"a": vector(length=Any, dtype=Scalar), "i": Any},
    value_func=vector_extract_value_func,
    dispatch_func=vector_extract_dispatch_func,
    export=False,
    hidden=True,
    group="Utility",
)
# Bool vector extract (bool is not part of Scalar)
add_builtin(
    "extract",
    input_types={"a": vector(length=Any, dtype=bool), "i": Any},
    value_func=vector_extract_value_func,
    dispatch_func=vector_extract_dispatch_func,
    export=False,
    hidden=True,
    group="Utility",
)
add_builtin(
    "extract",
    input_types={"a": quaternion(dtype=Float), "i": Any},
    value_func=vector_extract_value_func,
    dispatch_func=vector_extract_dispatch_func,
    export=False,
    hidden=True,
    group="Utility",
)
add_builtin(
    "extract",
    input_types={"a": transformation(dtype=Float), "i": Any},
    value_func=vector_extract_value_func,
    dispatch_func=vector_extract_dispatch_func,
    export=False,
    hidden=True,
    group="Utility",
)


def matrix_extract_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    mat_type = arg_types["a"]
    idx_types = tuple(arg_types[x] for x in "ij" if arg_types.get(x, None) is not None)

    # Compute the resulting shape from the slicing, with -1 being simple indexing.
    shape = tuple(
        idx.get_length(mat_type._shape_[i]) if isinstance(idx, slice_t) else -1 for i, idx in enumerate(idx_types)
    )

    # Append any non indexed slice.
    for i in range(len(idx_types), len(mat_type._shape_)):
        shape += (mat_type._shape_[i],)

    # Count how many dimensions the output value will have.
    ndim = sum(1 for x in shape if x >= 0)

    if ndim == 0:
        return mat_type._wp_scalar_type_

    if ndim == 1:
        length = shape[0] if shape[0] != -1 else shape[1]
        return vector(length=length, dtype=mat_type._wp_scalar_type_)

    # When a matrix dimension is 0, all other dimensions are also expected to be 0.
    if any(x == 0 for x in shape):
        shape = (0,) * len(shape)

    return matrix(shape=shape, dtype=mat_type._wp_scalar_type_)


def matrix_extract_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    idx_types = tuple(args[x].type for x in "ij" if args.get(x, None) is not None)
    has_slice = any(isinstance(x, slice_t) for x in idx_types)

    func_args = tuple(args.values())
    template_args = getattr(return_type, "_shape_", ()) if has_slice else ()
    return (func_args, template_args)


add_builtin(
    "extract",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "i": Any},
    value_func=matrix_extract_value_func,
    dispatch_func=matrix_extract_dispatch_func,
    export=False,
    hidden=True,
    group="Utility",
)
add_builtin(
    "extract",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "i": Any, "j": Any},
    value_func=matrix_extract_value_func,
    dispatch_func=matrix_extract_dispatch_func,
    export=False,
    hidden=True,
    group="Utility",
)
# Bool matrix extract (bool is not part of Scalar)
add_builtin(
    "extract",
    input_types={"a": matrix(shape=(Any, Any), dtype=bool), "i": Any},
    value_func=matrix_extract_value_func,
    dispatch_func=matrix_extract_dispatch_func,
    export=False,
    hidden=True,
    group="Utility",
)
add_builtin(
    "extract",
    input_types={"a": matrix(shape=(Any, Any), dtype=bool), "i": Any, "j": Any},
    value_func=matrix_extract_value_func,
    dispatch_func=matrix_extract_dispatch_func,
    export=False,
    hidden=True,
    group="Utility",
)

add_builtin(
    "extract",
    input_types={"s": shape_t, "i": int},
    value_type=int,
    hidden=True,
    group="Utility",
    is_differentiable=False,
)


def vector_index_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    vec_type = arg_types["a"]
    value_type = vec_type._wp_scalar_type_

    return Reference(value_type)


def vector_index_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    func_args = (Reference(args["a"]), args["i"])
    template_args = ()
    return (func_args, template_args)


def matrix_ij_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    mat_type = arg_types["a"]
    value_type = mat_type._wp_scalar_type_

    return Reference(value_type)


def matrix_ij_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    func_args = (Reference(args["a"]), args["i"], args["j"])
    template_args = ()
    return (func_args, template_args)


# implements &vector[index]
add_builtin(
    "index",
    input_types={"a": vector(length=Any, dtype=Scalar), "i": Int},
    value_func=vector_index_value_func,
    dispatch_func=vector_index_dispatch_func,
    hidden=True,
    group="Utility",
    skip_replay=True,
    is_differentiable=False,
)
# implements &bool_vector[index] (bool is not part of Scalar)
add_builtin(
    "index",
    input_types={"a": vector(length=Any, dtype=bool), "i": Int},
    value_func=vector_index_value_func,
    dispatch_func=vector_index_dispatch_func,
    hidden=True,
    group="Utility",
    skip_replay=True,
    is_differentiable=False,
)
# implements &quaternion[index]
add_builtin(
    "index",
    input_types={"a": quaternion(dtype=Float), "i": Int},
    value_func=vector_index_value_func,
    dispatch_func=vector_index_dispatch_func,
    hidden=True,
    group="Utility",
    skip_replay=True,
    is_differentiable=False,
)
# implements &transformation[index]
add_builtin(
    "index",
    input_types={"a": transformation(dtype=Float), "i": Int},
    value_func=vector_index_value_func,
    dispatch_func=vector_index_dispatch_func,
    hidden=True,
    group="Utility",
    skip_replay=True,
    is_differentiable=False,
)
# implements &(*vector)[index]
add_builtin(
    "indexref",
    input_types={"a": vector(length=Any, dtype=Scalar), "i": Int},
    value_func=vector_index_value_func,
    dispatch_func=vector_index_dispatch_func,
    hidden=True,
    group="Utility",
    skip_replay=True,
    is_differentiable=False,
)
# implements &(*bool_vector)[index] (bool is not part of Scalar)
add_builtin(
    "indexref",
    input_types={"a": vector(length=Any, dtype=bool), "i": Int},
    value_func=vector_index_value_func,
    dispatch_func=vector_index_dispatch_func,
    hidden=True,
    group="Utility",
    skip_replay=True,
    is_differentiable=False,
)


def matrix_index_row_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    mat_type = arg_types["a"]
    row_type = mat_type._wp_row_type_

    return Reference(row_type)


def matrix_index_row_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    """Return native arguments for matrix row-reference indexing."""
    func_args = (Reference(args["a"]), args["i"])
    template_args = ()
    return (func_args, template_args)


# implements &(*matrix)[i] = row
add_builtin(
    "indexref",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "i": Int},
    value_func=matrix_index_row_value_func,
    dispatch_func=matrix_index_row_dispatch_func,
    hidden=True,
    group="Utility",
    skip_replay=True,
    is_differentiable=False,
)
# implements &(*bool_matrix)[i] = bool_row (bool is not part of Scalar)
add_builtin(
    "indexref",
    input_types={"a": matrix(shape=(Any, Any), dtype=bool), "i": Int},
    value_func=matrix_index_row_value_func,
    dispatch_func=matrix_index_row_dispatch_func,
    hidden=True,
    group="Utility",
    skip_replay=True,
    is_differentiable=False,
)
# implements &(*matrix)[i, j]
add_builtin(
    "indexref",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "i": Int, "j": Int},
    value_func=matrix_ij_value_func,
    dispatch_func=matrix_ij_dispatch_func,
    hidden=True,
    group="Utility",
    skip_replay=True,
    is_differentiable=False,
)
# implements &(*bool_matrix)[i, j] (bool is not part of Scalar)
add_builtin(
    "indexref",
    input_types={"a": matrix(shape=(Any, Any), dtype=bool), "i": Int, "j": Int},
    value_func=matrix_ij_value_func,
    dispatch_func=matrix_ij_dispatch_func,
    hidden=True,
    group="Utility",
    skip_replay=True,
    is_differentiable=False,
)
# implements &(*quaternion)[index]
add_builtin(
    "indexref",
    input_types={"a": quaternion(dtype=Float), "i": Int},
    value_func=vector_index_value_func,
    dispatch_func=vector_index_dispatch_func,
    hidden=True,
    group="Utility",
    skip_replay=True,
    is_differentiable=False,
)
# implements &(*transformation)[index]
add_builtin(
    "indexref",
    input_types={"a": transformation(dtype=Float), "i": Int},
    value_func=vector_index_value_func,
    dispatch_func=vector_index_dispatch_func,
    hidden=True,
    group="Utility",
    skip_replay=True,
    is_differentiable=False,
)


def vector_assign_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    vec = args["a"].type
    idx = args["i"].type
    value_type = strip_reference(args["value"].type)

    if isinstance(idx, slice_t):
        length = idx.get_length(vec._length_)

        if type_is_vector(value_type):
            if not types_equal(value_type._wp_scalar_type_, vec._wp_scalar_type_):
                raise ValueError(
                    f"The provided vector is expected to be of length {length} with dtype {type_repr(vec._wp_scalar_type_)}."
                )
            if value_type._length_ != length:
                raise ValueError(
                    f"The length of the provided vector ({args['value'].type._length_}) isn't compatible with the given slice (expected {length})."
                )
            template_args = (length,)
        else:
            # Disallow broadcasting.
            raise ValueError(
                f"The provided value is expected to be a vector of length {length}, with dtype {type_repr(vec._wp_scalar_type_)}."
            )
    else:
        if not types_equal(value_type, vec._wp_scalar_type_):
            raise ValueError(
                f"The provided value is expected to be a scalar of type {type_repr(vec._wp_scalar_type_)}."
            )
        template_args = ()

    func_args = tuple(args.values())
    return (func_args, template_args)


# implements vector[index] = value
add_builtin(
    "assign_inplace",
    input_types={"a": vector(length=Any, dtype=Scalar), "i": Any, "value": Any},
    value_type=None,
    dispatch_func=vector_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
)

# Bool vector assign_inplace (bool is not part of Scalar)
add_builtin(
    "assign_inplace",
    input_types={"a": vector(length=Any, dtype=bool), "i": Any, "value": Any},
    value_type=None,
    dispatch_func=vector_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
)

# implements quaternion[index] = value
add_builtin(
    "assign_inplace",
    input_types={"a": quaternion(dtype=Float), "i": Any, "value": Any},
    value_type=None,
    dispatch_func=vector_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
)
# implements transformation[index] = value
add_builtin(
    "assign_inplace",
    input_types={"a": transformation(dtype=Float), "i": Any, "value": Any},
    value_type=None,
    dispatch_func=vector_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
)


def vector_assign_copy_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    vec_type = arg_types["a"]
    return vec_type


# implements vector[index] = value, performs a copy internally if wp.config.enable_vector_component_overwrites is True
add_builtin(
    "assign_copy",
    input_types={"a": vector(length=Any, dtype=Scalar), "i": Any, "value": Any},
    value_func=vector_assign_copy_value_func,
    dispatch_func=vector_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
)

# Bool vector assign_copy (bool is not part of Scalar)
add_builtin(
    "assign_copy",
    input_types={"a": vector(length=Any, dtype=bool), "i": Any, "value": Any},
    value_func=vector_assign_copy_value_func,
    dispatch_func=vector_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
)

# implements quaternion[index] = value, performs a copy internally if wp.config.enable_vector_component_overwrites is True
add_builtin(
    "assign_copy",
    input_types={"a": quaternion(dtype=Float), "i": Any, "value": Any},
    value_func=vector_assign_copy_value_func,
    dispatch_func=vector_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
)

# implements transformation[index] = value, performs a copy internally if wp.config.enable_vector_component_overwrites is True
add_builtin(
    "assign_copy",
    input_types={"a": transformation(dtype=Float), "i": Any, "value": Any},
    value_func=vector_assign_copy_value_func,
    dispatch_func=vector_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
)

# implements vector[idx] += scalar
add_builtin(
    "add_inplace",
    input_types={"a": vector(length=Any, dtype=Scalar), "i": Any, "value": Any},
    value_type=None,
    dispatch_func=vector_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
)

# implements quaternion[idx] += scalar
add_builtin(
    "add_inplace",
    input_types={"a": quaternion(dtype=Float), "i": Any, "value": Any},
    value_type=None,
    dispatch_func=vector_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
)

# implements transformation[idx] += scalar
add_builtin(
    "add_inplace",
    input_types={"a": transformation(dtype=Float), "i": Any, "value": Any},
    value_type=None,
    dispatch_func=vector_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
)

# implements transformation.p += vec3
add_builtin(
    "transform_add_inplace",
    input_types={"a": transformation(dtype=Float), "value": vector(length=3, dtype=Float)},
    value_type=None,
    hidden=True,
    export=False,
    group="Utility",
)

# implements vector[idx] -= scalar
add_builtin(
    "sub_inplace",
    input_types={"a": vector(length=Any, dtype=Scalar), "i": Any, "value": Any},
    value_type=None,
    dispatch_func=vector_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
)

# implements quaternion[idx] -= scalar
add_builtin(
    "sub_inplace",
    input_types={"a": quaternion(dtype=Float), "i": Any, "value": Any},
    value_type=None,
    dispatch_func=vector_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
)

# implements transformation[idx] -= scalar
add_builtin(
    "sub_inplace",
    input_types={"a": transformation(dtype=Float), "i": Any, "value": Any},
    value_type=None,
    dispatch_func=vector_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
)

# implements transformation.p -= vec3
add_builtin(
    "transform_sub_inplace",
    input_types={"a": transformation(dtype=Float), "value": vector(length=3, dtype=Float)},
    value_type=None,
    hidden=True,
    export=False,
    group="Utility",
)


# implements vector[idx] &= scalar
add_builtin(
    "bit_and_inplace",
    input_types={"a": vector(length=Any, dtype=Scalar), "i": Any, "value": Any},
    value_type=None,
    dispatch_func=vector_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
    is_differentiable=False,
)

# implements vector[idx] |= scalar
add_builtin(
    "bit_or_inplace",
    input_types={"a": vector(length=Any, dtype=Scalar), "i": Any, "value": Any},
    value_type=None,
    dispatch_func=vector_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
    is_differentiable=False,
)

# implements vector[idx] ^= scalar
add_builtin(
    "bit_xor_inplace",
    input_types={"a": vector(length=Any, dtype=Scalar), "i": Any, "value": Any},
    value_type=None,
    dispatch_func=vector_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
    is_differentiable=False,
)


# implements &matrix[i] = row
add_builtin(
    "index",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "i": int},
    value_func=matrix_index_row_value_func,
    hidden=True,
    group="Utility",
    skip_replay=True,
    is_differentiable=False,
)
# implements &bool_matrix[i] = bool_row (bool is not part of Scalar)
add_builtin(
    "index",
    input_types={"a": matrix(shape=(Any, Any), dtype=bool), "i": int},
    value_func=matrix_index_row_value_func,
    hidden=True,
    group="Utility",
    skip_replay=True,
    is_differentiable=False,
)


def matrix_index_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    mat_type = arg_types["a"]
    value_type = mat_type._wp_scalar_type_

    return Reference(value_type)


# implements &matrix[i,j] = scalar
add_builtin(
    "index",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "i": int, "j": int},
    value_func=matrix_index_value_func,
    hidden=True,
    group="Utility",
    skip_replay=True,
    is_differentiable=False,
)
# implements &bool_matrix[i,j] = bool (bool is not part of Scalar)
add_builtin(
    "index",
    input_types={"a": matrix(shape=(Any, Any), dtype=bool), "i": int, "j": int},
    value_func=matrix_index_value_func,
    hidden=True,
    group="Utility",
    skip_replay=True,
    is_differentiable=False,
)


def matrix_vector_sametype(arg_types: Mapping[str, Any]):
    mat_size = arg_types["a"]._shape_[1]
    vec_size = arg_types["value"]._length_
    mat_type = arg_types["a"]._type_
    vec_type = arg_types["value"]._type_
    return mat_size == vec_size and mat_type == vec_type


def matrix_assign_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    mat = args["a"].type
    value_type = strip_reference(args["value"].type)

    idxs = tuple(args[x].type for x in "ij" if args.get(x, None) is not None)
    has_slice = any(isinstance(x, slice_t) for x in idxs)

    if has_slice:
        # Compute the resulting shape from the slicing, with -1 being simple indexing.
        shape = tuple(idx.get_length(mat._shape_[i]) if isinstance(idx, slice_t) else -1 for i, idx in enumerate(idxs))

        # Append any non indexed slice.
        for i in range(len(idxs), len(mat._shape_)):
            shape += (mat._shape_[i],)

        # Count how many dimensions the output value will have.
        ndim = sum(1 for x in shape if x >= 0)

        if ndim == 1:
            length = shape[0] if shape[0] != -1 else shape[1]

            if type_is_vector(value_type):
                if not types_equal(value_type._wp_scalar_type_, mat._wp_scalar_type_):
                    raise ValueError(
                        f"The provided vector is expected to be of length {length} with dtype {type_repr(mat._wp_scalar_type_)}."
                    )

                if value_type._length_ != length:
                    raise ValueError(
                        f"The length of the provided vector ({value_type._length_}) isn't compatible with the given slice (expected {length})."
                    )

                template_args = (length,)
            else:
                # Disallow broadcasting.
                raise ValueError(
                    f"The provided value is expected to be a vector of length {length}, with dtype {type_repr(mat._wp_scalar_type_)}."
                )
        else:
            # When a matrix dimension is 0, all other dimensions are also expected to be 0.
            if any(x == 0 for x in shape):
                shape = (0,) * len(shape)

            if type_is_matrix(value_type):
                if not types_equal(value_type._wp_scalar_type_, mat._wp_scalar_type_):
                    raise ValueError(
                        f"The provided matrix is expected to be of shape {shape} with dtype {type_repr(mat._wp_scalar_type_)}."
                    )

                if value_type._shape_ != shape:
                    raise ValueError(
                        f"The shape of the provided matrix ({value_type._shape_}) isn't compatible with the given slice (expected {shape})."
                    )

                template_args = shape
            else:
                # Disallow broadcasting.
                raise ValueError(
                    f"The provided value is expected to be a matrix of shape {shape}, with dtype {type_repr(mat._wp_scalar_type_)}."
                )
    elif len(idxs) == 1:
        if not type_is_vector(value_type) or not types_equal(value_type._wp_scalar_type_, mat._wp_scalar_type_):
            raise ValueError(
                f"The provided value is expected to be a vector of length {mat._shape_[1]}, with dtype {type_repr(mat._wp_scalar_type_)}."
            )

        if value_type._length_ != mat._shape_[1]:
            raise ValueError(
                f"The length of the provided vector ({value_type._length_}) isn't compatible with the given slice (expected {mat._shape_[1]})."
            )

        template_args = ()
    elif len(idxs) == 2:
        if not types_equal(value_type, mat._wp_scalar_type_):
            raise ValueError(
                f"The provided value is expected to be a scalar of type {type_repr(mat._wp_scalar_type_)}."
            )

        template_args = ()
    else:
        raise RuntimeError(f"Matrix assignment expects one or two indices, got {len(idxs)}")

    func_args = tuple(args.values())
    return (func_args, template_args)


# implements matrix[i] = value
add_builtin(
    "assign_inplace",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "i": Any, "value": Any},
    constraint=matrix_vector_sametype,
    value_type=None,
    dispatch_func=matrix_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
)
# implements bool_matrix[i] = bool_row (bool is not part of Scalar)
add_builtin(
    "assign_inplace",
    input_types={"a": matrix(shape=(Any, Any), dtype=bool), "i": Any, "value": Any},
    constraint=matrix_vector_sametype,
    value_type=None,
    dispatch_func=matrix_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
)

# implements matrix[i,j] = value
add_builtin(
    "assign_inplace",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "i": Any, "j": Any, "value": Any},
    value_type=None,
    dispatch_func=matrix_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
)
# implements bool_matrix[i,j] = bool (bool is not part of Scalar)
add_builtin(
    "assign_inplace",
    input_types={"a": matrix(shape=(Any, Any), dtype=bool), "i": Any, "j": Any, "value": Any},
    value_type=None,
    dispatch_func=matrix_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
)


def matrix_assign_copy_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    mat_type = arg_types["a"]
    return mat_type


# implements matrix[i] = value
add_builtin(
    "assign_copy",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "i": Any, "value": Any},
    value_func=matrix_assign_copy_value_func,
    dispatch_func=matrix_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
)
# implements bool_matrix[i] = bool_row (bool is not part of Scalar)
add_builtin(
    "assign_copy",
    input_types={"a": matrix(shape=(Any, Any), dtype=bool), "i": Any, "value": Any},
    value_func=matrix_assign_copy_value_func,
    dispatch_func=matrix_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
)

# implements matrix[i,j] = value
add_builtin(
    "assign_copy",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "i": Any, "j": Any, "value": Any},
    value_func=matrix_assign_copy_value_func,
    dispatch_func=matrix_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
)
# implements bool_matrix[i,j] = bool (bool is not part of Scalar)
add_builtin(
    "assign_copy",
    input_types={"a": matrix(shape=(Any, Any), dtype=bool), "i": Any, "j": Any, "value": Any},
    value_func=matrix_assign_copy_value_func,
    dispatch_func=matrix_assign_dispatch_func,
    hidden=True,
    export=False,
    group="Utility",
)

# implements matrix[i] += value
add_builtin(
    "add_inplace",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "i": Any, "value": Any},
    constraint=matrix_vector_sametype,
    value_type=None,
    hidden=True,
    export=False,
    group="Utility",
)


# implements matrix[i,j] += value
add_builtin(
    "add_inplace",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "i": Any, "j": Any, "value": Any},
    value_type=None,
    hidden=True,
    export=False,
    group="Utility",
)


# implements matrix[i] -= value
add_builtin(
    "sub_inplace",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "i": Any, "value": Any},
    value_type=None,
    hidden=True,
    export=False,
    group="Utility",
)


# implements matrix[i,j] -= value
add_builtin(
    "sub_inplace",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "i": Any, "j": Any, "value": Any},
    value_type=None,
    hidden=True,
    export=False,
    group="Utility",
)


# implements matrix[i] &= value
add_builtin(
    "bit_and_inplace",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "i": Any, "value": Any},
    value_type=None,
    hidden=True,
    export=False,
    group="Utility",
    is_differentiable=False,
)


# implements matrix[i,j] &= value
add_builtin(
    "bit_and_inplace",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "i": Any, "j": Any, "value": Any},
    value_type=None,
    hidden=True,
    export=False,
    group="Utility",
    is_differentiable=False,
)


# implements matrix[i] |= value
add_builtin(
    "bit_or_inplace",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "i": Any, "value": Any},
    value_type=None,
    hidden=True,
    export=False,
    group="Utility",
    is_differentiable=False,
)


# implements matrix[i,j] |= value
add_builtin(
    "bit_or_inplace",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "i": Any, "j": Any, "value": Any},
    value_type=None,
    hidden=True,
    export=False,
    group="Utility",
    is_differentiable=False,
)


# implements matrix[i] ^= value
add_builtin(
    "bit_xor_inplace",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "i": Any, "value": Any},
    value_type=None,
    hidden=True,
    export=False,
    group="Utility",
    is_differentiable=False,
)


# implements matrix[i,j] ^= value
add_builtin(
    "bit_xor_inplace",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "i": Any, "j": Any, "value": Any},
    value_type=None,
    hidden=True,
    export=False,
    group="Utility",
    is_differentiable=False,
)


for t in scalar_types + vector_types + (bool,):
    if "vec" in t.__name__ or "mat" in t.__name__:
        continue

    add_builtin(
        "expect_eq",
        input_types={"a": t, "b": t},
        value_type=None,
        doc="Print an error to stdout if ``a`` and ``b`` are not equal.",
        group="Utility",
        hidden=True,
        is_differentiable=False,
    )

    add_builtin(
        "expect_neq",
        input_types={"a": t, "b": t},
        value_type=None,
        doc="Print an error to stdout if ``a`` and ``b`` are not equal.",
        group="Utility",
        hidden=True,
        export=False,
        is_differentiable=False,
    )


def expect_eq_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if not types_equal(arg_types["a"], arg_types["b"]):
        raise RuntimeError("Can't test equality for objects with different types")

    return None


add_builtin(
    "expect_eq",
    input_types={"a": vector(length=Any, dtype=Scalar), "b": vector(length=Any, dtype=Scalar)},
    constraint=sametypes,
    value_func=expect_eq_value_func,
    doc="Print an error to stdout if ``a`` and ``b`` are not equal.",
    group="Utility",
    hidden=True,
    is_differentiable=False,
)
add_builtin(
    "expect_neq",
    input_types={"a": vector(length=Any, dtype=Scalar), "b": vector(length=Any, dtype=Scalar)},
    constraint=sametypes,
    value_func=expect_eq_value_func,
    doc="Print an error to stdout if ``a`` and ``b`` are equal.",
    group="Utility",
    hidden=True,
    export=False,
    is_differentiable=False,
)

add_builtin(
    "expect_eq",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "b": matrix(shape=(Any, Any), dtype=Scalar)},
    constraint=sametypes,
    value_func=expect_eq_value_func,
    doc="Print an error to stdout if ``a`` and ``b`` are not equal.",
    group="Utility",
    hidden=True,
    is_differentiable=False,
)
add_builtin(
    "expect_neq",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "b": matrix(shape=(Any, Any), dtype=Scalar)},
    constraint=sametypes,
    value_func=expect_eq_value_func,
    doc="Print an error to stdout if ``a`` and ``b`` are equal.",
    group="Utility",
    hidden=True,
    export=False,
    is_differentiable=False,
)

# Bool vector/matrix overloads for expect_eq/expect_neq (bool is not part of Scalar)
add_builtin(
    "expect_eq",
    input_types={"a": vector(length=Any, dtype=bool), "b": vector(length=Any, dtype=bool)},
    constraint=sametypes,
    value_func=expect_eq_value_func,
    doc="Print an error to stdout if ``a`` and ``b`` are not equal.",
    group="Utility",
    hidden=True,
    is_differentiable=False,
)
add_builtin(
    "expect_neq",
    input_types={"a": vector(length=Any, dtype=bool), "b": vector(length=Any, dtype=bool)},
    constraint=sametypes,
    value_func=expect_eq_value_func,
    doc="Print an error to stdout if ``a`` and ``b`` are equal.",
    group="Utility",
    hidden=True,
    export=False,
    is_differentiable=False,
)
add_builtin(
    "expect_eq",
    input_types={"a": matrix(shape=(Any, Any), dtype=bool), "b": matrix(shape=(Any, Any), dtype=bool)},
    constraint=sametypes,
    value_func=expect_eq_value_func,
    doc="Print an error to stdout if ``a`` and ``b`` are not equal.",
    group="Utility",
    hidden=True,
    is_differentiable=False,
)
add_builtin(
    "expect_neq",
    input_types={"a": matrix(shape=(Any, Any), dtype=bool), "b": matrix(shape=(Any, Any), dtype=bool)},
    constraint=sametypes,
    value_func=expect_eq_value_func,
    doc="Print an error to stdout if ``a`` and ``b`` are equal.",
    group="Utility",
    hidden=True,
    export=False,
    is_differentiable=False,
)

add_builtin(
    "lerp",
    input_types={"a": Float, "b": Float, "t": Float},
    value_func=sametypes_create_value_func(Float),
    doc="Linearly interpolate two values ``a`` and ``b`` using factor ``t``, computed as ``a*(1-t) + b*t``.",
    group="Utility",
)
add_builtin(
    "smoothstep",
    input_types={"a": Float, "b": Float, "x": Float},
    value_func=sametypes_create_value_func(Float),
    doc="""Smoothly interpolate between two values ``a`` and ``b`` using a factor ``x``,
    and return a result between 0 and 1 using a cubic Hermite interpolation after clamping.""",
    group="Utility",
)


def lerp_constraint(arg_types: Mapping[str, type]):
    return types_equal(arg_types["a"], arg_types["b"])


def lerp_create_value_func(default):
    def fn(arg_types, arg_values):
        if arg_types is None:
            return default

        if not lerp_constraint(arg_types):
            raise RuntimeError("Can't lerp between objects with different types")

        if arg_types["a"]._wp_scalar_type_ != arg_types["t"]:
            raise RuntimeError("'t' parameter must have the same scalar type as objects you're lerping between")

        return arg_types["a"]

    return fn


add_builtin(
    "lerp",
    input_types={"a": vector(length=Any, dtype=Float), "b": vector(length=Any, dtype=Float), "t": Float},
    constraint=lerp_constraint,
    value_func=lerp_create_value_func(vector(length=Any, dtype=Float)),
    doc="Linearly interpolate two values ``a`` and ``b`` using factor ``t``, computed as ``a*(1-t) + b*t``.",
    group="Utility",
)
add_builtin(
    "lerp",
    input_types={"a": matrix(shape=(Any, Any), dtype=Float), "b": matrix(shape=(Any, Any), dtype=Float), "t": Float},
    constraint=lerp_constraint,
    value_func=lerp_create_value_func(matrix(shape=(Any, Any), dtype=Float)),
    doc="Linearly interpolate two values ``a`` and ``b`` using factor ``t``, computed as ``a*(1-t) + b*t``.",
    group="Utility",
)
add_builtin(
    "lerp",
    input_types={"a": quaternion(dtype=Float), "b": quaternion(dtype=Float), "t": Float},
    value_func=lerp_create_value_func(quaternion(dtype=Float)),
    doc="Linearly interpolate two values ``a`` and ``b`` using factor ``t``, computed as ``a*(1-t) + b*t``.",
    group="Utility",
)
add_builtin(
    "lerp",
    input_types={"a": transformation(dtype=Float), "b": transformation(dtype=Float), "t": Float},
    value_func=lerp_create_value_func(transformation(dtype=Float)),
    doc="Linearly interpolate two values ``a`` and ``b`` using factor ``t``, computed as ``a*(1-t) + b*t``.",
    group="Utility",
)


# fuzzy compare for float values
def expect_near_constraint(arg_types: Mapping[str, type]):
    if not types_equal(arg_types["a"], arg_types["b"]):
        return False

    if hasattr(arg_types["a"], "_wp_scalar_type_"):
        return types_equal(arg_types["a"]._wp_scalar_type_, arg_types["tolerance"])

    return types_equal(arg_types["a"], arg_types["tolerance"])


add_builtin(
    "expect_near",
    input_types={"a": Float, "b": Float, "tolerance": Float},
    defaults={"tolerance": 1.0e-6},
    constraint=expect_near_constraint,
    value_type=None,
    doc="""Print an error to stdout if ``a`` and ``b`` differ by more than ``tolerance``.

    Compare scalar values.""",
    group="Utility",
    is_differentiable=False,
)
add_builtin(
    "expect_near",
    input_types={"a": vector(length=Any, dtype=Float), "b": vector(length=Any, dtype=Float), "tolerance": Float},
    defaults={"tolerance": 1.0e-6},
    constraint=expect_near_constraint,
    value_type=None,
    doc="""Print an error to stdout if ``a`` and ``b`` differ by more than ``tolerance``.

    Compare each vector element.""",
    group="Utility",
    is_differentiable=False,
)
add_builtin(
    "expect_near",
    input_types={"a": quaternion(dtype=Float), "b": quaternion(dtype=Float), "tolerance": Float},
    defaults={"tolerance": 1.0e-6},
    constraint=expect_near_constraint,
    value_type=None,
    doc="""Print an error to stdout if ``a`` and ``b`` differ by more than ``tolerance``.

    Compare each quaternion component.""",
    group="Utility",
    is_differentiable=False,
)
add_builtin(
    "expect_near",
    input_types={
        "a": matrix(shape=(Any, Any), dtype=Float),
        "b": matrix(shape=(Any, Any), dtype=Float),
        "tolerance": Float,
    },
    defaults={"tolerance": 1.0e-6},
    constraint=expect_near_constraint,
    value_type=None,
    doc="""Print an error to stdout if ``a`` and ``b`` differ by more than ``tolerance``.

    Compare each matrix element.""",
    group="Utility",
    is_differentiable=False,
)

# ---------------------------------
# Algorithms

add_builtin(
    "lower_bound",
    input_types={"arr": array(dtype=Scalar), "value": Scalar},
    value_type=int,
    doc="Search a sorted array ``arr`` for the closest element greater than or equal to ``value``.",
    is_differentiable=False,
)

add_builtin(
    "lower_bound",
    input_types={"arr": array(dtype=Scalar), "arr_begin": int, "arr_end": int, "value": Scalar},
    value_type=int,
    doc="""Search a sorted array ``arr`` for the closest element greater than or equal to ``value``.

    Search the range [arr_begin, arr_end).""",
    is_differentiable=False,
)

# ---------------------------------
# Operators


add_builtin(
    "add",
    input_types={"a": Scalar, "b": Scalar},
    value_func=sametypes_create_value_func(Scalar),
    doc="""Add ``a`` and ``b``.""",
    group="Operators",
)
add_builtin(
    "add",
    input_types={"a": vector(length=Any, dtype=Scalar), "b": vector(length=Any, dtype=Scalar)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(vector(length=Any, dtype=Scalar)),
    doc="""Add ``a`` and ``b``.""",
    group="Operators",
)
add_builtin(
    "add",
    input_types={"a": quaternion(dtype=Float), "b": quaternion(dtype=Float)},
    value_func=sametypes_create_value_func(quaternion(dtype=Float)),
    doc="""Add ``a`` and ``b``.""",
    group="Operators",
)
add_builtin(
    "add",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "b": matrix(shape=(Any, Any), dtype=Scalar)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(matrix(shape=(Any, Any), dtype=Scalar)),
    doc="""Add ``a`` and ``b``.""",
    group="Operators",
)
add_builtin(
    "add",
    input_types={"a": transformation(dtype=Float), "b": transformation(dtype=Float)},
    value_func=sametypes_create_value_func(transformation(dtype=Float)),
    doc="""Add ``a`` and ``b``.""",
    group="Operators",
)

add_builtin(
    "sub",
    input_types={"a": Scalar, "b": Scalar},
    value_func=sametypes_create_value_func(Scalar),
    doc="""Subtract ``b`` from ``a``.""",
    group="Operators",
)
add_builtin(
    "sub",
    input_types={"a": vector(length=Any, dtype=Scalar), "b": vector(length=Any, dtype=Scalar)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(vector(length=Any, dtype=Scalar)),
    doc="""Subtract ``b`` from ``a``.""",
    group="Operators",
)
add_builtin(
    "sub",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "b": matrix(shape=(Any, Any), dtype=Scalar)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(matrix(shape=(Any, Any), dtype=Scalar)),
    doc="""Subtract ``b`` from ``a``.""",
    group="Operators",
)
add_builtin(
    "sub",
    input_types={"a": quaternion(dtype=Float), "b": quaternion(dtype=Float)},
    value_func=sametypes_create_value_func(quaternion(dtype=Float)),
    doc="""Subtract ``b`` from ``a``.""",
    group="Operators",
)
add_builtin(
    "sub",
    input_types={"a": transformation(dtype=Float), "b": transformation(dtype=Float)},
    value_func=sametypes_create_value_func(transformation(dtype=Float)),
    doc="""Subtract ``b`` from ``a``.""",
    group="Operators",
)

# bitwise operators
add_builtin(
    "bit_and",
    input_types={"a": Int, "b": Int},
    value_func=sametypes_create_value_func(Int),
    doc="""Compute the bitwise AND of ``a`` and ``b``.""",
    group="Operators",
    is_differentiable=False,
)
add_builtin(
    "bit_and",
    input_types={"a": vector(length=Any, dtype=Int), "b": vector(length=Any, dtype=Int)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(vector(length=Any, dtype=Int)),
    doc="""Compute the bitwise AND of ``a`` and ``b``.

    Apply the operation element-wise to vectors.""",
    group="Operators",
    is_differentiable=False,
)
add_builtin(
    "bit_and",
    input_types={"a": matrix(shape=(Any, Any), dtype=Int), "b": matrix(shape=(Any, Any), dtype=Int)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(matrix(shape=(Any, Any), dtype=Int)),
    doc="""Compute the bitwise AND of ``a`` and ``b``.

    Apply the operation element-wise to matrices.""",
    group="Operators",
    is_differentiable=False,
)

add_builtin(
    "bit_or",
    input_types={"a": Int, "b": Int},
    value_func=sametypes_create_value_func(Int),
    doc="""Compute the bitwise OR of ``a`` and ``b``.""",
    group="Operators",
    is_differentiable=False,
)
add_builtin(
    "bit_or",
    input_types={"a": vector(length=Any, dtype=Int), "b": vector(length=Any, dtype=Int)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(vector(length=Any, dtype=Int)),
    doc="""Compute the bitwise OR of ``a`` and ``b``.

    Apply the operation element-wise to vectors.""",
    group="Operators",
    is_differentiable=False,
)
add_builtin(
    "bit_or",
    input_types={"a": matrix(shape=(Any, Any), dtype=Int), "b": matrix(shape=(Any, Any), dtype=Int)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(matrix(shape=(Any, Any), dtype=Int)),
    doc="""Compute the bitwise OR of ``a`` and ``b``.

    Apply the operation element-wise to matrices.""",
    group="Operators",
    is_differentiable=False,
)

add_builtin(
    "bit_xor",
    input_types={"a": Int, "b": Int},
    value_func=sametypes_create_value_func(Int),
    doc="""Compute the bitwise XOR of ``a`` and ``b``.""",
    group="Operators",
    is_differentiable=False,
)
add_builtin(
    "bit_xor",
    input_types={"a": vector(length=Any, dtype=Int), "b": vector(length=Any, dtype=Int)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(vector(length=Any, dtype=Int)),
    doc="""Compute the bitwise XOR of ``a`` and ``b``.

    Apply the operation element-wise to vectors.""",
    group="Operators",
    is_differentiable=False,
)
add_builtin(
    "bit_xor",
    input_types={"a": matrix(shape=(Any, Any), dtype=Int), "b": matrix(shape=(Any, Any), dtype=Int)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(matrix(shape=(Any, Any), dtype=Int)),
    doc="""Compute the bitwise XOR of ``a`` and ``b``.

    Apply the operation element-wise to matrices.""",
    group="Operators",
    is_differentiable=False,
)

add_builtin(
    "lshift",
    input_types={"a": Int, "b": Int},
    value_func=sametypes_create_value_func(Int),
    doc="""Compute ``a`` left-shifted by ``b`` bits.""",
    group="Operators",
    is_differentiable=False,
)
add_builtin(
    "lshift",
    input_types={"a": vector(length=Any, dtype=Int), "b": vector(length=Any, dtype=Int)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(vector(length=Any, dtype=Int)),
    doc="""Compute ``a`` left-shifted by ``b`` bits.

    Apply the operation element-wise to vectors.""",
    group="Operators",
    is_differentiable=False,
)
add_builtin(
    "lshift",
    input_types={"a": matrix(shape=(Any, Any), dtype=Int), "b": matrix(shape=(Any, Any), dtype=Int)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(matrix(shape=(Any, Any), dtype=Int)),
    doc="""Compute ``a`` left-shifted by ``b`` bits.

    Apply the operation element-wise to matrices.""",
    group="Operators",
    is_differentiable=False,
)

add_builtin(
    "rshift",
    input_types={"a": Int, "b": Int},
    value_func=sametypes_create_value_func(Int),
    doc="""Compute ``a`` right-shifted by ``b`` bits.""",
    group="Operators",
    is_differentiable=False,
)
add_builtin(
    "rshift",
    input_types={"a": vector(length=Any, dtype=Int), "b": vector(length=Any, dtype=Int)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(vector(length=Any, dtype=Int)),
    doc="""Compute ``a`` right-shifted by ``b`` bits.

    Apply the operation element-wise to vectors.""",
    group="Operators",
    is_differentiable=False,
)
add_builtin(
    "rshift",
    input_types={"a": matrix(shape=(Any, Any), dtype=Int), "b": matrix(shape=(Any, Any), dtype=Int)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(matrix(shape=(Any, Any), dtype=Int)),
    doc="""Compute ``a`` right-shifted by ``b`` bits.

    Apply the operation element-wise to matrices.""",
    group="Operators",
    is_differentiable=False,
)

add_builtin(
    "invert",
    input_types={"a": Int},
    value_func=sametypes_create_value_func(Int),
    doc="""Compute the bitwise complement of ``a``.""",
    group="Operators",
    is_differentiable=False,
)
add_builtin(
    "invert",
    input_types={"a": vector(length=Any, dtype=Int)},
    value_func=sametypes_create_value_func(vector(length=Any, dtype=Int)),
    doc="""Compute the bitwise complement of ``a``.

    Apply the operation element-wise to vectors.""",
    group="Operators",
    is_differentiable=False,
)
add_builtin(
    "invert",
    input_types={"a": matrix(shape=(Any, Any), dtype=Int)},
    value_func=sametypes_create_value_func(matrix(shape=(Any, Any), dtype=Int)),
    doc="""Compute the bitwise complement of ``a``.

    Apply the operation element-wise to matrices.""",
    group="Operators",
    is_differentiable=False,
)


add_builtin(
    "mul",
    input_types={"a": Scalar, "b": Scalar},
    value_func=sametypes_create_value_func(Scalar),
    doc="""Multiply two values.""",
    group="Operators",
)


def scalar_mul_create_value_func(default):
    def fn(arg_types, arg_values):
        if arg_types is None:
            return default

        scalar = next(t for t in arg_types.values() if t in scalar_types)
        compound = next(t for t in arg_types.values() if t not in scalar_types)
        if scalar != compound._wp_scalar_type_:
            raise RuntimeError("Object and coefficient must have the same scalar type when multiplying by scalar")

        return compound

    return fn


add_builtin(
    "mul",
    input_types={"a": vector(length=Any, dtype=Scalar), "b": Scalar},
    value_func=scalar_mul_create_value_func(vector(length=Any, dtype=Scalar)),
    doc="""Multiply two values.

    Scale a vector by a scalar.""",
    group="Operators",
)
add_builtin(
    "mul",
    input_types={"a": Scalar, "b": vector(length=Any, dtype=Scalar)},
    value_func=scalar_mul_create_value_func(vector(length=Any, dtype=Scalar)),
    doc="""Multiply two values.

    Scale a vector by a scalar.""",
    group="Operators",
)
add_builtin(
    "mul",
    input_types={"a": quaternion(dtype=Float), "b": Scalar},
    value_func=scalar_mul_create_value_func(quaternion(dtype=Float)),
    doc="""Multiply two values.

    Scale a quaternion by a scalar.""",
    group="Operators",
)
add_builtin(
    "mul",
    input_types={"a": Scalar, "b": quaternion(dtype=Float)},
    value_func=scalar_mul_create_value_func(quaternion(dtype=Float)),
    doc="""Multiply two values.

    Scale a quaternion by a scalar.""",
    group="Operators",
)
add_builtin(
    "mul",
    input_types={"a": quaternion(dtype=Float), "b": quaternion(dtype=Float)},
    value_func=sametypes_create_value_func(quaternion(dtype=Float)),
    doc="""Multiply two values.

    Compute the Hamilton product ``a * b`` of two quaternions. For rotation quaternions, the product
    applies ``b`` first and then ``a``, so ``quat_rotate(a * b, v)`` equals
    ``quat_rotate(a, quat_rotate(b, v))``.

    When composing many unit rotation quaternions, rounding errors accumulate over the successive
    products, so re-normalize the result periodically.""",
    group="Operators",
)
add_builtin(
    "mul",
    input_types={"a": Scalar, "b": matrix(shape=(Any, Any), dtype=Scalar)},
    value_func=scalar_mul_create_value_func(matrix(shape=(Any, Any), dtype=Scalar)),
    doc="""Multiply two values.

    Scale a matrix by a scalar.""",
    group="Operators",
)
add_builtin(
    "mul",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "b": Scalar},
    value_func=scalar_mul_create_value_func(matrix(shape=(Any, Any), dtype=Scalar)),
    doc="""Multiply two values.

    Scale a matrix by a scalar.""",
    group="Operators",
)


def matvec_mul_constraint(arg_types: Mapping[str, type]):
    return arg_types["a"]._shape_[1] == arg_types["b"]._length_


def matvec_mul_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return vector(length=Any, dtype=Scalar)

    if arg_types["a"]._wp_scalar_type_ != arg_types["b"]._wp_scalar_type_:
        raise RuntimeError(
            f"Can't multiply matrix and vector with different types {arg_types['a']._wp_scalar_type_}, {arg_types['b']._wp_scalar_type_}"
        )

    if not matvec_mul_constraint(arg_types):
        raise RuntimeError(
            f"Can't multiply matrix of shape {arg_types['a']._shape_} and vector with length {arg_types['b']._length_}"
        )

    return vector(length=arg_types["a"]._shape_[0], dtype=arg_types["a"]._wp_scalar_type_)


add_builtin(
    "mul",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "b": vector(length=Any, dtype=Scalar)},
    constraint=matvec_mul_constraint,
    value_func=matvec_mul_value_func,
    doc="""Multiply two values.

    Compute a matrix-vector product.""",
    group="Operators",
)


def mul_vecmat_constraint(arg_types: Mapping[str, type]):
    return arg_types["b"]._shape_[0] == arg_types["a"]._length_


def mul_vecmat_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return vector(length=Any, dtype=Scalar)

    if arg_types["b"]._wp_scalar_type_ != arg_types["a"]._wp_scalar_type_:
        raise RuntimeError(
            f"Can't multiply vector and matrix with different types {arg_types['b']._wp_scalar_type_}, {arg_types['a']._wp_scalar_type_}"
        )

    if not mul_vecmat_constraint(arg_types):
        raise RuntimeError(
            f"Can't multiply vector with length {arg_types['a']._length_} and matrix of shape {arg_types['b']._shape_}"
        )

    return vector(length=arg_types["b"]._shape_[1], dtype=arg_types["b"]._wp_scalar_type_)


add_builtin(
    "mul",
    input_types={"a": vector(length=Any, dtype=Scalar), "b": matrix(shape=(Any, Any), dtype=Scalar)},
    constraint=mul_vecmat_constraint,
    value_func=mul_vecmat_value_func,
    doc="""Multiply two values.

    Compute a row-vector-by-matrix product.""",
    group="Operators",
)


def matmat_mul_constraint(arg_types: Mapping[str, type]):
    return arg_types["a"]._shape_[1] == arg_types["b"]._shape_[0]


def matmat_mul_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    if arg_types is None:
        return matrix(shape=(Any, Any), dtype=Scalar)

    if arg_types["a"]._wp_scalar_type_ != arg_types["b"]._wp_scalar_type_:
        raise RuntimeError(
            f"Can't multiply matrices with different types {arg_types['a']._wp_scalar_type_}, {arg_types['b']._wp_scalar_type_}"
        )

    if not matmat_mul_constraint(arg_types):
        raise RuntimeError(f"Can't multiply matrix of shapes {arg_types['a']._shape_} and {arg_types['b']._shape_}")

    return matrix(shape=(arg_types["a"]._shape_[0], arg_types["b"]._shape_[1]), dtype=arg_types["a"]._wp_scalar_type_)


add_builtin(
    "mul",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "b": matrix(shape=(Any, Any), dtype=Scalar)},
    constraint=matmat_mul_constraint,
    value_func=matmat_mul_value_func,
    doc="""Multiply two values.

    Compute a matrix-matrix product.""",
    group="Operators",
)


add_builtin(
    "mul",
    input_types={"a": transformation(dtype=Float), "b": transformation(dtype=Float)},
    value_func=sametypes_create_value_func(transformation(dtype=Float)),
    doc="""Multiply two values.

    Compose transformations (apply ``b`` then ``a``).""",
    group="Operators",
)
add_builtin(
    "mul",
    input_types={"a": Scalar, "b": transformation(dtype=Float)},
    value_func=scalar_mul_create_value_func(transformation(dtype=Float)),
    doc="""Multiply two values.

    Scale a transformation by a scalar.

    The result has an unnormalized quaternion.""",
    group="Operators",
)
add_builtin(
    "mul",
    input_types={"a": transformation(dtype=Float), "b": Scalar},
    value_func=scalar_mul_create_value_func(transformation(dtype=Float)),
    doc="""Multiply two values.

    Scale a transformation by a scalar.

    The result has an unnormalized quaternion.""",
    group="Operators",
)

add_builtin(
    "mod",
    input_types={"a": Scalar, "b": Scalar},
    value_func=sametypes_create_value_func(Scalar),
    doc="Modulo operation using truncated division.",
    group="Operators",
)
add_builtin(
    "mod",
    input_types={"a": vector(length=Any, dtype=Scalar), "b": vector(length=Any, dtype=Scalar)},
    constraint=sametypes,
    value_func=sametypes_create_value_func(vector(length=Any, dtype=Scalar)),
    doc="Modulo operation using truncated division.",
    group="Operators",
    is_differentiable=False,
)

add_builtin(
    "div",
    input_types={"a": Scalar, "b": Scalar},
    value_func=sametypes_create_value_func(Scalar),
    doc="""Divide two values.""",
    group="Operators",
    require_original_output_arg=True,
)
add_builtin(
    "div",
    input_types={"a": vector(length=Any, dtype=Scalar), "b": Scalar},
    value_func=scalar_mul_create_value_func(vector(length=Any, dtype=Scalar)),
    doc="""Divide two values.

    Divide a vector by a scalar.""",
    group="Operators",
)
add_builtin(
    "div",
    input_types={"a": Scalar, "b": vector(length=Any, dtype=Scalar)},
    value_func=scalar_mul_create_value_func(vector(length=Any, dtype=Scalar)),
    doc="""Divide two values.

    Divide a scalar by each element of a vector.""",
    group="Operators",
)
add_builtin(
    "div",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar), "b": Scalar},
    value_func=scalar_mul_create_value_func(matrix(shape=(Any, Any), dtype=Scalar)),
    doc="""Divide two values.

    Divide a matrix by a scalar.""",
    group="Operators",
)
add_builtin(
    "div",
    input_types={"a": Scalar, "b": matrix(shape=(Any, Any), dtype=Scalar)},
    value_func=scalar_mul_create_value_func(matrix(shape=(Any, Any), dtype=Scalar)),
    doc="""Divide two values.

    Divide a scalar by each element of a matrix.""",
    group="Operators",
)
add_builtin(
    "div",
    input_types={"a": quaternion(dtype=Float), "b": Scalar},
    value_func=scalar_mul_create_value_func(quaternion(dtype=Float)),
    doc="""Divide two values.

    Divide a quaternion by a scalar.

    The result is unnormalized.""",
    group="Operators",
)
add_builtin(
    "div",
    input_types={"a": Scalar, "b": quaternion(dtype=Float)},
    value_func=scalar_mul_create_value_func(quaternion(dtype=Float)),
    doc="""Divide two values.

    Divide a scalar by a quaternion.

    The result is unnormalized.""",
    group="Operators",
)

add_builtin(
    "div_approx",
    input_types={"a": Float, "b": Float},
    value_func=sametypes_create_value_func(Float),
    native_func="approx_div",
    doc="""Divide two values using approximate GPU intrinsics.

    Falls back to exact division on CPU.""",
    group="Operators",
    require_original_output_arg=True,
    export=False,
)
add_builtin(
    "div_approx",
    input_types={"a": vector(length=Any, dtype=Float), "b": Float},
    value_func=scalar_mul_create_value_func(vector(length=Any, dtype=Float)),
    native_func="approx_div",
    doc="""Divide two values using approximate GPU intrinsics.

    Divide a vector by a scalar. Falls back to exact division on CPU.""",
    group="Operators",
    export=False,
)
add_builtin(
    "div_approx",
    input_types={"a": Float, "b": vector(length=Any, dtype=Float)},
    value_func=scalar_mul_create_value_func(vector(length=Any, dtype=Float)),
    native_func="approx_div",
    doc="""Divide two values using approximate GPU intrinsics.

    Divide a scalar by each element of a vector. Falls back to exact division on CPU.""",
    group="Operators",
    export=False,
)
add_builtin(
    "div_approx",
    input_types={"a": matrix(shape=(Any, Any), dtype=Float), "b": Float},
    value_func=scalar_mul_create_value_func(matrix(shape=(Any, Any), dtype=Float)),
    native_func="approx_div",
    doc="""Divide two values using approximate GPU intrinsics.

    Divide a matrix by a scalar. Falls back to exact division on CPU.""",
    group="Operators",
    export=False,
)
add_builtin(
    "div_approx",
    input_types={"a": Float, "b": matrix(shape=(Any, Any), dtype=Float)},
    value_func=scalar_mul_create_value_func(matrix(shape=(Any, Any), dtype=Float)),
    native_func="approx_div",
    doc="""Divide two values using approximate GPU intrinsics.

    Divide a scalar by each element of a matrix. Falls back to exact division on CPU.""",
    group="Operators",
    export=False,
)
add_builtin(
    "div_approx",
    input_types={"a": quaternion(dtype=Float), "b": Float},
    value_func=scalar_mul_create_value_func(quaternion(dtype=Float)),
    native_func="approx_div",
    doc="""Divide two values using approximate GPU intrinsics.

    Divide a quaternion by a scalar.

    The result is unnormalized. Falls back to exact division on CPU.""",
    group="Operators",
    export=False,
)
add_builtin(
    "div_approx",
    input_types={"a": Float, "b": quaternion(dtype=Float)},
    value_func=scalar_mul_create_value_func(quaternion(dtype=Float)),
    native_func="approx_div",
    doc="""Divide two values using approximate GPU intrinsics.

    Divide a scalar by a quaternion.

    The result is unnormalized. Falls back to exact division on CPU.""",
    group="Operators",
    export=False,
)

add_builtin(
    "floordiv",
    input_types={"a": Scalar, "b": Scalar},
    value_func=sametypes_create_value_func(Scalar),
    doc="Divide two scalars using floor division.",
    group="Operators",
    is_differentiable=False,
)

add_builtin(
    "pos",
    input_types={"x": Scalar},
    value_func=sametypes_create_value_func(Scalar),
    doc="""Pass ``x`` unchanged.""",
    group="Operators",
)
add_builtin(
    "pos",
    input_types={"x": vector(length=Any, dtype=Scalar)},
    value_func=sametypes_create_value_func(vector(length=Any, dtype=Scalar)),
    doc="""Pass ``x`` unchanged.""",
    group="Operators",
)
add_builtin(
    "pos",
    input_types={"x": quaternion(dtype=Float)},
    value_func=sametypes_create_value_func(quaternion(dtype=Float)),
    doc="""Pass ``x`` unchanged.""",
    group="Operators",
)
add_builtin(
    "pos",
    input_types={"x": matrix(shape=(Any, Any), dtype=Scalar)},
    value_func=sametypes_create_value_func(matrix(shape=(Any, Any), dtype=Scalar)),
    doc="""Pass ``x`` unchanged.""",
    group="Operators",
)
add_builtin(
    "neg",
    input_types={"x": Scalar},
    value_func=sametypes_create_value_func(Scalar),
    doc="""Negate ``x``.""",
    group="Operators",
)
add_builtin(
    "neg",
    input_types={"x": vector(length=Any, dtype=Scalar)},
    value_func=sametypes_create_value_func(vector(length=Any, dtype=Scalar)),
    doc="""Negate ``x``.""",
    group="Operators",
)
add_builtin(
    "neg",
    input_types={"x": quaternion(dtype=Float)},
    value_func=sametypes_create_value_func(quaternion(dtype=Float)),
    doc="""Negate ``x``.""",
    group="Operators",
)
add_builtin(
    "neg",
    input_types={"x": matrix(shape=(Any, Any), dtype=Scalar)},
    value_func=sametypes_create_value_func(matrix(shape=(Any, Any), dtype=Scalar)),
    doc="""Negate ``x``.""",
    group="Operators",
)

add_builtin(
    "unot",
    input_types={"a": builtins.bool},
    value_type=builtins.bool,
    doc="""Compute logical NOT of ``a``.

    Returns:
        ``True`` if ``a`` is falsy (``False``, zero, or an empty/null array), ``False`` otherwise.""",
    group="Operators",
    is_differentiable=False,
)
for t in int_types:
    add_builtin(
        "unot",
        input_types={"a": t},
        value_type=builtins.bool,
        doc="""Compute logical NOT of ``a``.

    Returns:
        ``True`` if ``a`` is falsy (``False``, zero, or an empty/null array), ``False`` otherwise.""",
        group="Operators",
        is_differentiable=False,
    )


add_builtin(
    "unot",
    input_types={"a": array(dtype=Any)},
    value_type=builtins.bool,
    doc="""Compute logical NOT of ``a``.

    Returns:
        ``True`` if ``a`` is falsy (``False``, zero, or an empty/null array), ``False`` otherwise.""",
    group="Operators",
    is_differentiable=False,
)


# Tile operators
def tile_unary_value_func(arg_types, arg_values):
    if arg_types is None:
        return tile(dtype=Scalar, shape=tuple[int, ...])

    t = arg_types["x"]

    if not is_tile(t):
        raise TypeError(f"Expected tile for unary expression, got {t}")

    if type_is_struct(t.dtype):
        raise TypeError("Tile unary operators do not support Warp struct tile elements")

    return tile(dtype=t.dtype, shape=t.shape)


def tile_binary_bitwise_value_func(arg_types, arg_values):
    result = tile_binary_map_value_func(arg_types, arg_values)

    if arg_types is None:
        return result

    a = arg_types["a"]
    b = arg_types["b"]

    a_dtype = a.dtype if is_tile(a) else a
    b_dtype = b.dtype if is_tile(b) else b

    if type_is_struct(a_dtype) or type_is_struct(b_dtype):
        raise TypeError("Tile bitwise operators do not support Warp struct tile elements")

    return result


def tile_mul_value_func(arg_types, arg_values):
    """Value function for tile multiplication.

    Handles:
    1. tile * tile: element-wise multiplication (shapes must match)
    2. tile * constant: multiply each element by scalar/vec/mat
    3. constant * tile: multiply each element by scalar/vec/mat

    At least one operand must be a scalar type (can't multiply vec by vec).
    Underlying scalar types must match.
    """
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    a = arg_types["a"]
    b = arg_types["b"]

    a_is_tile = is_tile(a)
    b_is_tile = is_tile(b)

    if not (a_is_tile or b_is_tile):
        raise TypeError("tile mul requires at least one tile operand")

    if a_is_tile and b_is_tile:
        # tile * tile: validate shapes match, at least one dtype must be scalar
        if len(a.shape) != len(b.shape):
            raise ValueError(f"Shapes must have same dimensions: {len(a.shape)} vs {len(b.shape)}")
        for i in range(len(a.shape)):
            if a.shape[i] != b.shape[i]:
                raise ValueError(f"Shape mismatch on dim {i}: {a.shape} vs {b.shape}")
        if not type_is_scalar(a.dtype) and not type_is_scalar(b.dtype):
            raise TypeError(
                f"Cannot multiply tile<{type_repr(a.dtype)}> by tile<{type_repr(b.dtype)}>:"
                " at least one element type must be scalar"
            )
        a_scalar = type_scalar_type(a.dtype)
        b_scalar = type_scalar_type(b.dtype)
        if a_scalar != b_scalar:
            raise TypeError(f"Underlying scalar types don't match: {type_repr(a_scalar)} vs {type_repr(b_scalar)}")
        # Result dtype: vec/mat side wins; if both scalar they're equal
        if type_is_vector(a.dtype) or type_is_matrix(a.dtype):
            result_dtype = a.dtype
        elif type_is_vector(b.dtype) or type_is_matrix(b.dtype):
            result_dtype = b.dtype
        else:
            result_dtype = a.dtype
        return tile(dtype=result_dtype, shape=a.shape)

    # tile * const or const * tile
    tile_type = a if a_is_tile else b
    const_type = b if a_is_tile else a

    # Constant must be scalar/vector/matrix
    if not (type_is_scalar(const_type) or type_is_vector(const_type) or type_is_matrix(const_type)):
        raise TypeError(f"Non-tile operand must be scalar/vec/mat, got {type_repr(const_type)}")

    # Underlying scalar-type compatibility
    tile_scalar = type_scalar_type(tile_type.dtype)
    const_scalar = type_scalar_type(const_type)
    if tile_scalar != const_scalar:
        raise TypeError(
            f"Underlying scalar types don't match: tile={type_repr(tile_scalar)}, const={type_repr(const_scalar)}"
        )

    # At least one side must be scalar (can't multiply vec by vec)
    if not type_is_scalar(tile_type.dtype) and not type_is_scalar(const_type):
        if a_is_tile:
            raise TypeError(
                f"Cannot multiply tile<{type_repr(tile_type.dtype)}> by {type_repr(const_type)}:"
                " at least one operand must be a scalar type"
            )
        else:
            raise TypeError(
                f"Cannot multiply {type_repr(const_type)} by tile<{type_repr(tile_type.dtype)}>:"
                " at least one operand must be a scalar type"
            )

    # Result dtype: adopt const dtype if vec/mat; otherwise keep tile's dtype
    result_dtype = const_type if (type_is_vector(const_type) or type_is_matrix(const_type)) else tile_type.dtype
    return tile(dtype=result_dtype, shape=tile_type.shape)


def tile_div_value_func(arg_types, arg_values):
    """Value function for tile division.

    Handles:
    1. tile / tile: element-wise division (shapes must match)
    2. tile / constant: divide each element by scalar/vec/mat
    3. constant / tile: divide scalar/vec/mat by each element

    At least one operand must be a scalar type (can't divide vec by vec).
    Underlying scalar types must match.
    """
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, ...])

    a = arg_types["a"]
    b = arg_types["b"]

    a_is_tile = is_tile(a)
    b_is_tile = is_tile(b)

    if not (a_is_tile or b_is_tile):
        raise TypeError("tile div requires at least one tile operand")

    if a_is_tile and b_is_tile:
        # tile / tile: validate shapes match, at least one dtype must be scalar
        if len(a.shape) != len(b.shape):
            raise ValueError(f"Shapes must have same dimensions: {len(a.shape)} vs {len(b.shape)}")
        for i in range(len(a.shape)):
            if a.shape[i] != b.shape[i]:
                raise ValueError(f"Shape mismatch on dim {i}: {a.shape} vs {b.shape}")
        if not type_is_scalar(a.dtype) and not type_is_scalar(b.dtype):
            raise TypeError(
                f"Cannot divide tile<{type_repr(a.dtype)}> by tile<{type_repr(b.dtype)}>:"
                " at least one element type must be scalar"
            )
        a_scalar = type_scalar_type(a.dtype)
        b_scalar = type_scalar_type(b.dtype)
        if a_scalar != b_scalar:
            raise TypeError(f"Underlying scalar types don't match: {type_repr(a_scalar)} vs {type_repr(b_scalar)}")
        # Result dtype: vec/mat side wins; if both scalar they're equal
        if type_is_vector(a.dtype) or type_is_matrix(a.dtype):
            result_dtype = a.dtype
        elif type_is_vector(b.dtype) or type_is_matrix(b.dtype):
            result_dtype = b.dtype
        else:
            result_dtype = a.dtype
        return tile(dtype=result_dtype, shape=a.shape)

    # tile / const or const / tile
    tile_type = a if a_is_tile else b
    const_type = b if a_is_tile else a

    # Constant must be scalar/vector/matrix
    if not (type_is_scalar(const_type) or type_is_vector(const_type) or type_is_matrix(const_type)):
        raise TypeError(f"Non-tile operand must be scalar/vec/mat, got {type_repr(const_type)}")

    # Underlying scalar-type compatibility
    tile_scalar = type_scalar_type(tile_type.dtype)
    const_scalar = type_scalar_type(const_type)
    if tile_scalar != const_scalar:
        raise TypeError(
            f"Underlying scalar types don't match: tile={type_repr(tile_scalar)}, const={type_repr(const_scalar)}"
        )

    # At least one side must be scalar (can't divide vec by vec)
    if not type_is_scalar(tile_type.dtype) and not type_is_scalar(const_type):
        if a_is_tile:
            raise TypeError(
                f"Cannot divide tile<{type_repr(tile_type.dtype)}> by {type_repr(const_type)}:"
                " at least one operand must be a scalar type"
            )
        else:
            raise TypeError(
                f"Cannot divide {type_repr(const_type)} by tile<{type_repr(tile_type.dtype)}>:"
                " at least one operand must be a scalar type"
            )

    # Result dtype: adopt const dtype if vec/mat; otherwise keep tile's dtype
    result_dtype = const_type if (type_is_vector(const_type) or type_is_matrix(const_type)) else tile_type.dtype
    return tile(dtype=result_dtype, shape=tile_type.shape)


add_builtin(
    "neg",
    input_types={"x": tile(dtype=Any, shape=tuple[int, ...])},
    value_func=tile_unary_value_func,
    doc="""Negate ``x``.

    Negate tiles element-wise.""",
    export=False,
    native_func="tile_neg",
    group="Operators",
)

add_builtin(
    "add",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "b": tile(dtype=Any, shape=tuple[int, ...])},
    value_func=tile_binary_map_value_func,
    # dispatch_func=tile_map_dispatch_func,
    # variadic=True,
    native_func="tile_add",
    doc="""Add ``a`` and ``b``.""",
    group="Tile Primitives",
    export=False,
)

add_builtin(
    "sub",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "b": tile(dtype=Any, shape=tuple[int, ...])},
    value_func=tile_binary_map_value_func,
    # dispatch_func=tile_map_dispatch_func,
    # variadic=True,
    native_func="tile_sub",
    doc="""Subtract ``b`` from ``a``.""",
    group="Tile Primitives",
    export=False,
)

# NOTE: The tile*tile overload must be registered before the tile*Any overload below.
# Warp's overload resolution tries earlier registrations first, so if tile*Any were
# registered first, tile*tile would silently route to tile_mul instead of
# tile_mul_elementwise. The same applies to the div overloads further below.
add_builtin(
    "mul",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "b": tile(dtype=Any, shape=tuple[int, ...])},
    value_func=tile_mul_value_func,
    native_func="tile_mul_elementwise",
    doc="""Element-wise multiplication of tiles.""",
    group="Tile Primitives",
    export=False,
)

add_builtin(
    "bit_and",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "b": tile(dtype=Any, shape=tuple[int, ...])},
    value_func=tile_binary_bitwise_value_func,
    # dispatch_func=tile_map_dispatch_func,
    # variadic=True,
    native_func="tile_bit_and",
    doc="""Compute the bitwise AND of ``a`` and ``b``.

    Apply the operation element-wise to tiles.""",
    group="Tile Primitives",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "bit_or",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "b": tile(dtype=Any, shape=tuple[int, ...])},
    value_func=tile_binary_bitwise_value_func,
    # dispatch_func=tile_map_dispatch_func,
    # variadic=True,
    native_func="tile_bit_or",
    doc="""Compute the bitwise OR of ``a`` and ``b``.

    Apply the operation element-wise to tiles.""",
    group="Tile Primitives",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "bit_xor",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "b": tile(dtype=Any, shape=tuple[int, ...])},
    value_func=tile_binary_bitwise_value_func,
    # dispatch_func=tile_map_dispatch_func,
    # variadic=True,
    native_func="tile_bit_xor",
    doc="""Compute the bitwise XOR of ``a`` and ``b``.

    Apply the operation element-wise to tiles.""",
    group="Tile Primitives",
    export=False,
    is_differentiable=False,
)


add_builtin(
    "mul",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "b": Any},
    value_func=tile_mul_value_func,
    doc="""Multiply two values.

    Multiply each element of a tile by a constant (scalar, vector, or matrix).

    At least one of the tile's element type or the constant type must be scalar.
    Underlying scalar types must match.""",
    export=False,
    native_func="tile_mul",
    group="Operators",
)


# Dispatch function for const*tile that reorders args so tile comes first
def tile_mul_const_first_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    # Reorder: (const, tile) -> (tile, const) for C++ tile_mul(Tile&, const S&)
    return ((args["b"], args["a"]), ())


add_builtin(
    "mul",
    input_types={"a": Any, "b": tile(dtype=Any, shape=tuple[int, ...])},
    value_func=tile_mul_value_func,
    dispatch_func=tile_mul_const_first_dispatch_func,
    doc="""Multiply two values.

    Multiply each element of a tile by a constant (scalar, vector, or matrix).

    At least one of the tile's element type or the constant type must be scalar.
    Underlying scalar types must match.""",
    export=False,
    native_func="tile_mul",
    group="Operators",
)


# NOTE: The tile/tile overload must be registered before the tile/Any and Any/tile overloads below.
# See the equivalent note above tile*tile mul for details.
add_builtin(
    "div",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "b": tile(dtype=Any, shape=tuple[int, ...])},
    value_func=tile_div_value_func,
    native_func="tile_div_elementwise",
    doc="""Element-wise division of tiles.""",
    group="Tile Primitives",
    export=False,
)


# tile / scalar
add_builtin(
    "div",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "b": Any},
    value_func=tile_div_value_func,
    native_func="tile_div",
    doc="""Divide tile elements by a constant.

    Divide each element of a tile by a constant (scalar, vector, or matrix).

    At least one of the tile's element type or the constant type must be scalar.
    Underlying scalar types must match.""",
    export=False,
    group="Operators",
)


# scalar / tile
add_builtin(
    "div",
    input_types={"a": Any, "b": tile(dtype=Any, shape=tuple[int, ...])},
    value_func=tile_div_value_func,
    native_func="tile_div",
    doc="""Divide a constant by tile elements.

    Divide a constant (scalar, vector, or matrix) by each element of a tile.

    At least one of the tile's element type or the constant type must be scalar.
    Underlying scalar types must match.""",
    export=False,
    group="Operators",
)


def tile_inplace_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    a = args["a"]
    b = args["b"]

    a_type = input_types["a"]
    b_type = input_types["b"]

    if a_type.shape != b_type.shape:
        raise ValueError(f"Tile inplace arguments must have the same shape, got {a_type.shape} and {b_type.shape}")

    func_args = (a, b)
    template_args = ()
    return (func_args, template_args)


add_builtin(
    "add_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "b": tile(dtype=Any, shape=tuple[int, ...])},
    value_func=tile_inplace_tile_value_func,
    dispatch_func=tile_inplace_dispatch_func,
    export=False,
    hidden=True,
    native_func="tile_add_inplace",
    group="Operators",
)


add_builtin(
    "sub_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "b": tile(dtype=Any, shape=tuple[int, ...])},
    value_func=tile_inplace_tile_value_func,
    dispatch_func=tile_inplace_dispatch_func,
    export=False,
    hidden=True,
    native_func="tile_sub_inplace",
    group="Operators",
)


add_builtin(
    "bit_and_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "b": tile(dtype=Any, shape=tuple[int, ...])},
    value_func=tile_inplace_tile_bitwise_value_func,
    dispatch_func=tile_inplace_dispatch_func,
    export=False,
    hidden=True,
    native_func="tile_bit_and_inplace",
    group="Operators",
    is_differentiable=False,
)


add_builtin(
    "bit_or_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "b": tile(dtype=Any, shape=tuple[int, ...])},
    value_func=tile_inplace_tile_bitwise_value_func,
    dispatch_func=tile_inplace_dispatch_func,
    export=False,
    hidden=True,
    native_func="tile_bit_or_inplace",
    group="Operators",
    is_differentiable=False,
)


add_builtin(
    "bit_xor_inplace",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...]), "b": tile(dtype=Any, shape=tuple[int, ...])},
    value_func=tile_inplace_tile_bitwise_value_func,
    dispatch_func=tile_inplace_dispatch_func,
    export=False,
    hidden=True,
    native_func="tile_bit_xor_inplace",
    group="Operators",
    is_differentiable=False,
)


def tile_diag_add_value_func(arg_types, arg_values):
    if arg_types is None:
        return tile(dtype=Any, shape=tuple[int, int])

    a = arg_types["a"]
    d = arg_types["d"]

    if not is_tile(a):
        raise TypeError(f"tile_diag_add() 'a' argument must be a tile, got {a!r}")

    if not is_tile(d):
        raise TypeError(f"tile_diag_add() 'd' argument must be a tile, got {d!r}")

    if not types_equal(a.dtype, d.dtype):
        raise TypeError(f"tile_diag_add() arguments must have the same dtype, got {a.dtype} and {d.dtype}")

    if len(a.shape) != 2:
        raise TypeError("tile_diag_add() argument 'a' must be a 2D tile")

    if len(d.shape) != 1:
        raise TypeError("tile_diag_add() argument 'd' must be a 1D tile")

    if a.shape[0] != a.shape[1]:
        raise ValueError("tile_diag_add() 'a' argument must be square")

    if a.shape[0] != d.shape[0]:
        raise ValueError(
            f"tile_diag_add() 'd' argument must have the same number of elements as the number of rows in 'a', "
            f"got {d.shape[0]} elements in 'd' and {a.shape[0]} rows in 'a'"
        )

    # use first argument to define output type
    return tile(dtype=a.dtype, shape=a.shape, layout=a.layout, strides=a.strides, storage="shared")


def tile_diag_add_lto_dispatch_func(
    arg_types: Mapping[str, type],
    return_type: Any,
    return_values: List[Var],
    arg_values: Mapping[str, Var],
    options: Mapping[str, Any],
    builder: warp._src.context.ModuleBuilder,
):
    a = arg_values["a"]
    d = arg_values["d"]
    # force the storage type of the input variables to shared memory
    a.type.storage = "shared"
    d.type.storage = "shared"
    out = return_values[0]
    return ((a, d, out), [], [], 0)


add_builtin(
    "tile_diag_add",
    input_types={"a": tile(dtype=Any, shape=tuple[int, int]), "d": tile(dtype=Any, shape=tuple[int])},
    value_func=tile_diag_add_value_func,
    lto_dispatch_func=tile_diag_add_lto_dispatch_func,
    native_func="tile_diag_add",
    doc="""Return a square tile with the entries of a 1D tile added to its diagonal.

    Neither input is modified. Any tile dtype that supports addition is accepted, as long
    as ``a`` and ``d`` match. For Warp struct elements, only fields whose underlying
    scalar type supports addition are updated; Boolean, narrow-integer, array, and other
    non-accumulating fields retain their value from ``a``.

    This is a cooperative operation, so every thread in the block must call it.

    Args:
        a: A square tile with ``shape=(N, N)``.
        d: A 1D tile with ``shape=(N,)`` holding the diagonal entries to add. Must have
            the same dtype as ``a``.

    Returns:
        A new tile in shared memory with the same shape and dtype as ``a``, holding ``a``
        with ``d[i]`` added to each diagonal entry ``a[i, i]``.

    Example:

        .. testsetup::

            __name__ = "warp_docs_tile_diag_add"

        .. testcode::

            @wp.kernel
            def add_diagonal(a: wp.array2d[float], d: wp.array[float], out: wp.array2d[float]):
                a_tile = wp.tile_load(a, shape=(3, 3))
                d_tile = wp.tile_load(d, shape=3)
                wp.tile_store(out, wp.tile_diag_add(a_tile, d_tile))

            a = wp.array(np.arange(9, dtype=np.float32).reshape(3, 3), dtype=float)
            d = wp.array([10.0, 20.0, 30.0], dtype=float)
            out = wp.zeros((3, 3), dtype=float)

            wp.launch_tiled(add_diagonal, dim=1, inputs=[a, d], outputs=[out], block_dim=8)

            print(out.numpy())

        .. testoutput::

            [[10.  1.  2.]
             [ 3. 24.  5.]
             [ 6.  7. 38.]]""",
    group="Tile Primitives",
    export=False,
    is_differentiable=False,
)


##
## MathDx, LTOIR-based, Tile functions
##


##
## Matmul
##


def tile_matmul_out_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return None

    a = arg_types["a"]
    b = arg_types["b"]

    if not is_tile(a):
        raise TypeError(f"tile_matmul() 'a' argument must be a tile, got {a!r}")

    if not is_tile(b):
        raise TypeError(f"tile_matmul() 'b' argument must be a tile, got {b!r}")

    if not is_tile(arg_types["out"]):
        raise TypeError(f"tile_matmul() 'out' argument must be a tile, got {arg_types['out']!r}")

    return None


def tile_matmul_value_func(arg_types, arg_values):
    # return generic type (for doc builds)
    if arg_types is None:
        return tile(dtype=Float, shape=tuple[int, int])

    a = arg_types["a"]
    b = arg_types["b"]

    if not is_tile(a):
        raise TypeError(f"tile_matmul() 'a' argument must be a tile, got {a!r}")

    if not is_tile(b):
        raise TypeError(f"tile_matmul() 'b' argument must be a tile, got {b!r}")

    return tile(dtype=a.dtype, shape=(a.shape[0], b.shape[1]), storage="shared")


def tile_matmul_lto_dispatch_func(
    arg_types: Mapping[str, type],
    return_type: Any,
    return_values: List[Var],
    arg_values: Mapping[str, Var],
    options: Mapping[str, Any],
    builder: warp._src.context.ModuleBuilder,
):
    a = arg_values["a"]
    b = arg_values["b"]
    alpha = arg_values["alpha"]

    # a non-literal argument comes back as its Var rather than as a string
    precision = get_arg_value(arg_values["precision"])
    if isinstance(precision, Var) or precision not in ("default", "tf32"):
        got = "a non-literal argument" if isinstance(precision, Var) else repr(precision)
        raise ValueError(f"tile_matmul() precision must be the string literal 'default' or 'tf32', got {got}")
    # None leaves the cuBLASDx compute precision at the operand dtype
    lto_precision = None if precision == "default" else precision

    if len(return_values) > 0:
        # c = tile_matmul(a, b) case: fresh output, don't read from C
        beta = 0.0
        out = return_values[0]
    else:
        # tile_matmul(a, b, out=c) case: accumulate into C
        beta = arg_values["beta"]
        out = arg_values["out"]

    if not is_tile(out.type):
        raise TypeError(f"tile_matmul() 'out' argument must be a tile, got {out!r}")

    if any(arg.type.dtype not in [float16, bfloat16, float32, float64] for arg in [a, b, out]):
        raise TypeError("tile_matmul() arguments must be tiles of float16, bfloat16, float32, or float64 entries")

    if lto_precision == "tf32" and any(arg.type.dtype != float32 for arg in [a, b, out]):
        raise TypeError("tile_matmul() precision='tf32' requires float32 tiles for a, b, and out")

    # Reject bfloat16 as the accumulator precision uniformly across all backends. cuBLASDx
    # disallows bf16 accumulators (a static_assert since cuBLASDx 0.6.0), and the scalar
    # matmul fallback was silently lossy for the same reason. The K-loop reduction precision
    # is derived from 'out's dtype regardless of which calling form is used. If backward is
    # enabled, 'a' and 'b' are also accumulators (for adjA, adjB).
    if out.type.dtype == bfloat16:
        raise TypeError(
            "tile_matmul() does not support a bfloat16 'out' tile. "
            "Allowed 'out' dtypes are float16, float32, and float64."
        )
    if options["enable_backward"] and (a.type.dtype == bfloat16 or b.type.dtype == bfloat16):
        raise AdjointUnsupportedError(
            "tile_matmul() does not support bfloat16 'a' or 'b' tiles when the backward pass is enabled. "
            "Allowed accumulator dtypes are float16, float32, and float64 (the backward pass uses 'a' "
            "and 'b' as accumulators for adjA and adjB). If gradients are not needed, disable the backward pass "
            "for the kernel, e.g. `@wp.kernel(enable_backward=False)`, or for its module, e.g. "
            "`wp.set_module_options({'enable_backward': False})`. A `@wp.func` that calls tile_matmul() with "
            "such tiles needs the backward pass disabled for every kernel that calls it, and cannot be "
            "differentiated with wp.grad()."
        )

    if (
        (a.type.shape[1] != b.type.shape[0])
        or (a.type.shape[0] != out.type.shape[0])
        or (b.type.shape[1] != out.type.shape[1])
    ):
        raise ValueError("tile_matmul(A, B, C) requires sizes of A, B and C to be consistent for a matmul")

    # set the storage type to the inputs to shared
    a.type.storage = "shared"
    b.type.storage = "shared"
    out.type.storage = "shared"

    M, K = a.type.shape[0], a.type.shape[1]
    _, N = b.type.shape[0], b.type.shape[1]
    num_threads = options["block_dim"]
    arch = options["output_arch"]

    if (
        arch is None
        or not warp._src.context.runtime.core.wp_is_mathdx_enabled()
        or not options.get("enable_mathdx_gemm", True)
    ):
        # CPU/no-MathDx dispatch (or mathdx GEMM disabled via module option)
        if lto_precision == "tf32" and builder is not None and builder.target is not None:
            log_warning(
                "tile_matmul() cannot honor precision='tf32' for this compilation; falling back to default precision."
            )
        return ((0, 0, 0, a, b, out, alpha, beta), (), [], 0)
    else:
        if lto_precision == "tf32" and arch < 80:
            # cuBLASDx supports TF32 input precision from compute capability 8.0.
            log_warning(
                "tile_matmul() cannot honor precision='tf32' for this compilation; falling back to default precision."
            )
            lto_precision = None

        def tile_flip_layout(layout):
            if layout == "rowmajor":
                return "colmajor"
            elif layout == "colmajor":
                return "rowmajor"
            else:
                raise ValueError(f"unexpected layout {layout!r}")

        def gemm_operand_ld(t):
            # Derive (arrangement, leading dimension) from the tile's strides.
            # Returns None if the strides do not fit a leading dimension,
            # e.g. a broadcast tile with a zero stride.
            rows, cols = t.shape
            s0, s1 = t.strides
            row_ld = s0 if (s1 == 1 and s0 >= cols) else None
            col_ld = s1 if (s0 == 1 and s1 >= rows) else None
            # a single row or column fits both; prefer the tile's layout tag
            if t.layout == "colmajor":
                pairs = (("colmajor", col_ld), ("rowmajor", row_ld))
            else:
                pairs = (("rowmajor", row_ld), ("colmajor", col_ld))
            for arrangement, ld in pairs:
                if ld is not None:
                    return (arrangement, ld)
            return None

        # derive each operand's arrangement and leading dimension from its strides,
        # so non-dense operands (e.g. a tile_view into a wider tile) are read correctly
        operands = []
        for t in (a.type, b.type, out.type):
            derived = gemm_operand_ld(t)
            if derived is None:
                # fall back to the scalar GEMM, which handles arbitrary strides
                log_warning(
                    f"tile_matmul() operand with shape={tuple(t.shape)} strides={tuple(t.strides)} "
                    "cannot be expressed as a cuBLASDx leading dimension; using the scalar GEMM path."
                )
                return ((0, 0, 0, a, b, out, alpha, beta), (), [], 0)
            operands.append(derived)

        (arr_a, ld_a), (arr_b, ld_b), (arr_c, ld_c) = operands

        def base_aligned(t):
            """Return whether the tile's shared-memory base pointer is known to be 16-byte aligned.

            A tile that owns its shared storage comes from the 16-byte-aligned allocator, while
            views, reshapes, and transposes alias an arbitrary offset. A ``@wp.func`` parameter's
            type is the annotation, which cannot tell whether the caller passed an owner or a view,
            so it is never treated as aligned.
            """
            return t.type.owner and not t.is_parameter

        aligned_a, aligned_b, aligned_c = base_aligned(a), base_aligned(b), base_aligned(out)

        def dense_extent(arrangement, rows, cols):
            return cols if arrangement == "rowmajor" else rows

        gemm_is_dense = (
            ld_a == dense_extent(arr_a, M, K)
            and ld_b == dense_extent(arr_b, K, N)
            and ld_c == dense_extent(arr_c, M, N)
        )

        # cuBLASDx can reject a GEMM whose LTO bakes in explicit leading dimensions.
        # Known case: NVBUG 5218000 (CUDA 12.8.0/12.8.1/12.9.0, fixed in 12.9.1),
        # which affects configurations combining:
        #   - a narrow precision (fp8, fp16, bf16, int8 -- not fp32/fp64)
        #   - a size where any of M/N/K is not a multiple of 16
        #   - a static LeadingDimension operator, under high register pressure
        # cuBLASDx 0.4+ hard-fails these configurations with a static_assert; see
        # https://docs.nvidia.com/cuda/cublasdx/0.4.0/release_notes.html#known-issues
        #
        # The compiler that matters is the one libmathdx embeds, which Python cannot
        # detect, so for exactly these configurations a compile failure falls back to
        # the scalar GEMM (on fixed toolchains the compile succeeds and keeps the
        # cuBLASDx path). Any other failure is a genuine error and raises.
        allow_lto_compile_failure_fallback = (
            not gemm_is_dense
            and any(t.dtype in (float16, bfloat16, vec2h) for t in (a.type, b.type, out.type))
            and any(dim % 16 != 0 for dim in (M, N, K))
        )

        prior_lto_symbols = set(builder.ltoirs)
        try:
            # generate the LTOs
            #    C += A * B
            (fun_forward, lto_forward) = warp._src.build.build_lto_dot(
                M,
                N,
                K,
                a.type.dtype,
                b.type.dtype,
                out.type.dtype,
                arr_a,
                arr_b,
                arr_c,
                arch,
                num_threads,
                builder,
                lda=ld_a,
                ldb=ld_b,
                ldc=ld_c,
                aligned_bases=(aligned_a, aligned_b, aligned_c),
                precision=lto_precision,
            )
            if options["enable_backward"]:
                # adjA += adjC * B^T - Transpose ~= flipped layout
                (fun_backward_A, lto_backward_A) = warp._src.build.build_lto_dot(
                    M,
                    K,
                    N,
                    out.type.dtype,
                    b.type.dtype,
                    a.type.dtype,
                    arr_c,
                    tile_flip_layout(arr_b),
                    arr_a,
                    arch,
                    num_threads,
                    builder,
                    lda=ld_c,
                    ldb=ld_b,
                    ldc=ld_a,
                    aligned_bases=(aligned_c, aligned_b, aligned_a),
                    precision=lto_precision,
                )
                # adjB += A^T * adjC - Transpose ~= flipped layout
                (fun_backward_B, lto_backward_B) = warp._src.build.build_lto_dot(
                    K,
                    N,
                    M,
                    a.type.dtype,
                    out.type.dtype,
                    b.type.dtype,
                    tile_flip_layout(arr_a),
                    arr_c,
                    arr_b,
                    arch,
                    num_threads,
                    builder,
                    lda=ld_a,
                    ldb=ld_c,
                    ldc=ld_b,
                    aligned_bases=(aligned_a, aligned_c, aligned_b),
                    precision=lto_precision,
                )
            else:
                # adjoints aren't computed, so we reuse fun_forward as a dummy arg
                (fun_backward_A, lto_backward_A) = (fun_forward, None)
                (fun_backward_B, lto_backward_B) = (fun_forward, None)
        except RuntimeError as err:
            if not allow_lto_compile_failure_fallback:
                raise
            # unregister LTOs added by the calls above that did succeed
            for symbol in set(builder.ltoirs) - prior_lto_symbols:
                builder.ltoirs.pop(symbol, None)
                builder.ltoirs_decl.pop(symbol, None)
            log_warning(f"tile_matmul() falling back to the scalar GEMM path: {err}")
            return ((0, 0, 0, a, b, out, alpha, beta), (), [], 0)

        return (
            (
                Var(fun_forward, str, False, True, False),
                Var(fun_backward_A, str, False, True, False),
                Var(fun_backward_B, str, False, True, False),
                a,
                b,
                out,
                alpha,
                beta,
            ),
            (),
            [lto_forward, lto_backward_A, lto_backward_B],
            0,
        )


add_builtin(
    "tile_matmul",
    input_types={
        "a": tile(dtype=Float, shape=tuple[int, int]),
        "b": tile(dtype=Float, shape=tuple[int, int]),
        "out": tile(dtype=Float, shape=tuple[int, int]),
        "alpha": Float,
        "beta": Float,
        "precision": str,
    },
    defaults={"alpha": 1.0, "beta": 1.0, "precision": "default"},
    value_func=tile_matmul_out_value_func,
    lto_dispatch_func=tile_matmul_lto_dispatch_func,
    native_func="tile_matmul_acc",
    variadic=False,
    doc="""Accumulate the matrix product ``a @ b`` into an existing tile.

    Computes ``out = alpha * a @ b + beta * out``, updating ``out`` in place. ``out`` is
    read only when ``beta`` is nonzero, so it must be initialized before the call unless
    ``beta`` is zero. Use the ``wp.tile_matmul(a, b)`` overload to obtain a freshly computed
    tile instead.

    ``out`` must not alias ``a`` or ``b``: the operands are read while ``out`` is being
    written, so overlapping tiles give undefined results. Passing the same tile as both
    ``a`` and ``b`` is fine.

    This is a cooperative operation, so every thread in the block must call it.

    ``a``, ``b``, and ``out`` may independently use ``float16``, ``float32``, or
    ``float64``. Accumulation uses the dtype of ``out``.

    Currently, ``a`` and ``b`` may also use ``bfloat16``, but such a product cannot be
    differentiated. Disable the backward pass for the calling kernel with
    ``@wp.kernel(enable_backward=False)`` or the module option ``enable_backward=False``.

    Apart from the ``M``, ``N``, and ``K`` extents having to agree, the shapes are
    unconstrained, but large tiles may exhaust shared memory or fail to compile the
    cuBLASDx kernel.

    Tile data is migrated to shared memory when necessary.

    On CUDA devices, Warp uses cuBLASDx when it is built with libmathdx and
    :attr:`warp.config.enable_mathdx_gemm` (or the ``enable_mathdx_gemm`` module option)
    is ``True``, unless an operand's strides cannot be expressed as a cuBLASDx leading
    dimension. Otherwise, and on the CPU, it uses a scalar GEMM, which is slower than
    cuBLASDx on CUDA devices.

    Passing ``beta=0`` cuts gradient flow to the previous contents of ``out``. The scalar
    ``alpha`` and ``beta`` arguments do not receive gradients.

    Args:
        a: A tile with ``shape=(M, K)``.
        b: A tile with ``shape=(K, N)``.
        out: A tile with ``shape=(M, N)`` that the product is accumulated into. Must be
            initialized unless ``beta`` is zero.
        alpha: Scaling factor applied to the product ``a @ b``.
        beta: Scaling factor applied to the incoming contents of ``out``.
        precision: Compute precision, specified as the string literal ``"default"`` or ``"tf32"``.
            ``"default"`` uses the tile data type. ``"tf32"`` uses TF32 input precision with
            ``float32`` accumulation, without changing tile storage. The adjoint products use
            the same precision. Tensor Core use depends on the GEMM configuration. Honored by
            the cuBLASDx GEMM on CUDA compile targets of compute capability 8.0 or higher. On
            the CPU, on older CUDA compile targets, or when MathDx GEMM is unavailable or
            disabled (see :attr:`warp.config.enable_mathdx_gemm`), Warp computes in ``float32``
            and logs a warning when the module is compiled. The same fallback applies when
            operand strides cannot be represented by cuBLASDx leading dimensions.

    Raises:
        TypeError: If ``precision="tf32"`` is used with tiles other than ``float32`` for
            ``a``, ``b``, and ``out``.
        ValueError: If ``precision`` is not the string literal ``"default"`` or ``"tf32"``.

    Example:

        .. testsetup::

            __name__ = "warp_docs_tile_matmul"

        .. testcode::

            @wp.kernel
            def gemm(a: wp.array2d[float], b: wp.array2d[float], out: wp.array2d[float]):
                # beta defaults to 1, so initialize the accumulator before adding the products
                out_tile = wp.tile_zeros(shape=(4, 8), dtype=float)
                # accumulate the partial products over two slices of the shared dimension
                for k in range(2):
                    a_tile = wp.tile_load(a, shape=(4, 3), offset=(0, k * 3))
                    b_tile = wp.tile_load(b, shape=(3, 8), offset=(k * 3, 0))
                    wp.tile_matmul(a_tile, b_tile, out_tile)
                wp.tile_store(out, out_tile)

            a = wp.array(np.arange(24, dtype=np.float32).reshape(4, 6))
            b = wp.array(np.arange(48, dtype=np.float32).reshape(6, 8))
            out = wp.zeros((4, 8), dtype=float)

            # one full warp cooperates on the 32 output entries
            wp.launch_tiled(gemm, dim=1, inputs=[a, b], outputs=[out], block_dim=32)

            print(out.numpy())

        .. testoutput::

            [[ 440.  455.  470.  485.  500.  515.  530.  545.]
             [1160. 1211. 1262. 1313. 1364. 1415. 1466. 1517.]
             [1880. 1967. 2054. 2141. 2228. 2315. 2402. 2489.]
             [2600. 2723. 2846. 2969. 3092. 3215. 3338. 3461.]]""",
    group="Tile Primitives",
    export=False,
)

add_builtin(
    "tile_matmul",
    input_types={
        "a": tile(dtype=Float, shape=tuple[int, int]),
        "b": tile(dtype=Float, shape=tuple[int, int]),
        "alpha": Float,
        "precision": str,
    },
    defaults={"alpha": 1.0, "precision": "default"},
    value_func=tile_matmul_value_func,
    lto_dispatch_func=tile_matmul_lto_dispatch_func,
    variadic=False,
    doc="""Compute the matrix product ``a @ b``.

    Unlike the accumulating form ``wp.tile_matmul(a, b, out)``, no tile is read for the
    result, so nothing has to be initialized.

    The product is accumulated in ``a``'s dtype, so ``a`` may not be ``bfloat16``.
    Unlike ``wp.tile_matmul(a, b, out)``, where ``out``'s dtype sets the accumulation
    dtype, the result dtype cannot be chosen independently of ``a``. Backend selection
    matches ``wp.tile_matmul(a, b, out)``; see that overload for details and a usage
    example.

    This is a cooperative operation, so every thread in the block must call it.

    Args:
        a: A tile with ``shape=(M, K)``.
        b: A tile with ``shape=(K, N)``.
        alpha: Scaling factor applied to the product ``a @ b``. It does not receive a gradient.
        precision: Compute precision, specified as the string literal ``"default"`` or ``"tf32"``.
            ``"default"`` uses the tile data type. ``"tf32"`` uses TF32 input precision with
            ``float32`` accumulation, without changing tile storage. The adjoint products use
            the same precision. Tensor Core use depends on the GEMM configuration. Honored by
            the cuBLASDx GEMM on CUDA compile targets of compute capability 8.0 or higher. On
            the CPU, on older CUDA compile targets, or when MathDx GEMM is unavailable or
            disabled (see :attr:`warp.config.enable_mathdx_gemm`), Warp computes in ``float32``
            and logs a warning when the module is compiled. The same fallback applies when
            operand strides cannot be represented by cuBLASDx leading dimensions.

    Returns:
        A new tile in shared memory with ``shape=(M, N)`` and the same dtype as ``a``,
        holding ``alpha * a @ b``.

    Raises:
        TypeError: If ``precision="tf32"`` is used with tiles other than ``float32`` for
            ``a`` and ``b``.
        ValueError: If ``precision`` is not the string literal ``"default"`` or ``"tf32"``.""",
    group="Tile Primitives",
    export=False,
)


def _tile_matmul_complex_unsupported():
    """Raise a ``TypeError`` explaining that complex tiles are unsupported by ``tile_matmul()``."""
    raise TypeError(
        "tile_matmul() does not support complex tiles (vec2h, vec2f, vec2d). Complex matrix "
        "multiplication is not implemented; use real float tiles (float16, bfloat16, float32, or float64)."
    )


def _tile_matmul_out_complex_value_func(arg_types, arg_values):
    """Reject complex tiles for the ``tile_matmul(a, b, out)`` form.

    Only returns during the argument-free documentation probe; any real call raises.
    """
    if arg_types is None:
        return None
    _tile_matmul_complex_unsupported()


def _tile_matmul_complex_value_func(arg_types, arg_values):
    """Reject complex tiles for the returning form ``c = tile_matmul(a, b)``.

    Only returns during the argument-free documentation probe; any real call raises.
    """
    if arg_types is None:
        return tile(dtype=vec2f, shape=tuple[int, int])
    _tile_matmul_complex_unsupported()


# Error-only overloads. A complex (vec2) tile does not match the real-float overloads above, so a
# call like wp.tile_matmul(complex_a, complex_b) would otherwise fail with an opaque "couldn't find
# function overload" error. These hidden overloads match vec2 tiles solely so the value func can
# raise an actionable message. They are never dispatched -- the value func raises first.
add_builtin(
    "tile_matmul",
    input_types={
        "a": tile(dtype=vector(length=2, dtype=Float), shape=tuple[int, int]),
        "b": tile(dtype=vector(length=2, dtype=Float), shape=tuple[int, int]),
        "out": tile(dtype=vector(length=2, dtype=Float), shape=tuple[int, int]),
        "alpha": Float,
        "beta": Float,
        "precision": str,
    },
    defaults={"alpha": 1.0, "beta": 1.0, "precision": "default"},
    value_func=_tile_matmul_out_complex_value_func,
    variadic=False,
    group="Tile Primitives",
    export=False,
    hidden=True,
)

add_builtin(
    "tile_matmul",
    input_types={
        "a": tile(dtype=vector(length=2, dtype=Float), shape=tuple[int, int]),
        "b": tile(dtype=vector(length=2, dtype=Float), shape=tuple[int, int]),
        "alpha": Float,
        "precision": str,
    },
    defaults={"alpha": 1.0, "precision": "default"},
    value_func=_tile_matmul_complex_value_func,
    variadic=False,
    group="Tile Primitives",
    export=False,
    hidden=True,
)


##
## FFT
##
def tile_fft_generic_value_func(arg_types, arg_values, func_name="tile_fft"):
    if arg_types is None:
        return None

    if len(arg_types) != 1:
        raise TypeError(f"{func_name}() takes exactly 1 positional argument but {len(arg_types)} were given")

    inout = arg_types["inout"]

    if not is_tile(inout):
        raise TypeError(f"{func_name}() argument must be a tile, got {inout!r}")

    if inout.storage != "register":
        raise ValueError(f"{func_name}() argument must have 'register' storage, got {inout.storage}")

    if inout.dtype not in [vec2f, vec2d]:
        raise TypeError(
            f"{func_name}() argument must be a tile of vec2f or vec2d (interpreted as complex) entries, got {inout.dtype!r}"
        )

    if len(inout.shape) < 2:
        raise ValueError(f"{func_name}() argument must be a tile with at least 2 dimensions, got {len(inout.shape)}D")

    return None


def tile_fft_generic_lto_dispatch_func(
    arg_types: Mapping[str, type],
    return_type: Any,
    return_values: List[Var],
    arg_values: Mapping[str, Var],
    options: Mapping[str, Any],
    builder: warp._src.context.ModuleBuilder,
    direction: str | None = None,
):
    inout = arg_values["inout"]
    inout.type.storage = "register"

    # see libcufftdx.hpp
    if direction == "forward":
        fwd_dir = 0  # CUFFTDX_DIRECTION_FORWARD
        bwd_direction = "inverse"
        bwd_dir = 1  # CUFFTDX_DIRECTION_INVERSE
    elif direction == "inverse":
        fwd_dir = 1  # CUFFTDX_DIRECTION_INVERSE
        bwd_direction = "forward"
        bwd_dir = 0  # CUFFTDX_DIRECTION_FORWARD
    else:
        raise ValueError(f"Invalid direction: {direction!r}.  Expected 'forward' or 'inverse'.")

    if inout.type.dtype == vec2f:
        dtype = "wp::vec2f"
        precision = 5  # COMMONDX_PRECISION_F32
    elif inout.type.dtype == vec2d:
        dtype = "wp::vec2d"
        precision = 6  # COMMONDX_PRECISION_F64
    else:
        raise TypeError(f"Unsupported data type, got {dtype!r}")

    # batch = product of all leading dims, size = last (FFT) dim
    batch, size = math.prod(inout.type.shape[:-1]), inout.type.shape[-1]
    num_threads = options["block_dim"]
    arch = options["output_arch"]
    ept = size // num_threads

    func_name = "tile_fft" if direction == "forward" else "tile_ifft"
    use_mathdx = (
        arch is not None
        and warp._src.context.runtime.core.wp_is_mathdx_enabled()
        and options.get("enable_mathdx_fft", True)
    )

    if not use_mathdx:
        # CPU sequential or GPU cooperative scalar path. Both go through
        # `wp::tile_fft_entry` with a literal `0` for the LTO function name;
        # `wp_is_null_func<int>::value` selects the scalar branch at template
        # instantiation, mirroring how `tile_matmul` handles the same case.
        if arch is not None:
            # GPU cooperative path requires power-of-two FFT size (cooperative
            # mixed-radix would mean reimplementing cuFFTDx) and ept >= 1 so
            # every thread participates in at least one butterfly per stage.
            if size <= 0 or (size & (size - 1)) != 0:
                raise ValueError(
                    f"{func_name}() on GPU without libmathdx requires a power-of-two FFT size, "
                    f"got {size}. Build Warp with libmathdx (cuFFTDx) for arbitrary sizes, "
                    f"or run on CPU."
                )
            if size % num_threads != 0:
                raise ValueError(
                    f"{func_name}() on GPU without libmathdx requires fft_size to be divisible "
                    f"by block_dim (got fft_size={size}, block_dim={num_threads})."
                )
            # Shared scratch holds one batch worth of complex data; reused
            # across batches inside `tile_fft_gpu_impl`.
            dtype_size = 2 * (4 if precision == 5 else 8)
            shared_memory_bytes = size * dtype_size
        elif num_threads == 1:
            # The sequential CPU path supports a direct-DFT fallback for
            # non-power-of-two transforms.
            if (size & (size - 1)) != 0 and size > 4096:
                raise ValueError(
                    f"{func_name}() on CPU with a non-power-of-two FFT size is limited to "
                    f"4096 elements, got {size}. Use a power-of-two size for larger transforms."
                )
            shared_memory_bytes = 0
        else:
            # Cooperative CPU fibers use the same scalar butterfly path and
            # shared scratch constraints as a GPU build without libmathdx.
            if size <= 0 or (size & (size - 1)) != 0:
                raise ValueError(
                    f"{func_name}() on CPU with block_dim={num_threads} (>1) requires a "
                    f"power-of-two FFT size, got {size}. Use block_dim=1 for arbitrary sizes "
                    f"up to 4096."
                )
            if size % num_threads != 0:
                raise ValueError(
                    f"{func_name}() on CPU requires fft_size to be divisible by block_dim "
                    f"(got fft_size={size}, block_dim={num_threads})."
                )
            if size // num_threads < 1:
                raise ValueError(
                    f"{func_name}() on CPU requires block_dim <= fft_size "
                    f"(got fft_size={size}, block_dim={num_threads})."
                )
            dtype_size = 2 * (4 if precision == 5 else 8)
            shared_memory_bytes = size * dtype_size

        lto_placeholder = "/* scalar */ 0"
        return (
            (
                Var(lto_placeholder, str, False, True, False),
                Var(lto_placeholder, str, False, True, False),
                Var(dtype, str, False, True, False),
                Var(str(shared_memory_bytes), str, False, True, False),
                Var(str(batch), str, False, True, False),
                Var(str(ept), str, False, True, False),
                inout,
            ),
            [],
            [],
            shared_memory_bytes,
        )

    # GPU cuFFTDx LTO path.
    if ept < 2:
        raise ValueError(
            f"{func_name}() requires at least 2 elements per thread, but got ept={ept} "
            f"(fft_size={size}, block_dim={num_threads}). "
            f"Reduce block_dim to at most {size // 2} for this FFT size."
        )

    # generate the forward LTO
    lto_symbol_fwd, lto_code_data_fwd, shared_memory_bytes = warp._src.build.build_lto_fft(
        arch, size, ept, direction, fwd_dir, precision, builder
    )

    if options["enable_backward"]:
        # generate the backward LTO (inverse direction for adjoint)
        # shared memory requirements are identical since tile sizes match
        lto_symbol_bwd, lto_code_data_bwd, _ = warp._src.build.build_lto_fft(
            arch, size, ept, bwd_direction, bwd_dir, precision, builder
        )
    else:
        # adjoints aren't computed, so we reuse forward symbol as a dummy arg
        lto_symbol_bwd = lto_symbol_fwd
        lto_code_data_bwd = None

    return (
        (
            Var(lto_symbol_fwd, str, False, True, False),
            Var(lto_symbol_bwd, str, False, True, False),
            Var(dtype, str, False, True, False),
            Var(str(shared_memory_bytes), str, False, True, False),
            Var(str(batch), str, False, True, False),
            Var(str(ept), str, False, True, False),
            inout,
        ),
        [],
        [lto_code_data_fwd, lto_code_data_bwd],
        shared_memory_bytes,
    )


add_builtin(
    "tile_fft",
    input_types={"inout": tile(dtype=vector(length=2, dtype=Float), shape=tuple[int, ...])},
    value_func=functools.partial(tile_fft_generic_value_func, func_name="tile_fft"),
    lto_dispatch_func=functools.partial(tile_fft_generic_lto_dispatch_func, direction="forward"),
    variadic=True,
    doc="""Compute the forward FFT along the last dimension of an N-D tile, in place.

    All leading dimensions are treated as independent batches and the last dimension is
    the transform size ``N``. The tile must have at least two dimensions and ``register``
    storage. ``inout`` is overwritten with its transform.

    Each element is a ``vec2`` interpreted as a complex number, with component ``0`` the
    real part and component ``1`` the imaginary part. The transform is the standard
    unnormalized DFT, ``X[k] = sum_n x[n] * exp(-2*pi*i*k*n/N)``, with output bins in the
    usual order ``k = 0 ... N-1``, matching :func:`numpy.fft.fft`. Because no scaling is
    applied, a forward transform followed by an inverse transform multiplies the data by
    ``N``; normalization is left to the caller.

    Supported dtypes are ``vec2f`` and ``vec2d``.

    This is a cooperative operation, so every thread in the block must call it.

    Backward propagation applies an inverse FFT along the last dimension to the incoming
    gradient, without dividing by ``N``.

    A MathDx-enabled build is not required, but the supported transform sizes depend on
    the backend:

    * **CPU**: any power-of-two size; non-power-of-two sizes go through an ``O(N^2)`` DFT
      and support at most 4096 elements per transform.
    * **GPU with libmathdx** (cuFFTDx), unless disabled by
      :attr:`warp.config.enable_mathdx_fft` or the ``enable_mathdx_fft`` module option:
      supported ``N`` and ``block_dim`` combinations depend on the build. ``block_dim``
      must be at most ``N/2``.
    * **GPU without libmathdx**, or with cuFFTDx disabled: power-of-two sizes only, and
      ``N`` must be divisible by ``block_dim``. Compiles faster but runs slower than the
      cuFFTDx path.

    Unsupported transform sizes or block dimensions raise an exception during kernel
    compilation, usually on the first launch.

    Args:
        inout: The tile to transform in place.

    Example:

        .. testsetup::

            __name__ = "warp_docs_tile_fft"

        .. testcode::

            @wp.kernel
            def spectrum(x: wp.array2d[wp.vec2f]):
                x_tile = wp.tile_load(x, shape=(2, 4))
                wp.tile_fft(x_tile)
                wp.tile_store(x, x_tile)

            # two batches of four real samples; the FFT runs along the last dimension
            signal = np.zeros((2, 4, 2), dtype=np.float32)
            signal[0, :, 0] = [1.0, 2.0, 3.0, 4.0]
            signal[1, :, 0] = [4.0, 3.0, 2.0, 1.0]
            x = wp.array(signal, dtype=wp.vec2f)

            # each thread owns two samples from every batch
            wp.launch_tiled(spectrum, dim=1, inputs=[x], block_dim=2)

            print(np.round(x.numpy(), 3))

        .. testoutput::

            [[[10.  0.]
              [-2.  2.]
              [-2.  0.]
              [-2. -2.]]

             [[10.  0.]
              [ 2. -2.]
              [ 2.  0.]
              [ 2.  2.]]]""",
    group="Tile Primitives",
    export=False,
    namespace="",
)

add_builtin(
    "tile_ifft",
    input_types={"inout": tile(dtype=vector(length=2, dtype=Float), shape=tuple[int, ...])},
    value_func=functools.partial(tile_fft_generic_value_func, func_name="tile_ifft"),
    lto_dispatch_func=functools.partial(tile_fft_generic_lto_dispatch_func, direction="inverse"),
    variadic=True,
    doc="""Compute the inverse FFT along the last dimension of an N-D tile, in place.

    Identical to :func:`~warp.tile_fft` apart from the sign of the exponent:
    ``x[n] = sum_k X[k] * exp(+2*pi*i*k*n/N)``. The transform is unnormalized -- it does
    not divide by ``N`` -- so a forward transform followed by an inverse transform
    multiplies the data by ``N``. ``inout`` is overwritten with its inverse transform.

    Supported dtypes, tile requirements, backend selection, and the supported transform
    sizes are the same as for :func:`~warp.tile_fft`; see it for details and a usage
    example.

    This is a cooperative operation, so every thread in the block must call it.

    Args:
        inout: The tile to transform in place.""",
    group="Tile Primitives",
    export=False,
    namespace="",
)


cusolver_function_map = {"getrf_no_pivot": 0, "potrf": 2, "potrs": 3, "trsm": 4, "getrf_partial_pivot": 5}

cusolver_type_map = {float32: ("wp::float32", 5), float64: ("wp::float64", 6)}

cusolver_fill_mode_map = {"upper": 0, "lower": 1}

cusolver_side_map = {"-": -1, "left": 0, "right": 1}

cusolver_diag_map = {"-": -1, "unit": 0, "nounit": 1}


def tile_lu_value_func(arg_types, arg_values):
    if arg_types is None:
        return (
            tile(dtype=Float, shape=tuple[int, int]),
            tile(dtype=int32, shape=tuple[int]),
            tile(dtype=int32, shape=tuple[int]),
        )

    a = arg_types["A"]
    if not is_tile(a):
        raise TypeError(f"tile_lu() argument must be a tile, got {a!r}")
    if len(a.shape) != 2:
        raise ValueError("tile_lu() argument must be a 2D tile")
    if a.shape[0] != a.shape[1]:
        raise ValueError("tile_lu() argument must be square")
    if a.dtype not in cusolver_type_map:
        raise TypeError("tile_lu() argument must be a tile of float32 or float64 entries")

    # Materialize views into a dense output suitable for the solver's fixed leading dimension.
    return (
        tile(dtype=a.dtype, shape=a.shape, storage="shared"),
        tile(dtype=int32, shape=(a.shape[0],), storage="shared"),
        tile(dtype=int32, shape=(1,), storage="shared"),
    )


def tile_lu_lto_dispatch_func(arg_types, return_type, return_values, arg_values, options, builder):
    a = arg_values["A"]
    a.type.storage = "shared"
    n = a.type.shape[0]
    scratch_bytes = n * n * type_size_in_bytes(a.type.dtype) if options["enable_backward"] else 0
    arch = options["output_arch"]
    if (
        arch is None
        or not warp._src.context.runtime.core.wp_is_mathdx_enabled()
        or not options.get("enable_mathdx_solver", True)
    ):
        # Cooperative CPU adjoints allocate scratch from the shared tile arena.
        return ((0, 0, 0, a), [], [], scratch_bytes if arch is None else 0)

    out = return_values[0]
    dtype, precision = cusolver_type_map[a.type.dtype]
    smem_bytes = 2 * n * n * type_size_in_bytes(a.type.dtype) + (n + 1) * 4 + scratch_bytes
    symbol, code = warp._src.build.build_lto_solver(
        n,
        n,
        1,
        "getrf_partial_pivot",
        cusolver_function_map["getrf_partial_pivot"],
        cusolver_side_map["-"],
        cusolver_diag_map["-"],
        out.type.layout,
        out.type.layout,
        -1,  # LU reads the full matrix; cuSOLVERDx rejects a FillMode operator.
        arch,
        precision,
        options["block_dim"],
        f"({dtype}*, int*, int*)",
        builder,
        smem_estimate_bytes=smem_bytes,
    )
    functions = [Var(symbol, str, False, True, False)]
    ltoirs = [code]
    if options["enable_backward"]:
        # The output is dense row-major; column-major exposes its transpose.
        # Solve L^T * X = W, then Y * U^T = X, without unpacking the factors.
        for side, diagonal, triangle in (("left", "unit", "upper"), ("right", "nounit", "lower")):
            symbol, code = warp._src.build.build_lto_solver(
                n,
                n,
                1,
                "trsm",
                cusolver_function_map["trsm"],
                cusolver_side_map[side],
                cusolver_diag_map[diagonal],
                "colmajor",
                "rowmajor",
                cusolver_fill_mode_map[triangle],
                arch,
                precision,
                options["block_dim"],
                f"({dtype}*, {dtype}*)",
                builder,
                smem_estimate_bytes=smem_bytes,
            )
            functions.append(Var(symbol, str, False, True, False))
            ltoirs.append(code)
    else:
        functions.extend((0, 0))
    return ((*functions, a), [], ltoirs, 0)


add_builtin(
    "tile_lu",
    input_types={"A": tile(dtype=Float, shape=tuple[int, int])},
    value_func=tile_lu_value_func,
    lto_dispatch_func=tile_lu_lto_dispatch_func,
    doc="""Compute an LU factorization with partial pivoting of a square tile ``A``.

    ``A`` is not modified. The factorization completes even for singular inputs.

    Supports ``float32`` and ``float64``. On CUDA, uses cuSOLVERDx when available
    and :attr:`warp.config.enable_mathdx_solver` is enabled (also configurable per
    module). Otherwise uses a cooperative native implementation, including on CPU.
    Pivot choices may differ between backends when magnitudes are tied.

    This is a cooperative operation, so every thread in the block must call it.

    Gradients propagate through ``lu`` to ``A`` with the recorded pivot sequence
    held fixed. ``pivots`` and ``info`` are nondifferentiable. Gradients are
    undefined for singular inputs and where the selected pivot sequence changes.

    Args:
        A: A square tile with ``shape=(N, N)``.

    Returns:
        A tuple ``(lu, pivots, info)`` of tiles in shared storage:

        - ``lu``: The packed factors, with ``shape=(N, N)``. The upper triangle
          holds ``U``. The strict lower triangle holds ``L``, whose unit diagonal
          is implicit and not stored.
        - ``pivots``: Zero-based row-swap indices, as an ``int32`` tile with
          ``shape=(N,)``. Swapping rows ``k`` and ``pivots[k]`` of ``A`` for
          ``k = 0, 1, ..., N-1`` in that order gives ``P @ A = L @ U``. The
          indices are a sequence of swaps, not a permutation vector.
        - ``info``: An ``int32`` tile with ``shape=(1,)``. ``info[0] == 0``
          indicates success. A positive value ``i`` indicates that
          ``U[i-1, i-1]`` is exactly zero, so the factors cannot be used for a
          nonsingular solve. ``info`` does not estimate conditioning.

    Example:

        .. testsetup::

            __name__ = "warp_docs_tile_lu"

        .. testcode::

            @wp.kernel
            def solve_linear_system(a: wp.array2d[float], b: wp.array[float], x: wp.array[float], status: wp.array[int]):
                lu, pivots, info = wp.tile_lu(wp.tile_load(a, shape=(3, 3)))
                status[0] = info[0]
                if info[0] == 0:
                    # every thread solves the small system with the shared factors
                    y = wp.vec3(b[0], b[1], b[2])

                    # apply the row swaps to the right-hand side in order
                    for k in range(3):
                        p = pivots[k]
                        swapped = y[k]
                        y[k] = y[p]
                        y[p] = swapped

                    # forward substitution with the implicit unit diagonal of L
                    for i in range(3):
                        for j in range(i):
                            y[i] -= lu[i, j] * y[j]

                    # back substitution with U
                    for i in range(2, -1, -1):
                        for j in range(i + 1, 3):
                            y[i] -= lu[i, j] * y[j]
                        y[i] /= lu[i, i]

                    for i in range(3):
                        x[i] = y[i]

            # the zero in the top-left corner requires a row swap
            a = wp.array(np.array([[0.0, 2.0, 1.0], [1.0, 1.0, 1.0], [2.0, 1.0, 0.0]], dtype=np.float32))
            b = wp.array(np.array([7.0, 6.0, 4.0], dtype=np.float32))
            x = wp.zeros(3, dtype=float)
            status = wp.zeros(1, dtype=int)

            wp.launch_tiled(solve_linear_system, dim=1, inputs=[a, b], outputs=[x, status], block_dim=32)

            print(status.numpy()[0])
            print(np.round(x.numpy(), 3))

        .. testoutput::

            0
            [1. 2. 3.]
    """,
    group="Tile Primitives",
    export=False,
)


##
## Symmetric indefinite factorization
##
def tile_ldlt_value_func(arg_types, arg_values):
    if arg_types is None:
        return (
            tile(dtype=Float, shape=tuple[int, int]),
            tile(dtype=int32, shape=tuple[int]),
            tile(dtype=int32, shape=tuple[int]),
        )
    a = arg_types["A"]
    if not is_tile(a):
        raise TypeError(f"tile_ldlt() argument must be a tile, got {a!r}")
    if len(a.shape) != 2 or a.shape[0] != a.shape[1] or a.shape[0] < 1:
        raise ValueError("tile_ldlt() argument must be a nonempty square 2D tile")
    if a.dtype not in (float32, float64):
        raise TypeError("tile_ldlt() argument must be a tile of float32 or float64 entries")
    return (
        tile(dtype=a.dtype, shape=a.shape, storage="shared"),
        tile(dtype=int32, shape=(a.shape[0],), storage="shared"),
        tile(dtype=int32, shape=(1,), storage="shared"),
    )


def tile_ldlt_dispatch_func(arg_types, return_type, return_values, arg_values, options, builder):
    a = arg_values["A"]
    a.type.storage = "shared"
    upper = _tile_cholesky_extract_fill_mode(arg_values, "tile_ldlt")
    scratch_bytes = 0
    if options["output_arch"] is None:
        scalar_size = type_size_in_bytes(a.type.dtype)
        scratch_bytes = 4 * scalar_size
        if options["enable_backward"]:
            n = a.type.shape[0]
            scratch_bytes = max(scratch_bytes, ((n * n * scalar_size + 15) // 16 + 2 * ((4 * n + 15) // 16)) * 16)
    return ((a,), [upper], [], scratch_bytes)


add_builtin(
    "tile_ldlt",
    input_types={"A": tile(dtype=Float, shape=tuple[int, int]), "fill_mode": str},
    defaults={"fill_mode": "lower"},
    value_func=tile_ldlt_value_func,
    lto_dispatch_func=tile_ldlt_dispatch_func,
    adjoint_uses_template_args=True,
    doc="""Compute a Bunch-Kaufman factorization of a real symmetric square tile.

    Factor the symmetric matrix defined by the selected triangle of ``A`` without
    modifying ``A``; the other triangle is ignored. This is a cooperative operation,
    so every thread in the block must call it.

    Automatic differentiation of the packed factors holds the recorded permutation
    and diagonal-block choices fixed. Pivot indices and status are nondifferentiable.
    Gradients are undefined for singular inputs or at boundaries where the pivot or
    block choices change. Only the selected input triangle receives gradients; each
    off-diagonal input represents both symmetric matrix entries. On CUDA, a kernel
    compiled with backward support reserves additional static shared memory for the
    adjoint, which can limit the tile size. See :ref:`tile_shared_memory_budget` for
    how to budget shared memory and for forward-only options.

    Args:
        A: A nonempty real tile with ``shape=(N, N)`` and dtype ``float32`` or
            ``float64``, with finite entries in the selected triangle.
        fill_mode: Compile-time triangle selector, ``"lower"`` or ``"upper"``.

    Returns:
        A tuple ``(ld, pivots, info)`` of tiles with dense shared storage:

        * ``ld``: The packed factors, with ``shape=(N, N)`` and the dtype of ``A``.
          For ``fill_mode="lower"``, they satisfy ``P @ A @ P.T = L @ D @ L.T``, where
          ``L`` is unit lower triangular and ``D`` is symmetric block diagonal with
          1-by-1 and 2-by-2 blocks. The diagonal of ``ld`` holds the diagonal of ``D``.
          For each 2-by-2 block starting at ``k``, ``ld[k+1, k]`` holds its off-diagonal
          entry, and ``L[k+1, k]`` is zero. All other strict lower entries hold ``L``,
          which is already in permuted row order, so it needs no further row swaps.
          The upper triangle of ``ld`` is zero. For ``fill_mode="upper"``, the storage
          is transposed: ``ld`` holds ``U = L.T`` and the upper triangle of ``D``,
          satisfying ``P @ A @ P.T = U.T @ D @ U``, and the lower triangle is zero.
        * ``pivots``: An ``int32`` tile with ``shape=(N,)`` that encodes the symmetric
          swaps and block sizes for either fill mode. Decode it in increasing index
          order. If ``pivots[k] >= 0``, interchange rows and columns ``k`` and
          ``pivots[k]`` and advance by one, which denotes a 1-by-1 diagonal block.
          Otherwise, ``pivots[k] == pivots[k+1] == -(p+1)`` denotes a 2-by-2 block:
          interchange rows and columns ``k+1`` and ``p``, then advance by two. Apply
          the swaps to an identity permutation to construct ``P``.
        * ``info``: An ``int32`` tile with ``shape=(1,)``. Zero indicates success. A
          positive value ``i`` identifies the first exactly zero 1-by-1 pivot
          ``D[i-1, i-1]``. Factorization completes for singular inputs, but the
          factors cannot then be used for a nonsingular solve. This status does not
          estimate conditioning.

    Example:

        Factor a KKT matrix and check its inertia from the diagonal of ``D``. For this
        matrix every pivot is 1-by-1, so ``P`` follows from the swaps directly.

        .. testsetup::

            __name__ = "warp_docs_tile_ldlt"

        .. testcode::

            @wp.kernel
            def factor_kernel(
                a: wp.array2d[float],
                factors: wp.array2d[float],
                pivots: wp.array[int],
                status: wp.array[int],
            ):
                ld, p, info = wp.tile_ldlt(wp.tile_load(a, shape=(4, 4)))
                wp.tile_store(factors, ld)
                wp.tile_store(pivots, p)
                wp.tile_store(status, info)

            # [[0, C], [C.T, H]] with two constraints and two primal variables
            a_np = np.array(
                [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 4.0, 1.0], [0.0, 1.0, 1.0, 3.0]],
                dtype=np.float32,
            )
            a = wp.array(a_np)
            factors = wp.zeros((4, 4), dtype=float)
            pivots = wp.zeros(4, dtype=int)
            status = wp.zeros(1, dtype=int)

            # one full warp cooperates on the factorization
            wp.launch_tiled(factor_kernel, dim=1, inputs=[a], outputs=[factors, pivots, status], block_dim=32)

            ld = factors.numpy()
            swaps = pivots.numpy()
            perm = np.arange(4)
            for k in range(4):  # all pivots are 1-by-1 here
                perm[[k, swaps[k]]] = perm[[swaps[k], k]]

            ell = np.tril(ld, -1) + np.eye(4)
            reconstructed = ell @ np.diag(np.diag(ld)) @ ell.T
            print(status.numpy()[0], np.allclose(reconstructed, a_np[np.ix_(perm, perm)], atol=1e-5))
            print((np.diag(ld) > 0).sum(), (np.diag(ld) < 0).sum())

        .. testoutput::

            0 True
            2 2""",
    group="Tile Primitives",
    export=False,
)


##
## Cholesky
##
def _tile_cholesky_generic_value_func(inplace: bool, arg_types, arg_values):
    if arg_types is None:
        if inplace:
            return None
        return tile(dtype=Float, shape=tuple[int, int])

    if inplace:
        if len(arg_types) > 3:
            raise TypeError(
                f"tile_cholesky_inplace() takes 1 positional argument and 2 optional arguments but {len(arg_types)} were given"
            )
    elif len(arg_types) > 2:
        raise TypeError(
            f"tile_cholesky() takes 1 positional argument and 1 optional argument but {len(arg_types)} were given"
        )

    a = arg_types["A"]

    if not is_tile(a):
        raise TypeError(f"tile_cholesky() argument must be a tile, got {a!r}")

    if len(a.shape) != 2:
        raise ValueError("tile_cholesky() argument must be a 2D tile")

    if a.shape[0] != a.shape[1]:
        raise ValueError("tile_cholesky() argument must be square")

    if inplace:
        return None
    return tile(dtype=a.dtype, shape=a.shape, layout=a.layout, strides=a.strides, storage="shared")


def tile_cholesky_generic_value_func(arg_types, arg_values):
    return _tile_cholesky_generic_value_func(False, arg_types, arg_values)


def tile_cholesky_inplace_generic_value_func(arg_types, arg_values):
    return _tile_cholesky_generic_value_func(True, arg_types, arg_values)


def _tile_cholesky_extract_fill_mode(arg_values, func_name="tile_cholesky"):
    """Extract fill_mode from arg_values, returning the upper bool."""
    fill_mode_var = arg_values.get("fill_mode")
    if fill_mode_var is not None:
        if not hasattr(fill_mode_var, "constant") or fill_mode_var.constant is None:
            raise ValueError(f"{func_name}() fill_mode must be a compile-time constant")
        fill_mode_str = fill_mode_var.constant
        if fill_mode_str not in ("lower", "upper"):
            raise ValueError(f'{func_name}() fill_mode must be "lower" or "upper"')
    else:
        fill_mode_str = "lower"
    return fill_mode_str == "upper"


def _tile_cholesky_extract_zero_opposite(arg_values):
    """Extract zero_opposite from arg_values (``tile_cholesky_inplace`` only)."""
    var = arg_values.get("zero_opposite")
    if var is None:
        return True
    if not hasattr(var, "constant") or var.constant is None:
        raise ValueError("tile_cholesky_inplace() zero_opposite must be a compile-time constant")
    return builtins.bool(var.constant)


def _tile_cholesky_generic_lto_dispatch_func(
    inplace: bool,
    arg_types: Mapping[str, type],
    return_type: Any,
    return_values: List[Var],
    arg_values: Mapping[str, Var],
    options: Mapping[str, Any],
    builder: warp._src.context.ModuleBuilder,
):
    upper = _tile_cholesky_extract_fill_mode(arg_values)
    if inplace:
        template_args = [upper, _tile_cholesky_extract_zero_opposite(arg_values)]
    else:
        template_args = [upper]
    a = arg_values["A"]
    # force source tile to shared memory
    a.type.storage = "shared"

    if a.type.dtype not in cusolver_type_map.keys():
        raise TypeError("tile_cholesky() argument must be a tile of float32 or float64 entries")

    M, N = a.type.shape

    if not inplace:
        if len(return_values) != 1:
            raise TypeError("tile_cholesky() returns one output")
        out = return_values[0]

        # We already ensured a is square in tile_cholesky_generic_value_func()
        if out.type.shape[0] != M or out.type.shape[1] != M:
            raise ValueError("tile_cholesky() output tile must be square")

    arch = options["output_arch"]

    if (
        arch is None
        or not warp._src.context.runtime.core.wp_is_mathdx_enabled()
        or not options.get("enable_mathdx_solver", True)
    ):
        # CPU/no-MathDx/disabled dispatch -- falls into the cooperative scalar
        # branch via wp_is_null_func<Fwd>.
        if inplace:
            return ((0, a), template_args, [], 0)
        return ((0, 0, 0, a, out), template_args, [], 0)
    else:
        solver = "potrf"
        solver_enum = cusolver_function_map[solver]
        side_enum = cusolver_side_map["-"]
        diag_enum = cusolver_diag_map["-"]
        fill_mode = cusolver_fill_mode_map["upper" if upper else "lower"]
        dtype, precision_enum = cusolver_type_map[a.type.dtype]
        num_threads = options["block_dim"]
        parameter_list = f"({dtype}*, int*)"
        req_smem_bytes = a.type.size * type_size_in_bytes(a.type.dtype)
        if not inplace:
            req_smem_bytes *= 2
            if options["enable_backward"]:
                req_smem_bytes += 2 * M * M * type_size_in_bytes(a.type.dtype)

        # generate the forward LTO
        if M != N:
            raise RuntimeError(f"tile_cholesky() input must be square after validation, got shape ({M}, {N})")
        lto_symbol, lto_code_data = warp._src.build.build_lto_solver(
            M,
            N,
            1,
            solver,
            solver_enum,
            side_enum,
            diag_enum,
            a.type.layout,
            a.type.layout if inplace else out.type.layout,
            fill_mode,
            arch,
            precision_enum,
            num_threads,
            parameter_list,
            builder,
            smem_estimate_bytes=req_smem_bytes,
        )

        if inplace:
            var = Var(lto_symbol, str, False, True, False)
            return ((var, a), template_args, [lto_code_data], 0)

        # for out-of-place Cholesky, build backward LTOs for adjoint
        # we need a GEMM and two trsm solves for the adjoint
        lto_list = [lto_code_data]
        if options["enable_backward"]:

            def tile_flip_layout(layout):
                if layout == "rowmajor":
                    return "colmajor"
                elif layout == "colmajor":
                    return "rowmajor"
                else:
                    raise ValueError(f"unexpected layout {layout!r}")

            # LTO to calculate transpose(L).adj_L or adj_U.transpose(U)
            # Lower: first operand (L) flipped -> L^T; Upper: second operand (U) flipped -> U^T
            gemm_layout_a = out.type.layout if upper else tile_flip_layout(out.type.layout)
            gemm_layout_b = tile_flip_layout(out.type.layout) if upper else out.type.layout
            fun_bkwd_gemm, lto_bkwd_gemm = warp._src.build.build_lto_dot(
                M,
                M,
                M,
                a.type.dtype,
                a.type.dtype,
                a.type.dtype,
                gemm_layout_a,
                gemm_layout_b,
                out.type.layout,
                arch,
                num_threads,
                builder,
            )
            # LTO to solve L^T @ X = Y (lower) or U @ X = Y (upper)
            fun_bkwd_trsm, lto_bkwd_trsm = warp._src.build.build_lto_solver(
                M,
                M,
                1,
                "trsm",
                cusolver_function_map["trsm"],
                cusolver_side_map["left"],
                cusolver_diag_map["nounit"],
                tile_flip_layout(out.type.layout) if not upper else out.type.layout,
                out.type.layout,
                cusolver_fill_mode_map["upper"],
                arch,
                precision_enum,
                num_threads,
                f"({dtype}*, {dtype}*)",
                builder,
                smem_estimate_bytes=req_smem_bytes,
            )
            lto_list.extend([lto_bkwd_gemm, lto_bkwd_trsm])
        else:
            fun_bkwd_gemm = 0
            fun_bkwd_trsm = 0

        var_fwd = Var(lto_symbol, str, False, True, False)
        if options["enable_backward"]:
            var_gemm = Var(fun_bkwd_gemm, str, False, True, False)
            var_trsm = Var(fun_bkwd_trsm, str, False, True, False)
        else:
            var_gemm = 0
            var_trsm = 0
        result = ((var_fwd, var_gemm, var_trsm, a, out), template_args, lto_list, 0)
        return result


def tile_cholesky_generic_lto_dispatch_func(*args, **kwargs):
    return _tile_cholesky_generic_lto_dispatch_func(False, *args, **kwargs)


def tile_cholesky_inplace_generic_lto_dispatch_func(*args, **kwargs):
    return _tile_cholesky_generic_lto_dispatch_func(True, *args, **kwargs)


add_builtin(
    "tile_cholesky",
    input_types={"A": tile(dtype=Float, shape=tuple[int, int]), "fill_mode": str},
    defaults={"fill_mode": "lower"},
    value_func=tile_cholesky_generic_value_func,
    lto_dispatch_func=tile_cholesky_generic_lto_dispatch_func,
    variadic=True,
    doc="""Compute the Cholesky factor of a symmetric positive-definite matrix ``A`` and return it in a new tile.

    With ``fill_mode="lower"``, returns the lower-triangular ``L`` such that
    ``L @ L^T = A``; with ``fill_mode="upper"``, returns the upper-triangular ``U`` such
    that ``U^T @ U = A``. ``fill_mode`` must be a compile-time constant.

    Only the triangle of ``A`` selected by ``fill_mode`` is read, so the opposite triangle
    may hold anything. ``A`` itself is not modified; use
    :func:`~warp.tile_cholesky_inplace` to factor ``A`` in place instead.

    ``A`` must be symmetric positive definite.

    This is a cooperative operation, so every thread in the block must call it.

    Supported dtypes are ``float32`` and ``float64``.

    On CUDA devices, Warp uses cuSolverDx when it is built with libmathdx and
    :attr:`warp.config.enable_mathdx_solver` (or the ``enable_mathdx_solver`` module
    option) is ``True``. Otherwise, and on the CPU, it uses a cooperative fallback
    implementation, which is slower than cuSolverDx on CUDA devices.

    Backward propagation computes gradients with respect to the corresponding triangular
    parameterization of ``A`` (lower triangle when ``fill_mode="lower"``, upper triangle
    when ``fill_mode="upper"``).

    Args:
        A: A square, symmetric positive-definite tile with ``shape=(N, N)``.
        fill_mode: ``"lower"`` or ``"upper"``. Must be a compile-time constant.

    Returns:
        A new tile in shared memory with the same shape and dtype as ``A``, holding the
        factor ``L`` or ``U``. The opposite triangle is zero, so the tile can be used
        directly in a matrix product.

    Example:

        .. testsetup::

            __name__ = "warp_docs_tile_cholesky"

        .. testcode::

            @wp.kernel
            def solve_spd(a: wp.array2d[float], b: wp.array[float], ell: wp.array2d[float], x: wp.array[float]):
                a_tile = wp.tile_load(a, shape=(3, 3))
                b_tile = wp.tile_load(b, shape=3)
                l_tile = wp.tile_cholesky(a_tile)
                x_tile = wp.tile_cholesky_solve(l_tile, b_tile)
                wp.tile_store(ell, l_tile)
                wp.tile_store(x, x_tile)

            a = wp.array(np.array([[4.0, 2.0, 0.0], [2.0, 5.0, 1.0], [0.0, 1.0, 3.0]], dtype=np.float32))
            b = wp.array(np.array([8.0, 15.0, 11.0], dtype=np.float32))
            ell = wp.zeros((3, 3), dtype=float)
            x = wp.zeros(3, dtype=float)

            # one full warp cooperates on the factorization and solve
            wp.launch_tiled(solve_spd, dim=1, inputs=[a, b], outputs=[ell, x], block_dim=32)

            print(np.round(ell.numpy(), 3))
            print(np.round(x.numpy(), 3))

        .. testoutput::

            [[2.    0.    0.   ]
             [1.    2.    0.   ]
             [0.    0.5   1.658]]
            [1. 2. 3.]""",
    group="Tile Primitives",
    export=False,
    is_differentiable=True,
)


add_builtin(
    "tile_cholesky_inplace",
    input_types={"A": tile(dtype=Float, shape=tuple[int, int]), "fill_mode": str, "zero_opposite": builtins.bool},
    defaults={"fill_mode": "lower", "zero_opposite": True},
    value_func=tile_cholesky_inplace_generic_value_func,
    lto_dispatch_func=tile_cholesky_inplace_generic_lto_dispatch_func,
    variadic=True,
    doc="""Compute the Cholesky factorization of a symmetric positive-definite matrix ``A`` in place.

    With ``fill_mode="lower"`` the lower triangle of ``A`` is replaced by
    the factor ``L`` such that ``L @ L^T = A`` and the upper triangle is set to zero;
    with ``fill_mode="upper"`` the upper triangle is replaced by ``U`` such that
    ``U^T @ U = A`` and the lower triangle is set to zero. With ``zero_opposite=False``
    the opposite triangle is left unchanged instead. Only the triangle selected by
    ``fill_mode`` is read. ``fill_mode`` must be a compile-time constant.

    Supported dtypes, the positive-definiteness requirement, and backend selection match
    :func:`~warp.tile_cholesky`; see it for details and a usage example.

    This is a cooperative operation, so every thread in the block must call it.

    This in-place variant avoids the input copy and uses half the shared memory of
    :func:`~warp.tile_cholesky`, but is not differentiable.

    Args:
        A: A square, symmetric positive-definite tile with ``shape=(N, N)``, overwritten
            by the factor.
        fill_mode: ``"lower"`` or ``"upper"``. Must be a compile-time constant.
        zero_opposite: Whether to zero the triangle opposite ``fill_mode``. If ``False``,
            that triangle keeps its input values, which saves a pass over the tile. Use
            this only when the factor is passed to solves with the same ``fill_mode``,
            such as :func:`~warp.tile_cholesky_solve`, which read only that triangle, and
            not to operations that read the whole tile, such as :func:`~warp.tile_matmul`.
            Must be a compile-time constant.""",
    group="Tile Primitives",
    export=False,
    is_differentiable=False,
)


def _tile_cholesky_solve_generic_value_func(inplace: bool, arg_types, arg_values):
    if arg_types is None:
        if inplace:
            return None
        return tile(dtype=Float, shape=tuple[int, ...])

    if len(arg_types) > 3:
        raise TypeError(
            f"tile_cholesky_solve() takes 2 positional arguments and 1 optional argument but {len(arg_types)} were given"
        )

    l = arg_types["L"]
    y = arg_types["y"]

    if not is_tile(l):
        raise TypeError(f"tile_cholesky_solve() 'L' argument must be a tile, got {l!r}")

    if not is_tile(y):
        raise TypeError(f"tile_cholesky_solve() 'y' argument must be a tile, got {y!r}")

    if not types_equal(l.dtype, y.dtype):
        raise TypeError(f"tile_cholesky_solve() arguments must have the same dtype, got {l.dtype} and {y.dtype}")

    if l.shape[0] != l.shape[1]:
        raise ValueError("tile_cholesky_solve() 'L' argument must be square")

    if len(y.shape) > 2 or len(y.shape) < 1:
        raise TypeError("tile_cholesky_solve() 'y' argument must be a 1D or 2D tile")

    if y.shape[0] != l.shape[0]:
        raise ValueError(
            f"tile_cholesky_solve() 'y' argument must have the same number of elements as the number of rows in 'L', "
            f"got {y.shape[0]} elements in 'y' and {l.shape[0]} rows in 'L'"
        )

    if inplace:
        return None
    return tile(dtype=l.dtype, shape=y.shape, layout=y.layout, strides=y.strides, storage="shared")


def tile_cholesky_solve_generic_value_func(arg_types, arg_values):
    return _tile_cholesky_solve_generic_value_func(False, arg_types, arg_values)


def tile_cholesky_solve_inplace_generic_value_func(arg_types, arg_values):
    return _tile_cholesky_solve_generic_value_func(True, arg_types, arg_values)


def _tile_cholesky_solve_generic_lto_dispatch_func(
    inplace: bool,
    arg_types: Mapping[str, type],
    return_type: Any,
    return_values: List[Var],
    arg_values: Mapping[str, Var],
    options: Mapping[str, Any],
    builder: warp._src.context.ModuleBuilder,
):
    upper = _tile_cholesky_extract_fill_mode(arg_values, func_name="tile_cholesky_solve")
    L = arg_values["L"]
    y = arg_values["y"]
    # force the storage type of the input variables to shared memory
    L.type.storage = "shared"
    y.type.storage = "shared"

    M, N = L.type.shape

    if not inplace:
        if len(return_values) != 1:
            raise TypeError(f"tile_cholesky_solve() must return exactly one value, got {len(return_values)}")

        x = return_values[0]

        if len(x.type.shape) > 2 or len(x.type.shape) < 1:
            raise TypeError(f"tile_cholesky_solve() output vector must be 1D or 2D, got {len(x.type.shape)}-D")

        if x.type.shape[0] != M:
            raise ValueError(
                "tile_cholesky_solve() output vector must have same number of elements as the number of rows in 'L' "
                f"got {x.type.shape[0]} elements in output and {M} rows in 'L'"
            )

        if len(x.type.shape) > 1 and y.type.shape[1] != x.type.shape[1]:
            raise ValueError(
                "tile_cholesky_solve() output vector must have the same number of columns as 'y' "
                f"got {x.type.shape[1]} columns in output and {y.type.shape[1]} columns in 'y'"
            )

    if any(T not in cusolver_type_map.keys() for T in [y.type.dtype, L.type.dtype]):
        raise TypeError("tile_cholesky_solve() arguments must be tiles of float64 or float32")

    arch = options["output_arch"]

    if (
        arch is None
        or not warp._src.context.runtime.core.wp_is_mathdx_enabled()
        or not options.get("enable_mathdx_solver", True)
    ):
        # CPU/no-MathDx/disabled dispatch -- falls into the cooperative scalar
        # branch via wp_is_null_func<Fwd>.
        return ((0, L, y) if inplace else (0, L, y, x), [upper], [], 0)
    else:
        NRHS = y.type.shape[1] if len(y.type.shape) > 1 else 1
        solver = "potrs"
        solver_enum = cusolver_function_map[solver]
        side_enum = cusolver_side_map["-"]
        diag_enum = cusolver_diag_map["-"]
        fill_mode = cusolver_fill_mode_map["upper" if upper else "lower"]
        dtype, precision_enum = cusolver_type_map[L.type.dtype]
        num_threads = options["block_dim"]
        parameter_list = f"({dtype}*, {dtype}*)"
        req_smem_bytes = (y.type.size + L.type.size) * type_size_in_bytes(L.type.dtype)
        if not inplace:
            req_smem_bytes += x.type.size * type_size_in_bytes(L.type.dtype)

        # generate the LTO
        lto_symbol, lto_code_data = warp._src.build.build_lto_solver(
            M,
            N,
            NRHS,
            solver,
            solver_enum,
            side_enum,
            diag_enum,
            L.type.layout,
            y.type.layout,
            fill_mode,
            arch,
            precision_enum,
            num_threads,
            parameter_list,
            builder,
            smem_estimate_bytes=req_smem_bytes,
        )

        var = Var(lto_symbol, str, False, True, False)
        return ((var, L, y) if inplace else (var, L, y, x), [upper], [lto_code_data], 0)


def tile_cholesky_solve_generic_lto_dispatch_func(*args, **kwargs):
    return _tile_cholesky_solve_generic_lto_dispatch_func(False, *args, **kwargs)


def tile_cholesky_solve_inplace_generic_lto_dispatch_func(*args, **kwargs):
    return _tile_cholesky_solve_generic_lto_dispatch_func(True, *args, **kwargs)


add_builtin(
    "tile_cholesky_solve",
    input_types={
        "L": tile(dtype=Float, shape=tuple[int, int]),
        "y": tile(dtype=Float, shape=tuple[int, ...]),
        "fill_mode": str,
    },
    defaults={"fill_mode": "lower"},
    value_func=tile_cholesky_solve_generic_value_func,
    lto_dispatch_func=tile_cholesky_solve_generic_lto_dispatch_func,
    variadic=True,
    doc="""Solve ``A x = y`` given the Cholesky factor of ``A`` and return ``x`` in a new tile.

    With ``fill_mode="lower"`` ``L`` is the lower-triangular factor such
    that ``L @ L^T = A``; with ``fill_mode="upper"`` ``L`` instead holds the
    upper-triangular factor ``U`` such that ``U^T @ U = A``, despite the parameter name.
    Only the triangle selected by ``fill_mode`` is read; the opposite triangle is
    ignored. ``fill_mode`` must be a compile-time constant.

    This is a cooperative operation, so every thread in the block must call it.

    The right-hand side may be a 1D tile with ``shape=(M,)`` or a 2D tile with
    ``shape=(M, NRHS)``, which solves for all ``NRHS`` columns at once. ``L`` and ``y``
    must have the same dtype, either ``float32`` or ``float64``.

    On CUDA devices, Warp uses cuSolverDx when it is built with libmathdx and
    :attr:`warp.config.enable_mathdx_solver` (or the ``enable_mathdx_solver`` module
    option) is ``True``. Otherwise, and on the CPU, it uses a cooperative fallback
    implementation, which is slower than cuSolverDx on CUDA devices.

    Args:
        L: A square triangular Cholesky factor of ``A``, with ``shape=(M, M)``.
        y: The right-hand side, a tile with ``shape=(M,)`` or ``shape=(M, NRHS)``.
        fill_mode: ``"lower"`` or ``"upper"``. Must be a compile-time constant.

    Returns:
        A new tile in shared memory with the same shape and dtype as ``y``, holding the
        solution ``x`` of ``A x = y``.

    See :func:`~warp.tile_cholesky` for a usage example.""",
    group="Tile Primitives",
    export=False,
    is_differentiable=False,
)


add_builtin(
    "tile_cholesky_solve_inplace",
    input_types={
        "L": tile(dtype=Float, shape=tuple[int, int]),
        "y": tile(dtype=Float, shape=tuple[int, ...]),
        "fill_mode": str,
    },
    defaults={"fill_mode": "lower"},
    value_func=tile_cholesky_solve_inplace_generic_value_func,
    lto_dispatch_func=tile_cholesky_solve_inplace_generic_lto_dispatch_func,
    variadic=True,
    doc="""Solve ``A x = y`` in place, overwriting ``y`` with ``x``.

    Behaves like :func:`~warp.tile_cholesky_solve`, including the meaning of ``L`` under
    each ``fill_mode``, the dtype rules, the support for a 1D or 2D right-hand side, and
    the backend selection, except that the solution overwrites ``y`` instead of being
    returned.

    This is a cooperative operation, so every thread in the block must call it.

    This in-place variant avoids allocating shared memory for a separate output.

    Args:
        L: A square triangular Cholesky factor of ``A``, with ``shape=(M, M)``.
        y: The right-hand side, a tile with ``shape=(M,)`` or ``shape=(M, NRHS)``,
            overwritten by the solution ``x``.
        fill_mode: ``"lower"`` or ``"upper"``. Must be a compile-time constant.

    See :func:`~warp.tile_cholesky` for a usage example.""",
    group="Tile Primitives",
    export=False,
    is_differentiable=False,
)


def _tile_lower_solve_generic_value_func(inplace: bool, arg_types, arg_values):
    if arg_types is None:
        if inplace:
            return None
        return tile(dtype=Float, shape=tuple[int, ...])

    if len(arg_types) != 2:
        raise TypeError("tile_lower_solve() requires exactly 2 positional args")

    l = arg_types["L"]
    y = arg_types["y"]

    if not is_tile(l):
        raise TypeError(f"tile_lower_solve() 'L' argument must be a tile, got {l!r}")

    if not is_tile(y):
        raise TypeError(f"tile_lower_solve() 'y' argument must be a tile, got {y!r}")

    if not types_equal(l.dtype, y.dtype):
        raise TypeError(f"tile_lower_solve() arguments must have the same dtype, got {l.dtype} and {y.dtype}")

    if l.shape[0] != l.shape[1]:
        raise ValueError("tile_lower_solve() 'L' argument must be square")

    if len(y.shape) > 2 or len(y.shape) < 1:
        raise TypeError("tile_lower_solve() 'y' argument must be a 1D or 2D tile")

    if y.shape[0] != l.shape[0]:
        raise ValueError(
            f"tile_lower_solve() 'y' argument must have the same number of elements as the number of rows in 'L', "
            f"got {y.shape[0]} elements in 'y' and {l.shape[0]} rows in 'L'"
        )

    if inplace:
        return None
    return tile(dtype=l.dtype, shape=y.shape, layout=y.layout, strides=y.strides, storage="shared")


def tile_lower_solve_generic_value_func(arg_types, arg_values):
    return _tile_lower_solve_generic_value_func(False, arg_types, arg_values)


def tile_lower_solve_inplace_generic_value_func(arg_types, arg_values):
    return _tile_lower_solve_generic_value_func(True, arg_types, arg_values)


def _tile_lower_solve_generic_lto_dispatch_func(
    inplace: bool,
    arg_types: Mapping[str, type],
    return_type: Any,
    return_values: List[Var],
    arg_values: Mapping[str, Var],
    options: Mapping[str, Any],
    builder: warp._src.context.ModuleBuilder,
):
    L = arg_values["L"]
    y = arg_values["y"]
    # force the storage type of the input variables to shared memory
    L.type.storage = "shared"
    y.type.storage = "shared"

    if any(T not in cusolver_type_map.keys() for T in [y.type.dtype, L.type.dtype]):
        raise TypeError("tile_lower_solve() arguments must be tiles of float64 or float32")

    M, N = L.type.shape

    if not inplace:
        if len(return_values) != 1:
            raise TypeError(f"tile_lower_solve() must return exactly one value, got {len(return_values)}")

        z = return_values[0]

        if len(z.type.shape) > 2 or len(z.type.shape) < 1:
            raise TypeError(f"tile_lower_solve() output vector must be 1D or 2D, got {len(z.type.shape)}-D")

        if z.type.shape[0] != M:
            raise ValueError(
                "tile_lower_solve() output vector must have same number of elements as the number of rows in 'L' "
                f"got {z.type.shape[0]} elements in output and {M} rows in 'L'"
            )

        if len(z.type.shape) > 1 and y.type.shape[1] != z.type.shape[1]:
            raise ValueError(
                "tile_lower_solve() output vector must have the same number of columns as 'y' "
                f"got {z.type.shape[1]} columns in output and {y.type.shape[1]} columns in 'y'"
            )

    arch = options["output_arch"]

    if (
        arch is None
        or not warp._src.context.runtime.core.wp_is_mathdx_enabled()
        or not options.get("enable_mathdx_solver", True)
    ):
        return ((0, L, y) if inplace else (0, 0, L, y, z), [], [], 0)
    else:
        NRHS = y.type.shape[1] if len(y.type.shape) > 1 else 1
        solver = "trsm"
        solver_enum = cusolver_function_map[solver]
        side_enum = cusolver_side_map["left"]
        diag_enum = cusolver_diag_map["nounit"]
        fill_mode = cusolver_fill_mode_map["lower"]
        dtype, precision_enum = cusolver_type_map[L.type.dtype]
        num_threads = options["block_dim"]
        parameter_list = f"({dtype}*, {dtype}*)"
        req_smem_bytes = (y.type.size + L.type.size) * type_size_in_bytes(L.type.dtype)
        if not inplace:
            req_smem_bytes += z.type.size * type_size_in_bytes(L.type.dtype)
            if options["enable_backward"]:
                # backward buffer: one row-major M x NRHS raw buffer,
                # preloaded with adj_ret and overwritten by the transposed solve
                # to hold w in L^T w = adj_ret
                req_smem_bytes += M * NRHS * type_size_in_bytes(L.type.dtype)

        # generate the forward LTO
        if M != N:
            raise RuntimeError(f"tile_lower_solve() input must be square after validation, got shape ({M}, {N})")
        lto_symbol, lto_code_data = warp._src.build.build_lto_solver(
            M,
            NRHS,
            1,
            solver,
            solver_enum,
            side_enum,
            diag_enum,
            L.type.layout,
            y.type.layout,
            fill_mode,
            arch,
            precision_enum,
            num_threads,
            parameter_list,
            builder,
            smem_estimate_bytes=req_smem_bytes,
        )

        if inplace:
            var = Var(lto_symbol, str, False, True, False)
            return ((var, L, y), [], [lto_code_data], 0)

        # for out-of-place solves, build the backward TRSM for the adjoint.
        # The adjoint of L Z = Y is the transposed solve L^T W = adj_ret, followed
        # by adj_Y += W and adj_L -= tril(W @ Z^T). For a vector right-hand side,
        # W @ Z^T reduces to outer(w, z).
        lto_list = [lto_code_data]
        if options["enable_backward"]:

            def tile_flip_layout(layout):
                if layout == "rowmajor":
                    return "colmajor"
                elif layout == "colmajor":
                    return "rowmajor"
                else:
                    raise ValueError(f"unexpected layout {layout!r}")

            fun_bkwd_trsm, lto_bkwd_trsm = warp._src.build.build_lto_solver(
                M,
                NRHS,
                1,
                solver,
                solver_enum,
                side_enum,
                diag_enum,
                tile_flip_layout(L.type.layout),
                "rowmajor",
                cusolver_fill_mode_map["upper"],
                arch,
                precision_enum,
                num_threads,
                parameter_list,
                builder,
                smem_estimate_bytes=req_smem_bytes,
            )
            lto_list.append(lto_bkwd_trsm)
        else:
            fun_bkwd_trsm = 0

        var_fwd = Var(lto_symbol, str, False, True, False)
        var_bkwd = Var(fun_bkwd_trsm, str, False, True, False) if options["enable_backward"] else 0
        return ((var_fwd, var_bkwd, L, y, z), [], lto_list, 0)


def tile_lower_solve_generic_lto_dispatch_func(*args, **kwargs):
    return _tile_lower_solve_generic_lto_dispatch_func(False, *args, **kwargs)


def tile_lower_solve_inplace_generic_lto_dispatch_func(*args, **kwargs):
    return _tile_lower_solve_generic_lto_dispatch_func(True, *args, **kwargs)


add_builtin(
    "tile_lower_solve",
    input_types={"L": tile(dtype=Float, shape=tuple[int, int]), "y": tile(dtype=Float, shape=tuple[int, ...])},
    value_func=tile_lower_solve_generic_value_func,
    lto_dispatch_func=tile_lower_solve_generic_lto_dispatch_func,
    variadic=True,
    doc="""Solve ``L z = y`` for a lower-triangular ``L`` and return ``z`` in a new tile.

    Only the lower triangle of ``L``, including its diagonal, is read; the strictly upper
    triangle is ignored. ``L`` must be non-singular with nonzero diagonal entries.

    This is a cooperative operation, so every thread in the block must call it.

    The right-hand side may be a 1D tile with ``shape=(M,)`` or a 2D tile with
    ``shape=(M, NRHS)``, which solves for all ``NRHS`` columns at once. ``L`` and ``y``
    must have the same dtype, either ``float32`` or ``float64``.

    On CUDA devices, Warp uses cuSolverDx when it is built with libmathdx and
    :attr:`warp.config.enable_mathdx_solver` (or the ``enable_mathdx_solver`` module
    option) is ``True``. Otherwise, and on the CPU, it uses a cooperative fallback
    implementation, which is slower than cuSolverDx on CUDA devices.

    Backward propagation computes gradients with respect to ``y`` and the
    lower-triangular parameterization of ``L``; the strictly upper triangle of ``L``
    receives zero gradient.

    Args:
        L: A square, non-singular, lower-triangular tile with ``shape=(M, M)``.
        y: The right-hand side, a tile with ``shape=(M,)`` or ``shape=(M, NRHS)``.

    Returns:
        A new tile in shared memory with the same shape and dtype as ``y``, holding the
        solution ``z`` of ``L z = y``.

    Example:

        .. testsetup::

            __name__ = "warp_docs_tile_lower_solve"

        .. testcode::

            @wp.kernel
            def forward_substitution(ell: wp.array2d[float], y: wp.array[float], z: wp.array[float]):
                l_tile = wp.tile_load(ell, shape=(3, 3))
                y_tile = wp.tile_load(y, shape=3)
                wp.tile_store(z, wp.tile_lower_solve(l_tile, y_tile))

            ell = wp.array(np.array([[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [4.0, 5.0, 6.0]], dtype=np.float32))
            y = wp.array(np.array([2.0, 7.0, 32.0], dtype=np.float32))
            z = wp.zeros(3, dtype=float)

            # one full warp cooperates on the triangular solve
            wp.launch_tiled(forward_substitution, dim=1, inputs=[ell, y], outputs=[z], block_dim=32)

            print(z.numpy())

        .. testoutput::

            [1. 2. 3.]""",
    group="Tile Primitives",
    export=False,
    namespace="",
    is_differentiable=True,
)


add_builtin(
    "tile_lower_solve_inplace",
    input_types={"L": tile(dtype=Float, shape=tuple[int, int]), "y": tile(dtype=Float, shape=tuple[int, ...])},
    value_func=tile_lower_solve_inplace_generic_value_func,
    lto_dispatch_func=tile_lower_solve_inplace_generic_lto_dispatch_func,
    variadic=True,
    doc="""Solve ``L z = y`` in place for a lower-triangular ``L``, overwriting ``y`` with ``z``.

    Behaves like :func:`~warp.tile_lower_solve` -- only the lower triangle of ``L`` is
    read, the right-hand side may be 1D or 2D, and the same dtype and backend rules
    apply -- except that the solution overwrites ``y`` instead of being returned.

    This is a cooperative operation, so every thread in the block must call it.

    This in-place variant avoids allocating shared memory for a separate output, but is
    not differentiable.

    Args:
        L: A square, non-singular, lower-triangular tile with ``shape=(M, M)``.
        y: The right-hand side, a tile with ``shape=(M,)`` or ``shape=(M, NRHS)``,
            overwritten by the solution ``z``.

    See :func:`~warp.tile_lower_solve` for a usage example.""",
    group="Tile Primitives",
    export=False,
    namespace="",
    is_differentiable=False,
)


def _tile_upper_solve_generic_value_func(inplace: bool, arg_types, arg_values):
    if arg_types is None:
        if inplace:
            return None
        return tile(dtype=Float, shape=tuple[int, ...])

    if len(arg_types) != 2:
        raise TypeError("tile_upper_solve() requires exactly 2 positional args")

    u = arg_types["U"]
    z = arg_types["z"]

    if not is_tile(u):
        raise TypeError(f"tile_upper_solve() 'U' argument must be a tile, got {u!r}")

    if not is_tile(z):
        raise TypeError(f"tile_upper_solve() 'z' argument must be a tile, got {z!r}")

    if not types_equal(u.dtype, z.dtype):
        raise TypeError(f"tile_upper_solve() arguments must have the same dtype, got {u.dtype} and {z.dtype}")

    if u.shape[0] != u.shape[1]:
        raise ValueError("tile_upper_solve() 'U' argument must be square")

    if len(z.shape) > 2 or len(z.shape) < 1:
        raise TypeError("tile_upper_solve() 'z' argument must be a 1D or 2D tile")

    if z.shape[0] != u.shape[0]:
        raise ValueError(
            f"tile_upper_solve() 'z' argument must have the same number of elements as the number of rows in 'U', "
            f"got {z.shape[0]} elements in 'z' and {u.shape[0]} rows in 'U'"
        )

    if inplace:
        return None
    return tile(dtype=u.dtype, shape=z.shape, layout=z.layout, strides=z.strides, storage="shared")


def tile_upper_solve_generic_value_func(arg_types, arg_values):
    return _tile_upper_solve_generic_value_func(False, arg_types, arg_values)


def tile_upper_solve_inplace_generic_value_func(arg_types, arg_values):
    return _tile_upper_solve_generic_value_func(True, arg_types, arg_values)


def _tile_upper_solve_generic_lto_dispatch_func(
    inplace: bool,
    arg_types: Mapping[str, type],
    return_type: Any,
    return_values: List[Var],
    arg_values: Mapping[str, Var],
    options: Mapping[str, Any],
    builder: warp._src.context.ModuleBuilder,
):
    U = arg_values["U"]
    z = arg_values["z"]
    # force the storage type of the input variables to shared memory
    U.type.storage = "shared"
    z.type.storage = "shared"

    if any(T not in cusolver_type_map.keys() for T in [z.type.dtype, U.type.dtype]):
        raise TypeError("tile_upper_solve() arguments must be tiles of float64 or float32")

    M, N = U.type.shape

    if not inplace:
        if len(return_values) != 1:
            raise TypeError(f"tile_upper_solve() must return exactly one value, got {len(return_values)}")

        x = return_values[0]

        if len(x.type.shape) > 2 or len(x.type.shape) < 1:
            raise TypeError(f"tile_upper_solve() output tile must be 1D or 2D, got {len(x.type.shape)}-D")

        if x.type.shape[0] != M:
            raise ValueError(
                "tile_upper_solve() output tile must have same number of elements as the number of rows in 'U' "
                f"got {x.type.shape[0]} elements in output and {M} rows in 'U'"
            )

        if len(x.type.shape) > 1 and z.type.shape[1] != x.type.shape[1]:
            raise ValueError(
                "tile_upper_solve() output vector must have the same number of columns as 'z' "
                f"got {x.type.shape[1]} columns in output and {z.type.shape[1]} columns in 'z'"
            )

    arch = options["output_arch"]

    if (
        arch is None
        or not warp._src.context.runtime.core.wp_is_mathdx_enabled()
        or not options.get("enable_mathdx_solver", True)
    ):
        # CPU/no-MathDx/disabled dispatch -- falls into the cooperative scalar
        # branch via wp_is_null_func<Fwd>.
        return ((0, U, z) if inplace else (0, U, z, x), [], [], 0)
    else:
        NRHS = z.type.shape[1] if len(z.type.shape) > 1 else 1
        solver = "trsm"
        solver_enum = cusolver_function_map[solver]
        side_enum = cusolver_side_map["left"]
        diag_enum = cusolver_diag_map["nounit"]
        fill_mode = cusolver_fill_mode_map["upper"]
        dtype, precision_enum = cusolver_type_map[U.type.dtype]
        num_threads = options["block_dim"]
        parameter_list = f"({dtype}*, {dtype}*)"
        req_smem_bytes = (z.type.size + U.type.size) * type_size_in_bytes(U.type.dtype)
        if not inplace:
            req_smem_bytes += x.type.size * type_size_in_bytes(U.type.dtype)

        # generate the LTO
        if M != N:
            raise RuntimeError(f"tile_upper_solve() input must be square after validation, got shape ({M}, {N})")
        lto_symbol, lto_code_data = warp._src.build.build_lto_solver(
            M,
            NRHS,
            1,
            solver,
            solver_enum,
            side_enum,
            diag_enum,
            U.type.layout,
            z.type.layout,
            fill_mode,
            arch,
            precision_enum,
            num_threads,
            parameter_list,
            builder,
            smem_estimate_bytes=req_smem_bytes,
        )

        var = Var(lto_symbol, str, False, True, False)
        return ((var, U, z) if inplace else (var, U, z, x), [], [lto_code_data], 0)


def tile_upper_solve_generic_lto_dispatch_func(*args, **kwargs):
    return _tile_upper_solve_generic_lto_dispatch_func(False, *args, **kwargs)


def tile_upper_solve_inplace_generic_lto_dispatch_func(*args, **kwargs):
    return _tile_upper_solve_generic_lto_dispatch_func(True, *args, **kwargs)


add_builtin(
    "tile_upper_solve",
    input_types={"U": tile(dtype=Float, shape=tuple[int, int]), "z": tile(dtype=Float, shape=tuple[int, ...])},
    value_func=tile_upper_solve_generic_value_func,
    lto_dispatch_func=tile_upper_solve_generic_lto_dispatch_func,
    variadic=True,
    doc="""Solve ``U x = z`` for an upper-triangular ``U`` and return ``x`` in a new tile.

    Only the upper triangle of ``U``, including its diagonal, is read; the strictly lower
    triangle is ignored. ``U`` must be non-singular with nonzero diagonal entries.

    This is a cooperative operation, so every thread in the block must call it.

    The right-hand side may be a 1D tile with ``shape=(M,)`` or a 2D tile with
    ``shape=(M, NRHS)``, which solves for all ``NRHS`` columns at once. ``U`` and ``z``
    must have the same dtype, either ``float32`` or ``float64``.

    On CUDA devices, Warp uses cuSolverDx when it is built with libmathdx and
    :attr:`warp.config.enable_mathdx_solver` (or the ``enable_mathdx_solver`` module
    option) is ``True``. Otherwise, and on the CPU, it uses a cooperative fallback
    implementation, which is slower than cuSolverDx on CUDA devices.

    Args:
        U: A square, non-singular, upper-triangular tile with ``shape=(M, M)``.
        z: The right-hand side, a tile with ``shape=(M,)`` or ``shape=(M, NRHS)``.

    Returns:
        A new tile in shared memory with the same shape and dtype as ``z``, holding the
        solution ``x`` of ``U x = z``.

    See :func:`~warp.tile_lower_solve` for a usage example.""",
    group="Tile Primitives",
    export=False,
    namespace="",
    is_differentiable=False,
)


add_builtin(
    "tile_upper_solve_inplace",
    input_types={"U": tile(dtype=Float, shape=tuple[int, int]), "z": tile(dtype=Float, shape=tuple[int, ...])},
    value_func=tile_upper_solve_inplace_generic_value_func,
    lto_dispatch_func=tile_upper_solve_inplace_generic_lto_dispatch_func,
    variadic=True,
    doc="""Solve ``U x = z`` in place for an upper-triangular ``U``, overwriting ``z`` with ``x``.

    Behaves like :func:`~warp.tile_upper_solve` -- only the upper triangle of ``U`` is
    read, the right-hand side may be 1D or 2D, and the same dtype and backend rules
    apply -- except that the solution overwrites ``z`` instead of being returned.

    This is a cooperative operation, so every thread in the block must call it.

    This in-place variant avoids allocating shared memory for a separate output.

    Args:
        U: A square, non-singular, upper-triangular tile with ``shape=(M, M)``.
        z: The right-hand side, a tile with ``shape=(M,)`` or ``shape=(M, NRHS)``,
            overwritten by the solution ``x``.

    See :func:`~warp.tile_upper_solve` for usage details, and
    :func:`~warp.tile_lower_solve` for an example.""",
    group="Tile Primitives",
    export=False,
    namespace="",
    is_differentiable=False,
)


# ---------------------------------
# Code Generation

add_builtin(
    "static",
    input_types={"expr": Any},
    value_type=Any,
    doc="""Evaluate a static Python expression and replaces it with its result.

    See the :ref:`code generation guide <static_expressions>` for more details.

    The inner expression must only reference variables that are available from the current scope where the Warp kernel or function containing the expression is defined,
    which includes constant variables and variables captured in the current closure in which the function or kernel is implemented.
    The return type of the expression must be either a Warp function, a string, or a type that is supported inside Warp kernels and functions
    (excluding Warp arrays since they cannot be created in a Warp kernel at the moment).""",
    group="Code Generation",
    is_differentiable=False,
)


def static(expr):
    """
    Evaluate a static expression and replace the expression with its result.

    Args:
        expr: A Python expression to evaluate. Must return a non-null value which must be either a Warp function, a string, or a type that is supported inside Warp kernels and functions (excluding Warp arrays since they cannot be created in a Warp kernel at the moment).

    Note:
        The inner expression must only reference variables that are available from the current scope where the Warp kernel or function containing the expression is defined,
        which includes constant variables and variables captured in the current closure in which the function or kernel is implemented.
    """
    return expr


add_builtin(
    "len",
    input_types={"a": vector(length=Any, dtype=Scalar)},
    value_func=static_len_value_func,
    doc="""Query the length of ``a``.

    Returns:
        The number of elements for vectors, quaternions, and transformations; the number
        of rows for matrices and tiles; or the size of the leading dimension for arrays.""",
    group="Utility",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "len",
    input_types={"a": quaternion(dtype=Float)},
    value_func=static_len_value_func,
    doc="""Query the length of ``a``.

    Returns:
        The number of elements for vectors, quaternions, and transformations; the number
        of rows for matrices and tiles; or the size of the leading dimension for arrays.""",
    group="Utility",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "len",
    input_types={"a": matrix(shape=(Any, Any), dtype=Scalar)},
    value_func=static_len_value_func,
    doc="""Query the length of ``a``.

    Returns:
        The number of elements for vectors, quaternions, and transformations; the number
        of rows for matrices and tiles; or the size of the leading dimension for arrays.""",
    group="Utility",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "len",
    input_types={"a": transformation(dtype=Float)},
    value_func=static_len_value_func,
    doc="""Query the length of ``a``.

    Returns:
        The number of elements for vectors, quaternions, and transformations; the number
        of rows for matrices and tiles; or the size of the leading dimension for arrays.""",
    group="Utility",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "len",
    input_types={"a": array(dtype=Any)},
    value_type=int,
    doc="""Query the length of ``a``.

    Returns:
        The number of elements for vectors, quaternions, and transformations; the number
        of rows for matrices and tiles; or the size of the leading dimension for arrays.""",
    group="Utility",
    export=False,
    is_differentiable=False,
)

add_builtin(
    "len",
    input_types={"a": tile(dtype=Any, shape=tuple[int, ...])},
    value_func=static_len_value_func,
    doc="""Query the length of ``a``.

    Returns:
        The number of elements for vectors, quaternions, and transformations; the number
        of rows for matrices and tiles; or the size of the leading dimension for arrays.""",
    group="Utility",
    export=False,
    is_differentiable=False,
)


def cast_value_func(arg_types, arg_values):
    # Return generic type for doc builds.
    if arg_types is None:
        return Any

    return arg_values["dtype"]


def cast_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    func_args = (args["a"],)
    template_args = (args["dtype"],)
    return (func_args, template_args)


add_builtin(
    "cast",
    input_types={"a": Any, "dtype": Any},
    value_func=cast_value_func,
    dispatch_func=cast_dispatch_func,
    group="Utility",
    export=False,
    is_differentiable=False,
    doc="""Reinterpret a value as a different type while preserving its bit pattern.

    Args:
        a: The value to cast
        dtype: The target type.

    Example:

        .. code-block:: python

            @wp.struct
            class MyStruct:
                f: wp.float16
                i: wp.int16


            @wp.kernel
            def compute():
                x = wp.int32(0x40000000)
                x_casted = wp.cast(x, wp.float32)
                wp.expect_eq(x_casted, 2.0) # 0x40000000

                s = MyStruct()
                s.f = wp.float16(2.0) # 0x4000
                s.i = wp.int16(4096) # 0x1000
                s_casted = wp.cast(s, wp.int32)
                wp.expect_eq(s_casted, 0x10004000)


            wp.launch(compute, dim=1)
    """,
)


# ---------------------------------
# Tuple


def tuple_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    return tuple_t(arg_types["args"], arg_values["args"])


def tuple_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    func_args = args.get("args", ())
    template_args = ()
    return (func_args, template_args)


add_builtin(
    "tuple",
    input_types={"*args": Any},
    value_func=tuple_value_func,
    dispatch_func=tuple_dispatch_func,
    variadic=True,
    doc="Construct a tuple from a list of values.",
    group="Utility",
    hidden=True,
    is_differentiable=False,
    export=False,
)


def tuple_extract_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    tuple_type = arg_types["a"]
    elements = tuple_type.types if is_tuple(tuple_type) else tuple_type

    if "i" not in arg_values:
        raise RuntimeError("Tuple index must be a compile time expression.")

    index = arg_values["i"]
    if isinstance(index, Var):
        raise RuntimeError("Tuple index must be a compile time expression.")

    length = len(elements)
    if index >= length:
        raise RuntimeError(f"Tuple index out of bounds, {index} >= {length}")

    value_type = elements[index]
    return value_type


def tuple_extract_dispatch_func(input_types: Mapping[str, type], return_type: Any, args: Mapping[str, Var]):
    func_args = (args["a"],)
    template_args = (args["i"].constant,)
    return (func_args, template_args)


add_builtin(
    "extract",
    input_types={"a": tuple, "i": int},
    value_func=tuple_extract_value_func,
    dispatch_func=tuple_extract_dispatch_func,
    group="Utility",
    hidden=True,
    is_differentiable=False,
)


add_builtin(
    "len",
    input_types={"a": tuple},
    value_func=static_len_value_func,
    doc="""Query the length of ``a``.

    Returns:
        The number of elements for vectors, quaternions, and transformations; the number
        of rows for matrices and tiles; or the size of the leading dimension for arrays.""",
    group="Utility",
    export=False,
    is_differentiable=False,
)

# ---------------------------------
# Slicing


def slice_value_func(arg_types: Mapping[str, type], arg_values: Mapping[str, Any]):
    return slice_t(**arg_values)


add_builtin(
    "slice",
    input_types={"start": int, "stop": int, "step": int},
    value_func=slice_value_func,
    native_func="slice_t",
    export=False,
    group="Utility",
    hidden=True,
    is_differentiable=False,
)
