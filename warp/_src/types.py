# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import builtins
import ctypes
import enum
import functools
import inspect
import itertools
import math
import operator
import struct
import sys
import types
import weakref
import zlib
from collections.abc import Callable, Sequence
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Generic,
    Literal,
    NamedTuple,
    TypeVar,
    Union,
    get_args,
    get_origin,
)

import numpy as np

import warp
import warp.config
from warp._src.function_dispatch import default_warp_function, register_api_method, suppress_warp_function
from warp._src.logger import log_warning

# NumPy versions before 2.4 incorrectly take an undocumented scalar path when
# ``__array_interface__`` exposes a NULL data pointer. Keep a valid byte alive
# for empty arrays so those versions can consume the interface.
# https://github.com/numpy/numpy/issues/26037
_ARRAY_INTERFACE_EMPTY_DATA = ctypes.c_byte()

# type hints
T = TypeVar("T")
Length = TypeVar("Length", bound=int)
Rows = TypeVar("Rows", bound=int)
Cols = TypeVar("Cols", bound=int)
Capacity = TypeVar("Capacity", bound=int)
DType = TypeVar("DType")
Shape = TypeVar("Shape", bound=tuple[int, ...])

# NDim has a default under TYPE_CHECKING so that static type checkers (mypy, pyright)
# accept both array[dtype] and array[dtype, Literal[ndim]] subscript syntax (PEP 696).
# At runtime Generic doesn't enforce TypeVar defaults, so a plain TypeVar suffices.
if TYPE_CHECKING:
    NDim = TypeVar("NDim", bound=int, default=int)
else:
    NDim = TypeVar("NDim", bound=int)


# =============================================================================
# Scalar types - defined early so TypeVars can reference them
# =============================================================================


class scalar_base:
    def __init__(self, x: int | float = 0):
        self.value = x

    def __bool__(self) -> builtins.bool:
        return self.value != 0

    def __float__(self) -> float:
        return float(self.value)

    def __int__(self) -> int:
        return int(self.value)

    def __add__(self, y):
        if is_array(y):
            return NotImplemented

        return warp.add(self, y)

    def __radd__(self, y):
        return warp.add(y, self)

    def __sub__(self, y):
        if is_array(y):
            return NotImplemented

        return warp.sub(self, y)

    def __rsub__(self, y):
        return warp.sub(y, self)

    def __mul__(self, y):
        if is_array(y):
            return NotImplemented

        return warp.mul(self, y)

    def __rmul__(self, x):
        return warp.mul(x, self)

    def __truediv__(self, y):
        if is_array(y):
            return NotImplemented

        return warp.div(self, y)

    def __rtruediv__(self, x):
        return warp.div(x, self)

    def __mod__(self, x):
        if is_array(x):
            return NotImplemented

        return warp.mod(self, x)

    def __rmod__(self, x):
        return warp.mod(x, self)

    def __pos__(self):
        return warp.pos(self)

    def __neg__(self):
        return warp.neg(self)


class float_base(scalar_base):
    def __str__(self) -> str:
        return str(self.value)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self!s})"

    def __eq__(self, x):
        try:
            return float(self) == float(x)
        except (TypeError, ValueError):
            return NotImplemented

    def __ne__(self, x):
        try:
            return float(self) != float(x)
        except (TypeError, ValueError):
            return NotImplemented

    def __ge__(self, x):
        try:
            return float(self) >= float(x)
        except (TypeError, ValueError):
            return NotImplemented

    def __gt__(self, x):
        try:
            return float(self) > float(x)
        except (TypeError, ValueError):
            return NotImplemented

    def __le__(self, x):
        try:
            return float(self) <= float(x)
        except (TypeError, ValueError):
            return NotImplemented

    def __lt__(self, x):
        try:
            return float(self) < float(x)
        except (TypeError, ValueError):
            return NotImplemented

    def __pow__(self, x):
        if is_array(x):
            return NotImplemented

        return warp.pow(self, x)

    def __rpow__(self, x):
        return warp.pow(x, self)

    def __abs__(self):
        return type(self)(abs(float(self)))

    def __round__(self, ndigits=None):
        return type(self)(round(float(self), ndigits))

    def __hash__(self):
        return hash(float(self))


float_cmp_types = (float, float_base, np.floating)


def _warp_scalar_type(x):
    """Return the Warp scalar type an operand converts to, if any."""
    if isinstance(x, scalar_base):
        return type(x)
    if type(x) is int:
        return int32
    if type(x) is float:
        return float32
    if type(x) is builtins.bool:
        return bool
    return np_dtype_to_warp_type.get(type(x))


def _int_floordiv(a, b):
    """Floor division of integer operands, guarding the cases native division cannot handle.

    The native operation traps on a zero divisor and overflows for the most
    negative value divided by ``-1``, so both are resolved before dispatch.
    """
    a_type = _warp_scalar_type(a)
    b_type = _warp_scalar_type(b)
    if a_type is not None and b_type is not None and a_type is not b_type and not types_equal(a_type, b_type):
        # Mixed Warp scalar types the builtin rejects (including NumPy scalars): let it report the error.
        return warp.floordiv(a, b)

    try:
        dividend = operator.index(a)
        divisor = operator.index(b)
    except TypeError:
        # Not integer operands: let the builtin report the invalid types.
        return warp.floordiv(a, b)

    wp_operand = a if isinstance(a, int_base) else b if isinstance(b, int_base) else None
    if wp_operand is not None:
        try:
            # Wrap both operands to the native width the builtin packs them into.
            dividend = int(wp_operand._type_(dividend).value)
            divisor = int(wp_operand._type_(divisor).value)
        except (TypeError, OverflowError):
            return warp.floordiv(a, b)

    if divisor == 0:
        raise ZeroDivisionError("integer division or modulo by zero")

    if divisor == -1 and wp_operand is not None:
        info = np.iinfo(np.dtype(wp_operand._type_))
        if dividend == info.min:
            # Wraps to the most negative value, like the other overflowing operators.
            if warp.config.legacy_scalar_return_types or type(wp_operand) in native_scalar_types:
                return info.min
            return type(wp_operand)(info.min)

    return warp.floordiv(a, b)


class int_base(scalar_base):
    def __index__(self) -> int:
        return int(self._type_(self.value).value)

    def __str__(self) -> str:
        return str(self._type_(self.value).value)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self!s})"

    def __eq__(self, x):
        try:
            if isinstance(x, float_cmp_types):
                return float(self) == float(x)
            return int(self) == int(x)
        except (TypeError, ValueError):
            return NotImplemented

    def __ne__(self, x):
        try:
            if isinstance(x, float_cmp_types):
                return float(self) != float(x)
            return int(self) != int(x)
        except (TypeError, ValueError):
            return NotImplemented

    def __ge__(self, x):
        try:
            if isinstance(x, float_cmp_types):
                return float(self) >= float(x)
            return int(self) >= int(x)
        except (TypeError, ValueError):
            return NotImplemented

    def __gt__(self, x):
        try:
            if isinstance(x, float_cmp_types):
                return float(self) > float(x)
            return int(self) > int(x)
        except (TypeError, ValueError):
            return NotImplemented

    def __le__(self, x):
        try:
            if isinstance(x, float_cmp_types):
                return float(self) <= float(x)
            return int(self) <= int(x)
        except (TypeError, ValueError):
            return NotImplemented

    def __lt__(self, x):
        try:
            if isinstance(x, float_cmp_types):
                return float(self) < float(x)
            return int(self) < int(x)
        except (TypeError, ValueError):
            return NotImplemented

    def __abs__(self):
        return type(self)(abs(int(self)))

    def __hash__(self):
        return hash(int(self))

    def __and__(self, y):
        if is_array(y):
            return NotImplemented

        return warp.bit_and(self, y)

    def __rand__(self, y):
        return warp.bit_and(y, self)

    def __or__(self, y):
        if is_array(y):
            return NotImplemented

        return warp.bit_or(self, y)

    def __ror__(self, y):
        return warp.bit_or(y, self)

    def __xor__(self, y):
        if is_array(y):
            return NotImplemented

        return warp.bit_xor(self, y)

    def __rxor__(self, y):
        return warp.bit_xor(y, self)

    def __lshift__(self, y):
        if is_array(y):
            return NotImplemented

        return warp.lshift(self, y)

    def __rlshift__(self, y):
        return warp.lshift(y, self)

    def __rshift__(self, y):
        if is_array(y):
            return NotImplemented

        return warp.rshift(self, y)

    def __rrshift__(self, y):
        return warp.rshift(y, self)

    def __invert__(self):
        return warp.invert(self)

    def __floordiv__(self, y):
        if is_array(y):
            return NotImplemented

        return _int_floordiv(self, y)

    def __rfloordiv__(self, y):
        return _int_floordiv(y, self)


class bool:
    """Boolean scalar type for use in Warp kernels and arrays."""

    __numpy_dtype__: ClassVar[np.dtype[np.bool_]] = np.dtype(np.bool_)
    """Equivalent NumPy dtype, recognized by NumPy 2.4 and later."""

    _length_ = 1
    _type_ = ctypes.c_bool

    def __init__(self, x=False):
        self.value = x

    def __bool__(self) -> builtins.bool:
        return self.value != 0

    def __float__(self) -> float:
        return float(self.value != 0)

    def __int__(self) -> int:
        return int(self.value != 0)

    def __str__(self) -> str:
        return str(self.value != 0)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self!s})"


class float16(float_base):
    """16-bit half-precision floating-point scalar type."""

    __numpy_dtype__: ClassVar[np.dtype[np.float16]] = np.dtype(np.float16)
    """Equivalent NumPy dtype, recognized by NumPy 2.4 and later."""

    _length_ = 1
    _type_ = ctypes.c_uint16


class bfloat16(float_base):
    """16-bit brain floating-point scalar type."""

    _length_ = 1
    _type_ = ctypes.c_uint16


class float32(float_base):
    """32-bit single-precision floating-point scalar type."""

    __numpy_dtype__: ClassVar[np.dtype[np.float32]] = np.dtype(np.float32)
    """Equivalent NumPy dtype, recognized by NumPy 2.4 and later."""

    _length_ = 1
    _type_ = ctypes.c_float


class float64(float_base):
    """64-bit double-precision floating-point scalar type."""

    __numpy_dtype__: ClassVar[np.dtype[np.float64]] = np.dtype(np.float64)
    """Equivalent NumPy dtype, recognized by NumPy 2.4 and later."""

    _length_ = 1
    _type_ = ctypes.c_double


class int8(int_base):
    """8-bit signed integer scalar type."""

    __numpy_dtype__: ClassVar[np.dtype[np.int8]] = np.dtype(np.int8)
    """Equivalent NumPy dtype, recognized by NumPy 2.4 and later."""

    _length_ = 1
    _type_ = ctypes.c_int8


class uint8(int_base):
    """8-bit unsigned integer scalar type."""

    __numpy_dtype__: ClassVar[np.dtype[np.uint8]] = np.dtype(np.uint8)
    """Equivalent NumPy dtype, recognized by NumPy 2.4 and later."""

    _length_ = 1
    _type_ = ctypes.c_uint8


class int16(int_base):
    """16-bit signed integer scalar type."""

    __numpy_dtype__: ClassVar[np.dtype[np.int16]] = np.dtype(np.int16)
    """Equivalent NumPy dtype, recognized by NumPy 2.4 and later."""

    _length_ = 1
    _type_ = ctypes.c_int16


class uint16(int_base):
    """16-bit unsigned integer scalar type."""

    __numpy_dtype__: ClassVar[np.dtype[np.uint16]] = np.dtype(np.uint16)
    """Equivalent NumPy dtype, recognized by NumPy 2.4 and later."""

    _length_ = 1
    _type_ = ctypes.c_uint16


class int32(int_base):
    """32-bit signed integer scalar type."""

    __numpy_dtype__: ClassVar[np.dtype[np.int32]] = np.dtype(np.int32)
    """Equivalent NumPy dtype, recognized by NumPy 2.4 and later."""

    _length_ = 1
    _type_ = ctypes.c_int32


class uint32(int_base):
    """32-bit unsigned integer scalar type."""

    __numpy_dtype__: ClassVar[np.dtype[np.uint32]] = np.dtype(np.uint32)
    """Equivalent NumPy dtype, recognized by NumPy 2.4 and later."""

    _length_ = 1
    _type_ = ctypes.c_uint32


class int64(int_base):
    """64-bit signed integer scalar type."""

    __numpy_dtype__: ClassVar[np.dtype[np.int64]] = np.dtype(np.int64)
    """Equivalent NumPy dtype, recognized by NumPy 2.4 and later."""

    _length_ = 1
    _type_ = ctypes.c_int64


class uint64(int_base):
    """64-bit unsigned integer scalar type."""

    __numpy_dtype__: ClassVar[np.dtype[np.uint64]] = np.dtype(np.uint64)
    """Equivalent NumPy dtype, recognized by NumPy 2.4 and later."""

    _length_ = 1
    _type_ = ctypes.c_uint64


class handle(uint64):
    """Object handle type for meshes, volumes, BVHs, and hash grids.

    Use this type for scalar object IDs in kernel parameters and struct fields,
    for example ``mesh: wp.handle``.

    For arrays of object IDs, annotate kernel parameters as ``wp.array[wp.handle]``
    and construct the arrays with ``dtype=wp.handle``. An annotation alone does not
    change an array's dtype.
    An existing Warp array of 64-bit integer IDs can be reinterpreted with
    ``ids.view(wp.handle)`` without copying its storage.

    Handles use the same native 64-bit representation as :class:`warp.uint64`.
    See :ref:`object_handle_arrays` for legacy integer compatibility and
    :ref:`apic_save_load` for resource serialization requirements and limitations.

    A handle does not keep its object alive. Keep the corresponding
    :class:`warp.Mesh`, :class:`warp.Volume`, :class:`warp.Bvh`, or
    :class:`warp.HashGrid` alive while its handle is in use.

    :func:`warp.tile_load` and :func:`warp.tile_store` do not yet support
    arrays with ``dtype=wp.handle``. Handle arrays support ordinary kernel indexing.
    """

    _wp_native_name_ = "uint64"


# Scalar type tuples - defined here as canonical source, used by TypeVars below
int_types = (int8, uint8, int16, uint16, int32, uint32, int64, uint64)
float_types = (float16, bfloat16, float32, float64)
scalar_types = int_types + float_types
scalar_and_bool_types = (*scalar_types, bool)

# Native scalar types that map directly to Python's int/float/bool.
# These types return Python native values for backward compatibility.
native_scalar_types = (int32, float32, bool)

# TypeVars with proper constraints now that scalar types are defined
# Note: TypeVar constraints must be listed explicitly (Pyright doesn't support unpacking)
# Keep these (and their docstrings) in sync with the tuples above when adding new scalar types
Int = TypeVar("Int", int, int8, uint8, int16, uint16, int32, uint32, int64, uint64)
"""Generic annotation for any Warp integer scalar type.

Use ``Int`` to annotate parameters of generic Warp kernels and functions,
either directly or as the ``dtype`` of a generic array, vector, or matrix.
``Int`` matches the following integer types:

- :class:`~warp.int8`, :class:`~warp.int16`, :class:`~warp.int32`, or :class:`~warp.int64`.
- :class:`~warp.uint8`, :class:`~warp.uint16`, :class:`~warp.uint32`, or :class:`~warp.uint64`.
- Python :class:`int`, which Warp treats as :class:`~warp.int32`.

Use :data:`~warp.Scalar` to accept both integer and floating-point types.

For more on writing generic kernels and functions with ``Int``, see
:ref:`generic_type_annotations`.
"""

Float = TypeVar("Float", float, float16, bfloat16, float32, float64)
"""Generic annotation for any Warp floating-point scalar type.

Use ``Float`` to annotate parameters of generic Warp kernels and functions,
either directly or as the ``dtype`` of a generic array, vector, or matrix.
``Float`` matches the following floating-point types:

- :class:`~warp.float16`, :class:`~warp.float32`, or :class:`~warp.float64`.
- :class:`~warp.bfloat16`.
- Python :class:`float`, which Warp treats as :class:`~warp.float32`.

Use :data:`~warp.Scalar` to accept both integer and floating-point types.

For more on writing generic kernels and functions with ``Float``, see
:ref:`generic_type_annotations`.
"""

Scalar = TypeVar(
    "Scalar",
    int,
    float,
    int8,
    uint8,
    int16,
    uint16,
    int32,
    uint32,
    int64,
    uint64,
    float16,
    bfloat16,
    float32,
    float64,
)
"""Generic annotation for any Warp integer or floating-point scalar type.

Use ``Scalar`` to annotate parameters of generic Warp kernels and functions,
either directly or as the ``dtype`` of a generic array, vector, or matrix.
``Scalar`` matches the types that :data:`~warp.Int` and :data:`~warp.Float` match:

- :class:`~warp.int8`, :class:`~warp.int16`, :class:`~warp.int32`, or :class:`~warp.int64`.
- :class:`~warp.uint8`, :class:`~warp.uint16`, :class:`~warp.uint32`, or :class:`~warp.uint64`.
- :class:`~warp.float16`, :class:`~warp.float32`, or :class:`~warp.float64`.
- :class:`~warp.bfloat16`.
- Python :class:`int` or :class:`float`, which Warp treats as :class:`~warp.int32`
  or :class:`~warp.float32`, respectively.

:class:`~warp.bool` doesn't match ``Scalar``.

For more on writing generic kernels and functions with ``Scalar``, see
:ref:`generic_type_annotations`.
"""


def _unwrap_literal(value):
    """Extract value from Literal[x] if applicable, otherwise return as-is."""
    if get_origin(value) is Literal:
        args = get_args(value)
        if len(args) == 1:
            return args[0]
        raise TypeError(f"Expected a single Literal value, got Literal{list(args)}")
    return value


class Vector(Generic[Scalar, Length]):
    """Type hint class for vector types.

    Use ``Vector[dtype, Literal[length]]`` for subscript-style type hints,
    or ``wp.types.vector(length, dtype)`` to get the actual runtime type.
    """

    @classmethod
    def __class_getitem__(cls, params):
        if not isinstance(params, tuple):
            # Single TypeVar: delegate to Generic for static typing
            if isinstance(params, TypeVar):
                return super().__class_getitem__(params)
            raise TypeError("Vector requires 2 parameters (dtype, length), got 1")

        if any(isinstance(p, TypeVar) for p in params):
            return super().__class_getitem__(params)

        if len(params) == 2:
            dtype, length = params
            dtype = type_to_warp(dtype)
            length = _unwrap_literal(length)
            if not isinstance(length, int) or length <= 0:
                raise TypeError(f"Vector length must be a positive integer, got {length!r}")
            return vector(length, dtype)

        raise TypeError(f"Vector requires 2 parameters (dtype, length), got {len(params)}")


class Matrix(Generic[Scalar, Rows, Cols]):
    """Type hint class for matrix types.

    Use ``Matrix[dtype, Literal[rows], Literal[cols]]`` for subscript-style type hints,
    or ``wp.types.matrix((rows, cols), dtype)`` to get the actual runtime type.
    """

    @classmethod
    def __class_getitem__(cls, params):
        if not isinstance(params, tuple):
            if isinstance(params, TypeVar):
                return super().__class_getitem__(params)
            raise TypeError("Matrix requires 3 parameters (dtype, rows, cols), got 1")

        if any(isinstance(p, TypeVar) for p in params):
            return super().__class_getitem__(params)

        if len(params) == 3:
            dtype, rows, cols = params
            dtype = type_to_warp(dtype)
            rows = _unwrap_literal(rows)
            cols = _unwrap_literal(cols)
            if not isinstance(rows, int) or rows <= 0:
                raise TypeError(f"Matrix rows must be a positive integer, got {rows!r}")
            if not isinstance(cols, int) or cols <= 0:
                raise TypeError(f"Matrix cols must be a positive integer, got {cols!r}")
            return matrix((rows, cols), dtype)

        raise TypeError(f"Matrix requires 3 parameters (dtype, rows, cols), got {len(params)}")


class Quaternion(Generic[Float]):
    """Type hint class for quaternion types.

    Use ``Quaternion[dtype]`` for subscript-style type hints,
    or ``wp.types.quaternion(dtype)`` to get the actual runtime type.
    """

    @classmethod
    def __class_getitem__(cls, params):
        if isinstance(params, TypeVar):
            return super().__class_getitem__(params)
        return quaternion(type_to_warp(params))


class Transformation(Generic[Float]):
    """Type hint class for transformation types.

    Use ``Transformation[dtype]`` for subscript-style type hints,
    or ``wp.types.transformation(dtype)`` to get the actual runtime type.
    """

    @classmethod
    def __class_getitem__(cls, params):
        if isinstance(params, TypeVar):
            return super().__class_getitem__(params)
        return transformation(type_to_warp(params))


class Array(Generic[DType, NDim]):
    # Type annotations are guarded to prevent Sphinx from documenting them
    # as inherited attributes, which would conflict with the docstring
    # attributes in the `array` subclass.
    if TYPE_CHECKING:
        device: warp._src.context.Device | None
        dtype: type
        ndim: int
        size: int

    __warp_function__ = classmethod(default_warp_function)

    def __add__(self, other) -> array:
        return warp.map(warp.add, self, other)  # type: ignore

    def __radd__(self, other) -> array:
        return warp.map(warp.add, other, self)  # type: ignore

    def __sub__(self, other) -> array:
        return warp.map(warp.sub, self, other)  # type: ignore

    def __rsub__(self, other) -> array:
        return warp.map(warp.sub, other, self)  # type: ignore

    def __mul__(self, other) -> array:
        return warp.map(warp.mul, self, other)  # type: ignore

    def __rmul__(self, other) -> array:
        return warp.map(warp.mul, other, self)  # type: ignore

    def __truediv__(self, other) -> array:
        return warp.map(warp.div, self, other)  # type: ignore

    def __rtruediv__(self, other) -> array:
        return warp.map(warp.div, other, self)  # type: ignore

    def __floordiv__(self, other) -> array:
        return warp.map(warp.floordiv, self, other)  # type: ignore

    def __rfloordiv__(self, other) -> array:
        return warp.map(warp.floordiv, other, self)  # type: ignore

    def __mod__(self, other) -> array:
        return warp.map(warp.mod, self, other)  # type: ignore

    def __rmod__(self, other) -> array:
        return warp.map(warp.mod, other, self)  # type: ignore

    def __pow__(self, other) -> array:
        return warp.map(warp.pow, self, other)  # type: ignore

    def __rpow__(self, other) -> array:
        return warp.map(warp.pow, other, self)  # type: ignore

    def __neg__(self) -> array:
        return warp.map(warp.neg, self)  # type: ignore

    def __pos__(self) -> array:
        return warp.map(warp.pos, self)  # type: ignore

    def __iadd__(self, other):
        """In-place addition operator."""
        warp.map(warp.add, self, other, out=self)
        return self

    def __isub__(self, other):
        """In-place subtraction operator."""
        warp.map(warp.sub, self, other, out=self)
        return self

    def __imul__(self, other):
        """In-place multiplication operator."""
        warp.map(warp.mul, self, other, out=self)
        return self

    def __itruediv__(self, other):
        """In-place division operator."""
        warp.map(warp.div, self, other, out=self)
        return self

    def __ifloordiv__(self, other):
        """In-place floor division operator."""
        warp.map(warp.floordiv, self, other, out=self)
        return self

    def __imod__(self, other):
        """In-place modulo operator."""
        warp.map(warp.mod, self, other, out=self)
        return self

    def __ipow__(self, other):
        """In-place power operator."""
        warp.map(warp.pow, self, other, out=self)
        return self


class Tile(Generic[DType, Shape]):
    pass


class TileStack(Generic[DType, Capacity]):
    pass


def constant(x):
    """Function to declare compile-time constants accessible from Warp kernels

    Args:
        x: Compile-time constant value, can be any of the built-in math types.
    """

    if not is_value(x):
        raise TypeError(f"Invalid constant type: {type(x)}")

    return x


def float_to_half_bits(value):
    return warp._src.context.runtime.core.wp_float_to_half_bits(value)


def half_bits_to_float(value):
    return warp._src.context.runtime.core.wp_half_bits_to_float(value)


def float_to_bfloat16_bits(value):
    return warp._src.context.runtime.core.wp_float_to_bfloat16_bits(value)


def bfloat16_bits_to_float(value):
    return warp._src.context.runtime.core.wp_bfloat16_bits_to_float(value)


_ml_dtypes_bfloat16 = _UNSET = object()


def _get_ml_dtypes_bfloat16():
    """Return ``ml_dtypes.bfloat16`` if the package is installed, otherwise ``None``.

    The result is cached after the first call so the import is attempted at most once.
    """
    global _ml_dtypes_bfloat16
    if _ml_dtypes_bfloat16 is _UNSET:
        try:
            import ml_dtypes  # noqa: PLC0415

            _ml_dtypes_bfloat16 = ml_dtypes.bfloat16
        except ImportError:
            _ml_dtypes_bfloat16 = None
    return _ml_dtypes_bfloat16


def _np_float32_to_bfloat16_bits(arr_f32: np.ndarray) -> np.ndarray:
    """Convert a float32 NumPy array to bfloat16 stored as uint16 (round-to-nearest-even).

    This performs the same conversion as ``float_to_bfloat16_bits`` but operates on entire
    NumPy arrays using vectorized operations, which is significantly faster for bulk data.

    Uses ``ml_dtypes.bfloat16`` for the conversion when available, falling back to a
    manual bit-manipulation implementation otherwise.
    """
    ml_bf16 = _get_ml_dtypes_bfloat16()
    if ml_bf16 is not None:
        return np.asarray(arr_f32, dtype=ml_bf16).view(np.uint16)
    arr_f32 = np.asarray(arr_f32, dtype=np.float32)
    bits = arr_f32.view(np.uint32)

    # Handle NaN: preserve NaN payload but ensure it stays NaN after truncation.
    # A float32 NaN has exponent=0xFF and a non-zero mantissa (23 bits).
    # Truncating to bfloat16 keeps only the top 7 mantissa bits, which could become
    # zero and turn the NaN into an infinity. Force the quiet-NaN bit (bit 22 of
    # float32, i.e. bit 6 of the bfloat16 mantissa) so the value remains NaN.
    nan_mask = np.isnan(arr_f32)
    bits = np.where(nan_mask, bits | np.uint32(0x0040_0000), bits)

    # Round-to-nearest-even: add rounding bias based on the LSB of the result.
    # Skip rounding for NaN values because the quiet-NaN fixup can set many
    # mantissa bits, and the rounding addition can then overflow out of the
    # NaN encoding (e.g. 0x7FFFFFFF + 0x8000 = 0x80007FFF → negative zero).
    rounding_bias = (bits >> 16) & np.uint32(1)
    bits_rounded = bits + np.uint32(0x7FFF) + rounding_bias
    bits_result = np.where(nan_mask, bits, bits_rounded)

    return ((bits_result >> 16) & np.uint32(0xFFFF)).astype(np.uint16)


def _np_bfloat16_bits_to_float32(arr_u16: np.ndarray) -> np.ndarray:
    """Convert a bfloat16 (uint16) NumPy array back to float32.

    This performs the same conversion as ``bfloat16_bits_to_float`` but operates on entire
    NumPy arrays using vectorized operations.

    Uses ``ml_dtypes.bfloat16`` for the conversion when available, falling back to a
    manual bit-manipulation implementation otherwise.
    """
    ml_bf16 = _get_ml_dtypes_bfloat16()
    if ml_bf16 is not None:
        return np.asarray(arr_u16, dtype=np.uint16).view(ml_bf16).astype(np.float32)
    arr_u16 = np.asarray(arr_u16, dtype=np.uint16)
    bits = arr_u16.astype(np.uint32) << 16
    return bits.view(np.float32)


def _is_bit_converted_float(dtype):
    """Check if a scalar type requires bit conversion (stored as uint16 internally)."""
    return dtype is float16 or dtype is bfloat16


# Vector and matrix constructors call these directly: `super()` allocates a
# proxy on every call, and a module global is cheaper to look up than an
# attribute of another module.
_array_setitem = ctypes.Array.__setitem__
_array_getitem = ctypes.Array.__getitem__
_chain_rows = itertools.chain.from_iterable
_ndarray = np.ndarray

if sys.version_info >= (3, 12):
    # Unlike `memoryview()`, this also reads the storage of float16 and
    # bfloat16 values as-is: they override `__buffer__()`.
    _array_buffer = ctypes.Array.__buffer__
else:

    def _array_buffer(value, flags):
        return memoryview(value)


# Native functions that convert the bits stored by float16 and bfloat16 back to
# a float, by scalar type. See `_resolve_bits_exporter()`.
_bits_exporters = {}


def _resolve_bits_importer(dtype):
    """Return the native function that converts a value to the bits that float16 or bfloat16 stores.

    The native library isn't loaded yet when the built-in types are created, so their constructors call this on
    first use. See ``import_bits()`` in ``vector()``.
    """
    core = warp._src.context.runtime.core
    return core.wp_float_to_half_bits if dtype is float16 else core.wp_float_to_bfloat16_bits


def _resolve_bits_exporter(dtype):
    """Return the native function that converts the bits that float16 or bfloat16 stores back to a float."""
    core = warp._src.context.runtime.core
    exporter = core.wp_half_bits_to_float if dtype is float16 else core.wp_bfloat16_bits_to_float
    _bits_exporters[dtype] = exporter
    return exporter


def _composite_storage_np_dtype(dtype, ctype):
    """Return the NumPy dtype whose bytes match the storage of a vector or matrix type, or ``None``."""
    if dtype is float16:
        return np.dtype(np.float16)

    # A NumPy bool can be any nonzero byte. See `copies_bytes` in `vector()`.
    if dtype is bool or dtype is bfloat16 or dtype in (Scalar, Float, Int):
        return None

    return np.dtype(ctype)


# Maps every nonzero byte to 1, the only byte that kernels read as a true bool.
_BOOL_BYTES = bytes((0,) + (1,) * 255)


def _store_numpy_values(value, arg, dtype, storage_np_dtype, import_bits, all_components):
    """Store the items of a NumPy array in a vector or matrix that has as many components.

    Returns ``False`` for the arrays whose items need to be unpacked one at a time instead.
    """
    arg_dtype = arg.dtype
    if arg_dtype is storage_np_dtype:
        # The array's bytes are already in the storage's format. A subclass that
        # stores other ctypes values turns this off, see `__init_subclass__()`
        # in `vector()`.
        _array_buffer(value, 0).cast("B")[:] = arg.tobytes()
        return True

    if arg_dtype.kind in "fiu" or (arg_dtype.kind == "b" and dtype is bool):
        # `tolist()` gives the values that unpacking the array's scalars
        # converts to. Float and integer arrays only, and bool arrays for a bool
        # type: integer types reject NumPy booleans, but would accept the Python
        # ones.
        try:
            values = arg.tolist() if arg.ndim == 1 else arg.ravel().tolist()
            if import_bits is not None:
                values = tuple(map(import_bits, values))
            _array_setitem(value, all_components, values)
            return True
        except Exception:
            # Unpacking raises the error to report.
            pass

    return False


def _store_composite_values(value, arg, arg_type, arg_hint, dtype, bool_bytes, import_bits, all_components, converts):
    """Store the components of a vector, matrix, quaternion, or transformation in a value of the same shape.

    Returns ``False`` for the values whose components need to be unpacked one at a time instead, which includes
    every value that needs converting when ``converts`` is false.
    """
    arg_dtype = arg_type._wp_scalar_type_
    if arg_dtype is dtype:
        value_type = type(value)
        if arg_hint is value_type._wp_generic_type_hint_:
            # Another class with the same type parameters, such as
            # `wp.types.vector(3, float)` for `wp.vec3f`: copy its bytes.
            if dtype is not bool:
                # A subclass that stores other ctypes values is converted below.
                if arg_type._type_ is value_type._type_:
                    _array_buffer(value, 0).cast("B")[:] = _array_buffer(arg, 0).cast("B")
                    return True
            elif bool_bytes is not None and arg_type._type_ is ctypes.c_bool:
                # A bool can be stored as any nonzero byte, but kernels only
                # read 1 as true.
                _array_buffer(value, 0).cast("B")[:] = _array_buffer(arg, 0).tobytes().translate(bool_bytes)
                return True

    if converts:
        # Another kind or scalar type: convert the stored values, which
        # unpacking them would give too. Scalar types that are equal under two
        # names, such as `wp.handle` and `wp.uint64`, convert to the same bytes.
        try:
            values = _array_getitem(arg, all_components)
            if arg_type._wp_is_bit_converted_:
                values = tuple(map(_bits_exporters.get(arg_dtype) or _resolve_bits_exporter(arg_dtype), values))
            if import_bits is not None:
                values = tuple(map(import_bits, values))
            _array_setitem(value, all_components, values)
            return True
        except Exception:
            # Unpacking raises the error to report.
            pass

    return False


def _read_components(value, length):
    """Return the ``length`` components of ``value`` as Python scalars.

    Returns ``None`` for the values whose components need to be unpacked one at a time instead.
    """
    value_type = type(value)
    if value_type is tuple or value_type is list:
        return value if len(value) == length else None

    if value_type is _ndarray:
        # Float and integer arrays only: see the vector constructor.
        if value.shape == (length,) and value.dtype.kind in "fiu":
            return value.tolist()

        return None

    if (
        getattr(value_type, "_wp_generic_type_hint_", None) is not None
        and getattr(value_type, "_shape_", None) == (length,)
        and not value_type._wp_is_bit_converted_
    ):
        return _array_getitem(value, slice(0, length))

    return None


def _decode_bit_converted_floats(bits: np.ndarray, scalar_type: type) -> np.ndarray:
    """Return the values of float16 or bfloat16 bits as a NumPy array."""
    if scalar_type is float16:
        return bits.view(np.float16)
    return _np_bfloat16_bits_to_float32(bits)


# Whether NumPy reads float16 and bfloat16 composite values as their values rather than
# their stored bits. Python 3.12 is the first to let these types export a buffer of their own.
_NUMPY_READS_BIT_CONVERTED_FLOATS = sys.version_info >= (3, 12)


def _export_float16_composite_buffer(self, flags):
    """Export the stored bits of a float16 composite value as the float16 values that they encode."""
    return ctypes.Array.__buffer__(self, flags).cast("B").cast("e")


def _refuse_bfloat16_composite_buffer(self, flags):
    """Refuse to export a bfloat16 composite value as a buffer, so that NumPy reads it through ``__array__()``."""
    raise BufferError("No buffer format describes bfloat16 values")


def _read_bfloat16_composite_array(self, dtype=None, copy=None):
    """Return the values of a bfloat16 composite value as a new float32 NumPy array."""
    if copy is False:
        raise ValueError("bfloat16 values can only be read into a new array")
    values = _np_bfloat16_bits_to_float32(np.frombuffer(ctypes.Array.__buffer__(self, 0), dtype=np.uint16))
    return values if dtype is None else values.astype(dtype, copy=False)


# Types that NumPy reads as scalars even though some of them are sequences.
_NUMPY_SCALAR_TYPES = (float, int, complex, str, bytes, np.generic)

# Types that NumPy never reads as sequences of items.
_NUMPY_NON_SEQUENCE_TYPES = (*_NUMPY_SCALAR_TYPES, np.ndarray, ctypes.Array)

_PySequence_Check = ctypes.pythonapi.PySequence_Check
_PySequence_Check.argtypes = (ctypes.py_object,)
_PySequence_Check.restype = ctypes.c_int

_PyObject_CheckBuffer = ctypes.pythonapi.PyObject_CheckBuffer
_PyObject_CheckBuffer.argtypes = (ctypes.py_object,)
_PyObject_CheckBuffer.restype = ctypes.c_int

# Most dimensions NumPy allows in an array (32 before NumPy 2). Deeper inputs are left
# for NumPy to reject, which also stops the walk through sequences that contain themselves.
_NUMPY_MAX_DIMS = 64

# How many composite values have their bytes joined at a time. A join holds memory for
# every value that it joins until it returns, which slows down longer joins.
_COMPOSITE_JOIN_BATCH_COUNT = 65_536


def _is_numpy_sequence(value) -> builtins.bool:
    """Check if NumPy reads a value as a sequence of items, like a list, rather than as a scalar or an array.

    NumPy reads strings as scalars, and objects with a buffer or an array interface as
    arrays. It reads other objects as sequences when they support indexing and ``len()``.
    """
    if (
        isinstance(value, (str, bytes))
        or _PyObject_CheckBuffer(value)
        or hasattr(value, "__array__")
        or hasattr(value, "__array_interface__")
        or hasattr(value, "__array_struct__")
        or not _PySequence_Check(value)
    ):
        return False
    try:
        len(value)
    except Exception:
        return False
    return True


def _read_numpy_sequences(value, max_depth):
    """Read every sequence in ``value`` that NumPy would read, down to ``max_depth`` levels, into a tuple."""
    if max_depth >= 0 and (type(value) in (list, tuple) or _is_numpy_sequence(value)):
        return tuple(map(_read_numpy_sequences, value, itertools.repeat(max_depth - 1)))
    return value


@functools.cache
def _get_composite_buffer_dtypes(composite_type: type) -> tuple[np.dtype, np.dtype]:
    """Return the NumPy dtypes of a composite value's raw bytes and of its stored scalars."""
    return np.dtype((np.void, ctypes.sizeof(composite_type))), np.dtype(composite_type._type_)


def _is_composite_cast_left_to_numpy(composite_type: type, dtype) -> builtins.bool:
    """Check if NumPy must read composite values of a type one at a time to cast them to ``dtype``.

    NumPy's results for NaN, infinite, and out-of-range float32 and float64 values cast to an
    integer type depend on how it splits the cast, so these casts stay as NumPy does them.
    """
    return dtype is not None and composite_type._wp_scalar_type_ in (float32, float64) and np.dtype(dtype).kind in "iu"


def _copy_composite_values(values, count: int, composite_type: type) -> np.ndarray:
    """Copy ``count`` composite values of one type into a NumPy array of their values, one row per value."""
    bytes_dtype, scalar_dtype = _get_composite_buffer_dtypes(composite_type)
    if composite_type._wp_is_bit_converted_ and _NUMPY_READS_BIT_CONVERTED_FLOATS:
        # These values don't export their stored bits, so read them through the base type.
        result = np.fromiter(map(ctypes.Array.__buffer__, values, itertools.repeat(0)), dtype=bytes_dtype, count=count)
        result = result.view(scalar_dtype).reshape(count, -1)
    else:
        if count <= _COMPOSITE_JOIN_BATCH_COUNT:
            buffer = bytearray().join(values)
        else:
            # Join slices of a list, which take less time to join than batches read from an iterator.
            if type(values) not in (list, tuple):
                values = list(values)
            buffer = bytearray()
            for start in range(0, count, _COMPOSITE_JOIN_BATCH_COUNT):
                buffer += b"".join(values[start : start + _COMPOSITE_JOIN_BATCH_COUNT])
        result = np.ndarray((count, composite_type._length_), scalar_dtype, buffer)
    if composite_type._wp_is_bit_converted_:
        return _decode_bit_converted_floats(result, composite_type._wp_scalar_type_)
    return result


def _convert_composites_to_numpy(data, dtype=None, max_depth=_NUMPY_MAX_DIMS):
    """Replace the composite values (vectors, matrices, quaternions, transformations) in ``data`` with NumPy arrays.

    NumPy reads composite values one at a time, which is much slower than copying a whole
    sequence of them at once. Before Python 3.12, it also reads float16 and bfloat16 ones
    through their raw ``uint16`` bits, as if the bits were the values.

    Args:
        data: The data to convert.
        dtype: The NumPy type that the result gets cast to, if any.
        max_depth: How many levels of sequences NumPy still allows inside ``data``.
            Anything deeper is left as is.
    """
    # Only plain lists and tuples skip NumPy's array protocols: it reads their subclasses
    # through them when they define one, like any other object.
    if type(data) not in (list, tuple):
        if not _NUMPY_READS_BIT_CONVERTED_FLOATS and getattr(data, "_wp_is_bit_converted_", False):
            return _decode_bit_converted_floats(np.frombuffer(data, dtype=np.uint16), data._wp_scalar_type_)
        if isinstance(data, np.ndarray) or not _is_numpy_sequence(data):
            return data
        # Another sequence, which gets read once into a tuple, as NumPy would.
        data = tuple(data)

    # A flat sequence of one composite type, the usual case.
    if data:
        item_type = type(data[0])
        if hasattr(item_type, "_wp_generic_type_hint_") and operator.countOf(map(type, data), item_type) == len(data):
            if _is_composite_cast_left_to_numpy(item_type, dtype):
                return data
            return _copy_composite_values(data, len(data), item_type)

    # NumPy only accepts nested sequences whose items at each depth have the same shape,
    # and reads a composite value as one dimension of scalars, so composite values can
    # only sit at the one depth that the first item of each sequence reveals.
    depth = 0
    first = data
    while True:
        while type(first) in (list, tuple):
            if not first or depth == max_depth:
                return data
            first = first[0]
            depth += 1

        if isinstance(first, _NUMPY_SCALAR_TYPES):
            # A scalar, so the sequences one depth up hold the scalars.
            depth -= 1
        elif isinstance(first, ctypes.Array):
            pass
        elif isinstance(first, np.ndarray):
            depth += first.ndim - 1
        elif isinstance(first, scalar_and_bool_types):
            depth -= 1
        elif _is_numpy_sequence(first):
            if isinstance(first, (list, tuple)):
                # A list or tuple subclass, like a named tuple, which gets probed in place
                # rather than read into a tuple.
                if not first or depth == max_depth:
                    return data
                first = first[0]
                depth += 1
                continue
            # Another sequence: read each one once into a tuple, as NumPy would, and start over.
            return _convert_composites_to_numpy(_read_numpy_sequences(data, max_depth), dtype, max_depth)
        else:
            # Another scalar, or an array-like that NumPy reads as an array.
            depth += np.ndim(first) - 1
        break

    if depth <= 0 or (_NUMPY_READS_BIT_CONVERTED_FLOATS and not isinstance(first, ctypes.Array)):
        # No composite values, or from Python 3.12, no sequence of them to copy in a single pass.
        return data

    # Gather the sequences that hold the items at that depth, descending only through
    # lists and tuples so that no other iterable gets consumed.
    rows = data
    levels = []
    for i in range(depth - 1):
        if i:
            rows = tuple(itertools.chain.from_iterable(rows))
        row_types = set(map(type, rows))
        if not row_types.issubset((list, tuple)):
            if not all(issubclass(t, _NUMPY_NON_SEQUENCE_TYPES) for t in row_types.difference((list, tuple))):
                others = itertools.compress(rows, map(operator.not_, map((list, tuple).__contains__, map(type, rows))))
                if any(map(_is_numpy_sequence, others)):
                    # Another sequence: read each one once into a tuple, as NumPy would, and start over.
                    return _convert_composites_to_numpy(_read_numpy_sequences(data, max_depth), dtype, max_depth)
            if row_types.isdisjoint((list, tuple)):
                # No list or tuple to hold composite values at the next depth.
                return data
            levels = None
            rows = tuple(itertools.compress(rows, map((list, tuple).__contains__, map(type, rows))))
        if levels is not None:
            levels.append(rows)

    # The shape of the sequences while every one at each depth has the same length.
    shape = [len(data)]
    for level in levels or ():
        lengths = set(map(len, level))
        if len(lengths) != 1:
            levels = None
            break
        shape.append(lengths.pop())
    count = math.prod(shape) if levels is not None else sum(map(len, rows))

    # The type of the items at that depth, if they all have the same one.
    item_type = None
    if count:
        if depth == 1:
            first_type = type(data[0])
        else:
            first_type = type(rows[0][0] if rows[0] else next(itertools.chain.from_iterable(rows)))
        items = data if depth == 1 else itertools.chain.from_iterable(rows)
        if operator.countOf(map(type, items), first_type) == count:
            item_type = first_type

    if item_type is not None:
        if not type_is_composite(item_type) or _is_composite_cast_left_to_numpy(item_type, dtype):
            return data
        if levels is not None:
            values = data if depth == 1 else itertools.chain.from_iterable(rows)
            return _copy_composite_values(values, count, item_type).reshape(*shape, -1)
        if _NUMPY_READS_BIT_CONVERTED_FLOATS or not item_type._wp_is_bit_converted_:
            return data
    elif _NUMPY_READS_BIT_CONVERTED_FLOATS or not any(
        getattr(t, "_wp_is_bit_converted_", False)
        for t in set(map(type, data if depth == 1 else itertools.chain.from_iterable(rows)))
    ):
        return data

    # Before Python 3.12, float16 and bfloat16 values that NumPy can't take in a single pass
    # get replaced one sequence at a time.
    return tuple(map(_convert_composites_to_numpy, data, itertools.repeat(dtype), itertools.repeat(max_depth - 1)))


def safe_len(obj):
    try:
        return len(obj)
    except TypeError:
        return -1


def flatten(value: Sequence) -> tuple[list, tuple[int, ...]]:
    """Flatten an arbitrarily-nested, rectangular iterable."""
    arr = []
    shape = []

    depth = 0
    stack = [(depth, value)]

    while stack:
        depth, elem = stack.pop(0)

        if isinstance(elem, (str, bytes, bytearray, memoryview)):
            raise TypeError(f"Got an invalid element of type `{type(elem).__name__}`")

        try:
            # If `elem` is a sequence, then it should be possible
            # to add its elements to the stack for later processing.
            stack.extend((depth + 1, x) for x in elem)
        except TypeError:
            # Since `elem` doesn't seem to be a sequence, we must have
            # a leaf value that we need to add to our resulting array.
            if depth != len(shape):
                raise ValueError("Ragged array: scalar found before deepest level.") from None

            arr.append(elem)
        else:
            dim = len(elem)
            if depth == len(shape):
                # First sequence seen at this depth, record its length.
                shape.append(dim)
            elif shape[depth] != dim:
                # Later sequences must have the same length.
                raise ValueError(f"Ragged array: expected length {shape[depth]} at depth {depth}, got {dim}.") from None

    return (arr, tuple(shape))


# ----------------------
# built-in types


# What the Python-scope operators resolved to so far, by operator name and
# operand types: a function that takes the operands in the operator's order
# and returns the result. When a built-in takes both operands as they are,
# it's the built-in's own caller, see `BuiltinCallDesc.invoke`.
_unary_builtin_cache: dict[tuple, Callable[[Sequence], Any]] = {}
_binary_builtin_cache: dict[tuple, Callable[[Sequence], Any]] = {}
_rbinary_builtin_cache: dict[tuple, Callable[[Sequence], Any]] = {}


def _resolve_unary_op(key, self):
    """Return the function that applies a unary operator to values of this type, and remember it."""
    name, t = key
    op = getattr(warp, name)
    try:
        # Standard operation on the whole type.
        apply = op.get_builtin(self).invoke
    except RuntimeError:
        # Component-wise operation.
        invoke = op.get_builtin(self[0]).invoke

        def apply(operands):
            return t(*(invoke((a,)) for a in operands[0]))

    _unary_builtin_cache[key] = apply
    return apply


def _resolve_binary_op(key, self, x, cw=True):
    """Return the function that applies a binary operator to operands of these types, and remember it."""
    name, t, _ = key
    op = getattr(warp, name)
    try:
        # Standard operation on the whole type.
        apply = op.get_builtin(self, x).invoke
    except RuntimeError:
        if is_scalar(x):
            # Broadcasting operation with a scalar value.
            invoke = op.get_builtin(self[0], x).invoke

            def apply(operands):
                value, scalar = operands
                return t(*(invoke((a, scalar)) for a in value))

        elif cw and types_equal(x, t):
            # Component-wise operation.
            invoke = op.get_builtin(self[0], x[0]).invoke

            def apply(operands):
                return t(*(invoke(pair) for pair in zip(*operands, strict=True)))

        else:
            raise

    _binary_builtin_cache[key] = apply
    return apply


def _resolve_rbinary_op(key, self, x, cw=True):
    """Return the function that applies a reflected binary operator to operands of these types, and remember it."""
    name, t, _ = key
    op = getattr(warp, name)
    try:
        # Standard operation on the whole type.
        apply = op.get_builtin(x, self).invoke
    except RuntimeError:
        if is_scalar(x):
            # Broadcasting operation with a scalar value.
            invoke = op.get_builtin(x, self[0]).invoke

            def apply(operands):
                scalar, value = operands
                return t(*(invoke((scalar, a)) for a in value))

        elif cw and types_equal(x, t):
            # Component-wise operation.
            invoke = op.get_builtin(x[0], self[0]).invoke

            def apply(operands):
                return t(*(invoke(pair) for pair in zip(*operands, strict=True)))

        else:
            raise

    _rbinary_builtin_cache[key] = apply
    return apply


@functools.cache
def vector(length, dtype):
    """Create a vector type with the given length and data type."""
    # canonicalize dtype
    if dtype is int:
        dtype = int32
    elif dtype is float:
        dtype = float32
    elif dtype is builtins.bool:
        dtype = bool

    # A component name is one of the first `length` letters of "xyzw", the same
    # names `Adjoint.vector_component_index` accepts inside a kernel.
    component_indices = {} if length is Any else {c: i for i, c in enumerate("xyzw"[:length])}

    # `__init__()` reads these, and the constants defined after the class, as
    # closure variables, which are cheaper than attribute lookups on `self`.
    is_bit_converted = _is_bit_converted_float(dtype)
    # The native function that converts a value to the bits that float16 or
    # bfloat16 stores, or `None` for the other scalar types.
    import_bits = None
    if is_bit_converted:

        def import_bits(value):
            # The native library isn't loaded yet when the built-in types are
            # created, so the first call replaces this with its function.
            nonlocal import_bits
            import_bits = _resolve_bits_importer(dtype)
            return import_bits(value)

    class vec_t(ctypes.Array):
        # ctypes.Array data for length, shape and c type:
        _length_ = 0 if length is Any else length
        _shape_ = (_length_,)

        if dtype is bool:
            _type_ = ctypes.c_bool
        elif dtype in (Scalar, Float):
            _type_ = ctypes.c_float
        elif dtype is Int:
            _type_ = ctypes.c_int
        else:
            _type_ = dtype._type_

        # warp scalar type:
        _wp_scalar_type_ = dtype
        _wp_type_params_ = (length, dtype)
        _wp_type_args_: ClassVar[dict[str, Any]] = {"length": length, "dtype": dtype}
        _wp_generic_type_str_ = "vec_t"
        _wp_generic_type_hint_ = Vector
        _wp_constructor_ = "vector"

        def __init_subclass__(cls, **kwargs):
            nonlocal storage_np_dtype, bool_bytes
            super().__init_subclass__(**kwargs)
            if cls._type_ is not vec_t._type_:
                # A subclass that stores other ctypes values, such as doubles
                # in a float32 vector, can't take the bytes of a NumPy array,
                # nor a bool's bytes mapped to 0 and 1. It's rare enough to turn
                # these byte copies off for every class with these type
                # parameters, which keeps a check per call out of `__init__()`.
                storage_np_dtype = None
                bool_bytes = None

        # special handling for float16/bfloat16 type: in this case, data is stored
        # as uint16 but it's actually 16-bit floating-point
        # data. This means we need to convert each of the arguments
        # to uint16s containing 16-bit float bits before storing them in
        # the array:
        if _wp_scalar_type_ is float16:
            scalar_import = float_to_half_bits
            scalar_export = half_bits_to_float
        elif _wp_scalar_type_ is bfloat16:
            scalar_import = float_to_bfloat16_bits
            scalar_export = bfloat16_bits_to_float
        else:

            def scalar_import(x):
                return x

            def scalar_export(x):
                return x

        _wp_is_bit_converted_ = _is_bit_converted_float(_wp_scalar_type_)

        # NumPy reads composite values through the buffer that they export, which would
        # otherwise hold the stored bits of float16 and bfloat16 values.
        if _wp_is_bit_converted_ and _NUMPY_READS_BIT_CONVERTED_FLOATS:
            if _wp_scalar_type_ is float16:
                __buffer__ = _export_float16_composite_buffer
            else:
                __buffer__ = _refuse_bfloat16_composite_buffer
                __array__ = _read_bfloat16_composite_array

        def __init__(self, *args):
            # Each branch writes the storage in as few calls as it can. The
            # checks on exact types are shortcuts: they only pick out inputs
            # that the checks after them would handle the same way.
            num_args = len(args)
            if num_args == 0:
                # `__new__()` already zeroed the storage.
                return

            if num_args == 1:
                arg = args[0]
                arg_type = type(arg)
                if arg_type is type(self):
                    if copies_bytes:
                        # Copy constructor: both have the same storage layout.
                        _array_buffer(self, 0).cast("B")[:] = _array_buffer(arg, 0).cast("B")
                        return

                    if bool_bytes is not None:
                        # The same for a bool, storing each true value as 1.
                        _array_buffer(self, 0).cast("B")[:] = _array_buffer(arg, 0).tobytes().translate(bool_bytes)
                        return

                if arg_type is float or arg_type is int:
                    # Set all elements to the same value.
                    if is_bit_converted:
                        arg = import_bits(arg)
                    _array_setitem(self, all_components, (arg,) * n_components)
                    return

                if arg_type is tuple or arg_type is list:
                    num_args = len(arg)
                    if num_args == n_components > 1:
                        # Sequence of scalars, e.g. (1, 2, 3).
                        if is_bit_converted:
                            arg = tuple(map(import_bits, arg))
                        _array_setitem(self, all_components, arg)
                        return

                    if num_args == 1:
                        self.__init__(*arg)
                        return

                    # Any other length is handled below, as if the items had
                    # been given as separate arguments.
                    args = arg
                elif arg_type is _ndarray:
                    if arg.shape == storage_shape and _store_numpy_values(
                        self, arg, dtype, storage_np_dtype, import_bits, all_components
                    ):
                        return

                    self.__init__(*arg)
                    return
                else:
                    arg_hint = getattr(arg_type, "_wp_generic_type_hint_", None)
                    if (
                        arg_hint is not None
                        and getattr(arg_type, "_shape_", None) == storage_shape
                        and _store_composite_values(
                            self, arg, arg_type, arg_hint, dtype, bool_bytes, import_bits, all_components, True
                        )
                    ):
                        # A vector, quaternion, or transformation with as many
                        # components.
                        return

                    if hasattr(arg, "__len__"):
                        # try to copy from expanded sequence, e.g. (1, 2, 3)
                        self.__init__(*arg)
                    else:
                        # Set all elements to the same value.
                        if is_bit_converted:
                            arg = import_bits(arg)
                        _array_setitem(self, all_components, (arg,) * n_components)
                    return

            if num_args == n_components:
                # Set all scalar elements.
                if is_bit_converted:
                    args = tuple(map(import_bits, args))
                _array_setitem(self, all_components, args)
            elif num_args != 0:
                # An empty sequence leaves the storage zeroed.
                raise ValueError(
                    f"Invalid number of arguments in vector constructor, expected {n_components} elements, got {num_args}"
                )

        def __getitem__(self, key):
            if isinstance(key, int):
                if warp.config.legacy_scalar_return_types:
                    # Pre-1.12 behavior: return a Python built-in scalar for every dtype.
                    return vec_t.scalar_export(super().__getitem__(key))

                value = vec_t.scalar_export(super().__getitem__(key))
                if dtype in native_scalar_types:
                    return value
                return self._wp_scalar_type_(value)
            elif isinstance(key, slice):
                if self._wp_is_bit_converted_:
                    values = tuple(vec_t.scalar_export(x) for x in super().__getitem__(key))
                else:
                    values = super().__getitem__(key)
                return vector(len(values), self._wp_scalar_type_)(*values)
            else:
                raise KeyError(f"Invalid key {key}, expected int or slice")

        def __setitem__(self, key, value):
            if isinstance(key, int):
                try:
                    return super().__setitem__(key, vec_t.scalar_import(value))
                except (TypeError, ctypes.ArgumentError):
                    raise TypeError(
                        f"Expected to assign a `{self._wp_scalar_type_.__name__}` value "
                        f"but got `{type(value).__name__}` instead"
                    ) from None
            elif isinstance(key, slice):
                indices = None
                if is_scalar(value):
                    indices = range(*key.indices(self._length_))
                    for idx in indices:
                        super().__setitem__(idx, vec_t.scalar_import(value))

                    return

                try:
                    iter(value)
                except TypeError:
                    raise TypeError(
                        f"Expected to assign a slice from a sequence of values but got `{type(value).__name__}` instead"
                    ) from None

                if self._wp_is_bit_converted_:
                    converted = []
                    try:
                        for x in value:
                            converted.append(vec_t.scalar_import(x))
                    except (TypeError, ctypes.ArgumentError):
                        raise TypeError(
                            f"Expected to assign a slice from a sequence of `{self._wp_scalar_type_.__name__}` values "
                            f"but got `{type(x).__name__}` instead"
                        ) from None

                    value = converted

                try:
                    return super().__setitem__(key, value)
                except TypeError:
                    # ctypes.Array doesn't accept this sequence type (e.g. torch tensors),
                    # fall back to element-by-element assignment
                    if indices is None:
                        indices = range(*key.indices(self._length_))

                    for idx, x in zip(indices, value, strict=True):
                        try:
                            super().__setitem__(idx, self._type_(x))
                        except TypeError:
                            raise TypeError(
                                f"Expected to assign a slice from a sequence of `{self._wp_scalar_type_.__name__}` values "
                                f"but got `{type(x).__name__}` instead"
                            ) from None
            else:
                raise KeyError(f"Invalid key {key}, expected int or slice")

        def __getattr__(self, name):
            idx = component_indices.get(name)
            if idx is not None:
                return self.__getitem__(idx)

            return self.__getattribute__(name)

        def __setattr__(self, name, value):
            idx = component_indices.get(name)
            if idx is not None:
                return self.__setitem__(idx, value)

            # A name spelled entirely from component letters asks for a
            # component, so storing it as an attribute would shadow the vector
            # without touching it. Names outside that alphabet stay assignable.
            if name and not name.strip("xyzw"):
                raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

            return super().__setattr__(name, value)

        def __add__(self, y):
            key = ("add", vec_t, type(y))
            apply = _binary_builtin_cache.get(key) or _resolve_binary_op(key, self, y)
            return apply((self, y))

        def __radd__(self, y):
            key = ("add", vec_t, type(y))
            apply = _rbinary_builtin_cache.get(key) or _resolve_rbinary_op(key, self, y)
            return apply((y, self))

        def __sub__(self, y):
            key = ("sub", vec_t, type(y))
            apply = _binary_builtin_cache.get(key) or _resolve_binary_op(key, self, y)
            return apply((self, y))

        def __rsub__(self, y):
            key = ("sub", vec_t, type(y))
            apply = _rbinary_builtin_cache.get(key) or _resolve_rbinary_op(key, self, y)
            return apply((y, self))

        def __mul__(self, y):
            key = ("mul", vec_t, type(y))
            apply = _binary_builtin_cache.get(key) or _resolve_binary_op(key, self, y, cw=False)
            return apply((self, y))

        def __rmul__(self, x):
            key = ("mul", vec_t, type(x))
            apply = _rbinary_builtin_cache.get(key) or _resolve_rbinary_op(key, self, x, cw=False)
            return apply((x, self))

        def __truediv__(self, y):
            key = ("div", vec_t, type(y))
            apply = _binary_builtin_cache.get(key) or _resolve_binary_op(key, self, y, cw=False)
            return apply((self, y))

        def __rtruediv__(self, x):
            key = ("div", vec_t, type(x))
            apply = _rbinary_builtin_cache.get(key) or _resolve_rbinary_op(key, self, x, cw=False)
            return apply((x, self))

        def __mod__(self, x):
            key = ("mod", vec_t, type(x))
            apply = _binary_builtin_cache.get(key) or _resolve_binary_op(key, self, x)
            return apply((self, x))

        def __rmod__(self, x):
            key = ("mod", vec_t, type(x))
            apply = _rbinary_builtin_cache.get(key) or _resolve_rbinary_op(key, self, x)
            return apply((x, self))

        def __pos__(self):
            key = ("pos", vec_t)
            apply = _unary_builtin_cache.get(key) or _resolve_unary_op(key, self)
            return apply((self,))

        def __neg__(self):
            key = ("neg", vec_t)
            apply = _unary_builtin_cache.get(key) or _resolve_unary_op(key, self)
            return apply((self,))

        def __str__(self):
            return f"[{', '.join(map(str, self))}]"

        def __repr__(self):
            return f"{type_repr(type(self))}([{', '.join(map(repr, self))}])"

        def __eq__(self, other):
            if self._length_ != safe_len(other):
                return False
            for i in range(self._length_):
                if self[i] != other[i]:
                    return False
            return True

        @classmethod
        def from_ptr(cls, ptr):
            if ptr:
                # create a new vector instance and initialize the contents from the binary data
                # this skips float16/bfloat16 conversions, assuming that data is already encoded as uint16
                value = cls()
                ctypes.memmove(ctypes.byref(value), ptr, ctypes.sizeof(cls._type_) * cls._length_)
                return value
            else:
                raise RuntimeError("NULL pointer exception")

    n_components = vec_t._length_
    all_components = slice(0, n_components)
    storage_shape = vec_t._shape_
    storage_np_dtype = _composite_storage_np_dtype(dtype, vec_t._type_)
    # Whether a value's bytes can be copied as they are. A bool can be stored as
    # any nonzero byte, such as by NumPy, but kernels only read 1 as true.
    copies_bytes = dtype is not bool
    # The table that maps a bool's bytes to 0 and 1 when copying them.
    bool_bytes = _BOOL_BYTES if dtype is bool else None

    return vec_t


@functools.cache
def matrix(shape, dtype):
    """Create a matrix type with the given shape and data type."""
    if len(shape) != 2:
        dimension_label = "dimension" if len(shape) == 1 else "dimensions"
        raise ValueError(
            f"Matrix shape must have exactly two dimensions, got {len(shape)} {dimension_label} in shape {shape!r}"
        )

    # canonicalize dtype
    if dtype is int:
        dtype = int32
    elif dtype is float:
        dtype = float32
    elif dtype is builtins.bool:
        dtype = bool

    # `__init__()` reads these, and the constants defined after the class, as
    # closure variables, which are cheaper than attribute lookups on `self`.
    is_bit_converted = _is_bit_converted_float(dtype)
    # The native function that converts a value to the bits that float16 or
    # bfloat16 stores, or `None` for the other scalar types.
    import_bits = None
    if is_bit_converted:

        def import_bits(value):
            # The native library isn't loaded yet when the built-in types are
            # created, so the first call replaces this with its function.
            nonlocal import_bits
            import_bits = _resolve_bits_importer(dtype)
            return import_bits(value)

    class mat_t(ctypes.Array):
        _length_ = 0 if shape[0] is Any or shape[1] is Any else shape[0] * shape[1]
        _shape_ = (0, 0) if _length_ == 0 else shape

        if dtype is bool:
            _type_ = ctypes.c_bool
        elif dtype in (Scalar, Float):
            _type_ = ctypes.c_float
        elif dtype is Int:
            _type_ = ctypes.c_int
        else:
            _type_ = dtype._type_

        # warp scalar type:
        # used in type checking and when writing out c++ code for constructors:
        _wp_scalar_type_ = dtype
        _wp_type_params_ = (shape[0], shape[1], dtype)
        _wp_type_args_: ClassVar[dict[str, Any]] = {"shape": (shape[0], shape[1]), "dtype": dtype}
        _wp_generic_type_str_ = "mat_t"
        _wp_generic_type_hint_ = Matrix
        _wp_constructor_ = "matrix"

        def __init_subclass__(cls, **kwargs):
            nonlocal storage_np_dtype, bool_bytes
            super().__init_subclass__(**kwargs)
            if cls._type_ is not mat_t._type_:
                # See `vector()`.
                storage_np_dtype = None
                bool_bytes = None

        _wp_row_type_ = vector(0 if shape[1] is Any else shape[1], dtype)
        _wp_col_type_ = vector(0 if shape[0] is Any else shape[0], dtype)

        # special handling for float16/bfloat16 type: in this case, data is stored
        # as uint16 but it's actually 16-bit floating-point
        # data. This means we need to convert each of the arguments
        # to uint16s containing 16-bit float bits before storing them in
        # the array:
        if _wp_scalar_type_ is float16:
            scalar_import = float_to_half_bits
            scalar_export = half_bits_to_float
        elif _wp_scalar_type_ is bfloat16:
            scalar_import = float_to_bfloat16_bits
            scalar_export = bfloat16_bits_to_float
        else:

            def scalar_import(x):
                return x

            def scalar_export(x):
                return x

        _wp_is_bit_converted_ = _is_bit_converted_float(_wp_scalar_type_)

        # NumPy reads composite values through the buffer that they export, which would
        # otherwise hold the stored bits of float16 and bfloat16 values.
        if _wp_is_bit_converted_ and _NUMPY_READS_BIT_CONVERTED_FLOATS:
            if _wp_scalar_type_ is float16:
                __buffer__ = _export_float16_composite_buffer
            else:
                __buffer__ = _refuse_bfloat16_composite_buffer
                __array__ = _read_bfloat16_composite_array

        def __init__(self, *args):
            # Each branch writes the storage in as few calls as it can. The
            # checks on exact types are shortcuts: they only pick out inputs
            # that the checks after them would handle the same way.
            num_args = len(args)
            if num_args == 0:
                # `__new__()` already zeroed the storage.
                return

            if num_args == 1:
                arg = args[0]
                arg_type = type(arg)
                if arg_type is type(self):
                    if copies_bytes:
                        # Copy constructor: both have the same storage layout.
                        _array_buffer(self, 0).cast("B")[:] = _array_buffer(arg, 0).cast("B")
                        return

                    if bool_bytes is not None:
                        # The same for a bool, storing each true value as 1.
                        _array_buffer(self, 0).cast("B")[:] = _array_buffer(arg, 0).tobytes().translate(bool_bytes)
                        return

                if arg_type is float or arg_type is int:
                    # Set all elements to the same value.
                    if is_bit_converted:
                        arg = import_bits(arg)
                    _array_setitem(self, all_components, (arg,) * n_components)
                    return

                if arg_type is tuple or arg_type is list:
                    num_args = len(arg)
                    if num_args == n_components > 1:
                        # Flat sequence of scalars, e.g. [1, 0, 0, 1].
                        if is_bit_converted:
                            arg = tuple(map(import_bits, arg))
                        _array_setitem(self, all_components, arg)
                        return

                    if num_args == 1:
                        self.__init__(*arg)
                        return

                    # Any other length is handled below, as if the items had
                    # been given as separate arguments.
                    args = arg
                elif arg_type is _ndarray:
                    arg_shape = arg.shape
                    if (
                        (rows_convert_alike and arg_shape == storage_shape) or arg_shape == flat_shape
                    ) and _store_numpy_values(self, arg, dtype, storage_np_dtype, import_bits, all_components):
                        return

                    self.__init__(*arg)
                    return
                else:
                    arg_hint = getattr(arg_type, "_wp_generic_type_hint_", None)
                    if arg_hint is not None:
                        # A vector, matrix, quaternion, or transformation.
                        if getattr(arg_type, "_shape_", None) == storage_shape and _store_composite_values(
                            self,
                            arg,
                            arg_type,
                            arg_hint,
                            dtype,
                            bool_bytes,
                            import_bits,
                            all_components,
                            rows_convert_alike,
                        ):
                            return

                        self_type = type(self)
                        if arg_hint is self_type._wp_generic_type_hint_ and type_generic_equal(arg, self):
                            # Same type parameters under another name, such as
                            # `wp.handle` and `wp.uint64`, in a single column
                            # of several rows, which isn't converted above.
                            if copies_bytes and arg_type._type_ is self_type._type_:
                                _array_buffer(self, 0).cast("B")[:] = _array_buffer(arg, 0).cast("B")
                            else:
                                # A bool, or a subclass that stores other ctypes
                                # values.
                                _array_setitem(self, all_components, _array_getitem(arg, all_components))
                            return

                    if hasattr(arg, "__len__"):
                        # try to copy from expanded sequence, e.g. [[1, 0], [0, 1]]
                        self.__init__(*arg)
                    else:
                        # Set all elements to the same value.
                        if is_bit_converted:
                            arg = import_bits(arg)
                        _array_setitem(self, all_components, (arg,) * n_components)
                    return

            if num_args == n_components:
                # Set all scalar elements.
                if is_bit_converted:
                    args = tuple(map(import_bits, args))
                _array_setitem(self, all_components, args)
            elif num_args == n_rows:
                for row in args:
                    row_type = type(row)
                    if (row_type is not tuple and row_type is not list) or len(row) != n_cols:
                        break
                else:
                    # Rows of scalars: set all the elements at once.
                    values = _chain_rows(args)
                    if is_bit_converted:
                        values = map(import_bits, values)
                    _array_setitem(self, all_components, tuple(values))
                    return

                for row in args:
                    if type_is_vector(row):
                        # row vectors
                        raise TypeError(
                            "Passing vectors to `wp.matrix()` isn't supported, use `wp.matrix_from_rows()` or `wp.matrix_from_cols()` instead."
                        )

                for i, row in enumerate(args):
                    if not hasattr(row, "__len__") or len(row) != n_cols:
                        raise TypeError(
                            f"Invalid argument in matrix constructor, expected row of length {n_cols}, got {row}"
                        )
                    offset = i * n_cols
                    if is_bit_converted:
                        # Only after the length check, which works before
                        # `wp.init()`.
                        for j in range(n_cols):
                            _array_setitem(self, offset + j, import_bits(row[j]))
                        continue
                    try:
                        _array_setitem(self, slice(offset, offset + n_cols), row)
                    except (TypeError, ValueError):
                        # ctypes doesn't take every indexable object as a sequence,
                        # such as a `dict` or a Torch tensor. Read `row[j]` instead,
                        # which also raises the same error as before for an invalid
                        # component.
                        for j in range(n_cols):
                            _array_setitem(self, offset + j, row[j])
            elif num_args != 0:
                # An empty sequence leaves the storage zeroed.
                raise ValueError(
                    f"Invalid number of arguments in matrix constructor, expected {n_components} elements, got {num_args}"
                )

        def __len__(self):
            return self._shape_[0]

        def __add__(self, y):
            key = ("add", mat_t, type(y))
            apply = _binary_builtin_cache.get(key) or _resolve_binary_op(key, self, y)
            return apply((self, y))

        def __radd__(self, y):
            key = ("add", mat_t, type(y))
            apply = _rbinary_builtin_cache.get(key) or _resolve_rbinary_op(key, self, y)
            return apply((y, self))

        def __sub__(self, y):
            key = ("sub", mat_t, type(y))
            apply = _binary_builtin_cache.get(key) or _resolve_binary_op(key, self, y)
            return apply((self, y))

        def __rsub__(self, y):
            key = ("sub", mat_t, type(y))
            apply = _rbinary_builtin_cache.get(key) or _resolve_rbinary_op(key, self, y)
            return apply((y, self))

        def __mul__(self, y):
            key = ("mul", mat_t, type(y))
            apply = _binary_builtin_cache.get(key) or _resolve_binary_op(key, self, y, cw=False)
            return apply((self, y))

        def __rmul__(self, x):
            key = ("mul", mat_t, type(x))
            apply = _rbinary_builtin_cache.get(key) or _resolve_rbinary_op(key, self, x, cw=False)
            return apply((x, self))

        def __matmul__(self, y):
            return warp.mul(self, y)

        def __rmatmul__(self, x):
            return warp.mul(x, self)

        def __truediv__(self, y):
            key = ("div", mat_t, type(y))
            apply = _binary_builtin_cache.get(key) or _resolve_binary_op(key, self, y, cw=False)
            return apply((self, y))

        def __rtruediv__(self, x):
            key = ("div", mat_t, type(x))
            apply = _rbinary_builtin_cache.get(key) or _resolve_rbinary_op(key, self, x, cw=False)
            return apply((x, self))

        def __mod__(self, x):
            key = ("mod", mat_t, type(x))
            apply = _binary_builtin_cache.get(key) or _resolve_binary_op(key, self, x)
            return apply((self, x))

        def __rmod__(self, x):
            key = ("mod", mat_t, type(x))
            apply = _rbinary_builtin_cache.get(key) or _resolve_rbinary_op(key, self, x)
            return apply((x, self))

        def __pos__(self):
            key = ("pos", mat_t)
            apply = _unary_builtin_cache.get(key) or _resolve_unary_op(key, self)
            return apply((self,))

        def __neg__(self):
            key = ("neg", mat_t)
            apply = _unary_builtin_cache.get(key) or _resolve_unary_op(key, self)
            return apply((self,))

        def __str__(self):
            row_str = []
            for r in range(self._shape_[0]):
                row_val = self.get_row(r)
                row_str.append(f"[{', '.join(map(str, row_val))}]")

            return "[" + ",\n ".join(row_str) + "]"

        def __eq__(self, other):
            if self._shape_[0] != safe_len(other):
                return False
            for i in range(self._shape_[0]):
                if self._shape_[1] != safe_len(other[i]):
                    return False
                for j in range(self._shape_[1]):
                    if self[i][j] != other[i][j]:
                        return False
            return True

        def get_row(self, r):
            """Return row ``r`` of the matrix as a new vector.

            Args:
                r: Zero-based row index in the range ``-rows <= r < rows``, where ``rows`` is the number of matrix rows.
                    Negative values count from the end, so ``-1`` is the last row.

            Returns:
                A vector with one component per matrix column and the matrix's scalar type.

            Raises:
                IndexError: If ``r`` is out of range.
            """
            if r < -self._shape_[0] or r >= self._shape_[0]:
                raise IndexError("Invalid row index")
            if r < 0:
                r += self._shape_[0]
            row_start = r * self._shape_[1]
            row_end = row_start + self._shape_[1]
            row_data = super().__getitem__(slice(row_start, row_end))
            if self._wp_is_bit_converted_:
                return self._wp_row_type_(*[mat_t.scalar_export(x) for x in row_data])
            else:
                return self._wp_row_type_(row_data)

        def get_col(self, c):
            """Return column ``c`` of the matrix as a new vector.

            Args:
                c: Zero-based column index in the range ``-cols <= c < cols``, where ``cols`` is the number of matrix
                    columns. Negative values count from the end, so ``-1`` is the last column.

            Returns:
                A vector with one component per matrix row and the matrix's scalar type.

            Raises:
                IndexError: If ``c`` is out of range.
            """
            if c < -self._shape_[1] or c >= self._shape_[1]:
                raise IndexError("Invalid column index")
            if c < 0:
                c += self._shape_[1]
            col_start = c
            col_end = col_start + self._shape_[0] * self._shape_[1]
            col_step = self._shape_[1]
            col_data = super().__getitem__(slice(col_start, col_end, col_step))
            if self._wp_is_bit_converted_:
                return self._wp_col_type_(*[mat_t.scalar_export(x) for x in col_data])
            else:
                return self._wp_col_type_(col_data)

        def set_row(self, r, v):
            """Set row ``r`` of the matrix to ``v`` in place.

            Args:
                r: Zero-based row index in the range ``-rows <= r < rows``, where ``rows`` is the number of matrix rows.
                    Negative values count from the end, so ``-1`` is the last row.
                v: Scalar to assign to every element of the row, or a sequence with one value per matrix column,
                    such as a vector, list, or tuple. Values must be compatible with the matrix's scalar type.
                    Currently, integer matrices require integer values.

            Raises:
                IndexError: If ``r`` is out of range.
            """
            if r < -self._shape_[0] or r >= self._shape_[0]:
                raise IndexError("Invalid row index")
            if r < 0:
                r += self._shape_[0]

            row_start = r * self._shape_[1]
            row_end = row_start + self._shape_[1]

            if is_scalar(v):
                for i in range(row_start, row_end):
                    super().__setitem__(i, mat_t.scalar_import(v))

                return

            try:
                iter(v)
            except TypeError:
                raise TypeError(
                    f"Expected to assign a slice from a sequence of values but got `{type(v).__name__}` instead"
                ) from None

            if self._wp_is_bit_converted_:
                converted = []
                try:
                    for x in v:
                        converted.append(mat_t.scalar_import(x))
                except (TypeError, ctypes.ArgumentError):
                    raise TypeError(
                        f"Expected to assign a slice from a sequence of `{self._wp_scalar_type_.__name__}` values "
                        f"but got `{type(x).__name__}` instead"
                    ) from None

                v = converted
            super().__setitem__(slice(row_start, row_end), v)

        def set_col(self, c, v):
            """Set column ``c`` of the matrix to ``v`` in place.

            Args:
                c: Zero-based column index in the range ``-cols <= c < cols``, where ``cols`` is the number of matrix
                    columns. Negative values count from the end, so ``-1`` is the last column.
                v: Scalar to assign to every element of the column, or a sequence with one value per matrix row,
                    such as a vector, list, or tuple. Values must be compatible with the matrix's scalar type.
                    Currently, integer matrices require integer values.

            Raises:
                IndexError: If ``c`` is out of range.
            """
            if c < -self._shape_[1] or c >= self._shape_[1]:
                raise IndexError("Invalid col index")
            if c < 0:
                c += self._shape_[1]

            col_start = c
            col_end = col_start + self._shape_[0] * self._shape_[1]
            col_step = self._shape_[1]

            if is_scalar(v):
                for i in range(col_start, col_end, col_step):
                    super().__setitem__(i, mat_t.scalar_import(v))

                return

            try:
                iter(v)
            except TypeError:
                raise TypeError(
                    f"Expected to assign a slice from a sequence of values but got `{type(v).__name__}` instead"
                ) from None

            if self._wp_is_bit_converted_:
                converted = []
                try:
                    for x in v:
                        converted.append(mat_t.scalar_import(x))
                except (TypeError, ctypes.ArgumentError):
                    raise TypeError(
                        f"Expected to assign a slice from a sequence of `{self._wp_scalar_type_.__name__}` values "
                        f"but got `{type(x).__name__}` instead"
                    ) from None

                v = converted
            super().__setitem__(slice(col_start, col_end, col_step), v)

        def __getitem__(self, key):
            if isinstance(key, tuple):
                # element indexing m[i,j]
                if len(key) != 2:
                    raise KeyError(f"Invalid key, expected one or two indices, got {len(key)}")

                # Count how many dimensions the output value will have.
                ndim = sum(1 for x in key if isinstance(x, slice))

                if ndim == 0:
                    row = key[0] + self._shape_[0] if key[0] < 0 else key[0]
                    col = key[1] + self._shape_[1] if key[1] < 0 else key[1]

                    if warp.config.legacy_scalar_return_types:
                        # Pre-1.12 behavior: return a Python built-in scalar for every dtype.
                        return mat_t.scalar_export(super().__getitem__(row * self._shape_[1] + col))

                    value = mat_t.scalar_export(super().__getitem__(row * self._shape_[1] + col))
                    if dtype in native_scalar_types:
                        return value
                    return self._wp_scalar_type_(value)

                if ndim == 1:
                    if isinstance(key[1], slice):
                        # Row vector.
                        cols = range(*key[1].indices(self._shape_[0]))
                        row_vec = self.get_row(key[0])
                        values = tuple(row_vec[x] for x in cols)
                        return vector(len(values), self._wp_scalar_type_)(*values)
                    else:
                        # Column vector.
                        rows = range(*key[0].indices(self._shape_[1]))
                        col_vec = self.get_col(key[1])
                        values = tuple(col_vec[x] for x in rows)
                        return vector(len(values), self._wp_scalar_type_)(*values)

                rows = range(*key[0].indices(self._shape_[1]))
                cols = range(*key[1].indices(self._shape_[0]))
                row_vecs = tuple(self.get_row(i) for i in rows)
                values = tuple(x[j] for x in row_vecs for j in cols)
                shape = (len(rows), len(cols))
                return matrix(shape, self._wp_scalar_type_)(*values)
            elif isinstance(key, int):
                # row vector indexing m[r]
                return self.get_row(key)
            elif isinstance(key, slice):
                indices = range(*key.indices(self._shape_[0]))
                row_vecs = tuple(self.get_row(x) for x in indices)
                if not row_vecs:
                    shape = (0, self._shape_[1])
                    return matrix(shape, self._wp_scalar_type_)()

                return matrix_from_rows(*row_vecs)
            else:
                raise KeyError(f"Invalid key {key}, expected int or pair of ints")

        def __setitem__(self, key, value):
            if isinstance(key, tuple):
                # element indexing m[i,j] = x
                if len(key) != 2:
                    raise KeyError(f"Invalid key, expected one or two indices, got {len(key)}")

                # Count how many dimensions the output value is expected to have.
                ndim = sum(1 for x in key if isinstance(x, slice))

                if ndim == 0:
                    try:
                        _, v_shape = flatten(value)
                    except TypeError:
                        raise TypeError(
                            f"Expected to assign a `{type_repr(self._wp_scalar_type_)}` value but got `{type(value).__name__}` instead"
                        ) from None

                    if v_shape:
                        raise RuntimeError(
                            f"The provided value is expected to be a scalar but got an object of shape {v_shape} instead"
                        )

                    row = key[0] + self._shape_[0] if key[0] < 0 else key[0]
                    col = key[1] + self._shape_[1] if key[1] < 0 else key[1]
                    idx = row * self._shape_[1] + col
                    super().__setitem__(idx, mat_t.scalar_import(value))
                    return

                if ndim == 1:
                    _, v_shape = flatten(value)

                    if v_shape and len(v_shape) != 1:
                        raise RuntimeError(
                            f"The provided value is expected to be a 1D vector but got an object of shape {v_shape} instead"
                        )

                    if isinstance(key[1], slice):
                        # Row vector.
                        cols = range(*key[1].indices(self._shape_[0]))
                        if v_shape and v_shape[0] != len(cols):
                            raise RuntimeError(
                                f"The length of the provided vector ({v_shape[0]}) isn't compatible with the given slice (expected {len(cols)})"
                            )

                        row = key[0] + self._shape_[0] if key[0] < 0 else key[0]
                        for i, col in enumerate(cols):
                            idx = row * self._shape_[1] + col
                            super().__setitem__(idx, mat_t.scalar_import(value[i] if v_shape else value))

                        return
                    else:
                        # Column vector.
                        rows = range(*key[0].indices(self._shape_[1]))
                        if v_shape and v_shape[0] != len(rows):
                            raise RuntimeError(
                                f"The length of the provided vector ({v_shape[0]}) isn't compatible with the given slice (expected {len(rows)})"
                            )

                        col = key[1] + self._shape_[1] if key[1] < 0 else key[1]
                        for i, row in enumerate(rows):
                            idx = row * self._shape_[1] + col
                            super().__setitem__(idx, mat_t.scalar_import(value[i] if v_shape else value))

                        return

                _, v_shape = flatten(value)

                if v_shape and len(v_shape) != 2:
                    raise RuntimeError(
                        f"The provided value is expected to be a 2D matrix but got an object of shape {v_shape} instead"
                    )

                rows = range(*key[0].indices(self._shape_[1]))
                cols = range(*key[1].indices(self._shape_[0]))

                if v_shape and v_shape != (len(rows), len(cols)):
                    raise RuntimeError(
                        f"The shape of the provided matrix ({v_shape}) isn't compatible with the given slice (expected ({len(rows)}, {len(cols)}))"
                    )

                for i, row in enumerate(rows):
                    for j, col in enumerate(cols):
                        idx = row * self._shape_[1] + col
                        super().__setitem__(idx, mat_t.scalar_import(value[i, j] if v_shape else value))
            elif isinstance(key, int):
                # row vector indexing m[r] = v
                return self.set_row(key, value)
            elif isinstance(key, slice):
                v_arr, v_shape = flatten(value)
                indices = range(*key.indices(self._shape_[0]))

                if v_shape and (len(v_shape) != 2 or v_shape[0] != len(indices) or v_shape[1] != self._shape_[1]):
                    raise RuntimeError(
                        f"The shape of the provided matrix ({v_shape}) isn't compatible with the given slice (expected ({len(indices)}, {self._shape_[1]}))"
                    )

                for i, row in enumerate(indices):
                    offset = i * self._shape_[1]
                    self.set_row(
                        row, v_arr[offset : offset + self._shape_[1]] if v_shape else (value,) * self._shape_[1]
                    )
            else:
                raise KeyError(f"Invalid key {key}, expected int or pair of ints")

        @classmethod
        def from_ptr(cls, ptr):
            if ptr:
                # create a new matrix instance and initialize the contents from the binary data
                # this skips float16/bfloat16 conversions, assuming that data is already encoded as uint16
                value = cls()
                ctypes.memmove(ctypes.byref(value), ptr, ctypes.sizeof(cls._type_) * cls._length_)
                return value
            else:
                raise RuntimeError("NULL pointer exception")

    n_components = mat_t._length_
    n_rows, n_cols = mat_t._shape_
    all_components = slice(0, n_components)
    storage_shape = mat_t._shape_
    flat_shape = (n_components,)
    # Whether unpacking a matrix or a 2D array of this shape gives rows that
    # convert like its components. A single column of several rows doesn't: each
    # row then stands for one component.
    rows_convert_alike = n_cols > 1 or n_rows == 1
    storage_np_dtype = _composite_storage_np_dtype(dtype, mat_t._type_)
    # See `vector()`.
    copies_bytes = dtype is not bool
    bool_bytes = _BOOL_BYTES if dtype is bool else None

    return mat_t


def matrix_from_cols(*args: Sequence[Vector]):
    """Construct a matrix with each vector argument as a column.

    The resulting matrix has dimensions ``(vector_length, num_vectors)``, where
    the i-th column of the matrix contains the elements of the i-th vector argument.

    Args:
        *args: Variable number of vectors to use as matrix columns.
            All vectors must have the same length and dtype.

    Returns:
        A matrix with shape ``(vector_length, num_vectors)``.

    Example:
        .. code-block:: python

            a = wp.vec3f(1.0, 2.0, 3.0)
            b = wp.vec3f(4.0, 5.0, 6.0)
            m = wp.matrix_from_cols(a, b)
            # m is a 3x2 matrix:
            # [[1.0, 4.0],
            #  [2.0, 5.0],
            #  [3.0, 6.0]]

    See Also:
        :func:`matrix_from_rows`
    """
    if not all(is_vector(x) for x in args):
        raise RuntimeError("all arguments are expected to be vectors")

    length = args[0]._length_
    if any(x._length_ != length for x in args):
        raise RuntimeError("all vectors are expected to have the same length")

    dtype = args[0]._wp_scalar_type_
    if any(x._wp_scalar_type_ != dtype for x in args):
        raise RuntimeError("all vectors are expected to have the same dtype")

    row_count = length
    col_count = len(args)
    out = matrix(shape=(row_count, col_count), dtype=dtype)()
    mat_t = type(out)

    for col in range(col_count):
        v = args[col]
        for row in range(row_count):
            idx = col_count * row + col
            value = mat_t.scalar_import(v[row])
            super(mat_t, out).__setitem__(idx, value)

    return out


def matrix_from_rows(*args: Sequence[Vector]):
    """Construct a matrix with each vector argument as a row.

    The resulting matrix has dimensions ``(num_vectors, vector_length)``, where
    the i-th row of the matrix contains the elements of the i-th vector argument.

    Args:
        *args: Variable number of vectors to use as matrix rows.
            All vectors must have the same length and dtype.

    Returns:
        A matrix with shape ``(num_vectors, vector_length)``.

    Example:
        .. code-block:: python

            a = wp.vec3f(1.0, 2.0, 3.0)
            b = wp.vec3f(4.0, 5.0, 6.0)
            m = wp.matrix_from_rows(a, b)
            # m is a 2x3 matrix:
            # [[1.0, 2.0, 3.0],
            #  [4.0, 5.0, 6.0]]

    See Also:
        :func:`matrix_from_cols`
    """
    if not all(is_vector(x) for x in args):
        raise RuntimeError("all arguments are expected to be vectors")

    length = args[0]._length_
    if any(x._length_ != length for x in args):
        raise RuntimeError("all vectors are expected to have the same length")

    dtype = args[0]._wp_scalar_type_
    if any(x._wp_scalar_type_ != dtype for x in args):
        raise RuntimeError("all vectors are expected to have the same dtype")

    row_count = len(args)
    col_count = length
    out = matrix(shape=(row_count, col_count), dtype=dtype)()
    mat_t = type(out)

    for row in range(row_count):
        v = args[row]
        for col in range(col_count):
            idx = col_count * row + col
            value = mat_t.scalar_import(v[col])
            super(mat_t, out).__setitem__(idx, value)

    return out


class void:
    def __init__(self):
        pass


@functools.cache
def quaternion(dtype=Any):
    """Create a quaternion type with the given data type."""

    class quat_t(vector(length=4, dtype=dtype)):
        pass
        # def __init__(self, *args):
        #     super().__init__(args)

    ret = quat_t
    ret._wp_type_params_ = [dtype]
    ret._wp_type_args_ = {"dtype": dtype}
    ret._wp_generic_type_str_ = "quat_t"
    ret._wp_generic_type_hint_ = Quaternion
    ret._wp_constructor_ = "quaternion"

    return ret


class quath(quaternion(dtype=float16)):
    """Quaternion with float16 (half-precision) components for 3D rotations."""


class quatf(quaternion(dtype=float32)):
    """Quaternion with float32 (single-precision) components for 3D rotations."""


class quatd(quaternion(dtype=float64)):
    """Quaternion with float64 (double-precision) components for 3D rotations."""


@functools.cache
def transformation(dtype=Any):
    """Create a rigid-body transformation type with the given data type."""

    base_type = vector(length=7, dtype=dtype)
    # `__init__()` reads these as closure variables, which are cheaper than
    # attribute lookups on `self` and than `super()`.
    base_init = base_type.__init__
    all_components = slice(0, 7)
    default_p = (0.0, 0.0, 0.0)
    default_q = (0.0, 0.0, 0.0, 1.0)
    # Whether the storage takes Python floats as-is, which the shortcuts of
    # `__init__()` rely on.
    stores_floats = base_type._type_ in (ctypes.c_float, ctypes.c_double) and not base_type._wp_is_bit_converted_

    class transform_t(base_type):
        _wp_init_from_components_sig_ = inspect.Signature(
            (
                inspect.Parameter(
                    "p",
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    default=default_p,
                ),
                inspect.Parameter(
                    "q",
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    default=default_q,
                ),
            ),
        )
        _wp_type_params_ = (dtype,)
        _wp_type_args_: ClassVar[dict[str, type]] = {"dtype": dtype}
        _wp_generic_type_str_ = "transform_t"
        _wp_generic_type_hint_ = Transformation
        _wp_constructor_ = "transformation"

        def __init__(self, *args, **kwargs):
            arg_len = len(args)
            if kwargs:
                num_kwargs = len(kwargs)
                if arg_len == 0 and num_kwargs == ("p" in kwargs) + ("q" in kwargs):
                    p = kwargs.get("p", default_p)
                    q = kwargs.get("q", default_q)
                elif arg_len == 1 and num_kwargs == 1 and "q" in kwargs:
                    p = args[0]
                    q = kwargs["q"]
                else:
                    # Anything else is invalid, or too unusual for a shortcut.
                    # Resolving the original "from components" signature
                    # handles both, and reports unexpected keyword arguments.
                    if arg_len > 2:
                        # Binding everything at once would report the positional
                        # count first and hide an unexpected keyword behind it, so
                        # the keywords are checked on their own.
                        self._wp_init_from_components_sig_.bind_partial(**kwargs)
                    bound_args = self._wp_init_from_components_sig_.bind(*args, **kwargs)
                    bound_args.apply_defaults()
                    p, q = bound_args.args
            elif arg_len == 2:
                # For backward compatibility, the two positional arguments
                # initialize the `p` and `q` components separately.
                p, q = args
            elif arg_len == 0:
                # Initialize to the identity.
                if stores_floats:
                    _array_setitem(self, 6, 1.0)
                else:
                    self[6] = 1.0
                return
            elif arg_len == 1:
                value = args[0]
                if type(value) is type(self):
                    # Copy constructor: identical types on both sides, so the
                    # storage can be copied as-is.
                    _array_buffer(self, 0).cast("B")[:] = _array_buffer(value, 0).cast("B")
                    return
                if is_float(value) or is_int(value):
                    # Initialize from a single scalar.
                    base_init(self, value)
                    return
                if getattr(value, "_wp_generic_type_str_", None) == self._wp_generic_type_str_:
                    # Copy constructor from another transformation type, such
                    # as another dtype: the vector's constructor converts it.
                    base_init(self, value)
                    return
                if not hasattr(value, "__len__"):
                    # Fallback to the vector's constructor to fill all the
                    # components with a single value, like the other vector
                    # types do.
                    try:
                        base_init(self, value)
                    except (TypeError, ctypes.ArgumentError):
                        raise TypeError(
                            "Invalid argument in transformation constructor: "
                            f"expected a scalar value, got {type(value).__name__}"
                        ) from None
                    return

                # A lone sequence initializes `p`, leaving `q` to its default.
                p, q = value, default_q
            else:
                # Fallback to the vector's constructor.
                if arg_len == 7 and stores_floats:
                    _array_setitem(self, all_components, args)
                else:
                    base_init(self, *args)
                return

            if stores_floats:
                # Write both components at once when their values can be read
                # without unpacking them.
                p_values = _read_components(p, 3)
                if p_values is not None:
                    q_values = _read_components(q, 4)
                    if q_values is not None:
                        try:
                            _array_setitem(self, all_components, (*p_values, *q_values))
                            return
                        except Exception:
                            # The assignments below raise the error to report.
                            pass

            # Even if the arguments match the original "from components"
            # signature, we still need to make sure that they represent
            # sequences that can be unpacked.
            if hasattr(p, "__len__") and hasattr(q, "__len__"):
                # Initialize from the `p` and `q` components.
                self[0:3] = p
                self[3:7] = q
                return

            # The `p`/`q` components were explicitly given but at least one of
            # them isn't a sequence that can be unpacked.
            name, value = ("p", p) if not hasattr(p, "__len__") else ("q", q)
            raise TypeError(
                f"Invalid argument '{name}' in transformation constructor: "
                f"expected a sequence, got {type(value).__name__}"
            )

        def __getattr__(self, name):
            if name == "p":
                return vec3(self[0:3])
            elif name == "q":
                return quat(self[3:7])
            else:
                return self.__getattribute__(name)

        def __setattr__(self, name, value):
            if name == "p":
                self[0:3] = vector(length=3, dtype=dtype)(*value)
            elif name == "q":
                self[3:7] = quaternion(dtype=dtype)(*value)
            else:
                # we don't permit vector xyzw indexing for transformations
                idx = "xyzw".find(name)
                if idx != -1:
                    raise RuntimeError(f"Cannot set attribute {name} of transformation")
                else:
                    super().__setattr__(name, value)

    return transform_t


class transformh(transformation(dtype=float16)):
    """Rigid-body transformation (position + quaternion) with float16 components."""


class transformf(transformation(dtype=float32)):
    """Rigid-body transformation (position + quaternion) with float32 components."""


class transformd(transformation(dtype=float64)):
    """Rigid-body transformation (position + quaternion) with float64 components."""


class vec2h(vector(length=2, dtype=float16)):
    """2D vector with float16 (half-precision) components."""


class vec3h(vector(length=3, dtype=float16)):
    """3D vector with float16 (half-precision) components."""


class vec4h(vector(length=4, dtype=float16)):
    """4D vector with float16 (half-precision) components."""


class vec2f(vector(length=2, dtype=float32)):
    """2D vector with float32 (single-precision) components."""


class vec3f(vector(length=3, dtype=float32)):
    """3D vector with float32 (single-precision) components."""


class vec4f(vector(length=4, dtype=float32)):
    """4D vector with float32 (single-precision) components."""


class vec2d(vector(length=2, dtype=float64)):
    """2D vector with float64 (double-precision) components."""


class vec3d(vector(length=3, dtype=float64)):
    """3D vector with float64 (double-precision) components."""


class vec4d(vector(length=4, dtype=float64)):
    """4D vector with float64 (double-precision) components."""


class vec2b(vector(length=2, dtype=int8)):
    """2D vector with int8 (signed byte) components."""


class vec3b(vector(length=3, dtype=int8)):
    """3D vector with int8 (signed byte) components."""


class vec4b(vector(length=4, dtype=int8)):
    """4D vector with int8 (signed byte) components."""


class vec2ub(vector(length=2, dtype=uint8)):
    """2D vector with uint8 (unsigned byte) components."""


class vec3ub(vector(length=3, dtype=uint8)):
    """3D vector with uint8 (unsigned byte) components."""


class vec4ub(vector(length=4, dtype=uint8)):
    """4D vector with uint8 (unsigned byte) components."""


class vec2s(vector(length=2, dtype=int16)):
    """2D vector with int16 (signed short) components."""


class vec3s(vector(length=3, dtype=int16)):
    """3D vector with int16 (signed short) components."""


class vec4s(vector(length=4, dtype=int16)):
    """4D vector with int16 (signed short) components."""


class vec2us(vector(length=2, dtype=uint16)):
    """2D vector with uint16 (unsigned short) components."""


class vec3us(vector(length=3, dtype=uint16)):
    """3D vector with uint16 (unsigned short) components."""


class vec4us(vector(length=4, dtype=uint16)):
    """4D vector with uint16 (unsigned short) components."""


class vec2i(vector(length=2, dtype=int32)):
    """2D vector with int32 (signed integer) components."""


class vec3i(vector(length=3, dtype=int32)):
    """3D vector with int32 (signed integer) components."""


class vec4i(vector(length=4, dtype=int32)):
    """4D vector with int32 (signed integer) components."""


class vec2ui(vector(length=2, dtype=uint32)):
    """2D vector with uint32 (unsigned integer) components."""


class vec3ui(vector(length=3, dtype=uint32)):
    """3D vector with uint32 (unsigned integer) components."""


class vec4ui(vector(length=4, dtype=uint32)):
    """4D vector with uint32 (unsigned integer) components."""


class vec2l(vector(length=2, dtype=int64)):
    """2D vector with int64 (signed long) components."""


class vec3l(vector(length=3, dtype=int64)):
    """3D vector with int64 (signed long) components."""


class vec4l(vector(length=4, dtype=int64)):
    """4D vector with int64 (signed long) components."""


class vec2ul(vector(length=2, dtype=uint64)):
    """2D vector with uint64 (unsigned long) components."""


class vec3ul(vector(length=3, dtype=uint64)):
    """3D vector with uint64 (unsigned long) components."""


class vec4ul(vector(length=4, dtype=uint64)):
    """4D vector with uint64 (unsigned long) components."""


class mat22h(matrix(shape=(2, 2), dtype=float16)):
    """2x2 matrix with float16 (half-precision) components."""


class mat33h(matrix(shape=(3, 3), dtype=float16)):
    """3x3 matrix with float16 (half-precision) components."""


class mat44h(matrix(shape=(4, 4), dtype=float16)):
    """4x4 matrix with float16 (half-precision) components."""


class mat22f(matrix(shape=(2, 2), dtype=float32)):
    """2x2 matrix with float32 (single-precision) components."""


class mat33f(matrix(shape=(3, 3), dtype=float32)):
    """3x3 matrix with float32 (single-precision) components."""


class mat44f(matrix(shape=(4, 4), dtype=float32)):
    """4x4 matrix with float32 (single-precision) components."""


class mat22d(matrix(shape=(2, 2), dtype=float64)):
    """2x2 matrix with float64 (double-precision) components."""


class mat33d(matrix(shape=(3, 3), dtype=float64)):
    """3x3 matrix with float64 (double-precision) components."""


class mat44d(matrix(shape=(4, 4), dtype=float64)):
    """4x4 matrix with float64 (double-precision) components."""


class spatial_vectorh(vector(length=6, dtype=float16)):
    """6D spatial vector with float16 components for rigid-body dynamics."""


class spatial_vectorf(vector(length=6, dtype=float32)):
    """6D spatial vector with float32 components for rigid-body dynamics."""


class spatial_vectord(vector(length=6, dtype=float64)):
    """6D spatial vector with float64 components for rigid-body dynamics."""


class spatial_matrixh(matrix(shape=(6, 6), dtype=float16)):
    """6x6 spatial matrix with float16 components for rigid-body dynamics."""


class spatial_matrixf(matrix(shape=(6, 6), dtype=float32)):
    """6x6 spatial matrix with float32 components for rigid-body dynamics."""


class spatial_matrixd(matrix(shape=(6, 6), dtype=float64)):
    """6x6 spatial matrix with float64 components for rigid-body dynamics."""


# built-in type aliases that default to 32bit precision
vec2 = vec2f
vec3 = vec3f
vec4 = vec4f
mat22 = mat22f
mat33 = mat33f
mat44 = mat44f
quat = quatf
transform = transformf
spatial_vector = spatial_vectorf
spatial_matrix = spatial_matrixf


vector_types = (
    vec2b,
    vec2ub,
    vec2s,
    vec2us,
    vec2i,
    vec2ui,
    vec2l,
    vec2ul,
    vec2h,
    vec2f,
    vec2d,
    vec3b,
    vec3ub,
    vec3s,
    vec3us,
    vec3i,
    vec3ui,
    vec3l,
    vec3ul,
    vec3h,
    vec3f,
    vec3d,
    vec4b,
    vec4ub,
    vec4s,
    vec4us,
    vec4i,
    vec4ui,
    vec4l,
    vec4ul,
    vec4h,
    vec4f,
    vec4d,
    mat22h,
    mat22f,
    mat22d,
    mat33h,
    mat33f,
    mat33d,
    mat44h,
    mat44f,
    mat44d,
    quath,
    quatf,
    quatd,
    transformh,
    transformf,
    transformd,
    spatial_vectorh,
    spatial_vectorf,
    spatial_vectord,
    spatial_matrixh,
    spatial_matrixf,
    spatial_matrixd,
)

np_dtype_to_warp_type = {
    # Numpy scalar types
    np.bool_: bool,
    np.int8: int8,
    np.uint8: uint8,
    np.int16: int16,
    np.uint16: uint16,
    np.int32: int32,
    np.int64: int64,
    np.uint32: uint32,
    np.uint64: uint64,
    np.byte: int8,
    np.ubyte: uint8,
    np.float16: float16,
    np.float32: float32,
    np.float64: float64,
    # Numpy dtype objects
    np.dtype(np.bool_): bool,
    np.dtype(np.int8): int8,
    np.dtype(np.uint8): uint8,
    np.dtype(np.int16): int16,
    np.dtype(np.uint16): uint16,
    np.dtype(np.int32): int32,
    np.dtype(np.int64): int64,
    np.dtype(np.uint32): uint32,
    np.dtype(np.uint64): uint64,
    np.dtype(np.byte): int8,
    np.dtype(np.ubyte): uint8,
    np.dtype(np.float16): float16,
    np.dtype(np.float32): float32,
    np.dtype(np.float64): float64,
}

warp_type_to_np_dtype = {
    bool: np.bool_,
    int8: np.int8,
    int16: np.int16,
    int32: np.int32,
    int64: np.int64,
    uint8: np.uint8,
    uint16: np.uint16,
    uint32: np.uint32,
    uint64: np.uint64,
    handle: np.uint64,
    float16: np.float16,
    bfloat16: np.uint16,  # TODO: Use ml_dtypes.bfloat16 when available (see also _np_float32_to_bfloat16_bits)
    float32: np.float32,
    float64: np.float64,
}

non_atomic_types = (int8, uint8, int16, uint16)


def dtype_from_numpy(numpy_dtype):
    """Return the Warp dtype corresponding to a NumPy dtype."""
    wp_dtype = np_dtype_to_warp_type.get(numpy_dtype)
    if wp_dtype is not None:
        return wp_dtype
    # Check for ml_dtypes.bfloat16 (not in the static map because ml_dtypes is optional)
    ml_bf16 = _get_ml_dtypes_bfloat16()
    if ml_bf16 is not None and np.dtype(numpy_dtype) == np.dtype(ml_bf16):
        return bfloat16
    raise TypeError(f"Cannot convert {numpy_dtype} to a Warp type")


def dtype_to_numpy(warp_dtype):
    """Return the NumPy dtype corresponding to a Warp dtype."""
    np_dtype = warp_type_to_np_dtype.get(warp_dtype)
    if np_dtype is not None:
        return np_dtype
    else:
        raise TypeError(f"Cannot convert {warp_dtype} to a NumPy type")


np_dtype_compatible_sets: dict[np.dtype, set[Any]] = {
    np.dtype(np.bool_): {bool, int8, uint8},
    np.dtype(np.int8): {int8, uint8},
    np.dtype(np.uint8): {int8, uint8},
    np.dtype(np.int16): {int16, uint16},
    np.dtype(np.uint16): {int16, uint16},
    np.dtype(np.int32): {int32, uint32},
    np.dtype(np.int64): {int64, uint64},
    np.dtype(np.uint32): {int32, uint32},
    np.dtype(np.uint64): {int64, uint64},
    np.dtype(np.byte): {bool, int8, uint8},
    np.dtype(np.ubyte): {bool, int8, uint8},
    np.dtype(np.float16): {float16},
    np.dtype(np.float32): {float32},
    np.dtype(np.float64): {float64},
}


def np_dtype_is_compatible(numpy_dtype: np.dtype, warp_dtype) -> builtins.bool:
    """Evaluate whether the given NumPy dtype is compatible with the given Warp dtype."""

    compatible_set: set[Any] | None = np_dtype_compatible_sets.get(numpy_dtype)

    if compatible_set is not None:
        if warp_dtype in compatible_set:
            return True
        # check if it's a vector or matrix type
        if hasattr(warp_dtype, "_wp_scalar_type_"):
            return warp_dtype._wp_scalar_type_ in compatible_set

    return False


# represent a Python range iterator
class range_t:
    def __init__(self):
        pass


# definition just for kernel type (cannot be a parameter), see bvh.h
class BvhQuery:
    """Object used to track state during BVH traversal.

    Erased parent of the concrete query-kind tags: codegen produces this type only
    when the concrete kind is lost (a branch merging two kinds, or a function
    parameter annotated with the parent). Iteration then dispatches on the kind
    stored in the query at construction.
    """

    _wp_native_name_ = "bvh_query_t"


class _BvhQueryAabb(BvhQuery):
    """Internal dispatch type for AABB queries. Users see BvhQuery."""

    _wp_erase_to_ = BvhQuery


class _BvhQueryRay(BvhQuery):
    """Internal dispatch type for ray queries. Users see BvhQuery."""

    _wp_erase_to_ = BvhQuery


class _BvhQueryCapsule(BvhQuery):
    """Internal dispatch type for capsule queries. Users see BvhQuery."""

    _wp_erase_to_ = BvhQuery


class _BvhQuerySphere(BvhQuery):
    """Internal dispatch type for sphere queries. Users see BvhQuery."""

    _wp_erase_to_ = BvhQuery


class BvhQueryTiled:
    """Object used to track state during thread-block parallel BVH traversal."""

    _wp_native_name_ = "bvh_query_thread_block_t"


# definition just for kernel type (cannot be a parameter), see mesh.h
class MeshQuery:
    """Object used to track state during mesh traversal.

    Erased parent of the concrete query-kind tags: codegen produces this type only
    when the concrete kind is lost (a branch merging two kinds, or a function
    parameter annotated with the parent). Iteration then dispatches on the kind
    stored in the query at construction.
    """

    _wp_native_name_ = "mesh_query_aabb_t"


class MeshQueryAABB(MeshQuery):
    """Object used to track state during a mesh AABB query.

    The concrete AABB query kind; public for backward compatibility with code
    annotated against the pre-1.17 type name.
    """

    _wp_erase_to_ = MeshQuery


class _MeshQuerySphere(MeshQuery):
    """Internal dispatch type for sphere mesh queries. Users see MeshQuery."""

    _wp_erase_to_ = MeshQuery


class MeshQueryAABBTiled:
    """Object used to track state during thread-block parallel mesh traversal."""

    _wp_native_name_ = "mesh_query_aabb_thread_block_t"


# definition just for kernel type (cannot be a parameter), see hashgrid.h
class HashGridQuery:
    """Object used to track state during :class:`warp.HashGrid` neighbor traversal.

    Query objects are returned by :func:`warp.hash_grid_query`; users normally do not construct them directly.
    Use ``warp.HashGridQuery[dtype]`` in function annotations when the query's coordinate precision must be
    explicit, for example ``warp.HashGridQuery[warp.float64]``.
    """

    _wp_native_name_ = "hash_grid_query_f"
    _wp_public_name_ = "HashGridQuery"
    _wp_query_dtype_ = float32

    @classmethod
    def __class_getitem__(cls, dtype):
        return hash_grid_query_type(dtype)


class _HashGridQueryH(HashGridQuery):
    _wp_native_name_ = "hash_grid_query_h"
    _wp_query_dtype_ = float16


class _HashGridQueryD(HashGridQuery):
    _wp_native_name_ = "hash_grid_query_d"
    _wp_query_dtype_ = float64


_hash_grid_query_types = {
    float16: _HashGridQueryH,
    float32: HashGridQuery,
    float64: _HashGridQueryD,
}


def hash_grid_query_type(dtype):
    dtype = type_to_warp(dtype)
    query_type = _hash_grid_query_types.get(dtype)
    if query_type is None:
        raise TypeError(f"Unsupported dtype {dtype} for HashGridQuery. Supported types: float16, float32, float64")
    return query_type


def type_is_hash_grid_query(t):
    return isinstance(t, type) and getattr(t, "_wp_public_name_", None) == "HashGridQuery"


# maximum number of dimensions, must match array.h
ARRAY_MAX_DIMS = 4
LAUNCH_MAX_DIMS = 4

# must match array.h
ARRAY_TYPE_REGULAR = 0
ARRAY_TYPE_INDEXED = 1
ARRAY_TYPE_FABRIC = 2
ARRAY_TYPE_FABRIC_INDEXED = 3

# must match array.h
ARRAY_FLAG_RETAIN_GRAD = 1 << 0


def _make_launch_bounds_class(ndim: int):
    def __init__(self, shape: int | Sequence[int]):
        if isinstance(shape, int):
            shape = (shape,)

        size = 1
        for i, extent in enumerate(shape):
            self.shape[i] = extent
            size *= extent

        self.size = size
        self.coord_mult = 1

    return type(
        f"launch_bounds_{ndim}d_t",
        (ctypes.Structure,),
        {
            "_fields_": (
                ("shape", ctypes.c_uint32 * ndim),
                ("size", ctypes.c_size_t),
                ("coord_mult", ctypes.c_size_t),
            ),
            "__init__": __init__,
        },
    )


_launch_bounds_classes = {n: _make_launch_bounds_class(n) for n in range(1, LAUNCH_MAX_DIMS + 1)}
LaunchBounds = Union[tuple(_launch_bounds_classes.values())]  # noqa: UP007 - dynamic union


def launch_bounds_t(dim: int | Sequence[int]) -> LaunchBounds:
    """Create a launch bounds struct sized for ``dim``."""
    if isinstance(dim, int):
        dim = (dim,)
    elif isinstance(dim, list):
        dim = tuple(dim)

    cls = _launch_bounds_classes.get(len(dim))
    if cls is None:
        raise ValueError(f"Unsupported launch bounds dimensionality: {len(dim)}")

    return cls(dim)


INT_WIDTH = ctypes.sizeof(ctypes.c_int) * 8
SLICE_BEGIN = (1 << (INT_WIDTH - 1)) - 1
SLICE_END = -(1 << (INT_WIDTH - 1))


class slice_t:
    _wp_native_name_ = "slice_t"

    def __init__(self, start, stop, step):
        self.start = start
        self.stop = stop
        self.step = step
        self.start_omitted = False
        self.stop_omitted = False

    def get_length(self, parent_length, wrap=False):
        if any(isinstance(x, warp._src.codegen.Var) for x in (self.start, self.stop, self.step)):
            raise RuntimeError("Vector slice indices must be constant values.")

        if self.step == 0:
            raise RuntimeError(f"Vector slice step {self.step} is invalid.")

        if self.start == SLICE_BEGIN:
            start = parent_length - 1 if self.step < 0 else 0
        else:
            start = min(max(self.start, -parent_length), parent_length)
            if wrap:
                start = start + parent_length if start < 0 else start

        if self.stop == SLICE_END:
            stop = -1 if self.step < 0 else parent_length
        else:
            stop = min(max(self.stop, -parent_length), parent_length)
            if wrap:
                stop = stop + parent_length if stop < 0 else stop

        if self.step > 0 and start < stop:
            return 1 + (stop - start - 1) // self.step

        if self.step < 0 and start > stop:
            return 1 + (start - stop - 1) // (-self.step)

        return 0


class shape_t(ctypes.Structure):
    _fields_ = (("dims", ctypes.c_int32 * ARRAY_MAX_DIMS),)

    def __init__(self):
        pass


# Writes a descriptor's dimensions and byte strides as signed 32-bit integers, zeroing the unused
# dimensions and raising struct.error when a value doesn't fit. Indexed by the number of dimensions.
_ARRAY_DESCRIPTOR_FORMATS = tuple(
    struct.Struct(f"={ndim}i{(ARRAY_MAX_DIMS - ndim) * 4}x{ndim}i") for ndim in range(ARRAY_MAX_DIMS + 1)
)


def _array_descriptor_range_error(shape, strides) -> ValueError | None:
    """Return the error for the first dimension or stride that doesn't fit in a signed 32-bit integer, if any."""
    try:
        check_array_shape(shape)
    except ValueError as error:
        return error

    for i, stride in enumerate(strides):
        if not -(2**31) <= stride < 2**31:
            return ValueError(
                "Array byte strides must fit in a signed 32-bit integer to be passed to native code, "
                f"got {stride} bytes in dimension {i}."
            )

    return None


class array_t(ctypes.Structure):
    _fields_ = (
        ("data", ctypes.c_uint64),
        ("grad", ctypes.c_uint64),
        ("shape", ctypes.c_int32 * ARRAY_MAX_DIMS),
        ("strides", ctypes.c_int32 * ARRAY_MAX_DIMS),
        ("ndim", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
    )

    def __init__(self, data=0, grad=0, ndim=0, shape=(0,), strides=(0,), flags=0):
        self.data = data
        self.grad = grad
        self.ndim = ndim
        self.flags = flags
        shape = shape[:ndim]
        strides = strides[:ndim]

        # ctypes silently wraps out-of-range values, which would make kernels address the wrong memory,
        # so write the dimensions and strides through struct, which rejects values that don't fit.
        try:
            _ARRAY_DESCRIPTOR_FORMATS[ndim].pack_into(self, _ARRAY_DESCRIPTOR_SHAPE_OFFSET, *shape, *strides)
        except struct.error:
            # A stride on a dimension of size 1, or in an empty array, only ever multiplies index 0,
            # so don't reject it. Store its low 32 bits, as ctypes would: native code may compare
            # it against a dense layout that it computes in 32 bits.
            empty = 0 in shape
            strides = tuple(
                (stride + 2**31) % 2**32 - 2**31 if empty or dim_size == 1 else stride
                for dim_size, stride in zip(shape, strides, strict=False)
            )
            try:
                _ARRAY_DESCRIPTOR_FORMATS[ndim].pack_into(self, _ARRAY_DESCRIPTOR_SHAPE_OFFSET, *shape, *strides)
            except struct.error:
                error = _array_descriptor_range_error(shape, strides)
                if error is None:
                    raise
                raise error from None

    # structured type description used when array_t is packed in a struct and shared via numpy structured array.
    @classmethod
    def numpy_dtype(cls):
        return cls._numpy_dtype_

    # structured value used when array_t is packed in a struct and shared via a numpy structured array
    def numpy_value(self):
        return (self.data, self.grad, list(self.shape), list(self.strides), self.ndim, self.flags)


# _ARRAY_DESCRIPTOR_FORMATS writes the shape and then the strides, which follow it in array_t
_ARRAY_DESCRIPTOR_SHAPE_OFFSET = array_t.shape.offset

# NOTE: must match array_t._fields_
array_t._numpy_dtype_ = {
    "names": ["data", "grad", "shape", "strides", "ndim", "flags"],
    "formats": ["u8", "u8", f"{ARRAY_MAX_DIMS}i4", f"{ARRAY_MAX_DIMS}i4", "u2", "u2"],
    "offsets": [
        array_t.data.offset,
        array_t.grad.offset,
        array_t.shape.offset,
        array_t.strides.offset,
        array_t.ndim.offset,
        array_t.flags.offset,
    ],
    "itemsize": ctypes.sizeof(array_t),
}


class indexedarray_t(ctypes.Structure):
    _fields_ = (
        ("data", array_t),
        ("indices", ctypes.c_void_p * ARRAY_MAX_DIMS),
        ("shape", ctypes.c_int32 * ARRAY_MAX_DIMS),
    )

    def __init__(self, data, indices, shape):
        if data is None:
            ndim = len(shape)
            self.data = array_t(data=0, grad=0, ndim=ndim, shape=(0,) * ndim, strides=(0,) * ndim)
            for i in range(ARRAY_MAX_DIMS):
                self.indices[i] = ctypes.c_void_p(None)
                self.shape[i] = 0
        else:
            self.data = data.__ctype__()
            for i in range(data.ndim):
                if indices[i] is not None:
                    self.indices[i] = ctypes.c_void_p(indices[i].ptr)
                else:
                    self.indices[i] = ctypes.c_void_p(None)
                self.shape[i] = shape[i]

    # structured type description used when indexedarray_t is packed in a struct and shared via numpy structured array.
    @classmethod
    def numpy_dtype(cls):
        return cls._numpy_dtype_

    # structured value used when indexedarray_t is packed in a struct and shared via a numpy structured array
    def numpy_value(self):
        # pointers are represented as unsigned 64-bit integers
        indices = []
        for i in range(ARRAY_MAX_DIMS):
            v = self.indices[i]
            # v may be a ctypes.c_void_p instance
            if isinstance(v, ctypes.c_void_p):
                indices.append(0 if v.value is None else int(v.value))
            else:
                indices.append(0 if v is None else int(v))

        return (self.data.numpy_value(), indices, list(self.shape))


# NOTE: must match indexedarray_t._fields_
indexedarray_t._numpy_dtype_ = {
    "names": ["data", "indices", "shape"],
    "formats": [array_t.numpy_dtype(), f"{ARRAY_MAX_DIMS}u8", f"{ARRAY_MAX_DIMS}i4"],
    "offsets": [
        indexedarray_t.data.offset,
        indexedarray_t.indices.offset,
        indexedarray_t.shape.offset,
    ],
    "itemsize": ctypes.sizeof(indexedarray_t),
}


class tuple_t:
    """Used during codegen to store multiple values into a single variable."""

    def __init__(self, types, values):
        self.types = types
        self.values = values


class pointer_t:
    """Used during codegen to represent pointer types."""

    def __init__(self, dtype):
        self.dtype = dtype


def type_ctype(dtype):
    """Return the ctypes type corresponding to a Warp dtype."""
    if dtype is float:
        return ctypes.c_float
    elif dtype is int:
        return ctypes.c_int32
    elif dtype is builtins.bool:
        return ctypes.c_bool
    elif issubclass(dtype, (ctypes.Array, ctypes.Structure)):
        return dtype
    else:
        # scalar type
        return dtype._type_


def type_length(obj):
    if is_tile(obj):
        return obj.shape[0]
    elif is_tuple(obj):
        return len(obj.types)
    elif get_origin(obj) is tuple:
        return len(get_args(obj))
    elif hasattr(obj, "_shape_"):
        return obj._shape_[0]
    elif hasattr(obj, "_length_"):
        return obj._length_

    return len(obj)


def type_size(dtype):
    """Return the number of elements in a type (1 for scalars, length for vectors/matrices)."""
    if dtype is float or dtype is int or isinstance(dtype, warp._src.codegen.Struct):
        return 1
    else:
        return dtype._length_


def type_scalar_type(dtype):
    return getattr(dtype, "_wp_scalar_type_", dtype)


# Cache results of type_size_in_bytes(), because the function is actually quite slow.
_type_size_cache = {
    float: 4,
    int: 4,
}


def type_size_in_bytes(dtype: type) -> int:
    """Return the size in bytes of a Warp dtype."""
    size = _type_size_cache.get(dtype)

    if size is None:
        if is_native_type(dtype):
            size = ctypes.sizeof(dtype)
        elif dtype.__module__ == "ctypes":
            size = ctypes.sizeof(dtype)
        elif hasattr(dtype, "_type_"):
            size = getattr(dtype, "_length_", 1) * ctypes.sizeof(dtype._type_)
        elif isinstance(dtype, warp._src.codegen.Struct):
            size = ctypes.sizeof(dtype.ctype)
        elif hasattr(dtype, "_wp_ctype_"):
            # texture types (Texture2D, Texture3D) have _wp_ctype_ pointing to their ctypes struct
            size = ctypes.sizeof(dtype._wp_ctype_)
        elif dtype is Any:
            raise TypeError("A concrete type is required")
        else:
            raise TypeError(f"Invalid data type: {dtype}")
        _type_size_cache[dtype] = size

    return size


def type_to_warp(dtype: type) -> type:
    if dtype is float:
        return float32
    elif dtype is int:
        return int32
    elif dtype is builtins.bool:
        return bool
    else:
        return dtype


def type_typestr(dtype: type) -> str:
    if dtype is bool:
        return "|b1"
    elif dtype is float16:
        return "<f2"
    elif dtype is bfloat16:
        return "<u2"
    elif dtype is float32:
        return "<f4"
    elif dtype is float64:
        return "<f8"
    elif dtype is int8:
        return "|i1"
    elif dtype is uint8:
        return "|u1"
    elif dtype is int16:
        return "<i2"
    elif dtype is uint16:
        return "<u2"
    elif dtype is int32:
        return "<i4"
    elif dtype is uint32:
        return "<u4"
    elif dtype is int64:
        return "<i8"
    elif dtype is uint64:
        return "<u8"
    elif dtype is handle:
        return "<u8"
    elif isinstance(dtype, warp._src.codegen.Struct):
        return f"|V{ctypes.sizeof(dtype.ctype)}"
    elif is_native_type(dtype):
        return f"|V{ctypes.sizeof(dtype)}"
    elif hasattr(dtype, "_wp_ctype_"):
        # texture types (Texture2D, Texture3D) have _wp_ctype_ pointing to their ctypes struct
        return f"|V{ctypes.sizeof(dtype._wp_ctype_)}"
    elif issubclass(dtype, ctypes.Array):
        return type_typestr(dtype._wp_scalar_type_)
    else:
        raise Exception("Unknown ctype")


def scalar_short_name(t):
    if t is float16:
        return "h"
    elif t is bfloat16:
        return "bf"
    elif t is float32:
        return "f"
    elif t is float64:
        return "d"
    elif t is int8:
        return "b"
    elif t is int16:
        return "s"
    elif t is int32:
        return "i"
    elif t is int64:
        return "l"
    elif t is uint8:
        return "ub"
    elif t is uint16:
        return "us"
    elif t is uint32:
        return "ui"
    elif t is uint64:
        return "ul"
    return None


def type_repr(t) -> str:
    """Convert a Warp type to a human-readable string representation."""
    if t is Any:
        return "Any"
    if is_array(t):
        # Diagnostics describe the Python object, while compiler types use its native family.
        cls_name = t._concrete_cls.__name__ if isinstance(t, _ArrayAnnotationBase) else type(t).__name__
        if isinstance(t, _ArrayAnnotationBase) or (hasattr(t, "device") and t.device is None):
            # array is used as a type annotation - display ndim instead of shape
            ndim_repr = "Any" if t.ndim is Any else t.ndim
            return f"{cls_name}(ndim={ndim_repr}, dtype={type_repr(t.dtype)})"
        return f"{cls_name}(shape={t.shape}, dtype={type_repr(t.dtype)})"
    if is_tuple(t):
        return f"tuple({', '.join(type_repr(x) for x in t.types)})"
    if get_origin(t) is tuple:
        # Handle native tuple[...] syntax
        args = get_args(t)
        if args:
            return f"tuple({', '.join(type_repr(x) for x in args)})"
        return "tuple"
    if is_tile(t):
        return f"tile(shape={t.shape}, dtype={type_repr(t.dtype)})"
    if isinstance(t, warp._src.codegen.Struct):
        return type_repr(t.cls)
    sn = None
    if hasattr(t, "_wp_scalar_type_"):
        sn = scalar_short_name(t._wp_scalar_type_)
    if type_is_transformation(t):
        if sn is not None:
            return f"transform{sn}"
        return f"transform(dtype={type_repr(t._wp_scalar_type_)})"
    if type_is_quaternion(t):
        if sn is not None:
            return f"quat{sn}"
        return f"quat(dtype={type_repr(t._wp_scalar_type_)})"
    if type_is_vector(t):
        if sn is not None and t._shape_[0] <= 4:
            return f"vec{t._shape_[0]}{sn}"
        return f"vector(length={t._shape_[0]}, dtype={type_repr(t._wp_scalar_type_)})"
    if type_is_matrix(t):
        if sn is not None and t._shape_[0] <= 4 and t._shape_[1] <= 4:
            return f"mat{t._shape_[0]}{t._shape_[1]}{sn}"
        return f"matrix(shape=({t._shape_[0]}, {t._shape_[1]}), dtype={type_repr(t._wp_scalar_type_)})"
    if t in scalar_types:
        return t.__name__
    if t is builtins.bool:
        return "bool"
    if t is float:
        return "float"
    if t is int:
        return "int"

    name = getattr(t, "__name__", None)
    if name is None:
        return repr(t)
    name = getattr(t, "__qualname__", name)
    return t.__module__ + "." + name


def type_is_int(t):
    """Return ``True`` if the type is an integer type."""
    if t is int:
        t = int32

    return t in int_types


def type_is_float(t):
    """Return ``True`` if the type is a floating-point type."""
    if t is float:
        t = float32

    return t in float_types


def type_is_scalar(t):
    """Return ``True`` if the type is a scalar (integer or floating-point)."""
    return type_is_int(t) or type_is_float(t)


def type_is_vector(t):
    """Return ``True`` if the type is a vector type."""
    return isinstance(t, type) and getattr(t, "_wp_generic_type_hint_", None) is Vector


def type_is_quaternion(t):
    """Return ``True`` if the type is a quaternion type."""
    return isinstance(t, type) and getattr(t, "_wp_generic_type_hint_", None) is Quaternion


def type_is_matrix(t):
    """Return ``True`` if the type is a matrix type."""
    return isinstance(t, type) and getattr(t, "_wp_generic_type_hint_", None) is Matrix


def type_is_transformation(t):
    """Return ``True`` if the type is a transformation type."""
    return isinstance(t, type) and getattr(t, "_wp_generic_type_hint_", None) is Transformation


def type_is_composite(t):
    """Return ``True`` if the type is a composite type (vector, matrix, quaternion, or transformation)."""
    return isinstance(t, type) and hasattr(t, "_wp_generic_type_hint_")


value_types = (int, float, builtins.bool, *scalar_and_bool_types)
_native_value_types: set[type] = set()


def is_native_type(t: Any) -> builtins.bool:
    """Return whether ``t`` is a native value type registered through ``warp.experimental.build``."""
    return isinstance(t, type) and t in _native_value_types


def native_value_to_ctype(value: Any, dtype: type):
    """Use the registered ctypes layout for an instance or an equivalent ctypes class.

    The buffer view retains the original value and its ctypes ownership graph.
    A subclass can extend the layout, so pass only its registered base storage.
    """
    if type(value) is dtype:
        return value
    if isinstance(value, dtype) or types_equal(type(value), dtype):
        return dtype.from_buffer(value)
    raise TypeError(f"Expected native type {dtype.__name__}, got {type(value).__name__}")


def type_is_value(t: Any) -> builtins.bool:
    """Return ``True`` if the type is a value type (scalar, vector, matrix, quaternion, or transformation)."""
    return t in value_types or type_is_composite(t)


def type_is_struct(t: Any) -> builtins.bool:
    """Return ``True`` if the type is a Warp struct type."""
    return isinstance(t, warp._src.codegen.Struct)


def type_is_array(t: Any) -> builtins.bool:
    """Return ``True`` if the type is one of the Warp array types."""
    return t in array_types


def is_int(x: Any) -> builtins.bool:
    """Return ``True`` if the value is an integer type instance."""
    return type_is_int(type(x))


def is_float(x: Any) -> builtins.bool:
    """Return ``True`` if the value is a floating-point type instance."""
    return type_is_float(type(x))


def is_scalar(x: Any) -> builtins.bool:
    """Return ``True`` if the value is a scalar type instance."""
    return type_is_scalar(type(x))


def is_vector(x):
    """Return ``True`` if the value is a vector instance."""
    return not isinstance(x, type) and getattr(x, "_wp_generic_type_hint_", None) is Vector


def is_quaternion(x):
    """Return ``True`` if the value is a quaternion instance."""
    return not isinstance(x, type) and getattr(x, "_wp_generic_type_hint_", None) is Quaternion


def is_matrix(x):
    """Return ``True`` if the value is a matrix instance."""
    return not isinstance(x, type) and getattr(x, "_wp_generic_type_hint_", None) is Matrix


def is_transformation(x):
    """Return ``True`` if the value is a transformation instance."""
    return not isinstance(x, type) and getattr(x, "_wp_generic_type_hint_", None) is Transformation


def is_composite(x):
    """Return ``True`` if the value is a composite type instance (vector, matrix, quaternion, or transformation)."""
    return not isinstance(x, type) and hasattr(x, "_wp_generic_type_hint_")


def is_value(x: Any) -> builtins.bool:
    """Return ``True`` if the value is a value type instance (scalar, vector, matrix, quaternion, or transformation)."""
    return isinstance(x, value_types) or is_composite(x) or type(x) in _native_value_types


def is_struct(x) -> builtins.bool:
    """Return ``True`` if the value is a Warp struct instance."""
    return isinstance(x, warp._src.codegen.StructInstance)


def is_array(x) -> builtins.bool:
    """Return ``True`` if the value is one of the Warp array type instances or annotations."""
    return isinstance(x, (array_types, _ArrayAnnotationBase))


def matches_array_class(t, cls) -> builtins.bool:
    """True if ``t`` is an instance of ``cls`` or an annotation for ``cls``."""
    if isinstance(t, _ArrayAnnotationBase):
        return t._concrete_cls is cls
    return isinstance(t, cls)


def concrete_array_type(t) -> type:
    """Return an array's native family, preserving ``type(t)`` for non-arrays."""
    cls = type(t)
    if issubclass(cls, _ArrayAnnotationBase):
        return t._concrete_cls
    if id(cls) in _ARRAY_FAMILY_IDS:
        return cls
    return _resolve_array_family(t) or cls


def is_tuple(x) -> builtins.bool:
    """Return ``True`` if the value is a Warp tuple instance."""
    return isinstance(x, tuple_t)


def is_slice(x) -> builtins.bool:
    """Return ``True`` if the value is a Warp slice instance."""
    return isinstance(x, slice_t)


def scalars_equal_generic(a, b, match_generic=True):
    # convert to canonical types
    if a is float:
        a = float32
    elif a is int:
        a = int32
    elif a is builtins.bool:
        a = bool

    if b is float:
        b = float32
    elif b is int:
        b = int32
    elif b is builtins.bool:
        b = bool

    if match_generic:
        if a is Any or b is Any:
            return True
        if a is Int and b in int_types:
            return True
        if b is Int and a in int_types:
            return True
        if a is Int and b is Int:
            return True
        if a is Scalar and b in scalar_types:
            return True
        if b is Scalar and a in scalar_types:
            return True
        if a is Scalar and b is Scalar:
            return True
        if a is Float and b in float_types:
            return True
        if b is Float and a in float_types:
            return True
        if a is Float and b is Float:
            return True

    # Preserve legacy uint64 object IDs while handle identifies resource references.
    if (a is handle and b is uint64) or (a is uint64 and b is handle):
        return True

    if a is b:
        return True
    # Reloaded ctypes classes can represent the same registered C++ type.
    # add_native_type() validates the complete schema before accepting the name.
    return is_native_type(a) and is_native_type(b) and a._wp_native_type_ is b._wp_native_type_


def seq_match_ellipsis(a, b) -> bool:
    if not a or a[-1] is not Ellipsis or len(a) != 2:
        raise TypeError(f"An ellipsis sequence pattern must contain one type followed by Ellipsis, got {a!r}")

    # Compare the args against the type being repeated through the ellipsis.
    repeated_arg = a[0]
    if not all(types_equal_generic(x, repeated_arg) for x in b):
        return False

    return True


def types_equal_generic(a, b, match_generic=True):
    if match_generic:
        a_is_seq = True
        a_is_tuple = True
        if isinstance(a, type) and a is not tuple:
            # no class is a sequence, which saves the checks below on this hot path
            a_is_tuple = a_is_seq = False
        elif is_tuple(a):
            a = a.types
        elif get_origin(a) is tuple:
            a = get_args(a)
        elif a is tuple:
            # Handle bare tuple type (matches any tuple)
            a = ()
        else:
            a_is_tuple = False
            a_is_seq = isinstance(a, Sequence)

        b_is_seq = True
        b_is_tuple = True
        if isinstance(b, type) and b is not tuple:
            b_is_tuple = b_is_seq = False
        elif is_tuple(b):
            b = b.types
        elif get_origin(b) is tuple:
            b = get_args(b)
        elif b is tuple:
            # Handle bare tuple type (matches any tuple)
            b = ()
        else:
            b_is_tuple = False
            b_is_seq = isinstance(b, Sequence)

        if a_is_seq and b_is_seq:
            if (not a and a_is_tuple) or (not b and b_is_tuple):
                # We have a bare tuple definition like `tuple`, which matches to anything.
                return True

            a_has_ellipsis = a and a[-1] is Ellipsis
            b_has_ellipsis = b and b[-1] is Ellipsis
            if a_has_ellipsis and b_has_ellipsis:
                # Delegate to comparing all the elements using the standard approach.
                pass
            elif a_has_ellipsis:
                return seq_match_ellipsis(a, b)
            elif b_has_ellipsis:
                return seq_match_ellipsis(b, a)

            return len(a) == len(b) and all(
                types_equal_generic(x, y, match_generic=match_generic) for x, y in zip(a, b, strict=True)
            )
        elif a_is_seq or b_is_seq:
            # A sequence can only match to another sequence.
            return False

    # convert to canonical types
    if a is float:
        a = float32
    elif a is int:
        a = int32
    elif a is builtins.bool:
        a = bool

    if b is float:
        b = float32
    elif b is int:
        b = int32
    elif b is builtins.bool:
        b = bool

    if getattr(a, "_wp_generic_type_hint_", "a") is getattr(b, "_wp_generic_type_hint_", "b"):
        if not isinstance(a, type) or not isinstance(b, type):
            return False

        for p1, p2 in zip(a._wp_type_params_, b._wp_type_params_, strict=True):
            if not scalars_equal_generic(p1, p2, match_generic=match_generic):
                return False

        return True

    if isinstance(a, type):
        # none of the instance kinds below
        return scalars_equal_generic(a, b, match_generic=match_generic)

    if is_array(a):
        return concrete_array_type(a) is concrete_array_type(b) and types_equal_generic(
            a.dtype, b.dtype, match_generic=match_generic
        )

    if is_tile(a):
        return type(a) is type(b) and types_equal_generic(a.dtype, b.dtype, match_generic=match_generic)

    if is_tile_stack(a):
        return (
            is_tile_stack(b)
            and a.capacity == b.capacity
            and types_equal_generic(a.dtype, b.dtype, match_generic=match_generic)
        )

    if is_slice(a):
        return type(a) is type(b)

    return scalars_equal_generic(a, b, match_generic=match_generic)


def scalars_equal(a, b):
    return scalars_equal_generic(a, b, match_generic=False)


def types_equal(a, b):
    """Return ``True`` if two Warp types are equal."""
    if a is b:
        return True
    return types_equal_generic(a, b, match_generic=False)


def type_erased_parent(t):
    """Return the public erased parent of a query-kind dispatch type, or ``None``.

    Concrete query-kind types (e.g. the internal subclasses of ``BvhQuery`` and
    ``MeshQuery``) carry a ``_wp_erase_to_`` class attribute naming the public
    parent they decay to when the concrete kind cannot be tracked statically.
    """
    if isinstance(t, type):
        return getattr(t, "_wp_erase_to_", None)
    return None


def type_erasure_join(a, b):
    """Return the common erased parent of two query-kind types, or ``None``.

    Used by codegen to merge values whose types are sibling query-kind types (or a
    concrete kind and its erased parent): the merged value decays to the parent,
    whose iterator dispatches on the kind stored in the query object at runtime.
    """
    parent_a = type_erased_parent(a) or a
    parent_b = type_erased_parent(b) or b
    return parent_a if parent_a is parent_b else None


def strides_from_shape(shape: tuple, dtype):
    ndims = len(shape)
    strides = [None] * ndims

    i = ndims - 1
    strides[i] = type_size_in_bytes(dtype)

    while i > 0:
        strides[i - 1] = strides[i] * shape[i]
        i -= 1

    return tuple(strides)


def check_array_shape(shape: tuple):
    """Check that the size in each dimension is positive and less than 2^31."""

    for dim_index, dim_size in enumerate(shape):
        if dim_size < 0:
            raise ValueError(f"Array shapes must be non-negative, got {dim_size} in dimension {dim_index}")
        if dim_size >= 2**31:
            raise ValueError(
                "Array shapes must not exceed the maximum representable value of a signed 32-bit integer, "
                f"got {dim_size} in dimension {dim_index}."
            )


def array_ctype_from_interface(interface: dict, dtype=None, owner=None):
    """Get native array descriptor (array_t) from ``__array_interface__`` or ``__cuda_array_interface__`` dictionary."""

    ptr = interface.get("data")[0]
    shape = interface.get("shape")
    strides = interface.get("strides")
    typestr = interface.get("typestr")

    # the descriptor only rejects dimensions that don't fit in 32 bits, so also reject negative ones like wp.array()
    check_array_shape(shape)

    element_dtype = dtype_from_numpy(np.dtype(typestr))

    if strides is None:
        strides = strides_from_shape(shape, element_dtype)

    if dtype is None:
        # accept verbatim
        pass
    elif hasattr(dtype, "_shape_"):
        # vector/matrix types, ensure element dtype matches
        if element_dtype != dtype._wp_scalar_type_:
            raise RuntimeError(
                f"Could not convert array interface with typestr='{typestr}' to Warp array with dtype={dtype}"
            )
        dtype_shape = dtype._shape_
        dtype_dims = len(dtype._shape_)
        ctype_size = ctypes.sizeof(dtype._type_)
        # ensure inner shape matches
        if dtype_dims > len(shape) or dtype_shape != shape[-dtype_dims:]:
            raise RuntimeError(
                f"Could not convert array interface with shape {shape} to Warp array with dtype={dtype}, ensure that source inner shape is {dtype_shape}"
            )
        # ensure inner strides are contiguous
        if strides[-1] != ctype_size or (dtype_dims > 1 and strides[-2] != ctype_size * dtype_shape[-1]):
            raise RuntimeError(
                f"Could not convert array interface with shape {shape} to Warp array with dtype={dtype}, because the source inner strides are not contiguous"
            )
        # trim shape and strides
        shape = tuple(shape[:-dtype_dims]) or (1,)
        strides = tuple(strides[:-dtype_dims]) or (ctype_size,)
    else:
        # scalar types, ensure dtype matches
        if element_dtype != dtype:
            raise RuntimeError(
                f"Could not convert array interface with typestr='{typestr}' to Warp array with dtype={dtype}"
            )

    # create array descriptor
    array_ctype = array_t(ptr, 0, len(shape), shape, strides)

    # keep owner alive
    if owner is not None:
        array_ctype._ref = owner

    return array_ctype


class Reference:
    """Internal carrier for a pass-by-reference value.

    Used for both public ``wp.ref[T]`` annotations and codegen lvalues such as
    array elements and struct fields.

    Args:
        dtype: The referenced value type ``T``.
    """

    def __init__(self, dtype):
        self.value_type = dtype

    @property
    def dtype(self):
        return self.value_type

    def __repr__(self):
        name = getattr(self.value_type, "__name__", repr(self.value_type))
        return f"wp.ref[{name}]"

    def __eq__(self, other):
        return isinstance(other, Reference) and self.value_type is other.value_type

    def __hash__(self):
        return hash((Reference, self.value_type))


class ref:
    """Pass-by-reference parameter annotation: ``wp.ref[T]``.

    Annotate a ``@wp.func`` or ``@wp.func_native`` parameter as ``wp.ref[T]``
    to receive an addressable argument by reference. Mutations to the parameter
    are visible in the caller's storage without a return value.

    Accepted argument expressions at call sites include local variables,
    reference parameters, array elements, struct fields, and
    vector/matrix/quaternion/transform components. Literals, arithmetic
    temporaries, and function-call results are rejected at compile time.

    ``wp.ref[T]`` is not allowed in ``@wp.kernel`` signatures; pass addressable
    values into helper functions instead.
    """

    def __class_getitem__(cls, dtype):
        return Reference(dtype)


def is_reference(t) -> builtins.bool:
    """Return ``True`` if *t* is a ``Reference`` instance."""
    return isinstance(t, Reference)


def strip_reference(arg: Any) -> Any:
    # classes are neither references nor sequences, and the sequence check is slow
    if isinstance(arg, (type, str)):
        return arg

    if is_reference(arg):
        return arg.value_type

    if isinstance(arg, Sequence):
        return tuple(strip_reference(x) for x in arg)

    return arg


def address_of(expr):
    """Return the address of an addressable expression as a ``wp.uint64``.

    Only valid inside ``@wp.kernel`` and ``@wp.func`` bodies.  The codegen
    intercepts this call and emits a pointer cast; it is not a normal Python
    function and cannot be called from regular Python code.

    Accepted expressions: local variables, array elements (``arr[i]``), struct
    fields (``s.field``), and ``wp.ref[T]`` parameters.  Literals and
    function-call results are rejected with a ``WarpCodegenError`` at compile
    time.

    Use ``array.ptr`` for the base pointer of an entire ``wp.array``.  Use
    ``wp.address_of(arr[i])`` when the pointer to a specific element is needed.

    Returns:
        wp.uint64: The address of the expression's storage.

    Raises:
        RuntimeError: Always, when called from regular Python (outside a kernel
                      or func body).

    Example::

        @wp.func_native("*(int32_t*)ptr = 42;")
        def set_via_ptr(ptr: wp.uint64): ...


        @wp.kernel(enable_backward=False)
        def my_kernel(result: wp.array[wp.int32]):
            val = wp.int32(0)
            set_via_ptr(wp.address_of(val))
            result[0] = val  # writes 42
    """
    raise RuntimeError("wp.address_of() can only be called inside a @wp.kernel or @wp.func body")


class array(Array[DType, NDim]):
    """A fixed-size multi-dimensional array containing values of the same type.

    Attributes:
        dtype (DType): The data type of the array.
        ndim (int): The number of array dimensions.
        size (int): The number of items in the array.
        capacity (int): Maximum number of bytes addressable from ``ptr`` for this array.
        shape (tuple[int]): Dimensions of the array.
        strides (tuple[int]): Number of bytes in each dimension between successive elements of the array.
        ptr (int): Pointer to the array's first element. For a view, this may point inside a larger backing allocation.
        device (Device): The device where the array's memory allocation resides.
        pinned (bool): Indicates whether the array was allocated in pinned host memory.
        is_contiguous (bool): Indicates whether this array has a contiguous memory layout.
        deleter (Callable[[int, int], None]): A function to be called when the array is deleted,
            taking two arguments: pointer and size. If ``None``, then no function is called.

    Notes:
        At Python scope, slicing returns a zero-copy view into the same
        allocation and may produce a non-contiguous array. Scalar item indexing
        is intentionally unsupported on ``wp.array`` objects; use slices to
        create views, or call :meth:`numpy` or :meth:`list` to read values on
        the host. Inside kernels, arrays support element-wise indexing.
        This keeps host-side behavior consistent across CPU and GPU arrays and
        avoids encouraging per-element device synchronization or copies.
    """

    @classmethod
    def __class_getitem__(cls, params):
        """Support ``wp.array[dtype]`` and ``wp.array[dtype, Literal[ndim]]`` syntax."""
        return _parse_array_subscript(cls, params)

    def __new__(cls, *args, **kwargs):
        instance = super().__new__(cls)
        instance.deleter = None
        instance._memory_kind = None
        return instance

    @suppress_warp_function
    def __init__(
        self,
        data: list | tuple | np.ndarray | None = None,
        dtype: Any = Any,
        shape: int | tuple[int, ...] | list[int] | None = None,
        strides: tuple[int, ...] | None = None,
        ptr: int | None = None,
        capacity: int | None = None,
        device: warp.DeviceLike = None,
        pinned: builtins.bool = False,
        copy: builtins.bool = True,
        deleter: Callable[[int, int], None] | None = None,
        ndim: int | None = None,
        grad: array | None = None,
        requires_grad: builtins.bool = False,
        retain_grad: builtins.bool = False,
    ):
        """Construct a new Warp array object.

        When the ``data`` argument is a valid list, tuple, or ndarray the array will be constructed from this object's data.
        For objects that are not stored sequentially in memory (e.g.: a list), then the data will first
        be flattened before being transferred to the memory space given by device.

        The second construction path occurs when the ``ptr`` argument is a non-zero uint64 value representing the
        start address in memory where existing array data resides, e.g.: from an external or C-library. The memory
        allocation should reside on the same device given by the device argument, and the user should set the length
        and dtype parameter appropriately.

        If neither ``data`` nor ``ptr`` are specified, the ``shape`` argument is checked next.
        This construction path can be used to create new uninitialized arrays, but users are encouraged to call
        ``wp.empty()``, ``wp.zeros()``, or ``wp.full()`` instead to create new arrays.

        If none of the above arguments are specified, a simple type annotation is constructed.  This is used when annotating
        kernel arguments or struct members (e.g., ``arr: wp.array[float]``).  In this case, only ``dtype`` and ``ndim``
        are taken into account and no memory is allocated for the array.

        Args:
            data: An object to construct the array from, can be a Tuple, List, or generally any type convertible to an np.array
            dtype: One of the available `data types <#data-types>`_, such as :class:`warp.float32`, :class:`warp.mat33`, or a custom `struct <#structs>`_. If dtype is ``Any`` and data is an ndarray, then it will be inferred from the array data type
            shape: Dimensions of the array
            strides: Number of bytes in each dimension between successive elements of the array
            ptr: Address of the first element to alias (``data`` should be ``None``). This may point inside a larger
                external allocation.
            capacity: Maximum number of bytes addressable from ``ptr`` (``data`` should be ``None``).
            device: Device the array lives on
            copy: Whether the incoming ``data`` will be copied or aliased. Aliasing requires that
                the incoming ``data`` already lives on the ``device`` specified and the data types match.
            deleter: Function to be called when the array is deleted, taking two arguments: pointer and size
            requires_grad: Whether or not gradients will be tracked for this array, see :class:`warp.Tape` for details
            retain_grad: Whether to preserve the array's gradient during the backward pass instead of
                zeroing it after it has been read. Requires ``requires_grad=True``.
            grad: The array in which to accumulate gradients in the backward pass. If ``None`` and ``requires_grad`` is ``True``,
                then a gradient array will be allocated automatically.
            pinned: Whether to allocate pinned host memory, which allows asynchronous host–device transfers
                (only applicable with ``device="cpu"``)

        """  # noqa: RUF002

        # _wrap_ptr() sets the same attributes, in the same order, up to the construction path below
        self.ctype = None

        # properties
        self._requires_grad = False
        self._retain_grad = False
        self._grad = None
        # __array_interface__ or __cuda_array_interface__, evaluated lazily and cached
        self._array_interface = None
        self.is_transposed = False

        # reference to other array
        self._ref = None

        self._storage_base_ptr: int | None = None
        """Start of the complete backing storage; unlike ``ptr``, this may precede the array's first element."""

        self._storage_nbytes: int | None = None
        """Total backing-storage size; unlike ``capacity``, this includes bytes preceding ``ptr``."""

        # canonicalize dtype
        if dtype is int:
            dtype = int32
        elif dtype is float:
            dtype = float32
        elif dtype is builtins.bool:
            dtype = bool

        if is_native_type(dtype) and (requires_grad or grad is not None or retain_grad):
            raise ValueError("Native value-type arrays do not support automatic differentiation")

        # convert shape to tuple (or leave shape=None if neither shape nor length were specified)
        if shape is not None:
            if isinstance(shape, int):
                shape = (shape,)
            else:
                # The type of shape's elements are eventually passed onto capacity which is used to allocate memory. We
                # explicitly enforce that shape is a tuple of (64-bit) ints to ensure that capacity is 64-bit.
                shape = tuple(int(x) for x in shape)
                if len(shape) > ARRAY_MAX_DIMS:
                    raise RuntimeError(
                        f"Failed to create array with shape {shape}, the maximum number of dimensions is {ARRAY_MAX_DIMS}"
                    )

        # determine the construction path from the given arguments
        if data is not None:
            # data or ptr, not both
            if ptr is not None:
                raise RuntimeError("Can only construct arrays with either `data` or `ptr` arguments, not both")
            self._init_from_data(data, dtype, shape, device, copy, pinned)
        elif ptr is not None:
            self._init_from_ptr(ptr, dtype, shape, strides, capacity, device, pinned, deleter)
        elif shape is not None:
            self._init_new(dtype, shape, strides, device, pinned)
        else:
            self._init_annotation(dtype, ndim or 1)

        # initialize read flag
        self.mark_init()

        # initialize gradient, if needed
        if self.device is not None:
            if grad is not None:
                # this will also check whether the gradient array is compatible
                self.grad = grad
            else:
                # allocate gradient if needed
                self._requires_grad = requires_grad
                if requires_grad:
                    self._alloc_grad()

        # initialize retain_grad
        if retain_grad:
            if not self._requires_grad:
                raise ValueError("retain_grad=True requires requires_grad=True")
            self._retain_grad = True

    def _init_from_data(self, data, dtype, shape, device, copy, pinned):
        if not hasattr(data, "__len__"):
            raise RuntimeError(f"Data must be a sequence or array, got scalar {data}")

        if hasattr(dtype, "_wp_scalar_type_"):
            dtype_shape = dtype._shape_
            dtype_ndim = len(dtype_shape)
            scalar_dtype = dtype._wp_scalar_type_
        else:
            dtype_shape = ()
            dtype_ndim = 0
            scalar_dtype = dtype

        try:
            # Performance note: try first, ask questions later
            device = warp._src.context.runtime.get_device(device)
        except Exception:
            # Fallback to using the public API for retrieving the device,
            # which takes take of initializing Warp if needed.
            device = warp._src.context.get_device(device)

        if device.is_cuda and hasattr(data, "__cuda_array_interface__"):
            desc = data.__cuda_array_interface__
            data_shape = desc.get("shape")
            data_strides = desc.get("strides")
            data_dtype_np = np.dtype(desc.get("typestr"))
            data_dtype = dtype_from_numpy(data_dtype_np)
            data_ptr = desc.get("data")[0]

            if dtype is Any:
                dtype = data_dtype
            else:
                # Warn if the data type is compatible with the requested dtype
                if not np_dtype_is_compatible(data_dtype_np, dtype):
                    log_warning(
                        f"The input data type {data_dtype_np} does not appear to be "
                        f"compatible with the requested dtype {dtype}. If "
                        "data-type sizes do not match, then this may lead to memory-access violations."
                    )

            if data_strides is None:
                data_strides = strides_from_shape(data_shape, data_dtype)

            data_ndim = len(data_shape)

            # determine shape and strides
            if shape is None:
                if dtype_ndim == 0:
                    # scalars
                    shape = data_shape
                    strides = data_strides
                else:
                    # vectors/matrices
                    if data_ndim >= dtype_ndim and data_shape[-dtype_ndim:] == dtype_shape:
                        # the inner shape matches exactly, check inner strides
                        if data_strides[-dtype_ndim:] != strides_from_shape(dtype._shape_, dtype._wp_scalar_type_):
                            raise RuntimeError(
                                f"The inner strides of the input array {data_strides} are not compatible with the requested data type {warp._src.context.type_str(dtype)}"
                            )
                        shape = data_shape[:-dtype_ndim] or (1,)
                        strides = data_strides[:-dtype_ndim] or (type_size_in_bytes(dtype),)
                    else:
                        # ensure inner strides are contiguous
                        if data_strides[-1] != type_size_in_bytes(data_dtype):
                            raise RuntimeError(
                                f"The inner strides of the input array {data_strides} are not compatible with the requested data type {warp._src.context.type_str(dtype)}"
                            )
                        # check if the innermost dim is a multiple of type length
                        if data_shape[-1] == dtype._length_:
                            shape = data_shape[:-1] or (1,)
                            strides = data_strides[:-1] or (type_size_in_bytes(dtype),)
                        elif data_shape[-1] % dtype._length_ == 0:
                            shape = (*data_shape[:-1], data_shape[-1] // dtype._length_)
                            strides = (*data_strides[:-1], data_strides[-1] * dtype._length_)
                        else:
                            raise RuntimeError(
                                f"The shape of the input array {data_shape} is not compatible with the requested data type {warp._src.context.type_str(dtype)}"
                            )
            else:
                # a shape was given, reshape if needed
                if dtype_ndim == 0:
                    # scalars
                    if shape == data_shape:
                        strides = data_strides
                    else:
                        # check if given shape is compatible
                        if math.prod(shape) != math.prod(data_shape):
                            raise RuntimeError(
                                f"The shape of the input array {data_shape} is not compatible with the requested shape {shape}"
                            )
                        # check if data is contiguous
                        if data_strides != strides_from_shape(data_shape, data_dtype):
                            raise RuntimeError(
                                f"The requested shape {shape} is not possible because the input array is not contiguous"
                            )
                        strides = strides_from_shape(shape, dtype)
                else:
                    # vectors/matrices
                    if data_ndim >= dtype_ndim and data_shape[-dtype_ndim:] == dtype_shape:
                        # the inner shape matches exactly, check outer shape
                        if shape == data_shape[:-dtype_ndim]:
                            strides = data_strides[:-dtype_ndim]
                        else:
                            # check if given shape is compatible
                            if math.prod(shape) != math.prod(data_shape[:-dtype_ndim]):
                                raise RuntimeError(
                                    f"The shape of the input array {data_shape} is not compatible with the requested shape {shape} and data type {warp._src.context.type_str(dtype)}"
                                )
                            # check if data is contiguous
                            if data_strides != strides_from_shape(data_shape, data_dtype):
                                raise RuntimeError(
                                    f"The requested shape {shape} is not possible because the input array is not contiguous"
                                )
                            strides = strides_from_shape(shape, dtype)
                    else:
                        # check if the innermost dim is a multiple of type length
                        if data_shape[-1] == dtype._length_:
                            if shape == data_shape[:-1]:
                                strides = data_strides[:-1]
                            else:
                                # check if given shape is compatible
                                if math.prod(shape) != math.prod(data_shape[:-1]):
                                    raise RuntimeError(
                                        f"The shape of the input array {data_shape} is not compatible with the requested shape {shape} and data type {warp._src.context.type_str(dtype)}"
                                    )
                                # check if data is contiguous
                                if data_strides != strides_from_shape(data_shape, data_dtype):
                                    raise RuntimeError(
                                        f"The requested shape {shape} is not possible because the input array is not contiguous"
                                    )
                                strides = strides_from_shape(shape, dtype)
                        elif data_shape[-1] % dtype._length_ == 0:
                            if shape == (*data_shape[:-1], data_shape[-1] // dtype._length_):
                                strides = (*data_strides[:-1], data_strides[-1] * dtype._length_)
                            else:
                                # check if given shape is compatible
                                if math.prod(shape) != math.prod((*data_shape[:-1], data_shape[-1] // dtype._length_)):
                                    raise RuntimeError(
                                        f"The shape of the input array {data_shape} is not compatible with the requested shape {shape} and data type {warp._src.context.type_str(dtype)}"
                                    )
                                # check if data is contiguous
                                if data_strides != strides_from_shape(data_shape, data_dtype):
                                    raise RuntimeError(
                                        f"The requested shape {shape} is not possible because the input array is not contiguous"
                                    )
                                strides = strides_from_shape(shape, dtype)
                        else:
                            raise RuntimeError(
                                f"The shape of the input array {data_shape} is not compatible with the requested data type {warp._src.context.type_str(dtype)} and requested shape {shape}"
                            )

            self._init_from_ptr(data_ptr, dtype, shape, strides, None, device, False, None)

            # keep a ref to the source data to keep allocation alive
            self._ref = data
            return

        # Whether to convert the composite values in the data before NumPy reads it: always
        # before Python 3.12, where NumPy would read float16 and bfloat16 ones as their stored
        # bits, and from then on only for sequences of them, which get copied in a single pass.
        if isinstance(data, np.ndarray):
            convert_composites = False
        elif _NUMPY_READS_BIT_CONVERTED_FLOATS and (type(data) is list or type(data) is tuple):
            # Sequences of composite values start with one, or with a nested sequence.
            first = data[0] if data else None
            if isinstance(first, (list, tuple)):
                first = first[0] if first else None
            convert_composites = isinstance(first, (ctypes.Array, list, tuple))
        else:
            convert_composites = True

        # convert input data to ndarray (handles lists, tuples, etc.) and determine dtype
        if dtype is Any:
            # infer dtype from data
            try:
                arr = np.asarray(_convert_composites_to_numpy(data) if convert_composites else data)
            except Exception as e:
                raise RuntimeError(f"Failed to convert input data to an array: {e}") from e
            dtype = np_dtype_to_warp_type.get(arr.dtype)
            if dtype is None:
                # Check for ml_dtypes.bfloat16 (not in the static map)
                ml_bf16 = _get_ml_dtypes_bfloat16()
                if ml_bf16 is not None and arr.dtype == ml_bf16:
                    dtype = bfloat16
                    arr = arr.view(np.uint16)
                else:
                    raise RuntimeError(f"Unsupported input data dtype: {arr.dtype}")
        elif is_native_type(dtype):
            npdtype = np.dtype(dtype)
            if isinstance(data, np.ndarray):
                if dtype._wp_native_type_.fields is None:
                    valid_source_dtype = (
                        data.dtype.kind == "V"
                        and data.dtype.fields is None
                        and data.dtype.itemsize == ctypes.sizeof(dtype)
                    )
                else:
                    valid_source_dtype = data.dtype == npdtype or data.dtype == np.dtype(npdtype.descr)
                if not valid_source_dtype:
                    expected_dtype = (
                        np.dtype(f"V{ctypes.sizeof(dtype)}") if dtype._wp_native_type_.fields is None else npdtype
                    )
                    raise RuntimeError(
                        f"Invalid source data type for native array, expected {expected_dtype}, got {data.dtype}"
                    )
                arr = data
            elif isinstance(data, (list, tuple)):
                try:
                    values = (
                        native_value_to_ctype(value, dtype) if is_native_type(type(value)) else value for value in data
                    )
                    ctype_arr = (dtype * len(data))(*values)
                    arr = np.frombuffer(ctype_arr, dtype=npdtype)
                except Exception as e:
                    raise RuntimeError(
                        f"Error while trying to construct Warp array from a sequence of {dtype.__name__} values: {e}"
                    ) from e
            else:
                raise RuntimeError(
                    "Invalid data argument for a native array, expected a sequence of ctypes values "
                    "or a NumPy structured array"
                )
        elif isinstance(dtype, warp._src.codegen.Struct):
            if isinstance(data, np.ndarray):
                # construct from numpy structured array
                if data.dtype != dtype.numpy_dtype():
                    raise RuntimeError(
                        f"Invalid source data type for array of structs, expected {dtype.numpy_dtype()}, got {data.dtype}"
                    )
                arr = data
            elif isinstance(data, (list, tuple)):
                # construct from a sequence of structs
                try:
                    # convert each struct instance to its corresponding ctype
                    ctype_list = [v.__ctype__() for v in data]
                    # convert the list of ctypes to a contiguous ctypes array
                    ctype_arr = (dtype.ctype * len(ctype_list))(*ctype_list)
                    # convert to numpy
                    arr = np.frombuffer(ctype_arr, dtype=dtype.ctype)
                except Exception as e:
                    raise RuntimeError(
                        f"Error while trying to construct Warp array from a sequence of Warp structs: {e}"
                    ) from e
            else:
                raise RuntimeError(
                    "Invalid data argument for array of structs, expected a sequence of structs or a NumPy structured array"
                )
        elif hasattr(dtype, "_wp_ctype_"):
            # texture types (Texture2D, Texture3D) have _wp_ctype_ pointing to their ctypes struct
            if isinstance(data, (list, tuple)):
                # construct from a sequence of textures
                try:
                    # convert each texture instance to its corresponding ctype
                    ctype_list = [v.__ctype__() for v in data]
                    # convert the list of ctypes to a contiguous ctypes array
                    ctype_arr = (dtype._wp_ctype_ * len(ctype_list))(*ctype_list)
                    # convert to numpy
                    arr = np.frombuffer(ctype_arr, dtype=dtype._wp_ctype_)
                except Exception as e:
                    raise RuntimeError(
                        f"Error while trying to construct Warp array from a sequence of textures: {e}"
                    ) from e
            else:
                raise RuntimeError(
                    f"Invalid data argument for array of {dtype.__name__}, expected a sequence of texture objects"
                )
        else:
            # convert input data to the given dtype
            npdtype = warp_type_to_np_dtype.get(scalar_dtype)
            if npdtype is None:
                raise RuntimeError(
                    f"Failed to convert input data to an array with Warp type {warp._src.context.type_str(dtype)}"
                )
            try:
                if scalar_dtype is bfloat16:
                    # bfloat16 is stored as uint16 internally. When the input data is already
                    # uint16 (e.g. pre-encoded bfloat16 bits from a numpy array), use it directly.
                    # Also accept ml_dtypes.bfloat16 arrays directly via view.
                    # Otherwise, convert float values to their bfloat16 bit representation rather
                    # than just truncating to integer.
                    ml_bf16 = _get_ml_dtypes_bfloat16()
                    if isinstance(data, np.ndarray) and data.dtype == np.uint16:
                        arr = data
                    elif ml_bf16 is not None and isinstance(data, np.ndarray) and data.dtype == ml_bf16:
                        arr = data.view(np.uint16)
                    else:
                        arr = _np_float32_to_bfloat16_bits(
                            np.asarray(
                                _convert_composites_to_numpy(data, np.float32) if convert_composites else data,
                                dtype=np.float32,
                            )
                        )
                else:
                    arr = np.asarray(
                        _convert_composites_to_numpy(data, npdtype) if convert_composites else data, dtype=npdtype
                    )
            except Exception as e:
                raise RuntimeError(f"Failed to convert input data to an array with type {npdtype}: {e}") from e

        # determine whether the input needs reshaping
        target_npshape = None
        if shape is not None:
            target_npshape = (*shape, *dtype_shape)
        elif dtype_ndim > 0:
            # prune inner dimensions of length 1
            while arr.ndim > 1 and arr.shape[-1] == 1:
                arr = np.squeeze(arr, axis=-1)
            # if the inner dims don't match exactly, check if the innermost dim is a multiple of type length
            if arr.ndim < dtype_ndim or arr.shape[-dtype_ndim:] != dtype_shape:
                if arr.shape[-1] == dtype._length_:
                    target_npshape = (*arr.shape[:-1], *dtype_shape)
                elif arr.shape[-1] % dtype._length_ == 0:
                    target_npshape = (*arr.shape[:-1], arr.shape[-1] // dtype._length_, *dtype_shape)
                else:
                    if dtype_ndim == 1:
                        raise RuntimeError(
                            f"The inner dimensions of the input data are not compatible with the requested vector type {warp._src.context.type_str(dtype)}: expected an inner dimension that is a multiple of {dtype._length_}"
                        )
                    else:
                        raise RuntimeError(
                            f"The inner dimensions of the input data are not compatible with the requested matrix type {warp._src.context.type_str(dtype)}: expected inner dimensions {dtype._shape_} or a multiple of {dtype._length_}"
                        )

        if target_npshape is not None:
            try:
                arr = arr.reshape(target_npshape)
            except Exception as e:
                raise RuntimeError(
                    f"Failed to reshape the input data to the given shape {shape} and type {warp._src.context.type_str(dtype)}: {e}"
                ) from e

        # determine final shape and strides
        if dtype_ndim > 0:
            # make sure the inner dims are contiguous for vector/matrix types
            scalar_size = type_size_in_bytes(dtype._wp_scalar_type_)
            inner_contiguous = arr.strides[-1] == scalar_size
            if inner_contiguous and dtype_ndim > 1:
                inner_contiguous = arr.strides[-2] == scalar_size * dtype_shape[-1]

            if not inner_contiguous:
                arr = np.ascontiguousarray(arr)

            shape = arr.shape[:-dtype_ndim] or (1,)
            strides = arr.strides[:-dtype_ndim] or (type_size_in_bytes(dtype),)
        else:
            shape = arr.shape or (1,)
            strides = arr.strides or (type_size_in_bytes(dtype),)

        try:
            # Performance note: try first, ask questions later
            device = warp._src.context.runtime.get_device(device)
        except Exception:
            # Fallback to using the public API for retrieving the device,
            # which takes take of initializing Warp if needed.
            device = warp._src.context.get_device(device)

        if device.is_cpu and not copy and not pinned:
            # reference numpy memory directly
            self._init_from_ptr(arr.ctypes.data, dtype, shape, strides, None, device, False, None)
            # keep a ref to the source array to keep allocation alive
            self._ref = arr
        else:
            # copy data into a new array
            self._init_new(dtype, shape, None, device, pinned)
            runtime = warp._src.context.runtime
            if arr.flags.c_contiguous and runtime._apic_capture is None:
                # The new array is contiguous too, so copy the bytes directly rather than
                # through a temporary source array and the general-purpose copy.
                if self.capacity:
                    if device.is_cuda:
                        result = runtime.core.wp_memcpy_h2d(
                            device.context, self.ptr, arr.ctypes.data, self.capacity, device.stream.cuda_stream
                        )
                    else:
                        result = runtime.core.wp_memcpy_h2h(self.ptr, arr.ctypes.data, self.capacity)
                    if not result:
                        raise RuntimeError(f"Warp copy error: {runtime.get_error_string()}")
            else:
                src = array(
                    ptr=arr.ctypes.data,
                    dtype=dtype,
                    shape=shape,
                    strides=strides,
                    device="cpu",
                    copy=False,
                )
                # The converted data owns the source's storage: a CPU graph that records
                # the copy must keep it alive, rather than replay from freed memory.
                src._ref = arr
                warp.copy(self, src)

    @classmethod
    def _wrap_ptr(cls, ptr, dtype, shape, strides, device, pinned) -> array:
        """Return an array that aliases ``ptr``, skipping the constructor's argument checks.

        Builds the array that ``array(ptr=ptr, dtype=dtype, shape=shape, strides=strides, copy=False, device=device,
        pinned=pinned)`` builds, with the same attributes set in the same order, at a fraction of the cost. The caller
        must have validated the arguments: ``shape`` is a tuple of 1 to ``ARRAY_MAX_DIMS`` Python ints in
        ``[0, 2**31)``, ``strides`` is ``None`` or a tuple of ``len(shape)`` byte strides, ``dtype`` is a Warp scalar
        type, and ``device`` is a :class:`Device`.
        """
        a = object.__new__(cls)
        # the attributes that __new__() and then __init__() set before _init_from_ptr(), in the same order
        a.deleter = None
        a._memory_kind = None
        a.ctype = None
        a._requires_grad = False
        a._retain_grad = False
        a._grad = None
        a._array_interface = None
        a.is_transposed = False
        a._ref = None
        a._storage_base_ptr = None
        a._storage_nbytes = None
        a._set_ptr_fields(ptr, dtype, shape, strides, None, device, pinned, None)
        # what mark_init() sets
        a._is_read = False
        return a

    def _init_from_ptr(self, ptr, dtype, shape, strides, capacity, device, pinned, deleter):
        try:
            # Performance note: try first, ask questions later
            device = warp._src.context.runtime.get_device(device)
        except Exception:
            # Fallback to using the public API for retrieving the device,
            # which takes take of initializing Warp if needed.
            device = warp._src.context.get_device(device)

        check_array_shape(shape)
        self._set_ptr_fields(ptr, dtype, shape, strides, capacity, device, pinned, deleter)

    def _set_ptr_fields(self, ptr, dtype, shape, strides, capacity, device, pinned, deleter):
        """Set the fields of an array that aliases the memory at ``ptr``, from arguments already validated."""
        ndim = len(shape)
        dtype_size = _type_size_cache.get(dtype)
        if dtype_size is None:
            dtype_size = type_size_in_bytes(dtype)

        # compute size and contiguous strides
        # Performance note: we could use strides_from_shape() here, but inlining it, with the most common numbers of
        # dimensions unrolled, is faster.
        if ndim == 1:
            size = shape[0]
            contiguous_strides = (dtype_size,)
        elif ndim == 2:
            size = shape[0] * shape[1]
            contiguous_strides = (shape[1] * dtype_size, dtype_size)
        else:
            contiguous_strides = [None] * ndim
            i = ndim - 1
            contiguous_strides[i] = dtype_size
            size = shape[i]
            while i > 0:
                contiguous_strides[i - 1] = contiguous_strides[i] * shape[i]
                i -= 1
                size *= shape[i]
            contiguous_strides = tuple(contiguous_strides)

        if strides is None:
            strides = contiguous_strides
            is_contiguous = True
            if capacity is None:
                capacity = size * dtype_size
        else:
            strides = tuple(strides)
            is_contiguous = strides == contiguous_strides
            if capacity is None:
                capacity = shape[0] * strides[0]

        # Performance note: read the device property and the enum once.
        is_cpu = device.is_cpu
        if is_cpu:
            memory_kind = warp._src.context.MemoryKind
            memory_kind = memory_kind.PINNED if pinned else memory_kind.HOST
        else:
            pinned = False
            memory_kind = None

        self.dtype = dtype
        self.ndim = ndim
        self.size = size
        self.capacity = capacity
        self.shape = shape
        self.strides = strides
        self.ptr = ptr
        self.device = device
        self.pinned = pinned
        self.is_contiguous = is_contiguous
        self.deleter = deleter
        self._memory_kind = memory_kind

    def _init_new(self, dtype, shape, strides, device, pinned):
        try:
            # Performance note: try first, ask questions later
            device = warp._src.context.runtime.get_device(device)
        except Exception:
            # Fallback to using the public API for retrieving the device,
            # which takes take of initializing Warp if needed.
            device = warp._src.context.get_device(device)

        check_array_shape(shape)
        ndim = len(shape)
        dtype_size = type_size_in_bytes(dtype)

        # compute size and contiguous strides
        # Performance note: we could use strides_from_shape() here, but inlining it is faster.
        contiguous_strides = [None] * ndim
        i = ndim - 1
        contiguous_strides[i] = dtype_size
        size = shape[i]
        while i > 0:
            contiguous_strides[i - 1] = contiguous_strides[i] * shape[i]
            i -= 1
            size *= shape[i]
        contiguous_strides = tuple(contiguous_strides)

        if strides is None:
            strides = contiguous_strides
            is_contiguous = True
            capacity = size * dtype_size
        else:
            strides = tuple(strides)
            if len(strides) != ndim:
                raise ValueError(f"Invalid number of strides, expected {ndim} strides, got {len(strides)}")
            is_contiguous = strides == contiguous_strides

            if any(stride < 0 for stride in strides):
                raise NotImplementedError("Negative strides are not supported for newly allocated arrays.")
            elif size == 0:
                capacity = 0
            else:
                max_offset = sum((dim - 1) * stride for dim, stride in zip(shape, strides, strict=True))
                capacity = max_offset + dtype_size

        allocator = device.get_allocator(pinned=pinned)
        allocator_memory_kind = getattr(allocator, "memory_kind", None)
        if not isinstance(allocator_memory_kind, warp._src.context.MemoryKind):
            allocator_memory_kind = None

        # Resolve the deallocate callable before allocating so a bad descriptor/__getattr__
        # cannot leak a freshly-allocated pointer between allocate() and self.deleter assignment.
        deleter = allocator.deallocate

        if capacity > 0:
            if device.is_cuda:
                with device.context_guard:
                    ptr = allocator.allocate(capacity)
            else:
                ptr = allocator.allocate(capacity)
        else:
            ptr = None

        self.dtype = dtype
        self.ndim = ndim
        self.size = size
        self.capacity = capacity
        self.shape = shape
        self.strides = strides
        self.ptr = ptr
        self.device = device
        self.pinned = pinned if device.is_cpu else False
        self.is_contiguous = is_contiguous
        self.deleter = deleter
        self._allocator = allocator
        self._memory_kind = allocator_memory_kind
        # Only the parent CUDA graph's allocation nodes produce transient APIC
        # regions. Conditional callbacks allocate persistent backing outside the
        # graph, so capture_save must snapshot them like pre-capture arrays. Classify
        # at allocation time: an empty callback array may first be tracked later,
        # after the parent capture has resumed. Capture IDs are stable across a
        # graph's pause/resume, including after a conditional body finishes.
        _apic = warp._src.context._get_apic_capture_for_device(device)
        self._apic_capture_origin = None
        if _apic is not None and device.is_cuda:
            with device.context_guard:
                capture_id = warp._src.context.runtime.core.wp_cuda_stream_get_capture_id(device.stream.cuda_stream)
            if capture_id == _apic._cuda_capture_id:
                self._apic_capture_origin = _apic.apic_state

    def _init_annotation(self, dtype, ndim):
        self.dtype = dtype
        self.ndim = ndim
        self.size = 0
        self.capacity = 0
        self.shape = (0,) * ndim
        self.strides = (0,) * ndim
        self.ptr = None
        self.device = None
        self.pinned = False
        self.is_contiguous = False
        self._memory_kind = None

    def __del__(self):
        # Skip deallocation for partially-initialized arrays (e.g. when allocation failed)
        # and for zero-size arrays which were never allocated.
        if not hasattr(self, "device") or self.device is None or self.ptr is None or self.deleter is None:
            return
        try:
            allocator = getattr(self, "_allocator", None)
            if allocator is not None and not getattr(allocator, "deallocate_requires_context_guard", True):
                self.deleter(self.ptr, self.capacity)
            else:
                with self.device.context_guard:
                    self.deleter(self.ptr, self.capacity)
        except (TypeError, AttributeError):
            # Suppress TypeError and AttributeError when callables become None during shutdown
            pass

    @property
    def __array__(self):
        # raising an AttributeError here makes hasattr() return False, so CPU arrays keep converting through
        # __array_interface__
        if self.device is not None and self.device.is_cpu:
            raise AttributeError(f"__array__ not supported because device is {self.device}")

        # NumPy calls the value returned by this property, so return a function that raises the error
        def reject(dtype=None, copy=None):
            raise TypeError(
                f"Warp does not support implicit NumPy conversion for arrays on device {self.device}. "
                "Call array.numpy() explicitly to obtain a NumPy array."
            )

        return reject

    @property
    def __array_interface__(self):
        # raising an AttributeError here makes hasattr() return False
        if self.device is None or not self.device.is_cpu:
            raise AttributeError(f"__array_interface__ not supported because device is {self.device}")

        if self._array_interface is None:
            # get flat shape (including type shape)
            if isinstance(self.dtype, warp._src.codegen.Struct):
                # struct
                arr_shape = self.shape
                arr_strides = self.strides
                descr = self.dtype.numpy_dtype()
            elif is_native_type(self.dtype):
                arr_shape = self.shape
                arr_strides = self.strides
                descr = np.dtype(self.dtype).descr if self.dtype._wp_native_type_.fields is not None else None
            elif issubclass(self.dtype, ctypes.Array):
                # vector type, flatten the dimensions into one tuple
                arr_shape = (*self.shape, *self.dtype._shape_)
                dtype_strides = strides_from_shape(self.dtype._shape_, self.dtype._type_)
                arr_strides = (*self.strides, *dtype_strides)
                descr = None
            else:
                # scalar type
                arr_shape = self.shape
                arr_strides = self.strides
                descr = None

            if self.ptr:
                data_ptr = self.ptr
            elif self.size == 0:
                data_ptr = ctypes.addressof(_ARRAY_INTERFACE_EMPTY_DATA)
            else:
                data_ptr = 0

            self._array_interface = {
                "data": (data_ptr, False),
                "shape": tuple(arr_shape),
                "strides": tuple(arr_strides),
                "typestr": type_typestr(self.dtype),
                "descr": descr,  # optional description of structured array layout
                "version": 3,
            }

        return self._array_interface

    @property
    def __cuda_array_interface__(self):
        # raising an AttributeError here makes hasattr() return False
        if self.device is None or not self.device.is_cuda:
            raise AttributeError(f"__cuda_array_interface__ is not supported because device is {self.device}")

        if self._array_interface is None:
            # get flat shape (including type shape)
            if issubclass(self.dtype, ctypes.Array):
                # vector type, flatten the dimensions into one tuple
                arr_shape = (*self.shape, *self.dtype._shape_)
                dtype_strides = strides_from_shape(self.dtype._shape_, self.dtype._type_)
                arr_strides = (*self.strides, *dtype_strides)
            else:
                # scalar or struct type
                arr_shape = self.shape
                arr_strides = self.strides

            self._array_interface = {
                "data": (self.ptr if self.ptr is not None else 0, False),
                "shape": tuple(arr_shape),
                "strides": tuple(arr_strides),
                "typestr": type_typestr(self.dtype),
                "version": 2,
            }

        return self._array_interface

    def __dlpack__(self, stream=None):
        # See https://data-apis.org/array-api/2022.12/API_specification/generated/array_api.array.__dlpack__.html

        if self.device is None:
            raise RuntimeError("Array has no device assigned")

        # check if synchronization is needed
        if stream != -1:
            if self.device.is_cuda:
                # validate stream argument
                if stream is None:
                    stream = 1  # legacy default stream
                elif not isinstance(stream, int) or stream < -1:
                    raise TypeError("DLPack stream must None or an integer >= -1")

                # assume that the array is being used on its device's current stream
                array_stream = self.device.stream

                # Performance note: avoid wrapping the external stream in a temporary Stream object
                if stream != array_stream.cuda_stream:
                    warp._src.context.runtime.core.wp_cuda_stream_wait_stream(
                        stream, array_stream.cuda_stream, array_stream.cached_event.cuda_event, False
                    )
            elif self.device.is_cpu:
                # on CPU, stream must be None or -1
                if stream is not None:
                    raise TypeError("DLPack stream must be None or -1 for CPU device")

        return warp._src.dlpack.to_dlpack(self)

    def __dlpack_device__(self):
        # See https://data-apis.org/array-api/2022.12/API_specification/generated/array_api.array.__dlpack_device__.html

        if self.device is None:
            raise RuntimeError("Array has no device assigned")

        if self.device.is_cuda:
            return (warp._src.dlpack.DLDeviceType.kDLCUDA, self.device.ordinal)
        elif self.pinned:
            return (warp._src.dlpack.DLDeviceType.kDLCUDAHost, 0)
        else:
            return (warp._src.dlpack.DLDeviceType.kDLCPU, 0)

    def __len__(self):
        return self.shape[0]

    def __str__(self):
        if self.device is None:
            # for 'empty' arrays we just return the type information, these are used in kernel function signatures
            return f"array{self.dtype}"
        else:
            return str(self.numpy())

    def __repr__(self):
        return type_repr(self)

    @property
    def memory_kind(self):
        """Observed memory kind backing this array."""
        return warp._src.context._get_array_memory_kind(self)

    def __getitem__(self, key):
        if isinstance(key, int):
            if self.ndim == 1:
                raise RuntimeError("Item indexing is not supported on wp.array objects")
            key = [key]
        elif isinstance(key, (slice, array)):
            key = [key]
        elif isinstance(key, tuple):
            contains_slice = False
            contains_indices = False
            for k in key:
                if isinstance(k, slice):
                    contains_slice = True
                if isinstance(k, array):
                    contains_indices = True
            if not contains_slice and not contains_indices and len(key) == self.ndim:
                raise RuntimeError("Item indexing is not supported on wp.array objects")
        else:
            raise RuntimeError(f"Invalid index: {key}")

        new_key = []
        for i in range(0, len(key)):
            new_key.append(key[i])
        for _i in range(len(key), self.ndim):
            new_key.append(slice(None, None, None))
        key = tuple(new_key)

        new_shape = []
        new_strides = []
        ptr_offset = 0
        new_dim = self.ndim

        # maps dimension index to an array of indices, if given
        index_arrays = {}

        for idx, k in enumerate(key):
            if isinstance(k, slice):
                # operator.index() rejects non-integers, and turns NumPy integers into Python ints,
                # whose arithmetic can't wrap or overflow
                start = 0 if k.start is None else operator.index(k.start)
                stop = self.shape[idx] if k.stop is None else operator.index(k.stop)
                step = 1 if k.step is None else operator.index(k.step)
                if step == 0:
                    raise ValueError("slice step cannot be zero")
                if start < 0:
                    start = self.shape[idx] + start
                if stop < 0:
                    stop = self.shape[idx] + stop

                if start < 0 or start >= self.shape[idx]:
                    raise RuntimeError(f"Invalid indexing in slice: {start}:{stop}:{step}")
                if stop < 0 or stop > self.shape[idx]:
                    raise RuntimeError(f"Invalid indexing in slice: {start}:{stop}:{step}")
                if stop < start:
                    raise RuntimeError(f"Invalid indexing in slice: {start}:{stop}:{step}")

                # cast stride to int, since NumPy integer arithmetic would silently wrap
                # the new stride or the pointer offset
                stride = int(self.strides[idx])
                new_shape.append(-((stop - start) // -step))  # ceil division
                new_strides.append(stride * step)
                ptr_offset += stride * start

            elif isinstance(k, array):
                # note: index array properties will be checked during indexedarray construction
                index_arrays[idx] = k

                # shape and strides are unchanged for this dimension
                new_shape.append(self.shape[idx])
                new_strides.append(self.strides[idx])

            else:  # is int
                start = k
                if start < 0:
                    start = self.shape[idx] + start
                if start < 0 or start >= self.shape[idx]:
                    raise RuntimeError(f"Invalid indexing in slice: {k}")
                new_dim -= 1

                # cast stride to int to avoid Numpy int32 overflow when adding to large pointer addresses
                ptr_offset += int(self.strides[idx]) * start

        # handle grad
        if self.grad is not None:
            new_grad = array(
                ptr=self.grad.ptr + ptr_offset if self.grad.ptr is not None else None,
                dtype=self.grad.dtype,
                shape=tuple(new_shape),
                strides=tuple(new_strides),
                device=self.grad.device,
                pinned=self.grad.pinned,
            )
            # store back-ref to stop data being destroyed
            new_grad._ref = self.grad
        else:
            new_grad = None

        a = array(
            ptr=self.ptr + ptr_offset if self.ptr is not None else None,
            dtype=self.dtype,
            shape=tuple(new_shape),
            strides=tuple(new_strides),
            device=self.device,
            pinned=self.pinned,
            grad=new_grad,
        )

        # store back-ref to stop data being destroyed
        a._ref = self

        if index_arrays:
            indices = [None] * self.ndim
            for dim, index_array in index_arrays.items():
                indices[dim] = index_array
            return indexedarray(a, indices)
        else:
            return a

    # construct a C-representation of the array for passing to kernels
    def __ctype__(self):
        if self.ctype is None:
            data = 0 if self.ptr is None else ctypes.c_uint64(self.ptr)
            grad = 0 if self.grad is None or self.grad.ptr is None else ctypes.c_uint64(self.grad.ptr)
            flags = 0
            if self._retain_grad:
                flags |= ARRAY_FLAG_RETAIN_GRAD
            self.ctype = array_t(
                data=data, grad=grad, ndim=self.ndim, shape=self.shape, strides=self.strides, flags=flags
            )

        return self.ctype

    def __matmul__(self, other):
        """Matrix multiplication is not supported for wp.array objects."""
        if not is_array(other):
            return NotImplemented
        raise TypeError("Matrix multiplication (@) is not supported for wp.array objects. Use tile primitives instead.")

    def __rmatmul__(self, other):
        """Matrix multiplication is not supported for wp.array objects."""
        if not is_array(other):
            return NotImplemented
        raise TypeError("Matrix multiplication (@) is not supported for wp.array objects. Use tile primitives instead.")

    @property
    def grad(self):
        """Array that accumulates gradients for this array during the backward pass, or ``None``.

        Assigning an array also sets :attr:`requires_grad` to ``True``. The assigned array must have the same
        dtype, shape, strides, and device as this array. Assigning ``None`` removes the gradient array and sets
        :attr:`requires_grad` to ``False``.
        """
        return self._grad

    @grad.setter
    def grad(self, grad):
        if grad is None:
            self._grad = None
            self._requires_grad = False
        else:
            if is_native_type(self.dtype):
                raise ValueError("Native value-type arrays do not support automatic differentiation")
            # make sure the given gradient array is compatible
            if grad.dtype != self.dtype:
                raise ValueError(
                    f"The given gradient array is incompatible: expected dtype {self.dtype}, got {grad.dtype}"
                )
            if grad.shape != self.shape:
                raise ValueError(
                    f"The given gradient array is incompatible: expected shape {self.shape}, got {grad.shape}"
                )
            if grad.device != self.device:
                raise ValueError(
                    f"The given gradient array is incompatible: expected device {self.device}, got {grad.device}"
                )
            if grad.strides != self.strides:
                raise ValueError(
                    f"The given gradient array is incompatible: expected strides {self.strides}, got {grad.strides}"
                )
            self._grad = grad
            self._requires_grad = True

        # trigger re-creation of C-representation
        self.ctype = None

    @property
    def requires_grad(self):
        """Whether gradients are tracked for this array.

        Setting this to ``True`` allocates a zero-initialized :attr:`grad` array if none exists. Setting it to
        ``False`` removes :attr:`grad` and sets :attr:`retain_grad` to ``False``. See :class:`warp.Tape` for how
        gradients are recorded and propagated.
        """
        return self._requires_grad

    @requires_grad.setter
    def requires_grad(self, value: builtins.bool):
        if value and is_native_type(self.dtype):
            raise ValueError("Native value-type arrays do not support automatic differentiation")
        if value and self._grad is None:
            self._alloc_grad()
        elif not value:
            self._grad = None
            self._retain_grad = False

        self._requires_grad = value

        # trigger re-creation of C-representation
        self.ctype = None

    @property
    def retain_grad(self):
        """Whether the backward pass preserves this array's gradient instead of zeroing it.

        By default, the backward pass zeroes an element's gradient after propagating it through a write to that
        element, so only the final forward-pass write to each element receives the gradient. Set this to ``True``
        to keep the gradient of an intermediate or output array for inspection after the backward pass. Only do so
        when each element is written at most once during the forward pass; otherwise, gradients are double-counted.

        Raises:
            ValueError: If ``retain_grad`` is set to ``True`` while :attr:`requires_grad` is ``False``.
        """
        return self._retain_grad

    @retain_grad.setter
    def retain_grad(self, value: builtins.bool):
        if value and not self._requires_grad:
            raise ValueError("retain_grad=True requires requires_grad=True")
        self._retain_grad = value
        # trigger re-creation of C-representation
        self.ctype = None

    def _alloc_grad(self):
        self._grad = warp.zeros(
            dtype=self.dtype, shape=self.shape, strides=self.strides, device=self.device, pinned=self.pinned
        )

        # trigger re-creation of C-representation
        self.ctype = None

    @property
    def vars(self):
        # member attributes available during code-gen (e.g.: d = array.shape[0])
        return {
            "shape": warp._src.codegen.Var("shape", shape_t),
            "ptr": warp._src.codegen.Var("data", pointer_t(self.dtype)),
        }

    def mark_init(self):
        """Reset this array's read flag."""
        self._is_read = False

    def mark_read(self):
        """Mark this array as having been read from in a kernel or recorded function on the tape."""
        # no additional checks required: it is always safe to set an array to READ
        self._is_read = True

        # recursively update all parent arrays
        parent = self._ref
        while parent is not None:
            parent._is_read = True
            parent = parent._ref

    def mark_write(self, **kwargs):
        """Warn if this array is written to after it has been read from in a recorded launch.

        Attribute the warning by passing ``arg_name``/``kernel_name``/``filename``/``lineno``
        (kernel launch) or ``operation``/``filename``/``lineno`` (other writes).
        """
        if self._is_read:
            if "arg_name" in kwargs and "kernel_name" in kwargs and "filename" in kwargs and "lineno" in kwargs:
                log_warning(
                    f"Array {self} passed to argument {kwargs['arg_name']} in kernel {kwargs['kernel_name']} at {kwargs['filename']}:{kwargs['lineno']} is being written to but has already been read from in a previous launch. This may corrupt gradient computation in the backward pass."
                )
            elif "operation" in kwargs and "filename" in kwargs and "lineno" in kwargs:
                log_warning(
                    f"Array {self} is being written to by {kwargs['operation']} at {kwargs['filename']}:{kwargs['lineno']} but has already been read from in a previous launch. This may corrupt gradient computation in the backward pass."
                )
            else:
                log_warning(
                    f"Array {self} is being written to but has already been read from in a previous launch. This may corrupt gradient computation in the backward pass."
                )

    def _apic_ensure_tracked(self):
        """Register this array as a memory region if an APIC capture is active."""
        apic_capture = getattr(warp._src.context.runtime, "_apic_capture", None)
        if apic_capture is not None:
            apic_capture.track_array(self)

    def zero_(self):
        """Zero out the array entries."""
        if self.size == 0:
            # Skip the zero-byte memset, but still record the initialization:
            # otherwise verify_autograd_array_access keeps a stale "read" mark
            # on the empty array and a later guarded write reports a false
            # write-after-read.
            self.mark_init()
            return
        if self.is_contiguous:
            self._apic_ensure_tracked()
            # simple memset is usually faster than generic fill
            self.device.memset(self.ptr, 0, self.size * type_size_in_bytes(self.dtype))
        else:
            # fill_() tracks the array only once its descriptor is built, so a rejected
            # stride leaves an APIC capture untouched
            self.fill_(0)
        self.mark_init()

    def fill_(self, value):
        """Set all array entries to `value`

        args:
            value: The value to set every array entry to. Must be convertible to the array's ``dtype``.

        Raises:
            ValueError: If `value` cannot be converted to the array's ``dtype``.

        Examples:
            ``fill_()`` can take lists or other sequences when filling arrays of vectors or matrices.

            >>> arr = wp.zeros(2, dtype=wp.mat22)
            >>> arr.numpy()
            array([[[0., 0.],
                    [0., 0.]],
            <BLANKLINE>
                   [[0., 0.],
                    [0., 0.]]], dtype=float32)
            >>> arr.fill_([[1, 2], [3, 4]])
            >>> arr.numpy()
            array([[[1., 2.],
                    [3., 4.]],
            <BLANKLINE>
                   [[1., 2.],
                    [3., 4.]]], dtype=float32)
        """
        if self.size == 0:
            return

        # try to convert the given value to the array dtype
        try:
            if isinstance(self.dtype, warp._src.codegen.Struct):
                if isinstance(value, self.dtype.cls):
                    cvalue = value.__ctype__()
                elif value == 0:
                    # allow zero-initializing structs using default constructor
                    cvalue = self.dtype().__ctype__()
                else:
                    raise ValueError(
                        f"Invalid initializer value for struct {self.dtype.cls.__name__}, expected struct instance or 0"
                    )
            elif is_native_type(self.dtype):
                if not isinstance(value, self.dtype) and not is_native_type(type(value)) and value == 0:
                    cvalue = self.dtype()
                else:
                    cvalue = native_value_to_ctype(value, self.dtype)
            elif issubclass(self.dtype, ctypes.Array):
                # vector/matrix
                cvalue = self.dtype(value)
            else:
                # scalar
                if type(value) in scalar_types:
                    value = value.value
                if _is_bit_converted_float(self.dtype):
                    import_fn = float_to_half_bits if self.dtype is float16 else float_to_bfloat16_bits
                    cvalue = self.dtype._type_(import_fn(value))
                else:
                    cvalue = self.dtype._type_(value)
        except Exception as e:
            raise ValueError(f"Failed to convert the value to the array data type: {e}") from e

        cvalue_ptr = ctypes.pointer(cvalue)
        cvalue_size = ctypes.sizeof(cvalue)

        if self.is_contiguous:
            _check_fill_capturable(self.device, cvalue_size)
        else:
            _check_fill_capturable(self.device, cvalue_size, self.strides, self.dtype, value)
        # build the descriptor before tracking, so a rejected stride leaves the capture untouched
        carr = None if self.is_contiguous else self.__ctype__()
        self._apic_ensure_tracked()

        # prefer using memtile for contiguous arrays, because it should be faster than generic fill
        if self.is_contiguous:
            self.device.memtile(self.ptr, cvalue_ptr, cvalue_size, self.size)
        else:
            # During an APIC capture on this device, the native fill records an array-fill
            # operation: record-only on CPU, record-and-execute on CUDA.
            carr_ptr = ctypes.pointer(carr)

            if self.device.is_cuda:
                warp._src.context.runtime.core.wp_array_fill_device(
                    self.device.context, carr_ptr, ARRAY_TYPE_REGULAR, cvalue_ptr, cvalue_size
                )
            else:
                warp._src.context.runtime.core.wp_array_fill_host(carr_ptr, ARRAY_TYPE_REGULAR, cvalue_ptr, cvalue_size)

        self.mark_init()

    def assign(self, src):
        """Wrap ``src`` in an :class:`warp.array` if it is not already one and copy the contents to ``self``."""
        if is_array(src):
            warp.copy(self, src)
        else:
            warp.copy(self, array(data=src, dtype=self.dtype, copy=False, device="cpu"))

    def numpy(self, *, _suppress_bfloat16_warning=False):
        """Convert the array to a :class:`numpy.ndarray` (aliasing memory through the array interface protocol)
        If the array is on the GPU, a synchronous device-to-host copy (on the CUDA default stream) will be
        automatically performed to ensure that any outstanding work is completed.
        """
        # Determine if this array contains bfloat16 data (scalar or compound type)
        is_bf16 = self.dtype is bfloat16 or (
            isinstance(self.dtype, type)
            and issubclass(self.dtype, ctypes.Array)
            and self.dtype._wp_scalar_type_ is bfloat16
        )

        if is_bf16 and not _suppress_bfloat16_warning:
            ml_bf16 = _get_ml_dtypes_bfloat16()
            if ml_bf16 is None:
                log_warning(
                    "bfloat16 arrays are returned as np.uint16 (raw bit representation) "
                    "because NumPy does not natively support bfloat16. "
                    "Use wp.to_torch() or wp.to_jax() for frameworks that support bfloat16 natively, "
                    "or install ml-dtypes for a NumPy bfloat16 dtype.",
                    once=True,
                )

        if self.ptr:
            # use the CUDA default stream for synchronous behaviour with other streams
            with warp.ScopedStream(self.device.null_stream):
                a = self.to("cpu", requires_grad=False)
            # convert through __array_interface__
            # Note: this handles arrays of structs using `descr`, so the result will be a structured NumPy array
            result = np.asarray(a)
        else:
            # return an empty numpy array with the correct dtype and shape
            if isinstance(self.dtype, warp._src.codegen.Struct):
                npdtype = self.dtype.numpy_dtype()
                npshape = self.shape
            elif is_native_type(self.dtype):
                if self.dtype._wp_native_type_.fields is None:
                    npdtype = np.dtype(f"V{ctypes.sizeof(self.dtype)}")
                else:
                    npdtype = np.dtype(self.dtype)
                npshape = self.shape
            elif issubclass(self.dtype, ctypes.Array):
                npdtype = warp_type_to_np_dtype[self.dtype._wp_scalar_type_]
                npshape = (*self.shape, *self.dtype._shape_)
            else:
                npdtype = warp_type_to_np_dtype[self.dtype]
                npshape = self.shape
            result = np.empty(npshape, dtype=npdtype)

        # If ml_dtypes is available, view as bfloat16 instead of returning raw uint16
        if is_bf16:
            ml_bf16 = _get_ml_dtypes_bfloat16()
            if ml_bf16 is not None:
                result = result.view(ml_bf16)

        return result

    def cptr(self):
        """Return a ctypes cast of the array address.

        Notes:

        #. Only CPU arrays support this method.
        #. The array must be contiguous.
        #. Accesses to this object are **not** bounds checked.
        #. For ``float16`` types, a pointer to the internal ``uint16`` representation is returned.
        """
        if not self.ptr:
            return None

        if self.device != "cpu" or not self.is_contiguous:
            raise RuntimeError(
                "Accessing array memory through a ctypes ptr is only supported for contiguous CPU arrays."
            )

        if isinstance(self.dtype, warp._src.codegen.Struct):
            p = ctypes.cast(self.ptr, ctypes.POINTER(self.dtype.ctype))
        elif is_native_type(self.dtype):
            p = ctypes.cast(self.ptr, ctypes.POINTER(self.dtype))
        else:
            p = ctypes.cast(self.ptr, ctypes.POINTER(self.dtype._type_))

        # store backref to the underlying array to avoid it being deallocated
        p._ref = self

        return p

    def list(self):
        """Return a flattened list of items in the array as a Python list."""
        a = self.numpy(_suppress_bfloat16_warning=True)

        if isinstance(self.dtype, warp._src.codegen.Struct):
            # struct
            a = a.flatten()
            data = a.ctypes.data
            stride = a.strides[0]
            return [self.dtype.from_ptr(data + i * stride) for i in range(self.size)]
        elif is_native_type(self.dtype):
            a = a.flatten()
            stride = a.strides[0]
            return [self.dtype.from_buffer_copy(a, i * stride) for i in range(self.size)]
        elif issubclass(self.dtype, ctypes.Array):
            # vector/matrix - flatten, but preserve inner vector/matrix dimensions
            a = a.reshape((self.size, *self.dtype._shape_))
            data = a.ctypes.data
            stride = a.strides[0]
            return [self.dtype.from_ptr(data + i * stride) for i in range(self.size)]
        elif self.dtype is bfloat16:
            # When ml_dtypes is available, .numpy() returns ml_dtypes.bfloat16 values
            # that can be converted to float directly. Otherwise, it returns uint16 (raw bits)
            # that need bit-level conversion.
            ml_bf16 = _get_ml_dtypes_bfloat16()
            if ml_bf16 is not None:
                return [bfloat16(float(x)) for x in a.flatten()]
            return [bfloat16(bfloat16_bits_to_float(int(x))) for x in a.flatten()]
        else:
            # scalar
            return a.flatten().tolist()

    def to(self, device, requires_grad=None):
        """Return a Warp array with this array's data moved to the specified device, no-op if already on device."""
        device = warp.get_device(device)
        if self.device == device:
            return self
        else:
            return warp.clone(self, device=device, requires_grad=requires_grad)

    def flatten(self):
        """Return a zero-copy view of the array collapsed to 1-D. Only supported for contiguous arrays."""
        if self.ndim == 1:
            return self

        if not self.is_contiguous:
            raise RuntimeError("Flattening non-contiguous arrays is unsupported.")

        a = array(
            ptr=self.ptr,
            dtype=self.dtype,
            shape=(self.size,),
            device=self.device,
            pinned=self.pinned,
            copy=False,
            grad=None if self.grad is None else self.grad.flatten(),
        )

        # transfer read flag
        a._is_read = self._is_read

        # store back-ref to stop data being destroyed
        a._ref = self
        return a

    def reshape(self, shape):
        """Return a reshaped array. Only supported for contiguous arrays.

        Args:
            shape : An int or tuple of ints specifying the shape of the returned array.
        """
        if not self.is_contiguous:
            raise RuntimeError("Reshaping non-contiguous arrays is unsupported.")

        # convert shape to tuple
        if shape is None:
            raise RuntimeError("shape parameter is required.")
        if isinstance(shape, int):
            shape = (shape,)
        elif not isinstance(shape, tuple):
            shape = tuple(shape)

        if len(shape) > ARRAY_MAX_DIMS:
            raise RuntimeError(
                f"Arrays may only have {ARRAY_MAX_DIMS} dimensions maximum, trying to create array with {len(shape)} dims."
            )

        # check for -1 dimension and reformat
        if -1 in shape:
            idx = self.size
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
            new_shape[idx] = int(self.size / denom)
            shape = tuple(new_shape)

        size = 1
        for d in shape:
            size *= d

        if size != self.size:
            raise RuntimeError(
                f"cannot reshape array of shape {self.shape} (size {self.size}) into shape {shape} (size {size})"
            )

        a = array(
            ptr=self.ptr,
            dtype=self.dtype,
            shape=shape,
            strides=None,
            device=self.device,
            pinned=self.pinned,
            copy=False,
            grad=None if self.grad is None else self.grad.reshape(shape),
        )

        # transfer read flag
        a._is_read = self._is_read

        # store back-ref to stop data being destroyed
        a._ref = self
        return a

    def view(self, dtype):
        """Return a zero-copy view of this array's memory with a different data type.
        The array's contents are not modified in any way.

        Args:
            dtype: The desired data type.

        If ``dtype`` has the same byte size as the array's ``dtype``, the result is an array with
        the same shape and strides and the new ``dtype``.

        This method can also be used to convert between vector, matrix, and scalar types,
        in which case the resulting shape and strides are adjusted as needed.

        Example:
            Simple views (same dtype size)::

                # view an array of signed integers as unsigned integers
                ai = wp.ones(10, dtype=wp.int32)
                au = ai.view(wp.uint32)

                # reinterpret legacy object ID storage (illustrative IDs, not valid resources)
                ids = wp.array([1, 2], dtype=wp.uint64)
                handles = ids.view(wp.handle)

                # view an array of vec4 as quat or mat22
                av = wp.ones(10, dtype=wp.vec4)
                aq = av.view(wp.quat)
                am = av.view(wp.mat22)

                # view 4-byte vectors as a single unsigned integer
                rgba = wp.ones(10, dtype=wp.vec4ub)
                color = rgba.view(wp.uint32)

            Vector/matrix to scalar views::

                av = wp.ones(10, dtype=wp.vec4)
                am = wp.ones(10, dtype=wp.mat33)
                avf = av.view(float)  # shape (10, 4)
                amf = am.view(float)  # shape (10, 3, 3)

            Scalar to vector/matrix views::

                avf = wp.ones((10, 4), dtype=float)
                amf = wp.ones((10, 3, 3), dtype=float)
                av = avf.view(wp.vec4)  # shape (10,)
                am = amf.view(wp.mat33)  # shape (10,)
        """
        if type_size_in_bytes(dtype) == type_size_in_bytes(self.dtype):
            # a simple "reinterpret cast"
            result_shape = self.shape
            result_strides = self.strides
        elif type_is_scalar(dtype) and hasattr(self.dtype, "_wp_scalar_type_"):
            # cast from vec/mat type to scalar type
            if type_size_in_bytes(dtype) == type_size_in_bytes(self.dtype._wp_scalar_type_):
                result_shape = (*self.shape, *self.dtype._shape_)
                result_strides = (*self.strides, *strides_from_shape(self.dtype._shape_, self.dtype._wp_scalar_type_))
            else:
                raise TypeError(
                    f"cannot create an array view with dtype {type_repr(dtype)} "
                    f"from source dtype {type_repr(self.dtype)}: source scalar dtype "
                    f"{type_repr(self.dtype._wp_scalar_type_)} has size "
                    f"{type_size_in_bytes(self.dtype._wp_scalar_type_)} bytes, "
                    f"but target dtype has size {type_size_in_bytes(dtype)} bytes"
                )
        elif type_is_scalar(self.dtype) and hasattr(dtype, "_wp_scalar_type_"):
            # cast from scalar type to vec/mat type
            if type_size_in_bytes(self.dtype) == type_size_in_bytes(dtype._wp_scalar_type_):
                # ensure that the shape and strides are compatible with the requested vec/mat type
                dtype_ndim = len(dtype._shape_)
                if self.ndim < dtype_ndim or self.shape[-dtype_ndim:] != dtype._shape_:
                    raise RuntimeError(
                        f"The shape of the source array {self.shape} is not compatible with the requested data type {warp._src.context.type_str(dtype)}"
                    )
                if self.strides[-dtype_ndim:] != strides_from_shape(dtype._shape_, dtype._wp_scalar_type_):
                    raise RuntimeError(
                        f"The inner strides of the source array {self.strides} are not compatible with the requested data type {warp._src.context.type_str(dtype)}"
                    )
                # Corner case: if the array contains a single vector or matrix, the result would be a 0-dimensional array,
                # which is not supported in Warp currently. In this case, we return a 1D array with one element.
                result_shape = self.shape[:-dtype_ndim] or (1,)
                result_strides = self.strides[:-dtype_ndim] or (type_size_in_bytes(dtype),)
            else:
                raise TypeError(
                    f"cannot create an array view with dtype {type_repr(dtype)} "
                    f"from source dtype {type_repr(self.dtype)}: source dtype has size "
                    f"{type_size_in_bytes(self.dtype)} bytes, but target scalar dtype "
                    f"{type_repr(dtype._wp_scalar_type_)} has size "
                    f"{type_size_in_bytes(dtype._wp_scalar_type_)} bytes"
                )
        else:
            raise TypeError(
                f"cannot create an array view with dtype {type_repr(dtype)} "
                f"from source dtype {type_repr(self.dtype)}: source dtype has size "
                f"{type_size_in_bytes(self.dtype)} bytes, but target dtype has size "
                f"{type_size_in_bytes(dtype)} bytes"
            )

        a = array(
            ptr=self.ptr,
            dtype=dtype,
            shape=result_shape,
            strides=result_strides,
            device=self.device,
            pinned=self.pinned,
            copy=False,
            grad=None if self.grad is None else self.grad.view(dtype),
        )

        # transfer read flag
        a._is_read = self._is_read

        a._ref = self
        return a

    def contiguous(self):
        """Return a contiguous array with this array's data. No-op if array is already contiguous."""
        if self.is_contiguous:
            return self

        a = warp.empty_like(self)
        warp.copy(a, self)
        return a

    def transpose(self, axes=None):
        """Return a zero-copy view of the array with axes transposed.

        Note: The transpose operation will return an array with a non-contiguous access pattern.

        Args:
            axes: Specifies how the axes are permuted. If not specified, the axes order will be reversed.
        """
        # noop if 1d array
        if self.ndim == 1:
            return self

        if axes is None:
            # reverse the order of the axes
            axes = range(self.ndim)[::-1]
        elif len(axes) != len(self.shape):
            raise RuntimeError("Length of parameter axes must be equal in length to array shape")

        shape = []
        strides = []
        for a in axes:
            if not isinstance(a, int):
                raise RuntimeError(f"axis index {a} is not of type int")
            if a >= len(self.shape):
                raise RuntimeError(f"axis index {a} must be smaller than the number of axes in array")
            shape.append(self.shape[a])
            strides.append(self.strides[a])

        a = array(
            ptr=self.ptr,
            dtype=self.dtype,
            shape=tuple(shape),
            strides=tuple(strides),
            device=self.device,
            pinned=self.pinned,
            copy=False,
            grad=None if self.grad is None else self.grad.transpose(axes=axes),
        )

        a.is_transposed = not self.is_transposed

        # transfer read flag
        a._is_read = self._is_read

        a._ref = self
        return a

    def ipc_handle(self) -> bytes:
        """Return an IPC handle of the array as a 64-byte ``bytes`` object

        :func:`from_ipc_handle` can be used with this handle in another process
        to obtain a :class:`array` that shares the same underlying memory
        allocation.

        IPC is currently only supported on Linux.
        Additionally, IPC is only supported for arrays allocated using
        the default memory allocator.

        :class:`Event` objects created with the ``interprocess=True`` argument
        may similarly be shared between processes to synchronize GPU work.

        Example:
            Temporarily using the default memory allocator to allocate an array
            and get its IPC handle::

                with wp.ScopedMempool("cuda:0", False):
                    test_array = wp.full(1024, value=42.0, dtype=wp.float32, device="cuda:0")
                    ipc_handle = test_array.ipc_handle()

        Raises:
            RuntimeError: The array is not associated with a CUDA device.
            RuntimeError: The CUDA device does not appear to support IPC.
            RuntimeError: The array was allocated using the :ref:`mempool memory allocator <mempool_allocators>`.
            RuntimeError: The array was allocated using the managed-memory allocator.
            RuntimeError: The array wraps external CUDA memory.
            RuntimeError: The array is a view into another allocation.
        """

        if self.device is None or not self.device.is_cuda:
            raise RuntimeError("IPC requires a CUDA device")

        memory_kind = warp._src.context._get_array_memory_kind(self)
        if memory_kind == warp._src.context.MemoryKind.CUDA_MANAGED:
            raise RuntimeError("IPC is not supported for managed-memory arrays")
        elif self.device.is_ipc_supported is False:
            raise RuntimeError("IPC does not appear to be supported on this CUDA device")

        if memory_kind == warp._src.context.MemoryKind.CUDA_MEMPOOL:
            raise RuntimeError(
                "Currently, IPC is only supported for arrays using the default memory allocator.\n"
                "See https://nvidia.github.io/warp/stable/user_guide/execution_and_performance/"
                "memory_management.html#configuration for instructions on how to disable\n"
                f"the mempool allocator on device {self.device}."
            )
        elif getattr(self, "_ref", None) is not None:
            raise RuntimeError("IPC is not supported for array views")
        elif not isinstance(getattr(self, "_allocator", None), warp._src.context.CudaDefaultAllocator):
            raise RuntimeError("IPC is not supported for externally wrapped arrays")

        # Allocate a buffer for the data (64-element char array)
        ipc_handle_buffer = (ctypes.c_char * 64)()

        warp._src.context.runtime.core.wp_cuda_ipc_get_mem_handle(self.ptr, ipc_handle_buffer)

        return ipc_handle_buffer.raw


register_api_method(array, "__init__")


# aliases for arrays with small dimensions
class array1d(Array[DType, NDim]):
    """Create or annotate a 1-dimensional :class:`warp.array`."""

    def __new__(cls, *args, **kwargs):
        kwargs["ndim"] = 1
        return array(*args, **kwargs)

    @classmethod
    def __class_getitem__(cls, dtype):
        """Support wp.array1d[dtype] syntax."""
        if isinstance(dtype, tuple):
            raise TypeError(f"wp.{cls.__name__} expects a single type parameter (dtype), got {len(dtype)}")
        return _ArrayAnnotation(dtype=dtype, ndim=1)


class array2d(Array[DType, NDim]):
    """Create or annotate a 2-dimensional :class:`warp.array`."""

    def __new__(cls, *args, **kwargs):
        kwargs["ndim"] = 2
        return array(*args, **kwargs)

    @classmethod
    def __class_getitem__(cls, dtype):
        """Support wp.array2d[dtype] syntax."""
        if isinstance(dtype, tuple):
            raise TypeError(f"wp.{cls.__name__} expects a single type parameter (dtype), got {len(dtype)}")
        return _ArrayAnnotation(dtype=dtype, ndim=2)


class array3d(Array[DType, NDim]):
    """Create or annotate a 3-dimensional :class:`warp.array`."""

    def __new__(cls, *args, **kwargs):
        kwargs["ndim"] = 3
        return array(*args, **kwargs)

    @classmethod
    def __class_getitem__(cls, dtype):
        """Support wp.array3d[dtype] syntax."""
        if isinstance(dtype, tuple):
            raise TypeError(f"wp.{cls.__name__} expects a single type parameter (dtype), got {len(dtype)}")
        return _ArrayAnnotation(dtype=dtype, ndim=3)


class array4d(Array[DType, NDim]):
    """Create or annotate a 4-dimensional :class:`warp.array`."""

    def __new__(cls, *args, **kwargs):
        kwargs["ndim"] = 4
        return array(*args, **kwargs)

    @classmethod
    def __class_getitem__(cls, dtype):
        """Support wp.array4d[dtype] syntax."""
        if isinstance(dtype, tuple):
            raise TypeError(f"wp.{cls.__name__} expects a single type parameter (dtype), got {len(dtype)}")
        return _ArrayAnnotation(dtype=dtype, ndim=4)


def from_ptr(ptr, length, dtype=None, shape=None, device=None):
    """Create an array from a raw memory pointer (deprecated).

    .. deprecated::
        Use the :class:`array` constructor with a ``ptr`` argument instead.

    To create an array from a C pointer, use the :class:`array` constructor
    with the ``ptr`` argument as a ``uint64`` representing the memory address.

    Args:
        ptr: Pointer to existing memory allocation.
        length: Number of elements in the array.
        dtype: Data type of array elements.
        shape: Shape of the array.
        device: Device where the memory resides.

    Returns:
        A :class:`warp.array` wrapping the existing memory.

    See Also:
        :class:`array`, :func:`from_ipc_handle`
    """
    log_warning(
        """This version of wp.from_ptr() is deprecated. OmniGraph
    applications should use from_omni_graph_ptr() instead. To create an array
    from a C pointer, use the array constructor and pass the ptr argument as a
    uint64 value representing the start address in memory where the existing
    array resides. For example, if using ctypes, pass
    ptr=ctypes.cast(pointer, ctypes.POINTER(ctypes.c_size_t)).contents.value.
    Be sure to also specify the dtype and shape parameters.""",
        category=DeprecationWarning,
        stacklevel=2,
    )

    return array(
        dtype=dtype,
        length=length,
        capacity=length * type_size_in_bytes(dtype),
        ptr=0 if ptr == 0 else ctypes.cast(ptr, ctypes.POINTER(ctypes.c_size_t)).contents.value,
        shape=shape,
        device=device,
        requires_grad=False,
    )


def _close_cuda_ipc_handle(ptr, size):
    warp._src.context.runtime.core.wp_cuda_ipc_close_mem_handle(ptr)


def from_ipc_handle(
    handle: bytes, dtype, shape: tuple[int, ...], strides: tuple[int, ...] | None = None, device: warp.DeviceLike = None
) -> array:
    """Create an array from an IPC handle.

    The ``dtype``, ``shape``, and optional ``strides`` arguments should
    match the values from the :class:`array` from which ``handle`` was created.

    Args:
        handle: The interprocess memory handle for an existing device memory allocation.
        dtype: One of the available `data types <#data-types>`_, such as :class:`warp.float32`, :class:`warp.mat33`, or a custom `struct <#structs>`_.
        shape: Dimensions of the array.
        strides: Number of bytes in each dimension between successive elements of the array.
        device: Device to associate with the array.

    Returns:
        An array created from the existing memory allocation described by the interprocess memory handle ``handle``.

        A copy of the underlying data is not made. Modifications to the array's data will be reflected in the
        original process from which ``handle`` was exported.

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

    ptr = warp._src.context.runtime.core.wp_cuda_ipc_open_mem_handle(device.context, handle)

    return array(ptr=ptr, dtype=dtype, shape=shape, strides=strides, device=device, deleter=_close_cuda_ipc_handle)


class fixedarray(array):
    """A fixed-size, stack allocated, array containing values of the same type.

    Only used during codegen, and for type hints, but otherwise not intended to be used
    at the Python scope.
    """

    def __init__(
        self,
        dtype: Any = Any,
        shape: int | tuple[int, ...] | list[int] | None = None,
    ):
        # canonicalize dtype
        if dtype is int:
            dtype = int32
        elif dtype is float:
            dtype = float32
        elif dtype is builtins.bool:
            dtype = bool

        if shape is None:
            self.dtype = dtype
            self.ndim = 1
            self.size = 0
            self.shape = (0,)
            self.strides = (0,)
        else:
            if isinstance(shape, int):
                shape = (shape,)

            check_array_shape(shape)

            self.dtype = dtype
            self.ndim = len(shape)
            self.size = math.prod(shape)
            self.shape = shape
            self.strides = strides_from_shape(shape, dtype)

    @property
    def vars(self):
        # member attributes available during code-gen (e.g.: d = array.shape[0])
        return {
            "shape": warp._src.codegen.Var("shape", shape_t),
            "ptr": warp._src.codegen.Var("data", pointer_t(self.dtype)),
        }


# A base class for non-contiguous arrays, providing the implementation of common methods like
# contiguous(), to(), numpy(), list(), assign(), zero_(), and fill_().
class noncontiguous_array_base(Array[DType, NDim]):
    def __init__(self, array_type_id):
        self.type_id = array_type_id
        self.is_contiguous = False

    # return a contiguous copy
    def contiguous(self):
        a = warp.empty_like(self)
        warp.copy(a, self)
        return a

    # copy data from one device to another, nop if already on device
    def to(self, device):
        device = warp.get_device(device)
        if self.device == device:
            return self
        else:
            return warp.clone(self, device=device)

    # return a contiguous numpy copy
    def numpy(self):
        self._reject_host_read_during_cpu_capture("numpy()")
        # use the CUDA default stream for synchronous behaviour with other streams
        with warp.ScopedStream(self.device.null_stream):
            return self.contiguous().numpy()

    # returns a flattened list of items in the array as a Python list
    def list(self):
        self._reject_host_read_during_cpu_capture("list()")
        # use the CUDA default stream for synchronous behaviour with other streams
        with warp.ScopedStream(self.device.null_stream):
            return self.contiguous().list()

    def _reject_host_read_during_cpu_capture(self, op_name: str) -> None:
        """Raise :exc:`NotImplementedError` for a host read of this array during a CPU graph capture.

        A host read of a non-contiguous array reads a contiguous copy of it. A CPU graph capture records that
        copy instead of running it, or rejects it, so the read cannot return the array's contents. Empty
        arrays need no copy.
        """
        if self.size and self.device.is_cpu and warp._src.context._get_apic_capture_for_device(self.device) is not None:
            raise NotImplementedError(
                f"{op_name} of a wp.{type(self).__name__} is not supported during CPU graph capture, because the "
                "capture does not run the copy that gathers its elements; read the array outside the capture."
            )

    # equivalent to wrapping src data in an array and copying to self
    def assign(self, src):
        if is_array(src):
            warp.copy(self, src)
        else:
            warp.copy(self, array(data=src, dtype=self.dtype, copy=False, device="cpu"))

    def zero_(self):
        self.fill_(0)

    def fill_(self, value):
        if self.size == 0:
            return

        # try to convert the given value to the array dtype
        try:
            if isinstance(self.dtype, warp._src.codegen.Struct):
                if isinstance(value, self.dtype.cls):
                    cvalue = value.__ctype__()
                elif value == 0:
                    # allow zero-initializing structs using default constructor
                    cvalue = self.dtype().__ctype__()
                else:
                    raise ValueError(
                        f"Invalid initializer value for struct {self.dtype.cls.__name__}, expected struct instance or 0"
                    )
            elif issubclass(self.dtype, ctypes.Array):
                # vector/matrix
                cvalue = self.dtype(value)
            else:
                # scalar
                if type(value) in scalar_types:
                    value = value.value
                if _is_bit_converted_float(self.dtype):
                    import_fn = float_to_half_bits if self.dtype is float16 else float_to_bfloat16_bits
                    cvalue = self.dtype._type_(import_fn(value))
                else:
                    cvalue = self.dtype._type_(value)
        except Exception as e:
            raise ValueError(f"Failed to convert the value to the array data type: {e}") from e

        # build the descriptor before tracking, so a rejected stride leaves the capture untouched
        ctype = self.__ctype__()

        apic_capture = warp._src.context._get_apic_capture_for_device(self.device)
        if apic_capture is not None:
            # During an APIC capture on this device, the native fill records an indexed
            # array as an array-fill operation. Fabric buckets are raw pointers outside the
            # APIC region model, so a Fabric fill would run once at capture time and never
            # replay. Surface that limitation instead of producing wrong output at replay.
            if self.type_id != ARRAY_TYPE_INDEXED:
                raise NotImplementedError(
                    "APIC capture does not yet support fill_() on wp.fabricarray / wp.indexedfabricarray; "
                    "fill the underlying contiguous array first or move the fill outside the capture."
                )
            _check_fill_capturable(self.device, ctypes.sizeof(cvalue), self.data.strides, self.dtype, value)
            apic_capture.track_array(self.data)
            for indices in self.indices:
                apic_capture.track_array(indices)

        cvalue_ptr = ctypes.pointer(cvalue)
        cvalue_size = ctypes.sizeof(cvalue)

        ctype_ptr = ctypes.pointer(ctype)

        if self.device.is_cuda:
            warp._src.context.runtime.core.wp_array_fill_device(
                self.device.context, ctype_ptr, self.type_id, cvalue_ptr, cvalue_size
            )
        else:
            warp._src.context.runtime.core.wp_array_fill_host(ctype_ptr, self.type_id, cvalue_ptr, cvalue_size)


# Largest fill value, in bytes, that CUDA fills pass to their kernels by value.
# Must match WP_FILL_VALUE_INLINE_BYTES_2 in warp/native/warp.cu.
_FILL_VALUE_INLINE_BYTES = 3968


def _fill_value_references_memory(dtype, value) -> builtins.bool:
    """Return whether a fill value holds a non-null array, a non-zero ``wp.handle``, or a texture.

    The value can be a handle itself, or a struct with such fields. Fill records store the
    value's bytes, which a saved graph doesn't relocate, so a loaded graph would keep the
    capturing process's pointers and handles.

    Args:
        dtype: The data type of the filled array.
        value: The value passed to ``fill_()``.
    """
    if dtype is handle:
        return builtins.bool(dtype._type_(getattr(value, "value", value)).value)
    if not isinstance(dtype, warp._src.codegen.Struct) or not isinstance(value, dtype.cls):
        return False
    cvalue = value.__ctype__()
    for name, var in dtype.vars.items():
        if isinstance(var.type, warp._src.codegen.Struct):
            if _fill_value_references_memory(var.type, getattr(value, name)):
                return True
        elif matches_array_class(var.type, array):
            if getattr(cvalue, name).data:
                return True
        elif matches_array_class(var.type, indexedarray):
            descriptor = getattr(cvalue, name)
            if descriptor.data.data or any(descriptor.indices):
                return True
        elif is_array(var.type):
            # Fabric arrays hold bucket pointers.
            if getattr(value, name) is not None:
                return True
        elif var.type is handle:
            if getattr(cvalue, name):
                return True
        elif warp._src.codegen._is_texture_type(var.type):
            if getattr(cvalue, name).tex:
                return True
    return False


def _check_fill_capturable(
    device, value_size: int, strides: Sequence[int] = (), dtype: type | None = None, value: Any = None
) -> None:
    """Raise :exc:`NotImplementedError` if an APIC capture on ``device`` cannot record a fill.

    A CUDA fill of a larger value stages it through ``capturable_tmp_alloc`` (pause/resume
    plus device staging), which the APIC byte-stream rebuild cannot reproduce, so a saved
    graph could not replay it. Smaller values are embedded in the byte stream. Strided and
    indexed fills record their layout with non-negative strides only, and their value only
    if it holds no array, non-zero handle, or texture, which a saved graph would not relocate.

    Args:
        device: The device of the filled array.
        value_size: Size of the fill value in bytes.
        strides: Byte strides of the filled memory, empty for a contiguous fill.
        dtype: Data type of a strided or indexed fill, ``None`` for a contiguous fill.
        value: Value of a strided or indexed fill, ``None`` for a contiguous fill.
    """
    if warp._src.context._get_apic_capture_for_device(device) is None:
        return
    if any(stride < 0 for stride in strides):
        raise NotImplementedError(
            "APIC capture does not yet support fill_() on arrays with negative strides; "
            "move the fill outside the capture."
        )
    if _fill_value_references_memory(dtype, value):
        raise NotImplementedError(
            "APIC capture does not yet support fill_() on strided or indexed arrays with values that hold "
            "arrays, non-zero wp.handle values, or textures; write the values with a kernel or move the fill "
            "outside the capture."
        )
    if device.is_cuda and value_size > _FILL_VALUE_INLINE_BYTES:
        raise NotImplementedError(
            f"APIC capture does not yet support fill_() with values larger than {_FILL_VALUE_INLINE_BYTES} bytes "
            "on CUDA arrays; use a smaller element type or move the fill outside the capture."
        )


# helper to check index array properties
def check_index_array(indices, expected_device):
    if not isinstance(indices, array):
        raise ValueError(f"Indices must be a Warp array, got {type(indices)}")
    if indices.ndim != 1:
        raise ValueError(f"Index array must be one-dimensional, got {indices.ndim}")
    if indices.dtype != int32:
        raise ValueError(f"Index array must use int32, got dtype {indices.dtype}")
    if indices.device != expected_device:
        raise ValueError(f"Index array device ({indices.device} does not match data array device ({expected_device}))")


class indexedarray(noncontiguous_array_base[DType, NDim]):
    """Array providing indexed access to a subset of elements in a source :class:`warp.array`."""

    # member attributes available during code-gen (e.g.: d = arr.shape[0])
    # (initialized when needed)
    _vars = None

    @classmethod
    def __class_getitem__(cls, params):
        """Support ``wp.indexedarray[dtype]`` and ``wp.indexedarray[dtype, Literal[ndim]]`` syntax."""
        return _parse_array_subscript(cls, params)

    def __init__(
        self,
        data: array | None = None,
        indices: array | list[array] | None = None,
        dtype=None,
        ndim: int | None = None,
    ):
        super().__init__(ARRAY_TYPE_INDEXED)

        # canonicalize types
        if dtype is not None:
            if dtype is int:
                dtype = int32
            elif dtype is float:
                dtype = float32

        self.data = data
        self.indices = [None] * ARRAY_MAX_DIMS

        if data is not None:
            if not isinstance(data, array):
                raise ValueError("Indexed array data must be a Warp array")
            if dtype is not None and dtype != data.dtype:
                raise ValueError(f"Requested dtype ({dtype}) does not match dtype of data array ({data.dtype})")
            if ndim is not None and ndim != data.ndim:
                raise ValueError(
                    f"Requested dimensionality ({ndim}) does not match dimensionality of data array ({data.ndim})"
                )

            self.dtype = data.dtype
            self.ndim = data.ndim
            self.device = data.device
            self.pinned = data.pinned

            # determine shape from original data shape and index counts
            shape = list(data.shape)

            if indices is not None:
                if isinstance(indices, (list, tuple)):
                    if len(indices) > self.ndim:
                        raise ValueError(
                            f"Number of indices provided ({len(indices)}) exceeds number of dimensions ({self.ndim})"
                        )

                    for i in range(len(indices)):
                        if indices[i] is not None:
                            check_index_array(indices[i], data.device)
                            self.indices[i] = indices[i]
                            shape[i] = len(indices[i])

                elif isinstance(indices, array):
                    # only a single index array was provided
                    check_index_array(indices, data.device)
                    self.indices[0] = indices
                    shape[0] = len(indices)

                else:
                    raise ValueError("Indices must be a single Warp array or a list of Warp arrays")

            self.shape = tuple(shape)

        else:
            # allow empty indexedarrays in type annotations
            self.dtype = dtype
            self.ndim = ndim or 1
            self.device = None
            self.pinned = False
            self.shape = (0,) * self.ndim

        # update size (num elements)
        self.size = 1
        for d in self.shape:
            self.size *= d

    def __len__(self):
        return self.shape[0]

    def __str__(self):
        if self.device is None:
            # type annotation
            return f"indexedarray{self.dtype}"
        else:
            return str(self.numpy())

    # construct a C-representation of the array for passing to kernels
    def __ctype__(self):
        return indexedarray_t(self.data, self.indices, self.shape)

    @property
    def vars(self):
        # member attributes available during code-gen (e.g.: d = arr.shape[0])
        # Note: we use a shared dict for all indexedarray instances
        if indexedarray._vars is None:
            indexedarray._vars = {"shape": warp._src.codegen.Var("shape", shape_t)}
        return indexedarray._vars


# aliases for indexedarrays with small dimensions
def indexedarray1d(*args, **kwargs):
    """Create or annotate a 1-dimensional :class:`warp.indexedarray`."""
    kwargs["ndim"] = 1
    return indexedarray(*args, **kwargs)


def indexedarray2d(*args, **kwargs):
    """Create or annotate a 2-dimensional :class:`warp.indexedarray`."""
    kwargs["ndim"] = 2
    return indexedarray(*args, **kwargs)


def indexedarray3d(*args, **kwargs):
    """Create or annotate a 3-dimensional :class:`warp.indexedarray`."""
    kwargs["ndim"] = 3
    return indexedarray(*args, **kwargs)


def indexedarray4d(*args, **kwargs):
    """Create or annotate a 4-dimensional :class:`warp.indexedarray`."""
    kwargs["ndim"] = 4
    return indexedarray(*args, **kwargs)


from warp._src.fabric import fabricarray, fabricarray_t, indexedfabricarray, indexedfabricarray_t  # noqa: E402

array_types = (array, indexedarray, fabricarray, indexedfabricarray, fixedarray)


# ---------------------------------------------------------------------------
# Lightweight array annotation classes
# ---------------------------------------------------------------------------
# Defined here (after ``array``, ``indexedarray``, ``fabricarray``, and
# ``indexedfabricarray``) so that ``_concrete_cls`` can be set directly
# rather than requiring deferred wiring.


class _ArrayAnnotationBase:
    """Lightweight descriptor for array type annotations.

    Unlike full ``array``/``indexedarray`` instances, these carry only the
    metadata that codegen needs (``.dtype``, ``.ndim``, ``.vars``,
    ``.__ctype__()``), with no device management overhead.
    """

    __slots__ = ("dtype", "ndim")
    # Subclasses must set _concrete_cls to the corresponding array class.

    def __init__(self, dtype, ndim=1):
        self.dtype = dtype if dtype is Any else type_to_warp(dtype)
        self.ndim = ndim

    def _dtype_repr(self):
        """Render ``self.dtype`` for the annotation subscript, preferring a ``wp.`` alias when one exists."""
        dtype = self.dtype
        if dtype is Any:
            return "Any"
        if hasattr(dtype, "key"):
            # Struct instances carry a .key rather than a __name__
            return dtype.key
        name = getattr(dtype, "__name__", None)
        if name and getattr(warp, name, None) is dtype:
            # Type with a matching public alias (e.g. wp.float32, wp.vec3f)
            return f"wp.{name}"
        repr_name = type_repr(dtype)
        if getattr(warp, repr_name, None) is not None:
            # Canonical alias for an equivalent dynamic type (e.g. a freshly
            # built vector(3, float64) whose type_repr is the cached "vec3d")
            return f"wp.{repr_name}"
        if type_is_vector(dtype) or type_is_quaternion(dtype) or type_is_matrix(dtype) or type_is_transformation(dtype):
            # Warp generic vector/matrix/quaternion/transformation without an
            # alias: type_repr already gives a descriptive, unambiguous form
            # (e.g. "matrix(shape=(7, 7), dtype=float32)") rather than the
            # internal generic class name (vec_t, mat_t, quat_t, transform_t).
            return repr_name
        # User-defined type with a meaningful name
        return name or repr_name

    def __repr__(self):
        dtype_str = self._dtype_repr()
        cls_name = self._concrete_cls.__name__
        ndim = self.ndim
        # Every case renders as a subscript annotation so that repr() matches
        # the source syntax and round-trips through eval().
        if ndim is Any:
            # Two-argument form: wp.array[dtype, Any] parses back to ndim=Any.
            return f"wp.{cls_name}[{dtype_str}, Any]"
        if cls_name == "array":
            # array1d..4d are subscriptable aliases mirroring idiomatic source.
            return f"wp.array{ndim}d[{dtype_str}]" if ndim >= 2 else f"wp.array[{dtype_str}]"
        if ndim == 1:
            return f"wp.{cls_name}[{dtype_str}]"
        # indexedarray/fabricarray have no Nd subscript classes; use the
        # explicit dimension form instead.
        return f"wp.{cls_name}[{dtype_str}, Literal[{ndim}]]"

    def __eq__(self, other):
        if isinstance(other, _ArrayAnnotationBase):
            return self._concrete_cls is other._concrete_cls and self.dtype == other.dtype and self.ndim == other.ndim
        return NotImplemented

    def __hash__(self):
        return hash((self._concrete_cls, self.dtype, self.ndim))

    def __or__(self, other):
        return Union[self, other]  # noqa: UP007

    def __ror__(self, other):
        return Union[other, self]  # noqa: UP007


class _ArrayAnnotation(_ArrayAnnotationBase):
    """Lightweight annotation for :class:`array` types."""

    __slots__ = ("_vars_cache",)
    _concrete_cls = array

    def __init__(self, dtype, ndim=1):
        super().__init__(dtype, ndim)
        self._vars_cache = None

    @property
    def vars(self):
        if self._vars_cache is None:
            self._vars_cache = {
                "shape": warp._src.codegen.Var("shape", shape_t),
                "ptr": warp._src.codegen.Var("data", pointer_t(self.dtype)),
            }
        return self._vars_cache

    def __ctype__(self):
        return array_t()


class _IndexedArrayAnnotation(_ArrayAnnotationBase):
    """Lightweight annotation for :class:`indexedarray` types."""

    __slots__ = ()
    _concrete_cls = indexedarray
    _vars = None

    @property
    def vars(self):
        if _IndexedArrayAnnotation._vars is None:
            _IndexedArrayAnnotation._vars = {"shape": warp._src.codegen.Var("shape", shape_t)}
        return _IndexedArrayAnnotation._vars

    def __ctype__(self):
        ndim = 1 if self.ndim is Any else self.ndim
        return indexedarray_t(None, [None] * ARRAY_MAX_DIMS, (0,) * ndim)


class _FabricAnnotationBase(_ArrayAnnotationBase):
    """Shared base for fabric array annotation classes.

    Both :class:`fabricarray` and :class:`indexedfabricarray` expose only a
    ``size`` var (unlike regular arrays which also expose ``shape`` and ``ptr``).
    """

    __slots__ = ()
    _vars = None

    @property
    def vars(self):
        cls = type(self)
        if cls._vars is None:
            cls._vars = {"size": warp._src.codegen.Var("size", uint64)}
        return cls._vars


class _FabricArrayAnnotation(_FabricAnnotationBase):
    """Lightweight annotation for :class:`fabricarray` types."""

    __slots__ = ()
    _concrete_cls = fabricarray

    def __ctype__(self):
        return fabricarray_t()


class _IndexedFabricArrayAnnotation(_FabricAnnotationBase):
    """Lightweight annotation for :class:`indexedfabricarray` types."""

    __slots__ = ()
    _concrete_cls = indexedfabricarray

    def __ctype__(self):
        return indexedfabricarray_t()


# Mapping from concrete array class → lightweight annotation class.
_ARRAY_ANNOTATION_MAP = {
    array: _ArrayAnnotation,
    indexedarray: _IndexedArrayAnnotation,
    fabricarray: _FabricArrayAnnotation,
    indexedfabricarray: _IndexedFabricArrayAnnotation,
}

# Registered classes are retained by array_types. Compare identities without invoking
# application metaclass hashing or equality; this is not a cache of user classes.
_ARRAY_FAMILY_IDS = frozenset(id(cls) for cls in array_types)
_ARRAY_CTYPE_MAP = {
    array: array_t,
    indexedarray: indexedarray_t,
    fabricarray: fabricarray_t,
    indexedfabricarray: indexedfabricarray_t,
}


def _resolve_array_family(value) -> type | None:
    """Resolve a real array ancestor without consulting a spoofable ``__class__``.

    Unrelated native families cannot share a descriptor layout. Mixins and diamonds
    within one family are valid; ``fixedarray`` keeps its separate compiler type.
    Lightweight annotations describe arrays but have no native array ancestor,
    so they resolve to ``None``.
    """
    cls = type(value)
    if id(cls) in _ARRAY_FAMILY_IDS:
        return cls

    # Most inputs are regular arrays or unrelated objects, requiring no MRO scan.
    if not issubclass(cls, (indexedarray, fabricarray, indexedfabricarray, fixedarray, _ArrayAnnotationBase)):
        return array if issubclass(cls, array) else None

    candidates = [ancestor for ancestor in cls.__mro__ if id(ancestor) in _ARRAY_FAMILY_IDS]
    if len(candidates) > 1:
        candidates = [
            candidate
            for candidate in candidates
            if not any(candidate is not other and candidate in other.__mro__ for other in candidates)
        ]
        if len(candidates) > 1:
            names = ", ".join(f"wp.{candidate.__name__}" for candidate in candidates)
            raise TypeError(
                f"Array subclass '{cls.__qualname__}' derives from unrelated Warp array families ({names}); "
                "exactly one native array family is required"
            )
    return candidates[0] if candidates else None


def _normalize_array_argument_type(value):
    """Describe host array values with storage-free native annotations."""
    cls = type(value)
    if cls is type or cls is int or cls is float or cls is builtins.bool or issubclass(cls, _ArrayAnnotationBase):
        return value
    family = _resolve_array_family(value)
    if family is fixedarray:
        raise TypeError(
            "Cannot use wp.fixedarray as a host argument or kernel overload type; it is a compiler-only stack array"
        )
    annotation_cls = _ARRAY_ANNOTATION_MAP.get(family)
    if annotation_cls is None:
        return value
    return annotation_cls(value.dtype, value.ndim)


def _validate_array_subclass_descriptor(value, descriptor, expected_family, ndim):
    """Validate a subclass descriptor's layout before passing it to native code.

    This checks representation, not pointer validity or allocation ownership.
    Exact built-in arrays retain their existing trusted descriptor path.
    """
    if type(value) is expected_family:
        return descriptor
    descriptor_cls = _ARRAY_CTYPE_MAP[expected_family]
    if not issubclass(type(descriptor), descriptor_cls):
        raise TypeError(
            f"Array subclass '{type(value).__qualname__}' must return {descriptor_cls.__name__} from __ctype__(), "
            f"got {type(descriptor).__name__}"
        )
    if ctypes.sizeof(descriptor) != ctypes.sizeof(descriptor_cls):
        raise TypeError(
            f"Array subclass '{type(value).__qualname__}' returned an incompatible {descriptor_cls.__name__} size"
        )
    if type(descriptor) is not descriptor_cls:
        # Use native fields rather than potentially overridden Python properties,
        # and keep CPU launch cache keys independent of application descriptor classes.
        original_descriptor = descriptor
        descriptor = descriptor_cls.from_buffer_copy(descriptor)
        descriptor._ref = original_descriptor
    if expected_family is array:
        descriptor_ndim = descriptor.ndim
    elif expected_family is indexedarray:
        descriptor_ndim = descriptor.data.ndim
    else:
        return descriptor
    expected_ndim = value.ndim if ndim is Any else ndim
    if descriptor_ndim != expected_ndim:
        raise ValueError(
            f"Array subclass '{type(value).__qualname__}' returned a descriptor with {descriptor_ndim} dimension(s), "
            f"expected {expected_ndim}"
        )
    return descriptor


def _parse_array_subscript(cls, params):
    """Parse subscript parameters for array-like types.

    Supports ``cls[dtype]`` and ``cls[dtype, Literal[ndim]]`` syntax.
    Returns a lightweight annotation object (not a full ``cls`` instance).
    """
    ann_cls = _ARRAY_ANNOTATION_MAP.get(cls)
    if ann_cls is None:
        raise TypeError(f"Subscript syntax not supported for {cls.__name__}")

    if not isinstance(params, tuple):
        return ann_cls(dtype=params, ndim=1)

    if len(params) == 2:
        dtype, ndim = params
        ndim = _unwrap_literal(ndim)
        if ndim is not Any:
            if not isinstance(ndim, int):
                raise TypeError(f"ndim must be an integer, got {ndim!r}")
            if ndim < 1 or ndim > ARRAY_MAX_DIMS:
                raise ValueError(f"ndim must be between 1 and {ARRAY_MAX_DIMS}, got {ndim}")
        return ann_cls(dtype=dtype, ndim=ndim)

    raise TypeError(f"wp.{cls.__name__} expects 1 or 2 type parameters, got {len(params)}")


def array_type_id(a):
    family = concrete_array_type(a)
    if family is array or family is fixedarray:
        return ARRAY_TYPE_REGULAR
    elif family is indexedarray:
        return ARRAY_TYPE_INDEXED
    elif family is fabricarray:
        return ARRAY_TYPE_FABRIC
    elif family is indexedfabricarray:
        return ARRAY_TYPE_FABRIC_INDEXED
    else:
        raise ValueError("Invalid array type")


class tile(Tile):
    """A Warp tile object.

    Attributes:
        dtype (DType): The data type of the tile
        shape (Shape): Dimensions of the tile
        storage (str): 'register' or 'shared' memory storage
        layout (str): 'rowmajor' or 'colmajor' layout
        strides (tuple[int]): Number of tile elements between successive tile entries in each dimension
        size (int): Total number of tile elements
        owner (bool): Whether this tile aliases or owns its data
    """

    alignment = 16

    @classmethod
    def __class_getitem__(cls, params):
        """Support ``wp.tile[dtype]``, ``wp.tile[dtype, M, N]``, and ``wp.tile[dtype, (M, N)]`` syntax."""
        if not isinstance(params, tuple):
            return cls(dtype=params, shape=Any)

        if len(params) == 0:
            raise TypeError("wp.tile requires at least a dtype parameter")

        dtype = params[0]
        rest = params[1:]

        # dtype-only with trailing comma: wp.tile[float,] → same as wp.tile[float]
        if not rest:
            return cls(dtype=dtype, shape=Any)

        # Flatten a single tuple argument: wp.tile[float, (M, N)] -> (M, N)
        if len(rest) == 1 and isinstance(rest[0], tuple):
            rest = rest[0]

        shape = tuple(_unwrap_literal(s) for s in rest)

        for i, dim in enumerate(shape):
            if not isinstance(dim, int) or dim <= 0:
                raise TypeError(f"Tile dimension {i} must be a positive integer, got {dim!r}")

        return cls(dtype=dtype, shape=shape)

    def __init__(
        self,
        dtype: Any,
        shape: tuple[int, ...] | list[int],
        storage: str = "register",
        layout: str = "rowmajor",
        strides: tuple[int, ...] | None = None,
        owner: builtins.bool = True,
    ):
        self.dtype = type_to_warp(dtype)
        self.shape = shape
        self.storage = storage
        self.layout = layout
        self.strides = strides

        # handle case where shape is concrete (rather than just Any)
        if isinstance(self.shape, (list, tuple)):
            if len(shape) == 0:
                raise RuntimeError("Empty shape specified, must have at least 1 dimension")

            # compute total size
            self.size = 1
            for s in self.shape:
                self.size *= s

            # if strides are not provided compute default strides
            if self.strides is None:
                self.strides = [1] * len(self.shape)

                if layout == "rowmajor":
                    for i in range(len(self.shape) - 2, -1, -1):
                        self.strides[i] = self.strides[i + 1] * self.shape[i + 1]
                else:
                    for i in range(1, len(shape)):
                        self.strides[i] = self.strides[i - 1] * self.shape[i - 1]

        self.owner = owner

    # generates C-type string
    def ctype(self):
        from warp._src.codegen import Var  # noqa: PLC0415

        if self.storage == "register":
            return f"wp::tile_register_t<{Var.type_to_ctype(self.dtype)},wp::tile_layout_register_t<wp::tile_shape_t<{','.join(map(str, self.shape))}>>>"
        elif self.storage == "shared":
            return f"wp::tile_shared_t<{Var.type_to_ctype(self.dtype)},wp::tile_layout_strided_t<wp::tile_shape_t<{','.join(map(str, self.shape))}>, wp::tile_stride_t<{','.join(map(str, self.strides))}>>, {'true' if self.owner else 'false'}>"
        else:
            raise RuntimeError(f"Unrecognized tile storage type {self.storage}")

    # generates C-initializer string
    def cinit(self, requires_grad=False):
        from warp._src.codegen import Var  # noqa: PLC0415

        if self.storage == "register":
            return self.ctype() + "{}"
        elif self.storage == "shared":
            if self.owner:
                # allocate new shared memory tile
                return f"wp::tile_alloc_empty<{Var.type_to_ctype(self.dtype)},wp::tile_shape_t<{','.join(map(str, self.shape))}>,wp::tile_stride_t<{','.join(map(str, self.strides))}>,{'true' if requires_grad else 'false'}>()"
            else:
                # tile will be initialized by another call, e.g.: tile_transpose()
                return "nullptr"

    # return total tile size in bytes
    def size_in_bytes(self):
        num_bytes = self.align(type_size_in_bytes(self.dtype) * self.size)
        return num_bytes

    @staticmethod
    def round_up(bytes):
        return ((bytes + tile.alignment - 1) // tile.alignment) * tile.alignment

    # align tile size to natural boundary, default 16-bytes
    def align(self, bytes):
        return tile.round_up(bytes)


def type_is_tile(t):
    """Return ``True`` if the type is a tile type."""
    return t is tile


def is_tile(t):
    """Return ``True`` if the value is a tile instance."""
    return isinstance(t, tile)


class tile_stack(TileStack):
    """A Warp tile stack object.

    Attributes:
        dtype (DType): The data type of the stack elements
        capacity (int): Maximum number of elements
    """

    def __init__(self, dtype, capacity):
        # Allow Any for stub generation (pyi); validate otherwise
        if capacity is not Any:
            if isinstance(capacity, (bool, float, str)):
                raise ValueError(f"capacity must be a positive integer, got {capacity}")
            try:
                capacity = int(capacity)
            except (TypeError, ValueError):
                raise ValueError(f"capacity must be a positive integer, got {capacity}") from None
            if capacity <= 0:
                raise ValueError(f"capacity must be a positive integer, got {capacity}")
        self.dtype = type_to_warp(dtype)
        self.capacity = capacity

    def ctype(self):
        from warp._src.codegen import Var  # noqa: PLC0415

        return f"wp::tile_stack_t<{Var.type_to_ctype(self.dtype)}, {self.capacity}>"

    def cinit(self):
        from warp._src.codegen import Var  # noqa: PLC0415

        return f"wp::tile_stack_alloc<{Var.type_to_ctype(self.dtype)}, {self.capacity}>()"

    def __repr__(self):
        return f"tile_stack(dtype={self.dtype}, capacity={self.capacity})"

    def size_in_bytes(self):
        return tile.round_up(type_size_in_bytes(self.dtype) * self.capacity) + tile.round_up(4)  # data + count


def is_tile_stack(t):
    """Return ``True`` if the value is a tile_stack instance."""
    return isinstance(t, tile_stack)


class BvhConstructor(enum.IntEnum):
    """BVH construction algorithm selection."""

    SAH = 0
    """CPU-based top-down constructor using Surface Area Heuristics."""
    MEDIAN = 1
    """CPU-based top-down constructor splitting on median centroids."""
    LBVH = 2
    """GPU-based bottom-up constructor maximizing parallelism."""
    CUBQL = -1
    """cuBQL library constructor."""

    @classmethod
    def from_str(cls, value: str) -> BvhConstructor:
        try:
            return cls[value.upper()]
        except KeyError:
            raise ValueError(
                f"Unknown BVH constructor '{value}', expected one of: {', '.join(m.name.lower() for m in cls)}"
            ) from None


class Bvh:
    """Bounding Volume Hierarchy (BVH) for accelerated spatial queries."""

    def __new__(cls, *args, **kwargs):
        instance = super().__new__(cls)
        instance.id = None
        return instance

    def __init__(
        self,
        lowers: array,
        uppers: array,
        constructor: BvhConstructor | str | None = None,
        groups: array | None = None,
        leaf_size: int = 1,
    ):
        """Class representing a bounding volume hierarchy.

        Depending on which device the input bounds live, it can be either a CPU tree or a GPU tree.

        Attributes:
            id: Object ID to pass to kernel parameters and struct fields of type :class:`warp.handle`.
              Keep this BVH alive while its ID is in use.
            device: Device this object lives on, all buffers must live on the same device.

        Args:
            lowers: Array of lower bounds of data type :class:`warp.vec3`.
            uppers: Array of upper bounds of data type :class:`warp.vec3`.
              ``lowers`` and ``uppers`` must live on the same device.
            constructor: The construction algorithm used to build the tree.
              Valid choices are ``"sah"``, ``"median"``, ``"lbvh"``, ``"cubql"``, or ``None``.
              When ``None``, the default constructor will be used (see the note).
            groups: Optional array of group indices of data type :class:`warp.int32`.
              Any ``int32`` value is a valid group index, negative values included.
            leaf_size: The number of primitives (AABBs) stored in each leaf node. The optimal value depends on the primary
              use case. For intersection queries (e.g., AABB query), a small value like 1 (the default) is generally
              recommended for optimal performance. For closest point queries, a larger value like 4 or 8 can be more
              performant. This is an intrinsic parameter which does not impact the return value of the query method.

        Note:
            **Explanation of BVH constructors:**

            - ``"sah"``: A CPU-based top-down constructor where the AABBs are split based on Surface Area
              Heuristics (SAH). Construction takes slightly longer than others but has the best query
              performance.
            - ``"median"``: A CPU-based top-down constructor where the AABBs are split based on the median
              of centroids of primitives in an AABB. This constructor is faster than SAH but offers
              inferior query performance.
            - ``"lbvh"``: A GPU-based bottom-up constructor which maximizes parallelism. Construction is very
              fast, especially for large models. Query performance is slightly slower than ``"sah"``.
            - ``"cubql"``: An experimental cuBQL constructor. It builds a temporary cuBQL BVH and converts
              it into Warp's native BVH layout for traversal. Grouped BVHs are not supported with this
              constructor.
            - ``None``: The constructor will be automatically chosen based on the device where the tree
              lives. For a GPU tree, the ``"lbvh"`` constructor will be selected; for a CPU tree, the ``"sah"``
              constructor will be selected.

            All constructors are supported for GPU trees when Warp is compiled with cuBQL support. When a
            CPU-based constructor is selected for a GPU tree, bounds will be copied back to the CPU to run
            the CPU-based constructor. After construction, the CPU tree will be copied to the GPU.

            ``"sah"``, ``"median"``, and ``"cubql"`` are supported for CPU trees when Warp is compiled with cuBQL
            support. If ``"lbvh"`` is selected for a CPU tree, a warning message will be issued, and the constructor
            will automatically fall back to ``"sah"``.

            The ``leaf_size`` parameter controls the number of primitives (AABBs) stored in each leaf node of the BVH.
            This parameter can have a considerable impact on query performance, and the optimal value depends on the
            types of queries that will be performed:

            - For intersection queries (such as ray or AABB queries), smaller ``leaf_size`` values (e.g., 1) are generally
              preferred, as they reduce the number of unnecessary primitive checks and can improve traversal speed.
            - For closest point queries, larger ``leaf_size`` values (e.g., 4 or more) may be beneficial, as they allow
              more primitives to be checked together, potentially reducing traversal overhead.

            The default value is 1, which is optimal for intersection queries. For use cases that involve both intersection
            and closest point queries (such as mesh queries), a moderate value (e.g., 4) may provide a good balance.
            Users are encouraged to experiment with this parameter to find the best value for their specific workload.

            **Concept of Grouped BVH:**

            A Grouped BVH extends the traditional Bounding Volume Hierarchy to efficiently handle multiple independent
            groups of objects—such as distinct environments in parallel robot simulations—within a single BVH structure.

            In a standard BVH, all objects share one global tree, so queries must traverse the entire hierarchy and filter
            results in user space. Grouped BVH introduces a group identifier for each object and makes sure that objects
            from the same group occupy an entire subtree whose root can be quickly identified by calling
            :func:`~warp._src.lang.bvh_get_group_root`.

            By starting traversal directly from a group's root node, queries are confined to that group's objects only,
            avoiding unnecessary intersection tests with other groups. This design significantly reduces query overhead
            for large multi-environment workloads, improves memory coherence, and eliminates the need for spatial
            separation between groups.

            The grouped BVH thus allows Warp to perform environment-specific queries—such as collision detection,
            sensor simulation, or rendering—within a unified BVH framework, maintaining compatibility with existing APIs
            and near-identical performance for non-grouped use cases.

        Note:
            For grouped BVHs built with ``"sah"`` or ``"median"``, the traversal depth limit applies separately
            to each group subtree. Start queries at the desired group's root to stay within this limit.
            Traversal from the global root is not guaranteed to fit the query stack for deep grouped trees.

        Raises:
            NotImplementedError: If called during CPU graph capture, which cannot record the build. Build the BVH
                before capture and update it with :meth:`refit` or :meth:`rebuild` instead.
        """
        if len(lowers) != len(uppers):
            raise RuntimeError("The same number of lower and upper bounds must be provided")

        if lowers.device != uppers.device:
            raise RuntimeError("Lower and upper bounds must live on the same device")

        if lowers.dtype != vec3 or not lowers.is_contiguous:
            raise RuntimeError("lowers should be a contiguous array of type wp.vec3")

        if uppers.dtype != vec3 or not uppers.is_contiguous:
            raise RuntimeError("uppers should be a contiguous array of type wp.vec3")

        if groups is not None:
            if groups.dtype != int32 or not groups.is_contiguous:
                raise RuntimeError("groups should be a contiguous array of type wp.int32")
            if groups.device != lowers.device:
                raise RuntimeError("groups must live on the same device as lowers/uppers")
            if len(groups) != len(lowers):
                raise RuntimeError("groups must have the same length as lowers/uppers")

        warp._src.context._raise_if_cpu_capturing(lowers.device, "wp.Bvh()")

        self.device = lowers.device
        self.lowers = lowers
        self.uppers = uppers
        self.groups = groups

        def get_data(array):
            if array:
                return ctypes.c_void_p(array.ptr)
            else:
                return ctypes.c_void_p(0)

        self.runtime = warp._src.context.runtime

        if constructor is None:
            if self.device.is_cpu:
                constructor = BvhConstructor.SAH
            else:
                constructor = BvhConstructor.LBVH

        if not isinstance(constructor, BvhConstructor):
            constructor = BvhConstructor.from_str(constructor)

        if constructor == BvhConstructor.CUBQL:
            if groups is not None:
                raise RuntimeError("Grouped BVHs are not supported with constructor='cubql'")

        if leaf_size < 1:
            raise ValueError(f"leaf_size must be greater than or equal to 1, current value: {leaf_size}")

        if self.device.is_cpu:
            if constructor == BvhConstructor.LBVH:
                log_warning(
                    "LBVH constructor is not available for a CPU tree. Falling back to SAH constructor.", stacklevel=2
                )
                constructor = BvhConstructor.SAH

            self.id = self.runtime.core.wp_bvh_create_host(
                get_data(lowers),
                get_data(uppers),
                len(lowers),
                constructor,
                get_data(groups),
                leaf_size,
            )
        else:
            self.id = self.runtime.core.wp_bvh_create_device(
                self.device.context,
                get_data(lowers),
                get_data(uppers),
                len(lowers),
                constructor,
                get_data(groups),
                leaf_size,
            )

        self._constructor = constructor
        if not self.id:
            raise RuntimeError(f"Failed to create BVH: {self.runtime.get_error_string()}")

    def __del__(self):
        if not self.id:
            return

        try:
            if self.device.is_cpu:
                self.runtime.core.wp_bvh_destroy_host(self.id)
            else:
                # use CUDA context guard to avoid side effects during garbage collection
                with self.device.context_guard:
                    self.runtime.core.wp_bvh_destroy_device(self.id)
        except (TypeError, AttributeError):
            # Suppress TypeError and AttributeError when callables become None during shutdown
            pass

    def refit(self):
        """Refit the BVH.

        This should be called after users modify the ``lowers`` or ``uppers`` arrays.

        Note:
            Under a CPU graph capture the refit is recorded and re-run on replay against the
            current ``lowers``/``uppers``. Such a graph is replay-only and cannot be serialized
            with :func:`warp.capture_save`.
        """

        if self.device.is_cpu:
            self.runtime.core.wp_bvh_refit_host(self.id)
        else:
            self.runtime.core.wp_bvh_refit_device(self.id)
            self.runtime.verify_cuda_device(self.device)

    def rebuild(self, constructor: str | None = None):
        """Rebuild the BVH hierarchy **in place** from the current ``lowers``/``uppers`` arrays.

        This method does not allocate new memory; it reuses the existing BVH buffers.

        Unlike :meth:`refit`, which only tightens parent AABBs while preserving the existing
        tree topology, ``rebuild`` discards the old hierarchy and constructs a new one. Use
        this when primitive distributions change significantly (large deformations,
        insertions/removals, or reordered items), or when you want to switch construction
        algorithms.

        Args:
            constructor (str | None): Construction algorithm to use. One of ``"sah"``,
                ``"median"``, ``"lbvh"``, ``"cubql"``, or ``None``. If ``None``, the default is
                chosen based on the device (CPU → ``"sah"``, CUDA → ``"lbvh"``), except for
                cuBQL-constructed BVHs, which rebuild with cuBQL. On CPU, ``"sah"`` and
                ``"median"`` are supported; requesting ``"lbvh"`` falls back to ``"sah"`` with a
                warning. On CUDA, in-place rebuild supports ``"lbvh"`` only; other values fall
                back to ``"lbvh"`` with a warning. In-place rebuild does not support switching to
                or from ``"cubql"``; create a new BVH instead.

        Notes:
            - The native CUDA LBVH rebuild path is CUDA graph-capture safe: previously captured graphs
              that include queries on this BVH remain valid after ``rebuild`` because buffers are reused.
              This guarantee does not apply to cuBQL rebuilds.
            - If you need a CPU top-down constructor (``"sah"``/``"median"``) for a GPU tree,
              create a new BVH via the class constructor instead.
            - Under a CPU graph capture the rebuild is recorded and re-run on replay against the
              current ``lowers``/``uppers``. Such a graph is replay-only and cannot be serialized
              with :func:`warp.capture_save`.

        Raises:
            ValueError: If an unknown constructor is provided.
        """

        if constructor is None and self._constructor == BvhConstructor.CUBQL:
            constructor = BvhConstructor.CUBQL
        elif constructor is None:
            if self.device.is_cpu:
                constructor = BvhConstructor.SAH
            else:
                constructor = BvhConstructor.LBVH

        if not isinstance(constructor, BvhConstructor):
            constructor = BvhConstructor.from_str(constructor)

        if constructor == BvhConstructor.CUBQL:
            if self._constructor != BvhConstructor.CUBQL:
                raise ValueError("Cannot rebuild a non-cuBQL BVH with constructor='cubql'; create a new BVH instead")

            if self.device.is_cpu:
                self.runtime.core.wp_bvh_rebuild_host(self.id, constructor)
            else:
                self.runtime.core.wp_bvh_rebuild_device(self.id)
                self.runtime.verify_cuda_device(self.device)
            return

        if self._constructor == BvhConstructor.CUBQL:
            raise ValueError("Cannot rebuild a cuBQL BVH with a different constructor; create a new BVH instead")

        if self.device.is_cpu:
            if constructor == BvhConstructor.LBVH:
                log_warning(
                    "LBVH constructor is not available for a CPU tree. Falling back to SAH constructor.", stacklevel=2
                )
                constructor = BvhConstructor.SAH
            self.runtime.core.wp_bvh_rebuild_host(self.id, constructor)
            self._constructor = constructor
        else:
            if constructor != BvhConstructor.LBVH:
                log_warning(
                    "In-place rebuild method on the CUDA device only supports LBVH constructor. Falling back to LBVH constructor.",
                    stacklevel=2,
                )
            self.runtime.core.wp_bvh_rebuild_device(self.id)
            self.runtime.verify_cuda_device(self.device)
            self._constructor = BvhConstructor.LBVH


class Mesh:
    """Triangle mesh for collision detection, ray casting, and spatial queries."""

    from warp._src.codegen import Var as _Var  # noqa: PLC0415

    vars: ClassVar[dict[str, _Var]] = {
        "points": _Var("points", array(dtype=vec3)),
        "velocities": _Var("velocities", array(dtype=vec3)),
        "indices": _Var("indices", array(dtype=int32)),
        "triangle_neighbors": _Var("triangle_neighbors", array(dtype=int32)),
    }

    def __new__(cls, *args, **kwargs):
        instance = super().__new__(cls)
        instance.id = None
        instance._capture_retained_arrays = []
        instance._triangle_neighbors = None
        return instance

    def __init__(
        self,
        points: array,
        indices: array,
        velocities: array | None = None,
        support_winding_number: builtins.bool = False,
        bvh_constructor: BvhConstructor | str | None = None,
        bvh_leaf_size: int | None = None,
        groups: array | None = None,
        support_sign_normal_with_topology: builtins.bool = False,
    ):
        """Class representing a triangle mesh.

        Attributes:
            id: Object ID to pass to kernel parameters and struct fields of type :class:`warp.handle`.
              Keep this mesh alive while its ID is in use.
            device: Device this object lives on, all buffers must live on the same device.

        Args:
            points: Array of vertex positions of data type :class:`warp.vec3`.
            indices: Array of triangle indices of data type :class:`warp.int32`.
              Should be a 1D array with shape ``(num_tris * 3)``, otherwise a
              :class:`RuntimeError` is raised. Each index must be
              in ``[0, len(points))``. On the CPU, an out-of-range index raises a
              :class:`RuntimeError`. On CUDA, indices are only checked when
              ``warp.config.mode`` is ``"debug"`` and no graph capture is in
              progress, in which case an out-of-range index raises a
              :class:`RuntimeError` too.
            velocities: Optional array of vertex velocities of data type :class:`warp.vec3`.
            support_winding_number: If ``True``, the mesh will build additional
              data structures to support ``wp.mesh_query_point_sign_winding_number()`` queries.
            bvh_constructor: The construction algorithm for the underlying BVH
              (see the docstring of :class:`Bvh` for explanation).
              Valid choices are ``"sah"``, ``"median"``, ``"lbvh"``, ``"cubql"``, or ``None``.
              When ``"cubql"`` is selected (**experimental**), cuBQL is used to
              build the underlying BVH in Warp's native layout. Grouped meshes and
              ``support_winding_number=True`` are not supported with this constructor.
            bvh_leaf_size: The number of primitives (AABBs) stored in each leaf node
              (see the docstring of :class:`Bvh` for more details). If ``None`` the default
              value based on the ``bvh_constructor`` will be used.
            groups: Optional array of triangle group indices of data type :class:`warp.int32`. Any ``int32`` value
              is a valid group index, negative values included.
              Should be a 1D array with shape ``(num_tris)``.
            support_sign_normal_with_topology: Build triangle adjacency for
              :func:`warp.geometry.mesh_query_point_sign_normal_with_topology`. Requires indexed,
              consistently oriented, vertex- and edge-manifold triangles. Coincident
              vertices with different indices are not welded. Adjacency uses three
              ``int32`` values per triangle. After changing triangle indices, call
              ``refit(rebuild_topology=True)`` to refresh adjacency.
              Captured queries support CPU/CUDA graph replay and serialization with
              :func:`warp.capture_save` and :func:`warp.capture_load`.

        Raises:
            NotImplementedError: If called during CPU graph capture, which cannot record the build. Build the mesh
              before capture and update it with :meth:`refit` or by assigning :attr:`points` instead.
        """
        if points.device != indices.device:
            raise RuntimeError("Mesh points and indices must live on the same device")

        warp._src.context._raise_if_cpu_capturing(points.device, "wp.Mesh()")

        if points.dtype != vec3 or not points.is_contiguous:
            raise RuntimeError("Mesh points should be a contiguous array of type wp.vec3")

        if velocities and (velocities.dtype != vec3 or not velocities.is_contiguous):
            raise RuntimeError("Mesh velocities should be a contiguous array of type wp.vec3")

        if indices.dtype != int32 or not indices.is_contiguous:
            raise RuntimeError("Mesh indices should be a contiguous array of type wp.int32")

        if indices.ndim > 1:
            raise RuntimeError("Mesh indices should be a flattened 1d array of indices")

        if indices.size % 3 != 0:
            raise RuntimeError(f"Mesh indices length should be a multiple of 3, got {indices.size}")

        if groups is not None:
            if groups.dtype != int32 or not groups.is_contiguous:
                raise RuntimeError("groups should be a contiguous array of type wp.int32")
            if groups.device != points.device:
                raise RuntimeError("groups must live on the same device as points")
            if len(groups) != len(indices) // 3:
                raise RuntimeError("groups must have the same length as indices / 3")

        self.device = points.device
        self._points = points
        self._velocities = velocities
        self._indices = indices
        self.groups = groups
        self.support_winding_number = support_winding_number
        """Whether the mesh was built with the data structures that
        :func:`warp.mesh_query_point_sign_winding_number` requires."""
        self.runtime = warp._src.context.runtime

        self.support_sign_normal_with_topology = support_sign_normal_with_topology
        """Whether the mesh was built with the triangle adjacency that
        :func:`warp.geometry.mesh_query_point_sign_normal_with_topology` requires."""
        self._triangle_neighbors = None
        if support_sign_normal_with_topology:
            # filled in once the indices have been checked with the creation of the native mesh
            self._triangle_neighbors = warp.empty(indices.size, dtype=int32, device=self.device)

        if bvh_constructor is None:
            if self.device.is_cpu:
                bvh_constructor = BvhConstructor.SAH
            else:
                bvh_constructor = BvhConstructor.LBVH

        if not isinstance(bvh_constructor, BvhConstructor):
            bvh_constructor = BvhConstructor.from_str(bvh_constructor)

        if bvh_constructor == BvhConstructor.CUBQL:
            if groups is not None:
                raise RuntimeError("Grouped mesh queries are not supported with bvh_constructor='cubql'")
            if support_winding_number:
                raise RuntimeError("support_winding_number=True is not supported with bvh_constructor='cubql'")
            if bvh_leaf_size is None:
                bvh_leaf_size = 0
            elif bvh_leaf_size < 0:
                raise ValueError(f"bvh_leaf_size must be greater than or equal to 0, current value: {bvh_leaf_size}")
        else:
            if bvh_leaf_size is None:
                bvh_leaf_size = 4
            elif bvh_leaf_size < 1:
                raise ValueError(f"bvh_leaf_size must be greater than or equal to 1, current value: {bvh_leaf_size}")

        # one empty descriptor stands in for every optional array that is absent
        empty_arg = array().__ctype__() if not velocities or self._triangle_neighbors is None else None
        velocities_arg = velocities.__ctype__() if velocities else empty_arg
        neighbors_arg = self._triangle_neighbors.__ctype__() if self._triangle_neighbors is not None else empty_arg

        if self.device.is_cpu:
            if bvh_constructor == BvhConstructor.LBVH:
                log_warning(
                    "LBVH constructor is not available for a CPU tree. Falling back to SAH constructor.", stacklevel=2
                )
                bvh_constructor = BvhConstructor.SAH

            self.id = self.runtime.core.wp_mesh_create_host(
                points.__ctype__(),
                velocities_arg,
                indices.__ctype__(),
                len(points),
                int(indices.size // 3),
                int(support_winding_number),
                bvh_constructor,
                ctypes.c_void_p(groups.ptr) if groups else ctypes.c_void_p(0),
                bvh_leaf_size,
                neighbors_arg,
            )
        else:
            self._check_indices_device("create mesh")
            self.id = self.runtime.core.wp_mesh_create_device(
                self.device.context,
                points.__ctype__(),
                velocities_arg,
                indices.__ctype__(),
                len(points),
                int(indices.size // 3),
                int(support_winding_number),
                bvh_constructor,
                ctypes.c_void_p(groups.ptr) if groups else ctypes.c_void_p(0),
                bvh_leaf_size,
                neighbors_arg,
            )

        if not self.id:
            raise RuntimeError(f"Failed to create mesh: {self.runtime.get_error_string()}")

        self._refit_topology()

    def __del__(self):
        if not self.id:
            return

        try:
            if self.device.is_cpu:
                self.runtime.core.wp_mesh_destroy_host(self.id)
            else:
                # use CUDA context guard to avoid side effects during garbage collection
                with self.device.context_guard:
                    self.runtime.core.wp_mesh_destroy_device(self.id)
        except (TypeError, AttributeError):
            # Suppress TypeError and AttributeError when callables become None during shutdown
            pass

    def _check_indices_device(self, action):
        """Raise on an out-of-range index on CUDA when ``warp.config.mode`` is ``"debug"``.

        Reading the result back synchronizes the stream, so skip the check
        during graph capture.
        """
        if warp.config.mode == "debug" and not self.device.is_capturing:
            if not self.runtime.core.wp_mesh_check_indices_device(
                self.device.context, self.indices.__ctype__(), len(self._points)
            ):
                raise RuntimeError(f"Failed to {action}: {self.runtime.get_error_string()}")

    def refit(self, *, rebuild_topology: builtins.bool = False):
        """Refit the BVH to the current vertex positions and triangle indices.

        Call after modifying vertex positions or triangle indices in place. The
        number of vertices and triangles must stay fixed, and each index must stay
        in ``[0, len(points))``. A refit that fails on an index can leave the mesh
        partly refit, so fix the indices and refit again before querying it.
        Position-only updates preserve triangle adjacency. For meshes constructed with
        ``support_sign_normal_with_topology=True``, pass ``rebuild_topology=True``
        after changing triangle indices, including changes to face or corner order.

        Args:
            rebuild_topology: Rebuild stored triangle adjacency from the current
                indices. Has no effect on meshes without topology support. BVH
                bounds and any winding-number data are updated regardless.

        Note:
            Under a CPU graph capture the refit is recorded and re-run on replay against the
            current ``points``. Such a graph is replay-only and cannot be serialized
            with :func:`warp.capture_save`.

            Rebuilding the adjacency allocates memory, so capturing
            ``refit(rebuild_topology=True)`` on a CUDA device requires the
            device's memory pool to be enabled, see
            :func:`warp.set_mempool_enabled`.

        Raises:
            RuntimeError: On the CPU, if an index is out of range. Under a CPU
                graph capture, :func:`warp.capture_launch` raises it instead. On
                CUDA, indices are only checked when ``warp.config.mode`` is
                ``"debug"`` and no graph capture is in progress.
        """

        if self.device.is_cpu:
            if not self.runtime.core.wp_mesh_refit_host(self.id):
                raise RuntimeError(f"Failed to refit mesh: {self.runtime.get_error_string()}")
        else:
            self._check_indices_device("refit mesh")
            if not self.runtime.core.wp_mesh_refit_device(self.id):
                raise RuntimeError(f"Failed to refit mesh: {self.runtime.get_error_string()}")
            self.runtime.verify_cuda_device(self.device)
        # The refit checks the indices, so rebuild the adjacency from them afterwards.
        if rebuild_topology:
            self._refit_topology()

    def _refit_topology(self):
        if self._triangle_neighbors is not None:
            from warp._src.geometry.delaunay import tri_tri_adjacency  # noqa: PLC0415

            neighbors = tri_tri_adjacency(
                self.indices.reshape((-1, 3)), vertex_count=len(self.points), return_neighbor_edge_indices=False
            )
            # Keep the native descriptor and captured queries pointing at the same allocation.
            warp.copy(self._triangle_neighbors, neighbors.flatten())

    def _retain_assigned_arrays(self, current, new):
        """Keep the arrays an assignment swaps alive while the native mesh can still read them.

        Under CPU graph capture, an assignment takes effect only at replay. Until then the native mesh keeps reading
        ``current``; each replay repoints it to ``new``, and it keeps reading ``new`` after the graph is destroyed,
        even if an eager assignment came in between. The graph keeps both arrays alive for its lifetime, and the
        mesh keeps them until :meth:`_release_unread_arrays` finds that neither can be read anymore.
        """
        apic_capture = warp._src.context._get_apic_capture_for_device(self.device)
        if apic_capture is None:
            return

        capture_ref = weakref.ref(apic_capture)
        for arr in (current, new):
            apic_capture.track_array(arr)
            apic_capture.track_array(arr.grad)
            self._capture_retained_arrays.append((capture_ref, arr))

    def _release_unread_arrays(self):
        """Release the arrays kept by :meth:`_retain_assigned_arrays` that the native mesh can no longer read.

        An array stays readable while its graph is alive, since a replay can repoint the mesh to it, and while the
        native mesh points at it.
        """
        read_ptrs = (
            self.runtime.core.wp_mesh_get_points_ptr_host(self.id),
            self.runtime.core.wp_mesh_get_velocities_ptr_host(self.id),
        )
        self._capture_retained_arrays = [
            (capture_ref, arr)
            for capture_ref, arr in self._capture_retained_arrays
            if capture_ref() is not None or arr.ptr in read_ptrs
        ]

    @property
    def indices(self):
        """The mesh's original flattened array of ``int32`` triangle indices.

        This property is read-only, because the mesh keeps reading the array it was
        constructed with. Modify the array in place and call :meth:`refit` before
        querying. For meshes with topology support, use
        ``refit(rebuild_topology=True)`` after index edits. The array's shape must
        remain unchanged. Construct a new mesh to use a different index array.
        """
        return self._indices

    @indices.setter
    def indices(self, value):
        # a mesh with topology support must rebuild its adjacency from the edited indices
        refit = "refit(rebuild_topology=True)" if self._triangle_neighbors is not None else "refit()"
        raise AttributeError(
            "Mesh.indices is read-only because the mesh keeps reading the array it was constructed with. "
            f"Edit that array in place and call {refit}, or construct a new Mesh."
        )

    @property
    def points(self):
        """The array of mesh's vertex positions of type :class:`warp.vec3`.

        The `Mesh.points` property has a custom setter method. Users can modify the vertex positions in-place,
        but :meth:`refit` must be called manually after such modifications. Alternatively, assigning a new array
        to this property is also supported. The new array must have the same shape as the original, and once assigned,
        The :class:`Mesh` will automatically perform a refit operation based on the new vertex positions.
        Assigning points preserves triangle adjacency. If triangle indices also changed,
        call ``refit(rebuild_topology=True)`` on meshes with topology support before querying.

        Under a CPU graph capture, an assignment is recorded and applied on each replay, in capture order, followed by
        the refit. The property returns the new array immediately, but kernels see it only once the graph is
        launched. Such a graph is replay-only and cannot be serialized with :func:`warp.capture_save`.
        """
        return self._points

    @points.setter
    def points(self, points_new):
        if points_new.device != self._points.device:
            raise RuntimeError(
                "The new points and the original points must live on the same device, the "
                f"new points are on {points_new.device} while the old points are on {self._points.device}."
            )

        if points_new.ndim != 1 or points_new.shape[0] != self._points.shape[0]:
            raise RuntimeError(
                "The new points and the original points must have the same shape, the "
                f"new points' shape is {points_new.shape}, while the old points' shape is {self._points.shape}."
            )

        if self.device.is_cpu:
            self._retain_assigned_arrays(self._points, points_new)
            succeeded = self.runtime.core.wp_mesh_set_points_host(self.id, points_new.__ctype__())
            self._release_unread_arrays()
            if not succeeded:
                raise RuntimeError(f"Failed to set mesh points: {self.runtime.get_error_string()}")
            self._points = points_new
        else:
            self._check_indices_device("set mesh points")
            if not self.runtime.core.wp_mesh_set_points_device(self.id, points_new.__ctype__()):
                raise RuntimeError(f"Failed to set mesh points: {self.runtime.get_error_string()}")
            self._points = points_new
            self.runtime.verify_cuda_device(self.device)

    @property
    def velocities(self):
        """The array of mesh's velocities of type :class:`warp.vec3`.

        This is a property with a custom setter method. Users can modify the velocities in-place,
        or assign a new array to this property. No refitting is needed for changing velocities.

        Under a CPU graph capture, an assignment is recorded and applied on each replay, in capture order. The property
        returns the new array immediately, but kernels see it only once the graph is launched. Such a graph is
        replay-only and cannot be serialized with :func:`warp.capture_save`.
        """
        return self._velocities

    @velocities.setter
    def velocities(self, velocities_new):
        if velocities_new.device != self._velocities.device:
            raise RuntimeError(
                "The new points and the original points must live on the same device, the "
                f"new points are on {velocities_new.device} while the old points are on {self._velocities.device}."
            )

        if velocities_new.ndim != 1 or velocities_new.shape[0] != self._velocities.shape[0]:
            raise RuntimeError(
                "The new points and the original points must have the same shape, the "
                f"new points' shape is {velocities_new.shape}, while the old points' shape is {self._velocities.shape}."
            )

        if self.device.is_cpu:
            self._retain_assigned_arrays(self._velocities, velocities_new)
        self._velocities = velocities_new
        if self.device.is_cpu:
            self.runtime.core.wp_mesh_set_velocities_host(self.id, velocities_new.__ctype__())
            self._release_unread_arrays()
        else:
            self.runtime.core.wp_mesh_set_velocities_device(self.id, velocities_new.__ctype__())
            self.runtime.verify_cuda_device(self.device)


# Must match wp_volume_validation_result in warp/native/warp.h.
_VOLUME_VALIDATION_SUCCESS = 1
_VOLUME_VALIDATION_UNSUPPORTED_LAYOUT = 2
_VOLUME_VALIDATION_INDEX_LIMIT_EXCEEDED = 3


class Volume:
    """Sparse volumetric data structure based on NanoVDB for efficient 3D sampling."""

    CLOSEST = constant(0)
    """Enum value to specify nearest-neighbor interpolation during sampling"""
    LINEAR = constant(1)
    """Enum value to specify trilinear interpolation during sampling"""
    _NANOVDB_LEAF_TABLE_COUNT: ClassVar[int] = 512
    _NANOVDB_NAME_SIZE: ClassVar[int] = 256

    class RebuildInfo(NamedTuple):
        """Capacity metadata for a :class:`Volume` allocated with rebuild support.

        The counts describe reserved storage, not the currently active topology.
        Use :meth:`Volume.get_active_stats` to query the current grid metadata.
        """

        kind: str | None
        """Input kind used for rebuilds. One of ``"tiles"``, ``"voxels"``, or ``None`` when the volume is not rebuildable."""
        max_voxel_count: int
        """Maximum active voxel or index count reserved for rebuilds."""
        max_leaf_node_count: int
        """Maximum NanoVDB leaf node count reserved for rebuilds."""
        max_lower_node_count: int
        """Maximum NanoVDB lower internal node count reserved for rebuilds."""
        max_upper_node_count: int
        """Maximum NanoVDB upper internal node count reserved for rebuilds."""

    class ActiveStats(NamedTuple):
        """Active topology statistics from the current :class:`Volume` grid metadata."""

        voxel_count: int
        """Current active voxel or index count."""
        leaf_node_count: int
        """Current NanoVDB leaf node count."""
        lower_node_count: int
        """Current NanoVDB lower internal node count."""
        upper_node_count: int
        """Current NanoVDB upper internal node count."""

    def __new__(cls, *args, **kwargs):
        instance = super().__new__(cls)
        instance.id = None
        return instance

    def __init__(self, data: array, copy: builtins.bool = True):
        """Class representing a sparse grid.

        Attributes:
            id: Object ID to pass to kernel parameters and struct fields of type :class:`warp.handle`.
              Keep this volume alive while its ID is in use.

        Args:
            data: Array of bytes representing the volume in NanoVDB format.
            copy: Whether the incoming data will be copied or aliased.
        """

        # keep a runtime reference for orderly destruction
        self.runtime = warp._src.context.runtime
        self._rebuild_info = Volume.RebuildInfo(None, 0, 0, 0, 0)
        self._rebuild_bg_value = None
        self._rebuild_bg_type = None

        if data is None:
            return
        self.device = data.device

        owner = False
        if self.device.is_cpu:
            self.id = self.runtime.core.wp_volume_create_host(
                ctypes.cast(data.ptr, ctypes.c_void_p), data.size, copy, owner
            )
        else:
            self.id = self.runtime.core.wp_volume_create_device(
                self.device.context, ctypes.cast(data.ptr, ctypes.c_void_p), data.size, copy, owner
            )

        if self.id == 0:
            raise RuntimeError("Failed to create volume from input array")

    def __del__(self):
        if not self.id:
            return

        try:
            if self.device.is_cpu:
                self.runtime.core.wp_volume_destroy_host(self.id)
            else:
                # use CUDA context guard to avoid side effects during garbage collection
                with self.device.context_guard:
                    self.runtime.core.wp_volume_destroy_device(self.id)
        except (TypeError, AttributeError):
            # Suppress TypeError and AttributeError when callables become None during shutdown
            pass

    def array(self) -> array:
        """Return the raw memory buffer of the :class:`Volume` as an array."""

        buf = ctypes.c_void_p(0)
        size = ctypes.c_uint64(0)
        self.runtime.core.wp_volume_get_buffer_info(self.id, ctypes.byref(buf), ctypes.byref(size))
        return array(ptr=buf.value, dtype=uint8, shape=size.value, device=self.device)

    def get_tile_count(self) -> int:
        """Return the number of tiles (NanoVDB leaf nodes) of the volume."""

        voxel_count, tile_count = (
            ctypes.c_uint64(0),
            ctypes.c_uint32(0),
        )
        self.runtime.core.wp_volume_get_tile_and_voxel_count(
            self.id, ctypes.byref(tile_count), ctypes.byref(voxel_count)
        )
        return tile_count.value

    def get_tiles(self, out: array | None = None) -> array:
        """Return the integer coordinates of all allocated tiles for this volume.

        Args:
            out: If provided, use the `out` array to store the tile coordinates, otherwise
                a new array will be allocated. ``out`` must be a contiguous array
                of ``tile_count`` ``vec3i`` or ``tile_count x 3`` ``int32``
                on the same device as this volume.

        Note:
            Under a CPU graph capture the query is recorded and re-run on replay, so ``out`` receives the
            coordinates of the topology at replay time, including that of a rebuild recorded earlier in the
            capture. Such a graph is replay-only and cannot be serialized with :func:`warp.capture_save`.
        """

        if self.id == 0:
            raise RuntimeError("Invalid Volume")

        tile_count = self.get_tile_count()
        if out is None:
            out = warp.empty(dtype=int32, shape=(tile_count, 3), device=self.device)
        elif out.device != self.device or out.shape[0] < tile_count:
            raise RuntimeError(f"'out' array must an array with at least {tile_count} rows on device {self.device}")
        elif not _is_contiguous_vec_like_array(out, vec_length=3, scalar_types=(int32,)):
            raise RuntimeError(
                "'out' must be a contiguous 1D array with type vec3i or a 2D array of type int32 with shape (N, 3) "
            )

        if self.device.is_cpu:
            self._track_capture_arrays(out)
            self.runtime.core.wp_volume_get_tiles_host(self.id, out.ptr)
        else:
            self.runtime.core.wp_volume_get_tiles_device(self.id, out.ptr)

        return out

    def get_voxel_count(self) -> int:
        """Return the number of allocated voxel slots.

        For rebuildable volumes, this returns the reserved voxel capacity.
        Use :meth:`get_active_stats` to query the current topology.

        The allocation count can exceed the ``2**31 - 1`` indexable voxels
        supported by :func:`warp.volume_voxel_count` and
        :func:`warp.volume_lookup_index`.
        """

        voxel_count, tile_count = (
            ctypes.c_uint64(0),
            ctypes.c_uint32(0),
        )
        self.runtime.core.wp_volume_get_tile_and_voxel_count(
            self.id, ctypes.byref(tile_count), ctypes.byref(voxel_count)
        )
        return voxel_count.value

    def get_active_stats(self) -> Volume.ActiveStats:
        """Return actual topology statistics from the current grid metadata.

        For rebuildable volumes, this reports the current active topology rather
        than the reserved capacity returned by :meth:`get_rebuild_info`. For
        non-rebuildable volumes, these counts match the allocated grid topology.

        Returns:
            A :class:`Volume.ActiveStats` tuple containing the active voxel,
            leaf, lower, and upper node counts.
        """

        voxel_count = ctypes.c_uint64(0)
        leaf_count = ctypes.c_uint32(0)
        lower_count = ctypes.c_uint32(0)
        upper_count = ctypes.c_uint32(0)
        self.runtime.core.wp_volume_get_active_stats(
            self.id,
            ctypes.byref(voxel_count),
            ctypes.byref(leaf_count),
            ctypes.byref(lower_count),
            ctypes.byref(upper_count),
        )
        return Volume.ActiveStats(voxel_count.value, leaf_count.value, lower_count.value, upper_count.value)

    def get_voxels(self, out: array | None = None) -> array:
        """Return the integer coordinates of all allocated voxels for this volume.

        Args:
            out: If provided, use the `out` array to store the voxel coordinates, otherwise
                a new array will be allocated. `out` must be a contiguous array of ``voxel_count`` ``vec3i`` or ``voxel_count x 3`` ``int32``
                on the same device as this volume.

        Note:
            Under a CPU graph capture the query is recorded and re-run on replay, so ``out`` receives the
            coordinates of the topology at replay time, including that of a rebuild recorded earlier in the
            capture. Such a graph is replay-only and cannot be serialized with :func:`warp.capture_save`.
        """

        if self.id == 0:
            raise RuntimeError("Invalid Volume")

        voxel_count = self.get_voxel_count()
        if out is None:
            out = warp.empty(dtype=int32, shape=(voxel_count, 3), device=self.device)
        elif out.device != self.device or out.shape[0] < voxel_count:
            raise RuntimeError(f"'out' array must an array with at least {voxel_count} rows on device {self.device}")
        elif not _is_contiguous_vec_like_array(out, vec_length=3, scalar_types=(int32,)):
            raise RuntimeError(
                "'out' must be a contiguous 1D array with type vec3i or a 2D array of type int32 with shape (N, 3) "
            )

        if self.device.is_cpu:
            self._track_capture_arrays(out)
            self.runtime.core.wp_volume_get_voxels_host(self.id, out.ptr)
        else:
            self.runtime.core.wp_volume_get_voxels_device(self.id, out.ptr)

        return out

    def get_voxel_size(self) -> tuple[float, float, float]:
        """Return the voxel size, i.e, world coordinates of voxel's diagonal vector"""

        if self.id == 0:
            raise RuntimeError("Invalid Volume")

        dx, dy, dz = ctypes.c_float(0), ctypes.c_float(0), ctypes.c_float(0)
        self.runtime.core.wp_volume_get_voxel_size(self.id, ctypes.byref(dx), ctypes.byref(dy), ctypes.byref(dz))
        return (dx.value, dy.value, dz.value)

    class GridInfo(NamedTuple):
        """Grid metadata"""

        name: str
        """Grid name"""
        size_in_bytes: int
        """Size of this grid's data, in bytes"""

        grid_index: int
        """Index of this grid in the data buffer"""
        grid_count: int
        """Total number of grids in the data buffer"""
        type_str: str
        """String describing the type of the grid values"""

        translation: vec3f
        """Index-to-world translation"""
        transform_matrix: mat33f
        """Linear part of the index-to-world transform"""

    @staticmethod
    def _decode_nvdb_name(name_ptr: int) -> str:
        """Decode a fixed-size NanoVDB name field."""
        name = ctypes.string_at(name_ptr, Volume._NANOVDB_NAME_SIZE)
        terminator = name.find(b"\0")
        if terminator < 0:
            raise RuntimeError("Invalid NanoVDB name")
        return name[:terminator].decode("ascii")

    def get_grid_info(self) -> Volume.GridInfo:
        """Return the metadata associated with this Volume."""

        grid_index = ctypes.c_uint32(0)
        grid_count = ctypes.c_uint32(0)
        grid_size = ctypes.c_uint64(0)
        translation_buffer = (ctypes.c_float * 3)()
        transform_buffer = (ctypes.c_float * 9)()
        type_str_buffer = (ctypes.c_char * 16)()

        name = self.runtime.core.wp_volume_get_grid_info(
            self.id,
            ctypes.byref(grid_size),
            ctypes.byref(grid_index),
            ctypes.byref(grid_count),
            translation_buffer,
            transform_buffer,
            type_str_buffer,
        )

        if name is None:
            raise RuntimeError("Invalid volume")

        return Volume.GridInfo(
            Volume._decode_nvdb_name(name),
            grid_size.value,
            grid_index.value,
            grid_count.value,
            type_str_buffer.value.decode("ascii"),
            vec3f.from_buffer_copy(translation_buffer),
            mat33f.from_buffer_copy(transform_buffer),
        )

    _nvdb_type_to_dtype: ClassVar[dict[str, type]] = {
        "float": float32,
        "double": float64,
        "int16": int16,
        "int32": int32,
        "int64": int64,
        "Vec3f": vec3f,
        "Vec3d": vec3d,
        "Half": float16,
        "uint32": uint32,
        "bool": bool,
        "Vec4f": vec4f,
        "Vec4d": vec4d,
        "Vec3u8": vec3ub,
        "Vec3u16": vec3us,
        "uint8": uint8,
    }

    @property
    def dtype(self) -> type:
        """Type of the Volume's values as a Warp type.

        If the grid does not contain values (e.g. index grids) or if the NanoVDB type is not
        representable as a Warp type, returns ``None``.
        """
        return Volume._nvdb_type_to_dtype.get(self.get_grid_info().type_str, None)

    _nvdb_index_types = ("Index", "OnIndex", "IndexMask", "OnIndexMask")

    @property
    def is_index(self) -> bool:
        """Whether this Volume contains an index grid, that is, a type of grid that does
        not explicitly store values but associates each voxel to linearized index.
        """

        return self.get_grid_info().type_str in Volume._nvdb_index_types

    @property
    def is_rebuildable(self) -> bool:
        """Whether this volume was allocated with persistent capacity for :meth:`rebuild`."""

        return self._rebuild_info.kind is not None

    def get_rebuild_info(self) -> Volume.RebuildInfo:
        """Return rebuild input kind and reserved capacity metadata.

        Returns:
            A :class:`Volume.RebuildInfo` tuple. ``kind`` is ``"tiles"`` for
            volumes created by :meth:`allocate_by_tiles`, ``"voxels"`` for
            volumes created by :meth:`allocate_by_voxels`, and ``None`` for
            volumes that cannot be rebuilt. Capacity fields are zero when
            ``kind`` is ``None``.
        """

        return self._rebuild_info

    def get_feature_array_count(self) -> int:
        """Return the number of supplemental data arrays stored alongside the grid"""

        return self.runtime.core.wp_volume_get_blind_data_count(self.id)

    class FeatureArrayInfo(NamedTuple):
        """Metadata for a supplemental data array"""

        name: str
        """Name of the data array"""
        ptr: int
        """Memory address of the start of the array"""

        value_size: int
        """Size in bytes of the array values"""
        value_count: int
        """Number of values in the array"""
        type_str: str
        """String describing the type of the array values"""

    def get_feature_array_info(self, feature_index: int) -> Volume.FeatureArrayInfo:
        """Return the metadata associated to the feature array at ``feature_index``."""

        buf = ctypes.c_void_p(0)
        value_count = ctypes.c_uint64(0)
        value_size = ctypes.c_uint32(0)
        type_str_buffer = (ctypes.c_char * 16)()

        name = self.runtime.core.wp_volume_get_blind_data_info(
            self.id,
            feature_index,
            ctypes.byref(buf),
            ctypes.byref(value_count),
            ctypes.byref(value_size),
            type_str_buffer,
        )

        if buf.value is None or name is None:
            raise RuntimeError("Invalid feature array")

        return Volume.FeatureArrayInfo(
            Volume._decode_nvdb_name(name),
            buf.value,
            value_size.value,
            value_count.value,
            type_str_buffer.value.decode("ascii"),
        )

    def feature_array(self, feature_index: int, dtype=None) -> array:
        """Return one the grid's feature data arrays as a Warp array.

        Args:
            feature_index: Index of the supplemental data array in the grid
            dtype: Data type for the returned Warp array.
              If not provided, will be deduced from the array metadata.
        """

        info = self.get_feature_array_info(feature_index)

        if dtype is None:
            try:
                dtype = Volume._nvdb_type_to_dtype[info.type_str]
            except KeyError:
                # Unknown type, default to byte array
                dtype = uint8

        value_count = info.value_count
        value_size = info.value_size

        if type_size_in_bytes(dtype) == 1:
            # allow requesting a byte array from any type
            value_count *= value_size
            value_size = 1
        elif value_size == 1 and (value_count % type_size_in_bytes(dtype)) == 0:
            # allow converting a byte array to any type
            value_size = type_size_in_bytes(dtype)
            value_count = value_count // value_size

        if type_size_in_bytes(dtype) != value_size:
            raise RuntimeError(f"Cannot cast feature data of size {value_size} to array dtype {type_repr(dtype)}")

        return array(ptr=info.ptr, dtype=dtype, shape=value_count, device=self.device)

    @classmethod
    def load_from_nvdb(cls, file_or_buffer, device=None) -> Volume:
        """Create a :class:`Volume` object from a serialized NanoVDB file or in-memory buffer.

        Returns:
            A :class:`Volume` object.
        """
        try:
            data = file_or_buffer.read()
        except AttributeError:
            data = file_or_buffer

        magic, version, grid_count, codec = struct.unpack("<QIHH", data[0:16])
        if magic not in (0x304244566F6E614E, 0x324244566F6E614E):  # NanoVDB0 or NanoVDB2 in hex, little-endian
            raise RuntimeError("NanoVDB signature not found")
        if version >> 21 != 32:  # checking major version
            raise RuntimeError("Unsupported NanoVDB version")

        # Skip over segment metadata, store total payload size
        grid_data_offset = 16  # sizeof(FileHeader)
        tot_file_size = 0
        for _ in range(grid_count):
            grid_file_size = struct.unpack("<Q", data[grid_data_offset + 8 : grid_data_offset + 16])[0]
            tot_file_size += grid_file_size

            grid_name_size = struct.unpack("<I", data[grid_data_offset + 136 : grid_data_offset + 140])[0]
            grid_data_offset += 176 + grid_name_size  # sizeof(FileMetadata) + grid name

        file_end = grid_data_offset + tot_file_size

        if codec == 0:  # no compression
            grid_data = data[grid_data_offset:file_end]
        elif codec == 1:  # zip compression
            grid_data = bytearray()
            while grid_data_offset < file_end:
                chunk_size = struct.unpack("<Q", data[grid_data_offset : grid_data_offset + 8])[0]
                grid_data_offset += 8
                grid_data += zlib.decompress(data[grid_data_offset : grid_data_offset + chunk_size])
                grid_data_offset += chunk_size
        elif codec == 2:  # blosc compression
            try:
                import blosc  # noqa: PLC0415
            except ImportError as err:
                raise RuntimeError(
                    f"NanoVDB buffer is compressed using blosc, but Python module could not be imported: {err}"
                ) from err

            grid_data = bytearray()
            while grid_data_offset < file_end:
                chunk_size = struct.unpack("<Q", data[grid_data_offset : grid_data_offset + 8])[0]
                grid_data_offset += 8
                grid_data += blosc.decompress(data[grid_data_offset : grid_data_offset + chunk_size])
                grid_data_offset += chunk_size
        else:
            raise RuntimeError(f"Unsupported codec code: {codec}")

        magic = struct.unpack("<Q", grid_data[0:8])[0]
        if magic not in (0x304244566F6E614E, 0x314244566F6E614E):  # NanoVDB0 or NanoVDB1 in hex, little-endian
            raise RuntimeError("NanoVDB signature not found on grid!")

        grid_array = np.frombuffer(grid_data, dtype=np.byte)
        warp.init()
        validation_result = warp._src.context.runtime.core.wp_volume_validate_host(
            grid_array.ctypes.data, grid_array.size
        )
        if validation_result == _VOLUME_VALIDATION_UNSUPPORTED_LAYOUT:
            raise RuntimeError("Unsupported NanoVDB tree layout")
        if validation_result == _VOLUME_VALIDATION_INDEX_LIMIT_EXCEEDED:
            raise RuntimeError("NanoVDB index grid exceeds Warp's limit of 2**31 - 1 indexable voxels")
        if validation_result != _VOLUME_VALIDATION_SUCCESS:
            raise RuntimeError("Invalid NanoVDB grid structure")

        data_array = array(grid_array, device=device)
        return cls(data_array)

    def save_to_nvdb(self, path, codec: Literal["none", "zip", "blosc"] = "none"):
        """Serialize the :class:`Volume` into a NanoVDB (``.nvdb``) file.

        Args:
            path: File path where the ``.nvdb`` file will be saved.
            codec: Compression codec to use. Defaults to ``"none"``.
                Available options:

                - ``"none"`` - No compression
                - ``"zip"`` - ZIP compression
                - ``"blosc"`` - BLOSC compression (requires ``blosc`` package)
        """

        codec_dict = {"none": 0, "zip": 1, "blosc": 2}

        class FileHeader(ctypes.Structure):
            _fields_ = (
                ("magic", ctypes.c_uint64),
                ("version", ctypes.c_uint32),
                ("gridCount", ctypes.c_uint16),
                ("codec", ctypes.c_uint16),
            )

        class FileMetaData(ctypes.Structure):
            _fields_ = (
                ("gridSize", ctypes.c_uint64),
                ("fileSize", ctypes.c_uint64),
                ("nameKey", ctypes.c_uint64),
                ("voxelCount", ctypes.c_uint64),
                ("gridType", ctypes.c_uint32),
                ("gridClass", ctypes.c_uint32),
                ("worldBBox", ctypes.c_double * 6),
                ("indexBBox", ctypes.c_int32 * 6),
                ("voxelSize", ctypes.c_double * 3),
                ("nameSize", ctypes.c_uint32),
                ("nodeCount", ctypes.c_uint32 * 4),
                ("tileCount", ctypes.c_uint32 * 3),
                ("codec", ctypes.c_uint16),
                ("blindDataCount", ctypes.c_uint16),
                ("version", ctypes.c_uint32),
            )

        class GridData(ctypes.Structure):
            _fields_ = (
                ("magic", ctypes.c_uint64),
                ("checksum", ctypes.c_uint64),
                ("version", ctypes.c_uint32),
                ("flags", ctypes.c_uint32),
                ("gridIndex", ctypes.c_uint32),
                ("gridCount", ctypes.c_uint32),
                ("gridSize", ctypes.c_uint64),
                ("gridName", ctypes.c_char * 256),
                ("map", ctypes.c_byte * 264),
                ("worldBBox", ctypes.c_double * 6),
                ("voxelSize", ctypes.c_double * 3),
                ("gridClass", ctypes.c_uint32),
                ("gridType", ctypes.c_uint32),
                ("blindMetadataOffset", ctypes.c_int64),
                ("blindMetadataCount", ctypes.c_uint32),
                ("data0", ctypes.c_uint32),
                ("data1", ctypes.c_uint64),
                ("data2", ctypes.c_uint64),
            )

        class TreeData(ctypes.Structure):
            _fields_ = (
                ("nodeOffset", ctypes.c_int64 * 4),
                ("nodeCount", ctypes.c_uint32 * 3),
                ("tileCount", ctypes.c_uint32 * 3),
                ("voxelCount", ctypes.c_uint64),
            )

        NVDB_MAGIC = 0x304244566F6E614E

        try:
            codec_int = codec_dict[codec]
        except KeyError as err:
            raise RuntimeError(f"Unsupported codec requested: {codec}") from err

        if codec_int == 2:
            try:
                import blosc  # noqa: PLC0415
            except ImportError as err:
                raise RuntimeError(
                    f"blosc compression was requested, but Python module could not be imported: {err}"
                ) from err

        data = self.array().numpy()
        grid_data = GridData.from_buffer(data)

        if grid_data.gridIndex > 0:
            raise RuntimeError(
                "Saving of aliased Volumes is not supported. Use `save_to_nvdb` on the original volume, before any `load_next_grid` calls."
            )

        file_header = FileHeader(NVDB_MAGIC, grid_data.version, grid_data.gridCount, codec_int)

        tree_offset = ctypes.sizeof(GridData)
        min_root_offset = tree_offset + ctypes.sizeof(TreeData)
        index_bbox_struct = struct.Struct("<6i")
        grid_data_offset = 0
        all_file_meta_data = []
        for i in range(file_header.gridCount):
            if i > 0:
                grid_data = GridData.from_buffer(data, grid_data_offset)
            current_grid_data = data[grid_data_offset : grid_data_offset + grid_data.gridSize]
            tree_data = TreeData.from_buffer(current_grid_data, tree_offset)
            # The root begins with the index-space bounding box. Node offsets are relative to TreeData.
            root_offset = tree_offset + tree_data.nodeOffset[3]
            if not min_root_offset <= root_offset <= len(current_grid_data) - index_bbox_struct.size:
                raise RuntimeError("Invalid NanoVDB root offset")
            index_bbox = index_bbox_struct.unpack_from(current_grid_data, root_offset)

            grid_name = grid_data.gridName
            name_key = 0
            # Match NanoVDB's unsigned 64-bit stringHash for file metadata lookups.
            for byte in grid_name:
                name_key = (name_key * 67 + byte + (name_key >> 56)) & ((1 << 64) - 1)

            if codec_int == 1:  # zip compression
                compressed_data = zlib.compress(current_grid_data)
                compressed_size = len(compressed_data)
            elif codec_int == 2:  # blosc compression
                compressed_data = blosc.compress(current_grid_data)
                compressed_size = len(compressed_data)
            else:  # no compression
                compressed_data = current_grid_data
                compressed_size = grid_data.gridSize

            file_meta_data = FileMetaData()
            file_meta_data.gridSize = grid_data.gridSize
            file_meta_data.fileSize = compressed_size
            file_meta_data.nameKey = name_key
            file_meta_data.voxelCount = tree_data.voxelCount
            file_meta_data.gridType = grid_data.gridType
            file_meta_data.gridClass = grid_data.gridClass
            file_meta_data.worldBBox = grid_data.worldBBox
            file_meta_data.indexBBox[:] = index_bbox
            file_meta_data.voxelSize = grid_data.voxelSize
            file_meta_data.nameSize = len(grid_name) + 1  # including the closing 0x0
            file_meta_data.nodeCount[:] = (*tree_data.nodeCount, 1)
            file_meta_data.tileCount[:] = tree_data.tileCount
            file_meta_data.codec = codec_int
            file_meta_data.blindDataCount = grid_data.blindMetadataCount
            file_meta_data.version = grid_data.version

            grid_data_offset += file_meta_data.gridSize

            all_file_meta_data.append((file_meta_data, grid_name, compressed_data))

        with open(path, "wb") as nvdb:
            nvdb.write(file_header)
            for file_meta_data, grid_name, _ in all_file_meta_data:
                nvdb.write(file_meta_data)
                nvdb.write(grid_name + b"\x00")

            for file_meta_data, _, compressed_data in all_file_meta_data:
                if codec_int > 0:
                    chunk_size = struct.pack("<Q", file_meta_data.fileSize)
                    nvdb.write(chunk_size)
                nvdb.write(compressed_data)

        return path

    @classmethod
    def load_from_address(cls, grid_ptr: int, buffer_size: int = 0, device=None) -> Volume:
        """Create a new :class:`Volume` aliasing an in-memory grid buffer.

        In contrast to :meth:`load_from_nvdb` which should be used to load serialized NanoVDB grids,
        here the buffer must be uncompressed and must not contain file header information.
        If the passed address does not contain a NanoVDB grid, the behavior of this function is undefined.

        Args:
            grid_ptr: Integer address of the start of the grid buffer.
            buffer_size: Size of the buffer, in bytes.
              If not provided, the size will be assumed to be that of the single grid starting at ``grid_ptr``.
            device: Device of the buffer and of the returned :class:`Volume`.
              If not provided, the current Warp device is assumed.

        Returns:
            The newly created :class:`Volume`.

        Raises:
            RuntimeError: If ``grid_ptr`` is invalid (null pointer).
            RuntimeError: If a Warp Volume has already been created for this grid address.
        """
        warp.init()

        if not grid_ptr:
            raise RuntimeError("Invalid grid buffer pointer")

        # Check that a Volume has not already been created for this address
        # (to allow this we would need to ref-count the volume descriptor)
        existing_buf = ctypes.c_void_p(0)
        existing_size = ctypes.c_uint64(0)
        warp._src.context.runtime.core.wp_volume_get_buffer_info(
            grid_ptr, ctypes.byref(existing_buf), ctypes.byref(existing_size)
        )

        if existing_buf.value is not None:
            raise RuntimeError("A Warp Volume has already been created for this grid, aliasing it is not possible.")

        data_array = array(ptr=grid_ptr, dtype=uint8, shape=buffer_size, device=device)

        return cls(data_array, copy=False)

    def load_next_grid(self) -> Volume | None:
        """Create a new :class:`Volume` for the next grid that is linked to by this :class:`Volume`.

        The existence of a next grid is determined by checking if there are more grids in the sequence
        (based on ``grid_index`` and ``grid_count`` metadata) and if there is sufficient buffer space
        remaining in this :class:`Volume`'s in-memory buffer.

        Returns:
            The newly created :class:`Volume`, or ``None`` if there is no next grid.
        """

        grid = self.get_grid_info()

        array = self.array()

        if grid.grid_index + 1 >= grid.grid_count or array.capacity <= grid.size_in_bytes:
            return None

        next_volume = Volume.load_from_address(
            array.ptr + grid.size_in_bytes, buffer_size=array.capacity - grid.size_in_bytes, device=self.device
        )
        # Make the new Volume keep a reference to the current grid, as we're aliasing its buffer
        next_volume._previous_grid = self

        return next_volume

    @classmethod
    def load_from_numpy(
        cls,
        ndarray: np.ndarray,
        min_world=(0.0, 0.0, 0.0),
        voxel_size: int | float | list[float] | tuple[float, float, float] = 1.0,
        bg_value=0.0,
        device: warp.DeviceLike = None,
    ) -> Volume:
        """Create a :class:`Volume` object from a dense 3D NumPy array.

        Args:
            min_world: The 3D coordinate of the lower corner of the volume.
            voxel_size: The size of each voxel in spatial
                coordinates. Can be a scalar for isotropic voxels or a 3-element
                sequence ``(sx, sy, sz)`` for anisotropic voxels.
            bg_value: Value of unallocated voxels of the volume. A four-dimensional ``ndarray`` with a
                length-three last axis makes a ``vec3f`` volume. For scalar data, a Python ``int``
                ``bg_value`` makes an ``int32`` volume; other values make a ``float32`` volume.
            device: The device to create the volume on.

        Returns:
            A ``warp.Volume`` object.
        """
        voxel_size = cls._normalize_voxel_size(voxel_size)

        target_shape = (
            math.ceil(ndarray.shape[0] / 8) * 8,
            math.ceil(ndarray.shape[1] / 8) * 8,
            math.ceil(ndarray.shape[2] / 8) * 8,
        )
        if hasattr(bg_value, "__len__"):
            # vec3, assuming the numpy array is 4D
            padded_array = np.full(
                shape=(target_shape[0], target_shape[1], target_shape[2], 3), fill_value=bg_value, dtype=np.single
            )
            padded_array[0 : ndarray.shape[0], 0 : ndarray.shape[1], 0 : ndarray.shape[2], :] = ndarray
        else:
            padded_amount = (
                math.ceil(ndarray.shape[0] / 8) * 8 - ndarray.shape[0],
                math.ceil(ndarray.shape[1] / 8) * 8 - ndarray.shape[1],
                math.ceil(ndarray.shape[2] / 8) * 8 - ndarray.shape[2],
            )

            # Manual padding to avoid np.pad compatibility issues with code coverage tools (e.g., coverage.py)
            target_shape = (
                ndarray.shape[0] + padded_amount[0],
                ndarray.shape[1] + padded_amount[1],
                ndarray.shape[2] + padded_amount[2],
            )
            padded_array = np.full(target_shape, bg_value, dtype=ndarray.dtype)
            padded_array[: ndarray.shape[0], : ndarray.shape[1], : ndarray.shape[2]] = ndarray

        shape = padded_array.shape
        volume = warp.Volume.allocate(
            min_world,
            [
                min_world[0] + (shape[0] - 1) * voxel_size[0],
                min_world[1] + (shape[1] - 1) * voxel_size[1],
                min_world[2] + (shape[2] - 1) * voxel_size[2],
            ],
            voxel_size,
            bg_value=bg_value,
            points_in_world_space=True,
            translation=min_world,
            device=device,
        )

        # Populate volume
        if hasattr(bg_value, "__len__"):
            warp.launch(
                warp._src.utils.copy_dense_volume_to_nano_vdb_v,
                dim=(shape[0], shape[1], shape[2]),
                inputs=[volume.id, warp.array(padded_array, dtype=warp.vec3, device=device)],
                device=device,
            )
        elif isinstance(bg_value, int):
            warp.launch(
                warp._src.utils.copy_dense_volume_to_nano_vdb_i,
                dim=shape,
                inputs=[volume.id, warp.array(padded_array, dtype=warp.int32, device=device)],
                device=device,
            )
        else:
            warp.launch(
                warp._src.utils.copy_dense_volume_to_nano_vdb_f,
                dim=shape,
                inputs=[volume.id, warp.array(padded_array, dtype=warp.float32, device=device)],
                device=device,
            )

        return volume

    @classmethod
    def allocate(
        cls,
        min: list[int],
        max: list[int],
        voxel_size: int | float | list[float] | tuple[float, float, float],
        bg_value=0.0,
        translation=(0.0, 0.0, 0.0),
        points_in_world_space=False,
        device: warp.DeviceLike = None,
    ) -> Volume:
        """Allocate a new Volume based on the bounding box defined by min and max.

        Allocate a volume that is large enough to contain voxels [min[0], min[1], min[2]] - [max[0], max[1], max[2]], inclusive.
        If points_in_world_space is true, then min and max are first converted to index space using the given voxel size
        (per-axis for anisotropic volumes) and translation, and the volume is allocated with those.

        The smallest unit of allocation is a dense tile of 8x8x8 voxels, the requested bounding box is rounded up to tiles, and
        the resulting tiles will be available in the new volume.

        Args:
            min: Lower 3D coordinates of the bounding box in index space or world space, inclusive.
            max: Upper 3D coordinates of the bounding box in index space or world space, inclusive.
            voxel_size: Voxel size(s) of the new volume. Can be a scalar for isotropic
                voxels or a 3-element sequence ``(sx, sy, sz)`` for anisotropic voxels.
            bg_value: Value of unallocated voxels of the volume, also defines the volume's type.
              An index volume will be created if ``bg_value`` is ``None``.
              Other supported grid types are ``int32``, ``uint32``, ``int64``, ``float32``, ``float64``,
              ``vec3f``, ``vec3d``, ``vec4f``, and ``vec4d``. A plain list or NumPy array always makes a
              single-precision grid: ``vec3f`` for three values, ``vec4f`` for four. To get a
              double-precision grid, pass a Warp vector such as ``vec3d``.
            translation: Translation between the index and world spaces.
            device: The device to create the volume on.
        """
        voxel_size = cls._normalize_voxel_size(voxel_size)

        if points_in_world_space:
            vs = np.asarray(voxel_size, dtype=np.float32)
            min = np.around((np.array(min, dtype=np.float32) - translation) / vs)
            max = np.around((np.array(max, dtype=np.float32) - translation) / vs)

        tile_min = np.array(min, dtype=np.int32) // 8
        tile_max = np.array(max, dtype=np.int32) // 8
        tiles = np.array(
            [
                [i, j, k]
                for i in range(tile_min[0], tile_max[0] + 1)
                for j in range(tile_min[1], tile_max[1] + 1)
                for k in range(tile_min[2], tile_max[2] + 1)
            ],
            dtype=np.int32,
        )
        tile_points = array(tiles * 8, device=device)

        return cls.allocate_by_tiles(tile_points, voxel_size, bg_value, translation, device)

    @staticmethod
    def _normalize_voxel_size(
        voxel_size: int | float | np.floating | np.integer | list[float] | tuple[float, float, float] | np.ndarray,
    ) -> tuple[float, float, float]:
        """Return *voxel_size* as a validated 3-tuple of positive, finite floats.

        Accepts a scalar (Python numeric or NumPy scalar) or a 3-element
        sequence and always returns a ``(float, float, float)`` tuple.

        Raises:
            TypeError: If *voxel_size* is not a numeric scalar or sequence.
            ValueError: If the sequence length is not 3, or any component
                is zero, negative, or non-finite.
        """
        if isinstance(voxel_size, (int, float, np.floating, np.integer)):
            s = float(voxel_size)
            voxel_size = (s, s, s)
        elif isinstance(voxel_size, (list, tuple, np.ndarray, ctypes.Array)):
            voxel_size = tuple(float(v) for v in voxel_size)
            if len(voxel_size) != 3:
                raise ValueError(f"voxel_size must be a scalar or a 3-element sequence, got length {len(voxel_size)}")
        else:
            raise TypeError(
                f"voxel_size must be a numeric scalar or a sequence of 3 floats, got {type(voxel_size).__name__}"
            )
        if not all(math.isfinite(v) and v > 0.0 for v in voxel_size):
            raise ValueError(f"All voxel_size components must be finite and positive, got {voxel_size}")
        return voxel_size

    @staticmethod
    def _fill_transform_buffers(
        voxel_size: float | list[float] | tuple[float, float, float] | None,
        translation: list[float] | tuple[float, float, float],
        transform,
    ):
        if transform is None:
            if voxel_size is None:
                raise ValueError("Either 'voxel_size' or 'transform' must be provided")

            voxel_size = Volume._normalize_voxel_size(voxel_size)
            transform = mat33f(voxel_size[0], 0.0, 0.0, 0.0, voxel_size[1], 0.0, 0.0, 0.0, voxel_size[2])
        else:
            if voxel_size is not None:
                raise ValueError("Only one of 'voxel_size' or 'transform' must be provided")

            if not isinstance(transform, mat33f):
                transform = mat33f(transform)

        transform_buf = (ctypes.c_float * 9).from_buffer_copy(transform)
        translation_buf = (ctypes.c_float * 3)(translation[0], translation[1], translation[2])
        return transform_buf, translation_buf

    def _track_capture_arrays(self, *arrays):
        """Keep the arrays a CPU graph records for this volume alive for the graph's lifetime."""
        apic_capture = warp._src.context._get_apic_capture_for_device(self.device)
        if apic_capture is not None:
            for arr in arrays:
                apic_capture.track_array(arr)

    def _grid_transform_buffers(self):
        grid_info = self.get_grid_info()
        return Volume._fill_transform_buffers(None, grid_info.translation, grid_info.transform_matrix)

    # nanovdb types for which we instantiate the grid builder
    # Should be in sync with WP_VOLUME_BUILDER_INSTANTIATE_TYPES in volume_builder.h
    _supported_allocation_types = (
        "int32",
        "uint32",
        "int64",
        "float",
        "double",
        "Vec3f",
        "Vec3d",
        "Vec4f",
        "Vec4d",
    )

    REBUILD_SUCCESS: ClassVar[int] = 0
    """Rebuild completed without setting a status flag."""

    REBUILD_LEAF_CAPACITY_EXCEEDED: ClassVar[int] = 1 << 0
    """Rebuild produced more leaf nodes than the volume capacity."""

    REBUILD_LOWER_CAPACITY_EXCEEDED: ClassVar[int] = 1 << 1
    """Rebuild produced more lower internal nodes than the volume capacity."""

    REBUILD_UPPER_CAPACITY_EXCEEDED: ClassVar[int] = 1 << 2
    """Rebuild produced more upper internal nodes than the volume capacity."""

    REBUILD_VOXEL_CAPACITY_EXCEEDED: ClassVar[int] = 1 << 3
    """Rebuild produced more active voxels than the volume capacity."""

    REBUILD_INVALID_INPUT: ClassVar[int] = 1 << 4
    """Rebuild was called with invalid arguments or on a non-rebuildable volume."""

    @classmethod
    def allocate_by_tiles(
        cls,
        tile_points: array,
        voxel_size: int | float | list[float] | tuple[float, float, float] | None = None,
        bg_value=0.0,
        translation=(0.0, 0.0, 0.0),
        device: warp.DeviceLike = None,
        transform=None,
        rebuildable: bool = False,
        max_tiles: int | None = None,
        max_lower_nodes: int | None = None,
        max_upper_nodes: int | None = None,
        status: array | None = None,
        point_mask: array | None = None,
    ) -> Volume:
        """Allocate a new :class:`Volume` with active tiles for each point ``tile_points``.

        The smallest unit of allocation is a dense tile of 8x8x8 voxels.
        This is the primary method for allocating sparse volumes.
        It uses an array of points indicating the tiles that must be allocated.

        Example use cases:
            * ``tile_points`` can mark tiles directly in index space as in the case this method is called by :meth:`allocate`.
            * ``tile_points`` can be a list of points used in a simulation that needs to transfer data to a volume.

        If ``rebuildable`` is ``True`` or any rebuild capacity argument is supplied, the returned volume reserves
        persistent storage and can be updated in place with :meth:`rebuild`. The rebuild input kind is ``"tiles"``,
        so later rebuilds must provide tile points rather than voxel points. Use :meth:`get_rebuild_info` to inspect
        reserved capacities and :meth:`get_active_stats` to inspect the current active topology.

        Rebuildable CUDA volumes can be allocated during CUDA graph capture when CUDA memory-pool allocation is
        supported and enabled. Rebuildable CPU volumes can be allocated during CPU graph capture: the storage is
        reserved at capture time, and the topology is built from the points on every replay. Exact, non-rebuildable
        volume allocation is not graph-capture safe because determining the exact topology size requires device
        synchronization. Active-topology queries such as :meth:`get_active_stats` must also be performed outside
        graph capture.

        Unspecified capacities use conservative sparse-grid defaults: ``max_tiles`` defaults to the number of points,
        and each internal node capacity defaults to the capacity of the level below it, because arbitrary tile points
        can place each tile in its own lower and upper node. This reserves about 300 KB per point for scalar grids,
        mostly for upper nodes, and about 1.2 MB per point for ``vec4d`` grids. Points that are close together need far
        fewer nodes: pass tighter capacities explicitly to reduce memory use.

        Args:
            tile_points (:class:`warp.array`): Array of positions that define the tiles to be allocated.
              The array may use an integer scalar type (2D N-by-3 array of :class:`warp.int32` or 1D array of :class:`warp.vec3i` values), indicating index space positions,
              or a floating point scalar type (2D N-by-3 array of :class:`warp.float32` or 1D array of :class:`warp.vec3f` values), indicating world space positions.
              Repeated points per tile are allowed and will be efficiently deduplicated.
            voxel_size: Voxel size(s) of the new volume. Ignored if ``transform`` is given.
            bg_value: Value of unallocated voxels of the volume, also defines the volume's type.
              An index volume will be created if ``bg_value`` is ``None``.
              Other supported grid types are ``int32``, ``uint32``, ``int64``, ``float32``, ``float64``,
              ``vec3f``, ``vec3d``, ``vec4f``, and ``vec4d``. A plain list or NumPy array always makes a
              single-precision grid: ``vec3f`` for three values, ``vec4f`` for four. To get a
              double-precision grid, pass a Warp vector such as ``vec3d``.
            translation: Translation between the index and world spaces.
            transform: Linear transform between the index and world spaces.
              If ``None``, deduced from ``voxel_size``.
            rebuildable: Whether to allocate persistent capacity for rebuilds.
            max_tiles: Maximum number of NanoVDB leaf nodes reserved for rebuilds. Supplying this makes the
              volume rebuildable. Each tile can contain up to 512 voxels. Defaults to the number of points,
              including masked points.
            max_lower_nodes: Maximum number of lower internal nodes reserved for rebuilds. Supplying this makes
              the volume rebuildable. Defaults to ``max_tiles``.
            max_upper_nodes: Maximum number of upper internal nodes reserved for rebuilds. Supplying this makes
              the volume rebuildable. Defaults to ``max_lower_nodes``.
            status: Optional one-element ``uint32`` array receiving ``Volume.REBUILD_*`` status flags from the
              initial build. ``Volume.REBUILD_SUCCESS`` means the requested topology fit in the reserved capacity.
            point_mask: Optional ``int32`` array with one entry per point. Points with a zero mask value are ignored.
            device: The device to create the volume on.

        Raises:
            RuntimeError: If ``tile_points``, ``point_mask``, or ``status`` is not a contiguous array of the
                required type and shape.
            RuntimeError: If :class:`Volume` creation fails, for example because the reserved storage can't be
                allocated.
            ValueError: If neither ``voxel_size`` nor ``transform`` is provided.
            ValueError: If both ``voxel_size`` and ``transform`` are provided.
            ValueError: If a rebuild capacity is not positive or does not fit in ``uint32``.
            NotImplementedError: If a non-rebuildable volume is allocated during CPU graph capture.

        """
        device = warp.get_device(device)

        if not _is_contiguous_vec_like_array(tile_points, vec_length=3, scalar_types=(float32, int32)):
            raise RuntimeError(
                "tile_points must be contiguous and either a 1D Warp array of vec3f or vec3i or a 2D n-by-3 array of int32 or float32."
            )
        if tile_points.device != device:
            tile_points = tile_points.to(device)

        volume = cls(data=None)
        volume.device = device
        in_world_space = type_scalar_type(tile_points.dtype) is float32

        transform_buf, translation_buf = Volume._fill_transform_buffers(voxel_size, translation, transform)
        rebuildable = rebuildable or max_tiles is not None or max_lower_nodes is not None or max_upper_nodes is not None
        if not rebuildable:
            warp._src.context._raise_if_cpu_capturing(device, "wp.Volume.allocate_by_tiles() without rebuild capacity")
        status = _volume_rebuild_status_array(status, device) if rebuildable and status is not None else None
        max_tiles_c = _volume_rebuild_capacity(max_tiles, tile_points.shape[0], "max_tiles") if rebuildable else 0
        max_lower_nodes_c = (
            _volume_rebuild_capacity(max_lower_nodes, max_tiles_c, "max_lower_nodes") if rebuildable else 0
        )
        max_upper_nodes_c = (
            _volume_rebuild_capacity(max_upper_nodes, max_lower_nodes_c, "max_upper_nodes") if rebuildable else 0
        )
        status_ptr = ctypes.c_void_p(status.ptr) if status is not None else ctypes.c_void_p(0)
        point_mask = _volume_point_mask_array(point_mask, tile_points.shape[0], device)
        point_mask_ptr = ctypes.c_void_p(0 if point_mask is None else point_mask.ptr)

        if rebuildable and device.is_cpu:
            # Under CPU graph capture, the native allocation records its rebuild from these arrays.
            volume._track_capture_arrays(tile_points, point_mask, status)

        if bg_value is None:
            if volume.device.is_cuda:
                volume.id = volume.runtime.core.wp_volume_index_from_tiles_device(
                    volume.device.context,
                    ctypes.c_void_p(tile_points.ptr),
                    tile_points.shape[0],
                    point_mask_ptr,
                    transform_buf,
                    translation_buf,
                    in_world_space,
                    rebuildable,
                    max_tiles_c,
                    max_lower_nodes_c,
                    max_upper_nodes_c,
                    status_ptr,
                )
            else:
                volume.id = volume.runtime.core.wp_volume_index_from_tiles_host(
                    ctypes.c_void_p(tile_points.ptr),
                    tile_points.shape[0],
                    point_mask_ptr,
                    transform_buf,
                    translation_buf,
                    in_world_space,
                    rebuildable,
                    max_tiles_c,
                    max_lower_nodes_c,
                    max_upper_nodes_c,
                    status_ptr,
                )
        else:
            # normalize background value type
            grid_type = type_to_warp(type(bg_value))
            if not (is_value(bg_value) or type_is_vector(grid_type)) and (
                hasattr(bg_value, "__len__") and is_value(bg_value[0])
            ):
                # non-warp vectors are considered float, for backward compatibility
                grid_type = vector(len(bg_value), dtype=float)

            # look for corresponding nvdb type
            try:
                nvdb_type = next(
                    alloc_type
                    for alloc_type in Volume._supported_allocation_types
                    if types_equal(grid_type, Volume._nvdb_type_to_dtype[alloc_type])
                )
            except StopIteration as err:
                raise TypeError(
                    f"Unsupported bg_value type for volume allocation {type_repr(grid_type)}. Supported volume types are {', '.join(Volume._supported_allocation_types)}."
                ) from err

            # cast to ctype
            # wrap scalar values in length-1 vectors to handle specific ctype conversion
            if not type_is_vector(grid_type):
                grid_type = vector(length=1, dtype=grid_type)

            cvalue = grid_type(bg_value)
            cvalue_ptr = ctypes.pointer(cvalue)
            cvalue_size = ctypes.sizeof(cvalue)
            cvalue_type = nvdb_type.encode("ascii")

            if volume.device.is_cuda:
                volume.id = volume.runtime.core.wp_volume_from_tiles_device(
                    volume.device.context,
                    ctypes.c_void_p(tile_points.ptr),
                    tile_points.shape[0],
                    point_mask_ptr,
                    transform_buf,
                    translation_buf,
                    in_world_space,
                    cvalue_ptr,
                    cvalue_size,
                    cvalue_type,
                    rebuildable,
                    max_tiles_c,
                    max_lower_nodes_c,
                    max_upper_nodes_c,
                    status_ptr,
                )
            else:
                volume.id = volume.runtime.core.wp_volume_from_tiles_host(
                    ctypes.c_void_p(tile_points.ptr),
                    tile_points.shape[0],
                    point_mask_ptr,
                    transform_buf,
                    translation_buf,
                    in_world_space,
                    cvalue_ptr,
                    cvalue_size,
                    cvalue_type,
                    rebuildable,
                    max_tiles_c,
                    max_lower_nodes_c,
                    max_upper_nodes_c,
                    status_ptr,
                )

        if volume.id == 0:
            raise RuntimeError(f"Failed to create volume: {volume.runtime.get_error_string()}")

        if rebuildable:
            volume._rebuild_info = Volume.RebuildInfo(
                "tiles",
                max_tiles_c * Volume._NANOVDB_LEAF_TABLE_COUNT,
                max_tiles_c,
                max_lower_nodes_c,
                max_upper_nodes_c,
            )
            if bg_value is not None:
                volume._rebuild_bg_value = cvalue
                volume._rebuild_bg_type = cvalue_type

        return volume

    @classmethod
    def allocate_by_voxels(
        cls,
        voxel_points: array,
        voxel_size: int | float | list[float] | tuple[float, float, float] | None = None,
        translation=(0.0, 0.0, 0.0),
        device: warp.DeviceLike = None,
        transform=None,
        rebuildable: bool = False,
        max_active_voxels: int | None = None,
        max_leaf_nodes: int | None = None,
        max_lower_nodes: int | None = None,
        max_upper_nodes: int | None = None,
        status: array | None = None,
        point_mask: array | None = None,
    ) -> Volume:
        """Allocate a new :class:`Volume` with an active voxel for each point in ``voxel_points``.

        This function creates an *index* volume, a special kind of volume that does not store any
        explicit payload but encodes a linearized index for each active voxel, allowing to lookup and
        sample data from arbitrary external arrays.

        If ``rebuildable`` is ``True`` or any rebuild capacity argument is supplied, the returned volume reserves
        persistent storage and can be updated in place with :meth:`rebuild`. The rebuild input kind is ``"voxels"``,
        so later rebuilds must provide voxel points rather than tile points. Use :meth:`get_rebuild_info` to inspect
        reserved capacities and :meth:`get_active_stats` to inspect the current active topology.

        Rebuildable CUDA volumes can be allocated during CUDA graph capture when CUDA memory-pool allocation is
        supported and enabled. Rebuildable CPU volumes can be allocated during CPU graph capture: the storage is
        reserved at capture time, and the topology is built from the points on every replay. Exact, non-rebuildable
        volume allocation is not graph-capture safe because determining the exact topology size requires device
        synchronization. Active-topology queries such as :meth:`get_active_stats` must also be performed outside
        graph capture.

        Unspecified capacities use conservative sparse-grid defaults: ``max_active_voxels`` defaults to the number of
        points, and each node capacity defaults to the capacity of the level below it, because arbitrary voxel points
        can place each active voxel in its own leaf, lower, and upper node. This reserves about 300 KB per point,
        mostly for upper nodes, so 100,000 points reserve about 30 GB. Points that are close together need far fewer
        nodes: pass tighter node capacities explicitly to reduce memory use. Non-index volumes are allocated and rebuilt
        by tiles with :meth:`allocate_by_tiles`, where ``max_tiles`` directly controls leaf capacity.

        Args:
            voxel_points (:class:`warp.array`): Array of positions that define the voxels to be allocated.
                The array may use an integer scalar type (2D N-by-3 array of :class:`warp.int32` or 1D array of :class:`warp.vec3i` values), indicating index space positions,
                or a floating point scalar type (2D N-by-3 array of :class:`warp.float32` or 1D array of :class:`warp.vec3f` values), indicating world space positions.
                Repeated points per voxel are allowed and will be efficiently deduplicated.
            voxel_size: Voxel size(s) of the new volume. Ignored if ``transform`` is given.
            translation: Translation between the index and world spaces.
            transform: Linear transform between the index and world spaces.
              If ``None``, deduced from ``voxel_size``.
            rebuildable: Whether to allocate persistent capacity for rebuilds.
            max_active_voxels: Maximum number of active voxels reserved for rebuilds. Supplying this makes the
                volume rebuildable. Defaults to the number of points, including masked points.
            max_leaf_nodes: Maximum number of NanoVDB leaf nodes reserved for rebuilds. Supplying this makes the
                volume rebuildable. Defaults to ``max_active_voxels``.
            max_lower_nodes: Maximum number of lower internal nodes reserved for rebuilds. Supplying this makes
                the volume rebuildable. Defaults to ``max_leaf_nodes``.
            max_upper_nodes: Maximum number of upper internal nodes reserved for rebuilds. Supplying this makes
                the volume rebuildable. Defaults to ``max_lower_nodes``.
            status: Optional one-element ``uint32`` array receiving ``Volume.REBUILD_*`` status flags from the
                initial build. ``Volume.REBUILD_SUCCESS`` means the requested topology fit in the reserved capacity.
            point_mask: Optional ``int32`` array with one entry per point. Points with a zero mask value are ignored.
            device: The device to create the volume on.

        Raises:
            RuntimeError: If ``voxel_points``, ``point_mask``, or ``status`` is not a contiguous array of the
                required type and shape.
            RuntimeError: If :class:`Volume` creation fails, for example because the reserved storage can't be
                allocated.
            ValueError: If neither ``voxel_size`` nor ``transform`` is provided.
            ValueError: If both ``voxel_size`` and ``transform`` are provided.
            ValueError: If a rebuild capacity is not positive or does not fit in ``uint32``.
            NotImplementedError: If a non-rebuildable volume is allocated during CPU graph capture.
        """
        device = warp.get_device(device)

        if not _is_contiguous_vec_like_array(voxel_points, vec_length=3, scalar_types=(float32, int32)):
            raise RuntimeError(
                "voxel_points must be contiguous and either a 1D Warp array of vec3f or vec3i or a 2D n-by-3 array of int32 or float32."
            )
        if voxel_points.device != device:
            voxel_points = voxel_points.to(device)

        volume = cls(data=None)
        volume.device = device
        in_world_space = type_scalar_type(voxel_points.dtype) is float32

        transform_buf, translation_buf = Volume._fill_transform_buffers(voxel_size, translation, transform)
        rebuildable = (
            rebuildable
            or max_active_voxels is not None
            or max_leaf_nodes is not None
            or max_lower_nodes is not None
            or max_upper_nodes is not None
        )

        if not rebuildable:
            warp._src.context._raise_if_cpu_capturing(device, "wp.Volume.allocate_by_voxels() without rebuild capacity")
        status = _volume_rebuild_status_array(status, device) if rebuildable and status is not None else None
        max_active_voxels_c = (
            _volume_rebuild_capacity(max_active_voxels, voxel_points.shape[0], "max_active_voxels")
            if rebuildable
            else 0
        )
        max_leaf_nodes_c = (
            _volume_rebuild_capacity(max_leaf_nodes, max_active_voxels_c, "max_leaf_nodes") if rebuildable else 0
        )
        max_lower_nodes_c = (
            _volume_rebuild_capacity(max_lower_nodes, max_leaf_nodes_c, "max_lower_nodes") if rebuildable else 0
        )
        max_upper_nodes_c = (
            _volume_rebuild_capacity(max_upper_nodes, max_lower_nodes_c, "max_upper_nodes") if rebuildable else 0
        )
        status_ptr = ctypes.c_void_p(status.ptr) if status is not None else ctypes.c_void_p(0)
        point_mask = _volume_point_mask_array(point_mask, voxel_points.shape[0], device)
        point_mask_ptr = ctypes.c_void_p(0 if point_mask is None else point_mask.ptr)

        if rebuildable and device.is_cpu:
            # Under CPU graph capture, the native allocation records its rebuild from these arrays.
            volume._track_capture_arrays(voxel_points, point_mask, status)

        if volume.device.is_cuda:
            volume.id = volume.runtime.core.wp_volume_from_active_voxels_device(
                volume.device.context,
                ctypes.c_void_p(voxel_points.ptr),
                voxel_points.shape[0],
                point_mask_ptr,
                transform_buf,
                translation_buf,
                in_world_space,
                rebuildable,
                max_active_voxels_c,
                max_leaf_nodes_c,
                max_lower_nodes_c,
                max_upper_nodes_c,
                status_ptr,
            )
        else:
            volume.id = volume.runtime.core.wp_volume_from_active_voxels_host(
                ctypes.c_void_p(voxel_points.ptr),
                voxel_points.shape[0],
                point_mask_ptr,
                transform_buf,
                translation_buf,
                in_world_space,
                rebuildable,
                max_active_voxels_c,
                max_leaf_nodes_c,
                max_lower_nodes_c,
                max_upper_nodes_c,
                status_ptr,
            )

        if volume.id == 0:
            raise RuntimeError(f"Failed to create volume: {volume.runtime.get_error_string()}")

        if rebuildable:
            volume._rebuild_info = Volume.RebuildInfo(
                "voxels",
                max_active_voxels_c,
                max_leaf_nodes_c,
                max_lower_nodes_c,
                max_upper_nodes_c,
            )

        return volume

    def rebuild(self, points: array, status: array | None = None, point_mask: array | None = None) -> array | None:
        """Rebuild this volume's topology in place from ``points``.

        The volume must have been created with ``rebuildable=True`` or explicit capacity arguments. The input kind
        must match the allocation method: volumes created by :meth:`allocate_by_tiles` rebuild from tile points, and
        volumes created by :meth:`allocate_by_voxels` rebuild from voxel points.

        Rebuilds preserve the volume's transform, background value, grid type, and reserved capacity. Capacity does
        not grow automatically; pass ``status`` to detect whether the requested topology fit in the reserved storage.

        Args:
            points: Contiguous array of tile or voxel positions. The array may be a 1D array of ``vec3i`` or
                ``vec3f`` values, or a 2D ``N x 3`` array of ``int32`` or ``float32`` values. Integer points are
                interpreted in index space, and floating-point points are interpreted in world space.
            status: Optional one-element ``uint32`` array receiving ``Volume.REBUILD_*`` status flags.
                ``Volume.REBUILD_SUCCESS`` means the requested topology fit in the reserved capacity.
            point_mask: Optional ``int32`` array with one entry per point. Points with a zero mask value are ignored.

        Returns:
            The ``status`` array if one was provided, otherwise ``None``.

        Note:
            Under a CPU graph capture the rebuild is recorded and re-run on replay against the current ``points``,
            ``point_mask``, and ``status``. Such a graph is replay-only and cannot be serialized with
            :func:`warp.capture_save`.

        Raises:
            RuntimeError: If the volume is not rebuildable.
            RuntimeError: If ``points``, ``point_mask``, or ``status`` is not a contiguous array of the required
                type and shape.
        """

        if self._rebuild_info.kind == "tiles":
            return self._rebuild_tiles(points, status=status, point_mask=point_mask)
        if self._rebuild_info.kind == "voxels":
            return self._rebuild_voxels(points, status=status, point_mask=point_mask)

        raise RuntimeError("Volume is not rebuildable")

    def _rebuild_tiles(
        self, tile_points: array, status: array | None = None, point_mask: array | None = None
    ) -> array | None:
        """Rebuild this volume's tile topology from ``tile_points``."""

        if self._rebuild_info.kind != "tiles":
            raise RuntimeError("Volume was not allocated as a rebuildable tile volume")

        if not _is_contiguous_vec_like_array(tile_points, vec_length=3, scalar_types=(float32, int32)):
            raise RuntimeError(
                "tile_points must be contiguous and either a 1D Warp array of vec3f or vec3i or a 2D n-by-3 array of int32 or float32."
            )
        if tile_points.device != self.device:
            tile_points = tile_points.to(self.device)
        status = _volume_rebuild_status_array(status, self.device) if status is not None else None
        status_ptr = ctypes.c_void_p(status.ptr) if status is not None else ctypes.c_void_p(0)
        point_mask = _volume_point_mask_array(point_mask, tile_points.shape[0], self.device)
        point_mask_ptr = ctypes.c_void_p(0 if point_mask is None else point_mask.ptr)
        in_world_space = type_scalar_type(tile_points.dtype) is float32
        transform_buf, translation_buf = self._grid_transform_buffers()
        if self.device.is_cpu:
            self._track_capture_arrays(tile_points, point_mask, status)

        if self.is_index:
            if self.device.is_cuda:
                if not self.runtime.core.wp_volume_index_rebuild_from_tiles_device(
                    self.id,
                    ctypes.c_void_p(tile_points.ptr),
                    tile_points.shape[0],
                    point_mask_ptr,
                    transform_buf,
                    translation_buf,
                    in_world_space,
                    status_ptr,
                ):
                    raise RuntimeError(f"Failed to rebuild volume: {self.runtime.get_error_string()}")
            else:
                self.runtime.core.wp_volume_index_rebuild_from_tiles_host(
                    self.id,
                    ctypes.c_void_p(tile_points.ptr),
                    tile_points.shape[0],
                    point_mask_ptr,
                    transform_buf,
                    translation_buf,
                    in_world_space,
                    status_ptr,
                )
        else:
            cvalue = self._rebuild_bg_value
            cvalue_ptr = ctypes.pointer(cvalue)
            if self.device.is_cuda:
                if not self.runtime.core.wp_volume_rebuild_from_tiles_device(
                    self.id,
                    ctypes.c_void_p(tile_points.ptr),
                    tile_points.shape[0],
                    point_mask_ptr,
                    transform_buf,
                    translation_buf,
                    in_world_space,
                    cvalue_ptr,
                    ctypes.sizeof(cvalue),
                    self._rebuild_bg_type,
                    status_ptr,
                ):
                    raise RuntimeError(f"Failed to rebuild volume: {self.runtime.get_error_string()}")
            else:
                self.runtime.core.wp_volume_rebuild_from_tiles_host(
                    self.id,
                    ctypes.c_void_p(tile_points.ptr),
                    tile_points.shape[0],
                    point_mask_ptr,
                    transform_buf,
                    translation_buf,
                    in_world_space,
                    cvalue_ptr,
                    ctypes.sizeof(cvalue),
                    self._rebuild_bg_type,
                    status_ptr,
                )

        return status

    def _rebuild_voxels(
        self, voxel_points: array, status: array | None = None, point_mask: array | None = None
    ) -> array | None:
        """Rebuild this volume's active-voxel topology from ``voxel_points``."""

        if self._rebuild_info.kind != "voxels":
            raise RuntimeError("Volume was not allocated as a rebuildable active-voxel volume")

        if not _is_contiguous_vec_like_array(voxel_points, vec_length=3, scalar_types=(float32, int32)):
            raise RuntimeError(
                "voxel_points must be contiguous and either a 1D Warp array of vec3f or vec3i or a 2D n-by-3 array of int32 or float32."
            )
        if voxel_points.device != self.device:
            voxel_points = voxel_points.to(self.device)
        status = _volume_rebuild_status_array(status, self.device) if status is not None else None
        status_ptr = ctypes.c_void_p(status.ptr) if status is not None else ctypes.c_void_p(0)
        point_mask = _volume_point_mask_array(point_mask, voxel_points.shape[0], self.device)
        point_mask_ptr = ctypes.c_void_p(0 if point_mask is None else point_mask.ptr)
        in_world_space = type_scalar_type(voxel_points.dtype) is float32
        transform_buf, translation_buf = self._grid_transform_buffers()
        if self.device.is_cpu:
            self._track_capture_arrays(voxel_points, point_mask, status)

        if self.device.is_cuda:
            if not self.runtime.core.wp_volume_rebuild_from_active_voxels_device(
                self.id,
                ctypes.c_void_p(voxel_points.ptr),
                voxel_points.shape[0],
                point_mask_ptr,
                transform_buf,
                translation_buf,
                in_world_space,
                status_ptr,
            ):
                raise RuntimeError(f"Failed to rebuild volume: {self.runtime.get_error_string()}")
        else:
            self.runtime.core.wp_volume_rebuild_from_active_voxels_host(
                self.id,
                ctypes.c_void_p(voxel_points.ptr),
                voxel_points.shape[0],
                point_mask_ptr,
                transform_buf,
                translation_buf,
                in_world_space,
                status_ptr,
            )

        return status


def _is_contiguous_vec_like_array(array, vec_length: int, scalar_types: tuple[type]) -> builtins.bool:
    if not (is_array(array) and array.is_contiguous):
        return False
    if type_scalar_type(array.dtype) not in scalar_types:
        return False
    return (array.ndim == 1 and type_size(array.dtype) == vec_length) or (
        array.ndim == 2 and array.shape[1] == vec_length and type_size(array.dtype) == 1
    )


def _volume_rebuild_capacity(value: int | None, default: int, name: str) -> int:
    capacity = default if value is None else value
    try:
        capacity = int(capacity)
    except (TypeError, ValueError) as err:
        raise TypeError(f"{name} must be an integer") from err

    if capacity <= 0:
        raise ValueError(f"{name} must be positive, got {capacity}")
    if capacity >= 2**32:
        raise ValueError(f"{name} must fit in uint32, got {capacity}")
    return capacity


def _volume_rebuild_status_array(status: array, device) -> array:
    if not is_array(status) or status.dtype != uint32 or status.size < 1:
        raise RuntimeError("status must be a Warp array with dtype uint32 and at least one element")
    if status.device != device:
        raise RuntimeError(f"status must be on device {device}")
    return status


def _volume_point_mask_array(point_mask: array | None, point_count: int, device) -> array | None:
    if point_mask is None:
        return None

    if not is_array(point_mask) or point_mask.dtype != int32 or point_mask.ndim != 1 or not point_mask.is_contiguous:
        raise RuntimeError("point_mask must be a contiguous 1D Warp array with dtype int32")
    if point_mask.shape[0] < point_count:
        raise RuntimeError(f"point_mask must have at least {point_count} entries")
    if point_mask.device != device:
        point_mask = point_mask.to(device)

    return point_mask


# definition just for kernel type (cannot be a parameter), see mesh.h
# NOTE: its layout must match the mesh_query_point_t struct defined in C.
# NOTE: it needs to be defined after `indexedarray` to workaround a circular import issue.
class MeshQueryPoint:
    """Output for the mesh query point functions.

    Attributes:
        result (bool): Whether a point is found within the given constraints.
        sign (float32): A value < 0 if query point is inside the mesh, >=0 otherwise.
                        Note that mesh must be watertight for this to be robust
        face (int32): Index of the closest face.
        u (float32): Barycentric u coordinate of the closest point.
        v (float32): Barycentric v coordinate of the closest point.

    See Also:
        :func:`~warp._src.lang.mesh_query_point`,
        :func:`~warp._src.lang.mesh_query_point_no_sign`,
        :func:`~warp._src.lang.mesh_query_furthest_point_no_sign`,
        :func:`~warp._src.lang.mesh_query_point_sign_normal`,
        :func:`~warp._src.lang.mesh_query_point_sign_winding_number`
    """

    from warp._src.codegen import Var as _Var  # noqa: PLC0415

    _wp_native_name_ = "mesh_query_point_t"

    vars: ClassVar[dict[str, _Var]] = {
        "result": _Var("result", bool),
        "sign": _Var("sign", float32),
        "face": _Var("face", int32),
        "u": _Var("u", float32),
        "v": _Var("v", float32),
    }


# definition just for kernel type (cannot be a parameter), see mesh.h
# NOTE: its layout must match the mesh_query_ray_t struct defined in C.
class MeshQueryRay:
    """Output for the mesh query ray functions.

    Attributes:
        result (bool): Whether a hit is found within the given constraints.
        sign (float32): A value > 0 if the ray hit in front of the face, returns < 0 otherwise.
        face (int32): Index of the closest face.
        t (float32): Distance of the closest hit along the ray.
        u (float32): Barycentric u coordinate of the closest hit.
        v (float32): Barycentric v coordinate of the closest hit.
        normal (vec3f): Face normal.

    See Also:
        :func:`mesh_query_ray() <warp._src.lang.mesh_query_ray>`.
    """

    from warp._src.codegen import Var as _Var  # noqa: PLC0415

    _wp_native_name_ = "mesh_query_ray_t"

    vars: ClassVar[dict[str, _Var]] = {
        "result": _Var("result", bool),
        "sign": _Var("sign", float32),
        "face": _Var("face", int32),
        "t": _Var("t", float32),
        "u": _Var("u", float32),
        "v": _Var("v", float32),
        "normal": _Var("normal", vec3),
    }


class HashGrid:
    """Hash-based spatial grid for accelerated neighbor queries on point data.

    Supports float16, float32, and float64 precision via the ``dtype`` parameter.

    **Concept of Grouped HashGrid:**

    A grouped hash grid partitions point buckets by a user-provided integer group id. This is useful for storing
    particles from many independent environments in a single grid while keeping neighbor queries local to one
    environment.

    In a standard hash grid, all points sharing a spatial cell are stored together, so kernels that need environment
    isolation must query all candidates and filter out points from other environments. Grouped hash grids keep each
    cell's points sorted by group id, and :func:`warp.hash_grid_query` accepts an optional group id that restricts
    traversal to that group's points only. This avoids cross-group candidate iteration while preserving the ungrouped
    query path when no group is passed.

    Unlike grouped BVH queries, grouped hash-grid queries do not require a separate root lookup. Pass the same group id
    used at build time directly to :func:`warp.hash_grid_query`.
    """

    # Native type IDs (must match HashGridTypeId enum in hashgrid.cpp)
    _TYPE_FLOAT16 = 0
    _TYPE_FLOAT32 = 1
    _TYPE_FLOAT64 = 2
    _MAX_CELL_COUNT = (1 << 31) - 1

    _dtype_map: ClassVar = {
        float16: (vec3h, _TYPE_FLOAT16),
        float32: (vec3f, _TYPE_FLOAT32),
        float64: (vec3d, _TYPE_FLOAT64),
    }

    def _native_func(self, action):
        """Get the appropriate native function for the given action."""
        location = "host" if self.device.is_cpu else "device"
        return getattr(self.runtime.core, f"wp_hash_grid_{action}_{location}")

    @classmethod
    def _validate_cell_count(cls, dim_x, dim_y, dim_z):
        cell_count = dim_x * dim_y * dim_z

        if dim_x <= 0 or dim_y <= 0 or dim_z <= 0:
            raise RuntimeError("Hash grid dimensions must be positive")
        if cell_count > cls._MAX_CELL_COUNT:
            raise RuntimeError(
                "Hash grid cell count exceeds supported limit: "
                f"{dim_x} * {dim_y} * {dim_z} = {cell_count} > {cls._MAX_CELL_COUNT}"
            )

        return cell_count

    def __new__(cls, *args, **kwargs):
        instance = super().__new__(cls)
        instance.id = None
        return instance

    def __init__(self, dim_x, dim_y, dim_z, device=None, dtype=None):
        """Class representing a hash grid object for accelerated point queries.

        Attributes:
            id: Object ID to pass to kernel parameters and struct fields of type :class:`warp.handle`.
              Keep this hash grid alive while its ID is in use.
            device: Device this object lives on, all buffers must live on the same device.
            dtype: Scalar data type (float16, float32, or float64).

        Note:
            ``float16`` grids have limited precision (~3.3 decimal digits, max ~65504).
            Large coordinates or small cell widths may cause incorrect cell assignments.

        Args:
            dim_x (int): Number of cells in x-axis
            dim_y (int): Number of cells in y-axis
            dim_z (int): Number of cells in z-axis
            device: Device to create the hash grid on
            dtype: Scalar data type for point coordinates (default: float32)
        """
        # Default to float32 for backward compatibility
        if dtype is None:
            dtype = float32

        dtype_map = self._dtype_map
        if dtype not in dtype_map:
            raise TypeError(f"Unsupported dtype {dtype} for HashGrid. Supported types: float16, float32, float64")

        self.dtype = dtype
        self._vec_type, self._type_id = dtype_map[dtype]

        self.runtime = warp._src.context.runtime
        self.device = self.runtime.get_device(device)
        try:
            self._dim_x = operator.index(dim_x)
            self._dim_y = operator.index(dim_y)
            self._dim_z = operator.index(dim_z)
        except TypeError as e:
            raise TypeError("HashGrid dimensions must be integers") from e

        self._validate_cell_count(self._dim_x, self._dim_y, self._dim_z)

        if self.device.is_cpu:
            self.id = self._native_func("create")(self._type_id, self._dim_x, self._dim_y, self._dim_z)
        else:
            self.id = self._native_func("create")(
                self.device.context, self._type_id, self._dim_x, self._dim_y, self._dim_z
            )
        if not self.id:
            raise RuntimeError("Failed to create HashGrid")

        # indicates whether the grid data has been reserved for use by a kernel
        self.reserved = False
        self.groups = None

    def build(self, points, radius, groups=None):
        """Update the hash grid data structure.

        This method rebuilds the underlying datastructure and should be called any time the set
        of points changes.

        Args:
            points (:class:`warp.array`): Array of points matching the grid's dtype
                (vec3h for float16, vec3/vec3f for float32, vec3d for float64)
            radius (float): The cell size to use for bucketing points, cells are cubes with edges of this width.
                            For best performance the radius used to construct the grid should match closely to
                            the radius used when performing queries.
            groups: Optional array of point group indices of data type :class:`warp.int32`.
                When provided, the grid is partitioned by group so grouped queries only visit points with the
                requested group id. This is intended for independent environments or worlds whose particles should not
                interact, even when their coordinates overlap. Omitting the group argument in
                :func:`warp.hash_grid_query` preserves the all-points traversal behavior.
                Group ids may be arbitrary ``int32`` values and are consumed on-device, so group assignments may
                change between rebuilds, including during CPU and CUDA graph replay.

        Raises:
            NotImplementedError: If called during a saveable graph capture
                (``apic=True``), because HashGrid serialization is not yet
                supported.
        """
        if not types_equal(points.dtype, self._vec_type):
            raise TypeError(f"Hash grid points should have type {self._vec_type.__name__}, got {points.dtype}")
        if radius <= 0.0:
            raise ValueError(f"Hash grid cell width must be positive, got {radius}")
        if points.device != self.device:
            raise RuntimeError("points must live on the same device as this HashGrid")

        if groups is not None:
            if groups.dtype != int32:
                raise RuntimeError("groups should be an array of type wp.int32")
            if groups.device != self.device:
                raise RuntimeError("groups must live on the same device as this HashGrid")
            if groups.size != points.size:
                raise RuntimeError("groups must have the same length as points")

        apic_capture = warp._src.context._get_apic_capture_for_device(self.device)
        if apic_capture is not None and apic_capture.apic_savable:
            raise NotImplementedError(
                "HashGrid.build() cannot be used in a saveable APIC capture because "
                "HashGrid serialization is not yet supported; use apic=False or build outside capture"
            )

        if points.ndim > 1:
            points = points.contiguous().flatten()

        groups_arg = None
        if groups is not None:
            if groups.ndim > 1:
                groups = groups.contiguous().flatten()
            elif not groups.is_contiguous:
                groups = groups.contiguous()
            groups_arg = ctypes.byref(groups.__ctype__())

        if apic_capture is not None:
            apic_capture.track_array(points)
            apic_capture.track_array(groups)

        self.groups = groups
        self._native_func("update")(self.id, self._type_id, radius, ctypes.byref(points.__ctype__()), groups_arg)
        self.reserved = True

    def reserve(self, num_points, with_groups=False):
        """Reserve enough memory to build the grid for the given number of points.

        Reserving ahead of graph capture lets subsequent :meth:`build` calls of up to ``num_points`` points reuse the
        grid's buffers without reallocating them, avoiding a warm-up build before capture. Sort scratch memory is
        managed safely during CUDA graph capture regardless of reserving. CPU live replay can allocate on the first
        replayed build, so pre-reserving is optional. :meth:`reserve` cannot be called during CPU graph capture.

        Args:
            num_points (int): Number of points the grid should accommodate.
            with_groups (bool): Also reserve the buffers used by grouped builds (with ``groups``).
        """
        if self.device.is_cpu and warp._src.context._get_apic_capture_for_device(self.device) is not None:
            raise NotImplementedError(
                "HashGrid.reserve() cannot be called during CPU graph capture; reserve before capture"
            )

        self._native_func("reserve")(self.id, self._type_id, num_points, with_groups)
        self.reserved = True

    def __del__(self):
        if not self.id:
            return

        try:
            if self.device.is_cpu:
                self._native_func("destroy")(self.id, self._type_id)
            else:
                # use CUDA context guard to avoid side effects during garbage collection
                with self.device.context_guard:
                    self._native_func("destroy")(self.id, self._type_id)
        except (TypeError, AttributeError):
            # Suppress TypeError and AttributeError when callables become None during shutdown
            pass


generic_types = (Any, Scalar, Float, Int)


def type_is_generic(t):
    if t in generic_types:
        return True

    if is_array(t):
        return type_is_generic(t.dtype)

    if get_origin(t) is tuple:
        return True

    if hasattr(t, "_wp_scalar_type_"):
        # vector/matrix type, check if dtype is generic
        if type_is_generic(t._wp_scalar_type_):
            return True
        # check if any dimension is generic
        for d in t._shape_:
            if d == 0:
                return True

    return False


def type_is_generic_scalar(t):
    return t in (Scalar, Float, Int)


def type_generic_equal(a, b):
    # More direct alternative to `types_equal()` that also does not error
    # when one of the argument is a NumPy array.

    if getattr(a, "_wp_generic_type_hint_", "a") is not getattr(b, "_wp_generic_type_hint_", "b"):
        return False

    for p1, p2 in zip(a._wp_type_params_, b._wp_type_params_, strict=True):
        if not scalars_equal(p1, p2):
            return False

    return True


def type_matches_template(arg_type, template_type):
    """Check if an argument type matches a template.

    This function is used to test whether the arguments passed to a generic @wp.kernel or @wp.func
    match the template type annotations.  The template_type can be generic, but the arg_type must be concrete.
    """

    # canonicalize types
    arg_type = type_to_warp(arg_type)
    template_type = type_to_warp(template_type)

    # arg type must be concrete
    if type_is_generic(arg_type):
        return False

    # if template type is not generic, the argument type must match exactly
    # (with special handling for array type matching)
    if not type_is_generic(template_type):
        if is_array(arg_type) and is_array(template_type):
            # Check array type compatibility: allow subtypes to match parent types
            # (e.g., fixedarray can match array parameter)
            if issubclass(concrete_array_type(arg_type), concrete_array_type(template_type)):
                return (
                    type_matches_template(arg_type.dtype, template_type.dtype) and arg_type.ndim == template_type.ndim
                )
        return types_equal(arg_type, template_type)

    # template type is generic, check that the argument type matches
    if template_type is Any:
        return True
    elif is_array(template_type):
        # Ensure the argument type is a non-generic array with matching dtype and dimensionality
        if not is_array(arg_type):
            return False
        # Check array type compatibility: allow subtypes to match parent types
        # (e.g., fixedarray can match array parameter)
        if not issubclass(concrete_array_type(arg_type), concrete_array_type(template_type)):
            return False
        if not type_matches_template(arg_type.dtype, template_type.dtype):
            return False
        if arg_type.ndim != template_type.ndim:
            return False
    elif template_type == Float:
        return arg_type in float_types
    elif template_type == Int:
        return arg_type in int_types
    elif template_type == Scalar:
        return arg_type in scalar_types
    elif hasattr(template_type, "_wp_scalar_type_"):
        # vector/matrix type
        if not hasattr(arg_type, "_wp_scalar_type_"):
            return False
        if not type_matches_template(arg_type._wp_scalar_type_, template_type._wp_scalar_type_):
            return False
        ndim = len(template_type._shape_)
        if len(arg_type._shape_) != ndim:
            return False
        # for any non-generic dimensions, make sure they match
        for i in range(ndim):
            if template_type._shape_[i] != 0 and arg_type._shape_[i] != template_type._shape_[i]:
                return False

    return True


def infer_argument_types(args: list[Any], template_types, arg_names: list[str] | None = None) -> list[type]:
    """Resolve argument types with the given list of template types.

    Args:
        args: List of arguments to infer types for.
        template_types: List of template types to match against.
        arg_names: List of argument names to use for error messages.

    Raises:
        RuntimeError: Number of arguments must match number of template types.
        TypeError: Unable to infer the type of an argument.
    """

    if len(args) != len(template_types):
        raise RuntimeError("Number of arguments must match number of template types.")

    arg_types = []

    for i in range(len(args)):
        arg = args[i]
        arg_type = type(arg)
        arg_name = arg_names[i] if arg_names else str(i)
        if arg_type is int or arg_type is float or arg_type is builtins.bool:
            arg_types.append(type_to_warp(arg_type))
            continue
        try:
            family = None if issubclass(arg_type, _ArrayAnnotationBase) else _resolve_array_family(arg)
        except TypeError as error:
            raise TypeError(f"Unable to infer the type of argument '{arg_name}': {error}") from error
        if family is not None:
            annotation_cls = _ARRAY_ANNOTATION_MAP.get(family)
            if annotation_cls is not None:
                arg_types.append(annotation_cls(arg.dtype, arg.ndim))
            else:
                # A fixedarray has the type code of a regular array but a different native layout.
                # Reject host values before they can register a colliding specialization.
                raise TypeError(
                    f"Unable to infer the type of argument '{arg_name}', got a wp.fixedarray, "
                    "a compiler-only type for stack arrays inside kernels"
                )
        elif arg_type in scalar_and_bool_types:
            arg_types.append(arg_type)
        elif hasattr(arg_type, "_wp_scalar_type_"):
            # vector/matrix type
            arg_types.append(arg_type)
        elif issubclass(arg_type, warp._src.codegen.StructInstance):
            # a struct
            arg_types.append(arg._cls)
        elif is_native_type(arg_type):
            arg_types.append(arg_type)
        elif arg is None:
            # allow passing None for arrays
            t = template_types[i]
            if is_array(t):
                family = concrete_array_type(t)
                annotation_cls = _ARRAY_ANNOTATION_MAP.get(family)
                if annotation_cls is not None:
                    arg_types.append(annotation_cls(t.dtype, t.ndim))
                else:
                    arg_types.append(family(dtype=t.dtype, shape=t.shape))
            else:
                raise TypeError(f"Unable to infer the type of argument '{arg_name}', got None")
        else:
            # TODO: attempt to figure out if it's a vector/matrix type given as a numpy array, list, etc.
            raise TypeError(f"Unable to infer the type of argument '{arg_name}', got {arg_type}")

    return arg_types


simple_type_codes = {
    int: "i4",
    float: "f4",
    builtins.bool: "b",
    bool: "b",
    str: "str",  # accepted by print()
    int8: "i1",
    int16: "i2",
    int32: "i4",
    int64: "i8",
    uint8: "u1",
    uint16: "u2",
    uint32: "u4",
    uint64: "u8",
    handle: "u8",
    float16: "f2",
    bfloat16: "bf2",
    float32: "f4",
    float64: "f8",
    shape_t: "sh",
    range_t: "rg",
    **{cls: f"lb{n}" for n, cls in _launch_bounds_classes.items()},
    hash_grid_query_type(float16): "hgqh",
    hash_grid_query_type(float32): "hgq",
    hash_grid_query_type(float64): "hgqd",
    MeshQuery: "mqa",
    MeshQueryAABB: "mqab",
    _MeshQuerySphere: "mqs",
    MeshQueryPoint: "mqp",
    MeshQueryRay: "mqr",
    BvhQuery: "bvhq",
    _BvhQueryAabb: "bvhqa",
    _BvhQueryRay: "bvhqr",
    _BvhQueryCapsule: "bvhqc",
    _BvhQuerySphere: "bvhqs",
    # Textures are added at the end of the file to avoid circular imports
}


def is_warp_function_annotation(annotation) -> bool:
    """Return whether an annotation denotes a type-erased Warp function."""

    function_type = getattr(warp, "Function", None)
    if function_type is not None and annotation is function_type:
        return True

    context = getattr(getattr(warp, "_src", None), "context", None)
    context_function_type = getattr(context, "Function", None)
    return context_function_type is not None and annotation is context_function_type


def is_builtin_callable_annotation(annotation) -> bool:
    """Return whether a built-in signature uses ``Callable`` for a function slot."""

    return annotation is Callable or get_origin(annotation) is Callable


def get_type_code(arg_type) -> str:
    if arg_type is Any:
        # special case for generics
        return "?"
    elif is_warp_function_annotation(arg_type):
        return "c"
    elif get_origin(arg_type) is Union or isinstance(arg_type, types.UnionType):
        raise TypeError(
            "Union type annotations are only supported at Python scope and are invalid in Warp kernels/functions"
        )
    elif isinstance(arg_type, type):
        if is_native_type(arg_type):
            return f"nt{arg_type._wp_native_type_.type_code}"
        elif hasattr(arg_type, "_wp_scalar_type_"):
            # vector/matrix type
            dtype_code = get_type_code(arg_type._wp_scalar_type_)
            # check for "special" vector/matrix subtypes
            if hasattr(arg_type, "_wp_generic_type_str_"):
                type_str = arg_type._wp_generic_type_str_
                if type_str == "quat_t":
                    return f"q{dtype_code}"
                elif type_str == "transform_t":
                    return f"t{dtype_code}"
                # elif type_str == "spatial_vector_t":
                #     return f"sv{dtype_code}"
                # elif type_str == "spatial_matrix_t":
                #     return f"sm{dtype_code}"
            # generic vector/matrix
            ndim = len(arg_type._shape_)
            if ndim == 1:
                dim_code = "?" if arg_type._shape_[0] == 0 else str(arg_type._shape_[0])
                return f"v{dim_code}{dtype_code}"
            elif ndim == 2:
                dim_code0 = "?" if arg_type._shape_[0] == 0 else str(arg_type._shape_[0])
                dim_code1 = "?" if arg_type._shape_[1] == 0 else str(arg_type._shape_[1])
                return f"m{dim_code0}{dim_code1}{dtype_code}"
            else:
                raise TypeError("Invalid vector/matrix dimensionality")
        else:
            # simple type
            type_code = simple_type_codes.get(arg_type)
            if type_code is not None:
                return type_code
            else:
                raise TypeError(f"Unrecognized type '{arg_type}'")
    elif is_array(arg_type):
        ndim_code = "?" if arg_type.ndim is Any else str(arg_type.ndim)
        dtype_code = "?" if arg_type.dtype is Any else get_type_code(arg_type.dtype)
        # fixedarray is a subclass of array; map it to "a" like its parent
        prefix = {
            array: "a",
            fixedarray: "a",
            indexedarray: "ia",
            fabricarray: "fa",
            indexedfabricarray: "ifa",
        }[concrete_array_type(arg_type)]
        return f"{prefix}{ndim_code}{dtype_code}"
    elif get_origin(arg_type) is tuple:
        arg_types = get_args(arg_type)
        return f"tpl{len(arg_types)}{''.join(get_type_code(x) for x in arg_types)}"
    elif isinstance(arg_type, tuple_t):
        return f"tplt{len(arg_type.types)}{''.join(get_type_code(x) for x in arg_type.types)}"
    elif isinstance(arg_type, warp._src.codegen.Struct):
        return arg_type.native_name
    elif isinstance(arg_type, tile):
        shape_string = "?" if arg_type.shape is Any else "".join(str(num) for num in arg_type.shape)
        storage = "s" if arg_type.storage == "shared" else "r"
        dtype_code = "?" if arg_type.dtype is Any else get_type_code(arg_type.dtype)
        return f"t{storage}{shape_string}{dtype_code}"
    elif isinstance(arg_type, tile_stack):
        dtype_code = get_type_code(arg_type.dtype)
        return f"ts{arg_type.capacity}{dtype_code}"
    elif arg_type == Scalar:
        # generic scalar type
        return "s?"
    elif arg_type == Float:
        # generic float
        return "f?"
    elif arg_type == Int:
        # generic int
        return "i?"
    elif arg_type is Ellipsis:
        return "?"
    elif isinstance(arg_type, Reference):
        return f"ref{get_type_code(arg_type.dtype)}"
    else:
        raise TypeError(f"Unrecognized type '{arg_type}'")


def get_signature(arg_types: list[type], func_name: str | None = None, arg_names: list[str] | None = None) -> str:
    type_codes: list[str] = []
    for i, arg_type in enumerate(arg_types):
        try:
            type_codes.append(get_type_code(arg_type))
        except Exception as e:
            if arg_names is not None:
                arg_str = f"'{arg_names[i]}'"
            else:
                arg_str = str(i + 1)
            if func_name is not None:
                func_str = f" of function {func_name}"
            else:
                func_str = ""
            raise RuntimeError(f"Failed to determine type code for argument {arg_str}{func_str}: {e}") from e

    return "_".join(type_codes)


def is_generic_signature(sig):
    return "?" in sig


# Import texture classes from texture module at the end to avoid circular imports
from warp._src.texture import Texture1D as Texture1D  # noqa: E402
from warp._src.texture import Texture2D as Texture2D  # noqa: E402
from warp._src.texture import Texture3D as Texture3D  # noqa: E402

# Add texture types to simple_type_codes now that they're imported
simple_type_codes[Texture1D] = "t1"
simple_type_codes[Texture2D] = "t2"
simple_type_codes[Texture3D] = "t3"
