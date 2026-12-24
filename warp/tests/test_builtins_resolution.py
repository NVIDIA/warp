# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import gc
import math
import unittest
import weakref
from collections.abc import Sequence
from unittest import mock

import numpy as np

from warp._src.builtins import tile_full_value_func, tile_randf_dispatch_func, tile_randi_dispatch_func
from warp._src.codegen import Var
from warp._src.context import Function, add_builtin, get_builtin_call_desc
from warp.tests.unittest_utils import *


def make_mul_builtin(input_types, value_type, defaults=None, export_func=None):
    """Create an isolated built-in for testing Python-scope overload resolution.

    The real ``wp.mul`` overloads all use the same ``(a, b)`` calling form
    without defaults, so they cannot exercise overload-specific parameter
    names, default values, or compile-time-only arguments. This helper
    constructs synthetic Python signatures backed by the existing native
    multiply exports without modifying the global ``wp.mul`` overload group.
    """
    return Function(
        func=None,
        key="mul",
        namespace="wp::",
        input_types=input_types,
        value_func=lambda arg_types, arg_values: value_type,
        export_func=export_func,
        export=True,
        defaults=defaults,
    )


def make_length_builtin(input_types, **kwargs):
    """Create an isolated built-in named like ``wp.length``, taking the given types."""
    return Function(
        func=None,
        key="length",
        namespace="wp::",
        input_types=input_types,
        value_func=lambda arg_types, arg_values: wp.float32,
        **kwargs,
    )


def make_min_builtin(input_types, value_type, defaults=None):
    """Create an isolated built-in named like ``wp.min``, taking the given types."""
    return Function(
        func=None,
        key="min",
        namespace="wp::",
        input_types=input_types,
        value_func=lambda arg_types, arg_values: value_type,
        export=True,
        defaults=defaults,
    )


def make_probe_builtin(input_types):
    """Create an isolated built-in exporting no runtime argument, whatever its parameters are."""
    return Function(
        func=None,
        key="probe",
        namespace="wp::",
        input_types=input_types,
        value_func=lambda arg_types, arg_values: wp.float32,
        export_func=lambda input_types: {},
        export=True,
    )


def nps(dtype, value):
    """Create a NumPy scalar value based on the given data type."""
    # Workaround to avoid deprecation warning messages for integer overflows.
    return np.array((value,)).astype(dtype)[0]


def test_int_arg_support(test, device, dtype):
    np_type = wp.dtype_to_numpy(dtype)
    value = -1234567890123456789
    expected = wp.invert(dtype(value))

    test.assertEqual(wp.invert(nps(np_type, value)), expected)


def test_float_arg_support(test, device, dtype):
    np_type = wp.dtype_to_numpy(dtype)
    value = 1.23
    expected = wp.sin(dtype(value))

    if dtype is wp.bfloat16:
        # NumPy has no native bfloat16; dtype_to_numpy returns uint16 which
        # cannot be interpreted as a float by Warp builtins, so skip the
        # NumPy scalar round-trip test.
        return

    test.assertEqual(wp.sin(nps(np_type, value)), expected)


def test_int_int_args_support(test, device, dtype):
    np_type = wp.dtype_to_numpy(dtype)
    value = -1234567890
    expected = wp.mul(dtype(value), dtype(value))

    test.assertEqual(wp.mul(dtype(value), dtype(value)), expected)
    test.assertEqual(wp.mul(dtype(value), nps(np_type, value)), expected)

    test.assertEqual(wp.mul(nps(np_type, value), dtype(value)), expected)
    test.assertEqual(wp.mul(nps(np_type, value), nps(np_type, value)), expected)

    if dtype is wp.int32:
        test.assertEqual(wp.mul(dtype(value), value), expected)
        test.assertEqual(wp.mul(nps(np_type, value), value), expected)
        test.assertEqual(wp.mul(value, value), expected)

        test.assertEqual(wp.mul(value, dtype(value)), expected)
        test.assertEqual(wp.mul(value, nps(np_type, value)), expected)
    else:
        with test.assertRaisesRegex(
            RuntimeError,
            rf"Couldn't find a function 'mul' compatible with the arguments '{dtype.__name__}, int'$",
        ):
            wp.mul(dtype(value), value)

        with test.assertRaisesRegex(
            RuntimeError,
            rf"Couldn't find a function 'mul' compatible with the arguments '{np_type.__name__}, int'$",
        ):
            wp.mul(nps(np_type, value), value)

        with test.assertRaisesRegex(
            RuntimeError,
            rf"Couldn't find a function 'mul' compatible with the arguments 'int, {dtype.__name__}'$",
        ):
            wp.mul(value, dtype(value))

        with test.assertRaisesRegex(
            RuntimeError,
            rf"Couldn't find a function 'mul' compatible with the arguments 'int, {np_type.__name__}'$",
        ):
            wp.mul(value, nps(np_type, value))


def make_identity_kernel(dtype):
    """Create a kernel writing the identity quaternion and transform of a given scalar type."""
    quat_type = wp._src.types.quaternion(dtype=dtype)
    transform_type = wp._src.types.transformation(dtype=dtype)

    def identity_kernel(quats: wp.array[quat_type], transforms: wp.array[transform_type]):
        quats[0] = wp.quat_identity(dtype=dtype)
        transforms[0] = wp.transform_identity(dtype=dtype)

    return wp.Kernel(
        func=identity_kernel,
        key=f"identity_kernel_{dtype.__name__}",
        options={"enable_backward": False},
    )


identity_kernels = {dtype: make_identity_kernel(dtype) for dtype in wp._src.types.float_types}


def test_identity_builtins_match_kernel_scope(test, device):
    """Build the same identity values at Python scope as inside a kernel."""
    for dtype in wp._src.types.float_types:
        quats = wp.zeros(1, dtype=wp._src.types.quaternion(dtype=dtype), device=device)
        transforms = wp.zeros(1, dtype=wp._src.types.transformation(dtype=dtype), device=device)

        wp.launch(identity_kernels[dtype], dim=1, outputs=[quats, transforms], device=device)

        # Compare the stored bytes so that every scalar type is checked bit for bit. bfloat16 values
        # export no buffer from Python 3.12, so read them directly.
        quat = wp.quat_identity(dtype=dtype)
        transform = wp.transform_identity(dtype=dtype)
        test.assertEqual(ctypes.string_at(ctypes.addressof(quat), ctypes.sizeof(quat)), quats.numpy()[0].tobytes())
        test.assertEqual(
            ctypes.string_at(ctypes.addressof(transform), ctypes.sizeof(transform)), transforms.numpy()[0].tobytes()
        )


class TestBuiltinsResolution(unittest.TestCase):
    def test_missing_registered_builtin_symbol_is_reported(self):
        """Report a missing native symbol for an otherwise valid registered export."""
        overload = next(
            overload for overload in wp.sin.overloads if tuple(overload.input_types.values()) == (wp.float32,)
        )

        # Clearing the descriptors also drops what earlier calls resolved to.
        self.assertEqual(wp.sin(0.0), 0.0)

        get_builtin_call_desc.cache_clear()
        self.addCleanup(get_builtin_call_desc.cache_clear)
        with mock.patch.object(overload, "mangled_name", "wp_builtin_missing_sin_float32"):
            with self.assertRaises(AttributeError):
                wp.sin(0.0)

    def test_existing_symbol_does_not_make_invalid_builtin_exportable(self):
        """Reject an invalid built-in whose mangled name collides with an existing symbol."""
        colliding_builtin = Function(
            func=None,
            key="sin",
            namespace="wp::",
            input_types={"value": wp.float32},
            value_func=lambda arg_types, arg_values: wp._src.types.Reference(wp.float32),
            export=True,
        )

        with self.assertRaisesRegex(RuntimeError, "Couldn't find a function 'sin' compatible"):
            colliding_builtin(1.0)

    def test_late_registered_builtin_does_not_trust_existing_symbol(self):
        """Reject a late overload whose native name collides with a bundled export."""
        add_builtin(
            "sin",
            input_types={"value": wp.float32, "ignored": wp.int32},
            value_func=lambda arg_types, arg_values: wp._src.types.Reference(wp.float32),
            export_func=lambda input_types: {"value": input_types["value"]},
        )
        self.addCleanup(wp.sin.overloads.remove, wp.sin.overloads[-1])
        get_builtin_call_desc.cache_clear()
        self.addCleanup(get_builtin_call_desc.cache_clear)

        with self.assertRaisesRegex(RuntimeError, "Couldn't find a function 'sin' compatible"):
            wp.sin(0.0, 0)

    def test_builtin_fallback_does_not_retry_primary_shape(self):
        """Evaluate primary-shape overloads only once before falling back."""
        overload_group = make_mul_builtin({"a": wp.float32, "b": wp.float32}, wp.float32)
        overload_group.add_overload(make_mul_builtin({"a": wp.int32, "b": wp.int32}, wp.int32))

        get_builtin_call_desc.cache_clear()
        self.addCleanup(get_builtin_call_desc.cache_clear)

        with self.assertRaisesRegex(
            RuntimeError,
            r"Couldn't find a function 'mul' compatible with the arguments 'mat22f, mat22f'$",
        ):
            overload_group.get_builtin(wp.mat22f(), wp.mat22f())

        cache_info = get_builtin_call_desc.cache_info()
        self.assertEqual(cache_info.hits, 0)
        self.assertEqual(cache_info.misses, 2)

    def test_unavailable_builtin_overloads_are_rejected(self):
        """Reject unavailable overloads before looking up native symbols."""
        cases = (
            ("missing native export", wp.mat22f(), "mat22f"),
            ("incompatible argument", wp.mat22f, "PyCArrayType"),
        )

        for name, value, type_name in cases:
            with self.subTest(name=name):
                with self.assertRaisesRegex(
                    RuntimeError,
                    rf"^Couldn't find a function 'index' compatible with the arguments '{type_name}, int, int'$",
                ):
                    wp.index(value, 0, 1)

    def test_builtin_with_compile_time_only_default(self):
        """Call Python-scope built-ins with compile-time-only default parameters."""
        cases = (
            ("quat_identity()", wp.quat_identity, {}, (0.0, 0.0, 0.0, 1.0)),
            ("quat_identity(dtype=None)", wp.quat_identity, {"dtype": None}, (0.0, 0.0, 0.0, 1.0)),
            (
                "transform_identity()",
                wp.transform_identity,
                {},
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
            ),
            (
                "transform_identity(dtype=None)",
                wp.transform_identity,
                {"dtype": None},
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
            ),
        )

        for name, builtin, kwargs, expected in cases:
            with self.subTest(name=name):
                result = builtin(**kwargs)
                np.testing.assert_allclose(result, expected)

        multiply = make_mul_builtin(
            {"value": wp.vec3f, "factor": wp.float32, "dtype": wp.float32},
            wp.vec3f,
            export_func=lambda input_types: {k: v for k, v in input_types.items() if k != "dtype"},
            defaults={"dtype": None},
        )

        for dtype_kwargs in ({}, {"dtype": None}):
            with self.subTest(name="runtime arguments", dtype_kwargs=dtype_kwargs):
                result = multiply(wp.vec3f(1.0, 1.0, 1.0), 4.0, **dtype_kwargs)
                np.testing.assert_allclose(result, (4.0, 4.0, 4.0))

    def test_builtin_dtype_argument_selects_result_type(self):
        """Return the scalar type requested through a built-in's ``dtype`` argument."""
        cases = (
            (wp.quat_identity, wp.types.type_is_quaternion, (0.0, 0.0, 0.0, 1.0)),
            (wp.transform_identity, wp.types.type_is_transformation, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)),
        )

        for builtin, type_matches, expected in cases:
            for dtype in wp._src.types.float_types:
                # `dtype` names the same type whether it is passed by keyword or by position.
                for form, result in (
                    ("keyword", builtin(dtype=dtype)),
                    ("positional", builtin(dtype)),
                ):
                    with self.subTest(builtin=builtin.key, dtype=dtype.__name__, form=form):
                        self.assertTrue(type_matches(type(result)))
                        self.assertIs(result._wp_scalar_type_, dtype)
                        self.assertEqual(tuple(float(x) for x in result), expected)

            # Omitting `dtype`, passing `None`, and passing Python's `float` all mean `float32`,
            # matching how kernels resolve the same calls.
            for name, kwargs in (("omitted", {}), ("none", {"dtype": None}), ("float", {"dtype": float})):
                with self.subTest(builtin=builtin.key, dtype=name):
                    result = builtin(**kwargs)
                    self.assertTrue(type_matches(type(result)))
                    self.assertIs(result._wp_scalar_type_, wp.float32)
                    self.assertEqual(tuple(float(x) for x in result), expected)

            # Foreign dtype names cross the interoperability boundary explicitly. The converted
            # result is a Warp type, so it is accepted just like spelling `wp.bfloat16` directly.
            ml_bfloat16 = wp._src.types._get_ml_dtypes_bfloat16()
            if ml_bfloat16 is not None:
                with self.subTest(builtin=builtin.key, dtype="converted ml_dtypes.bfloat16"):
                    result = builtin(dtype=wp.dtype_from_numpy(ml_bfloat16))
                    self.assertTrue(type_matches(type(result)))
                    self.assertIs(result._wp_scalar_type_, wp.bfloat16)
                    self.assertEqual(tuple(float(x) for x in result), expected)

    def test_builtin_exporting_no_runtime_argument_needs_one_scalar_parameter(self):
        """Reject a built-in the export layer could not instantiate ahead of time.

        With nothing left in the exported signature, every parameter is a compile-time one and the
        native function is instantiated once per combination of their values, before any call.
        Only a single parameter naming a scalar type has few enough of them.
        """
        cases = (
            ("two scalar types", {"a": wp._src.types.Float, "b": wp._src.types.Float}),
            ("a value rather than a type", {"n": int, "dtype": wp._src.types.Float}),
            ("no type at all", {"n": int}),
        )

        for name, input_types in cases:
            with self.subTest(name=name):
                with self.assertRaisesRegex(RuntimeError, r"^Built-in 'probe' exports no runtime argument but takes "):
                    make_probe_builtin(input_types)

        # One parameter naming a scalar type is the shape the export layer supports.
        self.assertEqual(make_probe_builtin({"dtype": wp._src.types.Float}).template_scalar_param, "dtype")

    def test_builtin_template_scalar_symbol_matches_the_generated_export(self):
        """Look up the symbols the header generator wrote, for every scalar type it wrote them for.

        The name comes from the scalar the native function is instantiated with on both sides, so
        a built-in whose result type says something else cannot send the lookup to another symbol.
        """
        for builtin in (wp.quat_identity, wp.transform_identity):
            overload = builtin.overloads[0]
            scalars = wp._src.context.get_template_scalars(overload)

            for scalar in scalars:
                with self.subTest(builtin=builtin.key, scalar=scalar.__name__):
                    self.assertTrue(hasattr(wp._src.context.runtime.core, overload.mangle(scalar)))

            # Leaving the parameter out instantiates one of those same types.
            self.assertIn(overload.template_scalar_default, scalars)

    def test_exported_return_type_is_spelled_like_kernel_scope(self):
        """Spell an exported result type the way the generated header needs it spelled.

        A type with a named alias keeps it, which is what the rest of the header uses. Anything
        else falls back to the native template, which has to carry the length or the shape the
        type was built with and not just its scalar.
        """
        cases = (
            (wp.vec3f, "vec3f"),
            (wp.quatd, "quatd"),
            (wp._src.types.quaternion(dtype=wp.bfloat16), "wp::quat_t<wp::bfloat16>"),
            (wp._src.types.transformation(dtype=wp.bfloat16), "wp::transform_t<wp::bfloat16>"),
            (wp._src.types.vector(length=5, dtype=wp.float32), "wp::vec_t<5, wp::float32>"),
            (wp._src.types.matrix(shape=(5, 5), dtype=wp.float32), "wp::mat_t<5, 5, wp::float32>"),
        )

        for dtype, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(wp._src.context.ctype_ret_str(dtype), expected)

    def test_builtin_dtype_argument_rejects_unsupported_types(self):
        """Reject ``dtype`` arguments that are not supported Warp floating-point types.

        Foreign dtype names require an explicit interoperability conversion. A value naming no
        type at all is rejected the same way, including one that cannot be hashed, which the
        descriptor cache would otherwise choke on.
        """
        unsupported_dtypes = (
            wp.int32,
            wp.bool,
            wp.vec3f,
            int,
            np.int32,
            np.dtype("int32"),
            np.float16,
            np.float32,
            np.float64,
            np.dtype("float16"),
            np.dtype("float32"),
            np.dtype("float64"),
            "float64",
            7,
            [wp.float64],
        )
        ml_bfloat16 = wp._src.types._get_ml_dtypes_bfloat16()
        if ml_bfloat16 is not None:
            unsupported_dtypes += (ml_bfloat16, np.dtype(ml_bfloat16))

        for builtin in (wp.quat_identity, wp.transform_identity):
            for dtype in unsupported_dtypes:
                with self.subTest(builtin=builtin.key, dtype=str(dtype)):
                    with self.assertRaisesRegex(
                        RuntimeError,
                        rf"^Couldn't find a function '{builtin.key}' compatible with the arguments ",
                    ):
                        builtin(dtype=dtype)

    def test_builtin_overloads_with_different_default_values(self):
        """Apply default values from the selected Python-scope built-in overload."""
        overload_group = make_mul_builtin(
            {"value": wp.vec2f, "factor": wp.float32},
            wp.vec2f,
            defaults={"factor": 2.0},
        )
        overload_group.add_overload(
            make_mul_builtin(
                {"vector": wp.vec3f, "scale": wp.float32},
                wp.vec3f,
                defaults={"scale": 3.0},
            )
        )

        cases = (
            ("primary default", {"value": wp.vec2f(1.0, 1.0)}, (2.0, 2.0)),
            ("primary alias", {"value": wp.vec3f(1.0, 1.0, 1.0)}, (3.0, 3.0, 3.0)),
            ("overload alias", {"vector": wp.vec3f(1.0, 1.0, 1.0)}, (3.0, 3.0, 3.0)),
            ("explicit override", {"vector": wp.vec3f(1.0, 1.0, 1.0), "scale": 4.0}, (4.0, 4.0, 4.0)),
        )

        for name, kwargs, expected in cases:
            with self.subTest(name=name):
                result = overload_group(**kwargs)
                np.testing.assert_allclose(result, expected)

    def test_builtin_overloads_with_shared_parameter_names_use_selected_default(self):
        """Apply each overload's default to positional and keyword calls."""
        overload_group = make_mul_builtin({"a": wp.float32, "b": wp.float32}, wp.float32)
        overload_group.add_overload(make_mul_builtin({"x": wp.vec2f, "s": wp.float32}, wp.vec2f, defaults={"s": 2.0}))
        overload_group.add_overload(make_mul_builtin({"x": wp.vec3f, "s": wp.float32}, wp.vec3f, defaults={"s": 3.0}))

        for vector, expected in (
            (wp.vec2f(1.0, 1.0), (2.0, 2.0)),
            (wp.vec3f(1.0, 1.0, 1.0), (3.0, 3.0, 3.0)),
        ):
            with self.subTest(vector=type(vector).__name__, call="keyword"):
                np.testing.assert_allclose(overload_group(x=vector), expected)
            with self.subTest(vector=type(vector).__name__, call="positional"):
                np.testing.assert_allclose(overload_group(vector), expected)

    def test_builtin_overload_required_parameter(self):
        """Reject calls missing a parameter required by the selected Python-scope overload."""
        overload_group = make_mul_builtin(
            {"value": wp.vec2f, "factor": wp.float32},
            wp.vec2f,
            defaults={"factor": 2.0},
        )
        overload_group.add_overload(make_mul_builtin({"vector": wp.vec3f, "scale": wp.float32}, wp.vec3f))

        result = overload_group(vector=wp.vec3f(1.0, 1.0, 1.0), scale=3.0)
        np.testing.assert_allclose(result, (3.0, 3.0, 3.0))

        with self.assertRaisesRegex(
            RuntimeError,
            r"Couldn't find a function 'mul' compatible with the arguments 'vec3f'$",
        ):
            overload_group(value=wp.vec3f(1.0, 1.0, 1.0))

    def test_builtin_unary_and_binary_overloads(self):
        """Resolve Python-scope built-ins with unary and binary overloads."""
        value = wp.vec3f(3.0, 1.0, 2.0)

        self.assertEqual(wp.min(value), 1.0)
        self.assertEqual(wp.max(a=value), 3.0)

        with self.assertRaisesRegex(
            RuntimeError,
            r"Couldn't find a function 'min' compatible with the arguments 'vec3f, vec3d'$",
        ):
            wp.min(value, wp.vec3d(3.0, 1.0, 2.0))

    def test_builtin_overload_with_different_parameter_names(self):
        """Verify Python-scope built-in overloads accept shared and distinct parameter names."""
        # fmt: off
        transform = wp.mat44f(
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        )
        # fmt: on
        point = wp.vec3f(1.0, 2.0, 3.0)

        shared_name_result = wp.transform_point(point=point, xform=transform)
        distinct_name_result = wp.transform_point(point=point, mat=transform)

        np.testing.assert_allclose(shared_name_result, point)
        np.testing.assert_allclose(distinct_name_result, point)

    def test_builtin_overload_with_defaults(self):
        """Verify Python-scope built-in overloads apply their own default values."""
        state = wp.rand_init(42)
        position = wp.vec3f(0.25, 0.5, 0.75)

        result = wp.curlnoise(xyz=position, state=state)
        expected = wp.curlnoise(state, position, wp.uint32(1), 2.0, 0.5)

        np.testing.assert_allclose(result, expected)

    def test_builtin_call_tries_only_overload_taking_arguments(self):
        """Resolve a call from the overload taking its argument types, without trying the others."""
        s = math.sqrt(0.5)

        # Each overload tried creates or rejects a descriptor, which the cache
        # counts as a miss. `wp.mul()` has over a hundred overloads.
        for call in ("first", "second"):
            for overload in wp.mul.overloads:
                if overload.generic or overload.mangled_name is None:
                    continue

                a_type, b_type = overload.input_types.values()
                with self.subTest(call=call, a=a_type.__name__, b=b_type.__name__):
                    get_builtin_call_desc.cache_clear()
                    wp.mul(a_type(), b_type())
                    self.assertEqual(get_builtin_call_desc.cache_info().misses, 1)

        # Python and NumPy scalars stand for Warp ones.
        get_builtin_call_desc.cache_clear()
        result = wp.mul(wp.vec3f(1.0, 2.0, 3.0), 2.0)
        self.assertEqual(get_builtin_call_desc.cache_info().misses, 1)
        self.assertIs(type(result), wp.vec3f)
        self.assertEqual(tuple(result), (2.0, 4.0, 6.0))

        get_builtin_call_desc.cache_clear()
        result = wp.mul(wp.vec3i(1, 2, 3), 2)
        self.assertEqual(get_builtin_call_desc.cache_info().misses, 1)
        self.assertIs(type(result), wp.vec3i)
        self.assertEqual(tuple(result), (2, 4, 6))

        get_builtin_call_desc.cache_clear()
        result = wp.mul(wp.vec3d(1.0, 2.0, 3.0), np.float64(2.0))
        self.assertEqual(get_builtin_call_desc.cache_info().misses, 1)
        self.assertIs(type(result), wp.vec3d)
        self.assertEqual(tuple(float(x) for x in result), (2.0, 4.0, 6.0))

        get_builtin_call_desc.cache_clear()
        result = wp.mul(np.float32(2.0), wp.vec3f(1.0, 2.0, 3.0))
        self.assertEqual(get_builtin_call_desc.cache_info().misses, 1)
        self.assertIs(type(result), wp.vec3f)
        self.assertEqual(tuple(result), (2.0, 4.0, 6.0))

        # The type that a named type derives from stands for it, and so do
        # its subclasses.
        class Direction(wp.vec3f):
            pass

        vec3f_base = wp.types.vector(length=3, dtype=wp.float32)
        self.assertIsNot(vec3f_base, wp.vec3f)

        get_builtin_call_desc.cache_clear()
        result = wp.mul(Direction(1.0, 2.0, 3.0), 2.0)
        self.assertEqual(get_builtin_call_desc.cache_info().misses, 1)
        self.assertIs(type(result), wp.vec3f)
        self.assertEqual(tuple(result), (2.0, 4.0, 6.0))

        get_builtin_call_desc.cache_clear()
        result = wp.mul(vec3f_base(1.0, 2.0, 3.0), 2.0)
        self.assertEqual(get_builtin_call_desc.cache_info().misses, 1)
        self.assertIs(type(result), wp.vec3f)
        self.assertEqual(tuple(result), (2.0, 4.0, 6.0))

        # `wp.quat_identity()` returns the type that `wp.quatf` derives from.
        identity = wp.quat_identity()
        self.assertIsNot(type(identity), wp.quatf)

        get_builtin_call_desc.cache_clear()
        result = wp.mul(wp.quatf(0.0, 0.0, s, s), identity)
        self.assertEqual(get_builtin_call_desc.cache_info().misses, 1)
        self.assertIs(type(result), wp.quatf)
        np.testing.assert_allclose(result, (0.0, 0.0, s, s), rtol=1e-6)

        # Built-ins with a few overloads.
        get_builtin_call_desc.cache_clear()
        result = wp.transform_point(wp.transformf((1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0)), wp.vec3f(1.0, 1.0, 1.0))
        self.assertEqual(get_builtin_call_desc.cache_info().misses, 1)
        self.assertEqual(tuple(result), (2.0, 3.0, 4.0))

        get_builtin_call_desc.cache_clear()
        result = wp.sqrt(np.float64(4.0))
        self.assertEqual(get_builtin_call_desc.cache_info().misses, 1)
        self.assertEqual(float(result), 2.0)

    def test_builtin_call_resolves_arguments_matching_another_way(self):
        """Resolve arguments whose types stand for an overload's, and reject the others as before."""

        class Direction(wp.vec3f):
            pass

        # The type that `wp.vec3f` derives from.
        vec3f_base = wp.types.vector(length=3, dtype=wp.float32)
        # A vector type that no overload takes.
        vec5f = wp.types.vector(length=5, dtype=wp.float32)

        for call in ("first", "second"):
            with self.subTest(call=call):
                result = wp.mul(Direction(1.0, 2.0, 3.0), 2.0)
                self.assertIs(type(result), wp.vec3f)
                self.assertEqual(tuple(result), (2.0, 4.0, 6.0))

                result = wp.mul(vec3f_base(1.0, 2.0, 3.0), 2.0)
                self.assertIs(type(result), wp.vec3f)
                self.assertEqual(tuple(result), (2.0, 4.0, 6.0))

                self.assertEqual(wp.length(Direction(3.0, 4.0, 12.0)), 13.0)

                # A Python `float` only stands for a 32-bit one, and a `bool` for no number.
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"Couldn't find a function 'mul' compatible with the arguments 'vec3d, float'$",
                ):
                    wp.mul(wp.vec3d(1.0, 2.0, 3.0), 2.0)

                with self.assertRaisesRegex(
                    RuntimeError,
                    r"Couldn't find a function 'mul' compatible with the arguments 'vec3f, bool'$",
                ):
                    wp.mul(wp.vec3f(1.0, 2.0, 3.0), True)

                with self.assertRaisesRegex(
                    RuntimeError,
                    r"Couldn't find a function 'mul' compatible with the arguments 'vec_t, float'$",
                ):
                    wp.mul(vec5f(1.0, 2.0, 3.0, 4.0, 5.0), 2.0)

                # A sequence is reported as such, whether a vector or a scalar is expected.
                with self.assertRaisesRegex(TypeError, "cannot be called with non-Warp array types"):
                    wp.mul([1.0, 2.0, 3.0], 2.0)

                with self.assertRaisesRegex(TypeError, "cannot be called with non-Warp array types"):
                    wp.mul(wp.vec3f(1.0, 2.0, 3.0), [2.0])

                with self.assertRaisesRegex(TypeError, "cannot be called with non-Warp array types"):
                    wp.sin((0.5,))

                with self.assertRaisesRegex(TypeError, "cannot be called with non-Warp array types"):
                    wp.sin("0.5")

    def test_builtin_call_checks_for_sequences_only_on_mismatch(self):
        """Resolve a call without checking whether its arguments are sequences, which only serves to report one."""

        class RejectsSubclassChecks(type):
            def __subclasscheck__(cls, subclass):
                raise AssertionError("checked for a sequence")

            def __instancecheck__(cls, instance):
                return isinstance(instance, Sequence)

        class GuardedSequence(metaclass=RejectsSubclassChecks):
            pass

        v = wp.vec3f(1.0, 2.0, 3.0)

        get_builtin_call_desc.cache_clear()
        with mock.patch.object(wp._src.context, "Sequence", GuardedSequence):
            self.assertEqual(wp.sqrt(4.0), 2.0)
            self.assertEqual(wp.sqrt(np.float64(4.0)), 2.0)
            self.assertEqual(wp.add(1, 2), 3)
            self.assertEqual(tuple(wp.mul(v, 2.0)), (2.0, 4.0, 6.0))
            self.assertEqual(wp.dot(v, v), 14.0)

            with self.assertRaisesRegex(AssertionError, "checked for a sequence"):
                wp.sqrt([4.0])

    def test_builtin_overloads_found_by_argument_types(self):
        """Give the overloads taking the argument types first, followed by all of them."""

        class Direction(wp.vec3f):
            pass

        vec3f_base = wp.types.vector(length=3, dtype=wp.float32)
        vec5f = wp.types.vector(length=5, dtype=wp.float32)

        def find_first(function, *param_types):
            overload = next(iter(function._find_overloads(param_types)))
            return tuple(overload.input_types.values())

        self.assertEqual(find_first(wp.mul, wp.vec3f, wp.float32), (wp.vec3f, wp.float32))
        self.assertEqual(find_first(wp.mul, wp.mat44d, wp.mat44d), (wp.mat44d, wp.mat44d))
        self.assertEqual(find_first(wp.mul, wp.float32, wp.float32), (wp.float32, wp.float32))

        # Python and NumPy scalars stand for Warp ones.
        self.assertEqual(find_first(wp.mul, wp.vec3f, float), (wp.vec3f, wp.float32))
        self.assertEqual(find_first(wp.mul, wp.vec3i, int), (wp.vec3i, wp.int32))
        self.assertEqual(find_first(wp.mul, np.float32, wp.vec3f), (wp.float32, wp.vec3f))
        self.assertEqual(find_first(wp.mul, wp.vec3d, np.float64), (wp.vec3d, wp.float64))
        self.assertEqual(find_first(wp.mul, wp.vec3s, np.int16), (wp.vec3s, wp.int16))

        # The type that a named type derives from stands for it, and so do
        # its subclasses.
        self.assertEqual(find_first(wp.mul, vec3f_base, wp.float32), (wp.vec3f, wp.float32))
        self.assertEqual(find_first(wp.mul, Direction, float), (wp.vec3f, wp.float32))
        self.assertEqual(find_first(wp.mul, wp.quatf, type(wp.quat_identity())), (wp.quatf, wp.quatf))
        self.assertEqual(
            find_first(wp.mul, type(wp.transform_identity()), wp.transformf), (wp.transformf, wp.transformf)
        )

        # What a type stands for is worked out once.
        self.assertIs(wp._src.context._builtin_arg_types[Direction], wp.vec3f)
        self.assertIs(wp._src.context._builtin_arg_types[vec3f_base], wp.vec3f)

        # The other overloads are still tried, in case the ones found don't match.
        overloads = list(wp.mul._find_overloads((wp.vec3f, wp.float32)))
        self.assertEqual(tuple(overloads[0].input_types.values()), (wp.vec3f, wp.float32))
        self.assertEqual(overloads[1:], wp.mul.overloads)

        # No overload takes these types: all are tried.
        self.assertEqual(list(wp.mul._find_overloads((wp.vec3d, float))), wp.mul.overloads)
        self.assertEqual(list(wp.mul._find_overloads((wp.vec3f, bool))), wp.mul.overloads)
        self.assertEqual(list(wp.mul._find_overloads((wp.vec3f,))), wp.mul.overloads)
        self.assertEqual(list(wp.mul._find_overloads((vec5f, float))), wp.mul.overloads)
        self.assertEqual(list(wp.mul._find_overloads((list, float))), wp.mul.overloads)

    def test_builtin_overloads_kept_as_added(self):
        """Keep the overloads that can be called by their argument types, as they are added."""
        vec2f_overload = make_length_builtin({"a": wp.vec2f}, export=True)
        overload_group = vec2f_overload

        # A built-in with a single overload has nothing to look up.
        self.assertEqual(list(overload_group._find_overloads((wp.vec2f,))), [vec2f_overload])

        vec3f_overload = make_length_builtin({"a": wp.vec3f}, export=True)
        # The same type under another parameter name.
        other_vec3f_overload = make_length_builtin({"x": wp.vec3f}, export=True)
        bool_overload = make_length_builtin({"a": wp.bool}, export=True)
        # Neither of these can be called: one stands for many types, the other isn't exported.
        generic_overload = make_length_builtin({"a": wp.vec4f}, export=True, generic=True)
        unexported_overload = make_length_builtin({"a": wp.vec4f}, export=False)
        # Variadic overloads aren't exported, and stay last.
        variadic_overload = make_length_builtin({"*args": wp.float32}, export=False, variadic=True)

        overload_group.add_overload(vec3f_overload)
        overload_group.add_overload(other_vec3f_overload)
        overload_group.add_overload(bool_overload)
        overload_group.add_overload(generic_overload)
        overload_group.add_overload(unexported_overload)
        overload_group.add_overload(variadic_overload)
        overloads = [
            vec2f_overload,
            vec3f_overload,
            other_vec3f_overload,
            bool_overload,
            generic_overload,
            unexported_overload,
            variadic_overload,
        ]
        self.assertEqual(overload_group.overloads, overloads)

        self.assertEqual(list(overload_group._find_overloads((wp.vec2f,))), [vec2f_overload, *overloads])
        self.assertEqual(
            list(overload_group._find_overloads((wp.vec3f,))),
            [vec3f_overload, other_vec3f_overload, *overloads],
        )
        # A Python `bool` stands for a Warp one.
        self.assertEqual(list(overload_group._find_overloads((bool,))), [bool_overload, *overloads])

        # No overload that can be called takes these types.
        self.assertEqual(list(overload_group._find_overloads((wp.vec4f,))), overloads)
        self.assertEqual(list(overload_group._find_overloads((wp.float32,))), overloads)

        vec4f_overload = make_length_builtin({"a": wp.vec4f}, export=True)
        overload_group.add_overload(vec4f_overload)
        overloads = [
            vec2f_overload,
            vec3f_overload,
            other_vec3f_overload,
            bool_overload,
            generic_overload,
            unexported_overload,
            vec4f_overload,
            variadic_overload,
        ]
        self.assertEqual(overload_group.overloads, overloads)

        self.assertEqual(list(overload_group._find_overloads((wp.vec4f,))), [vec4f_overload, *overloads])
        self.assertEqual(
            list(overload_group._find_overloads((wp.vec3f,))),
            [vec3f_overload, other_vec3f_overload, *overloads],
        )
        self.assertEqual(overload_group(wp.vec4f(2.0, 4.0, 5.0, 6.0)), 9.0)

    def test_builtin_overloads_kept_by_types_they_stand_for(self):
        """Keep the overloads under the types that calls look them up by, whatever type they were declared with."""

        class Direction(wp.vec3f):
            pass

        vec3f_base = wp.types.vector(length=3, dtype=wp.float32)

        base_overload = make_length_builtin({"a": vec3f_base}, export=True)
        overload_group = base_overload
        subclass_overload = make_length_builtin({"a": Direction}, export=True)
        vec3f_overload = make_length_builtin({"a": wp.vec3f}, export=True)
        overload_group.add_overload(subclass_overload)
        overload_group.add_overload(vec3f_overload)
        overloads = [base_overload, subclass_overload, vec3f_overload]
        self.assertEqual(overload_group.overloads, overloads)

        # All three take a `wp.vec3f`: the one added first comes first, as
        # when each overload is tried in turn.
        self.assertEqual(list(overload_group._find_overloads((wp.vec3f,))), [*overloads, *overloads])
        self.assertEqual(list(overload_group._find_overloads((vec3f_base,))), [*overloads, *overloads])
        self.assertEqual(list(overload_group._find_overloads((Direction,))), [*overloads, *overloads])

    def test_builtin_call_binds_positional_arguments(self):
        """Bind the arguments given by position to the leading parameters, whatever their count."""
        s = math.sqrt(0.5)
        v = wp.vec3f(3.0, 4.0, 12.0)
        state = wp.uint32(7)
        position = wp.vec3f(0.25, 0.5, 0.75)

        for call in ("first", "second"):
            with self.subTest(call=call):
                # Every parameter given.
                self.assertEqual(wp.length(v), 13.0)
                np.testing.assert_allclose(
                    wp.quat_from_axis_angle(wp.vec3f(0.0, 0.0, 1.0), math.pi / 2.0), (0.0, 0.0, s, s), atol=1e-6
                )

                # Parameters with a default left out, then given.
                self.assertEqual(np.asarray(wp.quat_identity()).dtype, np.float32)
                self.assertEqual(np.asarray(wp.quat_identity(wp.float64)).dtype, np.float64)
                np.testing.assert_array_equal(
                    wp.curlnoise(state, position),
                    wp.curlnoise(state, position, wp.uint32(1), 2.0, 0.5),
                )
                self.assertFalse(
                    np.array_equal(wp.curlnoise(state, position), wp.curlnoise(state, position, wp.uint32(2), 2.0, 0.5))
                )

                # A signature other than the built-in's main one.
                self.assertEqual(wp.min(3.0, 1.0), 1.0)
                self.assertEqual(wp.min(wp.vec3f(3.0, 1.0, 2.0)), 1.0)

                # Fewer arguments than the parameters without a default, then
                # more than all the parameters.
                with self.assertRaisesRegex(
                    RuntimeError, r"Couldn't find a function 'length' compatible with the arguments ''$"
                ):
                    wp.length()

                with self.assertRaisesRegex(
                    RuntimeError, r"Couldn't find a function 'length' compatible with the arguments 'vec3f, vec3f'$"
                ):
                    wp.length(v, v)

                with self.assertRaisesRegex(
                    RuntimeError,
                    r"Couldn't find a function 'quat_identity' compatible with the arguments 'type, type'$",
                ):
                    wp.quat_identity(wp.float64, wp.float64)

        # The descriptor of a call resolved through another signature binds
        # the arguments of the next call with that signature.
        desc = wp.min.get_builtin(wp.vec3f(3.0, 1.0, 2.0))
        self.assertEqual(tuple(desc.binding_signature.parameters), ("a",))
        self.assertEqual(wp.min.call_builtin(desc, wp.vec3f(6.0, 5.0, 4.0)), 4.0)

    def test_builtin_call_binds_positional_arguments_directly(self):
        """Bind the arguments given by position without the general binding, which only keywords need."""
        v = wp.vec3f(3.0, 4.0, 12.0)

        get_builtin_call_desc.cache_clear()
        with mock.patch("inspect.Signature.bind", side_effect=AssertionError("the general binding was used")):
            self.assertEqual(wp.length(v), 13.0)
            self.assertEqual(np.asarray(wp.quat_identity()).dtype, np.float32)
            self.assertEqual(np.asarray(wp.quat_identity(wp.float64)).dtype, np.float64)
            self.assertEqual(wp.min(wp.vec3f(3.0, 1.0, 2.0)), 1.0)

            with self.assertRaisesRegex(
                RuntimeError, r"Couldn't find a function 'length' compatible with the arguments 'vec3f, vec3f'$"
            ):
                wp.length(v, v)

            with self.assertRaisesRegex(AssertionError, "the general binding was used"):
                wp.length(a=v)

        self.assertEqual(wp.length(a=v), 13.0)

        # Arguments can't bind by position to a signature with a variadic parameter.
        variadic = Function(
            func=None,
            key="length",
            namespace="wp::",
            input_types={"*args": wp.float32},
            value_func=lambda arg_types, arg_values: wp.float32,
            export=False,
            variadic=True,
        )
        self.assertEqual(variadic._bind_builtin_args((1.0, 2.0), {}).arguments, {"args": (1.0, 2.0)})

    def test_builtin_call_composite_result(self):
        """Return a vector, matrix, quaternion, or transform, with the same value on every call."""
        # Rotate by 90 degrees around the Z axis: (x, y, z) becomes (-y, x, z).
        s = math.sqrt(0.5)
        t = wp.transform((1.0, 2.0, 3.0), (0.0, 0.0, s, s))
        u = wp.transform((4.0, 5.0, 6.0), (0.0, 0.0, 0.0, 1.0))
        v = wp.vec3(1.0, 2.0, 3.0)

        for call in ("first", "second"):
            with self.subTest(call=call):
                result = wp.transform_multiply(t, u)
                self.assertIs(type(result), wp.transformf)
                np.testing.assert_allclose(result, (-4.0, 6.0, 9.0, 0.0, 0.0, s, s), rtol=1e-6)

                result = t * u
                self.assertIs(type(result), wp.transformf)
                np.testing.assert_allclose(result, (-4.0, 6.0, 9.0, 0.0, 0.0, s, s), rtol=1e-6)

                result = wp.transform_point(t, v)
                self.assertIs(type(result), wp.vec3f)
                np.testing.assert_allclose(result, (-1.0, 3.0, 6.0), rtol=1e-6)

                result = wp.mul(v, 2.0)
                self.assertIs(type(result), wp.vec3f)
                self.assertEqual(tuple(result), (2.0, 4.0, 6.0))

                result = -v
                self.assertIs(type(result), wp.vec3f)
                self.assertEqual(tuple(result), (-1.0, -2.0, -3.0))

                result = v * 2.0
                self.assertIs(type(result), wp.vec3f)
                self.assertEqual(tuple(result), (2.0, 4.0, 6.0))

                result = 2.0 * v
                self.assertIs(type(result), wp.vec3f)
                self.assertEqual(tuple(result), (2.0, 4.0, 6.0))

                result = wp.outer(wp.vec2d(1.0, 2.0), wp.vec2d(3.0, 4.0))
                self.assertIs(type(result), wp.mat22d)
                self.assertEqual(tuple(tuple(float(x) for x in row) for row in result), ((3.0, 4.0), (6.0, 8.0)))

    def test_builtin_call_scalar_result(self):
        """Return a scalar of the type the built-in declares, with the same value on every call."""
        for call in ("first", "second"):
            with self.subTest(call=call):
                result = wp.length(wp.vec3f(3.0, 4.0, 12.0))
                self.assertIs(type(result), float)
                self.assertEqual(result, 13.0)

                result = wp.length(wp.vec3d(3.0, 4.0, 12.0))
                self.assertIs(type(result), wp.float64)
                self.assertEqual(float(result), 13.0)

                result = wp.length(wp.vec3h(3.0, 4.0, 12.0))
                self.assertIs(type(result), wp.float16)
                self.assertEqual(float(result), 13.0)

                result = wp.dot(wp.vec3i(1, 2, 3), wp.vec3i(4, 5, 6))
                self.assertIs(type(result), int)
                self.assertEqual(result, 32)

                result = wp.dot(wp.vec3s(1, 2, 3), wp.vec3s(4, 5, 6))
                self.assertIs(type(result), wp.int16)
                self.assertEqual(int(result), 32)

                result = wp.lerp(wp.float64(1.0), wp.float64(3.0), wp.float64(0.25))
                self.assertIs(type(result), wp.float64)
                self.assertEqual(float(result), 1.5)

                # Without any argument.
                self.assertIs(type(wp.block_dim()), int)

    def test_builtin_call_several_results(self):
        """Return every result of a built-in that has several, in order."""
        s = math.sqrt(0.5)
        # Scale by (1, 2, 3), then rotate by 90 degrees around the Z axis. The
        # matrix isn't symmetric, so its two orthogonal factors differ.
        # fmt: off
        m = wp.mat33f(
            0.0, -2.0, 0.0,
            1.0,  0.0, 0.0,
            0.0,  0.0, 3.0,
        )
        # fmt: on

        for call in ("first", "second"):
            with self.subTest(call=call):
                axis, angle = wp.quat_to_axis_angle(wp.quatf(0.0, 0.0, s, s))
                self.assertIs(type(axis), wp.vec3f)
                np.testing.assert_allclose(axis, (0.0, 0.0, 1.0), atol=1e-6)
                self.assertIs(type(angle), float)
                self.assertAlmostEqual(angle, math.pi / 2.0, places=6)

                axis, angle = wp.quat_to_axis_angle(wp.quatd(0.0, 0.0, s, s))
                self.assertIs(type(axis), wp.vec3d)
                np.testing.assert_allclose(axis, (0.0, 0.0, 1.0), atol=1e-12)
                self.assertIs(type(angle), wp.float64)
                self.assertAlmostEqual(float(angle), math.pi / 2.0, places=12)

                u, sigma, v = wp.svd3(m)
                self.assertIs(type(u), wp.mat33f)
                self.assertIs(type(sigma), wp.vec3f)
                self.assertIs(type(v), wp.mat33f)
                np.testing.assert_allclose(
                    np.array(u).reshape(3, 3) @ np.diag(sigma) @ np.array(v).reshape(3, 3).T,
                    np.array(m).reshape(3, 3),
                    atol=1e-5,
                )
                np.testing.assert_allclose(sorted(sigma), (1.0, 2.0, 3.0), rtol=1e-5)

    def test_builtin_call_no_result(self):
        """Return ``None`` from a built-in that has no result."""
        self.assertIsNone(wp.expect_eq(1, 1))
        self.assertIsNone(wp.expect_eq(1, 1))

    def test_builtin_call_half_precision_scalars(self):
        """Pass and return 16-bit floats, which are stored as their bits."""
        for call in ("first", "second"):
            with self.subTest(call=call):
                result = wp.mul(wp.float16(1.5), wp.float16(2.0))
                self.assertIs(type(result), wp.float16)
                self.assertEqual(float(result), 3.0)

                # The closest 16-bit float to 0.1.
                result = wp.mul(wp.float16(0.1), wp.float16(1.0))
                self.assertIs(type(result), wp.float16)
                self.assertEqual(float(result), 0.0999755859375)

                result = wp.add(wp.bfloat16(1.5), wp.bfloat16(2.25))
                self.assertIs(type(result), wp.bfloat16)
                self.assertEqual(float(result), 3.75)

                result = wp.mul(wp.vec3h(1.0, 2.0, 3.0), wp.float16(0.5))
                self.assertIs(type(result), wp.vec3h)
                self.assertEqual(tuple(float(x) for x in result), (0.5, 1.0, 1.5))

    def test_builtin_call_follows_legacy_scalar_setting(self):
        """Read ``wp.config.legacy_scalar_return_types`` on every call, not only on the first one."""
        self.addCleanup(setattr, wp.config, "legacy_scalar_return_types", wp.config.legacy_scalar_return_types)
        v = wp.vec3d(3.0, 4.0, 12.0)
        h = wp.vec3h(3.0, 4.0, 12.0)

        wp.config.legacy_scalar_return_types = False
        self.assertIs(type(wp.length(v)), wp.float64)
        self.assertIs(type(wp.length(h)), wp.float16)

        wp.config.legacy_scalar_return_types = True
        self.assertIs(type(wp.length(v)), float)
        self.assertEqual(wp.length(v), 13.0)
        self.assertIs(type(wp.length(h)), float)
        self.assertEqual(wp.length(h), 13.0)

        wp.config.legacy_scalar_return_types = False
        self.assertIs(type(wp.length(v)), wp.float64)
        self.assertEqual(float(wp.length(v)), 13.0)
        self.assertIs(type(wp.length(h)), wp.float16)
        self.assertEqual(float(wp.length(h)), 13.0)

    def test_builtin_call_returns_new_value(self):
        """Return a value of its own from every call, which later calls leave untouched."""
        v = wp.vec3f(1.0, 2.0, 3.0)

        doubled = wp.mul(v, 2.0)
        tripled = wp.mul(v, 3.0)
        negated = -v
        negated_twice = -negated

        self.assertEqual(tuple(doubled), (2.0, 4.0, 6.0))
        self.assertEqual(tuple(tripled), (3.0, 6.0, 9.0))
        self.assertEqual(tuple(negated), (-1.0, -2.0, -3.0))
        self.assertEqual(tuple(negated_twice), (1.0, 2.0, 3.0))
        self.assertEqual(tuple(v), (1.0, 2.0, 3.0))

        # A returned value and the next one are independent of each other.
        changed = wp.quat_identity()
        changed[0] = 5.0

        self.assertEqual(tuple(wp.quat_identity()), (0.0, 0.0, 0.0, 1.0))
        self.assertEqual(tuple(changed), (5.0, 0.0, 0.0, 1.0))

        # Likewise for a built-in that returns several values.
        s = math.sqrt(0.5)
        axis_z, angle_z = wp.quat_to_axis_angle(wp.quatf(0.0, 0.0, s, s))
        axis_x, angle_x = wp.quat_to_axis_angle(wp.quatf(1.0, 0.0, 0.0, 0.0))

        np.testing.assert_allclose(axis_z, (0.0, 0.0, 1.0), atol=1e-6)
        self.assertAlmostEqual(angle_z, math.pi / 2.0, places=6)
        np.testing.assert_allclose(axis_x, (1.0, 0.0, 0.0), atol=1e-6)
        self.assertAlmostEqual(angle_x, math.pi, places=6)

    def test_builtin_call_passes_arguments_in_order(self):
        """Pass every argument in its position, for each count of arguments and kind of result."""
        s = math.sqrt(0.5)
        x = wp.vec3f(1.0, 0.0, 0.0)
        y = wp.vec3f(0.0, 1.0, 0.0)

        # One argument.
        self.assertEqual(wp.abs(-1.5), 1.5)
        self.assertEqual(wp.length(wp.vec3f(3.0, 4.0, 12.0)), 13.0)
        self.assertEqual(tuple(wp.neg(x)), (-1.0, 0.0, 0.0))

        direction = wp.sample_unit_hemisphere_surface(wp.uint32(7))
        self.assertIs(type(direction), wp.vec3f)
        self.assertAlmostEqual(wp.length(direction), 1.0, places=6)

        # Two arguments.
        self.assertEqual(wp.sub(5.0, 3.0), 2.0)
        self.assertEqual(wp.sub(3.0, 5.0), -2.0)
        self.assertEqual(tuple(wp.cross(x, y)), (0.0, 0.0, 1.0))
        self.assertEqual(tuple(wp.cross(y, x)), (0.0, 0.0, -1.0))
        self.assertEqual(tuple(wp.mul(x, 2.0)), (2.0, 0.0, 0.0))
        self.assertEqual(tuple(wp.mul(2.0, y)), (0.0, 2.0, 0.0))

        # Three arguments.
        self.assertEqual(wp.lerp(1.0, 3.0, 0.25), 1.5)
        self.assertEqual(wp.lerp(3.0, 1.0, 0.25), 2.5)
        self.assertEqual(tuple(wp.lerp(x, y, 0.25)), (0.75, 0.25, 0.0))
        self.assertEqual(tuple(wp.lerp(y, x, 0.25)), (0.25, 0.75, 0.0))
        np.testing.assert_allclose(wp.quat_rpy(math.pi / 2.0, 0.0, 0.0), (s, 0.0, 0.0, s), atol=1e-6)
        np.testing.assert_allclose(wp.quat_rpy(0.0, math.pi / 2.0, 0.0), (0.0, s, 0.0, s), atol=1e-6)
        np.testing.assert_allclose(wp.quat_rpy(0.0, 0.0, math.pi / 2.0), (0.0, 0.0, s, s), atol=1e-6)

        # More arguments. Periodic noise repeats after its period.
        state = wp.uint32(7)
        noise = wp.pnoise(state, wp.vec3f(0.25, 0.5, 0.75), 4, 4, 4)
        self.assertIs(type(noise), float)
        self.assertAlmostEqual(wp.pnoise(state, wp.vec3f(4.25, 0.5, 0.75), 4, 4, 4), noise, places=5)
        self.assertNotAlmostEqual(wp.pnoise(state, wp.vec3f(2.25, 0.5, 0.75), 4, 4, 4), noise, places=5)

        curl = wp.curlnoise(state, wp.vec3f(0.25, 0.5, 0.75), wp.uint32(1), 2.0, 0.5)
        self.assertIs(type(curl), wp.vec3f)

    def test_builtin_call_checks_argument_count(self):
        """Raise instead of calling a C function with more or fewer arguments than it takes."""
        v = wp.vec3f(1.0, 2.0, 3.0)
        m = wp.mat33f(1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0)
        desc = wp.dot.get_builtin(v, v)

        self.assertEqual(desc.invoke((v, v)), 14.0)

        with self.assertRaises(ValueError):
            desc.invoke((v,))

        with self.assertRaises(ValueError):
            desc.invoke((v, v, v))

        with self.assertRaises(ValueError):
            wp._src.context.call_builtin_from_desc(desc, (v,))

        # Parameters past the ones that the C function takes are left out.
        self.assertEqual(wp._src.context.call_builtin_from_desc(desc, (v, v, None)), 14.0)

        # Each count of arguments and kind of result is called in its own way.
        desc = wp.length.get_builtin(v)

        with self.assertRaises(ValueError):
            desc.invoke(())

        with self.assertRaises(ValueError):
            desc.invoke((v, v))

        desc = wp.lerp.get_builtin(1.0, 3.0, 0.25)

        with self.assertRaises(ValueError):
            desc.invoke((1.0, 3.0))

        with self.assertRaises(ValueError):
            desc.invoke((1.0, 3.0, 0.25, 0.25))

        desc = wp.neg.get_builtin(v)

        with self.assertRaises(ValueError):
            desc.invoke(())

        with self.assertRaises(ValueError):
            desc.invoke((v, v))

        desc = wp.cross.get_builtin(v, v)

        with self.assertRaises(ValueError):
            desc.invoke((v,))

        with self.assertRaises(ValueError):
            desc.invoke((v, v, v))

        desc = wp.lerp.get_builtin(v, v, 0.25)

        with self.assertRaises(ValueError):
            desc.invoke((v, v))

        with self.assertRaises(ValueError):
            desc.invoke((v, v, 0.25, 0.25))

        desc = wp.expect_eq.get_builtin(1, 1)

        with self.assertRaises(ValueError):
            desc.invoke((1,))

        with self.assertRaises(ValueError):
            desc.invoke((1, 1, 1))

        desc = wp.svd3.get_builtin(m)

        with self.assertRaises(ValueError):
            desc.invoke(())

        with self.assertRaises(ValueError):
            desc.invoke((m, m))

        desc = wp.transform_identity.get_builtin()
        self.assertEqual(tuple(desc.invoke(())), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))

        with self.assertRaises(ValueError):
            desc.invoke((v,))

    def test_builtin_call_resolves_once(self):
        """Resolve a call only the first time it's made with given argument types."""
        v = wp.vec3f(3.0, 4.0, 12.0)
        resolve = Function._resolve_builtin_call

        self.assertEqual(wp.length(v), 13.0)
        get_builtin_call_desc.cache_clear()
        with mock.patch.object(Function, "_resolve_builtin_call", autospec=True, side_effect=resolve) as resolved:
            self.assertEqual(wp.length(v), 13.0)
            self.assertEqual(resolved.call_count, 1)

            self.assertEqual(wp.length(v), 13.0)
            self.assertEqual(wp.length(v), 13.0)
            self.assertEqual(resolved.call_count, 1)

            # Other argument types resolve on their own, once too.
            self.assertEqual(float(wp.length(wp.vec3d(3.0, 4.0, 12.0))), 13.0)
            self.assertEqual(float(wp.length(wp.vec3d(3.0, 4.0, 12.0))), 13.0)
            self.assertEqual(resolved.call_count, 2)

            # So do calls without arguments.
            self.assertEqual(tuple(wp.quat_identity()), (0.0, 0.0, 0.0, 1.0))
            self.assertEqual(tuple(wp.quat_identity()), (0.0, 0.0, 0.0, 1.0))
            self.assertEqual(resolved.call_count, 3)

            # Only the argument types count, not their values.
            self.assertEqual(wp.clamp(1.5, 0.0, 1.0), 1.0)
            self.assertEqual(wp.clamp(-0.5, 0.0, 2.0), 0.0)
            self.assertEqual(resolved.call_count, 4)

            # A scalar type given by position selects the overload by its
            # value, so such a call resolves every time.
            self.assertEqual(np.asarray(wp.quat_identity(wp.float64)).dtype, np.float64)
            self.assertEqual(np.asarray(wp.quat_identity(wp.float64)).dtype, np.float64)
            self.assertEqual(resolved.call_count, 6)

        # Nothing is remembered for a user function, which resolves no built-in.
        @wp.func
        def double(x: float):
            return x * 2.0

        self.assertEqual(double(1.5), 3.0)
        self.assertIsNone(double._resolved_calls)

    def test_builtin_call_distinguishes_functions_and_argument_types(self):
        """Resolve each call from its own function and argument types, whatever was called before."""
        v = wp.vec3f(1.0, 2.0, 4.0)
        w = wp.vec3f(4.0, 5.0, 6.0)

        for call in ("first", "second"):
            with self.subTest(call=call):
                # The same argument types with different functions.
                self.assertEqual(tuple(wp.add(v, w)), (5.0, 7.0, 10.0))
                self.assertEqual(tuple(wp.sub(v, w)), (-3.0, -3.0, -2.0))
                self.assertEqual(tuple(wp.neg(v)), (-1.0, -2.0, -4.0))
                self.assertEqual(wp.length_sq(v), 21.0)

                # The same function with different argument types.
                result = wp.min(1, 2)
                self.assertIs(type(result), int)
                self.assertEqual(result, 1)

                result = wp.min(1.5, 2.5)
                self.assertIs(type(result), float)
                self.assertEqual(result, 1.5)

                result = wp.mul(wp.vec2f(1.0, 2.0), 2.0)
                self.assertIs(type(result), wp.vec2f)
                self.assertEqual(tuple(result), (2.0, 4.0))

                result = wp.mul(v, 2.0)
                self.assertIs(type(result), wp.vec3f)
                self.assertEqual(tuple(result), (2.0, 4.0, 8.0))

                # The same argument types in another order.
                result = wp.div(v, 2.0)
                self.assertIs(type(result), wp.vec3f)
                self.assertEqual(tuple(result), (0.5, 1.0, 2.0))

                result = wp.div(2.0, v)
                self.assertIs(type(result), wp.vec3f)
                self.assertEqual(tuple(result), (2.0, 1.0, 0.5))

                # The same function with three arguments of different types.
                result = wp.clamp(5, 0, 3)
                self.assertIs(type(result), int)
                self.assertEqual(result, 3)

                result = wp.clamp(1.5, 0.0, 1.0)
                self.assertIs(type(result), float)
                self.assertEqual(result, 1.0)

                result = wp.lerp(v, w, 0.5)
                self.assertIs(type(result), wp.vec3f)
                self.assertEqual(tuple(result), (2.5, 3.5, 5.0))

                result = wp.lerp(1.0, 2.0, 0.5)
                self.assertIs(type(result), float)
                self.assertEqual(result, 1.5)

    def test_builtin_call_tells_apart_each_argument_type(self):
        """Resolve a call on its own when any one argument's type differs from a call made before."""
        f32 = wp.float32
        f64 = wp.float64

        self.assertEqual(wp.min(f32(1.0), f32(2.0)), 1.0)
        with self.assertRaisesRegex(
            RuntimeError, r"Couldn't find a function 'min' compatible with the arguments 'float64, float32'$"
        ):
            wp.min(f64(1.0), f32(2.0))
        with self.assertRaisesRegex(
            RuntimeError, r"Couldn't find a function 'min' compatible with the arguments 'float32, float64'$"
        ):
            wp.min(f32(1.0), f64(2.0))

        self.assertEqual(wp.clamp(f32(1.5), f32(0.0), f32(1.0)), 1.0)
        with self.assertRaisesRegex(
            RuntimeError, r"Couldn't find a function 'clamp' compatible with the arguments 'float64, float32, float32'$"
        ):
            wp.clamp(f64(1.5), f32(0.0), f32(1.0))
        with self.assertRaisesRegex(
            RuntimeError, r"Couldn't find a function 'clamp' compatible with the arguments 'float32, float64, float32'$"
        ):
            wp.clamp(f32(1.5), f64(0.0), f32(1.0))
        with self.assertRaisesRegex(
            RuntimeError, r"Couldn't find a function 'clamp' compatible with the arguments 'float32, float32, float64'$"
        ):
            wp.clamp(f32(1.5), f32(0.0), f64(1.0))

        # The same types in another order.
        v = wp.vec3f(1.0, 2.0, 3.0)
        w = wp.vec3f(4.0, 5.0, 6.0)
        self.assertEqual(tuple(wp.lerp(v, w, 0.5)), (2.5, 3.5, 4.5))
        with self.assertRaisesRegex(
            RuntimeError, r"Couldn't find a function 'lerp' compatible with the arguments 'float, vec3f, vec3f'$"
        ):
            wp.lerp(0.5, v, w)

        # More than three arguments.
        state = wp.rand_init(1)
        xy = wp.vec2f(0.5, 0.25)
        self.assertIsInstance(wp.pnoise(state, xy, 2, 2), float)
        with self.assertRaisesRegex(
            RuntimeError,
            r"Couldn't find a function 'pnoise' compatible with the arguments 'uint32, vec2f, float, int'$",
        ):
            wp.pnoise(state, xy, 2.0, 2)

    def test_builtin_call_applies_defaults(self):
        """Apply the defaults of the selected overload on every call that leaves them out."""
        overload_group = make_mul_builtin({"x": wp.vec2f, "s": wp.float32}, wp.vec2f, defaults={"s": 2.0})
        overload_group.add_overload(make_mul_builtin({"x": wp.vec3f, "s": wp.float32}, wp.vec3f, defaults={"s": 3.0}))

        for call in ("first", "second"):
            with self.subTest(call=call):
                self.assertEqual(tuple(overload_group(wp.vec2f(1.0, 1.0))), (2.0, 2.0))
                self.assertEqual(tuple(overload_group(wp.vec3f(1.0, 1.0, 1.0))), (3.0, 3.0, 3.0))

                # A given argument replaces the default for that call only.
                self.assertEqual(tuple(overload_group(wp.vec2f(1.0, 1.0), 4.0)), (4.0, 4.0))
                self.assertEqual(tuple(overload_group(wp.vec3f(1.0, 1.0, 1.0), 5.0)), (5.0, 5.0, 5.0))

    def test_builtin_call_keeps_errors(self):
        """Raise the same error on every call that can't be resolved, between calls that can."""
        v = wp.vec3f(1.0, 2.0, 3.0)

        for call in ("first", "second"):
            with self.subTest(call=call):
                self.assertEqual(wp.dot(v, v), 14.0)

                with self.assertRaisesRegex(
                    RuntimeError,
                    r"^Couldn't find a function 'dot' compatible with the arguments 'vec3f, vec3d'$",
                ):
                    wp.dot(v, wp.vec3d(1.0, 2.0, 3.0))

                with self.assertRaisesRegex(
                    RuntimeError,
                    r"^Couldn't find a function 'dot' compatible with the arguments 'vec3f'$",
                ):
                    wp.dot(v)

                with self.assertRaisesRegex(
                    TypeError,
                    r"^Built-in functions cannot be called with non-Warp array types",
                ):
                    wp.dot(v, [1.0, 2.0, 3.0])

    def test_builtin_call_fails_without_native_function(self):
        """Raise the same error on every call of a built-in that only kernels can call."""
        values = wp.array((1.0, 2.0, 3.0), dtype=wp.float32, device="cpu")

        for call in ("first", "second"):
            with self.subTest(call=call):
                # Takes any number of arguments.
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"^Error calling function 'printf', function is undefined$",
                ):
                    wp.printf("%d", 1)

                # Takes an array.
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"^Error calling function 'lower_bound', function is undefined$",
                ):
                    wp.lower_bound(values, 2.0)

    def test_builtin_call_sees_new_overload(self):
        """Resolve a call again once an overload that takes it over is added."""
        # The primary signature binds a call with a single vector, but only the
        # second overload accepts it: the smallest component is returned.
        overload_group = make_min_builtin(
            {"a": wp.float32, "b": wp.vec2f},
            wp.vec2f,
            defaults={"b": wp.vec2f(9.0, 9.0)},
        )
        overload_group.add_overload(make_min_builtin({"x": wp.vec2f}, wp.float32))

        self.assertEqual(overload_group(wp.vec2f(1.0, 2.0)), 1.0)
        self.assertEqual(overload_group(wp.vec2f(1.0, 2.0)), 1.0)

        # This overload matches the primary signature, which is tried first:
        # the component-wise minimum with its default is returned.
        overload_group.add_overload(
            make_min_builtin(
                {"a": wp.vec2f, "b": wp.vec2f},
                wp.vec2f,
                defaults={"b": wp.vec2f(0.5, 5.0)},
            )
        )

        self.assertEqual(tuple(overload_group(wp.vec2f(1.0, 2.0))), (0.5, 2.0))
        self.assertEqual(tuple(overload_group(wp.vec2f(1.0, 2.0))), (0.5, 2.0))

    def test_builtin_call_forgets_resolution_overtaken_by_new_overload(self):
        """Don't remember how a call resolved when an overload was added meanwhile, as another thread can do."""
        resolve = Function._resolve_builtin_call

        def make_overload_group():
            overload_group = make_min_builtin(
                {"a": wp.float32, "b": wp.vec2f},
                wp.vec2f,
                defaults={"b": wp.vec2f(9.0, 9.0)},
            )
            overload_group.add_overload(make_min_builtin({"x": wp.vec2f}, wp.float32))
            overload_group.add_overload(make_min_builtin({"x": wp.vec3f}, wp.float32))
            return overload_group

        def call_while_adding_overload(overload_group):
            # It takes over the calls with a single `wp.vec2f`, as in
            # `test_builtin_call_sees_new_overload()`.
            new_overload = make_min_builtin(
                {"a": wp.vec2f, "b": wp.vec2f},
                wp.vec2f,
                defaults={"b": wp.vec2f(0.5, 5.0)},
            )

            def resolve_then_add_overload(function, *args, **kwargs):
                resolved = resolve(function, *args, **kwargs)
                if new_overload not in overload_group.overloads:
                    overload_group.add_overload(new_overload)
                return resolved

            with mock.patch.object(
                Function, "_resolve_builtin_call", autospec=True, side_effect=resolve_then_add_overload
            ):
                return overload_group(wp.vec2f(1.0, 2.0))

        # A built-in that remembers no call yet. The call resolves before the
        # overload is added, and the calls after it see the overload.
        overload_group = make_overload_group()
        self.assertEqual(call_while_adding_overload(overload_group), 1.0)
        result = overload_group(wp.vec2f(1.0, 2.0))
        self.assertIsInstance(result, wp.vec2f)
        self.assertEqual(tuple(result), (0.5, 2.0))

        # A built-in that remembers another call.
        overload_group = make_overload_group()
        self.assertEqual(overload_group(wp.vec3f(3.0, 4.0, 5.0)), 3.0)
        self.assertEqual(call_while_adding_overload(overload_group), 1.0)
        result = overload_group(wp.vec2f(1.0, 2.0))
        self.assertIsInstance(result, wp.vec2f)
        self.assertEqual(tuple(result), (0.5, 2.0))

    def test_builtin_call_releases_resolutions_dropped_by_new_overload(self):
        """Keep no reference to what a built-in's calls resolved to once a new overload drops it."""

        class Marker:
            pass

        overload_group = make_min_builtin({"a": wp.float32, "b": wp.float32}, wp.float32)
        self.assertEqual(overload_group(1.0, 2.0), 1.0)

        # A dict can't be weakly referenced, so watch a value stored in it.
        dropped_calls = overload_group._resolved_calls
        marker = Marker()
        dropped_calls[Marker] = marker
        marker_ref = weakref.ref(marker)
        del marker

        overload_group.add_overload(make_min_builtin({"x": wp.vec2f}, wp.float32))
        self.assertIsNot(overload_group._resolved_calls, dropped_calls)

        # Clearing the caches doesn't reach what was dropped.
        get_builtin_call_desc.cache_clear()
        self.assertIsNotNone(marker_ref())

        # Nothing else refers to it.
        del dropped_calls
        gc.collect()
        self.assertIsNone(marker_ref())

    def test_builtin_call_resolves_again_once_cleared_after_new_overload(self):
        """Clear what the calls of a built-in resolved to since it gained an overload."""
        resolve = Function._resolve_builtin_call

        overload_group = make_min_builtin({"a": wp.float32, "b": wp.float32}, wp.float32)
        self.assertEqual(overload_group(1.0, 2.0), 1.0)

        overload_group.add_overload(make_min_builtin({"x": wp.vec2f}, wp.float32))
        self.assertEqual(overload_group(1.0, 2.0), 1.0)
        self.assertEqual(overload_group(wp.vec2f(3.0, 2.0)), 2.0)

        get_builtin_call_desc.cache_clear()
        with mock.patch.object(Function, "_resolve_builtin_call", autospec=True, side_effect=resolve) as resolved:
            self.assertEqual(overload_group(1.0, 2.0), 1.0)
            self.assertEqual(resolved.call_count, 1)

            self.assertEqual(overload_group(wp.vec2f(3.0, 2.0)), 2.0)
            self.assertEqual(resolved.call_count, 2)

            self.assertEqual(overload_group(1.0, 2.0), 1.0)
            self.assertEqual(overload_group(wp.vec2f(3.0, 2.0)), 2.0)
            self.assertEqual(resolved.call_count, 2)

    def test_builtin_call_lets_called_builtin_be_collected(self):
        """Keep no reference to a built-in for having been called, and nothing of it once it's collected."""
        registry = wp._src.context._builtins_with_resolved_calls

        # Start without any built-in left to collect.
        get_builtin_call_desc.cache_clear()
        gc.collect()
        registered_count = len(registry)

        overload_group = make_min_builtin({"a": wp.float32, "b": wp.float32}, wp.float32)
        self.assertEqual(overload_group(1.0, 2.0), 1.0)
        self.assertEqual(len(registry), registered_count + 1)

        overload_group_ref = weakref.ref(overload_group)
        del overload_group

        # The descriptors refer to the built-in they're made for.
        get_builtin_call_desc.cache_clear()
        gc.collect()
        self.assertIsNone(overload_group_ref())
        self.assertEqual(len(registry), registered_count)

    def test_builtin_call_clears_caches_while_builtins_are_collected(self):
        """Clear the caches even when that lets the collector free built-ins that were called."""
        self.addCleanup(gc.set_threshold, *gc.get_threshold())

        # Keep as many called built-ins alive as a program has. With only a
        # few, CPython goes through them without allocating, so the collector
        # doesn't run.
        called_builtins = []
        for _ in range(24):
            builtin = make_min_builtin({"a": wp.float32, "b": wp.float32}, wp.float32)
            self.assertEqual(builtin(1.0, 2.0), 1.0)
            called_builtins.append(builtin)

        # Up to Python 3.11, the collector runs inside the allocation that
        # triggers it. Make it run at each allocation that clearing the caches
        # makes, in turn.
        for offset in range(-16, 4):
            with self.subTest(offset=offset):
                gc.set_threshold(0)
                get_builtin_call_desc.cache_clear()
                gc.collect()

                # In a cycle, a built-in is freed by the collector only, and
                # its descriptors keep it alive until the caches are cleared.
                builtin = make_min_builtin({"a": wp.float32, "b": wp.float32}, wp.float32)
                self.assertEqual(builtin(1.0, 2.0), 1.0)
                builtin.cycle = builtin
                del builtin

                gc.set_threshold(max(1, gc.get_count()[0] + offset))
                get_builtin_call_desc.cache_clear()

    def test_builtin_call_honors_dispatch_overrides(self):
        """Go through ``get_builtin()`` and ``call_builtin()`` when overridden, even for a call made before."""
        multiply = make_mul_builtin({"a": wp.float32, "b": wp.float32}, wp.float32)

        self.assertEqual(multiply(2.0, 3.0), 6.0)
        self.assertEqual(multiply(2.0, 3.0), 6.0)

        multiply.call_builtin = lambda desc, *args, **kwargs: "overridden"
        self.assertEqual(multiply(2.0, 3.0), "overridden")

        del multiply.call_builtin
        self.assertEqual(multiply(2.0, 3.0), 6.0)

        # Resolve to the addition instead.
        multiply.get_builtin = wp.add.get_builtin
        self.assertEqual(multiply(2.0, 3.0), 5.0)

        del multiply.get_builtin
        self.assertEqual(multiply(2.0, 3.0), 6.0)

        # Overrides on the class count too.
        with mock.patch.object(Function, "call_builtin", lambda self, desc, *args, **kwargs: "overridden"):
            self.assertEqual(multiply(2.0, 3.0), "overridden")

        self.assertEqual(multiply(2.0, 3.0), 6.0)

        get_builtin = Function.get_builtin
        with mock.patch.object(
            Function, "get_builtin", lambda self, *args, **kwargs: get_builtin(wp.add, *args, **kwargs)
        ):
            self.assertEqual(multiply(2.0, 3.0), 5.0)

        self.assertEqual(multiply(2.0, 3.0), 6.0)

        # And so do the ones of a subclass, from its first call on.
        class Addition(Function):
            def get_builtin(self, *args, **kwargs):
                return wp.add.get_builtin(*args, **kwargs)

        add = Addition(
            func=None,
            key="mul",
            namespace="wp::",
            input_types={"a": wp.float32, "b": wp.float32},
            value_func=lambda arg_types, arg_values: wp.float32,
            export=True,
        )
        self.assertEqual(add(2.0, 3.0), 5.0)
        self.assertEqual(add(2.0, 3.0), 5.0)

    def test_builtin_call_resolves_keywords_once(self):
        """Resolve a call with keywords only the first time it's made with these keywords and argument types."""
        v = wp.vec3f(3.0, 4.0, 12.0)
        resolve = Function._resolve_builtin_call

        get_builtin_call_desc.cache_clear()
        with mock.patch.object(Function, "_resolve_builtin_call", autospec=True, side_effect=resolve) as resolved:
            self.assertEqual(wp.length(a=v), 13.0)
            self.assertEqual(wp.length(a=v), 13.0)
            self.assertEqual(resolved.call_count, 1)

            self.assertEqual(wp.dot(v, b=v), 169.0)
            self.assertEqual(wp.dot(v, b=v), 169.0)
            self.assertEqual(resolved.call_count, 2)

            # The same arguments under other keywords, or in another order,
            # resolve on their own.
            self.assertEqual(wp.dot(a=v, b=v), 169.0)
            self.assertEqual(wp.dot(b=v, a=v), 169.0)
            self.assertEqual(resolved.call_count, 4)

            self.assertEqual(wp.dot(a=v, b=v), 169.0)
            self.assertEqual(wp.dot(b=v, a=v), 169.0)
            self.assertEqual(resolved.call_count, 4)

    def test_builtin_call_binds_keywords(self):
        """Pass each keyword to the argument it names, whatever its position and whatever was passed before."""
        v = wp.vec3f(1.0, 2.0, 4.0)
        w = wp.vec3f(4.0, 5.0, 6.0)

        for call in ("first", "second"):
            with self.subTest(call=call):
                self.assertEqual(tuple(wp.sub(a=v, b=w)), (-3.0, -3.0, -2.0))
                self.assertEqual(tuple(wp.sub(b=w, a=v)), (-3.0, -3.0, -2.0))
                self.assertEqual(tuple(wp.sub(v, b=w)), (-3.0, -3.0, -2.0))

                # The same keywords and types with other values.
                self.assertEqual(tuple(wp.sub(a=w, b=v)), (3.0, 3.0, 2.0))
                self.assertEqual(tuple(wp.sub(b=v, a=w)), (3.0, 3.0, 2.0))
                self.assertEqual(tuple(wp.sub(w, b=v)), (3.0, 3.0, 2.0))

                # The same keywords with other types.
                result = wp.sub(a=5, b=3)
                self.assertIs(type(result), int)
                self.assertEqual(result, 2)

                result = wp.sub(b=3.0, a=5.5)
                self.assertIs(type(result), float)
                self.assertEqual(result, 2.5)

                # The same keywords and types the other way around.
                self.assertEqual(tuple(wp.div(a=v, b=2.0)), (0.5, 1.0, 2.0))
                self.assertEqual(tuple(wp.div(b=v, a=2.0)), (2.0, 1.0, 0.5))

                # The same keyword after positional arguments of other types.
                self.assertEqual(tuple(wp.mul(v, b=2.0)), (2.0, 4.0, 8.0))
                self.assertEqual(wp.mul(3.0, b=2.0), 6.0)

                # The same types with other keywords.
                self.assertEqual(wp.dot(a=v, b=w), 38.0)
                self.assertEqual(wp.length_sq(a=v), 21.0)

    def test_builtin_call_applies_defaults_around_keywords(self):
        """Apply the defaults of the arguments left out, before and after the ones given by keyword."""
        clamp = Function(
            func=None,
            key="clamp",
            namespace="wp::",
            input_types={"x": wp.float32, "low": wp.float32, "high": wp.float32},
            value_func=lambda arg_types, arg_values: wp.float32,
            export=True,
            defaults={"low": 0.0, "high": 1.0},
        )

        for call in ("first", "second"):
            with self.subTest(call=call):
                self.assertEqual(clamp(5.0), 1.0)
                self.assertEqual(clamp(5.0, high=3.0), 3.0)
                self.assertEqual(clamp(-2.0, high=3.0), 0.0)
                self.assertEqual(clamp(x=0.5, low=0.75), 0.75)
                self.assertEqual(clamp(low=0.75, x=2.0), 1.0)
                self.assertEqual(clamp(high=0.25, x=0.5), 0.25)
                self.assertEqual(clamp(high=3.0, low=2.0, x=0.5), 2.0)
                self.assertEqual(clamp(-2.0, -1.0), -1.0)

    def test_builtin_call_keyword_scalar_type(self):
        """Read a scalar type given by keyword on every call, since calls naming another one look alike."""
        for call in ("first", "second"):
            with self.subTest(call=call):
                self.assertIs(wp.transform_identity(dtype=wp.float64)._wp_scalar_type_, wp.float64)
                self.assertIs(wp.transform_identity(dtype=wp.float16)._wp_scalar_type_, wp.float16)
                self.assertIs(wp.transform_identity(dtype=None)._wp_scalar_type_, wp.float32)
                self.assertIs(wp.transform_identity(dtype=float)._wp_scalar_type_, wp.float32)
                self.assertIs(wp.transform_identity()._wp_scalar_type_, wp.float32)

                # A value of a scalar type names no type.
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"^Couldn't find a function 'transform_identity' compatible with the arguments 'float64'$",
                ):
                    wp.transform_identity(dtype=wp.float64(1.0))

    def test_builtin_call_keeps_keyword_errors(self):
        """Raise the same error on every keyword call that can't be resolved, between calls that can."""
        v = wp.vec3f(1.0, 2.0, 3.0)

        for call in ("first", "second"):
            with self.subTest(call=call):
                self.assertEqual(wp.dot(a=v, b=v), 14.0)

                with self.assertRaisesRegex(
                    RuntimeError,
                    r"^Couldn't find a function 'dot' compatible with the arguments 'vec3f, vec3d'$",
                ):
                    wp.dot(a=v, b=wp.vec3d(1.0, 2.0, 3.0))

                with self.assertRaisesRegex(
                    RuntimeError,
                    r"^Couldn't find a function 'dot' compatible with the arguments 'vec3f'$",
                ):
                    wp.dot(a=v)

                with self.assertRaisesRegex(
                    RuntimeError,
                    r"^Couldn't find a function 'dot' compatible with the arguments 'vec3f, vec3f'$",
                ):
                    wp.dot(v, c=v)

    def test_builtin_call_honors_dispatch_overrides_with_keywords(self):
        """Go through ``call_builtin()`` when overridden, even for a keyword call made before."""
        multiply = make_mul_builtin({"a": wp.float32, "b": wp.float32}, wp.float32)

        self.assertEqual(multiply(a=2.0, b=3.0), 6.0)
        self.assertEqual(multiply(a=2.0, b=3.0), 6.0)

        multiply.call_builtin = lambda desc, *args, **kwargs: "overridden"
        self.assertEqual(multiply(a=2.0, b=3.0), "overridden")

        del multiply.call_builtin
        self.assertEqual(multiply(a=2.0, b=3.0), 6.0)

    def test_operator_broadcasts_scalar(self):
        """Apply an operator to each component and a scalar when no built-in takes both operands."""
        v = wp.vec3f(1.0, 2.0, 4.0)

        for call in ("first", "second"):
            with self.subTest(call=call):
                self.assertEqual(tuple(v + 1.0), (2.0, 3.0, 5.0))
                self.assertEqual(tuple(1.0 + v), (2.0, 3.0, 5.0))
                self.assertEqual(tuple(v - 1.0), (0.0, 1.0, 3.0))
                self.assertEqual(tuple(1.0 - v), (0.0, -1.0, -3.0))
                self.assertEqual(tuple(v % 3.0), (1.0, 2.0, 1.0))
                self.assertEqual(tuple(9.0 % v), (0.0, 1.0, 1.0))

    def test_operator_distinguishes_operand_types(self):
        """Resolve an operator from the types of both operands, whatever it was applied to before."""
        v = wp.vec3f(1.0, 2.0, 4.0)
        w = wp.vec3f(4.0, 5.0, 6.0)

        for call in ("first", "second"):
            with self.subTest(call=call):
                self.assertEqual(tuple(v + w), (5.0, 7.0, 10.0))
                self.assertEqual(tuple(v + 1.0), (2.0, 3.0, 5.0))

                # Scalars must match the type of the components, as for any built-in.
                self.assertEqual(tuple(v * 2.0), (2.0, 4.0, 8.0))
                with self.assertRaisesRegex(RuntimeError, r"^Couldn't find a function 'mul' compatible"):
                    v * 2

                self.assertEqual(tuple(2.0 * v), (2.0, 4.0, 8.0))
                with self.assertRaisesRegex(RuntimeError, r"^Couldn't find a function 'mul' compatible"):
                    2 * v

    def test_operator_applies_per_component(self):
        """Apply a unary operator to each component when no built-in takes the whole value."""
        t = wp.transformf((1.0, 2.0, 3.0), (0.0, 0.0, 0.5, 0.25))

        for call in ("first", "second"):
            with self.subTest(call=call):
                self.assertEqual(tuple(-t), (-1.0, -2.0, -3.0, 0.0, 0.0, -0.5, -0.25))
                self.assertEqual(tuple(+t), (1.0, 2.0, 3.0, 0.0, 0.0, 0.5, 0.25))

    def test_tile_random_invalid_range_rejected(self):
        """Reject tile random ranges that are empty after native conversion."""
        cases = (
            (
                "tile_randi",
                tile_randi_dispatch_func,
                wp.int32,
                (
                    (1, 1, "max.*greater than.*min"),
                    (2, 1, "max.*greater than.*min"),
                    (2147483647, 2147483648, "int32"),
                ),
            ),
            (
                "tile_randf",
                tile_randf_dispatch_func,
                wp.float32,
                (
                    (1.0, 1.0, "max.*greater than.*min"),
                    (2.0, 1.0, "max.*greater than.*min"),
                    (1.00000001, 1.00000002, "max.*greater than.*min"),
                ),
            ),
        )

        for name, dispatch_func, dtype, bounds in cases:
            for min_value, max_value, message in bounds:
                with self.subTest(name=name, min=min_value, max=max_value):
                    arg_values = {
                        "shape": (2, 2),
                        "rng": Var(None, wp.uint32, constant=0),
                        "min": Var(None, dtype, constant=min_value),
                        "max": Var(None, dtype, constant=max_value),
                        "storage": "register",
                    }
                    with self.assertRaisesRegex(ValueError, rf"{name}.*{message}"):
                        dispatch_func(None, None, arg_values)

    def test_tile_full_mismatched_composite_rejected(self):
        """Reject a composite fill value whose type differs from ``dtype``."""
        with self.assertRaisesRegex(TypeError, r"tile_full.*vec3h.*vec3f"):
            tile_full_value_func(
                {"value": wp.vec3h},
                {
                    "shape": (2,),
                    "value": None,
                    "dtype": wp.vec3f,
                    "storage": "register",
                },
            )

    def test_int_arg_overflow(self):
        value = -1234567890123456789

        self.assertEqual(wp.invert(wp.int8(value)), 20)
        self.assertEqual(wp.invert(wp.int16(value)), -32492)
        self.assertEqual(wp.invert(wp.int32(value)), 2112454932)
        self.assertEqual(wp.invert(wp.int64(value)), 1234567890123456788)

        self.assertEqual(wp.invert(wp.uint8(value)), 20)
        self.assertEqual(wp.invert(wp.uint16(value)), 33044)
        self.assertEqual(wp.invert(wp.uint32(value)), 2112454932)
        self.assertEqual(wp.invert(wp.uint64(value)), 1234567890123456788)

        self.assertEqual(wp.invert(value), wp.invert(wp.int32(value)))

    def test_float_arg_precision(self):
        value = 1.23
        expected = 0.94248880193169748409

        result = wp.sin(wp.float64(value))
        self.assertIsInstance(result, wp.float64)
        self.assertAlmostEqual(float(result), expected, places=12)

        result = wp.sin(wp.float32(value))
        self.assertIsInstance(result, float)
        self.assertNotAlmostEqual(result, expected, places=12)
        self.assertAlmostEqual(result, expected, places=5)

        result = wp.sin(wp.float16(value))
        self.assertIsInstance(result, wp.float16)
        self.assertNotAlmostEqual(float(result), expected, places=5)
        self.assertAlmostEqual(float(result), expected, places=1)

        self.assertEqual(wp.sin(value), wp.sin(wp.float32(value)))

    def test_legacy_scalar_return_types(self):
        old_setting = wp.config.legacy_scalar_return_types

        try:
            wp.config.legacy_scalar_return_types = True

            self.assertIsInstance(wp.sin(wp.float16(1.23)), float)
            self.assertIsInstance(wp.sin(wp.float64(1.23)), float)
            self.assertIsInstance(wp.invert(wp.int16(-123)), int)
        finally:
            wp.config.legacy_scalar_return_types = old_setting

    def test_int_int_args_overflow(self):
        value = -1234567890

        self.assertEqual(wp.mul(wp.int8(value), wp.int8(value)), 68)
        self.assertEqual(wp.mul(wp.int16(value), wp.int16(value)), -3004)
        self.assertEqual(wp.mul(wp.int32(value), wp.int32(value)), 304084036)
        self.assertEqual(wp.mul(wp.int64(value), wp.int64(value)), 1524157875019052100)

        self.assertEqual(wp.mul(wp.uint8(value), wp.uint8(value)), 68)
        self.assertEqual(wp.mul(wp.uint16(value), wp.uint16(value)), 62532)
        self.assertEqual(wp.mul(wp.uint32(value), wp.uint32(value)), 304084036)
        self.assertEqual(wp.mul(wp.uint64(value), wp.uint64(value)), 1524157875019052100)

        self.assertEqual(wp.mul(value, value), wp.mul(wp.int32(value), wp.int32(value)))

    def test_mat22_arg_precision(self):
        values = (1.23, 2.34, 3.45, 4.56)
        expected = 5.78999999999999914735

        result = wp.trace(wp.mat22d(*values))
        self.assertIsInstance(result, wp.float64)
        self.assertAlmostEqual(float(result), expected, places=12)

        result = wp.trace(wp.mat22f(*values))
        self.assertIsInstance(result, float)
        self.assertNotAlmostEqual(result, expected, places=12)
        self.assertAlmostEqual(result, expected, places=5)

        result = wp.trace(wp.mat22h(*values))
        self.assertIsInstance(result, wp.float16)
        self.assertNotAlmostEqual(float(result), expected, places=5)
        self.assertAlmostEqual(float(result), expected, places=1)

    def test_mat33_arg_precision(self):
        values = (1.23, 2.34, 3.45, 4.56, 5.67, 6.78, 7.89, 8.90, 9.01)
        expected = 15.91000000000000014211

        result = wp.trace(wp.mat33d(*values))
        self.assertIsInstance(result, wp.float64)
        self.assertAlmostEqual(float(result), expected, places=12)

        result = wp.trace(wp.mat33f(*values))
        self.assertIsInstance(result, float)
        self.assertNotAlmostEqual(result, expected, places=12)
        self.assertAlmostEqual(result, expected, places=5)

        result = wp.trace(wp.mat33h(*values))
        self.assertIsInstance(result, wp.float16)
        self.assertNotAlmostEqual(float(result), expected, places=5)
        self.assertAlmostEqual(float(result), expected, places=1)

    def test_mat44_arg_precision(self):
        values = (1.23, 2.34, 3.45, 4.56, 5.67, 6.78, 7.89, 8.90, 9.01, 10.12, 11.23, 12.34, 13.45, 14.56, 15.67, 16.78)
        expected = 36.02000000000000312639

        result = wp.trace(wp.mat44d(*values))
        self.assertIsInstance(result, wp.float64)
        self.assertAlmostEqual(float(result), expected, places=12)

        result = wp.trace(wp.mat44f(*values))
        self.assertIsInstance(result, float)
        self.assertNotAlmostEqual(result, expected, places=12)
        self.assertAlmostEqual(result, expected, places=5)

        result = wp.trace(wp.mat44h(*values))
        self.assertIsInstance(result, wp.float16)
        self.assertNotAlmostEqual(float(result), expected, places=5)
        self.assertAlmostEqual(float(result), expected, places=1)

    def test_mat22_mat22_args_precision(self):
        a_values = (0.12, 1.23, 0.12, 1.23)
        b_values = (1.23, 0.12, 1.23, 0.12)
        expected = 0.59039999999999992486

        result = wp.ddot(wp.mat22d(*a_values), wp.mat22d(*b_values))
        self.assertIsInstance(result, wp.float64)
        self.assertAlmostEqual(float(result), expected, places=12)

        result = wp.ddot(wp.mat22f(*a_values), wp.mat22f(*b_values))
        self.assertIsInstance(result, float)
        self.assertNotAlmostEqual(result, expected, places=12)
        self.assertAlmostEqual(result, expected, places=5)

        result = wp.ddot(wp.mat22h(*a_values), wp.mat22h(*b_values))
        self.assertIsInstance(result, wp.float16)
        self.assertNotAlmostEqual(float(result), expected, places=5)
        self.assertAlmostEqual(float(result), expected, places=1)

    def test_mat33_mat33_args_precision(self):
        a_values = (0.12, 1.23, 2.34, 0.12, 1.23, 2.34, 0.12, 1.23, 2.34)
        b_values = (2.34, 1.23, 0.12, 2.34, 1.23, 0.12, 2.34, 1.23, 0.12)
        expected = 6.22350000000000047606

        result = wp.ddot(wp.mat33d(*a_values), wp.mat33d(*b_values))
        self.assertIsInstance(result, wp.float64)
        self.assertAlmostEqual(float(result), expected, places=12)

        result = wp.ddot(wp.mat33f(*a_values), wp.mat33f(*b_values))
        self.assertIsInstance(result, float)
        self.assertNotAlmostEqual(result, expected, places=12)
        self.assertAlmostEqual(result, expected, places=5)

        result = wp.ddot(wp.mat33h(*a_values), wp.mat33h(*b_values))
        self.assertIsInstance(result, wp.float16)
        self.assertNotAlmostEqual(float(result), expected, places=5)
        self.assertAlmostEqual(float(result), expected, places=1)

    def test_mat44_mat44_args(self):
        a_values = (0.12, 1.23, 2.34, 3.45, 0.12, 1.23, 2.34, 3.45, 0.12, 1.23, 2.34, 3.45, 0.12, 1.23, 2.34, 3.45)
        b_values = (3.45, 2.34, 1.23, 0.12, 3.45, 2.34, 1.23, 0.12, 3.45, 2.34, 1.23, 0.12, 3.45, 2.34, 1.23, 0.12)
        expected = 26.33760000000000189857

        result = wp.ddot(wp.mat44d(*a_values), wp.mat44d(*b_values))
        self.assertIsInstance(result, wp.float64)
        self.assertAlmostEqual(float(result), expected, places=12)

        result = wp.ddot(wp.mat44f(*a_values), wp.mat44f(*b_values))
        self.assertIsInstance(result, float)
        self.assertNotAlmostEqual(result, expected, places=12)
        self.assertAlmostEqual(result, expected, places=5)

        result = wp.ddot(wp.mat44h(*a_values), wp.mat44h(*b_values))
        self.assertIsInstance(result, wp.float16)
        self.assertNotAlmostEqual(float(result), expected, places=5)
        self.assertAlmostEqual(float(result), expected, places=1)

    def test_mat22_float_args_precision(self):
        a_values = (1.23, 2.34, 3.45, 4.56)
        b_value = 0.12
        expected_00 = 0.14759999999999998122
        expected_01 = 0.28079999999999999405
        expected_10 = 0.41399999999999997913
        expected_11 = 0.54719999999999990870

        result = wp.mul(wp.mat22d(*a_values), wp.float64(b_value))
        self.assertAlmostEqual(float(result[0][0]), expected_00, places=12)
        self.assertAlmostEqual(float(result[0][1]), expected_01, places=12)
        self.assertAlmostEqual(float(result[1][0]), expected_10, places=12)
        self.assertAlmostEqual(float(result[1][1]), expected_11, places=12)

        result = wp.mul(wp.mat22f(*a_values), wp.float32(b_value))
        self.assertNotAlmostEqual(result[0][0], expected_00, places=12)
        self.assertNotAlmostEqual(result[0][1], expected_01, places=12)
        self.assertNotAlmostEqual(result[1][0], expected_10, places=12)
        self.assertNotAlmostEqual(result[1][1], expected_11, places=12)
        self.assertAlmostEqual(result[0][0], expected_00, places=5)
        self.assertAlmostEqual(result[0][1], expected_01, places=5)
        self.assertAlmostEqual(result[1][0], expected_10, places=5)
        self.assertAlmostEqual(result[1][1], expected_11, places=5)

        result = wp.mul(wp.mat22h(*a_values), wp.float16(b_value))
        self.assertNotAlmostEqual(float(result[0][0]), expected_00, places=5)
        self.assertNotAlmostEqual(float(result[0][1]), expected_01, places=5)
        self.assertNotAlmostEqual(float(result[1][0]), expected_10, places=5)
        self.assertNotAlmostEqual(float(result[1][1]), expected_11, places=5)
        self.assertAlmostEqual(float(result[0][0]), expected_00, places=1)
        self.assertAlmostEqual(float(result[0][1]), expected_01, places=1)
        self.assertAlmostEqual(float(result[1][0]), expected_10, places=1)
        self.assertAlmostEqual(float(result[1][1]), expected_11, places=1)

    def test_mat33_float_args_precision(self):
        a_values = (1.23, 2.34, 3.45, 4.56, 5.67, 6.78, 7.89, 8.90, 9.01)
        b_value = 0.12
        expected_00 = 0.14759999999999998122
        expected_01 = 0.28079999999999999405
        expected_02 = 0.41399999999999997913
        expected_10 = 0.54719999999999990870
        expected_11 = 0.68040000000000000480
        expected_12 = 0.81359999999999998987
        expected_20 = 0.94679999999999997495
        expected_21 = 1.06800000000000006040
        expected_22 = 1.08119999999999993889

        result = wp.mul(wp.mat33d(*a_values), wp.float64(b_value))
        self.assertAlmostEqual(float(result[0][0]), expected_00, places=12)
        self.assertAlmostEqual(float(result[0][1]), expected_01, places=12)
        self.assertAlmostEqual(float(result[0][2]), expected_02, places=12)
        self.assertAlmostEqual(float(result[1][0]), expected_10, places=12)
        self.assertAlmostEqual(float(result[1][1]), expected_11, places=12)
        self.assertAlmostEqual(float(result[1][2]), expected_12, places=12)
        self.assertAlmostEqual(float(result[2][0]), expected_20, places=12)
        self.assertAlmostEqual(float(result[2][1]), expected_21, places=12)
        self.assertAlmostEqual(float(result[2][2]), expected_22, places=12)

        result = wp.mul(wp.mat33f(*a_values), wp.float32(b_value))
        self.assertNotAlmostEqual(result[0][0], expected_00, places=12)
        self.assertNotAlmostEqual(result[0][1], expected_01, places=12)
        self.assertNotAlmostEqual(result[0][2], expected_02, places=12)
        self.assertNotAlmostEqual(result[1][0], expected_10, places=12)
        self.assertNotAlmostEqual(result[1][1], expected_11, places=12)
        self.assertNotAlmostEqual(result[1][2], expected_12, places=12)
        self.assertNotAlmostEqual(result[2][0], expected_20, places=12)
        self.assertNotAlmostEqual(result[2][1], expected_21, places=12)
        self.assertNotAlmostEqual(result[2][2], expected_22, places=12)
        self.assertAlmostEqual(result[0][0], expected_00, places=5)
        self.assertAlmostEqual(result[0][1], expected_01, places=5)
        self.assertAlmostEqual(result[0][2], expected_02, places=5)
        self.assertAlmostEqual(result[1][0], expected_10, places=5)
        self.assertAlmostEqual(result[1][1], expected_11, places=5)
        self.assertAlmostEqual(result[1][2], expected_12, places=5)
        self.assertAlmostEqual(result[2][0], expected_20, places=5)
        self.assertAlmostEqual(result[2][1], expected_21, places=5)
        self.assertAlmostEqual(result[2][2], expected_22, places=5)

        result = wp.mul(wp.mat33h(*a_values), wp.float16(b_value))
        self.assertNotAlmostEqual(float(result[0][0]), expected_00, places=5)
        self.assertNotAlmostEqual(float(result[0][1]), expected_01, places=5)
        self.assertNotAlmostEqual(float(result[0][2]), expected_02, places=5)
        self.assertNotAlmostEqual(float(result[1][0]), expected_10, places=5)
        self.assertNotAlmostEqual(float(result[1][1]), expected_11, places=5)
        self.assertNotAlmostEqual(float(result[1][2]), expected_12, places=5)
        self.assertNotAlmostEqual(float(result[2][0]), expected_20, places=5)
        self.assertNotAlmostEqual(float(result[2][1]), expected_21, places=5)
        self.assertNotAlmostEqual(float(result[2][2]), expected_22, places=5)
        self.assertAlmostEqual(float(result[0][0]), expected_00, places=1)
        self.assertAlmostEqual(float(result[0][1]), expected_01, places=1)
        self.assertAlmostEqual(float(result[0][2]), expected_02, places=1)
        self.assertAlmostEqual(float(result[1][0]), expected_10, places=1)
        self.assertAlmostEqual(float(result[1][1]), expected_11, places=1)
        self.assertAlmostEqual(float(result[1][2]), expected_12, places=1)
        self.assertAlmostEqual(float(result[2][0]), expected_20, places=1)
        self.assertAlmostEqual(float(result[2][1]), expected_21, places=1)
        self.assertAlmostEqual(float(result[2][2]), expected_22, places=1)

    def test_mat44_float_args_precision(self):
        a_values = (
            1.23,
            2.34,
            3.45,
            4.56,
            5.67,
            6.78,
            7.89,
            8.90,
            9.01,
            10.12,
            11.23,
            12.34,
            13.45,
            14.56,
            15.67,
            16.78,
        )
        b_value = 0.12
        expected_00 = 0.14759999999999998122
        expected_01 = 0.28079999999999999405
        expected_02 = 0.41399999999999997913
        expected_03 = 0.54719999999999990870
        expected_10 = 0.68040000000000000480
        expected_11 = 0.81359999999999998987
        expected_12 = 0.94679999999999997495
        expected_13 = 1.06800000000000006040
        expected_20 = 1.08119999999999993889
        expected_21 = 1.21439999999999992397
        expected_22 = 1.34759999999999990905
        expected_23 = 1.48079999999999989413
        expected_30 = 1.61399999999999987921
        expected_31 = 1.74720000000000008633
        expected_32 = 1.88039999999999984936
        expected_33 = 2.01360000000000027853

        result = wp.mul(wp.mat44d(*a_values), wp.float64(b_value))
        self.assertAlmostEqual(float(result[0][0]), expected_00, places=12)
        self.assertAlmostEqual(float(result[0][1]), expected_01, places=12)
        self.assertAlmostEqual(float(result[0][2]), expected_02, places=12)
        self.assertAlmostEqual(float(result[0][3]), expected_03, places=12)
        self.assertAlmostEqual(float(result[1][0]), expected_10, places=12)
        self.assertAlmostEqual(float(result[1][1]), expected_11, places=12)
        self.assertAlmostEqual(float(result[1][2]), expected_12, places=12)
        self.assertAlmostEqual(float(result[1][3]), expected_13, places=12)
        self.assertAlmostEqual(float(result[2][0]), expected_20, places=12)
        self.assertAlmostEqual(float(result[2][1]), expected_21, places=12)
        self.assertAlmostEqual(float(result[2][2]), expected_22, places=12)
        self.assertAlmostEqual(float(result[2][3]), expected_23, places=12)
        self.assertAlmostEqual(float(result[3][0]), expected_30, places=12)
        self.assertAlmostEqual(float(result[3][1]), expected_31, places=12)
        self.assertAlmostEqual(float(result[3][2]), expected_32, places=12)
        self.assertAlmostEqual(float(result[3][3]), expected_33, places=12)

        result = wp.mul(wp.mat44f(*a_values), wp.float32(b_value))
        self.assertNotAlmostEqual(result[0][0], expected_00, places=12)
        self.assertNotAlmostEqual(result[0][1], expected_01, places=12)
        self.assertNotAlmostEqual(result[0][2], expected_02, places=12)
        self.assertNotAlmostEqual(result[0][3], expected_03, places=12)
        self.assertNotAlmostEqual(result[1][0], expected_10, places=12)
        self.assertNotAlmostEqual(result[1][1], expected_11, places=12)
        self.assertNotAlmostEqual(result[1][2], expected_12, places=12)
        self.assertNotAlmostEqual(result[1][3], expected_13, places=12)
        self.assertNotAlmostEqual(result[2][0], expected_20, places=12)
        self.assertNotAlmostEqual(result[2][1], expected_21, places=12)
        self.assertNotAlmostEqual(result[2][2], expected_22, places=12)
        self.assertNotAlmostEqual(result[2][3], expected_23, places=12)
        self.assertNotAlmostEqual(result[3][0], expected_30, places=12)
        self.assertNotAlmostEqual(result[3][1], expected_31, places=12)
        self.assertNotAlmostEqual(result[3][2], expected_32, places=12)
        self.assertNotAlmostEqual(result[3][3], expected_33, places=12)
        self.assertAlmostEqual(result[0][0], expected_00, places=5)
        self.assertAlmostEqual(result[0][1], expected_01, places=5)
        self.assertAlmostEqual(result[0][2], expected_02, places=5)
        self.assertAlmostEqual(result[0][3], expected_03, places=5)
        self.assertAlmostEqual(result[1][0], expected_10, places=5)
        self.assertAlmostEqual(result[1][1], expected_11, places=5)
        self.assertAlmostEqual(result[1][2], expected_12, places=5)
        self.assertAlmostEqual(result[1][3], expected_13, places=5)
        self.assertAlmostEqual(result[2][0], expected_20, places=5)
        self.assertAlmostEqual(result[2][1], expected_21, places=5)
        self.assertAlmostEqual(result[2][2], expected_22, places=5)
        self.assertAlmostEqual(result[2][3], expected_23, places=5)
        self.assertAlmostEqual(result[3][0], expected_30, places=5)
        self.assertAlmostEqual(result[3][1], expected_31, places=5)
        self.assertAlmostEqual(result[3][2], expected_32, places=5)
        self.assertAlmostEqual(result[3][3], expected_33, places=5)

        result = wp.mul(wp.mat44h(*a_values), wp.float16(b_value))
        self.assertNotAlmostEqual(float(result[0][0]), expected_00, places=5)
        self.assertNotAlmostEqual(float(result[0][1]), expected_01, places=5)
        self.assertNotAlmostEqual(float(result[0][2]), expected_02, places=5)
        self.assertNotAlmostEqual(float(result[0][3]), expected_03, places=5)
        self.assertNotAlmostEqual(float(result[1][0]), expected_10, places=5)
        self.assertNotAlmostEqual(float(result[1][1]), expected_11, places=5)
        self.assertNotAlmostEqual(float(result[1][2]), expected_12, places=5)
        self.assertNotAlmostEqual(float(result[1][3]), expected_13, places=5)
        self.assertNotAlmostEqual(float(result[2][0]), expected_20, places=5)
        self.assertNotAlmostEqual(float(result[2][1]), expected_21, places=5)
        self.assertNotAlmostEqual(float(result[2][2]), expected_22, places=5)
        self.assertNotAlmostEqual(float(result[2][3]), expected_23, places=5)
        self.assertNotAlmostEqual(float(result[3][0]), expected_30, places=5)
        self.assertNotAlmostEqual(float(result[3][1]), expected_31, places=5)
        self.assertNotAlmostEqual(float(result[3][2]), expected_32, places=5)
        self.assertNotAlmostEqual(float(result[3][3]), expected_33, places=5)
        self.assertAlmostEqual(float(result[0][0]), expected_00, places=1)
        self.assertAlmostEqual(float(result[0][1]), expected_01, places=1)
        self.assertAlmostEqual(float(result[0][2]), expected_02, places=1)
        self.assertAlmostEqual(float(result[0][3]), expected_03, places=1)
        self.assertAlmostEqual(float(result[1][0]), expected_10, places=1)
        self.assertAlmostEqual(float(result[1][1]), expected_11, places=1)
        self.assertAlmostEqual(float(result[1][2]), expected_12, places=1)
        self.assertAlmostEqual(float(result[1][3]), expected_13, places=1)
        self.assertAlmostEqual(float(result[2][0]), expected_20, places=1)
        self.assertAlmostEqual(float(result[2][1]), expected_21, places=1)
        self.assertAlmostEqual(float(result[2][2]), expected_22, places=1)
        self.assertAlmostEqual(float(result[2][3]), expected_23, places=1)
        self.assertAlmostEqual(float(result[3][0]), expected_30, places=1)
        self.assertAlmostEqual(float(result[3][1]), expected_31, places=1)
        self.assertAlmostEqual(float(result[3][2]), expected_32, places=1)
        self.assertAlmostEqual(float(result[3][3]), expected_33, places=1)

    def test_vec2_arg_precision(self):
        values = (1.23, 2.34)
        expected = 2.64357712200722438922

        result = wp.length(wp.vec2d(*values))
        self.assertIsInstance(result, wp.float64)
        self.assertAlmostEqual(float(result), expected, places=12)

        result = wp.length(wp.vec2f(*values))
        self.assertIsInstance(result, float)
        self.assertNotAlmostEqual(result, expected, places=12)
        self.assertAlmostEqual(result, expected, places=5)

        result = wp.length(wp.vec2h(*values))
        self.assertIsInstance(result, wp.float16)
        self.assertNotAlmostEqual(float(result), expected, places=5)
        self.assertAlmostEqual(float(result), expected, places=1)

    def test_vec2_arg_overflow(self):
        values = (-1234567890, -1234567890)

        self.assertEqual(wp.length_sq(wp.vec2b(*values)), -120)
        self.assertEqual(wp.length_sq(wp.vec2s(*values)), -6008)
        self.assertEqual(wp.length_sq(wp.vec2i(*values)), 608168072)
        self.assertEqual(wp.length_sq(wp.vec2l(*values)), 3048315750038104200)

        self.assertEqual(wp.length_sq(wp.vec2ub(*values)), 136)
        self.assertEqual(wp.length_sq(wp.vec2us(*values)), 59528)
        self.assertEqual(wp.length_sq(wp.vec2ui(*values)), 608168072)
        self.assertEqual(wp.length_sq(wp.vec2ul(*values)), 3048315750038104200)

    def test_vec3_arg_precision(self):
        values = (1.23, 2.34, 3.45)
        expected = 4.34637780226247727455

        result = wp.length(wp.vec3d(*values))
        self.assertIsInstance(result, wp.float64)
        self.assertAlmostEqual(float(result), expected, places=12)

        result = wp.length(wp.vec3f(*values))
        self.assertIsInstance(result, float)
        self.assertNotAlmostEqual(result, expected, places=12)
        self.assertAlmostEqual(result, expected, places=5)

        result = wp.length(wp.vec3h(*values))
        self.assertIsInstance(result, wp.float16)
        self.assertNotAlmostEqual(float(result), expected, places=5)
        self.assertAlmostEqual(float(result), expected, places=1)

    def test_vec3_arg_overflow(self):
        values = (-1234567890, -1234567890, -1234567890)

        self.assertEqual(wp.length_sq(wp.vec3b(*values)), -52)
        self.assertEqual(wp.length_sq(wp.vec3s(*values)), -9012)
        self.assertEqual(wp.length_sq(wp.vec3i(*values)), 912252108)
        self.assertEqual(wp.length_sq(wp.vec3l(*values)), 4572473625057156300)

        self.assertEqual(wp.length_sq(wp.vec3ub(*values)), 204)
        self.assertEqual(wp.length_sq(wp.vec3us(*values)), 56524)
        self.assertEqual(wp.length_sq(wp.vec3ui(*values)), 912252108)
        self.assertEqual(wp.length_sq(wp.vec3ul(*values)), 4572473625057156300)

    def test_vec4_arg_precision(self):
        values = (1.23, 2.34, 3.45, 4.56)
        expected = 6.29957141399317777086

        result = wp.length(wp.vec4d(*values))
        self.assertIsInstance(result, wp.float64)
        self.assertAlmostEqual(float(result), expected, places=12)

        result = wp.length(wp.vec4f(*values))
        self.assertIsInstance(result, float)
        self.assertNotAlmostEqual(result, expected, places=12)
        self.assertAlmostEqual(result, expected, places=5)

        result = wp.length(wp.vec4h(*values))
        self.assertIsInstance(result, wp.float16)
        self.assertNotAlmostEqual(float(result), expected, places=5)
        self.assertAlmostEqual(float(result), expected, places=1)

    def test_vec4_arg_overflow(self):
        values = (-1234567890, -1234567890, -1234567890, -1234567890)

        self.assertEqual(wp.length_sq(wp.vec4b(*values)), 16)
        self.assertEqual(wp.length_sq(wp.vec4s(*values)), -12016)
        self.assertEqual(wp.length_sq(wp.vec4i(*values)), 1216336144)
        self.assertEqual(wp.length_sq(wp.vec4l(*values)), 6096631500076208400)

        self.assertEqual(wp.length_sq(wp.vec4ub(*values)), 16)
        self.assertEqual(wp.length_sq(wp.vec4us(*values)), 53520)
        self.assertEqual(wp.length_sq(wp.vec4ui(*values)), 1216336144)
        self.assertEqual(wp.length_sq(wp.vec4ul(*values)), 6096631500076208400)

    def test_vec2_vec2_args_precision(self):
        a_values = (1.23, 2.34)
        b_values = (3.45, 4.56)
        expected = 14.91389999999999815827

        result = wp.dot(wp.vec2d(*a_values), wp.vec2d(*b_values))
        self.assertIsInstance(result, wp.float64)
        self.assertAlmostEqual(float(result), expected, places=12)

        result = wp.dot(wp.vec2f(*a_values), wp.vec2f(*b_values))
        self.assertIsInstance(result, float)
        self.assertNotAlmostEqual(result, expected, places=12)
        self.assertAlmostEqual(result, expected, places=5)

        result = wp.dot(wp.vec2h(*a_values), wp.vec2h(*b_values))
        self.assertIsInstance(result, wp.float16)
        self.assertNotAlmostEqual(float(result), expected, places=5)
        self.assertAlmostEqual(float(result), expected, places=1)

    def test_vec2_vec2_args_overflow(self):
        values = (-1234567890, -1234567890)

        self.assertEqual(wp.dot(wp.vec2b(*values), wp.vec2b(*values)), -120)
        self.assertEqual(wp.dot(wp.vec2s(*values), wp.vec2s(*values)), -6008)
        self.assertEqual(wp.dot(wp.vec2i(*values), wp.vec2i(*values)), 608168072)
        self.assertEqual(wp.dot(wp.vec2l(*values), wp.vec2l(*values)), 3048315750038104200)

        self.assertEqual(wp.dot(wp.vec2ub(*values), wp.vec2ub(*values)), 136)
        self.assertEqual(wp.dot(wp.vec2us(*values), wp.vec2us(*values)), 59528)
        self.assertEqual(wp.dot(wp.vec2ui(*values), wp.vec2ui(*values)), 608168072)
        self.assertEqual(wp.dot(wp.vec2ul(*values), wp.vec2ul(*values)), 3048315750038104200)

    def test_vec3_vec3_args_precision(self):
        a_values = (1.23, 2.34, 3.45)
        b_values = (4.56, 5.67, 6.78)
        expected = 42.26760000000000161435

        result = wp.dot(wp.vec3d(*a_values), wp.vec3d(*b_values))
        self.assertIsInstance(result, wp.float64)
        self.assertAlmostEqual(float(result), expected, places=12)

        result = wp.dot(wp.vec3f(*a_values), wp.vec3f(*b_values))
        self.assertIsInstance(result, float)
        self.assertNotAlmostEqual(result, expected, places=12)
        self.assertAlmostEqual(result, expected, places=5)

        result = wp.dot(wp.vec3h(*a_values), wp.vec3h(*b_values))
        self.assertIsInstance(result, wp.float16)
        self.assertNotAlmostEqual(float(result), expected, places=5)
        self.assertAlmostEqual(float(result), expected, places=1)

    def test_vec3_vec3_args_overflow(self):
        values = (-1234567890, -1234567890, -1234567890)

        self.assertEqual(wp.dot(wp.vec3b(*values), wp.vec3b(*values)), -52)
        self.assertEqual(wp.dot(wp.vec3s(*values), wp.vec3s(*values)), -9012)
        self.assertEqual(wp.dot(wp.vec3i(*values), wp.vec3i(*values)), 912252108)
        self.assertEqual(wp.dot(wp.vec3l(*values), wp.vec3l(*values)), 4572473625057156300)

        self.assertEqual(wp.dot(wp.vec3ub(*values), wp.vec3ub(*values)), 204)
        self.assertEqual(wp.dot(wp.vec3us(*values), wp.vec3us(*values)), 56524)
        self.assertEqual(wp.dot(wp.vec3ui(*values), wp.vec3ui(*values)), 912252108)
        self.assertEqual(wp.dot(wp.vec3ul(*values), wp.vec3ul(*values)), 4572473625057156300)

    def test_vec4_vec4_args_precision(self):
        a_values = (1.23, 2.34, 3.45, 4.56)
        b_values = (5.67, 6.78, 7.89, 8.90)
        expected = 90.64379999999999881766

        result = wp.dot(wp.vec4d(*a_values), wp.vec4d(*b_values))
        self.assertIsInstance(result, wp.float64)
        self.assertAlmostEqual(float(result), expected, places=12)

        result = wp.dot(wp.vec4f(*a_values), wp.vec4f(*b_values))
        self.assertIsInstance(result, float)
        self.assertNotAlmostEqual(result, expected, places=12)
        self.assertAlmostEqual(result, expected, places=5)

        result = wp.dot(wp.vec4h(*a_values), wp.vec4h(*b_values))
        self.assertIsInstance(result, wp.float16)
        self.assertNotAlmostEqual(float(result), expected, places=5)
        self.assertAlmostEqual(float(result), expected, places=1)

    def test_vec4_vec4_args_overflow(self):
        values = (-1234567890, -1234567890, -1234567890, -1234567890)

        self.assertEqual(wp.dot(wp.vec4b(*values), wp.vec4b(*values)), 16)
        self.assertEqual(wp.dot(wp.vec4s(*values), wp.vec4s(*values)), -12016)
        self.assertEqual(wp.dot(wp.vec4i(*values), wp.vec4i(*values)), 1216336144)
        self.assertEqual(wp.dot(wp.vec4l(*values), wp.vec4l(*values)), 6096631500076208400)

        self.assertEqual(wp.dot(wp.vec4ub(*values), wp.vec4ub(*values)), 16)
        self.assertEqual(wp.dot(wp.vec4us(*values), wp.vec4us(*values)), 53520)
        self.assertEqual(wp.dot(wp.vec4ui(*values), wp.vec4ui(*values)), 1216336144)
        self.assertEqual(wp.dot(wp.vec4ul(*values), wp.vec4ul(*values)), 6096631500076208400)

    def test_vec2_float_args_precision(self):
        a_values = (1.23, 2.34)
        b_value = 3.45
        expected_x = 4.24350000000000004974
        expected_y = 8.07300000000000039790

        result = wp.mul(wp.vec2d(*a_values), wp.float64(b_value))
        self.assertAlmostEqual(float(result[0]), expected_x, places=12)
        self.assertAlmostEqual(float(result[1]), expected_y, places=12)

        result = wp.mul(wp.vec2f(*a_values), wp.float32(b_value))
        self.assertNotAlmostEqual(result[0], expected_x, places=12)
        self.assertNotAlmostEqual(result[1], expected_y, places=12)
        self.assertAlmostEqual(result[0], expected_x, places=5)
        self.assertAlmostEqual(result[1], expected_y, places=5)

        result = wp.mul(wp.vec2h(*a_values), wp.float16(b_value))
        self.assertNotAlmostEqual(float(result[0]), expected_x, places=5)
        self.assertNotAlmostEqual(float(result[1]), expected_y, places=5)
        self.assertAlmostEqual(float(result[0]), expected_x, places=1)
        self.assertAlmostEqual(float(result[1]), expected_y, places=1)

    def test_vec3_float_args_precision(self):
        a_values = (1.23, 2.34, 3.45)
        b_value = 4.56
        expected_x = 5.60879999999999956373
        expected_y = 10.67039999999999899671
        expected_z = 15.73199999999999931788

        result = wp.mul(wp.vec3d(*a_values), wp.float64(b_value))
        self.assertAlmostEqual(float(result[0]), expected_x, places=12)
        self.assertAlmostEqual(float(result[1]), expected_y, places=12)
        self.assertAlmostEqual(float(result[2]), expected_z, places=12)

        result = wp.mul(wp.vec3f(*a_values), wp.float32(b_value))
        self.assertNotAlmostEqual(result[0], expected_x, places=12)
        self.assertNotAlmostEqual(result[1], expected_y, places=12)
        self.assertNotAlmostEqual(result[2], expected_z, places=12)
        self.assertAlmostEqual(result[0], expected_x, places=5)
        self.assertAlmostEqual(result[1], expected_y, places=5)
        self.assertAlmostEqual(result[2], expected_z, places=5)

        result = wp.mul(wp.vec3h(*a_values), wp.float16(b_value))
        self.assertNotAlmostEqual(float(result[0]), expected_x, places=5)
        self.assertNotAlmostEqual(float(result[1]), expected_y, places=5)
        self.assertNotAlmostEqual(float(result[2]), expected_z, places=5)
        self.assertAlmostEqual(float(result[0]), expected_x, places=1)
        self.assertAlmostEqual(float(result[1]), expected_y, places=1)
        self.assertAlmostEqual(float(result[2]), expected_z, places=1)

    def test_vec4_float_args_precision(self):
        a_values = (1.23, 2.34, 3.45, 4.56)
        b_value = 5.67
        expected_x = 6.97409999999999996589
        expected_y = 13.26779999999999937188
        expected_z = 19.56150000000000233058
        expected_w = 25.85519999999999640750

        result = wp.mul(wp.vec4d(*a_values), wp.float64(b_value))
        self.assertAlmostEqual(float(result[0]), expected_x, places=12)
        self.assertAlmostEqual(float(result[1]), expected_y, places=12)
        self.assertAlmostEqual(float(result[2]), expected_z, places=12)
        self.assertAlmostEqual(float(result[3]), expected_w, places=12)

        result = wp.mul(wp.vec4f(*a_values), wp.float32(b_value))
        self.assertNotAlmostEqual(result[0], expected_x, places=12)
        self.assertNotAlmostEqual(result[1], expected_y, places=12)
        self.assertNotAlmostEqual(result[2], expected_z, places=12)
        self.assertNotAlmostEqual(result[3], expected_w, places=12)
        self.assertAlmostEqual(result[0], expected_x, places=5)
        self.assertAlmostEqual(result[1], expected_y, places=5)
        self.assertAlmostEqual(result[2], expected_z, places=5)
        self.assertAlmostEqual(result[3], expected_w, places=5)

        result = wp.mul(wp.vec4h(*a_values), wp.float16(b_value))
        self.assertNotAlmostEqual(float(result[0]), expected_x, places=5)
        self.assertNotAlmostEqual(float(result[1]), expected_y, places=5)
        self.assertNotAlmostEqual(float(result[2]), expected_z, places=5)
        self.assertNotAlmostEqual(float(result[3]), expected_w, places=5)
        self.assertAlmostEqual(float(result[0]), expected_x, places=1)
        self.assertAlmostEqual(float(result[1]), expected_y, places=1)
        self.assertAlmostEqual(float(result[2]), expected_z, places=1)
        self.assertAlmostEqual(float(result[3]), expected_w, places=1)


def test_py_where(test, device):
    """Verify wp.where() is callable at Python scope."""
    test.assertEqual(wp.where(True, 1, 2), 1)
    test.assertEqual(wp.where(False, 1, 2), 2)
    test.assertEqual(wp.where(wp.bool(True), "a", "b"), "a")
    test.assertEqual(wp.where(wp.int32(1), "a", "b"), "a")
    test.assertEqual(wp.where(wp.int32(0), "a", "b"), "b")


add_function_test(
    TestBuiltinsResolution,
    "test_identity_builtins_match_kernel_scope",
    test_identity_builtins_match_kernel_scope,
    devices=get_test_devices(),
)

add_function_test(
    TestBuiltinsResolution,
    "test_py_where",
    test_py_where,
    devices=None,
)

for dtype in wp._src.types.int_types:
    add_function_test(
        TestBuiltinsResolution,
        f"test_int_arg_support_{dtype.__name__}",
        test_int_arg_support,
        dtype=dtype,
    )
    add_function_test(
        TestBuiltinsResolution,
        f"test_int_int_args_support_{dtype.__name__}",
        test_int_int_args_support,
        dtype=dtype,
    )

for dtype in wp._src.types.float_types:
    add_function_test(
        TestBuiltinsResolution,
        f"test_float_arg_support_{dtype.__name__}",
        test_float_arg_support,
        dtype=dtype,
    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
