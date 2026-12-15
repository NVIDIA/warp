# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import gc  # Added for garbage collection tests
import io
import unittest
import warnings
import weakref
from typing import Any, Literal

import numpy as np

import warp as wp
from warp._src import logger as _logger
from warp.fem import Sample as StructFromAnotherModule
from warp.tests.unittest_utils import *


@wp.struct
class Model:
    dt: float
    gravity: wp.vec3
    m: wp.array[float]


@wp.struct
class State:
    x: wp.array[wp.vec3]
    v: wp.array[wp.vec3]


@wp.kernel
def kernel_step(state_in: State, state_out: State, model: Model):
    i = wp.tid()

    state_out.v[i] = state_in.v[i] + model.gravity / model.m[i] * model.dt
    state_out.x[i] = state_in.x[i] + state_out.v[i] * model.dt


@wp.kernel
def kernel_step_with_copy(state_in: State, state_out: State, model: Model):
    i = wp.tid()

    model_rescaled = Model(1.0, model.gravity / model.m[i] * model.dt, model.m)

    state_out_copy = State(state_out.x, state_out.v)
    state_out_copy.v[i] = state_in.v[i] + model_rescaled.gravity
    state_out_copy.x[i] = state_in.x[i] + state_out_copy.v[i] * model.dt


def test_step(test, device):
    rng = np.random.default_rng(123)

    dim = 5

    dt = 0.01
    gravity = np.array([0, 0, -9.81])

    m = np.ones(dim)

    m_model = wp.array(m, dtype=float, device=device)

    model = Model()
    model.m = m_model
    model.dt = dt
    model.gravity = wp.vec3(0, 0, -9.81)

    x = rng.normal(size=(dim, 3))
    v = rng.normal(size=(dim, 3))

    x_expected = x + (v + gravity / m[:, None] * dt) * dt

    x_in = wp.array(x, dtype=wp.vec3, device=device)
    v_in = wp.array(v, dtype=wp.vec3, device=device)

    state_in = State()
    state_in.x = x_in
    state_in.v = v_in

    state_out = State()
    state_out.x = wp.empty_like(x_in)
    state_out.v = wp.empty_like(v_in)

    for step_kernel in [kernel_step, kernel_step_with_copy]:
        with CheckOutput(test):
            wp.launch(step_kernel, dim=dim, inputs=[state_in, state_out, model], device=device)

        assert_np_equal(state_out.x.numpy(), x_expected, tol=1e-6)


@wp.kernel
def kernel_loss(x: wp.array[wp.vec3], loss: wp.array[float]):
    i = wp.tid()
    wp.atomic_add(loss, 0, x[i][0] * x[i][0] + x[i][1] * x[i][1] + x[i][2] * x[i][2])


def test_step_grad(test, device):
    rng = np.random.default_rng(123)

    dim = 5

    dt = 0.01
    gravity = np.array([0, 0, -9.81])

    m = rng.random(size=dim) + 0.1

    m_model = wp.array(m, dtype=float, device=device, requires_grad=True)

    model = Model()
    model.m = m_model
    model.dt = dt
    model.gravity = wp.vec3(0, 0, -9.81)

    x = rng.normal(size=(dim, 3))
    v = rng.normal(size=(dim, 3))

    x_in = wp.array(x, dtype=wp.vec3, device=device, requires_grad=True)
    v_in = wp.array(v, dtype=wp.vec3, device=device, requires_grad=True)

    state_in = State()
    state_in.x = x_in
    state_in.v = v_in

    state_out = State()
    state_out.x = wp.empty_like(x_in, requires_grad=True)
    state_out.v = wp.empty_like(v_in, requires_grad=True)

    loss = wp.empty(1, dtype=float, device=device, requires_grad=True)

    for step_kernel in [kernel_step, kernel_step_with_copy]:
        tape = wp.Tape()

        with tape:
            wp.launch(step_kernel, dim=dim, inputs=[state_in, state_out, model], device=device)
            wp.launch(kernel_loss, dim=dim, inputs=[state_out.x, loss], device=device)

        tape.backward(loss)

        dl_dx = 2 * state_out.x.numpy()
        dl_dv = dl_dx * dt

        dv_dm = -gravity * dt / m[:, None] ** 2
        dl_dm = (dl_dv * dv_dm).sum(-1)

        assert_np_equal(state_in.x.grad.numpy(), dl_dx, tol=1e-6)
        assert_np_equal(state_in.v.grad.numpy(), dl_dv, tol=1e-6)
        assert_np_equal(model.m.grad.numpy(), dl_dm, tol=1e-6)

        tape.zero()

        assert state_in.x.grad.numpy().sum() == 0.0
        assert state_in.v.grad.numpy().sum() == 0.0
        assert model.m.grad.numpy().sum() == 0.0


@wp.struct
class Empty:
    pass


@wp.kernel
def test_empty(input: Empty):
    tid = wp.tid()


@wp.struct
class Uninitialized:
    data: wp.array[int]


@wp.kernel
def test_uninitialized(input: Uninitialized):
    tid = wp.tid()


@wp.struct
class Baz:
    data: wp.array[int]
    z: wp.vec3


@wp.struct
class Bar:
    baz: Baz
    y: float


@wp.struct
class Foo:
    bar: Bar
    x: int


@wp.kernel
def kernel_nested_struct(foo: Foo):
    tid = wp.tid()
    foo.bar.baz.data[tid] = (
        foo.bar.baz.data[tid] + foo.x + int(foo.bar.y * 100.0) + int(wp.length_sq(foo.bar.baz.z)) + tid * 2
    )


def test_nested_struct(test, device):
    dim = 3

    foo = Foo()
    foo.bar = Bar()
    foo.bar.baz = Baz()
    foo.bar.baz.data = wp.zeros(dim, dtype=int, device=device)
    foo.bar.baz.z = wp.vec3(1, 2, 3)
    foo.bar.y = 1.23
    foo.x = 123

    # verify that struct attributes are instances of their original class
    assert isinstance(foo, Foo.cls)
    assert isinstance(foo.bar, Bar.cls)
    assert isinstance(foo.bar.baz, Baz.cls)

    wp.launch(kernel_nested_struct, dim=dim, inputs=[foo], device=device)

    assert_array_equal(
        foo.bar.baz.data,
        wp.array((260, 262, 264), dtype=int, device=device),
    )


@wp.struct
class MatStruct:
    m: wp.mat44


@wp.kernel
def kernel_nested_mat(out: wp.array[wp.mat44]):
    s = MatStruct()

    s.m[0, 0] = 2.0
    s.m[1, 2] = 3.0
    s.m[2][1] = 5.0

    out[0] = s.m

    out[0][2, 2] = 6.0
    out[0][1][1] = 7.0

    out[0][3, 3] = out[0][0][0]


def test_nested_mat(test, device):
    m = wp.array([wp.mat44()], dtype=wp.mat44, device=device)
    wp.launch(kernel_nested_mat, dim=1, outputs=[m], device=device)

    out = m.numpy()
    assert_np_equal(out[0][0, 0], 2.0)
    assert_np_equal(out[0][1, 2], 3.0)
    assert_np_equal(out[0][2][1], 5.0)
    assert_np_equal(out[0][2, 2], 6.0)
    assert_np_equal(out[0][1][1], 7.0)
    assert_np_equal(out[0][3, 3], 2.0)


def test_assign_view(test, device):
    @wp.kernel(module="unique")
    def kernel_assign_view(out: wp.array2d[wp.mat44]):
        out[0][2, 2] = 6.0

    m = wp.array([[wp.mat44()]], dtype=wp.mat44, device=device)

    with test.assertRaisesRegex(
        wp.WarpCodegenError,
        r"Incorrect number of indices specified for array indexing",
    ):
        wp.launch(kernel_assign_view, dim=[1, 1], outputs=[m], device=device)


def test_struct_attribute_error(test, device):
    @wp.kernel(module="unique")
    def kernel(foo: Foo):
        _ = foo.nonexisting

    with test.assertRaisesRegex(AttributeError, r"`nonexisting` is not an attribute of 'foo' \([\w.]+\.Foo\)$"):
        wp.launch(
            kernel,
            dim=1,
            inputs=[Foo()],
            device=device,
        )


def test_struct_inheritance_error(test, device):
    with test.assertRaisesRegex(RuntimeError, r"Warp structs must be defined as base classes$"):

        @wp.struct
        class Parent:
            x: int

        @wp.struct
        class Child(Parent):
            y: int


@wp.kernel
def test_struct_instantiate(data: wp.array[int]):
    baz = Baz(data, wp.vec3(0.0, 0.0, 26.0))
    bar = Bar(baz, 25.0)
    foo = Foo(bar, 24)

    wp.expect_eq(foo.x, 24)
    wp.expect_eq(foo.bar.y, 25.0)
    wp.expect_eq(foo.bar.baz.z[2], 26.0)
    wp.expect_eq(foo.bar.baz.data[0], 1)


@wp.struct
class MathThings:
    v1: wp.vec3
    v2: wp.vec3
    v3: wp.vec3
    m1: wp.mat22
    m2: wp.mat22
    m3: wp.mat22
    m4: wp.mat22
    m5: wp.mat22
    m6: wp.mat22


@wp.kernel
def check_math_conversions(s: MathThings):
    wp.expect_eq(s.v1, wp.vec3(1.0, 2.0, 3.0))
    wp.expect_eq(s.v2, wp.vec3(10.0, 20.0, 30.0))
    wp.expect_eq(s.v3, wp.vec3(100.0, 200.0, 300.0))
    wp.expect_eq(s.m1, wp.mat22(1.0, 2.0, 3.0, 4.0))
    wp.expect_eq(s.m2, wp.mat22(10.0, 20.0, 30.0, 40.0))
    wp.expect_eq(s.m3, wp.mat22(100.0, 200.0, 300.0, 400.0))
    wp.expect_eq(s.m4, wp.mat22(1.0, 2.0, 3.0, 4.0))
    wp.expect_eq(s.m5, wp.mat22(10.0, 20.0, 30.0, 40.0))
    wp.expect_eq(s.m6, wp.mat22(100.0, 200.0, 300.0, 400.0))


def test_struct_math_conversions(test, device):
    s = MathThings()

    # test assigning various containers to vector and matrix attributes
    s.v1 = (1, 2, 3)
    s.v2 = [10, 20, 30]
    s.v3 = np.array([100, 200, 300])
    # 2d containers for matrices
    s.m1 = ((1, 2), (3, 4))
    s.m2 = [[10, 20], [30, 40]]
    s.m3 = np.array([[100, 200], [300, 400]])
    # 1d containers for matrices
    s.m4 = (1, 2, 3, 4)
    s.m5 = [10, 20, 30, 40]
    s.m6 = np.array([100, 200, 300, 400])

    wp.launch(check_math_conversions, dim=1, inputs=[s], device=device)


@wp.struct
class TestData:
    value: wp.int32


@wp.func
def GetTestData(value: wp.int32):
    return TestData(value * 2)


@wp.kernel
def test_return_struct(data: wp.array[wp.int32]):
    tid = wp.tid()
    data[tid] = GetTestData(tid).value

    wp.expect_eq(data[tid], tid * 2)


@wp.struct
class ReturnStruct:
    a: int
    b: int


@wp.func
def test_return_func():
    a = ReturnStruct(1, 2)
    return a


@wp.kernel
def test_return():
    t = test_return_func()
    wp.expect_eq(t.a, 1)
    wp.expect_eq(t.b, 2)


@wp.struct
class DefaultAttribNested:
    f: float


@wp.struct
class DefaultAttribStruct:
    i: int
    d: wp.float64
    v: wp.vec3
    m: wp.mat22
    a: wp.array[wp.int32]
    s: DefaultAttribNested


@wp.func
def check_default_attributes_func(data: DefaultAttribStruct):
    wp.expect_eq(data.i, wp.int32(0))
    wp.expect_eq(data.d, wp.float64(0))
    wp.expect_eq(data.v, wp.vec3(0.0, 0.0, 0.0))
    wp.expect_eq(data.m, wp.mat22(0.0, 0.0, 0.0, 0.0))
    wp.expect_eq(data.a.shape[0], 0)
    wp.expect_eq(data.s.f, wp.float32(0.0))


@wp.kernel
def check_default_attributes_kernel(data: DefaultAttribStruct):
    check_default_attributes_func(data)


# check structs default initialized in kernels correctly
@wp.kernel
def test_struct_default_attributes_kernel():
    s = DefaultAttribStruct()

    check_default_attributes_func(s)


@wp.struct
class MutableStruct:
    param1: int
    param2: float


@wp.kernel
def test_struct_mutate_attributes_kernel():
    t = MutableStruct()
    t.param1 = 1
    t.param2 = 1.1

    wp.expect_eq(t.param1, 1)
    wp.expect_eq(t.param2, 1.1)


@wp.struct
class InnerStruct:
    i: int


@wp.struct
class ArrayStruct:
    array: wp.array[InnerStruct]


@wp.kernel
def struct2_reader(test: ArrayStruct):
    k = wp.tid()
    wp.expect_eq(k + 1, test.array[k].i)


def test_nested_array_struct(test, device):
    var1 = InnerStruct()
    var1.i = 1

    var2 = InnerStruct()
    var2.i = 2

    struct = ArrayStruct()
    struct.array = wp.array([var1, var2], dtype=InnerStruct, device=device)

    wp.launch(struct2_reader, dim=2, inputs=[struct], device=device)


@wp.struct
class VecStruct:
    value: wp.vec3


@wp.struct
class Bar2:
    z: wp.array[float]


@wp.struct
class Foo2:
    x: wp.array[float]
    y: Bar2


def test_convert_to_device(test, device):
    foo = Foo2()
    foo.x = wp.array((1.23, 2.34), dtype=float, device=device)
    foo.y = Bar2()
    foo.y.z = wp.array((3.45, 4.56), dtype=float, device=device)

    if device.is_cpu and wp.is_cuda_available():
        dst_device = "cuda:0"
    elif device.is_cuda and wp.is_cpu_available():
        dst_device = "cpu"
    else:
        return

    result = foo.to(dst_device)
    assert result.x.device == dst_device
    assert result.y.z.device == dst_device


@wp.struct
class EmptyNest1:
    a: Empty
    z: int


@wp.struct
class EmptyNest2:
    a: Empty
    b: Empty
    z: int


@wp.struct
class EmptyNest3:
    a: Empty
    b: Empty
    c: Empty
    z: int


@wp.struct
class EmptyNest4:
    a: Empty
    b: Empty
    c: Empty
    d: Empty
    z: int


@wp.struct
class EmptyNest5:
    a: Empty
    b: Empty
    c: Empty
    d: Empty
    e: Empty
    z: int


@wp.struct
class EmptyNest6:
    a: Empty
    b: Empty
    c: Empty
    d: Empty
    e: Empty
    f: Empty
    z: int


@wp.struct
class EmptyNest7:
    a: Empty
    b: Empty
    c: Empty
    d: Empty
    e: Empty
    f: Empty
    g: Empty
    z: int


@wp.struct
class EmptyNest8:
    a: Empty
    b: Empty
    c: Empty
    d: Empty
    e: Empty
    f: Empty
    g: Empty
    h: Empty
    z: int


@wp.kernel
def empty_nest_kernel(s: Any):
    wp.expect_eq(s.z, 42)


wp.overload(empty_nest_kernel, [EmptyNest1])
wp.overload(empty_nest_kernel, [EmptyNest2])
wp.overload(empty_nest_kernel, [EmptyNest3])
wp.overload(empty_nest_kernel, [EmptyNest4])
wp.overload(empty_nest_kernel, [EmptyNest5])
wp.overload(empty_nest_kernel, [EmptyNest6])
wp.overload(empty_nest_kernel, [EmptyNest7])
wp.overload(empty_nest_kernel, [EmptyNest8])


def test_nested_empty_struct(test, device):
    with wp.ScopedDevice(device):
        e1 = EmptyNest1()
        e1.z = 42
        e2 = EmptyNest2()
        e2.z = 42
        e3 = EmptyNest3()
        e3.z = 42
        e4 = EmptyNest4()
        e4.z = 42
        e5 = EmptyNest5()
        e5.z = 42
        e6 = EmptyNest6()
        e6.z = 42
        e7 = EmptyNest7()
        e7.z = 42
        e8 = EmptyNest8()
        e8.z = 42

        wp.launch(empty_nest_kernel, dim=1, inputs=[e1])
        wp.launch(empty_nest_kernel, dim=1, inputs=[e2])
        wp.launch(empty_nest_kernel, dim=1, inputs=[e3])
        wp.launch(empty_nest_kernel, dim=1, inputs=[e4])
        wp.launch(empty_nest_kernel, dim=1, inputs=[e5])
        wp.launch(empty_nest_kernel, dim=1, inputs=[e6])
        wp.launch(empty_nest_kernel, dim=1, inputs=[e7])
        wp.launch(empty_nest_kernel, dim=1, inputs=[e8])


@wp.struct
class DependentModuleImport_A:
    s: StructFromAnotherModule


@wp.struct
class DependentModuleImport_B:
    s: StructFromAnotherModule


@wp.struct
class DependentModuleImport_C:
    a: DependentModuleImport_A
    b: DependentModuleImport_B


@wp.kernel
def test_dependent_module_import(c: DependentModuleImport_C):
    wp.tid()  # nop, we're just testing codegen


def test_struct_array_hash(test, device):
    """Exclude struct memory addresses from content hashes."""

    @wp.struct
    class ContentHashStruct:
        i: int

    @wp.kernel
    def dummy_kernel(a: wp.array[ContentHashStruct]):
        i = wp.tid()

    module_hash_0 = wp.get_module(dummy_kernel.__module__).hash_module()

    # Redefine ContentHashStruct to have the same members as before but a new memory address
    @wp.struct
    class ContentHashStruct:
        i: int

    @wp.kernel
    def dummy_kernel(a: wp.array[ContentHashStruct]):
        i = wp.tid()

    module_hash_1 = wp.get_module(dummy_kernel.__module__).hash_module()

    test.assertEqual(
        module_hash_1,
        module_hash_0,
        "Module hash should be unchanged when ContentHashStruct is redefined but unchanged.",
    )

    # Redefine ContentHashStruct to have different members. This time we should get a new hash.
    @wp.struct
    class ContentHashStruct:
        i: float

    @wp.kernel
    def dummy_kernel(a: wp.array[ContentHashStruct]):
        i = wp.tid()

    module_hash_2 = wp.get_module(dummy_kernel.__module__).hash_module()

    test.assertNotEqual(
        module_hash_2, module_hash_0, "Module hash should be different when ContentHashStruct redefined and changed."
    )


# Tests for garbage collection behavior with arrays in structs
@wp.struct
class StructWithArray:
    data: wp.array[float]
    some_value: int


@wp.kernel
def access_array_kernel(s: StructWithArray, out: wp.array[float]):
    # This kernel is used to verify data integrity by reading the first element.
    # Assumes s.data has at least 1 element for this test.
    out[0] = s.data[0]


@wp.kernel
def compute_loss_from_struct_array_kernel(s_in: StructWithArray, loss_val: wp.array[float]):
    # Compute a simple scalar loss from the array elements for grad testing.
    # Assumes s_in.data has at least 2 elements for this test.
    res = 0.0
    res += s_in.data[0] * 2.0  # Example weight
    res += s_in.data[1] * 3.0  # Example weight
    loss_val[0] = res


def test_struct_array_gc_direct_assignment(test, device):
    """Keep an array alive when its only Python owner is a struct.

    Assign the array directly to the struct and verify it is not garbage collected
    prematurely.
    """
    wp.init()

    s = StructWithArray()
    s.some_value = 20

    # Create an array, then assign it to the struct.
    # After this assignment, 's.data' is the primary way to access it from
    # Python's perspective, though Warp's context should also hold a reference.
    local_array = wp.array([4.0, 5.0, 6.0], dtype=float, device=device)
    s.data = local_array
    del local_array  # Remove the direct Python reference

    # Force garbage collection
    gc.collect()

    # Attempt to access the array in a kernel
    out_wp = wp.zeros(1, dtype=float, device=device)
    try:
        wp.launch(kernel=access_array_kernel, dim=1, inputs=[s, out_wp], device=device)

        # We expect to read 4.0 if the array is still valid
        assert out_wp.numpy()[0] == 4.0, "Array data was not accessible or incorrect after GC with direct assignment."
    except Exception as e:
        test.fail(f"Kernel execution failed after GC with direct assignment: {e}")


def test_struct_array_gc_requires_grad_toggle(test, device):
    """Keep a struct-owned array alive when toggling ``requires_grad``.

    Verify that the backward pass works after changing the flag.
    """
    wp.init()

    s = StructWithArray()
    s.some_value = 10
    # Initialize array with requires_grad=True. Content: [1.0, 2.0, 3.0]
    s.data = wp.array([1.0, 2.0, 3.0], dtype=float, device=device, requires_grad=True)

    loss_wp = wp.zeros(1, dtype=float, device=device, requires_grad=True)

    tape = wp.Tape()
    with tape:
        # Launch kernel that uses s.data to compute a loss
        wp.launch(
            kernel=compute_loss_from_struct_array_kernel,
            dim=1,
            inputs=[s, loss_wp],
            device=device,
        )

    # Expected loss = 1.0*2.0 + 2.0*3.0 = 2.0 + 6.0 = 8.0

    # After the forward pass is recorded, toggle requires_grad and run GC
    s.data.requires_grad = False
    gc.collect()

    # will cause a memory access violation if grad array has been garbage collected
    # or struct is not updated correctly
    tape.backward(loss=loss_wp)


def test_struct_array_gc_replacement_clears_grad_keepalive(test, device):
    """Test that replacing a struct array clears the old gradient keepalive.

    Replacing a grad-tracked array in a struct should release the old gradient
    keepalive when the new field value cannot reference that gradient.
    """
    for replacement in ("none", "non_grad_array"):
        with test.subTest(replacement=replacement):
            s = StructWithArray()
            old_array = wp.array([1.0, 2.0, 3.0], dtype=float, device=device, requires_grad=True)
            # Weak references do not keep objects alive. Calling old_grad_ref()
            # returns the gradient array while a strong reference exists, and
            # None after the old gradient has been released.
            old_grad_ref = weakref.ref(old_array.grad)
            s.data = old_array
            test.assertIs(getattr(s, "_data_grad", None), old_grad_ref())
            test.assertIsNotNone(old_grad_ref())
            del old_array

            if replacement == "none":
                s.data = None
            else:
                s.data = wp.array([4.0, 5.0, 6.0], dtype=float, device=device)

            gc.collect()

            test.assertIsNone(getattr(s, "_data_grad", None))
            test.assertIsNone(old_grad_ref())


@wp.struct
class ScaledVecStruct:
    v: wp.vec3


@wp.struct
class ScaledVecAndArrayStruct:
    v: wp.vec3
    arr: wp.array[wp.float32]


@wp.func
def make_scaled_vec_struct(x: wp.vec3) -> ScaledVecStruct:
    s = ScaledVecStruct()
    s.v = 2.0 * x
    return s


@wp.func
def make_scaled_vec_and_array_struct(x: wp.vec3, arr: wp.array[wp.float32]) -> ScaledVecAndArrayStruct:
    s = ScaledVecAndArrayStruct()
    s.v = 2.0 * x
    s.arr = arr
    return s


@wp.kernel
def scaled_vec_struct_dot_kernel(x: wp.array[wp.vec3], loss: wp.array[wp.float32]):
    s = make_scaled_vec_struct(x[0])
    loss[0] = wp.dot(s.v, s.v)


@wp.kernel
def scaled_vec_and_array_struct_dot_kernel(x: wp.array[wp.vec3], arr: wp.array[wp.float32], loss: wp.array[wp.float32]):
    s = make_scaled_vec_and_array_struct(x[0], arr)
    loss[0] = wp.dot(s.v, s.v)


def test_struct_returned_from_func_grad(test, device):
    """Check that gradients propagate through a struct returned by a ``@wp.func``."""

    # loss = dot(2x, 2x), so d/dx = 8x. For x = [1, 2, 3] the gradient is [8, 16, 24].
    expected = np.array([8.0, 16.0, 24.0], dtype=np.float32)

    unused_arr = wp.zeros(1, dtype=wp.float32, device=device)

    for struct_name, kernel, extra_inputs in (
        ("ScaledVecStruct", scaled_vec_struct_dot_kernel, []),
        ("ScaledVecAndArrayStruct", scaled_vec_and_array_struct_dot_kernel, [unused_arr]),
    ):
        with test.subTest(struct=struct_name):
            x = wp.array([wp.vec3(1.0, 2.0, 3.0)], dtype=wp.vec3, requires_grad=True, device=device)
            loss = wp.zeros(1, dtype=wp.float32, requires_grad=True, device=device)

            with wp.Tape() as tape:
                wp.launch(kernel, dim=1, inputs=[x, *extra_inputs, loss], device=device)
            tape.backward(loss=loss)

            assert_np_equal(x.grad.numpy()[0], expected, tol=1e-5)


@wp.struct
class ComponentWriteInner:
    v: wp.vec3


@wp.struct
class ComponentWriteStruct:
    v: wp.vec3
    m: wp.mat22
    q: wp.quat
    t: wp.transform
    inner: ComponentWriteInner


def test_struct_field_component_write_grad(test, device):
    """Check that writes to components of a local struct's composite fields are differentiable."""

    @wp.kernel(module="unique")
    def component_write_kernel(x: wp.array[float], loss: wp.array[float]):
        a = x[0]

        s = ComponentWriteStruct()
        s.v[0] = 1.0 * a
        s.v.y = 2.0 * a
        s.v[2] += 3.0 * a
        s.m[0] = wp.vec2(4.0 * a, 5.0 * a)
        s.m[1, 0] = 6.0 * a
        s.m[1, 1] -= 7.0 * a
        s.q.w = 8.0 * a
        s.inner.v[1] = 9.0 * a

        loss[0] = wp.dot(s.v, s.v) + wp.ddot(s.m, s.m) + s.q.w * s.q.w + wp.dot(s.inner.v, s.inner.v)

    @wp.kernel(module="unique")
    def transform_and_slice_write_kernel(x: wp.array[float], loss: wp.array[float]):
        a = x[0]

        s = ComponentWriteStruct()
        s.t.p = wp.vec3(1.0 * a, 2.0 * a, 3.0 * a)
        s.t.q = wp.quat(4.0 * a, 5.0 * a, 6.0 * a, 7.0 * a)
        s.v[1:] = wp.vec2(8.0 * a, 9.0 * a)

        loss[0] = wp.dot(s.t.p, s.t.p) + wp.dot(s.t.q, s.t.q) + wp.dot(s.v, s.v)

    # Each kernel writes components c * a for c = 1..9, so loss = sum(c^2) * a^2 and d(loss)/da = 2 * sum(c^2) * a.
    a = 0.5
    c2_sum = float(np.sum(np.arange(1, 10) ** 2))
    for kernel in (component_write_kernel, transform_and_slice_write_kernel):
        with test.subTest(kernel=kernel.key):
            x = wp.array([a], dtype=float, requires_grad=True, device=device)
            loss = wp.zeros(1, dtype=float, requires_grad=True, device=device)

            with wp.Tape() as tape:
                wp.launch(kernel, dim=1, inputs=[x, loss], device=device)
            tape.backward(loss=loss)

            assert_np_equal(loss.numpy(), np.array([c2_sum * a * a]), tol=1e-4)
            assert_np_equal(x.grad.numpy(), np.array([2.0 * c2_sum * a]), tol=1e-4)


# These field names reproduce collisions with generated C++ helper identifiers.
@wp.struct
class HelperNameCollision:
    rhs: float
    ret: float


@wp.kernel(module="unique")
def helper_name_ctor_kernel(x: wp.array[float], loss: wp.array[float]):
    s = HelperNameCollision(2.0 * x[0], 3.0 * x[0])
    loss[0] = s.rhs + 2.0 * s.ret


@wp.kernel(module="unique", enable_backward=False)
def helper_name_tile_sub_kernel(values: wp.array[HelperNameCollision], out: wp.array[HelperNameCollision]):
    result = wp.tile_zeros(shape=1, dtype=HelperNameCollision)
    result -= wp.tile_load(values, shape=1)
    wp.tile_store(out, result)


def test_struct_helper_name_constructor(test, device):
    x = wp.array([2.0], dtype=float, device=device, requires_grad=True)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(helper_name_ctor_kernel, dim=1, inputs=[x], outputs=[loss], device=device)
    tape.backward(loss=loss)
    np.testing.assert_array_equal(loss.numpy(), [16.0])
    np.testing.assert_array_equal(x.grad.numpy(), [8.0])


def test_struct_helper_name_tile_sub(test, device):
    value = HelperNameCollision()
    value.rhs = 2.0
    value.ret = 3.0
    values = wp.array([value], dtype=HelperNameCollision, device=device)
    out = wp.empty_like(values)
    wp.launch_tiled(helper_name_tile_sub_kernel, dim=[1], inputs=[values], outputs=[out], block_dim=32, device=device)
    result = out.numpy()[0]
    test.assertEqual(result["rhs"], -2.0)
    test.assertEqual(result["ret"], -3.0)


class TestStruct(unittest.TestCase):
    # check structs default initialized in Python correctly
    def test_struct_default_attributes_python(self):
        s = DefaultAttribStruct()

        wp.launch(check_default_attributes_kernel, dim=1, inputs=[s])

    def test_struct_field_type_preservation(self):
        """Verify that assigning a Warp scalar to a struct field should preserve the Warp type."""

        @wp.struct
        class ScalarStruct:
            u8: wp.uint8
            i32: wp.int32
            f16: wp.float16
            f32: wp.float32
            f64: wp.float64

        s = ScalarStruct()

        # Default-initialized fields should already have the correct Warp type.
        self.assertIsInstance(s.u8, wp.uint8)
        self.assertIsInstance(s.i32, wp.int32)
        self.assertIsInstance(s.f16, wp.float16)
        self.assertIsInstance(s.f32, wp.float32)
        self.assertIsInstance(s.f64, wp.float64)

        # After assignment of Warp scalars the type must be preserved,
        # not decayed to int/float.
        s.u8 = wp.uint8(1)
        s.i32 = wp.int32(-7)
        s.f16 = wp.float16(3.14)
        s.f32 = wp.float32(3.14)
        s.f64 = wp.float64(2.718)

        self.assertIsInstance(s.u8, wp.uint8)
        self.assertIsInstance(s.i32, wp.int32)
        self.assertIsInstance(s.f16, wp.float16)
        self.assertIsInstance(s.f32, wp.float32)
        self.assertIsInstance(s.f64, wp.float64)

        # Values should be correct too.
        self.assertEqual(int(s.u8), 1)
        self.assertEqual(int(s.i32), -7)
        self.assertAlmostEqual(float(s.f16), 3.14, places=2)
        self.assertAlmostEqual(float(s.f32), 3.14, places=6)
        self.assertAlmostEqual(float(s.f64), 2.718, places=15)

        # Assigning plain Python values should preserve the Python type,
        # not wrap in Warp scalars (important for isinstance checks downstream).
        s.i32 = 42
        s.f64 = 1.5
        self.assertIsInstance(s.i32, int)
        self.assertIsInstance(s.f64, float)

    def test_struct_array_field_assignment_validation(self):
        @wp.struct
        class ArrayFieldStruct:
            values: wp.array[wp.int32]

        @wp.struct
        class IndexedArrayFieldStruct:
            values: wp.indexedarray[wp.int32]

        @wp.struct
        class Array2DFieldStruct:
            values: wp.array2d[wp.int32]

        @wp.struct
        class IndexedArray2DFieldStruct:
            values: wp.indexedarray[wp.int32, Literal[2]]

        wrong_dtype_array = wp.array([1.0], dtype=wp.float32)
        indices = wp.array([0], dtype=wp.int32)
        wrong_dtype_indexedarray = wp.indexedarray1d(wrong_dtype_array, [indices])

        cases = (
            (ArrayFieldStruct, "array", wrong_dtype_array, r"expects a Warp array, got list"),
            (
                IndexedArrayFieldStruct,
                "indexedarray",
                wrong_dtype_indexedarray,
                r"expects a Warp indexed array, got list",
            ),
        )

        for struct_type, case_name, wrong_dtype, non_array_error in cases:
            with self.subTest(case_name=case_name, error="non_array"):
                s = struct_type()
                with self.assertRaisesRegex(TypeError, non_array_error):
                    s.values = [1, 2, 3]

            with self.subTest(case_name=case_name, error="wrong_dtype"):
                s = struct_type()
                with self.assertRaisesRegex(TypeError, r"Struct field 'values' expects dtype int32, got float32"):
                    s.values = wrong_dtype

        wrong_ndim_array = wp.array([1], dtype=wp.int32)
        wrong_ndim_indexedarray = wp.indexedarray1d(wrong_ndim_array, [indices])
        ndim_cases = (
            (Array2DFieldStruct, "array", wrong_ndim_array),
            (IndexedArray2DFieldStruct, "indexedarray", wrong_ndim_indexedarray),
        )
        for struct_type, case_name, wrong_ndim in ndim_cases:
            with self.subTest(case_name=case_name, error="wrong_ndim"):
                s = struct_type()
                with self.assertRaisesRegex(
                    TypeError,
                    r"Struct field 'values' expects an array with 2 dimension\(s\), got 1 dimension\(s\)",
                ):
                    s.values = wrong_ndim

    def test_struct_scalar_to_composite_field_rejected(self):
        """Verify that a single value assigned to a composite struct field must be rejected."""

        @wp.struct
        class CompositeFieldStruct:
            v: wp.vec3
            m: wp.mat22
            q: wp.quat
            t: wp.transform

        fields = (("v", "vec3f"), ("m", "mat22f"), ("q", "quatf"), ("t", "transformf"))
        values = (123, 1.5, wp.float32(1.5), wp.int32(2))

        for field, type_name in fields:
            for value in values:
                with self.subTest(field=field, value_type=type(value).__name__):
                    s = CompositeFieldStruct()
                    with self.assertRaisesRegex(
                        TypeError,
                        rf"Struct field '{field}' expects {type_name} but got a single value",
                    ):
                        setattr(s, field, value)

        # Conversions from containers must keep working.
        s = CompositeFieldStruct()

        s.v = wp.vec3(1.0, 2.0, 3.0)
        assert_np_equal(np.array(s.v), np.array([1.0, 2.0, 3.0], dtype=np.float32))

        s.v = [4.0, 5.0, 6.0]
        assert_np_equal(np.array(s.v), np.array([4.0, 5.0, 6.0], dtype=np.float32))

        s.v = (7.0, 8.0, 9.0)
        assert_np_equal(np.array(s.v), np.array([7.0, 8.0, 9.0], dtype=np.float32))

        s.v = np.array([10.0, 11.0, 12.0])
        assert_np_equal(np.array(s.v), np.array([10.0, 11.0, 12.0], dtype=np.float32))

        s.m = [[1.0, 2.0], [3.0, 4.0]]
        assert_np_equal(np.array(s.m).reshape(2, 2), np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))

        # None still zero-initializes.
        s.v = None
        assert_np_equal(np.array(s.v), np.zeros(3, dtype=np.float32))

    def test_struct_numpy_and_boolean_scalar_to_composite_field_deprecated(self):
        """Verify that NumPy numeric scalars and Python, NumPy, and Warp Booleans must warn while promotion is supported."""

        @wp.struct
        class CompositeFieldStruct:
            v: wp.vec3
            m: wp.mat22
            q: wp.quat
            t: wp.transform

        fields = (("v", "vec3f"), ("m", "mat22f"), ("q", "quatf"), ("t", "transformf"))
        values = (True, np.bool_(True), wp.bool(True), np.float32(1.5), np.int64(3))

        saved_warnings_seen = _logger._warnings_seen.copy()
        try:
            for field, type_name in fields:
                for value in values:
                    with self.subTest(field=field, value_type=type(value).__name__):
                        s = CompositeFieldStruct()
                        _logger._warnings_seen.clear()
                        with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()) as stderr:
                            warnings.simplefilter("always", DeprecationWarning)
                            setattr(s, field, value)

                        self.assertRegex(
                            stderr.getvalue(),
                            rf"type `{type(value).__name__}`.*`{type_name}`.*struct field '{field}'.*deprecated",
                        )

                        result = np.array(getattr(s, field)).reshape(-1)
                        assert_np_equal(result, np.full(result.size, float(value), dtype=np.float32))
        finally:
            _logger._warnings_seen.clear()
            _logger._warnings_seen.update(saved_warnings_seen)

    def test_nested_vec_assignment(self):
        v = VecStruct()
        v.value[0] = 1.0
        v.value[1] = 2.0
        v.value[2] = 3.0

        arr = wp.array([v], dtype=VecStruct)
        expected = np.array([[[1.0, 2.0, 3.0]]])
        np.testing.assert_equal(arr.numpy().tolist(), expected)


devices = get_test_devices()


add_function_test(TestStruct, "test_step", test_step, devices=devices)
add_function_test(TestStruct, "test_step_grad", test_step_grad, devices=devices)
add_kernel_test(TestStruct, kernel=test_empty, name="test_empty", dim=1, inputs=[Empty()], devices=devices)
add_kernel_test(
    TestStruct,
    kernel=test_uninitialized,
    name="test_uninitialized",
    dim=1,
    inputs=[Uninitialized()],
    devices=devices,
)
add_kernel_test(TestStruct, kernel=test_return, name="test_return", dim=1, inputs=[], devices=devices)
add_function_test(TestStruct, "test_nested_struct", test_nested_struct, devices=devices)
add_function_test(TestStruct, "test_nested_mat", test_nested_mat, devices=devices)
add_function_test(TestStruct, "test_assign_view", test_assign_view, devices=devices)
add_function_test(TestStruct, "test_struct_attribute_error", test_struct_attribute_error, devices=devices)
add_function_test(TestStruct, "test_struct_inheritance_error", test_struct_inheritance_error, devices=devices)
add_function_test(TestStruct, "test_nested_array_struct", test_nested_array_struct, devices=devices)
add_function_test(TestStruct, "test_convert_to_device", test_convert_to_device, devices=devices)
add_function_test(TestStruct, "test_nested_empty_struct", test_nested_empty_struct, devices=devices)
add_function_test(TestStruct, "test_struct_math_conversions", test_struct_math_conversions, devices=devices)
add_kernel_test(
    TestStruct,
    name="test_struct_default_attributes",
    kernel=test_struct_default_attributes_kernel,
    dim=1,
    inputs=[],
    devices=devices,
)

add_kernel_test(
    TestStruct,
    name="test_struct_mutate_attributes",
    kernel=test_struct_mutate_attributes_kernel,
    dim=1,
    inputs=[],
    devices=devices,
)

for device in devices:
    add_kernel_test(
        TestStruct,
        kernel=test_struct_instantiate,
        name="test_struct_instantiate",
        dim=1,
        devices=[device],
        inputs_factory=lambda selected_device: [wp.array([1], dtype=int, device=selected_device)],
    )
    add_kernel_test(
        TestStruct,
        kernel=test_return_struct,
        name="test_return_struct",
        dim=1,
        devices=[device],
        inputs_factory=lambda selected_device: [wp.zeros(10, dtype=int, device=selected_device)],
    )

add_kernel_test(
    TestStruct,
    kernel=test_dependent_module_import,
    name="test_dependent_module_import",
    dim=1,
    inputs=[DependentModuleImport_C()],
    devices=devices,
)

add_function_test(TestStruct, "test_struct_array_hash", test_struct_array_hash, devices=None)
add_function_test(
    TestStruct, "test_struct_array_gc_requires_grad_toggle", test_struct_array_gc_requires_grad_toggle, devices=devices
)
add_function_test(
    TestStruct,
    "test_struct_array_gc_replacement_clears_grad_keepalive",
    test_struct_array_gc_replacement_clears_grad_keepalive,
    devices=devices,
)
add_function_test(
    TestStruct, "test_struct_array_gc_direct_assignment", test_struct_array_gc_direct_assignment, devices=devices
)
add_function_test(
    TestStruct, "test_struct_returned_from_func_grad", test_struct_returned_from_func_grad, devices=devices
)
add_function_test(
    TestStruct, "test_struct_field_component_write_grad", test_struct_field_component_write_grad, devices=devices
)
add_function_test(
    TestStruct, "test_struct_helper_name_constructor", test_struct_helper_name_constructor, devices=devices
)
add_function_test(TestStruct, "test_struct_helper_name_tile_sub", test_struct_helper_name_tile_sub, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
