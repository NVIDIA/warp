# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import gc
import tempfile
import unittest
import weakref
from pathlib import Path

import warp as wp
import warp.experimental.build
from warp.tests.unittest_utils import add_function_test, get_test_devices


def configure_kernel(kernel, preamble):
    options = wp.ModuleBuildOptions(extra_cpu_preamble=preamble, extra_cuda_preamble=preamble)
    wp.set_module_options({"extra_build_options": options}, module=kernel.module)


class FieldDescriptor(ctypes.Structure):
    """Transport a pointer and scalar configuration, not a C++ object."""

    _fields_ = [("data", ctypes.c_void_p), ("bias", ctypes.c_float)]


wp.experimental.build.add_native_type(
    FieldDescriptor,
    native_name="external_framework::FieldDescriptor",
    fields={"bias": wp.float32},
)
read_field = wp.experimental.build.add_builtin(
    "read_field",
    {"descriptor": FieldDescriptor, "index": wp.int32},
    wp.float32,
    native_name="external_framework::read_field",
)

FIELD_FACTORY_PREAMBLE = """
namespace external_framework {
struct FieldDescriptor { const float* data; float bias; };
class Field {
    const float* data_;
    float bias_;
public:
    CUDA_CALLABLE explicit Field(FieldDescriptor d) : data_(d.data), bias_(d.bias) {}
    CUDA_CALLABLE ~Field() {}  // Intentionally nontrivial: this type stays in C++.
    CUDA_CALLABLE float read(int i) const { return data_[i] + bias_; }
};
CUDA_CALLABLE inline Field make_field(FieldDescriptor d) { return Field(d); }
CUDA_CALLABLE inline float read_field(FieldDescriptor d, int i) {
    auto field = make_field(d);
    return field.read(i);
}
}
"""


def test_native_descriptor_factory(test, device):
    """Reconstruct a nontrivial native object without bypassing transport ABI checks."""
    data = wp.array([2.0, 5.0], dtype=wp.float32, device=device)
    descriptor = FieldDescriptor(data.ptr, 1.0)

    @wp.kernel(module="unique", enable_backward=False)
    def sample(descriptor: FieldDescriptor, out: wp.array[wp.float32]):
        i = wp.tid()
        local = FieldDescriptor(descriptor)
        local.bias += 2.0
        out[2 * i] = read_field(local, i)
        out[2 * i + 1] = read_field(descriptor, i)

    configure_kernel(sample, FIELD_FACTORY_PREAMBLE)
    output = wp.empty(4, dtype=wp.float32, device=device)
    wp.launch(sample, dim=2, inputs=[descriptor], outputs=[output], device=device)
    test.assertEqual(output.numpy().tolist(), [5.0, 3.0, 8.0, 6.0])
    test.assertEqual(descriptor.bias, 1.0)
    # The descriptor carries the address; data changes remain visible through it.
    data.fill_(9.0)
    wp.launch(sample, dim=2, inputs=[descriptor], outputs=[output], device=device)
    test.assertEqual(output.numpy().tolist(), [12.0, 10.0, 12.0, 10.0])


@wp.experimental.build.native_type(native_name="native_values::PlainValue")
class PlainValue:
    value: wp.int32


PLAIN_PREAMBLE = "namespace native_values { struct PlainValue { int value; }; }"


def make_plain_value_kernel(preamble=PLAIN_PREAMBLE):
    @wp.kernel(module="unique", enable_backward=False)
    def read(value: PlainValue, out: wp.array[wp.int32]):
        local = PlainValue(value)
        out[0] = local.value

    configure_kernel(read, preamble)
    return read


def test_native_argument_rejects_nontrivial_type(test, device):
    """Reject a type whose destructor makes it unsafe to pass by value."""
    read = make_plain_value_kernel(
        "namespace native_values { struct PlainValue { int value; CUDA_CALLABLE ~PlainValue() {} }; }"
    )
    out = wp.empty(1, dtype=wp.int32, device=device)
    with test.assertRaisesRegex(Exception, "kernel build failed"):
        wp.launch(read, dim=1, inputs=[PlainValue(17)], outputs=[out], device=device)


def test_native_argument_graph_roundtrip(test, device):
    """Round-trip a graph with a pointer-free native argument."""
    read = make_plain_value_kernel()
    output = wp.zeros(1, dtype=wp.int32, device=device)
    wp.load_module(module=read.module, device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(read, dim=1, inputs=[PlainValue(17)], outputs=[output], device=device)
    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / "ordinary_argument")
        wp.capture_save(
            capture.graph, path, outputs={"out": output}, source_fallback=device.is_cuda and not wp.config.llvm_cuda
        )
        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        loaded.get_param("out", output)
        test.assertEqual(int(output.numpy()[0]), 17)


def test_native_copy(test, device):
    """Copy an array element or argument, then mutate and store the independent result."""

    @wp.func
    def increment(source: wp.ref[PlainValue]):
        local = PlainValue(source)
        local.value += 1
        return local

    @wp.kernel(module="unique", enable_backward=False)
    def copy_values(values: wp.array[PlainValue], other: PlainValue, out: wp.array[PlainValue]):
        i = wp.tid()
        if i == 0:
            selected = increment(values[i])
        else:
            selected = PlainValue(other)
        out[i] = selected

    configure_kernel(copy_values, PLAIN_PREAMBLE)
    values = wp.array([PlainValue(11), PlainValue(29)], dtype=PlainValue, device=device)
    output = wp.empty_like(values)
    wp.launch(copy_values, dim=2, inputs=[values, PlainValue(41)], outputs=[output], device=device)
    test.assertEqual([v.value for v in output.list()], [12, 41])
    test.assertEqual([v.value for v in values.list()], [11, 29])


@wp.struct
class Holder:
    payload: PlainValue
    weight: float


def test_native_copy_replay(test, device):
    """Keep the gradient of the final weight when overwriting native and scalar fields."""

    @wp.struct
    class Outer:
        inner: Holder

    @wp.kernel(module="unique", module_options={"deterministic": wp.DeterministicMode.RUN_TO_RUN})
    def scale(value: PlainValue, x: wp.array[float], storage: wp.array[Holder], out: wp.array[float]):
        outer = Outer()
        outer.inner = Holder(value, x[0])
        outer.inner = Holder(PlainValue(value), x[1])
        storage[0] = outer.inner
        storage[0].payload = value
        out[0] = storage[0].weight * float(storage[0].payload.value)

    configure_kernel(scale, PLAIN_PREAMBLE)
    x = wp.array([2.0, 3.0], dtype=float, device=device, requires_grad=True)
    storage = wp.zeros(1, dtype=Holder, device=device, requires_grad=True)
    out = wp.empty(1, dtype=float, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(scale, dim=1, inputs=[PlainValue(7), x, storage], outputs=[out], device=device)
    tape.backward(loss=out)
    test.assertEqual(out.numpy().tolist(), [21.0])
    test.assertEqual(x.grad.numpy().tolist(), [0.0, 7.0])


def test_captured_native_half_fields(test, device):
    """Decode half storage consistently for field reads and whole-value copies."""

    @wp.experimental.build.native_type(native_name="native_capture::Halves", initializer="aggregate")
    class Halves:
        fp: wp.float16
        bf: wp.bfloat16

    captured = Halves(0x3C00, 0x4000)  # 1.0 in float16 and 2.0 in bfloat16

    @wp.kernel(module="unique", enable_backward=False)
    def read(out: wp.array[float]):
        local = Halves(captured)
        out[0] = float(captured.fp)
        out[1] = float(captured.bf)
        out[2] = float(local.fp)
        out[3] = float(local.bf)

    configure_kernel(read, "namespace native_capture { struct Halves { wp::float16 fp; wp::bfloat16 bf; }; }")
    out = wp.empty(4, dtype=float, device=device)
    wp.launch(read, dim=1, outputs=[out], device=device)
    test.assertEqual(out.numpy().tolist(), [1.0, 2.0, 1.0, 2.0])


def test_captured_native_scalar_fields(test, device):
    """Preserve scalar types and values through direct capture and local copies."""

    @wp.experimental.build.native_type(native_name="native_capture::Scalars", initializer="aggregate")
    class Scalars:
        number: wp.float64
        index: wp.int64
        handle: wp.handle

    for dtype in (wp.float32, wp.float64, wp.int32, wp.int64, wp.uint64):
        kind = wp.experimental.build.add_builtin(
            "captured_scalar_kind", {"value": dtype}, int, native_name="native_capture::kind"
        )
    captured = Scalars(1.0000000000001, (1 << 40) + 3, (1 << 63) + 7)

    @wp.kernel(module="unique", enable_backward=False)
    def sample(
        value: Scalars,
        kinds: wp.array[int],
        numbers: wp.array[wp.float64],
        indices: wp.array[wp.int64],
        handles: wp.array[wp.uint64],
    ):
        local = Scalars(captured)
        kinds[0] = kind(value.number)
        kinds[1] = kind(captured.number)
        kinds[2] = kind(local.number)
        kinds[3] = kind(value.index)
        kinds[4] = kind(captured.index)
        kinds[5] = kind(local.index)
        kinds[6] = kind(value.handle)
        kinds[7] = kind(captured.handle)
        kinds[8] = kind(local.handle)
        handles[0] = value.handle
        handles[1] = captured.handle
        handles[2] = local.handle
        numbers[0] = value.number
        numbers[1] = captured.number
        numbers[2] = local.number
        indices[0] = value.index
        indices[1] = captured.index
        indices[2] = local.index

    preamble = """
namespace native_capture {
struct Scalars { double number; wp::int64 index; wp::uint64 handle; };
CUDA_CALLABLE inline int kind(float value) { return 32; }
CUDA_CALLABLE inline int kind(double value) { return 64; }
CUDA_CALLABLE inline int kind(wp::int32 value) { return -32; }
CUDA_CALLABLE inline int kind(wp::int64 value) { return -64; }
CUDA_CALLABLE inline int kind(wp::uint64 value) { return 164; }
}
"""
    configure_kernel(sample, preamble)
    kinds = wp.empty(9, dtype=int, device=device)
    numbers = wp.empty(3, dtype=wp.float64, device=device)
    indices = wp.empty(3, dtype=wp.int64, device=device)
    handles = wp.empty(3, dtype=wp.uint64, device=device)
    wp.launch(sample, dim=1, inputs=[captured], outputs=[kinds, numbers, indices, handles], device=device)
    test.assertEqual(kinds.numpy().tolist(), [64, 64, 64, -64, -64, -64, 164, 164, 164])
    test.assertEqual(numbers.numpy().tolist(), [captured.number] * 3)
    test.assertEqual(indices.numpy().tolist(), [captured.index] * 3)
    test.assertEqual(handles.numpy().tolist(), [captured.handle] * 3)


def test_equivalent_native_types(test, device):
    """Compose independently declared wrappers through dispatch and host packing."""

    class First(ctypes.Structure):
        _fields_ = [("value", ctypes.c_int32)]

    class Second(ctypes.Structure):
        _fields_ = [("value", ctypes.c_int32)]

    class FirstOuter(ctypes.Structure):
        _fields_ = [("inner", First)]

    class SecondOuter(ctypes.Structure):
        _fields_ = [("inner", Second)]

    for dtype, native_name in (
        (First, "equivalent_types::Value"),
        (Second, "equivalent_types::Value"),
        (FirstOuter, "equivalent_types::Outer"),
        (SecondOuter, "equivalent_types::Outer"),
    ):
        wp.experimental.build.add_native_type(dtype, native_name=native_name, fields="auto", initializer="aggregate")

    read = wp.experimental.build.add_builtin("read", {"value": First}, int, native_name="equivalent_types::read")
    test.assertIs(
        read,
        wp.experimental.build.add_builtin("read", {"value": Second}, int, native_name="equivalent_types::read"),
    )

    @wp.struct
    class Holder:
        inner: First

    @wp.func
    def read_second(value: Second):
        return read(value)

    @wp.kernel(module="unique", enable_backward=False)
    def sample(value: First, values: wp.array[First], outer: FirstOuter, holder: Holder, out: wp.array[int]):
        local = Second(value)
        out[0] = read_second(local)
        out[1] = read_second(values[0])
        out[2] = read_second(outer.inner)
        out[3] = read_second(holder.inner)

    preamble = """
namespace equivalent_types {
struct Value { int value; };
struct Outer { Value inner; };
CUDA_CALLABLE inline int read(Value value) { return value.value; }
}
"""
    configure_kernel(sample, preamble)
    holder = Holder()
    holder.inner = Second(41)
    # Construction, fill, kernel packing, and overload matching use the same identity.
    values = wp.array([First(21)], dtype=Second, device=device)
    values.fill_(First(22))
    out = wp.empty(4, dtype=int, device=device)
    wp.launch(
        sample,
        dim=1,
        inputs=[Second(11), values, SecondOuter(Second(31)), holder],
        outputs=[out],
        device=device,
    )
    test.assertEqual(out.numpy().tolist(), [11, 22, 31, 41])
    test.assertIs(type(holder.inner), First)


class TestExternalNativeValues(unittest.TestCase):
    """Verify native value arguments, copies, storage, and interoperability."""

    def test_native_ctypes_initializers(self):
        class Derived(PlainValue):
            def __eq__(self, other):
                return other == 0

        @wp.struct
        class Holder:
            value: PlainValue

        value = Derived(17)
        output = wp.empty(1, dtype=wp.int32, device="cpu")
        wp.launch(make_plain_value_kernel(), dim=1, inputs=[value], outputs=[output], device="cpu")
        self.assertEqual(output.numpy().tolist(), [17])

        holder = Holder()
        holder.value = value
        self.assertEqual(holder.value.value, 17)

        values = wp.array([value, (23,)], dtype=PlainValue, device="cpu")
        self.assertEqual([item.value for item in values.list()], [17, 23])
        values.fill_(value)
        self.assertEqual([item.value for item in values.list()], [17, 17])

    def test_native_subclass_fill_uses_registered_size(self):
        class Extended(PlainValue):
            _fields_ = (("extra", ctypes.c_int32),)

        values = wp.array([(0,), (0,), (23,), (29,)], dtype=PlainValue, device="cpu")
        values[:2].fill_(Extended(17, 99))
        self.assertEqual([item.value for item in values.list()], [17, 17, 23, 29])

    def test_native_fill_preserves_numeric_comparison(self):
        """A native value that compares equal to zero still carries its payload."""

        class Value(ctypes.Structure):
            _fields_ = [("code", ctypes.c_int32), ("payload", ctypes.c_int32)]

            def __eq__(self, other):
                return self.code == other

        wp.experimental.build.add_native_type(Value, native_name="equivalent_types::NumericValue", fields="auto")
        values = wp.empty(1, dtype=Value, device="cpu")
        values.fill_(Value(0, 17))
        self.assertEqual(values.list()[0].payload, 17)
        values.fill_(0)
        self.assertEqual(values.list()[0].payload, 0)

    def test_equivalent_native_type_ownership(self):
        """Retain ctypes owners when a Warp struct stores an equivalent wrapper."""

        class First(ctypes.Structure):
            _fields_ = [("data", ctypes.POINTER(ctypes.c_int32))]

        class Second(ctypes.Structure):
            _fields_ = [("data", ctypes.POINTER(ctypes.c_int32))]

        class Unrelated(ctypes.Structure):
            _fields_ = [("data", ctypes.POINTER(ctypes.c_int32))]

        for dtype, name in ((First, "Pointer"), (Second, "Pointer"), (Unrelated, "Unrelated")):
            wp.experimental.build.add_native_type(dtype, native_name=f"equivalent_types::{name}")

        @wp.struct
        class Holder:
            value: First

        backing = ctypes.c_int32(17)
        owner = weakref.ref(backing)
        source = Second(ctypes.pointer(backing))
        holder = Holder()
        holder.value = source
        del source, backing
        gc.collect()
        self.assertIsNotNone(owner())
        self.assertEqual(holder.value.data.contents.value, 17)
        with self.assertRaisesRegex(TypeError, "Expected native type First, got Unrelated"):
            holder.value = Unrelated()


for test_function in (
    test_native_argument_rejects_nontrivial_type,
    test_native_argument_graph_roundtrip,
    test_native_copy,
    test_native_copy_replay,
    test_captured_native_half_fields,
    test_captured_native_scalar_fields,
    test_equivalent_native_types,
    test_native_descriptor_factory,
):
    add_function_test(TestExternalNativeValues, test_function.__name__, test_function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
