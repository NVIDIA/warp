# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import gc
import struct
import sys
import unittest
from fractions import Fraction

import numpy as np

import warp as wp
from warp._src import context as wp_context
from warp._src import deterministic as wp_deterministic
from warp.tests.deterministic.common import (
    DeterministicTestBase,
    _bfloat16_numpy_to_float32,
    all_devices,
    assert_equal_repeated,
    bfloat16_cuda_devices,
    cuda_devices,
)
from warp.tests.test_utils import _CudaDriverGraph
from warp.tests.unittest_utils import add_function_test


def _exact_round_fraction_to_ieee_bits(
    values: list[float], *, mant_bits: int, exp_bits: int, min_subnormal_exp: int
) -> int:
    """Compute the exact single-rounded IEEE 754 bit pattern of ``sum(values)``."""
    total = sum((Fraction(float(v)) for v in values), Fraction(0))
    if total == 0:
        return 0
    neg = total < 0
    mag = -total if neg else total
    scaled = mag * (1 << (-min_subnormal_exp))
    assert scaled.denominator == 1
    n = scaled.numerator
    p = n.bit_length() - 1
    max_exp_raw = (1 << exp_bits) - 1
    sign_bits = (1 << (exp_bits + mant_bits)) if neg else 0
    if p < mant_bits:
        exp_raw = 0
        frac = n
    else:
        exp_raw = p - mant_bits + 1
        if exp_raw >= max_exp_raw:
            return sign_bits | (max_exp_raw << mant_bits)
        shift = p - mant_bits
        q = n >> shift
        if shift > 0:
            rem = n & ((1 << shift) - 1)
            half = 1 << (shift - 1)
            if rem > half or (rem == half and (q & 1)):
                q += 1
                if q == (1 << (mant_bits + 1)):
                    q >>= 1
                    exp_raw += 1
                    if exp_raw >= max_exp_raw:
                        return sign_bits | (max_exp_raw << mant_bits)
        frac = q & ((1 << mant_bits) - 1)
    return sign_bits | (exp_raw << mant_bits) | frac


def _exact_round_to_f32(values: list[float]) -> np.float32:
    """Compute the single-rounded IEEE binary32 sum of finite float32 values."""
    bits = _exact_round_fraction_to_ieee_bits(values, mant_bits=23, exp_bits=8, min_subnormal_exp=-149)
    return np.frombuffer(struct.pack("<I", bits), dtype=np.float32)[0]


def _exact_round_to_f16(values: list[float]) -> np.float16:
    """Compute the single-rounded IEEE binary16 sum of finite float16 values."""
    bits = _exact_round_fraction_to_ieee_bits(values, mant_bits=10, exp_bits=5, min_subnormal_exp=-24)
    return np.frombuffer(struct.pack("<H", bits), dtype=np.float16)[0]


def _exact_round_to_bf16_bits(values: list[float]) -> np.uint16:
    """Compute the single-rounded bfloat16 bit pattern for exact sum of values."""
    bits = _exact_round_fraction_to_ieee_bits(values, mant_bits=7, exp_bits=8, min_subnormal_exp=-133)
    return np.uint16(bits)


@wp.kernel
def _accum_f32_scatter_kernel(
    data: wp.array[wp.float32],
    indices: wp.array[wp.int32],
    output: wp.array[wp.float32],
):
    tid = wp.tid()
    wp.atomic_add(output, indices[tid], data[tid])


@wp.kernel
def _accum_f32_sub_kernel(
    data: wp.array[wp.float32],
    indices: wp.array[wp.int32],
    output: wp.array[wp.float32],
):
    tid = wp.tid()
    wp.atomic_sub(output, indices[tid], data[tid])


@wp.kernel
def _accum_f16_scatter_kernel(
    data: wp.array[wp.float16],
    indices: wp.array[wp.int32],
    output: wp.array[wp.float16],
):
    tid = wp.tid()
    wp.atomic_add(output, indices[tid], data[tid])


@wp.kernel
def _accum_bf16_scatter_kernel(
    data: wp.array[wp.bfloat16],
    indices: wp.array[wp.int32],
    output: wp.array[wp.bfloat16],
):
    tid = wp.tid()
    wp.atomic_add(output, indices[tid], data[tid])


@wp.kernel
def _accum_vec3_add_sub_kernel(
    add_vals: wp.array[wp.vec3],
    sub_vals: wp.array[wp.vec3],
    indices: wp.array[wp.int32],
    output: wp.array[wp.vec3],
):
    tid = wp.tid()
    idx = indices[tid]
    wp.atomic_add(output, idx, add_vals[tid])
    wp.atomic_sub(output, idx, sub_vals[tid])


@wp.kernel
def _accum_mat33_kernel(
    vals: wp.array[wp.mat33],
    indices: wp.array[wp.int32],
    output: wp.array[wp.mat33],
):
    tid = wp.tid()
    wp.atomic_add(output, indices[tid], vals[tid])


@wp.kernel
def _accum_quat_kernel(
    vals: wp.array[wp.quat],
    indices: wp.array[wp.int32],
    output: wp.array[wp.quat],
):
    tid = wp.tid()
    wp.atomic_add(output, indices[tid], vals[tid])


@wp.kernel
def _accum_transform_kernel(
    vals: wp.array[wp.transform],
    indices: wp.array[wp.int32],
    output: wp.array[wp.transform],
):
    tid = wp.tid()
    wp.atomic_add(output, indices[tid], vals[tid])


@wp.kernel
def _accum_2d_kernel(
    data: wp.array[wp.float32],
    row_idx: wp.array[wp.int32],
    col_idx: wp.array[wp.int32],
    output: wp.array2d[wp.float32],
):
    tid = wp.tid()
    wp.atomic_add(output, row_idx[tid], col_idx[tid], data[tid])


@wp.kernel
def _accum_3d_kernel(
    data: wp.array[wp.float32],
    i_idx: wp.array[wp.int32],
    j_idx: wp.array[wp.int32],
    k_idx: wp.array[wp.int32],
    output: wp.array3d[wp.float32],
):
    tid = wp.tid()
    wp.atomic_add(output, i_idx[tid], j_idx[tid], k_idx[tid], data[tid])


@wp.kernel
def _accum_gather_square_kernel(
    x: wp.array[wp.float32],
    indices: wp.array[wp.int32],
    weights: wp.array[wp.float32],
    out: wp.array[wp.float32],
):
    tid = wp.tid()
    v = x[indices[tid]]
    out[tid] = v * weights[tid]


@wp.kernel
def _accum_gather_vec3_kernel(
    x: wp.array[wp.vec3],
    indices: wp.array[wp.int32],
    weights: wp.array[wp.float32],
    out: wp.array[wp.float32],
):
    tid = wp.tid()
    v = x[indices[tid]]
    out[tid] = wp.dot(v, v) * weights[tid]


@wp.kernel
def _accum_mixed_fallback_kernel(
    f32_vals: wp.array[wp.float32],
    f64_vals: wp.array[wp.float64],
    indices: wp.array[wp.int32],
    out_f32_add: wp.array[wp.float32],
    out_f64_add: wp.array[wp.float64],
    out_f32_max: wp.array[wp.float32],
):
    tid = wp.tid()
    idx = indices[tid]
    wp.atomic_add(out_f32_add, idx, f32_vals[tid])
    wp.atomic_add(out_f64_add, idx, f64_vals[tid])
    wp.atomic_max(out_f32_max, idx, f32_vals[tid])


@wp.kernel
def _accum_with_counter_kernel(
    vals: wp.array[wp.float32],
    indices: wp.array[wp.int32],
    counter: wp.array[wp.int32],
    log_vals: wp.array[wp.float32],
    accum_out: wp.array[wp.float32],
):
    tid = wp.tid()
    v = vals[tid]
    if v > 0.0:
        slot = wp.atomic_add(counter, 0, 1)
        log_vals[slot] = v
        wp.atomic_add(accum_out, indices[tid], v)


@wp.kernel(
    module="unique",
    module_options={
        "deterministic": wp.DeterministicMode.EXACT_ACCUM,
    },
)
def _dynamic_loop_scatter_kernel(
    loop_counts: wp.array[wp.int32],
    vals: wp.array[wp.float32],
    out: wp.array[wp.float32],
):
    tid = wp.tid()
    n_iters = loop_counts[tid]
    base_val = vals[tid]
    out_len = out.shape[0]
    for k in range(n_iters):
        dst = (tid + k * 7) % out_len
        wp.atomic_add(out, dst, base_val)


@wp.kernel
def _accum_two_targets_kernel(
    vals_a: wp.array[wp.float32],
    vals_b: wp.array[wp.float16],
    idx_a: wp.array[wp.int32],
    idx_b: wp.array[wp.int32],
    out_a: wp.array[wp.float32],
    out_b: wp.array[wp.float16],
):
    tid = wp.tid()
    wp.atomic_add(out_a, idx_a[tid], vals_a[tid])
    wp.atomic_add(out_b, idx_b[tid], vals_b[tid])


def test_superaccum_basic_all_devices(test, device):
    """Verify EXACT_ACCUM kernels execute on both CPU fallback and CUDA devices."""
    n = 256
    out_size = 8
    rng = np.random.default_rng(42)
    # Exact dyadic values avoid order-dependent rounding on the sequential CPU fallback.
    data_np = (rng.integers(-8, 9, size=n) * 0.25).astype(np.float32)
    indices_np = rng.integers(0, out_size, size=n, dtype=np.int32)
    init_np = (rng.integers(-4, 5, size=out_size) * 0.5).astype(np.float32)

    data = wp.array(data_np, dtype=wp.float32, device=device)
    indices = wp.array(indices_np, dtype=wp.int32, device=device)
    output = wp.array(init_np, dtype=wp.float32, device=device)

    wp.launch(_accum_f32_scatter_kernel, dim=n, inputs=[data, indices], outputs=[output], device=device)

    expected = init_np.astype(np.float64)
    np.add.at(expected, indices_np, data_np.astype(np.float64))
    np.testing.assert_array_equal(output.numpy(), expected.astype(np.float32))


def test_superaccum_ieee_rounding_and_cancellation(test, device):
    """Verify exact IEEE 754 ties-to-even rounding, cancellation, subnormals, overflow, and specials."""
    eps = np.float32(2.0**-23)
    half_eps = np.float32(2.0**-24)
    tiny_sticky = np.float32(2.0**-40)
    min_subnormal = np.frombuffer(struct.pack("<I", 0x00000001), dtype=np.float32)[0]
    max_subnormal = np.frombuffer(struct.pack("<I", 0x007FFFFF), dtype=np.float32)[0]
    min_normal = np.frombuffer(struct.pack("<I", 0x00800000), dtype=np.float32)[0]
    flt_max = np.frombuffer(struct.pack("<I", 0x7F7FFFFF), dtype=np.float32)[0]
    half_ulp_max = np.float32(2.0**103)

    # Each case: (init_val, updates, expected_f32_or_predicate)
    cases = [
        # Ties-to-even: 1.0 + eps/2 == 1.0 (even LSB stays 0)
        (np.float32(0.0), [np.float32(1.0), half_eps], np.float32(1.0)),
        # Sticky bit breaks tie upward: 1.0 + eps/2 + 2^-40 == 1.0 + eps
        (np.float32(0.0), [np.float32(1.0), half_eps, tiny_sticky], np.float32(1.0 + eps)),
        # Ties-to-even upward: 1.0 + 3*eps/2 == 1.0 + 2*eps
        (np.float32(0.0), [np.float32(1.0), eps, half_eps], np.float32(1.0 + np.float32(2.0) * eps)),
        # Negative symmetry: -(1.0 + eps/2) == -1.0
        (np.float32(0.0), [np.float32(-1.0), -half_eps], np.float32(-1.0)),
        # Negative sticky bit breaks tie away from zero: -(1.0 + eps/2 + 2^-40) == -(1.0 + eps)
        (np.float32(0.0), [np.float32(-1.0), -half_eps, -tiny_sticky], np.float32(-(1.0 + eps))),
        # Catastrophic cancellation: 1e20 + 1.0 - 1e20 == 1.0
        (np.float32(0.0), [np.float32(1e20), np.float32(1.0), np.float32(-1e20)], np.float32(1.0)),
        # Wide-exponent cancellation spanning >200 bits: 1e30 + 1e-30 - 1e30 == 1e-30
        (np.float32(0.0), [np.float32(1e30), np.float32(1e-30), np.float32(-1e30)], np.float32(1e-30)),
        # Subnormal boundary: 2^-126 - 2^-149 == max_subnormal
        (np.float32(0.0), [min_normal, -min_subnormal], max_subnormal),
        # Subnormal -> normal transition: max_subnormal + 2^-149 == 2^-126
        (np.float32(0.0), [max_subnormal, min_subnormal], min_normal),
        # Overflow to +Inf and -Inf
        (np.float32(0.0), [np.float32(3.4e38), np.float32(3.4e38)], np.float32(np.inf)),
        (np.float32(0.0), [np.float32(-3.4e38), np.float32(-3.4e38)], np.float32(-np.inf)),
        # Exact overflow boundary tie: FLT_MAX + 2^103 == +Inf
        (np.float32(0.0), [flt_max, half_ulp_max], np.float32(np.inf)),
        # Exact cancellation with non-zero negative init -> +0.0
        (np.float32(-1.0), [np.float32(1.0)], np.float32(0.0)),
        # Specials
        (np.float32(0.0), [np.float32(np.nan), np.float32(1.0)], "nan"),
        (np.float32(0.0), [np.float32(np.inf), np.float32(1.0)], np.float32(np.inf)),
        (np.float32(0.0), [np.float32(-np.inf), np.float32(1.0)], np.float32(-np.inf)),
        (np.float32(0.0), [np.float32(np.inf), np.float32(-np.inf)], "nan"),
        (np.float32(np.inf), [np.float32(-np.inf)], "nan"),
        (np.float32(-np.inf), [np.float32(np.inf)], "nan"),
        (np.float32(np.nan), [np.float32(1.0)], "nan"),
        (np.float32(np.inf), [np.float32(1.0)], np.float32(np.inf)),
    ]

    init_np = np.array([c[0] for c in cases], dtype=np.float32)
    flat_vals = []
    flat_idx = []
    for case_i, (_, updates, _) in enumerate(cases):
        for v in updates:
            flat_vals.append(v)
            flat_idx.append(case_i)

    data = wp.array(np.array(flat_vals, dtype=np.float32), dtype=wp.float32, device=device)
    indices = wp.array(np.array(flat_idx, dtype=np.int32), dtype=wp.int32, device=device)
    output = wp.array(init_np, dtype=wp.float32, device=device)

    wp.launch(_accum_f32_scatter_kernel, dim=len(flat_vals), inputs=[data, indices], outputs=[output], device=device)
    actual = output.numpy()

    for case_i, (_, _, expected) in enumerate(cases):
        if expected == "nan":
            test.assertTrue(np.isnan(actual[case_i]), msg=f"Case {case_i}: expected NaN, got {actual[case_i]}")
        else:
            actual_bits = actual[case_i : case_i + 1].view(np.uint32)[0]
            expected_bits = np.array([expected], dtype=np.float32).view(np.uint32)[0]
            test.assertEqual(
                int(actual_bits),
                int(expected_bits),
                msg=f"Case {case_i}: expected {expected} (0x{expected_bits:08x}), got {actual[case_i]} (0x{actual_bits:08x})",
            )


def test_superaccum_float32_repeatability_and_exact_reference(test, device):
    """Verify 10-run bit-exact repeatability and exact single-rounded IEEE float32 summation."""
    n = 32768
    out_size = 64
    rng = np.random.default_rng(1234)
    # Random float32 values with varying exponents
    data_np = (rng.standard_normal(n) * (2.0 ** rng.integers(-12, 8, size=n))).astype(np.float32)
    indices_np = rng.integers(0, out_size, size=n, dtype=np.int32)
    init_np = rng.standard_normal(out_size).astype(np.float32)

    data = wp.array(data_np, dtype=wp.float32, device=device)
    indices = wp.array(indices_np, dtype=wp.int32, device=device)

    def run_once():
        output = wp.array(init_np, dtype=wp.float32, device=device)
        wp.launch(_accum_f32_scatter_kernel, dim=n, inputs=[data, indices], outputs=[output], device=device)
        return output.numpy().copy()

    result = assert_equal_repeated(run_once, runs=10)

    # Verify exact single-rounded IEEE float32 sum via Python Fraction
    buckets = [[init_np[j]] for j in range(out_size)]
    for v, idx in zip(data_np, indices_np, strict=True):
        buckets[int(idx)].append(v)
    expected = np.array([_exact_round_to_f32(b) for b in buckets], dtype=np.float32)
    np.testing.assert_array_equal(result.view(np.uint32), expected.view(np.uint32))


def test_superaccum_float16(test, device):
    """Verify exact float16 superaccumulator (2 limbs), rounding, overflow, specials, and repeatability."""
    n = 2048
    out_size = 16
    rng = np.random.default_rng(77)
    data_np = (rng.standard_normal(n) * 0.5).astype(np.float16)
    indices_np = rng.integers(0, out_size, size=n, dtype=np.int32)
    init_np = (rng.standard_normal(out_size) * 0.25).astype(np.float16)

    data = wp.array(data_np, dtype=wp.float16, device=device)
    indices = wp.array(indices_np, dtype=wp.int32, device=device)

    def run_once():
        output = wp.array(init_np, dtype=wp.float16, device=device)
        wp.launch(_accum_f16_scatter_kernel, dim=n, inputs=[data, indices], outputs=[output], device=device)
        return output.numpy().copy()

    result = assert_equal_repeated(run_once, runs=10)

    buckets = [[init_np[j]] for j in range(out_size)]
    for v, idx in zip(data_np, indices_np, strict=True):
        buckets[int(idx)].append(v)
    expected = np.array([_exact_round_to_f16(b) for b in buckets], dtype=np.float16)
    np.testing.assert_array_equal(result.view(np.uint16), expected.view(np.uint16))

    # Explicit float16 rounding, subnormal, overflow, and specials checks
    f16_eps = np.float16(2.0**-10)
    f16_half_eps = np.float16(2.0**-11)
    f16_min_subnormal = np.frombuffer(struct.pack("<H", 0x0001), dtype=np.float16)[0]
    f16_max_subnormal = np.frombuffer(struct.pack("<H", 0x03FF), dtype=np.float16)[0]
    f16_min_normal = np.frombuffer(struct.pack("<H", 0x0400), dtype=np.float16)[0]
    f16_max = np.frombuffer(struct.pack("<H", 0x7BFF), dtype=np.float16)[0]
    f16_half_ulp_max = np.float16(16.0)

    edge_cases = [
        # Ties-to-even: 1.0 + 2^-11 == 1.0
        (np.float16(0.0), [np.float16(1.0), f16_half_eps], np.float16(1.0)),
        # Sticky bit breaks tie upward: 1.0 + 2^-11 + 2^-24 == 1.0 + 2^-10
        (np.float16(0.0), [np.float16(1.0), f16_half_eps, f16_min_subnormal], np.float16(1.0 + f16_eps)),
        # Subnormal -> normal transition
        (np.float16(0.0), [f16_max_subnormal, f16_min_subnormal], f16_min_normal),
        # Overflow to +Inf and -Inf
        (np.float16(0.0), [np.float16(40000.0), np.float16(40000.0)], np.float16(np.inf)),
        (np.float16(0.0), [np.float16(-40000.0), np.float16(-40000.0)], np.float16(-np.inf)),
        # Exact overflow boundary tie: 65504 + 16 == +Inf
        (np.float16(0.0), [f16_max, f16_half_ulp_max], np.float16(np.inf)),
        # Specials
        (np.float16(0.0), [np.float16(np.nan), np.float16(1.0)], "nan"),
        (np.float16(0.0), [np.float16(np.inf), np.float16(1.0)], np.float16(np.inf)),
        (np.float16(0.0), [np.float16(-np.inf), np.float16(1.0)], np.float16(-np.inf)),
        (np.float16(0.0), [np.float16(np.inf), np.float16(-np.inf)], "nan"),
        (np.float16(np.inf), [np.float16(-np.inf)], "nan"),
        (np.float16(np.nan), [np.float16(1.0)], "nan"),
    ]

    edge_init = np.array([c[0] for c in edge_cases], dtype=np.float16)
    edge_vals = []
    edge_idx = []
    for case_i, (_, updates, _) in enumerate(edge_cases):
        for v in updates:
            edge_vals.append(v)
            edge_idx.append(case_i)

    edge_out = wp.array(edge_init, dtype=wp.float16, device=device)
    wp.launch(
        _accum_f16_scatter_kernel,
        dim=len(edge_vals),
        inputs=[
            wp.array(np.array(edge_vals, dtype=np.float16), dtype=wp.float16, device=device),
            wp.array(np.array(edge_idx, dtype=np.int32), dtype=wp.int32, device=device),
        ],
        outputs=[edge_out],
        device=device,
    )
    edge_actual = edge_out.numpy()

    for case_i, (_, _, exp_val) in enumerate(edge_cases):
        if exp_val == "nan":
            test.assertTrue(
                np.isnan(edge_actual[case_i]), msg=f"f16 case {case_i}: expected NaN, got {edge_actual[case_i]}"
            )
        else:
            actual_bits = edge_actual[case_i : case_i + 1].view(np.uint16)[0]
            expected_bits = np.array([exp_val], dtype=np.float16).view(np.uint16)[0]
            test.assertEqual(
                int(actual_bits),
                int(expected_bits),
                msg=(
                    f"f16 case {case_i}: expected {exp_val} (0x{expected_bits:04x}), "
                    f"got {edge_actual[case_i]} (0x{actual_bits:04x})"
                ),
            )


def test_superaccum_bfloat16(test, device):
    """Verify exact single-rounded bfloat16 superaccumulator (no double rounding) and overflow NaN."""
    # Verify single rounding to bfloat16 rather than double rounding through float32:
    # 1.0 + 2^-8 + 2^-40 loses 2^-40 if rounded to float32 first (tying to even down to 1.0),
    # whereas direct exact rounding to bfloat16 sees the sticky bit and rounds up to 1.0 + 2^-7.
    vals_f32 = np.array(
        [
            1.0,
            2.0**-8,
            2.0**-40,  # case 0: sticky bit breaks tie upward to 1.0 + 2^-7 (single rounding)
            1.0,
            2.0**-8,  # case 1: exact halfway tie rounds to even (1.0)
            1e20,
            1.0,
            -1e20,  # case 2: catastrophic cancellation -> 1.0
        ],
        dtype=np.float32,
    )
    # Every value above is an exact power of two or integer <= 2^7, so representable exactly in bfloat16
    idx_np = np.array([0, 0, 0, 1, 1, 2, 2, 2], dtype=np.int32)
    init_np = np.zeros(3, dtype=np.float32)

    data = wp.array(vals_f32, dtype=wp.bfloat16, device=device)
    indices = wp.array(idx_np, dtype=wp.int32, device=device)

    def run_once():
        output = wp.array(init_np, dtype=wp.bfloat16, device=device)
        wp.launch(
            _accum_bf16_scatter_kernel, dim=len(vals_f32), inputs=[data, indices], outputs=[output], device=device
        )
        return output.numpy().copy()

    result = assert_equal_repeated(run_once, runs=10)
    result_f32 = _bfloat16_numpy_to_float32(result)

    expected_bits = np.array(
        [
            _exact_round_to_bf16_bits([1.0, 2.0**-8, 2.0**-40]),
            _exact_round_to_bf16_bits([1.0, 2.0**-8]),
            _exact_round_to_bf16_bits([1e20, 1.0, -1e20]),
        ],
        dtype=np.uint16,
    )
    np.testing.assert_array_equal(result_f32.view(np.uint32) >> np.uint32(16), expected_bits.astype(np.uint32))

    # Verify limb overflow on bfloat16 writes canonical QNAN (0x7FC0) and clears dirty limbs.
    stream = wp.Stream(device)
    with wp.ScopedStream(stream):
        limbs_np = np.zeros((wp_deterministic.DETERMINISTIC_ACCUM_LIMBS_F32, 3), dtype=np.uint64)
        limbs_np[4, 0] = np.uint64((1 << 62) - 1)
        limbs_np[4, 1] = np.uint64((1 << 64) - (1 << 62) + 1)
        limbs = wp.array(limbs_np, dtype=wp.uint64, device=device)
        flags = wp.zeros(3, dtype=wp.uint32, device=device)
        stream._det_accum_pool = [(limbs, flags)]

        ovf_vals = wp.array(np.array([1.0, -1.0, 2.5], dtype=np.float32), dtype=wp.bfloat16, device=device)
        ovf_idx = wp.array(np.array([0, 1, 2], dtype=np.int32), dtype=wp.int32, device=device)
        ovf_out = wp.zeros(3, dtype=wp.bfloat16, device=device)
        wp.launch(_accum_bf16_scatter_kernel, dim=3, inputs=[ovf_vals, ovf_idx], outputs=[ovf_out], device=device)

        ovf_bits = _bfloat16_numpy_to_float32(ovf_out.numpy()).view(np.uint32) >> np.uint32(16)
        expected_ovf = np.array([0x7FC0, 0x7FC0, _exact_round_to_bf16_bits([2.5])], dtype=np.uint32)
        np.testing.assert_array_equal(ovf_bits, expected_ovf)
        test.assertTrue(np.all(limbs.numpy() == 0))
        test.assertTrue(np.all(flags.numpy() == 0))


def test_superaccum_composites(test, device):
    """Verify EXACT_ACCUM on vec3, mat33, quat, and transform types (including atomic_sub)."""
    n = 1024
    out_size = 8
    rng = np.random.default_rng(303)
    indices_np = rng.integers(0, out_size, size=n, dtype=np.int32)
    indices = wp.array(indices_np, dtype=wp.int32, device=device)

    # vec3 (add + sub)
    v_add_np = rng.standard_normal((n, 3)).astype(np.float32)
    v_sub_np = rng.standard_normal((n, 3)).astype(np.float32)
    v_init_np = rng.standard_normal((out_size, 3)).astype(np.float32)
    v_add = wp.array(v_add_np, dtype=wp.vec3, device=device)
    v_sub = wp.array(v_sub_np, dtype=wp.vec3, device=device)

    def run_vec3():
        out = wp.array(v_init_np, dtype=wp.vec3, device=device)
        wp.launch(_accum_vec3_add_sub_kernel, dim=n, inputs=[v_add, v_sub, indices], outputs=[out], device=device)
        return out.numpy().copy()

    v_res = assert_equal_repeated(run_vec3, runs=5)
    v_ref = v_init_np.astype(np.float64)
    np.add.at(v_ref, indices_np, v_add_np.astype(np.float64) - v_sub_np.astype(np.float64))
    np.testing.assert_array_equal(v_res.view(np.uint32), v_ref.astype(np.float32).view(np.uint32))

    # mat33
    m_np = rng.standard_normal((n, 3, 3)).astype(np.float32)
    m_init_np = rng.standard_normal((out_size, 3, 3)).astype(np.float32)
    m_arr = wp.array(m_np, dtype=wp.mat33, device=device)

    def run_mat33():
        out = wp.array(m_init_np, dtype=wp.mat33, device=device)
        wp.launch(_accum_mat33_kernel, dim=n, inputs=[m_arr, indices], outputs=[out], device=device)
        return out.numpy().copy()

    m_res = assert_equal_repeated(run_mat33, runs=5)
    m_ref = m_init_np.astype(np.float64)
    np.add.at(m_ref, indices_np, m_np.astype(np.float64))
    np.testing.assert_array_equal(m_res.view(np.uint32), m_ref.astype(np.float32).view(np.uint32))

    # quat
    q_np = rng.standard_normal((n, 4)).astype(np.float32)
    q_arr = wp.array(q_np, dtype=wp.quat, device=device)
    q_out = wp.zeros(out_size, dtype=wp.quat, device=device)
    wp.launch(_accum_quat_kernel, dim=n, inputs=[q_arr, indices], outputs=[q_out], device=device)
    q_ref = np.zeros((out_size, 4), dtype=np.float64)
    np.add.at(q_ref, indices_np, q_np.astype(np.float64))
    np.testing.assert_array_equal(q_out.numpy().view(np.uint32), q_ref.astype(np.float32).view(np.uint32))

    # transform
    t_np = rng.standard_normal((n, 7)).astype(np.float32)
    t_arr = wp.array(t_np, dtype=wp.transform, device=device)
    t_out = wp.zeros(out_size, dtype=wp.transform, device=device)
    wp.launch(_accum_transform_kernel, dim=n, inputs=[t_arr, indices], outputs=[t_out], device=device)
    t_ref = np.zeros((out_size, 7), dtype=np.float64)
    np.add.at(t_ref, indices_np, t_np.astype(np.float64))
    np.testing.assert_array_equal(t_out.numpy().view(np.uint32), t_ref.astype(np.float32).view(np.uint32))


def test_superaccum_2d_3d_and_strided_views(test, device):
    """Verify 2D/3D arrays, non-zero initial values, and zero gap corruption on strided views."""
    n = 1024
    rng = np.random.default_rng(404)
    data_np = rng.standard_normal(n).astype(np.float32)
    data = wp.array(data_np, dtype=wp.float32, device=device)

    # 2D array with non-zero init
    rows, cols = 6, 8
    r_np = rng.integers(0, rows, size=n, dtype=np.int32)
    c_np = rng.integers(0, cols, size=n, dtype=np.int32)
    init_2d = rng.standard_normal((rows, cols)).astype(np.float32)
    out_2d = wp.array(init_2d, dtype=wp.float32, device=device)
    wp.launch(
        _accum_2d_kernel,
        dim=n,
        inputs=[data, wp.array(r_np, dtype=wp.int32, device=device), wp.array(c_np, dtype=wp.int32, device=device)],
        outputs=[out_2d],
        device=device,
    )
    ref_2d = init_2d.astype(np.float64)
    np.add.at(ref_2d, (r_np, c_np), data_np.astype(np.float64))
    np.testing.assert_array_equal(out_2d.numpy().view(np.uint32), ref_2d.astype(np.float32).view(np.uint32))

    # 3D array with non-zero init
    d0, d1, d2 = 3, 4, 5
    i_np = rng.integers(0, d0, size=n, dtype=np.int32)
    j_np = rng.integers(0, d1, size=n, dtype=np.int32)
    k_np = rng.integers(0, d2, size=n, dtype=np.int32)
    init_3d = rng.standard_normal((d0, d1, d2)).astype(np.float32)
    out_3d = wp.array(init_3d, dtype=wp.float32, device=device)
    wp.launch(
        _accum_3d_kernel,
        dim=n,
        inputs=[
            data,
            wp.array(i_np, dtype=wp.int32, device=device),
            wp.array(j_np, dtype=wp.int32, device=device),
            wp.array(k_np, dtype=wp.int32, device=device),
        ],
        outputs=[out_3d],
        device=device,
    )
    ref_3d = init_3d.astype(np.float64)
    np.add.at(ref_3d, (i_np, j_np, k_np), data_np.astype(np.float64))
    np.testing.assert_array_equal(out_3d.numpy().view(np.uint32), ref_3d.astype(np.float32).view(np.uint32))

    # 1D strided view: base[::2] must not modify odd gap elements.
    sentinel = np.float32(-9876.5)
    base_np = np.full(32, sentinel, dtype=np.float32)
    base_np[::2] = np.arange(16, dtype=np.float32)
    base = wp.array(base_np, dtype=wp.float32, device=device)
    view_1d = base[::2]
    idx_1d = rng.integers(0, 16, size=n, dtype=np.int32)
    wp.launch(
        _accum_f32_scatter_kernel,
        dim=n,
        inputs=[data, wp.array(idx_1d, dtype=wp.int32, device=device)],
        outputs=[view_1d],
        device=device,
    )
    after_1d = base.numpy()
    np.testing.assert_array_equal(after_1d[1::2], np.full(16, sentinel, dtype=np.float32))
    ref_1d = base_np[::2].astype(np.float64)
    np.add.at(ref_1d, idx_1d, data_np.astype(np.float64))
    np.testing.assert_array_equal(after_1d[::2].view(np.uint32), ref_1d.astype(np.float32).view(np.uint32))

    # 2D strided view: base[:, ::2] must not modify odd columns.
    base2d_np = np.full((6, 8), sentinel, dtype=np.float32)
    base2d_np[:, ::2] = 1.5
    base2d = wp.array(base2d_np, dtype=wp.float32, device=device)
    view_2d = base2d[:, ::2]
    r2_np = rng.integers(0, 6, size=n, dtype=np.int32)
    c2_np = rng.integers(0, 4, size=n, dtype=np.int32)
    wp.launch(
        _accum_2d_kernel,
        dim=n,
        inputs=[data, wp.array(r2_np, dtype=wp.int32, device=device), wp.array(c2_np, dtype=wp.int32, device=device)],
        outputs=[view_2d],
        device=device,
    )
    after_2d = base2d.numpy()
    np.testing.assert_array_equal(after_2d[:, 1::2], np.full((6, 4), sentinel, dtype=np.float32))
    ref_s2d = base2d_np[:, ::2].astype(np.float64)
    np.add.at(ref_s2d, (r2_np, c2_np), data_np.astype(np.float64))
    np.testing.assert_array_equal(after_2d[:, ::2].view(np.uint32), ref_s2d.astype(np.float32).view(np.uint32))


def test_superaccum_atomic_sub(test, device):
    """Verify atomic_sub negation path in EXACT_ACCUM mode."""
    n = 4096
    out_size = 16
    rng = np.random.default_rng(505)
    data_np = rng.standard_normal(n).astype(np.float32)
    indices_np = rng.integers(0, out_size, size=n, dtype=np.int32)
    init_np = rng.standard_normal(out_size).astype(np.float32)

    data = wp.array(data_np, dtype=wp.float32, device=device)
    indices = wp.array(indices_np, dtype=wp.int32, device=device)

    def run_once():
        out = wp.array(init_np, dtype=wp.float32, device=device)
        wp.launch(_accum_f32_sub_kernel, dim=n, inputs=[data, indices], outputs=[out], device=device)
        return out.numpy().copy()

    res = assert_equal_repeated(run_once, runs=5)
    ref = init_np.astype(np.float64)
    np.add.at(ref, indices_np, -data_np.astype(np.float64))
    np.testing.assert_array_equal(res.view(np.uint32), ref.astype(np.float32).view(np.uint32))


def test_superaccum_tape_backward(test, device):
    """Verify Tape.backward() gradient accumulation in EXACT_ACCUM mode."""
    n = 8192
    m = 32
    rng = np.random.default_rng(606)
    x_np = rng.standard_normal(m).astype(np.float32)
    idx_np = rng.integers(0, m, size=n, dtype=np.int32)
    w_np = rng.standard_normal(n).astype(np.float32)
    adj_out_np = rng.standard_normal(n).astype(np.float32)

    indices = wp.array(idx_np, dtype=wp.int32, device=device)
    weights = wp.array(w_np, dtype=wp.float32, device=device)

    def run_scalar_backward():
        x = wp.array(x_np, dtype=wp.float32, device=device, requires_grad=True)
        out = wp.zeros(n, dtype=wp.float32, device=device, requires_grad=True)
        tape = wp.Tape()
        with tape:
            wp.launch(_accum_gather_square_kernel, dim=n, inputs=[x, indices, weights], outputs=[out], device=device)
        tape.backward(grads={out: wp.array(adj_out_np, dtype=wp.float32, device=device)})
        return x.grad.numpy().copy()

    grad_res = assert_equal_repeated(run_scalar_backward, runs=10)
    grad_ref = np.zeros(m, dtype=np.float64)
    # d(v * w)/dv = w; each thread contributes float32(w[t] * adj_out[t]).
    np.add.at(grad_ref, idx_np, (w_np * adj_out_np).astype(np.float64))
    np.testing.assert_array_equal(grad_res.view(np.uint32), grad_ref.astype(np.float32).view(np.uint32))

    # vec3 backward: d(dot(v, v) * w)/dv = 2 * w * adj_out * v
    xv_np = rng.standard_normal((m, 3)).astype(np.float32)

    def run_vec3_backward():
        xv = wp.array(xv_np, dtype=wp.vec3, device=device, requires_grad=True)
        out = wp.zeros(n, dtype=wp.float32, device=device, requires_grad=True)
        tape = wp.Tape()
        with tape:
            wp.launch(_accum_gather_vec3_kernel, dim=n, inputs=[xv, indices, weights], outputs=[out], device=device)
        tape.backward(grads={out: wp.array(adj_out_np, dtype=wp.float32, device=device)})
        return xv.grad.numpy().copy()

    vgrad_res = assert_equal_repeated(run_vec3_backward, runs=5)
    vgrad_ref = np.zeros((m, 3), dtype=np.float64)
    scale = (2.0 * w_np.astype(np.float64) * adj_out_np.astype(np.float64))[:, None]
    np.add.at(vgrad_ref, idx_np, scale * xv_np[idx_np].astype(np.float64))
    np.testing.assert_allclose(vgrad_res, vgrad_ref.astype(np.float32), rtol=1e-5, atol=1e-5)


def test_superaccum_mixed_fallbacks_and_counter(test, device):
    """Verify EXACT_ACCUM composes with float64/max fallbacks and two-pass counters in one kernel."""
    n = 2048
    out_size = 16
    rng = np.random.default_rng(707)
    f32_np = rng.standard_normal(n).astype(np.float32)
    f64_np = rng.standard_normal(n).astype(np.float64)
    idx_np = rng.integers(0, out_size, size=n, dtype=np.int32)

    f32_arr = wp.array(f32_np, dtype=wp.float32, device=device)
    f64_arr = wp.array(f64_np, dtype=wp.float64, device=device)
    idx_arr = wp.array(idx_np, dtype=wp.int32, device=device)

    def run_mixed():
        out_f32_add = wp.zeros(out_size, dtype=wp.float32, device=device)
        out_f64_add = wp.zeros(out_size, dtype=wp.float64, device=device)
        out_f32_max = wp.full(out_size, -1e30, dtype=wp.float32, device=device)
        wp.launch(
            _accum_mixed_fallback_kernel,
            dim=n,
            inputs=[f32_arr, f64_arr, idx_arr],
            outputs=[out_f32_add, out_f64_add, out_f32_max],
            device=device,
        )
        return out_f32_add.numpy().copy(), out_f64_add.numpy().copy(), out_f32_max.numpy().copy()

    f32_res, f64_res, max_res = assert_equal_repeated(run_mixed, runs=5)
    ref_f32 = np.zeros(out_size, dtype=np.float64)
    np.add.at(ref_f32, idx_np, f32_np.astype(np.float64))
    ref_max = np.full(out_size, -1e30, dtype=np.float32)
    np.maximum.at(ref_max, idx_np, f32_np)
    np.testing.assert_array_equal(f32_res.view(np.uint32), ref_f32.astype(np.float32).view(np.uint32))
    np.testing.assert_array_equal(max_res, ref_max)
    # Fallback float64 addition uses GPU_TO_GPU sequential thread-id reduction order.
    ref_f64 = np.zeros(out_size, dtype=np.float64)
    seen_f64 = np.zeros(out_size, dtype=bool)
    for v, idx in zip(f64_np, idx_np, strict=True):
        j = int(idx)
        if not seen_f64[j]:
            ref_f64[j] = v
            seen_f64[j] = True
        else:
            ref_f64[j] = np.float64(ref_f64[j] + v)
    for j in range(out_size):
        if seen_f64[j]:
            ref_f64[j] = np.float64(0.0) + ref_f64[j]
    np.testing.assert_array_equal(f64_res.view(np.uint64), ref_f64.view(np.uint64))

    # Two-pass counter + EXACT_ACCUM in the same kernel (phase 0 must not accumulate).
    def run_with_counter():
        ctr = wp.zeros(1, dtype=wp.int32, device=device)
        log_vals = wp.zeros(n, dtype=wp.float32, device=device)
        accum_out = wp.zeros(out_size, dtype=wp.float32, device=device)
        wp.launch(
            _accum_with_counter_kernel,
            dim=n,
            inputs=[f32_arr, idx_arr],
            outputs=[ctr, log_vals, accum_out],
            device=device,
        )
        return ctr.numpy().copy(), log_vals.numpy().copy(), accum_out.numpy().copy()

    ctr_res, log_res, accum_res = assert_equal_repeated(run_with_counter, runs=5)
    pos_mask = f32_np > 0.0
    pos_count = int(np.sum(pos_mask))
    test.assertEqual(int(ctr_res[0]), pos_count)
    np.testing.assert_array_equal(log_res[:pos_count].view(np.uint32), f32_np[pos_mask].view(np.uint32))
    np.testing.assert_array_equal(
        log_res[pos_count:].view(np.uint32),
        np.zeros(n - pos_count, dtype=np.float32).view(np.uint32),
    )
    ref_pos = np.zeros(out_size, dtype=np.float64)
    np.add.at(ref_pos, idx_np[pos_mask], f32_np[pos_mask].astype(np.float64))
    np.testing.assert_array_equal(accum_res.view(np.uint32), ref_pos.astype(np.float32).view(np.uint32))


def test_superaccum_dynamic_loop_cuda_graph_replay(test, device):
    """Verify 1M-thread data-dependent loops with default deterministic_max_records=0 under CUDA graph capture and replay."""
    n_threads = 1_000_000
    out_size = 1024
    rng = np.random.default_rng(2308)

    # Data-dependent loop counts: mostly small, with hot threads emitting up to 96 updates without record-cap tuning.
    loop_counts_np = rng.integers(1, 5, size=n_threads, dtype=np.int32)
    loop_counts_np[:256] = 96
    vals_np = (rng.standard_normal(n_threads) * 0.01).astype(np.float32)

    loop_counts = wp.array(loop_counts_np, dtype=wp.int32, device=device)
    vals = wp.array(vals_np, dtype=wp.float32, device=device)
    out = wp.zeros(out_size, dtype=wp.float32, device=device)

    wp.load_module(module=_dynamic_loop_scatter_kernel.module, device=device)
    # Warm-up launch outside capture
    wp.launch(_dynamic_loop_scatter_kernel, dim=n_threads, inputs=[loop_counts, vals], outputs=[out], device=device)
    eager_res = out.numpy().copy()
    out.zero_()

    with wp.ScopedCapture(device, force_module_load=False) as capture:
        wp.launch(
            _dynamic_loop_scatter_kernel,
            dim=n_threads,
            inputs=[loop_counts, vals],
            outputs=[out],
            device=device,
        )

    test.assertGreater(len(capture.graph._deterministic_buffer_refs), 0)
    test.assertTrue(any(getattr(ref, "dtype", None) is wp.uint64 for ref in capture.graph._deterministic_buffer_refs))
    test.assertTrue(any(getattr(ref, "dtype", None) is wp.uint32 for ref in capture.graph._deterministic_buffer_refs))
    gc.collect()

    replays = []
    for _ in range(5):
        out.zero_()
        wp.capture_launch(capture.graph)
        replays.append(out.numpy().copy())

    for i, r in enumerate(replays):
        np.testing.assert_array_equal(
            r.view(np.uint32),
            eager_res.view(np.uint32),
            err_msg=f"Graph replay {i} differed from eager EXACT_ACCUM launch",
        )

    # Verify against exact float64 host reference
    ref = np.zeros(out_size, dtype=np.float64)
    max_iters = int(loop_counts_np.max())
    tids = np.arange(n_threads, dtype=np.int64)
    for k in range(max_iters):
        active = loop_counts_np > k
        if not np.any(active):
            break
        dsts = (tids[active] + k * 7) % out_size
        np.add.at(ref, dsts, vals_np[active].astype(np.float64))
    np.testing.assert_array_equal(eager_res.view(np.uint32), ref.astype(np.float32).view(np.uint32))


def test_superaccum_stream_cache_reuse_across_sizes_and_dtypes(test, device):
    """Verify in-place finalize clearing, pool reuse across sizes/dtypes, and pool retention cap."""
    stream = wp.Stream(device)
    base8 = np.array([1e20, -1e20, 3.25, np.inf, np.nan, -1e-20, 7.5, -0.5], dtype=np.float32)
    vals_big = np.tile(base8, 512)
    idx_big = np.arange(len(vals_big), dtype=np.int32) % 2048
    ref_big = np.tile(base8 + base8, 256)
    non_nan = (np.arange(2048) % 8) != 4

    vals_small = np.array([1.25, -0.5, 2.0, 0.75] * 64, dtype=np.float32)
    idx_small = np.arange(len(vals_small), dtype=np.int32) % 64
    ref_small = np.zeros(64, dtype=np.float64)
    np.add.at(ref_small, idx_small, vals_small.astype(np.float64))

    with wp.ScopedStream(stream):
        # 1. Large launch with mixed magnitudes and nonfinite entries
        out_big = wp.zeros(2048, dtype=wp.float32, device=device)
        wp.launch(
            _accum_f32_scatter_kernel,
            dim=len(vals_big),
            inputs=[wp.array(vals_big, device=device), wp.array(idx_big, device=device)],
            outputs=[out_big],
            device=device,
        )
        got_big = out_big.numpy()
        test.assertTrue(np.all(np.isnan(got_big[4::8])))
        np.testing.assert_array_equal(got_big[non_nan].view(np.uint32), ref_big[non_nan].view(np.uint32))
        pool = getattr(stream, "_det_accum_pool", [])
        test.assertEqual(len(pool), 1)
        test.assertEqual(pool[0][0].shape, (wp_deterministic.DETERMINISTIC_ACCUM_LIMBS_F32, 2048))
        reused_ptrs = (pool[0][0].ptr, pool[0][1].ptr)

        # 2. Smaller launch reusing the same pooled buffer with a different SoA stride.
        out_small = wp.zeros(64, dtype=wp.float32, device=device)
        wp.launch(
            _accum_f32_scatter_kernel,
            dim=len(vals_small),
            inputs=[wp.array(vals_small, device=device), wp.array(idx_small, device=device)],
            outputs=[out_small],
            device=device,
        )
        got_small = out_small.numpy()
        np.testing.assert_array_equal(got_small.view(np.uint32), ref_small.astype(np.float32).view(np.uint32))
        test.assertEqual(len(stream._det_accum_pool), 1)
        test.assertEqual((stream._det_accum_pool[0][0].ptr, stream._det_accum_pool[0][1].ptr), reused_ptrs)

        # 3. Switch to float16 on the same stream, then grow beyond original size in float32
        vals_f16 = np.array([0.5, 1.5, -0.25, 2.0] * 32, dtype=np.float16)
        idx_f16 = np.arange(len(vals_f16), dtype=np.int32) % 32
        out_f16 = wp.zeros(32, dtype=wp.float16, device=device)
        wp.launch(
            _accum_f16_scatter_kernel,
            dim=len(vals_f16),
            inputs=[wp.array(vals_f16, dtype=wp.float16, device=device), wp.array(idx_f16, device=device)],
            outputs=[out_f16],
            device=device,
        )
        ref_f16 = np.zeros(32, dtype=np.float64)
        np.add.at(ref_f16, idx_f16, vals_f16.astype(np.float64))
        np.testing.assert_array_equal(out_f16.numpy().view(np.uint16), ref_f16.astype(np.float16).view(np.uint16))

        # 4. Grow buffer to 4096 scalars and verify exact zeros on untouched indices
        vals_grow = np.array([4.0, -1.5, 0.125, 9.0] * 16, dtype=np.float32)
        idx_grow = (np.arange(len(vals_grow), dtype=np.int32) * 37) % 4096
        out_grow = wp.zeros(4096, dtype=wp.float32, device=device)
        wp.launch(
            _accum_f32_scatter_kernel,
            dim=len(vals_grow),
            inputs=[wp.array(vals_grow, device=device), wp.array(idx_grow, device=device)],
            outputs=[out_grow],
            device=device,
        )
        ref_grow = np.zeros(4096, dtype=np.float64)
        np.add.at(ref_grow, idx_grow, vals_grow.astype(np.float64))
        np.testing.assert_array_equal(out_grow.numpy().view(np.uint32), ref_grow.astype(np.float32).view(np.uint32))

    # 5. Verify per-stream pool retention cap drops buffers exceeding the cap.
    cap_stream = wp.Stream(device)
    old_cap = wp_deterministic._DET_ACCUM_POOL_MAX_BYTES
    wp_deterministic._DET_ACCUM_POOL_MAX_BYTES = 100_000
    try:
        with wp.ScopedStream(cap_stream):
            # 64 float32 scalars -> 4,864 B <= 100,000 B (retained in pool)
            out_fit = wp.zeros(64, dtype=wp.float32, device=device)
            wp.launch(
                _accum_f32_scatter_kernel,
                dim=len(vals_small),
                inputs=[wp.array(vals_small, device=device), wp.array(idx_small, device=device)],
                outputs=[out_fit],
                device=device,
            )
            np.testing.assert_array_equal(out_fit.numpy().view(np.uint32), ref_small.astype(np.float32).view(np.uint32))
            test.assertEqual(len(cap_stream._det_accum_pool), 1)

            # 2048 float32 scalars -> 155,648 B > 100,000 B (dropped on release)
            out_over_cap = wp.zeros(2048, dtype=wp.float32, device=device)
            wp.launch(
                _accum_f32_scatter_kernel,
                dim=len(vals_big),
                inputs=[wp.array(vals_big, device=device), wp.array(idx_big, device=device)],
                outputs=[out_over_cap],
                device=device,
            )
            got_over_cap = out_over_cap.numpy()
            test.assertTrue(np.all(np.isnan(got_over_cap[4::8])))
            np.testing.assert_array_equal(got_over_cap[non_nan].view(np.uint32), ref_big[non_nan].view(np.uint32))
            retained = sum(
                wp_deterministic._accum_pool_entry_bytes(limbs, flags) for limbs, flags in cap_stream._det_accum_pool
            )
            test.assertLessEqual(retained, 100_000)
            test.assertEqual(len(cap_stream._det_accum_pool), 1)
    finally:
        wp_deterministic._DET_ACCUM_POOL_MAX_BYTES = old_cap


def test_superaccum_two_targets_in_one_kernel(test, device):
    """Verify two distinct EXACT_ACCUM target arrays in one kernel acquire disjoint buffers in order."""
    n = 4096
    size_a = 32
    size_b = 16
    rng = np.random.default_rng(808)
    vals_a_np = (rng.standard_normal(n) * (2.0 ** rng.integers(-8, 6, size=n))).astype(np.float32)
    vals_b_np = (rng.standard_normal(n) * 0.25).astype(np.float16)
    idx_a_np = rng.integers(0, size_a, size=n, dtype=np.int32)
    idx_b_np = rng.integers(0, size_b, size=n, dtype=np.int32)
    init_a_np = rng.standard_normal(size_a).astype(np.float32)
    init_b_np = (rng.standard_normal(size_b) * 0.5).astype(np.float16)

    stream = wp.Stream(device)
    with wp.ScopedStream(stream):
        vals_a = wp.array(vals_a_np, dtype=wp.float32, device=device)
        vals_b = wp.array(vals_b_np, dtype=wp.float16, device=device)
        idx_a = wp.array(idx_a_np, dtype=wp.int32, device=device)
        idx_b = wp.array(idx_b_np, dtype=wp.int32, device=device)

        def run_once():
            out_a = wp.array(init_a_np, dtype=wp.float32, device=device)
            out_b = wp.array(init_b_np, dtype=wp.float16, device=device)
            wp.launch(
                _accum_two_targets_kernel,
                dim=n,
                inputs=[vals_a, vals_b, idx_a, idx_b],
                outputs=[out_a, out_b],
                device=device,
            )
            return out_a.numpy().copy(), out_b.numpy().copy()

        res_a, res_b = assert_equal_repeated(run_once, runs=5)
        # Both targets must have acquired distinct entries simultaneously and returned them cleanly.
        test.assertEqual(len(getattr(stream, "_det_accum_pool", ())), 2)

    buckets_a = [[init_a_np[j]] for j in range(size_a)]
    for v, idx in zip(vals_a_np, idx_a_np, strict=True):
        buckets_a[int(idx)].append(v)
    expected_a = np.array([_exact_round_to_f32(b) for b in buckets_a], dtype=np.float32)

    buckets_b = [[init_b_np[j]] for j in range(size_b)]
    for v, idx in zip(vals_b_np, idx_b_np, strict=True):
        buckets_b[int(idx)].append(v)
    expected_b = np.array([_exact_round_to_f16(b) for b in buckets_b], dtype=np.float16)

    np.testing.assert_array_equal(res_a.view(np.uint32), expected_a.view(np.uint32))
    np.testing.assert_array_equal(res_b.view(np.uint16), expected_b.view(np.uint16))


def test_superaccum_exception_discards_dirty_pool_buffer(test, device):
    """Verify an interruption between launch and finalize discards dirty pooled buffers."""
    stream = wp.Stream(device)
    n = 256
    out_size = 16
    vals_dirty = np.full(n, 100.0, dtype=np.float32)
    vals_clean = np.full(n, 1.0, dtype=np.float32)
    idx_np = np.arange(n, dtype=np.int32) % out_size

    with wp.ScopedStream(stream):
        idx = wp.array(idx_np, dtype=wp.int32, device=device)
        d_dirty = wp.array(vals_dirty, dtype=wp.float32, device=device)
        d_clean = wp.array(vals_clean, dtype=wp.float32, device=device)

        # Warm the stream pool with one clean entry of matching size.
        out_warm = wp.zeros(out_size, dtype=wp.float32, device=device)
        wp.launch(_accum_f32_scatter_kernel, dim=n, inputs=[d_clean, idx], outputs=[out_warm], device=device)
        pool_before = list(getattr(stream, "_det_accum_pool", ()))
        test.assertEqual(len(pool_before), 1)
        warmed_ptrs = (pool_before[0][0].ptr, pool_before[0][1].ptr)

        # Simulate a KeyboardInterrupt after the accumulation kernel is enqueued, before finalize.
        orig_finalize = wp_deterministic.run_accum_finalize

        def _interrupt_before_finalize(*_args, **_kwargs):
            raise KeyboardInterrupt("simulated interrupt before finalize")

        out_interrupted = wp.zeros(out_size, dtype=wp.float32, device=device)
        wp_deterministic.run_accum_finalize = _interrupt_before_finalize
        try:
            with test.assertRaises(KeyboardInterrupt):
                wp.launch(
                    _accum_f32_scatter_kernel,
                    dim=n,
                    inputs=[d_dirty, idx],
                    outputs=[out_interrupted],
                    device=device,
                )
        finally:
            wp_deterministic.run_accum_finalize = orig_finalize

        # The dirtied buffer must be discarded rather than returned to the pool.
        pool_after = list(getattr(stream, "_det_accum_pool", ()))
        test.assertEqual(len(pool_after), 0)
        test.assertNotIn(warmed_ptrs, [(limbs.ptr, flags.ptr) for limbs, flags in pool_after])

        wp.synchronize_stream(stream)
        out_next = wp.zeros(out_size, dtype=wp.float32, device=device)
        wp.launch(_accum_f32_scatter_kernel, dim=n, inputs=[d_clean, idx], outputs=[out_next], device=device)
        expected = np.full(out_size, float(n // out_size), dtype=np.float32)
        np.testing.assert_array_equal(out_next.numpy().view(np.uint32), expected.view(np.uint32))


def test_superaccum_interleaved_graph_and_eager_same_stream(test, device):
    """Verify interleaved CUDA graph replay and eager launches on one stream, and external capture guard."""
    n = 2048
    out_size = 32
    rng = np.random.default_rng(909)
    vals_a_np = rng.standard_normal(n).astype(np.float32)
    idx_a_np = rng.integers(0, out_size, size=n, dtype=np.int32)
    vals_b_np = (rng.standard_normal(n) * 3.0).astype(np.float32)
    idx_b_np = rng.integers(0, out_size, size=n, dtype=np.int32)

    stream = wp.Stream(device)
    wp.load_module(module=_accum_f32_scatter_kernel.module, device=device)

    with wp.ScopedStream(stream):
        vals_a = wp.array(vals_a_np, dtype=wp.float32, device=device)
        idx_a = wp.array(idx_a_np, dtype=wp.int32, device=device)
        vals_b = wp.array(vals_b_np, dtype=wp.float32, device=device)
        idx_b = wp.array(idx_b_np, dtype=wp.int32, device=device)
        out_graph = wp.zeros(out_size, dtype=wp.float32, device=device)
        out_eager = wp.zeros(out_size, dtype=wp.float32, device=device)

        # Warm the eager pool on stream before capturing.
        wp.launch(_accum_f32_scatter_kernel, dim=n, inputs=[vals_b, idx_b], outputs=[out_eager], device=device)
        eager_pool_before = [(limbs.ptr, flags.ptr) for limbs, flags in getattr(stream, "_det_accum_pool", ())]
        test.assertEqual(len(eager_pool_before), 1)

        with wp.ScopedCapture(stream=stream, force_module_load=False) as capture:
            wp.launch(_accum_f32_scatter_kernel, dim=n, inputs=[vals_a, idx_a], outputs=[out_graph], device=device)

        # Capture must allocate dedicated graph-owned buffers without touching the eager stream pool.
        eager_pool_after = [(limbs.ptr, flags.ptr) for limbs, flags in getattr(stream, "_det_accum_pool", ())]
        test.assertEqual(eager_pool_after, eager_pool_before)

        buckets_a = [[] for _ in range(out_size)]
        for v, idx in zip(vals_a_np, idx_a_np, strict=True):
            buckets_a[int(idx)].append(v)
        expected_a = np.array([_exact_round_to_f32(b) for b in buckets_a], dtype=np.float32)

        buckets_b = [[] for _ in range(out_size)]
        for v, idx in zip(vals_b_np, idx_b_np, strict=True):
            buckets_b[int(idx)].append(v)
        expected_b = np.array([_exact_round_to_f32(b) for b in buckets_b], dtype=np.float32)

        for _ in range(5):
            out_graph.zero_()
            wp.capture_launch(capture.graph, stream=stream)
            out_eager.zero_()
            wp.launch(_accum_f32_scatter_kernel, dim=n, inputs=[vals_b, idx_b], outputs=[out_eager], device=device)
            np.testing.assert_array_equal(out_graph.numpy().view(np.uint32), expected_a.view(np.uint32))
            np.testing.assert_array_equal(out_eager.numpy().view(np.uint32), expected_b.view(np.uint32))

        # Untracked external CUDA graph capture on an explicit stream (even while
        # a different stream is current) must raise WarpDeterminismError.
        other_stream = wp.Stream(device)
        driver_graph = _CudaDriverGraph(test, stream)
        try:

            def _untracked_accum():
                # sync_enter=False keeps other_stream from joining the driver capture, so only
                # the explicit launch stream is capturing.
                with wp.ScopedStream(other_stream, sync_enter=False):
                    with test.assertRaisesRegex(wp.WarpDeterminismError, "external=True"):
                        wp.launch(
                            _accum_f32_scatter_kernel,
                            dim=n,
                            inputs=[vals_b, idx_b],
                            outputs=[out_eager],
                            device=device,
                            stream=stream,
                        )

            driver_graph.capture(_untracked_accum)
        finally:
            driver_graph.destroy()

        # Wrapping the same external capture with external=True and keeping the
        # returned wp.Graph handle alive supports repeated external replay.
        out_ext = wp.zeros(out_size, dtype=wp.float32, device=device)
        ext_holder = {}
        ext_graph = _CudaDriverGraph(test, stream)
        try:

            def _tracked_external_accum():
                with wp.ScopedStream(other_stream, sync_enter=False):
                    with wp.ScopedCapture(stream=stream, external=True, force_module_load=False) as ext_cap:
                        wp.launch(
                            _accum_f32_scatter_kernel,
                            dim=n,
                            inputs=[vals_a, idx_a],
                            outputs=[out_ext],
                            device=device,
                            stream=stream,
                        )
                    ext_holder["graph"] = ext_cap.graph

            ext_graph.capture(_tracked_external_accum)
            test.assertGreater(len(ext_holder["graph"]._deterministic_buffer_refs), 0)
            for _ in range(3):
                out_ext.zero_()
                ext_graph.launch()
                wp.synchronize_stream(stream)
                np.testing.assert_array_equal(out_ext.numpy().view(np.uint32), expected_a.view(np.uint32))
        finally:
            ext_graph.destroy()
            ext_holder.clear()


def test_superaccum_limb_overflow_writes_nan(test, device):
    """Verify int64 limb overflow writes canonical NaN, IEEE Inf/NaN take priority, and dirty limbs clear."""
    stream = wp.Stream(device)
    with wp.ScopedStream(stream):
        # float32: pre-seed limb 4 (where +/-1.0 deposits +/-2^21) just below +2^62 and above -2^62.
        # Element 0: multi-limb (2^-140 + 1.0) finite overflow -> NaN.
        # Element 1: negative finite overflow (-1.0) -> NaN.
        # Element 2: clean finite update (2.5) -> 2.5.
        # Element 3: +Inf + finite overflow -> +Inf (IEEE priority over limb overflow).
        # Element 4: initial -Inf + finite overflow -> -Inf (IEEE priority over limb overflow).
        # Element 5: +Inf + -Inf + finite overflow -> NaN.
        limbs_f32_np = np.zeros((wp_deterministic.DETERMINISTIC_ACCUM_LIMBS_F32, 6), dtype=np.uint64)
        limbs_f32_np[4, 0] = np.uint64((1 << 62) - 1)
        limbs_f32_np[4, 1] = np.uint64((1 << 64) - (1 << 62) + 1)
        limbs_f32_np[4, 3] = np.uint64((1 << 62) - 1)
        limbs_f32_np[4, 4] = np.uint64((1 << 62) - 1)
        limbs_f32_np[4, 5] = np.uint64((1 << 62) - 1)
        limbs_f32 = wp.array(limbs_f32_np, dtype=wp.uint64, device=device)
        flags_f32 = wp.zeros(6, dtype=wp.uint32, device=device)
        stream._det_accum_pool = [(limbs_f32, flags_f32)]

        vals_f32 = wp.array(
            np.array(
                [2.0**-140, 1.0, -1.0, 2.5, 1.0, np.inf, 1.0, 1.0, np.inf, -np.inf],
                dtype=np.float32,
            ),
            dtype=wp.float32,
            device=device,
        )
        idx_f32 = wp.array(np.array([0, 0, 1, 2, 3, 3, 4, 5, 5, 5], dtype=np.int32), dtype=wp.int32, device=device)
        out_f32 = wp.array(
            np.array([0.0, 0.0, 0.0, 0.0, -np.inf, 0.0], dtype=np.float32),
            dtype=wp.float32,
            device=device,
        )
        wp.launch(_accum_f32_scatter_kernel, dim=10, inputs=[vals_f32, idx_f32], outputs=[out_f32], device=device)

        expected_f32_bits = np.array(
            [
                0x7FC00000,
                0x7FC00000,
                np.array([2.5], dtype=np.float32).view(np.uint32)[0],
                0x7F800000,
                0xFF800000,
                0x7FC00000,
            ],
            dtype=np.uint32,
        )
        np.testing.assert_array_equal(out_f32.numpy().view(np.uint32), expected_f32_bits)
        test.assertTrue(np.all(limbs_f32.numpy() == 0))
        test.assertTrue(np.all(flags_f32.numpy() == 0))

        # float16: pre-seed limb 0 (where +/-1.0 deposits +/-2^24) just below +2^62 and above -2^62.
        limbs_f16_np = np.zeros((wp_deterministic.DETERMINISTIC_ACCUM_LIMBS_F16, 3), dtype=np.uint64)
        limbs_f16_np[0, 0] = np.uint64((1 << 62) - 1)
        limbs_f16_np[0, 1] = np.uint64((1 << 64) - (1 << 62) + 1)
        limbs_f16 = wp.array(limbs_f16_np, dtype=wp.uint64, device=device)
        flags_f16 = wp.zeros(3, dtype=wp.uint32, device=device)
        stream._det_accum_pool = [(limbs_f16, flags_f16)]

        vals_f16 = wp.array(np.array([1.0, -1.0, 2.5], dtype=np.float16), dtype=wp.float16, device=device)
        idx_f16 = wp.array(np.array([0, 1, 2], dtype=np.int32), dtype=wp.int32, device=device)
        out_f16 = wp.zeros(3, dtype=wp.float16, device=device)
        wp.launch(_accum_f16_scatter_kernel, dim=3, inputs=[vals_f16, idx_f16], outputs=[out_f16], device=device)

        expected_f16_bits = np.array(
            [0x7E00, 0x7E00, np.array([2.5], dtype=np.float16).view(np.uint16)[0]], dtype=np.uint16
        )
        np.testing.assert_array_equal(out_f16.numpy().view(np.uint16), expected_f16_bits)
        test.assertTrue(np.all(limbs_f16.numpy() == 0))
        test.assertTrue(np.all(flags_f16.numpy() == 0))


def test_plain_kernel_untracked_external_capture(test, device):
    """Verify plain non-atomic deterministic kernels capture under untracked external CUDA captures."""

    @wp.kernel(module="unique", module_options={"deterministic": wp.DeterministicMode.RUN_TO_RUN})
    def _plain_scale_with_backward(x: wp.array[wp.float32], y: wp.array[wp.float32]):
        i = wp.tid()
        y[i] = x[i] * 2.0

    @wp.kernel(
        module="unique",
        module_options={"deterministic": wp.DeterministicMode.RUN_TO_RUN, "enable_backward": False},
    )
    def _plain_scale_no_backward(x: wp.array[wp.float32], y: wp.array[wp.float32]):
        i = wp.tid()
        y[i] = x[i] * 2.0

    @wp.kernel(module="unique", module_options={"deterministic": wp.DeterministicMode.RUN_TO_RUN})
    def _r2r_atomic_add(vals: wp.array[wp.float32], out: wp.array[wp.float32]):
        i = wp.tid()
        wp.atomic_add(out, 0, vals[i])

    wp.load_module(module=_plain_scale_with_backward.module, device=device)
    wp.load_module(module=_plain_scale_no_backward.module, device=device)
    wp.load_module(module=_r2r_atomic_add.module, device=device)

    # With enable_backward=True, reading x[i] generates a backward-only scatter target,
    # so forward launches enter launch_deterministic() with zero active targets.
    test.assertIsNotNone(_plain_scale_with_backward.adj.det_meta)
    test.assertTrue(_plain_scale_with_backward.adj.det_meta.needs_deterministic)

    n = 128
    x_np = np.arange(1, n + 1, dtype=np.float32)
    expected = (x_np * 2.0).astype(np.float32)

    stream = wp.Stream(device)
    other_stream = wp.Stream(device)
    with wp.ScopedStream(stream):
        x = wp.array(x_np, dtype=wp.float32, device=device)
        y1 = wp.zeros(n, dtype=wp.float32, device=device)
        y2 = wp.zeros(n, dtype=wp.float32, device=device)
        out_atomic = wp.zeros(1, dtype=wp.float32, device=device)

    # Capture via CUDA driver API without wp.capture_begin(external=True),
    # launching onto the capturing stream explicitly while other_stream is current.
    with device.context_guard:
        plain_graph = _CudaDriverGraph(test, stream)
        try:

            def _capture_plain():
                with wp.ScopedStream(other_stream):
                    wp.launch(_plain_scale_with_backward, dim=n, inputs=[x], outputs=[y1], device=device, stream=stream)
                    wp.launch(_plain_scale_no_backward, dim=n, inputs=[x], outputs=[y2], device=device, stream=stream)

            plain_graph.capture(_capture_plain)
            plain_graph.launch()
            wp.synchronize_stream(stream)
            np.testing.assert_array_equal(y1.numpy().view(np.uint32), expected.view(np.uint32))
            np.testing.assert_array_equal(y2.numpy().view(np.uint32), expected.view(np.uint32))
        finally:
            plain_graph.destroy()

        # Kernels with active deterministic targets must still raise under untracked external capture.
        atomic_graph = _CudaDriverGraph(test, stream)
        try:

            def _capture_atomic():
                with wp.ScopedStream(other_stream):
                    with test.assertRaisesRegex(wp.WarpDeterminismError, "external=True"):
                        wp.launch(
                            _r2r_atomic_add, dim=n, inputs=[x], outputs=[out_atomic], device=device, stream=stream
                        )

            atomic_graph.capture(_capture_atomic)
        finally:
            atomic_graph.destroy()


def test_superaccum_padded_composite_array(test, device):
    """Verify padded composite arrays (e.g. 16-byte-strided vec3) accumulate exact scalar slots and preserve padding."""
    sentinel = np.float32(12345.5)
    rng = np.random.default_rng(230816)

    for n_out, n_threads in ((2, 64), (16, 2048)):
        init_xyz = rng.standard_normal((n_out, 3)).astype(np.float32)
        backing_np = np.empty((n_out, 4), dtype=np.float32)
        backing_np[:, :3] = init_xyz
        backing_np[:, 3] = sentinel

        add_np = rng.standard_normal((n_threads, 3)).astype(np.float32)
        sub_np = rng.standard_normal((n_threads, 3)).astype(np.float32)
        idx_np = rng.integers(0, n_out, size=n_threads, dtype=np.int32)

        backing = wp.array(backing_np, dtype=wp.float32, device=device)
        padded_vec3 = wp.array(
            ptr=backing.ptr,
            dtype=wp.vec3,
            shape=(n_out,),
            strides=(16,),
            device=device,
        )
        test.assertEqual(
            wp_deterministic._det_dest_size_scalars(padded_vec3, wp.float32, 3, target_label="padded_vec3"),
            (n_out - 1) * 4 + 3,
        )

        add_arr = wp.array(add_np, dtype=wp.vec3, device=device)
        sub_arr = wp.array(sub_np, dtype=wp.vec3, device=device)
        idx_arr = wp.array(idx_np, dtype=wp.int32, device=device)
        wp.launch(
            _accum_vec3_add_sub_kernel,
            dim=n_threads,
            inputs=[add_arr, sub_arr, idx_arr],
            outputs=[padded_vec3],
            device=device,
        )

        got_backing = backing.numpy()
        # Padding floats at scalar slots 3, 7, ... must remain bit-identical to the sentinel.
        np.testing.assert_array_equal(
            got_backing[:, 3].view(np.uint32),
            np.full(n_out, sentinel, dtype=np.float32).view(np.uint32),
        )

        # Active vec3 components must match exact single-rounded IEEE 754 sums.
        buckets = [[[init_xyz[j, c]] for c in range(3)] for j in range(n_out)]
        for t in range(n_threads):
            j = int(idx_np[t])
            for c in range(3):
                buckets[j][c].append(add_np[t, c])
                buckets[j][c].append(np.float32(-sub_np[t, c]))
        expected_xyz = np.array(
            [[_exact_round_to_f32(buckets[j][c]) for c in range(3)] for j in range(n_out)],
            dtype=np.float32,
        )
        np.testing.assert_array_equal(got_backing[:, :3].view(np.uint32), expected_xyz.view(np.uint32))

    # Non-scalar-aligned byte strides must be rejected cleanly with WarpDeterminismError.
    raw_bytes = wp.zeros(64, dtype=wp.uint8, device=device)
    misaligned_vec3 = wp.array(
        ptr=raw_bytes.ptr,
        dtype=wp.vec3,
        shape=(2,),
        strides=(14,),
        device=device,
    )
    add_small = wp.zeros(4, dtype=wp.vec3, device=device)
    sub_small = wp.zeros(4, dtype=wp.vec3, device=device)
    idx_small = wp.zeros(4, dtype=wp.int32, device=device)
    with test.assertRaisesRegex(wp.WarpDeterminismError, "scalar size"):
        wp.launch(
            _accum_vec3_add_sub_kernel,
            dim=4,
            inputs=[add_small, sub_small, idx_small],
            outputs=[misaligned_vec3],
            device=device,
        )


def test_superaccum_nonblocking_stream_discard(test, device):
    """Verify discarded and teardown-drained superaccumulator scratch frees stream-ordered on external non-blocking streams."""
    try:
        cuda = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
    except OSError:
        test.skipTest("CUDA driver library not found")

    cuda.cuStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    cuda.cuStreamCreate.restype = ctypes.c_int
    sync_fn = getattr(cuda, "cuStreamSynchronize", None)
    sync_fn.argtypes = [ctypes.c_void_p]
    sync_fn.restype = ctypes.c_int
    destroy_fn = getattr(cuda, "cuStreamDestroy_v2", getattr(cuda, "cuStreamDestroy", None))
    destroy_fn.argtypes = [ctypes.c_void_p]
    destroy_fn.restype = ctypes.c_int

    cu_stream_non_blocking = 1
    raw_stream = ctypes.c_void_p()
    with device.context_guard:
        test.assertEqual(cuda.cuStreamCreate(ctypes.byref(raw_stream), cu_stream_non_blocking), 0)

    def _destroy_raw_stream():
        with device.context_guard:
            test.assertEqual(destroy_fn(raw_stream), 0)

    # Registered at creation so the stream is destroyed even if the test or its cleanup fails.
    test.addCleanup(_destroy_raw_stream)

    n = 8192
    out_size = 2048
    rng = np.random.default_rng(230829)
    vals_np = (rng.standard_normal(n) * 0.5).astype(np.float32)
    idx_np = rng.integers(0, out_size, size=n, dtype=np.int32)
    buckets = [[] for _ in range(out_size)]
    for v, idx in zip(vals_np, idx_np, strict=True):
        buckets[int(idx)].append(v)
    expected = np.array([_exact_round_to_f32(b) for b in buckets], dtype=np.float32)

    orig_free = wp_context.runtime.core.wp_free_device_on_stream
    orig_free_after_events = wp_context.runtime.core.wp_free_device_after_events
    orig_cap = wp_deterministic._DET_ACCUM_POOL_MAX_BYTES
    orig_finalize = wp_deterministic.run_accum_finalize
    orig_empty = wp.empty
    free_calls = []
    event_free_calls = []

    def _spy_free_on_stream(ctx, ptr, stream_ptr):
        freed = bool(orig_free(ctx, ptr, stream_ptr))
        free_calls.append((ptr, stream_ptr, freed))
        return freed

    def _spy_free_after_events(ctx, ptr, events_ptr, num_events):
        freed = bool(orig_free_after_events(ctx, ptr, events_ptr, num_events))
        event_free_calls.append((ptr, num_events, freed))
        return freed

    def _fail_finalize(*_args, **_kwargs):
        raise RuntimeError("injected finalize error")

    def _run_discard_checks(*, expect_async_free: bool):
        nb_stream = wp.Stream(device, cuda_stream=raw_stream.value)
        try:
            # Initialize inputs and outputs on nb_stream so zeroing is ordered before launches.
            with wp.ScopedStream(nb_stream):
                vals = wp.array(vals_np, dtype=wp.float32, device=device)
                idx = wp.array(idx_np, dtype=wp.int32, device=device)
                outs = [wp.zeros(out_size, dtype=wp.float32, device=device) for _ in range(5)]

            free_calls.clear()
            event_free_calls.clear()
            wp_deterministic._DET_ACCUM_POOL_MAX_BYTES = 1

            # Enqueue 5 un-synchronized launches whose scratch buffers all exceed the cap.
            for out in outs:
                wp.launch(
                    _accum_f32_scatter_kernel,
                    dim=n,
                    inputs=[vals, idx],
                    outputs=[out],
                    device=device,
                    stream=nb_stream,
                )

            wp.synchronize_stream(nb_stream)
            for out in outs:
                np.testing.assert_array_equal(out.numpy().view(np.uint32), expected.view(np.uint32))

            if expect_async_free:
                # 5 launches * 2 arrays (limbs + flags) freed stream-ordered on nb_stream.
                test.assertGreaterEqual(len(free_calls), 10)
                test.assertTrue(
                    all(call_stream == nb_stream.cuda_stream and freed for _, call_stream, freed in free_calls)
                )
            else:
                test.assertEqual(len(free_calls), 0)

            # Partial pool-miss allocation failure (limbs allocated & zeroed, flags raises):
            # must discard limbs stream-ordered on nb_stream and leave the pool empty.
            free_calls.clear()
            wp_deterministic._DET_ACCUM_POOL_MAX_BYTES = orig_cap
            with wp.ScopedStream(nb_stream):
                out_partial = wp.zeros(out_size, dtype=wp.float32, device=device)
            empty_count = 0

            def _fail_second_empty(*args, **kwargs):
                nonlocal empty_count
                empty_count += 1
                if empty_count == 2:
                    raise RuntimeError("injected flags allocation failure")
                return orig_empty(*args, **kwargs)

            wp.empty = _fail_second_empty
            try:
                with test.assertRaisesRegex(RuntimeError, "injected flags allocation failure"):
                    wp.launch(
                        _accum_f32_scatter_kernel,
                        dim=n,
                        inputs=[vals, idx],
                        outputs=[out_partial],
                        device=device,
                        stream=nb_stream,
                    )
            finally:
                wp.empty = orig_empty

            test.assertEqual(len(getattr(nb_stream, "_det_accum_pool", ())), 0)
            if expect_async_free:
                test.assertEqual(len(free_calls), 1)
                test.assertEqual(free_calls[0][1:], (nb_stream.cuda_stream, True))
            else:
                test.assertEqual(len(free_calls), 0)

            # Dirty-after-exception discard must also free stream-ordered (or sync for default allocator).
            free_calls.clear()
            wp_deterministic._DET_ACCUM_POOL_MAX_BYTES = orig_cap

            with wp.ScopedStream(nb_stream):
                out_dirty = wp.zeros(out_size, dtype=wp.float32, device=device)
            wp_deterministic.run_accum_finalize = _fail_finalize
            try:
                with test.assertRaisesRegex(RuntimeError, "injected finalize error"):
                    wp.launch(
                        _accum_f32_scatter_kernel,
                        dim=n,
                        inputs=[vals, idx],
                        outputs=[out_dirty],
                        device=device,
                        stream=nb_stream,
                    )
            finally:
                wp_deterministic.run_accum_finalize = orig_finalize

            if expect_async_free:
                test.assertGreaterEqual(len(free_calls), 2)
                test.assertTrue(
                    all(call_stream == nb_stream.cuda_stream and freed for _, call_stream, freed in free_calls)
                )
            else:
                test.assertEqual(len(free_calls), 0)

            # Rejected native free must preserve arr.ptr and arr.deleter rather than leaking silently.
            if expect_async_free:
                with wp.ScopedStream(nb_stream):
                    probe_arr = wp.zeros(64, dtype=wp.uint64, device=device)
                orig_deleter = probe_arr.deleter
                deleter_called = []

                def _spy_deleter(ptr, size):
                    deleter_called.append((ptr, size))
                    return orig_deleter(ptr, size)

                probe_arr.deleter = _spy_deleter
                wp_context.runtime.core.wp_free_device_on_stream = lambda *_args: False
                try:
                    wp_deterministic._discard_accum_entries(device, nb_stream, [(probe_arr, None)])
                    # Pointer and deleter must remain intact after native rejection so fallback/retry can free it.
                    test.assertIsNotNone(probe_arr.ptr)
                    test.assertIsNotNone(probe_arr.deleter)
                finally:
                    wp_context.runtime.core.wp_free_device_on_stream = _spy_free_on_stream
                del probe_arr
                gc.collect()
                test.assertEqual(len(deleter_called), 1)

            wp.synchronize_stream(nb_stream)
            with wp.ScopedStream(nb_stream):
                out_after = wp.zeros(out_size, dtype=wp.float32, device=device)
            wp.launch(
                _accum_f32_scatter_kernel,
                dim=n,
                inputs=[vals, idx],
                outputs=[out_after],
                device=device,
                stream=nb_stream,
            )
            wp.synchronize_stream(nb_stream)
            np.testing.assert_array_equal(out_after.numpy().view(np.uint32), expected.view(np.uint32))
        finally:
            nb_stream = None
            gc.collect()

        # Wrapper teardown while work is pending on an imported non-blocking stream must drain
        # the retained pool stream-ordered before unregistering the wrapper.
        free_calls.clear()
        event_free_calls.clear()
        wp_deterministic._DET_ACCUM_POOL_MAX_BYTES = orig_cap
        tmp_nb_stream = wp.Stream(device, cuda_stream=raw_stream.value)
        with wp.ScopedStream(tmp_nb_stream):
            vals_td = wp.array(vals_np, dtype=wp.float32, device=device)
            idx_td = wp.array(idx_np, dtype=wp.int32, device=device)
            out_td = wp.zeros(out_size, dtype=wp.float32, device=device)
        wp.launch(
            _accum_f32_scatter_kernel,
            dim=n,
            inputs=[vals_td, idx_td],
            outputs=[out_td],
            device=device,
            stream=tmp_nb_stream,
        )
        test.assertEqual(len(getattr(tmp_nb_stream, "_det_accum_pool", ())), 1)
        # Drop wrapper before synchronizing raw_stream.
        del tmp_nb_stream
        gc.collect()

        if expect_async_free:
            test.assertGreaterEqual(len(free_calls), 2)
            test.assertTrue(all(call_stream == raw_stream.value and freed for _, call_stream, freed in free_calls))
        else:
            test.assertEqual(len(free_calls), 0)

        with device.context_guard:
            test.assertEqual(sync_fn(raw_stream), 0)
        np.testing.assert_array_equal(out_td.numpy().view(np.uint32), expected.view(np.uint32))

        # Wrapper teardown while an external capture is active on the imported non-blocking stream
        # must wait on the pre-capture completion event without relying on the legacy stream or
        # invalidating the external capture.
        free_calls.clear()
        event_free_calls.clear()
        cap_stream = wp.Stream(device, cuda_stream=raw_stream.value)
        with wp.ScopedStream(cap_stream):
            vals_cap = wp.array(vals_np, dtype=wp.float32, device=device)
            idx_cap = wp.array(idx_np, dtype=wp.int32, device=device)
            out_cap = wp.zeros(out_size, dtype=wp.float32, device=device)
        wp.launch(
            _accum_f32_scatter_kernel,
            dim=n,
            inputs=[vals_cap, idx_cap],
            outputs=[out_cap],
            device=device,
            stream=cap_stream,
        )
        test.assertEqual(len(getattr(cap_stream, "_det_accum_pool", ())), 1)
        with device.context_guard:
            ext_graph = _CudaDriverGraph(test, cap_stream)
            try:
                holder = [cap_stream]
                del cap_stream

                def _drop_wrapper_during_capture():
                    holder.clear()
                    gc.collect()

                ext_graph.capture(_drop_wrapper_during_capture)
            finally:
                ext_graph.destroy()

        if expect_async_free:
            test.assertEqual(len(free_calls), 0)
            test.assertGreaterEqual(len(event_free_calls), 2)
            test.assertTrue(all(num_ev == 1 and freed for _, num_ev, freed in event_free_calls))
        else:
            test.assertEqual(len(free_calls), 0)
            test.assertEqual(len(event_free_calls), 0)
            # Without a stream-ordered allocator the release waits for the capture to end.
            test.assertTrue(any(dev is device for dev, _, _ in wp_deterministic._det_pending_frees))

        with device.context_guard:
            test.assertEqual(sync_fn(raw_stream), 0)
        # A public synchronization point releases the deferred scratch; no later deterministic launch is needed.
        wp.synchronize_device(device)
        test.assertFalse(any(dev is device for dev, _, _ in wp_deterministic._det_pending_frees))
        np.testing.assert_array_equal(out_cap.numpy().view(np.uint32), expected.view(np.uint32))

    try:
        wp_context.runtime.core.wp_free_device_on_stream = _spy_free_on_stream
        wp_context.runtime.core.wp_free_device_after_events = _spy_free_after_events

        # Always verify default-allocator fallback path (syncs launch stream; no async mempool frees).
        if device.is_mempool_supported:
            with wp.ScopedMempool(device, enable=False):
                _run_discard_checks(expect_async_free=False)
            with wp.ScopedMempool(device, enable=True):
                _run_discard_checks(expect_async_free=True)
        else:
            _run_discard_checks(expect_async_free=False)
    finally:
        wp.empty = orig_empty
        wp_deterministic.run_accum_finalize = orig_finalize
        wp_deterministic._DET_ACCUM_POOL_MAX_BYTES = orig_cap
        wp_context.runtime.core.wp_free_device_on_stream = orig_free
        wp_context.runtime.core.wp_free_device_after_events = orig_free_after_events
        wp.synchronize_device(device)


def test_superaccum_graph_teardown_orders_after_nonblocking_replay(test, device):
    """Verify dropping a Graph after wp.capture_launch() frees retained scratch ordered after replay."""
    try:
        cuda = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
    except OSError:
        test.skipTest("CUDA driver library not found")

    cuda.cuStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    cuda.cuStreamCreate.restype = ctypes.c_int
    sync_fn = getattr(cuda, "cuStreamSynchronize", None)
    sync_fn.argtypes = [ctypes.c_void_p]
    sync_fn.restype = ctypes.c_int
    destroy_fn = getattr(cuda, "cuStreamDestroy_v2", getattr(cuda, "cuStreamDestroy", None))
    destroy_fn.argtypes = [ctypes.c_void_p]
    destroy_fn.restype = ctypes.c_int

    cu_stream_non_blocking = 1
    raw_stream = ctypes.c_void_p()
    with device.context_guard:
        test.assertEqual(cuda.cuStreamCreate(ctypes.byref(raw_stream), cu_stream_non_blocking), 0)

    def _destroy_raw_stream():
        with device.context_guard:
            test.assertEqual(destroy_fn(raw_stream), 0)

    # Registered at creation so the stream is destroyed even if the test or its cleanup fails.
    test.addCleanup(_destroy_raw_stream)

    n = 8192
    out_size = 2048
    rng = np.random.default_rng(230831)
    vals_np = (rng.standard_normal(n) * 0.5).astype(np.float32)
    idx_np = rng.integers(0, out_size, size=n, dtype=np.int32)
    buckets = [[] for _ in range(out_size)]
    for v, idx in zip(vals_np, idx_np, strict=True):
        buckets[int(idx)].append(v)
    expected = np.array([_exact_round_to_f32(b) for b in buckets], dtype=np.float32)
    # A second replay into the same output starts from the first result.
    expected_twice = np.array(
        [_exact_round_to_f32([first, *b]) for first, b in zip(expected, buckets, strict=True)], dtype=np.float32
    )

    wp.load_module(module=_accum_f32_scatter_kernel.module, device=device)

    orig_free = wp_context.runtime.core.wp_free_device_on_stream
    orig_free_after_events = wp_context.runtime.core.wp_free_device_after_events
    free_calls = []
    event_free_calls = []

    def _spy_free_on_stream(ctx, ptr, stream_ptr):
        freed = bool(orig_free(ctx, ptr, stream_ptr))
        free_calls.append((ptr, stream_ptr, freed))
        return freed

    def _spy_free_after_events(ctx, ptr, events_ptr, num_events):
        freed = bool(orig_free_after_events(ctx, ptr, events_ptr, num_events))
        event_free_calls.append((ptr, num_events, freed))
        return freed

    def _run_graph_teardown(*, expect_async_free: bool):
        # Case 1: Drop Graph while its non-blocking replay stream wrapper is still alive.
        nb_stream = wp.Stream(device, cuda_stream=raw_stream.value)
        try:
            with wp.ScopedStream(nb_stream):
                vals = wp.array(vals_np, dtype=wp.float32, device=device)
                idx = wp.array(idx_np, dtype=wp.int32, device=device)
                out = wp.zeros(out_size, dtype=wp.float32, device=device)

            with wp.ScopedCapture(stream=nb_stream, force_module_load=False) as capture:
                wp.launch(
                    _accum_f32_scatter_kernel,
                    dim=n,
                    inputs=[vals, idx],
                    outputs=[out],
                    device=device,
                    stream=nb_stream,
                )
            graph = capture.graph
            capture = None

            free_calls.clear()
            event_free_calls.clear()
            wp.capture_launch(graph, stream=nb_stream)
            # Drop the last Graph reference before synchronizing nb_stream.
            del graph
            gc.collect()

            if expect_async_free:
                test.assertGreaterEqual(len(free_calls), 2)
                test.assertTrue(all(call_stream == raw_stream.value and freed for _, call_stream, freed in free_calls))
            else:
                test.assertEqual(len(free_calls), 0)

            with device.context_guard:
                test.assertEqual(sync_fn(raw_stream), 0)
            np.testing.assert_array_equal(out.numpy().view(np.uint32), expected.view(np.uint32))
        finally:
            nb_stream = None
            gc.collect()

        # Case 2: Drop the non-blocking stream wrapper BEFORE dropping Graph, still before sync.
        tmp_stream = wp.Stream(device, cuda_stream=raw_stream.value)
        with wp.ScopedStream(tmp_stream):
            vals2 = wp.array(vals_np, dtype=wp.float32, device=device)
            idx2 = wp.array(idx_np, dtype=wp.int32, device=device)
            out2 = wp.zeros(out_size, dtype=wp.float32, device=device)

        with wp.ScopedCapture(stream=tmp_stream, force_module_load=False) as capture2:
            wp.launch(
                _accum_f32_scatter_kernel,
                dim=n,
                inputs=[vals2, idx2],
                outputs=[out2],
                device=device,
                stream=tmp_stream,
            )
        graph2 = capture2.graph
        capture2 = None

        free_calls.clear()
        event_free_calls.clear()
        wp.capture_launch(graph2, stream=tmp_stream)
        del tmp_stream
        gc.collect()
        del graph2
        gc.collect()

        if expect_async_free:
            test.assertEqual(len(free_calls), 0)
            test.assertGreaterEqual(len(event_free_calls), 2)
            test.assertTrue(all(num_ev == 1 and freed for _, num_ev, freed in event_free_calls))
        else:
            test.assertEqual(len(free_calls), 0)
            test.assertEqual(len(event_free_calls), 0)

        with device.context_guard:
            test.assertEqual(sync_fn(raw_stream), 0)
        np.testing.assert_array_equal(out2.numpy().view(np.uint32), expected.view(np.uint32))

        # Case 3: A later replay on the CUDA legacy default stream also uses the scratch, so teardown
        # must wait for both replays instead of freeing on the non-blocking stream alone.
        nb_stream3 = wp.Stream(device, cuda_stream=raw_stream.value)
        try:
            with wp.ScopedStream(nb_stream3):
                out3 = wp.zeros(out_size, dtype=wp.float32, device=device)
            with wp.ScopedCapture(stream=nb_stream3, force_module_load=False) as capture3:
                wp.launch(
                    _accum_f32_scatter_kernel,
                    dim=n,
                    inputs=[vals2, idx2],
                    outputs=[out3],
                    device=device,
                    stream=nb_stream3,
                )
            graph3 = capture3.graph
            capture3 = None

            wp.capture_launch(graph3, stream=nb_stream3)
            # The two replay streams are unordered, so finish the first replay before the second.
            with device.context_guard:
                test.assertEqual(sync_fn(raw_stream), 0)

            free_calls.clear()
            event_free_calls.clear()
            wp.capture_launch(graph3, stream=device.null_stream)
            del graph3
            gc.collect()

            if expect_async_free:
                test.assertEqual(len(free_calls), 0)
                test.assertGreaterEqual(len(event_free_calls), 2)
                test.assertTrue(all(num_ev == 2 and freed for _, num_ev, freed in event_free_calls))
            else:
                test.assertEqual(len(free_calls), 0)
                test.assertEqual(len(event_free_calls), 0)

            wp.synchronize_device(device)
            np.testing.assert_array_equal(out3.numpy().view(np.uint32), expected_twice.view(np.uint32))
        finally:
            nb_stream3 = None
            gc.collect()

        # Case 4: A replay whose completion event could not be created cannot be ordered before an
        # asynchronous free, so teardown waits for the device instead.
        nb_stream4 = wp.Stream(device, cuda_stream=raw_stream.value)
        try:
            with wp.ScopedStream(nb_stream4):
                out4 = wp.zeros(out_size, dtype=wp.float32, device=device)
            with wp.ScopedCapture(stream=nb_stream4, force_module_load=False) as capture4:
                wp.launch(
                    _accum_f32_scatter_kernel,
                    dim=n,
                    inputs=[vals2, idx2],
                    outputs=[out4],
                    device=device,
                    stream=nb_stream4,
                )
            graph4 = capture4.graph
            capture4 = None

            orig_event_create = wp_context.runtime.core.wp_cuda_event_create
            wp_context.runtime.core.wp_cuda_event_create = lambda *_args: None
            try:
                wp.capture_launch(graph4, stream=nb_stream4)
            finally:
                wp_context.runtime.core.wp_cuda_event_create = orig_event_create
            test.assertTrue(graph4._deterministic_replay_untracked)

            free_calls.clear()
            event_free_calls.clear()
            del graph4
            gc.collect()

            test.assertEqual(len(free_calls), 0)
            test.assertEqual(len(event_free_calls), 0)
            test.assertFalse(any(dev is device for dev, _, _ in wp_deterministic._det_pending_frees))
            np.testing.assert_array_equal(out4.numpy().view(np.uint32), expected.view(np.uint32))
        finally:
            nb_stream4 = None
            gc.collect()

    try:
        wp_context.runtime.core.wp_free_device_on_stream = _spy_free_on_stream
        wp_context.runtime.core.wp_free_device_after_events = _spy_free_after_events
        if device.is_mempool_supported:
            with wp.ScopedMempool(device, enable=False):
                _run_graph_teardown(expect_async_free=False)
            with wp.ScopedMempool(device, enable=True):
                _run_graph_teardown(expect_async_free=True)
        else:
            _run_graph_teardown(expect_async_free=False)
    finally:
        wp_context.runtime.core.wp_free_device_on_stream = orig_free
        wp_context.runtime.core.wp_free_device_after_events = orig_free_after_events
        wp.synchronize_device(device)


def test_superaccum_interrupted_capture_invalidates_graph(test, device):
    """Verify interrupted Warp-owned and external captures retain buffers early and reject capture_end()."""
    n = 256
    out_size = 16
    vals_np = np.full(n, 1.5, dtype=np.float32)
    idx_np = np.arange(n, dtype=np.int32) % out_size
    expected = np.full(out_size, float(1.5 * (n // out_size)), dtype=np.float32)

    stream = wp.Stream(device)
    wp.load_module(module=_accum_f32_scatter_kernel.module, device=device)
    with wp.ScopedStream(stream):
        vals = wp.array(vals_np, dtype=wp.float32, device=device)
        idx = wp.array(idx_np, dtype=wp.int32, device=device)
        out = wp.zeros(out_size, dtype=wp.float32, device=device)

    orig_finalize = wp_deterministic.run_accum_finalize

    def _fail_finalize(*_args, **_kwargs):
        raise RuntimeError("injected capture finalize failure")

    # 1. Warp-owned capture: capture_end() destroys the partial native graph, clears refs, and raises.
    wp.capture_begin(stream=stream, force_module_load=False)
    capture_ended = False
    try:
        capture_id = wp_context.runtime.core.wp_cuda_stream_get_capture_id(stream.cuda_stream)
        tracked_graph = wp_context.runtime.captures[capture_id]
        wp_deterministic.run_accum_finalize = _fail_finalize
        try:
            with test.assertRaisesRegex(RuntimeError, "injected capture finalize failure"):
                wp.launch(
                    _accum_f32_scatter_kernel,
                    dim=n,
                    inputs=[vals, idx],
                    outputs=[out],
                    device=device,
                    stream=stream,
                )
        finally:
            wp_deterministic.run_accum_finalize = orig_finalize

        # Scratch buffers must have been retained before the captured kernel launched.
        test.assertGreaterEqual(len(tracked_graph._deterministic_buffer_refs), 2)
        test.assertIsNotNone(tracked_graph._deterministic_capture_error)

        # Ending the interrupted capture must destroy the incomplete graph and raise WarpDeterminismError.
        capture_ended = True
        with test.assertRaisesRegex(wp.WarpDeterminismError, "interrupted before post-kernel finalization"):
            wp.capture_end(stream=stream)
        test.assertIsNone(tracked_graph.graph)
        test.assertEqual(len(tracked_graph._deterministic_buffer_refs), 0)
    finally:
        if not capture_ended:
            try:
                wp.capture_end(stream=stream)
            except Exception:
                pass

    # 2. External capture (external=True): capture_end() raises WarpDeterminismError without destroying
    # the external capture or clearing _deterministic_buffer_refs on the Graph object.
    with device.context_guard:
        ext_graph = _CudaDriverGraph(test, stream)
        try:

            def _interrupted_external():
                wp.capture_begin(stream=stream, external=True, force_module_load=False)
                ext_ended = False
                try:
                    ext_cid = wp_context.runtime.core.wp_cuda_stream_get_capture_id(stream.cuda_stream)
                    ext_tracked = wp_context.runtime.captures[ext_cid]
                    wp_deterministic.run_accum_finalize = _fail_finalize
                    try:
                        with test.assertRaisesRegex(RuntimeError, "injected capture finalize failure"):
                            wp.launch(
                                _accum_f32_scatter_kernel,
                                dim=n,
                                inputs=[vals, idx],
                                outputs=[out],
                                device=device,
                                stream=stream,
                            )
                    finally:
                        wp_deterministic.run_accum_finalize = orig_finalize

                    test.assertGreaterEqual(len(ext_tracked._deterministic_buffer_refs), 2)
                    ext_ended = True
                    with test.assertRaisesRegex(wp.WarpDeterminismError, "interrupted before post-kernel finalization"):
                        wp.capture_end(stream=stream)
                    test.assertIsNone(ext_tracked.graph)
                    # External capture was not destroyed by Warp, so refs remain intact on ext_tracked.
                    test.assertGreaterEqual(len(ext_tracked._deterministic_buffer_refs), 2)
                finally:
                    if not ext_ended:
                        try:
                            wp.capture_end(stream=stream)
                        except Exception:
                            pass

            ext_graph.capture(_interrupted_external)
        finally:
            ext_graph.destroy()

    # 3. A subsequent clean capture and replay on the same stream must succeed bit-exact.
    with wp.ScopedCapture(stream=stream, force_module_load=False) as capture:
        wp.launch(
            _accum_f32_scatter_kernel,
            dim=n,
            inputs=[vals, idx],
            outputs=[out],
            device=device,
            stream=stream,
        )
    with wp.ScopedStream(stream):
        out.zero_()
    wp.capture_launch(capture.graph, stream=stream)
    wp.synchronize_stream(stream)
    np.testing.assert_array_equal(out.numpy().view(np.uint32), expected.view(np.uint32))


class TestDeterministicSuperaccum(DeterministicTestBase):
    """Test scale-free multi-limb int64 superaccumulator deterministic mode."""

    deterministic_mode = wp.DeterministicMode.EXACT_ACCUM

    def test_superaccum_codegen_and_fallback_metadata(self):
        """Verify EXACT_ACCUM target selection, C++ helper types, wide scalar indexing, and ctypes layout."""
        self.assertEqual(ctypes.sizeof(wp_context.det_accum_buf_t), 24)
        self.assertEqual(wp_context.det_accum_buf_t.limbs.offset, 0)
        self.assertEqual(wp_context.det_accum_buf_t.flags.offset, 8)
        self.assertEqual(wp_context.det_accum_buf_t.num_scalars.offset, 16)

        @wp.kernel(module="unique", module_options={"deterministic": wp.DeterministicMode.EXACT_ACCUM})
        def _classify_kernel(
            f32_add: wp.array[wp.float32],
            f16_add: wp.array[wp.float16],
            bf16_add: wp.array[wp.bfloat16],
            v3_sub: wp.array[wp.vec3],
            f64_add: wp.array[wp.float64],
            f32_max: wp.array[wp.float32],
            ctr: wp.array[wp.int32],
            sink: wp.array[wp.int32],
        ):
            tid = wp.tid()
            slot = wp.atomic_add(ctr, 0, 1)
            sink[slot] = tid
            wp.atomic_add(f32_add, 0, wp.float32(1.0))
            wp.atomic_add(f16_add, 0, wp.float16(1.0))
            wp.atomic_add(bf16_add, 0, wp.bfloat16(1.0))
            wp.atomic_sub(v3_sub, 0, wp.vec3(1.0, 2.0, 3.0))
            wp.atomic_add(f64_add, 0, wp.float64(1.0))
            wp.atomic_max(f32_max, 0, wp.float32(1.0))

        options = _classify_kernel.module.resolve_options(wp.config) | {"output_arch": None}
        _classify_kernel.adj.build(None, options)
        meta = _classify_kernel.adj.det_meta
        self.assertIsNotNone(meta)
        self.assertEqual(meta.determinism_mode, wp.DeterministicMode.EXACT_ACCUM)

        by_name = {t.array_var_label: t for t in meta.scatter_targets}
        for name in ("f32_add", "f16_add", "bf16_add", "v3_sub"):
            self.assertTrue(by_name[name].use_accum, msg=f"{name} should use superaccumulator")
            self.assertEqual(wp_deterministic.scatter_cpp_type(by_name[name]), "wp::det_accum_buf_t")
        for name in ("f64_add", "f32_max"):
            self.assertFalse(by_name[name].use_accum, msg=f"{name} should fall back to scatter-sort-reduce")
            self.assertTrue(wp_deterministic.scatter_cpp_type(by_name[name]).startswith("wp::det_scatter_buf_t<"))
        self.assertEqual(len(meta.counter_targets), 1)
        self.assertEqual(meta.counter_targets[0].array_var_label, "ctr")

        # Verify generated index expressions widen byte offsets to 64-bit and divide
        # EXACT_ACCUM composite offsets by sizeof(scalar) rather than sizeof(vec_t).
        fwd_src = "\n".join(_classify_kernel.adj.blocks[0].body_forward)
        self.assertIn("static_cast<wp::int64>(", fwd_src)
        v3_helper = by_name["v3_sub"].helper_name
        v3_lines = [line for line in _classify_kernel.adj.blocks[0].body_forward if v3_helper in line]
        self.assertTrue(
            any("sizeof(wp::float32)" in line for line in v3_lines), msg=f"Unexpected v3_sub lines: {v3_lines}"
        )
        self.assertFalse(
            any("sizeof(wp::vec_t" in line for line in v3_lines), msg=f"Unexpected v3_sub lines: {v3_lines}"
        )

    def test_superaccum_oversized_output_and_pool_helpers(self):
        """Verify num_scalars > 2^31 - 1 raises WarpDeterminismError, scalar-span sizing, pool best-fit/cap, RLock, and finalize status."""

        class _FakeArray:
            def __init__(self, size, shape=None, strides=None, dtype=wp.float32):
                self.size = size
                self.shape = (size,) if shape is None else shape
                self.strides = (4,) if strides is None else strides
                self.ndim = len(self.shape)
                self.dtype = dtype
                self.ptr = 1

        # Padded composite view: 2 vec3 elements at 16-byte stride span 7 float32 slots (padding slot 3 untouched).
        padded_arr = _FakeArray(2, shape=(2,), strides=(16,), dtype=wp.vec3)
        self.assertEqual(wp_deterministic._det_dest_size_scalars(padded_arr, wp.float32, 3, target_label="padded"), 7)
        misaligned_arr = _FakeArray(2, shape=(2,), strides=(14,), dtype=wp.vec3)
        with self.assertRaisesRegex(wp.WarpDeterminismError, "scalar size"):
            wp_deterministic._det_dest_size_scalars(misaligned_arr, wp.float32, 3, target_label="misaligned")

        target = wp_deterministic.ScatterTarget(
            array_var_label="huge",
            helper_name="det_huge",
            family=wp_deterministic.DETERMINISTIC_FAMILY_ADD,
            value_dtype=wp.float32,
            value_ctype="float",
            scalar_dtype=wp.float32,
            reduce_op=wp_deterministic.REDUCE_OP_ADD,
            use_accum=True,
        )
        huge_arr = _FakeArray(wp_deterministic.DETERMINISTIC_SCATTER_MAX_CAPACITY + 1)
        with self.assertRaisesRegex(wp.WarpDeterminismError, "scalar accumulators"):
            wp_deterministic.allocate_accum_buffers([target], [huge_arr], wp.get_device("cpu"), stream=None)

        # Pool lock must be re-entrant on the owning thread.
        with wp_deterministic._det_accum_pool_lock:
            self.assertTrue(wp_deterministic._det_accum_pool_lock.acquire(blocking=False))
            wp_deterministic._det_accum_pool_lock.release()

        class _FakeStream:
            pass

        stream = _FakeStream()
        small_entry = (_FakeArray(9 * 100), _FakeArray(100))
        large_entry = (_FakeArray(9 * 1000), _FakeArray(1000))
        wp_deterministic._release_accum_pool_entries(stream, [large_entry, small_entry])
        # Best-fit acquisition must pick the smaller fitting entry first.
        popped = wp_deterministic._acquire_accum_pool_entry(stream, needed_limbs=9 * 50, needed_flags=50)
        self.assertIs(popped[0], small_entry[0])
        self.assertEqual(len(stream._det_accum_pool), 1)

        # Retention cap drops entries that would exceed _DET_ACCUM_POOL_MAX_BYTES.
        oversized_entry = (_FakeArray(wp_deterministic._DET_ACCUM_POOL_MAX_BYTES), _FakeArray(1))
        wp_deterministic._release_accum_pool_entries(stream, [oversized_entry])
        self.assertEqual(len(stream._det_accum_pool), 1)

        # run_accum_finalize must pass the explicit stream handle and raise RuntimeError on False.
        recorded_calls = []

        class _FakeCore:
            def __init__(self, status):
                self._status = status

            def wp_deterministic_accum_finalize_device(self, *args):
                recorded_calls.append(args)
                return self._status

        class _FakeRuntime:
            def __init__(self, status):
                self.core = _FakeCore(status)

        class _FakeCudaStream:
            cuda_stream = 0x1234

        accum_buf = wp_deterministic.AccumBuffer(
            limbs=_FakeArray(9 * 4),
            flags=_FakeArray(4),
            num_scalars=4,
            num_limbs=9,
        )
        dest_arr = _FakeArray(4)
        wp_deterministic.run_accum_finalize(
            _FakeRuntime(True), [target], [accum_buf], [dest_arr], stream=_FakeCudaStream()
        )
        self.assertEqual(len(recorded_calls), 1)
        self.assertEqual(recorded_calls[0][-1], 0x1234)

        with self.assertRaisesRegex(RuntimeError, "Failed to finalize"):
            wp_deterministic.run_accum_finalize(
                _FakeRuntime(False), [target], [accum_buf], [dest_arr], stream=_FakeCudaStream()
            )


def _add(name, devices=cuda_devices):
    add_function_test(TestDeterministicSuperaccum, name, globals()[name], devices=devices)


_add("test_superaccum_basic_all_devices", devices=all_devices)
_add("test_superaccum_bfloat16", devices=bfloat16_cuda_devices)
for _name in (
    "test_superaccum_ieee_rounding_and_cancellation",
    "test_superaccum_float32_repeatability_and_exact_reference",
    "test_superaccum_float16",
    "test_superaccum_composites",
    "test_superaccum_2d_3d_and_strided_views",
    "test_superaccum_padded_composite_array",
    "test_superaccum_atomic_sub",
    "test_superaccum_tape_backward",
    "test_superaccum_mixed_fallbacks_and_counter",
    "test_superaccum_dynamic_loop_cuda_graph_replay",
    "test_superaccum_stream_cache_reuse_across_sizes_and_dtypes",
    "test_superaccum_nonblocking_stream_discard",
    "test_superaccum_graph_teardown_orders_after_nonblocking_replay",
    "test_superaccum_two_targets_in_one_kernel",
    "test_superaccum_exception_discards_dirty_pool_buffer",
    "test_superaccum_interleaved_graph_and_eager_same_stream",
    "test_superaccum_interrupted_capture_invalidates_graph",
    "test_superaccum_limb_overflow_writes_nan",
    "test_plain_kernel_untracked_external_capture",
):
    _add(_name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
