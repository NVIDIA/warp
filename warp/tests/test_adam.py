# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np

import warp as wp
import warp.optim
from warp.tests.unittest_utils import *


@wp.kernel
def objective(params: wp.array[float], score: wp.array[float]):
    tid = wp.tid()
    U = params[tid] * params[tid]
    wp.atomic_add(score, 0, U)


# This test inspired by https://machinelearningmastery.com/adam-optimization-from-scratch/
def test_adam_solve_float(test, device):
    with wp.ScopedDevice(device):
        params_start = np.array([0.1, 0.2], dtype=float)
        score = wp.zeros(1, dtype=float, requires_grad=True)
        params = wp.array(params_start, dtype=float, requires_grad=True)
        tape = wp.Tape()
        opt = warp.optim.Adam([params], lr=0.02, betas=(0.8, 0.999))

        def gradient_func():
            tape.reset()
            score.zero_()
            with tape:
                wp.launch(kernel=objective, dim=len(params), inputs=[params, score])
            tape.backward(score)
            return [tape.gradients[params]]

        niters = 100

        opt.reset_internal_state()
        for _ in range(niters):
            opt.step(gradient_func())

        result = params.numpy()
        # optimum is at the origin, so the result should be close to it in all N dimensions.
        tol = 1e-5
        for r in result:
            test.assertLessEqual(r, tol)


@wp.kernel
def objective_vec3(params: wp.array[wp.vec3], score: wp.array[float]):
    tid = wp.tid()
    U = wp.dot(params[tid], params[tid])
    wp.atomic_add(score, 0, U)


# This test inspired by https://machinelearningmastery.com/adam-optimization-from-scratch/
def test_adam_solve_vec3(test, device):
    with wp.ScopedDevice(device):
        params_start = np.array([[0.1, 0.2, -0.1]], dtype=float)
        score = wp.zeros(1, dtype=float, requires_grad=True)
        params = wp.array(params_start, dtype=wp.vec3, requires_grad=True)
        tape = wp.Tape()
        opt = warp.optim.Adam([params], lr=0.02, betas=(0.8, 0.999))

        def gradient_func():
            tape.reset()
            score.zero_()
            with tape:
                wp.launch(kernel=objective_vec3, dim=len(params), inputs=[params, score])
            tape.backward(score)
            return [tape.gradients[params]]

        niters = 100
        opt.reset_internal_state()
        for _ in range(niters):
            opt.step(gradient_func())

        result = params.numpy()
        tol = 1e-5
        # optimum is at the origin, so the result should be close to it in all N dimensions.
        for r in result:
            for v in r:
                test.assertLessEqual(v, tol)


@wp.kernel
def objective_two_inputs_vec3(params1: wp.array[wp.vec3], params2: wp.array[wp.vec3], score: wp.array[float]):
    tid = wp.tid()
    U = wp.dot(params1[tid], params1[tid])
    V = wp.dot(params2[tid], params2[tid])
    wp.atomic_add(score, 0, U + V)


# This test inspired by https://machinelearningmastery.com/adam-optimization-from-scratch/
def test_adam_solve_two_inputs(test, device):
    with wp.ScopedDevice(device):
        params_start1 = np.array([[0.1, 0.2, -0.1]], dtype=float)
        params_start2 = np.array([[0.2, 0.1, 0.1]], dtype=float)
        score = wp.zeros(1, dtype=float, requires_grad=True)
        params1 = wp.array(params_start1, dtype=wp.vec3, requires_grad=True)
        params2 = wp.array(params_start2, dtype=wp.vec3, requires_grad=True)
        tape = wp.Tape()
        opt = warp.optim.Adam([params1, params2], lr=0.02, betas=(0.8, 0.999))

        def gradient_func():
            tape.reset()
            score.zero_()
            with tape:
                wp.launch(kernel=objective_two_inputs_vec3, dim=len(params1), inputs=[params1, params2, score])
            tape.backward(score)
            return [tape.gradients[params1], tape.gradients[params2]]

        niters = 100
        opt.reset_internal_state()
        for _ in range(niters):
            opt.step(gradient_func())

        result = params1.numpy()
        tol = 1e-5
        # optimum is at the origin, so the result should be close to it in all N dimensions.
        for r in result:
            for v in r:
                test.assertLessEqual(v, tol)

        result = params2.numpy()
        tol = 1e-5
        # optimum is at the origin, so the result should be close to it in all N dimensions.
        for r in result:
            for v in r:
                test.assertLessEqual(v, tol)


def test_adam_set_params_preserves_fp16_state(test, device):
    """Verify repeated ``set_params()`` calls with unchanged params reuse the existing moment buffers.

    The buffers must not be re-allocated (and zeroed). Moments are always fp32, so for fp16 params
    the realloc guard must compare against the moment dtype, not the param dtype, otherwise fp16
    optimizer state is silently reset on every call.
    """
    with wp.ScopedDevice(device):
        for param_dtype in (wp.float32, wp.float16, wp.vec3):
            params = wp.zeros(4, dtype=param_dtype, requires_grad=True)
            opt = warp.optim.Adam([params], lr=0.02)

            m_buffer, v_buffer = opt.m[0], opt.v[0]
            # Dirty the moment state so a spurious realloc would be observable.
            m_buffer.fill_(1.0)
            v_buffer.fill_(1.0)

            for _ in range(2):
                opt.set_params([params])  # same params -> must be a no-op

                test.assertIs(opt.m[0], m_buffer, f"first moment re-allocated for {param_dtype}")
                test.assertIs(opt.v[0], v_buffer, f"second moment re-allocated for {param_dtype}")
                test.assertTrue((opt.m[0].numpy() == 1.0).all(), f"first moment reset for {param_dtype}")
                test.assertTrue((opt.v[0].numpy() == 1.0).all(), f"second moment reset for {param_dtype}")


def test_adam_set_params_migrates_state(test, device):
    """Verify compatible moment buffers follow parameters that move devices."""
    moved_param = wp.zeros(4, dtype=wp.float32, device="cpu")
    unmoved_param = wp.zeros(4, dtype=wp.float32, device="cpu")
    opt = warp.optim.Adam([moved_param, unmoved_param], lr=0.02)

    moved_m, moved_v = opt.m[0], opt.v[0]
    unmoved_m, unmoved_v = opt.m[1], opt.v[1]
    moved_m.fill_(1.0)
    moved_v.fill_(2.0)

    expected_m = moved_m.numpy().copy()
    expected_v = moved_v.numpy().copy()
    replacement = wp.zeros(4, dtype=wp.float32, device=device)
    opt.set_params([replacement, unmoved_param])

    test.assertEqual(opt.m[0].device, device)
    test.assertEqual(opt.v[0].device, device)
    np.testing.assert_array_equal(opt.m[0].numpy(), expected_m)
    np.testing.assert_array_equal(opt.v[0].numpy(), expected_v)
    test.assertIs(opt.m[1], unmoved_m)
    test.assertIs(opt.v[1], unmoved_v)

    opt.step([wp.ones_like(replacement), wp.ones_like(unmoved_param)])
    replacement.numpy()
    unmoved_param.numpy()

    expected_m = opt.m[0].numpy().copy()
    expected_v = opt.v[0].numpy().copy()
    replacement = wp.zeros(4, dtype=wp.float32, device="cpu")
    opt.set_params([replacement, unmoved_param])

    test.assertEqual(opt.m[0].device, wp.get_device("cpu"))
    test.assertEqual(opt.v[0].device, wp.get_device("cpu"))
    np.testing.assert_array_equal(opt.m[0].numpy(), expected_m)
    np.testing.assert_array_equal(opt.v[0].numpy(), expected_v)
    test.assertIs(opt.m[1], unmoved_m)
    test.assertIs(opt.v[1], unmoved_v)


def test_adam_invalid_inputs(test, device):
    """Verify Adam input validation for uninitialized state, mismatched gradient counts, shapes, and dtypes."""
    with wp.ScopedDevice(device):
        # Uninitialized params
        opt_uninit = warp.optim.Adam()
        with test.assertRaises(RuntimeError):
            opt_uninit.step([wp.zeros(4, dtype=wp.float32)])

        params = wp.zeros(4, dtype=wp.float32)
        opt = warp.optim.Adam([params], lr=0.02)

        # Gradient count mismatch
        with test.assertRaises(ValueError):
            opt.step([])
        with test.assertRaises(ValueError):
            opt.step([wp.zeros(4, dtype=wp.float32), wp.zeros(4, dtype=wp.float32)])

        # Gradient shape mismatch
        g_short = wp.zeros(2, dtype=wp.float32)
        with test.assertRaises(ValueError):
            opt.step([g_short])

        # Gradient dtype mismatch
        g_dtype = wp.zeros(4, dtype=wp.float16)
        with test.assertRaises(TypeError):
            opt.step([g_dtype])

        # Direct step_detail validation
        m = wp.zeros(4, dtype=wp.float32)
        v = wp.zeros(4, dtype=wp.float32)
        m_short = wp.zeros(2, dtype=wp.float32)
        v_short = wp.zeros(2, dtype=wp.float32)
        m_dtype = wp.zeros(4, dtype=wp.float16)
        v_dtype = wp.zeros(4, dtype=wp.float16)

        with test.assertRaises(ValueError):
            warp.optim.Adam.step_detail(g_short, m, v, 0.02, 0.9, 0.999, 0, 1e-8, params)
        with test.assertRaises(TypeError):
            warp.optim.Adam.step_detail(g_dtype, m, v, 0.02, 0.9, 0.999, 0, 1e-8, params)
        with test.assertRaises(ValueError):
            warp.optim.Adam.step_detail(params, m_short, v, 0.02, 0.9, 0.999, 0, 1e-8, params)
        with test.assertRaises(ValueError):
            warp.optim.Adam.step_detail(params, m, v_short, 0.02, 0.9, 0.999, 0, 1e-8, params)
        with test.assertRaises(TypeError):
            warp.optim.Adam.step_detail(params, m_dtype, v, 0.02, 0.9, 0.999, 0, 1e-8, params)
        with test.assertRaises(TypeError):
            warp.optim.Adam.step_detail(params, m, v_dtype, 0.02, 0.9, 0.999, 0, 1e-8, params)
        with test.assertRaises(ValueError):
            warp.optim.Adam.step_detail(None, m, v, 0.02, 0.9, 0.999, 0, 1e-8, params)
        with test.assertRaises(ValueError):
            warp.optim.Adam.step_detail(params, None, v, 0.02, 0.9, 0.999, 0, 1e-8, params)
        with test.assertRaises(ValueError):
            warp.optim.Adam.step_detail(params, m, None, 0.02, 0.9, 0.999, 0, 1e-8, params)

        cpu_device = wp.get_device("cpu")
        if wp.get_device(device) != cpu_device:
            cpu_buf = wp.zeros(4, dtype=wp.float32, device=cpu_device)
            with test.assertRaises(ValueError):
                opt.step([cpu_buf])
            with test.assertRaises(ValueError):
                warp.optim.Adam.step_detail(cpu_buf, m, v, 0.02, 0.9, 0.999, 0, 1e-8, params)
            with test.assertRaises(ValueError):
                warp.optim.Adam.step_detail(params, cpu_buf, v, 0.02, 0.9, 0.999, 0, 1e-8, params)
            with test.assertRaises(ValueError):
                warp.optim.Adam.step_detail(params, m, cpu_buf, 0.02, 0.9, 0.999, 0, 1e-8, params)


devices = get_test_devices()


class _FakeDeviceArray:
    """Lightweight array stub exposing mismatched device metadata for CPU-only unit tests."""

    def __init__(self, shape, dtype, device):
        self.shape = shape
        self.dtype = dtype
        self.device = device


class TestAdam(unittest.TestCase):
    def test_step_requires_parameters(self):
        """Verify Adam.step raises RuntimeError before parameters are configured."""
        opt = warp.optim.Adam()

        with self.assertRaisesRegex(RuntimeError, r"Adam parameters must be set before calling step\(\), got None"):
            opt.step([])

    def test_step_rejects_mismatched_gradient(self):
        """Verify Adam rejects mismatched gradient and moment buffer dtypes, shapes, and devices."""
        params = wp.zeros(2, dtype=wp.float32, device="cpu")
        opt = warp.optim.Adam([params])

        with self.assertRaisesRegex(TypeError, "Adam gradient dtype must match parameter dtype float32, got int32"):
            opt.step([wp.zeros(2, dtype=wp.int32, device="cpu")])

        with self.assertRaisesRegex(ValueError, r"Adam gradient shape must match parameter shape \(2,\), got \(2, 1\)"):
            opt.step([wp.zeros((2, 1), dtype=wp.float32, device="cpu")])

        m = wp.zeros(2, dtype=wp.float32, device="cpu")
        v = wp.zeros(2, dtype=wp.float32, device="cpu")
        other_dev_arr = _FakeDeviceArray(params.shape, params.dtype, "cuda:99")

        with self.assertRaisesRegex(ValueError, "Adam gradient device must match parameter device"):
            warp.optim.Adam.step_detail(other_dev_arr, m, v, 0.02, 0.9, 0.999, 0, 1e-8, params)
        with self.assertRaisesRegex(ValueError, "Adam first-moment device must match parameter device"):
            warp.optim.Adam.step_detail(params, other_dev_arr, v, 0.02, 0.9, 0.999, 0, 1e-8, params)
        with self.assertRaisesRegex(ValueError, "Adam second-moment device must match parameter device"):
            warp.optim.Adam.step_detail(params, m, other_dev_arr, 0.02, 0.9, 0.999, 0, 1e-8, params)


add_function_test(TestAdam, "test_adam_solve_float", test_adam_solve_float, devices=devices)
add_function_test(TestAdam, "test_adam_solve_vec3", test_adam_solve_vec3, devices=devices)
add_function_test(TestAdam, "test_adam_solve_two_inputs", test_adam_solve_two_inputs, devices=devices)
add_function_test(
    TestAdam, "test_adam_set_params_preserves_fp16_state", test_adam_set_params_preserves_fp16_state, devices=devices
)
add_function_test(
    TestAdam,
    "test_adam_set_params_migrates_state",
    test_adam_set_params_migrates_state,
    devices=get_cuda_test_devices(),
)
add_function_test(TestAdam, "test_adam_invalid_inputs", test_adam_invalid_inputs, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
