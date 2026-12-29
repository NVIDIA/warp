# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import importlib
import importlib.util
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import warp as wp
import warp._src.context as wp_context
import warp.tests.aot.aux_test_generic_multiple_overloads
import warp.tests.aot.aux_test_generic_no_overloads
import warp.tests.aot.aux_test_generic_one_overload
import warp.tests.aot.aux_test_hash_reload
import warp.tests.aot.aux_test_mixed_generic_kernels
import warp.tests.aot.aux_test_mixed_regular_and_generic
import warp.tests.aot.aux_test_strip_hash_option
from warp.tests.unittest_utils import *

# Use generic (portable) CPU compilation for AOT tests — these tests exercise
# caching/hashing behavior, not CPU ISA features, and the -march=native
# portability warning would cause CheckOutput failures.
for _mod in (
    warp.tests.aot.aux_test_generic_multiple_overloads,
    warp.tests.aot.aux_test_generic_no_overloads,
    warp.tests.aot.aux_test_generic_one_overload,
    warp.tests.aot.aux_test_hash_reload,
    warp.tests.aot.aux_test_mixed_generic_kernels,
    warp.tests.aot.aux_test_mixed_regular_and_generic,
    warp.tests.aot.aux_test_strip_hash_option,
):
    wp.set_module_options({"cpu_compiler_flags": ""}, _mod)

ADD_KERNEL_START = """# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import warp as wp


@wp.kernel
def add_kernel(a: wp.array[wp.int32], b: wp.array[wp.int32], res: wp.array[wp.int32]):
    pass
"""

ADD_KERNEL_FINAL = """# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import warp as wp


@wp.kernel
def add_kernel(a: wp.array[wp.int32], b: wp.array[wp.int32], res: wp.array[wp.int32]):
    i = wp.tid()
    res[i] = a[i] + b[i]
"""


def reload_module(module):
    # Clearing the .pyc file associated with a module is a necessary workaround
    # for `importlib.reload` to work as expected when run from within Kit.
    cache_file = importlib.util.cache_from_source(module.__file__)
    if os.path.exists(cache_file):
        os.remove(cache_file)
    importlib.reload(module)


TEST_CACHE_DIR = Path(os.path.abspath(os.path.join(os.path.dirname(__file__), "test_module_aot_cache")))


def test_disable_hashing(test, device):
    """Test that module hashing can be disabled.

    A module is run, modified, and run again. The second run should not trigger
    a recompilation since the hash will not be used to detect changes.
    """

    try:
        shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)
        TEST_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        wp.set_module_options(
            {"block_dim": 1 if device.is_cpu else 256},
            warp.tests.aot.aux_test_hash_reload,
        )

        a = wp.ones(10, dtype=wp.int32, device=device)
        b = wp.ones(10, dtype=wp.int32, device=device)
        res = wp.zeros((10,), dtype=wp.int32, device=device)

        # Write out the module and import it
        with open(os.path.abspath(os.path.join(os.path.dirname(__file__), "aux_test_hash_reload.py")), "w") as f:
            f.writelines(ADD_KERNEL_START)
        reload_module(warp.tests.aot.aux_test_hash_reload)

        # First launch, cold compile, expect res to be unchanged since kernel is empty
        wp.compile_aot_module(warp.tests.aot.aux_test_hash_reload, device, module_dir=TEST_CACHE_DIR, strip_hash=True)
        wp.load_aot_module(warp.tests.aot.aux_test_hash_reload, device, module_dir=TEST_CACHE_DIR, strip_hash=True)

        wp.launch(
            warp.tests.aot.aux_test_hash_reload.add_kernel,
            dim=a.shape,
            inputs=[a, b],
            outputs=[res],
            device=device,
        )

        assert_np_equal(res.numpy(), np.zeros((10,), dtype=np.int32))

        res.zero_()

        # Write out the modified module and import it
        with open(os.path.abspath(os.path.join(os.path.dirname(__file__), "aux_test_hash_reload.py")), "w") as f:
            f.writelines(ADD_KERNEL_FINAL)
        reload_module(warp.tests.aot.aux_test_hash_reload)

        # This time, the hash checks will be skipped so the previously compiled module will be loaded
        wp.load_aot_module(warp.tests.aot.aux_test_hash_reload, device, module_dir=TEST_CACHE_DIR, strip_hash=True)

        # Kernel is executed with the ADD_KERNEL_START code, not the ADD_KERNEL_FINAL code
        wp.launch(
            warp.tests.aot.aux_test_hash_reload.add_kernel,
            dim=a.shape,
            inputs=[a, b],
            outputs=[res],
            device=device,
        )

        assert_np_equal(res.numpy(), np.zeros((10,), dtype=np.int32))
    finally:
        # Clear the cache directory
        shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)
        # Revert the module default options and auxiliary file to the original states
        wp.set_module_options({"cuda_output": None, "strip_hash": False}, warp.tests.aot.aux_test_hash_reload)

        with open(os.path.abspath(os.path.join(os.path.dirname(__file__), "aux_test_hash_reload.py")), "w") as f:
            f.writelines(ADD_KERNEL_FINAL)


def test_enable_hashing(test, device):
    """Ensure that the logic of test_disable_hashing is sound.

    This test sets "strip_hash" to False, so normal module hashing rules
    should be in effect.
    """

    try:
        shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)
        TEST_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        wp.set_module_options(
            {"block_dim": 1 if device.is_cpu else 256},
            warp.tests.aot.aux_test_hash_reload,
        )

        a = wp.ones(10, dtype=wp.int32, device=device)
        b = wp.ones(10, dtype=wp.int32, device=device)
        res = wp.zeros((10,), dtype=wp.int32, device=device)

        # Write out the module and import it
        with open(os.path.abspath(os.path.join(os.path.dirname(__file__), "aux_test_hash_reload.py")), "w") as f:
            f.writelines(ADD_KERNEL_START)
        reload_module(warp.tests.aot.aux_test_hash_reload)

        # First launch, cold compile, expect no-op result
        wp.compile_aot_module(warp.tests.aot.aux_test_hash_reload, device, module_dir=TEST_CACHE_DIR, strip_hash=False)
        wp.load_aot_module(warp.tests.aot.aux_test_hash_reload, device, module_dir=TEST_CACHE_DIR, strip_hash=False)
        wp.launch(
            warp.tests.aot.aux_test_hash_reload.add_kernel,
            dim=a.shape,
            inputs=[a, b],
            outputs=[res],
            device=device,
        )

        assert_np_equal(res.numpy(), np.zeros((10,), dtype=np.int32))

        # Write out the modified module (results in a different hash) and import it
        with open(os.path.abspath(os.path.join(os.path.dirname(__file__), "aux_test_hash_reload.py")), "w") as f:
            f.writelines(ADD_KERNEL_FINAL)
        reload_module(warp.tests.aot.aux_test_hash_reload)

        # Trying to load the module should fail since a compiled module with the expected hash does not exist
        with test.assertRaises(FileNotFoundError):
            wp.load_aot_module(
                "warp.tests.aot.aux_test_hash_reload", device, module_dir=TEST_CACHE_DIR, strip_hash=False
            )
    finally:
        # Clear the cache directory
        shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)
        # Revert the module default options and auxiliary file to the original states
        wp.set_module_options({"cuda_output": None, "strip_hash": False}, warp.tests.aot.aux_test_hash_reload)

        with open(os.path.abspath(os.path.join(os.path.dirname(__file__), "aux_test_hash_reload.py")), "w") as f:
            f.writelines(ADD_KERNEL_FINAL)


def test_strip_hash_preserved_when_unspecified(test, device):
    """Ensure omitting ``strip_hash`` leaves the module option untouched.

    Both ``compile_aot_module()`` and ``load_aot_module()`` must honor a
    ``"strip_hash"`` value set through ``wp.set_module_options()``. If the load
    resets it, the binaries written under stripped names become unreachable.
    """

    module = wp.get_module(warp.tests.aot.aux_test_strip_hash_option.__name__)
    original_options = dict(wp.get_module_options(warp.tests.aot.aux_test_strip_hash_option))

    try:
        shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)
        TEST_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        wp.set_module_options(
            {"block_dim": 1 if device.is_cpu else 256, "strip_hash": True},
            warp.tests.aot.aux_test_strip_hash_option,
        )

        # Neither call passes strip_hash, so both must fall back to the module option.
        wp.compile_aot_module(warp.tests.aot.aux_test_strip_hash_option, device, module_dir=TEST_CACHE_DIR)
        test.assertTrue(module.options["strip_hash"])

        wp.load_aot_module(warp.tests.aot.aux_test_strip_hash_option, device, module_dir=TEST_CACHE_DIR)
        test.assertTrue(module.options["strip_hash"])

        x = wp.zeros(10, dtype=wp.int32, device=device)
        wp.launch(
            warp.tests.aot.aux_test_strip_hash_option.add_one,
            dim=x.shape,
            inputs=[x],
            device=device,
        )

        assert_np_equal(x.numpy(), np.ones((10,), dtype=np.int32))
    finally:
        shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)
        wp.set_module_options(original_options, warp.tests.aot.aux_test_strip_hash_option)


def test_strip_hash_overridden_when_explicit(test, device):
    """Ensure an explicit ``strip_hash`` argument wins over the module option.

    This is the counterpart to preserving the option when the argument is
    omitted: passing ``strip_hash=False`` to a module configured with
    ``{"strip_hash": True}`` must still disable stripping in both calls.
    """

    module = wp.get_module(warp.tests.aot.aux_test_strip_hash_option.__name__)
    original_options = dict(wp.get_module_options(warp.tests.aot.aux_test_strip_hash_option))

    try:
        shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)
        TEST_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        wp.set_module_options(
            {"block_dim": 1 if device.is_cpu else 256, "strip_hash": True},
            warp.tests.aot.aux_test_strip_hash_option,
        )

        # Both calls pass strip_hash explicitly, so the module option must be overridden.
        wp.compile_aot_module(
            warp.tests.aot.aux_test_strip_hash_option, device, module_dir=TEST_CACHE_DIR, strip_hash=False
        )
        test.assertFalse(module.options["strip_hash"])

        # Hashed naming appends a "_<hash>" suffix that stripped naming omits.
        prefix = f"wp_{module.name}_"
        artifacts = sorted(p.name for p in TEST_CACHE_DIR.iterdir() if p.is_file())
        test.assertTrue(artifacts)
        for name in artifacts:
            test.assertTrue(name.startswith(prefix), artifacts)
            test.assertRegex(name[len(prefix) :], r"^[0-9a-f]{7}\.")

        # Restore the module option so the load call has something to override.
        wp.set_module_options({"strip_hash": True}, warp.tests.aot.aux_test_strip_hash_option)

        wp.load_aot_module(
            warp.tests.aot.aux_test_strip_hash_option, device, module_dir=TEST_CACHE_DIR, strip_hash=False
        )
        test.assertFalse(module.options["strip_hash"])

        x = wp.zeros(10, dtype=wp.int32, device=device)
        wp.launch(
            warp.tests.aot.aux_test_strip_hash_option.add_one,
            dim=x.shape,
            inputs=[x],
            device=device,
        )

        assert_np_equal(x.numpy(), np.ones((10,), dtype=np.int32))
    finally:
        shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)
        wp.set_module_options(original_options, warp.tests.aot.aux_test_strip_hash_option)


def test_module_load_resolution(test, device):
    """Test various ways to resolving a module when loading and compiling."""

    wp.set_module_options(
        {"block_dim": 1 if device.is_cpu else 256},
        warp.tests.aot.aux_test_hash_reload,
    )

    a = wp.ones(10, dtype=wp.int32, device=device)
    b = wp.ones(10, dtype=wp.int32, device=device)
    res = wp.zeros((10,), dtype=wp.int32, device=device)

    reload_module(warp.tests.aot.aux_test_hash_reload)
    wp.compile_aot_module(warp.tests.aot.aux_test_hash_reload, device)
    wp.load_aot_module(warp.tests.aot.aux_test_hash_reload, device)

    wp.launch(
        warp.tests.aot.aux_test_hash_reload.add_kernel,
        dim=a.shape,
        inputs=[a, b],
        outputs=[res],
        device=device,
    )
    assert_np_equal(res.numpy(), np.full((10,), 2, dtype=np.int32))

    reload_module(warp.tests.aot.aux_test_hash_reload)
    res.zero_()
    wp.compile_aot_module("warp.tests.aot.aux_test_hash_reload", device)
    wp.load_aot_module("warp.tests.aot.aux_test_hash_reload", device)

    wp.launch(
        warp.tests.aot.aux_test_hash_reload.add_kernel,
        dim=a.shape,
        inputs=[a, b],
        outputs=[res],
        device=device,
    )
    assert_np_equal(res.numpy(), np.full((10,), 2, dtype=np.int32))


def test_ptx_artifact_has_no_nul(test, device):
    """Test that a PTX artifact has no NUL bytes and still loads.

    NVRTC counts the PTX string's NUL terminator in its output size, but the
    file must not contain it. The CUDA driver still needs a NUL-terminated
    image, so loading and launching the module checks that Warp's loader adds
    the terminator back.
    """

    a = wp.ones(10, dtype=wp.int32, device=device)
    b = wp.ones(10, dtype=wp.int32, device=device)
    res = wp.zeros((10,), dtype=wp.int32, device=device)

    reload_module(warp.tests.aot.aux_test_hash_reload)
    with tempfile.TemporaryDirectory() as module_dir:
        (ptx_path,) = wp.compile_aot_module(
            warp.tests.aot.aux_test_hash_reload, device, module_dir=module_dir, use_ptx=True
        )
        test.assertEqual(ptx_path.suffix, ".ptx")
        test.assertEqual(ptx_path.read_bytes().count(0), 0, f"{ptx_path.name} contains NUL bytes")

        wp.load_aot_module(warp.tests.aot.aux_test_hash_reload, device, module_dir=module_dir, use_ptx=True)

    wp.launch(
        warp.tests.aot.aux_test_hash_reload.add_kernel,
        dim=a.shape,
        inputs=[a, b],
        outputs=[res],
        device=device,
    )
    assert_np_equal(res.numpy(), np.full((10,), 2, dtype=np.int32))


class TestModuleAOT(unittest.TestCase):
    def test_module_compile_deviceless_ptx(self):
        """Test that a module can be compiled to PTX with an explicit arch and no device.

        This exercises the code path used for ahead-of-time compilation
        without a CUDA device, e.g. inside a Docker build step.
        """

        supported_archs = wp.get_cuda_supported_archs()
        if not supported_archs:
            self.skipTest("NVRTC not available")

        arch = supported_archs[0]

        try:
            shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)
            TEST_CACHE_DIR.mkdir(parents=True, exist_ok=True)

            artifact_paths = wp.compile_aot_module(
                warp.tests.aot.aux_test_hash_reload, arch=arch, module_dir=TEST_CACHE_DIR, use_ptx=True
            )

            module_identifier = wp.get_module("warp.tests.aot.aux_test_hash_reload").get_module_identifier()
            expected_path = TEST_CACHE_DIR / f"{module_identifier}.sm{arch}.ptx"
            expected_source_path = TEST_CACHE_DIR / f"{module_identifier}.cu"
            self.assertTrue(expected_path.exists(), f"Expected compiled PTX file not found: {expected_path}")
            self.assertEqual(artifact_paths, [expected_path])
            self.assertIn(b".version", artifact_paths[0].read_bytes())
            self.assertTrue(
                expected_source_path.exists(), f"Expected generated CUDA source not found: {expected_source_path}"
            )
            self.assertFalse(expected_path.with_suffix(".cu").exists())
            self.assertFalse(any(path.name.endswith(".apic.json") for path in TEST_CACHE_DIR.iterdir()))
        finally:
            shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)

    def test_compile_aot_module_names_artifacts_after_config_change(self):
        """Name AOT artifacts from the configuration they were compiled with."""

        supported_archs = wp.get_cuda_supported_archs()
        if not supported_archs:
            self.skipTest("NVRTC not available")

        arch = supported_archs[0]
        module = wp.get_module("warp.tests.aot.aux_test_hash_reload")
        original_verify_fp = wp.config.verify_fp
        try:
            shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)
            TEST_CACHE_DIR.mkdir(parents=True, exist_ok=True)

            first_paths = wp.compile_aot_module(module, arch=arch, module_dir=TEST_CACHE_DIR / "first", use_ptx=True)
            first_identifier = module.get_module_identifier()

            # A global setting that changes code generation flags must also change the artifact name.
            wp.config.verify_fp = not original_verify_fp
            second_paths = wp.compile_aot_module(module, arch=arch, module_dir=TEST_CACHE_DIR / "second", use_ptx=True)
            second_identifier = module.get_module_identifier()

            self.assertNotEqual(first_identifier, second_identifier)
            self.assertEqual(first_paths, [TEST_CACHE_DIR / "first" / f"{first_identifier}.sm{arch}.ptx"])
            self.assertEqual(second_paths, [TEST_CACHE_DIR / "second" / f"{second_identifier}.sm{arch}.ptx"])
            self.assertTrue(first_paths[0].exists())
            self.assertTrue(second_paths[0].exists())
            self.assertEqual(module.resolved_options[module.options["block_dim"]]["verify_fp"], wp.config.verify_fp)
        finally:
            wp.config.verify_fp = original_verify_fp
            module.mark_modified()
            shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)

    def test_load_aot_cuda_without_apic_cache_files(self):
        """Load CUDA binaries without reading optional APIC source artifacts."""
        if wp.get_cuda_device_count() == 0:
            self.skipTest("No CUDA devices found")

        device = wp.get_device("cuda:0")
        if device.arch not in wp.get_cuda_supported_archs():
            self.skipTest(f"NVRTC does not support sm_{device.arch}")

        module = wp.get_module(warp.tests.aot.aux_test_strip_hash_option.__name__)
        original_options = dict(wp.get_module_options(module))
        try:
            shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)
            TEST_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            wp.set_module_options({"block_dim": 256}, module)
            artifact_paths = wp.compile_aot_module(
                module, device=device, module_dir=TEST_CACHE_DIR, use_ptx=True, strip_hash=False
            )
            source_path = TEST_CACHE_DIR / f"{module.get_module_identifier()}.cu"
            self.assertTrue(source_path.exists())
            self.assertFalse(artifact_paths[0].with_suffix(".cu").exists())
            self.assertFalse(any(path.name.endswith(".apic.json") for path in TEST_CACHE_DIR.iterdir()))

            original_open = open
            opened_sources = []

            def record_source_open(filename, *args, **kwargs):
                if isinstance(filename, (str, bytes, os.PathLike)) and os.fsdecode(filename).endswith(
                    (".cu", ".apic.json")
                ):
                    opened_sources.append(os.fsdecode(filename))
                return original_open(filename, *args, **kwargs)

            @contextlib.contextmanager
            def no_source_reads(stage):
                # Record opens instead of raising so a broad exception handler cannot hide them.
                opened_sources.clear()
                with (
                    mock.patch("builtins.open", side_effect=record_source_open),
                    mock.patch("io.open", side_effect=record_source_open),
                ):
                    yield
                self.assertEqual(opened_sources, [], f"{stage} must not open CUDA source artifacts")

            for source_available in (True, False):
                with self.subTest(source_available=source_available):
                    module.unload()
                    if not source_available:
                        source_path.unlink()
                    original_entries = set(TEST_CACHE_DIR.iterdir())
                    with no_source_reads("AOT loading"):
                        wp.load_aot_module(
                            module, device=device, module_dir=TEST_CACHE_DIR, use_ptx=True, strip_hash=False
                        )
                    x = wp.zeros(8, dtype=wp.int32, device=device)
                    wp.launch(
                        warp.tests.aot.aux_test_strip_hash_option.add_one,
                        dim=x.shape,
                        inputs=[x],
                        device=device,
                    )
                    np.testing.assert_array_equal(x.numpy(), np.ones(8, dtype=np.int32))
                    self.assertEqual(set(TEST_CACHE_DIR.iterdir()), original_entries)

                    x.zero_()
                    with (
                        no_source_reads("APIC capture"),
                        wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture,
                    ):
                        wp.launch(
                            warp.tests.aot.aux_test_strip_hash_option.add_one,
                            dim=x.shape,
                            inputs=[x],
                            device=device,
                        )
                    with tempfile.TemporaryDirectory() as tmpdir:
                        source_capture_path = os.path.join(tmpdir, "source_enabled")
                        if source_available:
                            info = next(iter(capture.graph._apic_capture.collected_modules.values()))
                            artifact = info["cuda_compile_artifact"]
                            original_recipe = dict(artifact["recipe"])
                            with (
                                mock.patch.object(wp.config, "verify_fp", not original_recipe["verify_fp"]),
                                mock.patch.dict(
                                    module.options,
                                    {
                                        "fast_math": not original_recipe["fast_math"],
                                        "fuse_fp": not original_recipe["fuse_fp"],
                                    },
                                ),
                            ):
                                recipe = wp_context._apic_prepare_cuda_source(info)[-1]
                                self.assertEqual(
                                    {field: getattr(recipe, field) for field in original_recipe}, original_recipe
                                )
                                wp.capture_save(
                                    capture.graph, source_capture_path, outputs={"x": x}, source_fallback=True
                                )
                                self.assertEqual(artifact["recipe"], original_recipe)
                                binary_path = os.path.join(source_capture_path + "_modules", info["binary_filename"])
                                with open(binary_path, "wb") as binary_file:
                                    binary_file.write(b"intentionally invalid CUDA module")
                                source_loaded = wp.capture_load(source_capture_path, device=device)
                                wp.capture_launch(source_loaded)
                                result = wp.zeros_like(x)
                                source_loaded.get_param("x", result)
                                np.testing.assert_array_equal(result.numpy(), np.ones(8, dtype=np.int32))
                        else:
                            with self.assertRaisesRegex(RuntimeError, "was missing when the module was loaded"):
                                wp.capture_save(
                                    capture.graph, source_capture_path, outputs={"x": x}, source_fallback=True
                                )
                            self.assertFalse(os.path.exists(source_capture_path + ".wrp"))
                            self.assertFalse(os.path.exists(source_capture_path + "_modules"))

                        binary_capture_path = os.path.join(tmpdir, "binary_only")
                        with no_source_reads("Binary-only saving"):
                            wp.capture_save(capture.graph, binary_capture_path, outputs={"x": x})
                        loaded = wp.capture_load(binary_capture_path, device=device)
                        wp.capture_launch(loaded)
                        result = wp.zeros_like(x)
                        loaded.get_param("x", result)
                        np.testing.assert_array_equal(result.numpy(), np.ones(8, dtype=np.int32))
        finally:
            module.unload()
            wp.set_module_options(original_options, module)
            shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)

    def test_load_unhashed_aot_cuda_rejects_source_fallback(self):
        """Reject source export when AOT names cannot verify the compile recipe."""
        if wp.get_cuda_device_count() == 0:
            self.skipTest("No CUDA devices found")

        device = wp.get_device("cuda:0")
        if device.arch not in wp.get_cuda_supported_archs():
            self.skipTest(f"NVRTC does not support sm_{device.arch}")

        module = wp.get_module(warp.tests.aot.aux_test_strip_hash_option.__name__)
        original_options = dict(wp.get_module_options(module))
        try:
            shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)
            TEST_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            wp.set_module_options({"block_dim": 256}, module)
            wp.compile_aot_module(module, device=device, module_dir=TEST_CACHE_DIR, use_ptx=True, strip_hash=True)
            module.unload()
            wp.load_aot_module(module, device=device, module_dir=TEST_CACHE_DIR, use_ptx=True, strip_hash=True)
            x = wp.zeros(8, dtype=wp.int32, device=device)
            wp.launch(warp.tests.aot.aux_test_strip_hash_option.add_one, dim=x.shape, inputs=[x], device=device)
            np.testing.assert_array_equal(x.numpy(), np.ones(8, dtype=np.int32))
            x.zero_()
            with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
                wp.launch(warp.tests.aot.aux_test_strip_hash_option.add_one, dim=x.shape, inputs=[x], device=device)
            with tempfile.TemporaryDirectory() as tmpdir:
                path = os.path.join(tmpdir, "unhashed")
                with self.assertRaisesRegex(
                    RuntimeError, "compile recipe cannot be verified because the module uses strip_hash=True"
                ):
                    wp.capture_save(capture.graph, path, outputs={"x": x}, source_fallback=True)
                self.assertFalse(os.path.exists(path + ".wrp"))
                self.assertFalse(os.path.exists(path + "_modules"))
                wp.capture_save(capture.graph, path, outputs={"x": x})
                loaded = wp.capture_load(path, device=device)
                wp.capture_launch(loaded)
                result = wp.zeros_like(x)
                loaded.get_param("x", result)
                np.testing.assert_array_equal(result.numpy(), np.ones(8, dtype=np.int32))
        finally:
            module.unload()
            wp.set_module_options(original_options, module)
            shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)

    def test_compile_aot_module_returns_cpu_artifact_path(self):
        """Test that compile_aot_module returns a CPU object artifact path."""
        try:
            shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)
            TEST_CACHE_DIR.mkdir(parents=True, exist_ok=True)

            artifact_paths = wp.compile_aot_module(
                warp.tests.aot.aux_test_hash_reload,
                device="cpu",
                module_dir=TEST_CACHE_DIR,
            )

            self.assertEqual(len(artifact_paths), 1)
            self.assertIsInstance(artifact_paths[0], Path)
            self.assertEqual(artifact_paths[0].suffix, ".o")
            self.assertTrue(artifact_paths[0].exists())
            self.assertGreater(len(artifact_paths[0].read_bytes()), 0)
        finally:
            shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)

    def test_compile_aot_module_returns_cuda_artifact_paths(self):
        """Test that compile_aot_module returns CUDA artifact paths for devices and arch lists."""
        if wp.get_cuda_device_count() == 0:
            self.skipTest("No CUDA devices found")

        device = wp.get_device("cuda:0")

        # Explicit architecture targets must be supported by NVRTC.
        if device.arch not in wp.get_cuda_supported_archs():
            self.skipTest(f"NVRTC does not support sm_{device.arch}")

        try:
            shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)
            TEST_CACHE_DIR.mkdir(parents=True, exist_ok=True)

            artifact_paths = wp.compile_aot_module(
                warp.tests.aot.aux_test_hash_reload,
                device=device,
                arch=[device.arch],
                use_ptx=True,
                module_dir=TEST_CACHE_DIR,
            )

            # One artifact for the device target, then one per requested arch, in that order.
            self.assertEqual(len(artifact_paths), 2)
            for path in artifact_paths:
                self.assertIsInstance(path, Path)
                self.assertEqual(path.suffix, ".ptx")
                self.assertIn(f"sm{device.arch}", path.name)
                self.assertTrue(path.exists(), f"{path} does not exist")
                self.assertGreater(len(path.read_bytes()), 0)
        finally:
            shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)

    def test_module_compile_specified_arch_ptx(self):
        """Test that a module can be compiled for a specific architecture or architectures (PTX)."""

        if wp.get_cuda_device_count() == 0:
            self.skipTest("No CUDA devices found")

        if len(wp._src.context.runtime.nvrtc_supported_archs) < 2:
            self.skipTest("NVRTC must support at least two architectures to run this test")

        try:
            shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)
            TEST_CACHE_DIR.mkdir(parents=True, exist_ok=True)

            archs = list(wp._src.context.runtime.nvrtc_supported_archs)[:2]

            wp.compile_aot_module(
                warp.tests.aot.aux_test_hash_reload, arch=archs, module_dir=TEST_CACHE_DIR, use_ptx=True
            )

            # Make sure the expected files exist
            module_identifier = wp.get_module("warp.tests.aot.aux_test_hash_reload").get_module_identifier()
            for arch in archs:
                expected_filename = f"{module_identifier}.sm{arch}.ptx"
                expected_path = TEST_CACHE_DIR / expected_filename
                self.assertTrue(expected_path.exists(), f"Expected compiled PTX file not found: {expected_path}")

        finally:
            # Clear the cache directory
            shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)

    def test_module_compile_specified_arch_cubin(self):
        """Test that a module can be compiled for a specific architecture or architectures (CUBIN)."""

        if wp.get_cuda_device_count() == 0:
            self.skipTest("No CUDA devices found")

        if len(wp._src.context.runtime.nvrtc_supported_archs) < 2:
            self.skipTest("NVRTC must support at least two architectures to run this test")

        try:
            shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)
            TEST_CACHE_DIR.mkdir(parents=True, exist_ok=True)

            archs = list(wp._src.context.runtime.nvrtc_supported_archs)[:2]

            artifact_paths = wp.compile_aot_module(
                warp.tests.aot.aux_test_hash_reload, arch=archs, module_dir=TEST_CACHE_DIR, use_ptx=False
            )

            # Make sure the expected files exist
            module_identifier = wp.get_module("warp.tests.aot.aux_test_hash_reload").get_module_identifier()
            expected_paths = [TEST_CACHE_DIR / f"{module_identifier}.sm{arch}.cubin" for arch in archs]
            self.assertEqual(artifact_paths, expected_paths)
            for arch in archs:
                expected_filename = f"{module_identifier}.sm{arch}.cubin"
                expected_path = TEST_CACHE_DIR / expected_filename
                self.assertTrue(expected_path.exists(), f"Expected compiled CUBIN file not found: {expected_path}")

        finally:
            # Clear the cache directory
            shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)

    def test_codegen_only_deviceless_cuda_arch(self):
        """Generate CUDA source for explicit architectures without invoking NVRTC."""
        module = wp.get_module("warp.tests.aot.aux_test_hash_reload")
        original_options = dict(wp.get_module_options(module))
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                output_dir = Path(tmpdir)
                artifact_paths = wp.compile_aot_module(
                    module,
                    arch=[80, 90],
                    module_dir=output_dir,
                    strip_hash=True,
                    codegen_only=True,
                )

                expected_source = output_dir / f"{module.get_module_identifier()}.cu"
                expected_meta = output_dir / f"{module.get_module_identifier()}.meta"
                self.assertEqual(artifact_paths, [expected_source, expected_source])
                self.assertTrue(expected_source.exists())
                self.assertTrue(expected_meta.exists())
                self.assertGreater(len(expected_source.read_text(encoding="utf-8")), 0)
                self.assertIsInstance(json.loads(expected_meta.read_text(encoding="utf-8")), dict)
                self.assertEqual(
                    sorted(p.name for p in output_dir.iterdir()),
                    sorted([expected_source.name, expected_meta.name]),
                )
        finally:
            wp.set_module_options(original_options, module)


def test_generic_kernel_no_overloads(test, device):
    """Test that AOT compilation fails with a clear error when a generic kernel has no overloads."""
    # Attempting to compile should raise a RuntimeError
    with test.assertRaises(RuntimeError) as cm:
        wp.compile_aot_module(warp.tests.aot.aux_test_generic_no_overloads, device)

    # Verify the error message is helpful
    error_msg = str(cm.exception)
    test.assertIn("No compilable kernels found", error_msg)
    test.assertIn("generic kernel with overloads", error_msg)


def test_generic_kernel_one_overload_with_strip_hash(test, device):
    """Test that AOT compilation succeeds with strip_hash=True when generic kernels have exactly one overload."""
    # Set module options to avoid block_dim being sticky across devices
    wp.set_module_options(
        {"block_dim": 1 if device.is_cpu else 256},
        warp.tests.aot.aux_test_generic_one_overload,
    )

    # This should succeed even with strip_hash=True
    wp.compile_aot_module(warp.tests.aot.aux_test_generic_one_overload, device, strip_hash=True)
    wp.load_aot_module(warp.tests.aot.aux_test_generic_one_overload, device, strip_hash=True)

    # Verify the kernel can be launched
    a = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device)
    wp.launch(
        warp.tests.aot.aux_test_generic_one_overload.scale_f32,
        dim=a.shape,
        inputs=[a, 2.0],
        device=device,
    )

    assert_np_equal(a.numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))


def test_generic_kernel_multiple_overloads_with_strip_hash(test, device):
    """Test that AOT compilation fails with strip_hash=True when generic kernels have multiple overloads."""
    # Attempting to compile with strip_hash=True should raise a RuntimeError
    with test.assertRaises(RuntimeError) as cm:
        wp.compile_aot_module(warp.tests.aot.aux_test_generic_multiple_overloads, device, strip_hash=True)

    # Verify the error message is helpful
    error_msg = str(cm.exception)
    test.assertIn("strip_hash=True", error_msg)
    test.assertIn("multiple overloads", error_msg)
    test.assertIn("scale", error_msg)
    test.assertIn("hash suffixes", error_msg)


def test_generic_kernel_multiple_overloads_without_strip_hash(test, device):
    """Test that AOT compilation succeeds without strip_hash when generic kernels have multiple overloads."""
    # Set module options to avoid block_dim being sticky across devices
    wp.set_module_options(
        {"block_dim": 1 if device.is_cpu else 256},
        warp.tests.aot.aux_test_generic_multiple_overloads,
    )

    # This should succeed with strip_hash=False (the default)
    wp.compile_aot_module(warp.tests.aot.aux_test_generic_multiple_overloads, device, strip_hash=False)
    wp.load_aot_module(warp.tests.aot.aux_test_generic_multiple_overloads, device, strip_hash=False)

    # Verify both overloads can be launched
    a_f32 = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device)
    wp.launch(
        warp.tests.aot.aux_test_generic_multiple_overloads.scale_f32,
        dim=a_f32.shape,
        inputs=[a_f32, 2.0],
        device=device,
    )
    assert_np_equal(a_f32.numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))

    a_f64 = wp.array([1.0, 2.0, 3.0], dtype=wp.float64, device=device)
    wp.launch(
        warp.tests.aot.aux_test_generic_multiple_overloads.scale_f64,
        dim=a_f64.shape,
        inputs=[a_f64, 3.0],
        device=device,
    )
    assert_np_equal(a_f64.numpy(), np.array([3.0, 6.0, 9.0], dtype=np.float64))


def test_generic_kernel_no_overloads_with_regular_kernel(test, device):
    """Test that a module with a regular kernel + generic kernel without overloads compiles with a warning."""
    # Set module options to avoid block_dim being sticky across devices
    wp.set_module_options(
        {"block_dim": 1 if device.is_cpu else 256},
        warp.tests.aot.aux_test_mixed_regular_and_generic,
    )

    # This should succeed with a warning about the generic kernel without overloads
    with contextlib.redirect_stderr(io.StringIO()) as f:
        wp.compile_aot_module(warp.tests.aot.aux_test_mixed_regular_and_generic, device)

    # Verify a warning was issued
    output = f.getvalue()
    test.assertIn("without overloads", output)
    test.assertIn("generic_scale", output)
    test.assertIn("Warp UserWarning", output)

    # Load and verify the regular kernel works
    wp.load_aot_module(warp.tests.aot.aux_test_mixed_regular_and_generic, device)

    a = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device)
    b = wp.array([4.0, 5.0, 6.0], dtype=wp.float32, device=device)
    c = wp.zeros(3, dtype=wp.float32, device=device)

    wp.launch(
        warp.tests.aot.aux_test_mixed_regular_and_generic.regular_add,
        dim=a.shape,
        inputs=[a, b, c],
        device=device,
    )
    assert_np_equal(c.numpy(), np.array([5.0, 7.0, 9.0], dtype=np.float32))


def test_mixed_generic_kernels_some_without_overloads(test, device):
    """Test that a module with mixed generic kernels (some with, some without overloads) compiles with a warning."""
    # Set module options to avoid block_dim being sticky across devices
    wp.set_module_options(
        {"block_dim": 1 if device.is_cpu else 256},
        warp.tests.aot.aux_test_mixed_generic_kernels,
    )

    # This should succeed with a warning about the generic kernel without overloads
    with contextlib.redirect_stderr(io.StringIO()) as f:
        wp.compile_aot_module(warp.tests.aot.aux_test_mixed_generic_kernels, device, strip_hash=False)

    # Verify a warning was issued
    output = f.getvalue()
    test.assertIn("without overloads", output)
    test.assertIn("multiply_without_overloads", output)
    test.assertIn("Warp UserWarning", output)

    # Load and verify the kernel with overloads works
    wp.load_aot_module(warp.tests.aot.aux_test_mixed_generic_kernels, device, strip_hash=False)

    a = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device)
    wp.launch(
        warp.tests.aot.aux_test_mixed_generic_kernels.scale_f32,
        dim=a.shape,
        inputs=[a, 2.0],
        device=device,
    )
    assert_np_equal(a.numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))


def test_aot_cache_skip(test, device):
    """Test that compile_aot_module skips compilation when binary exists."""
    try:
        shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)
        TEST_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        module = warp.tests.aot.aux_test_hash_reload
        wp.set_module_options({"block_dim": 1 if device.is_cpu else 256}, module)

        # First compile — produces binaries
        wp.compile_aot_module(module, device, module_dir=TEST_CACHE_DIR, strip_hash=True)
        binaries = [f for f in TEST_CACHE_DIR.iterdir() if f.suffix in (".o", ".cubin", ".ptx")]
        test.assertGreater(len(binaries), 0)

        # Set mtime to a known past time
        past_time = 1_000_000_000
        for f in binaries:
            os.utime(f, ns=(past_time, past_time))

        # Second compile (cache_kernels=True) — should skip
        wp.compile_aot_module(module, device, module_dir=TEST_CACHE_DIR, strip_hash=True)
        for f in binaries:
            test.assertEqual(
                f.stat().st_mtime_ns,
                past_time,
                f"Binary {f.name} was recompiled when it should have been cached",
            )

        # Third compile (cache_kernels=False) — should recompile
        old_val = wp.config.cache_kernels
        try:
            wp.config.cache_kernels = False
            wp.compile_aot_module(module, device, module_dir=TEST_CACHE_DIR, strip_hash=True)
        finally:
            wp.config.cache_kernels = old_val

        for f in binaries:
            test.assertNotEqual(
                f.stat().st_mtime_ns,
                past_time,
                f"Binary {f.name} was NOT recompiled when cache_kernels=False",
            )
    finally:
        shutil.rmtree(TEST_CACHE_DIR, ignore_errors=True)
        wp.set_module_options({"cuda_output": None, "strip_hash": False}, warp.tests.aot.aux_test_hash_reload)


def test_aot_codegen_only(test, device):
    """Test that codegen_only emits source and metadata without compiling a binary."""
    module = warp.tests.aot.aux_test_hash_reload
    module_obj = wp.get_module(module.__name__)
    original_options = dict(wp.get_module_options(module))

    try:
        wp.set_module_options({"block_dim": 1 if device.is_cpu else 256}, module)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            (source_path,) = wp.compile_aot_module(
                module, device, module_dir=output_dir, strip_hash=True, codegen_only=True
            )

            meta_path = output_dir / f"{module_obj.get_module_identifier()}.meta"
            test.assertEqual(source_path.suffix, ".cpp" if device.is_cpu else ".cu")
            test.assertEqual(sorted(p.name for p in output_dir.iterdir()), sorted([source_path.name, meta_path.name]))
            test.assertIsInstance(json.loads(meta_path.read_text(encoding="utf-8")), dict)

            with test.assertRaises(FileNotFoundError):
                wp.load_aot_module(module, device, module_dir=output_dir, strip_hash=True)

            codegen_source_bytes = source_path.read_bytes()

            # A subsequent full AOT compile into the same directory must still build the binary
            # and produce identical generated source.
            (binary_path,) = wp.compile_aot_module(
                module, device, module_dir=output_dir, strip_hash=True, codegen_only=False
            )
            test.assertIn(binary_path.suffix, (".o", ".cubin", ".ptx"))
            test.assertTrue(binary_path.exists())
            test.assertEqual(source_path.read_bytes(), codegen_source_bytes)
    finally:
        wp.set_module_options(original_options, module)


def test_aot_codegen_only_cache_skip(test, device):
    """Test that codegen_only respects cache_kernels when skipping or regenerating source."""
    module = warp.tests.aot.aux_test_hash_reload
    original_options = dict(wp.get_module_options(module))
    old_cache_kernels = wp.config.cache_kernels

    try:
        wp.set_module_options({"block_dim": 1 if device.is_cpu else 256}, module)
        for strip_hash in (True, False):
            with test.subTest(strip_hash=strip_hash), tempfile.TemporaryDirectory() as tmpdir:
                compile_kwargs = {"module_dir": Path(tmpdir), "strip_hash": strip_hash, "codegen_only": True}
                (source_path,) = wp.compile_aot_module(module, device, **compile_kwargs)

                past_time = 1_000_000_000
                os.utime(source_path, ns=(past_time, past_time))

                wp.config.cache_kernels = True
                wp.compile_aot_module(module, device, **compile_kwargs)
                test.assertEqual(source_path.stat().st_mtime_ns, past_time)

                wp.config.cache_kernels = False
                wp.compile_aot_module(module, device, **compile_kwargs)
                test.assertNotEqual(source_path.stat().st_mtime_ns, past_time)
    finally:
        wp.config.cache_kernels = old_cache_kernels
        wp.set_module_options(original_options, module)


devices = get_test_devices()
add_function_test(TestModuleAOT, "test_aot_cache_skip", test_aot_cache_skip, devices=devices)
add_function_test(TestModuleAOT, "test_aot_codegen_only", test_aot_codegen_only, devices=devices)
add_function_test(TestModuleAOT, "test_aot_codegen_only_cache_skip", test_aot_codegen_only_cache_skip, devices=devices)
add_function_test(TestModuleAOT, "test_disable_hashing", test_disable_hashing, devices=devices)
add_function_test(TestModuleAOT, "test_enable_hashing", test_enable_hashing, devices=devices)
add_function_test(
    TestModuleAOT,
    "test_strip_hash_preserved_when_unspecified",
    test_strip_hash_preserved_when_unspecified,
    devices=devices,
)
add_function_test(
    TestModuleAOT,
    "test_strip_hash_overridden_when_explicit",
    test_strip_hash_overridden_when_explicit,
    devices=devices,
)
add_function_test(TestModuleAOT, "test_module_load_resolution", test_module_load_resolution, devices=devices)
add_function_test(
    TestModuleAOT, "test_ptx_artifact_has_no_nul", test_ptx_artifact_has_no_nul, devices=get_cuda_test_devices()
)
add_function_test(TestModuleAOT, "test_generic_kernel_no_overloads", test_generic_kernel_no_overloads, devices=devices)
add_function_test(
    TestModuleAOT,
    "test_generic_kernel_one_overload_with_strip_hash",
    test_generic_kernel_one_overload_with_strip_hash,
    devices=devices,
)
add_function_test(
    TestModuleAOT,
    "test_generic_kernel_multiple_overloads_with_strip_hash",
    test_generic_kernel_multiple_overloads_with_strip_hash,
    devices=devices,
)
add_function_test(
    TestModuleAOT,
    "test_generic_kernel_multiple_overloads_without_strip_hash",
    test_generic_kernel_multiple_overloads_without_strip_hash,
    devices=devices,
)
add_function_test(
    TestModuleAOT,
    "test_generic_kernel_no_overloads_with_regular_kernel",
    test_generic_kernel_no_overloads_with_regular_kernel,
    devices=devices,
)
add_function_test(
    TestModuleAOT,
    "test_mixed_generic_kernels_some_without_overloads",
    test_mixed_generic_kernels_some_without_overloads,
    devices=devices,
)

if __name__ == "__main__":
    unittest.main(verbosity=2)
