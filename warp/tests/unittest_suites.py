# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Warp Test Suites.

This file is intended to define functions that return TestSuite objects, which
can be used in parallel or serial unit tests (with optional code coverage)
"""

# This module is a lazy suite manifest: importing it should not import and
# register every Warp test module. Suite factories import only the selected
# test modules after callers have configured modes and, for serial runs,
# cleared Warp caches. Keep this exception local to this file.
# ruff: noqa: PLC0415

import importlib
import os
import unittest

START_DIRECTORY = os.path.realpath(os.path.dirname(__file__))
TOP_LEVEL_DIRECTORY = os.path.realpath(os.path.join(START_DIRECTORY, "..", ".."))


def _create_suite_from_test_classes(test_loader, test_classes):
    suite = unittest.TestSuite()

    for test in test_classes:
        sub_suite = unittest.TestSuite()
        # Note that the test_loader might have testNamePatterns set
        sub_suite.addTest(test_loader.loadTestsFromTestCase(test))
        suite.addTest(sub_suite)

    return suite


def auto_discover_suite(loader=unittest.defaultTestLoader, pattern="test*.py"):
    """Build a test suite through unittest auto-discovery."""

    return loader.discover(start_dir=START_DIRECTORY, pattern=pattern, top_level_dir=TOP_LEVEL_DIRECTORY)


def _iter_class_suites(test_suite):
    """Iterate over class-level test suites that contain test cases.

    Adapt this helper from ``unittest_parallel.py``.
    """
    has_cases = any(isinstance(suite, unittest.TestCase) for suite in test_suite)
    if has_cases:
        yield test_suite
    else:
        for suite in test_suite:
            yield from _iter_class_suites(suite)


def compare_unittest_suites(
    test_loader: unittest.TestLoader, test_suite_name: str, reference_suite: unittest.TestSuite
) -> unittest.TestSuite:
    """Print the test classes in ``reference_suite`` that the named suite omits.

    Returns:
        The test suite built for ``test_suite_name``.
    """

    test_suite_fn = SUITE_FACTORIES[test_suite_name]

    test_suite = test_suite_fn(test_loader)

    test_suite_classes_str = {
        type(test_suite._tests[0]).__name__
        for test_suite in list(_iter_class_suites(test_suite))
        if test_suite.countTestCases() > 0
    }

    reference_suite_classes_str = {
        type(test_suite._tests[0]).__name__
        for test_suite in list(_iter_class_suites(reference_suite))
        if test_suite.countTestCases() > 0
    }

    set_difference = reference_suite_classes_str - test_suite_classes_str

    print(f"Selected test suite '{test_suite_name}'")
    if len(set_difference) > 0:
        print(f"Test suite '{test_suite_name}' omits the following test classes:")
        for test_entry in set_difference:
            print(f"    {test_entry}")

    return test_suite


def default_suite(test_loader: unittest.TestLoader = unittest.defaultTestLoader):
    """Build an example test suite manually.

    Modify this function to create additional test suites.
    """
    # Keep suite member imports lazy. The serial runner clears Warp caches
    # before building this suite, and importing all test modules here registers
    # their kernels only after that point.
    from warp.tests.cuda.test_array_fill_capture import TestArrayFillCapture
    from warp.tests.cuda.test_async import TestAsync
    from warp.tests.cuda.test_capture_mode import TestCaptureMode
    from warp.tests.cuda.test_capture_release import TestCaptureRelease
    from warp.tests.cuda.test_clang_cuda import TestClangCUDA
    from warp.tests.cuda.test_cluster_dim import TestClusterDim
    from warp.tests.cuda.test_cuda_arch_suffix import TestCudaArchSuffix
    from warp.tests.cuda.test_cuda_max_registers import TestCudaMaxRegisters
    from warp.tests.cuda.test_cuda_smem_spilling import TestCudaSmemSpilling
    from warp.tests.cuda.test_kernel_attributes import TestKernelAttributes
    from warp.tests.cuda.test_mempool import TestMempool
    from warp.tests.cuda.test_multigpu import TestMultiGPU
    from warp.tests.cuda.test_occupancy import TestOccupancy
    from warp.tests.cuda.test_peer import TestPeer
    from warp.tests.cuda.test_pinned import TestPinned
    from warp.tests.cuda.test_streams import TestStreams
    from warp.tests.cuda.test_sync_errors import TestSyncErrors
    from warp.tests.cuda.test_texture import TestTexture
    from warp.tests.cuda.test_texture_compiler import TestTextureCompiler
    from warp.tests.cuda.test_unified_memory import TestUnifiedMemory
    from warp.tests.cuda.test_utils_device import TestUtilsDevice
    from warp.tests.deterministic.test_deterministic_backward import TestDeterministicBackward
    from warp.tests.deterministic.test_deterministic_counter import TestDeterministicCounter
    from warp.tests.deterministic.test_deterministic_graph_capture import TestDeterministicGraph
    from warp.tests.deterministic.test_deterministic_options import TestDeterministicOptions
    from warp.tests.deterministic.test_deterministic_scatter import TestDeterministicScatter
    from warp.tests.deterministic.test_deterministic_sort_prefix import TestDeterministicSortPrefix
    from warp.tests.fem.test_fem_constrained_space import TestFemConstrainedSpace
    from warp.tests.fem.test_fem_dirichlet import TestFemDirichlet
    from warp.tests.fem.test_fem_energy_differentiation import TestFemEnergyDifferentiation
    from warp.tests.fem.test_fem_examples import TestFemDiffusionExamples, TestFemExamples
    from warp.tests.fem.test_fem_field import TestFemField
    from warp.tests.fem.test_fem_fp64 import TestFemFp64
    from warp.tests.fem.test_fem_geometry import TestFemGeometry
    from warp.tests.fem.test_fem_integrate import TestFemIntegrate
    from warp.tests.fem.test_fem_linalg import TestFemLinalg
    from warp.tests.fem.test_fem_matrix_free import TestFemMatrixFree
    from warp.tests.fem.test_fem_multi_env import TestFemMultiEnv
    from warp.tests.fem.test_fem_quadrature import TestFemQuadrature
    from warp.tests.fem.test_fem_shape import TestFemShape
    from warp.tests.geometry.test_bvh import TestBvh
    from warp.tests.geometry.test_closest import TestClosest
    from warp.tests.geometry.test_delaunay import TestDelaunay
    from warp.tests.geometry.test_geometry_obb import TestGeometryOBB
    from warp.tests.geometry.test_geometry_poisson import TestGeometryPoisson
    from warp.tests.geometry.test_geometry_sampling import TestGeometrySampling
    from warp.tests.geometry.test_hash_grid import TestHashGrid
    from warp.tests.geometry.test_intersect_aabb import TestIntersectAABB
    from warp.tests.geometry.test_intersect_tri import TestIntersectTri
    from warp.tests.geometry.test_intersect_tri_tri_self import TestIntersectTriTriSelf
    from warp.tests.geometry.test_marching_cubes import TestMarchingCubes
    from warp.tests.geometry.test_mesh import TestMesh
    from warp.tests.geometry.test_mesh_intersect_hash import TestMeshIntersectHash
    from warp.tests.geometry.test_mesh_query_aabb import TestMeshQueryAABBMethods
    from warp.tests.geometry.test_mesh_query_point import TestMeshQueryPoint
    from warp.tests.geometry.test_mesh_query_point_topology import TestMeshQueryPointTopology
    from warp.tests.geometry.test_mesh_query_ray import TestMeshQueryRay
    from warp.tests.geometry.test_sparse_marching_cubes import TestSparseMarchingCubes
    from warp.tests.geometry.test_surface_nets import TestSurfaceNets
    from warp.tests.geometry.test_swept_volume import TestSweptVolume
    from warp.tests.geometry.test_volume import TestVolume
    from warp.tests.geometry.test_volume_validation import TestVolumeValidation
    from warp.tests.geometry.test_volume_write import TestVolumeWrite
    from warp.tests.interop.test_cutile import (
        TestCutileDeclaration,
        TestCutileHelpers,
        TestCutileKernels,
    )
    from warp.tests.interop.test_dlpack import TestDLPack
    from warp.tests.interop.test_function_dispatch_interop import TestFunctionDispatchInterop
    from warp.tests.interop.test_jax import TestJax
    from warp.tests.interop.test_torch import TestTorch
    from warp.tests.matrix.test_mat import TestMat
    from warp.tests.matrix.test_mat_assign_copy import TestMatAssignCopy
    from warp.tests.matrix.test_mat_basics import TestMatBasics
    from warp.tests.matrix.test_mat_constructors import TestMatConstructors
    from warp.tests.matrix.test_mat_elementwise_ops import TestMatElementwiseOps
    from warp.tests.matrix.test_mat_linalg import TestMatLinalg
    from warp.tests.matrix.test_mat_lite import TestMatLite
    from warp.tests.test_adam import TestAdam
    from warp.tests.test_allocation_tracker import TestAllocTracker
    from warp.tests.test_allocator import (
        TestAllocatorProtocol,
        TestCustomAllocator,
        TestRmmAllocator,
        TestTorchAllocator,
    )
    from warp.tests.test_apic import TestApic
    from warp.tests.test_apic_load_from_bytes import TestApicLoadFromBytes
    from warp.tests.test_apic_mesh import TestApicMesh
    from warp.tests.test_apic_utility_algorithms import TestApicSegmentedSort, TestApicUtilityAlgorithms
    from warp.tests.test_arithmetic import TestArithmetic
    from warp.tests.test_array import TestArray
    from warp.tests.test_array_reduce import TestArrayReduce
    from warp.tests.test_array_subclass import TestArraySubclass
    from warp.tests.test_atomic import TestAtomic
    from warp.tests.test_atomic_bitwise import TestAtomicBitwise
    from warp.tests.test_atomic_cas import TestAtomicCAS
    from warp.tests.test_bf16 import TestBf16, TestBf16MlDtypes
    from warp.tests.test_bit_count import TestBitCount
    from warp.tests.test_block_dim_dispatch import TestBlockDimDispatch
    from warp.tests.test_bool import TestBool
    from warp.tests.test_builtins_resolution import TestBuiltinsResolution
    from warp.tests.test_closest_point_edge_edge import TestClosestPointEdgeEdgeMethods
    from warp.tests.test_codegen import TestCodeGen
    from warp.tests.test_codegen_continue import TestCodeGenContinue
    from warp.tests.test_codegen_instancing import TestCodeGenInstancing
    from warp.tests.test_compilation import TestCompilation
    from warp.tests.test_compile_consts import TestConstants
    from warp.tests.test_composite_component_adjoint import TestCompositeComponentAdjoint
    from warp.tests.test_conditional import TestConditional
    from warp.tests.test_conditional_captures import TestConditionalCaptures
    from warp.tests.test_constant_precision import TestConstantPrecision
    from warp.tests.test_context import TestContext
    from warp.tests.test_copy import TestCopy
    from warp.tests.test_core_library_binary import TestCoreLibraryBinary
    from warp.tests.test_cpu_block_codegen import TestCpuBlockCodegen
    from warp.tests.test_cpu_block_dim import TestCpuBlockDim
    from warp.tests.test_cpu_precompiled_headers import TestCpuPrecompiledHeaders
    from warp.tests.test_cpu_vectorization import TestCpuVectorization
    from warp.tests.test_ctypes import TestCTypes
    from warp.tests.test_cuda_profiler import TestCudaProfiler
    from warp.tests.test_dense import TestDense
    from warp.tests.test_devices import TestDevices
    from warp.tests.test_diagnostics import TestDiagnostics
    from warp.tests.test_enum import TestEnum
    from warp.tests.test_examples import (
        TestCoreExamples,
        TestGeometryExamples,
        TestInteropExamples,
        TestOptimExamples,
    )
    from warp.tests.test_external_build import TestExternalBuild
    from warp.tests.test_external_namespaces import TestExternalNamespaces
    from warp.tests.test_external_native_values import TestExternalNativeValues
    from warp.tests.test_fabricarray import TestFabricArray
    from warp.tests.test_factory_style_array_annotations import TestFactoryStyleArrayAnnotations
    from warp.tests.test_fast_math import TestFastMath
    from warp.tests.test_fixedarray import TestFixedArray
    from warp.tests.test_fp16 import TestFp16
    from warp.tests.test_fsai import TestFSAI
    from warp.tests.test_func import TestFunc
    from warp.tests.test_func_inline import TestFuncInline
    from warp.tests.test_func_parameter_targets import TestFuncParameterTargets
    from warp.tests.test_function_dispatch import TestFunctionDispatch, TestFunctionDispatchDevices
    from warp.tests.test_function_dispatch_recording import TestFunctionDispatchRecording
    from warp.tests.test_future_annotations import TestFutureAnnotations
    from warp.tests.test_generics import TestGenerics
    from warp.tests.test_grad import TestGrad
    from warp.tests.test_grad_customs import TestGradCustoms
    from warp.tests.test_grad_debug import TestGradDebug
    from warp.tests.test_graph import TestGraph
    from warp.tests.test_import import TestImport
    from warp.tests.test_indexedarray import TestIndexedArray
    from warp.tests.test_intersect import TestIntersect
    from warp.tests.test_iter import TestIter
    from warp.tests.test_jet import TestJet, TestJetSpace
    from warp.tests.test_jet_matrix import TestJetMatrix
    from warp.tests.test_jet_ops import TestJetOps
    from warp.tests.test_jet_quat import TestJetQuat
    from warp.tests.test_kernel_cache import TestKernelCache
    from warp.tests.test_large import TestLarge
    from warp.tests.test_launch import TestLaunch
    from warp.tests.test_lerp import TestLerp
    from warp.tests.test_linear_solvers import TestLinearSolvers
    from warp.tests.test_logger import TestLogger
    from warp.tests.test_lvalue import TestLValue
    from warp.tests.test_math import TestMath
    from warp.tests.test_module_contamination import TestModuleContamination
    from warp.tests.test_module_hashing import TestModuleHashing
    from warp.tests.test_module_parallel_load import (
        TestModuleParallelLoad,
        TestParallelLoadSharedHelper,
    )
    from warp.tests.test_module_variants import TestModuleVariants
    from warp.tests.test_modules_lite import TestModuleLite
    from warp.tests.test_noise import TestNoise
    from warp.tests.test_operators import TestOperators
    from warp.tests.test_options import TestCpuKernelCacheKey, TestOptions
    from warp.tests.test_overwrite import TestOverwrite
    from warp.tests.test_print import TestPrint
    from warp.tests.test_quat import TestQuat
    from warp.tests.test_rand import TestRand
    from warp.tests.test_ref import TestRef
    from warp.tests.test_reload import TestReload
    from warp.tests.test_render_opengl import TestOpenGLRenderer
    from warp.tests.test_rounding import TestRounding
    from warp.tests.test_runlength_encode import TestRunlengthEncode
    from warp.tests.test_sanitize import TestSanitize
    from warp.tests.test_scalar_ops import TestScalarOps
    from warp.tests.test_sgd import TestSGD
    from warp.tests.test_smoothstep import TestSmoothstep
    from warp.tests.test_snippet import TestSnippets
    from warp.tests.test_solve_action import TestSolveAction
    from warp.tests.test_sparse import TestSparse
    from warp.tests.test_spatial import TestSpatial
    from warp.tests.test_special_values import TestSpecialValues
    from warp.tests.test_static import TestStatic
    from warp.tests.test_struct import TestStruct
    from warp.tests.test_subscript_types import TestSubscriptTypes
    from warp.tests.test_tape import TestTape
    from warp.tests.test_template_launch_bounds import TestTemplateLaunchBounds
    from warp.tests.test_transient_module import TestTransientModule
    from warp.tests.test_triangle_closest_point import TestTriangleClosestPoint
    from warp.tests.test_types import TestTypes
    from warp.tests.test_unique_module import TestUniqueModule
    from warp.tests.test_utils import TestUtils
    from warp.tests.test_vec import TestVec
    from warp.tests.test_vec_constructors import TestVecConstructors
    from warp.tests.test_vec_lite import TestVecLite
    from warp.tests.test_vec_scalar_ops import TestVecScalarOps
    from warp.tests.test_verify_fp import TestVerifyFP
    from warp.tests.test_version import TestVersion
    from warp.tests.tile.test_tile import TestTile
    from warp.tests.tile.test_tile_atomic_bitwise import TestTileAtomicBitwise
    from warp.tests.tile.test_tile_block_dim_mismatch import TestTileBlockDimMismatch
    from warp.tests.tile.test_tile_cholesky import TestTileCholesky
    from warp.tests.tile.test_tile_cholesky_no_mathdx import TestTileCholeskyNoMathDx
    from warp.tests.tile.test_tile_composite_row import TestTileCompositeRow
    from warp.tests.tile.test_tile_construction import TestTileConstruction
    from warp.tests.tile.test_tile_empty import TestTileEmpty
    from warp.tests.tile.test_tile_fft import TestTileFFT
    from warp.tests.tile.test_tile_fft_no_mathdx import TestTileFFTNoMathDx
    from warp.tests.tile.test_tile_func_arg import TestTileFuncArg
    from warp.tests.tile.test_tile_fused_ops import TestTileFusedOps
    from warp.tests.tile.test_tile_large_offsets import TestTileLargeOffsets
    from warp.tests.tile.test_tile_ldlt import TestTileLDLT
    from warp.tests.tile.test_tile_load import TestTileLoad
    from warp.tests.tile.test_tile_load_assign import TestTileLoadAssign
    from warp.tests.tile.test_tile_load_extract import TestTileLoadExtract
    from warp.tests.tile.test_tile_load_indexed import TestTileLoadIndexed
    from warp.tests.tile.test_tile_load_vectorized import TestTileLoadVectorized
    from warp.tests.tile.test_tile_low_precision_stack import TestTileLowPrecisionStack
    from warp.tests.tile.test_tile_lu import TestTileLU
    from warp.tests.tile.test_tile_matmul import TestTileMatmul
    from warp.tests.tile.test_tile_matmul_no_mathdx import TestTileMatmulNoMathDx
    from warp.tests.tile.test_tile_matmul_strides import TestTileMatmulStrides
    from warp.tests.tile.test_tile_oob import TestTileOOB
    from warp.tests.tile.test_tile_print import TestTilePrint
    from warp.tests.tile.test_tile_reduce import TestTileReduce
    from warp.tests.tile.test_tile_shared_memory import (
        TestTileSharedMemory,
        TestTileSharedMemoryMessages,
    )
    from warp.tests.tile.test_tile_solve import TestTileSolve
    from warp.tests.tile.test_tile_solve_no_mathdx import TestTileSolveNoMathDx
    from warp.tests.tile.test_tile_sort import TestTileSort
    from warp.tests.tile.test_tile_stack import TestTileStack
    from warp.tests.tile.test_tile_struct import TestTileStruct
    from warp.tests.tile.test_tile_view import TestTileView

    test_classes = [
        TestAdam,
        TestAllocTracker,
        TestAllocatorProtocol,
        TestApic,
        TestApicLoadFromBytes,
        TestApicMesh,
        TestApicSegmentedSort,
        TestApicUtilityAlgorithms,
        TestArithmetic,
        TestArray,
        TestArrayFillCapture,
        TestArrayReduce,
        TestArraySubclass,
        TestAsync,
        TestAtomic,
        TestAtomicBitwise,
        TestAtomicCAS,
        TestBf16,
        TestBf16MlDtypes,
        TestBitCount,
        TestBlockDimDispatch,
        TestBool,
        TestBuiltinsResolution,
        TestBvh,
        TestCaptureMode,
        TestCaptureRelease,
        TestClangCUDA,
        TestClosestPointEdgeEdgeMethods,
        TestClusterDim,
        TestCodeGen,
        TestCodeGenContinue,
        TestCodeGenInstancing,
        TestCompilation,
        TestCompositeComponentAdjoint,
        TestConstants,
        TestConditional,
        TestConditionalCaptures,
        TestConstantPrecision,
        TestContext,
        TestCopy,
        TestCoreLibraryBinary,
        TestCpuBlockCodegen,
        TestCpuBlockDim,
        TestCpuKernelCacheKey,
        TestCpuPrecompiledHeaders,
        TestCpuVectorization,
        TestCTypes,
        TestCudaArchSuffix,
        TestCudaProfiler,
        TestCustomAllocator,
        TestCutileDeclaration,
        TestCutileHelpers,
        TestCutileKernels,
        TestDelaunay,
        TestDense,
        TestDeterministicBackward,
        TestDeterministicCounter,
        TestDeterministicGraph,
        TestDeterministicOptions,
        TestDeterministicScatter,
        TestDeterministicSortPrefix,
        TestDevices,
        TestDiagnostics,
        TestDLPack,
        TestEnum,
        TestExternalBuild,
        TestExternalNamespaces,
        TestExternalNativeValues,
        TestCoreExamples,
        TestGeometryExamples,
        TestInteropExamples,
        TestOptimExamples,
        TestFactoryStyleArrayAnnotations,
        TestFabricArray,
        TestFastMath,
        TestFemDiffusionExamples,
        TestFemConstrainedSpace,
        TestFemDirichlet,
        TestFemExamples,
        TestFemField,
        TestFemEnergyDifferentiation,
        TestFemFp64,
        TestFemGeometry,
        TestFemIntegrate,
        TestFemLinalg,
        TestFemMatrixFree,
        TestFemMultiEnv,
        TestFemQuadrature,
        TestFemShape,
        TestFixedArray,
        TestFp16,
        TestFSAI,
        TestFunc,
        TestFuncInline,
        TestFuncParameterTargets,
        TestFunctionDispatch,
        TestFunctionDispatchDevices,
        TestFunctionDispatchInterop,
        TestFunctionDispatchRecording,
        TestFutureAnnotations,
        TestGenerics,
        TestGeometryPoisson,
        TestGeometrySampling,
        TestGrad,
        TestGradCustoms,
        TestGradDebug,
        TestGraph,
        TestHashGrid,
        TestImport,
        TestIndexedArray,
        TestIntersect,
        TestIter,
        TestJax,
        TestJet,
        TestJetSpace,
        TestJetQuat,
        TestJetOps,
        TestJetMatrix,
        TestKernelAttributes,
        TestKernelCache,
        TestLarge,
        TestLaunch,
        TestLerp,
        TestLinearSolvers,
        TestSolveAction,
        TestLogger,
        TestLValue,
        TestGeometryOBB,
        TestMarchingCubes,
        TestSparseMarchingCubes,
        TestSurfaceNets,
        TestMat,
        TestMatConstructors,
        TestMatLite,
        TestMatAssignCopy,
        TestMatBasics,
        TestMatElementwiseOps,
        TestMatLinalg,
        TestMath,
        TestCudaMaxRegisters,
        TestMempool,
        TestMesh,
        TestIntersectAABB,
        TestClosest,
        TestIntersectTri,
        TestIntersectTriTriSelf,
        TestMeshIntersectHash,
        TestMeshQueryAABBMethods,
        TestMeshQueryPoint,
        TestMeshQueryPointTopology,
        TestMeshQueryRay,
        TestSweptVolume,
        TestModuleContamination,
        TestModuleHashing,
        TestModuleLite,
        TestModuleParallelLoad,
        TestModuleVariants,
        TestMultiGPU,
        TestNoise,
        TestOccupancy,
        TestOperators,
        TestOptions,
        TestOverwrite,
        TestParallelLoadSharedHelper,
        TestPeer,
        TestPinned,
        TestPrint,
        TestQuat,
        TestRand,
        TestRef,
        TestReload,
        TestOpenGLRenderer,
        TestRmmAllocator,
        TestRounding,
        TestRunlengthEncode,
        TestSanitize,
        TestScalarOps,
        TestSGD,
        TestCudaSmemSpilling,
        TestSmoothstep,
        TestSnippets,
        TestSparse,
        TestSpatial,
        TestSpecialValues,
        TestStatic,
        TestStreams,
        TestStruct,
        TestSubscriptTypes,
        TestSyncErrors,
        TestTape,
        TestTemplateLaunchBounds,
        TestTexture,
        TestTextureCompiler,
        TestTile,
        TestTileAtomicBitwise,
        TestTileBlockDimMismatch,
        TestTileCholesky,
        TestTileCholeskyNoMathDx,
        TestTileLU,
        TestTileCompositeRow,
        TestTileConstruction,
        TestTileEmpty,
        TestTileFFT,
        TestTileFFTNoMathDx,
        TestTileFuncArg,
        TestTileFusedOps,
        TestTileLargeOffsets,
        TestTileLDLT,
        TestTileLoad,
        TestTileLoadAssign,
        TestTileLoadExtract,
        TestTileLoadIndexed,
        TestTileLoadVectorized,
        TestTileLowPrecisionStack,
        TestTileMatmul,
        TestTileMatmulNoMathDx,
        TestTileMatmulStrides,
        TestTileOOB,
        TestTilePrint,
        TestTileReduce,
        TestTileSharedMemory,
        TestTileSharedMemoryMessages,
        TestTileSolve,
        TestTileSolveNoMathDx,
        TestTileSort,
        TestTileStack,
        TestTileStruct,
        TestTileView,
        TestTorch,
        TestTorchAllocator,
        TestTransientModule,
        TestTriangleClosestPoint,
        TestTypes,
        TestUniqueModule,
        TestUnifiedMemory,
        TestUtils,
        TestUtilsDevice,
        TestVec,
        TestVecConstructors,
        TestVecLite,
        TestVecScalarOps,
        TestVerifyFP,
        TestVersion,
        TestVolume,
        TestVolumeValidation,
        TestVolumeWrite,
    ]

    return _create_suite_from_test_classes(test_loader, test_classes)


def debug_suite(test_loader: unittest.TestLoader = unittest.defaultTestLoader):
    """Focused test suite for validating warp.config.mode = "debug".

    Debug mode enables additional checks and full debug information, which is
    significantly slower. On Linux with CUDA Toolkit 13.1 and newer, NVRTC
    device-debug compilation can corrupt later release-mode kernels in the same
    process, so affected tests must isolate debug and release compilation. This
    suite targets tests most likely to break specifically in debug mode: codegen,
    gradients, generics, tile operations, and complex kernel compilation
    patterns.

    Usage:
        python -m warp.tests --suite debug --warp-debug

    Known debug-mode failures:
        - fem.test_fem_geometry: test_deformed_geometry_cuda_0 exceeds the
          available memory on a 24 GiB MIG device

    tile.test_tile_struct is no longer listed above:
    tile.test_tile_low_precision_stack now covers its CUDA error 719 case
    without pulling that memory-heavy class into the parallel debug suite.

    The GitLab GPU job runs up to eight worker processes that share one GPU.
    It uses ``--isolate-test-processes`` so each process runs one class-level
    suite and exits, releasing its CUDA context before the worker slot is
    reused. The runner model is not pinned here and most GitLab GPUs have
    48 GB or more, so the budget is set by the smallest device the suite should
    still fit on: 24 GiB, which covers a quarter-slice MIG partition of an RTX
    PRO 6000 as well as a developer machine with an RTX 3090. A class is
    excluded when its isolated peak device memory exceeds the per-worker share
    of roughly 3 GiB. Measure a candidate by running its class alone in debug
    mode before adding it here.

    Excluded on that basis:
        - test_examples, fem.test_fem_examples, cuda.test_async, and
          fem.test_fem_fp64 spawn subprocesses that each add a CUDA context
        - fem.test_fem_integrate, fem.test_fem_multi_env, test_sparse, and
          test_copy, whose test_copy_large_stride allocates 6 GB on its own
    """
    # Keep imports lazy so importing this helper does not register unrelated
    # test kernels before a focused debug suite is selected.
    from warp.tests.aot.test_module_aot import TestModuleAOT
    from warp.tests.cuda.test_array_fill_capture import TestArrayFillCapture
    from warp.tests.cuda.test_capture_mode import TestCaptureMode
    from warp.tests.cuda.test_clang_cuda import TestClangCUDA
    from warp.tests.cuda.test_cluster_dim import TestClusterDim
    from warp.tests.cuda.test_cuda_arch_suffix import TestCudaArchSuffix
    from warp.tests.cuda.test_ipc import TestIpc
    from warp.tests.cuda.test_mempool import TestMempool
    from warp.tests.cuda.test_occupancy import TestOccupancy
    from warp.tests.cuda.test_peer import TestPeer
    from warp.tests.cuda.test_pinned import TestPinned
    from warp.tests.cuda.test_streams import TestStreams
    from warp.tests.cuda.test_texture import TestTexture
    from warp.tests.cuda.test_unified_memory import TestUnifiedMemory
    from warp.tests.deterministic.test_deterministic_backward import TestDeterministicBackward
    from warp.tests.deterministic.test_deterministic_counter import TestDeterministicCounter
    from warp.tests.deterministic.test_deterministic_graph_capture import TestDeterministicGraph
    from warp.tests.deterministic.test_deterministic_options import TestDeterministicOptions
    from warp.tests.deterministic.test_deterministic_scatter import TestDeterministicScatter
    from warp.tests.deterministic.test_deterministic_sort_prefix import TestDeterministicSortPrefix
    from warp.tests.fem.test_fem_linalg import TestFemLinalg
    from warp.tests.geometry.test_bvh import TestBvh
    from warp.tests.geometry.test_geometry_obb import TestGeometryOBB
    from warp.tests.geometry.test_grouped_bvh import TestGroupedBvh
    from warp.tests.geometry.test_hash_grid import TestHashGrid
    from warp.tests.geometry.test_marching_cubes import TestMarchingCubes
    from warp.tests.geometry.test_mesh import TestMesh
    from warp.tests.geometry.test_mesh_query_point import TestMeshQueryPoint
    from warp.tests.geometry.test_mesh_query_ray import TestMeshQueryRay
    from warp.tests.geometry.test_surface_nets import TestSurfaceNets
    from warp.tests.geometry.test_volume import TestVolume
    from warp.tests.geometry.test_volume_validation import TestVolumeValidation
    from warp.tests.geometry.test_volume_write import TestVolumeWrite
    from warp.tests.interop.test_dlpack import TestDLPack
    from warp.tests.matrix.test_mat import TestMat
    from warp.tests.matrix.test_mat_assign_copy import TestMatAssignCopy
    from warp.tests.matrix.test_mat_basics import TestMatBasics
    from warp.tests.matrix.test_mat_constructors import TestMatConstructors
    from warp.tests.matrix.test_mat_elementwise_ops import TestMatElementwiseOps
    from warp.tests.matrix.test_mat_linalg import TestMatLinalg
    from warp.tests.matrix.test_mat_lite import TestMatLite
    from warp.tests.test_adam import TestAdam
    from warp.tests.test_allocation_tracker import TestAllocTracker
    from warp.tests.test_allocator import (
        TestAllocatorProtocol,
        TestCustomAllocator,
        TestRmmAllocator,
        TestTorchAllocator,
    )
    from warp.tests.test_apic import TestApic
    from warp.tests.test_apic_load_from_bytes import TestApicLoadFromBytes
    from warp.tests.test_apic_mesh import TestApicMesh
    from warp.tests.test_apic_utility_algorithms import TestApicSegmentedSort, TestApicUtilityAlgorithms
    from warp.tests.test_arithmetic import TestArithmetic
    from warp.tests.test_array import TestArray
    from warp.tests.test_array_reduce import TestArrayReduce
    from warp.tests.test_assert import TestAssertDebug, TestAssertModeSwitch, TestAssertRelease
    from warp.tests.test_atomic import TestAtomic
    from warp.tests.test_atomic_bitwise import TestAtomicBitwise
    from warp.tests.test_atomic_cas import TestAtomicCAS
    from warp.tests.test_bf16 import TestBf16, TestBf16MlDtypes
    from warp.tests.test_bit_count import TestBitCount
    from warp.tests.test_block_dim_dispatch import TestBlockDimDispatch
    from warp.tests.test_bool import TestBool
    from warp.tests.test_builtins_resolution import TestBuiltinsResolution
    from warp.tests.test_closest_point_edge_edge import TestClosestPointEdgeEdgeMethods
    from warp.tests.test_codegen import TestCodeGen
    from warp.tests.test_codegen_continue import TestCodeGenContinue
    from warp.tests.test_codegen_instancing import TestCodeGenInstancing
    from warp.tests.test_coloring import TestColoring
    from warp.tests.test_compilation import TestCompilation
    from warp.tests.test_compile_consts import TestConstants
    from warp.tests.test_composite_component_adjoint import TestCompositeComponentAdjoint
    from warp.tests.test_conditional import TestConditional
    from warp.tests.test_conditional_captures import TestConditionalCaptures
    from warp.tests.test_constant_precision import TestConstantPrecision
    from warp.tests.test_context import TestContext
    from warp.tests.test_cpu_block_codegen import TestCpuBlockCodegen
    from warp.tests.test_cpu_block_dim import TestCpuBlockDim
    from warp.tests.test_cpu_precompiled_headers import TestCpuPrecompiledHeaders
    from warp.tests.test_ctypes import TestCTypes
    from warp.tests.test_cuda_profiler import TestCudaProfiler
    from warp.tests.test_dense import TestDense
    from warp.tests.test_devices import TestDevices
    from warp.tests.test_diagnostics import TestDiagnostics
    from warp.tests.test_enum import TestEnum
    from warp.tests.test_fabricarray import TestFabricArray
    from warp.tests.test_factory_style_array_annotations import TestFactoryStyleArrayAnnotations
    from warp.tests.test_fast_math import TestFastMath
    from warp.tests.test_fixedarray import TestFixedArray
    from warp.tests.test_fp16 import TestFp16
    from warp.tests.test_fsai import TestFSAI
    from warp.tests.test_func import TestFunc
    from warp.tests.test_func_parameter_targets import TestFuncParameterTargets
    from warp.tests.test_future_annotations import TestFutureAnnotations
    from warp.tests.test_generics import TestGenerics
    from warp.tests.test_grad import TestGrad
    from warp.tests.test_grad_customs import TestGradCustoms
    from warp.tests.test_grad_debug import TestGradDebug
    from warp.tests.test_graph import TestGraph
    from warp.tests.test_implicit_init import (
        TestImplicitInitArrayFromData,
        TestImplicitInitArrayFromPtr,
        TestImplicitInitBuiltinCall,
        TestImplicitInitGetCudaDeviceCount,
        TestImplicitInitGetCudaDevices,
        TestImplicitInitGetDevice,
        TestImplicitInitGetDevices,
        TestImplicitInitGetPreferredDevice,
        TestImplicitInitIsCpuAvailable,
        TestImplicitInitIsCudaAvailable,
        TestImplicitInitIsDeviceAvailable,
        TestImplicitInitIsMempoolAccessEnabled,
        TestImplicitInitIsMempoolAccessSupported,
        TestImplicitInitIsMempoolEnabled,
        TestImplicitInitIsMempoolSupported,
        TestImplicitInitIsPeerAccessEnabled,
        TestImplicitInitIsPeerAccessSupported,
        TestImplicitInitLaunch,
        TestImplicitInitSetDevice,
        TestImplicitInitStructMemberInit,
        TestImplicitInitTape,
    )
    from warp.tests.test_import import TestImport
    from warp.tests.test_indexedarray import TestIndexedArray
    from warp.tests.test_intersect import TestIntersect
    from warp.tests.test_iter import TestIter
    from warp.tests.test_kernel_cache import TestKernelCache
    from warp.tests.test_launch import TestLaunch
    from warp.tests.test_lerp import TestLerp
    from warp.tests.test_logger import TestLogger
    from warp.tests.test_lvalue import TestLValue
    from warp.tests.test_map import TestMap, TestMapDebug
    from warp.tests.test_math import TestMath
    from warp.tests.test_module_contamination import TestModuleContamination
    from warp.tests.test_module_hashing import (
        TestModuleHasherKernelOptions,
        TestModuleHashing,
        TestOptionResolution,
    )
    from warp.tests.test_module_parallel_load import TestModuleParallelLoad, TestParallelLoadSharedHelper
    from warp.tests.test_module_variants import TestModuleVariants
    from warp.tests.test_modules_lite import TestModuleLite
    from warp.tests.test_noise import TestNoise
    from warp.tests.test_operators import TestOperators
    from warp.tests.test_options import TestOptions
    from warp.tests.test_overwrite import TestOverwrite
    from warp.tests.test_print import TestPrint
    from warp.tests.test_quat import TestQuat
    from warp.tests.test_quat_assign_copy import TestQuatAssignCopy
    from warp.tests.test_rand import TestRand
    from warp.tests.test_ref import TestRef
    from warp.tests.test_reload import TestReload
    from warp.tests.test_render_opengl import TestOpenGLRenderer
    from warp.tests.test_rounding import TestRounding
    from warp.tests.test_runlength_encode import TestRunlengthEncode
    from warp.tests.test_scalar_ops import TestScalarOps
    from warp.tests.test_sgd import TestSGD
    from warp.tests.test_smoothstep import TestSmoothstep
    from warp.tests.test_snippet import TestSnippets
    from warp.tests.test_spatial import TestSpatial
    from warp.tests.test_spatial_assign_copy import TestSpatialAssignCopy
    from warp.tests.test_special_values import TestSpecialValues
    from warp.tests.test_static import TestStatic
    from warp.tests.test_struct import TestStruct
    from warp.tests.test_subscript_types import TestSubscriptTypes
    from warp.tests.test_tape import TestTape
    from warp.tests.test_template_launch_bounds import TestTemplateLaunchBounds
    from warp.tests.test_transient_module import TestTransientModule
    from warp.tests.test_triangle_closest_point import TestTriangleClosestPoint
    from warp.tests.test_tuple import TestTuple
    from warp.tests.test_types import TestTypes
    from warp.tests.test_unique_module import TestUniqueModule
    from warp.tests.test_unpack import TestUnpack
    from warp.tests.test_utils import TestUtils
    from warp.tests.test_vec import TestVec
    from warp.tests.test_vec_assign_copy import TestVecAssignCopy
    from warp.tests.test_vec_constructors import TestVecConstructors
    from warp.tests.test_vec_lite import TestVecLite
    from warp.tests.test_vec_scalar_ops import TestVecScalarOps
    from warp.tests.test_verify_fp import TestVerifyFP
    from warp.tests.test_version import TestVerifyLibraryVersion, TestVersion
    from warp.tests.tile.test_tile import TestTile
    from warp.tests.tile.test_tile_atomic_bitwise import TestTileAtomicBitwise
    from warp.tests.tile.test_tile_block_dim_mismatch import TestTileBlockDimMismatch
    from warp.tests.tile.test_tile_cholesky import TestTileCholesky
    from warp.tests.tile.test_tile_cholesky_no_mathdx import TestTileCholeskyNoMathDx
    from warp.tests.tile.test_tile_composite_row import TestTileCompositeRow
    from warp.tests.tile.test_tile_construction import TestTileConstruction
    from warp.tests.tile.test_tile_empty import TestTileEmpty
    from warp.tests.tile.test_tile_fft import TestTileFFT
    from warp.tests.tile.test_tile_fft_no_mathdx import TestTileFFTNoMathDx
    from warp.tests.tile.test_tile_func_arg import TestTileFuncArg
    from warp.tests.tile.test_tile_fused_ops import TestTileFusedOps
    from warp.tests.tile.test_tile_large_offsets import TestTileLargeOffsets
    from warp.tests.tile.test_tile_ldlt import TestTileLDLT
    from warp.tests.tile.test_tile_load import TestTileLoad
    from warp.tests.tile.test_tile_load_assign import TestTileLoadAssign
    from warp.tests.tile.test_tile_load_extract import TestTileLoadExtract
    from warp.tests.tile.test_tile_load_indexed import TestTileLoadIndexed
    from warp.tests.tile.test_tile_load_vectorized import TestTileLoadVectorized
    from warp.tests.tile.test_tile_low_precision_stack import TestTileLowPrecisionStack
    from warp.tests.tile.test_tile_lu import TestTileLU
    from warp.tests.tile.test_tile_matmul import TestTileMatmul
    from warp.tests.tile.test_tile_matmul_no_mathdx import TestTileMatmulNoMathDx
    from warp.tests.tile.test_tile_matmul_strides import TestTileMatmulStrides
    from warp.tests.tile.test_tile_oob import TestTileOOB
    from warp.tests.tile.test_tile_print import TestTilePrint
    from warp.tests.tile.test_tile_reduce import TestTileReduce
    from warp.tests.tile.test_tile_shared_memory import TestTileSharedMemory, TestTileSharedMemoryMessages
    from warp.tests.tile.test_tile_solve import TestTileSolve
    from warp.tests.tile.test_tile_solve_no_mathdx import TestTileSolveNoMathDx
    from warp.tests.tile.test_tile_sort import TestTileSort
    from warp.tests.tile.test_tile_stack import TestTileStack
    from warp.tests.tile.test_tile_view import TestTileView

    test_classes = [
        # Codegen & compilation
        TestBuiltinsResolution,
        TestCodeGen,
        TestCodeGenContinue,
        TestCodeGenInstancing,
        TestCompositeComponentAdjoint,
        TestConditional,
        TestConstants,
        TestConstantPrecision,
        TestCpuBlockCodegen,
        TestCpuBlockDim,
        TestEnum,
        TestFastMath,
        TestFunc,
        TestFuncParameterTargets,
        TestGenerics,
        TestMath,
        TestModuleHashing,
        TestOperators,
        TestOptions,
        TestRef,
        TestScalarOps,
        TestStatic,
        # Gradients
        TestGrad,
        TestGradCustoms,
        TestGradDebug,
        TestTape,
        # Determinism
        TestDeterministicBackward,
        TestDeterministicCounter,
        TestDeterministicGraph,
        TestDeterministicOptions,
        TestDeterministicScatter,
        TestDeterministicSortPrefix,
        # Types & operators
        TestArithmetic,
        TestAtomic,
        TestBitCount,
        TestFp16,
        TestLValue,
        TestStruct,
        TestTypes,
        # Tile (debug-safe)
        TestTile,
        TestTileAtomicBitwise,
        TestTileBlockDimMismatch,
        TestTileCompositeRow,
        TestTileConstruction,
        TestTileFFT,
        TestTileFFTNoMathDx,
        TestTileLoad,
        TestTileLoadAssign,
        TestTileLoadExtract,
        TestTileLoadIndexed,
        TestTileLoadVectorized,
        TestTileLowPrecisionStack,
        TestTileMatmulNoMathDx,
        TestTileMatmulStrides,
        TestTileOOB,
        TestTilePrint,
        TestTileReduce,
        TestTileSharedMemory,
        TestTileSharedMemoryMessages,
        TestTileSort,
        TestTileView,
        # Geometry
        TestBvh,
        TestMesh,
        # Matrix
        TestMatLinalg,
        # Subsystem representatives
        TestApicSegmentedSort,
        TestApicUtilityAlgorithms,
        TestLaunch,
        TestSpatial,
        # Additional classes verified to pass under debug mode within the job's time budget.
        TestModuleAOT,
        TestArrayFillCapture,
        TestCaptureMode,
        TestClangCUDA,
        TestClusterDim,
        TestConditionalCaptures,
        TestCudaArchSuffix,
        TestIpc,
        TestMempool,
        TestOccupancy,
        TestPeer,
        TestPinned,
        TestStreams,
        TestTexture,
        TestUnifiedMemory,
        TestFemLinalg,
        TestHashGrid,
        TestGeometryOBB,
        TestMarchingCubes,
        TestSurfaceNets,
        TestVolume,
        TestVolumeValidation,
        TestVolumeWrite,
        TestDLPack,
        TestMatAssignCopy,
        TestMatBasics,
        TestMatConstructors,
        TestMatElementwiseOps,
        TestMatLite,
        TestAdam,
        TestFSAI,
        TestAllocTracker,
        TestAllocatorProtocol,
        TestCustomAllocator,
        TestRmmAllocator,
        TestTorchAllocator,
        TestApic,
        TestApicLoadFromBytes,
        TestApicMesh,
        TestArray,
        TestArrayReduce,
        TestAssertDebug,
        TestAssertModeSwitch,
        TestAssertRelease,
        TestAtomicBitwise,
        TestAtomicCAS,
        TestBf16,
        TestBf16MlDtypes,
        TestBlockDimDispatch,
        TestBool,
        TestClosestPointEdgeEdgeMethods,
        TestColoring,
        TestCompilation,
        TestContext,
        TestCpuPrecompiledHeaders,
        TestCTypes,
        TestCudaProfiler,
        TestDense,
        TestDevices,
        TestDiagnostics,
        TestFactoryStyleArrayAnnotations,
        TestFixedArray,
        TestFutureAnnotations,
        TestImplicitInitArrayFromData,
        TestImplicitInitArrayFromPtr,
        TestImplicitInitBuiltinCall,
        TestImplicitInitGetCudaDeviceCount,
        TestImplicitInitGetCudaDevices,
        TestImplicitInitGetDevice,
        TestImplicitInitGetDevices,
        TestImplicitInitGetPreferredDevice,
        TestImplicitInitIsCpuAvailable,
        TestImplicitInitIsCudaAvailable,
        TestImplicitInitIsDeviceAvailable,
        TestImplicitInitIsMempoolAccessEnabled,
        TestImplicitInitIsMempoolAccessSupported,
        TestImplicitInitIsMempoolEnabled,
        TestImplicitInitIsMempoolSupported,
        TestImplicitInitIsPeerAccessEnabled,
        TestImplicitInitIsPeerAccessSupported,
        TestImplicitInitLaunch,
        TestImplicitInitSetDevice,
        TestImplicitInitStructMemberInit,
        TestImplicitInitTape,
        TestImport,
        TestIndexedArray,
        TestIntersect,
        TestIter,
        TestKernelCache,
        TestLerp,
        TestLogger,
        TestMap,
        TestMapDebug,
        TestModuleContamination,
        TestModuleParallelLoad,
        TestParallelLoadSharedHelper,
        TestModuleLite,
        TestModuleVariants,
        TestNoise,
        TestOverwrite,
        TestPrint,
        TestQuat,
        TestQuatAssignCopy,
        TestRand,
        TestReload,
        TestOpenGLRenderer,
        TestRounding,
        TestRunlengthEncode,
        TestSGD,
        TestSmoothstep,
        TestSnippets,
        TestSpatialAssignCopy,
        TestSpecialValues,
        TestSubscriptTypes,
        TestTemplateLaunchBounds,
        TestTransientModule,
        TestTriangleClosestPoint,
        TestTuple,
        TestUniqueModule,
        TestUnpack,
        TestUtils,
        TestVec,
        TestVecAssignCopy,
        TestVecConstructors,
        TestVecLite,
        TestVerifyFP,
        TestVerifyLibraryVersion,
        TestVersion,
        TestTileCholeskyNoMathDx,
        TestTileLU,
        TestTileEmpty,
        TestTileFuncArg,
        TestTileFusedOps,
        TestTileLargeOffsets,
        TestTileLDLT,
        TestTileSolve,
        TestTileSolveNoMathDx,
        TestTileStack,
        TestGroupedBvh,
        TestMeshQueryPoint,
        TestMeshQueryRay,
        TestMat,
        TestFabricArray,
        TestGraph,
        TestModuleHasherKernelOptions,
        TestOptionResolution,
        TestVecScalarOps,
        TestTileCholesky,
        TestTileMatmul,
    ]

    return _create_suite_from_test_classes(test_loader, test_classes)


def llvm_cuda_suite(test_loader: unittest.TestLoader = unittest.defaultTestLoader):
    """Focused test suite for validating ``warp.config.llvm_cuda = True``.

    NVRTC compiles Warp's native code with ``--device-as-default-execution-space``,
    which treats functions without ``CUDA_CALLABLE`` as device functions.
    Clang-based toolchains such as HIP treat them as host functions and reject
    device code that calls them, as does the Clang backend that ``llvm_cuda``
    selects.

    The suite runs every discovered test class except those in ``excluded``, so
    new test classes run with the Clang backend without being listed here. Each
    excluded class lists the known causes of its failures. After fixing a cause,
    delete its variable; Ruff then flags each entry that still lists it. Delete
    an entry once its class passes with ``--warp-llvm-cuda``. Tests that run in
    a child process still compile with NVRTC.

    Usage:
        python -m warp.tests --suite llvm-cuda --warp-llvm-cuda
    """
    # Known causes of failures with the Clang backend.
    aot_apic = "AOT and APIC reject modules compiled with llvm_cuda."
    child_process = "Runs each example in a child process, which compiles with NVRTC regardless of --warp-llvm-cuda."
    cluster_ptx = "Clang always emits sm_75 PTX, so cluster probes fail to JIT on sm_90+ GPUs."
    fast_math = "llvm_cuda ignores the fast_math option."
    mathdx = "llvm_cuda can't link mathdx code."
    no_align = "cuda_crt.h lacks __align__."
    no_atomic_bitwise = "cuda_crt.h lacks atomicAnd/atomicOr/atomicXor."
    no_shfl_64 = "cuda_crt.h lacks __shfl_down_sync/__shfl_xor_sync for 64-bit types."
    no_shfl_up = "cuda_crt.h lacks __shfl_up_sync."
    shared_ctor = "tile.h declares a __shared__ variable whose type has a constructor."
    shared_init = "One test's control case relies on NVRTC accepting a __shared__ initializer with a warning."
    texture_zeros = "Texture sampling returns zeros with llvm_cuda."
    ulp = "Float results differ from NVRTC by 1 ulp."
    verify_fp = "llvm_cuda ignores the verify_fp option."

    excluded = {
        "warp.tests.aot.test_module_aot.TestModuleAOT": [aot_apic],
        "warp.tests.cuda.test_cluster_dim.TestClusterDim": [cluster_ptx],
        "warp.tests.cuda.test_kernel_attributes.TestKernelAttributes": [no_align],
        "warp.tests.cuda.test_occupancy.TestOccupancy": [no_align],
        "warp.tests.cuda.test_texture.TestTexture": [texture_zeros],
        "warp.tests.cuda.test_texture_compiler.TestTextureCompiler": [texture_zeros],
        "warp.tests.deterministic.test_deterministic_counter.TestDeterministicCounter": [no_atomic_bitwise],
        "warp.tests.fem.test_fem_constrained_space.TestFemConstrainedSpace": [no_shfl_64, no_atomic_bitwise],
        "warp.tests.fem.test_fem_dirichlet.TestFemDirichlet": [no_shfl_64],
        "warp.tests.fem.test_fem_energy_differentiation.TestFemEnergyDifferentiation": [no_shfl_64],
        "warp.tests.fem.test_fem_examples.TestFemDiffusionExamples": [child_process],
        "warp.tests.fem.test_fem_examples.TestFemExamples": [child_process],
        "warp.tests.fem.test_fem_fp64.TestFemFp64": [no_shfl_64, no_atomic_bitwise],
        "warp.tests.fem.test_fem_geometry.TestFemGeometry": [no_atomic_bitwise],
        "warp.tests.fem.test_fem_integrate.TestFemIntegrate": [no_shfl_64],
        "warp.tests.fem.test_fem_matrix_free.TestFemMatrixFree": [no_shfl_64],
        "warp.tests.fem.test_fem_multi_env.TestFemMultiEnv": [no_atomic_bitwise],
        "warp.tests.fem.test_fem_quadrature.TestFemQuadrature": [no_shfl_64],
        "warp.tests.test_apic.TestApic": [mathdx, aot_apic],
        "warp.tests.test_atomic_bitwise.TestAtomicBitwise": [no_atomic_bitwise],
        "warp.tests.test_codegen.TestCodeGen": [ulp],
        "warp.tests.test_composite_component_adjoint.TestCompositeComponentAdjoint": [no_atomic_bitwise],
        "warp.tests.test_examples.TestCoreExamples": [child_process],
        "warp.tests.test_examples.TestGeometryExamples": [child_process],
        "warp.tests.test_examples.TestInteropExamples": [child_process],
        "warp.tests.test_examples.TestOptimExamples": [child_process],
        "warp.tests.test_examples.TestTileExamples": [child_process],
        "warp.tests.test_fast_math.TestFastMath": [fast_math],
        "warp.tests.test_grad_customs.TestGradCustoms": [mathdx],
        "warp.tests.test_linear_solvers.TestLinearSolvers": [no_shfl_64, no_shfl_up, mathdx],
        "warp.tests.test_map.TestMap": [ulp],
        "warp.tests.test_solve_action.TestSolveAction": [no_shfl_64, no_shfl_up, mathdx],
        "warp.tests.test_sparse.TestSparse": [no_shfl_64],
        "warp.tests.test_tuple.TestTuple": [ulp],
        "warp.tests.test_verify_fp.TestVerifyFP": [verify_fp],
        "warp.tests.tile.test_tile_atomic_bitwise.TestTileAtomicBitwise": [no_atomic_bitwise],
        "warp.tests.tile.test_tile_cholesky.TestTileCholesky": [mathdx],
        "warp.tests.tile.test_tile_fft.TestTileFFT": [mathdx],
        "warp.tests.tile.test_tile_matmul.TestTileMatmul": [mathdx],
        "warp.tests.tile.test_tile_matmul_strides.TestTileMatmulStrides": [mathdx],
        "warp.tests.tile.test_tile_reduce.TestTileReduce": [no_shfl_up, shared_init],
        "warp.tests.tile.test_tile_solve.TestTileSolve": [mathdx],
        "warp.tests.tile.test_tile_sort.TestTileSort": [no_shfl_64, no_shfl_up],
        "warp.tests.tile.test_tile_struct.TestTileStruct": [shared_ctor, no_shfl_64],
    }

    # Resolve names by import rather than against discovery, which drops
    # classes left without tests by -k or missing optional dependencies.
    for name in excluded:
        module_name, class_name = name.rsplit(".", 1)
        try:
            getattr(importlib.import_module(module_name), class_name)
        except (ImportError, AttributeError) as e:
            raise RuntimeError(f"Cannot resolve excluded test class '{name}'; update or remove its entry") from e

    suite = unittest.TestSuite()
    for class_suite in _iter_class_suites(auto_discover_suite(test_loader)):
        test_class = type(next(iter(class_suite)))
        if f"{test_class.__module__}.{test_class.__qualname__}" not in excluded:
            suite.addTest(class_suite)

    return suite


# Registry of named test-suite factories keyed by the ``--suite`` value that
# selects them. This is the single source of truth for the runner's suite
# choices: ``unittest_parallel`` derives its accepted ``--suite`` values from
# these keys, so a choice cannot be offered without a factory behind it. The
# "autodetect" special mode is intentionally absent; it discovers tests
# dynamically from a file pattern rather than resolving a fixed factory here.
SUITE_FACTORIES = {
    "default": default_suite,
    "debug": debug_suite,
    "llvm-cuda": llvm_cuda_suite,
}
