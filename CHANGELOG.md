# Changelog

<!-- towncrier release notes start -->

## [1.20.1] - 2026-12-11

### Fixed

- Fix `wp.launch()` raising a `wp.WarpDeterminismError` that reports an internal Warp error when a deterministic CUDA
  kernel reads an array field from an element of a struct array, such as `items[i].values`. Kernels that also perform
  deterministic atomic updates in their forward pass still raise this error
  ([GH-2537](https://github.com/NVIDIA/warp/issues/2537)).

## [1.20.0] - 2026-11-30

### Added

- **Experimental**: Add `wp.JetSpace()` and `wp.JetSpace2()` to compute local derivatives in one forward pass through a
  generic `@wp.func`. First-order jets carry first derivatives, and second-order jets also carry dense Hessians. Use
  `wp.value()` to branch on scalar values in functions that accept both jets and plain floats.
  `warp/examples/optim/example_quat_shape_align.py` uses quaternion jets to compute rotation gradients and Hessians
  while matching a query molecule against many candidates in parallel. See the
  [forward-mode jets guide](https://nvidia.github.io/warp/v1.20/user_guide/forward_mode_jets.html)
  ([GH-1813](https://github.com/NVIDIA/warp/issues/1813)).
- **Experimental**: Add `warp.experimental.cutile.export_func()` so cuTile Python kernels can call user-defined
  `@wp.func` functions. The neural signed-distance example uses Warp mesh queries and cuTile matrix multiplies in the
  same kernel. The bridge is forward-only and requires cuTile Python 1.8.1 or later and `tileiras` from CUDA Toolkit
  13.5, both available through `pip install "warp-lang[cutile]"`. See the
  [cuTile Python interoperability guide](https://nvidia.github.io/warp/v1.20/user_guide/interoperability/cutile.html)
  ([GH-2346](https://github.com/NVIDIA/warp/issues/2346)).
- Add `warp.optim.linear.KrylovSolve` to prepare a linear solver once and reuse its workspace across calls. Each call
  solves the same system for one or several independent right-hand sides using CG, CR, BiCGSTAB, or GMRES. The solver
  accepts an initial guess, keeps optional diagnostics on the device, and supports CUDA graph replay after warm-up.
  Sparse solves can use mixed precision and recompute residuals in the original precision.
  `warp.optim.linear.MultiRHSOperator` applies one operator to several right-hand sides. See
  [Prepared Krylov solves](https://nvidia.github.io/warp/v1.20/domain_modules/sparse.html#prepared-krylov-solves)
  ([GH-2205](https://github.com/NVIDIA/warp/issues/2205)).
- Add `warp.fem.make_conforming_basis_space()` to keep fields continuous across refinement levels on adaptive grids.
  `warp.fem.make_constrained_basis_space()` applies a custom sparse prolongation matrix or one built by
  `warp.fem.hanging_node_prolongation()` or `warp.fem.periodic_prolongation()`. The periodic homogenization example
  combines adaptive refinement and periodicity to compute a composite material's effective conductivity. See the
  [FEM toolkit guide](https://nvidia.github.io/warp/v1.20/domain_modules/fem.html#adaptivity)
  ([GH-2117](https://github.com/NVIDIA/warp/issues/2117)).
- Add `wp.Tape` support for `warp.sparse.bsr_mv()` and `warp.sparse.bsr_mm()`. Gradients flow to the stored values of
  the input matrices and to the input vector `x` in `bsr_mv()`. For batched `bsr_mv()`, use `algorithm="auto"` or
  `"loop"`. For `bsr_mm()`, gradients for the input matrices work with all `topology` policies. Keep the output `z`
  separate from both operands. With nonzero `beta`, gradients also flow to the values that `y` in `bsr_mv()` or `z` in
  `bsr_mm()` held before the call. In that case, setting `z.values.retain_grad = True` requires `topology="masked"`
  ([GH-2286](https://github.com/NVIDIA/warp/issues/2286), [GH-2287](https://github.com/NVIDIA/warp/issues/2287)).
- Support batched matrix-vector products in `warp.sparse.bsr_mv()`. Pass a contiguous 2-D array with one vector per row
  to multiply one sparse matrix by several vectors in a single call. The `algorithm` argument selects how to batch the
  work. On CUDA, `algorithm="columns"` transposes the vector batch internally so several vectors can share each matrix
  row read. This strategy requires square matrix blocks ([GH-2204](https://github.com/NVIDIA/warp/issues/2204)).
- Add `wp.tile_lu()` for LU factorization with partial pivoting of square `float32` and `float64` tiles.
  `lu, pivots, info = wp.tile_lu(A)` returns the packed `L` and `U` factors, the row-swap indices, and a status that
  reports an exactly zero pivot. The packed factors support automatic differentiation
  ([GH-2237](https://github.com/NVIDIA/warp/issues/2237)).
- Add `wp.tile_ldlt()` to factor symmetric matrices on CPU and CUDA using square `wp.float32` or `wp.float64` tiles. It
  supports indefinite matrices and returns packed factors that can be differentiated. The result also includes pivot
  indices and a status value identifying the first exactly zero pivot
  ([GH-2238](https://github.com/NVIDIA/warp/issues/2238)).
- Add the opt-in `__warp_function__` hook for array subclasses and wrappers to handle supported Python calls. For
  example, a subclass can log calls to `wp.clone()` and `wp.copy()` before running the usual Warp operation. A hook can
  also return its own result. Set `wp.config.enable_array_function_overrides = True` at startup. See the
  [array overrides guide](https://nvidia.github.io/warp/v1.20/user_guide/interoperability/array_function_overrides.html)
  ([GH-1834](https://github.com/NVIDIA/warp/issues/1834)).
- Add `warp.geometry.oriented_bounding_box()` and `warp.geometry.oriented_bounding_boxes()` to fit approximate oriented
  bounding boxes on the device for one point set or many point sets packed into one array. Pass a
  `warp.geometry.OBBMeasureType` as `measure_type` to choose whether to minimize volume, surface area, or mean width.
  Both functions support CUDA graph capture ([GH-1950](https://github.com/NVIDIA/warp/issues/1950)).
- Add intersection tests at Python and kernel scope with `warp.geometry.intersect_aabb_aabb()`,
  `warp.geometry.intersect_seg_aabb()`, `warp.geometry.intersect_tri_aabb()`, `warp.geometry.intersect_tri_tri()`, and
  `warp.geometry.intersect_seg_tri()`. They accept `wp.vec3` or `wp.vec3d` and count touching as an intersection. Tests
  between two triangles or between a segment and a triangle also detect overlap in the same plane
  ([GH-2150](https://github.com/NVIDIA/warp/issues/2150)).
- Add `warp.geometry.intersect_tri_tri_self()` to detect intersections between mesh triangles beyond a shared vertex or
  edge, identified by vertex IDs. Duplicate faces are reported as intersecting
  ([GH-2150](https://github.com/NVIDIA/warp/issues/2150)).
- Add `warp.geometry.super_fibonacci()`, which can be called from kernels to sample rotations near-uniformly
  ([GH-1950](https://github.com/NVIDIA/warp/issues/1950)).
- Apply fixed boundary conditions in place with `projector_structure="block_diagonal"` in
  `warp.fem.project_system_matrix()` and `warp.fem.project_linear_system()`. The option preserves the system matrix's
  sparsity pattern and works during CUDA graph capture. Use it with block-diagonal projectors, such as those built with
  `warp.fem.integrate(..., assembly="nodal")`. Use the default `"general"` if the projector has off-diagonal blocks or
  if any constrained row of the system matrix lacks a stored diagonal block
  ([GH-2118](https://github.com/NVIDIA/warp/issues/2118)).
- Add `temp_storage` to `wp.utils.array_scan()` for reusing a buffer across CUDA scans on one stream. Use
  `wp.utils.array_scan_temp_storage_size()` to size it. A preallocated buffer lets scans run inside `wp.capture_if()`
  and `wp.capture_while()` and in CUDA graph captures started outside Warp. Keep the buffer alive while a graph that
  captured it can still run. `wp.capture_load()` provides its own scan storage for saved CUDA graphs
  ([GH-2247](https://github.com/NVIDIA/warp/issues/2247)).
- Allow a previously captured CPU `wp.Graph` as a `wp.capture_if()` branch or a `wp.capture_while()` loop body. A graph
  passed this way must contain no conditionals of its own. Use Python functions for branches and loop bodies if you need
  nested conditionals or want to save the enclosing graph with `wp.capture_save()`
  ([GH-2197](https://github.com/NVIDIA/warp/issues/2197)).
- Support capturing `wp.array.fill_()` and `wp.array.zero_()` on strided views and `wp.indexedarray` in CPU graphs and
  in CUDA graphs captured with `apic=True`. Strides must be nonnegative, and indexed fills use the current indices each
  time the graph runs ([GH-2196](https://github.com/NVIDIA/warp/issues/2196)).
- Support registering C++ functions that update arguments in place or supply their own derivatives through
  `warp.experimental.build.add_builtin()`. Pass `adjoint_uses_forward_output=True` to give a C++ derivative the
  function's recomputed result during the backward pass. For C++ calls that change state, add-ons can define a custom
  Warp gradient and a replay function to avoid repeating those changes during the backward pass
  ([GH-2056](https://github.com/NVIDIA/warp/issues/2056)).
- Add a `wp.empty()` kernel built-in that creates an uninitialized fixed-size array. Use it instead of `wp.zeros()` when
  every element is written before it is read ([GH-1073](https://github.com/NVIDIA/warp/issues/1073)).
- Support CPU devices in `warp.fem.Nanogrid.from_environment_voxels()` and
  `warp.fem.AdaptiveNanogrid.from_environment_voxels()` ([GH-2198](https://github.com/NVIDIA/warp/issues/2198)).
- Add `zero_opposite` to `wp.tile_cholesky_inplace()` to skip clearing the unused triangle when subsequent operations
  only read the factor. For example, with `fill_mode="lower"` and `zero_opposite=False`, the upper triangle keeps its
  original values ([GH-2246](https://github.com/NVIDIA/warp/issues/2246)).
- Add `wp.get_libmathdx_version()` to query the bundled libmathdx version as a `(major, minor, patch)` integer tuple, or
  `None` when unavailable ([GH-2259](https://github.com/NVIDIA/warp/issues/2259)).

### Removed

- Remove Python 3.10 support. Warp now requires Python 3.11 or newer. Upgrade Python to continue receiving Warp updates,
  or use Warp 1.19 or earlier if migration is not yet possible ([GH-2128](https://github.com/NVIDIA/warp/issues/2128)).
- Remove the deprecated per-environment sequence form of `warp.fem.Nanogrid.from_environment_voxels()` and
  `warp.fem.AdaptiveNanogrid.from_environment_voxels()`, including the `cell_ijks` keyword. Pass one `points` array for
  all environments, one environment ID per point in `point_envs`, and the total `env_count`. For `AdaptiveNanogrid`,
  pass one refinement level per point in `cell_levels` ([GH-1606](https://github.com/NVIDIA/warp/issues/1606)).
- Remove the deprecated `warp.sparse.BsrMatrix.copy_nnz_async()` method. Call `warp.sparse.BsrMatrix.nnz_sync()` to read
  the exact host-side block count, and `warp.sparse.BsrMatrix.notify_nnz_changed()` after modifying sparse storage
  metadata directly ([GH-987](https://github.com/NVIDIA/warp/issues/987)).

### Deprecated

- Deprecate the `use_cuda_graph` argument of the `warp.optim.linear` solvers and solver states in favor of `use_graph`,
  which takes the same values and position. `use_cuda_graph` is scheduled for removal in Warp 1.24
  ([GH-2264](https://github.com/NVIDIA/warp/issues/2264)).
- Deprecate `warp.build_experimental` in favor of the new `warp.experimental.build` module; import it with
  `import warp.experimental.build` and call `warp.experimental.build.add_builtin()` and
  `warp.experimental.build.add_native_type()`. `warp.build_experimental` will be removed in Warp 1.24. New experimental
  modules will live under `warp.experimental` ([GH-2347](https://github.com/NVIDIA/warp/issues/2347)).

### Changed

- **Breaking:** Raise `NotImplementedError` during CPU graph capture when constructing a CPU-backed `wp.Mesh` or
  `wp.Bvh`, or allocating a non-rebuildable CPU volume with `wp.Volume.allocate_by_tiles()` or
  `wp.Volume.allocate_by_voxels()`. Earlier versions built these objects immediately during capture and skipped the
  build on graph replay. Move the affected calls before `wp.capture_begin()`. To allocate a volume during capture, pass
  `rebuildable=True` so its topology is built on replay ([GH-2202](https://github.com/NVIDIA/warp/issues/2202)).
- **Breaking:** Change how NumPy reads Warp vectors, matrices, quaternions, and transforms with `wp.float16` or
  `wp.bfloat16` components on Python 3.12 and later. `np.asarray()` now returns the numeric values as `np.float16` and
  `np.float32`, respectively. Previously, NumPy read the raw component encodings as integers. `bytes()` and
  `memoryview()` on the affected `wp.bfloat16` objects now raise `BufferError`
  ([GH-2104](https://github.com/NVIDIA/warp/issues/2104)).
- **Breaking:** Switch the `examples` and `benchmark` extras on Linux Arm64 to `usd-core>=26.11`. Version 26.11 ships
  wheels for CPython 3.11 through 3.14. If `usd-exchange` is installed, run `pip uninstall usd-exchange` before
  upgrading Warp, because both packages install files into `pxr`.
- Match CUDA's `block_dim=256` default on CPU when experimental CPU blocks are enabled through
  `wp.config.enable_cpu_blocks` and `block_dim` is omitted or non-positive. With CPU blocks enabled, pass `block_dim=1`
  explicitly for kernels that expect one logical thread per block
  ([GH-2349](https://github.com/NVIDIA/warp/issues/2349)).
- Allow CPU graph capture in `warp.optim.linear` solvers with `use_graph=True`. The default, `use_graph=None`, enables
  graph capture on CUDA only. Pass `use_graph=False` if a custom `warp.optim.linear.LinearOperator` performs host-side
  work ([GH-2242](https://github.com/NVIDIA/warp/issues/2242)).
- Stop `warp.optim.linear.cg()`, `cr()`, `bicgstab()` and `gmres()` at convergence on CPU when `check_every=0`, instead
  of always running `maxiter` iterations, and report the iterations actually performed
  ([GH-2222](https://github.com/NVIDIA/warp/issues/2222)).
- Speed up the `warp.optim.linear` solvers on CPU, and improve the `float32` accuracy of batched CPU solves
  ([GH-2242](https://github.com/NVIDIA/warp/issues/2242)).
- Update the saved API Capture (APIC) graph format (`.wrp`) to version 20 so loaded graphs can replay strided and
  indexed array fills and sparse matrix compression. As before, load a saved graph only with the Warp version that saved
  it, and recapture graphs saved by earlier versions.
- Speed up CUDA reads and writes for aligned arrays of types such as `wp.vec4` and `wp.quat`. This applies to loads of
  16-byte elements with 4-byte components and to stores of elements that are at least 16 bytes, such as `wp.mat44` and
  `wp.spatial_vector`. Both the array address and its strides must be aligned, which can exclude some PyTorch views. Set
  `wp.config.enable_wide_array_access = False` to opt out ([GH-712](https://github.com/NVIDIA/warp/issues/712)).
- Speed up CPU kernels by avoiding repeated reads of array shapes and strides. For simple operations on contiguous
  arrays, the compiler can also process several elements at once
  ([GH-2177](https://github.com/NVIDIA/warp/issues/2177)).
- Speed up kernel module compilation by compiling the volume, mesh, BVH, and noise built-ins only in modules that use
  them ([GH-2154](https://github.com/NVIDIA/warp/issues/2154)).
- Enable MathDx support in the experimental Windows on Arm wheels for CUDA tile matrix multiplication, Cholesky
  factorization, triangular solves, and FFTs.
- Reduce `wp.array()` construction overhead for short lists, tuples, and contiguous NumPy arrays. Short lists were up to
  about 2× faster in CPU benchmarks. Lists and tuples of Warp vectors, matrices, quaternions, and transforms also use a
  faster conversion path ([GH-2104](https://github.com/NVIDIA/warp/issues/2104)).
- Speed up building NanoVDB volumes on the CPU with `wp.Volume.allocate()`, `wp.Volume.allocate_by_tiles()`,
  `wp.Volume.allocate_by_voxels()`, and `wp.Volume.rebuild()`, and with them `warp.fem.Nanogrid` and
  `warp.fem.AdaptiveNanogrid` geometries ([GH-2275](https://github.com/NVIDIA/warp/issues/2275)).
- Reduce stack use and initialization time for fixed-size arrays created with `wp.zeros()` in CUDA kernels. Warp
  zero-fills these arrays in place and skips redundant initialization for vector, matrix, quaternion, transform, and
  struct elements ([GH-1073](https://github.com/NVIDIA/warp/issues/1073),
  [GH-2214](https://github.com/NVIDIA/warp/issues/2214)).
- Improve CPU performance of shared tile loads, including tile matrix multiplication
  ([GH-2268](https://github.com/NVIDIA/warp/issues/2268)).
- Improve native CUDA `wp.tile_cholesky()` and `wp.tile_cholesky_inplace()` performance for FP64 tiles when blocks have
  more threads than rows and span multiple warps ([GH-2239](https://github.com/NVIDIA/warp/issues/2239)).
- Stop reserving static shared memory for the tile allocator in CUDA kernels that allocate no shared tiles. These
  kernels previously reserved four bytes per block thread, or 1 KiB at the default `block_dim` of 256
  ([GH-2318](https://github.com/NVIDIA/warp/issues/2318)).
- Reduce temporary memory use when rebuilding FEM node-to-cell maps on `warp.fem.Cells` domains with bases whose nodes
  belong to a single cell, such as evaluation-point bases ([GH-2266](https://github.com/NVIDIA/warp/issues/2266)).
- Speed up `array.fill_()` and `array.zero_()` on strided views and on `wp.indexedarray` on the CPU, including their
  replays in CPU graph captures, by writing 1-, 2-, 4-, and 8-byte values with one store per element
  ([GH-2196](https://github.com/NVIDIA/warp/issues/2196)).
- Reduce Python work during kernel code generation when matching positional calls to Warp built-ins with no default
  parameters ([GH-2186](https://github.com/NVIDIA/warp/issues/2186)).
- Reduce Python overhead when declaring Warp kernels and functions that repeatedly reference the same names or
  attributes or call user-defined helpers that take no functions as arguments
  ([GH-2187](https://github.com/NVIDIA/warp/issues/2187)).

### Fixed

- Fix `wp.tile_mesh_query_aabb()` and `wp.tile_bvh_query_aabb()`/`wp.tile_bvh_query_ray()` faulting with illegal memory
  accesses, hanging, or silently missing results on CUDA when a query overlaps a large part of a dense mesh or BVH, most
  often with `bvh_constructor="cubql"` ([GH-2181](https://github.com/NVIDIA/warp/issues/2181)).
- Fix kernels requesting too little shared memory on CUDA, which could cause illegal memory accesses, when a tile
  returned by a user function is passed to an operation that requires shared storage, such as `wp.tile_broadcast()`
  ([GH-2294](https://github.com/NVIDIA/warp/issues/2294)).
- Fix a CUDA performance regression in texture sampling that increased register usage in kernels sampling `float32`
  textures, most noticeably on Blackwell GPUs with compute capability 12.0
  ([GH-2258](https://github.com/NVIDIA/warp/issues/2258)).
- Fix incorrect reverse-mode gradients when a kernel reads an array element and then reads the array's `shape` or `ptr`,
  such as reading `x[i]` before `x.shape`. During the backward pass, negative indices could write outside the gradient
  buffer, and reading `ptr` could cause Warp to ignore the gradient buffer in `adj_inputs`
  ([GH-2388](https://github.com/NVIDIA/warp/issues/2388)).
- Fix incorrect `if`/`else` results when a loop inside one branch reassigns the variable used as the condition
  ([GH-2156](https://github.com/NVIDIA/warp/issues/2156)).
- Fix `wp.tile_matmul()` returning incorrect results when a kernel reads the output tile, for example with
  `wp.tile_astype()` or indexing, and then computes another product into the same tile, such as in a loop
  ([GH-2299](https://github.com/NVIDIA/warp/issues/2299)).
- Fix incorrect GPU gradients for `wp.tile_matmul()`, `wp.tile_fft()`, and `wp.tile_ifft()`. The fix applies when a
  kernel enables the backward pass in a module with `enable_backward=False` or when `wp.grad()` requests a gradient in
  such a module. Tile operations now honor the kernel's `enable_backward` setting, including `wp.tile_cholesky()` and
  `wp.tile_lower_solve()`. On CUDA, `wp.tile_matmul()` now accepts `wp.bfloat16` input tiles in kernels with
  `enable_backward=False` ([GH-1717](https://github.com/NVIDIA/warp/issues/1717)).
- Fix `wp.tile_bvh_query_aabb()`, `wp.tile_bvh_query_ray()`, and `wp.tile_mesh_query_aabb()` silently missing results on
  CUDA when the kernel is launched with a `block_dim` that is not a power of two
  ([GH-1746](https://github.com/NVIDIA/warp/issues/1746)).
- Fix the `Symbol name with unsupported characters` link error in Linux CUDA debug builds that use MathDx-backed tile
  operations and target architectures older than `sm_100`. Warp retries the failing link without optimization. The retry
  can take several minutes for large modules ([GH-2249](https://github.com/NVIDIA/warp/issues/2249)).
- Fix CPU texture construction and copies with vector-dtype Warp arrays
  ([GH-2195](https://github.com/NVIDIA/warp/issues/2195)).
- Fix a CUDA kernel performance regression affecting divergent `if`/`else` branches inside dynamic loops
  ([GH-2095](https://github.com/NVIDIA/warp/issues/2095)).
- Fix `wp.float64()`, `wp.int64()` and `wp.uint64()` of a named constant or an unrolled `range()` index retyping that
  constant for every later use, which made expressions such as `BINS - 1` fail with "Input types must be the same" or
  produce ambiguous `wp::mul()` overloads in the generated CUDA code
  ([GH-2351](https://github.com/NVIDIA/warp/issues/2351)).
- Fix kernels and functions failing to compile when a `@wp.struct` is used only as the dtype of a `wp.indexedarray`
  argument ([GH-2148](https://github.com/NVIDIA/warp/issues/2148)).
- Remove the trailing NUL byte from PTX files written by `wp.compile_aot_module()`, the kernel cache, and the source
  fallback in `wp.capture_load()`. `ptxas` can now assemble these files and `grep` reads them as text. If you pass the
  file contents directly to `cuModuleLoadData()`, append a NUL byte to the buffer first
  ([GH-2253](https://github.com/NVIDIA/warp/issues/2253)).
- Fix incorrect values when `wp.array()` or `wp.array.assign()` reads a Python list or tuple of Warp vectors, matrices,
  quaternions, or transforms with `wp.float16` or `wp.bfloat16` components. When `dtype` is omitted, `wp.array()` now
  infers `wp.float16` for float16 inputs and `wp.float32` for bfloat16 inputs
  ([GH-2104](https://github.com/NVIDIA/warp/issues/2104)).
- Fix incorrect results from `wp.utils.array_sum()` and `wp.utils.array_inner()` when reducing a strided view with
  `axis=None`. Both functions now raise `RuntimeError` when the requested count exceeds the input size or the length of
  the selected axis ([GH-2108](https://github.com/NVIDIA/warp/issues/2108)).
- Fix CUDA scans, sums, inner products, radix sorts, segmented sorts, and run-length encoding in `wp.utils` running on
  the wrong device when another device is current. These operations now run on the arrays' device and are recorded only
  by captures on that device ([GH-2262](https://github.com/NVIDIA/warp/issues/2262)).
- Fix premature release of temporary buffers that Warp allocates on non-blocking CUDA streams such as PyTorch streams
  borrowed with `wp.stream_from_torch()`. On devices with CUDA memory pool support, the race affected scans, reductions,
  sorting, run-length encoding, sparse matrix and volume operations, and construction of `wp.Bvh`, `wp.Mesh`, and
  `wp.HashGrid` ([GH-2094](https://github.com/NVIDIA/warp/issues/2094)).
- Fix CUDA errors in the `WARP_STAGED` and `WARP_STAGED_EX` graph modes of `wp.jax_callable()` when a single process
  runs the callable on multiple GPUs, such as with `jax.shard_map` or `jax.pmap`. Each GPU now captures and replays its
  own graph ([GH-2164](https://github.com/NVIDIA/warp/issues/2164)).
- Fix incorrect CPU gradients in `wp.jax_kernel(..., enable_backward=True)` when `warp.config.enable_cpu_blocks` changes
  between forward and adjoint calls. Both calls now use the CPU block configuration captured at wrapper construction
  ([GH-2349](https://github.com/NVIDIA/warp/issues/2349)).
- Fix CUDA graph capture with `apic=True` recording `array.zero_()`, `array.fill_()`, and `wp.copy()` calls made on
  another device during the capture. These calls ran on their own device, but the capture also recorded them, so
  `wp.capture_save()` could fail and a loaded graph replayed them
  ([GH-2196](https://github.com/NVIDIA/warp/issues/2196)).
- Fix incorrect results on CUDA 12.x drivers (older than R580 on desktop) for the first launch of a captured CUDA graph
  that starts with a memset, such as `array.zero_()`, while earlier work on the stream is still running. The default
  PyPI wheels require CUDA 13 and are unaffected ([GH-2096](https://github.com/NVIDIA/warp/issues/2096)).
- Fix stale mesh and volume data when replaying CPU graphs. Each launch now reruns `wp.Mesh.refit()`, assignments to
  `wp.Mesh.points` or `wp.Mesh.velocities`, `wp.Volume.rebuild()`, `wp.Volume.get_tiles()`, `wp.Volume.get_voxels()`,
  and rebuilds from `wp.Volume.allocate_by_tiles()` or `wp.Volume.allocate_by_voxels()` with `rebuildable=True`. Graphs
  that contain these operations cannot be saved with `wp.capture_save()`
  ([GH-2202](https://github.com/NVIDIA/warp/issues/2202)).
- Raise `RuntimeError` when `wp.capture_launch()` is called on a CPU graph during a CPU graph capture, instead of
  producing an outer graph that silently skips the inner graph's kernel launches
  ([GH-2194](https://github.com/NVIDIA/warp/issues/2194)).
- Raise a clear `RuntimeError` from `wp.capture_debug_dot_print()` on CPU graphs, instead of an unrelated CUDA error,
  and support CUDA graphs loaded with `wp.capture_load()` or `wp.capture_load_from_bytes()` before their first launch
  ([GH-2273](https://github.com/NVIDIA/warp/issues/2273)).
- Fix incorrect CPU results from `warp.sparse.bsr_mm()` and `warp.sparse.bsr_mv(..., transpose=False)` when
  `tile_size > 1` and CPU blocks are disabled. These calls now raise `ValueError`. Pass `tile_size=0` for automatic
  selection or set `wp.config.enable_cpu_blocks = True` to use larger tiles
  ([GH-2172](https://github.com/NVIDIA/warp/issues/2172)).
- Fix `warp.sparse.bsr_compress()` during CPU graph capture and replay, including use by `warp.fem.integrate()` and
  `warp.fem.interpolate()` with `bsr_options["construction"]` set to `"row_compress"` or `"auto"`. `wp.capture_save()`
  now preserves compression in CPU and CUDA graphs ([GH-2272](https://github.com/NVIDIA/warp/issues/2272)).
- Raise `RuntimeError` when calling a linear solver with `check_every > 0` during CPU or CUDA graph capture. CPU graphs
  captured with these checks could replay without running any solver iterations. Set `check_every=0` to capture the
  solve ([GH-2199](https://github.com/NVIDIA/warp/issues/2199)).
- Fix inflated integrals over `warp.fem.Sides` and `warp.fem.BoundarySides` on `warp.fem.AdaptiveNanogrid` at interfaces
  where adjacent cells differ by more than one refinement level and along boundaries next to missing cells
  ([GH-2117](https://github.com/NVIDIA/warp/issues/2117)).
- Fix `warp.fem.PicQuadrature` compilation failures when locating particles on `warp.fem.Grid2D` and `warp.fem.Grid3D`
  with `scalar_type=wp.float64`, including filtered partitions and multiple environments
  ([GH-2232](https://github.com/NVIDIA/warp/issues/2232)).
- Fix `wp.svd2()` results and gradients for scaled rotations and reflections, rank-deficient matrices, and inputs with
  very small or large magnitudes. The decomposition and its gradient now use `wp.float32` arithmetic for `wp.float16`
  and `wp.bfloat16` inputs ([GH-1734](https://github.com/NVIDIA/warp/issues/1734)).
- Fix compilation of gradients through casts between matrices of different scalar types, such as `wp.mat22f(m)` for a
  float16 matrix `m`.
- Fix `wp.float16` results and gradients for `wp.length()` and `wp.normalize()` on vectors and quaternions. Warp now
  squares components in `wp.float32` to avoid overflow or underflow in intermediate calculations. The wider arithmetic
  also fixes `wp.atan()` gradients for large inputs and `wp.atan2()` gradients for both small and large inputs
  ([GH-2244](https://github.com/NVIDIA/warp/issues/2244), [GH-2330](https://github.com/NVIDIA/warp/issues/2330),
  [GH-2332](https://github.com/NVIDIA/warp/issues/2332)).
- Improve CPU accuracy of `wp.erfinv()` near zero and `+1` and of `wp.erfcinv()` for small positive arguments. Both
  functions now handle subnormal inputs, and `wp.erfinv()` preserves negative zero
  ([GH-2201](https://github.com/NVIDIA/warp/issues/2201)).
- Fix `wp.isnan()`, `wp.isinf()`, `wp.isfinite()`, and `wp.unot()` raising `AttributeError` when called from Python
  instead of returning a `bool` ([GH-2145](https://github.com/NVIDIA/warp/issues/2145)).
- Fix `wp.atomic_cas()` on CPU comparing `float32` and `float64` values numerically where CUDA compares them bitwise. A
  stored `0.0` matched a compare value of `-0.0`, and a compare-and-swap loop over a stored NaN never succeeded
  ([GH-2236](https://github.com/NVIDIA/warp/issues/2236)).
- Fix `wp.atomic_min()` and `wp.atomic_max()` on `wp.uint32`, `wp.int64` and `wp.uint64` arrays failing to compile with
  `wp.config.llvm_cuda` enabled, which also broke `wp.geometry.delaunay_edge_flip()` and the swept-volume functions
  ([GH-2309](https://github.com/NVIDIA/warp/issues/2309)).
- Reject ambiguous overloads in `warp.experimental.build.add_builtin()` and automatic backward replay of C++ functions
  with mutable reference arguments. Warp now honors custom gradients and replay functions across calls and control flow.
  Functions that take native C++ values can also compute gradients for their Warp inputs
  ([GH-2056](https://github.com/NVIDIA/warp/issues/2056)).
- Honor replay snippets for `wp.func_native` functions with return values and custom `wp.func_replay` functions for
  `wp.func` calls with multiple return values. Previously, these calls repeated the original forward implementation
  during backward replay instead ([GH-2056](https://github.com/NVIDIA/warp/issues/2056)).
- Fix spurious `wp.Tape.backward()` warnings about kernels configured with `enable_backward=False` when all of their
  array arguments hold integers or booleans, such as the kernels that build matrix structure in `warp.sparse` operations
  and sparse-output `warp.fem.integrate()` and `warp.fem.interpolate()` calls.
- Fix `DeprecationWarning` messages emitted by `warp.init()` on Python 3.14 and later
  ([GH-2295](https://github.com/NVIDIA/warp/issues/2295)).

### Documentation

- Clarify DLPack storage lifetime, external writes to imported buffers, CUDA stream ordering, and vector and matrix
  layouts ([GH-1859](https://github.com/NVIDIA/warp/issues/1859)).
- Recommend `wp.handle` for object IDs and use it for mesh IDs in the ray casting, mesh collision, mesh intersection,
  and mesh sampling examples. The
  [Object Handles guide](https://nvidia.github.io/warp/v1.20/user_guide/runtime.html#object-handles) covers handle
  arrays, resource lifetimes, interoperability, and limits for API Capture (APIC) and tile operations
  ([GH-2134](https://github.com/NVIDIA/warp/issues/2134)).
- Add `warp/examples/geometry/example_mesh_intersect_hash.py`, which shows how to find intersecting triangle pairs
  between two meshes by using `wp.HashGrid` to narrow down the pairs to test. Pass `--segments` to test edges from one
  mesh against triangles from the other ([GH-2150](https://github.com/NVIDIA/warp/issues/2150)).
- Show constructor arguments for classes such as `warp.Mesh` and descriptions for type aliases such as `warp.fem.Coords`
  in the API reference. Hide Python's `int` methods on `warp.fem` index aliases and generic signatures on enums and
  protocols ([GH-2372](https://github.com/NVIDIA/warp/issues/2372)).
- Correct the limitations guide's descriptions of Python variable scope, `IntFlag` inversion, complex scalar types, and
  gradient pointers in struct array descriptors.
- Document that CPU compilation currently ignores the `fast_math` module option.

## [1.19.0] - 2026-11-02

### Added

- Add reusable BSR mappings with `warp.sparse.BsrTripletMap`,
  `warp.sparse.bsr_set_from_triplets(..., build_mapping=True)`, and `warp.sparse.bsr_set_from_mapped_values()` to update
  matrix values without rebuilding sparsity. Add `mapped` and `mapped_atomic` construction policies to
  `warp.fem.integrate()` for repeated assembly with fixed topology and CUDA graph replay. The `mapped` policy
  accumulates without atomics; `mapped_atomic` avoids temporary triplet-value buffers but has nondeterministic
  floating-point accumulation order ([GH-1923](https://github.com/NVIDIA/warp/issues/1923)).
- Add `warp.optim.linear.FSAI`, an adaptive factorized sparse approximate inverse preconditioner for symmetric
  positive-definite `warp.sparse.BsrMatrix` inputs with `wp.float16`, `wp.float32`, or `wp.float64` entries. Store
  nonzero entries on both sides of the diagonal; FSAI does not infer one half from the other. Use
  `warp.optim.linear.preconditioner(A, "fsai")` for default options. For matrices using compact BSR storage, construct
  the preconditioner with `reuse_pattern=True` to recompute its factors through `warp.optim.linear.FSAI.update()` after
  matrix values change. After warm-up, these updates can be captured in CUDA graphs
  ([GH-2039](https://github.com/NVIDIA/warp/issues/2039)).
- Add block-Jacobi preconditioning for square `warp.sparse.BsrMatrix` inputs with square blocks through
  `warp.optim.linear.preconditioner(A, ptype)`, with `ptype` set to `"block_jacobi_direct"`,
  `"block_jacobi_sequential"`, or `"block_jacobi_tile"`. These preconditioners account for coupling within each diagonal
  block, which can improve convergence over scalar Jacobi. The sequential and tile variants require symmetric
  positive-definite diagonal blocks ([GH-1891](https://github.com/NVIDIA/warp/issues/1891)).
- Add `warp.geometry.IsoSurfaceNets` for extracting triangle or quad meshes from dense 3-D scalar fields through the
  `warp.geometry.IsoSurfaceBase` interface. The `warp/examples/geometry/example_isosurface.py` example now accepts
  `--method` and `--topology` options to select the extractor and face type
  ([GH-1614](https://github.com/NVIDIA/warp/issues/1614)).
- **Experimental**: Add adjoints for `wp.texture_sample()`. Sampling coordinates and mipmap level of detail are
  differentiable with their corresponding linear filtering modes. Texture data remains non-differentiable
  ([GH-1301](https://github.com/NVIDIA/warp/issues/1301)).
- **Experimental**: Publish Windows on Arm wheels on PyPI for releases and release candidates. The wheels support CPU
  execution and CUDA acceleration but are built without MathDx. Nightly builds do not include them.
- Accept initialized instances of `warp.array`, `warp.indexedarray`, `warp.fabricarray`, and `warp.indexedfabricarray`
  subclasses wherever their parent array type is accepted, including kernel arguments, function overloads, `wp.map()`
  inputs and explicit outputs, and struct fields. Kernel specializations depend on the parent array type, dtype, and
  dimensionality; type inference does not call subclass constructors. Python metadata is unavailable inside kernels, and
  new results are not guaranteed to preserve the subclass or its metadata
  ([GH-1723](https://github.com/NVIDIA/warp/issues/1723)).
- Add `wp.bit_count()` to count set bits in signed and unsigned scalar integers of 8, 16, 32, or 64 bits, returning
  `wp.int32`. Signed inputs count their fixed-width two's-complement bit pattern, including the sign bit
  ([GH-2071](https://github.com/NVIDIA/warp/issues/2071)).
- **Experimental**: Add `wp.capture_load_from_bytes()` to load a graph saved with `wp.capture_save()` from in-memory
  bytes instead of files, along with `wp_apic_load_graph_from_bytes()` for standalone C++ replay and
  `wp_load_obj_from_bytes()` for loading CPU kernel objects from memory
  ([GH-1724](https://github.com/NVIDIA/warp/issues/1724)).
- **Experimental**: Support initializing `wp.handle` arrays from Python sequences or NumPy arrays with
  `wp.array(data, dtype=wp.handle)` ([GH-2114](https://github.com/NVIDIA/warp/issues/2114)).
- **Experimental**: Allow saved CUDA API Capture (APIC) graphs to replay on another supported GPU with
  `wp.capture_save(..., source_fallback=True)`. This option packages generated source alongside the binaries. When
  compatible binaries are unavailable, `wp.capture_load()` or the standalone C++ function `wp_apic_load_graph_ex()`
  recompiles that source and caches the result in the companion `_modules` directory. Default saves remain binary-only.
  Source fallback requires the exact Warp version used to save the graph and unchanged generated source. Unsupported
  configurations include `strip_hash=True`, caller-provided CUDA includes, LLVM-CUDA, and LTO-IR or fatbin link inputs
  such as MathDx operations ([GH-1837](https://github.com/NVIDIA/warp/issues/1837)).
- Add `precision="tf32"` to `wp.tile_matmul()` for `wp.float32` tiles. This uses TensorFloat-32 (TF32) input precision
  while keeping accumulation and storage in `wp.float32`. Warp uses TF32 through cuBLASDx matrix multiplication on CUDA
  compile targets with compute capability 8.0 or higher. Other paths use `wp.float32` and log a compilation warning. The
  current implementation may offer no speedup because Warp does not yet use cuBLASDx's recommended memory layouts and
  register accumulation. Accuracy and Tensor Core use depend on the workload and tile configuration
  ([GH-937](https://github.com/NVIDIA/warp/issues/937)).
- Reduce allocation and conversion overhead by avoiding unintended NumPy object arrays when Warp scalar types are used
  as dtypes. On NumPy 2.4 and later, `np.zeros(10, dtype=wp.float32)` now creates an array with dtype `np.float32`.
  `wp.bfloat16` is excluded; callers on older NumPy versions can use `wp.dtype_to_numpy()`
  ([GH-2038](https://github.com/NVIDIA/warp/issues/2038)).
- Add `wp.get_cpu_kernel_cache_key()` to partition external CPU kernel caches by Warp version, platform, and CPU
  compilation target without relying on private APIs ([GH-2093](https://github.com/NVIDIA/warp/issues/2093)).
- Honor LLVM `-mllvm <option>` and `-mllvm=<option>` arguments in CPU compiler flags
  ([GH-2004](https://github.com/NVIDIA/warp/issues/2004)).
- Add `wp.WarpDeterminismError`, a `RuntimeError` subclass raised with a plain-language cause and fix when deterministic
  mode cannot safely compile or run a kernel ([GH-1817](https://github.com/NVIDIA/warp/issues/1817)).

### Removed

- Remove the deprecated `masked` argument from `warp.sparse.bsr_set_from_triplets()`, `warp.sparse.bsr_assign()`,
  `warp.sparse.bsr_set_transpose()`, `warp.sparse.bsr_axpy()`, and `warp.sparse.bsr_mm()`, including explicit
  `masked=False`. Pass `topology="masked"` instead of `masked=True`, or omit `masked=False` for compact behavior
  ([GH-1537](https://github.com/NVIDIA/warp/issues/1537)).
- Remove the deprecated `max_verts`, `max_tris`, and `device` constructor arguments and compatibility attributes, plus
  the `id` and `runtime` attributes, from `warp.geometry.IsoSurfaceMarchingCubes` and its deprecated `wp.MarchingCubes`
  alias. The `max_verts` and `max_tris` arguments to `warp.geometry.IsoSurfaceMarchingCubes.resize()` are also removed.
  Callers must omit these arguments and stop accessing the removed attributes. Output arrays are sized dynamically, and
  extraction uses the input field's device ([GH-1594](https://github.com/NVIDIA/warp/issues/1594)).

### Deprecated

- Deprecate Python 3.10 support. A warning is now emitted at runtime (`FutureWarning`) and build time
  (`DeprecationWarning`) when using Python 3.10. Support will be removed in Warp 1.20
  ([GH-2128](https://github.com/NVIDIA/warp/issues/2128)).

### Changed

- **Breaking:** Honor the native Warp storage and gradient flags of array-subclass arguments, including `retain_grad`.
  Warp now rejects implicit dtype or shape reinterpretations previously accepted through an array-interface fallback.
  Affected callers must use explicit views or conversions. See the
  [array subclass guide](https://nvidia.github.io/warp/latest/user_guide/compatibility.html#array-subclasses) and its
  migration notes ([GH-1723](https://github.com/NVIDIA/warp/issues/1723)).
- **Breaking:** Reject deterministic kernels that mix deterministic atomic updates with reads, writes, or ordinary
  atomics on the same array. Also reject parallel CUDA backward passes that both modify an array and accumulate into its
  gradient; split these operations into separate kernels. These cases raise `wp.WarpDeterminismError` with a cause and
  suggested fix. Update handlers for deterministic compilation errors to catch `wp.WarpDeterminismError` or
  `RuntimeError` instead of `wp.WarpCodegenError` ([GH-1817](https://github.com/NVIDIA/warp/issues/1817)).
- **Breaking:** Enforce `max_unroll` using the exact iteration count of constant `range()` loops. A loop over
  `range(0, 33, 2)` now counts as 17 iterations, exceeding the default limit of 16, and compiles as a dynamic loop. This
  can change gradients because of dynamic-loop differentiation limitations. Callers that need unrolling must increase
  `max_unroll` ([GH-1980](https://github.com/NVIDIA/warp/issues/1980)).
- **Breaking:** Change `warp.fem.FunctionSpace.dof_value()` to take the node dual weight and the inverse local value map
  instead of the node weight and the local value map, making it the inverse of `warp.fem.FunctionSpace.space_value()`.
  Custom function spaces must also implement `warp.fem.FunctionSpace.local_inverse_value_map_inner()` and
  `warp.fem.FunctionSpace.local_inverse_value_map_outer()`, and custom vector-valued implementations must provide
  `warp.fem.BasisSpace.make_node_dual_weight()` or `warp.fem.ShapeFunction.make_node_dual_weight()` as appropriate
  ([GH-2062](https://github.com/NVIDIA/warp/issues/2062)).
- Improve CPU kernel performance through loop vectorization, contiguous one-dimensional array specialization, and helper
  inlining. At optimization levels 2 and 3, the CPU compiler now also combines suitable independent scalar operations
  into vector instructions (SLP vectorization), including `wp.vec4` component arithmetic. Users can disable SLP
  vectorization with `-fno-slp-vectorize` in module CPU flags. These optimizations can increase compilation time and
  generated code size ([GH-1954](https://github.com/NVIDIA/warp/issues/1954),
  [GH-1994](https://github.com/NVIDIA/warp/issues/1994)).
- Support `reduction="first"` for row-compressed sparse outputs from `warp.fem.interpolate()`, including when space
  restrictions change or the interpolation is replayed in a CUDA graph
  ([GH-1970](https://github.com/NVIDIA/warp/issues/1970)).
- Reduce sorting work when transposing sparse matrices on CUDA with `warp.sparse.bsr_set_transpose()` and
  `warp.sparse.bsr_transposed()` ([GH-1971](https://github.com/NVIDIA/warp/issues/1971)).
- Reduce CUDA sparse-matrix construction time in `warp.sparse.bsr_from_triplets()` and
  `warp.sparse.bsr_set_from_triplets()` by using more compact sort keys
  ([GH-1986](https://github.com/NVIDIA/warp/issues/1986)).
- Speed up CUDA shared-memory accesses to tiles allocated inside loops or `@wp.func` calls, including some tile adjoint
  kernels, by enabling vectorized loads and stores ([GH-2085](https://github.com/NVIDIA/warp/issues/2085)).
- **Experimental**: Restore closest sampling for `wp.int32` and `wp.uint32` textures, which was rejected in Warp 1.18.
  Samples are converted numerically to `wp.float32` without normalization. These textures default to closest filtering
  and reject linear filtering. Callers can use floating-point textures for linear interpolation
  ([GH-2065](https://github.com/NVIDIA/warp/issues/2065)).
- Reduce Python overhead when repeatedly declaring kernels and functions that use `wp.static()` by reusing parsed
  source ([GH-1486](https://github.com/NVIDIA/warp/issues/1486)).
- Reduce the first-call latency of Python-scope built-ins for uncached argument signatures
  ([GH-1990](https://github.com/NVIDIA/warp/issues/1990)).

### Fixed

- **Breaking:** Fix crashes when loading saved APIC graphs in a new process if kernels read mesh IDs from `wp.handle`
  arrays or `wp.handle` fields in arrays of structs. This fix changes the `.wrp` format to version 18; recapture graphs
  saved with earlier formats. Use `wp.handle` instead of `wp.uint64` for mesh IDs that need to be remapped when loading
  a saved graph ([GH-2114](https://github.com/NVIDIA/warp/issues/2114)).
- Fix incorrect results when deterministic kernels call `@wp.func` helpers containing integer atomic updates, and
  incorrect gradients when arrays are modified in place. Integer atomic updates in helpers no longer execute twice, and
  backward gradient accumulation runs in the required order across array modifications
  ([GH-1817](https://github.com/NVIDIA/warp/issues/1817)).
- Fix attribute access inside kernels and functions for vectors, quaternions, transforms, and structs captured from
  Python globals, closures, or `wp.static()` results. Previously, the attribute was ignored and the whole value was
  used; for a captured transform `T`, `T.q[0]` could read the first translation component instead of a quaternion
  component ([GH-2023](https://github.com/NVIDIA/warp/issues/2023)).
- Unroll otherwise eligible static `for` loops containing `continue`, fixing incorrect gradients for conditional
  reductions such as running maxima ([GH-1552](https://github.com/NVIDIA/warp/issues/1552)).
- Fix incorrect adjoints when separate inner dynamic `for` loops assign to the same variable within an outer dynamic
  loop ([GH-2048](https://github.com/NVIDIA/warp/issues/2048)).
- Fix `reversed(range(...))` and the adjoint of dynamic `range()` loops performing one spurious iteration on some empty
  ranges with `abs(step) > 1`, such as `range(wp.tid(), n, stride)` on threads with `wp.tid() >= n`
  ([GH-2046](https://github.com/NVIDIA/warp/issues/2046)).
- Fix NaN input gradients when differentiating losses that depend only on the eigenvalues returned by `wp.eig3()`,
  including matrices with repeated or closely spaced eigenvalues
  ([GH-2010](https://github.com/NVIDIA/warp/issues/2010)).
- Fix excess zero samples from `wp.poisson()` for rates around 10 to 20 on CUDA devices and ARM CPUs, and rare
  out-of-range samples on x86 CPUs ([GH-2083](https://github.com/NVIDIA/warp/issues/2083)).
- Fix a CUDA performance regression introduced in Warp 1.17 when taking sub-array views by integer indexing, such as
  `a[i]` for multi-dimensional arrays ([GH-2174](https://github.com/NVIDIA/warp/issues/2174)).
- Raise `RuntimeError` from `wp.synchronize()`, `wp.synchronize_device()`, `wp.synchronize_stream()`, and
  `wp.synchronize_event()` when CUDA reports an error from earlier work, such as a kernel fault, instead of printing the
  error and returning normally ([GH-2127](https://github.com/NVIDIA/warp/issues/2127)).
- Fix incorrect CUDA results from `wp.tile_sum()` and `wp.tile_reduce()` when reducing axes of 33 to 256 elements with a
  `block_dim` smaller than a warp or not a multiple of the warp size. `wp.tile_sum()` axis reductions now also produce
  correct gradients when output elements receive different upstream gradients
  ([GH-1996](https://github.com/NVIDIA/warp/issues/1996), [GH-2000](https://github.com/NVIDIA/warp/issues/2000)).
- Fix CUDA crashes and incorrect results in `wp.tile_sort()` when `block_dim` is not a multiple of 32. For tiles with
  more than 2048 32-bit keys, also fix `block_dim` values other than 32, 64, 128, 256, or 512, including 96, 160, and
  1024. Launches with a `block_dim` that is not a multiple of 32 now use a shared-memory sort and may be slower. Also
  fix device-side assertions for tiles with more than 2048 32-bit keys when `wp.config.mode` is `"debug"`
  ([GH-1748](https://github.com/NVIDIA/warp/issues/1748)).
- Fix incorrect gradients from `wp.tile_assign()` on CUDA when the source tile is a `wp.tile_broadcast()` view,
  including assignments between different floating-point dtypes ([GH-2001](https://github.com/NVIDIA/warp/issues/2001)).
- Fix `wp.tile_map()` adjoints failing to compile for built-ins whose gradients require the forward result, such as
  `wp.exp()`, `wp.sqrt()`, `wp.div()`, and `wp.pow()` ([GH-2031](https://github.com/NVIDIA/warp/issues/2031)).
- Fix `wp.tile_matmul()` propagating NaN or infinite values from `out` into the result when `beta` is zero. This
  affected CPU devices and the scalar GEMM fallback on CUDA devices
  ([GH-2079](https://github.com/NVIDIA/warp/issues/2079)).
- Fix `wp.tile_scan_max_inclusive()` and `wp.tile_scan_min_inclusive()` failing to compile for `wp.uint32` tiles. For
  `wp.float32` inputs beyond `[-1e38, 1e38]`, including infinities, scans now return input values instead of `-1e38` or
  `1e38`. Prefixes containing only NaNs now produce NaN ([GH-1781](https://github.com/NVIDIA/warp/issues/1781),
  [GH-2003](https://github.com/NVIDIA/warp/issues/2003)).
- Prevent incorrect FEM integrals, crashes, and compilation errors caused by quadrature cache collisions between
  different geometries or domain partitions ([GH-1984](https://github.com/NVIDIA/warp/issues/1984)).
- Fix incorrect degrees of freedom from `warp.fem.interpolate()` in Nédélec and Raviart-Thomas function spaces on
  simplex cells and on non-axis-aligned quadrilateral and hexahedral cells. Also fix interpolation in quadratic and
  cubic B-spline function spaces failing to reproduce constant and linear fields
  ([GH-2062](https://github.com/NVIDIA/warp/issues/2062)).
- Fix `warp.fem` test and trial fields returning arbitrary values at samples without a test or trial degree of freedom,
  such as those from `warp.fem.lookup()` or `warp.fem.at_node()` on another field; they now evaluate to zero
  ([GH-2116](https://github.com/NVIDIA/warp/issues/2116)).
- Fix missing gradients in triplet-based sparse FEM interpolation with `reduction="first"`
  ([GH-1978](https://github.com/NVIDIA/warp/issues/1978)).
- Improve numerical stability of `warp.fem.linalg.householder_qr_decomposition()` and symmetric eigendecompositions for
  matrices with small entries. `warp.fem.linalg.symmetric_eigenvalues_qr()` now uses the tightest attainable convergence
  criterion for tolerances below the scalar type's machine epsilon, including zero
  ([GH-1985](https://github.com/NVIDIA/warp/issues/1985)).
- Fix BVH construction and cell lookups for two-dimensional `warp.fem.geometry.DeformedGeometry` instances
  ([GH-1993](https://github.com/NVIDIA/warp/issues/1993)).
- Fix nanogrid lookups missing valid cells or spuriously returning `-1` near voxel boundaries in multi-environment grids
  and during nearby-cell searches at negative coordinates. The nearby-cell fix also covers single-environment grids when
  no environment index is supplied ([GH-2017](https://github.com/NVIDIA/warp/issues/2017),
  [GH-2051](https://github.com/NVIDIA/warp/issues/2051)).
- Prevent out-of-bounds GPU memory access from invalid `point_envs` indices in multi-environment `warp.fem.Nanogrid` and
  `warp.fem.AdaptiveNanogrid` geometries ([GH-2080](https://github.com/NVIDIA/warp/issues/2080)).
- Fix the iterative solve failing to converge in `warp/examples/fem/example_magnetostatics.py` by correcting load
  assembly ([GH-2043](https://github.com/NVIDIA/warp/issues/2043)).
- Prevent segmentation faults when hosts with different CPU architectures share a kernel cache and compile CPU kernels
  without `-march=native` ([GH-2136](https://github.com/NVIDIA/warp/issues/2136)).
- Fix `wp.device_from_jax()` and `wp.device_to_jax()` returning incorrect devices or raising errors in multi-process
  programs using `jax.distributed.initialize()`. Both functions now match process-local GPUs, and `wp.device_from_jax()`
  raises `RuntimeError` for a GPU belonging to another process ([GH-2137](https://github.com/NVIDIA/warp/issues/2137)).
- Fix `wp.hash_grid_query()` returning duplicate neighbors at large negative cell coordinates or missing neighbors when
  query cell ranges reach the upper signed 32-bit coordinate limit. Queries no longer hang when point or query
  coordinates lie outside the signed 32-bit cell range or in its last cell
  ([GH-2119](https://github.com/NVIDIA/warp/issues/2119), [GH-2163](https://github.com/NVIDIA/warp/issues/2163)).
- Prevent BVH query stack overflow for deeply skewed SAH trees when traversing from an ungrouped BVH root or a group
  root ([GH-1991](https://github.com/NVIDIA/warp/issues/1991)).
- Fix CUDA graph capture failures when `wp.Texture` objects, graphs loaded by `wp.capture_load()`, or pinned host arrays
  are released during capture. Ending capture now preserves the current device when cleanup releases resources from
  another device ([GH-2066](https://github.com/NVIDIA/warp/issues/2066),
  [GH-2067](https://github.com/NVIDIA/warp/issues/2067)).
- Preserve existing `.wrp` files and companion module directories when `wp.capture_save()` fails
  ([GH-1837](https://github.com/NVIDIA/warp/issues/1837)).
- Prevent `@wp.func` and `@wp.func_native` from retaining unrelated caller resources until cyclic garbage collection,
  which could invalidate CUDA graph capture when textures are destroyed
  ([GH-2068](https://github.com/NVIDIA/warp/issues/2068)).
- Fix a crash when launching a CPU graph loaded with `wp.capture_load()` after another graph loaded from the same `.wrp`
  file was released ([GH-2088](https://github.com/NVIDIA/warp/issues/2088)).
- Fix replay of saved CUDA graphs containing tile kernels that require more than 48 KiB of dynamic shared memory
  ([GH-2110](https://github.com/NVIDIA/warp/issues/2110)).
- Fix `warp.utils.array_cast()` compilation for multi-dimensional arrays with the same number of dimensions and element
  shape but different dtypes. A compilation failure no longer breaks later casts in the same process. Dtype conversions
  now raise `RuntimeError` when `count` exceeds either array's size or multi-dimensional array shapes are incompatible,
  preventing out-of-bounds access ([GH-2123](https://github.com/NVIDIA/warp/issues/2123)).
- Reject `warp.utils.graph_coloring_balance()` node colors outside `[0, color_count)` instead of allowing out-of-bounds
  native memory access, and report the invalid node, its color, and the valid range in the resulting Python exception
  ([GH-2078](https://github.com/NVIDIA/warp/issues/2078)).
- Fix `warp.sparse.bsr_compress()` keeping blocks whose column index is greater than or equal to the number of columns.
  Such blocks are now dropped on all devices, consistent with `warp.sparse.bsr_set_from_triplets()`
  ([GH-2162](https://github.com/NVIDIA/warp/issues/2162)).
- Fix `warp.sparse.bsr_set_zero()` raising an error when given a per-row `row_capacity` array after the matrix was
  shrunk ([GH-2036](https://github.com/NVIDIA/warp/issues/2036)).
- Fix CPU texture sampling at large finite coordinates and dimensions across all supported address modes, including
  boundary and seam cases. Texture creation now rejects invalid address modes, and mipmap generation avoids intermediate
  overflow for finite texels ([GH-1301](https://github.com/NVIDIA/warp/issues/1301)).
- Reject multi-letter host-side vector attributes such as `v.xy` instead of interpreting them as a single component.
  Reading or writing these attributes, or component names outside the vector's dimension, now raises `AttributeError`
  ([GH-2076](https://github.com/NVIDIA/warp/issues/2076)).
- Fix launches raising a stale build error after kernels that failed to build are redefined, such as when a corrected
  Jupyter notebook cell runs again ([GH-2171](https://github.com/NVIDIA/warp/issues/2171)).
- Fix kernel compilation failing with `UnicodeEncodeError` on Windows when kernel code or native snippets contain
  non-ASCII characters, and write generated kernel source as UTF-8 regardless of the locale encoding
  ([GH-2176](https://github.com/NVIDIA/warp/issues/2176)).
- Fix CUDA kernel compilation with Warp's Clang backend when using `@wp.kernel(launch_bounds=...)`
  ([GH-1968](https://github.com/NVIDIA/warp/issues/1968)).
- Fix module hashing failing with `AttributeError` when `wp.static()` resolves to a built-in function, such as
  `wp.static(wp.tanh)` ([GH-2014](https://github.com/NVIDIA/warp/issues/2014)).
- Fix an `AttributeError: 'Name' object has no attribute 'ctx'` on Python 3.12 and earlier when a kernel calls a
  `wp.static()` function inside a `while` or dynamic `for` loop that follows an unrolled `for` loop
  ([GH-2138](https://github.com/NVIDIA/warp/issues/2138)).
- Raise an actionable error directing users to `wp.array.numpy()` when NumPy attempts to convert a CUDA `wp.array`,
  instead of reporting an unrelated indexing error ([GH-1972](https://github.com/NVIDIA/warp/issues/1972)).
- Correct the bundled NanoVDB license notice to match the vendored headers' Apache-2.0 license and OpenVDB contributor
  attribution ([GH-2089](https://github.com/NVIDIA/warp/issues/2089)).

### Documentation

- Add a distributed version of the 3-D FDTD Luneburg lens example that uses NCCL (via `nccl4py`) for halo exchange in
  `warp/examples/distributed/example_fdtd_3d_nccl.py` ([GH-2086](https://github.com/NVIDIA/warp/issues/2086)).
- Document the concrete types that the `wp.Int`, `wp.Float`, and `wp.Scalar` generic annotations stand for, and how to
  use them in generic kernels and functions. Also document the device values that the `wp.DeviceLike` annotation
  accepts ([GH-1854](https://github.com/NVIDIA/warp/issues/1854)).
- Clarify the behavior, requirements, and examples for tile reductions, scans, sorting, and mapping
  ([GH-1498](https://github.com/NVIDIA/warp/issues/1498)).
- Document the conventions and preconditions of the quaternion functions, and correct the descriptions of
  `wp.quat_rpy()`, `wp.quat_slerp()`, `wp.quat_inverse()`, and `wp.normalize()` for quaternions
  ([GH-1856](https://github.com/NVIDIA/warp/issues/1856)).
- Document that `wp.atomic_add()` for `wp.float64` returns zero without updating the target memory when targeting CUDA
  GPUs with compute capability below 6.0.
- Clarify Warp's trusted-input policy in `SECURITY.md`. Applications must validate array contents and other in-memory
  data from untrusted sources before passing them to Warp, while `wp.Volume.load_from_nvdb()` validates serialized
  NanoVDB data itself. The policy also defines when invalid input is a robustness issue rather than a vulnerability and
  adds guidance for using Warp with untrusted data.

## [1.18.0] - 2026-10-05

### Added

- Add the `warp.geometry` module for GPU-accelerated geometry processing, with initial support for:
  - Add `warp.geometry.delaunay_edge_flip()` for parallel, in-place Delaunay edge flipping of 2D triangle meshes and
    the supporting `warp.geometry.tri_tri_adjacency()` helper. Both support CUDA graph capture; supply `vertex_count`
    when capturing the adjacency helper ([GH-1797](https://github.com/NVIDIA/warp/issues/1797)).
  - Add `warp.geometry.sparse_marching_cubes()` to extract isosurfaces from implicit functions without a dense grid.
    Support gradients through sampled field values while holding cell selection fixed. See the
    [usage guide](https://nvidia.github.io/warp/latest/user_guide/runtime.html#sparse-marching-cubes)
    for the workflow and lower-level APIs ([GH-1803](https://github.com/NVIDIA/warp/issues/1803)).
  - Add `warp.geometry.swept_volume_mesh()` to extract the motion envelope of an animated rigid assembly as a single
    mesh from sampled poses. The default sign mode requires meshes built with `support_winding_number=True`. See the
    [example](https://github.com/NVIDIA/warp/blob/main/warp/examples/geometry/example_swept_volume.py)
    ([GH-1824](https://github.com/NVIDIA/warp/issues/1824)).
  - Add the `warp.geometry.IsoSurfaceBase` interface for dense isosurface extraction, implemented by
    `warp.geometry.IsoSurfaceMarchingCubes`
    ([GH-1614](https://github.com/NVIDIA/warp/issues/1614)).
- **Experimental**: Add cooperative CPU block execution for explicit `block_dim` values through 1024 with
  `wp.config.enable_cpu_blocks` for CPU/CUDA block and tile equivalence testing. Execution with `block_dim > 1` can
  currently be substantially slower than default CPU execution. CPU execution with `block_dim=1` remains the default
  ([GH-1638](https://github.com/NVIDIA/warp/issues/1638)).
- Add the `inline` parameter to `@wp.func` to balance function-call overhead against generated code size. `True`
  replaces calls with the function body to eliminate call overhead; `False` keeps a separate function to limit code
  duplication; `None` lets the compiler decide. The setting also applies to generated backward functions
  ([GH-1849](https://github.com/NVIDIA/warp/issues/1849)).
- Add CUDA APIC save/load support for `warp.sparse.bsr_from_triplets()`, compact and padded
  `warp.sparse.bsr_set_from_triplets()`, compact `warp.sparse.bsr_assign()` and `warp.sparse.bsr_axpy()`, plus
  graph-capturable `warp.sparse.bsr_mm()` paths that do not require reading the matrix block count back to the host
  ([GH-1801](https://github.com/NVIDIA/warp/issues/1801)).
- Add differentiable assignments and supported augmented assignments to composite components stored in arrays, such as
  `out[i].x = src[i]`, `out[i][j] += value`, and `matrices[i][r, c] = value`
  ([GH-1451](https://github.com/NVIDIA/warp/issues/1451)).
- Add support for allocating `wp.vec4d` volumes with `wp.Volume.allocate()` and `wp.Volume.allocate_by_tiles()`
  ([GH-1691](https://github.com/NVIDIA/warp/issues/1691)).
- Expose `wp.Mesh.support_winding_number` to report whether a mesh was built with winding-number support
  ([GH-1824](https://github.com/NVIDIA/warp/issues/1824)).
- Support per-thread BVH and mesh queries from external CUDA kernels that use multidimensional thread blocks
  ([GH-1864](https://github.com/NVIDIA/warp/issues/1864)).
- Ship `warp.lib` and `warp-clang.lib` in Windows wheels and add `warp_clang.h` so native C++ applications can link to
  Warp and warp-clang without resolving each entry point manually. Keep the native headers, import libraries, and DLLs
  on the same Warp release ([GH-1888](https://github.com/NVIDIA/warp/issues/1888)).
- Enable experimental CUDA source builds on Windows ARM64 with CUDA Toolkit 13.4 or newer. CMake builds also require
  CMake 4.4 or newer.
- Add the `WARP_ENABLE_MEMPOOLS_AT_INIT` environment variable. Set it to `0` before importing Warp to disable automatic
  CUDA memory-pool initialization when another framework manages GPU allocations.

### Removed

- Remove the deprecated `warp.jax_experimental` namespace, its graph-cache default getter and setter, and the legacy
  custom-call `warp.jax_experimental.jax_kernel()` implementation. Use the top-level Warp JAX APIs instead and pass
  `graph_cache_max` to `wp.jax_callable()` ([GH-1904](https://github.com/NVIDIA/warp/issues/1904)).
- Remove the deprecated `warp.config.verbose` and `warp.config.quiet` configuration flags. Use
  `warp.config.log_level = warp.LOG_DEBUG` or `warp.config.log_level = warp.LOG_WARNING`, respectively
  ([GH-1905](https://github.com/NVIDIA/warp/issues/1905)).
- Remove the deprecated `wp.HashGridQueryH` and `wp.HashGridQueryD` runtime aliases. Use `wp.HashGridQuery` instead
  ([GH-1906](https://github.com/NVIDIA/warp/issues/1906)).

### Deprecated

- Deprecate `wp.MarchingCubes`; import `warp.geometry` explicitly and use `warp.geometry.IsoSurfaceMarchingCubes`
  instead. The top-level name still works during the deprecation period but warns when accessed. It now resolves to
  `warp.geometry.IsoSurfaceMarchingCubes` itself rather than to a subclass, so `isinstance()` checks using either name
  recognize the same instances. The legacy `domain_bounds_lower_corner` and `domain_bounds_upper_corner` constructor
  arguments and attributes remain supported as deprecated aliases of `lower` and `upper`, respectively.
- Deprecate the `*_tiled` spellings of the thread-block-parallel query built-ins: `wp.bvh_query_aabb_tiled()`,
  `wp.bvh_query_ray_tiled()`, `wp.bvh_query_next_tiled()`, `wp.mesh_query_aabb_tiled()`, and
  `wp.mesh_query_aabb_next_tiled()`. Use the `tile_*` spellings `wp.tile_bvh_query_aabb()`,
  `wp.tile_bvh_query_ray()`, `wp.tile_bvh_query_next()`, `wp.tile_mesh_query_aabb()`, and
  `wp.tile_mesh_query_aabb_next()`, which name the cooperative, block-synchronous behavior consistently with the other
  tile primitives. Query behavior is unchanged and the deprecated spellings keep working; compiling a kernel that calls
  one now emits a `DeprecationWarning` naming its replacement ([GH-1885](https://github.com/NVIDIA/warp/issues/1885)).
- Deprecate `warp.geometry.IsoSurfaceMarchingCubes.extract_surface_marching_cubes()`; use
  `warp.geometry.IsoSurfaceMarchingCubes.extract()` instead
  ([GH-1614](https://github.com/NVIDIA/warp/issues/1614)).

### Changed

- **Breaking:** Build PyPI and nightly wheels for Linux and Windows with CUDA Toolkit 13.4. Require an NVIDIA
  R580-series or newer driver and a Turing (`sm_75`) or newer GPU for CUDA acceleration. Keep CUDA 12 wheels available
  from GitHub Releases with a `+cu12` version suffix ([GH-1955](https://github.com/NVIDIA/warp/issues/1955)).
- **Breaking:** Reject sampling of `wp.uint32` and `wp.int32` textures by aborting the CPU process or triggering a CUDA
  kernel trap. These dtypes remain supported for storage, copies, and interop. To reproduce the previous CPU-only
  behavior, convert the data to `wp.float32` and normalize unsigned values to [0, 1] or signed values to [-1, 1] before
  creating the texture
  ([GH-1731](https://github.com/NVIDIA/warp/issues/1731)).
- **Breaking:** Replace `AssertionError` and `ValueError` with more specific exception types for invalid inputs in JAX
  FFI, optimizers, DLPack, OpenGL rendering, and `warp.fem.PointBasisSpace`. Update exception handlers accordingly
  ([GH-1930](https://github.com/NVIDIA/warp/issues/1930)).
- **Breaking:** Reject non-floating-point `dtype` arguments when constructing a quaternion from constant components.
  Calls such as `wp.quaternion(1.0, 2.0, 3.0, 4.0, dtype=wp.int32)` previously created unsupported integer quaternions
  and now fail at compile time. Use `wp.float16`, `wp.float32`, or `wp.float64`. Calls with runtime components already
  required a floating-point `dtype`.
- Make `wp.tile_ones()` default to `wp.float32` elements and make `wp.tile_full()` infer its element type from `value`
  when `dtype` is omitted.
- Prevent sparse topology operations from eagerly transferring the stored block count to the host. Call
  `warp.sparse.BsrMatrix.nnz_sync()` when an exact host-side count is needed. The deprecated
  `warp.sparse.BsrMatrix.copy_nnz_async()` remains available, but its pending transfer can be unsafe with multiple
  streams or CUDA graph capture ([GH-1792](https://github.com/NVIDIA/warp/issues/1792)).
- Speed up calls to Warp built-ins from Python ([GH-1983](https://github.com/NVIDIA/warp/issues/1983)).
- Improve the performance of `wp.tile_matmul()` on CUDA devices. Eligible GEMMs can now use wider aligned shared-memory
  accesses and specialize on the launch block size. When cuBLASDx rejects an eligible configuration, Warp warns and
  falls back to the previous behavior ([GH-1938](https://github.com/NVIDIA/warp/issues/1938)).
- Speed up AABB, ray, sphere, and capsule queries on `wp.Bvh` and AABB and sphere queries on `wp.Mesh`, especially for
  BVHs built with `leaf_size > 1` and meshes built with `bvh_leaf_size > 1`
  ([GH-1840](https://github.com/NVIDIA/warp/issues/1840), [GH-1843](https://github.com/NVIDIA/warp/issues/1843)).
- Write APIC `.wrp` files using format version 16, which stores launch extents as unsigned 32-bit values. Readers accept
  versions 13 through 16 and reject launch extents with the high bit set when reading older formats because their
  intended values are ambiguous ([GH-1815](https://github.com/NVIDIA/warp/issues/1815)).
- Move the isosurface example from `warp/examples/core/example_marching_cubes.py` to
  `warp/examples/geometry/example_isosurface.py`
  ([GH-1614](https://github.com/NVIDIA/warp/issues/1614)).
- Prefix native APIC errors and warnings with `Warp APIC` to make their origin clear.

### Fixed

- Fix floor division for signed integers so `//` and `wp.floordiv()` round toward negative infinity, matching Python and
  NumPy ([GH-1918](https://github.com/NVIDIA/warp/issues/1918)).
- Avoid invalid CUDA kernels from NVRTC in CUDA 13.1 and newer by warning and using Warp optimization level 1 when level
  0 is requested ([GH-1944](https://github.com/NVIDIA/warp/issues/1944)).
- Fix kernel-level `enable_backward=True` failing to enable gradients through called `@wp.func` functions when backward
  code generation is disabled at module scope ([GH-1861](https://github.com/NVIDIA/warp/issues/1861)).
- Fix CUDA kernel symbol lookup errors when querying occupancy or switching block sizes for kernels with deferred
  `wp.static()` expressions in helpers ([GH-1934](https://github.com/NVIDIA/warp/issues/1934)).
- Fix Clang CUDA compilation failures in kernels that use array slicing
  ([GH-1936](https://github.com/NVIDIA/warp/issues/1936)).
- Fix building Warp from source paths containing spaces on Linux and macOS
  ([GH-1925](https://github.com/NVIDIA/warp/issues/1925)).
- Reject launches with a nonzero thread count when any extent represented by `wp.tid()` exceeds $2^{31}$, preventing
  signed 32-bit thread coordinates from overflowing. Extents of exactly $2^{31}$ remain supported
  ([GH-1815](https://github.com/NVIDIA/warp/issues/1815)).
- Fix Python-scope calls to built-ins with multiple calling forms, including single-argument `wp.min()` and `wp.max()`
  vector reductions and calls using overload-specific keyword arguments or default values
  ([GH-1830](https://github.com/NVIDIA/warp/issues/1830)).
- Fix `wp.quat_identity()` and `wp.transform_identity()` ignoring `dtype` when called from Python:
  `wp.quat_identity(dtype=wp.float64)` handed back a single-precision quaternion. A non-floating-point `dtype` is now
  rejected instead of ignored ([GH-1839](https://github.com/NVIDIA/warp/issues/1839)).
- Fix built-in type stubs that caused static type checkers to reject valid `dtype` arguments or report incorrect return
  types. Also fix type checking of omitted default arguments and Python literals passed to compatible Warp scalar
  parameters ([GH-1729](https://github.com/NVIDIA/warp/issues/1729)).
- Fix `wp.tile_arange()` dropping the final element when the range is not an exact multiple of the step. The element
  count is now the ceiling of the span divided by the step, so `wp.tile_arange(0, 10, 3)` yields four elements instead
  of three, and a range shorter than its step, such as `wp.tile_arange(0.3)`, yields one element instead of an empty
  tile that failed to compile on CUDA ([GH-1774](https://github.com/NVIDIA/warp/issues/1774)).
- Reject invalid `wp.tile_arange()` calls with clear errors, including non-constant arguments, an output type that is
  not a numeric scalar, values that cannot be represented by the output type, a zero step, and empty or inverted ranges.
- Reject invalid `wp.tile_randi()` and `wp.tile_randf()` ranges during code generation, including integer bounds outside
  `wp.int32` and floating-point bounds that coincide at `wp.float32` precision.
- Reject out-of-range axes passed to `wp.tile_squeeze()` while preserving valid negative axes
  ([GH-1848](https://github.com/NVIDIA/warp/issues/1848)).
- Fix `(scale * A) + B` and `(scale * A) - B` on BSR matrices applying the scale to `B` instead of `A`. Only the form
  with the scaled expression on the left was affected; `B + (scale * A)` and `A += scale * B` were already correct
  ([GH-1910](https://github.com/NVIDIA/warp/issues/1910)).
- Fix FEM partitions and restrictions using stale node data after they are rebuilt
  ([GH-1852](https://github.com/NVIDIA/warp/issues/1852)).
- Fix incorrect FEM values when implicit fields, hexahedral meshes, or point-basis spaces with different evaluation
  functions or options are used in the same program ([GH-1866](https://github.com/NVIDIA/warp/issues/1866)).
- Fix `warp.fem.integrate()` raising `IndexError` for a flat scalar output array with a vector-valued test field, and
  reject a two-dimensional scalar output whose last dimension does not match the node degrees of freedom instead of
  writing past the end of each row ([GH-1912](https://github.com/NVIDIA/warp/issues/1912)).
- Fix `warp/examples/fem/example_elastic_shape_optimization.py` on CPU so its vertices and loss change during
  optimization ([GH-1832](https://github.com/NVIDIA/warp/issues/1832)).
- Reject out-of-range vertex indices when constructing FEM meshes or rendering OpenGL meshes
  ([GH-1873](https://github.com/NVIDIA/warp/issues/1873), [GH-1899](https://github.com/NVIDIA/warp/issues/1899)).
- Fix incorrect base-level vector texture samples in functions that mix texture samples with different component counts
  on CUDA architectures through `sm_89`
  ([GH-1920](https://github.com/NVIDIA/warp/issues/1920)).
- Accept custom vector types equivalent to supported voxel types in `wp.volume_sample_index()` and
  `wp.volume_sample_grad_index()`, and fix `wp.volume_sample_grad()` and `wp.volume_sample_grad_index()` failing to
  compile for `wp.vec4f` and `wp.vec4d` volume data ([GH-1691](https://github.com/NVIDIA/warp/issues/1691)).
- Reject malformed NanoVDB volumes with invalid names, blind metadata, feature data ranges, tree topology, or
  node references
  ([GH-1887](https://github.com/NVIDIA/warp/issues/1887), [GH-1895](https://github.com/NVIDIA/warp/issues/1895)).
- Reject dense scalar fields with fewer than two nodes on any axis in `warp.geometry.IsoSurfaceMarchingCubes`. Such a
  field spans no cells and previously failed inside extraction with an opaque indexing error instead of a clear
  `ValueError` ([GH-1614](https://github.com/NVIDIA/warp/issues/1614)).
- Handle negative axes consistently in `wp.utils.array_sum()` and `wp.utils.array_inner()`
  ([GH-1893](https://github.com/NVIDIA/warp/issues/1893)).
- Make `wp.utils.array_inner()` reject input arrays with different shapes using `ValueError` instead of accepting
  equal-size inputs or allowing mismatched arrays into axis-reduction logic
  ([GH-1903](https://github.com/NVIDIA/warp/issues/1903)).
- Make `wp.utils.array_scan()` raise a `RuntimeError` with the CUDA error when a device scan fails, instead of returning
  with unwritten or partially written output ([GH-1894](https://github.com/NVIDIA/warp/issues/1894)).
- Prevent invalid segmented-sort offsets from accessing memory outside the key and value buffers
  ([GH-1870](https://github.com/NVIDIA/warp/issues/1870)).
- Prevent `wp.utils.graph_coloring_balance()` from looping indefinitely, add the `max_iterations` parameter to bound
  node recolorings, and warn when the iteration limit stops balancing
  ([GH-1964](https://github.com/NVIDIA/warp/issues/1964)).
- Reject graph-coloring edges with endpoint indices outside the node range instead of allowing out-of-bounds native
  memory access, and report the invalid endpoints and valid range in the resulting Python exception
  ([GH-1868](https://github.com/NVIDIA/warp/issues/1868)).
- Preserve PyTorch storage bounds and aliasing when serializing APIC graphs that use tensor views
  ([GH-1908](https://github.com/NVIDIA/warp/issues/1908)).
- Reject `.wrp` capture files containing repeated-pattern memory fills whose byte spans overflow during validation
  ([GH-1883](https://github.com/NVIDIA/warp/issues/1883)).
- Preserve JAX varying-manual-axis metadata across Warp FFI calls so they compose with `jax.shard_map` and control-flow
  transformations such as `jax.lax.scan` ([GH-1851](https://github.com/NVIDIA/warp/issues/1851)).
- Allow zero-sized CPU arrays to convert through `__array_interface__` when using NumPy versions before 2.4
  ([GH-1898](https://github.com/NVIDIA/warp/issues/1898)).

### Documentation

- Add a double-precision Warp FEM cantilever topology optimization example with a Solid Isotropic Material with
  Penalization (SIMP) density filter, automatic-differentiation sensitivities, NLopt MMA optimization,
  conjugate-gradient elasticity solves, automatic CUDA graph use, and live physical-density visualization
  ([GH-1922](https://github.com/NVIDIA/warp/issues/1922)).
- Add a differentiable fluid checkpointing example with a custom Jacobi backward pass that reduces pressure-solve
  memory, and improve checkpoint segment sizing, memory reporting, and projection consistency in both fluid examples
  ([GH-1963](https://github.com/NVIDIA/warp/issues/1963)).
- Render module Warp functions in the `warp.geometry`, `warp.sparse`, and `warp.fem` API references with signatures,
  capability tags, and source links instead of placeholder text, and group the functions into Python and kernel APIs.
- Include default argument values in the generated signatures of built-in functions in the language reference, and drop
  the docstring prose that only restated them ([GH-1729](https://github.com/NVIDIA/warp/issues/1729)).
- Document the factorization conventions, numerical behavior, autodiff constraints, and practical usage of `wp.svd2()`,
  `wp.svd3()`, and `wp.qr3()`. Clarify singularity, accuracy, and autodiff behavior for `wp.inverse()` and
  `wp.inverse_approx()` ([GH-1857](https://github.com/NVIDIA/warp/issues/1857)).
- Clarify the symmetry requirement, eigenpair convention, numerical behavior, and autodiff limitations of `wp.eig3()`
  ([GH-1857](https://github.com/NVIDIA/warp/issues/1857)).
- Drop the incorrect CUDA-only restriction from `wp.Volume.allocate()` and `wp.Volume.load_from_numpy()`, which work on
  CPU devices too, and correct the list of value types their `bg_value` argument accepts.
- Record explicit true or false values for each built-in's Kernel, Python and Differentiable properties in the reference
  documentation for screen readers and documentation tools. Hide false values visually to preserve the page appearance
  ([GH-1853](https://github.com/NVIDIA/warp/issues/1853)).
- Document experimental Windows on Arm CUDA source builds with CUDA Toolkit 13.4 or newer and their current limitations.
- Correct the documented argument names for `ExplicitGeometryPartition.rebuild()`, `fem.make_trial()`,
  `fem.make_collocated_function_space()`, and `UsdRenderer.render_line_list()`, which listed parameters that those
  functions do not accept.
- Correct the generated function reference for `wp.transform_compose()` and `wp.transform_decompose()` so it no longer
  shows `None` as the return type when a return annotation cannot be inferred from the declaration.

## [1.17.0] - 2026-08-31

### Added

- Add `wp.bvh_query_sphere()` and `wp.bvh_query_capsule()` for Minkowski-offset broad-phase queries over BVH bounds.
  Sphere queries use exact sphere-AABB overlap tests, while capsule queries are conservative and may return extra
  candidates near bounding-box corners. Add `wp.mesh_query_sphere()` for finding mesh triangles that intersect a sphere
  and `wp.mesh_get_bvh()` for querying a mesh's BVH directly
  ([GH-1741](https://github.com/NVIDIA/warp/issues/1741)).
- **Experimental**: Add APIs for compiling Warp modules for external C++ and CUDA consumers: `wp.ModuleBuildOptions`,
  the `extra_build_options` module option, `wp.build_experimental.add_builtin()`,
  `wp.build_experimental.add_native_type()`, external kernel entry-point ABIs, and AOT artifact paths. These APIs may
  change without deprecation in a future release ([GH-1575](https://github.com/NVIDIA/warp/issues/1575)).
- Add the `cuda_max_registers` and `enable_cuda_smem_spilling` parameters to `@wp.kernel` to control CUDA register
  allocation and shared-memory spilling. `cuda_max_registers` takes effect in builds using CUDA Toolkit 12.4 or later.
  `enable_cuda_smem_spilling` takes effect in builds using CUDA Toolkit 13.0 or later. LLVM CUDA compilation ignores
  both parameters ([GH-1671](https://github.com/NVIDIA/warp/issues/1671)).
- Support chained row indexing on matrix-dtype tiles, such as `tile[i, j, k][r]`, including reads, writes,
  negative row indices, and adjoints ([GH-1028](https://github.com/NVIDIA/warp/issues/1028)).
- Add `@wp.kernel(name=...)` to assign a custom name that Warp uses for kernel registration and as the base of generated
  native entry-point names ([GH-1561](https://github.com/NVIDIA/warp/issues/1561)).
- Add `wp.get_cuda_kernel_properties()` to inspect a CUDA kernel variant's per-thread register count
  and local-memory use. Warp compiles the requested variant if necessary but does not launch it, and returns the
  properties as a dictionary ([GH-1805](https://github.com/NVIDIA/warp/issues/1805)).
- Add the optional `restart` parameter to `warp.optim.linear.cg()` and `warp.optim.linear.cr()` to periodically
  recompute the true residual and reset the search direction, limiting drift
  from finite-precision arithmetic ([GH-1708](https://github.com/NVIDIA/warp/issues/1708)).
- Add native Windows ARM64 support for building Warp from source and running CPU kernels. CUDA is not yet supported on
  Windows ARM64 ([GH-1755](https://github.com/NVIDIA/warp/issues/1755)).

### Removed

- Remove the previously deprecated implicit conversion of Python and Warp numeric scalars to vector, matrix, quaternion,
  and transform kernel parameters and struct fields. Construct the expected composite value explicitly instead,
  e.g. `wp.mat22(123)` ([GH-1721](https://github.com/NVIDIA/warp/issues/1721)).
- Remove the deprecated `wp.Texture.copy_from_array()` and `wp.Texture.copy_to_array()` aliases; use
  `wp.Texture.copy_from()` and `wp.Texture.copy_to()` instead ([GH-1722](https://github.com/NVIDIA/warp/issues/1722)).
- Remove `wp.spatial_jacobian()` and `wp.spatial_mass()`. Although they were listed as built-ins, they were never
  callable from kernels or Python ([GH-1768](https://github.com/NVIDIA/warp/issues/1768)).

### Deprecated

- Deprecate implicitly converting either NumPy numeric scalars or Boolean values from Python, NumPy, and Warp to vector,
  matrix, quaternion, and transform kernel parameters and struct fields. Construct the expected composite value
  explicitly instead, e.g. `wp.mat22(np.float32(123))` ([GH-1721](https://github.com/NVIDIA/warp/issues/1721)).

### Changed

- Upgrade Warp's embedded Clang/LLVM libraries to version 22.1.8 on all platforms.
- Add `wp.MeshQuery` as the common base type for AABB and sphere mesh queries while keeping `wp.MeshQueryAABB` as the
  concrete AABB query type. Allow kernels to select query kinds at runtime, pass the resulting `wp.BvhQuery` or
  `wp.MeshQuery` values through functions, and iterate them. Make `wp.mesh_query_next()` the canonical iterator for AABB
  and sphere mesh queries; `wp.mesh_query_aabb_next()` remains as an alias
  ([GH-1741](https://github.com/NVIDIA/warp/issues/1741)).
- Speed up constructing transforms in Python, especially `wp.transform()` with no arguments and copies of
  an existing transform of the same type ([GH-1742](https://github.com/NVIDIA/warp/issues/1742)).
- Switch downloads of Warp's prebuilt Clang/LLVM SDK for source builds from an NVIDIA package server to GitHub
  Releases, and verify each archive against a pinned checksum.
- Include the file and line number of the `wp.copy()` or `wp.array.assign()` call in array-overwrite warnings
  when `wp.config.verify_autograd_array_access` is enabled ([GH-1727](https://github.com/NVIDIA/warp/issues/1727)).

### Fixed

- Fix silently incorrect gradients when the source of a tape-recorded `wp.copy()`, `wp.clone()`, or
  `wp.array.assign()` is read again later in the forward pass. For non-overlapping same-device arrays and contiguous
  CPU-CUDA copies with matching numeric dtypes, gradients now accumulate into the source without propagating to
  overwritten destination values. Unsupported copy patterns now emit a warning
  ([GH-1728](https://github.com/NVIDIA/warp/issues/1728)).
- Fix false-positive array-overwrite warnings from `wp.config.verify_autograd_array_access` when reusing arrays
  after `wp.Tape.backward()` or `wp.Tape.reset()` ([GH-1727](https://github.com/NVIDIA/warp/issues/1727)).
- Fix several CUDA graph-capture issues in `wp.utils.radix_sort_pairs()` and `wp.utils.segmented_sort_pairs()`:
  scratch-buffer growth during capture could corrupt the CUDA context or prevent graph instantiation; growth after
  capture could invalidate previously captured graphs; concurrently launched graphs could race over shared scratch
  storage; and sorts in conditional body graphs or on devices without memory pool support could fail or invalidate
  capture ([GH-1373](https://github.com/NVIDIA/warp/issues/1373)).
- Reduce CPU memory use in multithreaded applications, especially on Windows, by allocating radix-sort scratch space
  only on threads that use CPU sorting ([GH-1820](https://github.com/NVIDIA/warp/issues/1820)).
- Fix storage underallocation in `wp.empty()` and `wp.zeros()` for custom-strided layouts with gaps. Newly allocated
  arrays now reject negative strides and stride counts that do not
  match the number of dimensions ([GH-1703](https://github.com/NVIDIA/warp/issues/1703)).
- Reject zero-step slicing of Warp arrays at Python scope, during kernel code generation, and at kernel runtime.
  Previously, a zero step could raise an internal `AssertionError`
  or produce incorrect results ([GH-1684](https://github.com/NVIDIA/warp/issues/1684)).
- Fix incorrect gradients from ternary expressions whose branches read array elements, such as
  `arr[i] / term[i] if flag else arr[i]` ([GH-1736](https://github.com/NVIDIA/warp/issues/1736)).
- Fix incorrect gradient propagation to values overwritten by scalar assignments to matrix-dtype tiles.
- Fix incorrect `wp.Texture2D` and `wp.Texture3D` sampling from optimized CUDA 12 CUBIN modules when texture handles
  vary across lanes on Hopper and newer GPUs ([GH-1811](https://github.com/NVIDIA/warp/issues/1811)).
- Prevent `wp.jax_kernel()` and `wp.jax_callable()` from reusing cached JAX FFI wrappers when calls use different
  `in_out_argnames` values or, for `wp.jax_callable()`, different `stage_in_argnames` or `stage_out_argnames` values
  ([GH-1215](https://github.com/NVIDIA/warp/issues/1215)).
- Fix `wp.transform(...)` at Python scope silently returning an all-zero transform for unsupported arguments. Scalar
  inputs now fill all seven components, invalid inputs raise `TypeError`, and keyword arguments passed alongside all
  seven positional components are no longer ignored ([GH-1742](https://github.com/NVIDIA/warp/issues/1742)).
- Fix scalar construction with `wp.transform(value)` inside kernels. It now fills all seven components with `value`
  instead of failing during compilation ([GH-1814](https://github.com/NVIDIA/warp/issues/1814)).
- Fix same-dtype transform copy construction inside kernels, such as `wp.transform(other)`. Cross-dtype copies remain
  unsupported and now report a clear error ([GH-1814](https://github.com/NVIDIA/warp/issues/1814)).
- Improve dot-product accuracy in CUDA batched iterative solvers by using segmented tree reductions to limit
  floating-point accumulation error as subproblem size grows. This improvement applies automatically. Add the optional
  `max_batch_length` argument to `warp.optim.linear.LinearOperator` and `warp.optim.linear.aslinearoperator()` to skip
  redundant reduction levels when the maximum number of scalar degrees of freedom in any subproblem is known
  ([GH-1700](https://github.com/NVIDIA/warp/issues/1700)).
- Fix the device-side iteration-count array returned by `warp.optim.linear.gmres()` and restart-enabled
  `warp.optim.linear.cg()` and `warp.optim.linear.cr()` when `check_every=0` and a CUDA graph-captured cycle performs
  multiple iterations. The array now reports the actual number of
  completed solver iterations ([GH-1707](https://github.com/NVIDIA/warp/issues/1707)).
- Prevent reusable solver states from allocating device memory on every solve. States returned by
  `warp.optim.linear.cg()`, `warp.optim.linear.cr()`, `warp.optim.linear.bicgstab()`, and
  `warp.optim.linear.gmres()` with `run=False` now allocate the required memory once when created, allowing repeated
  solves during CUDA graph capture.
- Fix `warp.sparse.bsr_compress(..., topology="compact")` on CUDA treating unused trailing storage as active blocks,
  which could incorrectly append those blocks
  to the matrix's last row ([GH-1769](https://github.com/NVIDIA/warp/issues/1769)).
- Fix intermittent missing-kernel failures and cold-start hangs on the CPU after several modules are loaded
  concurrently using the `max_workers` option of `wp.force_load()`
  or `wp.load_module()` ([GH-1705](https://github.com/NVIDIA/warp/issues/1705)).
- Propagate module compilation and loading failures from parallel `wp.force_load()` and `wp.load_module()` calls
  instead of returning successfully ([GH-1749](https://github.com/NVIDIA/warp/issues/1749)).
- Prevent Warp builds that share a kernel cache from reusing CPU kernels
  compiled with a different LLVM version ([GH-1759](https://github.com/NVIDIA/warp/issues/1759)).
- Limit the symbols exported by macOS `libwarp-clang.dylib` to Warp's native API
  and required JIT-debugger symbols ([GH-1758](https://github.com/NVIDIA/warp/issues/1758)).
- Fix `wp.load_aot_module()` failing to find ahead-of-time binaries when the module already had `strip_hash=True`
  and the load call omitted `strip_hash`. Omitting the argument now preserves the existing module setting
  instead of resetting it to `False` ([GH-1730](https://github.com/NVIDIA/warp/issues/1730)).
- Fix kernels using lambdas or other Python callables with `wp.map()` or `wp.utils.create_warp_function()` being
  recompiled in every new process. Generated callable identities are now stable across processes, allowing persistent
  kernel cache reuse and preventing redundant cache entries ([GH-1696](https://github.com/NVIDIA/warp/issues/1696)).
- Improve persistent CUDA compilation-cache reuse across processes when kernels are
  discovered in different orders ([GH-1738](https://github.com/NVIDIA/warp/issues/1738)).
- Fix kernel build failures being reported only once; later launches
  now report the same error ([GH-1713](https://github.com/NVIDIA/warp/issues/1713)).
- Fix `wp.Tape.backward()` failing with CUDA error 719 for tile kernels in debug mode when the same module also
  contained `wp.float16` or `wp.bfloat16` vector or matrix code, even if that code
  was never launched ([GH-1809](https://github.com/NVIDIA/warp/issues/1809)).
- Fix `wp.autograd.gradcheck()` and `wp.autograd.jacobian_fd()` producing incorrect results for Python functions
  that mutate array inputs, and prevent `wp.autograd.jacobian()` from leaving those inputs modified. All three
  functions now accept `restore_inputs`, which defaults to `True` and restores top-level Warp array inputs before each
  evaluation and before returning ([GH-1726](https://github.com/NVIDIA/warp/issues/1726)).
- Fix autograd utilities mishandling `enable_backward=False`: `warp.autograd.jacobian()` now rejects kernels disabled
  at either module or kernel scope, `warp.autograd.gradcheck_tape()` skips them, and `warp.autograd.jacobian_fd()`
  works with backward-disabled kernels because it uses only
  forward launches ([GH-1718](https://github.com/NVIDIA/warp/issues/1718)).
- Fix kernel compilation failures in `wp.autograd.gradcheck()`, `wp.autograd.jacobian_fd()`, and
  `wp.autograd.gradcheck_tape()` when input and output arrays use different floating-point precisions, such as
  `wp.float32` inputs with a `wp.float64` output ([GH-1726](https://github.com/NVIDIA/warp/issues/1726)).
- Allow `wp.fabricarray` and `wp.indexedfabricarray` values
  to be used as fields in `@wp.struct` types ([GH-1818](https://github.com/NVIDIA/warp/issues/1818)).
- Raise a `TypeError` when a Warp array assigned to an `@wp.struct` field does not match the dimensionality
  declared by the field's annotation. This applies to regular, indexed, Fabric, and indexed Fabric arrays.
- Reject one-dimensional launch extents greater than `2**31` when a kernel uses scalar `wp.tid()`,
  preventing the signed 32-bit thread index from wrapping. The validation applies to `wp.launch()`,
  `wp.Launch.set_dim()`, recorded launches, and JAX integration ([GH-1799](https://github.com/NVIDIA/warp/issues/1799)).
- Improve CUDA shared-memory overflow errors for tile kernels launched with `wp.launch_tiled()`. Errors now report the
  kernel's usable dynamic shared-memory budget and the relevant `block_dim`, and appear on every failed launch instead
  of degrading to a generic CUDA error after the first attempt ([GH-1701](https://github.com/NVIDIA/warp/issues/1701)).
- Fix `wp.capture_begin(..., apic=False)` causing some host applications to retain caller frames
  and large caller-owned objects after the first CUDA graph capture. Warp now loads its API Capture (APIC)
  implementation for CUDA captures only when `apic=True` ([GH-1829](https://github.com/NVIDIA/warp/issues/1829)).

### Documentation

- Add a guide to reducing compilation and startup time, covering measurement, cache reuse, module organization,
  parallel and ahead-of-time compilation, and development-time tradeoffs
  ([GH-1499](https://github.com/NVIDIA/warp/issues/1499)).
- Document safe `wp.Tape` integration in custom `torch.autograd.Function` implementations,
  including zero-copy tensor aliasing, external gradient-buffer ownership, repeated backward calls, `gradcheck`,
  and CUDA stream handling ([GH-1737](https://github.com/NVIDIA/warp/issues/1737)).
- Correct the differentiability guide's workaround for dynamic loops in `@wp.func`. Return loop accumulators
  to the calling kernel, and perform operations whose derivatives depend on their final values there,
  to avoid incorrect gradients ([GH-1754](https://github.com/NVIDIA/warp/issues/1754)).
- Document how `wp.config.launch_array_access_mode` controls cross-device Warp array validation for kernel launches.
  Explain why the default `RELAXED` mode can allow inaccessible arrays to crash a kernel, what `CHECKED` can verify, and
  which valid cross-device accesses `STRICT` rejects ([GH-1693](https://github.com/NVIDIA/warp/issues/1693)).
- Document how Warp calculates the shared-memory requirement of tile kernels and how to restructure a kernel that
  exceeds the device limit. Cover owning versus non-owning tiles, loop unrolling, backward generation, static per-block
  reservations, and `block_dim`, and correct the
  documented overflow error ([GH-1699](https://github.com/NVIDIA/warp/issues/1699)).
- Add `warp/examples/core/example_fdtd_3d.py`, a 3-D finite-difference time-domain (FDTD) simulation of a Luneburg lens
  that collimates waves from a point source ([GH-1772](https://github.com/NVIDIA/warp/issues/1772)).
- Correct the API Capture (APIC) documentation: `wp.capture_if()` and `wp.capture_while()` require
  Python callback bodies for CPU capture and CUDA capture with `apic=True`; `wp.Graph.get_param_ptr()` returns
  a host address for CPU graphs; and `.wrp` files store an APIC operation stream rather than
  a prebuilt CUDA graph ([GH-1639](https://github.com/NVIDIA/warp/issues/1639)).
- Restore missing `Python` badges to built-in overloads that can be called from Python scope while leaving
  kernel-only overloads unmarked ([GH-1825](https://github.com/NVIDIA/warp/issues/1825)).

## [1.16.0] - 2026-08-03

### Added

- Add rebuildable NanoVDB volumes through `wp.Volume.allocate_by_tiles(..., rebuildable=True)`,
  `wp.Volume.allocate_by_voxels(..., rebuildable=True)`, and `wp.Volume.rebuild()`. Support fixed capacities, optional
  point masks, CPU execution, CUDA graph-capturable allocation and rebuilding, and in-place refreshes of rebuildable
  `warp.fem.Nanogrid` topologies. See `warp/examples/fem/example_apic_fluid.py` for a captured grid-rebuild workflow
  ([GH-1606](https://github.com/NVIDIA/warp/issues/1606)).
- Add grouped construction and queries to `wp.HashGrid` for multi-environment workloads via the optional `groups`
  argument to `wp.HashGrid.build()` and an optional trailing `group` argument to `wp.hash_grid_query()` that restricts
  traversal to points sharing the requested group ID. Use `wp.HashGrid.reserve(num_points, with_groups=True)` to record
  grouped rebuilds inside a CUDA graph without a warm-up build ([GH-1579](https://github.com/NVIDIA/warp/issues/1579)).
- Add NumPy-style slicing for tiles, including strided and reversed slices (`t[2:6, :]`, `t[:, ::2]`, `t[::-1, :]`),
  dimension-collapsing integer indices with negative-index support (`t[5, :]`, `t[-1, :]`), and slice assignment
  (`t[0:4, :] = src`). Also add `wp.tile_slice_indexed()`, which gathers elements along a single axis
  using a 1D integer index tile (`t[indices, :]`) ([GH-1176](https://github.com/NVIDIA/warp/issues/1176)).
- Add CPU support for `wp.jax_kernel()` and `wp.jax_callable()` FFI calls, with automatic dispatch between CPU and CUDA
  based on the device selected by JAX ([GH-1661](https://github.com/NVIDIA/warp/issues/1661)).
- Add an optional `block_dim` argument to `wp.jax_kernel()` for selecting the CUDA thread-block size, including for
  tile kernels and their generated adjoint launches ([GH-1436](https://github.com/NVIDIA/warp/issues/1436)).
- **Experimental:** Add APIC support for capturing and replaying `wp.utils.array_sum()` and `wp.utils.array_inner()`
  on CPU and CUDA ([GH-1663](https://github.com/NVIDIA/warp/issues/1663)).
- **Experimental:** Add live CPU graph capture and replay for `wp.HashGrid.build()`, `wp.Bvh.refit()`, and
  `wp.Bvh.rebuild()`. These captures are replay-only and cannot be saved with `wp.capture_save()`
  ([GH-1664](https://github.com/NVIDIA/warp/issues/1664), [GH-1665](https://github.com/NVIDIA/warp/issues/1665)).
- Add `wp.quat_twist_angle_signed()` to recover the signed rotational coordinate represented by a quaternion
  ([GH-1631](https://github.com/NVIDIA/warp/issues/1631)).
- Add `wp.cuda_profiler_start()`, `wp.cuda_profiler_stop()`, and the `wp.ScopedCudaProfiler` context manager to
  control CUDA profiler data collection from Python (equivalent to `cuProfilerStart`/`cuProfilerStop`) for an
  external profiler's capture range. They accept an optional `device` argument and act on that device's current CUDA
  context ([GH-1596](https://github.com/NVIDIA/warp/issues/1596)).
- Add gradient support for the out-of-place `wp.tile_lower_solve()` with vector and matrix right-hand sides,
  enabling it in backward passes ([GH-1378](https://github.com/NVIDIA/warp/issues/1378)).
- Add `wp.Stream.is_blocking` to report whether a CUDA stream is blocking
  ([GH-1618](https://github.com/NVIDIA/warp/issues/1618)).

### Deprecated

- Defer removal of the deprecated `warp.jax_experimental` namespace, its legacy custom-call `jax_kernel()`,
  and its graph-cache getter and setter APIs from Warp 1.16 to Warp 1.18, allowing more time to migrate.
- Deprecate the per-environment sequence form of `warp.fem.Nanogrid.from_environment_voxels()` and
  `warp.fem.AdaptiveNanogrid.from_environment_voxels()`; pass flat `points`, `cell_levels` where applicable,
  `point_envs`, and `env_count` instead ([GH-1606](https://github.com/NVIDIA/warp/issues/1606)).
- Deprecate `warp.sparse.BsrMatrix.copy_nnz_async()`; use `warp.sparse.BsrMatrix.notify_nnz_changed()` instead
  ([GH-987](https://github.com/NVIDIA/warp/issues/987)).

### Changed

- Speed up repeated `@wp.kernel(module="unique")` declarations from factory functions by roughly 2× in microbenchmarks,
  whether the resulting kernels are identical or specialized with different captured values
  ([GH-1486](https://github.com/NVIDIA/warp/issues/1486)).
- Render `repr()` of array type annotations in their subscript form (such as `wp.array4d[wp.uint32]`) so that it matches
  the written annotation and can be evaluated back to the same annotation, instead of the previous
  `wp.array(dtype=..., ndim=...)` form. Warp array return types now read more naturally in Sphinx-generated API
  documentation ([GH-1628](https://github.com/NVIDIA/warp/issues/1628)).
- Improve diagnostics for array copy, texture copy, array reshape/view, and unsupported DLPack source-device errors by
  reporting the relevant shapes, data types, channels, or device identifiers
  ([GH-1644](https://github.com/NVIDIA/warp/issues/1644)).

### Fixed

- Fix unbounded memory growth when repeatedly launching identical kernels created by a factory or closure
  ([GH-1589](https://github.com/NVIDIA/warp/issues/1589)).
- Fix an illegal memory access on CUDA when a variable is reassigned inside nested `if`/`else` branches
  ([GH-1574](https://github.com/NVIDIA/warp/issues/1574)).
- Fix kernel launches using stale deterministic launch metadata after switching a module's `deterministic` mode,
  which could execute consumed-return counter atomics twice or crash the process
  ([GH-1637](https://github.com/NVIDIA/warp/issues/1637)).
- Fix incorrect code generation when an index from an unrolled `range()` loop is reused by a later `while` or dynamic
  `for` loop. Assignments to the reused index now carry across iterations, including when it is first re-declared
  (e.g., `i = int(0)`), instead of being silently discarded ([GH-1534](https://github.com/NVIDIA/warp/issues/1534)).
- Fix Python-scope calls to user-defined `@wp.func` functions when passing a Warp function to a `wp.Function` parameter
  ([GH-1648](https://github.com/NVIDIA/warp/issues/1648)).
- Fix tuple-unpacking assignments to `wp.ref[T]` parameters (e.g., `x, y = a, b`) so they update the caller's storage
  instead of raising a type error ([GH-1581](https://github.com/NVIDIA/warp/issues/1581)).
- Fix `warp.optim.Adam.set_params()` and `warp.optim.SGD.set_params()` to preserve compatible optimizer state.
  This covers repeated calls with `wp.float16` Adam parameters and parameters moved between devices
  ([GH-1593](https://github.com/NVIDIA/warp/issues/1593), [GH-1615](https://github.com/NVIDIA/warp/issues/1615)).
- Fix gradients being silently zeroed when the same `@wp.func` helper is used by both backward-enabled and
  backward-disabled kernels in a module.
- Fix potential illegal GPU memory accesses when a `@wp.func_grad` or `@wp.func_replay` function needs more shared
  memory than the corresponding forward function ([GH-1646](https://github.com/NVIDIA/warp/issues/1646)).
- Fix batched iterative linear solvers to ignore inactive trailing degrees of freedom beyond the final batch offset
  ([GH-1608](https://github.com/NVIDIA/warp/issues/1608)).
- Fix Jacobian and gradient-check plotting for Python functions and Warp kernels in `wp.autograd.jacobian()`,
  `wp.autograd.jacobian_fd()`, and `wp.autograd.gradcheck()` ([GH-1672](https://github.com/NVIDIA/warp/issues/1672)).
- Fix `wp.tile_matmul()` returning incorrect results on the MathDx path when an operand is a strided tile, such as a
  `wp.tile_view()` into a wider tile ([GH-1667](https://github.com/NVIDIA/warp/issues/1667)).
- Fix `wp.tile_load_indexed()` reading out of bounds for negative gather indices. Negative indices now yield zero,
  matching indices past the end of the axis and allowing `-1` to serve as a padding sentinel
  ([GH-1653](https://github.com/NVIDIA/warp/issues/1653)).
- Fix `wp.func_grad()` raising `KeyError: 'output_arch'` when defining a custom gradient for a function that uses
  `wp.tile_matmul()` or other MathDx tile built-ins ([GH-1668](https://github.com/NVIDIA/warp/issues/1668)).
- Fix heap corruption during APIC graph capture of `wp.sparse.bsr_set_transpose()` with `topology="padded"` when the
  destination has insufficient row capacity ([GH-1630](https://github.com/NVIDIA/warp/issues/1630)).
- Fix CUDA graph capture of `warp.fem.make_space_partition()` for multi-environment spaces with
  `environment_first=True` and `max_node_count` set ([GH-1607](https://github.com/NVIDIA/warp/issues/1607)).
- Fix premature deallocation of arrays from a parent CUDA graph when their final reference is dropped while recording
  a `wp.capture_if()` or `wp.capture_while()` body graph ([GH-1641](https://github.com/NVIDIA/warp/issues/1641)).
- Fix APIC graph loading to reject malformed `.wrp` files containing duplicate memory records or truncated initial data,
  preventing out-of-bounds memory access.
- Fix `wp.bvh_get_group_root()` and `wp.mesh_get_group_root()` returning roots that let queries traverse later groups
  when group IDs are sparse ([GH-1612](https://github.com/NVIDIA/warp/issues/1612)).
- Fix compilation failures in `warp.fem.lookup()` with `wp.float64` geometries
  ([GH-1660](https://github.com/NVIDIA/warp/issues/1660)).
- Fix `make_node_coords_in_element()` returning `None` in Warp FEM kernels for `SquareNedelecFirstKindShapeFunctions`
  and `SquareRaviartThomasShapeFunctions` ([GH-1685](https://github.com/NVIDIA/warp/issues/1685)).
- Fix `wp.from_dlpack()` rejecting standards-conformant 8-bit Boolean tensors
  ([GH-1619](https://github.com/NVIDIA/warp/issues/1619)).
- Fix `wp.quat_twist_angle()` losing precision for small `wp.float32` rotations
  ([GH-1631](https://github.com/NVIDIA/warp/issues/1631)).
- Fix CPU kernel compilation failures for exponentiation with power-of-two bases on some Windows on Arm systems
  ([GH-1562](https://github.com/NVIDIA/warp/issues/1562)).
- Fix kernel compilation failures on Windows systems without long-path support when using a custom cache location set
  through `wp.config.kernel_cache_dir` or `WARP_CACHE_PATH`.
- Fix CPU precompiled-header handling for LLVM 22 and modules with different `cpu_compiler_flags`.
  Compatible headers are reused, while differing flags receive separate headers,
  avoiding repeated full compilation and Clang target-feature errors
  ([GH-1658](https://github.com/NVIDIA/warp/issues/1658), [GH-1649](https://github.com/NVIDIA/warp/issues/1649)).

### Documentation

- Reorganize the documentation around the Programming Model and Execution and Performance guides, place the Language
  Reference and API Reference alongside the User Guide, and consolidate memory-management guidance.
- Document how to use non-blocking CUDA streams, including those borrowed from PyTorch
  ([GH-1618](https://github.com/NVIDIA/warp/issues/1618)).
- Add distributed Jacobi solver examples using NCCL (`nccl4py`) and NVSHMEM (`nvshmem4py`)
  for nearest-neighbor halo exchange
  ([GH-1576](https://github.com/NVIDIA/warp/issues/1576), [GH-1582](https://github.com/NVIDIA/warp/issues/1582)).
- Clarify that `wp.tile_matmul()` supports only real floating-point tiles: remove the unsupported `vec2h`, `vec2f`, and
  `vec2d` complex types from its documentation, and report a targeted error when complex tiles are passed
  ([GH-1682](https://github.com/NVIDIA/warp/issues/1682)).

## [1.15.0] - 2026-07-07

### Added

- Add a deterministic execution mode for supported atomic operations, removing the run-to-run variation that
  floating-point atomics normally introduce. Enable it process-wide with `wp.config.deterministic` or per module
  via the `"deterministic"` module option, using `wp.DeterministicMode.RUN_TO_RUN` for bit-exact repeatable
  results on the same GPU, or `wp.DeterministicMode.GPU_TO_GPU` to also target consistency across GPU
  architectures. It covers the two common atomic patterns: accumulating values into array elements, and using
  an atomic counter to hand out unique slot indices. It extends to the reductions Warp generates for backward
  passes and custom adjoints. Counters used for slot allocation cannot be replayed automatically during a
  backward pass, so Warp raises an error rather than risk misplaced gradients; supply a custom replay function
  to differentiate through them. Raise `wp.config.deterministic_max_records` if a kernel needs a larger
  per-thread record limit ([GH-1443](https://github.com/NVIDIA/warp/issues/1443)).
- Add `wp.ref[T]` parameter annotation for `@wp.func` and `@wp.func_native`, enabling explicit pass-by-reference
  semantics for scalar, vector, matrix, quaternion, and struct types. Mutations to a `wp.ref[T]` parameter are visible
  in the caller's storage without a return value. Add `wp.address_of(expr) -> wp.uint64` for obtaining a raw pointer
  to an addressable expression for use with native snippets, and allow `@wp.func_native` ref-parameter functions to
  provide manual adjoints with `adj_snippet` ([GH-1277](https://github.com/NVIDIA/warp/issues/1277)).
- Add support for `wp.Function`-typed parameters in user-defined `@wp.func` functions, allowing user-defined Warp
  functions and simple built-in Warp functions such as `wp.sin()` and `wp.min()` to be used as function targets from
  kernels or other functions, including through defaults ([GH-1424](https://github.com/NVIDIA/warp/issues/1424)).
- **Experimental:** Add mipmap (texture level-of-detail) support to `wp.Texture1D`, `wp.Texture2D`, and `wp.Texture3D`
  via the new `num_mip_levels` and `mip_filter_mode` constructor parameters, and allow `wp.texture_sample()` to accept
  an optional trailing `lod` argument for controlling sampled detail level
  ([GH-1409](https://github.com/NVIDIA/warp/issues/1409)).
- Add `wp.CudaManagedAllocator()` for explicit CUDA managed-memory arrays. CPU kernels can use managed arrays as an
  opt-in path to read and write CUDA managed-memory allocations through Unified Memory on systems where CUDA reports
  compatible managed-memory access, while Warp CUDA arrays backed by non-managed memory still need explicit CPU
  copies. Use `wp.array.memory_kind` to inspect whether an array is backed by host, pinned host, CUDA device, CUDA
  mempool, or CUDA managed memory. Preallocated managed arrays work in CUDA graph captures, but capture-time
  allocations remain unsupported ([GH-1523](https://github.com/NVIDIA/warp/issues/1523)).
- **Experimental:** Extend APIC capture and replay on CPU and CUDA so saved graphs replay contiguous array fills,
  scanning, sorting, run-length encoding, supported sparse BSR operations, and reusable launches created with
  `wp.launch(..., record_cmd=True)` from current inputs. Also replay CUDA conditional graph nodes created with
  `wp.capture_if()` and `wp.capture_while()`, as well as adjoint launches
  ([GH-1431](https://github.com/NVIDIA/warp/issues/1431)).
- Add `@wp.kernel(grid_stride=False)` (and the `"default_grid_stride"` module option / `wp.config.default_grid_stride`
  for a whole module or process) to compile a kernel without the grid-stride loop. Removing the loop lowers per-thread
  overhead and register pressure, which can speed up launch-bound kernels; it still handles launches of any size, but
  the block count can no longer be capped, so launching such a kernel with `max_blocks > 0` raises an error pointing
  back at the grid-stride default. The default launch is unchanged
  ([GH-1270](https://github.com/NVIDIA/warp/issues/1270)).
- Expand Warp struct support across tile operations: allow `wp.tile_map()` to process struct elements and broadcast
  non-tile struct arguments; support field-wise addition, subtraction, reductions, atomic addition, and gradients
  through compatible data-movement and additive operations; and allow `wp.tile_sort()` to reorder structs as value
  payloads in the forward pass ([GH-573](https://github.com/NVIDIA/warp/issues/573)).
- **Experimental:** Add `constructor="cubql"` support to `wp.Bvh` and allow `wp.Mesh(..., bvh_constructor="cubql")` to
  use AABB, point, furthest-point, and ray queries when Warp is built with cuBQL. Grouped BVHs/meshes and mesh
  winding-number queries remain unsupported ([GH-1467](https://github.com/NVIDIA/warp/issues/1467)).
- Add row-capacity support to `warp.sparse.BsrMatrix`, including padded topology policies for topology-changing
  operations, `warp.sparse.bsr_zeros(row_capacity=...)` for reserving capacity, `warp.sparse.bsr_compress()` for
  in-place compaction, and `warp.sparse.BSR_STATUS_SUCCESS` and `warp.sparse.BSR_STATUS_ROW_CAPACITY_EXCEEDED`
  for status checks ([GH-1537](https://github.com/NVIDIA/warp/issues/1537)).
- Allow `warp.fem.integrate()` and `warp.fem.interpolate()` to assemble matrices in place via
  `warp.sparse.bsr_compress()` by passing `bsr_options={"construction": "row_compress"}`, reducing peak
  memory usage ([GH-1537](https://github.com/NVIDIA/warp/issues/1537)).
- Extend `wp.utils.array_scan()` to 64-bit scalar and vector types, and extend `wp.utils.radix_sort_pairs()` to 32- and
  64-bit signed, unsigned, and floating-point keys with 4- or 8-byte values
  ([GH-1538](https://github.com/NVIDIA/warp/issues/1538)).
- Add a `cluster_dim` option to `@wp.kernel` and a `wp.get_cuda_max_cluster_dim()` query helper for using CUDA Thread
  Block Clusters from `@wp.func_native` code ([GH-1401](https://github.com/NVIDIA/warp/issues/1401)).
- Add optional CMake source builds for `warp` and `warp-clang` with Packman-managed dependencies and support for
  parallel and incremental developer builds ([GH-1495](https://github.com/NVIDIA/warp/issues/1495)).
- Add optional AddressSanitizer support for JIT-compiled CPU kernels when Warp is built from source with
  `build_lib.py --sanitize=address`. These builds report out-of-bounds `wp.array` accesses as `heap-buffer-overflow`.
  Standard `pip` installations are unaffected ([GH-1387](https://github.com/NVIDIA/warp/issues/1387)).

### Removed

- Remove deprecated arguments from `warp.fem` APIs: `quadrature` and `domain` from `warp.fem.interpolate()`, and
  `space` from `warp.fem.make_space_partition()` and `warp.fem.make_space_restriction()`. Pass a
  `warp.fem.Quadrature` or `warp.fem.GeometryDomain` to `at` when interpolating. Use `space_topology` for partitions
  and either `space_topology` or `space_partition` for restrictions.
- Remove the deprecated, non-functional `warp.render.UsdRenderer.update_body_transforms()` method. Use supported
  `warp.render.UsdRenderer` shape-rendering methods to author time-varying USD transforms instead.

### Deprecated

- Deprecate the unused `max_verts`, `max_tris`, and `device` arguments to `wp.MarchingCubes`, the `max_verts` and
  `max_tris` arguments to `wp.MarchingCubes.resize()`, and the corresponding compatibility attributes, `id`, and
  `runtime`. They are scheduled for removal in Warp 1.19. Output arrays are dynamically sized, and extraction uses the
  input field's device. `id` and `runtime` have no replacement ([GH-1594](https://github.com/NVIDIA/warp/issues/1594)).
- Deprecate `masked=True` arguments in `warp.sparse` topology-changing operations; use `topology="masked"` instead
  ([GH-1537](https://github.com/NVIDIA/warp/issues/1537)).

### Changed

- **Breaking:** Validate the `src_offset`, `dest_offset`, and `count` arguments to `wp.copy()`, raising a clear error
  for non-integer values, negative offsets, and a negative `count` (previously a negative `count` silently copied the
  entire array). Also reject copies between contiguous arrays whose element sizes differ, matching the existing
  behavior for non-contiguous arrays ([GH-1584](https://github.com/NVIDIA/warp/issues/1584)).
- **Breaking:** Raise an error during `wp.init()` when the Warp Python package version does not match the loaded native
  libraries (`warp.dll`, `warp-clang.dll`, and platform equivalents), instead of warning and continuing. Treat missing
  or unreadable native version symbols the same way ([GH-1508](https://github.com/NVIDIA/warp/issues/1508)).
- Restore support for building Warp from source without `Python.h` and compatibility with free-threaded Python by
  reverting the `wp.float16` fast-call optimization added in Warp 1.14. Python-scope `wp.float16` conversions again use
  the `ctypes` path, with higher per-call overhead ([GH-1339](https://github.com/NVIDIA/warp/issues/1339)).
- Speed up Python-side kernel declaration, especially for `@wp.kernel(module="unique")` kernels created by factory
  functions, by avoiding repeated source inspection and redundant scans of each kernel's Python code. This reduces
  import time without changing native compilation or execution ([GH-1486](https://github.com/NVIDIA/warp/issues/1486)).
- Improve `wp.mesh_query_ray()` and `wp.mesh_query_ray_anyhit()` BVH traversal performance by visiting the nearer child
  first at each inner node, enabling earlier tightening of the closest-hit bound and more aggressive subtree pruning;
  reusing loaded node payloads across traversal stack operations; and using a faster AABB intersection path for
  non-parallel rays. These traversal changes use additional per-thread temporary storage
  ([GH-1529](https://github.com/NVIDIA/warp/issues/1529)).
- Improve debug-mode diagnostics for out-of-bounds shared and register tile indexing with coordinate-specific messages
  and CUDA device-side assertions ([GH-1483](https://github.com/NVIDIA/warp/issues/1483)).

### Fixed

- Fix `wp.init()` segfault while loading `warp-clang.so` on some Linux systems caused by aggressive symbol stripping
  ([GH-1554](https://github.com/NVIDIA/warp/issues/1554)).
- Fix CUDA kernel launch failures to raise a Python `RuntimeError` instead of only logging native CUDA stderr and
  continuing with stale outputs or gradients ([GH-1535](https://github.com/NVIDIA/warp/issues/1535)).
- Fix unary minus being silently dropped from referenced 64-bit scalar constants, such as values declared with
  `wp.constant(wp.float64(...))`, when the constant is the leading operand of a multiplication or division expression
  ([GH-1540](https://github.com/NVIDIA/warp/issues/1540)).
- Fix the gradient of `wp.copy()` when `src_offset` and `dest_offset` differ
  ([GH-1533](https://github.com/NVIDIA/warp/issues/1533)).
- Fix `wp.copy()` to honor `src_offset`, `dest_offset`, and `count` for one-dimensional non-contiguous arrays such as
  strided slices ([GH-1533](https://github.com/NVIDIA/warp/issues/1533)).
- Fix replacing a `@wp.struct` plain-array field with `None` or a non-gradient array to release stale gradient
  references ([GH-1520](https://github.com/NVIDIA/warp/issues/1520)).
- Fix `wp.mesh_query_ray()` and related functions silently missing intersections for axis-aligned rays whose origin lies
  on a BVH node's AABB slab boundary. Handle parallel slabs explicitly instead of relying on fixed epsilon inflation
  that can round away at larger `wp.float32` coordinate scales ([GH-1530](https://github.com/NVIDIA/warp/issues/1530)).
- Fix CUDA BVH refit out-of-bounds access for single-node and packed-root trees
  ([GH-860](https://github.com/NVIDIA/warp/issues/860), [GH-1506](https://github.com/NVIDIA/warp/issues/1506)).
- Fix intermittent failures when loading modules in parallel with `wp.force_load(max_workers > 1)` that could cause
  modules sharing a `@wp.func` to fail to compile or raise a `KeyError` during module loading
  ([GH-1474](https://github.com/NVIDIA/warp/issues/1474), [GH-1532](https://github.com/NVIDIA/warp/issues/1532)).
- Fix colliding LTO cache entries and stale FFT metadata by using longer cache keys and rebuilding invalid metadata
  ([GH-1511](https://github.com/NVIDIA/warp/issues/1511)).
- Fix CPU APIC capture and replay for `module="unique"` kernels, capture-time allocations, untracked host buffers,
  coexisting CPU and CUDA captures, and `warp.fem` partition node counts. Report capture state correctly and reject
  operations that cannot replay safely
  ([GH-1431](https://github.com/NVIDIA/warp/issues/1431),
  [GH-1559](https://github.com/NVIDIA/warp/issues/1559), [GH-1407](https://github.com/NVIDIA/warp/issues/1407)).
- Fix `wp.load_module()` and `wp.ScopedCapture(force_module_load=True)` after CPU launches so CUDA graph capture
  precompiles the correct CUDA kernel variant. On CUDA drivers older than 12.3 this previously raised
  `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`; on newer drivers it silently recompiled inside the capture window
  ([GH-564](https://github.com/NVIDIA/warp/issues/564)).
- Fix CUDA graph capture for contiguous `wp.array.fill_()` calls on `wp.bool`, `wp.int8`, and `wp.uint8` arrays
  ([GH-1525](https://github.com/NVIDIA/warp/issues/1525)).
- Fix binding a Warp function to a kernel-local variable, so patterns like `f = my_func`, `f = module.my_func`,
  assigning a `wp.static(...)` function result to `f`, and `wp.grad(f)` where `f` is such a local now compile and call
  correctly instead of failing during code generation. Rebinding a function-valued local to a different function or
  to a non-function value raises a clear error ([GH-1423](https://github.com/NVIDIA/warp/issues/1423)).
- Fix `wp.tile_dot()` compilation failure for scalar `wp.float64` and `wp.float16` tiles, which previously narrowed
  the result to `float` and mismatched the inferred result type ([GH-1563](https://github.com/NVIDIA/warp/issues/1563)).
- Fix parameterized `@wp.func(...)` decorators, such as `@wp.func(module="unique")`, in directly executed scripts to
  register successfully instead of raising `AttributeError` during decoration
  ([GH-1544](https://github.com/NVIDIA/warp/issues/1544)).
- Fix CUDA graph capture on CUDA contexts not previously seen by Warp by initializing memory-pool state before capture
  begins ([GH-1431](https://github.com/NVIDIA/warp/issues/1431)).
- Fix `@wp.overload` kernel stubs defined in nested scopes to register correctly instead of raising
  `IndentationError` ([GH-1557](https://github.com/NVIDIA/warp/issues/1557)).
- Fix `wp.array[...]`-style subscript annotations to allow for PEP 604 unions (for example, `wp.array[float] | float`)
  on Python methods ([GH-1548](https://github.com/NVIDIA/warp/issues/1548)).
- Fix Clang CUDA compilation failures so they report immediately instead of surfacing later as downstream CUDA module
  load errors ([GH-1325](https://github.com/NVIDIA/warp/issues/1325)).
- Fix `wp.Tape.record_scope_end()` to raise a clear error for unmatched scope ends and preserve nested non-empty tape
  visualization scopes ([GH-1515](https://github.com/NVIDIA/warp/issues/1515)).
- Fix kernels with non-`None` return annotations to raise a clear error instead of silently ignoring the annotation.
  Write results to output arguments and omit the return annotation or use `-> None`
  ([GH-1471](https://github.com/NVIDIA/warp/issues/1471)).
- Fix rebinding a kernel-local variable that holds `wp.grad()` to a non-gradient value to raise a clear code-generation
  error instead of an internal `AttributeError` ([GH-1487](https://github.com/NVIDIA/warp/issues/1487)).

### Documentation

- Document the tiled kernel patterns that diverge between CPU and CUDA under the forced CPU `block_dim=1`, along with
  portable workarounds ([GH-1580](https://github.com/NVIDIA/warp/issues/1580)).

## [1.14.0] - 2026-06-01

### Added

- Extend APIC graph capture on CPU to replay backward (adjoint) kernel launches, tile-using kernels, kernels with
  parameters of any size, and `@wp.struct` / `wp.indexedarray` launch arguments that reference Warp array data,
  gradient buffers, or `wp.indexedarray` indices
  ([GH-1431](https://github.com/NVIDIA/warp/issues/1431)).
- Add multi-environment support to `warp.fem`: colocated `Grid2D`/`Grid3D` and packed `Nanogrid`/`AdaptiveNanogrid`
  geometries with environment-aware lookup and `PicQuadrature` environment indices, per-cell environment metadata for
  unstructured FEM meshes with grouped-BVH lookup and nonconforming field evaluation, and environment-first space
  partitions for batched solves plus a multi-environment APIC fluid example
  ([GH-1407](https://github.com/NVIDIA/warp/issues/1407)).
- Add pluggable logging infrastructure: pass a custom logger object with `debug()`, `info()`, `warning()`, and
  `error()` methods to `wp.set_logger()`, or scope it temporarily with `wp.ScopedLogger`. `wp.Logger` documents
  this interface. `wp.config.log_level` controls the global verbosity threshold and can be scoped temporarily with
  `wp.ScopedLogLevel`. All Python-side diagnostic output emitted by Warp now routes through the configured logger
  ([GH-1315](https://github.com/NVIDIA/warp/issues/1315), [GH-1434](https://github.com/NVIDIA/warp/issues/1434)).
- Add reusable solver functors for `warp.optim.linear.cg()`, `warp.optim.linear.cr()`,
  `warp.optim.linear.bicgstab()`, and `warp.optim.linear.gmres()`. Passing `run=False` returns a state object
  that preallocates solver temporary buffers and can be reused for repeated solves with matching shape, dtype, and
  device, plus the same batch layout for batched operators. This avoids per-call allocation overhead and enables use
  in CUDA subgraphs ([GH-1391](https://github.com/NVIDIA/warp/issues/1391)).
- Add batched-input support to `warp.optim.linear` solvers: a `warp.optim.linear.LinearOperator` built with
  `batch_offsets` partitions the DOF vector into independent subproblems that are all solved in a single launch
  sequence, with per-batch convergence checks ([GH-1391](https://github.com/NVIDIA/warp/issues/1391)).
- Add `wp.tile_fft()` and `wp.tile_ifft()` (and their adjoints) on CPU and on GPU builds without libmathdx.
  CPU supports any power-of-two FFT length and non-power-of-two FFT lengths up to 4096 elements. The GPU fallback
  used without libmathdx, or selected with `wp.config.enable_mathdx_fft=False` or module option
  `"enable_mathdx_fft": False`, requires a power-of-two FFT length divisible by `block_dim`, trading runtime
  performance for faster kernel compile times ([GH-1396](https://github.com/NVIDIA/warp/issues/1396)).
- Add cooperative GPU scalar fallbacks for `wp.tile_cholesky()`, `wp.tile_cholesky_solve()`,
  `wp.tile_lower_solve()`, and `wp.tile_upper_solve()` (and their in-place variants) and for the
  `wp.tile_cholesky()` adjoint on GPU builds without libmathdx. The fallback can also be selected on GPU builds
  with libmathdx through `wp.config.enable_mathdx_solver=False` or module option `"enable_mathdx_solver": False`
  ([GH-1402](https://github.com/NVIDIA/warp/issues/1402)).
- Add the `wp.copysign()` built-in function to copy one floating-point value's sign onto another value's magnitude,
  matching C `copysign()` ([GH-1444](https://github.com/NVIDIA/warp/issues/1444)).
- Add `wp.tile_empty()` to allocate an uninitialized register or shared-memory tile when every element will be
  overwritten before it is read, avoiding the initialization cost of `wp.tile_zeros()`. Use `wp.tile_zeros()` for
  accumulators or partial writes ([GH-1312](https://github.com/NVIDIA/warp/issues/1312)).
- Add adjoints for `wp.curlnoise()` in 2D, 3D, and 4D, so gradients now propagate through curl-noise force fields.
  Previously, differentiating through `wp.curlnoise()` produced zero gradients
  ([GH-1012](https://github.com/NVIDIA/warp/issues/1012)).
- Expose CUDA graph capture modes via `wp.CaptureMode`, `wp.ScopedCapture`, and `wp.capture_begin()`. Users can
  select `wp.CaptureMode.GLOBAL`, `wp.CaptureMode.THREAD_LOCAL` (the default), or `wp.CaptureMode.RELAXED` to
  control how CUDA handles capture-unsafe runtime calls during graph capture
  ([GH-1410](https://github.com/NVIDIA/warp/issues/1410)).
- Add `build_lib.py --use-dynamic-cuda` for source builds that should link Warp's native library against shared
  CUDA libraries instead of embedding them statically. The corresponding shared libraries must be present at runtime
  ([GH-1334](https://github.com/NVIDIA/warp/issues/1334)).
- Add `build_lib.py --sanitize=<name>` for source builds of Warp's native libraries, enabling AddressSanitizer
  instrumentation for `warp.dll` and `warp-clang.dll`
  ([GH-1387](https://github.com/NVIDIA/warp/issues/1387)).

### Deprecated

- Deprecate `warp.jax_experimental` in favor of top-level `warp` JAX APIs. Migrate
  `warp.jax_experimental.jax_kernel()` to `warp.jax_kernel()`, `warp.jax_experimental.jax_callable()` to
  `warp.jax_callable()`, and `warp.jax_experimental.GraphMode` to `warp.JaxCallableGraphMode`.
  `warp.jax_experimental.ModulePreloadMode` is also available as `warp.JaxModulePreloadMode`. The
  `get_jax_callable_default_graph_cache_max()` and `set_jax_callable_default_graph_cache_max()` helpers are also
  deprecated. Pass `graph_cache_max` to `warp.jax_callable()` or update the returned callable's `graph_cache_max`
  attribute instead. `warp.jax_callable()` defaults to `graph_cache_max=32`. Pass `graph_cache_max=None` for an
  unlimited graph cache. `warp.jax_experimental` will be removed in Warp 1.16
  ([GH-1370](https://github.com/NVIDIA/warp/issues/1370)).
- Deprecate `warp.config.verbose` and `warp.config.quiet` in favor of `warp.config.log_level`. Reading or setting
  either flag continues to work during the deprecation window and now emits a one-time `DeprecationWarning`.
  `warp.config.verbose_warnings` is unaffected and continues to control whether warning output includes the source
  location ([GH-1315](https://github.com/NVIDIA/warp/issues/1315)).
- Deprecate `wp.HashGridQueryH` and `wp.HashGridQueryD`. Use `wp.HashGridQuery` instead. The legacy runtime aliases
  remain available during the deprecation period for compatibility, but public stubs now expose only
  `wp.HashGridQuery`, so type annotations should migrate ([GH-1452](https://github.com/NVIDIA/warp/issues/1452)).
- Defer until Warp 1.15 the scheduled removal of the deprecated `quadrature` and `domain` arguments of
  `warp.fem.interpolate()`, and the `space` argument of `warp.fem.make_space_restriction()` and
  `warp.fem.make_space_partition()`.

### Changed

- **Breaking:** Update APIC graph serialization to support `wp.indexedarray` launch parameters and `@wp.struct`
  arguments containing arrays in `.wrp` files. Files saved by Warp 1.13 use the old `.wrp` format and must be
  recaptured. Native APIC C/C++ API users must update code that includes `apic.h` to declare APIC handles as
  explicit C/C++ pointers, such as `APICState*` and `APICGraph*`, instead of the old pointer-typedef style
  ([GH-1431](https://github.com/NVIDIA/warp/issues/1431)).
- **Breaking:** Change `warp.fem.PicQuadrature()` and `warp.fem.make_space_partition()` positional signatures for
  multi-environment FEM support. `PicQuadrature()` now accepts `env_indices` before `requires_grad`, while
  `make_space_partition()` accepts `environment_first` before the now-keyword-only `device` and `temporary_store`.
  Pass existing `requires_grad`, `device`, and `temporary_store` arguments by keyword to preserve behavior
  ([GH-1407](https://github.com/NVIDIA/warp/issues/1407)).
- Allow GPU kernels to receive CPU arrays on systems where the GPU reports direct pageable CPU memory access, enabling
  zero-copy launches on systems with Heterogeneous Memory Management (HMM) or Address Translation Services (ATS). Add
  `wp.can_access()` and `wp.config.LaunchArrayAccessMode`. Use `wp.config.launch_array_access_mode` to select relaxed,
  strict, or checked pre-launch diagnostics on mixed-device array launches
  ([GH-1461](https://github.com/NVIDIA/warp/issues/1461)).
- Reduce `wp.tid()` overhead in generated kernels by specializing launch-bounds handling for the number of indices a
  kernel reads. Existing behavior is preserved when a kernel unpacks fewer `wp.tid()` indices than the launch provides:
  extra trailing launch dimensions still run additional threads that reuse the same returned leading indices
  ([GH-1270](https://github.com/NVIDIA/warp/issues/1270)).
- **Breaking for type checkers:** Consolidate the documented `wp.HashGrid` query API around `wp.HashGridQuery`.
  Query objects returned by `wp.hash_grid_query()` now appear as `wp.HashGridQuery` in generated docs and stubs
  regardless of the grid coordinate precision. Public stubs no longer expose `wp.HashGridQueryH` or
  `wp.HashGridQueryD`, though the runtime aliases remain available during the deprecation period
  ([GH-1452](https://github.com/NVIDIA/warp/issues/1452)).
- Allow `launch_dims` to be specified when `enable_backward=True` in `warp.jax_kernel()` and
  `warp.jax_experimental.jax_kernel()` ([GH-1380](https://github.com/NVIDIA/warp/issues/1380)).
- Improve the non-libmathdx GPU fallback for differentiated `wp.tile_cholesky()` by replacing the previous thread-0
  scalar adjoint with a cooperative shared-memory implementation that mirrors the libmathdx adjoint and distributes work
  across the CUDA block. This keeps the fallback usable when libmathdx is unavailable or `enable_mathdx_solver=False`.
  The tradeoff is two per-block scratch tiles (`__shared__ T[n*n]`, 16 KiB at `n=32` and 64 KiB at `n=64` for
  `float64`), so large differentiated Cholesky tiles can exceed shared-memory limits that previously allowed them
  ([GH-1402](https://github.com/NVIDIA/warp/issues/1402)).
- Reduce Python-scope overhead for converting `wp.float16` values to and from Python `float` by using a native
  Python C API fast-call path. This optimization is why Linux source builds now require `Python.h`
  ([GH-1339](https://github.com/NVIDIA/warp/issues/1339)).
- Clean up autodiff handling for built-ins that intentionally do not support gradients: remove native no-op placeholder
  adjoints and prevent `wp.map()` / `wp.tile_map()` from attempting backward passes for non-differentiable mapped
  callables such as integer bitwise operations ([GH-988](https://github.com/NVIDIA/warp/issues/988)).
- **Breaking:** Require Python development headers (`Python.h`) when building from source on Linux. Warp now compiles
  a native fast-call extension that uses the Python C API for `wp.float16` conversions, bypassing the previous
  `ctypes` path to lower per-conversion overhead. On Linux, install the distribution package that provides
  `Python.h` (for example, `python3-dev` / `libpython3-dev` on Debian or Ubuntu) if the build reports missing
  headers ([GH-1339](https://github.com/NVIDIA/warp/issues/1339)).
- Change Linux/macOS debug builds from source to use `-Og -g` for the native library instead of
  `-O0 -g -fkeep-inline-functions`. This enables debug-friendly optimizations, restores `-Wuninitialized` dataflow
  analysis, and avoids leaking unused inline function bodies from `<Python.h>`
  ([GH-1414](https://github.com/NVIDIA/warp/issues/1414)).

### Fixed

- Fix `wp.min()`, `wp.max()`, `wp.clamp()`, `wp.atomic_min()`, and `wp.atomic_max()` on float arguments to use
  NaN-as-missing semantics matching C `fmin()` / `fmax()`: the operation returns the non-NaN operand when exactly one
  is NaN, and NaN only when both are NaN. Vector reductions and `wp.argmin()` / `wp.argmax()` skip NaN slots. Adjoint
  and atomic variants are updated consistently to route gradients to whichever operand the forward picked. Integer
  overloads are unchanged ([GH-1376](https://github.com/NVIDIA/warp/issues/1376)).
- Fix APIC backward replay for loaded `.wrp` graphs so output gradients and retained gradients are preserved and used
  the same way as in a normal `wp.Tape().backward()` call. Older `.wrp` format versions now fail fast instead of
  being misparsed ([GH-1431](https://github.com/NVIDIA/warp/issues/1431)).
- Fix assorted APIC capture issues involving zero-length arrays, `wp_apic_end_recording(NULL)`, asynchronous parameter
  updates, and vector and small scalar parameters. `wp.utils.array_scan()` during CPU APIC capture now raises
  `NotImplementedError` instead of producing stale replay output
  ([GH-1431](https://github.com/NVIDIA/warp/issues/1431)).
- Fix Warp warning emission overriding user warning filters, making deprecation warnings unsuppressible via
  `warnings.filterwarnings()` ([GH-1315](https://github.com/NVIDIA/warp/issues/1315)).
- Fix adjoint computation for in-place composite-component writes on arrays. Writes of the form `arr[i].y = rhs`,
  `arr[i].field = rhs` (scalar struct field), `m[i][r, c] = rhs`, `t[i].p = v`, `t[i].q = q`, and
  `state[i].position = rhs` (composite-valued struct field) now correctly propagate gradients instead of silently
  dropping them ([GH-583](https://github.com/NVIDIA/warp/issues/583),
  [GH-248](https://github.com/NVIDIA/warp/issues/248), [GH-1174](https://github.com/NVIDIA/warp/issues/1174)).
- Fix autodiff metadata so unsupported gradients no longer appear to be implemented for APIs such as vector
  `wp.sign()`, `wp.volume_sample_i()`, and the 4-D `wp.atomic_exch()` overload
  ([GH-1466](https://github.com/NVIDIA/warp/issues/1466)).
- Stabilize `wp.closest_point_edge_edge()` at near-parallel configurations. Forward output is unchanged for
  well-conditioned inputs and is now well-defined (and gradient-stable) for near-parallel edges, where it could
  previously return geometrically valid but unstable barycentric weights
  ([GH-1437](https://github.com/NVIDIA/warp/issues/1437)).
- Fix tile byte-offset overflow in `wp.tile_load()`, `wp.tile_store()`, and indexed tile operations for arrays larger
  than 2 GiB. The fix uses 64-bit address arithmetic for tile global-memory accesses, which may slightly increase
  address-calculation overhead in tile-heavy kernels ([GH-1422](https://github.com/NVIDIA/warp/issues/1422)).
- Fix assigning tile variables between register and shared storage in both directions, including pipelined
  `wp.tile_matmul()` kernels, and correct the corresponding adjoints
  ([GH-1439](https://github.com/NVIDIA/warp/issues/1439), [GH-1440](https://github.com/NVIDIA/warp/issues/1440)).
- Fix cuBQL mesh BVH construction and refit on CUDA devices without memory pool support
  ([GH-1430](https://github.com/NVIDIA/warp/issues/1430)).
- Fix `wp.map()` and `wp.utils.create_warp_function()` failing with `IndentationError` for lambda expressions split
  across multiple parenthesized lines, such as formatter-wrapped expressions
  ([GH-1351](https://github.com/NVIDIA/warp/issues/1351)).
- Reject `wp.bfloat16` `out` tiles in `wp.tile_matmul()`. The underlying libmathdx GEMM backend requires `out` to be
  `wp.float16`, `wp.float32`, or `wp.float64`. When the backward pass is enabled, `wp.bfloat16` `a` and `b` tiles are
  also rejected because the backward pass uses them as accumulators for `adjA` and `adjB`. Set `enable_backward=False`
  on the kernel's module if gradients are not needed ([GH-1427](https://github.com/NVIDIA/warp/issues/1427)).
- Fix `wp.array.fill_()` performing temporary device allocations for common fill values, which broke CUDA graph
  composability. Oversized fill values still fall back to the previous staging path
  ([GH-1412](https://github.com/NVIDIA/warp/issues/1412)).
- Fix a memory leak with retained graph allocations ([GH-1429](https://github.com/NVIDIA/warp/issues/1429)).
- Fix a data race in `wp.ScopedMemoryTracker.report()` that could corrupt the report when called concurrently from
  multiple threads ([GH-1415](https://github.com/NVIDIA/warp/issues/1415)).
- Fix Python-side memory growth when repeatedly declaring equivalent `module="unique"` kernels that depend on other
  Warp functions ([GH-1462](https://github.com/NVIDIA/warp/issues/1462)).
- Suppress the `+avx10.1-256` "invalid feature combination" warning emitted on every CPU kernel compile on Intel
  Granite Rapids hosts ([GH-1426](https://github.com/NVIDIA/warp/issues/1426)).

### Documentation

- Remove stale tutorial notebooks from the repository. The maintained tutorials remain linked from the documentation,
  and concise examples now cover the useful notebook snippets in the Sphinx docs.

## [1.13.0] - 2026-05-04

### Added

- **Experimental**: Add graph-capture serialization (APIC) and CPU replay. Operations recorded
  during `wp.capture_begin()`/`wp.capture_end()` can be serialized to `.wrp` files via
  `wp.capture_save()` and loaded for execution from Python or standalone C++ via
  `wp.capture_load()`. CPU graph capture supports replay through `wp.capture_launch()`. Added
  `wp.handle` scalar type for mesh-handle serialization
  ([GH-1349](https://github.com/NVIDIA/warp/issues/1349)).
- **Experimental**: Add cuBQL BVH backend for `wp.Mesh`, selectable via `bvh_constructor="cubql"`.
  Currently only supports `wp.mesh_query_ray()`. Point queries, AABB queries, grouped queries,
  and winding number queries are not yet supported
  ([GH-1286](https://github.com/NVIDIA/warp/issues/1286)).
- Add zero-copy interop with externally allocated GPU textures: pass a CUDA array handle
  to `wp.Texture1D`, `wp.Texture2D`, or `wp.Texture3D` via the new `cuda_array=` parameter,
  or register an OpenGL texture for CUDA-OpenGL interop via the new `wp.GLTextureResource`
  class ([GH-1238](https://github.com/NVIDIA/warp/issues/1238)).
- Add double-precision (`wp.float64`) support to `warp.fem`.
  Precision is selected via the geometry (e.g. `scalar_type=wp.float64` on grid constructors)
  and propagated automatically to function spaces, quadrature, fields, and integration kernels
  ([GH-418](https://github.com/NVIDIA/warp/issues/418)).
- Add a pluggable allocator interface for CUDA device-memory allocations: implement the
  `wp.Allocator` protocol and pass it to `wp.set_cuda_allocator()`,
  `wp.set_device_allocator()`, or scope it with `wp.ScopedAllocator`. Built-in
  `wp.utils.AllocatorRmm` routes allocations through RAPIDS Memory Manager (RMM) for
  pool-sharing with PyTorch, CuPy, or other RMM-aware frameworks
  ([GH-781](https://github.com/NVIDIA/warp/issues/781)).
- Add `wp.ScopedMemoryTracker` context manager and `wp.config.track_memory` flag for tracking
  memory allocations with call-site attribution, scope grouping, and per-category reports (GPU,
  host, pinned host). Tracking is implemented in the C++ native layer, capturing both
  Python-originated and C++ internal allocations with descriptive labels (e.g. `(native:bvh)`,
  `(native:hashgrid)`, `(native:mesh)`, `(native:volume)`, `(native:sparse)`)
  ([GH-1269](https://github.com/NVIDIA/warp/issues/1269)).
- Add `wp.bfloat16` scalar data type with array allocation, kernel execution, autodiff, DLPack, PyTorch, JAX, and
  optional `ml_dtypes` NumPy interop ([GH-1332](https://github.com/NVIDIA/warp/issues/1332)).
- Add `wp.get_suggested_block_size()` to query a suggested CUDA launch configuration for a kernel
  based on occupancy ([GH-1270](https://github.com/NVIDIA/warp/issues/1270)).
- Add `wp.tile_stack()` cooperative thread-block stack for tile kernels, with `wp.tile_stack_push()`,
  `wp.tile_stack_pop()`, `wp.tile_stack_clear()`, and `wp.tile_stack_count()` operations
  ([GH-1287](https://github.com/NVIDIA/warp/issues/1287)).
- Add `wp.tile_scatter_masked()` for per-thread writes into a shared-memory tile, with
  cooperative synchronization ([GH-1298](https://github.com/NVIDIA/warp/issues/1298)).
- Add `wp.tile_scatter_add()` for per-thread cooperative adds into shared-memory tiles,
  with an `atomic` parameter (default `True`) that can be set to `False` for faster writes
  when indices are guaranteed unique across threads
  ([GH-1342](https://github.com/NVIDIA/warp/issues/1342)).
- Add `wp.tile_query_valid()` for tile BVH and mesh AABB queries, providing a cleaner loop condition that avoids the
  `wp.tile_max()` reduction overhead ([GH-1335](https://github.com/NVIDIA/warp/issues/1335)).
- Add `wp.tile_axpy(alpha, src, dest)` for the fused in-place update
  `dest += alpha * src` on tiles. Avoids allocating an intermediate scaled tile
  ([GH-1363](https://github.com/NVIDIA/warp/issues/1363)).
- Add `wp.tile_dot(a, b)` to compute the dot product of two tiles of matching
  shape and dtype, returning a single-element tile of the tile's scalar type.
  For tiles of vectors or matrices, each element pair is fully contracted (e.g.
  `wp.dot(a[i], b[i])` for tiles of `vec3f`). Replaces the longer
  `wp.tile_sum(wp.tile_map(wp.tensordot, a, b))` pattern
  ([GH-1364](https://github.com/NVIDIA/warp/issues/1364)).
- Add `fill_mode` parameter to `wp.tile_cholesky()`, `wp.tile_cholesky_inplace()`,
  `wp.tile_cholesky_solve()`, and `wp.tile_cholesky_solve_inplace()` for upper Cholesky factorization and solve,
  improving memory access patterns and eliminating shared-memory bank conflicts at power-of-2 tile sizes
  ([GH-1318](https://github.com/NVIDIA/warp/issues/1318)).
- Add adjoint (backward pass) for out-of-place `tile_cholesky` factorization
  ([GH-1316](https://github.com/NVIDIA/warp/issues/1316)).
- Allow `wp.tile_fft()` and `wp.tile_ifft()` to operate on N-D tiles (N >= 2),
  computing the FFT along the last dimension with all leading dimensions treated as independent batches
  ([GH-1317](https://github.com/NVIDIA/warp/issues/1317)).
- Speed up `wp.tile_load()` and `wp.tile_store()` in two new cases without kernel changes:
  3D and 4D aligned tiles (extending the existing optimization that was 2D-only) and tiles of
  large element types like `wp.mat33`, `wp.mat44`, or `wp.mat66`. Add an `aligned` parameter
  to skip runtime alignment checks when the caller guarantees 16-byte alignment, contiguity,
  and in-bounds access ([GH-1236](https://github.com/NVIDIA/warp/issues/1236)).
- Add `copy_from()` and `copy_to()` methods to texture objects for copying between textures,
  host arrays, and device arrays ([GH-1238](https://github.com/NVIDIA/warp/issues/1238)).
- Add `module_options` dict parameter to `@wp.kernel` for inline module-level compilation options
  on `"unique"` modules ([GH-1250](https://github.com/NVIDIA/warp/issues/1250)).
- Add support for `wp.indexedarray` fields in `@wp.struct` (assignment, device transfer, and NumPy structured values)
  ([GH-1327](https://github.com/NVIDIA/warp/issues/1327)).
- Add `warp.config.cpu_compiler_flags` to control CPU kernel compilation targeting.
  The default (`None`) now detects host CPU features at runtime instead of compiling for a generic target
  ([GH-1308](https://github.com/NVIDIA/warp/issues/1308)).

### Removed

- Remove Python 3.9 support. Python 3.10 or newer is now required
  ([GH-1263](https://github.com/NVIDIA/warp/issues/1263)).
- Remove the private-API forwarding layer deprecated in the 1.11 transition. Code that
  imported shim module paths (`warp.torch`, `warp.context`, etc.), used `warp.mat`/`warp.vec`,
  referenced `warp.context.Devicelike`, or relied on the `Module.foo` → `Module._foo` proxy
  will now raise rather than emit a deprecation warning. Use the curated public API in
  the `warp` namespace instead
  ([GH-1352](https://github.com/NVIDIA/warp/issues/1352)).
- Remove integer type support from `wp.isfinite()`, `wp.isnan()`, and `wp.isinf()`
  ([GH-847](https://github.com/NVIDIA/warp/issues/847)).

### Deprecated

- Deprecate `copy_from_array()` and `copy_to_array()` on texture objects,
  use `copy_from()` and `copy_to()` instead ([GH-1238](https://github.com/NVIDIA/warp/issues/1238)).

### Changed

- **Breaking:** Change `tape.backward()` to zero the gradient buffer of arrays written to in
  the forward pass, matching PyTorch's behavior for intermediate gradients. Code that
  inspects `.grad` on such arrays after backward will see zeros. Allocate the array with
  `wp.array(..., retain_grad=True)` to preserve gradients for inspection, but only when each
  element is written at most once in the forward pass. Setting `retain_grad=True` disables
  the zeroing that prevents double-counting across multiple writes. When calling
  `tape.backward()` multiple times, pass fresh upstream gradients via the `grads=`
  argument. Backward passes of kernels with many per-element array writes (e.g. matrix
  component assignments) may be slower due to the additional zeroing. See the
  [differentiability guide](https://nvidia.github.io/warp/stable/user_guide/differentiability.html)
  for details ([GH-1062](https://github.com/NVIDIA/warp/issues/1062)).
- Support short-circuit evaluation for chained `and`/`or` operators in kernels, matching
  Python semantics. Previously all operands were eagerly evaluated, so guards like
  `if arr and arr[i] == 0` could crash
  ([GH-1329](https://github.com/NVIDIA/warp/issues/1329)).
- Change the `warp.fem.integrate()` `output_dtype` default to the geometry's scalar type
  (`wp.float32` or `wp.float64`) instead of `accumulate_dtype` (which itself defaults to
  `wp.float64`). Pass `output_dtype=wp.float64` explicitly to restore the previous behavior
  ([GH-418](https://github.com/NVIDIA/warp/issues/418)).
- Apply `warp.config.optimization_level` to the full CPU compilation pipeline.
  The default CPU optimization level remains `-O2`. CUDA kernels default to `-O3`
  ([GH-1310](https://github.com/NVIDIA/warp/issues/1310)).
- Reduce CPU kernel compile times for multi-module workloads via precompiled-header support.
  Controlled by the existing `warp.config.use_precompiled_headers` setting
  ([GH-595](https://github.com/NVIDIA/warp/issues/595)).
- Include the Warp version in kernel cache paths when a custom cache path is set,
  preventing stale artifacts from a previous version from interfering after an upgrade
  ([GH-1260](https://github.com/NVIDIA/warp/issues/1260)).
- Avoid unnecessary kernel recompilation when toggling a module config option between `None`
  and its explicit default (e.g. `warp.config.optimization_level = None` vs `= 3`). Both now
  resolve to the same module hash ([GH-1307](https://github.com/NVIDIA/warp/issues/1307)).
- Pass tile parameters in `@wp.func_native` by reference, matching `@wp.func` behavior.
  Previously tile parameters were passed by value, preventing native snippets from modifying
  shared tiles in-place ([GH-1362](https://github.com/NVIDIA/warp/issues/1362)).
- Allow typed composite constructors (e.g. `wp.vec3d()`, `wp.mat22h()`, `wp.quatd()`)
  to accept scalar literals directly, preserving precision without explicit casts
  ([GH-1297](https://github.com/NVIDIA/warp/issues/1297)).
- Allow `wp.Volume.load_from_numpy()` and `wp.Volume.allocate()` to accept a 3-element sequence for `voxel_size`,
  enabling anisotropic voxel spacing ([GH-1193](https://github.com/NVIDIA/warp/issues/1193)).
- Replace the CPU JIT linker (RTDyld → JITLink) to fix sporadic access violations when
  running CPU kernels alongside CUDA. Set `warp.config.legacy_cpu_linker = True` to opt
  back in to the previous linker
  ([GH-1346](https://github.com/NVIDIA/warp/issues/1346)).

### Fixed

- Fix wheels missing the bundled `libdevice.10.bc`, which caused all CUDA kernels compiled via the
  Clang/LLVM toolchain (`llvm_cuda=True`) to fail when no system CUDA toolkit was available.
- Fix a rare data corruption in peer-to-peer `wp.copy()` with non-contiguous sources
  ([GH-1384](https://github.com/NVIDIA/warp/issues/1384)).
- Fix kernel cache serving stale binaries when compilation settings like
  `llvm_cuda` or `use_precompiled_headers` are changed between runs
  ([GH-903](https://github.com/NVIDIA/warp/issues/903)).
- Fix `ValueError: Cell is empty` crash during eager module hashing when a kernel closure references a variable
  assigned later in the enclosing scope ([GH-913](https://github.com/NVIDIA/warp/issues/913)).
- Fix mutating builtins like `wp.transform_set_translation()` silently operating on a temporary copy
  instead of modifying the original when called with values from `wp.transform_identity()`,
  `wp.quat_identity()`, or generic types created via `wp.types.transformation()`,
  `wp.types.vector()`, etc. Kernel-scope usage was unaffected
  ([GH-1336](https://github.com/NVIDIA/warp/issues/1336)).
- Fix `wp.constant(wp.int32(IntEnum_value))` emitting the symbolic enum name instead of the
  integer value in generated C++/CUDA code on Python 3.10, causing compilation failures
  ([newton#2363](https://github.com/newton-physics/newton/issues/2363)).

### Documentation

- Document the `wp.Graph` class returned by `wp.capture_end()` and `wp.capture_load()`,
  including the APIC parameter-binding methods (`set_param`, `get_param`, `get_param_ptr`)
  and the `params` and `is_loaded` properties.

## [1.12.1] - 2026-04-06

### Removed

- Remove the Kit extensions from this repository ([GH-1296](https://github.com/NVIDIA/warp/issues/1296)).

### Changed

- Pass tile parameters in `@wp.func` functions by reference for both register and shared storage,
  matching Python's semantics for mutable objects. Previously, register tiles were passed by value
  ([GH-1313](https://github.com/NVIDIA/warp/issues/1313)).

### Fixed

- Fix silent precision loss in compile-time constants passed to 64-bit scalar type constructors
  (`wp.float64()`, `wp.int64()`, `wp.uint64()`) ([GH-485](https://github.com/NVIDIA/warp/issues/485)).
- Fix `wp.HashGrid` neighbor queries silently missing results when coordinates are negative
  ([GH-1256](https://github.com/NVIDIA/warp/issues/1256)).
- Fix augmented assignments double-evaluating sub-expressions for subscript and attribute targets
  (e.g., `s.field += expr`, `arr[i] *= expr`),
  causing side effects in target indices or the right-hand side to trigger multiple times
  ([GH-1233](https://github.com/NVIDIA/warp/issues/1233)).
- Fix `wp.tile_matmul()` and `wp.tile_fft()` ignoring the module-level `enable_backward` flag
  ([GH-1320](https://github.com/NVIDIA/warp/issues/1320)).
- Fix `@wp.func` with tile parameters failing to compile when called with shared-memory tiles
  ([GH-1313](https://github.com/NVIDIA/warp/issues/1313)).
- Fix kernel dispatch using incorrect `block_dim` when the same kernel is launched on different devices,
  which could cause out-of-bounds shared memory access and memory corruption in tile kernels
  ([GH-1254](https://github.com/NVIDIA/warp/issues/1254)).
- Fix `wp.tile_argmin()`, `wp.tile_argmax()`, and related tile operations crashing in debug mode
  when `block_dim` exceeds the tile element count ([GH-1133](https://github.com/NVIDIA/warp/issues/1133)).
- Fix `wp.tile_map()` with `wp.tile_store()` failing for custom vector and matrix types
  created via `wp.types.vector()` or `wp.types.matrix()` ([GH-1311](https://github.com/NVIDIA/warp/issues/1311)).
- Fix a potential crash when multiple processes compile CUDA kernels concurrently with a shared kernel cache
  for Warp builds using CUDA Toolkit 12.8/12.9 ([GH-1284](https://github.com/NVIDIA/warp/issues/1284)).
- Fix `@wp.func_native` return type resolution for `wp.types.vector()`, `wp.types.matrix()`,
  and other complex type annotations ([GH-1300](https://github.com/NVIDIA/warp/issues/1300)).
- Fix `set_module_options()`, `get_module_options()`, and `load_module()` crashing with `AttributeError`
  when called from code executed via `runpy.run_module()` (e.g., `python -m package.module`)
  ([GH-1274](https://github.com/NVIDIA/warp/issues/1274)).
- Fix `Texture` creation crashing with `AttributeError` when `wp.init()` has not been called
  ([GH-1272](https://github.com/NVIDIA/warp/issues/1272)).
- Fix struct field assignment converting Warp scalar types (e.g., `wp.float32`, `wp.int32`)
  to plain Python types, causing subsequent reads to return `float` or `int` instead of the original type
  ([GH-1288](https://github.com/NVIDIA/warp/issues/1288)).
- Fix element assignment for boolean vectors (e.g., `v[i] = True`) raising an error
  ([GH-1302](https://github.com/NVIDIA/warp/issues/1302)).
- Fix `wp.sign()` returning the wrong type for custom vector types.
- Fix `wp.array[dtype]` subscript syntax not being recognized by mypy,
  which reported `"array" expects no type arguments` ([GH-1278](https://github.com/NVIDIA/warp/issues/1278)).
- Fix array annotation `repr()` displaying raw internal class paths for `dtype`
  (e.g., `wp.array(dtype=<class 'warp._src.types.uint32'>, ndim=4)`) instead of
  clean type names (e.g., `wp.array(dtype=wp.uint32, ndim=4)`) ([GH-1341](https://github.com/NVIDIA/warp/issues/1341)).

### Documentation

- Add differentiable 2-D Navier-Stokes example (`example_navier_stokes_perturbation.py`)
  for optimal initial perturbation, complementing the solver in `example_fft_poisson_navier_stokes_2d.py`.
- Add `warp.fem` examples for Taylor-Green vortex (`example_taylor_green.py`),
  Kelvin-Helmholtz instability (`example_kelvin_helmholtz.py`), and shallow water equations (`example_shallow_water.py`).
- Fix internal module path `warp._src.lang` leaking into published documentation page titles, URLs,
  and search engine results for built-in functions ([GH-1275](https://github.com/NVIDIA/warp/issues/1275)).
- Fix spectral Poisson solver in 2-D Navier-Stokes examples using incorrect modified wavenumbers
  ([GH-1290](https://github.com/NVIDIA/warp/issues/1290)).

## [1.12.0] - 2026-03-06

### Added

- **Experimental**: Add `wp.Texture1D`, `wp.Texture2D`, and `wp.Texture3D` classes
  for hardware-accelerated texture sampling on CUDA devices,
  with `wp.texture_sample()` for linear/bilinear/trilinear interpolation in kernels.
  Includes CUDA interop APIs for array↔texture copies and surface handle access
  ([GH-1122](https://github.com/NVIDIA/warp/issues/1122)).
- Add `wp.config.enable_mathdx_gemm` and `"enable_mathdx_gemm"` module option
  to disable libmathdx (cuBLASDx) for `wp.tile_matmul()`, falling back to an optimized scalar GEMM.
  Avoids slow LTO compilation during development
  while keeping libmathdx available for Cholesky/FFT ([GH-1228](https://github.com/NVIDIA/warp/issues/1228)).
- Add subscript-style type hints for array and tile types (e.g., `wp.array[float]`, `wp.array2d[float]`,
  `wp.tile[float]`) as alternatives to the call-syntax forms that static type checkers like Pyright flag as errors
  ([GH-1216](https://github.com/NVIDIA/warp/issues/1216)).
- Add `wp.tile_from_thread()`, which broadcasts a value from a particular thread to all threads in the block.
  ([GH-1178](https://github.com/NVIDIA/warp/issues/1178)).
- Add support for `tile * tile`, `tile * constant`, and `constant * tile` syntax
  for element-wise and broadcast multiplication ([GH-1006](https://github.com/NVIDIA/warp/issues/1006)).
- Add support for `tile / tile`, `tile / constant`, and `constant / tile` syntax
  for element-wise and broadcast division ([GH-1009](https://github.com/NVIDIA/warp/issues/1009)).
- Add differentiability support for `wp.tile_fft()` and `wp.tile_ifft()` calls recorded on the tape
  ([GH-1138](https://github.com/NVIDIA/warp/issues/1138)).
- Add support for `jax.vmap()` with `jax_kernel()` and `jax_callable()` foreign function interface (FFI) calls
  ([GH-859](https://github.com/NVIDIA/warp/issues/859)).
- Add optional `has_side_effect` flag to `jax_kernel()` and `jax_callable()`
  to ensure FFI calls are always executed by JAX ([GH-1240](https://github.com/NVIDIA/warp/pull/1240)).
- Add `wp.print_diagnostics()` to display a comprehensive snapshot of the Warp build and runtime environment,
  including software versions, CUDA info, build flags, and devices ([GH-1221](https://github.com/NVIDIA/warp/issues/1221)).
- Add `wp.get_cuda_toolkit_version()` and `wp.get_cuda_driver_version()` to query CUDA versions
  ([GH-1172](https://github.com/NVIDIA/warp/issues/1172)).
- Add `wp.config.cuda_arch_suffix` setting to append architecture-specific (`"a"`)
  or family-specific (`"f"`) suffixes to the `--gpu-architecture` flag passed to NVRTC
  ([GH-1065](https://github.com/NVIDIA/warp/issues/1065)).
- Add `Device.max_shared_memory_per_block` attribute exposing the opt-in maximum shared memory per block in bytes
  for CUDA devices ([GH-1243](https://github.com/NVIDIA/warp/issues/1243)).
- Add `wp.float16` and `wp.float64` support for `wp.HashGrid` ([GH-1007](https://github.com/NVIDIA/warp/issues/1007),
  [GH-1168](https://github.com/NVIDIA/warp/issues/1168)).
- Add quaternion and spatial transformation helpers (`wp.quat_from_euler()`, `wp.quat_to_euler()`,
  `wp.transform_twist()`, etc.) ([GH-1237](https://github.com/NVIDIA/warp/issues/1237)).
- Add `wp.div_approx()` and `wp.inverse_approx()` built-ins for approximate PTX intrinsics
  (`div.approx.f32`, `rcp.approx.ftz.f64`) on GPU. Only floating-point types are supported;
  falls back to exact arithmetic on CPU ([GH-1199](https://github.com/NVIDIA/warp/issues/1199)).
- Add public API for marching cubes lookup tables as class attributes on `wp.MarchingCubes`: `CUBE_CORNER_OFFSETS`,
  `EDGE_TO_CORNERS`, `CASE_TO_TRI_RANGE`, and `TRI_LOCAL_INDICES`. These enable custom marching cubes implementations
  for advanced use cases like sparse volume extraction ([GH-1151](https://github.com/NVIDIA/warp/issues/1151)).
- Add `wp.utils.graph_coloring_assign()`, `wp.utils.graph_coloring_balance()`, and `wp.graph_coloring_get_groups()`
  to the public API for graph coloring ([GH-1145](https://github.com/NVIDIA/warp/issues/1145)).
- `warp.fem`: Add B-spline shape functions with `SquareBSplineShapeFunctions` (2D)
  and `CubeBSplineShapeFunctions` (3D), supporting degrees 1-3. Use via `ElementBasis.BSPLINE`.
  Supported on `Grid2D`, `Grid3D`, and `Nanogrid` geometries ([GH-1208](https://github.com/NVIDIA/warp/issues/1208)).
- Add `--no-cuda` flag to `build_lib.py` for explicit CPU-only builds,
  skipping CUDA toolkit detection and `.cu` compilation ([GH-1223](https://github.com/NVIDIA/warp/issues/1223)).

### Removed

- Remove deprecated support for constructing matrices from vectors via `wp.matrix()` at the Python and kernel scopes
  ([GH-1179](https://github.com/NVIDIA/warp/issues/1179)).
- `warp.fem`: Remove the deprecated `.array` attribute from `TemporaryStore` temporaries,
  which are now `wp.array` objects directly.

### Deprecated

- Deprecate Python 3.9 support. A `DeprecationWarning` is now emitted at runtime and build time
  when using Python 3.9. Support will be removed in Warp 1.13.
- Deprecate the implicit conversion of scalar values to composite types (vectors, matrices, etc.)
  when launching kernels or assigning to struct fields. Use an explicit constructor instead,
  e.g.: `wp.vec3(...)` or `wp.mat22(...)` ([GH-1022](https://github.com/NVIDIA/warp/issues/1022)).
- `warp.fem`: Add deprecation warnings for the `quadrature` and `domain` arguments of `interpolate()`,
  and the `space` argument of `make_space_restriction` and `make_space_partition` (scheduled for removal in 1.14).

### Changed

- **Breaking**: Return Warp scalar types (`wp.float16`, `wp.float64`, `wp.int8`, etc.)
  from built-in functions and vector/matrix indexing instead of Python native types
  for non-native scalar types.
  Native scalar types (`wp.int32`, `wp.float32`, `wp.bool`) continue to return Python `int`, `float`,
  and `bool`. Set `wp.config.legacy_scalar_return_types = True` to restore the previous behavior
  ([GH-905](https://github.com/NVIDIA/warp/issues/905)).
- Default `wp.config.enable_tiles_in_stack_memory` to `True`,
  allocating shared tile storage on the stack for all CPU architectures
  ([GH-1032](https://github.com/NVIDIA/warp/issues/1032)).
- Allow NVRTC compilation without a CUDA driver, enabling `wp.compile_aot_module()`
  to produce PTX/CUBIN during Docker image builds where no GPU is available
  ([GH-1085](https://github.com/NVIDIA/warp/issues/1085)).
- Skip recompilation in `wp.compile_aot_module()` when the output binary already exists
  and `wp.config.cache_kernels` is enabled, matching the caching behavior of `Module.load()`
  ([GH-1246](https://github.com/NVIDIA/warp/issues/1246)).
- Allow any integer type (not just `wp.int32`) when indexing vectors and matrices in kernels
  ([GH-1209](https://github.com/NVIDIA/warp/issues/1209)).
- Allow `wp.synchronize_stream()` to be called on CPU devices without raising an exception
  ([GH-1225](https://github.com/NVIDIA/warp/issues/1225)).
- Accelerate shared tile `wp.tile_load()` / `wp.tile_store()` for non-power-of-two tile sizes,
  particularly when source arrays fit within L2 cache ([GH-1239](https://github.com/NVIDIA/warp/issues/1239)).
- `warp.fem`: Allow the `cells()` operator to accept traced fields,
  returning the underlying cell-level field for evaluation at cell-space samples (e.g., from `lookup()`).
- `warp.fem`: Allow `PicQuadrature` particles to span multiple cells
  by passing a tuple of 2D arrays `(cell_indices, coords, particle_fraction)`
  to specify per-particle cell contributions.
- Change `Vector` and `Matrix` generic type parameter order to dtype-first: `Vector[Scalar, Length]`
  (was `Vector[Length, Scalar]`) and `Matrix[Scalar, Rows, Cols]` (was `Matrix[Rows, Cols, Scalar]`).
  This only affects type stubs (`.pyi`) and internal TypeVar annotations
  ([GH-1216](https://github.com/NVIDIA/warp/issues/1216)).

### Fixed

- Fix kernel code generation silently ignoring invalid namespace paths
  (e.g., `wp.foo.bar.tid()` resolved to `wp.tid()`) and raise an error instead
  ([GH-1198](https://github.com/NVIDIA/warp/issues/1198)).
- Fix `wp.tile_assign()` support for assigning register tiles (e.g., `wp.tile_map()` outputs) into shared tile views,
  and fix reverse-mode gradients for overwritten destinations ([GH-1232](https://github.com/NVIDIA/warp/issues/1232)).
- Fix `module="unique"` kernels incorrectly reusing cached kernels
  when `wp.static()` expressions are deferred (e.g., referencing loop variables),
  causing wrong kernel execution ([GH-1211](https://github.com/NVIDIA/warp/issues/1211)).
- Fix generic kernels incorrectly reusing a cached module
  when launched with different function overloads,
  which could produce wrong results or overload resolution errors
  ([GH-1231](https://github.com/NVIDIA/warp/issues/1231)).
- Fix `@wp.func` losing parameter type information in Pyright/Pylance
  ([GH-1219](https://github.com/NVIDIA/warp/issues/1219)).
- Fix crashes on Linux caused by C++ standard library symbols leaking from the Warp shared library,
  which could conflict with other loaded libraries.
- Fix augmented assignments (`x += expr`, `x *= expr`, etc.) on scalar variables evaluating the RHS expression twice,
  generating redundant loads and arithmetic in compiled kernels ([GH-1230](https://github.com/NVIDIA/warp/issues/1230)).
- Fix hashing errors when creating `jax_kernel()` and `jax_callable()`.
- Fix `BsrMatrix.notify_nnz_changed` sometimes reading a stale non-zero count
  from the device `offsets` array,
  which could cause the matrix to report an incorrect `nnz`
  and under-allocate internal buffers.
- `warp.fem`: Fix reference cycles in `borrow_temporary()` that prevented GPU memory
  from being reclaimed until garbage collection,
  causing unbounded memory growth in long-running simulations
  ([GH-1075](https://github.com/NVIDIA/warp/pull/1075)).
- `warp.fem`: Fix uninitialized memory accesses in point-based function spaces with variable nodes per element.

### Documentation

- Add 2-D incompressible turbulence example (`warp/examples/core/example_fft_poisson_navier_stokes_2d.py`)
  demonstrating a vorticity-streamfunction solver with tile-based FFT Poisson solve and SSP-RK3 timestepping.
- Document the CUDA compute cache and its impact on benchmarking cold-start compilation times
  ([GH-1191](https://github.com/NVIDIA/warp/issues/1191)).
- Document ahead-of-time CUDA compilation without a driver (Docker build workflow).
- Migrate examples to use subscript-style array type hints (e.g., `wp.array[wp.vec3]`
  instead of `wp.array(dtype=wp.vec3)`) in kernel and function signatures
  ([GH-1216](https://github.com/NVIDIA/warp/issues/1216)).
- Migrate example CLI arguments from snake_case to kebab-case (e.g. `--num_frames` becomes `--num-frames`)
  ([GH-1213](https://github.com/NVIDIA/warp/issues/1213)).

## [1.11.1] - 2026-02-01

### Changed

- Rename all `build_lib.py` CLI flags to use kebab-case for consistency (e.g., `--cuda_path` to `--cuda-path`,
  `--llvm_source_path` to `--llvm-source-path`). Rename `--libmathdx` to `--use-libmathdx` for clarity.
- Permit scalar, vector, and matrix arguments in `wp.tile_map()` ([GH-1136](https://github.com/NVIDIA/warp/issues/1136)).

### Fixed

- Fix `wp.tile_matmul()` reading from uninitialized output tile when using `c = wp.tile_matmul(a, b)`
  ([GH-1180](https://github.com/NVIDIA/warp/issues/1180)).
- Fix tile * constant multiplication when one operand is a vector or matrix type ([GH-1175](https://github.com/NVIDIA/warp/issues/1175)).
- Fix CPU kernel assertions in debug mode not aborting the program.
- Fix `wp.static()` incorrectly capturing global Python variables instead of loop variables when used inside for-loops
  in kernels ([GH-1139](https://github.com/NVIDIA/warp/issues/1139)).
- Fix excessive memory usage in CUDA graphs with multiple allocations/deallocations
  ([GH-1157](https://github.com/NVIDIA/warp/issues/1157)).
- Fix a segfault in conditional expressions (ternary `if`/`else`) when one branch accesses an array element
  and the other branch is taken ([GH-1094](https://github.com/NVIDIA/warp/issues/1094)).
- Fix `wp.autograd.gradcheck()` and `wp.autograd.gradcheck_tape()` support for kernels involving arrays with data types
  other than single-precision floats ([GH-1113](https://github.com/NVIDIA/warp/issues/1113)).
- Raise a clear error when a kernel has a return type annotation ([GH-1109](https://github.com/NVIDIA/warp/issues/1109)).
- Fix `@wp.func` decorated functions showing generic `_Wrapped` types in Pyright/Pylance instead of their actual
  signatures on Python 3.10+ ([GH-1163](https://github.com/NVIDIA/warp/issues/1163)).
- Fix IDE autocomplete stubs to show all valid signatures for functions that have both Python API
  and kernel-scope versions (e.g., `zeros()`). The stub generator now detects conflicts and
  generates merged `@overload` definitions where appropriate ([GH-1156](https://github.com/NVIDIA/warp/issues/1156)).
- Fix JAX FFI deadlock when using cached graphs across multiple GPUs
  ([GH-1181](https://github.com/NVIDIA/warp/pull/1181)).
- Fix inverted `verbose` flag in `wp.capture_debug_dot_print()` ([GH-1202](https://github.com/NVIDIA/warp/pull/1202)).
- Fix `--llvm-path` build option to use existing LLVM installation when building `warp-clang` library instead of
  downloading from packman.
- Fix `bsr_get_diag()` not zeroing the output buffer when provided, causing missing diagonal blocks to
  retain stale values instead of being set to zero ([GH-1170](https://github.com/NVIDIA/warp/pull/1170)).

### Documentation

- Add `example_particle_repulsion.py` to optimization examples, demonstrating how to use `wp.grad()`
  ([GH-1137](https://github.com/NVIDIA/warp/issues/1137)).
- Add a Random Number Generation section to the runtime documentation, describing seed management strategies
  to avoid correlated random number sequences ([GH-1043](https://github.com/NVIDIA/warp/issues/1043)).
- Add missing docstrings across the API Reference and Language Reference documentation, including built-in
  functions, type constructors, constants, and `warp.fem` symbols ([GH-1159](https://github.com/NVIDIA/warp/issues/1159)).

## [1.11.0] - 2026-01-02

### Added

- Add `wp.grad()` to get a Warp function's gradient in functions, kernels, and custom gradients
  ([GH-125](https://github.com/NVIDIA/warp/issues/125)).
- Add group-aware construction and queries for `wp.Bvh` and `wp.Mesh` to support multi-environment workloads,
  including `groups` constructor argument, optional `root` query parameter for group-restricted traversal,
  and helper functions `wp.bvh_get_group_root()` and `wp.mesh_get_group_root()` to retrieve subtree roots
  ([GH-1074](https://github.com/NVIDIA/warp/issues/1074), [GH-1097](https://github.com/NVIDIA/warp/issues/1097)).
- Add tiled query functions for cooperative thread-block parallel queries in tiled kernels on CUDA devices.
  Functions include `wp.bvh_query_aabb_tiled()`, `wp.bvh_query_ray_tiled()`, `wp.bvh_query_next_tiled()`,
  `wp.mesh_query_aabb_tiled()`, and `wp.mesh_query_aabb_next_tiled()`. Aliases with `tile_*` prefix
  (e.g., `wp.tile_bvh_query_ray()`) are also available ([GH-1005](https://github.com/NVIDIA/warp/issues/1005)).
- Add `wp.mesh_query_ray_anyhit()` for ray any-hit queries with group-aware support
  ([GH-1097](https://github.com/NVIDIA/warp/issues/1097)).
- Add a `max_dist` argument to `wp.bvh_query_next()` to control the maximum distance to check for intersections in ray
  queries ([GH-1052](https://github.com/NVIDIA/warp/issues/1052)).
- Add `wp.mesh_query_ray_count_intersections()` to count all intersections with triangles along a ray
  ([GH-938](https://github.com/NVIDIA/warp/issues/938)).
- Add `wp.mesh_query_point_sign_parity()` for mesh point queries with parity-based inside/outside determination using
  ray–triangle intersection counting ([GH-938](https://github.com/NVIDIA/warp/issues/938)).
- Add `alpha` and `beta` scaling parameters to `wp.tile_matmul()` to reduce shared memory usage and fuse operations,
  supporting `C = alpha * A * B + beta * C` and `C = alpha * A * B`
  ([GH-1023](https://github.com/NVIDIA/warp/pull/1023)).
- Add in-place variants of tile linear algebra functions to reduce shared memory usage in kernels:
  `wp.tile_cholesky_inplace()`, `wp.tile_cholesky_solve_inplace()`, `wp.tile_lower_solve_inplace()`, and
  `wp.tile_upper_solve_inplace()` ([GH-1025](https://github.com/NVIDIA/warp/pull/1025)).
- Add support for `wp.int64` and `wp.uint64` key types to `wp.tile_sort()`
  ([GH-1089](https://github.com/NVIDIA/warp/issues/1089)).
- Add `wp.tile_scan_max_inclusive()` and `wp.tile_scan_min_inclusive()` for cumulative maximum and minimum operations
  across tiles ([GH-1090](https://github.com/NVIDIA/warp/issues/1090)).
- Add `wp.tile_randi()` and `wp.tile_randf()` to support generating tiles of random numbers
  ([GH-1010](https://github.com/NVIDIA/warp/issues/1010)).
- Add `launch_bounds` parameter to `@wp.kernel` decorator to specify CUDA `__launch_bounds__` attribute for controlling
  thread block occupancy. Can be an integer for `maxThreadsPerBlock` or a tuple of 1-2 integers for
  `(maxThreadsPerBlock, minBlocksPerMultiprocessor)` ([GH-1049](https://github.com/NVIDIA/warp/issues/1049)).
- Add type introspection functions to query Warp types (e.g., `wp.types.is_vector()`, `wp.types.type_is_tile()`).
  See the [warp.types](https://nvidia.github.io/warp/stable/api_reference/warp_types.html) documentation for the complete list.
- Add support for the unpack operator (`*`) in kernels to expand vectors, matrices, quaternions,
  and 1D array slices into individual arguments, enabling syntax like `wp.vec4(*v3, 1.0)`, `wp.max(*v)`,
  or `wp.vec3i(*arr[:3])` ([GH-1083](https://github.com/NVIDIA/warp/issues/1083)).
- Add `wp.config.optimization_level` to control kernel compilation optimization level, allowing trade-offs between
  kernel compile time and runtime performance. Can be configured globally or per-module. Currently only affects
  kernels compiled for GPU devices ([GH-1084](https://github.com/NVIDIA/warp/issues/1084)).
- Add support for parallel module compilation and loading via `max_workers` parameter in `wp.load_module()` and
  `wp.force_load()`. Defaults to serial loading; set `wp.config.load_module_max_workers` to enable parallel loading
  ([GH-1086](https://github.com/NVIDIA/warp/issues/1086)).
- Add support for [precompiled headers](https://docs.nvidia.com/cuda/nvrtc/index.html#automatic-pch) in CUDA compilation,
  enabled by default to reduce compilation overhead in many cases. Can be disabled using
  `wp.config.use_precompiled_headers=False` if needed ([GH-595](https://github.com/NVIDIA/warp/issues/595)).
- Add staged graph capture modes (`GraphMode.WARP_STAGED` and `GraphMode.WARP_STAGED_EX`) for JAX FFI to avoid
  re-capturing graphs when input/output buffer addresses change between calls
  ([GH-1039](https://github.com/NVIDIA/warp/issues/1039)).

### Removed

- Drop support for Python 3.8. Python 3.9 is now the minimum supported version
  ([GH-1019](https://github.com/NVIDIA/warp/issues/1019)).
- Remove `graph_compatible` argument from `warp.jax_experimental.jax_callable()` (deprecated since 1.8.1).
  Use `graph_mode` instead ([GH-982](https://github.com/NVIDIA/warp/issues/982)).

### Deprecated

- Deprecate accepting integer inputs in `wp.isfinite()`, `wp.isnan()`, and `wp.isinf()`. These functions will only
  accept floating-point arguments in a future release ([GH-847](https://github.com/NVIDIA/warp/issues/847)).
- Deprecate internal namespaces and symbols not intended for public use
  ([GH-908](https://github.com/NVIDIA/warp/issues/908)).
- Deprecate `warp.render.UsdRenderer.update_body_transforms()` which references non-existent attributes and is
  non-functional.

### Changed

- Extend `wp.tile_map()` to support user-defined functions with up to 8 input tiles, beyond the previous unary and binary
  operations ([GH-1077](https://github.com/NVIDIA/warp/issues/1077)).
- Improve `wp.map()` performance by caching kernels for repeated calls with the same function and similar input arguments
  ([GH-1108](https://github.com/NVIDIA/warp/issues/1108)).
- Support converting between vector, matrix, and scalar types in `array.view()`
  ([GH-1112](https://github.com/NVIDIA/warp/issues/1112)).
- Suppress CUDA compiler warnings about unused variables generated during kernel compilation
  to reduce noise when `wp.config.verbose` is enabled or when compilation errors occur
  ([GH-1129](https://github.com/NVIDIA/warp/issues/1129)).
- Change BVH SAH constructor to use centroids instead of bounds to determine partition axis, improving build quality and
  traversal performance in some scenarios ([GH-1102](https://github.com/NVIDIA/warp/issues/1102)).
- Extend `warp.fem.interpolate()` API to decouple interpolation location from storage definition, allowing more flexible
  usage patterns ([GH-1091](https://github.com/NVIDIA/warp/issues/1091)).
- Change `wp.config.enable_tiles_in_stack_memory` to use architecture-aware defaults. When `None` (the default),
  automatically enables stack memory on aarch64 platforms and disables it on other architectures.

### Fixed

- Fix atomic floating-point min/max operations not returning the old value
  ([GH-1058](https://github.com/NVIDIA/warp/issues/1058)).
- Fix direct initialization and slice assignment of vector, quaternion, and transform types from PyTorch tensors
  ([GH-1121](https://github.com/NVIDIA/warp/issues/1121)).
- Fix a potential `OverflowError` when slicing arrays with `np.int32` strides
  ([GH-1120](https://github.com/NVIDIA/warp/issues/1120)).
- Fix `RecursionError` when calling `repr()` on vector instances (e.g., `repr(wp.vec2i(42))`)
  ([GH-1124](https://github.com/NVIDIA/warp/issues/1124)).
- Fix `array.list()` returning NumPy scalar types instead of Python native types (e.g., `numpy.int64` instead of `int`)
  ([GH-1099](https://github.com/NVIDIA/warp/issues/1099)).
- Fix compilation error when calling `wp.tile_zeros()` with a `struct` type containing an array field
  ([GH-1128](https://github.com/NVIDIA/warp/issues/1128)).
- Fix compilation error when constructing shared tiles of `struct` types
  ([GH-1135](https://github.com/NVIDIA/warp/issues/1135)).
- Fix incorrect results in iterative linear solvers caused by including padding elements beyond the valid data length in
  tiled reductions.
- Fix incorrect kernel parameter order in `warp.optim.SGD` causing wrong momentum and weight decay behavior
  ([GH-1143](https://github.com/NVIDIA/warp/issues/1143)).
- Fix `warp.render.OpenGLRenderer` window incorrectly appearing when `pyglet.options["headless"]` is `True` but the
  `headless` constructor parameter is not provided.

## [1.10.1] - 2025-12-01

### Fixed

- Fix type inference errors when passing reference arguments (such as array elements) to built-in functions
  ([GH-1071](https://github.com/NVIDIA/warp/issues/1071)).
- Fix `module="unique"` kernels to properly reuse existing module objects when defined multiple times,
  avoiding unnecessary module creation overhead ([GH-995](https://github.com/NVIDIA/warp/issues/995)).
- Fix for loops containing `wp.static()` expressions that use the loop variable.
  These loops are now always unrolled regardless of `max_unroll` settings to
  ensure loop variables are available as compile-time constants within static
  expressions ([GH-560](https://github.com/NVIDIA/warp/pull/560)).
- Add validation in `wp.compile_aot_module()` to detect generic kernels without overloads and generic kernels with
  multiple overloads when `strip_hash=True` ([GH-919](https://github.com/NVIDIA/warp/issues/919)).
- Fix compilation error in `wp.tile_load_indexed()` when indices tile has been reshaped or transformed
  ([GH-1008](https://github.com/NVIDIA/warp/issues/1008)).
- Fix multiple issues with kernel-local arrays (arrays created with `wp.zeros()` in kernels):
  - Fix `.ptr` access ([GH-999](https://github.com/NVIDIA/warp/issues/999)).
  - Fix indexing when requesting a subarray ([GH-1081](https://github.com/NVIDIA/warp/issues/1081)).
  - Fix shape parameter to accept a single integer (e.g., `wp.zeros(shape=123, dtype=float)`)
    ([GH-1081](https://github.com/NVIDIA/warp/issues/1081)).
- Fix code-generation ordering for custom gradient functions (`@wp.func_grad`) when used with nested function calls
  ([GH-967](https://github.com/NVIDIA/warp/issues/967)).
- Fix invalid reads when using `wp.fem.TemporaryStore` during tape capture for automatic differentiation
  ([GH-1021](https://github.com/NVIDIA/warp/issues/1021)).
- Fix reference cycles introduced by `wp.fem.Temporary` and `wp.fem.ShapeBasisSpace`
  ([GH-1076](https://github.com/NVIDIA/warp/issues/1076)).
- Improve documentation and error messages about requiring a BVH for `wp.fem.lookup()` and related functionality
  ([GH-1072](https://github.com/NVIDIA/warp/issues/1072)).

### Documentation

- Add more examples to the Tiles and SIMT code documentation, demonstrating caveats when switching between
  the CPU and GPU and using `wp.tile()` ([GH-1042](https://github.com/NVIDIA/warp/issues/1042)).

## [1.10.0] - 2025-11-02

### Added

- Add an in-place `wp.Bvh.rebuild()` method that rebuilds the hierarchy without allocating new memory and can be
  captured in CUDA graphs ([GH-826](https://github.com/NVIDIA/warp/issues/826)).
- Add atomic bitwise operations `wp.atomic_and()` (`&=`), `wp.atomic_or()` (`|=`), and `wp.atomic_xor()` (`^=`) for
  scalar types, along with bitwise operations for vector, matrix, and tile types
  ([GH-886](https://github.com/NVIDIA/warp/issues/886)).
- Add support for negative indexing and improve slicing for the `wp.array()` type
  ([GH-504](https://github.com/NVIDIA/warp/issues/504)).
- Add `wp.cast()` to reinterpret a value as a different type while preserving its bit pattern
  ([GH-789](https://github.com/NVIDIA/warp/issues/789)).
- Add support for error functions: `wp.erf()`, `wp.erfc()`, `wp.erfinv()`, and `wp.erfcinv()`
  ([GH-910](https://github.com/NVIDIA/warp/issues/910)).
- Add `wp.tile_full()`, which fills a tile with a constant value ([GH-973](https://github.com/NVIDIA/warp/issues/973)).
- Add axis-reduction overloads for `wp.tile_reduce()` and `wp.tile_sum()`
  ([GH-835](https://github.com/NVIDIA/warp/issues/835)).
- Add support for component-level indexing and assignment on tiles of composite types (e.g. `tile[i][1]` for
  extracting vector components, `tile[i][1, 1]` for matrix elements)
  ([GH-941](https://github.com/NVIDIA/warp/issues/941)).
- Add `warp/examples/tile/example_tile_mcgp.py`, demonstrating how to implement a Monte Carlo Laplace solver.
- Add support for recording and waiting for external events in CUDA graphs
  ([GH-983](https://github.com/NVIDIA/warp/issues/983)).
- Add support for querying CPU memory information (requires `psutil` package)
  ([GH-985](https://github.com/NVIDIA/warp/issues/985)).
- Add `wp.get_cuda_supported_archs()` to query supported CUDA compute architectures for compilation targets
  ([GH-964](https://github.com/NVIDIA/warp/issues/964)).
- Add runtime version verification to detect native library mismatches.
  Version mismatches trigger warnings but allow execution to continue
  ([GH-1018](https://github.com/NVIDIA/warp/issues/1018)).
- Add kernel-level functions `bsr_row_index()` and `bsr_block_index()` to `warp.sparse`
  ([GH-895](https://github.com/NVIDIA/warp/issues/895)).
- Add adjoint for `wp.transform()` when constructing with individual scalars
  ([GH-1011](https://github.com/NVIDIA/warp/issues/1011)).
- Add a double-precision overload for `wp.intersect_tri_tri()` ([GH-1015](https://github.com/NVIDIA/warp/issues/1015)).
- Add support for `jax.pmap()` ([GH-976](https://github.com/NVIDIA/warp/pull/976)).
- Add automatic differentiation support with `jax_kernel(enable_backward=True)`
  ([GH-912](https://github.com/NVIDIA/warp/pull/912), [GH-515](https://github.com/NVIDIA/warp/issues/515)).
- Add support for limiting the graph cache size of JAX callables ([GH-989](https://github.com/NVIDIA/warp/issues/989)).
- Add PyTorch-Warp interop deferred gradient allocation case study to documentation
  ([GH-1046](https://github.com/NVIDIA/warp/issues/1046)).

### Removed

- Remove `warp.sim` module and related examples. This module has been superseded by the Newton library, a separate
  package with a new API. For migration guidance, see the
  [Newton migration guide](https://newton-physics.github.io/newton/latest/migration.html) and the original GitHub announcement
  ([GH-735](https://github.com/NVIDIA/warp/discussions/735)).
- Remove support for passing lists, tuples, and other non-Warp array arguments when calling built-ins at the Python
  scope (deprecated since v0.11.0). Use explicit type constructors instead (e.g., `wp.normalize([1.0, 2.0, 3.0])`
  should be `wp.normalize(wp.vec3(1.0, 2.0, 3.0))`).
- Remove support for Intel-based macOS (x86_64). Apple Silicon-based Macs (ARM64) continue to be supported with the CPU
  backend. Users on Intel Macs will receive a `RuntimeError` directing them to use Warp 1.9.x or earlier
  ([GH-1016](https://github.com/NVIDIA/warp/issues/1016)).
- Remove `wp.select()` (deprecated since 1.7). Use `wp.where(cond, value_if_true, value_if_false)` instead.
- Remove the `wp.matrix(pos, quat, scale)` built-in function. Use `wp.transform_compose()` instead
  ([GH-980](https://github.com/NVIDIA/warp/issues/980)).

### Deprecated

- Deprecate constructing a matrix from vectors at the Python scope (e.g. `wp.mat22(wp.vec2(1, 2), wp.vec2(3, 4))`
  should become `wp.matrix_from_rows(wp.vec2(1, 2), wp.vec2(3, 4))`)
  ([GH-981](https://github.com/NVIDIA/warp/issues/981)).

### Changed

- **Breaking:** Change the default implementation of `jax_kernel()` to be `wp.jax_experimental.ffi.jax_kernel()`.
  The previous version is still available as `wp.jax_experimental.custom_call.jax_kernel()`, but it is not supported
  with JAX v0.8 and newer ([GH-974](https://github.com/NVIDIA/warp/issues/974)).
- **Breaking:** Raise `RuntimeError` from `wp.load_module()` when attempting to load a module that does not contain
  any Warp kernels, functions, or structs ([GH-920](https://github.com/NVIDIA/warp/issues/920)).
- Improve performance when calling built-in functions from the Python scope
  ([GH-801](https://github.com/NVIDIA/warp/issues/801)).
- Improve efficiency of struct instance creation and attribute access ([GH-968](https://github.com/NVIDIA/warp/issues/968)).
- Add `leaf_size` parameter to `wp.Bvh` and `bvh_leaf_size` to `wp.Mesh` to control the number of primitives per leaf
  for performance tuning. The default is now 1 for `wp.Bvh` and 4 for `wp.Mesh`, changed from a hardcoded value of
  4 ([GH-994](https://github.com/NVIDIA/warp/issues/994)).
- Make `warp.sparse` operations with `masked=True` consistent with `bsr_mm()` by preserving result matrix topology,
  enabling CUDA subgraph capture for `bsr_axpy()`, `bsr_assign()` and `bsr_set_transpose()`
  ([GH-987](https://github.com/NVIDIA/warp/issues/987)).
- Add `max_new_nnz` argument to `wp.sparse.bsr_mm()` providing a synchronization-free path without further assumptions
  about non-zero topology.
- Building `warp.fem` geometry and function space partitions is now possible in CUDA graphs by passing an explicit
  upper-bound for the number of cells and nodes to `ExplicitGeometryPartition` and `make_space_partition`.
  Building fields and field restrictions is now synchronization-free by default
  ([GH-1021](https://github.com/NVIDIA/warp/issues/1021)).
- Default the `q` argument in `wp.transform()` to the identity quaternion at the kernel scope
  ([GH-923](https://github.com/NVIDIA/warp/issues/923)).
- Improve efficiency for `wp.bvh_query_aabb()`, `wp.mesh_query_aabb()` and `wp.bvh_query_ray()`.
  This fixes a performance regression introduced in Warp 1.6.0 ([GH-758](https://github.com/NVIDIA/warp/issues/758)).

### Fixed

- Fix segmentation faults on AArch64 CPUs when using tiles. The fix uses stack memory for tile storage
  and is controlled by `wp.config.enable_tiles_in_stack_memory` (enabled by default)
  ([GH-957](https://github.com/NVIDIA/warp/issues/957)).
- Fix copying and filling arrays with large strides ([GH-929](https://github.com/NVIDIA/warp/issues/929)).
- Fix incorrect results when filling arrays in CUDA graphs ([GH-1040](https://github.com/NVIDIA/warp/issues/1040)).
- Defer CUDA graph deletion when graph captures are in progress ([GH-992](https://github.com/NVIDIA/warp/issues/992)).
- Fix race conditions in CUDA graph destruction callbacks ([GH-1063](https://github.com/NVIDIA/warp/issues/1063)).
- Fix arithmetic operators with scalars and arrays at the Python scope. Operations like `scalar * array`
  now work correctly (previously only `array * scalar` worked) ([GH-892](https://github.com/NVIDIA/warp/issues/892)).
- Fix `wp.atomic_add()` failing to accumulate `wp.int64` values ([GH-977](https://github.com/NVIDIA/warp/issues/977)).
- Fix handling of multi-line lambda expressions and lambda expressions involving parentheses in `wp.map()`
  ([GH-984](https://github.com/NVIDIA/warp/issues/984)).
- Fix invalid keyword arguments not being detected in the `wp.transform()` constructor at the Python scope
  ([GH-975](https://github.com/NVIDIA/warp/issues/975)).
- Fix return type annotations for `struct()` and `overload()` decorators
  ([GH-971](https://github.com/NVIDIA/warp/pull/971)).
- Suppress `TypeError` and `AttributeError` exceptions during Python interpreter shutdown when Warp objects are being
  cleaned up, as these can be safely ignored during process termination
  ([GH-1048](https://github.com/NVIDIA/warp/issues/1048)).

## [1.9.1] - 2025-10-01

### Added

- Add documentation describing Python `IntFlag` limitations in Warp kernels
  ([GH-917](https://github.com/NVIDIA/warp/issues/917)).

### Fixed

- Fix crash when radix sort is used on multiple streams (e.g., when using hash grids on multiple streams)
  ([GH-950](https://github.com/NVIDIA/warp/issues/950)).
- Fix empty slice operations `arr[i:i]` that previously failed with indexing errors
  ([GH-958](https://github.com/NVIDIA/warp/issues/958)).
- Fix `TypeError: Unrecognized type 'tuple[...]'` with tuple type annotations on Python 3.10
  ([GH-959](https://github.com/NVIDIA/warp/issues/959)).
- Fix memory management issues with shared tiles, including double frees and memory leaks
  ([GH-777](https://github.com/NVIDIA/warp/pull/777)).
- Fix use of `wp.copy()`, `wp.select()`, and `wp.where()` with tiles ([GH-777](https://github.com/NVIDIA/warp/pull/777)).
- Fix invalid `#line` directives being emitted for `wp.map()` calls during code generation
  ([GH-953](https://github.com/NVIDIA/warp/issues/953)).
- Restore support for older GPU architectures (Maxwell, Pascal, Volta) when building with CUDA 12
  ([GH-966](https://github.com/NVIDIA/warp/issues/966)).
- Fix conditional graph compilation on newer GPU architectures by using PTX fallback when CUBIN is not supported
  ([GH-963](https://github.com/NVIDIA/warp/issues/963)).
- Fix scaling not being correctly applied to rendered meshes in some cases
  ([GH-880](https://github.com/NVIDIA/warp/issues/880)).
- Fix handling of generic kernels with `wp.jax_experimental.ffi.jax_kernel()`.
- Update built-in documentation to accurately reflect their differentiability status
  ([GH-970](https://github.com/NVIDIA/warp/issues/970)).

## [1.9.0] - 2025-09-04

### Added

- Add support for building Warp with CUDA 13.
- Add `wp.MarchingCubes.extract_surface_marching_cubes()` to extract a triangular mesh from a 3D scalar field
  ([GH-788](https://github.com/NVIDIA/warp/issues/788)).
- Add `wp.compile_aot_module()` and `wp.load_aot_module()` to support basic ahead-of-time compilation workflows
  ([docs](https://nvidia.github.io/warp/stable/user_guide/programming_model/code_generation.html#ahead-of-time-compilation-workflows),
  [GH-766](https://github.com/NVIDIA/warp/issues/766)).
- Add support for negative indexing and improve slicing for the `wp.matrix()`/`wp.vector()`/`wp.quaternion()` types
  ([GH-899](https://github.com/NVIDIA/warp/issues/899)).
- Add support for retrieving the memory address of a Warp array in kernels as `array.ptr`
  ([GH-819](https://github.com/NVIDIA/warp/issues/819)).
- Add support for using struct types in the `wp.array()` constructor inside kernels
  ([GH-853](https://github.com/NVIDIA/warp/issues/853)).
- Add support for initializing fixed-size arrays inside kernels using `wp.zeros()`
  ([GH-794](https://github.com/NVIDIA/warp/issues/794)).
- Add support for `IntEnum` and `IntFlag` inside Warp kernels ([GH-529](https://github.com/NVIDIA/warp/issues/529)).
- Add `bounds_check` option to `wp.tile_load()`, `wp.tile_store()`, and `wp.tile_atomic_add()`
  for performance optimization. When set to `False`, boundary checks are disabled for memory-aligned tiles,
  improving performance (defaults to `True` for safety) ([GH-797](https://github.com/NVIDIA/warp/issues/797)).
- Add indexed tile operations: `wp.tile_index_load()`, `wp.tile_index_store()`, and `wp.tile_index_atomic_add()`
  ([GH-684](https://github.com/NVIDIA/warp/issues/684), [GH-796](https://github.com/NVIDIA/warp/issues/796)).
- Add optional `block_dim` argument to `wp.load_module()` and `wp.force_load()`.
- Add support for displaying and editing Warp vector and array types in ImGui
  ([GH-844](https://github.com/NVIDIA/warp/issues/844)).
- Extend `examples/core/example_render_opengl.py` example with comprehensive ImGui usage examples
  ([GH-833](https://github.com/NVIDIA/warp/issues/833)).

### Removed

- Remove support for building Warp with CUDA 11.

### Deprecated

- Deprecate support for Intel-based macOS (x86_64) with removal targeted in late 2025.
  We will continue to support Apple Silicon-based Macs with the CPU backend.
  Users on Intel-based hardware will now receive a `DeprecationWarning` with this information.

### Changed

- Enforce strict argument matching for user-function calls from the Python scope, mirroring built-in function behavior.
- Enforce a consistent `wp_` prefix for all exported, C-style symbols to prevent name conflicts
  ([GH-792](https://github.com/NVIDIA/warp/issues/792)).
- Rewrite `wp.MarchingCubes` in pure Warp for cross-platform support and differentiability
  ([GH-788](https://github.com/NVIDIA/warp/issues/788)).
- Allow dynamic shapes when constructing a `wp.array` from a pointer inside a kernel.
- Allow functions passed to `wp.tile_map()` to return a different type than their input arguments
  ([GH-732](https://github.com/NVIDIA/warp/issues/732)).
- Use codegen instead of function evaluation to infer return types for `wp.map()`
  ([GH-732](https://github.com/NVIDIA/warp/issues/732)).
- Enable `warp.sparse` to efficiently process sparse matrices with arbitrarily sized blocks and leverage tiled
  computations when beneficial ([GH-838](https://github.com/NVIDIA/warp/issues/838)).
- Enable opportunistic use of tile-based computations in `warp.fem.integrate` for quadrature-point accumulation
  ([GH-854](https://github.com/NVIDIA/warp/issues/854)).
- Use an extended-length default cache path on Windows to prevent build errors
  ([GH-870](https://github.com/NVIDIA/warp/issues/870)).
- Add support for `wp.breakpoint()` in CUDA kernels on Linux systems. This feature is not supported on Windows due to
  CUDA-GDB Linux-target-only support ([GH-795](https://github.com/NVIDIA/warp/issues/795)).
- Skip generating code for unreferenced adjoint functions, reducing JIT compilation time
  ([GH-841](https://github.com/NVIDIA/warp/issues/841)).
- Define and re-export Warp's public Python-scope API in `__init__.py` using typing re-export conventions to improve
  static type checker support ([GH-864](https://github.com/NVIDIA/warp/issues/864)).
- Improve error messages for MathDx-based tile operations that fail to compile (e.g., `Failed to compile LTO`)
  ([GH-608](https://github.com/NVIDIA/warp/issues/608), [GH-911](https://github.com/NVIDIA/warp/issues/911)).
- Improve error detection and reporting in conditional graphs ([GH-866](https://github.com/NVIDIA/warp/issues/866)).

### Fixed

- Fix ARM64 CPU kernel argument passing issues by packaging arguments into a structure to work around a `libffi`
  library bug ([GH-356](https://github.com/NVIDIA/warp/issues/356)).
- Fix matrix assignment and indexing operations when matrices are stored as struct members
  ([GH-793](https://github.com/NVIDIA/warp/issues/793)).
- Fix `str()` and `repr()` implementations missing for scalar types at the Python scope
  ([GH-863](https://github.com/NVIDIA/warp/issues/863)).
- Fix issue with calling user functions from the Python scope with `wp.array` parameters.
- Fix 2D shared tile allocation/de-allocation bug inside Warp functions
  ([GH-877](https://github.com/NVIDIA/warp/issues/877)).
- Fix `wp.load_module()` when loading modules created with `@wp.kernel(module="unique")`.
- Fix an off-by-one error in marching cubes output coordinates to align with the `scikit-image` convention
  ([GH-324](https://github.com/NVIDIA/warp/issues/324)).
- Fix `UnboundLocalError` when applying `warp.jax_experimental.ffi.jax_callable` to a function annotated with the
  `None` return type ([GH-893](https://github.com/NVIDIA/warp/issues/893)).
- Fix compatibility of the OpenGL renderer with macOS ([GH-834](https://github.com/NVIDIA/warp/issues/834)).
- Fix evaluation of Discontinuous Galerkin gradients for `warp.fem` discrete fields.
- Work around caching issue ([GH-637](https://github.com/NVIDIA/warp/issues/637)) with operator evaluation in
  `warp.fem` integrands.
- Fix adding superfluous inactive nodes to tetrahedron polynomial function spaces in `warp.fem`.
- Fix `#line` directives for Python↔CUDA source correlation not being emitted by default when a module is compiled in
  debug mode ([GH-901](https://github.com/NVIDIA/warp/issues/901)).

## [1.8.1] - 2025-08-01

### Deprecated

- This is the final release that will provide builds for or support the CUDA 11.x Toolkit and driver.
  Starting with v1.9.0, Warp will require CUDA 12.x or newer.
- Deprecate the `graph_compatible` boolean flag in `jax_callable()` in favor of the new `graph_mode` argument with
  `GraphMode` enum ([GH-848](https://github.com/NVIDIA/warp/issues/848)).

### Added

- Add documentation for creating and manipulating Warp structured arrays using NumPy
  ([GH-852](https://github.com/NVIDIA/warp/issues/852)).
- Add documentation for `wp.indexedarray()` ([GH-468](https://github.com/NVIDIA/warp/issues/468)).
- Support input-output aliasing in JAX FFI ([GH-815](https://github.com/NVIDIA/warp/issues/815)).
- Support capturing `jax_callable()` using Warp via the new `graph_mode` parameter (`GraphMode.WARP`), enabling capture
  of graphs with conditional nodes that cannot be used as subgraphs in a JAX capture
  ([GH-848](https://github.com/NVIDIA/warp/issues/848)).

### Fixed

- Fix `tape.zero()` to correctly reset gradient arrays in nested structs
  ([GH-807](https://github.com/NVIDIA/warp/issues/807)).
- Fix incorrect adjoints for `div(scalar, vec)`, `div(scalar, mat)`, and `div(scalar, quat)`, and other miscellaneous
  issues with adjoints ([GH-831](https://github.com/NVIDIA/warp/issues/831)).
- Fix a module-hashing issue for functions or kernels using static expressions that cannot be resolved at the time of
  declaration ([GH-830](https://github.com/NVIDIA/warp/issues/830)).
- Fix a bug in which changes to `wp.config.mode` were not being picked up after module initialization
  ([GH-856](https://github.com/NVIDIA/warp/issues/856)).
- Fix a bug where CUDA modules could get prematurely unloaded when conditional graph nodes are used.
- Fix compile time regression for kernels using matmul, Cholesky, and FFT solvers by upgrading to libmathdx 0.2.2
  ([GH-809](https://github.com/NVIDIA/warp/issues/809)).
- Fix potential uninitialized memory issues in `wp.tile_sort()` ([GH-836](https://github.com/NVIDIA/warp/issues/836)).
- Fix `wp.tile_min()` and `wp.tile_argmin()` to return correct values for large tiles with low occupancy
  ([GH-725](https://github.com/NVIDIA/warp/issues/725)).
- Fix codegen errors associated with adjoint of `wp.tile_sum()` when using shared tiles
  ([GH-822](https://github.com/NVIDIA/warp/issues/822)).
- Fix driver entry point error for `cuDeviceGetUuid` caused by using an incorrect version
  ([GH-851](https://github.com/NVIDIA/warp/issues/851)).
- Fix an issue that caused Warp to request PTX generation from NVRTC for architectures unsupported by the compiler
  ([GH-858](https://github.com/NVIDIA/warp/issues/858)).
- Fix a regression where `wp.sparse.bsr_from_triplets()` ignored the `prune_numerical_zeros=False` setting
  ([GH-832](https://github.com/NVIDIA/warp/issues/832)).
- Fix missing cloth-body contact in `wp.sim.VBDIntegrator` with `handle_self_contact=False`
  ([GH-862](https://github.com/NVIDIA/warp/issues/862)).
- Fix a bug causing potential infinite loops in the color balancing calculation
  ([GH-816](https://github.com/NVIDIA/warp/issues/816)).
- Fix box-box collision by computing the contact normal at the closest point of approach instead of at the center of
  the source box ([GH-839](https://github.com/NVIDIA/warp/pull/839)).
- Fix the OpenGL renderer not correctly displaying colors for box shapes
  ([GH-810](https://github.com/NVIDIA/warp/issues/810)).
- Fix a bug in `OpenGLRenderer` where meshes with different `scale` attributes were incorrectly instanced, causing
  them all to be rendered with the same scale `OpenGLRenderer` ([GH-828](https://github.com/NVIDIA/warp/issues/828)).

## [1.8.0] - 2025-07-01

### Added

- Add `wp.map()` to map a function over arrays and add math operators for Warp arrays
  ([docs](https://nvidia.github.io/warp/stable/user_guide/runtime.html#mapping-functions),
  [GH-694](https://github.com/NVIDIA/warp/issues/694)).
- Add support for dynamic control flow in CUDA graphs, see `wp.capture_if()` and `wp.capture_while()`
  ([docs](https://nvidia.github.io/warp/stable/user_guide/runtime.html#conditional-execution),
  [GH-597](https://github.com/NVIDIA/warp/issues/597)).
- Add `wp.capture_debug_dot_print()` to write a DOT file describing the structure of a captured CUDA graph
  ([GH-746](https://github.com/NVIDIA/warp/issues/746)).
- Add the `Device.sm_count` property to get the number of streaming multiprocessors on a CUDA device
  ([GH-584](https://github.com/NVIDIA/warp/issues/584)).
- Add `wp.block_dim()` to query the number of threads in the current block inside a kernel
  ([GH-695](https://github.com/NVIDIA/warp/issues/695)).
- Add `wp.atomic_cas()` and `wp.atomic_exch()` built-ins for atomic compare-and-swap and exchange operations
  ([GH-767](https://github.com/NVIDIA/warp/issues/767)).
- Add support for profiling GPU runtime module compilation using the global `wp.config.compile_time_trace`
  setting or the module-level `"compile_time_trace"` option. When used, JSON files in the Trace Event
  format will be written in the kernel cache, which can be opened in a viewer like `chrome://tracing/`
  ([docs](https://nvidia.github.io/warp/stable/user_guide/execution_and_performance/profiling.html#profiling-module-compilation),
  [GH-609](https://github.com/NVIDIA/warp/issues/609)).
- Add support for returning multiple values from native functions like `wp.svd3()` and `wp.quat_to_axis_angle()`
  ([GH-503](https://github.com/NVIDIA/warp/issues/503)).
- Add support for passing tiles to user `wp.func` functions ([GH-682](https://github.com/NVIDIA/warp/issues/682)).
- Add `wp.tile_squeeze()` to remove axes of length one ([GH-662](https://github.com/NVIDIA/warp/issues/662)).
- Add `wp.tile_reshape()` to reshape a tile ([GH-663](https://github.com/NVIDIA/warp/issues/663)).
- Add `wp.tile_astype()` to return a new tile with the same data but different data type. ([GH-683](https://github.com/NVIDIA/warp/issues/683)).
- Add support for in-place tile add and subtract operations ([GH-518](https://github.com/NVIDIA/warp/issues/518)).
- Add support for in-place tile-component addition and subtraction ([GH-659](https://github.com/NVIDIA/warp/issues/659)).
- Add support for 2D solves using `wp.tile_cholesky_solve()` ([GH-773](https://github.com/NVIDIA/warp/pull/773)).
- Add `wp.tile_scan_inclusive()` and `wp.tile_scan_exclusive()` for performing inclusive and exclusive scans over tiles
  ([GH-731](https://github.com/NVIDIA/warp/issues/731)).
- Support attribute indexing for quaternions on the right-hand side of expressions
  ([GH-625](https://github.com/NVIDIA/warp/issues/625)).
- Add `wp.transform_compose()` and `wp.transform_decompose()` for converting between transforms and 4x4 matrices with 3D
  scale information ([GH-576](https://github.com/NVIDIA/warp/issues/576)).
- Add various `wp.transform` syntax operations for loading and storing ([GH-710](https://github.com/NVIDIA/warp/issues/710)).
- Add the `as_spheres` parameter to `UsdRenderer.render_points()` in order to choose whether to render the points as USD
  spheres using a point instancer or as simple USD points ([GH-634](https://github.com/NVIDIA/warp/issues/634)).
- Add support for animating visibility of objects in the USD renderer
  ([GH-598](https://github.com/NVIDIA/warp/issues/598)).
- Add `wp.sim.VBDIntegrator.rebuild_bvh()` to rebuild the BVH used for detecting self-contacts.
- Add damping terms `wp.sim.VBDIntegrator` collisions, with strength is controlled by `Model.soft_contact_kd`.
- Improve consistency of the `wp.fem.lookup()` operator across geometries and add filtering parameters
  ([GH-618](https://github.com/NVIDIA/warp/issues/618)).
- Add two examples demonstrating shape optimization using `warp.fem`: `fem/example_elastic_shape_optimization.py` and
  `fem/example_darcy_ls_optimization.py` ([GH-698](https://github.com/NVIDIA/warp/issues/698)).
- Add a `py.typed` marker file (per PEP 561) to the package to formally support static type checking by downstream users
  ([GH-780](https://github.com/NVIDIA/warp/issues/780)).

### Removed

- Remove `wp.mlp()` (deprecated in v1.6.0). Use tile primitives instead.
- Remove `wp.autograd.plot_kernel_jacobians()` (deprecated in v1.4.0). Use `wp.autograd.jacobian_plot()` instead.
- Remove the `length` and `owner` keyword arguments from `wp.array()` constructor (deprecated in v1.6.0).
  Use the `shape` and `deleter` keywords instead.
- Remove the `kernel` keyword argument from `wp.autograd.jacobian()` and `wp.autograd.jacobian_fd()` (deprecated in v1.6.0).
  Use the `function` keyword argument instead.
- Remove the `outputs` keyword argument from `wp.autograd.jacobian_plot()` (deprecated in v1.6.0).

### Changed

- Deprecate the `warp.sim` module (planned for removal in v1.10). It will be superseded by the upcoming Newton library,
  a separate package with a new API. Migrating will require code changes; a future guide will be provided
  ([current draft](https://newton-physics.github.io/newton/latest/migration.html)). See the GitHub announcement for details
  ([GH-735](https://github.com/NVIDIA/warp/discussions/735)).
- Deprecate the `wp.matrix(pos, quat, scale)` built-in function. Use `wp.transform_compose()` instead
  ([GH-576](https://github.com/NVIDIA/warp/issues/576)).
- Improve support for tuples in kernels ([GH-506](https://github.com/NVIDIA/warp/issues/506)).
- Return a constant value from `len()` where possible.
- Rename the internal function `wp.types.type_length()` to `wp.types.type_size()`.
- Rename `wp.tile_cholesky_solve()` input parameters to align with its docstring
  ([GH-726](https://github.com/NVIDIA/warp/issues/726)).
- Change `wp.tile_upper_solve()` and `wp.tile_lower_solve()` to use libmathdx 0.2.1 TRSM solver
  ([GH-773](https://github.com/NVIDIA/warp/pull/773)).
- Skip adjoint compilation for `wp.tile_matmul()` if `enable_backward` is disabled
  ([GH-644](https://github.com/NVIDIA/warp/issues/644)).
- Allow tile reductions to work with non-scalar tile types ([GH-771](https://github.com/NVIDIA/warp/issues/771)).
- Permit data-type preservation with `preserve_type=True` when tiling a value across the block with `wp.Tile()`
  ([GH-772](https://github.com/NVIDIA/warp/issues/772)).
- Make `wp.sparse.bsr_[set_]from_triplets` differentiable with respect to the input triplet values
  ([GH-760](https://github.com/NVIDIA/warp/issues/760)).
- Expose new `warp.fem` operators: `node_count`, `node_index`, `element_coordinates`, `element_closest_point`.
- Change `wp.sim.VBDIntegrator` rigid-body-contact handling to use only the shape's friction coefficient, rather than
  averaging the shape's and the cloth's coefficients.
- Limit usage of the `wp.assign_copy()` hidden built-in to the kernel scope.
- Describe the distinction between `inputs` and `outputs` arguments in the
  [Kernel documentation](https://nvidia.github.io/warp/stable/user_guide/runtime.html#kernels).
- Reduce the overhead of `wp.launch()` by avoiding costly native API calls
  ([GH-774](https://github.com/NVIDIA/warp/pull/774)).
- Improve error reporting when calling `@wp.func`-decorated functions from the Python scope
  ([GH-521](https://github.com/NVIDIA/warp/issues/521)).

### Fixed

- Fix missing documentation for geometric structs ([GH-674](https://github.com/NVIDIA/warp/issues/674)).
- Fix the type annotations in various tile functions ([GH-714](https://github.com/NVIDIA/warp/issues/714)).
- Fix incorrect stride initialization in tiles returned from functions taking transposed tiles as input
  ([GH-722](https://github.com/NVIDIA/warp/issues/722)).
- Fix adjoint generation for user functions that return a tile ([GH-749](https://github.com/NVIDIA/warp/issues/749)).
- Fix tile-based solvers failing to accept and return transposed tiles
  ([GH-768](https://github.com/NVIDIA/warp/issues/768)).
- Fix the `Formal parameter space overflowed` error during `wp.sim.VBDIntegrator` kernel compilation for the backward
  pass in CUDA 11 Warp builds. This was resolved by decoupling collision and elasticity evaluations into
  separate kernels, increasing parallelism and speeding up the solver
  ([GH-442](https://github.com/NVIDIA/warp/issues/442)).
- Fix an issue with graph coloring on an empty graph ([GH-509](https://github.com/NVIDIA/warp/issues/509)).
- Fix an integer overflow bug in the native graph coloring module ([GH-718](https://github.com/NVIDIA/warp/issues/718)).
- Fix `UsdRenderer.render_points()` not supporting multiple colors
  ([GH-634](https://github.com/NVIDIA/warp/issues/634)).
- Fix an inconsistency in the `wp.fem` module regarding the orientation of 2D geometry side normals
  ([GH-629](https://github.com/NVIDIA/warp/issues/629)).
- Fix premature unloading of CUDA modules used in JAX FFI graph captures
  ([GH-782](https://github.com/NVIDIA/warp/issues/782)).

## [1.7.2] - 2025-05-31

### Added

- Add missing adjoint method for tile `assign` operations ([GH-680](https://github.com/NVIDIA/warp/issues/680)).
- Add documentation for the fact that `+=` and `-=` invoke `wp.atomic_add()` and `wp.atomic_sub()`, respectively
  ([GH-505](https://github.com/NVIDIA/warp/issues/505)).
- Add a [publications list](https://github.com/NVIDIA/warp/blob/main/PUBLICATIONS.md) of academic and research projects
  leveraging Warp ([GH-686](https://github.com/NVIDIA/warp/issues/686)).

### Changed

- Prevent and document that class inheritance is not supported for `wp.struct` (now throws `RuntimeError`)
  ([GH-656](https://github.com/NVIDIA/warp/issues/656)).
- Warn when an incompatible data type conversion is detected when constructing an array using the
  `__cuda_array_interface__` ([GH-624](https://github.com/NVIDIA/warp/issues/624),
  [GH-670](https://github.com/NVIDIA/warp/issues/670)).
- Relax the exact version requirement in `omni.warp` towards `omni.warp.core`
  ([GH-702](https://github.com/NVIDIA/warp/issues/702)).
- Rename the "Kernel Reference" documentation page to "Built-Ins Reference", with each built-in now having
  annotations to denote whether they are accessible only from the kernel scope or also from the Python runtime scope
  ([GH-532](https://github.com/NVIDIA/warp/issues/532)).

### Fixed

- Fix an issue where arrays stored in structs could be garbage collected without updating the struct ctype
  ([GH-720](https://github.com/NVIDIA/warp/issues/720)).
- Fix an issue with preserving the base class of nested struct attributes
  ([GH-574](https://github.com/NVIDIA/warp/issues/574)).
- Allow recovering from out-of-memory errors during `wp.Volume` allocation
  ([GH-611](https://github.com/NVIDIA/warp/issues/611)).
- Fix 2D tile load when source array and tile have incompatible strides
  ([GH-688](https://github.com/NVIDIA/warp/issues/688)).
- Fix compilation errors with `wp.tile_atomic_add()` ([GH-681](https://github.com/NVIDIA/warp/issues/681)).
- Fix `wp.svd2()` with duplicate singular values and improved accuracy
  ([GH-679](https://github.com/NVIDIA/warp/issues/679)).
- Fix `OpenGLRenderer.update_shape_instance()` not having color buffers created for the shape instances.
- Fix text rendering in `wp.render.OpenGLRenderer` ([GH-704](https://github.com/NVIDIA/warp/issues/704)).
- Fix assembly of rigid body inertia in `ModelBuilder.collapse_fixed_joints()`
  ([GH-631](https://github.com/NVIDIA/warp/issues/631)).
- Fix `UsdRenderer.render_points()` erroring out when passed 4 points or less
  ([GH-708](https://github.com/NVIDIA/warp/issues/708)).
- Fix `wp.atomic_*()` built-ins not working with some types ([GH-733](https://github.com/NVIDIA/warp/issues/733)).
- Fix garbage-collection issues with JAX FFI callbacks ([GH-711](https://github.com/NVIDIA/warp/pull/711)).

## [1.7.1] - 2025-04-30

### Added

- Add example of a distributed Jacobi solver using `mpi4py` in `warp/examples/distributed/example_jacobi_mpi.py`
  ([GH-475](https://github.com/NVIDIA/warp/issues/475)).

### Changed

- Improve `repr()` for Warp types, including adding `repr()` for `wp.array`.
- Change the USD renderer to use `framesPerSecond` for time sampling instead of `timeCodesPerSecond`
  to avoid playback speed issues in some viewers ([GH-617](https://github.com/NVIDIA/warp/issues/617)).
- `Model.rigid_contact_tids` are now -1 at non-active contact indices which allows to retrieve the vertex index of a
  mesh collision, see `test_collision.py` ([GH-623](https://github.com/NVIDIA/warp/issues/623)).
- Improve handling of deprecated JAX features ([GH-613](https://github.com/NVIDIA/warp/pull/613)).

### Fixed

- Fix a code generation bug involving return statements in Warp kernels, which could result in some threads in Warp
  being skipped when processed on the GPU ([GH-594](https://github.com/NVIDIA/warp/issues/594)).
- Fix constructing `DeformedGeometry` from `wp.fem.Trimesh3D` geometries
  ([GH-614](https://github.com/NVIDIA/warp/issues/614)).
- Fix `lookup` operator for `wp.fem.Trimesh3D` ([GH-618](https://github.com/NVIDIA/warp/issues/618)).
- Include the block dimension in the LTO file hash for the Cholesky solver
  ([GH-639](https://github.com/NVIDIA/warp/issues/639)).
- Fix tile loads for small tiles with aligned source memory ([GH-622](https://github.com/NVIDIA/warp/issues/622)).
- Fix length/shape matching for vectors and matrices from the Python scope.
- Fix the `dtype` parameter missing for `wp.quaternion()`.
- Fix invalid `dtype` comparison when using the `wp.matrix()`/`wp.vector()`/`wp.quaternion()` constructors
  with literal values and an explicit `dtype` argument ([GH-651](https://github.com/NVIDIA/warp/issues/651)).
- Fix incorrect thread index lookup for the backward pass of `wp.sim.collide()`
  ([GH-459](https://github.com/NVIDIA/warp/issues/459)).
- Fix a bug where `wp.sim.ModelBuilder` adds springs with -1 as vertex indices
  ([GH-621](https://github.com/NVIDIA/warp/issues/621)).
- Fix center of mass, inertia computation for mesh shapes ([GH-251](https://github.com/NVIDIA/warp/issues/251)).
- Fix computation of body center of mass to account for shape orientation
  ([GH-648](https://github.com/NVIDIA/warp/issues/648)).
- Fix `show_joints` not working with `wp.sim.render.SimRenderer` set to render to USD
  ([GH-510](https://github.com/NVIDIA/warp/issues/510)).
- Fix the jitter for the `OgnParticlesFromMesh` node not being computed correctly.
- Fix documentation of `atol` and `rtol` arguments to `wp.autograd.gradcheck()` and `wp.autograd.gradcheck_tape()`
  ([GH-508](https://github.com/NVIDIA/warp/issues/508)).
- Fix an issue where the position of a fixed particle is not copied to the output state ([GH-627](https://github.com/NVIDIA/warp/issues/627)).

## [1.7.0] - 2025-03-30

### Added

- Support JAX foreign function interface (FFI)
  ([docs](https://nvidia.github.io/warp/v1.13/user_guide/interoperability_jax.html#generic-ffi-callbacks),
  [GH-511](https://github.com/NVIDIA/warp/issues/511)).
- Support Python/SASS correlation in Nsight Compute reports by emitting `#line` directives in CUDA-C code.
  This setting is controlled by `wp.config.line_directives` and is `True` by default.
  ([docs](https://nvidia.github.io/warp/stable/user_guide/execution_and_performance/profiling.html#nsight-compute-profiling),
   [GH-437](https://github.com/NVIDIA/warp/issues/437))
- Support `vec4f` grid construction in `wp.Volume.allocate_by_tiles()`.
- Add 2D SVD `wp.svd2()` ([GH-436](https://github.com/NVIDIA/warp/issues/436)).
- Add `wp.randu()` for random `uint32` generation.
- Add matrix construction functions `wp.matrix_from_cols()` and `wp.matrix_from_rows()`
  ([GH-278](https://github.com/NVIDIA/warp/issues/278)).
- Add `wp.transform_from_matrix()` to obtain a transform from a 4x4 matrix
  ([GH-211](https://github.com/NVIDIA/warp/issues/211)).
- Add `wp.where()` to select between two arguments conditionally using a
  more intuitive argument order (`cond`, `value_if_true`, `value_if_false`)
  ([GH-469](https://github.com/NVIDIA/warp/issues/469)).
- Add `wp.get_mempool_used_mem_current()` and `wp.get_mempool_used_mem_high()` to
  query the respective current and high-water mark memory pool allocator usage.
  ([GH-446](https://github.com/NVIDIA/warp/issues/446)).
- Add `Stream.is_complete` and `Event.is_complete` properties to query completion status
  ([GH-435](https://github.com/NVIDIA/warp/issues/435)).
- Support timing events inside of CUDA graphs ([GH-556](https://github.com/NVIDIA/warp/issues/556)).
- Add LTO cache to speed up compilation times for kernels using MathDx-based tile functions.
  Use `wp.clear_lto_cache()` to clear the LTO cache ([GH-507](https://github.com/NVIDIA/warp/issues/507)).
- Add example demonstrating gradient checkpointing for fluid optimization in
  `warp/examples/optim/example_fluid_checkpoint.py`.
- Add a hinge-angle-based bending force to `wp.sim.VBDIntegrator`.
- Add an example to show mesh sampling using a CDF
  ([GH-476](https://github.com/NVIDIA/warp/issues/476)).

### Changed

- **Breaking:** Remove CUTLASS dependency and `wp.matmul()` functionality (including batched version).
  Users should use tile primitives for matrix multiplication operations instead.
- Deprecate constructing a matrix from vectors using `wp.matrix()`.
- Deprecate `wp.select()` in favor of `wp.where()`. Users should update their code to use
  `wp.where(cond, value_if_true, value_if_false)` instead of `wp.select(cond, value_if_false, value_if_true)`.
- `wp.sim.Control` no longer has a `model` attribute ([GH-487](https://github.com/NVIDIA/warp/issues/487)).
- `wp.sim.Control.reset()` is deprecated and now only zeros-out the controls (previously restored controls
  to initial `model` state). Use `wp.sim.Control.clear()` instead.
- Vector/matrix/quaternion component assignment operations (e.g., `v[0] = x`) now compile and run faster in the
  backward pass. Note: For correct gradient computation, each component should only be assigned once.
- `@wp.kernel` has now an optional `module` argument that allows passing a `wp.context.Module` to the kernel,
  or, if set to `"unique"` let Warp create a new unique module just for this kernel.
  The default behavior to use the current module is unchanged.
- Default PTX architecture is now automatically determined by the devices present in the system,
  ensuring optimal compatibility and performance ([GH-537](https://github.com/NVIDIA/warp/issues/537)).
- Structs now have a trivial default constructor, allowing for `wp.tile_reduce()` on tiles with struct data types.
- Extend `wp.tile_broadcast()` to support broadcasting to 1D, 3D, and 4D shapes (in addition to existing 2D support).
- `wp.fem.integrate()` and `wp.fem.interpolate()` may now perform parallel evaluation of quadrature points within elements.
- `wp.fem.interpolate()` can now build Jacobian sparse matrices of interpolated functions with respect to a trial field.
- Multiple `wp.sparse` routines (`bsr_set_from_triplets`, `bsr_assign`, `bsr_axpy`, `bsr_mm`) now accept a `masked`
  flag to discard any non-zero not already present in the destination matrix.
- `wp.sparse.bsr_assign()` no longer requires source and destination block shapes to evenly divide each other.
- Extend `wp.expect_near()` to support all vectors and quaternions.
- Extend `wp.quat_from_matrix()` to support 4x4 matrices.
- Update the `OgnClothSimulate` node to use the VBD integrator ([GH-512](https://github.com/NVIDIA/warp/issues/512)).
- Remove the `globalScale` parameter from the `OgnClothSimulate` node.

### Fixed

- Fix an out-of-bounds access bug caused by an unbalanced BVH tree ([GH-536](https://github.com/NVIDIA/warp/issues/536)).
- Fix an error of incorrectly adding the offset to -1 elements in `edge_indices` when adding a ModelBuilder to another
  ([GH-557](https://github.com/NVIDIA/warp/issues/557)).

## [1.6.2] - 2025-03-07

### Changed

- Update project license from *NVIDIA Software License* to *Apache License, Version 2.0* (see `LICENSE.md`).

## [1.6.1] - 2025-03-03

### Added

- Document `wp.Launch` objects ([docs](https://nvidia.github.io/warp/stable/user_guide/runtime.html#launch-objects),
  [GH-428](https://github.com/NVIDIA/warp/issues/428)).
- Document how overwriting previously computed results can lead to incorrect gradients
  ([docs](https://nvidia.github.io/warp/stable/user_guide/differentiability.html#array-overwrites),
  [GH-525](https://github.com/NVIDIA/warp/issues/525)).

### Fixed

- Fix unaligned loads with offset 2D tiles in `wp.tile_load()`.
- Fix FP64 accuracy of thread-level matrix-matrix multiplications ([GH-489](https://github.com/NVIDIA/warp/issues/489)).
- Fix `wp.array()` not initializing from arrays defining a CUDA array interface when the target device is CPU
  ([GH-523](https://github.com/NVIDIA/warp/issues/523)).
- Fix `wp.Launch` objects not storing and replaying adjoint kernel launches
  ([GH-449](https://github.com/NVIDIA/warp/issues/449)).
- Fix `wp.config.verify_autograd_array_access` failing to detect overwrites in generic Warp functions
  ([GH-493](https://github.com/NVIDIA/warp/issues/493)).
- Fix an error on Windows when closing an `OpenGLRenderer` app ([GH-488](https://github.com/NVIDIA/warp/issues/488)).
- Fix per-vertex colors not being correctly written out to USD meshes when a constant color is being passed
  ([GH-480](https://github.com/NVIDIA/warp/issues/480)).
- Fix an error in capturing the `wp.sim.VBDIntegrator` with CUDA graphs when `handle_self_contact` is enabled
  ([GH-441](https://github.com/NVIDIA/warp/issues/441)).
- Fix an error of AABB computation in `wp.collide.TriMeshCollisionDetector`.
- Fix URDF-imported planar joints not being set with the intended `target_ke`, `target_kd`, and `mode` parameters
  ([GH-454](https://github.com/NVIDIA/warp/issues/454)).
- Fix `ModelBuilder.add_builder()` to use correct offsets for `ModelBuilder.joint_parent` and `ModelBuilder.joint_child`
  ([GH-432](https://github.com/NVIDIA/warp/issues/432))
- Fix underallocation of contact points for box–sphere and box–capsule collisions.
- Fix `wp.randi()` documentation to show correct output range of `[-2^31, 2^31)`.

## [1.6.0] - 2025-02-03

### Added

- Add preview of Tile Cholesky factorization and solve APIs through `wp.tile_cholesky()`, `tile_cholesky_solve()`
  and `tile_diag_add()` (preview APIs are subject to change).
- Support for loading tiles from arrays whose shapes are not multiples of the tile dimensions.
  Out-of-bounds reads will be zero-filled and out-of-bounds writes will be skipped.
- Support for higher-dimensional (up to 4D) tile shapes and memory operations.
- Add intersection-free self-contact support in `wp.sim.VBDIntegrator` by passing `handle_self_contact=True`.
  See `warp/examples/sim/example_cloth_self_contact.py` for a usage example.
- Add functions `wp.norm_l1()`, `wp.norm_l2()`, `wp.norm_huber()`, `wp.norm_pseudo_huber()`, and `wp.smooth_normalize()`
  for vector types to a new `wp.math` module.
- `wp.sim.SemiImplicitIntegrator` and `wp.sim.FeatherstoneIntegrator` now have an optional `friction_smoothing`
  constructor argument (defaults to 1.0) that controls softness of the friction norm computation.
- Support `assert` statements in kernels ([docs](https://nvidia.github.io/warp/stable/user_guide/debugging.html#assertions)).
  Assertions can only be triggered in `"debug"` mode ([GH-366](https://github.com/NVIDIA/warp/issues/336)).
- Support CUDA IPC on Linux. Call the `ipc_handle()` method to get an IPC handle for a `wp.Event` or a `wp.array`,
  and call `wp.from_ipc_handle()` or `wp.event_from_ipc_handle()` in another process to open the handle
  ([docs](https://nvidia.github.io/warp/stable/user_guide/runtime.html#interprocess-communication-ipc)).
- Add per-module option to disable fused floating point operations, use `wp.set_module_options({"fuse_fp": False})`
  ([GH-379](https://github.com/NVIDIA/warp/issues/379)).
- Add per-module option to add CUDA-C line information for profiling, use `wp.set_module_options({"lineinfo": True})`.
- Support operator overloading for `wp.struct` objects by defining `wp.func` functions
  ([GH-392](https://github.com/NVIDIA/warp/issues/392)).
- Add built-in function `wp.len()` to retrieve the number of elements for vectors, quaternions, matrices, and arrays
  ([GH-389](https://github.com/NVIDIA/warp/issues/389)).
- Add `warp/examples/optim/example_softbody_properties.py` as an optimization example for soft-body properties
  ([GH-419](https://github.com/NVIDIA/warp/pull/419)).
- Add `warp/examples/tile/example_tile_walker.py`, which reworks the existing `example_walker.py`
  to use Warp's tile API for matrix multiplication.
- Add `warp/examples/tile/example_tile_nbody.py` as an example of an N-body simulation using Warp tile primitives.

### Changed

- **Breaking:** Change `wp.tile_load()` and `wp.tile_store()` indexing behavior so that indices are now specified in
  terms of *array elements* instead of *tile multiples*.
- **Breaking:** Tile operations now take `shape` and `offset` parameters as tuples,
  e.g.: `wp.tile_load(array, shape=(m,n), offset=(i,j))`.
- **Breaking:** Change exception types and error messages thrown by tile functions for improved consistency.
- Add an implicit tile synchronization whenever a shared memory tile's data is reinitialized (e.g. in dynamic loops).
  This could result in lower performance.
- `wp.Bvh` constructor now supports various construction algorithms via the `constructor` argument, including
  `"sah"` (Surface Area Heuristics), `"median"`, and `"lbvh"` ([docs](https://nvidia.github.io/warp/stable/api_reference/_generated/warp.Bvh.html#warp.Bvh))
- Improve the query efficiency of `wp.Bvh` and `wp.Mesh`.
- Improve memory consumption, compilation and runtime performance when using in-place vector/matrix assignments in
  kernels that have `enable_backward` set to `False` ([GH-332](https://github.com/NVIDIA/warp/issues/332)).
- Vector/matrix/quaternion component `+=` and `-=` operations compile and run faster in the backward pass
  ([GH-332](https://github.com/NVIDIA/warp/issues/332)).
- Name files in the kernel cache according to their directory. Previously, all files began with
  `module_codegen` ([GH-431](https://github.com/NVIDIA/warp/issues/431)).
- Avoid recompilation of modules when changing `block_dim`.
- `wp.autograd.gradcheck_tape()` now has additional optional arguments `reverse_launches` and `skip_to_launch_index`.
- `wp.autograd.gradcheck()`, `wp.autograd.jacobian()`, and `wp.autograd.jacobian_fd()` now also accept
  arbitrary Python functions that have Warp arrays as inputs and outputs.
- `update_vbo_transforms` kernel launches in the OpenGL renderer are no longer recorded onto the tape.
- Skip emitting backward functions/kernels in the generated C++/CUDA code when `enable_backward` is set to `False`.
- Emit deprecation warnings for the use of the `owner` and `length` keywords in the `wp.array` initializer.
- Emit deprecation warnings for the use of `wp.mlp()`, `wp.matmul()`, and `wp.batched_matmul()`.
  Use tile primitives instead.
- Increase CPU array alignment for compatibility with other libraries like JAX/XLA ([GH-550](https://github.com/NVIDIA/warp/issues/550)).

### Fixed

- Fix unintended modification of non-Warp arrays during the backward pass ([GH-394](https://github.com/NVIDIA/warp/issues/394)).
- Fix so that `wp.Tape.zero()` zeroes gradients passed via the `grads` parameter in `wp.Tape.backward()`
  ([GH-407](https://github.com/NVIDIA/warp/issues/407)).
- Fix errors during graph capture caused by module unloading ([GH-401](https://github.com/NVIDIA/warp/issues/401)).
- Fix potential memory corruption errors when allocating arrays with strides ([GH-404](https://github.com/NVIDIA/warp/issues/404)).
- Fix `wp.array()` not respecting the target `dtype` and `shape` when the given data is an another array with a CUDA interface
  ([GH-363](https://github.com/NVIDIA/warp/issues/363)).
- Negative constants evaluate to compile-time constants ([GH-403](https://github.com/NVIDIA/warp/issues/403))
- Fix `ImportError` exception being thrown during interpreter shutdown on Windows when using the OpenGL renderer
  ([GH-412](https://github.com/NVIDIA/warp/issues/412)).
- Fix the OpenGL renderer not working when multiple instances exist at the same time ([GH-385](https://github.com/NVIDIA/warp/issues/385)).
- Fix `AttributeError` crash in the OpenGL renderer when moving the camera ([GH-426](https://github.com/NVIDIA/warp/issues/426)).
- Fix the OpenGL renderer not correctly displaying duplicate capsule, cone, and cylinder shapes
  ([GH-388](https://github.com/NVIDIA/warp/issues/388)).
- Fix the overriding of `wp.sim.ModelBuilder` default parameters ([GH-429](https://github.com/NVIDIA/warp/pull/429)).
- Fix indexing of `wp.tile_extract()` when the block dimension is smaller than the tile size.
- Fix scale and rotation issues with the rock geometry used in the granular collision SDF example
  ([GH-409](https://github.com/NVIDIA/warp/issues/409)).
- Fix autodiff Jacobian computation in `wp.autograd.jacobian()` where in some cases gradients were not zeroed-out properly.
- Fix plotting issues in `wp.autograd.jacobian_plot()`.
- Fix the `len()` operator returning the total size of a matrix instead of its first dimension.
- Fix gradient instability in rigid-body contact handling for `wp.sim.SemiImplicitIntegrator` and
  `wp.sim.FeatherstoneIntegrator` ([GH-349](https://github.com/NVIDIA/warp/issues/349)).
- Fix overload resolution of generic Warp functions with default arguments.
- Fix rendering of arrows with different `up_axis`, `color` in `OpenGLRenderer` ([GH-448](https://github.com/NVIDIA/warp/issues/448)).
- Fix bugs when converting `__cuda_array_interface__` arrays to Warp ([GH-763](https://github.com/NVIDIA/warp/issues/763)).

## [1.5.1] - 2025-01-02

### Added

- Add PyTorch basics and custom operators notebooks to the `notebooks` directory.
- Update PyTorch interop docs to include section on custom operators
  ([docs](https://nvidia.github.io/warp/stable/user_guide/interoperability/pytorch.html#using-pytorch-custom-operators-pytorch-2-4-0)).

### Fixed

- warp.sim: Fix a bug in which the color-balancing algorithm was not updating the colorings.
- Fix custom colors being not being updated when rendering meshes with static topology in OpenGL
  ([GH-343](https://github.com/NVIDIA/warp/issues/343)).
- Fix `wp.launch_tiled()` not returning a `Launch` object when passed `record_cmd=True`.
- Fix default arguments not being resolved for `wp.func` when called from Python's runtime
  ([GH-386](https://github.com/NVIDIA/warp/issues/386)).
- Array overwrite tracking: Fix issue with not marking arrays passed to `wp.atomic_add()`, `wp.atomic_sub()`,
  `wp.atomic_max()`, or `wp.atomic_min()` as being written to ([GH-378](https://github.com/NVIDIA/warp/issues/378)).
- Fix for occasional failure to update `.meta` files into Warp kernel cache on Windows.
- Fix the OpenGL renderer not being able to run without a CUDA device available
  ([GH-344](https://github.com/NVIDIA/warp/issues/344)).
- Fix incorrect CUDA driver function versions ([GH-402](https://github.com/NVIDIA/warp/issues/402)).

## [1.5.0] - 2024-12-02

### Added

- Support for cooperative tile-based primitives using cuBLASDx and cuFFTDx, please see the tile
  [documentation](https://nvidia.github.io/warp/stable/user_guide/programming_model/tiles.html) for details.
- Expose a `reversed()` built-in for iterators ([GH-311](https://github.com/NVIDIA/warp/issues/311)).
- Support for saving Volumes into `.nvdb` files with the `save_to_nvdb` method.
- warp.fem: Add `wp.fem.Trimesh3D` and `wp.fem.Quadmesh3D` geometry types for 3D surfaces with new `example_distortion_energy` example.
- warp.fem: Add `"add"` option to `wp.fem.integrate()` for accumulating integration result to existing output.
- warp.fem: Add `"assembly"` option to `wp.fem.integrate()` for selecting between more memory-efficient or more
  computationally efficient integration algorithms.
- warp.fem: Add Nédélec (first kind) and Raviart-Thomas vector-valued function spaces
  providing conforming discretization of `curl` and `div` operators, respectively.
- warp.sim: Add a graph coloring module that supports converting trimesh into a vertex graph and applying coloring.
  The `wp.sim.ModelBuilder` now includes methods to color particles for use with `wp.sim.VBDIntegrator()`,
  users should call `builder.color()` before finalizing assets.
- warp.sim: Add support for a per-particle radius for soft-body triangle contact using the `wp.sim.Model.particle_radius`
  array, replacing the previous
  hard-coded value of 0.01 ([GH-329](https://github.com/NVIDIA/warp/issues/329)).
- Add a `particle_radius` parameter to `wp.sim.ModelBuilder.add_cloth_mesh()` and `wp.sim.ModelBuilder.add_cloth_grid()`
  to set a uniform radius for the added particles.
- Document `wp.array` attributes ([GH-364](https://github.com/NVIDIA/warp/issues/364)).
- Document time-to-compile tradeoffs when using vector component assignment statements in kernels.
- Add introductory Jupyter notebooks to the `notebooks` directory.

### Changed

- Drop support for Python 3.7; Python 3.8 is now the minimum-supported version.
- Promote the `wp.Int`, `wp.Float`, and `wp.Scalar` generic annotation types to the public API.
- warp.fem: Simplify querying neighboring cell quantities when integrating on sides using new
  `wp.fem.cells()`, `wp.fem.to_inner_cell()`, `wp.fem.to_outer_cell()` operators.
- Show an error message when the type returned by a function differs from its annotation, which would have led to the compilation stage failing.
- Clarify that `wp.randn()` samples a normal distribution of mean 0 and variance 1.
- Raise error when passing more than 32 variadic argument to the `wp.printf()` built-in.

### Fixed

- Fix `place` setting of paddle backend.
- warp.fem: Fix tri-cubic shape functions on quadrilateral meshes.
- warp.fem: Fix caching of integrand kernels when changing code-generation options.
- Fix `wp.expect_neq()` overloads missing for scalar types.
- Fix an error when a `wp.kernel` or a `wp.func` object is annotated to return a `None` value.
- Fix error when reading multi-volume, BLOSC-compressed `.nvdb` files.
- Fix `wp.printf()` erroring out when no variadic arguments are passed ([GH-333](https://github.com/NVIDIA/warp/issues/333)).
- Fix memory access issues in soft-rigid contact collisions ([GH-362](https://github.com/NVIDIA/warp/issues/362)).
- Fix gradient propagation for in-place addition/subtraction operations on custom vector-type arrays.
- Fix the OpenGL renderer's window not closing when clicking the X button.
- Fix the OpenGL renderer's camera snapping to a different direction from the initial camera's orientation when first looking around.
- Fix custom colors being ignored when rendering meshes in OpenGL ([GH-343](https://github.com/NVIDIA/warp/issues/343)).
- Fix topology updates not being supported by the the OpenGL renderer.

## [1.4.2] - 2024-11-13

### Changed

- Make the output of `wp.print()` in backward kernels consistent for all supported data types.

### Fixed

- Fix to relax the integer types expected when indexing arrays (regression in `1.3.0`).
- Fix printing vector and matrix adjoints in backward kernels.
- Fix kernel compile error when printing structs.
- Fix an incorrect user function being sometimes resolved when multiple overloads are available with array parameters with different `dtype` values.
- Fix error being raised when static and dynamic for-loops are written in sequence with the same iteration variable names ([GH-331](https://github.com/NVIDIA/warp/issues/331)).
- Fix an issue with the `Texture Write` node, used in the Mandelbrot Omniverse sample, sometimes erroring out in multi-GPU environments.
- Code generation of in-place multiplication and division operations (regression introduced in a69d061)([GH-342](https://github.com/NVIDIA/warp/issues/342)).

## [1.4.1] - 2024-10-15

### Fixed

- Fix `iter_reverse()` not working as expected for ranges with steps other than 1 ([GH-311](https://github.com/NVIDIA/warp/issues/311)).
- Fix potential out-of-bounds memory access when a `wp.sparse.BsrMatrix` object is reused for storing matrices of different shapes.
- Fix robustness to very low desired tolerance in `wp.fem.utils.symmetric_eigenvalues_qr`.
- Fix invalid code generation error messages when nesting dynamic and static for-loops.
- Fix caching of kernels with static expressions.
- Fix `ModelBuilder.add_builder(builder)` to correctly update `articulation_start` and thereby `articulation_count` when `builder` contains more than one articulation.
- Re-introduced the `wp.rand*()`, `wp.sample*()`, and `wp.poisson()` onto the Python scope to revert a breaking change.

## [1.4.0] - 2024-10-01

### Added

- Support for a new `wp.static(expr)` function that allows arbitrary Python expressions to be evaluated at the time of
  function/kernel definition ([docs](https://nvidia.github.io/warp/stable/user_guide/programming_model/code_generation.html#static-expressions)).
- Support for stream priorities to hint to the device that it should process pending work
  in high-priority streams over pending work in low-priority streams when possible
  ([docs](https://nvidia.github.io/warp/stable/user_guide/execution_and_performance/concurrency.html#stream-priorities)).
- Adaptive sparse grid geometry to `warp.fem` ([docs](https://nvidia.github.io/warp/stable/domain_modules/fem.html#adaptivity)).
- Support for defining `wp.kernel` and `wp.func` objects from within closures.
- Support for defining multiple versions of kernels, functions, and structs without manually assigning unique keys.
- Support for default argument values for user functions decorated with `wp.func`.
- Allow passing custom launch dimensions to `jax_kernel()` ([GH-310](https://github.com/NVIDIA/warp/pull/310)).
- JAX interoperability examples for sharding and matrix multiplication ([docs](https://nvidia.github.io/warp/stable/user_guide/interoperability/jax.html#distributed-computation-with-shard-map)).
- Interoperability support for the PaddlePaddle ML framework ([GH-318](https://github.com/NVIDIA/warp/pull/318)).
- Support `wp.mod()` for vector types ([GH-282](https://github.com/NVIDIA/warp/issues/282)).
- Expose the modulo operator `%` to Python's runtime scalar and vector types.
- Support for fp64 `atomic_add`, `atomic_max`, and `atomic_min` ([GH-284](https://github.com/NVIDIA/warp/issues/284)).
- Support for quaternion indexing (e.g. `q.w`).
- Support shadowing builtin functions ([GH-308](https://github.com/NVIDIA/warp/issues/308)).
- Support for redefining function overloads.
- Add an ocean sample to the `omni.warp` extension.
- `warp.sim.VBDIntegrator` now supports body-particle collision.
- Add a [contributing guide](https://nvidia.github.io/warp/stable/project/contribution_guide.html) to the Sphinx docs .
- Add documentation for dynamic code generation ([docs](https://nvidia.github.io/warp/stable/user_guide/programming_model/code_generation.html#dynamic-kernel-creation)).

### Changed

- `wp.sim.Model.edge_indices` now includes boundary edges.
- Unexposed `wp.rand*()`, `wp.sample*()`, and `wp.poisson()` from the Python scope.
- Skip unused functions in module code generation, improving performance.
- Avoid reloading modules if their content does not change, improving performance.
- `wp.Mesh.points` is now a property instead of a raw data member, its reference can be changed after the mesh is initialized.
- Improve error message when invalid objects are referenced in a Warp kernel.
- `if`/`else`/`elif` statements with constant conditions are resolved at compile time with no branches being inserted in the generated code.
- Include all non-hidden builtins in the stub file.
- Improve accuracy of symmetric eigenvalues routine in `warp.fem`.

### Fixed

- Fix for `wp.func` erroring out when defining a `Tuple` as a return type hint ([GH-302](https://github.com/NVIDIA/warp/issues/302)).
- Fix array in-place op (`+=`, `-=`) adjoints to compute gradients correctly in the backwards pass
- Fix vector, matrix in-place assignment adjoints to compute gradients correctly in the backwards pass, e.g.: `v[1] = x`
- Fix a bug in which Python docstrings would be created as local function variables in generated code.
- Fix a bug with autograd array access validation in functions from different modules.
- Fix a rare crash during error reporting on some systems due to glibc mismatches.
- Handle `--num_tiles 1` in `example_render_opengl.py` ([GH-306](https://github.com/NVIDIA/warp/pull/306)).
- Fix the computation of body contact forces in `FeatherstoneIntegrator` when bodies and particles collide.
- Fix bug in `FeatherstoneIntegrator` where `eval_rigid_jacobian` could give incorrect results or reach an infinite
  loop when the body and joint indices were not in the same order. Added `Model.joint_ancestor` to fix the indexing
  from a joint to its parent joint in the articulation.
- Fix wrong vertex index passed to `add_edges()` called from `ModelBuilder.add_cloth_mesh()` ([GH-319](https://github.com/NVIDIA/warp/issues/319)).
- Add a workaround for uninitialized memory read warning in the `compute-sanitizer` initcheck tool when using `wp.Mesh`.
- Fix name clashes when Warp functions and structs are returned from Python functions multiple times.
- Fix name clashes between Warp functions and structs defined in different modules.
- Fix code generation errors when overloading generic kernels defined in a Python function.
- Fix issues with unrelated functions being treated as overloads (e.g., closures).
- Fix handling of `stream` argument in `array.__dlpack__()`.
- Fix a bug related to reloading CPU modules.
- Fix a crash when kernel functions are not found in CPU modules.
- Fix conditions not being evaluated as expected in `while` statements.
- Fix printing Boolean and 8-bit integer values.
- Fix array interface type strings used for Boolean and 8-bit integer values.
- Fix initialization error when setting struct members.
- Fix Warp not being initialized upon entering a `wp.Tape` context.
- Use `kDLBool` instead of `kDLUInt` for DLPack interop of Booleans.

## [1.3.3] - 2024-09-04

- Bug fixes
  - Fix an aliasing issue with zero-copy array initialization from NumPy introduced in Warp 1.3.0.
  - Fix `wp.Volume.load_from_numpy()` behavior when `bg_value` is a sequence of values ([GH-312](https://github.com/NVIDIA/warp/issues/312)).

## [1.3.2] - 2024-08-30

- Bug fixes
  - Fix accuracy of 3x3 SVD ``wp.svd3`` with fp64 numbers ([GH-281](https://github.com/NVIDIA/warp/issues/281)).
  - Fix module hashing when a kernel argument contained a struct array ([GH-287](https://github.com/NVIDIA/warp/issues/287)).
  - Fix a bug in `wp.bvh_query_ray()` where the direction instead of the reciprocal direction was used ([GH-288](https://github.com/NVIDIA/warp/issues/288)).
  - Fix errors when launching a CUDA graph after a module is reloaded. Modules that were used during graph capture
    will no longer be unloaded before the graph is released.
  - Fix a bug in `wp.sim.collide.triangle_closest_point_barycentric()` where the returned barycentric coordinates may be
    incorrect when the closest point lies on an edge.
  - Fix 32-bit overflow when array shape is specified using `np.int32`.
  - Fix handling of integer indices in the `input_output_mask` argument to `autograd.jacobian` and
    `autograd.jacobian_fd` ([GH-289](https://github.com/NVIDIA/warp/issues/289)).
  - Fix `ModelBuilder.collapse_fixed_joints()` to correctly update the body centers of mass and the
    `ModelBuilder.articulation_start` array.
  - Fix precedence of closure constants over global constants.
  - Fix quadrature point indexing in `wp.fem.ExplicitQuadrature` (regression from 1.3.0).
- Documentation improvements
  - Add missing return types for built-in functions.
  - Clarify that atomic operations also return the previous value.
  - Clarify that `wp.bvh_query_aabb()` returns parts that overlap the bounding volume.

## [1.3.1] - 2024-07-27

- Remove `wp.synchronize()` from PyTorch autograd function example
- `Tape.check_kernel_array_access()` and `Tape.reset_array_read_flags()` are now private methods.
- Fix reporting unmatched argument types

## [1.3.0] - 2024-07-25

- Warp Core improvements
  - Update to CUDA 12.x by default (requires NVIDIA driver 525 or newer), please see [README.md](https://github.com/nvidia/warp?tab=readme-ov-file#installing) for commands to install CUDA 11.x binaries for older drivers
  - Add information to the module load print outs to indicate whether a module was
  compiled `(compiled)`, loaded from the cache `(cached)`, or was unable to be
  loaded `(error)`.
  - `wp.config.verbose = True` now also prints out a message upon the entry to a `wp.ScopedTimer`.
  - Add `wp.clear_kernel_cache()` to the public API. This is equivalent to `wp.build.clear_kernel_cache()`.
  - Add code-completion support for `wp.config` variables.
  - Remove usage of a static task (thread) index for CPU kernels to address multithreading concerns ([GH-224](https://github.com/NVIDIA/warp/issues/224))
  - Improve error messages for unsupported Python operations such as sequence construction in kernels
  - Update `wp.matmul()` CPU fallback to use dtype explicitly in `np.matmul()` call
  - Add support for PEP 563's `from __future__ import annotations` ([GH-256](https://github.com/NVIDIA/warp/issues/256)).
  - Allow passing external arrays/tensors to `wp.launch()` directly via `__cuda_array_interface__` and `__array_interface__`, up to 2.5x faster conversion from PyTorch
  - Add faster Torch interop path using `return_ctype` argument to `wp.from_torch()`
  - Handle incompatible CUDA driver versions gracefully
  - Add `wp.abs()` and `wp.sign()` for vector types
  - Expose scalar arithmetic operators to Python's runtime (e.g.: `wp.float16(1.23) * wp.float16(2.34)`)
  - Add support for creating volumes with anisotropic transforms
  - Allow users to pass function arguments by keyword in a kernel using standard Python calling semantics
  - Add additional documentation and examples demonstrating `wp.copy()`, `wp.clone()`, and `array.assign()` differentiability
  - Add `__new__()` methods for all class `__del__()` methods to handle when a class instance is created but not instantiated before garbage collection
  - Implement the assignment operator for `wp.quat`
  - Make the geometry-related built-ins available only from within kernels
  - Rename the API-facing query types to remove their `_t` suffix: `wp.BVHQuery`, `wp.HashGridQuery`, `wp.MeshQueryAABB`, `wp.MeshQueryPoint`, and `wp.MeshQueryRay`
  - Add `wp.array(ptr=...)` to allow initializing arrays from pointer addresses inside of kernels ([GH-206](https://github.com/NVIDIA/warp/issues/206))

- `warp.autograd` improvements:
  - New `warp.autograd` module with utility functions `gradcheck()`, `jacobian()`, and `jacobian_fd()` for debugging kernel Jacobians ([docs](https://nvidia.github.io/warp/stable/user_guide/differentiability.html#debugging-gradients))
  - Add array overwrite detection, if `wp.config.verify_autograd_array_access` is true in-place operations on arrays on the Tape that could break gradient computation will be detected ([docs](https://nvidia.github.io/warp/stable/user_guide/differentiability.html#array-overwrite-tracking))
  - Fix bug where modification of `@wp.func_replay` functions and native snippets would not trigger module recompilation
  - Add documentation for dynamic loop autograd limitations

- `warp.sim` improvements:
  - Improve memory usage and performance for rigid body contact handling when `self.rigid_mesh_contact_max` is zero (default behavior).
  - The `mask` argument to `wp.sim.eval_fk()` now accepts both integer and boolean arrays to mask articulations.
  - Fix handling of `ModelBuilder.joint_act` in `ModelBuilder.collapse_fixed_joints()` (affected floating-base systems)
  - Fix and improve implementation of `ModelBuilder.plot_articulation()` to visualize the articulation tree of a rigid-body mechanism
  - Fix ShapeInstancer `__new__()` method (missing instance return and `*args` parameter)
  - Fix handling of `upaxis` variable in `ModelBuilder` and the rendering thereof in `OpenGLRenderer`

- `warp.sparse` improvements:
  - Sparse matrix allocations (from `bsr_from_triplets()`, `bsr_axpy()`, etc.) can now be captured in CUDA graphs; exact number of non-zeros can be optionally requested asynchronously.
  - `bsr_assign()` now supports changing block shape (including CSR/BSR conversions)
  - Add Python operator overloads for common sparse matrix operations, e.g `A += 0.5 * B`, `y = x @ C`

- `warp.fem` new features and fixes:
  - Support for variable number of nodes per element
  - Global `wp.fem.lookup()` operator now supports `wp.fem.Tetmesh` and `wp.fem.Trimesh2D` geometries
  - Simplified defining custom subdomains (`wp.fem.Subdomain`), free-slip boundary conditions
  - New field types: `wp.fem.UniformField`, `wp.fem.ImplicitField` and `wp.fem.NonconformingField`
  - New `streamlines`, `magnetostatics` and `nonconforming_contact` examples, updated `mixed_elasticity` to use a nonlinear model
  - Function spaces can now export VTK-compatible cells for visualization
  - Fixed edge cases with NanoVDB function spaces
  - Fixed differentiability of `wp.fem.PicQuadrature` w.r.t. positions and measures

## [1.2.2] - 2024-07-04

- Fix hashing of replay functions and snippets
- Add additional documentation and examples demonstrating `wp.copy()`, `wp.clone()`, and `array.assign()` differentiability
- Add `__new__()` methods for all class `__del__()` methods to
  handle when a class instance is created but not instantiated before garbage collection.
- Add documentation for dynamic loop autograd limitations
- Allow users to pass function arguments by keyword in a kernel using standard Python calling semantics
- Implement the assignment operator for `wp.quat`
- Support for NumPy >= 2.0

## [1.2.1] - 2024-06-14

- Fix generic function caching
- Fix Warp not being initialized when constructing arrays with `wp.array()`
- Fix `wp.is_mempool_access_supported()` not resolving the provided device arguments to `wp.context.Device`

## [1.2.0] - 2024-06-06

- Add a not-a-number floating-point constant that can be used as `wp.NAN` or `wp.nan`.
- Add `wp.isnan()`, `wp.isinf()`, and `wp.isfinite()` for scalars, vectors, matrices, etc.
- Improve kernel cache reuse by hashing just the local module constants. Previously, a
  module's hash was affected by all `wp.constant()` variables declared in a Warp program.
- Revised module compilation process to allow multiple processes to use the same kernel cache directory.
  Cached kernels will now be stored in hash-specific subdirectory.
- Add runtime checks for `wp.MarchingCubes` on field dimensions and size
- Fix memory leak in `wp.Mesh` BVH ([GH-225](https://github.com/NVIDIA/warp/issues/225))
- Use C++17 when building the Warp library and user kernels
- Increase PTX target architecture up to `sm_75` (from `sm_70`), enabling Turing ISA features
- Extended NanoVDB support (see `warp.Volume`):
  - Add support for data-agnostic index grids, allocation at voxel granularity
  - New `wp.volume_lookup_index()`, `wp.volume_sample_index()` and generic `wp.volume_sample()`/`wp.volume_lookup()`/`wp.volume_store()` kernel-level functions
  - Zero-copy aliasing of in-memory grids, support for multi-grid buffers
  - Grid introspection and blind data access capabilities
  - `warp.fem` can now work directly on NanoVDB grids using `warp.fem.Nanogrid`
  - Fixed `wp.volume_sample_v()` and `wp.volume_store_*()` adjoints
  - Prevent `wp.volume_store()` from overwriting grid background values
- Improve validation of user-provided fields and values in `warp.fem`
- Support headless rendering of `wp.render.OpenGLRenderer` via `pyglet.options["headless"] = True`
- `wp.render.RegisteredGLBuffer` can fall back to CPU-bound copying if CUDA/OpenGL interop is not available
- Clarify terms for external contributions, please see CONTRIBUTING.md for details
- Improve performance of `wp.sparse.bsr_mm()` by ~5x on benchmark problems
- Fix for XPBD incorrectly indexing into of joint actuations `joint_act` arrays
- Fix for mass matrix gradients computation in `wp.sim.FeatherstoneIntegrator()`
- Fix for handling of `--msvc_path` in build scripts
- Fix for `wp.copy()` params to record dest and src offset parameters on `wp.Tape()`
- Fix for `wp.randn()` to ensure return values are finite
- Fix for slicing of arrays with gradients in kernels
- Fix for function overload caching, ensure module is rebuilt if any function overloads are modified
- Fix for handling of `bool` types in generic kernels
- Publish CUDA 12.5 binaries for Hopper support, see <https://github.com/nvidia/warp?tab=readme-ov-file#installing> for details

## 1.1.1 - 2024-05-24

- `wp.init()` is no longer required to be called explicitly and will be performed on first call to the API
- Speed up `omni.warp.core`'s startup time

## [1.1.0] - 2024-05-09

- Support returning a value from `@wp.func_native` CUDA functions using type hints
- Improved differentiability of the `wp.sim.FeatherstoneIntegrator`
- Fix gradient propagation for rigid body contacts in `wp.sim.collide()`
- Added support for event-based timing, see `wp.ScopedTimer()`
- Added Tape visualization and debugging functions, see `wp.Tape.visualize()`
- Support constructing Warp arrays from objects that define the `__cuda_array_interface__` attribute
- Support copying a struct to another device, use `struct.to(device)` to migrate struct arrays
- Allow rigid shapes to not have any collisions with other shapes in `wp.sim.Model`
- Change default test behavior to test redundant GPUs (up to 2x)
- Test each example in an individual subprocess
- Polish and optimize various examples and tests
- Allow non-contiguous point arrays to be passed to `wp.HashGrid.build()`
- Upgrade LLVM to 18.1.3 for from-source builds and Linux x86-64 builds
- Build DLL source code as C++17 and require GCC 9.4 as a minimum
- Array clone, assign, and copy are now differentiable
- Use `Ruff` for formatting and linting
- Various documentation improvements (infinity, math constants, etc.)
- Improve URDF importer, handle joint armature
- Allow builtins.bool to be used in Warp data structures
- Use external gradient arrays in backward passes when passed to `wp.launch()`
- Add Conjugate Residual linear solver, see `wp.optim.linear.cr()`
- Fix propagation of gradients on aliased copy of variables in kernels
- Facilitate debugging and speed up `import warp` by eliminating raising any exceptions
- Improve support for nested vec/mat assignments in structs
- Recommend Python 3.9 or higher, which is required for JAX and soon PyTorch.
- Support gradient propagation for indexing sliced multi-dimensional arrays, i.e. `a[i][j]` vs. `a[i, j]`
- Provide an informative message if setting DLL C-types failed, instructing to try rebuilding the library

## 1.0.3 - 2024-04-17

- Add a `support_level` entry to the configuration file of the extensions

## [1.0.2] - 2024-03-22

- Make examples runnable from any location
- Fix the examples not running directly from their Python file
- Add the example gallery to the documentation
- Update `README.md` examples USD location
- Update `example_graph_capture.py` description

## [1.0.1] - 2024-03-15

- Document Device `total_memory` and `free_memory`
- Documentation for allocators, streams, peer access, and generics
- Changed example output directory to current working directory
- Added `python -m warp.examples.browse` for browsing the examples folder
- Print where the USD stage file is being saved
- Added `examples/optim/example_walker.py` sample
- Make the drone example not specific to USD
- Reduce the time taken to run some examples
- Optimise rendering points with a single colour
- Clarify an error message around needing USD
- Raise exception when module is unloaded during graph capture
- Added `wp.synchronize_event()` for blocking the host thread until a recorded event completes
- Flush C print buffers when ending `stdout` capture
- Remove more unneeded CUTLASS files
- Allow setting mempool release threshold as a fractional value

## [1.0.0] - 2024-03-07

- Add `FeatherstoneIntegrator` which provides more stable simulation of articulated rigid body dynamics in generalized coordinates (`State.joint_q` and `State.joint_qd`)
- Introduce `warp.sim.Control` struct to store control inputs for simulations (optional, by default the `Model` control inputs are used as before); integrators now have a different simulation signature: `integrator.simulate(model: Model, state_in: State, state_out: State, dt: float, control: Control)`
- `joint_act` can now behave in 3 modes: with `joint_axis_mode` set to `JOINT_MODE_FORCE` it behaves as a force/torque, with `JOINT_MODE_VELOCITY` it behaves as a velocity target, and with `JOINT_MODE_POSITION` it behaves as a position target; `joint_target` has been removed
- Add adhesive contact to Euler integrators via `Model.shape_materials.ka` which controls the contact distance at which the adhesive force is applied
- Improve handling of visual/collision shapes in URDF importer so visual shapes are not involved in contact dynamics
- Experimental JAX kernel callback support
- Improve module load exception message
- Add `wp.ScopedCapture`
- Removing `enable_backward` warning for callables
- Copy docstrings and annotations from wrapped kernels, functions, structs

## [0.15.1] - 2024-03-05

- Add examples assets to the wheel packages
- Fix broken image link in documentation
- Fix codegen for custom grad functions calling their respective forward functions
- Fix custom grad function handling for functions that have no outputs
- Fix issues when `wp.config.quiet = True`

## [0.15.0] - 2024-03-04

- Add thumbnails to examples gallery
- Apply colored lighting to examples
- Moved `examples` directory under `warp/`
- Add example usage to `python -m warp.tests --help`
- Adding `torch.autograd.function` example + docs
- Add error-checking to array shapes during creation
- Adding `example_graph_capture`
- Add a Diffsim Example of a Drone
- Fix `verify_fp` causing compiler errors and support CPU kernels
- Fix to enable `matmul` to be called in CUDA graph capture
- Enable mempools by default
- Update `wp.launch` to support tuple args
- Fix BiCGSTAB and GMRES producing NaNs when converging early
- Fix warning about backward codegen being disabled in `test_fem`
- Fix `assert_np_equal` when NaN's and tolerance are involved
- Improve error message to discern between CUDA being disabled or not supported
- Support cross-module functions with user-defined gradients
- Suppress superfluous CUDA error when ending capture after errors
- Make output during initialization atomic
- Add `warp.config.max_unroll`, fix custom gradient unrolling
- Support native replay snippets using `@wp.func_native(snippet, replay_snippet=replay_snippet)`
- Look for the CUDA Toolkit in default locations if the `CUDA_PATH` environment variable or `--cuda_path` build option are not used
- Added `wp.ones()` to efficiently create one-initialized arrays
- Rename `wp.config.graph_capture_module_load_default` to `wp.config.enable_graph_capture_module_load_by_default`

## 0.14.0 - 2024-02-19

- Add support for CUDA pooled (stream-ordered) allocators
  - Support memory allocation during graph capture
  - Support copying non-contiguous CUDA arrays during graph capture
  - Improved memory allocation/deallocation performance with pooled allocators
  - Use `wp.config.enable_mempools_at_init` to enable pooled allocators during Warp initialization (if supported)
  - `wp.is_mempool_supported()` - check if a device supports pooled allocators
  - `wp.is_mempool_enabled()`, `wp.set_mempool_enabled()` - enable or disable pooled allocators per device
  - `wp.set_mempool_release_threshold()`, `wp.get_mempool_release_threshold()` - configure memory pool release threshold
- Add support for direct memory access between devices
  - Improved peer-to-peer memory transfer performance if access is enabled
  - Caveat: enabling peer access may impact memory allocation/deallocation performance and increase memory consumption
  - `wp.is_peer_access_supported()` - check if the memory of a device can be accessed by a peer device
  - `wp.is_peer_access_enabled()`, `wp.set_peer_access_enabled()` - manage peer access for memory allocated using default CUDA allocators
  - `wp.is_mempool_access_supported()` - check if the memory pool of a device can be accessed by a peer device
  - `wp.is_mempool_access_enabled()`, `wp.set_mempool_access_enabled()` - manage access for memory allocated using pooled CUDA allocators
- Refined stream synchronization semantics
  - `wp.ScopedStream` can synchronize with the previous stream on entry and/or exit (only sync on entry by default)
  - Functions taking an optional stream argument do no implicit synchronization for max performance (e.g., `wp.copy()`, `wp.launch()`, `wp.capture_launch()`)
- Support for passing a custom `deleter` argument when constructing arrays
  - Deprecation of `owner` argument - use `deleter` to transfer ownership
- Optimizations for various core API functions (e.g., `wp.zeros()`, `wp.full()`, and more)
- Fix `wp.matmul()` to always use the correct CUDA context
- Fix memory leak in BSR transpose
- Fix stream synchronization issues when copying non-contiguous arrays
- API change: `wp.matmul()` no longer accepts a device as a parameter; instead, it infers the correct device from the arrays being multiplied
- Updated DLPack utilities to the latest published standard
  - External arrays can be imported into Warp directly, e.g., `wp.from_dlpack(external_array)`
  - Warp arrays can be exported to consumer frameworks directly, e.g., `jax.dlpack.from_dlpack(warp_array)`
  - Added CUDA stream synchronization for CUDA arrays
  - The original DLPack protocol can still be used for better performance when stream synchronization is not required, see interoperability docs for details
  - `warp.to_dlpack()` is about 3-4x faster in common cases
  - `warp.from_dlpack()` is about 2x faster when called with a DLPack capsule
  - Fixed a small CPU memory leak related to DLPack interop
- Improved performance of creating arrays

## 0.13.1 - 2024-02-22

- Ensure that the results from the `Noise Deform` are deterministic across different Kit sessions

## [0.13.0] - 2024-02-16

- Update the license to *NVIDIA Software License*, allowing commercial use (see `LICENSE.md`)
- Add `CONTRIBUTING.md` guidelines (for NVIDIA employees)
- Hash CUDA `snippet` and `adj_snippet` strings to fix caching
- Fix `build_docs.py` on Windows
- Add missing `.py` extension to `warp/tests/walkthrough_debug`
- Allow `wp.bool` usage in vector and matrix types

## 0.12.0 - 2024-02-05

- Add a warning when the `enable_backward` setting is set to `False` upon calling `wp.Tape.backward()`
- Fix kernels not being recompiled as expected when defined using a closure
- Change the kernel cache appauthor subdirectory to just "NVIDIA"
- Ensure that gradients attached to PyTorch tensors have compatible strides when calling `wp.from_torch()`
- Add a `Noise Deform` node for OmniGraph that deforms points using a perlin/curl noise

## [0.11.0] - 2024-01-23

- Re-release 1.0.0-beta.7 as a non-pre-release 0.11.0 version so it gets selected by `pip install warp-lang`.
- Introducing a new versioning and release process, detailed in `PACKAGING.md` and resembling that of [Python itself](https://devguide.python.org/developer-workflow/development-cycle/#devcycle):
  - The 0.11 release(s) can be found on the `release-0.11` branch.
  - Point releases (if any) go on the same minor release branch and only contain bug fixes, not new features.
  - The `public` branch, previously used to merge releases into and corresponding with the GitHub `main` branch, is retired.

## 1.0.0-beta.7 - 2024-01-23

- Ensure captures are always enclosed in `try`/`finally`
- Only include .py files from the warp subdirectory into wheel packages
- Fix an extension's sample node failing at parsing some version numbers
- Allow examples to run without USD when possible
- Add a setting to disable the main Warp menu in Kit
- Add iterative linear solvers, see `wp.optim.linear.cg`, `wp.optim.linear.bicgstab`, `wp.optim.linear.gmres`, and `wp.optim.linear.LinearOperator`
- Improve error messages around global variables
- Improve error messages around mat/vec assignments
- Support conversion of scalars to native/ctypes, e.g.: `float(wp.float32(1.23))` or `ctypes.c_float(wp.float32(1.23))`
- Add a constant for infinity, see `wp.inf`
- Add a FAQ entry about array assignments
- Add a mass spring cage diff simulation example, see `examples/example_diffsim_mass_spring_cage.py`
- Add `-s`, `--suite` option for only running tests belonging to the given suites
- Fix common spelling mistakes
- Fix indentation of generated code
- Show deprecation warnings only once
- Improve `wp.render.OpenGLRenderer`
- Create the extension's symlink to the *core library* at runtime
- Fix some built-ins failing to compile the backward pass when nested inside if/else blocks
- Update examples with the new variants of the mesh query built-ins
- Fix type members that weren't zero-initialized
- Fix missing adjoint function for `wp.mesh_query_ray()`

## [1.0.0-beta.6] - 2024-01-10

- Do not create CPU copy of grad array when calling `array.numpy()`
- Fix `assert_np_equal()` bug
- Support Linux AArch64 platforms, including Jetson/Tegra devices
- Add parallel testing runner (invoke with `python -m warp.tests`, use `warp/tests/unittest_serial.py` for serial testing)
- Fix support for function calls in `range()`
- `wp.matmul()` adjoints now accumulate
- Expand available operators (e.g. vector @ matrix, scalar as dividend) and improve support for calling native built-ins
- Fix multi-gpu synchronization issue in `sparse.py`
- Add depth rendering to `wp.render.OpenGLRenderer`, document `wp.render`
- Make `wp.atomic_min()`, `wp.atomic_max()` differentiable
- Fix error reporting using the exact source segment
- Add user-friendly mesh query overloads, returning a struct instead of overwriting parameters
- Address multiple differentiability issues
- Fix backpropagation for returning array element references
- Support passing the return value to adjoints
- Add point basis space and explicit point-based quadrature for `wp.fem`
- Support overriding the LLVM project source directory path using `build_lib.py --build_llvm --llvm_source_path=`
- Fix the error message for accessing non-existing attributes
- Flatten faces array for Mesh constructor in URDF parser

## [1.0.0-beta.5] - 2023-11-22

- Fix for kernel caching when function argument types change
- Fix code-gen ordering of dependent structs
- Fix for `wp.Mesh` build on MGPU systems
- Fix for name clash bug with adjoint code: <https://github.com/NVIDIA/warp/issues/154>
- Add `wp.frac()` for returning the fractional part of a floating point value
- Add support for custom native CUDA snippets using `@wp.func_native` decorator
- Add support for batched matmul with batch size > 2^16-1
- Add support for transposed CUTLASS `wp.matmul()` and additional error checking
- Add support for quad and hex meshes in `wp.fem`
- Detect and warn when C++ runtime doesn't match compiler during build, e.g.: ``libstdc++.so.6: version `GLIBCXX_3.4.30' not found``
- Documentation update for `wp.BVH`
- Documentation and simplified API for runtime kernel specialization `wp.Kernel`

## 1.0.0-beta.4 - 2023-11-01

- Add `wp.cbrt()` for cube root calculation
- Add `wp.mesh_furthest_point_no_sign()` to compute furthest point on a surface from a query point
- Add support for GPU BVH builds, 10-100x faster than CPU builds for large meshes
- Add support for chained comparisons, i.e.: `0 < x < 2`
- Add support for running `wp.fem` examples headless
- Fix for unit test determinism
- Fix for possible GC collection of array during graph capture
- Fix for `wp.utils.array_sum()` output initialization when used with vector types
- Coverage and documentation updates

## 1.0.0-beta.3 - 2023-10-19

- Add support for code coverage scans (test_coverage.py), coverage at 85% in `omni.warp.core`
- Add support for named component access for vector types, e.g.: `a = v.x`
- Add support for lvalue expressions, e.g.: `array[i] += b`
- Add casting constructors for matrix and vector types
- Add support for `type()` operator that can be used to return type inside kernels
- Add support for grid-stride kernels to support kernels with > 2^31-1 thread blocks
- Fix for multi-process initialization warnings
- Fix alignment issues with empty `wp.struct`
- Fix for return statement warning with tuple-returning functions
- Fix for `wp.batched_matmul()` registering the wrong function in the Tape
- Fix and document for `wp.sim` forward + inverse kinematics
- Fix for `wp.func` to return a default value if function does not return on all control paths
- Refactor `wp.fem` support for new basis functions, decoupled function spaces
- Optimizations for `wp.noise` functions, up to 10x faster in most cases
- Optimizations for `type_size_in_bytes()` used in array construction'

### Breaking Changes

- To support grid-stride kernels, `wp.tid()` can no longer be called inside `wp.func` functions.

## 1.0.0-beta.2 - 2023-09-01

- Fix for passing bool into `wp.func` functions
- Fix for deprecation warnings appearing on `stderr`, now redirected to `stdout`
- Fix for using `for i in wp.hash_grid_query(..)` syntax

## 1.0.0-beta.1 - 2023-08-29

- Fix for `wp.float16` being passed as kernel arguments
- Fix for compile errors with kernels using structs in backward pass
- Fix for `wp.Mesh.refit()` not being CUDA graph capturable due to synchronous temp. allocs
- Fix for dynamic texture example flickering / MGPU crashes demo in Kit by reusing `ui.DynamicImageProvider` instances
- Fix for a regression that disabled bundle change tracking in samples
- Fix for incorrect surface velocities when meshes are deforming in `OgnClothSimulate`
- Fix for incorrect lower-case when setting USD stage "up_axis" in examples
- Fix for incompatible gradient types when wrapping PyTorch tensor as a vector or matrix type
- Fix for adding open edges when building cloth constraints from meshes in `wp.sim.ModelBuilder.add_cloth_mesh()`
- Add support for `wp.fabricarray` to directly access Fabric data from Warp kernels, see <https://docs.omniverse.nvidia.com/kit/docs/usdrt.scenegraph/latest/usdrt_prim_selection.html> for examples
- Add support for user defined gradient functions, see `@wp.func_replay`, and `@wp.func_grad` decorators
- Add support for more OG attribute types in `omni.warp.from_omni_graph()`
- Add support for creating NanoVDB `wp.Volume` objects from dense NumPy arrays
- Add support for `wp.volume_sample_grad_f()` which returns the value + gradient efficiently from an NVDB volume
- Add support for LLVM fp16 intrinsics for half-precision arithmetic
- Add implementation of stochastic gradient descent, see `wp.optim.SGD`
- Add `wp.fem` framework for solving weak-form PDE problems (see <https://nvidia.github.io/warp/stable/domain_modules/fem.html>)
- Optimizations for `omni.warp` extension load time (2.2s to 625ms cold start)
- Make all `omni.ui` dependencies optional so that Warp unit tests can run headless
- Deprecation of `wp.tid()` outside of kernel functions, users should pass `tid()` values to `wp.func` functions explicitly
- Deprecation of `wp.sim.Model.flatten()` for returning all contained tensors from the model
- Add support for clamping particle max velocity in `wp.sim.Model.particle_max_velocity`
- Remove dependency on `urdfpy` package, improve MJCF parser handling of default values

## [0.10.1] - 2023-07-25

- Fix for large multidimensional kernel launches (> 2^32 threads)
- Fix for module hashing with generics
- Fix for unrolling loops with break or continue statements (will skip unrolling)
- Fix for passing boolean arguments to build_lib.py (previously ignored)
- Fix build warnings on Linux
- Fix for creating array of structs from NumPy structured array
- Fix for regression on kernel load times in Kit when using `wp.sim`
- Update `wp.array.reshape()` to handle `-1` dimensions
- Update margin used by for mesh queries when using `wp.sim.create_soft_body_contacts()`
- Improvements to gradient handling with `wp.from_torch()`, `wp.to_torch()` plus documentation

## 0.10.0 - 2023-07-05

- Add support for macOS universal binaries (x86 + aarch64) for M1+ support
- Add additional methods for SDF generation please see the following new methods:
  - `wp.mesh_query_point_nosign()` - closest point query with no sign determination
  - `wp.mesh_query_point_sign_normal()` - closest point query with sign from angle-weighted normal
  - `wp.mesh_query_point_sign_winding_number()` - closest point query with fast winding number sign determination
- Add CSR/BSR sparse matrix support, see `wp.sparse` module:
  - `wp.sparse.BsrMatrix`
  - `wp.sparse.bsr_zeros()`, `wp.sparse.bsr_set_from_triplets()` for construction
  - `wp.sparse.bsr_mm()`, `wp.sparse_bsr_mv()` for matrix-matrix and matrix-vector products respectively
- Add array-wide utilities:
  - `wp.utils.array_scan()` - prefix sum (inclusive or exclusive)
  - `wp.utils.array_sum()` - sum across array
  - `wp.utils.radix_sort_pairs()` - in-place radix sort (key,value) pairs
- Add support for calling `@wp.func` functions from Python (outside of kernel scope)
- Add support for recording kernel launches using a `wp.Launch` object that can be replayed with low overhead, use `wp.launch(..., record_cmd=True)` to generate a command object
- Optimizations for `wp.struct` kernel arguments, up to 20x faster launches for kernels with large structs or number of params
- Refresh USD samples to use bundle based workflow + change tracking
- Add Python API for manipulating mesh and point bundle data in OmniGraph, see `omni.warp.nodes` module, see `omni.warp.nodes.mesh_create_bundle()`, `omni.warp.nodes.mesh_get_points()`, etc
- Improvements to `wp.array`:
  - Fix a number of array methods misbehaving with empty arrays
  - Fix a number of bugs and memory leaks related to gradient arrays
  - Fix array construction when creating arrays in pinned memory from a data source in pageable memory
  - `wp.empty()` no longer zeroes-out memory and returns an uninitialized array, as intended
  - `array.zero_()` and `array.fill_()` work with non-contiguous arrays
  - Support wrapping non-contiguous NumPy arrays without a copy
  - Support preserving the outer dimensions of NumPy arrays when wrapping them as Warp arrays of vector or matrix types
  - Improve PyTorch and DLPack interop with Warp arrays of arbitrary vectors and matrices
  - `array.fill_()` can now take lists or other sequences when filling arrays of vectors or matrices, e.g. `arr.fill_([[1, 2], [3, 4]])`
  - `array.fill_()` now works with arrays of structs (pass a struct instance)
  - `wp.copy()` gracefully handles copying between non-contiguous arrays on different devices
  - Add `wp.full()` and `wp.full_like()`, e.g., `a = wp.full(shape, value)`
  - Add optional `device` argument to `wp.empty_like()`, `wp.zeros_like()`, `wp.full_like()`, and `wp.clone()`
  - Add `indexedarray` methods `.zero_()`, `.fill_()`, and `.assign()`
  - Fix `indexedarray` methods `.numpy()` and `.list()`
  - Fix `array.list()` to work with arrays of any Warp data type
  - Fix `array.list()` synchronization issue with CUDA arrays
  - `array.numpy()` called on an array of structs returns a structured NumPy array with named fields
  - Improve the performance of creating arrays
- Fix for `Error: No module named 'omni.warp.core'` when running some Kit configurations (e.g.: stubgen)
- Fix for `wp.struct` instance address being included in module content hash
- Fix codegen with overridden function names
- Fix for kernel hashing so it occurs after code generation and before loading to fix a bug with stale kernel cache
- Fix for `wp.BVH.refit()` when executed on the CPU
- Fix adjoint of `wp.struct` constructor
- Fix element accessors for `wp.float16` vectors and matrices in Python
- Fix `wp.float16` members in structs
- Remove deprecated `wp.ScopedCudaGuard()`, please use `wp.ScopedDevice()` instead

## [0.9.0] - 2023-06-01

- Add support for in-place modifications to vector, matrix, and struct types inside kernels (will warn during backward pass with `wp.verbose` if using gradients)
- Add support for step-through VSCode debugging of kernel code with standalone LLVM compiler, see `wp.breakpoint()`, and `walkthrough_debug.py`
- Add support for default values on built-in functions
- Add support for multi-valued `@wp.func` functions
- Add support for `pass`, `continue`, and `break` statements
- Add missing `__sincos_stret` symbol for macOS
- Add support for gradient propagation through `wp.Mesh.points`, and other cases where arrays are passed to native functions
- Add support for Python `@` operator as an alias for `wp.matmul()`
- Add XPBD support for particle-particle collision
- Add support for individual particle radii: `ModelBuilder.add_particle` has a new `radius` argument, `Model.particle_radius` is now a Warp array
- Add per-particle flags as a `Model.particle_flags` Warp array, introduce `PARTICLE_FLAG_ACTIVE` to define whether a particle is being simulated and participates in contact dynamics
- Add support for Python bitwise operators `&`, `|`, `~`, `<<`, `>>`
- Switch to using standalone LLVM compiler by default for `cpu` devices
- Split `omni.warp` into `omni.warp.core` for Omniverse applications that want to use the Warp Python module with minimal additional dependencies
- Disable kernel gradient generation by default inside Omniverse for improved compile times
- Fix for bounds checking on element access of vector/matrix types
- Fix for stream initialization when a custom (non-primary) external CUDA context has been set on the calling thread
- Fix for duplicate `@wp.struct` registration during hot reload
- Fix for array `unot()` operator so kernel writers can use `if not array:` syntax
- Fix for case where dynamic loops are nested within unrolled loops
- Change `wp.hash_grid_point_id()` now returns -1 if the `wp.HashGrid` has not been reserved before
- Deprecate `wp.Model.soft_contact_distance` which is now replaced by `wp.Model.particle_radius`
- Deprecate single scalar particle radius (should be a per-particle array)

## 0.8.2 - 2023-04-21

- Add `ModelBuilder.soft_contact_max` to control the maximum number of soft contacts that can be registered. Use `Model.allocate_soft_contacts(new_count)` to change count on existing `Model` objects.
- Add support for `bool` parameters
- Add support for logical boolean operators with `int` types
- Fix for `wp.quat()` default constructor
- Fix conditional reassignments
- Add sign determination using angle weighted normal version of `wp.mesh_query_point()` as `wp.mesh_query_sign_normal()`
- Add sign determination using winding number of `wp.mesh_query_point()` as `wp.mesh_query_sign_winding_number()`
- Add query point without sign determination `wp.mesh_query_no_sign()`

## 0.8.1 - 2023-04-13

- Fix for regression when passing flattened numeric lists as matrix arguments to kernels
- Fix for regressions when passing `wp.struct` types with uninitialized (`None`) member attributes

## 0.8.0 - 2023-04-05

- Add `Texture Write` node for updating dynamic RTX textures from Warp kernels / nodes
- Add multi-dimensional kernel support to Warp Kernel Node
- Add `wp.load_module()` to pre-load specific modules (pass `recursive=True` to load recursively)
- Add `wp.poisson()` for sampling Poisson distributions
- Add support for UsdPhysics schema see `wp.sim.parse_usd()`
- Add XPBD rigid body implementation plus diff. simulation examples
- Add support for standalone CPU compilation (no host-compiler) with LLVM backed, enable with `--standalone` build option
- Add support for per-timer color in `wp.ScopedTimer()`
- Add support for row-based construction of matrix types outside of kernels
- Add support for setting and getting row vectors for Python matrices, see `matrix.get_row()`, `matrix.set_row()`
- Add support for instantiating `wp.struct` types within kernels
- Add support for indexed arrays, `slice = array[indices]` will now generate a sparse slice of array data
- Add support for generic kernel params, use `def compute(param: Any):`
- Add support for `with wp.ScopedDevice("cuda") as device:` syntax (same for `wp.ScopedStream()`, `wp.Tape()`)
- Add support for creating custom length vector/matrices inside kernels, see `wp.vector()`, and `wp.matrix()`
- Add support for creating identity matrices in kernels with, e.g.: `I = wp.identity(n=3, dtype=float)`
- Add support for unary plus operator (`wp.pos()`)
- Add support for `wp.constant` variables to be used directly in Python without having to use `.val` member
- Add support for nested `wp.struct` types
- Add support for returning `wp.struct` from functions
- Add `--quick` build for faster local dev. iteration (uses a reduced set of SASS arches)
- Add optional `requires_grad` parameter to `wp.from_torch()` to override gradient allocation
- Add type hints for generic vector / matrix types in Python stubs
- Add support for custom user function recording in `wp.Tape()`
- Add support for registering CUTLASS `wp.matmul()` with tape backward pass
- Add support for grids with > 2^31 threads (each dimension may be up to INT_MAX in length)
- Add CPU fallback for `wp.matmul()`
- Optimizations for `wp.launch()`, up to 3x faster launches in common cases
- Fix `wp.randf()` conversion to float to reduce bias for uniform sampling
- Fix capture of `wp.func` and `wp.constant` types from inside Python closures
- Fix for CUDA on WSL
- Fix for matrices in structs
- Fix for transpose indexing for some non-square matrices
- Enable Python faulthandler by default
- Update to VS2019

### Breaking Changes

- `wp.constant` variables can now be treated as their true type, accessing the underlying value through `constant.val` is no longer supported
- `wp.sim.model.ground_plane` is now a `wp.array` to support gradient, users should call `builder.set_ground_plane()` to create the ground
- `wp.sim` capsule, cones, and cylinders are now aligned with the default USD up-axis

## 0.7.2 - 2023-02-15

- Reduce test time for vec/math types
- Clean-up CUDA disabled build pipeline
- Remove extension.gen.toml to make Kit packages Python version independent
- Handle additional cases for array indexing inside Python

## 0.7.1 - 2023-02-14

- Disabling some slow tests for Kit
- Make unit tests run on first GPU only by default

## [0.7.0] - 2023-02-13

- Add support for arbitrary length / type vector and matrices e.g.: `wp.vec(length=7, dtype=wp.float16)`, see `wp.vec()`, and `wp.mat()`
- Add support for `array.flatten()`, `array.reshape()`, and `array.view()` with NumPy semantics
- Add support for slicing `wp.array` types in Python
- Add `wp.from_ptr()` helper to construct arrays from an existing allocation
- Add support for `break` statements in ranged-for and while loops (backward pass support currently not implemented)
- Add built-in mathematic constants, see `wp.pi`, `wp.e`, `wp.log2e`, etc.
- Add built-in conversion between degrees and radians, see `wp.degrees()`, `wp.radians()`
- Add security pop-up for Kernel Node
- Improve error handling for kernel return values

## 0.6.3 - 2023-01-31

- Add DLPack utilities, see `wp.from_dlpack()`, `wp.to_dlpack()`
- Add Jax utilities, see `wp.from_jax()`, `wp.to_jax()`, `wp.device_from_jax()`, `wp.device_to_jax()`
- Fix for Linux Kit extensions OM-80132, OM-80133

## 0.6.2 - 2023-01-19

- Updated `wp.from_torch()` to support more data types
- Updated `wp.from_torch()` to automatically determine the target Warp data type if not specified
- Updated `wp.from_torch()` to support non-contiguous tensors with arbitrary strides
- Add CUTLASS integration for dense GEMMs, see `wp.matmul()` and `wp.matmul_batched()`
- Add QR and Eigen decompositions for `mat33` types, see `wp.qr3()`, and `wp.eig3()`
- Add default (zero) constructors for matrix types
- Add a flag to suppress all output except errors and warnings (set `wp.config.quiet = True`)
- Skip recompilation when Kernel Node attributes are edited
- Allow optional attributes for Kernel Node
- Allow disabling backward pass code-gen on a per-kernel basis, use `@wp.kernel(enable_backward=False)`
- Replace Python `imp` package with `importlib`
- Fix for quaternion slerp gradients (`wp.quat_slerp()`)

## 0.6.1 - 2022-12-05

- Fix for non-CUDA builds
- Fix strides computation in array_t constructor, fixes a bug with accessing mesh indices through mesh.indices[]
- Disable backward pass code generation for kernel node (4-6x faster compilation)
- Switch to linbuild for universal Linux binaries (affects TeamCity builds only)

## 0.6.0 - 2022-11-28

- Add support for CUDA streams, see `wp.Stream`, `wp.get_stream()`, `wp.set_stream()`, `wp.synchronize_stream()`, `wp.ScopedStream`
- Add support for CUDA events, see `wp.Event`, `wp.record_event()`, `wp.wait_event()`, `wp.wait_stream()`, `wp.Stream.record_event()`, `wp.Stream.wait_event()`, `wp.Stream.wait_stream()`
- Add support for PyTorch stream interop, see `wp.stream_from_torch()`, `wp.stream_to_torch()`
- Add support for allocating host arrays in pinned memory for asynchronous data transfers, use `wp.array(..., pinned=True)` (default is non-pinned)
- Add support for direct conversions between all scalar types, e.g.: `x = wp.uint8(wp.float64(3.0))`
- Add per-module option to enable fast math, use `wp.set_module_options({"fast_math": True})`, fast math is now *disabled* by default
- Add support for generating CUBIN kernels instead of PTX on systems with older drivers
- Add user preference options for CUDA kernel output ("ptx" or "cubin", e.g.: `wp.config.cuda_output = "ptx"` or per-module `wp.set_module_options({"cuda_output": "ptx"})`)
- Add kernel node for OmniGraph
- Add `wp.quat_slerp()`, `wp.quat_to_axis_angle()`, `wp.rotate_rodriquez()` and adjoints for all remaining quaternion operations
- Add support for unrolling for-loops when range is a `wp.constant`
- Add support for arithmetic operators on built-in vector / matrix types outside of `wp.kernel`
- Add support for multiple solution variables in `wp.optim` Adam optimization
- Add nested attribute support for `wp.struct` attributes
- Add missing adjoint implementations for spatial math types, and document all functions with missing adjoints
- Add support for retrieving NanoVDB tiles and voxel size, see `wp.Volume.get_tiles()`, and `wp.Volume.get_voxel_size()`
- Add support for store operations on integer NanoVDB volumes, see `wp.volume_store_i()`
- Expose `wp.Mesh` points, indices, as arrays inside kernels, see `wp.mesh_get()`
- Optimizations for `wp.array` construction, 2-3x faster on average
- Optimizations for URDF import
- Fix various deployment issues by statically linking with all CUDA libs
- Update warp.so/warp.dll to CUDA Toolkit 11.5

## 0.5.1 - 2022-11-01

- Fix for unit tests in Kit

## [0.5.0] - 2022-10-31

- Add smoothed particle hydrodynamics (SPH) example, see `example_sph.py`
- Add support for accessing `array.shape` inside kernels, e.g.: `width = arr.shape[0]`
- Add dependency tracking to hot-reload modules if dependencies were modified
- Add lazy acquisition of CUDA kernel contexts (save ~300Mb of GPU memory in MGPU environments)
- Add BVH object, see `wp.Bvh` and `bvh_query_ray()`, `bvh_query_aabb()` functions
- Add component index operations for `spatial_vector`, `spatial_matrix` types
- Add `wp.lerp()` and `wp.smoothstep()` builtins
- Add `wp.optim` module with implementation of the Adam optimizer for float and vector types
- Add support for transient Python modules (fix for Houdini integration)
- Add `wp.length_sq()`, `wp.trace()` for vector / matrix types respectively
- Add missing adjoints for `wp.quat_rpy()`, `wp.determinant()`
- Add `wp.atomic_min()`, `wp.atomic_max()` operators
- Add vectorized version of `wp.sim.model.add_cloth_mesh()`
- Add NVDB volume allocation API, see `wp.Volume.allocate()`, and `wp.Volume.allocate_by_tiles()`
- Add NVDB volume write methods, see `wp.volume_store_i()`, `wp.volume_store_f()`, `wp.volume_store_v()`
- Add MGPU documentation
- Add example showing how to compute Jacobian of multiple environments in parallel, see `example_jacobian_ik.py`
- Add `wp.Tape.zero()` support for `wp.struct` types
- Make SampleBrowser an optional dependency for Kit extension
- Make `wp.Mesh` object accept both 1d and 2d arrays of face vertex indices
- Fix for reloading of class member kernel / function definitions using `importlib.reload()`
- Fix for hashing of `wp.constants()` not invalidating kernels
- Fix for reload when multiple `.ptx` versions are present
- Improved error reporting during code-gen

## [0.4.3] - 2022-09-20

- Update all samples to use GPU interop path by default
- Fix for arrays > 2GB in length
- Add support for per-vertex USD mesh colors with `wp.render` class

## 0.4.2 - 2022-09-07

- Register Warp samples to the sample browser in Kit
- Add NDEBUG flag to release mode kernel builds
- Fix for particle solver node when using a large number of particles
- Fix for broken cameras in Warp sample scenes

## 0.4.1 - 2022-08-30

- Add geometry sampling methods, see `wp.sample_unit_cube()`, `wp.sample_unit_disk()`, etc
- Add `wp.lower_bound()` for searching sorted arrays
- Add an option for disabling code-gen of backward pass to improve compilation times, see `wp.set_module_options({"enable_backward": False})`, True by default
- Fix for using Warp from Script Editor or when module does not have a `__file__` attribute
- Fix for hot reload of modules containing `wp.func()` definitions
- Fix for debug flags not being set correctly on CUDA when `wp.config.mode == "debug"`, this enables bounds checking on CUDA kernels in debug mode
- Fix for code gen of functions that do not return a value

## 0.4.0 - 2022-08-09

- Fix for FP16 conversions on GPUs without hardware support
- Fix for `runtime = None` errors when reloading the Warp module
- Fix for PTX architecture version when running with older drivers, see `wp.config.ptx_target_arch`
- Fix for USD imports from `__init__.py`, defer them to individual functions that need them
- Fix for robustness issues with sign determination for `wp.mesh_query_point()`
- Fix for `wp.HashGrid` memory leak when creating/destroying grids
- Add CUDA version checks for toolkit and driver
- Add support for cross-module `@wp.struct` references
- Support running even if CUDA initialization failed, use `wp.is_cuda_available()` to check availability
- Statically linking with the CUDA runtime library to avoid deployment issues

### Breaking Changes

- Removed `wp.runtime` reference from the top-level module, as it should be considered private

## 0.3.2 - 2022-07-19

- Remove Torch import from `__init__.py`, defer import to `wp.from_torch()`, `wp.to_torch()`

## [0.3.1] - 2022-07-12

- Fix for marching cubes reallocation after initialization
- Add support for closest point between line segment tests, see `wp.closest_point_edge_edge()` builtin
- Add support for per-triangle elasticity coefficients in simulation, see `wp.sim.ModelBuilder.add_cloth_mesh()`
- Add support for specifying default device, see `wp.set_device()`, `wp.get_device()`, `wp.ScopedDevice`
- Add support for multiple GPUs (e.g., `"cuda:0"`, `"cuda:1"`), see `wp.get_cuda_devices()`, `wp.get_cuda_device_count()`, `wp.get_cuda_device()`
- Add support for explicitly targeting the current CUDA context using device alias `"cuda"`
- Add support for using arbitrary external CUDA contexts, see `wp.map_cuda_device()`, `wp.unmap_cuda_device()`
- Add PyTorch device aliasing functions, see `wp.device_from_torch()`, `wp.device_to_torch()`

### Breaking Changes

- A CUDA device is used by default, if available (aligned with `wp.get_preferred_device()`)
- `wp.ScopedCudaGuard` is deprecated, use `wp.ScopedDevice` instead
- `wp.synchronize()` now synchronizes all devices; for finer-grained control, use `wp.synchronize_device()`
- Device alias `"cuda"` now refers to the current CUDA context, rather than a specific device like `"cuda:0"` or `"cuda:1"`

## 0.3.0 - 2022-07-08

- Add support for FP16 storage type, see `wp.float16`
- Add support for per-dimension byte strides, see `wp.array.strides`
- Add support for passing Python classes as kernel arguments, see `@wp.struct` decorator
- Add additional bounds checks for builtin matrix types
- Add additional floating point checks, see `wp.config.verify_fp`
- Add interleaved user source with generated code to aid debugging
- Add generalized GPU marching cubes implementation, see `wp.MarchingCubes` class
- Add additional scalar*matrix vector operators
- Add support for retrieving a single row from builtin types, e.g.: `r = m33[i]`
- Add  `wp.log2()` and `wp.log10()` builtins
- Add support for quickly instancing `wp.sim.ModelBuilder` objects to improve env. creation performance for RL
- Remove custom CUB version and improve compatibility with CUDA 11.7
- Fix to preserve external user-gradients when calling `wp.Tape.zero()`
- Fix to only allocate gradient of a Torch tensor if `requires_grad=True`
- Fix for missing `wp.mat22` constructor adjoint
- Fix for ray-cast precision in edge case on GPU (watertightness issue)
- Fix for kernel hot-reload when definition changes
- Fix for NVCC warnings on Linux
- Fix for generated function names when kernels are defined as class functions
- Fix for reload of generated CPU kernel code on Linux
- Fix for example scripts to output USD at 60 timecodes per-second (better Kit compatibility)

## [0.2.3] - 2022-06-13

- Fix for incorrect 4d array bounds checking
- Fix for `wp.constant` changes not updating module hash
- Fix for stale CUDA kernel cache when CPU kernels launched first
- Array gradients are now allocated along with the arrays and accessible as `wp.array.grad`, users should take care to always call `wp.Tape.zero()` to clear gradients between different invocations of `wp.Tape.backward()`
- Added `wp.array.fill_()` to set all entries to a scalar value (4-byte values only currently)

### Breaking Changes

- Tape `capture` option has been removed, users can now capture tapes inside existing CUDA graphs (e.g.: inside Torch)
- Scalar loss arrays should now explicitly set `requires_grad=True` at creation time

## 0.2.2 - 2022-05-30

- Fix for `from import *` inside Warp initialization
- Fix for body space velocity when using deforming Mesh objects with scale
- Fix for noise gradient discontinuities affecting `wp.curlnoise()`
- Fix for `wp.from_torch()` to correctly preserve shape
- Fix for URDF parser incorrectly passing density to scale parameter
- Optimizations for startup time from 3s -> 0.3s
- Add support for custom kernel cache location, Warp will now store generated binaries in the user's application directory
- Add support for cross-module function references, e.g.: call another modules @wp.func functions
- Add support for overloading `@wp.func` functions based on argument type
- Add support for calling built-in functions directly from Python interpreter outside kernels (experimental)
- Add support for auto-complete and docstring lookup for builtins in IDEs like VSCode, PyCharm, etc
- Add support for doing partial array copies, see `wp.copy()` for details
- Add support for accessing mesh data directly in kernels, see `wp.mesh_get_point()`, `wp.mesh_get_index()`, `wp.mesh_eval_face_normal()`
- Change to only compile for targets where kernel is launched (e.g.: will not compile CPU unless explicitly requested)

### Breaking Changes

- Builtin methods such as `wp.quat_identity()` now call the Warp native implementation directly and will return a `wp.quat` object instead of NumPy array
- NumPy implementations of many builtin methods have been moved to `wp.utils` and will be deprecated
- Local `@wp.func` functions should not be namespaced when called, e.g.: previously `wp.myfunc()` would work even if `myfunc()` was not a builtin
- Removed `wp.rpy2quat()`, please use `wp.quat_rpy()` instead

## 0.2.1 - 2022-05-11

- Fix for unit tests in Kit

## [0.2.0] - 2022-05-02

### Warp Core

- Fix for unrolling loops with negative bounds
- Fix for unresolved symbol `hash_grid_build_device()` not found when lib is compiled without CUDA support
- Fix for failure to load nvrtc-builtins64_113.dll when user has a newer CUDA toolkit installed on their machine
- Fix for conversion of Torch tensors to `wp.array` with a vector dtype (incorrect row count)
- Fix for `warp.dll` not found on some Windows installations
- Fix for macOS builds on Clang 13.x
- Fix for step-through debugging of kernels on Linux
- Add argument type checking for user defined `@wp.func` functions
- Add support for custom iterable types, supports ranges, hash grid, and mesh query objects
- Add support for multi-dimensional arrays, for example use `x = array[i,j,k]` syntax to address a 3-dimensional array
- Add support for multi-dimensional kernel launches, use `launch(kernel, dim=(i,j,k), ...` and `i,j,k = wp.tid()` to obtain thread indices
- Add support for bounds-checking array memory accesses in debug mode, use `wp.config.mode = "debug"` to enable
- Add support for differentiating through dynamic and nested for-loops
- Add support for evaluating MLP neural network layers inside kernels with custom activation functions, see `wp.mlp()`
- Add additional NVDB sampling methods and adjoints, see `wp.volume_sample_i()`, `wp.volume_sample_f()`, and `wp.volume_sample_vec()`
- Add support for loading zlib compressed NVDB volumes, see `wp.Volume.load_from_nvdb()`
- Add support for triangle intersection testing, see `wp.intersect_tri_tri()`
- Add support for NVTX profile zones in `wp.ScopedTimer()`
- Add support for additional transform and quaternion math operations, see `wp.inverse()`, `wp.quat_to_matrix()`, `wp.quat_from_matrix()`
- Add fast math (`--fast-math`) to kernel compilation by default
- Add `wp.torch` import by default (if PyTorch is installed)

### Warp Kit

- Add Kit menu for browsing Warp documentation and example scenes under 'Window->Warp'
- Fix for OgnParticleSolver.py example when collider is coming from Read Prim into Bundle node

### Warp Sim

- Fix for joint attachment forces
- Fix for URDF importer and floating base support
- Add examples showing how to use differentiable forward kinematics to solve inverse kinematics
- Add examples for URDF cartpole and quadruped simulation

### Breaking Changes

- `wp.volume_sample_world()` is now replaced by `wp.volume_sample_f/i/vec()` which operate in index (local) space. Users should use `wp.volume_world_to_index()` to transform points from world space to index space before sampling.
- `wp.mlp()` expects multi-dimensional arrays instead of one-dimensional arrays for inference, all other semantics remain the same as earlier versions of this API.
- `wp.array.length` member has been removed, please use `wp.array.shape` to access array dimensions, or use `wp.array.size` to get total element count
- Marking `dense_gemm()`, `dense_chol()`, etc methods as experimental until we revisit them

## 0.1.25 - 2022-03-20

- Add support for class methods to be Warp kernels
- Add HashGrid reserve() so it can be used with CUDA graphs
- Add support for CUDA graph capture of tape forward/backward passes
- Add support for Python 3.8.x and 3.9.x
- Add hyperbolic trigonometric functions, see `wp.tanh()`, `wp.sinh()`, `wp.cosh()`
- Add support for floored division on integer types
- Move tests into core library so they can be run in Kit environment

## 0.1.24 - 2022-03-03

### Warp Core

- Add NanoVDB support, see `wp.volume_sample*()` methods
- Add support for reading compile-time constants in kernels, see `wp.constant()`
- Add support for **cuda_array_interface** protocol for zero-copy interop with PyTorch, see `wp.torch.to_torch()`
- Add support for additional numeric types, i8, u8, i16, u16, etc
- Add better checks for device strings during allocation / launch
- Add support for sampling random numbers with a normal distribution, see `wp.randn()`
- Upgrade to CUDA 11.3
- Update example scenes to Kit 103.1
- Deduce array dtype from np.array when one is not provided
- Fix for ranged for loops with negative step sizes
- Fix for 3d and 4d spherical gradient distributions

## 0.1.23 - 2022-02-17

### Warp Core

- Fix for generated code folder being removed during Showroom installation
- Fix for macOS support
- Fix for dynamic for-loop code gen edge case
- Add procedural noise primitives, see `wp.noise()`, `wp.pnoise()`, `wp.curlnoise()`
- Move simulation helpers our of test into `wp.sim` module

## 0.1.22 - 2022-02-14

### Warp Core

- Fix for .so reloading on Linux
- Fix for while loop code-gen in some edge cases
- Add rounding functions `wp.round()`, `wp.rint()`, `wp.trunc()`, `wp.floor()`, `wp.ceil()`
- Add support for printing strings and formatted strings from kernels
- Add MSVC compiler version detection and require minimum

### Warp Sim

- Add support for universal and compound joint types

## 0.1.21 - 2022-01-19

### Warp Core

- Fix for exception on shutdown in empty `wp.array` objects
- Fix for hot reload of CPU kernels in Kit
- Add hash grid primitive for point-based spatial queries, see `wp.hash_grid_query()`, `wp.hash_grid_query_next()`
- Add new PRNG methods using PCG-based generators, see `wp.rand_init()`, `wp.randf()`, `wp.randi()`
- Add support for AABB mesh queries, see `wp.mesh_query_aabb()`, `wp.mesh_query_aabb_next()`
- Add support for all Python `range()` loop variants
- Add builtin vec2 type and additional math operators, `wp.pow()`, `wp.tan()`, `wp.atan()`, `wp.atan2()`
- Remove dependency on CUDA driver library at build time
- Remove unused NVRTC binary dependencies (50mb smaller Linux distribution)

### Warp Sim

- Bundle import of multiple shapes for simulation nodes
- New OgnParticleVolume node for sampling shapes -> particles
- New OgnParticleSolver node for DEM style granular materials

## 0.1.20 - 2021-11-02

- Updates to the ripple solver for GTC (support for multiple colliders, buoyancy, etc)

## 0.1.19 - 2021-10-15

- Publish from 2021.3 to avoid omni.graph database incompatibilities

## 0.1.18 - 2021-10-08

- Enable Linux support (tested on 20.04)

## 0.1.17 - 2021-09-30

- Fix for 3x3 SVD adjoint
- Fix for A6000 GPU (bump compute model to sm_52 minimum)
- Fix for .dll unload on rebuild
- Fix for possible array destruction warnings on shutdown
- Rename spatial_transform -> transform
- Documentation update

## 0.1.16 - 2021-09-06

- Fix for case where simple assignments (a = b) incorrectly generated reference rather than value copy
- Handle passing zero-length (empty) arrays to kernels

## 0.1.15 - 2021-09-03

- Add additional math library functions (asin, etc)
- Add builtin 3x3 SVD support
- Add support for named constants (True, False, None)
- Add support for if/else statements (differentiable)
- Add custom memset kernel to avoid CPU overhead of cudaMemset()
- Add rigid body joint model to `wp.sim` (based on Brax)
- Add Linux, MacOS support in core library
- Fix for incorrectly treating pure assignment as reference instead of value copy
- Removes the need to transfer array to CPU before numpy conversion (will be done implicitly)
- Update the example OgnRipple wave equation solver to use bundles

## 0.1.14 - 2021-08-09

- Fix for out-of-bounds memory access in CUDA BVH
- Better error checking after kernel launches (use `wp.config.verify_cuda=True`)
- Fix for vec3 normalize adjoint code

## 0.1.13 - 2021-07-29

- Remove OgnShrinkWrap.py test node

## 0.1.12 - 2021-07-29

- Switch to Woop et al.'s watertight ray-tri intersection test
- Disable --fast-math in CUDA compilation step for improved precision

## 0.1.11 - 2021-07-28

- Fix for `wp.mesh_query_ray()` returning incorrect t-value

## 0.1.10 - 2021-07-28

- Fix for OV extension fwatcher filters to avoid hot-reload loop due to OGN regeneration

## 0.1.9 - 2021-07-21

- Fix for loading sibling DLL paths
- Better type checking for built-in function arguments
- Added runtime docs, can now list all builtins using `wp.print_builtins()`

## 0.1.8 - 2021-07-14

- Fix for hot-reload of CUDA kernels
- Add Tape object for replaying differentiable kernels
- Add helpers for Torch interop (convert `torch.Tensor` to `wp.Array`)

## 0.1.7 - 2021-07-05

- Switch to NVRTC for CUDA runtime
- Allow running without host compiler
- Disable asserts in kernel release mode (small perf. improvement)

## 0.1.6 - 2021-06-14

- Look for CUDA toolchain in target-deps

## 0.1.5 - 2021-06-14

- Rename OgLang -> Warp
- Improve CUDA environment error checking
- Clean-up some logging, add verbose mode (`wp.config.verbose`)

## 0.1.4 - 2021-06-10

- Add support for mesh raycast

## 0.1.3 - 2021-06-09

- Add support for unary negation operator
- Add support for mutating variables during dynamic loops (non-differentiable)
- Add support for in-place operators
- Improve kernel cache start up times (avoids adjointing before cache check)
- Update README.md with requirements / examples

## 0.1.2 - 2021-06-03

- Add support for querying mesh velocities
- Add CUDA graph support, see `wp.capture_begin()`, `wp.capture_end()`, `wp.capture_launch()`
- Add explicit initialization phase, `wp.init()`
- Add variational Euler solver (sim)
- Add contact caching, switch to nonlinear friction model (sim)

- Fix for Linux/macOS support

## 0.1.1 - 2021-05-18

- Fix bug with conflicting CUDA contexts

## 0.1.0 - 2021-05-17

- Initial publish for alpha testing

[Unreleased]: https://github.com/NVIDIA/warp/compare/v1.20.1...HEAD
[1.20.1]: https://github.com/NVIDIA/warp/releases/tag/v1.20.1
[1.20.0]: https://github.com/NVIDIA/warp/releases/tag/v1.20.0
[1.19.0]: https://github.com/NVIDIA/warp/releases/tag/v1.19.0
[1.18.0]: https://github.com/NVIDIA/warp/releases/tag/v1.18.0
[1.17.0]: https://github.com/NVIDIA/warp/releases/tag/v1.17.0
[1.16.0]: https://github.com/NVIDIA/warp/releases/tag/v1.16.0
[1.15.0]: https://github.com/NVIDIA/warp/releases/tag/v1.15.0
[1.14.0]: https://github.com/NVIDIA/warp/releases/tag/v1.14.0
[1.13.0]: https://github.com/NVIDIA/warp/releases/tag/v1.13.0
[1.12.1]: https://github.com/NVIDIA/warp/releases/tag/v1.12.1
[1.12.0]: https://github.com/NVIDIA/warp/releases/tag/v1.12.0
[1.11.1]: https://github.com/NVIDIA/warp/releases/tag/v1.11.1
[1.11.0]: https://github.com/NVIDIA/warp/releases/tag/v1.11.0
[1.10.1]: https://github.com/NVIDIA/warp/releases/tag/v1.10.1
[1.10.0]: https://github.com/NVIDIA/warp/releases/tag/v1.10.0
[1.9.1]: https://github.com/NVIDIA/warp/releases/tag/v1.9.1
[1.9.0]: https://github.com/NVIDIA/warp/releases/tag/v1.9.0
[1.8.1]: https://github.com/NVIDIA/warp/releases/tag/v1.8.1
[1.8.0]: https://github.com/NVIDIA/warp/releases/tag/v1.8.0
[1.7.2]: https://github.com/NVIDIA/warp/releases/tag/v1.7.2
[1.7.1]: https://github.com/NVIDIA/warp/releases/tag/v1.7.1
[1.7.0]: https://github.com/NVIDIA/warp/releases/tag/v1.7.0
[1.6.2]: https://github.com/NVIDIA/warp/releases/tag/v1.6.2
[1.6.1]: https://github.com/NVIDIA/warp/releases/tag/v1.6.1
[1.6.0]: https://github.com/NVIDIA/warp/releases/tag/v1.6.0
[1.5.1]: https://github.com/NVIDIA/warp/releases/tag/v1.5.1
[1.5.0]: https://github.com/NVIDIA/warp/releases/tag/v1.5.0
[1.4.2]: https://github.com/NVIDIA/warp/releases/tag/v1.4.2
[1.4.1]: https://github.com/NVIDIA/warp/releases/tag/v1.4.1
[1.4.0]: https://github.com/NVIDIA/warp/releases/tag/v1.4.0
[1.3.3]: https://github.com/NVIDIA/warp/releases/tag/v1.3.3
[1.3.2]: https://github.com/NVIDIA/warp/releases/tag/v1.3.2
[1.3.1]: https://github.com/NVIDIA/warp/releases/tag/v1.3.1
[1.3.0]: https://github.com/NVIDIA/warp/releases/tag/v1.3.0
[1.2.2]: https://github.com/NVIDIA/warp/releases/tag/v1.2.2
[1.2.1]: https://github.com/NVIDIA/warp/releases/tag/v1.2.1
[1.2.0]: https://github.com/NVIDIA/warp/releases/tag/v1.2.0
[1.1.0]: https://github.com/NVIDIA/warp/releases/tag/v1.1.0
[1.0.2]: https://github.com/NVIDIA/warp/releases/tag/v1.0.2
[1.0.1]: https://github.com/NVIDIA/warp/releases/tag/v1.0.1
[1.0.0]: https://github.com/NVIDIA/warp/releases/tag/v1.0.0
[0.15.1]: https://github.com/NVIDIA/warp/releases/tag/v0.15.1
[0.15.0]: https://github.com/NVIDIA/warp/releases/tag/v0.15.0
[0.13.0]: https://github.com/NVIDIA/warp/releases/tag/v0.13.0
[0.11.0]: https://github.com/NVIDIA/warp/releases/tag/v0.11.0
[1.0.0-beta.6]: https://github.com/NVIDIA/warp/releases/tag/v1.0.0-beta.6
[1.0.0-beta.5]: https://github.com/NVIDIA/warp/releases/tag/v1.0.0-beta.5
[0.10.1]: https://github.com/NVIDIA/warp/releases/tag/v0.10.1
[0.9.0]: https://github.com/NVIDIA/warp/releases/tag/v0.9.0
[0.7.0]: https://github.com/NVIDIA/warp/releases/tag/v0.7.0
[0.5.0]: https://github.com/NVIDIA/warp/releases/tag/v0.5.0
[0.4.3]: https://github.com/NVIDIA/warp/releases/tag/v0.4.3
[0.3.1]: https://github.com/NVIDIA/warp/releases/tag/v0.3.1
[0.2.3]: https://github.com/NVIDIA/warp/releases/tag/v0.2.3
[0.2.0]: https://github.com/NVIDIA/warp/releases/tag/v0.2.0
