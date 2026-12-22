.. _Configuration:

Configuration
=============

Warp has settings at the global, module, and kernel level that can be used to fine-tune the compilation and verbosity
of Warp programs. In cases in which a setting can be changed at multiple levels (e.g.: ``enable_backward``),
the setting at the more-specific scope takes precedence.

.. _global-settings:

Global Settings
---------------

Settings can be modified by direct assignment before or after calling :func:`wp.init() <warp.init>`,
though some settings only take effect if set prior to initialization.

For example, the location of the user kernel cache can be changed with:

.. code-block:: python

    import os

    import warp as wp

    example_dir = os.path.dirname(os.path.realpath(__file__))

    # set default cache directory before wp.init()
    wp.config.kernel_cache_dir = os.path.join(example_dir, "tmp", "warpcache1")

    wp.init()

See :doc:`../api_reference/warp_config` for a complete list of global settings.
See :doc:`execution_and_performance/reducing_compilation_and_startup_time` for
guidance on settings that affect compilation and startup.

Experimental CPU Block Execution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. versionadded:: 1.18.0

With :attr:`warp.config.enable_cpu_blocks` disabled, CPU launches preserve the
historical effective ``block_dim`` of ``1``, including when a larger value is
requested. Enabling the experimental cooperative-block path makes an omitted
or non-positive ``block_dim`` select 256 logical threads per block, matching
CUDA, and honors explicit CPU block dimensions from 2 through 1024:

.. code-block:: python

    wp.config.enable_cpu_blocks = True
    wp.launch(kernel, dim=count, device="cpu")  # Uses block_dim=256.

Pass ``block_dim=1`` explicitly to retain one logical thread per block while
the setting is enabled. CUDA defaults remain unchanged.

The setting applies to :func:`wp.launch() <warp.launch>` and
:func:`wp.launch_tiled() <warp.launch_tiled>`. Warp resolves the effective block
dimension when the launch is created, so recorded commands and captured launches
retain that value if the setting later changes. An explicit CPU value greater
than 1024 raises ``ValueError`` even when the feature is disabled.

CPU block execution currently targets correctness testing and CPU/CUDA semantic
equivalence; it does not provide SIMD or multi-core acceleration.

AddressSanitizer fiber switching is not yet supported. In an AddressSanitizer
build, an enabled CPU launch with ``block_dim > 1`` raises
``NotImplementedError``; one-lane CPU launches remain available. See
:ref:`CPU Tile Semantics <cpu_tile_semantics>` for how the option affects tile
kernels.

.. _module-settings:

Module Settings
---------------

Module-level settings to control runtime compilation and code generation may be changed by passing a dictionary of
option pairs to :func:`wp.set_module_options() <warp.set_module_options>`.

For example, compilation of backward passes for the kernel in an entire module can be disabled with:

.. code:: python

    wp.set_module_options({"enable_backward": False})

The options for a module can also be queried using :func:`wp.get_module_options() <warp.get_module_options>`.

+--------------------------------------+---------+-------------+--------------------------------------------------------------------------+
| Field                                | Type    |Default Value| Description                                                              |
+======================================+=========+=============+==========================================================================+
|``mode``                              | String  | ``None``    | A module-level override of the :attr:`warp.config.mode` setting.         |
|                                      |         |             | ``None`` defers to the global setting at compile time.                   |
+--------------------------------------+---------+-------------+--------------------------------------------------------------------------+
|``optimization_level``                | Integer | ``None``    | A module-level override of the :attr:`warp.config.optimization_level`    |
|                                      |         |             | setting. ``None`` defers to the global setting at compile time.          |
+--------------------------------------+---------+-------------+--------------------------------------------------------------------------+
|``max_unroll``                        | Integer | Global      | A module-level override of the :attr:`warp.config.max_unroll` setting.   |
|                                      |         | setting     |                                                                          |
+--------------------------------------+---------+-------------+--------------------------------------------------------------------------+
|``enable_backward``                   | Boolean | Global      | A module-level override of the :attr:`warp.config.enable_backward`       |
|                                      |         | setting     | setting.                                                                 |
+--------------------------------------+---------+-------------+--------------------------------------------------------------------------+
|``fast_math``                         | Boolean | ``False``   | If ``True``, CUDA kernels will be compiled with the ``--use_fast_math``  |
|                                      |         |             | compiler option, which enables some fast math operations that are faster |
|                                      |         |             | but less accurate. CPU compilation currently ignores this option.        |
+--------------------------------------+---------+-------------+--------------------------------------------------------------------------+
|``fuse_fp``                           | Boolean | ``True``    | If ``True``, allow compilers to emit fused floating point operations     |
|                                      |         |             | such as fused-multiply-add. This may improve numerical accuracy and      |
|                                      |         |             | is generally recommended. Setting to ``False`` can help ensuring         |
|                                      |         |             | that functionally equivalent kernels will produce identical results      |
|                                      |         |             | unaffected by the presence or absence of fused operations.               |
+--------------------------------------+---------+-------------+--------------------------------------------------------------------------+
|``lineinfo``                          | Boolean | Global      | A module-level override of the :attr:`warp.config.lineinfo` setting.     |
|                                      |         | setting     |                                                                          |
+--------------------------------------+---------+-------------+--------------------------------------------------------------------------+
|``compile_time_trace``                | Boolean | Global      | A module-level override of the :attr:`warp.config.compile_time_trace`    |
|                                      |         | setting     | setting.                                                                 |
+--------------------------------------+---------+-------------+--------------------------------------------------------------------------+
|``cuda_output``                       | String  | ``None``    | A module-level override of the :attr:`warp.config.cuda_output` setting.  |
+--------------------------------------+---------+-------------+--------------------------------------------------------------------------+
|``cpu_compiler_flags``                | String  | ``None``    | A module-level override of the :attr:`warp.config.cpu_compiler_flags`    |
|                                      |         |             | setting. ``None`` defers to the global setting at compile time.          |
+--------------------------------------+---------+-------------+--------------------------------------------------------------------------+
|``block_dim``                         | Integer | 256         | The number of CUDA threads per block that kernels in the module will be  |
|                                      |         |             | compiled for.                                                            |
+--------------------------------------+---------+-------------+--------------------------------------------------------------------------+
|``strip_hash``                        | Boolean | ``False``   | If ``True``, avoids using a content-based hash to identify the module    |
|                                      |         |             | and its functions.                                                       |
+--------------------------------------+---------+-------------+--------------------------------------------------------------------------+
|``extra_build_options``               | Object  | ``None``    | Experimental extra build inputs for CPU and CUDA modules. Set to an      |
|                                      |         |             | :class:`warp.ModuleBuildOptions` instance.                               |
+--------------------------------------+---------+-------------+--------------------------------------------------------------------------+
|``enable_mathdx_gemm``                | Boolean | ``None``    | A module-level override of the :attr:`warp.config.enable_mathdx_gemm`    |
|                                      |         |             | setting. ``None`` defers to the global setting at compile time.          |
+--------------------------------------+---------+-------------+--------------------------------------------------------------------------+
|``enable_mathdx_solver``              | Boolean | ``None``    | A module-level override of the :attr:`warp.config.enable_mathdx_solver`  |
|                                      |         |             | setting. ``None`` defers to the global setting at compile time.          |
+--------------------------------------+---------+-------------+--------------------------------------------------------------------------+

.. _cpu-llvm-compiler-options:

LLVM Options for CPU Compilation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use :attr:`warp.config.cpu_compiler_flags` to set CPU compiler flags globally,
or pass ``"cpu_compiler_flags"`` to
:func:`wp.set_module_options() <warp.set_module_options>` for one module. A
module string replaces the global string; include ``-march=native`` when the
module should detect host CPU features. The global default uses host CPU
features and sets ``-inline-threshold=9000`` and
``-inline-cold-callsite-threshold=3000`` to make LLVM more eager to inline CPU
helpers, and limits SLP recursion depth to four. On x86-64 it also sets
``-undef-reg-clearance=4294967295`` to favor clearing unused scalar-conversion
operands and avoid denormal penalties in unused SIMD lanes. This changes
code generation without flushing valid subnormal values. Set the global value
to ``None`` before a module is first hashed to keep host CPU detection with
LLVM's default optimization settings. For one module,
use ``"-march=native"``; a module-level ``None`` inherits the global setting.
Warp enables the loop and SLP vectorizers for CPU modules at effective
optimization levels 2 and 3. Include ``-fno-vectorize`` or
``-fno-slp-vectorize`` in a module flag string to disable the corresponding
pass.

When changing a module's CPU compiler flags, use
:func:`wp.set_module_options() <warp.set_module_options>` so Warp updates its
hash. Assigning :attr:`warp.config.cpu_compiler_flags` alone does not
invalidate hashes that have already been computed.

Pass one LLVM argument with each ``-mllvm`` flag. Both forms are accepted:

.. code-block:: python

    wp.set_module_options({"cpu_compiler_flags": "-march=native -mllvm -inline-threshold=1000"})
    # Equivalent LLVM argument spelling:
    wp.set_module_options({"cpu_compiler_flags": "-march=native -mllvm=-inline-threshold=1000"})

This power-user feature is intended for LLVM optimization and code generation
options. Available options depend on Warp's bundled LLVM version, and not every
Clang driver flag works here. Some LLVM options may have no effect in Warp's
pipeline, affect subsequent compilations, or terminate Python. When
experimenting, use a fresh Python process and a separate kernel cache directory
for each configuration (setting :attr:`warp.config.cache_kernels` to ``False``
does not prevent cache writes), and verify that the options have the intended
effect.
See :ref:`Global Settings <global-settings>` for cache configuration.

Flag strings are split on whitespace, and LLVM ``@response`` files are
unsupported. The flag string enters the module cache key, but files named by
options are tracked by path only; add changing files to
:class:`warp.ModuleBuildOptions` as ``extra_build_dependencies``.

.. _kernel-settings:

Kernel Settings
---------------

Kernel-level settings can be passed as arguments to the :func:`@wp.kernel <warp.kernel>` decorator.

.. list-table::
   :header-rows: 1
   :widths: 20 20 10 50

   * - Field
     - Type
     - Default Value
     - Description
   * - ``name``
     - String
     - ``None``
     - Sets the kernel key used for registration and native code generation. If
       ``None``, Warp derives the key from the Python callable passed to
       ``wp.kernel``. A custom name must be a valid C++ identifier. When
       ``strip_hash=True``, Warp uses the key without a hash suffix as the base
       of the generated native entry-point names.
   * - ``enable_backward``
     - Boolean
     - ``None``
     - If ``False``, the backward pass will not be generated for this kernel.
       If ``None``, inherits from the module/global setting.
   * - ``module``
     - Module | ``"unique"`` | str
     - ``None``
     - Controls which module the kernel belongs to. With ``"unique"``, Warp selects a
       module for the kernel and its dependencies. Equivalent declarations whose
       references and static expressions are already resolved can share the same kernel object.
       When the kernel body itself contains a deferred static expression, declarations
       keep separate kernel objects and can reuse the same compiled binary for an equivalent variant.
       A plain string registers the kernel in the named module. With ``None``,
       Warp infers the module from the Python function.
   * - ``launch_bounds``
     - int | tuple
     - ``None``
     - CUDA ``__launch_bounds__`` attribute for the kernel. Can be an int
       (``maxThreadsPerBlock``) or a tuple of 1--2 ints
       ``(maxThreadsPerBlock, minBlocksPerMultiprocessor)``. Only applies to
       CUDA kernels. The ``block_dim`` parameter in :func:`warp.launch` must
       not exceed the ``maxThreadsPerBlock`` value specified here.
   * - ``cuda_max_registers``
     - int
     - ``None``
     - CUDA ``__maxnreg__`` attribute specifying the maximum number of
       registers allocated per thread. Must be positive and cannot be combined
       with ``launch_bounds``. Ignored on CPU and when Warp was built with CUDA
       Toolkit earlier than 12.4 or when ``wp.config.llvm_cuda`` is ``True``.
   * - ``enable_cuda_smem_spilling``
     - Boolean
     - ``None``
     - If ``True``, allow the CUDA Toolkit used to build Warp, when version
       13.0 or later, to spill registers into shared memory. Silently ignored
       for entry points that use dynamic shared memory, on CPU, with older CUDA
       Toolkits, in unsupported device-debug compilation, and when
       ``wp.config.llvm_cuda`` is ``True``.
   * - ``module_options``
     - dict
     - ``None``
     - A dict of module-level compilation options to apply to the kernel's
       module. Requires ``module="unique"``; raises ``ValueError`` otherwise.
       Keys are validated against the module's known options (see
       `Module Settings`_ above). For shared modules, use
       :func:`wp.set_module_options() <warp.set_module_options>` instead.
   * - ``entry_point_abi``
     - String
     - ``None``
     - Selects the experimental entry-point ABI. ``"warp"`` uses the regular
       launch-compatible CPU and CUDA ABI. ``"external_constant_params"`` is
       CUDA-only and binds one struct argument from constant memory symbol
       ``params``; it requires ``enable_backward=False`` and cannot be launched
       with :func:`warp.launch`.

A kernel declared with ``module="unique"`` can call a helper defined later in
the same scope. Define the helper before the first operation that compiles or
loads the kernel, such as a launch or ahead-of-time compilation.

.. code-block:: python

    @wp.kernel(enable_backward=False)
    def scale_2(
        x: wp.array[float],
        y: wp.array[float],
    ):
        y[0] = x[0] ** 2.0


    @wp.kernel(module="unique")
    def isolated_kernel(a: wp.array[float], b: wp.array[float]):
        tid = wp.tid()
        b[tid] = a[tid] + 1.0


    @wp.kernel(launch_bounds=(256, 1))
    def bounded_kernel(a: wp.array[float]):
        # CUDA __launch_bounds__ will be set to (256, 1)
        tid = wp.tid()
        a[tid] = a[tid] * 2.0


    @wp.kernel(cuda_max_registers=64)
    def register_limited_kernel(a: wp.array[float]):
        # CUDA __maxnreg__(64) will be set when supported
        tid = wp.tid()
        a[tid] = a[tid] * 2.0


    @wp.kernel(enable_cuda_smem_spilling=True, launch_bounds=256)
    def smem_spilling_kernel(a: wp.array[float]):
        tid = wp.tid()
        a[tid] = a[tid] * 2.0


    @wp.kernel(module_options={"fast_math": True}, module="unique")
    def fast_kernel(a: wp.array[float], b: wp.array[float]):
        # fast_math is applied to this kernel's unique module
        tid = wp.tid()
        b[tid] = a[tid] + 1.0

CUDA shared-memory register spilling uses otherwise available shared memory to
reduce local-memory spill traffic. Warp evaluates forward and backward entry
points independently and enables the optimization only when the corresponding
entry point requires no dynamic shared memory, including scratch space required
by tile operations and their callees. Explicit ``launch_bounds`` are recommended
to keep the compiler's shared-memory estimate aligned with the intended block
size. See NVIDIA's `shared-memory register spilling guidance
<https://developer.nvidia.com/blog/how-to-improve-cuda-kernel-performance-with-shared-memory-register-spilling/>`__
for performance considerations and CUDA limitations.

.. _kernel-cluster-dim:

CUDA Thread Block Clusters
~~~~~~~~~~~~~~~~~~~~~~~~~~

CUDA Thread Block Clusters group adjacent CTAs into clusters that the hardware
co-schedules on a single GPU Processing Cluster (GPC), unlocking features such as
distributed shared memory. Clusters are supported on devices with compute
capability 9.0 (Hopper) and above.

The cluster size is declared per-kernel via the ``cluster_dim`` decorator
argument — a positive int up to 16 (the default ``1`` means no clustering):

.. code-block:: python

    @wp.kernel(cluster_dim=2)
    def my_kernel(a: wp.array[float]):
        i = wp.tid()
        a[i] = a[i] * 2.0

Warp launches CUDA kernels with a 1D hardware grid, so ``cluster_dim=N`` emits
CUDA ``__cluster_dims__(N, 1, 1)``; multidimensional cluster shapes are not
supported. Values 2..8 are *portable* and work on every cluster-capable device;
values 9..16 are *non-portable* and depend on the GPU's GPC layout (some
integrated parts such as NVIDIA Thor and DGX Spark GB10 cap at 8). Query
:func:`warp.get_cuda_max_cluster_dim` before selecting a value above 8 if you
target a range of devices (it returns ``1`` on devices that cannot form
clusters).

On a genuine sub-cluster *device* (compute capability < 9.0) and on CPU,
``cluster_dim`` is silently ignored and the kernel runs unclustered, so portable
code can set it freely. Requesting a cluster while compiling for a target below
sm90 on cluster-capable hardware (for example with
``warp.config.ptx_target_arch`` set below 90) is an error, because the cluster
attribute would be dropped from the generated kernel.

Declaring ``cluster_dim`` only forms the cluster; *using* it — distributed
shared memory, cluster barriers, and cluster rank queries — requires native CUDA
code. See :ref:`thread-block-clusters` in the C++/CUDA workflows guide for a
worked distributed-shared-memory example.

Function Settings
-----------------

Function-level settings can be passed as arguments to the :func:`@wp.func <warp.func>` decorator.

.. list-table::
   :widths: 20 15 15 50
   :header-rows: 1

   * - Setting
     - Type
     - Default Value
     - Description
   * - ``name``
     - String
     - ``None``
     - Sets the function key used for registration and native code generation.
       If ``None``, Warp derives the key from the Python callable.
   * - ``module``
     - Module | ``"unique"`` | str
     - ``None``
     - Controls which module the function belongs to, following the same rules
       as the equivalent kernel setting.
   * - ``inline``
     - Boolean | ``None``
     - ``None``
     - Whether the function is inlined into its call sites. ``None`` leaves the
       choice to the backend compiler. ``True`` requires inlining (CUDA
       ``__forceinline__``), overriding the compiler's own heuristic. ``False``
       keeps the function out of line (CUDA ``__noinline__``).

.. code-block:: python

    @wp.func(inline=False)
    def expensive_helper(x: wp.vec3) -> wp.vec3:
        # kept out of line in every kernel that calls it
        return wp.normalize(x) * wp.length(x)


    @wp.func(inline=True)
    def cheap_helper(x: float) -> float:
        # inlined even where the backend compiler would not choose to
        return x * 2.0

By default, the backend compiler decides whether to inline a function at each call site. Set
``inline=False`` to prevent inlining or ``inline=True`` to require it.

Inlining duplicates the function body at each call site. This can increase register pressure and
instruction-cache use. Keeping a function out of line avoids that duplication but adds
function-call overhead. The best choice depends on the workload, so measure both options.

The hint covers the generated adjoint as well as the forward function, and is lowered per
backend, so the same function remains valid for CPU and CUDA.
