Runtime
=======

.. currentmodule:: warp

This section describes the Warp Python runtime API, how to manage memory, launch kernels, and high-level functionality
for dealing with objects such as meshes and volumes. The APIs described in this section are intended to be used at
the *Python Scope* and run inside the CPython interpreter. For a comprehensive list of functions available at
the *Kernel Scope*, please see the :doc:`/language_reference/builtins` section.

Kernels
-------

Kernels are defined via Python functions that are annotated with the :func:`@wp.kernel <kernel>` decorator.
All arguments of the Python function must be annotated with their respective type.
The following example shows a simple kernel that adds two arrays together::

    import warp as wp

    @wp.kernel
    def add_kernel(a: wp.array[float], b: wp.array[float], c: wp.array[float]):
        tid = wp.tid()
        c[tid] = a[tid] + b[tid]

Kernels are launched with the :func:`wp.launch() <warp.launch>` function on a specific device (CPU/GPU)::

    wp.launch(add_kernel, dim=1024, inputs=[a, b], outputs=[c], device="cuda")

Note that all the kernel inputs and outputs must live on the target device or a runtime exception will be raised.

Unless you are using the :ref:`Graph visualization tool<visualizing_computation_graphs>`, the ``outputs`` argument is optional -- all kernel 
arguments may be passed as inputs, but for readability it is sometimes useful to distinguish between the 
kernel arguments that are read from (``inputs``) and the kernel arguments that are written to (``outputs``). 
So in the above example, it would be equally valid to write ``inputs=[a, b, c]`` but since we are writing to ``c``,
we list it in the ``outputs`` argument. Note that the combined ``inputs`` followed by ``outputs`` list 
should match the ordering of the kernel arguments.

Kernels may be launched with multi-dimensional grid bounds.
In this case, threads are not assigned a single index, but a coordinate in an n-dimensional grid, e.g.::

    wp.launch(complex_kernel, dim=(128, 128, 3), ...)

Launches a 3D grid of threads with dimension 128 x 128 x 3. To retrieve the 3D index for each thread, use the following syntax::

    i,j,k = wp.tid()

.. note::
    Currently, kernels launched on CPU devices will be executed in serial.
    Kernels launched on CUDA devices will be launched in parallel with a fixed block-size.

In the Warp :ref:`Compilation Model`, kernels are just-in-time compiled into dynamic libraries and PTX using
C++/CUDA as an intermediate representation.
To avoid excessive runtime recompilation of kernel code, these files are stored in a cache directory
named with a module-dependent hash to allow for the reuse of previously compiled modules.
The location of the kernel cache is printed when Warp is initialized.
:func:`wp.clear_kernel_cache() <warp.clear_kernel_cache>` can be used to clear the kernel cache of previously
generated compilation artifacts as Warp does not automatically try to keep the cache below a certain size.

Note that these functions only clear Warp's own cache. The NVIDIA CUDA driver
maintains a separate compute cache that is not affected by Warp's cache-clearing
functions (see :ref:`benchmarking-cold-start-compilation`).
For guidance on reducing startup latency and improving cache reuse, see
:doc:`execution_and_performance/reducing_compilation_and_startup_time`.


.. _Runtime Kernel Creation:

Runtime Kernel Creation
#######################

Warp allows generating kernels on-the-fly with various customizations, including closure support.
Refer to the :ref:`Code Generation<code_generation>` section for the latest features.

Launch Objects
##############

:class:`Launch` objects are one way to reduce the overhead of launching a kernel multiple times.
:class:`Launch` objects are returned from calling :func:`wp.launch() <warp.launch>` with ``record_cmd=True``.
This stores the results of various overhead operations that are needed to launch a kernel
but defers the actual kernel launch until the :meth:`Launch.launch` method is called.

In contrast to :ref:`graphs`, :class:`Launch` objects only record the launch of a single kernel
and do not reduce the driver overhead of preparing the kernel for execution on a GPU.
On the other hand, :class:`Launch` objects do not have the storage and initialization
overheads of CUDA graphs and also allow for the modification of launch
dimensions with :meth:`Launch.set_dim` and
kernel parameters with functions such as :meth:`Launch.set_params` and
:meth:`Launch.set_param_by_name`.
Additionally, :class:`Launch` objects can also be used to reduce the overhead of launching kernels running on the CPU.

.. note::
    Kernels launched via :class:`Launch` objects currently do not get recorded onto the :class:`Tape`.


.. _Arrays:

Arrays
------

Arrays are the fundamental memory abstraction in Warp. They can be created through the following global constructor::

    wp.empty(shape=1024, dtype=wp.vec3, device="cpu")
    wp.zeros(shape=1024, dtype=float, device="cuda")
    wp.full(shape=1024, value=10, dtype=int, device="cuda")


Arrays can also be constructed directly from NumPy ``ndarrays`` as follows::

    r = np.random.rand(1024)

    # copy to Warp owned array
    a = wp.array(r, dtype=float, device="cpu")

    # return a Warp array wrapper around the NumPy data (zero-copy)
    a = wp.array(r, dtype=float, copy=False, device="cpu")

    # return a Warp copy of the array data on the GPU
    a = wp.array(r, dtype=float, device="cuda")

Note that for multi-dimensional data, the ``dtype`` parameter must be specified explicitly, e.g.::

    r = np.random.rand((1024, 3))

    # initialize as an array of vec3 objects
    a = wp.array(r, dtype=wp.vec3, device="cuda")

If the shapes are incompatible, an error will be raised.

Warp arrays can also be constructed from objects that define the ``__cuda_array_interface__`` attribute. For example::

    import cupy
    import warp as wp

    device = wp.get_cuda_device()

    r = cupy.arange(10)

    # return a Warp array wrapper around the cupy data (zero-copy)
    a = wp.array(r, device=device)

.. note::

    When constructing arrays from the ``__cuda_array_interface__``, it is important to pass the correct CUDA device to the Warp array constructor.  The ``__cuda_array_interface__`` protocol does not include the device, hence it is necessary to explicitly specify the device where the array resides.

Arrays can be moved between devices using :meth:`array.to`::

    host_array = wp.array(a, dtype=float, device="cpu")

    # allocate and copy to GPU
    device_array = host_array.to("cuda")

Additionally, data can be copied between arrays in different memory spaces using :func:`wp.copy() <warp.copy>`::

    src_array = wp.array(a, dtype=float, device="cpu")
    dest_array = wp.empty_like(host_array)

    # copy from source CPU buffer to GPU
    wp.copy(dest_array, src_array)

When indexing an array with an array of integers, the result is an :ref:`indexed array<Indexed_Arrays>`:

.. testcode::

    import warp as wp

    arr = wp.array((1, 2, 3, 4, 5, 6))
    sub = arr[wp.array((0, 2, 4), dtype=wp.int32)] # advanced indexing -> wp.indexedarray

    print(type(arr), arr.shape)
    print(type(sub), sub.shape)
    print(sub)

.. testoutput::

    <class 'warp._src.types.array'> (6,)
    <class 'warp._src.types.indexedarray'> (3,)
    [1 3 5]


Multi-dimensional Arrays
########################

Multi-dimensional arrays up to four dimensions can be constructed by passing a tuple of sizes for each dimension.

The following constructs a 2D array of size 1024 x 16::

    wp.zeros(shape=(1024, 16), dtype=float, device="cuda")

When passing multi-dimensional arrays to kernels users must specify the expected array dimension inside the kernel signature,
e.g. to pass a 2D array to a kernel, use the ``wp.array2d`` type hint::

    @wp.kernel
    def test(input: wp.array2d[float]):

Type-hint helpers are provided for common array sizes, e.g.: :func:`wp.array2d <warp.array2d>`, :func:`wp.array3d <warp.array3d>`, which are equivalent to calling ``array(..., ndim=2)``, etc.
To index a multi-dimensional array, use the following kernel syntax::

    # returns a float from the 2d array
    value = input[i,j]

To create an array slice, use the following syntax, where the number of indices is less than the array dimensions::

    # returns a 1D array slice representing a row of the 2D array
    row = input[i]

    # start, stop, step, and column may be runtime expressions
    view = input[start:stop:step, column]

Slice operators can be concatenated, e.g.: ``s = array[i][j][k]``. Slices can be passed to :func:`wp.func <warp.func>` user functions provided
the function also declares the expected array dimension.

Unlike slices of fixed-size values, the ``start``, ``stop``, and ``step``
components of a Warp array slice may be runtime expressions. A slice step of
zero is invalid. A zero known at compile time raises a code-generation error. If
a runtime step evaluates to zero, Warp reports the error and fails the kernel:
the process aborts on CPU, while the CUDA kernel traps and reports a launch
error.

The following construction methods are provided for allocating zero-initialized and empty (non-initialized) arrays:

* :func:`wp.zeros() <warp.zeros>`
* :func:`wp.zeros_like() <warp.zeros_like>`
* :func:`wp.ones() <warp.ones>`
* :func:`wp.ones_like() <warp.ones_like>`
* :func:`wp.full() <warp.full>`
* :func:`wp.full_like() <warp.full_like>`
* :func:`wp.empty() <warp.empty>`
* :func:`wp.empty_like() <warp.empty_like>`
* :func:`wp.copy() <warp.copy>`
* :func:`wp.clone() <warp.clone>`



.. _Indexed_Arrays:

Indexed Arrays
##############

An indexed array is a lightweight view into an existing :class:`warp.array` instance that references elements
through an explicit integer index list, thus allowing to run kernels on an arbitrary subset of data without any copy.



Creating an Indexed Array
^^^^^^^^^^^^^^^^^^^^^^^^^

Pass the *data* array together with a list of :class:`wp.int32 <warp.int32>` index arrays, one for each dimension:

.. testcode::

    import warp as wp

    # Base data.
    arr = wp.array((1.23, 2.34, 3.45, 4.56, 5.67, 6.78))

    # Only view elements at odd indices.
    idx = wp.array((1, 3, 5), dtype=wp.int32)
    sub = wp.indexedarray(arr, [idx])  # Same as wp.indexedarray1d(...)
    print(sub)

.. testoutput::

    [2.34 4.56 6.78]


Additionally, ``None`` can be passed to select all elements for any given dimension.

.. testcode::

    import numpy as np
    import warp as wp

    mat = wp.array(np.arange(25, dtype=np.float32).reshape((5, 5)))
    rows = wp.array((1, 3), dtype=wp.int32)

    block = wp.indexedarray2d(mat, (rows, None))  # shape == (2, 5)
    print(block)

.. testoutput::

    [[ 5.  6.  7.  8.  9.]
     [15. 16. 17. 18. 19.]]


The resulting view keeps the ``dtype`` of the source and has a shape given by the lengths of the supplied index arrays.

Alternative constructors are available for convenience:

* :func:`warp.indexedarray1d`
* :func:`warp.indexedarray2d`
* :func:`warp.indexedarray3d`
* :func:`warp.indexedarray4d`



Interoperability With Other Frameworks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Frameworks such as PyTorch or JAX do not have a concept equivalent to
Warp's indexed arrays. Converting an :class:`wp.indexedarray <warp.indexedarray>` directly therefore
raises an exception. Two common workarounds are:

1. Make a contiguous copy and share that::

    import warp as wp

    arr = wp.array((1.0, 2.0, 3.0, 4.0), device="cuda")
    idx = wp.array((0, 3), dtype=int, device="cuda")
    sub = wp.indexedarray1d(arr, idx)
    t = wp.to_torch(sub.contiguous())

2. Share the underlying data and index buffers independently (zero-copy)::

    import warp as wp

    arr = wp.array((1.0, 2.0, 3.0, 4.0), device="cuda")
    idx = wp.array((0, 3), dtype=int, device="cuda")
    sub = wp.indexedarray1d(arr, idx)
    t_data = wp.to_torch(sub.data)
    t_ind = wp.to_torch(sub.indices[0])


PyTorch can index with integer tensors, but doing so always copies the data.


Structured Arrays
#################

Structured arrays in Warp allow you to work with arrays of user-defined structs,
enabling efficient, named access to heterogeneous data fields across the CPU and GPU.

Creating and Viewing Struct Arrays
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When you define a Warp struct, you can allocate a Warp array of that type on the CPU and convert it to a NumPy structured array view (zero-copy):

.. testcode::

    import warp as wp
    import numpy as np

    @wp.struct
    class Foo:
        i: int
        f: float

    # allocate a Warp array on the CPU
    a = wp.zeros(5, dtype=Foo, device="cpu")

    # view it in NumPy without copying
    na = a.numpy()

    # modify via NumPy
    na["i"][0] = 42
    na["f"][2] = 13.37

    print(a)
    
.. testoutput::

    [(42,  0.  ) ( 0,  0.  ) ( 0, 13.37) ( 0,  0.  ) ( 0,  0.  )]

Initializing via NumPy and Converting to a Warp Array
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

You can also create a NumPy structured array first, then convert it to a Warp array, which works well for batch initialization: ::

    import warp as wp
    import numpy as np
    import math

    rng = np.random.default_rng(123)

    @wp.struct
    class Boid:
        vel: wp.vec3f
        wander_angles: wp.vec2f
        mass: float
        group: int

    num_boids = 3
    npboids = np.zeros(num_boids, dtype=Boid.numpy_dtype())

    angles = math.pi - 2 * math.pi * rng.random(num_boids)
    npboids["vel"][:, 0] = 20 * np.sin(angles)
    npboids["vel"][:, 2] = 20 * np.cos(angles)

    npboids["wander_angles"][:, 0] = math.pi * rng.random(num_boids)
    npboids["wander_angles"][:, 1] = 2 * math.pi * rng.random(num_boids)

    npboids["mass"][:] = 0.5 + 0.5 * rng.random(num_boids)

    # create Warp array from prepared NumPy array
    boids = wp.array(npboids, dtype=Boid)

This approach leverages NumPy's vectorized operations to initialize all array elements efficiently, avoiding Python loops.

Nested Structs and Vector Types
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Structured arrays fully support nested structs and Warp vector (and matrix) types:

.. testcode::

    import warp as wp
    import numpy as np

    @wp.struct
    class Bar:
        x: wp.vec3

    @wp.struct
    class Foo:
        i: int
        f: float
        bar: Bar

    na = np.zeros(5, dtype=Foo.numpy_dtype())

    na["i"][0] = 42
    na["f"][2] = 13.37
    na["bar"]["x"][4] = wp.vec3(1.0)

    a = wp.array(na, dtype=Foo)

    print(a.numpy())

.. testoutput::

    [(42,  0.  , ([0., 0., 0.],)) ( 0,  0.  , ([0., 0., 0.],))
     ( 0, 13.37, ([0., 0., 0.],)) ( 0,  0.  , ([0., 0., 0.],))
     ( 0,  0.  , ([1., 1., 1.],))]


Local Arrays
############

While arrays are typically created at the Python scope and passed to kernels as arguments,
Warp also supports creating arrays directly inside kernels. This capability is limited to two specific approaches:

1. **Creating array views from existing memory**: Initialize an array that references an existing data buffer
   by using ``wp.array(ptr=..., shape=..., dtype=...)``. This is useful to reinterpret memory
   with a different shape or when working with external memory pointers:

    .. testcode::

        @wp.kernel
        def sum_rows_kernel(
            flat_arr: wp.array[int],
            out: wp.array[int],
        ):
            tid = wp.tid()

            # Reinterpret the flat array as a 2D array of 3x4 elements.
            arr = wp.array(ptr=flat_arr.ptr, shape=(3, 4), dtype=int)

            # Compute sum of row.
            sum = int(0)
            for j in range(arr.shape[1]):
                sum += arr[tid, j]

            out[tid] = sum

        flat_arr = wp.array(range(12), dtype=int)
        row_sums = wp.zeros(3, dtype=int)
        wp.launch(sum_rows_kernel, dim=3, inputs=(flat_arr, row_sums))
        print(row_sums.numpy())

    .. testoutput::

        [ 6 22 38]

2. **Allocating fixed-size arrays**: Allocate a new zero-initialized array with a compile-time constant shape
   using ``wp.zeros(shape=..., dtype=...)``:

    .. testcode::

        N = 6

        @wp.kernel
        def find_cumsum_avg_crossing_kernel(
            arr: wp.array2d[float],
            out: wp.array[int],
        ):
            tid = wp.tid()

            # Create temporary array to store cumulative sums for this column.
            tmp = wp.zeros(shape=(N,), dtype=float)

            # Compute the cumulative sum values.
            tmp[0] = arr[0, tid]
            for i in range(1, N):
                tmp[i] = tmp[i - 1] + arr[i, tid]

            # Calculate the average of the cumulative sum values.
            sum = float(0)
            for i in range(N):
                sum += tmp[i]
            avg = sum / float(N)

            # Find the first index where `cumulative sum value >= avg`.
            # This represents the crossing point where accumulated values exceed
            # the average accumulation.
            out[tid] = wp.lower_bound(tmp, avg)

        arr = wp.array(np.abs(np.sin(np.arange(N * 3))).reshape(N, 3), dtype=float)
        idx = wp.empty(shape=(3,), dtype=int)
        wp.launch(find_cumsum_avg_crossing_kernel, dim=(3,), inputs=(arr,), outputs=(idx,))
        print(idx.numpy())

    .. testoutput::

        [3 3 3]


.. _Data_Types:

Data Types
----------

Scalar Types
############

The following scalar storage types are supported for array structures:

+----------+-------------------------------+
| bool     | boolean                       |
+----------+-------------------------------+
| int8     | signed byte                   |
+----------+-------------------------------+
| uint8    | unsigned byte                 |
+----------+-------------------------------+
| int16    | signed short                  |
+----------+-------------------------------+
| uint16   | unsigned short                |
+----------+-------------------------------+
| int32    | signed integer                |
+----------+-------------------------------+
| uint32   | unsigned integer              |
+----------+-------------------------------+
| int64    | signed long integer           |
+----------+-------------------------------+
| uint64   | unsigned long integer         |
+----------+-------------------------------+
| handle   | 64-bit Warp object reference  |
+----------+-------------------------------+
| float16  | half-precision float          |
+----------+-------------------------------+
| bfloat16 | Brain Floating Point (16-bit) |
+----------+-------------------------------+
| float32  | single-precision float        |
+----------+-------------------------------+
| float64  | double-precision float        |
+----------+-------------------------------+

Warp supports ``float`` and ``int`` as aliases for :class:`wp.float32 <warp.float32>` and :class:`wp.int32 <warp.int32>` respectively.

Use :class:`wp.handle <warp.handle>` for object IDs, such as those of meshes, volumes, BVHs, and hash grids.
It shares the native unsigned 64-bit representation of ``wp.uint64`` while identifying an object reference.
Use ``wp.uint64`` for ordinary unsigned integers and raw pointers.

Use :func:`wp.dtype_to_numpy() <warp.dtype_to_numpy>` to convert Warp scalar types to NumPy dtype specifications. See :ref:`numpy-scalar-dtypes` for examples and behavior across NumPy versions.

Builtins return :class:`wp.float16 <warp.float16>` results for float16 arguments but may compute in float32 internally.
Squaring a float16 value overflows above about 256 and rounds to zero below about 2\ :sup:`-12`, so functions that square their
arguments, such as :func:`wp.length() <warp.length>`, :func:`wp.normalize() <warp.normalize>`, :func:`wp.atan() <warp.atan>`,
and :func:`wp.atan2() <warp.atan2>`, form those squares in float32 for their values, their gradients, and their
:ref:`forward-mode jet <forward_mode_jets>` derivatives.

bfloat16 and NumPy Interop
^^^^^^^^^^^^^^^^^^^^^^^^^^

NumPy does not natively support the bfloat16 format, so Warp stores
:class:`wp.bfloat16 <warp.bfloat16>` data as ``uint16`` internally. This affects
how array contents are displayed when calling :meth:`~warp.array.numpy` or
printing an array.

Without `ml-dtypes <https://github.com/jax-ml/ml_dtypes>`__,
:meth:`~warp.array.numpy` and :func:`print` show raw ``uint16`` values:

.. code-block:: python

    >>> a = wp.array([1.0, 2.5, 3.14], dtype=wp.bfloat16)
    >>> a.numpy()
    array([16256, 16416, 16457], dtype=uint16)
    >>> print(a)
    [16256 16416 16457]
    >>> a.list()
    [bfloat16(1.0), bfloat16(2.5), bfloat16(3.140625)]

With ``ml-dtypes`` installed (``pip install ml-dtypes``),
:meth:`~warp.array.numpy` and :func:`print` show human-readable floats:

.. doctest::
    :skipif: __import__("importlib").util.find_spec("ml_dtypes") is None

    >>> a = wp.array([1.0, 2.5, 3.14], dtype=wp.bfloat16)
    >>> a.numpy()
    array([1, 2.5, 3.14062], dtype=bfloat16)
    >>> print(a)
    [1 2.5 3.14062]
    >>> a.list()
    [bfloat16(1.0), bfloat16(2.5), bfloat16(3.140625)]

:meth:`~warp.array.list` always returns readable :class:`wp.bfloat16 <warp.bfloat16>`
values regardless of whether ``ml-dtypes`` is installed.

Frameworks like PyTorch and JAX support bfloat16 natively, so
:func:`wp.to_torch() <warp.to_torch>` and :func:`wp.to_jax() <warp.to_jax>`
always produce correct bfloat16 tensors without extra dependencies.

.. _vec:

Vectors
#######

Warp provides built-in math and geometry types for common simulation and graphics problems.
A full reference for operators and functions for these types is available in the :doc:`/language_reference/builtins`.

Warp supports vectors of numbers with an arbitrary length/numeric type. The built-in concrete types are as follows:

+-----------------------+------------------------------------------------+
| vec2 vec3 vec4        | 2D, 3D, 4D vector of single-precision floats   |
+-----------------------+------------------------------------------------+
| vec2b vec3b vec4b     | 2D, 3D, 4D vector of signed bytes              |
+-----------------------+------------------------------------------------+
| vec2ub vec3ub vec4ub  | 2D, 3D, 4D vector of unsigned bytes            |
+-----------------------+------------------------------------------------+
| vec2s vec3s vec4s     | 2D, 3D, 4D vector of signed shorts             |
+-----------------------+------------------------------------------------+
| vec2us vec3us vec4us  | 2D, 3D, 4D vector of unsigned shorts           |
+-----------------------+------------------------------------------------+
| vec2i vec3i vec4i     | 2D, 3D, 4D vector of signed integers           |
+-----------------------+------------------------------------------------+
| vec2ui vec3ui vec4ui  | 2D, 3D, 4D vector of unsigned integers         |
+-----------------------+------------------------------------------------+
| vec2l vec3l vec4l     | 2D, 3D, 4D vector of signed long integers      |
+-----------------------+------------------------------------------------+
| vec2ul vec3ul vec4ul  | 2D, 3D, 4D vector of unsigned long integers    |
+-----------------------+------------------------------------------------+
| vec2h vec3h vec4h     | 2D, 3D, 4D vector of half-precision floats     |
+-----------------------+------------------------------------------------+
| vec2f vec3f vec4f     | 2D, 3D, 4D vector of single-precision floats   |
+-----------------------+------------------------------------------------+
| vec2d vec3d vec4d     | 2D, 3D, 4D vector of double-precision floats   |
+-----------------------+------------------------------------------------+
| spatial_vector        | 6D vector of single-precision floats           |
+-----------------------+------------------------------------------------+
| spatial_vectorf       | 6D vector of single-precision floats           |
+-----------------------+------------------------------------------------+
| spatial_vectord       | 6D vector of double-precision floats           |
+-----------------------+------------------------------------------------+
| spatial_vectorh       | 6D vector of half-precision floats             |
+-----------------------+------------------------------------------------+

Vectors support most standard linear algebra operations, e.g.: ::

    @wp.kernel
    def compute( ... ):

        # basis vectors
        a = wp.vec3(1.0, 0.0, 0.0)
        b = wp.vec3(0.0, 1.0, 0.0)

        # take the cross product
        c = wp.cross(a, b)

        # compute
        r = wp.dot(c, c)

        ...


It's possible to declare additional vector types with different lengths and data types. This is done in outside of kernels in *Python scope* using ``warp.types.vector()``, for example: ::

    # declare a new vector type for holding 5 double precision floats:
    vec5d = wp.types.vector(length=5, dtype=wp.float64)

Once declared, the new type can be used when allocating arrays or inside kernels: ::

    # create an array of vec5d
    arr = wp.zeros(10, dtype=vec5d)

    # use inside a kernel
    @wp.kernel
    def compute( ... ):

        # zero initialize a custom named vector type
        v = vec5d()
        ...

        # component-wise initialize a named vector type
        v = vec5d(1.0, 2.0, 3.0, 4.0, 5.0)
      ...

In addition, it's possible to directly create *anonymously* typed instances of these vectors without declaring their type in advance. In this case the type will be inferred by the constructor arguments. For example: ::

    @wp.kernel
    def compute( ... ):

        # zero initialize vector of 5 doubles:
        v = wp.types.vector(dtype=wp.float64, length=5)

        # scalar initialize a vector of 5 doubles to the same value:
        v = wp.types.vector(wp.float64(1.0), length=5)

        # component-wise initialize a vector of 5 doubles
        v = wp.types.vector(wp.float64(1.0),
                            wp.float64(2.0),
                            wp.float64(3.0),
                            wp.float64(4.0),
                            wp.float64(5.0))


These can be used with all the standard vector arithmetic operators, e.g.: ``+``, ``-``, scalar multiplication, and can also be transformed using matrices with compatible dimensions, potentially returning vectors with a different length.

.. _mat:

Matrices
########

Matrices with arbitrary shapes/numeric types are also supported. The built-in concrete matrix types are as follows:

+--------------------------+-------------------------------------------------+
| mat22 mat33 mat44        | 2x2, 3x3, 4x4 matrix of single-precision floats |
+--------------------------+-------------------------------------------------+
| mat22f mat33f mat44f     | 2x2, 3x3, 4x4 matrix of single-precision floats |
+--------------------------+-------------------------------------------------+
| mat22d mat33d mat44d     | 2x2, 3x3, 4x4 matrix of double-precision floats |
+--------------------------+-------------------------------------------------+
| mat22h mat33h mat44h     | 2x2, 3x3, 4x4 matrix of half-precision floats   |
+--------------------------+-------------------------------------------------+
| spatial_matrix           | 6x6 matrix of single-precision floats           |
+--------------------------+-------------------------------------------------+
| spatial_matrixf          | 6x6 matrix of single-precision floats           |
+--------------------------+-------------------------------------------------+
| spatial_matrixd          | 6x6 matrix of double-precision floats           |
+--------------------------+-------------------------------------------------+
| spatial_matrixh          | 6x6 matrix of half-precision floats             |
+--------------------------+-------------------------------------------------+

Matrices are stored in row-major format and support most standard linear algebra operations: ::

    @wp.kernel
    def compute( ... ):

        # initialize matrix
        m = wp.mat22(1.0, 2.0,
                     3.0, 4.0)

        # compute inverse
        minv = wp.inverse(m)

        # transform vector
        v = minv * wp.vec2(0.5, 0.3)

        ...


In a similar manner to vectors, it's possible to declare new matrix types with arbitrary shapes and data types using ``wp.types.matrix()``, for example: ::

    # declare a new 3x2 half precision float matrix type:
    mat32h = wp.types.matrix(shape=(3,2), dtype=wp.float16)

    # create an array of this type
    a = wp.zeros(10, dtype=mat32h)

These can be used inside a kernel::

    @wp.kernel
    def compute( ... ):
        ...

        # initialize a mat32h matrix
        m = mat32h(1.0, 2.0,
                   3.0, 4.0,
                   5.0, 6.0)

        # declare a 2 component half precision vector
        v2 = wp.vec2h(1.0, 1.0)

        # multiply by the matrix, returning a 3 component vector:
        v3 = m * v2
        ...

It's also possible to directly create anonymously typed instances inside kernels where the type is inferred from constructor arguments as follows::

    @wp.kernel
    def compute( ... ):
        ...

        # create a 3x2 half precision matrix from components (row major ordering):
        m = wp.types.matrix(
            wp.float16(1.0), wp.float16(2.0),
            wp.float16(1.0), wp.float16(2.0),
            wp.float16(1.0), wp.float16(2.0),
            shape=(3,2))

        # zero initialize a 3x2 half precision matrix:
        m = wp.types.matrix(wp.float16(0.0),shape=(3,2))

        # create a 5x5 double precision identity matrix:
        m = wp.identity(n=5, dtype=wp.float64)

As with vectors, you can do standard matrix arithmetic with these variables, along with multiplying matrices with compatible shapes and potentially returning a matrix with a new shape.

.. _quat:

Quaternions
###########

Warp supports quaternions with the layout ``i, j, k, w`` where ``w`` is the real part. Here are the built-in concrete quaternion types:

+-----------------+--------------------------------------------+
| quat            | Single-precision floating point quaternion |
+-----------------+--------------------------------------------+
| quatf           | Single-precision floating point quaternion |
+-----------------+--------------------------------------------+
| quatd           | Double-precision floating point quaternion |
+-----------------+--------------------------------------------+
| quath           | Half-precision floating point quaternion   |
+-----------------+--------------------------------------------+

Quaternions can be used to transform vectors as follows::

    @wp.kernel
    def compute( ... ):
        ...

        # construct a 30 degree rotation around the x-axis
        q = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.radians(30.0))

        # rotate an axis by this quaternion
        v = wp.quat_rotate(q, wp.vec3(0.0, 1.0, 0.0))


As with vectors and matrices, you can declare quaternion types with an arbitrary numeric type like so::

    quatd = wp.types.quaternion(dtype=wp.float64)

You can also construct quaternions inside a kernel using named types (e.g. ``wp.quath``) or anonymous types (e.g. ``wp.quaternion``)::

    @wp.kernel
    def compute( ... ):
        ...

        # create a double precision identity quaternion:
        qd = wp.quat_identity(dtype=wp.float64)

        # precision defaults to wp.float32 so this creates a single precision identity quaternion:
        qf = wp.quat_identity()

        # create a half precision quaternion using a named type:
        qh = wp.quath(0.0, 0.0, 0.0, 1.0)

        # or using an anonymous type with explicitly typed arguments:
        qh = wp.quaternion(wp.float16(0.0), wp.float16(0.0), wp.float16(0.0), wp.float16(1.0))

        # from a vector/scalar:
        qh = wp.quath(wp.vec3h(0.0, 0.0, 0.0), 1.0)

.. _transform:

Transforms
##########

Transforms are 7D vectors of floats representing a spatial rigid body transformation in format (p, q) where p is a 3D vector, and q is a quaternion.

+-----------------+--------------------------------------------+
| transform       | Single-precision floating point transform  |
+-----------------+--------------------------------------------+
| transformf      | Single-precision floating point transform  |
+-----------------+--------------------------------------------+
| transformd      | Double-precision floating point transform  |
+-----------------+--------------------------------------------+
| transformh      | Half-precision floating point transform    |
+-----------------+--------------------------------------------+

Transforms can be constructed inside kernels from translation and rotation parts::

    @wp.kernel
    def compute( ... ):
        ...

        # create a transform from a vector/quaternion:
        t = wp.transform(
                wp.vec3(1.0, 2.0, 3.0),
                wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), wp.radians(30.0)))

        # transform a point
        p = wp.transform_point(t, wp.vec3(10.0, 0.5, 1.0))

        # transform a vector (ignore translation)
        p = wp.transform_vector(t, wp.vec3(10.0, 0.5, 1.0))


As with vectors and matrices, you can declare transform types with an arbitrary numeric type using ``wp.types.transformation()``, for example::

    transformd = wp.types.transformation(dtype=wp.float64)

You can also create identity transforms inside a kernel like so::

    @wp.kernel
    def compute( ... ):

        # create double precision identity transform:
        qd = wp.transform_identity(dtype=wp.float64)

.. _Structs:

Structs
#######

Users can define custom structure types using the :func:`@wp.struct <warp.struct>` decorator as follows::

    @wp.struct
    class MyStruct:

        param1: int
        param2: float
        param3: wp.array[wp.vec3]

Struct attributes must be annotated with their respective type. They can be constructed in Python scope and then passed to kernels as arguments::

    @wp.kernel
    def compute(args: MyStruct):

        tid = wp.tid()

        print(args.param1)
        print(args.param2)
        print(args.param3[tid])

    # construct an instance of the struct in Python
    s = MyStruct()
    s.param1 = 10
    s.param2 = 2.5
    s.param3 = wp.zeros(shape=10, dtype=wp.vec3)

    # pass to our compute kernel
    wp.launch(compute, dim=10, inputs=[s])

An array of structs can be zero-initialized as follows::

    a = wp.zeros(shape=10, dtype=MyStruct)

An array of structs can also be initialized from a list of struct objects::

    a = wp.array([MyStruct(), MyStruct(), MyStruct()], dtype=MyStruct)

Example: Using a struct in gradient computation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. testcode::

    import numpy as np

    import warp as wp


    @wp.struct
    class TestStruct:
        x: wp.vec3
        a: wp.array[wp.vec3]
        b: wp.array[wp.vec3]


    @wp.kernel
    def test_kernel(s: TestStruct):
        tid = wp.tid()

        s.b[tid] = s.a[tid] + s.x


    @wp.kernel
    def loss_kernel(s: TestStruct, loss: wp.array[float]):
        tid = wp.tid()

        v = s.b[tid]
        wp.atomic_add(loss, 0, float(tid + 1) * (v[0] + 2.0 * v[1] + 3.0 * v[2]))


    # create struct
    ts = TestStruct()

    # set members
    ts.x = wp.vec3(1.0, 2.0, 3.0)
    ts.a = wp.array(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), dtype=wp.vec3, requires_grad=True)
    ts.b = wp.zeros(2, dtype=wp.vec3, requires_grad=True)

    loss = wp.zeros(1, dtype=float, requires_grad=True)

    tape = wp.Tape()
    with tape:
        wp.launch(test_kernel, dim=2, inputs=[ts])
        wp.launch(loss_kernel, dim=2, inputs=[ts, loss])

    tape.backward(loss)

    print(loss)
    print(ts.a)

.. testoutput::

    [120.]
    [[1. 2. 3.]
     [4. 5. 6.]]

Example: Defining Operator Overloads
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code:: python

    @wp.struct
    class Complex:
        real: float
        imag: float

    @wp.func
    def add(
        a: Complex,
        b: Complex,
    ) -> Complex:
        return Complex(a.real + b.real, a.imag + b.imag)

    @wp.func
    def mul(
        a: Complex,
        b: Complex,
    ) -> Complex:
        return Complex(
            a.real * b.real - a.imag * b.imag,
            a.real * b.imag + a.imag * b.real,
        )

    @wp.kernel
    def kernel():
        a = Complex(1.0, 2.0)
        b = Complex(3.0, 4.0)

        c = a + b
        wp.printf("%.0f %+.0fi\n", c.real, c.imag)

        d = a * b
        wp.printf("%.0f %+.0fi\n", d.real, d.imag)

    wp.launch(kernel, dim=(1,))
    wp.synchronize()


Indexing and Slicing
####################

Indexing and slicing for vectors, matrices, quaternions, and transforms, follow NumPy-like semantics for element access: ::

    @wp.kernel
    def compute( ... ):
        v = wp.vec3(1.0, 2.0, 3.0)
        wp.expect_eq(v[-1], 3.0) # negative indices wrap
        wp.expect_eq(v[1:], wp.vec2(2.0, 3.0)) # slice returns a new vector

        v[::2] = 0.0 # slice assignment
        wp.expect_eq(v, wp.vec3(0.0, 2.0, 0.0))

        m = wp.matrix_from_rows(
            wp.vec3(1.0, 2.0, 3.0),
            wp.vec3(4.0, 5.0, 6.0),
            wp.vec3(7.0, 8.0, 9.0),
        )
        wp.expect_eq(m[:, 1], wp.vec3(2.0, 5.0, 8.0)) # column vector
        wp.expect_eq(
            m[:2, 1:], # 2x2 sub-matrix
            wp.matrix_from_rows(wp.vec2(2.0, 3.0), wp.vec2(5.0, 6.0))
        )

        m[:, 0] = wp.vec3(10.0, 11.0, 12.0) # column vector assignment
        wp.expect_eq(
            m,
            wp.matrix_from_rows(
                wp.vec3(10.0, 2.0, 3.0),
                wp.vec3(11.0, 5.0, 6.0),
                wp.vec3(12.0, 8.0, 9.0),
            )
        )

Negative indices are wrapped around, such that ``-1`` refers to the last element. Slices always create new copies.

For these fixed-size types, the ``start / stop / step`` values of a slice must
be **compile-time constants**. Simple element indexing (``v[i]``, ``m[i, j]``)
may use runtime expressions.


Unpacking
#########

Python's unpack operator (``*``) can be used in function calls inside kernels to expand vectors, matrices, quaternions, and 1D array slices into individual arguments:

.. code:: python

    @wp.kernel
    def compute(
        arr: wp.array[float],
    ):
        # Unpack a 1D array slice into a vector.
        v1 = wp.vec3(*arr[:3])
        wp.expect_eq(v1, wp.vec3(1.0, 2.0, 3.0))

        # Unpack a vector into function arguments.
        v2 = wp.vec2(1.0, 2.0)
        x2 = wp.max(*v2)
        wp.expect_eq(x2, 2.0)

        # Build larger vectors by unpacking smaller ones.
        v3 = wp.vec3(1.0, 2.0, 3.0)
        v4 = wp.vec4(*v3, 4.0)
        wp.expect_eq(v4, wp.vec4(1.0, 2.0, 3.0, 4.0))

        # Combine multiple unpacks.
        v5 = wp.vec2(1.0, 2.0)
        v6 = wp.vec2(3.0, 4.0)
        v7 = wp.vec4(*v5, *v6)
        wp.expect_eq(v7, wp.vec4(1.0, 2.0, 3.0, 4.0))

        # Unpack vector slices.
        v8 = wp.vec4(1.0, 2.0, 3.0, 4.0)
        v9 = wp.vec2(*v8[1:3])
        wp.expect_eq(v9, wp.vec2(2.0, 3.0))

        # Unpack matrix rows.
        m1 = wp.mat33(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)
        m2 = wp.matrix_from_rows(*m1[:2])
        wp.expect_eq(
            m2,
            wp.matrix_from_rows(
                wp.vec3(1.0, 2.0, 3.0),
                wp.vec3(4.0, 5.0, 6.0),
            )
        )


    arr = wp.array((1, 2, 3, 4, 5, 6, 7, 8, 9), dtype=float)
    wp.launch(compute, dim=1, inputs=(arr,))


When unpacking 1D arrays, the slice indices must be **compile-time constants** and non-negative.
The upper bound is required and negative indices or steps are not allowed since the array
length is not known at compile time.


Type Conversions
################

Warp is particularly strict regarding type conversions and does not perform *any* implicit conversion between numeric types.
The user is responsible for ensuring types for most arithmetic operators match, e.g.: ``x = float(0.0) + int(4)`` will result in an error.
This can be surprising for users that are accustomed to C-style conversions but avoids a class of common bugs that result from implicit conversions.

Users should explicitly cast variables to compatible types using constructors like
``int()``, ``float()``, :class:`wp.float16() <warp.float16>`, :class:`wp.uint8() <warp.uint8>`, etc.

.. note::

    For performance reasons, Warp relies on native compilers to perform numeric conversions (e.g., LLVM for CPU and NVRTC for CUDA).
    This is generally not a problem, but in some cases the results may vary on different devices.
    For example, the conversion ``wp.uint8(-1.0)`` results in undefined behavior, since the floating point value -1.0
    is out of range for unsigned integer types.

    C++ compilers are free to handle such cases as they see fit.
    Numeric conversions are only guaranteed to produce correct results when the value being converted is in the range
    supported by the target data type.

.. _runtime-constants:

Constants
---------

A Warp kernel can access Python variables defined outside of the kernel, which are treated as compile-time constants inside of the kernel.

.. code:: python

    TYPE_SPHERE = wp.constant(0)
    TYPE_CUBE = wp.constant(1)
    TYPE_CAPSULE = wp.constant(2)

    @wp.kernel
    def collide(geometry: wp.array[int]):

        t = geometry[wp.tid()]

        if t == TYPE_SPHERE:
            print("sphere")
        elif t == TYPE_CUBE:
            print("cube")
        elif t == TYPE_CAPSULE:
            print("capsule")

Note that using :func:`wp.constant() <warp.constant>` is no longer required, but it performs some type checking and can serve as a reminder that the variables are meant to be used as Warp constants.

A :func:`wp.constant() <warp.constant>` used without an explicit type constructor is treated as
:class:`wp.float32 <float32>` (for Python floats) or :class:`wp.int32 <int32>` (for Python integers).
To preserve full 64-bit precision, wrap the constant in an explicit type constructor
(e.g., ``wp.float64(wp.PI)`` or ``wp.int64(large_value)``).

The behavior is simple and intuitive when the referenced Python variables never change. For details and more complex scenarios, refer to :ref:`External References and Constants<external_references>`. The :ref:`Code Generation<code_generation>` section contains additional information and tips for advanced usage.

Predefined Constants
####################

For convenience, Warp has a number of predefined mathematical constants that
may be used both inside and outside Warp kernels.
The constants in the following table also have lowercase versions defined,
e.g. :const:`wp.E <warp.E>` and :const:`wp.e <warp.e>` are equivalent.

================ =========================
Name             Value
================ =========================
wp.E             2.71828182845904523536
wp.LOG2E         1.44269504088896340736
wp.LOG10E        0.43429448190325182765
wp.LN2           0.69314718055994530942
wp.LN10          2.30258509299404568402
wp.PHI           1.61803398874989484820
wp.PI            3.14159265358979323846
wp.HALF_PI       1.57079632679489661923
wp.TAU           6.28318530717958647692
wp.INF           math.inf
wp.NAN           float('nan')
================ =========================

The :const:`wp.NAN <warp.NAN>` constant may only be used with floating-point types.
Comparisons involving :const:`wp.NAN <warp.NAN>` follow the IEEE 754 standard,
e.g. ``wp.float32(wp.NAN) == wp.float32(wp.NAN)`` returns ``False``.
The :func:`wp.isnan() <warp._src.lang.isnan>` built-in function can be used to determine whether a
value is a NaN (or if a vector, matrix, or quaternion contains a NaN entry).

The following example shows how positive and negative infinity
can be used with floating-point types in Warp using the :const:`wp.inf <warp.inf>` constant:

.. code-block:: python

    @wp.kernel
    def test_infinity(outputs: wp.array[float]):
        outputs[0] = wp.float32(wp.inf)        # inf
        outputs[1] = wp.float32(-wp.inf)       # -inf
        outputs[2] = wp.float32(2.0 * wp.inf)  # inf
        outputs[3] = wp.float32(-2.0 * wp.inf) # -inf
        outputs[4] = wp.float32(2.0 / 0.0)     # inf
        outputs[5] = wp.float32(-2.0 / 0.0)    # -inf

Operators
----------

Boolean Operators
#################

+--------------+--------------------------------------+
|   a and b    | True if a and b are True             |
+--------------+--------------------------------------+
|   a or b     | True if a or b is True               |
+--------------+--------------------------------------+
|   not a      | True if a is False, otherwise False  |
+--------------+--------------------------------------+

Warp supports short-circuit evaluation for chained ``and``/``or`` expressions, consistent with both
Python and CUDA semantics. For example, in ``if arr and arr[i] > 0:`` the element access ``arr[i]``
is only evaluated when ``arr`` is not ``None``.


Comparison Operators
####################

+----------+---------------------------------------+
| a > b    | True if a strictly greater than b     |
+----------+---------------------------------------+
| a < b    | True if a strictly less than b        |
+----------+---------------------------------------+
| a >= b   | True if a greater than or equal to b  |
+----------+---------------------------------------+
| a <= b   | True if a less than or equal to b     |
+----------+---------------------------------------+
| a == b   | True if a equals b                    |
+----------+---------------------------------------+
| a != b   | True if a not equal to b              |
+----------+---------------------------------------+

Arithmetic Operators
####################

+-----------+--------------------------+
|  a + b    | Addition                 |
+-----------+--------------------------+
|  a - b    | Subtraction              |
+-----------+--------------------------+
|  a * b    | Multiplication           |
+-----------+--------------------------+
|  a @ b    | Matrix multiplication    |
+-----------+--------------------------+
|  a / b    | Floating point division  |
+-----------+--------------------------+
|  a // b   | Floored division         |
+-----------+--------------------------+
|  a ** b   | Exponentiation           |
+-----------+--------------------------+
|  a % b    | Modulus                  |
+-----------+--------------------------+


Since Warp does not perform implicit type conversions, operands should have compatible data types.
Users should use type constructors such as ``float()``, ``int()``, :class:`wp.int64() <warp.int64>`, etc. to cast variables
to the correct type.

The multiplication expression ``a * b`` can also be used to perform matrix multiplication
between :ref:`matrix types <mat>`.

Mapping Functions
#################

The :func:`wp.map() <warp.map>` function can be used to apply a function to each element of an array.


.. _devices:

Devices
-------

Warp assigns unique string aliases to all supported compute devices in the system.  There is currently a single CPU device exposed as ``"cpu"``.  Each CUDA-capable GPU gets an alias of the form ``"cuda:i"``, where ``i`` is the CUDA device ordinal.  This convention should be familiar to users of other popular frameworks like PyTorch.

It is possible to explicitly target a specific device with each Warp API call using the ``device`` argument::

    a = wp.zeros(n, device="cpu")
    wp.launch(kernel, dim=a.size, inputs=[a], device="cpu")

    b = wp.zeros(n, device="cuda:0")
    wp.launch(kernel, dim=b.size, inputs=[b], device="cuda:0")

    c = wp.zeros(n, device="cuda:1")
    wp.launch(kernel, dim=c.size, inputs=[c], device="cuda:1")

.. note::

    A Warp CUDA device (``"cuda:i"``) corresponds to the primary CUDA context of device ``i``.
    This is compatible with frameworks like PyTorch and other software that uses the CUDA Runtime API.
    It makes interoperability easy because GPU resources like memory can be shared with Warp.


Warp also provides functions that can be used to query the available devices on the system:


Default Device
##############

To simplify writing code, Warp has the concept of **default device**.  When the ``device`` argument is omitted from a Warp API call, the default device will be used.

Calling :func:`wp.get_device() <warp.get_device>` without an argument
will return an instance of :class:`warp.Device` for the default device.

During Warp initialization, the default device is set to ``"cuda:0"`` if CUDA is available.  Otherwise, the default device is ``"cpu"``.
If the default device is changed, :func:`wp.get_preferred_device() <warp.get_preferred_device>` can be used to get
the *original* default device.

:func:`wp.set_device() <warp.set_device>` can be used to change the default device::

    wp.set_device("cpu")
    a = wp.zeros(n)
    wp.launch(kernel, dim=a.size, inputs=[a])
   
    wp.set_device("cuda:0")
    b = wp.zeros(n)
    wp.launch(kernel, dim=b.size, inputs=[b])
   
    wp.set_device("cuda:1")
    c = wp.zeros(n)
    wp.launch(kernel, dim=c.size, inputs=[c])

.. note::

    For CUDA devices, :func:`wp.set_device() <warp.set_device>` does two things: It sets the Warp default device and it makes the device's CUDA context current.  This helps to minimize the number of CUDA context switches in blocks of code targeting a single device.

For PyTorch users, this function is similar to :func:`torch.cuda.set_device()`.
It is still possible to specify a different device in individual API calls, like in this snippet::

    # set default device
    wp.set_device("cuda:0")
   
    # use default device
    a = wp.zeros(n)
   
    # use explicit devices
    b = wp.empty(n, device="cpu")
    c = wp.empty(n, device="cuda:1")
   
    # use default device
    wp.launch(kernel, dim=a.size, inputs=[a])
   
    wp.copy(b, a)
    wp.copy(c, a)


Scoped Devices
##############

Another way to manage the default device is using :class:`wp.ScopedDevice <ScopedDevice>` objects.
They can be arbitrarily nested and restore the previous default device on exit::

    with wp.ScopedDevice("cpu"):
        # alloc and launch on "cpu"
        a = wp.zeros(n)
        wp.launch(kernel, dim=a.size, inputs=[a])
 
    with wp.ScopedDevice("cuda:0"):
        # alloc on "cuda:0"
        b = wp.zeros(n)
   
        with wp.ScopedDevice("cuda:1"):
            # alloc and launch on "cuda:1"
            c = wp.zeros(n)
            wp.launch(kernel, dim=c.size, inputs=[c])
   
        # launch on "cuda:0"
        wp.launch(kernel, dim=b.size, inputs=[b])


Example: Using :class:`wp.ScopedDevice <ScopedDevice>` with multiple GPUs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following example shows how to allocate arrays and launch kernels on all available CUDA devices.

.. code:: python

    import warp as wp


    @wp.kernel
    def inc(a: wp.array[float]):
        tid = wp.tid()
        a[tid] = a[tid] + 1.0


    # get all CUDA devices
    devices = wp.get_cuda_devices()
    device_count = len(devices)

    # number of launches
    iters = 1000

    # list of arrays, one per device
    arrs = []

    # loop over all devices
    for device in devices:
        # use a ScopedDevice to set the target device
        with wp.ScopedDevice(device):
            # allocate array
            a = wp.zeros(250 * 1024 * 1024, dtype=float)
            arrs.append(a)

            # launch kernels
            for _ in range(iters):
                wp.launch(inc, dim=a.size, inputs=[a])

    # synchronize all devices
    wp.synchronize()

    # print results
    for i in range(device_count):
        print(f"{arrs[i].device} -> {arrs[i].numpy()}")


Current CUDA Device
###################

Warp uses the device alias ``"cuda"`` to target the current CUDA device.  This allows external code to manage the CUDA device on which to execute Warp scripts.  It is analogous to the PyTorch ``"cuda"`` device, which should be familiar to Torch users and simplify interoperation.

In this snippet, we use PyTorch to manage the current CUDA device and invoke a Warp kernel on that device::

    def example_function():
        # create a Torch tensor on the current CUDA device
        t = torch.arange(10, dtype=torch.float32, device="cuda")

        a = wp.from_torch(t)

        # launch a Warp kernel on the current CUDA device
        wp.launch(kernel, dim=a.size, inputs=[a], device="cuda")

    # use Torch to set the current CUDA device and run example_function() on that device
    torch.cuda.set_device(0)
    example_function()

    # use Torch to change the current CUDA device and re-run example_function() on that device
    torch.cuda.set_device(1)
    example_function()

.. note::

    Using the device alias ``"cuda"`` can be problematic if the code runs in an environment where another part of the code can unpredictably change the CUDA context.  Using an explicit CUDA device like ``"cuda:i"`` is recommended to avoid such issues.

Device Synchronization
######################

CUDA kernel launches and memory operations can execute asynchronously. For the
choice between device, stream, and event synchronization—and the performance
cost of each—see :ref:`synchronization_guidance`.


Custom CUDA Contexts
####################

Warp is designed to work with arbitrary CUDA contexts so it can easily integrate into different workflows.

Applications built on the CUDA Runtime API target the *primary context* of each device.  The Runtime API hides CUDA context management under the hood.  In Warp, device ``"cuda:i"`` represents the primary context of device ``i``, which aligns with the CUDA Runtime API.

Applications built on the CUDA Driver API work with CUDA contexts directly and can create custom CUDA contexts on any device.  Custom CUDA contexts can be created with specific affinity or interop features that benefit the application.  Warp can work with these CUDA contexts as well.

The special device alias ``"cuda"`` can be used to target the current CUDA context, whether this is a primary or custom context.

In addition, Warp allows registering new device aliases for custom CUDA contexts using
:func:`wp.map_cuda_device() <map_cuda_device>` so that they can be explicitly targeted by name.
If the ``CUcontext`` pointer is available, it can be used to create a new device alias like this::

    wp.map_cuda_device("foo", ctypes.c_void_p(context_ptr))

Alternatively, if the custom CUDA context was made current by the application, the pointer can be omitted::

    wp.map_cuda_device("foo")

In either case, mapping the custom CUDA context allows us to target the context directly using the assigned alias::

    with wp.ScopedDevice("foo"):
        a = wp.zeros(n)
        wp.launch(kernel, dim=a.size, inputs=[a])

For allocation choices and direct access across CPU and CUDA devices, including
CUDA peer access, see :doc:`execution_and_performance/memory_management`.


Streams
-------

A CUDA stream is a sequence of operations that execute in order on the GPU.
Operations from different streams may run concurrently and may be interleaved by the device scheduler.
See the :ref:`Streams documentation <streams>` for more information on using streams.


Events
------

Events can be inserted into streams and used to synchronize a stream
with a different one. See the :ref:`Events documentation <cuda_events>` for
information on how to use events for cross-stream synchronization
or the :ref:`CUDA Events Timing documentation <cuda_events_profiling>` for
information on how to use events for measuring GPU performance.


.. _graphs:

Graphs
-----------

Issuing Warp operations one at a time from Python adds host overhead, especially
for inexpensive kernels. Warp's graph capture feature records a sequence of
supported operations and replays it with one
:func:`wp.capture_launch() <warp.capture_launch>` call.

On CUDA devices, live capture uses `CUDA graphs
<https://developer.nvidia.com/blog/cuda-graphs/>`_. On CPU devices, Warp
records operations in an API Capture (APIC) operation stream and replays that
stream in C++. Both paths use the same
:func:`wp.capture_begin() <warp.capture_begin>` /
:func:`wp.capture_end() <warp.capture_end>` /
:func:`wp.capture_launch() <warp.capture_launch>` API. APIC can also serialize
supported CPU or CUDA graphs for later replay from Python or a standalone C++
program; see :ref:`cpu_graphs` and :ref:`apic_save_load`.

To record a sequence of operations, use
:func:`wp.capture_begin() <warp.capture_begin>` and
:func:`wp.capture_end() <warp.capture_end>` as follows:

.. code:: python

    # begin capture
    wp.capture_begin(device="cuda")

    try:
        # record launches
        for i in range(100):
            wp.launch(kernel=compute1, inputs=[a, b], device="cuda")
    finally:
        # end capture and return a graph object
        graph = wp.capture_end(device="cuda")

We strongly recommend the use of the try-finally pattern when capturing graphs because the `finally`
statement will ensure :func:`wp.capture_end <warp.capture_end>` gets called, even if an exception occurs during
capture, which would otherwise trap the stream in a capturing state.

Once a graph has been constructed it can be executed: ::

    wp.capture_launch(graph)

The :class:`wp.ScopedCapture <warp.ScopedCapture>` context manager can be used to simplify the code and
ensure that :func:`wp.capture_end <warp.capture_end>` is called regardless of exceptions:

.. code:: python

    with wp.ScopedCapture(device="cuda") as capture:
        # record launches
        for i in range(100):
            wp.launch(kernel=compute1, inputs=[a, b], device="cuda")

    wp.capture_launch(capture.graph)

By default, :class:`~warp.ScopedCapture` starts capture on the specified ``device`` or ``stream`` without
changing Warp's active device or stream, so implicit launches and allocations continue targeting the caller's
current device and stream. Pass ``make_current=True`` (or wrap the block in :class:`~warp.ScopedDevice` /
:class:`~warp.ScopedStream`) to make the capture device and stream current for the duration of the block and
restore them on exit.

CUDA graph capture also accepts a ``capture_mode`` argument, which controls how strictly CUDA rejects capture-unsafe
runtime API calls while capture is active. Warp defaults to ``wp.CaptureMode.THREAD_LOCAL``, matching its historical
behavior. When composing with libraries that may perform lazy CUDA runtime calls during capture, such as context or
allocator initialization, use ``wp.CaptureMode.RELAXED``:

.. code:: python

    with wp.ScopedCapture(device="cuda", capture_mode=wp.CaptureMode.RELAXED) as capture:
        # record launches
        for i in range(100):
            wp.launch(kernel=compute1, inputs=[a, b], device="cuda")

The ``capture_mode`` argument applies only to CUDA graph capture and is ignored for CPU graph recording.

Graph capture records supported Warp operations issued while capture is active;
it does not record arbitrary Python execution. The supported operation set
depends on the capture path and is described in :ref:`cpu_graphs` and
:ref:`apic_save_load`. Capture has setup overhead, so it is generally most
useful when the graph will be launched more than once.

Conditional Execution
#####################

Graph capture supports dynamic control flow on both CPU and CUDA devices.
CUDA graph capture implements it with conditional graph nodes, which require CUDA 12.4+.

:func:`wp.capture_if <warp.capture_if>` creates a dynamic branch based on a condition. The condition value is read from a single-element ``int`` array, where a non-zero value means that the condition is True.

.. code:: python

    # create condition
    cond = wp.zeros(1, dtype=int)

    with wp.ScopedCapture() as capture:
        wp.launch(foo, ...)

        # execute a branch based on the condition value
        wp.capture_if(cond,
                      on_true=...,
                      on_false=...)

        wp.launch(bar, ...)

The condition value can be updated by kernels launched prior to ``capture_if()`` in the same graph (e.g. kernel ``foo`` above) or it can be updated by other means before the graph is launched. Note that during graph capture, the value of the condition is ignored. It is only used when the graph is launched, making dynamic control flow possible.

.. code:: python

    # this will execute the `on_true` branch
    cond.fill_(1)
    wp.capture_launch(capture.graph)

    # this will execute the `on_false` branch
    cond.fill_(0)
    wp.capture_launch(capture.graph)

``on_true`` and ``on_false`` can be previously captured graph objects or Python callback functions,
subject to the restrictions on graph objects in the notes at the end of this section.
Python callbacks are captured as child graphs of the enclosing graph.
It's possible to specify only one or both callbacks, as needed.
When the parent graph is launched, the correct child graph is executed based on the value of the condition.
On CUDA devices, this is done efficiently on the GPU without involving the CPU.
On CPU devices, graph replay evaluates the condition in native code without calling back into Python.

Here is an example that uses previously captured graphs:

.. code:: python

    @wp.kernel
    def hello_kernel():
        print("Hello")

    @wp.kernel
    def goodbye_kernel():
        print("Goodbye")

    @wp.kernel
    def yes_kernel():
        print("Yes!")

    @wp.kernel
    def no_kernel():
        print("No!")


    # create condition
    cond = wp.zeros(1, dtype=int)

    # capture the on_true branch
    with wp.ScopedCapture() as yes_capture:
        wp.launch(yes_kernel, dim=1)

    # capture the on_false branch
    with wp.ScopedCapture() as no_capture:
        wp.launch(no_kernel, dim=1)

    # capture the main graph
    with wp.ScopedCapture() as capture:
        wp.launch(hello_kernel, dim=1)

        # specify branches using subgraphs
        wp.capture_if(cond,
                      on_true=yes_capture.graph,
                      on_false=no_capture.graph)

        wp.launch(goodbye_kernel, dim=1)

    # execute on_true branch
    cond.fill_(1)
    wp.capture_launch(capture.graph)

    # execute on_false branch
    cond.fill_(0)
    wp.capture_launch(capture.graph)

    wp.synchronize_device()

Here is an example that uses Python callback functions. These callbacks will be captured as child graphs of the main graph:

.. code:: python

    @wp.kernel
    def hello_kernel():
        print("Hello")

    @wp.kernel
    def goodbye_kernel():
        print("Goodbye")

    @wp.kernel
    def yes_kernel():
        print("Yes!")

    @wp.kernel
    def no_kernel():
        print("No!")


    # create condition
    cond = wp.zeros(1, dtype=int)

    # Python callback for the on_true branch
    def yes_callback():
        wp.launch(yes_kernel, dim=1)

    # Python callback for the on_false branch
    def no_callback():
        wp.launch(no_kernel, dim=1)

    # capture the main graph
    with wp.ScopedCapture() as capture:
        wp.launch(hello_kernel, dim=1)

        # specify branches using Python callback functions
        wp.capture_if(cond,
                      on_true=yes_callback,
                      on_false=no_callback)

        wp.launch(goodbye_kernel, dim=1)

    # execute on_true branch
    cond.fill_(1)
    wp.capture_launch(capture.graph)

    # execute on_false branch
    cond.fill_(0)
    wp.capture_launch(capture.graph)

    wp.synchronize_device()

When using Python callback functions, any extra keyword arguments to :func:`wp.capture_if <warp.capture_if>` are forwarded to the callbacks.

:func:`wp.capture_while <warp.capture_while>` creates a dynamic loop based on a condition. Similarly to :func:`wp.capture_if <warp.capture_if>`, the condition value is read from a single-element ``int`` array, where a non-zero value means that the condition is True.

.. code:: python

    # create condition
    cond = wp.zeros(1, dtype=int)

    with wp.ScopedCapture() as capture:
        wp.launch(foo, ...)

        # execute the while_body while the condition is true
        wp.capture_while(cond, while_body=...)

        wp.launch(bar, ...)

The ``while_body`` callback will be executed as long as the condition is
non-zero. The callback is responsible for updating the condition value so that
the loop eventually terminates.
``while_body`` can be a previously captured graph or a Python callback function,
subject to the restrictions on graph objects in the notes at the end of this section.
Here is an example that will run some number of iterations, using the
condition value as a counter:

.. code:: python

    @wp.kernel
    def hello_kernel():
        print("Hello")

    @wp.kernel
    def goodbye_kernel():
        print("Goodbye")

    @wp.kernel
    def body_kernel(cond: wp.array[int]):
        tid = wp.tid()
        print(cond[0])
        # decrement the condition counter
        if tid == 0:
            cond[0] -= 1    


    # create condition
    cond = wp.zeros(1, dtype=int)

    # capture the while_body
    with wp.ScopedCapture() as body_capture:
        wp.launch(body_kernel, dim=1, inputs=[cond])

    # capture the main graph
    with wp.ScopedCapture() as capture:
        wp.launch(hello_kernel, dim=1)

        # dynamic loop
        wp.capture_while(cond, while_body=body_capture.graph)

        wp.launch(goodbye_kernel, dim=1)

    # loop 5 times
    cond.fill_(5)
    wp.capture_launch(capture.graph)

    # loop 2 times
    cond.fill_(2)
    wp.capture_launch(capture.graph)

    wp.synchronize_device()


.. note::
    CUDA graph conditional node support is only available if Warp is built using
    CUDA Toolkit 12.4+ and the NVIDIA driver supports CUDA 12.4+. CPU graph
    capture records :func:`wp.capture_if <warp.capture_if>` and
    :func:`wp.capture_while <warp.capture_while>` through APIC and does not use
    CUDA graph conditional nodes.

.. note::
    Due to a current CUDA limitation, CUDA graphs with conditional nodes cannot be used as child graphs.
    A previously captured graph used as a branch or loop body therefore cannot itself contain conditionals,
    and CPU capture enforces the same rule so that code behaves the same on both devices.
    If nesting is required, use Python callback functions.
    CUDA captures with ``apic=True`` also require Python callbacks
    for ``capture_if()`` / ``capture_while()`` bodies.
    CPU captures accept previously captured CPU :class:`Graph` objects as branches and loop bodies,
    but not yet graphs loaded with :func:`wp.capture_load() <warp.capture_load>`.
    :func:`wp.capture_save() <warp.capture_save>` rejects a CPU graph that records a :class:`Graph` branch.

.. note::
    CUDA does not allow memory allocations inside conditional body graphs, so
    operations that allocate temporary storage on each call cannot be captured
    in a :func:`wp.capture_if <warp.capture_if>` or
    :func:`wp.capture_while <warp.capture_while>` body. For prefix sums, pass a
    preallocated buffer through the ``temp_storage`` argument of
    :func:`wp.utils.array_scan() <warp.utils.array_scan>`, sized with
    :func:`wp.utils.array_scan_temp_storage_size() <warp.utils.array_scan_temp_storage_size>`:

    .. code:: python

        n = counts.size
        temp = wp.empty(wp.utils.array_scan_temp_storage_size(n, counts.dtype), dtype=wp.uint8)

        def body():
            wp.utils.array_scan(counts, offsets, inclusive=False, temp_storage=temp)
            ...

        with wp.ScopedCapture() as capture:
            wp.capture_while(cond, while_body=body)

    The same applies to CUDA graph captures that Warp did not start, such as a
    capture begun by another framework. Graphs saved with
    :func:`wp.capture_save() <warp.capture_save>` do not store the buffer; a
    graph loaded on a CUDA device allocates its own scan storage once, when it
    is loaded.

.. note::
    :func:`wp.capture_if <warp.capture_if>` and :func:`wp.capture_while <warp.capture_while>` will work even without graph capture on any device. If there is no active capture, the condition will be evaluated on the CPU and the correct branch will be executed immediately. This makes it possible to write code that works similarly with and without graph capture.

CUDA graph captures can use :func:`wp.capture_get_dependencies <warp.capture_get_dependencies>` and
:func:`wp.capture_set_dependencies <warp.capture_set_dependencies>` to record independent branches on one stream.
This is useful when a captured step contains work on separate data, such as independent solvers or environments:
on a single stream the graph would run them one after the other, while branches let the driver run them
concurrently. Operations recorded from the same dependency set may run concurrently, so the caller must set
dependencies to preserve any required ordering. Join branches before recording an operation that reads all their
results:

.. code:: python

    with wp.ScopedCapture() as capture:
        fork = wp.capture_get_dependencies()
        tails = []
        for array in arrays:
            wp.capture_set_dependencies(fork)
            wp.launch(work, dim=n, inputs=[array])
            tails.extend(wp.capture_get_dependencies())
        wp.capture_set_dependencies(tails)
        wp.launch(combine, dim=n, inputs=arrays)

The dependency handles are immutable :class:`wp.CaptureDependency <warp.CaptureDependency>` objects, which can be compared and
hashed. They are valid only during the capture that returned them, and a handle of another capture is rejected.
For CUDA interoperability, the read-only ``dependency.cuda_node`` property gives the CUDA graph node pointer as an
integer, or ``None`` when there is no CUDA node. Pass the handle itself to ``wp.capture_set_dependencies()``.

A capture started with ``apic=True`` refuses :func:`wp.capture_set_dependencies <warp.capture_set_dependencies>`:
a saved graph does not keep dependency sets.


.. _cpu_graphs:

CPU Graphs
##########

.. admonition:: Experimental

    CPU graph capture is experimental. The recorded operation set, file format, and
    Python and C API are subject to change without a formal deprecation cycle.

CPU graph capture uses the same core API as CUDA graph capture. Operations
recorded between :func:`wp.capture_begin() <warp.capture_begin>` and
:func:`wp.capture_end() <warp.capture_end>` are deferred until
:func:`wp.capture_launch() <warp.capture_launch>` is called, at which point Warp
replays them in a C++ loop. This eliminates the per-kernel Python
dispatch overhead that otherwise dominates CPU launches:

.. testcode::

    import warp as wp

    @wp.kernel(module="unique")
    def my_kernel(a: wp.array[float], b: wp.array[float]):
        i = wp.tid()
        b[i] = a[i] + 1.0

    N = 1024
    steps = 10

    a = wp.zeros(N, dtype=float, device="cpu")
    b = wp.zeros(N, dtype=float, device="cpu")

    with wp.ScopedCapture(device="cpu") as capture:
        for _ in range(steps):
            wp.launch(my_kernel, dim=N, inputs=[a, b], device="cpu")

    # Replay the entire batch with one call into Warp
    wp.capture_launch(capture.graph)

CPU graph capture currently supports:

- Forward and backward kernel launches
  (:func:`wp.launch() <warp.launch>`, :func:`wp.launch_tiled() <warp.launch_tiled>`,
  and the adjoint launches emitted by :class:`wp.Tape <warp.Tape>` /
  :meth:`Tape.backward() <warp.Tape.backward>`).
- Reusable launches created with ``wp.launch(..., record_cmd=True)`` when they
  are replayed with :meth:`Launch.launch() <warp.Launch.launch>`.
- Memory copies between CPU arrays (:func:`wp.copy() <warp.copy>`),
  :meth:`array.zero_() <warp.array.zero_>`, and :meth:`array.fill_() <warp.array.fill_>` on
  contiguous arrays, strided views, and :class:`wp.indexedarray <warp.indexedarray>`. Indexed
  copies and fills read the index arrays on each replay. Strided and indexed copies are
  live-only (see the limitations below).
- Host library helpers including
  :func:`wp.utils.array_sum() <warp.utils.array_sum>`,
  :func:`wp.utils.array_inner() <warp.utils.array_inner>`,
  :func:`wp.utils.array_scan() <warp.utils.array_scan>`,
  :func:`wp.utils.radix_sort_pairs() <warp.utils.radix_sort_pairs>`,
  :func:`wp.utils.segmented_sort_pairs() <warp.utils.segmented_sort_pairs>`,
  :func:`wp.utils.runlength_encode() <warp.utils.runlength_encode>`, the
  ``warp.sparse`` BSR ``from_triplets`` / ``transpose`` topology builders, and
  :func:`wp.sparse.bsr_compress() <warp.sparse.bsr_compress>`, which replays on the
  current offsets, row counts, columns, and values.
- Bounding-volume-hierarchy updates (:meth:`wp.Bvh.refit() <warp.Bvh.refit>` and
  :meth:`wp.Bvh.rebuild() <warp.Bvh.rebuild>`), re-run on replay against the
  current ``lowers`` / ``uppers`` so a captured graph queries the updated tree.
  For CPU graphs, these operations are live-only and cannot be saved (see the
  limitations below).
- Mesh updates (:meth:`wp.Mesh.refit() <warp.Mesh.refit>` and assignments to
  :attr:`Mesh.points <warp.Mesh.points>` or :attr:`Mesh.velocities <warp.Mesh.velocities>`),
  applied on replay in capture order and against the current point data, so a
  captured graph queries the updated mesh. Like BVH updates, they are live-only.
- Volume topology updates (:meth:`wp.Volume.rebuild() <warp.Volume.rebuild>`, and rebuildable
  :meth:`Volume.allocate_by_tiles() <warp.Volume.allocate_by_tiles>` /
  :meth:`Volume.allocate_by_voxels() <warp.Volume.allocate_by_voxels>` called inside the capture)
  and the coordinate queries :meth:`Volume.get_tiles() <warp.Volume.get_tiles>` and
  :meth:`Volume.get_voxels() <warp.Volume.get_voxels>`, re-run on replay against the
  current points, point mask, and status arrays. Allocation reserves the volume's
  storage at capture time; its topology is built on every replay. These are live-only too.
- Live CPU graphs record :meth:`HashGrid.build() <warp.HashGrid.build>` in
  operation order. Each replay reads the current contents of the normalized
  point and optional group arrays, and the first replay may allocate or grow
  the grid buffers.
- Conditional graph nodes (:func:`wp.capture_if() <warp.capture_if>` and
  :func:`wp.capture_while() <warp.capture_while>`). The condition is re-evaluated
  on every replay, so a captured ``while`` loop can iterate a different number
  of times each call.

The following kernel patterns are also supported under capture: tile primitives
(``wp.tile_zeros``, ``wp.tile``, ``wp.untile``, tile reductions and scans),
kernels with scalar parameters of any size, and empty / zero-length array
arguments.

Memory allocations made during CPU capture, including temporary arrays borrowed
by ``warp.fem`` internals, are retained for the lifetime of the graph and reused
on replay. ``Device.is_capturing`` reports active CPU graph capture.

To inspect what a capture recorded, write its operations to a DOT file with
:func:`wp.capture_debug_dot_print() <warp.capture_debug_dot_print>`, as for CUDA graphs.
This works for live graphs and for graphs loaded with :func:`wp.capture_load() <warp.capture_load>`
or :func:`wp.capture_load_from_bytes() <warp.capture_load_from_bytes>`.

Important CPU graph behavior and current limitations:

- :func:`wp.utils.array_scan() <warp.utils.array_scan>` records ``int32``, ``float32``,
  ``int64``, and ``float64`` scalar and vector scans -- including positively-strided
  (non-contiguous) 1D arrays -- into the CPU graph's operation stream. Non-empty scans
  with negative strides raise :exc:`NotImplementedError` inside a CPU
  :class:`ScopedCapture`; run them outside the captured region.
- :func:`wp.utils.array_sum() <warp.utils.array_sum>` and
  :func:`wp.utils.array_inner() <warp.utils.array_inner>` require an explicit
  ``out`` array for non-empty calls during CPU graph capture. Explicit counts, composite dtypes,
  and positive-stride axis reductions are recorded; negative strides raise
  :exc:`NotImplementedError`, and negative counts raise :exc:`RuntimeError`.
  Counts and reduction strides must fit a signed 32-bit integer, and participating
  addresses and layout strides must be aligned to the reduction's scalar type.
- :func:`wp.utils.runlength_encode() <warp.utils.runlength_encode>` requires an explicit
  ``run_count`` array during CPU graph capture; the host-return form (``run_count=None``)
  raises :exc:`NotImplementedError`, because its capture-time host integer cannot
  represent the replay-time result.
- :func:`wp.copy() <warp.copy>` between strided or indexed CPU arrays, including
  :meth:`array.assign() <warp.array.assign>`, is recorded for live replay, which reads the index
  arrays' current contents. These copies cannot be saved yet, so they raise
  :exc:`NotImplementedError` in a capture with ``apic=True``. Inside any CPU
  :class:`ScopedCapture`, copies of arrays with negative strides, copies through non-contiguous
  index arrays, copies to or from ``wp.fabricarray`` / ``wp.indexedfabricarray``, and copies
  between a non-contiguous CPU array and an array on another device raise
  :exc:`NotImplementedError`. So do ``numpy()`` and
  ``list()`` (and so ``str()``) on a non-empty CPU ``wp.indexedarray``, because the capture does
  not run the copy that gathers its elements.
- A CPU graph capture does not record a :func:`wp.copy() <warp.copy>` between a contiguous CPU
  array and an array on another device: the copy runs once during the capture, and replays
  skip it.
- :meth:`array.fill_() <warp.array.fill_>` or :meth:`array.zero_() <warp.array.zero_>` on arrays
  with negative strides or on ``wp.fabricarray`` / ``wp.indexedfabricarray`` raise
  :exc:`NotImplementedError` inside a CPU :class:`ScopedCapture`. So do strided and indexed fills
  with a value that holds an array, a non-zero ``wp.handle``, or a texture, directly or in a
  struct field.
- Building a :class:`wp.Mesh <warp.Mesh>` or :class:`wp.Bvh <warp.Bvh>`, and allocating a
  volume without rebuild capacity with :meth:`Volume.allocate_by_tiles() <warp.Volume.allocate_by_tiles>` or
  :meth:`Volume.allocate_by_voxels() <warp.Volume.allocate_by_voxels>`, raise :exc:`NotImplementedError`
  inside a CPU :class:`ScopedCapture`. These run on the host and cannot be recorded, so they would
  run once at capture time and never on replay. Build meshes, BVHs, and volumes before the capture
  and update them inside it with the recorded operations listed above.
- Reusable launches with array parameters must be updated through Warp-level
  setters such as :meth:`Launch.set_param_at_index() <warp.Launch.set_param_at_index>`.
  Raw ctype array parameters passed through
  :meth:`Launch.set_param_at_index_from_ctype() <warp.Launch.set_param_at_index_from_ctype>`
  cannot be recorded because APIC needs the original :class:`warp.array`
  object to preserve its replay-time memory reference.
- Kernel parameters of type ``wp.fabricarray`` or ``wp.indexedfabricarray``
  cannot yet be recorded by APIC. ``wp.fixedarray`` is a compiler-only stack
  array type and cannot be passed as a host kernel argument.
- :meth:`BsrMatrix.nnz_sync() <warp.sparse.BsrMatrix.nnz_sync>` and
  :meth:`BsrMatrix.mean_row_count_sync() <warp.sparse.BsrMatrix.mean_row_count_sync>`
  cannot read the result of a topology update recorded earlier in the same CPU
  capture. Read the count after replay, or avoid the readback inside the captured
  region.
- :meth:`BsrMatrix.status_sync() <warp.sparse.BsrMatrix.status_sync>` cannot read
  the sparse status during a live CUDA graph capture (it requires a device-to-host
  readback) or during CPU graph capture (a recorded status update is applied only
  on replay). Read the status after replay instead.
- :meth:`wp.Mesh.refit() <warp.Mesh.refit>` supports in-process CPU and CUDA graph
  replay. :func:`wp.capture_save() <warp.capture_save>` rejects graphs containing
  mesh refits or assignments to :attr:`Mesh.points <warp.Mesh.points>` or
  :attr:`Mesh.velocities <warp.Mesh.velocities>`. Queries against a mesh prepared
  before capture can be saved, including meshes with triangle adjacency.
- :meth:`wp.Bvh.refit() <warp.Bvh.refit>`,
  :meth:`wp.Bvh.rebuild() <warp.Bvh.rebuild>`, :meth:`wp.Volume.rebuild() <warp.Volume.rebuild>`,
  :meth:`Volume.get_tiles() <warp.Volume.get_tiles>`, and
  :meth:`Volume.get_voxels() <warp.Volume.get_voxels>` have APIC records only for live
  CPU graphs. Their BVH or volume handle is process-local, so
  :func:`wp.capture_save() <warp.capture_save>` rejects a graph that records
  any of these operations.
- Recorded operations take effect only when the graph is launched. For example,
  after capturing ``mesh.points = new_points``, :attr:`Mesh.points <warp.Mesh.points>`
  returns ``new_points`` immediately, but kernels launched outside the graph keep
  seeing the previous points until the first replay.
- Recording is scoped to the capture's device: a host (CPU) helper op invoked while a CUDA
  graph capture is active executes immediately instead of being recorded into the CUDA graph,
  and vice versa.
- Only one APIC-backed capture—any CPU capture or a CUDA capture with
  ``apic=True``—may be active in a process. CUDA captures with ``apic=False``
  follow CUDA stream and capture-mode rules.
- A captured CPU graph replays correctly even after the caller releases its
  own references to the Warp arrays used during capture. You do not need to
  keep arrays passed to captured kernel launches or
  :func:`wp.copy() <warp.copy>` operations alive for the graph to run, and an
  array view used as a kernel argument may be released once capture ends.
- This guarantee covers only memory Warp owns. It does not extend the lifetime
  of an external allocation passed to ``wp.array(ptr=...)`` without a
  ``deleter``: the caller still owns that memory and must keep it alive, at the
  same address, until the graph is destroyed. Freeing or reusing it sooner is
  undefined behavior.


.. _apic_save_load:

API Capture: Saving and Loading Graphs
######################################

.. admonition:: Experimental

    API Capture (APIC) is experimental. The ``.wrp`` file format, the Python
    :func:`wp.capture_save() <warp.capture_save>` / :func:`wp.capture_load() <warp.capture_load>`
    surface, the C ``wp_apic_*`` API, and the recorded operation set are all
    subject to change without a formal deprecation cycle. The writer and loader
    must use the same Warp version. The current writer and reader use format
    version 21, which adds mesh triangle adjacency.
    Recapture graphs saved with earlier formats.

The APIC operation stream lets Warp serialize a supported captured graph to
disk and load it back later from another Python program or a standalone C++
application without a Python runtime. This is useful for shipping a precomputed
simulation pipeline as part of a binary, or for amortizing capture cost across
many runs. The standalone dependencies for CUDA and CPU replay are described
below.

Capturing for serialization
^^^^^^^^^^^^^^^^^^^^^^^^^^^

To make a captured graph eligible for saving, pass ``apic=True`` to
:func:`wp.capture_begin() <warp.capture_begin>` (or :class:`wp.ScopedCapture <warp.ScopedCapture>`).
On CUDA this enables APIC operation-stream recording alongside CUDA graph
capture; on CPU the operation stream is always recorded (it is the only replay
mechanism), and ``apic=True`` simply enables
:func:`wp.capture_save() <warp.capture_save>`.

On CUDA, ``apic=True`` records the following supported operations so saved
graphs replay them from current inputs: kernel launches (forward, adjoint, and reusable
``record_cmd=True`` launches), contiguous same-device memory copies and memsets,
:meth:`array.fill_() <warp.array.fill_>` on contiguous arrays, strided views, and
:class:`wp.indexedarray <warp.indexedarray>`,
:func:`wp.utils.array_sum() <warp.utils.array_sum>`,
:func:`wp.utils.array_inner() <warp.utils.array_inner>`,
:func:`wp.utils.array_scan() <warp.utils.array_scan>`,
:func:`wp.utils.radix_sort_pairs() <warp.utils.radix_sort_pairs>`,
:func:`wp.utils.segmented_sort_pairs() <warp.utils.segmented_sort_pairs>`,
:func:`wp.utils.runlength_encode() <warp.utils.runlength_encode>` (with an explicit
``run_count``), :func:`wp.sparse.bsr_from_triplets() <warp.sparse.bsr_from_triplets>`,
:func:`wp.sparse.bsr_set_from_triplets() <warp.sparse.bsr_set_from_triplets>` with compact or padded topology,
:func:`wp.sparse.bsr_assign() <warp.sparse.bsr_assign>`,
:func:`wp.sparse.bsr_axpy() <warp.sparse.bsr_axpy>`,
:func:`wp.sparse.bsr_mm() <warp.sparse.bsr_mm>` when no host count readback is required,
:func:`wp.sparse.bsr_set_transpose() <warp.sparse.bsr_set_transpose>`,
:func:`wp.sparse.bsr_compress() <warp.sparse.bsr_compress>`, and
:func:`wp.capture_if() <warp.capture_if>` / :func:`wp.capture_while() <warp.capture_while>`
conditionals. Unlike the CPU path, CUDA host code for these helper operations
issues CUDA operations while CUDA stream capture is active so the driver
records graph nodes. No recorded GPU reduction executes during capture; recorded
GPU work begins only when the graph is launched. Work issued during the capture on
a stream that isn't part of it, such as inside
``wp.ScopedStream(stream, sync_enter=False)``, runs once at capture time and is in
neither the live graph nor the saved one.

The graph-capturable :func:`wp.sparse.bsr_mm() <warp.sparse.bsr_mm>` forms are
also saveable with APIC: use ``topology="masked"``, ``reuse_topology=True``,
``max_new_nnz``, or padded topology with supplied work arrays. The default compact
path without a reusable topology or an explicit bound requires a host count
readback and remains unavailable during graph capture.

During a matching-device CUDA ``apic=True`` capture, non-empty calls to
:func:`wp.utils.array_sum() <warp.utils.array_sum>` and
:func:`wp.utils.array_inner() <warp.utils.array_inner>` require an explicit
``out`` array. Explicit counts, composite dtypes, and positive-stride axis reductions are
recorded. A negative count raises :exc:`RuntimeError` in that capture, and any negative input
or output stride raises :exc:`NotImplementedError`, including for a zero-count call. Counts and
reduction strides must fit a signed 32-bit integer, and participating addresses and layout
strides must be aligned to the reduction's scalar type.

A few operations cannot be captured for save/load on CUDA and raise
:exc:`NotImplementedError` during an ``apic=True`` capture; build these outside the captured
region:

- :meth:`HashGrid.build() <warp.HashGrid.build>`, because ``HashGrid``
  resources and their process-local IDs cannot yet be serialized. Use
  ``apic=False`` for live CUDA graph capture.
- :meth:`array.fill_() <warp.array.fill_>` on arrays with negative strides or on Fabric
  arrays, fills whose value is larger than 3968 bytes, and strided and indexed fills with a
  value that holds an array, a non-zero ``wp.handle``, or a texture, directly or in a struct
  field.
- The host-return form of :func:`wp.utils.runlength_encode() <warp.utils.runlength_encode>`
  (``run_count=None``).
- :func:`wp.copy() <warp.copy>` other than a contiguous same-device copy: cross-device copies
  (host-to-device, device-to-host, and peer-to-peer) and non-contiguous (strided / indexed /
  Fabric) copies. Only contiguous same-device copies are recorded; the rest raise so a saved
  graph cannot silently omit them (device-to-host save/load additionally needs a
  host-destination region model that does not exist yet).

.. testsetup:: apic_save

    import os
    import tempfile
    _apic_save_orig_cwd = os.getcwd()
    _apic_save_tmpdir = tempfile.mkdtemp()
    os.chdir(_apic_save_tmpdir)

.. testcode:: apic_save
    :skipif: wp.get_cuda_device_count() == 0

    import warp as wp

    @wp.kernel(module="unique")
    def integrate(positions: wp.array[wp.vec3], results: wp.array[wp.vec3]):
        i = wp.tid()
        results[i] = positions[i] + wp.vec3(0.0, -9.8, 0.0)

    N = 1024
    steps = 10

    positions = wp.zeros(N, dtype=wp.vec3, device="cuda")
    results = wp.zeros(N, dtype=wp.vec3, device="cuda")

    with wp.ScopedCapture(device="cuda", apic=True) as capture:
        for _ in range(steps):
            wp.launch(integrate, dim=N, inputs=[positions, results], device="cuda")

    wp.capture_save(
        capture.graph,
        "simulation",
        inputs={"positions": positions},
        outputs={"results": results},
    )

.. testcleanup:: apic_save

    import shutil
    os.chdir(_apic_save_orig_cwd)
    shutil.rmtree(_apic_save_tmpdir, ignore_errors=True)

This writes:

- ``simulation.wrp`` — a binary file containing the recorded operation stream,
  memory region snapshots, kernel and module metadata, and named bindings.
- ``simulation_modules/`` — a directory containing the compiled kernel binaries
  (``.cubin`` / ``.ptx`` for CUDA, ``.o`` for CPU) referenced by the operation
  stream.

By default, :func:`wp.capture_save() <warp.capture_save>` uses
``source_fallback=False``: CUDA artifacts contain compiled binaries without
generated ``.cu`` source, and saving does not report source portability
limitations. To package generated CUDA source for replay on another supported
GPU, pass ``source_fallback=True`` alongside any ``inputs`` and ``outputs``.

When source fallback is requested, every captured CUDA module must have
generated source that has not changed since the module loaded and a
reproducible compile recipe. Warp uses the shared ``.cu`` file that code
generation wrote beside the module binary, in the kernel cache or an
ahead-of-time module directory, and checks its file identity before and after
reading it at save time. Source reads, hashing, and dependency checks for APIC
occur only when saving with source fallback enabled. Keep the generated source
available until saving completes.

Missing or changed source, binary names that cannot be verified against the
hashed module identifier (including any module that uses ``strip_hash=True``),
caller-provided CUDA include directories, LLVM-CUDA builds, and LTO-IR or
fatbin link inputs cause saving to fail before publishing the artifact. The
error lists all affected modules and their reasons. If the source was missing
when the module loaded or changed afterwards, restore source known to match the
binary or force a rebuild of the binary and generated source together, then
reload the module and capture again. Reloading alone can reuse the cached
binary and does not verify that it matches the source. Hashed AOT modules are
supported when their generated source is present and unchanged. File identity
checks detect changes on a best-effort basis; they do not prove which source
produced the binary. Link-input detection is similarly
best-effort because it inspects only the generated source. Guest hardware,
driver, and compiler compatibility are checked when loading; successful saving
does not guarantee that every guest can replay the graph.

Saving stages the graph and its companion files before replacing the
destination. Failed exports or serialization leave an existing artifact
intact. If publication fails, Warp restores the previous companion directory.

For a graph with recorded kernels, the ``.wrp`` file and its companion
``_modules`` directory are one artifact. Keep their relative names and
distribute or move them together; the graph cannot be loaded from either part
alone.

.. warning::

    Load only ``.wrp`` files and companion module directories from trusted
    sources. The experimental loader is not hardened for untrusted artifacts,
    and loading a graph also loads its compiled kernel binaries into the
    process.

The ``inputs`` and ``outputs`` arguments associate human-readable names with
memory regions of the captured arrays. Those names are used at load time to
update inputs and read outputs from the loaded graph (see below). The same array
may appear in both ``inputs`` and ``outputs`` (e.g. for in-place operations).
Both names will refer to the same memory region.

A binding names the array's entire base allocation, not a view or slice offset.
:meth:`Graph.set_param() <warp.Graph.set_param>` and
:meth:`Graph.get_param() <warp.Graph.get_param>` require an array on the graph's
device whose byte capacity exactly matches the serialized region size. The
binding does not enforce the original dtype or shape, so the caller remains
responsible for using compatible data. :attr:`Graph.params <warp.Graph.params>`
exposes the required size of every binding.

Loading and replaying
^^^^^^^^^^^^^^^^^^^^^

:func:`wp.capture_load() <warp.capture_load>` reads a ``.wrp`` file back into a
:class:`Graph` object that can be launched with
:func:`wp.capture_launch() <warp.capture_launch>`. Inputs are updated by copying
data into named memory regions with ``set_param``; outputs are read back with
``get_param``:

.. code:: python

    import warp as wp

    graph = wp.capture_load("simulation", device="cuda")

    new_positions = ...   # produce or load an updated input array
    output_array = wp.empty(N, dtype=wp.vec3, device="cuda")

    graph.set_param("positions", new_positions)
    wp.capture_launch(graph)
    graph.get_param("results", output_array)

For a loaded CUDA graph, the first
:func:`wp.capture_launch() <warp.capture_launch>` lazily reconstructs and
instantiates the CUDA graph. Later launches reuse that executable.

Only loaded graphs expose parameter bindings;
:attr:`Graph.is_loaded <warp.Graph.is_loaded>` distinguishes them from live
graphs returned by :func:`wp.capture_end() <warp.capture_end>`.
:meth:`Graph.get_param_ptr() <warp.Graph.get_param_ptr>` returns the graph-owned
address of a binding (a host address for CPU graphs or a device address for CUDA
graphs), which remains valid only until the graph is destroyed.

A ``.wrp`` file captured on a CUDA device must be loaded on a CUDA device; a
file captured on a CPU device must be loaded on a CPU device. The loader first
tries each packaged PTX or CUBIN. If the CUDA driver rejects it, Warp checks for
a compatible compiled entry in the companion ``_modules`` directory and then,
when reproducible source was retained, compiles that source for the guest GPU
with NVRTC. Successfully compiled output is cached in ``_modules`` under a
content-addressed ``apic_guest_*`` name. A read-only directory still works, but
the source is compiled again on the next load.

Source fallback requires the exact Warp version that wrote the artifact.
It is available only when the graph was saved with ``source_fallback=True``.
Graphs saved with the default ``source_fallback=False`` require compatible
compiled binaries. If no usable binary is available, ``capture_load()`` reports
the binary-load failure. For opted-in saves, it also reports why source fallback
is unavailable or failed.

Loading from bytes
^^^^^^^^^^^^^^^^^^

:func:`wp.capture_load_from_bytes() <warp.capture_load_from_bytes>` loads a
saved graph from memory instead of files. It suits applications that store a
capture inside another artifact, such as a model file. Pass the contents of the
``.wrp`` file and a mapping from each file in the companion ``_modules``
directory to its contents:

.. code:: python

    import os

    import warp as wp

    with open("simulation.wrp", "rb") as f:
        wrp_data = f.read()

    modules = {}
    for filename in os.listdir("simulation_modules"):
        with open(os.path.join("simulation_modules", filename), "rb") as f:
            modules[filename] = f.read()

    graph = wp.capture_load_from_bytes(wrp_data, modules, device="cuda")

The returned graph behaves the same as one returned by
:func:`wp.capture_load() <warp.capture_load>`. Module names are the filenames
:func:`wp.capture_save() <warp.capture_save>` wrote, without a directory
prefix. Entries the graph doesn't use are ignored. Warp copies everything it
needs while loading, so the buffers can be released once the call returns.

Loading from bytes requires compatible packaged binaries. Generated-source
recompilation and persistent guest-cache lookup use the file-based loader.

Standalone C++ replay
^^^^^^^^^^^^^^^^^^^^^

The same ``.wrp`` file can be loaded and launched from a C++ program with no
Python runtime. The Warp native library exposes a small C API for this purpose,
declared in `warp/native/apic.h <https://github.com/NVIDIA/warp/blob/main/warp/native/apic.h>`_. The core entry points are:

.. code:: c

    // Load a .wrp file. device_type: 0 = CUDA, 1 = CPU.
    // For CUDA, context is a CUcontext; for CPU it is ignored (pass NULL).
    APICGraph* wp_apic_load_graph(void* context, const char* path, int device_type);

    // Load from memory: the .wrp contents plus the modules for a CUDA graph.
    // Each APICModuleBytes entry holds a module's recorded filename
    // (const char* filename) and its contents (const void* data, size_t size).
    // Buffers must be host memory that is not modified during the call.
    // For a CPU graph the module list is not used: load each object with
    // wp_load_obj_from_bytes() instead (see below).
    APICGraph* wp_apic_load_graph_from_bytes(void* context, const void* data, size_t size,
                                             const APICModuleBytes* modules,
                                             uint32_t num_modules, int device_type);

    // Also permit CUDA source fallback using headers from the linked Warp.
    APICGraph* wp_apic_load_graph_ex(void* context, const char* path,
                                     int device_type, const char* warp_include_dir);

    // Update or read named parameter regions on the loaded graph.
    bool wp_apic_set_param(APICGraph* graph, const char* name,
                           const void* data, size_t size);
    bool wp_apic_get_param(APICGraph* graph, const char* name,
                           void* data, size_t size);

    // CUDA replay: get the CUDA graph executable (built lazily on first call)
    // and launch it via cudaGraphLaunch().
    void* wp_apic_get_cuda_graph_exec(APICGraph* graph);

    // CPU replay: walk the recorded operation stream and execute it directly.
    bool wp_apic_cpu_replay_graph(APICGraph* graph);

    // Release the loaded graph and its associated allocations.
    void wp_apic_destroy_graph(APICGraph* graph);

For native library headers, build-system setup, platform-specific linking,
deployment, and version compatibility, see :ref:`native_library_linking`.

``wp_apic_load_graph()`` preserves the original binary-only standalone behavior
and is used by the CUDA example below. It can load a compatible packaged module
or an existing guest-cache entry, but it cannot compile retained source. To opt
in to source fallback for cross-system CUDA replay, call
``wp_apic_load_graph_ex()`` and pass the path to the ``warp/native`` headers
from the same Warp installation as the linked native library.

Two reference C++ examples ship with Warp under ``warp/examples/cpp/``. Both
implement the same interactive 2-D wave simulation visualized with GLFW/OpenGL,
and both take their captured ``.wrp`` file from a Python ``capture_wave.py``
script that writes ``generated/wave_sim.wrp`` plus a ``generated/wave_sim_modules/``
directory of compiled kernels.

CUDA replay (``02_apic_visualization``)
"""""""""""""""""""""""""""""""""""""""

Source: `warp/examples/cpp/02_apic_visualization <https://github.com/NVIDIA/warp/tree/main/warp/examples/cpp/02_apic_visualization>`_

This example records and saves a full simulation frame (one displacement kernel
followed by 16 wave-equation integration substeps) as an APIC operation stream.
The C++ loader uses that representation to reconstruct a CUDA graph, then
launches the entire frame with one ``cudaGraphLaunch()`` per rendered frame:

.. code:: cpp

    #include "aot.h"   // pulls in <cuda.h> and <cuda_runtime.h>
    #include "warp.h"  // Warp C API
    #include "apic.h"  // APIC graph loading and execution

    APICGraph* graph = wp_apic_load_graph(context, "generated/wave_sim", 0);

    // Build the executable on first call.
    cudaGraphExec_t exec = (cudaGraphExec_t)wp_apic_get_cuda_graph_exec(graph);

    while (!glfwWindowShouldClose(window))
    {
        // Update inputs each frame (mouse, double-buffered height fields).
        cudaMemcpyAsync(d_mouse_pos, mouse_grid, 2 * sizeof(float),
                        cudaMemcpyHostToDevice, stream);
        wp_apic_set_param(graph, "heights",      d_heights[cur],     heights_size);
        wp_apic_set_param(graph, "heights_prev", d_heights[1 - cur], heights_size);
        wp_apic_set_param(graph, "mouse_pos",    d_mouse_pos,        2 * sizeof(float));

        cudaGraphLaunch(exec, stream);
        cudaStreamSynchronize(stream);  // Must sync before reading results

        wp_apic_get_param(graph, "heights_out",      d_heights[1 - cur], heights_size);
        wp_apic_get_param(graph, "heights_prev_out", d_heights[cur],     heights_size);

        // ... render with OpenGL ...
    }

    wp_apic_destroy_graph(graph);

The C++ side links against the Warp native library plus the CUDA Driver API
(``cuda``) and Runtime API (``cudart``). It does not need to know how many
kernels the graph contains or what their parameter signatures look like. That
is all encoded in the ``.wrp`` file and the bundled module binaries.

CPU replay (``03_apic_visualization_cpu``)
""""""""""""""""""""""""""""""""""""""""""

Source: `warp/examples/cpp/03_apic_visualization_cpu <https://github.com/NVIDIA/warp/tree/main/warp/examples/cpp/03_apic_visualization_cpu>`_

This example mirrors ``02_apic_visualization`` but captures and replays on the
CPU device. ``main.cpp`` does not link against CUDA at all. Replay goes through
``wp_apic_cpu_replay_graph()`` and walks the recorded operation stream directly:

.. code:: cpp

    #include "apic.h"  // APIC graph loading and execution
    #include "warp.h"  // Warp C API

    APICGraph* graph = wp_apic_load_graph(nullptr, "generated/wave_sim", 1);

    // ... resolve CPU kernel function pointers (see below) ...

    while (!glfwWindowShouldClose(window))
    {
        wp_apic_set_param(graph, "heights",      h_heights[cur],     heights_size);
        wp_apic_set_param(graph, "heights_prev", h_heights[1 - cur], heights_size);
        wp_apic_set_param(graph, "mouse_pos",    h_mouse_pos,        2 * sizeof(float));

        wp_apic_cpu_replay_graph(graph);

        wp_apic_get_param(graph, "heights_out",      h_heights[1 - cur], heights_size);
        wp_apic_get_param(graph, "heights_prev_out", h_heights[cur],     heights_size);

        // ... render with OpenGL ...
    }

    wp_apic_destroy_graph(graph);

CPU graph replay needs function pointers for each recorded kernel. These are
resolved from the ``.o`` files in the companion ``_modules/`` directory. The
CPU example links against ``warp-clang`` at build time, loads each object with
``wp_load_obj()``, resolves its functions with ``wp_lookup()``, and registers
each pointer with the loaded graph via
``wp_apic_register_loaded_cpu_kernel()``. When the object files are in memory,
``wp_load_obj_from_bytes()`` loads one from a buffer instead of a path.

Before the first call to ``wp_load_obj()`` or ``wp_load_obj_from_bytes()``, a
standalone native consumer must pass the core runtime table returned by
``wp_cpu_block_runtime_get_api()`` to ``wp_llvm_set_cpu_block_runtime()``. This
lets JIT-loaded kernels resolve the cooperative CPU block entry points
implemented by the core Warp library. Warp's Python runtime performs the same
binding during initialization.

The example walks every kernel returned by ``wp_apic_get_num_kernels()`` and
does this resolution once at startup. Kernel metadata includes both the kernel
key and module hash so same-key kernels from distinct ``module="unique"``
modules resolve to the correct object file and function pointer. The C API
surface for this lookup is:

.. code:: c

    int         wp_apic_get_num_kernels(APICGraph* graph);
    const char* wp_apic_get_kernel_key(APICGraph* graph, int index);
    const char* wp_apic_get_kernel_module_hash(APICGraph* graph, int index);
    const char* wp_apic_get_kernel_module_binary_filename(APICGraph* graph, int index);
    const char* wp_apic_get_kernel_forward_name(APICGraph* graph, int index);
    const char* wp_apic_get_kernel_backward_name(APICGraph* graph, int index);
    void        wp_apic_register_loaded_cpu_kernel(APICGraph* graph, const char* key,
                                                   const char* module_hash,
                                                   void* forward_fn, void* backward_fn);

Loading a CPU ``.wrp`` graph uses the pure-C++ APIC loader in the Warp native
library and does not require a CUDA-enabled build. CPU replay
(``wp_apic_cpu_replay_graph``) still requires the warp-clang backend and the
compiled kernel objects. These can come from the companion ``_modules``
directory, from the module buffers passed to
:func:`wp.capture_load_from_bytes() <warp.capture_load_from_bytes>`, or, in a
native program, from buffers loaded with ``wp_load_obj_from_bytes()``. Loading
a CUDA ``.wrp`` graph requires a CUDA-enabled build.

Building and running
""""""""""""""""""""

Both examples ship with a ``Makefile`` (Unix/Linux) and a ``CMakeLists.txt``
(cross-platform). The typical workflow is:

.. code:: bash

    cd warp/examples/cpp/02_apic_visualization     # or 03_apic_visualization_cpu

    # 1. Capture the graph (requires Warp + Python)
    uv run capture_wave.py

    # 2. Build the C++ viewer
    cmake -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --config Release

    # 3. Run
    # Ninja / Unix Makefiles
    ./build/02_apic_visualization                  # or 03_apic_visualization_cpu

    # Visual Studio (Windows)
    .\build\Release\02_apic_visualization.exe      # or 03_apic_visualization_cpu.exe

Each example directory contains a ``README.md`` with full prerequisites, build
options, controls, and platform-specific notes.

Current limitations of API Capture:

- Only :class:`wp.Mesh <warp.Mesh>` object handles are serialized.
  Mesh triangle adjacency is saved and restored when present, so queries using
  :func:`wp.geometry.mesh_query_point_sign_normal_with_topology() <warp.geometry.mesh_query_point_sign_normal_with_topology>`
  can replay after loading. Refits and assignments to mesh points or velocities
  inside the captured graph cannot be saved on either CPU or CUDA.
  Serialization of :class:`wp.Volume <warp.Volume>`, :class:`wp.Bvh <warp.Bvh>`, and
  :class:`wp.HashGrid <warp.HashGrid>` resources is not yet supported.
  Passing a nonzero ID for one of these resources as a scalar ``wp.handle`` argument
  or a ``wp.handle`` struct field makes :func:`wp.capture_save() <warp.capture_save>`
  attempt to register it as a mesh and raise :class:`RuntimeError`.
  Non-mesh IDs in arrays with ``dtype=wp.handle``, including views created with
  ``.view(wp.handle)``, are not rejected by :func:`wp.capture_save() <warp.capture_save>`.
  The referenced resources are not serialized, and their IDs are not remapped.
  A successful save does not imply that loading or replaying the graph will work.
- A mesh ID is remapped to the reloaded mesh only when its type is
  :class:`wp.handle <warp.handle>`:
  a ``wp.handle`` kernel parameter or struct field,
  or an element of an array whose dtype is ``wp.handle`` or a struct with ``wp.handle`` fields
  (see :ref:`object_handle_arrays` for creating handle arrays and views).
  Object IDs passed as ``wp.uint64`` are saved as plain integers, are not remapped,
  and are not valid when the graph is loaded in another process.
- Mesh IDs written into an array by :meth:`array.fill_() <warp.array.fill_>` during a capture
  are not remapped when the graph is loaded.
  Write them with a kernel that takes the mesh as a ``wp.handle`` argument instead.
- Kernel arguments of type ``wp.fabricarray`` or ``wp.indexedfabricarray``
  cannot yet be recorded by APIC. ``wp.fixedarray`` is a compiler-only stack
  array type and cannot be passed as a host kernel argument.
- ``HashGrid.build()`` is supported by live CPU graphs captured with
  ``apic=False``. It is not supported by saveable captures because ``HashGrid``
  resources and their process-local IDs cannot yet be serialized. Calling
  ``HashGrid.build()`` with ``apic=True`` raises :class:`NotImplementedError`.
  Pre-reserving is optional for CPU replay but avoids allocation on the first
  launch. If used, call ``HashGrid.reserve()`` before capture; reserve calls
  inside CPU capture are rejected.
- Copies between strided or indexed CPU arrays (:func:`wp.copy() <warp.copy>` and
  :meth:`array.assign() <warp.array.assign>`) are supported by live CPU graphs captured with
  ``apic=False``. Saveable captures cannot save them yet, so these copies raise
  :class:`NotImplementedError` in CPU captures with ``apic=True``.
- A CUBIN companion is specific to its compiled CUDA architecture, and PTX is
  not an unconditional cross-architecture guarantee. CUDA APIC loading can
  recover by compiling generated source packaged with
  ``capture_save(source_fallback=True)`` for the guest GPU. This save option
  rejects modules using caller-provided CUDA include directories, LLVM-CUDA
  builds, ``strip_hash=True``, or LTO-IR and fatbin link inputs (detected from
  the generated source), and modules whose generated source is missing or
  changed after the module loaded. Default binary-only saving remains
  available for these modules. One APIC graph cannot span multiple GPUs.
- Loading CPU ``.wrp`` graphs requires the warp-clang backend and compatible
  CPU kernel object files, either in the companion ``_modules`` directory or
  passed to :func:`wp.capture_load_from_bytes() <warp.capture_load_from_bytes>`.
  Those ``.o`` files are tied to their platform, architecture, compiler ABI,
  and Warp runtime. CPU loading does not require a CUDA-enabled Warp native
  library; loading CUDA ``.wrp`` graphs does.
- Both CPU and CUDA ``.wrp`` graph replay support APIC-recorded
  :func:`wp.capture_if() <warp.capture_if>` and
  :func:`wp.capture_while() <warp.capture_while>` conditionals and loops. Stream
  events and texture array copies are not recorded.


Spatial Computing Primitives
----------------------------

Spatial computing primitives provide efficient data structures for spatial queries and geometric operations.
These include hash grids for particle neighbor searches, bounding volume hierarchies (BVHs) for ray tracing and
collision detection, and mesh types.
These ready-to-use implementations save significant development time compared to building spatial data structures from
scratch, while providing high-performance on the GPU.

.. caution::
    **Object Lifetime Management**: Spatial computing primitives
    (e.g. :class:`wp.HashGrid <warp.HashGrid>`, :class:`wp.Bvh <warp.Bvh>`, etc.) must remain in scope.
    These acceleration data structures are identified by their ``id`` attribute when passed to kernels, 
    but if the Python object is garbage collected, the memory allocated for the primitive may be
    freed, causing crashes and undefined behavior.

    See the :ref:`Object Lifetime Pitfall<object lifetime pitfall>` section below for more information.

.. _object_handle_arrays:

Object Handles
##############

Pass a spatial computing object's ``id`` to kernels as :class:`wp.handle <warp.handle>`.
Use this type for scalar parameters, struct fields, and array elements.
The example below passes an array of Mesh IDs:

.. testcode:: object_handle_arrays

    import warp as wp

    @wp.kernel
    def mesh_points(mesh_ids: wp.array[wp.handle], points: wp.array[wp.vec3]):
        i = wp.tid()
        points[i] = wp.mesh_get_point(mesh_ids[i], 0)


    # Keep the Mesh objects alive while their IDs are used.
    meshes = [
        wp.Mesh(
            points=wp.array([[1, 2, 3], [2, 2, 3], [1, 3, 3]], dtype=wp.vec3, device="cpu"),
            indices=wp.array([0, 1, 2], dtype=int, device="cpu"),
        )
    ]
    mesh_ids = wp.array([mesh.id for mesh in meshes], dtype=wp.handle, device="cpu")
    points = wp.empty(len(meshes), dtype=wp.vec3, device="cpu")
    wp.launch(mesh_points, dim=len(meshes), inputs=[mesh_ids], outputs=[points], device="cpu")
    print(points.numpy().tolist())

.. testoutput:: object_handle_arrays

    [[1.0, 2.0, 3.0]]

Both the array's ``dtype=wp.handle`` and the kernel's ``wp.array[wp.handle]`` annotation matter.
Changing a kernel annotation does not change an existing array's dtype.
For an existing array of 64-bit integer IDs, ``mesh_ids = integer_ids.view(wp.handle)``
creates a zero-copy view with the handle dtype.
See :ref:`object_handle_interop` for external arrays.

Existing ``wp.uint64`` object IDs continue to work without warnings outside APIC,
including ordinary CUDA graph capture and replay.

A ``wp.handle`` does not keep the referenced object alive (see :ref:`object lifetime pitfall`).
See :ref:`apic_save_load` for resource serialization requirements and limitations.

.. note::

    :func:`wp.tile_load() <warp.tile_load>` and :func:`wp.tile_store() <warp.tile_store>`
    do not yet support arrays with ``dtype=wp.handle``.
    Handle arrays work with ordinary kernel array indexing, as shown above.

Meshes
######

Warp provides a :class:`wp.Mesh <warp.Mesh>` class to manage triangle mesh data. To create a mesh, users provide points, indices, and optionally a velocity array::

    mesh = wp.Mesh(points, indices, velocities)

.. note::
    Mesh objects maintain references to their input geometry buffers. All buffers should live on the same device.

Meshes can be passed to kernels using their ``id`` attribute, which uniquely identifies the mesh.
Annotate the kernel parameter as :class:`wp.handle <warp.handle>`.
Once inside a kernel, you can perform geometric queries against the mesh such as ray-casts or closest-point lookups.
For example, the result object returned by :func:`wp.mesh_query_point() <warp._src.lang.mesh_query_point>` stores the
hit face and barycentric coordinates, which can be passed to
:func:`wp.mesh_eval_position() <warp._src.lang.mesh_eval_position>`:

.. testcode::
    :skipif: wp.get_cuda_device_count() == 0

    points = wp.array(
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
        dtype=wp.vec3,
        device="cuda:0",
    )
    indices = wp.array([0, 1, 2], dtype=int, device="cuda:0")
    mesh = wp.Mesh(points=points, indices=indices)
    query_points = wp.array([(0.25, 0.25, 0.5)], dtype=wp.vec3, device="cuda:0")
    closest = wp.empty_like(query_points)

    @wp.kernel
    def closest_point_example(mesh: wp.handle, query_points: wp.array[wp.vec3], closest: wp.array[wp.vec3]):
        tid = wp.tid()
        query = wp.mesh_query_point(mesh, query_points[tid], max_dist=10.0)
        if query.result:
            closest[tid] = wp.mesh_eval_position(mesh, query.face, query.u, query.v)

    wp.launch(
        closest_point_example,
        dim=query_points.shape,
        inputs=[mesh.id, query_points],
        outputs=[closest],
        device="cuda:0",
    )
    print(np.round(closest.numpy(), 3))

.. testoutput::
    :skipif: wp.get_cuda_device_count() == 0

    [[0.25 0.25 0.  ]]

For indexed manifold meshes, enable topology-based pseudonormal signing when
constructing the mesh. The closest-point query then gathers only the faces
incident to its selected face, edge, or vertex, without a geometric epsilon.
Normals and corner angles are computed at query time.

Triangles that meet at a vertex must use the same vertex index. A mesh whose
triangles each have their own copies of their vertices (a triangle soup) has no
shared edges, and the query returns incorrect signs for it without a diagnostic.
Weld coincident vertices before constructing such a mesh. Inside/outside signs
also require a closed, nonintersecting surface whose faces are consistently
wound counterclockwise when seen from outside. A mesh wound the other way gives
the opposite signs.

Sliver triangles can still produce incorrect signs: floating-point cancellation
in the single-precision closest-feature calculation can select the wrong feature,
even on an otherwise valid closed mesh. Topology-based accumulation does not
remove this numerical limitation.

.. testcode::

    topology_points = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=wp.vec3)
    topology_indices = wp.array([0, 2, 1, 0, 3, 2, 0, 1, 3, 1, 2, 3], dtype=wp.int32)
    topology_mesh = wp.Mesh(topology_points, topology_indices, support_sign_normal_with_topology=True)
    topology_signs = wp.zeros(1)

    @wp.kernel
    def topology_sign_example(mesh_id: wp.handle, signs: wp.array[float]):
        query = wp.geometry.mesh_query_point_sign_normal_with_topology(mesh_id, wp.vec3(0.1, 0.1, 0.1), 10.0)
        if query.result:
            signs[0] = query.sign

    wp.launch(topology_sign_example, 1, inputs=[topology_mesh.id, topology_signs])
    print(topology_signs.numpy())

.. testoutput::

    [-1.]

After changing vertex positions in place, call ``topology_mesh.refit()``. After
changing triangle indices in place, including face or corner order, call
``topology_mesh.refit(rebuild_topology=True)`` before querying:

.. testcode::

    topology_mesh.points.assign([[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 1]])
    topology_mesh.refit()
    topology_mesh.indices.assign([0, 3, 2, 0, 1, 3, 1, 2, 3, 0, 2, 1])
    topology_mesh.refit(rebuild_topology=True)
    wp.launch(topology_sign_example, 1, inputs=[topology_mesh.id, topology_signs])
    print(topology_signs.numpy())

.. testoutput::

    [-1.]

Assigning a new array to ``topology_mesh.points`` refits the mesh and keeps its
adjacency, so index edits still need ``refit(rebuild_topology=True)``. Vertex and
triangle counts must stay fixed, and ``mesh.indices`` is read-only: edit its
contents in place, or construct a new mesh to use a different index array.

A graph that queries a mesh prepared before the capture can be saved and loaded
on CPU and CUDA. A graph that records a refit can be replayed but not saved. A
graph that records an assignment to mesh points or velocities can be replayed on
CPU; on CUDA, make the assignment before the capture. The limitations listed
under :ref:`cpu_graphs` and :ref:`apic_save_load` have the details.

The sign test is also available without a mesh, in single and double precision,
as :func:`wp.geometry.pseudonormal_sign() <warp.geometry.pseudonormal_sign>`.

The result object returned by :func:`wp.mesh_query_ray() <warp._src.lang.mesh_query_ray>` exposes the hit distance,
face normal, face index, and barycentric coordinates:

.. testcode::
    :skipif: wp.get_cuda_device_count() == 0

    ray_origins = wp.array([(0.25, 0.25, 1.0)], dtype=wp.vec3, device="cuda:0")
    ray_dirs = wp.array([(0.0, 0.0, -1.0)], dtype=wp.vec3, device="cuda:0")
    hit_normals = wp.zeros_like(ray_origins)

    @wp.kernel
    def raycast_example(
        mesh: wp.handle,
        ray_origins: wp.array[wp.vec3],
        ray_dirs: wp.array[wp.vec3],
        hit_normals: wp.array[wp.vec3],
    ):
        tid = wp.tid()
        query = wp.mesh_query_ray(mesh, ray_origins[tid], ray_dirs[tid], max_t=10.0)
        if query.result:
            hit_normals[tid] = query.normal

    wp.launch(
        raycast_example,
        dim=ray_origins.shape,
        inputs=[mesh.id, ray_origins, ray_dirs],
        outputs=[hit_normals],
        device="cuda:0",
    )
    print(hit_normals.numpy())

.. testoutput::
    :skipif: wp.get_cuda_device_count() == 0

    [[0. 0. 1.]]


Users may update mesh vertex positions at runtime by modifying the points buffer,
then calling :meth:`Mesh.refit()` to update bounds in the existing BVH.
Triangle indices may also be modified in place while preserving vertex and triangle
counts. After index edits, call ``mesh.refit(rebuild_topology=True)`` to refresh
both the BVH bounds and any stored triangle adjacency. ``mesh.indices`` is
read-only; construct a new :class:`Mesh` to replace the index buffer or change
the vertex or triangle count.


Hash Grids
##########

Many particle-based simulation methods such as the Discrete Element Method (DEM), or Smoothed Particle Hydrodynamics (SPH), involve iterating over spatial neighbors to compute force interactions. Hash grids are a well-established data structure to accelerate these nearest neighbor queries, and particularly well-suited to the GPU.

To support spatial neighbor queries Warp provides a ``HashGrid`` object. ``p`` is an array of
:class:`wp.vec3 <warp.vec3>` point positions, and ``r`` is the radius to use when building the grid:

.. testcode::
    :skipif: wp.get_cuda_device_count() == 0

    p = wp.array(
        [(0.0, 0.0, 0.0), (0.4, 0.0, 0.0), (2.0, 0.0, 0.0)],
        dtype=wp.vec3,
        device="cuda:0",
    )
    r = 0.5
    grid = wp.HashGrid(dim_x=8, dim_y=8, dim_z=8, device="cuda:0")
    grid.build(points=p, radius=r)

Neighbors can then be iterated over inside the kernel code using
:func:`wp.hash_grid_query() <warp._src.lang.hash_grid_query>`:

.. testcode::
    :skipif: wp.get_cuda_device_count() == 0

    neighbor_count = wp.zeros(p.shape[0], dtype=int, device="cuda:0")

    @wp.kernel
    def count_neighbors_example(
        grid: wp.handle,
        points: wp.array[wp.vec3],
        radius: float,
        neighbor_count: wp.array[int],
    ):
        tid = wp.tid()
        point = points[tid]
        count = int(0)

        for index in wp.hash_grid_query(grid, point, radius):
            if index != tid and wp.length(points[index] - point) <= radius:
                count += 1

        neighbor_count[tid] = count

    wp.launch(
        count_neighbors_example,
        dim=p.shape,
        inputs=[grid.id, p, r],
        outputs=[neighbor_count],
        device="cuda:0",
    )
    print(neighbor_count.numpy())

.. testoutput::
    :skipif: wp.get_cuda_device_count() == 0

    [1 1 0]

Helper functions that take hash grid query objects should annotate the query argument with the matching grid coordinate
precision, for example ``wp.HashGridQuery[wp.float64]``. The unparameterized ``wp.HashGridQuery`` denotes the default
``wp.float32`` query type.

.. note::
    The ``HashGrid`` query will give back all points in *cells* that fall inside the query radius.
    When there are hash conflicts it means that some points outside of query radius will be returned, and users should
    check the distance themselves inside their kernels. The reason the query doesn't do the check itself for each
    returned point is because it's common for kernels to compute the distance themselves, so it would redundant to
    check/compute the distance twice.


Grouped Hash Grids
^^^^^^^^^^^^^^^^^^

Hash grids can also be built with point groups. Grouping is useful when a single grid stores particles from multiple
independent environments, worlds, or batches. Points from different groups may occupy identical coordinates, but grouped
queries only traverse the buckets for the requested group, avoiding cross-group candidate iteration and user-side
filtering.

Pass a contiguous ``wp.int32`` array with one group id per point to :meth:`HashGrid.build() <warp.HashGrid.build>`:

.. code:: python

    points = wp.array(
        [
            (0.0, 0.0, 0.0),
            (0.4, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.4, 0.0, 0.0),
        ],
        dtype=wp.vec3,
        device="cuda:0",
    )
    groups = wp.array([0, 0, 1, 1], dtype=wp.int32, device="cuda:0")

    grid = wp.HashGrid(dim_x=8, dim_y=8, dim_z=8, device="cuda:0")
    grid.build(points=points, radius=0.5, groups=groups)

Inside kernels, pass the desired group id directly to :func:`wp.hash_grid_query() <warp._src.lang.hash_grid_query>`:

.. code:: python

    @wp.kernel
    def count_group_neighbors(
        grid: wp.handle,
        points: wp.array[wp.vec3],
        groups: wp.array[wp.int32],
        radius: float,
        neighbor_count: wp.array[int],
    ):
        tid = wp.tid()
        point = points[tid]
        group = groups[tid]
        count = int(0)

        for index in wp.hash_grid_query(grid, point, radius, group):
            if index != tid and wp.length(points[index] - point) <= radius:
                count += 1

        neighbor_count[tid] = count

If the group argument is omitted, the query visits all groups. Unlike grouped BVH queries, grouped hash-grid queries do
not use a group-root helper such as :func:`wp.bvh_get_group_root() <warp._src.lang.bvh_get_group_root>`; the group id is
the query selector.

Group ids may be arbitrary ``int32`` values. Rebuilds read the ``groups`` array directly on the device and never copy
group data back to the host, so grouped rebuilds are asynchronous like ungrouped ones, and group assignments may
change between rebuilds, including inside replayed CUDA graphs. The grid does not keep any host-side record of the
group ids in use, so no warm-up rebuild is needed after changing them.

To record a grouped rebuild inside a CUDA graph without a prior warm-up build, reserve the grouped buffers up front
with :meth:`grid.reserve(num_points, with_groups=True) <warp.HashGrid.reserve>`.


.. _volume_sampling:

Volumes
#######

Sparse volumes are incredibly useful for representing grid data over large domains, such as signed distance fields
(SDFs) for complex objects, or velocities for large-scale fluid flow. Warp supports reading sparse volumetric grids
stored using the `NanoVDB <https://developer.nvidia.com/nanovdb>`_ standard. Users can access voxels directly
or use built-in nearest-neighbor or trilinear interpolation to sample grid data from world or index space.

Volume objects can be created directly from Warp arrays containing a NanoVDB grid, from the contents of a
standard ``.nvdb`` file using :func:`load_from_nvdb() <warp.Volume.load_from_nvdb>`,
from an uncompressed in-memory buffer using :func:`load_from_address() <warp.Volume.load_from_address>`,
or from a dense 3D NumPy array using :func:`load_from_numpy() <warp.Volume.load_from_numpy>`.

Volumes can also be created using :meth:`allocate() <warp.Volume.allocate>`,
:meth:`allocate_by_tiles() <warp.Volume.allocate_by_tiles>` or :meth:`allocate_by_voxels() <warp.Volume.allocate_by_voxels>`.
The values for a Volume object can be modified in a Warp kernel using :func:`wp.volume_store() <warp._src.lang.volume_store>`.

.. note::
    Volumes created with ``rebuildable=True`` or explicit capacity arguments reserve persistent storage and can update
    their sparse topology in place with :meth:`Volume.rebuild() <warp.Volume.rebuild>`. Allocation and rebuild of these
    volumes can be captured in CPU graphs, and in CUDA graphs when CUDA memory-pool allocation is supported and
    enabled. Exact,
    non-rebuildable volume allocation and active-topology queries such as
    :meth:`Volume.get_active_stats() <warp.Volume.get_active_stats>` require device synchronization and must occur
    outside CUDA graph capture. Unspecified capacities assume that every input point needs its own leaf, lower, and
    upper node, so they can reserve far more memory than the volume needs. Pass explicit capacities to
    :meth:`allocate_by_voxels() <warp.Volume.allocate_by_voxels>` or
    :meth:`allocate_by_tiles() <warp.Volume.allocate_by_tiles>` for large point sets.

Below we give an example of creating a Volume object from an existing NanoVDB file::

    # open NanoVDB file on disk
    file = open("mygrid.nvdb", "rb")

    # create Volume object
    volume = wp.Volume.load_from_nvdb(file, device="cpu")

.. note::
    Files written by the NanoVDB library, commonly marked by the ``.nvdb`` extension, can contain multiple grids with
    various compression methods, but a :class:`Volume` object represents a single NanoVDB grid. 
    The first grid is loaded by default, then  Warp volumes corresponding to the other grids in the file can be created
    using repeated calls to :func:`load_next_grid() <warp.Volume.load_next_grid>`.
    NanoVDB's uncompressed and zip-compressed file formats are supported out-of-the-box, blosc compressed files require
    the `blosc` Python package to be installed.

To sample the volume inside a kernel we pass a reference to it by ID, and use the built-in sampling modes::

    @wp.kernel
    def sample_grid(volume: wp.handle,
                    points: wp.array[wp.vec3],
                    samples: wp.array[float]):

        tid = wp.tid()

        # load sample point in world-space
        p = points[tid]

        # transform position to the volume's index space
        q = wp.volume_world_to_index(volume, p)

        # sample volume with trilinear interpolation
        f = wp.volume_sample(volume, q, wp.Volume.LINEAR, dtype=float)

        # write result
        samples[tid] = f

Warp also supports NanoVDB index grids, which provide a memory-efficient linearization of voxel indices that can refer 
to values in arbitrarily shaped arrays::

    @wp.kernel
    def sample_index_grid(volume: wp.handle,
                         points: wp.array[wp.vec3],
                         voxel_values: wp.array[Any]):

        tid = wp.tid()

        # load sample point in world-space
        p = points[tid]

        # transform position to the volume's index space
        q = wp.volume_world_to_index(volume, p)

        # sample volume with trilinear interpolation
        background_value = voxel_values.dtype(0.0)
        f = wp.volume_sample_index(volume, q, wp.Volume.LINEAR, voxel_values, background_value)

The coordinates of all indexable voxels can be recovered using :func:`get_voxels() <warp.Volume.get_voxels>`.
NanoVDB grids may also contain embedded *blind* data arrays; those can be accessed with the 
:func:`feature_array() <warp.Volume.feature_array>` function.


.. seealso:: :ref:`Built-Ins <builtins-volumes>` for the volume functions available in kernels.


Textures
########

.. admonition:: Experimental

    The texture API is experimental and subject to change without a formal deprecation
    cycle. See :class:`warp.Texture` for details.

Warp provides :class:`Texture1D`, :class:`Texture2D`, and :class:`Texture3D` classes for hardware-accelerated
texture sampling on CUDA devices. Textures support linear/bilinear/trilinear interpolation and various
addressing modes (wrap, clamp, mirror, border), making them ideal for efficiently sampling regularly-gridded data.

Textures can be created from NumPy arrays or Warp arrays::

    import warp as wp
    import numpy as np

    # Create a 256-element RGBA 1D texture
    data1d = np.random.rand(256, 4).astype(np.float32)
    tex1d = wp.Texture1D(data1d, filter_mode=wp.TextureFilterMode.LINEAR, device="cuda:0")

    # Create a 256x256 RGBA 2D texture
    data = np.random.rand(256, 256, 4).astype(np.float32)
    tex2d = wp.Texture2D(data, filter_mode=wp.TextureFilterMode.LINEAR, device="cuda:0")

    # Create a 64x64x64 single-channel 3D texture
    data3d = np.random.rand(64, 64, 64).astype(np.float32)
    tex3d = wp.Texture3D(data3d, filter_mode=wp.TextureFilterMode.LINEAR, device="cuda:0")

    # Explicitly allocate a texture using Warp dtypes
    tex_alloc = wp.Texture2D(width=256, height=256, num_channels=4, dtype=wp.float32, device="cuda:0")

Textures can be sampled inside kernels using the :func:`wp.texture_sample() <warp._src.lang.texture_sample>` function::

    @wp.kernel
    def sample_texture(
        tex: wp.Texture2D,
        uvs: wp.array[wp.vec2f],
        output: wp.array[float],
    ):
        tid = wp.tid()
        uv = uvs[tid]
        output[tid] = wp.texture_sample(tex, uv, dtype=float)

Supported data types include ``wp.uint8``, ``wp.uint16``, ``wp.uint32``, ``wp.int8``, ``wp.int16``,
``wp.int32``, ``wp.float16``, and ``wp.float32``. Unsigned 8- and 16-bit integer textures are
automatically normalized to the [0, 1] range when sampled; signed 8- and 16-bit integer textures are
normalized to [-1, 1]; float types are returned as-is. ``wp.uint32`` and ``wp.int32`` textures
support only closest filtering and are converted numerically to ``float32`` without normalization.
Integers outside ``[-2**24, 2**24]`` may round during this conversion.

Texture sampling is differentiable with respect to sampling coordinates wherever the sample is
locally linear, and with respect to ``lod`` for linear mip-level blending, so sampling positions
can be optimized with :class:`wp.Tape <warp.Tape>`. At boundaries where the derivative is not
unique, Warp differentiates the branch selected by the forward sample. At an unclamped integer
LOD, linear mip filtering uses the right-hand derivative. The LOD gradient is zero in the clamped
ranges. With closest spatial or mip filtering the corresponding coordinate or ``lod`` gradients
are zero. Texture data gradients are not propagated. On CUDA, ``WRAP`` and ``MIRROR`` require
normalized coordinates; with unnormalized coordinates, CUDA treats both modes as ``CLAMP`` for
the forward sample and its coordinate gradient.

Gradients use float32 arithmetic and are subject to rounding, overflow, underflow, and
cancellation. Intermediate calculations can lose small contributions or overflow even when
the mathematical final gradient is representable. CUDA filtering has limited fractional
precision and can flush subnormal samples to zero; CUDA float32 gradient-array accumulation
can also flush subnormal contributions and results to zero. With ``fast_math`` enabled,
subnormal inputs can also be flushed before the gradient calculation.

.. seealso:: :ref:`Reference <builtins-textures>` for the texture sampling functions available in kernels.


Bounding Volume Hierarchies (BVH)
#################################

The :class:`wp.Bvh <warp.Bvh>` class can be used to create a BVH for a group of bounding volumes. This object can then be traversed
to determine which parts are intersected by a ray using :func:`wp.bvh_query_ray <warp._src.lang.bvh_query_ray>` and which parts overlap
with a certain bounding volume using :func:`wp.bvh_query_aabb() <warp._src.lang.bvh_query_aabb>`.

The following snippet demonstrates how to create a :class:`wp.Bvh <warp.Bvh>` object from 100 random bounding volumes:

.. code:: python

    rng = np.random.default_rng(123)

    num_bounds = 100
    lowers = rng.random(size=(num_bounds, 3)) * 5.0
    uppers = lowers + rng.random(size=(num_bounds, 3)) * 5.0

    device_lowers = wp.array(lowers, dtype=wp.vec3, device="cuda:0")
    device_uppers = wp.array(uppers, dtype=wp.vec3, device="cuda:0")

    bvh = wp.Bvh(device_lowers, device_uppers)


Example: BVH Ray Traversal
^^^^^^^^^^^^^^^^^^^^^^^^^^

An example of performing a ray traversal on the data structure is as follows:

.. code:: python

    @wp.kernel
    def bvh_query_ray(
        bvh_id: wp.handle,
        start: wp.vec3,
        dir: wp.vec3,
        bounds_intersected: wp.array[bool],
    ):
        query = wp.bvh_query_ray(bvh_id, start, dir)
        bounds_nr = wp.int32(0)

        while wp.bvh_query_next(query, bounds_nr):
            # The ray intersects the volume with index bounds_nr
            bounds_intersected[bounds_nr] = True


    bounds_intersected = wp.zeros(shape=(num_bounds), dtype=wp.bool, device="cuda:0")
    query_start = wp.vec3(0.0, 0.0, 0.0)
    query_dir = wp.normalize(wp.vec3(1.0, 1.0, 1.0))

    wp.launch(
        kernel=bvh_query_ray,
        dim=1,
        inputs=[bvh.id, query_start, query_dir, bounds_intersected],
        device="cuda:0",
    )

The Warp kernel ``bvh_query_ray`` is launched with a single thread, provided the unique :class:`wp.handle <warp.handle>`
identifier of the :class:`wp.Bvh <warp.Bvh>` object, parameters describing the ray, and an array to store the results.
In ``bvh_query_ray``, :func:`wp.bvh_query_ray() <warp._src.lang.bvh_query_ray>` is called once to obtain an object that is stored in the
variable ``query``. An integer is also allocated as ``bounds_nr`` to store the volume index of the traversal.
A while statement is used for the actual traversal using :func:`wp.bvh_query_next() <warp._src.lang.bvh_query_next>`,
which returns ``True`` as long as there are intersecting bounds.

Example: BVH Volume Traversal
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Similar to the ray-traversal example, we can perform volume traversal to find the volumes that are overlapping with
a specified bounding box.

.. code:: python

    @wp.kernel
    def bvh_query_aabb(
        bvh_id: wp.handle,
        lower: wp.vec3,
        upper: wp.vec3,
        bounds_intersected: wp.array[bool],
    ):
        query = wp.bvh_query_aabb(bvh_id, lower, upper)
        bounds_nr = wp.int32(0)

        while wp.bvh_query_next(query, bounds_nr):
            # The volume with index bounds_nr overlaps with
            # the (lower,upper) bounding box
            bounds_intersected[bounds_nr] = True


    bounds_intersected = wp.zeros(shape=(num_bounds), dtype=wp.bool, device="cuda:0")
    query_lower = wp.vec3(4.0, 4.0, 4.0)
    query_upper = wp.vec3(6.0, 6.0, 6.0)

    wp.launch(
        kernel=bvh_query_aabb,
        dim=1,
        inputs=[bvh.id, query_lower, query_upper, bounds_intersected],
        device="cuda:0",
    )

The kernel is nearly identical to the ray-traversal example, except we obtain ``query`` using
:func:`wp.bvh_query_aabb() <warp._src.lang.bvh_query_aabb>`.

.. _object lifetime pitfall:

Object Lifetime Pitfall
#######################

When working with spatial computing primitives like :class:`wp.HashGrid <warp.HashGrid>` and :class:`wp.Bvh <warp.Bvh>`,
it's crucial to understand how Python's garbage collection interacts with these objects.
The following example shows a common mistake and how to avoid it.

**Common Pitfall**: Creating objects in loops and only storing their IDs

.. code-block:: python
    
    # WRONG - objects may be garbage collected
    hash_grids = []
    for i in range(10):
        grid = wp.HashGrid(dim_x=128, dim_y=128, dim_z=128)
        grid.build(points=particle_positions[i], radius=search_radius)
        hash_grids.append(grid.id)  # Only storing the ID
    
    # RIGHT - maintain references to the objects
    hash_grid_objects = []
    for i in range(10):
        grid = wp.HashGrid(dim_x=128, dim_y=128, dim_z=128)
        grid.build(points=particle_positions[i], radius=search_radius)
        hash_grid_objects.append(grid)  # Keep the object alive
    
    # Create Warp array for kernel execution when needed
    grid_ids_array = wp.array([x.id for x in hash_grid_objects], dtype=wp.handle, device="cuda")
    
    wp.launch(my_kernel, dim=10, inputs=[grid_ids_array])

**Why This Happens**: When you only store the ``id`` attribute (an object reference represented by :class:`wp.handle <warp.handle>`),
Python's garbage collector may free the original object if no other references exist. This leads to 
undefined behavior when the kernel tries to access the freed memory.

**Common Problematic Scenarios**:

1. **Creating objects in loops** and only storing their IDs
2. **Creating objects in functions** and returning only the ID  
3. **Creating objects as temporary variables** that get overwritten

**Graph capture**: When a graph captures a :class:`wp.HashGrid <warp.HashGrid>`, :class:`wp.Mesh <warp.Mesh>`,
or :class:`wp.Volume <warp.Volume>` ID, the caller must keep that object alive until every graph
that captures its ID is destroyed.
This caller-ownership contract is the same for live CPU and CUDA graphs.

The graph itself keeps alive the arrays that these operations record:

- The inputs of ``HashGrid.build()``, including normalized views and their backing allocations.
- The arrays assigned to :attr:`Mesh.points <warp.Mesh.points>` or
  :attr:`Mesh.velocities <warp.Mesh.velocities>`, and the arrays they replace.
- The arrays passed to :meth:`Volume.rebuild() <warp.Volume.rebuild>`,
  :meth:`Volume.get_tiles() <warp.Volume.get_tiles>`, or :meth:`Volume.get_voxels() <warp.Volume.get_voxels>`.

Isosurface Extraction
---------------------

An isosurface is the surface where a 3-D scalar field equals a given threshold,
such as the zero level of a signed distance field. Warp provides several methods
to extract a mesh approximating it.

For dense fields, Warp provides :class:`wp.geometry.IsoSurfaceMarchingCubes
<warp.geometry.IsoSurfaceMarchingCubes>` and :class:`wp.geometry.IsoSurfaceNets
<warp.geometry.IsoSurfaceNets>`, which implement the common
:class:`wp.geometry.IsoSurfaceBase <warp.geometry.IsoSurfaceBase>` interface.
They share the same domain-bounds semantics, face winding, and flat
:class:`wp.int32 <warp.int32>` index arrays. Switching between them only
requires changing the class being instantiated.

Choosing an Extractor
#####################

.. list-table::
    :header-rows: 1
    :widths: 16 20 12 26 26

    * - Method
      - Input
      - Faces
      - Strengths
      - Trade-offs
    * - `Marching Cubes`_
      - Dense 3-D array
      - Triangles
      - Places vertices at interpolated surface crossings on grid edges.
        Meshes up to the edge of the grid.
      - Can produce thin, sliver triangles where the surface passes close to
        grid nodes.
    * - `Sparse Marching Cubes`_
      - Function sampled only near the surface, or near-surface cells and
        their sampled corner values
      - Triangles
      - Avoids sampling the whole grid, which makes high resolutions affordable.
        Produces the same mesh as Marching Cubes.
      - Needs a function with a known Lipschitz bound, or precomputed
        near-surface cells and their sampled corner values.
    * - `Surface Nets`_
      - Dense 3-D array
      - Triangles or quads
      - Typically produces more regular faces and fewer sliver triangles.
      - Averages edge crossings within each cell, which can move vertices away
        from the isosurface and smooth features. The mesh may stop slightly
        before the edge of the grid.

All of these methods support reverse-mode automatic differentiation from the
field values to the vertex positions. None of them closes off the mesh where the
surface leaves the grid.

To compare the dense extractors on the same scene, run
:github:`warp/examples/geometry/example_isosurface.py` with ``<method>`` set to
``marching_cubes`` or ``surface_nets``:

.. code-block:: shell

    python -m warp.examples.geometry.example_isosurface --method <method>

Methods that produce quads, as listed in the table above, also accept
``--topology quad``.

Marching Cubes
##############

The :class:`wp.geometry.IsoSurfaceMarchingCubes
<warp.geometry.IsoSurfaceMarchingCubes>` class can be used to extract a 2-D mesh
approximating an isosurface of a 3-D scalar field. Each vertex lies on a grid
edge, at the point where the surface crosses it. The resulting triangle mesh
can be saved to a USD file using the :class:`warp.render.UsdRenderer`.

.. deprecated:: 1.18

    ``wp.MarchingCubes`` is a deprecated alias of
    :class:`wp.geometry.IsoSurfaceMarchingCubes
    <warp.geometry.IsoSurfaceMarchingCubes>` and will be removed in a future
    version of Warp. It is resolved lazily, so the two names refer to the same
    class and accessing it emits a warning.

    The legacy ``domain_bounds_lower_corner`` and
    ``domain_bounds_upper_corner`` constructor arguments and attributes remain
    available as deprecated aliases of ``lower`` and ``upper``, respectively.

.. testcode::
    :skipif: wp.get_cuda_device_count() == 0

    import warp.geometry

    @wp.kernel
    def make_sphere_sdf(field: wp.array3d[float], center: wp.vec3, radius: float):
        i, j, k = wp.tid()
        p = wp.vec3(float(i), float(j), float(k))
        field[i, j, k] = wp.length(p - center) - radius

    dim = 16
    field = wp.zeros((dim, dim, dim), dtype=float, device="cuda:0")
    wp.launch(make_sphere_sdf, dim=field.shape, inputs=[field, wp.vec3(8.0, 8.0, 8.0), 4.0], device="cuda:0")
    mc = wp.geometry.IsoSurfaceMarchingCubes(nx=dim, ny=dim, nz=dim)
    mc.surface(field, threshold=0.0)
    print(mc.verts.shape[0] > 0)
    print(mc.indices.shape[0] % 3 == 0)

.. testoutput::
    :skipif: wp.get_cuda_device_count() == 0

    True
    True

The resulting mesh is stored in ``mc.verts`` as a :class:`wp.array <warp.array>` of
:class:`wp.vec3 <warp.vec3>` vertices and in ``mc.indices`` as a flat :class:`wp.int32 <warp.int32>` index array.

See :github:`warp/examples/geometry/example_isosurface.py` for a complete usage example.

Sparse Marching Cubes
#####################

If we have access to a scalar field as a samplable function, we can extract its
isosurface without densely sampling an entire volumetric grid. Let us assume
that the function has a known Lipschitz bound (e.g., a signed distance
function has a Lipschitz constant of 1 because
:math:`|f(x) - f(y)| \le |x - y|`).

:func:`wp.geometry.sparse_marching_cubes
<warp.geometry.sparse_marching_cubes>` extracts the
isosurface by efficiently identifying cells near the requested level set using
an octree and then running marching cubes only on those cells.

.. figure:: ../img/examples/geometry_sparse_marching_cubes.gif
    :align: center
    :width: 60%

    A signed distance field to the Stanford bunny, re-meshed as the octree
    depth increases. Only the sparse cells near the surface (blue) are
    instantiated.

The *implied* grid is specified the same way as
:meth:`warp.geometry.IsoSurfaceMarchingCubes.extract`: ``nx, ny, nz`` grid
nodes over a (possibly anisotropic) domain box. Calling this function and
``extract`` with the same grid and bounds produces the same triangulation and
vertex positions, to floating-point tolerance -- only the near-surface cells
are instantiated here.

The provided function ``field`` must be batched callable, ``evaluate(points:
wp.array[wp.vec3]) -> wp.array[wp.float32]``. A callable backed by a
host library (NumPy, PyTorch, ...) also works, at the cost of a device/host sync
per call.

.. testcode::
    :skipif: wp.get_cuda_device_count() == 0

    import warp.geometry

    @wp.func
    def sphere_sdf(p: wp.vec3):
        return wp.length(p) - 0.5

    @wp.kernel
    def eval_sphere_sdf(points: wp.array[wp.vec3], values: wp.array[wp.float32]):
        i = wp.tid()
        values[i] = sphere_sdf(points[i])

    def sphere_evaluate(points):
        values = wp.empty(points.shape[0], dtype=wp.float32, device=points.device)
        wp.launch(eval_sphere_sdf, dim=points.shape[0], inputs=[points], outputs=[values], device=points.device)
        return values

    # A 257^3 grid (octree depth 8) touches only cells near the surface.
    verts, indices = wp.geometry.sparse_marching_cubes(
        sphere_evaluate,
        257, 257, 257,
        lower=wp.vec3(-1.0, -1.0, -1.0),
        upper=wp.vec3(1.0, 1.0, 1.0),
        threshold=0.0,
        device="cuda:0",
    )
    print(f"extracted {verts.shape[0]} vertices and {indices.shape[0] // 3} triangles")

.. testoutput::
    :skipif: wp.get_cuda_device_count() == 0

    extracted 77094 vertices and 154184 triangles

The pruning and extraction stages are also exposed separately:
:func:`wp.geometry.lipschitz_octree <warp.geometry.lipschitz_octree>`
returns the leaf cells, and :func:`wp.geometry.sparse_marching_cubes_from_cells
<warp.geometry.sparse_marching_cubes_from_cells>` runs marching cubes on an
explicit list of occupied cells and their sampled corner values --
``sparse_marching_cubes`` chains the two using shared
internals. Calling the extraction stage directly is useful when the occupied
cells are already known, such as a marked band of voxels from a vision or
generative model, or a custom sparse data structure that already tracks which
voxels are near the surface.

Extracting from an explicit cell set
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:func:`wp.geometry.sparse_marching_cubes_from_cells
<warp.geometry.sparse_marching_cubes_from_cells>` takes the occupied cells as an
``(N, 3)`` array of integer cell subscripts, plus an ``(N, 8)`` array holding the
field value at each cell's 8 corners, ordered by
:attr:`~warp.geometry.IsoSurfaceMarchingCubes.CUBE_CORNER_OFFSETS`. A cell at
subscript ``(i, j, k)`` covers the box whose minimum corner is
``origin + cell_width * (i, j, k)``. Subscripts may be negative and need not be
contiguous, so cells can come straight from a sparse structure without
renumbering. Corners shared between neighboring cells are de-duplicated
internally, so the result is watertight even though each cell supplies its own
eight values.

.. note::

    This subscript convention differs from the VDB-style one used by
    :class:`wp.Volume <warp.Volume>`, where a subscript names a voxel whose
    *center* holds the sample. Here a subscript names a cell by its *minimum
    corner*, and the samples sit at the cell's corners. A :class:`wp.Volume
    <warp.Volume>` voxel subscript therefore lines up with a *corner*
    subscript here, not a cell subscript: the corners of cell ``(i, j, k)``
    are the voxels ``(i, j, k)`` through ``(i+1, j+1, k+1)``.

The cells a closed surface passes through form a face-connected shell, so they
can be gathered with a breadth-first search from a single seed cell, without
ever visiting the volume the surface encloses:

.. testcode::

    from collections import deque

    import numpy as np
    import warp.geometry

    # A sphere of radius 0.5, on cells of width 1/16 with subscript (0, 0, 0) at the origin.
    origin = np.array((0.0, 0.0, 0.0))
    cell_width = 1.0 / 16
    offsets = np.array(wp.geometry.IsoSurfaceMarchingCubes.CUBE_CORNER_OFFSETS)
    neighbors = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]

    def corner_values(cell):
        """Sample the sphere SDF at the 8 corners of one cell."""
        p = origin + cell_width * (np.array(cell) + offsets)
        return np.linalg.norm(p, axis=1) - 0.5

    def straddles(values):
        """Report whether the isosurface passes through the cell."""
        return values.min() < 0.0 <= values.max()

    # Seed the search by stepping out from the sphere's center until a cell crosses it.
    seed = (0, 0, 0)
    while not straddles(corner_values(seed)):
        seed = (seed[0] + 1, seed[1], seed[2])

    # Flood-fill the shell, expanding only from cells the surface passes through.
    found, visited, queue = {}, {seed}, deque([seed])
    while queue:
        cell = queue.popleft()
        values = corner_values(cell)
        if not straddles(values):
            continue
        found[cell] = values
        for dx, dy, dz in neighbors:
            neighbor = (cell[0] + dx, cell[1] + dy, cell[2] + dz)
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    cells = np.array(list(found), dtype=np.int32)
    values = np.array(list(found.values()), dtype=np.float32)

    verts, indices = wp.geometry.sparse_marching_cubes_from_cells(
        cells, values, origin=origin, cell_width=cell_width, threshold=0.0
    )

    radial_error = np.abs(np.linalg.norm(verts.numpy(), axis=1) - 0.5).max()
    print(f"evaluated {len(visited)} cells to find the {len(cells)} the surface crosses")
    print(f"extracted {indices.shape[0] // 3} triangles")
    print(f"vertices lie on the sphere: {radial_error < 0.01}")

.. testoutput::

    evaluated 2504 cells to find the 1160 the surface crosses
    extracted 2312 triangles
    vertices lie on the sphere: True

A dense grid covering the same sphere (32 cells per axis) would hold 32,768
cells -- more than ten times what the search evaluated -- and the gap grows
with resolution. The subscripts here are also centered on the origin and
therefore negative on one side, which the extractor handles directly.

See :github:`warp/examples/geometry/example_sparse_marching_cubes.py` for a
complete usage example, with an interactive rendering mode and a
``--show-cells`` option that draws the octree leaf cells as a voxel cage
around the surface, and
:github:`warp/examples/benchmarks/benchmark_sparse_marching_cubes.py` for a
sparse-versus-dense performance comparison.

Custom Marching Cubes Implementations
#####################################

For advanced use cases requiring custom extraction logic (e.g., working with
sparse volumes, computing additional per-triangle data), the
:class:`warp.geometry.IsoSurfaceMarchingCubes` class exposes the fundamental
lookup tables that define the marching cubes algorithm as class attributes:
:attr:`~warp.geometry.IsoSurfaceMarchingCubes.CUBE_CORNER_OFFSETS`,
:attr:`~warp.geometry.IsoSurfaceMarchingCubes.EDGE_TO_CORNERS`,
:attr:`~warp.geometry.IsoSurfaceMarchingCubes.CASE_TO_TRI_RANGE`, and
:attr:`~warp.geometry.IsoSurfaceMarchingCubes.TRI_LOCAL_INDICES`.

The marching cubes algorithm partitions space into cubic cells and classifies
each cell based on which of its 8 corners are inside/outside the isosurface.

**Corner numbering:**

.. code-block:: text

         7 ────────── 6
        /|           /|
       / |          / |
      4 ────────── 5  |
      |  |         |  |
      |  3 ────────|─ 2
      | /          | /
      |/           |/
      0 ────────── 1

    Corner 0: (0,0,0)    Corner 4: (0,0,1)
    Corner 1: (1,0,0)    Corner 5: (1,0,1)
    Corner 2: (1,1,0)    Corner 6: (1,1,1)
    Corner 3: (0,1,0)    Corner 7: (0,1,1)

**Case computation:**

Each of the 256 possible configurations is encoded as an 8-bit integer where
bit *i* is set if corner *i* is inside the surface:

.. code-block:: python

    case = sum(2**i for i in range(8) if corner_value[i] >= threshold)

**Edge numbering:**

- Edges 0-3: Bottom face (z=0), cycling 0→1→2→3→0
- Edges 4-7: Top face (z=1), cycling 4→5→6→7→4
- Edges 8-11: Vertical edges connecting corner *i* to corner *i+4*


Surface Nets
############

The :class:`wp.geometry.IsoSurfaceNets <warp.geometry.IsoSurfaceNets>` class
extracts a triangle or quad mesh approximating an isosurface of a 3-D scalar
field. It places vertices inside the grid cells, at the average of the points
where the surface crosses each cell's edges. A surface that lies entirely inside
the grid produces a closed mesh with no holes. The implementation is based on
OpenVDB's volume-to-mesh tool.

The ``topology`` parameter selects the type of the faces in ``indices``:
``"triangle"`` (the default) stores three consecutive vertex indices per face,
and ``"quad"`` stores four. For example, to extract quads from the field of the
`Marching Cubes`_ example:

.. testcode::
    :skipif: wp.get_cuda_device_count() == 0

    iso = wp.geometry.IsoSurfaceNets(nx=dim, ny=dim, nz=dim, topology="quad")
    iso.surface(field, threshold=0.0)
    quads = iso.indices.numpy().reshape(-1, 4)


Profiling
---------

:class:`wp.ScopedTimer <warp.ScopedTimer>` objects can be used to gain some basic insight into the performance of Warp applications:

.. code:: python

    with wp.ScopedTimer("grid build"):
        self.grid.build(self.x, self.point_radius)

This results in a printout at runtime to the standard output stream like:

.. code:: console

    grid build took 0.06 ms

See :doc:`execution_and_performance/profiling` documentation for more information.


Allocation Tracking
-------------------

:class:`wp.ScopedMemoryTracker <warp.ScopedMemoryTracker>` can be used to track
memory allocations and identify where memory is being consumed:

.. code:: python

    with wp.ScopedMemoryTracker("my_simulation") as tracker:
        positions = wp.zeros(1000, dtype=wp.vec3, device="cuda:0")
        velocities = wp.zeros(1000, dtype=wp.vec3, device="cuda:0")

This prints an allocation report on exit showing total allocations, peak usage,
live allocations, and the Python call sites that triggered them:

.. code:: text

    Allocation Tracking Report
      Total allocations:
        cuda:0           2 (23.44 KB)
      Peak usage:
        cuda:0           23.44 KB
      Live allocations:
        cuda:0           2 (23.44 KB)

      Live cuda:0 allocations by size (largest first) (up to 10):
        11.72 KB : cuda:0 : array[vec3f, 1000] : example.py:4 : <module>()
        11.72 KB : cuda:0 : array[vec3f, 1000] : example.py:5 : <module>()

Each live allocation is shown on a single line with colon-separated fields:
``size : device : tag``.  For Python-originated allocations the tag includes
the array type, source file, line number, and function name.  Allocations made
internally by C++ are tagged with the originating subsystem, e.g.
``(native:bvh)``, ``(native:hashgrid)``, ``(native:mesh)``.

Scopes can be nested to group allocations hierarchically:

.. code:: python

    with wp.ScopedMemoryTracker("simulation"):
        with wp.ScopedMemoryTracker("collision"):
            body = wp.zeros(1000, dtype=wp.vec3, device="cuda:0")
        with wp.ScopedMemoryTracker("integration"):
            vel = wp.zeros(1000, dtype=wp.vec3, device="cuda:0")

The report breaks down allocations by scope path (e.g.,
``simulation/collision``).

By default, live allocations are sorted by size (largest first).  Pass
``sort="chronological"`` to list them in allocation order instead:

.. code:: python

    tracker.report(sort="chronological")
    wp.print_memory_report(sort="chronological")

To enable tracking for the entire application, set
:attr:`warp.config.track_memory` to ``True`` before calling
:func:`warp.init`. The report can then be printed at any time via
:func:`warp.print_memory_report`.  Calling :func:`warp.print_memory_report`
without tracking active (either via the config flag or an enclosing
:class:`~warp.ScopedMemoryTracker`) raises ``RuntimeError``.

.. note::

    Tracking is implemented in the C++ native layer, intercepting all
    ``wp_alloc_*`` / ``wp_free_*`` calls.  This means both Python-originated
    allocations (arrays, volumes) and C++ internal allocations (BVH, HashGrid,
    sparse ops, sort, scan) are captured.  When disabled (the default), there
    is zero overhead -- a single branch check on each allocation path.

    C++ internal allocations are labeled with the originating subsystem, e.g.
    ``(native:bvh)``, ``(native:hashgrid)``, ``(native:mesh)``,
    ``(native:volume)``, ``(native:volume_builder)``, ``(native:sparse)``.

.. note::

    The following allocations are **not** tracked:

    * **NanoVDB internal buffers** -- NanoVDB uses its own device and host
      allocators (``cudaMalloc``/``std::malloc``) that bypass Warp's
      ``wp_alloc_*`` functions.  Volume data that Warp copies into its own
      buffers *is* tracked.
    * **CUDA texture objects** -- CUDA array allocations
      (``cudaMalloc3DArray``) used by GPU textures are opaque driver
      allocations and cannot be intercepted.


Interprocess Communication (IPC)
--------------------------------

Interprocess communication can be used to share Warp arrays and events across
processes without creating copies of the underlying data.

Some basic requirements for using IPC include:

* Linux operating system (note however that integrated devices like NVIDIA
  Jetson do not support CUDA IPC)
* The array must be allocated on a GPU device using the default memory allocator (see :doc:`execution_and_performance/memory_management`)

  The :class:`wp.ScopedMempool <warp.ScopedMempool>` context manager is useful for temporarily disabling
  memory pools for the purpose of allocating arrays that can be shared using IPC.

Support for IPC on a device is indicated by the :attr:`is_ipc_supported <warp.Device.is_ipc_supported>`
attribute of the :class:`Device <warp.Device>`. This device attribute will be
``None`` to indicate that IPC support could not be determined using the CUDA API.

To share a Warp array between processes, use :meth:`array.ipc_handle` in the
originating process to obtain an IPC handle for the array's memory allocation.
The handle is a ``bytes`` object with a length of 64.
The IPC handle along with information about the array (data type, shape, and
optionally strides) should be shared with another process, e.g. via shared
memory or files.
Another process can use this information to import the original array by
calling :func:`from_ipc_handle`.

Events can be shared in a similar manner, but they must be constructed with
``interprocess=True``. Additionally, events cannot be created with both
``interprocess=True`` and ``enable_timing=True``. Use :meth:`Event.ipc_handle`
in the originating process to obtain an IPC handle for the event. Another
process can use this information to import the original event by calling
:func:`event_from_ipc_handle`.




LTO Cache
---------

:ref:`MathDx <mathdx>` generates Link-Time Optimization (LTO) files for GEMM, Cholesky, and FFT tile operations.
Warp caches these to speed up kernel compilation. Each LTO file maps to a specific Linear Algebra
solver configuration, and is otherwise independent of the kernel in which its corresponding routine
is called. Therefore, LTOs are stored in a cache that is independent of a given module's kernel cache,
and will remain cached even if :func:`wp.clear_kernel_cache() <warp.clear_kernel_cache>` is called.
:func:`wp.clear_lto_cache() <warp.clear_lto_cache>` can be used to clear the LTO cache.


.. _random_number_generation:

Random Number Generation
------------------------

To generate random numbers in a Warp kernel, use the :func:`wp.rand_init() <warp._src.lang.rand_init>` built-in
inside the kernel to initialize a random number generator, followed by a call to any of Warp's random number
built-ins. For example:

.. testcode::

    import warp as wp

    @wp.kernel
    def rand_kernel(seed: int, out_rand: wp.array[float]):
        i = wp.tid()
        rng = wp.rand_init(seed, i)
        out_rand[i] = wp.randf(rng)

    seed = 123
    out_rand = wp.empty(3, dtype=float)
    wp.launch(rand_kernel, dim=3, inputs=[seed, out_rand])

    print(out_rand.numpy())

.. testoutput::

    [0.1415146 0.9632247 0.6449367]

Warp uses a PCG (Permuted Congruential Generator) for pseudo-random number generation [1]_.
:func:`wp.rand_init() <warp._src.lang.rand_init>` hashes the seed and offset with two nested calls
to a PCG routine to produce a 32-bit unsigned integer representing the RNG state. The offset
in a kernel is necessary to ensure that each thread generates a unique sequence of numbers. Were it
absent, all threads would share the same RNG state.

All calls to Warp random functions accept a uint32 RNG state, which is internally updated when 
the function is called. Hence, consecutive calls to the same random function will generate different
numbers, e.g.:

.. testcode::

    import warp as wp

    @wp.kernel
    def rand_kernel(seed: int, output: wp.array[float]):
        i = wp.tid()
        rng = wp.rand_init(seed, i)
        output[0] = wp.randf(rng)
        output[1] = wp.randf(rng)

    output = wp.zeros(2, dtype=float)
    wp.launch(rand_kernel, dim=1, inputs=[42], outputs=[output])
    print(output.numpy())

.. testoutput::

    [0.86597514 0.1859147 ]

.. _avoiding_correlated_sequences:

Avoiding Correlated Sequences
#############################

Care must be taken when two different kernels generate random numbers. If the same seed is used for both,
any quantities computed from the generated random numbers will be correlated. Similarly, if the same seed
is passed to a kernel that is launched multiple times, the same random numbers will be generated for each launch.
To generate different sequences across launches, use a different seed for each launch:

.. testcode::

    import warp as wp

    def increment_seed(seed: int) -> int:
        return seed + 1

    @wp.kernel
    def rand_kernel(seed: int, out_rand: wp.array[float]):
        i = wp.tid()
        rng = wp.rand_init(seed, i)
        out_rand[i] = wp.randf(rng)

    seed = 123
    out_rand = wp.empty(3, dtype=float)
    wp.launch(rand_kernel, dim=3, inputs=[seed, out_rand])
    print(out_rand.numpy())

    seed = increment_seed(seed)
    wp.launch(rand_kernel, dim=3, inputs=[seed, out_rand])
    print(out_rand.numpy())

.. testoutput::

    [0.1415146 0.9632247 0.6449367]
    [0.37815237 0.68619    0.7548081 ]

.. [1] Mark Jarzynski and Marc Olano, `Hash Functions for GPU Rendering <https://jcgt.org/published/0009/03/02/>`_,
   Journal of Computer Graphics Techniques (JCGT), vol. 9, no. 3, 20–38, 2020.
