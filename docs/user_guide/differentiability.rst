.. _differentiability:

Differentiability
=================

.. currentmodule:: warp

By default, Warp generates a forward and backward (adjoint) version of each kernel definition.
The backward version uses reverse-mode automatic differentiation to compute gradients of loss
functions that can be back propagated to machine learning frameworks like PyTorch. Reverse mode
works well for computing the gradient of a scalar loss with respect to many inputs.

Warp also provides experimental :doc:`forward-mode jets <forward_mode_jets>` for local Jacobians,
directional derivatives, and Hessians. See :ref:`choosing_a_differentiation_tool` for which tool
fits each kind of derivative.

Arrays that participate in the chain of computation which require gradients must be created with ``requires_grad=True``, for example::

    a = wp.zeros(1024, dtype=wp.vec3, device="cuda", requires_grad=True)

The :class:`wp.Tape <Tape>` class can then be used to record kernel launches and replay them to compute the gradient of
a scalar loss function with respect to the kernel inputs::

    tape = wp.Tape()

    # forward pass
    with tape:
        wp.launch(kernel=compute1, inputs=[a, b], device="cuda")
        wp.launch(kernel=compute2, inputs=[c, d], device="cuda")
        wp.launch(kernel=loss, inputs=[d, l], device="cuda")

    # reverse pass
    tape.backward(l)

After the backward pass has completed, the gradients with respect to the inputs are available from the :py:attr:`array.grad` attribute::

    # gradient of loss with respect to input a
    print(a.grad)

Note that output gradients are consumed (zeroed) by default during the backward pass.
To preserve the gradient of an intermediate or output array for inspection after backward,
create it with ``retain_grad=True``::

    y = wp.zeros(1024, dtype=wp.vec3, device="cuda", requires_grad=True, retain_grad=True)

.. warning::
   ``retain_grad=True`` disables the zeroing that ensures only the final write to each
   array element produces a gradient. If any element is written more than once during the
   forward pass, whether across multiple kernels or within a single kernel, gradients will
   be double-counted, producing incorrect results. Only use ``retain_grad=True`` on arrays
   where each element is written at most once.

If you wish to reuse the same buffers for multiple backward passes,
you should first zero the input gradients using :meth:`Tape.zero()`.

.. _choosing_a_differentiation_tool:

Choosing a Differentiation Tool
###############################

A *local* derivative is the derivative of one piece of the computation, such as a single element, constraint, or
function call, with respect to that piece's inputs. A *global* derivative covers the whole computation, such as the
gradient of a loss with respect to the full simulation state. The cost of forward mode grows with the number of input
directions and the cost of reverse mode with the number of outputs, so reverse mode suits the gradient of a scalar
loss. :doc:`Forward-mode jets <forward_mode_jets>` fix the number of directions at compile time, which suits local
derivatives of pieces with few inputs.

.. list-table::
    :header-rows: 1

    * - Task
      - Suggested tool
    * - Global gradient
      - :class:`wp.Tape <Tape>`
    * - Local gradient
      - :func:`wp.grad <grad>`
    * - Local Jacobian
      - :func:`wp.JetSpace <JetSpace>`
    * - Vector-Jacobian product
      - Pass the weights as output adjoints with :class:`wp.Tape <Tape>`, or use :func:`wp.grad <grad>` on a
        scalar function that takes the dot product of the outputs with the weights.
    * - Jacobian-vector product
      - :func:`wp.JetSpace <JetSpace>` with ``directional()``
    * - Local Hessian
      - :func:`wp.JetSpace2 <JetSpace2>` for a small, dense Hessian. For larger widths, consider
        :func:`wp.grad <grad>` over a width-1 :func:`wp.JetSpace <JetSpace>`.
    * - Hessian-vector product
      - :func:`wp.grad <grad>` over a width-1 :func:`wp.JetSpace <JetSpace>`
    * - Global sparse Jacobian or Hessian
      - Compute each local block with :func:`wp.JetSpace <JetSpace>` or :func:`wp.JetSpace2 <JetSpace2>` and scatter
        it into the global matrix when the contributions are local.

:func:`wp.JetSpace <JetSpace>` and :func:`wp.JetSpace2 <JetSpace2>` are experimental and subject to change without a
formal deprecation cycle. To compare approaches on a representative workload, use the timing methods in
:doc:`execution_and_performance/profiling`.


Pausing and Nesting Tapes
#########################

Use :func:`no_grad` to run operations inside a tape's scope without recording them.
The tape resumes recording when the ``no_grad`` scope exits::

    with wp.Tape() as tape:
        wp.launch(kernel=policy, dim=n, inputs=[obs, params], outputs=[action])

        with wp.no_grad():
            # not recorded: e.g., resetting finished environments
            wp.launch(kernel=reset_done, dim=n, inputs=[done], outputs=[state])

        wp.launch(kernel=loss, dim=n, inputs=[action], outputs=[l])

This is useful in library code that may be called from inside a tape it did not create
and therefore has no reference to. :func:`no_grad` can also decorate a function.
:meth:`Tape.get_active` returns the tape that is currently recording, or ``None``,
so library code can check whether it is being differentiated.

Operations inside ``no_grad`` still run. If they overwrite arrays that the tape has
already recorded as inputs, gradients that depend on those arrays may be incorrect.

Tapes can also be nested. Operations are recorded only on the innermost tape, and the
enclosing tape resumes recording when the inner ``with`` block exits::

    with wp.Tape() as outer:
        wp.launch(kernel=compute1, dim=n, inputs=[a], outputs=[b])  # recorded on outer

        with wp.Tape() as inner:
            wp.launch(kernel=compute2, dim=n, inputs=[b], outputs=[c])  # recorded on inner only

        wp.launch(kernel=compute3, dim=n, inputs=[b], outputs=[d])  # recorded on outer

Each tape runs only its own recorded operations in :meth:`Tape.backward`.

A library can use an inner tape to inspect what a function does before deciding what to
record on the enclosing tape. Kernel launches are available in ``tape.launches`` as
:class:`TapeLaunch` entries, with the launched kernel, its inputs and outputs, and the arrays it
accesses. Functions recorded with :meth:`Tape.record_func`, such as the backward pass of
:func:`copy`, are stored in ``tape.launches`` as plain callables, and the arrays they access are
keys of ``tape.gradients``::

    with wp.Tape() as scratch:
        simulate(state)

    accessed = {id(a) for a in scratch.gradients}
    for launch in scratch.launches:
        if isinstance(launch, wp.TapeLaunch):
            accessed.update(id(a) for a in launch.arrays)

    # discard the recording without zeroing gradients that other tapes still use
    scratch.reset(zero_grads=False)

Kernels compiled with ``enable_backward=False`` have no adjoint, so recording them on a tape
produces incorrect gradients. By default, :meth:`Tape.backward` logs a warning for such kernels.
Create the tape with ``wp.Tape(strict=True)`` to raise an error instead, as soon as such a kernel
is launched while the tape is recording and before the kernel runs. Launches whose array arguments
all hold integers or booleans cannot carry gradients, so they neither warn nor raise. Launch other
kernels without an adjoint inside :func:`no_grad` if they should not be differentiated.


Array Overwrites
################

To correctly compute gradients, automatic differentiation frameworks must store the intermediate results of
computations for backpropagation. Overwriting previously computed results can lead to incorrect gradient calculations.
For this reason, frameworks like PyTorch and JAX implicitly allocate new memory for every operation output.
In Warp, the user explicitly manages memory. When an output array is overwritten by a subsequent kernel launch,
Warp correctly propagates gradients only through the final write by zeroing the output gradient after
reading it during the backward pass. This matches the behavior of PyTorch and JAX.

Consider the following gradient calculation in PyTorch:

.. code-block:: python

    import torch

    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = x ** 2 + 3 * x + 1
    y.backward(torch.ones_like(x))

    print(x.grad)

Or, equivalently, in JAX:

.. code-block:: python

    import jax
    import jax.numpy as jnp

    def func(x):
        return x ** 2 + 3 * x + 1

    x = jnp.array([1.0, 2.0, 3.0])
    grad_func = jax.vmap(jax.grad(func))
    x_grad = grad_func(x)

    print(x_grad)

Both frameworks only require the user to explicitly allocate the tensor ``x``: ``y`` and 
``x_grad`` are implicitly allocated by assignment. In Warp, we would write:

.. testcode::

    import warp as wp

    @wp.kernel
    def kernel_func(x: wp.array[float], y: wp.array[float]):
        tid = wp.tid()
        y[tid] = x[tid] ** 2.0 + 3.0 * x[tid] + 1.0

    x = wp.array([1.0, 2.0, 3.0], dtype=float, requires_grad=True)
    y = wp.zeros_like(x)

    tape = wp.Tape()
    with tape:
        wp.launch(kernel_func, x.shape, inputs=[x], outputs=[y])
    tape.backward(grads={y: wp.ones_like(x)})

    print(x.grad)

.. testoutput::

    [5. 7. 9.]

``x`` and ``y`` are explicitly allocated up front. Note that we could have written
``wp.launch(kernel_func, x.shape, inputs=[x,y])``, but sometimes it is useful to keep track of which 
arrays are being read from/written to by using the ``inputs`` and ``outputs`` arguments in :func:`wp.launch() <warp.launch>`
(in fact it is essential to do so when :ref:`visualizing computation graphs<visualizing_computation_graphs>`).
If gradients and prior values of ``x`` aren't needed, we can instead write:

.. testcode::

    import warp as wp
    wp.config.enable_backward = False

    @wp.kernel
    def kernel_func(x: wp.array[float]):
        tid = wp.tid()
        x[tid] = x[tid] ** 2.0 + 3.0 * x[tid] + 1.0

    x = wp.array([1.0, 2.0, 3.0], dtype=float)

    wp.launch(kernel_func, x.shape, inputs=[x])

    print(x)

.. testoutput::

    [ 5. 11. 19.]

which only requires a quarter of the memory allocation, but this nullifies gradient tracking.

It can be difficult to discern if an array is being overwritten, especially for larger computation graphs.
In such cases, it can be helpful to set ``wp.config.verify_autograd_array_access=True``, which will automatically
detect array overwrites. :ref:`Read more here<array_overwrite_tracking>`.

.. note::
    Though in-place operations such as ``x[tid] += 1.0`` and :func:`wp.atomic_add() <warp._src.lang.atomic_add>` are technically overwrite operations,
    the Warp graph specifically accommodates adjoint accumulation in these cases. :ref:`Read more here<in_place_math>`.

Warp can differentiate builtin atomic ``+=`` and ``-=`` updates to array components.
It rejects other augmented assignments to differentiable components when generating
backward code, including those handled by user-defined operators. For example,
``values[i].x += rhs`` is unsupported if a user-defined ``add`` function handles it.
Write the result to a separate array, or set
``enable_backward=False`` on the kernel if you only need forward execution.

Copying is Differentiable
#########################

:func:`wp.copy() <warp.copy>`, :func:`wp.clone() <clone>`, and :meth:`array.assign` are differentiable functions and can
participate in the computation graph recorded on the tape. Consider the following examples and their
PyTorch equivalents (for comparison):

:func:`wp.copy() <warp.copy>`:

.. testcode::

    @wp.kernel
    def double(x: wp.array[float], y: wp.array[float]):
        tid = wp.tid()
        y[tid] = x[tid] * 2.0

    x = wp.array(np.arange(3), dtype=float, requires_grad=True)
    y = wp.zeros_like(x)
    z = wp.zeros_like(x)

    tape = wp.Tape()
    with tape:
        wp.launch(double, dim=3, inputs=[x, y])
        wp.copy(z, y)

    tape.backward(grads={z: wp.ones_like(x)})

    print(x.grad)

.. testoutput::

    [2. 2. 2.]

Equivalently, in PyTorch::

    x = torch.tensor(np.arange(3), dtype=torch.float32, requires_grad=True)
    y = x * 2
    z = torch.zeros_like(y).copy_(y)

    z.sum().backward()

    print(x.grad)
    # tensor([2., 2., 2.])

:func:`wp.clone() <clone>`:

.. testcode::

    x = wp.array(np.arange(3), dtype=float, requires_grad=True)
    y = wp.zeros_like(x)

    tape = wp.Tape()
    with tape:
        wp.launch(double, dim=3, inputs=[x, y])
        z = wp.clone(y, requires_grad=True)

    tape.backward(grads={z: wp.ones_like(x)})

    print(x.grad)

.. testoutput::

    [2. 2. 2.]

In PyTorch::
    
    x = torch.tensor(np.arange(3), dtype=torch.float32, requires_grad=True)
    y = x * 2
    z = torch.clone(y)

    z.sum().backward()
    print(x.grad)
    # tensor([2., 2., 2.])

.. note:: In PyTorch, one may clone a tensor x and detach it from the current computation graph by calling
    ``x.clone().detach()``. The equivalent in Warp is ``wp.clone(x, requires_grad=False)``.

:meth:`array.assign`:

.. testcode::

    x = wp.array(np.arange(3), dtype=float, requires_grad=True)
    y = wp.zeros_like(x)
    z = wp.zeros_like(y)

    tape = wp.Tape()
    with tape:
        wp.launch(double, dim=3, inputs=[x], outputs=[y])
        z.assign(y)

    tape.backward(grads={z: wp.ones_like(x)})

    print(x.grad)

.. testoutput::

    [2. 2. 2.]

.. note:: :meth:`array.assign` is equivalent to :func:`wp.copy() <warp.copy>` with an additional step that wraps the source array in a Warp array if it is not already a Warp array.

Jacobians
#########

To compute the Jacobian matrix :math:`J\in\mathbb{R}^{m\times n}` of a multi-valued function :math:`f: \mathbb{R}^n \to \mathbb{R}^m`,
we can evaluate an entire row of the Jacobian in parallel by finding the vector-Jacobian product :math:`\mathbf{e}^\top J`.
The vector :math:`\mathbf{e}\in\mathbb{R}^m` selects the indices in the output buffer to differentiate with respect to.
In Warp, instead of passing a scalar loss buffer to :meth:`warp.Tape.backward`,
we pass a dictionary ``grads`` mapping from the function output array to the selection vector :math:`\mathbf{e}`
having the same type:

.. code-block:: python

    # compute the Jacobian for a function of single output
    jacobian = np.empty((output_dim, input_dim), dtype=np.float32)
    
    # record computation
    tape = wp.Tape()
    with tape:
        output_buffer = launch_kernels_to_be_differentiated(input_buffer)

    # compute each row of the Jacobian
    for output_index in range(output_dim):
        
        # select which row of the Jacobian we want to compute
        select_index = np.zeros(output_dim)
        select_index[output_index] = 1.0
        e = wp.array(select_index, dtype=wp.float32)
        
        # pass input gradients to the output buffer to apply selection
        tape.backward(grads={output_buffer: e})
        q_grad_i = tape.gradients[input_buffer]
        jacobian[output_index, :] = q_grad_i.numpy()
        
        # zero gradient arrays for next row
        tape.zero()

When we run simulations independently in parallel, the Jacobian corresponding to the entire system dynamics
is a block-diagonal matrix.
In this case, we can compute the Jacobian in parallel for all environments by choosing a selection vector
that has the output indices active for all environment copies.
For example, to get the first rows of the Jacobians of all environments,
:math:`\mathbf{e}=[\begin{smallmatrix}1 & 0 & 0 & \dots & 1 & 0 & 0 & \dots\end{smallmatrix}]^\top`,
to compute the second rows, :math:`\mathbf{e}=[\begin{smallmatrix}0 & 1 & 0 & \dots & 0 & 1 & 0 & \dots\end{smallmatrix}]^\top`, etc.:

.. code-block:: python

    # compute the Jacobian for a function over multiple environments in parallel
    jacobians = np.empty((num_envs, output_dim, input_dim), dtype=np.float32)
    
    # record computation
    tape = wp.Tape()
    with tape:
        output_buffer = launch_kernels_to_be_differentiated(input_buffer)
    
    # compute each row of the Jacobian
    for output_index in range(output_dim):
        
        # select which row of the Jacobian we want to compute
        select_index = np.zeros(output_dim)
        select_index[output_index] = 1.0
        
        # assemble selection vector for all environments (can be precomputed)
        e = wp.array(np.tile(select_index, num_envs), dtype=wp.float32)
        tape.backward(grads={output_buffer: e})
        q_grad_i = tape.gradients[input_buffer]
        jacobians[:, output_index, :] = q_grad_i.numpy().reshape(num_envs, input_dim)
        
        tape.zero()

Using ``grad()`` for Efficient Jacobian Computation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For kernels that compute the output of a single Warp function, :func:`grad() <grad>` provides
a more efficient alternative to the tape-based approach described above. Instead of running the backward
pass once per row of the Jacobian, you can compute all partial derivatives in a single kernel launch
by calling ``wp.grad(func)`` directly.

.. testcode::

    import warp as wp
    import numpy as np

    @wp.func
    def squared_norm(x: float, y: float):
        return x * x + y * y

    @wp.kernel(enable_backward=False)
    def compute_jacobian(
        x: wp.array[float],
        y: wp.array[float],
        z: wp.array[float],
        J: wp.array2d[float],
    ):
        i = wp.tid()

        # Compute the forward pass
        z[i] = squared_norm(x[i], y[i])

        # Compute the Jacobian row inline using wp.grad()
        grad_x, grad_y = wp.grad(squared_norm)(x[i], y[i])
        J[i, 0] = grad_x
        J[i, 1] = grad_y


    N = 5
    x = wp.array(np.arange(N, dtype=np.float32), dtype=float)
    y = wp.array(np.arange(N, dtype=np.float32), dtype=float)
    z = wp.zeros(N, dtype=float)
    J = wp.zeros((N, 2), dtype=float)

    wp.launch(compute_jacobian, dim=N, inputs=[x, y], outputs=[z, J])

    print("z =", z.numpy())
    print("J =")
    print(J.numpy())

.. testoutput::

    z = [ 0.  2.  8. 18. 32.]
    J =
    [[0. 0.]
     [2. 2.]
     [4. 4.]
     [6. 6.]
     [8. 8.]]

In this example, each thread computes both the function output ``z[i] = x[i]^2 + y[i]^2`` and
the corresponding row of the Jacobian :math:`[\frac{\partial z}{\partial x}, \frac{\partial z}{\partial y}] = [2x, 2y]`
in a single pass.

This approach works best when the Jacobian for a single function call is needed. The tape-based approach computes
the Jacobian of an arbitrary sequence of transformations between input and output buffers.

.. seealso::

    For a local Jacobian with a small, fixed number of inputs, :ref:`forward_mode_jets` carry every input
    direction through one forward pass. Reverse mode has no second-order tape, so jets also give the local Hessian of
    a small energy.

.. _custom-gradient-functions:

Custom Gradient Functions
#########################

Warp supports custom gradient function definitions for user-defined Warp functions.
This allows users to define code that should replace the automatically generated derivatives.

To differentiate a function :math:`h(x) = f(g(x))` that has a nested call to function :math:`g(x)`, the chain rule is evaluated in the automatic differentiation of :math:`h(x)`:

.. math::

    h^\prime(x) = f^\prime({\color{green}{\underset{\textrm{replay}}{g(x)}}}) {\color{blue}{\underset{\textrm{grad}}{g^\prime(x)}}}

This implies that a function to be compatible with the autodiff engine needs to provide an implementation of its forward version
:math:`\color{green}{g(x)}`, which we refer to as "replay" function (that matches the original function definition by default),
and its derivative :math:`\color{blue}{g^\prime(x)}`, referred to as "grad".

Both the replay and the grad implementations can be customized by the user. They are defined as follows:

.. list-table:: Customizing the replay and grad versions of function ``myfunc``
    :widths: 100
    :header-rows: 0

    * - Forward Function
    * - .. code-block:: python

            @wp.func
            def myfunc(in1: InType1, ..., inN: InTypeN) -> OutType1, ..., OutTypeM:
                return out1, ..., outM

    * - Custom Replay Function
    * - .. code-block:: python

            @wp.func_replay(myfunc)
            def replay_myfunc(in1: InType1, ..., inN: InTypeN) -> OutType1, ..., OutTypeM:
                # Custom forward computations to be executed in the backward pass of a
                # function calling `myfunc` go here
                # Ensure the output variables match the original forward definition
                return out1, ..., outM

    * - Custom Grad Function
    * - .. code-block:: python

            @wp.func_grad(myfunc)
            def adj_myfunc(in1: InType1, ..., inN: InTypeN, adj_out1: OutType1, ..., adj_outM: OutTypeM):
                # Custom adjoint code goes here
                # Update the partial derivatives for the inputs as follows:
                wp.adjoint[in1] += ...
                ...
                wp.adjoint[inN] += ...

.. note:: It is currently not possible to define custom replay or grad functions for functions that
    have generic arguments, e.g. ``Any`` or ``wp.array[Any]``. Replay or grad functions that
    themselves use generic arguments are also not yet supported.

Example 1: Custom Grad Function
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In the following, we define a Warp function ``safe_cbrt`` that computes the cube root of a number:

.. testcode::

    @wp.func
    def safe_cbrt(x: float):
        return wp.cbrt(x)

To evaluate this function, we define a kernel that applies ``safe_cbrt`` to an array of input values:

.. testcode::

    @wp.kernel
    def run_safe_cbrt(xs: wp.array[float], output: wp.array[float]):
        i = wp.tid()
        output[i] = safe_cbrt(xs[i])

Calling the kernel for an array of values ``[1.0, 2.0, 0.0]`` yields the expected outputs,
and the gradients are finite except for the zero input:

.. testcode::

    xs = wp.array([1.0, 2.0, 0.0], dtype=wp.float32, requires_grad=True)
    ys = wp.zeros_like(xs)
    
    with wp.Tape() as tape:
        wp.launch(run_safe_cbrt, dim=len(xs), inputs=[xs], outputs=[ys])
    tape.backward(grads={ys: wp.array(np.ones(len(xs)), dtype=wp.float32)})
    
    print("ys     ", ys)
    print("xs.grad", xs.grad)
    tape.zero()

.. testoutput::

    ys      [1.        1.2599211 0.       ]
    xs.grad [0.33333334 0.20998684        inf]

It is often desired to catch nonfinite gradients in the computation graph as they may cause the entire gradient computation to be nonfinite.
To do so, we can define a custom gradient function that replaces the adjoint function for ``safe_cbrt`` which is automatically generated by
decorating the custom gradient code via ``@wp.func_grad(safe_cbrt)``:

.. testcode::

    @wp.func_grad(safe_cbrt)
    def adj_safe_cbrt(x: float, adj_ret: float):
        if x != 0.0:
            r = wp.cbrt(x)
            wp.adjoint[x] += 1.0 / (3.0 * r * r) * adj_ret

.. note:: The function signature of the custom grad code consists of the input arguments of the forward function plus the adjoint variables of the
    forward function outputs. To access and modify the partial derivatives of the input arguments, we use the ``wp.adjoint`` dictionary.
    The keys of this dictionary are the input arguments of the forward function, and the values are the partial derivatives of the forward function
    output with respect to the input argument.

.. testcode::
    :hide:

    with wp.Tape() as tape:
        wp.launch(run_safe_cbrt, dim=len(xs), inputs=[xs], outputs=[ys])
    tape.backward(grads={ys: wp.array(np.ones(len(xs)), dtype=wp.float32)})
    
    print("ys     ", ys)
    print("xs.grad", xs.grad)

Now, the output of the above code is:

.. testoutput::

    ys      [1.        1.2599211 0.       ]
    xs.grad [0.33333334 0.20998684 0.        ]

.. _custom-replay-function:

Example 2: Custom Replay Function
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In the following, we increment an array index in each thread via :func:`wp.atomic_add() <warp._src.lang.atomic_add>` and compute
the square root of an input array at the incremented index:

.. testcode::

    @wp.kernel
    def test_add(counter: wp.array[int], input: wp.array[float], output: wp.array[float]):
        idx = wp.atomic_add(counter, 0, 1)
        output[idx] = wp.sqrt(input[idx])


    dim = 8
    use_reversible_increment = False
    input = wp.array(np.arange(1, dim + 1), dtype=wp.float32, requires_grad=True)
    counter = wp.zeros(1, dtype=wp.int32)
    thread_ids = wp.zeros(dim, dtype=wp.int32)
    output = wp.zeros(dim, dtype=wp.float32, requires_grad=True)
    with wp.Tape() as tape:
        if use_reversible_increment:
            wp.launch(test_add_diff, dim, inputs=[counter, thread_ids, input], outputs=[output])
        else:
            wp.launch(test_add, dim, inputs=[counter, input], outputs=[output])

    print("counter:    ", counter.numpy())
    print("thread_ids: ", thread_ids.numpy())
    print("input:      ", input.numpy())
    print("output:     ", output.numpy())

    tape.backward(grads={output: wp.array(np.ones(dim), dtype=wp.float32)})
    print("input.grad: ", input.grad.numpy())
    tape.zero()

The output of the above code is:

.. testoutput::
    :options: +ELLIPSIS

    counter:     [8]
    thread_ids:  [0 0 0 0 0 0 0 0]
    input:       [1. 2. 3. 4. 5. 6. 7. 8.]
    output:      [1.        1.4142135 1.7320508 2.        2.236068  2.4494898 2.6457512
     2.828427 ]
    input.grad:  [...]

The gradient of the input is incorrect because the backward pass does not run :func:`wp.atomic_add() <warp._src.lang.atomic_add>` again.
As a result, ``idx`` in the backward pass does not hold the index that each thread received in the forward pass.
Its value is undefined, so the incorrect values in ``input.grad`` can differ between devices and runs.

To fix this, we define a new Warp function ``reversible_increment()`` with a custom *replay* definition that stores the thread ID in a separate array:

.. testcode::

    @wp.func
    def reversible_increment(
        buf: wp.array[int],
        buf_index: int,
        value: int,
        thread_values: wp.array[int],
        tid: int
    ):
        next_index = wp.atomic_add(buf, buf_index, value)
        # store which thread ID corresponds to which index for the backward pass
        thread_values[tid] = next_index
        return next_index


    @wp.func_replay(reversible_increment)
    def replay_reversible_increment(
        buf: wp.array[int],
        buf_index: int,
        value: int,
        thread_values: wp.array[int],
        tid: int
    ):
        return thread_values[tid]


Instead of running ``reversible_increment()``, the custom replay code in ``replay_reversible_increment()`` is now executed
during forward phase in the backward pass of the function calling ``reversible_increment()``.
We first stored the array index to each thread ID in the forward pass, and now we retrieve the array index for each thread ID in the backward pass.
That way, the backward pass can reproduce the same addition operation as in the forward pass with exactly the same operands per thread.

.. warning:: The function signature of the custom replay code must match the forward function signature.

To use our function we write the following kernel:

.. testcode::

    @wp.kernel
    def test_add_diff(
        counter: wp.array[int],
        thread_ids: wp.array[int],
        input: wp.array[float],
        output: wp.array[float]
    ):
        tid = wp.tid()
        idx = reversible_increment(counter, 0, 1, thread_ids, tid)
        output[idx] = wp.sqrt(input[idx])

Running the ``test_add_diff`` kernel via the previous ``main`` function with ``use_reversible_increment = True``, we now compute correct gradients
for the input array:

.. testcode::
    :hide:

    dim = 8
    use_reversible_increment = True
    input = wp.array(np.arange(1, dim + 1), dtype=wp.float32, requires_grad=True)
    counter = wp.zeros(1, dtype=wp.int32)
    thread_ids = wp.zeros(dim, dtype=wp.int32)
    output = wp.zeros(dim, dtype=wp.float32, requires_grad=True)
    with wp.Tape() as tape:
        if use_reversible_increment:
            wp.launch(test_add_diff, dim, inputs=[counter, thread_ids, input], outputs=[output])
        else:
            wp.launch(test_add, dim, inputs=[counter, input], outputs=[output])

    print("counter:    ", counter.numpy())
    print("thread_ids: ", thread_ids.numpy())
    print("input:      ", input.numpy())
    print("output:     ", output.numpy())

    tape.backward(grads={output: wp.array(np.ones(dim), dtype=wp.float32)})
    print("input.grad: ", input.grad.numpy())

.. testoutput::

    counter:     [8]
    thread_ids:  [0 1 2 3 4 5 6 7]
    input:       [1. 2. 3. 4. 5. 6. 7. 8.]
    output:      [1.        1.4142135 1.7320508 2.        2.236068  2.4494898 2.6457512
     2.828427 ]
    input.grad:  [0.5        0.35355338 0.28867513 0.25       0.2236068  0.20412414
     0.18898225 0.17677669]

Custom Native Functions
#######################

Native functions created with :func:`@wp.func_native <warp.func_native>` insert
C++/CUDA snippets into generated Warp modules. The general feature is documented
in :ref:`Native Snippets in Warp Kernels <native_functions>`; this section only
covers how native snippets interact with tape replay and backward passes.

When a native function participates in a tape-recorded computation, Warp needs
an adjoint implementation for the native operation. Provide it with the
``adj_snippet`` argument:

.. testcode::
    :skipif: wp.get_cuda_device_count() == 0

    snippet = """
    out[tid] = 2.0f * x[tid] + y[tid];
    """
    adj_snippet = """
    adj_x[tid] += 2.0f * adj_out[tid];
    adj_y[tid] += adj_out[tid];
    """

    @wp.func_native(snippet=snippet, adj_snippet=adj_snippet)
    def axpy(
        x: wp.array[float],
        y: wp.array[float],
        out: wp.array[float],
        tid: int,
    ):
        ...

    @wp.kernel
    def axpy_kernel(
        x: wp.array[float],
        y: wp.array[float],
        out: wp.array[float],
    ):
        tid = wp.tid()
        axpy(x, y, out, tid)

    N = 8
    x = wp.array(np.arange(N, dtype=np.float32), dtype=wp.float32, requires_grad=True)
    y = wp.zeros_like(x)
    out = wp.zeros_like(x)

    with wp.Tape() as tape:
        wp.launch(kernel=axpy_kernel, dim=N, inputs=[x, y], outputs=[out])

    tape.backward(grads={out: wp.ones_like(out)})

    print(f"x.grad = {x.grad}")
    print(f"y.grad = {y.grad}")

.. testoutput::
    :skipif: wp.get_cuda_device_count() == 0

    x.grad = [2. 2. 2. 2. 2. 2. 2. 2.]
    y.grad = [1. 1. 1. 1. 1. 1. 1. 1.]

During the backward pass, Warp runs a forward replay phase. By default, native
functions replay the original ``snippet``. If replaying the native snippet would
repeat an unsafe side effect, provide ``replay_snippet``.
For example, a native snippet that writes cached indices using an atomic counter
can use an empty replay snippet so the cached forward values are reused instead
of overwritten during the backward pass.

See :ref:`Native Snippets in Warp Kernels <native_functions>` for the full
native-function syntax, CPU/CUDA behavior, return values, replay snippets, and
limitations.

``grad()``
#############

The :func:`grad() <grad>` function provides a way to directly evaluate the gradient of a Warp function
at specific input values. Unlike :class:`wp.Tape <Tape>`, which records operations for reverse-mode automatic
differentiation, :func:`grad()` computes gradients inline during the forward pass (with the exception of custom gradient
functions, see more below).

Given a function :math:`f(x_1, x_2, \ldots, x_n) \rightarrow y`, calling :math:`grad(f)(x_1, x_2, \ldots, x_n)`
returns a tuple of partial derivatives :math:`\left(\frac{\partial y}{\partial x_1}, \frac{\partial y}{\partial x_2}, \ldots, \frac{\partial y}{\partial x_n}\right)`
evaluated at the given input values.

Basic Usage
^^^^^^^^^^^

The following example computes the gradient of a simple squaring function:

.. testcode::

    import warp as wp
    import numpy as np

    @wp.func
    def square(x: float):
        return x * x

    @wp.kernel(enable_backward=False)
    def compute_gradient(x: wp.array[float], grad_x: wp.array[float]):
        tid = wp.tid()
        # Compute d(x^2)/dx = 2*x at each point
        grad_x[tid] = wp.grad(square)(x[tid])

    N = 3
    x_np = np.arange(N, dtype=np.float32)
    x = wp.array(x_np, dtype=float)
    grad_x = wp.zeros(N, dtype=float)

    wp.launch(compute_gradient, dim=N, inputs=[x, grad_x])

    print(f"grad_x = {grad_x.numpy()}")

.. testoutput::

    grad_x = [0. 2. 4.]

For functions with multiple inputs, ``wp.grad()`` returns a tuple of gradients:

.. testcode::

    import warp as wp
    import numpy as np

    @wp.kernel(enable_backward=False)
    def compute_atan2_gradients(
        y: wp.array[float],
        x: wp.array[float],
        grad_y: wp.array[float],
        grad_x: wp.array[float],
    ):
        tid = wp.tid()
        # wp.atan2(y, x) has two inputs, so grad returns (d/dy, d/dx)
        dy, dx = wp.grad(wp.atan2)(y[tid], x[tid])
        grad_y[tid] = dy
        grad_x[tid] = dx

    N = 3
    x_np = np.arange(N, dtype=np.float32)
    x = wp.array(x_np, dtype=float)
    y = wp.ones(N, dtype=float)
    grad_y = wp.zeros(N, dtype=float)
    grad_x = wp.zeros(N, dtype=float)

    wp.launch(compute_atan2_gradients, dim=N, inputs=[y, x, grad_y, grad_x])

    print(f"grad_y = {grad_y.numpy()}")
    print(f"grad_x = {grad_x.numpy()}")

.. testoutput::

    grad_y = [0.  0.5 0.4]
    grad_x = [-1.  -0.5 -0.2]

The gradient wrapper can also be stored in a variable and called later:

.. code-block:: python

    @wp.kernel(enable_backward=False)
    def example_kernel(x: wp.array[float], grad_x: wp.array[float]):
        tid = wp.tid()
        grad_square = wp.grad(square)
        grad_x[tid] = grad_square(x[tid])

Usage Contexts
^^^^^^^^^^^^^^

:func:`grad()` can be used in the following contexts:

1. **Warp kernels** (``@wp.kernel``): Computes gradients during the forward pass. The gradient
   call itself does not participate in automatic differentiation—if the kernel has
   ``enable_backward=True``, the :func:`grad()` call will be treated as a constant in the
   backward pass (no gradients will flow through it) and a warning will be issued.

2. **Warp functions** (``@wp.func``): Same behavior as in kernels. The gradient is computed
   during the forward pass and does not participate in automatic differentiation.

3. **Custom gradient functions** (``@wp.func_grad``): :func:`grad()` can be used inside custom
   gradient definitions to compose gradients. In this context, the computed gradients do
   participate in the backward pass since the custom gradient function itself is the adjoint.

Example: Using ``grad()`` in a Custom Gradient
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following example defines a ``safe_cbrt`` function with a custom gradient that avoids
division by zero. The custom gradient uses ``wp.grad(wp.cbrt)`` to obtain the standard
cube root gradient:

.. testcode::

    import warp as wp
    import numpy as np

    @wp.func
    def safe_cbrt(x: float):
        return wp.cbrt(x)

    @wp.func_grad(safe_cbrt)
    def adj_safe_cbrt(x: float, adj_ret: float):
        # Only propagate gradient if x != 0 to avoid inf
        if x != 0.0:
            wp.adjoint[x] += wp.grad(wp.cbrt)(x) * adj_ret

    @wp.kernel
    def safe_cbrt_kernel(x: wp.array[float], y: wp.array[float]):
        tid = wp.tid()
        y[tid] = safe_cbrt(x[tid])

    N = 3
    x_np = np.arange(N, dtype=np.float32)
    x = wp.array(x_np, dtype=float, requires_grad=True)
    y = wp.zeros_like(x, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch(safe_cbrt_kernel, dim=N, inputs=[x, y])

    tape.backward(grads={y: wp.ones_like(y)})

    print(f"x.grad = {x.grad.numpy()}")

.. testoutput::

    x.grad = [0.         0.33333334 0.20998684]

This pattern is useful when you want to modify or guard the gradient computation while
reusing the gradients of existing functions.

Limitations
^^^^^^^^^^^

- **Single-output functions only**: :func:`grad()` currently only supports functions with a
  single return value. Functions that return multiple values are not yet supported.

- **Cannot be called from Python**: The :func:`grad()` wrapper can only be called inside Warp
  kernels or functions. Attempting to call it from Python will raise a ``RuntimeError``.

- **Forward-only in regular code**: When used in regular ``@wp.func`` or ``@wp.kernel`` code,
  the gradient computation is forward-only and does not participate in reverse-mode automatic
  differentiation. Only when used inside ``@wp.func_grad`` functions does :func:`grad()`
  contribute to the backward pass.


Debugging Gradients
###################

.. currentmodule:: warp.autograd
    
Warp provides utility functions to evaluate the partial Jacobian matrices for input/output argument pairs given to kernel launches.
:func:`jacobian` computes the Jacobian matrix of a Warp kernel, or any Python function calling Warp kernels and having Warp arrays as inputs and outputs, using Warp's automatic differentiation engine.
:func:`jacobian_fd` computes the Jacobian matrix of a kernel or a function using finite differences.
:func:`gradcheck` compares the Jacobian matrices computed by the autodiff engine and finite differences to measure the accuracy of the gradients.
:func:`jacobian_plot` visualizes the Jacobian matrices returned by the :func:`jacobian` and :func:`jacobian_fd` functions.


Example usage
^^^^^^^^^^^^^

.. code-block:: python

    import warp as wp
    import warp.autograd

    @wp.kernel
    def my_kernel(
        a: wp.array[float], b: wp.array[wp.vec3],
        out1: wp.array[wp.vec2], out2: wp.array[wp.quat],
    ):
        tid = wp.tid()
        ai, bi = a[tid], b[tid]
        out1[tid] = wp.vec2(ai * wp.length(bi), -ai * wp.dot(bi, wp.vec3(0.1, 1.0, -0.1)))
        out2[tid] = wp.normalize(wp.quat(ai, bi[0], bi[1], bi[2]))

    a = wp.array([2.0, -1.0], dtype=wp.float32, requires_grad=True)
    b = wp.array([wp.vec3(3.0, 1.0, 2.0), wp.vec3(-4.0, -1.0, 0.0)], dtype=wp.vec3, requires_grad=True)
    out1 = wp.zeros(2, dtype=wp.vec2, requires_grad=True)
    out2 = wp.zeros(2, dtype=wp.quat, requires_grad=True)

    # compute the Jacobian matrices for all input/output pairs of the kernel using the autodiff engine
    jacs = wp.autograd.jacobian(
        my_kernel, dim=len(a), inputs=[a, b], outputs=[out1, out2],
        plot_jacobians=True)

.. image:: ../img/kernel_jacobian_ad.svg

The ``jacs`` dictionary contains the Jacobian matrices as Warp arrays for all input/output pairs of the kernel.
The ``plot_jacobians`` argument visualizes the Jacobian matrices using the :func:`jacobian_plot` function.
The subplots show the Jacobian matrices for each input (column) and output (row) pair.
The major (thick) gridlines in these image plots separate the array elements of the respective Warp arrays. Since the kernel arguments ``b``, ``out1``, and ``out2`` are Warp arrays with vector-type elements,
the minor (thin, dashed) gridlines for the corresponding subplots indicate the vector elements.


Checking the gradient accuracy using the :func:`gradcheck` function:

.. code-block:: python

    passed = wp.autograd.gradcheck(
        my_kernel, dim=len(a), inputs=[a, b], outputs=[out1, out2],
        plot_relative_error=False, plot_absolute_error=False,
        raise_exception=False, show_summary=True)

    assert passed

Output:
   
   .. list-table:: 
      :header-rows: 1
   
      * - Input
        - Output
        - Max Abs Error
        - Max Rel Error
        - Pass
      * - a
        - out1
        - 1.5134811e-03
        - 4.0449476e-04
        - .. raw:: html
   
            <span style="color: green;">PASS</span>
      * - a
        - out2
        - 1.1073798e-04
        - 1.4098687e-03
        - .. raw:: html
   
            <span style="color: green;">PASS</span>
      * - b
        - out1
        - 9.8955631e-04
        - 4.6023726e-03
        - .. raw:: html
   
            <span style="color: green;">PASS</span>
      * - b
        - out2
        - 3.3494830e-04
        - 1.2789593e-02
        - .. raw:: html
   
            <span style="color: green;">PASS</span>
   
   .. raw:: html
   
       <span style="color: green;">Gradient check for kernel my_kernel passed</span>


Instead of evaluating Jacobians for all inputs and outputs of a kernel, we can also limit the computation to a specific subset of input/output pairs::

    jacs = wp.autograd.jacobian(
        my_kernel, dim=len(a), inputs=[a, b], outputs=[out1, out2],
        plot_jacobians=True,
        # select which input/output pairs to compute the Jacobian for
        input_output_mask=[("a", "out1"), ("b", "out2")],
        # limit the number of dimensions to query per output array
        max_outputs_per_var=5,
    )

.. image:: ../img/kernel_jacobian_ad_subset.svg

The returned Jacobian matrices are now limited to the input/output pairs specified in the ``input_output_mask`` argument.
Furthermore, we limited the number of dimensions to evaluate the gradient for to 5 per output array using the ``max_outputs_per_var`` argument.
The corresponding non-evaluated Jacobian elements are set to ``NaN``.

Furthermore, it is possible to check the gradients of multiple kernels recorded on a :class:`Tape <warp.Tape>`
via the :func:`gradcheck_tape` function. Here, the inputs and outputs of the kernel launches are used to compute the Jacobian matrices for each kernel launch and compare them with finite differences::

    tape = wp.Tape()
    with tape:
        wp.launch(my_kernel_1, dim=len(a), inputs=[a, b], outputs=[out1, c])
        wp.launch(my_kernel_2, dim=len(c), inputs=[c], outputs=[out2])

    passed = wp.autograd.gradcheck_tape(tape, raise_exception=False, show_summary=True)

    assert passed

.. _visualizing_computation_graphs:

Visualizing Computation Graphs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: warp

Computing gradients via automatic differentiation can be error-prone, where arrays sometimes miss the ``requires_grad`` setting, or the wrong arrays are passed between kernels. To help debug gradient computations, Warp provides a
:meth:`Tape.visualize` method that generates a graph visualization of the kernel launches recorded on the tape in the `GraphViz <https://graphviz.org/>`_ dot format.
The visualization shows how the Warp arrays are used as inputs and outputs of the kernel launches.

Example usage::

    import warp as wp


    @wp.kernel
    def add(a: wp.array[float], b: wp.array[float], c: wp.array[float]):
        tid = wp.tid()
        c[tid] = a[tid] + b[tid]


    tape = wp.Tape()

    a = wp.array([2.0], dtype=wp.float32)
    b = wp.array([3.0], dtype=wp.float32, requires_grad=True)
    c = wp.array([4.0], dtype=wp.float32)
    d = c
    e = wp.array([5.0], dtype=wp.float32, requires_grad=True)

    result = wp.zeros(1, dtype=wp.float32, requires_grad=True)

    with tape:
        wp.launch(add, dim=1, inputs=[b, e], outputs=[a])

        # ScopedTimer registers itself as a scope on the tape
        with wp.ScopedTimer("Adder"):

            # we can also manually record scopes
            tape.record_scope_begin("Custom Scope")
            wp.launch(add, dim=1, inputs=[a, b], outputs=[c])
            tape.record_scope_end()

            wp.launch(add, dim=1, inputs=[d, a], outputs=[result])


    tape.visualize(
        filename="tape.dot",
        array_labels={a: "a", b: "b", c: "c", e: "e", result: "result"},
    )

This will generate a file `tape.dot` that can be visualized using the `GraphViz <https://graphviz.org/>`_ toolset:

.. code-block:: bash

    dot -Tsvg tape.dot -o tape.svg

The resulting SVG image can be rendered in a web browser:

.. image:: ../img/tape.svg

The graph visualization shows the kernel launches as grey boxes with the ports below them indicating the input and output arguments. Arrays 
are shown as ellipses, where gray ellipses indicate arrays that do not require gradients, and green ellipses indicate arrays that have ``requires_grad=True``.

In the example above we can see that the array ``c`` does not have its ``requires_grad`` flag set, which means gradients will not be propagated through this path.

.. note::
    Arrays can be labeled with custom names using the ``array_labels`` argument to the ``tape.visualize()`` method.

.. _array_overwrite_tracking:

Array Overwrite Tracking
^^^^^^^^^^^^^^^^^^^^^^^^^

It is a common mistake to inadvertently overwrite an array that participates in the computation graph. For example:

.. code-block:: python

    with wp.Tape() as tape:

        # step 1
        wp.launch(compute_forces, dim=n, inputs=[pos0, vel0], outputs=[force])
        wp.launch(simulate, dim=n, inputs=[pos0, vel0, force], outputs=[pos1, vel1])

        # step 2 (error, we are overwriting previous forces)
        wp.launch(compute_forces, dim=n, inputs=[pos1, vel1],  outputs=[force]) 
        wp.launch(simulate, dim=n, inputs=[pos1, vel1, force], outputs=[pos2, vel2])

        # compute loss
        wp.launch(compute_loss, dim=n, inputs=[pos2], outputs=[loss])

    tape.backward(loss)

Running the tape backwards will incorrectly compute the gradient of the loss with respect to ``pos0`` and ``vel0``, because ``force`` is overwritten in the second simulation step.
The adjoint of ``force`` with respect to ``pos1`` and ``vel1`` will be correct, because the stored value of ``force`` from the forward pass is still correct, but the adjoint of
``force`` with respect to ``pos0`` and ``vel0`` will be incorrect, because the ``force`` value used in this calculation was calculated in step 2, not step 1. The solution is to allocate
two force arrays, ``force0`` and ``force1``, so that we are not overwriting data that participates in the computation graph.

This sort of problem boils down to a single pattern to be avoided: writing to an array after reading from it. This typically happens over consecutive kernel launches (A), but it might also happen within a single kernel (B).

A: Inter-Kernel Overwrite:

.. testcode::

    @wp.kernel
    def square_kernel(x: wp.array[float], y: wp.array[float]):
        tid = wp.tid()
        y[tid] = x[tid] * x[tid]


    @wp.kernel
    def overwrite_kernel(z: wp.array[float], x: wp.array[float]):
        tid = wp.tid()
        x[tid] = z[tid]


    @wp.kernel
    def loss_kernel(x: wp.array[float], loss: wp.array[float]):
        tid = wp.tid()
        wp.atomic_add(loss, 0, x[tid])


    a = wp.array(np.array([1.0, 2.0, 3.0]), dtype=float, requires_grad=True)
    b = wp.zeros_like(a)
    c = wp.array(np.array([-1.0, -2.0, -3.0]), dtype=float, requires_grad=True)
    loss = wp.zeros(1, dtype=float, requires_grad=True)

    tape = wp.Tape()
    with tape:
        wp.launch(square_kernel, a.shape, inputs=[a], outputs=[b])
        wp.launch(overwrite_kernel, c.shape, inputs=[c], outputs=[a])
        wp.launch(loss_kernel, a.shape, inputs=[b, loss])

    tape.backward(loss)

    print(a.grad)

The output of the above code produces incorrect gradients for ``a``:

.. testoutput::

    [-2. -4. -6.]

If the ``overwrite_kernel`` launch were removed, we would get the correct result
for ``a.grad`` of ``[2. 4. 6.]``.

B: Intra-Kernel Overwrite:

.. testcode::

    @wp.kernel
    def readwrite_kernel(a: wp.array[float], b: wp.array[float]):
        tid = wp.tid()
        b[tid] = a[tid] * a[tid]
        a[tid] = 1.0

    @wp.kernel
    def loss_kernel(x: wp.array[float], loss: wp.array[float]):
        tid = wp.tid()
        wp.atomic_add(loss, 0, x[tid])

    a = wp.array(np.array([1.0, 2.0, 3.0]), dtype=float, requires_grad=True)
    b = wp.zeros_like(a)
    loss = wp.zeros(1, dtype=float, requires_grad=True)

    tape = wp.Tape()
    with tape:
        wp.launch(readwrite_kernel, dim=a.shape, inputs=[a, b])
        wp.launch(loss_kernel, a.shape, inputs=[b, loss])

    tape.backward(loss)

    print(a.grad)

The above code produces the incorrect output:

.. testoutput::

    [2. 2. 2.]

If ``a[tid] = 1.0`` were removed, we would get the correct result for ``a.grad``
of ``[2. 4. 6.]``.

If ``wp.config.verify_autograd_array_access = True`` is set, Warp will automatically detect and report array overwrites, covering the above two cases as well as other problematic configurations.
It does so by flagging which kernel array arguments are read from and/or written to in each kernel function during compilation. At runtime, if an array is passed to a kernel argument marked with a read flag,
it is marked as having been read from. Later, if the same array is passed to a kernel argument marked with a write flag, a warning is printed
(recall the pattern we wish to avoid: *write* after *read*).

.. note::
    Setting ``wp.config.verify_autograd_array_access = True`` will disable kernel caching and force the current module to rebuild.

.. note::
    This feature does not yet support arrays packed in Warp structs.

If you make use of :py:meth:`Tape.record_func` in your graph (and so provide your own adjoint callback), be sure to also call :py:meth:`array.mark_write()` and :py:meth:`array.mark_read()`, which will manually mark your arrays as having been written to or read from.

.. _limitations_and_workarounds:

Limitations and Workarounds
###########################

Warp uses a source-code transformation approach to auto-differentiation.
In this approach, the backwards pass must keep a record of intermediate values computed during the forward pass.
This imposes some restrictions on what kernels can do if they are to remain differentiable.

.. _in_place_math:

In-Place Math Operations
^^^^^^^^^^^^^^^^^^^^^^^^

In-place addition and subtraction can be used in kernels participating in the backward pass, e.g.

.. testcode::

    @wp.kernel
    def inplace(a: wp.array[float], b: wp.array[float]):
        i = wp.tid()

        a[i] -= b[i]


    a = wp.full(10, value=10.0, dtype=float, requires_grad=True)
    b = wp.full(10, value=2.0, dtype=float, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch(inplace, a.shape, inputs=[a, b])

    tape.backward(grads={a: wp.ones_like(a)})

    print(f"a.grad = {a.grad}")
    print(f"b.grad = {b.grad}")

The code produces the expected output:

.. testoutput::

    a.grad = [1. 1. 1. 1. 1. 1. 1. 1. 1. 1.]
    b.grad = [-1. -1. -1. -1. -1. -1. -1. -1. -1. -1.]

In-place multiplication and division are *not* supported and incorrect results will be obtained in the backward pass.
A warning will be emitted during code generation if ``wp.config.log_level = wp.LOG_DEBUG``.

Vector, Matrix, and Quaternion Component Assignment
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Within a kernel, assigning a value to a locally defined vector, matrix, or quaternion component is differentiable, with one
important caveat: each component may only be assigned a value once (not including default initialization). Each component may
then be safely updated with in-place addition or subtraction (``+=`` or ``-=``) operations, but direct re-assignment (``=``)
will invalidate gradient computations related to the vector, matrix, or quaternion.

.. _dynamic_loops:

Dynamic Loops
^^^^^^^^^^^^^
Currently, dynamic loops are not replayed or unrolled in the backward pass, meaning intermediate values that are
meant to be computed in the loop and may be necessary for adjoint calculations are not updated.

In the following example, the correct gradient is computed because the ``x`` array adjoints do not depend on intermediate values of ``sum``:

.. testcode::

    @wp.kernel
    def dynamic_loop_sum(x: wp.array[float], loss: wp.array[float], iters: int):
        sum = float(0.0)

        for i in range(iters):
            sum += x[i]

        wp.atomic_add(loss, 0, sum)


    iters = 3
    x = wp.full(shape=iters, value=1.0, dtype=float, requires_grad=True)
    loss = wp.zeros(1, dtype=float, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch(dynamic_loop_sum, dim=1, inputs=[x, loss, iters])

    tape.backward(loss)

    print(x.grad)

This results in the expected output:

.. testoutput::

    [1. 1. 1.]

In contrast, in this example, the ``x`` array adjoints do depend on intermediate values of ``prod``
(``adj_x[i] = adj_prod[i+1] * prod[i]``) so the gradients are not correctly computed:

.. testcode::

    @wp.kernel
    def dynamic_loop_mult(x: wp.array[float], loss: wp.array[float], iters: int):
        prod = float(1.0)

        for i in range(iters):
            prod *= x[i]

        wp.atomic_add(loss, 0, prod)


    iters = 3
    x = wp.full(shape=iters, value=2.0, dtype=float, requires_grad=True)
    loss = wp.zeros(1, dtype=float, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch(dynamic_loop_mult, dim=1, inputs=[x, loss, iters])

    tape.backward(loss)

    print(x.grad)

This code produces incorrect gradients instead of ``[4. 4. 4.]``:

.. testoutput::

    [32.  8.  2.]

We can fix the latter case by switching to a static loop (e.g. replacing ``range(iters)`` with ``range(3)``). Static loops are
automatically unrolled if the number of loop iterations is less than or equal to the ``max_unroll`` parameter set in :const:`wp.config <config>`
or at the module level with ``wp.set_module_options({"max_unroll": N})``, and so intermediate values in the loop are individually stored.
This also applies to loops containing ``continue``.
But in scenarios where this is not possible, you may consider allocating additional memory to store intermediate values in the dynamic loop.
For example, we can fix the above case like so:

.. testcode::

    @wp.kernel
    def dynamic_loop_mult(x: wp.array[float], prods: wp.array[float], loss: wp.array[float], iters: int):
        for i in range(iters):
            prods[i + 1] = x[i] * prods[i]

        wp.atomic_add(loss, 0, prods[iters])


    iters = 3
    x = wp.full(shape=iters, value=2.0, dtype=float, requires_grad=True)
    prods = wp.full(shape=(iters + 1), value=1.0, dtype=float, requires_grad=True)
    loss = wp.zeros(1, dtype=float, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch(dynamic_loop_mult, dim=1, inputs=[x, prods, loss, iters])

    tape.backward(loss)

    print(x.grad)

Now, we get the expected gradients:

.. testoutput::

    [4. 4. 4.]

Even if an array's adjoints do not depend on `intermediate` local values in a dynamic loop, it may be that
the `final` value of a local variable is necessary for the adjoint computation. Consider the following scenario:

.. testcode::

    @wp.kernel
    def dynamic_loop_sum(x: wp.array[float], weights: wp.array[float], loss: wp.array[float], iters: int):
        sum = float(0.0)
        norm = float(0.0)

        for i in range(iters):
            w = weights[i]
            norm += w
            sum += x[i] * w

        l = sum / norm
        wp.atomic_add(loss, 0, l)


    iters = 3
    x = wp.full(shape=iters, value=1.0, dtype=float, requires_grad=True)
    weights = wp.full(shape=iters, value=1.0, dtype=float, requires_grad=True)
    loss = wp.zeros(1, dtype=float, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch(dynamic_loop_sum, dim=1, inputs=[x, weights, loss, iters])

    tape.backward(loss)

    print(x.grad)

This code produces the incorrect output:

.. testoutput::

    [inf inf inf]

In the backward pass, when computing the adjoint for ``sum``, which is used to compute the adjoint for the ``x`` array, there is a division by zero:
``norm`` is not recomputed in the backward pass because dynamic loops are not replayed. This means that ``norm`` is 0.0 at the start of the adjoint calculation
rather than the value computed in the forward pass, 3.0.

There is a workaround for this case. During the backward pass, Warp skips dynamic loops in the kernel body, but it replays calls to Warp functions.
Replaying a function call runs the function again, including any dynamic loop it contains, and recomputes its return values. We can therefore move the loop
into a Warp function that returns the accumulated values and keep the division in the kernel:

.. testcode::

    @wp.func
    def weighted_sum(x: wp.array[float], weights: wp.array[float], iters: int):
        sum = float(0.0)
        norm = float(0.0)

        for i in range(iters):
            w = weights[i]
            norm += w
            sum += x[i] * w

        return sum, norm


    @wp.kernel
    def dynamic_loop_sum(x: wp.array[float], weights: wp.array[float], loss: wp.array[float], iters: int):
        sum, norm = weighted_sum(x, weights, iters)

        l = sum / norm
        wp.atomic_add(loss, 0, l)


    iters = 3
    x = wp.full(shape=iters, value=1.0, dtype=float, requires_grad=True)
    weights = wp.full(shape=iters, value=1.0, dtype=float, requires_grad=True)
    loss = wp.zeros(1, dtype=float, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch(dynamic_loop_sum, dim=1, inputs=[x, weights, loss, iters])

    tape.backward(loss)

    print(x.grad)

Now, the above code produces the expected results:

.. testoutput::

    [0.33333334 0.33333334 0.33333334]

The backward pass handles ``weighted_sum()`` in two stages. It first replays the original function to recompute its return values. It then runs the
function's generated adjoint to propagate gradients to ``x`` and ``weights``. In detail:

1. Warp calls ``weighted_sum()`` again while replaying the kernel. The function runs its dynamic loop and recomputes the final values of ``sum`` and
   ``norm``. The kernel's reverse sweep then reads these values where it needs them: the adjoint of the division ``l = sum / norm`` evaluates
   :math:`\partial l / \partial \mathrm{sum} = 1 / \mathrm{norm}` and :math:`\partial l / \partial \mathrm{norm} = -\mathrm{sum} / \mathrm{norm}^2`
   with the recomputed values, producing correct adjoints of ``sum`` and ``norm``.
2. Warp runs the generated adjoint of ``weighted_sum()`` to propagate those adjoints into ``x`` and ``weights``. The adjoint rebuilds the function's local
   variables by re-executing its statements, with one exception: it never runs the dynamic loop forward, so the accumulators stay at their pre-loop values
   (here, 0.0) instead of their final sums. The adjoint does iterate over the loop range, but backward and only to apply the adjoint of each statement in
   the loop body. That is enough here because the adjoint of ``sum += x[i] * w`` needs only ``w`` (recomputed each iteration from ``weights``) and the
   adjoint of ``sum``, never the value of ``sum`` itself.

This limits the workaround in two ways:

* Warp can differentiate simple ``+=`` and ``-=`` accumulations inside the loop because their adjoints do not depend on intermediate accumulator values.
  Other operations inside the loop body remain subject to the restrictions described earlier in this section.
* After the loop, the function's adjoint differentiates any use of an accumulator at its pre-loop value. Operations whose derivatives do not depend on the
  accumulated value, such as scaling by a constant, still produce correct gradients inside the function. Operations whose derivatives do need the final
  value, such as the division ``sum / norm``, must be performed in the caller, where the replayed call provides the correct values.

To illustrate the second limitation, suppose we instead perform the division inside the Warp function:

.. testcode::

    @wp.func
    def weighted_mean(x: wp.array[float], weights: wp.array[float], iters: int):
        sum = float(0.0)
        norm = float(0.0)

        for i in range(iters):
            w = weights[i]
            norm += w
            sum += x[i] * w

        return sum / norm


    @wp.kernel
    def dynamic_loop_divide(x: wp.array[float], weights: wp.array[float], loss: wp.array[float], iters: int):
        l = weighted_mean(x, weights, iters)

        wp.atomic_add(loss, 0, l)


    iters = 3
    x = wp.full(shape=iters, value=1.0, dtype=float, requires_grad=True)
    weights = wp.full(shape=iters, value=1.0, dtype=float, requires_grad=True)
    loss = wp.zeros(1, dtype=float, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch(dynamic_loop_divide, dim=1, inputs=[x, weights, loss, iters])

    tape.backward(loss)

    print(x.grad)

The forward pass computes the correct loss, but the adjoint of the division is evaluated with ``norm`` still at its pre-loop value of 0.0, producing incorrect
gradients:

.. testoutput::

    [inf inf inf]

The pre-loop value read by the adjoint is not necessarily zero, so this failure is not always as visible as an ``inf``: the backward pass may instead
produce zeros or finite but incorrect gradients. As a rule, return the raw accumulated values from the function and move any operation whose derivative
depends on them to the caller.

.. toctree::
   :hidden:
   :titlesonly:

   forward_mode_jets
