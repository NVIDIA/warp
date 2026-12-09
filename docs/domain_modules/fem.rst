FEM Toolkit
===========

.. currentmodule:: warp.fem
.. py:currentmodule:: warp.fem

The :mod:`warp.fem` module is designed to facilitate solving physical systems described as differential 
equations. For example, it can solve PDEs for diffusion, convection, fluid flow, and elasticity problems 
using finite-element-based (FEM) Galerkin methods and allows users to quickly experiment with various FEM
formulations and discretization schemes.

Integrands
----------

The core functionality of the FEM toolkit is the ability to integrate constant, linear, and bilinear forms 
over various domains and using arbitrary interpolation basis.

The main mechanism is the :py:func:`.integrand` decorator, for instance: ::

    @integrand
    def linear_form(
        s: Sample,
        domain: Domain,
        v: Field,
    ):
        x = domain(s)
        return v(s) * wp.max(0.0, 1.0 - wp.length(x))


    @integrand
    def diffusion_form(s: Sample, u: Field, v: Field, nu: float):
        return nu * wp.dot(
            grad(u, s),
            grad(v, s),
        )

Integrands are normal Warp kernels, meaning that they may contain arbitrary Warp functions. 
However, they accept a few special parameters:

  - :data:`.Sample` contains information about the current integration sample point, such as the element index and coordinates in element.
  - :class:`.Field` designates an abstract field, which will be replaced at call time by the actual field type such as a discrete field, :class:`.field.TestField` or :class:`.field.TrialField` defined over some :class:`.FunctionSpace`,
    an :class:`.ImplicitField` wrapping an arbitrary function, or any other of the available :ref:`Fields`.
    A field `u` can then be evaluated at a given sample `s` using the usual call operator as ``u(s)``.
    Several other operators are available, such as the gradient :obj:`.grad`; see the :ref:`Operators` section.
  - :class:`.Domain` designates an abstract integration domain. Evaluating a domain at a sample `s` as ``domain(s)`` yields the corresponding world position, 
    and several operators are also provided domains, for example evaluating the normal at a given sample: ::
    
            @integrand
            def boundary_form(
                s: Sample,
                domain: Domain,
                u: Field,
            ):
                nor = normal(domain, s)
                return wp.dot(u(s), nor)

Integrands cannot be used directly with :func:`warp.launch`, but must be called through :func:`.integrate` or :func:`.interpolate` instead.
The :data:`.Sample` and :class:`.Domain` arguments of the root integrand (`integrand` parameter passed to :func:`integrate` or :func:`interpolate` call) will get automatically populated.
:class:`.Field` arguments must be passed as a dictionary in the `fields` parameter of the launcher function, and all other standard Warp types arguments must be
passed as a dictionary in the `values` parameter of the launcher function, for instance: ::
    
    integrate(diffusion_form, fields={"u": trial, "v": test}, values={"nu": viscosity})


Quadrature
----------

:class:`.RegularQuadrature` integrates polynomials of degree up to ``order`` exactly on each reference element.
On tetrahedra, it uses tabulated rules with positive weights and interior points, up to order 10:

- ``family="xiao_gimbutas"`` (default) uses the fewest points
  (`Xiao and Gimbutas, 2010 <https://doi.org/10.1016/j.camwa.2009.10.027>`__);
- ``family="witherden_vincent"`` is fully symmetric under vertex permutations, at the cost of a few more points
  (`Witherden and Vincent, 2015 <https://arxiv.org/abs/1409.1865>`__).

=======================  =  =  =  ==  ==  ==  ==  ==  ==  ==
Order                    1  2  3  4   5   6   7   8   9   10
=======================  =  =  =  ==  ==  ==  ==  ==  ==  ==
``"xiao_gimbutas"``      1  4  6  11  14  23  31  43  56  73
``"witherden_vincent"``  1  4  8  14  14  24  35  46  59  81
=======================  =  =  =  ==  ==  ==  ==  ==  ==  ==

.. code-block:: python

    quadrature = fem.RegularQuadrature(fem.Cells(geo), order=5, family="witherden_vincent")

Passing a :class:`.Polynomial` family instead selects a collapsed tensor-product rule.


Basic Workflow
--------------

The typical steps for solving a linearized PDE with :mod:`warp.fem` are as follow:

 - Define a :class:`.Geometry` (grid, mesh, etc). At the moment, 2D and 3D regular grids, NanoVDB volumes, and triangle, quadrilateral, tetrahedron and hexahedron unstructured meshes are supported.
 - Define one or more :class:`.FunctionSpace`, by equipping the geometry elements with shape functions. See :func:`.make_polynomial_space`. At the moment, continuous/discontinuous Lagrange (:math:`P_{k[d]}, Q_{k[d]}`) and Serendipity (:math:`S_k`) shape functions of order :math:`k \leq 3` are supported, as well as linear Nédélec (first kind) and Raviart-Thomas vector-valued shape functions. B-spline shape functions (:math:`B_k`, :math:`k \leq 3`) are also available for grid-based geometries.
 - Define an integration domain, for instance the geometry's cells (:class:`.Cells`) or boundary sides (:class:`.BoundarySides`).
 - Integrate linear forms to build the system's right-hand-side. Define a test function over the function space using :func:`.make_test`,
   a :class:`.Quadrature` formula (or let the module choose one based on the function space degree), and call :func:`.integrate` with the linear form integrand.
   The result is a :class:`warp.array` containing the integration result for each of the function space degrees of freedom.
 - Integrate bilinear forms to build the system's left-hand-side. Define a trial function over the function space using :func:`.make_trial`,
   then call :func:`.integrate` with the bilinear form integrand.
   The result is a :class:`warp.sparse.BsrMatrix` containing the integration result for each pair of test and trial function space degrees of freedom.
   Note that the trial and test functions do not have to be defined over the same function space, so that Mixed FEM is supported.
 - Solve the resulting linear system using the solver of your choice, for instance one of the built-in :ref:`iterative-linear-solvers`.


The following excerpt from the introductory example ``warp/examples/fem/example_diffusion.py`` outlines this procedure:

.. code-block:: python

    # Grid geometry
    geo = Grid2D(res=wp.vec2i(resolution))

    # Scalar function space
    scalar_space = make_polynomial_space(geo, degree=degree)

    # Right-hand-side (forcing term)
    domain = Cells(geometry=geo)
    test = make_test(space=scalar_space, domain=domain)
    rhs = integrate(linear_form, fields={"v": test})

    # Diffusion form
    trial = make_trial(space=scalar_space, domain=domain)
    matrix = integrate(diffusion_form, fields={"u": trial, "v": test}, values={"nu": viscosity})

    # Boundary conditions on Y sides
    boundary = BoundarySides(geo)
    bd_test = make_test(space=scalar_space, domain=boundary)
    bd_trial = make_trial(space=scalar_space, domain=boundary)
    bd_matrix = integrate(
        y_boundary_projector_form, fields={"u": bd_trial, "v": bd_test}, assembly="nodal"
    )

    # Assemble linear system (add diffusion and boundary condition matrices)
    matrix += bd_matrix * boundary_strength

    # Solve linear system using Conjugate Gradient
    x = wp.zeros_like(rhs)
    bsr_cg(matrix, b=rhs, x=x)


.. note::
    The :func:`.integrate` function does not check that the passed integrands are actually linear or bilinear forms; it is up to the user to ensure that they are.
    To solve non-linear PDEs, one can use an iterative procedure and pass the current value of the studied function :class:`.DiscreteField` argument to the integrand, in which
    arbitrary operations are permitted. However, the result of the form must remain linear in the test and trial fields. 
    This strategy is demonstrated in the ``example_mixed_elasticity.py`` example.

Matrix-free operators
---------------------

Iterative solvers only need the products of a bilinear form with vectors. With ``assembly="matrix_free"``,
:func:`.integrate` returns a :class:`warp.optim.linear.LinearOperator` instead of a :class:`warp.sparse.BsrMatrix`:
the integrand is evaluated once at each quadrature point, and each product sums these values against the test and
trial shape functions without forming the matrix. This saves memory and assembly time for high-order spaces, whose
matrices have many nonzeros per row:

.. code-block:: python

    operator = integrate(
        diffusion_form, fields={"u": trial, "v": test}, values={"nu": viscosity}, assembly="matrix_free"
    )

    x = wp.zeros_like(rhs)
    wp.optim.linear.cg(operator, b=rhs, x=x)

The operator has the same shape and accepts the same vectors as the matrix that ``assembly="dispatch"`` would
assemble, and the integrand has the same restrictions. Operators keep the quadrature point values, along with the
geometry, space, and quadrature in effect when they were built, so they must be rebuilt when any of those change.
An operator built during CUDA graph capture may only be used within that capture.

Differentiating an energy
-------------------------

Bind a valued field to test and trial directions to assemble variations from one
scalar energy integrand::

    @fem.integrand
    def energy(s: fem.Sample, u: fem.Field):
        value = u(s)
        return 0.5 * value * value + 0.25 * value * value * value * value

    residual = fem.integrate(
        energy, fields={"u": fem.bind(current, test=test)}, differentiation="jets"
    )
    tangent = fem.integrate(
        energy, fields={"u": fem.bind(current, test=test, trial=trial)}, differentiation="jets"
    )

The binding makes ``u(s)`` and supported field operators evaluate the current
field plus a multiple of each direction. ``test`` supplies residual rows and
``trial`` supplies tangent columns. For a mixed block, bind the test and trial
directions to separate valued fields in the same energy. Plain fields and
``values=`` arguments stay fixed. Geometry, quadrature points, and weights are
also held fixed during differentiation.

The ``differentiation=`` argument is required and selects how the derivatives
are computed:

- ``"jets"`` evaluates bound fields as forward-mode jets (see :func:`warp.JetSpace`),
  so the derivatives are exact up to rounding. The energy, and any ``@wp.func`` it
  calls with field values, must accept jets: annotate such arguments with ``Any``.
  Residuals support scalar, ``vec2``, ``vec3``, and 2x2, 3x3, 2x3, and 3x2 matrix
  field values; ``wp.ddot`` and
  ``wp.outer`` have no jet overloads, so write, for instance,
  ``wp.trace(wp.transpose(F) * F)`` instead of ``wp.ddot(F, F)``. Tangents use
  second-order jets (see :func:`warp.JetSpace2`), which support scalar, ``vec2``,
  and ``vec3`` values but not matrices, so tangents of energies of a vector field's
  gradient are not yet available with jets.
- ``"reverse_over_forward"`` computes the same exact residuals as ``"jets"``. Tangents
  evaluate the energy with first-order jets along a trial direction, and differentiate
  that directional derivative in reverse mode with :func:`warp.grad` with respect to the test
  directions. Only first-order jets are required, so tangents of energies of a vector
  field's gradient (matrix-valued operators) are supported. It takes no
  ``differentiation_options``. With dispatch assembly, one forward and reverse pass per
  local trial component yields a whole tangent column, and its cost is comparable to
  ``"jets"``. With generic assembly, one pass is needed per pair of element nodes, which is
  not faster than finite differences. Kernels default to ``enable_backward=False``.
  Because the reverse sweep runs inside the kernel, these tangents cannot be recorded on a
  :class:`warp.Tape`. They leave the gradient buffers of the arrays they read untouched.
- ``"finite_difference"`` uses centered differences and requires a ``test_step``
  option in ``differentiation_options``. Tangent matrices also require
  ``trial_step``; residual calls may omit it. The step sizes must be positive and
  should be chosen for the scale and precision of the energy. Second differences
  can lose accuracy through cancellation, especially with float32 fields::

      options = {"test_step": 0.01, "trial_step": 0.01}
      tangent = fem.integrate(
          energy, fields={"u": fem.bind(current, test=test, trial=trial)},
          differentiation="finite_difference", differentiation_options=options,
      )

All methods support generic and dispatch assembly, and pick dispatch by default
as for other forms. With dispatch, jets evaluate the energy once per quadrature
point, carrying derivatives along every local value and gradient component of the
test (and trial) functions, while finite differences evaluate it per pair of local
components rather than per pair of element nodes. Finite differences evaluate the
bound fields once per pair and reuse those values for all perturbed evaluations.
``assembly="nodal"`` is not supported for bound fields. Supply a quadrature explicitly for nonlinear
energies when the degree-based default is insufficient.

Introductory Examples
---------------------

:mod:`warp.fem` ships with a list of examples in the ``warp/examples/fem`` directory demonstrating how to solve classical model problems.

 - ``example_diffusion.py``: 2D diffusion with homogeneous Neumann and Dirichlet boundary conditions
     * ``example_diffusion_3d.py``: 3D variant of the diffusion problem
 - ``example_convection_diffusion.py``: 2D convection-diffusion using semi-Lagrangian advection
     * ``example_convection_diffusion_dg.py``: 2D convection-diffusion using Discontinuous Galerkin with upwind transport and Symmetric Interior Penalty
 - ``example_burgers.py``: 2D inviscid Burgers using Discontinuous Galerkin with upwind transport and slope limiter
 - ``example_stokes.py``: 2D incompressible Stokes flow using mixed :math:`P_k/P_{k-1}` or :math:`Q_k/P_{(k-1)d}` elements
 - ``example_navier_stokes.py``: 2D Navier-Stokes flow using mixed :math:`P_k/P_{k-1}` elements
 - ``example_mixed_elasticity.py``: 2D nonlinear elasticity using mixed continuous/discontinuous :math:`S_k/P_{(k-1)d}` elements
 - ``example_distortion_energy.py``: Parameterization of a 3D surface minimizing a 2D nonlinear distortion energy
 - ``example_energy_differentiation.py``: Assemble an energy, residual, and tangent from one integrand
 - ``example_magnetostatics.py``: 2D magnetostatics using a curl-curl formulation
 - ``example_elastic_shape_optimization.py``: Shape optimization of a 2D elastic cantilever beam 
 - ``example_darcy_ls_optimization.py``: Level-set-based optimization of a 2D Darcy flow
 - ``example_taylor_green.py``: 2D Taylor-Green vortex using mixed Taylor-Hood elements with semi-Lagrangian advection and BDF2 time integration
 - ``example_kelvin_helmholtz.py``: 2D Kelvin-Helmholtz instability using Discontinuous Galerkin for compressible Euler equations with Rusanov flux and positivity limiter
 - ``example_shallow_water.py``: 2D shallow water equations using Discontinuous Galerkin with Rusanov flux and positivity limiter
 - ``example_periodic_homogenization.py``: Effective conductivity of a periodic composite from periodic correctors on grids, triangle meshes, triangle meshes deformed to fit the inclusion, or conforming adaptive grids
 - ``example_apic_fluid_multi_env.py``: Colocated multi-environment Affine
   Particle-In-Cell (APIC) fluid simulation using environment-aware particle
   quadrature and batched pressure solves

Advanced Usages
---------------

High-order (curved) geometries
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

It is possible to convert any :class:`.Geometry` (grids and explicit meshes) into a curved, high-order variant by deforming them 
with an arbitrary-order displacement field using the :meth:`~.GeometryField.make_deformed_geometry` method. 
The process looks as follows::

   # Define a base geometry
   base_geo = fem.Grid3D(res=resolution)

   # Define a displacement field on the base geometry
   deformation_space = fem.make_polynomial_space(base_geo, degree=deformation_degree, dtype=wp.vec3)
   deformation_field = deformation_space.make_field()

   # Populate the field value by interpolating an expression
   fem.interpolate(deformation_field_expr, dest=deformation_field)

   # Construct the deformed geometry from the displacement field
   deform_geo = deformation_field.make_deformed_geometry()

   # Define new function spaces on the deformed geometry
   scalar_space = fem.make_polynomial_space(deformed_geo, degree=scalar_space_degree)

See ``example_deformed_geometry.py`` for a complete example.
It is also possible to define the deformation field from an :class:`ImplicitField`, as done in ``example_magnetostatics.py``.

.. _lookups:

Particle-based quadrature and position lookups
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The global :obj:`.lookup` and :obj:`.partition_lookup` operators allow generating a :data:`.Sample` from an arbitrary position; this is illustrated in 
the ``example_streamlines.py`` example for generating 3D streamlines by tracing through a velocity field.

.. note::
   Non-grid-based geometry types require building a Bounding Volume Hierarchy (BVH) acceleration structure for :obj:`.lookup` and similar operators to be functional.
   This can be done by calling :meth:`.Geometry.build_bvh` or passing ``build_bvh=True`` to the geometry constructor. 
   In case the geometry vertex positions are later modified, the BVH can be refit using :meth:`.Geometry.update_bvh`.

This operator is also leveraged by the :class:`.PicQuadrature` to provide a way to define Particle-In-Cell quadratures from a set of arbitrary particles,
making it possible to implement MPM-type methods.
The particles are automatically bucketed to the geometry cells when the quadrature is initialized.
For multi-environment geometries, position lookups are ambiguous unless the environment is specified.
Use :obj:`.lookup` with an explicit environment index in kernels, and pass ``env_indices`` to :class:`.PicQuadrature` when constructing it from world-space particle positions.
Calling :obj:`.lookup` without an environment index is supported only for single-environment geometries and raises an exception for multi-environment geometries.
Nonconforming fields also preserve the evaluation sample's environment when looking up values from a multi-environment backing field.
For unstructured mesh geometries, per-cell environment indices can be passed through the ``cell_env`` and ``env_count`` constructor arguments.
When a mesh BVH is built, ``cell_env`` is used as grouped BVH data so explicit-environment lookups only traverse that environment.
Mesh environment indices are metadata for lookup, particle binning, and environment-first partitioning; callers must still provide disconnected mesh topology for independent environments.
For GIMP (Generalized Interpolation Material Point) methods where particles can span multiple cells, 
:class:`.PicQuadrature` also accepts pre-computed cell indices, coordinates, and particle fractions as a tuple of 2D arrays.
This is illustrated by the ``example_stokes_transfer.py`` and ``example_apic_fluid.py`` examples.

Multi-environment geometries
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Multi-environment geometries can represent independent simulation environments in one FEM geometry, including environments that overlap in world space.
This is useful for reinforcement-learning workloads where many environments share the same kernels and data structures but must remain topologically disconnected.
Grid geometries expose this through an explicit environment count, sparse grid geometries pack all environments into a single NanoVDB volume, and mesh geometries can store per-cell environment indices with the ``cell_env`` and ``env_count`` constructor arguments.
Sparse grid builders generate hidden packed-grid offsets that keep environments from sharing packed-grid faces.
Custom sparse-grid ``env_offsets`` are an advanced override for callers that need deterministic packed NanoVDB coordinates, for example to match an externally built volume; custom offsets must preserve the same face-separation property.

When environments overlap spatially, position-based queries require the environment to be specified explicitly.
Use :obj:`.lookup` with an environment index in kernels, and pass ``env_indices`` to :class:`.PicQuadrature` when constructing particle quadrature from world-space particle positions.
Calling :obj:`.lookup` without an environment index is only valid for single-environment geometries.
For linear solves, pass ``environment_first=True`` to :func:`.make_space_partition` to reorder partition nodes by environment.
The resulting :class:`.SpacePartition` exposes ``env_offsets``, which can be passed as ``LinearOperator`` ``batch_offsets`` for scalar spaces so iterative linear solvers can solve each environment as an independent batch.
These offsets count partition nodes, not scalar coefficients; for vector- or block-valued fields, convert them to scalar coefficient offsets first.
See ``warp/examples/fem/example_apic_fluid_multi_env.py`` for a multi-environment APIC fluid example using ``PicQuadrature`` environment indices and batched pressure solves.

Nonconforming fields
^^^^^^^^^^^^^^^^^^^^

Fields defined on a given :class:`.Geometry` cannot be directly used for integrating over a distinct geometry; 
however, they may be wrapped in a :class:`.NonconformingField` for this purpose. 
This is leveraged by the ``example_nonconforming_contact.py`` to simulate contacting bodies that are discretized separately.

.. note::
   Currently :class:`.NonconformingField` does not support wrapping a trial field, so it is not yet possible to define
   bilinear forms over different geometries.

.. note::
   The mapping between the different geometries is position based, so a :class:`.NonconformingField` is not able to accurately capture discontinuous function spaces.
   Moreover, the integration domain must support the :obj:`.lookup` operator (see :ref:`lookups`).

Partitioning
^^^^^^^^^^^^

The FEM toolkit makes it possible to perform integration on a subset of the domain elements, 
possibly re-indexing degrees of freedom so that the linear system contains the local ones only.
This is useful for distributed computation (see ``warp/examples/fem/example_diffusion_mgpu.py``), or simply to limit the simulation domain to a subset of active cells (see ``warp/examples/fem/example_stokes_transfer.py``).

A partition of the simulation geometry can be defined using subclasses of :class:`.GeometryPartition`
such as :class:`.LinearGeometryPartition`  or :class:`.ExplicitGeometryPartition`.

Function spaces can then be partitioned according to the geometry partition using :func:`.make_space_partition`. 
The resulting :class:`.SpacePartition` object allows translating between space-wide and partition-wide node indices, 
and differentiating interior, frontier and exterior nodes.
For multi-environment geometries and geometry partitions, passing ``environment_first=True`` to :func:`.make_space_partition` additionally reorders partition nodes by environment and exposes per-environment ``env_offsets``.
If a partition is rebuilt after its geometry or partition layout changes, for example after a geometry environment-count change, reacquire arrays such as ``env_offsets`` and node-index mappings.

The :class:`.Subdomain` class can be used to integrate over a subset of elements while keeping the full set of degrees of freedom,
i.e, without reindexing; this is illustrated in the ``example_streamlines.py`` example to define inflow and outflow boundaries.

Adaptivity
^^^^^^^^^^

While unstructured mesh refinement is currently out of scope, :mod:`warp.fem` provides an adaptive version of the sparse grid geometry, :class:`.AdaptiveNanogrid`,
with power-of-two voxel scales. Helpers for building such geometries from hierarchy of grids or a refinement oracle are also provided, see 
:func:`.adaptive_nanogrid_from_field` and :func:`.adaptive_nanogrid_from_hierarchy`.
An example is provided in ``warp/examples/fem/example_adaptive_grid.py``.

A facet is the full face of one cell. A side is an integration element that
covers part or all of one or two adjacent cell facets. At a refinement
interface, one coarse facet may be covered by several sides, while a side
sample still identifies one integration element and its adjacent cell traces.
``AdaptiveNanogrid.side_facet_incidence()`` gives the side-to-facet and
facet-to-side mappings; construction of these arrays stays on the geometry
device. This incidence is all that hanging-node elimination needs from the
geometry, so other geometries that implement
:meth:`.Geometry.side_facet_incidence` are supported as well.

Continuous Lagrange spaces of any degree on a static :class:`.AdaptiveNanogrid`
can eliminate hanging nodes at coarse-to-fine interfaces: each node of a fine
cell lying on a coarser cell's facet takes the value of the coarse cell's
interpolant there::

   raw_basis = fem.make_polynomial_basis_space(geo, degree=2)
   basis = fem.make_conforming_basis_space(raw_basis)
   space = fem.make_collocated_function_space(basis, dtype=wp.vec3)

The resulting space numbers only independent nodes. Its cell and side bases
are built when ``make_conforming_basis_space()`` is called; side traces list
each independent node of the two adjacent cells once. Use ``raw_basis`` when a boundary operation
needs the original nodal points or ``assembly="nodal"``. Generic and dispatch
assembly on ``space`` operate directly on the independent degrees of freedom.
The constrained space must be reconstructed after changing the geometry.

``basis.prolongation_matrix(dof_dtype)`` returns the sparse matrix ``P`` that
maps independent degrees of freedom to raw ones, ``u_raw = P @ u``. Its
transpose reduces raw vectors and matrices, for instance ``P.T @ K_raw @ P``;
:func:`warp.sparse.bsr_transposed` builds it explicitly.

Nodal assembly is not available on the constrained space: hanging nodes are
not nodes of that space, so a nodal pass over it could not see a Dirichlet
condition that touches one. For strong Dirichlet conditions, assemble the
projector and prescribed values with ``assembly="nodal"`` on a space built from
``raw_basis``, then restrict them to the independent nodes::

   raw_space = fem.make_collocated_function_space(raw_basis, dtype=wp.vec3)
   raw_test = fem.make_test(raw_space, domain=boundary)
   raw_trial = fem.make_trial(raw_space, domain=boundary)
   raw_projector = fem.integrate(projector_form, fields={"u": raw_trial, "v": raw_test}, assembly="nodal")
   raw_values = fem.integrate(value_form, fields={"v": raw_test}, assembly="nodal", output_dtype=wp.vec3)
   projector = basis.reduce_dirichlet_projector(raw_projector)
   values = basis.gather_independent_values(raw_values)
   fem.project_linear_system(matrix, rhs, projector, values)

The raw space shares ``raw_basis`` with the constrained one, so it adds little
memory. A hanging node takes its value from its master nodes, so its own
projector block is dropped: a Dirichlet region should contain the masters of the
hanging nodes it constrains. ``gather_independent_values()`` picks the entry of each
independent node from any raw nodal array and drops hanging-node entries. The
prescribed values must be scaled like the projector, so assemble them with the
same nodal form rather than interpolating them. The projector is not
normalized: :func:`.project_linear_system` normalizes it by default, or call
:func:`.normalize_dirichlet_projector` explicitly.

The hanging-node prolongation is also available on its own as
:func:`.hanging_node_prolongation`. More generally,
:func:`.make_constrained_basis_space` builds a constrained basis from any
scalar polynomial basis and a user-supplied sparse prolongation ``P`` with
scalar blocks, one row per raw node and one column per independent degree of
freedom. Each column must have an anchor: a raw node whose row is the unit
vector of that column, which gives the node's position. Passing a constrained
basis composes ``P`` with its prolongation, so constraints can be layered
without nesting spaces.

On constrained spaces, :obj:`.at_node` samples a node in the current cell or
side when it holds the node's anchor or a periodic copy of it. Otherwise, as
for the coarse masters of a hanging node seen from a fine cell, the sample is
taken at the anchor in another element. Positions and discrete fields can be
read there as usual, for instance ``domain(fem.at_node(v, s))``. The other test
or trial function, however, does not follow the sample to another element: it
evaluates to zero there. Forms such as ``u(fem.at_node(v, s)) * v(s)`` are
therefore only meaningful while the sample stays in its original element, as on
periodic spaces; on adaptive grids, the contributions of moved samples are lost.

Periodic boundary conditions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:func:`.periodic_prolongation` ties each node that has a copy shifted by one of
the given translations to that copy, for one to three translations; edge and
corner nodes resolve to a single node. The translations need not be
perpendicular to the faces: the edge vectors of a parallelogram cell work as
well as those of a box. It matches nodes by position, so it works on grids,
simplex, quad and hex meshes, and nanogrids, at any polynomial degree::

   raw_basis = fem.make_polynomial_basis_space(geo, degree=2)
   P = fem.periodic_prolongation(raw_basis, translations=[wp.vec2(1.0, 0.0), wp.vec2(0.0, 1.0)])
   basis = fem.make_constrained_basis_space(raw_basis, P)
   space = fem.make_collocated_function_space(basis)

On an :class:`.AdaptiveNanogrid`, pass the basis returned by
:func:`.make_conforming_basis_space` to combine periodicity with hanging-node
elimination; refinement must then match on paired faces. Only nodes with a
partner at ``x - T`` are tied: :func:`.periodic_prolongation` does not check
that paired faces match, and nodes without a partner stay independent.

The geometry is unchanged: paired faces remain boundary sides. Continuous
Galerkin forms need no boundary term there, since contributions from paired
faces cancel, but jumps and discontinuous Galerkin terms do not cross the seam
and positions are not wrapped. With only periodic and natural conditions,
scalar diffusion leaves a constant null space; pin one independent node with a
diagonal projector, as in ``example_periodic_homogenization.py``.

Memory management
^^^^^^^^^^^^^^^^^

Several :mod:`warp.fem` functions require allocating temporary buffers to perform their computations. 
If such functions are called many times in a tight loop, those many allocations and de-allocations may degrade performance,
though this is a lot less significant when :ref:`mempool_allocators` are in use.
To overcome this issue, a :class:`.TemporaryStore` object may be created to persist and reuse temporary allocations across calls,
either globally using :func:`set_default_temporary_store` or at a per-function granularity using the corresponding argument.

Double-precision (fp64) mode
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

By default, :mod:`warp.fem` operates in single precision (``wp.float32``).
To use double precision, set the scalar type on the geometry:

- For grids, pass ``scalar_type=wp.float64`` to the constructor::

     geo = fem.Grid2D(res=wp.vec2i(10, 10), scalar_type=wp.float64)

- For meshes (``Tetmesh``, ``Trimesh2D``, etc.), precision is inferred from the
  position array dtype::

     positions = wp.array(pos_np, dtype=wp.vec3d)  # fp64 positions
     geo = fem.Tetmesh(indices, positions)          # automatically fp64

All downstream objects (function spaces, quadratures, fields, integration
kernels) automatically inherit the geometry's precision.
The :func:`.integrate` function defaults ``output_dtype`` to the geometry's
scalar type, so results are returned at the same precision as the geometry.

Within integrands, the :obj:`.scalar_type` operator returns the geometry's
scalar type as a constructor, making it possible to write precision-generic
integrands::

    @fem.integrand
    def diffusion_form(s: fem.Sample, u: fem.Field, v: fem.Field, nu: float):
        return fem.scalar_type(u)(nu) * wp.dot(fem.grad(u, s), fem.grad(v, s))

``fem.scalar_type`` accepts both :class:`.Domain` and :class:`.Field` arguments.

See ``example_diffusion.py`` and ``example_magnetostatics.py`` for complete
examples with ``--fp64`` flags.

.. note::
   Warp's BVH API operates in fp32. For fp64 geometries, positions are
   truncated to fp32 for spatial queries (e.g., :obj:`.lookup`); the
   subsequent Newton iteration refines coordinates at full fp64 precision.

.. _Fields:

Fields
------

Fields represent functions defined over a geometry. The following field types are available:

- :class:`.DiscreteField`: A field defined by interpolating values at the nodes of a function space.
- :class:`.ImplicitField`: A field wrapping an arbitrary function.
- :class:`.UniformField`: A constant field with the same value everywhere.
- :class:`.NonconformingField`: A wrapper for evaluating fields defined on a different geometry.
- :class:`.GeometryField`: A field representing the deformation of a geometry.

Fields can be evaluated at a :data:`.Sample` using the call operator, e.g., ``u(s)`` evaluates field ``u`` at sample ``s``.

Additionally, test and trial fields (:class:`.field.TestField` and :class:`.field.TrialField`) are created using
:func:`.make_test` and :func:`.make_trial` for building linear and bilinear forms.

.. _Operators:

Operators
---------

The following operators are available for use within integrands:

**Field operators:**

- :obj:`.grad`: Gradient of a field.
- :obj:`.div`: Divergence of a vector field.
- :obj:`.curl`: Curl of a vector field.
- :obj:`.D`: Generic derivative operator.

**Domain operators:**

- :obj:`.position`: World position at a sample (same as calling ``domain(s)``).
- :obj:`.normal`: Normal vector at a sample on a boundary.
- :obj:`.measure`: Integration measure (area or volume element).
- :obj:`.measure_ratio`: Ratio of measures between a domain and its reference element.
- :obj:`.deformation_gradient`: Deformation gradient of the domain.
- :obj:`.scalar_type`: Scalar type constructor (``wp.float32`` or ``wp.float64``) for the geometry's precision.

**Discontinuous Galerkin operators** (for use on interior sides):

- :obj:`.inner`: Value on the inner side of an interface.
- :obj:`.outer`: Value on the outer side of an interface.
- :obj:`.average`: Average of values across an interface.
- :obj:`.jump`: Jump of values across an interface.
- :obj:`.grad_average`: Average of gradients across an interface.
- :obj:`.grad_jump`: Jump of gradients across an interface.
- :obj:`.grad_outer`: Gradient on the outer side of an interface.
- :obj:`.div_outer`: Divergence on the outer side of an interface.

Visualization
-------------

Most function spaces define a ``vtk_cells`` method that returns a list of VTK-compatible cell types and node indices.
This can be used to visualize discrete fields in VTK-aware viewers such as ``pyvista``, for instance:

.. code-block:: python

   import numpy as np
   import pyvista

   import warp as wp
   import warp.fem as fem


   @fem.integrand
   def ackley(s: fem.Sample, domain: fem.Domain):
      x = domain(s)
      return (
         -20.0 * wp.exp(-0.2 * wp.sqrt(0.5 * wp.length_sq(x)))
         - wp.exp(0.5 * (wp.cos(2.0 * wp.pi * x[0]) + wp.cos(2.0 * wp.pi * x[1])))
         + wp.e
         + 20.0
      )


   # Define field
   geo = fem.Grid2D(res=wp.vec2i(64, 64), bounds_lo=wp.vec2(-4.0, -4.0), bounds_hi=wp.vec2(4.0, 4.0))
   space = fem.make_polynomial_space(geo, degree=3)
   field = space.make_field()
   fem.interpolate(ackley, dest=field)

   # Extract cells, nodes and values
   cells, types = field.space.vtk_cells()
   nodes = field.space.node_positions().numpy()
   values = field.dof_values.numpy()
   positions = np.hstack((nodes, values[:, np.newaxis]))

   # Visualize with pyvista
   grid = pyvista.UnstructuredGrid(cells, types, positions)
   grid.point_data["scalars"] = values
   plotter = pyvista.Plotter()
   plotter.add_mesh(grid)
   plotter.show()
