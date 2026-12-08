.. _signature_notation_matrix:

Matrix Notation
===============

``Matrix[dtype, rows, cols]`` in a signature matches matrix types, spatial matrices included:

- ``dtype`` is the type of the components: a concrete type such as :class:`~warp.float32`, a
  family such as :data:`~warp.Float`, or :ref:`Any <signature_notation_any>`.
- ``rows`` and ``cols`` are each ``Literal[n]`` for exactly ``n``, or
  :ref:`Any <signature_notation_any>` for any size.

For example, ``Matrix[Float, Literal[3], Literal[3]]`` matches :class:`wp.mat33f <warp.mat33f>`
and :class:`wp.mat33d <warp.mat33d>`. ``Matrix[Scalar, Any, Any]`` also matches
:class:`wp.spatial_matrixf <warp.spatial_matrixf>`.

The notation doesn't show which arguments must have the same type. See the
:ref:`Built-Ins overview <builtin_signature_notation>`.
