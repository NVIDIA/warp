.. _signature_notation_vector:

Vector Notation
===============

``Vector[dtype, length]`` in a signature matches vector types, spatial vectors included:

- ``dtype`` is the type of the components: a concrete type such as :class:`~warp.float32`, a
  family such as :data:`~warp.Float`, or :ref:`Any <signature_notation_any>`.
- ``length`` is ``Literal[n]`` for exactly ``n`` components, or
  :ref:`Any <signature_notation_any>` for any length.

For example, ``Vector[Scalar, Literal[3]]`` matches 3-component vectors of any scalar type, such as
:class:`wp.vec3f <warp.vec3f>` or :class:`wp.vec3i <warp.vec3i>`. ``Vector[Float, Any]`` matches
:class:`wp.spatial_vectorf <warp.spatial_vectorf>`, but not :class:`wp.vec3i <warp.vec3i>`.

``Vector`` doesn't match quaternions or transformations. Built-ins that accept them list separate
overloads, such as ``normalize(a: Quaternion[Float])``.

The notation doesn't show which arguments must have the same type. See the
:ref:`Built-Ins overview <builtin_signature_notation>`.
