.. _signature_notation_transformation:

Transformation Notation
=======================

``Transformation[dtype]`` in a signature matches transformation types whose components have type
``dtype``. For example, ``Transformation[Float]`` matches :class:`wp.transformf <warp.transformf>`
and :class:`wp.transformd <warp.transformd>`.

The notation doesn't show which arguments must have the same type. See the
:ref:`Built-Ins overview <builtin_signature_notation>`.
