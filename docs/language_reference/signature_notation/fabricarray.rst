.. _signature_notation_fabricarray:

FabricArray Notation
====================

``FabricArray[dtype]`` in a signature matches a :class:`wp.fabricarray <warp.fabricarray>` whose
elements have type ``dtype``. :ref:`Array <signature_notation_array>` doesn't match a fabric array,
so built-ins that accept both list separate overloads.

The notation doesn't show which arguments must have the same type. See the
:ref:`Built-Ins overview <builtin_signature_notation>`.
