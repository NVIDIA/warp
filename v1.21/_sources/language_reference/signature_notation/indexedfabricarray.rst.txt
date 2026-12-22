.. _signature_notation_indexedfabricarray:

IndexedFabricArray Notation
===========================

``IndexedFabricArray[dtype]`` in a signature matches a
:class:`wp.indexedfabricarray <warp.indexedfabricarray>` whose elements have type ``dtype``.
:ref:`Array <signature_notation_array>` and :ref:`FabricArray <signature_notation_fabricarray>`
don't match an indexed fabric array, so built-ins that accept them all list separate overloads.

The notation doesn't show which arguments must have the same type. See the
:ref:`Built-Ins overview <builtin_signature_notation>`.
