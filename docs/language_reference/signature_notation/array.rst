.. _signature_notation_array:

Array Notation
==============

``Array[dtype]`` in a signature matches a :class:`wp.array <warp.array>` whose elements have type
``dtype``. It doesn't show the number of dimensions: the other arguments and the description do. For
example, ``atomic_add(arr: Array[Any], i: Int, j: Int, value: Any)`` indexes a 2D array.

``Array`` doesn't match other kinds of arrays, such as :class:`wp.indexedarray <warp.indexedarray>`
or :class:`wp.fabricarray <warp.fabricarray>`. Built-ins that accept them list separate overloads,
such as ``FabricArray[Any]``. The atomic built-ins, such as
:func:`wp.atomic_add() <warp._src.lang.atomic_add>`, also accept a
:class:`wp.indexedarray <warp.indexedarray>` through overloads that aren't listed.

The notation doesn't show which arguments must have the same type. See the
:ref:`Built-Ins overview <builtin_signature_notation>`.
