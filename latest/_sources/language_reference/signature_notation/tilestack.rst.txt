.. _signature_notation_tilestack:

TileStack Notation
==================

``TileStack[dtype, capacity]`` in a signature is a stack created by
:func:`wp.tile_stack() <warp._src.lang.tile_stack>`. It holds up to ``capacity`` elements of type
``dtype`` for the whole thread block.

The notation doesn't show which arguments must have the same type. See the
:ref:`Built-Ins overview <builtin_signature_notation>`.
