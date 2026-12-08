.. _signature_notation_tile:

Tile Notation
=============

``Tile[dtype, shape]`` in a signature matches a :class:`tile <warp.tile>` whose elements have type
``dtype`` and whose shape matches ``shape``:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Shape
     - Matches
   * - ``tuple[int, ...]``
     - Any number of dimensions, of any size.
   * - ``tuple[int]``
     - One dimension, of any size.
   * - ``tuple[int, int]``
     - Two dimensions, of any size.
   * - ``tuple[Literal[1]]``
     - Exactly ``(1,)``, a single element. For example, the result of
       :func:`wp.tile_sum() <warp._src.lang.tile_sum>`.

For more about tiles, see :doc:`/user_guide/programming_model/tiles`.

The notation doesn't show which arguments must have the same type. See the
:ref:`Built-Ins overview <builtin_signature_notation>`.
