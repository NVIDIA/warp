# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Warp built-in types and functions.

Built-in types and functions are available within Warp kernels and optionally also
from the Warp Python runtime API.

In the generated HTML documentation, built-in functions are labeled with the tags that
apply. The tags indicate where a function can be called and whether it is differentiable:

- **Kernel** - Can be called from inside a Warp kernel
- **Python** - Can be called at the Python scope
- **Differentiable** - Propagates gradients when used in reverse mode automatic differentiation

A missing tag means that the capability is not guaranteed for that overload: it may be
unsupported, or supported only for some arguments. See the function description for
details.

.. _builtin_signature_notation:

Signatures describe their arguments with a notation such as ``Vector[Scalar, Literal[3]]``.
``Literal`` keeps its Python meaning: ``Literal[3]`` stands for exactly 3. The other names link to
the pages that explain them. :ref:`Vector <signature_notation_vector>`,
:ref:`Matrix <signature_notation_matrix>`, :ref:`Quaternion <signature_notation_quaternion>`,
:ref:`Transformation <signature_notation_transformation>`, :ref:`Array <signature_notation_array>`,
:ref:`FabricArray <signature_notation_fabricarray>`,
:ref:`IndexedFabricArray <signature_notation_indexedfabricarray>`,
:ref:`Tile <signature_notation_tile>`, :ref:`TileStack <signature_notation_tilestack>`,
:ref:`Any <signature_notation_any>`, and :ref:`Callable <signature_notation_callable>` each have a
page. Types such as :data:`wp.Scalar <warp.Scalar>`, :data:`wp.Float <warp.Float>`, and
:data:`wp.Int <warp.Int>` have their API pages.

The notation doesn't show which arguments must have the same type. Most built-ins require
it, for scalar types, components, and sizes alike: ``add(a: Scalar, b: Scalar)`` rejects a
:class:`~warp.float32` with a :class:`~warp.float64`, and :func:`dot() <warp._src.lang.dot>`
rejects a :class:`~warp.vec3f` with a :class:`~warp.vec4f`. Where the result uses one of those
names, it has the type that name took: ``abs(x: Scalar) -> Scalar`` returns a
:class:`~warp.float16` for a :class:`~warp.float16` ``x``, and :func:`dot() <warp._src.lang.dot>`
returns a :class:`~warp.float64` for two :class:`~warp.vec3d`. Some built-ins accept different
types, such as the indices ``i`` and ``j`` of :func:`atomic_add() <warp._src.lang.atomic_add>`.

For a listing of the API that is exclusively intended to be used at the Python scope
and run inside the CPython interpreter, see :doc:`/api_reference/warp`.
"""

# Placeholder module listing all built-ins.
# Used to build the language reference documentation.

from warp._src import context as _context
from warp._src.math import *

locals().update(_context.builtin_functions.items())
