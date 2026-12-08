.. _signature_notation_any:

Any Notation
============

``Any`` in a signature leaves a type or a size open. The function still accepts only some types
there, and its description says which.

- As an argument's type, such as ``value: Any``, it matches any type that the function accepts there.
- Inside another name, such as ``Array[Any]`` or ``Vector[Scalar, Any]``, it matches any element
  type or size.
- As the return type, it means that the type depends on the arguments.

The notation doesn't show which arguments must have the same type. See the
:ref:`Built-Ins overview <builtin_signature_notation>`.
