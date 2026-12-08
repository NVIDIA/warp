# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sphinx extension linking the notation used in Warp function signatures to its documentation.

Built-in and module Warp function signatures describe their arguments with notation names,
such as ``Vector`` or ``Tile``, that are not documented Python objects. Sphinx still turns
each of them into a Python cross-reference, which cannot resolve. In the overloads rendered
by the Warp function template, in their signatures and in the parameter and return types of
their descriptions, this extension resolves each of those names to the page that explains it
instead, in ``docs/language_reference/signature_notation/``.

The page explaining a name carries the label ``signature_notation_<name in lowercase>``, such
as ``signature_notation_matrix`` for ``Matrix``. A build warns when a name has no such label,
unless it comes from Python's ``typing`` module, and when such a label names nothing that a
Warp function signature uses.
"""

import builtins
import typing

from sphinx import addnodes
from sphinx.util import logging
from sphinx.util.nodes import make_refnode
from wp_function_tags import wp_function_tags

logger = logging.getLogger(__name__)

LABEL_PREFIX = "signature_notation_"


def is_in_warp_function(node):
    """Return whether ``node`` sits in an overload rendered by the Warp function template."""
    desc = node.parent
    while desc is not None and not isinstance(desc, addnodes.desc):
        desc = desc.parent
    return desc is not None and next(desc.findall(wp_function_tags), None) is not None


def is_notation(node):
    """Return whether the cross-reference ``node`` can name notation.

    Notation names are capitalized, which leaves out private types such as ``_BvhQueryAabb``.
    Python built-ins such as ``None`` are left to Sphinx.
    """
    name = node.get("reftarget", "")
    return (
        node.get("refdomain") == "py"
        and node.get("reftype") in ("class", "obj")
        and name[:1].isupper()
        and not hasattr(builtins, name)
        and is_in_warp_function(node)
    )


def get_names(env):
    """Return the names that each document's Warp function overloads reference."""
    if not hasattr(env, "wp_notation_names"):
        env.wp_notation_names = {}
    return env.wp_notation_names


def collect_names(app, doctree):
    names = {node["reftarget"] for node in doctree.findall(addnodes.pending_xref) if is_notation(node)}
    if names:
        get_names(app.env)[app.env.docname] = names


def purge_names(app, env, docname):
    get_names(env).pop(docname, None)


def merge_names(app, env, docnames, other):
    names = get_names(env)
    for docname, doc_names in get_names(other).items():
        if docname in docnames:
            names[docname] = doc_names


def check_unused_labels(app, env):
    """Warn about each notation label that names nothing a Warp function signature uses."""
    used = {name.lower() for doc_names in get_names(env).values() for name in doc_names}
    for label, (docname, _labelid) in env.get_domain("std").anonlabels.items():
        if label.startswith(LABEL_PREFIX) and label.removeprefix(LABEL_PREFIX) not in used:
            logger.warning(f'Label "{label}" names nothing that a Warp function signature uses', location=docname)


def resolve_notation(app, env, node, contnode):
    """Resolve a notation name in a Warp function overload to the entry that explains it."""
    if not is_notation(node):
        return None

    name = node["reftarget"]
    label = LABEL_PREFIX + name.lower()
    target = env.get_domain("std").anonlabels.get(label)
    if target is None:
        # Names from Python's `typing` module, such as `Literal`, only link where the docs give them a
        # Warp-specific explanation, such as `Any`. Every other name needs one.
        if not hasattr(typing, name):
            logger.warning(f'Notation name "{name}" has no "{label}" label to link to', location=node)
        return None

    docname, labelid = target
    return make_refnode(app.builder, node.get("refdoc"), docname, labelid, contnode)


def setup(app):
    app.setup_extension("wp_function_tags")
    app.connect("doctree-read", collect_names)
    app.connect("env-purge-doc", purge_names)
    app.connect("env-merge-info", merge_names)
    app.connect("env-check-consistency", check_unused_labels)
    # Run after intersphinx and the resolvers in `conf.py` (priority 500), so that only names
    # nothing else resolves reach this one, and before Sphinx's `builtin_resolver` (priority 900),
    # which renders the typing names `Any`, `Literal`, and `Callable` as plain text.
    app.connect("missing-reference", resolve_notation, priority=800)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
