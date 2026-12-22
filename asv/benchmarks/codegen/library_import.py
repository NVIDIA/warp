# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cost of importing a library that declares many kernels and functions.

Libraries built on Warp declare their kernels and functions in ordinary modules at import, and a
program typically launches few of them. Warp reads each declaration's source when it is declared,
but parses it only when a module that uses it is first hashed. These benchmarks guard both halves:

- ``timeraw_import`` times the import alone, which parses nothing.
- ``timeraw_import_and_hash`` also hashes the library's module, which reaches every declaration, so
  each source is parsed, and only once.
- ``track_tracked_objects`` counts the objects the garbage collector tracks after the import, which
  grows if parsed trees are kept for declarations that are never used.

The library is generated, so it depends on nothing but Warp's declaration code, and each sample runs
in a fresh process, so the import starts cold, as in a user's program. Nothing is compiled or
launched, so the benchmarks need no GPU.
"""

import os
import py_compile
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

# One group of two functions and a kernel that calls both; the library has 200 of them.
_LIBRARY_GROUP = """

@wp.func
def blend_INDEX(a: wp.vec3, b: wp.vec3, s: float):
    d = wp.dot(a, b)
    c = wp.cross(a, b)
    n = wp.length(c)
    if n > 1.0e-6:
        c = c / n
    r = wp.vec3(0.0)
    for k in range(3):
        r[k] = a[k] * s + b[k] * (1.0 - s) + c[k] * d
    return wp.normalize(r) * wp.max(d, 0.0)


@wp.func
def weight_INDEX(x: float, y: float):
    if x < y:
        return wp.exp(-(y - x) * (y - x))
    elif x > 2.0 * y:
        return 0.0
    return wp.sqrt(wp.abs(x * y)) + INDEX.0


@wp.kernel
def apply_INDEX(points: wp.array[wp.vec3], targets: wp.array[wp.vec3], out: wp.array[wp.vec3], s: float):
    tid = wp.tid()
    p = points[tid]
    q = targets[tid]
    w = weight_INDEX(s, p[0])
    out[tid] = blend_INDEX(p, q, w)
"""


class ImportDeclarationLibrary:
    """Import a generated library of 600 kernels and functions in a fresh process."""

    number = 1
    repeat = 10
    warmup_time = 0
    timeout = 120

    def setup(self):
        # Compiled to bytecode, so the timed import loads it as an installed library would.
        self.directory = TemporaryDirectory(prefix="warp-asv-library-")
        path = os.path.join(self.directory.name, "asv_declaration_library.py")
        with open(path, "w") as f:
            f.write("import warp as wp\n")
            for index in range(200):
                f.write(_LIBRARY_GROUP.replace("INDEX", str(index)))
        py_compile.compile(path, doraise=True)

        # ASV embeds this in a string literal, which decodes escapes a second time, so the path
        # must not contain Windows backslashes.
        self.process_setup = f"""
import sys

sys.path.insert(0, {Path(self.directory.name).as_posix()!r})

import warp as wp

wp.config.log_level = wp.LOG_WARNING
wp.init()
"""

    def teardown(self):
        self.directory.cleanup()

    def timeraw_import(self):
        return "import asv_declaration_library", self.process_setup

    def timeraw_import_and_hash(self):
        return (
            """
import asv_declaration_library

asv_declaration_library.apply_0.module.get_module_hash()
""",
            self.process_setup,
        )

    def track_tracked_objects(self):
        # In a fresh process too: this one holds everything else that ASV imported.
        code = (
            self.process_setup
            + "\nimport gc\nimport asv_declaration_library\n\ngc.collect()\nprint(len(gc.get_objects()))\n"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        return int(result.stdout.split()[-1])

    track_tracked_objects.unit = "objects"
