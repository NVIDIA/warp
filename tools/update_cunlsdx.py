# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vendor the cuNLSDx headers into warp/native/cunlsdx.

Usage: python tools/update_cunlsdx.py <path to a cuNLS checkout>

Copies <cuNLS>/cunlsdx/include/cunlsdx unmodified and records the source commit in VERSION.
"""

import shutil
import subprocess
import sys
from pathlib import Path

WARP_ROOT = Path(__file__).resolve().parents[1]
DESTINATION = WARP_ROOT / "warp" / "native" / "cunlsdx"


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 1
    cunls = Path(sys.argv[1]).resolve()
    source = cunls / "cunlsdx" / "include" / "cunlsdx"
    if not source.is_dir():
        print(f"update_cunlsdx: no cuNLSDx headers at {source}. Fix: pass the root of a cuNLS checkout.")
        return 1
    if DESTINATION.exists():
        shutil.rmtree(DESTINATION)
    shutil.copytree(source, DESTINATION)
    commit = subprocess.run(
        ["git", "-C", str(cunls), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    (DESTINATION / "VERSION").write_text(f"cuNLS {commit or 'unknown'}\n")
    print(f"Vendored {sum(1 for _ in DESTINATION.rglob('*.cuh'))} headers into {DESTINATION}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
