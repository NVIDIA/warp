# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Update the cuNLSDx headers in warp/native/cunlsdx from a cuNLS release archive.

cuNLSDx (header-only CUDA device functions for nonlinear least squares, used by
warp.optim.least_squares) is released as ``cunlsdx-<version>.tar.gz`` with every cuNLS release.
This script downloads the pinned archive, checks its SHA-256, and replaces
warp/native/cunlsdx/cunlsdx with the archive's include/cunlsdx, licenses/cunlsdx-LICENSE.txt with
its LICENSE, and warp/native/cunlsdx/VERSION with the provenance (release, version, URL, checksum,
cuNLS commit). The headers are third-party code: keep them unmodified, fix them in cuNLS.

To update: set CUNLS_RELEASE, CUNLSDX_VERSION and ARCHIVE_SHA256 below to the new release (the
release lists ``cunlsdx-<version>.tar.gz.sha256`` next to the archive), then run

    python tools/update_cunlsdx.py

To try an archive that is not released yet (built with cuNLS's scripts/package_cunlsdx.sh):

    python tools/update_cunlsdx.py --archive path/to/cunlsdx-<version>.tar.gz
"""

import argparse
import hashlib
import io
import os
import shutil
import sys
import tarfile
import urllib.request

# The pinned release.
CUNLS_RELEASE = "v0.4.5"
CUNLSDX_VERSION = "0.1.0"
ARCHIVE_SHA256 = ""  # filled in once the release with the archive is published

URL = "https://github.com/nvidia-isaac/cuNLS/releases/download/{release}/cunlsdx-{version}.tar.gz"

WARP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET = os.path.join(WARP_ROOT, "warp", "native", "cunlsdx")
LICENSE = os.path.join(WARP_ROOT, "licenses", "cunlsdx-LICENSE.txt")


def _fail(message: str) -> None:
    raise SystemExit(f"update_cunlsdx: {message}")


def _download(url: str) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            return response.read()
    except OSError as e:
        _fail(f"cannot download {url} ({e}). Fix: check CUNLS_RELEASE / CUNLSDX_VERSION and the network.")


def _extract(data: bytes) -> tuple[dict[str, bytes], bytes, str]:
    """Returns the headers (path below include/ -> content), the LICENSE and the cuNLS commit."""
    headers: dict[str, bytes] = {}
    license_text, commit = None, "unknown"
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive.getmembers():
            parts = member.name.split("/")
            if not member.isfile() or len(parts) < 2 or ".." in parts:
                continue
            relative = "/".join(parts[1:])  # below the top-level cunlsdx-<version>/
            content = archive.extractfile(member).read()
            if relative.startswith("include/cunlsdx/"):
                headers[relative[len("include/") :]] = content
            elif relative == "LICENSE":
                license_text = content
            elif relative == "COMMIT":
                commit = content.decode().strip()
    if "cunlsdx/cunlsdx.cuh" not in headers or license_text is None:
        _fail("the archive has no include/cunlsdx/cunlsdx.cuh or LICENSE. Fix: pass a cuNLSDx release archive.")
    return headers, license_text, commit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", help="Use this local cunlsdx-<version>.tar.gz instead of the pinned release.")
    args = parser.parse_args()

    if args.archive:
        with open(args.archive, "rb") as f:
            data = f.read()
        source = os.path.basename(args.archive) + " (local archive, not a release)"
        digest = hashlib.sha256(data).hexdigest()
    else:
        if not ARCHIVE_SHA256:
            _fail("ARCHIVE_SHA256 is not set. Fix: pin the release's checksum in tools/update_cunlsdx.py.")
        url = URL.format(release=CUNLS_RELEASE, version=CUNLSDX_VERSION)
        data = _download(url)
        digest = hashlib.sha256(data).hexdigest()
        if digest != ARCHIVE_SHA256:
            _fail(
                f"{url} has SHA-256 {digest}, expected {ARCHIVE_SHA256}. "
                "Fix: check the pinned release, or update ARCHIVE_SHA256 if the release is the intended one."
            )
        source = f"cuNLS {CUNLS_RELEASE}, {url}"

    headers, license_text, commit = _extract(data)
    destination = os.path.join(TARGET, "cunlsdx")
    shutil.rmtree(destination, ignore_errors=True)
    for relative, content in sorted(headers.items()):
        path = os.path.join(TARGET, relative)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(content)
    with open(LICENSE, "wb") as f:
        f.write(license_text)
    with open(os.path.join(TARGET, "VERSION"), "w") as f:
        f.write(f"Source: {source}\nSHA-256: {digest}\ncuNLS commit: {commit}\n")
    print(f"update_cunlsdx: wrote {len(headers)} headers from {source}\nSHA-256: {digest}")


if __name__ == "__main__":
    sys.exit(main())
