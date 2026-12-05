# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import importlib.util
import os
import pathlib
import shutil
import sys
from typing import ClassVar, NamedTuple

import setuptools
from wheel.bdist_wheel import bdist_wheel

build_architecture_path = pathlib.Path(__file__).parent / "warp" / "_src" / "build_architecture.py"
build_architecture_spec = importlib.util.spec_from_file_location("warp_build_architecture", build_architecture_path)
if build_architecture_spec is None or build_architecture_spec.loader is None:
    raise RuntimeError(f"Could not load build architecture helpers from {build_architecture_path}")
build_architecture_module = importlib.util.module_from_spec(build_architecture_spec)
build_architecture_spec.loader.exec_module(build_architecture_module)
machine_architecture = build_architecture_module.machine_architecture

# Parse --build-option arguments meant for the bdist_wheel command. We have to parse these
# ourselves because when bdist_wheel runs it's too late to select a subset of libraries for package_data.
parser = argparse.ArgumentParser()
parser.add_argument("command")
parser.add_argument(
    "--platform",
    "-P",
    type=str,
    default="",
    help="Wheel platform: windows-x86_64|windows-aarch64|linux-x86_64|linux-aarch64|macos-aarch64",
)
parser.add_argument(
    "--manylinux",
    "-M",
    type=str,
    default="manylinux_2_28",
    help="Manylinux flavor for Linux wheels: manylinux_2_28|manylinux_2_34",
)
args = parser.parse_known_args()[0]


def machine_os() -> str:
    if sys.platform == "win32":
        return "windows"
    if sys.platform == "linux":
        return "linux"
    if sys.platform == "darwin":
        return "macos"
    raise RuntimeError(f"Unrecognized system platform {sys.platform}")


class Platform(NamedTuple):
    os: str
    arch: str
    fancy_name: str
    extensions: tuple[str, ...]
    tag: str

    def name(self) -> str:
        return self.os + "-" + self.arch

    def get_platform_tag(self, manylinux_flavor: str | None = None) -> str:
        """Get the platform tag, with optional manylinux flavor override for Linux."""
        if self.os == "linux" and manylinux_flavor:
            return f"{manylinux_flavor}_{self.arch}"
        return self.tag


platforms = [
    Platform("windows", "x86_64", "Windows x86-64", (".dll", ".lib"), "win_amd64"),
    Platform("windows", "aarch64", "Windows ARM64", (".dll", ".lib"), "win_arm64"),
    Platform("linux", "x86_64", "Linux x86-64", (".so",), "manylinux_2_28_x86_64"),
    Platform("linux", "aarch64", "Linux AArch64", (".so",), "manylinux_2_34_aarch64"),
    Platform("macos", "aarch64", "macOS ARM64", (".dylib",), "macosx_11_0_arm64"),
]


class Library(NamedTuple):
    file: str
    directory: str
    platform: Platform


# Enumerate warp/bin libraries
def detect_warp_libraries():
    detected_libraries = set()
    warp_bin = pathlib.Path("warp/bin")
    for file in warp_bin.rglob("*.*"):
        for p in platforms:
            if os.path.splitext(file.name)[1] in p.extensions:
                # If this is a local build, assume we want a wheel for this machine's architecture
                if file.parent.name == "bin" and p.os == machine_os() and p.arch == machine_architecture():
                    detected_libraries.add(Library(file.name, "bin/", p))
                else:
                    # Expect libraries to be in a subdirectory named after the wheel platform
                    platform_name = p.name()
                    if file.parent.name == platform_name:
                        detected_libraries.add(Library(file.name, "bin/" + platform_name + "/", p))

    if len(detected_libraries) == 0:
        raise Exception("No libraries found in warp/bin. Please run build_lib.py first.")

    return detected_libraries


detected_libraries = detect_warp_libraries()
detected_platforms = {lib.platform for lib in detected_libraries}

wheel_platform = None  # The one platform for which we're building a wheel

if args.command == "bdist_wheel":
    if args.platform != "":
        for p in platforms:
            if args.platform == p.name():
                wheel_platform = p
                print(f"Platform argument specified for building {p.fancy_name} wheel")
                break

        if wheel_platform is None:
            print(f"Platform argument '{args.platform}' not recognized")
        elif wheel_platform not in detected_platforms:
            print(f"No libraries found for {wheel_platform.fancy_name}")
            print("Falling back to auto-detection")
            wheel_platform = None

    if wheel_platform is None:
        if len(detected_platforms) > 1:
            print("Libraries for multiple platforms were detected.")
            print("Run `python -m build --wheel -C--build-option=-P<platform>` to select a specific one.")
            print("Available platforms: windows-x86_64, windows-aarch64, linux-x86_64, linux-aarch64, macos-aarch64")
            # Select the libraries corresponding with the this machine's platform
            for p in platforms:
                if p.os == machine_os() and p.arch == machine_architecture():
                    wheel_platform = p
                    break

        if wheel_platform is None:
            # Just pick the first one
            wheel_platform = next(iter(detected_platforms))

    print("Creating Warp wheel for " + wheel_platform.fancy_name)


# Binary wheel distribution builds assume that the platform you're building on will be the platform
# of the package. This class overrides the platform tag.
# https://packaging.python.org/en/latest/specifications/platform-compatibility-tags
class WarpBDistWheel(bdist_wheel):
    # Even though we parse the platform argument ourselves, we need to declare it here as well so
    # setuptools.Command can validate the command line options.
    user_options: ClassVar[list[tuple[str, str, str]]] = [
        *bdist_wheel.user_options,
        ("platform=", "P", "Wheel platform: windows-x86_64|windows-aarch64|linux-x86_64|linux-aarch64|macos-aarch64"),
        ("manylinux=", "M", "Manylinux flavor for Linux wheels: manylinux_2_28|manylinux_2_34"),
    ]

    def initialize_options(self):
        super().initialize_options()
        self.platform = ""
        self.manylinux = ""

    def get_tag(self):
        if wheel_platform is not None:
            # The wheel's complete tag format is {python tag}-{abi tag}-{platform tag}.
            manylinux_flavor = args.manylinux if args.manylinux else None
            return "py3", "none", wheel_platform.get_platform_tag(manylinux_flavor)
        else:
            # The target platform was not overridden. Fall back to base class behavior.
            return bdist_wheel.get_tag(self)

    def run(self):
        super().run()

        # Clean up so we can re-invoke `py -m build --wheel -C--build-option=--platform=...`
        # See https://github.com/pypa/setuptools/issues/1871 for details.
        shutil.rmtree("./build", ignore_errors=True)
        shutil.rmtree("./warp_lang.egg-info", ignore_errors=True)


# Distributions are identified as non-pure (i.e. containing non-Python code, or binaries) if the
# setuptools.setup() `ext_modules` parameter is not empty, but this assumes building extension
# modules from source through the Python build. This class provides an override for prebuilt binaries:
class BinaryDistribution(setuptools.Distribution):
    def has_ext_modules(self):
        return True


WINDOWS_REQUIRED_LIBRARIES = {
    "warp.dll",
    "warp.lib",
    "warp-clang.dll",
    "warp-clang.lib",
}


def get_warp_libraries(platform):
    libraries = []
    for library in detected_libraries:
        if library.platform == platform:
            src = "warp/" + library.directory + library.file
            dst = "warp/bin/" + library.file
            if src != dst:
                shutil.copyfile(src, dst)

            libraries.append("bin/" + library.file)

    if platform.os == "windows":
        found = {pathlib.PurePosixPath(path).name for path in libraries}
        missing = sorted(WINDOWS_REQUIRED_LIBRARIES - found)
        if missing:
            raise RuntimeError(f"Missing required {platform.fancy_name} native libraries: {', '.join(missing)}")

    return libraries


if wheel_platform is not None:
    warp_binary_libraries = get_warp_libraries(wheel_platform)
else:
    warp_binary_libraries = []  # Not needed during egg_info command

setuptools.setup(
    package_data={
        "": [
            "py.typed",
            "native/*.cpp",
            "native/*.cu",
            "native/*.h",
            "native/clang/*.cpp",
            "native/libdevice/*",
            "native/nanovdb/*.h",
            "_src/optim/least_squares/*.h",
            "native/cunlsdx/VERSION",
            "native/cunlsdx/cunlsdx/*.cuh",
            "native/cunlsdx/cunlsdx/*/*.cuh",
            "native/cunlsdx/cunlsdx/*/*.h",
            "tests/assets/*",
            "examples/assets/*",
            *warp_binary_libraries,
        ]
    },
    distclass=BinaryDistribution,
    cmdclass={"bdist_wheel": WarpBDistWheel},
    license_files=["LICENSE.md", "licenses/*.txt"],
)
