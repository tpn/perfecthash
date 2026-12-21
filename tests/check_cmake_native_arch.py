# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Check the generated C and C++ commands for explicit CPU targets."""

import json
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path


# Set the ARM flags after compiler detection so this also runs on x86 hosts.
PROJECT = """\
cmake_minimum_required(VERSION 3.20)
project(NativeArch C CXX)
find_package(Threads REQUIRED)
if(CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_CONFIGURATION_TYPES Debug Release)
endif()
set(CMAKE_C_FLAGS "${TEST_C}")
set(CMAKE_CXX_FLAGS "${TEST_CXX}")
set(CMAKE_C_FLAGS_RELEASE "-DPH_RELEASE ${TEST_RELEASE}")
set(CMAKE_CXX_FLAGS_RELEASE "-DPH_RELEASE")
add_compile_options(${TEST_OPTION})
include("${PERFECTHASH_ROOT_DIR}/cmake/PerfectHashTargets.cmake")
add_library(probe OBJECT probe.c probe.cpp)
perfecthash_apply_common_settings(probe)
"""


def main():
    cmake, root, cc, cxx, generator = sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix="ph-native-arch-") as tmp:
        src = Path(tmp)
        build = src / "build"
        (src / "CMakeLists.txt").write_text(PROJECT)
        (src / "probe.c").touch()
        (src / "probe.cpp").touch()

        def check(native, *, c="", cpp="", release="", option="", enabled="ON"):
            subprocess.run(
                [
                    cmake, "-S", tmp, "-B", str(build), "-G", generator,
                    f"-DCMAKE_C_COMPILER={cc}", f"-DCMAKE_CXX_COMPILER={cxx}",
                    "-DCMAKE_BUILD_TYPE=Release",
                    "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                    f"-DPERFECTHASH_ROOT_DIR={root}",
                    f"-DPERFECTHASH_ENABLE_NATIVE_ARCH={enabled}",
                    f"-DTEST_C={c}", f"-DTEST_CXX={cpp}",
                    f"-DTEST_RELEASE={release}", f"-DTEST_OPTION={option}",
                ],
                check=True,
                timeout=60,
            )
            commands = json.loads((build / "compile_commands.json").read_text())
            seen = set()
            for row in commands:
                flags = shlex.split(row["command"])
                suffix = Path(row["file"]).suffix
                is_release = "-DPH_RELEASE" in flags
                seen.add((suffix, is_release))
                expected = (c if suffix == ".c" else cpp).split()
                if is_release and suffix == ".c" and release:
                    expected.append(release)
                if option:
                    expected.append("-march=armv8.2-a")
                if native or (release and not is_release):
                    expected.append("-march=native")
                actual = [
                    f for f in flags if f.startswith(("-mcpu=", "-march=", "-mtune=", "-Wa,"))
                ]
                if actual != expected:
                    raise AssertionError(f"Expected {expected}, got {row['command']}")
            if not {(".c", True), (".cpp", True)} <= seen:
                raise AssertionError(f"Missing Release compile commands: {seen}")

        check(True)
        check(False, enabled="OFF")
        check(False, c="-mcpu=cortex-a78ae")
        check(False, cpp="-march=armv8.2-a")
        check(False, c="-march=native")
        check(False, release="-mcpu=cortex-a78ae")
        check(False, option="-march=armv8.2-a")
        check(False, option="SHELL:-O2 -march=armv8.2-a")
        check(False, option="$<$<COMPILE_LANGUAGE:C,CXX>:-march=armv8.2-a>")
        check(True, c="-Wa,-march=armv8-a+crc")
        check(True, c="-mtune=generic")


if __name__ == "__main__":
    main()
