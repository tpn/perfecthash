# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Check targeted Windows runtime staging in a separate Release build."""

import argparse
import subprocess
import tempfile
from pathlib import Path


# Give the real targets separate runtime directories without adding test
# switches to the project. Ask the generator where it will put the files.
SETUP = r"""
function(separate_checkers)
    if(TARGET wide-check AND TARGET route-check)
        get_target_property(kind PerfectHash::PerfectHashOnlineCore TYPE)
        if(NOT WIN32 OR NOT kind STREQUAL "SHARED_LIBRARY")
            message(FATAL_ERROR "This check requires a Windows shared SDK")
        endif()
        set_target_properties(route-check PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/route only")
        set_target_properties(wide-check PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/wide only")
        file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/paths-$<CONFIG>.txt"
             CONTENT "${PerfectHash_CONFIG}\n$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>\n$<TARGET_FILE:route-check>\n$<TARGET_FILE:wide-check>\n")
    endif()
endfunction()
cmake_language(DEFER CALL separate_checkers)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path,
                        help="directory containing the installed PerfectHashConfig.cmake")
    parser.add_argument("-G", dest="generator", help="CMake generator")
    parser.add_argument("-A", dest="platform", help="generator platform, e.g. ARM64")
    parser.add_argument("-T", dest="toolset", help="generator toolset")
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    package = args.package.resolve()
    config = package / "PerfectHashConfig.cmake"
    if not config.is_file():
        parser.error("pass the directory containing PerfectHashConfig.cmake")
    options = []
    for flag, value in (("-G", args.generator), ("-A", args.platform),
                        ("-T", args.toolset)):
        if value:
            options.extend((flag, value))
    # MSBuild warns against incremental builds inside the system TEMP.
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        root = Path(tmp).resolve()
        build = root / "build"
        include = root / "setup.cmake"
        include.write_text(SETUP, encoding="utf-8")
        subprocess.run([
            "cmake", *options, "-S", source, "-B", build, "-DBUILD_TESTING=OFF",
            "-DNETWORKING_TEST_WIDE=ON", "-DNETWORKING_TEST_PHPREFIX=ON",
            "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CONFIGURATION_TYPES=Release",
            "-DCMAKE_TRY_COMPILE_CONFIGURATION=Release",
            "-DPerfectHash_DIR=" + package.as_posix(),
            "-DCMAKE_PROJECT_INCLUDE=" + include.as_posix(),
        ], check=True)
        paths = (build / "paths-Release.txt").read_text(encoding="utf-8")
        selected, dll, route, wide = map(Path, paths.splitlines())
        if not selected.samefile(config):
            raise RuntimeError(f"CMake selected a different SDK at {selected}")
        if route.parent != build / "route only" or wide.parent != build / "wide only":
            raise RuntimeError("expected separate runtime directories in the test build")
        expected = dll.read_bytes()
        for target, own, other in (("route-check", route, wide),
                                   ("wide-check", wide, route)):
            staged = own.parent / dll.name
            timestamp = None
            for _ in range(2):
                subprocess.run(["cmake", "--build", build, "--config", "Release",
                                "--target", target], check=True)
                current = own.stat().st_mtime_ns
                if timestamp is not None and timestamp != current:
                    raise RuntimeError(f"relinked {target} during DLL repair")
                timestamp = current
                if (other.parent / dll.name).exists() or staged.read_bytes() != expected:
                    raise RuntimeError(f"incorrect runtime staging for {target}")
                staged.resolve(strict=True).relative_to(build)
                if staged.samefile(dll):
                    raise RuntimeError("expected a copy of the SDK DLL")
                staged.unlink()


if __name__ == "__main__":
    main()
