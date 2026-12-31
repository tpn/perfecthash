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
get_property(multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(multi_config)
    set(CMAKE_CONFIGURATION_TYPES Debug Release)
elseif(TEST_CONFIGS)
    set(CMAKE_CONFIGURATION_TYPES "${TEST_CONFIGS}")
endif()
# Use the parent compiler command for detection, then isolate the test flags.
set_property(DIRECTORY PROPERTY COMPILE_OPTIONS "")
set_property(DIRECTORY PROPERTY LINK_LIBRARIES "")
set(CMAKE_C_COMPILER_ARG1 "${TEST_ARG1}")
set(CMAKE_CXX_COMPILER_ARG1 "")
set(CMAKE_C_FLAGS "${TEST_C}")
set(CMAKE_CXX_FLAGS "${TEST_CXX}")
set(CMAKE_C_FLAGS_DEBUG "")
set(CMAKE_CXX_FLAGS_DEBUG "")
set(CMAKE_C_FLAGS_RELEASE "-DPH_RELEASE ${TEST_RELEASE}")
set(CMAKE_CXX_FLAGS_RELEASE "-DPH_RELEASE ${TEST_CPP_RELEASE}")
if(TEST_INTERFACE)
    if(TEST_INTERFACE STREQUAL "local")
        add_library(cpu_options INTERFACE)
    elseif(TEST_INTERFACE MATCHES "^(fallback|both|generic)$")
        add_library(cpu_options STATIC IMPORTED)
        target_compile_options(cpu_options INTERFACE\
 "$<$<CONFIG:Release>:-DPH_FALLBACK>")
        set_target_properties(cpu_options PROPERTIES
            IMPORTED_CONFIGURATIONS RELEASE
            IMPORTED_LOCATION_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/libcpu.a")
        if(TEST_INTERFACE STREQUAL "both")
            set_target_properties(cpu_options PROPERTIES
                IMPORTED_CONFIGURATIONS "DEBUG;RELEASE"
                IMPORTED_LOCATION_DEBUG "${CMAKE_CURRENT_SOURCE_DIR}/libcpud.a")
        elseif(TEST_INTERFACE STREQUAL "generic")
            set_property(TARGET cpu_options PROPERTY IMPORTED_LOCATION
                         "${CMAKE_CURRENT_SOURCE_DIR}/libcpu-default.a")
        endif()
    else()
        add_library(cpu_options INTERFACE IMPORTED)
    endif()
    target_compile_options(cpu_options INTERFACE "${TEST_OPTION}")
    if(TEST_INTERFACE STREQUAL "mapped" OR TEST_INTERFACE STREQUAL "local")
        set_property(TARGET cpu_options PROPERTY MAP_IMPORTED_CONFIG_DEBUG Release)
    endif()
    if(TEST_INTERFACE STREQUAL "property")
        add_compile_options("$<TARGET_PROPERTY:cpu_options,INTERFACE_COMPILE_OPTIONS>")
    elseif(TEST_INTERFACE STREQUAL "conditional")
        link_libraries("$<$<CONFIG:Release>:cpu_options>")
    elseif(TEST_INTERFACE STREQUAL "guarded")
        add_library(ph::cpu ALIAS cpu_options)
        link_libraries("$<BUILD_INTERFACE:$<$<BOOL:ON>:ph::cpu>>")
    elseif(TEST_INTERFACE STREQUAL "group")
        add_library(base INTERFACE)
        link_libraries("$<BUILD_INTERFACE:base$<SEMICOLON>cpu_options>")
    elseif(TEST_INTERFACE STREQUAL "negated")
        link_libraries("$<$<NOT:$<CONFIG:Debug>>:cpu_options>")
    else()
        link_libraries(cpu_options)
    endif()
elseif(TEST_BOUNDARY STREQUAL "backslash")
    add_compile_options("-DPH_TAG=a\\\\" "${TEST_OPTION}")
elseif(TEST_BOUNDARY)
    add_compile_options("-DOPEN=[" "${TEST_OPTION}" "-DCLOSE=]")
else()
    add_compile_options("${TEST_OPTION}")
endif()
include("${PERFECTHASH_ROOT_DIR}/cmake/PerfectHashTargets.cmake")
add_library(probe OBJECT probe.c probe.cpp)
perfecthash_apply_common_settings(probe)
"""


def check_sve2(build, cmake, root, cc, cxx, generator, *cmake_args):
    """Check C++ target changes and an explicit pre-SVE CPU under -Werror."""
    probe = build / "src/PerfectHash/CMakeFiles/ph_sve2_bitperm_probe/build_Release"
    for c, cpp in (
        ("", ""), ("", "-march=armv8-a"), ("", ""),
        ("-mcpu=cortex-a53 -Werror", ""),
    ):
        subprocess.run(
            [
                cmake, "-S", root, "-B", str(build), "-G", generator, *cmake_args,
                f"-DCMAKE_C_COMPILER={cc}", f"-DCMAKE_CXX_COMPILER={cxx}",
                "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CONFIGURATION_TYPES=Debug",
                f"-DCMAKE_C_FLAGS={c}", f"-DCMAKE_CXX_FLAGS={cpp}",
                "-DCMAKE_C_FLAGS_DEBUG=-finvalid-inactive-debug-flag",
                "-DCMAKE_DISABLE_FIND_PACKAGE_LLVM=TRUE",
                "-DPERFECTHASH_ENABLE_INSTALL=OFF", "-DPERFECTHASH_BUILD_EXES=OFF",
                "-DPERFECTHASH_ENABLE_TESTS=OFF", "-DPERFECTHASH_USE_CUDA=OFF",
                "-DPERFECTHASH_REQUIRE_ARM64_SVE2_BITPERM_BUILD=ON",
            ],
            check=True,
            timeout=90,
        )
        flags = next(line for line in (probe / "build.ninja").read_text().splitlines()
                     if line.lstrip().startswith("FLAGS = "))
        options = shlex.split(flags)
        if not set(shlex.split(c)) <= set(options):
            raise AssertionError(f"Missing C flags {c!r} in probe {flags}")
        if ("-march=native" in options) != (not c and not cpp):
            raise AssertionError(
                f"C target {c!r}, C++ target {cpp!r} produced probe {flags}"
            )


def main():
    cmake, root, cc, cxx, generator, *cmake_args = sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix="ph-native-arch-") as tmp:
        src = Path(tmp)
        build = src / "build"
        if cmake_args and cmake_args[-1] == "--sve2":
            check_sve2(build, cmake, root, cc, cxx, generator, *cmake_args[:-1])
            return
        (src / "CMakeLists.txt").write_text(PROJECT)
        (src / "probe.c").touch()
        (src / "probe.cpp").touch()

        def check(
            native,
            *,
            c="",
            cpp="",
            release="",
            option="",
            enabled="ON",
            release_only=False,
            option_flags="-march=armv8.2-a",
            debug_flags=None,
            build_type="Release",
            cpp_only=False,
            configs="",
            arg1="",
            cpp_release="",
            boundary="",
            interface=False,
        ):
            subprocess.run(
                [
                    cmake, "-S", tmp, "-B", str(build), "-G", generator, *cmake_args,
                    f"-DCMAKE_C_COMPILER={cc}", f"-DCMAKE_CXX_COMPILER={cxx}",
                    f"-DCMAKE_BUILD_TYPE={build_type}", f"-DTEST_CONFIGS={configs}",
                    "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                    f"-DPERFECTHASH_ROOT_DIR={root}",
                    f"-DPERFECTHASH_ENABLE_NATIVE_ARCH={enabled}",
                    f"-DTEST_C={c}", f"-DTEST_CXX={cpp}", f"-DTEST_ARG1={arg1}",
                    f"-DTEST_RELEASE={release}", f"-DTEST_CPP_RELEASE={cpp_release}",
                    f"-DTEST_OPTION={option}", f"-DTEST_BOUNDARY={boundary}",
                    f"-DTEST_INTERFACE={interface}",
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
                inputs = shlex.split(f"{arg1} {c}" if suffix == ".c" else cpp)
                expected = [f for f in inputs if f and not f.startswith(("-D", "-I"))]
                if is_release:
                    expected.extend(
                        shlex.split(release if suffix == ".c" else cpp_release)
                    )
                applies = (is_release or not release_only or debug_flags) and (
                    not cpp_only or suffix == ".cpp"
                )
                # Interface options follow the target's own compile options.
                default = native or (
                    (release or cpp_release or release_only) and not is_release
                )
                if default and interface:
                    expected.append("-march=native")
                # Imported location fallback differs across CMake versions.
                # In either case the project must not add a native default.
                if interface == "fallback":
                    applies = "-DPH_FALLBACK" in flags
                if option and applies:
                    selected = (
                        option_flags
                        if is_release or debug_flags is None
                        else debug_flags
                    )
                    expected.extend(shlex.split(selected))
                if default and not interface:
                    expected.append("-march=native")
                actual = [
                    f
                    for f in flags
                    if f.startswith(
                        (
                            "-mcpu=",
                            "-march=",
                            "-mtune=",
                            "-Wa,",
                            "-Xassembler",
                            "-Xlinker",
                            "-rpath",
                            "/clang:-m",
                        )
                    )
                ]
                if actual != expected:
                    raise AssertionError(f"Expected {expected}, got {row['command']}")
            required_configs = (build_type == "Release",)
            if generator == "Ninja Multi-Config":
                required_configs = (True, False)
            required = {
                (suffix, config)
                for suffix in (".c", ".cpp")
                for config in required_configs
            }
            if not required <= seen:
                raise AssertionError(f"Missing compile commands: {required - seen}")

        check(True)
        check(False, enabled="OFF")
        check(False, c="-mcpu=cortex-a78ae")
        check(False, c=r"-Iinc\\ -march=armv8.2-a")
        check(False, option=r"SHELL:-Iinc\\ -march=armv8.2-a")
        check(False, c="-DOPEN=[ -march=armv8.2-a -DCLOSE=]")
        check(False, arg1="-mcpu=cortex-a78ae")
        check(False, c="-Xlinker -rpath -Xlinker '' -march=armv8.2-a")
        check(False, cpp="-march=armv8.2-a")
        check(False, c="-march=native")
        check(False, release="-mcpu=cortex-a78ae")
        check(False, cpp_release="-march=armv8.2-a")
        check(False, cpp="/clang:-mcpu=cortex-a78ae")
        if generator != "Ninja Multi-Config":
            check(False, release="-mcpu=cortex-a78ae", configs="Debug")
            check(True, release="-mcpu=cortex-a78ae", build_type="Debug")
            check(True, release="-mcpu=cortex-a78ae", build_type="")
        check(False, option="-march=armv8.2-a")
        check(False, option="-march=armv8.2-a", boundary="backslash")
        check(False, option="$<LOWER_CASE:-MARCH=ARMV8.2-A>")
        check(False, option="-$<LOWER_CASE:MARCH>=armv8.2-a")
        check(
            False,
            option="$<IF:$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>,-Xcompiler=-,->march=armv8.2-a",
        )
        check(True, option="-O$<IF:$<C_COMPILER_ID:GNU>,3,2>", option_flags="")
        check(True, option="-I$<BUILD_INTERFACE:/include>", option_flags="")
        check(
            False,
            option="-$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:Xcompiler=->march=armv8.2-a",
        )
        check(
            False,
            option="-m$<IF:$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>,cpu=x,arch=armv8.2-a>",
        )
        check(
            True,
            option="$<$<BOOL:$<TARGET_PROPERTY:POSITION_INDEPENDENT_CODE>>:-Wall>",
            option_flags="",
        )
        check(False, option="-march=armv8.2-a", interface=True)
        check(False, option="-march=armv8.2-a", interface="property")
        check(False, option="-march=armv8.2-a", interface="guarded")
        check(False, option="-march=armv8.2-a", interface="group")
        configs = (
            ("Release",) if generator == "Ninja Multi-Config" else ("Debug", "Release")
        )
        for config in configs:
            for mode in ("conditional", "negated"):
                check(False, option="-march=armv8.2-a", interface=mode,
                      release_only=True, build_type=config)
            guarded_arch = "$<$<CONFIG:Release>:-march=armv8.2-a>"
            for mode in ("local", "both", "generic"):
                check(False, option=guarded_arch, interface=mode, release_only=True,
                      build_type=config)
            check(False, option=guarded_arch, interface="mapped", build_type=config)
            check(False, option=guarded_arch, interface="fallback", build_type=config)
            check(
                True,
                option="$<$<CONFIG:Release>:-O3>;-Wa,-march=armv8-a",
                interface="mapped",
                option_flags="-Wa,-march=armv8-a",
                build_type=config,
            )
        check(False, option="SHELL:-O2 -march=armv8.2-a")
        check(False, option="SHELL:-O2 -march=armv8.2-a", boundary="brackets")
        check(
            False,
            option="$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=>-march=armv8.2-a",
        )
        check(False, option="-O3$<SEMICOLON>-march=armv8.2-a")
        check(
            False,
            option="-Iinc_1_;-Xassembler;-Iinc[1];-march=armv8.2-a",
            option_flags="-Xassembler -march=armv8.2-a",
        )
        check(True, option="$<$<C_COMPILER_ID:GNU>:-Wall>;-Wa,-march=armv8-a",
              option_flags="-Wa,-march=armv8-a")
        check(
            False,
            option="$<BUILD_INTERFACE:-Xassembler;--noexecstack>;-Xassembler;-march=armv8.2-a",
            option_flags="-Xassembler -march=armv8.2-a",
        )
        check(True, option="$<$<C_COMPILER_ID:GNU>:-Wall>;-Xassembler;-march=armv8-a",
              option_flags="-Xassembler -march=armv8-a")
        check(
            True,
            option="$<$<C_COMPILER_ID:GNU>:-Wall>;SHELL:-Xassembler -march=armv8-a",
            option_flags="-Xassembler -march=armv8-a",
        )
        check(
            False,
            option="$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-g;-Wa,>-march=armv8.2-a",
        )
        check(
            True,
            option="-Itest-march-flags;$<$<C_COMPILER_ID:GNU>:-Wall>",
            option_flags="",
        )
        check(False, option=r"-DPH_TAG=a\;-Xassembler;-march=armv8.2-a")
        check(
            False,
            option="-Xassembler;--noexecstack;-Xassembler;-march=armv8.2-a",
            option_flags="-Xassembler -march=armv8.2-a",
        )
        check(False, option="$<IF:$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>,"
                            "-Xcompiler=-march,-march>=armv8.2-a")
        check(False, option="$<$<COMPILE_LANGUAGE:C,CXX>:-march=armv8.2-a>")
        check(False, option="SHELL:-O2 '-march=armv8.2-a'")
        check(False, option="$<$<CONFIG:Debug,Release>:-march=armv8.2-a>")
        check(
            False,
            option="$<$<COMPILE_LANGUAGE:C>:-O3>$<$<COMPILE_LANGUAGE:CXX>:-march=armv8.2-a>",
            cpp_only=True,
        )
        check(
            True,
            option="$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-march=x>",
            option_flags="",
        )
        check(True, option="$<$<COMPILE_LANGUAGE:ASM>:-march=armv8-a>", option_flags="")
        for guarded in (
            "$<$<CONFIG:Release>:-march=armv8.2-a>",
            "$<$<CONFIG:Debug>:-O0>$<$<CONFIG:Release>:-march=armv8.2-a>",
            "$<$<CONFIG:Release>:-O3;-march=armv8.2-a>",
            "$<$<CONFIG:Release>:-O3$<SEMICOLON>-march=armv8.2-a>",
            "$<$<CONFIG:Release>:$<$<COMPILE_LANGUAGE:C,CXX>:-march=armv8.2-a>>",
        ):
            check(False, option=guarded, release_only=True)
            if generator != "Ninja Multi-Config":
                check(True, option=guarded, release_only=True, build_type="Debug")
        check(
            False,
            option="$<IF:$<CONFIG:Debug>,-O0;-g,-march=armv8.2-a>",
            release_only=True,
        )
        check(
            False,
            option="SHELL:$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler >"
            "-march=armv8.2-a",
        )
        check(
            False,
            option=("$<$<COMPILE_LANGUAGE:C,CXX>:SHELL:-Wa,"
                    "$<IF:$<CONFIG:Debug>,-g,-g -march=armv8.2-a>>"),
            option_flags="-Wa,-g -march=armv8.2-a",
            debug_flags="-Wa,-g",
            release_only=True,
        )
        check(
            False,
            option=("$<$<COMPILE_LANGUAGE:C,CXX>:"
                    "$<IF:$<CONFIG:Release>,-march=armv8.2-a,-mcpu=generic>>"),
            debug_flags="-mcpu=generic",
        )
        check(
            True,
            option=("-Xassembler;$<$<CONFIG:Debug>:-march=armv8-a>;"
                    "$<$<CONFIG:Release>:-march=armv8-a+crc>"),
            option_flags="-Xassembler -march=armv8-a+crc",
            debug_flags="-Xassembler -march=armv8-a",
        )
        check(
            False,
            option="-Xassembler;$<IF:$<CONFIG:Debug>,-g,--noexecstack>;-march=armv8.2-a",
            option_flags="-Xassembler -march=armv8.2-a",
        )
        check(True, option="-Xassembler;-march=armv8-a+crc",
              option_flags="-Xassembler -march=armv8-a+crc")
        check(True, option="$<$<COMPILE_LANGUAGE:C,CXX>:-Wa,-march=armv8-a+crc>",
              option_flags="-Wa,-march=armv8-a+crc")
        check(
            True,
            option="-Wa,-march=$<IF:$<CONFIG:Debug>,armv8-a,armv8-a+crc>",
            option_flags="-Wa,-march=armv8-a+crc",
            debug_flags="-Wa,-march=armv8-a",
        )
        check(
            True,
            option="-Wa,$<IF:$<CONFIG:Debug>,-march=armv8-a,-march=armv8-a+crc>",
            option_flags="-Wa,-march=armv8-a+crc",
            debug_flags="-Wa,-march=armv8-a",
        )
        check(
            True,
            option="$<$<BOOL:1>:-Wa,-march=armv8-a+crc>",
            option_flags="-Wa,-march=armv8-a+crc",
        )
        check(
            True,
            option="-Xassembler;$<IF:$<CONFIG:Debug>,-march=armv8-a,-march=armv8-a+crc>",
            option_flags="-Xassembler -march=armv8-a+crc",
            debug_flags="-Xassembler -march=armv8-a",
        )
        check(
            True,
            option="$<$<BOOL:1>:-Wa,>-march=armv8-a",
            option_flags="-Wa,-march=armv8-a",
        )
        check(True, c="-Xassembler -march=armv8-a+crc")
        check(True, c="-Wa,-march=armv8-a+crc")
        check(True, c=r"-Wa,-march=armv8-a+crc -Iinc\\ -Iother")
        check(True, c="-mtune=generic")


if __name__ == "__main__":
    main()
