# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Check generated CUDA solver flags and exercise the Debug device link."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from check_cuda_arch_default import choose_supported_explicit_arch

CONFIGS = ("Release", "RelWithDebInfo", "Debug")
PROFILE = {"-lineinfo", "--source-in-ptx"}
DEBUG = {"-g", "-G", "--source-in-ptx"}
ALIASES = {
    "--debug": "-g",
    "--device-debug": "-G",
    "--generate-line-info": "-lineinfo",
    "-src-in-ptx": "--source-in-ptx",
}


def split_args(command: str) -> list[str]:
    if os.name != "nt":
        return shlex.split(command)

    # Windows quotes and backslashes follow the native command-line rules.
    # Supply a dummy executable because argv[0] is parsed specially.
    import ctypes

    parse = ctypes.windll.shell32.CommandLineToArgvW
    parse.argtypes = (ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_int))
    parse.restype = ctypes.POINTER(ctypes.c_wchar_p)
    count = ctypes.c_int()
    args = parse("nvcc " + command, ctypes.byref(count))
    if not args:
        raise ctypes.WinError()
    try:
        return args[1 : count.value]
    finally:
        ctypes.windll.kernel32.LocalFree(args)


def read_toolchain(path: Path) -> tuple[list[str], list[str]]:
    settings = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        name, value = line.split("=", 1)
        settings[name] = os.fsdecode(bytes.fromhex(value))
    nvcc_args = []
    for key in ("CMAKE_CUDA_COMPILER_ARG1", "CMAKE_CUDA_FLAGS"):
        nvcc_args.extend(split_args(settings.get(key, "")))
    return [f"-D{k}={v}" for k, v in settings.items()], nvcc_args


def control_target(tmp: Path) -> Path:
    # Generate a command using the same compiler and configuration, without
    # solver options. Never build this object or override the toolchain flags.
    hook = tmp / "control.cmake"
    hook.write_text(
        r"""
# In script mode, use CMake's list and SHELL: parsing on the generated
# options. Escaped semicolons inside an argument are not list separators.
if(CMAKE_SCRIPT_MODE_FILE)
    cmake_minimum_required(VERSION 3.20)
    file(GLOB inputs "PerfectHashCuda*-*-CUDA.options")
    foreach(path IN LISTS inputs)
        file(READ "${path}" options)
        set(lines "")
        foreach(item IN LISTS options)
            if(item MATCHES "^SHELL:(.*)$")
                separate_arguments(args UNIX_COMMAND "${CMAKE_MATCH_1}")
                foreach(arg IN LISTS args)
                    string(APPEND lines "${arg}\n")
                endforeach()
            else()
                string(APPEND lines "${item}\n")
            endif()
        endforeach()
        file(WRITE "${path}.txt" "${lines}")
    endforeach()
    return()
endif()

# Exercise a duplicate Debug switch and a group on the separable solver.
# Use definitions so the group cannot hide extra debug or profiling flags.
set(solver_cuda "$<COMPILE_LANGUAGE:CUDA>")
set(solver_rdc "$<BOOL:$<TARGET_PROPERTY:CUDA_SEPARABLE_COMPILATION>>")
set(solver_group "SHELL:-DPH_SOLVER_GROUP -D 'PH_TAG=a\;b'")
add_compile_options(
    "$<$<AND:$<CONFIG:Debug>,${solver_cuda}>:-g>"
    "$<$<AND:$<CONFIG:RelWithDebInfo>,${solver_cuda},${solver_rdc}>:${solver_group}>")
get_directory_property(solver_inherited_options COMPILE_OPTIONS)
function(add_solver_control)
    set(src "${CMAKE_CURRENT_BINARY_DIR}/SolverControl.cu")
    file(WRITE "${src}" "")
    add_library(SolverControl OBJECT EXCLUDE_FROM_ALL "${src}")
    set_property(TARGET SolverControl PROPERTY COMPILE_OPTIONS "")
    target_compile_definitions(SolverControl PRIVATE ${PH_SOLVER_TEST_MARKERS})
    # Directory expressions can depend on target properties. Evaluate both
    # lists on the same target before CMake removes duplicate switches.
    foreach(target IN ITEMS PerfectHashCuda PerfectHashCudaPilot)
        get_target_property(options ${target} COMPILE_OPTIONS)
        set(suffix "$<CONFIG>-$<COMPILE_LANGUAGE>.options")
        file(GENERATE OUTPUT "${target}-inherited-${suffix}"
             CONTENT "${solver_inherited_options}" TARGET ${target})
        file(GENERATE OUTPUT "${target}-${suffix}"
             CONTENT "${options}" TARGET ${target})
    endforeach()
endfunction()
cmake_language(DEFER CALL add_solver_control)
""",
        encoding="utf-8",
    )
    return hook


def check_flags(
    build: Path, database: list[dict[str, str]], config: str, multi: bool, profile: bool
) -> None:
    solver = PROFILE if profile or config != "Release" else set()
    pilot = {"-lineinfo"}
    if config == "Debug":
        solver = DEBUG
        pilot = {"-G"}

    case = f"{config} profiling={'ON' if profile else 'default'}"

    def flags(source: str) -> Counter:
        # Older CMake versions only expose the object path in the command.
        commands = [
            row["command"]
            for row in database
            if Path(row["file"]).name == source
            and (
                not multi
                or f".dir/{config}/"
                in row.get("output", row["command"]).replace("\\", "/")
            )
        ]
        if len(commands) != 1:
            raise AssertionError(
                f"{case} {source} expected one command, got {len(commands)}"
            )
        args = split_args(commands[0])
        if source == "SolverControl.cu" and not {
            "-DPH_SOLVER_CONTROL",
            f"-DPH_SOLVER_{config}",
        }.issubset(args):
            raise AssertionError(f"{case} lost control definitions in {commands[0]}")
        return Counter(ALIASES.get(arg, arg) for arg in args)

    def options(target: str) -> Counter:
        path = build / f"{target}-{config}-CUDA.options.txt"
        raw = path.read_text(encoding="utf-8", errors="surrogateescape")
        return Counter(ALIASES.get(arg, arg) for arg in raw.splitlines())

    baseline = flags("SolverControl.cu")
    for source, target, expected in (
        ("Graph.cu", "PerfectHashCuda", solver),
        ("Coverage.cu", "PerfectHashCuda", solver),
        ("PilotMphfCuda.cu", "PerfectHashCudaPilot", pilot),
    ):
        actual = flags(source)
        inherited = options(f"{target}-inherited")
        if (
            target == "PerfectHashCuda"
            and config == "RelWithDebInfo"
            and not {"-DPH_SOLVER_GROUP", "-D", "PH_TAG=a;b"}.issubset(inherited)
        ):
            raise AssertionError(f"{case} lost grouped options in {inherited}")
        added = options(target) - inherited
        # Common compiler flags remain repeated on the command line. Directory
        # options can collapse with an identical target option into one switch.
        extra = {
            arg
            for arg in PROFILE | DEBUG
            if actual[arg] > baseline[arg] and (not inherited[arg] or added[arg])
        }
        if extra != expected:
            raise AssertionError(f"{case} {source} expected {expected}, got {extra}")
        print(case, source, sorted(extra), flush=True)


def main() -> None:
    cmake, source, generator, nvcc, settings, *options = sys.argv[1:]
    multi = generator == "Ninja Multi-Config"
    env = os.environ.copy()
    for key in (
        "CFLAGS",
        "CXXFLAGS",
        "LDFLAGS",
        "CUDAARCHS",
        "CUDAFLAGS",
        "CMAKE_BUILD_TYPE",
        "CMAKE_CONFIGURATION_TYPES",
        "CMAKE_TOOLCHAIN_FILE",
    ):
        env.pop(key, None)
    with tempfile.TemporaryDirectory(prefix="ph-solver-") as tmp:
        toolchain, nvcc_args = read_toolchain(Path(settings))
        hook = control_target(Path(tmp))
        arch = choose_supported_explicit_arch(nvcc, env, *nvcc_args)
        build = Path(tmp) / "build"
        if os.name == "nt":
            # The Windows message compiler writes headers into the source tree.
            copy = Path(tmp) / "source"
            for folder in ("cmake", "include", "scripts", "src"):
                shutil.copytree(Path(source) / folder, copy / folder)
            shutil.copy(Path(source) / "CMakeLists.txt", copy)
            source = str(copy)

        configure = [
            cmake,
            "-S",
            source,
            "-B",
            str(build),
            "-G",
            generator,
            *toolchain,
            *options,
            f"-DCMAKE_PROJECT_PerfectHash_INCLUDE={hook}",
            f"-DCMAKE_CUDA_COMPILER={nvcc}",
            f"-DCMAKE_CUDA_ARCHITECTURES={arch}-real",
            "-DPERFECTHASH_USE_CUDA=ON",
            "-DPERFECTHASH_ENABLE_TESTS=OFF",
            "-DPERFECTHASH_ENABLE_LLVM=OFF",
            "-DPERFECTHASH_BUILD_EXES=OFF",
        ]
        # Leave the option unset in the fresh cache to test its actual default.
        for profile in (False, True):
            if profile:
                configure.append("-DPERFECTHASH_CUDA_SOLVER_LINEINFO=ON")
            # Multi-config must select flags per configuration in a single tree.
            groups = [CONFIGS] if multi else [(config,) for config in CONFIGS]
            for configs in groups:
                args = [] if multi else [f"-DCMAKE_BUILD_TYPE={configs[0]}"]
                subprocess.run([*configure, *args], env=env, check=True)
                subprocess.run([cmake, "-P", hook], cwd=build, env=env, check=True)
                database = json.loads(
                    (build / "compile_commands.json").read_text(
                        encoding="utf-8", errors="surrogateescape"
                    )
                )
                for config in configs:
                    check_flags(build, database, config, multi, profile)
                if "Debug" in configs and not profile:
                    # Register limits on unoptimized callees fail at device link.
                    subprocess.run(
                        [
                            cmake,
                            "--build",
                            str(build),
                            "--config",
                            "Debug",
                            "--target",
                            "PerfectHashCuda",
                            "--parallel",
                            "2",
                        ],
                        env=env,
                        check=True,
                    )


if __name__ == "__main__":
    main()
