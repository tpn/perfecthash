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
from pathlib import Path

from check_cuda_arch_default import choose_supported_explicit_arch

CONFIGS = ("Release", "RelWithDebInfo", "Debug")
PROFILE = {"-lineinfo", "--source-in-ptx"}
DEBUG = {"-G", "--source-in-ptx"}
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


def solver_flags(value: str) -> list[str]:
    return [
        arg for arg in split_args(value) if ALIASES.get(arg, arg) not in PROFILE | DEBUG
    ]


def join_args(args: list[str]) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline(args)
    return " ".join(shlex.quote(arg) for arg in args)


def read_toolchain(path: Path, tmp: Path) -> tuple[list[str], list[str]]:
    settings = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        name, value = line.split("=", 1)
        settings[name] = bytes.fromhex(value).decode("utf-8")

    nvcc_args = []
    overrides = []
    for key in ("CMAKE_CUDA_COMPILER_ARG1", "CMAKE_CUDA_FLAGS"):
        value = settings.get(key, "")
        kept = solver_flags(value)
        nvcc_args.extend(kept)
        if kept != split_args(value):
            settings[key] = join_args(kept)
            overrides.append(key)

    # A toolchain can FORCE flags after processing -D options. Reapply only
    # the filtered settings. Read their literal values as data in CMake.
    if overrides and "CMAKE_TOOLCHAIN_FILE" in settings:
        wrapper = tmp / "solver.cmake"
        lines = []
        for name in ["CMAKE_TOOLCHAIN_FILE", *overrides]:
            (tmp / name).write_text(settings[name], encoding="utf-8")
            lines.append(f'file(READ "${{CMAKE_CURRENT_LIST_DIR}}/{name}" _value)')
            if name == "CMAKE_TOOLCHAIN_FILE":
                lines.append('include("${_value}")')
            else:
                lines.append(f'set({name} "${{_value}}" CACHE STRING "" FORCE)')
                lines.append(f'set({name} "${{_value}}")')
        wrapper.write_text("\n".join(lines) + "\n", encoding="utf-8")
        settings["CMAKE_TOOLCHAIN_FILE"] = str(wrapper)

    return [f"-D{k}={v}" for k, v in settings.items()], nvcc_args


def check_flags(
    database: list[dict[str, str]], config: str, multi: bool, profile: bool
) -> None:
    solver = PROFILE if profile or config != "Release" else set()
    pilot = {"-lineinfo"}
    if config == "Debug":
        solver = DEBUG
        pilot = {"-G"}

    for source, expected in (
        ("Graph.cu", solver),
        ("Coverage.cu", solver),
        ("PilotMphfCuda.cu", pilot),
    ):
        # Older CMake versions only expose the object path in the command.
        commands = [
            row["command"]
            for row in database
            if Path(row["file"]).name == source
            and (not multi or f".dir/{config}/" in row["command"].replace("\\", "/"))
        ]
        case = f"{config} profiling={'ON' if profile else 'default'} {source}"
        if len(commands) != 1:
            raise AssertionError(f"{case} expected one command, got {len(commands)}")
        args = split_args(commands[0])
        flags = {ALIASES.get(arg, arg) for arg in args}
        actual = flags & (PROFILE | DEBUG)
        if actual != expected:
            raise AssertionError(
                f"{case} expected {expected}, got {actual}\n{commands[0]}"
            )
        if config == "Debug" and source != "PilotMphfCuda.cu" and "-g" not in flags:
            raise AssertionError(f"{case} missing -g\n{commands[0]}")
        print(case, sorted(actual), flush=True)


def main() -> None:
    cmake, source, generator, nvcc, settings, *options = sys.argv[1:]
    multi = generator == "Ninja Multi-Config"
    env = os.environ.copy()
    for key in (
        "CUDAARCHS",
        "CUDAFLAGS",
        "CMAKE_BUILD_TYPE",
        "CMAKE_CONFIGURATION_TYPES",
        "CMAKE_TOOLCHAIN_FILE",
    ):
        env.pop(key, None)
    # Preserve compiler selection, including quoted paths with flag-like words.
    example = '-ccbin "toolchains/gcc -G" -lineinfo --source-in-ptx'
    if split_args(join_args(solver_flags(example))) != ["-ccbin", "toolchains/gcc -G"]:
        raise AssertionError("CUDA flag filtering changed a quoted compiler path")

    with tempfile.TemporaryDirectory(prefix="ph-solver-") as tmp:
        toolchain, nvcc_args = read_toolchain(Path(settings), Path(tmp))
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
                database = json.loads(
                    (build / "compile_commands.json").read_text(encoding="utf-8")
                )
                for config in configs:
                    check_flags(database, config, multi, profile)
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
