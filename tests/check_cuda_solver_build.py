# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Check generated CUDA solver flags and exercise the Debug device link."""

from __future__ import annotations

import json
import os
import re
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


def toolchain_option(option: str) -> str:
    # Keep host compiler selection and quoting intact. Only discard switches
    # that would mask the project's per-configuration CUDA flag policy.
    key, _, value = option.partition("=")
    if key not in ("-DCMAKE_CUDA_FLAGS", "-DCMAKE_CUDA_COMPILER_ARG1"):
        return option
    words = re.split(r"(\s+)", value)
    kept = []
    for word in words:
        flag = word.strip("'\"")
        if ALIASES.get(flag, flag) not in PROFILE | DEBUG:
            kept.append(word)
    return key + "=" + "".join(kept)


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
        args = (word.strip("'\"") for word in commands[0].split())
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
    cmake, source, generator, nvcc, *toolchain = sys.argv[1:]
    multi = generator == "Ninja Multi-Config"
    env = os.environ.copy()
    for key in ("CUDAARCHS", "CUDAFLAGS", "CMAKE_BUILD_TYPE"):
        env.pop(key, None)
    separator = toolchain.index("--")
    arch = choose_supported_explicit_arch(nvcc, env, *toolchain[separator + 1 :])

    with tempfile.TemporaryDirectory(prefix="ph-solver-") as tmp:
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
            *(toolchain_option(arg) for arg in toolchain[:separator]),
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
