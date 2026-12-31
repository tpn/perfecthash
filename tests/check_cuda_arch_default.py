# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Verify CMAKE_CUDA_ARCHITECTURES 'native' default and explicit/disabled overrides."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def parse_cmake_version(cmake_exe: str) -> tuple[int, int]:
    res = subprocess.run(
        [cmake_exe, "--version"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=30,
        check=False,
    )
    if res.returncode != 0:
        raise AssertionError(f"cmake --version failed:\n{res.stdout}")
    match = re.search(r"cmake version (\d+)\.(\d+)", res.stdout, re.IGNORECASE)
    if not match:
        raise AssertionError(f"Unable to parse CMake version from:\n{res.stdout}")
    return int(match.group(1)), int(match.group(2))


def read_cached_cuda_arch(build_dir: Path) -> str:
    cache_path = build_dir / "CMakeCache.txt"
    if not cache_path.is_file():
        raise AssertionError(f"Missing CMakeCache.txt in {build_dir}")
    for line in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("CMAKE_CUDA_ARCHITECTURES:"):
            _, _, value = line.partition("=")
            return value.strip()
    raise AssertionError(f"CMAKE_CUDA_ARCHITECTURES not found in {cache_path}")


def probe_visible_gpu_arches(cuda_compiler: str, env: dict[str, str]) -> set[str]:
    """Probe visible GPU compute capabilities using __nvcc_device_query."""
    arches: set[str] = set()
    query_candidates: list[Path] = []
    if cuda_compiler:
        query_candidates.append(
            Path(cuda_compiler).resolve().parent / "__nvcc_device_query"
        )
        query_candidates.append(
            Path(cuda_compiler).resolve().parent / "__nvcc_device_query.exe"
        )
    for candidate in (*query_candidates, Path("__nvcc_device_query")):
        try:
            dq = subprocess.run(
                [str(candidate)],
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=30,
                check=False,
            )
        except FileNotFoundError:
            continue
        if dq.returncode == 0 and dq.stdout.strip():
            for tok in re.split(r"[,;\s]+", dq.stdout.strip()):
                cleaned = tok.strip().replace(".", "")
                if cleaned.isdigit():
                    arches.add(cleaned)
            if arches:
                return arches

    if env.get("CUDA_VISIBLE_DEVICES", "unset") not in ("", "-1"):
        try:
            smi = subprocess.run(
                ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=30,
                check=False,
            )
            if smi.returncode == 0:
                for raw_cap in smi.stdout.splitlines():
                    cleaned = raw_cap.strip().replace(".", "")
                    if cleaned.isdigit():
                        arches.add(cleaned)
        except FileNotFoundError:
            pass
    return arches


def choose_supported_explicit_arch(
    cuda_compiler: str, env: dict[str, str], *compiler_args: str
) -> str:
    """Pick an explicit SM number supported by the active nvcc toolchain."""
    nvcc = cuda_compiler or "nvcc"
    try:
        res = subprocess.run(
            [nvcc, *compiler_args, "--list-gpu-arch"],
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
        if res.returncode == 0:
            supported: list[str] = []
            for line in res.stdout.splitlines():
                match = re.search(r"compute_(\d+)", line.strip())
                if match:
                    supported.append(match.group(1))
            for preferred in ("89", "90", "86", "80", "75", "120"):
                if preferred in supported:
                    return preferred
            if supported:
                return supported[-1]
    except FileNotFoundError:
        pass
    return "75"


def main() -> int:
    if len(sys.argv) < 5:
        raise SystemExit(
            "Usage: check_cuda_arch_default.py <cmake> <source_dir> "
            "<c_compiler> <cxx_compiler> [cuda_compiler] [generator] "
            "[has_nvjitlink] [toolkit_bin]"
        )

    cmake_exe = sys.argv[1]
    source_dir = Path(sys.argv[2]).resolve()
    c_compiler = sys.argv[3]
    cxx_compiler = sys.argv[4]
    cuda_compiler = sys.argv[5] if len(sys.argv) >= 6 and sys.argv[5] else ""
    generator = sys.argv[6] if len(sys.argv) >= 7 and sys.argv[6] else ""

    cmake_ver = parse_cmake_version(cmake_exe)
    clean_env = dict(os.environ)
    clean_env.pop("CUDAARCHS", None)

    base_args = [
        cmake_exe,
        "-S",
        str(source_dir),
        f"-DCMAKE_C_COMPILER={c_compiler}",
        f"-DCMAKE_CXX_COMPILER={cxx_compiler}",
        "-DPERFECTHASH_USE_CUDA=ON",
        "-DPERFECTHASH_ENABLE_TESTS=OFF",
        "-DPERFECTHASH_ENABLE_LLVM=OFF",
    ]
    if cuda_compiler:
        base_args.append(f"-DCMAKE_CUDA_COMPILER={cuda_compiler}")
    # The no-compiler fixture cannot infer the toolkit from nvcc. Preserve
    # the toolkit selected by the outer build even when it is off PATH.
    if len(sys.argv) > 8 and sys.argv[8]:
        base_args.append(f"-DCUDAToolkit_ROOT={Path(sys.argv[8]).parent}")
    if generator:
        base_args.extend(["-G", generator])

    # 1. Unset CMAKE_CUDA_ARCHITECTURES & unset CUDAARCHS -> defaults to "native"
    #    when CMake >= 3.24 and a GPU is visible to __nvcc_device_query.
    host_caps = probe_visible_gpu_arches(cuda_compiler, clean_env)

    with tempfile.TemporaryDirectory(prefix="ph-cuda-arch-def-") as tmp_def:
        res = subprocess.run(
            [*base_args, "-B", tmp_def],
            env=clean_env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=180,
            check=False,
        )
        if res.returncode != 0:
            raise AssertionError(
                "CMake configure without CMAKE_CUDA_ARCHITECTURES failed:\n"
                f"{res.stdout}"
            )
        arch_val = read_cached_cuda_arch(Path(tmp_def))
        arch_tokens = {
            tok.split("-")[0].strip() for tok in arch_val.split(";") if tok.strip()
        }
        if cmake_ver >= (3, 24) and host_caps:
            if arch_val != "native" and not (arch_tokens & host_caps):
                raise AssertionError(
                    f"Expected 'native' or GPU arch in {sorted(host_caps)}, "
                    f"got '{arch_val}'"
                )
        elif not arch_tokens:
            raise AssertionError(
                f"Expected non-empty CMAKE_CUDA_ARCHITECTURES, got '{arch_val}'"
            )

    # 2. Explicit -DCMAKE_CUDA_ARCHITECTURES=<sm> -> preserved verbatim.
    explicit_arch = choose_supported_explicit_arch(cuda_compiler, clean_env)
    with tempfile.TemporaryDirectory(prefix="ph-cuda-arch-exp-") as tmp_exp:
        res = subprocess.run(
            [*base_args, "-B", tmp_exp, f"-DCMAKE_CUDA_ARCHITECTURES={explicit_arch}"],
            env=clean_env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=180,
            check=False,
        )
        if res.returncode != 0:
            raise AssertionError(
                "CMake configure with explicit "
                f"CMAKE_CUDA_ARCHITECTURES={explicit_arch} failed:\n"
                f"{res.stdout}"
            )
        arch_val = read_cached_cuda_arch(Path(tmp_exp))
        if arch_val != explicit_arch:
            raise AssertionError(
                f"Expected explicit CMAKE_CUDA_ARCHITECTURES='{explicit_arch}', "
                f"got '{arch_val}'"
            )

    # 3. PERFECTHASH_ENABLE_NATIVE_ARCH=OFF -> must not force "native" even when a GPU
    #    is visible (portable distribution / packaging builds).
    with tempfile.TemporaryDirectory(prefix="ph-cuda-arch-nonative-") as tmp_nonative:
        res = subprocess.run(
            [*base_args, "-B", tmp_nonative, "-DPERFECTHASH_ENABLE_NATIVE_ARCH=OFF"],
            env=clean_env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=180,
            check=False,
        )
        if res.returncode != 0:
            raise AssertionError(
                "CMake configure with PERFECTHASH_ENABLE_NATIVE_ARCH=OFF failed:\n"
                f"{res.stdout}"
            )
        arch_val = read_cached_cuda_arch(Path(tmp_nonative))
        if arch_val == "native" or not arch_val:
            raise AssertionError(
                "Expected non-'native' compiler default CMAKE_CUDA_ARCHITECTURES when "
                f"PERFECTHASH_ENABLE_NATIVE_ARCH=OFF, got '{arch_val}'"
            )

    # 4. GPU-less configure (CUDA_VISIBLE_DEVICES="-1") -> must not force "native"
    #    (which would fail nvcc -arch=native on headless/conda build hosts).
    #    Note: "-1" hides CUDA devices on both Linux and Windows (where setting an
    #    env var to "" deletes it from the child process environment).
    gpuless_env = dict(clean_env, CUDA_VISIBLE_DEVICES="-1")
    with tempfile.TemporaryDirectory(prefix="ph-cuda-arch-nogpu-") as tmp_nogpu:
        res = subprocess.run(
            [*base_args, "-B", tmp_nogpu],
            env=gpuless_env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=180,
            check=False,
        )
        if res.returncode != 0:
            raise AssertionError(
                "CMake GPU-less configure (CUDA_VISIBLE_DEVICES='-1') failed:\n"
                f"{res.stdout}"
            )
        arch_val = read_cached_cuda_arch(Path(tmp_nogpu))
        if arch_val == "native" or not arch_val:
            raise AssertionError(
                "Expected compiler default non-'native' CMAKE_CUDA_ARCHITECTURES "
                f"when no GPU is visible, got '{arch_val}'"
            )

    # The example also selects an architecture for its fetched solver when
    # AOT lookup is off. Exercise that path without requiring two toolkits
    # or a physical Pascal GPU. Check the actual target, not its cache.
    if (
        sys.platform == "linux"
        and cmake_ver >= (3, 24)
        and len(sys.argv) > 7
        and sys.argv[7] == "1"
    ):
        with tempfile.TemporaryDirectory(prefix="ph-cuda-example-") as tmp:
            root = Path(tmp)
            query = root / "query"
            query.write_text("#!/bin/sh\necho 80,61\n", encoding="utf-8")
            query.chmod(0o700)
            (root / "FindCUDAToolkit.cmake").write_text(
                """
include("${CMAKE_ROOT}/Modules/FindCUDAToolkit.cmake")
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    # Report the opposite toolkit generation for NVRTC discovery only.
    if(CUDAToolkit_VERSION VERSION_LESS 13)
        set(CUDAToolkit_VERSION 13.0)
    else()
        set(CUDAToolkit_VERSION 12.0)
    endif()
    function(check_solver_arch)
        get_target_property(arch PerfectHashCuda CUDA_ARCHITECTURES)
        get_target_property(src PerfectHashCuda SOURCE_DIR)
        get_directory_property(version DIRECTORY "${src}"\
 DEFINITION CMAKE_CUDA_COMPILER_VERSION)
        if(version VERSION_LESS 13)
            set(expected 70)
        else()
            set(expected OFF)
        endif()
        if(NOT arch STREQUAL expected)
            message(FATAL_ERROR "Expected solver target ${expected}, got ${arch}")
        endif()
    endfunction()
    cmake_language(DEFER CALL check_solver_arch)
endif()
""",
                encoding="utf-8",
            )
            args = base_args.copy()
            args[args.index("-S") + 1] = str(
                source_dir / "examples" / "cpp-console-online-cuda-nvrtc"
            )
            # CheckLanguage runs in a separate project. Make nvcc unavailable
            # through PATH and let the selected toolkit supply it instead.
            solver_env = clean_env.copy()
            solver_args = args.copy()
            if (
                len(sys.argv) > 8
                and sys.argv[8]
                and cuda_compiler
                and (Path(sys.argv[8]) / "nvcc").resolve()
                == Path(cuda_compiler).resolve()
            ):
                solver_args.remove(f"-DCMAKE_CUDA_COMPILER={cuda_compiler}")
                solver_env.pop("CUDACXX", None)
                solver_env.pop("CUDA_PATH", None)
                stub = root / "nvcc"
                stub.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
                stub.chmod(0o700)
                solver_env["PATH"] = os.pathsep.join(
                    (str(root), solver_env.get("PATH", os.defpath))
                )
            subprocess.run(
                [
                    *solver_args,
                    "-B",
                    str(root / "build"),
                    f"-DCMAKE_MODULE_PATH={root}",
                    f"-D_ph_query:FILEPATH={query}",
                    f"-DFETCHCONTENT_SOURCE_DIR_PERFECTHASH={source_dir}",
                    "-DPH_ONLINE_CUDA_ENABLE_AOT=OFF",
                ],
                env=solver_env,
                timeout=180,
                check=True,
            )

            # A parent can configure the fetched library first. With no
            # compiler, the dependency still provides the CPU library.
            (root / "CMakeLists.txt").write_text(
                """
cmake_minimum_required(VERSION 3.24)
project(Parent LANGUAGES C CXX)
include(FetchContent)
set(CMAKE_CUDA_COMPILER NOTFOUND)
FetchContent_Declare(PerfectHash SOURCE_DIR "${repo}")
FetchContent_MakeAvailable(PerfectHash)
get_target_property(defs PerfectHashOnlineCore COMPILE_DEFINITIONS)
if("PH_USE_CUDA" IN_LIST defs)
    message(FATAL_ERROR "CPU fallback requires CUDA solver symbols")
endif()
add_subdirectory("${repo}/examples/cpp-console-online-cuda-nvrtc" benchmark)
""",
                encoding="utf-8",
            )
            args[args.index("-S") + 1] = str(root)
            res = subprocess.run(
                [
                    *args,
                    "-B",
                    str(root / "parent-build"),
                    f"-Drepo={source_dir}",
                    "-DPH_ONLINE_CUDA_ENABLE_AOT=OFF",
                ],
                env=clean_env,
                timeout=180,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            if not res.returncode or "Chm02 solver requires" not in res.stdout:
                raise AssertionError(
                    f"Expected missing solver diagnostic\n{res.stdout}"
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
