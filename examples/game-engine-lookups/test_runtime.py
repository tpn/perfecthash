# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Exercise Windows runtime discovery without executing target code."""

from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def fixture(machine):
    return b"MZ" + bytes(58) + struct.pack("<I4sH", 64, b"PE\0\0", machine)


def check(arch, target, foreign):
    module = Path(__file__).resolve().parent / "cmake" / "GameRuntime.cmake"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        name = "cudart64_13.dll"
        toolkit = root / "tool kit"
        first = toolkit / arch / name
        first.parent.mkdir(parents=True)
        first.write_bytes(fixture(foreign))
        second = toolkit / name
        second.write_bytes(fixture(target))
        override = root / name
        override.write_bytes(fixture(target))
        script = root / "probe.cmake"
        script.write_text(
            'cmake_minimum_required(VERSION 3.20)\n'
            'include("${module}")\n'
            # Stand in for dumpbin/objdump on synthetic PE headers.
            'function(ph_check_exports file result)\n'
            '    file(STRINGS "${file}" symbols REGEX "^cuda")\n'
            '    foreach(symbol IN LISTS ARGN)\n'
            '        if(NOT symbol IN_LIST symbols)\n'
            '            set(${result} FALSE PARENT_SCOPE)\n'
            '            return()\n'
            '        endif()\n'
            '    endforeach()\n'
            '    set(${result} TRUE PARENT_SCOPE)\n'
            'endfunction()\n'
            'select_game_runtime("${name}" "${arch}" selected)\n'
            'if(NOT selected STREQUAL expected)\n'
            '    message(FATAL_ERROR "Wrong selection: ${selected}")\n'
            'endif()\n', encoding="utf-8")
        # Auto-discovery used to cache GAME_CUDART_DLL. A stale cache
        # entry must not become a user override on reconfiguration.
        common = [sys.argv[1], f"-Dmodule={module.as_posix()}", f"-Dname={name}",
                  f"-Darch={arch}", f"-DGAME_CUDART_DLL={first.as_posix()}"]
        for path, expected in [("", second), (override, override), (first, None)]:
            result = subprocess.run(
                [*common, f"-DCUDAToolkit_BIN_DIR={toolkit.as_posix()}",
                 "-DGAME_CUDART_OVERRIDE=" + (path.as_posix() if path else ""),
                 "-Dexpected=" + (expected.as_posix() if expected else ""),
                 "-P", script], capture_output=True)
            if expected is not None:
                result.check_returncode()
            elif not result.returncode or b"GAME_CUDART_OVERRIDE must name" not in result.stderr:
                raise ValueError("expected a foreign-runtime rejection")

        # Identical relative paths in two toolchain roots, wrong machine first.
        roots = [root / "first", root / "second"]
        for folder, machine in zip(roots, (foreign, target)):
            dll = folder / "bin" / arch / name
            dll.parent.mkdir(parents=True)
            dll.write_bytes(fixture(machine))
        # A usable plain-bin fallback must not hide an architecture-
        # specific file in a later root. Repeat with a rooted bin path.
        (roots[0] / "bin" / name).write_bytes(fixture(target))
        options = [*common, "-DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY",
                   "-DCMAKE_FIND_ROOT_PATH=" + ";".join(r.as_posix() for r in roots),
                   f"-Dexpected={dll.as_posix()}", "-P", script]
        for folder in ("/bin", (roots[0] / "bin").as_posix()):
            subprocess.run([options[0], f"-DCUDAToolkit_BIN_DIR={folder}",
                            *options[1:]], check=True)

        # Same machine and DLL name, but only the second runtime has
        # asynchronous allocation and stream-device support.
        stale = roots[0] / "bin" / arch / name
        stale.write_bytes(fixture(target) + b"\0cudaMalloc\0")
        dll.write_bytes(stale.read_bytes() + b"cudaMallocAsync\0cudaFreeAsync\0"
                        b"cudaStreamGetDevice\0")
        query = [options[0], "-DCUDAToolkit_BIN_DIR=/bin",
                 "-Dgame_runtime_symbols=cudaMalloc;cudaMallocAsync;cudaFreeAsync;"
                 "cudaStreamGetDevice", *options[1:]]
        subprocess.run(query, check=True)
        result = subprocess.run([query[0], f"-DGAME_CUDART_OVERRIDE={stale.as_posix()}",
                                 *query[1:]], capture_output=True)
        if not result.returncode or b"GAME_CUDART_OVERRIDE must name" not in result.stderr:
            raise ValueError("expected a missing-export rejection")


if __name__ == "__main__":
    check("arm64", 0xAA64, 0x8664)
    check("x64", 0x8664, 0xAA64)
