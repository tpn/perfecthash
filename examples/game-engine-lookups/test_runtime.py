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
            'select_game_runtime("${name}" "${arch}" selected)\n'
            'if(NOT selected STREQUAL expected)\n'
            '    message(FATAL_ERROR "Wrong selection: ${selected}")\n'
            'endif()\n', encoding="utf-8")
        for path, expected in [("", second), (override, override), (first, None)]:
            result = subprocess.run(
                [sys.argv[1], f"-Dmodule={module.as_posix()}", f"-Dname={name}",
                 f"-Darch={arch}", f"-DCUDAToolkit_BIN_DIR={toolkit.as_posix()}",
                 "-DGAME_CUDART_DLL=" + (path.as_posix() if path else ""),
                 "-Dexpected=" + (expected.as_posix() if expected else ""),
                 "-P", script], capture_output=True)
            if expected is not None:
                result.check_returncode()
            elif not result.returncode or b"GAME_CUDART_DLL must name" not in result.stderr:
                raise ValueError("expected a foreign-runtime rejection")


if __name__ == "__main__":
    check("arm64", 0xAA64, 0x8664)
    check("x64", 0x8664, 0xAA64)
