# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for CMake PGO options and scripts/build-pgo.py."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def load_build_pgo_module(script_path: Path):
    spec = importlib.util.spec_from_file_location("build_pgo", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_checked_timeout(
    cmd: list[str], *, timeout: int
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        partial = exc.stdout or ""
        if isinstance(partial, bytes):
            partial = partial.decode("utf-8", errors="replace")
        raise AssertionError(
            f"Command timed out after {timeout}s: {' '.join(cmd)}\n"
            f"Partial output:\n{partial}"
        ) from exc


def main() -> int:
    if len(sys.argv) < 5:
        raise SystemExit(
            "Usage: check_cmake_pgo_options.py <cmake> <source_dir> "
            "<c_compiler> <cxx_compiler> [generator] [is_crosscompiling]"
        )

    cmake_exe = sys.argv[1]
    source_dir = Path(sys.argv[2]).resolve()
    c_compiler = sys.argv[3]
    cxx_compiler = sys.argv[4]
    generator = sys.argv[5] if len(sys.argv) >= 6 and sys.argv[5] else None
    is_crosscompiling = len(sys.argv) >= 7 and sys.argv[6].strip().upper() in (
        "1",
        "ON",
        "TRUE",
        "YES",
    )
    script_path = source_dir / "scripts" / "build-pgo.py"

    # 0. Verify CURATED_HASHES stays in sync with canonical PerfectHash headers.
    build_pgo_mod = load_build_pgo_module(script_path)
    build_pgo_mod.verify_curated_hashes_in_sync(source_dir)

    # 1. Verify --dry-run exits 0 and prints all 4 stages.
    dry = run_checked_timeout(
        [sys.executable, str(script_path), "--dry-run"], timeout=30
    )
    if dry.returncode != 0:
        raise AssertionError(f"build-pgo.py --dry-run failed:\n{dry.stdout}")
    if "PERFECTHASH_ENABLE_PGO_GENERATE=ON" not in dry.stdout:
        raise AssertionError(f"Missing GENERATE flag in --dry-run:\n{dry.stdout}")
    if "PERFECTHASH_ENABLE_PGO_USE=ON" not in dry.stdout:
        raise AssertionError(f"Missing USE flag in --dry-run:\n{dry.stdout}")

    # 2. Verify mutual-exclusion error when both GENERATE and USE are enabled.
    with tempfile.TemporaryDirectory(prefix="ph-pgo-mutex-") as mutex_dir:
        cmd = [
            cmake_exe,
            "-S",
            str(source_dir),
            "-B",
            mutex_dir,
            f"-DCMAKE_C_COMPILER={c_compiler}",
            f"-DCMAKE_CXX_COMPILER={cxx_compiler}",
            "-DPERFECTHASH_ENABLE_TESTS=OFF",
            "-DPERFECTHASH_ENABLE_PGO_GENERATE=ON",
            "-DPERFECTHASH_ENABLE_PGO_USE=ON",
        ]
        if generator:
            cmd.extend(["-G", generator])
        mutex_res = run_checked_timeout(cmd, timeout=60)
        if mutex_res.returncode == 0:
            raise AssertionError(
                "Expected CMake configure failure when GENERATE and USE are both ON"
            )
        if "mutually exclusive" not in " ".join(mutex_res.stdout.split()):
            raise AssertionError(
                f"Expected 'mutually exclusive' error message:\n{mutex_res.stdout}"
            )

    if is_crosscompiling:
        print("SKIP: host-Python end-to-end PGO training skipped while cross-compiling")
        return 77

    # 3. End-to-end quick PGO smoke build using lean online-rawdog-jit profile,
    #    including explicit `--target PerfectHashOnlineCore` selection when a
    #    decoy PerfectHash shared library file already exists in the build dir
    #    and verification that exported target files do not leak profile flags.
    with tempfile.TemporaryDirectory(prefix="ph-pgo-e2e-") as tmp_root:
        build_dir = Path(tmp_root) / "build"
        pgo_dir = Path(tmp_root) / "profiles"
        decoy_dir = build_dir / ("bin" if os.name == "nt" else "lib")
        decoy_dir.mkdir(parents=True, exist_ok=True)
        decoy_name = build_pgo_mod.shared_library_filename("PerfectHash")
        (decoy_dir / decoy_name).write_bytes(b"not-a-valid-shared-library")

        e2e_cmd = [
            sys.executable,
            str(script_path),
            "--cmake",
            cmake_exe,
            "--source-dir",
            str(source_dir),
            "--build-dir",
            str(build_dir),
            "--pgo-dir",
            str(pgo_dir),
            "--target",
            "PerfectHashOnlineCore",
            "--training-preset",
            "quick",
            "--training-seconds",
            "0.8",
            "--jobs",
            str(min(os.cpu_count() or 2, 8)),
            f"--cmake-arg=-DCMAKE_C_COMPILER={c_compiler}",
            f"--cmake-arg=-DCMAKE_CXX_COMPILER={cxx_compiler}",
            "--cmake-arg=-DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit",
            "--cmake-arg=-DPERFECTHASH_ENABLE_TESTS=OFF",
            "--cmake-arg=-DPERFECTHASH_USE_CUDA=OFF",
        ]
        if generator:
            e2e_cmd.extend(["--generator", generator])
        make_prog = shutil.which("ninja")
        if make_prog and generator and "Ninja" in generator:
            e2e_cmd.append(f"--cmake-arg=-DCMAKE_MAKE_PROGRAM={make_prog}")

        e2e = run_checked_timeout(e2e_cmd, timeout=480)
        if e2e.returncode != 0:
            if (
                "Could not locate llvm-profdata" in e2e.stdout
                or "Could not locate pgomgr" in e2e.stdout
            ):
                print("SKIP: required profile merge tool not installed on host")
                return 77
            raise AssertionError(f"End-to-end PGO smoke build failed:\n{e2e.stdout}")
        if "PGO optimized build complete and verified" not in e2e.stdout:
            raise AssertionError(f"Missing completion marker:\n{e2e.stdout}")

        for export_cmake in (build_dir / "CMakeFiles" / "Export").rglob(
            "*Targets.cmake"
        ):
            export_text = export_cmake.read_text(encoding="utf-8", errors="replace")
            if "-fprofile-" in export_text or "/USEPROFILE" in export_text:
                raise AssertionError(
                    f"Leaked PGO flags into exported CMake target file "
                    f"{export_cmake}:\n{export_text}"
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
