"""Regression tests for CMake PGO options and scripts/build-pgo.py."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 5:
        raise SystemExit(
            "Usage: check_cmake_pgo_options.py <cmake> <source_dir> "
            "<c_compiler> <cxx_compiler> [generator]"
        )

    cmake_exe = sys.argv[1]
    source_dir = Path(sys.argv[2]).resolve()
    c_compiler = sys.argv[3]
    cxx_compiler = sys.argv[4]
    generator = sys.argv[5] if len(sys.argv) >= 6 and sys.argv[5] else None
    script_path = source_dir / "scripts" / "build-pgo.py"

    # 1. Verify --dry-run exits 0 and prints all 4 stages.
    dry = subprocess.run(
        [sys.executable, str(script_path), "--dry-run"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=30,
        check=False,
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
        mutex_res = subprocess.run(
            cmd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=60,
            check=False,
        )
        if mutex_res.returncode == 0:
            raise AssertionError(
                "Expected CMake configure failure when GENERATE and USE are both ON"
            )
        if "mutually exclusive" not in " ".join(mutex_res.stdout.split()):
            raise AssertionError(
                f"Expected 'mutually exclusive' error message:\n{mutex_res.stdout}"
            )

    # 3. End-to-end quick PGO smoke build using lean online-rawdog-jit profile.
    # Skip only if Clang is used and no llvm-profdata binary is installed on the host.
    with tempfile.TemporaryDirectory(prefix="ph-pgo-e2e-") as tmp_root:
        build_dir = Path(tmp_root) / "build"
        pgo_dir = Path(tmp_root) / "profiles"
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
            "--training-preset",
            "quick",
            "--training-seconds",
            "1.0",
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

        e2e = subprocess.run(
            e2e_cmd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=900,
            check=False,
        )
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

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
