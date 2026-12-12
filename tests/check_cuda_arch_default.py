"""Verify CMAKE_CUDA_ARCHITECTURES defaults to 'native' and honors explicit values."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path


def read_cached_cuda_arch(build_dir: Path) -> str:
    cache_path = build_dir / "CMakeCache.txt"
    if not cache_path.is_file():
        raise AssertionError(f"Missing CMakeCache.txt in {build_dir}")
    for line in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("CMAKE_CUDA_ARCHITECTURES:"):
            _, _, value = line.partition("=")
            return value.strip()
    raise AssertionError(f"CMAKE_CUDA_ARCHITECTURES not found in {cache_path}")


def main() -> int:
    if len(sys.argv) < 5:
        raise SystemExit(
            "Usage: check_cuda_arch_default.py <cmake> <source_dir> "
            "<c_compiler> <cxx_compiler> [cuda_compiler] [generator]"
        )

    cmake_exe = sys.argv[1]
    source_dir = Path(sys.argv[2]).resolve()
    c_compiler = sys.argv[3]
    cxx_compiler = sys.argv[4]
    cuda_compiler = sys.argv[5] if len(sys.argv) >= 6 and sys.argv[5] else ""
    generator = sys.argv[6] if len(sys.argv) >= 7 and sys.argv[6] else ""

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
    if generator:
        base_args.extend(["-G", generator])

    # 1. Unset CMAKE_CUDA_ARCHITECTURES & unset CUDAARCHS -> defaults to "native"
    #    (which CMake's enable_language(CUDA) either keeps as "native" or resolves
    #    to the active GPU's compute capability such as "120" or "103" rather than
    #    falling back to legacy "52").
    host_caps: set[str] = set()
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if smi.returncode == 0:
        for raw_cap in smi.stdout.splitlines():
            cleaned = raw_cap.strip().replace(".", "")
            if cleaned.isdigit():
                host_caps.add(cleaned)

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
        if arch_val != "native":
            if host_caps and not (arch_tokens & host_caps):
                raise AssertionError(
                    f"Expected native GPU arch in {sorted(host_caps)}, got '{arch_val}'"
                )
            if not host_caps and not arch_tokens:
                raise AssertionError(
                    f"Expected non-empty CMAKE_CUDA_ARCHITECTURES, got '{arch_val}'"
                )

    # 2. Explicit -DCMAKE_CUDA_ARCHITECTURES=89 -> preserved as "89"
    with tempfile.TemporaryDirectory(prefix="ph-cuda-arch-exp-") as tmp_exp:
        res = subprocess.run(
            [*base_args, "-B", tmp_exp, "-DCMAKE_CUDA_ARCHITECTURES=89"],
            env=clean_env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=180,
            check=False,
        )
        if res.returncode != 0:
            raise AssertionError(
                "CMake configure with explicit CMAKE_CUDA_ARCHITECTURES=89 failed:\n"
                f"{res.stdout}"
            )
        arch_val = read_cached_cuda_arch(Path(tmp_exp))
        if arch_val != "89":
            raise AssertionError(
                f"Expected explicit CMAKE_CUDA_ARCHITECTURES='89', got '{arch_val}'"
            )

    # 3. GPU-less configure (CUDA_VISIBLE_DEVICES="") -> must not force "native"
    #    (which would fail nvcc -arch=native on headless/conda build hosts).
    gpuless_env = dict(clean_env, CUDA_VISIBLE_DEVICES="")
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
                "CMake GPU-less configure (CUDA_VISIBLE_DEVICES='') failed:\n"
                f"{res.stdout}"
            )
        arch_val = read_cached_cuda_arch(Path(tmp_nogpu))
        if arch_val == "native" or not arch_val:
            raise AssertionError(
                "Expected compiler default non-'native' CMAKE_CUDA_ARCHITECTURES "
                f"when no GPU is visible, got '{arch_val}'"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
