#!/usr/bin/env python3
"""Cross-platform Profile-Guided Optimization (PGO) build helper for PerfectHash.

Orchestrates:
  1. Instrumented CMake configure + build (-DPERFECTHASH_ENABLE_PGO_GENERATE=ON)
  2. Representative training sweep (~30-45s default) across all 6 curated hashes:
     Chm01 (And), Bipartite, FastRange, PilotMphf, CRuntime scalar/batch/prefetch
     lookups, JIT compilation/dispatch, and PerfectHashCreate CLI (when built)
  3. Profile verification & merge (pgomgr on MSVC, llvm-profdata on Clang, .gcda on GCC)
  4. Optimized PGO configure + build (-DPERFECTHASH_ENABLE_PGO_USE=ON) and smoke check
"""

from __future__ import annotations

import argparse
import ctypes
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CURATED_HASHES: tuple[tuple[str, int], ...] = (
    ("MultiplyShiftR", 0),
    ("MultiplyShiftRX", 4),
    ("Mulshrolate1RX", 5),
    ("Mulshrolate2RX", 6),
    ("Mulshrolate3RX", 7),
    ("Mulshrolate4RX", 8),
)

PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED = 1 << 2
PH_ONLINE_JIT_CREATE_FLAG_NO_ASSIGNED16 = 1 << 3
PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE = 1 << 4
PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE = 1 << 5
PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT = 1 << 6

PH_ONLINE_JIT_COMPILE_FLAG_PREFETCH_BATCH = 1 << 1

PH_ONLINE_JIT_BACKEND_AUTO = 0
PH_ONLINE_JIT_BACKEND_RAWDOG = 1
PH_ONLINE_JIT_BACKEND_LLVM = 2
PH_ONLINE_JIT_MAX_ISA_AUTO = 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Build PerfectHash with Profile-Guided Optimization (PGO)."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=repo_root,
        help="PerfectHash source root (default: repository root).",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=repo_root / "build-pgo",
        help="CMake build directory used for GENERATE and USE phases.",
    )
    parser.add_argument(
        "--pgo-dir",
        type=Path,
        default=None,
        help="Directory for PGO profile artifacts (default: <build-dir>/pgo-profiles).",
    )
    parser.add_argument(
        "--config",
        default="Release",
        help="Build configuration for multi-config generators (default: Release).",
    )
    parser.add_argument(
        "--generator",
        "-G",
        default=None,
        help="Optional CMake generator (e.g. 'Ninja', 'Ninja Multi-Config').",
    )
    parser.add_argument(
        "--jobs",
        "-j",
        type=int,
        default=os.cpu_count() or 4,
        help="Parallel build job count.",
    )
    parser.add_argument(
        "--target",
        action="append",
        dest="targets",
        default=None,
        help="Optional CMake target(s) to build (repeatable; default: ALL).",
    )
    parser.add_argument(
        "--cmake",
        default=os.environ.get("CMAKE", "cmake"),
        help="Path to cmake executable (default: CMAKE env var or 'cmake').",
    )
    parser.add_argument(
        "--cmake-arg",
        action="append",
        dest="cmake_args",
        default=[],
        help="Extra argument forwarded to CMake configure (repeatable).",
    )
    parser.add_argument(
        "--training-preset",
        choices=("standard", "quick"),
        default="standard",
        help="Training sweep preset: 'standard' (~35s) or 'quick' (~3s smoke test).",
    )
    parser.add_argument(
        "--training-seconds",
        type=float,
        default=None,
        help="Target minimum wall-clock seconds for the training sweep "
        "(default: 35.0 for standard, 2.5 for quick).",
    )
    parser.add_argument(
        "--llvm-profdata",
        default=os.environ.get("LLVM_PROFDATA"),
        help="Explicit path to llvm-profdata (Clang / AppleClang builds).",
    )
    parser.add_argument(
        "--pgomgr",
        default=os.environ.get("PGOMGR"),
        help="Explicit path to pgomgr.exe (MSVC builds).",
    )
    parser.add_argument(
        "--clean-profiles",
        action="store_true",
        default=True,
        help="Clean stale profile data in --pgo-dir before instrumentation (default).",
    )
    parser.add_argument(
        "--no-clean-profiles",
        action="store_false",
        dest="clean_profiles",
        help="Preserve existing files in --pgo-dir before instrumentation.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned CMake and training commands without executing them.",
    )
    parser.add_argument(
        "--internal-train-worker",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--internal-verify-only",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--internal-lib-path",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args(argv)


def run_cmd(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    dry_run: bool = False,
) -> None:
    printable = " ".join(cmd)
    print(f"[build-pgo] $ {printable}", flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def read_cmake_cache_var(build_dir: Path, key: str) -> str | None:
    cache_file = build_dir / "CMakeCache.txt"
    if not cache_file.is_file():
        return None
    pattern = re.compile(rf"^{re.escape(key)}:[^=]*=(.*)$")
    for line in cache_file.read_text(encoding="utf-8", errors="replace").splitlines():
        match = pattern.match(line.strip())
        if match:
            return match.group(1).strip()
    return None


def detect_compiler_family(build_dir: Path) -> str:
    compiler_id = (
        read_cmake_cache_var(build_dir, "PERFECTHASH_DETECTED_C_COMPILER_ID")
        or read_cmake_cache_var(build_dir, "CMAKE_C_COMPILER_ID")
        or read_cmake_cache_var(build_dir, "CMAKE_CXX_COMPILER_ID")
        or ""
    )
    if not compiler_id:
        for comp_cmake in (build_dir / "CMakeFiles").rglob("CMakeCCompiler.cmake"):
            text = comp_cmake.read_text(encoding="utf-8", errors="replace")
            match = re.search(r'set\(CMAKE_C_COMPILER_ID\s+"([^"]+)"\)', text)
            if match:
                compiler_id = match.group(1)
                break
    if compiler_id == "MSVC":
        return "msvc"
    if compiler_id == "GNU":
        return "gcc"
    if compiler_id in ("Clang", "AppleClang"):
        return "clang"
    raise RuntimeError(
        f"Unsupported or undetected CMake compiler ID '{compiler_id}' in {build_dir}"
    )


def discover_llvm_profdata(explicit: str | None, build_dir: Path) -> str:
    if explicit:
        found = shutil.which(explicit) or (
            explicit if Path(explicit).is_file() else None
        )
        if found:
            return found
        raise FileNotFoundError(f"Explicit llvm-profdata not found: {explicit}")

    c_compiler = read_cmake_cache_var(build_dir, "CMAKE_C_COMPILER")
    if c_compiler:
        compiler_path = Path(c_compiler)
        sibling_names = ["llvm-profdata"]
        ver_match = re.search(r"-(\d+)(?:\.exe)?$", compiler_path.name)
        if ver_match:
            sibling_names.insert(0, f"llvm-profdata-{ver_match.group(1)}")
        for name in sibling_names:
            candidate = compiler_path.parent / (
                f"{name}.exe" if os.name == "nt" else name
            )
            if candidate.is_file():
                return str(candidate)

    direct = shutil.which("llvm-profdata")
    if direct:
        return direct

    for major in range(22, 13, -1):
        versioned = shutil.which(f"llvm-profdata-{major}")
        if versioned:
            return versioned

    if sys.platform == "darwin" and shutil.which("xcrun"):
        res = subprocess.run(
            ["xcrun", "-f", "llvm-profdata"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()

    raise FileNotFoundError(
        "Could not locate llvm-profdata; pass --llvm-profdata or set LLVM_PROFDATA."
    )


def discover_msvc_pgo_tools(
    explicit_pgomgr: str | None, build_dir: Path
) -> tuple[str, list[Path]]:
    extra_dirs: list[Path] = []
    c_compiler = read_cmake_cache_var(build_dir, "CMAKE_C_COMPILER")
    if c_compiler:
        cl_dir = Path(c_compiler).resolve().parent
        extra_dirs.append(cl_dir)
        # Cross-host layout (e.g. Hostx64/arm64 -> check Hostarm64/arm64 & Hostx64/x64).
        vc_bin_root = cl_dir.parent.parent
        if vc_bin_root.is_dir():
            for sub in ("Hostarm64/arm64", "Hostx64/x64", "Hostx64/arm64"):
                cand = vc_bin_root / sub
                if cand.is_dir() and cand not in extra_dirs:
                    extra_dirs.append(cand)

    vc_tools = os.environ.get("VCTOOLSINSTALLDIR")
    if vc_tools:
        for sub in ("bin/Hostx64/x64", "bin/Hostarm64/arm64", "bin/Hostx64/arm64"):
            cand = Path(vc_tools) / sub
            if cand.is_dir() and cand not in extra_dirs:
                extra_dirs.append(cand)

    pgomgr_path: str | None = None
    if explicit_pgomgr:
        pgomgr_path = shutil.which(explicit_pgomgr) or (
            explicit_pgomgr if Path(explicit_pgomgr).is_file() else None
        )
        if not pgomgr_path:
            raise FileNotFoundError(f"Explicit pgomgr not found: {explicit_pgomgr}")
    else:
        pgomgr_path = shutil.which("pgomgr")
        if not pgomgr_path:
            for d in extra_dirs:
                cand = d / "pgomgr.exe"
                if cand.is_file():
                    pgomgr_path = str(cand)
                    break

    if not pgomgr_path:
        raise FileNotFoundError(
            "Could not locate pgomgr.exe; run inside a Visual Studio Developer "
            "Command Prompt or pass --pgomgr."
        )

    return pgomgr_path, extra_dirs


def find_built_shared_library(build_dir: Path, config: str) -> Path:
    if os.name == "nt":
        names = (
            "PerfectHash.dll",
            "PerfectHashOnlineCore.dll",
            "PerfectHashOnline.dll",
        )
        subdirs = (
            build_dir / "bin" / config,
            build_dir / "bin",
            build_dir / "lib" / config,
            build_dir / "lib",
        )
    elif sys.platform == "darwin":
        names = (
            "libPerfectHash.dylib",
            "libPerfectHashOnlineCore.dylib",
            "libPerfectHashOnline.dylib",
        )
        subdirs = (build_dir / "lib" / config, build_dir / "lib")
    else:
        names = (
            "libPerfectHash.so",
            "libPerfectHashOnlineCore.so",
            "libPerfectHashOnline.so",
        )
        subdirs = (build_dir / "lib" / config, build_dir / "lib")

    for subdir in subdirs:
        for name in names:
            candidate = subdir / name
            if candidate.is_file():
                return candidate

    for name in names:
        matches = list(build_dir.rglob(name))
        if matches:
            return matches[0]

    raise FileNotFoundError(
        f"Failed to locate built PerfectHash shared library under {build_dir}"
    )


def find_built_cli_exe(build_dir: Path, config: str) -> Path | None:
    exe_name = "PerfectHashCreate.exe" if os.name == "nt" else "PerfectHashCreate"
    for subdir in (build_dir / "bin" / config, build_dir / "bin"):
        candidate = subdir / exe_name
        if candidate.is_file():
            return candidate
    return None


def make_sorted_keys(count: int, *, include_zero: bool) -> list[int]:
    keys: list[int] = [0] if include_zero else []
    seen: set[int] = set(keys)
    idx = 1
    while len(keys) < count:
        val = ((idx * 2654435761) ^ (idx >> 3) ^ 0x9E3779B9) & 0xFFFFFFFF
        if val not in (0, 0xFFFFFFFF) and val not in seen:
            seen.add(val)
            keys.append(val)
        idx += 1
    keys.sort()
    return keys


def bind_online_jit_abi(lib_path: Path) -> ctypes.CDLL:
    if os.name == "nt":
        lib = ctypes.CDLL(str(lib_path), winmode=0)
    else:
        lib = ctypes.CDLL(str(lib_path))

    u32_p = ctypes.POINTER(ctypes.c_uint32)

    lib.PhOnlineJitOpen.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.PhOnlineJitOpen.restype = ctypes.c_int32

    lib.PhOnlineJitClose.argtypes = [ctypes.c_void_p]
    lib.PhOnlineJitClose.restype = None

    lib.PhOnlineJitSetMaxConcurrency.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.PhOnlineJitSetMaxConcurrency.restype = ctypes.c_int32

    lib.PhOnlineJitCreateTable32Ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        u32_p,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.PhOnlineJitCreateTable32Ex.restype = ctypes.c_int32

    lib.PhOnlineJitCompileTableEx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int32),
        u32_p,
    ]
    lib.PhOnlineJitCompileTableEx.restype = ctypes.c_int32

    lib.PhOnlineJitIndex32.argtypes = [ctypes.c_void_p, ctypes.c_uint32, u32_p]
    lib.PhOnlineJitIndex32.restype = ctypes.c_int32

    lib.PhOnlineJitIndex32Batch.argtypes = [
        ctypes.c_void_p,
        u32_p,
        ctypes.c_size_t,
        u32_p,
    ]
    lib.PhOnlineJitIndex32Batch.restype = ctypes.c_int32

    lib.PhOnlineJitIndex32BatchPrefetch.argtypes = [
        ctypes.c_void_p,
        u32_p,
        ctypes.c_size_t,
        u32_p,
    ]
    lib.PhOnlineJitIndex32BatchPrefetch.restype = ctypes.c_int32

    lib.PhOnlineJitReleaseTable.argtypes = [ctypes.c_void_p]
    lib.PhOnlineJitReleaseTable.restype = None

    return lib


def to_c_u32_array(values: list[int]) -> ctypes.Array[ctypes.c_uint32]:
    arr_type = ctypes.c_uint32 * len(values)
    return arr_type(*values)


def run_verify_smoke(lib_path: Path) -> None:
    lib = bind_online_jit_abi(lib_path)
    ctx = ctypes.c_void_p()
    hr = lib.PhOnlineJitOpen(ctypes.byref(ctx))
    if hr < 0 or not ctx.value:
        raise RuntimeError(f"PhOnlineJitOpen failed: 0x{hr & 0xFFFFFFFF:08x}")
    try:
        keys = make_sorted_keys(1024, include_zero=True)
        c_keys = to_c_u32_array(keys)
        c_out = (ctypes.c_uint32 * len(keys))()
        for flags in (
            PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED
            | PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE,
            PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED
            | PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT,
        ):
            tbl = ctypes.c_void_p()
            hr = lib.PhOnlineJitCreateTable32Ex(
                ctx, 8, c_keys, len(keys), flags, ctypes.byref(tbl)
            )
            if hr < 0 or not tbl.value:
                raise RuntimeError(
                    f"Smoke CreateTable32Ex(flags=0x{flags:x}) failed: "
                    f"0x{hr & 0xFFFFFFFF:08x}"
                )
            try:
                hr = lib.PhOnlineJitIndex32BatchPrefetch(tbl, c_keys, len(keys), c_out)
                if hr < 0:
                    raise RuntimeError(
                        f"Smoke Index32BatchPrefetch failed: 0x{hr & 0xFFFFFFFF:08x}"
                    )
                if len(set(c_out)) != len(keys):
                    raise RuntimeError("Duplicate index detected in PGO smoke check")
            finally:
                lib.PhOnlineJitReleaseTable(tbl)
    finally:
        lib.PhOnlineJitClose(ctx)


def run_inproc_training_worker(
    lib_path: Path,
    source_dir: Path,
    preset: str,
    target_seconds: float,
) -> None:
    if preset == "quick":
        run_verify_smoke(lib_path)
        lib = bind_online_jit_abi(lib_path)
        ctx = ctypes.c_void_p()
        hr = lib.PhOnlineJitOpen(ctypes.byref(ctx))
        if hr < 0:
            raise RuntimeError(f"PhOnlineJitOpen failed: 0x{hr & 0xFFFFFFFF:08x}")
        try:
            lib.PhOnlineJitSetMaxConcurrency(ctx, 4)
            keys_nz = make_sorted_keys(2048, include_zero=False)
            keys_z = make_sorted_keys(2048, include_zero=True)
            c_nz = to_c_u32_array(keys_nz)
            c_z = to_c_u32_array(keys_z)
            c_out = (ctypes.c_uint32 * 2048)()
            idx_val = ctypes.c_uint32()
            start = time.monotonic()
            while True:
                for _name, hash_id in CURATED_HASHES:
                    for c_arr, count, flags in (
                        (c_nz, 2048, PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED),
                        (
                            c_z,
                            2048,
                            PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED
                            | PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE,
                        ),
                        (
                            c_z,
                            2048,
                            PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED
                            | PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE,
                        ),
                        (
                            c_z,
                            2048,
                            PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED
                            | PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT,
                        ),
                    ):
                        tbl = ctypes.c_void_p()
                        hr = lib.PhOnlineJitCreateTable32Ex(
                            ctx, hash_id, c_arr, count, flags, ctypes.byref(tbl)
                        )
                        if hr < 0:
                            code = hr & 0xFFFFFFFF
                            raise RuntimeError(
                                f"Training CreateTable32Ex failed: 0x{code:08x}"
                            )
                        try:
                            for k in range(0, 256):
                                lib.PhOnlineJitIndex32(
                                    tbl, c_arr[k], ctypes.byref(idx_val)
                                )
                            lib.PhOnlineJitIndex32Batch(tbl, c_arr, count, c_out)
                            lib.PhOnlineJitIndex32BatchPrefetch(
                                tbl, c_arr, count, c_out
                            )
                            eff_b = ctypes.c_int32()
                            eff_w = ctypes.c_uint32()
                            if (
                                lib.PhOnlineJitCompileTableEx(
                                    ctx,
                                    tbl,
                                    PH_ONLINE_JIT_BACKEND_AUTO,
                                    8,
                                    PH_ONLINE_JIT_MAX_ISA_AUTO,
                                    0,
                                    ctypes.byref(eff_b),
                                    ctypes.byref(eff_w),
                                )
                                >= 0
                            ):
                                lib.PhOnlineJitIndex32Batch(tbl, c_arr, count, c_out)
                        finally:
                            lib.PhOnlineJitReleaseTable(tbl)
                if (time.monotonic() - start) >= target_seconds:
                    break
        finally:
            lib.PhOnlineJitClose(ctx)
        return

    # Standard representative ~30-45s sweep across all 6 curated hashes:
    # Assigned16 & Assigned32 Chm01, Bipartite, FastRange, multi-shard PilotMphf,
    # CRuntime scalar/batch/prefetch lookups, and RawDog + LLVM JIT paths.
    lib = bind_online_jit_abi(lib_path)
    ctx = ctypes.c_void_p()
    hr = lib.PhOnlineJitOpen(ctypes.byref(ctx))
    if hr < 0 or not ctx.value:
        raise RuntimeError(f"PhOnlineJitOpen failed: 0x{hr & 0xFFFFFFFF:08x}")

    _ = source_dir
    keys_16_nz = make_sorted_keys(8192, include_zero=False)
    keys_16_z = make_sorted_keys(8192, include_zero=True)
    keys_32_nz = make_sorted_keys(34000, include_zero=False)
    keys_32_z = make_sorted_keys(34000, include_zero=True)
    keys_pilot = make_sorted_keys(240000, include_zero=True)

    c_16_nz = to_c_u32_array(keys_16_nz)
    c_16_z = to_c_u32_array(keys_16_z)
    c_32_nz = to_c_u32_array(keys_32_nz)
    c_32_z = to_c_u32_array(keys_32_z)
    c_pilot = to_c_u32_array(keys_pilot)
    max_len = max(
        len(keys_16_nz),
        len(keys_16_z),
        len(keys_32_nz),
        len(keys_32_z),
        len(keys_pilot),
    )
    c_out = (ctypes.c_uint32 * max_len)()
    idx_val = ctypes.c_uint32()

    concurrency = min(max(os.cpu_count() or 4, 4), 8)
    lib.PhOnlineJitSetMaxConcurrency(ctx, concurrency)

    start = time.monotonic()
    passes = 0
    try:
        while True:
            passes += 1
            for _hash_name, hash_id in CURATED_HASHES:
                workloads = (
                    # Chm01 And (Assigned16 & Assigned32)
                    (
                        c_16_nz,
                        len(keys_16_nz),
                        PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED,
                    ),
                    (
                        c_32_nz,
                        len(keys_32_nz),
                        PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED
                        | PH_ONLINE_JIT_CREATE_FLAG_NO_ASSIGNED16,
                    ),
                    # Bipartite And (Assigned16 & Assigned32)
                    (
                        c_16_z,
                        len(keys_16_z),
                        PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED
                        | PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE,
                    ),
                    (
                        c_32_z,
                        len(keys_32_z),
                        PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED
                        | PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE,
                    ),
                    # Bipartite FastRange (Assigned16 & Assigned32)
                    (
                        c_16_z,
                        len(keys_16_z),
                        PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED
                        | PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE,
                    ),
                    (
                        c_32_z,
                        len(keys_32_z),
                        PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED
                        | PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE,
                    ),
                )

                for c_arr, count, flags in workloads:
                    tbl = ctypes.c_void_p()
                    hr = lib.PhOnlineJitCreateTable32Ex(
                        ctx, hash_id, c_arr, count, flags, ctypes.byref(tbl)
                    )
                    if hr < 0 or not tbl.value:
                        raise RuntimeError(
                            f"CreateTable32Ex(hash={hash_id}, flags=0x{flags:x}) "
                            f"failed: 0x{hr & 0xFFFFFFFF:08x}"
                        )
                    try:
                        # CRuntime scalar & software-prefetched batch lookups
                        scalar_iters = min(count, 4096)
                        for k in range(scalar_iters):
                            lib.PhOnlineJitIndex32(tbl, c_arr[k], ctypes.byref(idx_val))
                        for _ in range(4):
                            lib.PhOnlineJitIndex32Batch(tbl, c_arr, count, c_out)
                            lib.PhOnlineJitIndex32BatchPrefetch(
                                tbl, c_arr, count, c_out
                            )

                        # RawDog / Auto JIT compile + vector/loop-in-JIT batch
                        eff_b = ctypes.c_int32()
                        eff_w = ctypes.c_uint32()
                        if (
                            lib.PhOnlineJitCompileTableEx(
                                ctx,
                                tbl,
                                PH_ONLINE_JIT_BACKEND_RAWDOG,
                                16,
                                PH_ONLINE_JIT_MAX_ISA_AUTO,
                                0,
                                ctypes.byref(eff_b),
                                ctypes.byref(eff_w),
                            )
                            >= 0
                        ):
                            for _ in range(4):
                                lib.PhOnlineJitIndex32Batch(tbl, c_arr, count, c_out)

                        # LLVM JIT compile when supported (standard Chm01 And)
                        non_llvm_flags = (
                            PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE
                            | PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE
                        )
                        if (flags & non_llvm_flags) == 0 and (
                            lib.PhOnlineJitCompileTableEx(
                                ctx,
                                tbl,
                                PH_ONLINE_JIT_BACKEND_LLVM,
                                8,
                                PH_ONLINE_JIT_MAX_ISA_AUTO,
                                0,
                                ctypes.byref(eff_b),
                                ctypes.byref(eff_w),
                            )
                            >= 0
                        ):
                            lib.PhOnlineJitIndex32Batch(tbl, c_arr, count, c_out)
                    finally:
                        lib.PhOnlineJitReleaseTable(tbl)

                # Multi-shard parallel PilotMphf solve + scalar/batch/prefetch lookups
                pilot_tbl = ctypes.c_void_p()
                hr = lib.PhOnlineJitCreateTable32Ex(
                    ctx,
                    hash_id,
                    c_pilot,
                    len(keys_pilot),
                    PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED
                    | PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT,
                    ctypes.byref(pilot_tbl),
                )
                if hr < 0 or not pilot_tbl.value:
                    raise RuntimeError(
                        f"PilotMphf CreateTable32Ex(hash={hash_id}) failed: "
                        f"0x{hr & 0xFFFFFFFF:08x}"
                    )
                try:
                    for k in range(4096):
                        lib.PhOnlineJitIndex32(
                            pilot_tbl, c_pilot[k], ctypes.byref(idx_val)
                        )
                    lib.PhOnlineJitIndex32Batch(
                        pilot_tbl, c_pilot, len(keys_pilot), c_out
                    )
                    lib.PhOnlineJitIndex32BatchPrefetch(
                        pilot_tbl, c_pilot, len(keys_pilot), c_out
                    )
                    eff_b = ctypes.c_int32()
                    eff_w = ctypes.c_uint32()
                    lib.PhOnlineJitCompileTableEx(
                        ctx,
                        pilot_tbl,
                        PH_ONLINE_JIT_BACKEND_RAWDOG,
                        16,
                        PH_ONLINE_JIT_MAX_ISA_AUTO,
                        PH_ONLINE_JIT_COMPILE_FLAG_PREFETCH_BATCH,
                        ctypes.byref(eff_b),
                        ctypes.byref(eff_w),
                    )
                    lib.PhOnlineJitIndex32Batch(
                        pilot_tbl, c_pilot, len(keys_pilot), c_out
                    )
                finally:
                    lib.PhOnlineJitReleaseTable(pilot_tbl)

                if passes > 1 and (time.monotonic() - start) >= target_seconds:
                    break

            if (time.monotonic() - start) >= target_seconds:
                break
    finally:
        lib.PhOnlineJitClose(ctx)

    elapsed = time.monotonic() - start
    print(
        f"[build-pgo] Completed {passes} training sweep pass(es) in {elapsed:.1f}s",
        flush=True,
    )


def run_cli_training(
    cli_exe: Path,
    source_dir: Path,
    pgo_dir: Path,
    env: dict[str, str],
    preset: str,
) -> None:
    _ = source_dir
    hashes = (
        ("MultiplyShiftR", "Mulshrolate4RX")
        if preset == "quick"
        else tuple(name for name, _ in CURATED_HASHES)
    )
    keys_nz = make_sorted_keys(4096, include_zero=False)
    keys_z = make_sorted_keys(4096, include_zero=True)
    with tempfile.TemporaryDirectory(prefix="ph-pgo-cli-") as tmp_out:
        tmp_path = Path(tmp_out)
        nz_file = tmp_path / "CliTrainNonZero-4096.keys"
        z_file = tmp_path / "CliTrainWithZero-4096.keys"
        nz_file.write_bytes(struct.pack(f"<{len(keys_nz)}I", *keys_nz))
        z_file.write_bytes(struct.pack(f"<{len(keys_z)}I", *keys_z))

        for hash_name in hashes:
            for extra_flag in (None, "--UseBipartiteGraph", "--UseFastRange"):
                keys_file = nz_file if extra_flag is None else z_file
                cmd = [
                    str(cli_exe),
                    str(keys_file),
                    tmp_out,
                    "Chm01",
                    hash_name,
                    "And",
                    "4",
                    "--NoFileIo",
                    "--AttemptsBeforeTableResize=128",
                    "--Quiet",
                ]
                if extra_flag:
                    cmd.append(extra_flag)
                res = subprocess.run(
                    cmd,
                    cwd=pgo_dir,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                )
                if res.returncode != 0:
                    detail = (res.stderr or "").strip()
                    print(
                        f"[build-pgo] Warning: supplementary CLI training command "
                        f"exited with {res.returncode}: {' '.join(cmd)}"
                        + (f"\n{detail}" if detail else ""),
                        file=sys.stderr,
                        flush=True,
                    )


def clean_profile_dir(pgo_dir: Path) -> None:
    if not pgo_dir.exists():
        return
    for ext in ("*.gcda", "*.profraw", "*.profdata", "*.pgc", "*.pgd"):
        for item in pgo_dir.rglob(ext):
            item.unlink(missing_ok=True)


def merge_and_verify_profiles(
    compiler_family: str,
    build_dir: Path,
    pgo_dir: Path,
    *,
    llvm_profdata_arg: str | None,
    pgomgr_arg: str | None,
    env: dict[str, str],
) -> None:
    if compiler_family == "gcc":
        gcda_files = list(pgo_dir.rglob("*.gcda"))
        if not gcda_files:
            raise RuntimeError(
                f"GCC PGO training produced zero .gcda files under {pgo_dir}"
            )
        print(
            f"[build-pgo] Verified {len(gcda_files)} GCC .gcda "
            f"profile file(s) in {pgo_dir}",
            flush=True,
        )
        return

    if compiler_family == "clang":
        profraw_files = sorted(pgo_dir.glob("*.profraw"))
        if not profraw_files:
            raise RuntimeError(
                f"Clang PGO training produced zero .profraw files in {pgo_dir}"
            )
        llvm_profdata = discover_llvm_profdata(llvm_profdata_arg, build_dir)
        profdata_out = pgo_dir / "perfecthash.profdata"
        run_cmd(
            [
                llvm_profdata,
                "merge",
                f"-output={profdata_out}",
                *[str(p) for p in profraw_files],
            ],
            env=env,
        )
        if not profdata_out.is_file() or profdata_out.stat().st_size == 0:
            raise RuntimeError(
                f"Merged Clang profdata missing or empty: {profdata_out}"
            )
        print(
            f"[build-pgo] Merged {len(profraw_files)} .profraw file(s) -> "
            f"{profdata_out}",
            flush=True,
        )
        return

    if compiler_family == "msvc":
        pgc_files = sorted(pgo_dir.glob("*.pgc"))
        if not pgc_files:
            raise RuntimeError(
                f"MSVC PGO training produced zero .pgc files in {pgo_dir}"
            )
        pgomgr, _ = discover_msvc_pgo_tools(pgomgr_arg, build_dir)
        merged_count = 0
        for pgd_file in sorted(pgo_dir.glob("*.pgd")):
            matching_pgc = list(pgo_dir.glob(f"{pgd_file.stem}!*.pgc"))
            if not matching_pgc:
                continue
            run_cmd([pgomgr, "/merge", str(pgd_file)], cwd=pgo_dir, env=env)
            merged_count += 1
        if merged_count == 0:
            names = [p.name for p in pgc_files]
            raise RuntimeError(
                f"Found .pgc files ({names}) but no matching .pgd in {pgo_dir}"
            )
        print(
            f"[build-pgo] Merged {len(pgc_files)} MSVC .pgc file(s) "
            f"across {merged_count} .pgd database(s)",
            flush=True,
        )
        return

    raise RuntimeError(f"Unhandled compiler family: {compiler_family}")


def build_cmake_configure_cmd(
    cmake_exe: str,
    source_dir: Path,
    build_dir: Path,
    pgo_dir: Path,
    *,
    generate: bool,
    use: bool,
    config: str,
    generator: str | None,
    cmake_args: list[str],
) -> list[str]:
    cmd = [
        cmake_exe,
        "-S",
        str(source_dir),
        "-B",
        str(build_dir),
        f"-DCMAKE_BUILD_TYPE={config}",
        f"-DPERFECTHASH_ENABLE_PGO_GENERATE={'ON' if generate else 'OFF'}",
        f"-DPERFECTHASH_ENABLE_PGO_USE={'ON' if use else 'OFF'}",
        f"-DPERFECTHASH_PGO_DIR={pgo_dir}",
    ]
    if generator:
        cmd.extend(["-G", generator])
    cmd.extend(cmake_args)
    return cmd


def build_cmake_build_cmd(
    cmake_exe: str,
    build_dir: Path,
    *,
    config: str,
    jobs: int,
    targets: list[str] | None,
) -> list[str]:
    cmd = [cmake_exe, "--build", str(build_dir), "--config", config, "-j", str(jobs)]
    if targets:
        cmd.extend(["--target", *targets])
    return cmd


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source_dir = args.source_dir.resolve()
    build_dir = args.build_dir.resolve()
    pgo_dir = (
        args.pgo_dir.resolve()
        if args.pgo_dir is not None
        else (build_dir / "pgo-profiles").resolve()
    )
    target_seconds = (
        args.training_seconds
        if args.training_seconds is not None
        else (2.5 if args.training_preset == "quick" else 35.0)
    )

    if args.internal_verify_only:
        if args.internal_lib_path is None:
            raise RuntimeError("--internal-lib-path is required")
        run_verify_smoke(args.internal_lib_path)
        return 0

    if args.internal_train_worker:
        if args.internal_lib_path is None:
            raise RuntimeError("--internal-lib-path is required")
        run_inproc_training_worker(
            args.internal_lib_path,
            source_dir,
            args.training_preset,
            target_seconds,
        )
        return 0

    gen_configure_cmd = build_cmake_configure_cmd(
        args.cmake,
        source_dir,
        build_dir,
        pgo_dir,
        generate=True,
        use=False,
        config=args.config,
        generator=args.generator,
        cmake_args=args.cmake_args,
    )
    build_cmd = build_cmake_build_cmd(
        args.cmake, build_dir, config=args.config, jobs=args.jobs, targets=args.targets
    )
    use_configure_cmd = build_cmake_configure_cmd(
        args.cmake,
        source_dir,
        build_dir,
        pgo_dir,
        generate=False,
        use=True,
        config=args.config,
        generator=args.generator,
        cmake_args=args.cmake_args,
    )

    if args.dry_run:
        run_cmd(gen_configure_cmd, dry_run=True)
        run_cmd(build_cmd, dry_run=True)
        print(
            f"[build-pgo] (dry-run) Run {args.training_preset} PGO training sweep "
            f"(~{target_seconds:.1f}s) -> {pgo_dir}"
        )
        print(f"[build-pgo] (dry-run) Merge PGO profiles in {pgo_dir}")
        run_cmd(use_configure_cmd, dry_run=True)
        run_cmd(build_cmd, dry_run=True)
        return 0

    if args.clean_profiles:
        clean_profile_dir(pgo_dir)
    pgo_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: Configure and build instrumented binaries.
    print("[build-pgo] === Phase 1/4: PGO Generate Configure & Build ===", flush=True)
    run_cmd(gen_configure_cmd)
    compiler_family = detect_compiler_family(build_dir)
    print(f"[build-pgo] Detected compiler family: {compiler_family}", flush=True)
    run_cmd(build_cmd)

    # Prepare runtime environment so instrumented libraries write profiles into pgo_dir.
    train_env = dict(os.environ)
    train_env["LLVM_PROFILE_FILE"] = str(pgo_dir / "perfecthash-%p-%m.profraw")
    train_env["VCPROFILE_PATH"] = str(pgo_dir)
    if compiler_family == "msvc":
        _, extra_vc_dirs = discover_msvc_pgo_tools(args.pgomgr, build_dir)
        if extra_vc_dirs:
            prepended = os.pathsep.join(str(d) for d in extra_vc_dirs)
            train_env["PATH"] = f"{prepended}{os.pathsep}{train_env.get('PATH', '')}"

    lib_path = find_built_shared_library(build_dir, args.config)
    cli_exe = find_built_cli_exe(build_dir, args.config)
    lib_dir_str = str(lib_path.parent)
    if sys.platform == "darwin":
        prev_dyld = train_env.get("DYLD_LIBRARY_PATH", "")
        train_env["DYLD_LIBRARY_PATH"] = (
            f"{lib_dir_str}{os.pathsep}{prev_dyld}" if prev_dyld else lib_dir_str
        )
    elif os.name != "nt":
        prev_ld = train_env.get("LD_LIBRARY_PATH", "")
        train_env["LD_LIBRARY_PATH"] = (
            f"{lib_dir_str}{os.pathsep}{prev_ld}" if prev_ld else lib_dir_str
        )

    # Phase 2: Execute training workload in a child process so profile runtimes
    # flush deterministically on normal process exit.
    print(
        f"[build-pgo] === Phase 2/4: PGO Training Sweep "
        f"(preset={args.training_preset}, target={target_seconds:.1f}s) ===",
        flush=True,
    )
    run_cmd(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--internal-train-worker",
            "--source-dir",
            str(source_dir),
            "--training-preset",
            args.training_preset,
            "--training-seconds",
            str(target_seconds),
            "--internal-lib-path",
            str(lib_path),
        ],
        cwd=pgo_dir,
        env=train_env,
    )
    if cli_exe is not None:
        print(f"[build-pgo] Training CLI executable: {cli_exe}", flush=True)
        run_cli_training(cli_exe, source_dir, pgo_dir, train_env, args.training_preset)

    # Phase 3: Verify and merge profile artifacts.
    print("[build-pgo] === Phase 3/4: PGO Profile Verification & Merge ===", flush=True)
    merge_and_verify_profiles(
        compiler_family,
        build_dir,
        pgo_dir,
        llvm_profdata_arg=args.llvm_profdata,
        pgomgr_arg=args.pgomgr,
        env=train_env,
    )

    # Phase 4: Reconfigure with PERFECTHASH_ENABLE_PGO_USE=ON and rebuild.
    print(
        "[build-pgo] === Phase 4/4: PGO Use Configure & Optimized Build ===", flush=True
    )
    run_cmd(use_configure_cmd)
    run_cmd(build_cmd)

    opt_lib_path = find_built_shared_library(build_dir, args.config)
    run_cmd(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--internal-verify-only",
            "--internal-lib-path",
            str(opt_lib_path),
        ],
        cwd=build_dir,
    )
    print(
        f"[build-pgo] PGO optimized build complete and verified: {opt_lib_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
