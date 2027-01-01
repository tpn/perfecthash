#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Cross-platform Profile-Guided Optimization (PGO) build helper for PerfectHash.

Orchestrates:
  1. Instrumented CMake configure + build (-DPERFECTHASH_ENABLE_PGO_GENERATE=ON)
  2. Representative training sweep (~30-45s default) across all 6 curated hashes:
     Chm01 (And), Bipartite, FastRange, PilotMphf, CRuntime scalar/batch/prefetch
     lookups, JIT compilation/dispatch, and PerfectHashCreate CLI (when built)
  3. Profile verification & merge (pgomgr on MSVC, llvm-profdata on Clang, .gcda on GCC)
  4. Optimized PGO configure + build (-DPERFECTHASH_ENABLE_PGO_USE=ON) and smoke check

Note on static archives:
  Clang shares merged `perfecthash.profdata` across shared and static targets; on
  GCC and MSVC, static archive targets (`PerfectHashOnlineStatic`,
  `PerfectHashOnlineCoreStatic`) compile cleanly without profile warnings while
  all active shared `PhOnlineJit` libraries and `PerfectHashCreateExe` in the
  selected target/profile set are trained directly.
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
    ("MultiplyShiftRX", 1),
    ("Mulshrolate2RX", 2),
    ("Mulshrolate4RX", 3),
    ("XorShiftMultiplyRX", 4),
    ("MultiplyXorShiftMultiplyRX", 5),
)

SHARED_ONLINE_TARGETS: tuple[str, ...] = (
    "PerfectHash",
    "PerfectHashOnlineCore",
    "PerfectHashOnline",
)

PH_ONLINE_JIT_HASH_ABI_VERSION = 4
PH_ONLINE_JIT_BACKEND_AUTO = 0
PH_ONLINE_JIT_BACKEND_RAWDOG = 1
PH_ONLINE_JIT_BACKEND_LLVM = 2
PH_ONLINE_JIT_MAX_ISA_AUTO = 0


# Keep PGO usable without installing the Python package. Training only sets
# the first seven create bits and the ordinary prefetch bit.
class CreateFlags(ctypes.Structure):
    _fields_ = [
        ("SortKeys", ctypes.c_uint32, 1),
        ("PreserveKeyOrder", ctypes.c_uint32, 1),
        ("KeysAreSorted", ctypes.c_uint32, 1),
        ("NoAssigned16", ctypes.c_uint32, 1),
        ("Bipartite", ctypes.c_uint32, 1),
        ("FastRange", ctypes.c_uint32, 1),
        ("CompactPilot", ctypes.c_uint32, 1),
        ("Remaining", ctypes.c_uint32, 25),
    ]


class CompileFlags(ctypes.Structure):
    _fields_ = [
        ("StrictVectorWidth", ctypes.c_uint32, 1),
        ("PrefetchBatch", ctypes.c_uint32, 1),
        ("DeepPrefetchBatch", ctypes.c_uint32, 1),
        ("Unused", ctypes.c_uint32, 29),
    ]


def verify_curated_hashes_in_sync(source_dir: Path) -> None:
    ph_header = source_dir / "include" / "PerfectHash" / "PerfectHash.h"
    jit_header = source_dir / "include" / "PerfectHash" / "PerfectHashOnlineJit.h"
    if not ph_header.is_file() or not jit_header.is_file():
        return

    ph_text = ph_header.read_text(encoding="utf-8", errors="replace")
    macro_match = re.search(
        r"#define\s+PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY\(ENTRY\)\s*"
        r"((?:\\\r?\n|[^\r\n])*)",
        ph_text,
    )
    if not macro_match:
        raise RuntimeError(
            "Could not parse PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY in "
            f"{ph_header}"
        )
    header_good_names = tuple(
        re.findall(r"ENTRY\(\s*([A-Za-z0-9_]+)\s*\)", macro_match.group(1))
    )
    if not header_good_names:
        raise RuntimeError(
            "Found zero ENTRY(...) items in "
            f"PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY ({ph_header})"
        )

    jit_text = jit_header.read_text(encoding="utf-8", errors="replace")
    enum_match = re.search(
        r"typedef\s+enum\s+PH_ONLINE_JIT_HASH_FUNCTION\s*\{([^}]*)\}",
        jit_text,
        re.DOTALL,
    )
    if not enum_match:
        raise RuntimeError(
            f"Could not parse PH_ONLINE_JIT_HASH_FUNCTION in {jit_header}"
        )
    enum_values: dict[str, int] = {}
    next_val = 0
    for raw_item in enum_match.group(1).split(","):
        cleaned = re.sub(r"//.*", "", raw_item).strip()
        if not cleaned:
            continue
        item_match = re.match(
            r"^PhOnlineJitHash([A-Za-z0-9_]+)(?:\s*=\s*(\d+))?$", cleaned
        )
        if not item_match:
            continue
        name = item_match.group(1)
        if item_match.group(2) is not None:
            next_val = int(item_match.group(2))
        enum_values[name] = next_val
        next_val += 1

    expected = tuple(
        (name, enum_values[name]) for name in header_good_names if name in enum_values
    )
    if expected != CURATED_HASHES:
        raise RuntimeError(
            f"CURATED_HASHES {CURATED_HASHES} out of sync with "
            f"canonical headers {expected}"
        )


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


def cmake_bool_is_true(value: str | None, *, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    return value.strip().upper() in ("1", "ON", "YES", "TRUE", "Y")


def detect_compiler_family(build_dir: Path) -> str:
    toolchain = (
        read_cmake_cache_var(build_dir, "PERFECTHASH_PGO_TOOLCHAIN") or ""
    ).strip()
    if toolchain in ("msvc", "gcc", "clang"):
        return toolchain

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


def detect_compiler_major_version(
    build_dir: Path, c_compiler: str | None
) -> str | None:
    ver = (
        read_cmake_cache_var(build_dir, "PERFECTHASH_DETECTED_C_COMPILER_VERSION")
        or read_cmake_cache_var(build_dir, "CMAKE_C_COMPILER_VERSION")
        or ""
    ).strip()
    if not ver:
        for comp_cmake in (build_dir / "CMakeFiles").rglob("CMakeCCompiler.cmake"):
            text = comp_cmake.read_text(encoding="utf-8", errors="replace")
            match = re.search(r'set\(CMAKE_C_COMPILER_VERSION\s+"([^"]+)"\)', text)
            if match:
                ver = match.group(1).strip()
                break
    ver_match = re.match(r"^(\d+)", ver)
    if ver_match:
        return ver_match.group(1)
    if c_compiler:
        suffix_match = re.search(r"-(\d+)(?:\.exe)?$", Path(c_compiler).name)
        if suffix_match:
            return suffix_match.group(1)
    return None


def discover_llvm_profdata(explicit: str | None, build_dir: Path) -> str:
    if explicit:
        found = shutil.which(explicit) or (
            explicit if Path(explicit).is_file() else None
        )
        if found:
            return found
        raise FileNotFoundError(f"Explicit llvm-profdata not found: {explicit}")

    c_compiler = read_cmake_cache_var(build_dir, "CMAKE_C_COMPILER")
    major_ver = detect_compiler_major_version(build_dir, c_compiler)

    if c_compiler:
        compiler_path = Path(c_compiler)
        candidate_dirs: list[Path] = []
        for parent in (compiler_path.resolve().parent, compiler_path.parent):
            if parent not in candidate_dirs:
                candidate_dirs.append(parent)
        sibling_names: list[str] = []
        if major_ver:
            sibling_names.append(f"llvm-profdata-{major_ver}")
        sibling_names.append("llvm-profdata")
        for directory in candidate_dirs:
            for name in sibling_names:
                candidate = directory / (f"{name}.exe" if os.name == "nt" else name)
                if candidate.is_file():
                    return str(candidate)

    if major_ver:
        matched_major = shutil.which(f"llvm-profdata-{major_ver}")
        if matched_major:
            return matched_major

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


def normalize_build_profile(raw_profile: str | None) -> str:
    norm = (raw_profile or "full").strip().lower()
    if norm == "online-rawdog":
        return "online-rawdog-jit"
    if norm == "online-rawdog-llvm":
        return "online-rawdog-and-llvm-jit"
    return norm or "full"


def resolve_selected_target_names(
    build_dir: Path, explicit_targets: list[str] | None
) -> tuple[list[str], bool]:
    if explicit_targets:
        requested = {t.strip() for t in explicit_targets if t and t.strip()}
        if "all" in {r.lower() for r in requested}:
            return resolve_selected_target_names(build_dir, None)
        shared = [t for t in SHARED_ONLINE_TARGETS if t in requested]
        want_cli = (
            "PerfectHashCreateExe" in requested or "PerfectHashCreate" in requested
        )
        if not shared and not want_cli:
            raise RuntimeError(
                f"Requested --target {sorted(requested)} does not include any "
                f"trainable shared library ({', '.join(SHARED_ONLINE_TARGETS)}) "
                "or PerfectHashCreateExe."
            )
        return shared, want_cli

    profile = normalize_build_profile(
        read_cmake_cache_var(build_dir, "PERFECTHASH_BUILD_PROFILE")
    )
    build_exes = cmake_bool_is_true(
        read_cmake_cache_var(build_dir, "PERFECTHASH_BUILD_EXES"),
        default=(profile == "full"),
    )
    if profile == "online-rawdog-jit":
        return ["PerfectHashOnlineCore"], False
    if profile in ("online-rawdog-and-llvm-jit", "online-llvm-jit"):
        return ["PerfectHash", "PerfectHashOnlineCore"], False
    return list(SHARED_ONLINE_TARGETS), build_exes


def shared_library_filename(target_name: str) -> str:
    if os.name == "nt":
        return f"{target_name}.dll"
    if sys.platform == "darwin":
        return f"lib{target_name}.dylib"
    return f"lib{target_name}.so"


def find_target_shared_library(build_dir: Path, config: str, target_name: str) -> Path:
    filename = shared_library_filename(target_name)
    is_multi_config = bool(read_cmake_cache_var(build_dir, "CMAKE_CONFIGURATION_TYPES"))
    if os.name == "nt":
        subdirs = (
            (build_dir / "bin" / config, build_dir / "lib" / config)
            if is_multi_config
            else (build_dir / "bin", build_dir / "lib", build_dir / "bin" / config)
        )
    else:
        subdirs = (
            (build_dir / "lib" / config,)
            if is_multi_config
            else (build_dir / "lib", build_dir / "lib" / config)
        )

    for subdir in subdirs:
        candidate = subdir / filename
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        f"Failed to locate built shared library '{filename}' for target "
        f"'{target_name}' (config='{config}') under {build_dir}"
    )


def find_built_cli_exe(build_dir: Path, config: str) -> Path | None:
    exe_name = "PerfectHashCreate.exe" if os.name == "nt" else "PerfectHashCreate"
    is_multi_config = bool(read_cmake_cache_var(build_dir, "CMAKE_CONFIGURATION_TYPES"))
    subdirs = (
        (build_dir / "bin" / config,)
        if is_multi_config
        else (build_dir / "bin", build_dir / "bin" / config)
    )
    for subdir in subdirs:
        candidate = subdir / exe_name
        if candidate.is_file():
            return candidate
    return None


def resolve_built_training_artifacts(
    build_dir: Path,
    config: str,
    selected_shared_targets: list[str],
    want_cli: bool,
) -> tuple[list[tuple[str, Path]], Path | None]:
    libs: list[tuple[str, Path]] = []
    for target_name in selected_shared_targets:
        libs.append(
            (target_name, find_target_shared_library(build_dir, config, target_name))
        )
    cli_exe: Path | None = None
    if want_cli:
        cli_exe = find_built_cli_exe(build_dir, config)
        if cli_exe is None and not libs:
            raise FileNotFoundError(
                f"Failed to locate built PerfectHashCreate CLI for config='{config}' "
                f"under {build_dir}"
            )
    return libs, cli_exe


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

    version = getattr(lib, "PhOnlineJitGetHashAbiVersion", None)
    if version is None:
        raise RuntimeError(f"{lib_path} is missing PhOnlineJitGetHashAbiVersion")
    version.argtypes = []
    version.restype = ctypes.c_uint32
    abi = version()
    if abi != PH_ONLINE_JIT_HASH_ABI_VERSION:
        raise RuntimeError(
            f"{lib_path} reports OnlineJit ABI v{abi}, "
            f"expected v{PH_ONLINE_JIT_HASH_ABI_VERSION}"
        )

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
        ctypes.POINTER(CreateFlags),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.PhOnlineJitCreateTable32Ex.restype = ctypes.c_int32

    lib.PhOnlineJitCompileTableEx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.POINTER(CompileFlags),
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
        smoke_hash_id = dict(CURATED_HASHES)["XorShiftMultiplyRX"]
        for flags in (
            CreateFlags(KeysAreSorted=1, FastRange=1),
            CreateFlags(KeysAreSorted=1, CompactPilot=1),
        ):
            tbl = ctypes.c_void_p()
            hr = lib.PhOnlineJitCreateTable32Ex(
                ctx,
                smoke_hash_id,
                c_keys,
                len(keys),
                ctypes.byref(flags),
                ctypes.byref(tbl),
            )
            if hr < 0 or not tbl.value:
                word = ctypes.c_uint32.from_buffer_copy(flags).value
                raise RuntimeError(
                    f"Smoke CreateTable32Ex(flags=0x{word:x}) failed: "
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
                        (c_nz, 2048, CreateFlags(KeysAreSorted=1)),
                        (
                            c_z,
                            2048,
                            CreateFlags(KeysAreSorted=1, Bipartite=1),
                        ),
                        (
                            c_z,
                            2048,
                            CreateFlags(KeysAreSorted=1, FastRange=1),
                        ),
                        (
                            c_z,
                            2048,
                            CreateFlags(KeysAreSorted=1, CompactPilot=1),
                        ),
                    ):
                        tbl = ctypes.c_void_p()
                        hr = lib.PhOnlineJitCreateTable32Ex(
                            ctx,
                            hash_id,
                            c_arr,
                            count,
                            ctypes.byref(flags),
                            ctypes.byref(tbl),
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
                                    None,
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
                    (
                        c_16_nz,
                        len(keys_16_nz),
                        CreateFlags(KeysAreSorted=1),
                    ),
                    (
                        c_32_nz,
                        len(keys_32_nz),
                        CreateFlags(KeysAreSorted=1, NoAssigned16=1),
                    ),
                    (
                        c_16_z,
                        len(keys_16_z),
                        CreateFlags(KeysAreSorted=1, Bipartite=1),
                    ),
                    (
                        c_32_z,
                        len(keys_32_z),
                        CreateFlags(KeysAreSorted=1, Bipartite=1),
                    ),
                    (
                        c_16_z,
                        len(keys_16_z),
                        CreateFlags(KeysAreSorted=1, FastRange=1),
                    ),
                    (
                        c_32_z,
                        len(keys_32_z),
                        CreateFlags(KeysAreSorted=1, FastRange=1),
                    ),
                )

                for c_arr, count, flags in workloads:
                    tbl = ctypes.c_void_p()
                    hr = lib.PhOnlineJitCreateTable32Ex(
                        ctx,
                        hash_id,
                        c_arr,
                        count,
                        ctypes.byref(flags),
                        ctypes.byref(tbl),
                    )
                    if hr < 0 or not tbl.value:
                        word = ctypes.c_uint32.from_buffer_copy(flags).value
                        raise RuntimeError(
                            f"CreateTable32Ex(hash={hash_id}, flags=0x{word:x}) "
                            f"failed: 0x{hr & 0xFFFFFFFF:08x}"
                        )
                    try:
                        scalar_iters = min(count, 4096)
                        for k in range(scalar_iters):
                            lib.PhOnlineJitIndex32(tbl, c_arr[k], ctypes.byref(idx_val))
                        for _ in range(4):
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
                                PH_ONLINE_JIT_BACKEND_RAWDOG,
                                16,
                                PH_ONLINE_JIT_MAX_ISA_AUTO,
                                None,
                                ctypes.byref(eff_b),
                                ctypes.byref(eff_w),
                            )
                            >= 0
                        ):
                            for _ in range(4):
                                lib.PhOnlineJitIndex32Batch(tbl, c_arr, count, c_out)

                        if not (flags.Bipartite or flags.FastRange) and (
                            lib.PhOnlineJitCompileTableEx(
                                ctx,
                                tbl,
                                PH_ONLINE_JIT_BACKEND_LLVM,
                                8,
                                PH_ONLINE_JIT_MAX_ISA_AUTO,
                                None,
                                ctypes.byref(eff_b),
                                ctypes.byref(eff_w),
                            )
                            >= 0
                        ):
                            lib.PhOnlineJitIndex32Batch(tbl, c_arr, count, c_out)
                    finally:
                        lib.PhOnlineJitReleaseTable(tbl)

                pilot_tbl = ctypes.c_void_p()
                hr = lib.PhOnlineJitCreateTable32Ex(
                    ctx,
                    hash_id,
                    c_pilot,
                    len(keys_pilot),
                    ctypes.byref(CreateFlags(KeysAreSorted=1, CompactPilot=1)),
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
                        ctypes.byref(CompileFlags(PrefetchBatch=1)),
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
        f"[build-pgo] Completed {passes} training sweep pass(es) in {elapsed:.1f}s "
        f"({lib_path.name})",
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
                    "--MaxSolveAttempts=128",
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
    # Preserve MSVC *.pgd link databases across reruns so up-to-date Ninja
    # instrumented targets do not lose their link-generated database; stale
    # counts in existing .pgd databases are cleared via `pgomgr /clear`.
    for ext in ("*.gcda", "*.profraw", "*.profdata", "*.pgc"):
        for item in pgo_dir.rglob(ext):
            item.unlink(missing_ok=True)


def prepare_msvc_pgd_databases(
    pgo_dir: Path,
    pgomgr: str,
    build_cmd: list[str],
    trained_artifacts: list[tuple[str, Path]],
    *,
    clean_profiles: bool,
    env: dict[str, str],
) -> None:
    missing_binaries: list[Path] = []
    for target_name, binary_path in trained_artifacts:
        pgd_path = pgo_dir / f"{target_name}.pgd"
        if not pgd_path.is_file() and binary_path.is_file():
            missing_binaries.append(binary_path)

    if missing_binaries:
        for binary_path in missing_binaries:
            print(
                f"[build-pgo] Removing {binary_path} to regenerate "
                "missing MSVC .pgd database",
                flush=True,
            )
            binary_path.unlink(missing_ok=True)
        run_cmd(build_cmd)

    if clean_profiles:
        for target_name, _ in trained_artifacts:
            pgd_path = pgo_dir / f"{target_name}.pgd"
            if pgd_path.is_file():
                run_cmd([pgomgr, "/clear", str(pgd_path)], cwd=pgo_dir, env=env)


def merge_and_verify_profiles(
    compiler_family: str,
    build_dir: Path,
    pgo_dir: Path,
    *,
    expected_targets: list[str],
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
        missing_targets: list[str] = []
        for target_name in expected_targets:
            marker = f"{target_name}.dir"
            if not any(marker in str(p) for p in gcda_files):
                missing_targets.append(target_name)
        if missing_targets:
            raise RuntimeError(
                f"GCC PGO training produced zero .gcda files for target(s) "
                f"{missing_targets} under {pgo_dir}"
            )
        print(
            f"[build-pgo] Verified {len(gcda_files)} GCC .gcda "
            f"profile file(s) across {expected_targets} in {pgo_dir}",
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
        merged_targets: list[str] = []
        missing_targets = []
        for target_name in expected_targets:
            pgd_file = pgo_dir / f"{target_name}.pgd"
            matching_pgc = list(pgo_dir.glob(f"{target_name}!*.pgc"))
            if not pgd_file.is_file() or not matching_pgc:
                missing_targets.append(target_name)
                continue
            run_cmd([pgomgr, "/merge", str(pgd_file)], cwd=pgo_dir, env=env)
            merged_targets.append(target_name)
        if missing_targets:
            names = [p.name for p in pgc_files]
            raise RuntimeError(
                f"Missing .pgd or .pgc profile data for target(s) {missing_targets} "
                f"in {pgo_dir} (found .pgc files: {names})"
            )
        print(
            f"[build-pgo] Merged {len(pgc_files)} MSVC .pgc file(s) "
            f"across {merged_targets}",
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
    verify_curated_hashes_in_sync(source_dir)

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
    if compiler_family == "msvc" and args.config.strip().lower() == "debug":
        raise RuntimeError(
            "MSVC PGO instrumentation is disabled for Debug builds; "
            "select --config Release or --config RelWithDebInfo."
        )

    selected_shared_targets, want_cli = resolve_selected_target_names(
        build_dir, args.targets
    )
    run_cmd(build_cmd)

    # Prepare runtime environment so instrumented libraries write profiles into pgo_dir.
    train_env = dict(os.environ)
    train_env["LLVM_PROFILE_FILE"] = str(pgo_dir / "perfecthash-%p-%m.profraw")
    train_env["VCPROFILE_PATH"] = str(pgo_dir)
    pgomgr_exe: str | None = None
    if compiler_family == "msvc":
        pgomgr_exe, extra_vc_dirs = discover_msvc_pgo_tools(args.pgomgr, build_dir)
        if extra_vc_dirs:
            prepended = os.pathsep.join(str(d) for d in extra_vc_dirs)
            train_env["PATH"] = f"{prepended}{os.pathsep}{train_env.get('PATH', '')}"

    trained_libs, cli_exe = resolve_built_training_artifacts(
        build_dir, args.config, selected_shared_targets, want_cli
    )
    all_trained_artifacts: list[tuple[str, Path]] = list(trained_libs)
    if cli_exe is not None:
        all_trained_artifacts.append(("PerfectHashCreateExe", cli_exe))

    if compiler_family == "msvc" and pgomgr_exe is not None:
        prepare_msvc_pgd_databases(
            pgo_dir,
            pgomgr_exe,
            build_cmd,
            all_trained_artifacts,
            clean_profiles=args.clean_profiles,
            env=train_env,
        )

    primary_dir = (
        trained_libs[0][1].parent
        if trained_libs
        else (cli_exe.parent if cli_exe is not None else build_dir)
    )
    lib_dir_str = str(primary_dir)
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

    # Phase 2: Execute training workload in isolated child process(es) so profile
    # runtimes flush deterministically on normal process exit.
    print(
        f"[build-pgo] === Phase 2/4: PGO Training Sweep "
        f"(preset={args.training_preset}, target={target_seconds:.1f}s, "
        f"targets={[t for t, _ in all_trained_artifacts]}) ===",
        flush=True,
    )
    per_lib_seconds = (
        target_seconds / max(len(trained_libs), 1) if trained_libs else target_seconds
    )
    for target_name, lib_path in trained_libs:
        print(
            f"[build-pgo] Training shared library target {target_name}: {lib_path}",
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
                str(per_lib_seconds),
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
        expected_targets=[t for t, _ in all_trained_artifacts],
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

    opt_libs, opt_cli = resolve_built_training_artifacts(
        build_dir, args.config, selected_shared_targets, want_cli
    )
    for _target_name, opt_lib_path in opt_libs:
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
    verified_desc = (
        ", ".join(str(p) for _, p in opt_libs)
        if opt_libs
        else (str(opt_cli) if opt_cli is not None else str(build_dir))
    )
    print(
        f"[build-pgo] PGO optimized build complete and verified: {verified_desc}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
