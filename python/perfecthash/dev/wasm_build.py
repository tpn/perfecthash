#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Build freestanding PerfectHash WASM runtime, AOT fixtures, and JS SDK assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__:
    from .._repo import resolve_repo_root
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from perfecthash._repo import resolve_repo_root

REPO_ROOT = resolve_repo_root()
INCLUDE_DIR = REPO_ROOT / "include"
WASM_C_SRC = REPO_ROOT / "src" / "PerfectHashWasm" / "PerfectHashWasmCore.c"
WASM_JS_DIR = REPO_ROOT / "wasm" / "js"
WASM_TOOLS_DIR = REPO_ROOT / "wasm" / "tools"
DEFAULT_OUT_DIR = REPO_ROOT / "docs" / "guide" / "assets" / "wasm"

# Build perfecthash-core.wasm WITHOUT -msimd128 so the core solver, bundle
# loader, verifier, CompactPilot, and generic scalar tiers validate and run on
# 100% of scalar-only and SIMD128 WebAssembly engines alike.
WASM_CORE_CFLAGS = [
    "--target=wasm32-unknown-unknown",
    "-std=c11",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-Wdeclaration-after-statement",
    "-O3",
    "-mbulk-memory",
    "-nostdlib",
]

WASM_AOT_CFLAGS = [
    *WASM_CORE_CFLAGS,
    "-msimd128",
]


def _version_sort_key(path: Path) -> tuple[int, ...]:
    nums = [int(tok) for tok in re.findall(r"\d+", str(path))]
    return tuple(nums) if nums else (0,)


def _find_tool(name: str, env_var: str, fallback_globs: list[str]) -> str:
    override = os.environ.get(env_var)
    if override and Path(override).is_file():
        return override
    found = shutil.which(name)
    if found:
        return found
    for pattern in fallback_globs:
        matches = sorted(
            Path("/").glob(pattern.lstrip("/")),
            key=_version_sort_key,
            reverse=True,
        )
        for candidate in matches:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
    msg = (
        f"Required tool '{name}' not found on PATH (or via ${env_var}). "
        "On Ubuntu/Debian install with: sudo apt-get install -y clang lld nodejs"
    )
    raise RuntimeError(msg)


def discover_toolchain() -> dict[str, str | list[str]]:
    clang = _find_tool(
        "clang",
        "PH_WASM_CLANG",
        ["usr/bin/clang-[0-9]*", "usr/lib/llvm-*/bin/clang"],
    )
    wasm_ld_cmd: list[str]
    try:
        wasm_ld_bin = _find_tool(
            "wasm-ld",
            "PH_WASM_LD",
            [
                "usr/bin/wasm-ld*",
                "usr/lib/llvm-*/bin/wasm-ld",
                str(Path.home() / "miniforge3/envs/*/bin/wasm-ld"),
                str(Path.home() / "miniforge3/pkgs/llvmdev-*/bin/wasm-ld"),
            ],
        )
        wasm_ld_cmd = [wasm_ld_bin]
    except RuntimeError:
        lld_bin = _find_tool(
            "ld.lld",
            "PH_WASM_LD",
            [
                "usr/bin/ld.lld*",
                "usr/lib/llvm-*/bin/ld.lld",
                str(Path.home() / "miniforge3/envs/*/bin/ld.lld"),
            ],
        )
        wasm_ld_cmd = [lld_bin, "-flavor", "wasm"]
    node = _find_tool(
        "node",
        "PH_WASM_NODE",
        ["usr/bin/node", str(Path.home() / "miniforge3/bin/node")],
    )
    return {"clang": clang, "wasm_ld_cmd": wasm_ld_cmd, "node": node}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tool_version_line(cmd: str | list[str]) -> str:
    argv = [cmd, "--version"] if isinstance(cmd, str) else [*cmd, "--version"]
    res = subprocess.run(
        argv,
        check=True,
        capture_output=True,
        text=True,
    )
    return (res.stdout.strip().splitlines() or ["unknown"])[0].strip()


def _git_head_sha() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def compile_core_wasm(
    tools: dict[str, str | list[str]], out_wasm: Path, work_dir: Path
) -> None:
    obj_path = work_dir / "PerfectHashWasmCore.o"
    clang_bin = str(tools["clang"])
    wasm_ld_cmd = list(tools["wasm_ld_cmd"])
    subprocess.run(
        [
            clang_bin,
            *WASM_CORE_CFLAGS,
            f"-I{INCLUDE_DIR}",
            "-c",
            str(WASM_C_SRC),
            "-o",
            str(obj_path),
        ],
        check=True,
    )
    out_wasm.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            *wasm_ld_cmd,
            "--no-entry",
            "--export-dynamic",
            "--initial-memory=2097152",
            str(obj_path),
            "-o",
            str(out_wasm),
        ],
        check=True,
    )


def build_wasm_assets(out_dir: Path, *, verify: bool = True) -> Path:
    tools = discover_toolchain()
    out_abs = out_dir.resolve()
    out_abs.mkdir(parents=True, exist_ok=True)
    fixtures_dir = out_abs / "fixtures"
    fixtures_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="ph-wasm-build-") as tmp:
        work_dir = Path(tmp)
        core_wasm = out_abs / "perfecthash-core.wasm"
        compile_core_wasm(tools, core_wasm, work_dir)

        gen_js = WASM_TOOLS_DIR / "generate-aot-fixtures.mjs"
        aot_c = work_dir / "PerfectHashWasmAotFixtures.c"
        aot_meta = work_dir / "aot_meta.json"

        clang_bin = str(tools["clang"])
        node_bin = str(tools["node"])
        wasm_ld_cmd = list(tools["wasm_ld_cmd"])

        subprocess.run(
            [
                node_bin,
                str(gen_js),
                str(core_wasm),
                str(REPO_ROOT),
                str(aot_c),
                str(aot_meta),
                str(fixtures_dir),
            ],
            check=True,
        )

        aot_obj = work_dir / "PerfectHashWasmAotFixtures.o"
        aot_wasm = out_abs / "perfecthash-aot-fixtures.wasm"
        subprocess.run(
            [
                clang_bin,
                *WASM_AOT_CFLAGS,
                "-c",
                str(aot_c),
                "-o",
                str(aot_obj),
            ],
            check=True,
        )
        subprocess.run(
            [
                *wasm_ld_cmd,
                "--no-entry",
                "--export-dynamic",
                "--initial-memory=2097152",
                str(aot_obj),
                "-o",
                str(aot_wasm),
            ],
            check=True,
        )

        hw_src = REPO_ROOT / "keys" / "HologramWorld-31016.keys"
        ms_src = REPO_ROOT / "data" / "mshtml-37209.keys"
        shutil.copy2(hw_src, fixtures_dir / "HologramWorld-31016.keys")
        shutil.copy2(ms_src, fixtures_dir / "mshtml-37209.keys")

        for mjs in sorted(WASM_JS_DIR.glob("*.mjs")):
            shutil.copy2(mjs, out_abs / mjs.name)

        meta = json.loads(aot_meta.read_text(encoding="utf-8"))
        manifest = {
            "schemaVersion": "1.0.0",
            "perfecthashCommit": _git_head_sha(),
            "toolchain": {
                "clang": _tool_version_line(clang_bin),
                "wasmLd": _tool_version_line(wasm_ld_cmd),
                "coreCflags": WASM_CORE_CFLAGS,
                "aotCflags": WASM_AOT_CFLAGS,
            },
            "artifacts": {
                "coreWasm": {
                    "file": "perfecthash-core.wasm",
                    "bytes": core_wasm.stat().st_size,
                    "sha256": _sha256_file(core_wasm),
                },
                "aotFixturesWasm": {
                    "file": "perfecthash-aot-fixtures.wasm",
                    "bytes": aot_wasm.stat().st_size,
                    "sha256": _sha256_file(aot_wasm),
                },
            },
            "tables": meta["tables"],
        }
        manifest_path = fixtures_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )

        if verify:
            verify_js = WASM_TOOLS_DIR / "verify-wasm-parity.mjs"
            subprocess.run(
                [node_bin, str(verify_js), str(out_abs)],
                check=True,
            )
            sdk_test_js = REPO_ROOT / "wasm" / "tests" / "wasm-sdk.test.mjs"
            if sdk_test_js.is_file() and out_abs == DEFAULT_OUT_DIR.resolve():
                subprocess.run(
                    [node_bin, "--test", str(sdk_test_js)],
                    check=True,
                )

    return out_abs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        "--output-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Destination directory for WASM modules, fixtures, and ESM scripts.",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip Node AOT/RawDog/Generic parity verification pass.",
    )
    args = parser.parse_args()

    try:
        built = build_wasm_assets(args.output, verify=not args.skip_verify)
    except Exception as exc:
        print(f"Error building PerfectHash WASM assets: {exc}", file=sys.stderr)
        return 2

    core_kb = (built / "perfecthash-core.wasm").stat().st_size / 1024.0
    aot_kb = (built / "perfecthash-aot-fixtures.wasm").stat().st_size / 1024.0
    print(
        f"Built PerfectHash WASM assets at {built} "
        f"(core={core_kb:.1f} KiB, aot-fixtures={aot_kb:.1f} KiB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
