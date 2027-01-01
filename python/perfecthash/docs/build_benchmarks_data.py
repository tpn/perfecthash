# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Build canonical /benchmarks/ snapshot from perfecthash-benchmarks and SOTA data."""

from __future__ import annotations

import csv
import html
import io
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

from .._repo import resolve_repo_root
from .build_research_catalog import sync_research_catalog_files
from .fleet import FORBIDDEN_CATALOG_TERMS, RECEIPTS, gpu_receipts
from .hardware_catalog import (
    CPU_PROFILES,
    GPU_NAME_TO_ID,
    GPU_PROFILES,
    build_hardware_catalog,
)

REPO_ROOT = resolve_repo_root()
GUIDE_DIR = REPO_ROOT / "docs" / "guide"
CATALOG_JSON_PATH = GUIDE_DIR / "research" / "catalog.json"
BENCHMARKS_DATA_JSON_PATH = GUIDE_DIR / "benchmarks" / "data.json"
BENCHMARKS_DATA_JS_PATH = GUIDE_DIR / "assets" / "benchmarks-data.js"
COMPANION_PATH = RECEIPTS / "companion.json"
DEFAULT_BENCHMARKS_REPO = REPO_ROOT.parent / "perfecthash-benchmarks"
BENCHMARKS_REPO_URL = "https://github.com/tpn/perfecthash-benchmarks"
BENCHMARKS_PAGES_URL = "https://tpn.github.io/perfecthash-benchmarks"

CURATED_HASHES = (
    "MultiplyShiftRX",
    "MultiplyShiftR",
    "XorShiftMultiplyRX",
    "Mulshrolate2RX",
    "MultiplyXorShiftMultiplyRX",
    "Mulshrolate4RX",
)

HASH_SHORT = {
    "MultiplyShiftRX": "MSRX",
    "MultiplyShiftR": "MSR",
    "XorShiftMultiplyRX": "XSMRX",
    "Mulshrolate2RX": "M2RX",
    "MultiplyXorShiftMultiplyRX": "MXSMRX",
    "Mulshrolate4RX": "M4RX",
    "CompactPilot": "Pilot",
}


def _add_fleet(gpu: dict[str, Any]) -> None:
    """Keep measured environments separate while sharing one profile per GPU."""
    fleet = gpu_receipts()
    pilots = []
    for machine in fleet:
        machine_id = machine["hw_id"]
        gid = GPU_NAME_TO_ID[machine_id]
        profile = GPU_PROFILES[gid]
        label = profile["short_name"]
        if machine_id != gid:
            label = "GB300 (WSL2)"
        elif gid == "nvidia-gb300":
            label = "GB300 (Linux ARM64)"
        machine["profile_id"] = gid
        machine["label"] = label
        for row in machine["pilot_mphf"]:
            pilots.append(
                {
                    **row,
                    "machine_id": machine_id,
                    "environment": machine["environment"],
                    "gpu": label,
                    "hw_id": gid,
                    "release_year": profile["release_year"],
                    "msrp_usd": profile["msrp_usd"],
                    "msrp_label": profile["msrp_label"],
                    "msrp_scope": profile["msrp_scope"],
                }
            )
    gpu["pilot_fleet"] = pilots
    gpu["fleet"] = fleet


def _read_repo_text(repo: Path, rel_path: str, git_ref: str | None) -> str:
    if git_ref:
        out = subprocess.check_output(
            ["git", "-C", str(repo), "show", f"{git_ref}:{rel_path}"],
            stderr=subprocess.PIPE,
        )
        return out.decode("utf-8", errors="replace")
    return (repo / rel_path).read_text(encoding="utf-8", errors="replace")


def _try_read_repo_json(
    repo: Path, rel_path: str, git_ref: str | None
) -> dict[str, Any] | list[Any] | None:
    try:
        parsed: Any = json.loads(_read_repo_text(repo, rel_path, git_ref))
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError):
        return None
    if isinstance(parsed, (dict, list)):
        return parsed
    return None


def _get_repo_commit(repo: Path, git_ref: str | None) -> str:
    ref = git_ref or "HEAD"
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", ref],
            stderr=subprocess.PIPE,
        )
        return out.decode("utf-8").strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _fnum(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _round_or_none(val: float | None, digits: int = 3) -> float | None:
    if val is None:
        return None
    return round(val, digits)


def _arch_family(arch: str, cpu_model: str) -> str:
    a = arch.lower()
    m = cpu_model.lower()
    if a in ("arm64", "aarch64"):
        if "apple" in m:
            return "Apple Silicon"
        return "ARM64"
    if "amd" in m or "epyc" in m or "threadripper" in m or "ryzen" in m:
        return "AMD x86-64"
    if "intel" in m or "xeon" in m or "core" in m:
        return "Intel x86-64"
    return "x86-64"


def _parse_paper1_payloads(html_text: str) -> dict[str, Any]:
    """Extract embedded JSON payloads from companions/paper1-cpu.html."""
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html_text, re.DOTALL)
    dec = json.JSONDecoder()
    payloads: dict[str, Any] = {}
    for script in scripts:
        idx = script.find("})(...[")
        if idx == -1:
            continue
        try:
            arr, _ = dec.raw_decode(script, idx + 6)
        except json.JSONDecodeError:
            continue
        if isinstance(arr, list) and len(arr) >= 2 and isinstance(arr[0], str):
            payloads[arr[0]] = arr[1]
    return payloads


def _parse_paper2_specs(html_text: str) -> list[dict[str, Any]]:
    """Extract embedded Plotly figure specs from companions/paper2-gpu.html."""
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html_text, re.DOTALL)
    specs: list[dict[str, Any]] = []
    for script in scripts:
        match = re.search(r"const spec = (\{.*?\});\s*\n", script, re.DOTALL)
        if not match:
            continue
        try:
            spec = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        title_obj = spec.get("layout", {}).get("title", {})
        title_text = (
            title_obj.get("text", "") if isinstance(title_obj, dict) else str(title_obj)
        )
        title_clean = re.sub(r"<[^>]+>", "", title_text).strip()
        specs.append({"title": title_clean, "spec": spec})
    return specs


def _extract_cpu_run_breakdowns(
    repo: Path,
    leaderboard: list[dict[str, Any]],
    git_ref: str | None,
) -> tuple[
    list[dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
    dict[str, dict[str, Any]],
]:
    """Parse per-platform hardware metadata and results.csv breakdowns."""
    enriched_lb: list[dict[str, Any]] = []
    tier_rows: list[dict[str, Any]] = []
    scale_rows: list[dict[str, Any]] = []
    compile_points: list[dict[str, Any]] = []
    simd_width_rows: list[dict[str, Any]] = []
    hashkeys_rows: list[dict[str, Any]] = []
    hw_meta_by_slug: dict[str, dict[str, Any]] = {}

    for rank, entry in enumerate(leaderboard, start=1):
        rel_path = str(entry["rel_path"])
        hw_raw = _try_read_repo_json(repo, f"{rel_path}/hardware.json", git_ref)
        hw = hw_raw if isinstance(hw_raw, dict) else {}
        slug = str(entry.get("platform_slug", ""))
        if slug and (
            slug not in hw_meta_by_slug or len(hw) > len(hw_meta_by_slug[slug])
        ):
            hw_meta_by_slug[slug] = hw
        prof = CPU_PROFILES.get(slug, {})
        cpu_model = str(entry.get("cpu_model", ""))
        if slug == "arm-cortex-x925-n1x":
            cpu_model = prof["name"]
        os_name = str(entry.get("os", ""))
        arch = str(entry.get("arch", ""))
        family = _arch_family(arch, cpu_model)

        mem_desc = str(entry.get("memory_summary") or "").strip()
        if not mem_desc:
            raw_mem = hw.get("memory")
            mem_info: dict[str, Any] = raw_mem if isinstance(raw_mem, dict) else {}
            speed = (
                mem_info.get("configured_speed_mts")
                or mem_info.get("speed_mts")
                or hw.get("memory_configured_speed_mts")
            )
            mtype = mem_info.get("type") or hw.get("memory_type") or ""
            if speed:
                mem_desc = f"{mtype} {speed} MT/s".strip()

        lb_row: dict[str, Any] = {
            "rank": rank,
            "platform_slug": slug,
            "hw_id": slug,
            "cpu_model": cpu_model,
            "microarchitecture": (
                prof.get("architecture") or hw.get("microarchitecture") or ""
            ),
            "release_year": prof.get("release_year"),
            "msrp_usd": prof.get("msrp_usd"),
            "msrp_label": prof.get("msrp_label") or "\u2014",
            "msrp_scope": prof.get("msrp_scope") or "",
            "os": os_name,
            "arch": arch,
            "family": family,
            "logical_cpus": hw.get("logical_cpus"),
            "physical_cpus": hw.get("physical_cpus"),
            "memory_summary": mem_desc,
            "best_ns": _round_or_none(_fnum(entry.get("best_ns")), 3),
            "best_gkeys_s": _round_or_none(_fnum(entry.get("best_gkeys_s")), 2),
            "best_hash": entry.get("best_hash", ""),
            "best_tier": entry.get("best_tier", ""),
            "best_isa": entry.get("best_isa", ""),
            "winning_compiler": entry.get("winning_compiler") or "",
            "jit_best_ns": _round_or_none(_fnum(entry.get("jit_best_ns")), 3),
            "jit_best_hash": entry.get("jit_best_hash", ""),
            "jit_best_tier": entry.get("jit_best_tier", ""),
            "jit_warm_us": _round_or_none(_fnum(entry.get("jit_warm_us")), 1),
            "hk_best_ns": _round_or_none(_fnum(entry.get("hk_best_ns")), 4),
            "hk_best_gkeys_s": _round_or_none(_fnum(entry.get("hk_best_gkeys_s")), 2),
            "hk_best_isa": entry.get("hk_best_isa") or "",
            "hk_best_dispatch": entry.get("hk_best_dispatch") or "",
            "pilot_31k_ns": _round_or_none(_fnum(entry.get("pilot_31k_ns")), 3),
            "pilot_31k_tier": entry.get("pilot_31k_tier") or "",
            "pilot_31k_isa": entry.get("pilot_31k_isa") or "",
            "hashes_best_ns": {
                h: _round_or_none(_fnum(entry.get("hashes_best_ns", {}).get(h)), 3)
                for h in CURATED_HASHES
            },
            "hashes_jit_ns": {
                h: _round_or_none(_fnum(entry.get("hashes_jit_ns", {}).get(h)), 3)
                for h in CURATED_HASHES
            },
            "perfecthash_short_commit": entry.get("perfecthash_short_commit", ""),
            "run_id": entry.get("run_id", ""),
            "rel_path": rel_path,
            "github_user": entry.get("github_user", "tpn"),
        }
        enriched_lb.append(lb_row)

        # Parse per-run results.csv for detailed breakdowns
        try:
            csv_text = _read_repo_text(repo, f"{rel_path}/results.csv", git_ref)
        except (OSError, subprocess.CalledProcessError):
            continue

        rows = list(csv.DictReader(io.StringIO(csv_text)))
        plat_label = f"{cpu_model} ({os_name})"

        # 1) Best ns/key by tier at N=31,016 (sorted_indices/sorted_xor/pilot_indices)
        best_by_tier: dict[str, dict[str, Any]] = {}
        # 2) Scale ladder (N = 31016, 100000, 1000000, 10000000)
        best_by_scale: dict[tuple[int, str], dict[str, Any]] = {}
        # 3) SIMD width ladder at N=31,016 for Chm01
        best_by_width: dict[tuple[str, int, str], dict[str, Any]] = {}
        # 4) HashKeys by (isa, hash) at N=31,016
        best_hk: dict[tuple[str, str], dict[str, Any]] = {}

        for row in rows:
            ns = _fnum(row.get("ns_per_key"))
            if ns is None or ns <= 0:
                continue
            n_keys = int(_fnum(row.get("n")) or 0)
            tier = row.get("tier", "")
            hname = row.get("hash", "")
            isa = row.get("isa", "")
            width = int(_fnum(row.get("width")) or 1)
            contract = row.get("contract", "")
            graph = row.get("graph", "")
            warm_us = _fnum(row.get("compile_warm_us"))
            cold_us = _fnum(row.get("compile_cold_us"))
            unit_us = _fnum(row.get("compile_unit_us"))

            if tier == "HashKeys" and n_keys == 31016:
                hk_key = (isa or f"x{width}", hname)
                cur = best_hk.get(hk_key)
                if cur is None or ns < cur["ns"]:
                    best_hk[hk_key] = {
                        "ns": ns,
                        "gkeys_s": _fnum(row.get("gkeys_per_s")) or (1.0 / ns),
                        "width": width,
                        "graph": graph,
                    }
                continue

            # Lookup tiers
            if n_keys == 31016 and contract in (
                "sorted_indices",
                "sorted_xor",
                "pilot_indices",
            ):
                cur_t = best_by_tier.get(tier)
                if cur_t is None or ns < cur_t["ns"]:
                    best_by_tier[tier] = {
                        "ns": ns,
                        "gkeys_s": _fnum(row.get("gkeys_per_s")) or (1.0 / ns),
                        "hash": hname,
                        "isa": isa,
                        "width": width,
                        "graph": graph,
                        "compile_warm_us": warm_us,
                        "compile_cold_us": cold_us,
                        "compile_unit_us": unit_us,
                    }

                if tier in (
                    "RawDog_Scalar_API",
                    "RawDog_Emitted_Scalar_Batch",
                    "RawDog_SIMD",
                    "AOT_CPP_Native_Scalar",
                ):
                    wkey = (tier, width, isa)
                    cur_w = best_by_width.get(wkey)
                    if cur_w is None or ns < cur_w["ns"]:
                        best_by_width[wkey] = {
                            "ns": ns,
                            "hash": hname,
                            "graph": graph,
                        }

            # Scale ladder across N
            if n_keys in (31016, 100000, 1000000, 10000000) and contract in (
                "sorted_indices",
                "sorted_xor",
                "pilot_indices",
            ):
                mode_group = (
                    "CompactPilot"
                    if graph == "CompactPilot" or tier.startswith("CompactPilot")
                    else (
                        "Chm01 RawDog JIT"
                        if tier.startswith("RawDog")
                        else (
                            "Chm01 AOT Native"
                            if tier.startswith("AOT_CPP_Native")
                            else ""
                        )
                    )
                )
                if mode_group:
                    skey = (n_keys, mode_group)
                    cur_s = best_by_scale.get(skey)
                    if cur_s is None or ns < cur_s["ns"]:
                        best_by_scale[skey] = {
                            "ns": ns,
                            "tier": tier,
                            "hash": hname,
                            "isa": isa,
                        }

        # Emit tier summary row for this platform
        if best_by_tier:
            rd_scalar_cands = [
                v
                for v in (
                    best_by_tier.get("RawDog_Emitted_Scalar_Batch", {}).get("ns"),
                    best_by_tier.get("RawDog_Scalar_API", {}).get("ns"),
                )
                if v is not None
            ]
            pilot_cands = [
                v
                for v in (
                    best_by_tier.get("CompactPilot_RawDog", {}).get("ns"),
                    best_by_tier.get("CompactPilot_C_Prefetch", {}).get("ns"),
                    _fnum(entry.get("pilot_31k_ns")),
                )
                if v is not None
            ]
            tier_entry: dict[str, Any] = {
                "platform_slug": slug,
                "hw_id": slug,
                "platform_label": plat_label,
                "cpu_model": cpu_model,
                "release_year": prof.get("release_year"),
                "msrp_usd": prof.get("msrp_usd"),
                "msrp_label": prof.get("msrp_label") or "\u2014",
                "os": os_name,
                "arch": arch,
                "family": family,
                "aot_native_scalar_ns": _round_or_none(
                    best_by_tier.get("AOT_CPP_Native_Scalar", {}).get("ns"), 3
                ),
                "aot_native_batch_ns": _round_or_none(
                    best_by_tier.get("AOT_CPP_Native_Batch", {}).get("ns"), 3
                ),
                "aot_c_shared_ns": _round_or_none(
                    best_by_tier.get("AOT_C_Shared", {}).get("ns"), 3
                ),
                "rawdog_scalar_ns": (
                    _round_or_none(min(rd_scalar_cands), 3) if rd_scalar_cands else None
                ),
                "rawdog_simd_ns": _round_or_none(
                    best_by_tier.get("RawDog_SIMD", {}).get("ns"), 3
                ),
                "rawdog_warm_us": _round_or_none(
                    best_by_tier.get("RawDog_SIMD", {}).get("compile_warm_us")
                    or _fnum(entry.get("jit_warm_us")),
                    1,
                ),
                "llvm_batch_ns": _round_or_none(
                    best_by_tier.get("LLVM_MCJIT_Batch", {}).get("ns"), 3
                ),
                "llvm_warm_us": _round_or_none(
                    best_by_tier.get("LLVM_MCJIT_Batch", {}).get("compile_warm_us"), 1
                ),
                "c_portable_ns": _round_or_none(
                    best_by_tier.get("C_Portable_Scalar", {}).get("ns"), 3
                ),
                "pilot_31k_ns": (
                    _round_or_none(min(pilot_cands), 3) if pilot_cands else None
                ),
            }
            tier_rows.append(tier_entry)

            # Compile time vs lookup time Pareto points (top representative platforms)
            for tier_name, family_label in (
                ("RawDog_SIMD", "RawDog JIT"),
                ("RawDog_Emitted_Scalar_Batch", "RawDog Scalar"),
                ("LLVM_MCJIT_Batch", "LLVM MCJIT"),
                ("AOT_CPP_Native_Scalar", "AOT C++17 (cc)"),
                ("AOT_C_Shared", "AOT C11 DSO (cc)"),
            ):
                info = best_by_tier.get(tier_name)
                if not info:
                    continue
                comp_us = (
                    info.get("compile_warm_us")
                    or info.get("compile_cold_us")
                    or info.get("compile_unit_us")
                )
                if comp_us and comp_us > 0:
                    compile_points.append(
                        {
                            "hw_id": slug,
                            "platform_label": plat_label,
                            "cpu_model": cpu_model,
                            "family": family,
                            "tier": tier_name,
                            "engine": family_label,
                            "compile_us": round(float(comp_us), 1),
                            "ns_per_key": round(float(info["ns"]), 3),
                            "hash": info["hash"],
                            "isa": info["isa"],
                        }
                    )

        # Emit scale ladder rows
        for (n_keys, mode_group), sinfo in sorted(best_by_scale.items()):
            scale_rows.append(
                {
                    "hw_id": slug,
                    "platform_label": plat_label,
                    "cpu_model": cpu_model,
                    "family": family,
                    "n_keys": n_keys,
                    "mode": mode_group,
                    "ns_per_key": round(float(sinfo["ns"]), 3),
                    "tier": sinfo["tier"],
                    "hash": sinfo["hash"],
                    "isa": sinfo["isa"],
                }
            )

        # Emit SIMD width summary per platform
        if best_by_width:
            w_scalar_cands = [
                v
                for v in (
                    best_by_width.get(("RawDog_Emitted_Scalar_Batch", 1, "scalar")),
                    best_by_width.get(("RawDog_Scalar_API", 1, "scalar")),
                )
                if v is not None
            ]
            w_scalar = (
                min(w_scalar_cands, key=lambda d: float(d["ns"]))
                if w_scalar_cands
                else None
            )
            w_aot = best_by_width.get(("AOT_CPP_Native_Scalar", 1, "native"))
            # Best RawDog_SIMD per width 4, 8, 16
            w_by_num: dict[int, dict[str, Any]] = {}
            for (t_name, w_num, isa_name), winfo in best_by_width.items():
                if t_name != "RawDog_SIMD":
                    continue
                cur = w_by_num.get(w_num)
                if cur is None or winfo["ns"] < cur["ns"]:
                    w_by_num[w_num] = {
                        "ns": winfo["ns"],
                        "isa": isa_name,
                        "hash": winfo["hash"],
                    }
            simd_width_rows.append(
                {
                    "hw_id": slug,
                    "platform_label": plat_label,
                    "cpu_model": cpu_model,
                    "release_year": prof.get("release_year"),
                    "msrp_usd": prof.get("msrp_usd"),
                    "msrp_label": prof.get("msrp_label") or "\u2014",
                    "os": os_name,
                    "arch": arch,
                    "family": family,
                    "aot_scalar_ns": _round_or_none(w_aot["ns"], 3) if w_aot else None,
                    "rawdog_x1_ns": (
                        _round_or_none(w_scalar["ns"], 3) if w_scalar else None
                    ),
                    "rawdog_x4_ns": (
                        _round_or_none(w_by_num[4]["ns"], 3) if 4 in w_by_num else None
                    ),
                    "rawdog_x4_isa": w_by_num[4]["isa"] if 4 in w_by_num else "",
                    "rawdog_x8_ns": (
                        _round_or_none(w_by_num[8]["ns"], 3) if 8 in w_by_num else None
                    ),
                    "rawdog_x8_isa": w_by_num[8]["isa"] if 8 in w_by_num else "",
                    "rawdog_x16_ns": (
                        _round_or_none(w_by_num[16]["ns"], 3)
                        if 16 in w_by_num
                        else None
                    ),
                    "rawdog_x16_isa": w_by_num[16]["isa"] if 16 in w_by_num else "",
                }
            )

        # Emit HashKeys summary per platform
        if best_hk:
            hk_by_isa: dict[str, dict[str, float]] = defaultdict(dict)
            hk_raw_by_isa: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
            for (isa_name, hname), hinfo in best_hk.items():
                hk_by_isa[isa_name][hname] = round(float(hinfo["ns"]), 4)
                hk_raw_by_isa[isa_name][hname] = hinfo
            # Pick best scalar and best vector ISA for the table using unrounded ns
            scalar_best_raw = min(
                (
                    float(info["ns"])
                    for info in hk_raw_by_isa.get("Scalar", {}).values()
                ),
                default=None,
            )
            best_vec_isa = ""
            best_vec_ns_raw: float | None = None
            best_vec_gkeys_raw: float | None = None
            best_vec_hash = ""
            for isa_name, raw_map in hk_raw_by_isa.items():
                if isa_name.lower() == "scalar":
                    continue
                for hname, raw_info in raw_map.items():
                    val_raw = float(raw_info["ns"])
                    if best_vec_ns_raw is None or val_raw < best_vec_ns_raw:
                        best_vec_ns_raw = val_raw
                        best_vec_gkeys_raw = float(
                            raw_info.get("gkeys_s") or (1.0 / val_raw)
                        )
                        best_vec_isa = isa_name
                        best_vec_hash = hname
            if best_vec_ns_raw is not None and best_vec_gkeys_raw is not None:
                speedup = (
                    round(scalar_best_raw / best_vec_ns_raw, 2)
                    if scalar_best_raw and best_vec_ns_raw > 0
                    else None
                )
                hashkeys_rows.append(
                    {
                        "hw_id": slug,
                        "platform_label": plat_label,
                        "cpu_model": cpu_model,
                        "release_year": prof.get("release_year"),
                        "msrp_usd": prof.get("msrp_usd"),
                        "msrp_label": prof.get("msrp_label") or "\u2014",
                        "os": os_name,
                        "arch": arch,
                        "family": family,
                        "best_isa": best_vec_isa,
                        "best_hash": best_vec_hash,
                        "best_ns": round(best_vec_ns_raw, 4),
                        "best_gkeys_s": round(best_vec_gkeys_raw, 2),
                        "scalar_ns": (
                            round(scalar_best_raw, 4) if scalar_best_raw else None
                        ),
                        "simd_speedup_x": speedup,
                        "per_hash_best_isa_ns": {
                            h: hk_by_isa.get(best_vec_isa, {}).get(h)
                            for h in CURATED_HASHES
                        },
                    }
                )

    hashkeys_rows.sort(key=lambda r: r["best_ns"])
    simd_width_rows.sort(
        key=lambda r: min(
            v
            for v in (
                r["rawdog_x16_ns"],
                r["rawdog_x8_ns"],
                r["rawdog_x4_ns"],
                r["aot_scalar_ns"],
                999.0,
            )
            if v is not None
        )
    )

    scalar_jit = {
        "tiers": tier_rows,
        "scale_ladder": scale_rows,
        "compile_pareto": compile_points,
    }
    simd_vector = {
        "width_scaling": simd_width_rows,
        "hashkeys": hashkeys_rows,
    }
    return enriched_lb, scalar_jit, simd_vector, hw_meta_by_slug


def _extract_solving_and_gpu(
    paper1_payloads: dict[str, Any],
    paper2_specs: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build structured Solving and GPU sections from Paper 1 & Paper 2 companions."""
    # --- Solving: CompactPilot CPU thread scaling ---
    cp_scaling_raw = paper1_payloads.get("scaling", {})
    cp_scaling_rows: list[dict[str, Any]] = []
    for row in cp_scaling_raw.get("rows", []):
        cp_scaling_rows.append(
            {
                "cpu": row.get("cpu", ""),
                "keys": int(row.get("keys", 0)),
                "threads": int(row.get("threads_requested", 1)),
                "shards": int(row.get("shards", 1)),
                "solve_ms": _round_or_none(_fnum(row.get("solve_ms")), 2),
                "mkeys_per_s": _round_or_none(_fnum(row.get("mkeys_per_s")), 2),
                "speedup_vs_1t_x": _round_or_none(_fnum(row.get("speedup_vs_1t_x")), 2),
            }
        )

    # --- Solving: GraphImpl2 vs GraphImpl3 ---
    solver_raw = paper1_payloads.get("solver", {})
    graph_impl_rows: list[dict[str, Any]] = []
    for row in solver_raw.get("rows", []):
        graph_impl_rows.append(
            {
                "n_keys": int(row.get("n", 0)),
                "threads": int(row.get("threads", 1)),
                "graph_impl": int(_fnum(row.get("graph_impl")) or 0),
                "build_ms": _round_or_none(_fnum(row.get("build_ms")), 3),
                "solve_ms": _round_or_none(_fnum(row.get("solve_ms")), 3),
                "cycles_m": _round_or_none((_fnum(row.get("cycles")) or 0.0) / 1e6, 2),
                "instructions_m": _round_or_none(
                    (_fnum(row.get("instructions")) or 0.0) / 1e6, 2
                ),
                "l1d_misses_m": _round_or_none(
                    (_fnum(row.get("L1-dcache-load-misses")) or 0.0) / 1e6, 2
                ),
                "l2_misses_m": _round_or_none(
                    (_fnum(row.get("l2_cache_req_stat.ls_rd_blk_c")) or 0.0) / 1e6, 2
                ),
            }
        )

    # --- Solving: Random seed determinism (20 seeds, 0 retries) ---
    seeds_raw = paper1_payloads.get("seeds", {})
    seed_rows = [
        {
            "seed": str(r.get("seed", "")),
            "build_ms": _round_or_none(_fnum(r.get("build_ms")), 2),
            "max_chain": int(_fnum(r.get("max_chain")) or 0),
            "max_part_evictions": int(_fnum(r.get("max_part_evictions")) or 0),
        }
        for r in seeds_raw.get("rows", [])
    ]

    # --- Paper 2 GPU extracts ---
    b300_multigpu: list[dict[str, Any]] = []
    gb300_join_points: list[dict[str, Any]] = []
    rtx5080_backends: list[dict[str, Any]] = []
    rtx5080_checked: list[dict[str, Any]] = []
    rtx5080_kstar: list[dict[str, Any]] = []
    driver_latency: list[dict[str, Any]] = []

    for item in paper2_specs:
        title = item["title"]
        spec = item["spec"]
        traces = spec.get("data", [])

        if (
            len(traces) >= 4
            and traces[0].get("name") == "Warm search"
            and traces[0].get("x") == [1, 2, 4, 8]
        ):
            warm_search = traces[0].get("y", [])
            warm_create = traces[1].get("y", [])
            cold_wall = traces[2].get("y", [])
            gpus = traces[0].get("x", [])
            base = float(warm_search[0]) if warm_search else 1.0
            for idx, g in enumerate(gpus):
                ws = float(warm_search[idx])
                wc = float(warm_create[idx])
                cw = float(cold_wall[idx])
                b300_multigpu.append(
                    {
                        "gpus": int(g),
                        "warm_search_s": round(ws, 3),
                        "warm_creation_s": round(wc, 3),
                        "cold_wall_s": round(cw, 3),
                        "warm_speedup_x": round(base / ws, 2) if ws > 0 else 1.0,
                    }
                )

        elif "GB300" in title and "Join throughput" in title:
            for tr in traces[:3]:
                series = str(tr.get("name") or "")
                xs = tr.get("x", []) or []
                ys = tr.get("y", []) or []
                texts = tr.get("text", []) or []
                for idx, (mb, gp) in enumerate(zip(xs, ys, strict=False)):
                    lbl = (
                        str(texts[idx]) if idx < len(texts) else f"{series} #{idx + 1}"
                    )
                    gb300_join_points.append(
                        {
                            "series": series,
                            "label": lbl,
                            "footprint_mb": round(float(mb), 1),
                            "gprobes_s": round(float(gp), 2),
                        }
                    )

        elif "AOT, RawDog PTX and NVRTC" in title:
            for tr in traces[:4]:
                name = tr.get("name")
                if not name:
                    continue
                xs = tr.get("x", []) or []
                ys = tr.get("y", []) or []
                if xs and ys:
                    rtx5080_backends.append(
                        {
                            "backend": str(name),
                            "prep_ms": round(float(xs[0]), 3),
                            "gprobes_s": round(float(ys[0]), 2),
                        }
                    )

        elif "RTX 5080" in title and "Checked lookup" in title:
            for tr in traces[1:5]:
                name = str(tr.get("name") or "")
                xs = tr.get("x", []) or []
                ys = tr.get("y", []) or []
                texts = tr.get("text", []) or []
                for idx, (prep, gp) in enumerate(zip(xs, ys, strict=False)):
                    lbl = str(texts[idx]) if idx < len(texts) else name
                    rtx5080_checked.append(
                        {
                            "system": name,
                            "variant": lbl,
                            "setup_ms": round(float(prep), 2),
                            "gprobes_s": round(float(gp), 2),
                        }
                    )

        elif "Projected cost of repeated payload lookup" in title:
            # First 5 traces: Packed Pilot, Direct array, All maps, 2x cap, 1x cap
            sample_ks = {0, 1, 5, 10, 20, 35, 50, 75, 100, 125, 150, 180, 200}
            for tr in traces[:5]:
                name = str(tr.get("name") or "")
                xs = tr.get("x", []) or []
                ys = tr.get("y", []) or []
                if not name or not xs:
                    continue
                pts = []
                for k_val, ms_val in zip(xs, ys, strict=False):
                    k_int = round(float(k_val))
                    if k_int in sample_ks:
                        pts.append({"k": k_int, "ms": round(float(ms_val), 3)})
                if not pts:
                    step = max(1, len(xs) // 12)
                    pts = [
                        {"k": round(float(xs[i])), "ms": round(float(ys[i]), 3)}
                        for i in range(0, len(xs), step)
                    ]
                rtx5080_kstar.append({"series": name, "points": pts})

        elif "Driver latency across devices" in title:
            # First 3 visible traces: Cold PTX, Repeat PTX, Preassembled cubin
            by_dev: dict[str, dict[str, Any]] = {}
            for tr in traces[:3]:
                stage = str(tr.get("name") or "")
                xs = tr.get("x", []) or []
                ys = tr.get("y", []) or []
                key = (
                    "cold_ptx_ms"
                    if "Cold" in stage
                    else ("repeat_ptx_ms" if "Repeat" in stage else "cubin_ms")
                )
                for dev, ms in zip(ys, xs, strict=False):
                    if "GB10" in dev:
                        dev = "GB10"
                    by_dev.setdefault(str(dev), {"device": str(dev)})[key] = round(
                        float(ms), 3
                    )
            driver_latency = list(by_dev.values())

    solving = {
        "compact_pilot_cpu_scaling": cp_scaling_rows,
        "graph_impl_comparison": graph_impl_rows,
        "b300_multigpu_chm02": b300_multigpu,
        "seed_determinism": {
            "retries": int(seeds_raw.get("retries", 0)),
            "rows": seed_rows,
        },
    }
    gpu = {
        "gb300_join_vs_cuco": gb300_join_points,
        "rtx5080_backends": rtx5080_backends,
        "rtx5080_checked": rtx5080_checked,
        "rtx5080_kstar_curves": rtx5080_kstar,
        "driver_latency": driver_latency,
    }
    return solving, gpu


def _build_use_cases() -> list[dict[str, Any]]:
    """Curated, source-cited competitor matchups for PerfectHash examples/ workloads."""
    return [
        {
            "id": "sqlite-dimension-join",
            "domain": "Databases",
            "workload": "SQLite Embedded Dimension Join",
            "example_dir": "examples/sqlite-online-jit",
            "guide_href": "../examples/databases/",
            "advisor_preset": "sqlite-dimension-join",
            "ph_mode": "Online RawDog JIT (Chm01 x1..x16)",
            "competitor": "SQLite B-Tree Join & Index Scan",
            "verdict": "perfecthash-wins",
            "verdict_label": "PerfectHash Wins",
            "headline": "3.14x faster sparse joins; < 60 us JIT compile",
            "ph_metric": "3.14x faster vs. B-tree; 18-58 us JIT",
            "competitor_metric": "Baseline O(log N) B-tree pointer chasing",
            "breakeven_note": (
                "Zero external compiler; wins whenever dimension table is queried "
                "across repeated probes or batch joins."
            ),
            "caveat": (
                "If dimension keys are dense contiguous integers [min, max], a direct "
                "array (DuckDB perfect_ht_threshold style) beats hashing."
            ),
        },
        {
            "id": "gpu-columnar-join",
            "domain": "Databases & GPU",
            "workload": "GPU Columnar Dimension Join & Dictionary Remap (24M-250M)",
            "example_dir": "examples/cpp-cuda-device-view-join-remap",
            "guide_href": "../examples/databases/",
            "advisor_preset": "gpu-columnar-join",
            "ph_mode": "Device CompactPilot (~2.67 bpk, SMEM / Persist L2)",
            "competitor": "NVIDIA cuco::static_map & Dynamic Linear Probing",
            "verdict": "crossover",
            "verdict_label": "Crossover (K* >= 24-800)",
            "headline": (
                "1.54x-1.88x faster probes & 46.3 vs 30.1 Gprobes/s on GB300; cuco "
                "wins one-shot/dynamic"
            ),
            "ph_metric": (
                "46.28 Gprobes/s @ 392 MB (GB300); 99.9 Gprobes/s checked (RTX 5080); "
                "1.49x faster on 250M Engram (-1.5 GB HBM)"
            ),
            "competitor_metric": (
                "cuco: 30.09 Gprobes/s @ 960 MB (drops to 2.30 Gprobes/s @ 427 MB); "
                "10x-100x faster one-shot insert"
            ),
            "breakeven_note": (
                "On dynamic runtime-built tables, CompactPilot beats cuco once probe "
                "passes K >= K* (~24-800 passes) or when index compression unlocks "
                "SMEM/L2 residency."
            ),
            "caveat": (
                "Use cuco::static_map, BGHT, or WarpSpeed for one-shot joins (K=1), "
                "streaming inserts, or duplicate multi-maps."
            ),
        },
        {
            "id": "parquet-persistent-mmap",
            "domain": "Databases & Storage",
            "workload": "Persistent Columnar Sidecars (Parquet / Arrow mmap)",
            "example_dir": "examples/persistent-columnar-and-elf",
            "guide_href": "../examples/hpc-systems/",
            "advisor_preset": "persistent-columnar",
            "ph_mode": (
                "Serialized CompactPilot + OrderedKeys (mmap, T_build_reader = 0)"
            ),
            "competitor": "Runtime-built Hash Map / cuco per Query",
            "verdict": "perfecthash-wins",
            "verdict_label": "PerfectHash Wins (K = 1)",
            "headline": (
                "4.02x faster one-shot warm CPU lookup (9.99 vs 40.15 ms @ 1M); wins "
                "9/10 one-shot GPU streams"
            ),
            "ph_metric": "9.99 ms total (zero reader build, zero heap alloc)",
            "competitor_metric": "40.15 ms (must rebuild hash table on reader open)",
            "breakeven_note": (
                "Writers pay build cost once at compaction time; every reader mmaps "
                "the immutable sidecar with K* = 1."
            ),
            "caveat": (
                "Only applies to immutable segments (Parquet row groups, SSTables, "
                "cooked assets); mutable tables need dynamic indexes."
            ),
        },
        {
            "id": "llm-smem-serving",
            "domain": "AI & LLM",
            "workload": (
                "LLM Serving Block Tables, Prefix Cache & Draft Trees (GPU SMEM)"
            ),
            "example_dir": "examples/llm-inference-kernels",
            "guide_href": "../examples/ai-llm/",
            "advisor_preset": "llm-smem-routing",
            "ph_mode": "CompactPilot staging::table / staging::pilots (~2.67 bpk)",
            "competitor": "HBM Global cuco::static_map / Open Addressing",
            "verdict": "perfecthash-wins",
            "verdict_label": "PerfectHash Wins",
            "headline": (
                "32K-400K 64-bit entries pack into per-block CUDA SMEM (~11-135 KiB)"
            ),
            "ph_metric": "~2.67 bpk index eliminates uncoalesced HBM probe traffic",
            "competitor_metric": (
                "64-128+ bpk spills to HBM and suffers warp divergence on collisions"
            ),
            "breakeven_note": (
                "Ideal when active routing dictionary updates per batch/epoch and is "
                "probed millions of times across decoding steps."
            ),
            "caveat": (
                "If KV-cache block IDs mutate every single token step, use a dynamic "
                "GPU map or paged direct array."
            ),
        },
        {
            "id": "static-prefix-and-phone",
            "domain": "Strings & AI",
            "workload": (
                "Static Byte Strings & Flat Prefix Tables (250K prefixes, Phone "
                "Prefixes)"
            ),
            "example_dir": "examples/string-prefix-perfecthash",
            "guide_href": "../examples/ai-llm/",
            "advisor_preset": "string-prefix-table",
            "ph_mode": "PhString / PhPrefix (16 KiB PrefixRoots bitmap + shared Chm01)",
            "competitor": "Rust ZeroTrie & C++ libphonenumber std::map",
            "verdict": "perfecthash-wins",
            "verdict_label": "PerfectHash Wins",
            "headline": (
                "2.78x-3.20x faster than ZeroTrie (95% miss); 3.0x-3.4x faster than "
                "libphonenumber"
            ),
            "ph_metric": (
                "38.2 ns (Zen 4) / 31.7 ns (GB10) vs ZeroTrie; 2.02x-3.06x extra with "
                "AES"
            ),
            "competitor_metric": (
                "ZeroTrie: 106.1 ns (Zen 4) / 101.4 ns (GB10); libphonenumber: "
                "pointer-chasing red-black tree"
            ),
            "breakeven_note": (
                "16 KiB length/byte-pair bitmask rejects >50% of misses before "
                "touching the shared Chm01 table."
            ),
            "caveat": (
                "ZeroTrie uses far less RAM for deeply shared string prefixes; for "
                "full BPE tokenization pipelines see below."
            ),
        },
        {
            "id": "bpe-tokenizer-end-to-end",
            "domain": "AI & LLM",
            "workload": "End-to-End BPE Tokenization (cl100k_base / o200k_base)",
            "example_dir": "examples/llm-tokenizer-perfecthash",
            "guide_href": "../examples/ai-llm/",
            "advisor_preset": "llm-tokenizer",
            "ph_mode": "PhPrefixLongest + Chm01 (exact tiktoken parity)",
            "competitor": "Rust tiktoken (regex pre-split + BPE merge engine)",
            "verdict": "competitor-wins",
            "verdict_label": "Competitor Wins (End-to-End)",
            "headline": (
                "Matches tiktoken token-for-token, but regex pre-splitting + pair "
                "merges dominate wall time"
            ),
            "ph_metric": (
                "Fastest rank lookup & SMEM GPU BPE rank probe (1.54x-1.88x vs cuco)"
            ),
            "competitor_metric": (
                "Multi-threaded Rust tiktoken stays faster for full CPU text-to-token "
                "encoding"
            ),
            "breakeven_note": (
                "Use PerfectHash inside GPU kernels or hot rank-lookup stages, not "
                "expecting dictionary swaps alone to outrun regex+merge."
            ),
            "caveat": (
                "Candid boundary: dictionary lookup is only one fraction of "
                "end-to-end CPU BPE tokenization."
            ),
        },
        {
            "id": "ipv6-exact-host-vs-cidr-lpm",
            "domain": "Networking",
            "workload": (
                "IPv6 /128 Exact Host Tables vs. Hierarchical CIDR Longest-Prefix Match"
            ),
            "example_dir": "examples/networking-ipv6-xdp",
            "guide_href": "../examples/net-hft/",
            "advisor_preset": "ipv6-xdp-exact",
            "ph_mode": "PhDownsizeKeys128 + CompactPilot / eBPF XDP RCU Snapshot",
            "competitor": (
                "absl::flat_hash_map + XXH3 (exact) & 8-4-4 Multibit Trie (CIDR LPM)"
            ),
            "verdict": "crossover",
            "verdict_label": "Wins /128 Exact · Loses CIDR LPM",
            "headline": (
                "1.42x faster & 2.06x smaller on 5M /128 exact hits; 8-4-4 Trie beats "
                "PhPrefix 6.6x on CIDR LPM"
            ),
            "ph_metric": (
                "54.4 Mq/s & 101.7 MB (5M /128 hits); 5.94 Mq/s on hierarchical LPM"
            ),
            "competitor_metric": (
                "absl+XXH3: 38.3 Mq/s & 209.7 MB (exact), wins 2.03x on 100%-miss "
                "104-bit flows; 8-4-4 Trie: 39.3 Mq/s on CIDR LPM"
            ),
            "breakeven_note": (
                "Exact /128 host/5-tuple XDP tables win on hit rate & footprint; "
                "hierarchical CIDR prefix nesting belongs in DIR-24-8 / multibit "
                "tries."
            ),
            "caveat": (
                "Do NOT use PerfectHash for hierarchical IPv4/IPv6 CIDR "
                "longest-prefix match or 100%-miss flow caches."
            ),
        },
        {
            "id": "hft-ticker-and-fpga-rtl",
            "domain": "Networking & HFT",
            "workload": "HFT Options/Equity Ticker Routing & Synthesizable FPGA RTL",
            "example_dir": "examples/hft-ticker-routing",
            "guide_href": "../examples/net-hft/",
            "advisor_preset": "hft-ticker-routing",
            "ph_mode": "RawDog Checked 64-bit Lookup & 2-Bank SystemVerilog router.sv",
            "competitor": "Robin Hood Open-Addressed Hash Map / CAM",
            "verdict": "perfecthash-wins",
            "verdict_label": "PerfectHash Wins",
            "headline": (
                "4.1x smaller HFT options book (23.4 vs 96.0 MiB); deterministic II=1 "
                "60+ MHz FPGA LUT6/BRAM"
            ),
            "ph_metric": (
                "Single-digit ns deterministic CPU lookup; 23.4 MiB; II=1 hardware "
                "pipeline"
            ),
            "competitor_metric": (
                "Robin Hood: 96.0 MiB + variable probe-length tail jitter"
            ),
            "breakeven_note": (
                "Symbol universe is fixed at market open (or rebuilt per epoch), "
                "eliminating worst-case probe tail latency."
            ),
            "caveat": (
                "Intraday symbol additions require epoch swap (double-buffered table "
                "pointer) rather than in-place insert."
            ),
        },
        {
            "id": "game-engine-128bit-guids",
            "domain": "HPC & Games",
            "workload": "Game Engine Cook-Time 128-Bit Asset GUIDs & ECS Archetypes",
            "example_dir": "examples/game-engine-lookups",
            "guide_href": "../examples/hpc-systems/",
            "advisor_preset": "game-asset-guids",
            "ph_mode": "Offline PhDownsizeKeys128 + RawDog Online JIT",
            "competitor": "absl::flat_hash_map / Runtime Load-Time Hash Table",
            "verdict": "perfecthash-wins",
            "verdict_label": "PerfectHash Wins",
            "headline": (
                "15.3 vs 25.0 ns ECS transitions; zero load-time rehash stalls on "
                "cooked 128-bit GUIDs"
            ),
            "ph_metric": "15.3 ns ECS transition; O(1) zero-alloc scene streaming",
            "competitor_metric": (
                "absl::flat_hash_map: 25.0 ns + load-time table construction & "
                "rehashing"
            ),
            "breakeven_note": (
                "Build/cook pipeline pays graph solving once; shipped binary loads "
                "immutable GUID tables directly."
            ),
            "caveat": (
                "Dynamic runtime-spawned entity maps that insert/delete every frame "
                "should stay in SwissTable / sparse sets."
            ),
        },
        {
            "id": "hpc-sparse-fem-vs-kmers-voxels",
            "domain": "HPC & Genomics",
            "workload": (
                "10M+ Sparse FEM Assembly vs. Biological de Bruijn k-mers & 3D Voxels"
            ),
            "example_dir": "examples/hpc-sparse-and-kmer",
            "guide_href": "../examples/hpc-systems/",
            "advisor_preset": "hpc-sparse-assembly",
            "ph_mode": (
                "CompactPilot D32 Prefetch Batch (~2.67 bpk index + 64-bit OrderedKeys)"
            ),
            "competitor": (
                "absl::flat_hash_map (FEM) · SSHash/Fulgor (k-mers) · Morton/Octrees "
                "(3D Voxels)"
            ),
            "verdict": "crossover",
            "verdict_label": "Wins FEM · Loses k-mers & Voxels",
            "headline": (
                "3.2 MiB L3-resident index for 10M FEM coords; SSHash (6-10 bpk) & "
                "Spatial Trees win domain-structured data"
            ),
            "ph_metric": (
                "CompactPilot D32: ~3.2 MiB index, ~66.7 bpk checked arbitrary 64-bit "
                "keys"
            ),
            "competitor_metric": (
                "SSHash/Fulgor: 6-10 bpk by exploiting (k-1)-mer overlap; "
                "Octree/Brick grids preserve 3D warp coalescing"
            ),
            "breakeven_note": (
                "Use CompactPilot for arbitrary sparse 64-bit (row, col) assembly "
                "where keys lack sequence/spatial overlap."
            ),
            "caveat": (
                "Candid boundary: NEVER use hashing for 3D ray-marching voxels "
                "(destroys spatial locality) or overlapping genomics k-mers (use "
                "SSHash/Fulgor)."
            ),
        },
        {
            "id": "elf-dlsym-cold-vs-resident",
            "domain": "Systems & Linkers",
            "workload": (
                "ELF Symbol Lookup (.ph.hash): Resident Late-Scope vs. Cold Process "
                "Startup"
            ),
            "example_dir": "examples/persistent-columnar-and-elf",
            "guide_href": "../examples/hpc-systems/",
            "advisor_preset": "elf-symbol-table",
            "ph_mode": ".ph.hash (PhString static perfect hash section)",
            "competitor": "Standard ELF .gnu.hash (Bloom filter + chain)",
            "verdict": "crossover",
            "verdict_label": "Wins Resident · Loses Cold Startup",
            "headline": (
                "1.36x faster resident 150-DSO C++ lookup (434 vs 590 ns); .gnu.hash "
                "wins 8/8 cold execve"
            ),
            "ph_metric": "434 ns resident late-scope lookup across 150 DSOs",
            "competitor_metric": (
                ".gnu.hash: 590 ns resident, but wins 8/8 cold ld.so startup (2 mem "
                "ops vs 4-6)"
            ),
            "breakeven_note": (
                "Beats .gnu.hash for long-lived resident plugin/DSO symbol tables "
                "with heavy dlsym/late-binding traffic."
            ),
            "caveat": (
                "Candid boundary: standard .gnu.hash stays strictly better for cold "
                "single-pass process startup relocations."
            ),
        },
        {
            "id": "windows-unwind-and-unreal-dlls",
            "domain": "Systems & Profiling",
            "workload": "Windows .pdata unwind lookup across 600 DLLs",
            "example_dir": "examples/windows-unreal-dll-study",
            "guide_href": (
                "https://github.com/tpn/perfecthash/blob/"
                "4f8e0bb5240ec0c63aa875c32d2ff7d7815cdd4d/"
                "examples/windows-unreal-dll-study/RESULTS.md#containing-unwind-ranges"
            ),
            "advisor_preset": None,
            "ph_mode": "CompactPilot + RawDog",
            "competitor": "RtlLookupFunctionEntry",
            "verdict": "perfecthash-wins",
            "verdict_label": "PerfectHash Wins",
            "headline": (
                "Across four Windows CPUs, scalar lookup was 7.9x to 25.4x faster "
                "for indexed returns and 3.2x to 8.8x faster for interior PCs"
            ),
            "ph_metric": (
                "On the 7975WX, shuffled returns took 8.73 ns and interior PCs "
                "took 18.02 ns with a 256-byte block index and AVX2."
            ),
            "competitor_metric": (
                "On the same CPU, native lookup with NULL history took 221.77 ns "
                "and 157.80 ns respectively, including ordinal conversion."
            ),
            "breakeven_note": (
                "Use an exact table for known return sites and a block index "
                "for arbitrary samples."
            ),
            "caveat": (
                "The test uses 76,800 fixture records and excludes setup and "
                "stack walking. Probing returns first added 9.97 ns per interior "
                "PC on the 7975WX."
            ),
        },
        {
            "id": "ph-scope",
            "domain": "Systems & Profiling",
            "workload": "Windows live hook counters in ph scope studio",
            "example_dir": "python/perfecthash/scope",
            "guide_href": "../api/c-telemetry/",
            "advisor_preset": None,
            "ph_mode": "TEB-striped per-thread counters",
            "competitor": "Shared Interlocked counters",
            "verdict": "crossover",
            "verdict_label": "Crossover",
            "headline": "Striped counters pull ahead under contention",
            "ph_metric": "84.22M calls/s at 1 thread and 303.53M at 8 threads",
            "competitor_metric": "88.52M calls/s at 1 thread and 55.25M at 8 threads",
            "breakeven_note": (
                "The shared counter led at one thread. Stripes led at eight."
            ),
            "caveat": (
                "Threadripper PRO 7975WX, Windows 11 x64, free-threaded CPython"
                " 3.14.7t. Uninstrumented calls reached 3,721.31M/s at eight threads."
            ),
        },
        {
            "id": "mutable-and-low-reuse-maps",
            "domain": "General Systems",
            "workload": (
                "Mutable Key Sets, Streaming Inserts & Low-Reuse Tables (K < K*)"
            ),
            "example_dir": "docs/guide/user-guide/when-to-use/index.qmd",
            "guide_href": "../user-guide/when-to-use/#sec-when-not-to-use",
            "advisor_preset": "",
            "ph_mode": (
                "Static CHM / CompactPilot (requires full rebuild on key change)"
            ),
            "competitor": (
                "SwissTable (absl::flat_hash_map / boost::unordered_flat_map)"
            ),
            "verdict": "competitor-wins",
            "verdict_label": "Competitor Wins",
            "headline": (
                "SwissTable wins all mutable workloads, 100%-miss short queries, and "
                "K < K* tables"
            ),
            "ph_metric": (
                "O(N) full re-solve on insert/delete; 10x-500x higher upfront build "
                "cost"
            ),
            "competitor_metric": (
                "O(1) amortized insert/delete; 1-byte H2 SIMD tag rejects misses in 1 "
                "cache line"
            ),
            "breakeven_note": (
                "Only switch to PerfectHash when the key set is immutable (or "
                "epoch-batched) and queried many times."
            ),
            "caveat": (
                "Default to absl::flat_hash_map or boost::unordered_flat_map unless "
                "static reuse K >= K* or memory/latency requires MPHF."
            ),
        },
        {
            "id": "boolean-filters-and-archival",
            "domain": "Filters & Compression",
            "workload": "Approximate Yes/No Filters & Sub-2.1-Bit Archival MPHFs",
            "example_dir": "docs/guide/user-guide/when-to-use/index.qmd",
            "guide_href": "../user-guide/when-to-use/#sec-when-not-to-use",
            "advisor_preset": "",
            "ph_mode": (
                "Exact Checked CompactPilot (~66.7 bpk) / Unchecked Pilot (~2.55-2.68 "
                "bpk)"
            ),
            "competitor": (
                "Binary Fuse8 / Xor8 (~8.6 bpk) & PtrHash / PHastR / Consensus "
                "(1.44-2.1 bpk)"
            ),
            "verdict": "competitor-wins",
            "verdict_label": "Competitor Wins",
            "headline": (
                "Binary Fuse8 beats exact maps by 7.5x RAM for boolean filters; "
                "PtrHash/PHastR/ShockHash win archival CPU slots"
            ),
            "ph_metric": (
                "CompactPilot: ~2.6 bpk unchecked, ~66.7 bpk exact 64-bit; optimized "
                "for GPU SMEM & order-preserving Chm01"
            ),
            "competitor_metric": (
                "Binary Fuse8: 8.6 bpk @ 0.39% FPR; PtrHash: ~2.2-2.4 bpk & 5.2-9.2 "
                "ns batch on CPU; Consensus: 1.44-1.56 bpk"
            ),
            "breakeven_note": (
                "Pick Binary Fuse8 for probabilistic filters, PtrHash for "
                "solver-chosen CPU slots, or PHastR/ShockHash for <2.1 bpk archival "
                "storage."
            ),
            "caveat": (
                "PerfectHash leads on caller-chosen order-preserving IDs (Chm01), <60 "
                "us RawDog JIT, and GPU-native build+SMEM probes."
            ),
        },
    ]


def _build_headline_kpis(
    leaderboard: list[dict[str, Any]],
    gpu: dict[str, Any],
    sota_boundaries: list[dict[str, Any]],
    scalar_jit: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    top_cpu = leaderboard[0] if leaderboard else {}
    best_hk = min(
        (r for r in leaderboard if r.get("hk_best_ns")),
        key=lambda r: float(r["hk_best_ns"]),
        default={},
    )
    best_jit = min(
        (r for r in leaderboard if r.get("jit_warm_us")),
        key=lambda r: float(r["jit_warm_us"]),
        default={},
    )
    llvm_ratios = [
        float(t["llvm_warm_us"]) / float(t["rawdog_warm_us"])
        for t in (scalar_jit or {}).get("tiers", [])
        if t.get("llvm_warm_us") and t.get("rawdog_warm_us")
    ]
    llvm_ratio_txt = (
        f"({round(min(llvm_ratios))}x-{round(max(llvm_ratios))}x vs. LLVM "
        "across paired CPUs)"
        if llvm_ratios
        else "(zero external compiler)"
    )
    gpu_fleet: list[dict[str, Any]] = gpu.get("pilot_fleet", [])
    best_gpu_build: dict[str, Any] = max(
        gpu_fleet, key=lambda r: float(r.get("build_mkeys_s") or 0.0), default={}
    )
    best_gpu_probe: dict[str, Any] = max(
        gpu_fleet, key=lambda r: float(r.get("probe_gprobes_s") or 0.0), default={}
    )
    return [
        {
            "label": "Fastest 31K CPU Lookup",
            "value": f"{top_cpu.get('best_ns', 0.417):.3f} ns/key",
            "sub": (
                f"{top_cpu.get('best_gkeys_s', 2.40):.2f} Gkeys/s · "
                f"{top_cpu.get('cpu_model', 'AMD EPYC 9575F')} "
                f"({top_cpu.get('best_tier', 'RawDog_SIMD')})"
            ),
            "tone": "accent",
            "tab": "overview",
        },
        {
            "label": "Peak SIMD HashKeys SOL",
            "value": f"{best_hk.get('hk_best_gkeys_s', 24.18):.2f} Gkeys/s",
            "sub": (
                f"{best_hk.get('hk_best_ns', 0.0414):.3f} ns/key · "
                f"{best_hk.get('hk_best_isa', 'AVX-512')} on "
                f"{best_hk.get('cpu_model', 'EPYC 9575F')}"
            ),
            "tone": "highlight",
            "tab": "simd",
        },
        {
            "label": "RawDog Zero-Dep Online JIT",
            "value": f"{best_jit.get('jit_warm_us', 16.4):.1f} us",
            "sub": (
                f"Warm machine-code emit on {best_jit.get('cpu_model', 'Apple M1')} "
                f"{llvm_ratio_txt}"
            ),
            "tone": "accent",
            "tab": "scalar",
        },
        {
            "label": "GPU CompactPilot Build",
            "value": f"{best_gpu_build.get('build_mkeys_s', 1016.5):.0f} Mkeys/s",
            "sub": (
                f"{best_gpu_build.get('gpu', 'B300')} "
                f"({int(best_gpu_build.get('n_keys', 10000000)) // 1000000}M "
                "64-bit keys) · ~2.67 bpk"
            ),
            "tone": "highlight",
            "tab": "gpu",
        },
        {
            "label": "GPU Resident Lookup",
            "value": f"{best_gpu_probe.get('probe_gprobes_s', 219.8):.1f} Gprobes/s",
            "sub": (
                f"{best_gpu_probe.get('gpu', 'GB300')} resident probe · "
                "46.3 vs 30.1 Gprobes/s vs cuco join"
            ),
            "tone": "accent",
            "tab": "gpu",
        },
        {
            "label": "Candid SOTA Boundaries",
            "value": f"{len(sota_boundaries)} Regimes",
            "sub": (
                "Explicit head-to-head areas where SwissTable, PtrHash, Fuse8, "
                "SSHash, or cuco win"
            ),
            "tone": "warn",
            "tab": "sota",
        },
    ]


def _load_research_sota() -> (
    tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]
):
    if not CATALOG_JSON_PATH.is_file():
        sync_research_catalog_files()
    raw = json.loads(CATALOG_JSON_PATH.read_text(encoding="utf-8"))
    # The canonical flat matrix carries per-observation space, timing, workload
    # and affinity metadata that cannot be recovered from system labels.
    explorer = {
        "categories": [
            {k: v for k, v in cat.items() if k != "systems"}
            for cat in raw["sota_explorer"]["categories"]
        ]
    }
    return explorer, raw["sota_matrix"], raw["boundaries"]


def _check_forbidden_terms(payload: dict[str, Any]) -> None:
    dumped = json.dumps(payload, ensure_ascii=False)
    match = FORBIDDEN_CATALOG_TERMS.search(dumped)
    if match:
        raise RuntimeError(
            f"Forbidden internal term {match.group(0)!r} found in benchmarks payload."
        )


def _write_data_files(payload: dict[str, Any]) -> tuple[Path, Path]:
    _check_forbidden_terms(payload)
    BENCHMARKS_DATA_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    BENCHMARKS_DATA_JS_PATH.parent.mkdir(parents=True, exist_ok=True)

    json_text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    BENCHMARKS_DATA_JSON_PATH.write_text(json_text, encoding="utf-8", newline="\n")

    dumped = json.dumps(payload, ensure_ascii=False)
    js_text = (
        "// Auto-generated from docs/guide/benchmarks/data.json by\n"
        "// perfecthash.docs.build_benchmarks_data. Run `ph docs sync-benchmarks`\n"
        "// to rebuild from the public snapshots under docs/benchmarks/fleet/.\n"
        f"globalThis.PERFECTHASH_BENCHMARKS_DATA = {dumped};\n"
    )
    BENCHMARKS_DATA_JS_PATH.write_text(js_text, encoding="utf-8", newline="\n")
    return BENCHMARKS_DATA_JSON_PATH, BENCHMARKS_DATA_JS_PATH


def sync_benchmarks_from_repo(
    benchmarks_repo: Path | None = None,
    *,
    git_ref: str | None = "origin/main",
) -> tuple[Path, Path]:
    """Rebuild from versioned inputs, optionally refreshing the companion first."""
    if benchmarks_repo is None and git_ref == "origin/main":
        sync_research_catalog_files()
        return sync_benchmarks_assets()
    repo = (benchmarks_repo or DEFAULT_BENCHMARKS_REPO).resolve()
    if not repo.exists():
        raise FileNotFoundError(
            f"perfecthash-benchmarks repository not found at {repo}"
        )

    lb_raw = _try_read_repo_json(repo, "data/leaderboard.json", git_ref)
    if not isinstance(lb_raw, list):
        raise RuntimeError(
            f"Could not read data/leaderboard.json from {repo} (ref={git_ref!r})."
        )
    all_runs_raw = _try_read_repo_json(repo, "data/all_runs.json", git_ref)
    run_count = len(all_runs_raw) if isinstance(all_runs_raw, list) else len(lb_raw)

    enriched_lb, scalar_jit, simd_vector, hw_meta_by_slug = _extract_cpu_run_breakdowns(
        repo, lb_raw, git_ref
    )

    p1_html = _read_repo_text(repo, "companions/paper1-cpu.html", git_ref)
    p2_html = _read_repo_text(repo, "companions/paper2-gpu.html", git_ref)
    solving, gpu = _extract_solving_and_gpu(
        _parse_paper1_payloads(p1_html),
        _parse_paper2_specs(p2_html),
    )

    sync_research_catalog_files()
    repo_commit = _get_repo_commit(repo, git_ref)
    payload: dict[str, Any] = {
        "schema_version": "2.0",
        "meta": {
            "benchmarks_repo_url": BENCHMARKS_REPO_URL,
            "benchmarks_pages_url": BENCHMARKS_PAGES_URL,
            "benchmarks_repo_commit": repo_commit,
            "benchmarks_repo_short_commit": repo_commit[:8],
            "platform_count": len(enriched_lb),
            "run_count": run_count,
        },
        "leaderboard": enriched_lb,
        "scalar_jit": scalar_jit,
        "simd_vector": simd_vector,
        "solving": solving,
        "gpu": gpu,
    }
    # Only the observed public counters are needed to rebuild the profiles.
    counters = ("l1d_cache_bytes", "l2_cache_bytes", "l3_cache_bytes", "max_clock_mhz")
    payload["cpu_counters"] = {
        slug: {k: hw[k] for k in counters if k in hw}
        for slug, hw in hw_meta_by_slug.items()
    }
    _check_forbidden_terms(payload)
    COMPANION_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return sync_benchmarks_assets()


def sync_benchmarks_assets() -> tuple[Path, Path]:
    """Build both outputs from the public companion, fleet and research inputs."""
    payload = json.loads(COMPANION_PATH.read_text(encoding="utf-8"))
    sota_explorer, sota_matrix, boundaries = _load_research_sota()
    payload["sota_explorer"] = sota_explorer
    payload["sota_matrix"] = sota_matrix
    payload["boundaries"] = boundaries
    payload["use_cases"] = _build_use_cases()
    _add_fleet(payload["gpu"])
    pilots = payload["gpu"]["pilot_fleet"]
    payload["meta"]["gpu_count"] = len({r["hw_id"] for r in pilots})
    hardware_catalog = build_hardware_catalog(
        payload["leaderboard"], payload.pop("cpu_counters"), pilots
    )
    payload["hardware_catalog"] = hardware_catalog
    payload["meta"]["hardware_count"] = len(hardware_catalog)
    payload["meta"]["sota_rows"] = len(sota_matrix)
    payload["meta"]["boundary_count"] = len(boundaries)
    payload["meta"]["usecase_count"] = len(payload["use_cases"])
    payload["headline_kpis"] = _build_headline_kpis(
        payload.get("leaderboard", []),
        payload.get("gpu", {}),
        boundaries,
        payload.get("scalar_jit", {}),
    )
    return _write_data_files(payload)


def _strip_html(raw: str) -> str:
    text = re.sub(r"</(?:p|li|div|ul|h[1-6])>", " ", raw, flags=re.IGNORECASE)
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    return re.sub(r"\s+", " ", text).strip()


def build_benchmarks_search_entries() -> list[dict[str, Any]]:
    """Build Quarto search.json entries covering all 7 /benchmarks/ sections."""
    if not BENCHMARKS_DATA_JSON_PATH.is_file():
        return []
    data = json.loads(BENCHMARKS_DATA_JSON_PATH.read_text(encoding="utf-8"))
    page_title = "Benchmarks & SOTA Performance Explorer"
    lb = data.get("leaderboard", [])
    use_cases = data.get("use_cases", [])
    boundaries = data.get("boundaries", [])
    sota_cats = data.get("sota_explorer", {}).get("categories", [])
    gpu_by_id: dict[str, str] = {}
    for r in data.get("gpu", {}).get("pilot_fleet", []):
        gid = r["machine_id"]
        if gid and r.get("gpu"):
            gpu_by_id[str(gid)] = str(r["gpu"])
    gpu_names = sorted(gpu_by_id.values())
    gpu_count = data["meta"]["gpu_count"]
    warm_vals = sorted(
        float(t["rawdog_warm_us"])
        for t in data.get("scalar_jit", {}).get("tiers", [])
        if t.get("rawdog_warm_us") is not None and float(t["rawdog_warm_us"]) > 0
    )
    if warm_vals:
        med_warm = warm_vals[len(warm_vals) // 2]
        warm_summary = (
            f"from {warm_vals[0]:.1f} us, median {med_warm:.1f} us warm compile"
        )
    else:
        warm_summary = "microsecond warm compile"

    cpus_text = ", ".join(
        f"{r['cpu_model']} ({r['os']}, {r['best_ns']} ns/key)" for r in lb
    )
    usecase_text = " ".join(
        f"{u['workload']} vs {u['competitor']} ({u['verdict_label']}): {u['headline']}"
        for u in use_cases
    )
    sota_text = " ".join(
        [
            *(
                f"{c['tab_label']}: {_strip_html(c['takeaway_html'])}"
                for c in sota_cats
            ),
            *(
                f"{b['title']} ({b['winner_label']}): {_strip_html(b['body_html'])}"
                for b in boundaries
            ),
        ]
    )
    return [
        {
            "objectID": "benchmarks/",
            "href": "benchmarks/",
            "title": page_title,
            "section": f"Overview & {len(lb)}-Platform Hardware Leaderboard",
            "text": (
                "Cross-architecture CPU lookup leaderboard primed from "
                f"perfecthash-benchmarks across {len(lb)} platforms: {cpus_text}."
            ),
        },
        {
            "objectID": "benchmarks/#tab-scalar",
            "href": "benchmarks/#tab-scalar",
            "title": page_title,
            "section": "Scalar & Online JIT Lookup Latency",
            "text": (
                f"AOT C++17 native vs RawDog microsecond online JIT ({warm_summary}) "
                "vs LLVM MCJIT vs C Portable across MultiplyShiftRX, "
                "MultiplyShiftR, XorShiftMultiplyRX, Mulshrolate2RX, "
                "MultiplyXorShiftMultiplyRX, Mulshrolate4RX, and CompactPilot from "
                "31K to 10M keys."
            ),
        },
        {
            "objectID": "benchmarks/#tab-simd",
            "href": "benchmarks/#tab-simd",
            "title": page_title,
            "section": "Vector / SIMD Scaling & HashKeys Speed-of-Light",
            "text": (
                "RawDog SIMD x4/x8/x16 lookup scaling and pure GraphHashKeys AVX-512, "
                "AVX2, NEON, and SVE2 vector hashing throughput up to 24.18 Gkeys/s "
                "(0.041 ns/key)."
            ),
        },
        {
            "objectID": "benchmarks/#tab-solving",
            "href": "benchmarks/#tab-solving",
            "title": page_title,
            "section": "Solving & Construction Scaling (CPU & Multi-GPU)",
            "text": (
                "CompactPilot multi-core CPU construction scaling (1M, 10M, 50M keys), "
                "Link64 vs peeling, Bank-A contraction, ranked refill, NVLink-C2C, "
                "dual-die partitioning, GraphImpl2 vs GraphImpl3, 20-seed zero-retry "
                "determinism, and 1/2/4/8-GPU Blackwell B300 Chm02 search scaling "
                "(7.65x warm speedup)."
            ),
        },
        {
            "objectID": "benchmarks/#tab-gpu",
            "href": "benchmarks/#tab-gpu",
            "title": page_title,
            "section": "GPU CUDA, Shared Memory & cuco::static_map Crossover",
            "text": (
                f"{gpu_count}-GPU PilotMphfCuda fleet ({', '.join(gpu_names)}) "
                "resident lookup, L2 persistence, hot keys, Rot31, TwoEq64, "
                "GF(2), star join, GB300 "
                "persist-L2 join vs cuco::static_map, RTX 5080 RawDog PTX vs AOT vs "
                "NVRTC, checked lookup, and break-even K* pass curves."
            ),
        },
        {
            "objectID": "benchmarks/#tab-sota",
            "href": "benchmarks/#tab-sota",
            "title": page_title,
            "section": "SOTA Competitors & Candid Engineering Boundaries",
            "text": sota_text,
        },
        {
            "objectID": "benchmarks/#tab-usecases",
            "href": "benchmarks/#tab-usecases",
            "title": page_title,
            "section": "Use Cases (examples/) Competitor Matchups",
            "text": usecase_text,
        },
        {
            "objectID": "benchmarks/#tab-hardware",
            "href": "benchmarks/#tab-hardware",
            "title": page_title,
            "section": "Hardware Catalog (CPUs & GPUs: Year, MSRP, Specs & Notes)",
            "text": " ".join(
                f"{hw['name']} ({hw.get('release_year', '')}, "
                f"{hw.get('msrp_label', '')}): {hw.get('architecture', '')} "
                f"{hw.get('narrative', '')}"
                for hw in data.get("hardware_catalog", {}).values()
            ),
        },
    ]


def render_benchmarks_markdown_for_llms() -> str:
    """Render concise plain-text Markdown summary of /benchmarks/ for llms-full.txt."""
    if not BENCHMARKS_DATA_JSON_PATH.is_file():
        return ""
    data = json.loads(BENCHMARKS_DATA_JSON_PATH.read_text(encoding="utf-8"))
    meta = data.get("meta", {})
    lines = [
        "## Benchmarks & SOTA Performance Summary (`/benchmarks/`)",
        "",
        (
            f"Primed from `tpn/perfecthash-benchmarks` "
            f"(`{meta.get('benchmarks_repo_short_commit', '')}`, "
            f"{meta.get('platform_count', 0)} CPU platform/OS profiles, "
            f"{meta.get('gpu_count', 0)} NVIDIA GPUs) and the canonical "
            f"PerfectHash SOTA & Use-Case dataset."
        ),
        "",
        "### Top CPU 31K Lookup Leaderboard (128 KiB Table)",
        "",
        "| Rank | CPU / Platform | OS | Best ns/key | Gkeys/s | Winning Tier | "
        "HashKeys Gkeys/s | CompactPilot 31K ns |",
        "|---|---|---|---:|---:|---|---:|---:|",
    ]
    for r in data.get("leaderboard", [])[:12]:
        hk = f"{r['hk_best_gkeys_s']:.2f}" if r.get("hk_best_gkeys_s") else "-"
        cp = f"{r['pilot_31k_ns']:.3f}" if r.get("pilot_31k_ns") else "-"
        lines.append(
            f"| {r['rank']} | {r['cpu_model']} | {r['os']} | "
            f"{r['best_ns']:.3f} | {r['best_gkeys_s']:.2f} | "
            f"{r['best_tier']} ({r['best_hash']}) | {hk} | {cp} |"
        )
    lines.extend(
        [
            "",
            "### Use Cases (`examples/`) Competitor Matchups (Including Where Others "
            "Win)",
            "",
        ]
    )
    for uc in data.get("use_cases", []):
        lines.append(
            f"- **{uc['workload']}** (`{uc['example_dir']}`) vs. {uc['competitor']} — "
            f"**{uc['verdict_label']}**: {uc['headline']}. Caveat: {uc['caveat']}"
        )
    lines.append("")
    return "\n".join(lines).strip()
