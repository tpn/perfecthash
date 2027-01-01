# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Assemble and validate the 4-section PerfectHash Research catalog."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

from .._repo import resolve_repo_root
from .fleet import FORBIDDEN_CATALOG_TERMS, gpu_receipts, sota_receipts
from .fleet import FORBIDDEN_PUBLIC_TERMS as FORBIDDEN_PUBLIC_TERMS
from .research_chronology import (
    CHRONOLOGY,
    CONTRACTS,
    ERAS,
    TOPICS,
    pdf,
    tip,
)
from .research_citations import (
    CHRONOLOGY_CITATIONS,
    OPENALEX_SNAPSHOT_LABEL,
)
from .research_tooltips import RESEARCH_TOOLTIPS

REPO_ROOT = resolve_repo_root()
GUIDE_DIR = REPO_ROOT / "docs" / "guide"
RESEARCH_DIR = GUIDE_DIR / "research"
ASSETS_DIR = GUIDE_DIR / "assets"


def _build_section_headers(
    num_papers: int, num_chron: int, num_novel: int
) -> dict[str, dict[str, str]]:
    return {
        "chronology": {
            "eyebrow": "1960-2026 Literature, Forensic Code Audits & Citation Lineage",
            "title": "Chronological Progression of Perfect Hashing",
            "subtitle_html": (
                f"Tracing 66 years of {tip('mphf', 'minimal perfect hashing')}, "
                f"{tip('static-function', 'static retrieval')},"
                f" {tip('amq-filter', 'approximate filters')}, "
                f"GPU hash tables, micro-JIT codegen, and fast integer mixers across "
                f"<strong>{num_papers} primary PDFs</strong> from "
                f'<a href="https://github.com/tpn/pdfs" target="_blank"'
                f' rel="noopener"><code>tpn/pdfs</code></a>, '
                f"<strong>{num_chron} milestones</strong>, and tracked"
                f" {tip('openalex-citations', 'OpenAlex citation counts')}. "
                f"Switch between the milestone timeline and the interactive influence"
                f" graph below, or hover any "
                f"{tip('bpk', 'dotted-underlined term')} for a plain-English"
                " definition."
            ),
        },
        "foundations": {
            "eyebrow": "Prior-Art Foundations & Cross-Hardware Empirical Synthesis",
            "title": "What PerfectHash Builds Upon",
            "subtitle_html": (
                "How PerfectHash adapts six proven results from algorithms and systems"
                " research while stripping away integer divisions, byte-at-a-time"
                " loops, and multi-millisecond JIT passes. Start with the plain-English"
                " lookup task primer below, explore the heat-mapped cross-hardware SOTA"
                " benchmark table (also charted interactively alongside CPU/GPU fleets"
                ' and <code>examples/</code> matchups in the <a href="../benchmarks/">'
                "Benchmarks Hub</a>), and inspect the six core pillars underneath the"
                " engine."
            ),
        },
        "novel": {
            "eyebrow": (
                "First-party research and engineering alongside the closest prior art"
            ),
            "title": "Novel Contributions in PerfectHash",
            "subtitle_html": (
                "Our survey runs through the "
                f"{pdf('mphf_survey26', 1, '2026 MPHF survey')}"
                ". What We Build Upon credits the techniques PerfectHash adapts. Each"
                " of"
                " the <strong>"
                f"{num_novel}"
                " first-party contributions</strong> below identifies its closest"
                " precedents. The first six cover algorithms, proofs and measurements"
                " on"
                " structured keys. The other nine show how hardware and runtime"
                " constraints shaped the implementation and where those choices paid"
                " off."
            ),
        },
        "boundaries": {
            "eyebrow": "Candid Workload Fit & Alternative Recommendations",
            "title": "Engineering Boundaries & Where Current SOTA Wins",
            "subtitle_html": (
                "No static perfect hash dominates every workload. Backed by the same"
                " primary papers and December 2026 cross-hardware re-benchmarks, these"
                " seven boundary studies show every regime where existing SOTA"
                " structures (<code>SwissTable</code>, <code>cuco::static_map</code>,"
                " <code>PtrHash</code>, <code>PHastR</code>, <code>Consensus</code>,"
                " <code>Binary Fuse8</code>, or domain-specific tries and k-mer"
                " indexes) outperform PerfectHash."
            ),
        },
    }


def _build_foundations_primer_html() -> str:
    return (
        '<section class="ph-task-primer" id="lookup-tasks-explained"'
        ' data-phr-spy-id="lookup-tasks-explained"><div'
        ' class="ph-task-primer-hdr"><div><span'
        ' class="ph-task-primer-eyebrow">Apples-to-Apples Reading Guide</span><h2'
        ' class="ph-task-primer-title">Four Distinct Lookup Tasks (Why Raw Timings'
        ' Cannot Be Mixed)</h2></div><p class="ph-task-primer-sub">Papers and libraries'
        ' often use "perfect hash" to mean very different guarantees. Before comparing'
        " memory or nanoseconds in the table below, match what a single query actually"
        " returns (tagged <code>C1</code>, <code>C2</code>, <code>C3</code>, and"
        " <code>Filter</code> in our raw benchmark CSV archive):</p></div><div"
        ' class="ph-task-primer-grid"><div class="ph-task-primer-card"><div'
        ' class="ph-task-primer-tag">Task 1 · Caller-Chosen ID (<code>key -&gt;'
        " id</code>)</div><h3>Direct Value or Row ID Lookup</h3><p>You give each key a"
        " specific ID or value up front (for example, enum opcode, symbol offset, or"
        " column dictionary ID) and need <code>lookup(key)</code> to return"
        " <strong>your exact ID</strong> in one step, without allocating or chasing a"
        " second <code>Perm[slot]</code> array.</p><div"
        ' class="ph-task-primer-meta">Typical footprint: <code>34-67 bits/key</code>'
        " (32-bit IDs) · Archive tag: <code>C2</code></div></div><div"
        ' class="ph-task-primer-card"><div class="ph-task-primer-tag">Task 2 ·'
        " Solver-Chosen Slot (<code>key -&gt; 0..N-1</code>)</div><h3>Unordered Dense"
        " Array Slot (MPHF)</h3><p>Maps <code>N</code> sparse keys (such as 64-bit"
        " GUIDs or pointers, not contiguous integers) onto dense output indices"
        " <code>0 .. N-1</code> in <strong>whatever slot order the solver"
        " picks</strong>. Ideal when you can reorder your payload array once at build"
        " time to match the MPHF's slot assignment.</p><div"
        ' class="ph-task-primer-meta">Typical'
        " footprint: <code>1.44-2.80 bits/key</code> · Archive tag:"
        ' <code>C1</code></div></div><div class="ph-task-primer-card"><div'
        ' class="ph-task-primer-tag">Task 3 · Verified Exact Map (<code>id</code> or'
        " <code>MISS</code>)</div><h3>Exact Membership + Unknown-Key"
        " Rejection</h3><p>Unchecked MPHFs only guarantee distinct slots for keys in"
        " the build set. When unknown keys can arrive at runtime, the structure must"
        " also store or verify full keys and return <code>MISS</code> on"
        ' non-members.</p><div class="ph-task-primer-meta">Typical footprint:'
        " <code>67-122+ bits/key</code> · Archive tag: <code>C3</code></div></div><div"
        ' class="ph-task-primer-card"><div class="ph-task-primer-tag">Task 4 · Boolean'
        " Filter (<code>Yes / No</code>)</div><h3>Approximate Set Membership"
        ' Only</h3><p>Answers <em>"is key <code>k</code> probably in the set?"</em>'
        " with zero false negatives and a small false-positive rate (~0.38%), returning"
        " <strong>no slot index or ID</strong>.</p><div"
        ' class="ph-task-primer-meta">Typical footprint: <code>9.0-9.8 bits/key</code>'
        " · Archive tag: <code>Filter</code></div></div></div></section>"
    )


def _cpu3_machines() -> list[dict[str, str]]:
    return [
        {
            "id": "zen4",
            "label": "AMD Zen 4",
            "full_label": "AMD Threadripper PRO 7975WX (Zen 4)",
            "short": "AMD Zen 4",
        },
        {
            "id": "xeon",
            "label": "Xeon 8570",
            "full_label": "Intel Xeon Platinum 8570",
            "short": "Xeon 8570",
        },
        {
            "id": "x925",
            "label": "Cortex-X925",
            "full_label": "Arm Cortex-X925 (GB10)",
            "short": "Cortex-X925",
        },
    ]


def _build_sota_explorer() -> dict[str, Any]:
    """Structured single-cell SOTA benchmark explorer from Dec 2026 verified reruns."""
    cpu_cols = [
        {
            "key": "bpk",
            "label": "Space",
            "unit": "bpk",
            "better": "lower",
            "tip": "col-space-bpk",
            "decimals": 2,
        },
        {
            "key": "batch_ns",
            "label": "Batch",
            "unit": "ns/key",
            "better": "lower",
            "tip": "col-batch-ns",
            "decimals": 2,
        },
        {
            "key": "chain_ns",
            "label": "Chain",
            "unit": "ns/step",
            "better": "lower",
            "tip": "col-chain-ns",
            "decimals": 2,
        },
        {
            "key": "cycles",
            "label": "Cycles",
            "unit": "cyc/key",
            "better": "lower",
            "tip": "col-cycles",
            "decimals": 1,
        },
        {
            "key": "build_mkeys_s",
            "label": "Build",
            "unit": "Mkeys/s",
            "better": "higher",
            "tip": "col-build-rate",
            "decimals": 1,
        },
    ]

    filter_cols = [
        {
            "key": "bpk",
            "label": "Space",
            "unit": "bpk",
            "better": "lower",
            "tip": "col-space-bpk",
            "decimals": 2,
        },
        {
            "key": "batch_ns",
            "label": "Batch",
            "unit": "ns/key",
            "better": "lower",
            "tip": "col-batch-ns",
            "decimals": 2,
        },
        {
            "key": "cycles",
            "label": "Cycles",
            "unit": "cyc/key",
            "better": "lower",
            "tip": "col-cycles",
            "decimals": 1,
        },
        {
            "key": "build_mkeys_s",
            "label": "Build",
            "unit": "Mkeys/s",
            "better": "higher",
            "tip": "col-build-rate",
            "decimals": 1,
        },
    ]

    filter_cols.append(
        {
            "key": "fpr_pct",
            "label": "False positives",
            "unit": "%",
            "better": "lower",
            "tip": "col-fpr",
            "decimals": 3,
        }
    )

    gpu_cols = [
        {
            "key": "bpk",
            "label": "Space",
            "unit": "bpk",
            "better": "lower",
            "tip": "col-space-bpk",
            "decimals": 2,
        },
        {
            "key": "build_mkeys_s",
            "label": "GPU Build",
            "unit": "Mkeys/s",
            "better": "higher",
            "tip": "col-build-rate",
            "decimals": 3,
        },
        {
            "key": "probe_gprobes_s",
            "label": "Probe rate",
            "unit": "Gprobes/s",
            "better": "higher",
            "tip": "col-batch-ns",
            "decimals": 2,
        },
        {
            "key": "batch_ns",
            "label": "Device Probe",
            "unit": "ns/key",
            "better": "lower",
            "tip": "col-batch-ns",
            "decimals": 4,
        },
    ]

    categories: list[dict[str, Any]] = [
        {
            "id": "caller_id_100k",
            "tab_label": "Caller-Chosen ID (100K)",
            "title": "Caller-Chosen ID / Static Function (100,000 u32 Keys)",
            "question_html": (
                "Return a prescribed 32-bit ID for each member, directly or via"
                " a slot-to-row array."
            ),
            "takeaway_html": (
                "The original three platforms ran <code>Chm01</code> at"
                " 0.87 to 0.99 ns per key in batches. On the twelve new platforms"
                " it uses 67.84 bits per key. The <code>sux-rs PHunc</code> and"
                " <code>VFunc</code> layouts use about half as much space."
            ),
            "highlights": [
                {"axis": "New Chm01 tables", "winner": "67.84 bpk"},
                {"axis": "CompactPilot + row", "winner": "34.55 bpk"},
                {"axis": "sux-rs PHunc", "winner": "34.07 bpk"},
            ],
            "machines": _cpu3_machines(),
            "columns": cpu_cols,
            "systems": [
                {
                    "id": "ph_chm01_100k",
                    "is_perfecthash": True,
                    "system_html": "PerfectHash <code>Chm01</code>",
                    "subtitle": "Order-preserving 2-graph (RawDog SIMD)",
                    "bpk": 67.21,
                    "notes_html": (
                        "2 parallel array loads, zero branches, zero divisions; sub-34"
                        " bpk when N &le; 65,536 (<code>0.42 ns</code> on Zen 5)."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 0.993,
                            "chain_ns": 17.865,
                            "cycles": 4.4,
                            "build_mkeys_s": 9.04,
                        },
                        {
                            "machine_id": "xeon",
                            "machine_label": "Xeon 8570",
                            "batch_ns": 0.988,
                            "chain_ns": 14.557,
                            "cycles": 3.9,
                            "build_mkeys_s": 7.33,
                        },
                        {
                            "machine_id": "x925",
                            "machine_label": "Cortex-X925",
                            "batch_ns": 0.871,
                            "chain_ns": 12.395,
                            "cycles": 3.4,
                            "build_mkeys_s": 11.23,
                        },
                    ],
                },
                {
                    "id": "nbperf_chm_100k",
                    "is_perfecthash": False,
                    "system_html": "NetBSD <code>nbperf CHM</code>",
                    "subtitle": "AOT C 2-graph (patched uint32_t)",
                    "bpk": 67.20,
                    "notes_html": (
                        "Required local <code>int32_t -&gt; uint32_t</code>"
                        " sign-extension fix; build rate includes C emission."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 3.126,
                            "chain_ns": 20.228,
                            "cycles": 14.0,
                            "build_mkeys_s": 1.20,
                        },
                        {
                            "machine_id": "xeon",
                            "machine_label": "Xeon 8570",
                            "batch_ns": 2.568,
                            "chain_ns": 17.444,
                            "cycles": 10.2,
                            "build_mkeys_s": 1.14,
                        },
                        {
                            "machine_id": "x925",
                            "machine_label": "Cortex-X925",
                            "batch_ns": 1.924,
                            "chain_ns": 11.668,
                            "cycles": 7.5,
                            "build_mkeys_s": 1.72,
                        },
                    ],
                },
                {
                    "id": "sux_vfunc_100k",
                    "is_perfecthash": False,
                    "system_html": "<code>sux-rs VFunc</code> (Vigna 2026)",
                    "subtitle": "Epsilon-sharded 3-hypergraph static function",
                    "bpk": 35.39,
                    "notes_html": (
                        "Uses 3 XORed vertex loads (~half the RAM of a 32-bit 2-graph"
                        " past 65K keys)."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 3.579,
                            "chain_ns": 18.562,
                            "cycles": 15.9,
                            "build_mkeys_s": 13.14,
                        },
                        {
                            "machine_id": "xeon",
                            "machine_label": "Xeon 8570",
                            "batch_ns": 3.195,
                            "chain_ns": 17.639,
                            "cycles": 12.6,
                            "build_mkeys_s": 11.09,
                        },
                        {
                            "machine_id": "x925",
                            "machine_label": "Cortex-X925",
                            "batch_ns": 2.256,
                            "chain_ns": 13.755,
                            "cycles": 8.8,
                            "build_mkeys_s": 17.89,
                        },
                    ],
                },
                {
                    "id": "sux_mwhc_100k",
                    "is_perfecthash": False,
                    "system_html": "<code>sux-rs MWHC</code>",
                    "subtitle": "Peeling 3-hypergraph static function",
                    "bpk": 39.36,
                    "notes_html": (
                        "Linear-time <code>1.23N</code> 3-hypergraph peeling without"
                        " Gaussian elimination."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 3.790,
                            "chain_ns": 19.531,
                            "cycles": 16.9,
                            "build_mkeys_s": 22.87,
                        },
                        {
                            "machine_id": "xeon",
                            "machine_label": "Xeon 8570",
                            "batch_ns": 3.179,
                            "chain_ns": 18.008,
                            "cycles": 12.6,
                            "build_mkeys_s": 16.46,
                        },
                        {
                            "machine_id": "x925",
                            "machine_label": "Cortex-X925",
                            "batch_ns": 2.226,
                            "chain_ns": 14.154,
                            "cycles": 8.6,
                            "build_mkeys_s": 26.38,
                        },
                    ],
                },
                {
                    "id": "sux_phunc_100k",
                    "is_perfecthash": False,
                    "system_html": "<code>sux-rs PHunc</code> (2026)",
                    "subtitle": "PHastR MPHF + packed 32-bit value array",
                    "bpk": 34.07,
                    "notes_html": (
                        "Smallest caller-ID footprint (<code>2.07 bpk</code> MPHF +"
                        " <code>32 bpk</code> values), at the cost of a two-hop read."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 4.346,
                            "chain_ns": 22.420,
                            "cycles": 19.3,
                            "build_mkeys_s": 17.02,
                        },
                        {
                            "machine_id": "xeon",
                            "machine_label": "Xeon 8570",
                            "batch_ns": 3.722,
                            "chain_ns": 20.835,
                            "cycles": 14.8,
                            "build_mkeys_s": 17.54,
                        },
                        {
                            "machine_id": "x925",
                            "machine_label": "Cortex-X925",
                            "batch_ns": 3.494,
                            "chain_ns": 15.816,
                            "cycles": 13.5,
                            "build_mkeys_s": 27.88,
                        },
                    ],
                },
                {
                    "id": "cmph_chm_100k",
                    "is_perfecthash": False,
                    "system_html": "<code>CMPH 2.0.2 CHM</code>",
                    "subtitle": "Classic C 2-graph library",
                    "bpk": 66.88,
                    "notes_html": (
                        "Executes 2 byte-wise Jenkins loops + 3 integer"
                        " <code>div</code> instructions per query."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 16.342,
                            "chain_ns": 30.455,
                            "cycles": 72.7,
                            "build_mkeys_s": 3.08,
                        },
                        {
                            "machine_id": "xeon",
                            "machine_label": "Xeon 8570",
                            "batch_ns": 15.124,
                            "chain_ns": 30.332,
                            "cycles": 60.0,
                            "build_mkeys_s": 2.56,
                        },
                        {
                            "machine_id": "x925",
                            "machine_label": "Cortex-X925",
                            "batch_ns": 9.698,
                            "chain_ns": 27.061,
                            "cycles": 37.7,
                            "build_mkeys_s": 3.59,
                        },
                    ],
                },
            ],
        },
        {
            "id": "minimal_slot_100k",
            "tab_label": "Solver-Chosen Slot (100K)",
            "title": "Dense Output Slots (100,000 u32 Keys)",
            "question_html": (
                "Map every member to a distinct slot in <code>0 .. N-1</code>."
                " A prescribed permutation can also fill this role."
            ),
            "takeaway_html": (
                "In the original series, <code>CompactPilot</code> led batch speed"
                " on Zen 4 and <code>PtrHash</code> led on Xeon and Cortex-X925."
                " The new runs use PtrHash 1.1.0 DefaultFast with Linear and FxHash."
                " Compare independent batches and dependent chains separately."
            ),
            "highlights": [
                {"axis": "Original Zen 4", "winner": "CompactPilot 1.56 ns/key"},
                {"axis": "New CompactPilot", "winner": "2.55 bpk"},
                {"axis": "New sux-rs PHastR", "winner": "2.06 bpk"},
            ],
            "machines": _cpu3_machines(),
            "columns": cpu_cols,
            "systems": [
                {
                    "id": "ph_compactpilot_100k",
                    "is_perfecthash": True,
                    "system_html": "PerfectHash <code>CompactPilot</code>",
                    "subtitle": "8-bit pilot cuckoo + flat uint32_t Remap[]",
                    "bpk": 2.55,
                    "notes_html": (
                        "Portable pure-integer layout shared across CPU SIMD, 40 KiB"
                        " WASM, and CUDA <code>device_view</code>."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 1.563,
                            "chain_ns": 15.604,
                            "cycles": 7.0,
                            "build_mkeys_s": 8.69,
                        },
                        {
                            "machine_id": "xeon",
                            "machine_label": "Xeon 8570",
                            "batch_ns": 2.187,
                            "chain_ns": 17.516,
                            "cycles": 8.7,
                            "build_mkeys_s": 7.74,
                        },
                        {
                            "machine_id": "x925",
                            "machine_label": "Cortex-X925",
                            "batch_ns": 2.572,
                            "chain_ns": 16.271,
                            "cycles": 10.0,
                            "build_mkeys_s": 11.40,
                        },
                    ],
                },
                {
                    "id": "ptrhash_100k",
                    "is_perfecthash": False,
                    "system_html": "<code>PtrHash</code> (Groot Koerkamp 2025)",
                    "subtitle": "8-bit pilot cuckoo + hardware AES GxHash",
                    "bpk": 2.78,
                    "notes_html": (
                        "32-ahead pilot prefetching + single-round hardware AES"
                        " <code>GxHash</code> drives top Xeon/Arm &amp; chain speed."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 2.540,
                            "chain_ns": 11.214,
                            "cycles": 11.3,
                            "build_mkeys_s": 17.04,
                        },
                        {
                            "machine_id": "xeon",
                            "machine_label": "Xeon 8570",
                            "batch_ns": 1.902,
                            "chain_ns": 12.387,
                            "cycles": 7.5,
                            "build_mkeys_s": 15.69,
                        },
                        {
                            "machine_id": "x925",
                            "machine_label": "Cortex-X925",
                            "batch_ns": 1.395,
                            "chain_ns": 8.716,
                            "cycles": 5.4,
                            "build_mkeys_s": 22.77,
                        },
                    ],
                },
                {
                    "id": "sux_phastr_100k",
                    "is_perfecthash": False,
                    "system_html": "<code>sux-rs PHastR</code> (Vigna Oct 2026)",
                    "subtitle": "Rotated bit-parallel seed windows",
                    "bpk": 2.06,
                    "notes_html": (
                        "0.5 to 0.7 bpk smaller than uncompressed pilot cuckooing with"
                        " cuckoo-free bit-parallel builds."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 3.182,
                            "chain_ns": 14.426,
                            "cycles": 14.2,
                            "build_mkeys_s": 18.94,
                        },
                        {
                            "machine_id": "xeon",
                            "machine_label": "Xeon 8570",
                            "batch_ns": 2.968,
                            "chain_ns": 14.549,
                            "cycles": 11.8,
                            "build_mkeys_s": 19.20,
                        },
                        {
                            "machine_id": "x925",
                            "machine_label": "Cortex-X925",
                            "batch_ns": 2.870,
                            "chain_ns": 10.998,
                            "cycles": 11.2,
                            "build_mkeys_s": 31.99,
                        },
                    ],
                },
                {
                    "id": "cmph_bmz_100k",
                    "is_perfecthash": False,
                    "system_html": "<code>CMPH 2.0.2 BMZ</code>",
                    "subtitle": "Non-order-preserving cyclic 2-graph",
                    "bpk": 36.80,
                    "notes_html": (
                        "Stores 32-bit vertex weights (~1.15N vertices) queried with"
                        " Jenkins byte loops and modulus."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 13.340,
                            "chain_ns": 25.666,
                            "cycles": 59.4,
                            "build_mkeys_s": 5.75,
                        },
                        {
                            "machine_id": "xeon",
                            "machine_label": "Xeon 8570",
                            "batch_ns": 12.793,
                            "chain_ns": 25.647,
                            "cycles": 50.8,
                            "build_mkeys_s": 4.94,
                        },
                        {
                            "machine_id": "x925",
                            "machine_label": "Cortex-X925",
                            "batch_ns": 8.233,
                            "chain_ns": 22.023,
                            "cycles": 32.0,
                            "build_mkeys_s": 6.98,
                        },
                    ],
                },
                {
                    "id": "cmph_chd_100k",
                    "is_perfecthash": False,
                    "system_html": "<code>CMPH 2.0.2 CHD</code>",
                    "subtitle": "Compressed hash-and-displace",
                    "bpk": 4.24,
                    "notes_html": (
                        "Variable-length compressed seed decoding + rank checkpoints"
                        " cost ~250-310 cycles per lookup."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 69.347,
                            "chain_ns": 69.705,
                            "cycles": 309.8,
                            "build_mkeys_s": 17.10,
                        },
                        {
                            "machine_id": "xeon",
                            "machine_label": "Xeon 8570",
                            "batch_ns": 84.353,
                            "chain_ns": 85.123,
                            "cycles": 334.7,
                            "build_mkeys_s": 15.11,
                        },
                        {
                            "machine_id": "x925",
                            "machine_label": "Cortex-X925",
                            "batch_ns": 64.006,
                            "chain_ns": 64.546,
                            "cycles": 249.1,
                            "build_mkeys_s": 20.01,
                        },
                    ],
                },
            ],
        },
        {
            "id": "verified_exact_100k",
            "tab_label": "Verified Exact Map (100K)",
            "title": "Verified Exact Lookup (100,000 u32 Keys)",
            "question_html": (
                "Verify the key before returning a 32-bit row ID or a miss."
                " Only hits can drive the dependent chain."
            ),
            "takeaway_html": (
                "The original P5 measurements timed hits. In the new P5 stream"
                " with 50% misses, <code>CompactPilot Checked</code> recorded the"
                " lowest batch median on eight of eleven pinned platforms and"
                " <code>Chm01 Checked</code> on three. E1 uses sorted members,"
                " fixed probes and a separate build timer that excludes code"
                " generation and side layouts."
            ),
            "highlights": [
                {"axis": "P5 hits", "winner": "Members only"},
                {"axis": "P5 mixed", "winner": "50% verified misses"},
                {"axis": "E1", "winner": "Sorted inputs, 50% misses"},
            ],
            "machines": _cpu3_machines(),
            "columns": cpu_cols,
            "systems": [
                {
                    "id": "ph_chm01_exact_100k",
                    "is_perfecthash": True,
                    "system_html": "PerfectHash <code>Chm01 Exact</code>",
                    "subtitle": "2-graph + slot-ordered OrderedKeys[]",
                    "bpk": 99.21,
                    "notes_html": (
                        "Verifies <code>OrderedKeys[id] == key</code> directly with"
                        " zero separate <code>Rows[]</code> array; zero probe loops."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 2.928,
                            "chain_ns": 21.603,
                            "cycles": 13.1,
                            "build_mkeys_s": 9.03,
                        },
                        {
                            "machine_id": "xeon",
                            "machine_label": "Xeon 8570",
                            "batch_ns": 2.854,
                            "chain_ns": 17.571,
                            "cycles": 11.1,
                            "build_mkeys_s": 7.33,
                        },
                        {
                            "machine_id": "x925",
                            "machine_label": "Cortex-X925",
                            "batch_ns": 2.092,
                            "chain_ns": 15.870,
                            "cycles": 8.1,
                            "build_mkeys_s": 11.22,
                        },
                    ],
                },
                {
                    "id": "absl_flat_hash_map_100k",
                    "is_perfecthash": False,
                    "system_html": "<code>absl::flat_hash_map</code>",
                    "subtitle": "Google SwissTable SIMD control-byte map",
                    "bpk": 94.37,
                    "notes_html": (
                        "16-way SIMD H2 tag probing; preferred whenever keys mutate or"
                        " query reuse is below break-even <code>K*</code>."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 3.402,
                            "chain_ns": 24.708,
                            "cycles": 15.1,
                            "build_mkeys_s": 137.79,
                        },
                        {
                            "machine_id": "xeon",
                            "machine_label": "Xeon 8570",
                            "batch_ns": 3.407,
                            "chain_ns": 24.945,
                            "cycles": 13.5,
                            "build_mkeys_s": 162.25,
                        },
                        {
                            "machine_id": "x925",
                            "machine_label": "Cortex-X925",
                            "batch_ns": 2.930,
                            "chain_ns": 20.540,
                            "cycles": 11.4,
                            "build_mkeys_s": 200.42,
                        },
                    ],
                },
                {
                    "id": "ankerl_unordered_dense_100k",
                    "is_perfecthash": False,
                    "system_html": "<code>ankerl::unordered_dense</code>",
                    "subtitle": "Robin-Hood metadata + contiguous std::vector",
                    "bpk": 121.67,
                    "notes_html": (
                        "Fast contiguous iteration and dynamic insertion, with an extra"
                        " bucket-to-vector indirection on random lookups."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 6.136,
                            "chain_ns": 33.102,
                            "cycles": 27.3,
                            "build_mkeys_s": 124.85,
                        },
                        {
                            "machine_id": "xeon",
                            "machine_label": "Xeon 8570",
                            "batch_ns": 5.114,
                            "chain_ns": 33.818,
                            "cycles": 20.2,
                            "build_mkeys_s": 137.48,
                        },
                        {
                            "machine_id": "x925",
                            "machine_label": "Cortex-X925",
                            "batch_ns": 4.195,
                            "chain_ns": 29.150,
                            "cycles": 16.3,
                            "build_mkeys_s": 146.09,
                        },
                    ],
                },
            ],
        },
        {
            "id": "boolean_filter_100k",
            "tab_label": "Boolean Filters (100K)",
            "title": "Approximate Boolean Membership (100,000 u32 Keys)",
            "question_html": (
                "Time member probes. Measure false positives separately against"
                " 100,000 disjoint negatives."
            ),
            "takeaway_html": (
                "Across the twelve new samples, observed false-positive rates"
                " ranged from 0.275% to 0.457% with zero false negatives."
                " <code>Binary Fuse8</code> had the lowest member batch median"
                " on ten pinned platforms and <code>XOR8</code> on one."
            ),
            "highlights": [
                {"axis": "Binary Fuse8", "winner": "9.51 bpk"},
                {"axis": "XOR8", "winner": "9.84 bpk"},
                {"axis": "CompactPilot + tag", "winner": "10.55 bpk"},
            ],
            "machines": _cpu3_machines(),
            "columns": filter_cols,
            "systems": [
                {
                    "id": "binary_fuse8_100k",
                    "is_perfecthash": False,
                    "system_html": "<code>Binary Fuse8</code> (Graf &amp; Lemire 2022)",
                    "subtitle": "3-way segmented 1.125N fingerprint XOR filter",
                    "bpk": 9.51,
                    "notes_html": (
                        "0.380% measured false-positive rate; returns <code>bool</code>"
                        " only (no slot index)."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 2.471,
                            "chain_ns": None,
                            "cycles": 11.0,
                            "build_mkeys_s": 46.00,
                        },
                        {
                            "machine_id": "xeon",
                            "machine_label": "Xeon 8570",
                            "batch_ns": 2.347,
                            "chain_ns": None,
                            "cycles": 9.3,
                            "build_mkeys_s": 45.04,
                        },
                        {
                            "machine_id": "x925",
                            "machine_label": "Cortex-X925",
                            "batch_ns": 1.614,
                            "chain_ns": None,
                            "cycles": 6.3,
                            "build_mkeys_s": 73.47,
                        },
                    ],
                },
                {
                    "id": "xor8_100k",
                    "is_perfecthash": False,
                    "system_html": "<code>Xor8 Filter</code> (Graf &amp; Lemire 2020)",
                    "subtitle": "1.23N 3-hypergraph 8-bit fingerprint filter",
                    "bpk": 9.84,
                    "notes_html": (
                        "0.425% measured false-positive rate; 3 parallel byte loads."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 2.762,
                            "chain_ns": None,
                            "cycles": 12.3,
                            "build_mkeys_s": 50.33,
                        },
                        {
                            "machine_id": "xeon",
                            "machine_label": "Xeon 8570",
                            "batch_ns": 2.531,
                            "chain_ns": None,
                            "cycles": 10.0,
                            "build_mkeys_s": 41.27,
                        },
                        {
                            "machine_id": "x925",
                            "machine_label": "Cortex-X925",
                            "batch_ns": 1.814,
                            "chain_ns": None,
                            "cycles": 7.0,
                            "build_mkeys_s": 70.36,
                        },
                    ],
                },
                {
                    "id": "ph_chm01_tag8_100k",
                    "is_perfecthash": True,
                    "system_html": "PerfectHash <code>Chm01 + Tag8</code>",
                    "subtitle": "2-graph ID index + 1-byte miss tag array",
                    "bpk": 75.21,
                    "notes_html": (
                        "0.253% false-positive rate while <em>also</em> returning the"
                        " caller's 32-bit ID (overkill if ID is unused)."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 3.307,
                            "chain_ns": None,
                            "cycles": 14.8,
                            "build_mkeys_s": 8.98,
                        },
                        {
                            "machine_id": "xeon",
                            "machine_label": "Xeon 8570",
                            "batch_ns": 2.783,
                            "chain_ns": None,
                            "cycles": 11.0,
                            "build_mkeys_s": 7.29,
                        },
                        {
                            "machine_id": "x925",
                            "machine_label": "Cortex-X925",
                            "batch_ns": 2.201,
                            "chain_ns": None,
                            "cycles": 8.5,
                            "build_mkeys_s": 11.19,
                        },
                    ],
                },
            ],
        },
        {
            "id": "scale_50m_dram",
            "tab_label": "50M-Key Cache & DRAM",
            "title": "Cache and DRAM at 50 Million Keys",
            "question_html": (
                "Some compact indexes still fit in cache at 50M. E1 samples"
                " sorted members with replacement, using u32 keys or 62 varying"
                " bits in u64 words. Two 8 GB boards omitted the wide series."
            ),
            "takeaway_html": (
                "In E1 u32 slot lookups, <code>PtrHash</code> led on eight"
                " pinned platforms and <code>CompactPilot</code> on three."
                " P4 assigns random prescribed IDs and measures fixed probes"
                " separately from a 100-window chain covering every member."
                " The new Chm01 chain uses scalar RawDog, the original used AOT."
                " Both protocols exclude code generation and side layouts from builds."
            ),
            "highlights": [
                {"axis": "E1 u32", "winner": "12 new platforms"},
                {"axis": "E1 wide", "winner": "10 new platforms"},
                {"axis": "P4 chain", "winner": "50M dependent steps"},
            ],
            "machines": [
                {"id": "zen4", "label": "AMD Zen 4 (7975WX)", "short": "AMD Zen 4"},
                {"id": "x925", "label": "Arm Cortex-X925 (SVE2)", "short": "Arm X925"},
            ],
            "columns": [col for col in cpu_cols if col["key"] != "cycles"],
            "systems": [
                {
                    "id": "ptrhash_50m_c1",
                    "is_perfecthash": False,
                    "system_html": "<code>PtrHash DefaultFast</code> (50M Slot)",
                    "subtitle": "50M u32 · Minimal Slot 0..N-1 (L3-resident)",
                    "bpk": 2.99,
                    "notes_html": (
                        "18.7 MiB index stays inside L3 cache; 32-ahead streaming pilot"
                        " prefetch."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 2.947,
                            "chain_ns": None,
                        },
                    ],
                },
                {
                    "id": "ph_compactpilot_50m_c1",
                    "is_perfecthash": True,
                    "system_html": "PerfectHash <code>CompactPilot</code> (50M Slot)",
                    "subtitle": "50M u32 · Minimal Slot 0..N-1 (L3-resident)",
                    "bpk": 2.67,
                    "notes_html": (
                        "16.7 MiB flat <code>[Remap | Pilots]</code> index fits inside"
                        " L3 cache."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 3.678,
                            "chain_ns": None,
                        },
                    ],
                },
                {
                    "id": "ph_chm01_50m_c2",
                    "is_perfecthash": True,
                    "system_html": "PerfectHash <code>Chm01 RawDog x8</code> (50M ID)",
                    "subtitle": "50M u32 · Direct Caller ID (zero Perm[])",
                    "bpk": 67.20,
                    "notes_html": (
                        "Both vertex loads issue in parallel (1 DRAM turnaround instead"
                        " of 2 on serial chains)."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 10.039,
                            "chain_ns": 149.85,
                        },
                    ],
                },
                {
                    "id": "ptrhash_perm_50m_c2",
                    "is_perfecthash": False,
                    "system_html": "<code>PtrHash + Perm[slot]</code> (50M ID)",
                    "subtitle": "50M u32 · L3 MPHF + 200 MB DRAM Perm[]",
                    "bpk": 34.78,
                    "notes_html": (
                        "Half the RAM of <code>Chm01</code>, slightly faster batch, ~80"
                        " ns slower on serial pointer chains."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 9.450,
                            "chain_ns": 230.27,
                        },
                    ],
                },
                {
                    "id": "sux_vfunc_50m_c2",
                    "is_perfecthash": False,
                    "system_html": "<code>sux-rs VFunc</code> (50M ID)",
                    "subtitle": "50M u32 · Sharded 3-hypergraph static function",
                    "bpk": 35.40,
                    "notes_html": (
                        "3 random DRAM loads per query once the ~221 MiB array exceeds"
                        " L3 cache."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 34.166,
                            "chain_ns": None,
                        },
                    ],
                },
                {
                    "id": "ph_compactpilot_d32_50m_c3",
                    "is_perfecthash": True,
                    "system_html": (
                        "PerfectHash <code>CompactPilot D32</code> (50M Exact)"
                    ),
                    "subtitle": "50M u64 · 3-stage fused checked lookup",
                    "bpk": 66.67,
                    "notes_html": (
                        "Prefetches both L3 pilots and DRAM"
                        " <code>OrderedKeys[slot]</code>; 1.86x faster than stock"
                        " PtrHash on Arm X925."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 10.200,
                            "chain_ns": None,
                        },
                        {
                            "machine_id": "x925",
                            "machine_label": "Cortex-X925 (SVE2)",
                            "batch_ns": 8.960,
                            "chain_ns": None,
                        },
                    ],
                },
                {
                    "id": "absl_50m_c3",
                    "is_perfecthash": False,
                    "system_html": "<code>absl::flat_hash_map</code> (50M Exact)",
                    "subtitle": "50M u64 · Dynamic open-addressed DRAM map",
                    "bpk": 144.00,
                    "notes_html": (
                        "2.1x larger footprint in DRAM; unprefetched cache-line probes"
                        " stall on MSHR saturation."
                    ),
                    "runs": [
                        {
                            "machine_id": "zen4",
                            "machine_label": "AMD Zen 4",
                            "batch_ns": 28.400,
                            "chain_ns": None,
                        },
                        {
                            "machine_id": "x925",
                            "machine_label": "Cortex-X925 (SVE2)",
                            "batch_ns": 24.900,
                            "chain_ns": None,
                        },
                    ],
                },
            ],
        },
        {
            "id": "gpu_50m_and_probe",
            "tab_label": "GPU Build & Probe",
            "title": "GPU Construction and Resident Probes",
            "question_html": (
                "Compare matching inputs, outputs, devices and timing boundaries."
                " Probe time per key is the reciprocal of aggregate throughput."
            ),
            "takeaway_html": (
                "On RTX 5080 with 50M random u64 keys, CPU-queryable builds"
                " took 116.2 ms for CompactPilot, 579.4 ms for PHOBIC-GPU and"
                " 1,493.2 ms for GpuRecSplit. The 66.89 Gprobes/s CompactPilot"
                " result used a separate resident build. No 50M cuco build was"
                " verified. For 31,016 hologram keys, Chm02 best set up at"
                " 0.868 Mkeys/s and cuco at load 0.5 reached 2.303 Mkeys/s."
            ),
            "highlights": [
                {"axis": "Fleet", "winner": "15 GPU models + workstation comparison"},
                {"axis": "10M dictionaries", "winner": "5 models including H100 PCIe"},
                {
                    "axis": "GPU-assisted MPHFs",
                    "winner": "RTX 5080, CPU probes excluded",
                },
            ],
            "machines": [],
            "columns": gpu_cols,
            "systems": [],
        },
    ]
    receipts = sota_receipts()
    for cat in categories:
        if cat["id"] == "gpu_50m_and_probe":
            _add_gpu_measurements(cat, receipts["gpu_sota_competitors"])
        else:
            _add_cpu_measurements(cat, receipts)
    return {"categories": categories}


def _group_measurements(cat: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    """Only share a system cell when the workload and observed space agree."""
    systems: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        if not row["verified"]:
            raise ValueError(f"Unverified measurement for {row['machine_id']}")
        name = row["system"]
        if row.get("hash") and row["hash"] not in name.split():
            name += f" {row['hash']}"
        if row.get("requested_load") is not None:
            name += f" (load {row['requested_load']:g})"
        elif row.get("policy"):
            name += f" ({row['policy']})"
        notes = row.get("notes", "")
        key = (row["system_id"], name, row["case_label"], row["bpk"], notes)
        if key not in systems:
            systems[key] = {
                "id": f"{row['system_id']}_{len(systems) + 1}",
                "system_id": row["system_id"],
                "system_html": html.escape(name),
                "subtitle": row["case_label"],
                "is_perfecthash": row["is_perfecthash"],
                "bpk": row["bpk"],
                "notes_html": html.escape(notes),
                "runs": [],
            }
        # The snapshots retain raw sample digests and the complete timing breakdown.
        run = {
            k: row[k]
            for k in (
                "machine_id",
                "machine_label",
                "system_id",
                "hash",
                "protocol",
                "case_label",
                "source_commit",
                "source_commit_scope",
                "environment",
                "pinned",
                "n_keys",
                "key_bits",
                "output",
                "miss_pct",
                "n_probes",
                "misses",
                "input_group",
                "requested_load",
                "policy",
                "device_sample",
                "build_boundary",
                "build_ms",
                "build_mkeys_s",
                "batch_ns",
                "chain_ns",
                "cycles",
                "probe_gprobes_s",
                "fpr_pct",
                "compile_ms",
                "layout_ms",
                "ready_ms",
            )
            if k in row
        }
        systems[key]["runs"].append(run)
    cat["systems"].extend(systems.values())


def _add_cpu_measurements(
    cat: dict[str, Any], receipts: dict[str, dict[str, Any]]
) -> None:
    cat["method_html"] = (
        "One worker per platform. Of the twelve new runs, eleven used OS affinity"
        " including three WSL2 guest pins (7950X3D, i9-14900K and Grace). Physical"
        " P-core and V-Cache placement were unverified. Apple M1 was unpinned and"
        " excluded from pinned summaries. P5 takes the median of seven builds"
        " with five traversals per sample. P5 includes JIT compilation and any"
        " verifier layout. The nbperf rate covers source generation alone."
        " Unavailable counters show as n/a."
    )
    # Retain the original samples and their own space, hash and timing labels.
    labels = {m["id"]: m["full_label"] for m in _cpu3_machines()}
    for machine in cat["machines"]:
        machine["label"] = labels[machine["id"]]
    for system in cat["systems"]:
        system_id = system["id"]
        system["system_id"] = system_id
        is_scale = cat["id"] == "scale_50m_dram"
        if is_scale:
            output = {"c1": "slot", "c2": "prescribed ID", "c3": "exact"}[
                system_id[-2:]
            ]
            bits = 64 if output == "exact" else 32
            case = f"Original · 50M u{bits} · {output}"
        else:
            output = {
                "caller_id_100k": "caller ID",
                "minimal_slot_100k": "slot",
                "verified_exact_100k": "checked row",
                "boolean_filter_100k": "boolean",
            }[cat["id"]]
            bits = 32
            case = f"Original P5 · 100K u32 · {output} · hits"
        system["subtitle"] = f"{case} · {system['subtitle']}"
        for run in system["runs"]:
            run.update(
                machine_label=labels[run["machine_id"]],
                system_id=system_id,
                protocol="original" if is_scale else "p5_hits",
                build_boundary=(
                    "source_generation"
                    if system_id.startswith("nbperf")
                    else "original"
                ),
                case_label=case,
                output=output,
                key_bits=bits,
                n_keys=50_000_000 if is_scale else 100_000,
                miss_pct=None if is_scale else 0,
            )
    rows = []
    for mid, receipt in receipts.items():
        if mid == "gpu_sota_competitors":
            continue
        cat.setdefault("protocols", receipt["protocols"])
        label = receipt["machine_label"]
        cat["machines"].append({"id": mid, "label": label, "short": label})
        for item in receipt[cat["id"]]:
            protocol = item["protocol"]
            stage = {"p5_hits": "P5", "p5_mixed50": "P5", "e1": "E1", "p4": "P4"}[
                protocol
            ]
            size = "50M" if item["n_keys"] == 50_000_000 else "100K"
            mix = f"{item['miss_pct']:g}% misses" if item["miss_pct"] else "hits"
            row = dict(
                item,
                environment=receipt["environment"],
                pinned=receipt["pinned"],
                build_boundary={
                    "P5": "build_with_jit_and_layout",
                    "E1": "build_only",
                    "P4": "build_without_permutation_or_layout",
                }[stage],
                source_commit=receipt["commit"],
                case_label=(
                    f"{stage} · {size} u{item['key_bits']} · {item['output']} · {mix}"
                ),
            )
            if "false_positive_rate" in item:
                row["fpr_pct"] = round(item["false_positive_rate"] * 100, 3)
            if not item["is_perfecthash"]:
                row["source_commit_scope"] = "PerfectHash base"
            if item["system_id"].startswith("nbperf"):
                row["build_boundary"] = "source_generation"
                row["notes"] = "Source generation only. Compilation excluded."
            elif item["system_id"].startswith("ptrhash"):
                row["notes"] = receipt["versions"]["PtrHash"]
            elif item["system_id"].startswith("pthash_"):
                row["notes"] = "PTHash " + receipt["versions"]["PTHash"][:8]
            elif item["system_id"] in ("binary_fuse8_100k", "xor8_100k"):
                row["notes"] = "FastFilter " + receipt["versions"]["FastFilter"][:8]
            elif protocol == "p4" and item["system_id"] == "ph_chm01_50m_c2":
                row["notes"] = "Scalar RawDog chain, 100 windows."
            rows.append(row)
    _group_measurements(cat, rows)


def _archived_gpu_run(item: dict[str, Any]) -> dict[str, Any]:
    """Keep different devices, output contracts and timing boundaries distinct."""
    row = item.copy()
    if row["machine_label"] == "NVIDIA H100 PCIe":
        row["machine_id"] = "nvidia-h100-pcie"
    if row["machine_id"] == "nvidia-gb300" and "WSL2" in row.get("environment", ""):
        row["machine_id"] = "nvidia-gb300-workstation"
        row["machine_label"] = "NVIDIA GB300 (Workstation WSL2)"
    protocol = row["protocol"]
    if "output" not in row:
        if protocol in ("mphf", "fixed", "scaling"):
            row["output"] = "slot"
        elif (protocol in ("checked", "sf10") and "pilot" in row["system_id"]) or (
            protocol == "runtime" and row["is_perfecthash"]
        ):
            row["output"] = "checked slot"
        else:
            row["output"] = "checked row"
    count = row["n_keys"]
    size = f"{count // 1_000_000}M" if count % 1_000_000 == 0 else f"{count:,}"
    case = [protocol.upper(), f"{size} u{row['key_bits']}", row["output"]]
    if row.get("input_group"):
        case.append(row["input_group"].replace("_", " "))
    if row.get("misses") is not None:
        row["miss_pct"] = row["misses"] * 100 / row["n_probes"]
        case.append(f"{row['miss_pct']:.2f}% misses" if row["misses"] else "hits")
    if row.get("device_sample"):
        case.append(f"device {row['device_sample']}")
    row["case_label"] = " · ".join(case)
    boundary = row.get("build_boundary", "probe only").replace("_", " ")
    if protocol == "dictionary":
        if row["output"] == "index":
            boundary += ", unchecked index only, no key verification or row storage"
        elif row.get("build_boundary") == "setup":
            boundary += ", resident keys, ready at end of setup"
        elif row.get("build_boundary") == "device_input":
            boundary += ", resident keys, ready time separate"
    if row.get("query_device") == "CPU":
        boundary += ", CPU queries excluded"
    row["notes"] = f"Archive · {boundary}"
    return row


def _add_gpu_measurements(cat: dict[str, Any], archive: dict[str, Any]) -> None:
    cat["method_html"] = (
        "Fleet builds start on device. Link64 measures solving only."
        " Archive rows keep their original revisions. Host return includes"
        " encoding, host export also uploads the table and setup can include"
        " allocations and transfers. Shifted MPHF inputs vary only 32 high bits."
        " H100 PCIe and the HBM3 fleet sample are distinct, as are workstation"
        " and datacenter GB300."
    )
    cat["protocols"] = {
        key: note.replace("Paper 2", "GPU study")
        for key, note in archive["protocols"].items()
    }
    cat["protocols"]["dictionary"] = (
        "Resident 62-bit synthetic integers in u64 words, 10M probes with replacement"
        " for hits. Full key verification and sorted row output. CompactPilot reports"
        " a separate ready time including layout. cuco::static_map is ready at the"
        " end of setup. One construction, one warmup and median of seven synchronized"
        " wall times. Input uploads excluded. Checked bytes include padding."
    )
    cat["protocols"]["dictionary_index"] = (
        "Unchecked index only. Each probe returns a slot without key verification"
        " or row storage. The 10M probes sample hits with replacement from resident"
        " 62-bit synthetic integers in u64 words. Ready time equals build time."
        " One construction, one warmup and median of seven synchronized wall times."
        " Input uploads excluded."
    )
    rows = []
    machines = {}
    for gpu in gpu_receipts():
        mid = gpu["hw_id"]
        label = gpu["gpu_name"]
        machines[mid] = label
        for protocol in ("pilot_mphf", "algebraic_opph", "link64"):
            for item in gpu[protocol]:
                n = item["n_keys"]
                if n < 1_000_000:
                    continue
                link = protocol == "link64"
                family = "Link64" if link else item.get("family", "CompactPilot")
                bits = item.get("key_bits", 32)
                output = "slot" if family == "CompactPilot" else "caller ID"
                stage = {
                    "pilot_mphf": "Pilot",
                    "algebraic_opph": "Algebraic",
                    "link64": "Link64 solve",
                }[protocol]
                rate = item.get("probe_gprobes_s")
                rows.append(
                    {
                        "machine_id": mid,
                        "machine_label": label,
                        "environment": gpu["environment"],
                        "source_commit": gpu["commit"],
                        "system_id": "ph_" + family.lower(),
                        "system": "PerfectHash " + family,
                        "is_perfecthash": True,
                        "protocol": protocol,
                        "case_label": f"{stage} · {n // 1_000_000}M u{bits} · {output}",
                        "output": output,
                        "n_keys": n,
                        "key_bits": bits,
                        "miss_pct": None if link else 0,
                        "bpk": item.get("bpk"),
                        "build_ms": (
                            item["device_ms"]
                            if link
                            else item.get("build_dev_ms", item.get("build_ms"))
                        ),
                        "build_mkeys_s": (
                            item["device_mkeys_s"] if link else item["build_mkeys_s"]
                        ),
                        "build_boundary": "device_solve" if link else "device_input",
                        "probe_gprobes_s": rate,
                        "batch_ns": 1 / rate if rate else None,
                        "notes": (
                            "Fleet · solve only" if link else "Fleet · device input"
                        ),
                        "verified": True,
                    }
                )
    for item in archive[cat["id"]]:
        row = _archived_gpu_run(item)
        machines.setdefault(row["machine_id"], row["machine_label"])
        rows.append(row)
    cat["machines"] = [
        {"id": mid, "label": label, "short": label} for mid, label in machines.items()
    ]
    _group_measurements(cat, rows)


def _flatten_legacy_sota_matrix(explorer: dict[str, Any]) -> list[dict[str, Any]]:
    """Supply both hubs with the same single-observation rows."""
    flat = []
    for cat in explorer["categories"]:
        for system in cat["systems"]:
            for run in system["runs"]:
                flat.append(
                    {
                        "category_id": cat["id"],
                        "is_perfecthash": system["is_perfecthash"],
                        "system_html": system["system_html"],
                        "bpk": system["bpk"],
                        "hardware": run["machine_label"],
                        "batch_ns": run.get("batch_ns"),
                        "chain_ns": run.get("chain_ns"),
                        "cycles": run.get("cycles"),
                        "ipc": run.get("ipc"),
                        "build_mkeys_s": run.get("build_mkeys_s"),
                        "fpr_pct": run.get("fpr_pct"),
                        "notes_html": system["notes_html"],
                        **run,
                    }
                )
    return flat


def _build_foundations() -> list[dict[str, Any]]:
    """Six core research foundations PerfectHash builds upon."""
    return [
        {
            "id": "order-preserving-2graphs",
            "toc_label": "Order-Preserving 2-Graphs",
            "pillar_tag": "Foundation 1 · Direct Ordinal Lookup",
            "subsystem": "Chm01 (CPU), Chm02 (CUDA), Rot31 & TwoEq64",
            "title": "From CHM92 to two-load ordinal lookup and compact slots",
            "citations": [
                {
                    "paper_id": "erdos60",
                    "page": 28,
                    "label": "Erdős & Rényi 1960 (p. 28)",
                },
                {
                    "paper_id": "chm92",
                    "page": 2,
                    "label": "CHM92 (p. 2 · Acyclic 2-Graph)",
                },
                {
                    "paper_id": "mwhc96",
                    "page": 3,
                    "label": "MWHC96 (p. 3 · 3-Graph Tradeoff)",
                },
                {
                    "paper_id": "othello17",
                    "page": 3,
                    "label": "Concise 2017 (p. 3 · Bipartite XOR)",
                },
            ],
            "links": [
                {
                    "label": "Algorithms & Table Layouts",
                    "href": "../user-guide/algorithms/",
                    "external": False,
                },
            ],
            "body_html": (
                "<p>Recent MPHF literature mostly works on moving "
                f"{tip('bpk', 'bits per key')}"
                " from <code>2.6</code> toward the <code>1.4427</code> floor for a slot"
                " the solver chooses. Systems software often needs something else: key"
                " <code>k</code> must return its <strong>position in the build"
                " input</strong>. Putting a <code>32 bits/key</code>"
                " <code>Perm[slot]</code> array behind an arbitrary-slot MPHF adds a"
                " second memory read that cannot start until the first"
                " finishes.</p><p>PerfectHash builds on "
                f"{pdf('chm92', 2, 'Czech, Havas and Majewski (1992)')}"
                ". An "
                f"{tip('order-preserving', 'order-preserving')}"
                " "
                f"{tip('2-graph', '2-graph')}"
                " folds the ordinal into two vertex weights. In Chm01,"
                " <code>(Assigned[v1] + Assigned[v2]) &amp; IndexMask</code>"
                " recovers the ordinal with two independent loads ("
                f"{tip('mlp-mshr', 'MLP = 2')}"
                ") where three-vertex <code>MWHC</code> and <code>VFunc</code> need"
                " three. While the table fits in cache, up to roughly 1M to 10M keys,"
                " that removes a serialized cache hop.</p><p>Three engines now"
                " complement each other. <code>Chm01</code> and <code>Chm02</code> are"
                " the additive two-graphs on CPU and CUDA, at <code>33.6</code> or"
                " <code>67.2 bits/key</code>. <code>Rot31</code> and"
                " <code>TwoEq64</code> keep two loads and change the algebra to"
                " arithmetic modulo <code>2^31 - 1</code>, which can resolve compatible"
                " cycles or bring space down to <code>40.0 bits/key</code>."
                " <code>CompactPilot</code> covers tables too large for either, at"
                " about"
                " <code>2.6 bits/key</code> for a solver-chosen slot. The default"
                " two-graph hash in <code>v1.0</code> is <code>XorShiftMultiplyRX"
                "</code>"
                " with FastRange.</p>"
            ),
        },
        {
            "id": "xor-peeling-mystery",
            "toc_label": "Packed XOR Peeling",
            "pillar_tag": "Foundation 2 · Linear-Time Solver Representation",
            "subsystem": "GraphImpl2 -> GraphImpl3",
            "title": (
                "The XOR-Edge Peeling Detective Story: NetBSD nbperf, Vigna's 2014"
                " Packed Incidence Lists vs. 2016 Sux4J Gaussian Elimination"
            ),
            "citations": [
                {
                    "exhibit_id": "nbperf-xor-and-int32-autopsy",
                    "label": "Code Exhibit · nbperf v1/v2 & Sux4J Autopsy",
                },
                {"paper_id": "iblt11", "page": 7, "label": "IBLT 2011 (p. 7)"},
                {
                    "paper_id": "peeling14",
                    "page": 4,
                    "label": "Belazzougui et al. 2014 (p. 4 · 'The XOR Trick')",
                },
                {
                    "paper_id": "gov16",
                    "page": 6,
                    "label": "GOV 2016 (p. 6 · Sux4J Lazy Gaussian)",
                },
                {
                    "paper_id": "parpeel14",
                    "page": 1,
                    "label": "Parallel Peeling 2014 (p. 1)",
                },
            ],
            "links": [
                {
                    "label": "tpn/nbperf (v1 & v2)",
                    "href": "https://github.com/tpn/nbperf",
                    "external": True,
                },
                {
                    "label": "vigna/Sux4J",
                    "href": "https://github.com/vigna/Sux4J",
                    "external": True,
                },
            ],
            "body_html": (
                f"<p>PerfectHash's original CPU solver (<code>GraphImpl1</code>, 2018)"
                f" used classic linked-list "
                f"adjacency chains. In 2020, <code>GraphImpl2</code> adopted Joerg"
                f" Sonnenberger's clean array-based "
                f"BFS assignment from NetBSD <code>nbperf v1</code> (<code>3.54x</code>"
                f" faster on <code>System32</code>). "
                f"Then in January 2021, Sonnenberger committed <code>graph2.c</code>"
                f" rev 1.5 (<code>nbperf v2</code>), "
                f"replacing linked lists with <code>v-&gt;edges ^= edge;"
                f" ++v-&gt;degree;</code>. When asked by email "
                f"where that idea originated, Sonnenberger recalled seeing it in a"
                f" paper whose title had slipped his mind.</p>"
                f"<p>Tracing the literature pins down both pieces of that lineage:</p>"
                f"<ul>"
                f"<li><strong>Where the {tip('xor-trick', 'XOR incidence trick')} was"
                " formalized for peeling:</strong> "
                + pdf(
                    "peeling14",
                    4,
                    "Belazzougui, Boldi, Ottaviano, Venturini, and Vigna "
                    "(2013/2014, §4.1, p. 4)",
                )
                + " explicitly defined the <code>(degree, xor_endpoints)</code>"
                f" representation for hypergraph MPHF "
                f'peeling, naming it the <em>packed incidence list</em> ("the XOR'
                f' trick") after sum-based listing '
                f"in {pdf('iblt11', 9, 'Invertible Bloom Lookup Tables (2011)')}.</li>"
                f"<li><strong>The Java Gaussian-elimination cousin:</strong> Two years"
                f" later, "
                f"{pdf('gov16', 6, 'Genuzio, Ottaviano, and Vigna (SEA 2016)')} pushed"
                " 3-hypergraphs past the peeling "
                f"threshold via {tip('broadword-swar', 'broadword')}"
                f" {tip('lazy-gaussian', 'lazy Gaussian elimination')} "
                f"over {tip('f3-system', 'F_3')} in <code>Sux4J</code>, trading runtime"
                " query latency (~110-210 ns) "
                f"for ~2.23-bit compactness.</li>"
                f"</ul>"
                f"<p>PerfectHash kept linear-time 2-graph peeling and compressed the"
                f" XOR representation further in "
                f"<code>GraphImpl3</code>: packing <code>(Degree8 &lt;&lt; 24) |"
                f" XorEdge24</code> into a single 32-bit "
                f"word, walking newly exposed degree-1 chains directly in CPU"
                f" registers, recording "
                f"<code>PeeledVertices</code> for bitmap-free reverse assignment, and"
                f" resetting only dirty cache lines.</p>"
            ),
        },
        {
            "id": "hash-primitives",
            "toc_label": "Fast Seeded Mixers",
            "pillar_tag": "Foundation 3 · Word-Level Integer Mixers",
            "subsystem": (
                "Curated Symmetric 6-Hash Family, SplitMix64, Philox"
                " & Opt-In CPU AES"
            ),
            "title": ("From multiply-shift and xorshift to opt-in hardware AES"),
            "citations": [
                {
                    "exhibit_id": "hash-primitives-evolution",
                    "label": "Code Exhibit · 1997-2026 Mixers Compared",
                },
                {
                    "exhibit_id": "perfecthash-curated-6hash",
                    "label": "Code Exhibit · Curated 6-Hash Family",
                },
                {
                    "paper_id": "multiplyshift97",
                    "page": 3,
                    "label": "Dietzfelbinger 1997 (p. 3)",
                },
                {
                    "paper_id": "marsaglia03",
                    "page": 1,
                    "label": "Marsaglia 2003 (p. 1)",
                },
                {
                    "paper_id": "splitmix14",
                    "page": 13,
                    "label": "SplitMix64 2014 (p. 13)",
                },
                {"paper_id": "siphash12", "page": 4, "label": "SipHash 2012 (p. 4)"},
            ],
            "links": [
                {
                    "label": "Hash Functions & Seeds Guide",
                    "href": "../user-guide/hash-functions/",
                    "external": False,
                },
            ],
            "body_html": (
                "<p>Classic MPHF generators (<code>CMPH</code>, <code>nbperf</code>,"
                " early <code>CHD</code>/<code>BDZ</code>) spent 18 to 25 serial "
                f"{tip('arx', 'ARX')}"
                " instructions in Bob Jenkins' <code>lookup2</code>/<code>lookup3"
                "</code>"
                " on every integer lookup, while dynamic hash tables adopted 26-cycle "
                f"{tip('prf', 'keyed SipHash-2-4')}"
                " to defend against hash-flooding inserts. Static perfect hashing has a"
                " friendlier threat model: the entire key set is verified"
                " collision-free"
                " before queries begin.</p><p>PerfectHash builds on "
                f"{pdf('multiplyshift97', 3, 'Dietzfelbinger Multiply-Shift (1997)')}"
                ", "
                f"{pdf('marsaglia03', 1, 'Marsaglia Xorshift (2003)')}"
                ", <code>MurmurHash3</code> and "
                f"{pdf('splitmix14', 13, 'SplitMix64 (2014)')}"
                ", and "
                f"{pdf('philox11', 7, 'Philox (2011)')}"
                ". Two-graph lookups use six curated symmetric mixers of 2 to 5"
                " instructions that lower one-to-one into SIMD lanes;"
                " <code>XorShiftMultiplyRX</code> is the <code>v1.0</code> default."
                " <code>CompactPilot</code> mixes 64-bit keys with"
                " <code>SplitMix64</code>, and GPU <code>Chm02</code> draws candidate"
                " seeds from <code>Philox4x32-10</code>.</p><p>An opt-in CPU path adds"
                " two "
                f"{tip('prewhitened-aes', 'pre-whitened AES rounds')}"
                " for <code>CompactPilot</code> and for long <code>PhString</code>"
                " slices, in the tradition of aHash and GxHash. It produces identical"
                " results on x86, Arm64 and portable C. It stays opt-in because"
                " <code>SplitMix64</code> is what the GPU, WASM and serialized formats"
                " share, and because AES does not help 64-bit keys on every CPU.</p>"
            ),
        },
        {
            "id": "fastrange-vs-modulus",
            "toc_label": "Bipartite FastRange32",
            "pillar_tag": "Foundation 4 · Division-Free Range Reduction",
            "subsystem": "--UseBipartiteGraph --UseFastRange",
            "title": (
                "Eradicating % Prime (CMPH Autopsy) and 4x Power-of-Two Cliffs with"
                " Bipartite Lemire FastRange32"
            ),
            "citations": [
                {
                    "exhibit_id": "cmph-modulus-autopsy",
                    "label": "Code Exhibit · CMPH 2.0 3x-DIV & Wrap Bug",
                },
                {
                    "paper_id": "fastrange19",
                    "page": 2,
                    "label": "Lemire FastRange 2019 (p. 2)",
                },
            ],
            "links": [
                {
                    "label": "tpn/cmph-2.0",
                    "href": "https://github.com/tpn/cmph-2.0",
                    "external": True,
                },
            ],
            "body_html": (
                "<p>Traditional CHM implementations had two options. Integer modulus,"
                " <code>hash % V</code>, allows smooth <code>V = ceil(2.09N)</code>"
                " sizing and pays a roughly 20-cycle <code>div</code> on every leg, as"
                " in <code>CMPH</code> and <code>nbperf</code>. Rounding <code>V</code>"
                " up to a power of two allows a one-cycle mask and hits a <strong>4x"
                " memory cliff</strong> when crossing <code>N = 32,768</code>, where"
                " the"
                " vertex count doubles and the element width doubles with it (<code>128"
                " KiB -&gt; 512 KiB</code>).</p><p>"
                f"{pdf('fastrange19', 2, 'Lemire FastRange32 (2019)')}"
                " across two disjoint "
                f"{tip('bipartite-graph', 'bipartite')}"
                " banks, <code>[0, M1)</code> and <code>[M1, M1 + M2)</code>, removes"
                " both costs. Vertex counts scale smoothly near <code>2.10N</code> with"
                " no division, 2-byte <code>Assigned16</code> tables stay in use up to"
                " <code>65,536</code> keys, and literal key <code>0</code> can never"
                " self-loop.</p><p><code>XorShiftMultiplyRX</code> with FastRange is"
                " the"
                " <code>v1.0</code> default in the Python package, the CLI, the Rust"
                " crate and the WASM SDK. Native automatic sizing applies a"
                " <code>+33</code>-line Bank-2 skew above <code>32 KiB</code> of"
                " Bank 1. WASM defaults to <code>fastrange</code>. Select"
                " <code>fastrange_skew</code> to enable the skew.</p><p>"
                "Classic power-of-two sizing remains available and is a"
                " reasonable choice for small tables where scalar latency is the only"
                " goal, because a plain mask is cheaper than a multiply-high and a few"
                " thousand keys are cache-resident either way.</p>"
            ),
        },
        {
            "id": "bucket-pilot-cuckoo",
            "toc_label": "Skewed Pilot-Cuckoo",
            "pillar_tag": "Foundation 5 · Sub-3-Bit LLC-Escape Tier",
            "subsystem": "CompactPilot (PilotMphf & PilotMphfCuda)",
            "title": (
                "From FCH (1992) to PTHash, PHOBIC, PtrHash, and CompactPilot"
                " (~2.55-2.67 bits/key)"
            ),
            "citations": [
                {"paper_id": "fch90", "page": 8, "label": "FCH 1990/1992 (p. 8)"},
                {"paper_id": "cuckoo01", "page": 2, "label": "Cuckoo 2001 (p. 2)"},
                {"paper_id": "pthash21", "page": 4, "label": "PTHash 2021 (p. 4)"},
                {"paper_id": "phobic24", "page": 5, "label": "PHOBIC 2024 (p. 5)"},
                {"paper_id": "ptrhash25", "page": 4, "label": "PtrHash 2025 (p. 4)"},
            ],
            "links": [
                {
                    "label": "Checked Exact Membership Guide",
                    "href": "../user-guide/checked-lookups/",
                    "external": False,
                },
            ],
            "body_html": (
                "<p>Once key count climbs into the tens or hundreds of millions"
                " (<code>50M-1B</code> keys), a <code>67.2 bpk</code> 2-graph outgrows"
                " L3 cache (<code>420 MB</code> at 50M keys), whereas a compact"
                " 2.67-bit index fits 50M keys in 16.7 MB (within many CPUs'"
                " L3 or GPUs' L2 caches). PerfectHash's <code>CompactPilot</code> tier"
                f" stands directly on {pdf('fch90', 8, 'FCH')},"
                f" {pdf('pthash21', 4, 'PTHash')}, {pdf('phobic24', 5, 'PHOBIC')}, and"
                f" especially {pdf('ptrhash25', 4, 'PtrHash (SEA 2025)')}."
                " It uses skewed heavy-first buckets, uncompressed byte"
                f" {tip('pilot-byte', 'pilots')},"
                f" {tip('cuckoo-eviction', 'bucket-cuckoo eviction')} and"
                f" {tip('d32-prefetch', '32-key software prefetch')}.</p>"
                f"<p>{pdf('ptrhash25', 8, 'PtrHash')} describes plain and"
                f" {tip('elias-fano', 'Elias-Fano')} remaps. CompactPilot uses"
                " a flat <code>uint32_t Remap[]</code> array and integer quadratic"
                " bucket skew. CPU SIMD, WebAssembly and CUDA"
                " <code>device_view</code> kernels can share this layout.</p>"
                "<p>On CPUs, an opt-in path uses two pre-whitened AES rounds"
                " and a tableless pilot mix, <code>((Pilot + 1) * C) | 1</code>."
                " A 128-bit key fits in one AES block. SplitMix64 remains the"
                " portable default for GPU, WASM and PhDict. PtrHash DefaultFast"
                " still leads on several 32- and 64-bit CPU workloads. See"
                " Boundary 3.</p>"
            ),
        },
        {
            "id": "rawdog-jit",
            "toc_label": "RawDog Micro-JITs",
            "pillar_tag": "Foundation 6 · Sub-100 us Direct Code Emission",
            "subsystem": "RawDog Native, WASM & PTX Micro-JIT",
            "title": (
                "From VCODE (1996), LLVM & TPDE (2026) to Zero-Dependency RawDog"
                " Micro-JITs"
            ),
            "citations": [
                {"paper_id": "vcode96", "page": 1, "label": "VCODE 1996 (p. 1)"},
                {"paper_id": "tpde26", "page": 1, "label": "TPDE CGO 2026 (p. 1)"},
                {
                    "exhibit_id": "perfecthash-gpu-and-rawdog-kernels",
                    "label": "Code Exhibit · RawDog Emitter & VA Ring",
                },
            ],
            "links": [
                {
                    "label": "Online Runtime & JIT Guide",
                    "href": "../user-guide/online-jit/",
                    "external": False,
                },
                {
                    "label": "Interactive WASM Live Demo",
                    "href": "../demo/",
                    "external": False,
                },
            ],
            "body_html": (
                "<p>Generic table-driven C functions load seeds, shift counts, masks,"
                " and base pointers out of a runtime struct and dispatch through"
                " a switch or function pointers, adding overhead to hot"
                " L1/L2 batches. LLVM OrcJIT and CUDA NVRTC can specialize the loop,"
                " but compilation can dominate a short run.</p><p>Following"
                f" {pdf('vcode96', 1, 'Engler VCODE (1996)')}'s direct-emission"
                f" philosophy (and echoing {pdf('tpde26', 1, 'TPDE (CGO 2026)')}'s"
                " critique of multi-pass compiler overhead),"
                f" {tip('rawdog-jit', 'RawDog')} emits immediate-specialized machine"
                " loops directly into memory in <strong>15 to 58 &mu;s</strong> on"
                " x86-64 and Arm64, synthesizes ~500-954 byte"
                f" {tip('wasm-simd128', 'WebAssembly SIMD128')} modules in"
                " sub-millisecond time in browsers, and emits direct CUDA PTX without"
                " NVRTC.</p>"
            ),
        },
    ]


def _compose_novel_body(
    problem_html: str,
    hurts_html: str,
    solution_html: str,
    applies_html: str | None = None,
    hurts_label: str = "Why It Hurts",
    solution_label: str = "Our Solution",
    applies_label: str = (
        "What This Applies To &middot; Real-World Key Sets Beyond Textbook Curves"
    ),
) -> str:
    applies_block = (
        '<div class="ph-novel-step ph-novel-step-applies"><span'
        f' class="ph-novel-step-lbl">{applies_label}</span>'
        f"<div>{applies_html}</div></div>"
        if applies_html
        else ""
    )
    return (
        '<div class="ph-novel-arc"><div class="ph-novel-step'
        ' ph-novel-step-problem"><span class="ph-novel-step-lbl">The Problem'
        f' Hit</span><div>{problem_html}</div></div><div class="ph-novel-step'
        f' ph-novel-step-hurts"><span class="ph-novel-step-lbl">{hurts_label}'
        f'</span><div>{hurts_html}</div></div><div class="ph-novel-step'
        f' ph-novel-step-solution"><span class="ph-novel-step-lbl">{solution_label}'
        f"</span><div>{solution_html}</div></div>{applies_block}</div>"
    )


def _build_novel_categories() -> list[dict[str, str]]:
    return [
        {
            "id": "algorithmic",
            "eyebrow": "Part I · Theory, Algebra & Parallel Synchronization",
            "title": "Algorithmic & Mathematical Advancements",
            "toc_group": "Algorithmic & Math",
            "description_html": (
                "Equal-sum cycles in address sets, two Mersenne-prime ordinal solvers,"
                " parallel GPU construction, bank sizing within DTLB reach and"
                " shared-graph prefix probes."
            ),
        },
        {
            "id": "engineering",
            "eyebrow": "Part II · Microarchitecture, Micro-JITs & Parallel Search",
            "title": "Systems, Silicon & Runtime Engineering",
            "toc_group": "Systems & Silicon",
            "description_html": (
                "Measurements and implementations across cache and branch predictors,"
                " SIMD instruction sets, browser sandboxes, GPU memory domains, FPGA,"
                " XDP, memory-mapped tables and Windows unwind directories."
            ),
        },
    ]


def _build_novel() -> list[dict[str, Any]]:
    base_blob = "https://github.com/tpn/perfecthash/blob/4f8e0bb5240ec0c63aa875c32d2ff7d7815cdd4d"
    items: list[dict[str, Any]] = [
        # =====================================================================
        # PART I: ALGORITHMIC & MATHEMATICAL ADVANCEMENTS (6 items)
        # =====================================================================
        {
            "id": "equal-sum-xsmrx",
            "category_id": "algorithmic",
            "toc_label": "Equal-Sum 4-Cycles & XSMRX",
            "badge": "Algorithmic 1 · Seed Algebra & Structured-Key Construction",
            "area": "Structured-Key Acyclicity & Seed Search",
            "title": (
                "Equal-sum four-cycles, odd seeds and XorShiftMultiplyRX on structured"
                " keys"
            ),
            "closest_prior_citations": [
                {
                    "paper_id": "multiplyshift97",
                    "page": 3,
                    "label": "Multiply-shift (p. 3)",
                },
                {
                    "paper_id": "schellbach09",
                    "page": 39,
                    "label": "Schellbach on dense keys (p. 39)",
                },
                {
                    "paper_id": "marsaglia03",
                    "page": 1,
                    "label": "Xorshift (p. 1)",
                },
                {
                    "paper_id": "bip_shockhash24",
                    "page": 4,
                    "label": "Bipartite ShockHash (p. 4)",
                },
                {
                    "exhibit_id": "perfecthash-curated-6hash",
                    "label": "Code Exhibit · Six integer mixers",
                },
            ],
            "source_links": [
                {
                    "label": "include/PerfectHash/PerfectHash.h",
                    "url": f"{base_blob}/include/PerfectHash/PerfectHash.h",
                },
                {
                    "label": "src/PerfectHash/GraphAvxHash.hpp",
                    "url": f"{base_blob}/src/PerfectHash/GraphAvxHash.hpp",
                },
                {
                    "label": "src/PerfectHashCuda/FixedSeed1Contraction.cu",
                    "url": f"{base_blob}/src/PerfectHashCuda/FixedSeed1Contraction.cu",
                },
                {
                    "label": "src/PerfectHash/Graph.c",
                    "url": f"{base_blob}/src/PerfectHash/Graph.c",
                },
                {
                    "label": "src/PhTelemetry/WinHookPdata.c",
                    "url": f"{base_blob}/src/PhTelemetry/WinHookPdata.c",
                },
            ],
            "problem_html": (
                "<p>Textbook analyses assume keys behave like uniform random integers."
                " Virtual addresses, RVAs, heap pointers, file offsets and subnet"
                " blocks"
                " do not. They share high-bit prefixes, snap low bits to <code>16"
                " B</code>, <code>64 B</code> or <code>4 KiB</code> grids, and advance"
                " in short arithmetic strides. Such sets are full of "
                f"{tip('additive-energy', 'equal-sum quadruples')}"
                " with <code>k1 + k2 == k3 + k4</code>.</p><p>With Dietzfelbinger's"
                " single-multiply <code>MultiplyShiftRX</code>, classic power-of-two"
                " solving took <code>31,956</code> attempts on"
                " <code>HologramWorld-31016</code>. A 20M-trial measurement on 4x"
                " NVIDIA"
                " B300 puts the solve ratio at <code>1 in 33,453</code>. On the"
                " 283K-key"
                " <code>msedge-283263</code> set, <code>209M</code> unbiased random"
                " draws found nothing. Fixed-<code>Seed1</code> contraction later found"
                " 7 verified solutions in <code>19.33B</code> candidates, a conditional"
                " rate of <code>1 in 2.76 billion</code>.</p>"
            ),
            "hurts_html": (
                "<p>Multiplication modulo <code>2^32</code> preserves equal sums."
                " Without a carry across a bucket boundary, each leg preserves the"
                " bucket sum too. That makes the coincidences needed for an "
                f"{tip('equal-sum-4cycle', 'equal-sum four-cycle')}"
                " much more likely. The measured rate scales as <code>1/B^2</code> for"
                " <code>B</code> buckets per leg. Dietzfelbinger and Schellbach (SODA"
                " 2009) studied related failures for cuckoo hashing on dense key"
                " sets.</p><p>Moving to tight FastRange banks raises the estimated"
                " density by 4x on HologramWorld and 12.4x on msedge. Odd multipliers"
                " have another trap. Every odd seed maps <code>0x80000000</code> to"
                " itself modulo <code>2^32</code>. In a single vertex space with equal"
                " shifts, that key always self-loops.</p>"
            ),
            "solution_html": (
                "<p>One right-xorshift before the odd multiply, <code>(Key ^ (Key"
                " &gt;&gt; Shift)) * OddSeed</code>, mixes the <code>GF(2)</code> and"
                " integer rings and disrupts the additive structure ("
                f"{tip('cross-ring-mixing', 'cross-ring mixing')}"
                "). It costs one to two cycles per leg. The measured solve rates for"
                " the"
                " two fixtures range from <code>1 in 1.7</code> to <code>1 in"
                " 4.6</code>. <code>XorShiftMultiplyRX</code> with FastRange is the"
                " <code>v1.0</code> default in the Python package, CLI, Rust crate and"
                " WASM SDK.</p><p>The same family holds up outside two-graphs. The"
                " Windows hook agent's bucket-pilot tables in"
                " <code>WinHookPdata.c</code> hash unwind RVAs with scalar 64-bit"
                " <code>XorShiftMultiplyRX</code> at both levels. On 64 stress sets of"
                " 2,048 page-aligned RVAs with varying high address bits, it solved"
                " <code>64/64</code> on the first attempt. <code>MultiplyShiftR</code>"
                " solved <code>0/64</code> within the same <code>32 &times; 4,096"
                "</code>"
                " attempt budget.</p><p>When the single-multiply kernel is still wanted"
                " for its two operations per leg, three steps keep it reachable."
                " Normalize seeds to "
                f"{tip('odd-multiplier', 'odd multipliers')}"
                " with an alternating singly-even leg, which avoids the "
                f"{tip('fixed-point-80000000', '0x80000000 fixed point')}"
                ". A decoupled <code>O(K1 + K2)</code> "
                f"{tip('c2-sieve', 'c2 histogram sieve')}"
                " ranks legs in L1 before any graph is built. Fixed-<code>Seed1</code>"
                " contraction then collapses a low-collision first leg into about 32K"
                " spanning-star pairs.</p><p>With early rejection, candidates check"
                " about 1,830 pairs on average, and 4x NVIDIA B200 sustain"
                " <code>24.9M</code> candidates per second. The production <code>Chm02"
                " --UseFixedSeed1Contraction</code> run solved"
                " <code>msedge-283263</code> end to end in <code>26.4 s</code>. That is"
                " four datacenter GPUs to save about <code>0.010 ns/key</code> of"
                " vertex"
                " hashing (<code>0.043</code> against <code>0.053 ns/key</code> on"
                " AVX-512), which is why <code>XorShiftMultiplyRX</code> is the"
                " default.</p><p>Marsaglia's xorshift and the MurmurHash3 and"
                " SplitMix64"
                " finalizers precede the mixer. Bipartite ShockHash also screens seed"
                " pools. Here the "
                f"{tip('c2-sieve', 'c2 score')}"
                " counts colliding pairs per leg. On HologramWorld it raised the"
                " observed success rate 20.1x. The table gives empirical rates and"
                " geometric budgets assuming independent draws at each rate.</p><table"
                ' class="ph-mini-table"><thead><tr><th>Dataset &amp; Layout</th>'
                "<th>Hash"
                " &amp; Mode</th><th>Solve Ratio p</th><th>Solve"
                " Odds</th><th>N_99.9%</th></tr></thead><tbody><tr><td>"
                "<code>HologramWorld-31016</code> Pow2</td><td><code>MultiplyShiftR"
                "</code> (raw / odd)</td><td><code>0.00044%</code> / <code>0.00169%"
                "</code></td><td><code>1 in 224,774</code> / <code>1 in 59,011</code>"
                "</td><td><code>1.55M</code> / <code>408K</code></td></tr><tr><td>"
                "<code>HologramWorld-31016</code> Pow2</td><td><code>MultiplyShiftRX"
                "</code> (odd / c2 sieve)</td><td><code>0.00299%</code> / <code>0.0601%"
                "</code></td><td><code>1 in 33,453</code> / <code>1 in 1,663</code>"
                "</td><td><code>231K</code> / <code>11.5K</code></td></tr><tr><td>"
                "<code>HologramWorld-31016</code> FastRange</td><td>"
                "<code>Mulshrolate4RX</code> / <code>XorShiftMultiplyRX</code></td><td>"
                "<code>0.00053%</code> / <code>26.85%-31.65%</code></td><td><code>1 in"
                " 188,725</code> / <code>1 in 3.2-3.7</code></td><td><code>1.30M</code>"
                " / <code>19-23</code></td></tr><tr><td><code>msedge-283263</code> Pow2"
                "</td><td><code>MultiplyShiftRX</code> (Fixed-<code>Seed1</code>)</td>"
                "<td><code>3.62e-10</code></td><td><strong>1 in 2.76 billion</strong>"
                "</td><td><code>19.1B</code></td></tr><tr><td><code>msedge-283263"
                "</code> Pow2 / FastRange</td><td><code>XorShiftMultiplyRX</code></td>"
                "<td><code>58.10%</code> / <code>25.25%-29.78%</code></td><td><code>1"
                " in 1.7</code> / <code>1 in 3.4-4.0</code></td><td><code>8</code> / "
                "<code>20-24</code></td></tr></tbody></table>"
            ),
            "applies_html": (
                '<p class="ph-applies-intro">When keys share prefixes, alignment or'
                " local strides, test <code>XorShiftMultiplyRX</code>:</p><div"
                ' class="ph-applies-grid"><div class="ph-applies-item"><strong>Virtual'
                " Addresses &amp; Code PCs</strong><span>JIT code-cache maps, profiler"
                " &amp; stack-unwinder program counters, shared-library symbol offsets,"
                " and binary relocation tables.</span></div><div"
                ' class="ph-applies-item"><strong>Heap, Slab &amp; Arena'
                " Pointers</strong><span>Live object pointers from size-class"
                " allocators"
                " (<code>jemalloc</code>, <code>mimalloc</code>, <code>tcmalloc"
                "</code>),"
                " ECS game pools, and compiler AST/IR arenas.</span></div><div"
                ' class="ph-applies-item"><strong>GPU Buffers &amp; Paged'
                " KV-Caches</strong><span>CUDA device tensor slice addresses, LLM"
                " paged-attention KV-cache block pointers, and bindless descriptor"
                ' handles.</span></div><div class="ph-applies-item"><strong>Storage,'
                " Columnar &amp; Mmap Offsets</strong><span><code>mmap</code> record"
                " byte offsets, Parquet/Arrow/Lance page &amp; row-group offsets,"
                " B-tree"
                " page IDs, and <code>4 KiB</code> LBAs.</span></div><div"
                ' class="ph-applies-item"><strong>Network Prefixes &amp; Hardware'
                " MMIO</strong><span>Allocated IPv4/IPv6 CIDR subnet blocks, BGP route"
                " prefixes, VLAN flow keys, and strided PCIe BAR / MMIO register"
                ' maps.</span></div><div class="ph-applies-item"><strong>Composite IDs'
                " &amp; Quantized Ticks</strong><span>Bit-packed <code>(shard &lt;&lt;"
                " k) | seq</code> primary keys, order-book price-tick ladders, and"
                " fixed-cadence sensor timestamps.</span></div></div>"
            ),
            "code_sample": {
                "title": "XorShiftMultiplyRX: 3 scalar / 3 native SIMD ops per leg",
                "lang_badge": "C11 / AVX-512 / NEON / WASM SIMD128",
                "code": (
                    "static inline uint32_t XorShiftMultiplyRxFastRange(\n    uint32_t"
                    " Key, uint32_t OddSeed, unsigned Shift, uint32_t BankSize)\n{\n   "
                    " const uint32_t Mixed = (Key ^ (Key >> Shift)) * (OddSeed | 1u);\n"
                    "    return (uint32_t)(((uint64_t)Mixed * (uint64_t)BankSize) >>"
                    " 32);\n}"
                ),
            },
            "impact": {
                "contract_label": (
                    "First draws on HologramWorld and msedge across four" " layouts"
                ),
                "claimed_html": (
                    "MSR, MSRX and the two Mulshrolate variants produced 0 forests in"
                    " 320"
                    " draws. Equal-sum witnesses appeared in 319 failures."
                ),
                "rerun_html": (
                    "XSMRX and MXSMRX gave 64 forests in 160 draws. Ten of the 96"
                    " failures"
                    " contained an equal-sum witness."
                ),
                "perfecthash_html": (
                    "AVX-512 vertex hashing cost 0.053 ns/key for XSMRX versus 0.043"
                    " for"
                    " MSRX. On 13,637 OS binary tables, solving was 26.8x faster at"
                    " 4.15"
                    " draws per table."
                ),
            },
        },
        {
            "id": "mersenne31-rot31-twoeq64",
            "category_id": "algorithmic",
            "toc_label": "Rot31 & TwoEq64 (Mersenne-31)",
            "badge": "Algorithmic 2 · Order-Preserving Algebra Over a Mersenne Prime",
            "area": "PerfectHashAlgebraic (Shared CPU and CUDA)",
            "title": "Rot31 and TwoEq64 over the Mersenne prime 2³¹ - 1",
            "closest_prior_citations": [
                {
                    "exhibit_id": "perfecthash-algebraic-rot31-twoeq64",
                    "label": "Code Exhibit · Rot31 & TwoEq64",
                },
                {
                    "paper_id": "chm97",
                    "page": 125,
                    "label": "CHM · Theorem 6.11 (p. 125)",
                },
                {
                    "paper_id": "hm93",
                    "page": 8,
                    "label": "Havas & Majewski · Theorem 5 (p. 8)",
                },
                {
                    "paper_id": "dp08",
                    "page": 13,
                    "label": "Dietzfelbinger & Pagh · Theorem 11 (p. 13)",
                },
                {
                    "paper_id": "dw19block",
                    "page": 4,
                    "label": "Two-block retrieval (p. 4)",
                },
                {
                    "paper_id": "psw96",
                    "page": 3,
                    "label": "3-core threshold (p. 3)",
                },
                {
                    "paper_id": "eg07",
                    "page": 8,
                    "label": "Newton identities (p. 8)",
                },
            ],
            "source_links": [
                {
                    "label": "include/PerfectHash/PerfectHashAlgebraic.h",
                    "url": f"{base_blob}/include/PerfectHash/PerfectHashAlgebraic.h",
                },
                {
                    "label": "src/PerfectHashAlgebraic/AlgebraicRot31.h",
                    "url": f"{base_blob}/src/PerfectHashAlgebraic/AlgebraicRot31.h",
                },
                {
                    "label": "src/PerfectHashAlgebraic/AlgebraicTwoEq64.h",
                    "url": f"{base_blob}/src/PerfectHashAlgebraic/AlgebraicTwoEq64.h",
                },
                {
                    "label": "include/PerfectHash/PerfectHashAlgebraicCuda.h",
                    "url": (
                        f"{base_blob}" "/include/PerfectHash/PerfectHashAlgebraicCuda.h"
                    ),
                },
            ],
            "problem_html": (
                "<p>Given a member key, return its position in the input. An additive"
                " CHM solver accepts a forest because every labeling then works. At"
                " 2.10"
                " vertices per key, only about 30% of draws are forests in the "
                f"{pdf('chm92', 6, 'equal-bank random model')}"
                ". Each failed draw costs another pass. The 32-bit table occupies 67.2"
                " bits/key, or 420 MB for 50M keys.</p><p>Some cycles allow a"
                " particular"
                " labeling. In a bipartite graph without parallel edges, zero"
                " alternating sum modulo the label count on each basis cycle suffices"
                " under the hypotheses of "
                f"{pdf('hm93', 8, 'Havas and Majewski (1993), Theorem 5, p. 8')}"
                " and "
                f"{pdf('chm97', 125, 'CHM97, Theorem 6.11, p. 125')}"
                ". What if the edge equation itself could determine the free value in a"
                " component?</p>"
            ),
            "hurts_html": (
                "<p>A compact slot map such as <code>CompactPilot+Row</code> fetches"
                " the"
                " prescribed row after computing the slot. That dependency matters when"
                " the table fits in cache. Three-vertex retrieval can save space, but"
                " each lookup reads three cells. Both solvers below read two words"
                " independently and return the build ordinal. Callers must check"
                " membership separately.</p>"
            ),
            "solution_html": (
                "<p>Both CPU and CUDA use <code>P = 2^31 - 1</code>. A 31-bit rotation"
                " by <code>K</code> multiplies a canonical residue by <code>2^K</code>"
                " modulo <code>P</code>. The all-ones pattern must reduce to zero. "
                f"{tip('mersenne-31-rot31', 'Rot31')}"
                " assigns each key a rotation from 1 through 30 and computes"
                " <code>Rot31(G[a], K) - G[b]</code>. Paths compose to affine"
                " maps.</p><p>Of 31 possible net shifts around a cycle, 30 force a"
                " unique root. Zero shift requires zero residual. This counts shifts,"
                " without assuming equal likelihood. All forced values in a component"
                " must agree. Aspvall and Shiloach (1980) studied two-variable"
                " equations. Here concurrent union-find packs a 28-bit parent, 5-bit"
                " shift and 31-bit offset into one atomic word. All 60,000 CPU and GPU"
                " executions on 10,000 cyclic graphs agreed with an independent"
                " oracle.</p><p>"
                f"{tip('twoeq64-peeling', 'TwoEq64')}"
                " packs two residues <code>(A, B)</code> into a 64-bit bucket. A key"
                " with slope <code>S</code> returns <code>(A1 + A2) + S * (B1 +"
                " B2)</code> modulo <code>P</code>. Two distinct slopes give"
                " independent"
                " equations at a degree-two bucket. At 0.70 or 0.625 buckets/key that"
                " costs 44.8 or 40.0 bits/key. Rot31 retains 67.2 bits/key.</p>"
                "<p>Rot31 supports at most <code>2^28 - 1</code> vertices."
                " TwoEq64 accepts up to <code>2^31 - 2</code> keys. Both return the"
                " input ordinal. Each uses one 64-bit multiply-mix and two"
                " multiply-high reductions for the endpoints. Rot31 uses another"
                " multiply-high reduction to select a rotation from 1 through 30."
                " A nonmember can produce any residue below P.</p><p>The"
                " builder alternates banks, peeling degrees one and two. Each bucket"
                " keeps a count, sum and sum of squares of incident ordinals. At degree"
                " two, <code>2(x² + y²) - (x + y)² = (x - y)²</code> recovers the pair"
                " without adjacency lists. "
                f"{pdf('eg07', 8, 'Eppstein and Goodrich (2007)')}"
                " use Newton identities for straggler recovery.</p><p>"
                "Dietzfelbinger and Pagh (2008) describe weighted finite-field"
                " retrieval in "
                f"{pdf('dp08', 13, 'Theorem 11, eq. (7), p. 13')}"
                ". Aumüller, Dietzfelbinger"
                " and"
                " Rink (ESA 2009) studied partitioning. "
                f"{pdf('dw19block', 4, 'Dietzfelbinger and Walzer (STACS 2019)')}"
                " describe a two-block row. Their assumptions do not give a success"
                " bound for this slope distribution.</p><p>An empty 3-core is"
                " necessary."
                " The simple random graph threshold of "
                f"{pdf('psw96', 3, 'Pittel, Spencer and Wormald (1996)')}"
                " corresponds to about 0.597 buckets/key, a reference for this"
                " bipartite"
                " experiment. Across an 8,750-trial sweep, at 1.25 cells/key both 12-"
                " and 16-bit slopes solved 100% of sampled empty-core graphs on the"
                " first seed (200/200 at 100K and 50/50 at 1M per width).</p><p>The"
                " minimal counterexample has keys <code>{0, 207}</code>, base seed 0"
                " and"
                " four buckets per bank. Both edges select endpoints (1, 7) and two-bit"
                " slope 3. The same left-hand side would have to equal both 0 and 1."
                " The"
                " 3-core is empty, yet no assignment exists. With 16-bit slopes the"
                " pair"
                " solves.</p>"
            ),
            "code_sample": {
                "title": "Two loads per lookup, arithmetic modulo P = 2^31 - 1",
                "lang_badge": "Lookup equations · schematic",
                "code": (
                    "// Arithmetic modulo 2^31 - 1, with key-derived rotation and"
                    " slope.\n"
                    "Rot31Index = Rot31(G[Vertex1], Rotation) - G[Vertex2];\n"
                    "\n"
                    "Bucket1 = Table[Vertex1];\n"
                    "Bucket2 = Table[Vertex2];\n"
                    "TwoEq64Index = (Bucket1.A + Bucket2.A) +\n"
                    "               Slope * (Bucket1.B + Bucket2.B);"
                ),
            },
            "impact": {
                "contract_label": (
                    "Resident 32-bit keys · build wall time and member" " probes"
                ),
                "claimed_html": (
                    "On B200 at 1M keys, CompactPilot+Row reached 117.8 Gprobes/s. Two"
                    " independent reads gave 128.4 for Rot31 and 129.0 for"
                    " TwoEq64-1.25. At"
                    " 50M the row map led, 61.4 versus 29.3 and 35.4."
                ),
                "rerun_html": (
                    "RTX 5080, 50M resident keys<br>Rot31 <strong>41.9"
                    " ms</strong><br>TwoEq64-1.40 <strong>91.8 ms</strong>"
                    "<br>TwoEq64-1.25"
                    " <strong>102.5 ms</strong>"
                ),
                "perfecthash_html": (
                    'In the separate <a href="../benchmarks/#tab=gpu">GPU fleet</a>,'
                    " Rot31"
                    " built 50M keys in <strong>5.47 ms</strong> on B200, <strong>4.78"
                    " ms</strong> on B300 and <strong>5.73 ms</strong> on GB300. Host"
                    " input"
                    " includes staging and costs more."
                ),
            },
        },
        {
            "id": "gpu-chm02-peeling",
            "category_id": "algorithmic",
            "toc_label": "Link64 Union-Find & GPU Peeling",
            "badge": "Algorithmic 3 · Lock-Free GPU Two-Graph Construction",
            "area": "CUDA Chm02 Order-Preserving Solver",
            "title": "Link64 weighted union-find, fixed-bank retries and GPU peeling",
            "closest_prior_citations": [
                {
                    "exhibit_id": "perfecthash-gpu-and-rawdog-kernels",
                    "label": "Code Exhibit · GPU kernels & RawDog VA ring",
                },
                {
                    "paper_id": "tarjan79",
                    "page": 1,
                    "label": "Path compression (p. 1)",
                },
                {
                    "paper_id": "no03",
                    "page": 11,
                    "label": "Integer offsets (p. 11)",
                },
                {
                    "paper_id": "no05",
                    "page": 5,
                    "label": "Proof production (p. 5)",
                },
                {
                    "paper_id": "jt16",
                    "page": 6,
                    "label": "Concurrent linking (p. 6)",
                },
                {
                    "paper_id": "connectit21",
                    "page": 35,
                    "label": "ConnectIt (p. 35)",
                },
                {
                    "paper_id": "peeling14",
                    "page": 4,
                    "label": "Packed incidence (p. 4)",
                },
                {
                    "paper_id": "parpeel14",
                    "page": 1,
                    "label": "Parallel peeling (p. 1)",
                },
            ],
            "source_links": [
                {
                    "label": "src/PerfectHashCuda/Graph.cu",
                    "url": f"{base_blob}/src/PerfectHashCuda/Graph.cu",
                },
                {
                    "label": "src/PerfectHashCuda/Link64.cu",
                    "url": f"{base_blob}/src/PerfectHashCuda/Link64.cu",
                },
                {
                    "label": "src/PerfectHashCuda/Link64Contraction.cu",
                    "url": f"{base_blob}/src/PerfectHashCuda/Link64Contraction.cu",
                },
            ],
            "problem_html": (
                "<p>A two-graph table is solved when every key's two vertices hold"
                " values that sum to the key's index. The classic route proves the"
                " graph"
                " acyclic by peeling degree-one vertices round by round, then assigns"
                " in"
                " reverse peel order. On a GPU a round can require grid-wide"
                " synchronization, the round count follows the longest path, and the"
                " reverse pass needs the peel order stored.</p><p>Peeling also needs a"
                " degree and an incidence value updated together. The CPU XOR trick of "
                f"{pdf('peeling14', 4, 'Belazzougui et al. (2014)')}"
                " does that sequentially. GPUs have no fused add-and-XOR atomic, so a"
                " parallel peeler must coordinate both updates.</p>"
            ),
            "hurts_html": (
                "<p>High-degree vertices make threads retry competing updates. A late"
                " cycle can waste most of a peel, and the next seed starts over. Even a"
                " much faster kernel can leave host staging, synchronization and"
                " retries"
                " as the main costs of a synchronous call.</p>"
            ),
            "solution_html": (
                "<p>The default <code>Chm02</code> solver, "
                f"{tip('link64-wuf', 'Link64')}"
                ", negates the potential on Bank B, so each ordinal satisfies "
                "<code>P(a)"
                " - P(b) = i</code>. One 64-bit word holds the parent plus one and a"
                " 32-bit potential difference. A zero word denotes a root. A"
                " device-scope compare-and-swap links the larger root under the"
                " smaller."
                " Failed links retry both walks. Equal roots signal a"
                " cycle.</p><p>Parents strictly decrease and a linked word never"
                " returns"
                " to zero. On the direct bipartite graph the smaller root always"
                " belongs"
                " to Bank A, so Bank B vertices have no children. One kernel resolves A"
                " by walking paths. A second reads one link and the finished A value"
                " for"
                " each B vertex. The stream orders the kernels. Neither pass needs an"
                " internal barrier.</p><p>For small graphs the screen tests candidates"
                " in shared memory. After two failed worker draws on at least 4M keys,"
                " eligible two-bank first-winner searches can hold Bank A fixed."
                " Subtracting successive equations at each A vertex replaces a group of"
                " <code>d</code> edges with <code>d - 1</code> differences on B."
                " Keeping"
                " loops and parallel edges preserves cycle rank. A winning draw replays"
                " the full graph.</p><p>Canonical output sets the greatest original"
                " leaf"
                " in each nontrivial tree to zero, matching the ascending"
                " <code>Chm01</code> peel on all <strong>16,291/16,291</strong> modeled"
                " forests. A hot-key profile may choose another zero.</p><p>The"
                " retained"
                " <code>Graph.cu</code> peeler supports diagnostics and validation."
                " Packing a degree and modular edge sum allows one "
                f"{tip('l2-rop-atomic', 'atomic addition')}"
                " per incidence. A <code>k</code>-bit degree field needs <code>2N &lt;"
                " 2^k</code> if loops count twice. Disjoint banks or screened loops"
                " need"
                " only <code>N &lt; 2^k</code> for that field.</p><p>"
                f"{pdf('tarjan79', 1, 'Tarjan (1979)')}"
                " accumulated path products. Nieuwenhuis and Oliveras describe "
                f"{pdf('no03', 11, 'integer offsets (2003)')}"
                " and "
                f"{pdf('no05', 5, 'proof production (2005)')}"
                ". "
                f"{pdf('jt16', 6, 'Jayanti and Tarjan (2016)')}"
                " studied randomized concurrent linking. "
                f"{pdf('connectit21', 35, 'ConnectIt')}"
                " compares multicore connectivity algorithms. Link64 combines ordered"
                " linking with ordinal differences and the two-bank resolve.</p>"
            ),
            "code_sample": {
                "title": (
                    "Retained GPU peeling path · packed degree and" " modular edge sum"
                ),
                "lang_badge": "CUDA C++17 · cuda::atomic_ref<uint64_t> L2 ROP",
                "code": (
                    "// Packed 64-bit vertex state: bits [63:32] = mod-2^32 sum of"
                    " incident Edge IDs,\n"
                    "//                             bits [31:0]  = live vertex Degree."
                    "\n"
                    "using DeviceAtomic64 = cuda::atomic_ref<uint64_t,"
                    " cuda::thread_scope_device>;\n"
                    "\n"
                    "__device__ __forceinline__ uint64_t PackEdgeIncidence(uint32_t"
                    " Edge)\n"
                    "{\n"
                    "    return (static_cast<uint64_t>(Edge) << 32) | 1ULL;\n"
                    "}\n"
                    "\n"
                    "// 1. Insert edge: one 64-bit fetch_add increments Degree [31:0]"
                    " and adds Edge to [63:32].\n"
                    "__device__ __forceinline__ void GraphCuAddEdge(\n"
                    "    uint64_t *Vertices, uint32_t Vertex, uint32_t Edge)\n"
                    "{\n"
                    "    DeviceAtomic64(Vertices[Vertex]).fetch_add(\n"
                    "        PackEdgeIncidence(Edge), cuda::memory_order_relaxed);\n"
                    "}\n"
                    "\n"
                    "// 2. Peel leaf edge from neighbor: one 64-bit fetch_sub"
                    " decrements Degree and subtracts\n"
                    "//    Edge without borrowing across bit 32. When Degree drops 2 ->"
                    " 1, bits [63:32] hold\n"
                    "//    the neighbor's sole remaining Edge ID directly.\n"
                    "__device__ __forceinline__ bool GraphCuPeelNeighbor(\n"
                    "    uint64_t *Vertices, uint32_t Neighbor, uint32_t Edge, uint32_t"
                    " *OutNextLeafEdge)\n"
                    "{\n"
                    "    const uint64_t Delta = PackEdgeIncidence(Edge);\n"
                    "    const uint64_t NewState ="
                    " DeviceAtomic64(Vertices[Neighbor]).fetch_sub(\n"
                    "        Delta, cuda::memory_order_relaxed) - Delta;\n"
                    "\n"
                    "    if (static_cast<uint32_t>(NewState) == 1u) {\n"
                    "        *OutNextLeafEdge = static_cast<uint32_t>(NewState >> 32);"
                    "\n"
                    "        return true;\n"
                    "    }\n"
                    "    return false;\n"
                    "}"
                ),
            },
            "impact": {
                "contract_label": (
                    "Chm02 versus Graph.cu peeling · paired RTX 5080" " runs"
                ),
                "claimed_html": (
                    "At 100K and 50M keys across 32- and 64-bit inputs, Link64 was"
                    " <strong>2.67x-2.78x</strong> faster by summed CUPTI kernel time"
                    " and"
                    " <strong>1.02x-1.05x</strong> by synchronous host API wall time."
                ),
                "rerun_html": (
                    "At 50M, Bank-A contraction sped up repeated forest tests by"
                    " <strong>1.17x</strong> at 8 draws and <strong>1.54x</strong> at"
                    " 16,"
                    " including setup. It lost at 1-4 draws. All draws ran even after a"
                    " success."
                ),
                "perfecthash_html": (
                    "Standalone 10M device solves in the fleet took <strong>0.640"
                    " ms</strong> on B200, <strong>0.598 ms</strong> on B300 and"
                    " <strong>0.675 ms</strong> on GB300. These exclude host transfers."
                ),
            },
        },
        {
            "id": "pilot-mphf-cuda",
            "category_id": "algorithmic",
            "toc_label": "Dual-atomicMin GPU Cuckoo",
            "badge": "Algorithmic 4 · Transactional GPU Cuckoo",
            "area": "PilotMphfCuda (~2.67 bits/key)",
            "title": (
                "Snapshot Propose-Commit Dual-atomicMin GPU Bucket-Cuckoo Solver &"
                " Monotone Integer Skew"
            ),
            "closest_prior_citations": [
                {
                    "paper_id": "phobic24",
                    "page": 11,
                    "label": "Closest: PHOBIC-GPU 2024 (p. 11)",
                },
                {
                    "paper_id": "ptrhash25",
                    "page": 4,
                    "label": "Closest: CPU PtrHash 2025 (p. 4)",
                },
                {
                    "paper_id": "simdrecsplit23",
                    "page": 1,
                    "label": "Closest: GpuRecSplit 2023 (p. 1)",
                },
            ],
            "source_links": [
                {
                    "label": "src/PerfectHashCuda/PilotMphfCuda.cu",
                    "url": f"{base_blob}/src/PerfectHashCuda/PilotMphfCuda.cu",
                },
            ],
            "problem_html": (
                "<p>CPU <code>PtrHash</code> achieves compact 8-bit pilots by allowing"
                " heavy buckets to evict already-placed victim buckets via sequential"
                " cuckoo chains.</p>"
                "<p>Parallelizing multi-key bucket cuckooing across GPU thread blocks"
                " naively causes <strong>partial-bucket tearing</strong>: Block A"
                " evicts key 1 of Victim V while Block B simultaneously evicts key 3"
                " of Victim V, corrupting the slot ownership map. To avoid this,"
                " <code>PHOBIC-GPU</code> disables cuckoo eviction completely on"
                " GPUs.</p>"
            ),
            "hurts_html": (
                "<p>Without cuckoo displacement, tail buckets at 98%+ table occupancy"
                " must search geometrically many brute-force pilot values, capping"
                " <code>PHOBIC-GPU</code> at ~36-86 Mkeys/s (barely faster than a"
                " multi-core CPU).</p>"
            ),
            "solution_html": (
                "<p>We designed a lock-free"
                f" {tip('dual-atomicmin', '2-phase dual-domain atomicMin protocol')}:"
                " against an immutable round snapshot, unplaced buckets search up to"
                " 256 8-bit pilots (preferring eviction-free candidates before"
                " scoring evicting pilots) and stake packed"
                " <code>((RoundLimit - Round) &lt;&lt; 18) | (Bucket - First)</code>"
                " <code>atomicMin</code> claims across <em>both</em> target slots"
                " <code>[0, S)</code> and whole victim bucket IDs"
                " <code>[S, S + B)</code> so later rounds supersede stale claims"
                " without a device-wide clear.</p>"
                "<p>A bucket commits its pilot iff it wins every slot and victim"
                " claim atomically, paired with a nondecreasing pure-integer"
                " quadratic skew (<code>Sq - (Sq &gt;&gt; 2) + (Rem &gt;&gt;"
                " 2)</code>) so one <code>cub::DeviceRadixSort</code> builds CSR"
                " buckets directly.</p>"
            ),
            "code_sample": {
                "title": (
                    "Dual-domain atomicMin reservation (slots [0, S) + victims [S, S"
                    " + B))"
                ),
                "lang_badge": "CUDA C++17 · PilotMphfCuda.cu",
                "code": (
                    "// Phase 1 (Propose): stake round-stamped atomicMin claims on"
                    " target slots and victims\nconst uint32_t ClaimWord ="
                    " ((RoundLimit - Round) << 18) | (Bucket - First);\nfor (uint32_t"
                    " Index = 0; Index < BucketSize; ++Index) {\n    const uint32_t"
                    " Slot = TargetSlot[Index];\n    atomicMin(&Claims[Slot],"
                    " ClaimWord);\n    if (Evict) {\n        uint32_t Victim ="
                    " EMPTY_BUCKET;\n        if (Owner[Slot] != EMPTY_BUCKET) {\n      "
                    "      Victim = First + (Owner[Slot] & BucketMask);\n           "
                    " atomicMin(&Claims[TotalSlots + Victim], ClaimWord);\n        }\n "
                    "       VictimId[Index] = Victim;\n    }\n}\n\n// Phase 2 (Commit,"
                    " after grid sync): commit pilot only if every staked claim was"
                    " won\nbool WonAllClaims = true;\nfor (uint32_t Index = 0; Index <"
                    " BucketSize; ++Index) {\n    const uint32_t Slot ="
                    " TargetSlot[Index];\n    WonAllClaims &= (Claims[Slot] =="
                    " ClaimWord);\n    if (Evict && VictimId[Index] != EMPTY_BUCKET)"
                    " {\n        WonAllClaims &= (Claims[TotalSlots + VictimId[Index]]"
                    " == ClaimWord);\n    }\n}"
                ),
            },
            "impact": {
                "contract_label": "50M 64-Bit MPHF Construction (~2.67 bits/key)",
                "claimed_html": (
                    f"{tip('no-cuckoo-eviction', 'Greedy no-eviction')}"
                    " <code>PHOBIC-GPU</code> takes <code>579.4 ms</code> and"
                    " <code>GpuRecSplit</code> takes <code>1,493.2 ms</code> on RTX"
                    " 5080."
                ),
                "rerun_html": (
                    "Same-host RTX 5080 50M u64 build completes in <strong>116.2 ms"
                    " (430.4 Mkeys/s)</strong>: <strong>5.0x to 12.9x faster</strong>."
                ),
                "perfecthash_html": (
                    "Scales to <strong>948 Mkeys/s</strong> (<code>52.5 ms</code> @"
                    " 50M) on Blackwell B300 and drives <code>46.3 Gprobes/s</code>"
                    " GB300 joins."
                ),
            },
        },
        {
            "id": "asymmetric-bipartite-law",
            "category_id": "algorithmic",
            "toc_label": "Asymmetric Banks & Stream64",
            "badge": "Algorithmic 5 · Graph & TLB Phase Law",
            "area": "Two-Constraint Subcritical Sizing",
            "title": "Asymmetric banks, DTLB reach and Stream64 prefetch",
            "closest_prior_citations": [
                {
                    "paper_id": "chm92",
                    "page": 6,
                    "label": "Bipartite model (p. 6)",
                },
                {
                    "paper_id": "bip_shockhash24",
                    "page": 4,
                    "label": "Bipartite ShockHash (p. 4)",
                },
                {
                    "paper_id": "ptrhash25",
                    "page": 18,
                    "label": "Streaming prefetch (p. 18)",
                },
            ],
            "source_links": [
                {
                    "label": (
                        "docs/guide/developer-guide/solvers-and-locality/index.qmd"
                    ),
                    "url": (
                        f"{base_blob}"
                        "/docs/guide/developer-guide/solvers-and-locality/index.qmd"
                    ),
                },
                {
                    "label": "src/PerfectHash/Graph.c",
                    "url": f"{base_blob}/src/PerfectHash/Graph.c",
                },
                {
                    "label": "include/PerfectHash/PerfectHashOnlineJit.h",
                    "url": f"{base_blob}/include/PerfectHash/PerfectHashOnlineJit.h",
                },
            ],
            "problem_html": (
                "<p>With two equal banks, a large random lookup can miss cache twice."
                " Can we keep the first bank hot without spending too many pages on the"
                " second?</p>"
            ),
            "hurts_html": (
                "<p>Shrinking Bank 1 is the obvious fix and it can backfire. At 1M keys"
                " we set <code>M1 = 0.20N</code> and <code>M2 = 5.50N</code>, which"
                " keeps Bank 1 in <code>781 KiB</code> of L2 and grows Bank 2 to"
                " <code>21.0 MiB</code>. On NVIDIA Grace Neoverse-V2 with <code>4"
                " KiB</code> pages the table ran <strong>1.12x slower</strong>. Bank 2"
                " spans <code>about 5,372</code> pages, more than the L2 "
                f"{tip('dtlb-reach', 'DTLB')}"
                " covers, so page walks can offset a saved cache miss.</p>"
            ),
            "solution_html": (
                "<p>In the random bipartite multigraph model, let <code>a = M1/N</code>"
                " and <code>b = M2/N</code>. The subcritical regime is <code>ab &gt;"
                " 1</code>, with limiting forest probability <code>sqrt(1 -"
                " 1/(ab))</code>. The product can stay fixed while the bank sizes"
                " change. A product of 1.10 gives a 30.15% reference probability. It is"
                " a design margin.</p><p>With <code>XorShiftMultiplyRX</code> on"
                " HologramWorld and msedge the measured odds were</p><ul><li>"
                "<code>1.05N"
                " / 1.05N</code> · 1 in 3.7 to 4.0</li><li><code>0.44N / 2.50N</code> ·"
                " 1 in 3.6 to 3.9</li><li><code>0.20N / 5.50N</code> · 1 in 3.2 to"
                " 3.4</li></ul><p>Keep the large bank within DTLB reach. On Grace the"
                " 0.20/5.50 split at 1M keys went from 1.12x slower than equal banks on"
                " 4 KiB pages to 1.15x faster on larger pages. A 0.44/2.50 split"
                " already"
                " costs 2.94N vertices against 2.10N. Small tables can stay"
                " symmetric.</p><p>Like "
                f"{pdf('ptrhash25', 18, 'PtrHash streaming')}"
                ", <code>PhOnlineJitIndex32BatchStreaming</code> works ahead of the"
                " query stream. Stream64 prefetches only Bank 2, 64 keys ahead, when"
                " the"
                " small bank is likely to remain in cache. It requires an asymmetric"
                " FastRange layout.</p>"
            ),
            "code_sample": {
                "title": "Product-threshold subcritical check + TLB-bounded bank split",
                "lang_badge": "C11 · Asymmetric Bipartite Geometry",
                "code": (
                    "// The model needs a product above 1. This split targets 1.10.\n"
                    "uint32_t M1 = (uint32_t)ceil(0.44 * (double)NumberOfKeys);\n"
                    "uint32_t M2 = (uint32_t)ceil(2.50 * (double)NumberOfKeys);"
                ),
            },
            "impact": {
                "contract_label": "Prefetch policy · 1M shuffled 32-bit member probes",
                "claimed_html": (
                    "Dual-bank prefetch warms both banks. With the 0.44/2.50 split,"
                    " Stream64"
                    " took 14.6% longer on Zen 4."
                ),
                "rerun_html": (
                    "At 0.20/5.50, where Bank 1 fits in cache, Stream64 cut Zen 4 time"
                    " by"
                    " <strong>16.6%</strong> versus dual-bank prefetch. At 10M it took"
                    " 1.7%"
                    " longer."
                ),
                "perfecthash_html": (
                    "A separate Cortex-X925 comparison at 0.20/5.50 found <strong>15.6%"
                    "</strong>"
                    " lower"
                    " time at 1M shuffled hits. Measure the intended split, page size"
                    " and"
                    " table size together."
                ),
            },
        },
        {
            "id": "parallel-prefix-hashing",
            "category_id": "algorithmic",
            "toc_label": "Shared-CHM Prefix (PhPrefix)",
            "badge": "Algorithmic 6 · Shared-Graph String & Prefix Indexing",
            "area": "PhString, PrefixRoots & Shared Chm01",
            "title": "One graph for many prefix lengths and bounded AES windows",
            "closest_prior_citations": [
                {
                    "paper_id": "gperf90",
                    "page": 3,
                    "label": "Closest: Single-Keyword gperf 1990 (p. 3)",
                },
                {
                    "paper_id": "stringhash14",
                    "page": 3,
                    "label": "Closest: Full-Scan String Hash 2014 (p. 3)",
                },
            ],
            "source_links": [
                {
                    "label": "src/PhString/PhString.cpp",
                    "url": f"{base_blob}/src/PhString/PhString.cpp",
                },
                {
                    "label": "docs/guide/user-guide/strings-and-prefixes/index.qmd",
                    "url": (
                        f"{base_blob}"
                        "/docs/guide/user-guide/strings-and-prefixes/index.qmd"
                    ),
                },
                {
                    "label": "docs/guide/examples/ai-llm/index.qmd",
                    "url": f"{base_blob}/docs/guide/examples/ai-llm/index.qmd",
                },
                {
                    "label": "include/PerfectHash/PhString.h",
                    "url": f"{base_blob}/include/PerfectHash/PhString.h",
                },
                {
                    "label": "src/PerfectHash/PhAes.h",
                    "url": f"{base_blob}/src/PerfectHash/PhAes.h",
                },
            ],
            "problem_html": (
                "<p>In-register SIMD prefix tables, such as our earlier 16-entry NTFS"
                " <code>STRING_TABLE</code>, fit only tiny fixed dictionaries, and"
                " general perfect hashes need one known key length per query. At 30K to"
                " 250K variable-length byte strings, applications usually fall back to"
                " pointer-chasing radix tries, <code>ZeroTrie</code> or Aho-Corasick"
                " automata.</p>"
            ),
            "hurts_html": (
                "<p>A byte-at-a-time trie walk is a serial chain of data-dependent"
                " branches and cache loads, which is slowest on miss-heavy scans."
                " Probing a separate hash table for every possible prefix length"
                " multiplies setup memory and cache footprint by the number of distinct"
                " lengths.</p><p>For strings of 16 bytes or more, the projection has"
                " more input to mix before the graph is probed, which matters most on"
                " miss-heavy batches of long C++ and LLVM symbols.</p>"
            ),
            "solution_html": (
                "<p><code>PhString</code> selects up to 8 distinguishing head and tail"
                " byte offsets per populated length, which lowers a 16-byte window to"
                " one <code>PSHUFB</code> or <code>TBL</code> shuffle. It mixes"
                " <code>(Tag, Length)</code> into 32-bit codes and solves <strong>one"
                " shared bipartite <code>Chm01</code> graph</strong> across all lengths"
                " with <code>XorShiftMultiplyRX</code>, backed by sorted alias ranges"
                " and exact byte verification.</p><p><code>PhPrefix</code> guards the"
                " shared graph with exact tables for <code>L &le; 2</code> and a 64-bit"
                " length-eligibility bitmap of at most <code>16 KiB</code>"
                " (<code>PrefixRoots</code>). The bitmap lets more than half of all"
                " misses return without touching the graph. When several candidate"
                " lengths survive, 8 to 16 length codes are gathered in parallel across"
                " AVX-512, SVE2 or AVX2 lanes.</p><p>For strings of 16 bytes or more,"
                " setting <code>Aes</code> in <code>PH_STRING_CREATE_FLAGS</code>"
                " projects one or two bounded <code>16 B</code> slices through "
                f"{tip('prewhitened-aes', 'pre-whitened hardware AES')}"
                ". Slices stay inside <code>[0, Length)</code>, so longest-prefix and"
                " shortest-prefix probes keep their guarantees, and strings under 16"
                " bytes take the original path. Miss-heavy batches of C++ and LLVM"
                " symbols ran <strong>2.02x to 2.92x</strong> faster.</p><p>The flag is"
                " opt-in because the gain is not uniform. On the Intel Xeon E5-2698 v4,"
                " hit and prefix probes on long symbols got slower, and short-string"
                " controls varied by up to <code>4.30%</code>. Hosts without AES"
                " instructions fall back to a bit-exact software round, which is"
                " correct"
                " and slower.</p><p>GNU gperf selects distinguishing positions for one"
                " keyword set. Here selection happens per length. AES-based string"
                " mixers such as aHash and GxHash provide the precedent for hashing a"
                " bounded slice.</p>"
            ),
            "applies_label": (
                "Candid Empirical Boundaries &middot; Where PhPrefix Wins vs. Where"
                " Tries &amp; Tokenizers Win"
            ),
            "applies_html": (
                '<div class="ph-applies-grid"><div class="ph-applies-item">'
                "<strong>Wins:"
                " Miss-Heavy Flat Prefix Dictionaries</strong><span>At 250K prefixes"
                " (95% misses), <code>PrefixRoots</code> + shared <code>Chm01</code>"
                " runs in <code>38.2 ns</code> on Zen 4 and <code>31.7 ns</code> on Arm"
                " Cortex-X925 (<strong>2.78x-3.20x faster</strong> than Rust"
                " <code>ZeroTrie</code>; <strong>3.0x-3.4x faster</strong> shuffled"
                " table lookup than C++ <code>libphonenumber</code>"
                " <code>std::map</code>).</span></div><div"
                ' class="ph-applies-item"><strong>Boundary: Nested CIDR &amp; Deep URL'
                " Trees</strong><span>Probe work still scales with surviving populated"
                " lengths: 8-4-4 multibit tries win nested IPv6 CIDR LPM by"
                " <code>6.6x</code>, and radix tries still lead on deep HTTP/URL"
                " 95%-miss paths.</span></div><div"
                ' class="ph-applies-item"><strong>Boundary: End-to-End LLM BPE'
                " (<code>tiktoken</code>) &amp; WordPiece</strong><span>Resident GPU"
                " SMEM <code>CompactPilot</code> piece lookup beats matched"
                " <code>cuco</code> <strong>1.80x-1.88x</strong> (<code>0.19 vs 0.34"
                " ms</code>), yet piece lookup is only 2%-3.5% of BPE wall time: UTF-8"
                " regex pre-splitting and sequential BPE pair merges dominate, so"
                " multi-threaded Rust <code>tiktoken</code> and cached WordPiece tries"
                " win end-to-end.</span></div></div>"
            ),
            "code_sample": {
                "title": (
                    "16 KiB length-eligibility bitmap + AVX-512 gather into shared"
                    " Chm01 2-graph (PhString.cpp)"
                ),
                "lang_badge": "C++17 · src/PhString/PhString.cpp",
                "code": (
                    "// 1. Intersect 64-bit length masks from <= 16 KiB PrefixRoots"
                    " byte-pair columns:\nuint64_t Bits = Roots.Candidates(Query) &"
                    " (UINT64_MAX >> (64 - EligibleLengths));\nif (!Bits) return"
                    " ShortTerminalFallback; // >50% of misses exit before touching"
                    " Chm01\n\n// 2. Dense lengths: project 16 lengths & gather"
                    " directly from shared Chm01 Assigned[]:\n__m512i V1   ="
                    " _mm512_i32gather_epi32(HashLeg(K, G.PreA, G.A, 0),       "
                    " G.Assigned.data(), 4);\n__m512i V2   ="
                    " _mm512_i32gather_epi32(HashLeg(K, G.PreB, G.B, G.Second),"
                    " G.Assigned.data(), 4);\n__m512i Slot ="
                    " _mm512_and_si512(_mm512_add_epi32(V1, V2),"
                    " _mm512_set1_epi32(G.IndexMask));\n__mmask16 Eq ="
                    " _mm512_cmpeq_epi32_mask(K, _mm512_i32gather_epi32(Slot,"
                    " TableCodes, 4));"
                ),
            },
            "impact": {
                "contract_label": "Prefix and symbol batches",
                "claimed_html": (
                    "Against ZeroTrie at 250K prefixes and 95% misses, the shared graph"
                    " was"
                    " 2.78x-3.20x faster."
                ),
                "rerun_html": (
                    "In a Zen 4 test of 1,452 symbols longer than 16 bytes, AES windows"
                    " gave"
                    " 1.14x on hits and 1.75x at 95% misses."
                ),
                "perfecthash_html": (
                    "The gains depend on the machine and key distribution. Keep the"
                    " original"
                    " path for short strings and compare tries for deeply nested"
                    " prefixes."
                ),
            },
        },
        # =====================================================================
        # PART II: SYSTEMS, SILICON & RUNTIME ENGINEERING (9 items)
        # =====================================================================
        {
            "id": "utag-skew-and-vcache",
            "category_id": "engineering",
            "toc_label": "Auto +33CL uTag Skew & X3D Hints",
            "badge": "Engineering 1 · L1d Way-Predictor & MSHR Co-Design",
            "area": "+33 Cache-Line Skew, Cold-Leg-First & 3D V-Cache",
            "title": "Automatic +33-line bank skew, cold loads and X3D affinity",
            "closest_prior_citations": [
                {
                    "paper_id": "lipp20",
                    "page": 4,
                    "label": "Lipp et al. · Take A Way (p. 4)",
                },
                {
                    "exhibit_id": "perfecthash-cpu-peeling-and-locality",
                    "label": "Code Exhibit · Cache placement",
                },
            ],
            "source_links": [
                {
                    "label": "src/PerfectHash/ChmOnline01RawDogEmit.c",
                    "url": f"{base_blob}/src/PerfectHash/ChmOnline01RawDogEmit.c",
                },
                {
                    "label": (
                        "docs/guide/developer-guide/solvers-and-locality/index.qmd"
                    ),
                    "url": (
                        f"{base_blob}"
                        "/docs/guide/developer-guide/solvers-and-locality/index.qmd"
                    ),
                },
                {
                    "label": "src/PerfectHash/Chm01.h",
                    "url": f"{base_blob}/src/PerfectHash/Chm01.h",
                },
            ],
            "problem_html": (
                "<p>Page-aligned banks can put corresponding entries in the same L1"
                " data-cache set. With a 4 KiB alignment, a Zen 4 microbenchmark showed"
                " loads rising from 4.00 to 25.04 cycles even with spare cache"
                " capacity."
                " Page-aligned <code>FindBestGraph</code> trials need protection"
                " against"
                " this placement effect.</p>"
            ),
            "hurts_html": (
                "<p>"
                f"{pdf('lipp20', 4, 'Lipp et al. (2020)')}"
                " describe "
                f"{tip('utag-way-predictor', 'uTag way prediction')}"
                " on earlier AMD cores. A collision in both set and short address tag"
                " could explain the aligned slowdown. The timing alone cannot establish"
                " the cause. Separately, issuing the small bank first delays allocation"
                " of a "
                f"{tip('mlp-mshr', 'miss status holding register')}"
                " for the cold read.</p>"
            ),
            "solution_html": (
                "<p>For native FastRange auto-sizing above 32 KiB of Bank 1,"
                " <code>PhChm01SkewBank</code> grows the bank until the start of Bank 2"
                " is 2,112 bytes modulo 4,096 from the table base. This +33CL target"
                " separates corresponding offsets on aligned pages. It adds no lookup"
                " instructions. Use <code>--DisableCacheSkew</code> for a control."
                " Literal seeds and explicit table sizes can bypass automatic"
                " sizing.</p><p>RawDog schedules the colder Bank-2 load first. Cache"
                " padding and early loads are established techniques. The choices here"
                " are the threshold, the offset and the affinity policy.</p><p>On"
                " dual-CCD X3D processors such as the AMD Ryzen 9 7950X3D,"
                " <code>PhOnlineJitQueryRecommendedCpuAffinityForSize</code> returns a"
                " recommended CPU set for a table size and does not change the caller's"
                " affinity. Tables up to <code>1 MiB</code> are steered to the"
                " higher-frequency CCD and larger tables to the CCD with <code>96"
                " MiB</code> of "
                f"{tip('3d-vcache', '3D V-Cache')}"
                ". <code>--TuneBestGraph</code> pins its timing trials the same way."
                "</p>"
            ),
            "code_sample": {
                "title": "Target offset for Bank 2 with 32-bit entries",
                "lang_badge": "C · layout calculation",
                "code": (
                    "// A 4 KiB page holds 1,024 entries. Line 33 starts at entry 528."
                    "\n"
                    "if (Bank > 8 * 1024) {\n"
                    "    Bank += (528u - Bank) & 1023u;\n"
                    "}"
                ),
            },
            "impact": {
                "contract_label": "Bank placement and core affinity",
                "claimed_html": (
                    "The aligned case showed 25.04 cycles/load versus 4.00 with skew."
                    " Uniform fixed layouts showed no reproducible spike at offsets of"
                    " 0 or"
                    " 64 lines."
                ),
                "rerun_html": (
                    "Relative to zero, 33 lines changed uniform probe time by +0.73% at"
                    " 100K"
                    " and -0.25% at 1M. Automatic sizing can also change the winning"
                    " seed."
                ),
                "perfecthash_html": (
                    "On a Ryzen 9 7950X3D the V-Cache CCD reached 3.91 ns/key for a"
                    " 10M-key"
                    " Chm01 table, 2.50x the throughput of the frequency CCD."
                ),
            },
        },
        {
            "id": "rawdog-native-va-ring",
            "category_id": "engineering",
            "toc_label": "RawDog JIT & 17-Page VA Ring",
            "badge": "Engineering 2 · Microsecond Native JIT & BTB Fix",
            "area": "x86-64 / Arm64 RawDog & 17-Page VA Ring",
            "title": (
                "RawDog native code generation and the unified" " 17-page VA hint ring"
            ),
            "closest_prior_citations": [
                {
                    "paper_id": "vcode96",
                    "page": 1,
                    "label": "Closest: VCODE 1996 (p. 1)",
                },
                {
                    "paper_id": "tpde26",
                    "page": 1,
                    "label": "Closest: TPDE CGO 2026 (p. 1)",
                },
                {
                    "exhibit_id": "perfecthash-gpu-and-rawdog-kernels",
                    "label": "Code Exhibit · RawDog VA Ring",
                },
            ],
            "source_links": [
                {
                    "label": "src/PerfectHash/ChmOnline01RawDog.c",
                    "url": f"{base_blob}/src/PerfectHash/ChmOnline01RawDog.c",
                },
                {
                    "label": "src/PerfectHash/ChmOnline01RawDogEmit.c",
                    "url": f"{base_blob}/src/PerfectHash/ChmOnline01RawDogEmit.c",
                },
            ],
            "problem_html": (
                "<p>Generic lookup functions may spend more time loading"
                " seeds and masks than mixing keys. LLVM OrcJIT specializes loops at"
                " the cost of"
                " megabytes of dependencies and 2 to 15 ms of compile latency."
                " <code>RawDog</code> emits machine code directly, following Engler's "
                f"{pdf('vcode96', 1, 'VCODE (1996)')}"
                ".</p><p>Direct emission exposed a placement effect. When"
                " <code>RawDog</code> compiled table after table on Arm Cortex-X925,"
                " Linux returned the same <code>mmap</code> page after each"
                " <code>munmap</code>, and lookup throughput fell"
                " <strong>18.4x</strong>.</p>"
            ),
            "hurts_html": (
                "<p>The architectural instruction-cache flush ran correctly. Reusing a"
                " virtual address may still expose stale "
                f"{tip('btb-icache', 'branch predictor state')}"
                ". The first workaround rotated only single-page Chm01 allocations."
                " Multi-page CompactPilot code and patched templates could still reuse"
                " the previous address.</p>"
            ),
            "solution_html": (
                "<p>RawDog checks CPU and OS support before choosing an x86-64"
                " scalar, SSE4.1, AVX2 or AVX-512 path, or an Arm64 scalar,"
                " NEON or SVE2 path. It specializes the loop in"
                " <strong>15 to 58 &mu;s</strong>. On x64 the by-value"
                " <code>Scalar32</code> path is 87 instructions, down from"
                " 107.</p><p>Eligible POSIX executable allocations now request a"
                " non-fixed address from one rotating ring of 2,048 slots spaced 17"
                " pages apart. A slot is 17 pages wide, so any request of 1 to 16 pages"
                " fits in one. Seventeen is co-prime to the 16 page colors, so"
                " consecutive compilations cycle through every color and repeat a hint"
                " after 2,048 allocations if the full ring is available. Under a tight"
                " <code>RLIMIT_AS</code> the ring falls back to 64 slots.</p><p>The"
                " ring"
                " covers <code>Chm01</code>, the POSIX <code>mmap</code> paths for"
                " <code>CompactPilot</code> (<code>D32</code>, <code>Scalar32</code>"
                " and"
                " AES), and the 15 sentinel-patched template blobs.</p><p>The operating"
                " system may ignore a hint. Larger allocations bypass the ring. Direct"
                " emission follows VCODE and shares the single-pass goal of "
                f"{pdf('tpde26', 1, 'TPDE')}"
                ".</p>"
            ),
            "code_sample": {
                "title": "Rotate address hints for POSIX allocations of 1 to 16 pages",
                "lang_badge": "C · schematic",
                "code": (
                    "Stride = 17u * RuntimePageSize;\n"
                    "if (AllocSize < Stride) {\n"
                    "    Slot = (__atomic_fetch_add(&RawDogExecHintSlot, 1u,\n"
                    "                               __ATOMIC_RELAXED) & SlotMask) + 1u;"
                    "\n"
                    "    Hint = (void *)(Anchor - Slot * Stride);\n"
                    "}"
                ),
            },
            "impact": {
                "contract_label": "Native compilation and lookup",
                "claimed_html": (
                    "Earlier LLVM OrcJIT runs took 2-15 ms. RawDog emitted code in"
                    " 15-58 µs."
                    " Rotating hints avoided the 18.4x Cortex-X925 slowdown seen with a"
                    " recycled address."
                ),
                "rerun_html": (
                    "In a separate Zen 4 comparison, setup took 34.47 µs for RawDog"
                    " versus"
                    " 5,131 µs for LLVM MCJIT."
                ),
                "perfecthash_html": (
                    "RawDog took 1.0074 ns/key against 0.9984 for matched precompiled"
                    " code."
                    " The difference fell inside the A/A range, so these measurements"
                    " show"
                    " no setup payback."
                ),
            },
        },
        {
            "id": "simd-hash-abi-and-mem2reg",
            "category_id": "engineering",
            "toc_label": "SIMD ABI, mem2reg & Bit-Exact AES",
            "badge": "Engineering 3 · Vector Hash Algebra, C ABI, mem2reg & CPU AES",
            "area": "GraphAvxHash, Index32Batch & CUDA SROA/mem2reg",
            "title": "SIMD hash co-design, register-only batches and bit-exact CPU AES",
            "closest_prior_citations": [
                {
                    "paper_id": "multiplyshift97",
                    "page": 3,
                    "label": "Multiply-shift (p. 3)",
                },
                {
                    "paper_id": "ptrhash25",
                    "page": 4,
                    "label": "PtrHash (p. 4)",
                },
                {
                    "exhibit_id": "hash-primitives-evolution",
                    "label": "Code Exhibit · Hash primitives & PhAes.h",
                },
                {
                    "exhibit_id": "perfecthash-curated-6hash",
                    "label": "Code Exhibit · Six integer mixers",
                },
            ],
            "source_links": [
                {
                    "label": "src/PerfectHash/GraphAvxHash.hpp",
                    "url": f"{base_blob}/src/PerfectHash/GraphAvxHash.hpp",
                },
                {
                    "label": "src/PerfectHash/ChmOnline01RawDogEmit.c",
                    "url": f"{base_blob}/src/PerfectHash/ChmOnline01RawDogEmit.c",
                },
                {
                    "label": "include/PerfectHash/PerfectHashCudaDeviceView.cuh",
                    "url": (
                        f"{base_blob}"
                        "/include/PerfectHash/PerfectHashCudaDeviceView.cuh"
                    ),
                },
                {
                    "label": "src/PerfectHash/PhAes.h",
                    "url": f"{base_blob}/src/PerfectHash/PhAes.h",
                },
            ],
            "problem_html": (
                "<p>Vectorizing perfect-hash lookups across 8 to 16 lanes runs into two"
                " familiar problems. Byte-loop or per-lane variable-shift mixers stall"
                " vector ALUs. Passing 16 keys and 16 output pointers by value, as our"
                " early 33-argument <code>Index32x16</code> entry point did, overflows"
                " the 4 to 6 integer argument registers of Win64 and System"
                " V.</p><p><code>CompactPilot</code> has a third. Its default 64-bit"
                " mixer, <code>SplitMix64</code>, needs two 64-bit multiplies. AVX2 has"
                " no 64-bit vector multiply, and pilot mixing through a 256-entry"
                " lookup"
                " table costs a second gather per vector on SVE2.</p>"
            ),
            "hurts_html": (
                "<p>Spilling 27 to 29 of 33 parameters forces more than 60 stack"
                " operations per 16 keys, which buries a 10-instruction vector hash. On"
                " CUDA, any local array or descriptor struct the compiler cannot"
                " promote"
                " spills to <code>.local</code> memory backed by device DRAM.</p><p>On"
                " the Intel Xeon E5-2698 v4, each <code>SplitMix64</code> multiply is"
                " emulated with three <code>vpmuludq</code> cross-products plus shifts"
                " and adds, six <code>vpmuludq</code> per key vector in all. On Arm"
                " Cortex-X925 the pilot table gather doubles the gather count of the"
                " hot"
                " loop from one to two.</p>"
            ),
            "solution_html": (
                "<p>All six curated mixers use the same immediate shift distance in"
                " every lane, so they lower one-to-one into <code>vpmulld</code>,"
                " <code>vpsrld</code> and <code>vpxord</code>, their NEON and SVE2"
                " equivalents, and WASM <code>v128</code>. AVX-512 two-vertex hashing"
                " reaches <strong>0.043 to 0.053 ns/key</strong>. Multiply-shift is "
                f"{pdf('multiplyshift97', 3, 'Dietzfelbinger (1997)')}"
                "; the co-design is in choosing variants that vectorize without"
                " per-lane"
                " shifts.</p><p>Across C and JIT boundaries, <code>Index32x16Ptr</code>"
                " and <code>Index32Batch(Jit, Keys, Outputs, Count)</code> pass two or"
                " three pointers in volatile registers. <code>RawDog</code> hoists bank"
                " bases and broadcast seed vectors once before the measured AVX-512"
                " loop, which has no stack accesses. In inline C++23 and Rust headers"
                " and in CUDA <code>device_view</code> kernels, "
                f"{tip('sroa-mem2reg', 'SROA and mem2reg')}"
                " keep keys, descriptors and slots in registers.</p><p>For"
                " <code>CompactPilot</code> on CPUs,"
                " <code>PH_ONLINE_JIT_CREATE_FLAG_PILOT_AES</code> selects a "
                f"{tip('prewhitened-aes', 'pre-whitened AES hash')}"
                " from <code>PhAes.h</code>: XOR a first key, then two AES rounds."
                " Pre-whitening is what makes it portable. x86 <code>AESENC</code> adds"
                " its round key after the round and Arm64 <code>AESE</code> adds it"
                " before, so <code>AESENC(X ^ K0, K1)</code> equals <code>AESE(X,"
                " K0)</code>, <code>AESMC</code>, <code>EOR K1</code>, and both equal a"
                " portable C Rijndael round.</p><p>The AES path also uses a tableless"
                " pilot mix, <code>((Pilot + 1) * C) | 1</code>. That removes the"
                " lookup-table gather on SVE2, leaving one gather per vector on"
                " Cortex-X925, and AES-NI avoids emulating 64-bit vector multiplies on"
                " the Xeon. <code>SplitMix64</code> remains the default, because AES"
                " tables are CPU-only: GPU export, WASM and <code>PhDict</code>"
                " serialization need the portable mixer.</p><p>The gain depends on key"
                " width. Against stock <code>CompactPilot</code>, AES moved 64-bit slot"
                " lookups by <code>0.90x</code> to <code>1.05x</code>: slightly ahead"
                " on"
                " the Xeon and Cortex-X925, slightly behind on both Zen 4 systems. The"
                " larger effect is on 128-bit keys and is covered under Engineering"
                " 6.</p><p>Hardware AES hashing follows aHash, Meow Hash and GxHash."
                " PtrHash pairs GxHash with a tableless pilot mix. The shared round"
                " convention here lets the same non-cryptographic CPU table work across"
                " instruction sets.</p>"
            ),
            "code_sample": {
                "title": (
                    "33-arg stack-spill C ABI vs. 3-register RawDog leaf vs."
                    " SROA/mem2reg inline fusion"
                ),
                "lang_badge": "C11 / AVX-512 / CUDA C++17",
                "code": (
                    "// 1. Retired on hot paths: 33-arg C vtable spills 27-29 args to"
                    " [rsp] on Win64 / SysV:\n// HRESULT Index32x16(Jit, K1..K16,"
                    " &Out1..&Out16); // ~60+ stack loads/stores per 16 keys\n\n// 2."
                    " Dynamic C / RawDog JIT leaf: 3 GPR args (Keys, Outputs, Count),"
                    " 0 RSP stack touches;\n//    R10 = Bank1, RDI = Bank2,"
                    " zmm3..zmm7 = broadcast seeds hoisted once outside loop:\n__m512i"
                    " K  = _mm512_loadu_si512(Keys + Offset); // 1 unaligned vector"
                    " load, 0 stack spills\n__m512i V1 ="
                    " _mm512_srli_epi32(_mm512_mullo_epi32(_mm512_xor_si512(K,"
                    " _mm512_srli_epi32(K, R1)), S1), Sh);\n__m512i V2 ="
                    " _mm512_srli_epi32(_mm512_mullo_epi32(_mm512_xor_si512(K,"
                    " _mm512_srli_epi32(K, R2)), S2), Sh);\n\n// 3. AOT inline &"
                    " CUDA __forceinline__ device_view: SROA + mem2reg promote View &"
                    " Slot to\n//    pure registers (0 .local HBM spills), fusing"
                    " lookup directly into consumer math:\n__device__ __forceinline__"
                    " float FusedProbe(device_view<uint32_t> View, const float"
                    " *Weights, uint32_t Key)\n{\n    return Weights[View.find(Key)];"
                    " // Key, View fields & slot stay 100% in warp VGPRs\n}"
                ),
            },
            "impact": {
                "contract_label": "Hash throughput and CPU parity",
                "claimed_html": (
                    "Across 16 keys, the old 33-argument call spilled 27-29 arguments."
                    " The"
                    " RawDog batch measured 0.498-0.534 ns/key with pointer arguments."
                ),
                "rerun_html": (
                    "Inline AOT reached 0.363-0.459 ns/key. CUDA device_view reached"
                    " 46.3-48.0 Gprobes/s."
                ),
                "perfecthash_html": (
                    "Portable C, AESENC and VAESENC agreed on 1,048,576 blocks."
                    " Software"
                    " AES, hardware AES and D32 matched for 22.2 million member slots."
                    " The"
                    " Arm listing in that check was cross-compiled."
                ),
            },
        },
        {
            "id": "rawdog-wasm-and-ptx",
            "category_id": "engineering",
            "toc_label": "RawDog-WASM & Direct PTX",
            "badge": "Engineering 4 · Browser W^X & NVRTC Bypass",
            "area": "RawDog-WASM SIMD128, RawDog PTX & device_view",
            "title": "RawDog WebAssembly SIMD128, the npm SDK and direct PTX emission",
            "closest_prior_citations": [
                {
                    "paper_id": "warpcore20",
                    "page": 3,
                    "label": "WarpCore (p. 3)",
                },
                {
                    "paper_id": "vcode96",
                    "page": 1,
                    "label": "VCODE (p. 1)",
                },
                {
                    "exhibit_id": "perfecthash-gpu-and-rawdog-kernels",
                    "label": "Code Exhibit · GPU kernels & RawDog VA ring",
                },
            ],
            "source_links": [
                {
                    "label": "wasm/js/rawdog-wasm-jit.mjs",
                    "url": f"{base_blob}/wasm/js/rawdog-wasm-jit.mjs",
                },
                {
                    "label": "include/PerfectHash/PerfectHashCudaDeviceView.cuh",
                    "url": (
                        f"{base_blob}"
                        "/include/PerfectHash/PerfectHashCudaDeviceView.cuh"
                    ),
                },
                {
                    "label": "src/PerfectHash/PerfectHashCudaPtxEmit.c",
                    "url": f"{base_blob}/src/PerfectHash/PerfectHashCudaPtxEmit.c",
                },
            ],
            "problem_html": (
                "<p>Browsers enforce W^X, so a page cannot execute a native buffer it"
                " wrote itself. A CUDA application can compile a kernel for each table"
                " with NVRTC, but the compile can dominate a short run.</p>"
            ),
            "hurts_html": (
                "<p>Generic WebAssembly loops reload constants from linear memory."
                " Specializing them once can save work on every probe. On a GPU, timing"
                " only a reload of cached PTX conceals the cost of specializing a new"
                " table.</p>"
            ),
            "solution_html": (
                "<p>In browsers, "
                f"{tip('wasm-simd128', 'RawDog-WASM')}"
                " synthesizes a self-contained <code>.wasm</code> module of about 500"
                " to"
                " 954 bytes with the table's constants as immediate <code>v128</code>"
                " operands, in <code>0.2 to 0.8 ms</code>. The browser's own engine"
                " compiles it to NEON or AVX, so W^X is respected. The"
                " <code>perfecthash</code> npm package ships this as a standalone WASM"
                " and SIMD128 SDK, with <code>.phwasm1</code> bundles and a checked"
                " <code>lookupExact</code>.</p><p>On GPUs, "
                f"{tip('nvrtc-vs-ptx', 'RawDog PTX')}"
                " follows the direct-emission approach of VCODE. Pure C emits PTX with"
                " the table constants embedded. New constants require new code. The"
                " driver can reuse a compiled result for identical PTX. A precompiled"
                " kernel can instead accept the 192-byte "
                f"{tip('device-view', 'device_view')}"
                " handle as data.</p><p>The GPU comparison used isolated caches,"
                " distinct PTX digests and separate priming processes. Kernel times"
                " were"
                " close to 0.028 ns/key in all four cases. The measured savings did not"
                " establish a crossover against offline loading.</p>"
            ),
            "code_sample": {
                "title": (
                    "Header-only zero-copy CUDA inline lookup"
                    " (PerfectHashCudaDeviceView.cuh)"
                ),
                "lang_badge": "CUDA C++17 · 192-Byte POD Handle",
                "code": (
                    "__global__ void ProbeDimensionJoin(\n   "
                    " perfecthash::cuda::device_view<uint64_t> DimIndex,\n    const"
                    " uint64_t *FactKeys, uint32_t *OutSlots, uint32_t Count)\n{\n   "
                    " uint32_t Tid = blockIdx.x * blockDim.x + threadIdx.x;\n    if"
                    " (Tid < Count) OutSlots[Tid] = DimIndex.find(FactKeys[Tid]);\n}"
                ),
            },
            "impact": {
                "contract_label": (
                    "RTX 5080 compile and load medians · browser throughput measured"
                    " separately"
                ),
                "claimed_html": (
                    "Offline cubin <strong>0.10 ms</strong><br>NVRTC <strong>115.8"
                    " ms</strong>"
                ),
                "rerun_html": (
                    "Fresh RawDog PTX <strong>22.5 ms</strong> (5.1x faster than"
                    " NVRTC)<br>Driver-cached RawDog PTX <strong>0.14 ms</strong>"
                ),
                "perfecthash_html": (
                    "RawDog-WASM SIMD128 reached 0.83 ns/key versus 1.71 ns/key for AOT"
                    " struct dispatch in the browser test."
                ),
            },
        },
        {
            "id": "d32-checked-ring-and-tag8",
            "category_id": "engineering",
            "toc_label": "3-Stage D32 Checked Ring & Tag8",
            "badge": "Engineering 5 · DRAM-Latency Hiding Pipeline",
            "area": "3-Stage Checked Prefetch, Zero-Rows[] & Tag8",
            "title": (
                "3-Stage Fused Ring-Pipelined Exact Lookups (D32), Zero-Rows[] Chm01 &"
                " Tag8 Miss Short-Circuiting"
            ),
            "closest_prior_citations": [
                {
                    "paper_id": "ptrhash25",
                    "page": 18,
                    "label": "PtrHash streaming (p. 18)",
                },
                {
                    "exhibit_id": "perfecthash-gpu-and-rawdog-kernels",
                    "label": "Code Exhibit · GPU kernels & RawDog VA ring",
                },
            ],
            "source_links": [
                {
                    "label": "include/PerfectHash/PerfectHashOnlineJit.h",
                    "url": f"{base_blob}/include/PerfectHash/PerfectHashOnlineJit.h",
                },
                {
                    "label": "docs/guide/user-guide/checked-lookups/index.qmd",
                    "url": (
                        f"{base_blob}"
                        "/docs/guide/user-guide/checked-lookups/index.qmd"
                    ),
                },
            ],
            "problem_html": "<p>SOTA MPHF streaming loops (like"
            " <code>PtrHash::index_stream&lt;32&gt;</code>) prefetch bucket pilots"
            " 32 queries ahead, stopping as soon as they compute the <code>0 .."
            " N-1</code> slot index. When callers need verified exact membership on"
            " 50M-key tables (~400 MiB in DRAM), reading <code>Keys[slot]</code> to"
            " verify the key hits cold DRAM unprefetched.</p>",
            "hurts_html": (
                "<p>That single unprefetched <code>Keys[slot]</code> DRAM miss doubles"
                " 50M-key checked lookup time from ~10 ns to <code>20-32 ns/key</code>,"
                " wastes DRAM bandwidth fetching 8-byte keys on negative queries, and"
                " naive 2-graph wrappers waste <code>200 MB</code> at 50M keys storing"
                " an identity <code>Rows[slot] = slot</code> indirection array.</p>"
            ),
            "solution_html": (
                "<p>We combine untagged MPHF resolution and key verification into one"
                f" {tip('d32-prefetch', '3-stage D32 ring')}:</p>"
                "<ul>"
                "<li><strong>Stage 1 (<code>i + 32</code>):</strong> hashes keys and"
                " prefetches pilot or vertex cache lines.</li>"
                "<li><strong>Stage 2 (<code>i + 16</code>):</strong> resolves"
                " candidate slots and prefetches slot-ordered"
                " <code>OrderedKeys[slot]</code>.</li>"
                "<li><strong>Stage 3 (<code>i</code>):</strong> compares keys in L1"
                " cache with zero separate <code>Rows[]</code> array.</li>"
                "</ul>"
                "<p>For miss-heavy workloads, supplying a"
                f" {tip('tag8-filter', '1-byte Tag8')} array adds an intermediate"
                " tag-prefetch and L2/L3 fingerprint check before key warming,"
                " filtering ~255/256 independent non-member misses without touching"
                " DRAM keys.</p>"
            ),
            "code_sample": {
                "title": "3-stage software-pipelined D32 exact lookup ring",
                "lang_badge": "C11 · D32 Dual-Hop Prefetch Ring",
                "code": (
                    "// Stage 1 (i + 32): prefetch pilot / vertex cache line\n"
                    "PrefetchPilot(Table, MixKey(Keys[i + 32]));\n"
                    "// Stage 2 (i + 16): resolve candidate slot & prefetch"
                    " OrderedKeys[slot]\n"
                    "uint32_t MidSlot = ResolveSlotFromWarmPilot(Table, Ring[mid]);\n"
                    "if (MidSlot < Count) {\n"
                    "    __builtin_prefetch(&OrderedKeys[MidSlot], 0, 1);\n"
                    "}\n"
                    "// Stage 3 (i): both pilot and OrderedKeys[slot] were prefetched\n"
                    "Out[i] = (Slot < Count && OrderedKeys[Slot] == Keys[i]) ? Slot :"
                    " UINT32_MAX;"
                ),
            },
            "impact": {
                "contract_label": "50M-500M 64-Bit Verified Exact Lookups",
                "claimed_html": (
                    "Unfused MPHF + cold <code>Keys[slot]</code> verification stalls at"
                    " <code>20.1-28.4 ns/key</code> at 50M keys."
                ),
                "rerun_html": (
                    "3-stage <code>D32</code> cuts 50M Zen 4 checked latency to"
                    " <strong>10.20 ns/key</strong> (<code>2.5x-3.1x</code> faster than"
                    " <code>absl::flat_hash_map</code>); <code>Tag8</code> speeds up"
                    " 95%-miss probes <strong>1.56x to 1.67x</strong>."
                ),
                "perfecthash_html": (
                    "Reaches <strong>8.96 ns/key</strong> on Armv9 Cortex-X925"
                    " (<strong>1.86x-1.92x faster</strong> than stock"
                    " <code>PtrHash</code>) and <code>624 Mq/s</code> at 500M keys."
                ),
            },
        },
        {
            "id": "cross-isa-downsizing",
            "category_id": "engineering",
            "toc_label": "64/128-Bit Downsizing & Native Table128",
            "badge": "Engineering 6 · Wide-Key Kernels",
            "area": "BMI2 PEXT, Armv9 SVE2 BitPerm & Loop-Free CUDA",
            "title": "Injective bit extraction and native 128-bit CompactPilot lookup",
            "closest_prior_citations": [
                {
                    "paper_id": "ptrhash25",
                    "page": 4,
                    "label": "PtrHash (p. 4)",
                },
                {
                    "exhibit_id": "hash-primitives-evolution",
                    "label": "Code Exhibit · Hash primitives & PhAes.h",
                },
            ],
            "source_links": [
                {
                    "label": "src/PerfectHash/Downsize64Sve2.c",
                    "url": f"{base_blob}/src/PerfectHash/Downsize64Sve2.c",
                },
                {
                    "label": "src/PerfectHash/PerfectHashCudaSourceEmit.h",
                    "url": f"{base_blob}/src/PerfectHash/PerfectHashCudaSourceEmit.h",
                },
                {
                    "label": "src/PerfectHash/PhAes.h",
                    "url": f"{base_blob}/src/PerfectHash/PhAes.h",
                },
                {
                    "label": "include/PerfectHash/PerfectHashOnlineJit.h",
                    "url": f"{base_blob}/include/PerfectHash/PerfectHashOnlineJit.h",
                },
            ],
            "problem_html": (
                "<p>Many real keys are sparse 64-bit pointers and handles or 128-bit"
                " UUIDs and IPv6 addresses that differ in 32 or fewer bit positions."
                " Hashing them "
                f"{tip('injective-projection', 'non-injectively')}"
                " risks collisions before the solver starts. Portable bit-by-bit"
                " extraction runs up to 32 dependent iterations per key on Arm CPUs and"
                " GPUs, which lack x86 <code>PEXT</code>.</p><p>Projection is also work"
                " at query time. For 128-bit keys the stock <code>CompactPilot</code>"
                " path projects first and hashes second, and the original scalar entry"
                " point took 160 instructions per lookup.</p>"
            ),
            "hurts_html": (
                "<p>Scalar bit-loop downsizing spent more time extracting bits than"
                " probing the table on Arm servers, and variable-count bit loops caused"
                " "
                f"{tip('warp-divergence', 'warp divergence')}"
                " on CUDA. For 128-bit keys, projection plus a 64-bit mixer runs before"
                " either table load can start.</p>"
            ),
            "solution_html": (
                "<p>For keys with a small distinguishing mask, offline "
                f"{tip('crit-bit', 'critical-bit discovery')}"
                " is paired with one constant-time bit gather per platform: 3-cycle "
                f"{tip('pext-bext', 'BMI2 PEXT')}"
                " on x86-64, four-vector unrolled <code>svbext_u64</code> on Armv9"
                " SVE2,"
                " two-limb <code>PhDownsizeKeys128</code>, and a loop-free CUDA"
                " downsizer that fuses contiguous bit runs for 8 or fewer runs and uses"
                " a 6-stage butterfly compress above that.</p><p>For keys without one,"
                " <code>CompactPilot</code> indexes 128-bit pairs natively."
                " <code>PhOnlineJitIndex128</code> takes both limbs by value."
                " Python and Rust expose <code>Table128</code>. The AVX2 loop"
                " computes shard offsets in advance. At width 16, RawDog selects"
                " VAES-512 <code>D32</code> for direct AES pairs on supported CPUs"
                " when pilots and remaps total at least 256 KiB.</p><p>With"
                " <code>PH_ONLINE_JIT_CREATE_FLAG_PILOT_AES</code>, a 128-bit key maps"
                " into a single AES block and needs no projection. Median 128-bit slot"
                " lookups ran <code>1.52x</code> faster than stock on the Intel Xeon"
                " E5-2698 v4, <code>2.80x</code> on Arm Cortex-X925, and"
                " <code>1.19x</code> and <code>1.75x</code> on the AMD Ryzen"
                " Threadripper PRO 7975WX under Linux and Windows. All 336"
                " <code>CompactPilot</code> builds in the study solved on the first"
                " attempt, aligned 128-bit addresses included.</p><p>The comparison"
                " with"
                " Rust <code>PtrHash DefaultFast</code> on these wide cases is mixed."
                " Across 48 cases the AES path won 22 on unchecked slots, 28 on exact"
                " hits and 30 on mixed traffic, and <code>PtrHash</code> still led"
                " every"
                " 1M-key serial chain. The AES path is CPU-only, so GPU export of such"
                " a"
                " table returns <code>PH_E_NOT_IMPLEMENTED</code>.</p>"
            ),
            "code_sample": {
                "title": (
                    "Armv9 FEAT_SVE_BitPerm 64->32 vectorized parallel bit extract"
                ),
                "lang_badge": "C11 · Armv9 SVE2 (Grace / Cortex-X925)",
                "code": (
                    "svuint64_t MaskVec = svdup_u64(Bitmap64);\nsvuint64_t Lo ="
                    " svbext_u64(svld1_u64(Pg, Keys + i),            "
                    " MaskVec);\nsvuint64_t Hi = svbext_u64(svld1_u64(Pg, Keys + i +"
                    " Lanes64),   MaskVec);\nsvst1_u32(Pg32, Out32 + i,"
                    " svuzp1_u32(svreinterpret_u32(Lo), svreinterpret_u32(Hi)));"
                ),
            },
            "impact": {
                "contract_label": "Direct pairs and lossless projection",
                "claimed_html": (
                    "Use PEXT or BEXT when a mask distinguishes every member. A"
                    " projected"
                    " hit still needs full-width verification for an exact query."
                ),
                "rerun_html": (
                    "For direct x64 pairs, passing the key by value cut the path from"
                    " 160 to"
                    " 86 instructions. The AES design follows earlier hardware mixers"
                    " such"
                    " as GxHash."
                ),
                "perfecthash_html": (
                    "On Zen 4 the new 128-bit scalar slot comparison gave 1.78x-1.89x,"
                    " but"
                    " the dependent chain ranged from 0.93x to 1.01x. The default won"
                    " the 1M"
                    " mixed exact test."
                ),
            },
        },
        {
            "id": "tree-color-locality",
            "category_id": "engineering",
            "toc_label": "Multi-Graph Search & Crossovers",
            "badge": "Engineering 7 · Parallel Graph Search & Auto-Tuning",
            "area": "--FindBestGraph, 79 Predicates & --TuneBestGraph",
            "title": "Best-graph search, hardware timing and Link64 hot-key pinning",
            "closest_prior_citations": [
                {
                    "paper_id": "chm92",
                    "page": 3,
                    "label": "Closest: First-Graph-Wins CHM92 (p. 3)",
                },
                {
                    "exhibit_id": "perfecthash-cpu-peeling-and-locality",
                    "label": "Code Exhibit · GraphStampEndpointLines",
                },
            ],
            "source_links": [
                {
                    "label": "src/PerfectHash/GraphCoverage.cpp",
                    "url": f"{base_blob}/src/PerfectHash/GraphCoverage.cpp",
                },
                {
                    "label": "docs/guide/user-guide/cache-locality/index.qmd",
                    "url": (
                        f"{base_blob}" "/docs/guide/user-guide/cache-locality/index.qmd"
                    ),
                },
                {
                    "label": "docs/guide/developer-guide/cuda-internals/index.qmd",
                    "url": (
                        f"{base_blob}"
                        "/docs/guide/developer-guide/cuda-internals/index.qmd"
                    ),
                },
                {
                    "label": "src/PerfectHashCuda/Graph.cu",
                    "url": f"{base_blob}/src/PerfectHashCuda/Graph.cu",
                },
                {
                    "label": "src/PerfectHash/GraphTune.h",
                    "url": f"{base_blob}/src/PerfectHash/GraphTune.h",
                },
            ],
            "hurts_label": "Why No Single Static Predicate Wins",
            "solution_label": (
                "Our Approach &middot; Parallel Multi-Predicate Search &amp; AB/BA"
                " Auto-Tuning"
            ),
            "applies_label": (
                "Empirical Crossover Map &amp; Open Frontier &middot; Where Each"
                " Predicate Wins (and Inverts)"
            ),
            "problem_html": (
                "<p>Two-graph and hypergraph generators since "
                f"{pdf('chm92', 3, 'CHM92')}"
                ", including <code>CMPH</code>, <code>nbperf</code> and"
                " <code>sux</code>, stop at the first seed that peels. Other valid"
                " seeds"
                " for the same key set place the two loads on different 64 B lines, L2"
                " sets, 32 B GPU sectors and pages. On tables that are built once and"
                " queried billions of times, that choice left 15% to 30% or more of"
                " lookup throughput unused.</p>"
            ),
            "hurts_html": (
                "<p>No single predicate wins everywhere. We scored <strong>79 coverage"
                " and endpoint predicates</strong> on <strong>18 to 23 CPU"
                " profiles</strong>. Optimizing sliding-window reuse for ordered scans"
                " loses on <code>8/8</code> CPUs under uniform random queries. Gains"
                " from 4 KiB page packing vanish on 2 MiB pages. At <code>512 MiB"
                "</code>"
                " the same solved graph is faster on Intel CPUs and slower on AMD Zen 4"
                " and Arm Cortex-X925, which we attribute to prefetcher differences we"
                " cannot observe directly.</p>"
            ),
            "solution_html": (
                "<p>PerfectHash treats best-graph discovery as a parallel empirical"
                " search. Multi-threaded <code>--FindBestGraph</code> scores raw"
                " <code>(v1, v2)</code> endpoints before <code>Assign()</code>, which"
                " is"
                " valid because the score is "
                f"{tip('tree-color-invariance', 'invariant to tree-root assignment')}"
                ", and skips more than <code>99.8%</code> of non-improving acyclic"
                " draws. Objectives are matched to the access regime: <code>W256"
                "</code>,"
                " <code>ReadConcentration</code>, <code>J_hw</code>, <code>P256</code>"
                " and <code>--KeysSubset</code>.</p><p>Adding a constant on Bank A and"
                " subtracting it on Bank B preserves all edge sums and addresses."
                " Across"
                " six assignments per graph, <code>EndpointUsedLines</code>,"
                " <code>W256</code>, <code>P256</code> and <code>J_hw</code> were"
                " bit-identical. On 100 HologramWorld graphs at 0.20/5.50, the median"
                " Rank ratio was 1.65x while paired lookup time shifted just"
                " +0.006%.</p><p>Like empirical autotuners such as ATLAS and FFTW,"
                " <code>--TuneBestGraph</code> times finalists on the deployment"
                " machine. A challenger must beat the primary in both paired directions"
                " and have a four-round median at least 1.5% lower.</p><p>On the GPU,"
                " <code>--KeysSubset</code> lets Link64 pin the smallest requested"
                " Bank-A vertex per component to zero by shifting the two banks in"
                " opposite directions. Pinning changes values only. On each worker's"
                " first attempt with sorted keys and <code>MultiplyShiftRX</code>,"
                " a monotone Bank-A multiplier can also change endpoint placement"
                " if the degree screen passes. The fleet measured these two changes"
                " together.</p>"
            ),
            "applies_html": (
                '<p class="ph-applies-intro">Across 23 x86-64 and Arm64 processor'
                " profiles, four workload crossovers govern which predicate wins (and"
                " why large-table cross-silicon analytical modeling remains an active"
                " open frontier):</p>"
                '<div class="ph-applies-grid">'
                '<div class="ph-applies-item"><strong>Ordered &amp; Clustered Scans'
                " (<code>W256</code>)</strong><span>Minimizing 64B lines per 256-key"
                " sliding window drops lines/window <code>503 -&gt; 312</code>"
                " (<strong>1.18x faster</strong> across 8 CPUs), yet loses"
                " <code>8/8</code> under uniform random probes.</span></div>"
                '<div class="ph-applies-item"><strong>Uniform Random &amp; Hot Subsets'
                " (<code>&Sigma; Hits^2</code> / <code>--KeysSubset</code>)</strong>"
                "<span>Global endpoint read concentration and profiled"
                " <code>--KeysSubset</code> packing beat <code>W256</code> on random"
                " traffic and phase-skewed working sets.</span></div>"
                '<div class="ph-applies-item"><strong>4 KiB DTLB vs. Skewed L2 Sets'
                " (<code>P256</code> &amp; <code>J_hw</code>)</strong>"
                "<span><code>P256</code> cuts Zen 4 L1 DTLB misses"
                " <strong>3.7x</strong> on 4 KiB pages (polarizing <code>62W /"
                " 45L</code> across corpora); <code>J_hw</code> penalizes L2"
                " <code>&chi;^2</code> set crowding (winning <code>16/19</code>"
                " Zipfian hosts).</span></div>"
                '<div class="ph-applies-item"><strong>Open Frontier: <code>&ge; 128'
                " MiB</code> Silicon Inversion</strong><span>The identical 512 MiB"
                " graph runs <strong>1.19x faster</strong> on Xeon / 11th Gen Core"
                " yet <strong>1.09x-1.21x slower</strong> on Zen 4 and Cortex-X925,"
                " motivating empirical <code>--TuneBestGraph</code>"
                " auto-tuning.</span></div>"
                "</div>"
            ),
            "code_sample": {
                "title": (
                    "Parallel pre-Assign() multi-predicate shortlist + balanced AB/BA"
                    " hardware auto-tuner"
                ),
                "lang_badge": "C++17 · GraphCoverage.cpp / --TuneBestGraph",
                "code": (
                    "// Stage 1 (Parallel Solve): score raw (Vertex1, Vertex2) load"
                    " endpoints before Assign();\n// reject >99.8% of losing graphs"
                    " lock-free while retaining orthogonal predicate leaders:\n"
                    "UpdateShortlistIfBetter(&Shortlist[SLOT_W256], "
                    " ScoreWindowedLines256(Edges, N),  Graph);\n"
                    "UpdateShortlistIfBetter(&Shortlist[SLOT_CONC], "
                    " ScoreReadConcentration(Edges, N), Graph);\n"
                    "UpdateShortlistIfBetter(&Shortlist[SLOT_P256], "
                    " ScoreWindowedPages256(Edges, N),  Graph);\n\n// Stage 2"
                    " (--TuneBestGraph): time unique finalists against fixed Primary"
                    " baseline via\n// 4-round AB/BA RawDog JIT trials; require wins"
                    " in both paired directions\n// (rounds 1+3 and 2+4) plus >= 1.5%"
                    " lower 4-round median time:\nif (Ticks13(Challenger) <"
                    " Ticks13(Primary) &&\n    Ticks24(Challenger) < Ticks24(Primary)"
                    " &&\n    MedianTicks(Challenger) <= 0.985 * BaselineMedian &&\n  "
                    "  MedianTicks(Challenger) < FastestMedian) {\n    FastestMedian ="
                    " MedianTicks(Challenger);\n    Winner = Challenger;\n}"
                ),
            },
            "impact": {
                "contract_label": "Ordered, random and profiled probes",
                "claimed_html": (
                    "The same 512 MiB graph improved Intel lookup time and lost on Zen"
                    " 4 and"
                    " Cortex-X925. CPU timing recovered up to 1.17x."
                ),
                "rerun_html": (
                    "With 1% hot keys at 1M, the monotone bank and pinning together"
                    " raised probe throughput versus baseline by factors of 1.32x on"
                    " B200, 1.29x on B300 and 1.21x on GB300."
                ),
                "perfecthash_html": (
                    "At 10M keys the same comparison gave only 1.03x-1.04x. Recheck the"
                    " target size and distribution before choosing a profile."
                ),
            },
        },
        {
            "id": "gpu-scorer-and-tail-bounding",
            "category_id": "engineering",
            "toc_label": "GPU Scoring, Die Locality & L2 Persistence",
            "badge": "Engineering 8 · GPU Memory Topology & Bandwidth",
            "area": "Coverage.cu, CuLocality & Persisting L2 Windows",
            "title": (
                "GPU Spatial Scoring, Dual-Die Locality Domains & L2"
                " Pilot Persistence"
            ),
            "closest_prior_citations": [
                {
                    "paper_id": "parpeel14",
                    "page": 1,
                    "label": "Parallel peeling (p. 1)",
                },
                {
                    "exhibit_id": "perfecthash-gpu-and-rawdog-kernels",
                    "label": "Code Exhibit · GPU kernels & RawDog VA ring",
                },
            ],
            "source_links": [
                {
                    "label": "src/PerfectHashCuda/Coverage.cu",
                    "url": f"{base_blob}/src/PerfectHashCuda/Coverage.cu",
                },
                {
                    "label": "src/PerfectHashCuda/Threshold2Bitset.cuh",
                    "url": f"{base_blob}/src/PerfectHashCuda/Threshold2Bitset.cuh",
                },
                {
                    "label": "src/PerfectHash/PilotMphf.cpp",
                    "url": f"{base_blob}/src/PerfectHash/PilotMphf.cpp",
                },
                {
                    "label": "src/PerfectHashCuda/CuLocality.c",
                    "url": f"{base_blob}/src/PerfectHashCuda/CuLocality.c",
                },
            ],
            "problem_html": (
                "<p>Scoring candidate graphs for locality by copying them to the host"
                " is"
                " limited by PCIe device-to-host bandwidth. Scoring them on the device"
                " removes the copy and exposes the next limit, which is where on the"
                " device the work runs.</p><p>A large datacenter GPU is no longer one"
                " uniform pool. NVIDIA B200 and GB200 are built from two dies, each"
                " with"
                " its own multiprocessors, its own share of the L2 cache and its own"
                " memory. A default launch spreads threads and allocations across both,"
                " so a solver's atomics and probes routinely cross the die boundary."
                "</p>"
            ),
            "hurts_html": (
                "<p>Splitting compute alone can leave atomics crossing the link between"
                " dies. In one B200 two-seed test at 10M keys, splitting compute"
                " by SM count without matching memory placement took 35.6% longer"
                " than two streams. For small tables, staging the data can take longer"
                " than solving the graph.</p>"
            ),
            "solution_html": (
                "<p><code>Coverage.cu</code> keeps candidate graphs on the device and"
                " scores 62 cache-line, "
                f"{tip('32b-sector', '32 B sector')}"
                " and page predicates at <strong>807.3 GB/s</strong>, returning a"
                " 272-byte result. <code>Threshold2Bitset</code> prunes about 95% of"
                " first-round leaves in 2 bits per vertex, and the peeling tail "
                f"{tip('cooperative-grid', 'retires all blocks except one')}"
                " once fewer than 256 leaves remain.</p><p>On a suitable coherent host"
                " link <code>CuLocality</code> can use host pages directly through"
                " 16,384 keys. On supported dual-die devices, "
                f"{tip('green-context-vmm', 'green contexts and VMM')}"
                " pair compute resources and memory in one locality domain. The tested"
                " placement used 2 MiB granules. The driver supplies the granularity."
                " If"
                " placement fails the worker can use the ordinary stream.</p><p>For"
                " CompactPilot, <code>persist_keys</code> combines a "
                f"{tip('l2-persist-window', 'persisting L2 window')}"
                " over the pilots with streaming loads of the probe keys. Device limits"
                " constrain the request. On multi-domain GPUs the full-device helper"
                " also caps it at half of L2. The comparisons change both policies"
                " together.</p>"
            ),
            "code_sample": {
                "title": "B200 · 10M keys, two-seed solve",
                "lang_badge": "Fleet timings · ms",
                "code": (
                    "Two streams                   1.2393\n"
                    "Split by SM count             1.6804\n"
                    "Domain split with placed VMM  1.4789"
                ),
            },
            "impact": {
                "contract_label": "CompactPilot · 100M member probes",
                "claimed_html": (
                    "RTX 5080, 64-bit keys. Half and full L2 requests both clamped to"
                    " 29,325,568 pilot bytes. The 32-bit runs fell to 0.66x baseline"
                    " throughput."
                ),
                "rerun_html": (
                    "With 64-bit keys, the combined policy gave <strong>1.22x-1.27x"
                    "</strong>"
                    " on RTX 5080. The separate H100 fleet run reached"
                    " <strong>1.35x</strong> (16.63 to 22.51 Gprobes/s)."
                ),
                "perfecthash_html": (
                    "The runs cannot isolate the window's effect. Separately, a"
                    " 64-worker"
                    " CPU cutoff shortened the 50M build tail 23.3x and built 1 billion"
                    " keys"
                    " in 5.38 s."
                ),
            },
        },
        {
            "id": "rtl-xdp-mmap-targets",
            "category_id": "engineering",
            "toc_label": "RTL, XDP, Mmap & .pdata Unwind",
            "badge": "Engineering 9 · Silicon, Kernel, Zero-Build & Unwind Targets",
            "area": "Static deployment and .pdata",
            "title": "FPGA, XDP, memory-mapped tables and Windows unwind indexes",
            "closest_prior_citations": [
                {
                    "paper_id": "othello",
                    "page": 2,
                    "label": "Othello forwarding (p. 2)",
                },
                {
                    "exhibit_id": "perfecthash-unwind-and-live-hooks",
                    "label": "Code Exhibit · Unwind and live hooks",
                },
            ],
            "source_links": [
                {
                    "label": "docs/guide/developer-guide/codegen-and-rawdog/index.qmd",
                    "url": (
                        f"{base_blob}"
                        "/docs/guide/developer-guide/codegen-and-rawdog/index.qmd"
                    ),
                },
                {
                    "label": "docs/guide/examples/net-hft/index.qmd",
                    "url": f"{base_blob}/docs/guide/examples/net-hft/index.qmd",
                },
                {
                    "label": "docs/guide/examples/hpc-systems/index.qmd",
                    "url": f"{base_blob}/docs/guide/examples/hpc-systems/index.qmd",
                },
                {
                    "label": "examples/windows-unreal-dll-study/RESULTS.md",
                    "url": (
                        f"{base_blob}/examples/windows-unreal-dll-study/"
                        "RESULTS.md#containing-unwind-ranges"
                    ),
                },
                {
                    "label": "src/PhTelemetry/WinHookPdata.c",
                    "url": f"{base_blob}/src/PhTelemetry/WinHookPdata.c",
                },
            ],
            "problem_html": (
                "<p>A fixed key set can justify a build before deployment. Windows"
                " <code>.pdata</code> illustrates the limit. A known return address is"
                " an exact key, while an interior program counter (PC) can fall"
                " anywhere"
                " in a function or in padding.</p>"
            ),
            "hurts_html": (
                "<p><code>RtlLookupFunctionEntry</code> also handles changing modules."
                " The 600-DLL benchmark compared its null-history path with prebuilt"
                " indexes. As with ELF unwind directories, the caller must keep those"
                " indexes current.</p>"
            ),
            "solution_html": (
                "<p>Like Othello forwarding tables, solved maps can move work off the"
                " query path. Targets include "
                f"{tip('ii1-bram', 'dual-bank FPGA RTL')}"
                " at one lookup per clock, loop-free "
                f"{tip('xdp-verifier', 'XDP')}"
                " with live map replacement, and "
                f"{tip('mmap-sidecar', 'memory-mapped sidecars')}"
                " for Parquet and ELF.</p><p>Index known returns directly. For"
                " arbitrary"
                " PCs, look up a 256 B block and check ranges with SIMD. Trying the"
                " return table first raised synthetic Linux batch time from 10.57 to"
                " 24.11 ns/query with 10% padding misses. The Windows scalar penalty"
                " was"
                ' +9.97 ns.</p><p>The <a href="../blog/live-hooking-falcon-bms/">live'
                " deployment with over 42,000 hooks</a> passes the ordinal directly"
                " from"
                " each detour.</p>"
            ),
            "code_sample": {
                "title": "Synthesized II = 1 dual-BRAM SystemVerilog lookup stage",
                "lang_badge": "SystemVerilog-2012 · II = 1 FPGA Pipeline",
                "code": (
                    "always_ff @(posedge clk) begin\n"
                    "    // Stage 1: constant-seed cross-ring mix + FastRange"
                    " high-multiply\n"
                    "    v1_q <= fastrange32(((key_in ^ (key_in >> SHIFT1)) * SEED1),"
                    " M1);\n"
                    "    v2_q <= fastrange32(((key_in ^ (key_in >> SHIFT2)) * SEED2),"
                    " M2);\n"
                    "    // Stage 2: independent Bank1/Bank2 BRAM reads (0 port"
                    " conflicts, 1 key/clock)\n"
                    "    id_out <= bram_bank1[v1_q] + bram_bank2[v2_q];\n"
                    "end"
                ),
            },
            "impact": {
                "contract_label": (
                    "Windows · four systems versus" " RtlLookupFunctionEntry"
                ),
                "claimed_html": (
                    "600 DLLs, known returns<br>Scalar <strong>7.9x-25.4x</strong>"
                    "<br>Batch"
                    " <strong>26.3x-81.2x</strong>"
                ),
                "rerun_html": (
                    "Interior PCs, 256 B blocks<br>Scalar"
                    " <strong>3.2x-8.8x</strong><br>Batch <strong>8.1x-20.4x</strong>"
                ),
                "perfecthash_html": (
                    "2,048 dynamic 64 KiB JIT slabs at 32"
                    " threads<br><strong>18.5x-58.7x</strong> aggregate throughput"
                    " across"
                    " scalar and batch paths."
                ),
            },
        },
    ]

    for item in items:
        item["body_html"] = _compose_novel_body(
            item["problem_html"],
            item["hurts_html"],
            item["solution_html"],
            item.get("applies_html"),
            item.get("hurts_label", "Why It Hurts"),
            item.get("solution_label", "Our Solution"),
            item.get(
                "applies_label",
                "What This Applies To &middot; Real-World Key Sets Beyond Textbook"
                " Curves",
            ),
        )
    return items


def _build_boundaries() -> list[dict[str, Any]]:
    """Section 4: Candid engineering boundaries showing where external SOTA wins."""
    return [
        {
            "id": "mutable-and-low-reuse",
            "toc_label": "Mutable & Low-Reuse Maps",
            "boundary_tag": "Boundary 1 · Dynamic Key Sets & Low Query Reuse (K < K*)",
            "winner_label": (
                "SOTA Winner: SwissTable (absl::flat_hash_map /"
                " boost::unordered_flat_map)"
            ),
            "title": (
                "Live Insertions, Deletions, or Build-Once / Query-Few Workloads Below"
                " Break-Even K*"
            ),
            "citations": [
                {
                    "paper_id": "cuckoo01",
                    "page": 2,
                    "label": "Cuckoo Dynamic Updates (p. 2)",
                },
                {
                    "paper_id": "siphash12",
                    "page": 2,
                    "label": "Hash-Flooding DoS Model (p. 2)",
                },
            ],
            "links": [
                {
                    "label": "When & When Not to Use Guide",
                    "href": "../user-guide/when-to-use/",
                    "external": False,
                },
                {
                    "label": "Interactive Configuration Advisor",
                    "href": "../advisor/",
                    "external": False,
                },
            ],
            "body_html": (
                "<p>Every static perfect hash spends extra upfront solver work finding"
                " a collision-free seed or pilot layout across the <em>entire</em> key"
                " set at once. If your workload inserts or deletes keys incrementally,"
                " or builds a fresh in-memory table from scratch and probes each key"
                " only a handful of times (below the"
                f" {tip('k-star', 'break-even pass count K*')}), PerfectHash is the"
                " wrong data structure.</p><p>On 100,000 32-bit keys, single-core"
                " <code>absl::flat_hash_map</code> (Google SwissTable) inserts at"
                " <strong>137.8 to 200.4 Mkeys/s</strong> (15x to 22x faster than"
                " single-thread <code>Chm01 Exact</code> construction +"
                " <code>RawDog</code> JIT at <code>7.3 to 11.2 Mkeys/s</code>) while"
                " trailing lookup speed by only <code>0.47 to 0.84 ns/key</code>. Use"
                " PerfectHash online only once cumulative query volume amortizes"
                " construction, or pre-build an offline/<code>mmap</code> sidecar"
                " where runtime build cost is zero.</p>"
            ),
            "perf": {
                "contract_label": (
                    "100K u32 Verified Exact Map · Build vs. Lookup Trade-Off"
                ),
                "claimed_html": (
                    "<strong>Constraint:</strong> Live"
                    " <code>insert()</code>/<code>erase()</code> or &lt;20 probes per"
                    " stored key in memory."
                ),
                "rerun_html": (
                    "<code>absl::flat_hash_map</code> builds <strong>15.3x-22.1x"
                    " faster</strong> (<code>137.8-200.4 Mkeys/s</code>) at"
                    " <code>2.93-3.41 ns/key</code> lookup."
                ),
                "perfecthash_html": (
                    "<strong>Recommendation:</strong> Use"
                    " <code>absl::flat_hash_map</code> or"
                    " <code>boost::unordered_flat_map</code> (<code>ph advise</code>"
                    " flags this automatically)."
                ),
            },
        },
        {
            "id": "dynamic-gpu-maps",
            "toc_label": "Dynamic & One-Shot GPU Maps",
            "boundary_tag": "Boundary 2 · Device-Side GPU Mutations & One-Shot Joins",
            "winner_label": "SOTA Winner: NVIDIA cuco::static_map, BGHT & WarpSpeed",
            "title": (
                "One-Shot K = 1 GPU Hash Joins and Concurrent Device-Side Insert/Delete"
                " Tables"
            ),
            "citations": [
                {
                    "paper_id": "slabhash18",
                    "page": 3,
                    "label": "SlabHash Dynamic GPU (p. 3)",
                },
                {
                    "paper_id": "warpcore20",
                    "page": 3,
                    "label": "WarpCore / cuco (p. 3)",
                },
                {
                    "paper_id": "bght23",
                    "page": 4,
                    "label": "BGHT Bucketed Cuckoo (p. 4)",
                },
                {
                    "paper_id": "warpspeed26",
                    "page": 1,
                    "label": "WarpSpeed ALENEX'26 (p. 1)",
                },
            ],
            "links": [
                {
                    "label": "NVIDIA/cuCollections (cuco)",
                    "href": "https://github.com/NVIDIA/cuCollections",
                    "external": True,
                },
                {
                    "label": "GPU Database Joins Playbook",
                    "href": "../examples/databases/",
                    "external": False,
                },
            ],
            "body_html": (
                "<p>Open-addressed GPU hash tables like <code>NVIDIA cuCollections"
                " (cuco::static_map)</code> and <code>BGHT</code> insert keys in a"
                " single fire-and-forget cooperative <code>atomicCAS</code> pass at"
                " <strong>2 to 20+ billion keys/s</strong>, whereas"
                " <code>PilotMphfCuda</code> and <code>Chm02</code> run multi-round"
                " cuckoo or peeling passes at <code>430 to 948 Mkeys/s</code> to"
                " eliminate empty padding slots and sentinel reservations.</p><p>If a"
                " GPU query engine builds a dimension hash table once, probes it with a"
                " small fact batch (<code>K &lt; 4..6</code> probe keys per build key),"
                " and immediately discards it, <code>cuco::static_map</code> finishes"
                " total <code>build + probe</code> wall time faster. Likewise, if GPU"
                " kernels must insert and delete keys dynamically on device without"
                " returning to the host, use <code>WarpSpeed</code> (2026) or"
                " <code>SlabHash</code>.</p>"
            ),
            "perf": {
                "contract_label": "GPU Build-Once vs. Probe-Many Crossover",
                "claimed_html": (
                    "<strong>Constraint:</strong> Ephemeral one-shot GPU hash join"
                    " (<code>K = 1</code>) or concurrent device-side mutations."
                ),
                "rerun_html": (
                    "<code>cuco::static_map</code> inserts 3x-15x faster in one CAS"
                    " pass (at <code>128-256 bpk</code> + reserved sentinel key)."
                ),
                "perfecthash_html": (
                    "<strong>Recommendation:</strong> Use <code>cuco::static_map</code>"
                    " for one-shot joins and <code>WarpSpeed</code> for concurrent GPU"
                    " updates; switch to <code>PilotMphfCuda</code> for HBM-tight or"
                    " repeated probes."
                ),
            },
        },
        {
            "id": "pure-slot-cpu-speed",
            "toc_label": "Solver-Chosen Slot CPU MPHFs",
            "boundary_tag": (
                "Boundary 3 · Solver-Chosen Output Slots (Sparse Key -> 0..N-1) on"
                " Xeon, Arm & Serial Chains"
            ),
            "winner_label": "SOTA Winner: PtrHash (Groot Koerkamp, SEA 2025)",
            "title": (
                "Unordered Dense-Array Indexing (Payload Reordered Once at Build Time)"
                " Where Hardware-AES PtrHash Edges CPU CompactPilot"
            ),
            "citations": [
                {
                    "paper_id": "ptrhash25",
                    "page": 4,
                    "label": "PtrHash SEA 2025 (p. 4 · Cubic-EPS & GxHash)",
                },
                {
                    "paper_id": "ptrhash25",
                    "page": 18,
                    "label": "PtrHash (p. 18 · Streaming Prefetch)",
                },
            ],
            "links": [
                {
                    "label": "RagnarGrootKoerkamp/PtrHash",
                    "href": "https://github.com/RagnarGrootKoerkamp/PtrHash",
                    "external": True,
                },
            ],
            "body_html": (
                "<p>Here <code>0 .. N-1</code> is the <strong>output index returned by"
                " the hash</strong>, not the input keys. The inputs are <code>N</code>"
                " sparse, scattered keys such as 64-bit asset GUIDs, pointers, URLs or"
                " k-mers. Nobody outside the table cares which slot a key owns, because"
                " the payload array is permuted once at build time"
                " (<code>DenseAssets[MphfSlot(Guid)] = Asset</code>) to match whatever"
                " collision-free assignment the solver found.</p><p>When <code>34 to 67"
                " bits/key</code> fits in cache, <code>Chm01</code> at <code>0.42 to"
                " 0.99 ns/key</code> is <strong>1.5x to 2.6x faster</strong> than"
                " <code>PtrHash</code> and returns exact caller IDs. In the sub-3-bit"
                " tier, <code>CompactPilot</code> wins 100K pipelined batches on AMD"
                " Zen"
                " 4 (<code>1.563</code> against <code>2.540 ns/key</code>) in the"
                " original CPU panel.</p><p><strong>Rust <code>PtrHash DefaultFast"
                "</code> still"
                " wins CPU-only unchecked slot lookups for 32- and 64-bit keys on Intel"
                " Xeon and Arm Cortex-X925</strong>, and it led all twelve 1M-key"
                " serial"
                " dependent chains in our December 2026 runs. PtrHash supports"
                " hardware AES hashing with GxHash, tableless pilot mixing and"
                " cache-line-local Elias-Fano overflow"
                " slots. The fleet runs in the explorer used FxHash.</p>"
                "<p>On 1M 128-bit keys under Linux on Zen 4, a serial PtrHash"
                " probe took about 40 instructions against 86 for the by-value"
                " <code>PhOnlineJitIndex128</code> path. The opt-in <code>PILOT_AES"
                "</code> path narrows that gap"
                " where keys are wide. On 128-bit keys it won 22 of 48 unchecked slot"
                " cases, 28 of 48 exact-hit cases and 30 of 48 mixed cases against"
                " <code>PtrHash DefaultFast</code>, and it solved aligned 128-bit"
                " addresses on the first attempt where sixteen <code>PtrHash</code>"
                " builds timed out in our harness. For 64-bit slots on Zen 4, stock"
                " <code>SplitMix64</code> remains the faster PerfectHash"
                " configuration.</p>"
            ),
            "code_sample": {
                "title": (
                    "Sparse input keys -> solver-chosen output slot in 0..N-1 (payload"
                    " permuted once at build time)"
                ),
                "lang_badge": "C11 · Unordered Dense-Array MPHF Pattern",
                "code": (
                    "// Sparse 64-bit input keys (NOT contiguous integers 0..3):\n"
                    "const uint64_t AssetGuids[4] = {\n"
                    '    0x9f3a8102c44d1091ULL, // "hero_mesh"   -> solver may assign'
                    " slot 2\n"
                    '    0x0012ab99402077efULL, // "skybox_hdr"  -> solver may assign'
                    " slot 0\n"
                    '    0x7c88d100a2143308ULL, // "footstep_wav"-> solver may assign'
                    " slot 3\n"
                    '    0xf1049923bb810042ULL, // "ui_font_ttf" -> solver may assign'
                    " slot 1\n"
                    "};\n\n"
                    "// Build once: permute payload array into the ~2.5-bit/key MPHF's"
                    " chosen slot order:\n"
                    "for (size_t Index = 0; Index < 4; ++Index) {\n"
                    "    uint32_t ChosenSlot = LookupMphfSlot(Mphf,"
                    " AssetGuids[Index]); // in 0..3\n"
                    "    DenseAssets[ChosenSlot] = SourceAssets[Index];\n"
                    "}\n\n"
                    "// Hot runtime query (for known-valid GUIDs): 100%-dense payload"
                    " array, no Perm[] indirection:\n"
                    "AssetHandle Result = DenseAssets[LookupMphfSlot(Mphf,"
                    " QueryGuid)];"
                ),
            },
            "perf": {
                "contract_label": (
                    "CPU slot lookup · 100K sparse 32-bit batches and 1M"
                    " dependency chains"
                ),
                "claimed_html": "<strong>Constraint:</strong> Sub-3-bit Rust CPU-only"
                " <code>Key -&gt; [0, N)</code> MPHF (payload permuted at build;"
                " no GPU/WASM/C ABI needed).",
                "rerun_html": (
                    "<code>PtrHash</code> leads Intel Xeon (<code>1.90 vs 2.19 ns"
                    "</code>),"
                    " Arm X925 (<code>1.40 vs 2.57 ns</code>), 1T build ("
                    "<code>15.7-22.8"
                    " Mk/s</code>), and all 12 serial 1M-key chains."
                ),
                "perfecthash_html": (
                    "<strong>Recommendation:</strong> Use <code>PtrHash</code> in Rust"
                    " for"
                    " sub-3-bit CPU-only slot maps on 32- and 64-bit keys; consider"
                    " <code>CompactPilot</code> with <code>PILOT_AES</code> for 128-bit"
                    " keys"
                    " and aligned addresses; use <code>Chm01</code> (<code>0.87-0.99"
                    " ns</code>) when <code>34-67 bpk</code> fits cache or caller IDs"
                    " are"
                    " fixed."
                ),
            },
        },
        {
            "id": "sub-2bit-archival-mphf",
            "toc_label": "Sub-2.1-Bit Archival MPHFs",
            "boundary_tag": (
                "Boundary 4 · Minimum-Space MPHFs Near the 1.4427 bits/key Shannon"
                " Limit"
            ),
            "winner_label": (
                "SOTA Winners: sux-rs PHastR (~2.0 bpk) & Consensus / ShockHash"
                " (1.44-1.56 bpk)"
            ),
            "title": (
                "Ultra-Compact Archival Indexing Below CompactPilot's ~2.55-2.67"
                " bits/key Floor"
            ),
            "citations": [
                {
                    "paper_id": "recsplit20",
                    "page": 3,
                    "label": "RecSplit 2020 (p. 3 · 1.56 bpk)",
                },
                {
                    "paper_id": "bip_shockhash24",
                    "page": 4,
                    "label": "Bipartite ShockHash 2024 (p. 4 · 1.49 bpk)",
                },
                {
                    "paper_id": "consensus25",
                    "page": 15,
                    "label": "Consensus 2025 (p. 15 · 1.444 bpk)",
                },
                {
                    "paper_id": "phastr26",
                    "page": 3,
                    "label": "PHastR Oct 2026 (p. 3 · 1.94-2.06 bpk)",
                },
            ],
            "links": [
                {
                    "label": "vigna/sux-rs (PHastR)",
                    "href": "https://github.com/vigna/sux-rs",
                    "external": True,
                },
                {
                    "label": "ByteHamster/ConsensusRecSplit",
                    "href": "https://github.com/ByteHamster/ConsensusRecSplit",
                    "external": True,
                },
            ],
            "body_html": (
                "<p><code>CompactPilot</code> intentionally keeps pilots as"
                " byte-aligned <code>uint8_t</code> values plus a flat <code>uint32_t"
                " Remap[]</code> array so GPU warps and SIMD lanes never execute"
                " variable-width bit-stream decoding, bounding its footprint around"
                " <code>2.55 to 2.67 bits/key</code>.</p><p>When minimizing RAM or disk"
                " index size on massive static key sets (tens of billions of keys)"
                " matters more than GPU/SIMD simplicity, two tiers of external SOTA"
                " beat <code>CompactPilot</code> on space:</p><ul><li><strong>Fast ~2.0"
                " bits/key sweet spot:</strong> Sebastiano Vigna's October 2026"
                " <code>sux-rs PHastR</code> reaches <code>1.94 to 2.06 bits/key</code>"
                " while maintaining fast <code>2.87 to 3.18 ns/key</code> queries and"
                " <code>19 to 32 Mkeys/s</code> single-core"
                " builds.</li><li><strong>Information-theoretic 1.444-1.56 bits/key"
                " floor:</strong> <code>Consensus</code> (2025), <code>Bipartite"
                " ShockHash-RS</code> (2024), and <code>SIMDRecSplit</code> (2023)"
                " approach within <strong>0.1%</strong> of the <code>log2(e) &approx;"
                " 1.4427 bpk</code> lower bound (at ~60-250 ns tree-traversal query"
                " cost).</li></ul>"
            ),
            "perf": {
                "contract_label": "Memory Footprint Hierarchy (Arbitrary Slot 0..N-1)",
                "claimed_html": (
                    "<strong>Constraint:</strong> Strict memory cap below <code>2.1"
                    " bits/key</code> for billion-key archival MPHFs."
                ),
                "rerun_html": (
                    "<code>PHastR</code> saves <strong>20%-24% RAM</strong> (<code>2.06"
                    " vs 2.55 bpk</code>) at ~3 ns; <code>Consensus</code> saves"
                    " <strong>43% RAM</strong> (<code>1.444 bpk</code>)."
                ),
                "perfecthash_html": (
                    "<strong>Recommendation:</strong> Use <code>sux-rs PHastR</code>"
                    " for ~2.0 bpk fast queries or <code>SIMDRecSplit</code> /"
                    " <code>Consensus</code> for &le;1.56 bpk archival indexes."
                ),
            },
        },
        {
            "id": "half-ram-static-functions",
            "toc_label": "Below 40 bits/key & sorted rank",
            "boundary_tag": (
                "Boundary 5 · Caller-ID Tables Below 40 bits/key (>65K Keys) & Monotone"
                " Sorted Rank"
            ),
            "winner_label": (
                "SOTA Winners: sux-rs VFunc / PHunc (~34-35 bpk) & LeMonHash (Monotone"
                " Rank)"
            ),
            "title": (
                "32-Bit Static Functions Under Tight Cache Budgets & Order-Preserving"
                " Sorted Rank (MMPHF)"
            ),
            "citations": [
                {
                    "paper_id": "vfunc26",
                    "page": 2,
                    "label": "VFunc 2026 (p. 2 · Epsilon Sharding)",
                },
                {
                    "paper_id": "mmph14",
                    "page": 3,
                    "label": "Monotone MPHF 2009 (p. 3)",
                },
                {
                    "paper_id": "lemonhash23",
                    "page": 4,
                    "label": "LeMonHash 2023 (p. 4 · Learned Splines)",
                },
            ],
            "links": [
                {
                    "label": "vigna/sux-rs (VFunc & PHunc)",
                    "href": "https://github.com/vigna/sux-rs",
                    "external": True,
                },
                {
                    "label": "ByteHamster/LeMonHash",
                    "href": "https://github.com/ByteHamster/LeMonHash",
                    "external": True,
                },
            ],
            "body_html": (
                "<p>Up to <code>65,536</code> keys, bipartite FastRange"
                " <code>Chm01</code> stores 16-bit vertex weights at about <code>33.6"
                " bits/key</code>. Past that it widens each of its <code>2.10N</code>"
                " vertices to 32 bits and jumps to <strong>67.2 bits/key</strong>."
                " For input ordinals, <code>TwoEq64</code> uses two parallel 64-bit"
                " loads and costs <code>44.8 bits/key</code> by default or"
                " <strong>40.0 bits/key</strong> at 1.25 cells per key.</p><p>"
                "Arbitrary 32-bit payloads, such as repeated values or sparse offsets,"
                " need a separate array indexed by that ordinal. This dependent read"
                " adds 32 bits/key of storage, bringing TwoEq64 to 76.8 or 72.0"
                " bits/key. For the same payload, <code>sux-rs VFunc</code> uses"
                " three vertex reads at 35.39 bits/key. <code>PHunc</code> uses an"
                " MPHF and a value array at 34.07 bits/key.</p><p>If keys are"
                " already sorted on disk and the goal is <code>rank(k)</code> with no"
                " stored permutation, monotone minimal perfect hashes such as"
                " <code>LeMonHash</code> exploit key correlations and need about 2.5 to"
                " 4 bits/key in total, at roughly 60 to 175 ns per query. PerfectHash"
                " has nothing in that range.</p>"
            ),
            "perf": {
                "contract_label": "Ordinals, 32-bit payloads and sorted rank",
                "claimed_html": (
                    "For more than 65,536 keys, distinguish an ordinal from a payload"
                    " before comparing memory budgets."
                ),
                "rerun_html": (
                    "At 1.25 cells/key, <code>TwoEq64</code> uses 40.0 bits/key for"
                    " ordinals and 72.0 with a 32-bit value array."
                ),
                "perfecthash_html": (
                    "Use <code>TwoEq64</code> for two-load ordinals at 40 to 45"
                    " bits/key. Below 40 bits/key for arbitrary 32-bit values, consider"
                    " <code>VFunc</code> or <code>PHunc</code>. For compact sorted"
                    " rank, use <code>LeMonHash</code>."
                ),
            },
        },
        {
            "id": "boolean-filters",
            "toc_label": "Approximate Boolean Filters",
            "boundary_tag": "Boundary 6 · Probabilistic Yes/No Membership Pre-Filters",
            "winner_label": (
                "SOTA Winners: Binary Fuse8, Xor8 & Ribbon Filters (~8.6-9.8 bits/key)"
            ),
            "title": (
                "Static Yes/No Set-Membership Checks Where No [0, N) Slot Index Is"
                " Required"
            ),
            "citations": [
                {"paper_id": "bloom70", "page": 2, "label": "Bloom 1970 (p. 2)"},
                {
                    "paper_id": "xorfilter20",
                    "page": 3,
                    "label": "Xor Filters 2020 (p. 3)",
                },
                {
                    "paper_id": "ribbon21",
                    "page": 2,
                    "label": "Ribbon Filters 2021 (p. 2)",
                },
                {
                    "paper_id": "binaryfuse22",
                    "page": 5,
                    "label": "Graf & Lemire 2022 (p. 5)",
                },
            ],
            "links": [
                {
                    "label": "FastFilter/xor_singleheader",
                    "href": "https://github.com/FastFilter/xor_singleheader",
                    "external": True,
                },
            ],
            "body_html": (
                "<p>Engineers sometimes reach for a perfect hash when all they do with"
                " the result is check whether a key exists before an expensive SSTable"
                " read, disk page or RPC. An MPHF plus full 32- or 64-bit keys costs"
                " <code>35 to 100 bits/key</code>. An unchecked two-graph with a 1-byte"
                " tag costs about <code>42 to 75 bits/key</code>.</p><p>The smallest"
                " PerfectHash configuration for this job is <code>CompactPilot</code>"
                " with an 8-bit fingerprint per slot. At 100K keys it uses"
                " <code>10.55 bits/key</code> at a false-positive rate near 1/256."
                " It also returns a slot index. If"
                " the index is not needed, <strong><code>Binary Fuse8</code></strong>"
                " at"
                " <code>9.51 bits/key</code> (<code>1.61 to 2.47 ns/key</code>, "
                "<code>45"
                " to 73 Mkeys/s</code> single-thread build) and RocksDB's"
                " <strong><code>Ribbon</code></strong> at about <code>7.7"
                " bits/key</code> are smaller, and Binary Fuse8 is faster to build.</p>"
            ),
            "perf": {
                "contract_label": (
                    "100K u32 Boolean Membership Pre-Filter (~0.38%" " False Positives)"
                ),
                "claimed_html": "<strong>Constraint:</strong> Pure <code>bool"
                " probably_contains(key)</code> check without payload indexing.",
                "rerun_html": (
                    "Against <code>CompactPilot</code> with an 8-bit fingerprint"
                    " (10.55 bits/key), <code>Binary Fuse8</code> at 9.51 bits/key"
                    " saves about 10%. The <code>Ribbon</code> estimate of 7.7"
                    " bits/key saves about 27%."
                ),
                "perfecthash_html": (
                    "<strong>Recommendation:</strong> Use <code>Binary Fuse8</code>"
                    " (speed)"
                    " or <code>Ribbon</code> (minimum RAM) for pure membership; use"
                    " <code>CompactPilot</code> with an 8-bit fingerprint or"
                    " <code>Tag8</code> when a hit must also return a slot or ID."
                ),
            },
        },
        {
            "id": "domain-specific-structures",
            "toc_label": "Dense IDs, CIDR & k-mers",
            "boundary_tag": (
                "Boundary 7 · Domain Structure Exploitation (Dense Integers, Variable"
                " CIDR LPM & De Bruijn k-mers)"
            ),
            "winner_label": (
                "SOTA Winners: Direct [min, max] Arrays, DIR-24-8 Tries & SSHash /"
                " Fulgor"
            ),
            "title": "Workloads Where Key Geometry Beats Any General Hash Function",
            "citations": [
                {
                    "paper_id": "spatial06",
                    "page": 2,
                    "label": "Spatial Grid Sparsity (p. 2)",
                },
                {
                    "paper_id": "othello17",
                    "page": 8,
                    "label": "FIB Prefix Trade-Offs (p. 8)",
                },
            ],
            "links": [
                {
                    "label": "When & When Not to Use Guide",
                    "href": "../user-guide/when-to-use/#sec-when-not-to-use",
                    "external": False,
                },
                {
                    "label": "pibiri/sshash (Unitig De Bruijn k-mers)",
                    "href": "https://github.com/jermp/sshash",
                    "external": True,
                },
            ],
            "body_html": (
                "<p>General integer and byte perfect hashes treat distinct keys as"
                " unstructured symbols. Whenever your keys possess strong domain"
                " geometry, purpose-built structures win"
                " outright:</p><ul><li><strong>Dense or nearly contiguous integer IDs"
                " (<code>max - min &le; 4N</code>):</strong> Allocate a flat direct"
                " lookup array <code>Table[key - min]</code>: one load, zero hash"
                " multiplies, instant construction.</li><li><strong>Arbitrary"
                " variable-length IPv4/IPv6 CIDR longest-prefix routing (<code>/8 .."
                " /128</code>):</strong> PerfectHash excels at exact <code>/128</code>"
                " host routes or bounded prefix sets (&le;16 active lengths via"
                " <code>PhPrefix</code>), whereas full BGP tables with 128 arbitrary"
                " prefix masks are served faster and with incremental route updates by"
                " multibit <code>DIR-24-8</code> / <code>SAIL</code>"
                " tries.</li><li><strong>Contiguous overlapping genomic k-mer"
                " sets:</strong> Adjacent k-mers share <code>k - 1</code> bases;"
                " compacted unitig De Bruijn indexes (<code>SSHash</code>,"
                " <code>Fulgor</code>) compress both membership <em>and</em> exact"
                " k-mer verification into <code>~6 to 10 bits/k-mer</code> total (vs."
                " storing independent 64-bit k-mers in"
                " <code>OrderedKeys[]</code>).</li></ul>"
            ),
            "perf": {
                "contract_label": "Domain-Structured Key Sets",
                "claimed_html": (
                    "<strong>Constraint:</strong> Dense integer ranges, 128-length"
                    " mutable BGP prefix tables, or assembled De Bruijn k-mer unitigs."
                ),
                "rerun_html": (
                    "Direct arrays execute <strong>1 memory load + 0 hash ops</strong>;"
                    " <code>SSHash</code> stores verified k-mers in <strong>6-10x less"
                    " RAM</strong> than flat 64-bit key arrays."
                ),
                "perfecthash_html": (
                    "<strong>Recommendation:</strong> Use direct arrays, multibit LPM"
                    " tries, or <code>SSHash</code>/<code>Fulgor</code>; use"
                    " PerfectHash for sparse/non-overlapping keys."
                ),
            },
        },
    ]


def build_catalog() -> dict[str, Any]:
    papers_manifest = json.loads(
        (RESEARCH_DIR / "papers.json").read_text(encoding="utf-8")
    )
    exhibits_manifest = json.loads(
        (RESEARCH_DIR / "exhibits.json").read_text(encoding="utf-8")
    )
    # Source filenames belong to staging. The reader resolves PDFs by paper ID.
    papers = papers_manifest["papers"]
    for paper in papers.values():
        del paper["pdfs_repo_path"]
    exhibit_ids = {ex["id"] for ex in exhibits_manifest.get("exhibits", [])}

    # Deep-copy chronology entries, attach verified OpenAlex citation snapshots,
    # and auto-populate symmetric forward `built_upon_by` links.
    chron_items: list[dict[str, Any]] = [
        json.loads(json.dumps(it)) for it in CHRONOLOGY
    ]
    by_id = {it["id"]: it for it in chron_items}
    order_index = {it["id"]: idx for idx, it in enumerate(chron_items)}

    forward_map: dict[str, set[str]] = {
        it["id"]: set(it.get("built_upon_by", [])) for it in chron_items
    }
    for it in chron_items:
        for parent_id in it.get("builds_upon", []):
            if parent_id not in by_id:
                raise ValueError(
                    f"Unknown builds_upon target {parent_id!r} in {it['id']!r}"
                )
            forward_map[parent_id].add(it["id"])

    for it in chron_items:
        it["built_upon_by"] = sorted(
            forward_map[it["id"]], key=lambda k: order_index[k]
        )
        cite_meta = CHRONOLOGY_CITATIONS.get(it["id"])
        if not cite_meta:
            raise ValueError(
                "Missing OpenAlex / codebase citation record for"
                f" chronology[{it['id']!r}]"
            )
        it["citation_info"] = {
            **cite_meta,
            "snapshot_label": OPENALEX_SNAPSHOT_LABEL,
        }

    foundations = _build_foundations()
    novel_categories = _build_novel_categories()
    novel = _build_novel()
    boundaries = _build_boundaries()
    sota_explorer = _build_sota_explorer()
    sota_matrix = _flatten_legacy_sota_matrix(sota_explorer)
    section_headers = _build_section_headers(len(papers), len(chron_items), len(novel))

    catalog: dict[str, Any] = {
        "schema_version": "2.0.0",
        "pdfs_repository": papers_manifest["pdfs_repository"],
        "pdfs_commit": papers_manifest["pdfs_commit"],
        "citation_snapshot_label": OPENALEX_SNAPSHOT_LABEL,
        "section_headers": section_headers,
        "hero_subtitle_html": section_headers["chronology"]["subtitle_html"],
        "quick_exhibits": [
            {
                "paper_id": "chm92",
                "page": 2,
                "label": "Try PDF: CHM 1992 (p. 2)",
                "reader_label": "1992 · CHM Acyclic 2-Graphs (p. 2)",
            },
            {
                "paper_id": "peeling14",
                "page": 4,
                "label": "The XOR Trick 2014 (p. 4)",
                "reader_label": "2014 · Packed Incidence List / XOR Trick (p. 4)",
            },
            {
                "paper_id": "mphf_survey26",
                "page": 2,
                "label": "2026 MPHF Survey (p. 2)",
                "reader_label": "2026 · Modern Minimal Perfect Hashing Survey",
            },
            {
                "exhibit_id": "cmph-modulus-autopsy",
                "label": "Exhibit: CMPH Modulus Bug",
            },
            {
                "exhibit_id": "perfecthash-curated-6hash",
                "label": "Exhibit: Curated 6-Hash Code",
            },
        ],
        "foundations_primer_html": _build_foundations_primer_html(),
        "lineage_terminals": [
            {
                "id": "ph_term_2graph",
                "label": "Chm01 & Chm02",
                "sub": "2-Graph + FastRange",
                "lane_idx": 0,
                "y_offset": 12,
                "view": "foundations",
                "target_id": "order-preserving-2graphs",
                "parents": ["erdos60", "chm92", "peeling14", "nbperf09", "fastrange19"],
            },
            {
                "id": "ph_term_pilot",
                "label": "CompactPilot",
                "sub": "CPU & GPU Cuckoo",
                "lane_idx": 2,
                "y_offset": 0,
                "view": "novel",
                "target_id": "pilot-mphf-cuda",
                "parents": ["fch90", "cuckoo01", "pthash21", "phobic24", "ptrhash25"],
            },
            {
                "id": "ph_term_algebra",
                "label": "6-Hash & Sieve",
                "sub": "XSMRX + Philox",
                "lane_idx": 5,
                "y_offset": 0,
                "view": "novel",
                "target_id": "equal-sum-xsmrx",
                "parents": [
                    "carter79",
                    "multiplyshift97",
                    "marsaglia03",
                    "philox11",
                    "splitmix14",
                ],
            },
            {
                "id": "ph_term_rawdog",
                "label": "RawDog JIT",
                "sub": "SIMD / WASM / PTX / RTL",
                "lane_idx": 7,
                "y_offset": -6,
                "view": "novel",
                "target_id": "rawdog-native-va-ring",
                "parents": [
                    "vcode96",
                    "gperf90",
                    "othello17",
                    "warpcore20",
                    "gpu_jit_2026",
                ],
            },
        ],
        "eras": ERAS,
        "topics": TOPICS,
        "contracts": CONTRACTS,
        "papers": papers,
        "tooltips": RESEARCH_TOOLTIPS,
        "sota_explorer": sota_explorer,
        "sota_matrix": sota_matrix,
        "chronology": chron_items,
        "foundations": foundations,
        "novel_categories": novel_categories,
        "novel": novel,
        "boundaries": boundaries,
    }

    _validate_catalog(catalog, papers, exhibit_ids)
    return catalog


def _validate_catalog(
    catalog: dict[str, Any],
    papers: dict[str, Any],
    exhibit_ids: set[str],
) -> None:
    serialized = json.dumps(catalog, ensure_ascii=False)

    # 1. Confidentiality & prose hygiene checks
    bad_match = FORBIDDEN_CATALOG_TERMS.search(serialized)
    if bad_match:
        raise ValueError(
            f"Confidentiality violation in research catalog: {bad_match.group(0)!r}"
        )
    if "\u2014" in serialized or "&mdash;" in serialized:
        raise ValueError(
            "Em-dash found in research catalog prose; keep prose em-dash-free."
        )

    raw_strings: list[str] = []

    def check_no_raw_backticks(node: Any, path: str = "catalog") -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                check_no_raw_backticks(v, f"{path}.{k}")
        elif isinstance(node, list):
            for idx, v in enumerate(node):
                check_no_raw_backticks(v, f"{path}[{idx}]")
        elif isinstance(node, str):
            raw_strings.append(node)
            if path.endswith("_html") or path.endswith(".html"):
                if "`" in node:
                    raise ValueError(
                        f"Raw Markdown backtick in HTML field {path}; use"
                        " <code>...</code>."
                    )
                if "!" in re.sub(r"!=+|![A-Za-z0-9_(]", "", node):
                    raise ValueError(
                        f"Exclamation point in research prose field {path}; keep"
                        " technical prose exclamation-free."
                    )

    check_no_raw_backticks(catalog)
    unescaped_prose = "\n".join(raw_strings)

    # 2. Validate SOTA explorer contains strictly single-cell numeric metrics
    for cat in catalog["sota_explorer"]["categories"]:
        col_keys = [c["key"] for c in cat["columns"]]
        for sys_entry in cat["systems"]:
            # The Link64 receipt times the solver without reporting storage.
            solve_only = sys_entry["system_id"] == "ph_link64"
            if not isinstance(sys_entry["bpk"], (int, float)) and not (
                solve_only and sys_entry["bpk"] is None
            ):
                raise ValueError(f"Non-numeric bpk in {sys_entry['id']}")
            for run in sys_entry["runs"]:
                if "/" in run["machine_label"]:
                    raise ValueError(
                        f"Multi-machine slash string in {sys_entry['id']}:"
                        f" {run['machine_label']!r}"
                    )
                for ck in col_keys:
                    if ck == "bpk":
                        continue
                    val = run.get(ck)
                    if val is not None and not isinstance(val, (int, float)):
                        raise ValueError(
                            f"Non-numeric cell {ck}={val!r} in {sys_entry['id']}"
                        )

    # 3. Validate cross-view jump targets
    valid_targets = {
        "chronology": {it["id"] for it in catalog["chronology"]},
        "foundations": {pil["id"] for pil in catalog["foundations"]},
        "novel": {nov["id"] for nov in catalog["novel"]},
        "boundaries": {bnd["id"] for bnd in catalog["boundaries"]},
    }
    for it in catalog["chronology"]:
        for lnk in it.get("perfecthash_links", []):
            jv = lnk.get("jump_view")
            tid = lnk.get("target_id")
            if jv:
                if jv not in valid_targets:
                    raise ValueError(f"Unknown jump_view {jv!r} in {it['id']}")
                if tid and tid not in valid_targets[jv]:
                    raise ValueError(
                        f"Unknown target_id {tid!r} for view {jv!r} in {it['id']}"
                    )

    for term in catalog.get("lineage_terminals", []):
        tv = term.get("view")
        tt = term.get("target_id")
        if tv not in valid_targets or tt not in valid_targets[tv]:
            raise ValueError(
                f"Invalid lineage_terminals target {tv!r}:{tt!r} in {term.get('id')!r}"
            )
        for pid in term.get("parents", []):
            if pid not in valid_targets["chronology"]:
                raise ValueError(
                    f"Invalid lineage_terminals parent {pid!r} in {term.get('id')!r}"
                )

    # 4. Tooltip key completeness (scan unescaped HTML strings so quotes match)
    tip_keys_used = set(re.findall(r'data-ph-tip="([^"]+)"', unescaped_prose))
    for cat in catalog["sota_explorer"]["categories"]:
        for col in cat["columns"]:
            if col.get("tip"):
                tip_keys_used.add(col["tip"])
    missing_tips = tip_keys_used - set(RESEARCH_TOOLTIPS.keys())
    if missing_tips:
        raise ValueError(
            f"Undefined tooltip keys referenced in prose: {sorted(missing_tips)}"
        )

    # 5. Validate every paper_id, page bound, and exhibit_id
    cited_papers: set[str] = set()

    def check_cite(c: dict[str, Any], ctx: str) -> None:
        if c.get("exhibit_id"):
            if c["exhibit_id"] not in exhibit_ids:
                raise ValueError(f"{ctx}: unknown exhibit_id {c['exhibit_id']!r}")
            return
        pid = c.get("paper_id")
        if not pid or pid not in papers:
            raise ValueError(f"{ctx}: unknown paper_id {pid!r}")
        cited_papers.add(pid)
        pg = int(c.get("page", 1))
        max_pg = int(papers[pid]["pages"])
        if not (1 <= pg <= max_pg):
            raise ValueError(f"{ctx}: page {pg} out of bounds for {pid} (1..{max_pg})")

    for c in catalog.get("quick_exhibits", []):
        check_cite(c, "quick_exhibits")

    for item in catalog["chronology"]:
        if item.get("paper_id"):
            pid = item["paper_id"]
            if pid not in papers:
                raise ValueError(
                    f"chronology[{item['id']}]: unknown primary paper_id {pid!r}"
                )
            cited_papers.add(pid)
        if (
            item.get("primary_exhibit_id")
            and item["primary_exhibit_id"] not in exhibit_ids
        ):
            raise ValueError(f"chronology[{item['id']}]: unknown primary_exhibit_id")
        for c in item.get("citations", []):
            check_cite(c, f"chronology[{item['id']}]")

    for pil in catalog["foundations"]:
        for c in pil.get("citations", []):
            check_cite(c, f"foundations[{pil['id']}]")

    for nov in catalog["novel"]:
        for c in nov.get("closest_prior_citations", []):
            check_cite(c, f"novel[{nov['id']}]")

    for bnd in catalog["boundaries"]:
        for c in bnd.get("citations", []):
            check_cite(c, f"boundaries[{bnd['id']}]")

    for m in re.finditer(
        r'data-source-id="([^"]+)"\s+data-page="(\d+)"', unescaped_prose
    ):
        pid, pg_s = m.group(1), int(m.group(2))
        if pid not in papers:
            raise ValueError(f"Inline HTML link references unknown paper_id {pid!r}")
        cited_papers.add(pid)
        if not (1 <= pg_s <= int(papers[pid]["pages"])):
            raise ValueError(f"Inline HTML link page {pg_s} out of range for {pid}")

    for m in re.finditer(r'data-exhibit-id="([^"]+)"', unescaped_prose):
        ex_id = m.group(1)
        if ex_id not in exhibit_ids:
            raise ValueError(
                f"Inline HTML link references unknown exhibit_id {ex_id!r}"
            )

    uncited = set(papers.keys()) - cited_papers
    if uncited:
        raise ValueError(
            f"Papers in papers.json not cited anywhere in catalog: {sorted(uncited)}"
        )


def sync_research_catalog_files() -> tuple[Path, Path]:
    catalog = build_catalog()
    catalog_path = RESEARCH_DIR / "catalog.json"
    catalog_path.write_text(
        json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    js_path = ASSETS_DIR / "research-data.js"
    js_payload = json.dumps(catalog, indent=2, ensure_ascii=False)
    js_content = (
        "// Auto-generated by perfecthash.docs.build_research_catalog.\n"
        "// Do not edit by hand; run `uv run ph docs sync`.\n"
        f"globalThis.PERFECTHASH_RESEARCH_DATA = {js_payload};\n"
    )
    js_path.write_text(js_content, encoding="utf-8")
    return catalog_path, js_path


def render_research_markdown_for_llms(base_url: str) -> str:
    """Render a clean Markdown summary of all 4 Research sections for llms-full.txt."""
    catalog = build_catalog()
    block_end_re = re.compile(
        r"</(?:p|li|div|ul|h[1-6]|td|th)>|<br\s*/?>", re.IGNORECASE
    )
    tag_re = re.compile(r"<[^>]+>")
    ws_re = re.compile(r"[ \t]+")

    def strip_html(s: str) -> str:
        spaced = block_end_re.sub(" ", s)
        cleaned = html.unescape(tag_re.sub("", spaced))
        return ws_re.sub(" ", cleaned).strip()

    lines = [
        f"Interactive split-pane research hub: {base_url}/research/",
        f"Structured JSON catalog: {base_url}/research/catalog.json",
        "",
        "## Section 1: Chronological Progression (1960-2026)",
        "",
    ]
    for it in catalog["chronology"]:
        yr = it.get("year_display", it["year"])
        cinfo = it.get("citation_info", {})
        if cinfo.get("cited_by_count") is not None:
            c_suffix = f" · {cinfo['cited_by_count']} OpenAlex citations"
        elif cinfo.get("kind") == "codebase":
            c_suffix = " · Open-source codebase"
        else:
            c_suffix = ""
        lines.append(
            f"### {yr} · {it['title']} ({it['authors']}; {it['venue']}{c_suffix})"
        )
        if cinfo.get("doi"):
            lines.append(f"DOI: {cinfo['doi']}")
        for work in cinfo.get("works", []):
            scope = work.get("count_scope")
            edition = ""
            if scope == "reprint":
                edition = f" ({work['openalex_year']} reprint)"
            elif scope == "merged_journal_record":
                edition = f" ({work['openalex_year']} merged journal record)"
            elif work.get("openalex_year"):
                edition = f" ({work['openalex_year']})"
            count = work.get("cited_by_count")
            if count is not None:
                label = f"{count} OpenAlex citations"
            elif work["kind"] == "codebase":
                label = "Codebase"
            else:
                label = "No verified count"
            link = work.get("openalex_doi") or work.get("doi")
            if not link and work.get("openalex_id"):
                link = f"https://openalex.org/{work['openalex_id']}"
            suffix = f" · {link}" if link else ""
            lines.append(f"- {work['title']}{edition} · {label}{suffix}")
        lines.append(strip_html(it["summary_html"]))
        if it.get("repos"):
            repos_s = ", ".join(f"[{r['label']}]({r['url']})" for r in it["repos"])
            lines.append(f"Source repositories: {repos_s}.")
        if it.get("perf"):
            p = it["perf"]
            lines.append(
                f"Empirical comparison ({p['contract_label']}): "
                f"Published claim: {strip_html(p['claimed_html'])} "
                f"Modern re-run: {strip_html(p['rerun_html'])} "
                f"PerfectHash: {strip_html(p['perfecthash_html'])}"
            )
        lines.append("")

    lines.extend(["## Section 2: Foundations PerfectHash Builds Upon", ""])
    if catalog.get("foundations_primer_html"):
        lines.extend(
            [
                "### Four Distinct Lookup Tasks Primer",
                strip_html(catalog["foundations_primer_html"]),
                "",
            ]
        )

    sota_cats = catalog.get("sota_explorer", {}).get("categories", [])
    if sota_cats:
        lines.extend(
            [
                "### Cross-Hardware Apples-to-Apples SOTA Benchmark Explorer",
                "",
            ]
        )
        for cat in sota_cats:
            lines.append(f"#### {cat['tab_label']}")
            lines.append(
                f"{strip_html(cat['question_html'])} {strip_html(cat['takeaway_html'])}"
            )
            if cat.get("highlights"):
                hl_str = "; ".join(
                    f"{h['axis']}: {h['winner']}" for h in cat["highlights"]
                )
                lines.append(f"Highlights: {hl_str}.")
            lines.append(strip_html(cat["method_html"]))
            cols = [c for c in cat.get("columns", []) if c["key"] != "bpk"]
            for sys_entry in cat.get("systems", []):
                sys_name = strip_html(sys_entry["system_html"])
                bpk_val = sys_entry["bpk"]
                space = f"{bpk_val:.2f} bpk" if bpk_val is not None else "space n/a"
                for run in sys_entry.get("runs", []):
                    metrics = []
                    for col in cols:
                        val = run.get(col["key"])
                        if val is not None:
                            fmt = f"{float(val):.{col.get('decimals', 2)}f}"
                            metrics.append(f"{col['label']}={fmt} {col['unit']}")
                    metric_str = ", ".join(metrics)
                    if run.get("build_boundary"):
                        metric_str += f" ({run['build_boundary']})"
                    lines.append(
                        f"- {sys_name} ({run['case_label']}, {space})"
                        f" on {run['machine_label']}: "
                        f"{metric_str}"
                    )
            lines.append("")

    for pil in catalog["foundations"]:
        lines.append(f"### {pil['pillar_tag']}: {pil['title']}")
        lines.append(strip_html(pil["body_html"]))
        if pil.get("perf"):
            pp = pil["perf"]
            lines.append(
                f"Empirical comparison ({pp['contract_label']}): "
                f"Baseline: {strip_html(pp['claimed_html'])} "
                f"Modern fleet: {strip_html(pp['rerun_html'])} "
                f"PerfectHash: {strip_html(pp['perfecthash_html'])}"
            )
        lines.append("")

    lines.extend(["## Section 3: Novel Contributions in PerfectHash", ""])
    lines.extend([strip_html(catalog["section_headers"]["novel"]["subtitle_html"]), ""])
    cat_by_id = {c["id"]: c for c in catalog["novel_categories"]}
    current_cat = None
    for nov in catalog["novel"]:
        if nov["category_id"] != current_cat:
            current_cat = nov["category_id"]
            lines.append(f"### {cat_by_id[current_cat]['title']}")
            lines.append("")
        lines.append(f"#### {nov['badge']}: {nov['title']}")
        lines.append(f"Problem encountered: {strip_html(nov['problem_html'])}")
        lines.append(f"Hardware and solver impact: {strip_html(nov['hurts_html'])}")
        lines.append(f"PerfectHash solution: {strip_html(nov['solution_html'])}")
        if nov.get("applies_html"):
            lines.append(f"Applicable key sets: {strip_html(nov['applies_html'])}")
        if nov.get("impact"):
            imp = nov["impact"]
            lines.append(
                f"Measured result ({imp['contract_label']}): "
                f"Prior baseline: {strip_html(imp['claimed_html'])} "
                f"Mechanism effect: {strip_html(imp['rerun_html'])} "
                f"PerfectHash: {strip_html(imp['perfecthash_html'])}"
            )
        lines.append("")

    lines.extend(["## Section 4: Engineering Boundaries & Where Current SOTA Wins", ""])
    for bnd in catalog["boundaries"]:
        lines.append(
            f"### {bnd['boundary_tag']}: {bnd['title']} ({bnd['winner_label']})"
        )
        lines.append(strip_html(bnd["body_html"]))
        if bnd.get("perf"):
            bp = bnd["perf"]
            lines.append(
                f"Empirical boundary ({bp['contract_label']}): "
                f"Regime: {strip_html(bp['claimed_html'])} "
                f"Why SOTA wins: {strip_html(bp['rerun_html'])} "
                f"Advisor guidance: {strip_html(bp['perfecthash_html'])}"
            )
        lines.append("")

    return "\n".join(lines).strip()


def build_research_search_entries() -> list[dict[str, Any]]:
    """Build Quarto search.json index records covering all 4 /research/ sections."""
    catalog = build_catalog()
    block_end_re = re.compile(
        r"</(?:p|li|div|ul|h[1-6]|td|th)>|<br\s*/?>", re.IGNORECASE
    )
    tag_re = re.compile(r"<[^>]+>")
    ws_re = re.compile(r"[ \t]+")

    def strip_html(s: str) -> str:
        spaced = block_end_re.sub(" ", s)
        cleaned = html.unescape(tag_re.sub("", spaced))
        return ws_re.sub(" ", cleaned).strip()

    page_title = "Research, Lineage & Novel Contributions"
    headers = catalog["section_headers"]

    chron_text = " ".join(
        [
            strip_html(headers["chronology"]["subtitle_html"]),
            *(
                f"{it['year']} {it['title']} ({it['authors']}; {it['venue']}) "
                f"{strip_html(it['summary_html'])}"
                for it in catalog["chronology"]
            ),
        ]
    )
    graph_text = (
        "Interactive OpenAlex citation and influence DAG across 8 topic swimlanes "
        "(1960 to 2026) and 4 PerfectHash synthesis terminals: "
        + ", ".join(
            f"{it['short_label']} ({it['year']})" for it in catalog["chronology"]
        )
    )
    foundations_text = " ".join(
        [
            strip_html(headers["foundations"]["subtitle_html"]),
            strip_html(catalog.get("foundations_primer_html", "")),
            *(
                f"{pil['pillar_tag']} {pil['title']}: {strip_html(pil['body_html'])}"
                for pil in catalog["foundations"]
            ),
            *(
                f"{cat['tab_label']}: {strip_html(cat['takeaway_html'])}"
                for cat in catalog.get("sota_explorer", {}).get("categories", [])
            ),
        ]
    )
    novel_text = " ".join(
        [
            strip_html(headers["novel"]["subtitle_html"]),
            *(
                f"{nov['badge']} {nov['title']}: {strip_html(nov['problem_html'])} "
                f"{strip_html(nov['solution_html'])} "
                f"{strip_html(nov['impact']['perfecthash_html'])}"
                for nov in catalog["novel"]
            ),
        ]
    )
    boundaries_text = " ".join(
        [
            strip_html(headers["boundaries"]["subtitle_html"]),
            *(
                f"{bnd['boundary_tag']} {bnd['title']} ({bnd['winner_label']}): "
                f"{strip_html(bnd['body_html'])}"
                for bnd in catalog["boundaries"]
            ),
        ]
    )

    return [
        {
            "objectID": "research/",
            "href": "research/",
            "title": page_title,
            "section": "Chronological Progression (1960-2026)",
            "text": chron_text,
        },
        {
            "objectID": "research/#lineage-citation-graph",
            "href": "research/#lineage-citation-graph",
            "title": page_title,
            "section": "OpenAlex Lineage & Citation Graph",
            "text": graph_text,
        },
        {
            "objectID": "research/#sota-cross-hardware-matrix",
            "href": "research/#sota-cross-hardware-matrix",
            "title": page_title,
            "section": "What We Build Upon & SOTA Benchmark Explorer",
            "text": foundations_text,
        },
        {
            "objectID": "research/#novel-cat-algorithmic",
            "href": "research/#novel-cat-algorithmic",
            "title": page_title,
            "section": "Novel Contributions (15 Algorithmic & Systems Advances)",
            "text": novel_text,
        },
        {
            "objectID": "research/#section-boundaries",
            "href": "research/#section-boundaries",
            "title": page_title,
            "section": "Boundaries & Where Current SOTA Wins",
            "text": boundaries_text,
        },
    ]


def main() -> int:
    c_path, js_path = sync_research_catalog_files()
    cat = json.loads(c_path.read_text(encoding="utf-8"))
    print(
        f"Built {c_path.relative_to(REPO_ROOT)} and {js_path.relative_to(REPO_ROOT)}:"
        f" {len(cat['papers'])} papers, {len(cat['chronology'])} chronology entries,"
        f" {len(cat['foundations'])} foundation pillars, {len(cat['novel'])} novel"
        f" contributions, {len(cat['boundaries'])} boundary cards,"
        f" {len(cat['tooltips'])} tooltips."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
