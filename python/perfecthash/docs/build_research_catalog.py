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
                "First-Party Research & Microarchitectural Engineering (No Known Prior"
                " Art)"
            ),
            "title": "Novel Contributions in PerfectHash",
            "subtitle_html": (
                "Across our survey through the "
                + pdf("mphf_survey26", 1, "2026 ACM Computing Surveys MPHF synthesis")
                + ", we separated the mechanisms PerfectHash <em>adapts</em> "
                "(credited in"
                f" What We Build Upon) from <strong>{num_novel} first-party"
                " contributions</strong> with no identified prior art, organized into"
                " <strong>Algorithmic &amp; Mathematical Advancements</strong> versus"
                " <strong>Systems, Silicon &amp; Runtime Engineering</strong>."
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
            if item["system_id"].startswith("nbperf"):
                row["build_boundary"] = "source_generation"
                row["notes"] = "Source generation only. Compilation excluded."
            elif item["system_id"].startswith("ptrhash"):
                row["notes"] = receipt["versions"]["PtrHash"]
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
            "pillar_tag": "Foundation 1 · Direct Caller-ID Retrieval",
            "subsystem": "Chm01 (CPU) & Chm02 (CUDA)",
            "title": (
                "From CHM92 Acyclic 2-Graphs to Sub-Nanosecond Caller-ID Lookups"
                " Without Perm[]"
            ),
            "citations": [
                {
                    "paper_id": "erdos60",
                    "page": 5,
                    "label": "Erdos & Renyi 1960 (p. 5)",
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
                    "page": 2,
                    "label": "Othello 2017 (p. 2 · XOR Control)",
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
                "<p>Modern MPHF literature largely focuses on squeezing"
                f" {tip('bpk', 'bits per key')} from <code>2.6</code> toward the"
                " <code>1.4427 bpk</code> theoretical floor when returning an"
                " <em>arbitrary</em> solver-chosen slot in <code>0 .. N-1</code>. In"
                " systems software (symbol resolvers, database dictionary IDs,"
                " compiler opcode dispatch, packet routing, HFT order books), callers"
                " frequently need key <code>k</code> to return a <strong>specific"
                " caller-chosen ID</strong>. Attaching a <code>32 bits/key</code>"
                " <code>Perm[slot]</code> array behind an arbitrary-slot MPHF adds a"
                " dependent second memory read that cannot start until the MPHF"
                " finishes.</p><p>PerfectHash builds on"
                f" {pdf('chm92', 2, 'Czech, Havas, and Majewski (1992)')} because an"
                f" {tip('order-preserving', 'order-preserving')}"
                f" {tip('2-graph', '2-graph')} folds the target mapping directly into"
                " the two vertex weights: <code>Assigned[v1] + Assigned[v2]</code>"
                " returns your exact ID in a single parallel step"
                f" ({tip('mlp-mshr', 'MLP = 2')}, zero dependent second hop, and 2"
                " random loads instead of 3-hypergraph"
                " <code>MWHC</code>/<code>VFunc</code>'s 3 loads). Up to ~1M-10M keys"
                " (where <code>Assigned16</code>/<code>Assigned32</code> fits inside"
                f" L1/L2/L3 cache or 96 MiB {tip('3d-vcache', '3D V-Cache')}), this"
                " eliminates an entire serialized cache hop.</p>"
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
                {"paper_id": "iblt11", "page": 3, "label": "IBLT 2011 (p. 3)"},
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
                f' trick") after XOR-cell peeling '
                f"in {pdf('iblt11', 3, 'Invertible Bloom Lookup Tables (2011)')}.</li>"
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
            "subsystem": "Curated Symmetric 6-Hash Family, SplitMix64 & Philox",
            "title": (
                "Moving Past 'Jenkins Is Good Enough': Universal Multiply-Shift,"
                " Marsaglia Xorshift, SplitMix64 & Philox"
            ),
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
                " early <code>CHD</code>/<code>BDZ</code>) spent 18 to 25 serial"
                f" {tip('arx', 'ARX')} instructions in Bob Jenkins'"
                " <code>lookup2</code>/<code>lookup3</code> on every integer lookup,"
                " while dynamic hash tables adopted 26-cycle"
                f" {tip('prf', 'keyed SipHash-2-4')} to defend against adversarial"
                " hash-flooding inserts. Static perfect hashing enjoys a friendlier"
                " threat model: the entire key set is verified collision-free before"
                " queries begin.</p><p>PerfectHash builds directly on"
                f" {pdf('multiplyshift97', 3, 'Dietzfelbinger Multiply-Shift (1997)')},"
                f" {pdf('marsaglia03', 1, 'Marsaglia Xorshift (2003)')},"
                " <code>MurmurHash3</code> /"
                f" {pdf('splitmix14', 13, 'SplitMix64 (2014)')}, and"
                f" {pdf('philox11', 7, 'Philox (2011)')}: <code>CompactPilot</code>"
                " mixes 64-bit keys with <code>SplitMix64</code>, GPU"
                " <code>Chm02</code> draws parallel candidate seeds from"
                " <code>Philox4x32-10</code>, and 2-graph lookups use six curated"
                " 2-to-5-instruction symmetric integer mixers that lower 1-to-1 into"
                " SIMD vector lanes.</p>"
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
                "<p>Traditional CHM implementations faced an ugly trade-off: use"
                " integer modulus <code>hash % V</code> for smooth <code>V ="
                " ceil(2.09N)</code> sizing (paying ~20-cycle hardware"
                " <code>div</code> instructions on every leg, as in <code>CMPH</code>"
                " and <code>nbperf</code>), or round <code>V</code> up to a power of"
                " two for single-cycle <code>&amp; Mask</code> masking. Power-of-two"
                " rounding hits a <strong>4x memory cliff</strong> right at <code>N ="
                " 32,768</code>: vertex count jumps from <code>65,536</code> to"
                " <code>131,072</code> <em>and</em> element width doubles from"
                " <code>uint16_t</code> to <code>uint32_t</code> (<code>128 KiB -&gt;"
                " 512 KiB</code>).</p><p>Adopting"
                f" {pdf('fastrange19', 2, 'Lemire FastRange32 (2019)')} across two"
                f" disjoint {tip('bipartite-graph', 'bipartite')} banks (<code>[0,"
                " M1)</code> and <code>[M1, M1 + M2)</code>) retired modulus masking"
                " completely: vertex counts scale smoothly at <code>~2.10N</code> with"
                " zero divisions, 2-byte <code>Assigned16</code> tables stay active"
                " all the way to <code>65,536</code> keys, and literal key"
                " <code>0</code> can never self-loop.</p>"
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
                " L3 cache (<code>~420 MiB</code> at 50M keys), whereas a compact"
                " ~2.6-bit index fits 50M keys in ~16.7 MiB (staying resident inside"
                " L3 cache or GPU L2). PerfectHash's <code>CompactPilot</code> tier"
                f" stands directly on {pdf('fch90', 8, 'FCH')},"
                f" {pdf('pthash21', 4, 'PTHash')}, {pdf('phobic24', 5, 'PHOBIC')}, and"
                f" especially {pdf('ptrhash25', 4, 'PtrHash (SEA 2025)')}: it adopts"
                " skewed heavy-first buckets, uncompressed 8-bit <code>uint8_t</code>"
                f" {tip('pilot-byte', 'pilots')},"
                f" {tip('cuckoo-eviction', 'bucket-cuckoo eviction')}, and 32-ahead"
                f" {tip('d32-prefetch', 'streaming software prefetch')}.</p><p>Where"
                " <code>CompactPilot</code> diverges is cross-target simplicity and"
                f" GPU parallelism: we replace {tip('elias-fano', 'Elias-Fano')}"
                " rank/select bit-scans with a flat <code>uint32_t Remap[]</code>"
                " array (~1% overflow slots) and floating-point/LUT bucket skew with"
                " pure integer quadratic math so the identical layout executes"
                " branchlessly in CPU SIMD, 40 KiB WebAssembly, and zero-copy CUDA"
                " <code>device_view</code> kernels.</p>"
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
                " switch or function pointers, losing 30% to 3x throughput on hot"
                " L1/L2 batches. Full compiler backends like LLVM OrcJIT or CUDA NVRTC"
                " recover ahead-of-time speed, at the cost of tens of megabytes of"
                " binary dependencies and 5 to 90 milliseconds of compile"
                " latency.</p><p>Following"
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
                "Closed-form random-graph and modular-algebra laws, linearizable"
                " lock-free GPU atomic protocols, TLB-bounded subcritical bipartite"
                " sizing, and constant-time parallel prefix algorithms."
            ),
        },
        {
            "id": "engineering",
            "eyebrow": "Part II · Microarchitecture, Micro-JITs & Parallel Search",
            "title": "Systems, Silicon & Runtime Engineering",
            "toc_group": "Systems & Silicon",
            "description_html": (
                "Hardware-level optimizations and empirical search pipelines targeting"
                " L1d way predictors, CPU Branch Target Buffers, DRAM MSHR pipelines,"
                " W^X browser sandboxes, cross-ISA bit-permutation units, parallel"
                " multi-predicate graph auto-tuning, and FPGA/XDP/mmap deployment."
            ),
        },
    ]


def _build_novel() -> list[dict[str, Any]]:
    base_blob = "https://github.com/tpn/perfecthash/blob/14b6026a77c61b477f65637d2c67c8e4b9468ace"
    items: list[dict[str, Any]] = [
        # =====================================================================
        # PART I: ALGORITHMIC & MATHEMATICAL ADVANCEMENTS (6 items)
        # =====================================================================
        {
            "id": "equal-sum-xsmrx",
            "category_id": "algorithmic",
            "toc_label": "Equal-Sum 4-Cycles & XSMRX",
            "badge": "Algorithmic 1 · Hash & Cycle Algebra",
            "area": "Structured-Key Acyclicity",
            "title": (
                "Equal-Sum 1/B^2 Four-Cycle Law & Cross-Ring Pre-Multiply Mixing"
                " (XorShiftMultiplyRX)"
            ),
            "closest_prior_citations": [
                {
                    "paper_id": "multiplyshift97",
                    "page": 3,
                    "label": "Closest: Dietzfelbinger 1997 (p. 3)",
                },
                {
                    "exhibit_id": "perfecthash-curated-6hash",
                    "label": "Code Exhibit · 6-Hash Algebra",
                },
            ],
            "source_links": [
                {
                    "label": "include/PerfectHash/PerfectHash.h",
                    "url": f"{base_blob}/include/PerfectHash/PerfectHash.h#L2329-L2408",
                },
                {
                    "label": "src/PerfectHash/GraphAvxHash.hpp",
                    "url": f"{base_blob}/src/PerfectHash/GraphAvxHash.hpp",
                },
            ],
            "problem_html": (
                "<p>Textbook hash analyses assume keys behave like uniform random"
                " integers. Real systems integer keys rarely look like uniform,"
                " Poisson, Gaussian, or Zipf curves: <strong>virtual addresses"
                " (<code>VA</code>s), heap and slab pointers, aligned array or file"
                " byte offsets, and subnet blocks</strong> share constant high-bit"
                " region prefixes, snap low bits to power-of-two hardware alignment"
                " grids (<code>4 B</code>, <code>8 B</code>, <code>16 B</code>,"
                " <code>64 B</code> cache lines, <code>4 KiB</code> pages), and step"
                " through middle bits in bursty local arithmetic strides"
                " (<code>+16</code>, <code>+32</code>, <code>+48</code>,"
                " <code>+64</code>) separated by cold address gaps.</p>"
                "<p>When we fed real virtual-address tables into Dietzfelbinger's"
                " single-multiply <code>MultiplyShiftRX</code> (the lowest-latency,"
                " most SIMD-amenable hash in PerfectHash), classic power-of-two"
                " solving took <code>31,956</code> attempts on"
                " <code>HologramWorld-31016</code> (<code>200,385</code> on"
                " pre-odd-seed <code>MultiplyShiftR</code>). A 20M-trial 4x B300"
                " measurement gives odd-seed <code>MultiplyShiftRX</code> a solve"
                " ratio of <code>p = 0.00299%</code> (<code>1 in 33,453</code>),"
                " meaning a"
                f" {tip('geometric-solve-bound', 'geometric 99.9% budget')} of"
                " <code>N_99.9% = 231,082</code> draws.</p>"
                "<p>On 283K-key <code>msedge-283263</code> (<code>V ="
                " 1,048,576</code>, <code>8.83 &times; 10^13</code> additive"
                " quadruples), single-node CPU search ran <code>&gt;17.2"
                " CPU-hours</code> without solving and <code>209M</code> unbiased"
                " random 4x B300 draws saw zero hits, yet solutions <em>do</em>"
                " exist. Fixed-<code>Seed1</code> collision contraction across"
                " <code>19.33B</code> candidates on 4x B200 and 4x B300 found"
                " <strong>7 independently verified <code>MultiplyShiftRX</code>"
                " solutions</strong> (<code>p = 3.62 &times; 10^-10</code> ="
                " <strong>1 in 2.76 billion</strong>, <code>N_99.9% = 19.1"
                " billion</code>), hitting the first verified solution in"
                " <strong>24.5 to 25.0 seconds</strong>.</p>"
            ),
            "hurts_html": (
                "<p>Aligned, bursty arithmetic strides pack hundreds of billions to"
                " tens of trillions of"
                f" high-{tip('additive-energy', 'additive-energy')} equal-sum"
                " quadruples (<code>k1 + k2 == k3 + k4</code>) into ordinary address"
                " sets. Because mod-<code>2^32</code> multiplication distributes"
                " linearly over integer addition, any quadruple whose multiplied"
                " values do not carry across a bucket boundary preserves its bucket"
                " sum on <em>both</em> hash legs simultaneously, creating"
                f" {tip('equal-sum-4cycle', 'K_{2,2} 4-cycles')} at rate"
                " <code>&propto; 1 / B^2</code>.</p>"
                "<p>Splitting vertices into tight <code>2.10N</code> bipartite"
                " FastRange banks narrows <code>B</code> (<code>2x</code> on"
                " <code>HologramWorld-31016</code>, <code>3.53x</code> on"
                " <code>msedge-283263</code>) and amplifies 4-cycle density"
                " <strong>4x to 12.4x</strong>, driving <code>msedge-283263</code>"
                " <code>2.10N</code> single-multiply <code>min &beta;_1</code> to"
                " <code>447</code> even after <code>c2</code> sieving.</p>"
                "<p>Think of Formula 1 lap times: once a lookup already runs at"
                " <code>~0.5 ns/key</code>, shaving the final"
                " <code>~0.05-0.10 ns/key</code> (one extra xorshift, 1 to 2 cycles)"
                " hits an exponential solve-effort wall, jumping from single-digit"
                " draws to hundreds of thousands or billions of attempts.</p>"
            ),
            "solution_html": (
                "<p>This yields a crisp engineering split. For <strong>offline table"
                " generation chasing absolute minimum lookup latency</strong> with"
                " multi-GPU compute (4x/8x NVIDIA B200 or B300 nodes) or offline"
                " patience, <code>MultiplyShiftRX</code> delivers the speed-of-light"
                " 2-op/leg SIMD kernel (<code>0.043 ns/key</code> AVX-512"
                " <code>HashKeys</code>, <code>0.363-0.417 ns/key</code> AOT"
                " lookup). <code>HologramWorld-31016</code> solves in <code>43"
                " ms</code> on 1x RTX 5080, and <code>msedge-283263</code> solves"
                " end-to-end in <code>26.4 s</code> on 4x B200 via <code>Chm02"
                " --UseFixedSeed1Contraction</code> (fastest sweep hit in"
                " <code>24.5-25.0 s</code> on 4x B200/B300; ~<code>12.5-13.2"
                " s</code> projected on 8x B200/B300).</p>"
                "<p>If you are willing to pay <strong>one extra <code>GF(2)</code>"
                " right-xorshift</strong> (<code>+2</code> native SIMD ops,"
                " <code>1-2</code> cycles per leg, <code>0.053 ns/key</code> AVX-512"
                " <code>HashKeys</code>), <code>XorShiftMultiplyRX</code> performs"
                f" {tip('cross-ring-mixing', 'cross-ring mixing')} before odd"
                " multiplication, shattering additive linearity.</p>"
                "<p>That single pre-multiply xorshift lifts solve odds by <strong>4"
                " to 9 orders of magnitude</strong>: from <code>1 in 33,453</code>"
                " and <strong>1 in 2.76 billion</strong> up to <code>1 in 1.7</code>"
                " to <code>1 in 4.6</code> on Classic Pow2"
                " (<code>21.96%-58.10%</code>, <code>N_99.9% = 8 to 28</code>) and"
                " <code>1 in 3.2</code> to <code>1 in 4.0</code> across symmetric and"
                " asymmetric FastRange layouts (<code>25.25%-31.65%</code>,"
                " <code>N_99.9% = 19 to 24</code>).</p>"
                '<table class="ph-mini-table"><thead><tr>'
                "<th>Dataset &amp; Layout</th><th>Hash &amp; Mode</th>"
                "<th>Solve Ratio p</th><th>Solve Odds</th><th>N_99.9%</th>"
                "</tr></thead><tbody>"
                "<tr><td><code>HologramWorld-31016</code> Pow2</td>"
                "<td><code>MultiplyShiftR</code> (raw / odd)</td>"
                "<td><code>0.00044%</code> / <code>0.00169%</code></td>"
                "<td><code>1 in 224,774</code> / <code>1 in 59,011</code></td>"
                "<td><code>1.55M</code> / <code>408K</code></td></tr>"
                "<tr><td><code>HologramWorld-31016</code> Pow2</td>"
                "<td><code>MultiplyShiftRX</code> (odd / c2 sieve)</td>"
                "<td><code>0.00299%</code> / <code>0.0601%</code></td>"
                "<td><code>1 in 33,453</code> / <code>1 in 1,663</code></td>"
                "<td><code>231K</code> / <code>11.5K</code></td></tr>"
                "<tr><td><code>HologramWorld-31016</code> FastRange</td>"
                "<td><code>Mulshrolate4RX</code> / <code>XorShiftMultiplyRX</code></td>"
                "<td><code>0.00053%</code> / <code>26.85%-31.65%</code></td>"
                "<td><code>1 in 188,725</code> / <code>1 in 3.2-3.7</code></td>"
                "<td><code>1.30M</code> / <code>19-23</code></td></tr>"
                "<tr><td><code>msedge-283263</code> Pow2</td>"
                "<td><code>MultiplyShiftRX</code> (Fixed-<code>Seed1</code>)</td>"
                "<td><code>3.62e-10</code></td>"
                "<td><strong>1 in 2.76 billion</strong></td>"
                "<td><code>19.1B</code></td></tr>"
                "<tr><td><code>msedge-283263</code> Pow2 / FastRange</td>"
                "<td><code>XorShiftMultiplyRX</code></td>"
                "<td><code>58.10%</code> / <code>25.25%-29.78%</code></td>"
                "<td><code>1 in 1.7</code> / <code>1 in 3.4-4.0</code></td>"
                "<td><code>8</code> / <code>20-24</code></td></tr>"
                "</tbody></table>"
            ),
            "applies_html": (
                '<p class="ph-applies-intro">Any static key set with shared high-bit'
                " prefixes, power-of-two byte/page alignment, or local arithmetic runs"
                " exhibits elevated additive energy and benefits directly from"
                " <code>XorShiftMultiplyRX</code>:</p>"
                '<div class="ph-applies-grid">'
                '<div class="ph-applies-item"><strong>Virtual Addresses &amp; Code'
                " PCs</strong><span>JIT code-cache maps, profiler &amp;"
                " stack-unwinder program counters, shared-library symbol offsets, and"
                " binary relocation tables.</span></div>"
                '<div class="ph-applies-item"><strong>Heap, Slab &amp; Arena'
                " Pointers</strong><span>Live object pointers from size-class"
                " allocators (<code>jemalloc</code>, <code>mimalloc</code>,"
                " <code>tcmalloc</code>), ECS game pools, and compiler AST/IR"
                " arenas.</span></div>"
                '<div class="ph-applies-item"><strong>GPU Buffers &amp; Paged'
                " KV-Caches</strong><span>CUDA device tensor slice addresses, LLM"
                " paged-attention KV-cache block pointers, and bindless descriptor"
                " handles.</span></div>"
                '<div class="ph-applies-item"><strong>Storage, Columnar &amp; Mmap'
                " Offsets</strong><span><code>mmap</code> record byte offsets,"
                " Parquet/Arrow/Lance page &amp; row-group offsets, B-tree page IDs,"
                " and <code>4 KiB</code> LBAs.</span></div>"
                '<div class="ph-applies-item"><strong>Network Prefixes &amp; Hardware'
                " MMIO</strong><span>Allocated IPv4/IPv6 CIDR subnet blocks, BGP route"
                " prefixes, VLAN flow keys, and strided PCIe BAR / MMIO register"
                " maps.</span></div>"
                '<div class="ph-applies-item"><strong>Composite IDs &amp; Quantized'
                " Ticks</strong><span>Bit-packed <code>(shard &lt;&lt; k) | seq</code>"
                " primary keys, order-book price-tick ladders, and fixed-cadence"
                " sensor timestamps.</span></div>"
                "</div>"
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
                    "Exact Solve Ratios, Geometric N_99.9% Bounds & Blackwell GPU"
                    " Runtimes"
                ),
                "claimed_html": (
                    "<code>MultiplyShiftRX</code> Classic Pow2:"
                    " <code>HologramWorld-31016</code> <code>1 in 33,453</code>"
                    " (<code>p = 0.00299%</code>, <code>N_99.9% = 231K</code>,"
                    " <code>43 ms</code> 1x RTX 5080); <code>msedge-283263</code>"
                    " <strong>1 in 2.76 billion</strong> (<code>p = 3.62e-10</code>,"
                    " <code>N_99.9% = 19.1B</code>, solved in <strong>24.5-25.0"
                    " s</strong> on 4x B200/B300)."
                ),
                "rerun_html": (
                    "Paying +1 xorshift (<code>XorShiftMultiplyRX</code>, 1-2 cyc):"
                    " <code>HologramWorld-31016</code> jumps to <code>1 in"
                    " 3.2-4.6</code> (<code>p = 21.96%-31.65%</code>,"
                    " <code>N_99.9% = 19-28</code>); <code>msedge-283263</code>"
                    " hits <code>1 in 1.7</code> Pow2 (<code>58.10%</code>) /"
                    " <code>1 in 3.4-4.0</code> FastRange (<code>N_99.9% ="
                    " 8-24</code>)."
                ),
                "perfecthash_html": (
                    "13,637-table OS binary corpus solves <strong>26.8x</strong>"
                    " faster (<code>4.15</code> draws/table); 24-table worst-case VA"
                    " suite takes <strong>417x less CPU</strong> at"
                    " <code>0.053 ns/key</code> SIMD hash &amp; <code>0.42-0.55"
                    " ns/key</code> lookup."
                ),
            },
        },
        {
            "id": "odd-seeds-and-c2-sieve",
            "category_id": "algorithmic",
            "toc_label": "Odd Seeds & c2 Histogram Sieve",
            "badge": "Algorithmic 2 · Seed Manifold & Sieving",
            "area": "Bijective Multipliers & L1 Histogram Screening",
            "title": (
                "Odd-Multiplier Bijection, 0x80000000 Fixed-Point Escape & Decoupled L1"
                " c2 Seed Sieving"
            ),
            "closest_prior_citations": [
                {
                    "paper_id": "bip_shockhash24",
                    "page": 4,
                    "label": "Closest: Bipartite ShockHash Pool (p. 4)",
                },
                {
                    "exhibit_id": "perfecthash-curated-6hash",
                    "label": "Code Exhibit · Seed Normalization & Sieve",
                },
            ],
            "source_links": [
                {
                    "label": "src/PerfectHashCuda/FixedSeed1Contraction.cu",
                    "url": (
                        "https://github.com/tpn/perfecthash/blob/main/"
                        "src/PerfectHashCuda/FixedSeed1Contraction.cu"
                    ),
                },
                {
                    "label": "src/PerfectHash/Graph.c",
                    "url": f"{base_blob}/src/PerfectHash/Graph.c",
                },
                {
                    "label": "include/PerfectHash/PerfectHash.h",
                    "url": f"{base_blob}/include/PerfectHash/PerfectHash.h",
                },
            ],
            "problem_html": (
                "<p>When drawing raw 32-bit random multipliers for ultra-minimal"
                " 2-instruction single-multiply AOT kernels, half of all seeds are even"
                " (destroying high key bits), and <em>every</em> odd multiplier mod"
                " <code>2^32</code> shares a hidden algebraic fixed point at <code>x ="
                " 0x80000000</code> (<code>(2k + 1) * 2^31 &equiv; 2^31 mod"
                " 2^32</code>).</p>"
            ),
            "hurts_html": (
                "<p>On non-bipartite tables or equal-shift legs containing"
                " sentinel/flag bit <code>0x80000000</code>, every odd seed"
                " deterministically self-loops or collides across legs, while testing"
                " <code>K1 * K2</code> candidate seed pairs via full 2-graph"
                " construction wastes quadratic memory traffic in L2/L3 cache.</p>"
            ),
            "solution_html": (
                "<p>We normalize multipliers to"
                f" {tip('odd-multiplier', 'bijective odd seeds')} paired with an"
                " alternating singly-even leg to escape the"
                f" {tip('fixed-point-80000000', '0x80000000 fixed point')}, then run"
                " a decoupled <code>O(K1 + K2)</code>"
                f" {tip('c2-sieve', 'L1/L2 c2 pair-collision histogram sieve')}"
                " to select sub-Poisson low-collision legs before building any"
                " 2-graph.</p>"
                "<p>For extreme offline <code>MultiplyShiftRX</code> targets, we"
                " apply <strong>Fixed-<code>Seed1</code> collision"
                " contraction</strong> (shipped in <code>Chm02"
                " --UseFixedSeed1Contraction</code>): contracting a"
                " low-<code>Q_2</code> Leg-1 seed's colliding buckets into ~32K"
                " spanning-star pairs catches equal-sum 4-cycles in ~1,830 pairs per"
                " candidate (<code>57x</code> less work than full 283K-key checking,"
                " sustaining <code>24.9M graphs/s</code> on 4x B200 and"
                " ~<code>50M/s</code> on 8x B200).</p>"
            ),
            "code_sample": {
                "title": (
                    "Decoupled L1 pair-collision score c2 = sum(count * (count - 1)"
                    " / 2)"
                ),
                "lang_badge": "C11 · L1-Resident Seed Sieve",
                "code": (
                    "uint64_t ScoreLegPairCollisions(const uint32_t *Keys, uint32_t N,"
                    " uint32_t Seed, uint32_t M)\n{\n    uint64_t PairCollisions = 0;\n"
                    "    for (uint32_t i = 0; i < N; ++i) {\n        uint32_t Bucket ="
                    " FastRange32(Keys[i] * (Seed | 1u), M);\n        PairCollisions +="
                    " Histogram[Bucket]++;\n    }\n    return PairCollisions;\n}"
                ),
            },
            "impact": {
                "contract_label": (
                    "Measured Solve-Probability Multipliers & Geometric N_99.9%"
                    " Reductions (4x B200/B300)"
                ),
                "claimed_html": (
                    "Raw <code>MultiplyShiftR</code> on"
                    " <code>HologramWorld-31016</code>:"
                    " <code>p = 0.00044%</code> (<code>1 in 224,774</code>,"
                    " <code>N_99.9% = 1.55M</code>); odd-seed + shift normalization"
                    " lifts <code>p</code> <strong>3.81x</strong> to <code>1 in"
                    " 59,011</code> (<code>N_99.9% = 408K</code>)."
                ),
                "rerun_html": (
                    "GPU <code>c2</code> sieving on <code>HologramWorld-31016</code>"
                    " <code>MultiplyShiftRX</code> lifts <code>p</code>"
                    " <strong>20.1x</strong> (<code>1 in 33,453 -&gt; 1 in"
                    " 1,663</code>, <code>N_99.9% = 11,483</code>; <code>315</code>"
                    " winners in <code>1.28 s</code> on 4x B300); <code>2.10N</code>"
                    " FastRange <code>Mulshrolate4RX</code> hits <code>p ="
                    " 0.00053%</code> (<code>N_99.9% = 1.30M</code>, <code>0.43"
                    " s</code> 1x RTX 5080)."
                ),
                "perfecthash_html": (
                    "Fixed-<code>Seed1</code> collision contraction"
                    " (<code>Chm02 --UseFixedSeed1Contraction</code>) solves"
                    " <code>HologramWorld-31016</code> in <code>69 ms</code> and"
                    " 283K <code>msedge-283263</code> end-to-end in <strong>26.4"
                    " s</strong> on 4x B200 (<code>24.9M/s</code>; 7 earlier"
                    " sweep winners in <code>19.33B</code> draws, <strong>1 in"
                    " 2.76 billion</strong>, fastest hit <code>24.5-25.0"
                    " s</code>)."
                ),
            },
        },
        {
            "id": "gpu-chm02-peeling",
            "category_id": "algorithmic",
            "toc_label": "Carry-Free GPU Modular Atomics",
            "badge": "Algorithmic 3 · Lock-Free GPU Peeling",
            "area": "CUDA Chm02 Order-Preserving Solver",
            "title": "Carry-Free Packed Modular-Sum GPU Incidence ((Edge << 32) | 1)",
            "closest_prior_citations": [
                {
                    "paper_id": "peeling14",
                    "page": 4,
                    "label": "Closest: CPU XOR Trick 2014 (p. 4)",
                },
                {
                    "paper_id": "parpeel14",
                    "page": 1,
                    "label": "Closest: Parallel Peeling 2014 (p. 1)",
                },
                {
                    "exhibit_id": "perfecthash-gpu-and-rawdog-kernels",
                    "label": "Code Exhibit · Graph.cu Atomic Kernel",
                },
            ],
            "source_links": [
                {
                    "label": "src/PerfectHashCuda/Graph.cu",
                    "url": f"{base_blob}/src/PerfectHashCuda/Graph.cu",
                },
            ],
            "problem_html": (
                "<p>On a CPU, the 2014 XOR peeling trick updates <code>degree</code>"
                " and <code>xor_edges</code> sequentially. GPU hardware has no fused"
                " <code>atomicAdd(degree) + atomicXor(edges)</code> instruction:"
                " parallel GPU peelers must either use two separate atomics (opening a"
                " race window where a thread sees <code>degree == 1</code> before a"
                " neighbor's <code>atomicXor</code> lands) or wrap a packed 64-bit word"
                " in an <code>atomicCAS</code> retry loop.</p>"
            ),
            "hurts_html": (
                "<p>When thousands of GPU threads peel 1M to 10M keys concurrently,"
                " high-degree hub vertices turn 64-bit <code>atomicCAS</code> loops"
                " into severe SM-side compare-and-swap storms, stalling Blackwell"
                " B200/B300 solves at <code>2,961 ms</code>.</p>"
            ),
            "solution_html": (
                "<p>We replace bitwise XOR with <strong>carry-free modular integer"
                " addition</strong> inside one 64-bit word: <code>(uint64_t(Edge)"
                " &lt;&lt; 32) | 1ULL</code>, updated via a single hardware"
                f" {tip('l2-rop-atomic', 'L2 ROP fetch_add')} on insert and one"
                " <code>fetch_sub</code> on peel.</p>"
                "<p>Because upper-half mod-<code>2^32</code> sums cannot carry"
                " downward and positive degrees in <code>[31:0]</code> never borrow"
                " across bit 32, the sole thread observing the <code>2 -&gt; 1</code>"
                " transition reads the exact remaining edge from bits"
                " <code>[63:32]</code> linearizably with zero CAS loops.</p>"
            ),
            "code_sample": {
                "title": (
                    "Linearizable single-atomic GPU degree + edge sum (zero CAS loops)"
                ),
                "lang_badge": "CUDA C++17 · cuda::atomic_ref<uint64_t> L2 ROP",
                "code": (
                    "// Packed 64-bit vertex state: bits [63:32] = mod-2^32 sum of"
                    " incident Edge IDs,\n//                             bits [31:0] "
                    " = live vertex Degree.\nusing DeviceAtomic64 ="
                    " cuda::atomic_ref<uint64_t, cuda::thread_scope_device>;\n\n"
                    "__device__ __forceinline__ uint64_t PackEdgeIncidence(uint32_t"
                    " Edge)\n{\n    return (static_cast<uint64_t>(Edge) << 32) |"
                    " 1ULL;\n}\n\n// 1. Insert edge: one 64-bit fetch_add increments"
                    " Degree [31:0] and adds Edge to [63:32].\n__device__"
                    " __forceinline__ void GraphCuAddEdge(\n    uint64_t *Vertices,"
                    " uint32_t Vertex, uint32_t Edge)\n{\n   "
                    " DeviceAtomic64(Vertices[Vertex]).fetch_add(\n       "
                    " PackEdgeIncidence(Edge), cuda::memory_order_relaxed);\n}\n\n//"
                    " 2. Peel leaf edge from neighbor: one 64-bit fetch_sub decrements"
                    " Degree and subtracts\n//    Edge without borrowing across bit"
                    " 32. When Degree drops 2 -> 1, bits [63:32] hold\n//    the"
                    " neighbor's sole remaining Edge ID directly.\n__device__"
                    " __forceinline__ bool GraphCuPeelNeighbor(\n    uint64_t"
                    " *Vertices, uint32_t Neighbor, uint32_t Edge, uint32_t"
                    " *OutNextLeafEdge)\n{\n    const uint64_t Delta ="
                    " PackEdgeIncidence(Edge);\n    const uint64_t NewState ="
                    " DeviceAtomic64(Vertices[Neighbor]).fetch_sub(\n        Delta,"
                    " cuda::memory_order_relaxed) - Delta;\n\n    if"
                    " (static_cast<uint32_t>(NewState) == 1u) {\n       "
                    " *OutNextLeafEdge = static_cast<uint32_t>(NewState >> 32);\n      "
                    "  return true;\n    }\n    return false;\n}"
                ),
            },
            "impact": {
                "contract_label": (
                    "CUDA Chm02 1M-10M Order-Preserving 2-Graph Construction"
                ),
                "claimed_html": (
                    "64-bit <code>atomicCAS</code> spin-peeling stalled at <code>2,961"
                    " ms</code> under hub contention."
                ),
                "rerun_html": (
                    "Single-instruction <code>fetch_sub</code> modular-sum cuts hub"
                    " solves <strong>33.9x-67.6x</strong> (down to <code>67.7"
                    " ms</code>)."
                ),
                "perfecthash_html": (
                    "10M-key GPU peel speeds up <strong>3.76x</strong> on RTX 5080 and"
                    " <strong>9.44x-9.52x</strong> on B200/GB300 (793 ms end-to-end 10M"
                    " solve)."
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
            "toc_label": "Asymmetric Bipartite & DTLB Law",
            "badge": "Algorithmic 5 · Graph & TLB Phase Law",
            "area": "Two-Constraint Subcritical Sizing",
            "title": (
                "Two-Constraint Subcritical Asymmetric Bipartite Law (a1 * a2 >= 1.10 +"
                " Hardware DTLB Reach)"
            ),
            "closest_prior_citations": [
                {
                    "paper_id": "chm92",
                    "page": 5,
                    "label": "Closest: Equal-Sized CHM92 (p. 5)",
                },
                {
                    "paper_id": "bip_shockhash24",
                    "page": 4,
                    "label": "Closest: Equal Bipartite ShockHash (p. 4)",
                },
            ],
            "source_links": [
                {
                    "label": "docs/asymmetric-bipartite-sizing.md",
                    "url": f"{base_blob}/docs/asymmetric-bipartite-sizing.md",
                },
                {
                    "label": "src/PerfectHash/Graph.c",
                    "url": f"{base_blob}/src/PerfectHash/Graph.c",
                },
            ],
            "problem_html": (
                "<p>Every bipartite 2-graph construction in prior literature divides"
                " vertices into two equal banks (<code>M1 = M2 &approx; 1.05N</code>)."
                " Once a table grows past L2 or L3 cache (2M to 50M keys), both banks"
                " spill out of cache simultaneously, forcing every lookup to pay"
                " <em>two</em> cold LLC or DRAM misses.</p>"
            ),
            "hurts_html": (
                "<p>When we shrank Bank 1 aggressively at 1M keys (<code>M1 = 0.20N,"
                " M2 = 5.50N</code>, pinning Bank 1 inside <code>781 KiB</code> of L2"
                " cache while expanding Bank 2 to <code>21.0 MiB</code>), NVIDIA Grace"
                " Neoverse-V2 unexpectedly ran <strong>1.12x slower</strong>"
                " (<code>11.5%</code> higher time per key) under <code>4 KiB</code> OS"
                " pages.</p>"
                "<p>Spanning <code>~5,372</code> 4 KiB pages in Bank 2"
                " (<code>5,580</code> across the skewed table) blew past L2"
                f" {tip('dtlb-reach', 'DTLB page reach')}, trading one saved cache miss"
                " for expensive multi-level page-table walks.</p>"
            ),
            "solution_html": (
                "<p>We derived the joint two-constraint sizing law: random bipartite"
                " 2-graphs stay in the subcritical regime whenever the"
                " <em>product</em> of bank ratios satisfies"
                " <code>&alpha;_1 &alpha;_2 = (M1 / N)(M2 / N) &ge; 1.10</code>"
                " (giving asymptotic solve probability"
                " <code>p_&infin; = sqrt(1 - 1 / (&alpha;_1 &alpha;_2)) = 30.15%</code>"
                " at the <code>1.10</code> threshold, and higher above it), subject"
                " to bounding Bank 2's byte span within hardware L2 DTLB reach.</p>"
                "<p>Empirically with <code>XorShiftMultiplyRX</code> across"
                " <code>HologramWorld-31016</code> and <code>msedge-283263</code>,"
                " holding <code>&alpha;_1 &alpha;_2 = 1.10</code> preserves (and"
                " slightly improves) the geometric solve ratio across all three"
                " benchmarked ratio pairs:</p>"
                "<ul>"
                "<li><strong>Symmetric (<code>1.05N / 1.05N</code>):</strong> solves"
                " in <code>1 in 3.7-4.0</code> draws (<code>p = 25.3%-26.9%</code>,"
                " <code>N_99.9% = 23-24</code>).</li>"
                "<li><strong>Moderate asymmetry (<code>0.44N / 2.50N</code>,"
                " <code>L3</code> preset):</strong> solves in <code>1 in"
                " 3.6-3.9</code> draws (<code>p = 25.9%-27.9%</code>,"
                " <code>N_99.9% = 22-24</code>).</li>"
                "<li><strong>Aggressive asymmetry (<code>0.20N /"
                " 5.50N</code>):</strong> solves in <code>1 in 3.2-3.4</code> draws"
                " (<code>p = 29.8%-31.7%</code>, <code>N_99.9% = 19-20</code>).</li>"
                "</ul>"
                "<p>On <code>4 KiB</code> pages, presets cap Bank 2 at"
                " <code>8 MiB</code> whenever <code>1.05N</code> entries fit"
                " (flooring Bank 1 at <code>0.44N</code> when that cap engages,"
                " while <code>Auto</code> switches to <code>L3</code>'s"
                " <code>0.44N / 2.50N</code> split above that threshold). When"
                " <code>64 KiB</code> or <code>2 MiB</code> large pages expand DTLB"
                " reach, explicit <code>0.20N / 5.50N</code> on identical Grace"
                " silicon flips from <strong>1.12x slower</strong> to"
                " <strong>1.15x faster</strong> than equal banks (a"
                " <strong>1.28x speedup</strong> from page size alone).</p>"
            ),
            "code_sample": {
                "title": "Product-threshold subcritical check + TLB-bounded bank split",
                "lang_badge": "C11 · Asymmetric Bipartite Geometry",
                "code": (
                    "// Subcritical regime holds whenever (M1 / N) * (M2 / N) >= 1.10"
                    " (p_inf >= 30.15%)\n// Pin Bank 1 inside fast L2/L3 cache while"
                    " keeping Bank 2 inside L2 DTLB reach:\nuint32_t M1 ="
                    " (uint32_t)ceil(0.44 * (double)NumberOfKeys); // Hot cache-pinned"
                    " bank\nuint32_t M2 = (uint32_t)ceil(2.50 * (double)NumberOfKeys);"
                    " // Cold bank (a1*a2 = 1.10)"
                ),
            },
            "impact": {
                "contract_label": "2M-10M Chm01 Lookups Across 18 CPU Profiles",
                "claimed_html": (
                    "Equal <code>M1 = M2 = 1.05N</code> banks incur 2 cold LLC/DRAM"
                    " misses; unbounded asymmetry thrashes 4 KiB DTLBs."
                ),
                "rerun_html": (
                    "TLB-bounded <code>M1 = 0.44N, M2 = 2.50N</code> asymmetry wins on"
                    " <strong>18 of 18 tested CPU hosts</strong> at 10M keys."
                ),
                "perfecthash_html": (
                    "Speeds up 10M uniform batch lookups up to <strong>1.29x</strong>"
                    " on Zen 4 (<strong>1.25x</strong> on Cortex-X925) and skewed"
                    " Zipf(1.2) lookups up to <strong>1.45x</strong>."
                ),
            },
        },
        {
            "id": "parallel-prefix-hashing",
            "category_id": "algorithmic",
            "toc_label": "Shared-CHM Prefix (PhPrefix)",
            "badge": "Algorithmic 6 · Shared-Graph String & Prefix Indexing",
            "area": "PhString, PrefixRoots & Shared Chm01",
            "title": (
                "Per-Length Byte-Slice Projection (PhString), 16 KiB Length-Mask"
                " Filtering & Shared-Chm01 Multi-Length Prefix Probing (PhPrefix)"
            ),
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
                    "label": "docs/guide/strings-and-prefixes.qmd",
                    "url": f"{base_blob}/docs/guide/strings-and-prefixes.qmd",
                },
                {
                    "label": "docs/guide/examples-ai-llm.qmd",
                    "url": f"{base_blob}/docs/guide/examples-ai-llm.qmd",
                },
            ],
            "problem_html": (
                "<p>In-register SIMD prefix tables (such as our earlier 16-entry"
                " NTFS <code>STRING_TABLE</code>) only fit tiny fixed dictionaries,"
                " whereas general perfect hashes require one known key length per"
                " query. At 30K to 250K variable-length byte strings, applications"
                " normally fall back to pointer-chasing radix tries,"
                " <code>ZeroTrie</code>, or Aho-Corasick automata.</p>"
            ),
            "hurts_html": (
                "<p>Byte-at-a-time trie walks create a serial chain of data-dependent"
                " branches and cache loads on miss-heavy scans, while probing separate"
                " hash tables for every possible prefix length multiplies setup memory"
                " and cache footprint by the number of distinct lengths.</p>"
            ),
            "solution_html": (
                "<p><code>PhString</code> selects up to 8 distinguishing head/tail"
                " byte offsets per populated length (lowering 16-byte windows to one"
                " <code>PSHUFB</code> / <code>TBL</code> shuffle), mixes"
                " <code>(Tag, Length)</code> into 32-bit codes, and solves"
                " <strong>one shared bipartite <code>Chm01</code>"
                " <code>XorShiftMultiplyRX</code> 2-graph</strong> across all lengths"
                " (backed by sorted alias ranges and exact byte verification).</p>"
                "<p><code>PhPrefix</code> guards that shared graph with exact"
                " <code>L &le; 2</code> tables plus a <code>&le; 16 KiB</code>"
                " 64-bit length-eligibility bitmap (<code>PrefixRoots</code>), skipping"
                " the graph on <code>&gt;50%</code> of misses and gathering 8 to 16"
                " surviving length codes in parallel across AVX-512 / SVE2 / AVX2"
                " lanes when dense candidate lengths remain.</p>"
            ),
            "applies_label": (
                "Candid Empirical Boundaries &middot; Where PhPrefix Wins vs. Where"
                " Tries &amp; Tokenizers Win"
            ),
            "applies_html": (
                '<div class="ph-applies-grid">'
                '<div class="ph-applies-item"><strong>Wins: Miss-Heavy Flat Prefix'
                " Dictionaries</strong><span>At 250K prefixes (95% misses),"
                " <code>PrefixRoots</code> + shared <code>Chm01</code> runs in"
                " <code>38.2 ns</code> on Zen 4 and <code>31.7 ns</code> on Arm GB10"
                " (<strong>2.78x-3.20x faster</strong> than Rust"
                " <code>ZeroTrie</code>; <strong>3.0x-3.4x faster</strong> shuffled"
                " table lookup than C++ <code>libphonenumber</code>"
                " <code>std::map</code>).</span></div>"
                '<div class="ph-applies-item"><strong>Boundary: Nested CIDR &amp;'
                " Deep URL Trees</strong><span>Probe work still scales with surviving"
                " populated lengths: 8-4-4 multibit tries win nested IPv6 CIDR LPM by"
                " <code>6.6x</code>, and radix tries still lead on deep HTTP/URL"
                " 95%-miss paths.</span></div>"
                '<div class="ph-applies-item"><strong>Boundary: End-to-End LLM BPE'
                " (<code>tiktoken</code>) &amp; WordPiece</strong><span>Resident GPU"
                " SMEM <code>CompactPilot</code> piece lookup beats matched"
                " <code>cuco</code> <strong>1.80x-1.88x</strong> (<code>0.19 vs 0.34"
                " ms</code>), yet piece lookup is only 2%-3.5% of BPE wall time:"
                " UTF-8 regex pre-splitting and sequential BPE pair merges dominate,"
                " so multi-threaded Rust <code>tiktoken</code> and cached WordPiece"
                " tries win end-to-end.</span></div>"
                "</div>"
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
                "contract_label": (
                    "250K Prefix Scans, NANPA Exchange Routing & GPU BPE Piece Kernels"
                ),
                "claimed_html": (
                    "Pointer-chasing tries branch per character; probing one MPHF per"
                    " prefix length multiplies table footprint."
                ),
                "rerun_html": (
                    "<code>PhPrefix</code> beats Rust <code>ZeroTrie</code> by"
                    " <strong>2.78x on Zen 4</strong> (<code>38.2 vs 106.1 ns</code>)"
                    " and <strong>3.20x on Arm GB10</strong> on 250K 95%-miss scans."
                ),
                "perfecthash_html": (
                    "Beats C++ <code>libphonenumber</code> map lookup"
                    " <strong>3.0x-3.4x</strong> shuffled; GPU SMEM"
                    " <code>CompactPilot</code> piece lookup beats <code>cuco</code>"
                    " <strong>1.80x-1.88x</strong> (while pre-split + merges still"
                    " cap full BPE vs. <code>tiktoken</code>)."
                ),
            },
        },
        # =====================================================================
        # PART II: SYSTEMS, SILICON & RUNTIME ENGINEERING (9 items)
        # =====================================================================
        {
            "id": "utag-skew-and-vcache",
            "category_id": "engineering",
            "toc_label": "+33CL uTag & Cold-Leg-First",
            "badge": "Engineering 1 · L1d Way-Predictor & MSHR Co-Design",
            "area": "+33 Cache-Line Skew, Cold-Leg-First & 3D V-Cache",
            "title": (
                "Zero-ALU +33 Cache-Line uTag Skew, Cold-Leg-First MSHR Issuing &"
                " Asymmetric 3D V-Cache Steering"
            ),
            "closest_prior_citations": [
                {
                    "exhibit_id": "perfecthash-cpu-peeling-and-locality",
                    "label": "Code Exhibit · PhChm01SkewBank & Load Order",
                },
            ],
            "source_links": [
                {
                    "label": "src/PerfectHash/ChmOnline01RawDogEmit.c",
                    "url": f"{base_blob}/src/PerfectHash/ChmOnline01RawDogEmit.c",
                },
                {
                    "label": "docs/asymmetric-bipartite-sizing.md",
                    "url": f"{base_blob}/docs/asymmetric-bipartite-sizing.md",
                },
            ],
            "problem_html": (
                "<p>On AMD Zen 4, page-aligned or contiguously packed bipartite banks"
                " suffered sudden 6x load slowdowns even when total table size was well"
                " below L1d capacity, and asymmetric tables read their small L1-hot"
                " bank first before issuing the slow DRAM bank read.</p>"
            ),
            "hurts_html": (
                "<p>Hardware performance counters traced the Zen 4 cliff to"
                f" {tip('utag-way-predictor', 'L1d linear-address uTag aliasing')}: Zen"
                " 4 folds virtual address bits <code>VA[19:12] ^ (VA[24:20] &lt;&lt;"
                " 3)</code> into a single-entry way predictor, causing Bank 1 and Bank"
                " 2 loads to evict each other on every lookup (<code>4.00 -&gt; 25.04"
                " cycles/load</code>) while 6 of 8 L1d ways sat idle.</p>"
                "<p>Meanwhile, reading the hot bank first delayed entering the cold"
                f" DRAM address into an {tip('mlp-mshr', 'MSHR')}.</p>"
            ),
            "solution_html": (
                "<p>When cache skew or an asymmetric FastRange preset is active"
                " (<code>--UseCacheSkew</code> /"
                " <code>--FastRangeAsymmetryPreset</code>) and Bank 1 exceeds"
                " <code>32 KiB</code>, Bank 1 pads so Bank 2's static base address"
                " sits <code>+33</code> cache lines (<code>2,112 B mod 4,096</code>,"
                " co-prime to L1d set counts and <code>uTag</code> folds) past a"
                " 4 KiB boundary, adding <strong>zero extra ALU instructions</strong>"
                " at query time.</p>"
                "<p>Across all bipartite tables, <code>RawDog</code> and generated"
                " C/C++17/Rust emit the colder Bank-2 load <em>first</em>"
                " automatically, and benchmark harnesses (<code>--ccd=auto</code>)"
                " steer 16-80 MiB working sets onto 96 MiB"
                f" {tip('3d-vcache', '3D V-Cache CCDs')}.</p>"
            ),
            "code_sample": {
                "title": (
                    "Compile/JIT-time base-pointer skew + Cold-Leg-First MSHR load"
                    " schedule"
                ),
                "lang_badge": "C11 / RawDog Emitter",
                "code": (
                    "// Solved once at table setup: +33 cache lines (2,112 bytes)"
                    " breaks L1d set + Zen uTag aliasing\nconst uint32_t *Bank1 ="
                    " AssignedBase;\nconst uint32_t *Bank2 = (const uint32_t *)((const"
                    " uint8_t *)Bank2Raw + 33u * 64u);\n\n// Hot lookup path (0 extra"
                    " ALU ops; cold Bank 2 enters MSHR before hot Bank 1"
                    " hit):\nuint32_t Cold = Bank2[Vertex2];\nuint32_t Hot  ="
                    " Bank1[Vertex1];\nreturn Cold + Hot;"
                ),
            },
            "impact": {
                "contract_label": "Zen 4 uTag De-Aliasing & Dual-CCD Ryzen 9 7950X3D",
                "claimed_html": (
                    "Page-aligned bipartite banks degrade from <code>4.00</code> to"
                    " <code>25.04 cycles/load</code> under Zen 4 <code>uTag</code>"
                    " collisions."
                ),
                "rerun_html": (
                    "<code>+33CL</code> static pointer skew restores <strong>4.00-cycle"
                    " L1d hits</strong> with zero lookup instructions."
                ),
                "perfecthash_html": (
                    "Steering 10M-key <code>Chm01</code> tables onto 96 MiB 3D V-Cache"
                    " delivers flat <strong>3.91 ns/key (2.50x speedup)</strong>."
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
                "Sub-60 us Multi-ISA RawDog Native Vector JIT & Co-Prime 17-Page"
                " BTB-Safe Virtual-Address Ring"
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
                "<p>Interpreted struct-driven lookup functions lose 30% to 3x"
                " throughput loading seeds and masks from memory, while LLVM OrcJIT"
                " adds megabytes of binary dependencies and 2 to 15 ms compile"
                " latency.</p>"
                "<p>Worse, when our zero-dependency <code>RawDog</code> micro-JIT"
                " compiled repeated tables on Armv9 Cortex-X925, Linux recycled the"
                " exact same <code>mmap</code> virtual page after <code>munmap</code>,"
                " triggering a mystifying <strong>18.4x lookup throughput"
                " collapse</strong>.</p>"
            ),
            "hurts_html": (
                "<p>Even after architectural <code>__builtin___clear_cache</code>"
                " (<code>DC CVAU + IC IVAU + ISB</code>), Cortex-X925's"
                f" {tip('btb-icache', 'Branch Target Buffer and micro-op predictor')}"
                " retained stale branch target state keyed by the recycled virtual"
                " address across rapid JIT tear-down/rebuild cycles.</p>"
            ),
            "solution_html": (
                "<p><code>RawDog</code> automatically detects host vector capabilities"
                " (<code>PerfectHashJitMaxIsaAuto</code>: x86-64"
                " Scalar/SSE4.1/AVX2/AVX-512 via <code>CPUID + XCR0</code>, Arm64"
                " <code>UBFX</code>/NEON/SVE2 via <code>AT_HWCAP2</code>) and emits"
                " immediate-specialized machine loops in <strong>15 to 58"
                " &mu;s</strong>.</p>"
                "<p>On POSIX hosts, sub-17-page <code>Chm01</code> allocations rotate"
                " non-fixed address hints across a 2,048-slot (or compact 64-slot"
                " fallback) co-prime <strong>17-page-stride virtual-address hint"
                " ring</strong>, avoiding recycled-VA BTB and VIPT I-cache tag"
                " aliasing across consecutive JIT compilations.</p>"
            ),
            "code_sample": {
                "title": (
                    "Automatic 2,048-slot, 17-page-stride rotating VA hint ring"
                    " (ChmOnline01RawDogEmit.c)"
                ),
                "lang_badge": "C11 · POSIX / Arm64 BTB De-Aliasing",
                "code": (
                    "// Probed once automatically via PROT_NONE VMA window (falls back"
                    " to 64 slots under tight RLIMIT_AS):\nconst size_t Stride ="
                    " (size_t)17u * RuntimePageSize; // Cycles PC[15:12] across all 16"
                    " page colors\nuint32_t Slot ="
                    " (__atomic_fetch_add(&RawDogExecHintSlot,"
                    " 1u, __ATOMIC_RELAXED) & SlotMask) + 1u;\nvoid *HintAddress ="
                    " (void *)(Anchor - (size_t)Slot * Stride);\nuint8_t *Code ="
                    " (uint8_t *)VirtualAlloc(HintAddress, AllocSize, MEM_RESERVE |"
                    " MEM_COMMIT, PAGE_READWRITE);"
                ),
            },
            "impact": {
                "contract_label": "20-Profile Multi-Architecture Native CPU Fleet",
                "claimed_html": (
                    "LLVM OrcJIT takes <code>2-15 ms</code>; recycled-VA"
                    " <code>mmap</code> triggers an <code>18.4x</code> Cortex-X925 BTB"
                    " stall."
                ),
                "rerun_html": (
                    "<code>RawDog</code> compiles in <strong>15.4-58 &mu;s</strong>"
                    " (<code>24x-154x</code> faster than LLVM) with zero BTB"
                    " regressions."
                ),
                "perfecthash_html": (
                    "Matches or beats <code>clang/gcc -O3</code> AOT on <strong>16 of"
                    " 20</strong> CPU profiles (<code>0.417 ns/key</code> Zen 5,"
                    " <code>0.472 ns/key</code> Apple M1)."
                ),
            },
        },
        {
            "id": "simd-hash-abi-and-mem2reg",
            "category_id": "engineering",
            "toc_label": "0.043 ns SIMD ABI & mem2reg",
            "badge": "Engineering 3 · Vector Hash Algebra, C ABI & mem2reg",
            "area": "GraphAvxHash, Index32Batch & CUDA SROA/mem2reg",
            "title": (
                "0.043 ns/key SIMD Hash Co-Design, Zero-Spill Pointer-Batch ABIs &"
                " AOT/CUDA mem2reg Register Fusion"
            ),
            "closest_prior_citations": [
                {
                    "paper_id": "multiplyshift97",
                    "page": 3,
                    "label": "Closest: Scalar Multiply-Shift 1997 (p. 3)",
                },
                {
                    "exhibit_id": "perfecthash-curated-6hash",
                    "label": "Code Exhibit · 6-Hash SIMD Algebra",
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
                        f"{base_blob}/include/PerfectHash/PerfectHashCudaDeviceView.cuh"
                    ),
                },
            ],
            "problem_html": (
                "<p>Vectorizing perfect-hash lookups across 8 to 16 SIMD lanes hits"
                " two classic traps: (1) byte-loop or per-lane variable-shift mixers"
                " stall vector ALUs, and (2) passing <code>N = 16</code> keys and 16"
                " output pointers by value across a C vtable boundary (our early"
                " 33-argument <code>Index32x16(Jit, Key1..Key16,"
                " &amp;Out1..&amp;Out16)</code> ABI) overflows the 4 to 6 integer"
                " argument registers of Win64 and System V x86-64.</p>"
            ),
            "hurts_html": (
                "<p>Spilling 27 to 29 of those 33 C parameters onto the stack forces"
                " <strong>60+ stack-frame memory operations per 16 keys</strong>"
                " (caller <code>[rsp + disp]</code> stores, scalar reloads to pack one"
                " <code>ZMM</code> vector, and 16 indirect pointer stores), drowning a"
                " 10-instruction vector hash in stack traffic.</p>"
                "<p>On CUDA GPUs, any un-promoted local array or descriptor struct"
                " spills to <code>.local</code> stack memory backed by high-latency"
                " global HBM/GDDR7.</p>"
            ),
            "solution_html": (
                "<p>First, all six curated PerfectHash mixers use uniform immediate"
                " shift distances across lanes, lowering 1-to-1 into native"
                " <code>vpmulld + vpsrld + vpxord</code>, Arm NEON/SVE2, and WASM"
                " <code>v128</code> instructions (reaching <strong>0.043-0.053"
                " ns/key</strong>, or <code>18.9-23.3 Gkeys/s</code>, on AVX-512"
                " 2-vertex generation).</p>"
                "<p>Second, across dynamic C/JIT boundaries,"
                " <code>Index32x16Ptr</code> and <code>Index32Batch(Jit, Keys,"
                " Outputs, Count)</code> pass just 2 to 3 pointers in volatile GPRs"
                " while <code>RawDog</code> hoists bank bases (<code>R10</code>,"
                " <code>RDI</code>) and broadcast seed vectors"
                " (<code>zmm3..zmm7</code>) once before the loop, issuing contiguous"
                " <code>vmovdqu32</code> loads/stores without touching"
                " <code>RSP</code>.</p>"
                "<p>Third, in AOT C++23/Rust inline headers and CUDA"
                " <code>__forceinline__ device_view</code> kernels, compiler"
                f" {tip('sroa-mem2reg', 'SROA and mem2reg')} keep keys, descriptors,"
                " and returned slots 100% inside SSA vector or warp VGPR registers"
                " with zero intermediate memory round-trips.</p>"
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
                "contract_label": (
                    "SIMD Vertex Hashing, C Batch ABI & Inlined AOT / CUDA Fusion"
                ),
                "claimed_html": (
                    "33-arg scalar C vector calls spill 27-29 args to"
                    " <code>[rsp]</code>; un-inlined GPU structs spill to"
                    " <code>.local</code> HBM."
                ),
                "rerun_html": (
                    "AVX-512 <code>HashKeys</code> hits <strong>0.043 ns/key (23.3"
                    " Gkeys/s)</strong> on <code>MSRX</code> and <strong>0.053 ns/key"
                    " (18.9 Gkeys/s)</strong> on <code>XSMRX</code> (+0.010 ns/key"
                    " for 4 to 9 orders of magnitude easier solving on clustered VAs;"
                    " <strong>20x-54x</strong> over scalar)."
                ),
                "perfecthash_html": (
                    "Zero-spill <code>RawDog</code> batch hits <strong>0.498-0.534"
                    " ns/key</strong>; <code>mem2reg</code>-inlined AOT hits"
                    " <strong>0.363-0.459 ns/key</strong> and 0-spill GPU"
                    " <code>device_view</code> hits <strong>46.3-48.0"
                    " Gprobes/s</strong>."
                ),
            },
        },
        {
            "id": "rawdog-wasm-and-ptx",
            "category_id": "engineering",
            "toc_label": "RawDog-WASM & Direct PTX",
            "badge": "Engineering 4 · Browser W^X & NVRTC Bypass",
            "area": "RawDog-WASM SIMD128, RawDog PTX & device_view",
            "title": (
                "W^X-Safe RawDog-WASM SIMD128 Bytecode Synthesizer, Pure-C RawDog PTX &"
                " 192-Byte CUDA device_view"
            ),
            "closest_prior_citations": [
                {
                    "paper_id": "warpcore20",
                    "page": 3,
                    "label": "Closest: cuco Static Descriptor (p. 3)",
                },
                {
                    "exhibit_id": "perfecthash-gpu-and-rawdog-kernels",
                    "label": "Code Exhibit · RawDog PTX & device_view",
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
                        f"{base_blob}/include/PerfectHash/PerfectHashCudaDeviceView.cuh"
                    ),
                },
            ],
            "problem_html": (
                "<p>Desktop and mobile browsers (iOS Safari WebKit, Android Chrome V8,"
                " Firefox) strictly enforce W^X sandboxing that forbids user-space"
                " <code>PROT_EXEC</code> machine-code buffers, while on GPUs, invoking"
                " NVIDIA's C++ runtime compiler (<code>NVRTC</code>) costs <code>31 to"
                " 90 ms</code> per specialized table.</p>"
            ),
            "hurts_html": (
                "<p>WebAssembly applications are ordinarily stuck with generic"
                " struct-driven AOT loops that reload hash constants from linear"
                " memory, and interactive GPU analytics pipelines spend 2x to 5x longer"
                " compiling NVRTC C++ templates than solving the actual graph.</p>"
            ),
            "solution_html": (
                f"<p>In browsers, {tip('wasm-simd128', 'RawDog-WASM')} synthesizes a"
                " valid, self-contained <code>~500-954</code> byte <code>.wasm</code>"
                " binary module containing immediate <code>v128</code> SIMD128"
                " constants in <code>0.2-0.8 ms</code> (compiled to native Arm NEON /"
                " x86 AVX by the browser's own W^X engine).</p>"
                f"<p>On GPUs, pure-C {tip('nvrtc-vs-ptx', 'RawDog PTX')} emits minimal"
                " PTX directly without NVRTC, paired with a header-only 192-byte"
                f" {tip('device-view', 'device_view')} handle for zero-copy inline"
                " kernel fusion.</p>"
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
                "contract_label": "Browser WebAssembly & CUDA Runtime Latency",
                "claimed_html": (
                    "<code>clang -O3 -msimd128</code> AOT struct dispatch runs at ~1.71"
                    " ns/key; NVRTC takes 31-90 ms."
                ),
                "rerun_html": (
                    "<code>RawDog-WASM SIMD128</code> compiles in <code>0.3 ms</code>"
                    " and runs <strong>2.06x faster</strong> (<code>0.83"
                    " ns/key</code>)."
                ),
                "perfecthash_html": (
                    "Warm <code>RawDog PTX</code> loads in <strong>0.12 ms (200x-268x"
                    " faster than NVRTC)</strong>; <code>device_view</code> eliminates"
                    " kernel launch &amp; PCIe hops."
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
                    "page": 8,
                    "label": "Closest: 1-Stage Pilot Stream in PtrHash (p. 8)",
                },
                {
                    "exhibit_id": "perfecthash-gpu-and-rawdog-kernels",
                    "label": "Code Exhibit · CheckedRow Pipeline",
                },
            ],
            "source_links": [
                {
                    "label": "include/PerfectHash/PerfectHashOnlineJit.h",
                    "url": f"{base_blob}/include/PerfectHash/PerfectHashOnlineJit.h",
                },
                {
                    "label": "docs/guide/checked-lookups.qmd",
                    "url": f"{base_blob}/docs/guide/checked-lookups.qmd",
                },
            ],
            "problem_html": (
                "<p>SOTA MPHF streaming loops (like"
                " <code>PtrHash::index_stream&lt;32&gt;</code>) prefetch bucket pilots"
                " 32 queries ahead, stopping as soon as they compute the <code>0 .."
                " N-1</code> slot index. When callers need verified exact membership on"
                " 50M-key tables (~400 MiB in DRAM), reading <code>Keys[slot]</code> to"
                " verify the key hits cold DRAM unprefetched.</p>"
            ),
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
                    "// Stage 1 (i + 32): prefetch pilot / vertex cache"
                    " line\nPrefetchPilot(Table, MixKey(Keys[i + 32]));\n// Stage 2 (i"
                    " + 16): resolve candidate slot & prefetch"
                    " OrderedKeys[slot]\nuint32_t MidSlot ="
                    " ResolveSlotFromWarmPilot(Table,"
                    " Ring[mid]);\n__builtin_prefetch(&OrderedKeys[MidSlot], 0, 1);\n//"
                    " Stage 3 (i): both pilot and OrderedKeys[slot] are now"
                    " L1-resident\nOut[i] = (OrderedKeys[Slot] == Keys[i]) ? Slot :"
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
            "toc_label": "Cross-ISA 64/128-Bit Downsizing",
            "badge": "Engineering 6 · Hardware Bit-Extract Kernels",
            "area": "BMI2 PEXT, Armv9 SVE2 BitPerm & Loop-Free CUDA",
            "title": (
                "Constant-Time Cross-ISA 64/128-Bit Injective Downsizing (BMI2 PEXT,"
                " Armv9 SVE2 BEXT & Dual-Mode CUDA)"
            ),
            "closest_prior_citations": [
                {
                    "exhibit_id": "perfecthash-gpu-and-rawdog-kernels",
                    "label": "Code Exhibit · 6-Stage Parallel Bit Extract",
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
            ],
            "problem_html": (
                "<p>Real systems keys are frequently sparse 64-bit pointers/handles or"
                " 128-bit UUIDv4/IPv6 addresses that vary in &le;32 distinguishing bit"
                " positions. Hashing wide keys"
                f" {tip('injective-projection', 'non-injectively')} risks pre-solver"
                " collisions, whereas portable C bit-by-bit extraction loops execute up"
                " to 32 dependent iterations per key on Arm CPUs and GPUs lacking x86"
                " BMI2 <code>PEXT</code>.</p>"
            ),
            "hurts_html": (
                "<p>Scalar bit-loop downsizing spent more time extracting bits than"
                " looking up the hash table on Arm servers, and variable-count bit"
                f" loops caused {tip('warp-divergence', 'warp divergence')} on CUDA"
                " GPUs.</p>"
            ),
            "solution_html": (
                f"<p>We pair offline {tip('crit-bit', 'critical-bit mask discovery')}"
                " with architecture-native constant-time bit gather on CPUs: 3-cycle"
                f" x86-64 {tip('pext-bext', 'BMI2 _pext_u64')}, 4-vector unrolled"
                " Armv9 <code>FEAT_SVE_BitPerm</code> (<code>svbext_u64 +"
                " svuzp1_u32</code>), and two-limb 128-bit"
                " <code>PhDownsizeKeys128</code>.</p>"
                "<p>On CUDA GPUs, a loop-free dual-mode downsizer fuses contiguous"
                " bit-run shift/masks for <code>&le; 8</code> runs and switches to a"
                " 6-stage butterfly bit compress for <code>&gt; 8</code> runs.</p>"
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
                "contract_label": "64-Bit & 128-Bit Injective Projection Throughput",
                "claimed_html": (
                    "Portable scalar bit-extraction loops bottleneck Arm64 and diverge"
                    " across GPU warps."
                ),
                "rerun_html": (
                    "Armv9 SVE2 <code>svbext_u64</code> speeds up batch 64-bit"
                    " downsizing <strong>13.8x to 18.6x</strong> on NVIDIA Grace."
                ),
                "perfecthash_html": (
                    "Dual-mode run-fused / 6-stage CUDA bit compress executes in"
                    " constant instructions with <strong>zero warp divergence</strong>."
                ),
            },
        },
        {
            "id": "tree-color-locality",
            "category_id": "engineering",
            "toc_label": "Multi-Graph Search & Crossovers",
            "badge": "Engineering 7 · Parallel Graph Search & Auto-Tuning",
            "area": "--FindBestGraph, 79 Predicates & --TuneBestGraph",
            "title": (
                "Parallel Best-Graph Search (--FindBestGraph), Multi-Predicate Workload"
                " Crossovers & Hardware-in-the-Loop Auto-Tuning (--TuneBestGraph)"
            ),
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
                    "label": "docs/guide/cache-locality.qmd",
                    "url": f"{base_blob}/docs/guide/cache-locality.qmd",
                },
                {
                    "label": "docs/chm02-cache-search.md",
                    "url": f"{base_blob}/docs/chm02-cache-search.md",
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
                "<p>Every published 2-graph and hypergraph generator since"
                " <code>CHM92</code> (<code>CMPH</code>, <code>nbperf</code>,"
                " <code>sux</code>) stops on the <em>first</em> random seed that peels"
                " acyclically (<code>--FirstGraphWins</code>).</p>"
                "<p>Yet distinct valid seeds for the exact same key set scatter"
                " <code>(v1(x), v2(x))</code> memory loads across noticeably different"
                " 64B cache lines, L2 cache sets, 32B GPU sectors, and OS DTLB pages,"
                " leaving 15% to 30%+ of steady-state lookup throughput unrealized on"
                " build-once, query-billions static tables.</p>"
            ),
            "hurts_html": (
                "<p>When we built parallel multi-core CPU and GPU search harnesses to"
                " evaluate <strong>79 candidate coverage and endpoint"
                " predicates</strong> across <strong>18 to 23 CPU profiles</strong>, we"
                " found that <strong>no single static mathematical objective wins"
                " universally</strong>.</p>"
                "<p>Optimizing sliding-window reuse for ordered scans loses on"
                " <code>8/8</code> CPUs under uniform random queries; 4 KiB"
                " page-packing gains vanish on 2 MiB huge pages; and at"
                " <code>512 MiB</code>, the <em>exact same</em> solved graph speeds up"
                " Intel CPUs while slowing down AMD Zen 4 and Arm Cortex-X925 due to"
                " opaque L2/L3 hardware prefetcher interactions.</p>"
            ),
            "solution_html": (
                "<p>Rather than treating graph locality as closed by one static"
                " formula, PerfectHash frames best-graph discovery as a parallel"
                " empirical search pipeline. Multi-threaded"
                " <code>--FindBestGraph</code> screens raw <code>(v1, v2)</code> load"
                " endpoints <em>before</em> <code>Assign()</code> ("
                + tip("tree-color-invariance", "invariant to tree-root assignment")
                + ", skipping <code>&gt;99.8%</code> of non-improving acyclic draws"
                " lock-free) across regime-matched objectives (<code>W256</code>,"
                " <code>ReadConcentration</code>, <code>J_hw</code>,"
                " <code>P256</code>, <code>--KeysSubset</code>).</p>"
                "<p>When static predictors conflict on the deployment host,"
                " <code>--TuneBestGraph</code> retains orthogonal predicate finalists"
                " simultaneously and runs page-aligned <code>AB/BA</code> RawDog JIT"
                " timing trials in place, promoting a challenger only if it improves"
                " both paired round directions and lowers overall median time by"
                " <code>&ge; 1.5%</code>.</p>"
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
                "contract_label": (
                    "Parallel Multi-Predicate Graph Search Across 18-23 CPU Profiles"
                ),
                "claimed_html": (
                    "Prior MPHF builders stop on the first valid seed; single static"
                    " heuristics invert across access regimes and CPU prefetchers."
                ),
                "rerun_html": (
                    "Pre-<code>Assign()</code> screening skips"
                    " <strong>&gt;99.8%</strong> of losing assignments;"
                    " <code>W256</code> wins <strong>1.18x</strong> on sorted streams"
                    " and <code>P256</code> cuts Zen 4 L1 DTLB misses"
                    " <strong>3.7x</strong>."
                ),
                "perfecthash_html": (
                    "<code>J_hw</code> wins on <strong>16 of 19</strong> skewed-traffic"
                    " hosts, while <code>--TuneBestGraph</code> <code>AB/BA</code>"
                    " timing captures up to <strong>1.17x</strong> at 512 MiB where"
                    " static predictors invert."
                ),
            },
        },
        {
            "id": "gpu-scorer-and-tail-bounding",
            "category_id": "engineering",
            "toc_label": "807 GB/s GPU Locality Scorer",
            "badge": "Engineering 8 · GPU Bandwidth & Many-Core Scaling",
            "area": "Coverage.cu, Threshold2Bitset & 64T Straggler Cutoffs",
            "title": (
                "807 GB/s On-GPU Spatial Scorer (Coverage.cu), Threshold2Bitset Leaf"
                " Pruning, Single-CTA Tail Handoff & 64-Core Straggler Bounding"
            ),
            "closest_prior_citations": [
                {
                    "paper_id": "parpeel14",
                    "page": 1,
                    "label": "Closest: Parallel Peeling Rounds (p. 1)",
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
            ],
            "problem_html": (
                "<p>At multi-million-key scale, two GPU bottlenecks dominated graph"
                " search and peeling: copying candidate GPU graphs over PCIe to score"
                " locality choked on D2H bandwidth, and GPU peeling ran full-grid"
                " <code>grid.sync()</code> barriers even when fewer than 256 tail"
                " leaves remained.</p>"
                "<p>Meanwhile, 64-thread CPU <code>CompactPilot</code> builds stalled"
                " waiting for a single unlucky max-load binomial shard straggler.</p>"
            ),
            "hurts_html": (
                "<p>PCIe transfers, sparse 64-bit degree initialization, tail grid"
                " barriers, and extreme-value CPU shard stragglers left 80% to 95% of"
                " GPU memory bandwidth and CPU worker threads sitting idle at the end"
                " of every build.</p>"
            ),
            "solution_html": (
                "<p>On GPU, we keep candidate graphs 100% device-resident while"
                " <code>Coverage.cu</code> scores 62 cache-line,"
                f" {tip('32b-sector', '32B GDDR sector')}, and page predicates at"
                " <strong>807.3 GB/s</strong> (returning a 272-byte struct), and prune"
                " ~95% of Round-0 leaves in 2 bits/vertex via"
                " <code>Threshold2Bitset</code> before"
                f" {tip('cooperative-grid', 'retiring all CTAs except Block 0')} for"
                " the tail.</p>"
                "<p>On CPU, dual eviction-chain cutoffs bound many-core"
                " <code>CompactPilot</code> shard stragglers.</p>"
            ),
            "code_sample": {
                "title": "Single-CTA cooperative tail handoff inside CUDA peeling loop",
                "lang_badge": "CUDA C++17 · Graph.cu",
                "code": (
                    "// Once active leaf frontier shrinks below 256, retire Blocks"
                    " 1..G-1 and finish on SM 0:\nif (RemainingFrontier <= 256u) {\n   "
                    " if (blockIdx.x != 0) return;\n   "
                    " PeelResidualTailSingleCtaShared(SharedQueue, RemainingFrontier);"
                    " // __syncthreads() only\n}"
                ),
            },
            "impact": {
                "contract_label": (
                    "GPU Locality Search & 64-Thread Billion-Key CPU Scaling"
                ),
                "claimed_html": (
                    "Host D2H graph scoring chokes on PCIe; unguarded 64-thread shard"
                    " tails stall on binomial max-load outliers."
                ),
                "rerun_html": (
                    "<code>Coverage.cu</code> reaches <strong>84.2% of RTX 5080 peak"
                    " GDDR7 bandwidth (85x-147x faster)</strong>, speeding up ordered"
                    " GPU probes <strong>1.20x</strong> (<code>48.0 Gkeys/s</code>)."
                ),
                "perfecthash_html": (
                    "CPU straggler cutoffs slash 64-thread 50M tail build time"
                    " <strong>23.3x</strong>, solving <strong>1 billion keys in 5.38"
                    " s</strong>."
                ),
            },
        },
        {
            "id": "rtl-xdp-mmap-targets",
            "category_id": "engineering",
            "toc_label": "II=1 FPGA RTL, XDP & Mmap",
            "badge": "Engineering 9 · Silicon, Kernel & Zero-Build Targets",
            "area": "SystemVerilog II=1, Linux eBPF/XDP & Mmap Sidecars",
            "title": (
                "Cross-Target Synthesis: II = 1 Dual-Bank SystemVerilog RTL,"
                " Verifier-Safe Linux XDP & Zero-Build Mmap Sidecars"
            ),
            "closest_prior_citations": [
                {
                    "paper_id": "othello17",
                    "page": 2,
                    "label": "Closest: Software SDN Othello 2017 (p. 2)",
                },
            ],
            "source_links": [
                {
                    "label": "docs/systemverilog-synthesis.md",
                    "url": f"{base_blob}/docs/systemverilog-synthesis.md",
                },
                {
                    "label": "docs/guide/examples-net-hft.qmd",
                    "url": f"{base_blob}/docs/guide/examples-net-hft.qmd",
                },
                {
                    "label": "docs/guide/examples-hpc-systems.qmd",
                    "url": f"{base_blob}/docs/guide/examples-hpc-systems.qmd",
                },
            ],
            "problem_html": (
                "<p>Existing MPHF libraries stop at user-space C/C++/Rust structs. They"
                " cannot be synthesized directly into stall-free FPGA hardware"
                " pipelines, are rejected by the Linux kernel eBPF/XDP verifier"
                " whenever collision loops appear, and lose to dynamic hash maps on"
                " single-pass (<code>K = 1</code>) CLI or analytics startups if built"
                " at process launch.</p>"
            ),
            "hurts_html": (
                "<p>Hardware packet engines stall on single-bank RAM port arbitration,"
                " XDP packet filters drop back to slower user-space sockets or large"
                " tries, and Parquet/ELF loaders repeatedly rebuild identical static"
                " dictionaries across processes.</p>"
            ),
            "solution_html": (
                "<p>PerfectHash lowers solved bipartite tables directly into"
                f" {tip('ii1-bram', 'II = 1 SystemVerilog RTL')} (mapping Bank 1 and"
                " Bank 2 onto separate dual-port FPGA Block RAMs or 1-cycle"
                " combinatorial <code>LUT6</code> logic with wired shifts/XORs) and"
                " 615-instruction loop-free"
                f" {tip('xdp-verifier', 'Linux 6.17 eBPF/XDP programs')} with live RCU"
                " map hot-swap.</p>"
                "<p>For storage and dynamic linking, it emits pointer-free"
                f" {tip('mmap-sidecar', 'zero-build mmap sidecars')} for Parquet"
                " footers and ELF <code>.ph.hash</code> symbol sections, reducing"
                " runtime build cost to zero so <code>K* = 1</code>.</p>"
            ),
            "code_sample": {
                "title": "Synthesized II = 1 dual-BRAM SystemVerilog lookup stage",
                "lang_badge": "SystemVerilog-2012 · II = 1 FPGA Pipeline",
                "code": (
                    "always_ff @(posedge clk) begin\n    // Stage 1: constant-seed"
                    " cross-ring mix + FastRange high-multiply\n    v1_q <="
                    " fastrange32(((key_in ^ (key_in >> SHIFT1)) * SEED1), M1);\n   "
                    " v2_q <= fastrange32(((key_in ^ (key_in >> SHIFT2)) * SEED2),"
                    " M2);\n    // Stage 2: independent Bank1/Bank2 BRAM reads (0 port"
                    " conflicts, 1 key/clock)\n    id_out <= bram_bank1[v1_q] +"
                    " bram_bank2[v2_q];\nend"
                ),
            },
            "impact": {
                "contract_label": (
                    "Hardware RTL, Kernel XDP & Single-Pass Mmap Deployments"
                ),
                "claimed_html": (
                    "Single-bank RAM tables stall hardware pipelines; runtime builds"
                    " fail <code>K = 1</code> single-pass break-even."
                ),
                "rerun_html": (
                    "Dual-bank RTL achieves guaranteed <strong>II = 1 (one lookup every"
                    " clock cycle)</strong>; 5M <code>/128</code> IPv6 XDP wins"
                    " <strong>1.42x</strong> in <strong>2.06x less RAM</strong>."
                ),
                "perfecthash_html": (
                    "Zero-build <code>mmap</code> Parquet sidecars win <strong>4.02x"
                    " even at K = 1</strong>; ELF <code>.ph.hash</code> speeds up"
                    " late-scope <code>dlsym</code> <strong>1.36x</strong>."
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
                    "page": 8,
                    "label": "PtrHash (p. 8 · Streaming Prefetch)",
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
                "<p>Here <code>0 .. N-1</code> is the <strong>output array index"
                " returned by the hash</strong>, not the input keys (contiguous input"
                " integers <code>0 .. N-1</code> would just index"
                " <code>Array[Key]</code> directly without hashing). Instead, your"
                " inputs are <code>N</code> <strong>sparse, scattered keys</strong>"
                " (64-bit asset GUIDs, pointers, URLs, or k-mers), and nobody outside"
                " your lookup table cares <em>which</em> slot <code>0 .. N-1</code>"
                " each key owns because you permute your payload array once at build"
                " time (<code>DenseAssets[MphfSlot(Guid)] = Asset</code>) to match"
                " whatever collision-free permutation the solver found.</p><p>When"
                " <code>34-67 bits/key</code> fits in cache, <code>Chm01</code>"
                " (<code>0.42-0.99 ns/key</code>) already runs <strong>1.5x-2.6x"
                " faster</strong> than <code>PtrHash</code> while returning exact"
                " caller IDs. Within the sub-3-bit <strong>~2.4-2.7 bits/key"
                " tier</strong>, <code>PerfectHash CompactPilot</code> wins 100K"
                " pipelined batch throughput on AMD Zen 4 (<code>1.563 vs 2.540"
                " ns/key</code>) and spans C, 40 KiB WASM, 3-stage checked"
                " <code>D32</code>, and 948 Mkeys/s GPU builds, whereas <strong>Rust"
                " <code>PtrHash</code> wins CPU-only unchecked slot lookups on Intel"
                " Xeon, Arm Cortex-X925, and serial dependent chains across all three"
                " CPUs</strong> by pairing 1-round hardware AES (<code>GxHash</code>:"
                " x86 <code>AESENC</code> / Arm <code>AESE + AESMC</code>, <code>5.4"
                " cycles/key</code> on X925) with tableless pilot mixing and"
                " cacheline-local Elias-Fano overflow slots.</p>"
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
                    "100K Sparse u32 Keys -> Solver-Chosen Slot (0..N-1) · 1 Core"
                ),
                "claimed_html": (
                    "<strong>Constraint:</strong> Sub-3-bit Rust CPU-only"
                    " <code>Key -&gt; [0, N)</code> MPHF (payload permuted at build;"
                    " no GPU/WASM/C ABI needed)."
                ),
                "rerun_html": (
                    "<code>PtrHash</code> leads Intel Xeon (<code>1.90 vs 2.19"
                    " ns</code>), Arm X925 (<code>1.40 vs 2.57 ns</code>), 1T build"
                    " (<code>15.7-22.8 Mk/s</code>), and all 3 serial chains."
                ),
                "perfecthash_html": (
                    "<strong>Recommendation:</strong> Use <code>PtrHash</code> in Rust"
                    " for sub-3-bit CPU-only slot maps; use <code>Chm01</code>"
                    " (<code>0.87-0.99 ns</code>) when <code>34-67 bpk</code> fits"
                    " cache or caller IDs are fixed."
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
            "toc_label": "Half-RAM Functions & Rank",
            "boundary_tag": (
                "Boundary 5 · Half-RAM Caller-ID Tables (>65K Keys) & Monotone Sorted"
                " Rank"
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
                    "page": 2,
                    "label": "Monotone MPHF 2009/2014 (p. 2)",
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
                " <code>Chm01</code> stores 16-bit vertex weights (<code>~33.6"
                " bits/key</code>). Past <code>65,536</code> keys, <code>Chm01</code>"
                " widens each of its <code>~2.10N</code> vertices to"
                " <code>uint32_t</code>, jumping to <strong>67.2 bits/key</strong>"
                " (2.10 &times; 32 bits). By contrast, 3-hypergraph retrieval"
                " (<code>VFunc</code>, <code>~1.10N</code> vertices) and MPHF + value"
                " arrays (<code>PHunc</code> or <code>PtrHash + Perm[]</code>) stay"
                " near <strong>34.1 to 35.4 bits/key</strong> (~half the"
                " RAM).</p><p>Similarly, if your keys are already sorted on disk and"
                " you want <code>rank(k)</code> without storing an explicit <code>32"
                " bits/key</code> permutation at all, monotone minimal perfect hashes"
                " like <code>LeMonHash</code> exploit piecewise-linear key correlations"
                " in just ~2.5 to 4 bits/key total (at ~60-175 ns query latency).</p>"
            ),
            "perf": {
                "contract_label": "100K-50M Caller-Chosen 32-Bit Values & Sorted Rank",
                "claimed_html": (
                    "<strong>Constraint:</strong> &gt;65K keys with 32-bit values under"
                    " a tight L2/L3 byte budget, or sorted rank in &lt;5 bpk."
                ),
                "rerun_html": (
                    "<code>sux-rs PHunc</code> (<code>34.07 bpk</code>) and"
                    " <code>VFunc</code> (<code>35.39 bpk</code>) cut"
                    " <code>Chm01</code>'s <code>67.21 bpk</code> memory footprint"
                    " nearly in half."
                ),
                "perfecthash_html": (
                    "<strong>Recommendation:</strong> Use <code>VFunc</code> /"
                    " <code>PHunc</code> / <code>CompactPilot + Perm[]</code> when"
                    " halving RAM keeps the table in L3; use <code>LeMonHash</code> for"
                    " compact sorted rank."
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
                "<p>Engineers occasionally reach for a perfect hash table when all they"
                " actually do with the result is check whether a key exists before"
                " probing an expensive SSTable, disk page, or remote RPC. Storing an"
                " MPHF plus full 32- or 64-bit keys costs <code>35 to 100"
                " bits/key</code>, and even an unchecked 2-graph + 1-byte tag costs"
                " <code>~42 to 75 bits/key</code>.</p><p>If a tiny ~0.38%"
                " false-positive rate is acceptable and you do <em>not</em> use the"
                " returned <code>0 .. N-1</code> slot index to address an array,"
                " <strong><code>Binary Fuse8</code></strong> (<code>9.51 bpk</code>,"
                " <code>1.61 to 2.47 ns/key</code>, <code>45 to 73 Mkeys/s</code> 1T"
                " build) or RocksDB's <strong><code>Ribbon</code></strong> filter"
                " (~7.7-8.6 bpk) is dramatically smaller and faster to construct.</p>"
            ),
            "perf": {
                "contract_label": (
                    "100K u32 Boolean Membership Pre-Filter (~0.38% False Positives)"
                ),
                "claimed_html": (
                    "<strong>Constraint:</strong> Pure <code>bool"
                    " probably_contains(key)</code> check without payload indexing."
                ),
                "rerun_html": (
                    "<code>Binary Fuse8</code> is <strong>7.9x smaller</strong>"
                    " (<code>9.51 vs 75.21 bpk</code>), <strong>26%-31% faster</strong>"
                    " to query, and <strong>5x-6.5x faster</strong> to build."
                ),
                "perfecthash_html": (
                    "<strong>Recommendation:</strong> Use <code>Binary Fuse8</code>"
                    " (speed) or <code>Ribbon</code> (minimum RAM); reserve PerfectHash"
                    " <code>Tag8</code> for cases that also need an ID on hits."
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
    block_end_re = re.compile(r"</(?:p|li|div|ul|h[1-6])>", re.IGNORECASE)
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

    lines.extend(
        ["## Section 3: Novel Contributions in PerfectHash (No Known Prior Art)", ""]
    )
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
    block_end_re = re.compile(r"</(?:p|li|div|ul|h[1-6])>", re.IGNORECASE)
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
