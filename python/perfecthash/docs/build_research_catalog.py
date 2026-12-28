# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
# Keep long HTML literals in the research dataset intact.
# ruff: noqa: E501
"""Assemble and validate the 3-view PerfectHash Research catalog (`catalog.json` & `research-data.js`)."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

from .._repo import resolve_repo_root
from .research_chronology import (
    CHRONOLOGY,
    CONTRACTS,
    ERAS,
    TOPICS,
    pdf,
    tip,
)
from .research_chronology import (
    exh as exh,
)
from .research_tooltips import RESEARCH_TOOLTIPS

REPO_ROOT = resolve_repo_root()
SCRIPTS_DIR = REPO_ROOT / "scripts"
GUIDE_DIR = REPO_ROOT / "docs" / "guide"
RESEARCH_DIR = GUIDE_DIR / "research"
ASSETS_DIR = GUIDE_DIR / "assets"

FORBIDDEN_PUBLIC_TERMS = re.compile(
    r"\b(?:gr100|vera\s+rubin|vera\s+olympus|vera_rubin|nvl72|sm\s*10\.7|"
    r"nclsc|dlcluster|perfwg|case\.tpn\.nyc|gal\.tpn\.nyc)\b",
    re.IGNORECASE,
)


def _build_sota_matrix() -> list[dict[str, Any]]:
    return [
        {
            "contract_id": "c2_id",
            "is_perfecthash": True,
            "system_html": "PerfectHash <code>Chm01 RawDog SIMD</code>",
            "contract": "C2 · Prescribed ID (no Perm[])",
            "workload": "31,016 u32 (Assigned16)",
            "bpk": "33.61",
            "hardware": "EPYC 9575F / Apple M1 / Cortex-X925 / Grace",
            "throughput": "0.417 / 0.472 / 0.504 / 0.664 ns",
            "chain_or_build": "15-58 us RawDog JIT",
            "notes_html": "2 parallel loads, zero branches, returns caller ID directly without <code>Perm[]</code>.",
        },
        {
            "contract_id": "c2_id",
            "is_perfecthash": True,
            "system_html": "PerfectHash <code>Chm01</code>",
            "contract": "C2 · Prescribed ID (no Perm[])",
            "workload": "100,000 u32",
            "bpk": "67.21",
            "hardware": "Zen 4 7975WX / Xeon 8570 / Cortex-X925",
            "throughput": "0.993 / 0.988 / 0.871 ns",
            "chain_or_build": "17.87 / 14.56 / 12.40 ns chain",
            "notes_html": "Fastest C2 batch across all 3 CPU families (<code>3.4-4.4 cycles/key</code>).",
        },
        {
            "contract_id": "c2_id",
            "is_perfecthash": False,
            "system_html": "NetBSD <code>nbperf CHM</code> (patched <code>u32</code>)",
            "contract": "C2 · Prescribed ID (no Perm[])",
            "workload": "100,000 u32",
            "bpk": "67.20",
            "hardware": "Zen 4 7975WX / Xeon 8570 / Cortex-X925",
            "throughput": "3.126 / 2.568 / 1.924 ns",
            "chain_or_build": "20.23 / 17.44 / 11.67 ns chain",
            "notes_html": "Requires local <code>int32_t -&gt; uint32_t</code> codegen fix; uses <code>% V</code> modulus.",
        },
        {
            "contract_id": "c2_id",
            "is_perfecthash": False,
            "system_html": "<code>sux-rs VFunc</code> (Vigna 2026)",
            "contract": "C2 · Static Function",
            "workload": "100,000 u32",
            "bpk": "35.39",
            "hardware": "Zen 4 7975WX / Xeon 8570 / Cortex-X925",
            "throughput": "3.579 / 3.195 / 2.256 ns",
            "chain_or_build": "18.56 / 17.64 / 13.76 ns chain",
            "notes_html": "3-hypergraph sharded static function (~half the RAM of 32-bit 2-graph, 3 loads/query).",
        },
        {
            "contract_id": "c2_id",
            "is_perfecthash": False,
            "system_html": "<code>sux-rs MWHC</code> / <code>PHunc</code>",
            "contract": "C2 · Static Function",
            "workload": "100,000 u32",
            "bpk": "39.36 / 34.07",
            "hardware": "Zen 4 7975WX / Xeon 8570 / Cortex-X925",
            "throughput": "3.79 / 3.18 / 2.23 ns (MWHC)",
            "chain_or_build": "4.35 / 3.72 / 3.49 ns (PHunc)",
            "notes_html": "<code>PHunc</code> pairs a <code>PHastR</code> MPHF with an explicit packed value array.",
        },
        {
            "contract_id": "c2_id",
            "is_perfecthash": False,
            "system_html": "<code>CMPH 2.0.2 CHM</code>",
            "contract": "C2 · Prescribed ID",
            "workload": "100,000 u32",
            "bpk": "66.88",
            "hardware": "Zen 4 7975WX / Xeon 8570 / Cortex-X925",
            "throughput": "16.342 / 15.124 / 9.698 ns",
            "chain_or_build": "30.46 / 30.33 / 27.06 ns chain",
            "notes_html": "2 Jenkins byte hashes + 3 integer <code>div</code> instructions per query.",
        },
        {
            "contract_id": "c2_id",
            "is_perfecthash": True,
            "system_html": "50M Pointer-Chase: <code>Chm01</code> vs. <code>PtrHash+Perm</code>",
            "contract": "C2 · 50M Prescribed IDs",
            "workload": "50,000,000 u32 (DRAM)",
            "bpk": "67.20 vs 34.78",
            "hardware": "Threadripper PRO 7975WX (Zen 4)",
            "throughput": "10.04 vs 9.45 ns (fixed batch)",
            "chain_or_build": "149.85 vs 230.27 ns/step chain",
            "notes_html": "Avoiding dependent <code>Perm[slot]</code> DRAM read saves ~80 ns/step on serial chains.",
        },
        {
            "contract_id": "c1_slot",
            "is_perfecthash": True,
            "system_html": "PerfectHash <code>CompactPilot</code>",
            "contract": "C1 · Arbitrary Minimal Slot",
            "workload": "100,000 u32",
            "bpk": "2.55",
            "hardware": "Zen 4 7975WX / Xeon 8570 / Cortex-X925",
            "throughput": "1.563 / 2.187 / 2.572 ns",
            "chain_or_build": "15.60 / 17.52 / 16.27 ns chain",
            "notes_html": "Flat <code>[uint32_t Remap | uint8_t Pilots]</code>; scales to 1B keys in 5.38 s (64T CPU).",
        },
        {
            "contract_id": "c1_slot",
            "is_perfecthash": False,
            "system_html": "<code>PtrHash</code> (Groot Koerkamp 2025)",
            "contract": "C1 · Arbitrary Minimal Slot",
            "workload": "100,000 u32",
            "bpk": "2.78",
            "hardware": "Zen 4 7975WX / Xeon 8570 / Cortex-X925",
            "throughput": "2.540 / 1.902 / 1.395 ns",
            "chain_or_build": "11.21 / 12.39 / 8.72 ns chain",
            "notes_html": "32-ahead streaming pilot prefetch + hardware AES <code>GxHash</code> (leads Xeon &amp; X925 C1).",
        },
        {
            "contract_id": "c1_slot",
            "is_perfecthash": False,
            "system_html": "<code>sux-rs PHastR</code> (Vigna Oct 2026)",
            "contract": "C1 · Arbitrary Minimal Slot",
            "workload": "100,000 u32",
            "bpk": "2.06",
            "hardware": "Zen 4 7975WX / Xeon 8570 / Cortex-X925",
            "throughput": "3.182 / 2.968 / 2.870 ns",
            "chain_or_build": "14.43 / 14.55 / 11.00 ns chain",
            "notes_html": "Rotated bit-parallel seed windows; 0.5-0.7 bpk smaller than uncompressed pilot cuckoo.",
        },
        {
            "contract_id": "c1_slot",
            "is_perfecthash": False,
            "system_html": "<code>CMPH 2.0.2 BMZ</code> / <code>CHD</code>",
            "contract": "C1 · Arbitrary Minimal Slot",
            "workload": "100,000 u32",
            "bpk": "36.80 / 4.24",
            "hardware": "Zen 4 7975WX / Xeon 8570 / Cortex-X925",
            "throughput": "13.34 / 12.79 / 8.23 ns (BMZ)",
            "chain_or_build": "69.35 / 84.35 / 64.01 ns (CHD)",
            "notes_html": "Bit-packed variable-length seed decoding + divisions dominate CHD lookup cost.",
        },
        {
            "contract_id": "c3_checked",
            "is_perfecthash": True,
            "system_html": "PerfectHash <code>Chm01 Exact</code>",
            "contract": "C3 · Checked Exact Map",
            "workload": "100,000 u32",
            "bpk": "99.21",
            "hardware": "Zen 4 7975WX / Xeon 8570 / Cortex-X925",
            "throughput": "2.928 / 2.854 / 2.092 ns",
            "chain_or_build": "21.60 / 17.57 / 15.87 ns chain",
            "notes_html": "Slot-ordered <code>OrderedKeys</code> returns verified ID with zero separate <code>Rows[]</code> array.",
        },
        {
            "contract_id": "c3_checked",
            "is_perfecthash": False,
            "system_html": "<code>absl::flat_hash_map</code> (SwissTable)",
            "contract": "C3 · Mutable Open-Addressed Map",
            "workload": "100,000 u32",
            "bpk": "94.37",
            "hardware": "Zen 4 7975WX / Xeon 8570 / Cortex-X925",
            "throughput": "3.402 / 3.407 / 2.930 ns",
            "chain_or_build": "24.71 / 24.95 / 20.54 ns chain",
            "notes_html": "15x faster single-thread insert (<code>137.8</code> vs <code>9.0 Mkeys/s</code>); preferred when mutable or low K.",
        },
        {
            "contract_id": "c3_checked",
            "is_perfecthash": True,
            "system_html": "50M Checked: <code>CompactPilot D32</code> vs. <code>PtrHash</code> vs. <code>Abseil</code>",
            "contract": "C3 · 50M 64-Bit Checked Map",
            "workload": "50,000,000 u64 (DRAM)",
            "bpk": "~66.7 vs 144+",
            "hardware": "Zen 4 7975WX & Cortex-X925 (SVE2)",
            "throughput": "9.73-11.01 ns Zen 4 · 8.96-9.78 ns X925",
            "chain_or_build": "2.5x-3.1x faster than Abseil",
            "notes_html": "3-stage fused <code>D32</code> ring prefetches both pilots and <code>OrderedKeys[slot]</code>; beats stock PtrHash 1.8x on X925.",
        },
        {
            "contract_id": "gpu",
            "is_perfecthash": True,
            "system_html": "PerfectHash <code>PilotMphfCuda</code> + <code>device_view</code>",
            "contract": "GPU C1 Build & C3 Device Join",
            "workload": "50M u64 build · 24M join",
            "bpk": "2.67 (index)",
            "hardware": "RTX 5080 & NVIDIA B300 / GB300",
            "throughput": "46.28 Gprobes/s (GB300 join)",
            "chain_or_build": "430-948 Mkeys/s GPU build",
            "notes_html": "5.0x faster build than Vulkan <code>PHOBIC-GPU</code> (<code>86.3 Mkeys/s</code>), 12.9x faster than <code>GpuRecSplit</code> (<code>33.5 Mkeys/s</code>), 1.54x-1.67x faster probe than <code>cuco::static_map</code>.",
        },
        {
            "contract_id": "gpu",
            "is_perfecthash": True,
            "system_html": "PerfectHash <code>Chm02</code> + <code>Coverage.cu</code>",
            "contract": "GPU C2 Order-Preserving 2-Graph",
            "workload": "31K-10M u32",
            "bpk": "33.6-67.2",
            "hardware": "RTX 5080 / B200 / B300 / GB300",
            "throughput": "48+ Gkeys/s AOT · 888 Gkeys/s SMEM",
            "chain_or_build": "793 ms 10M solve (GB300)",
            "notes_html": "Carry-free <code>(Edge&lt;&lt;32)|1</code> single <code>atomicAdd</code>/<code>Sub</code> (<code>34x-67.6x</code> hub speedup) + 807 GB/s 32B-sector scorer.",
        },
    ]


def _build_foundations() -> list[dict[str, Any]]:
    return [
        {
            "id": "order-preserving-2graphs",
            "pillar_tag": "Pillar 1 · Direct ID Retrieval",
            "subsystem": "Chm01 (CPU) & Chm02 (CUDA)",
            "title": "From CHM92 Acyclic 2-Graphs to Sub-Nanosecond Prescribed-ID Lookups Without Perm[]",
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
                    "href": "../algorithms.html",
                    "external": False,
                },
            ],
            "body_html": (
                f"<p>Academic MPHF papers over the last fifteen years overwhelmingly optimize for one number: "
                f"squeezing {tip('bpk', 'bits per key')} from <code>2.6</code> down toward the "
                f"<code>1.4427 bpk</code> theoretical floor under Contract C1 (returning an <em>arbitrary</em> "
                f"solver-chosen slot in <code>[0, N)</code>). In real systems software (symbol resolvers, "
                f"database dictionary IDs, compiler opcode dispatch, packet routing, HFT instrument books), "
                f"you almost always need key <code>k</code> to return a <strong>specific caller-prescribed ID</strong> "
                f"(Contract C2). With an arbitrary-slot MPHF, mapping slot to target ID forces you to allocate "
                f"an extra <code>32 bits/key</code> <code>Perm[slot]</code> array <em>and</em> pay a serial "
                f"dependent memory load after the MPHF finishes.</p>"
                f"<p>PerfectHash builds on {pdf('chm92', 2, 'Czech, Havas, and Majewski (1992)')} because an "
                f"{tip('order-preserving', 'order-preserving')} {tip('2-graph', '2-graph')} folds the target "
                f"permutation directly into the two vertex weights: <code>Assigned[v1] + Assigned[v2]</code> "
                f"produces your prescribed ID in a single parallel step ({tip('mlp-mshr', 'MLP = 2')}, zero "
                f"dependent second hop, and only 2 random memory reads instead of 3-hypergraph <code>MWHC</code>/"
                f"<code>VFunc</code>'s 3 reads). Up to ~1M-10M keys (where <code>Assigned16</code>/<code>Assigned32</code> "
                f"stays inside L1/L2/L3 cache or 96 MiB {tip('3d-vcache', '3D V-Cache')}), this eliminates an "
                f"entire cache-latency serialized hop.</p>"
            ),
        },
        {
            "id": "xor-peeling-mystery",
            "pillar_tag": "Pillar 2 · Solver Data Structures",
            "subsystem": "GraphImpl2 -> GraphImpl3",
            "title": "The XOR-Edge Peeling Detective Story: NetBSD nbperf, Vigna's 2014 Packed Incidence Lists vs. 2016 Sux4J Gaussian Elimination",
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
                f"<p>PerfectHash's first CPU solver (<code>GraphImpl1</code>, 2018) used classic linked-list "
                f"adjacency chains. In 2020, <code>GraphImpl2</code> adopted Joerg Sonnenberger's clean "
                f"array-based BFS assignment from NetBSD <code>nbperf v1</code> (<code>3.54x</code> faster on <code>System32</code>). "
                f"Then in January 2021, Sonnenberger committed <code>graph2.c</code> rev 1.5 (<code>nbperf v2</code>), "
                f"ripping out linked lists in favor of <code>v-&gt;edges ^= edge; ++v-&gt;degree;</code>. When "
                f"asked by email how he came up with that trick, Sonnenberger remembered reading it in a paper "
                f"whose title had slipped his mind.</p>"
                f"<p>Tracing the literature pins down both pieces of that memory:</p>"
                f"<ul>"
                f"<li><strong>Where the {tip('xor-trick', 'XOR incidence trick')} was formalized for peeling:</strong> "
                f"{pdf('peeling14', 4, 'Belazzougui, Boldi, Ottaviano, Venturini, and Vigna (2013/2014, §4.1, p. 4)')} "
                f"explicitly defined the <code>(degree, xor_endpoints)</code> representation for hypergraph MPHF "
                f'peeling, naming it the <em>packed incidence list</em> ("the XOR trick") after earlier XOR-cell '
                f"peeling in {pdf('iblt11', 3, 'Invertible Bloom Lookup Tables (2011)')}.</li>"
                f"<li><strong>The Java Gaussian-elimination cousin:</strong> Two years later, "
                f"{pdf('gov16', 6, 'Genuzio, Ottaviano, and Vigna (SEA 2016)')} pushed 3-hypergraphs past the "
                f"peeling threshold using {tip('broadword-swar', 'broadword')} {tip('lazy-gaussian', 'lazy Gaussian elimination')} "
                f"over {tip('f3-system', 'F_3')} inside Vigna's deeply layered Java framework (<code>Sux4J</code>), "
                f"trading native runtime simplicity and query speed (~110-210 ns) for ~2.23-bit compactness.</li>"
                f"</ul>"
                f"<p>PerfectHash stayed squarely on linear-time 2-graph peeling and pushed the XOR representation "
                f"one step further in <code>GraphImpl3</code>: packing <code>(Degree8 &lt;&lt; 24) | XorEdge24</code> "
                f"into a single 32-bit word (halving vertex working memory), following newly exposed degree-1 "
                f"chains immediately in CPU registers, recording <code>PeeledVertices</code> so reverse assignment "
                f"needs no visited-bitmap scan, and tracking dirty cache lines for <code>O(k)</code> partial reset.</p>"
            ),
        },
        {
            "id": "hash-primitives",
            "pillar_tag": "Pillar 3 · Fast Seeded Integer Mixers",
            "subsystem": "Curated Symmetric 6-Hash Family",
            "title": "Moving Past 'Jenkins Is Good Enough': Universal Multiply-Shift, Marsaglia Xorshift, SplitMix64 & Philox",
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
                    "href": "../hash-functions.html",
                    "external": False,
                },
            ],
            "body_html": (
                f"<p>Classic MPHF implementations (<code>CMPH</code>, <code>nbperf</code>, early <code>CHD</code>/"
                f"<code>BDZ</code>) burned 18 to 25 serial {tip('arx', 'ARX')} instructions in Bob Jenkins' "
                f"<code>lookup2</code>/<code>lookup3</code> on every integer lookup, while dynamic hash maps "
                f"adopted 26-cycle {tip('prf', 'keyed SipHash-2-4')} to defend against adversarial hash-flooding "
                f"inserts. Static perfect hashing operates under a fundamentally friendlier threat model: the "
                f"entire key set is known and verified collision-free before the table is ever queried!</p>"
                f"<p>PerfectHash draws directly from {pdf('multiplyshift97', 3, 'Dietzfelbinger Multiply-Shift (1997)')}, "
                f"{pdf('marsaglia03', 1, 'Marsaglia Xorshift (2003)')}, <code>MurmurHash3</code> / "
                f"{pdf('splitmix14', 13, 'SplitMix64 (2014)')}, and {pdf('philox11', 7, 'Philox (2011)')}: "
                f"<code>CompactPilot</code> mixes 64-bit keys with <code>SplitMix64</code>, GPU <code>Chm02</code> "
                f"generates parallel candidate seeds with <code>Philox4x32-10</code>, and 2-graph lookups use "
                f"six curated 2-to-5-instruction symmetric integer mixers (replacing ~22-op scalar Jenkins loops "
                f"and 20-cycle divisions, and lowering 1-to-1 into our first-party <code>RawDog</code> SIMD emitters).</p>"
            ),
        },
        {
            "id": "fastrange-vs-modulus",
            "pillar_tag": "Pillar 4 · Division-Free Sizing",
            "subsystem": "--UseBipartiteGraph --UseFastRange",
            "title": "Eradicating % Prime (CMPH Autopsy) and 4x Power-of-Two Cliffs with Bipartite Lemire FastRange32",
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
                f"<p>Traditional CHM implementations faced an ugly choice: use integer modulus <code>hash % V</code> "
                f"for smooth <code>V = ceil(2.09N)</code> sizing (paying ~20-cycle hardware <code>div</code> "
                f"instructions on every leg, as in <code>CMPH</code> and <code>nbperf</code>), or round <code>V</code> "
                f"up to a power of two for single-cycle <code>&amp; Mask</code> masking. Power-of-two rounding "
                f"suffers a brutal <strong>4x memory cliff</strong> right at <code>N = 32,768</code>: vertex count "
                f"jumps from <code>65,536</code> to <code>131,072</code> <em>and</em> element width doubles from "
                f"<code>uint16_t</code> to <code>uint32_t</code> (<code>128 KiB -&gt; 512 KiB</code>)!</p>"
                f"<p>Adopting {pdf('fastrange19', 2, 'Lemire FastRange32 (2019)')} across two disjoint "
                f"{tip('bipartite-graph', 'bipartite')} banks (<code>[0, M1)</code> and <code>[M1, M1 + M2)</code>) "
                f"enabled PerfectHash to retire modulus masking completely: vertex counts scale smoothly at "
                f"<code>~2.10N</code> with zero divisions, 2-byte <code>Assigned16</code> tables stay active "
                f"all the way to <code>65,536</code> keys, and literal key <code>0</code> can never self-loop.</p>"
            ),
        },
        {
            "id": "bucket-pilot-cuckoo",
            "pillar_tag": "Pillar 5 · Sub-3-Bit LLC-Escape Tier",
            "subsystem": "CompactPilot (PilotMphf & PilotMphfCuda)",
            "title": "From FCH (1992) to PTHash, PHOBIC, PtrHash, and CompactPilot (~2.66 bits/key)",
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
                    "href": "../checked-lookups.html",
                    "external": False,
                },
            ],
            "body_html": (
                f"<p>Once key count climbs into the tens or hundreds of millions (<code>50M-1B</code> keys), a <code>67.2 bpk</code> "
                f"2-graph exceeds L3 cache (<code>~400 MiB</code> at 50M keys), whereas a compact ~2.6-bit index fits 50M "
                f"keys in ~16 MiB (staying inside L3 cache or GPU L2!). PerfectHash's <code>CompactPilot</code> "
                f"tier stands directly on the shoulders of {pdf('fch90', 8, 'FCH')}, {pdf('pthash21', 4, 'PTHash')}, "
                f"{pdf('phobic24', 5, 'PHOBIC')}, and especially {pdf('ptrhash25', 4, 'PtrHash (SEA 2025)')}: "
                f"it adopts skewed heavy-first buckets, uncompressed 8-bit <code>uint8_t</code> "
                f"{tip('pilot-byte', 'pilots')}, {tip('cuckoo-eviction', 'bucket-cuckoo eviction')}, and "
                f"32-ahead {tip('d32-prefetch', 'streaming software prefetch')}.</p>"
                f"<p>Where <code>CompactPilot</code> diverges is systems portability and GPU parallelism: we "
                f"replace {tip('elias-fano', 'Elias-Fano')} rank/select bit-scans with a flat <code>uint32_t Remap[]</code> "
                f"array (~1% overflow slots) and floating-point/LUT skew with pure integer quadratic math so the "
                f"exact same layout runs branchlessly in CPU <code>RawDog</code> SIMD, 40 KiB WebAssembly, and "
                f"zero-copy CUDA <code>device_view</code> kernels.</p>"
            ),
        },
        {
            "id": "rawdog-jit",
            "pillar_tag": "Pillar 6 · Sub-100 us Runtime Specialization",
            "subsystem": "RawDog Native, WASM & PTX Micro-JIT",
            "title": "From VCODE (1996), LLVM & TPDE (2026) to Zero-Dependency RawDog Micro-JITs",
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
                    "href": "../online-jit.html",
                    "external": False,
                },
                {
                    "label": "On-Device WASM Benchmark Lab",
                    "href": "../benchmark/",
                    "external": False,
                },
            ],
            "body_html": (
                f"<p>Generic table-driven C functions load seeds, shift counts, masks, and base pointers out of "
                f"a descriptor struct and dispatch through switch/function pointers, losing 30% to 3x throughput "
                f"on hot L1/L2 batches. Full compiler backends like LLVM OrcJIT or CUDA NVRTC recover AOT speed, "
                f"at the cost of tens of megabytes of binary dependencies and 5 to 90 milliseconds of compile latency.</p>"
                f"<p>Following {pdf('vcode96', 1, 'Engler VCODE (1996)')}'s direct-emission lineage, "
                f"{tip('rawdog-jit', 'RawDog')} emits immediate-specialized machine loops directly into memory "
                f"in <strong>15 to 58 &mu;s</strong> on x86-64 (SSE4.1/AVX2/AVX-512) and Arm64 (NEON/SVE2), "
                f"synthesizes ~500-950 byte {tip('wasm-simd128', 'WebAssembly SIMD128')} modules in ~0.3 ms on "
                f"W^X-locked mobile browsers, and emits direct CUDA PTX without NVRTC.</p>"
            ),
        },
        {
            "id": "candid-exit-ramps",
            "pillar_tag": "Pillar 7 · Honest Engineering Boundaries",
            "subsystem": "Configuration Advisor & When-Not-To-Use",
            "title": "SOTA Exit-Ramps: Where SwissTable, cuco, Binary Fuse, or Consensus Beat PerfectHash",
            "citations": [
                {
                    "paper_id": "binaryfuse22",
                    "page": 5,
                    "label": "Binary Fuse 2022 (p. 5)",
                },
                {
                    "paper_id": "warpcore20",
                    "page": 3,
                    "label": "WarpCore / cuco 2020 (p. 3)",
                },
                {
                    "paper_id": "consensus25",
                    "page": 15,
                    "label": "Consensus 2025 (p. 15)",
                },
                {"paper_id": "phastr26", "page": 3, "label": "PHastR 2026 (p. 3)"},
            ],
            "links": [
                {
                    "label": "When & When Not to Use PerfectHash",
                    "href": "../when-to-use.html",
                    "external": False,
                },
                {
                    "label": "Interactive Configuration Advisor",
                    "href": "../advisor.html",
                    "external": False,
                },
            ],
            "body_html": (
                "<p>No static perfect hash dominates every workload. Both our prose docs and our declarative "
                "<code>ph advise</code> engine check workload fit up front and steer you to a better SOTA "
                "data structure whenever PerfectHash is the wrong tool:</p>"
                "<ul>"
                "<li><strong>Mutable key sets or low query reuse (<code>K &lt; K*</code>):</strong> Use "
                "<strong>SwissTable (<code>absl::flat_hash_map</code> / <code>boost::unordered_flat_map</code>)</strong> "
                "on CPU or <strong><code>cuco::static_map</code> / <code>BGHT</code> / <code>WarpSpeed</code></strong> on GPU.</li>"
                "<li><strong>Approximate yes/no membership only (no <code>[0, N)</code> index needed):</strong> "
                "Use <strong><code>Binary Fuse8</code></strong> or <strong><code>Xor8</code> / <code>Ribbon</code></strong> "
                "(~9-10 bpk total vs. storing 32-128 bpk exact <code>OrderedKeys</code>).</li>"
                "<li><strong>Minimum archival MPHF space below 2.1 bits/key (arbitrary slot only):</strong> "
                "Use <strong><code>PHastR</code></strong> (~1.94-2.06 bpk, fast queries) or "
                "<strong><code>Consensus</code> / <code>Bipartite ShockHash</code> / <code>SIMDRecSplit</code></strong> "
                "(1.44-1.58 bpk).</li>"
                "<li><strong>Dense contiguous integer IDs, CIDR longest-prefix routing, or overlapping genomic k-mers:</strong> "
                "Use a direct <code>[min, max]</code> array, multibit <code>DIR-24-8</code> tries, or canonical k-mer "
                "<code>SSHash</code>/<code>Fulgor</code> indexes.</li>"
                "</ul>"
            ),
        },
    ]


def _build_novel() -> list[dict[str, Any]]:
    base_blob = "https://github.com/tpn/perfecthash/blob/14b6026a77c61b477f65637d2c67c8e4b9468ace"
    return [
        {
            "id": "seed-algebra",
            "badge": "Novel Contribution 1 · Hash Algebra",
            "area": "Structured-Key Acyclicity & Seed Sieving",
            "title": "Equal-Sum 1/B^2 Four-Cycle Theory, Cross-Ring XorShiftMultiplyRX, Odd/0x80000000 Normalization & L1 c2 Seed Sieving",
            "closest_prior_citations": [
                {
                    "paper_id": "multiplyshift97",
                    "page": 3,
                    "label": "Closest: Dietzfelbinger 1997 (p. 3)",
                },
                {
                    "paper_id": "bip_shockhash24",
                    "page": 4,
                    "label": "Closest: Bipartite ShockHash Pool (p. 4)",
                },
                {
                    "exhibit_id": "perfecthash-curated-6hash",
                    "label": "Code Exhibit · 6-Hash & Sieve",
                },
            ],
            "source_links": [
                {
                    "label": "include/PerfectHash/PerfectHash.h",
                    "url": f"{base_blob}/include/PerfectHash/PerfectHash.h#L2329-L2408",
                },
                {
                    "label": "src/PerfectHash/Graph.c",
                    "url": f"{base_blob}/src/PerfectHash/Graph.c",
                },
                {
                    "label": "src/PerfectHash/GraphAvxHash.hpp",
                    "url": f"{base_blob}/src/PerfectHash/GraphAvxHash.hpp",
                },
            ],
            "body_html": (
                f"<p><strong>Closest prior art:</strong> Dietzfelbinger's universal <code>MultiplyShift</code> "
                f"analyzes pairwise collisions, while <code>Bipartite ShockHash</code> filters pools of random "
                f"hashes by isolated degree-0 survival on uniform keys. Neither explains why single-multiply "
                f"2-graphs fail catastrophically at fixed <code>2.10N</code> sizing on real-world compiled RVA "
                f"and strided-offset tables (stalling for hundreds of thousands of attempts despite full pairwise "
                f"universality!).</p>"
                f"<p><strong>What is novel in PerfectHash:</strong></p>"
                f"<ul>"
                f"<li><strong>Equal-Sum {tip('equal-sum-4cycle', 'K_{2,2} Four-Cycle Law')}:</strong> Across 2.05 "
                f"million <code>System32</code> draws, high-{tip('additive-energy', 'additive-energy')} quadruples "
                f"(<code>k1 + k2 == k3 + k4</code>) survive linear modular multiplication whenever products do not "
                f"wrap a bucket boundary. Those quadruples generate 87% to 97% of first-failure 4-cycles at rate "
                f"<code>&propto; 1 / B^2</code>, quadrupling when a table splits into two half-size bipartite banks.</li>"
                f"<li><strong>Symmetric Two-Leg {tip('cross-ring-mixing', 'Cross-Ring Mixers')}:</strong> Placing "
                f"an <code>F_2</code> right-xorshift <em>before</em> an odd mod-<code>2^32</code> multiply "
                f"(<code>XorShiftMultiplyRX</code>) folds upper bits into lower bits before leftward carry "
                f"propagation. That single pre-multiply xorshift restores uniform-random ~26-31% first-draw "
                f"acyclicity with 1-to-1 SIMD lowering and zero emulated vector rotates.</li>"
                f"<li><strong>{tip('odd-multiplier', 'Odd-Seed Bijection')} + {tip('fixed-point-80000000', '0x80000000 Fixed-Point Escape')} + "
                f"{tip('c2-sieve', 'Decoupled O(K1 + K2) c2 Histogram Sieving')}:</strong> Enforcing odd multipliers "
                f"prevents low-bit seed collapse, while alternating singly-even multipliers escapes the universal "
                f"odd-multiply fixed point at <code>0x80000000</code>. Screening single-leg pair collisions in L1 "
                f"cache cuts 2-graph cycle counts <code>&beta;_1</code> by 4.4x to 5.0x whenever minimal "
                f"single-multiply kernels are pinned offline.</li>"
                f"</ul>"
            ),
            "code_sample": {
                "title": "XorShiftMultiplyRX: 3 scalar / 3 native SIMD ops per leg",
                "lang_badge": "C11 / AVX-512 / NEON / WASM SIMD128",
                "code": (
                    "static inline uint32_t XorShiftMultiplyRxFastRange(\n"
                    "    uint32_t Key, uint32_t OddSeed, unsigned Shift, uint32_t BankSize)\n"
                    "{\n"
                    "    const uint32_t Mixed = (Key ^ (Key >> Shift)) * (OddSeed | 1u);\n"
                    "    return (uint32_t)(((uint64_t)Mixed * (uint64_t)BankSize) >> 32);\n"
                    "}"
                ),
            },
            "impact": {
                "contract_label": "Fixed-Geometry Zero-Resize Solving Across Clustered Corpora",
                "claimed_html": "Single-multiply <code>MultiplyShiftR</code> requires 200,385 attempts on <code>HologramWorld-31016</code> and times out on <code>msedge-283263</code>.",
                "rerun_html": "Full 13,637-table Windows <code>System32</code> FastRange corpus solve drops <strong>26.8x</strong> (<code>38.06 s -&gt; 1.42 s</code>; <code>4.15</code> attempts/table).",
                "perfecthash_html": "24-table hard RVA stress suite solves in <strong>417x less solver CPU</strong> while keeping sub-nanosecond lookup speed (<code>0.42-0.55 ns/key</code>).",
            },
        },
        {
            "id": "gpu-chm02-peeling",
            "badge": "Novel Contribution 2 · GPU Graph Peeling",
            "area": "CUDA Chm02 Order-Preserving Solver",
            "title": "Carry-Free Packed Modular-Sum Incidence ((Edge << 32) | 1), Threshold2Bitset Round-0 Pruning & Single-CTA Tail Handoff",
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
                {
                    "label": "src/PerfectHashCuda/Threshold2Bitset.cuh",
                    "url": f"{base_blob}/src/PerfectHashCuda/Threshold2Bitset.cuh",
                },
            ],
            "body_html": (
                f"<p><strong>Closest prior art:</strong> Parallel GPU hypergraph peelers maintain either separate "
                f"<code>atomicAdd(degree)</code> + <code>atomicXor(edges)</code> arrays (creating race windows "
                f"between degree transitions and edge reads during concurrent leaf walks) or packed 64-bit "
                f"<code>atomicCAS</code> spin-loops that serialize catastrophically on high-degree hub vertices.</p>"
                f"<p><strong>What is novel in PerfectHash:</strong></p>"
                f"<ul>"
                f"<li><strong>{tip('modular-sum-incidence', 'Carry-Free Packed Modular-Sum Atomics')}:</strong> "
                f"Packing <code>(uint64_t(Edge) &lt;&lt; 32) | 1ULL</code> replaces XOR + CAS spin-loops with a "
                f"single hardware {tip('l2-rop-atomic', 'L2 ROP atomicAdd')} during insertion and a single "
                f"<code>atomicSub</code> during peeling. Because upper-half modular arithmetic cannot carry below "
                f"bit 32 and positive degrees never borrow across bit 32, the unique thread observing the "
                f"<code>2 -&gt; 1</code> transition reads the exact remaining incident edge from bits <code>[63:32]</code> "
                f"linearizably.</li>"
                f"<li><strong><code>Threshold2Bitset</code> Round-0 Filter &amp; Sparse Reset:</strong> For sparse "
                f"graphs, classifies <code>0 / 1 / &ge;2</code> degrees in 2 bits/vertex via relaxed "
                f"<code>fetch_or</code>, peels ~95%+ leaves in Round 0 before materializing 64-bit incidence "
                f"words only for residual degree-<code>&ge;2</code> edges, and resets only touched endpoints.</li>"
                f"<li><strong>{tip('cooperative-grid', 'Single-CTA Tail Handoff')} &amp; 2D Philox Speculative "
                f"Screening:</strong> Retires all thread blocks except Block 0 once the frontier drops below 256 "
                f"leaves (switching from <code>grid.sync()</code> to on-SM <code>__syncthreads()</code>) and "
                f"screens waves of Philox seeds concurrently across 2D CTA grids with deterministic mutual-leaf "
                f"tie breaking (<code>!Old &amp;&amp; Vertex &lt; Neighbor</code>).</li>"
                f"</ul>"
            ),
            "code_sample": {
                "title": "Linearizable single-atomic GPU degree + edge sum (zero CAS loops)",
                "lang_badge": "CUDA C++17 · cuda::atomic_ref<uint64_t> L2 ROP",
                "code": (
                    "__device__ __forceinline__ uint64_t PackEdgeIncidence(uint32_t Edge)\n"
                    "{\n"
                    "    return (static_cast<uint64_t>(Edge) << 32) | 1ULL;\n"
                    "}\n"
                    "// using Ref64 = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>;\n"
                    "// Insert: Ref64(V[u]).fetch_add(Delta, cuda::memory_order_relaxed);\n"
                    "// Peel:   New = Ref64(V[n]).fetch_sub(Delta, cuda::memory_order_relaxed) - Delta;\n"
                    "//         if (uint32_t(New) == 1u) NextLeafEdge = uint32_t(New >> 32);"
                ),
            },
            "impact": {
                "contract_label": "CUDA Chm02 1M-10M Order-Preserving 2-Graph Construction",
                "claimed_html": "64-bit CAS spin-peeling stalled at <code>2,961 ms</code> under hub contention on B200/B300.",
                "rerun_html": "Direct <code>fetch_sub</code> packed modular-sum cuts hub solves <strong>33.9x-67.6x</strong> (down to <code>67.7 ms</code>).",
                "perfecthash_html": "10M-key GPU peel speeds up <strong>3.76x</strong> on RTX 5080 and <strong>9.44x-9.52x</strong> on B200/GB300; 73.5K 1M-key graphs screened/s.",
            },
        },
        {
            "id": "pilot-mphf-cuda",
            "badge": "Novel Contribution 3 · Transactional GPU Cuckoo MPHF",
            "area": "PilotMphfCuda & High-Core CPU PilotMphf",
            "title": "Snapshot Propose-Commit Dual-atomicMin GPU Bucket-Cuckoo Solver, Monotone Integer Skew & Extreme-Value Tail Bounding",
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
                {
                    "label": "src/PerfectHash/PilotMphf.c",
                    "url": f"{base_blob}/src/PerfectHash/PilotMphf.c",
                },
            ],
            "body_html": (
                f"<p><strong>Closest prior art:</strong> <code>PHOBIC-GPU</code> builds skewed pilot MPHFs on "
                f"GPUs <em>without</em> cuckoo eviction (stalling on geometric tail-pilot searches at ~36-86 Mkeys/s), "
                f"while <code>PtrHash</code> uses 8-bit pilots + sequential CPU cuckoo eviction (which tears "
                f"multi-key victim buckets if parallelized naively across GPU blocks).</p>"
                f"<p><strong>What is novel in PerfectHash:</strong></p>"
                f"<ul>"
                f"<li><strong>{tip('dual-atomicmin', 'Transactional Dual-Domain atomicMin Propose-Commit')}:</strong> "
                f"Active unplaced buckets evaluate all 256 8-bit pilots against an immutable round snapshot, score "
                f"candidates by quadratic victim size + anti-reversal penalty, and stake packed <code>(Score &lt;&lt; 20) | BucketId</code> "
                f"<code>atomicMin</code> claims across <em>both</em> target output slots and whole victim bucket IDs. "
                f"A bucket commits its pilot if and only if it wins every slot and victim claim, guaranteeing "
                f"race-free multi-slot displacements across independent thread blocks without grid-wide spin-locks.</li>"
                f"<li><strong>Monotone Integer Quadratic Skew:</strong> <code>Sq - (Sq &gt;&gt; 2) + (Rem &gt;&gt; 2)</code> "
                f"skews bucket sizes using pure 32/64-bit integer arithmetic while preserving strict monotonicity, "
                f"so a single <code>cub::DeviceRadixSort</code> builds CSR bucket offsets and detects duplicate keys.</li>"
                f"<li><strong>Many-Core CPU Extreme-Value Straggler Cutoff:</strong> Bounds binomial max-load "
                f"shard stragglers via dual per-chain/per-shard eviction cutoffs and root-degree checks, cutting "
                f"64-thread 50M CPU build tail latency 23.3x (and solving 1 billion keys in <code>5.38 s</code>).</li>"
                f"</ul>"
            ),
            "code_sample": {
                "title": "Dual-domain atomicMin reservation (slots [0, S) + victims [S, S + B))",
                "lang_badge": "CUDA C++17 · PilotMphfCuda.cu",
                "code": (
                    "// Phase 1 (Propose): claim every target slot and every distinct victim bucket\n"
                    "for (uint32_t i = 0; i < BucketSize; ++i) {\n"
                    "    atomicMin(&Claims[TargetSlot[i]], ClaimWord);\n"
                    "    if (Owner[TargetSlot[i]] != EMPTY)\n"
                    "        atomicMin(&Claims[TotalSlots + Owner[TargetSlot[i]]], ClaimWord);\n"
                    "}\n"
                    "// Phase 2 (Commit): apply pilot iff every staked claim still equals ClaimWord"
                ),
            },
            "impact": {
                "contract_label": "50M 64-Bit MPHF Construction (~2.67 bits/key)",
                "claimed_html": "Published GPU MPHFs: <code>GpuRecSplit</code> ~33.5-70 Mkeys/s; <code>PHOBIC-GPU</code> ~35.7-86.3 Mkeys/s.",
                "rerun_html": "Same-host RTX 5080 50M u64 build: <code>PilotMphfCuda</code> <code>116.2 ms</code> vs. <code>PHOBIC-GPU</code> <code>579.4 ms</code> vs. <code>GpuRecSplit</code> <code>1,493.2 ms</code>.",
                "perfecthash_html": "<strong>5.0x-12.9x faster</strong> host-to-host build on RTX 5080, reaching <strong>610-948 Mkeys/s</strong> (<code>52.5 ms</code> @ 50M on B300) + native <code>46.3 Gprobes/s</code> GPU joins.",
            },
        },
        {
            "id": "memory-hierarchy-codesign",
            "badge": "Novel Contribution 4 · Silicon Cache & TLB Co-Design",
            "area": "Asymmetric Bipartite, +33CL uTag Skew & X3D Steering",
            "title": "Two-Constraint Asymmetric Bipartite Law (a1*a2 >= 1.10 + DTLB Reach), Zero-ALU +33 Cache-Line uTag Skew & Cold-Leg-First Loads",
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
                {
                    "exhibit_id": "perfecthash-cpu-peeling-and-locality",
                    "label": "Code Exhibit · PhChm01SkewBank",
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
                {
                    "label": "src/PerfectHash/ChmOnline01RawDogEmit.c",
                    "url": f"{base_blob}/src/PerfectHash/ChmOnline01RawDogEmit.c",
                },
            ],
            "body_html": (
                f"<p><strong>Closest prior art:</strong> Bipartite 2-graph constructions in literature split "
                f"vertices into two equal halves (<code>M1 = M2 &approx; 1.05N</code>) so both banks spill out of "
                f"L1/L2/L3 cache simultaneously, and align banks contiguously without modeling virtual-address "
                f"way predictors or DTLB page reach.</p>"
                f"<p><strong>What is novel in PerfectHash:</strong></p>"
                f"<ul>"
                f"<li><strong>Subcritical Asymmetric Bipartite Law:</strong> Random bipartite 2-graph acyclicity "
                f"depends on the <em>product</em> <code>&alpha;_1 &alpha;_2 = (M1 / N)(M2 / N) &gt; 1</code> "
                f"rather than equal bank sizes. Shrinking Bank 1 (for example <code>&alpha;_1 = 0.44, &alpha;_2 = 2.50</code>) "
                f"pins Bank 1 inside L2/L3 cache and cuts cold LLC/DRAM misses per lookup from 2 to 1. Our second "
                f"constraint bounds Bank 2 within {tip('dtlb-reach', 'DTLB page reach')}: on Grace Neoverse-V2, "
                f"switching <code>4 KiB</code> to <code>64 KiB</code> pages flips extreme <code>0.20/5.50</code> "
                f"asymmetry from a <code>+11.5%</code> slowdown to a <code>-13.2%</code> speedup.</li>"
                f"<li><strong>Zero-ALU <code>+33</code> Cache-Line {tip('utag-way-predictor', 'uTag Skew')} &amp; "
                f"Cold-Leg-First Dereferencing:</strong> Offsetting Bank 2 by <code>+33</code> cache lines "
                f"(<code>2,112 B mod 4,096</code>) defeats L1d set and Zen 4 linear-address <code>uTag</code> "
                f"self-eviction (<code>25.04 -&gt; 4.00 cycles/load</code>) with zero lookup ALU instructions, "
                f"while issuing the cold Bank-2 load into an {tip('mlp-mshr', 'MSHR')} first hides its latency "
                f"behind the hot Bank-1 L1/L2 hit.</li>"
                f"<li><strong>{tip('3d-vcache', 'Asymmetric 3D V-Cache CCD Steering')} &amp; Large Pages:</strong> "
                f"Automatically steers L1/L2-hot tables (&lt;1 MiB) to high-clocked frequency CCDs and 2M-10M "
                f"(<code>16-80 MiB</code>) tables to 96 MiB 3D V-Cache CCDs (<code>2.50x</code> speedup).</li>"
                f"</ul>"
            ),
            "impact": {
                "contract_label": "10M-Key Chm01 Shuffled Hits Across 18-20 CPU Profiles",
                "claimed_html": "Standard equal-bank page-aligned bipartite 2-graphs suffer dual-bank LLC misses and L1d <code>uTag</code> collisions.",
                "rerun_html": "L3-pinned <code>0.44/2.50</code> asymmetry + <code>+33CL</code> skew + Cold-Leg-First wins on <strong>18 / 18 tested CPU hosts</strong>.",
                "perfecthash_html": "Up to <strong>-22.7%</strong> latency reduction on Cortex-X925, <strong>-31.2%</strong> on Zipf(1.2) probes, and flat <code>3.91 ns/key</code> at 10M keys inside 96 MiB 3D V-Cache.",
            },
        },
        {
            "id": "endpoint-locality-search",
            "badge": "Novel Contribution 5 · Spatial Graph Optimization",
            "area": "--FindBestGraph, --KeysSubset & GPU Coverage.cu",
            "title": "Endpoint-True, Tree-Color-Invariant Spatial Locality Search (W256, P256, L2-Balanced J_hw, Hot-Key Subsets & 807 GB/s GPU Scorer)",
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
                    "label": "src/PerfectHashCuda/Coverage.cu",
                    "url": f"{base_blob}/src/PerfectHashCuda/Coverage.cu",
                },
            ],
            "body_html": (
                f"<p><strong>Closest prior art:</strong> Every published 2-graph or hypergraph MPHF constructor "
                f"stops on the <em>first</em> seed that peels acyclically. Even PerfectHash's own early 2018-2024 "
                f"<code>--FindBestGraph</code> heuristic scored histograms of non-zero values in <code>Assigned[]</code>, "
                f"which we proved suffered from two mathematical blind spots: <strong>zero-read blindness</strong> "
                f"(22% to 31% of runtime loads read <code>0</code>-valued tree roots!) and "
                f"{tip('tree-color-invariance', '+t / -t tree-coloring non-invariance')} (shifting bipartite tree "
                f"colors changed legacy <code>Rank</code> by 2.18x while executing the exact same memory reads!).</p>"
                f"<p><strong>What is novel in PerfectHash:</strong></p>"
                f"<ul>"
                f"<li><strong>Pre-<code>Assign()</code> Endpoint-True Objectives:</strong> Scores candidate "
                f"acyclic graphs directly on <code>VertexPairs</code> cache-line and page footprints before "
                f"running value assignment, optimizing 256-query windowed stream reuse (<code>W256</code>), "
                f"4 KiB page working-set footprint (<code>P256</code>), L2-set chi-square balance (<code>J_hw</code>), "
                f"and file-backed hot-key working sets (<code>--KeysSubset</code>), verified via in-place "
                f"<code>--TuneBestGraph</code> AB/BA shortlist timing.</li>"
                f"<li><strong>Device-Resident {tip('32b-sector', '32B-Sector')} GPU Scorer (<code>Coverage.cu</code>):</strong> "
                f"Evaluates 62 cache-line, GPU sector, L2 line, and page predicates directly on the GPU at "
                f"<strong>807.3 GB/s</strong> (84.2% of RTX 5080 peak GDDR7 bandwidth), returning a 272-byte "
                f"summary instead of copying gigabytes of candidate tables over PCIe.</li>"
                f"</ul>"
            ),
            "impact": {
                "contract_label": "CPU & GPU Spatial Graph Selection",
                "claimed_html": "First-graph-wins CHM scatters endpoints uniformly across all cache lines and TLB pages.",
                "rerun_html": "<code>W256</code> cuts sorted-stream lookup latency by <strong>-15.04%</strong> across 8 CPUs; <code>P256</code> cuts Zen 4 L1 DTLB misses <strong>3.7x</strong> (<code>709 -&gt; 192 / 1K</code>).",
                "perfecthash_html": "On RTX 5080, <code>Coverage.cu</code> runs <strong>85x-147x faster</strong> than host D2H scoring and boosts ordered GPU AOT probes <strong>+20%</strong> (<code>39.9 -&gt; 48.0 Gkeys/s</code>).",
            },
        },
        {
            "id": "rawdog-multi-target",
            "badge": "Novel Contribution 6 · Runtime Specialization",
            "area": "RawDog Native / WASM / PTX & Zero-Copy device_view",
            "title": "Sub-60 us Multi-ISA RawDog Native JIT (with 17-Page BTB-Safe VA Ring), Sub-Millisecond RawDog-WASM SIMD128 & Direct PTX / device_view",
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
                    "label": "Code Exhibit · RawDog VA Ring & device_view",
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
                {
                    "label": "wasm/js/rawdog-wasm-jit.mjs",
                    "url": f"{base_blob}/wasm/js/rawdog-wasm-jit.mjs",
                },
                {
                    "label": "include/PerfectHash/PerfectHashCudaDeviceView.cuh",
                    "url": f"{base_blob}/include/PerfectHash/PerfectHashCudaDeviceView.cuh",
                },
            ],
            "body_html": (
                f"<p><strong>Closest prior art:</strong> Existing MPHF libraries (<code>CMPH</code>, "
                f"<code>PTHash</code>, <code>PtrHash</code>, <code>sux-rs</code>) dispatch queries purely through "
                f"interpreted runtime struct fields, while general JIT compilers (<code>LLVM</code>, <code>NVRTC</code>) "
                f"take milliseconds and cannot emit executable pages inside browser sandboxes.</p>"
                f"<p><strong>What is novel in PerfectHash:</strong></p>"
                f"<ul>"
                f"<li><strong>Zero-Dependency {tip('rawdog-jit', 'Loop-in-JIT Vector & Scalar Emitters')}:</strong> "
                f"Bakes solved seeds, shift distances, FastRange multipliers, skew offsets, and table pointers "
                f"straight into immediate x86-64 (Scalar/SSE4.1/AVX2/AVX-512 gather-free in-register) and Arm64 "
                f"(<code>UBFX</code>, balanced NEON, Armv9 SVE2) loops in <strong>15 to 58 &mu;s</strong>, paired "
                f"with a 2,048-slot, 17-page-stride rotating virtual-address allocator that cured an 18.4x "
                f"{tip('btb-icache', 'Cortex-X925 BTB/I-cache recycled-VA stall')}.</li>"
                f"<li><strong>W^X-Safe {tip('wasm-simd128', 'RawDog-WASM Bytecode Synthesizer')}:</strong> "
                f"Synthesizes a complete ~500-954 byte <code>.wasm</code> module with <code>v128</code> SIMD128 "
                f"immediates in memory in <code>0.2-0.8 ms</code>, running <strong>2.06x faster</strong> than "
                f"<code>clang -O3 -msimd128</code> AOT WebAssembly on iOS/Android/desktop browsers.</li>"
                f"<li><strong>Pure-C <code>RawDog PTX</code> &amp; 192-Byte CUDA {tip('device-view', 'device_view')}:</strong> "
                f"Cuts warm GPU kernel specialization 200x-268x vs. NVRTC and fuses zero-copy "
                f"{tip('smem-cp-async', 'cp.async shared-memory')} or global probes directly inside caller CUDA kernels.</li>"
                f"</ul>"
            ),
            "impact": {
                "contract_label": "20-Profile CPU Fleet, Browser WASM & CUDA Runtime",
                "claimed_html": "LLVM MCJIT/OrcJIT takes ~2-15 ms; CUDA NVRTC takes ~31-90 ms; browser W^X blocks raw <code>PROT_EXEC</code>.",
                "rerun_html": "<code>RawDog</code> compiles in <strong>15.4-58 &mu;s</strong> (<code>24x-154x</code> faster than LLVM) and leads or ties AOT C++ <code>-O3</code> on <strong>16 of 20</strong> CPU profiles.",
                "perfecthash_html": "Hits <code>0.417 ns/key</code> (Zen 5), <code>0.472 ns/key</code> (Apple M1), <code>0.83 ns/key</code> (<code>RawDog-WASM SIMD128</code>), and <code>0.12 ms</code> warm PTX load.",
            },
        },
        {
            "id": "checked-and-downsizing",
            "badge": "Novel Contribution 7 · Exact Verification & Wide Keys",
            "area": "3-Stage D32 Checked Pipeline, Tag8 & Cross-ISA Downsizing",
            "title": "3-Stage Fused Ring-Pipelined Exact Lookups (D32 + Zero-Rows[] Chm01 + Tag8) & Constant-Time Cross-ISA 64/128-Bit Downsizing",
            "closest_prior_citations": [
                {
                    "paper_id": "ptrhash25",
                    "page": 8,
                    "label": "Closest: 1-Stage Slot Stream in PtrHash (p. 8)",
                },
                {
                    "exhibit_id": "perfecthash-gpu-and-rawdog-kernels",
                    "label": "Code Exhibit · CheckedRow & 6-Stage Bit Extract",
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
                    "label": "include/PerfectHash/PerfectHashOnlineJit.h",
                    "url": f"{base_blob}/include/PerfectHash/PerfectHashOnlineJit.h",
                },
            ],
            "body_html": (
                f"<p><strong>Closest prior art:</strong> <code>PtrHash::index_stream&lt;32&gt;</code> prefetches "
                f"bucket pilots 32 queries ahead, stopping at the slot index (leaving callers to suffer an "
                f"unprefetched DRAM miss on <code>Keys[slot]</code> when verifying exact membership!), while wide "
                f"64/128-bit keys are typically hashed down non-injectively rather than compressed losslessly.</p>"
                f"<p><strong>What is novel in PerfectHash:</strong></p>"
                f"<ul>"
                f"<li><strong>3-Stage Fused {tip('d32-prefetch', 'D32 Checked Ring')}:</strong> Stage 1 (<code>i + 32</code>) "
                f"mixes keys and prefetches pilot/vertex lines; Stage 2 (<code>i + 16</code>) resolves slots and "
                f"prefetches <code>OrderedKeys[slot]</code> (or filters misses via {tip('tag8-filter', '1-byte Tag8')} "
                f"without touching DRAM keys!); Stage 3 (<code>i</code>) compares keys in L1 cache, with native "
                f"checked <code>Chm01</code> omitting redundant identity <code>Rows[]</code> arrays (<code>200 MB</code> saved at 50M).</li>"
                f"<li><strong>Cross-ISA Constant-Time {tip('crit-bit', '64/128-Bit Injective Downsizing')}:</strong> "
                f"Combines x86-64 {tip('pext-bext', 'BMI2 PEXT')}, 4-vector unrolled Armv9 <code>FEAT_SVE_BitPerm</code> "
                f"(<code>svbext_u64 + svuzp1_u32</code>, <code>13.8x-18.6x</code> batch speedup on Grace), "
                f"two-limb <code>PhDownsizeKeys128</code>, and a dual-mode loop-free CUDA downsizer (shift-and-mask "
                f"run fusion for <code>&le; 8</code> bit runs + 6-stage parallel-prefix compress for <code>&gt; 8</code> "
                f"runs with zero {tip('warp-divergence', 'warp divergence')}).</li>"
                f"</ul>"
            ),
            "impact": {
                "contract_label": "50M-500M 64-Bit Exact Checked Lookups & Wide-Key Projection",
                "claimed_html": "Unfused MPHF + key verification stalls on cold DRAM <code>Keys[slot]</code> loads (<code>20-32 ns/key</code>).",
                "rerun_html": "50M Zen 4 checked lookup drops <code>20.10 -&gt; 10.20-11.01 ns/key</code> (<code>2.5x-3.1x</code> over <code>absl::flat_hash_map</code>); <code>Tag8</code> cuts 95%-miss latency <code>-36% to -40%</code>.",
                "perfecthash_html": "Armv9 SVE2 Cortex-X925 checked 50M hits <strong>8.96-9.21 ns/key</strong> (beating stock <code>PtrHash</code> by <strong>1.86x-1.92x</strong>); beats <code>PtrHash</code> <code>624 vs 567 Mq/s</code> at 500M keys.",
            },
        },
        {
            "id": "prefixes-and-hardware-targets",
            "badge": "Novel Contribution 8 · Prefixes, RTL, XDP & Zero-Build Mmap",
            "area": "PhString / PhPrefix, SystemVerilog II=1, Linux XDP & Mmap",
            "title": "SIMD Parallel Multi-Length Prefix Perfect Hashing (PhPrefix) & Cross-Target Synthesis (II=1 FPGA RTL, Verifier-Safe XDP & Zero-Build Mmap)",
            "closest_prior_citations": [
                {
                    "paper_id": "gperf90",
                    "page": 3,
                    "label": "Closest: Single-Keyword gperf 1990 (p. 3)",
                },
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
                    "label": "docs/guide/strings-and-prefixes.qmd",
                    "url": f"{base_blob}/docs/guide/strings-and-prefixes.qmd",
                },
                {
                    "label": "docs/guide/examples-net-hft.qmd",
                    "url": f"{base_blob}/docs/guide/examples-net-hft.qmd",
                },
            ],
            "body_html": (
                f"<p><strong>Closest prior art:</strong> Multi-length prefix and BPE token matchers walk serial "
                f"byte tries (<code>ZeroTrie</code>, Aho-Corasick DFAs) one character branch at a time, while "
                f"MPHF libraries stop at user-space C/C++/Rust structs.</p>"
                f"<p><strong>What is novel in PerfectHash:</strong></p>"
                f"<ul>"
                f"<li><strong>Sub-Linear <code>PhString</code> &amp; Parallel Multi-Length <code>PhPrefix</code>:</strong> "
                f"Extracts discriminative head/tail SIMD byte slices without <code>O(|s|)</code> interior scans "
                f"and probes up to 16 candidate prefix lengths simultaneously in AVX-512 / NEON registers to "
                f"resolve longest-prefix matches (such as <code>o200k_base</code> BPE vocabulary tokens) in "
                f"constant time.</li>"
                f"<li><strong>{tip('ii1-bram', 'II = 1 Dual-Bank BRAM / Combinatorial LUT6 SystemVerilog RTL')}:</strong> "
                f"Maps solved bipartite banks directly onto independent FPGA Block RAMs or 1-cycle LUT6 trees "
                f"(wired shifts/XORs + constant DSP multipliers) accepting a new key every clock tick with zero "
                f"arbitration stalls.</li>"
                f"<li><strong>{tip('xdp-verifier', 'Loop-Free Linux eBPF/XDP')} &amp; {tip('mmap-sidecar', 'Zero-Build Mmap Sidecars')}:</strong> "
                f"615-instruction loop-free packet lookup programs passing the Linux 6.17 XDP verifier with live "
                f"RCU table hot-swap, plus instant-load <code>mmap</code> Parquet dictionary footers and ELF "
                f"<code>.ph.hash</code> symbol sections that reduce effective runtime build cost to zero (<code>K* = 1</code>).</li>"
                f"</ul>"
            ),
            "impact": {
                "contract_label": "End-to-End Systems Deployments",
                "claimed_html": "Byte-trie walking and dynamic hash construction bottleneck startup and miss-heavy scans.",
                "rerun_html": "<code>PhPrefix</code> beats <code>ZeroTrie</code> by <strong>2.79x</strong> on 95%-miss scans; <code>o200k_base</code> BPE reaches <strong>196.4 MB/s</strong> vs. 8T <code>tiktoken</code> <code>140.3 MB/s</code>.",
                "perfecthash_html": "Zero-build <code>mmap</code> Parquet sidecars win <strong>4.02x at K = 1</strong>; late-scope ELF <code>.ph.hash</code> speeds up <code>dlsym</code> <strong>1.36x</strong>; 5M <code>/128</code> IPv6 wins <strong>1.42x</strong> in 2.06x less RAM.",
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
    papers = papers_manifest["papers"]
    exhibit_ids = {ex["id"] for ex in exhibits_manifest.get("exhibits", [])}

    # Deep-copy chronology entries and auto-populate symmetric forward `built_upon_by` links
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

    foundations = _build_foundations()
    novel = _build_novel()
    sota_matrix = _build_sota_matrix()

    catalog: dict[str, Any] = {
        "schema_version": "1.0.0",
        "pdfs_repository": papers_manifest["pdfs_repository"],
        "pdfs_commit": papers_manifest["pdfs_commit"],
        "hero_subtitle_html": (
            f"A single reference covering 66 years of {tip('mphf', 'minimal perfect hashing')}, "
            f"{tip('static-function', 'static retrieval')}, {tip('amq-filter', 'approximate filters')}, "
            f"GPU hash tables, and fast integer mixers, backed by <strong>{len(papers)} primary PDFs</strong> "
            f'from <a href="https://github.com/tpn/pdfs" target="_blank" rel="noopener"><code>tpn/pdfs</code></a>, '
            f"forensic code exhibits, and multi-architecture benchmarks across AMD Zen 4/5, Intel Xeon, "
            f"Arm Cortex-X925/Grace, Apple Silicon, and NVIDIA Hopper/Blackwell GPUs. "
            f"Hover or tap any {tip('bpk', 'dotted-underlined term')} for a plain-English explanation."
        ),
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
        "kpis": [
            {
                "value_html": f"{len(papers)} PDFs",
                "label_html": "Tracked in <code>gh:tpn/pdfs</code> &amp; viewable inline",
            },
            {
                "value_html": f"{len(chron_items)} Milestones",
                "label_html": "1960-2026 papers, libraries &amp; hash primitives",
            },
            {
                "value_html": "32 Repos",
                "label_html": "Verified C / C++ / Rust / Java / CUDA codebases",
            },
            {
                "value_html": "0.42 ns · 948 Mk/s",
                "label_html": "CPU <code>Chm01</code> lookup &amp; GPU <code>CompactPilot</code> build",
            },
        ],
        "foundations_intro_html": (
            '<div class="ph-entry-card" style="margin-bottom:1rem">'
            '<div class="ph-entry-body">'
            "<p><strong>How PerfectHash builds on prior research:</strong> Every architectural layer in PerfectHash "
            "starts from a proven result in algorithms or systems literature, strips away legacy bottlenecks "
            "(integer <code>%</code> divisions, byte-at-a-time Jenkins hashing, linked-list pointer chasing, "
            "and multi-millisecond compiler passes), and adapts the representation to modern superscalar SIMD "
            "pipelines, CPU cache/TLB hierarchies, and Hopper/Blackwell GPUs. The interactive table below summarizes "
            "our apples-to-apples re-benchmarks grouped strictly by <strong>Lookup Contract</strong>, "
            "followed by the seven core pillars we stand upon.</p>"
            "</div></div>"
        ),
        "novel_intro_html": (
            '<div class="ph-entry-card" style="margin-bottom:1rem">'
            '<div class="ph-entry-body">'
            "<p><strong>Scope &amp; prior-art boundary:</strong> We surveyed the academic and open-source perfect-hashing, "
            "static-retrieval, GPU-hashing, and dynamic-codegen literature through late 2026 (including the "
            f"{pdf('mphf_survey26', 1, '2026 ACM Computing Surveys MPHF survey')}, <code>PtrHash</code>, "
            "<code>PHOBIC</code>, <code>PHast</code>/<code>PHastR</code>, <code>VFunc</code>, <code>Consensus</code>, "
            "<code>GpuRecSplit</code>, <code>BGHT</code>, and <code>cuco</code>). Core mechanisms we <em>adapt</em> "
            "(order-preserving 2-graphs, XOR incidence peeling, skewed 8-bit pilot cuckooing, Lemire FastRange, "
            "SplitMix64/Philox, and direct machine-code emission) are credited in <strong>View 2</strong>. "
            "The eight contributions below capture the mathematical results, GPU atomic protocols, silicon "
            "layout laws, and multi-target specialization techniques developed in PerfectHash for which we found "
            "<strong>no prior art</strong> in published papers or libraries.</p>"
            "</div></div>"
        ),
        "eras": ERAS,
        "topics": TOPICS,
        "contracts": CONTRACTS,
        "papers": papers,
        "tooltips": RESEARCH_TOOLTIPS,
        "sota_matrix": sota_matrix,
        "chronology": chron_items,
        "foundations": foundations,
        "novel": novel,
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
    bad_match = FORBIDDEN_PUBLIC_TERMS.search(serialized)
    if bad_match:
        raise ValueError(
            f"Confidentiality violation in research catalog: {bad_match.group(0)!r}"
        )
    if "\u2014" in serialized or "&mdash;" in serialized:
        raise ValueError(
            "Em-dash found in research catalog prose; keep prose em-dash-free."
        )

    def check_no_raw_backticks(node: Any, path: str = "catalog") -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                check_no_raw_backticks(v, f"{path}.{k}")
        elif isinstance(node, list):
            for idx, v in enumerate(node):
                check_no_raw_backticks(v, f"{path}[{idx}]")
        elif (
            isinstance(node, str) and path.endswith(("_html", ".html")) and "`" in node
        ):
            raise ValueError(
                f"Raw Markdown backtick in HTML field {path}; use <code>...</code>."
            )

    check_no_raw_backticks(catalog)

    # 2. Tooltip key completeness
    tip_keys_used = set(re.findall(r'data-ph-tip="([^"]+)"', serialized))
    missing_tips = tip_keys_used - set(RESEARCH_TOOLTIPS.keys())
    if missing_tips:
        raise ValueError(
            f"Undefined tooltip keys referenced in prose: {sorted(missing_tips)}"
        )

    # 3. Validate every paper_id, page bound, and exhibit_id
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

    # Also scan inline <a ... data-source-id="X" data-page="Y"> links inside HTML strings
    for m in re.finditer(r'data-source-id="([^"]+)"\s+data-page="(\d+)"', serialized):
        pid, pg_s = m.group(1), int(m.group(2))
        if pid not in papers:
            raise ValueError(f"Inline HTML link references unknown paper_id {pid!r}")
        cited_papers.add(pid)
        if not (1 <= pg_s <= int(papers[pid]["pages"])):
            raise ValueError(f"Inline HTML link page {pg_s} out of range for {pid}")

    for m in re.finditer(r'data-exhibit-id="([^"]+)"', serialized):
        ex_id = m.group(1)
        if ex_id not in exhibit_ids:
            raise ValueError(
                f"Inline HTML link references unknown exhibit_id {ex_id!r}"
            )

    uncited = set(papers.keys()) - cited_papers
    if uncited:
        # Ensure 100% of papers in papers.json are reachable or prune unused entries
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
        "// Auto-generated by scripts/build_research_catalog.py.\n"
        "// Do not edit by hand; run `python3 scripts/build_research_catalog.py`.\n"
        f"globalThis.PERFECTHASH_RESEARCH_DATA = {js_payload};\n"
    )
    js_path.write_text(js_content, encoding="utf-8")
    return catalog_path, js_path


def render_research_markdown_for_llms(base_url: str) -> str:
    """Render a clean Markdown summary of all 3 Research views for `llms-full.txt`."""
    catalog = build_catalog()
    tag_re = re.compile(r"<[^>]+>")

    def strip_html(s: str) -> str:
        return html.unescape(tag_re.sub("", s)).strip()

    lines = [
        f"Interactive split-pane research hub: {base_url}/research/",
        "",
        "## View 1: Chronological Progression (1960-2026)",
        "",
    ]
    for it in catalog["chronology"]:
        yr = it.get("year_display", it["year"])
        lines.append(f"### {yr} - {it['title']} ({it['authors']}; {it['venue']})")
        lines.append(strip_html(it["summary_html"]))
        if it.get("repos"):
            repos_s = ", ".join(f"[{r['label']}]({r['url']})" for r in it["repos"])
            lines.append(f"- Code: {repos_s}")
        if it.get("perf"):
            p = it["perf"]
            lines.append(f"- Claimed: {strip_html(p['claimed_html'])}")
            lines.append(f"- Modern Re-Run: {strip_html(p['rerun_html'])}")
            lines.append(
                f"- PerfectHash ({p['contract_label']}): {strip_html(p['perfecthash_html'])}"
            )
        lines.append("")

    lines.extend(["## View 2: Foundations PerfectHash Builds Upon", ""])
    for pil in catalog["foundations"]:
        lines.append(f"### {pil['pillar_tag']}: {pil['title']}")
        lines.append(strip_html(pil["body_html"]))
        lines.append("")

    lines.extend(
        ["## View 3: Novel Contributions in PerfectHash (No Known Prior Art)", ""]
    )
    for nov in catalog["novel"]:
        lines.append(f"### {nov['badge']}: {nov['title']}")
        lines.append(strip_html(nov["body_html"]))
        if nov.get("impact"):
            imp = nov["impact"]
            lines.append(
                f"- Empirical Impact: {strip_html(imp['rerun_html'])} {strip_html(imp['perfecthash_html'])}"
            )
        lines.append("")

    return "\n".join(lines).strip()


def main() -> int:
    c_path, js_path = sync_research_catalog_files()
    cat = json.loads(c_path.read_text(encoding="utf-8"))
    print(
        f"Built {c_path.relative_to(REPO_ROOT)} and {js_path.relative_to(REPO_ROOT)}: "
        f"{len(cat['papers'])} papers, {len(cat['chronology'])} chronology entries, "
        f"{len(cat['foundations'])} foundation pillars, {len(cat['novel'])} novel contributions, "
        f"{len(cat['tooltips'])} tooltips."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
