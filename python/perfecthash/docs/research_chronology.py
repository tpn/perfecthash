# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Chronological progression milestones (1960-2026) for the PerfectHash Research hub."""

from __future__ import annotations

import html
from typing import Any


def tip(key: str, label: str) -> str:
    return (
        '<span role="button" tabindex="0" class="ph-term-tip" '
        f'data-ph-tip="{html.escape(key, quote=True)}" aria-expanded="false">'
        f"{html.escape(label)}</span>"
    )


def pdf(paper_id: str, page: int, label: str, reader_label: str | None = None) -> str:
    rlabel = reader_label or f"{paper_id} (p. {page}) · {label}"
    return (
        f'<a href="papers/{html.escape(paper_id, quote=True)}.pdf#page={int(page)}" '
        f'data-source="1" data-source-id="{html.escape(paper_id, quote=True)}" '
        f'data-page="{int(page)}" '
        f'data-source-label="{html.escape(rlabel, quote=True)}">'
        f"{html.escape(label)}</a>"
    )


def exh(exhibit_id: str, label: str, reader_label: str | None = None) -> str:
    rlabel = reader_label or label
    return (
        f'<a href="exhibits/{html.escape(exhibit_id, quote=True)}.html" '
        f'data-source="1" data-exhibit-id="{html.escape(exhibit_id, quote=True)}" '
        f'data-source-label="{html.escape(rlabel, quote=True)}">'
        f"{html.escape(label)}</a>"
    )


ERAS: list[dict[str, str]] = [
    {
        "id": "era1",
        "years": "1960 - 1990",
        "pill_label": "1960-1990 · Foundations",
        "title": "Random Graph Thresholds, Universal Hashing & Early Keyword Search",
        "description_html": (
            "Random graph phase transitions, universal randomized hash families,"
            " worst-case two-level O(1) dictionaries, and backtracking character-sum"
            " generators for compiler keywords."
        ),
    },
    {
        "id": "era2",
        "years": "1990 - 2009",
        "pill_label": "1990-2009 · Graphs & Displacement",
        "title": (
            "Acyclic 2-Graphs, Hypergraph Peeling, Hash-and-Displace & First"
            " Open-Source Libraries"
        ),
        "description_html": (
            "CHM order-preserving 2-graphs, MWHC/BDZ 3-hypergraph peeling, FCH/CHD"
            " bucket displacement, cuckoo eviction, multiply-shift integer hashing, and"
            " the CMPH and NetBSD nbperf libraries."
        ),
    },
    {
        "id": "era3",
        "years": "2010 - 2019",
        "pill_label": "2010-2019 · Modern Mixers & Linear Systems",
        "title": (
            "High-Speed Integer Mixers, Packed XOR Peeling, Lazy Gaussian Elimination &"
            " FastRange"
        ),
        "description_html": (
            "MurmurHash3, SplitMix64, SipHash, Philox, CLHash, cache-oblivious"
            " XOR-incidence peeling, F3 lazy Gaussian elimination in Sux4J, Othello"
            " 2-graph retrieval, and division-free FastRange."
        ),
    },
    {
        "id": "era4",
        "years": "2020 - 2026",
        "pill_label": "2020-2026 · Sub-2-Bit, RAM-Speed & GPU",
        "title": (
            "Recursive Splitting, Uncompressed Pilot-Cuckoo MPHFs, Static Filters & GPU"
            " Scale"
        ),
        "description_html": (
            "RecSplit and Consensus approaching 1.44 bits/key,"
            " PTHash/PHOBIC/PtrHash/PHastR trading bits for RAM-throughput queries,"
            " Binary Fuse8 and Ribbon filters, and GPU-native hash construction."
        ),
    },
]

TOPICS: list[dict[str, str]] = [
    {"id": "all", "label": "All Topics"},
    {"id": "graphs", "label": "2-Graphs & Order-Preserving"},
    {"id": "peeling", "label": "Hypergraph Peeling & Linear Systems"},
    {"id": "buckets", "label": "Bucket-Pilot & Cuckoo MPHFs"},
    {"id": "splitting", "label": "RecSplit, Learned & Sub-2-Bit"},
    {"id": "retrieval", "label": "Static Retrieval & AMQ Filters"},
    {"id": "gpu", "label": "GPU Hash Tables & MPHFs"},
    {"id": "mixers", "label": "Hash Functions & Range Reduction"},
    {"id": "codegen", "label": "Dynamic Codegen & Micro-JIT"},
]

CONTRACTS: list[dict[str, str]] = [
    {"id": "all", "label": "All Lookup Tasks"},
    {"id": "c2_id", "label": "Caller-Chosen ID / Static Function"},
    {"id": "c1_slot", "label": "Minimal Slot 0..N-1"},
    {"id": "c2_rank", "label": "Sorted Monotone Rank"},
    {"id": "c3_checked", "label": "Verified Exact Map"},
    {"id": "c3_filter", "label": "Boolean Filter"},
    {"id": "c0_hash", "label": "Hash Primitive / Theory"},
]

CHRONOLOGY: list[dict[str, Any]] = [
    {
        "id": "erdos60",
        "era": "era1",
        "year": 1960,
        "short_label": "Erdős\u2013Rényi Random Graphs",
        "title": "On the Evolution of Random Graphs",
        "authors": "Pál Erdős, Alfréd Rényi",
        "venue": (
            "Publications of the Mathematical Institute of the Hungarian Academy of"
            " Sciences, 1960"
        ),
        "topic": "graphs",
        "topic_label": "2-Graphs & Order-Preserving",
        "contract": "c0_hash",
        "contract_label": "Graph Threshold Theory",
        "paper_id": "erdos60",
        "citations": [
            {
                "paper_id": "erdos60",
                "page": 28,
                "label": "Subcritical component structure (p. 28)",
            },
            {"paper_id": "erdos60", "page": 40, "label": "Giant component (p. 40)"},
            {
                "paper_id": "psw96",
                "page": 3,
                "label": "Pittel, Spencer and Wormald · k-core threshold (p. 3)",
            },
        ],
        "repos": [],
        "builds_upon": [],
        "perfecthash_links": [
            {
                "label": "Chm01 and Chm02 graph sizing",
                "href": "#foundation-order-preserving-2graphs",
                "jump_view": "foundations",
                "target_id": "order-preserving-2graphs",
            },
        ],
        "summary_html": (
            "<p>Erdős and Rényi studied a simple graph with <code>N</code> distinct"
            " edges chosen uniformly among <code>V</code> vertices. At a fixed density"
            " below half an edge per vertex, each connected component is a tree or"
            " contains just one cycle with high probability. Above that"
            f" {tip('erdos-renyi', 'threshold')}, one component grows to contain a"
            " positive fraction of the vertices.</p><p>Even one cycle can block leaf"
            f" peeling. The chance of a {tip('acyclic', 'cycle-free')} draw depends on"
            " how the edges are sampled. CHM later distinguished unrestricted,"
            " loop-free and bipartite draws. Pittel, Spencer and Wormald studied a"
            " different threshold, where repeated removal of vertices of degree below"
            " <code>k</code> leaves a large core for <code>k &ge; 3</code>.</p>"
        ),
    },
    {
        "id": "bloom70",
        "era": "era1",
        "year": 1970,
        "short_label": "Bloom Filters",
        "title": "Space/Time Trade-offs in Hash Coding with Allowable Errors",
        "authors": "Burton H. Bloom",
        "venue": "Communications of the ACM 13(7), 1970",
        "topic": "retrieval",
        "topic_label": "Static Retrieval & AMQ Filters",
        "contract": "c3_filter",
        "contract_label": "Boolean Filter",
        "paper_id": "bloom70",
        "citations": [
            {"paper_id": "bloom70", "page": 2, "label": "p. 2 · Bit-Array Method 2"},
        ],
        "repos": [],
        "builds_upon": [],
        "summary_html": (
            "<p>A Bloom filter represents a set with a bit array. Inserting a key sets"
            " <code>k</code> bits. Any clear bit at query time rules out membership."
            " If all are set, another key may still account for each bit. With an"
            " optimal number of hashes the filter needs about <code>1.44 log2(1 /"
            f" &epsilon;)</code> {tip('bpk', 'bits/key')} for false-positive rate"
            " <code>&epsilon;</code>.</p><p>For static sets, Xor8 and Binary Fuse8"
            " query three fingerprint locations. Ribbon uses a banded system. All"
            f" three support {tip('amq-filter', 'approximate membership')}.</p>"
        ),
    },
    {
        "id": "carter79",
        "era": "era1",
        "year": 1979,
        "short_label": "Carter-Wegman Universal Hashing",
        "title": "Universal Classes of Hash Functions",
        "authors": "J. Lawrence Carter, Mark N. Wegman",
        "venue": "Journal of Computer and System Sciences 18(2), 1979",
        "topic": "mixers",
        "topic_label": "Hash Functions & Range Reduction",
        "contract": "c0_hash",
        "contract_label": "Hash Primitive / Theory",
        "paper_id": "carter79",
        "citations": [
            {
                "paper_id": "carter79",
                "page": 2,
                "label": "p. 2 · Universal_2 Definition",
            },
            {
                "paper_id": "carter79",
                "page": 4,
                "label": "p. 4 · Affine mod Prime Class",
            },
        ],
        "repos": [],
        "builds_upon": [],
        "perfecthash_links": [
            {
                "label": "Seeded 6-Hash Family",
                "href": "#foundation-hash-primitives",
                "jump_view": "foundations",
                "target_id": "hash-primitives",
            },
        ],
        "summary_html": (
            "<p>Before 1979, hashing analysis had to assume input keys were drawn"
            " uniformly at random, an assumption real program symbols and sequential"
            " IDs violate immediately. Carter and Wegman moved the randomness out of"
            " the input data and into a"
            f" {tip('universal-hashing', 'seeded family of hash functions')}: pick a"
            " random function <code>h_s</code> after the key set is fixed, and any"
            " pair of distinct keys collides with probability at most <code>1 /"
            " M</code> regardless of how adversarial the keys are.</p><p>Their initial"
            " constructions used <code>((a * x + b) mod p) mod M</code> over prime"
            " fields. Later work replaced the costly <code>mod p</code> division with"
            " word-level binary multiplication and shifts.</p>"
        ),
    },
    {
        "id": "cichelli80",
        "era": "era1",
        "year": 1980,
        "year_display": "1980 - 1989",
        "short_label": "Cichelli Backtracking MPHF",
        "title": (
            "Minimal Perfect Hash Functions Made Simple (& Early Backtracking"
            " Follow-Ups)"
        ),
        "authors": (
            "Richard J. Cichelli, with follow-ups by Gary Haggard and Kevin Karplus,"
            " Nick Cercone and Max Krause"
        ),
        "venue": "Communications of the ACM 23(1), 1980",
        "topic": "buckets",
        "topic_label": "Bucket-Pilot & Cuckoo MPHFs",
        "contract": "c2_id",
        "contract_label": "Keyword Slot / ID",
        "paper_id": "cichelli80",
        "citations": [
            {
                "paper_id": "cichelli80",
                "page": 1,
                "label": "p. 1 · len + val(first) + val(last)",
            },
            {
                "paper_id": "sebesta86",
                "page": 1,
                "label": "Haggard and Karplus · 1986 (p. 1)",
            },
            {
                "paper_id": "informal89",
                "page": 1,
                "label": "Cercone and Krause · 1989 (p. 1)",
            },
        ],
        "repos": [],
        "builds_upon": [],
        "summary_html": (
            f"<p>Cichelli builds a {tip('mphf', 'minimal perfect hash')} for compiler"
            " keywords using <code>length(w) + g[first(w)] + g[last(w)]</code>. A"
            " backtracking search assigns small integers to the character weights. Two"
            " words of equal length with the same first and last characters always"
            " collide, whatever weights the search tries.</p>"
        ),
    },
    {
        "id": "fks84",
        "era": "era1",
        "year": 1984,
        "short_label": "FKS Two-Level O(1) Table",
        "title": "Storing a Sparse Table with O(1) Worst Case Access Time (FKS)",
        "authors": "Michael L. Fredman, Janos Komlos, Endre Szemeredi",
        "venue": "Journal of the ACM 31(3) / FOCS 1982, 1984",
        "topic": "buckets",
        "topic_label": "Bucket-Pilot & Cuckoo MPHFs",
        "contract": "c3_checked",
        "contract_label": "Checked Exact Map",
        "paper_id": "fks84",
        "citations": [
            {
                "paper_id": "fks84",
                "page": 2,
                "label": "p. 2 · Two-Level Quadratic Bins",
            },
            {
                "paper_id": "fks84",
                "page": 4,
                "label": "p. 4 · Linear Total Space Theorem",
            },
        ],
        "repos": [],
        "builds_upon": ["carter79"],
        "summary_html": (
            "<p>The landmark theoretical proof that a static set of <code>N</code>"
            " keys from an arbitrary universe can be stored in <code>O(N)</code> words"
            " with <strong>deterministic worst-case <code>O(1)</code></strong> query"
            f" time. FKS hashes keys with a {tip('universal-hashing', '2-universal')}"
            " top-level hash into <code>N</code> buckets, checks that the sum of"
            " squared bucket sizes <code>&sum; b_i^2</code> is linear, and gives each"
            " bucket <code>i</code> its own collision-free sub-table of size"
            " <code>b_i^2</code> with its own per-bucket seed.</p><p><strong>The"
            " catch:</strong> Lookups are <em>serial</em> (you must load bucket"
            " <code>i</code>'s descriptor and seed from memory before you can even"
            " compute the second-level address), and total space is several words per"
            " key rather than a few bits.</p>"
        ),
    },
    {
        "id": "ebert87",
        "era": "era1",
        "year": 1987,
        "short_label": "Ebert Edge-Oriented Graphs",
        "title": "A Versatile Data Structure for Edge-Oriented Graph Algorithms",
        "authors": "Jürgen Ebert",
        "venue": "Communications of the ACM 30(6), 1987",
        "topic": "graphs",
        "topic_label": "2-Graphs & Order-Preserving",
        "contract": "c0_hash",
        "contract_label": "Graph Representation",
        "paper_id": "ebert87",
        "citations": [
            {
                "paper_id": "ebert87",
                "page": 5,
                "label": "Signed edge identifiers and incidence chains (p. 5)",
            },
            {
                "paper_id": "tarjan72",
                "page": 1,
                "label": "Tarjan · depth-first search (p. 1)",
            },
        ],
        "repos": [],
        "builds_upon": [],
        "summary_html": (
            "<p>Ebert assigns each edge a stable integer identifier. The sign records"
            " the direction of traversal, and two arrays link the edges incident to"
            " each vertex. Parallel edges retain distinct identities. A builder can"
            " enumerate all neighbors in time proportional to the"
            " degree.</p><p>PerfectHash <code>GraphImpl1</code> uses an offset to"
            " distinguish the endpoints. For peeling, <code>GraphImpl3</code> only"
            " needs to recover an edge at degree one, so it can replace the lists with"
            f" a degree and an {tip('xor-trick', 'XOR accumulator')}.</p>"
        ),
    },
    {
        "id": "gperf90",
        "era": "era1",
        "year": 1990,
        "short_label": "GNU gperf",
        "title": "GPERF: A Perfect Hash Function Generator",
        "authors": "Douglas C. Schmidt",
        "venue": "2nd USENIX C++ Conference, 1990",
        "topic": "codegen",
        "topic_label": "Dynamic Codegen & Micro-JIT",
        "contract": "c3_checked",
        "contract_label": "Checked Keyword Map",
        "paper_id": "gperf90",
        "citations": [
            {"paper_id": "gperf90", "page": 3, "label": "p. 3 · asso_values[] Table"},
            {"paper_id": "gperf90", "page": 6, "label": "p. 6 · Generated C Lookup"},
        ],
        "repos": [
            {
                "label": "GNU gperf (Savannah Git)",
                "url": "https://git.savannah.gnu.org/cgit/gperf.git",
            },
        ],
        "builds_upon": ["cichelli80"],
        "perfecthash_links": [
            {
                "label": "Offline C/C++/Rust Codegen",
                "href": "../user-guide/offline-codegen/",
            },
        ],
        "summary_html": (
            "<p>Generalized Cichelli's endpoint sum to user-selected or"
            " auto-discovered discriminative byte positions (<code>len + &sum;"
            " asso_values[key[pos_i]]</code>) and emitted self-contained C/C++ source"
            " code with an inlined string verification table, becoming the standard"
            " build-time keyword recognizer in GCC, Clang, glibc, and browser engines"
            " for small 20-to-500-keyword grammars.</p><p><strong>The catch:</strong>"
            " Non-minimal sparse tables explode to hundreds of"
            f" {tip('bpk', 'bits/key')} to avoid backtracking collisions and do not"
            " scale to tens of thousands or millions of binary keys.</p>"
        ),
        "perf": {
            "contract_label": "C3 Checked Exact Keyword ID (256 4-byte ASCII keywords)",
            "claimed_html": (
                "Sub-second C code generation on 1990 Sun-4 SPARC workstations for 30"
                " to 300 C++/Ada reserved words."
            ),
            "rerun_html": (
                "<strong>256 keywords (775.5 bpk):</strong> Batch <code>3.26 ns</code>"
                " (<code>14.6 cyc</code>) Zen 4 · <code>2.81 ns</code> Xeon 8570 ·"
                " <code>2.39 ns</code> Cortex-X925; chain <code>6.03-6.62"
                " ns/step</code>."
            ),
            "perfecthash_html": (
                "<strong>PerfectHash Chm01 Exact (68.0 bpk, 11.4x smaller):</strong>"
                " Batch <code>2.32 ns</code> Zen 4 · <code>2.59 ns</code> Xeon 8570 ·"
                " <code>1.58 ns</code> Cortex-X925 (unchecked <code>0.47-0.80"
                " ns</code>); scales identically to 10M+ keys."
            ),
        },
    },
    {
        "id": "fch90",
        "era": "era2",
        "year": 1992,
        "year_display": "1990 / 1992",
        "short_label": "FCH Skewed Buckets",
        "title": (
            "Practical Minimal Perfect Hashing Functions for Large Databases and the"
            " FCH family"
        ),
        "authors": "Edward A. Fox, Lenwood S. Heath, Qi Fan Chen, Amjad M. Daoud",
        "venue": (
            "Virginia Tech TR-90-41 (1990), Communications of the ACM and SIGIR (1992)"
        ),
        "topic": "buckets",
        "topic_label": "Bucket-Pilot & Cuckoo MPHFs",
        "contract": "c1_slot",
        "contract_label": "Minimal Slot [0, N)",
        "paper_id": "fch90",
        "citations": [
            {
                "paper_id": "fch90",
                "page": 9,
                "label": "Virginia Tech report · dependency graph (p. 9)",
            },
            {
                "paper_id": "pthash21",
                "page": 3,
                "label": "PTHash account of FCH · 60/30 skew (p. 3)",
            },
        ],
        "repos": [
            {
                "label": "CMPH fch.c",
                "url": "https://github.com/tpn/cmph/blob/68705bea2990/src/fch.c",
            },
        ],
        "builds_upon": ["cichelli80", "fks84"],
        "perfecthash_links": [
            {
                "label": "CompactPilot Quadratic Skew",
                "href": "#foundation-bucket-pilot-cuckoo",
                "jump_view": "foundations",
                "target_id": "bucket-pilot-cuckoo",
            },
        ],
        "summary_html": (
            "<p>The Virginia Tech report by Fox, Heath, Chen and Daoud uses a"
            " dependency graph to schedule difficult groups early. The related"
            " three-author FCH algorithm by Fox, Chen and Heath places the largest"
            " buckets first.</p><p>As PTHash recounts, FCH maps about 60% of keys into"
            f" 30% of buckets. This {tip('skew-bucketing', 'skew')} leaves many small"
            " groups for the last few free slots. A displacement for each bucket must"
            " place all its keys without a collision.</p>"
        ),
    },
    {
        "id": "chm92",
        "era": "era2",
        "year": 1992,
        "short_label": "CHM Acyclic 2-Graphs",
        "title": (
            "An Optimal Algorithm for Generating Minimal Perfect Hash Functions (CHM)"
        ),
        "authors": "Zbigniew J. Czech, George Havas, Bohdan S. Majewski",
        "venue": "Information Processing Letters 43(5), 1992",
        "topic": "graphs",
        "topic_label": "2-Graphs & Order-Preserving",
        "contract": "c2_id",
        "contract_label": "Prescribed ID / Static Function",
        "paper_id": "chm92",
        "citations": [
            {"paper_id": "chm92", "page": 2, "label": "p. 2 · Acyclic 2-Graph Model"},
            {
                "paper_id": "chm92",
                "page": 4,
                "label": "Tree traversal and assignment (p. 4)",
            },
            {
                "paper_id": "chm92",
                "page": 6,
                "label": "Acyclicity in different graph models (p. 6)",
            },
            {
                "paper_id": "chm92",
                "page": 9,
                "label": "Table 1 · Mapping, assignment and total time (p. 9)",
            },
            {
                "paper_id": "tarjan79",
                "page": 1,
                "label": "Tarjan · path compression and path products (p. 1)",
            },
            {
                "paper_id": "no03",
                "page": 11,
                "label": "Nieuwenhuis and Oliveras · representative offsets (p. 11)",
            },
            {
                "paper_id": "no05",
                "page": 5,
                "label": "Nieuwenhuis and Oliveras · explaining unions (p. 5)",
            },
            {
                "paper_id": "jt16",
                "page": 6,
                "label": "Jayanti and Tarjan · splitting (p. 6)",
            },
            {
                "paper_id": "connectit21",
                "page": 35,
                "label": "ConnectIt · asynchronous union-find (p. 35)",
            },
            {
                "paper_id": "blelloch2012",
                "page": 8,
                "label": "Deterministic reservations (p. 8)",
            },
        ],
        "repos": [
            {
                "label": "tpn/perfecthash (Chm01 / Chm02)",
                "url": "https://github.com/tpn/perfecthash",
            },
        ],
        "builds_upon": ["erdos60", "carter79", "ebert87"],
        "perfecthash_links": [
            {
                "label": "Chm01 & Chm02 Architecture",
                "href": "#foundation-order-preserving-2graphs",
                "jump_view": "foundations",
                "target_id": "order-preserving-2graphs",
            },
        ],
        "summary_html": (
            f"<p>CHM maps each key to an edge in a {tip('2-graph', 'random graph')}. On"
            " a forest, set a root to zero and assign <code>g[child] = target -"
            " g[parent]</code> modulo the key count. Adding two independently loaded"
            " endpoint values modulo that count recovers the prescribed ID. The"
            f" {tip('order-preserving', 'input order')} can be arbitrary.</p><p>CHM"
            " uses set union to detect cycles early. PerfectHash preserves the two"
            " endpoint reads in <code>Chm01</code> and <code>Chm02</code> and can"
            " reduce the sum with an index mask. The related work below traces how"
            " path compression, offsets and parallel linking support other ways of"
            " assigning the endpoint values.</p>"
        ),
        "perf": {
            "contract_label": (
                "C2 Caller-Prescribed ID (31K to 100K keys, zero Perm[] indirection)"
            ),
            "claimed_html": (
                "For 524,288 keys at <code>V = 3N</code>, CHM averaged 1.736 attempts"
                " and 32.907 seconds on a Sun SPARCstation 2. Table 1 reports 22.493"
                " seconds for mapping and 10.414 seconds for assignment."
            ),
            "rerun_html": (
                "Legacy CHM implementations paid heavy division + string-hash overhead:"
                " <code>CMPH 2.0.2 CHM</code> takes <code>9.70-16.34 ns/key</code> and"
                " <code>nbperf CHM</code> takes <code>1.92-3.13 ns/key</code> at 100K"
                " keys."
            ),
            "perfecthash_html": (
                "<strong>PerfectHash Chm01:</strong> <code>0.42-0.54 ns/key</code> at"
                " 31K keys (Zen 5 / M1 / Cortex-X925) and <code>0.87-0.99 ns/key</code>"
                " (<code>3.4-4.4 cyc</code>) at 100K keys; <strong>GPU Chm02:</strong>"
                " <code>48+ Gkeys/s</code> AOT / <code>888 Gkeys/s</code> in SMEM."
            ),
        },
    },
    {
        "id": "mwhc96",
        "era": "era2",
        "year": 1996,
        "year_display": "1993 - 1997",
        "short_label": "MWHC r-Hypergraph Peeling",
        "title": (
            "A Family of Perfect Hashing Methods (MWHC Hypergraphs & 1997 CHM Survey)"
        ),
        "authors": (
            "Bohdan S. Majewski, Nicholas C. Wormald, George Havas, Zbigniew J. Czech"
        ),
        "venue": (
            "WG 1993 / TR0257 (1993-1994), The Computer Journal 39(6) (1996), TCS"
            " Survey (1997)"
        ),
        "topic": "peeling",
        "topic_label": "Hypergraph Peeling & Linear Systems",
        "contract": "c2_id",
        "contract_label": "Prescribed ID / Static Function",
        "paper_id": "mwhc96",
        "citations": [
            {
                "paper_id": "mwhc96",
                "page": 3,
                "label": "MWHC96 (p. 3 · r-Graph Peeling)",
            },
            {"paper_id": "mwhc96", "page": 11, "label": "MWHC96 (p. 11 · c_3 = 1.23N)"},
            {
                "paper_id": "hm93",
                "page": 8,
                "label": "Havas and Majewski · cyclic assignments, Theorem 5 (p. 8)",
            },
            {"paper_id": "hmwc94", "page": 1, "label": "WG 1994 (p. 1)"},
            {"paper_id": "chm97", "page": 1, "label": "1997 Survey (p. 1)"},
            {
                "paper_id": "chm97",
                "page": 125,
                "label": "CHM · cyclic assignments, Theorem 6.11 (p. 125)",
            },
        ],
        "repos": [
            {"label": "sux-rs VFunc / MWHC", "url": "https://github.com/vigna/sux-rs"},
        ],
        "builds_upon": ["chm92"],
        "summary_html": (
            "<p>MWHC maps each key to an"
            f" {tip('r-hypergraph', 'edge with r endpoints')}. The builder removes an"
            " edge at a degree-one vertex, then replays removals in reverse. Each"
            " removed edge has a free variable that can satisfy its prescribed output."
            f" With three endpoints the {tip('peeling-threshold', 'peeling threshold')}"
            " is about <code>1.23N</code> vertices. Lookup needs three"
            " reads.</p><p>For ordinary graphs, cycles can admit particular"
            " assignments. Consider a simple bipartite graph with <code>N</code> edges"
            " labeled by a permutation of <code>0..N-1</code>. Havas and Majewski"
            " show it suffices for the alternating sum on every basis cycle in each"
            " biconnected component to vanish modulo <code>N</code>. The CHM survey"
            " gives the same condition in Theorem 6.11.</p>"
        ),
        "perf": {
            "contract_label": "C2 Caller-Prescribed 32-Bit ID (100K u32 keys)",
            "claimed_html": (
                "MWHC reports a peeling threshold near <code>1.23N</code> vertices"
                " for three endpoints per key."
            ),
            "rerun_html": (
                "<strong>Modern Rust <code>sux MWHC</code> (39.36 bpk):</strong> Batch"
                " <code>3.79 ns</code> (<code>16.9 cyc</code>) Zen 4 · <code>3.18"
                " ns</code> Xeon 8570 · <code>2.23 ns</code> Cortex-X925; chain"
                " <code>14.15-19.53 ns/step</code>."
            ),
            "perfecthash_html": (
                "<strong>PerfectHash Chm01 (67.21 bpk, 2 loads vs 3):</strong> Batch"
                " <code>0.99 ns</code> Zen 4 · <code>0.99 ns</code> Xeon 8570 ·"
                " <code>0.87 ns</code> Cortex-X925 (<strong>2.6x-3.8x faster</strong>)."
            ),
        },
    },
    {
        "id": "vcode96",
        "era": "era2",
        "year": 1996,
        "short_label": "VCODE In-Place Codegen",
        "title": (
            "VCODE: A Retargetable, Extensible, Very Fast Dynamic Code Generation"
            " System"
        ),
        "authors": "Dawson R. Engler",
        "venue": "ACM SIGPLAN PLDI 1996",
        "topic": "codegen",
        "topic_label": "Dynamic Codegen & Micro-JIT",
        "contract": "c0_hash",
        "contract_label": "Runtime Machine-Code JIT",
        "paper_id": "vcode96",
        "citations": [
            {
                "paper_id": "vcode96",
                "page": 1,
                "label": "p. 1 · Zero-IR In-Place Emission",
            },
            {"paper_id": "llvm04", "page": 3, "label": "LLVM · SSA form (p. 3)"},
            {
                "paper_id": "detours99",
                "page": 1,
                "label": "Detours · preserving the original function (p. 1)",
            },
            {
                "paper_id": "mcnellis18",
                "page": 181,
                "label": "Windows unwind data (p. 181)",
            },
        ],
        "repos": [
            {
                "label": "MIT PDOS VCODE Archive",
                "url": "https://pdos.csail.mit.edu/~engler/vcode.html",
            },
        ],
        "builds_upon": [],
        "perfecthash_links": [
            {
                "label": "RawDog Micro-JIT (15-58 us)",
                "href": "#foundation-rawdog-jit",
                "jump_view": "foundations",
                "target_id": "rawdog-jit",
            },
        ],
        "summary_html": (
            "<p>Demonstrated that runtime specialization does not need an abstract"
            " syntax tree, SSA graph, or multi-pass register allocator: emitting"
            " native instructions directly into an executable buffer in ~6 to 10 host"
            " instructions per emitted instruction cuts dynamic compilation overhead"
            " from milliseconds to microseconds. PerfectHash's zero-dependency"
            f" {tip('rawdog-jit', 'RawDog Micro-JIT')} applies this exact philosophy to"
            " x86-64, Arm64, WebAssembly, and PTX lookup kernels.</p>"
        ),
    },
    {
        "id": "multiplyshift97",
        "era": "era2",
        "year": 1997,
        "short_label": "Dietzfelbinger Multiply-Shift",
        "title": (
            "A Reliable Randomized Algorithm for the Closest-Pair Problem"
            " (Multiply-Shift Hashing)"
        ),
        "authors": (
            "Martin Dietzfelbinger, Torben Hagerup, Jyrki Katajainen, Martti Penttonen"
        ),
        "venue": "Journal of Algorithms 25(1), 1997",
        "topic": "mixers",
        "topic_label": "Hash Functions & Range Reduction",
        "contract": "c0_hash",
        "contract_label": "Hash Primitive / Theory",
        "paper_id": "multiplyshift97",
        "citations": [
            {
                "paper_id": "multiplyshift97",
                "page": 9,
                "label": "Multiply-shift · Lemma 2.4 (p. 9)",
            },
            {
                "paper_id": "schellbach09",
                "page": 39,
                "label": "Schellbach dissertation · multiplicative classes (p. 39)",
            },
        ],
        "repos": [],
        "builds_upon": ["carter79"],
        "perfecthash_links": [
            {
                "label": "MultiplyShiftR & MultiplyShiftRX",
                "href": "#foundation-hash-primitives",
                "jump_view": "foundations",
                "target_id": "hash-primitives",
            },
            {
                "label": "Equal sums and seeded xorshift",
                "href": "#novel-equal-sum-xsmrx",
                "jump_view": "novel",
                "target_id": "equal-sum-xsmrx",
            },
        ],
        "summary_html": (
            f"<p>Choose a uniformly random {tip('odd-multiplier', 'odd multiplier')}"
            " and keep the high <code>l</code> bits of the product modulo"
            " <code>2^w</code>. Lemma 2.4 bounds the collision probability for any"
            " distinct pair by <code>2 / 2^l</code>.</p><p>This"
            f" {tip('universal-hashing', 'pairwise bound')} leaves open how often a"
            " whole graph has a cycle. Schellbach's dissertation gives examples of"
            " cuckoo placement failure for multiplicative families. PerfectHash"
            f" measures the effect of {tip('equal-sum-4cycle', 'equal-sum quadruples')}"
            " on address sets and adds a seeded xorshift before multiplication.</p>"
        ),
        "code_sample": {
            "title": (
                "Dietzfelbinger Multiply-Shift (1 scalar odd multiply + 1 right shift)"
            ),
            "lang_badge": (
                "C11 · Universal Binary Word Hash (~4 cycles scalar ALU latency)"
            ),
            "code": (
                "static inline uint32_t multiply_shift_u32(uint32_t x, uint32_t odd_a,"
                " unsigned index_bits)\n{\n    return (x * (odd_a | 1u)) >> (32u -"
                " index_bits);\n}"
            ),
        },
    },
    {
        "id": "jenkins97",
        "era": "era2",
        "year": 1997,
        "year_display": "1997 / 2006",
        "short_label": "Bob Jenkins lookup2 / lookup3",
        "title": (
            "Bob Jenkins lookup2 (1997) & lookup3 (2006): The 'Good Enough' Default of"
            " Classic MPHFs"
        ),
        "authors": "Bob Jenkins",
        "venue": (
            "Dr. Dobb's Journal (Sept 1997) & burtleburtle.net/bob/c/lookup3.c (May"
            " 2006)"
        ),
        "topic": "mixers",
        "topic_label": "Hash Functions & Range Reduction",
        "contract": "c0_hash",
        "contract_label": "Hash Primitive",
        "primary_exhibit_id": "hash-primitives-evolution",
        "citations": [
            {
                "exhibit_id": "hash-primitives-evolution",
                "label": "Code Exhibit · Jenkins vs. Modern Mixers",
            },
        ],
        "repos": [
            {
                "label": "tpn/cmph-2.0 jenkins_hash.c",
                "url": (
                    "https://github.com/tpn/cmph-2.0/blob/f82e550b1628b6316048996d1297b9b4def74cd7/src/jenkins_hash.c"
                ),
            },
            {
                "label": "tpn/nbperf mi_vector_hash.c",
                "url": (
                    "https://github.com/tpn/nbperf/blob/49e004072b21/v1/mi_vector_hash.c"
                ),
            },
        ],
        "builds_upon": [],
        "perfecthash_links": [
            {
                "label": "Why We Retired Jenkins (4.3x Slower)",
                "href": "#foundation-hash-primitives",
                "jump_view": "foundations",
                "target_id": "hash-primitives",
            },
        ],
        "summary_html": (
            "<p>Bob Jenkins designed <code>lookup2</code> and <code>lookup3</code> as"
            " general-purpose variable-length byte-string hashes using multi-stage"
            f" {tip('arx', 'ARX')} mixing across three 32-bit words (<code>a, b,"
            f" c</code>) to achieve full {tip('avalanche', 'avalanche')} on arbitrary"
            " text. Because one <code>lookup2/3</code> call conveniently emits three"
            " 32-bit state words, <code>CMPH</code>, <code>nbperf</code> (via NetBSD's"
            " <code>mi_vector_hash</code>), and nearly two decades of MPHF papers"
            " adopted Jenkins unconditionally even for 4-byte integer"
            " keys.</p><p>Surveying the literature in 2018 made this stand out"
            " immediately: executing 18 to 25 serial shifts, rotates, XORs, and"
            " subtractions just to hash a fixed 32-bit integer costs 4x to 11x more"
            " CPU time than the actual table loads.</p>"
        ),
        "code_sample": {
            "title": "Jenkins lookup3 final(a, b, c): 6 dependent ARX stages",
            "lang_badge": (
                "C11 · 18 serial ARX ops in final() (~18-25 ops per 4-byte key)"
            ),
            "code": (
                "#define rot(x,k) (((x)<<(k)) | ((x)>>(32-(k))))\n"
                "#define final(a,b,c) { \\\n"
                "    c ^= b; c -= rot(b,14);  a ^= c; a -= rot(c,11); \\\n"
                "    b ^= a; b -= rot(a,25);  c ^= b; c -= rot(b,16); \\\n"
                "    a ^= c; a -= rot(c,4);   b ^= a; b -= rot(a,14); \\\n"
                "    c ^= b; c -= rot(b,24); }\n"
            ),
        },
    },
    {
        "id": "pagh99",
        "era": "era2",
        "year": 1999,
        "short_label": "Pagh Hash and Displace",
        "title": (
            "Hash and Displace: Efficient Evaluation of Minimal Perfect Hash Functions"
        ),
        "authors": "Rasmus Pagh",
        "venue": "WADS 1999 (LNCS 1663)",
        "topic": "buckets",
        "topic_label": "Bucket-Pilot & Cuckoo MPHFs",
        "contract": "c1_slot",
        "contract_label": "Minimal Slot [0, N)",
        "paper_id": "pagh99",
        "citations": [
            {
                "paper_id": "pagh99",
                "page": 3,
                "label": "p. 3 · Single-Table Displacement",
            },
        ],
        "repos": [],
        "builds_upon": ["fks84", "fch90"],
        "summary_html": (
            "<p>Combined <code>FKS84</code>'s rigorous randomized collision bounds with"
            " <code>FCH90</code>'s single flat target domain: instead of allocating a"
            " separate quadratic sub-array per bucket, Pagh proved that resolving"
            " bucket collisions by choosing a single per-bucket additive/XOR"
            " displacement into one shared table of size <code>&ge; N</code> succeeds"
            " in expected linear time and needs only two probes (one displacement read,"
            " one data read).</p>"
        ),
    },
    {
        "id": "cuckoo01",
        "era": "era2",
        "year": 2001,
        "year_display": "2001 / 2004",
        "short_label": "Cuckoo Hashing",
        "title": "Cuckoo Hashing",
        "authors": "Rasmus Pagh, Flemming Friche Rodler",
        "venue": "ESA 2001 & Journal of Algorithms 51(2), 2004",
        "topic": "buckets",
        "topic_label": "Bucket-Pilot & Cuckoo MPHFs",
        "contract": "c3_checked",
        "contract_label": "Checked Exact Map",
        "paper_id": "cuckoo01",
        "citations": [
            {
                "paper_id": "cuckoo01",
                "page": 4,
                "label": "ESA 2001 (p. 4 · Two-choice eviction)",
            },
            {"paper_id": "cuckoo04", "page": 1, "label": "J. Alg. 2004 (p. 1)"},
            {
                "paper_id": "kutzelnigg06",
                "page": 1,
                "label": "Kutzelnigg · bipartite random graphs (p. 1)",
            },
            {
                "paper_id": "patrascu12",
                "page": 5,
                "label": "Simple tabulation and cuckoo hashing (p. 5)",
            },
        ],
        "repos": [],
        "builds_upon": ["erdos60", "carter79"],
        "perfecthash_links": [
            {
                "label": "PilotMphfCuda Transactional Cuckoo",
                "href": "#novel-pilot-mphf-cuda",
                "jump_view": "novel",
                "target_id": "pilot-mphf-cuda",
            },
        ],
        "summary_html": (
            "<p>A key occupies one of two candidate cells. A lookup checks both"
            " cells and compares keys. An insertion can"
            f" {tip('cuckoo-eviction', 'displace a resident')} to its other location."
            " If the chain grows too long, the builder rehashes.</p><p>Each key is an"
            " edge in a bipartite graph. A component with more edges than vertices"
            " cannot place all its keys. Trees and single-cycle components can."
            " PtrHash and PerfectHash <code>CompactPilot</code> adapt displacement to"
            " move entire buckets during construction.</p>"
        ),
    },
    {
        "id": "marsaglia03",
        "era": "era2",
        "year": 2003,
        "year_display": "2003 / 2016",
        "short_label": "Marsaglia Xorshift",
        "title": "Xorshift RNGs (& Vigna's Scrambled Xorshift* Analysis)",
        "authors": "George Marsaglia (2003); Sebastiano Vigna (2016)",
        "venue": "Journal of Statistical Software 8(14), 2003 & ACM TOMS 42(4), 2016",
        "topic": "mixers",
        "topic_label": "Hash Functions & Range Reduction",
        "contract": "c0_hash",
        "contract_label": "Hash Primitive",
        "paper_id": "marsaglia03",
        "citations": [
            {
                "paper_id": "marsaglia03",
                "page": 1,
                "label": "Marsaglia 2003 (p. 1 · x ^= x >> r)",
            },
            {
                "paper_id": "vigna_xorshift16",
                "page": 1,
                "label": "Vigna 2016 (p. 1 · xorshift*)",
            },
        ],
        "repos": [],
        "builds_upon": [],
        "perfecthash_links": [
            {
                "label": "XorShiftMultiplyRX Cross-Ring Algebra",
                "href": "#novel-equal-sum-xsmrx",
                "jump_view": "novel",
                "target_id": "equal-sum-xsmrx",
            },
        ],
        "summary_html": (
            "<p>Marsaglia showed that three shift-and-XOR steps (<code>x ^= x &lt;&lt;"
            " a; x ^= x &gt;&gt; b; x ^= x &lt;&lt; c;</code>) form an ultra-fast"
            f" {tip('bijection', 'bijection')} on non-zero words, though pure xorshift"
            f" remains strictly {tip('gf2-linear', 'GF(2)-linear')}. Vigna (2016)"
            " analyzed scrambling xorshift state with a final odd multiplication"
            " (<code>xorshift*</code>).</p><p>In PerfectHash, a single right-xorshift"
            " <code>k ^ (k &gt;&gt; r)</code> placed <em>before</em> odd"
            " multiplication folds high bits down into low bits where multiplication's"
            " leftward carries can avalanche them back up, breaking"
            f" {tip('cross-ring-mixing', 'both GF(2) and mod-2^32 linearity')} at"
            " once.</p>"
        ),
        "code_sample": {
            "title": (
                "Marsaglia xorshift32 vs. Vigna xorshift64* (non-linear '*' scrambler)"
            ),
            "lang_badge": "C11 · Bijective Bit-Folding Primitives",
            "code": (
                "static inline uint32_t marsaglia_xorshift32(uint32_t x)\n"
                "{\n"
                "    x ^= x << 13; x ^= x >> 17; x ^= x << 5;\n"
                "    return x;\n"
                "}"
            ),
        },
    },
    {
        "id": "bloomier04",
        "era": "era2",
        "year": 2004,
        "short_label": "Bloomier Filters",
        "title": (
            "The Bloomier Filter: An Efficient Data Structure for Static Support Lookup"
            " Tables"
        ),
        "authors": "Bernard Chazelle, Joe Kilian, Ronitt Rubinfeld, Ayellet Tal",
        "venue": "ACM-SIAM SODA 2004",
        "topic": "retrieval",
        "topic_label": "Static Retrieval & AMQ Filters",
        "contract": "c2_id",
        "contract_label": "Static Function",
        "paper_id": "bloomier04",
        "citations": [
            {
                "paper_id": "bloomier04",
                "page": 4,
                "label": "Masked XOR retrieval (p. 4)",
            },
            {
                "paper_id": "dp08",
                "page": 13,
                "label": "Dietzfelbinger and Pagh · Theorem 11, eq. (7) (p. 13)",
            },
            {
                "paper_id": "porat09",
                "page": 8,
                "label": "Porat · solving binary systems (p. 8)",
            },
        ],
        "repos": [],
        "builds_upon": ["bloom70", "mwhc96"],
        "summary_html": (
            "<p>A Bloomier filter encodes a"
            f" {tip('static-function', 'function on a fixed set of keys')}. Looking up"
            " a member combines several table entries and a mask by XOR to recover its"
            " exact value. An unknown key usually decodes to an invalid value. Later"
            " work by Dietzfelbinger and Pagh studies weighted retrieval over finite"
            " fields. Porat studies binary systems.</p>"
        ),
    },
    {
        "id": "cmph_bmz05",
        "era": "era2",
        "year": 2005,
        "year_display": "2004 - 2009",
        "short_label": "BMZ, BDZ & SourceForge CMPH",
        "title": "BMZ, external-memory construction, BDZ and the CMPH library",
        "authors": (
            "Fabiano C. Botelho, Yoshiharu Kohayakawa, Rasmus Pagh, Nivio Ziviani"
        ),
        "venue": (
            "WEA 2005, 2006 external-memory manuscript, WADS 2007 and the CMPH library"
        ),
        "topic": "peeling",
        "topic_label": "Hypergraph Peeling & Linear Systems",
        "contract": "c1_slot",
        "contract_label": "MPHF Library (C1 & C2)",
        "paper_id": "bdz07",
        "citations": [
            {
                "exhibit_id": "cmph-modulus-autopsy",
                "label": "Code Exhibit · CMPH 2.0 Modulus Bug Autopsy",
            },
            {
                "paper_id": "bmz05",
                "page": 2,
                "label": "BMZ 2005 (p. 2 · Cyclic 1.15N 2-Graph)",
            },
            {
                "paper_id": "brz06",
                "page": 1,
                "label": "Botelho, Kohayakawa and Ziviani · external memory (p. 1)",
            },
            {
                "paper_id": "bdz07",
                "page": 5,
                "label": "BDZ · Assigning and ranking vertices (p. 5)",
            },
        ],
        "repos": [
            {
                "label": "tpn/cmph-2.0 (2018 Patch Mirror)",
                "url": "https://github.com/tpn/cmph-2.0",
            },
            {
                "label": "tpn/cmph (Upstream Git Mirror)",
                "url": "https://github.com/tpn/cmph",
            },
            {"label": "CMPH SourceForge", "url": "https://cmph.sourceforge.net/"},
        ],
        "builds_upon": ["fch90", "chm92", "mwhc96", "jenkins97"],
        "perfecthash_links": [
            {
                "label": "Why CMPH Birth-Sparked PerfectHash",
                "href": "#foundation-fastrange-vs-modulus",
                "jump_view": "foundations",
                "target_id": "fastrange-vs-modulus",
            },
        ],
        "summary_html": (
            f"<p>Botelho, Ziviani, and collaborators advanced non-order-preserving"
            f" graph MPHFs: <code>BMZ</code> "
            f"pushed 2-graphs past <code>2.09N</code> down to <code>1.15N</code> by"
            f" traversing simple cyclic "
            f"2-cores carefully, while <code>BDZ</code> combined <code>1.23N</code>"
            f" 3-hypergraph peeling with a "
            f"2-bit ternary choice array (<code>g[h0] + g[h1] + g[h2] mod 3</code>)"
            f" plus a compact prefix-popcount "
            f"<code>rank</code> table to hit ~2.6 {tip('bpk', 'bits/key')}. They"
            " packaged <code>CHM</code>, "
            f"<code>BMZ</code>, <code>BRZ</code>, <code>BDZ</code>, <code>FCH</code>,"
            f" and later <code>CHD</code> "
            f"into <strong>CMPH</strong>, for years the best-known C MPHF library.</p>"
            f"<p><strong>Why CMPH disappointed in practice:</strong> Inspecting"
            f" <code>cmph-2.0</code> in May 2018 ("
            + exh(
                "cmph-modulus-autopsy",
                "open forensic code exhibit",
                "Code Exhibit · CMPH 2.0 Modulus Autopsy",
            )
            + ") revealed hard-coded 20-iteration "
            "abandonment caps, heap/pointer churn, byte-at-a-time Jenkins hashing, and"
            " a glaring arithmetic bug "
            "in <code>chm_traverse()</code> where <code>g[neighbor] = edge_id -"
            " g[v]</code> omitted <code>mod m</code> "
            "(wrapping across <code>2^32</code> even as the next line's"
            " <code>DEBUGP</code> printed "
            '<code>"(%u - %u mod %u)"</code>) while <code>chm_search_packed()</code>'
            " burned <strong>three "
            "hardware <code>div</code> instructions</strong> per lookup.</p>"
        ),
        "perf": {
            "contract_label": (
                "100K u32 Keys (CMPH 2.0.2 Packed Search vs. PerfectHash)"
            ),
            "claimed_html": (
                "BDZ reported ~2.6-3.3 bits/key and microsecond string queries on a"
                " 2007 Athlon 64 2.2 GHz."
            ),
            "rerun_html": (
                "<strong>CMPH 2.0.2 (Zen 4 / Xeon 8570 / Cortex-X925):</strong>"
                " <code>CHM</code> <code>16.34 / 15.12 / 9.70 ns</code> (<code>72.7"
                " cyc</code> Zen 4); <code>BMZ</code> <code>13.34 / 12.79 / 8.23"
                " ns</code>; <code>CHD</code> <code>69.35 / 84.35 / 64.01 ns</code>."
            ),
            "perfecthash_html": (
                "<strong>PerfectHash:</strong> <code>Chm01</code> (C2) hits <code>0.99"
                " / 0.99 / 0.87 ns</code> (<strong>11.1x-16.5x faster</strong> than"
                " CMPH CHM); <code>CompactPilot</code> (C1, 2.55 bpk) hits <code>1.56 /"
                " 2.19 / 2.57 ns</code> (<strong>25x-44x faster</strong> than CMPH"
                " CHD)."
            ),
        },
    },
    {
        "id": "spatial06",
        "era": "era2",
        "year": 2006,
        "short_label": "Perfect Spatial Hashing",
        "title": "Perfect Spatial Hashing",
        "authors": "Sylvain Lefebvre, Hugues Hoppe",
        "venue": "ACM SIGGRAPH / Transactions on Graphics 25(3), 2006",
        "topic": "gpu",
        "topic_label": "GPU Hash Tables & MPHFs",
        "contract": "c2_id",
        "contract_label": "3D Spatial GPU Offset Lookup",
        "paper_id": "spatial06",
        "citations": [
            {
                "paper_id": "spatial06",
                "page": 2,
                "label": "p. 2 · 3D Offset Grid H0 + Phi",
            },
        ],
        "repos": [],
        "builds_upon": ["fch90", "pagh99"],
        "perfecthash_links": [
            {
                "label": "HPC & 3D Spatial Playbook",
                "href": "../examples/hpc-systems/",
            },
        ],
        "summary_html": (
            "<p>Pioneered branchless 2-texture GPU shader lookups for sparse 2D/3D"
            " surface and voxel grids: a small 3D offset table <code>&Phi;(p mod"
            " m1)</code> displaces integer coordinates into a compact hash grid"
            " <code>H[p + &Phi;]</code>, exploiting spatial coherence across adjacent"
            " pixel/voxel threads.</p>"
        ),
    },
    {
        "id": "rank9_poppy",
        "era": "era2",
        "year": 2008,
        "year_display": "2008 / 2013",
        "short_label": "rank9 & POPPY Bitvectors",
        "title": (
            "Interleaved Rank/Select Bitvectors: Broadword rank9 & Cache-Centric POPPY"
        ),
        "authors": (
            "Sebastiano Vigna (2008); Dong Zhou, David G. Andersen, Michael Kaminsky"
            " (2013)"
        ),
        "venue": "WEA 2008 (LNCS 5038) & SEA 2013 (LNCS 7933)",
        "topic": "retrieval",
        "topic_label": "Static Retrieval & AMQ Filters",
        "contract": "c1_slot",
        "contract_label": "Bitvector Rank -> Dense [0, N)",
        "paper_id": "rank9_08",
        "citations": [
            {
                "paper_id": "rank9_08",
                "page": 3,
                "label": "Vigna 2008 (p. 3 · §3 Two-Word Interleaved rank9)",
            },
            {
                "paper_id": "rank9_08",
                "page": 9,
                "label": "Vigna 2008 (p. 9 · §6 64-Bit Elias-Fano Sequences)",
            },
            {
                "paper_id": "poppy13",
                "page": 3,
                "label": "Zhou et al. 2013 (p. 3 · Table 1 Basic Block Survey)",
            },
            {
                "paper_id": "poppy13",
                "page": 8,
                "label": "Zhou et al. 2013 (p. 8 · §3.1 L0 + Interleaved L1/L2 Rank)",
            },
            {
                "paper_id": "poppy13",
                "page": 10,
                "label": "Zhou et al. 2013 (p. 10 · §3.2 cs-poppy +0.39% Select)",
            },
        ],
        "repos": [
            {
                "label": "vigna/Sux4J (Rank9 & Select9)",
                "url": "https://github.com/vigna/Sux4J",
            },
            {
                "label": "vigna/sux-rs (Rank9)",
                "url": "https://github.com/vigna/sux-rs",
            },
            {
                "label": "efficient/rankselect (POPPY)",
                "url": "https://github.com/efficient/rankselect",
            },
        ],
        "builds_upon": [],
        "summary_html": (
            f"<p>{tip('rank-select', 'Rank and select bitvectors')} turn a sparse"
            " 1-bit presence bitmap into a dense <code>[0, N)</code> array index for"
            " every set bit in <code>O(1)</code> time without allocating 32-bit"
            f" offsets for empty slots. In {pdf('rank9_08', 3, 'WEA 2008')}, Vigna"
            " replaced 32-bit lookup tables with 64-bit"
            f" {tip('broadword-swar', 'broadword')} sideways addition and paired"
            " every eight 64-bit bitmap words with two"
            " interleaved count words (a 64-bit base count followed by seven packed"
            " 9-bit sub-block offsets, <code>+25%</code> space ="
            " <code>1.25 bits/slot</code>), alongside <code>select9</code> and"
            f" 64-bit {tip('elias-fano', 'Elias-Fano')} monotone arrays reused by"
            " <code>BBPV</code> monotone MPHFs and <code>RecSplit</code>. In"
            f" {pdf('poppy13', 8, 'SEA 2013')}, Zhou, Andersen and Kaminsky aligned"
            " 512-bit basic blocks to 64-byte cache lines and combined a"
            " cache-resident 64-bit <code>L0</code> count (per <code>2^32</code>"
            " bits) with an interleaved 32-bit <code>L1</code> relative cumulative"
            " count (per 2,048 bits) and three 10-bit noncumulative <code>L2</code>"
            " block counts plus hardware <code>POPCNT</code>, cutting rank overhead"
            " to <code>3.2%</code> (<code>1.032 bits/slot</code>) with only"
            f" {pdf('poppy13', 10, '0.39% additional select space')} in"
            " <code>cs-poppy</code>.</p>"
            "<p><strong>Where rank bitmaps shine and where they hit a wall:</strong>"
            " Key density sets the crossover. Over an <code>O(N)</code> non-minimal"
            " perfect-hash occupancy bitmap (as in <code>BDZ</code> or"
            " <code>BBHash</code>), ranking occupied slots down to"
            " <code>[0, N)</code> costs <code>O(N)</code> bits. Over a large raw"
            " integer key domain with <code>p</code> varying bit positions,"
            " <code>POPPY</code> and <code>rank9</code> use <code>1.032 to"
            " 1.25 bits</code> per <code>2^p</code> universe slot (<code>~25x to"
            " 31x</code> smaller than a 32-bit direct lookup array when"
            " <code>2^p</code> is small or dense). Sparse keys break that universe"
            " scaling: covering all <code>2^32</code> 32-bit integers takes ~528 to"
            " 640 MiB even for <code>N = 10,000</code> keys, whereas single-shard"
            " <code>CompactPilot</code> uses <code>3.11 KiB</code>.</p>"
        ),
        "code_sample": {
            "title": (
                "Vigna rank9 Branchless Two-Level Rank Evaluation (WEA 2008, p. 4)"
            ),
            "lang_badge": (
                "C11 · 512-bit basic block + 2 interleaved count words (+25% space)"
            ),
            "code": (
                "static inline uint64_t rank9_query( /* 0 <= pos < num_bits */\n"
                "    const uint64_t *bits,\n"
                "    const uint64_t *counts,\n"
                "    uint64_t pos)\n"
                "{\n"
                "    const uint64_t word = pos >> 6;\n"
                "    const uint64_t block = (word >> 3) << 1;\n"
                "    const uint64_t t = (word & 7ULL) - 1ULL;\n"
                "    const uint64_t shift = (t + ((t >> 60) & 8ULL)) * 9ULL;\n"
                "    const uint64_t mask = (1ULL << (pos & 63ULL)) - 1ULL;\n"
                "    return counts[block]\n"
                "         + ((counts[block + 1] >> shift) & 0x1FFULL)\n"
                "         + (uint64_t)__builtin_popcountll(bits[word] & mask);\n"
                "}"
            ),
        },
    },
    {
        "id": "chd09",
        "era": "era2",
        "year": 2009,
        "short_label": "CHD (Hash, Displace, Compress)",
        "title": "Hash, Displace, and Compress (CHD)",
        "authors": "Djamal Belazzougui, Fabiano C. Botelho, Martin Dietzfelbinger",
        "venue": "ESA 2009 (LNCS 5757)",
        "topic": "buckets",
        "topic_label": "Bucket-Pilot & Cuckoo MPHFs",
        "contract": "c1_slot",
        "contract_label": "Minimal Slot [0, N)",
        "paper_id": "chd09",
        "citations": [
            {
                "paper_id": "chd09",
                "page": 4,
                "label": "p. 4 · 2D Displacement Pair (d0, d1)",
            },
            {
                "paper_id": "chd09",
                "page": 9,
                "label": "p. 9 · Entropy-Compressed Seeds (~2.0 bpk)",
            },
        ],
        "repos": [
            {
                "label": "tpn/cmph-2.0 chd_ph.c",
                "url": (
                    "https://github.com/tpn/cmph-2.0/blob/7dfd3871fd011097008558e664e46091c32edc36/src/chd_ph.c"
                ),
            },
        ],
        "builds_upon": ["fch90", "pagh99", "cmph_bmz05"],
        "summary_html": (
            "<p>Pushed bucket-displacement MPHFs down to <strong>~2.0 bits/key</strong>"
            " by hashing keys into small uniform buckets (average size <code>&lambda; ="
            " 4..6</code>), searching over pairs <code>(h1 + d0 * h2 + d1) mod M</code>"
            " sorted from heaviest bucket to lightest, and compressing the small"
            " winning displacement indices with variable-length"
            " coding.</p><p><strong>The catch:</strong> Unpacking variable-length"
            " compressed seeds plus multiple modulus divisions makes CHD queries"
            " expensive (~64 to 85 ns/key on modern CPUs, over 300 clock cycles).</p>"
        ),
    },
    {
        "id": "nbperf09",
        "era": "era2",
        "year": 2009,
        "year_display": "2009 / 2021",
        "short_label": "NetBSD nbperf (v1 -> v2 XOR)",
        "title": (
            "NetBSD nbperf(1): Compile-Time C Generator & The 2021 XOR-Edge Rewrite"
        ),
        "authors": "Joerg Sonnenberger",
        "venue": (
            "NetBSD Base System usr.bin/nbperf (Aug 2009; v2 XOR Peeling Jan 2021)"
        ),
        "topic": "codegen",
        "topic_label": "Dynamic Codegen & Micro-JIT",
        "contract": "c2_id",
        "contract_label": "Offline C Codegen (CHM & BDZ)",
        "primary_exhibit_id": "nbperf-xor-and-int32-autopsy",
        "citations": [
            {
                "exhibit_id": "nbperf-xor-and-int32-autopsy",
                "label": "Code Exhibit · nbperf XOR Trick & int32_t Bug",
            },
        ],
        "repos": [
            {
                "label": "tpn/nbperf (v1 & v2 Snapshots)",
                "url": "https://github.com/tpn/nbperf",
            },
            {
                "label": "rurban/nbperf (Integer Fork)",
                "url": "https://github.com/rurban/nbperf",
            },
        ],
        "builds_upon": ["chm92", "mwhc96", "jenkins97", "cmph_bmz05"],
        "perfecthash_links": [
            {
                "label": "GraphImpl2 & GraphImpl3 Lineage",
                "href": "#foundation-xor-peeling-mystery",
                "jump_view": "foundations",
                "target_id": "xor-peeling-mystery",
            },
        ],
        "summary_html": (
            "<p>Written for NetBSD to replace fragile <code>gperf</code> backtracking"
            " with reliable linear-time "
            "<code>chm</code>, <code>chm3</code>, and <code>bdz</code> C source"
            " emission. Its clean non-recursive "
            "assignment loop in <code>v1/nbperf-chm.c</code> inspired PerfectHash"
            " <code>GraphImpl2</code> (2020). "
            "In January 2021 (<code>graph2.c</code> rev 1.5), Sonnenberger replaced"
            " <code>v1</code>'s linked-list "
            f"edge chains with {tip('xor-trick', 'v->edges ^= edge')} degree-1 peeling,"
            " directly inspiring "
            "PerfectHash <code>GraphImpl3</code>.</p>"
            "<p><strong>Two important caveats:</strong> Upstream <code>nbperf</code>"
            " hashes via byte-oriented "
            "<code>mi_vector_hash</code> plus <code>% V</code> modulus, and the"
            " standalone integer fork "
            "(<code>rurban/nbperf -Ip</code>) emits a signed <code>int32_t</code>"
            " helper that sign-extends high-bit "
            "32-bit keys and returns wrong slots on 40.5% of uniform"
            " <code>uint32_t</code> inputs until patched ("
            + exh(
                "nbperf-xor-and-int32-autopsy",
                "see witness proof",
                "Code Exhibit · nbperf XOR Trick & int32_t Bug",
            )
            + ").</p>"
        ),
        "perf": {
            "contract_label": (
                "C2 Caller-Prescribed ID (100K u32 keys, patched uint32_t helper)"
            ),
            "claimed_html": (
                "Generates standalone static C lookup functions for OS toolchain & libc"
                " keyword tables."
            ),
            "rerun_html": (
                "<strong>Patched nbperf CHM (67.20 bpk):</strong> Batch <code>3.13"
                " ns</code> (<code>14.0 cyc</code>) Zen 4 · <code>2.57 ns</code> Xeon"
                " 8570 · <code>1.92 ns</code> Cortex-X925; chain <code>11.67-20.23"
                " ns</code>."
            ),
            "perfecthash_html": (
                "<strong>PerfectHash Chm01 (67.21 bpk):</strong> Batch <code>0.99"
                " ns</code> Zen 4 · <code>0.99 ns</code> Xeon 8570 · <code>0.87"
                " ns</code> Cortex-X925 (<strong>2.2x-3.1x faster</strong>, plus"
                " 6.5x-7.5x faster table generation)."
            ),
        },
    },
    {
        "id": "mmph14",
        "era": "era2",
        "year": 2009,
        "short_label": "Monotone MPHFs (BBPV)",
        "title": (
            "Monotone Minimal Perfect Hashing: Searching a Sorted Table with O(1)"
            " Accesses"
        ),
        "authors": "Djamal Belazzougui, Paolo Boldi, Rasmus Pagh, Sebastiano Vigna",
        "venue": "ACM\u2013SIAM SODA 2009",
        "topic": "splitting",
        "topic_label": "RecSplit, Learned & Sub-2-Bit",
        "contract": "c2_rank",
        "contract_label": "Monotone Sorted Rank",
        "paper_id": "mmph14",
        "citations": [
            {
                "paper_id": "mmph14",
                "page": 3,
                "label": "Bucketing with longest common prefixes (p. 3)",
            },
        ],
        "repos": [
            {
                "label": "vigna/Sux4J (LcpMonotone...)",
                "url": "https://github.com/vigna/Sux4J",
            },
            {"label": "vigna/sux-rs", "url": "https://github.com/vigna/sux-rs"},
        ],
        "builds_upon": ["mwhc96", "rank9_poppy"],
        "summary_html": (
            f"<p>A {tip('mmphf', 'monotone minimal perfect hash')} returns each key's"
            " position in sorted order. Belazzougui and colleagues group consecutive"
            " keys into buckets and use each bucket's longest common prefix to"
            " identify it. Combining the bucket number with the key's offset gives its"
            " global rank. A nonmember can still produce an arbitrary answer.</p>"
        ),
    },
    {
        "id": "murmur3_10",
        "era": "era3",
        "year": 2010,
        "year_display": "2010 - 2011",
        "short_label": "MurmurHash3 & Stafford Mix13",
        "title": "MurmurHash3 (fmix32 / fmix64) & Stafford Mix13 Avalanche Finalizers",
        "authors": "Austin Appleby (SMHasher, 2010); David Stafford (2011)",
        "venue": "SMHasher Open-Source Suite (2010) & Stafford Mix13 Study (2011)",
        "topic": "mixers",
        "topic_label": "Hash Functions & Range Reduction",
        "contract": "c0_hash",
        "contract_label": "Hash Primitive",
        "primary_exhibit_id": "hash-primitives-evolution",
        "citations": [
            {
                "exhibit_id": "hash-primitives-evolution",
                "label": "Code Exhibit · fmix32 / Mix13 Source",
            },
            {
                "paper_id": "splitmix14",
                "page": 6,
                "label": "SplitMix14 (p. 6 · MurmurHash3 Analysis)",
            },
        ],
        "repos": [
            {
                "label": "aappleby/smhasher",
                "url": "https://github.com/aappleby/smhasher",
            },
        ],
        "builds_upon": ["multiplyshift97", "marsaglia03"],
        "perfecthash_links": [
            {
                "label": "MultiplyXorShiftMultiplyRX & CompactPilot Mixer",
                "href": "#foundation-hash-primitives",
                "jump_view": "foundations",
                "target_id": "hash-primitives",
            },
        ],
        "summary_html": (
            "<p>Appleby's <code>SMHasher</code> test suite and"
            " <code>MurmurHash3</code> transformed practical non-cryptographic hashing"
            " by proving that alternating right"
            f" {tip('cross-ring-mixing', 'xorshifts with odd integer multiplications')}"
            " (<code>h ^= h &gt;&gt; 16; h *= 0x85ebca6b; ...</code>) achieves"
            f" near-ideal bit {tip('avalanche', 'avalanche')} in a fraction of Jenkins'"
            " instruction count. David Stafford (2011) ran an evolutionary search over"
            " 64-bit shift/multiplier constants to produce <code>Mix13</code>, later"
            " standardized inside <code>SplitMix64</code>.</p><p>Notice that"
            " <code>fmix32</code> uses <em>fixed</em> unseeded constants: it scrambles"
            " a single set well, whereas an acyclic 2-graph solver needs a large space"
            " of <em>independent seeded</em> functions, leading directly to"
            " PerfectHash's seeded <code>XorShiftMultiplyRX</code> and"
            " <code>MultiplyXorShiftMultiplyRX</code>.</p>"
        ),
        "code_sample": {
            "title": (
                "MurmurHash3 fmix32 (bijective 32-bit multiply-xorshift finalizer)"
            ),
            "lang_badge": "C11 · 2 multiplies + 3 right-xorshifts (5 scalar ALU ops)",
            "code": (
                "static inline uint32_t fmix32(uint32_t h)\n"
                "{\n"
                "    h ^= h >> 16; h *= 0x85ebca6bu;\n"
                "    h ^= h >> 13; h *= 0xc2b2ae35u;\n"
                "    return h ^ (h >> 16);\n"
                "}"
            ),
        },
    },
    {
        "id": "iblt11",
        "era": "era3",
        "year": 2011,
        "short_label": "Invertible Bloom Lookup Tables",
        "title": "Invertible Bloom Lookup Tables (IBLT)",
        "authors": "Michael T. Goodrich, Michael Mitzenmacher",
        "venue": "49th Allerton Conference / arXiv:1101.2245, 2011",
        "topic": "peeling",
        "topic_label": "Hypergraph Peeling & Linear Systems",
        "contract": "c3_checked",
        "contract_label": "Peelable Set-Difference Sketch",
        "paper_id": "iblt11",
        "citations": [
            {"paper_id": "iblt11", "page": 7, "label": "Cell counts and sums (p. 7)"},
            {
                "paper_id": "iblt11",
                "page": 9,
                "label": "Listing and peeling singletons (p. 9)",
            },
            {
                "paper_id": "eg07",
                "page": 8,
                "label": "Eppstein and Goodrich · Newton's identities (p. 8)",
            },
        ],
        "repos": [],
        "builds_upon": ["bloom70", "mwhc96", "bloomier04"],
        "summary_html": (
            "<p>Goodrich and Mitzenmacher store a count, a key sum and a value sum in"
            " each cell. In the basic table, a singleton reveals one key-value pair."
            " Removing that pair from the other cells can expose more singletons."
            " Listing stops when the table empties or the process"
            " stalls.</p><p>Eppstein and Goodrich earlier showed how power sums"
            " recover a small set of outstanding IDs. TwoEq64 uses this idea locally"
            " to identify the two remaining edges at a bucket.</p>"
        ),
    },
    {
        "id": "philox11",
        "era": "era3",
        "year": 2011,
        "short_label": "Philox Counter-Based PRNG",
        "title": "Parallel Random Numbers: As Easy as 1, 2, 3 (Philox)",
        "authors": "John K. Salmon, Mark A. Moraes, Ron O. Dror, David E. Shaw",
        "venue": "ACM/IEEE Supercomputing (SC 2011)",
        "topic": "mixers",
        "topic_label": "Hash Functions & Range Reduction",
        "contract": "c0_hash",
        "contract_label": "Parallel GPU Seed PRNG",
        "paper_id": "philox11",
        "citations": [
            {
                "paper_id": "philox11",
                "page": 5,
                "label": "p. 5 · Counter-Based Bijection Model",
            },
            {
                "paper_id": "philox11",
                "page": 7,
                "label": "p. 7 · Philox mulhi/mullo Feistel Round",
            },
        ],
        "repos": [],
        "builds_upon": [],
        "perfecthash_links": [
            {
                "label": "Chm02 2D Cooperative GPU Seed Screening",
                "href": "#novel-gpu-chm02-peeling",
                "jump_view": "novel",
                "target_id": "gpu-chm02-peeling",
            },
        ],
        "summary_html": (
            "<p>Eliminated mutable PRNG state synchronization across thousands of GPU"
            " threads by applying a 10-round"
            f" {tip('feistel-ctr', 'wide-multiply Feistel network')} directly to"
            " stateless integer counters <code>(candidate_id, stream_id)</code>."
            " PerfectHash <code>Chm02</code> uses deterministic"
            " <code>Philox4x32-10</code> counters so multi-CTA and multi-GPU workers"
            " screen millions of candidate seed tuples in parallel with reproducible"
            " lowest-attempt ordering.</p>"
        ),
    },
    {
        "id": "siphash12",
        "era": "era3",
        "year": 2012,
        "short_label": "SipHash Short-Input PRF",
        "title": "SipHash: A Fast Short-Input PRF",
        "authors": "Jean-Philippe Aumasson, Daniel J. Bernstein",
        "venue": "INDOCRYPT 2012",
        "topic": "mixers",
        "topic_label": "Hash Functions & Range Reduction",
        "contract": "c0_hash",
        "contract_label": "Cryptographic Keyed PRF",
        "paper_id": "siphash12",
        "citations": [
            {
                "paper_id": "siphash12",
                "page": 2,
                "label": "p. 2 · Hash-Flooding DoS Motivation",
            },
            {
                "paper_id": "siphash12",
                "page": 4,
                "label": "p. 4 · SipHash-2-4 ARX Specification",
            },
        ],
        "repos": [
            {"label": "veorq/SipHash", "url": "https://github.com/veorq/SipHash"},
        ],
        "builds_upon": ["jenkins97"],
        "summary_html": (
            "<p>After 2011 hash-flooding advisories showed attackers could stall web"
            " servers by feeding thousands of precomputed MurmurHash/CityHash"
            " collisions into dynamic hash tables, Aumasson and Bernstein designed"
            f" <code>SipHash-2-4</code>: a 128-bit keyed {tip('arx', '64-bit ARX')}"
            f" {tip('prf', 'pseudorandom function')} adopted as the default hash in"
            " Rust, Python, Ruby, and Linux.</p><p><strong>Why static perfect hashing"
            " does not need SipHash on lookup:</strong> Hash flooding attacks exploit"
            " <em>fixed</em> or guessable seeds in mutable tables accepting untrusted"
            " inserts. A static perfect hash sees the full key set first and proves"
            " zero collisions across all members before serving a single query, saving"
            " ~25 cycles per lookup over <code>SipHash-2-4</code>.</p>"
        ),
    },
    {
        "id": "city_xxh_wy",
        "era": "era3",
        "year": 2012,
        "year_display": "2011 - 2023",
        "short_label": "CityHash, XXH3, wyhash & GxHash",
        "title": (
            "High-Throughput Wide-Word & AES String Hashes (CityHash, Strongly"
            " Universal Strings, XXH3, wyhash, GxHash)"
        ),
        "authors": (
            "Geoff Pike & Jyrki Alakuijala (2011); Yann Collet (2012/2019); Daniel"
            " Lemire & Owen Kaser (2014); Wang Yi (2019); O. Beaumont (2023)"
        ),
        "venue": (
            "Google CityHash (2011-2012), Lemire & Kaser Comp. J. (2014), xxHash/XXH3,"
            " wyhash & GxHash"
        ),
        "topic": "mixers",
        "topic_label": "Hash Functions & Range Reduction",
        "contract": "c0_hash",
        "contract_label": "64-Bit Bulk & MPHF Front-End Hashes",
        "paper_id": "stringhash14",
        "citations": [
            {
                "paper_id": "cityhash12",
                "page": 1,
                "label": "CityHash Slides 2012 (p. 1)",
            },
            {
                "paper_id": "stringhash14",
                "page": 3,
                "label": "Lemire & Kaser 2014 (p. 3 · Multilinear String Hash)",
            },
            {
                "exhibit_id": "hash-primitives-evolution",
                "label": "Code Exhibit · FxHash / wyhash / GxHash",
            },
            {
                "paper_id": "bos11",
                "page": 8,
                "label": "Bos et al. · block hashing throughput (p. 8)",
            },
            {
                "paper_id": "gueron10",
                "page": 40,
                "label": "Intel · AES round instructions (p. 40)",
            },
            {
                "paper_id": "ahle20",
                "page": 4,
                "label": "Ahle et al. · Mersenne reduction (p. 4)",
            },
        ],
        "repos": [
            {
                "label": "Cyan4973/xxHash (XXH3)",
                "url": "https://github.com/Cyan4973/xxHash",
            },
            {
                "label": "wangyi-fudan/wyhash",
                "url": "https://github.com/wangyi-fudan/wyhash",
            },
            {"label": "ogxd/gxhash", "url": "https://github.com/ogxd/gxhash"},
        ],
        "builds_upon": ["multiplyshift97", "murmur3_10"],
        "summary_html": (
            "<p>String hashes can process many bytes at once. <code>wyhash</code>"
            " folds a wide product, <code>XXH3</code> accumulates stripes with SIMD,"
            " and <code>GxHash</code> uses hardware AES rounds. Their throughput on a"
            " stream of blocks and the latency of a dependent table probe measure"
            " different work.</p><p>PerfectHash can extract selected bytes from a"
            " string or mix bounded 16-byte slices using two AES rounds. For"
            " <code>CompactPilot</code> the optional AES path can mix a 128-bit key"
            " directly.</p>"
        ),
    },
    {
        "id": "peeling14",
        "era": "era3",
        "year": 2013,
        "year_display": "2013 / 2014",
        "short_label": "Cache-Oblivious XOR Peeling",
        "title": "Cache-Oblivious Peeling of Random Hypergraphs ('The XOR Trick')",
        "authors": (
            "Djamal Belazzougui, Paolo Boldi, Giuseppe Ottaviano, Rossano Venturini,"
            " Sebastiano Vigna"
        ),
        "venue": (
            "arXiv:1312.0526 (Dec 2013) & IEEE Data Compression Conference (DCC 2014)"
        ),
        "topic": "peeling",
        "topic_label": "Hypergraph Peeling & Linear Systems",
        "contract": "c1_slot",
        "contract_label": "Hypergraph Solver Representation",
        "paper_id": "peeling14",
        "citations": [
            {
                "paper_id": "peeling14",
                "page": 4,
                "label": "p. 4 · §4.1 Packed Incidence List ('The XOR Trick')",
            },
            {
                "paper_id": "peeling14",
                "page": 7,
                "label": "p. 7 · Standard+XOR Speed & Space",
            },
            {
                "paper_id": "parpeel14",
                "page": 1,
                "label": "Parallel Peeling 2014 (p. 1)",
            },
            {
                "exhibit_id": "nbperf-xor-and-int32-autopsy",
                "label": "Code Exhibit · nbperf & GraphImpl3 XOR Peeling",
            },
            {
                "paper_id": "dw19",
                "page": 1,
                "label": (
                    "Dietzfelbinger and Walzer · dense peelable hypergraphs (p. 1)"
                ),
            },
            {
                "paper_id": "singh22",
                "page": 6,
                "label": "Singh and Uçar · parallel hypergraph construction (p. 6)",
            },
        ],
        "repos": [
            {"label": "vigna/Sux4J", "url": "https://github.com/vigna/Sux4J"},
        ],
        "builds_upon": ["mwhc96", "cmph_bmz05", "iblt11"],
        "perfecthash_links": [
            {
                "label": "XOR Peeling Detective Story & GraphImpl3",
                "href": "#foundation-xor-peeling-mystery",
                "jump_view": "foundations",
                "target_id": "xor-peeling-mystery",
            },
        ],
        "summary_html": (
            f"<p>In {pdf('peeling14', 4, 'Section 4.1')}, Belazzougui and colleagues"
            " replace each incidence list with a degree and XORs of the other"
            " endpoints. Once the degree falls to one, the XORs identify the remaining"
            " edge. Their <code>Standard+XOR</code> implementation used about 26.76"
            " bytes/key compared with 34.62 bytes/key for CMPH and ran up to three"
            " times as fast.</p><p>NetBSD <code>nbperf</code> uses the"
            f" {tip('xor-trick', 'XOR trick')} with edge IDs. PerfectHash"
            " <code>GraphImpl3</code> can pack the degree and an XOR of 24-bit edge"
            " IDs into a single word.</p>"
        ),
    },
    {
        "id": "splitmix14",
        "era": "era3",
        "year": 2014,
        "short_label": "SplitMix64",
        "title": "Fast Splittable Pseudorandom Number Generators (SplitMix64)",
        "authors": "Guy L. Steele Jr., Doug Lea, Christine H. Flood",
        "venue": "ACM SIGPLAN OOPSLA 2014",
        "topic": "mixers",
        "topic_label": "Hash Functions & Range Reduction",
        "contract": "c0_hash",
        "contract_label": "64-Bit Bijective Mixer",
        "paper_id": "splitmix14",
        "citations": [
            {
                "paper_id": "splitmix14",
                "page": 12,
                "label": "p. 12 · Stafford Mix13 Selection",
            },
            {
                "paper_id": "splitmix14",
                "page": 13,
                "label": "p. 13 · 0xbf58476d1ce4e5b9 Constants",
            },
        ],
        "repos": [],
        "builds_upon": ["marsaglia03", "murmur3_10"],
        "perfecthash_links": [
            {
                "label": "CompactPilot 64-Bit Key & Pilot Mixer",
                "href": "#foundation-bucket-pilot-cuckoo",
                "jump_view": "foundations",
                "target_id": "bucket-pilot-cuckoo",
            },
        ],
        "summary_html": (
            f"<p>Paired an odd 64-bit {tip('weyl-sequence', 'Weyl increment')} with"
            " Stafford's two-multiply, three-xorshift <code>Mix13</code>"
            f" {tip('bijection', 'bijection')} (9 straight-line integer ops, zero"
            " branches, passes BigCrush). Because <code>SplitMix64</code>'s finalizer"
            " is a fast lossless 64-bit permutation with rock-solid high- and low-bit"
            " avalanche across structured inputs, it became the workhorse 64-bit"
            " integer mixer in PerfectHash <code>CompactPilot</code>"
            " (<code>PilotMphf</code> and <code>PilotMphfCuda</code>) as well as"
            " <code>RecSplit</code> and <code>Xor/Binary Fuse8</code> filters.</p>"
        ),
        "code_sample": {
            "title": "SplitMix64 Finalizer (Stafford Mix13, bijective on uint64_t)",
            "lang_badge": (
                "C11 · 0.451 ns (~2.0 cyc) batched on Zen 4 / 0.542 ns on Cortex-X925"
            ),
            "code": (
                "static inline uint64_t splitmix64_stateless(uint64_t x)\n"
                "{\n"
                "    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;\n"
                "    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;\n"
                "    return x ^ (x >> 31);\n"
                "}"
            ),
        },
    },
    {
        "id": "cuckoofilter14",
        "era": "era3",
        "year": 2014,
        "year_display": "2014 - 2016",
        "short_label": "Cuckoo Filters & Horton Tables",
        "title": (
            "Cuckoo Filter: Practically Better Than Bloom (& Horton Remapped Bucketed"
            " Tables)"
        ),
        "authors": (
            "Bin Fan, Dave G. Andersen, Michael Kaminsky, Michael D. Mitzenmacher"
            " (2014); Alex D. Breslow et al. (2016)"
        ),
        "venue": "ACM CoNEXT 2014 & USENIX ATC 2016 (Horton Tables)",
        "topic": "buckets",
        "topic_label": "Bucket-Pilot & Cuckoo MPHFs",
        "contract": "c3_filter",
        "contract_label": "Bucketed Cuckoo & Remap Entries",
        "paper_id": "cuckoofilter14",
        "citations": [
            {
                "paper_id": "cuckoofilter14",
                "page": 3,
                "label": "Cuckoo Filter (p. 3 · Partial-Key XOR)",
            },
            {
                "paper_id": "horton16",
                "page": 3,
                "label": "Horton Tables 2016 (p. 3 · Remap Entries)",
            },
        ],
        "repos": [
            {
                "label": "efficient/cuckoofilter",
                "url": "https://github.com/efficient/cuckoofilter",
            },
        ],
        "builds_upon": ["bloom70", "cuckoo01"],
        "summary_html": (
            "<p>Showed that 4-slot cache-line cuckoo buckets reach ~95% occupancy with"
            " dynamic deletes (via <code>h2 = h1 ^ hash(fingerprint)</code>), while"
            " Breslow et al.'s <code>Horton Tables</code> (2016) packed static GPU/CPU"
            " bucketed hash tables to ~95%+ load by steering overflow items via tiny"
            " in-bucket remap vectors.</p>"
        ),
    },
    {
        "id": "thorup15",
        "era": "era3",
        "year": 2015,
        "year_display": "2015 - 2016",
        "short_label": "Thorup Survey & Lemire CLHash",
        "title": "High Speed Hashing for Integers and Strings (& Carry-Less CLHash)",
        "authors": "Mikkel Thorup (2015); Daniel Lemire, Owen Kaser (2016)",
        "venue": "arXiv:1504.06804 (2015) & arXiv:1503.03465 (CLHash, 2016)",
        "topic": "mixers",
        "topic_label": "Hash Functions & Range Reduction",
        "contract": "c0_hash",
        "contract_label": "Universal & Carry-Less Hashes",
        "paper_id": "thorup15",
        "citations": [
            {
                "paper_id": "thorup15",
                "page": 6,
                "label": "Thorup (p. 6 · Multiply-Shift Proofs)",
            },
            {
                "paper_id": "thorup15",
                "page": 21,
                "label": "Thorup (p. 21 · Simple/Twisted Tabulation)",
            },
            {
                "paper_id": "clhash16",
                "page": 3,
                "label": "CLHash 2016 (p. 3 · PCLMULQDQ)",
            },
        ],
        "repos": [
            {"label": "lemire/clhash", "url": "https://github.com/lemire/clhash"},
        ],
        "builds_upon": ["carter79", "multiplyshift97"],
        "summary_html": (
            "<p>Thorup synthesized two decades of theoretical fast hashing"
            " (prove-strong multiply-add-shift and cache-resident character tabulation"
            " for high-independence bounds), while Lemire and Kaser exploited x86"
            " <code>PCLMULQDQ</code>"
            f" {tip('clmul', 'carry-less polynomial multiplication')} in"
            " <code>CLHash</code> (<code>0.84-1.19 ns</code> batched across Xeon 8570,"
            " Zen 4, and Cortex-X925).</p>"
        ),
    },
    {
        "id": "gov16",
        "era": "era3",
        "year": 2016,
        "short_label": "GOV & Sux4J Lazy Gaussian",
        "title": (
            "Fast Scalable Construction of (Minimal Perfect Hash) Functions (GOV /"
            " Sux4J)"
        ),
        "authors": "Marco Genuzio, Giuseppe Ottaviano, Sebastiano Vigna",
        "venue": "15th International Symposium on Experimental Algorithms (SEA 2016)",
        "topic": "peeling",
        "topic_label": "Hypergraph Peeling & Linear Systems",
        "contract": "c1_slot",
        "contract_label": "Linear-System MPHF & Static Function",
        "paper_id": "gov16",
        "citations": [
            {
                "paper_id": "gov16",
                "page": 4,
                "label": "p. 4 · Broadword SWAR Row Reduction",
            },
            {
                "paper_id": "gov16",
                "page": 5,
                "label": "p. 5 · F_3 System Below 1.23N Peeling",
            },
            {
                "paper_id": "gov16",
                "page": 6,
                "label": "p. 6 · Lazy Gaussian Elimination",
            },
            {
                "exhibit_id": "nbperf-xor-and-int32-autopsy",
                "label": "Code Exhibit · Sux4J F_3 Broadword vs. XOR Peeling",
            },
        ],
        "repos": [
            {"label": "vigna/Sux4J (Java)", "url": "https://github.com/vigna/Sux4J"},
            {
                "label": "vigna/sux-rs (Rust Port)",
                "url": "https://github.com/vigna/sux-rs",
            },
        ],
        "builds_upon": ["mwhc96", "bloomier04", "peeling14"],
        "perfecthash_links": [
            {
                "label": "Why We Chose Peeling + Pilots Over Gaussian Solvers",
                "href": "#foundation-xor-peeling-mystery",
                "jump_view": "foundations",
                "target_id": "xor-peeling-mystery",
            },
        ],
        "summary_html": (
            "<p>Pushing a 3-hypergraph below its <code>1.23N</code>"
            f" {tip('peeling-threshold', 'peeling threshold')} (down to"
            f" <code>~1.10N</code> for ~2.23 {tip('bpk', 'bits/key')}) leaves a cyclic"
            f" 2-core that only {tip('gaussian-elimination', 'Gaussian elimination')}"
            f" over {tip('f3-system', 'F_3')} (or {tip('xorsat', 'F_2')} for static"
            " retrieval) can solve. Genuzio, Ottaviano, and Vigna tamed the"
            " <code>O(N^3)</code> wall by sharding keys into moderate chunks and"
            f" running {tip('broadword-swar', 'broadword bit-parallel')}"
            f" {tip('lazy-gaussian', 'lazy Gaussian elimination')} inside"
            " <code>Sux4J</code>.</p><p><strong>The practical engineering"
            " tradeoff:</strong> While <code>GOV</code> was a major space-and-theory"
            " milestone, its multi-layer Java framework (<code>dsiutils</code> /"
            " <code>Sux4J</code>) prioritized succinct space over low-latency native"
            " queries: each lookup hashes into a shard, evaluates 3 random bitfield"
            " probes, and executes rank popcounts (~110 to 210 ns/key in published"
            " benchmarks, ~50x to 200x slower than L2-resident <code>Chm01</code> or"
            " streamed <code>CompactPilot</code>).</p>"
        ),
        "perf": {
            "contract_label": "C1 Minimal Slot / C2 Static Function",
            "claimed_html": (
                "2.23 bits/key MPHF at ~110-210 ns/query (i7-4770 / i9-9900K), scaling"
                " to billions of keys via sharding."
            ),
            "rerun_html": (
                "<strong>Modern Rust successor <code>sux VFunc</code> (100K C2, 35.39"
                " bpk):</strong> Batch <code>3.58 ns</code> Zen 4 · <code>3.20"
                " ns</code> Xeon 8570 · <code>2.26 ns</code> Cortex-X925."
            ),
            "perfecthash_html": (
                "<strong>PerfectHash:</strong> <code>Chm01</code> (C2) hits"
                " <code>0.87-0.99 ns/key</code>; <code>CompactPilot</code> (C1, 2.55"
                " bpk) hits <code>1.56-2.57 ns/key</code> with zero Gaussian matrix"
                " solve."
            ),
        },
    },
    {
        "id": "bbhash17",
        "era": "era3",
        "year": 2017,
        "short_label": "BBHash Bitvector Cascade",
        "title": (
            "Fast and Scalable Minimal Perfect Hashing for Massive Key Sets (BBHash)"
        ),
        "authors": "Antoine Limasset, Guillaume Rizk, Rayan Chikhi, Pierre Peterlongo",
        "venue": "16th International Symposium on Experimental Algorithms (SEA 2017)",
        "topic": "buckets",
        "topic_label": "Bucket-Pilot & Cuckoo MPHFs",
        "contract": "c1_slot",
        "contract_label": "Minimal Slot [0, N)",
        "paper_id": "bbhash17",
        "citations": [
            {
                "paper_id": "bbhash17",
                "page": 3,
                "label": "p. 3 · Multi-Level Collision Bitvectors",
            },
            {
                "paper_id": "bbhash17",
                "page": 7,
                "label": "p. 7 · Gamma Space/Time Tradeoff",
            },
        ],
        "repos": [
            {"label": "rizkg/BBHash", "url": "https://github.com/rizkg/BBHash"},
        ],
        "builds_upon": ["carter79"],
        "summary_html": (
            "<p>A refreshingly simple parallel C++ MPHF widely adopted in"
            " bioinformatics <code>k</code>-mer tools: hash <code>N</code> keys into a"
            " bitarray of size <code>&gamma; N</code> (for example <code>&gamma; ="
            " 2</code>), keep every bit hit by <em>exactly one</em> key, and"
            " recursively pass colliding keys to level 2, level 3, and so on (~3.7"
            f" {tip('bpk', 'bits/key')}, building via atomic bit flips without graph"
            " peeling).</p><p><strong>The catch:</strong> Colliding keys must walk"
            " multiple dependent bitvector levels plus popcount rank tables at query"
            " time (~65 to 85 ns/key at 100M keys, ~6x to 20x slower than single-level"
            " <code>CompactPilot</code> or <code>PtrHash</code>).</p>"
        ),
    },
    {
        "id": "othello17",
        "era": "era3",
        "year": 2017,
        "year_display": "2017 / 2018",
        "short_label": "Othello Hashing",
        "title": "A Concise Forwarding Information Base and Othello Hashing",
        "authors": "Ye Yu, Djamal Belazzougui, Chen Qian, Qin Zhang",
        "venue": "IEEE ICNP 2017 & IEEE/ACM Transactions on Networking 26(3), 2018",
        "topic": "graphs",
        "topic_label": "2-Graphs & Order-Preserving",
        "contract": "c2_id",
        "contract_label": "Prescribed Value (2-Graph XOR)",
        "paper_id": "othello17",
        "citations": [
            {
                "paper_id": "othello17",
                "page": 3,
                "label": "Concise · bipartite XOR (p. 3)",
            },
            {
                "paper_id": "othello17",
                "page": 10,
                "label": "Concise · forwarding with four threads (p. 10)",
            },
            {
                "paper_id": "othello",
                "page": 1,
                "label": "Othello · preprint of the journal article (p. 1)",
            },
        ],
        "repos": [
            {"label": "sdyy1990/Othello", "url": "https://github.com/sdyy1990/Othello"},
        ],
        "builds_upon": ["chm92", "bloomier04"],
        "perfecthash_links": [
            {
                "label": "Networking, IPv6 & XDP Playbook",
                "href": "../examples/net-hft/",
            },
        ],
        "summary_html": (
            f"<p>Applied {tip('bipartite-graph', 'bipartite')} acyclic 2-graphs to"
            " FIB/SDN packet forwarding, combining the two vertex tables with bitwise"
            " <code>XOR</code> (<code>A[h1(k)] ^ B[h2(k)]</code>) instead of"
            " <code>CHM92</code>'s modular addition.</p><p>In our Zen 4 comparison"
            " with identical banks and seeds, scalar <code>+</code> and"
            " <code>^</code> differed by 0.4% to 2%. At 100K keys, PerfectHash"
            f" {tip('rawdog-jit', 'RawDog SIMD')} took 1.05 ns/key and the runtime"
            " C++ Othello control took 2.04 ns/key. A 50M-key pointer chase took"
            " 120.6 and 142.6 ns/step respectively.</p>"
        ),
    },
    {
        "id": "slabhash18",
        "era": "era3",
        "year": 2018,
        "year_display": "2015 - 2022",
        "short_label": "SlabHash & Learned Hash Studies",
        "title": (
            "Dynamic GPU SlabHash (2018), Stadium Hashing (2015) & Can Learned Models"
            " Replace Hash Functions? (2018/2022)"
        ),
        "authors": (
            "Farzad Khorasani et al. (2015), Saman Ashkiani, Martin Farach-Colton and"
            " John D. Owens (2018), Tim Kraska et al. (2018), Ibrahim Sabek et al."
            " (2022)"
        ),
        "venue": (
            "PACT 2015 (Stadium), IPDPS 2018 (SlabHash), SIGMOD 2018 and PVLDB 2022"
        ),
        "topic": "gpu",
        "topic_label": "GPU Hash Tables & MPHFs",
        "contract": "c3_checked",
        "contract_label": "GPU Dynamic Maps & Learned Baselines",
        "paper_id": "slabhash18",
        "citations": [
            {
                "paper_id": "slabhash18",
                "page": 3,
                "label": "SlabHash 2018 (p. 3 · Warp-Cooperative Slabs)",
            },
            {
                "paper_id": "learned18",
                "page": 1,
                "label": "Kraska 2018 (p. 1 · Learned Indexes)",
            },
            {
                "paper_id": "learned_hash22",
                "page": 1,
                "label": "Sabek 2022 (p. 1 · Learned vs. Classic Hash)",
            },
            {
                "paper_id": "stadium2015",
                "page": 1,
                "label": "Stadium Hashing · PACT 2015 (p. 1)",
            },
        ],
        "repos": [
            {
                "label": "owensgroup/SlabHash",
                "url": "https://github.com/owensgroup/SlabHash",
            },
        ],
        "builds_upon": ["cuckoo01"],
        "summary_html": (
            "<p><code>SlabHash</code> introduced warp-cooperative 128-byte linked"
            " slabs (<code>__ballot_sync</code>) for concurrent dynamic GPU inserts"
            " and deletes. In parallel on CPUs, Kraska et al. (2018) asked whether"
            f" {tip('learned-spline', 'CDF spline models')} could replace hash"
            " functions; Sabek et al.'s 2022 VLDB evaluation found classical"
            " multiply-shift hash tables remained faster for point probes unless"
            " monotone order or extreme compression was required (motivating 2023's"
            " <code>LeMonHash</code>).</p>"
        ),
    },
    {
        "id": "fastrange19",
        "era": "era3",
        "year": 2019,
        "short_label": "Lemire FastRange",
        "title": "Fast Random Integer Generation in an Interval (FastRange)",
        "authors": "Daniel Lemire",
        "venue": "ACM Transactions on Modeling and Computer Simulation 29(1), 2019",
        "topic": "mixers",
        "topic_label": "Hash Functions & Range Reduction",
        "contract": "c0_hash",
        "contract_label": "Division-Free Range Reduction",
        "paper_id": "fastrange19",
        "citations": [
            {
                "paper_id": "fastrange19",
                "page": 2,
                "label": "p. 2 · ((uint64_t)x * N) >> 32",
            },
            {
                "paper_id": "fastrange19",
                "page": 11,
                "label": "p. 11 · Throughput vs. Integer %",
            },
        ],
        "repos": [
            {"label": "lemire/fastrange", "url": "https://github.com/lemire/fastrange"},
        ],
        "builds_upon": ["multiplyshift97"],
        "perfecthash_links": [
            {
                "label": "Bipartite FastRange (~2.10N, Zero-Key Safe)",
                "href": "#foundation-fastrange-vs-modulus",
                "jump_view": "foundations",
                "target_id": "fastrange-vs-modulus",
            },
        ],
        "summary_html": (
            "<p>Killed the painful false dichotomy between slow <code>hash % M</code>"
            " modulus (~20 cycles) and wasteful power-of-two bitmasks (<code>hash"
            " &amp; (2^k - 1)</code>, which jump 4x in memory when both slot count and"
            " element width double past 32,768 keys). Treating a 32-bit hash"
            " <code>u</code> as a binary fraction in <code>[0, 1)</code> and taking"
            " the upper 32 bits of <code>uint64_t(u) * M</code>"
            f" ({tip('fastrange', 'FastRange32')}) maps into any arbitrary bank size"
            " <code>M</code> in a single widening multiply.</p><p>In PerfectHash,"
            " combining <code>FastRange32</code> with two"
            f" {tip('bipartite-graph', 'bipartite')} banks keeps"
            " <code>Chm01</code>/<code>Chm02</code> smoothly sized at"
            " <code>~2.10N</code>, admits literal key <code>0</code> safely, and"
            " extends compact 16-bit <code>Assigned16</code> tables all the way to"
            " <code>65,536</code> keys.</p>"
        ),
        "code_sample": {
            "title": "Lemire FastRange32 (replaces hash % M with 1 widening multiply)",
            "lang_badge": (
                "C11 · 1 widening 32x32->64 multiply + 32-bit shift (zero division)"
            ),
            "code": (
                "static inline uint32_t fastrange32(uint32_t word, uint32_t p)\n"
                "{\n"
                "    return (uint32_t)(((uint64_t)word * (uint64_t)p) >> 32);\n"
                "}"
            ),
        },
    },
    {
        "id": "recsplit20",
        "era": "era4",
        "year": 2020,
        "short_label": "RecSplit (1.56 bits/key)",
        "title": "RecSplit: Minimal Perfect Hashing via Recursive Splitting",
        "authors": "Emmanuel Esposito, Thomas Mueller Graf, Sebastiano Vigna",
        "venue": "SIAM ALENEX 2020",
        "topic": "splitting",
        "topic_label": "RecSplit, Learned & Sub-2-Bit",
        "contract": "c1_slot",
        "contract_label": "Minimal Slot [0, N)",
        "paper_id": "recsplit20",
        "citations": [
            {
                "paper_id": "recsplit20",
                "page": 3,
                "label": "p. 3 · Splitting Tree + Leaf Bijections",
            },
            {
                "paper_id": "recsplit20",
                "page": 6,
                "label": "p. 6 · Golomb-Rice + Elias-Fano",
            },
        ],
        "repos": [
            {
                "label": "vigna/sux (C++ RecSplit)",
                "url": "https://github.com/vigna/sux",
            },
        ],
        "builds_upon": ["rank9_poppy", "splitmix14", "fastrange19"],
        "summary_html": (
            "<p>Shattered the longstanding ~2.0-bit barrier, reaching <strong>1.56"
            f" {tip('bpk', 'bits/key')}</strong> (within 8% of <code>1.4427 bpk</code>)"
            " by hashing keys into buckets of ~100 to 2,000 keys and building a tiny"
            f" {tip('recursive-splitting', 'binary splitting tree')} per bucket whose"
            " node seeds are searched by brute force and compressed via"
            f" {tip('golomb-rice', 'Golomb-Rice')} and"
            f" {tip('elias-fano', 'Elias-Fano')} coding.</p><p><strong>The"
            " catch:</strong> Walking a variable-depth bit-packed tree on every lookup"
            " costs ~100 to 200 ns/key and causes severe"
            f" {tip('warp-divergence', 'warp divergence')} on GPUs, while original CPU"
            " brute-force construction was slow until <code>SIMDRecSplit</code>"
            " (2023).</p>"
        ),
    },
    {
        "id": "xor_binaryfuse_ribbon",
        "era": "era4",
        "year": 2020,
        "year_display": "2020 - 2022",
        "short_label": "Xor, Ribbon & Binary Fuse8 Filters",
        "title": (
            "Xor Filters (2020), Ribbon Filters & BuRR (2021-2022), and Binary Fuse8"
            " Filters (2022)"
        ),
        "authors": (
            "Thomas Mueller Graf, Daniel Lemire (2020, 2022); Peter C. Dillinger,"
            " Lorenz Hübschle-Schneider, Peter Sanders, Stefan Walzer (2021, 2022)"
        ),
        "venue": (
            "ACM JEA 25 (2020), Ribbon arXiv preprint (2021), SEA 2022 (BuRR) and ACM"
            " JEA 27 (2022)"
        ),
        "topic": "retrieval",
        "topic_label": "Static Retrieval & AMQ Filters",
        "contract": "c3_filter",
        "contract_label": "Static AMQ Filters & Retrieval",
        "paper_id": "binaryfuse22",
        "citations": [
            {
                "paper_id": "xorfilter20",
                "page": 4,
                "label": "Xor Filters 2020 (p. 4 · 1.23N Peeling)",
            },
            {
                "paper_id": "ribbon21",
                "page": 3,
                "label": "Ribbon 2021 (p. 3 · Banded Gaussian)",
            },
            {
                "paper_id": "burr22",
                "page": 4,
                "label": "BuRR 2022 (p. 4 · Bump-Once Retrieval)",
            },
            {
                "paper_id": "binaryfuse22",
                "page": 5,
                "label": "Graf & Lemire 2022 · Segmented 1.125N (p. 5)",
            },
            {
                "paper_id": "dw19block",
                "page": 4,
                "label": "Two-block retrieval rows · STACS 2019 (p. 4)",
            },
        ],
        "repos": [
            {
                "label": "FastFilter/xor_singleheader",
                "url": "https://github.com/FastFilter/xor_singleheader",
            },
            {
                "label": "FastFilter/fastfilter_cpp",
                "url": "https://github.com/FastFilter/fastfilter_cpp",
            },
            {"label": "lorenzhs/BuRR", "url": "https://github.com/lorenzhs/BuRR"},
            {
                "label": "meta/rocksdb (Ribbon)",
                "url": "https://github.com/meta/rocksdb",
            },
        ],
        "builds_upon": [
            "bloom70",
            "bloomier04",
            "peeling14",
            "splitmix14",
            "fastrange19",
        ],
        "perfecthash_links": [
            {
                "label": "Boundary: When Binary Fuse8 Beats PerfectHash",
                "href": "#boundary-boolean-filters",
                "jump_view": "boundaries",
                "target_id": "boolean-filters",
            },
        ],
        "summary_html": (
            f"<p>Modernized static {tip('amq-filter', 'approximate membership')} and"
            " 1-to-8-bit static retrieval: <code>Xor Filters</code> peel a"
            " <code>1.23N</code> 3-hypergraph of 8-bit fingerprints (~9.84 bpk);"
            " <code>Binary Fuse8 Filters</code> confine each key's 3 hashes to adjacent"
            " spatial segments, shrinking peeling overhead to <strong>1.125N (~9.0-9.5"
            " bpk)</strong> with better cache locality; and <code>Ribbon</code> /"
            " <code>BuRR</code> solve a narrow"
            f" {tip('ribbon-system', 'banded Boolean matrix')} within ~1% to 5% of"
            " information-theoretic space.</p><p><strong>Rule of thumb:</strong> If"
            " you only need <code>probably_contains(k)</code> with ~0.4% false"
            " positives and <em>do not</em> need a collision-free <code>[0, N)</code>"
            " slot index, use <code>Binary Fuse8</code> (~9.5 bpk) instead of storing"
            " full 32/64-bit keys alongside an MPHF.</p>"
        ),
        "perf": {
            "contract_label": (
                "C3-Filter Approximate Boolean Membership (100K u32 keys, ~0.38% FP"
                " rate)"
            ),
            "claimed_html": (
                "Binary Fuse8 achieves ~9.0-9.5 bpk (~25% smaller than Bloom filters)"
                " with 3 parallel byte loads."
            ),
            "rerun_html": (
                "<strong>Zen 4 / Xeon 8570 / Cortex-X925 batch:</strong> <code>Binary"
                " Fuse8</code> (9.51 bpk): <code>2.47 / 2.35 / 1.61 ns</code> ·"
                " <code>Xor8</code> (9.84 bpk): <code>2.76 / 2.53 / 1.81 ns</code>."
            ),
            "perfecthash_html": (
                "Different contract: PerfectHash returns an exact collision-free"
                " <code>[0, N)</code> slot/ID (our advisor explicitly recommends"
                " <code>Binary Fuse8</code> when you only need a Boolean filter)."
            ),
        },
    },
    {
        "id": "warpcore20",
        "era": "era4",
        "year": 2020,
        "year_display": "2020 - 2022",
        "short_label": "WarpCore & NVIDIA cuCollections",
        "title": (
            "WarpCore: Fast Hash Tables on GPUs & NVIDIA cuCollections"
            " (cuco::static_map)"
        ),
        "authors": (
            "Daniel Junger, Robin Kobus, Andre Muller, Christian Hundt, Kai Xu, Weiguo"
            " Liu, Bertil Schmidt (plus Andy Adinets & Duane Merrill Onesweep 2022)"
        ),
        "venue": "IEEE HiPC 2020 & NVIDIA/cuCollections (Apache-2.0)",
        "topic": "gpu",
        "topic_label": "GPU Hash Tables & MPHFs",
        "contract": "c3_checked",
        "contract_label": "GPU Open-Addressed Map",
        "paper_id": "warpcore20",
        "citations": [
            {
                "paper_id": "warpcore20",
                "page": 3,
                "label": "WarpCore 2020 (p. 3 · Cooperative Probing)",
            },
            {
                "paper_id": "onesweep22",
                "page": 1,
                "label": "Onesweep Radix Sort 2022 (p. 1)",
            },
        ],
        "repos": [
            {
                "label": "NVIDIA/cuCollections (cuco)",
                "url": "https://github.com/NVIDIA/cuCollections",
            },
            {
                "label": "sleeepyjack/warpcore",
                "url": "https://github.com/sleeepyjack/warpcore",
            },
        ],
        "builds_upon": ["slabhash18"],
        "perfecthash_links": [
            {
                "label": "Boundary: Dynamic GPU Maps & K* Break-Even",
                "href": "#boundary-dynamic-gpu-maps",
                "jump_view": "boundaries",
                "target_id": "dynamic-gpu-maps",
            },
        ],
        "summary_html": (
            "<p>The industry-standard open-addressed GPU hash table baseline. Small"
            " sub-warp cooperative groups (<code>cg_size = 1..4</code>) probe"
            " open-addressed key-value slots via single-pass hardware"
            " <code>atomicCAS</code> at <strong>1 to 20+ Gkeys/s build"
            " throughput</strong>.</p><p><strong>Tradeoff vs. PerfectHash"
            " GPU:</strong> <code>cuco::static_map</code> builds much faster for"
            " one-shot <code>K = 1</code> joins, whereas it requires a reserved"
            f" {tip('sentinel-key', 'sentinel key')}, consumes <code>128 to 320+"
            " bits/key</code> at 0.5-0.8 load factor (~50x larger than a <code>2.67"
            " bpk</code> <code>CompactPilot</code> index), and suffers multi-probe"
            " divergence at high load factors or high miss rates once probes exceed"
            f" {tip('k-star', 'break-even K*')}.</p>"
        ),
        "perf": {
            "contract_label": "C3 GPU Checked Device Joins (RTX 5080 & GB300)",
            "claimed_html": (
                "Multi-billion inserts/s and probes/s on Volta/Ampere/Hopper GPUs at"
                " 50%-80% load factor."
            ),
            "rerun_html": (
                "<strong>cuco::static_map (0.5 load, 128+ bpk):</strong> RTX 5080 31K"
                " 50%-hit <code>18.2 Gprobes/s</code>; GB300 24M-key join"
                " <code>27.7-30.0 Gprobes/s</code>."
            ),
            "perfecthash_html": (
                "<strong>PerfectHash GPU:</strong> RTX 5080 31K <code>Chm02</code> hits"
                " <code>29.2 Gprobes/s</code> (1.60x); GB300 24M tile-packed"
                " <code>PilotMphfCuda</code> hits <code>46.3 Gprobes/s</code>"
                " (<strong>1.54x-1.67x</strong>) in less logical memory."
            ),
        },
    },
    {
        "id": "pthash21",
        "era": "era4",
        "year": 2021,
        "year_display": "2021 / 2024",
        "short_label": "PTHash & PTHash-HEM",
        "title": (
            "PTHash: Revisiting FCH Minimal Perfect Hashing (& External-Memory"
            " PTHash-HEM)"
        ),
        "authors": "Giulio Ermanno Pibiri, Roberto Trani",
        "venue": "ACM SIGIR 2021 & IEEE TKDE 2024",
        "topic": "buckets",
        "topic_label": "Bucket-Pilot & Cuckoo MPHFs",
        "contract": "c1_slot",
        "contract_label": "Minimal Slot [0, N)",
        "paper_id": "pthash21",
        "citations": [
            {
                "paper_id": "pthash21",
                "page": 4,
                "label": "PTHash (p. 4 · XOR Pilot Displacement)",
            },
            {
                "paper_id": "pthash21",
                "page": 5,
                "label": "PTHash (p. 5 · Dictionary / EF Coding)",
            },
            {
                "paper_id": "pthash_hem21",
                "page": 1,
                "label": "PTHash-HEM (p. 1 · Partitioned Parallel Build)",
            },
        ],
        "repos": [
            {"label": "jermp/pthash", "url": "https://github.com/jermp/pthash"},
        ],
        "builds_upon": ["fch90", "chd09", "splitmix14", "fastrange19"],
        "perfecthash_links": [
            {
                "label": "From PTHash to CompactPilot",
                "href": "#foundation-bucket-pilot-cuckoo",
                "jump_view": "foundations",
                "target_id": "bucket-pilot-cuckoo",
            },
        ],
        "summary_html": (
            "<p>Revived <code>FCH90</code> for modern CPUs: map ~60% of keys into ~30%"
            " of buckets, sort heavy-first, find an integer"
            f" {tip('pilot-byte', 'pilot k_i')} per bucket so <code>hash(x, k_i) mod"
            " M'</code> lands on free slots (at ~99% table occupancy <code>M' &approx;"
            " N / 0.99</code>), compress pilots via front-back dictionaries or"
            f" {tip('elias-fano', 'Elias-Fano')}, and remap the ~1% overflow slots"
            " (<code>&ge; N</code>) back into empty holes inside <code>[0,"
            " N)</code>.</p><p><code>PTHash</code> struck a widely used sweet spot"
            " (~2.2 to 3.2 bpk, ~25 to 45 ns/query at 50M-100M keys), directly"
            " sparking the 2024-2026 wave of <code>PHOBIC</code>,"
            " <code>PtrHash</code>, <code>PHast</code>, and PerfectHash"
            " <code>CompactPilot</code>.</p>"
        ),
    },
    {
        "id": "simdrecsplit23",
        "era": "era4",
        "year": 2023,
        "year_display": "2022 - 2023",
        "short_label": "GpuRecSplit & SIMDRecSplit",
        "title": (
            "High Performance Construction of RecSplit Based Minimal Perfect Hash"
            " Functions (GpuRecSplit & SIMDRecSplit)"
        ),
        "authors": "Dominik Bez, Florian Kurpicz, Hans-Peter Lehmann, Peter Sanders",
        "venue": (
            "Master's Theses KIT (2022-2023) & 31st Annual European Symposium on"
            " Algorithms (ESA 2023)"
        ),
        "topic": "splitting",
        "topic_label": "RecSplit, Learned & Sub-2-Bit",
        "contract": "c1_slot",
        "contract_label": "Minimal Slot [0, N)",
        "paper_id": "simdrecsplit23",
        "citations": [
            {
                "paper_id": "simdrecsplit23",
                "page": 4,
                "label": "ESA 2023 (p. 4 · Bit-Parallel Rotation Search)",
            },
            {
                "paper_id": "gpurecsplit22",
                "page": 1,
                "label": "Bez 2022 Thesis (p. 1 · GPU RecSplit)",
            },
            {
                "paper_id": "hermann2023",
                "page": 33,
                "label": "Hermann · randomized pilot eviction (p. 33)",
            },
        ],
        "repos": [
            {
                "label": "ByteHamster/SIMDRecSplit",
                "url": "https://github.com/ByteHamster/SIMDRecSplit",
            },
            {
                "label": "ByteHamster/GpuRecSplit",
                "url": "https://github.com/ByteHamster/GpuRecSplit",
            },
        ],
        "builds_upon": ["recsplit20"],
        "summary_html": (
            "<p>Accelerated <code>RecSplit</code>'s brute-force splitting and"
            " leaf-bijection searches by up to two orders of magnitude using"
            f" {tip('broadword-swar', 'bit-parallel')} rotation masks, AVX-512 vectors,"
            " and CUDA thread blocks (<code>GpuRecSplit</code>), constructing"
            " ~1.56-1.81 bpk MPHFs at tens of millions of"
            " keys/s.</p><p><strong>Important nuance:</strong>"
            " <code>SIMDRecSplit</code> and <code>GpuRecSplit</code> accelerate"
            " <em>construction</em>, while the resulting compressed splitting tree"
            " remains CPU-targeted and slow to query (~100 ns/key single-thread, 6.4x"
            " slower multi-core probe throughput than <code>CompactPilot</code>, and"
            " unsuitable for branchless GPU <code>device_view</code> fusion).</p>"
        ),
        "perf": {
            "contract_label": "C1 50M Random 64-Bit Keys (Same RTX 5080 + Zen 4 Host)",
            "claimed_html": (
                "1.56-1.81 bpk at ~33-70 Mkeys/s GPU construction (RTX 3090 / RTX"
                " 5080)."
            ),
            "rerun_html": (
                "<strong>GpuRecSplit on RTX 5080 (50M u64):</strong> End-to-end build"
                " <code>1,493.2 ms</code> (<code>33.5 Mkeys/s</code>); 32-thread CPU"
                " query throughput <code>2.817 ns/key</code>."
            ),
            "perfecthash_html": (
                "<strong>PilotMphfCuda on same RTX 5080 (2.67 bpk):</strong> End-to-end"
                " build <code>116.2 ms</code> (<code>430.4 Mkeys/s</code>,"
                " <strong>12.9x faster</strong>; <code>610-948 Mkeys/s</code>"
                " device-resident) + <strong>6.4x faster</strong> CPU probes"
                " (<code>0.439 ns/key</code>) &amp; native <code>46+ Gprobes/s</code>"
                " GPU lookups."
            ),
        },
    },
    {
        "id": "sichash_pachash23",
        "era": "era4",
        "year": 2023,
        "short_label": "SicHash & PaCHash",
        "title": (
            "SicHash (Small Irregular Cuckoo Tables) & PaCHash (Packed and Compressed"
            " Hash Tables)"
        ),
        "authors": "Hans-Peter Lehmann, Florian Kurpicz, Peter Sanders, Stefan Walzer",
        "venue": "SIAM ALENEX 2023",
        "topic": "buckets",
        "topic_label": "Bucket-Pilot & Cuckoo MPHFs",
        "contract": "c1_slot",
        "contract_label": "Minimal Slot & Packed Static Objects",
        "paper_id": "sichash23",
        "citations": [
            {
                "paper_id": "sichash23",
                "page": 5,
                "label": "SicHash · Mixed 2/4/8-choice cuckoo hashing (p. 5)",
            },
            {
                "paper_id": "pachash23",
                "page": 6,
                "label": "PaCHash · contiguous bins (p. 6)",
            },
        ],
        "repos": [
            {
                "label": "ByteHamster/SicHash",
                "url": "https://github.com/ByteHamster/SicHash",
            },
            {
                "label": "ByteHamster/PaCHash",
                "url": "https://github.com/ByteHamster/PaCHash",
            },
        ],
        "builds_upon": ["cuckoo01", "xor_binaryfuse_ribbon"],
        "summary_html": (
            "<p><code>SicHash</code> builds small"
            f" {tip('irregular-cuckoo', 'irregular cuckoo tables')}. A key can have"
            " two, four or eight choices, so its choice takes one, two or three bits"
            " to encode. A retrieval structure supplies those bits at query"
            " time.</p><p><code>PaCHash</code> packs variable-length objects into"
            " contiguous bins. An in-memory index narrows a lookup to a range of"
            " blocks. That range can include an extra block even for a small"
            " object.</p>"
        ),
    },
    {
        "id": "bght23",
        "era": "era4",
        "year": 2023,
        "year_display": "2023 - 2024",
        "short_label": "BGHT / BCHT & Compact GPU Cuckoo",
        "title": (
            "Analyzing and Implementing GPU Hash Tables (BGHT / BCHT) & Compact"
            " Parallel GPU Hash Tables"
        ),
        "authors": (
            "Muhammad A. Awad, Saman Ashkiani, Serban D. Porumbescu, Martín"
            " Farach-Colton and John D. Owens (2023), Steef Hegeman et al. (2024)"
        ),
        "venue": "SIAM APOCS 2023 and Euro-Par 2024",
        "topic": "gpu",
        "topic_label": "GPU Hash Tables & MPHFs",
        "contract": "c3_checked",
        "contract_label": "GPU Static Bucketed Cuckoo Map",
        "paper_id": "bght23",
        "citations": [
            {
                "paper_id": "bght23",
                "page": 4,
                "label": "APOCS 2023 · Bucketed cuckoo hashing (p. 4)",
            },
            {
                "paper_id": "compact_gpu24",
                "page": 3,
                "label": "Euro-Par 2024 (p. 3 · 0.99-Load Iceberg/Cuckoo)",
            },
        ],
        "repos": [
            {"label": "owensgroup/BGHT", "url": "https://github.com/owensgroup/BGHT"},
        ],
        "builds_upon": ["cuckoo01", "slabhash18", "warpcore20"],
        "summary_html": (
            "<p>Awad and colleagues compare static GPU hash tables. Bucketed cuckoo"
            " hashing lets builders move keys during placement. Iceberg hashing keeps"
            " placements stable. A miss can require probing each candidate bucket."
            " Hegeman and colleagues examine compact layouts for parallel GPU hash"
            " tables.</p>"
        ),
    },
    {
        "id": "lemonhash23",
        "era": "era4",
        "year": 2023,
        "year_display": "2023 / 2026",
        "short_label": "LeMonHash & Learned Static Functions",
        "title": (
            "Learned Monotone Minimal Perfect Hashing (LeMonHash) & Learned Static"
            " Function Data Structures"
        ),
        "authors": (
            "Paolo Ferragina, Hans-Peter Lehmann, Peter Sanders, Giorgio Vinciguerra"
            " (2023); Stefan Hermann et al. (PVLDB 2026)"
        ),
        "venue": "ESA 2023 & PVLDB 2026 (arXiv:2510.27588)",
        "topic": "splitting",
        "topic_label": "RecSplit, Learned & Sub-2-Bit",
        "contract": "c2_rank",
        "contract_label": "Monotone Sorted Rank & Learned Retrieval",
        "paper_id": "lemonhash23",
        "citations": [
            {
                "paper_id": "lemonhash23",
                "page": 4,
                "label": "LeMonHash 2023 (p. 4 · PGM Spline Buckets)",
            },
            {
                "paper_id": "learned_sf26",
                "page": 1,
                "label": "Learned Static Functions 2026 (p. 1)",
            },
        ],
        "repos": [
            {
                "label": "ByteHamster/LeMonHash",
                "url": "https://github.com/ByteHamster/LeMonHash",
            },
        ],
        "builds_upon": ["mmph14", "slabhash18", "recsplit20"],
        "summary_html": (
            f"<p>Fits a {tip('learned-spline', 'PGM piecewise-linear spline')} to"
            " sorted 64-bit integers or string prefixes so keys land directly inside"
            " order-preserving local buckets in <strong>~2.95 bits/key</strong> for"
            " smooth integer distributions (far smaller than classic"
            " <code>LcpMmphf</code>). Follow-up PVLDB 2026 work extends spline-guided"
            " bucketing to compressible static functions whose values correlate with"
            " key order.</p><p><strong>The catch:</strong> Evaluating the spline"
            " segment search + bucket rank retrieval takes ~175 to 181 ns/key on Zen 4"
            " at 50M keys (~18x slower than batched <code>Chm01 RawDog x8</code>).</p>"
        ),
    },
    {
        "id": "shockhash24",
        "era": "era4",
        "year": 2024,
        "year_display": "2023 - 2025",
        "short_label": "ShockHash & Bipartite ShockHash",
        "title": (
            "ShockHash & Bipartite ShockHash: Near Optimal-Space Minimal Perfect"
            " Hashing Beyond Brute-Force"
        ),
        "authors": "Hans-Peter Lehmann, Peter Sanders, Stefan Walzer",
        "venue": (
            "ALENEX 2024, KIT Dissertation (2024) & Algorithmica / arXiv:2310.14959"
            " (2024-2025)"
        ),
        "topic": "splitting",
        "topic_label": "RecSplit, Learned & Sub-2-Bit",
        "contract": "c1_slot",
        "contract_label": "Minimal Slot [0, N)",
        "paper_id": "bip_shockhash24",
        "citations": [
            {
                "paper_id": "shockhash24",
                "page": 5,
                "label": "ShockHash (p. 5 · Small Heavily Overloaded Cuckoo)",
            },
            {
                "paper_id": "bip_shockhash24",
                "page": 4,
                "label": "Bipartite ShockHash (p. 4 · Independent Pair Pool)",
            },
            {
                "paper_id": "lehmann_phd24",
                "page": 115,
                "label": "Lehmann PhD 2024 (p. 115 · FiPS & Comparison)",
            },
        ],
        "repos": [
            {
                "label": "ByteHamster/ShockHash",
                "url": "https://github.com/ByteHamster/ShockHash",
            },
            {"label": "ByteHamster/FiPS", "url": "https://github.com/ByteHamster/FiPS"},
        ],
        "builds_upon": ["cuckoo01", "recsplit20", "sichash_pachash23"],
        "summary_html": (
            "<p>Replaced <code>RecSplit</code>'s pure brute-force leaf search with"
            " graph theory: inside each leaf of ~30 to 60 keys, try random seeds until"
            " a <code>N</code>-vertex 2-choice cuckoo graph is"
            f" {tip('orientability', '1-orientable')} (a pseudoforest), then record"
            " the single 1-bit cuckoo choice per key via a tiny <code>BuRR</code>"
            " retrieval structure. <em>Bipartite ShockHash</em> tests pools of"
            " single-leg hash seeds against each other (combining <code>K</code> seeds"
            " into <code>K^2</code> bipartite pairs), reaching <strong>~1.52"
            " bits/key</strong> at ~58-121 ns/query.</p>"
        ),
    },
    {
        "id": "phobic24",
        "era": "era4",
        "year": 2024,
        "short_label": "PHOBIC & PHOBIC-GPU",
        "title": (
            "PHOBIC: Perfect Hashing With Optimized Bucket Sizes and Interleaved Coding"
        ),
        "authors": (
            "Stefan Hermann, Hans-Peter Lehmann, Giulio Ermanno Pibiri, Peter Sanders,"
            " Stefan Walzer"
        ),
        "venue": "32nd Annual European Symposium on Algorithms (ESA 2024)",
        "topic": "buckets",
        "topic_label": "Bucket-Pilot & Cuckoo MPHFs",
        "contract": "c1_slot",
        "contract_label": "Minimal Slot [0, N)",
        "paper_id": "phobic24",
        "citations": [
            {
                "paper_id": "phobic24",
                "page": 5,
                "label": "p. 5 · Optimal Bucket-Size CDF",
            },
            {
                "paper_id": "phobic24",
                "page": 9,
                "label": "p. 9 · Interleaved Pilot Coding",
            },
            {"paper_id": "phobic24", "page": 11, "label": "p. 11 · GPU Pilot Search"},
        ],
        "repos": [
            {
                "label": "jermp/pthash (PHOBIC branch)",
                "url": "https://github.com/jermp/pthash",
            },
            {
                "label": "stefanfred/PHOBIC-GPU (Vulkan)",
                "url": "https://github.com/stefanfred/PHOBIC-GPU",
            },
        ],
        "builds_upon": ["fch90", "pthash21"],
        "perfecthash_links": [
            {
                "label": "PilotMphfCuda vs. PHOBIC-GPU (5x-17x Faster Build)",
                "href": "#novel-pilot-mphf-cuda",
                "jump_view": "novel",
                "target_id": "pilot-mphf-cuda",
            },
        ],
        "summary_html": (
            "<p>Derived the mathematically optimal non-uniform"
            f" {tip('skew-bucketing', 'bucket-size mapping function')} for"
            " <code>PTHash</code> (replacing heuristic 60/30 two-piece skew with a"
            " smooth analytical curve), introduced"
            f" {tip('interleaved-coding', 'interleaved pilot coding')} (~2.17-2.33"
            " bpk), and offloaded unbounded pilot search to GPUs via Vulkan"
            " (<code>PHOBIC-GPU</code>).</p><p><strong>Why unbounded pilot search"
            " bottlenecks on GPUs:</strong> Without cuckoo eviction, the last few"
            " buckets at 100% occupancy require searching thousands of candidate"
            " pilots sequentially while other GPU workgroups wait, capping"
            " <code>PHOBIC-GPU</code> at ~36 to 86 Mkeys/s and emitting bit-compressed"
            " CPU tables (~33-37 ns/query).</p>"
        ),
        "perf": {
            "contract_label": "C1 50M Random 64-Bit Keys (Same RTX 5080 Host)",
            "claimed_html": (
                "~2.17-2.33 bits/key; ~35.7 Mkeys/s GPU build in paper; ~33-37 ns CPU"
                " query."
            ),
            "rerun_html": (
                "<strong>PHOBIC-GPU (Vulkan) on RTX 5080 (50M u64):</strong> Build"
                " <code>579.4 ms</code> (<code>86.3 Mkeys/s</code>); 32-thread CPU"
                " query throughput <code>1.070 ns/key</code>."
            ),
            "perfecthash_html": (
                "<strong>PilotMphfCuda on same RTX 5080 (2.67 bpk):</strong> Build"
                " <code>116.2 ms</code> (<code>430.4 Mkeys/s</code> host-to-host,"
                " <strong>5.0x faster</strong>; <code>610-948 Mkeys/s</code> device) +"
                " <strong>2.4x faster</strong> 32T CPU probes (<code>0.439"
                " ns/key</code>) &amp; native GPU queries."
            ),
        },
    },
    {
        "id": "ptrhash25",
        "era": "era4",
        "year": 2025,
        "short_label": "PtrHash (8-Bit Pilot + Cuckoo)",
        "title": "PtrHash: Minimal Perfect Hashing at RAM Throughput",
        "authors": "Ragnar Groot Koerkamp",
        "venue": "23rd International Symposium on Experimental Algorithms (SEA 2025)",
        "topic": "buckets",
        "topic_label": "Bucket-Pilot & Cuckoo MPHFs",
        "contract": "c1_slot",
        "contract_label": "Minimal Slot [0, N)",
        "paper_id": "ptrhash25",
        "citations": [
            {
                "paper_id": "ptrhash25",
                "page": 4,
                "label": "Fixed-width pilot bytes (p. 4)",
            },
            {
                "paper_id": "ptrhash25",
                "page": 8,
                "label": "Remapping overflow slots (p. 8)",
            },
            {
                "paper_id": "ptrhash25",
                "page": 18,
                "label": "Streaming and batched prefetch (p. 18)",
            },
            {
                "paper_id": "lipp20",
                "page": 4,
                "label": "Hardware context · AMD way prediction (p. 4)",
            },
        ],
        "repos": [
            {
                "label": "RagnarGrootKoerkamp/PtrHash (Rust)",
                "url": "https://github.com/RagnarGrootKoerkamp/PtrHash",
            },
        ],
        "builds_upon": ["cuckoo01", "fastrange19", "pthash21", "phobic24"],
        "perfecthash_links": [
            {
                "label": "CompactPilot & 3-Stage D32 Checked Pipeline",
                "href": "#foundation-bucket-pilot-cuckoo",
                "jump_view": "foundations",
                "target_id": "bucket-pilot-cuckoo",
            },
        ],
        "summary_html": (
            f"<p>PtrHash spends one {tip('pilot-byte', 'pilot byte')} per bucket. If"
            f" every pilot conflicts, a weighted {tip('cuckoo-eviction', 'eviction')}"
            " cost protects larger buckets that are harder to place. Overflow slots"
            " map into gaps through a plain array or a compact"
            f" {tip('elias-fano', 'Elias-Fano')} representation. Streaming prefetches"
            " pilots several queries ahead.</p><p>PerfectHash"
            " <code>CompactPilot</code> adopts byte pilots and a plain 32-bit remap."
            " For checked lookups the <code>D32</code> pipeline also prefetches the"
            " stored key for verification. Independent queries can overlap these"
            " accesses. A serial chain must wait for each returned key.</p>"
        ),
        "perf": {
            "contract_label": (
                "C1 Slot vs. C2 Prescribed ID vs. C3 Checked Exact Lookup"
            ),
            "claimed_html": (
                "2.12-3.00 bpk; 8.6-8.8 ns/key streamed at 1B keys on Core i7-10750H"
                " (2.6 GHz pinned)."
            ),
            "rerun_html": (
                "<strong>100K C1 Slot (2.78 bpk):</strong> <code>2.54 ns</code> Zen 4 ·"
                " <code>1.90 ns</code> Xeon 8570 · <code>1.40 ns</code> Cortex-X925."
                " <strong>100K C2 (+ Perm[], 34.78 bpk):</strong> <code>2.90 ns</code>"
                " Zen 4. <strong>50M C3 Checked:</strong> <code>12.37 ns</code> Zen 4 /"
                " <code>16.00 ns</code> Cortex-X925."
            ),
            "perfecthash_html": (
                "<strong>100K C1 CompactPilot (2.55 bpk):</strong> <code>1.56 ns</code>"
                " Zen 4 (leads Zen 4; PtrHash leads Xeon/X925). <strong>100K C2"
                " Chm01:</strong> <code>0.99 ns</code> Zen 4 (<strong>2.9x"
                " faster</strong>, no <code>Perm[]</code>). <strong>50M C3 D32"
                " Checked:</strong> <code>10.20-11.01 ns</code> Zen 4 &amp;"
                " <code>8.96-9.78 ns</code> Cortex-X925 (SVE2)."
            ),
        },
    },
    {
        "id": "phast25",
        "era": "era4",
        "year": 2025,
        "short_label": "PHast (Overlapping Seed Windows)",
        "title": "PHast: Perfect Hashing Made Fast",
        "authors": "Piotr Beling, Peter Sanders",
        "venue": "ALENEX 2026, preprint arXiv:2504.17918 (2025)",
        "topic": "buckets",
        "topic_label": "Bucket-Pilot & Cuckoo MPHFs",
        "contract": "c1_slot",
        "contract_label": "Minimal Slot [0, N)",
        "paper_id": "phast25",
        "citations": [
            {
                "paper_id": "phast25",
                "page": 3,
                "label": "p. 3 · Fixed-Width Seeds + Window Search",
            },
        ],
        "repos": [
            {
                "label": "beling/bsuccinct-rs",
                "url": "https://github.com/beling/bsuccinct-rs",
            },
        ],
        "builds_upon": ["pthash21", "phobic24", "ptrhash25"],
        "summary_html": (
            "<p>Kept fixed-width 8-bit seeds like <code>PtrHash</code> for fast ~3 to"
            f" 9 ns queries at ~1.9-2.05 {tip('bpk', 'bits/key')}, while replacing"
            " recursive cuckoo eviction with bit-parallel overlapping slot-window"
            " searches and tiny auxiliary bump fallback layers for fast multi-threaded"
            " CPU builds.</p>"
        ),
    },
    {
        "id": "consensus25",
        "era": "era4",
        "year": 2025,
        "short_label": "Consensus (~1.444 bits/key)",
        "title": (
            "Combined Search and Encoding for Seeds, with an Application to Minimal"
            " Perfect Hashing"
        ),
        "authors": "Hans-Peter Lehmann, Peter Sanders, Stefan Walzer, Jonatan Ziegler",
        "venue": "33rd Annual European Symposium on Algorithms (ESA 2025)",
        "topic": "splitting",
        "topic_label": "RecSplit, Learned & Sub-2-Bit",
        "contract": "c1_slot",
        "contract_label": "Space-Optimal Minimal Slot [0, N)",
        "paper_id": "consensus25",
        "citations": [
            {
                "paper_id": "consensus25",
                "page": 4,
                "label": "p. 4 · Backtracking Concatenated Seed Prefixes",
            },
            {
                "paper_id": "consensus25",
                "page": 15,
                "label": "p. 15 · Within 0.1% of log2(e) = 1.4427 bpk",
            },
        ],
        "repos": [
            {
                "label": "ByteHamster/ConsensusRecSplit",
                "url": "https://github.com/ByteHamster/ConsensusRecSplit",
            },
        ],
        "builds_upon": ["recsplit20", "simdrecsplit23", "shockhash24"],
        "summary_html": (
            "<p>Closed the 40-year theoretical space quest in minimal perfect hashing:"
            " by "
            + tip("consensus-coding", "searching and encoding tree seeds jointly")
            + " (backtracking when a subtree runs out of fixed-width seeds instead of"
            " paying variable-length delimiter overhead),"
            " <code>Consensus-RecSplit</code> reaches <strong>~1.444"
            " bits/key</strong>, within 0.1% of the <code>log2(e) &approx; 1.4427"
            " bpk</code> information-theoretic lower bound (at archival splitting-tree"
            " query speeds rather than nanosecond lookup speeds).</p>"
        ),
    },
    {
        "id": "kperfect_25_26",
        "era": "era4",
        "year": 2026,
        "year_display": "2025 - 2026",
        "short_label": "Minimal & Non-Minimal k-PHF",
        "title": (
            "Engineering Minimal k-Perfect Hash Functions (2025) & Non-Minimal"
            " k-Perfect Hashing for Fast Static Hash Tables (2026)"
        ),
        "authors": (
            "Stefan Hermann, Sebastian Kirmayer, Ragnar Groot Koerkamp, Hans-Peter"
            " Lehmann, Peter Sanders, Stefan Walzer"
        ),
        "venue": "ESA 2025 (arXiv:2504.20001) & ESA 2026 (arXiv:2607.07257)",
        "topic": "buckets",
        "topic_label": "Bucket-Pilot & Cuckoo MPHFs",
        "contract": "c3_checked",
        "contract_label": "k-Perfect Bins & 1-Cache-Miss Static Sets",
        "paper_id": "nonmin_kphf26",
        "citations": [
            {
                "paper_id": "min_kphf25",
                "page": 2,
                "label": "ESA 2025 (p. 2 · Minimal k-PHF Constructions)",
            },
            {
                "paper_id": "nonmin_kphf26",
                "page": 3,
                "label": "ESA 2026 (p. 3 · PtrHash-Backed Cache-Line Bins)",
            },
        ],
        "repos": [
            {
                "label": "stefanfred/engineering-k-perfect-hashing",
                "url": "https://github.com/stefanfred/engineering-k-perfect-hashing",
            },
            {
                "label": "RagnarGrootKoerkamp/static-hash-sets",
                "url": "https://github.com/RagnarGrootKoerkamp/static-hash-sets",
            },
        ],
        "builds_upon": ["sichash_pachash23", "ptrhash25"],
        "summary_html": (
            f"<p>Revived {tip('k-perfect', 'k-perfect hashing')}: instead of spending"
            " ~2.5 bits/key to isolate every key into its own 1-element slot before"
            " fetching a cache line anyway, map <code>N</code> keys via a tiny sub-bit"
            " <code>PtrHash</code>-style pilot table into cache-line bins of capacity"
            " <code>k = 8</code> or <code>16</code> (~90-97% load) and finish with a"
            " single branchless SIMD comparison across that one cache line.</p>"
        ),
    },
    {
        "id": "vigna_2026",
        "era": "era4",
        "year": 2026,
        "short_label": "VFunc, PHastR & 2026 MPHF Survey",
        "title": (
            "Epsilon-Cost Sharding / VFunc, PHastR Rotated Layouts & Modern Minimal"
            " Perfect Hashing: A Survey"
        ),
        "authors": (
            "Sebastiano Vigna; Hans-Peter Lehmann, Thomas Mueller, Rasmus Pagh, Giulio"
            " Ermanno Pibiri, Peter Sanders, Stefan Walzer"
        ),
        "venue": (
            "ACM Computing Surveys (2026, DOI 10.1145/3797036), arXiv:2503.18397 &"
            " arXiv:2610.17833"
        ),
        "topic": "peeling",
        "topic_label": "Hypergraph Peeling & Linear Systems",
        "contract": "c1_slot",
        "contract_label": "Survey, Sharded VFunc & Rotated PHastR",
        "paper_id": "mphf_survey26",
        "citations": [
            {
                "paper_id": "mphf_survey26",
                "page": 2,
                "label": "2026 ACM Survey (p. 2 · Complete Taxonomy)",
            },
            {
                "paper_id": "vfunc26",
                "page": 2,
                "label": "VFunc 2026 (p. 2 · Epsilon-Cost Sharding & SIMD)",
            },
            {
                "paper_id": "phastr26",
                "page": 3,
                "label": "PHastR Oct 2026 (p. 3 · Rotated Bit-Parallel Windows)",
            },
        ],
        "repos": [
            {
                "label": "vigna/sux-rs (VFunc, PHastR, PHunc)",
                "url": "https://github.com/vigna/sux-rs",
            },
        ],
        "builds_upon": ["gov16", "ptrhash25", "phast25"],
        "summary_html": (
            "<p>Three major 2026 touchstones: Lehmann, Pagh, Pibiri, Sanders, Vigna,"
            " and Walzer published the first full-length"
            f" {pdf('mphf_survey26', 1, 'ACM Computing Surveys synthesis')} of perfect"
            " hashing since 1997; Vigna's"
            f" {tip('epsilon-sharding', 'epsilon-Cost Sharding')} scaled"
            " auto-vectorized 3-hypergraph retrieval (<code>VFunc</code>) cleanly in"
            " Rust (<code>sux-rs</code>); and Vigna's October 2026"
            f" {tip('rotated-layout', 'PHastR')} eliminated self-collisions in"
            " <code>PHast+</code> via rotated bit-parallel masks (~1.94-2.06 bpk,"
            " ~2.8-3.2 ns/key batched).</p>"
        ),
        "perf": {
            "contract_label": "100K u32 Keys Across Zen 4, Xeon 8570, and Cortex-X925",
            "claimed_html": (
                "PHastR: 1.94 bpk, ~2.8 ns/key at 10M u64 (EPYC 9R45). VFunc: ~5.4"
                " ns/key at 1M u64."
            ),
            "rerun_html": (
                "<strong>Zen 4 / Xeon 8570 / Cortex-X925 batch:</strong>"
                " <code>PHastR</code> (C1, 2.06 bpk): <code>3.18 / 2.97 / 2.87"
                " ns</code> · <code>VFunc</code> (C2, 35.39 bpk): <code>3.58 / 3.20 /"
                " 2.26 ns</code> · <code>PHunc</code> (C2, 34.07 bpk): <code>4.35 /"
                " 3.72 / 3.49 ns</code>."
            ),
            "perfecthash_html": (
                "<strong>PerfectHash Chm01 (C2):</strong> <code>0.99 / 0.99 / 0.87"
                " ns</code> (<strong>2.6x-4.4x faster</strong> than <code>VFunc</code>"
                " &amp; <code>PHunc</code> on every tested CPU)."
            ),
        },
    },
    {
        "id": "gpu_jit_2026",
        "era": "era4",
        "year": 2026,
        "short_label": "WarpSpeed, Cuckoo-GPU, TPDE & PerfectHash",
        "title": (
            "GPU Hash Tables and Filters (WarpSpeed, Cuckoo-GPU), Fast Compiler"
            " Backends (TPDE) and PerfectHash"
        ),
        "authors": (
            "Hunter McCoy and Prashant Pandey (WarpSpeed), Tim Dortmann, Markus Vieth"
            " and Bertil Schmidt (Cuckoo-GPU), Tobias Schwarz, Tobias Kamm and"
            " Alexis Engelke (TPDE), Trent Nelson (PerfectHash)"
        ),
        "venue": "ALENEX 2026, ICPP 2026, CGO 2026 and tpn/perfecthash (Apache-2.0)",
        "topic": "gpu",
        "topic_label": "GPU Hash Tables & Micro-JIT",
        "contract": "c2_id",
        "contract_label": "Full-Stack CPU / GPU / WASM / RTL",
        "paper_id": "warpspeed26",
        "citations": [
            {
                "paper_id": "warpspeed26",
                "page": 1,
                "label": "WarpSpeed ALENEX'26 (p. 1)",
            },
            {"paper_id": "cuckoogpu26", "page": 1, "label": "Cuckoo-GPU 2026 (p. 1)"},
            {
                "paper_id": "tpde26",
                "page": 1,
                "label": "TPDE CGO'26 (p. 1 · Single-Pass Backend)",
            },
            {
                "exhibit_id": "perfecthash-gpu-and-rawdog-kernels",
                "label": "Code Exhibit · Chm02, PilotMphfCuda & RawDog",
            },
        ],
        "repos": [
            {"label": "tpn/perfecthash", "url": "https://github.com/tpn/perfecthash"},
            {
                "label": "tpn/perfecthash-benchmarks",
                "url": "https://github.com/tpn/perfecthash-benchmarks",
            },
            {
                "label": "saltsystemslab/warpSpeed",
                "url": "https://github.com/saltsystemslab/warpSpeed",
            },
        ],
        "builds_upon": [
            "chm92",
            "vcode96",
            "multiplyshift97",
            "cuckoo01",
            "marsaglia03",
            "nbperf09",
            "philox11",
            "peeling14",
            "splitmix14",
            "fastrange19",
            "phobic24",
            "ptrhash25",
        ],
        "perfecthash_links": [
            {
                "label": "Explore All 15 Novel Contributions",
                "href": "#novel-equal-sum-xsmrx",
                "jump_view": "novel",
                "target_id": "equal-sum-xsmrx",
            },
        ],
        "summary_html": (
            "<p>WarpSpeed supports concurrent GPU hash tables. Cuckoo-GPU accelerates"
            " approximate membership filters. TPDE tackles compilation from an"
            " existing intermediate representation. A"
            " preliminary analysis handles loops and liveness before a single"
            " code-generation pass.</p><p>PerfectHash specializes static lookups."
            " <code>Chm01</code>, <code>Chm02</code>, <code>Rot31</code> and"
            " <code>TwoEq64</code> recover prescribed IDs with two table loads."
            " <code>CompactPilot</code> stores a smaller index and lets the solver"
            " choose slots. RawDog emits specialized probes, and CUDA device"
            " views let a kernel query a table already in GPU memory.</p>"
        ),
    },
]
