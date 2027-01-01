# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Plain-English tooltip glossary for the PerfectHash Research documentation hub."""

from __future__ import annotations

RESEARCH_TOOLTIPS: dict[str, dict[str, str]] = {
    "mphf": {
        "eyebrow": "Core Concept · Zero-Waste Static Indexing",
        "title": "Minimal Perfect Hash Function (MPHF)",
        "html": (
            "<p>A hash function built for a fixed set of <code>N</code> known keys that"
            " maps every key to its own unique integer slot in <code>[0, N)</code> with"
            " <strong>zero collisions</strong> and <strong>zero empty"
            " gaps</strong>.</p><p>Unlike a normal hash table (which leaves 20% to 50%"
            " of slots empty and probes on collisions), an MPHF packs <code>N</code>"
            " items into an array of exact length <code>N</code>. Note that an"
            " unchecked MPHF guarantees distinct slots only for keys that were in the"
            " build set; querying an unknown key returns some slot in <code>[0,"
            " N)</code> unless paired with an exact key array.</p>"
        ),
    },
    "phf": {
        "eyebrow": "Core Concept · Collision-Free Mapping",
        "title": "Perfect Hash Function (Non-Minimal PHF)",
        "html": (
            "<p>Maps <code>N</code> fixed keys into <code>M &ge; N</code> slots with"
            " zero collisions, allowing a small fraction of unused slots (load factor"
            " <code>N / M &lt; 1</code>) in exchange for faster construction or simpler"
            " lookup math.</p>"
        ),
    },
    "order-preserving": {
        "eyebrow": "Lookup Contract C2 · Input Ordinals",
        "title": "Order-preserving perfect hash",
        "html": (
            "<p>Each member maps to its zero-based position in the build input."
            " For sorted input, that position is its rank. Chm01 recovers it as"
            " <code>(Assigned[v1] + Assigned[v2]) &amp; IndexMask</code> without a"
            " permutation array.</p><p>Repeated values and sparse offsets still"
            " need a separate array. A 32-bit payload adds 32 bits/key and a"
            " dependent read indexed by the ordinal.</p>"
        ),
    },
    "mmphf": {
        "eyebrow": "Lookup Contract C2-Rank · Sorted Order",
        "title": "Monotone Minimal Perfect Hash Function (MMPHF)",
        "html": (
            "<p>A specialized MPHF that preserves the <strong>lexicographical or"
            " numerical sort order</strong> of the input keys: if <code>k1 &lt;"
            " k2</code>, then <code>h(k1) &lt; h(k2)</code>, returning each key's exact"
            " sorted rank without storing all keys uncompressed.</p><p>Useful for"
            " range- partitioned string dictionaries and inverted indexes (see"
            " <code>BBPV 2009</code> and <code>LeMonHash 2023</code>), though typically"
            " 10x to 100x slower at query time than an arbitrary-slot or 2-graph"
            " table.</p>"
        ),
    },
    "static-function": {
        "eyebrow": "Lookup Contract C2 · Static Retrieval (f : S -> V)",
        "title": "Static Function / Static Retrieval Structure",
        "html": (
            "<p>Stores a fixed mapping from a key set <code>S</code> to"
            " <code>r</code>-bit values (without storing the keys themselves) so"
            " querying any member <code>k &isin; S</code> returns its exact"
            " <code>r</code>-bit payload in <code>~r</code> bits per"
            " key.</p><p>Examples include <code>Bloomier filters</code>,"
            " <code>GOV</code>, <code>VFunc</code>, <code>BuRR</code>,"
            " <code>Othello</code> (<code>A[v1] ^ A[v2]</code>), and PerfectHash"
            " <code>Chm01</code> (<code>A[v1] + A[v2]</code>).</p>"
        ),
    },
    "amq-filter": {
        "eyebrow": "Lookup Contract C3-Filter · Approximate Membership",
        "title": "Approximate Membership Query (AMQ) Filter",
        "html": (
            '<p>Answers a yes/no question (<em>"is key <code>k</code> in the'
            ' set?"</em>) with zero false negatives and a tunable false-positive rate'
            " <code>&epsilon;</code> (for example ~0.4% for 8-bit fingerprints),"
            " without returning an array index in <code>[0, N)</code>.</p><p>Static AMQ"
            " filters like <code>Xor8</code> and <code>Binary Fuse8</code> need only ~9"
            " to 10 bits/key total, making them far smaller than exact key-verifying"
            " hash maps when you only need a probabilistic pre-filter.</p>"
        ),
    },
    "k-perfect": {
        "eyebrow": "Bucket Capacity Generalization",
        "title": "k-Perfect Hash Function (k-PHF)",
        "html": (
            "<p>Generalizes a 1-perfect hash function by mapping <code>N</code> keys"
            " into bins that each hold at most <code>k</code> keys (for example <code>k"
            " = 4</code> or <code>k = 8</code> keys fitting inside one 64-byte CPU"
            " cache line).</p><p>Allowing up to <code>k</code> items per cache-line bin"
            " slashes the metadata bits needed per key and enables single-cache-miss"
            " SIMD tag comparisons inside static hash tables.</p>"
        ),
    },
    "bpk": {
        "eyebrow": "Space Metric · Lower Means Better Cache Residency",
        "title": "Bits per Key (bpk) & Information-Theoretic Limit",
        "html": (
            "<p>Total memory footprint of the lookup structure in bits divided by the"
            " number of keys <code>N</code> (<code>8 bits/key = 1"
            " byte/key</code>).</p><ul><li><strong>Theoretical minimum for an"
            " MPHF:</strong> <code>log2(e) &approx; 1.4427 bits/key</code> (proven via"
            " Stirling's approximation on the fraction of <code>N^N</code> functions"
            " that are bijections).</li><li><strong>Compact MPHFs"
            " (<code>Consensus</code>, <code>RecSplit</code>, <code>PHastR</code>,"
            " <code>PtrHash</code>, <code>CompactPilot</code>):</strong> <code>1.44 to"
            " 3.0 bpk</code>.</li><li><strong>Order-Preserving 2-Graphs"
            " (<code>Chm01</code>):</strong> <code>~33.6 bpk</code> (16-bit entries) or"
            " <code>~67.2 bpk</code> (32-bit entries), already encoding your target"
            " ID.</li><li><strong>Open-addressed hash maps"
            " (<code>absl::flat_hash_map</code>):</strong> <code>90 to 160+"
            " bpk</code>.</li></ul>"
        ),
    },
    "bijection": {
        "eyebrow": "Discrete Math · Strict One-to-One Permutation",
        "title": "Bijection (Bijective Mapping)",
        "html": (
            "<p>A function where every input maps to a distinct output and every"
            " possible output slot is hit by exactly one input. On 32-bit integers,"
            " multiplying by any <strong>odd</strong> constant <code>k * s (mod"
            " 2^32)</code> or applying <code>k ^ (k &gt;&gt; r)</code> is a bijection"
            " on all <code>2^32</code> possible words, meaning it never collapses two"
            " different 32-bit inputs before range reduction.</p>"
        ),
    },
    "sentinel-key": {
        "eyebrow": "API Constraint · Reserved Dummy Values",
        "title": "Sentinel Key Reservation",
        "html": (
            "<p>Many flat open-addressed GPU and CPU hash tables (such as"
            " <code>cuco::static_map</code> or <code>dense_hash_map</code>) mark empty"
            " buckets by storing a special reserved key value like"
            " <code>0xFFFFFFFF</code> or <code>0</code>, forbidding your dataset from"
            " ever containing that key.</p><p>PerfectHash <code>CompactPilot</code> and"
            " bipartite <code>FastRange Chm01</code> require <strong>zero sentinel"
            " keys</strong>: every 32-bit or 64-bit integer pattern (including"
            " <code>0</code> and <code>UINT64_MAX</code>) is valid.</p>"
        ),
    },
    "k-star": {
        "eyebrow": "Systems Crossover · Build-Once, Probe-Many",
        "title": "Amortization Break-Even Factor (K*)",
        "html": (
            "<p>Static perfect hash tables spend extra work upfront at build time so"
            " every subsequent lookup is faster and smaller. <code>K*</code> is the"
            " number of lookup queries per stored key needed for cumulative query time"
            " savings to pay back the slower build time relative to a fast-building"
            " open-addressed table:</p><p><code>K* = (T_build_PH - T_build_base) /"
            " (T_probe_base - T_probe_PH)</code></p><p>For offline codegen or"
            " <code>mmap</code> dictionary files built once on disk and queried across"
            " processes, effective build cost at runtime is zero (<code>K* ="
            " 1</code>).</p>"
        ),
    },
    "2-graph": {
        "eyebrow": "Graph Model · Two Endpoints per Key",
        "title": "Random 2-Graph (Standard Edges)",
        "html": (
            "<p>A graph with <code>V</code> vertices where each key <code>k</code>"
            " defines an ordinary edge connecting two hashed vertex positions"
            " <code>(h1(k), h2(k))</code>.</p><p>At lookup time, the CPU or GPU loads"
            " only <strong>two</strong> array elements (<code>Assigned[v1]</code> and"
            " <code>Assigned[v2]</code>) completely in parallel, giving 33% less random"
            " memory traffic than 3-hypergraph constructions.</p>"
        ),
    },
    "bipartite-graph": {
        "eyebrow": "Graph Geometry · Two Disjoint Vertex Banks",
        "title": "Bipartite 2-Graph ([0, M1) x [M1, M1 + M2))",
        "html": (
            "<p>Splits the vertex array into two separate banks so Hash Leg 1 always"
            " lands in Bank 1 and Hash Leg 2 always lands in Bank 2.</p><p>Because the"
            " two endpoints lie in disjoint memory ranges, a key can <strong>never"
            " suffer a self-loop</strong> (<code>v1 == v2</code>, even for literal key"
            " <code>0</code>), odd-length cycles (1-cycles and 3-cycles) become"
            " structurally impossible, and the two banks can be sized asymmetrically to"
            " pin Bank 1 in fast CPU cache.</p>"
        ),
    },
    "r-hypergraph": {
        "eyebrow": "Graph Generalization · 3 Endpoints per Key",
        "title": "r-Uniform Hypergraph (3-Graph)",
        "html": (
            "<p>In a normal graph (<code>r = 2</code>), each edge connects 2 vertices."
            " In a <strong>3-uniform hypergraph</strong> (<code>r = 3</code>,"
            " introduced for hashing by <code>MWHC96</code> and used by"
            " <code>BDZ</code>, <code>GOV</code>, and <code>Xor Filters</code>), each"
            " key connects <strong>3</strong> hashed vertices <code>(h1(k), h2(k),"
            " h3(k))</code>.</p><p>Moving from 2 endpoints to 3 endpoints drops the"
            " required vertex ratio from <code>&gt; 2.00N</code> all the way down to"
            " <code>~1.23N</code> (saving space), at the cost of issuing <strong>3"
            " random memory loads per lookup</strong> instead of 2.</p>"
        ),
    },
    "acyclic": {
        "eyebrow": "Graph Property · Forest of Trees",
        "title": "Acyclic Graph (Loop-Free Forest)",
        "html": (
            "<p>A graph containing no closed loops (cycles). When keys form an acyclic"
            " 2-graph, every connected component is a tree: you can set each tree's"
            " root vertex to <code>0</code> and walk outward, choosing each child's"
            " value uniquely so <code>Assigned[parent] + Assigned[child] =="
            " target_id</code> without ever running into a conflicting constraint.</p>"
        ),
    },
    "2-core": {
        "eyebrow": "Peeling Obstruction · Why Solves Fail",
        "title": "2-Core of a Graph or Hypergraph",
        "html": (
            "<p>The subgraph left behind after you repeatedly strip away every vertex"
            " that has only 1 incident edge (leaves). Every surviving vertex in a"
            " non-empty 2-core has degree <code>&ge; 2</code>, meaning the remaining"
            " edges are locked in cycles (or overlapping hyperedge clusters) that"
            " greedy leaf-peeling cannot untangle.</p>"
        ),
    },
    "peeling": {
        "eyebrow": "Linear-Time Solver · Leaf Stripping",
        "title": "Greedy Degree-1 Peeling",
        "html": (
            "<p>An <code>O(V + E)</code> algorithm that finds vertices touched by only"
            " a single edge (degree 1), pushes that edge onto a stack, deletes it from"
            " its other endpoint(s), and repeats as neighbors drop to degree"
            " 1.</p><p>If all <code>N</code> edges are peeled, popping the stack in"
            " reverse assigns every key's free degree-1 vertex cleanly with zero matrix"
            " math.</p>"
        ),
    },
    "peeling-threshold": {
        "eyebrow": "Random Graph Phase Transition",
        "title": "Peeling / Acyclicity Threshold (c = V / N)",
        "html": (
            "<p>Sharp vertex-to-key ratios discovered in random graph"
            " theory:</p><ul><li><strong>Equal-bank bipartite graphs (<code>CHM92"
            "</code>):</strong>"
            " Must have <code>V &gt; 2.00N</code> to stay acyclic with constant"
            " probability (at <code>V = 2.09N</code>, the limiting probability is"
            " about 29%, given by <code>&radic;(1 -"
            " (2N/V)^2)</code>).</li><li><strong>Random 3-hypergraphs"
            " (<code>MWHC96</code>, <code>BDZ07</code>, <code>Xor"
            " Filter</code>):</strong> Peel with high probability above <code>V"
            " &approx; 1.23N</code> (and down to <code>~1.125N</code> with segmented"
            " spatial coupling in <code>Binary Fuse8</code> filters).</li></ul>"
        ),
    },
    "cyclomatic-number": {
        "eyebrow": "Graph Metric · Excess Cycle Count",
        "title": "Cyclomatic Number (\u03b2\u2081)",
        "html": (
            "<p>Counts how many independent cycles exist in a 2-graph: <code>&beta;_1 ="
            " E - V + C</code> (edges minus vertices plus connected components). An"
            " acyclic forest has <code>&beta;_1 = 0</code>. Measuring mean"
            " <code>&beta;_1</code> across random seeds tells us immediately whether a"
            " hash family is close to solving (<code>&beta;_1 &approx; 1..5</code>) or"
            " structurally trapped (<code>&beta;_1 &gt; 100</code>).</p>"
        ),
    },
    "self-loop": {
        "eyebrow": "Degenerate Edge · Immediate Retry",
        "title": "Self-Loop (v1 == v2)",
        "html": (
            "<p>Occurs in a non-bipartite graph when both hash legs map the same key to"
            " the exact same vertex (<code>h1(k) == h2(k)</code>), forming a 1-edge"
            " cycle that makes assignment impossible unless <code>2 * Assigned[v] =="
            " target_id</code>. Bipartite layouts eliminate self-loops by"
            " construction.</p>"
        ),
    },
    "orientability": {
        "eyebrow": "Cuckoo & ShockHash Threshold",
        "title": "1-Orientability (Pseudoforest)",
        "html": (
            "<p>A 2-graph is 1-orientable if every connected component contains"
            " <strong>at most one cycle</strong> (trees plus unicyclic components)."
            " The usual CHM solver accepts forests. Two-choice cuckoo hashing"
            " and ShockHash can also assign each edge in a unicyclic component"
            " to a distinct endpoint. Counting vertices alone cannot rule out"
            " a component with two cycles.</p>"
        ),
    },
    "erdos-renyi": {
        "eyebrow": "1960 Mathematical Foundation",
        "title": "Erd\u0151s-R\u00e9nyi Random Graph Phase Transition",
        "html": (
            "<p>Paul Erd\u0151s and Alfr\u00e9d R\u00e9nyi proved in 1960 that random"
            " graphs undergo an abrupt structural jump when average vertex degree"
            " passes <code>1</code> (that is, <code>E = V / 2</code>, or <code>V ="
            " 2N</code>): below the threshold the graph is almost surely a collection"
            " of small trees (plus at most a handful of short cycles), whereas past the"
            " threshold a dense cyclic giant component emerges immediately.</p>"
        ),
    },
    "xor-trick": {
        "eyebrow": "Pointer-Free Graph Representation",
        "title": 'Packed Incidence List ("The XOR Trick")',
        "html": (
            "<p>Replaces per-vertex linked lists of incident edges with just two"
            " integers per vertex: <code>(degree, xor_of_edges)</code>.</p><p>Because"
            " XOR is its own inverse (<code>x ^ y ^ y == x</code>), inserting an edge"
            " does <code>xor ^= edge; degree++;</code> and peeling an edge does"
            " <code>xor ^= edge; degree--;</code>. Whenever <code>degree == 1</code>,"
            " all previously peeled edges have cancelled to zero and <code>xor</code>"
            " holds the exact sole remaining edge ID, using fixed memory and zero"
            " pointers.</p>"
        ),
    },
    "modular-sum-incidence": {
        "eyebrow": "PerfectHash GPU Breakthrough · Graph.cu",
        "title": "Carry-Free Packed Modular-Sum Incidence ((Edge << 32) | 1)",
        "html": (
            "<p>GPU hardware lacks a single-instruction fused <code>atomicAdd(degree) +"
            " atomicXor(edge)</code>, forcing standard GPU peelers into slow 64-bit"
            " <code>atomicCAS</code> retry loops under contention.</p><p>PerfectHash"
            " packs <code>(uint64_t(Edge) &lt;&lt; 32) | 1ULL</code> into one 64-bit"
            " word and uses a single L2-accelerated <code>atomicAdd</code> on insert"
            " and <code>atomicSub</code> on peel. Addition in the upper 32 bits wraps"
            " modulo <code>2^32</code> without ever carrying into the lower 32 bits, so"
            " when the lower 32-bit degree hits <code>1</code>, the upper 32 bits"
            " expose the exact remaining edge ID with zero spin loops.</p>"
        ),
    },
    "universal-hashing": {
        "eyebrow": "Randomized Algorithms · Provable Collision Bounds",
        "title": "k-Universal Hash Family",
        "html": (
            "<p>Introduced by Carter and Wegman (1979): a family of seed-parameterized"
            " hash functions where, for <em>any</em> distinct keys chosen ahead of"
            " time, picking a random seed makes their hash outputs collide no more"
            " often than uniform random draws (<code>&le; 1 / M</code> for 2-universal"
            " families).</p><p>Crucially, universality protects against worst-case"
            " fixed key sets as long as the seed is chosen randomly"
            " <em>independently</em> of the keys.</p>"
        ),
    },
    "gf2-linear": {
        "eyebrow": "Algebraic Trap · Why Pure CRC32 Fails on Clustered Keys",
        "title": "GF(2) / F\u2082 Bitwise-XOR Linearity",
        "html": (
            '<p>In the two-element finite field <code>GF(2)</code> (where "addition" is'
            " bitwise <code>XOR</code>), a function <code>L</code> is linear if"
            " <code>L(a ^ b) == L(a) ^ L(b)</code>. Functions built purely from shifts,"
            " rotates, XORs, and <code>CRC32</code> polynomials are affine over"
            " <code>GF(2)</code>: for any four keys satisfying <code>k1 ^ k2 ^ k3 ^ k4"
            " == 0</code> (common in aligned struct/RVA tables), changing the seed"
            " cannot break linear dependencies, trapping 2-graphs in permanent"
            " cycles.</p>"
        ),
    },
    "f3-system": {
        "eyebrow": "Ternary Finite Field · Modulo-3 Equations",
        "title": "F\u2083 (Modulo-3) Linear Systems",
        "html": (
            "<p>To pick which of 3 hyperedge vertices <code>(h0(k), h1(k),"
            ' h2(k))</code> "owns" key <code>k</code> in a compact 3-hypergraph MPHF'
            " (<code>BDZ</code>, <code>GOV</code>), each key imposes an equation"
            " <code>(g[h0] + g[h1] + g[h2]) mod 3 == choice</code> over the 3-element"
            " field <code>F_3 = {0, 1, 2}</code>.</p>"
        ),
    },
    "xorsat": {
        "eyebrow": "Boolean Linear Equations",
        "title": "k-XORSAT (Random XOR Linear Systems)",
        "html": (
            "<p>A system of modulo-2 equations where each key constrains the XOR of"
            " <code>k</code> table slots: <code>A[h1(k)] ^ ... ^ A[hk(k)] =="
            " payload(k)</code>. Solvability of random <code>k</code>-XORSAT governs"
            " the exact space threshold of static retrieval tables (<code>GOV</code>,"
            " <code>VFunc</code>, <code>Ribbon</code>) and cuckoo load thresholds.</p>"
        ),
    },
    "gaussian-elimination": {
        "eyebrow": "Dense Matrix Solver · O(N^3) Bottleneck",
        "title": "Gaussian Elimination over Finite Fields",
        "html": (
            "<p>Standard row-reduction on a system of linear equations (just like"
            " high-school algebra, except row arithmetic runs modulo 2 via"
            " <code>XOR</code> or modulo 3). It can solve cyclic 2-cores beyond the"
            " greedy peeling threshold, reducing vertex count from <code>1.23N</code>"
            " toward <code>1.09N</code>, at the cost of superlinear <code>O(N^3)</code>"
            " matrix elimination unless sharded into small buckets.</p>"
        ),
    },
    "lazy-gaussian": {
        "eyebrow": "Structured Sparse Matrix Heuristic · GOV16",
        "title": "Structured / Lazy Gaussian Elimination",
        "html": (
            "<p>Originally developed for integer-factoring sieves and adapted to MPHFs"
            " by Genuzio, Ottaviano, and Vigna (2016): strips sparse equations and"
            " defers variable activation as long as possible so only a tiny dense core"
            " (~5% of variables) actually enters cubic bit-parallel Gaussian"
            " elimination.</p>"
        ),
    },
    "broadword-swar": {
        "eyebrow": "Bit-Parallel Arithmetic · SIMD Within A Register",
        "title": "Broadword Programming (SWAR)",
        "html": (
            "<p>Packing dozens of small fields (such as 64 binary <code>F_2</code> bits"
            " or 32 two-bit <code>F_3</code> values) inside ordinary 64-bit integer"
            " registers and operating on all lanes in parallel using bitwise logic and"
            " carry-guarded masks.</p>"
        ),
    },
    "additive-energy": {
        "eyebrow": "Structured-Key Pathology · Arithmetic Progressions",
        "title": "Additive Energy & Key Parallelograms",
        "html": (
            "<p>Counts quadruples of keys satisfying <code>k1 + k2 == k3 + k4</code>."
            " Real-world compiled function RVAs, symbol offsets, and strided IDs sit on"
            " regular grids (<code>+2</code>, <code>+4</code>, <code>+16</code> bytes),"
            " producing hundreds of billions to tens of trillions of additive"
            " quadruples (for example <code>2.41 &times; 10^11</code> in"
            " <code>HologramWorld-31016</code> and <code>8.83 &times; 10^13</code> in"
            " <code>msedge-283263</code>) vs. almost none in uniform random 32-bit"
            " integers.</p>"
        ),
    },
    "geometric-solve-bound": {
        "eyebrow": "Probabilistic Construction · Independent Seed Draws",
        "title": "Geometric Solve Distribution & N\u2089\u2089.\u2089% Bound",
        "html": (
            "<p>When each independent seed draw produces an acyclic 2-graph with"
            " probability <code>p</code>, the attempt index of the first solution"
            " follows a geometric distribution <code>Geom(p)</code>: expected draws"
            " <code>E[N] = 1 / p</code>, median draws <code>ceil(ln(0.5) / ln(1 -"
            " p)) &approx; 0.693 / p</code>, and the 99.9% certainty budget"
            " <code>N_99.9% = ceil(ln(0.001) / ln(1 - p)) &approx; 6.91 / p</code>."
            " Single-run attempt counts vary randomly around <code>1 / p</code>;"
            " reporting <code>p</code> and <code>N_99.9%</code> bounds the true"
            " worst-case compute budget.</p>"
        ),
    },
    "equal-sum-4cycle": {
        "eyebrow": "PerfectHash Algebraic Finding · Why 1-Mul Stalls",
        "title": "Equal-Sum 4-Cycles (K\u2082,\u2082)",
        "html": (
            "<p>Because modular multiplication distributes over addition (<code>s*k1 +"
            " s*k2 == s*k3 + s*k4 mod 2^32</code>), whenever two pairs of keys share"
            " the same sum and do not wrap across a bucket boundary, a single-multiply"
            " leg maps them to bins with identical bucket sums. Four keys can collide"
            " in opposite pairs across Bank 1 and Bank 2, forming a 4-edge loop"
            " (<code>K_{2,2}</code>). The rate depends on the key set and bank"
            " sizes. A right-xorshift before the multiply can reduce the number"
            " of these cycles on structured addresses.</p>"
        ),
    },
    "cross-ring-mixing": {
        "eyebrow": "Hash Algebra · Breaking Two Linearities at Once",
        "title": "Cross-Ring Non-Linearity (F\u2082 + Z/2\u00b3\u00b2Z)",
        "html": (
            "<p>Right-shift XOR <code>x ^ (x &gt;&gt; r)</code> is linear over bitwise"
            " <code>GF(2)</code>, while odd multiplication <code>x * s</code> is linear"
            " over modular integer arithmetic <code>Z / 2^32 Z</code>. Because carry"
            " propagation in multiplication is non-linear over <code>GF(2)</code> and"
            " bitwise XOR destroys additive carries in <code>Z / 2^32 Z</code>,"
            " alternating the two (<code>XorShiftMultiplyRX</code>) shatters algebraic"
            " structure in both worlds in just 3 scalar or SIMD instructions per"
            " leg.</p>"
        ),
    },
    "odd-multiplier": {
        "eyebrow": "Modular Arithmetic · Zero Information Loss",
        "title": "Odd Multiplier Invertibility (mod 2\u00b3\u00b2)",
        "html": (
            "<p>An even 32-bit seed <code>s = 2^t * m</code> shifts every product left"
            " by <code>t</code> bits and permanently destroys the top <code>t</code>"
            " bits of the input key (collapsing <code>2^t</code> distinct keys to the"
            " exact same product). Forcing <code>Seed |= 1u</code> guarantees"
            " <code>gcd(Seed, 2^32) == 1</code>, making multiplication a lossless"
            " permutation of all 4.29 billion 32-bit integers.</p>"
        ),
    },
    "fixed-point-80000000": {
        "eyebrow": "Subtle 32-Bit Corner Case",
        "title": "The 0x80000000 Odd-Multiplier Fixed Point",
        "html": (
            "<p>For <em>every</em> odd 32-bit integer <code>2k +"
            " 1</code>:</p><p><code>0x80000000 * (2k + 1) = 2^31 * 2k + 2^31 &equiv;"
            " 0x80000000 (mod 2^32)</code></p><p>Just like key <code>0</code>, key"
            " <code>0x80000000</code> is an invariant fixed point of every odd 32-bit"
            " multiply. On non-bipartite tables with equal shifts on both legs,"
            " escaping the resulting self-loop requires either bipartite banks,"
            " rotational/xorshift folding before multiplying, or singly-even seed"
            " alternation.</p>"
        ),
    },
    "avalanche": {
        "eyebrow": "Hash Quality · Bit Diffusion",
        "title": "Avalanche Effect",
        "html": (
            "<p>A mixer exhibits full avalanche when flipping any single input bit"
            " flips each output bit with ~50% probability. Note a critical quirk of"
            " integer multiplication <code>k * s (mod 2^32)</code>: carries travel"
            " strictly <strong>leftward (LSB to MSB)</strong>, so low input bits"
            " diffuse into high output bits, while high input bits <em>never</em>"
            " affect lower output bits without a right shift or rotate.</p>"
        ),
    },
    "arx": {
        "eyebrow": "Symmetric Crypto & Hash Design",
        "title": "ARX (Add-Rotate-XOR) Construction",
        "html": (
            "<p>Builds hash functions or ciphers exclusively out of modular"
            " <strong>A</strong>ddition (<code>+</code>), bitwise"
            " <strong>R</strong>otation (<code>rotl</code>/<code>rotr</code>), and"
            " bitwise <strong>X</strong>OR (<code>^</code>), avoiding lookup tables and"
            " hardware multipliers (used by Bob Jenkins' <code>lookup3</code>,"
            " <code>SipHash</code>, and ChaCha/BLAKE).</p>"
        ),
    },
    "prf": {
        "eyebrow": "Cryptographic Hash Guarantee",
        "title": "Keyed Pseudorandom Function (PRF)",
        "html": (
            "<p>A function parameterized by a secret key (such as 128-bit keyed"
            " <code>SipHash-2-4</code>) whose outputs are computationally"
            " indistinguishable from random even to an attacker who adaptively chooses"
            " inputs to try to force hash-bucket collisions (<em>hash-flooding"
            " DoS</em>).</p>"
        ),
    },
    "clmul": {
        "eyebrow": "Carry-Less Polynomial Math · PCLMULQDQ / PMULL",
        "title": "Carry-Less Multiplication (GF(2)[x])",
        "html": (
            "<p>Multiplies two 64-bit integers like binary polynomials where partial"
            " products are combined with <code>XOR</code> instead of carry-propagating"
            " addition (<code>_mm_clmulepi64_si128</code> on x86,"
            " <code>vmull_p64</code> on Arm). Used in <code>CLHash</code> and"
            " high-speed CRC/GCM hardware.</p>"
        ),
    },
    "weyl-sequence": {
        "eyebrow": "Equidistributed Stepping",
        "title": "Odd Additive Weyl Sequence",
        "html": (
            "<p>Stepping a 64-bit counter by a large odd constant close to <code>2^64 /"
            " &phi;</code> (<code>0x9e3779b97f4a7c15ULL</code>, as in"
            " <code>SplitMix64</code>) visits every 64-bit word exactly once before"
            " repeating and spreads nearby sequence indices evenly across the high"
            " bits.</p>"
        ),
    },
    "feistel-ctr": {
        "eyebrow": "Massively Parallel Randomness · Philox",
        "title": "Counter-Based Feistel Bijection",
        "html": (
            "<p>Instead of evolving sequential PRNG state <code>s_{i+1} ="
            " f(s_i)</code>, a counter-based generator like <code>Philox</code> applies"
            " a multi-round reversible Feistel cipher (built from wide"
            " <code>mulhi</code> + <code>mullo</code> products and XORs) directly to"
            " <code>(thread_id, attempt_id)</code>, allowing thousands of GPU threads"
            " to generate deterministic, independent seed streams with zero shared"
            " state.</p>"
        ),
    },
    "c2-sieve": {
        "eyebrow": "PerfectHash Seed Algebra",
        "title": "Sub-Poisson Pair-Collision Sieve (c\u2082) & Fixed-Seed1 Contraction",
        "html": (
            "<p>Counts pair collisions <code>c_2 = &sum; binom(count[b], 2)</code> for"
            " a single hash leg inside a cache-resident bucket histogram. Decoupled"
            " <code>O(K1 + K2)</code> screening across both legs (or symmetric"
            " Leg-1 screening for <code>MultiplyShiftRX</code>) raises"
            " <code>HologramWorld-31016</code> <code>MultiplyShiftRX</code> solve"
            " odds <strong>20.1x</strong> (<code>1 in 33,453 -&gt; 1 in"
            " 1,663</code>, <code>N_99.9% = 11,483</code>). At 283K keys,"
            " Fixed-<code>Seed1</code> collision contraction (<code>Chm02"
            " --UseFixedSeed1Contraction</code>) contracts a low-<code>Q_2</code>"
            " Leg-1 seed's colliding buckets into ~32K pairs to catch 4-cycles in"
            " ~1,830 pairs per candidate, sustaining <code>24.9M graphs/s</code> on"
            " 4x B200 to find 7 verified <code>msedge-283263</code> solutions"
            " (<strong>1 in 2.76 billion</strong>).</p>"
        ),
    },
    "fastrange": {
        "eyebrow": "Division-Free Range Reduction · Lemire 2019",
        "title": "FastRange32 / FastRange64 (Fixed-Point High Multiply)",
        "html": (
            "<p>Replaces slow integer modulus <code>hash % M</code> (~15 to 25 CPU"
            " cycles) with a single widening multiply and 32-bit shift:"
            " <code>uint32_t((uint64_t(hash) * uint64_t(M)) &gt;&gt; 32)</code> (~1 to"
            " 3 cycles). Treats <code>hash / 2^32</code> as a fraction in <code>[0,"
            " 1)</code> and scales it smoothly into <code>[0, M)</code>, eliminating 4x"
            " power-of-two memory jumps.</p>"
        ),
    },
    "skew-bucketing": {
        "eyebrow": "Heavy-First Placement · FCH -> PTHash -> CompactPilot",
        "title": "Non-Uniform Skewed Bucketing",
        "html": (
            "<p>Maps ~60% of keys into the first ~30% of buckets (making early buckets"
            " large and late buckets tiny 1- or 2-key buckets). Solving the heavy"
            " buckets first while the output table is mostly empty makes collision-free"
            " displacement easy, and placing tiny 1-key buckets at the end succeeds"
            " quickly even when 98%+ of slots are already full.</p>"
        ),
    },
    "pilot-byte": {
        "eyebrow": "Bucket Seed · 1 Byte per Bucket",
        "title": "Bucket Pilot / Displacement Seed",
        "html": (
            "<p>In modern bucket-placement MPHFs (<code>PTHash</code>,"
            " <code>PHOBIC</code>, <code>PtrHash</code>, <code>CompactPilot</code>),"
            " keys are grouped into small buckets of ~3 to 8 keys, and the solver finds"
            " a small integer <code>p</code> (the <em>pilot</em>) for each bucket so"
            " that mixing <code>p</code> with every key in that bucket lands all of"
            " them on unoccupied slots.</p><p>Keeping pilots as uncompressed 8-bit"
            " <code>uint8_t</code> bytes (<code>0..255</code>) avoids variable-width"
            " bit decoding on the hot query path.</p>"
        ),
    },
    "cuckoo-eviction": {
        "eyebrow": "Collision Resolution by Displacement",
        "title": "Cuckoo Eviction Chain",
        "html": (
            "<p>Named after cuckoo birds pushing eggs out of nests: when all candidate"
            " placements (for example, all 256 8-bit pilot values <code>0..255</code>"
            " in <code>PtrHash</code> or <code>CompactPilot</code>) collide with"
            " already placed buckets, the solver picks a pilot that displaces the"
            " lightest existing victim bucket and recursively re-places that victim"
            " elsewhere.</p>"
        ),
    },
    "no-cuckoo-eviction": {
        "eyebrow": "Greedy Bucket Placement vs. Cuckoo Displacement",
        "title": "Greedy Placement Without Cuckoo Eviction",
        "html": (
            "<p>Once a bucket claims its output slots, later buckets are never allowed"
            " to kick out (evict) an already placed bucket and must search strictly"
            " among remaining empty slots (called <em>evacuation-free</em> placement in"
            " the <code>PHOBIC</code> paper).</p><p>Disabling eviction avoids multi-key"
            " GPU write races, at the cost of brute-force scanning thousands of wide"
            " pilot candidates as the table fills past 95% occupancy instead of"
            " keeping pilots within a single <code>uint8_t</code> byte.</p>"
        ),
    },
    "injective-projection": {
        "eyebrow": "One-to-One Key Narrowing vs. Lossy Pre-Hashing",
        "title": "Injective vs. Non-Injective Key Projection",
        "html": (
            "<p>An <strong>injective</strong> (one-to-one) function guarantees that"
            " two distinct input keys <em>never</em> map to the same output value:"
            " whenever <code>k1 != k2</code>, <code>f(k1) != f(k2)</code>. Extracting"
            " a verified 32-bit critical-bit subset via <code>PEXT</code> or"
            " <code>SVE2 BEXT</code> is strictly injective on your static key"
            " set.</p><p>A <strong>non-injective</strong> (many-to-one) projection"
            " folds or hashes wide 64/128-bit keys into 32 bits without guaranteeing"
            " uniqueness. By the birthday bound, hashing just <code>100,000</code>"
            " keys into 32 bits has a <code>&gt;68%</code> chance that two keys"
            " collide into the exact same 32-bit integer <em>before</em> graph solving"
            " begins, making a 32-bit perfect hash impossible without drawing a new"
            " pre-hash seed or keeping full 64/128-bit verification keys.</p>"
        ),
    },
    "sroa-mem2reg": {
        "eyebrow": "Compiler & CUDA Register Promotion · SROA / mem2reg",
        "title": "Scalar Replacement of Aggregates (SROA) & mem2reg",
        "html": (
            "<p>In LLVM, GCC, and NVIDIA's <code>NVVM</code>/<code>ptxas</code>"
            " backends, <strong>SROA</strong> splits stack-allocated structs and"
            " small fixed-width arrays (<code>alloca</code>) into individual scalar or"
            " vector fields, and <strong><code>mem2reg</code></strong> promotes those"
            " fields directly into SSA CPU vector registers (<code>ZMM</code> /"
            " <code>V0..V31</code>) or GPU per-thread VGPRs (<code>R0..R255</code>)"
            " with zero stack memory traffic.</p><p>Crossing an opaque C shared-library"
            " or function-pointer boundary defeats <code>mem2reg</code> across caller"
            " and callee, whereas inline C++23/Rust headers and header-only CUDA"
            " <code>__forceinline__ device_view</code> handles let the optimizer keep"
            " keys, table descriptors, and returned slots 100% register-resident"
            " (avoiding catastrophic GPU <code>.local</code> stack spills to HBM).</p>"
        ),
    },
    "irregular-cuckoo": {
        "eyebrow": "SicHash Mixed-Choice Cuckoo",
        "title": "Irregular / Multi-Choice Cuckoo Tables",
        "html": (
            "<p>Assigns some fraction of keys 4 hash choices, others 6, and others 8"
            " choices (storing a tiny 1-to-3-bit choice index per key via"
            " <code>BuRR</code> retrieval) so the cuckoo table packs to ~97% load"
            " factor without huge displacement pilots.</p>"
        ),
    },
    "rank-select": {
        "eyebrow": "Succinct Bitvector Primitive · Bitset -> Dense [0, N) Index",
        "title": "Interleaved Rank & Select Bitvectors (rank9 / POPPY)",
        "html": (
            "<p>On an uncompressed bit array <code>B[0..U)</code> containing"
            " <code>N</code> ones, <code>rank1(x)</code> counts how many ones appear"
            " strictly before position <code>x</code> (mapping every set bit to a"
            " unique dense index in <code>[0, N)</code>), while"
            " <code>select1(r)</code> locates the <code>r</code>-th set"
            " bit.</p><p>Interleaving cumulative prefix popcounts in two-word or"
            " cache-line-aligned headers (<code>rank9</code> at +25% space,"
            " <code>POPPY</code> at +3.2% space) evaluates <code>rank1(x)</code> in"
            " constant time via hardware <code>POPCNT</code>. Over an"
            " <code>O(N)</code> non-minimal perfect-hash occupancy bitmap"
            " (<code>BDZ</code>, <code>BBHash</code>) this costs <code>O(N)</code>"
            " bits; over a raw <code>2^p</code> key-span bitmap it costs"
            " <code>O(2^p)</code> bits regardless of <code>N</code>.</p>"
        ),
    },
    "elias-fano": {
        "eyebrow": "Succinct Data Structure · Monotone Integer Array",
        "title": "Elias-Fano Monotone Representation",
        "html": (
            "<p>Compresses a sorted sequence of <code>m</code> integers in <code>[0,"
            " U)</code> into roughly <code>m * (2 + log2(U / m))</code> bits by storing"
            " the low bits densely in a flat packed array and encoding the high-bit"
            " deltas in unary inside a bitvector queried with constant-time bit-select"
            " instructions.</p><p>Used by <code>RecSplit</code>, <code>PTHash</code>,"
            " and <code>PtrHash</code>; PerfectHash <code>CompactPilot</code> instead"
            " uses a flat <code>uint32_t Remap[]</code> array (~1% overflow slots) to"
            " eliminate bit-scan rank/select branches on GPUs and SIMD JITs.</p>"
        ),
    },
    "golomb-rice": {
        "eyebrow": "Geometric Integer Compression",
        "title": "Golomb-Rice Variable-Length Coding",
        "html": (
            "<p>Splits each non-negative integer into a fixed-width low binary"
            " remainder and a variable-length unary quotient (<code>q</code> ones"
            " followed by a zero). Optimal when values follow a geometric distribution"
            " (like brute-force splitting seeds in <code>RecSplit</code> or bucket"
            " pilots in <code>PHOBIC</code>), at the cost of variable-offset bit"
            " decoding at query time.</p>"
        ),
    },
    "interleaved-coding": {
        "eyebrow": "PHOBIC Compression Trick · ESA 2024",
        "title": "Interleaved Pilot Coding",
        "html": (
            "<p>Because early buckets in a skewed MPHF are larger than late buckets,"
            " pilot magnitudes grow systematically from front to back."
            " <code>PHOBIC</code> interleaves bucket indices modulo <code>k</code>"
            " partitions so every compressed stream sees the same stationary pilot"
            " distribution, shaving ~0.15 to 0.25 bits/key over single-dictionary"
            " <code>PTHash</code>.</p>"
        ),
    },
    "recursive-splitting": {
        "eyebrow": "RecSplit Tree Construction · 1.56 bits/key",
        "title": "Recursive Binary Splitting + Leaf Brute-Force",
        "html": (
            "<p>Hashes keys into buckets of ~100 to 2,000 keys, then repeatedly"
            " searches by brute force for a hash seed that splits the set evenly in"
            " half down a small tree until leaves hold only ~8 to 16 keys, where a"
            " final brute-force seed maps those leaf keys bijectively into <code>[0,"
            " leaf_size)</code>.</p>"
        ),
    },
    "learned-spline": {
        "eyebrow": "Piecewise-Linear CDF Approximation",
        "title": "Learned Piecewise-Linear / PGM Spline Model",
        "html": (
            "<p>Approximates the cumulative distribution function (<code>rank &approx;"
            " slope * key + intercept</code>) of sorted keys using compact linear"
            " segments, mapping keys into small local buckets whose remaining"
            " collisions are resolved by tiny auxiliary MPHFs (as in"
            " <code>LeMonHash</code>).</p>"
        ),
    },
    "epsilon-sharding": {
        "eyebrow": "Trillion-Key Scaling · Vigna 2025/2026",
        "title": "\u03b5-Cost Sharding (VFunc / sux-rs)",
        "html": (
            "<p>Partitions massive key sets into independent shards and absorbs"
            " shard-size variance with an asymptotically negligible"
            " <code>&epsilon;</code> space overhead, allowing linear-system and"
            " hypergraph static functions (<code>VFunc</code>) to scale to billions or"
            " trillions of keys with auto-vectorizable fixed-stride inner loops.</p>"
        ),
    },
    "rotated-layout": {
        "eyebrow": "Bit-Parallel Window Search · PHastR 2026",
        "title": "Rotated Seed Window Layout (PHast / PHastR)",
        "html": (
            "<p>Evaluates small fixed-width bucket seeds over overlapping rotated slot"
            " windows using bit-parallel word masks, avoiding cuckoo eviction chains"
            " during multi-core construction while keeping queries to ~2 bits/key and"
            " ~3 ns/key streamed throughput.</p>"
        ),
    },
    "consensus-coding": {
        "eyebrow": "Approaching 1.4427 bpk · ESA 2025",
        "title": "Combined Seed Search & Consensus Encoding",
        "html": (
            "<p>Instead of greedily picking the first valid seed at each node of a"
            " splitting tree and encoding variable-width integers afterward,"
            " <code>Consensus</code> backs up and searches jointly over fixed-width"
            " concatenated seed prefixes, reaching within <strong>0.1%</strong> of the"
            " <code>1.4427 bits/key</code> theoretical lower bound.</p>"
        ),
    },
    "ribbon-system": {
        "eyebrow": "Banded Boolean Matrix · Ribbon & BuRR",
        "title": "Ribbon (Rapid Incremental Boolean Banding ON-the-fly)",
        "html": (
            "<p>Maps each key to a narrow contiguous 64- or 128-bit sliding ribbon"
            " window inside a Boolean linear system rather than 3 distant random"
            " positions. Because all non-zeros lie in a tight diagonal band, on-the-fly"
            " Gaussian elimination runs in linear <code>O(N)</code> time and high cache"
            " locality.</p>"
        ),
    },
    "reciprocal-throughput": {
        "eyebrow": "Benchmarking Nuance · Pipelined Independent Queries",
        "title": "Reciprocal Throughput (Independent Batch ns/key)",
        "html": (
            "<p>Wall time divided by query count when looking up an array of"
            " <em>independent</em> keys. Modern out-of-order CPUs keep 10 to 20+ cache"
            " loads and multiple SIMD vector lanes in flight simultaneously, so"
            " reciprocal throughput can drop below <strong>0.5 ns/key (~2"
            " cycles/key)</strong> even though any single load takes 4 to 40+ cycles"
            " end-to-end.</p>"
        ),
    },
    "dependent-chain": {
        "eyebrow": "Benchmarking Nuance · True Serial Turnaround",
        "title": "Answer-Dependent Pointer-Chase Latency (ns/step)",
        "html": (
            "<p>Feeds the returned slot/ID of lookup <code>i</code> into the array"
            " index that selects query key <code>i + 1</code>. Because the CPU cannot"
            " even compute the address of the next key until the current lookup"
            " finishes completely, memory-level parallelism collapses to one lookup at"
            " a time, exposing true cache/DRAM turnaround latency (and heavily"
            " penalizing structures that require an extra <code>Perm[slot]</code>"
            " indirection).</p>"
        ),
    },
    "mlp-mshr": {
        "eyebrow": "Out-of-Order Memory Subsystem",
        "title": "Memory-Level Parallelism (MLP) & MSHRs",
        "html": (
            "<p><strong>MLP</strong> is the number of cache/DRAM misses a CPU core"
            " overlaps concurrently, tracked in hardware <strong>Miss Status Holding"
            " Registers (MSHRs)</strong> (typically 12 to 24 per core). Because a"
            " <code>Chm01</code> lookup computes <code>v1</code> and <code>v2</code>"
            " independently with zero branches, both loads enter MSHRs together; deep"
            " software prefetching (<code>D32</code>) fills all available MSHRs across"
            " consecutive batch items.</p>"
        ),
    },
    "simd-lanes": {
        "eyebrow": "Vector Processing · 4 to 16 Keys per Instruction",
        "title": "SIMD Vectorization (AVX2, AVX-512, NEON, SVE2, WASM SIMD128)",
        "html": (
            "<p><strong>Single Instruction, Multiple Data</strong> executes the same"
            " integer multiply, shift, or XOR across 4 (128-bit NEON / SSE / WASM"
            " <code>v128</code>), 8 (256-bit AVX2), or 16 (512-bit AVX-512) 32-bit keys"
            " in one clock cycle. Note that variable per-lane bit rotations require 3"
            " emulated vector ops on ISAs without hardware vector rotate, whereas"
            " constant immediate shifts + XOR (<code>XorShiftMultiplyRX</code>) lower"
            " 1-to-1 everywhere.</p>"
        ),
    },
    "l1d-set-conflict": {
        "eyebrow": "Cache Geometry · Power-of-Two Aliasing",
        "title": "L1 Data Cache Set-Associativity Conflict",
        "html": (
            "<p>A typical <code>32 KiB</code> 8-way L1d cache has 64 sets indexed by"
            " virtual/physical address bits <code>[11:6]</code> (repeating every"
            " <code>4,096</code> bytes). If Bank 1 and Bank 2 both start on 4 KiB page"
            " boundaries, low indices in both banks compete for the exact same L1d sets"
            " while leaving adjacent sets underutilized.</p>"
        ),
    },
    "utag-way-predictor": {
        "eyebrow": "Silicon Microarchitecture · AMD Zen 4 / Zen 5 L1d",
        "title": "Linear-Address L1d Way Predictor (uTag)",
        "html": (
            "<p>Some AMD processors use a short virtual-address tag to predict a"
            " cache way. Addresses that share both set and tag may contend. Moving"
            " a"
            " bank changes the alignment, but timing alone cannot identify the"
            " predictor as the cause.</p>"
        ),
    },
    "dtlb-reach": {
        "eyebrow": "Virtual Memory Translation Bottleneck",
        "title": "DTLB (Data Translation Lookaside Buffer) Reach",
        "html": (
            "<p>Every virtual memory load must translate its virtual page number to a"
            " physical page via the <strong>DTLB</strong>. With standard <code>4"
            " KiB</code> pages, a 64-entry L1 DTLB covers only <code>256 KiB</code> and"
            " a 2,048-entry L2 DTLB covers <code>8 MiB</code>; random accesses across a"
            " 40 MiB array trigger expensive multi-level page-table walks on almost"
            " every lookup unless backed by <code>64 KiB</code> or <code>2 MiB</code>"
            " large pages.</p>"
        ),
    },
    "huge-pages": {
        "eyebrow": "OS Virtual Memory · 2 MiB / 64 KiB Pages",
        "title": "Large / Huge Pages (MAP_HUGETLB, THP, MEM_LARGE_PAGES)",
        "html": (
            "<p>Backing large vertex arrays with <code>2 MiB</code> huge pages (or"
            " Arm64's native <code>64 KiB</code> base pages on NVIDIA Grace) expands L2"
            " DTLB reach from ~8 MiB to several gigabytes, turning page-walk stalls on"
            " 1M to 50M-key tables into single-cycle TLB hits.</p>"
        ),
    },
    "3d-vcache": {
        "eyebrow": "Asymmetric Multi-CCD Silicon · Ryzen X3D",
        "title": "3D V-Cache Asymmetric L3 CCD Steering",
        "html": (
            "<p>Dual-chiplet AMD X3D processors pair a <strong>96 MiB 3D-stacked"
            " L3</strong> chiplet (CCD0) with a higher-clocked <strong>32 MiB"
            " L3</strong> frequency chiplet (CCD1). Tables under ~1 MiB run faster on"
            " the higher-frequency CCD1, whereas 2M to 10M-key <code>Chm01</code>"
            " tables (<code>16-80 MiB</code>) run up to <strong>2.5x faster</strong>"
            " when steered onto CCD0's 96 MiB L3 cache instead of spilling to DRAM.</p>"
        ),
    },
    "pext-bext": {
        "eyebrow": "Hardware Bit-Gather Instructions",
        "title": "BMI2 PEXT (x86-64) & Armv9 SVE2 BEXT",
        "html": (
            "<p><strong>Parallel Bits Extract</strong> takes a 64-bit key and a 64-bit"
            " bitmask of informative bit positions and packs only the selected bits"
            " contiguously into the low bits in constant time (3 cycles on Intel/AMD"
            " Zen 3+ via <code>_pext_u64</code>; 4-vector unrolled SIMD via"
            " <code>svbext_u64</code> on Armv9 SVE2 processors such as NVIDIA Grace and"
            " Cortex-X925).</p>"
        ),
    },
    "crit-bit": {
        "eyebrow": "Injective Key Projection · 64/128-Bit -> 32-Bit",
        "title": "Injective Varying-Bit / Crit-Bit Downsizing",
        "html": (
            "<p>Many real 64-bit or 128-bit key sets (pointers, timestamps, asset"
            " GUIDs, IPv6 prefixes) vary in fewer than 32 distinguishing bit positions."
            " Finding a minimal mask of distinguishing bits (and fusing contiguous"
            " runs) compresses wide keys losslessly into distinct 32-bit integers"
            " before solving a fast 32-bit perfect hash.</p>"
        ),
    },
    "btb-icache": {
        "eyebrow": "CPU Frontend Pitfall in Runtime JITs",
        "title": "Branch Target Buffer (BTB) & I-Cache Page Aliasing",
        "html": (
            "<p>Repeatedly <code>munmap</code>-ing and re-allocating JIT machine code"
            " at the exact same virtual address forces Arm/x86 instruction caches,"
            " ITLBs, and branch predictors to flush and re-train (causing an 18.4x"
            " slowdown on Cortex-X925 until PerfectHash added a 2,048-slot,"
            " 17-page-stride rotating virtual-address hint ring).</p>"
        ),
    },
    "aot-vs-jit": {
        "eyebrow": "Deployment Lifecycle · Compile-Time vs. Runtime",
        "title": "Ahead-of-Time (AOT) Codegen vs. Online Runtime JIT",
        "html": (
            "<p><strong>AOT codegen</strong> runs offline at build time and writes"
            " standalone C/C++/Rust/Verilog source files with seeds and table arrays"
            " baked in as compile-time constants. <strong>Online JIT</strong> solves a"
            " key set discovered at runtime in memory and emits native machine code on"
            " the fly in microseconds without shelling out to GCC/Clang.</p>"
        ),
    },
    "rawdog-jit": {
        "eyebrow": "PerfectHash Zero-Dependency Micro-JIT",
        "title": "RawDog Machine-Code / WASM / PTX Emitter",
        "html": (
            "<p>PerfectHash's freestanding ~3K-line C binary code generator that emits"
            " immediate-specialized x86-64 (Scalar, SSE4.1, AVX2, AVX-512), Arm64"
            " (Scalar, NEON, SVE2), WebAssembly (<code>SIMD128</code>"
            " <code>.wasm</code> modules), and CUDA PTX kernels directly into memory in"
            " <strong>15 to 58 &mu;s</strong> (24x to 400x faster than spinning up LLVM"
            " OrcJIT or NVRTC).</p>"
        ),
    },
    "wasm-simd128": {
        "eyebrow": "Portable Browser & Edge Vectorization",
        "title": "WebAssembly SIMD128 & W^X-Safe Module Synthesis",
        "html": (
            "<p>Modern mobile and desktop browsers (iOS Safari WebKit, Android Chrome"
            " V8, Firefox SpiderMonkey) forbid raw user-space"
            " <code>mmap(PROT_EXEC)</code> pages, yet compile valid <code>.wasm</code>"
            " modules containing 128-bit <code>v128</code> vector ops directly to"
            " native Arm64 NEON or x86 AVX in under a millisecond.</p>"
        ),
    },
    "d32-prefetch": {
        "eyebrow": "Hiding DRAM Latency · 32 Keys Ahead",
        "title": "3-Stage Software-Pipelined Ring Prefetching (D32)",
        "html": (
            "<p>On 50M-key tables (~200 to 400 MiB) that spill to DRAM (~80 to 100 ns"
            " per miss), issuing a load right when you need it stalls the core. A"
            " 3-stage ring buffer hashes key <code>i + 32</code> and prefetches its"
            " pilot/vertex cache line, resolves slot <code>i + 16</code> and prefetches"
            " <code>OrderedKeys[slot]</code>, and verifies key <code>i</code> once both"
            " cache lines have arrived in L1 cache.</p>"
        ),
    },
    "tag8-filter": {
        "eyebrow": "Miss Acceleration · 1-Byte Quotient Fingerprint",
        "title": "Tag8 1-Byte Miss Filter",
        "html": (
            "<p>Stores a compact 1-byte hash tag per slot alongside the MPHF index. On"
            " workloads with heavy negative queries (for example 95% misses), 255 out"
            " of 256 non-members are rejected immediately from the L2/L3-resident tag"
            " array without ever fetching the cold 8- or 16-byte key from DRAM.</p>"
        ),
    },
    "tree-color-invariance": {
        "eyebrow": "Graph Search Pitfall · Why Value Histograms Mislead",
        "title": "Bipartite Tree-Coloring Shift (+t / -t) & Zero-Read Blindness",
        "html": (
            "<p>Adding <code>+t</code> to every Bank-1 vertex in a connected tree and"
            " <code>-t</code> to every Bank-2 vertex leaves <code>Assigned[v1] +"
            " Assigned[v2]</code> 100% unchanged and touches the exact same hardware"
            " cache lines at runtime, yet can flip which vertices hold <code>0</code>"
            " vs. non-zero values. Scoring cache locality directly on"
            " <code>VertexPairs</code> endpoints (instead of non-zero"
            " <code>Assigned[]</code> entries) makes locality search mathematically"
            " invariant to root choice.</p>"
        ),
    },
    "warp-divergence": {
        "eyebrow": "GPU SIMT Execution Model · 32 Threads in Lockstep",
        "title": "CUDA Warp Divergence",
        "html": (
            "<p>NVIDIA GPUs execute threads in groups of 32 called"
            " <strong>warps</strong>. If thread 0 needs 2 loop iterations (or tree"
            " steps in <code>RecSplit</code>) while thread 17 needs 14 steps, all 32"
            " lanes remain tied up until the slowest lane finishes. Branchless"
            " fixed-instruction lookups (<code>Chm02</code> and <code>CompactPilot"
            " device_view</code>) run with zero warp divergence.</p>"
        ),
    },
    "32b-sector": {
        "eyebrow": "GPU Memory Coalescing Granularity",
        "title": "32-Byte GDDR / HBM Memory Sector",
        "html": (
            "<p>While CPUs fetch memory in 64-byte cache lines, NVIDIA GPU L1/L2 caches"
            " and HBM/GDDR7 controllers fetch memory at <strong>32-byte sector</strong>"
            " granularity (four sectors per 128-byte cache line). Minimizing distinct"
            " 32-byte sectors touched across a warp directly increases effective GPU"
            " probe bandwidth.</p>"
        ),
    },
    "l2-rop-atomic": {
        "eyebrow": "Hardware-Accelerated GPU Atomics",
        "title": "L2 Cache Atomic Reduction Operations (ROP)",
        "html": (
            "<p>Modern Hopper and Blackwell GPUs execute 64-bit integer"
            " <code>atomicAdd</code> and <code>atomicMin</code> directly inside the L2"
            " cache partition controllers in a single fire-and-forget transaction,"
            " achieving 30x to 65x higher contended throughput than SM-side"
            " load/compare-and-swap (<code>atomicCAS</code>) retry loops.</p>"
        ),
    },
    "cooperative-grid": {
        "eyebrow": "CUDA Grid Synchronization · Single-CTA Tail",
        "title": "CUDA Cooperative Grid Sync & Single-CTA Tail Handoff",
        "html": (
            "<p><code>cooperative_groups::grid_group::sync()</code> synchronizes all"
            " thread blocks across an entire GPU without returning to the CPU between"
            " peeling rounds. Once the remaining active frontier shrinks below 256"
            " vertices, retiring all blocks except Block 0 replaces device-wide grid"
            " barriers with fast on-SM <code>__syncthreads()</code>.</p>"
        ),
    },
    "dual-atomicmin": {
        "eyebrow": "PilotMphfCuda Transactional Cuckoo Protocol",
        "title": "Snapshot Propose-Commit with Dual-Domain atomicMin",
        "html": (
            "<p>Parallelizing bucket-cuckoo MPHF eviction naively corrupts tables when"
            " two threads simultaneously evict different keys out of the <em>same</em>"
            " multi-slot victim bucket. In <code>PilotMphfCuda</code>, threads propose"
            " moves against a read-only round snapshot and compete via"
            " <code>atomicMin</code> across <strong>both</strong> target output slots"
            " and whole victim bucket IDs, committing a pilot only if it wins every"
            " slot and victim claim atomically.</p>"
        ),
    },
    "smem-cp-async": {
        "eyebrow": "On-Chip GPU Scratchpad Staging",
        "title": "Shared Memory (__shared__) & cp.async Staging",
        "html": (
            "<p>Each GPU Streaming Multiprocessor has ultra-fast on-chip <strong>shared"
            " memory</strong> (~100 to 228 KiB per SM). Staging compact <code>~2.67"
            " bits/key</code> pilot tables (fitting ~250K+ keys per SM) or"
            " <code>Chm02</code> tables into shared memory via asynchronous"
            " <code>cp.async</code> transfers lets GPU join kernels probe at hundreds"
            " of billions of lookups per second without HBM traffic.</p>"
        ),
    },
    "nvrtc-vs-ptx": {
        "eyebrow": "GPU Runtime Compilation Latency",
        "title": "CUDA NVRTC vs. Direct PTX / Precompiled Descriptor",
        "html": (
            "<p>NVRTC compiles CUDA C++. RawDog emits PTX directly, leaving the"
            " driver to generate machine code. A cache hit measures reuse of a"
            " previous compilation. An offline cubin already contains machine"
            " code.</p>"
        ),
    },
    "device-view": {
        "eyebrow": "Zero-Copy Header-Only GPU Handle",
        "title": "perfecthash::cuda::device_view / static_mphf_ref",
        "html": (
            "<p>A trivially copyable C++17 GPU descriptor struct passed by value into"
            " your own CUDA kernels (modeled ergonomically after"
            " <code>cuco::static_map::ref</code>) so device threads call"
            " <code>view.lookup(key)</code> or <code>view.find(key)</code> inline"
            " without separate kernel launches or PCIe copies.</p>"
        ),
    },
    "ii1-bram": {
        "eyebrow": "FPGA / ASIC Hardware Synthesis",
        "title": "Initiation Interval II = 1 & Dual-Bank BRAM / LUT6 RTL",
        "html": (
            "<p>In hardware pipelines (SystemVerilog / FPGA), <code>II = 1</code> means"
            " the circuit accepts a brand-new lookup key on <strong>every single clock"
            " cycle</strong> with deterministic fixed latency and zero stall"
            " backpressure. Bipartite <code>Chm01</code> maps Bank 1 and Bank 2 onto"
            " two independent on-chip Block RAMs (or combinatorial <code>LUT6</code>"
            " logic) for guaranteed 1-lookup/cycle throughput.</p>"
        ),
    },
    "xdp-verifier": {
        "eyebrow": "In-Kernel Packet Filtering · Linux eBPF / XDP",
        "title": "Linux eBPF / XDP Static Verifier Safety",
        "html": (
            "<p>The Linux kernel's eBPF verifier rejects packet-processing programs"
            " with unbounded collision-probing loops. Because a PerfectHash lookup"
            " executes a fixed, loop-free sequence of arithmetic ops and two array"
            " bounds-checked reads (~615 verified instructions), it passes the XDP"
            " verifier unconditionally for line-rate packet steering.</p>"
        ),
    },
    "mmap-sidecar": {
        "eyebrow": "Zero-Deserialization Instant Startup",
        "title": "Memory-Mapped (mmap) Binary Sidecar (K = \u221e)",
        "html": (
            "<p>Because PerfectHash tables are flat pointer-free arrays + a small fixed"
            " header, saving a table next to a Parquet column file or inside an ELF"
            " <code>.ph.hash</code> section lets future processes <code>mmap()</code>"
            " and query it immediately with <strong>zero runtime construction or"
            " parsing</strong>.</p>"
        ),
    },
    "openalex-citations": {
        "eyebrow": "External Bibliometric Metric · OpenAlex Snapshot",
        "title": "Tracked Academic Citation Count (OpenAlex)",
        "html": (
            "<p>Each OpenAlex count belongs to one indexed work at the snapshot"
            " date. Groups list sources separately. Edition labels identify"
            " reprints"
            " and merged journal records. An absent count is unknown. Codebase"
            " labels identify software.</p>"
        ),
    },
    "col-system": {
        "eyebrow": "Column Guide · Evaluated Implementation",
        "title": "System / Data Structure Implementation",
        "html": (
            "<p>Each system names a library and configuration. Teal marks"
            " PerfectHash. Compare matching workloads, revisions and build"
            " boundaries. Compilers, operating systems and library versions"
            " can vary across platforms and studies.</p>"
        ),
    },
    "col-space-bpk": {
        "eyebrow": "Column Guide · Lower Is Smaller",
        "title": "Memory Footprint in Bits per Key (bpk)",
        "html": (
            "<p>Total resident lookup-structure bits divided by the number of stored"
            " keys <code>N</code> (<code>8.0 bpk = 1 byte/key</code>; <code>32.0 bpk ="
            " 4 bytes/key</code>). <strong>Lower is smaller.</strong></p><p>Compare"
            " memory strictly within the same lookup category: a <code>Minimal Slot"
            " (0..N-1)</code> MPHF (<code>~2.0 to 2.8 bpk</code>) does not store caller"
            " IDs or keys, whereas a <code>Caller-Chosen ID</code> table (<code>~34 to"
            " 67 bpk</code>) encodes a 16- or 32-bit target value per key, and a"
            " <code>Verified Exact Map</code> (<code>~67 to 122 bpk</code>) also stores"
            " full keys to reject non-members.</p>"
        ),
    },
    "col-hardware": {
        "eyebrow": "Column Guide · Execution Platform",
        "title": "Measured Processor or GPU Architecture",
        "html": (
            "<p>Each CPU run uses one worker. Apple M1 had no hard pin."
            " WSL2 pins refer to virtual CPUs. Hybrid-core and V-Cache placement"
            " are unverified. Workstation and datacenter GB300 measurements use"
            " different environments. Keep H100 PCIe and HBM3 samples separate.</p>"
        ),
    },
    "col-batch-ns": {
        "eyebrow": "Column Guide · Independent Probes",
        "title": "Batch Lookup Time and GPU Throughput",
        "html": (
            "<p>Elapsed time divided by the number of queries. Consecutive queries"
            " are independent so memory accesses can overlap. On a GPU,"
            " <code>0.01 ns/key</code> corresponds to <code>100 Gprobes/s</code>"
            " across the device. Compare the same input, miss rate and output.</p>"
        ),
    },
    "col-chain-ns": {
        "eyebrow": "Column Guide · Lower Is Faster (Heat-Mapped per CPU)",
        "title": "Serial Pointer-Chase Latency (ns / step)",
        "html": (
            "<p>Each step feeds the returned ID/slot of lookup <code>i</code> into the"
            " index selecting query key <code>i + 1</code>. <strong>Lower is"
            " faster.</strong></p><p>Because the CPU cannot start lookup <code>i +"
            " 1</code> until lookup <code>i</code> completes, pipelining and"
            " prefetching cannot hide cache latency. This column exposes true"
            " single-query turnaround latency and the cost of any extra"
            " <code>Perm[slot]</code> indirection hop.</p>"
        ),
    },
    "col-cycles": {
        "eyebrow": "Column Guide · Lower Is More Efficient",
        "title": "Hardware CPU Cycles per Batch Lookup",
        "html": (
            "<p>User-mode hardware core clock cycles expended per independent batch"
            " lookup on that processor. <strong>Lower is better</strong> and normalizes"
            " away turbo-clock frequency differences across x86-64 and Armv9 cores.</p>"
        ),
    },
    "col-build-rate": {
        "eyebrow": "Column Guide · Higher Is Faster Construction",
        "title": "Table Construction Throughput (Mkeys / s)",
        "html": (
            "<p>Millions of keys processed per second in the indicated phase."
            " E1 and P4 exclude code generation and side layouts. GPU solve,"
            " resident build, host return, export and full setup have distinct"
            " time boundaries. Compare only like phases.</p>"
        ),
    },
    "col-fpr": {
        "eyebrow": "Column Guide · Approximate Membership",
        "title": "Observed False Positives (%)",
        "html": (
            "<p>Percentage of absent keys reported as present. The twelve new"
            " platforms checked 100,000 disjoint negatives outside the member"
            " timing loop. The original series lists rates in its notes.</p>"
        ),
    },
    "mersenne-31-rot31": {
        "eyebrow": "Algebraic Family · Affine Two-Graph Over 2^31 - 1",
        "title": "Rot31 (Rotation Hashing Modulo a Mersenne Prime)",
        "html": (
            "<p>An order-preserving perfect hash that stores one 31-bit residue per"
            " vertex and computes modulo the Mersenne prime <code>P = 2^31 -"
            " 1</code>. A circular 31-bit left rotation by <code>K</code> multiplies"
            " a residue by <code>2^K</code> modulo <code>P</code>, so a lookup is"
            " <code>Rot31(Table[v1], K) - Table[v2]</code> with <code>K</code> in"
            " <code>[1, 30]</code> chosen by the key.</p><p>Paths compose to affine"
            " maps. A cycle whose net rotation is not a multiple of 31 has one"
            " solution and fixes its component's value, where an additive two-graph"
            " would reject the seed. A cycle with zero net rotation is redundant or"
            " a contradiction. Space is the same <code>2.10</code> cells per key as"
            " <code>Chm01</code>.</p>"
        ),
    },
    "twoeq64-peeling": {
        "eyebrow": "Algebraic Family · Two Unknowns per Bucket",
        "title": "TwoEq64 and Power-Sum Peeling",
        "html": (
            "<p>An order-preserving perfect hash whose buckets each hold two"
            " residues <code>(A, B)</code> in one 64-bit word. A key picks one"
            " bucket per bank and a 16-bit slope <code>S</code>, and the lookup is"
            " <code>(A1 + A2) + S * (B1 + B2)</code> modulo <code>2^31 - 1</code>. A"
            " bucket can absorb two keys with different slopes, which brings space"
            " to <code>44.8</code> or <code>40.0 bits/key</code>.</p><p>The builder"
            " peels buckets of degree one and two. Each bucket keeps a count, a sum"
            " and a sum of squares of its remaining key ordinals. Newton's identity"
            " recovers both keys of a degree-two bucket from those sums, so no"
            " adjacency list is stored. Two keys with equal slopes in one bucket can"
            " fail a seed.</p>"
        ),
    },
    "link64-wuf": {
        "eyebrow": "GPU Solver · Peeling-Free Two-Graph Construction",
        "title": "Link64 (Lock-Free Weighted Union-Find)",
        "html": (
            "<p>The default CUDA Chm02 solver uses a parent and potential difference"
            " packed into one 64-bit word. A compare-and-swap links the larger root"
            " under the smaller. Equal roots signal a cycle. On a direct two-bank"
            " graph, the lower root is always in Bank A. Two stream-ordered passes"
            " can therefore resolve A and then B.</p>"
        ),
    },
    "green-context-vmm": {
        "eyebrow": "GPU Topology · Die-Local Compute and Memory",
        "title": "Green Contexts and Virtual Memory Management Placement",
        "html": (
            "<p>A CUDA green context confines work to a subset of multiprocessors."
            " On supported devices, virtual memory management (VMM) can place"
            " allocations in the same locality domain. The tested configuration used"
            " 2 MiB granules. Splitting compute alone can leave memory traffic"
            " crossing between dies.</p>"
        ),
    },
    "l2-persist-window": {
        "eyebrow": "GPU Cache Policy · Persisting L2 Lines",
        "title": "Persisting L2 Access Window",
        "html": (
            "<p>A CUDA stream can give an address range priority for retention in"
            " L2. Device limits cap the window and the reserved share. The"
            " full-device helper also caps the window at half of L2 on multi-domain"
            " GPUs. The CompactPilot <code>persist_keys</code> comparison combines"
            " that policy with streaming key loads.</p>"
        ),
    },
    "prewhitened-aes": {
        "eyebrow": "CPU Hash · Cross-ISA Bit-Exact AES Rounds",
        "title": "Pre-Whitened Hardware AES Hash",
        "html": (
            "<p>The CPU mixer XORs a 128-bit input with the first key, then performs"
            " two AES rounds. x86 AESENC adds a key at the end of a round. Arm64"
            " AESE adds it at the start. Placing the XOR accordingly makes the x86,"
            " Arm64 and portable C implementations agree bit for bit. The mixer is"
            " for static indexing.</p>"
        ),
    },
}
