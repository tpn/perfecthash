# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Pack active functions by epoch affinity, preserving first phase order."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from heapq import nlargest
from math import ceil, sqrt

from perfecthash._freethreading import ParallelChunkExecutor
from perfecthash._telemetry import PerfDataEdgeBatch

from .profiles import Profile

type _Column = tuple[int, tuple[tuple[int, int], ...]]
type _Rank = tuple[int, int, int, float, int, int]


def _phases(rows: tuple[Mapping[int, int], ...]) -> tuple[int, ...]:
    # Compare to *representatives* rather than chaining adjacent similarities
    # through a transition. An inverted index on the busiest functions lets a
    # recurring phase rejoin its original cluster without all-pairs scans.
    phases: list[int] = []
    recent: dict[int, int] = {}
    previous: int | None = None
    norms = [sqrt(sum(c * c for c in row.values())) for row in rows]
    for index, row in enumerate(rows):
        best, phase = 0.8, index
        anchors = nlargest(4, (i for i in row if row[i]), key=lambda i: (row[i], -i))
        candidates = {recent[i] for i in anchors if i in recent}
        if anchors and previous is not None:
            candidates.add(previous)
        for prior in sorted(candidates):
            exemplar = rows[prior]
            dot = sum(c * exemplar.get(i, 0) for i, c in row.items())
            similarity = dot / (norms[prior] * norms[index])
            if similarity > best:
                best, phase = similarity, prior
        phases.append(phase)
        if anchors:
            # A background hit must not displace a function's dominant
            # representative. Also retain the last phase for flat histograms
            # whose busiest functions change on every sample.
            recent[anchors[0]] = previous = phase
    return tuple(phases)


def _temporal(profile: Profile, workers: int) -> list[int]:
    rows = profile.epochs
    phases = _phases(rows)
    volumes = tuple(sum(row.values()) for row in rows)
    columns: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for epoch, row in enumerate(rows):
        for i, count in row.items():
            if count:
                columns[i].append((epoch, count))

    first = next((i for i, volume in enumerate(volumes) if volume), -1)

    def rank(block: tuple[_Column, ...]) -> list[_Rank]:
        result = []
        for i, samples in block:
            hits: Counter[int] = Counter()
            moment = 0
            for epoch, count in samples:
                hits[phases[epoch]] += count
                moment += count * epoch
            phase = max(hits, key=hits.__getitem__)
            total = hits.total()
            # Weighted degree of the co-activation graph in the dominant
            # phase, without materializing its potentially quadratic cliques.
            affinity = sum(
                count * (volumes[epoch] - count)
                for epoch, count in samples
                if phases[epoch] == phase
            )
            # Keep first-epoch-only startup code ahead of steady-state hits
            # even when startup is too short to change the epoch cosine.
            if samples[-1][0] == first:
                phase = -1
            result.append((phase, -total, -affinity, moment / total, samples[0][0], i))
        return result

    width = max(1, ceil(len(columns) / workers))
    snapshot = tuple((i, tuple(samples)) for i, samples in columns.items())
    with ParallelChunkExecutor(workers) as pool:
        blocks = pool.map(
            rank, (snapshot[i : i + width] for i in range(0, len(snapshot), width))
        )
    ranked = sorted(item for block in blocks for item in block)
    if not profile.edges:
        return [item[-1] for item in ranked]

    # Start each chain at the hottest remaining function and walk its
    # strongest observed links. Never join across phase boundaries.
    remaining = {item[-1]: item for item in ranked}
    links: dict[int, Counter[int]] = defaultdict(Counter)
    for edge in PerfDataEdgeBatch(profile.edges):
        a, b = edge.src_func_ordinal, edge.dst_func_ordinal
        if (
            a != b
            and a in remaining
            and b in remaining
            and remaining[a][0] == remaining[b][0]
        ):
            links[a][b] += edge.count
            links[b][a] += edge.count
    order = []
    for entry in ranked:
        i = entry[-1]
        while i in remaining:
            order.append(i)
            del remaining[i]
            neighbors = links[i]
            i = min(
                (j for j in neighbors if j in remaining),
                key=lambda j: (-neighbors[j], remaining[j]),
                default=-1,
            )
    return order


def order_symbols(
    profile: Profile,
    strategy: str,
    format: str,
    workers: int,
    *,
    strip_leading_underscore: bool = False,
) -> list[str]:
    """Return linker lines. Leave unobserved sections to the linker's tail."""
    if format not in ("lld", "msvc", "gold"):
        raise ValueError(f"unknown order format: {format}")
    if strip_leading_underscore and format != "msvc":
        raise ValueError("--strip-leading-underscore requires --format msvc")
    if not 1 <= workers <= 64:
        raise ValueError("expected 1 to 64 workers")
    if strategy == "frequency":
        hits: Counter[int] = Counter()
        for row in profile.epochs:
            hits.update(row)
        order = sorted((i for i in hits if hits[i]), key=lambda i: (-hits[i], i))
    elif strategy == "temporal-phase":
        order = _temporal(profile, workers)
    else:
        raise ValueError(f"unknown order strategy: {strategy}")
    if not order:
        raise ValueError("no active functions to order")
    lines: dict[str, None] = {}
    for i in order:
        name = profile.symbols[i].name
        # x64 COMDATs named C and _C are distinct. Only remove legacy
        # C decoration if the capture explicitly needs it.
        if strip_leading_underscore and not name.startswith("__"):
            name = name.removeprefix("_")
        if not name or any(ch.isspace() for ch in name) or "\0" in name:
            raise ValueError(f"invalid order symbol: {name!r}")
        lines[".text." + name if format == "gold" else name] = None
    return list(lines)
