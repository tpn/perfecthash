# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Write LLVM BOLT branch or function sample profiles in text format.

Keep the native in-image branch observations, including returns. This
converter does not disassemble code to infer unobserved fall-throughs.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from struct import Struct

from perfecthash._freethreading import ParallelChunkExecutor

from .common import check_output
from .profiles import Profile, load_profile

_EDGE = Struct("@IIIIQQ")


def format_profile(profile: Profile, workers: int) -> tuple[int, list[bytes]]:
    names = tuple(
        symbol.bolt_name.replace("\\", "\\\\").replace(" ", "\\ ").encode()
        for symbol in profile.symbols
    )
    with ParallelChunkExecutor(workers) as pool:
        if profile.edges:
            edges = memoryview(profile.edges)
            count = len(edges) // _EDGE.size
            stride = max(1, (count + workers - 1) // workers) * _EDGE.size

            def branches(start: int) -> bytes:
                return b"".join(
                    b"1 %s %x 1 %s %x %d %d\n"
                    % (names[src], offset, names[dst], target, missed, total)
                    for src, offset, dst, target, total, missed in _EDGE.iter_unpack(
                        edges[start : start + stride]
                    )
                )

            return count, pool.map(branches, range(0, len(edges), stride))

        # Entry samples retain function weight only. Never synthesize
        # intra-function control flow from an epoch histogram.
        def aggregate(start: int) -> Counter[int]:
            hits: Counter[int] = Counter()
            for epoch in profile.epochs[start::workers]:
                hits.update(epoch)
            return hits

        totals: Counter[int] = Counter()
        for chunk in pool.map(aggregate, range(min(workers, len(profile.epochs)))):
            totals.update(chunk)
        samples = b"".join(
            b"1 %s 0 %d\n" % (names[i], totals[i]) for i in sorted(totals)
        )
        return len(totals), [b"no_lbr\n", samples]


def convert(source: Path, binary: Path, output: Path, workers: int) -> int:
    """Write a deterministic .fdata file and return the number of records."""
    check_output(output, source, binary)
    profile = load_profile(source, binary, workers, temporal=False)
    records, chunks = format_profile(profile, workers)
    with output.open("wb") as stream:
        stream.writelines(chunks)
    return records
