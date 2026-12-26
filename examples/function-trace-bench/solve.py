#!/usr/bin/env python3
# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0

"""Train two FastRange graphs on a pass of packed <IH entry events."""

import argparse
import csv
import struct
import subprocess
import tempfile
from collections import Counter
from pathlib import Path


def train(keys, trace):
    hits = Counter()
    with trace.open("rb") as stream:
        while True:
            block = stream.read(6 * 65536)
            if not block:
                break
            hits.update(rva for rva, _ in struct.iter_unpack("<IH", block))
    if not hits or hits.keys() - set(keys):
        raise ValueError("Empty trace or unknown RVA")
    order = sorted(keys, key=lambda k: (-hits[k], k))
    for percent in (1, 5, 10):
        count = (len(keys) * percent + 99) // 100
        calls = sum(hits[k] for k in order[:count])
        print(f"Top {percent}% ({count} RVAs) accounted for {calls} calls")
    return order


def solve(exe, keys, directory, predicate, *flags, expected_probes=0):
    directory.mkdir()
    subprocess.run(
        [
            exe,
            keys,
            directory,
            "Chm01",
            "XorShiftMultiplyRX",
            "And",
            "1",
            "--NoFileIo",
            "--Quiet",
            "--Rng=Philox43210",
            "--RngSeed=50903",
            "--UseFastRange",
            "--FindBestGraph",
            "--FixedAttempts=256",
            "--MinNumberOfKeysForFindBestGraph=1",
            "--BestCoverageType=" + predicate,
            *flags,
        ],
        check=True,
    )
    (report,) = directory.glob("*.csv")
    with report.open(newline="", encoding="utf-8", errors="replace") as stream:
        (row,) = csv.DictReader(stream)
    if (
        row["TableCreateResult"] != "S_OK"
        or row["BestCoverageType"] != predicate
        or int(row["NumberOfSolutionsFound"]) < 1
    ):
        raise RuntimeError(f"Offline search failed for {predicate}")
    # Older creators can parse @file as a single zero and report success.
    count = row.get("NumberOfKeysInSubset")
    if count != str(expected_probes):
        raise RuntimeError(
            f"Expected {expected_probes} subset keys, creator reported {count}. "
            "Long lists require PerfectHashCreate with --KeysSubset=@file support."
        )
    graph = [row[field] for field in ("NumberOfVertices", "Seed1", "Seed2", "Seed3")]
    print(
        predicate,
        "solutions",
        row["NumberOfSolutionsFound"],
        "vertices and seeds",
        *graph,
    )
    return " ".join(graph)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", default="PerfectHashCreate")
    parser.add_argument("--keys", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--percent", choices=(1, 5, 10), default=1, type=int)
    args = parser.parse_args()

    data = args.keys.read_bytes()
    keys = [key for (key,) in struct.iter_unpack("<I", data)]
    if not keys or keys != sorted(set(keys)):
        parser.error("Expected sorted unique uint32_t RVAs")
    hot = train(keys, args.trace)
    probes = sorted(hot[: (len(keys) * args.percent + 99) // 100])

    args.out.mkdir(parents=True, exist_ok=True)
    result = args.out / "graphs.txt"
    if result.resolve() in (args.keys.resolve(), args.trace.resolve()):
        parser.error("Output overlaps input")

    # The CLI can write metadata streams next to its keys. Give it a copy.
    with tempfile.TemporaryDirectory(dir=args.out) as scratch:
        root = Path(scratch).resolve()
        source = root / "Rvas.keys"
        source.write_bytes(data)
        subset = ",".join(map(str, probes))
        if len(subset) > 15000:
            # Long arguments can overflow the CLI's counted wide strings.
            # This path requires a CLI supporting file-backed --KeysSubset.
            path = root / "Hot.keys"
            path.write_bytes(struct.pack(f"<{len(probes)}I", *probes))
            subset = "@" + str(path)
        global_graph = solve(
            args.create,
            source,
            root / "Global",
            "HighestHardwareLocalityScore",
            "--TuneBestGraph",
        )
        local_graph = solve(
            args.create,
            source,
            root / "Subset",
            "LowestNumberOfEndpointUsedCacheLines",
            "--FastRangeAsymmetryPreset=L1",
            "--UseCacheSkew",
            "--KeysSubset=" + subset,
            expected_probes=len(probes),
        )

    # Bind the seeds to the complete pass-1 RVA order, including cold keys.
    with result.open("w", encoding="ascii") as stream:
        print(global_graph, local_graph, *hot, sep="\n", file=stream)


if __name__ == "__main__":
    main()
