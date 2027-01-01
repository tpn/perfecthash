#!/usr/bin/env python3
# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0

"""Train two FastRange graphs on a pass of packed <IH entry events."""

import argparse
import json
import os
import struct
import subprocess
import tempfile
from collections import Counter
from pathlib import Path


def train(keys, trace):
    hits = Counter()
    last = -1
    with trace.open("rb") as stream:
        while True:
            block = stream.read(6 * 65536)
            if not block:
                break
            for rva, window in struct.iter_unpack("<IH", block):
                if window != last and window != last + 1:
                    raise ValueError("Invalid trace window")
                last = window
                hits[rva] += 1
    if not hits or hits.keys() - set(keys):
        raise ValueError("Empty trace or unknown RVA")
    order = sorted(keys, key=lambda k: (-hits[k], k))
    for percent in (1, 5, 10):
        count = (len(keys) * percent + 99) // 100
        calls = sum(hits[k] for k in order[:count])
        print(f"Top {percent}% ({count} RVAs) accounted for {calls} calls")
    return order


def fits_inline(command, windows):
    # PhCreateArgumentsFit reserves one WCHAR for the terminator.
    # Linux and macOS save each argv byte and one space between arguments.
    if windows:
        units = len(subprocess.list2cmdline(command).encode("utf-16-le")) // 2
    else:
        if len(command[-1]) >= 65535 // 4:  # ASCII --KeysSubset=... argument
            return False
        units = len(b" ".join(map(os.fsencode, command)))
    # PerfectHashContextSaveCommandLine and CreateProcessW both reserve
    # the terminator within a 32,767-unit limit.
    return units < 32767


def solve(exe, keys, directory, predicate, *flags, probes=()):
    directory.mkdir()
    report = directory / "results.jsonl"
    command = [
        exe,
        keys,
        directory,
        "Chm01",
        "XorShiftMultiplyRX",
        "And",
        "1",
        "--NoFileIo",
        f"--JsonOutput={report}",
        "--Quiet",
        "--Rng=Philox43210",
        "--RngSeed=50903",
        "--UseFastRange",
        "--FindBestGraph",
        "--FixedAttempts=256",
        "--MinNumberOfKeysForFindBestGraph=1",
        "--BestCoverageType=" + predicate,
        *flags,
    ]
    if probes:
        command.append("--KeysSubset=" + ",".join(map(str, probes)))
        if not fits_inline(command, os.name == "nt"):
            path = directory.parent / "Hot.keys"
            path.write_bytes(struct.pack(f"<{len(probes)}I", *probes))
            command[-1] = "--KeysSubset=@" + str(path)
    subprocess.run(command, check=True)
    with report.open(encoding="utf-8") as stream:
        (row,) = map(json.loads, stream)
    if (
        row["table_create_result"] != "S_OK"
        or row["best_coverage_type"] != predicate
        or type(row["number_of_solutions_found"]) is not int
        or row["number_of_solutions_found"] < 1
        or type(row["number_of_vertices"]) is not int
        or type(row["number_of_seeds"]) is not int
        or row["number_of_seeds"] != 3
        or not isinstance(row["seeds"], list)
        or len(row["seeds"]) != 3
        or any(type(seed) is not int for seed in row["seeds"])
    ):
        raise RuntimeError(f"Offline search failed for {predicate}")
    count = row["number_of_keys_in_subset"]
    if type(count) is not int or count != len(probes):
        raise RuntimeError(
            f"Expected {len(probes)} subset keys, creator reported {count}. "
            "Long lists require PerfectHashCreate with --KeysSubset=@file support."
        )
    graph = [row["number_of_vertices"], *row["seeds"]]
    print(
        predicate,
        "solutions",
        row["number_of_solutions_found"],
        "vertices and seeds",
        *graph,
    )
    return " ".join(map(str, graph))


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
    if result.exists() and (result.samefile(args.keys) or result.samefile(args.trace)):
        parser.error("Output overlaps input")

    # The CLI can write metadata streams next to its keys. Give it a copy.
    with tempfile.TemporaryDirectory(dir=args.out) as scratch:
        root = Path(scratch).resolve()
        source = root / "Rvas.keys"
        source.write_bytes(data)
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
            probes=probes,
        )

    # Bind the seeds to the complete pass-1 RVA order, including cold keys.
    with result.open("w", encoding="ascii") as stream:
        print(global_graph, local_graph, *hot, sep="\n", file=stream)


if __name__ == "__main__":
    main()
