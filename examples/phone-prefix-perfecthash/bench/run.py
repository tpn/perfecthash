# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Replay the +1 exchange snapshot against the installed SDK and Google."""

import argparse
import csv
import gzip
import hashlib
import random
import statistics
import subprocess
import tempfile
from pathlib import Path

# Pin both the labels and the order to the original comparison.
STREAMS = {
    "sorted": "829ffa2c1408533c9c6bf27a957b02689308dba893f98af525b3c352517ba463",
    "shuffle": "97bca374e2e56f233e9534cf5f4a0fb541b3df39a63b431e4ab9bf32e5887c69",
}
METHODS = ["stock", "ph", "numeric", "control"]


def prepare(build, output):
    lines = (build / "prefixes.txt").read_text(encoding="utf-8").splitlines()
    keys = [s.split("|", 1)[0] for s in lines if s.strip() and not s.startswith("#")]
    ids = {key: i for i, key in enumerate(sorted(keys))}
    bits = gzip.decompress((build / "exchanges.bin.gz").read_bytes())
    rows = []
    for code in range(1_000_000):
        if bits[code // 8] & (1 << (code % 8)):
            digits = f"1{code:06d}"
            match = next(
                (digits[:n] for n in range(7, 3, -1) if digits[:n] in ids), None
            )
            rows.append(f"{ids.get(match, 0xFFFFFFFF)}\t{digits}\n")
    for name, digest in STREAMS.items():
        if name == "shuffle":
            random.Random(20261221).shuffle(rows)
        data = "".join(rows).encode("ascii")
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected {name} input")
        path = output / f"nanp-{name}.tsv"
        path.write_bytes(data)
        subprocess.run([build / "phone-bench", path, "check", "forward"], check=True)


def measure(build, output, key, writers):
    stage, dataset, order = key
    print(stage, dataset, order, flush=True)
    path = output / f"nanp-{dataset}.tsv"
    probe = subprocess.run(
        [build / "phone-bench", path, stage, order],
        check=True,
        capture_output=True,
        text=True,
    )
    report(key, writers, probe.stdout.splitlines(), probe.stderr)


def report(key, writers, lines, diagnostics):
    stage, _, order = key
    results, setup, summary = writers
    rows = list(csv.DictReader(lines))
    if len(rows) != 36:
        raise ValueError("Incomplete run")
    times = {method: [] for method in METHODS}
    sequence = METHODS if order == "forward" else METHODS[::-1]
    for i, row in enumerate(rows):
        method = sequence[i % 4]
        repetition = i // 4 - 2
        ns = int(row["ns"])
        if (
            row["stage"] != stage
            or row["order"] != order
            or row["method"] != method
            or int(row["pass"]) != repetition
            or int(row["count"]) != 198011
            or ns <= 0
        ):
            raise ValueError(f"Unexpected measurement {row}")
        results.writerow(
            [*key, repetition, method, row["count"], ns, row["nonempty"], row["bytes"]]
        )
        if repetition >= 0:
            times[method].append(ns / int(row["count"]))
    (line,) = (s for s in diagnostics.splitlines() if s.startswith("setup_ns "))
    fields = dict(pair.split("=") for pair in line.split()[1:])
    metrics = [int(fields[m]) for m in [*METHODS, "ph_index_bytes"]]
    setup.writerow([*key, *metrics])
    stock = statistics.median(times["stock"])
    for method, values in times.items():
        median = statistics.median(values)
        summary.writerow(
            [*key, method, median, min(values), max(values), stock / median]
        )
        print(f"  {method:8s} {median:9.2f} ns/number")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="directory containing phone-bench")
    parser.add_argument(
        "output", nargs="?", type=Path, help="new directory for input streams and CSVs"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="only check row identity")
    mode.add_argument(
        "--map-only", action="store_true", help="skip geocoding and parsing"
    )
    args = parser.parse_args()
    output = args.output
    build = args.build.resolve()
    if args.check:
        if output:
            parser.error("--check does not take an output directory")
        with tempfile.TemporaryDirectory() as tmp:
            prepare(build, Path(tmp))
        return
    if not output:
        parser.error("a new output directory is required for timings")
    output.mkdir(parents=True)
    prepare(build, output)
    with (
        (output / "results.csv").open("w", newline="") as raw,
        (output / "setup.csv").open("w", newline="") as init,
        (output / "summary.csv").open("w", newline="") as report,
    ):
        writers = tuple(csv.writer(f, lineterminator="\n") for f in (raw, init, report))
        results, setup, summary = writers
        key = ["stage", "dataset", "order"]
        results.writerow([*key, "pass", "method", "count", "ns", "nonempty", "bytes"])
        setup.writerow([*key, *METHODS, "ph_index_bytes"])
        summary.writerow(
            [*key, "method", "median_ns", "min_ns", "max_ns", "stock_over_method"]
        )
        for stage in (["map"] if args.map_only else ["map", "geo", "parse"]):
            for order, datasets in [
                ("forward", ("shuffle", "sorted")),
                ("reverse", ("sorted", "shuffle")),
            ]:
                for dataset in datasets:
                    measure(build, output, (stage, dataset, order), writers)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.stderr or str(error)) from error
