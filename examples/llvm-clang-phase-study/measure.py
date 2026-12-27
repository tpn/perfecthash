#!/usr/bin/env python3
# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare single-TU Linux builds, including profiler startup and final drain."""

import argparse
import csv
import hashlib
import os
import shutil
import subprocess
import time
from pathlib import Path

from analyze_llvm_phases import read_epochs
from extract import digest

MODES = (
    "native",
    "instrumented",
    "bsearch-inline",
    "ph-first",
    "ph-global-best",
    "ph-fastrange-l1",
    "ph-fastrange-l2",
    "ph-large-pages",
    "ph-preserve-order",
    "ph-whole-subset",
    "ph-phase-switched",
    "ring-batch-nbuf",
)


def compile_one(args, trial, name):
    folder = args.out / f"{trial}-{name}"
    folder.mkdir()
    obj = folder / "unit.o"
    compiler = args.native if name == "native" else args.compiler
    command = []
    if args.perf:
        command.extend(
            [
                args.perf,
                "stat",
                *(["--no-inherit"] if args.producer_only else []),
                "-x",
                ";",
                "-o",
                folder / "perf.csv",
                "-e",
                args.events,
                "--",
            ]
        )
    if args.cpu is not None:
        command.extend(["taskset", "-c", str(args.cpu)])
    capture = name not in ("native", "instrumented")
    if capture:
        mode = "inline-atomic-nbuf" if name.startswith("ph-") else name
        command.extend(
            [
                "env",
                f"LD_PRELOAD={args.library.resolve()}",
                f"PH_PROFILER_MODE={mode}",
                f"PH_METHOD={name}",
                f"PH_DIR={args.domain}",
                f"PH_PLAN={args.plan}",
                f"PH_OUT={folder}",
                f"PH_MS={args.ms}",
                f"PH_BANKS={args.banks}",
            ]
        )
        if args.worker is not None:
            command.append(f"PH_WORKER={args.worker}")
    command.extend(
        [compiler, "-fintegrated-cc1", "-O3", "-c", args.source, *args.flag, "-o", obj]
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k != "LD_PRELOAD" and not k.startswith("PH_")
    }
    start = time.perf_counter_ns()
    subprocess.run(command, env=env, check=True)
    elapsed = time.perf_counter_ns() - start
    row = {
        "trial": trial,
        "method": name,
        "wall_ns": elapsed,
        "object_sha256": digest(obj),
    }
    if capture:
        n = (args.domain / "image.keys").stat().st_size // 4
        epochs, ends, ms = read_epochs(folder / "epochs.bin", n)
        with (folder / "live.csv").open() as stream:
            routes = list(csv.DictReader(stream))
        if (
            not ends
            or ends[-1] > elapsed
            or ms != args.ms
            or len(epochs) != len(routes)
        ):
            raise ValueError("inconsistent capture")
        counts = [0] * n
        for i, epoch in enumerate(epochs):
            end, route = ends[i], routes[i]
            if sum(epoch.values()) != int(route["calls"]) or end != int(
                route["end_ns"]
            ):
                raise ValueError("epoch mismatch")
            for index, value in epoch.items():
                counts[index] += value
        if not any(counts):
            raise ValueError("no recorded entries")
        row.update(
            capture_ns=ends[-1],
            outside_capture_ns=elapsed - ends[-1],
            calls=sum(counts),
            epochs=len(ends),
            period_ms=ms,
            banks=args.banks,
            switches=sum(
                routes[i - 1]["phase"] != routes[i]["phase"]
                for i in range(1, len(routes))
            ),
            width=routes[-1]["width"],
            threads=routes[-1]["threads"],
            counts_sha256=hashlib.sha256(str(counts).encode()).hexdigest(),
        )
    return row


def driver(value):
    # Keep ./clang++ distinct from a PATH search and keep the symlink name
    # for C++ driver selection. Check and execute the same absolute path.
    path = shutil.which(value)
    if not path:
        raise argparse.ArgumentTypeError(f"cannot find executable {value}")
    return Path(path).absolute()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", type=driver, required=True)
    parser.add_argument("--native", type=driver, help="matching plain compiler")
    for field in ("source", "domain", "library", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument(
        "--flag", action="append", default=[], help="e.g. --flag=-std=c++20"
    )
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--worker", type=int)
    parser.add_argument("--ms", type=int, default=10)
    parser.add_argument("--banks", type=int, choices=[2, 4], default=4)
    parser.add_argument("--perf", type=Path)
    parser.add_argument(
        "--producer-only",
        action="store_true",
        help="limit perf counters to the initial compiler thread",
    )
    parser.add_argument(
        "--events",
        default="cycles,instructions,L1-dcache-load-misses,"
        "LLC-loads,LLC-load-misses,dTLB-load-misses,branch-misses",
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES[1:]))
    args = parser.parse_args()
    if args.producer_only and not args.perf:
        parser.error("--producer-only requires --perf")
    if "native" in args.modes and not args.native:
        parser.error("native requires --native")
    if not args.plan and set(args.modes).intersection(
        {"ph-preserve-order", "ph-whole-subset", "ph-phase-switched"}
    ):
        parser.error("provide --plan for order and subset treatments")
    if args.repeat < 1 or len(set(args.modes)) != len(args.modes):
        parser.error("select distinct modes and a positive repetition count")
    if digest(args.compiler) != (args.domain / "image.sha256").read_text().strip():
        parser.error("re-extract keys for this exact executable")
    args.out.mkdir(parents=True)
    fields = (
        "trial method wall_ns capture_ns outside_capture_ns object_sha256 "
        "calls epochs period_ms banks switches width threads counts_sha256"
    )
    with (args.out / "builds.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields.split())
        writer.writeheader()
        reference = None
        for trial in range(1, args.repeat + 1):
            for name in args.modes:
                row = compile_one(args, trial, name)
                writer.writerow(row)
                stream.flush()
                print(name, row["wall_ns"] / 1e9, row.get("calls", ""), flush=True)
                reference = reference or row["object_sha256"]
                if row["object_sha256"] != reference:
                    raise ValueError("compiler outputs differ")
            args.modes.reverse()


if __name__ == "__main__":
    main()
