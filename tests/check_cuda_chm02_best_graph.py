#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Reproduce a Chm02 cache placement win with fixed FastRange dimensions."""

import argparse
import csv
import os
import struct
import subprocess
import tempfile
import time
from pathlib import Path

# Each row is a new record on the same search stream under both objectives.
# Attempt, line score, sector score, used lines, Seed1, Seed2, Seed3.
PEEL_RECORDS = [
    (1, 247061, 131759, 4072, 3301947689, 3348912149, 281),
    (2, 324488, 166716, 4061, 2407625857, 44179191, 535),
    (3, 404303, 203619, 3555, 3850445723, 1454553123, 2568),
    (10, 409785, 207599, 3568, 2839221777, 1802899275, 4617),
    (12, 461728, 232004, 2343, 37031609, 1296881941, 1310),
]


# Link64 anchors each tree at the Chm01 reference leaf. Replaying these
# seeds with Chm01 graph implementation 3 gives the same occupancy bins.
LINK64_RECORDS = [
    (1, 277851, 142753, 4048, 3301947689, 3348912149, 281),
    (2, 297504, 152404, 4072, 2407625857, 44179191, 535),
    (3, 384898, 194376, 3910, 3850445723, 1454553123, 2568),
    (18, 400248, 202482, 3221, 283523777, 3829795117, 286),
    (112, 414459, 208837, 2475, 2766001564, 877235322, 5123),
]


def check(row, objective, attempts, solutions, history):
    records = [r for r in history if r[0] <= attempts]
    index = 1 if objective == "HighestScore" else 2
    winner, score, _, used, *seeds = records[-1]
    expected = {
        "TableCreateResult": "S_OK",
        "Algorithm": "Chm02",
        "HashFunction": "MultiplyShiftR",
        "FindBestMemoryCoverage": "Y",
        "BestCoverageType": objective,
        "RngName": "Philox43210",
        "RngStartSeed": 11,
        "RngStartSubsequence": 0,
        "RngStartOffset": 0,
        "NumberOfVertices": 65152,
        "NumberOfKeys": 31016,
        "UsedAssigned16": "N",
        "FixedAttempts": attempts,
        "Attempts": attempts,
        "NumberOfSolutionsFound": solutions,
        "NewBestGraphCount": len(records),
        "AttemptThatFoundBestGraph": winner,
        "NumberOfUsedCacheLines": used,
        "Score": score,
    }
    for i, seed in enumerate(seeds, 1):
        expected[f"Seed{i}"] = seed
    for i, record in enumerate(records, 1):
        prefix = f"BestGraph{i}_"
        expected[prefix + "Attempt"] = record[0]
        expected[prefix + "Value"] = record[index]
        expected[prefix + "NumberOfUsedCacheLines"] = record[3]
        for j, seed in enumerate(record[4:], 1):
            expected[prefix + f"Seed{j}"] = seed
        # Reconstruct the line score from the occupancy histogram even
        # when selection used sectors. Each 64-byte line holds 16 words.
        bins = [
            int(row[prefix + f"CountOfCacheLinesWithNumberOfAssigned_{k}"])
            for k in range(17)
        ]
        if (
            sum(bins) != 4072
            or sum(bins[1:]) != record[3]
            or sum(k * k * count for k, count in enumerate(bins)) != record[1]
        ):
            raise ValueError(f"Invalid histogram for record {i}: {bins}")
    for field, value in expected.items():
        actual = row[field].strip()
        if (int(actual, 0) if isinstance(value, int) else actual) != value:
            raise ValueError(f"{field}: expected {value}, got {actual}")


def run(exe, root, device, library_dir):
    for solver, history in (("link64", LINK64_RECORDS), ("peel", PEEL_RECORDS)):
        out = root / solver
        out.mkdir()
        run_solver(exe, out, device, library_dir, solver, history)


def run_solver(exe, root, device, library_dir, solver, history):
    keys = root / "Sequential31016.keys"
    keys.write_bytes(struct.pack("<31016I", *range(1, 31017)))
    env = os.environ.copy()
    env["PH_CUDA_LINK64"] = "1" if solver == "link64" else "0"
    if library_dir is not None and os.name == "posix":
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, [str(library_dir), env.get("LD_LIBRARY_PATH")])
        )
    for name in list(env):
        if name in ("PH_DEBUG_CUDA_CHM02", "PH_VERIFY_CUDA_BATCH") or name.startswith(
            "PH_FORCE_CUDA_"
        ):
            print(f"Ignoring {name} for the standard Chm02 path", flush=True)
            del env[name]
    for objective in ("HighestScore", "HighestGpuSectorScore"):
        for attempts, solutions in ((11, 7), (12, 8), (256, 122)):
            out = root / f"{objective}-{attempts}"
            out.mkdir()
            command = [
                str(exe),
                str(keys),
                str(out),
                "Chm02",
                "MultiplyShiftR",
                "And",
                "1",
                "--CuConcurrency=1",
                f"--CuDevices={device}",
                "--NoFileIo",
                "--UseFastRange",
                "--DisableCacheSkew",
                "--DoNotTryUseHash16Impl",
                "--FindBestGraph",
                "--Rng=Philox43210",
                "--RngSeed=11",
                "--CuRngSeed=11",
                f"--BestCoverageType={objective}",
                f"--FixedAttempts={attempts}",
            ]
            start = time.perf_counter()
            subprocess.run(command, check=True, env=env, timeout=120)
            elapsed = time.perf_counter() - start
            (report,) = out.glob("PerfectHash*.csv")
            with report.open(
                encoding="utf-8", errors="surrogateescape", newline=""
            ) as stream:
                (row,) = csv.DictReader(stream)
            check(row, objective, attempts, solutions, history)
            best = f"BestGraph{int(row['NewBestGraphCount'])}_"
            print(
                f"{solver} {objective} {attempts} attempts, {solutions} solutions, "
                f"best #{row['AttemptThatFoundBestGraph']}, "
                f"line score {row['Score']}, {row['NumberOfUsedCacheLines']} "
                f"used lines, objective {row[best + 'Value']}, "
                f"record at {row[best + 'ElapsedMilliseconds']} ms, "
                f"solve {row['SolveMicroseconds']} us, process {elapsed:.3f} s",
                flush=True,
            )

    # Default --UseFastRange above 32 KiB automatically skews Bank 2 (+33 lines):
    # 31,016 keys -> 33,296 + 33,296 = 66,592 vertices (4,162 cache lines).
    skew_out = root / "DefaultAutoSkew"
    skew_out.mkdir()
    subprocess.run(
        [
            str(exe),
            str(keys),
            str(skew_out),
            "Chm02",
            "MultiplyShiftR",
            "And",
            "1",
            "--CuConcurrency=1",
            f"--CuDevices={device}",
            "--NoFileIo",
            "--UseFastRange",
            "--DoNotTryUseHash16Impl",
            "--FindBestGraph",
            "--Rng=Philox43210",
            "--RngSeed=11",
            "--CuRngSeed=11",
            "--BestCoverageType=HighestScore",
            "--FixedAttempts=16",
        ],
        check=True,
        env=env,
        timeout=120,
    )
    (skew_report,) = skew_out.glob("PerfectHash*.csv")
    with skew_report.open(
        encoding="utf-8", errors="surrogateescape", newline=""
    ) as stream:
        (skew_row,) = csv.DictReader(stream)
    if int(skew_row["NumberOfVertices"], 0) != 66592:
        got = skew_row["NumberOfVertices"]
        raise ValueError(f"Expected auto-skewed NumberOfVertices=66592, got {got}")
    skew_bins = [
        int(skew_row[f"BestGraph1_CountOfCacheLinesWithNumberOfAssigned_{k}"])
        for k in range(17)
    ]
    if sum(skew_bins) != 4162:
        raise ValueError(f"Expected 4162 skewed cache lines, got {sum(skew_bins)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument(
        "--library-dir",
        type=Path,
        help="Prepend this build directory to LD_LIBRARY_PATH",
    )
    parser.add_argument("--output", type=Path, help="Fresh directory for the raw CSVs")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    if args.device < 0:
        parser.error("Expected a nonnegative device ordinal")
    exe = args.exe.resolve(strict=True)
    if args.library_dir is not None:
        args.library_dir = args.library_dir.resolve(strict=True)
        if not args.library_dir.is_dir():
            parser.error("--library-dir must be a directory")
    if args.output is not None:
        args.output.mkdir(parents=True)
        run(exe, args.output.resolve(), args.device, args.library_dir)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            run(exe, Path(tmp).resolve(), args.device, args.library_dir)


if __name__ == "__main__":
    main()
