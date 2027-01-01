#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Reproduce a Chm02 cache placement win with fixed FastRange dimensions."""

import argparse
import os
import struct
import subprocess
import tempfile
import time
from pathlib import Path

from telemetry_json_schema import read_single_result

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
    winner, score, sectors, used, *seeds = records[-1]
    expected = {
        "table_create_result": "S_OK",
        "algorithm": "Chm02",
        "hash_function": "MultiplyShiftR",
        "find_best_graph": True,
        "best_coverage_type": objective,
        "rng_name": "Philox43210",
        "rng_start_seed": 11,
        "rng_start_subsequence": 0,
        "rng_start_offset": 0,
        "number_of_vertices": 65152,
        "number_of_keys": 31016,
        "used_assigned16": False,
        "fixed_attempts": attempts,
        "attempts": attempts,
        "number_of_solutions_found": solutions,
        "new_best_graph_count": len(records),
        "attempt_that_found_best_graph": winner,
        "number_of_used_cache_lines": used,
        "score": score,
        "best_coverage_value": score if objective == "HighestScore" else sectors,
        "number_of_seeds": len(seeds),
        "seeds": seeds,
    }
    for field, value in expected.items():
        actual = row[field]
        if type(actual) is not type(value) or actual != value:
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
                f"--JsonOutput={out / 'results.jsonl'}",
            ]
            start = time.perf_counter()
            subprocess.run(command, check=True, env=env, timeout=120)
            elapsed = time.perf_counter() - start
            row = read_single_result(out)
            check(row, objective, attempts, solutions, history)
            print(
                f"{solver} {objective} {attempts} attempts, {solutions} solutions, "
                f"best #{row['attempt_that_found_best_graph']}, "
                f"line score {row['score']}, {row['number_of_used_cache_lines']} "
                f"used lines, objective {row['best_coverage_value']}, "
                f"solve {row['solve_microseconds']} us, process {elapsed:.3f} s",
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
            f"--JsonOutput={skew_out / 'results.jsonl'}",
        ],
        check=True,
        env=env,
        timeout=120,
    )
    skew = read_single_result(skew_out)
    if skew["table_create_result"] != "S_OK":
        raise ValueError(f"Auto-skew failed: {skew['table_create_result']}")
    dimensions = skew["number_of_vertices"], skew["total_number_of_cache_lines"]
    if dimensions != (66592, 4162):
        raise ValueError(f"Expected shape (66592, 4162), got {dimensions}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument(
        "--library-dir",
        type=Path,
        help="Prepend this build directory to LD_LIBRARY_PATH",
    )
    parser.add_argument("--output", type=Path, help="Fresh directory for JSONL")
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
