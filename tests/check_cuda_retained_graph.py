# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Verify a retained Chm02 winner after later attempts reuse the other GPU graph."""

import argparse
import os
import struct
import subprocess
import tempfile
from pathlib import Path

from telemetry_json_schema import read_single_result

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("exe")
parser.add_argument("source", type=Path)
parser.add_argument("width", type=int, choices=(16, 32), nargs="?", default=32)
parser.add_argument(
    "--mixed", action="store_true", help="run one CPU and one CUDA worker"
)
parser.add_argument(
    "--subset",
    action="store_true",
    help="select width automatically for key-subset coverage",
)
parser.add_argument(
    "--small-fallback",
    action="store_true",
    help="fall back below the minimum for best-graph mode",
)
parser.add_argument(
    "--skip-verify",
    action="store_true",
    help="read the retained graph without a verification kernel",
)
parser.add_argument("--hash", default="Mulshrolate2RX", help="hash function name")
args = parser.parse_args()
width_flags = (
    ["--DoNotTryUseHash16Impl"] if args.width == 32 and not args.subset else []
)
# The CPU can consume the short CUDA-only budget while the GPU initializes.
attempts = 8192 if args.mixed else 128
workers = "2" if args.mixed else "1"
with tempfile.TemporaryDirectory() as tmp:
    output = Path(tmp)
    keys = output / "Hologram8193.keys"
    with args.source.open("rb") as fixture:
        data = fixture.read((1024 if args.small_fallback else 8193) * 4)
    keys.write_bytes(data)
    coverage_flags = ["--BestCoverageType=HighestNumberOfEmptyCacheLines"]
    if args.subset:
        subset = ",".join(map(str, struct.unpack_from("<512I", data)))
        coverage_flags = [
            "--BestCoverageType=HighestMaxAssignedPerCacheLineCountForKeysSubset",
            f"--KeysSubset={subset}",
        ]
    elif args.small_fallback:
        coverage_flags = [
            "--BestCoverageType=HighestMaxAssignedPerCacheLineCountForKeysSubset",
            "--MinNumberOfKeysForFindBestGraph=8193",
        ]

    # Philox selects new seeds each attempt. This prefix produces several
    # successive winners and the best graph predates the final attempt.
    def solve(budget):
        result = subprocess.run(
            [args.exe, keys, output, "Chm02", args.hash, "And", workers,
             "--CuConcurrency=1", "--FindBestGraph", *coverage_flags,
             f"--FixedAttempts={budget}", *width_flags,
             *(["--SkipGraphVerification"] if args.skip_verify else []),
             "--Rng=Philox43210", "--RngSeed=12345", "--NoFileIo",
             f"--JsonOutput={output / 'results.jsonl'}"],
            env={**os.environ, "PH_DEBUG_CUDA_CHM02": "1"},
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=120,
            check=True,
        )
        row = read_single_result(output)
        if row["table_create_result"] != "S_OK":
            raise AssertionError(f"Creation returned {row['table_create_result']}")
        if row["used_assigned16"] != (args.width == 16):
            raise AssertionError(
                f"Expected {args.width}-bit data, "
                f"got used_assigned16={row['used_assigned16']}"
            )
        return row, result.stderr

    row, stderr = solve(attempts)
    # In a mixed run the winning graph may be verified by the CPU.
    gpu_verified = b"PH_CHM02_CUDA_VERIFY_OK" in stderr
    if not args.mixed and not args.skip_verify and not gpu_verified:
        raise AssertionError(
            "Retained graph verification failed\n"
            + stderr[-3000:].decode(errors="replace")
        )
    if args.skip_verify and (
        gpu_verified or b"Winning CUDA stream synchronized." not in stderr
    ):
        raise AssertionError(
            "Expected a synchronized winning stream with no GPU verification kernel"
        )

    if args.small_fallback:
        if (
            row["find_best_memory_coverage_for_keys_subset"] is not False
            or row["attempt_that_found_best_graph"] < 1
        ):
            raise AssertionError(
                "Expected ordinary coverage and a recorded winning attempt "
                "after fallback"
            )
        raise SystemExit(0)
    reported = row["attempts"]
    if row["fixed_attempts"] != attempts or reported != attempts:
        raise AssertionError(
            f"Expected to reach the {attempts}-attempt limit, got {reported}"
        )
    winners = row["new_best_graph_count"]
    if winners < 2:
        raise AssertionError(f"Expected multiple best graphs, got {winners}")
    winning_attempt = row["attempt_that_found_best_graph"]
    if not 0 < winning_attempt < attempts - 1:
        raise AssertionError(
            f"Expected an earlier retained winner, got attempt {winning_attempt}"
        )
    if args.subset:
        # Replay the first solution as a baseline and then stop at the
        # winner. Later draws must preserve its score, coverage and seeds.
        first = row["first_attempt_solved"]
        if (
            not 0 < first < winning_attempt
            or not row["find_best_memory_coverage_for_keys_subset"]
        ):
            raise AssertionError("Expected an earlier solution to the subset search")
        baseline, _ = solve(first)
        if (
            baseline["new_best_graph_count"] != 1
            or baseline["attempt_that_found_best_graph"] != first
            or baseline["best_coverage_value"] >= row["best_coverage_value"]
        ):
            raise AssertionError("Expected the winner to improve on the first solution")
        replay, _ = solve(winning_attempt)
        for field in (
            "best_coverage_value", "attempt_that_found_best_graph",
            "new_best_graph_count", "number_of_used_cache_lines", "seeds",
        ):
            if replay[field] != row[field]:
                raise AssertionError(
                    f"{field}: expected {replay[field]}, got {row[field]}"
                )
    if args.mixed:
        gpu_solutions = row["gpu_and_cpu_is_acyclic_success"]
        solutions = row["number_of_solutions_found"]
        if gpu_solutions and b"PH_CHM02_CUDA_ASSIGN_OK" not in stderr:
            raise AssertionError(
                "GPU solutions reported without a successful CUDA assignment"
            )
        if not 0 <= gpu_solutions <= solutions:
            raise AssertionError(
                f"Invalid GPU solution count {gpu_solutions} of {solutions}"
            )
        if gpu_solutions in (0, solutions):
            print(
                "Only one worker solved before the shared limit "
                f"({gpu_solutions}/{solutions} GPU)"
            )
            raise SystemExit(77)
