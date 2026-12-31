# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Check CPU and CUDA shader output and compare all pairs of CPU methods."""

import csv
import io
import itertools
import subprocess
import sys
from pathlib import Path

from crossover import comparisons


def check_output_error(args):
    if sys.platform == "linux" and Path("/dev/full").is_char_device():
        with open("/dev/full", "wb") as full:
            result = subprocess.run(args, stdout=full, stderr=subprocess.PIPE)
        if result.returncode != 1 or b"failed to write CSV output" not in result.stderr:
            raise ValueError("missing CSV write diagnostic")


def check_cuda(bench):
    args = [bench, "10001", "20003", "5", "3"]
    data = subprocess.check_output(args, text=True)
    rows = list(csv.DictReader(io.StringIO(data)))
    if [r["workload"] for r in rows] != ["shader64", "shader128"]:
        raise ValueError(rows)
    for row, width in ((rows[0], 8), (rows[1], 16)):
        if (int(row["keys"]) != 10001 or int(row["queries"]) != 20003
                or row["method"] != "cuda-pilot" or row["exact"] != "1"
                or row["misses"] != rows[0]["misses"]
                or not 0 < int(row["misses"]) < 20003
                or int(row["bytes"]) <= 10001 * (width + 4)
                or min(int(row["setup_ns"]), int(row["pass_ns"])) <= 0):
            raise ValueError(row)
    check_output_error(args)


def check(bench, absl, native):
    args = [bench, "10000", "20003", "5", "1"]
    methods = {"unordered", "pilot"}
    if absl:
        methods.add("flat")
    if native:
        args.append("--rawdog-jit")
        methods.add("rawdog-jit")
    expected = set()
    pairs = set()
    for name in ("shader64", "shader128", "asset64", "ecs", "ecs-rebuild"):
        group = methods | {"per-archetype"} if name.startswith("ecs") else methods
        expected.update((name, method) for method in group)
        pairs.update((name, a, b) for a, b in itertools.permutations(group, 2))

    data = subprocess.check_output(args, text=True)
    rows = list(csv.DictReader(io.StringIO(data)))
    for row in rows:
        name = row["workload"]
        expected.remove((name, row["method"]))
        keys = 10625 if name == "ecs-rebuild" else 10000
        if (int(row["keys"]) != keys or row["exact"] != "1"
                or int(row["queries"]) != 20003 or not 0 < int(row["misses"]) < 20003
                or int(row["bytes"]) <= 0 or int(row["compile_ns"]) < 0
                or int(row["chain_ns"]) < 0):
            raise ValueError(row)
    check_output_error(args)
    for name, _, _, _, candidate, baseline, _ in comparisons(rows):
        pairs.remove((name, candidate, baseline))
    if expected or pairs:
        raise ValueError(f"missing rows {expected} or comparisons {pairs}")


if __name__ == "__main__":
    client = Path(sys.argv[1]).resolve(strict=True)
    if sys.argv[2] == "--cuda":
        check_cuda(client)
    else:
        check(client, sys.argv[2] == "1", sys.argv[3] == "1")
