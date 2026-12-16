# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Check the actual CPU workloads and compare all pairs of exact methods."""

import csv
import io
import itertools
from pathlib import Path
import subprocess
import sys

from crossover import comparisons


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
    for name in ("shader64", "asset64", "ecs", "ecs-rebuild"):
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
    for name, _, _, _, candidate, baseline, _ in comparisons(rows):
        pairs.remove((name, candidate, baseline))
    if expected or pairs:
        raise ValueError(f"missing rows {expected} or comparisons {pairs}")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve(strict=True),
          sys.argv[2] == "1", sys.argv[3] == "1")
