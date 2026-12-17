#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Compare exact methods on the same workload using integer nanoseconds."""

import csv
import itertools
import sys


def crossover(a, p, b, q):
    """First positive K for which A+Kp stays strictly below B+Kq."""
    if p < q:
        return max(1, (a - b) // (q - p) + 1)
    if p == q and a < b:
        return 1
    return "never"


def comparisons(rows):
    groups = {}
    for row in rows:
        if row["exact"] != "1":
            continue
        key = tuple(row[name] for name in
                    ("workload", "keys", "queries", "misses"))
        methods = groups.setdefault(key, {})
        method = row["method"]
        if method in methods:
            raise ValueError(f"duplicate {method} in workload {key}")
        setup, duration = int(row["setup_ns"]), int(row["pass_ns"])
        if setup < 0:
            raise ValueError(f"{method} has negative setup_ns")
        if duration <= 0:
            raise ValueError(f"{method} needs positive pass_ns. "
                             "Run more queries per pass.")
        methods[method] = (setup, duration)
    for key, methods in groups.items():
        for candidate, baseline in itertools.permutations(methods, 2):
            yield (*key, candidate, baseline,
                   crossover(*methods[candidate], *methods[baseline]))


if __name__ == "__main__":
    sys.stdin.reconfigure(newline="")
    sys.stdout.reconfigure(newline="")
    writer = csv.writer(sys.stdout)
    writer.writerow(("workload", "keys", "queries", "misses", "candidate",
                     "baseline", "first_strict_win"))
    try:
        writer.writerows(comparisons(csv.DictReader(sys.stdin)))
    except ValueError as error:
        sys.exit(str(error))
