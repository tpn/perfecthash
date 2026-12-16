#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Compare methods in the CSV of a single workload and machine."""

import argparse
import csv
import sys


def wins(setup, cost, baseline_setup, baseline_cost):
    """Positive integer interval in which the candidate is strictly faster."""
    overhead = setup - baseline_setup
    saving = baseline_cost - cost
    if saving > 0:
        return max(1, overhead // saving + 1), None
    if saving == 0:
        return (1, None) if overhead < 0 else None
    last = (-overhead - 1) // -saving
    return (1, last) if last > 0 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("mode", choices=["assembly", "index", "checked"])
    args = parser.parse_args()
    rows = [r for r in csv.DictReader(sys.stdin) if r["mode"] == args.mode]
    if len({r["method"] for r in rows}) != len(rows):
        parser.error("duplicate method")
    matches = [r for r in rows if r["method"] == args.baseline]
    if len(matches) != 1:
        parser.error("expected one baseline")
    base = matches[0]
    out = csv.writer(sys.stdout)
    out.writerow(["method", "bits_per_key", "build_Mkeys_s", "pass_Gprobes_s",
                  "first_strict_win", "last_strict_win"])
    for r in rows:
        if any(base[k] != r[k] for k in ("keys", "probes", "misses", "threads")):
            parser.error("mismatched workload or concurrency")
        size = sum(int(r[k]) for k in ("index_bytes", "verification_bytes", "payload_bytes"))
        n, q = int(r["keys"]), int(r["probes"])
        build = int(r["build_ns"])
        cost = int(r["pass_ns"])
        interval = wins(int(r["setup_ns"]), cost,
                        int(base["setup_ns"]), int(base["pass_ns"]))
        first, last = interval or ("never", "")
        out.writerow([r["method"], 8 * size / n, n * 1000 / build if build else "",
                      q / cost, first, "unbounded" if last is None else last])


if __name__ == "__main__":
    main()
