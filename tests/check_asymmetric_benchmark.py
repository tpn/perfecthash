# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Validate one CPU benchmark series and print paired time changes as CSV."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median

ROUTES = {"1", "4", "8", "16"}
PREFETCH = {"policy", "repeat", "none"}
LEGACY_PREFETCH = PREFETCH | {"both"}
FIELDS = ("n", "bits", "search", "candidate", "stream", "page", "huge")


def require(condition, key):
    if not condition:
        raise ValueError(f"Incomplete or inconsistent comparison: {key}")


def check(paths, aot):
    """Accept one file per placement for the same host, scale and page mode."""
    require(7 <= len(paths) <= 9, paths)
    groups = defaultdict(dict)
    series = set()
    tables = {}
    portable = {}
    for path in paths:
        placements = set()
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                key = tuple(row[field] for field in FIELDS)
                i = row["placement"]
                placements.add(i)
                if aot:
                    require(len(row["identity"]["aot"]) == 2, key)
                identity = json.dumps(row["identity"], sort_keys=True)
                require(i not in groups[key, row["route"]], key)
                require(row["order"] == ("BA" if i % 2 else "AB"), key)
                require(
                    [a["layout"] for a in row["arms"]] == ["sym", row["candidate"]], key
                )
                left, right = row["arms"]
                require(left["bank1"] == left["bank2"], key)
                require(right["bank1"] < right["bank2"] and right["skew"], key)
                # Before dual-bank indexing, the asymmetric arm selected
                # Bank 2 alone and the series included a separate both control.
                legacy = right["second_only"]
                require(
                    not left["second_only"] and (not legacy or row["n"] >= 262144), key
                )
                series.add((row["n"], row["page"], row["huge"], identity, legacy))
                for arm in row["arms"]:
                    table = (row["bits"], row["search"], arm["layout"])
                    hashes = (arm["table"], arm["metadata"])
                    require(tables.setdefault(table, hashes) == hashes, table)
                    if row["route"] in LEGACY_PREFETCH:
                        addr = arm["address"]
                        require(
                            portable.setdefault((key, i, table), addr) == addr, (key, i)
                        )
                    if row["huge"]:
                        require(arm["thp"] == arm["span"] > 0, key)
                    else:
                        require(arm["thp"] in (0, None), key)
                require(len(row["ns"]) == 2 and all(min(s) > 0 for s in row["ns"]), key)
                groups[key, row["route"]][i] = row
        require(len(placements) == 1, path)
    require(len(series) == 1, series)
    n, _, _, _, legacy = series.pop()
    prefetch = LEGACY_PREFETCH if legacy else PREFETCH
    routes = ROUTES if n == 31016 else ROUTES | prefetch
    if aot:
        require(n == 10000000, n)
        routes |= {"AotBatch", "AotScalar"}
    if n == 31016:
        expected = set(
            product(
                (16, 32),
                ("first", "locality", "lines"),
                ("l1",),
                ("uniform_random", "zipf_1.2", "sorted", "l1l2_thrash"),
            )
        )
    else:
        layouts = {
            262144: ("medium",),
            1000000: ("auto", "extreme", "large"),
            10000000: ("large",),
        }
        expected = {(32, "first", layout, "uniform_random") for layout in layouts[n]}
    keys = sorted({k for k, _ in groups})
    require(
        {k[1:5] for k in keys} == expected and len(groups) == len(keys) * len(routes), n
    )
    for key in keys:
        times = {}
        for route in sorted(routes):
            cells = groups[key, route]
            require(sorted(cells) == list(range(len(paths))), (key, route))
            rows = [cells[i] for i in sorted(cells)]
            if route in ROUTES:
                addresses = {tuple(a["jit_address"] for a in r["jit"]) for r in rows}
            elif route.startswith("Aot"):
                addresses = {tuple(r["aot"]) for r in rows}
            else:
                addresses = {tuple(a["address"] for a in r["arms"]) for r in rows}
            require(
                all(len(p) == 2 and all(p) for p in addresses)
                and all(len({p[j] for p in addresses}) >= 7 for j in (0, 1)),
                (key, route),
            )
            left, right = [[median(r["ns"][j]) / n for r in rows] for j in (0, 1)]
            times[route] = right
            yield (*key, route, *compare(left, right))
        for control in sorted(prefetch - {"policy"}) if "policy" in routes else ():
            yield (
                *key,
                "policy_vs_" + control,
                *compare(times[control], times["policy"]),
            )


def compare(left, right):
    ratios = [right[i] / x for i, x in enumerate(left)]
    return (
        median(left),
        median(right),
        100 * (median(ratios) - 1),
        sum(x < 1 for x in ratios),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", nargs="+", type=Path)
    parser.add_argument("--aot", action="store_true")
    args = parser.parse_args()
    results = list(check(args.samples, args.aot))
    writer = csv.writer(sys.stdout)
    writer.writerow(
        (*FIELDS, "route", "baseline_ns", "candidate_ns", "paired_pct", "faster")
    )
    writer.writerows(results)
