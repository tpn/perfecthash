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


def paired_rows(rows, producer, parser):
    """Pair only producers with actual pilot hints, including the patched Arm one."""
    samples = {r["method"]: r for r in rows}
    pairs = []
    for layout in ("split", "packed"):
        for stage in (1, 2):
            suffix = f"-{layout}-{stage}"
            try:
                pairs.append((samples["pilot" + suffix], samples[producer + suffix]))
            except KeyError as error:
                parser.error(f"missing matched method {error}")
    if not pairs[0][0]["threads"]:
        parser.error("matched tiers require CPU workers")
    # Each producer reuses its own mapping. PtrHash includes holes, so
    # only CompactPilot's slot count must equal the number of unique keys.
    for side in (0, 1):
        split = pairs[0][side]
        slots = split["payload_bytes"] // 4
        if slots < split["keys"] or (side == 0 and slots != split["keys"]):
            parser.error("invalid slot count")
        for i, pair in enumerate(pairs):
            row = pair[side]
            padding = 4 * slots if i >= 2 else 0
            if (row["build_ns"] != split["build_ns"] or
                    row["setup_ns"] != pairs[i - i % 2][side]["setup_ns"]):
                parser.error("inconsistent setup or build times")
            if (row["verification_bytes"] != 8 * slots or
                    row["payload_bytes"] != 4 * slots or
                    row["index_bytes"] != split["index_bytes"] + padding):
                parser.error("inconsistent layout bytes")
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("mode", choices=["assembly", "index", "checked"])
    parser.add_argument("--matched", action="store_true",
                        help="pair checked pilot and ptrhash or ptrhash-prfm tiers")
    args = parser.parse_args()
    if args.matched and (args.mode != "checked" or
                         args.baseline not in ("ptrhash", "ptrhash-prfm")):
        parser.error("--matched requires ptrhash or ptrhash-prfm and checked mode")
    reader = csv.DictReader(sys.stdin)
    numeric = ("keys", "probes", "misses", "threads", "index_bytes",
               "verification_bytes", "payload_bytes", "setup_ns", "pass_ns",
               "build_ns", "fingerprint")
    if not {"method", "mode", *numeric}.issubset(reader.fieldnames or []):
        parser.error("missing benchmark columns")
    rows = []
    for row in reader:
        if row["mode"] != args.mode:
            continue
        try:
            row.update({k: int(row[k]) for k in numeric})
        except (TypeError, ValueError):
            parser.error("invalid numeric field")
        if (any(row[k] < 0 for k in numeric) or not row["keys"] or
                not row["probes"] or not row["pass_ns"] or
                row["misses"] > row["probes"] or row["build_ns"] > row["setup_ns"]):
            parser.error("invalid count or duration")
        rows.append(row)
    if len({r["method"] for r in rows}) != len(rows):
        parser.error("duplicate method")
    workload = ("keys", "probes", "misses", "threads", "fingerprint")
    if any(r[k] != rows[0][k] for r in rows for k in workload):
        parser.error("mismatched workload or concurrency")
    if args.matched:
        pairs = paired_rows(rows, args.baseline, parser)
    else:
        matches = [r for r in rows if r["method"] == args.baseline]
        # Keep the original CLI for one PtrHash build. Multiple Arm builds
        # in a CSV require callers to select an explicit method.
        if not matches and args.baseline == "ptrhash" and args.mode != "assembly":
            producers = ("ptrhash", "ptrhash-stock", "ptrhash-prfm", "ptrhash-nohint")
            suffix = "-split-1" if args.mode == "checked" else ""
            aliases = {name + suffix for name in producers}
            matches = [r for r in rows if r["method"] in aliases]
        if len(matches) != 1:
            parser.error("expected one baseline")
        pairs = [(r, matches[0]) for r in rows]
    sys.stdout.reconfigure(newline="")
    out = csv.writer(sys.stdout)
    columns = ["method", "bits_per_key", "build_Mkeys_s", "pass_Gprobes_s",
               "first_strict_win", "last_strict_win"]
    if args.matched:
        columns += ["baseline", "baseline_bits_per_key", "baseline_Gprobes_s"]
    out.writerow(columns)
    sizes = ("index_bytes", "verification_bytes", "payload_bytes")
    for r, base in pairs:
        size = sum(r[k] for k in sizes)
        n, q = r["keys"], r["probes"]
        build = r["build_ns"]
        cost = r["pass_ns"]
        interval = wins(r["setup_ns"], cost,
                        base["setup_ns"], base["pass_ns"])
        first, last = interval or ("never", "")
        values = [r["method"], 8 * size / n, n * 1000 / build if build else "",
                  q / cost, first, "unbounded" if last is None else last]
        if args.matched:
            values += [base["method"], 8 * sum(base[k] for k in sizes) / n,
                       q / base["pass_ns"]]
        out.writerow(values)


if __name__ == "__main__":
    main()
