# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Compare a single benchmark CSV, one row per matched pair."""

import csv
import sys


def crossover(delta, gain):
    """First nonnegative K after which delta <= K * gain always holds."""
    if gain < 0 or (gain == 0 and delta > 0):
        return "never"
    return 0 if delta <= 0 else (delta + gain - 1) // gain


def main(stream):
    reader = csv.DictReader(stream)
    rows = list(reader)
    match = (
        "directory",
        "keys",
        "seed",
        "queries",
        "misses",
        "pressure_bytes",
        "timer",
    )
    candidates = ("CompactPilot", "Chm01")
    if "mode" in (reader.fieldnames or ()):
        match += ("mode",)
        candidates += ("InlineSplit", "InlinePacked", "Prefetch8")
    out = csv.writer(sys.stdout)
    out.writerow(
        (
            *match,
            "candidate",
            "baseline",
            "delta_ns",
            "gain_ns",
            "k_passes",
            "k_queries",
        )
    )
    for candidate in rows:
        if candidate["router"] not in candidates:
            continue
        for baseline in rows:
            if candidate is baseline or any(candidate[k] != baseline[k] for k in match):
                continue
            delta = int(candidate["setup_ns"]) - int(baseline["setup_ns"])
            gain = int(baseline["pass_ns"]) - int(candidate["pass_ns"])
            out.writerow(
                (
                    *(candidate[k] for k in match),
                    candidate["router"],
                    baseline["router"],
                    delta,
                    gain,
                    crossover(delta, gain),
                    crossover(delta * int(candidate["queries"]), gain),
                )
            )


if __name__ == "__main__":
    main(sys.stdin)
