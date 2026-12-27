#!/usr/bin/env python3
# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0

"""Check a four-phase entry trace and produce a portable summary.json."""

import argparse
import csv
import json
import struct
from pathlib import Path

PHASES = ("Bootstrap", "Import/Parse", "SteadyCompute", "Teardown")


def summarize(directory):
    keys = [
        key
        for (key,) in struct.iter_unpack("<I", (directory / "image.keys").read_bytes())
    ]
    symbols = json.loads((directory / "symbols.json").read_text(encoding="utf-8"))
    if not keys or keys != sorted(set(keys)) or set(map(str, keys)) != set(symbols):
        raise ValueError("Expected sorted unique keys matching symbols.json")

    windows = []
    with (directory / "windows.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            window, phase, stamp = (
                int(row[k]) for k in ("window", "phase", "timestamp_ns")
            )
            if (
                window != len(windows)
                or not 0 <= phase < len(PHASES)
                or stamp < 0
                or (
                    windows
                    and (
                        stamp < windows[-1]["timestamp_ns"]
                        or phase < windows[-1]["phase"]
                    )
                )
            ):
                raise ValueError("Invalid window, timestamp or phase order")
            windows.append(
                {"window": window, "phase": phase, "timestamp_ns": stamp, "events": 0}
            )

    histogram = dict.fromkeys(keys, 0)
    last = -1
    with (directory / "trace.bin").open("rb") as stream:
        while block := stream.read(65536 * 6):
            for rva, window in struct.iter_unpack("<IH", block):
                if window != last:
                    if window != last + 1 or window >= len(windows):
                        raise ValueError("Invalid event window")
                    last = window
                histogram[rva] += 1
                windows[window]["events"] += 1
    phases = [sum(w["events"] for w in windows if w["phase"] == i) for i in range(4)]
    if last + 1 != len(windows) or not all(phases):
        raise ValueError("Missing events in a phase or window")

    hot = sorted(keys, key=lambda rva: (-histogram[rva], rva))
    top = {}
    for percent in (1, 5, 10):
        rvas = hot[: (len(keys) * percent + 99) // 100]
        top[percent] = {"rvas": rvas, "events": sum(histogram[rva] for rva in rvas)}
    return {
        "format": "<IH",
        "keys": len(keys),
        "events": sum(phases),
        "phase_events": {name: phases[i] for i, name in enumerate(PHASES)},
        "windows": windows,
        "histogram": histogram,
        "top_percent": top,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workload")
    args = parser.parse_args()
    result = summarize(args.directory)
    result["workload"] = args.workload or args.directory.resolve().name
    (args.directory / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
