# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Check the paired option benchmark's coverage, units and storage."""

import csv
import io
import subprocess
import sys


def main(binary):
    command = [binary, "--paired", "auto", "1000", "7", "10"]
    rows = list(
        csv.DictReader(io.StringIO(subprocess.check_output(command, text=True)))
    )
    names = {"Chm01", "CompactPilot", "InlineSplit", "InlinePacked", "robin"}
    if any(row["router"] == "PEXT" for row in rows):
        names.add("PEXT")
    expected = {
        (router, mode, pressure)
        for pressure in (0, 64 << 20)
        for mode in ("independent", "dependent", "packet8")
        for router in names
    }
    for pressure in (0, 64 << 20):
        expected.add(("Prefetch8", "packet8", pressure))

    sizes = {"InlineSplit": 12, "InlinePacked": 16, "Prefetch8": 16}
    for row in rows:
        name = row["router"]
        expected.remove((name, row["mode"], int(row["pressure_bytes"])))
        if row["directory"] != "options" or int(row["keys"]) != 1_500_000:
            raise ValueError("wrong directory")
        if int(row["queries"]) != 1000 or int(row["pass_ns"]) <= 0:
            raise ValueError("wrong query count or pass time")
        if row["misses"] != rows[0]["misses"] or not 0 < int(row["misses"]) < 1000:
            raise ValueError("different traces")
        ticks = [int(row[p]) for p in ("p50", "p99", "p999", "p9999")]
        if ticks != sorted(ticks):
            raise ValueError("invalid percentiles")
        if name in sizes:
            size = int(row["index_bytes"])
            if not size or int(row["total_bytes"]) != size + sizes[name] * 1_500_000:
                raise ValueError("unexpected retained bytes")
    if expected:
        raise ValueError(f"missing cases: {expected}")
    invalid = subprocess.run([*command, "42"], capture_output=True, text=True)
    usage = [line for line in invalid.stderr.splitlines() if "--paired" in line]
    if invalid.returncode != 1 or len(usage) != 1 or "L2_RAW" in usage[0]:
        raise ValueError("expected paired raw-event rejection")
    command[3] = "999"
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 1 or "divisible by eight" not in result.stderr:
        raise ValueError("expected partial-packet rejection")


if __name__ == "__main__":
    main(sys.argv[1])
