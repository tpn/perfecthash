# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Run the smoke test and independently check Chm01 array sizes."""

import csv
import io
import subprocess
import sys


def main(command):
    # Only test configuration round-trip. This event need not exist on the host.
    config = 1 << 32
    output = subprocess.check_output(
        [*command, "auto", "1000", "7", "10", str(config)], text=True
    )
    # The fixed, no-resize bipartite fixtures use two equally sized banks.
    expected = {}
    for name, keys, bank, width in (
        ("equity", 10_000, 16_384, 2),
        ("options", 1_500_000, 2_097_152, 4),
    ):
        index = 2 * bank * width
        padded = index + 4 if width == 2 else 0
        total = index + padded + 2 * bank * 4 + keys * (8 + 4)
        for pressure in (0, 64 * 1024 * 1024):
            expected[name, pressure] = (index, total)

    for row in csv.DictReader(io.StringIO(output)):
        if int(row["l2_config"]) != config:
            raise ValueError("truncated perf configuration")
        if row["router"] == "Chm01":
            case = (row["directory"], int(row["pressure_bytes"]))
            sizes = (int(row["index_bytes"]), int(row["total_bytes"]))
            if sizes != expected.pop(case):
                raise ValueError(f"unexpected array sizes for {case}: {sizes}")
    if expected:
        raise ValueError(f"missing benchmark cases: {expected}")


if __name__ == "__main__":
    main(sys.argv[1:])
