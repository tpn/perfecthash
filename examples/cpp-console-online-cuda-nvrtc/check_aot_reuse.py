# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Check the warp and block grouping of aligned AOT queries."""

import csv
import io
import math
import subprocess
import sys
import tempfile
from pathlib import Path


def check(probes, count, warps, blocks, *options):
    # Each group sees the same two distinct slots in a bipartite graph.
    probes.write_bytes(b"12345678" * count)
    output = subprocess.check_output(
        [
            sys.argv[1], "--analysis-only", "--csv-header", "--compile-mode", "aot",
            "--threads", "128", "--items-per-thread", "4", "--synthetic-keys", "512",
            "--build-threads", "1", "--bipartite", "--probe-keys-file", str(probes),
            *options,
        ],
        text=True,
    )
    row, = csv.DictReader(io.StringIO(output))
    for group, groups in (("warp", warps), ("block", blocks)):
        actual = float(row[f"{group}_duplicate_ratio"])
        expected = 1 - groups / count
        if not math.isclose(actual, expected, abs_tol=1e-6):
            raise AssertionError(f"{count} {options} {group}: {actual} != {expected}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "probes.bin"
        check(path, 128, 1, 1)
        check(path, 128, 4, 1, "--stream-io")
        check(path, 131, 2, 2)  # Three scalar probes after one vector warp.
        check(path, 768, 12, 3, "--stream-io")
        check(path, 1409, 21, 6, "--stream-io")
