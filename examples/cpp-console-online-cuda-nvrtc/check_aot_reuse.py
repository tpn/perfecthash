# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Check the warp and block grouping of aligned AOT queries."""

import csv
import io
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def check(probes, count, warps, blocks, *options, singleton=False):
    # Each group sees the same two distinct slots in a bipartite graph.
    if singleton:
        keys = probes.with_name("zero.keys")
        keys.write_bytes(struct.pack("<Q", 0))
        probes.write_bytes(struct.pack("<QQ", 0, 0x80000000) * (count // 2))
        build = [
            "--keys-file",
            str(keys),
            "--hash",
            "multiplyshiftrx",
            "--rng-seed",
            "42",
        ]
    else:
        probes.write_bytes(b"12345678" * count)
        build = ["--synthetic-keys", "512"]
    output = subprocess.check_output(
        [
            sys.argv[1], "--analysis-only", "--csv-header", "--compile-mode", "aot",
            "--threads", "128", "--items-per-thread", "4", *build,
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
        check(path, 512, 4, 1, singleton=True)
        check(path, 512, 4, 1, "--stream-io", singleton=True)
