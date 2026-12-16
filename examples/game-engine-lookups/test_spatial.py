#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Validate every CUDA row and reject mismatched graph images."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile

from cook import cook


def check(bench, root, cuco):
    result = subprocess.run([bench, root, "1025", "1"], check=True,
                            stdout=subprocess.PIPE, text=True)
    rows = list(csv.DictReader(result.stdout.splitlines()))
    methods = {"chm-first", "chm-sector", "packed", "tagged", "split",
               "tree", "xor-grid"}
    if cuco:
        methods.update(["cuco5", "cuco8"])
    expected = {(name, method + suffix)
                for name in ("camera-256", "diffuse-256")
                for method in methods for suffix in ("", "-mask")}
    misses = {}
    for row in rows:
        name = row["workload"]
        method = row["method"]
        expected.remove((name, method))
        if (int(row["queries"]) != 1025 * 64 or int(row["keys"]) != 100352
                or not 0 < int(row["misses"]) < int(row["queries"])
                or misses.setdefault(name, row["misses"]) != row["misses"]
                or int(row["bytes"]) <= 0 or int(row["setup_ns"]) <= 0):
            raise ValueError(row)
        if method.startswith("xor-grid"):
            if row["exact"] != "0" or int(row["errors"]) <= 0:
                raise ValueError(row)
        elif row["exact"] != "1" or int(row["errors"]) != 0:
            raise ValueError(row)
    if expected:
        raise ValueError(expected)
    path = root / "sector.bin"
    path.write_bytes(path.read_bytes()[:-1])
    result = subprocess.run([bench, root, "1", "1"], capture_output=True, text=True)
    if not result.returncode or "truncated" not in result.stderr:
        raise RuntimeError("truncated graph accepted or wrong error")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        cook(directory, Path(sys.argv[1]).resolve(strict=True), 256)
        check(sys.argv[2], directory, "--cuco" in sys.argv)
