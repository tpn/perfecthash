# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Check ordinal semantics, sentinel collisions and malformed columns."""

import csv
import io
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def check_columns(executable, directory):
    # These five distinct keys all produce UINT32_MAX with xxHash32 seed
    # 31 on little-endian uint64_t. Two misses share the fingerprint of
    # all three members. An empty set slot must never index the build.
    members = [4261052941445627908, 7029190738453725186, 10364480684885540870]
    misses = [10761305280437288961, 3297076196470161411]
    probes = (members[::-1] + misses) * 211 + [0, (1 << 64) - 2]
    absent = (1 << 32) - 1
    rows = [members.index(key) if key in members else absent for key in probes]
    files = [directory / name for name in ("keys", "probes", "rows")]

    def run(keys, queries, oracle, error=None, *, direct=False, op="both"):
        for path, fmt, values in (
            (files[0], "Q", keys),
            (files[1], "Q", queries),
            (files[2], "I", oracle),
        ):
            path.write_bytes(struct.pack(f"<{len(values)}{fmt}", *values))
        result = subprocess.run(
            [executable, "--repeats", "1", "--op", op, "--files", *map(str, files)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode == 77:
            sys.exit(77)
        if error:
            if result.returncode != 1 or error not in result.stderr:
                raise RuntimeError(f"Expected {error!r}, got {result}")
            return
        if result.returncode:
            raise RuntimeError(result.stderr)
        records = list(csv.DictReader(io.StringIO(result.stdout)))
        methods = {"packed", "tagged", "split"}
        if direct:
            methods.add("direct")
        if "--cuco" in sys.argv:
            methods.update(["set5", "map4", "map5", "map7", "map8", "map9"])
        operations = ("join", "remap") if op == "both" else (op,)
        expected = {(operation, method, pressure) for operation in operations
                    for method in methods for pressure in (True, False)}
        actual = {(r["op"], r["method"], int(r["pressure_bytes"]) > 0)
                  for r in records}
        if actual != expected or len(records) != len(expected):
            raise RuntimeError(f"Incorrect method coverage: {records}")
        hits = len(oracle) - oracle.count(absent)
        if any(int(r["hits"]) != hits for r in records):
            raise RuntimeError("Incorrect hit count")

    run(members, probes, rows)
    run(members, probes, rows, op="remap")
    # Exercise an unpopulated slot and both range checks on the direct path.
    run([10, 12, 17], [12, 11, 9, 17, 18, 10], [1, absent, absent, 2, absent, 0],
        direct=True)

    # Invert the multiplicative hash in Tag() to give all of these
    # members and misses the same 16-bit tag. Only the full key can
    # distinguish them at a valid candidate slot.
    def tag_zero(index):
        value = (index * 0xF1DE83E19937733D) % (1 << 64)
        return value ^ (value >> 32)

    keys = sorted(tag_zero(i) for i in range(64))
    queries = [tag_zero(i) for i in range(129)]
    run(keys, queries, [keys.index(key) if key in keys else absent for key in queries])

    run([1, 1], [1], [0], "sorted unique")
    run([1, 2], [2], [0], "Incorrect row oracle")
    run([1], [(1 << 64) - 1], [absent], "reserved")
    run([1], [1], [], "Invalid column")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        check_columns(sys.argv[1], Path(root))
