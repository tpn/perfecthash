# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Check smoke output for both the SDK-only and cuco configurations."""

import csv
import io
import subprocess
import sys
from pathlib import Path
from unittest import TestCase


def check_rows(text, cuco):
    check = TestCase()
    common = {"exact", "map"} if cuco else {"exact"}
    expected = set()
    for place in ("mapped", "device"):
        for rate in (0, 5, 20, 50, 100):
            for method in common | {"tag8", "tag16", "tag32", "modular4"}:
                expected.add(("embedding", place, 259, rate, method))
    for count in (1, 2, 4, 8, 16, 32, 64, 128, 256, 511, 512):
        for rate in (0, 50, 100):
            for method in common:
                expected.add(("draft", "device", count, rate, method))
    for count in (9 * 257, 9 * 31):
        for method in common | {"csr", "dense"}:
            expected.add(("dfa", "device", count, None, method))

    dfa_hits = {}
    pilot_bytes = {}
    verification = {"exact": 8, "tag8": 1, "tag16": 2, "tag32": 4}
    for row in csv.DictReader(io.StringIO(text)):
        op, place, method = row["op"], row["placement"], row["method"]
        count, rate = int(row["queries"]), int(row["hit_pct"])
        missed, wrong = int(row["misses"]), int(row["false_accepts"])
        hits = count - missed
        case = (op, place, count, None if op == "dfa" else rate, method)
        check.assertIn(case, expected)
        expected.remove(case)
        check.assertTrue(0 <= wrong <= missed <= count, row)
        if op != "dfa":
            check.assertEqual(hits, (count * rate + 50) // 100, row)
        else:
            check.assertEqual(rate, (200 * hits + count) // (2 * count), row)
            check.assertEqual(hits, dfa_hits.setdefault(count, hits), row)
            if count == 9 * 257:
                check.assertEqual(hits, 9 * 11, row)
        if not method.startswith("tag"):
            check.assertEqual(wrong, 0, row)
        width = {"draft": 8, "dfa": 4, "embedding": 512}[op]
        if place == "mapped":
            width = 2048 * 2
        reads = count if method == "modular4" else hits + wrong
        check.assertEqual(int(row["read_bytes"]), width * reads, row)
        keys = 99 if op == "dfa" else 4096
        check.assertEqual(int(row["keys"]), keys, row)
        index = int(row["index_bytes"])
        if method in verification:
            # All Pilot builds for a given input share the same table size.
            table = index - keys * (4 + verification[method])
            check.assertGreater(table, 0, row)
            check.assertEqual(table, pilot_bytes.setdefault(keys, table), row)
        elif method == "map":
            check.assertGreaterEqual(index, keys * 12, row)
        else:
            sizes = {"modular4": 0, "csr": keys * 4, "dense": 9 * 9 * 8}
            check.assertEqual(index, sizes[method], row)
        payload = width * keys
        check.assertEqual(int(row["payload_bytes"]), payload, row)
        check.assertEqual(int(row["total_bytes"]), index + payload, row)
    check.assertFalse(expected, expected)


if __name__ == "__main__":
    command = [sys.argv[1], "smoke"]
    result = subprocess.run(command, stdout=subprocess.PIPE, text=True)
    if result.returncode == 77:
        sys.exit(77)
    result.check_returncode()
    check_rows(result.stdout, "--cuco" in sys.argv[2:])
    # Fill a full 16 MiB chunk and one final row. The hit batches force
    # a lookup of that last row, which the executable checks on the CPU.
    budget = str(8193 * 1024 * 2)
    args = ["embedding", "8193", "1024", "bf16", "mapped", budget]
    output = subprocess.check_output([sys.argv[1], *args], text=True)
    rows = list(csv.DictReader(io.StringIO(output)))
    check = TestCase()
    check.assertEqual(len(rows), 30 if "--cuco" in sys.argv[2:] else 25)
    for row in rows:
        fields = ("op", "keys", "dimension", "format", "placement", "payload_bytes")
        check.assertEqual([row[field] for field in fields], args)
    if Path("/dev/full").is_char_device():
        with open("/dev/full", "wb") as full:
            result = subprocess.run(command, stdout=full, stderr=subprocess.PIPE)
        TestCase().assertEqual(result.returncode, 1)
        TestCase().assertIn(b"CSV header write failed", result.stderr)
