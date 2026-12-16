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
        elif count == 9 * 257:
            check.assertEqual(hits, 9 * 11, row)
        if not method.startswith("tag"):
            check.assertEqual(wrong, 0, row)
        width = {"draft": 8, "dfa": 4, "embedding": 512}[op]
        if place == "mapped":
            width = 2048 * 2
        reads = count if method == "modular4" else hits + wrong
        check.assertEqual(int(row["read_bytes"]), width * reads, row)
        payload = width * (99 if op == "dfa" else 4096)
        check.assertEqual(int(row["payload_bytes"]), payload, row)
        check.assertEqual(
            int(row["total_bytes"]), int(row["index_bytes"]) + payload, row
        )
    check.assertFalse(expected, expected)


if __name__ == "__main__":
    command = [sys.argv[1], "smoke"]
    result = subprocess.run(command, stdout=subprocess.PIPE, text=True)
    if result.returncode == 77:
        sys.exit(77)
    result.check_returncode()
    check_rows(result.stdout, "--cuco" in sys.argv[2:])
    if Path("/dev/full").is_char_device():
        with open("/dev/full", "wb") as full:
            result = subprocess.run(command, stdout=full, stderr=subprocess.PIPE)
        TestCase().assertEqual(result.returncode, 1)
        TestCase().assertIn(b"CSV header write failed", result.stderr)
