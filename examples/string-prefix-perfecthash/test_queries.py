# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Exercise query generation and the optional benchmark executable."""

import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path


class QueryTest(unittest.TestCase):
    benchmark = None

    def test_nested(self):
        if self.benchmark is None:
            self.skipTest("pass the string-bench executable to test the driver")
        with tempfile.TemporaryDirectory() as root:
            keys = Path(root) / "keys"
            queries = Path(root) / "queries"
            keys.write_bytes(b"a\nabcdef\nabcxyz\nb\n")
            queries.write_bytes(b"0\tabcdeX\n1\tabcdefg\n4294967295\tc\n")
            args = [self.benchmark, str(keys), str(queries), "longest"]
            result = subprocess.run(args, check=True, capture_output=True)
            rows = [line.split(b",") for line in result.stdout.splitlines()]
            self.assertEqual(
                Counter(row[0] for row in rows),
                {b"PhPrefix": 7, b"scalar": 7, b"radix": 7},
            )
            for row in rows:
                self.assertEqual(len(row), 7)
                self.assertEqual(int(row[-1]), 2**32)
            queries.write_bytes(b"1\tabcdeX\n")
            bad = subprocess.run(args, capture_output=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn(b"result mismatch", bad.stderr)

    def test_dense_exact(self):
        self.check_dense("exact", b"")

    def test_dense_prefix(self):
        self.check_dense("longest", b"/payload")

    def check_dense(self, mode, suffix):
        with tempfile.TemporaryDirectory() as root:
            keys = Path(root) / "keys"
            target = Path(root) / "data"
            command = [
                sys.executable,
                "-I",
                str(Path(__file__).with_name("queries.py")),
                str(keys),
                str(target),
                mode,
                "--count",
                "20",
            ]
            for invalid in (b"foo\vbar", b"foo\fbar", b"foo\rbar", b"\n", b"a\na"):
                keys.write_bytes(invalid)
                self.assertEqual(
                    subprocess.run(command, capture_output=True).returncode, 2
                )
                self.assertFalse(target.exists())

            alphabet = [bytes([code]) for code in range(32, 127)]
            extra = [b"X" * (1 << 20)] if suffix else []
            keys.write_bytes(b"\n".join(alphabet + extra))
            result = subprocess.run(command, capture_output=True, timeout=30)
            self.assertIn(b"no single-byte mutation", result.stderr)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(target.exists())

            keys.write_bytes(b"\r\n".join(alphabet[1:]) + b"\r\n")
            subprocess.run(command, check=True)
            stream = target / "queries.tsv"
            rows = stream.read_bytes().splitlines()
            self.assertEqual(len(rows), 20)
            self.assertEqual(rows.count(b"4294967295\t " + suffix), 19)
            self.assertEqual(subprocess.run(command, capture_output=True).returncode, 2)
            self.assertEqual(stream.read_bytes().splitlines(), rows)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        QueryTest.benchmark = sys.argv.pop()
    unittest.main()
