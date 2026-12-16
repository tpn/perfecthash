# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Exercise the generator without importing the consumer or a local package."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class QueryTest(unittest.TestCase):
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
            keys.write_bytes(b"\n".join(alphabet))
            result = subprocess.run(command, capture_output=True)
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
    unittest.main()
