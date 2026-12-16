# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Exercise query generation and the optional benchmark executable."""

import ctypes
import errno
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path


class QueryTest(unittest.TestCase):
    benchmark = None

    def require_publish(self, root):
        publish = runpy.run_path(str(Path(__file__).with_name("queries.py")))["publish"]
        stage = Path(root) / "probe"
        stage.mkdir()
        try:
            publish(stage, Path(root) / "published")
        except OSError as error:
            if error.errno in (errno.ENOSYS, errno.ENOTSUP):
                self.skipTest("filesystem lacks exclusive rename")
            if sys.platform.startswith("linux") and error.errno == errno.EINVAL:
                # Linux also returns EINVAL for unknown flags. Independently
                # probe the kernel's RENAME_NOREPLACE value before skipping.
                rename = ctypes.CDLL(None, use_errno=True).renameat2
                other = os.fsencode(Path(root) / "other")
                result = rename(-100, os.fsencode(stage), -100, other, 1)
                if result != 0 and ctypes.get_errno() == errno.EINVAL:
                    self.skipTest("filesystem rejects RENAME_NOREPLACE")
            raise

    def test_exclusive_publish(self):
        publish = runpy.run_path(str(Path(__file__).with_name("queries.py")))["publish"]
        with tempfile.TemporaryDirectory() as root:
            self.require_publish(root)
            stage, target = Path(root) / "stage", Path(root) / "target"
            stage.mkdir()
            (stage / "keys.txt").write_bytes(b"abc")
            target.mkdir()
            with self.assertRaises(FileExistsError):
                publish(stage, target)
            self.assertEqual(list(target.iterdir()), [])
            self.assertTrue((stage / "keys.txt").is_file())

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
            if sys.platform.startswith("linux") and Path("/dev/full").exists():
                with open("/dev/full", "wb") as sink:
                    full = subprocess.run(args, stdout=sink, stderr=subprocess.PIPE)
                self.assertNotEqual(full.returncode, 0)
                self.assertIn(b"Cannot write benchmark output", full.stderr)
            queries.write_bytes(b"1\tabcdeX\n")
            bad = subprocess.run(args, capture_output=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn(b"result mismatch", bad.stderr)

            keys.write_bytes(b"".join(b"x" * i + b"\n" for i in range(1, 601)))
            queries.write_bytes(b"599\t" + b"x" * 601 + b"\n")
            result = subprocess.run(args, check=True, capture_output=True)
            self.assertEqual(result.stdout.count(b"radix,"), 7)

    def test_query_ends_before_terminal(self):
        # Every printable branch terminates except the path through
        # a/payload, which needs one more byte to match a key.
        with tempfile.TemporaryDirectory() as root:
            keys = Path(root) / "keys"
            target = Path(root) / "out"
            self.require_publish(root)
            path = "a/payload"
            branches = [
                path[:i] + chr(c)
                for i in range(len(path) + 1)
                for c in range(32, 127)
                if i == len(path) or chr(c) != path[i]
            ]
            keys.write_text("\n".join(branches), "ascii")
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(Path(__file__).with_name("queries.py")),
                    str(keys),
                    str(target),
                    "longest",
                    "--count",
                    "20",
                ],
                check=True,
            )
            rows = (target / "queries.tsv").read_bytes().splitlines()
            self.assertEqual(len(rows), 20)
            self.assertEqual(rows.count(b"4294967295\ta/payload"), 19)

    def test_exact_gap(self):
        miss = runpy.run_path(str(Path(__file__).with_name("queries.py")))["exact_miss"]
        pairs = {chr(a) + chr(b) for a in range(32, 127) for b in range(32, 127)}
        sparse = miss({"zz"}, 2)
        self.assertEqual(len(sparse), 2)
        self.assertEqual(sum(c != "z" for c in sparse), 1)
        for gap in ("  ", " A", "A ", "~~"):
            self.assertEqual(miss(pairs - {gap}, 2), gap)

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
            for invalid in (
                b"\xff",
                b"foo\vbar",
                b"foo\fbar",
                b"foo\rbar",
                b"\n",
                b"a\na",
            ):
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

            if suffix:
                # Every non-space initial and every space + byte match.
                # Later positions of the long key cannot make a miss.
                dense = alphabet[1:] + [b" " + c for c in alphabet] + extra
                keys.write_bytes(b"\n".join(dense))
                result = subprocess.run(command, capture_output=True, timeout=30)
                self.assertEqual(result.returncode, 2)
                self.assertIn(b"no single-byte mutation", result.stderr)
                self.assertFalse(target.exists())

                path = b"a" * 300
                unreachable = [
                    path[:i] + c
                    for i in range(len(path) + 1)
                    for c in alphabet
                    if i == len(path) or c != path[i : i + 1]
                ]
                pairs = [a + b for a in alphabet for b in alphabet]
                nested = [b"X" * n for n in range(1024, 2048)]
                for branches in (pairs, unreachable):
                    keys.write_bytes(b"\n".join(branches + nested))
                    result = subprocess.run(command, capture_output=True, timeout=30)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(b"no single-byte mutation", result.stderr)
                    self.assertFalse(target.exists())

            self.require_publish(root)
            keys.write_bytes(b"\r\n".join(alphabet[1:]) + b"\r\n")
            subprocess.run(command, check=True)
            stream = target / "queries.tsv"
            if os.name == "posix":
                self.assertEqual(target.stat().st_mode & 0o077, 0)
            rows = stream.read_bytes().splitlines()
            self.assertEqual(len(rows), 20)
            self.assertEqual(rows.count(b"4294967295\t " + suffix), 19)
            self.assertEqual(subprocess.run(command, capture_output=True).returncode, 2)
            self.assertEqual(stream.read_bytes().splitlines(), rows)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--benchmark":
        QueryTest.benchmark = sys.argv[2]
        del sys.argv[1:3]
    unittest.main()
