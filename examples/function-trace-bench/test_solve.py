# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0
"""Check file-backed hot subset training with old and new creator reports."""

import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import solve


class SolveTests(unittest.TestCase):
    def test_graph_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "Image.keys"
            trace = root / "trace.bin"
            source.write_bytes(struct.pack("<2I", 7, 11))
            data = struct.pack("<IH", 7, 0)
            trace.write_bytes(data)
            try:
                os.link(trace, root / "graphs.txt")
            except OSError as error:
                self.skipTest(str(error))
            args = [
                "solve.py",
                "--keys",
                str(source),
                "--trace",
                str(trace),
                "--out",
                tmp,
            ]
            argv = patch.object(sys, "argv", args)
            with argv, self.assertRaises(SystemExit) as error:
                solve.main()
            self.assertEqual(error.exception.code, 2)
            self.assertEqual(trace.read_bytes(), data)

    def test_trace_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.bin"
            for windows in ([1], [0, 2], [0, 1, 0], [0] * 65536 + [2]):
                trace.write_bytes(b"".join(struct.pack("<IH", 7, w) for w in windows))
                with self.assertRaisesRegex(ValueError, "Invalid trace window"):
                    solve.train([7], trace)
            trace.write_bytes(
                struct.pack("<IH", 7, 0) * 65536 + struct.pack("<IH", 7, 1)
            )
            self.assertEqual(solve.train([7], trace), [7])

    def test_inline_limits(self):
        prefix = "--KeysSubset="

        def arg(length):
            return prefix + "1" * (length - len(prefix))

        # Include the prefix and leave space for a four-byte WCHAR.
        self.assertTrue(solve.fits_inline(["app", arg(16382)], False))
        self.assertFalse(solve.fits_inline(["app", arg(16383)], False))
        # Quoted app name with a supplementary character occupies six
        # UTF-16 units. A single space precedes the subset argument.
        self.assertTrue(solve.fits_inline(["a \U00010000", arg(32759)], True))
        self.assertFalse(solve.fits_inline(["a \U00010000", arg(32760)], True))

    def test_long_subset(self):
        keys = range(0x98000000, 0x98000000 + 32000)
        # One hit puts the last key first. Break cold ties by ascending RVA.
        probes = [*keys[:3199], keys[-1]]

        def creator(command, *, check):
            directory = command[2]
            predicate = next(
                arg.split("=")[1]
                for arg in command
                if str(arg).startswith("--BestCoverageType=")
            )
            column = value = ""
            if directory.name == "Subset":
                arg = command[-1]
                self.assertTrue(arg.startswith("--KeysSubset=@"))
                path = Path(arg.split("@", 1)[1])
                self.assertEqual(path.read_bytes(), struct.pack("<3200I", *probes))
                column = "NumberOfKeysInSubset,"
                value = f"{reported},"
            (directory / "report.csv").write_text(
                "TableCreateResult,BestCoverageType,NumberOfSolutionsFound,"
                f"{column}NumberOfVertices,Seed1,Seed2,Seed3\n"
                f"S_OK,{predicate},2,{value}70000,1,3,7\n"
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "Image.keys"
            trace = root / "trace.bin"
            result = root / "graphs.txt"
            source.write_bytes(struct.pack("<32000I", *keys))
            trace.write_bytes(struct.pack("<IH", keys[-1], 0))
            args = [
                "solve.py",
                "--keys",
                str(source),
                "--trace",
                str(trace),
                "--out",
                tmp,
                "--percent",
                "10",
            ]
            run = patch("solve.subprocess.run", creator)
            with patch.object(sys, "argv", args), run:
                reported = 1
                with self.assertRaisesRegex(RuntimeError, "Expected 3200 subset keys"):
                    solve.main()
                self.assertFalse(result.exists())

                reported = len(probes)
                solve.main()
                self.assertEqual(int(result.read_text().splitlines()[2]), keys[-1])


if __name__ == "__main__":
    unittest.main()
