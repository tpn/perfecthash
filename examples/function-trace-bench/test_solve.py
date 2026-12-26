# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0
"""Check file-backed hot subset training with old and new creator reports."""

import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import solve


class SolveTests(unittest.TestCase):
    def test_long_subset(self):
        keys = range(0x98000000, 0x98000000 + 16000)
        # One hit puts the last key first. Break cold ties by ascending RVA.
        probes = [*keys[:1599], keys[-1]]

        def creator(command, *, check):
            directory = command[2]
            predicate = next(
                arg.split("=")[1]
                for arg in command
                if str(arg).startswith("--BestCoverageType=")
            )
            count = 0
            if directory.name == "Subset":
                arg = command[-1]
                self.assertTrue(arg.startswith("--KeysSubset=@"))
                path = Path(arg.split("@", 1)[1])
                self.assertEqual(path.read_bytes(), struct.pack("<1600I", *probes))
                count = reported
            (directory / "report.csv").write_text(
                "TableCreateResult,BestCoverageType,NumberOfSolutionsFound,"
                "NumberOfKeysInSubset,NumberOfVertices,Seed1,Seed2,Seed3\n"
                f"S_OK,{predicate},2,{count},35000,1,3,7\n"
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "Image.keys"
            trace = root / "trace.bin"
            result = root / "graphs.txt"
            source.write_bytes(struct.pack("<16000I", *keys))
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
                with self.assertRaisesRegex(RuntimeError, "Expected 1600 subset keys"):
                    solve.main()
                self.assertFalse(result.exists())

                reported = len(probes)
                solve.main()
                self.assertEqual(int(result.read_text().splitlines()[2]), keys[-1])


if __name__ == "__main__":
    unittest.main()
