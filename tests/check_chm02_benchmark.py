# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks for the fixed-size CUDA benchmark."""

import argparse
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_chm02 as bench

WINNER = bench.Case("winner", 12288, "fastrange", 12345, 2409991)
PREFIX = bench.Case("prefix", 12288, "fastrange", 12345, 2409990)


def result(case):
    """Representative first-winner and exhausted-prefix CSV fields."""
    winner = case == WINNER
    return {
        "Algorithm": "Chm02",
        "HashFunction": "Mulshrolate2RX",
        "MaskFunction": "And",
        "RngName": "Philox43210",
        "RngFlags": "0",
        "RngStartSeed": "0x3039",
        "RngStartSubsequence": "0",
        "RngStartOffset": "0",
        "RngWinningSeed": "0x3039" if winner else "0",
        "RngWinningSubsequence": "0x24c607" if winner else "0",
        "RngWinningOffset": "0",
        "RngWinningCurrentOffset": "3" if winner else "0",
        "NumberOfKeys": "12288",
        "NumberOfEdges": "12288",
        "NumberOfVertices": "25824",
        "NumberOfTableResizeEvents": "0",
        "InitialNumberOfTableResizes": "0",
        "UsePreviousTableSize": "N",
        "MaximumConcurrency": "2",
        "FixedAttempts": "0",
        "MinAttempts": "0",
        "MaxAttempts": "0",
        "FirstGraphWins": "Y",
        "NumberOfUserSeeds": "0",
        "NumberOfSeeds": "3",
        "SolutionFound": "Y" if winner else "N",
        "TableCreateResult": "S_OK" if winner else bench.PREFIX_LIMIT,
        "Attempts": "2409991" if winner else "2409990",
        "SuccessfulAttempts": "1" if winner else "0",
        "NumberOfSolutionsFound": "1" if winner else "0",
        "AttemptThatFoundBestGraph": "2409991" if winner else "0",
        "FailedAttempts": "2409990",
        "VertexCollisionFailures": "0",
        "GpuAddKeysSuccessButCpuAddKeysFailures": "0",
        "GpuIsAcyclicButCpuIsCyclicFailures": "0",
        "LowMemory": "N",
        "OutOfMemory": "N",
        "OtherMemoryIssue": "N",
        "WarpVertexCollisionFailures": "1863",
        "CyclicGraphFailures": "2408127",
        "HighestDeletedEdgesCount": "12284",
        "Seed1": "1826357255" if winner else "0",
        "Seed2": "1890374585" if winner else "0",
        "Seed3": "286396928" if winner else "0",
        "SolveMicroseconds": "1000000" if winner else "0",
        "CuVerifyMicroseconds": "10" if winner else "0",
        "VerifyMicroseconds": "11" if winner else "0",
    }


class RunnerTests(unittest.TestCase):
    def test_widths_and_limits(self):
        large = bench.Case("uniform", 10000000, "bipartite", bench.INTENDED_SEED, 4096)
        devices = [2, 0, 3, 1]
        plan = bench.plan([WINNER, large], devices)
        self.assertEqual([d for _, d in plan], [[2], [2, 0], devices, [2]])
        for case, ordinals in plan:
            cmd = bench.command("exe", case, ordinals, Path("keys"), Path("out"))
            self.assertEqual(cmd[6], str(len(ordinals)))
            self.assertIn(f"--CuConcurrency={len(ordinals)}", cmd)
            self.assertIn("--CuDevices=" + ",".join(map(str, ordinals)), cmd)
            self.assertIn("--MaxNumberOfTableResizes=0", cmd)
            self.assertIn("--InitialNumberOfTableResizes=0", cmd)
            self.assertIn(f"--AttemptsBeforeTableResize={case.limit}", cmd)
            self.assertFalse(any(x.startswith("--FixedAttempts") for x in cmd))
        self.assertIn("--UseBipartiteGraph", cmd)
        self.assertIn("--RngSeed=2315137215790911525", cmd)
        self.assertEqual(large.dimensions, (16777216, 33554432))
        for value in ("0x2021050819811025", "0,0", "-1", "1,"):
            with self.assertRaises(argparse.ArgumentTypeError):
                bench.decimals(value)

    def test_seed_and_size_control(self):
        fast = bench.Case("uniform", 10000000, "fastrange", 0, 4096)
        self.assertEqual(fast.dimensions, (10000000, 21000032))
        self.assertEqual(
            bench.winning_seeds(fast, 5),
            ([3421934605, 2855075035, 453184256, 456478241, 1624676071], 5),
        )
        cyclic = bench.Case("cyclic", 1048576, "fastrange", 12345, 1024)
        cmd = bench.command("exe", cyclic, [0, 1], Path("keys"), Path("out"))
        self.assertIn("--FixedAttempts=1024", cmd)
        self.assertIn("--UseFastRange", cmd)

    def test_reject_false_winners(self):
        row = result(WINNER)
        self.assertTrue(bench.validate(row, WINNER, [0, 1], 0)["winner"])
        for key in (
            "NumberOfTableResizeEvents",
            "InitialNumberOfTableResizes",
            "NumberOfVertices",
            "MaximumConcurrency",
            "RngStartSeed",
            "WarpVertexCollisionFailures",
            "Attempts",
            "CyclicGraphFailures",
            "RngWinningSubsequence",
            "Seed3",
            "CuVerifyMicroseconds",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bench.validate(
                    {**row, key: "1" if row[key] == "0" else "0"}, WINNER, [0, 1], 0
                )

    def test_negative_control_requires_exact_outcome(self):
        row = result(PREFIX)
        self.assertFalse(bench.validate(row, PREFIX, [0, 1], 130)["winner"])
        with self.assertRaises(ValueError):
            bench.validate(row, PREFIX, [0, 1], 0)
        for k, v in (
            ("TableCreateResult", bench.NO_SOLUTION),
            ("Seed1", "1"),
            ("NumberOfSolutionsFound", "1"),
            ("HighestDeletedEdgesCount", "0"),
        ):
            with self.subTest(key=k), self.assertRaises(ValueError):
                bench.validate({**row, k: v}, PREFIX, [0, 1], 130)

    def test_corrupt_input_and_bad_csv(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            bench.check_inputs([WINNER, PREFIX], folder, prepare=True)
            (folder / WINNER.filename).write_bytes(bytes(12288 * 4))
            with self.assertRaises(ValueError):
                bench.check_inputs([WINNER], folder)
            path = folder / "PerfectHashTableCreate_test.csv"
            for data in ("a,a\n1,2\n", "a,b\n1\n", "a\n1\n2\n", "a\n"):
                path.write_text(data)
                with self.assertRaises(ValueError):
                    bench.read_row(folder)

    def test_failed_cell_prevents_summary(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            out = base / "results"
            exe = base / "PerfectHashCreate"
            exe.touch()
            argv = ["bench", "--exe", str(exe), "--long-solve", "--output", str(out)]
            with (
                patch.object(sys, "argv", argv),
                patch.dict(
                    os.environ, PH_DEBUG_CUDA_CHM02="0", PH_VERIFY_CUDA_BATCH="0"
                ),
                patch.object(bench, "libraries", return_value=[]),
                patch.object(bench, "run_trial", side_effect=RuntimeError("failed")),
                self.assertRaisesRegex(RuntimeError, "failed"),
            ):
                bench.main()
            self.assertEqual(json.loads((out / "plan.json").read_text())["planned"], 2)
            self.assertTrue((out / "failure.json").exists())
            self.assertFalse((out / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
