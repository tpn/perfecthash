# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Exercise the series checker with a synthetic medium-size comparison."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from check_asymmetric_benchmark import PREFETCH, ROUTES, check


def sample(placement, route):
    first = (placement + 1) << 24
    second = first + (8 << 20)
    return {
        "identity": {"host": "cpu-a", "sdk": "build-a"},
        "n": 262144,
        "bits": 32,
        "search": "first",
        "candidate": "medium",
        "stream": "uniform_random",
        "page": 4096,
        "huge": False,
        "placement": placement,
        "order": "AB" if placement % 2 == 0 else "BA",
        "route": route,
        "ns": [[100], [90]],
        "jit": [{"jit_address": first}, {"jit_address": second}],
        "arms": [
            {
                "layout": "sym",
                "address": first,
                "table": "a",
                "metadata": "ma",
                "bank1": 1101056,
                "bank2": 1101056,
                "second_only": False,
                "thp": 0,
            },
            {
                "layout": "medium",
                "address": second,
                "table": "b",
                "metadata": "mb",
                "bank1": 526400,
                "bank2": 2306880,
                "second_only": False,
                "thp": 0,
                "skew": 1,
            },
        ],
    }


class SeriesTest(unittest.TestCase):
    def series(self, change, aot=False, legacy=False):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for i in range(8):
                path = Path(directory) / f"{i}.jsonl"
                paths.append(path)
                with path.open("w") as f:
                    routes = ROUTES | PREFETCH
                    if legacy:
                        routes.add("both")
                    if aot:
                        routes.update(("AotBatch", "AotScalar"))
                    for route in routes:
                        row = sample(i, route)
                        row["arms"][1]["second_only"] = legacy
                        if aot:
                            row.update(
                                n=10000000, candidate="large", aot=[100 + i, 200 + i]
                            )
                            row["arms"][1]["layout"] = "large"
                            row["identity"]["aot"] = ["lib-a", "lib-b"]
                        change(row)
                        print(json.dumps(row), file=f)
            return list(check(paths, aot))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy")
    def test_missing_timed_writes(self):
        path = Path(__file__).resolve().parents[1] / "scripts/asymmetric/cpu.py"
        spec = importlib.util.spec_from_file_location("bench", path)
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        expected = bench.np.arange(4, dtype=bench.np.uint32)

        class PartialBatch:
            calls = 0

            def call(self, mode, keys, result):
                self.calls += 1
                if self.calls == 3:
                    result[:-1] = expected[:-1]
                else:
                    result[:] = expected
                return 0

        with self.assertRaisesRegex(RuntimeError, "timed mismatch"):
            bench.measure(PartialBatch(), "4", "sorted", expected, expected, None, 3)

    def test_valid(self):
        rows = self.series(lambda row: None)
        self.assertEqual(len(rows), 9)
        self.assertNotIn("policy_vs_both", {row[7] for row in rows})

    def test_legacy_control(self):
        rows = self.series(lambda row: None, legacy=True)
        self.assertEqual(len(rows), 11)
        self.assertIn("policy_vs_both", {row[7] for row in rows})

        def mix(row):
            if row["placement"] == 2:
                row["arms"][1]["second_only"] = True

        with self.assertRaises(ValueError):
            self.series(mix)

    def test_mixed_series(self):
        for field in ("host", "sdk", "table"):

            def mix(row, field=field):
                if row["placement"] >= 4:
                    target = row["arms"][1] if field == "table" else row["identity"]
                    target[field] = "different"

            with self.subTest(field=field), self.assertRaises(ValueError):
                self.series(mix)

    def test_mixed_aot(self):
        def mix(row):
            if row["placement"] == 2:
                row["identity"]["aot"][1] = "rebuilt"

        self.assertEqual(len(self.series(lambda row: None, aot=True)), 11)
        with self.assertRaises(ValueError):
            self.series(mix, aot=True)

    def test_reused_or_moved_candidate(self):
        def reuse(row):
            row["arms"][1]["address"] = 4096

        def move(row):
            if row["route"] == "repeat":
                row["arms"][1]["address"] += 4096

        for change in (reuse, move):
            with self.subTest(change=change.__name__), self.assertRaises(ValueError):
                self.series(change)


if __name__ == "__main__":
    unittest.main()
