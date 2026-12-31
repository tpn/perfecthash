# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

import csv
import io
import itertools
import subprocess
import sys
import unittest
from pathlib import Path

from crossover import comparisons, crossover


class CrossoverTests(unittest.TestCase):
    def test_strict_wins(self):
        for a, p, b, q in itertools.product(range(6), repeat=4):
            expected = next((k for k in range(1, 8)
                             if p <= q and a + k * p < b + k * q), "never")
            self.assertEqual(crossover(a, p, b, q), expected)

    def test_csv_round_trip(self):
        data = (b'workload,keys,queries,misses,method,exact,setup_ns,pass_ns\r\n'
                b'ecs,4,8,0,"two\rwords",1,2,3\r\necs,4,8,0,map,1,1,4\r\n')
        script = Path(__file__).with_name("crossover.py")
        result = subprocess.check_output([sys.executable, script], input=data)
        rows = list(csv.DictReader(io.StringIO(result.decode(), newline="")))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["candidate"], "two\rwords")
        self.assertEqual(rows[1]["baseline"], "two\rwords")

    def test_unmeasurable_pass(self):
        data = (b'workload,keys,queries,misses,method,exact,setup_ns,pass_ns\n'
                b'ecs,4,1,0,map,1,1,1\necs,4,1,0,pilot,1,100,0\n')
        script = Path(__file__).with_name("crossover.py")
        result = subprocess.run([sys.executable, script], input=data,
                                capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"more queries per pass", result.stderr)
        self.assertEqual(list(csv.DictReader(result.stdout.decode().splitlines())), [])

    def test_exclude_approximate_and_other_inputs(self):
        row = {
            "workload": "ecs",
            "keys": "20000",
            "queries": "50000",
            "misses": "2",
            "method": "flat",
            "exact": "1",
            "setup_ns": "1",
            "pass_ns": "5",
        }
        rows = [row, dict(row, method="pilot", setup_ns="9", pass_ns="3"),
                dict(row, method="grid", exact="0"), dict(row, misses="0")]
        self.assertEqual([r[-1] for r in comparisons(rows)], ["never", 5])
        with self.assertRaises(ValueError):
            list(comparisons([row, row]))
        for field in ("setup_ns", "pass_ns"):
            with self.assertRaisesRegex(ValueError, field):
                list(comparisons([dict(row, **{field: "-1"})]))


if __name__ == "__main__":
    unittest.main()
