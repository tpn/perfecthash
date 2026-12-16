# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

import itertools
import unittest

from crossover import comparisons, crossover


class CrossoverTests(unittest.TestCase):
    def test_strict_wins(self):
        for a, p, b, q in itertools.product(range(6), repeat=4):
            expected = next((k for k in range(1, 8)
                             if p <= q and a + k * p < b + k * q), "never")
            self.assertEqual(crossover(a, p, b, q), expected)

    def test_exclude_approximate_and_other_inputs(self):
        row = dict(workload="ecs", keys="20000", queries="50000", misses="2",
                   method="flat", exact="1", setup_ns="1", pass_ns="5")
        rows = [row, dict(row, method="pilot", setup_ns="9", pass_ns="3"),
                dict(row, method="grid", exact="0"), dict(row, misses="0")]
        self.assertEqual([r[-1] for r in comparisons(rows)], ["never", 5])
        with self.assertRaises(ValueError):
            list(comparisons([row, row]))


if __name__ == "__main__":
    unittest.main()
