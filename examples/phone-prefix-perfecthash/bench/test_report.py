# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Exercise the CSV report without timing a machine."""

import csv
import io
import unittest

from run import report


class ReportTest(unittest.TestCase):
    def test_orders(self):
        costs = {"stock": 60, "ph": 20, "numeric": 30, "control": 60}
        for order in ("forward", "reverse"):
            key = ("map", "sorted", order)
            methods = list(costs) if order == "forward" else list(reversed(costs))
            rows = ["stage,order,pass,method,count,ns,nonempty,bytes"]
            for i in range(-2, 7):
                for method in methods:
                    # Including either slow warmup would shift the median.
                    ns = (1000 if i < 0 else costs[method] + i - 3) * 198011
                    rows.append(f"map,{order},{i},{method},198011,{ns},196657,1836910")
            setup = "setup_ns stock=1 ph=4 numeric=2 control=3 ph_index_bytes=123"
            files = [io.StringIO() for _ in range(3)]
            writers = [csv.writer(f) for f in files]
            report(key, writers, rows, setup)
            raw, init, summary = [
                list(csv.reader(f.getvalue().splitlines())) for f in files
            ]
            self.assertEqual(len(raw), 36)
            self.assertEqual([r[4] for r in raw[:4]], methods)
            self.assertEqual(init, [[*key, "1", "4", "2", "3", "123"]])
            self.assertEqual(len(summary), 4)
            for row, (method, ns) in zip(summary, costs.items(), strict=True):
                self.assertEqual(row[:4], [*key, method])
                self.assertEqual(
                    list(map(float, row[4:])), [ns, ns - 3, ns + 3, 60 / ns]
                )
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                report(key, writers, rows[:-1], setup)
            rows[1], rows[2] = rows[2], rows[1]
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                report(key, writers, rows, setup)


if __name__ == "__main__":
    unittest.main()
