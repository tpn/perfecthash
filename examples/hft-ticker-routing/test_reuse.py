# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

import csv
import io
import unittest
from contextlib import redirect_stdout

import reuse


class ReuseTest(unittest.TestCase):
    def test_empty_paired_input(self):
        out = io.StringIO()
        with redirect_stdout(out):
            reuse.main(io.StringIO("directory,mode,router\n"))
        self.assertIn("mode", next(csv.reader(io.StringIO(out.getvalue()))))

    def test_packet_pairs(self):
        data = io.StringIO(
            "directory,keys,seed,queries,misses,pressure_bytes,timer,router,setup_ns,pass_ns,mode\n"
            "options,2,7,8,1,0,tsc,Prefetch8,15,10,packet8\n"
            "options,2,7,8,1,0,tsc,robin,10,13,packet8\n"
            "options,2,7,8,1,0,tsc,InlineSplit,16,8,independent\n"
        )
        out = io.StringIO()
        with redirect_stdout(out):
            reuse.main(data)
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual(len(rows), 1)
        self.assertEqual(
            (rows[0]["mode"], rows[0]["candidate"]), ("packet8", "Prefetch8")
        )
        self.assertEqual(rows[0]["k_queries"], "14")

    def test_matched_pairs(self):
        data = io.StringIO(
            "directory,keys,seed,queries,misses,pressure_bytes,timer,router,setup_ns,pass_ns\n"
            "equity,2,7,10,1,0,tsc,Chm01,15,10\n"
            "equity,2,7,10,1,0,tsc,binary,10,13\n"
            "equity,2,7,10,1,0,tsc,robin,16,8\n"
            "equity,2,7,10,1,64,tsc,robin,20,7\n"
        )
        out = io.StringIO()
        with redirect_stdout(out):
            reuse.main(data)
        out.seek(0)
        pairs = [
            (r["baseline"], r["k_passes"], r["k_queries"]) for r in csv.DictReader(out)
        ]
        self.assertEqual(pairs, [("binary", "2", "17"), ("robin", "never", "never")])


if __name__ == "__main__":
    unittest.main()
