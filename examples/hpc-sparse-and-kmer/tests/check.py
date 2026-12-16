# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

import itertools
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from compare import wins

for a, p, b, q in itertools.product(range(9), repeat=4):
    interval = wins(a, p, b, q)
    for k in range(1, 18):
        predicted = bool(interval and interval[0] <= k and
                         (interval[1] is None or k <= interval[1]))
        if predicted != (a + k*p < b + k*q):
            raise RuntimeError((a, p, b, q, k, interval))

header = ("method,mode,keys,probes,misses,threads,index_bytes,verification_bytes,"
          "payload_bytes,setup_ns,pass_ns,build_ns,fingerprint\n")
base = "base,checked,1024,50,25,2,100,0,0,1,10,1,42\n"
for tail, message in [("5,1,43", "mismatched workload"),
                      ("0,1,42", "invalid count or duration")]:
    result = subprocess.run(
        [sys.executable, str(pathlib.Path(__file__).resolve().parents[1] / "compare.py"),
         "base", "checked"],
        input=header + base + "test,checked,1024,50,25,2,100,0,0,1," + tail + "\n",
        text=True, capture_output=True)
    if result.returncode != 2 or result.stdout or message not in result.stderr:
        raise RuntimeError(result)
