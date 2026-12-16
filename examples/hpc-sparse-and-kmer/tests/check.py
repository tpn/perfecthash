# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

import itertools
import pathlib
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
