# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Exercise the driver's skip-and-continue path with real binary input."""

import csv
import io
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


# Zero plus the 33 single-bit values require 33 critical positions and
# collide in the low 32 bits. Each extra pair collides in the low 32 bits
# of one of the four seeded folds. All keys fit in the 64-bit projection.
values = [0] + [1 << bit for bit in range(33)]
values.extend([4785, 14917, 1014, 66595, 48428, 72654, 44764, 82673])
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "keys.bin"
    path.write_bytes(b"".join(struct.pack("=QQ", key, 0) for key in values))
    result = subprocess.run([sys.argv[1], str(path)], check=True,
                            capture_output=True, text=True)

if "symbols: CHM128 projection exhausted" not in result.stderr:
    raise AssertionError(result.stderr)
methods = [row["method"] for row in csv.DictReader(io.StringIO(result.stdout))
           if row["family"] == "symbols"]
if "Pilot128" not in methods or "CHM128" in methods:
    raise AssertionError(methods)
