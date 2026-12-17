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


if len(sys.argv) == 2:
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

elif len(sys.argv) == 3 and sys.argv[1] == "--gpu":
    # Force 65 branching bits and a duplicate low word. For each seed
    # cancel the mixed high limb with the low limb so the resulting
    # fold collides with the all-zero key.
    mask = (1 << 64) - 1

    def mix(high, seed):
        word = high ^ seed
        word = ((word ^ (word >> 30)) * 0xBF58476D1CE4E5B9) & mask
        return word ^ (word >> 27)

    pairs = [(0, 0), (0, 1)] + [(1 << bit, 0) for bit in range(64)]
    for attempt in range(1, 5):
        seed = (0x9E3779B97F4A7C15 * attempt) & mask
        pairs.append((mix(0, seed) ^ mix(1, seed), 1))
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "wide.bin"
        path.write_bytes(b"".join(struct.pack("=QQ", *pair) for pair in pairs))
        result = subprocess.run([sys.argv[2], str(path)], check=True,
                                capture_output=True, text=True)

    if "symbols: CudaPilot128 projection exhausted" not in result.stderr:
        raise AssertionError(result.stderr)
    methods = [row["method"] for row in csv.DictReader(io.StringIO(result.stdout))
               if row["family"] == "symbols"]
    if methods != ["cuco"]:
        raise AssertionError(methods)
else:
    raise SystemExit("usage: check_exhaustion.py [--gpu] executable")
