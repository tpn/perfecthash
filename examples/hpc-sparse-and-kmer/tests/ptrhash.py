# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Exercise the C++ exporter and the optional upstream PtrHash consumer."""

import struct
import subprocess
import sys
import tempfile
from pathlib import Path

exporter, consumer = sys.argv[1:]
keys = 65536
probes = 16384 + 7  # A full Rayon chunk followed by a short prefetch tail.
with tempfile.TemporaryDirectory() as directory:
    prefix = Path(directory) / "input"
    command = [consumer, str(prefix), "2", "1"]
    for percent in (0, 50):
        subprocess.run([exporter, "export", str(keys), str(probes),
                        str(percent), str(prefix)], check=True)
        output = subprocess.check_output(command, text=True)
        modes = ["checked"] if percent else ["index", "checked"]
        misses = probes * percent // 100
        rows = [line.split(",") for line in output.splitlines()]
        expected = [["ptrhash", mode, str(keys), str(probes), str(misses), "2"]
                    for mode in modes]
        if [row[:6] for row in rows] != expected or any(len(row) != 12 for row in rows):
            raise RuntimeError(f"unexpected PtrHash results: {output}")

    # An out-of-range row fails input validation. Relabeling a real hit
    # as a miss must survive parsing and fail the checked lookup instead.
    truth = prefix.with_suffix(".expected")
    data = bytearray(truth.read_bytes())
    hit = next(i for i, (row,) in enumerate(struct.iter_unpack("<I", data))
               if row != 0xffffffff)
    for value, message in ((keys, "invalid probe or reference row"),
                           (0xffffffff, "probe result mismatch")):
        struct.pack_into("<I", data, 4 * hit, value)
        truth.write_bytes(data)
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode == 0 or message not in result.stderr or result.stdout:
            raise RuntimeError(f"expected {message!r}, got {result}")
