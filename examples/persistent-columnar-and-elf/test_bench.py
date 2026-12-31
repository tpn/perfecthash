# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Each comparator must emit correct results and reject an incorrect oracle."""

import csv
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def test(writer, bench, stored, runtime, scratch=None):
    with tempfile.TemporaryDirectory(dir=scratch or None) as temp:
        root = Path(temp)
        keys = root / "keys"
        index = root / "index"
        probes = root / "probes"
        oracle = root / "oracle"
        keys.write_bytes(struct.pack("<3Q", 2**63, 0, 9))
        # Cross both 32-probe stages and the SDK's 512-slot window.
        repeats = 129
        probes.write_bytes(struct.pack("<4Q", 9, 0, 5, 2**63) * repeats)
        subprocess.run([writer, "build", keys, index], check=True)
        for method, path in [(stored, index), (runtime, keys)]:
            args = [bench, method, path, probes, oracle]
            oracle.write_bytes(struct.pack("<4I", 2, 1, 0xffffffff, 0) * repeats)
            if method == "sdk-d32":
                env = dict(os.environ, PERFECT_HASH_PILOT_CUDA="1")
                failure = subprocess.run(args, env=env, capture_output=True)
                if (failure.returncode != 1 or failure.stdout or
                        b"PERFECT_HASH_PILOT_CUDA=0" not in failure.stderr):
                    raise RuntimeError("Expected rejection of GPU construction")
            out = subprocess.check_output(args, text=True)
            row, = csv.DictReader(out.splitlines())
            if row["method"] != method or int(row["misses"]) != repeats:
                raise RuntimeError("Unexpected benchmark output")
            if (method == stored and sys.platform == "linux" and
                    Path("/dev/full").is_char_device()):
                try:
                    fd = os.open("/dev/full", os.O_WRONLY)
                except OSError:
                    pass  # The device may be restricted in a container.
                else:
                    with os.fdopen(fd, "wb") as full:
                        failure = subprocess.run(
                            args, stdout=full, stderr=subprocess.PIPE)
                    if (failure.returncode != 1
                            or b"write benchmark CSV" not in failure.stderr):
                        raise RuntimeError("Expected CSV output failure")
            oracle.write_bytes(bytes(16 * repeats))
            result = subprocess.run(args, capture_output=True)
            if result.returncode != 1 or b"differs from oracle" not in result.stderr:
                raise RuntimeError("Expected oracle mismatch")

        # The oracle alone cannot detect a duplicate that is never probed.
        keys.write_bytes(struct.pack("<3Q", 1, 2, 2))
        probes.write_bytes(struct.pack("<Q", 1))
        oracle.write_bytes(struct.pack("<I", 0))
        result = subprocess.run([bench, runtime, keys, probes, oracle],
                                capture_output=True)
        if result.returncode != 1 or b"duplicate" not in result.stderr.lower():
            raise RuntimeError("Expected a duplicate-key failure")


if __name__ == "__main__":
    test(*sys.argv[1:])
