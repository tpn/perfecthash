# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Exercise the C++ exporter and the optional upstream PtrHash consumer."""

import struct
import subprocess
import sys
import tempfile
from pathlib import Path

exporter = [*sys.argv[1:-2], str(Path(sys.argv[-2]).resolve())]
consumer = str(Path(sys.argv[-1]).resolve())
keys = 65536
# Keep the runner's working directory and pass a relative ASCII file name.
with tempfile.TemporaryDirectory(dir=".") as directory:
    prefix = Path(Path(directory).name) / "input"
    command = [consumer, str(prefix), "2", "1"]
    # One probe for two workers, then a short tail with and without misses.
    for probes, percent in (
        (1, 0),
        (63, 100),
        (64, 50),
        (66, 50),
        (8193, 0),
        (32771, 50),
    ):
        args = [str(keys), str(probes), str(percent)]
        subprocess.run([*exporter, "export", *args, str(prefix)],
                       check=True)
        reference = subprocess.check_output([*exporter, "keys", *args], text=True)
        header, *samples = [line.split(",") for line in reference.splitlines()]
        if (len(header) != 13 or header[-1] != "fingerprint" or not samples
                or any(len(row) != 13 or not row[-1].isdecimal() for row in samples)):
            raise RuntimeError(f"invalid C++ fingerprint results: {reference}")
        fingerprint = samples[0][-1]
        if any(row[-1] != fingerprint for row in samples):
            raise RuntimeError(f"inconsistent C++ fingerprints: {reference}")

        output = subprocess.check_output(command, text=True)
        misses = probes * percent // 100
        rows = [line.split(",") for line in output.splitlines()]
        name = rows[-1][0].split("-packed-")[0]
        if name not in ("ptrhash", "ptrhash-stock", "ptrhash-prfm", "ptrhash-nohint"):
            raise RuntimeError(f"invalid producer: {name}")
        methods = [(f"{name}-{layout}-{stage}", "checked")
                   for layout in ("split", "packed") for stage in (1, 2)]
        if not percent:
            methods.insert(0, (name, "index"))
        expected = [[method, mode, str(keys), str(probes), str(misses), "2"]
                    for method, mode in methods]
        if ([row[:6] for row in rows] != expected
                or any(len(row) != 13 or row[-1] != fingerprint for row in rows)):
            raise RuntimeError(f"expected fingerprint {fingerprint}, got {output}")
        checked = rows[-4:]
        index_bytes = int(checked[0][6])
        slots = int(checked[0][8]) // 4
        for i, row in enumerate(checked):
            padding = 4 * slots if i >= 2 else 0
            if (slots < keys or int(row[6]) != index_bytes + padding
                    or int(row[7]) != 8 * slots or int(row[8]) != 4 * slots
                    or row[9] != checked[i // 2 * 2][9]
                    or row[11] != checked[0][11] or int(row[11]) > int(row[9])):
                raise RuntimeError(f"inconsistent layout accounting: {row}")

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
