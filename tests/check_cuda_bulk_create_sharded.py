# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Exercise two real BulkCreate ranks on a single CUDA device."""

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from check_cuda_device_selection import visible_devices


def main():
    if not visible_devices():
        print("No visible CUDA devices")
        return 77

    exe, source = map(Path, sys.argv[1:])
    launcher = Path(__file__).resolve().parents[1] / "scripts/bulk_create_sharded.py"
    with tempfile.TemporaryDirectory() as tmp:
        keys = Path(tmp) / "keys"
        output = Path(tmp) / "output"
        keys.mkdir()
        # CheckAttemptShard's raw winning draw and two Hologram prefixes.
        # A serial peel found first hits at 3 and 2,409,991 respectively.
        spread = [
            1 + 4 * i + ((((i ^ (i >> 7)) * 0x9E3779B9) & 0xFFFFFFFF) >> 30)
            for i in range(3008)
        ]
        (keys / "Spread.keys").write_bytes(struct.pack("<3008I", *spread))
        data = source.read_bytes()
        (keys / "Early.keys").write_bytes(data[: 6752 * 4])
        (keys / "Long.keys").write_bytes(data[: 12288 * 4])

        # The launcher checks zero resizes, coverage and all rank CSVs.
        # The number of peers still in flight at publication can vary.
        cmd = [
            sys.executable,
            "-B",
            launcher,
            "--exe",
            exe,
            "--gpus",
            "0,0",
            "--seed",
            "12345",
            "--attempts",
            "1901",
            "--timeout",
            "60",
            keys,
            output,
        ]
        process = subprocess.run(cmd)
        if process.returncode:
            for log in output.glob("*/stderr.log"):
                print(log, log.read_text(errors="replace")[-2000:])
            process.check_returncode()
        tables = json.loads((output / "summary.json").read_text())["tables"]
        for name, winner, rank, seeds in (
            ("Early.keys", 3, 0, [3552926975, 2131928965, 487592192]),
            ("Spread.keys", 1900, 1, [1828714831, 3552235572, 153033472]),
            ("Long.keys", None, None, None),
        ):
            row = tables[name]
            if (row["winner"], row["rank"], row["seeds"]) != (winner, rank, seeds):
                raise AssertionError(f"Unexpected result for {name}: {row}")
        if [s["attempts"] for s in tables["Long.keys"]["shards"]] != [951, 950]:
            raise AssertionError("Both shards must exhaust their share of 1,901 draws")
    return 0


if __name__ == "__main__":
    sys.exit(main())
