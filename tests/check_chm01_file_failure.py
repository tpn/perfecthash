# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Exercise CHM01 file rollback and synchronous close after a rejected job."""

import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def check(exe, stage):
    with tempfile.TemporaryDirectory() as tmp:
        keys = Path(tmp) / "Test.keys"
        keys.write_bytes(struct.pack("<64I", *range(1, 128, 2)))
        out = Path(tmp) / "out"
        out.mkdir()
        # One worker and a fixed seed exercise a real resize before success.
        args = [
            exe,
            keys,
            out,
            "Chm01",
            "MultiplyShiftR",
            "And",
            "1",
            "--Quiet",
            "--Rng=Philox43210",
            "--RngSeed=0",
            "--AttemptsBeforeTableResize=1",
            "--MaxNumberOfTableResizes=6",
        ]
        result = subprocess.run(
            args,
            timeout=10,
            capture_output=True,
            text=True,
            env=dict(os.environ, PH_TEST_FILE_FAILURE=stage),
        )
        marker = "PH_TEST_REMAP" if stage == "remap" else "PH_TEST_REJECTED"
        # Linux reports the low byte of PH_E_SYSTEM_CALL_FAILED.
        expected = 0 if stage == "close" else (0xE0040224 & 0xFF)
        if marker not in result.stderr or result.returncode != expected:
            raise AssertionError(
                f"{stage} returned {result.returncode}\n{result.stderr}"
            )
        if stage == "close":
            (table,) = out.rglob("*.pht1")
            if not table.stat().st_size or not Path(f"{table}:Info").stat().st_size:
                raise AssertionError("Missing table data after synchronous close")
        elif any(out.iterdir()):
            raise AssertionError(f"{stage} left files behind after rollback")


for fault in ("prepare", "save", "close", "remap"):
    check(sys.argv[1], fault)
