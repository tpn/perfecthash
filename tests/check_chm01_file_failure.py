# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Exercise CHM01 file rollback and synchronous close after a rejected job."""

import csv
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
        ]
        timeout = stage in ("timeout", "deadline")
        if stage == "unsolved":
            # A single colliding attempt must not mask a failed prepare callback.
            args += [
                "--FixedAttempts=1",
                "--DoNotTryUseHash16Impl",
                "--Seeds=1,1,0x1010",
            ]
            marker = "PH_TEST_PREPARE_FAILED"
        else:
            # The fixed seed forces a resize request on the first attempt.
            limit = 0 if timeout else 6
            args += [
                "--AttemptsBeforeTableResize=1",
                f"--MaxNumberOfTableResizes={limit}",
            ]
            marker = "PH_TEST_REMAP" if stage == "remap" else "PH_TEST_REJECTED"
        result = subprocess.run(
            args,
            timeout=10,
            capture_output=True,
            text=True,
            env=dict(os.environ, PH_TEST_FILE_FAILURE=stage),
        )
        if timeout:
            (report,) = out.glob("*.csv")
            with report.open(newline="") as stream:
                (row,) = csv.DictReader(stream)
            status = row["TableCreateResult"]
            if status != "PH_I_SOLVE_TIMEOUT_EXPIRED" or result.returncode != 0x88:
                raise AssertionError(
                    f"{stage} reported {status} with exit {result.returncode}"
                )
            return
        # The coordinator should name the file and report the callback error.
        if stage == "close_error":
            expected = 0xE0040245  # PH_E_FILE_LOCKED
            marker = (
                "CreatePerfectHashTableImplChm01_ErrorDuringCloseTableFile "
                f"failed with error: {expected:#x}"
            )
        else:
            expected = 0 if stage == "close" else 0xE0040224  # PH_E_SYSTEM_CALL_FAILED
        if marker not in result.stderr or result.returncode != (expected & 0xFF):
            raise AssertionError(
                f"{stage} returned {result.returncode}\n{result.stderr}"
            )
        if stage == "close":
            (table,) = out.rglob("*.pht1")
            if not table.stat().st_size or not Path(f"{table}:Info").stat().st_size:
                raise AssertionError("Missing table data after synchronous close")
        elif stage != "close_error" and any(out.iterdir()):
            raise AssertionError(f"{stage} left files behind after rollback")


for fault in (
    "prepare",
    "save",
    "close",
    "remap",
    "unsolved",
    "close_error",
    "timeout",
    "deadline",
):
    check(sys.argv[1], fault)
