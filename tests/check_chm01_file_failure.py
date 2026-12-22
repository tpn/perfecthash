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


def check(exe, stage, embedded_strings):
    with tempfile.TemporaryDirectory() as tmp:
        keys = Path(tmp) / "Test.keys"
        count = 220_000 if stage == "coverage" else 64
        keys.write_bytes(struct.pack(f"<{count}I", *range(1, 2 * count, 2)))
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
        timeout = stage in ("timeout", "deadline", "allocation_timeout")
        solver_failure = timeout or stage in ("allocation", "coverage")
        if stage == "unsolved":
            # A single colliding attempt must not mask a failed prepare callback.
            args += [
                "--FixedAttempts=1",
                "--DoNotTryUseHash16Impl",
                "--Seeds=1,1,0x1010",
            ]
            marker = "PH_TEST_PREPARE_FAILED"
        elif stage == "coverage":
            args += ["--UseFastRange", "--NoFileIo", "--MaxNumberOfTableResizes=2"]
            marker = "PH_TEST_COUNTERS_RESIZED"
        else:
            # The fixed seed forces a resize request on the first attempt.
            limit = 0 if solver_failure else 6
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
        if stage == "coverage":
            expected = 0x60040082  # PH_I_MAXIMUM_NUMBER_OF_TABLE_RESIZE_EVENTS_REACHED
        elif solver_failure:
            # Timeout takes precedence over an all-graphs allocation failure.
            expected = 0x60040088 if timeout else 0x60040084
            marker = f"PH_TEST_SOLVE {expected:#x}"
        elif stage == "close_error":
            # The coordinator should name the file and report the callback error.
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
        if timeout:
            (report,) = out.glob("*.csv")
            with report.open(newline="") as stream:
                (row,) = csv.DictReader(stream)
            status = row["TableCreateResult"]
            if embedded_strings and status != "PH_I_SOLVE_TIMEOUT_EXPIRED":
                raise AssertionError(f"{stage} reported {status}")
        elif stage == "close":
            (table,) = out.rglob("*.pht1")
            if not table.stat().st_size or not Path(f"{table}:Info").stat().st_size:
                raise AssertionError("Missing table data after synchronous close")
        elif not solver_failure and stage != "close_error" and any(out.iterdir()):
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
    "allocation",
    "allocation_timeout",
    "coverage",
):
    check(sys.argv[1], fault, sys.argv[2] == "1")
