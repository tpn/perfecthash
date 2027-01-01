# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Exercise CHM01 file rollback and synchronous close after a rejected job."""

import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from telemetry_json_schema import read_single_result


def check(exe, stage):
    with tempfile.TemporaryDirectory() as tmp:
        keys = Path(tmp) / "Test.keys"
        count = 64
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
            f"--JsonOutput={out / 'results.jsonl'}",
            "--Rng=Philox43210",
            "--RngSeed=0",
        ]
        timeout = stage in ("timeout", "deadline", "allocation_timeout")
        solver_failure = timeout or stage == "allocation"
        if stage == "unsolved":
            # A single colliding attempt must not mask a failed prepare callback.
            args += [
                "--FixedAttempts=1",
                "--DoNotTryUseHash16Impl",
                "--Seeds=1,1,0x1010",
            ]
            marker = "PH_TEST_PREPARE_FAILED"
        elif solver_failure:
            args += ["--MaxSolveAttempts=1", "--Seeds=1,1,0x1010"]
        else:
            args += ["--TableElements=1024", "--MaxSolveAttempts=128"]
            marker = "PH_TEST_REJECTED"
        result = subprocess.run(
            args,
            timeout=10,
            capture_output=True,
            text=True,
            env=dict(os.environ, PH_TEST_FILE_FAILURE=stage),
        )
        if solver_failure:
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
        if solver_failure:
            status = read_single_result(out)["table_create_result"]
            expected_status = (
                "PH_I_SOLVE_TIMEOUT_EXPIRED" if timeout
                else "PH_I_FAILED_TO_ALLOCATE_MEMORY_FOR_ALL_GRAPHS"
            )
            if status != expected_status:
                raise AssertionError(f"{stage} reported {status}")
        elif stage == "close":
            (table,) = out.rglob("*.pht1")
            if not table.stat().st_size or not Path(f"{table}:Info").stat().st_size:
                raise AssertionError("Missing table data after synchronous close")
        elif stage != "close_error" and any(out.iterdir()):
            raise AssertionError(f"{stage} left files behind after rollback")


for fault in (
    "prepare",
    "save",
    "close",
    "unsolved",
    "close_error",
    "timeout",
    "deadline",
    "allocation",
    "allocation_timeout",
):
    check(sys.argv[1], fault)
