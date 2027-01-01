# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

import signal
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from telemetry_json_schema import read_results

PH_E_SYSTEM_CALL_FAILED = 0xE0040224
PH_E_NO_KEYS_FOUND_IN_DIRECTORY = 0xE0040344
PH_E_DUPLICATE_KEYS_DETECTED = 0xE0040211
PH_E_CTRL_C_PRESSED = 0xE0040352
PH_E_TRY_USE_AVX2_HASH_FUNC_FLAG_REQUIRE_HASH_ALL_KEYS_FIRST = 0xE00403D1
PH_E_TRY_USE_AVX512_HASH_FUNC_FLAG_REQUIRE_HASH_ALL_KEYS_FIRST = 0xE00403D2
PH_E_TRY_USE_JIT_HASH_FUNC_FLAG_REQUIRE_HASH_ALL_KEYS_FIRST = 0xE004041D
PH_I_SOLVE_TIMEOUT_EXPIRED = 0x60040088


def command(exe, source, output, *flags, report=True):
    output.mkdir()
    if report:
        flags = (*flags, f"--JsonOutput={output / 'results.jsonl'}")
    return [exe, source, output, "Chm01", "MultiplyShiftR", "And", "1",
            "--NoFileIo", "--Quiet", *flags]


def exit_status(hresult):
    if sys.platform == "win32":
        return hresult
    # POSIX keeps the low byte. A failure that ends in a zero byte exits with 1.
    return hresult & 0xff or (1 if hresult & 0x80000000 else 0)


def check_status(result, expected_hresult):
    expected = exit_status(expected_hresult)
    if result.returncode != expected:
        raise AssertionError(
            f"{result.args} returned {result.returncode:#x}, expected {expected:#x}"
        )


def check(exe, source, output, expected_hresult, *flags, report=True):
    args = command(exe, source, output, *flags, report=report)
    result = subprocess.run(args, timeout=30)
    check_status(result, expected_hresult)


def check_rows(output, expected):
    report = output / "results.jsonl"
    rows = [(row["keys_name"], row["table_create_result"])
            for row in read_results(output)]
    if rows != expected:
        raise AssertionError(f"{report} contained {rows!r}, expected {expected!r}")


create, bulk_create = sys.argv[1:]
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    keys = root / "keys"
    keys.mkdir()
    path = keys / "Test.keys"
    check(
        bulk_create,
        root / "no-such-directory",
        root / "missing-dir",
        PH_E_SYSTEM_CALL_FAILED,
    )
    check(bulk_create, keys, root / "empty-dir", PH_E_NO_KEYS_FOUND_IN_DIRECTORY)
    check(create, path, root / "missing", PH_E_SYSTEM_CALL_FAILED)
    path.write_bytes(struct.pack("<4I", 1, 1, 3, 5))
    check(bulk_create, keys, root / "duplicate", PH_E_DUPLICATE_KEYS_DETECTED)
    if (root / "duplicate/results.jsonl").exists():
        raise AssertionError("An invalid first input left an incomplete bulk report")
    path.write_bytes(struct.pack("<4I", 1, 3, 5, 7))
    check(create, path, root / "create", 0)
    check(bulk_create, keys, root / "bulk", 0)
    for name in ("create", "bulk"):
        check_rows(root / name, [("Test", "S_OK")])

    # Each of these ways to hash keys needs them all hashed up front.
    for flag, expected in (
        ("Avx2", PH_E_TRY_USE_AVX2_HASH_FUNC_FLAG_REQUIRE_HASH_ALL_KEYS_FIRST),
        ("Avx512", PH_E_TRY_USE_AVX512_HASH_FUNC_FLAG_REQUIRE_HASH_ALL_KEYS_FIRST),
        ("Jit", PH_E_TRY_USE_JIT_HASH_FUNC_FLAG_REQUIRE_HASH_ALL_KEYS_FIRST),
    ):
        check(create, path, root / f"hash-keys-later-{flag}", expected,
              "--DoNotHashAllKeysFirst", f"--TryUse{flag}HashFunction")

    # Equal multipliers and shifts select identical vertices on every attempt.
    bad_seeds = ("--DoNotTryUseHash16Impl", "--Seeds=1,1,0x1010")
    for exe, source, name in ((create, path, "single"), (bulk_create, keys, "batch")):
        for index, path_arg in enumerate(("", "x\ny", "x\ry")):
            invalid = root / f"{name}-invalid-{index}"
            check(exe, source, invalid, 0x80070057, f"--JsonOutput={path_arg}",
                  report=False)
            if any(invalid.iterdir()):
                raise AssertionError(f"{exe} wrote output for an invalid path")

        fixed = root / f"{name}-fixed"
        check(exe, source, fixed, 0, *bad_seeds, "--FixedAttempts=1")
        check_rows(
            fixed, [("Test", "PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION")]
        )
        timed = root / f"{name}-timed"
        check(exe, source, timed, PH_I_SOLVE_TIMEOUT_EXPIRED, *bad_seeds,
              "--MaxSolveTimeInSeconds=1")
        check_rows(timed, [("Test", "PH_I_SOLVE_TIMEOUT_EXPIRED")])
        silent = root / f"{name}-no-report"
        check(exe, source, silent, PH_I_SOLVE_TIMEOUT_EXPIRED, *bad_seeds,
              "--MaxSolveTimeInSeconds=1", report=False)
        if any(silent.iterdir()):
            raise AssertionError(f"{exe} produced a report without --JsonOutput")

        if sys.platform != "win32":
            # Opening the report confirms the signal handler is installed. With
            # fixed colliding seeds and no timeout the solver waits for SIGINT.
            interrupted = root / f"{name}-interrupt"
            args = command(exe, source, interrupted, *bad_seeds)
            with subprocess.Popen(args, stdout=subprocess.PIPE) as proc:
                try:
                    deadline = time.monotonic() + 30
                    while not (interrupted / "results.jsonl").exists():
                        if proc.poll() is not None or time.monotonic() >= deadline:
                            raise AssertionError(f"{exe} did not open its report")
                        time.sleep(0.01)
                    proc.send_signal(signal.SIGINT)
                    stdout, _ = proc.communicate(timeout=15)
                    check_status(proc, PH_E_CTRL_C_PRESSED)
                    if b"Ctrl-C" in stdout:
                        raise AssertionError("SIGINT handler wrote to stdout")
                    if (interrupted / "results.jsonl").exists():
                        raise AssertionError(
                            f"{exe} retained a report for its cancelled first input"
                        )
                finally:
                    if proc.poll() is None:
                        proc.kill()

    (keys / "Other.keys").touch()
    # Native directory traversal order can differ by filesystem.
    first, second = keys.iterdir()
    first.write_bytes(struct.pack("<4I", 1, 3, 5, 7))
    second.write_bytes(struct.pack("<4I", 1, 1, 3, 5))
    mixed = root / "mixed"
    check(bulk_create, keys, mixed, PH_E_DUPLICATE_KEYS_DETECTED)
    check_rows(mixed, [(first.stem, "S_OK")])
    timed_mixed = root / "mixed-after-timeout"
    check(bulk_create, keys, timed_mixed, PH_E_DUPLICATE_KEYS_DETECTED,
          *bad_seeds, "--MaxSolveTimeInSeconds=1")
    check_rows(timed_mixed, [(first.stem, "PH_I_SOLVE_TIMEOUT_EXPIRED")])
