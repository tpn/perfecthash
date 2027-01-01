# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Solve with --TryUseJitHashFunction and require that the hash JIT was used.

Every solver graph hashes with the table's JIT-compiled routines, each
supplying its own seeds. HologramWorld needs thousands of attempts with
MultiplyShiftR, so its eight workers hash concurrently for the whole solve.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from telemetry_json_schema import read_single_result

WIDTHS = {16: (), 32: ("--DoNotTryUseHash16Impl",)}


def solve(exe, keys, output, hash_name, concurrency, *flags):
    output.mkdir()
    args = [exe, keys, output, "Chm01", hash_name, "And", str(concurrency),
            "--HashAllKeysFirst", "--NoFileIo", "--Quiet",
            f"--JsonOutput={output / 'results.jsonl'}", *flags]
    result = subprocess.run(args, timeout=600)
    if result.returncode:
        raise AssertionError(f"{args} returned {result.returncode:#x}")
    row = read_single_result(output)
    if row["table_create_result"] != "S_OK":
        raise AssertionError(f"{args} reported {row['table_create_result']}")
    return row


def solve_with_jit(exe, keys, output, hash_name, concurrency, width):
    row = solve(exe, keys, output, hash_name, concurrency,
                "--TryUseJitHashFunction", *WIDTHS[width])
    name = f"{hash_name}, {concurrency} workers, {width}-bit vertices"
    if row["used_jit_hash_function"] is not True:
        raise AssertionError(f"{name}: the winning graph did not use the hash JIT")
    if row["used_avx2_hash_function"] or row["used_avx512_hash_function"]:
        raise AssertionError(f"{name}: an AVX routine was reported beside the JIT")
    return row


create, source = sys.argv[1:]
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    keys = Path(shutil.copy(source, root))
    # Equal multipliers force a miss. No graph won, so none of the
    # winning implementation flags should be set.
    missed = root / "miss"
    missed.mkdir()
    subprocess.run([
        create, keys, missed, "Chm01", "MultiplyShiftR", "And", "1",
        "--HashAllKeysFirst", "--TryUseJitHashFunction", "--DoNotTryUseHash16Impl",
        "--NoFileIo", "--Quiet", "--FixedAttempts=1", "--Seeds=1,1,0x1010",
        f"--JsonOutput={missed / 'results.jsonl'}",
    ], check=True, timeout=60)
    miss = read_single_result(missed)
    if miss["solution_found"] or any(miss[f"used_{kind}_hash_function"]
                                     for kind in ("jit", "avx2", "avx512", "neon")):
        raise AssertionError("An unsuccessful search reported a winning hash engine")

    for width in WIDTHS:
        for hash_name, concurrency in (("MultiplyShiftR", 8),
                                       ("Mulshrolate2RX", 4),
                                       ("Mulshrolate4RX", 4),
                                       ("XorShiftMultiplyRX", 4),
                                       ("MultiplyXorShiftMultiplyRX", 4)):
            solve_with_jit(create, keys, root / f"{hash_name}-{width}",
                           hash_name, concurrency, width)

        # One worker draws the same seeds either way, so equal attempt counts
        # show that the JIT hashed every attempt exactly as the scalar code did.
        for single_hash in ("Mulshrolate2RX",
                            "XorShiftMultiplyRX",
                            "MultiplyXorShiftMultiplyRX"):
            jit = solve_with_jit(create, keys,
                                 root / f"single-jit-{single_hash}-{width}",
                                 single_hash, 1, width)
            scalar = solve(create, keys,
                           root / f"single-scalar-{single_hash}-{width}",
                           single_hash, 1, *WIDTHS[width])
            if scalar["used_jit_hash_function"] is not False:
                raise AssertionError(
                    "The hash JIT was used without being requested"
                )
            if jit["attempts"] != scalar["attempts"]:
                raise AssertionError(
                    f"{single_hash} {width}-bit vertices: the JIT solved after "
                    f"{jit['attempts']} attempts, the scalar routine after "
                    f"{scalar['attempts']}"
                )
