#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Check the exact Chm02 sector and line objective against ordered replay."""

import csv
import ctypes
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def cooperative_launch():
    driver = (ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else
              ctypes.CDLL("libcuda.so.1"))
    device = ctypes.c_int()
    supported = ctypes.c_int()
    # CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH for the first visible device.
    if (driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(device), 0) or
            driver.cuDeviceGetAttribute(ctypes.byref(supported), 95, device)):
        raise RuntimeError("Unable to check cooperative launch support")
    return bool(supported.value)


def solve(root, name, budget, *flags, start=0, unsolved=False, save=False):
    output = root / name
    output.mkdir()
    keys = root / "World.keys"
    subset = struct.unpack_from("<512I", keys.read_bytes(), start * 4)
    command = [
        sys.argv[1], keys, output, "Chm02", "MultiplyShiftRX", "And", "1",
        "--CuConcurrency=1", "--TableElements=131072",
        "--DoNotTryUseHash16Impl", "--FindBestGraph", "--Rng=Philox43210",
        "--RngSeed=50903", "--CuRngSeed=50903", f"--FixedAttempts={budget}",
        "--BestCoverageType=LowestGpuSectorsThenCacheLines",
        "--KeysSubset=" + ",".join(map(str, subset)), *flags,
    ]
    if not save:
        command.append("--NoFileIo")
    env = os.environ.copy()
    for key in list(env):
        if key in ("PH_DEBUG_CUDA_CHM02", "PH_VERIFY_CUDA_BATCH") or key.startswith(
            "PH_FORCE_CUDA_"
        ):
            del env[key]
    # A completed fixed budget returns success even without a solution.
    # The CSV retains the table creation status in both cases.
    subprocess.run(command, env=env, check=True, timeout=120)
    report, = output.glob("*.csv")
    with report.open(newline="") as stream:
        row, = csv.DictReader(stream)
    expected = "PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION" if unsolved else "S_OK"
    if unsolved and sys.argv[3] == "0":
        expected = "Unknown"
    if row["TableCreateResult"] != expected:
        raise AssertionError((name, row["TableCreateResult"]))
    return row


def winner(row):
    record = int(row["NewBestGraphCount"])
    return tuple(int(row[key]) for key in (
        "Attempts", "AttemptThatFoundBestGraph", f"BestGraph{record}_Value",
        "NumberOfUsedCacheLines", "Seed1", "Seed2", "Seed3",
    ))


with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    (root / "World.keys").write_bytes(Path(sys.argv[2]).read_bytes())

    # An independent Philox and union-find replay places the first feasible
    # draw at rank 64. A single packet of 20 misses it. FixedAttempts wins
    # over BestCoverageAttempts, which requires ordinary progress records.
    ranked = solve(root, "refill", 2048)
    ordered = solve(root, "ordered", 2048, "--BestCoverageAttempts=1")
    expected = (2048, 1479, 923, 890, 1295368949, 1360251397, 4623)
    if winner(ranked) != expected or winner(ordered) != expected:
        raise AssertionError((winner(ranked), winner(ordered)))
    if cooperative_launch():
        if int(ranked["NumberOfSolutionsFound"]) != 1:
            raise AssertionError("Expected just the selected graph to be registered")
        if float(ranked["SolutionsFoundRatio"]) or int(ranked["PredictedAttempts"]):
            raise AssertionError("Cannot estimate feasibility from one winner")
    elif int(ranked["NumberOfSolutionsFound"]) != 183:
        raise AssertionError("Expected ordered fallback without cooperative launch")
    if int(ordered["NumberOfSolutionsFound"]) != 183:
        raise AssertionError("Expected all solutions in the ordered search")

    upper = solve(root, "upper", 8192, save=True)
    table, = (root / "upper").rglob("*.pht1")
    if table.stat().st_size != 131072 * 4:
        raise AssertionError("Unexpected assignment size")
    if winner(upper)[:4] != (8192, 4870, 770, 690):
        raise AssertionError(winner(upper))

    for name, budget, start in (("below", 2047, 0), ("above", 8193, 0),
                                ("other", 2048, 1)):
        row = solve(root, name, budget, start=start)
        if int(row["Attempts"]) != budget or int(row["NumberOfSolutionsFound"]) <= 1:
            raise AssertionError(f"{name} should use the exhaustive search")

    target = solve(root, "target", 2048, "--BestCoverageTargetValue=1024")
    if winner(target)[:4] != (45, 45, 1012, 971):
        raise AssertionError(winner(target))

    # A repeated key produces parallel edges that can never peel. Bypass
    # input validation to exercise every packet, including the short tail.
    keys = root / "World.keys"
    data = keys.read_bytes()
    keys.write_bytes(data[:-4] + data[-8:-4])
    row = solve(root, "unsolved", 2049, "--SkipKeysVerification", unsolved=True)
    if int(row["Attempts"]) != 2049 or int(row["NumberOfSolutionsFound"]):
        raise AssertionError("Expected complete exhaustion")
