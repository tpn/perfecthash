# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Exercise file-backed creation without source or project files."""

import csv
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def run(exe, source, out, *flags, error=0):
    out.mkdir()
    args = [exe, source, out, "Chm01", "MultiplyShiftR", "And", "1",
            "--Quiet", "--BinaryOnly", *flags]
    result = subprocess.run(args, timeout=30)
    expected = error if sys.platform == "win32" else error & 0xff
    if result.returncode != expected:
        raise AssertionError(f"{args} returned {result.returncode:#x}, expected {expected:#x}")


def check_files(out, count, report=True):
    tables = list(out.rglob("*.pht1"))
    if len(tables) != count:
        raise AssertionError(f"Expected {count} tables, got {tables}")
    expected = set(tables)
    for table in tables:
        info = Path(f"{table}:Info")
        if not table.stat().st_size or not info.read_bytes():
            raise AssertionError(f"Empty table or metadata for {table}")
        if sys.platform != "win32":
            expected.add(info)
    if report:
        path, = out.glob("*.csv")
        expected.add(path)
        with path.open(newline="") as stream:
            results = [row["TableCreateResult"] for row in csv.DictReader(stream)]
        if results != ["S_OK"] * count:
            raise AssertionError(f"Unexpected table results {results}")
    files = {p for p in out.rglob("*") if p.is_file()}
    if files != expected:
        raise AssertionError(f"Unexpected output files {files ^ expected}")


create, bulk, *options = sys.argv[1:]
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    keys = root / "keys"
    keys.mkdir()
    first = keys / "First.keys"
    first.write_bytes(struct.pack("<64I", *range(1, 128, 2)))
    (keys / "Second.keys").write_bytes(struct.pack("<64I", *range(2, 129, 2)))

    run(create, first, root / "single", "--UsePreviousTableSize",
        "--InitialNumberOfTableResizes=2")
    check_files(root / "single", 1)
    cache = Path(f"{first}:Chm01_MultiplyShiftR_And.TableSize")
    if not cache.read_bytes():
        raise AssertionError("Empty table size cache")

    run(bulk, keys, root / "bulk")
    check_files(root / "bulk", 2)
    run(create, first, root / "quiet", "--SkipTestAfterCreate", "--DisableCsvOutputFile")
    check_files(root / "quiet", 1, report=False)

    if "--jit" in options:
        run(create, first, root / "jit", "--Compile", "--Jit", "--SkipTestAfterCreate")
        check_files(root / "jit", 1)

    # Force a real resize. The table and its metadata must move together.
    resized = root / "resized"
    run(create, first, resized, "--Rng=Philox43210", "--RngSeed=0",
        "--AttemptsBeforeTableResize=1", "--MaxNumberOfTableResizes=6",
        "--IncludeNumberOfTableResizeEventsInOutputPath",
        "--IncludeNumberOfTableElementsInOutputPath")
    check_files(resized, 1)
    with next(resized.glob("*.csv")).open(newline="") as stream:
        row = next(csv.DictReader(stream))
    resizes = int(row["NumberOfTableResizeEvents"])
    vertices = int(row["NumberOfVertices"])
    name = f"First_{resizes}_{vertices}_Chm01_MultiplyShiftR_And"
    if resizes < 1 or not (resized / name / f"{name}.pht1").is_file():
        raise AssertionError(f"Expected a resized table named {name}")

    # Fixed colliding seeds exercise cleanup of prepared files on solve failure.
    run(create, first, root / "failed", "--FixedAttempts=1", "--DisableCsvOutputFile",
        "--DoNotTryUseHash16Impl", "--Seeds=1,1,0x1010")
    check_files(root / "failed", 0, report=False)
    for exe, source, name in ((create, first, "one"), (bulk, keys, "many")):
        for flags, error in (
            (["--NoFileIo"], 0xE004025C),
            (["--Compile"], 0xE0040227),
            (["--CreateOnly"], 0xE004025C),
            (["--SkipTestAfterCreate", "--Compile", "--Jit", "--CreateOnly"], 0xE004025C),
        ):
            out = root / (name + flags[0])
            run(exe, source, out, *flags, error=error)
            check_files(out, 0, report=False)
