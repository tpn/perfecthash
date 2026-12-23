# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Exercise file-backed creation without source or project files."""

import csv
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def run(exe, source, out, *flags, error=0, binary=True):
    out.mkdir(exist_ok=True)
    args = [exe, source, out, "Chm01", "MultiplyShiftR", "And", "1", "--Quiet"]
    if binary:
        args.append("--BinaryOnly")
    args.extend(flags)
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
    resize_flags = (
        "--Rng=Philox43210", "--RngSeed=0", "--AttemptsBeforeTableResize=1",
        "--IncludeNumberOfTableResizeEventsInOutputPath",
        "--IncludeNumberOfTableElementsInOutputPath",
    )
    solve_flags = (*resize_flags, "--MaxNumberOfTableResizes=6")
    run(create, first, resized, *solve_flags)
    check_files(resized, 1)
    with next(resized.glob("*.csv")).open(newline="") as stream:
        row = next(csv.DictReader(stream))
    resizes = int(row["NumberOfTableResizeEvents"])
    vertices = int(row["NumberOfVertices"])
    name = f"First_{resizes}_{vertices}_Chm01_MultiplyShiftR_And"
    if resizes < 1 or not (resized / name / f"{name}.pht1").is_file():
        raise AssertionError(f"Expected a resized table named {name}")

    # Full output also uses the new directory name. Fixed-name project
    # files must reference the resized artifacts after the move.
    full = root / "full"
    run(create, first, full, *solve_flags, binary=False)
    project = full / name
    for file in (
        "CMakeLists.txt",
        "main.mk",
        "Cargo.toml",
        f"test_{name}_python.py",
        f"{name}.sv",
        f"{name}_SvTest.cpp",
    ):
        if name.encode() not in (project / file).read_bytes():
            raise AssertionError(f"{file} did not pick up the resized table name")

    # A second resize to the same destination archives the entire old pair.
    table = resized / name / f"{name}.pht1"
    prior = table.read_bytes(), Path(f"{table}:Info").read_bytes()
    run(create, first, resized, *solve_flags)
    check_files(resized, 2)
    archive, = (resized / "old").glob(f"{name}_*")
    saved = archive / table.name
    if not table.is_file() or (saved.read_bytes(), Path(f"{saved}:Info").read_bytes()) != prior:
        raise AssertionError("Expected the prior table and metadata in the archive")

    # Exhaust the resize budget with an existing initial directory. Closing
    # that directory must not publish it over the good table.
    initial = resized / f"First_0_{vertices >> resizes}_Chm01_MultiplyShiftR_And"
    initial.mkdir()
    marker = initial / "sentinel"
    marker.write_bytes(b"keep")
    current = table.read_bytes(), Path(f"{table}:Info").read_bytes()
    # Full generation schedules the rename during resize. Binary-only
    # generation delays it until the solve succeeds.
    for binary in (True, False):
        run(create, first, resized, *resize_flags, "--Seeds=1,1,0x1010",
            f"--MaxNumberOfTableResizes={resizes}", error=0x60040082, binary=binary)
        if marker.read_bytes() != b"keep" or list((resized / "old").iterdir()) != [archive]:
            raise AssertionError("Failed resize moved a pre-existing directory")
        if (table.read_bytes(), Path(f"{table}:Info").read_bytes()) != current:
            raise AssertionError("Failed resize changed the previous table")

    if sys.platform != "win32":
        # A pre-existing link must not redirect the archive outside the output.
        outside = root / "outside"
        outside.mkdir()
        linked = root / "linked"
        run(create, first, linked, *solve_flags)
        (linked / "old").symlink_to(outside)
        run(create, first, linked, *solve_flags, error=0xE0040224)
        if any(outside.iterdir()) or not (linked / name / table.name).is_file():
            raise AssertionError("Archive followed a symbolic link")

        # A retry must not reuse the staged output of a failed publication.
        staged, = linked.glob("PhStage_*")
        pending = staged / table.name
        pair = pending.read_bytes(), Path(f"{pending}:Info").read_bytes()
        (linked / "old").unlink()
        run(create, first, linked, *solve_flags)
        if (pending.read_bytes(), Path(f"{pending}:Info").read_bytes()) != pair:
            raise AssertionError("Retry modified a prior staging directory")
        if list(linked.glob("PhStage_*")) != [staged]:
            raise AssertionError("Successful retry left a new staging directory")

        # The published file fits in one component but appending the
        # archive timestamp to the entire directory name would not.
        long_keys = root / ("X" * 212 + ".keys")
        long_keys.write_bytes(first.read_bytes())
        long_out = root / "long"
        for _ in range(2):
            run(create, long_keys, long_out)
        check_files(long_out, 2)

        if sys.platform.startswith("linux"):
            def at_limit(relative, extra=0):
                limit = os.pathconf(root, "PC_PATH_MAX")
                length = limit - 1 - len(os.fsencode(f"/{relative}")) + extra
                parent = root
                while length - len(os.fsencode(parent)) > 240:
                    parent /= "d" * 199
                parent.mkdir(parents=True, exist_ok=True)
                return parent / ("d" * (length - len(os.fsencode(parent)) - 1))

            # The staged paths fit, but the live metadata needs another byte.
            live, = long_out.glob("*/*.pht1")
            deep = at_limit(f"{live.relative_to(long_out)}:Info", extra=1)
            run(create, long_keys, deep, error=0xE0040258)
            if any(p.is_dir() for p in deep.iterdir()):
                raise AssertionError("Published an inaccessible metadata path")

            # A short name leaves little room for an archive timestamp.
            short = "First_Chm01_MultiplyShiftR_And"
            fits = at_limit(f"{short}/{short}.pht1:Info")
            for _ in range(2):
                run(create, first, fits)
            check_files(fits, 2)

            # The longest file in the prior directory can be a project
            # that is absent from the incoming binary-only output.
            filename = f"{short}_BenchmarkIndexExe.vcxproj"
            mixed = at_limit(f"{short}/{filename}")
            run(create, first, mixed, binary=False)
            original = (mixed / short / filename).read_bytes()
            run(create, first, mixed)
            archived, = (mixed / "old").iterdir()
            if (archived / filename).read_bytes() != original:
                raise AssertionError("Lost the archived project")

    # Reusing a cached size starts in the previous destination. A failed
    # solve must leave the published pair byte-for-byte intact.
    cached = root / "cached"
    size_flags = ("--UsePreviousTableSize", "--IncludeNumberOfTableElementsInOutputPath",
                  "--DoNotTryUseHash16Impl")
    run(create, first, cached, *size_flags, "--Rng=Philox43210", "--RngSeed=0")
    check_files(cached, 1)
    published, = cached.rglob("*.pht1")
    metadata = Path(f"{published}:Info")
    previous = published.read_bytes(), metadata.read_bytes()
    run(create, first, cached, *size_flags, "--FixedAttempts=1", "--Seeds=1,1,0x1010")
    with next(cached.glob("*.csv")).open(newline="") as stream:
        success, failure = csv.DictReader(stream)
    if (success["NumberOfVertices"] != failure["NumberOfVertices"] or
            failure["TableCreateResult"] != "PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION"):
        raise AssertionError("Expected an unsuccessful solve at the cached size")
    if (published.read_bytes(), metadata.read_bytes()) != previous:
        raise AssertionError("Failed solve replaced cached output")
    if list(cached.glob("PhStage_*")):
        raise AssertionError("Failed solve left a staging directory")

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
