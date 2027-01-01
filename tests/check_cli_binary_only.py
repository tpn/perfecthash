# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Exercise file-backed creation without source or project files."""

import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from telemetry_json_schema import read_results, read_single_result


def run(exe, source, out, *flags, error=0, binary=True, report=True):
    out.mkdir(exist_ok=True)
    args = [exe, source, out, "Chm01", "MultiplyShiftR", "And", "1", "--Quiet"]
    if binary:
        args.append("--BinaryOnly")
    if report:
        args.append(f"--JsonOutput={out / 'results.jsonl'}")
    args.extend(flags)
    result = subprocess.run(args, timeout=30)
    expected = error if sys.platform == "win32" else error & 0xff
    if result.returncode != expected:
        raise AssertionError(
            f"{args} returned {result.returncode:#x}, expected {expected:#x}"
        )


def check_files(out, count, report=True, rows=1):
    tables = list(out.rglob("*.pht1"))
    if len(tables) != count:
        raise AssertionError(f"Expected {count} tables, got {tables}")
    expected = set(tables)
    for table in tables:
        info = Path(f"{table}:Info")
        if not table.stat().st_size or not info.read_bytes():
            raise AssertionError(f"Empty table or metadata for {table}")
        header = info.read_bytes()
        if len(header) < 232 or header[168:200] != bytes(32):
            raise AssertionError("Incorrect reserved slots in table metadata")
        if sys.platform != "win32":
            expected.add(info)
    if report:
        # Each invocation truncates its report even when older tables are archived.
        expected.add(out / "results.jsonl")
        results = [row["table_create_result"] for row in read_results(out)]
        if results != ["S_OK"] * rows:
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

    run(create, first, root / "single", "--TableElements=512")
    check_files(root / "single", 1)
    if len(list(keys.iterdir())) != 2:
        raise AssertionError("Table creation wrote to the input directory")

    run(bulk, keys, root / "bulk")
    check_files(root / "bulk", 2, rows=2)
    run(create, first, root / "quiet", "--SkipTestAfterCreate", report=False)
    check_files(root / "quiet", 1, report=False)

    if "--jit" in options:
        run(create, first, root / "jit", "--Compile", "--Jit", "--SkipTestAfterCreate")
        check_files(root / "jit", 1)

    # Both files must use the requested element count from the outset.
    sized = root / "sized"
    size_flags = (
        "--Rng=Philox43210", "--RngSeed=0", "--TableElements=512",
        "--IncludeNumberOfTableElementsInOutputPath",
    )
    solve_flags = (*size_flags, "--MaxSolveAttempts=128")
    run(create, first, sized, *solve_flags)
    check_files(sized, 1)
    vertices = read_single_result(sized)["number_of_vertices"]
    name = f"First_{vertices}_Chm01_MultiplyShiftR_And"
    if vertices != 512 or not (sized / name / f"{name}.pht1").is_file():
        raise AssertionError(f"Expected a table named {name}")

    # Full output must reference the same artifacts.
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
            raise AssertionError(f"{file} did not pick up the sized table name")

    # A second solve archives the entire old pair.
    table = sized / name / f"{name}.pht1"
    prior = table.read_bytes(), Path(f"{table}:Info").read_bytes()
    run(create, first, sized, *solve_flags)
    check_files(sized, 2)
    archive, = (sized / "old").glob(f"{name}_*")
    saved = archive / table.name
    if (
        not table.is_file()
        or (saved.read_bytes(), Path(f"{saved}:Info").read_bytes()) != prior
    ):
        raise AssertionError("Expected the prior table and metadata in the archive")

    # Exhaustion must preserve a published binary and its metadata.
    current = table.read_bytes(), Path(f"{table}:Info").read_bytes()
    run(create, first, sized, *size_flags, "--Seeds=1,1,0x1010",
        "--MaxSolveAttempts=1", error=0x60040082)
    if list((sized / "old").iterdir()) != [archive]:
        raise AssertionError("Failed solve archived a published table")
    if (table.read_bytes(), Path(f"{table}:Info").read_bytes()) != current:
        raise AssertionError("Failed solve changed the previous table")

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

    # A fixed draw budget must also preserve the published pair.
    fixed = root / "fixed"
    size_flags = ("--TableElements=512", "--IncludeNumberOfTableElementsInOutputPath",
                  "--DoNotTryUseHash16Impl")
    run(create, first, fixed, *size_flags, "--Rng=Philox43210", "--RngSeed=0")
    check_files(fixed, 1)
    published, = fixed.rglob("*.pht1")
    metadata = Path(f"{published}:Info")
    previous = published.read_bytes(), metadata.read_bytes()
    success = read_single_result(fixed)
    run(create, first, fixed, *size_flags, "--FixedAttempts=1", "--Seeds=1,1,0x1010")
    failure = read_single_result(fixed)
    if (
        success["number_of_vertices"] != failure["number_of_vertices"]
        or failure["table_create_result"]
        != "PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION"
    ):
        raise AssertionError("Expected an unsuccessful solve at the fixed size")
    if (published.read_bytes(), metadata.read_bytes()) != previous:
        raise AssertionError("Failed solve replaced fixed output")
    if list(fixed.glob("PhStage_*")):
        raise AssertionError("Failed solve left a staging directory")

    # Fixed colliding seeds exercise cleanup of prepared files on solve failure.
    run(create, first, root / "failed", "--FixedAttempts=1",
        "--DoNotTryUseHash16Impl", "--Seeds=1,1,0x1010", report=False)
    check_files(root / "failed", 0, report=False)
    for exe, source, name in ((create, first, "one"), (bulk, keys, "many")):
        for flags, error in (
            (["--NoFileIo"], 0xE004025C),
            (["--Compile"], 0xE0040227),
            (["--CreateOnly"], 0xE004025C),
            (
                ["--SkipTestAfterCreate", "--Compile", "--Jit", "--CreateOnly"],
                0xE004025C,
            ),
        ):
            out = root / (name + flags[0])
            run(exe, source, out, *flags, error=error)
            check_files(out, 0, report=False)
