# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Check text loading through both native CLIs and the emitted C key arrays."""

import csv
import ctypes
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


E_INVALIDARG = 0x80070057
PH_I_MAXIMUM_NUMBER_OF_TABLE_RESIZE_EVENTS_REACHED = 0x60040082
PH_E_INVALID_ALGORITHM_ID = 0xE0040207
PH_E_NUM_KEYS_IS_ZERO = 0xE004020B
PH_E_KEYS_FILE_SIZE_NOT_MULTIPLE_OF_KEY_SIZE = 0xE004020F
PH_E_DUPLICATE_KEYS_DETECTED = 0xE0040211
PH_E_INVALID_KEY_SIZE = 0xE004021D
PH_E_NO_KEYS_FOUND_IN_DIRECTORY = 0xE0040344
PH_E_NOT_IMPLEMENTED = 0xE0040230
PH_E_DUPLICATE_DETECTED = 0xE0040350
PH_E_INVALID_REMARK = 0xE00403D3
PH_E_INVALID_TEXT_KEY = 0xE0040426
PH_E_TEXT_KEY_OVERFLOW = 0xE0040427


def solve(exe, source, output, *flags, error=0, error_file=None,
          hash_function="MultiplyShiftR", csv_fields=None):
    output.mkdir()
    args = [exe, source, output, "Chm01", hash_function, "And", "1",
            "--Quiet", *flags]
    result = subprocess.run(args, timeout=60, stderr=subprocess.PIPE)
    expected = error if sys.platform == "win32" else error & 0xff
    if result.returncode != expected:
        raise AssertionError(
            f"{args} returned {result.returncode:#x}, expected {expected:#x}: "
            f"{result.stderr!r}"
        )
    if error_file and error_file.encode() not in result.stderr:
        raise AssertionError(f"Missing input {error_file} in {result.stderr!r}")
    if error_file and 0 < error < 0x80000000:
        prefix = f"Informational result {error:#x} for ".encode()
        if prefix not in result.stderr:
            raise AssertionError(f"Unlabeled status in {result.stderr!r}")
    if error:
        return
    report, = output.glob("*.csv")
    if b"\0" in report.read_bytes():
        raise AssertionError(f"Embedded NUL in {report}")
    with report.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, strict=True))
    unchecked = ("--SkipKeysVerification" in flags and
                 "--TextKeys" not in flags and source.suffix.lower() != ".txt")
    for row in rows:
        if None in row or None in row.values():
            raise AssertionError(f"Wrong column count in {report}")
        for field, value in (csv_fields or {}).items():
            if row[field] != value:
                raise AssertionError(f"Incorrect {field} in {report}: {row[field]!r}")
        for bits in (32, 64):
            bitmap = row[f"KeysBitmapString{bits}"]
            if unchecked:
                if bitmap:
                    raise AssertionError(f"Unexpected bitmap in {report}")
            elif not re.fullmatch(rf"0b[01]{{{bits}}}", bitmap):
                raise AssertionError(f"Invalid {bits}-bit bitmap in {report}")
    if not rows or any(row["TableCreateResult"] != "S_OK" for row in rows):
        raise AssertionError(f"Unsolved input in {report}")
    return sorted((row["KeysName"], int(row["NumberOfKeys"])) for row in rows)


def check_keys(source, output, width, expected, *flags):
    solve(create, source, output, *flags)
    path, = output.glob("*/*_Keys.c")
    text = path.read_text()
    if f"_OriginalKeySizeInBytes = {width};" not in text:
        raise AssertionError(f"Expected {width}-byte keys in {path}")
    words = [int(key, 16) for key in re.findall(r"0x[\da-fA-F]+", text)]
    fmt = {1: "B", 2: "H", 4: "I", 8: "Q"}[width]
    if struct.pack(f"<{len(words)}{fmt}", *words) != expected:
        raise AssertionError(f"Incorrect key values or ordering in {path}")


create, bulk, data = sys.argv[1:]
with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
    root = Path(tmp)
    source = root / "Test.TxT"
    shutil.copyfile(Path(data) / "mshtml-37209.txt", source)
    check_keys(source, root / "sample", 4,
               (Path(data) / "mshtml-37209.keys").read_bytes())

    source.write_bytes(
        b"\xef\xbb\xbf\t# comment\r\n \t\n\t0Xff\t// 255\n // 42\r\n"
        b"0010# decimal\r\n  0xFFFFFFFF \r\n0\n0x1\t"
    )
    values = (0, 1, 10, 255, 0xffffffff)
    check_keys(source, root / "small", 4, struct.pack("<5I", *values))
    check_keys(source, root / "wide", 8, struct.pack("<5Q", *values),
               "--KeySizeInBytes=8")

    for invalid in ("0", "4294967300", "4garbage"):
        solve(create, source, root / f"width{invalid}",
              f"--KeySizeInBytes={invalid}", error=PH_E_INVALID_KEY_SIZE)

    source.write_bytes(b"3\n4294967296\n18446744073709551615\n0X100000003")
    check_keys(source, root / "auto", 8,
               struct.pack("<4Q", 3, 1 << 32, (1 << 32) + 3, (1 << 64) - 1))
    solve(create, source, root / "narrow", "--KeySizeInBytes=4",
          error=PH_E_TEXT_KEY_OVERFLOW)

    for width, fmt in ((1, "B"), (2, "H")):
        flag = f"--KeySizeInBytes={width}"
        limit = 1 << (8 * width)
        binary = root / "Narrow.keys"
        binary.write_bytes(struct.pack(f"<4{fmt}", 1, 3, 8, limit - 1))
        check_keys(binary, root / f"bin{width}", width, binary.read_bytes(), flag)
        source.write_text(f"1\n{limit}\n")
        solve(create, source, root / f"overflow{width}", flag,
              error=PH_E_TEXT_KEY_OVERFLOW)

    binary = root / "Zero.keys"
    for width, fmt in ((1, "B"), (2, "H"), (4, "I"), (8, "Q")):
        high = 1 << (width * 8 - 4)
        for order, values in (("sorted", (0, 1, 2, 3, high)),
                              ("unsorted", (1, 2, 0, 3, high))):
            binary.write_bytes(struct.pack(f"<5{fmt}", *values))
            check_keys(binary, root / f"zero{width}{order}", width,
                       binary.read_bytes(), f"--KeySizeInBytes={width}",
                       "--SkipKeysVerification", "--MaxAttempts=128",
                       "--MaxNumberOfTableResizes=0")

    for stem, width, fmt in (("K8", 1, "B"), ("K16", 2, "H"),
                             ("K32", 4, "I"), ("K64", 8, "Q"),
                             ("Ids164", 4, "I"), ("Ids1-64", 8, "Q"),
                             ("Keys-31016", 4, "I"), ("K", 4, "I")):
        binary = root / f"{stem}.keys"
        binary.write_bytes(struct.pack(f"<4{fmt}", 1, 3, 7, 9))
        check_keys(binary, root / f"infer{stem}", width, binary.read_bytes(),
                   "--TryInferKeySizeFromKeysFilename")

    partial = root / "Partial.keys"
    partial.write_bytes(struct.pack("<I", 1) + b"x")
    solve(create, partial, root / "partial", "--KeySizeInBytes=4",
          error=PH_E_KEYS_FILE_SIZE_NOT_MULTIPLE_OF_KEY_SIZE)

    for index, (payload, error) in enumerate((
        (b" \t # empty\r\n// no keys", PH_E_NUM_KEYS_IS_ZERO),
        (b"1\n-2\n3", PH_E_INVALID_TEXT_KEY),
        (b"0x\n", PH_E_INVALID_TEXT_KEY),
        (b"0X // no digits", PH_E_INVALID_TEXT_KEY),
        (b"1234junk", PH_E_INVALID_TEXT_KEY),
        (b"12\x003", PH_E_INVALID_TEXT_KEY),
        (b"1 2", PH_E_INVALID_TEXT_KEY),
        (b"1\r2", PH_E_INVALID_TEXT_KEY),
        (b"5\r\n1\r", PH_E_INVALID_TEXT_KEY),
        (b"1 # note\r2\n3\n", PH_E_INVALID_TEXT_KEY),
        (b"1 // note\r2\n3\n", PH_E_INVALID_TEXT_KEY),
        (b"1\n// note\r", PH_E_INVALID_TEXT_KEY),
        (b"2/3", PH_E_INVALID_TEXT_KEY),
        (b"0x10000000000000000", PH_E_TEXT_KEY_OVERFLOW),
        (b"18446744073709551616", PH_E_TEXT_KEY_OVERFLOW),
        (b"12\n9\n0xc", PH_E_DUPLICATE_KEYS_DETECTED),
        (b"0x100000000\n1\n4294967296", PH_E_DUPLICATE_KEYS_DETECTED),
    )):
        source.write_bytes(payload)
        solve(create, source, root / f"bad{index}", "--NoFileIo", error=error)

    # Text input must still reject duplicates with the binary fast path set.
    source.write_bytes(b"7\n8\n7")
    solve(create, source, root / "skip", "--SkipKeysVerification",
          "--NoFileIo", error=PH_E_DUPLICATE_KEYS_DETECTED)

    # Overlapping stems must be processed only once per invocation.
    keys = root / "keys"
    keys.mkdir()
    (keys / "A.keys").write_bytes(struct.pack("<4I", 1, 3, 5, 7))
    (keys / "Directory.txt").mkdir()
    solve(bulk, keys, root / "no-text", "--TextKeys", "--NoFileIo",
          error=PH_E_NO_KEYS_FOUND_IN_DIRECTORY)
    (keys / "A.txt").write_bytes(b"3\n5\n1")
    budget = ("--TextKeys", "--NoFileIo", "--AttemptsBeforeTableResize=0",
              "--MaxNumberOfTableResizes=0", "--DisableCsvOutputFile")
    solve(bulk, keys, root / "budget", *budget, error_file="A.txt",
          error=PH_I_MAXIMUM_NUMBER_OF_TABLE_RESIZE_EVENTS_REACHED)
    if sys.platform != "win32":
        def check_closed_pipe(command, status):
            reader, writer = os.pipe()
            os.close(reader)
            with os.fdopen(writer, "wb") as pipe:
                result = subprocess.run(command, stderr=pipe, timeout=60)
            if result.returncode != status:
                raise AssertionError(
                    f"Closed diagnostic pipe returned {result.returncode}, "
                    f"expected {status} for {command}"
                )

        common = [root / "budget", "Chm01", "MultiplyShiftR", "And", "1", "--Quiet"]
        source.write_bytes(b"0x\n")
        check_closed_pipe([create, source, *common, "--NoFileIo",
                           "--DisableCsvOutputFile"], PH_E_INVALID_TEXT_KEY & 0xff)
        args = [bulk, keys, *common, *budget]
        expected = PH_I_MAXIMUM_NUMBER_OF_TABLE_RESIZE_EVENTS_REACHED & 0xff
        check_closed_pipe(args, expected)
        if sys.platform == "linux" and Path("/dev/full").is_char_device():
            with open("/dev/full", "r+b", buffering=0) as full:
                result = subprocess.run(args, stderr=full, timeout=60)
            if result.returncode != expected:
                raise AssertionError("A failed diagnostic changed the bulk result")
    (keys / "B.tXt").write_bytes(b"6\n0x100000006\n9\n3\n10")
    if sys.platform != "win32":
        (keys / "Missing.keys").symlink_to("Absent")
        (keys / "Missing.txt").symlink_to("Absent")
    if solve(bulk, keys, root / "binary", "--NoFileIo") != [("A", 4)]:
        raise AssertionError("Default bulk discovery must use binary keys only")
    solve(bulk, keys, root / "unchecked", "--NoFileIo", "--SkipKeysVerification")
    rows = solve(bulk, keys, root / "text", "--TextKeys", "--NoFileIo")
    if rows != [("A", 3), ("B", 5)]:
        raise AssertionError(f"Incorrect text bulk selection: {rows}")
    solve(bulk, keys, root / "bulk4", "--TextKeys", "--KeySizeInBytes=4",
          "--NoFileIo", error=PH_E_TEXT_KEY_OVERFLOW, error_file="B.tXt")

    # Only B needs 64-bit keys. Its working width depends on projection,
    # and neither mode should change the widths of A or C.
    (keys / "C.txt").write_bytes(b"5\n7\n11\n13\n")
    solve(bulk, keys, root / "unsupported", "--TextKeys", "--NoFileIo",
          "--DisableImplicitKeyDownsizing", hash_function="Mulshrolate2RX",
          error=PH_E_NOT_IMPLEMENTED, error_file="B.tXt")
    for mode, flags, wide in (
        ("native", ("--DisableImplicitKeyDownsizing",), 8),
        ("projected", (), 4),
    ):
        output = root / f"mixed-{mode}"
        rows = solve(bulk, keys, output, "--TextKeys", *flags)
        if rows != [("A", 3), ("B", 5), ("C", 4)]:
            raise AssertionError(f"Incorrect mixed-width selection {rows}")
        for name, original, working in (("A", 4, 4), ("B", 8, wide), ("C", 4, 4)):
            path, = output.glob(f"*/{name}_*_Keys.c")
            text = path.read_text()
            if (f"_OriginalKeySizeInBytes = {original};" not in text or
                    f"_DownsizedKeySizeInBytes = {working};" not in text):
                raise AssertionError(f"Expected {original} -> {working} bytes in {path}")

    solve(bulk, keys, root / "bulk4-no-csv", "--TextKeys", "--KeySizeInBytes=4",
          "--DisableCsvOutputFile", "--NoFileIo",
          error=PH_E_TEXT_KEY_OVERFLOW, error_file="B.tXt")

    # Exercise all four CSV layouts with commas and embedded quotes.
    directory = root / ('D,"E-\u00e9' if sys.platform != "win32" else "D,E")
    directory.mkdir()
    quoted = directory / "A,B.txt"
    quoted.write_text("".join(f"{key}\n" for key in range(1, 514)))
    remark = '"quoted"'
    best = ("--FindBestGraph", "--BestCoverageType=HighestScore",
            "--FixedAttempts=32")
    for name, exe, path, flags in (("single", create, quoted, ()),
                                   ("bulk", bulk, directory, ("--TextKeys",))):
        for mode, options in (("first", ()), ("best", best)):
            fields = {"KeysFullPath": str(quoted), "Remark": remark,
                      "BestCoverageType": "HighestScore" if options else "N/A"}
            solve(exe, path, root / f"{name}-{mode}", *flags, *options,
                  "--NoFileIo", f"--Remark={remark}", csv_fields=fields)
        solve(exe, path, root / f"{name}-comma", *flags, "--Remark=first,second",
              error=PH_E_INVALID_REMARK)
        for label, control in (("cr", "\r"), ("lf", "\n")):
            output = root / f"{name}-{label}"
            solve(exe, path, output, *flags, f"--Remark=first{control}second",
                  error=E_INVALIDARG)
            if any(output.iterdir()):
                raise AssertionError(f"{exe} wrote output for a multiline remark")

    if sys.platform != "win32":
        # Exercise quote expansion near the saved command limit. POSIX
        # records the concatenation of the original argument bytes.
        output = root / "large-remark"
        prefix = '\u0100\U0001f600'
        size = 16382 - len(f"--Remark={prefix}".encode())
        remark = prefix + '"' * size
        solve(create, quoted, root / "too-long-option", "--NoFileIo",
              f"--Remark={remark}x", error=E_INVALIDARG)
        flags = ["--NoFileIo", f"--Remark={remark}"]
        args = [create, quoted, output, "Chm01", "MultiplyShiftR", "And",
                "1", "--Quiet", *flags]
        size = 32766 - len("".join(map(str, args)).encode())
        padding = ["--Quiet"] * (size // len("--Quiet"))
        command = "".join(map(str, [*args, *padding]))
        solve(create, quoted, output, *flags, *padding,
              csv_fields={"Remark": remark, "CommandLineW": command})

        # Even the smallest cached graphs embed the full C++ support code.
        source.write_text("1\n2\n")
        cache = Path(f"{source}:Chm01_MultiplyShiftRX_And.TableSize")
        cache.write_bytes(struct.pack("<Q", 4))
        output = root / "tiny"
        solve(create, source, output, "--UsePreviousTableSize", "--Remark=tail\\",
              hash_function="MultiplyShiftRX", csv_fields={"Remark": "tail\\"})
        for extension in ("h", "cpp"):
            generated, = output.glob(f"*/*_And.{extension}")
            if b"--Remark=tail\\]\n" not in generated.read_bytes():
                raise AssertionError(f"Unsafe trailing backslash in {generated}")

        # A 16-bit byte count would wrap to the existing path or flag.
        # Windows limits the entire command line before it reaches the CLI.
        suffix = "x" * (65536 // ctypes.sizeof(ctypes.c_wchar))
        output = root / "long-args"
        output.mkdir()
        for exe, path in ((bulk, keys), (create, keys / "A.txt")):
            # UTF-8 bytes preceding an ID are not numeric whitespace.
            args = [exe, path, output, "\u00e91", "MultiplyShiftR", "And",
                    "1", "--Quiet", "--NoFileIo"]
            if exe == bulk:
                args.append("--TextKeys")
            result = subprocess.run(args, timeout=60, capture_output=True)
            if result.returncode != (PH_E_INVALID_ALGORITHM_ID & 0xff):
                raise AssertionError(f"{exe} accepted a malformed algorithm ID")
            for index in (1, 2, 3, 7, "combined"):
                args = [exe, path, output, "Chm01", "MultiplyShiftR", "And",
                        "1", "--Quiet", "--NoFileIo"]
                if exe == bulk:
                    args.append("--TextKeys")
                if index == "combined":
                    # Individually valid flags exceed the combined command limit.
                    args.extend(["--Quiet"] * 6000)
                else:
                    args[index] = str(args[index]) + suffix
                result = subprocess.run(args, timeout=60, capture_output=True)
                if result.returncode != (E_INVALIDARG & 0xff) or any(output.iterdir()):
                    raise AssertionError(f"{exe} mishandled long input ({index})")

    # A.txt and A.TXT can coexist only on case-sensitive filesystems.
    for index, (first, second) in enumerate((
        ("A.txt", "A.TXT"),
        ("My-File.txt", "My_File.txt"),
        ("Other-File.txt", "other_file.TXT"),
        ("\u6f22-A.txt", "\u6f22_A.txt"),
    )):
        directory = root / f"collision-{index}"
        directory.mkdir()
        (directory / first).write_text("1\n2\n3\n")
        if (directory / second).exists():
            continue
        (directory / second).write_text("2\n4\n6\n8\n")
        output = root / f"conflict-{index}"
        solve(bulk, directory, output, "--TextKeys",
              error=PH_E_DUPLICATE_DETECTED, error_file=second)
        if any(output.iterdir()):
            raise AssertionError("Conflicting text inputs produced output")
