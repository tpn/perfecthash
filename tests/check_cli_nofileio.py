# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Check fixed sizing, attempt budgets and read-only input under --NoFileIo."""

import csv
import random
import struct
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

PH_E_INVALID_MASK_FUNCTION_ID = 0xE0040209


def solve(exe, source, output, *flags, expected_error=0, mask="And",
          hash_name="MultiplyShiftR", workers=1, expected_draws=None):
    output.mkdir()
    args = [exe, source, output, "Chm01", hash_name, mask, str(workers),
            "--Quiet", *flags]
    result = subprocess.run(args, timeout=30)
    expected = expected_error if sys.platform == "win32" else expected_error & 0xff
    if result.returncode != expected:
        raise AssertionError(
            f"{args} returned {result.returncode:#x}, expected {expected:#x}"
        )
    if expected_error:
        return
    report, = output.glob("*.csv")
    with report.open(newline="") as stream:
        row, = csv.DictReader(stream)
    if row["TableCreateResult"] != "S_OK":
        raise AssertionError(f"{args} reported {row['TableCreateResult']}")
    if expected_draws is not None:
        draws = (int(row["Attempts"]), int(row["SuccessfulAttempts"]))
        if draws != expected_draws:
            raise AssertionError(f"{args} reported {draws}, expected {expected_draws}")
    return int(row["NumberOfVertices"])


@contextmanager
def read_only(directory):
    # On Windows the read-only attribute of the .keys file covers its streams.
    files = list(directory.iterdir())
    try:
        for path in files:
            path.chmod(0o444)
        if sys.platform != "win32":
            directory.chmod(0o555)
        modified = {p: p.stat().st_mtime_ns for p in [directory, *files]}
        yield
        for path, timestamp in modified.items():
            if path.stat().st_mtime_ns != timestamp:
                raise AssertionError(f"--NoFileIo modified {path}")
    finally:
        if sys.platform != "win32":
            directory.chmod(0o755)
        for path in directory.iterdir():
            path.chmod(0o644)


create, bulk = sys.argv[1:]
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    keys = root / "keys"
    keys.mkdir()
    path = keys / "Test.keys"
    path.write_bytes(struct.pack("<64I", *range(1, 128, 2)))
    commands = ((create, path, "single"), (bulk, keys, "bulk"))

    # Both spellings must fail before opening a report.
    for exe, source, name in commands:
        for mask in ("Modulus", "1"):
            output = root / f"{name}-{mask}"
            solve(exe, source, output, mask=mask,
                  expected_error=PH_E_INVALID_MASK_FUNCTION_ID)
            if any(output.iterdir()):
                raise AssertionError(f"{name} wrote output for mask {mask}")

    with read_only(keys):
        for exe, source, name in commands:
            for vertices in (128, 512):
                actual = solve(exe, source, root / f"{name}-{vertices}",
                               "--NoFileIo", f"--TableElements={vertices}",
                               "--MaxSolveAttempts=256")
                if actual != vertices:
                    raise AssertionError(f"{name} produced {actual} vertices")

    for index, flags in enumerate((
        ["--TableElements=0"], ["--TableElements=4294967296"],
        ["--MaxSolveAttempts=0"], ["--MaxSolveAttempts=4294967296"],
    )):
        solve(create, path, root / f"invalid-{index}", "--NoFileIo", *flags,
              expected_error=0x80070057)

    for index, flags in enumerate((
        ["--TableElements=64"], ["--TableElements=192", "--Bipartite"],
        ["--TableElements=64", "--UseFastRange"],
        ["--TableElements=129", "--UseFastRange"],
        ["--TableElements=160", "--UseFastRange"],
        ["--TableElements=128", "--FastRangeBank1Elements=64"],
        ["--TableElements=128", "--FastRangeBank2Ratio=1.0"],
        ["--TableElements=128", "--FastRangeAsymmetryPreset=Auto"],
        *[["--MaxSolveAttempts=2", f"--{budget}Attempts=1"]
          for budget in ("Fixed", "Min", "Max")],
    )):
        solve(create, path, root / f"conflict-{index}", "--NoFileIo", *flags,
              expected_error=0xE0040360)

    for vertices, extra in ((512, []), (544, ["--DoNotTryUseHash16Impl"])):
        actual = solve(create, path, root / f"symmetric-{vertices}",
                       "--NoFileIo", "--UseFastRange", *extra,
                       f"--TableElements={vertices}", "--MaxSolveAttempts=128")
        if actual != vertices:
            raise AssertionError(actual)

    # Decimal equivalents of aligned counts must not add a page of skew.
    ratio_keys = root / "Ratio.keys"
    sample = sorted(random.Random(88).sample(range(1, 1 << 32), 21440))
    ratio_keys.write_bytes(struct.pack("<21440I", *sample))
    for name, option in (("ratio", "--FastRangeBank1Ratio=1.10"),
                         ("count", "--FastRangeBank1Elements=23584")):
        vertices = solve(create, ratio_keys, root / name, "--NoFileIo",
                         "--Rng=Philox43210", "--RngSeed=12391",
                         "--MaxSolveAttempts=256",
                         "--FastRangeBank2Elements=23584", option,
                         hash_name="Mulshrolate4RX")
        if vertices != 2 * 23584:
            raise AssertionError(f"{option} produced {vertices} vertices")
    solve(create, ratio_keys, root / "too-small", "--NoFileIo",
          "--FastRangeBank1Ratio=0.25", "--FastRangeBank2Ratio=0.25",
          expected_error=0xE0040318)

    # At 16 vertices
    # both pinned products loop, so these keys require split ranges.
    pair = root / "Pair.8.keys"
    pair.write_bytes(struct.pack("<QQ", 0xffffffff00000001, 0xffffffff00000002))
    pinned = ["--NoFileIo", "--KeySizeInBytes=8",
              "--MaxSolveAttempts=16",
              "--Seeds=1073741826,1073741831"]
    count = solve(create, pair, root / "missing-pair", *pinned,
                  hash_name="MultiplyShiftRX")
    if count != 16:
        raise AssertionError(count)

    # A single nonzero weight pins the shift unless an explicit seed
    # byte overrides it. GraphImpl 1 can only use the ordinary graph.
    for shift in (0, 1):
        weights = ",".join("1" if n == shift else "0" for n in range(32))
        weighted = [f"--Seed3Byte{byte}MaskCounts={weights}" for byte in (1, 2)]
        solve(create, pair, root / f"weighted-{shift}", *pinned[:-1],
              *weighted, "--Seeds=1,1")
        override = 32 if shift else 1
        solve(create, pair, root / f"override-{shift}", *pinned[:-1],
              *weighted, "--GraphImpl=1", f"--Seeds=1,1,{override}")

    # Only shifts 30 and 31 can be drawn. Both loop even though the
    # graph-size minimum of 28 would distinguish the vertices.
    high = ",".join(["0"] * 30 + ["1", "1"])
    solve(create, pair, root / "weighted-rx", *pinned[:-1],
          f"--Seed3Byte1MaskCounts={high}", "--Seeds=1073741826,1342177287",
          hash_name="MultiplyShiftRX")
    solve(create, pair, root / "explicit-rx", *pinned[:-1], "--GraphImpl=1",
          f"--Seed3Byte1MaskCounts={high}", "--Seeds=1073741826,1342177287,28",
          hash_name="MultiplyShiftRX")

    # Key 2 loops for both supported rotations, 6 and 7. An explicit
    # rotation of 2 overrides the weights and lets the ordinary graph peel.
    rotations = ",".join("1" if n in (6, 7) else "0" for n in range(32))
    choices = f"--Seed3Byte2MaskCounts={rotations}"
    solve(create, pair, root / "weighted-rotate", *pinned[:-1], choices,
          "--Seeds=1,2147483648,2097152", hash_name="Mulshrolate2RX")
    solve(create, pair, root / "explicit-rotate", *pinned[:-1], choices,
          "--GraphImpl=1", "--Seeds=1,2147483648,2097664",
          hash_name="Mulshrolate2RX")

    # Shift 0 loops on key 1 and shift 1 loops on key 2. No single
    # key disqualifies both shifts. Assert rejection before the draw
    # because only one of the two choices can solve the split graph.
    shifts = ",".join(["1", "1"] + ["0"] * 30)
    solve(create, pair, root / "different-loops", *pinned[:-1],
          f"--Seed3Byte1MaskCounts={shifts}", "--Seeds=15,31,256",
          "--GraphImpl=1", expected_error=0xE0040230)

    # Shift 25 avoids loops at 256 vertices but is available only at
    # 128 vertices, where key 255 loops. The split peels at 128.
    growth = root / "Growth.8.keys"
    words = [1, 2, 3, 4, 8, 16, 32, 69, 135, 255]
    words.extend((1 << bit) | (bit + 25) for bit in range(8, 31))
    words.append(1 << 31)
    growth.write_bytes(b"".join(struct.pack("<Q", (1 << 32) | word)
                                for word in words))
    count = solve(create, growth, root / "growth-shift", "--NoFileIo",
                  "--KeySizeInBytes=8",
                  "--MaxSolveAttempts=16", "--Seeds=1,0x01000001,32")
    if count != 128:
        raise AssertionError(count)

    # Before the first raw draw, the free XOR shift cannot be zero.
    normalized = root / "Normalized.8.keys"
    normalized.write_bytes(struct.pack("<QQ", 0xffffffff3fffffff,
                                       0xffffffff40000000))
    shifts = ",".join("1" if n in (28, 31) else "0" for n in range(32))
    for workers in (1, 2):
        solve(create, normalized, root / f"normalized-{workers}", *pinned[:-1],
              f"--Seed3Byte2MaskCounts={shifts}", "--Seeds=1073741825,1,30",
              hash_name="XorShiftMultiplyRX", workers=workers)

    # With raw draws available, a zero on just one leg can break
    # the loop. Keep the ordinary graph available in both modes.
    one = root / "One.8.keys"
    one.write_bytes(struct.pack("<Q", 0xffffffffffffffff))
    for workers in (1, 2):
        solve(create, one, root / f"short-{workers}", *pinned[:-1],
              "--Seeds=1073741825,1073741825,30",
              hash_name="XorShiftMultiplyRX", workers=workers)

    for label, limit, extra in (("periodic", 4096, []),
                                ("raw", 67, ["--DisableOddSeeds"])):
        solve(create, one, root / label, *pinned[:-2], "--GraphImpl=1",
              "--Rng=Philox43210", "--RngSeed=0x20261212", *extra,
              f"--MaxSolveAttempts={limit}",
              "--Seeds=1073741825,1073741825,30",
              hash_name="XorShiftMultiplyRX")

    # With zero rotations, a normalized fifth seed stays odd and
    # both products permute the pair 0x40000000 and 0xc0000000.
    orbit = root / "Orbit.8.keys"
    words = [1, 2, 3] + [1 << i for i in range(2, 31)] + [0xc0000000]
    orbit.write_bytes(b"".join(struct.pack("<Q", (1 << 32) | word)
                               for word in words))
    factors = ["--Seeds=0xb8672f8d,0xeebc1449,0x00202000,1",
               "--Rng=Philox43210", "--RngSeed=0x20261212"]
    solve(create, orbit, root / "odd-fifth", *pinned[:-1], *factors,
          hash_name="Mulshrolate4RX")
    solve(create, orbit, root / "free-fifth", *pinned[:-1], *factors,
          "--DisableOddSeeds", "--GraphImpl=1", hash_name="Mulshrolate4RX")

    # A singleton projects to 1. Each leg reaches the high bit before
    # the free odd factor, even if the first factor is the free one
    # with zero rotation. A raw draw can still break the loop.
    for name, seeds in (
        ("free-first", "0,0x80000000,0x202000,0x80000000,1"),
        ("free-last", "0x80000000,0x80000000,0x202000"),
        ("rotated", "1,0x80000000,0x200100,0,1"),
    ):
        flags = [*pinned[:-2], f"--Seeds={seeds}", "--Rng=Philox43210",
                 "--RngSeed=0x20261212"]
        solve(create, one, root / name, *flags, "--FixedAttempts=1",
              hash_name="Mulshrolate4RX", expected_draws=(1, 1))
        solve(create, one, root / f"raw-{name}", *flags, "--DisableOddSeeds",
              "--GraphImpl=1", "--MaxSolveAttempts=64",
              hash_name="Mulshrolate4RX")

    # Rotating the high bit right by one gives 0x40000000. An odd
    # final multiplier can change that value, so allow ordinary graphs.
    solve(create, one, root / "rotated-variable", *pinned[:-2],
          "--Seeds=0x80000000,0x40000000,0x200100,0,1", "--GraphImpl=1",
          "--MaxSolveAttempts=64", "--Rng=Philox43210",
          "--RngSeed=0x20261212", hash_name="Mulshrolate4RX")

    # The first raw draw gives the free factor even parity for this
    # Philox seed. Keep the ordinary graph when the budget admits it.
    solve(create, one, root / "periodic-factor", *pinned[:-2],
          "--Seeds=0,0x80000000,0x202000,0x80000000,1", "--GraphImpl=1",
          "--MaxSolveAttempts=68", "--Rng=Philox43210",
          "--RngSeed=2", hash_name="Mulshrolate4RX", expected_draws=(68, 1))

    # The high bit is fixed by both odd multipliers on attempt one.
    # The pinned first product separates all 33 keys on the split.
    high_bit = root / "HighBit.8.keys"
    words = [1, 2, 3] + [1 << i for i in range(2, 32)]
    high_bit.write_bytes(b"".join(struct.pack("<Q", (1 << 32) | word)
                                  for word in words))
    # Both initial products preserve the high bit. Rotations of one
    # and two followed by multiplication by two and four restore it.
    fixed = ["--Seeds=0x077cb531,0,0x020100,2,4", "--Rng=Philox43210",
             "--RngSeed=0x20261212"]
    solve(create, high_bit, root / "high-bit-loop", *pinned[:-2], *fixed,
          "--FixedAttempts=1", hash_name="Mulshrolate4RX",
          expected_draws=(1, 1))
    solve(create, high_bit, root / "high-bit-raw", *pinned[:-1], *fixed,
          "--GraphImpl=1", "--DisableOddSeeds", hash_name="Mulshrolate4RX")

    for budget, workers in ((1, 1), (1, 2), (2, 3)):
        for limit in ("FixedAttempts", "MaxAttempts", "MaxSolveAttempts"):
            solve(create, high_bit, root / f"first-draw-{limit}-{workers}",
                  "--NoFileIo", "--KeySizeInBytes=8", f"--{limit}={budget}",
                  "--Seeds=0x077cb531",
                  *(["--Bipartite"] if budget == 2 else []),
                  hash_name="MultiplyShiftRX", workers=workers)

    # A forced common shift of 31 leaves only two ordinary vertices.
    # Split ranges can solve this pair even with both multipliers free.
    last = ",".join(["0"] * 31 + ["1"])
    for name, seeds in (("random", []), ("zero", ["--Seeds=0"])):
        solve(create, pair, root / f"last-{name}", "--NoFileIo",
              "--KeySizeInBytes=8", *seeds,
              f"--Seed3Byte1MaskCounts={last}", hash_name="MultiplyShiftRX")

    # Even multipliers collapse 0x40000000 and 0xc0000000 to the same
    # edge. A split cannot help. Both graphs must report the attempt limit
    # instead of rejecting an ordinary-only implementation.
    even = root / "Even.8.keys"
    words = [1, 2, 3] + [1 << bit for bit in range(2, 31)] + [0xc0000000]
    even.write_bytes(b"".join(struct.pack("<Q", 0xffffffff00000000 | word)
                              for word in words))
    for impl in (1, 3):
        solve(create, even, root / f"even-{impl}", *pinned[:-1],
              f"--GraphImpl={impl}", "--Seeds=3721854806,2906162016",
              hash_name="MultiplyShiftRX", expected_error=0x60040082)

    # Both keys give edge (0, 15) at 16 vertices. The same pinned
    # products separate at 32 vertices, without a self-loop at either size.
    for workers in (1, 3):
        for vertices in (16, 32):
            count = solve(create, pair, root / f"duplicate-{workers}-{vertices}",
                          "--NoFileIo", "--KeySizeInBytes=8",
                          f"--TableElements={vertices}",
                          "--MaxSolveAttempts=2",
                          "--Seeds=67108864,4160749568,27",
                          hash_name="MultiplyShiftRX", workers=workers,
                          expected_error=0 if vertices == 32 else 0x60040082)
            if vertices == 32 and count != 32:
                raise AssertionError(count)

    # A split maps keys 2 and 5 to the same edge at 32. Use the
    # requested count when deciding whether to split.
    growing = root / "Growing.8.keys"
    growing.write_bytes(struct.pack("<QQQ", 0xffffffff00000001,
                                    0xffffffff00000002, 0xffffffff00000005))
    for impl in (1, 3):
        count = solve(create, growing, root / f"growing-{impl}", "--NoFileIo",
                      "--KeySizeInBytes=8", f"--GraphImpl={impl}",
                      "--TableElements=32",
                      "--Seeds=1409286145,1476395009", hash_name="MultiplyShiftRX")
        if count != 32:
            raise AssertionError(count)

    # These products differ at 64 vertices. GraphImpl 1 only accepts
    # the ordinary graph, so a spurious split would reject this build.
    pinned[-1] = "--Seeds=1073741826,1140850695"
    count = solve(create, pair, root / "fixed-pair", *pinned, "--TableElements=64",
                  "--GraphImpl=1", hash_name="MultiplyShiftRX")
    if count != 64:
        raise AssertionError(count)

    # A fixed draw budget must leave the default geometry intact.
    for workers in (1, 2):
        count = solve(create, pair, root / f"limited-pair-{workers}",
                      "--NoFileIo", "--KeySizeInBytes=8", pinned[-1],
                      "--FixedAttempts=16",
                      hash_name="MultiplyShiftRX", workers=workers)
        if count != 16:
            raise AssertionError(count)

    rejected = root / "Rejected.8.keys"
    rejected.write_bytes(pair.read_bytes())
    solve(create, rejected, root / "rejected-pair", "--GraphImpl=1",
          "--KeySizeInBytes=8",
          "--MaxSolveAttempts=16", "--Seeds=1073741826,1073741831",
          hash_name="MultiplyShiftRX", expected_error=0xE0040230)

    solve(create, pair, root / "ordinary-modulus", "--NoFileIo",
          "--KeySizeInBytes=8", mask="Modulus", hash_name="MultiplyShiftRX",
          expected_error=PH_E_INVALID_MASK_FUNCTION_ID)
    solve(create, pair, root / "pinned-modulus", "--NoFileIo",
          "--KeySizeInBytes=8", "--Seeds=1,1", mask="Modulus",
          hash_name="MultiplyShiftRX",
          expected_error=PH_E_INVALID_MASK_FUNCTION_ID)

    # A literal zero still needs an explicit split. Once selected,
    # both keys separate on the only draw, even with a second worker.
    literal = root / "Literal.8.keys"
    literal.write_bytes(struct.pack("<QQ", 0, 0xffffffffffffffff))
    args = ["--NoFileIo", "--KeySizeInBytes=8", "--Seeds=0x80000001,0x80000001"]
    solve(create, literal, root / "literal", *args, "--FixedAttempts=1",
          hash_name="MultiplyShiftRX", workers=2, expected_error=0xE004038F)
    for workers in (1, 2, 3):
        for budget in (1, 2):
            solve(create, literal, root / f"literal-{workers}-{budget}", *args,
                  "--Bipartite",
                  f"--FixedAttempts={budget}", hash_name="MultiplyShiftRX",
                  workers=workers, expected_draws=(budget, budget))

    # A nonzero original minimum can become zero only after projection.
    # Exercise the shared solver selection through the file-backed CLI.
    wide = root / "Projected.8.keys"
    # Each one-hot value needs its own bit to distinguish it from the
    # prefix. Even a critical mask leaves no room for a nonzero guard.
    prefix = 0xffffffff00000000
    wide.write_bytes(struct.pack("<33Q", prefix,
                                 *(prefix | (1 << i) for i in range(32))))
    solve(create, wide, root / "projected-zero", "--NoFileIo",
          "--KeySizeInBytes=8")
    solve(create, wide, root / "projected-modulus", "--NoFileIo",
          "--KeySizeInBytes=8", mask="Modulus",
          expected_error=PH_E_INVALID_MASK_FUNCTION_ID)

    # In 4096 vertices per bank, multiplying i by 2**20 + 1 gives
    # first vertex i. The native keys use the same product in the
    # upper word. No idle worker may cancel an admitted attempt.
    words = range(1, 4096)
    text = root / "Budget.txt"
    projected = root / "BudgetWide.txt"
    narrow = root / "BudgetShort.keys"
    unchecked = root / "BudgetWord.keys"
    native = root / "BudgetNative.keys"
    text.write_text("".join(f"{i}\n" for i in words))
    projected.write_text("".join(f"{i << 32}\n" for i in words))
    narrow.write_bytes(struct.pack("<4095H", *words))
    unchecked.write_bytes(struct.pack("<4096I", 0, *words))
    native.write_bytes(struct.pack("<4095Q", *(i << 32 for i in words)))
    for source, flags in (
        (text, []),
        (projected, []),
        (narrow, ["--KeySizeInBytes=2"]),
        (unchecked, ["--SkipKeysVerification"]),
        (native, ["--KeySizeInBytes=8", "--DisableImplicitKeyDownsizing"]),
    ):
        for limit, budget in (("MaxAttempts", 1), ("FixedAttempts", 2)):
            layout = [] if source == unchecked else ["--UseBipartiteGraph"]
            solve(create, source, root / f"{source.stem}-{limit}", *flags,
                  "--NoFileIo", *layout, "--Seeds=1048577,1048577",
                  f"--{limit}={budget}", hash_name="MultiplyShiftRX",
                  workers=2, expected_draws=(budget, budget))

    # Duplicate edges cannot peel. Exhaust the pinned-seed retry bound
    # on one graph and honor a smaller explicit retry limit.
    blocked = root / "Blocked.txt"
    blocked.write_text("0x100000000\n0x200000000\n")
    for attempts, extra in ((4096, []), (2, ["--MaxSolveAttempts=2"])):
        output = root / f"blocked-{attempts}"
        solve(create, blocked, output, "--NoFileIo", "--KeySizeInBytes=8",
              "--DisableImplicitKeyDownsizing", "--Seeds=1,1", *extra,
              hash_name="MultiplyShiftRX",
              expected_error=0x60040082)
        report, = output.glob("*.csv")
        with report.open(newline="") as stream:
            row, = csv.DictReader(stream)
        if (int(row["Attempts"]) != attempts or row["TableCreateResult"] !=
                "PH_I_MAXIMUM_SOLVE_ATTEMPTS_REACHED"):
            raise AssertionError(f"Unexpected retry count or result for {attempts}")

    # Both targets require a first solution. All 512 keys map to
    # the same edge with these pinned multipliers.
    pinned = root / "NoFirstSolution.txt"
    pinned.write_text("".join(f"{key}\n" for key in range(1, 513)))
    for name, flags in (
        ("solutions", ["--TargetNumberOfSolutions=2"]),
        ("equal", ["--FindBestGraph", "--BestCoverageAttempts=2",
                   "--BestCoverageType=HighestNumberOfEmptyCacheLines",
                   "--MaxNumberOfEqualBestGraphs=1"]),
    ):
        output = root / f"no-first-{name}"
        solve(create, pinned, output, "--NoFileIo", "--Seeds=1,1", *flags,
              workers=4, hash_name="MultiplyShiftRX", expected_error=0x60040081)
        report, = output.glob("*.csv")
        with report.open(newline="") as stream:
            row, = csv.DictReader(stream)
        if (int(row["Attempts"]), int(row["FailedAttempts"])) != (4096, 4096):
            raise AssertionError(f"Unexpected {name} budget: {row}")

    # With verified 32-bit binary keys the layout provides the guard.
    # Ranking must not leave the solution target waiting indefinitely.
    verified = root / "Target.keys"
    verified.write_bytes(struct.pack("<512I", *range(1, 513)))
    output = root / "ranked-target"
    solve(create, verified, output, "--NoFileIo", "--UseFastRange",
          "--FindBestGraph", "--BestCoverageAttempts=2",
          "--BestCoverageType=HighestNumberOfEmptyCacheLines",
          "--TargetNumberOfSolutions=2", "--Seeds=1,1",
          hash_name="MultiplyShiftRX", expected_error=0x60040081)
    report, = output.glob("*.csv")
    with report.open(newline="") as stream:
        row, = csv.DictReader(stream)
    if (int(row["Attempts"]), int(row["FailedAttempts"])) != (4096, 4096):
        raise AssertionError(f"Unexpected ranked target budget: {row}")

    # Once the first draw succeeds, allow the full solution target.
    solve(create, verified, root / "past-guard", "--NoFileIo",
          "--UseBipartiteGraph", "--Seeds=8388609,8388609",
          "--TargetNumberOfSolutions=4097", hash_name="MultiplyShiftRX",
          expected_draws=(4097, 4097))

    # A 33rd mandatory position leaves a full-width key buffer.
    # Never feed halves of those records to a 32-bit CHM solver.
    prefix = 0xfffffffe00000000
    wide.write_bytes(struct.pack("<34Q", prefix,
                                 *(prefix | (1 << i) for i in range(33))))
    solve(create, wide, root / "native", "--NoFileIo", "--KeySizeInBytes=8")
    solve(create, wide, root / "too-wide", "--NoFileIo",
          "--KeySizeInBytes=8", hash_name="Mulshrolate2RX",
          expected_error=0xE0040230)
    for name, flags in (
        ("graph1", ["--GraphImpl=1"]),
        ("jit", ["--TryUseJitHashFunction"]),
        ("tune", ["--TuneBestGraph"]),
        ("binary", ["--BinaryOnly"]),
        ("original", ["--DoNotHashAllKeysFirst", "--UseOriginalSeededHashRoutines"]),
    ):
        solve(create, wide, root / f"native-{name}", "--KeySizeInBytes=8",
              *flags, expected_error=0xE0040230)
