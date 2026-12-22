# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Exercise --NoFileIo with missing and existing table-size caches."""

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


def cache_bytes(sidecar):
    # Windows alternate data streams do not appear in directory listings.
    try:
        return sidecar.read_bytes()
    except FileNotFoundError:
        return None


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
    sidecar = Path(f"{path}:Chm01_MultiplyShiftR_And.TableSize")
    commands = ((create, path, "single"), (bulk, keys, "bulk"))
    previous = "--UsePreviousTableSize"

    # Both spellings must fail before opening a table-size stream or report.
    retired = Path(f"{path}:Chm01_MultiplyShiftR_Modulus.TableSize")
    for exe, source, name in commands:
        for mask in ("Modulus", "1"):
            output = root / f"{name}-{mask}"
            solve(exe, source, output, previous, mask=mask,
                  expected_error=PH_E_INVALID_MASK_FUNCTION_ID)
            if any(output.iterdir()) or cache_bytes(retired) is not None:
                raise AssertionError(f"{name} wrote output for mask {mask}")

    defaults = {}
    with read_only(keys):
        for exe, source, name in commands:
            defaults[name] = solve(exe, source, root / name, "--NoFileIo")
            missing = solve(exe, source, root / f"{name}-missing",
                            "--NoFileIo", previous)
            if missing != defaults[name] or cache_bytes(sidecar) is not None:
                raise AssertionError(f"{name} did not leave the missing cache alone")

    # Force a non-default size so ignoring the cache cannot pass the reuse test.
    saved = solve(create, path, root / "save", previous,
                  "--InitialNumberOfTableResizes=2")
    expected_bytes = struct.pack("<Q", saved)
    if saved <= max(defaults.values()) or cache_bytes(sidecar) != expected_bytes:
        raise AssertionError(f"Expected a larger persisted table, got {saved} vertices")
    with read_only(keys):
        for exe, source, name in commands:
            ignored = solve(exe, source, root / f"{name}-ignore", "--NoFileIo")
            reused = solve(exe, source, root / f"{name}-reuse", "--NoFileIo", previous)
            if (ignored, reused) != (defaults[name], saved):
                raise AssertionError(f"{name} used {ignored} and {reused} vertices")
            if cache_bytes(sidecar) != expected_bytes:
                raise AssertionError(f"{name} changed the cached size")

    # Custom banks cannot be recovered from a single cached size. Neither
    # binary output nor source generation may clobber that cache.
    solve(create, path, root / "unequal", "--BinaryOnly",
          "--FastRangeBank1Ratio=0.5")
    solve(create, path, root / "codegen", "--FastRangeBank2Ratio=2.5")
    if cache_bytes(sidecar) != expected_bytes:
        raise AssertionError("Custom banks overwrote the symmetric size cache")

    with read_only(keys):
        options = ("--NoFileIo", previous, "--UseFastRange")
        initial = solve(create, path, root / "initial", *options,
                        "--InitialNumberOfTableResizes=1")
        automatic = solve(create, path, root / "automatic", *options,
                          "--AutoResizeWhenKeysToEdgesRatioExceeds=0.1")
        if automatic != initial:
            raise AssertionError(f"Expected {initial} vertices, got {automatic}")

    # Decimal equivalents of aligned counts must not add a page of skew.
    ratio_keys = root / "Ratio.keys"
    sample = sorted(random.Random(88).sample(range(1, 1 << 32), 21440))
    ratio_keys.write_bytes(struct.pack("<21440I", *sample))
    for name, option in (("ratio", "--FastRangeBank1Ratio=1.10"),
                         ("count", "--FastRangeBank1Elements=23584")):
        vertices = solve(create, ratio_keys, root / name, "--NoFileIo",
                         "--Rng=Philox43210", "--RngSeed=12391",
                         "--AttemptsBeforeTableResize=256",
                         "--FastRangeBank2Elements=23584", option,
                         hash_name="Mulshrolate4RX")
        if vertices != 2 * 23584:
            raise AssertionError(f"{option} produced {vertices} vertices")
    solve(create, ratio_keys, root / "too-small", "--NoFileIo",
          "--FastRangeBank1Ratio=0.25", "--FastRangeBank2Ratio=0.25",
          expected_error=0xE0040318)

    # An empty cache can be visible before a writer has extended it.
    sidecar.write_bytes(b"")
    with read_only(keys):
        vertices = solve(create, path, root / "empty", "--NoFileIo", previous)
        if vertices != defaults["single"] or cache_bytes(sidecar) != b"":
            raise AssertionError("Expected an untouched empty cache and default size")

    for label, data, error in (
        ("truncated", b"short", 0xE0040264),  # PH_E_INVALID_END_OF_FILE
        ("oversized", expected_bytes * 2, 0xE0040264),
        ("odd", struct.pack("<Q", 129), 0xE0040236),  # PH_E_INVARIANT_CHECK_FAILED
    ):
        sidecar.write_bytes(data)
        with read_only(keys):
            solve(create, path, root / f"ignore-{label}", "--NoFileIo")
            solve(create, path, root / label, "--NoFileIo", previous,
                  expected_error=error)
            if cache_bytes(sidecar) != data:
                raise AssertionError(f"The {label} cache was modified")

    # A cached 64-vertex graph has only 32 order entries. Grow the
    # input in place and require a safe first graph without a resize.
    grown = keys / "Grown.keys"
    grown.write_bytes(struct.pack("<24I", *range(1, 48, 2)))
    stale = Path(f"{grown}:Chm01_MultiplyShiftR_And.TableSize")
    flags = (previous, "--MaxNumberOfTableResizes=0",
             "--Rng=Philox43210", "--RngSeed=0x20261212")
    saved = solve(create, grown, root / "before-growth", *flags)
    if saved != 64 or cache_bytes(stale) != struct.pack("<Q", 64):
        raise AssertionError("Expected a cached 64-vertex graph")
    with grown.open("ab") as stream:
        stream.write(struct.pack("<16I", *range(49, 80, 2)))
    with read_only(keys):
        vertices = solve(create, grown, root / "after-growth",
                         "--NoFileIo", *flags)
        if vertices != 128 or cache_bytes(stale) != struct.pack("<Q", 64):
            raise AssertionError("Expected a fresh graph and an untouched cache")

    # A missing cache must use the actual first graph. At 16 vertices
    # both pinned products loop, so these keys require split ranges.
    pair = root / "Pair.8.keys"
    pair.write_bytes(struct.pack("<QQ", 0xffffffff00000001, 0xffffffff00000002))
    pinned = ["--NoFileIo", previous, "--KeySizeInBytes=8",
              "--MaxNumberOfTableResizes=0", "--AttemptsBeforeTableResize=16",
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
                  "--KeySizeInBytes=8", "--MaxNumberOfTableResizes=1",
                  "--AttemptsBeforeTableResize=16", "--Seeds=1,0x01000001,32")
    if count != 128:
        raise AssertionError(count)

    # XOR with a one-bit shift leaves only the high bit. Both free
    # final multipliers preserve it until a raw draw can change parity.
    ones = root / "Ones.txt"
    ones.write_text("0xffffffff\n")
    for name, factors in (("XorShiftMultiplyRX", "0,0"),
                          ("MultiplyXorShiftMultiplyRX", "1,1")):
        flags = ("--NoFileIo", f"--Seeds={factors},0x010100",
                 "--MaxNumberOfTableResizes=0")
        solve(create, ones, root / f"fixed-{name}", *flags, "--FixedAttempts=1",
              hash_name=name, expected_draws=(1, 1))
        solve(create, ones, root / f"raw-{name}", *flags, "--DisableOddSeeds",
              "--GraphImpl=1", "--AttemptsBeforeTableResize=64",
              "--Rng=Philox43210", "--RngSeed=2", hash_name=name)

    # Each leg can only select 0x40000000 or 0xc0000000 before
    # the vertex shift. Two edges on two vertices force a cycle.
    # At least one leg separates the keys in disjoint banks.
    orbit = root / "Orbit.txt"
    cases = (
        ("XorShiftMultiplyRX", "0,0,0x010100", 0x7fffffff, 0x80000000, 1),
        ("XorShiftMultiplyRX", "0,0,0x010100", 0x7fffffff, 0x80000000, 2),
        ("MultiplyXorShiftMultiplyRX", "1,1,0x010100", 0x7fffffff, 0x80000000, 1),
        ("Mulshrolate4RX", "1,1,0x010100", 0x80000000, 0x80000001, 1),
        ("MultiplyXorShiftMultiplyRX", "2,2,0x040400", 0x22222222, 0x66666666, 1),
        ("Mulshrolate4RX", "2,6,0x202000", 0x20000000, 0x60000000, 1),
        ("Mulshrolate4RX", "1,1,0x010200,2", 0x80000000, 0x80000001, 1),
        ("Mulshrolate4RX", "0,2,0x012000", 0x40000000, 0xc0000000, 1),
        ("Mulshrolate4RX", "1,2,0x012000", 0x40000000, 0xc0000000, 1),
    )
    for case, (name, seeds, first, second, attempts) in enumerate(cases):
        orbit.write_text(f"{first:#x}\n{second:#x}\n")
        solve(create, orbit, root / f"orbit-{case}", "--NoFileIo",
              f"--Seeds={seeds}", f"--FixedAttempts={attempts}",
              hash_name=name, expected_draws=(attempts, attempts))

    # Rotating a copy of the pair right once puts the second leg
    # in a different class. GraphImpl 1 requires the classic graph.
    orbit.write_text("0x40000000\n0xc0000000\n")
    solve(create, orbit, root / "different-classes", "--NoFileIo",
          "--Seeds=1,1,0x012000", "--GraphImpl=1", "--FixedAttempts=1",
          hash_name="Mulshrolate4RX", expected_draws=(1, 1))

    # Normalized rotations exclude zero. A final shift of 31 thus
    # discards the only possible product bit on both legs.
    high = root / "High.txt"
    high.write_text("0x80000000\n")
    for seeds in ("0,0,31", "1,0,31", "0,2,31"):
        solve(create, high, root / f"rotate-high-{seeds}", "--NoFileIo",
              f"--Seeds={seeds}", "--FixedAttempts=1", hash_name="Mulshrolate2RX",
              expected_draws=(1, 1))

    # Pinning the first rotation to zero preserves the high bit.
    solve(create, high, root / "rotate-zero", "--NoFileIo", "--GraphImpl=1",
          "--Seeds=0,0,0x201f", "--FixedAttempts=1", hash_name="Mulshrolate2RX",
          expected_draws=(1, 1))

    # A pinned multiplier maps both keys to the same endpoint.
    # The free leg permutes a two-element subset of a larger class.
    for name, suffix in (("Mulshrolate2RX", ""), ("Mulshrolate4RX", ",1,1")):
        for seeds in ("0,2,0x020100", "2,0,0x010200"):
            solve(create, orbit, root / f"rotate-{name}-{seeds}", "--NoFileIo",
                  f"--Seeds={seeds}{suffix}", "--MaxAttempts=1",
                  hash_name=name, expected_draws=(1, 1))
        solve(create, orbit, root / f"distinct-{name}", "--NoFileIo",
              f"--Seeds=0,2,0x030100{suffix}", "--GraphImpl=1",
              "--MaxAttempts=1", hash_name=name, expected_draws=(1, 1))

    for flag in ("--MaxAttempts=2", "--MinAttempts=1"):
        solve(create, orbit, root / f"conflict-{flag}", "--NoFileIo",
              "--FixedAttempts=1", flag, expected_error=0xE00403CA)

    # An even initial factor on either leg forces the opposite one
    # to be odd, including after raw draws become available.
    for seeds in ("0,2,0x01011c,2,1", "2,0,0x01011c,1,2",
                  "0,2,0x012000,1,1", "2,0,0x200100,1,1",
                  "1,2,0x012000,0,1", "2,1,0x200100,1,0"):
        solve(create, orbit, root / f"raw-pair-{seeds}", "--NoFileIo",
              f"--Seeds={seeds}", "--MaxNumberOfTableResizes=0",
              hash_name="Mulshrolate4RX", expected_draws=(1, 1))

    # A pinned final factor can erase one leg even when both
    # initial factors are free. A pinned odd product can also
    # disappear after rotation and the common shift.
    for name, seeds in (
        ("Mulshrolate4RX", "0,4,0x20021d,1,0"),
        ("Mulshrolate4RX", "4,0,0x02201d,0,1"),
        ("Mulshrolate2RX", "0,1,0x03021d"),
        ("Mulshrolate2RX", "1,0,0x02031d"),
        ("Mulshrolate4RX", "0,0,0x03021d,1,1"),
        ("MultiplyXorShiftMultiplyRX", "0,0,0x04201d,0,4"),
        ("MultiplyXorShiftMultiplyRX", "0,0,0x20041d,4,0"),
    ):
        solve(create, orbit, root / f"collapse-{seeds}", "--NoFileIo",
              f"--Seeds={seeds}", "--MaxAttempts=1",
              hash_name=name, expected_draws=(1, 1))

    # The even products either all reach zero after the common shift
    # or fill a subset of the four vertices used by the other leg.
    orbit.write_text("0x20000000\n0x60000000\n0xa0000000\n0xe0000000\n")
    for name, suffix in (("Mulshrolate2RX", ""), ("Mulshrolate4RX", ",1,1")):
        for seeds in ("0,2,0x03011d", "2,0,0x01031d",
                      "0,2,0x02011c", "2,0,0x01021c"):
            solve(create, orbit, root / f"shift-{name}-{seeds}", "--NoFileIo",
                  f"--Seeds={seeds}{suffix}", "--MaxAttempts=1",
                  hash_name=name, expected_draws=(1, 1))

        solve(create, orbit, root / f"disjoint-{name}", "--NoFileIo",
              f"--Seeds=0,2,0x01011c{suffix}", "--MaxAttempts=1",
              "--GraphImpl=1", hash_name=name, expected_draws=(1, 1))

    # The vertex sets alone allow a forest. Every relative pairing
    # of the products still makes a cycle in the shared bank.
    for name, seeds in (
        ("Mulshrolate4RX", "7,0,0x03041c,4,3"),
        ("MultiplyXorShiftMultiplyRX", "3,0,0x03031c,2,3"),
    ):
        solve(create, orbit, root / f"pairings-{name}", "--NoFileIo",
              f"--Seeds={seeds}", "--MaxAttempts=1",
              hash_name=name, expected_draws=(1, 1))

    # An even product compensates for the extra shift. An odd
    # opposite leg includes the fixed endpoint, and two even factors
    # would create parallel edges. Check both orders and key widths.
    for width in (32, 64):
        high = 1 << (width - 2)
        orbit.write_text(f"{high:#x}\n{3 * high:#x}\n")
        native = ["--DisableImplicitKeyDownsizing"] if width == 64 else []
        for seeds in ("2,0,0x1e1f", "0,2,0x1f1e", "4,0,0x1f1e",
                      "2,0,0x1f01", "0,2,0x011f"):
            solve(create, orbit, root / f"scaled-{width}-{seeds}",
                  "--NoFileIo", *native, f"--Seeds={seeds}",
                  "--MaxNumberOfTableResizes=0", "--FixedAttempts=1",
                  expected_draws=(1, 1))
        solve(create, orbit, root / f"separate-{width}", "--NoFileIo",
              *native, "--Seeds=2,0,0x1d1f", "--FixedAttempts=1",
              "--MaxNumberOfTableResizes=0", expected_draws=(1, 1))

        # Even an incomplete class can fill the entire vertex range
        # available to the free leg. Keep a case outside it as a control.
        for low in (1, 3):
            first = low << (width - 3)
            second = first | (1 << (width - 1))
            orbit.write_text(f"{first:#x}\n{second:#x}\n")
            classic = ["--GraphImpl=1"] if low == 3 and width == 32 else []
            for seeds in ("0,2,0x1e1f", "2,0,0x1f1e"):
                solve(create, orbit, root / f"partial-{width}-{low}-{seeds}",
                      "--NoFileIo", *native, *classic, f"--Seeds={seeds}",
                      "--FixedAttempts=1", expected_draws=(1, 1))

    # A single admitted attempt must not expand into a full search
    # over all rotations and products. The first pair of factors caps
    # both legs at two vertices. The second needs the aggregate bound.
    many = root / "Many.txt"
    many.write_text("".join(f"{(2 * i + 1) << 15}\n" for i in range(1 << 16)))
    for factor in ("0x80000000", "0x8000"):
        solve(create, many, root / f"bounded-{factor}", "--NoFileIo",
              "--DisableOddSeeds", "--MaxAttempts=1", "--Rng=Philox43210",
              "--RngSeed=2", f"--Seeds=0,0,0,{factor},{factor}",
              hash_name="Mulshrolate4RX", expected_error=0x60040081)

    # Each rotation exhausts one class of 2^17 keys. The last of 24
    # rotations uses the final unit of work and proves a split is needed.
    many.write_text("".join(f"{(2 * i + 1) << 14}\n" for i in range(1 << 17)))
    weights = ",".join(str(int(1 <= n <= 24)) for n in range(32))
    solve(create, many, root / "last-trial", "--NoFileIo",
          "--Seeds=0x40000,0,0x0e000e,1,0x2000", "--FixedAttempts=1",
          "--InitialNumberOfTableResizes=1", "--Rng=Philox43210", "--RngSeed=2",
          f"--Seed3Byte2MaskCounts={weights}", hash_name="Mulshrolate4RX",
          expected_draws=(1, 1))

    # The final even factor discards all variable bits of the shifted
    # odd product. The first leg also always leaves the high bit alone.
    mixed = root / "Mixed.txt"
    mixed.write_text("0x8000\n")
    solve(create, mixed, root / "mixed-factors", "--NoFileIo",
          "--Seeds=0x10001,0,0x011000,0,0x20000", "--FixedAttempts=1",
          hash_name="MultiplyXorShiftMultiplyRX", expected_draws=(1, 1))

    for name in ("Mulshrolate4RX", "MultiplyXorShiftMultiplyRX"):
        flags = ("--NoFileIo", "--Seeds=0,0,0x010100,0x20000,0x20000",
                 "--MaxNumberOfTableResizes=0")
        solve(create, mixed, root / f"even-{name}", *flags, "--FixedAttempts=1",
              hash_name=name, expected_draws=(1, 1))
        solve(create, mixed, root / f"even-raw-{name}", *flags,
              "--DisableOddSeeds", "--GraphImpl=1", "--Rng=Philox43210",
              "--RngSeed=2", "--AttemptsBeforeTableResize=64", hash_name=name)

    # Rotating either product right by one and multiplying by eight
    # discards every set bit, regardless of the initial factor.
    mixed.write_text("0x40000000\n")
    solve(create, mixed, root / "erased-products", "--NoFileIo",
          "--Seeds=0,0,0x010100,8,8", "--FixedAttempts=1",
          hash_name="Mulshrolate4RX", expected_draws=(1, 1))

    # The two rotated values differ by bit 26. Multiplication
    # modulo 2**32 leaves both high nibbles at zero or both at 15.
    for factor in (1, 2, 127, 129, 0xffffffff):
        solve(create, mixed, root / f"low-product-{factor}", "--NoFileIo",
              f"--Seeds=0,0,0x05051c,{factor},{factor}", "--FixedAttempts=1",
              "--MaxNumberOfTableResizes=0", hash_name="Mulshrolate4RX",
              expected_draws=(1, 1))

    # The shifted copy of bit 31 toggles with it. The products
    # 0xfc000000 and 0xf4000000 both select vertex 15.
    solve(create, mixed, root / "paired-xor", "--NoFileIo",
          "--Seeds=0,0,0x04041c,15,15", "--FixedAttempts=1",
          "--MaxNumberOfTableResizes=0", hash_name="MultiplyXorShiftMultiplyRX",
          expected_draws=(1, 1))

    # A factor of three can carry into the selected nibble. The
    # ordinary layout now has an admissible draw.
    solve(create, mixed, root / "product-carry", "--NoFileIo",
          "--Seeds=0,0,0x05051c,3,3", "--AttemptsBeforeTableResize=64",
          "--MaxNumberOfTableResizes=0", "--GraphImpl=1", "--RngSeed=2",
          "--Rng=Philox43210", hash_name="Mulshrolate4RX")

    # The XOR shift overlaps both free bits. All four possible
    # products have their high bit set, so both legs select vertex 1.
    mixed.write_text("0x20000000\n")
    solve(create, mixed, root / "overlapping-xor", "--NoFileIo",
          "--Seeds=0,0,0x01011f,3,3", "--FixedAttempts=1",
          "--MaxNumberOfTableResizes=0", hash_name="MultiplyXorShiftMultiplyRX",
          expected_draws=(1, 1))

    # Key 0x55555555 loops. Both other keys have the same two initial
    # products, so variable edges still collide even in disjoint banks.
    mixed.write_text("1\n0x55555555\n0x80000001\n")
    solve(create, mixed, root / "mixed-collision", "--NoFileIo",
          "--Seeds=2,2,0x020200", "--GraphImpl=1",
          "--AttemptsBeforeTableResize=2", "--MaxNumberOfTableResizes=0",
          hash_name="MultiplyXorShiftMultiplyRX", expected_error=0x60040082)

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
              f"--AttemptsBeforeTableResize={limit}",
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
              "--GraphImpl=1", "--AttemptsBeforeTableResize=64",
              hash_name="Mulshrolate4RX")

    # Rotating the high bit right by one gives 0x40000000. An odd
    # final multiplier can change that value, so allow ordinary graphs.
    solve(create, one, root / "rotated-variable", *pinned[:-2],
          "--Seeds=0x80000000,0x40000000,0x200100,0,1", "--GraphImpl=1",
          "--AttemptsBeforeTableResize=64", "--Rng=Philox43210",
          "--RngSeed=0x20261212", hash_name="Mulshrolate4RX")

    # The first raw draw gives the free factor even parity for this
    # Philox seed. Keep the ordinary graph when the budget admits it.
    solve(create, one, root / "periodic-factor", *pinned[:-2],
          "--Seeds=0,0x80000000,0x202000,0x80000000,1", "--GraphImpl=1",
          "--AttemptsBeforeTableResize=68", "--Rng=Philox43210",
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
        for limit in ("FixedAttempts", "MaxAttempts", "AttemptsBeforeTableResize"):
            solve(create, high_bit, root / f"first-draw-{limit}-{workers}",
                  "--NoFileIo", "--KeySizeInBytes=8", f"--{limit}={budget}",
                  "--MaxNumberOfTableResizes=0", "--Seeds=0x077cb531",
                  *(["--Bipartite"] if budget == 2 else []),
                  hash_name="MultiplyShiftRX", workers=workers)

    # A forced common shift of 31 leaves only two ordinary vertices.
    # Split ranges can solve this pair even with both multipliers free.
    last = ",".join(["0"] * 31 + ["1"])
    for name, seeds in (("random", []), ("zero", ["--Seeds=0"])):
        solve(create, pair, root / f"last-{name}", "--NoFileIo",
              "--KeySizeInBytes=8", "--MaxNumberOfTableResizes=0", *seeds,
              f"--Seed3Byte1MaskCounts={last}", hash_name="MultiplyShiftRX")

    # Even multipliers collapse 0x40000000 and 0xc0000000 to the same
    # edge. A split cannot help. Both graphs must report the resize limit
    # instead of rejecting an ordinary-only implementation.
    even = root / "Even.8.keys"
    words = [1, 2, 3] + [1 << bit for bit in range(2, 31)] + [0xc0000000]
    even.write_bytes(b"".join(struct.pack("<Q", 0xffffffff00000000 | word)
                              for word in words))
    for impl in (1, 3):
        solve(create, even, root / f"even-{impl}", *pinned[:-1],
              f"--GraphImpl={impl}", "--Seeds=3721854806,2906162016",
              hash_name="MultiplyShiftRX", expected_error=0x60040082)

    # Both keys give edge (0, 15) on the first graph. The pinned
    # products separate after growth, without a self-loop at either size.
    for workers in (1, 3):
        for resizes in (0, 1):
            count = solve(create, pair, root / f"duplicate-{workers}-{resizes}",
                          "--NoFileIo", "--KeySizeInBytes=8",
                          f"--MaxNumberOfTableResizes={resizes}",
                          "--AttemptsBeforeTableResize=2",
                          "--Seeds=67108864,4160749568,27",
                          hash_name="MultiplyShiftRX", workers=workers,
                          expected_error=0 if resizes else 0x60040082)
            if resizes and count != 32:
                raise AssertionError(count)

    # At 16 vertices key 1 loops. Ordinary growth to 32 fixes it,
    # whereas a split still maps keys 2 and 5 to the same edge at 32.
    # The default threshold must not keep retrying the smaller graph.
    growing = root / "Growing.8.keys"
    growing.write_bytes(struct.pack("<QQQ", 0xffffffff00000001,
                                    0xffffffff00000002, 0xffffffff00000005))
    for impl in (1, 3):
        count = solve(create, growing, root / f"growing-{impl}", "--NoFileIo",
                      "--KeySizeInBytes=8", f"--GraphImpl={impl}",
                      "--MaxNumberOfTableResizes=1",
                      "--Seeds=1409286145,1476395009", hash_name="MultiplyShiftRX")
        if count != 32:
            raise AssertionError(count)

    # These products differ at 64 vertices. GraphImpl 1 only accepts
    # the ordinary graph, so a spurious split would reject this build.
    cached_pair = Path(f"{pair}:Chm01_MultiplyShiftRX_And.TableSize")
    cached_pair.write_bytes(struct.pack("<Q", 64))
    pinned[-1] = "--Seeds=1073741826,1140850695"
    count = solve(create, pair, root / "cached-pair", *pinned,
                  "--GraphImpl=1", hash_name="MultiplyShiftRX")
    if count != 64:
        raise AssertionError(count)

    # Both explicit and automatic initial growth override a stale cache.
    cached_pair.write_bytes(struct.pack("<Q", 16))
    count = solve(create, pair, root / "initial-pair", "--NoFileIo", previous,
                  "--KeySizeInBytes=8", "--GraphImpl=1", pinned[-1],
                  "--InitialNumberOfTableResizes=2",
                  "--MaxNumberOfTableResizes=2",
                  "--AttemptsBeforeTableResize=16", hash_name="MultiplyShiftRX")
    if count != 64:
        raise AssertionError(count)

    count = solve(create, pair, root / "automatic-pair", "--NoFileIo",
                  previous, "--KeySizeInBytes=8", "--GraphImpl=1",
                  "--Seeds=1073741826,1207959559",
                  "--AutoResizeWhenKeysToEdgesRatioExceeds=0.1",
                  "--MaxNumberOfTableResizes=1",
                  "--AttemptsBeforeTableResize=16", hash_name="MultiplyShiftRX")
    if count != 32 or cache_bytes(cached_pair) != struct.pack("<Q", 16):
        raise AssertionError(count)

    # No grow attempt can run before this solve budget expires.
    for workers in (1, 2):
        count = solve(create, pair, root / f"limited-pair-{workers}",
                      "--NoFileIo", "--KeySizeInBytes=8", pinned[-1],
                      "--FixedAttempts=16", "--AttemptsBeforeTableResize=32",
                      hash_name="MultiplyShiftRX", workers=workers)
        if count != 16:
            raise AssertionError(count)

    # A rejected split must also close the writable size stream on failure.
    rejected = root / "Rejected.8.keys"
    rejected.write_bytes(pair.read_bytes())
    solve(create, rejected, root / "rejected-pair", "--GraphImpl=1",
          "--KeySizeInBytes=8", "--MaxNumberOfTableResizes=0",
          "--AttemptsBeforeTableResize=16", "--Seeds=1073741826,1073741831",
          hash_name="MultiplyShiftRX", expected_error=0xE0040230)
    if cache_bytes(Path(f"{rejected}:Chm01_MultiplyShiftRX_And.TableSize")):
        raise AssertionError("The rejected projection left a stale size")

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
                  "--Bipartite", "--AttemptsBeforeTableResize=1",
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

    # Identical fixed multipliers and a common shift force a self-loop
    # in a classic graph, even without a zero key. Both keys separate
    # on the first attempt once the legs use disjoint banks.
    pinned_keys = root / "Pinned.txt"
    pinned_keys.write_text("1\n2\n")
    for width, seeds, suffix in (
        (1, "2654435761,2654435761,257", "R"),
        (2, "2654435761,2654435761", "RX"),
        (4, "2654435761,2654435761", "RX"),
        (8, "1,1", "RX"),
    ):
        solve(create, pinned_keys, root / f"pinned-{width}", "--NoFileIo",
              f"--KeySizeInBytes={width}", "--DisableImplicitKeyDownsizing",
              f"--Seeds={seeds}", "--FixedAttempts=1",
              hash_name=f"MultiplyShift{suffix}")

    # Single-choice weights pin both shifts, even without a third seed.
    native_flags = ["--NoFileIo", "--KeySizeInBytes=8",
                    "--DisableImplicitKeyDownsizing"]
    weights = ",".join(["1"] + ["0"] * 31)
    pinned_keys.write_text("0x100000000\n0x200000000\n")
    solve(create, pinned_keys, root / "native-weighted", *native_flags,
          "--Seeds=1,1", "--FixedAttempts=1",
          f"--Seed3Byte1MaskCounts={weights}",
          f"--Seed3Byte2MaskCounts={weights}")

    # Every odd multiplier maps the high bit to itself modulo 2**64.
    # Even distinct pinned multipliers force a classic RX self-loop.
    pinned_keys.write_text("0x4000000000000000\n0x8000000000000000\n")
    solve(create, pinned_keys, root / "native-odd", *native_flags,
          "--Seeds=1,3", "--FixedAttempts=1", hash_name="MultiplyShiftRX")

    solve(create, pinned_keys, root / "native-odd-free", *native_flags,
          "--Seeds=3,0", "--FixedAttempts=1", "--Rng=Philox43210",
          "--RngSeed=0x20261212", hash_name="MultiplyShiftRX")

    # Distinct RX products for the first key become identical after
    # applying the graph shift, even at the largest default size.
    pinned_keys.write_text("0x100000000\n0x4000000000000000\n")
    solve(create, pinned_keys, root / "native-graph-shift", *native_flags,
          "--Seeds=1,3", "--FixedAttempts=1", hash_name="MultiplyShiftRX")

    # Both available shifts map the first key to zero on either leg.
    weights = ",".join(["0", "1", "1"] + ["0"] * 29)
    pinned_keys.write_text("0x100000000\n0x800000000\n")
    solve(create, pinned_keys, root / "native-shift-pairs", *native_flags,
          "--Seeds=1,1", "--FixedAttempts=1",
          f"--Seed3Byte1MaskCounts={weights}",
          f"--Seed3Byte2MaskCounts={weights}")

    # Shift 31 leaves just two vertices for two edges, even when the
    # second multiplier is free. The pinned first leg separates the keys.
    pinned_keys.write_text("0x100000000\n0x9000000000000000\n")
    solve(create, pinned_keys, root / "native-capacity", *native_flags,
          "--Seeds=1,0,31", "--FixedAttempts=1", hash_name="MultiplyShiftRX")

    # Independent pinned shifts can leave the same two-vertex domain.
    pinned_keys.write_text("0x2000000000000000\n0xa000000000000000\n")
    solve(create, pinned_keys, root / "native-r-capacity", *native_flags,
          "--Seeds=1,5,7967", "--FixedAttempts=1")

    # Both masks discard the high key, even with a free multiplier.
    pinned_keys.write_text("0x200000000\n0x8000000000000000\n")
    solve(create, pinned_keys, root / "native-r-masked", *native_flags,
          "--Seeds=1,0,513", "--FixedAttempts=1")

    # For shift 30 the first edge loops. Shift 31 leaves only two
    # vertices. A free odd multiplier can also fix a nonzero vertex.
    weights = ",".join(["0"] * 30 + ["1", "1"])
    for width in (4, 8):
        scale = 1 << (8 * width - 32)
        flags = ["--NoFileIo", f"--KeySizeInBytes={width}",
                 "--DisableImplicitKeyDownsizing", "--FixedAttempts=1"]
        pinned_keys.write_text(f"{0x60000000 * scale}\n{0xa0000000 * scale}\n")
        solve(create, pinned_keys, root / f"mixed-shifts-{width}", *flags,
              "--Seeds=1,5,7936", f"--Seed3Byte1MaskCounts={weights}")
        pinned_keys.write_text(f"{0x08000000 * scale}\n{0x40000000 * scale}\n")
        solve(create, pinned_keys, root / f"odd-product-{width}", *flags,
              "--Seeds=2,0,6940")

    # Narrow inputs widen before multiplication. The selected bits
    # of the high key are always zero even when the second seed varies.
    for width in (1, 2, 4):
        pinned_keys.write_text(f"2\n{1 << (8 * width - 1)}\n")
        solve(create, pinned_keys, root / f"masked-{width}", "--NoFileIo",
              f"--KeySizeInBytes={width}", "--Seeds=2,0,513",
              "--FixedAttempts=1")

    # Multiplying by three swaps these keys, so the ordinary graph
    # contains the same undirected edge twice at either key width.
    for width in (4, 8):
        key = 1 << (8 * width - 2)
        pinned_keys.write_text(f"{key:#x}\n{3 * key:#x}\n")
        solve(create, pinned_keys, root / f"reversed-edge-{width}",
              "--NoFileIo", f"--KeySizeInBytes={width}",
              "--DisableImplicitKeyDownsizing", "--Seeds=1,3",
              "--FixedAttempts=1", hash_name="MultiplyShiftRX")

    # A partial class can still give (2, 6) and (6, 2). A low bit
    # discarded by both shifts leaves that cycle intact. The last pair
    # gives (2, 6) and (2, 7), which need a classic 16-vertex graph.
    for width in (4, 8):
        shift = 8 * width - 32
        first = 0x20000000 << shift
        for other in (0x60000000, 0x60000001, 0x26000000):
            pinned_keys.write_text(f"{first}\n{other << shift}\n")
            solve(create, pinned_keys, root / f"rx-pair-{width}-{other:x}",
                  "--NoFileIo", f"--KeySizeInBytes={width}",
                  "--DisableImplicitKeyDownsizing", "--Seeds=1,3,28",
                  "--FixedAttempts=1", hash_name="MultiplyShiftRX")

    # The pinned RX edges form 1-3-11-1 and 1-3-9-11-1 cycles.
    for width in (4, 8):
        shift = 8 * (width - 1)
        for cycle in ((0x10, 0x3c, 0xb0), (0x10, 0x30, 0x90, 0xb0)):
            pinned_keys.write_text("".join(f"{k << shift}\n" for k in cycle))
            solve(create, pinned_keys, root / f"cycle-{width}-{len(cycle)}",
                  "--NoFileIo", f"--KeySizeInBytes={width}",
                  "--DisableImplicitKeyDownsizing", "--Seeds=1,3,28",
                  "--FixedAttempts=1", hash_name="MultiplyShiftRX")

    # Neither rotation can move the high bit into the selected
    # vertex bits, even with a free multiplier on the second leg.
    pinned_keys.write_text("0x80\n0x80000000\n")
    solve(create, pinned_keys, root / "rotate-variable", "--NoFileIo",
          "--Seeds=1,0,0x090800", "--AttemptsBeforeTableResize=2",
          "--MaxNumberOfTableResizes=0", hash_name="Mulshrolate2RX")

    # Free multipliers cannot create a four-edge forest when each
    # bank has only two reachable vertices.
    pinned_keys.write_text("1\n2\n3\n4\n")
    for suffix, shifts in (("R", 7967), ("RX", 31)):
        solve(create, pinned_keys, root / f"split-free-{suffix}",
              "--NoFileIo", "--GraphImpl=1", f"--Seeds=0,0,{shifts}",
              "--AttemptsBeforeTableResize=2", "--MaxNumberOfTableResizes=0",
              hash_name=f"MultiplyShift{suffix}", expected_error=0x60040082)

    # The sparse component map would exceed 64 MiB. In the ordinary
    # graph 524288 and 1572864 form a two-edge cycle. In disjoint
    # banks the first vertex is unique for every key.
    dense = root / "Dense.txt"
    with dense.open("w", encoding="ascii") as stream:
        stream.writelines(f"{key}\n" for key in range(1, 2_000_001))
    solve(create, dense, root / "dense-split", "--NoFileIo",
          "--Seeds=1,3,8224", "--FixedAttempts=1",
          "--MaxNumberOfTableResizes=0", expected_draws=(1, 1))

    # The last two edges coincide even at 2^24 vertices per bank.
    # Both fall outside the dense scan. Graph 1 cannot try the split,
    # so the ordinary solver should report the exhausted resize limit.
    with dense.open("a", encoding="ascii") as stream:
        stream.write("4194304\n12582912\n29360128\n")
    solve(create, dense, root / "partial-split", "--NoFileIo",
          "--Seeds=1,3,8224", "--GraphImpl=1", "--MaxNumberOfTableResizes=3",
          "--AttemptsBeforeTableResize=2", expected_error=0x60040082)

    # The 16-vertex graph can draw shifts through 28. Only the
    # split graph can draw 29 and separate the two second vertices.
    pinned_keys.write_text("0x01000000\n0x81000000\n")
    solve(create, pinned_keys, root / "split-extra-shift", "--NoFileIo",
          "--Seeds=1,1,1", "--AttemptsBeforeTableResize=64",
          "--MaxNumberOfTableResizes=0", "--Rng=Philox43210",
          "--RngSeed=0x20261212")

    # Both shifts are 31. The classic graph lacks capacity, and a
    # split still gives identical edges. Report the ordinary limit.
    pinned_keys.write_text("1\n2\n")
    for suffix, shifts in (("R", 7967), ("RX", 31)):
        solve(create, pinned_keys, root / f"split-capacity-{suffix}",
              "--NoFileIo", "--GraphImpl=1", f"--Seeds=1,3,{shifts}",
              "--AttemptsBeforeTableResize=2", "--MaxNumberOfTableResizes=0",
              hash_name=f"MultiplyShift{suffix}", expected_error=0x60040082)

    # The pinned leg maps all three keys to zero. Even with a free
    # multiplier the other bank has at most two reachable vertices.
    pinned_keys.write_text("1\n2\n3\n")
    for name, seeds in (("MultiplyShiftRX", "1,0,31"),
                        ("MultiplyShiftRX", "0,1,31"),
                        ("MultiplyXorShiftMultiplyRX", "1,0,0x01011f,1,0")):
        solve(create, pinned_keys, root / f"capacity-{name}-{seeds}",
              "--NoFileIo", "--GraphImpl=1", f"--Seeds={seeds}",
              "--AttemptsBeforeTableResize=2", "--MaxNumberOfTableResizes=0",
              hash_name=name, expected_error=0x60040082)

    # The pinned multiplier separates the keys even if the free
    # multiplier collapses both. Only the split graph can peel.
    pinned_keys.write_text("1\n0x80000000\n")
    for seeds in ("1,0,31", "0,1,31"):
        solve(create, pinned_keys, root / f"distinct-rx-{seeds}",
              "--NoFileIo", "--GraphImpl=1", f"--Seeds={seeds}",
              "--FixedAttempts=1", hash_name="MultiplyShiftRX",
              expected_error=0xE0040230)

        out = root / f"no-draws-{seeds}"
        solve(create, pinned_keys, out, "--NoFileIo", "--GraphImpl=1",
              f"--Seeds={seeds}", "--AttemptsBeforeTableResize=0",
              "--MaxNumberOfTableResizes=0", hash_name="MultiplyShiftRX",
              expected_error=0x60040082)
        report, = out.glob("*.csv")
        with report.open(newline="") as stream:
            row, = csv.DictReader(stream)
        if (int(row["Attempts"]) != 0 or row["TableCreateResult"] !=
                "PH_I_MAXIMUM_NUMBER_OF_TABLE_RESIZE_EVENTS_REACHED"):
            raise AssertionError(f"Unexpected zero-budget result for {seeds}")

    # Halving the vertex range merges two directed edges. A split
    # would not solve the cycle, so keep the ordinary failure code.
    pinned_keys.write_text("0x10000000\n0x38000000\n0x3c000000\n0xb0000000\n")
    flags = ["--NoFileIo", "--GraphImpl=1", "--Seeds=1,3,28",
             "--AttemptsBeforeTableResize=2", "--MaxNumberOfTableResizes=0"]
    solve(create, pinned_keys, root / "split-duplicate", *flags,
          hash_name="MultiplyShiftRX", expected_error=0x60040082)

    # A self-loop and a duplicate edge must give the same result in
    # either input order when verification is explicitly disabled.
    unordered = root / "Unordered.keys"
    words = [0x10000000, 0x11000000, 0x81000000]
    for order in range(2):
        unordered.write_bytes(struct.pack("<III", *words))
        solve(create, unordered, root / f"split-unordered-{order}", *flags,
              "--SkipKeysVerification", hash_name="MultiplyShiftRX",
              expected_error=0x60040082)
        words.reverse()

    # Both formats project to 1 and 2, producing (5, 10) and (10, 5).
    pinned_keys.write_text("0xffffffff00000001\n0xffffffff00000002\n")
    for source in (pair, pinned_keys):
        solve(create, source, root / f"projected-rx-{source.suffix[1:]}",
              "--NoFileIo", "--KeySizeInBytes=8", "--FixedAttempts=1",
              "--Seeds=0x50000000,0xa8000000,28", hash_name="MultiplyShiftRX")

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

    # Pinned RX products collide at 512 vertices per bank. After one
    # resize every key maps to its own pair, so no second improvement
    # is possible. The downsized keys are i, and (2**22 + 1) * i gives
    # the same top ten bits as the native product i << 54.
    pinned_keys.write_text("".join(f"{i << 54}\n" for i in range(1, 513)))
    projected_flags = ["--NoFileIo", "--KeySizeInBytes=8",
                       "--DoNotTryUseHash16Impl"]
    for name, flags, seed, best, draws in (
        ("native-best", native_flags, 1, 1, 1),
        ("native-tied", native_flags, 1, 2, 4096),
        ("projected-tied", projected_flags, (1 << 22) + 1, 2, 4096),
        ("native-limit", [*native_flags, "--MaxNumberOfEqualBestGraphs=4096"],
         1, 2, 4097),
    ):
        count = solve(create, pinned_keys, root / name, *flags,
                      f"--Seeds={seed},{seed}", "--FindBestGraph",
                      f"--BestCoverageAttempts={best}",
                      "--BestCoverageType=HighestNumberOfEmptyCacheLines",
                      "--MaxNumberOfTableResizes=1", hash_name="MultiplyShiftRX",
                      expected_draws=(draws, draws))
        if count != 2048:
            raise AssertionError((name, count))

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
        ("binary", ["--BinaryOnly"]),
        ("original", ["--DoNotHashAllKeysFirst", "--UseOriginalSeededHashRoutines"]),
    ):
        solve(create, wide, root / f"native-{name}", "--KeySizeInBytes=8",
              *flags, expected_error=0xE0040230)
