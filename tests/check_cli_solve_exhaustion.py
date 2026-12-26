# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Exercise the clustered-key hint through the native CLI failure path."""

import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


PH_I_MAXIMUM_SOLVE_ATTEMPTS_REACHED = 0x60040082
create, bulk, hologram = map(Path, sys.argv[1:])


def exhaust(source, attempts, *flags, hash_name="MultiplyShiftRX", exe=create,
            fast_range=True):
    with tempfile.TemporaryDirectory() as output:
        args = [exe, source, output, "Chm01", hash_name, "And", "1",
                "--NoFileIo", "--DisableCsvOutputFile",
                "--Rng=Philox43210", "--RngSeed=0",
                f"--MaxSolveAttempts={attempts}", *flags]
        if fast_range:
            args.append("--UseFastRange")
        result = subprocess.run(args, capture_output=True, timeout=30)

    expected = PH_I_MAXIMUM_SOLVE_ATTEMPTS_REACHED
    if sys.platform != "win32":
        expected &= 0xff
    progress = b"" if "--Silent" in flags else b"x\n"
    if result.returncode != expected or result.stdout != progress:
        raise AssertionError(result)
    return result.stderr


size = "--TableElements=65152"
hint = exhaust(hologram, 8, size)
for fragment in (b"Clustered keys [0x98000101, 0x980B49EC]",
                 b"equal-sum 4-cycles", b"mod 2^32", b"XorShiftMultiplyRX",
                 b"--TableElements", b"--MaxSolveAttempts", b"4.25x"):
    if fragment not in hint:
        raise AssertionError(f"Missing {fragment!r} in {hint!r}")

for name in ("MultiplyShiftR", "Mulshrolate2RX", "Mulshrolate4RX"):
    if b"equal-sum" not in exhaust(hologram, 8, size, hash_name=name):
        raise AssertionError(f"Missing hint for {name}")

for flag in ("--Silent", "--Quiet"):
    if exhaust(hologram, 8, size, flag):
        raise AssertionError(f"Unexpected diagnostic with {flag}")

classic = exhaust(hologram, 1, "--Seeds=1,1,16", fast_range=False)
if b"--TableElements" not in classic or b"4.25x" in classic:
    raise AssertionError(f"Unexpected power-of-two guidance: {classic!r}")

for option in ("--FastRangeBank1Ratio=1.05", "--FastRangeAsymmetryPreset=Auto",
               "--UseCacheSkew"):
    custom = exhaust(hologram, 1, "--Seeds=1,1", option)
    if b"enlarge the banks" not in custom or b"remove bank" not in custom:
        raise AssertionError(f"Unexpected guidance for {option}: {custom!r}")

with tempfile.TemporaryDirectory() as tmp:
    keys = Path(tmp) / "Test.keys"
    # Pin both multipliers to one. Uniform keys that land in the same
    # FastRange bucket now produce identical edges on the first attempt.
    # The larger sample exceeds eight pairs per difference by size alone.
    rng = random.Random(88)
    sample = set()
    for count in (1024, 262145):
        while len(sample) < count:
            sample.add(rng.randrange(1, 1 << 32))
        keys.write_bytes(struct.pack(f"<{count}I", *sorted(sample)))
        if exhaust(keys, 1, "--Seeds=1,1"):
            raise AssertionError(f"Unexpected hint for {count} uniform keys")

    # Only the gap test can fire with this outlier. Downsizing packs
    # the high word into the 32-bit solver key.
    words = [*range(1, 512), 0xffffffff]
    keys.write_bytes(struct.pack("<512Q", *(word << 32 for word in words)))
    wide = ("--KeySizeInBytes=8", "--Seeds=1,1")
    downsized = exhaust(keys, 1, *wide)
    if b"downsized keys [0x00000001, 0xFFFFFFFF]" not in downsized:
        raise AssertionError("Missing hint for downsized keys")
    if exhaust(keys, 1, *wide, "--DisableImplicitKeyDownsizing"):
        raise AssertionError("Unexpected hint for native 64-bit keys")
    if b"equal-sum" in exhaust(tmp, 1, *wide, exe=bulk):
        raise AssertionError("Unexpected hint during bulk creation")

    # Dense differences alone qualify even when every gap exceeds 64.
    keys.write_bytes(struct.pack("<2048I", *range(96, 2049 * 96, 96)))
    if b"equal-sum" not in exhaust(keys, 1, "--Seeds=1,1"):
        raise AssertionError("Missing hint for dense differences")
    if exhaust(keys, 1, "--Seeds=1,1,0x10101", hash_name="XorShiftMultiplyRX"):
        raise AssertionError("Unexpected hint for an XOR-folded hash")

    keys.write_bytes(struct.pack("<511I", *range(1, 512)))
    if exhaust(keys, 1, "--Seeds=1,1"):
        raise AssertionError("Unexpected hint below the key count threshold")
