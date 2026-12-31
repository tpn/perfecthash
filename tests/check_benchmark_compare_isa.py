# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Check that the x64 ISA comparison reports only compiled lookup widths."""
import os
import re
import subprocess
import sys

command = [*sys.argv[1:], "--keys=64",
           "--iterations=1", "--loops=1", "--no-std-map-baselines"]


def run(*arguments):
    return subprocess.run([*command, *arguments], text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=60,
                          env=dict(os.environ, PERFECT_HASH_ONLINE_MAX_CONCURRENCY="1"))


def compare(*arguments):
    comparison = run("--compare-isa", *arguments)
    if comparison.returncode:
        raise AssertionError(comparison.stdout)
    rows = set(re.findall(r"^(llvm|rawdog)\s+\w+\s+\w+\s+(x\d+)\s+\d",
                          comparison.stdout, re.MULTILINE))
    skipped = set(re.findall(r"^Skipping unsupported (llvm|rawdog) \w+ (x\d+)$",
                             comparison.stdout, re.MULTILINE))
    return comparison.stdout, rows, skipped


def width_available(hash_arg, backend, width, isa):
    # The ordinary benchmark may fall back to scalar, so read the actual
    # compiled widths from an independent single-width run.
    flags = [f"--jit-backend={backend}", f"--jit-max-isa={isa}", f"--index32x{width}"]
    if width in (4, 8):
        flags.append(f"--jit-vector-index32x{width}")
    probe = run(hash_arg, *flags)
    if probe.returncode:
        # PH_E_NOT_IMPLEMENTED
        if "CompileTable failed: 0xe0040230" not in probe.stdout:
            raise AssertionError(probe.stdout)
        return False
    compiled = re.search(r"JIT compiled widths:([^\n]*)", probe.stdout)
    if compiled is None:
        raise AssertionError(probe.stdout)
    return str(width) in compiled[1].split()


for name in (
    "Mulshrolate4RX",
    "Mulshrolate2RX",
    "XorShiftMultiplyRX",
    "MultiplyXorShiftMultiplyRX",
):
    hash_arg = f"--hash={name}"
    output, rows, skipped = compare(hash_arg)
    # RawDog's AVX1 x4 skip for 2RX must leave the later x8 and x16 entries intact.
    if name == "Mulshrolate2RX" and ("rawdog", "x4") not in skipped:
        raise AssertionError(f"Expected RawDog x4 skip\n{output}")
    for backend in ("llvm", "rawdog"):
        if (backend, "x1") not in rows:
            raise AssertionError(f"Missing {backend} scalar baseline\n{output}")
        for width, isa in ((4, "avx"), (8, "avx2"), (16, "avx512")):
            entry = (backend, f"x{width}")
            available = width_available(hash_arg, backend, width, isa)
            if (entry in rows) != available or (entry in skipped) == available:
                raise AssertionError(f"{entry} availability was {available}\n{output}")

    if name in ("Mulshrolate2RX", "XorShiftMultiplyRX"):
        output, capped_rows, capped_skips = compare(hash_arg, "--jit-max-isa=avx")
        avx_entries = {(backend, width) for backend in ("llvm", "rawdog")
                       for width in ("x1", "x4")}
        if (
            capped_rows != (rows & avx_entries)
            or capped_skips != (skipped & avx_entries)
        ):
            raise AssertionError(
                f"Unexpected results or skips under the AVX cap\n{output}"
            )
