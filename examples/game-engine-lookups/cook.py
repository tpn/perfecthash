#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Cook matched first-solution and sector-scored graphs for a thin shell."""

import argparse
import csv
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time

import numpy as np


# Two curved sheets. Integer arithmetic keeps the shell reproducible.
WIDTHS = {256: 224, 1024: 708, 4096: 2236}


def spread(x):
    return sum(((x >> i) & 1) << (i * 3) for i in range(12))


def shell(dim):
    width = WIDTHS[dim]
    x = np.arange(width, dtype=np.int64) + (dim - width) // 2
    xs = spread(x)
    keys = np.empty((2, width, width), dtype="<u8")
    for i, y in enumerate(x):
        dz = ((x - dim // 2) ** 2 + (y - dim // 2) ** 2) // (dim * 3)
        base = xs + 2 * spread(y)
        keys[0, i] = base + 4 * spread(dim // 2 - dim // 6 + dz)
        keys[1, i] = base + 4 * spread(dim // 2 + dim // 6 - dz)
    keys = keys.ravel()
    keys.sort()
    if np.any(keys[1:] == keys[:-1]):
        raise ValueError("shell overlaps")
    return keys


def solve(exe, path, out, best):
    out.mkdir()
    args = [
        str(exe), str(path), str(out), "Chm02", "MultiplyXorShiftMultiplyRX",
        "And", "1", "--CuConcurrency=1", "--CuDevices=0", "--BinaryOnly",
        "--UseFastRange", "--DoNotTryUseHash16Impl",
        "--MinNumberOfKeysForFindBestGraph=1", "--InitialNumberOfTableResizes=0",
        "--MaxNumberOfTableResizes=0", "--Rng=Philox43210", "--RngSeed=11",
        "--CuRngSeed=11",
    ]
    if best:
        args.extend(["--FindBestGraph", "--BestCoverageType=HighestGpuSectorScore",
                     "--FixedAttempts=32"])
    else:
        args.append("--FirstGraphWins")
    subprocess.run(args, check=True, timeout=180)
    report, = out.glob("PerfectHash*.csv")
    with report.open(errors="surrogateescape", newline="") as source:
        row, = csv.DictReader(source)
    expected = dict(TableCreateResult="S_OK", UsedAssigned16="N",
                    Algorithm="Chm02", HashFunction="MultiplyXorShiftMultiplyRX",
                    NumberOfTableResizeEvents="0")
    if best:
        expected.update(BestCoverageType="HighestGpuSectorScore",
                        FindBestMemoryCoverage="Y", Attempts="32")
    if any(row[k].strip() != v for k, v in expected.items()):
        raise ValueError(f"unexpected solver result in {report}")
    table, = out.rglob("*.pht1")
    return row, np.fromfile(table, dtype="<u4")


def seeds(row, prefix=""):
    return tuple(int(row[f"{prefix}Seed{i}"], 0) for i in range(1, 6))


def cook(root, exe, dim):
    cook_keys(root, exe, dim, shell(dim))


def csv_safe(path):
    # The solver writes unquoted path fields and can narrow UTF-16 to
    # one byte per code unit on Windows. U+4E0D becomes a carriage return.
    return str(path).isascii() and not any(c in str(path) for c in ',\r\n"')


def cook_keys(root, exe, dim, keys):
    for flag in ("PH_DEBUG_CUDA_CHM02", "PH_VERIFY_CUDA_BATCH"):
        if flag in os.environ:
            raise ValueError(f"unset {flag} before timing")
    # CommandLineW is quoted, but embedded quotes aren't escaped.
    if '"' in str(exe):
        raise ValueError("unsupported quote in solver command path")
    root = root.resolve()
    if csv_safe(root):
        write_images(root, root, exe, dim, keys)
        return

    with tempfile.TemporaryDirectory() as temporary:
        stage = Path(temporary).resolve()
        if not csv_safe(stage):
            raise ValueError("choose an ASCII temporary path without commas")
        write_images(root, stage, exe, dim, keys)
        for item in stage.iterdir():
            shutil.move(str(item), str(root / item.name))


def write_images(root, stage, exe, dim, keys):
    keys.tofile(root / "morton.bin")
    bounds = np.searchsorted(keys, np.arange(17, dtype=np.uint64) << 32)
    first = {}
    for mode in ("first", "sector"):
        best = mode == "sector"
        elapsed = 0
        with (root / f"{mode}.bin").open("wb") as image:
            image.write(struct.pack("<IIQ", dim, len(keys), 0))
            for shard, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
                if lo == hi:
                    image.write(bytes(28))
                    continue
                begin = time.perf_counter_ns()
                path = stage / f"Shell{shard}.keys"
                keys[lo:hi].astype("<u4").tofile(path)
                row, table = solve(exe, path, stage / f"{mode}{shard}", best)
                elapsed += time.perf_counter_ns() - begin
                if len(table) != int(row["NumberOfVertices"]) or (
                        int(row["NumberOfKeys"]) != hi - lo):
                    raise ValueError("unexpected graph dimensions")
                # Each row represents one 32-byte assignment sector.
                occupancy = (table.reshape(-1, 8) != 0).sum(axis=1)
                score = int(occupancy @ occupancy)
                occupancy.astype("u1").tofile(root / f"{mode}{shard}.occupancy")
                if best:
                    record = int(row["NewBestGraphCount"])
                    if (first[shard] != (len(table), seeds(row, "BestGraph1_"))
                            or score != int(row[f"BestGraph{record}_Value"])):
                        raise ValueError("unmatched candidates or score")
                else:
                    first[shard] = (len(table), seeds(row))
                image.write(struct.pack("<7I", hi - lo, len(table), *seeds(row)))
                table.tofile(image)
                print(mode, shard, hi - lo, score, flush=True)
            image.seek(8)
            image.write(struct.pack("<Q", elapsed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("dimension", type=int, choices=WIDTHS)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    cook(args.output.resolve(), args.exe.resolve(strict=True), args.dimension)
