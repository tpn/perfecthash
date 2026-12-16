#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Validate every CUDA row and reject mismatched graph images."""

import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np

from cook import (FORCED, LOADER, cook, cook_keys, read_metrics,
                  solver_environment, spread)


def check(bench, root, cuco):
    result = subprocess.run([bench, root, "1025", "1"], check=True,
                            stdout=subprocess.PIPE, text=True)
    rows = list(csv.DictReader(result.stdout.splitlines()))
    methods = {"chm-first", "chm-sector", "packed", "tagged", "split",
               "tree", "xor-grid"}
    if cuco:
        methods.update(["cuco5", "cuco8"])
    expected = {(name, method + suffix)
                for name in ("camera-256", "diffuse-256")
                for method in methods for suffix in ("", "-mask")}
    misses = {}
    false_hits = {}
    for row in rows:
        name = row["workload"]
        method = row["method"]
        expected.remove((name, method))
        if (int(row["queries"]) != 1025 * 64 or int(row["keys"]) != 100352
                or not 0 < int(row["misses"]) < int(row["queries"])
                or misses.setdefault(name, row["misses"]) != row["misses"]
                or int(row["bytes"]) <= 0 or int(row["setup_ns"]) <= 0):
            raise ValueError(row)
        if method.startswith("xor-grid"):
            false_hits[name, method] = int(row["false_hits"])
            if row["exact"] != "0" or int(row["errors"]) <= 0:
                raise ValueError(row)
        elif row["exact"] != "1" or int(row["errors"]) != 0:
            raise ValueError(row)
    if expected:
        raise ValueError(expected)
    # A false hit on an empty cell disappears when the mask is active.
    for name in misses:
        if not 0 <= false_hits[name, "xor-grid-mask"] < false_hits[name, "xor-grid"]:
            raise ValueError(f"mask failed to reject empty samples in {name}")
    path = root / "sector.bin"
    path.write_bytes(path.read_bytes()[:-1])
    result = subprocess.run([bench, root, "1", "1"], capture_output=True, text=True)
    if not result.returncode or "truncated" not in result.stderr:
        raise RuntimeError("truncated graph accepted or wrong error")


def check_shards(bench, root, exe, library_dir):
    # Two planes differing only in z bit 10 (Morton bit 32).
    # The first camera ray crosses the second plane at (1619,1619,1366).
    axis = spread(np.arange(1619, 1843, dtype=np.int64))
    plane = (axis[:, None] | (axis << 1) | (spread(342) << 2)).ravel()
    plane.sort()
    keys = np.concatenate([plane, plane | (1 << 32)]).astype("<u8")
    cook_keys(root, exe, 4096, keys, library_dir)
    result = subprocess.run([bench, root, "1", "1"], check=True,
                            stdout=subprocess.PIPE, text=True)
    rows = list(csv.DictReader(result.stdout.splitlines()))
    cameras = [r for r in rows if r["workload"] == "camera-4096" and
               r["method"] in ("chm-first", "chm-sector")]
    if len(cameras) != 2 or any(r["misses"] != "63" or r["errors"] != "0"
                               for r in cameras):
        raise ValueError(cameras)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("bench", type=Path)
    parser.add_argument("--cuco", action="store_true")
    parser.add_argument("--library-dir", type=Path)
    args = parser.parse_args()
    args.bench = args.bench.resolve(strict=True)
    if args.library_dir is not None:
        args.library_dir = args.library_dir.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        exe = args.exe.resolve(strict=True)
        report = directory / "path.csv"
        report.write_bytes(b'Seed1,KeysFullPath,CommandLineW\n7,a,b\r\0,"x"\n')
        if read_metrics(report) != {"Seed1": "7"}:
            raise ValueError("path corrupted solver metrics")
        report.write_bytes(b'Seed1,KeysFullPath,CommandLineW\n7,path,""a \rb""\n')
        if read_metrics(report) != {"Seed1": "7"}:
            raise ValueError("command line corrupted solver metrics")
        flags = FORCED + LOADER + ("PH_DEBUG_CUDA_CHM02", "CUDA_LAUNCH_BLOCKING")
        for flag in flags:
            os.environ.pop(flag, None)
        for flag in flags:
            with patch.dict(os.environ, {flag: "1"}):
                try:
                    cook(directory / "unused", exe, 256, args.library_dir,
                         create=True)
                except ValueError as error:
                    if (directory / "unused").exists() or flag not in str(error):
                        raise
                else:
                    raise ValueError(f"accepted {flag}")
        try:
            cook(directory / "unused", exe, 256, directory, create=True)
        except ValueError as error:
            if (directory / "unused").exists() or not any(
                    text in str(error) for text in ("library pair", "--library-dir")):
                raise
        else:
            raise ValueError("accepted invalid library directory")
        scene = directory / ("café-不" if sys.platform == "win32" else "a,b")
        scene.mkdir()
        settings = {"PH_VERIFY_CUDA_BATCH": "0"}
        if sys.platform == "linux":
            # Invalid libraries at the front of the inherited search path
            # would fail the cook if they displaced the selected SDK.
            other = directory / "competing"
            other.mkdir()
            for lib in ("libPerfectHash.so", "libPerfectHashCuda.so"):
                (other / lib).touch()
            settings["LD_LIBRARY_PATH"] = os.pathsep.join(filter(
                None, (str(other), os.environ.get("LD_LIBRARY_PATH"))))
        with patch.dict(os.environ, settings):
            if "PH_VERIFY_CUDA_BATCH" in solver_environment(exe, args.library_dir):
                raise ValueError("forwarded disabled verification switch")
            previous = Path.cwd()
            try:
                os.chdir(scene)
                cook(Path("."), exe, 256, args.library_dir)
            finally:
                os.chdir(previous)
        if not (scene / "Shell0.keys").is_file() or not any(
                (scene / "sector0").glob("PerfectHash*.csv")):
            raise ValueError("solver diagnostics missing from scene")
        check(args.bench, scene, args.cuco)
        shards = directory / "shards"
        shards.mkdir()
        check_shards(args.bench, shards, exe, args.library_dir)
