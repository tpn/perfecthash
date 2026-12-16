#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Validate every CUDA row and reject mismatched graph images."""

import argparse
import csv
import errno
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np

from cook import (FORCED, LOADER, SDK_LIBRARIES, cook, cook_keys,
                  initialized_library, initialized_paths, read_metrics,
                  solver_environment, spread)


def check_linux_runtimes(bench, root, exe, library_dir):
    # Keep the real solver environment and vary the expected file. This
    # exercises each mismatch even when the solver has a fixed RPATH.
    env, library = solver_environment(exe, library_dir)
    unused = root / "unused"
    for mismatch in SDK_LIBRARIES:
        other = root / mismatch
        other.mkdir()
        for name in SDK_LIBRARIES:
            if name == mismatch:
                shutil.copyfile(library / name, other / name)
            else:
                (other / name).symlink_to(library / name)
        with patch("cook.solver_environment", return_value=(env, other)):
            try:
                cook(unused, exe, 256, other, create=True)
            except ValueError as error:
                expected = f"expected {other / mismatch}"
                if unused.exists() or expected not in str(error):
                    raise
            else:
                raise ValueError(f"accepted the wrong {mismatch}")

    # A legacy DT_RPATH may keep the correct library in place. Use the
    # loader trace to check which runtime the actual client received.
    cuda = "libPerfectHashCuda.so"
    alternate = root / cuda
    probe = dict(env, LD_DEBUG="libs")
    probe.pop("LD_DEBUG_OUTPUT", None)
    probe["LD_LIBRARY_PATH"] = str(alternate) + ":" + env["LD_LIBRARY_PATH"]
    result = subprocess.run([bench, unused, "1", "1"], env=probe,
                            capture_output=True, timeout=30)
    actual = initialized_library(result.stderr, cuda)
    if actual.samefile(library / cuda):
        # Ask the same glibc loader to ignore RPATH in this child.
        # Preloading a substitute would displace the sanitizer runtime.
        paths = initialized_paths(result.stderr)
        loader, = [p for p in paths if p.name.startswith("ld-linux")]
        dirs = dict.fromkeys(str(p.parent) for p in paths)
        probe["LD_LIBRARY_PATH"] = os.pathsep.join(
            [str(alternate), *dirs, env["LD_LIBRARY_PATH"]])
        result = subprocess.run([loader, "--inhibit-rpath", "", bench,
                                 unused, "1", "1"], env=probe,
                                capture_output=True, timeout=30)
        actual = initialized_library(result.stderr, cuda)
    if not actual.samefile(alternate / cuda):
        raise ValueError(f"could not exercise CUDA override, got {actual}")
    error = b"CompactPilot requires the configured SDK runtime"
    if result.returncode != 1 or result.stdout or error not in result.stderr:
        raise ValueError("spatial client accepted the wrong CUDA library")


def check_diagnostics(bench, root, exe, library_dir):
    unused = root / "unused"
    diagnostic = b"CUDA initialization failed\n  123:\tcalling fini: probe\n"
    expected = ["exit 23", "CUDA initialization failed"]
    if sys.platform == "linux":
        other = root / "libPerfectHash.so"
        other.touch()
        diagnostic += b"  123:\tcalling init: " + os.fsencode(other) + b"\n"
        expected.append(f"solver loaded {other}, expected")
    for code, output, messages in [(23, diagnostic, expected),
                                   (0, b"", ["exit 0", "missing .pht1"])]:
        failure = subprocess.CompletedProcess([], code, b"", output)
        with patch("cook.subprocess.run", return_value=failure):
            try:
                cook(unused, exe, 256, library_dir, create=True)
            except RuntimeError as error:
                if unused.exists() or any(m not in str(error) for m in messages):
                    raise
            else:
                raise ValueError("accepted failed solver probe")
    env = dict(os.environ, CUDA_LAUNCH_BLOCKING="1")
    result = subprocess.run([bench, unused, "1", "1"], env=env,
                            capture_output=True, timeout=30)
    if (result.returncode != 1 or result.stdout or
            b"unset CUDA_LAUNCH_BLOCKING" not in result.stderr):
        raise ValueError("accepted blocking CUDA launches")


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
        check_diagnostics(args.bench, directory, exe, args.library_dir)
        scene = directory / ("café-不" if sys.platform == "win32" else "a,b")
        scene.mkdir()
        settings = {"PH_VERIFY_CUDA_BATCH": "0"}
        if sys.platform == "linux":
            # The system temporary directory may be mounted noexec.
            try:
                scratch = tempfile.TemporaryDirectory(dir=args.bench.parent)
            except OSError as error:
                if error.errno not in (errno.EROFS, errno.EACCES):
                    raise
                scratch = tempfile.TemporaryDirectory()
            with scratch as tmp_bin:
                check_linux_runtimes(args.bench, Path(tmp_bin), exe,
                                     args.library_dir)
            # Invalid libraries at the front of the inherited search path
            # would fail the cook if they displaced the selected SDK.
            other = directory / "competing"
            other.mkdir()
            for lib in ("libPerfectHash.so", "libPerfectHashCuda.so"):
                (other / lib).touch()
            settings["LD_LIBRARY_PATH"] = os.pathsep.join(filter(
                None, (str(other), os.environ.get("LD_LIBRARY_PATH"))))
        with patch.dict(os.environ, settings):
            child, _ = solver_environment(exe, args.library_dir)
            if "PH_VERIFY_CUDA_BATCH" in child:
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
