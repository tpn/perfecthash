#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Validate every CUDA row and reject mismatched graph images."""

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from cook import (
    FORCED,
    LOADER,
    SDK_LIBRARIES,
    cook,
    cook_keys,
    endpoint_metrics,
    read_metrics,
    skewed_vertices,
    solve,
    solver_environment,
    spread,
    stage_linux_runtime,
    stage_solver,
)
from test_cpu import check_output_error


def check_cudart(args, directory):
    # Override the SONAME only where the loader honors LD_LIBRARY_PATH.
    # Copy the configured file so constructors still see a valid runtime.
    for client, options in ((args.bench, ["unused", "1", "1"]),
                            (args.shader, ["10000", "5", "0", "1"])):
        dynamic = subprocess.check_output([args.readelf, "-d", client],
                                          env=dict(os.environ, LC_ALL="C"))
        if b"(RUNPATH)" not in dynamic:
            continue
        name = re.search(rb"\(NEEDED\).*\[(libcudart\.so[.0-9]*)\]", dynamic)
        if not name:
            raise ValueError(f"no shared CUDA runtime on {client}")
        other = directory / name[1].decode("ascii")
        shutil.copyfile(args.cudart, other)
        path = os.pathsep.join(filter(None, (str(directory),
                                            os.environ.get("LD_LIBRARY_PATH"))))
        result = subprocess.run([client, *options], capture_output=True,
                                env=dict(os.environ, LD_LIBRARY_PATH=path),
                                timeout=30)
        if (result.returncode != 1 or result.stdout or
                b"runtime for cudaRuntimeGetVersion" not in result.stderr or
                os.fsencode(other) not in result.stderr):
            raise ValueError(f"expected {client} to reject {other}: {result.stderr!r}")


def check_linux_runtimes(client, alternate, root, exe, library_dir, cudart,
                         static_cudart=False):
    # Keep the real solver environment and vary the expected file. This
    # exercises each mismatch even when the solver has a fixed RPATH.
    root.mkdir()
    runtime = root / "selected"
    runtime.mkdir()
    stage_linux_runtime(runtime, cudart)
    env, library = solver_environment(exe, library_dir, runtime)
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
                cook(unused, exe, 256, other, create=True, cudart=cudart,
                     static_cudart=static_cudart)
            except ValueError as error:
                expected = f"expected {other / mismatch}"
                if unused.exists() or expected not in str(error):
                    raise
            else:
                raise ValueError(f"accepted the wrong {mismatch}")

    # For shared-cudart SDKs, reject a distinct libcudart copy. For
    # static-cudart SDKs, requiring a shared libcudart trace must fail,
    # and static_cudart=True without --cudart must reject any shared trace.
    other = root / "runtime" / "other-cudart.so"
    other.parent.mkdir()
    shutil.copyfile(cudart, other)
    with patch("cook.solver_environment", return_value=(env, library)):
        try:
            cook(unused, exe, 256, library_dir, cudart=other, create=True,
                 static_cudart=False)
        except ValueError as error:
            expected_msg = ("cannot verify libcudart"
                            if static_cudart else f"expected {other}")
            if unused.exists() or expected_msg not in str(error):
                raise
        else:
            raise ValueError("accepted competing or missing solver CUDA runtime")
        if static_cudart:
            fake_trace = b"".join(
                b"  1:\tcalling init: " + os.fsencode(item) + b"\n"
                for item in (
                    library / "libPerfectHash.so",
                    library / "libPerfectHashCuda.so",
                    other.parent / "libcudart.so.13",
                )
            )
            fake_ok = subprocess.CompletedProcess([], 0, b"", fake_trace)
            with patch("cook.subprocess.run", return_value=fake_ok), \
                 patch("pathlib.Path.rglob", return_value=[Path("probe.pht1")]):
                try:
                    cook(unused, exe, 256, library_dir, create=True,
                         static_cudart=True)
                except ValueError as error:
                    if "static-cudart solver loaded unexpected" not in str(error):
                        raise
                else:
                    raise ValueError("static-cudart accepted shared libcudart trace")

    # The negative client expects a separate copy of the same library.
    # Use the normal loader paths even with a fixed RPATH or sanitizers.
    if alternate.samefile(library / "libPerfectHashCuda.so"):
        raise ValueError("expected a separate CUDA library")
    result = subprocess.run([client, unused, "1", "1"], env=env,
                            capture_output=True, timeout=30)
    error = b"CompactPilot requires the configured SDK runtime"
    if result.returncode != 1 or result.stdout or error not in result.stderr:
        raise ValueError("spatial client accepted the wrong CUDA library")


def check_windows_staging(root):
    # The separate CMake test checks PE parsing. Simulate a plugin
    # requiring cudart64_12 here to exercise the cooker's call boundary
    # even when the installed plugin links its CUDA runtime statically.
    sdk = root / "private"
    sdk.mkdir()
    exe = sdk / "PerfectHashCreate.exe"
    exe.touch()
    for name in ("perfecthash.dll", "perfecthashcuda.dll", "local.dll"):
        (sdk / name).write_bytes(b"local")
    (sdk / "cudart64_12.dll").touch()
    for major in (12, 13):
        stage = root / f"stage{major}"
        stage.mkdir()
        target = root / f"cudart64_{major}.dll"
        target.write_bytes(b"chosen")

        def inspect(command, *, stage=stage, target=target, major=major, **options):
            if f"-DDLL={(stage / 'PerfectHashCuda.dll').as_posix()}" not in command:
                raise ValueError("wrong plugin inspected")
            if f"-Druntime_name={target.name}" not in command:
                raise ValueError("missing selected runtime name")
            if major != 12 and options.get("check"):
                raise subprocess.CalledProcessError(1, command)

        with patch("cook.subprocess.run", side_effect=inspect) as run:
            try:
                stage_solver(stage, exe, target)
            except subprocess.CalledProcessError:
                if major == 12:
                    raise
            else:
                if major != 12:
                    raise ValueError("ignored a competing CUDA runtime import")
            run.assert_called_once()
        for name in ("PerfectHash.dll", "PerfectHashCuda.dll", "local.dll"):
            if (stage / name).read_bytes() != b"local":
                raise ValueError("missing local dependency")
        if (stage / target.name).read_bytes() != b"chosen":
            raise ValueError("wrong CUDA DLL staged")

    # On case-sensitive volumes two source files can collide after
    # canonicalization. Reject the pair before invoking the inspector.
    alias = sdk / "PerfectHashCuda.dll"
    if not alias.exists():
        alias.touch()
        stage = root / "ambiguous"
        stage.mkdir()
        with patch("cook.subprocess.run") as run:
            try:
                stage_solver(stage, exe, target)
            except ValueError as error:
                if "ambiguous solver dependency" not in str(error):
                    raise
            else:
                raise ValueError("accepted two spellings of the plugin")
            run.assert_not_called()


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
        with patch("cook.subprocess.run", return_value=failure) as run:
            try:
                cook(unused, exe, 256, library_dir, create=True)
            except RuntimeError as error:
                command = run.call_args.args[0]
                if ("--CuAttemptShard=0,2" not in command or
                        "--SkipMemoryCoverageInFirstGraphWinsMode" not in command):
                    raise ValueError(
                        "did not probe the first-winner options"
                    ) from error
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


def check_endpoints():
    # The default 32 KiB table stays unchanged. Growing the next larger
    # bank must establish the +33 line displacement, even after wrap.
    for count, half in ((3893, 4096), (3894, 4112), (100352, 105392)):
        target = skewed_vertices(count) // 2
        if half == 4096:
            if target != half:
                raise ValueError("unexpected skew for a small table")
        elif not (half <= target < half + 1024 and target * 4 % 4096 == 2112):
            raise ValueError("invalid FastRange skew")
    # The first 256 keys touch one line per bank. The anchored last
    # window adds a second line in each bank, including a zero-only root.
    keys = np.arange(257, dtype=np.uint64)
    keys[-1] = 2048
    seed = (1 << 20, 1 << 20, 0x001f1f00, 1, 1)
    occupancy = np.zeros(8, dtype=np.uint8)
    occupancy[4] = 1
    if endpoint_metrics(keys, 32, seed, occupancy) != (3, 3):
        raise ValueError("wrong window or zero-sector count")
    occupancy.fill(1)
    if endpoint_metrics(keys, 32, seed, occupancy) != (3, 0):
        raise ValueError("assignment values affected endpoint score")


def check(bench, root, cuco):
    result = subprocess.run([bench, root, "1025", "1"], check=True,
                            stdout=subprocess.PIPE, text=True)
    rows = list(csv.DictReader(result.stdout.splitlines()))
    methods = {"chm-first", "chm-sector", "packed", "tagged", "split",
               "tree", "xor-grid"}
    methods.update(["chm-cpu-first", "chm-endpoint"])
    graphs = {method for method in methods if method.startswith("chm-")}
    methods.update(method + "-skew33" for method in graphs)
    methods.update(["chm-cpu-first-sized33", "chm-endpoint-sized33"])
    if cuco:
        methods.update(["cuco5", "cuco8"])
    expected = {(name, method + suffix)
                for name in ("camera-256", "diffuse-256", "hits-256")
                for method in methods for suffix in ("", "-mask")}
    misses = {}
    false_hits = {}
    sizes = {}
    for row in rows:
        name = row["workload"]
        method = row["method"]
        expected.remove((name, method))
        sizes[name, method] = int(row["bytes"])
        if name == "hits-256":
            if row["misses"] != "0":
                raise ValueError("non-member in hit stream")
        elif not 0 < int(row["misses"]) < int(row["queries"]):
            raise ValueError(row)
        if (int(row["queries"]) != 1025 * 64 or int(row["keys"]) != 100352
                or misses.setdefault(name, row["misses"]) != row["misses"]
                or int(row["bytes"]) <= 0 or int(row["setup_ns"]) <= 0
                or int(row["pass_ns"]) <= 0):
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
    for name in ("camera-256", "diffuse-256"):
        if not 0 <= false_hits[name, "xor-grid-mask"] < false_hits[name, "xor-grid"]:
            raise ValueError(f"mask failed to reject empty samples in {name}")
    # A single non-empty shard at this size. Check actual padding against
    # the solver's unmodified bank width, independently of the host loader.
    for method in graphs:
        report, = (root / (method[4:] + "0")).glob("PerfectHash*.csv")
        half = int(read_metrics(report)["NumberOfVertices"]) // 2
        gap = (33 * 64 - 4 * half) % 4096
        if not gap:
            raise ValueError("test scene needs a non-trivial skew")
        for name in misses:
            for suffix in ("", "-mask"):
                size = sizes[name, method + suffix]
                if sizes[name, method + "-skew33" + suffix] != size + gap:
                    raise ValueError(f"wrong skew in {name}, {method}")
                if (
                    method in ("chm-cpu-first", "chm-endpoint")
                    and sizes[name, method + "-sized33" + suffix] != size + 2 * gap
                ):
                    raise ValueError(f"wrong bank growth in {name}, {method}")
    check_output_error([bench, root, "1", "1"])
    path = root / "sector.bin"
    path.write_bytes(path.read_bytes()[:-1])
    result = subprocess.run([bench, root, "1", "1"], capture_output=True, text=True)
    if not result.returncode or "truncated" not in result.stderr:
        raise RuntimeError("truncated graph accepted or wrong error")


def check_shards(bench, root, exe, library_dir, cudart, static_cudart=False):
    # Two planes differing only in z bit 10 (Morton bit 32).
    # The first camera ray crosses the second plane at (1619,1619,1366).
    axis = spread(np.arange(1619, 1843, dtype=np.int64))
    plane = (axis[:, None] | (axis << 1) | (spread(342) << 2)).ravel()
    plane.sort()
    keys = np.concatenate([plane, plane | (1 << 32)]).astype("<u8")
    cook_keys(root, exe, 4096, keys, library_dir, cudart=cudart,
              static_cudart=static_cudart)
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
    parser.add_argument("--mismatch", type=Path, required=sys.platform == "linux")
    parser.add_argument("--alternate", type=Path, required=sys.platform == "linux")
    parser.add_argument("--readelf", type=Path)
    parser.add_argument("--cudart", type=Path, required=sys.platform == "linux")
    parser.add_argument("--shader", type=Path)
    parser.add_argument("--static-cudart", action="store_true")
    args = parser.parse_args()
    args.bench = args.bench.resolve(strict=True)
    if args.cudart is not None:
        args.cudart = args.cudart.absolute()
    if args.mismatch is not None:
        args.mismatch = args.mismatch.resolve(strict=True)
    if args.library_dir is not None:
        args.library_dir = args.library_dir.resolve(strict=True)
    # CTest runs in the build directory. The system temporary directory
    # may be on a Windows volume that does not support named streams.
    scratch = Path.cwd() if sys.platform == "win32" else None
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        directory = Path(tmp)
        exe = args.exe.resolve(strict=True)
        report = directory / "path.csv"
        report.write_bytes(b'Seed1,KeysFullPath,CommandLineW\n7,a,b\r\0,"x"\n')
        if read_metrics(report) != {"Seed1": "7"}:
            raise ValueError("path corrupted solver metrics")
        report.write_bytes(b'Seed1,KeysFullPath,CommandLineW\n7,path,""a \rb""\n')
        if read_metrics(report) != {"Seed1": "7"}:
            raise ValueError("command line corrupted solver metrics")
        if sys.platform == "linux":
            report.write_bytes(b"Hash,ComputerName,Seed1,KeysFullPath\n"
                               b"abc,build,box,7,a,b\n")
            with patch("cook.os.uname") as uname:
                uname.return_value.nodename = "build,box"
                row = read_metrics(report)
                if row["Seed1"] != "7" or row["ComputerName"] != "build,box":
                    raise ValueError("machine name corrupted solver metrics")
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
        check_endpoints()
        check_diagnostics(args.bench, directory, exe, args.library_dir)
        scene = directory / ("café-不" if sys.platform == "win32" else "a,b")
        scene.mkdir()
        settings = {"PH_VERIFY_CUDA_BATCH": "0"}
        check_windows_staging(directory)
        selected = args.cudart
        if sys.platform == "win32" and selected:
            # A broken runtime beside the installed solver would win
            # over PATH if the cook used the original directory.
            other = directory / "competing"
            other.mkdir()
            exe = stage_solver(other, exe, selected)
            (other / selected.name.lower()).write_bytes(b"")
        if sys.platform == "linux":
            if args.readelf:
                check_cudart(args, directory)
            check_linux_runtimes(
                args.mismatch,
                args.alternate,
                directory / "solver",
                exe,
                args.library_dir,
                args.cudart,
                args.static_cudart,
            )
            # Invalid libraries at the front of the inherited search path
            # would fail the cook if they displaced the selected SDK.
            other = directory / "competing"
            other.mkdir()
            for lib in ("libPerfectHash.so", "libPerfectHashCuda.so"):
                (other / lib).touch()
            # The requested toolkit may itself contain a conflicting
            # SDK. Include both real SONAME links and unusable SDKs.
            for path in args.cudart.parent.glob("libcudart.so*"):
                if path.is_file() and path.samefile(args.cudart):
                    (other / path.name).symlink_to(args.cudart)
            selected = other / args.cudart.name
            if not selected.exists():
                selected.symlink_to(args.cudart)
            # Exercise the solver independently of readelf and the
            # clients' RUNPATH. Put only competing copies ahead of it.
            conflict = directory / "foreign-runtime"
            conflict.mkdir()
            for name in SDK_LIBRARIES:
                (conflict / name).touch()
            for link in (directory / "solver" / "selected").iterdir():
                shutil.copyfile(link, conflict / link.name)
            settings["LD_LIBRARY_PATH"] = os.pathsep.join(filter(
                None, (str(conflict), os.environ.get("LD_LIBRARY_PATH"))))
        with patch.dict(os.environ, settings):
            child, _ = solver_environment(exe, args.library_dir)
            if "PH_VERIFY_CUDA_BATCH" in child:
                raise ValueError("forwarded disabled verification switch")
            previous = Path.cwd()
            try:
                os.chdir(scene)
                cook(Path("."), exe, 256, args.library_dir, cudart=selected,
                     static_cudart=args.static_cudart)
            finally:
                os.chdir(previous)
        if not (scene / "Shell0.keys").is_file() or not any(
                (scene / "sector0").glob("PerfectHash*.csv")):
            raise ValueError("solver diagnostics missing from scene")
        # Reuse the real reports with only the relevant counter damaged.
        for mode, field in (("sector", "Attempts"), ("endpoint", "FailedAttempts")):
            out = scene / (mode + "0")
            report, = out.glob("PerfectHash*.csv")
            row = read_metrics(report)
            row[field] = str(int(row[field]) + 1)
            metrics = patch("cook.read_metrics", return_value=row)
            with patch("cook.subprocess.run"), metrics:
                try:
                    solve(exe, scene / "Shell0.keys", out, mode, child, None)
                except ValueError as error:
                    if str(report) not in str(error):
                        raise
                else:
                    raise ValueError(f"accepted invalid {mode} attempt count")
        check(args.bench, scene, args.cuco)
        shards = directory / "shards"
        shards.mkdir()
        check_shards(args.bench, shards, exe, args.library_dir, args.cudart,
                     args.static_cudart)
