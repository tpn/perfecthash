#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Cook matched first, sector and endpoint controls for a thin shell."""

import argparse
import csv
import io
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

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


def read_metrics(report):
    # Each new output directory has one solve. All metrics we use precede
    # KeysFullPath. That unquoted field and the following command line
    # can contain commas or even record separators after UTF-16 narrowing.
    header, _, row = report.read_bytes().partition(b"\n")
    fields = header.decode("ascii").rstrip("\r").split(",")
    stop = fields.index("KeysFullPath")
    if sys.platform == "linux" and "ComputerName" in fields:
        # GetComputerNameA copies up to 63 bytes from gethostname().
        # The CSV writer leaves this field unquoted, even with commas.
        host = os.fsencode(os.uname().nodename)[:63]
        parts = row.split(b",", fields.index("ComputerName"))
        if parts[-1].startswith(host + b","):
            quoted = b'"' + host.replace(b'"', b'""') + b'"'
            parts[-1] = quoted + parts[-1][len(host):]
            row = b",".join(parts)
    text = row.decode("latin-1").replace("\0", "?")
    values = next(csv.reader(io.StringIO(text, newline="")), [])
    if len(values) < stop:
        raise ValueError(f"truncated solver metrics in {report}")
    return {fields[i]: values[i] for i in range(stop)}


SDK_LIBRARIES = ("libPerfectHash.so", "libPerfectHashCuda.so")


def solver_environment(exe, library_dir=None, runtime_dir=None):
    # Follow the installed and multi-config layouts in benchmark_chm02.py.
    env = os.environ.copy()
    # Older verifiers checked presence, including when set to zero.
    env.pop("PH_VERIFY_CUDA_BATCH", None)
    if sys.platform != "linux":
        if library_dir is not None:
            raise ValueError("--library-dir is Linux only")
        return env, None
    root = exe.parent.parent
    config = Path()
    if root.name == "bin" and exe.parent.name != "bin":
        root, config = root.parent, exe.parent.name
    if library_dir is not None:
        candidates = {library_dir.resolve(strict=True)}
    else:
        candidates = {(root / directory / config).resolve()
                      for directory in ("lib", "lib64")}
    pairs = [lib for lib in candidates if all((lib / name).is_file()
                                             for name in SDK_LIBRARIES)]
    if len(pairs) != 1:
        raise ValueError(f"expected one matching SDK library pair for {exe}")
    search = [str(pairs[0])]
    if runtime_dir is not None:
        search.insert(0, str(runtime_dir))
    for directory in search:
        if any(char in directory for char in ":;$"):
            raise ValueError(f"unsafe LD_LIBRARY_PATH component {directory}")
    if env.get("LD_LIBRARY_PATH"):
        search.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(search)
    return env, pairs[0]


# Chm02 coverage solves visit odd Philox subsequences. Skipping coverage
# switches to consecutive attempts, so use rank zero at stride two
# to preserve the search order in both the probe and measured solve.
FIRST_SOLVE = ("--FirstGraphWins", "--SkipMemoryCoverageInFirstGraphWinsMode",
               "--MaxSolveAttempts=32")
SECTOR = "HighestGpuSectorScore"
ENDPOINT = "LowestWindowedEndpointCacheLines"
# The endpoint predicate requires host vertex pairs and rejects Chm02.
MODES = {"first": ("Chm02", None), "sector": ("Chm02", SECTOR),
         "cpu-first": ("Chm01", None), "endpoint": ("Chm01", ENDPOINT),
         "cpu-first-sized33": ("Chm01", None),
         "endpoint-sized33": ("Chm01", ENDPOINT)}


def skewed_vertices(count):
    # PhChm01ComputeCacheSkewedFastRangeVertices with 32-bit assignments.
    # Round the default bank to 16 entries, then grow by less than a page
    # to put the second bank at a displacement of 33 lines mod 4096.
    half = (count + (count + 19) // 20 + 8 + 15) & ~15
    if half > 4096:
        half += (33 * 16 - half) % 1024
    return 2 * half


def solver_command(exe, path, out, mode="first", vertices=None):
    algorithm, objective = MODES[mode]
    args = [
        str(exe), str(path), str(out), algorithm, "MultiplyXorShiftMultiplyRX",
        "And", "1", "--BinaryOnly",
        "--SkipTestAfterCreate", "--UseFastRange", "--DoNotTryUseHash16Impl",
        "--MinNumberOfKeysForFindBestGraph=1", "--Rng=Philox43210", "--RngSeed=11",
    ]
    if algorithm == "Chm02":
        args.extend(["--CuConcurrency=1", "--CuDevices=0", "--CuRngSeed=11"])
    if vertices is not None:
        args.append(f"--TableElements={vertices}")
    if objective:
        args.extend(["--FindBestGraph", f"--BestCoverageType={objective}",
                     "--FixedAttempts=32"])
    else:
        args.extend(FIRST_SOLVE)
        if algorithm == "Chm02":
            args.append("--CuAttemptShard=0,2")
    return args


def _elf_imports_cudart(so_path):
    raw = so_path.read_bytes()
    if len(raw) < 64 or raw[:6] != b"\x7fELF\x02\x01":
        raise ValueError(f"expected 64-bit little-endian ELF shared object: {so_path}")
    e_phoff = struct.unpack_from("<Q", raw, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", raw, 54)
    loads = []
    dyn_off = dyn_sz = 0
    for i in range(e_phnum):
        p_type, _, p_offset, p_vaddr, _, p_filesz, _, _ = struct.unpack_from(
            "<IIQQQQQQ", raw, e_phoff + i * e_phentsize
        )
        if p_type == 1:
            loads.append((p_vaddr, p_offset, p_filesz))
        elif p_type == 2:
            dyn_off, dyn_sz = p_offset, p_filesz
    if not dyn_off:
        return False
    needed = []
    strtab_va = strsz = 0
    for pos in range(dyn_off, dyn_off + dyn_sz, 16):
        d_tag, d_val = struct.unpack_from("<qQ", raw, pos)
        if d_tag == 0:
            break
        if d_tag == 1:
            needed.append(d_val)
        elif d_tag == 5:
            strtab_va = d_val
        elif d_tag == 10:
            strsz = d_val
    for vaddr, offset, filesz in loads:
        if vaddr <= strtab_va < vaddr + filesz:
            str_off = offset + (strtab_va - vaddr)
            table = raw[str_off:str_off + strsz]
            for off in needed:
                end = table.find(b"\0", off)
                name = table[off:end if end != -1 else len(table)].decode(
                    "latin-1"
                )
                if re.fullmatch(r"libcudart[.]so(?:[.][0-9]+)*", name):
                    return True
            break
    return False


def initialized_paths(trace):
    # glibc reports attempted paths too. Only accept an actual initializer.
    lines = re.findall(rb"^[ \t]*[0-9]+:[ \t]+calling init: (.+)$", trace, re.M)
    return [Path(os.fsdecode(path)) for path in lines]


def initialized_library(trace, name):
    matches = [path for path in initialized_paths(trace) if path.name == name]
    if len(matches) != 1:
        raise ValueError(f"cannot verify {name} in the glibc loader trace")
    return matches[0]


def verify_solver(exe, env, library, root, cudart=None, *, static_cudart=None):
    # Chm02 opens the CUDA module with dlopen after startup. Trace one
    # untimed solve to include that module and any inherited DT_RPATH.
    probe = env.copy()
    if library is not None:
        probe["LD_DEBUG"] = "libs"
        probe.pop("LD_DEBUG_OUTPUT", None)
    # Windows stores table metadata in a named stream. Use the scene
    # volume even if the system temporary directory lacks stream support.
    parent = None
    if sys.platform == "win32":
        parent = root.resolve()
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        path = Path(tmp) / "Probe.keys"
        np.arange(1, 31017, dtype="<u4").tofile(path)
        out = Path(tmp) / "result"
        out.mkdir()
        args = solver_command(exe, path, out)
        result = subprocess.run(args, env=probe, capture_output=True, timeout=180)
        written = any(out.rglob("*.pht1"))

    failed = result.returncode != 0 or not written
    issues = []
    if library is not None:
        for name in SDK_LIBRARIES:
            try:
                actual = initialized_library(result.stderr, name)
                matches = actual.samefile(library / name)
            except OSError as error:
                issues.append(f"cannot compare {name}: {error}")
            except ValueError as error:
                # A failed solver may exit before loading the CUDA plugin.
                if not failed:
                    issues.append(str(error))
            else:
                if not matches:
                    issues.append(f"solver loaded {actual}, "
                                  f"expected {library / name}")
        expect_static = static_cudart
        if expect_static is None and cudart is not None:
            cuda_so = library / "libPerfectHashCuda.so"
            if cuda_so.is_file():
                expect_static = not _elf_imports_cudart(cuda_so)
        if (cudart is not None or expect_static is True) and not failed:
            runtimes = [path for path in initialized_paths(result.stderr)
                        if re.fullmatch(r"libcudart[.]so(?:[.][0-9]+)*", path.name)]
            if expect_static:
                if runtimes:
                    issues.append(
                        f"static-cudart solver loaded unexpected {runtimes[0]}"
                    )
            elif len(runtimes) != 1:
                issues.append("cannot verify libcudart in the glibc loader trace")
            else:
                try:
                    if not runtimes[0].samefile(cudart):
                        issues.append(f"solver loaded {runtimes[0]}, expected {cudart}")
                except OSError as error:
                    issues.append(f"cannot compare libcudart: {error}")
    if failed:
        if not written:
            issues.append("missing .pht1 table")
        # Keep the solver's diagnostics, excluding glibc's verbose trace.
        lines = (result.stdout + b"\n" + result.stderr).splitlines()
        details = b"\n".join(line for line in lines
                             if not re.match(rb"^\s*\d+:\t", line))
        issues.append(os.fsdecode(details[-2048:]))
        raise RuntimeError(f"--BinaryOnly probe failed (exit {result.returncode})\n"
                           + "\n".join(issues))
    if issues:
        raise ValueError("\n".join(issues))


def solve(exe, path, out, mode, env, vertices):
    algorithm, objective = MODES[mode]
    args = solver_command(exe, path, out, mode, vertices)
    subprocess.run(args, check=True, timeout=180, env=env)
    report, = out.glob("PerfectHash*.csv")
    row = read_metrics(report)
    expected = {
        "TableCreateResult": "S_OK",
        "UsedAssigned16": "N",
        "Algorithm": algorithm,
        "HashFunction": "MultiplyXorShiftMultiplyRX",
        "BenchmarkAttempts": "0",
        "BenchmarkWarmups": "0",
    }
    if vertices:
        expected.update(NumberOfVertices=str(vertices))
    if objective:
        expected.update(BestCoverageType=objective, FixedAttempts="32",
                        FindBestMemoryCoverage="Y")
        if algorithm == "Chm02":
            expected.update(Attempts="32")
        else:
            # Chm01 includes the GraphReset stop check in Attempts.
            completed = int(row["FailedAttempts"]) + int(row["SuccessfulAttempts"])
            if completed != 32:
                raise ValueError(f"incomplete search in {report}")
    else:
        expected.update(FirstGraphWins="Y", FindBestMemoryCoverage="N",
                        NumberOfUsedCacheLines="0", NumberOfUsedPages="0")
    if any(row[k].strip() != v for k, v in expected.items()):
        raise ValueError(f"unexpected solver result in {report}")
    table, = out.rglob("*.pht1")
    return row, np.fromfile(table, dtype="<u4")


def seeds(row, prefix=""):
    return tuple(int(row[f"{prefix}Seed{i}"], 0) for i in range(1, 6))


def endpoint_metrics(keys, half, seed, occupancy):
    # Reconstruct both FastRange endpoints. Count every 32-byte sector
    # touched by a build key despite all its assignments being zero.
    low = keys.astype(np.uint32)

    def sectors(a, shift, b):
        value = low * np.uint32(a)
        value = (value ^ (value >> (shift & 31))) * np.uint32(b)
        return (value.astype(np.uint64) * half) >> 35

    left = sectors(seed[0], seed[2] >> 8, seed[3])
    right = sectors(seed[1], seed[2] >> 16, seed[4]) + half // 8
    touched = np.zeros(len(occupancy), dtype=bool)
    touched[left] = True
    touched[right] = True
    blind = np.count_nonzero(touched & (occupancy == 0))

    # Match GraphCalculateEndpointLocalityCoverageCore, including the
    # anchored final window and its 64-byte line granularity.
    pairs = np.column_stack((left, right)) >> 1
    width = min(len(keys), 256)
    last = len(keys) - width
    starts = range(0, last, max(1, width // 2))
    total = sum(np.unique(pairs[i:i + width]).size for i in starts)
    return (total + np.unique(pairs[last:]).size) / (len(starts) + 1), blind


def cook(root, exe, dim, library_dir=None, *, create=False, cudart=None,
         static_cudart=None):
    cook_keys(root, exe, dim, None, library_dir, create=create, cudart=cudart,
              static_cudart=static_cudart)


# The current solver checks the first character for replay and forced
# launch modes. Older batch verifiers checked variable presence alone.
FORCED = ("PH_VERIFY_CUDA_BATCH", "PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK",
          "PH_FORCE_CUDA_HOST_WAVE_LOOP", "PH_FORCE_CUDA_TAIL_LAUNCH_PEEL")
LOADER = ("LD_PRELOAD", "LD_AUDIT", "LD_DEBUG")


def check_environment():
    for flag in LOADER:
        if os.environ.get(flag):
            raise ValueError(f"unset {flag} before timing")
    if "PH_DEBUG_CUDA_CHM02" in os.environ:
        raise ValueError("unset PH_DEBUG_CUDA_CHM02 before timing")
    for flag in FORCED:
        if os.environ.get(flag, "")[:1] not in ("", "0"):
            raise ValueError(f"unset {flag} before timing")
    if os.environ.get("CUDA_LAUNCH_BLOCKING", "") not in ("", "0"):
        raise ValueError("unset CUDA_LAUNCH_BLOCKING before timing")


def stage_solver(directory, exe, cudart):
    # Windows searches beside the executable before PATH. Use an
    # isolated application directory for both the probe and the solves.
    if not re.fullmatch(r"cudart64_[0-9]+[.]dll", cudart.name.lower()):
        raise ValueError("expected a Windows cudart64 DLL")
    shutil.copyfile(exe, directory / exe.name)
    # Keep private dependencies such as the MSVC runtime. Normalize the
    # two SDK names for case-sensitive staging volumes and leave out
    # competing CUDA runtimes.
    required = {"perfecthash.dll": "PerfectHash.dll",
                "perfecthashcuda.dll": "PerfectHashCuda.dll"}
    for file in exe.parent.iterdir():
        key = file.name.lower()
        if (key.endswith(".dll") and not key.startswith("cudart")
                and file.is_file()):
            destination = directory / required.get(key, file.name)
            if destination.exists():
                raise ValueError(f"ambiguous solver dependency {file}")
            shutil.copyfile(file, destination)
    for name in required.values():
        if not (directory / name).is_file():
            raise ValueError(f"missing {name} beside {exe}")
    name = cudart.name.lower()
    shutil.copyfile(cudart, directory / name)
    # A different import name could silently pick up a DLL from PATH.
    inspector = Path(__file__).resolve().parent / "cmake" / "RequireDeviceDll.cmake"
    command = [os.environ.get("GAME_CMAKE", "cmake"),
               f"-DDLL={(directory / 'PerfectHashCuda.dll').as_posix()}",
               f"-Druntime_name={name}"]
    for option in ("configured_dumpbin", "configured_shell_dumpbin",
                   "configured_llvm_objdump", "configured_shell_llvm_objdump",
                   "configured_objdump", "configured_shell_objdump", "CMAKE_OBJDUMP"):
        if tool := os.environ.get("GAME_" + option.upper()):
            command.append(f"-D{option}={tool}")
    subprocess.run([*command, "-P", inspector], check=True, timeout=60)
    return directory / exe.name


def stage_linux_runtime(runtime_dir, cudart):
    # Neither the SDK nor the toolkit directory should shadow
    # the other's selected files. Expose only the SONAME links
    # referring to this runtime for the lifetime of the cook.
    selected = cudart.resolve(strict=True)
    if not selected.is_file():
        raise ValueError(f"expected CUDA runtime file at {cudart}")
    for parent in {cudart.absolute().parent, selected.parent}:
        for path in parent.glob("libcudart.so*"):
            if (re.fullmatch(r"libcudart[.]so(?:[.][0-9]+)*", path.name)
                    and path.is_file() and path.samefile(selected)):
                link = runtime_dir / path.name
                if not link.exists():
                    link.symlink_to(selected)


def cook_keys(root, exe, dim, keys, library_dir=None, *, create=False,
              cudart=None, static_cudart=None):
    check_environment()
    exe = exe.resolve(strict=True)
    if not exe.is_file() or not os.access(exe, os.X_OK):
        raise ValueError(f"expected executable solver at {exe}")
    with ExitStack() as stack:
        runtime_dir = None
        if cudart is not None and sys.platform == "win32":
            stage = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            exe = stage_solver(stage, exe, cudart)
        elif cudart is not None:
            if sys.platform != "linux":
                raise ValueError("--cudart requires Linux or Windows")
            runtime_dir = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            stage_linux_runtime(runtime_dir, cudart)
        env, library = solver_environment(exe, library_dir, runtime_dir)
        verify_solver(exe, env, library, root, cudart,
                      static_cudart=static_cudart)
        write_scene(root, exe, dim, keys, env, create)


def write_scene(root, exe, dim, keys, env, create):
    if create:
        root.mkdir(parents=True)
    root = root.resolve(strict=True)
    if keys is None:
        keys = shell(dim)
    keys.tofile(root / "morton.bin")
    bounds = np.searchsorted(keys, np.arange(17, dtype=np.uint64) << 32)
    first = {}
    for mode, (algorithm, objective) in MODES.items():
        sized = mode.endswith("-sized33")
        elapsed = 0
        with (root / f"{mode}.bin").open("wb") as image:
            image.write(struct.pack("<IIQ", dim, len(keys), 0))
            for shard, lo in enumerate(bounds[:-1]):
                hi = bounds[shard + 1]
                if lo == hi:
                    image.write(bytes(28))
                    continue
                begin = time.perf_counter_ns()
                out = root / f"{mode}{shard}"
                out.mkdir()
                path = (out if sized else root) / f"Shell{shard}.keys"
                keys[lo:hi].astype("<u4").tofile(path)
                vertices = None
                if sized:
                    vertices = skewed_vertices(int(hi - lo))
                row, table = solve(exe, path, out, mode, env, vertices)
                elapsed += time.perf_counter_ns() - begin
                if len(table) % 32 or len(table) != int(row["NumberOfVertices"]) or (
                        int(row["NumberOfKeys"]) != hi - lo):
                    raise ValueError("unexpected graph dimensions")
                # Each row represents one 32-byte assignment sector.
                occupancy = (table.reshape(-1, 8) != 0).sum(axis=1)
                occupancy.astype("u1").tofile(root / f"{mode}{shard}.occupancy")
                window, blind = endpoint_metrics(keys[lo:hi], len(table) // 2,
                                                 seeds(row), occupancy)
                score = window if algorithm == "Chm01" else int(occupancy @ occupancy)
                if objective:
                    record = int(row["NewBestGraphCount"])
                    reported = float(row[f"BestGraph{record}_Value"])
                    initial = (len(table), seeds(row, "BestGraph1_"))
                    if (first[algorithm, sized, shard] != initial or
                            not math.isclose(score, reported, rel_tol=0, abs_tol=1e-6)):
                        raise ValueError(f"unmatched candidates or score in {out}")
                else:
                    first[algorithm, sized, shard] = (len(table), seeds(row))
                image.write(struct.pack("<7I", hi - lo, len(table), *seeds(row)))
                table.tofile(image)
                print(mode, shard, hi - lo, score, f"lines={window:.6f}",
                      f"zero_sectors_read={blind}", flush=True)
            image.seek(8)
            image.write(struct.pack("<Q", elapsed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("dimension", type=int, choices=WIDTHS)
    parser.add_argument("--library-dir", type=Path, help="Linux SDK libraries")
    parser.add_argument("--cudart", type=Path,
                        help="use this Linux or Windows CUDA runtime during the solve")
    runtime_group = parser.add_mutually_exclusive_group()
    runtime_group.add_argument(
        "--static-cudart",
        dest="static_cudart",
        action="store_const",
        const=True,
        default=None,
        help="require PerfectHashCuda to link cudart statically",
    )
    runtime_group.add_argument(
        "--shared-cudart",
        dest="static_cudart",
        action="store_const",
        const=False,
        help="require PerfectHashCuda to load the shared --cudart library",
    )
    args = parser.parse_args()
    cook(args.output, args.exe, args.dimension, args.library_dir,
         create=True, cudart=args.cudart, static_cudart=args.static_cudart)
