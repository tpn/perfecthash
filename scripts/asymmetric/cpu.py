# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Compare SDK FastRange layouts with fixed probes and fresh placements."""

import argparse
import csv
import ctypes as ct
import hashlib
import json
import mmap
import os
import platform
import random
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LAYOUTS = {
    "sym": (0, 0, 0),
    "auto": (0, 0, 1),
    "l1": (0, 0, 2),
    "medium": (0.50, 2.20, 0),
    "extreme": (0.20, 5.50, 0),
    "large": (0.44, 2.50, 0),
}
SEARCHES = {
    "first": None,
    "locality": "HighestHardwareLocalityScore",
    "lines": "LowestNumberOfEndpointUsedCacheLines",
}
LARGE = 10_000_000
MILLION = 1_000_000
SMALL = 31_016
HUGE = 2 << 20
SHARED = "-dynamiclib" if sys.platform == "darwin" else "-shared"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cases(n):
    if n == SMALL:
        for bits in (16, 32):
            for search in SEARCHES:
                yield bits, search, "l1"
    elif n == MILLION:
        for layout in ("auto", "extreme", "large"):
            yield 32, "first", layout
    else:
        yield 32, "first", "medium" if n == 262144 else "large"


def keyset(n):
    if n == SMALL:
        return np.fromfile(ROOT / "keys/HologramWorld-31016.keys", np.uint32)
    # A bijective integer mixer keeps inputs unique without rejection sampling.
    x = np.arange(1, n + 1, dtype=np.uint32)
    x = (x ^ (x >> 16)) * np.uint32(0x7FEB352D)
    x = (x ^ (x >> 15)) * np.uint32(0x846CA68B)
    return np.sort(x ^ (x >> 16))


def library_dir(build):
    cache = (build / "CMakeCache.txt").read_text()
    for line in cache.splitlines():
        if line.startswith("CMAKE_INSTALL_LIBDIR:"):
            return build / line.split("=", 1)[1]
    raise ValueError("Expected CMAKE_INSTALL_LIBDIR in the SDK build")


def build_adapter(build, dest):
    commands = json.loads((build / "compile_commands.json").read_text())
    command = next(
        row["command"]
        for row in commands
        if "/PerfectHash.dir/PerfectHashOnlineJit.c.o" in row["command"]
    )
    flags = shlex.split(command)
    lib = library_dir(build)
    subprocess.run(
        [
            *flags[: flags.index("-o")],
            "-I" + str(ROOT / "src/PerfectHash"),
            SHARED,
            str(HERE / "online.c"),
            "-L" + str(lib),
            "-Wl,-rpath," + str(lib),
            "-lPerfectHash",
            *(["-ldl"] if sys.platform == "linux" else []),
            "-o",
            str(dest),
        ],
        check=True,
        cwd=build,
    )


def compile_header(folder):
    (header,) = folder.glob("*/*_CppHeaderOnly.hpp")
    name = header.name.split("_CppHeaderOnly.hpp")[0]
    vector = (
        ["-fno-vectorize", "-fno-slp-vectorize"]
        if sys.platform == "darwin"
        else ["-fno-tree-vectorize"]
    )
    cmd = [
        os.environ.get("CXX", "c++"),
        "-std=c++20",
        "-O3",
        "-fPIC",
        SHARED,
        "-march=native" if platform.machine() == "x86_64" else "-mcpu=native",
        *vector,
        '-DTABLE_HEADER="' + str(header) + '"',
        "-DTABLE_NAME=" + name,
        str(HERE / "aot.cpp"),
        "-o",
        str(folder / "aot.so"),
    ]
    print(json.dumps(cmd), flush=True)
    subprocess.run(cmd, check=True)


def create(build, folder, source, layout, bits, search, aot):
    folder.mkdir(parents=True)
    cmd = [
        str(build / "bin/PerfectHashCreate"),
        str(source),
        str(folder),
        "Chm01",
        "MultiplyXorShiftMultiplyRX",
        "And",
        "1",
        "--UseFastRange",
        "--Rng=Philox43210",
        "--RngSeed=13",
        "--Quiet",
        "--IndexOnly" if aot else "--BinaryOnly",
    ]
    if bits == 32:
        cmd.append("--DoNotTryUseHash16Impl")
    first, second, preset = LAYOUTS[layout]
    if preset:
        cmd.append("--FastRangeAsymmetryPreset=" + ("Auto" if preset == 1 else "L1"))
    elif first:
        cmd += [f"--FastRangeBank1Ratio={first}", f"--FastRangeBank2Ratio={second}"]
    if SEARCHES[search]:
        cmd += [
            "--FindBestGraph",
            "--FixedAttempts=128",
            "--BestCoverageType=" + SEARCHES[search],
            "--BestCoverageAttempts=128",
        ]
    else:
        cmd += [
            "--FirstGraphWins",
            "--AttemptsBeforeTableResize=128",
            "--MaxNumberOfTableResizes=0",
        ]
    print(json.dumps(cmd), flush=True)
    start = time.perf_counter_ns()
    with (folder / "cli.log").open("wb") as log:
        subprocess.run(
            cmd,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=600,
            cwd=folder,
        )
    wall = time.perf_counter_ns() - start
    (report,) = folder.glob("*.csv")
    with report.open(newline="") as stream:
        (row,) = csv.DictReader(stream)
    if row["TableCreateResult"] != "S_OK" or (row["UsedAssigned16"] == "Y") != (
        bits == 16
    ):
        raise RuntimeError(f"Check CLI result and assignment width in {report}")
    if SEARCHES[search] and row["BestCoverageType"] != SEARCHES[search]:
        raise RuntimeError(f"Search was not honored in {report}")
    (table,) = folder.glob("*/*.pht1")
    metadata = Path(str(table) + ":Info")
    receipt = {
        "command": cmd,
        "wall_ns": wall,
        "solve_us": int(row["SolveMicroseconds"]),
        "attempts": int(row["Attempts"]),
        "table": digest(table),
        "metadata": digest(metadata),
        "keys": digest(source),
    }
    (folder / "solve.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt), flush=True)


def folders(base, bits, search, layout):
    for label in ("sym", layout):
        yield label, base / f"{bits}-{search}-{label}"


def prepare(build, base, n, emit=False):
    base.mkdir(parents=True)
    source = base / "Dataset.keys"
    keys = keyset(n)
    if len(keys) != n or not np.all(keys[1:] > keys[:-1]):
        raise ValueError("Expected unique sorted 32-bit keys")
    keys.tofile(source)
    for bits, search, layout in cases(n):
        for label, folder in folders(base, bits, search, layout):
            # The three 1M comparisons share one symmetric table.
            if not folder.exists():
                create(build, folder, source, label, bits, search, emit)


def build_control(build, dest):
    # Compile the SDK translation unit again with the intrinsic disabled.
    # Load the control separately. All timed production routes use the SDK.
    commands = json.loads((build / "compile_commands.json").read_text())
    row = next(
        row
        for row in commands
        if "/PerfectHash.dir/PerfectHashOnlineJit.c.o" in row["command"]
    )
    flags = shlex.split(row["command"])
    link = []
    if sys.platform == "darwin":
        link = [
            "-Wl,-dead_strip",
            "-Wl,-exported_symbol,_PhOnlineJitIndex32BatchPrefetch",
        ]
    else:
        # Resolve hidden references against the same PIC objects as the SDK.
        objects = build / "src/PerfectHash/CMakeFiles/PerfectHash.dir"
        link = [
            str(obj)
            for obj in objects.glob("*.o")
            if obj.name != "PerfectHashOnlineJit.c.o"
        ]
        link += [str(obj) for obj in library_dir(build).glob("libPerfectHashAsm.a")]
        link += ["-lstdc++", "-ldl", "-lrt"]
    lib = library_dir(build)
    subprocess.run(
        [
            *flags[: flags.index("-o")],
            SHARED,
            "-D__builtin_prefetch(...)=((void)0)",
            row["file"],
            *link,
            "-L" + str(lib),
            "-Wl,-rpath," + str(lib),
            "-lPerfectHash",
            "-o",
            str(dest),
        ],
        check=True,
        cwd=build,
    )


def bind(folder):
    ptr, size, uint = ct.c_void_p, ct.c_size_t, ct.c_uint32
    sdk = ct.CDLL(str(folder / "bench.so"))
    for name, result, args in [
        (
            "BenchLoad",
            ptr,
            [ct.c_char_p, ptr, ptr, size, ct.c_double, ct.c_double, uint],
        ),
        ("BenchLibrary", ct.c_char_p, []),
        ("BenchPlace", ct.c_int, [ptr, ptr, size]),
        ("BenchCompile", ct.c_int, [ptr, uint]),
        ("BenchBatch", ct.c_int, [ptr, uint, ptr, size, ptr]),
        ("BenchClose", None, [ptr]),
        ("BenchOnline", ptr, [ptr]),
        ("BenchCode", ptr, [ptr, ct.POINTER(size)]),
        ("BenchAssigned", ptr, [ptr]),
    ]:
        fn = getattr(sdk, name)
        fn.argtypes, fn.restype = args, result
    sdk.no_hint = ct.CDLL(str(folder / "control.so")).PhOnlineJitIndex32BatchPrefetch
    sdk.no_hint.argtypes = [ptr, ptr, size, ptr]
    sdk.no_hint.restype = ct.c_int
    return sdk


def checked(status):
    if status:
        raise RuntimeError(f"SDK failure 0x{status & 0xffffffff:08x}")


def probes(keys):
    rng = np.random.default_rng(912)
    order = rng.permutation(len(keys)).astype(np.uint32)
    yield "uniform_random", keys[order], order
    if len(keys) == SMALL:
        weights = np.arange(1, SMALL + 1, dtype=float) ** -1.2
        zipf = order[rng.choice(SMALL, SMALL, p=weights / weights.sum())]
        yield "zipf_1.2", keys[zipf], zipf
        yield "sorted", keys, np.arange(SMALL, dtype=np.uint32)
        yield "l1l2_thrash", keys[order], order


def backing(address, size):
    # The guard regions keep the measured mapping separate in smaps.
    if sys.platform != "linux":
        return None
    with open("/proc/self/smaps") as stream:
        for line in stream:
            if line.startswith(f"{address:x}-{address + size:x} "):
                for field in stream:
                    if field.startswith("AnonHugePages:"):
                        return int(field.split()[1]) * 1024
                    if field.startswith("VmFlags:"):
                        break
                break
    raise RuntimeError("Could not verify the exact assignment mapping")


class Arm:
    def __init__(self, sdk, folder, layout, keys, bits, huge, rng):
        self.sdk = sdk
        (table,) = folder.glob("*/*.pht1")
        info = (ct.c_uint32 * 6)()
        self.handle = sdk.BenchLoad(
            os.fsencode(table), info, keys.ctypes.data, len(keys), *LAYOUTS[layout]
        )
        if not self.handle:
            raise ValueError(f"Unable to replay {table}")
        self.memory = None
        try:
            a, b, width, count, skew, asymmetric = info
            if count != len(keys) or width * 8 != bits or (layout == "sym") != (a == b):
                raise ValueError(f"Unexpected shape {list(info)}")
            if skew and a * width > 32768 and a * width % 4096 != 2112:
                raise ValueError("Incorrect cache skew")
            if (
                layout == "auto"
                and mmap.PAGESIZE == 4096
                and count == MILLION
                and b * width > 8 << 20
            ):
                raise ValueError("Auto exceeded the 4 KiB page guardrail")
            size = (a + b) * width
            alignment = HUGE if huge else mmap.PAGESIZE
            span = (size + alignment - 1) // alignment * alignment
            # Select an interior offset, then set the advice before first touch.
            # Vary the reservation more on macOS to perturb the subsequent
            # dynamic library placements used by the generated C++ tables.
            mac_aot = sys.platform == "darwin" and count == LARGE
            gap = rng.randrange(1, 8193 if mac_aot else 17) * alignment
            self.memory = mmap.mmap(
                -1, span + gap + 2 * alignment, flags=mmap.MAP_PRIVATE | mmap.MAP_ANON
            )
            first = ct.addressof(ct.c_char.from_buffer(self.memory))
            offset = gap + (-first) % alignment
            address = first + offset
            if sys.platform == "linux":
                self.memory.madvise(
                    mmap.MADV_HUGEPAGE if huge else mmap.MADV_NOHUGEPAGE, offset, span
                )
            checked(sdk.BenchPlace(self.handle, address, span))
            # Touch the rounded tail as well, so a partially filled final
            # huge page is covered by the same backing check.
            self.memory[offset + span - 1] = self.memory[offset + span - 1]
            actual = backing(address, span)
            if huge and actual != span:
                # MADV_COLLAPSE can promote pages synchronously on Linux.
                advise = ct.CDLL(None).madvise
                advise.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int]
                advise(address, span, 25)
                actual = backing(address, span)
            if actual is not None and actual != (span if huge else 0):
                raise RuntimeError(f"Unexpected THP coverage {actual}/{span}")
            self.info = {
                "layout": layout,
                "table": digest(table),
                "metadata": digest(Path(str(table) + ":Info")),
                "bank1": a * width,
                "bank2": b * width,
                "skew": skew,
                "second_only": bool(
                    asymmetric and a < b and a * width <= 32 << 20 and b * width >= HUGE
                ),
                "address": address,
                "span": span,
                "thp": actual,
            }
            self.aot = None
            if count == LARGE and (folder / "aot.so").exists():
                self.aot = ct.CDLL(str(folder / "aot.so"))
                self.aot.AotData.restype = ct.c_void_p
                self.aot.AotSize.restype = ct.c_size_t
                if self.aot.AotSize() != size:
                    raise ValueError("Wrong AOT payload size")
                for func in (self.aot.AotBatch, self.aot.AotScalar):
                    func.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p]
                    func.restype = None
                if (
                    hashlib.sha256(ct.string_at(self.aot.AotData(), size)).hexdigest()
                    != self.info["table"]
                ):
                    raise ValueError("Header and CLI table bytes differ")
        except BaseException:
            self.close()
            raise

    def close(self):
        self.sdk.BenchClose(self.handle)
        if self.memory:
            self.memory.close()

    def compile(self, width, out):
        checked(self.sdk.BenchCompile(self.handle, width))
        length = ct.c_size_t()
        code = self.sdk.BenchCode(self.handle, ct.byref(length))
        blob = ct.string_at(code, length.value)
        sha = hashlib.sha256(blob).hexdigest()
        (out / (sha + ".bin")).write_bytes(blob)
        return {"code": sha, "jit_address": self.sdk.BenchAssigned(self.handle)}

    def call(self, mode, keys, result):
        args = (keys.ctypes.data, len(keys), result.ctypes.data)
        if mode.startswith("Aot"):
            return getattr(self.aot, mode)(*args)
        if mode == "none":
            return self.sdk.no_hint(self.sdk.BenchOnline(self.handle), *args)
        flag = {"policy": 1, "both": 2, "repeat": 1}.get(mode, 0)
        return self.sdk.BenchBatch(self.handle, flag, *args)


def measure(arm, mode, stream, queries, expected, trash, reps):
    result = np.full_like(expected, 0xFFFFFFFF)
    checked(arm.call(mode, queries, result))
    if not np.array_equal(result, expected):
        raise RuntimeError(f"{mode} warm-up mismatch")
    samples = []
    for _ in range(reps):
        result.fill(0xFFFFFFFF)
        if stream == "l1l2_thrash":
            np.add(trash, 1, out=trash)
        begin = time.perf_counter_ns()
        status = arm.call(mode, queries, result)
        samples.append(time.perf_counter_ns() - begin)
        checked(status)
        if not np.array_equal(result, expected):
            raise RuntimeError(f"{mode} timed mismatch")
    return samples


def run(build, root, n, placement, huge, out, use_aot):
    sdk = bind(root)
    library = (
        "libPerfectHash.dylib" if sys.platform == "darwin" else "libPerfectHash.so"
    )
    loaded = sdk.BenchLibrary()
    if not loaded or not (library_dir(build) / library).samefile(os.fsdecode(loaded)):
        raise RuntimeError(f"Loaded SDK {loaded!r} does not match {build}")
    identity = {
        "host": platform.node(),
        "cpus": (
            sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None
        ),
        "sdk": digest(Path(os.fsdecode(loaded))),
        "adapter": digest(root / "bench.so"),
        "control": digest(root / "control.so"),
    }
    base = root / str(n)
    if use_aot and n == LARGE:
        identity["aot"] = [
            digest(folder / "aot.so")
            for _, folder in folders(base, 32, "first", "large")
        ]
    identity["keys"] = digest(base / "Dataset.keys")
    keys = np.fromfile(base / "Dataset.keys", np.uint32)
    if len(keys) != n:
        raise ValueError("Incorrect key count")
    streams = list(probes(keys))
    trash = np.ones(8 << 20, np.uint8)
    rng = random.Random(1873 + placement)
    order = [0, 1] if placement % 2 == 0 else [1, 0]
    for bits, search, layout in cases(n):
        arms = []
        try:
            for label, directory in folders(base, bits, search, layout):
                arms.append(Arm(sdk, directory, label, keys, bits, huge, rng))
            meta = {
                "identity": identity,
                "n": n,
                "bits": bits,
                "search": search,
                "candidate": layout,
                "placement": placement,
                "order": "AB" if order[0] == 0 else "BA",
                "page": mmap.PAGESIZE,
                "huge": huge,
                "load": os.getloadavg(),
                "arms": [a.info for a in arms],
            }
            modes = [1, 4, 8, 16]
            if n >= 262144:
                modes += ["policy", "both", "none", "repeat"]
            if use_aot and n == LARGE:
                if not all(a.aot for a in arms):
                    raise RuntimeError("Both AOT builds required")
                modes += ["AotScalar", "AotBatch"]
            if order[0]:
                modes.reverse()
            for mode in modes:
                jit = (
                    [a.compile(mode, out) for a in arms]
                    if isinstance(mode, int)
                    else []
                )
                for stream, queries, expected in streams:
                    values = [None, None]
                    for index in order:
                        values[index] = measure(
                            arms[index],
                            str(mode),
                            stream,
                            queries,
                            expected,
                            trash,
                            11 if n == SMALL else 3 if n < LARGE else 1,
                        )
                    row = dict(meta, route=str(mode), jit=jit, stream=stream, ns=values)
                    if str(mode).startswith("Aot"):
                        row["aot"] = [a.aot.AotData() for a in arms]
                    print(json.dumps(row), flush=True)
        finally:
            for arm in reversed(arms):
                arm.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "prepare", "aot", "run"])
    parser.add_argument("build", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--size", type=int, choices=[SMALL, 262144, MILLION, LARGE], default=SMALL
    )
    parser.add_argument("--placement", type=int, default=0)
    parser.add_argument("--emit", action="store_true")
    parser.add_argument("--huge", action="store_true")
    parser.add_argument("--with-aot", action="store_true")
    args = parser.parse_args()
    build = args.build.resolve()
    root = args.root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    if args.action == "build":
        build_adapter(build, root / "bench.so")
        build_control(build, root / "control.so")
    elif args.action == "prepare":
        if args.emit and args.size != LARGE:
            parser.error("--emit is used with --size 10000000")
        prepare(build, root / str(args.size), args.size, args.emit)
    elif args.action == "aot":
        for _, folder in folders(root / str(LARGE), 32, "first", "large"):
            compile_header(folder)
    else:
        if args.huge and (sys.platform != "linux" or args.size != MILLION):
            parser.error("--huge requires Linux and --size 1000000")
        out = root / "code"
        out.mkdir(exist_ok=True)
        run(build, root, args.size, args.placement, args.huge, out, args.with_aot)


if __name__ == "__main__":
    main()
