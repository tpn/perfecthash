#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Benchmark fixed-size CUDA Chm02 solves with the Linux PerfectHashCreate CLI."""

import argparse
import array
import csv
import ctypes
import hashlib
import json
import os
import platform
import signal
import statistics
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

FIRST_WIN = 2_409_991
# Serial peel of the rejected prefix, grouped by (attempt - 1) % 8.
# Merging residues gives independent checks for widths 1, 2 and 4 too.
WARP_FAILURES = (85, 94, 109, 654, 88, 107, 123, 603)
MOST_DELETED = (12284, 12276, 12280, 12276, 12278, 12276, 12280, 12278)
INTENDED_SEED = 2315137215790911525
MAX_ORDERED_KEYS = 1 << 20
MODES = {"fastrange": "--UseFastRange", "bipartite": "--UseBipartiteGraph"}
PREFIX_LIMIT = "PH_I_MAXIMUM_SOLVE_ATTEMPTS_REACHED"
NO_SOLUTION = "PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION"

# Pin bytes as well as sizes. Staged inputs need neither a source tree nor NumPy.
UNIFORM = {
    4096: "b24790bd0d5dbb54640a4bdf7f6fef47f640c27d902974d527f9f1ddd73aa11d",
    31016: "ea025257b2614ee3fda47068082cfd7341ca2361161b9e356fd20d2333c8ec38",
    65535: "3b44ba586d838be15f51068b9de8515d64ec83d5e90d15920e066bf550ed8c63",
    65536: "d02b2a3de3e235cc9c58afdd0f85c2434759694f0250ab16058699304a87cb92",
    65537: "1e5799de65c7a4d2d8f3024f22502cca30d0e3562c8be49fe508e6bfd4100bad",
    100000: "5319be06b1535c5a0de132555adff316275c299aac3ba4bf3fc5c3c5e248013c",
    262144: "22a19dc10aa8988c5dac099b22609ae6c9e2e8fe24359869b1fc9e618379283f",
    1000000: "775283c891962fe923b5a0c9e52fd1b51668d99d6efbde0bae991008a1895771",
    1048576: "c107602e9fff8d4352857bea3a18605c9f77237e53f640c92b8a53553ba3b1e7",
    1048577: "288369dcd9fb25368bab44d668f2363fcb64ba866e0e3bfd6c2de91b233a7e0f",
    2500000: "5090d5dc625c9c15355c1666991915a9d15f5b044054144ed5f3969ded026d8a",
    10000000: "3f70eb8e488214db3dc697a0eec659cb80665174e5fde84b7a72ecb2419b30e1",
    24000000: "89d302c8e139eaf623373aae6ee75ef6a7f9767f9cd7241588c3cd5bfba9dcb8",
    50000000: "d32351c5eef005dd4a968fb784893f3426e73127bb1ab63a938ace17b7be1b67",
}
PATTERN = "ea3237116fcb3c69bbb4691f8e2ab6f2be99222b2f92366ec04dab23f7c876a9"
PREFIX = "6b4b6dac7664cd12a5282e15f2e9cb98a9d314b771cd929800be90b1818d1871"


@dataclass(frozen=True)
class Case:
    kind: str
    size: int
    mode: str
    seed: int
    limit: int

    @property
    def filename(self):
        if self.kind == "cyclic":
            return "Pattern1048576.keys"
        if self.kind == "uniform":
            return f"ZeroUniform32-{self.size}.keys"
        return "HologramPrefix12288.keys"

    @property
    def digest(self):
        if self.kind == "uniform":
            return UNIFORM[self.size]
        return PATTERN if self.kind == "cyclic" else PREFIX

    @property
    def algorithm(self):
        return (
            "MultiplyXorShiftMultiplyRX" if self.kind == "uniform" else "Mulshrolate2RX"
        )

    @property
    def dimensions(self):
        if self.mode == "fastrange":
            assigned16 = self.size <= 65536
            half = max(16, (self.size + (self.size + 19) // 20 + 8 + 15) & ~15)
            page = 2048 if assigned16 else 1024
            target = 1056 if assigned16 else 528
            if half > 8 * page:
                half += (target - half) & (page - 1)
            return self.size, 2 * half
        edges = 1 << (self.size - 1).bit_length()
        return edges, 2 * edges


def generate(case, path):
    """Write little-endian sorted uint32 keys. Only preparation needs NumPy."""
    if case.kind == "uniform":
        import numpy as np

        values = np.arange(1, case.size + 1, dtype=np.uint32) ^ 0x9E3779B9
        values ^= values >> 16
        values *= 0x7FEB352D
        values ^= values >> 15
        values *= 0x846CA68B
        values ^= values >> 16
        values.sort()
        values[0] = 0
        values.astype("<u4", copy=False).tofile(path)
        return

    source = Path(__file__).resolve().parents[1] / "keys/HologramWorld-31016.keys"
    data = source.read_bytes()
    if case.kind != "cyclic":
        path.write_bytes(data[: case.size * 4])
        return

    # Each copy occupies a disjoint range. Truncate the final copy at 2^20 keys.
    values = array.array("I")
    values.frombytes(data)
    if sys.byteorder != "little":
        values.byteswap()
    with path.open("wb") as stream:
        for start in range(0, case.size, len(values)):
            base = (start // len(values)) << 20
            block = array.array("I", (v + base for v in values[: case.size - start]))
            if sys.byteorder != "little":
                block.byteswap()
            block.tofile(stream)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_inputs(cases, directory, prepare=False):
    hashes = {}
    for case in cases:
        path = directory / case.filename
        if path.name in hashes:
            continue
        if prepare:
            generate(case, path)
        if path.stat().st_size != case.size * 4 or sha256(path) != case.digest:
            raise ValueError(f"wrong fixture bytes: {path}")
        hashes[path.name] = case.digest
    return hashes


def command(exe, case, devices, keys, output):
    width = str(len(devices))
    return [
        str(exe),
        str(keys / case.filename),
        str(output),
        "Chm02",
        case.algorithm,
        "And",
        width,
        f"--CuConcurrency={width}",
        "--CuDevices=" + ",".join(map(str, devices)),
        "--NoFileIo",
        "--SkipTestAfterCreate",
        MODES[case.mode],
        *([] if case.kind == "cyclic" else [f"--MaxSolveAttempts={case.limit}"]),
        "--Rng=Philox43210",
        f"--RngSeed={case.seed}",
        f"--CuRngSeed={case.seed}",
        (
            f"--FixedAttempts={case.limit}"
            if case.kind == "cyclic"
            else "--SkipMemoryCoverageInFirstGraphWinsMode"
        ),
    ]


def read_row(folder):
    files = list(folder.glob("PerfectHashTableCreate*.csv"))
    if len(files) != 1:
        raise ValueError(f"expected one result CSV, found {len(files)}")
    with files[0].open(newline="") as stream:
        header, values = csv.reader(stream, strict=True)
    if len(set(header)) != len(header) or len(header) != len(values):
        raise ValueError("duplicate or mismatched CSV columns")
    return {k: values[i].strip() for i, k in enumerate(header)}


def winning_seeds(case, attempt):
    """Reconstruct the winning Philox subsequence, including any zero retries."""
    mask = 0xFFFFFFFF
    count = 5 if case.kind == "uniform" else 3
    words = []
    draws = 0
    while len(words) < count:
        x, y, z, w = draws // 4, 0, attempt, 0
        k0, k1 = case.seed & mask, case.seed >> 32
        for _ in range(10):
            low = x * 0xD2511F53
            high = z * 0xCD9E8D57
            x, y = (high >> 32) ^ y ^ k0, high & mask
            z, w = (low >> 32) ^ w ^ k1, low & mask
            k0 = (k0 + 0x9E3779B9) & mask
            k1 = (k1 + 0xBB67AE85) & mask
        for word in (x, y, z, w):
            draws += 1
            if word:
                words.append(word)
                if len(words) == count:
                    break
            elif draws - len(words) >= 10:
                raise ValueError("too many zero Philox words")

    if attempt <= 64 or attempt % 4:
        for i in (0, 1, *range(3, count)):
            words[i] |= 1
        for shift, factor in [(8, 1), (16, 7)]:
            byte = (words[2] >> shift) & 255
            if (byte & 31) == 0:
                salt = (words[2] >> 24) * factor
                words[2] |= (1 + ((byte >> 5) + salt) % 31) << shift
    edges, _ = case.dimensions
    hash_shift = 0 if case.mode == "fastrange" else 33 - edges.bit_length()
    words[2] = (words[2] & 0x1F1F1F00) | hash_shift
    return words, draws


def validate(row, case, devices, code, shard=None):
    """Accept negative controls only with their exact status and complete work."""

    def number(key):
        return int(row[key], 0)

    winner = case.kind in ("uniform", "winner")
    prefix = case.kind == "prefix"
    fixed = case.kind == "cyclic"
    edges, vertices = case.dimensions
    attempts = number("Attempts")
    position = attempts
    if shard is not None:
        rank, width = shard
        position = 1 + rank + (attempts - 1) * width
        if winner and position != FIRST_WIN:
            raise ValueError("wrong global winning position")
    warp = number("WarpVertexCollisionFailures")
    cyclic = number("CyclicGraphFailures")
    highest = number("HighestDeletedEdgesCount")
    solve = number("SolveMicroseconds")
    verify = number("CuVerifyMicroseconds")
    seed_count = 5 if case.kind == "uniform" else 3
    seeds = [number(f"Seed{i}") for i in range(1, seed_count + 1)]
    if code != (130 if prefix else 0):
        raise ValueError(f"unexpected process exit {code}")
    if not 1 <= attempts <= case.limit:
        raise ValueError(f"invalid attempt count {attempts}")
    if min(warp, cyclic, highest) < 0 or highest >= case.size:
        raise ValueError("invalid rejection counts")
    if warp + cyclic != attempts - int(winner):
        raise ValueError("incomplete rejection accounting")
    if (prefix and solve != 0) or (not prefix and solve <= 0):
        raise ValueError(f"unexpected solve timer {solve}")
    offset = 0
    if winner:
        if verify <= 0 or number("VerifyMicroseconds") <= 0:
            raise ValueError("missing GPU verification")
        predicted, offset = winning_seeds(case, position)
        if seeds != predicted:
            raise ValueError("invalid winning seeds")
    elif verify or number("VerifyMicroseconds") or any(seeds):
        raise ValueError("unexpected winner in negative control")

    if not winner and row["TableCreateResult"] == "Unknown":
        raise ValueError(
            "unknown negative control status, build with "
            "PERFECTHASH_ENABLE_EMBEDDED_ERROR_STRINGS=ON"
        )
    status = PREFIX_LIMIT if prefix else NO_SOLUTION
    expected = {
        "Algorithm": "Chm02",
        "HashFunction": case.algorithm,
        "MaskFunction": "And",
        "RngName": "Philox43210",
        "RngFlags": 0,
        "RngStartSeed": case.seed,
        "RngStartSubsequence": 0,
        "RngStartOffset": 0,
        "RngWinningSeed": case.seed if winner else 0,
        "RngWinningSubsequence": position if winner else 0,
        "RngWinningOffset": 0,
        "RngWinningCurrentOffset": offset,
        "NumberOfKeys": case.size,
        "NumberOfEdges": edges,
        "NumberOfVertices": vertices,
        "MaximumConcurrency": len(devices),
        "FixedAttempts": case.limit if fixed else 0,
        "MinAttempts": 0,
        "MaxAttempts": 0,
        "FirstGraphWins": "N" if fixed else "Y",
        "NumberOfUserSeeds": 0,
        "NumberOfSeeds": seed_count,
        "SolutionFound": "Y" if winner else "N",
        "TableCreateResult": "S_OK" if winner else status,
        "SuccessfulAttempts": int(winner),
        "NumberOfSolutionsFound": int(winner),
        "AttemptThatFoundBestGraph": attempts if winner else 0,
        "FailedAttempts": attempts - int(winner),
        "VertexCollisionFailures": 0,
        "GpuAndCpuAddKeysSuccess": 0,
        "GpuAndCpuIsAcyclicSuccess": 0,
        "GpuAddKeysSuccessButCpuAddKeysFailures": 0,
        "GpuIsAcyclicButCpuIsCyclicFailures": 0,
        "LowMemory": "N",
        "OutOfMemory": "N",
        "OtherMemoryIssue": "N",
    }
    if fixed:
        expected.update(
            Attempts=case.limit,
            CyclicGraphFailures=case.limit,
            HighestDeletedEdgesCount={256: 1040728, 1024: 1040787, 4096: 1041420}[
                case.limit
            ],
        )
    elif case.kind != "uniform":
        expected["Attempts"] = case.limit
        if shard is None:
            expected.update(
                WarpVertexCollisionFailures=1863,
                CyclicGraphFailures=2408127,
                HighestDeletedEdgesCount=12284,
            )
        elif len(WARP_FAILURES) % width == 0:
            expected.update(
                WarpVertexCollisionFailures=sum(WARP_FAILURES[rank::width]),
                HighestDeletedEdgesCount=max(MOST_DELETED[rank::width]),
            )
        if winner:
            expected.update(Seed1=1826357255, Seed2=1890374585, Seed3=286396928)
    else:
        expected["KeysBitmapFlagsHasZero"] = "Y"
    for key, value in expected.items():
        actual = number(key) if isinstance(value, int) else row[key]
        if actual != value:
            raise ValueError(f"{key}: expected {value}, got {actual}")
    return {
        "attempts": attempts,
        "vertices": vertices,
        "winner": winner,
        "seeds": seeds,
        "warp": warp,
        "cyclic": cyclic,
        "highest": highest,
        "solve_us": solve,
        "verify_us": verify,
    }


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def libraries(exe):
    # Ninja Multi-Config puts the configuration under both bin/ and lib/.
    root = exe.parent.parent
    config = Path()
    if root.name == "bin" and exe.parent.name != "bin":
        root, config = root.parent, exe.parent.name
    for directory in ("lib", "lib64"):
        lib = root / directory / config
        paths = [lib / "libPerfectHash.so", lib / "libPerfectHashCuda.so"]
        if all(path.is_file() for path in paths):
            if any(c in str(lib) for c in ":;$"):
                raise ValueError(f"unsafe LD_LIBRARY_PATH component {lib}")
            return paths
    raise ValueError(f"missing PerfectHash libraries for {exe}")


def environment(lib):
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, [lib, env.get("LD_LIBRARY_PATH")])
    )
    return env


def checked_row(directory, args):
    row = read_row(directory)
    # The Linux compatibility layer currently concatenates argv without spaces.
    if row["KeysFullPath"] != args[1] or row["CommandLineW"] not in (
        "".join(args),
        " ".join(args),
    ):
        raise ValueError("unexpected input or command in result")
    return row


def run_trial(exe, lib, case, devices, keys, directory, timeout):
    directory.mkdir()
    args = command(exe, case, devices, keys, directory)
    write(directory / "argv.json", args)
    env = environment(lib)
    start = time.perf_counter_ns()
    try:
        proc = subprocess.run(
            args, cwd=directory, env=env, capture_output=True, timeout=timeout
        )
    except subprocess.TimeoutExpired as err:
        (directory / "stdout.log").write_bytes(err.stdout or b"")
        (directory / "stderr.log").write_bytes(err.stderr or b"")
        raise
    wall = (time.perf_counter_ns() - start) / 1000
    (directory / "stdout.log").write_bytes(proc.stdout)
    (directory / "stderr.log").write_bytes(proc.stderr)
    write(directory / "process.json", {"code": proc.returncode, "wall_us": wall})
    row = checked_row(directory, args)
    return dict(wall_us=wall, **validate(row, case, devices, proc.returncode))


def visible_uuids(devices):
    """Resolve CUDA ordinals after any inherited visibility mask or reordering."""
    if "MIG-" in os.getenv("CUDA_VISIBLE_DEVICES", ""):
        raise ValueError("--shard requires whole GPUs")
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError:
        driver = ctypes.CDLL("libcuda.so")

    def check(status):
        if status:
            raise RuntimeError(f"CUDA device discovery failed with status {status}")

    check(driver.cuInit(0))
    identities = {}
    for ordinal in devices:
        device = ctypes.c_int()
        data = ctypes.create_string_buffer(16)
        check(driver.cuDeviceGet(ctypes.byref(device), ordinal))
        check(driver.cuDeviceGetUuid(data, device))
        physical = data.raw
        if hasattr(driver, "cuDeviceGetUuid_v2"):
            check(driver.cuDeviceGetUuid_v2(data, device))
            if data.raw != physical:
                raise ValueError("--shard requires whole GPUs")
        identities[ordinal] = f"GPU-{uuid.UUID(bytes=physical)}"
    if len(set(identities.values())) != len(devices):
        raise ValueError("--shard requires distinct GPUs")
    return identities


def local_case(case, rank, width):
    # Rank r owns zero-based positions r, r + width, ... below the global cap.
    limit = (case.limit + width - 1 - rank) // width
    winner = case.kind == "winner" and rank == (FIRST_WIN - 1) % width
    return replace(case, kind="winner" if winner else "prefix", limit=limit)


def run_shards(exe, lib, case, devices, keys, directory, timeout, identities):
    directory.mkdir()
    width = len(devices)
    jobs = []
    for rank, ordinal in enumerate(devices):
        local = local_case(case, rank, width)
        folder = directory / f"rank-{rank:02}"
        folder.mkdir()
        args = command(exe, local, [0], keys, folder)
        args.append(f"--CuAttemptShard={rank},{width}")
        write(folder / "argv.json", args)
        jobs.append((local, folder, args, identities[ordinal]))

    # A signal during Popen must let us record the child before cleanup.
    cancelled = False

    def request_stop(signum, frame):
        nonlocal cancelled
        cancelled = True

    def check_stop():
        if cancelled:
            raise InterruptedError("sharded search interrupted by SIGTERM")

    # Launch every rank before waiting. Measure one cold search through the
    # last process exit, even when the owner of the winner finishes first.
    workers = []
    env = environment(lib)
    previous = signal.signal(signal.SIGTERM, request_stop)
    try:
        start = time.perf_counter_ns()
        for _, folder, args, gpu in jobs:
            check_stop()
            with (
                (folder / "stdout.log").open("wb") as stdout,
                (folder / "stderr.log").open("wb") as stderr,
            ):
                workers.append(
                    subprocess.Popen(
                        args,
                        cwd=folder,
                        env=dict(env, CUDA_VISIBLE_DEVICES=gpu),
                        stdout=stdout,
                        stderr=stderr,
                    )
                )
        deadline = start + timeout * 1_000_000_000
        while True:
            check_stop()
            expired = time.perf_counter_ns() >= deadline
            pending = False
            for rank, proc in enumerate(workers):
                local, folder, _, _ = jobs[rank]
                code = proc.poll()
                if code is None:
                    pending = True
                elif code != (130 if local.kind == "prefix" else 0):
                    raise ValueError(
                        f"rank {rank} exited {code}, see {folder}/stderr.log"
                    )
            if not pending:
                break
            if expired:
                raise TimeoutError("sharded search timed out")
            time.sleep(0.001)
        wall = (time.perf_counter_ns() - start) / 1000
    finally:
        try:
            for proc in workers:
                if proc.poll() is None:
                    proc.kill()
            for proc in workers:
                proc.wait()
        finally:
            signal.signal(signal.SIGTERM, previous)

        for rank, proc in enumerate(workers):
            local, folder, _, gpu = jobs[rank]
            write(
                folder / "process.json",
                {
                    "rank": rank,
                    "width": width,
                    "ordinal": devices[rank],
                    "uuid": gpu,
                    "pid": proc.pid,
                    "code": proc.returncode,
                    "limit": local.limit,
                },
            )

    check_stop()
    rows = []
    for rank, (local, folder, args, _) in enumerate(jobs):
        code = workers[rank].returncode
        row = checked_row(folder, args)
        rows.append(validate(row, local, [0], code, (rank, width)))

    attempts = sum(r["attempts"] for r in rows)
    warp = sum(r["warp"] for r in rows)
    cyclic = sum(r["cyclic"] for r in rows)
    highest = max(r["highest"] for r in rows)
    if (attempts, warp, cyclic, highest) != (case.limit, 1863, 2408127, 12284):
        raise ValueError("shards disagree with the reference search")
    winner = case.kind == "winner"
    owner = (FIRST_WIN - 1) % width
    return {
        "wall_us": wall,
        "attempts": attempts,
        "vertices": case.dimensions[1],
        "winner": winner,
        "seeds": rows[owner]["seeds"],
        "warp": warp,
        "cyclic": cyclic,
        "highest": highest,
    }


def decimals(value):
    parts = value.split(",")
    if not all(p.isascii() and p.isdecimal() for p in parts):
        raise argparse.ArgumentTypeError("expected comma-separated decimal integers")
    values = [int(p) for p in parts]
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("duplicate values")
    return values


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="fresh directory")
    p.add_argument("--exe", type=Path, help="path to bin/PerfectHashCreate")
    p.add_argument("--baseline-exe", type=Path, help="interleave another build")
    p.add_argument(
        "--prepare-only", action="store_true", help="write inputs to --output"
    )
    p.add_argument("--keys-dir", type=Path, help="read pre-generated .keys files")
    p.add_argument(
        "--devices", type=decimals, default=[0], help="visible CUDA ordinals"
    )
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--timeout", type=int, default=300, help="seconds per trial")
    p.add_argument(
        "--long-solve", action="store_true", help="only the first-winner boundary"
    )
    p.add_argument(
        "--shard",
        action="store_true",
        help="split --long-solve across GPUs with one process per device",
    )
    p.add_argument(
        "--sizes", type=decimals, help=f"uniform key counts: {list(UNIFORM)}"
    )
    p.add_argument("--modes", help="fastrange,bipartite (default fastrange)")
    p.add_argument("--seeds", type=decimals, help="decimal Philox starting seeds")
    p.add_argument(
        "--hard-attempts",
        type=int,
        choices=[0, 256, 1024, 4096],
        help="FastRange rejection control (default 1024, 0 disables)",
    )
    args = p.parse_args()
    if args.shard and (not args.long_solve or args.prepare_only):
        p.error("use --shard with --long-solve and an executable")
    if args.prepare_only:
        if args.keys_dir or args.exe or args.baseline_exe:
            p.error("use --prepare-only without executables or --keys-dir")
    elif not args.exe:
        p.error("provide --exe or --prepare-only")
    if min(args.timeout, args.repeats) < 1:
        p.error("repeats and timeout must be positive")
    if max(args.devices) > 2**31 - 1 or len(args.devices) > 32:
        p.error("use up to 32 valid ordinals")
    if args.long_solve:
        if any(
            x is not None
            for x in [args.sizes, args.modes, args.seeds, args.hard_attempts]
        ):
            p.error("--long-solve selects a separate fixed fixture")
        cases = [
            Case(kind, 12288, "fastrange", 12345, limit)
            for kind, limit in [("prefix", FIRST_WIN - 1), ("winner", FIRST_WIN)]
        ]
    else:
        sizes = args.sizes or [1000000, 10000000]
        seeds = args.seeds or [0, INTENDED_SEED]
        modes = (args.modes if args.modes is not None else "fastrange").split(",")
        if set(sizes) - UNIFORM.keys() or max(seeds) > (1 << 63) - 1:
            p.error("unsupported input size or seed")
        if set(modes) - MODES.keys() or len(modes) != len(set(modes)):
            p.error("use distinct modes from fastrange,bipartite")
        cases = [
            Case("uniform", n, mode, seed, 4096)
            for n in sizes
            for seed in seeds
            for mode in modes
        ]
        if args.hard_attempts != 0:
            cases.append(
                Case(
                    "cyclic",
                    MAX_ORDERED_KEYS,
                    "fastrange",
                    12345,
                    args.hard_attempts or 1024,
                )
            )
    return args, cases


def plan(cases, devices):
    # Above the ordered screening limit, multiple independent workers may
    # select different seeds. Keep those cells on the first device only.
    widths = [2**i for i in range(len(devices).bit_length())]
    if widths[-1] < len(devices):
        widths.append(len(devices))
    return [
        (case, devices[:width])
        for case in cases
        for width in widths
        if width == 1 or case.size <= MAX_ORDERED_KEYS
    ]


def check_environment():
    # Loader interposition can bind both builds to the same library.
    for flag in ("LD_PRELOAD", "LD_AUDIT", "LD_DEBUG"):
        if os.environ.get(flag):
            raise ValueError(f"unset {flag} before timing")
    # Linux debug logging and older batch verifiers test presence alone.
    for flag in ("PH_DEBUG_CUDA_CHM02", "PH_VERIFY_CUDA_BATCH"):
        if flag in os.environ:
            raise ValueError(f"unset {flag} before timing")
    for flag in (
        "PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK",
        "PH_FORCE_CUDA_HOST_WAVE_LOOP",
        "PH_FORCE_CUDA_TAIL_LAUNCH_PEEL",
    ):
        # PerfectHash checks just the first character of these switches.
        if os.environ.get(flag, "")[:1] not in ("", "0"):
            raise ValueError(f"disable {flag} before timing")
    if os.environ.get("CUDA_LAUNCH_BLOCKING", "") not in ("", "0"):
        raise ValueError("disable CUDA_LAUNCH_BLOCKING before timing")


def check_paths(keys, output, executables):
    # PerfectHashCreate quotes CommandLineW without escaping internal quotes.
    for path in (keys, output, *executables):
        if '"' in str(path):
            raise ValueError(f"unsupported double quote in command path: {path}")
    # PerfectHashCreate writes KeysFullPath as an unquoted field.
    if any(c in str(keys) for c in ",\r\n"):
        raise ValueError(f"unsupported CSV delimiter in keys path: {keys!s}")


def main():
    args, cases = parse_args()
    output = args.output.resolve()
    if args.prepare_only:
        output.mkdir(parents=True)
        write(output / "inputs.json", check_inputs(cases, output, prepare=True))
        return

    keys = args.keys_dir.resolve() if args.keys_dir else output / "keys"
    check_environment()
    builds = {"candidate": args.exe.resolve()}
    if args.baseline_exe:
        builds["baseline"] = args.baseline_exe.resolve()
    check_paths(keys, output, builds.values())
    files = [Path(__file__).resolve()]
    lib_dirs = {}
    for name, exe in builds.items():
        if not exe.is_file() or not os.access(exe, os.X_OK):
            raise ValueError(f"expected an executable: {exe}")
        libs = libraries(exe)
        lib_dirs[name] = str(libs[0].parent)
        files.extend([exe, *libs])
    hashes = {str(path): sha256(path) for path in files}
    output.mkdir(parents=True)
    if not args.keys_dir:
        keys.mkdir()
    inputs = check_inputs(cases, keys, prepare=not args.keys_dir)
    matrix = plan(cases, args.devices)
    launch = run_trial
    labels = {}
    timers = ("wall_us", "solve_us", "verify_us")
    if args.shard:
        identities = visible_uuids(args.devices)
        launch = partial(run_shards, identities=identities)
        labels["sharded"] = True
        timers = ("wall_us",)
    if len(args.devices) > 1 and any(c.size > MAX_ORDERED_KEYS for c in cases):
        print("Above 1,048,576 keys, only the first ordinal is used.", flush=True)
    total = len(matrix) * len(builds) * args.repeats
    write(
        output / "plan.json",
        {
            "argv": sys.argv,
            "host": platform.node(),
            "visible": os.getenv("CUDA_VISIBLE_DEVICES"),
            "module_loading": os.getenv("CUDA_MODULE_LOADING"),
            "inputs": inputs,
            "files": hashes,
            "builds": {k: str(v) for k, v in builds.items()},
            "planned": total,
            **({"shard_uuids": identities} if args.shard else {}),
            "repeats": args.repeats,
            "cases": [dict(**asdict(c), devices=d) for c, d in matrix],
        },
    )
    reference = {}
    groups = {}
    count = 0
    with (output / "trials.jsonl").open("w") as stream:
        for repeat in range(args.repeats):
            for case, devices in matrix:
                order = list(builds)
                if repeat % 2:
                    order.reverse()
                for build in order:
                    directory = output / f"trial-{count:05}"
                    meta = dict(
                        **asdict(case),
                        build=build,
                        devices=devices,
                        repeat=repeat,
                        directory=directory.name,
                        **labels,
                    )
                    print(f"[{count + 1}/{total}]", meta, flush=True)
                    try:
                        result = launch(
                            builds[build],
                            lib_dirs[build],
                            case,
                            devices,
                            keys,
                            directory,
                            args.timeout,
                        )
                        signature = {
                            k: v for k, v in result.items() if not k.endswith("_us")
                        }
                        if signature != reference.setdefault(case, signature):
                            raise ValueError(
                                "solve differs across trials, devices or builds"
                            )
                    except Exception as exc:
                        write(output / "failure.json", dict(**meta, error=str(exc)))
                        raise
                    stream.write(json.dumps(dict(**meta, **result)) + "\n")
                    stream.flush()
                    groups.setdefault((case, build, tuple(devices)), []).append(result)
                    count += 1
    check_inputs(cases, keys)
    if count != total or hashes != {str(path): sha256(path) for path in files}:
        raise RuntimeError("incomplete matrix or changed benchmark artifacts")
    summary = []
    for (case, build, devices), rows in groups.items():
        medians = {k: statistics.median(r[k] for r in rows) for k in timers}
        summary.append(
            dict(
                **asdict(case),
                build=build,
                devices=devices,
                samples=len(rows),
                attempts=rows[0]["attempts"],
                vertices=rows[0]["vertices"],
                medians=medians,
                **labels,
            )
        )
    write(output / "summary.json", summary)


if __name__ == "__main__":
    main()
