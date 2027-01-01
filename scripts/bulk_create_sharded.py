#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Run fixed-size Chm02 searches with one Linux BulkCreate process per GPU."""

import argparse
import ctypes
import fcntl
import os
import re
import signal
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Event

import benchmark_chm02 as chm02

BOUND_FD = "PH_BULK_BOUND_FD"
HEADER = struct.Struct("<8sII48x")
RECORD = struct.Struct("<256sQ56x")
GPU = re.compile(
    r"(?:0|[1-9][0-9]*|GPU-[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12})",
    re.ASCII | re.IGNORECASE,
)


def devices(value):
    """Interpret ordinals relative to any mask inherited from the scheduler."""

    def canonical(token):
        return "GPU-" + token[4:].lower() if token[:4].upper() == "GPU-" else token

    requested = [canonical(item) for item in value.split(",")]
    if not 1 <= len(requested) <= 8 or not all(map(GPU.fullmatch, requested)):
        raise ValueError("expected 1 to 8 comma-separated CUDA ordinals or GPU UUIDs")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return requested
    visible = [canonical(item) for item in mask.split(",")]
    if len(set(visible)) != len(visible):
        raise ValueError("duplicate entries in CUDA_VISIBLE_DEVICES")
    if not all(map(GPU.fullmatch, visible)):
        raise ValueError("expected whole GPUs in CUDA_VISIBLE_DEVICES")
    result = []
    for gpu in requested:
        if gpu.isdecimal() and int(gpu) < len(visible):
            gpu = visible[int(gpu)]
        elif gpu.isdecimal() or gpu not in visible:
            raise ValueError(f"GPU {gpu} is outside CUDA_VISIBLE_DEVICES")
        result.append(gpu)
    return result


def inputs(directory):
    files = {}
    for path in sorted(directory.glob("*.keys")):
        if len(path.name) > 255 or not re.fullmatch(
            r"[A-Za-z_][A-Za-z_0-9.-]*\.keys", path.name
        ):
            raise ValueError(f"unsupported keys filename: {path.name}")
        info = path.stat()
        if not path.is_file() or info.st_size == 0 or info.st_size % 4:
            raise ValueError(f"expected a nonempty file of 32-bit keys: {path}")
        files[path.name] = (info.st_size // 4, info.st_ino, info.st_mtime_ns)
    if not files:
        raise ValueError(f"no .keys files in {directory}")
    return files


def create_memfd():
    # Some Linux Python distributions are built against older system headers
    # and omit the memfd functions and constants. Use the Linux UAPI values.
    if hasattr(os, "memfd_create"):
        return os.memfd_create(
            "PerfectHashBulkCreate", os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC
        )
    try:
        create = ctypes.CDLL(None, use_errno=True).memfd_create
    except AttributeError as error:
        raise RuntimeError("shared cancellation requires memfd_create") from error
    create.argtypes = (ctypes.c_char_p, ctypes.c_uint)
    fd = create(b"PerfectHashBulkCreate", 0x02 | 0x01)  # ALLOW_SEALING | CLOEXEC
    if fd < 0:
        raise OSError(ctypes.get_errno(), "memfd_create failed")
    return fd


@contextmanager
def shared_bounds(names, width, cancel):
    if not cancel:
        yield None
        return
    fd = create_memfd()
    with os.fdopen(fd, "w+b") as shared:
        if fd < 3:
            raise ValueError("expected open standard streams")
        shared.write(HEADER.pack(b"PHBOUND1", width, len(names)))
        for name in names:
            shared.write(RECORD.pack(name.encode("ascii"), 0))
        shared.flush()
        seals = getattr(fcntl, "F_SEAL_SHRINK", 2) | getattr(fcntl, "F_SEAL_GROW", 4)
        fcntl.fcntl(fd, getattr(fcntl, "F_ADD_SEALS", 1033), seals)
        yield fd


def stop_bounds(folder, files, cancel, check=None):
    bounds = {}
    with (folder / "stderr.log").open("rb") as log:
        for line in log:
            if check is not None:
                check()
            if not line.startswith(b"PHBOUND1"):
                continue
            match = re.fullmatch(rb"PHBOUND1 (\S+) ([0-9]+)\n", line)
            if not match or not cancel:
                raise ValueError("unexpected PHBOUND1 record")
            name = match[1].decode("ascii")
            if name in bounds or name not in files:
                raise ValueError(f"duplicate or unexpected bound record for {name}")
            bounds[name] = int(match[2])
    if cancel and bounds.keys() != files.keys():
        raise ValueError("missing PHBOUND1 records, use a build with shared bounds")
    return bounds


def command(args, rank, folder, limit):
    # Preserve scheduler masks verbatim. CUDA can stop enumerating at an
    # invalid token, so extracting one later token could widen visibility.
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    ordinal = mask.lower().split(",").index(args.gpus[rank].lower()) if mask else 0
    return [
        str(args.exe),
        str(args.keys),
        str(folder),
        "Chm02",
        "Mulshrolate2RX",
        "And",
        "1",
        "--CuConcurrency=1",
        f"--CuDevices={ordinal}",
        "--NoFileIo",
        f"--JsonOutput={folder / 'results.jsonl'}",
        "--SkipTestAfterCreate",
        "--UseFastRange",
        f"--MaxSolveAttempts={limit}",
        "--Rng=Philox43210",
        f"--RngSeed={args.seed}",
        f"--CuRngSeed={args.seed}",
        "--SkipMemoryCoverageInFirstGraphWinsMode",
        f"--CuAttemptShard={rank},{len(args.gpus)}",
    ]


def check_row(row, case, rank, width, stop):
    count = chm02.integer(row, "attempts")
    if not 0 <= count <= case.limit:
        raise ValueError(f"invalid local attempt count {count}")
    next_position = 1 + rank + count * width
    winner = chm02.integer(row, "rng_winning_subsequence")
    if winner:
        if stop or not count or winner != next_position - width:
            raise ValueError("winner does not match the final local attempt")
        seeds, offset = chm02.winning_seeds(case, winner)
        status, code = "S_OK", 0
    else:
        seeds, offset = [], 0
        if stop:
            if stop >= next_position or count == case.limit:
                raise ValueError("unsafe or redundant cancellation")
            status, code = chm02.NO_SOLUTION, 129
        else:
            if count != case.limit:
                raise ValueError("short search without a winning bound")
            status, code = chm02.PREFIX_LIMIT, 130

    won = int(bool(winner))
    failures = [
        chm02.integer(row, k)
        for k in (
            "vertex_collision_failures",
            "warp_vertex_collision_failures",
            "cyclic_graph_failures",
        )
    ]
    if min(failures) < 0 or sum(failures) != count - won:
        raise ValueError("incomplete rejection counts")
    for key in ("verify_microseconds", "cu_verify_microseconds"):
        timer = chm02.integer(row, key)
        if timer < 0 or bool(timer) != bool(winner):
            raise ValueError(f"unexpected {key}")
    expected = {
        "algorithm": "Chm02",
        "hash_function": case.algorithm,
        "mask_function": "And",
        "maximum_concurrency": 1,
        "rng_name": "Philox43210",
        "rng_flags": 0,
        "rng_start_seed": case.seed,
        "rng_start_subsequence": 0,
        "rng_start_offset": 0,
        "rng_winning_seed": case.seed * won,
        "rng_winning_offset": 0,
        "rng_winning_current_offset": offset,
        "number_of_seeds": 3,
        "number_of_user_seeds": 0,
        "user_seeds": [],
        "seeds": seeds,
        "number_of_keys": case.size,
        "number_of_edges": case.dimensions[0],
        "number_of_vertices": case.dimensions[1],
        "first_graph_wins": True,
        "table_create_result": status,
        "solution_found": bool(won),
        "number_of_solutions_found": won,
        "failed_attempts": count - won,
        "attempt_that_found_best_graph": count * won,
        "gpu_add_keys_success_but_cpu_add_keys_failures": 0,
        "gpu_is_acyclic_but_cpu_is_cyclic_failures": 0,
        "low_memory": False,
        "out_of_memory": False,
        "other_memory_issue": False,
    }
    chm02.read_seeds(row)
    chm02.check_fields(row, expected)
    return code, {
        "attempts": count,
        "winner": winner or None,
        "seeds": seeds if won else None,
        "stop_bound": stop or None,
    }


def check_rank(args, files, rank, limit, argv, code, check=None):
    folder = Path(argv[2])
    bounds = stop_bounds(folder, files, args.cancel, check)
    results = {}
    first_status = 0
    with (folder / "results.jsonl").open(encoding="utf-8") as stream:
        for row in chm02.read_results(stream, "bulk_create"):
            if check is not None:
                check()
            path = Path(row["keys_full_path"])
            name = path.name
            if name not in files or path != args.keys / name or name in results:
                raise ValueError(f"unexpected or duplicate input {path}")
            if row["command_line"] not in ("".join(argv), " ".join(argv)):
                raise ValueError(f"{name} wrong command in JSONL")
            case = chm02.Case("bulk", files[name][0], "fastrange", args.seed, limit)
            try:
                status, results[name] = check_row(
                    row, case, rank, len(args.gpus), bounds.get(name, 0)
                )
            except (KeyError, ValueError) as error:
                raise ValueError(f"{name}: {error}") from error
            # BulkCreate returns the first informational status in traversal order.
            first_status = first_status or status
    if results.keys() != files.keys():
        raise ValueError(
            f"missing JSONL inputs: {sorted(files.keys() - results.keys())}"
        )
    if code != first_status:
        raise ValueError(f"expected exit {first_status}, got {code}")
    return results


@contextmanager
def defer_interrupts():
    """Keep cleanup active from the first temporary link to the last check."""
    interrupted = False

    def stop(signum, frame):
        # Defer interruption across Popen until the child is tracked.
        nonlocal interrupted
        interrupted = True

    def check_interrupted():
        if interrupted:
            raise InterruptedError("search interrupted")

    signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT)
    # Preserve ignored signals inherited from nohup and background shells.
    handlers = {
        s: signal.signal(s, stop)
        for s in signals
        if signal.getsignal(s) != signal.SIG_IGN
    }
    try:
        yield check_interrupted
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    check_interrupted()


def run_workers(args, files, env, fd, check_interrupted):
    width = len(args.gpus)
    jobs = []
    for rank, gpu in enumerate(args.gpus):
        folder = args.output / str(rank)
        folder.mkdir()
        limit = (args.attempts + width - 1 - rank) // width
        argv = command(args, rank, folder, limit)
        jobs.append((folder, gpu, limit, argv))
        chm02.write(folder / "argv.json", argv)

    workers = []
    stopping = Event()

    def check_validation():
        check_interrupted()
        if stopping.is_set():
            raise InterruptedError("worker group stopped")

    def validate(rank):
        check_validation()
        _, _, limit, argv = jobs[rank]
        try:
            return check_rank(
                args,
                files,
                rank,
                limit,
                argv,
                workers[rank].returncode,
                check_validation,
            )
        except (ValueError, KeyError) as error:
            raise ValueError(f"rank {rank}: {error}") from error

    def check_stop():
        check_interrupted()
        if args.timeout and time.monotonic() >= deadline:
            raise TimeoutError(f"workers exceeded {args.timeout} seconds")

    env.pop(BOUND_FD, None)
    if fd is not None:
        env[BOUND_FD] = str(fd)
    checks = {}
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        deadline = time.monotonic() + args.timeout
        for folder, gpu, _, argv in jobs:
            check_stop()
            with (
                (folder / "stdout.log").open("wb") as stdout,
                (folder / "stderr.log").open("wb") as stderr,
            ):
                workers.append(
                    subprocess.Popen(
                        argv,
                        cwd=folder,
                        env={"CUDA_VISIBLE_DEVICES": gpu, **env},
                        pass_fds=() if fd is None else (fd,),
                        stdout=stdout,
                        stderr=stderr,
                    )
                )
        # Validate early exits while the main thread watches the remaining
        # workers. No parser thread starts if everyone finishes together.
        while True:
            pending = False
            finished = []
            for rank, proc in enumerate(workers):
                if rank in checks:
                    if checks[rank].done():
                        checks[rank].result()  # Raise a validation failure promptly.
                    continue
                code = proc.poll()
                if code is None:
                    pending = True
                elif code in (0, 129, 130):
                    finished.append(rank)
                else:
                    # A terminal signal can reach the workers and parent together.
                    check_interrupted()
                    folder = jobs[rank][0]
                    raise ValueError(
                        f"rank {rank} exited {code}, see {folder}/stderr.log"
                    )
            check_stop()
            if not pending:
                break
            for rank in finished:
                checks[rank] = pool.submit(validate, rank)
            time.sleep(0.005)
        return [
            checks[r].result() if r in checks else validate(r) for r in range(width)
        ]
    finally:
        # Stop parsing between records, then reap workers before joining.
        stopping.set()
        for proc in workers:
            if proc.poll() is None:
                proc.kill()
        for proc in workers:
            proc.wait()
        pool.shutdown(cancel_futures=True)


def combine(files, ranks, fd):
    tables = {}
    for slot, name in enumerate(files):
        shards = [rank[name] for rank in ranks]
        hits = {r["winner"]: i for i, r in enumerate(shards) if r["winner"]}
        first = min(hits, default=None)
        owner = hits.get(first)
        for i, row in enumerate(shards):
            if row["stop_bound"] and row["stop_bound"] not in hits:
                raise ValueError(f"{name}: rank {i} stopped at an unverified bound")
            if first and 1 + i + len(ranks) * row["attempts"] <= first:
                raise ValueError(f"{name}: gap before first winner")
        if fd is not None:
            offset = HEADER.size + slot * RECORD.size
            record = os.pread(fd, RECORD.size, offset)
            if record != RECORD.pack(name.encode("ascii"), first or 0):
                raise ValueError(f"{name}: shared minimum disagrees with JSONL")
        tables[name] = {
            "winner": first,
            "rank": owner,
            "seeds": shards[owner]["seeds"] if first else None,
            "attempts": sum(r["attempts"] for r in shards),
            "shards": shards,
        }
    return tables


@contextmanager
def group_inputs(directories, output):
    """Keep one worker per GPU across all directories in this invocation."""
    for directory in directories:
        if directory in output.parents:
            child = output.relative_to(directory).parts[0]
            if child.endswith(".keys"):
                raise ValueError("output would add a .keys entry to an input directory")
    snapshots = [inputs(directory) for directory in directories]
    output.mkdir(parents=True)
    if len(directories) == 1:
        yield directories[0], snapshots[0], {}
    else:
        # A native BulkCreate consumes one directory. Short, unique aliases
        # prevent same-basename inputs from sharing a cancellation bound.
        with tempfile.TemporaryDirectory(prefix="Bulk", dir=output) as tmp:
            keys = Path(tmp)
            sources = {}
            for group, (directory, files) in enumerate(
                zip(directories, snapshots, strict=True)
            ):
                for index, name in enumerate(files):
                    alias = f"Group{group}File{index}.keys"
                    (keys / alias).symlink_to(directory / name)
                    sources[alias] = f"{group}/{name}"
            chm02.write(output / "inputs.json", sources)
            files = inputs(keys)
            if files.keys() != sources.keys():
                raise ValueError("incomplete input directory")
            yield keys, files, sources
            if files != inputs(keys):
                raise ValueError("input links changed during the search")
    if snapshots != [inputs(directory) for directory in directories]:
        raise ValueError("input files changed during the search")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exe", type=Path, required=True, help="path to PerfectHashBulkCreate"
    )
    parser.add_argument(
        "--lib-dir", type=Path, help="directory containing both PerfectHash libraries"
    )
    parser.add_argument(
        "--gpus", required=True, help="comma-separated CUDA ordinals or GPU UUIDs"
    )
    parser.add_argument("--seed", type=int, default=12345, help="decimal Philox seed")
    parser.add_argument(
        "--attempts", type=int, default=1_000_000, help="global cap per input"
    )
    parser.add_argument(
        "--no-cancel",
        action="store_false",
        dest="cancel",
        help="run each shard to its own winner or local cap",
    )
    parser.add_argument(
        "--timeout", type=int, default=0, help="group timeout in seconds (0 disables)"
    )
    parser.add_argument(
        "directories", type=Path, nargs="+", help="directories of sorted .keys files"
    )
    parser.add_argument("output", type=Path, help="new output directory")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Linux is required")
    args.gpus = devices(args.gpus)
    if len(set(args.gpus)) < len(args.gpus):
        print("warning: multiple ranks share one GPU", file=sys.stderr)
    elif len({gpu.isdecimal() for gpu in args.gpus}) > 1:
        print("warning: ordinals and UUIDs can name the same GPU", file=sys.stderr)
    if not len(args.gpus) <= args.attempts < 1 << 32:
        parser.error("--attempts must be at least the GPU count and at most 4294967295")
    if not 0 <= args.seed < 1 << 64 or args.timeout < 0:
        parser.error("expected an unsigned 64-bit seed and a nonnegative timeout")
    args.exe = args.exe.resolve()
    args.output = args.output.resolve()
    directories = [p.resolve() for p in args.directories]
    if not args.exe.is_file() or not os.access(args.exe, os.X_OK):
        raise ValueError(f"expected an executable: {args.exe}")
    if args.lib_dir is None:
        lib = chm02.libraries(args.exe)[0].parent
    else:
        lib = args.lib_dir.resolve()
        if any(c in str(lib) for c in ":;$"):
            parser.error(f"unsafe LD_LIBRARY_PATH component {lib}")
        for name in ("libPerfectHash.so", "libPerfectHashCuda.so"):
            if not (lib / name).is_file():
                parser.error(f"missing library: {lib / name}")
    env = chm02.environment(str(lib))
    chm02.check_output(args.output)
    with (
        defer_interrupts() as check_interrupted,
        group_inputs(directories, args.output) as (keys, files, sources),
        shared_bounds(files, len(args.gpus), args.cancel) as fd,
    ):
        args.keys = keys
        ranks = run_workers(args, files, env, fd, check_interrupted)
        tables = combine(files, ranks, fd)
    if sources:
        tables = {label: tables[alias] for alias, label in sources.items()}
    chm02.write(
        args.output / "summary.json",
        {
            "gpus": args.gpus,
            "seed": args.seed,
            "limit": args.attempts,
            "cancel": args.cancel,
            "directories": [str(p) for p in directories],
            "tables": tables,
        },
    )
    print("Input\tWinner\tRank\tSeed1\tSeed2\tSeed3\tAttempts")
    for name, row in tables.items():
        winner = row["winner"] or "exhausted"
        rank = "-" if row["rank"] is None else row["rank"]
        print(
            name, winner, rank, *(row["seeds"] or ["-"] * 3), row["attempts"], sep="\t"
        )


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, KeyError, ValueError) as error:
        sys.exit(f"BulkCreate failed: {error}")
