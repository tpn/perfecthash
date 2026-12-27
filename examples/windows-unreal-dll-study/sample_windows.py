#!/usr/bin/env python3
# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0
"""Sample one disposable x64 child. Use an isolated copy of the whole application.

PSS collects thread contexts only. The child can write files, so never run it
from a protected source tree. This samples wall time, including waiting threads.
"""

import argparse
import ctypes as ct
import json
import os
import subprocess
import sys
import sysconfig
import threading
import time
from bisect import bisect_right
from ctypes import byref, c_uint16, c_uint32, c_void_p, sizeof
from mmap import ACCESS_READ, mmap
from pathlib import Path

from extract_pe_workspace import Image, load_map


# Native x64 layout from processsnapshot.h. FILETIME has DWORD alignment.
class Thread(ct.Structure):
    _fields_ = [
        ("exit", c_uint32),
        ("teb", c_void_p),
        ("pid", c_uint32),
        ("tid", c_uint32),
        ("affinity", c_void_p),
        ("priority", c_uint32 * 2),
        ("argument", c_void_p),
        ("syscall", c_uint16),
        ("times", c_uint32 * 8),
        ("start", c_void_p),
        ("capture", c_uint32 * 2),
        ("flags", c_uint32),
        ("suspend", c_uint16),
        ("length", c_uint16),
        ("context", c_void_p),
    ]


class Module(ct.Structure):
    _fields_ = [
        ("length", c_uint32),
        ("metadata", c_uint32 * 4),
        ("base", c_void_p),
        ("size", c_uint32),
        ("handle", c_void_p),
        ("name", ct.c_wchar * 256),
        ("path", ct.c_wchar * 260),
    ]


def kernel():
    api = ct.WinDLL("kernel32", use_last_error=True)
    ptr, word = c_void_p, c_uint32
    api.CreateToolhelp32Snapshot.argtypes = [word, word]
    api.CreateToolhelp32Snapshot.restype = ptr
    api.Module32FirstW.argtypes = [ptr, ct.POINTER(Module)]
    api.Module32NextW.argtypes = api.Module32FirstW.argtypes
    api.CloseHandle.argtypes = [ptr]
    api.GetCurrentProcess.restype = ptr
    api.PssCaptureSnapshot.argtypes = [ptr, word, word, ct.POINTER(ptr)]
    api.PssWalkMarkerCreate.argtypes = [ptr, ct.POINTER(ptr)]
    api.PssWalkSnapshot.argtypes = [ptr, word, ptr, ct.POINTER(Thread), word]
    api.PssWalkMarkerFree.argtypes = [ptr]
    api.PssFreeSnapshot.argtypes = [ptr, ptr]
    return api


def check(code):
    if code:
        raise ct.WinError(code)


def snapshot(api, child):
    handle, marker = c_void_p(), c_void_p()
    # PSS_CAPTURE_THREADS | PSS_CAPTURE_THREAD_CONTEXT and AMD64 CONTEXT_CONTROL.
    check(api.PssCaptureSnapshot(int(child._handle), 0x180, 0x100001, byref(handle)))
    try:
        check(api.PssWalkMarkerCreate(None, byref(marker)))
        try:
            row = Thread()
            samples = []
            while True:
                code = api.PssWalkSnapshot(handle, 3, marker, byref(row), sizeof(row))
                if code == 259:  # ERROR_NO_MORE_ITEMS
                    return samples
                check(code)
                # Read CONTEXT.Rip before the walk marker is freed.
                if row.pid == child.pid and row.context and row.length >= 256:
                    rip = ct.c_uint64.from_address(row.context + 248).value
                    samples.append((row.tid, rip))
        finally:
            check(api.PssWalkMarkerFree(marker))
    finally:
        check(api.PssFreeSnapshot(api.GetCurrentProcess(), handle))


def modules(api, child, directory, prefix):
    handle = api.CreateToolhelp32Snapshot(8, child.pid)  # TH32CS_SNAPMODULE
    if handle == c_void_p(-1).value:
        raise ct.WinError(ct.get_last_error())
    found = {}
    try:
        module = Module(length=sizeof(Module))
        more = api.Module32FirstW(handle, byref(module))
        while more:
            name = module.name.casefold()
            if name.startswith(prefix) and name.endswith((".dll", ".exe")):
                path = Path(module.path)
                if path.parent == directory and path.name.casefold() == name:
                    found[module.base] = (module.size, path)
            more = api.Module32NextW(handle, byref(module))
        if ct.get_last_error() != 18:  # ERROR_NO_MORE_FILES
            raise ct.WinError(ct.get_last_error())
        return found
    finally:
        api.CloseHandle(handle)


def publish(known, current, bases):
    for base, info in current.items():
        if known.get(base) == info:
            continue
        size, path = info
        for start, (length, other) in known.items():
            if path == other or (base < start + length and start < base + size):
                raise ValueError("rebase or mapping reuse in static workspace")
        known[base] = info
        bases.write(f"{base} {path}\n")
    bases.flush()


def capture(api, child, args, bases, output, reference):
    known = {}
    previous = {}
    snapshots = observed = selected = dll_samples = streamed = retries = 0
    start = time.perf_counter_ns()
    while child.poll() is None:
        elapsed = time.perf_counter_ns() - start
        if elapsed >= args.seconds * 1e9:
            break
        rows = []
        completed = 0
        try:
            # Amortize the two surrounding module walks over a short burst.
            for index in range(args.burst if previous else 1):
                if index:
                    elapsed = time.perf_counter_ns() - start
                    if elapsed >= args.seconds * 1e9 or child.poll() is not None:
                        break
                frame = elapsed * 60 // 1_000_000_000
                rows.extend((frame, tid, rip) for tid, rip in snapshot(api, child))
                completed += 1
            if child.poll() is not None:
                break
            current = modules(
                api, child, args.command[0].parent, args.prefix.casefold()
            )
        except OSError as error:
            if child.poll() is not None:
                break
            if error.winerror in (24, 299):  # Loader list in flux at startup.
                previous = {}
                retries += 1
                continue
            # During teardown snapshot access may fail before the process
            # handle is signaled. Preserve genuine API failures.
            try:
                child.wait(timeout=0.1)
            except subprocess.TimeoutExpired:
                raise error from None
            break
        publish(known, current, bases)
        snapshots += completed
        observed += len(rows)
        # Accept only images seen on both sides of this snapshot. Assumes a
        # stable build without unload/reload between the two module walks.
        ordered = sorted(
            base for base in current if previous.get(base) == current[base]
        )
        previous = current
        for frame, tid, rip in rows:
            index = bisect_right(ordered, rip) - 1
            if index < 0:
                continue
            base = ordered[index]
            size, path = current[base]
            if rip - base >= size:
                continue
            output.write(f"{frame} {tid} {rip}\n")
            selected += 1
            dll_samples += path.suffix.casefold() == ".dll"
            if args.stream:
                target = (
                    base if reference is None else reference.get(path.name.casefold())
                )
                if target is not None:
                    print(frame, tid, target + (rip - base), flush=True)
                    streamed += 1
    return {
        "elapsed_ms": (time.perf_counter_ns() - start) / 1e6,
        "snapshots": snapshots,
        "burst": args.burst,
        "retries": retries,
        "thread_contexts": observed,
        "modules": len(known),
        "samples": selected,
        "dll_samples": dll_samples,
        "streamed": streamed,
    }


def supervise(api, child, args, bases, output, reference):
    # A synchronous stream write can block past the capture deadline.
    timed_out = False

    def stop():
        nonlocal timed_out
        if child.poll() is None:
            child.terminate()
            timed_out = True

    watchdog = threading.Timer(args.seconds, stop)
    try:
        watchdog.start()
        result = capture(api, child, args, bases, output, reference)
    finally:
        watchdog.cancel()
        if watchdog.ident is not None:
            watchdog.join()
        if not timed_out:
            stop()
        child.wait(timeout=5)
    result.update(seconds=args.seconds, exit_code=child.returncode, timed_out=timed_out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--prefix", required=True)
    parser.add_argument(
        "--burst",
        type=int,
        default=1,
        help="PSS snapshots between module walks (1 to 64)",
    )
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--reference-bases", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if sysconfig.get_platform() != "win-amd64":
        parser.error("requires Windows x64 Python")
    if not args.command or args.command.pop(0) != "--" or not args.command:
        parser.error("expected -- followed by a staged executable and arguments")
    if not 0 < args.seconds < threading.TIMEOUT_MAX:
        parser.error("expected a positive duration within the system timer range")
    if not 1 <= args.burst <= 64:
        parser.error("expected 1 to 64 snapshots per burst")
    if args.reference_bases and not args.stream:
        parser.error("--reference-bases requires --stream")
    reference = load_map(args.reference_bases)[0] if args.reference_bases else None
    args.command[0] = exe = Path(args.command[0]).resolve(strict=True)
    with exe.open("rb") as file, mmap(file.fileno(), 0, access=ACCESS_READ) as data:
        Image(data)  # Require AMD64 before interpreting an AMD64 context.
    api = kernel()
    root = args.output.resolve()
    root.mkdir(parents=True)
    with (
        (root / "child.log").open("wb") as log,
        (root / "bases.txt").open("w", encoding="utf-8") as bases,
        (root / "samples.txt").open("w", encoding="ascii") as output,
    ):
        child = subprocess.Popen(
            args.command,
            cwd=root,
            env={**os.environ, "TMP": str(root), "TEMP": str(root)},
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        result = supervise(api, child, args, bases, output, reference)
    summary = json.dumps(result)
    (root / "summary.json").write_text(summary + "\n", encoding="ascii")
    print(summary, file=sys.stderr)
    if not result["samples"] or (args.stream and not result["streamed"]):
        raise SystemExit("no matching thread samples")


if __name__ == "__main__":
    main()
