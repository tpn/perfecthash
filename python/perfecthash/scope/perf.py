# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Timestamped Linux perf rings for asynchronous symbol discovery.

The native live session requires a complete VA index before enabling sampling.
Here the rings start first. Keep kernel timestamps so even windows recorded
while symbols are loading can be retired at their original times.
"""

from __future__ import annotations

import ctypes as ct
import errno
import mmap
import os
import struct
import sys
import time
from collections.abc import Iterator
from pathlib import Path

from .._telemetry import LBR_SAMPLED, PMU_IP_SAMPLED
from .symbols import Mapping

# Linux UAPI perf_event_attr through clockid, PERF_ATTR_SIZE_VER3.
_ATTR = struct.Struct("=IIQQQQQ24xQ12xi")
_HEADER = struct.Struct("=IHH")
_SAMPLE = struct.Struct("=QQ")
_BRANCH = struct.Struct("=QQQ")
_U64 = struct.Struct("=Q")
_HEAD = 1024
_TAIL = 1032
_IP_TIME = 1 | (1 << 2)
_BRANCH_STACK = 1 << 11
_EXCLUDE_KERNEL_HV = (1 << 5) | (1 << 6)
_USE_CLOCKID = 1 << 25
_BRANCH_USER = 1
_FILTERS = {"lbr": _BRANCH_USER | 16, "lbr-any": _BRANCH_USER | 8, "pmu": 0}
_CAPACITY = 64 * mmap.PAGESIZE


def process_fd(pid: int) -> int:
    # Some Python distributions omit os.pidfd_open even on modern kernels.
    # Both Linux architectures supported below use syscall number 434.
    fd = ct.CDLL(None, use_errno=True).syscall(434, pid, 0)
    if fd < 0:
        error = ct.get_errno()
        raise OSError(error, f"pidfd_open: {os.strerror(error)}")
    return int(fd)


def _open(
    tid: int, source: str, *, disabled: bool = False, on_exec: bool = False
) -> mmap.mmap:
    if sys.platform != "linux":
        raise NotImplementedError("perf capture requires Linux")
    number = {"x86_64": 298, "aarch64": 241}.get(os.uname().machine)
    if number is None:
        raise NotImplementedError("perf capture requires Linux x86-64 or arm64")
    branch = _FILTERS[source]
    flags = _EXCLUDE_KERNEL_HV | _USE_CLOCKID | int(disabled)
    if on_exec:
        flags |= 1 | (1 << 8) | (1 << 12)  # disabled, mmap, enable_on_exec
    attr = _ATTR.pack(
        0,
        _ATTR.size,
        0,
        1_000_000,  # PERF_TYPE_HARDWARE, CPU cycles
        _IP_TIME | (_BRANCH_STACK if branch else 0),
        0,
        flags,
        branch,
        time.CLOCK_MONOTONIC,
    )
    libc = ct.CDLL(None, use_errno=True)
    fd = libc.syscall(number, attr, tid, -1, -1, 8)  # PERF_FLAG_FD_CLOEXEC
    if fd < 0:
        error = ct.get_errno()
        raise OSError(error, f"perf_event_open ({source}): {os.strerror(error)}")
    try:
        return mmap.mmap(fd, mmap.PAGESIZE + _CAPACITY)
    finally:
        os.close(fd)


def prepare(mode: str) -> tuple[str, mmap.mmap]:
    """Negotiate supported filters before launching the workload.

    Hold a disabled event on the caller while opening the target. Some PMUs
    have a substantial one-time reservation cost when going from idle to active.
    """
    sources = {
        "auto": ("lbr", "lbr-any", "pmu"),
        "lbr": ("lbr", "lbr-any"),
        "pmu": ("pmu",),
    }[mode]
    for source in sources[:-1]:
        try:
            return source, _open(0, source, disabled=True)
        except OSError:
            continue
    return sources[-1], _open(0, sources[-1], disabled=True)


class Perf:
    """One consumer, one per-thread ring. Follow new threads at each poll."""

    def __init__(self, pid: int, source: str, *, on_exec: bool = False) -> None:
        atomic = ct.CDLL("libatomic.so.1")
        self._load = getattr(atomic, "__atomic_load_8")
        self._load.restype = ct.c_uint64
        self._load.argtypes = [ct.c_void_p, ct.c_int]
        self._store = getattr(atomic, "__atomic_store_8")
        self._store.restype = None
        self._store.argtypes = [ct.c_void_p, ct.c_uint64, ct.c_int]
        self._tasks = Path(f"/proc/{pid}/task")
        self.lost = 0
        self.source = source
        self.start_ns = time.monotonic_ns()
        self._rings = {pid: _open(pid, source, on_exec=on_exec)}
        self._startup: list[Mapping] | None = [] if on_exec else None
        self.flags = PMU_IP_SAMPLED if source == "pmu" else LBR_SAMPLED

    def images(self) -> tuple[Mapping, ...]:
        images = tuple(self._startup or ())
        self._startup = None
        return images

    def close(self) -> None:
        for ring in self._rings.values():
            ring.close()
        self._rings.clear()

    def _read(self, ring: mmap.mmap) -> bytes:
        # Publish tail only after copying the entire wrapped region. Kernel
        # pairs these acquire/release operations with barriers on its side.
        addr = ct.addressof(ct.c_char.from_buffer(ring))
        head = self._load(addr + _HEAD, 2)
        (tail,) = _U64.unpack_from(ring, _TAIL)
        size = head - tail
        if not size:
            return b""
        if not 0 < size <= _CAPACITY:
            raise ValueError("invalid perf ring cursors")
        start = mmap.PAGESIZE + tail % _CAPACITY
        data = ring[start : start + size]
        if len(data) < size:
            data += ring[mmap.PAGESIZE : mmap.PAGESIZE + size - len(data)]
        self._store(addr + _TAIL, head, 3)
        return data

    def decode(self, data: bytes) -> Iterator[tuple[int, tuple[int, ...]]]:
        offset = 0
        while offset < len(data):
            if len(data) - offset < _HEADER.size:
                raise ValueError("truncated perf record")
            kind, _, size = _HEADER.unpack_from(data, offset)
            end = offset + size
            if size < _HEADER.size or end > len(data):
                raise ValueError("invalid perf record size")
            body = data[offset + _HEADER.size : end]
            if kind == 1 and self._startup is not None:  # PERF_RECORD_MMAP
                name = body[32:].split(b"\0", 1)[0]
                if name.startswith(b"/"):
                    start, _, file_offset = struct.unpack_from("=QQQ", body, 8)
                    self._startup.append(
                        Mapping(Path(os.fsdecode(name)), start, file_offset)
                    )
            elif kind == 9:  # PERF_RECORD_SAMPLE
                ip, stamp = _SAMPLE.unpack_from(body)
                if self.source == "pmu":
                    yield stamp, (ip,)
                else:
                    (count,) = _U64.unpack_from(body, 16)
                    if len(body) != 24 + count * _BRANCH.size:
                        raise ValueError("invalid perf branch stack")
                    yield stamp, tuple(
                        to for _, to, _ in _BRANCH.iter_unpack(body[24:])
                    )
            elif kind == 2:  # PERF_RECORD_LOST
                self.lost += _U64.unpack_from(body, 8)[0]
            elif kind == 13:  # PERF_RECORD_LOST_SAMPLES
                self.lost += _U64.unpack_from(body)[0]
            offset = end

    def poll(self, *, exited: bool = False) -> Iterator[tuple[int, tuple[int, ...]]]:
        try:
            tids = set() if exited else {int(name) for name in os.listdir(self._tasks)}
        except FileNotFoundError:
            tids = set()
        for tid in tids - self._rings.keys():
            try:
                self._rings[tid] = _open(tid, self.source)
            except OSError as exc:
                if exc.errno != errno.ESRCH:
                    raise
        for tid, ring in tuple(self._rings.items()):
            yield from self.decode(self._read(ring))
            if tid not in tids:
                del self._rings[tid]
                ring.close()
