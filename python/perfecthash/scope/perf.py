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
import heapq
import mmap
import os
import struct
import sys
import time
from bisect import bisect_right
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
_MMAP_WITH_TIME = (1 << 8) | (1 << 18)  # mmap, sample_id_all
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
    flags = _EXCLUDE_KERNEL_HV | _USE_CLOCKID | _MMAP_WITH_TIME | int(disabled)
    if on_exec:
        flags |= 1 | (1 << 12)  # disabled, enable_on_exec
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


def _fresh(current: bytes, previous: bytes) -> bytes:
    """Estimate overlap in successive newest-first branch stacks.

    The hardware index can be constant, even across full wraps. Match
    whole (from, to, flags) records. A shrinking prefix is aging history.
    Otherwise require at least two matches and a unique leading edge.
    Keep ambiguous periodic stacks so a busy loop stays visible.
    """
    if not previous or not current:
        return current
    if len(current) < len(previous) and previous.startswith(current):
        return b""
    edge = previous[: _BRANCH.size]
    offset = current.find(edge)
    if (
        offset < 0
        or offset % _BRANCH.size
        or len(current) - offset < 2 * _BRANCH.size
        or edge in current[offset + _BRANCH.size :]
        or edge in previous[_BRANCH.size :]
        or not previous.startswith(current[offset:])
    ):
        return current
    return current[:offset]


class Perf:
    """One consumer, one per-thread ring. Follow new threads at each poll."""

    def __init__(self, pid: int, source: str, *, on_exec: bool = False) -> None:
        try:
            atomic = ct.CDLL("libatomic.so.1")
        except OSError as exc:
            raise OSError("install libatomic.so.1 for Linux perf capture") from exc
        self._load = getattr(atomic, "__atomic_load_8")
        self._load.restype = ct.c_uint64
        self._load.argtypes = [ct.c_void_p, ct.c_int]
        self._store = getattr(atomic, "__atomic_store_8")
        self._store.restype = None
        self._store.argtypes = [ct.c_void_p, ct.c_uint64, ct.c_int]
        self._tasks = Path(f"/proc/{pid}/task")
        self.lost = 0
        self.overlap = 0
        self._history: dict[int, bytes] = {}
        self._skipped: set[int] = set()
        self._excluded: tuple[int, ...] = ()
        self._changes: list[tuple[int, int, int]] = []
        self._pending: list[tuple[int, tuple[int, ...]]] = []
        self.last_mapping_ns = 0
        self.source = source
        self.start_ns = time.monotonic_ns()
        self._rings = {pid: _open(pid, source, on_exec=on_exec)}
        self._startup: list[tuple[Mapping, int]] | None = [] if on_exec else None
        self.flags = PMU_IP_SAMPLED if source == "pmu" else LBR_SAMPLED

    def ready(self, now: int) -> bool:
        # Wait for exec and a quiet loader, with a bound for plugin-heavy apps.
        return bool(self._startup) and (
            now - self.last_mapping_ns >= 10_000_000
            or now - self.start_ns >= 100_000_000
        )

    def _exclude(self, start: int, end: int) -> None:
        # A v1 stream has one immutable function table. A new mapping may
        # reuse a previous address, so discard PCs in changed ranges. Store
        # the union as alternating inclusive starts and exclusive ends.
        bounds = self._excluded
        if not bounds:
            print(
                "Executable mappings changed. Later mappings are excluded.",
                file=sys.stderr,
            )
        i, j = bisect_right(bounds, start), bisect_right(bounds, end)
        self._excluded = (
            bounds[:i]
            + (() if i % 2 else (start,))
            + (() if j % 2 else (end,))
            + bounds[j:]
        )

    def images(self) -> tuple[Mapping, ...]:
        # The startup queue can contain samples from both sides of a
        # replacement. Omit ambiguous images from the index altogether.
        images = self._startup or []
        self._startup = None
        ambiguous: set[Path] = set()
        for i, (image, end) in enumerate(images):
            for other, stop in images[:i]:
                if image.start < stop and other.start < end and image != other:
                    ambiguous.update((image.path, other.path))
        if ambiguous:
            print("Overlapping startup images excluded.", file=sys.stderr)
        return tuple(m for m, _ in images if m.path.root and m.path not in ambiguous)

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

    def decode(
        self, data: bytes, tid: int = 0
    ) -> Iterator[tuple[int, tuple[int, ...]]]:
        offset = 0
        while offset < len(data):
            if len(data) - offset < _HEADER.size:
                raise ValueError("truncated perf record")
            kind, _, size = _HEADER.unpack_from(data, offset)
            end = offset + size
            if size < _HEADER.size or end > len(data):
                raise ValueError("invalid perf record size")
            body = data[offset + _HEADER.size : end]
            if kind == 1:  # PERF_RECORD_MMAP
                name = body[32:-8].split(b"\0", 1)[0]
                start, length, file_offset = struct.unpack_from("=QQQ", body, 8)
                (stamp,) = _U64.unpack_from(body, len(body) - 8)
                if self._startup is None:
                    heapq.heappush(self._changes, (stamp, start, start + length))
                else:
                    self.last_mapping_ns = max(self.last_mapping_ns, stamp)
                    mapping = Mapping(Path(os.fsdecode(name)), start, file_offset)
                    self._startup.append((mapping, start + length))
            elif kind == 9:  # PERF_RECORD_SAMPLE
                ip, stamp = _SAMPLE.unpack_from(body)
                if self.source == "pmu":
                    yield stamp, (ip,)
                else:
                    (count,) = _U64.unpack_from(body, 16)
                    if len(body) != 24 + count * _BRANCH.size:
                        raise ValueError("invalid perf branch stack")
                    stack = body[24:]
                    fresh = _fresh(stack, self._history.get(tid, b""))
                    self._history[tid] = stack
                    self.overlap += (len(stack) - len(fresh)) // _BRANCH.size
                    yield stamp, tuple(to for _, to, _ in _BRANCH.iter_unpack(fresh))
            elif kind == 2:  # PERF_RECORD_LOST
                self._history.pop(tid, None)
                self.lost += _U64.unpack_from(body, 8)[0]
            elif kind == 13:  # PERF_RECORD_LOST_SAMPLES
                self._history.pop(tid, None)
                self.lost += _U64.unpack_from(body)[0]
            offset = end

    def poll(self, *, exited: bool = False) -> Iterator[tuple[int, tuple[int, ...]]]:
        try:
            tids = set() if exited else {int(name) for name in os.listdir(self._tasks)}
        except FileNotFoundError:
            tids = set()
        # Stop at a common timestamp. A sample arriving while another
        # ring is being drained could belong to a remap on that ring.
        cutoff = time.monotonic_ns()
        samples, self._pending = self._pending, []
        for tid in self._rings.keys() - tids:
            ring = self._rings.pop(tid)
            try:
                samples.extend(self.decode(self._read(ring), tid))
            finally:
                ring.close()
            self._history.pop(tid, None)
            self._skipped.clear()  # Capacity released. Retry waiting threads.
        self._skipped.intersection_update(tids)
        for tid in tids - self._rings.keys() - self._skipped:
            try:
                self._rings[tid] = _open(tid, self.source)
            except OSError as exc:
                if exc.errno == errno.ESRCH:
                    continue
                if exc.errno not in (
                    errno.EPERM,
                    errno.ENOMEM,
                    errno.EMFILE,
                    errno.ENFILE,
                    errno.EACCES,
                ):
                    raise
                if not self._skipped:
                    print(
                        f"Partial thread coverage. Cannot sample TID {tid}: {exc}",
                        file=sys.stderr,
                    )
                self._skipped.add(tid)
        for tid, ring in self._rings.items():
            samples.extend(self.decode(self._read(ring), tid))
        if self._changes:
            samples.sort(key=lambda item: item[0])
        for stamp, addresses in samples:
            if not exited and stamp >= cutoff:
                self._pending.append((stamp, addresses))
                continue
            while self._changes and self._changes[0][0] <= stamp:
                _, start, end = heapq.heappop(self._changes)
                self._exclude(start, end)
            if self._excluded:
                addresses = tuple(
                    0 if bisect_right(self._excluded, pc) % 2 else pc
                    for pc in addresses
                )
            yield stamp, addresses
        while self._changes and self._changes[0][0] < cutoff:
            _, start, end = heapq.heappop(self._changes)
            self._exclude(start, end)
