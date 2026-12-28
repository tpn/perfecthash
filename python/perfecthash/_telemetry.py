# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Native function telemetry. CDLL calls release the GIL on GIL-enabled builds."""

from __future__ import annotations

import ctypes as ct
import os
import sys
import sysconfig
from array import array
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from struct import Struct
from threading import Lock
from types import TracebackType
from typing import Self

from .discovery import (
    install_prefixes,
    installed_binary_dirs,
    installed_library_dirs,
    source_checkout_root,
)

INVALID_ORDINAL = 0xFFFFFFFF
LBR_SAMPLED = 1
EXACT_HOOK = 2
PMU_IP_SAMPLED = 4
MULTI_MODULE_64 = 8
SYNTHETIC = 16


def _library_variants(directory: Path) -> Iterator[Path]:
    yield directory
    if sys.platform != "win32":
        yield directory.with_name("lib64")
        multiarch = sysconfig.get_config_var("MULTIARCH")
        if multiarch:
            yield directory / multiarch


def _library_dirs() -> Iterator[Path]:
    for installed in installed_library_dirs():
        yield from _library_variants(installed)
    root = source_checkout_root(__file__)
    if root is not None:
        subdir = "bin" if sys.platform == "win32" else "lib"
        for build in sorted(root.glob("build*")):
            for directory in _library_variants(build / subdir):
                yield directory
                for config in ("Release", "RelWithDebInfo", "Debug", "MinSizeRel"):
                    yield directory / config


def _find(name: str) -> Path | None:
    for directory in _library_dirs():
        path = directory / name
        if path.is_file():
            return path.resolve()
    return None


def find_telemetry_library_path() -> Path | None:
    if sys.platform == "win32":
        return _find("PerfectHashTelemetry.dll")
    if sys.platform == "darwin":
        return _find("libPerfectHashTelemetry.dylib")
    return _find("libPerfectHashTelemetry.so")


def find_hook_shim_path() -> Path | None:
    return _find("libPerfectHashHookShim.so") if sys.platform == "linux" else None


def find_icall_pgo_library_path() -> Path | None:
    return _find("libPerfectHashIcallPgo.so") if sys.platform == "linux" else None


def find_icall_pgo_adapter_path() -> Path | None:
    """Link with --wrap=__llvm_profile_instrument_target for static runtimes."""
    if sys.platform == "linux":
        directories = list(installed_binary_dirs())
        directories.extend(path / "include/PerfectHash" for path in install_prefixes())
        root = source_checkout_root(__file__)
        if root is not None:
            directories.append(root / "src" / "PhTelemetry")
        for directory in directories:
            source = directory / "IcallPgoAdapter.c"
            if source.is_file():
                return source.resolve()
    return None


def _string(value: str) -> bytes:
    if "\x00" in value:
        raise ValueError("embedded NUL")
    return value.encode("utf-8")


def _uint(value: int, bits: int = 32) -> int:
    if not 0 <= value < (1 << bits):
        raise ValueError(f"value out of uint{bits} range: {value}")
    return value


def _addresses(values: Iterable[int]) -> ct.Array[ct.c_uint64]:
    # A private, checked snapshot keeps mutable inputs out of native calls.
    packed = array("Q", iter(values))
    _uint(len(packed))
    return (ct.c_uint64 * len(packed)).from_buffer(packed)


@dataclass(frozen=True, slots=True)
class _Handle:
    # A call takes a strong reference to this object, as does each dependent
    # resource. close() unpublishes the handle immediately. Only the last
    # reference runs the native destructor, even during a GIL-free call.
    _as_parameter_: ct.c_void_p
    destroy: Callable[[ct.c_void_p], None]
    owner: _Handle | None = None

    def __del__(self) -> None:
        self.destroy(self._as_parameter_)


class _Resource:
    def __init__(self, library: ct.CDLL, handle: _Handle) -> None:
        self._lib = library
        self._handle: _Handle | None = handle

    def _borrow(self) -> _Handle:
        handle = self._handle
        if handle is None:
            raise RuntimeError(f"{type(self).__name__} is closed")
        return handle

    def close(self) -> None:
        self._handle = None

    def __enter__(self) -> Self:
        self._borrow()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class _Symbols(ct.Structure):
    _fields_ = [
        ("number_of_functions", ct.c_uint32),
        ("number_of_modules", ct.c_uint32),
        ("byte_sizes", ct.POINTER(ct.c_uint32)),
        ("module_indices", ct.POINTER(ct.c_uint32)),
        ("symbols", ct.POINTER(ct.c_char_p)),
        ("module_names", ct.POINTER(ct.c_char_p)),
        ("build_ids", ct.POINTER(ct.c_char_p)),
    ]


class _Spike(ct.Structure):
    _fields_ = [("ordinal", ct.c_uint32), ("delta", ct.c_float)]


@cache
def _load_library() -> ct.CDLL:
    path = find_telemetry_library_path()
    if path is None:
        raise FileNotFoundError(
            "PerfectHashTelemetry not found. Build it or set PERFECTHASH_PREFIX."
        )
    with ExitStack() as stack:
        if sys.platform == "win32":
            for directory in installed_library_dirs():
                if directory.is_dir():
                    stack.enter_context(os.add_dll_directory(str(directory.resolve())))
        library = ct.CDLL(str(path), use_errno=True)

    def bind(
        name: str,
        *args: type,
        result: type | None = ct.c_int32,
    ) -> None:
        function = getattr(library, "PhTelemetry" + name)
        function.argtypes = list(args)
        function.restype = result

    ptr, string, size = ct.c_void_p, ct.c_char_p, ct.c_size_t
    u32, u64 = ct.c_uint32, ct.c_uint64
    out, symbols = ct.POINTER(ptr), ct.POINTER(_Symbols)
    words, addresses = ct.POINTER(u32), ct.POINTER(u64)

    bind("CreateIndex64", addresses, symbols, out)
    bind("OpenOrCreateCachedIndex64", addresses, symbols, string, string, words, out)
    bind("CloseIndex", ptr, result=None)
    bind("LookupBatch64", ptr, addresses, size, words)
    bind("ResolveContainingFunction64", ptr, u64, result=u32)
    bind("SessionCreate", ptr, u32, u64, u32, out)
    bind("SessionPushVa64", ptr, u64)
    bind("SessionPushBatch64", ptr, addresses, size)
    bind("SessionRotateEpoch", ptr, u64, u64, u32)
    bind("SessionPollEpoch", ptr, u32, ptr, words, size)
    bind("GetEpochTopSpikes", ptr, u32, ct.POINTER(_Spike), u32, words)
    bind("SessionWriteScopeFile", ptr, string, u32)
    bind("SessionClose", ptr, result=None)
    bind("StartLinuxPerfCapture", ptr, ct.c_int32, u64, u32, out, words)
    bind("PollLinuxPerfCapture", ptr, addresses)
    bind("StopLinuxPerfCapture", ptr, result=None)
    bind("IngestPerfDataFile", ptr, string, string, u32, out, addresses)
    bind("FreeEdges", ptr, result=None)
    return library


_NO_EPOCH = -8


def _check(status: int, operation: str) -> None:
    if status == 0:
        return
    if status == -1:
        raise ValueError(f"{operation}: invalid argument")
    if status == -2:
        raise ValueError(f"{operation}: invalid image")
    if status == -3:
        raise MemoryError(operation)
    if status == -4:
        raise OSError(f"{operation}: I/O error")
    if status == -6:
        raise NotImplementedError(f"{operation} unavailable")
    if status == -7:
        raise OverflowError(operation)
    if status == _NO_EPOCH:
        raise IndexError("epoch has not retired")
    raise RuntimeError(f"{operation} failed with status {status}")


def _words(values: Iterable[int] | None, count: int) -> ct.Array[ct.c_uint32] | None:
    if values is None:
        return None
    packed = array("I", iter(values))
    if len(packed) != count:
        raise ValueError(f"expected {count} entries")
    return (ct.c_uint32 * count).from_buffer(packed)


def _strings(values: Iterable[str] | None, count: int) -> ct.Array[ct.c_char_p] | None:
    if values is None:
        return None
    strings = tuple(map(_string, values))
    if len(strings) != count:
        raise ValueError(f"expected {count} strings")
    return (ct.c_char_p * count)(*strings)


class TelemetryIndex(_Resource):
    """A sorted, distinct VA table. Unknown addresses map to INVALID_ORDINAL.

    Optional per-function sizes, module indices and symbols follow entry order.
    Supply both build_id and cache_dir for persistent caching. For multiple
    modules, build_ids provides the per-module identities written to disk.
    """

    def __init__(
        self,
        entry_vas: Iterable[int],
        *,
        byte_sizes: Iterable[int] | None = None,
        module_indices: Iterable[int] | None = None,
        symbols: Iterable[str] | None = None,
        module_names: Iterable[str] | None = None,
        build_ids: Iterable[str] | None = None,
        build_id: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        addresses = _addresses(entry_vas)
        count = len(addresses)
        if not count:
            raise ValueError("empty function table")
        modules = _words(module_indices, count)
        module_count = max(modules) + 1 if modules is not None else 1
        if module_count > count:
            raise ValueError("invalid module index")
        if build_ids is None and build_id is not None and module_count == 1:
            build_ids = (build_id,)
        metadata = _Symbols(
            count,
            module_count,
            _words(byte_sizes, count),
            modules,
            _strings(symbols, count),
            _strings(module_names, module_count),
            _strings(build_ids, module_count),
        )
        library = _load_library()
        index, hit = ct.c_void_p(), ct.c_uint32()
        if cache_dir is None:
            status = library.PhTelemetryCreateIndex64(
                addresses, ct.byref(metadata), ct.byref(index)
            )
        else:
            if not build_id:
                raise ValueError("cache_dir requires build_id")
            # An unavailable cache still permits an in-memory index.
            with suppress(OSError):
                Path(cache_dir).mkdir(parents=True, exist_ok=True)
            status = library.PhTelemetryOpenOrCreateCachedIndex64(
                addresses,
                ct.byref(metadata),
                _string(build_id),
                _string(os.fspath(cache_dir)),
                ct.byref(hit),
                ct.byref(index),
            )
        _check(status, "index creation")
        super().__init__(library, _Handle(index, library.PhTelemetryCloseIndex))
        self._function_count = count
        self.cache_hit = bool(hit.value)

    @property
    def function_count(self) -> int:
        return self._function_count

    def lookup_batch(self, vas: Iterable[int]) -> tuple[int, ...]:
        """Return the canonical ordinal of each exact entry address."""
        addresses = _addresses(vas)
        count = len(addresses)
        ordinals = (ct.c_uint32 * count)()
        _check(
            self._lib.PhTelemetryLookupBatch64(
                self._borrow(), addresses, count, ordinals
            ),
            "address lookup",
        )
        return tuple(ordinals)

    def lookup(self, va: int) -> int:
        return self.lookup_batch((va,))[0]

    def resolve_containing_function(self, pc: int) -> int:
        return int(
            self._lib.PhTelemetryResolveContainingFunction64(
                self._borrow(), _uint(pc, 64)
            )
        )


# Native PH_SCOPE_EPOCH_META, including the reserved float.
_EPOCH = Struct("@QQQIIIIffQIIf4x")


@dataclass(frozen=True, slots=True)
class RetiredEpochView:
    """An independent dense snapshot that survives rotation and session close."""

    counts: tuple[int, ...]
    start_ns: int
    duration_ns: int
    total_events: int
    active_functions: int
    active_pages_4k: int
    ideal_packed_pages_4k: int
    phase_id: int
    adjacent_cosine: float
    entropy_bits: float
    data_rel_offset: int
    record_count: int
    top_spike_ordinal: int
    top_spike_delta: float

    @property
    def scatter_ratio(self) -> float:
        if not self.ideal_packed_pages_4k:
            return 0.0
        return self.active_pages_4k / self.ideal_packed_pages_4k


class TelemetrySession(_Resource):
    """Thread-safe event collection. Rotate before polling or saving."""

    def __init__(
        self,
        index: TelemetryIndex,
        *,
        buffers: int = 4,
        epoch_period_ns: int = 0,
        flags: int = 0,
    ) -> None:
        owner = index._borrow()
        library = index._lib
        session = ct.c_void_p()
        _check(
            library.PhTelemetrySessionCreate(
                owner,
                _uint(buffers),
                _uint(epoch_period_ns, 64),
                _uint(flags),
                ct.byref(session),
            ),
            "session creation",
        )
        super().__init__(
            library, _Handle(session, library.PhTelemetrySessionClose, owner)
        )
        self._count = index.function_count

    def push_va(self, va: int) -> None:
        _check(
            self._lib.PhTelemetrySessionPushVa64(self._borrow(), _uint(va, 64)),
            "push address",
        )

    def push_batch(self, vas: Iterable[int]) -> None:
        addresses = _addresses(vas)
        _check(
            self._lib.PhTelemetrySessionPushBatch64(
                self._borrow(), addresses, len(addresses)
            ),
            "push addresses",
        )

    def rotate_epoch(self, start_ns: int, duration_ns: int, phase_id: int = 0) -> None:
        _check(
            self._lib.PhTelemetrySessionRotateEpoch(
                self._borrow(),
                _uint(start_ns, 64),
                _uint(duration_ns, 64),
                _uint(phase_id),
            ),
            "rotate epoch",
        )

    def poll_epoch(self, epoch: int = 0) -> RetiredEpochView | None:
        """Fetch the given zero-based epoch, or None if it has not retired."""
        meta = (ct.c_uint64 * (_EPOCH.size // 8))()
        counts = (ct.c_uint32 * self._count)()
        status = self._lib.PhTelemetrySessionPollEpoch(
            self._borrow(), _uint(epoch), meta, counts, len(counts)
        )
        if status == _NO_EPOCH:
            return None
        _check(status, "poll epoch")
        return RetiredEpochView(tuple(counts), *_EPOCH.unpack(meta))

    def top_spikes(self, epoch: int, k: int = 10) -> tuple[tuple[int, float], ...]:
        """Return up to k (ordinal, delta from prior EMA) pairs."""
        capacity = min(_uint(k), self._count)
        spikes = (_Spike * capacity)()
        written = ct.c_uint32()
        _check(
            self._lib.PhTelemetryGetEpochTopSpikes(
                self._borrow(), _uint(epoch), spikes, capacity, ct.byref(written)
            ),
            "top spikes",
        )
        return tuple((s.ordinal, s.delta) for s in spikes[: written.value])

    def write_scope_file(self, path: str | Path, *, sparse: bool = False) -> None:
        _check(
            self._lib.PhTelemetrySessionWriteScopeFile(
                self._borrow(), _string(os.fspath(path)), int(sparse)
            ),
            "write scope file",
        )


@dataclass(frozen=True, slots=True)
class PerfDataEdge:
    src_func_ordinal: int
    src_offset: int
    dst_func_ordinal: int
    dst_offset: int
    count: int
    mispredicts: int


_EDGE = Struct("@IIIIQQ")


@dataclass(frozen=True, slots=True)
class PerfDataEdgeBatch:
    """Compact, immutable native edges, decoded only during iteration."""

    data: bytes

    def __len__(self) -> int:
        return len(self.data) // _EDGE.size

    def __iter__(self) -> Iterator[PerfDataEdge]:
        for record in _EDGE.iter_unpack(self.data):
            yield PerfDataEdge(*record)


def ingest_perf_data(
    session: TelemetrySession,
    path: str | Path,
    *,
    module_path: str | Path | None = None,
    workers: int = 1,
) -> PerfDataEdgeBatch:
    """Ingest perf.data into a dedicated session and return aggregated edges.

    Use uncompressed recordings with a common sample layout. With a local
    module_path, resolve MMAP records to little-endian ELF64 link-time VAs.
    Module translation for multiple processes requires PERF_SAMPLE_TID.
    A bare name without a local file uses file offsets. None uses process VAs.
    Timestamped input and a nonzero epoch period retire nonempty windows.
    Otherwise call rotate_epoch after ingestion.
    """
    library = session._lib
    edges = ct.c_void_p()
    count = ct.c_uint64()
    _check(
        library.PhTelemetryIngestPerfDataFile(
            session._borrow(),
            _string(os.fspath(path)),
            None if module_path is None else _string(os.fspath(module_path)),
            _uint(workers),
            ct.byref(edges),
            ct.byref(count),
        ),
        "ingest perf.data",
    )
    try:
        size = count.value * _EDGE.size
        return PerfDataEdgeBatch(ct.string_at(edges, size) if size else b"")
    finally:
        library.PhTelemetryFreeEdges(edges)


class LinuxPerfCapture(_Resource):
    """One perf event ring. Poll serially, and close to stop collection."""

    def __init__(
        self,
        session: TelemetrySession,
        pid: int,
        *,
        sample_period: int,
        inherit: bool,
    ) -> None:
        if not 0 <= pid <= 0x7FFFFFFF:
            raise ValueError("invalid PID")
        owner = session._borrow()
        library = session._lib
        capture, flags = ct.c_void_p(), ct.c_uint32()
        self._lock = Lock()
        status = library.PhTelemetryStartLinuxPerfCapture(
            owner,
            pid,
            _uint(sample_period, 64),
            int(inherit),
            ct.byref(capture),
            ct.byref(flags),
        )
        if status == -4 and (error := ct.get_errno()):
            raise OSError(error, os.strerror(error))
        _check(status, "start perf capture")
        super().__init__(
            library, _Handle(capture, library.PhTelemetryStopLinuxPerfCapture, owner)
        )
        self.flags = flags.value

    def close(self) -> None:
        # Do not return from stop while an in-flight poll can still push events.
        with self._lock:
            super().close()

    def poll(self) -> int:
        """Drain available samples and return the number of indexed events."""
        events = ct.c_uint64()
        with self._lock:
            _check(
                self._lib.PhTelemetryPollLinuxPerfCapture(
                    self._borrow(), ct.byref(events)
                ),
                "poll perf capture",
            )
        return events.value


def start_linux_perf_capture(
    session: TelemetrySession,
    pid: int = 0,
    *,
    sample_period: int = 100_000,
    inherit: bool = True,
) -> LinuxPerfCapture:
    """Sample a thread ID (0 for self) and optionally its future descendants."""
    return LinuxPerfCapture(session, pid, sample_period=sample_period, inherit=inherit)
