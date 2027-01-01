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
from itertools import chain
from pathlib import Path
from struct import Struct
from threading import Lock
from types import TracebackType
from typing import Self
from warnings import warn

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
PSS_SAMPLED = 32
DURATION_RDTSC = 64

WIN_COUNTER_INTERLOCKED = 0
WIN_COUNTER_TEB_STRIPED = 1
WIN_COUNTER_RING_SIMD = 2
WIN_GRANULARITY_ENTRY_ONLY = 0
WIN_GRANULARITY_ENTRY_EXIT = 1

PDB_STATUS_NONE = 0
PDB_STATUS_MATCHED = 1
PDB_STATUS_MISSING = 2
PDB_STATUS_MISMATCH = 3
PDB_STATUS_FORCED = 4

HOOK_SKIP_NONE = 0
HOOK_SKIP_TOO_SMALL = 1
HOOK_SKIP_EARLY_RET_OR_TRAP = 2
HOOK_SKIP_INTERIOR_BRANCH = 3
HOOK_SKIP_RIP_OUT_OF_RANGE = 4
HOOK_SKIP_UNSUPPORTED_INSN = 5
HOOK_SKIP_ACTIVE_THREAD_RIP = 6
HOOK_SKIP_NO_SLAB = 7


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
    directories = _library_dirs()
    if sys.platform == "win32":
        directories = chain(installed_binary_dirs(), directories)
    for directory in directories:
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


def find_win_hook_agent_path() -> Path | None:
    return _find("PerfectHashHookAgent.dll") if sys.platform == "win32" else None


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


class _ProloguePlan(ct.Structure):
    _fields_ = [
        ("stolen_bytes", ct.c_uint32),
        ("relocated_bytes", ct.c_uint32),
        ("uses_hotpatch_pre_pad", ct.c_uint32),
        ("skip_reason", ct.c_uint32),
        ("relocated_code", ct.c_uint8 * 96),
    ]


class _Arm64ProloguePlan(ct.Structure):
    _fields_ = [
        ("stolen_bytes", ct.c_uint32),
        ("relocated_bytes", ct.c_uint32),
        ("patch_offset", ct.c_uint32),
        ("uses_near_branch", ct.c_uint32),
        ("skip_reason", ct.c_uint32),
        ("relocated_code", ct.c_uint8 * 96),
    ]


class _ProcessInfo(ct.Structure):
    _fields_ = [
        ("pid", ct.c_uint32),
        ("parent_pid", ct.c_uint32),
        ("session_id", ct.c_uint32),
        ("target_arch", ct.c_uint32),
        ("is_attachable", ct.c_uint32),
        ("image_name", ct.c_char_p),
        ("executable_path", ct.c_char_p),
    ]


class _PeDebugInfo(ct.Structure):
    _fields_ = [
        ("target_arch", ct.c_uint32),
        ("size_of_image", ct.c_uint32),
        ("pdata_count", ct.c_uint32),
        ("export_count", ct.c_uint32),
        ("codeview_age", ct.c_uint32),
        ("codeview_guid", ct.c_char * 33),
        ("build_id", ct.c_char * 43),
        ("embedded_pdb_path", ct.c_char * 32768),
    ]


class _ResolvedSymbol(ct.Structure):
    _fields_ = [
        ("rva", ct.c_uint32),
        ("byte_size", ct.c_uint32),
        ("symbol_name", ct.c_char_p),
    ]


class _ModuleSymbolResolution(ct.Structure):
    _fields_ = [
        ("pdb_status", ct.c_uint32),
        ("number_of_symbols", ct.c_uint32),
        ("resolved_pdb_path", ct.c_char_p),
        ("symbols", ct.POINTER(_ResolvedSymbol)),
    ]


class _HookFunction(ct.Structure):
    _fields_ = [
        ("entry_va", ct.c_uint64),
        ("byte_size", ct.c_uint32),
        ("ordinal", ct.c_uint32),
    ]


class _WinHookStatus(ct.Structure):
    _fields_ = [
        ("counter_mode", ct.c_uint32),
        ("granularity", ct.c_uint32),
        ("candidate_functions", ct.c_uint32),
        ("hooked_functions", ct.c_uint32),
        ("hotpatched_functions", ct.c_uint32),
        ("skipped_counts", ct.c_uint32 * 8),
        ("active_threads_rings", ct.c_uint32),
        ("total_events", ct.c_uint64),
        ("ring_drops", ct.c_uint64),
        ("last_drain_duration_ns", ct.c_uint64),
        ("events_drained", ct.c_uint64),
        ("qpc_frequency", ct.c_uint64),
        ("tsc_frequency", ct.c_uint64),
        ("saturated_functions", ct.c_uint32),
        ("registration_drops", ct.c_uint64),
    ]


class _FunctionDurationStat(ct.Structure):
    _fields_ = [
        ("call_count", ct.c_uint64),
        ("total_ns", ct.c_uint64),
        ("max_ns", ct.c_uint64),
    ]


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
    if hasattr(library, "PhTelemetryResolveContainingBatch64"):
        bind("ResolveContainingBatch64", ptr, addresses, size, words)
    # Both scope flag pointers use the uint32_t view of PH_SCOPE_FLAGS.
    bind("SessionCreate", ptr, u32, u64, words, out)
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

    if hasattr(library, "PhTelemetryPlanArm64PrologueHook"):
        bind(
            "PlanArm64PrologueHook",
            string,
            size,
            u64,
            u64,
            u64,
            ct.POINTER(_Arm64ProloguePlan),
        )

    # Installations without hooks can still use indexing.
    if not hasattr(library, "PhTelemetryPlanX64PrologueHook"):
        return library
    bind(
        "PlanX64PrologueHook",
        string,
        size,
        size,
        string,
        u64,
        u64,
        ct.POINTER(_ProloguePlan),
    )
    processes = ct.POINTER(_ProcessInfo)
    bind("EnumProcesses", ct.POINTER(processes), words)
    bind("FreeProcesses", processes, u32, result=None)
    bind("InspectPeDebugInfo", string, ct.POINTER(_PeDebugInfo))
    resolution = ct.POINTER(_ModuleSymbolResolution)
    bind("ResolveModuleSymbolsWin", string, u64, string, u32, resolution)
    bind("FreeModuleSymbolsWin", resolution, result=None)
    bind(
        "StartWinLiveHookCapture",
        u32,
        string,
        ct.POINTER(_HookFunction),
        u32,
        u32,
        u32,
        out,
    )
    bind("SetWinLiveHookConfig", ptr, u32, u32)
    bind("PollWinLiveHookCapture", ptr, ct.POINTER(_WinHookStatus), words, u32)
    bind("ReadWinLiveHookDurations", ptr, ct.POINTER(_FunctionDurationStat), u32)
    bind("StopWinLiveHookCapture", ptr)
    return library


def _hook_library() -> ct.CDLL:
    library = _load_library()
    if not hasattr(library, "PhTelemetryPlanX64PrologueHook"):
        raise NotImplementedError("rebuild PerfectHashTelemetry with hook support")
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

    def resolve_containing_batch(self, pcs: Iterable[int]) -> list[int]:
        """Return the innermost function ordinal or INVALID_ORDINAL for each PC."""
        addresses = _addresses(pcs)
        handle = self._borrow()
        batch = getattr(self._lib, "PhTelemetryResolveContainingBatch64", None)
        if batch is None:
            # Keep the same index alive across all calls with older SDKs.
            scalar = self._lib.PhTelemetryResolveContainingFunction64
            return [int(scalar(handle, pc)) for pc in addresses]
        count = len(addresses)
        ordinals = (ct.c_uint32 * count)()
        _check(batch(handle, addresses, count, ordinals), "containing function lookup")
        return list(ordinals)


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
    """Thread-safe event collection. Rotate before polling or saving.

    Combine integer scope flags with |. Session creation requires a matching
    PerfectHashTelemetry library with the pointer-based flags API.
    """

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
        scope_flags = ct.c_uint32(_uint(flags))
        if scope_flags.value & ~0x7F:
            raise ValueError("unknown scope flags")
        session = ct.c_void_p()
        _check(
            library.PhTelemetrySessionCreate(
                owner,
                _uint(buffers),
                _uint(epoch_period_ns, 64),
                ct.byref(scope_flags) if scope_flags.value else None,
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


@dataclass(frozen=True, slots=True)
class ProloguePlan:
    """A nonzero skip_reason means the entry must remain unmodified."""

    stolen_bytes: int
    uses_hotpatch_pre_pad: bool
    skip_reason: int
    relocated_code: bytes

    @property
    def relocated_bytes(self) -> int:
        return len(self.relocated_code)


def plan_x64_prologue_hook(
    code: bytes,
    target_va: int,
    trampoline_body_va: int,
    *,
    pre_pad: bytes = b"",
) -> ProloguePlan:
    """Plan without executing code. Supply only bytes belonging to this function.

    The optional pre_pad ends immediately before target_va. The relocated
    instructions, including the jump back, start at trampoline_body_va.
    """
    code, pre_pad = bytes(code), bytes(pre_pad)
    plan = _ProloguePlan()
    _check(
        _hook_library().PhTelemetryPlanX64PrologueHook(
            code,
            len(code),
            len(pre_pad),
            pre_pad or None,
            _uint(target_va, 64),
            _uint(trampoline_body_va, 64),
            ct.byref(plan),
        ),
        "plan x64 hook",
    )
    return ProloguePlan(
        plan.stolen_bytes,
        bool(plan.uses_hotpatch_pre_pad),
        plan.skip_reason,
        bytes(plan.relocated_code[: plan.relocated_bytes]),
    )


@dataclass(frozen=True, slots=True)
class Arm64ProloguePlan:
    """A nonzero skip_reason means the entry must remain unmodified."""

    stolen_bytes: int
    patch_offset: int
    uses_near_branch: bool
    skip_reason: int
    relocated_code: bytes

    @property
    def relocated_bytes(self) -> int:
        return len(self.relocated_code)


def plan_arm64_prologue_hook(
    code: bytes,
    target_va: int,
    trampoline_slot_va: int,
    trampoline_body_va: int,
) -> Arm64ProloguePlan:
    """Preview an A64 detour without accessing the represented addresses.

    Supply the function's little-endian bytes. The detour targets the slot
    and preserves any leading BTI landing pad. Relocation starts at the body.
    The live agent checks the full function before patching.
    """
    library = _load_library()
    if not hasattr(library, "PhTelemetryPlanArm64PrologueHook"):
        raise NotImplementedError(
            "rebuild PerfectHashTelemetry with ARM64 hook support"
        )
    code = bytes(code)
    plan = _Arm64ProloguePlan()
    _check(
        library.PhTelemetryPlanArm64PrologueHook(
            code,
            len(code),
            _uint(target_va, 64),
            _uint(trampoline_slot_va, 64),
            _uint(trampoline_body_va, 64),
            ct.byref(plan),
        ),
        "plan ARM64 hook",
    )
    return Arm64ProloguePlan(
        plan.stolen_bytes,
        plan.patch_offset,
        bool(plan.uses_near_branch),
        plan.skip_reason,
        bytes(plan.relocated_code[: plan.relocated_bytes]),
    )


@dataclass(frozen=True, slots=True)
class ProcessInfo:
    pid: int
    parent_pid: int
    session_id: int
    target_arch: int
    is_attachable: bool
    image_name: str
    executable_path: str


@dataclass(frozen=True, slots=True)
class PeDebugInfo:
    target_arch: int
    size_of_image: int
    pdata_count: int
    export_count: int
    codeview_age: int
    codeview_guid: str
    build_id: str
    embedded_pdb_path: str


@dataclass(frozen=True, slots=True)
class ResolvedSymbol:
    rva: int
    byte_size: int
    symbol_name: str


@dataclass(frozen=True, slots=True)
class ModuleSymbolResolution:
    pdb_status: int
    resolved_pdb_path: str
    symbols: tuple[ResolvedSymbol, ...]


def _text(value: bytes | None) -> str:
    return value.decode("utf-8", errors="replace") if value else ""


def enum_processes() -> tuple[ProcessInfo, ...]:
    """Snapshot Windows processes. Paths may be empty for inaccessible images."""
    library = _hook_library()
    processes = ct.POINTER(_ProcessInfo)()
    count = ct.c_uint32()
    _check(
        library.PhTelemetryEnumProcesses(ct.byref(processes), ct.byref(count)),
        "enumerate processes",
    )
    try:
        return tuple(
            ProcessInfo(
                process.pid,
                process.parent_pid,
                process.session_id,
                process.target_arch,
                bool(process.is_attachable),
                _text(process.image_name),
                _text(process.executable_path),
            )
            for process in processes[: count.value]
        )
    finally:
        library.PhTelemetryFreeProcesses(processes, count)


def inspect_pe_debug_info(path: str | Path) -> PeDebugInfo:
    """Read CodeView metadata and PE directory counts without loading the image."""
    info = _PeDebugInfo()
    _check(
        _hook_library().PhTelemetryInspectPeDebugInfo(
            _string(os.fspath(path)), ct.byref(info)
        ),
        "inspect PE debug information",
    )
    return PeDebugInfo(
        info.target_arch,
        info.size_of_image,
        info.pdata_count,
        info.export_count,
        info.codeview_age,
        _text(info.codeview_guid),
        _text(info.build_id),
        _text(info.embedded_pdb_path),
    )


def resolve_module_symbols_win(
    module_path: str | Path,
    base_va: int,
    *,
    pdb_path: str | Path | None = None,
    force_load: bool = False,
) -> ModuleSymbolResolution:
    """Return raw linker names and PE ranges in RVA order.

    Omit pdb_path to search for a matching PDB. Only an explicit PDB may
    override an identity mismatch. A missing name or unknown size is
    represented by an empty string or zero respectively.
    """
    library = _hook_library()
    result = _ModuleSymbolResolution()
    _check(
        library.PhTelemetryResolveModuleSymbolsWin(
            _string(os.fspath(module_path)),
            _uint(base_va, 64),
            None if pdb_path is None else _string(os.fspath(pdb_path)),
            int(force_load),
            ct.byref(result),
        ),
        "resolve Windows module symbols",
    )
    try:
        return ModuleSymbolResolution(
            result.pdb_status,
            _text(result.resolved_pdb_path),
            tuple(
                ResolvedSymbol(symbol.rva, symbol.byte_size, _text(symbol.symbol_name))
                for symbol in result.symbols[: result.number_of_symbols]
            ),
        )
    finally:
        library.PhTelemetryFreeModuleSymbolsWin(ct.byref(result))


@dataclass(frozen=True, slots=True)
class WinHookStatus:
    """One poll window of counts, plus cumulative event and drop totals.

    Each per-ordinal count saturates at 2**32 - 1. saturated_functions
    reports how many counts overflowed this window. The 64-bit total_events
    retains the full count, excluding ring_drops. registration_drops counts
    entries lost before a producer could join an epoch.
    """

    counter_mode: int
    granularity: int
    candidate_functions: int
    hooked_functions: int
    hotpatched_functions: int
    skipped_counts: tuple[int, ...]
    active_threads_rings: int
    total_events: int
    ring_drops: int
    last_drain_duration_ns: int
    events_drained: int
    qpc_frequency: int
    tsc_frequency: int
    saturated_functions: int
    registration_drops: int
    counts: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class FunctionDurationStat:
    call_count: int
    total_ns: int
    max_ns: int

    @property
    def mean_ns(self) -> float:
        return self.total_ns / self.call_count if self.call_count else 0.0


class WinLiveHookCapture:
    """Serialize changes and snapshots across threads. Use with a context manager.

    Each candidate is (live entry VA, byte size, canonical ordinal). Assign each
    ordinal from zero through len(functions) - 1 exactly once. Supply verified
    function extents in user modules and keep those modules loaded until
    stop() succeeds. The x64 agent requires AVX2. An ARM64 controller can
    hook A64 code in ARM64 and ARM64EC processes. Fibers and processes using
    hardware-enforced shadow stacks (CET) support entry counts only. With
    CET, the agent skips prefixes that require a synthetic return. First-chance
    exceptions cancel outstanding duration samples on the throwing thread.
    """

    def __init__(
        self,
        pid: int,
        functions: Iterable[tuple[int, int, int]],
        *,
        agent_path: str | Path | None = None,
        counter_mode: int = WIN_COUNTER_INTERLOCKED,
        granularity: int = WIN_GRANULARITY_ENTRY_ONLY,
    ) -> None:
        if agent_path is None:
            agent_path = find_win_hook_agent_path()
            if agent_path is None:
                if sysconfig.get_platform() not in ("win-amd64", "win-arm64"):
                    raise NotImplementedError("live hooks require Windows x64 or ARM64")
                raise FileNotFoundError("PerfectHashHookAgent.dll not found")
        entries = [
            _HookFunction(_uint(va, 64), _uint(size), _uint(ordinal))
            for va, size, ordinal in functions
        ]
        self._count = _uint(len(entries))
        self._lock = Lock()
        self._lib = _hook_library()
        self._counter_mode = _uint(counter_mode)
        self._granularity = _uint(granularity)
        handle = ct.c_void_p()
        _check(
            self._lib.PhTelemetryStartWinLiveHookCapture(
                _uint(pid),
                _string(str(Path(agent_path).resolve())),
                (_HookFunction * self._count)(*entries),
                self._count,
                self._counter_mode,
                self._granularity,
                ct.byref(handle),
            ),
            "start Windows hook capture",
        )
        self._handle: ct.c_void_p | None = handle

    def _borrow(self) -> ct.c_void_p:
        if self._handle is None:
            raise RuntimeError("WinLiveHookCapture is closed")
        return self._handle

    def __enter__(self) -> Self:
        with self._lock:
            self._borrow()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    def __del__(self) -> None:
        # A failed constructor has no published handle.
        if (handle := getattr(self, "_handle", None)) is not None:
            for _ in range(3):
                if self._lib.PhTelemetryStopWinLiveHookCapture(handle) == 0:
                    self._handle = None
                    return
            warn(
                "Live hook detach failed after three attempts. Resources may "
                "remain allocated until the controller exits.",
                ResourceWarning,
                stacklevel=2,
            )

    def stop(self) -> None:
        """Synchronously detach. Repeated calls after success are harmless.

        If stop() or context manager exit raises OSError, retain this object
        exclusively for another stop() attempt. Keep target modules loaded.
        Let pending exception continuations and threads converted to fibers
        mid-call resume on the original stack before retrying. The finalizer
        makes at most three attempts if the handle is abandoned.
        """
        with self._lock:
            if self._handle is not None:
                _check(
                    self._lib.PhTelemetryStopWinLiveHookCapture(self._handle),
                    "stop Windows hook capture",
                )
                self._handle = None

    def set_config(
        self, *, counter_mode: int | None = None, granularity: int | None = None
    ) -> None:
        """Change either or both modes without reinstalling the hooks."""
        with self._lock:
            mode = self._counter_mode if counter_mode is None else _uint(counter_mode)
            level = self._granularity if granularity is None else _uint(granularity)
            _check(
                self._lib.PhTelemetrySetWinLiveHookConfig(self._borrow(), mode, level),
                "configure Windows hooks",
            )
            self._counter_mode, self._granularity = mode, level

    def poll(self) -> WinHookStatus:
        """Rotate the epoch and snapshot its per-ordinal counts.

        A suspended producer can delay retirement and cause OSError. Resume
        the producer and retry poll() to collect the pending epoch.
        """
        status = _WinHookStatus()
        counts = (ct.c_uint32 * self._count)()
        with self._lock:
            _check(
                self._lib.PhTelemetryPollWinLiveHookCapture(
                    self._borrow(), ct.byref(status), counts, self._count
                ),
                "poll Windows hooks",
            )
        return WinHookStatus(
            status.counter_mode,
            status.granularity,
            status.candidate_functions,
            status.hooked_functions,
            status.hotpatched_functions,
            tuple(status.skipped_counts),
            status.active_threads_rings,
            status.total_events,
            status.ring_drops,
            status.last_drain_duration_ns,
            status.events_drained,
            status.qpc_frequency,
            status.tsc_frequency,
            status.saturated_functions,
            status.registration_drops,
            tuple(counts),
        )

    def read_durations(self) -> dict[int, FunctionDurationStat]:
        """Return cumulative timings by ordinal through the last completed poll."""
        durations = (_FunctionDurationStat * self._count)()
        with self._lock:
            _check(
                self._lib.PhTelemetryReadWinLiveHookDurations(
                    self._borrow(), durations, self._count
                ),
                "read Windows hook durations",
            )
        return {
            ordinal: FunctionDurationStat(item.call_count, item.total_ns, item.max_ns)
            for ordinal, item in enumerate(durations)
            if item.call_count
        }


def start_win_live_hook_capture(
    pid: int,
    functions: Iterable[tuple[int, int, int]],
    *,
    agent_path: str | Path | None = None,
    counter_mode: int = WIN_COUNTER_INTERLOCKED,
    granularity: int = WIN_GRANULARITY_ENTRY_ONLY,
) -> WinLiveHookCapture:
    """Attach to another same-user Windows process by PID and live function table."""
    return WinLiveHookCapture(
        pid,
        functions,
        agent_path=agent_path,
        counter_mode=counter_mode,
        granularity=granularity,
    )
