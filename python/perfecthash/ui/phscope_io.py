# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Read, record, aggregate and compare little-endian v1 execution traces."""

from __future__ import annotations

import heapq
import math
import mmap
import struct
import threading
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import astuple, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType, TracebackType
from typing import Self

from perfecthash._freethreading import ParallelChunkExecutor
from perfecthash.scope.demangle import SymbolMode, describe_symbol

PH_SCOPE_HEADER = struct.Struct("<8sIIQIIIIQQQQQQII32s")
PH_SCOPE_MODULE_RECORD = struct.Struct("<QQIIII")
PH_SCOPE_FUNCTION_RECORD = struct.Struct("<QIIII")
PH_SCOPE_EPOCH_META = struct.Struct("<QQQIIIIffQIIff")
DENSE_U32 = 0
SPARSE_ORD_COUNT_U32 = 1
_U32 = struct.Struct("<I")
_PAIR = struct.Struct("<II")
# In-memory only. Ordinal, count, prior EMA and prior second moment.
_RANKED = struct.Struct("<IIdd")
_MAX_U32 = 0xFFFFFFFF
_ALPHA = 2 / 61

type Counts = Mapping[int, int] | Sequence[int]
type Matrix = tuple[tuple[float, ...], ...]
# Last observation, EMA of counts and EMA of squared counts.
type _Moments = tuple[int, float, float]


@dataclass(frozen=True, slots=True)
class ModuleRecord:
    base_va: int
    byte_size: int
    name: str
    build_id: str = ""
    first_func_ordinal: int = 0
    function_count: int = 0


@dataclass(frozen=True, slots=True)
class FunctionRecord:
    entry_va: int
    byte_size: int
    module_index: int
    symbol: str
    cluster_id: int = 0


@dataclass(frozen=True, slots=True)
class EpochMeta:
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
    reserved_f: float = 0.0

    @property
    def scatter_ratio(self) -> float:
        return (
            self.active_pages_4k / self.ideal_packed_pages_4k
            if self.ideal_packed_pages_4k
            else 0.0
        )


@dataclass(frozen=True, slots=True)
class Spike:
    symbol: str
    module: str
    entry_va: int
    byte_size: int
    count: int
    prior_ema: float
    delta: float
    sigma: float
    pages_4k: int
    ordinal: int


def _active(counts: Counts, n: int) -> dict[int, int]:
    items: Iterable[tuple[int, int]]
    if isinstance(counts, Mapping):
        items = counts.items()
    else:
        if len(counts) != n:
            raise ValueError("dense counts must match function count")
        items = enumerate(counts)
    active = {}
    for ordinal, count in items:
        if not 0 <= ordinal < n or not 0 <= count <= _MAX_U32:
            raise ValueError("invalid ordinal or count")
        if count:
            active[ordinal] = count
    return active


def _prior(
    state: Mapping[int, _Moments], ordinal: int, index: int
) -> tuple[float, float]:
    # Sparse epochs omit zeros. Decay through every missing epoch, including
    # empty epochs, without walking the entire symbol table for every sample.
    last, mean, square = state.get(ordinal, (index - 1, 0.0, 0.0))
    decay = (1 - _ALPHA) ** (index - last - 1)
    return decay * mean, decay * square


def _advance(
    state: dict[int, _Moments], index: int, items: Iterable[tuple[int, int]]
) -> None:
    for ordinal, count in items:
        if not count:
            continue
        mean, square = _prior(state, ordinal, index)
        state[ordinal] = (
            index,
            (1 - _ALPHA) * mean + _ALPHA * count,
            (1 - _ALPHA) * square + _ALPHA * count**2,
        )


def _pages(fn: FunctionRecord) -> tuple[int, int]:
    return fn.entry_va >> 12, ((fn.entry_va + max(fn.byte_size, 1) - 1) >> 12) + 1


def _unique_pages(intervals: list[tuple[int, int]]) -> int:
    # Merge half-open intervals. A multi-megabyte function costs one record.
    right = total = 0
    intervals.sort()
    for first, stop in intervals:
        if stop > right:
            total += stop - max(first, right)
            right = stop
    return total


def compute_epoch_metrics(
    functions: Sequence[FunctionRecord],
    counts: Counts,
    *,
    previous: Mapping[int, int] | None = None,
    prior_ema: Mapping[int, float] | None = None,
    start_ns: int = 0,
    duration_ns: int = 10_000_000,
    phase_id: int = 0,
) -> EpochMeta:
    """Compute sparse epoch metrics given the preceding non-empty counts and EMA."""
    active = _active(counts, len(functions))
    state = {o: (-1, v, 0.0) for o, v in (prior_ema or {}).items()}
    meta, _ = _metrics(
        functions,
        active,
        previous or {},
        state,
        0,
        start_ns,
        duration_ns,
        phase_id,
        None,
    )
    return meta


def _metrics(
    functions: Sequence[FunctionRecord],
    active: Mapping[int, int],
    previous: Mapping[int, int],
    state: Mapping[int, _Moments],
    index: int,
    start_ns: int,
    duration_ns: int,
    phase_id: int,
    executor: ParallelChunkExecutor | None,
) -> tuple[EpochMeta, list[int]]:
    total = sum(active.values())

    def reduce_chunk(
        ordinals: Sequence[int],
    ) -> tuple[int, int, int, float, list[tuple[int, int]], list[tuple[float, int]]]:
        size = dot = norm = 0
        entropy = 0.0
        pages = []
        peaks: list[tuple[float, int]] = []
        for o in ordinals:
            fn, count = functions[o], active[o]
            size += max(16, fn.byte_size)
            dot += previous.get(o, 0) * count
            norm += count**2
            p = count / total
            entropy -= p * math.log2(p)
            pages.append(_pages(fn))
            mean, _ = _prior(state, o, index)
            # Keep only local winners. Negate the ordinal to break ties in
            # canonical order regardless of chunk boundaries.
            candidate = (count - mean, -o)
            if len(peaks) < 25:
                heapq.heappush(peaks, candidate)
            elif candidate > peaks[0]:
                heapq.heapreplace(peaks, candidate)
        return size, dot, norm, entropy, pages, peaks

    ordinals = tuple(active)
    if executor is not None and len(ordinals) >= 256:
        chunk = math.ceil(len(ordinals) / executor.workers)
        parts = executor.map(
            reduce_chunk,
            (ordinals[i : i + chunk] for i in range(0, len(ordinals), chunk)),
        )
    else:
        parts = [reduce_chunk(ordinals)]
    size = sum(x[0] for x in parts)
    dot = sum(x[1] for x in parts)
    norm = sum(x[2] for x in parts)
    entropy = sum(x[3] for x in parts)
    pages = _unique_pages([interval for x in parts for interval in x[4]])
    winners = heapq.nlargest(25, (item for x in parts for item in x[5]))
    delta, neg_ordinal = (
        winners[0] if winners and winners[0][0] > 0 else (0.0, -_MAX_U32)
    )
    denominator = math.sqrt(norm * sum(c**2 for c in previous.values())) if dot else 0
    meta = EpochMeta(
        start_ns,
        duration_ns,
        total,
        len(active),
        pages,
        (size + 4095) // 4096,
        phase_id,
        min(1.0, dot / denominator) if denominator else 0.0,
        entropy,
        0,
        len(active),
        -neg_ordinal,
        delta,
    )
    return meta, [-ordinal for _, ordinal in winners]


@dataclass(frozen=True, slots=True)
class _Epoch:
    meta: EpochMeta
    payload: bytes | memoryview
    encoding: int
    ranking: bytes | None = None

    def items(self) -> Iterator[tuple[int, int]]:
        if self.encoding == DENSE_U32:
            for ordinal, (count,) in enumerate(_U32.iter_unpack(self.payload)):
                if count:
                    yield ordinal, count
        else:
            for ordinal, count in _PAIR.iter_unpack(self.payload):
                if count:
                    yield ordinal, count


@dataclass(frozen=True, slots=True)
class BandLayout:
    """A stable mapping shared by initial paint and every subsequent update."""

    row_labels: tuple[str, ...]
    _bands: tuple[int, ...] | Mapping[int, int]
    _qualified_labels: tuple[str, ...] = ()
    _signature_labels: tuple[str, ...] = ()

    def labels(self, mode: SymbolMode = "raw") -> tuple[str, ...]:
        if mode == "qualified":
            return self._qualified_labels or self.row_labels
        if mode == "signature":
            return self._signature_labels or self.row_labels
        if mode == "raw":
            return self.row_labels
        raise ValueError(f"unknown symbol display mode: {mode!r}")

    def labels_by_mode(self) -> dict[str, tuple[str, ...]]:
        return {
            "qualified": self.labels("qualified"),
            "signature": self.labels("signature"),
            "raw": self.row_labels,
        }

    def column(self, epoch: _Epoch) -> tuple[float, ...]:
        values = [0.0] * len(self.row_labels)
        bands = self._bands
        if isinstance(bands, tuple):
            for ordinal, count in epoch.items():
                values[bands[ordinal]] += count
        else:
            for ordinal, count in epoch.items():
                row = bands.get(ordinal)
                if row is not None:
                    values[row] += count
        return tuple(values)


def _bands(
    modules: Sequence[ModuleRecord],
    functions: Sequence[FunctionRecord],
    rows: int,
    totals: Mapping[int, int] | None,
) -> BandLayout:
    if rows < 1:
        raise ValueError("rows must be positive")
    labels = [""] * rows
    qualified = [""] * rows
    signatures = [""] * rows
    if totals is not None:
        hot = heapq.nsmallest(rows, totals, key=lambda o: (-totals[o], o))
        for ordinal in range(len(functions)):
            if len(hot) == rows:
                break
            if ordinal not in totals:
                hot.append(ordinal)
        for row, o in enumerate(hot):
            info = describe_symbol(functions[o].symbol)
            labels[row] = info.raw
            qualified[row] = info.qualified
            signatures[row] = info.signature
        return BandLayout(
            tuple(labels),
            MappingProxyType({o: r for r, o in enumerate(hot)}),
            tuple(qualified),
            tuple(signatures),
        )

    def key(o: int) -> tuple[int, int, int]:
        fn = functions[o]
        return fn.module_index, fn.cluster_id, fn.entry_va

    n = len(functions)
    bands = [0] * n
    order = sorted(range(n), key=key)
    used = min(n, rows)
    for row in range(used):
        lo = (row * n + used - 1) // used
        hi = ((row + 1) * n + used - 1) // used
        for i in range(lo, hi):
            bands[order[i]] = row
        first, last = functions[order[lo]], functions[order[hi - 1]]
        label = modules[first.module_index].name
        if first.module_index != last.module_index:
            label += " … " + modules[last.module_index].name
        elif first.cluster_id != last.cluster_id:
            label += f" · clusters {first.cluster_id}-{last.cluster_id}"
        else:
            label += f" · cluster {first.cluster_id}"
        if hi - lo == 1:
            info = describe_symbol(first.symbol)
            labels[row] = f"{label} · {info.raw}"
            qualified[row] = f"{label} · {info.qualified}"
            signatures[row] = f"{label} · {info.signature}"
        else:
            members = f"{hi-lo} functions"
            labels[row] = qualified[row] = signatures[row] = f"{label} · {members}"
    return BandLayout(tuple(labels), tuple(bands), tuple(qualified), tuple(signatures))


def _totals(
    epochs: Sequence[_Epoch], totals: dict[int, int] | None = None
) -> dict[int, int]:
    if totals is None:
        totals = {}
    for frame in epochs:
        for ordinal, count in frame.items():
            totals[ordinal] = totals.get(ordinal, 0) + count
    return totals


class ScopeArtifact:
    """Append-only capture or immutable mmap replay, with zero-based epoch indices.

    A writer publishes a whole epoch under the same lock used to take snapshots.
    Aggregation and spike queries run over immutable snapshots outside this lock.
    """

    def __init__(
        self,
        modules: Sequence[ModuleRecord],
        functions: Sequence[FunctionRecord],
        *,
        epoch_period_ns: int = 10_000_000,
        flags: int = 0,
        target_arch: int = 0,
    ) -> None:
        if target_arch not in (0, 1, 2):
            raise ValueError("unknown target architecture")
        self.functions = tuple(functions)
        first: dict[int, int] = {}
        counts = [0] * len(modules)
        for ordinal, fn in enumerate(self.functions):
            m = fn.module_index
            if (
                not 0 <= m < len(modules)
                or first.setdefault(m, ordinal) + counts[m] != ordinal
            ):
                raise ValueError("invalid or non-contiguous module functions")
            if not 0 <= fn.entry_va < 1 << 64 or not 0 <= fn.byte_size <= _MAX_U32:
                raise ValueError("invalid function address or size")
            counts[m] += 1
        self.modules = tuple(
            replace(
                mod,
                first_func_ordinal=first.get(
                    m, min(mod.first_func_ordinal, len(self.functions))
                ),
                function_count=counts[m],
            )
            for m, mod in enumerate(modules)
        )
        self.epoch_period_ns = epoch_period_ns
        self.flags = flags
        self.target_arch = target_arch
        self.encoding = SPARSE_ORD_COUNT_U32
        self._epochs: list[_Epoch] = []
        self._state: dict[int, _Moments] = {}
        self._previous: Mapping[int, int] = {}
        self._lock = threading.RLock()
        self._writer = threading.Lock()
        self._inspector = threading.Lock()
        self._checkpoint: dict[int, _Moments] = {}
        self._checkpoint_end = 0
        self._ranking = threading.Lock()
        self._hot: dict[tuple[int, int], BandLayout] = {}
        self._hot_totals: dict[int, int] = {}
        self._hot_end = 0
        self._closed = False
        self._mapping: mmap.mmap | None = None
        self._cluster: BandLayout | None = None

    def __len__(self) -> int:
        with self._lock:
            return len(self._epochs)

    def _snapshot(self, start: int = 0, end: int | None = None) -> tuple[_Epoch, ...]:
        with self._lock:
            if self._closed:
                raise ValueError("artifact closed")
            stop = len(self._epochs) if end is None else end
            if not 0 <= start <= stop <= len(self._epochs):
                raise IndexError("invalid epoch range")
            return tuple(self._epochs[start:stop])

    def meta(self, index: int) -> EpochMeta:
        return self._snapshot(index, index + 1)[0].meta

    def counts(self, index: int) -> Mapping[int, int]:
        return MappingProxyType(dict(self._snapshot(index, index + 1)[0].items()))

    def append_epoch(
        self,
        counts: Counts,
        *,
        phase_id: int = 0,
        start_ns: int | None = None,
        duration_ns: int | None = None,
        executor: ParallelChunkExecutor | None = None,
    ) -> int:
        active = _active(counts, len(self.functions))
        data = b"".join(_PAIR.pack(o, active[o]) for o in sorted(active))
        with self._writer:
            if self._closed or self._mapping is not None:
                raise ValueError("artifact closed or read-only")
            index = len(self)
            prior = self.meta(index - 1) if index else None
            if start_ns is None:
                start_ns = prior.start_ns + prior.duration_ns if prior else 0
            if duration_ns is None:
                duration_ns = self.epoch_period_ns
            if not (
                0 <= start_ns < 1 << 64
                and 0 <= duration_ns < 1 << 64
                and 0 <= phase_id <= _MAX_U32
            ):
                raise ValueError("invalid epoch timing or phase")
            meta, winners = _metrics(
                self.functions,
                active,
                self._previous,
                self._state,
                index,
                start_ns,
                duration_ns,
                phase_id,
                executor,
            )
            if prior:
                meta = replace(
                    meta,
                    data_rel_offset=prior.data_rel_offset
                    + prior.record_count * _PAIR.size,
                )
            # The producer keeps advancing while a viewer is paused. Keep
            # exact prior moments for the top 25 with each live epoch, even
            # after it leaves the display ring (at most 600 bytes per epoch).
            ranking = b"".join(
                _RANKED.pack(o, active[o], *_prior(self._state, o, index))
                for o in winners
            )
            _advance(self._state, index, active.items())
            if active:
                self._previous = active
            with self._lock:
                self._epochs.append(_Epoch(meta, data, self.encoding, ranking))
            return index

    def spikes(self, index: int, top: int = 25) -> tuple[Spike, ...]:
        """Rank functions against the prior 60-epoch EMA.

        Sigma divides by the previous moving standard deviation. For a
        previously constant series, use a one-event reference deviation.
        """
        if index < 0:
            raise IndexError("negative epoch")
        if 0 < top <= 25:
            with self._lock:
                ranking = (
                    self._epochs[index].ranking if index < len(self._epochs) else None
                )
            if ranking is not None:
                return tuple(
                    self._spike(*record)
                    for record in _RANKED.iter_unpack(ranking[: top * _RANKED.size])
                )
        # Pin the target and its history together before close can clear them.
        with self._inspector:
            (frame,) = self._snapshot(index, index + 1)
            active = dict(frame.items())
            if not active or top < 1:
                return ()
            state: dict[int, _Moments] = {}
            start = 0
            if frame.encoding == SPARSE_ORD_COUNT_U32 and index >= 128:
                # Retain one exact EMA checkpoint for nearby scrubs. Never truncate
                # the exponential tail or hold the live producer lock during a scan.
                start = index // 128 * 128
                if self._checkpoint_end > start:
                    self._checkpoint.clear()
                    self._checkpoint_end = 0
                prefix = self._snapshot(self._checkpoint_end, start)
                for i, past in enumerate(prefix, self._checkpoint_end):
                    _advance(self._checkpoint, i, past.items())
                self._checkpoint_end = start
                state = {
                    o: self._checkpoint[o] for o in active if o in self._checkpoint
                }
            history = self._snapshot(start, index)
        for i, frame in enumerate(history, start):
            if frame.encoding == DENSE_U32:
                # Inspect only the selected epoch's active ordinals.
                _advance(
                    state,
                    i,
                    ((o, _U32.unpack_from(frame.payload, o * 4)[0]) for o in active),
                )
            else:
                _advance(state, i, ((o, c) for o, c in frame.items() if o in active))

        def priority(o: int) -> tuple[float, int]:
            return _prior(state, o, index)[0] - active[o], o

        winners = heapq.nsmallest(top, active, key=priority)
        return tuple(
            self._spike(o, active[o], *_prior(state, o, index)) for o in winners
        )

    def _spike(self, ordinal: int, count: int, mean: float, square: float) -> Spike:
        delta = count - mean
        deviation = math.sqrt(max(0.0, square - mean**2))
        fn = self.functions[ordinal]
        start, stop = _pages(fn)
        return Spike(
            fn.symbol,
            self.modules[fn.module_index].name,
            fn.entry_va,
            fn.byte_size,
            count,
            mean,
            delta,
            delta / (deviation or 1.0),
            stop - start,
            ordinal,
        )

    def layout(
        self, rows: int, grouping: str = "cluster", *, end: int | None = None
    ) -> BandLayout:
        if grouping == "hot":
            # A subscription and its bulk GET share an anchor. Advance counts
            # only over new epochs when refreshing the ranking.
            with self._ranking:
                stop = len(self) if end is None else end
                key = (rows, stop)
                if key in self._hot:
                    return self._hot[key]
                if stop >= self._hot_end:
                    totals = _totals(
                        self._snapshot(self._hot_end, stop), self._hot_totals
                    )
                    self._hot_end = stop
                else:
                    totals = _totals(self._snapshot(end=stop))
                layout = _bands(self.modules, self.functions, rows, totals)
                if len(self._hot) == 8:
                    del self._hot[next(iter(self._hot))]
                self._hot[key] = layout
                return layout
        if grouping != "cluster":
            raise ValueError("grouping must be cluster or hot")
        with self._lock:
            if self._cluster is not None and len(self._cluster.row_labels) == rows:
                return self._cluster
        layout = _bands(self.modules, self.functions, rows, None)
        with self._lock:
            self._cluster = layout
        return layout

    def row_labels(
        self,
        rows: int,
        grouping: str = "cluster",
        *,
        symbols: SymbolMode = "raw",
    ) -> tuple[str, ...]:
        return self.layout(rows, grouping).labels(symbols)

    def waterfall(
        self,
        rows: int = 256,
        start: int = 0,
        end: int | None = None,
        grouping: str = "cluster",
        executor: ParallelChunkExecutor | None = None,
        *,
        layout: BandLayout | None = None,
    ) -> Matrix:
        frames = self._snapshot(start, end)
        if layout is None:
            layout = self.layout(rows, grouping, end=start + len(frames))
        if len(layout.row_labels) != rows:
            raise ValueError("mismatched layout height")
        if executor is None:
            return tuple(map(layout.column, frames))
        # Bound the number of futures even for long high-frequency captures.
        size = max(1, math.ceil(len(frames) / (executor.workers * 4)))

        def chunk(offset: int) -> Matrix:
            return tuple(map(layout.column, frames[offset : offset + size]))

        chunks = executor.map(chunk, range(0, len(frames), size))
        return tuple(column for part in chunks for column in part)

    def write(self, path: str | Path, encoding: int = SPARSE_ORD_COUNT_U32) -> None:
        _write(Path(path), self, self._snapshot(), encoding)

    @classmethod
    def open(cls, path: str | Path) -> ScopeArtifact:
        with Path(path).open("rb") as stream:
            mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            return _read(mapping)
        except ValueError:
            mapping.close()
            raise

    def close(self) -> None:
        with self._writer, self._inspector, self._ranking, self._lock:
            self._closed = True
            self._hot.clear()
            self._hot_totals.clear()
            self._checkpoint.clear()
            self._epochs.clear()
            self._state.clear()
            self._previous = {}
            # Any in-flight snapshot pins its mmap via its read-only memoryviews.
            # Dropping our reference lets the final reader release the mapping.
            self._mapping = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def _read(data: mmap.mmap) -> ScopeArtifact:
    if len(data) < PH_SCOPE_HEADER.size:
        raise ValueError("truncated header")
    (
        magic,
        version,
        flags,
        period,
        n,
        m,
        e,
        encoding,
        mo,
        fo,
        eo,
        po,
        ps,
        so,
        ss,
        arch,
        reserved,
    ) = PH_SCOPE_HEADER.unpack_from(data)
    if magic != b"PHSCOPE1" or version != 1 or any(reserved):
        raise ValueError("invalid v1 header")
    if encoding not in (DENSE_U32, SPARSE_ORD_COUNT_U32):
        raise ValueError("unknown epoch encoding")
    end = PH_SCOPE_HEADER.size
    for offset, size in sorted(
        (
            (mo, m * PH_SCOPE_MODULE_RECORD.size),
            (fo, n * PH_SCOPE_FUNCTION_RECORD.size),
            (eo, e * PH_SCOPE_EPOCH_META.size),
            (po, ps),
            (so, ss),
        )
    ):
        if offset % 64 or offset < end or offset + size > len(data):
            raise ValueError("misaligned, overlapping or truncated section")
        end = offset + size
    if ss == 0 or data[so] != 0 or data[so + ss - 1] != 0:
        raise ValueError("invalid string table")

    def string(offset: int) -> str:
        if offset >= ss:
            raise ValueError("invalid string offset")
        start = so + offset
        return data[start : data.find(b"\0", start, so + ss)].decode()

    modules = []
    for i in range(m):
        base, size, name, build, first, count = PH_SCOPE_MODULE_RECORD.unpack_from(
            data, mo + i * PH_SCOPE_MODULE_RECORD.size
        )
        if first + count > n:
            raise ValueError("module exceeds function table")
        modules.append(
            ModuleRecord(base, size, string(name), string(build), first, count)
        )
    functions = []
    for i in range(n):
        va, size, module, symbol, cluster = PH_SCOPE_FUNCTION_RECORD.unpack_from(
            data, fo + i * PH_SCOPE_FUNCTION_RECORD.size
        )
        functions.append(FunctionRecord(va, size, module, string(symbol), cluster))

    artifact = ScopeArtifact(
        modules, functions, epoch_period_ns=period, flags=flags, target_arch=arch
    )
    if artifact.modules != tuple(modules):
        raise ValueError("module range mismatch")
    artifact._mapping = data
    artifact.encoding = encoding
    # Validate all records before exporting views so a malformed file can
    # be closed immediately, even while a caller retains the exception.
    metadata = []
    stride = _U32.size if encoding == DENSE_U32 else _PAIR.size
    for i in range(e):
        meta = EpochMeta(
            *PH_SCOPE_EPOCH_META.unpack_from(data, eo + i * PH_SCOPE_EPOCH_META.size)
        )
        size = meta.record_count * stride
        if (
            meta.data_rel_offset + size > ps
            or not meta.active_functions <= meta.record_count <= n
            or (encoding == DENSE_U32 and meta.record_count != n)
            or (meta.top_spike_ordinal != _MAX_U32 and meta.top_spike_ordinal >= n)
            or not 0.0 <= meta.adjacent_cosine <= 1.0
            or not 0.0 <= meta.entropy_bits < math.inf
            or not 0.0 <= meta.top_spike_delta < math.inf
            or meta.reserved_f != 0
        ):
            raise ValueError("invalid epoch metadata")
        start = po + meta.data_rel_offset
        total = active = 0
        with memoryview(data) as raw, raw[start : start + size] as payload:
            if encoding == SPARSE_ORD_COUNT_U32:
                prior = -1
                for o, count in _PAIR.iter_unpack(payload):
                    if not prior < o < n:
                        raise ValueError("invalid sparse ordinal")
                    prior = o
                    total += count
                    active += bool(count)
            else:
                for (count,) in _U32.iter_unpack(payload):
                    total += count
                    active += bool(count)
        if active != meta.active_functions or total != meta.total_events:
            raise ValueError("epoch counts disagree with metadata")
        metadata.append(meta)
    view = memoryview(data)
    for meta in metadata:
        start = po + meta.data_rel_offset
        payload = view[start : start + meta.record_count * stride]
        artifact._epochs.append(_Epoch(meta, payload, encoding))
    return artifact


def _aligned(size: int) -> int:
    return (size + 63) & ~63


def _write(
    path: Path, artifact: ScopeArtifact, epochs: Sequence[_Epoch], encoding: int
) -> None:
    if encoding not in (DENSE_U32, SPARSE_ORD_COUNT_U32):
        raise ValueError("unknown epoch encoding")
    n, m, e = len(artifact.functions), len(artifact.modules), len(epochs)
    mo = PH_SCOPE_HEADER.size
    fo = _aligned(mo + m * PH_SCOPE_MODULE_RECORD.size)
    eo = _aligned(fo + n * PH_SCOPE_FUNCTION_RECORD.size)
    po = _aligned(eo + e * PH_SCOPE_EPOCH_META.size)
    strings = bytearray(b"\0")

    def string(value: str) -> int:
        if not value:
            return 0
        if "\0" in value:
            raise ValueError("NUL in symbol or module string")
        offset = len(strings)
        strings.extend(value.encode() + b"\0")
        return offset

    # Write a new file so saving a mapped trace to its own path never truncates
    # the backing pages in use by a reader.
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / path.name
        with temp.open("wb") as out:
            out.seek(mo)
            for mod in artifact.modules:
                out.write(
                    PH_SCOPE_MODULE_RECORD.pack(
                        mod.base_va,
                        mod.byte_size,
                        string(mod.name),
                        string(mod.build_id),
                        mod.first_func_ordinal,
                        mod.function_count,
                    )
                )
            out.seek(fo)
            for fn in artifact.functions:
                out.write(
                    PH_SCOPE_FUNCTION_RECORD.pack(
                        fn.entry_va,
                        fn.byte_size,
                        fn.module_index,
                        string(fn.symbol),
                        fn.cluster_id,
                    )
                )
            out.seek(po)
            metadata = bytearray()
            for frame in epochs:
                offset = out.tell() - po
                if frame.encoding == encoding:
                    out.write(frame.payload)
                elif encoding == DENSE_U32:
                    dense = bytearray(n * _U32.size)
                    for o, count in frame.items():
                        _U32.pack_into(dense, o * _U32.size, count)
                    out.write(dense)
                else:
                    for o, count in frame.items():
                        out.write(_PAIR.pack(o, count))
                length = out.tell() - po - offset
                records = length // (_U32.size if encoding == DENSE_U32 else _PAIR.size)
                meta = replace(frame.meta, data_rel_offset=offset, record_count=records)
                metadata.extend(PH_SCOPE_EPOCH_META.pack(*astuple(meta)))
            ps = out.tell() - po
            so = _aligned(po + ps)
            out.seek(so)
            out.write(strings)
            out.seek(eo)
            out.write(metadata)
            out.seek(0)
            out.write(
                PH_SCOPE_HEADER.pack(
                    b"PHSCOPE1",
                    1,
                    artifact.flags,
                    artifact.epoch_period_ns,
                    n,
                    m,
                    e,
                    encoding,
                    mo,
                    fo,
                    eo,
                    po,
                    ps,
                    so,
                    len(strings),
                    artifact.target_arch,
                    bytes(32),
                )
            )
        temp.replace(path)


@dataclass(frozen=True, slots=True)
class EpochSummary:
    duration_ns: int
    mean_active_pages_4k: float
    p95_active_pages_4k: float
    mean_scatter_ratio: float
    p95_scatter_ratio: float


def summarize(epochs: Sequence[EpochMeta]) -> EpochSummary:
    """Aggregate wall time and nearest-rank page and scatter percentiles."""
    if not epochs:
        return EpochSummary(0, 0, 0, 0, 0)
    n = len(epochs)
    rank = math.ceil(0.95 * n) - 1
    pages = sorted(meta.active_pages_4k for meta in epochs)
    ratios = sorted(meta.scatter_ratio for meta in epochs)
    duration = max(meta.start_ns + meta.duration_ns for meta in epochs) - min(
        meta.start_ns for meta in epochs
    )
    return EpochSummary(
        duration, sum(pages) / n, pages[rank], sum(ratios) / n, ratios[rank]
    )


@dataclass(frozen=True, slots=True)
class ScopeDiffReport:
    before: EpochSummary
    after: EpochSummary
    duration_delta_ns: int
    phase_delta_ns: dict[int, int]
    matched_functions: int
    row_labels: tuple[str, ...]
    before_matrix: Matrix
    after_matrix: Matrix
    row_labels_by_mode: Mapping[str, tuple[str, ...]] = MappingProxyType({})


def diff_phscope(
    before: ScopeArtifact,
    after: ScopeArtifact,
    *,
    rows: int = 256,
    grouping: str = "cluster",
    executor: ParallelChunkExecutor | None = None,
) -> ScopeDiffReport:
    """Align both runs to the union of function identities in baseline order."""
    if grouping not in ("cluster", "hot"):
        raise ValueError("grouping must be cluster or hot")
    modules = before.modules + after.modules
    functions = list(before.functions)
    symbols: dict[tuple[str, str | int], list[int]] = {}
    for o in reversed(range(len(functions))):
        fn = functions[o]
        symbols.setdefault(
            (before.modules[fn.module_index].name, fn.symbol or o), []
        ).append(o)
    alignment = []
    matched = 0
    for o, fn in enumerate(after.functions):
        names = symbols.get((after.modules[fn.module_index].name, fn.symbol or o))
        if names:
            alignment.append(names.pop())
            matched += 1
        else:
            alignment.append(len(functions))
            functions.append(
                replace(fn, module_index=fn.module_index + len(before.modules))
            )

    left, right = before._snapshot(), after._snapshot()
    totals = None
    if grouping == "hot":
        totals = _totals(left)
        for o, count in _totals(right).items():
            aligned = alignment[o]
            totals[aligned] = totals.get(aligned, 0) + count
    a = _bands(modules, functions, rows, totals)
    if isinstance(a._bands, tuple):
        after_bands = tuple(a._bands[o] for o in alignment)
        b = BandLayout(
            a.row_labels, after_bands, a._qualified_labels, a._signature_labels
        )
    else:
        hot = {i: a._bands[o] for i, o in enumerate(alignment) if o in a._bands}
        b = BandLayout(
            a.row_labels,
            MappingProxyType(hot),
            a._qualified_labels,
            a._signature_labels,
        )
    phase_delta: dict[int, int] = {}
    for frames, sign in ((left, -1), (right, 1)):
        for frame in frames:
            phase = frame.meta.phase_id
            phase_delta[phase] = (
                phase_delta.get(phase, 0) + sign * frame.meta.duration_ns
            )
    first = summarize([f.meta for f in left])
    second = summarize([f.meta for f in right])
    return ScopeDiffReport(
        first,
        second,
        second.duration_ns - first.duration_ns,
        phase_delta,
        matched,
        a.row_labels,
        before.waterfall(rows, end=len(left), executor=executor, layout=a),
        after.waterfall(rows, end=len(right), executor=executor, layout=b),
        MappingProxyType(a.labels_by_mode()),
    )


def generate_synthetic_phscope(
    path: str | Path | None = None,
    *,
    packed: bool = False,
    epochs: int = 240,
    functions: int = 512,
    encoding: int = SPARSE_ORD_COUNT_U32,
) -> ScopeArtifact:
    """Deterministic compiler workload with a single high-amplitude hitch."""
    if functions < 1 or epochs < 0:
        raise ValueError("expected positive function count and nonnegative epoch count")
    phases = ("Bootstrap", "LexParse", "Optimize", "Hitch", "CodeGen")
    base = 0x140000000
    stride = 64 if packed else 4096
    symbols = []
    for o in range(functions):
        phase = 5 * o // functions
        symbol = f"{phases[phase]}_{o:04d}"
        symbols.append(FunctionRecord(base + o * stride, 64, 0, symbol, phase))
    result = ScopeArtifact(
        [ModuleRecord(base, functions * stride, "compiler")],
        symbols,
        flags=1 << 4,
        target_arch=1,
    )
    for i in range(epochs):
        phase = i * 5 // epochs
        counts = {}
        for o, fn in enumerate(symbols):
            if fn.cluster_id == phase:
                pulse = math.sin(i * 0.08 + o * 0.4)
                counts[o] = int((1 + pulse) * 35) + 1 + (i * 7 + o * 13) % 17
            elif (i * 17 + o * 37) % 173 == 0:
                counts[o] = 1
        if i == 3 * epochs // 5:
            counts[min(functions - 1, math.ceil(3 * functions / 5))] = 50_000
        result.append_epoch(
            counts, phase_id=phase, duration_ns=8_000_000 if packed else 10_000_000
        )
    if path is not None:
        result.write(path, encoding)
    return result
