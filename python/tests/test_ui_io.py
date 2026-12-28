# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from perfecthash._freethreading import ParallelChunkExecutor
from perfecthash.ui.phscope_io import (
    DENSE_U32,
    SPARSE_ORD_COUNT_U32,
    FunctionRecord,
    ModuleRecord,
    ScopeArtifact,
    compute_epoch_metrics,
    diff_phscope,
    generate_synthetic_phscope,
)


def _trace() -> ScopeArtifact:
    return ScopeArtifact(
        [ModuleRecord(0, 16384, "exe", "id"), ModuleRecord(16384, 4096, "lib")],
        [
            FunctionRecord(4095, 2, 0, "cross"),
            FunctionRecord(4112, 0, 0, "same"),
            FunctionRecord(16384, 4096, 1, "λ", 1),
        ],
        flags=10,
        target_arch=2,
    )


@pytest.mark.parametrize("encoding", [DENSE_U32, SPARSE_ORD_COUNT_U32])
def test_v1_wire_bytes_and_transcoding(tmp_path: Path, encoding: int) -> None:
    trace = _trace()
    trace.append_epoch({2: 7, 0: 7}, phase_id=4)
    trace.append_epoch({})
    path = tmp_path / "a.phscope"
    trace.write(path, encoding)
    # A fixture built without the codec catches stride, alignment and offset bugs
    # that would go unnoticed in a round-trip test.
    strings = b"\0exe\0id\0lib\0cross\0same\0" + "λ".encode() + b"\0"
    dense = encoding == DENSE_U32
    payload = (
        struct.pack("<6I", 7, 0, 7, 0, 0, 0)
        if dense
        else struct.pack("<4I", 0, 7, 2, 7)
    )
    expected = bytearray(576)
    struct.pack_into(
        "<8sIIQIIIIQQQQQQII32s",
        expected,
        0,
        b"PHSCOPE1",
        1,
        10,
        10_000_000,
        3,
        2,
        2,
        encoding,
        128,
        192,
        320,
        512,
        len(payload),
        576,
        len(strings),
        2,
        bytes(32),
    )
    struct.pack_into("<QQIIII", expected, 128, 0, 16384, 1, 5, 0, 2)
    struct.pack_into("<QQIIII", expected, 160, 16384, 4096, 8, 0, 2, 1)
    struct.pack_into("<QIIII", expected, 192, 4095, 2, 0, 12, 0)
    struct.pack_into("<QIIII", expected, 216, 4112, 0, 0, 18, 0)
    struct.pack_into("<QIIII", expected, 240, 16384, 4096, 1, 23, 1)
    struct.pack_into(
        "<QQQIIIIffQIIff",
        expected,
        320,
        0,
        10_000_000,
        14,
        2,
        3,
        2,
        4,
        0,
        1,
        0,
        3 if dense else 2,
        0,
        7,
        0,
    )
    struct.pack_into(
        "<QQQIIIIffQIIff",
        expected,
        392,
        10_000_000,
        10_000_000,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        12 if dense else 16,
        3 if dense else 0,
        0xFFFFFFFF,
        0,
        0,
    )
    expected[512 : 512 + len(payload)] = payload
    assert path.read_bytes() == expected + strings
    second = tmp_path / "b.phscope"
    with ScopeArtifact.open(path) as mapped:
        (frame,) = mapped._snapshot(0, 1)
        assert isinstance(frame.payload, memoryview) and frame.payload.readonly
        assert mapped.functions == trace.functions
        assert mapped.modules == trace.modules
        assert mapped.meta(0).scatter_ratio == 1.5
        assert mapped.counts(0) == {0: 7, 2: 7}
        assert mapped.counts(1) == {}
        assert mapped.spikes(0)[0].pages_4k == 2
        with pytest.raises(ValueError, match="read-only"):
            mapped.append_epoch({})
        mapped.write(second, 1 - encoding)
    # An in-flight operation still owns a valid view after close().
    assert dict(frame.items()) == {0: 7, 2: 7}
    with pytest.raises(ValueError, match="closed"):
        mapped.counts(0)
    with ScopeArtifact.open(second) as other:
        assert other.encoding == 1 - encoding
        assert other.waterfall(2) == trace.waterfall(2)


@pytest.mark.parametrize(
    ("offset", "value"),
    [
        (0, 0),  # magic
        (8, 2),  # version
        (36, 7),  # encoding
        (40, 129),  # unaligned
        (48, 128),  # overlap
        (64, 0xFFFFF000),  # truncated data section
        (92, 3),  # unknown target architecture
        (192 + 16, 0xFFFF),  # invalid symbol
        (320 + 24, 4),  # too many active functions
        (320 + 44, 0x7FC00000),  # NaN entropy
        (320 + 48, 100),  # payload offset
        (320 + 56, 4),  # record count
        (448, 3),  # out-of-bounds ordinal
        (456, 0),  # duplicate ordinal
    ],
)
def test_invalid_binary(tmp_path: Path, offset: int, value: int) -> None:
    trace = _trace()
    trace.append_epoch([1, 2, 3])
    path = tmp_path / "bad.phscope"
    trace.write(path)
    data = bytearray(path.read_bytes())
    struct.pack_into("<I", data, offset, value)
    path.write_bytes(data)
    with pytest.raises(ValueError):
        ScopeArtifact.open(path)


def test_nonempty_cosine_sparse_ema_and_inspector(tmp_path: Path) -> None:
    trace = _trace()
    trace.append_epoch([61, 61, 0])
    trace.append_epoch({})
    trace.append_epoch({0: 10, 1: 12})
    assert trace.meta(0).active_pages_4k == 2
    assert trace.meta(0).ideal_packed_pages_4k == 1
    assert trace.meta(0).entropy_bits == 1
    assert trace.meta(1).adjacent_cosine == 0
    assert trace.meta(1).scatter_ratio == 0
    assert trace.meta(2).adjacent_cosine == pytest.approx(
        22 / (2 * (10**2 + 12**2)) ** 0.5
    )
    mean = 2 * (1 - 2 / 61)
    assert trace.meta(2).top_spike_delta == pytest.approx(12 - mean)
    (top,) = trace.spikes(2, top=1)
    assert top.ordinal == trace.meta(2).top_spike_ordinal == 1
    assert top.prior_ema == pytest.approx(mean)
    assert top.delta == pytest.approx(12 - mean)
    assert top.pages_4k == 1
    assert top.sigma == pytest.approx((12 - mean) / (61 * mean - mean**2) ** 0.5)
    path = tmp_path / "ema.phscope"
    trace.write(path)
    with ScopeArtifact.open(path) as replay:
        assert replay.spikes(2) == trace.spikes(2)
    empty = compute_epoch_metrics([], [])
    assert empty.active_functions == empty.ideal_packed_pages_4k == 0
    with pytest.raises(ValueError):
        trace.append_epoch({0: 2**32})
    with pytest.raises(ValueError):
        trace.append_epoch([0])
    for index in (-1, len(trace)):
        with pytest.raises(IndexError):
            trace.spikes(index)
        with pytest.raises(IndexError):
            trace.meta(index)
        with pytest.raises(IndexError):
            trace.counts(index)
    assert len(trace) == 3


def test_nested_page_intervals_ema_and_va_bands() -> None:
    functions = [
        FunctionRecord(8192, 8, 0, "inner"),
        FunctionRecord(0, 16384, 0, "outer"),
        FunctionRecord(32768, 0, 0, "single"),
    ]
    meta = compute_epoch_metrics(functions, [1, 1, 1], prior_ema={0: 0.2, 2: 0.3})
    assert meta.active_pages_4k == meta.ideal_packed_pages_4k == 5
    assert meta.top_spike_ordinal == 1
    trace = ScopeArtifact([ModuleRecord(0, 65536, "exe")], functions)
    trace.append_epoch([8, 9, 10])
    assert trace.waterfall(3) == ((9, 8, 10),)
    assert trace.waterfall(2) == ((17, 10),)
    layout = trace.layout(1, "hot")
    trace.append_epoch([100, 0, 0])
    assert trace.waterfall(1, layout=layout) == ((10,), (0,))
    assert trace.waterfall(1, grouping="hot") == ((8,), (100,))
    assert trace.layout(1, "hot", end=1) == layout


@pytest.mark.parametrize("grouping", ["hot", "cluster"])
def test_diff_relinks_by_symbol_and_module(grouping: str) -> None:
    before = _trace()
    after = ScopeArtifact(before.modules, [before.functions[i] for i in (1, 0, 2)])
    before.append_epoch([4, 9, 1], duration_ns=100)
    after.append_epoch([9, 4, 1], duration_ns=70)
    report = diff_phscope(before, after, rows=3, grouping=grouping)
    assert report.matched_functions == 3
    assert report.before_matrix == report.after_matrix
    assert report.duration_delta_ns == -30
    assert report.phase_delta_ns == {0: -30}


def test_synthetic_hitch_and_relink() -> None:
    with ParallelChunkExecutor(4) as executor:
        a = generate_synthetic_phscope(epochs=50)
        b = generate_synthetic_phscope(epochs=50, packed=True)
        assert max(range(len(a)), key=lambda i: a.meta(i).top_spike_delta) == 30
        assert a.spikes(30)[0].symbol.startswith("Hitch")
        report = diff_phscope(a, b, executor=executor)
        assert report.before_matrix == report.after_matrix
        assert report.before.mean_active_pages_4k > report.after.mean_active_pages_4k
        assert report.before.p95_scatter_ratio > report.after.p95_scatter_ratio


def test_concurrent_writers_mmap_and_reducers(tmp_path: Path) -> None:
    workers = 16
    barrier = Barrier(workers)
    path = tmp_path / "parallel.phscope"
    trace = generate_synthetic_phscope(epochs=16)
    trace.write(path)
    with (
        ScopeArtifact.open(path) as mapped,
        ParallelChunkExecutor(workers) as reducers,
        ThreadPoolExecutor(workers) as pool,
    ):

        def exercise(worker: int) -> int:
            barrier.wait(timeout=30)
            seq = trace.append_epoch([worker + 1] * 512, executor=reducers)
            assert trace.meta(seq).total_events == 512 * (worker + 1)
            assert mapped.spikes(worker) == trace.spikes(worker)
            assert mapped.waterfall(128, executor=reducers) == trace.waterfall(
                128, end=16
            )
            return seq

        assert sorted(pool.map(exercise, range(workers))) == list(range(16, 32))


def test_diff_unnamed_ordinal_and_added_symbol() -> None:
    before = ScopeArtifact(
        [ModuleRecord(0, 100, "a")],
        [FunctionRecord(0, 16, 0, ""), FunctionRecord(16, 16, 0, "")],
    )
    after = ScopeArtifact(
        before.modules, [FunctionRecord(0, 16, 0, "new"), before.functions[1]]
    )
    before.append_epoch([1, 2])
    after.append_epoch([3, 4])
    report = diff_phscope(before, after, rows=3)
    assert report.matched_functions == 1
    assert report.before_matrix == ((1, 2, 0),)
    assert report.after_matrix == ((0, 4, 3),)


def test_exact_spike_history_when_scrubbing(tmp_path: Path) -> None:
    # The old hitch has a small but nonzero influence even after 256 epochs.
    trace = _trace()
    trace.append_epoch([900_000, 0, 3])
    for i in range(400):
        trace.append_epoch([25, i % 3, 0])
    dense = tmp_path / "dense.phscope"
    trace.write(dense, DENSE_U32)
    sparse = tmp_path / "sparse.phscope"
    trace.write(sparse)
    with (
        ScopeArtifact.open(dense) as reference,
        ScopeArtifact.open(sparse) as replay,
        ThreadPoolExecutor(4) as readers,
    ):
        indices = [129, 239, 256, 388, 290, 100, 130, 399]
        expected = [reference.spikes(i) for i in indices]
        assert list(readers.map(trace.spikes, indices)) == expected
        assert list(readers.map(replay.spikes, indices)) == expected
        assert trace.layout(2, "hot", end=130) is trace.layout(2, "hot", end=130)
        assert trace.layout(2, "hot") == replay.layout(2, "hot")
        assert trace.layout(1, "hot", end=10) == reference.layout(1, "hot", end=10)


def test_band_label_and_empty_module(tmp_path: Path) -> None:
    trace = _trace()
    filtered = ScopeArtifact(trace.modules, trace.functions[:1])
    path = tmp_path / "filtered.phscope"
    filtered.write(path)
    with ScopeArtifact.open(path) as mapped:
        assert mapped.modules[1].function_count == 0
        assert mapped.modules[1].first_func_ordinal <= len(mapped.functions)
    trace.append_epoch({1: 21})
    assert trace.waterfall(2) == ((21, 0),)
    assert trace.row_labels(2)[0] == "exe · cluster 0 · 2 functions"
    assert trace.row_labels(1) == ("exe … lib · 3 functions",)


@pytest.mark.parametrize("encoding", [DENSE_U32, SPARSE_ORD_COUNT_U32])
@pytest.mark.parametrize("field", [16, 24])
def test_invalid_totals(tmp_path: Path, encoding: int, field: int) -> None:
    trace = _trace()
    trace.append_epoch([3, 0, 1])
    path = tmp_path / "invalid.phscope"
    trace.write(path, encoding)
    data = bytearray(path.read_bytes())
    struct.pack_into("<I", data, 320 + field, 1)
    path.write_bytes(data)
    with pytest.raises(ValueError, match="counts disagree"):
        ScopeArtifact.open(path)


def test_parallel_ranking_is_exact() -> None:
    trace = generate_synthetic_phscope(epochs=0, functions=512)
    with ParallelChunkExecutor(16) as pool:
        for index in range(4):
            trace.append_epoch([(i + index) % 40 for i in range(512)], executor=pool)
            # Requesting >25 recomputes over the capture without using the cache.
            assert trace.spikes(index) == trace.spikes(index, 26)[:25]
            assert trace.spikes(index)[0].ordinal == trace.meta(index).top_spike_ordinal


def test_close_during_inspection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from threading import Event

    from perfecthash.ui.phscope_io import _Epoch

    path = tmp_path / "close.phscope"
    trace = generate_synthetic_phscope(path, epochs=132, functions=32)
    with ScopeArtifact.open(path) as mapped, ThreadPoolExecutor(2) as pool:
        snapshot = mapped._snapshot
        started = Event()

        def close() -> None:
            started.set()
            mapped.close()

        def select(start: int = 0, end: int | None = None) -> tuple[_Epoch, ...]:
            result = snapshot(start, end)
            if start == 130:
                # The target was selected, but its EMA history is still needed.
                closing = pool.submit(close)
                assert started.wait(5)
                with pytest.raises(TimeoutError):
                    closing.result(timeout=0.05)
            return result

        monkeypatch.setattr(mapped, "_snapshot", select)
        assert pool.submit(mapped.spikes, 130).result(timeout=5) == trace.spikes(130)
    with pytest.raises(ValueError, match="closed"):
        mapped.spikes(130)


def test_paused_click_after_ring_wrap(monkeypatch: pytest.MonkeyPatch) -> None:
    from perfecthash.ui import phscope_io

    trace = _trace()
    for i in range(300):
        trace.append_epoch([i, i % 5, 3])
    expected = {i: trace.spikes(i, 26) for i in (299, 255, 127, 1)}
    for _ in range(2049):
        trace.append_epoch({0: 1})

    def no_scan(*args: object) -> None:
        pytest.fail("paused live inspection replayed the EMA history")

    monkeypatch.setattr(phscope_io, "_advance", no_scan)
    for index, spikes in expected.items():
        assert trace.spikes(index) == spikes
        assert trace.spikes(index, 1) == spikes[:1]
