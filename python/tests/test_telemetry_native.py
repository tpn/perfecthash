# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Cross-check the native telemetry ABI with independent wire layouts."""

from __future__ import annotations

import sys
import sysconfig
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from struct import Struct, pack
from types import SimpleNamespace

import pytest

from perfecthash import _telemetry as telemetry
from perfecthash._telemetry import (
    INVALID_ORDINAL,
    MULTI_MODULE_64,
    SYNTHETIC,
    PerfDataEdge,
    TelemetryIndex,
    TelemetrySession,
    ingest_perf_data,
    start_linux_perf_capture,
)

requires_native = pytest.mark.skipif(
    telemetry.find_telemetry_library_path() is None,
    reason="PerfectHashTelemetry shared library not found",
)

_ENTRY = (0xFFFF_FFE0, 0x1_0000_0100, 0x7FFF_0000_1010, 0x7FFF_0000_1020)
_HEADER = Struct("<8sIIQIIIIQQQQQQII32s")
_EPOCH = Struct("<QQQIIIIffQIIff")


@pytest.mark.parametrize(
    ("platform", "name"),
    [
        ("linux", "libPerfectHashTelemetry.so"),
        ("darwin", "libPerfectHashTelemetry.dylib"),
        ("win32", "PerfectHashTelemetry.dll"),
    ],
)
def test_library_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str, name: str
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr("perfecthash.discovery.package_native_root", lambda: tmp_path)
    directory = tmp_path / ("bin" if platform == "win32" else "lib")
    directory.mkdir()
    library = directory / name
    library.touch()
    assert telemetry.find_telemetry_library_path() == library
    if platform == "linux":
        hook = directory / "libPerfectHashHookShim.so"
        icall = directory / "libPerfectHashIcallPgo.so"
        adapter = tmp_path / "bin" / "IcallPgoAdapter.c"
        adapter.parent.mkdir()
        for component in (hook, icall, adapter):
            component.touch()
        assert telemetry.find_hook_shim_path() == hook
        assert telemetry.find_icall_pgo_library_path() == icall
        assert telemetry.find_icall_pgo_adapter_path() == adapter
    else:
        assert telemetry.find_hook_shim_path() is None
        assert telemetry.find_icall_pgo_library_path() is None


@pytest.mark.parametrize("libdir", ["lib64", "lib/aarch64-linux-gnu"])
def test_unix_library_layouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, libdir: str
) -> None:
    package = tmp_path / "_native"
    prefix = tmp_path / "prefix"
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sysconfig, "get_config_var", lambda name: "aarch64-linux-gnu")
    monkeypatch.setattr("perfecthash.discovery.package_native_root", lambda: package)
    monkeypatch.setattr("perfecthash.discovery.install_prefixes", lambda: (prefix,))
    monkeypatch.setattr(telemetry, "source_checkout_root", lambda path: tmp_path)
    for directory in (
        tmp_path / "build-test" / libdir / "Release",
        prefix / libdir,
        package / "lib",
    ):
        directory.mkdir(parents=True)
        library = directory / "libPerfectHashTelemetry.so"
        library.touch()
        assert telemetry.find_telemetry_library_path() == library


@requires_native
def test_index_cache_and_ranges(tmp_path: Path) -> None:
    for expected in (False, True):
        with TelemetryIndex(
            _ENTRY,
            byte_sizes=[64, 8, 16, 20],
            module_indices=[0, 0, 1, 1],
            cache_dir=tmp_path,
            build_id="123abc",
        ) as index:
            assert index.cache_hit is expected
            assert index.lookup_batch(_ENTRY) == (0, 1, 2, 3)
            assert index.lookup(_ENTRY[0] + 1) == INVALID_ORDINAL
            assert index.resolve_containing_function(_ENTRY[0] + 63) == 0
            assert index.resolve_containing_function(_ENTRY[0] + 64) == INVALID_ORDINAL
            assert index.resolve_containing_function(_ENTRY[3]) == 3
            pcs = (va + 1 for va in _ENTRY)
            assert index.resolve_containing_batch(pcs) == [0, 1, 2, 3]
    # The same entry keys can acquire new extents from richer debug data.
    with TelemetryIndex(_ENTRY, cache_dir=tmp_path, build_id="123abc") as index:
        assert index.cache_hit
        assert index.resolve_containing_batch([_ENTRY[0] + 63]) == [INVALID_ORDINAL]
    (cached,) = tmp_path.glob("*.phtbl")
    with TelemetryIndex(_ENTRY, cache_dir=cached, build_id="123abc") as index:
        assert not index.cache_hit
        assert index.lookup(_ENTRY[0]) == 0
    cached.write_bytes(b"truncated")
    with TelemetryIndex(_ENTRY, cache_dir=tmp_path, build_id="123abc") as index:
        assert not index.cache_hit
        assert index.lookup_batch(_ENTRY) == (0, 1, 2, 3)


@requires_native
def test_containing_batch_ranges() -> None:
    last = (1 << 64) - 1
    with TelemetryIndex(
        (0x1FFFC, 0x20002, 0x30000, 0x33000, last - 2),
        byte_sizes=(0x2000, 16, 0x41000, 16, 8),
    ) as index:
        cases = {
            0x20000: 0,
            0x20002: 1,
            0x20012: 0,
            0x21FFB: 0,
            0x21FFC: INVALID_ORDINAL,
            0x33003: 3,
            0x33010: 2,
            0x70FFF: 2,
            0x71000: INVALID_ORDINAL,
            last: 4,
        }
        assert index.resolve_containing_batch(()) == []
        pcs = list(cases) * 27  # Cross a full batch and check its tail.
        assert index.resolve_containing_batch(pcs) == list(cases.values()) * 27
        for bad in (-1, 1 << 64):
            with pytest.raises(OverflowError):
                index.resolve_containing_batch((0, bad))
    with pytest.raises(RuntimeError, match="closed"):
        index.resolve_containing_batch(())


@requires_native
def test_containing_dense_and_overlapping() -> None:
    # A full page of labels, then a page with no starts. Three earlier
    # routines resume in turn, including one that starts on a prior page.
    entries = [0xFFF, *range(0x1000, 0x2000)]
    sizes = [0x2000, 0x1800, 0x1200, *([1] * 4094)]
    with TelemetryIndex(entries, byte_sizes=sizes) as index:
        pcs = range(0x1000, 0x3000)
        expected = [*range(1, 4097), *([2] * 0x201), *([1] * 0x5FF)]
        expected += [0] * 0x7FF + [INVALID_ORDINAL]
        assert index.resolve_containing_batch(pcs) == expected
        assert [index.resolve_containing_function(pc) for pc in pcs] == expected


@requires_native
def test_containing_batch_legacy_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    with TelemetryIndex([0x1FFC], byte_sizes=[8]) as index:
        resolve = index._lib.PhTelemetryResolveContainingFunction64

        def scalar(handle: object, pc: int) -> int:
            # A concurrent close must not invalidate a batch already in progress.
            index.close()
            return int(resolve(handle, pc))

        legacy = SimpleNamespace(PhTelemetryResolveContainingFunction64=scalar)
        monkeypatch.setattr(index, "_lib", legacy)
        pcs = [0x1FFC, 0x2003, 0x2004]
        assert index.resolve_containing_batch(pcs) == [0, 0, INVALID_ORDINAL]


@requires_native
def test_argument_checks_and_lifetimes() -> None:
    with pytest.raises(ValueError):
        TelemetryIndex(_ENTRY, symbols=["one"])
    with pytest.raises(ValueError):
        TelemetryIndex(_ENTRY, byte_sizes=[16])
    with pytest.raises(ValueError, match="NUL"):
        TelemetryIndex(_ENTRY, module_names=["bad\x00name"])
    with pytest.raises(OverflowError):
        TelemetryIndex([1 << 64])
    with TelemetryIndex(_ENTRY) as index:
        with pytest.raises(ValueError):
            TelemetrySession(index, buffers=1)
        session = TelemetrySession(index)
    with pytest.raises(RuntimeError, match="closed"):
        index.lookup(_ENTRY[0])
    with session:
        with pytest.raises(ValueError):
            session.push_va(-1)
        session.push_va(_ENTRY[2])
        session.rotate_epoch(0, 1)
        retired = session.poll_epoch()
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        session.push_batch(_ENTRY)
    assert retired and retired.counts == (0, 0, 1, 0)


@requires_native
@pytest.mark.parametrize("sparse", [False, True])
def test_retirement_and_wire_format(tmp_path: Path, sparse: bool) -> None:
    path = tmp_path / "epochs.phscope"
    with (
        TelemetryIndex(
            _ENTRY,
            byte_sizes=[64, 8, 16, 20],
            module_indices=[0, 0, 1, 1],
            module_names=["first", "second"],
            build_ids=["12", "34"],
            symbols=["start", "middle", "last", "café"],
        ) as index,
        TelemetrySession(
            index, buffers=2, epoch_period_ns=10, flags=SYNTHETIC | MULTI_MODULE_64
        ) as session,
    ):
        assert session.poll_epoch() is None
        events = [_ENTRY[0], _ENTRY[0], _ENTRY[2], _ENTRY[3], 0]
        session.push_batch(events)
        session.rotate_epoch(0, 9, 7)
        first = session.poll_epoch()
        assert first and first.counts == (2, 0, 1, 1)
        assert first.total_events == 4 and first.active_functions == 3
        assert first.active_pages_4k == 3 and first.ideal_packed_pages_4k == 1
        assert first.scatter_ratio == 3
        assert first.phase_id == 7 and first.entropy_bits == pytest.approx(1.5)
        assert first.top_spike_ordinal == 0 and first.top_spike_delta == 2
        session.rotate_epoch(10, 10)
        empty = session.poll_epoch(1)
        assert empty and empty.total_events == 0 and empty.scatter_ratio == 0
        assert empty.top_spike_ordinal == INVALID_ORDINAL
        session.push_batch(events)
        session.rotate_epoch(20, 11)
        last = session.poll_epoch(2)
        assert last and last.adjacent_cosine == pytest.approx(1.0)
        assert last.top_spike_delta == pytest.approx(2 - 2 * (2 / 61) * (59 / 61))
        assert session.top_spikes(2, 1) == ((0, last.top_spike_delta),)
        session.write_scope_file(path, sparse=sparse)

    data = path.read_bytes()
    header = _HEADER.unpack_from(data)
    assert header[:8] == (
        b"PHSCOPE1",
        1,
        SYNTHETIC | MULTI_MODULE_64,
        10,
        4,
        2,
        3,
        int(sparse),
    )
    modules, functions, epochs, payload, size, strings, length = header[8:15]
    assert all(x % 64 == 0 for x in (modules, functions, epochs, payload, strings))
    assert data[strings] == 0 and header[-1] == bytes(32)
    assert b"second\x00" in data[strings : strings + length]
    assert "café\x00".encode() in data[strings : strings + length]
    for i, expected in enumerate((first, empty, last)):
        meta = _EPOCH.unpack_from(data, epochs + i * _EPOCH.size)
        assert meta[:3] == (
            expected.start_ns,
            expected.duration_ns,
            expected.total_events,
        )
        assert meta[11] == expected.top_spike_ordinal
        assert meta[12] == expected.top_spike_delta
        offset, records = meta[9:11]
        entries = data[payload : payload + size]
        if sparse:
            assert records == expected.active_functions
            assert [
                Struct("<II").unpack_from(entries, offset + j * 8)
                for j in range(records)
            ] == [(j, count) for j, count in enumerate(expected.counts) if count]
        else:
            assert records == len(_ENTRY)
            assert Struct("<4I").unpack_from(entries, offset) == expected.counts


@requires_native
def test_shared_index_and_concurrent_producers() -> None:
    if sysconfig.get_config_var("Py_GIL_DISABLED") and sys._xoptions.get("gil") == "0":
        assert not getattr(sys, "_is_gil_enabled", lambda: True)()

    workers = 16
    ready = threading.Barrier(workers + 1, timeout=30)
    queries = (*_ENTRY, 0) * 257
    interiors = tuple(va + 1 for va in queries)
    expected = (0, 1, 2, 3, INVALID_ORDINAL) * 257
    with TelemetryIndex(_ENTRY) as index, TelemetrySession(index, buffers=8) as session:

        def produce(worker: int) -> int:
            ready.wait()
            for _ in range(5):
                assert index.lookup_batch(queries) == expected
                assert index.resolve_containing_batch(interiors) == list(expected)
                session.push_batch(queries)
            session.push_va(_ENTRY[worker % 4])
            return threading.get_native_id()

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(produce, i) for i in range(workers)]
            ready.wait()
            for i in range(8):
                session.rotate_epoch(i, 1)
            assert len({future.result() for future in futures}) == workers
        session.rotate_epoch(8, 1)
        totals = [0] * len(_ENTRY)
        for i in range(9):
            view = session.poll_epoch(i)
            assert view is not None
            for j, count in enumerate(view.counts):
                totals[j] += count
        assert totals == [workers * 5 * 257 + workers // 4] * len(_ENTRY)


@requires_native
def test_perf_edge_batch(tmp_path: Path) -> None:
    path = tmp_path / "perf.data"
    # Regular perf_file_header, one perf_event_attr and two branch stacks.
    records = b"".join(
        pack("<IHHQQQQQ", 9, 2, 48, time, 1, _ENTRY[0] + 3, _ENTRY[2], missed)
        for time, missed in ((100, 0), (110, 1))
    )
    header = pack("<8s6Q48x", b"PERFILE2", 104, 96, 104, 96, 200, len(records))
    attr = pack("<II16xQ40xQ16x", 0, 80, (1 << 11) | (1 << 2), 17)
    path.write_bytes(header + attr + records)
    with (
        TelemetryIndex(_ENTRY) as index,
        TelemetrySession(index, epoch_period_ns=10) as session,
    ):
        if sys.platform != "linux":
            with pytest.raises(NotImplementedError):
                ingest_perf_data(session, path)
            with pytest.raises(NotImplementedError):
                start_linux_perf_capture(session)
            return
        with pytest.raises(ValueError):
            start_linux_perf_capture(session, sample_period=0)
        edges = ingest_perf_data(session, path, workers=2)
        for i in range(2):
            view = session.poll_epoch(i)
            assert view and view.counts == (0, 0, 1, 0)
        path.write_bytes(b"bad image")
        with pytest.raises(ValueError):
            ingest_perf_data(session, path)
    assert len(edges) == 1
    assert tuple(edges) == (PerfDataEdge(0, 3, 2, 0, 2, 1),)
