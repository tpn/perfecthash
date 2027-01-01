# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Cross-check the native telemetry ABI with independent wire layouts."""

from __future__ import annotations

import os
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
    DURATION_RDTSC,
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
def test_page_cache_rebuilds_ranges_from_current_sizes(tmp_path: Path) -> None:
    entries = (0x1FF0, 0x4FF0, 0x8000, 0x8020)
    pcs = (0x2000, 0x5000, 0x8028, 0x8030, 0x8040)
    miss = INVALID_ORDINAL

    def check(sizes: tuple[int, ...], expected: list[int], *, hit: bool = True) -> None:
        with TelemetryIndex(
            entries, byte_sizes=sizes, cache_dir=tmp_path, build_id="ranges"
        ) as index:
            assert index.cache_hit is hit
            assert index.lookup_batch(entries) == tuple(range(len(entries)))
            assert index.resolve_containing_batch(pcs) == expected
            assert [index.resolve_containing_function(pc) for pc in pcs] == expected

    check((32, 16, 16, 16), [0, miss, 3, miss, miss], hit=False)
    (pilot,) = tmp_path.glob("*.ph4k")
    original = pilot.read_bytes()
    # A new enclosing range on an existing page needs no new pilot.
    os.utime(pilot, (1_000_000_000, 1_000_000_000))
    stamp = pilot.stat().st_mtime_ns
    check((32, 16, 64, 16), [0, miss, 3, 2, miss])
    assert pilot.stat().st_mtime_ns == stamp

    # Swap two occupied pages while preserving the key count and entry VAs.
    sizes = (16, 32, 64, 32)
    expected = [miss, 1, 3, 3, miss]
    check(sizes, expected)
    updated = pilot.read_bytes()
    assert updated != original
    for damaged in (original, b"short", updated[:-1] + bytes([updated[-1] ^ 1])):
        pilot.write_bytes(damaged)
        check(sizes, expected)
        assert pilot.read_bytes() not in (original, damaged)
    pilot.unlink()
    check(sizes, expected)
    assert pilot.is_file()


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
@pytest.mark.parametrize("per_bin", [15, 16])
def test_dense_page_bins(per_bin: int) -> None:
    # A missing first bin tests carry. Empty interior bins must retain
    # a valid predecessor. A sixteenth start must fall back to the full slice.
    entries = [0xFFF]
    for bucket in (1, 3, 6, 7):
        entries.extend(0x1000 + 512 * bucket + 8 * i for i in range(per_bin))
    sizes = [0x1001] + [4] * (len(entries) - 1)
    pcs = range(0x1000, 0x2000)
    expected = [0] * len(pcs)
    for ordinal, entry in enumerate(entries[1:], 1):
        start = entry - pcs.start
        expected[start : start + 4] = [ordinal] * 4
    with TelemetryIndex(entries, byte_sizes=sizes) as index:
        assert index.resolve_containing_batch(pcs) == expected
        assert [index.resolve_containing_function(pc) for pc in pcs] == expected


@requires_native
def test_dense_page_predecessor() -> None:
    # The function at 0x1240 crosses an empty bin and ends just before
    # the first start in the next bin. No earlier page supplies a carry.
    entries = [base + 8 * i for base in (0x1000, 0x1200) for i in range(9)]
    entries.append(0x1610)
    sizes = [4] * 17 + [0x3D0, 4]
    pcs = [0x1244, 0x1400, 0x1608, 0x160F, 0x1610, 0x1614]
    expected = [17, 17, 17, 17, 18, INVALID_ORDINAL]
    with TelemetryIndex(entries, byte_sizes=sizes) as index:
        assert index.resolve_containing_batch(pcs) == expected
        assert [index.resolve_containing_function(pc) for pc in pcs] == expected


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
        for flags in (-1, 1 << 32, SYNTHETIC | (1 << 32)):
            with pytest.raises(ValueError, match="uint32"):
                TelemetrySession(index, flags=flags)
        for flags in (1 << 7, SYNTHETIC | (1 << 31)):
            with pytest.raises(ValueError, match="unknown scope flags"):
                TelemetrySession(index, flags=flags)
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
            index, buffers=2, epoch_period_ns=10, flags=SYNTHETIC | DURATION_RDTSC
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
        SYNTHETIC | DURATION_RDTSC | MULTI_MODULE_64,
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


def _check_page_faults() -> None:
    import ctypes as ct

    width = ct.c_size_t.in_dll(ct.CDLL(None), "PhFailPageWidth")
    # 16 disjoint 63-page ranges and a short final entry occupy 1009 pages.
    entries = [i << 18 for i in range(1, 18)]
    sizes = [63 << 12] * 16 + [16]
    end = entries[0] + sizes[0]
    pcs = [entries[0], end - 1, end, entries[-1], entries[-1] + 16]
    expected = [0, 0, INVALID_ORDINAL, 16, INVALID_ORDINAL]
    for size in (4, 8):  # Slot map, then 64-bit page keys.
        width.value = size
        with TelemetryIndex(entries, byte_sizes=sizes) as index:
            assert width.value == 0  # The one-shot failure fired.
            assert index.lookup_batch(entries) == tuple(range(len(entries)))
            assert index.lookup(end - 1) == INVALID_ORDINAL
            assert [index.resolve_containing_function(pc) for pc in pcs] == expected
            assert index.resolve_containing_batch(pcs * 53) == expected * 53


@requires_native
@pytest.mark.skipif(sys.platform != "linux", reason="requires ELF interposition")
def test_optional_page_allocations(tmp_path: Path) -> None:
    import platform
    import shutil
    import subprocess

    cc = shutil.which("cc")
    if not cc or platform.libc_ver()[0] != "glibc" or os.getenv("LD_PRELOAD"):
        pytest.skip("requires cc and glibc without an existing preload")
    shim = tmp_path / "fail.so"
    source = """/*++
Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:
    FailPageAllocation.c

Abstract:
    Fail one optional page allocation on the calling thread.
--*/
#include <stddef.h>

extern
void *
__libc_calloc(
    size_t Count,
    size_t Size
    );

_Thread_local size_t PhFailPageWidth;

void *
calloc(
    size_t Count,
    size_t Size
    )
{
    if (Count == 1009 && Size && Size == PhFailPageWidth) {
        PhFailPageWidth = 0;
        return NULL;
    }
    return __libc_calloc(Count, Size);
}
"""
    subprocess.run(
        [cc, "-std=c11", "-shared", "-fPIC", "-x", "c", "-", "-o", shim],
        input=source,
        text=True,
        check=True,
    )
    # LD_PRELOAD splits paths at spaces and colons. Load from the temporary
    # directory, then restore the caller's directory for relative SDK paths.
    tests = str(Path(__file__).resolve().parent)
    script = (
        "import os, sys; os.chdir(sys.argv[1]); sys.path[:] = sys.argv[2:]; "
        "from test_telemetry_native import _check_page_faults; _check_page_faults()"
    )
    subprocess.run(
        [sys.executable, "-c", script, os.getcwd(), tests, *sys.path],
        cwd=tmp_path,
        env={**os.environ, "LD_PRELOAD": "./fail.so"},
        check=True,
    )
