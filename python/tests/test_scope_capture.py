# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import mmap
import os
import shutil
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path
from queue import SimpleQueue
from threading import Event
from unittest.mock import Mock

import pytest

from perfecthash import _telemetry as native
from perfecthash.scope import capture, perf, symbols
from perfecthash.scope.capture import Options, Phases, Window
from perfecthash.scope.live import Display
from perfecthash.ui.phscope_io import FunctionRecord, ModuleRecord, ScopeArtifact


def test_phases_ignore_empty_epochs() -> None:
    phases = Phases()
    assert phases.observe(Counter()) == 0
    assert phases.observe(Counter({1: 4, 2: 8})) == 0
    assert phases.observe(Counter()) == 0
    assert phases.observe(Counter({1: 2, 2: 4})) == 0
    assert phases.observe(Counter({1: 20})) == 1


def test_filter_negotiation(monkeypatch: pytest.MonkeyPatch) -> None:
    event = Mock()
    acquire = Mock(side_effect=[OSError(), event, OSError(), OSError(), event])
    monkeypatch.setattr(perf, "_open", acquire)
    assert perf.prepare("auto") == ("lbr-any", event)
    assert perf.prepare("auto") == ("pmu", event)
    assert [c.args[1] for c in acquire.call_args_list] == [
        "lbr",
        "lbr-any",
        "lbr",
        "lbr-any",
        "pmu",
    ]
    acquire.side_effect = OSError("denied")
    with pytest.raises(OSError, match="denied"):
        perf.prepare("lbr")
    assert acquire.call_args.args == (0, "lbr-any")


def test_kernel_record_layouts() -> None:
    source = object.__new__(perf.Perf)
    source.source = "lbr"
    source.lost = 0
    sample = struct.pack("=IHHQQQ", 9, 0, 80, 0x4000, 100, 2)
    sample += struct.pack("=6Q", 1, 2, 0, 3, 4, 0)
    lost = struct.pack("=IHHQQ", 2, 0, 24, 90, 7)
    assert list(source.decode(lost + sample)) == [(100, (2, 4))]
    assert source.lost == 7
    with pytest.raises(ValueError):
        list(source.decode(sample[:-1]))
    source.source = "pmu"
    ip = struct.pack("=IHHQQ", 9, 0, 24, 0xA000, 40)
    assert list(source.decode(ip)) == [(40, (0xA000,))]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux perf ring")
def test_wrapped_ring_and_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    with mmap.mmap(-1, mmap.PAGESIZE + perf._CAPACITY) as ring:
        monkeypatch.setattr(perf, "_open", lambda tid, source, on_exec: ring)
        ring[-2:] = b"ab"
        ring[mmap.PAGESIZE : mmap.PAGESIZE + 3] = b"cde"
        struct.pack_into("=QQ", ring, 1024, perf._CAPACITY + 3, perf._CAPACITY - 2)
        reader = perf.Perf(os.getpid(), "pmu")
        assert reader._read(ring) == b"abcde"
        assert reader._read(ring) == b""
        assert struct.unpack_from("=Q", ring, 1032) == (perf._CAPACITY + 3,)


@pytest.mark.skipif(native.find_telemetry_library_path() is None, reason="native index")
def test_ordered_retirement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    table = symbols.Symbols(
        (ModuleRecord(4096, 4096, "app", "test"),),
        (FunctionRecord(4100, 16, 0, "a"), FunctionRecord(4140, 16, 0, "b")),
        1,
        (4096,),
        (0,),
        (0,),
    )
    monkeypatch.setattr(symbols, "resolve", lambda maps, workers: table)
    monkeypatch.setenv("PERFECTHASH_CACHE_DIR", str(tmp_path))
    stream: capture.Stream = SimpleQueue()
    for i, addresses in enumerate([(4100, 4101, 4101, 0, 4120), (), (4142,)]):
        stream.put(Window(i * 10000000, 10000000, addresses))
    stream.put(None)
    output = tmp_path / "trace.phscope"
    assert (
        capture._consume(
            stream,
            Event(),
            (),
            native.LBR_SAMPLED,
            Options(save=output),
            Display("both", port=0, workers=2),
        )
        == 4
    )
    with ScopeArtifact.open(output) as trace:
        assert trace.counts(0) == {0: 3}
        assert trace.counts(1) == {}
        assert trace.counts(2) == {1: 1}
        assert [trace.meta(i).phase_id for i in range(3)] == [0, 0, 1]
        assert trace.meta(2).start_ns == 20000000


def test_hook_shim_parity(tmp_path: Path) -> None:
    shim = native.find_hook_shim_path()
    compiler = shutil.which("cc")
    root = Path(__file__).resolve().parents[2]
    source = root / "tests/PhTelemetry/HookTests.c"
    if shim is None or not compiler or not source.is_file():
        pytest.skip("requires Linux hook shim, C compiler and native test source")
    program = tmp_path / "instrumented"
    subprocess.run(
        [
            compiler,
            "-O1",
            "-finstrument-functions",
            "-pthread",
            "-I",
            str(root / "include"),
            str(source),
            str(shim),
            "-o",
            str(program),
        ],
        check=True,
    )
    path = tmp_path / "hook.phscope"
    assert (
        capture.capture(Options("hook", save=path), Display(), command=[str(program)])
        == 0
    )
    with ScopeArtifact.open(path) as trace:
        assert trace.flags & native.EXACT_HOOK
        assert len(trace) == 1 and trace.meta(0).total_events == 80011
        values = {trace.functions[o].symbol: n for o, n in trace.counts(0).items()}
        assert values["HookTarget"] == 40001


def test_executable_mappings_outlive_target() -> None:
    reader = object.__new__(perf.Perf)
    reader._startup = []
    path = b"/usr/lib/lib sample.so\x00"
    record = struct.pack(
        "=IHHIIQQQ", 1, 2, 40 + len(path), 32, 32, 0x7000, 4096, 0x1000
    )
    assert not list(reader.decode(record + path))
    assert reader.images() == (
        symbols.Mapping(Path("/usr/lib/lib sample.so"), 0x7000, 4096),
    )
    assert reader.images() == ()


@pytest.mark.skipif(
    sys.platform != "linux" or native.find_telemetry_library_path() is None,
    reason="Linux perf and native index",
)
def test_short_native_child(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PERFECTHASH_CACHE_DIR", str(tmp_path))
    try:
        _, reservation = perf.prepare("auto")
        reservation.close()
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"perf unavailable: {exc}")
    path = tmp_path / "exit.phscope"
    code = capture.capture(
        Options(save=path), Display(), command=["/bin/sh", "-c", "exit 17"]
    )
    assert code == 17
    with ScopeArtifact.open(path) as trace:
        assert len(trace) > 0
        assert any(m.name == Path("/bin/sh").resolve().name for m in trace.modules)
        assert trace.flags & (native.LBR_SAMPLED | native.PMU_IP_SAMPLED)
