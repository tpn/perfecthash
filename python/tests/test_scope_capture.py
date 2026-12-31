# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes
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
from perfecthash.scope.live import Display, check_destination, save_capture
from perfecthash.ui.phscope_io import FunctionRecord, ModuleRecord, ScopeArtifact


def _has_perf_runtime() -> bool:
    if sys.platform != "linux":
        return False
    try:
        ctypes.CDLL("libatomic.so.1")
    except OSError:
        return False
    return True


perf_runtime = pytest.mark.skipif(
    not _has_perf_runtime(), reason="Linux perf rings need libatomic.so.1"
)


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
    source._history = {}
    source.overlap = 0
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


@perf_runtime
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

    # A descendant inherits the shim path even when the launcher bypasses
    # its own exit callbacks. Its file cannot stand in for the launcher.
    script = (
        "import os, subprocess, sys; "
        "subprocess.check_call(sys.argv[1:]); os._exit(0)"
    )
    with pytest.raises(ValueError, match="launched executable"):
        capture.capture(
            Options("hook"),
            Display(),
            command=[sys.executable, "-IS", "-c", script, str(program)],
        )


def test_executable_mappings_outlive_target() -> None:
    reader = object.__new__(perf.Perf)
    reader._startup = []
    reader.last_mapping_ns = 0
    path = b"/usr/lib/lib sample.so\x00"
    record = struct.pack(
        "=IHHIIQQQ", 1, 2, 48 + len(path), 32, 32, 0x7000, 4096, 0x1000
    )
    assert not list(reader.decode(record + path + struct.pack("=Q", 1)))
    assert reader.images() == (
        symbols.Mapping(Path("/usr/lib/lib sample.so"), 0x7000, 4096),
    )
    assert reader.images() == ()


@perf_runtime
@pytest.mark.skipif(native.find_telemetry_library_path() is None, reason="native index")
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


@pytest.mark.parametrize("options", [Options(period_ns=0), Options(banks=1)])
def test_invalid_capture_schedule(options: Options) -> None:
    with pytest.raises(ValueError, match=r"epoch period|banks"):
        capture.capture(options, Display(), pid=1)


@perf_runtime
def test_partial_coverage_and_address_reuse(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import errno

    # A late DSO replaces the old image at the same address. Its IP can
    # no longer be attributed to the function in the original table.
    name = b"/late.so"
    record = struct.pack("=IHHIIQQQ", 1, 2, 48 + len(name), 32, 32, 0x7000, 4096, 0)
    data = struct.pack("=IHHQQ", 9, 0, 24, 0x7800, 98)
    data += record + name + struct.pack("=Q", 99)
    data += struct.pack("=IHHQQ", 9, 0, 24, 0x7800, 100)
    data += struct.pack("=IHHQQ", 9, 0, 24, 0x8000, 101)
    with mmap.mmap(-1, mmap.PAGESIZE + perf._CAPACITY) as ring:
        acquire = Mock(side_effect=[ring, OSError(errno.ENOMEM, "mmap")])
        monkeypatch.setattr(perf, "_open", acquire)
        reader = perf.Perf(32, "pmu")
        monkeypatch.setattr(os, "listdir", lambda tasks: ["32", "33"])
        monkeypatch.setattr(reader, "_read", Mock(side_effect=[data, b""]))
        assert list(reader.poll()) == [(98, (0x7800,)), (100, (0,)), (101, (0x8000,))]
        assert not list(reader.poll())
        assert acquire.call_count == 2
        errors = capsys.readouterr().err
        assert "TID 33" in errors and "mappings changed" in errors


@pytest.mark.skipif(sys.platform != "linux", reason="Linux launcher")
def test_launcher_restores_sigpipe() -> None:
    import signal
    import socket

    parent, peer = socket.socketpair()
    with parent, peer:
        fd = peer.fileno()
        with subprocess.Popen(
            [
                sys.executable,
                "-IS",
                "-c",
                capture._LAUNCHER,
                str(fd),
                "=C",
                "/bin/sh",
                "-c",
                'test "$LC_CTYPE" = C || exit 8; kill -PIPE $$; exit 7',
            ],
            pass_fds=(fd,),
        ) as child:
            peer.close()
            assert parent.recv(1) == b"1"
            parent.sendall(b"1")
            assert child.wait(5) == -signal.SIGPIPE


def test_startup_replacement_excludes_both_images() -> None:
    reader = object.__new__(perf.Perf)
    reader._startup = []
    reader.last_mapping_ns = 0
    for base, name in [(0x1000, b"/app"), (0x7000, b"/old"), (0x7000, b"/new")]:
        record = struct.pack("=IHHIIQQQ", 1, 2, 48 + len(name), 32, 32, base, 4096, 0)
        assert not list(reader.decode(record + name + struct.pack("=Q", 10)))
    assert reader.images() == (symbols.Mapping(Path("/app"), 0x1000),)


def test_module_changes_do_not_affect_queued_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exe = symbols.Mapping(Path("app.exe"), 0x1000)
    old = symbols.Mapping(Path("old.dll"), 0x5000)
    new = symbols.Mapping(Path("new.dll"), 0x5000)
    images = capture.WindowsImages()
    monkeypatch.setattr(symbols, "snapshot", Mock(side_effect=[(exe, old), (exe, new)]))
    images.refresh(32, startup=True)
    before = Window(0, 10, (0x5010,), images.removed)
    images.refresh(32, startup=False)
    after = Window(10, 10, (0x5010,), images.removed)
    assert images.images() == (exe,)
    table = Mock()
    table.normalize = int
    table.modules = [ModuleRecord(old.start, 4096, "old", "1")]
    table.functions = [FunctionRecord(0x5010, 32, 0, "old")]
    index = Mock()
    index.resolve_containing_batch.return_value = [0]
    assert capture._resolve(table, index, before) == {0: 1}
    assert capture._resolve(table, index, after) == {}


@perf_runtime
def test_poll_defers_samples_until_all_rings_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with mmap.mmap(-1, mmap.PAGESIZE + perf._CAPACITY) as ring:
        monkeypatch.setattr(perf, "_open", Mock(return_value=ring))
        reader = perf.Perf(32, "pmu")
        monkeypatch.setattr(os, "listdir", lambda tasks: ["32"])
        ip = struct.pack("=IHHQQ", 9, 0, 24, 0x7800, 103)
        record = struct.pack(
            "=IHHIIQQQ8sQ", 1, 2, 56, 32, 32, 0x7000, 4096, 0, b"/late.so", 102
        )
        monkeypatch.setattr(reader, "_read", Mock(side_effect=[ip, record]))
        monkeypatch.setattr(
            "perfecthash.scope.perf.time.monotonic_ns", Mock(side_effect=[100, 110])
        )
        assert not list(reader.poll())
        assert list(reader.poll()) == [(103, (0,))]


@perf_runtime
def test_follower_retries_after_ring_released(monkeypatch: pytest.MonkeyPatch) -> None:
    import errno

    with mmap.mmap(-1, mmap.PAGESIZE + perf._CAPACITY) as ring:
        follower = Mock()
        replacement = Mock()
        monkeypatch.setattr(
            perf,
            "_open",
            Mock(
                side_effect=[ring, follower, OSError(errno.ENOMEM, "mmap"), replacement]
            ),
        )
        reader = perf.Perf(32, "pmu")
        monkeypatch.setattr(
            os,
            "listdir",
            Mock(side_effect=[["32", "33"], ["32", "33", "34"], ["32", "34"]]),
        )
        monkeypatch.setattr(reader, "_read", Mock(return_value=b""))
        for _ in range(3):
            assert not list(reader.poll())
        follower.close.assert_called_once()
        assert reader._rings[34] is replacement


def test_lbr_overlap_is_per_thread_and_keeps_busy_loops() -> None:
    reader = object.__new__(perf.Perf)
    reader.source = "lbr"
    reader._history = {}
    reader.overlap = 0

    def read(tid: int, *edges: int) -> tuple[int, ...]:
        stack = b"".join(
            struct.pack("=QQQ", address + 1, address, 0) for address in edges
        )
        header = struct.pack("=IHHQQQ", 9, 0, 32 + len(stack), 0, 100, len(edges))
        return next(reader.decode(header + stack, tid))[1]

    assert read(1, 3, 2, 1) == (3, 2, 1)
    assert read(1, 4, 3, 2) == (4,)
    assert read(2, 4, 3, 2) == (4, 3, 2)
    assert read(1, 4, 3) == ()
    assert read(1, 4) == ()
    assert reader.overlap == 5
    assert read(3, 8, 8, 8) == (8, 8, 8)
    assert read(3, 8, 8, 8) == (8, 8, 8)


def test_save_preserves_workload_output(tmp_path: Path) -> None:
    output = tmp_path / "result"
    check_destination(output)

    def write(staging: Path) -> None:
        staging.write_bytes(b"PHSCOPE1")
        output.write_bytes(b"workload result")

    with pytest.raises(ValueError, match="non-capture"):
        save_capture(Mock(write=write), output)
    assert output.read_bytes() == b"workload result"
    assert list(tmp_path.iterdir()) == [output]
