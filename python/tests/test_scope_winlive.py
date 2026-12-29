# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Scope target discovery, symbol identity, capture controls and teardown."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Timer
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from rich.text import Text
from typer.testing import CliRunner

from perfecthash import _telemetry as native
from perfecthash.cli import app
from perfecthash.scope import capture, cli, perf, studio, symbols, windows
from perfecthash.scope.live import Display
from perfecthash.scope.studio import LiveScopeTargetController
from perfecthash.ui import CaptureConfigRequest, ScopeTargetController
from perfecthash.ui.phscope_io import ScopeArtifact
from perfecthash.ui.server import ScopeLiveServer
from test_scope_symbols import _pe
from test_ui_livectrl import _api

runner = CliRunner()


@pytest.mark.parametrize(
    "args", [["studio"], ["attach", "--web"], ["attach", "--ui", "web"]]
)
def test_studio_cli(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> None:
    serve = Mock()
    monkeypatch.setattr(cli, "serve", serve)
    result = runner.invoke(app, ["scope", *args, "--port", "0", "--workers", "2"])
    assert result.exit_code == 0, result.output
    serve.assert_called_once_with(Display("web", port=0, workers=2, open_browser=True))


@pytest.mark.parametrize("args", [[], ["--tui"], ["--ui", "both"]])
def test_attach_needs_target(args: list[str]) -> None:
    result = runner.invoke(app, ["scope", "attach", *args])
    assert result.exit_code == 2 and "--pid" in Text.from_ansi(result.output).plain


@pytest.mark.parametrize(
    "args", [["--save", "test.phscope"], ["--mode", "pss"], ["--duration-s", "1"]]
)
def test_picker_rejects_fixed_capture_options(
    args: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "serve", Mock())
    result = runner.invoke(app, ["scope", "attach", "--web", *args])
    assert result.exit_code == 2 and "--pid" in Text.from_ansi(result.output).plain


@pytest.mark.skipif(sys.platform != "linux", reason="Linux shim")
def test_shim_rejects_unsupported_options() -> None:
    for opts in (
        capture.Options("hook", symbol_filter="main"),
        capture.Options("hook", counter_mode="striped"),
        capture.Options("hook", granularity="entry_exit"),
    ):
        with pytest.raises(ValueError):
            capture.capture(opts, Display(), command=["app"])


@pytest.mark.parametrize("backend", ["pss", "perf"])
def test_studio_sampling_uses_all_symbols(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = Mock()
    controller = LiveScopeTargetController()
    monkeypatch.setattr(controller, "_start", start)
    controller.start_capture(CaptureConfigRequest(42, backend), Mock())
    assert start.call_args.args[1].max_functions is None
    with pytest.raises(ValueError, match="hook limit"):
        controller.start_capture(
            CaptureConfigRequest(42, backend, max_functions=3), Mock()
        )


@pytest.mark.parametrize("command", ["run", "attach"])
def test_hook_cli(monkeypatch: pytest.MonkeyPatch, command: str) -> None:
    record = Mock(return_value=0)
    monkeypatch.setattr(cli, "capture", record)
    args = ["--", "app.exe", "--test"] if command == "run" else ["--pid", "42"]
    result = runner.invoke(
        app,
        [
            "scope",
            command,
            "--mode",
            "hook",
            "--module",
            "*.exe",
            "--module",
            "lib.dll",
            "--pdb",
            "app.pdb",
            "--pdb",
            "lib.dll=new.pdb",
            "--force-pdb",
            "--counter-mode",
            "striped",
            "--granularity",
            "entry_exit",
            "--max-functions",
            "64",
            "--symbol-filter",
            "Render*",
            *args,
        ],
    )
    assert result.exit_code == 0, result.output
    assert record.call_args.args == (
        capture.Options(
            mode="hook",
            pdb=("app.pdb", "lib.dll=new.pdb"),
            force_pdb=True,
            modules=("*.exe", "lib.dll"),
            counter_mode="striped",
            granularity="entry_exit",
            symbol_filter="Render*",
            max_functions=64,
        ),
        Display(),
    )
    expected: dict[str, object] = (
        {"command": args[1:]} if command == "run" else {"pid": 42}
    )
    assert record.call_args.kwargs == expected


@pytest.fixture
def images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[symbols.Mapping, ...]:
    for module in (symbols, studio):
        monkeypatch.setattr(module, "sys", SimpleNamespace(platform="win32"))
    app_path = _pe(tmp_path / "app.exe")
    library = _pe(tmp_path / "plugin.dll")
    mappings = (
        symbols.Mapping(app_path, 0x140000000),
        symbols.Mapping(library, 0x180000000),
    )
    monkeypatch.setattr(symbols, "snapshot", lambda pid: mappings)
    monkeypatch.setattr(
        native,
        "inspect_pe_debug_info",
        Mock(
            return_value=native.PeDebugInfo(
                1, 12288, 2, 3, 4, "A" * 32, "A" * 32 + "4", "app.pdb"
            )
        ),
    )
    return mappings


def test_windows_selection_and_pe_fallback(
    images: tuple[symbols.Mapping, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        native, "resolve_module_symbols_win", Mock(side_effect=FileNotFoundError)
    )
    assert symbols.select(images, ("APP.*",)) == images[:1]
    assert symbols.pdb_overrides(
        images, ("renamed.pdb", "plugin=other.pdb"), force=True
    ) == {
        symbols.norm_path(images[0].path): ("renamed.pdb", True),
        symbols.norm_path(images[1].path): ("other.pdb", True),
    }
    with pytest.raises(ValueError, match="no loaded module"):
        symbols.select(images, ("*.dll",), exact=True)
    with pytest.raises(ValueError, match="duplicate PDB"):
        symbols.pdb_overrides(images, ("app.pdb", "app.exe=other.pdb"))
    sampled = symbols.resolve(images)
    assert len(sampled.functions) == 8
    assert sampled.functions[2].symbol == "Leaf"
    # Unknown export lengths must not be guessed for live patching.
    hooked = capture.resolve_target(images, capture.Options("hook"), None)
    assert len(hooked.modules) == 1 and len(hooked.functions) == 2
    assert hooked.modules[0].name == "app.exe"


@pytest.mark.skipif(native.find_telemetry_library_path() is None, reason="native index")
def test_filtered_sampling_excludes_nested_function(
    images: tuple[symbols.Mapping, ...], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PERFECTHASH_CACHE_DIR", str(tmp_path))
    resolution = native.ModuleSymbolResolution(
        native.PDB_STATUS_MATCHED,
        "app.pdb",
        (
            native.ResolvedSymbol(0x1030, 64, "Outer"),
            native.ResolvedSymbol(0x1040, 16, "Inner"),
        ),
    )
    monkeypatch.setattr(
        native, "resolve_module_symbols_win", Mock(return_value=resolution)
    )
    stream: capture.Stream = SimpleQueue()
    pcs = tuple(images[0].start + rva for rva in (0x1030, 0x1040, 0x1045, 0x1060))
    stream.put(capture.Window(0, 100, pcs))
    stream.put(None)
    output = tmp_path / "filtered.phscope"
    options = capture.Options("pss", symbol_filter="Outer", save=output)
    total = capture._consume(
        stream, Event(), images[:1], native.PSS_SAMPLED, options, Display()
    )
    assert total == 2
    with ScopeArtifact.open(output) as trace:
        assert len(trace.functions) == 1 and trace.counts(0) == {0: 2}


def test_identity_mismatch_cannot_add_hook_sites(
    images: tuple[symbols.Mapping, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lookup = Mock(
        return_value=native.ModuleSymbolResolution(native.PDB_STATUS_MISMATCH, "", ())
    )
    monkeypatch.setattr(native, "resolve_module_symbols_win", lookup)
    pdbs = symbols.pdb_overrides(images, ("wrong.pdb",))
    with pytest.raises(ValueError, match="mismatch"):
        symbols.resolve(images, pdbs=pdbs, hook=True)
    lookup.return_value = native.ModuleSymbolResolution(
        native.PDB_STATUS_FORCED,
        "wrong.pdb",
        (
            native.ResolvedSymbol(0x1030, 40, "?Render@@"),
            native.ResolvedSymbol(0x1080, 20, "?RenderOther@@"),
        ),
    )
    forced = symbols.pdb_overrides(images, ("wrong.pdb",), force=True)
    table = symbols.resolve(
        images[:1], pdbs=forced, symbol_filter="*render*", hook=True
    )
    assert [(f.symbol, f.byte_size) for f in table.functions] == [("?Render@@", 16)]


def test_live_hook_controller(
    images: tuple[symbols.Mapping, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pid = os.getpid() + 1
    path = str(images[0].path)
    controller = LiveScopeTargetController(workers=2)
    assert isinstance(controller, ScopeTargetController)
    process = native.ProcessInfo(pid, 1, 2, 1, True, "app.exe", path)
    monkeypatch.setattr(native, "enum_processes", lambda: (process,))
    assert controller.list_processes("APP")[0].pid == pid

    def lookup(
        module: str, base: int, *, pdb_path: str | None, force_load: bool
    ) -> native.ModuleSymbolResolution:
        if not pdb_path:
            return native.ModuleSymbolResolution(native.PDB_STATUS_MISSING, "", ())
        assert (module, base, pdb_path, force_load) == (
            path,
            images[0].start,
            "manual.pdb",
            True,
        )
        return native.ModuleSymbolResolution(
            native.PDB_STATUS_MATCHED,
            pdb_path,
            (
                native.ResolvedSymbol(0x1030, 16, "?Render@@"),
                native.ResolvedSymbol(0x10F0, 3, "?RenderTiny@@"),
            ),
        )

    monkeypatch.setattr(native, "resolve_module_symbols_win", lookup)
    exited = Event()
    target = Mock()
    target.alive.side_effect = lambda timeout_ms=0: not exited.is_set()
    monkeypatch.setattr(windows, "open_process", lambda pid: nullcontext(target))
    process = replace(process, is_attachable=False)
    row = controller.list_processes()[0]
    assert row.attachable and not row.hook_eligible
    hook = Mock()
    hook.poll.return_value = native.WinHookStatus(
        0, 0, 2, 1, 0, (0, 1, 0, 0, 0, 0, 0, 0), 1, 12, 3, 50, 0, 1, 1, 1, 7, (12, 0)
    )
    hook.read_durations.return_value = {0: native.FunctionDurationStat(4, 60, 20)}
    start = Mock(return_value=hook)
    monkeypatch.setattr(native, "start_win_live_hook_capture", start)
    with ScopeLiveServer(ScopeArtifact([], []), controller=controller) as server:
        assert _api(server, "meta")["capabilities"]["backends"] == ["hook", "pss"]
        prefix = f"process/{pid}"
        assert (
            _api(server, prefix + "/modules")["modules"][0]["pdb_status"] == "missing"
        )
        _api(
            server,
            prefix + "/pdb",
            {"module_path": path.upper(), "pdb_path": "manual.pdb", "force": True},
        )
        with monkeypatch.context() as scoped:
            scoped.setattr(
                native,
                "resolve_module_symbols_win",
                Mock(
                    return_value=native.ModuleSymbolResolution(
                        native.PDB_STATUS_MISMATCH, "", ()
                    )
                ),
            )
            _api(
                server,
                prefix + "/pdb",
                {"module_path": path, "pdb_path": "bad.pdb"},
                expected=400,
            )
        summary = _api(server, prefix + "/modules")["modules"][0]
        assert (
            summary["resolved_pdb_path"] == "manual.pdb"
            and summary["codeview_age"] == 4
        )
        assert controller.list_modules(pid + 1)[0].pdb_status == "missing"
        request = {
            "pid": pid,
            "module_paths": [path],
            "symbol_filter": "render",
            "counter_mode": "interlocked",
        }
        status = _api(server, "capture/start", request)["status"]
        assert status["hooked_functions"] == 1 and status["skipped_reasons"] == {
            "too_small": 1
        }
        assert status["ring_drops"] == 3 and status["last_drain_ns"] == 50
        assert status["registration_drops"] == 7 and status["saturated_counts"] >= 1
        assert tuple(start.call_args.args[1]) == (
            (images[0].start + 0x1030, 16, 0),
            (images[0].start + 0x10F0, 3, 1),
        )
        _api(server, "capture/start", request, expected=409)
        _api(server, "capture/config", {"counter_mode": "striped"})
        hook.set_config.assert_called_with(counter_mode=1, granularity=0)
        _api(
            server,
            "capture/config",
            {"counter_mode": "ring_simd", "granularity": "entry_exit"},
        )
        hook.set_config.assert_called_with(counter_mode=2, granularity=1)
        start.assert_called_once()
        deadline = time.monotonic() + 5
        while not controller.top_durations() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not _api(server, "capture/stop", {})["status"]["active"]
        hook.stop.assert_called_once()
        assert server.mode == "replay" and server.artifact.flags & native.DURATION_RDTSC
        assert server.artifact.counts(0) == {0: 12}
        assert server.export("msvc") == b"?Render@@\r\n"
        stat = controller.top_durations(1)[0]
        assert (stat.symbol, stat.mean_ns, stat.max_ns) == ("?Render@@", 15, 20)
        replay = server.artifact
        _api(
            server,
            "capture/start",
            {**request, "symbol_filter": "absent"},
            expected=400,
        )
        assert server.artifact is replay and controller.top_durations(1) == [stat]
        poll = hook.poll.return_value
        hook.poll.side_effect = OSError("poll")
        hook.stop.side_effect = [OSError("busy"), None]
        _api(server, "capture/start", request, expected=500)
        pending = _api(server, "capture/status")["status"]
        assert pending["active"] and not pending["supports_live_toggle"]
        assert not _api(server, "capture/stop", {})["status"]["active"]
        assert server.artifact is replay
        hook.poll.side_effect = hook.stop.side_effect = None
        hook.poll.return_value = replace(poll, hooked_functions=0)
        failed = _api(server, "capture/start", request, expected=409)
        assert "too_small" in failed["error"] and server.artifact is replay
        hook.poll.return_value = poll
        hook.stop.reset_mock()
        _api(server, "capture/start", request)
        exited.set()
        deadline = time.monotonic() + 5
        while controller.capture_status().active and time.monotonic() < deadline:
            time.sleep(0.01)
        assert controller.capture_status().message == "Target exited"
        assert controller.capture_status().incomplete_tail
        assert hook.stop.call_count == 1
        assert controller.list_modules(pid)[0].pdb_status == "missing"
        exited.clear()
        target.creation_time.return_value = 1
        controller.associate_pdb(pid, path, "manual.pdb", force=True)
        target.creation_time.return_value = 2
        assert controller.list_modules(pid)[0].pdb_status == "missing"
        controller.associate_pdb(pid, path, "manual.pdb", force=True)
        controller.start_capture(
            CaptureConfigRequest(pid, symbol_filter="Render", max_functions=1), server
        )
        assert len(server.artifact.functions) == 1
    assert not controller.capture_status().active and hook.stop.call_count == 2


@pytest.mark.parametrize("persistent", [False, True])
def test_launch_delayed_module_and_detach_retry(
    images: tuple[symbols.Mapping, ...],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    persistent: bool,
) -> None:
    monkeypatch.setattr(
        studio, "sys", SimpleNamespace(platform="win32", stderr=sys.stderr)
    )
    other = replace(images[1], path=tmp_path / "other.dll")
    snapshots = iter([images[:1], (*images[:1], other), images, images])
    monkeypatch.setattr(symbols, "snapshot", lambda pid: next(snapshots))
    monkeypatch.setattr(
        native,
        "resolve_module_symbols_win",
        Mock(
            return_value=native.ModuleSymbolResolution(
                native.PDB_STATUS_MATCHED, "private.pdb", ()
            )
        ),
    )
    monkeypatch.setattr(windows, "open_process", lambda pid: nullcontext(Mock()))
    hook = Mock()
    hook.poll.return_value = native.WinHookStatus(
        0, 0, 2, 1, 0, (0, 1, 0, 0, 0, 0, 0, 0), 1, 5, 0, 10, 0, 1, 1, 0, 0, (5, 0)
    )
    hook.stop.side_effect = [OSError("retry"), OSError("busy") if persistent else None]
    monkeypatch.setattr(native, "start_win_live_hook_capture", Mock(return_value=hook))
    path = tmp_path / "saved.phscope"
    opts = capture.Options(
        "hook",
        modules=("*.dll",),
        pdb=("plugin.pdb" if persistent else "plugin.dll=private.pdb",),
        duration_s=0.05,
        save=path,
    )
    child = Mock()
    child.poll.return_value = None
    if persistent:
        with pytest.raises(OSError, match="busy"):
            studio.run_hook(os.getpid() + 1, opts, Display(), child)
    else:
        assert studio.run_hook(os.getpid() + 1, opts, Display(), child) == 0
    assert hook.stop.call_count == 2
    with ScopeArtifact.open(path) as trace:
        assert trace.modules[0].name == "plugin.dll"
        assert len(trace) == hook.poll.call_count and len(trace) >= 2


def test_detached_launch_keeps_deadline(
    images: tuple[symbols.Mapping, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        studio, "sys", SimpleNamespace(platform="win32", stderr=sys.stderr)
    )
    monkeypatch.setattr(native, "resolve_module_symbols_win", Mock(side_effect=OSError))
    monkeypatch.setattr(windows, "open_process", lambda pid: nullcontext(Mock()))
    controller = LiveScopeTargetController(fixed_target=True)
    stopped = replace(controller.capture_status(), message="Detached")
    monkeypatch.setattr(controller, "_start", Mock(return_value=stopped))
    monkeypatch.setattr(
        studio, "LiveScopeTargetController", Mock(return_value=controller)
    )
    child = Mock()
    child.poll.return_value = None
    child.wait.side_effect = subprocess.TimeoutExpired("app", 10)
    opts = capture.Options("hook", duration_s=10)
    assert studio.run_hook(os.getpid() + 1, opts, Display("web", port=0), child) == 0
    assert 0 < child.wait.call_args.args[0] <= 10


@pytest.mark.skipif(sys.platform != "linux", reason="Linux perf")
def test_detach_during_perf_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    stop = Event()
    source = Mock(flags=native.PMU_IP_SAMPLED, start_ns=time.monotonic_ns(), lost=0)

    def poll(*, exited: bool) -> list[tuple[int, tuple[int, ...]]]:
        if not stop.is_set():
            stop.set()
            return []
        return [(source.start_ns, (42,))]

    source.poll.side_effect = poll
    reader, writer = os.pipe()
    monkeypatch.setattr(capture, "process_fd", lambda pid: reader)
    monkeypatch.setattr(capture, "Perf", Mock(return_value=source))
    retire = Mock(return_value=1)
    monkeypatch.setattr(capture, "_consume", retire)
    studio_config = capture.StudioSampling(Mock(), stop, Mock(), {}, Mock())
    try:
        capture._sample(
            os.getpid(), None, "pmu", capture.Options(), Display(), studio=studio_config
        )
    finally:
        os.close(writer)
    stream = retire.call_args.args[0]
    assert [pc for w in iter(stream.get, None) for pc in w.addresses] == [42]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux perf")
def test_linux_studio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    controller = LiveScopeTargetController()
    me = next(p for p in controller.list_processes() if p.pid == os.getpid())
    assert me.is_self and not me.attachable
    if native.find_telemetry_library_path() is None:
        pytest.skip("native index unavailable")
    monkeypatch.setenv("PERFECTHASH_CACHE_DIR", str(tmp_path))
    try:
        _, reservation = perf.prepare("auto")
        reservation.close()
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"perf unavailable: {exc}")
    with subprocess.Popen([sys.executable, "-c", "while True: pass"]) as child:
        try:
            with ScopeLiveServer(
                ScopeArtifact([], []), controller=controller
            ) as server:
                assert controller.list_modules(child.pid)
                status = _api(
                    server,
                    "capture/start",
                    {"pid": child.pid, "capture_backend": "perf"},
                )["status"]
                assert status["active"] and not status["supports_live_toggle"]
                _api(
                    server, "capture/config", {"counter_mode": "striped"}, expected=409
                )
                assert server.artifact.flags & (
                    native.LBR_SAMPLED | native.PMU_IP_SAMPLED
                )
            assert len(server.artifact) > 0 and not controller.capture_status().active
            assert child.poll() is None
        finally:
            child.terminate()


@pytest.mark.skipif(
    sys.platform != "win32" or not os.environ.get("PERFECTHASH_WIN_HOOK_TARGET"),
    reason="requires the native Windows x64 telemetry test fixture",
)
def test_native_studio(tmp_path: Path) -> None:
    exe = Path(os.environ["PERFECTHASH_WIN_HOOK_TARGET"]).resolve()
    pdb = tmp_path / "moved.pdb"
    shutil.copyfile(exe.with_suffix(".pdb"), pdb)
    controller = LiveScopeTargetController()
    with subprocess.Popen(
        [str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as target:
        watchdog = Timer(90, target.kill)
        watchdog.start()
        try:
            assert target.stdout and target.stdin and target.stdout.readline()
            pid = target.pid
            with ScopeLiveServer(
                ScopeArtifact([], []), controller=controller
            ) as server:
                image = controller.list_modules(pid)[0]
                assert image.pdb_status == "matched"
                manual = controller.associate_pdb(pid, image.path, str(pdb))
                assert pdb.samefile(manual.resolved_pdb_path)
                status = controller.start_capture(
                    CaptureConfigRequest(pid, symbol_filter="PhPrivateSymbol"), server
                )
                assert status.hooked_functions == 1
                target.stdin.write("throw\n")
                target.stdin.flush()
                assert target.stdout.readline().strip() == "caught"
            assert b"?PhPrivateSymbol@" in server.export("msvc")
            target.stdin.write("throw\nquit\n")
            target.stdin.flush()
            assert target.stdout.readline().strip() == "caught"
            assert target.wait(10) == 0
        finally:
            watchdog.cancel()
            if target.poll() is None:
                target.kill()
