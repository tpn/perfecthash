# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Scope target discovery, symbol identity, capture controls and teardown."""

from __future__ import annotations

import ctypes as ct
import os
import shutil
import struct
import subprocess
import sys
import sysconfig
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from mmap import mmap
from pathlib import Path
from queue import SimpleQueue
from threading import Barrier, Event, Timer
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from rich.text import Text
from typer.testing import CliRunner

from perfecthash import _telemetry as native
from perfecthash.cli import app
from perfecthash.scope import _pe as pe
from perfecthash.scope import capture, cli, perf, studio, symbols, windows
from perfecthash.scope.live import Display
from perfecthash.scope.studio import LiveScopeTargetController
from perfecthash.ui import CaptureConfigRequest, ProcessSummary, ScopeTargetController
from perfecthash.ui.phscope_io import ScopeArtifact
from perfecthash.ui.server import ScopeLiveServer
from test_scope_symbols import _arm64_data, _elf, _pe
from test_ui_browser import _viewer
from test_ui_browser import browser as browser
from test_ui_livectrl import _api, _Controller

runner = CliRunner()


@pytest.mark.parametrize(
    "host,guest,machine,attributes,hybrid,flags",
    [
        (0x8664, 0, 0, 0, False, 0x100001),
        (0xAA64, 0, 0xAA64, 0, False, 0x400001),
        (0xAA64, 0, 0x8664, 1, True, 0x400001),  # ARM64EC
        (0xAA64, 0, 0x8664, 1, False, 0),  # Emulated x64 with UserEnabled
        (0xAA64, 0, 0x8664, 0, False, 0),
        (0xAA64, 0, 0x8664, 2, True, 0),  # UserEnabled is clear
        (0xAA64, 0x14C, 0xAA64, 1, False, 0),
        (0x8664, 0x14C, 0, 0, False, 0),
    ],
)
def test_snapshot_machine(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    host: int,
    guest: int,
    machine: int,
    attributes: int,
    hybrid: bool,
    flags: int,
) -> None:
    kernel = Mock()
    system = SimpleNamespace(platform="win32")
    monkeypatch.setattr(windows, "sys", system)
    monkeypatch.setattr(pe, "sys", system)
    platform = "win-arm64" if host == 0xAA64 else "win-amd64"
    monkeypatch.setattr(sysconfig, "get_platform", lambda: platform)
    monkeypatch.setattr(ct, "WinDLL", Mock(return_value=kernel), raising=False)
    kernel.OpenProcess.return_value = 17

    def wow64(handle: int, process: ct.c_void_p, system: ct.c_void_p) -> bool:
        ct.memmove(process, struct.pack("<H", guest), 2)
        ct.memmove(system, struct.pack("<H", host), 2)
        return True

    def query(handle: int, kind: int, info: ct.c_void_p, size: int) -> bool:
        assert (handle, kind, size) == (17, 9, 8)
        ct.memmove(info, struct.pack("<HHI", machine, 0, attributes), 8)
        return True

    def image_name(
        handle: int, mode: int, path: ct.Array[ct.c_wchar], length: ct.c_void_p
    ) -> bool:
        assert (handle, mode, machine, attributes) == (17, 0, 0x8664, 1)
        image = _pe(tmp_path / "app.exe")
        if hybrid:
            image.write_bytes(_arm64_data(hybrid=True))
        path.value = str(image)
        return True

    kernel.QueryFullProcessImageNameW.side_effect = image_name
    kernel.IsWow64Process2.side_effect = wow64
    kernel.GetProcessInformation.side_effect = query
    assert pe._x64_windows() == (host == 0x8664)
    if not flags:
        required = "native ARM64 or ARM64EC" if host == 0xAA64 else "native x64"
        with pytest.raises(ValueError, match=required), windows.open_process(42):
            pytest.fail("unsupported process opened")
        kernel.CloseHandle.assert_called_once_with(17)
        if machine == 0x8664 and not hybrid:
            monkeypatch.setattr(studio, "sys", system)
            process = native.ProcessInfo(42, 1, 2, 2, False, "app.exe", "app.exe")
            monkeypatch.setattr(native, "enum_processes", lambda: (process,))
            (row,) = LiveScopeTargetController().list_processes()
            assert row.arch == "x64" and not row.attachable and not row.hook_eligible
        return

    # A truncated context must not yield a thread IP. Use distinct values
    # for Rip and Pc so a valid result requires the right field offset.
    context = (ct.c_uint64 * 34)()
    context[248 // 8] = 0x7FFE_0000_0008
    context[264 // 8] = 0x7FFE_0000_0010
    offset = 264 if host == 0xAA64 else 248
    sizes = iter([offset + 7, offset + 8])

    def walk(
        snapshot: ct.c_void_p,
        kind: int,
        marker: ct.c_void_p,
        entry: ct.c_void_p,
        size: int,
    ) -> int:
        assert (kind, size) == (3, 120)
        if not (length := next(sizes, 0)):
            return 259  # ERROR_NO_MORE_ITEMS
        record = struct.pack("<110xHQ", length, ct.addressof(context))
        ct.memmove(entry, record, size)
        return 0

    kernel.PssCaptureSnapshot.return_value = 0
    kernel.PssWalkMarkerCreate.return_value = 0
    kernel.PssWalkSnapshot.side_effect = walk
    kernel.PssWalkMarkerFree.return_value = 0
    kernel.PssFreeSnapshot.return_value = 0
    with windows.open_process(42) as target:
        assert target.target_arch == (2 if host == 0xAA64 else 1)
        assert target.snapshot() == (context[offset // 8],)
    assert kernel.GetProcessInformation.call_count == int(host == 0xAA64)
    assert kernel.PssCaptureSnapshot.call_args.args[:3] == (17, 0x180, flags)
    kernel.CloseHandle.assert_called_once_with(17)
    if host == 0xAA64:
        platform = "win-amd64"
        with (
            pytest.raises(ValueError, match="native ARM64 Python"),
            windows.open_process(42),
        ):
            pytest.fail("emulated caller opened an ARM64 target")
        assert kernel.CloseHandle.call_count == 2


def test_pe_host_query_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    kernel = Mock()
    kernel.IsWow64Process2.return_value = False
    monkeypatch.setattr(pe, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(ct, "WinDLL", Mock(return_value=kernel), raising=False)
    monkeypatch.setattr(ct, "get_last_error", lambda: 5, raising=False)
    monkeypatch.setattr(ct, "WinError", OSError, raising=False)
    with pytest.raises(OSError, match="5"):
        pe._x64_windows()


@pytest.mark.skipif(
    sysconfig.get_platform() != "win-arm64", reason="native Windows ARM64 required"
)
def test_snapshot_arm64_child() -> None:
    command = [sys.executable, "-c", "print(1, flush=True); input()"]
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as child:
        assert child.stdout and child.stdout.readline().strip() == b"1"
        with windows.open_process(child.pid) as target:
            assert (target.context_flags, target.ip_offset) == (0x400001, 264)
            ips = target.snapshot()
            assert ips and all(ip > 0 and ip % 4 == 0 for ip in ips)
            child.communicate(b"\n", timeout=5)
            assert child.returncode == 0 and not target.alive()


def test_studio_arm64_eligibility(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(studio, "sys", SimpleNamespace(platform="win32"))
    pid = os.getpid() + 1
    process = native.ProcessInfo(pid, 1, 2, 2, False, "app.exe", "app.exe")
    processes = (
        process,
        replace(process, pid=pid + 1, is_attachable=True),
        replace(process, pid=pid + 2),
        replace(process, pid=pid + 3, target_arch=3),
    )
    monkeypatch.setattr(native, "enum_processes", lambda: processes)
    probe = Mock(side_effect=[True, ValueError("unsupported target")])
    monkeypatch.setattr(studio, "_can_sample", probe)
    rows = LiveScopeTargetController().list_processes()
    assert [(row.arch, row.attachable, row.hook_eligible) for row in rows] == [
        ("arm64", True, False),
        ("arm64", True, True),
        ("arm64", False, False),
        ("x86", False, False),
    ]
    assert [call.args[0] for call in probe.call_args_list] == [pid, pid + 2]


@pytest.mark.parametrize("eligible", [True, False])
def test_studio_hook_label_follows_target(browser: Any, eligible: bool) -> None:
    class Controller(_Controller):
        def list_processes(self, query: str = "") -> list[ProcessSummary]:
            arm, x64 = super().list_processes()
            return [replace(arm, arch="arm64", hook_eligible=eligible), x64]

    server = ScopeLiveServer(ScopeArtifact([], []), controller=Controller())
    with _viewer(browser, server) as page:
        hooks = page.locator('#backend option[value="hook"]')
        page.locator("#target-dialog[open]").wait_for()
        assert hooks.text_content() == "Live Function Hooks (Detours x64)"
        for pid, arch in [(101, "ARM64"), (202, "x64")]:
            page.locator(f'#processes tr[data-pid="{pid}"] button').click()
            page.locator("#capture-start:enabled").wait_for()
            assert hooks.text_content() == f"Live Function Hooks (Detours {arch})"
            assert hooks.is_disabled() == (arch == "ARM64" and not eligible)
            assert page.input_value("#backend") == ("hook" if eligible else "pss")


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


@pytest.mark.parametrize(
    "status", [native.PDB_STATUS_MATCHED, native.PDB_STATUS_FORCED]
)
def test_hybrid_pdb_respects_code_map(
    images: tuple[symbols.Mapping, ...], monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    app = images[0]
    app.path.write_bytes(_arm64_data(hybrid=True))
    monkeypatch.setattr(pe, "_x64_windows", lambda: False)
    resolution = native.ModuleSymbolResolution(
        status,
        "app.pdb",
        (
            native.ResolvedSymbol(0x1000, 0, "Native"),
            native.ResolvedSymbol(0x1048, 8, "Hybrid"),
            native.ResolvedSymbol(0x1080, 0x100, "CrossesBoundary"),
            native.ResolvedSymbol(0x10FC, 0, "ShortTail"),
            # A resolver using the ordinary exception directory returns
            # these x64 records along with the actual PDB symbols.
            native.ResolvedSymbol(0x1100, 36, "Thunk"),
            native.ResolvedSymbol(0x1130, 16, ""),
        ),
    )
    monkeypatch.setattr(
        native, "resolve_module_symbols_win", Mock(return_value=resolution)
    )
    table = symbols.resolve((app,))
    assert [
        (f.entry_va - app.start, f.byte_size, f.symbol) for f in table.functions
    ] == [
        (0x1000, 20, "Native"),
        (0x1048, 8, "Hybrid"),
        (0x1080, 52, ""),
        (0x10F0, 16, "Leaf"),
    ]
    hooks = symbols.resolve((app,), hook=True)
    assert [f.entry_va - app.start for f in hooks.functions] == [0x1000, 0x1048, 0x1080]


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


@pytest.mark.parametrize("x64_first", [True, False])
def test_mixed_snapshot_uses_process_arch(
    images: tuple[symbols.Mapping, ...],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    x64_first: bool,
) -> None:
    app, dll = images
    app.path.write_bytes(_arm64_data(hybrid=True))
    monkeypatch.setattr(pe, "_x64_windows", lambda: False)
    monkeypatch.setattr(native, "resolve_module_symbols_win", Mock(side_effect=OSError))
    monkeypatch.setattr(
        capture, "sys", SimpleNamespace(platform="win32", stderr=sys.stderr)
    )
    order = (dll, app) if x64_first else (app, dll)
    monkeypatch.setattr(capture.WindowsImages, "images", lambda self: order)
    target = Mock(target_arch=2)
    target.alive.side_effect = [True, False]
    target.snapshot.return_value = (app.start + 0x1000,)
    monkeypatch.setattr(windows, "open_process", lambda pid: nullcontext(target))
    index = Mock()
    index.resolve_containing_batch.side_effect = lambda pcs: [0] * len(pcs)
    monkeypatch.setattr(
        symbols.Symbols, "normalized_index", lambda self: nullcontext(index)
    )
    output = tmp_path / "mixed.phscope"
    options = capture.Options("pss", save=output)
    assert capture._sample(42, None, "snapshot", options, Display()) == 0
    with ScopeArtifact.open(output) as trace:
        assert trace.target_arch == 2 and len(trace.modules) == 2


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


@pytest.mark.parametrize("forced", [False, True])
def test_studio_reuses_symbols_across_captures(
    images: tuple[symbols.Mapping, ...], monkeypatch: pytest.MonkeyPatch, forced: bool
) -> None:
    pid = os.getpid() + 1
    app = images[0]
    pdb = app.path.with_suffix(".pdb")
    pdb.touch()
    status = native.PDB_STATUS_FORCED if forced else native.PDB_STATUS_MATCHED
    resolution = native.ModuleSymbolResolution(
        status,
        str(pdb),
        (
            native.ResolvedSymbol(0x1030, 40, "Render"),
            native.ResolvedSymbol(0x1080, 20, "RenderOther"),
        ),
    )
    lookup = Mock(return_value=resolution)
    monkeypatch.setattr(native, "resolve_module_symbols_win", lookup)
    monkeypatch.setattr(symbols, "snapshot", lambda pid: (app,))
    monkeypatch.setattr(
        capture, "sys", SimpleNamespace(platform="win32", stderr=sys.stderr)
    )
    target = Mock(target_arch=1)
    target.snapshot.return_value = (app.start + 0x1000,)
    monkeypatch.setattr(windows, "open_process", lambda pid: nullcontext(target))
    index = Mock()
    index.resolve_containing_batch.side_effect = lambda pcs: [0] * len(pcs)
    monkeypatch.setattr(
        symbols.Symbols, "normalized_index", lambda self: nullcontext(index)
    )
    hook = Mock()
    hook.poll.return_value = native.WinHookStatus(
        0, 0, 1, 1, 0, (0,) * 8, 1, 1, 0, 10, 0, 1, 1, 0, 0, (1,)
    )
    monkeypatch.setattr(native, "start_win_live_hook_capture", Mock(return_value=hook))
    controller = LiveScopeTargetController()
    if forced:
        associated = controller.associate_pdb(pid, str(app.path), str(pdb), force=True)
        assert associated.pdb_status == "forced"
    (summary,) = controller.list_modules(pid)
    assert (summary.function_count, summary.named_function_count) == (5, 4)
    sampled = [("Render", 40), ("RenderOther", 20)]
    rendered = [("Render", 16)] if forced else sampled
    with ScopeLiveServer(ScopeArtifact([], []), controller=controller) as server:

        def record(request: CaptureConfigRequest) -> list[tuple[str, int]]:
            assert controller.start_capture(request, server).active
            assert not controller.stop_capture().active
            assert controller.error is None
            return [(f.symbol, f.byte_size) for f in server.artifact.functions]

        assert record(CaptureConfigRequest(pid)) == [("Entry", 36), *rendered]
        assert record(CaptureConfigRequest(pid, symbol_filter="*Render*")) == rendered
        assert record(CaptureConfigRequest(pid, max_functions=1)) == [("Entry", 36)]
        assert record(CaptureConfigRequest(pid, "pss")) == [
            ("Entry", 36),
            *sampled,
            ("Leaf", 16),
            ("", 16),
        ]
        assert (
            record(CaptureConfigRequest(pid, "pss", symbol_filter="Render")) == sampled
        )
    assert isinstance(native.inspect_pe_debug_info, Mock)
    native.inspect_pe_debug_info.assert_called_once_with(str(app.path))
    lookup.assert_called_once_with(
        str(app.path),
        app.start,
        pdb_path=str(pdb) if forced else None,
        force_load=forced,
    )


def test_symbol_cache_freshness(
    images: tuple[symbols.Mapping, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    app = images[0].path
    pdb = app.with_suffix(".pdb")
    monkeypatch.setattr(symbols, "snapshot", lambda pid: images[:1])
    controller = LiveScopeTargetController()
    matched = native.ModuleSymbolResolution(native.PDB_STATUS_MATCHED, str(pdb), ())
    missing = native.ModuleSymbolResolution(native.PDB_STATUS_MISSING, "", ())
    lookup = Mock(return_value=missing)
    monkeypatch.setattr(native, "resolve_module_symbols_win", lookup)

    def refresh(expected: str, calls: int) -> None:
        assert controller.list_modules(42)[0].pdb_status == expected
        assert lookup.call_count == calls

    refresh("missing", 1)
    pdb.touch()
    lookup.return_value = replace(missing, pdb_status=native.PDB_STATUS_MISMATCH)
    refresh("mismatch", 2)
    lookup.return_value = matched
    refresh("matched", 3)
    refresh("matched", 3)
    pdb.write_bytes(b"updated")
    refresh("matched", 4)
    renamed = app.rename(app.with_name("renamed.exe"))
    assert controller.list_modules(42) == ()
    renamed.rename(app)
    stamp = app.stat().st_mtime_ns + 2_000_000_000
    os.utime(app, ns=(stamp, stamp))
    refresh("matched", 5)
    monkeypatch.setenv("PERFECTHASH_SYMBOL_PATH", str(app.parent))
    refresh("matched", 6)
    monkeypatch.setenv("_NT_SYMBOL_PATH", str(app.parent))
    refresh("matched", 7)
    moved = pdb.rename(pdb.with_name("moved.pdb"))
    lookup.return_value = missing
    refresh("missing", 8)
    moved.rename(pdb)
    lookup.return_value = matched
    refresh("matched", 9)
    pdb.unlink()
    lookup.return_value = missing
    refresh("missing", 10)


def test_symbol_cache_automatic_pdb_search(
    images: tuple[symbols.Mapping, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = symbols.SymbolCache()
    adjacent = images[0].path.with_suffix(".pdb")
    preferred = adjacent.parent / "preferred" / adjacent.name
    preferred.parent.mkdir()
    fallback = adjacent.parent / "symbols" / adjacent.name
    fallback.parent.mkdir()
    fallback.touch()
    monkeypatch.setenv("PERFECTHASH_SYMBOL_PATH", str(preferred.parent))
    monkeypatch.setenv("_NT_SYMBOL_PATH", str(fallback.parent))
    lookup = Mock(
        return_value=native.ModuleSymbolResolution(
            native.PDB_STATUS_MATCHED, str(fallback), ()
        )
    )
    monkeypatch.setattr(native, "resolve_module_symbols_win", lookup)

    def refresh() -> str:
        return symbols.list_modules(images[:1], cache=cache)[0].resolved_pdb_path

    assert refresh() == str(fallback)
    preferred.touch()
    lookup.return_value = replace(lookup.return_value, resolved_pdb_path=str(preferred))
    assert refresh() == str(preferred)
    adjacent.touch()
    lookup.return_value = replace(lookup.return_value, resolved_pdb_path=str(adjacent))
    assert refresh() == str(adjacent)
    assert refresh() == str(adjacent)
    assert lookup.call_count == 3
    # A same-size replacement may preserve the original timestamp.
    replacement = adjacent.with_suffix(".new")
    shutil.copy2(adjacent, replacement)
    replacement.replace(adjacent)
    assert refresh() == str(adjacent)
    assert lookup.call_count == 4

    # If the file changes during resolution, the next refresh must retry.
    adjacent.write_bytes(b"before")

    def rebuild(*args: object, **kwargs: object) -> native.ModuleSymbolResolution:
        adjacent.write_bytes(b"after")
        return native.ModuleSymbolResolution(
            native.PDB_STATUS_MATCHED, str(adjacent), ()
        )

    lookup.side_effect = rebuild
    assert refresh() == str(adjacent)
    lookup.side_effect = None
    assert refresh() == str(adjacent)
    assert lookup.call_count == 6


def test_symbol_cache_retries_inspection(
    images: tuple[symbols.Mapping, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    pdb = images[0].path.with_suffix(".pdb")
    pdb.touch()
    assert isinstance(native.inspect_pe_debug_info, Mock)
    info = native.inspect_pe_debug_info.return_value
    native.inspect_pe_debug_info.side_effect = [OSError, info]
    lookup = Mock(
        return_value=native.ModuleSymbolResolution(
            native.PDB_STATUS_MATCHED, str(pdb), ()
        )
    )
    monkeypatch.setattr(native, "resolve_module_symbols_win", lookup)
    cache = symbols.SymbolCache()
    assert not symbols.list_modules(images[:1], cache=cache)[0].codeview_guid
    for _ in range(2):
        assert (
            symbols.list_modules(images[:1], cache=cache)[0].codeview_guid
            == info.codeview_guid
        )
    assert lookup.call_count == 2


def test_symbol_cache_pdb_keys(
    images: tuple[symbols.Mapping, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    app = images[0]
    pdb = app.path.with_suffix(".pdb")
    pdb.touch()
    monkeypatch.chdir(pdb.parent)
    matched = native.ModuleSymbolResolution(native.PDB_STATUS_MATCHED, str(pdb), ())
    lookup = Mock(return_value=matched)
    monkeypatch.setattr(native, "resolve_module_symbols_win", lookup)
    cache = symbols.SymbolCache()

    def resolve(path: str, force: bool = False) -> None:
        pdbs = {symbols.norm_path(app.path): (path, force)}
        symbols.resolve((app,), pdbs=pdbs, cache=cache)

    symbols.list_modules((app,), cache=cache)
    resolve(pdb.name)
    lookup.assert_called_with(
        str(app.path), app.start, pdb_path=pdb.name, force_load=False
    )
    resolve(str(pdb))
    assert lookup.call_count == 2
    resolve(pdb.name, force=True)
    assert lookup.call_count == 3
    inspect = Mock(wraps=native.inspect_pe_debug_info)
    monkeypatch.setattr(native, "inspect_pe_debug_info", inspect)
    resolve(pdb.name)
    inspect.assert_called_once()
    other = Mock(return_value=matched)
    monkeypatch.setattr(native, "resolve_module_symbols_win", other)
    resolve(pdb.name)
    other.assert_called_once()


def test_symbol_cache_lru_and_elf_relocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = symbols.SymbolCache(max_entries=2)
    a, b, c = (
        symbols.Mapping(_elf(tmp_path / name, stripped=False), 0x70000000)
        for name in ("a", "b", "c")
    )
    relocated = replace(a, start=0x71000000)
    copies = (relocated, replace(a, start=0x72000000, offset=1), a)
    expected = symbols.resolve(copies)
    mapped = Mock(wraps=mmap)
    monkeypatch.setattr(symbols, "mmap", mapped)
    assert symbols.list_modules((a,), cache=cache)[0].pdb_status == "dwarf"
    symbols.resolve((b,), cache=cache)
    result = symbols.resolve(copies, cache=cache)
    assert result == expected
    assert [m.base_va for m in result.modules] == [a.start, relocated.start]
    assert result.functions[2].entry_va == relocated.start + 0x100
    assert mapped.call_count == 2
    symbols.resolve((c,), cache=cache)
    symbols.resolve((a,), cache=cache)
    assert mapped.call_count == 3
    symbols.resolve((b,), cache=cache)
    assert mapped.call_count == 4


def test_symbol_cache_parallel_resolution(
    images: tuple[symbols.Mapping, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = symbols.SymbolCache(max_entries=2)
    pdb = images[0].path.with_suffix(".pdb")
    pdb.touch()
    resolution = native.ModuleSymbolResolution(native.PDB_STATUS_MATCHED, str(pdb), ())
    barrier = Barrier(2, timeout=10)

    def lookup(*args: object, **kwargs: object) -> native.ModuleSymbolResolution:
        # Both module workers must enter the resolver without the cache lock.
        assert not barrier.broken, "unexpected native reload"
        barrier.wait()
        return resolution

    monkeypatch.setattr(native, "resolve_module_symbols_win", lookup)
    expected = symbols.resolve(images, workers=2, hook=True)
    symbols.list_modules(images, workers=2, cache=cache)
    barrier.abort()  # A reload during any of the warm reads would fail.
    assert symbols.resolve(images, hook=True, cache=cache) == expected

    def check(i: int) -> None:
        image = replace(images[i % 2], start=0x140000000 + i * 0x10000)
        table = symbols.resolve((image,), hook=bool(i % 3), cache=cache)
        assert table.modules[0].base_va == image.start
        assert table.functions[0].entry_va == image.start + 0x1000
        assert len(table.functions) == (2 if i % 3 else 4)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(check, range(64)))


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
    target = Mock(target_arch=1)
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
    monkeypatch.setattr(
        windows, "open_process", lambda pid: nullcontext(Mock(target_arch=1))
    )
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
    monkeypatch.setattr(
        windows, "open_process", lambda pid: nullcontext(Mock(target_arch=1))
    )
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
