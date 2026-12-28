# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Target discovery, live reconfiguration and session changes over real sockets."""

from __future__ import annotations

import json
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, BinaryIO
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from perfecthash.ui import (
    CaptureConfigRequest,
    DurationSpikeStat,
    LiveCaptureStatus,
    ModuleSummary,
    ProcessSummary,
    ScopeTargetController,
    protocol,
)
from perfecthash.ui.phscope_io import FunctionRecord, ModuleRecord, ScopeArtifact
from perfecthash.ui.server import ScopeLiveServer
from test_ui_browser import _pixels, _viewer
from test_ui_browser import browser as browser
from test_ui_server import _bulk, _export, _frame, _get, _websocket

_IMAGE = r"C:\bin\render.exe"
_PDB = r"C:\symbols\render.pdb"


class _Controller:
    """A manually clocked producer with symbols resolved at attachment."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.status = LiveCaptureStatus(False)
        self.durations: tuple[DurationSpikeStat, ...] = ()
        self.request: CaptureConfigRequest | None = None
        self.modules = {
            101: ModuleSummary(
                0,
                "render.exe",
                _IMAGE,
                0x140000000,
                65536,
                pdb_status="missing",
                function_count=32,
            ),
            202: ModuleSummary(
                0,
                "worker.exe",
                r"C:\bin\worker.exe",
                0x180000000,
                32768,
                pdb_status="matched",
                function_count=8,
                named_function_count=8,
            ),
        }

    def capabilities(self) -> dict[str, object]:
        return {
            "platform": "win32",
            "backends": ["hook", "pss"],
            "counter_modes": ["interlocked", "striped", "ring_simd"],
            "granularities": ["entry", "entry_exit"],
            "supports_pdb": True,
        }

    def list_processes(self, query: str = "") -> list[ProcessSummary]:
        return [
            ProcessSummary(pid, m.name, m.path)
            for pid, m in self.modules.items()
            if query.lower() in m.name
        ]

    def list_modules(self, pid: int) -> list[ModuleSummary]:
        if pid not in self.modules:
            raise OSError(f"Access denied opening PID {pid}")
        return [self.modules[pid]]

    def associate_pdb(
        self, pid: int, module_path: str, pdb_path: str, *, force: bool = False
    ) -> ModuleSummary:
        (module,) = self.list_modules(pid)
        if module.path != module_path:
            raise ValueError("Unknown module")
        matches = pdb_path.endswith(module.name[:-4] + ".pdb")
        if not matches and not force:
            raise ValueError("PDB GUID mismatch (check Force to load anyway)")
        self.modules[pid] = replace(
            module,
            pdb_status="matched" if matches else "forced",
            resolved_pdb_path=pdb_path,
            named_function_count=module.function_count,
        )
        return self.modules[pid]

    def start_capture(
        self, request: CaptureConfigRequest, server: ScopeLiveServer
    ) -> LiveCaptureStatus:
        (module,) = self.list_modules(request.pid)
        symbols = ("RenderFrame", "SubmitDraw") if request.pid == 101 else ("RunTask",)
        names = symbols[: module.named_function_count]
        functions = [
            FunctionRecord(
                module.base_va + i * 128,
                96,
                0,
                names[i] if i < len(names) else f"Function{i}",
                cluster_id=i % 4,
            )
            for i in range(module.function_count)
        ]
        trace = ScopeArtifact(
            [ModuleRecord(module.base_va, module.byte_size, module.name)],
            functions,
            epoch_period_ns=request.epoch_ms * 1_000_000,
        )
        if request.pid == 202:
            # The second attach has one epoch ready; hot rows must use this
            # snapshot as their anchor, even on an existing WebSocket.
            trace.append_epoch({7: 800})
        with self.lock:
            if self.status.active:
                raise RuntimeError("Capture active")
            self.request = request
            self.durations = ()
            self.status = LiveCaptureStatus(
                True,
                request.pid,
                module.name,
                "win32",
                request.capture_backend,
                request.capture_backend == "hook",
                request.counter_mode,
                request.granularity,
                candidate_functions=len(functions) + 2,
                hooked_functions=len(functions),
                skipped_functions=2,
                skipped_reasons={"too_small": 1, "interior_branch": 1},
                total_events=trace.meta(0).total_events if len(trace) else 0,
            )
            server.reset_artifact(trace)
            return self.status

    def publish(self, server: ScopeLiveServer, seed: int) -> int:
        trace = server.artifact
        counts = [
            1 + ((seed + 3) * (i + 1) % 19) ** 2 for i in range(len(trace.functions))
        ]
        counts[0] += 2000
        counts[(seed // 3) % len(counts)] += 900
        index = server.push_epoch(counts)
        with self.lock:
            self.status = replace(
                self.status,
                total_events=self.status.total_events + sum(counts),
                ring_drops=3,
                last_drain_ns=12_500,
            )
            if self.status.granularity == "entry_exit":
                self.durations = tuple(
                    DurationSpikeStat(
                        i,
                        fn.symbol,
                        trace.modules[0].name,
                        fn.entry_va,
                        counts[i],
                        counts[i] * mean,
                        mean,
                        mean * 2,
                    )
                    for i, (fn, mean) in enumerate(
                        zip(trace.functions[:2], (1200, 500), strict=True)
                    )
                )
        return index

    def update_live_config(
        self, *, counter_mode: str | None = None, granularity: str | None = None
    ) -> LiveCaptureStatus:
        with self.lock:
            if not self.status.active:
                raise RuntimeError("Capture inactive")
            self.status = replace(
                self.status,
                counter_mode=counter_mode or self.status.counter_mode,
                granularity=granularity or self.status.granularity,
            )
            return self.status

    def stop_capture(self) -> LiveCaptureStatus:
        with self.lock:
            self.status = replace(self.status, active=False)
            return self.status

    def capture_status(self) -> LiveCaptureStatus:
        with self.lock:
            return self.status

    def top_durations(self, limit: int = 25) -> tuple[DurationSpikeStat, ...]:
        with self.lock:
            return self.durations[:limit]


def _api(
    server: ScopeLiveServer,
    path: str,
    body: object = None,
    *,
    expected: int = 200,
    origin: str | None = None,
    session: str | None = None,
) -> dict[str, Any]:
    data = None
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
    request = Request(
        server.url + "/api/" + path,
        data=data,
        headers={"Content-Type": "application/json", "Origin": origin or server.url},
    )
    if session is not None:
        request.add_header("X-Scope-Session", session)
    if expected == 200:
        with urlopen(request, timeout=10) as response:
            assert response.status == expected
            return dict(json.load(response))
    with pytest.raises(HTTPError) as error:
        urlopen(request, timeout=10)
    with error.value as response:
        assert response.code == expected
        if expected in (403, 404):
            return {}
        assert response.headers.get_content_type() == "application/json"
        payload = dict(json.load(response))
        assert isinstance(payload["error"], str) and payload["error"]
        return payload


def test_controller_routes_and_validation() -> None:
    posts: dict[str, dict[str, object]] = {
        "capture/start": {"pid": 101},
        "capture/config": {"counter_mode": "striped"},
        "capture/stop": {},
        "process/101/pdb": {"module_path": _IMAGE, "pdb_path": _PDB},
    }
    with ScopeLiveServer(ScopeArtifact([], [])) as server:
        meta = _api(server, "meta")
        assert not meta["has_controller"]
        assert meta["capabilities"] is meta["capture_status"] is None
        for path in ("processes", "process/101/modules", "capture/status"):
            _api(server, path, expected=404)
        for path, body in posts.items():
            _api(server, path, body, expected=404)

    controller = _Controller()
    with ScopeLiveServer(ScopeArtifact([], []), controller=controller) as server:
        for path, body in posts.items():
            _api(server, path, body, origin="https://example.org", expected=403)
        for path in ("processes?q=a&q=b", "process/0/modules", "process/-1/modules"):
            _api(server, path, expected=400)
        invalid: object
        rebound = Request(
            server.url + "/api/capture/start",
            data=b'{"pid":101}',
            headers={"Host": "example.org", "Origin": "http://example.org"},
        )
        with pytest.raises(HTTPError, match="403"):
            urlopen(rebound, timeout=10)
        for invalid in (
            b"{",
            b'{"pid":101,"pid":202}',
            b'{"pid":101,"pid":202}',
            b" " * 65536 + b'{"pid":101}',
            [],
            {},
            {"pid": True},
            {"pid": 0},
            {"pid": 1 << 32},
            {"pid": "101"},
            {"pid": 101, "unknown": 1},
            {"pid": 101, "epoch_ms": -1},
            {"pid": 101, "max_functions": 0.5},
            {"pid": 101, "symbol_filter": []},
            {"pid": 101, "module_paths": _IMAGE},
            {"pid": 101, "module_paths": [None]},
            {"pid": 101, "module_paths": ["a\0b"]},
            {"pid": 101, "module_paths": ["bad\x00path"]},
            {"pid": 101, "capture_backend": "bad"},
        ):
            _api(server, "capture/start", invalid, expected=400)
        for invalid in ({}, {"counter_mode": None}, {"granularity": "bad"}, {"pid": 1}):
            _api(server, "capture/config", invalid, expected=400)
        _api(server, "capture/stop", {"extra": 1}, expected=400)
        _api(
            server,
            "process/101/pdb",
            {**posts["process/101/pdb"], "force": 1},
            expected=400,
        )
        assert controller.request is None
        assert (
            _api(server, "process/4/modules", expected=500)["error"]
            == "Access denied opening PID 4"
        )
        conflict = _api(
            server, "capture/config", {"granularity": "entry"}, expected=409
        )
        assert conflict["error"] == "Capture inactive"


def test_stale_tab_cannot_control_restarted_server() -> None:
    with ScopeLiveServer(ScopeArtifact([], []), controller=_Controller()) as first:
        port = first.server_port
        _api(first, "capture/start", {"pid": 101})
        session = _api(first, "meta")["session_id"]

    controller = _Controller()
    with ScopeLiveServer(
        ScopeArtifact([], []), port=port, controller=controller
    ) as second:
        _api(second, "capture/start", {"pid": 202})
        _api(second, "export", {"format": "msvc"}, session=session, expected=409)
        _api(second, "capture/stop", {}, session=session, expected=409)
        assert controller.capture_status().active


def test_target_discovery_and_symbols() -> None:
    controller = _Controller()
    assert isinstance(controller, ScopeTargetController)
    with ScopeLiveServer(ScopeArtifact([], []), controller=controller) as server:
        meta = _api(server, "meta")
        assert meta["has_controller"]
        assert meta["capabilities"] == controller.capabilities()
        assert meta["capture_status"] == asdict(LiveCaptureStatus(False))
        assert meta["total_epochs"] == 0
        assert not meta["modules"] and not meta["clusters"]
        bulk, values = _bulk(_get(server, "/api/waterfall"))
        assert not bulk["epochs"] and not values
        assert len(_api(server, "processes")["processes"]) == 2
        assert _api(server, "processes?q=RENDER")["processes"] == [
            asdict(ProcessSummary(101, "render.exe", _IMAGE))
        ]
        modules = _api(server, "process/101/modules")
        assert modules["pid"] == 101
        assert modules["modules"][0]["pdb_status"] == "missing"
        path = "process/101/pdb"
        body = {"module_path": _IMAGE, "pdb_path": "other.pdb"}
        assert "PDB GUID mismatch" in _api(server, path, body, expected=400)["error"]
        module = _api(server, path, {**body, "force": True})["module"]
        assert module["pdb_status"] == "forced" and module["named_function_count"] == 32
        assert _api(server, "process/101/modules")["modules"] == [module]


def _control(stream: BinaryIO) -> dict[str, Any]:
    opcode, payload = _frame(stream)
    assert opcode == protocol.TEXT
    return dict(json.loads(payload))


def test_stream_toggle_detach_and_reattach() -> None:
    controller = _Controller()
    with (
        ScopeLiveServer(
            ScopeArtifact([], []), controller=controller, rows=32
        ) as server,
        ExitStack() as stack,
    ):
        clients = [
            (group, stack.enter_context(_websocket(server, group))[1])
            for group in ("hot", "cluster") * 2
        ]
        module = _api(
            server, "process/101/pdb", {"module_path": _IMAGE, "pdb_path": _PDB}
        )["module"]
        assert module["pdb_status"] == "matched"
        request = CaptureConfigRequest(
            101, module_paths=(_IMAGE,), symbol_filter="*", epoch_ms=5
        )
        assert _api(server, "capture/start", asdict(request))["status"]["active"]
        assert controller.request == request
        trace = server.artifact
        assert trace.epoch_period_ns == 5_000_000 and not len(trace)
        reset = {
            "type": "reset",
            "mode": "live",
            "rows": 32,
            "anchor": 0,
            "total_epochs": 0,
        }
        for _, stream in clients:
            assert _control(stream) == reset
        assert not _api(server, "capture/status")["top_durations"]

        configs = [
            {"counter_mode": "interlocked"},
            {"counter_mode": "striped"},
            {"counter_mode": "ring_simd"},
            {"granularity": "entry_exit"},
        ]
        barrier = threading.Barrier(9, timeout=10)

        def write(worker: int) -> None:
            for i in range(len(configs)):
                barrier.wait()
                controller.publish(server, i * 8 + worker)

        def read(stream: BinaryIO) -> tuple[list[dict[str, Any]], list[float]]:
            controls = []
            columns: list[float] = []
            index = 0
            for _ in range(9 * len(configs)):
                opcode, payload = _frame(stream)
                if opcode == protocol.TEXT:
                    controls.append(json.loads(payload))
                else:
                    assert opcode == protocol.BINARY
                    assert struct.unpack("<BI", payload[:5]) == (1, index)
                    meta, column = _bulk(payload[5:])
                    assert sum(column) == meta["total_events"]
                    assert meta["total_events"] == trace.meta(index).total_events
                    columns.extend(column)
                    index += 1
            return controls, columns

        # Race all eight producers with each live toggle. Check the identical
        # ordering of controls and all per-layout columns on four sockets.
        with ThreadPoolExecutor(12) as pool:
            readers = [pool.submit(read, stream) for _, stream in clients]
            writers = [pool.submit(write, i) for i in range(8)]
            controls = []
            for config in configs:
                barrier.wait()
                status = _api(server, "capture/config", config)["status"]
                assert config.items() <= status.items()
                controls.append({"type": "capture_status", "status": status})
            for writer in writers:
                writer.result()
            for (group, _), reader in zip(clients, readers, strict=True):
                messages, columns = reader.result()
                assert messages == controls
                _, values = _bulk(
                    _get(server, f"/api/waterfall?grouping={group}&anchor=0")
                )
                assert tuple(columns) == values

        index = controller.publish(server, 32)
        report = _api(server, "capture/status")
        assert report["status"]["total_events"] == sum(
            trace.meta(i).total_events for i in range(len(trace))
        )
        durations = report["top_durations"]
        assert [d["symbol"] for d in durations] == ["RenderFrame", "SubmitDraw"]
        spikes = _api(server, f"epoch/{index}/spikes?top=1")
        assert spikes["top_durations"] == durations[:1]
        assert durations[0]["entry_va"] == hex(trace.functions[0].entry_va)
        assert spikes["spikes"][0]["symbol"] == "RenderFrame"

        stopped = _api(server, "capture/stop", {})["status"]
        assert not stopped["active"] and _api(server, "meta")["mode"] == "replay"
        assert trace is server.artifact and len(server.recent_frames()) == 33
        with pytest.raises(RuntimeError):
            server.push_epoch({})
        assert _export(server, "msvc").startswith(b"RenderFrame\r\n")
        for _, stream in clients:
            assert _frame(stream)[0] == protocol.BINARY
            assert _control(stream) == {"type": "capture_status", "status": stopped}

        _api(server, "capture/start", {"pid": 202})
        assert controller.request == CaptureConfigRequest(202)
        assert server.artifact is not trace and not server.recent_frames()
        assert controller.publish(server, 1) == 1
        assert not _api(server, "capture/status")["top_durations"]
        for group, stream in clients:
            assert _control(stream) == {**reset, "anchor": 1, "total_epochs": 1}
            opcode, payload = _frame(stream)
            assert opcode == protocol.BINARY
            assert struct.unpack("<BI", payload[:5]) == (1, 1)
            _, values = _bulk(
                _get(server, f"/api/waterfall?grouping={group}&anchor=1&start=1")
            )
            assert _bulk(payload[5:])[1] == values
        _api(server, "capture/stop", b"")


def test_stale_viewer_and_server_shutdown() -> None:
    controller = _Controller()
    with ScopeLiveServer(ScopeArtifact([], []), controller=controller) as server:
        _api(server, "capture/start", {"pid": 101})
        session = _api(server, "meta")["session_id"]
        _api(server, "capture/stop", {}, session=session)
        assert server.mode == "replay" and not len(server.artifact)
        with pytest.raises(RuntimeError):
            server.push_epoch({})

        _api(server, "capture/start", {"pid": 202})
        _api(
            server,
            "capture/config",
            {"granularity": "entry_exit"},
            session=session,
            expected=409,
        )
        _api(server, "capture/stop", {}, session=session, expected=409)
        _api(server, "export", {"format": "msvc"}, session=session, expected=409)
        for path in ("capture/status", "epoch/0/spikes", "waterfall"):
            _api(server, path, session=session, expected=409)
        status = controller.capture_status()
        assert status.active and status.pid == 202 and status.granularity == "entry"
    assert not controller.capture_status().active


def test_target_exit_preserves_full_trace() -> None:
    controller = _Controller()
    with ScopeLiveServer(
        ScopeArtifact([], []), controller=controller, rows=8
    ) as server:
        _api(server, "capture/start", {"pid": 101})
        for i in range(2050):
            server.push_epoch({0: i + 1})
        controller.stop_capture()  # Target exited without a browser command.
        assert not _api(server, "capture/status")["status"]["active"]
        assert _api(server, "meta")["mode"] == "replay"
        bulk, _ = _bulk(_get(server, "/api/waterfall"))
        assert len(bulk["epochs"]) == 2050


def test_reconnect_during_reattach(browser: Any) -> None:
    controller = _Controller()
    server = ScopeLiveServer(ScopeArtifact([], []), controller=controller, rows=32)
    controller.start_capture(CaptureConfigRequest(101), server)
    script = """
        window.WebSocket = class extends WebSocket {
            constructor(url) { super(url); window.stream = this; }
        };
    """
    with _viewer(browser, server, script) as page:
        page.locator("#target-status", has_text="render.exe").wait_for()
        page.evaluate("stream.close()")
        page.locator("#notice", has_text="reconnecting").wait_for()
        _api(server, "capture/stop", {})
        _api(server, "capture/start", {"pid": 202})
        held: list[Any] = []
        page.route("**/api/meta", held.append, times=1)
        with page.expect_request("**/api/meta"):
            page.select_option("#grouping", "hot")
        page.locator("#live-controls").wait_for(state="hidden")
        page.evaluate("document.querySelector('#detach').click()")
        held[0].continue_()
        page.locator("#target-status", has_text="worker.exe").wait_for()
        page.locator("#spikes li", has_text="Function7").wait_for()
        assert controller.capture_status().active


def test_pause_during_snapshot(browser: Any) -> None:
    controller = _Controller()
    server = ScopeLiveServer(ScopeArtifact([], []), controller=controller, rows=32)
    controller.start_capture(CaptureConfigRequest(202), server)
    with _viewer(browser, server) as page:
        page.locator("#spikes li", has_text="Function7").wait_for()
        page.get_by_text("1 epochs", exact=True).wait_for()
        pending: list[Any] = []
        page.route("**/api/waterfall?*", pending.append, times=1)
        with page.expect_request("**/api/waterfall?*"):
            page.select_option("#grouping", "hot")
        page.click("#pause")
        controller.publish(server, 1)
        with page.expect_response("**/api/waterfall?*"):
            pending[0].continue_()
        page.locator("#waterfall").hover(position={"x": 20, "y": 4})
        page.locator("#readout", has_text="Function7 · 800 counts").wait_for()
        assert page.inner_text("#range") == "1 epochs"
        page.click("#pause")
        page.get_by_text("2 epochs", exact=True).wait_for()
        _api(server, "capture/stop", {})
        page.locator('body[data-mode="replay"]').wait_for()


def test_live_controls_in_chromium(browser: Any, tmp_path: Path) -> None:
    controller = _Controller()
    server = ScopeLiveServer(ScopeArtifact([], []), controller=controller, rows=32)
    with _viewer(browser, server) as page:
        page.evaluate("window.initialCanvas = document.querySelector('#waterfall')")
        page.locator("#target-dialog[open]").wait_for()
        page.fill("#proc-search", "render")
        page.locator('#processes tr[data-pid="101"] button').click()
        page.locator(".pdb-badge", has_text="Missing PDB").wait_for()
        page.fill(".pdb-path", _PDB)
        page.click(".associate")
        page.locator(".pdb-badge", has_text="Matched PDB").wait_for()
        assert page.inner_text(".named") == "32 / 32"
        page.screenshot(path=tmp_path / "setup.png")
        with page.expect_response(lambda r: "/api/waterfall?" in r.url):
            page.click("#capture-start")
        page.locator("#target-status", has_text="render.exe").wait_for()
        assert "too_small: 1" in page.get_attribute("#hook-status", "title")
        session = _api(server, "meta")["session_id"]
        for i in range(64):
            controller.publish(server, i)
        page.get_by_text("64 epochs", exact=True).wait_for()
        assert int(page.get_attribute("body", "data-frames")) == 64
        assert page.get_attribute("#waterfall", "data-storage") == "R32F"
        _pixels(page, "#waterfall")
        for field, value in (
            ("counter_mode", "interlocked"),
            ("counter_mode", "striped"),
            ("counter_mode", "ring_simd"),
            ("granularity", "entry_exit"),
        ):
            button = f'[data-{field.replace("_", "-")}="{value}"]'
            with page.expect_response("**/api/capture/config") as response:
                page.click(button)
            assert response.value.request.headers["x-scope-session"] == session
            page.locator(button + '[aria-pressed="true"]:enabled').wait_for()
            assert getattr(controller.capture_status(), field) == value
            controller.publish(server, 64)
        page.click("#show-durations")
        first = page.inner_text("#spikes li:first-child")
        assert "RenderFrame" in first and "1.20 µs" in first and "2.40 µs" in first
        page.screenshot(path=tmp_path / "durations.png")
        page.click("#show-spikes")
        page.locator("#spikes .delta").first.wait_for()
        page.click("#detach")
        page.locator('body[data-mode="replay"]').wait_for()
        assert not controller.capture_status().active
        with (
            page.expect_download() as download,
            page.expect_request("**/api/export") as export,
        ):
            page.click('[data-format="msvc"]')
        assert export.value.headers["x-scope-session"] == session
        assert "RenderFrame" in Path(download.value.path()).read_text()
        page.click("#theme")
        page.screenshot(path=tmp_path / "replay.png")
        page.click("#target-btn")
        page.fill("#proc-search", "worker")
        page.locator('#processes tr[data-pid="202"] button').click()
        page.click("#capture-start")
        page.locator("#target-status", has_text="worker.exe").wait_for()
        page.locator("#spikes li", has_text="Function7").wait_for()
        assert "RenderFrame" not in page.inner_text("#spikes")
        assert page.is_hidden("#inspector-tabs")
        assert page.evaluate(
            "window.initialCanvas === document.querySelector('#waterfall')"
        )
        page.click("#detach")
        page.locator('body[data-mode="replay"]').wait_for()
