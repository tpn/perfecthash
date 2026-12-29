# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Threaded scope viewer. Serve trusted captures on a local or private network."""

from __future__ import annotations

import contextlib
import json
import queue
import re
import socket
import sys
import threading
from collections import Counter, deque
from collections.abc import Callable, Iterator
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address
from itertools import chain
from pathlib import Path
from secrets import token_hex
from types import TracebackType
from typing import Self
from urllib.parse import parse_qsl, urlsplit

from perfecthash._freethreading import (
    ParallelChunkExecutor,
    RuntimeThreadingInfo,
    require_free_threading,
)
from perfecthash.scope.demangle import describe_symbol

from . import protocol
from .controller import LiveCaptureStatus, ScopeTargetController
from .phscope_io import BandLayout, Counts, ScopeArtifact, diff_phscope

_ASSETS = {
    "index.html": "text/html",
    "app.js": "text/javascript",
    "webgl_waterfall.js": "text/javascript",
    "scope.css": "text/css",
}
_DOWNLOAD = {"lld": "symbols.order", "msvc": "symbols.txt", "fdata": "scope.fdata"}


def _symbol_fields(symbol: str) -> dict[str, str]:
    info = describe_symbol(symbol)
    return {
        "symbol": info.raw,
        "qualified_symbol": info.qualified,
        "signature_symbol": info.signature,
    }


def _durations(
    controller: ScopeTargetController, limit: int = 25
) -> list[dict[str, object]]:
    return [
        {**asdict(d), **_symbol_fields(d.symbol), "entry_va": hex(d.entry_va)}
        for d in controller.top_durations(limit)
    ]


def _pid(value: str) -> int:
    if not value.isascii() or not value.isdecimal():
        raise ValueError("invalid pid")
    return protocol.positive_u32(int(value), "pid")


def _epoch(trace: ScopeArtifact, index: int) -> dict[str, object]:
    meta = trace.meta(index)
    return {**asdict(meta), "scatter_ratio": meta.scatter_ratio}


def _export(trace: ScopeArtifact, fmt: str, module_index: int) -> bytes:
    # Group symbols by dominant phase and rank by total observations within
    # each phase. A capture has entry counts, not inferred branch edges.
    phases: dict[str, Counter[int]] = {}
    for index in range(len(trace)):
        phase = trace.meta(index).phase_id
        for ordinal, count in trace.counts(index).items():
            function = trace.functions[ordinal]
            if function.module_index != module_index:
                continue
            symbol = function.symbol
            if symbol and "\n" not in symbol and "\r" not in symbol:
                if symbol not in phases:
                    phases[symbol] = Counter()
                phases[symbol][phase] += count

    def rank(symbol: str) -> tuple[int, int, str]:
        counts = phases[symbol]
        return counts.most_common(1)[0][0], -counts.total(), symbol

    symbols = sorted(phases, key=rank)
    if fmt == "fdata":
        lines = ["no_lbr"]
        for symbol in symbols:
            escaped = symbol.replace("\\", "\\\\").replace(" ", "\\ ")
            lines.append(f"1 {escaped} 0 {phases[symbol].total()}")
    else:
        lines = symbols
    newline = "\r\n" if fmt == "msvc" else "\n"
    return "".join(line + newline for line in lines).encode()


class _SessionChanged(RuntimeError):
    """A browser request referred to an artifact that has been replaced."""


class _Subscriber:
    """One socket writer. A lagging viewer can reconnect from a fresh snapshot."""

    def __init__(
        self, connection: socket.socket, anchor: int | None, layout: BandLayout
    ):
        self.connection = connection
        self.anchor = anchor
        self.layout = layout
        self.pending: queue.Queue[bytes | None] = queue.Queue(maxsize=256)
        self.thread = threading.Thread(target=self._send, daemon=True, name="ph-send")

    def enqueue(self, message: bytes | None) -> None:
        try:
            self.pending.put_nowait(message)
        except queue.Full:
            self.disconnect()

    def disconnect(self) -> None:
        with contextlib.suppress(OSError):
            self.connection.shutdown(socket.SHUT_RDWR)

    def _send(self) -> None:
        try:
            while (message := self.pending.get()) is not None:
                self.connection.sendall(message)
                if message[0] == 0x88:  # No application data after a Close frame.
                    return
        except OSError:
            self.disconnect()


class ScopeLiveServer(ThreadingHTTPServer):
    """Use as a context manager. The caller owns the artifact(s).

    Producers sharing a live display call push_epoch instead of appending
    directly. A second artifact selects diff mode. Set mode="replay" for
    a single recorded capture.
    """

    daemon_threads = True
    request_queue_size = 64

    def __init__(
        self,
        artifact: ScopeArtifact,
        *,
        after: ScopeArtifact | None = None,
        mode: str = "live",
        host: str = "127.0.0.1",
        port: int = 0,
        rows: int = 256,
        workers: int | None = None,
        require_nogil: bool = False,
        export_callback: Callable[[str], bytes] | None = None,
        controller: ScopeTargetController | None = None,
    ) -> None:
        if require_nogil:
            require_free_threading()
        if not 1 <= rows <= 1024:
            raise ValueError("rows must be in [1, 1024]")
        if mode not in ("live", "replay", "diff") or (mode == "diff" and after is None):
            raise ValueError("expected live, replay or diff with a second capture")
        self.artifact = artifact
        self.after = after
        self.mode = "diff" if after is not None else mode
        self.rows = rows
        self.runtime = RuntimeThreadingInfo.current(workers)
        self.executor = ParallelChunkExecutor(self.runtime.worker_threads)
        self._export_callback = export_callback
        self.controller = controller
        # A controller can start or join a producer. Never call it while
        # holding _publish or _registry, which the producer also needs.
        self._control = threading.RLock()
        self._owns_capture = False
        self._closing = False
        # A tab may outlive a server and reconnect to the same port.
        self._session_id = token_hex(16)
        self._clients: set[_Subscriber] = set()
        self._registry = threading.RLock()
        self._publish = threading.RLock()
        self._ring: deque[bytes] = deque(maxlen=2048)
        self._lifecycle = threading.Lock()
        self._drained = threading.Condition(self._registry)
        self._requests: set[socket.socket] = set()
        self._host = host
        self._thread: threading.Thread | None = None
        self._closed = False
        super().__init__((host, port), _Handler)

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self.server_port}"

    @property
    def client_count(self) -> int:
        with self._registry:
            return len(self._clients)

    def start(self) -> Self:
        with self._lifecycle:
            if self._closed:
                raise RuntimeError("server closed")
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self.serve_forever, args=(0.05,), daemon=True, name="ph-http"
                )
                self._thread.start()
        return self

    def stop(self) -> None:
        with self._lifecycle:
            if self._closed:
                return
            try:
                with self._control:
                    self._closing = True
                    if self.controller is not None and (
                        self._owns_capture or self.controller.capture_status().active
                    ):
                        self.controller.stop_capture()
            finally:
                self._shutdown()

    def _shutdown(self) -> None:
        if self._thread is not None:
            self.shutdown()
            self._thread.join()
        with self._publish, self._registry:
            self._closed = True
            requests = tuple(self._requests)
        self.server_close()
        for connection in requests:
            with contextlib.suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)
                if sys.platform == "win32":
                    # A pending Winsock receive can survive shutdown. The
                    # handler's makefile keeps socket.close() from releasing it.
                    socket.close(connection.detach())
        with self._drained:
            self._drained.wait_for(lambda: not self._requests)
        self.executor.shutdown()

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.stop()

    def _snapshot(
        self, session: str | None
    ) -> tuple[ScopeArtifact, ScopeArtifact | None]:
        # Pin the session check and artifact selection together. A paused
        # viewer may have missed a reset, even when epoch indices overlap.
        with self._registry:
            if session is not None and session != self._session_id:
                raise _SessionChanged("capture session changed")
            return self.artifact, self.after

    def export(
        self, fmt: str, *, module_index: int | None = None, session: str | None = None
    ) -> bytes:
        """Export a single image. A custom callback owns target selection."""
        trace, _ = self._snapshot(session)
        if fmt not in _DOWNLOAD:
            raise ValueError("unsupported export format")
        if self._export_callback is not None:
            if module_index is not None:
                raise ValueError("custom exporter owns module selection")
            return self._export_callback(fmt)
        if module_index is None:
            if len(trace.modules) > 1:
                raise ValueError("select a module for export")
            module_index = 0
        elif not 0 <= module_index < len(trace.modules):
            raise ValueError("invalid module index")
        return _export(trace, fmt, module_index)

    def broadcast_control(self, payload: dict[str, object]) -> None:
        """Order a JSON message with respect to epoch frames and subscriptions."""
        frame = protocol.frame(protocol.TEXT, protocol.encode_json(payload))
        with self._publish, self._registry:
            for client in self._clients:
                client.enqueue(frame)

    def reset_artifact(self, artifact: ScopeArtifact, *, mode: str = "live") -> None:
        """Start a new session on all sockets. The caller still owns both traces."""
        if mode not in ("live", "replay"):
            raise ValueError("expected live or replay")
        with self._publish, self._registry:
            if self._closed:
                raise RuntimeError("server closed")
            end = len(artifact)
            # A null anchor denotes cluster grouping. Hot subscriptions rank
            # against the exact same prefix as the browser's next bulk GET.
            layouts = {
                hot: artifact.layout(self.rows, "hot" if hot else "cluster", end=end)
                for hot in {client.anchor is not None for client in self._clients}
            }
            self.artifact = artifact
            self.after = None
            self.mode = mode
            self._session_id = token_hex(16)
            self._ring.clear()
            for client in self._clients:
                hot = client.anchor is not None
                client.anchor = end if hot else None
                client.layout = layouts[hot]
            self.broadcast_control(
                {
                    "type": "reset",
                    "mode": mode,
                    "total_epochs": end,
                    "rows": self.rows,
                    "anchor": end,
                }
            )

    def push_epoch(
        self,
        counts: Counts,
        *,
        phase_id: int = 0,
        start_ns: int | None = None,
        duration_ns: int | None = None,
    ) -> int:
        """Serialize commits and queue immutable frames in the same order."""
        with self._publish:
            if self.mode != "live" or self._closed:
                raise RuntimeError("server is not accepting live epochs")
            trace = self.artifact
            index = trace.append_epoch(
                counts,
                phase_id=phase_id,
                start_ns=start_ns,
                duration_ns=duration_ns,
                executor=self.executor,
            )
            meta = _epoch(trace, index)
            with self._registry:
                clients = tuple(self._clients)
            layouts = {client.anchor: client.layout for client in clients}
            if None not in layouts:
                layouts[None] = trace.layout(self.rows)
            messages = {}
            for anchor, layout in layouts.items():
                (column,) = trace.waterfall(self.rows, index, index + 1, layout=layout)
                messages[anchor] = protocol.epoch_frame(index, meta, column)
            self._ring.append(messages[None])
            for client in clients:
                client.enqueue(messages[client.anchor])
            return index

    def recent_frames(self) -> tuple[bytes, ...]:
        """Snapshot the most recent 2048 complete cluster WebSocket frames."""
        with self._publish:
            return tuple(self._ring)

    def subscribe(self, connection: socket.socket, grouping: str) -> _Subscriber:
        # Hot ranking can scan the entire history. Keep it off the producer
        # path, retrying if the session changed during the scan.
        while True:
            with self._registry:
                trace, session = self.artifact, self._session_id
            end = len(trace)
            anchor = end if grouping == "hot" else None
            layout = trace.layout(self.rows, grouping, end=end)
            with self._publish, self._registry:
                if self._closed:
                    raise ConnectionAbortedError
                if session != self._session_id:
                    continue
                client = _Subscriber(connection, anchor, layout)
                hello = {
                    "type": "hello",
                    "mode": self.mode,
                    "total_epochs": len(trace),
                    "rows": self.rows,
                    "anchor": end,
                    "session_id": session,
                }
                client.enqueue(
                    protocol.frame(protocol.TEXT, protocol.encode_json(hello))
                )
                self._clients.add(client)
                return client

    def unsubscribe(self, client: _Subscriber) -> None:
        with self._registry:
            self._clients.discard(client)
        client.enqueue(None)
        client.thread.join(timeout=1)
        if client.thread.is_alive():
            client.disconnect()
            client.thread.join()

    def _status(
        self, status: LiveCaptureStatus, *, stopped: bool = False
    ) -> dict[str, object]:
        # Under _control, reconcile a target exiting on its own just like a
        # successful detach. Replay must include epochs outside the live ring.
        if not status.active and (self._owns_capture or stopped):
            self._owns_capture = False
            with self._publish, self._registry:
                self.mode = "replay"
        return asdict(status)

    def metadata(self) -> dict[str, object]:
        controller = self.controller
        with self._control:
            capabilities = controller.capabilities() if controller is not None else None
            status = (
                self._status(controller.capture_status())
                if controller is not None
                else None
            )
            with self._registry:
                trace, mode, session = self.artifact, self.mode, self._session_id
        n = len(trace)
        scatter = [trace.meta(i).scatter_ratio for i in range(n)]
        clusters = Counter((f.module_index, f.cluster_id) for f in trace.functions)
        return {
            "runtime": self.runtime.model_dump(),
            "mode": mode,
            "has_controller": controller is not None,
            "capabilities": capabilities,
            "capture_status": status,
            "session_id": session,
            "rows": self.rows,
            "total_epochs": n,
            "epoch_period_ns": trace.epoch_period_ns,
            "modules": [asdict(m) for m in trace.modules],
            "export_modules": self._export_callback is None and len(trace.modules) > 1,
            "clusters": [
                {"module_index": m, "cluster_id": c, "functions": count}
                for (m, c), count in clusters.items()
            ],
            "scatter": {
                "mean": sum(scatter) / max(n, 1),
                "max": max(scatter, default=0),
            },
        }

    def waterfall(
        self,
        params: dict[str, str],
        rows: int,
        grouping: str,
        *,
        session: str | None = None,
    ) -> bytes:
        trace, _ = self._snapshot(session)
        n = len(trace)
        start, end = int(params.get("start", "0")), int(params.get("end", str(n)))
        anchor = int(params.get("anchor", str(end)))
        if not 0 <= start <= end <= n or not 0 <= anchor <= n:
            raise ValueError("invalid epoch range")
        layout = trace.layout(rows, grouping, end=anchor)
        columns = trace.waterfall(
            rows, start, end, executor=self.executor, layout=layout
        )
        meta = {
            "rows": rows,
            "start": start,
            "end": end,
            "row_labels": layout.row_labels,
            "row_labels_by_mode": layout.labels_by_mode(),
            "epochs": [_epoch(trace, i) for i in range(start, end)],
        }
        return protocol.bulk(meta, rows, columns)

    def diff(self, rows: int, grouping: str, *, session: str | None = None) -> bytes:
        first, second = self._snapshot(session)
        if second is None:
            raise ValueError("diff requires two captures")
        report = diff_phscope(
            first,
            second,
            rows=rows,
            grouping=grouping,
            executor=self.executor,
        )
        before = asdict(report.before)
        after = asdict(report.after)
        before["epochs"] = [_epoch(first, i) for i in range(len(report.before_matrix))]
        after["epochs"] = [_epoch(second, i) for i in range(len(report.after_matrix))]
        meta = {
            "rows": rows,
            "row_labels": report.row_labels,
            "row_labels_by_mode": dict(report.row_labels_by_mode),
            "before": before,
            "after": after,
            "duration_delta_ns": report.duration_delta_ns,
            "phase_delta_ns": report.phase_delta_ns,
            "matched_functions": report.matched_functions,
        }
        return protocol.bulk(
            meta, rows, chain(report.before_matrix, report.after_matrix)
        )


class _Handler(BaseHTTPRequestHandler):
    server: ScopeLiveServer
    protocol_version = "HTTP/1.1"
    timeout = 10

    def handle(self) -> None:
        # ThreadingHTTPServer does not join daemon requests. Drain them before
        # releasing the worker pool and returning the artifact to its caller.
        with self.server._registry:
            if self.server._closed:
                return
            self.server._requests.add(self.connection)
        try:
            with contextlib.suppress(ConnectionError, TimeoutError):
                super().handle()
        finally:
            with self.server._drained:
                self.server._requests.discard(self.connection)
                self.server._drained.notify_all()

    def log_message(self, format: str, *args: object) -> None:
        pass

    def _reply(
        self,
        body: bytes,
        mime: str = "application/json",
        *,
        filename: str | None = None,
        status: int = 200,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        if filename:
            self.send_header(
                "Content-Disposition", f'attachment; filename="{filename}"'
            )
        self.end_headers()
        self.wfile.write(body)

    def parse_request(self) -> bool:
        if not super().parse_request():
            return False
        if self.server.controller is not None:
            # Origin and Host can agree even after DNS rebinding. Only serve
            # controls via the configured host or an address of this listener.
            hosts = self.headers.get_all("Host", [])
            local = self.connection.getsockname()[0]
            allowed = {
                self.server._host.lower(),
                self.server.server_name.lower(),
                local,
            }
            if ip_address(local).is_loopback:
                allowed.add("localhost")
            try:
                host = urlsplit("//" + hosts[0]).hostname if len(hosts) == 1 else None
            except ValueError:
                host = None
            if host not in allowed:
                self.send_error(403)
                return False
        return True

    def _same_origin(self) -> bool:
        origin = self.headers.get("Origin")
        return origin is None or origin == "http://" + self.headers.get("Host", "")

    @contextlib.contextmanager
    def _api_errors(self) -> Iterator[None]:
        try:
            yield
        except (ValueError, IndexError, RecursionError) as exc:
            self._reply(
                protocol.encode_json({"error": str(exc) or "invalid scope request"}),
                status=400,
            )
        except RuntimeError as exc:
            self._reply(protocol.encode_json({"error": str(exc)}), status=409)
        except OSError as exc:
            self._reply(protocol.encode_json({"error": str(exc)}), status=500)

    def do_POST(self) -> None:
        self.close_connection = True
        if not self._same_origin():
            self.send_error(403)
            return
        if self.path == "/api/export":
            self._export()
            return
        controller = self.server.controller
        pdb = re.fullmatch(r"/api/process/([^/]+)/pdb", self.path)
        capture = re.fullmatch(r"/api/capture/(start|config|stop)", self.path)
        if controller is None or not (pdb or capture):
            self.send_error(404)
            return
        with self._api_errors():
            data = self._read_control()
            with self.server._control:
                if self.server._closing:
                    raise RuntimeError("server shutting down")
                self.server._snapshot(self.headers.get("X-Scope-Session"))
                result = self._command(controller, data, pdb[1] if pdb else None)
            self._reply(protocol.encode_json(result))

    def _command(
        self,
        controller: ScopeTargetController,
        data: dict[str, object],
        pid: str | None,
    ) -> dict[str, object]:
        if pid is not None:
            if data.keys() - {"module_path", "pdb_path", "force"}:
                raise ValueError("unknown PDB field")
            force = data.get("force", False)
            if not isinstance(force, bool):
                raise ValueError("force must be a boolean")
            module = controller.associate_pdb(
                _pid(pid),
                protocol.text_field(data.get("module_path"), "module_path"),
                protocol.text_field(data.get("pdb_path"), "pdb_path"),
                force=force,
            )
            return {"module": asdict(module)}
        if self.path == "/api/capture/start":
            status = controller.start_capture(
                protocol.capture_request(data), self.server
            )
            self.server._owns_capture = True
            return {"status": self.server._status(status)}
        if self.path == "/api/capture/config":
            status = controller.update_live_config(**protocol.live_config(data))
        else:
            if data:
                raise ValueError("stop takes no parameters")
            status = controller.stop_capture()
        result = self.server._status(status, stopped=self.path == "/api/capture/stop")
        self.server.broadcast_control({"type": "capture_status", "status": result})
        return {"status": result}

    def _read_control(self) -> dict[str, object]:
        lengths = self.headers.get_all("Content-Length", [])
        if (
            "Transfer-Encoding" in self.headers
            or len(lengths) > 1
            or (lengths and not lengths[0].isdecimal())
        ):
            raise ValueError("expected a single Content-Length")
        size = int(lengths[0]) if lengths else 0
        if size == 0 and self.path == "/api/capture/stop":
            return {}
        if not 0 < size <= 65536:
            # Winsock can reset the connection before the error reply arrives
            # if unread input remains. Drain a bounded oversize request.
            if sys.platform == "win32" and 65536 < size <= 131072:
                self.rfile.read(size)
            raise ValueError("expected 1 to 65536 bytes of JSON")
        body = self.rfile.read(size)
        if len(body) != size:
            raise ValueError("incomplete JSON request")
        return protocol.decode_control(body)

    def _export(self) -> None:
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 4096:
                raise ValueError
            request = json.loads(self.rfile.read(size))
            fmt = request.get("format") if isinstance(request, dict) else None
            if not isinstance(fmt, str) or fmt not in _DOWNLOAD:
                raise ValueError
            module = request.get("module_index")
            if module is not None and type(module) is not int:
                raise ValueError
            body = self.server.export(
                fmt, module_index=module, session=self.headers.get("X-Scope-Session")
            )
        except (ValueError, RecursionError):
            self.send_error(400, "invalid export request")
            return
        except _SessionChanged as exc:
            self._reply(protocol.encode_json({"error": str(exc)}), status=409)
            return
        except Exception:
            self.send_error(500, "export failed")
            return
        self._reply(body, "application/octet-stream", filename=_DOWNLOAD[fmt])

    def do_GET(self) -> None:
        self.close_connection = True
        with self._api_errors():
            self._get()

    def _get(self) -> None:
        url = urlsplit(self.path)
        path = url.path
        session = self.headers.get("X-Scope-Session")
        controller = self.server.controller
        modules = re.fullmatch(r"/api/process/([^/]+)/modules", path)
        if modules or path in ("/api/processes", "/api/capture/status"):
            if controller is None:
                self.send_error(404)
                return
            query = dict(
                parse_qsl(
                    url.query, keep_blank_values=True, max_num_fields=1, errors="strict"
                )
            )
            if query and (path != "/api/processes" or "q" not in query):
                raise ValueError("unexpected query parameter")
            with self.server._control:
                result: dict[str, object]
                if modules:
                    pid = _pid(modules[1])
                    result = {
                        "pid": pid,
                        "modules": [asdict(m) for m in controller.list_modules(pid)],
                    }
                elif path == "/api/processes":
                    q = protocol.text_field(query.get("q", ""), "query", optional=True)
                    result = {
                        "processes": [asdict(p) for p in controller.list_processes(q)]
                    }
                else:
                    self.server._snapshot(session)
                    result = {
                        "status": self.server._status(controller.capture_status()),
                        "top_durations": _durations(controller),
                    }
            self._reply(protocol.encode_json(result))
            return
        params = dict(parse_qsl(url.query, keep_blank_values=True))
        grouping = params.get("grouping", "cluster")
        rows = int(params.get("rows", str(self.server.rows)))
        if grouping not in ("cluster", "hot") or not 1 <= rows <= 1024:
            raise ValueError
        if path == "/" or path.startswith("/assets/"):
            name = "index.html" if path == "/" else path.removeprefix("/assets/")
            if name in _ASSETS:
                try:
                    data = (Path(__file__).with_name("assets") / name).read_bytes()
                except OSError:
                    self.send_error(500, "viewer asset unavailable")
                    return
                self._reply(data, _ASSETS[name] + "; charset=utf-8")
                return
        elif path in ("/api/health", "/api/meta"):
            self._reply(protocol.encode_json(self.server.metadata()))
            return
        elif path == "/api/waterfall":
            self._reply(
                self.server.waterfall(params, rows, grouping, session=session),
                "application/octet-stream",
            )
            return
        elif path == "/api/diff":
            self._reply(
                self.server.diff(rows, grouping, session=session),
                "application/octet-stream",
            )
            return
        elif match := re.fullmatch(r"/api/epoch/(\d+)/spikes", path):
            index = int(match[1])
            top = int(params.get("top", "25"))
            side = params.get("side", "before")
            if side not in ("before", "after") or not 1 <= top <= 1024:
                raise ValueError
            with self.server._control:
                before, after = self.server._snapshot(session)
                trace = after if side == "after" else before
                if trace is None:
                    raise ValueError
                if index >= len(trace):
                    self.send_error(404)
                    return
                result = {}
                if controller is not None:
                    result["top_durations"] = _durations(controller, top)
            result["epoch"] = _epoch(trace, index)
            result["spikes"] = [
                {**asdict(s), **_symbol_fields(s.symbol), "entry_va": hex(s.entry_va)}
                for s in trace.spikes(index, top)
            ]
            self._reply(protocol.encode_json(result))
            return
        elif path == "/ws":
            self._websocket(grouping)
            return
        self.send_error(404)

    def _websocket(self, grouping: str) -> None:
        if not self._same_origin():
            self.send_error(403)
            return
        if self.request_version != "HTTP/1.1" or not self.headers.get("Host"):
            raise ValueError
        if self.headers.get("Sec-WebSocket-Version") != "13":
            self.send_response(426)
            self.send_header("Sec-WebSocket-Version", "13")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        accept = protocol.accept_key(self.headers)
        self.send_response(101)
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept)
        self.end_headers()
        self.connection.settimeout(None)
        try:
            client = self.server.subscribe(self.connection, grouping)
        except ConnectionAbortedError:
            return  # Already upgraded. Do not write an HTTP error on shutdown.
        client.thread.start()
        try:
            for opcode, payload in protocol.control_replies(self.rfile):
                client.enqueue(protocol.frame(opcode, payload))
        except (EOFError, OSError):
            client.disconnect()
        finally:
            self.server.unsubscribe(client)
